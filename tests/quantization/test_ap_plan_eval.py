"""Exact-plan velocity-error evaluation: oracle math, isolation and validation."""

import copy
import json

import pytest
import torch
from torch import nn

from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization import evaluate_auto_precision_plans
from cache_dit.quantization import quantize
from cache_dit.quantization.auto_precision_replay import replay_auto_precision


class _ToyBlock(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.attn = nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
      setattr(self.attn, name, nn.Linear(dim, dim, bias=(name == "to_q")))
    self.fc1 = nn.Linear(dim, dim * 2, bias=False)
    self.fc2 = nn.Linear(dim * 2, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    attn = self.attn.to_out(attn)
    return hidden + attn + self.fc2(torch.nn.functional.gelu(self.fc1(hidden)))


class _ToyModel(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.blocks = nn.ModuleList([_ToyBlock(dim), _ToyBlock(dim)])
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self,
              hidden_states: torch.Tensor,
              timestep: torch.Tensor | None = None) -> torch.Tensor:
    hidden = hidden_states
    if timestep is not None:
      hidden = hidden + timestep.to(hidden.dtype).mean() * 0.01
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


def _fresh_model(state: dict[str, torch.Tensor]) -> _ToyModel:
  model = _ToyModel().to(torch.bfloat16).eval()
  model.load_state_dict(state)
  return model


def _hand_rel_l2(reference: list[torch.Tensor],
                 candidate: list[torch.Tensor]) -> tuple[list[float], float]:
  values = []
  for ref, cand in zip(reference, candidate):
    numerator = torch.linalg.vector_norm((cand.double() - ref.double()), ord=2)
    denominator = torch.linalg.vector_norm(ref.double(), ord=2)
    values.append(float(numerator / denominator))
  return values, sum(values) / len(values)


def _forward(model: nn.Module, inputs: list[dict]) -> list[torch.Tensor]:
  outputs = []
  with torch.no_grad():
    for kwargs in inputs:
      outputs.append(model(**kwargs).detach().clone())
  return outputs


def _exact_config(plan: dict) -> QuantizeConfig:
  report = plan.get("report") or {}
  excludes = report.get("exclude_layers")
  execution = report.get("execution") or {}
  return QuantizeConfig(backend="cache_dit",
                        quant_type=plan["low_quant_type"],
                        exclude_layers=(list(excludes) if isinstance(excludes, list) else None),
                        fp4_kwargs=dict(plan.get("fp4_kwargs") or {}) or None,
                        fp8_fused_mlp=bool(execution.get("fp8_fused_mlp", False)),
                        fp4_fused_mlp=bool(execution.get("fp4_fused_mlp", False)),
                        auto_precision={
                          "policy": "replay",
                          "plan_path": "in-memory.json",
                        })


def test_real_cpu_oracle_and_non_pollution(monkeypatch: pytest.MonkeyPatch) -> None:
  from tests.quantization.test_ap_fused_prov import _install_cpu_native

  _install_cpu_native(monkeypatch)
  torch.manual_seed(17)
  base = _ToyModel().to(torch.bfloat16).eval()
  state = {name: value.detach().clone() for name, value in base.state_dict().items()}
  module_ids = [id(module) for module in base.modules()]
  module_types = {name: type(module).__name__ for name, module in base.named_modules()}
  vars_before = set(vars(base))
  hooks_before = [len(module._forward_hooks) for module in base.modules()]
  inputs = [
    {
      "hidden_states": torch.randn(2, 8, dtype=torch.bfloat16),
      "timestep": torch.tensor([0.75], dtype=torch.bfloat16)
    },
    {
      "hidden_states": torch.randn(2, 8, dtype=torch.bfloat16),
      "timestep": torch.tensor([0.25], dtype=torch.bfloat16)
    },
  ]
  input_copies = copy.deepcopy(inputs)

  plan_model = _fresh_model(state)
  quantize(
    plan_model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   auto_precision={
                     "policy": "fixed_role",
                     "high_quant_type": "float8_per_row",
                     "budget_ratio": 0.5,
                   }))
  exact_plan = json.loads(json.dumps(plan_model._auto_precision_plan))
  assert exact_plan["high_layers"]
  assert exact_plan["report"]["budget_ratio"] == 0.5

  cpu_rng_before = torch.get_rng_state().clone()
  report = evaluate_auto_precision_plans(
    base,
    candidates=[
      {
        "name": "fixed_010",
        "kind": "fixed_role",
        "budget_ratio": 0.1,
        "high_quant_type": "float8_per_row"
      },
      {
        "name": "exact_plan",
        "kind": "exact_plan",
        "plan": exact_plan
      },
    ],
    inputs=inputs,
    quant_type="nvfp4",
    include_baselines=True,
  )
  assert torch.equal(torch.get_rng_state(), cpu_rng_before)
  assert [row["name"] for row in report["rows"]
          ] == ["fixed_010", "exact_plan", "all_low", "fixed_role_baseline"]
  assert report["version"] == 1
  assert report["metric"] == "velocity_rel_l2"
  assert report["num_inputs"] == 2
  assert report["velocity_shapes"] == [[2, 8], [2, 8]]
  json.dumps(report, allow_nan=False)

  reference = _forward(_fresh_model(state), inputs)
  oracle_models = {
    "fixed_010":
    lambda: quantize(
      _fresh_model(state),
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     auto_precision={
                       "policy": "fixed_role",
                       "high_quant_type": "float8_per_row",
                       "budget_ratio": 0.1,
                     })),
    "exact_plan":
    lambda: replay_auto_precision(_fresh_model(state), _exact_config(exact_plan), plan=exact_plan),
    "all_low":
    lambda: quantize(_fresh_model(state), QuantizeConfig(backend="cache_dit", quant_type="nvfp4")),
    "fixed_role_baseline":
    lambda: quantize(
      _fresh_model(state),
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     auto_precision={
                       "policy": "fixed_role",
                       "high_quant_type": "float8_per_row",
                       "budget_ratio": 0.5,
                     })),
  }
  max_rel_error = 0.0
  for row in report["rows"]:
    expected_samples, expected_mean = _hand_rel_l2(reference,
                                                   _forward(oracle_models[row["name"]](), inputs))
    assert row["is_finite"] is True
    assert len(row["rel_l2"]["per_sample"]) == len(expected_samples)
    for got, expected in zip(row["rel_l2"]["per_sample"], expected_samples):
      rel_error = abs(got - expected) / max(abs(expected), 1e-30)
      max_rel_error = max(max_rel_error, rel_error)
      assert rel_error <= 1e-6, (row["name"], got, expected, rel_error)
    mean_rel_error = abs(row["rel_l2"]["mean"] - expected_mean) / max(abs(expected_mean), 1e-30)
    max_rel_error = max(max_rel_error, mean_rel_error)
    assert mean_rel_error <= 1e-6
    assert row["rel_l2"]["min"] <= row["rel_l2"]["mean"] <= row["rel_l2"]["max"]
    for key in ("selected_params", "budget_params", "selected_layer_count",
                "estimated_weight_bytes"):
      assert isinstance(row[key], int) and row[key] >= 0
    assert isinstance(row["config"], dict)
  print(f"ap_plan_eval_cpu_oracle_max_rel_error={max_rel_error:.3e}")
  assert max_rel_error <= 1e-6

  for name, value in base.state_dict().items():
    assert torch.equal(value, state[name]), name
  assert [id(module) for module in base.modules()] == module_ids
  assert {name: type(module).__name__ for name, module in base.named_modules()} == module_types
  assert set(vars(base)) == vars_before
  assert [len(module._forward_hooks) for module in base.modules()] == hooks_before
  for original, snapshot in zip(inputs, input_copies):
    for key in original:
      assert torch.equal(original[key], snapshot[key]), key

  repeat = evaluate_auto_precision_plans(
    base,
    candidates=[
      {
        "name": "fixed_010",
        "kind": "fixed_role",
        "budget_ratio": 0.1,
        "high_quant_type": "float8_per_row"
      },
      {
        "name": "exact_plan",
        "kind": "exact_plan",
        "plan": exact_plan
      },
    ],
    inputs=inputs,
    quant_type="nvfp4",
    include_baselines=True,
  )
  assert repeat == report

  candidate_only = evaluate_auto_precision_plans(
    base,
    candidates=[{
      "name": "only_low",
      "kind": "all_low",
      "quant_type": "nvfp4"
    }],
    inputs=inputs,
    include_baselines=False,
  )
  assert [row["name"] for row in candidate_only["rows"]] == ["only_low"]
  assert candidate_only["rows"][0]["kind"] == "all_low"
  assert candidate_only["rows"][0]["rel_l2"]["mean"] > 0.0

  builder = lambda: _fresh_model(state)
  built = evaluate_auto_precision_plans(builder,
                                        candidates=[{
                                          "name": "built_low",
                                          "kind": "all_low"
                                        }],
                                        inputs=inputs,
                                        quant_type="nvfp4",
                                        include_baselines=False)
  assert [row["name"] for row in built["rows"]] == ["built_low"]


def test_velocity_output_forms_and_non_finite_json(monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.quantization.auto_precision_eval as evaluation

  class _SampleOutput:

    def __init__(self, sample: torch.Tensor) -> None:
      self.sample = sample

  class _FormModel(nn.Module):

    def __init__(self, form: str) -> None:
      super().__init__()
      self.proj = nn.Linear(4, 4, bias=False)
      self.form = form

    def forward(self, hidden_states: torch.Tensor):
      value = self.proj(hidden_states)
      if self.form == "tensor":
        return value
      if self.form == "sample":
        return _SampleOutput(value)
      if self.form == "tuple":
        return (value, None)
      return {"velocity": value}

  inputs = [{"hidden_states": torch.randn(2, 4)}]
  for form in ("tensor", "sample", "tuple"):
    model = _FormModel(form)
    monkeypatch.setattr(evaluation, "_execute_candidate", lambda module, spec, context: module)
    report = evaluate_auto_precision_plans(model,
                                           candidates=[{
                                             "name": "all_low",
                                             "kind": "all_low"
                                           }],
                                           inputs=inputs,
                                           quant_type="nvfp4",
                                           include_baselines=False)
    assert report["rows"][0]["rel_l2"]["per_sample"] == [0.0]
    assert report["rows"][0]["is_finite"] is True

  with pytest.raises(ValueError, match="unsupported velocity output"):
    evaluate_auto_precision_plans(_FormModel("dict"),
                                  candidates=[{
                                    "name": "all_low",
                                    "kind": "all_low"
                                  }],
                                  inputs=inputs,
                                  quant_type="nvfp4",
                                  include_baselines=False)

  class _ZeroModel(nn.Module):

    def __init__(self, value: float) -> None:
      super().__init__()
      self.proj = nn.Linear(4, 4, bias=False)
      self.value = value

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      return self.proj(hidden_states) * 0.0 + self.value

  monkeypatch.setattr(evaluation, "_execute_candidate",
                      lambda module, spec, context: _ZeroModel(1.0))
  non_finite = evaluate_auto_precision_plans(_ZeroModel(0.0),
                                             candidates=[{
                                               "name": "all_low",
                                               "kind": "all_low"
                                             }],
                                             inputs=inputs,
                                             quant_type="nvfp4",
                                             include_baselines=False)
  row = non_finite["rows"][0]
  assert row["is_finite"] is False
  assert row["rel_l2"]["per_sample"] == [None]
  assert row["rel_l2"]["mean"] is None
  assert row["rel_l2"]["min"] is None and row["rel_l2"]["max"] is None
  json.dumps(non_finite, allow_nan=False)

  class _ShapeModel(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      return self.proj(hidden_states).reshape(2, 2, 2)

  monkeypatch.setattr(evaluation, "_execute_candidate", lambda module, spec, context: _ShapeModel())
  with pytest.raises(ValueError, match="shape mismatch"):
    evaluate_auto_precision_plans(_FormModel("tensor"),
                                  candidates=[{
                                    "name": "all_low",
                                    "kind": "all_low"
                                  }],
                                  inputs=inputs,
                                  quant_type="nvfp4",
                                  include_baselines=False)


def test_validation_error_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.quantization.auto_precision_eval as evaluation

  model = _ToyModel().to(torch.bfloat16).eval()
  inputs = [{"hidden_states": torch.randn(2, 8, dtype=torch.bfloat16)}]
  valid_candidate = [{"name": "all_low", "kind": "all_low"}]
  with pytest.raises(ValueError, match="at least one candidate"):
    evaluate_auto_precision_plans(model, [], inputs, quant_type="nvfp4")
  with pytest.raises(TypeError, match="non-empty sequence"):
    evaluate_auto_precision_plans(model, "candidate", inputs, quant_type="nvfp4")
  with pytest.raises(ValueError, match="at least one keyword"):
    evaluate_auto_precision_plans(model, valid_candidate, [], quant_type="nvfp4")
  with pytest.raises(TypeError, match="inputs\\[0\\]"):
    evaluate_auto_precision_plans(model, valid_candidate, [["bad"]], quant_type="nvfp4")
  with pytest.raises(TypeError, match="candidates\\[0\\]"):
    evaluate_auto_precision_plans(model, ["bad"], inputs, quant_type="nvfp4")
  with pytest.raises(ValueError, match="non-empty string 'name'"):
    evaluate_auto_precision_plans(model, [{"kind": "all_low"}], inputs, quant_type="nvfp4")
  with pytest.raises(ValueError, match="unsupported kind"):
    evaluate_auto_precision_plans(model, [{
      "name": "x",
      "kind": "observer"
    }],
                                  inputs,
                                  quant_type="nvfp4")
  with pytest.raises(ValueError, match="invalid exact plan"):
    evaluate_auto_precision_plans(model, [{
      "name": "bad_plan",
      "kind": "exact_plan",
      "plan": {
        "format_version": 1
      }
    }],
                                  inputs,
                                  quant_type="nvfp4")
  with pytest.raises(ValueError, match="requires a 'plan'"):
    evaluate_auto_precision_plans(model, [{
      "name": "no_plan",
      "kind": "exact_plan",
      "high_layers": {}
    }],
                                  inputs,
                                  quant_type="nvfp4")
  with pytest.raises(ValueError, match="requires a base quant_type"):
    evaluate_auto_precision_plans(model, [{"name": "low_no_type", "kind": "all_low"}], inputs)
  with pytest.raises(ValueError, match="requires a budget_ratio"):
    evaluate_auto_precision_plans(model, [{
      "name": "fixed_no_budget",
      "kind": "fixed_role"
    }],
                                  inputs,
                                  quant_type="nvfp4")
  with pytest.raises(ValueError, match="budget_ratio"):
    evaluate_auto_precision_plans(model,
                                  valid_candidate,
                                  inputs,
                                  quant_type="nvfp4",
                                  budget_ratio=0.0)
  with pytest.raises(TypeError, match="budget_ratio"):
    evaluate_auto_precision_plans(model,
                                  valid_candidate,
                                  inputs,
                                  quant_type="nvfp4",
                                  budget_ratio=True)
  with pytest.raises(TypeError, match="seed"):
    evaluate_auto_precision_plans(model, valid_candidate, inputs, quant_type="nvfp4", seed=True)
  with pytest.raises(TypeError, match="include_baselines"):
    evaluate_auto_precision_plans(model,
                                  valid_candidate,
                                  inputs,
                                  quant_type="nvfp4",
                                  include_baselines="yes")
  with pytest.raises(TypeError, match="module_or_builder"):
    evaluate_auto_precision_plans(42, valid_candidate, inputs, quant_type="nvfp4")
  with pytest.raises(TypeError, match="fixed_role_config"):
    evaluate_auto_precision_plans(model,
                                  valid_candidate,
                                  inputs,
                                  quant_type="nvfp4",
                                  fixed_role_config={"budget_ratio": 0.2})
  with pytest.raises(TypeError, match="builder must return an nn.Module"):
    evaluate_auto_precision_plans(lambda: 42, valid_candidate, inputs, quant_type="nvfp4")
  with pytest.raises(ValueError, match="non-empty string or None"):
    evaluate_auto_precision_plans(model, valid_candidate, inputs, quant_type=" ")
  quantized = copy.deepcopy(model)
  quantized._is_quantized = True
  with pytest.raises(ValueError, match="unquantized module"):
    evaluate_auto_precision_plans(quantized, valid_candidate, inputs, quant_type="nvfp4")
  monkeypatch.setattr(evaluation, "_execute_candidate", lambda module, spec, context: module)
  with pytest.raises(ValueError, match="unquantized module"):
    evaluate_auto_precision_plans(lambda: quantized, valid_candidate, inputs, quant_type="nvfp4")
