"""Embedded auto-precision report binding on replay, binding and manifest paths."""

import copy
import json

import pytest
import torch
from torch import nn

import cache_dit
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.auto_precision import _validate_plan_report_for_replay
from cache_dit.quantization.auto_precision_plan import (
  dump_auto_precision_plan,
  load_auto_precision_plan,
  validate_auto_precision_plan,
  validate_auto_precision_plan_snapshot,
)
from cache_dit.quantization.auto_precision_replay import (
  execute_auto_precision_plan,
  prepare_auto_precision_replay,
  replay_auto_precision,
)
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.fp4.linear import NVFP4Linear
from cache_dit.quantization.fp8 import linear as fp8_linear


class _FakeQuantLinear(nn.Module):
  """CPU stand-in returned by the patched native ``from_linear`` hooks."""

  def __init__(self, linear: nn.Linear, tag: str) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                               requires_grad=False))

  def forward(self, hidden_states: torch.Tensor, activation=None) -> torch.Tensor:
    del activation
    return torch.nn.functional.linear(hidden_states, self.weight, self.bias)


class _FeedForward(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.net = nn.ModuleList([
      nn.GELU(approximate="tanh"),
      nn.Identity(),
      nn.Linear(dim * 2, dim),
    ])
    self.net[0].proj = nn.Linear(dim, dim * 2)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    hidden = self.net[0](self.net[0].proj(hidden))
    return self.net[2](hidden)


class _Block(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.attn = nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
      setattr(self.attn, name, nn.Linear(dim, dim, bias=(name == "to_q")))
    self.ff = _FeedForward(dim)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    attn = self.attn.to_out(attn)
    return hidden + attn + self.ff(hidden)


class _ToyModel(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.blocks = nn.ModuleList([_Block(dim), _Block(dim)])
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


def _toy_model(seed: int = 31):
  torch.manual_seed(seed)
  model = _ToyModel().to(torch.bfloat16).eval()
  return model, torch.randn(4, 8, dtype=torch.bfloat16)


def _install_cpu_native(monkeypatch: pytest.MonkeyPatch):
  import cache_dit.quantization.precision_plan as precision_plan

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    return _FakeQuantLinear(linear, "fp4")

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    return _FakeQuantLinear(linear, "fp8:" + mode)

  monkeypatch.setattr(NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(fp8_linear.QW8A8Linear, "from_linear", _fp8)


def _fixed_config(*,
                  high: str = "float8_per_row",
                  budget: float = 0.5,
                  budget_scope: str | None = None,
                  exclude_layers=None) -> QuantizeConfig:
  auto_precision = {
    "policy": "fixed_role",
    "high_quant_type": high,
    "budget_ratio": budget,
  }
  if budget_scope is not None:
    auto_precision["budget_scope"] = budget_scope
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        exclude_layers=exclude_layers,
                        auto_precision=auto_precision)


def _observer_config(calibration_fn,
                     *,
                     high: str = "float8_per_row",
                     budget: float = 0.5,
                     exclude_layers=None) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        exclude_layers=exclude_layers,
                        auto_precision={
                          "policy": "observer",
                          "high_quant_type": high,
                          "budget_ratio": budget,
                          "calibration_fn": calibration_fn,
                        })


def _calibrate(module, inputs: torch.Tensor) -> None:
  with torch.no_grad():
    module(inputs)


def _generate(seed: int = 31, **options):
  """Generate one exact plan on a fresh toy model and return its JSON copy."""

  model, inputs = _toy_model(seed=seed)
  policy = options.pop("policy")
  if policy == "fixed_role":
    config = _fixed_config(**options)
  else:
    config = _observer_config(
      lambda module=None, model=None: _calibrate(module if module is not None else model, inputs),
      **options)
  quantize(model, config)
  with torch.no_grad():
    output = model(inputs).clone()
  plan = json.loads(json.dumps(model._auto_precision_plan))
  return plan, output


def _validation_config(plan) -> QuantizeConfig:
  report = plan.get("report")
  excludes = None
  if isinstance(report, dict) and isinstance(report.get("exclude_layers"), list) and all(
      isinstance(item, str) for item in report["exclude_layers"]):
    excludes = list(report["exclude_layers"])
  return QuantizeConfig(backend="cache_dit",
                        quant_type=plan["low_quant_type"],
                        regional_quantize=False,
                        exclude_layers=excludes)


def _replay_config(path=None) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        auto_precision={
                          "policy": "replay",
                          "plan_path": "unused.json" if path is None else str(path),
                        })


def _snapshot(model: nn.Module) -> dict:
  return {
    "state": {
      name: value.detach().clone()
      for name, value in model.state_dict().items()
    },
    "types": {
      name: type(module).__name__
      for name, module in model.named_modules()
    },
    "flags": (hasattr(model, "_auto_precision_plan"), hasattr(model, "_auto_precision_result"),
              hasattr(model, "_is_quantized")),
  }


def _assert_unchanged(model: nn.Module, snapshot: dict) -> None:
  assert {
    name: type(module).__name__
    for name, module in model.named_modules()
  } == snapshot["types"]
  assert (hasattr(model, "_auto_precision_plan"), hasattr(model, "_auto_precision_result"),
          hasattr(model, "_is_quantized")) == snapshot["flags"]
  assert all(
    torch.equal(value, snapshot["state"][name]) for name, value in model.state_dict().items())


def _assert_rejected(plan, match: str, tmp_path, name: str) -> None:
  """Every replay, binding and manifest entry rejects one tampered plan before mutation."""

  with pytest.raises(ValueError, match=match):
    _validate_plan_report_for_replay(plan)
  target, _ = _toy_model(seed=31)
  snapshot = _snapshot(target)
  config = _validation_config(plan)
  with pytest.raises(ValueError, match=match):
    validate_auto_precision_plan(target, config, plan)
  with pytest.raises(ValueError, match=match):
    validate_auto_precision_plan_snapshot(target, config, plan)
  with pytest.raises(ValueError, match=match):
    prepare_auto_precision_replay(target, _replay_config(), plan=plan)
  with pytest.raises(ValueError, match=match):
    execute_auto_precision_plan(target, _replay_config(), plan)
  _assert_unchanged(target, snapshot)

  path = tmp_path / f"tampered_{name}.json"
  dump_auto_precision_plan(path, plan)
  loaded = load_auto_precision_plan(path)
  target, _ = _toy_model(seed=31)
  snapshot = _snapshot(target)
  with pytest.raises(ValueError, match=match):
    replay_auto_precision(target, _replay_config(path))
  with pytest.raises(ValueError, match=match):
    cache_dit.quantize(target, _replay_config(path))
  _assert_unchanged(target, snapshot)
  assert loaded["report"] == plan["report"]


@pytest.mark.parametrize(
  "policy,options",
  [
    ("fixed_role", {}),
    ("fixed_role", {
      "high": "bf16"
    }),
    ("fixed_role", {
      "budget": 1e-9
    }),
    ("fixed_role", {
      "budget_scope": "total"
    }),
    ("observer", {}),
    ("observer", {
      "budget": 1e-9
    }),
  ],
  ids=[
    "fixed_role", "fixed_role_bf16", "fixed_role_all_low", "fixed_role_total_scope", "observer",
    "observer_all_low"
  ],
)
@pytest.mark.parametrize("report_form", ["embedded", "empty", "absent"])
def test_generated_plan_report_forms_roundtrip(monkeypatch: pytest.MonkeyPatch, tmp_path, policy,
                                               options, report_form) -> None:
  """Honest generated plans replay for every policy and embedded-report shape."""

  _install_cpu_native(monkeypatch)
  plan, expected = _generate(policy=policy, **options)
  assert plan["report"]["high_layers"] == plan["high_layers"]
  assert plan["report"]["low_layers"] == plan["low_layers"]
  assert plan["report"]["low_quant_type"] == plan["low_quant_type"]

  variant = copy.deepcopy(plan)
  if report_form == "empty":
    variant["report"] = {}
  elif report_form == "absent":
    variant.pop("report")

  _validate_plan_report_for_replay(variant)
  target, inputs = _toy_model(seed=31)
  assert validate_auto_precision_plan(target, _validation_config(variant), variant) == variant
  validate_auto_precision_plan_snapshot(target, _validation_config(variant), variant)
  assert prepare_auto_precision_replay(target, _replay_config(), plan=variant) == variant

  path = tmp_path / f"{policy}_{report_form}.json"
  dump_auto_precision_plan(path, variant)
  assert load_auto_precision_plan(path) == variant
  replay, _ = _toy_model(seed=31)
  cache_dit.quantize(replay, _replay_config(path))
  assert replay._auto_precision_plan == variant
  assert set(replay._auto_precision_result["high_layers"]) == set(plan["high_layers"])
  assert set(replay._auto_precision_result["low_layers"]) == set(plan["low_layers"])
  with torch.no_grad():
    assert torch.equal(replay(inputs), expected)


def test_null_or_absent_report_keeps_replay_compatibility() -> None:
  """A plan without an embedded report is schema-valid when omitted and skips report checks."""

  plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": "tests.quantization.test_ap_report_bind:_ToyModel",
      "candidate_fingerprint": "0" * 64,
    },
    "low_quant_type": "nvfp4",
    "high_layers": {},
    "low_layers": {},
    "candidate_layers": [],
    "supported_low_layers": [],
    "topology": {
      "world_size": 1
    },
  }
  _validate_plan_report_for_replay(plan)
  _validate_plan_report_for_replay({**plan, "report": None})
  _validate_plan_report_for_replay({**plan, "report": {}})


@pytest.mark.parametrize("report", [{"policy": "observer"}, {"budget_ratio": 0.2}])
def test_partial_hand_written_reports_stay_valid(monkeypatch: pytest.MonkeyPatch, report) -> None:
  """Hand-written provenance reports only check the fields they record."""

  _install_cpu_native(monkeypatch)
  plan, _ = _generate(policy="fixed_role")
  variant = copy.deepcopy(plan)
  variant["report"] = dict(report)
  _validate_plan_report_for_replay(variant)
  target, _ = _toy_model(seed=31)
  config = _validation_config(plan)
  assert validate_auto_precision_plan(target, config, variant) == variant
  validate_auto_precision_plan_snapshot(target, config, variant)


def test_partial_report_still_rejects_mistyped_present_fields(monkeypatch: pytest.MonkeyPatch,
                                                              tmp_path) -> None:
  """A partial report cannot smuggle a mistyped scalar or an unknown policy."""

  _install_cpu_native(monkeypatch)
  plan, _ = _generate(policy="fixed_role")
  for name, report, match in (
    ("ratio", {
      "budget_ratio": "0.2"
    }, "budget_ratio must be a number"),
    ("policy", {
      "policy": "replay"
    }, "report policy must be one of"),
    ("high_type", {
      "high_quant_type": "bogus"
    }, "high precision type"),
    ("high_layers", {
      "high_layers": {}
    }, "high/low layer maps"),
    ("groups", {
      "groups": "not-a-list"
    }, "groups must be a list"),
  ):
    variant = copy.deepcopy(plan)
    variant["report"] = report
    _assert_rejected(variant, match, tmp_path, f"partial_{name}")


def _tamper_cases():

  def _high_type(plan):
    plan["report"]["high_quant_type"] = "nvfp4_weight_only"

  def _high_layers(plan):
    plan["report"]["high_layers"]["ghost.layer"] = "float8_per_row"

  def _low_layers(plan):
    plan["report"]["low_layers"]["ghost.layer"] = "nvfp4"

  def _low_type(plan):
    plan["report"]["low_quant_type"] = "float8_per_block"

  def _budget_plus(plan):
    plan["report"]["budget_params"] += 1

  def _budget_huge(plan):
    plan["report"]["budget_params"] = 999_999_999

  def _selected_plus(plan):
    plan["report"]["selected_params"] += 1

  def _selected_one(plan):
    plan["report"]["selected_params"] = 1

  def _total_plus(plan):
    plan["report"]["total_params"] += 1

  def _total_seven(plan):
    plan["report"]["total_params"] = 7

  def _eligible_plus(plan):
    plan["report"]["eligible_params"] += 1

  def _budget_base(plan):
    plan["report"]["budget_base"] += 1

  def _budget_scope(plan):
    plan["report"]["budget_scope"] = "bogus"

  def _scope_total_mismatch(plan):
    plan["report"]["budget_scope"] = "total"
    plan["report"]["budget_base"] += 1

  def _selected_flip(plan):
    plan["report"]["groups"][0]["selected"] = not plan["report"]["groups"][0]["selected"]

  def _selected_text(plan):
    plan["report"]["groups"][0]["selected"] = "yes"

  def _ghost_group(plan):
    plan["report"]["groups"][0]["layer_names"].append("ghost.layer")

  def _duplicate_group(plan):
    plan["report"]["groups"][1]["layer_names"].append(plan["report"]["groups"][0]["layer_names"][0])

  def _mixed_group(plan):
    rows = plan["report"]["groups"]
    high_name = next(iter(plan["high_layers"]))
    target = next(row for row in rows if not row["selected"])
    target["layer_names"].append(high_name)

  def _exclude_text(plan):
    plan["report"]["exclude_layers"] = "bogus"

  def _exclude_item(plan):
    plan["report"]["exclude_layers"] = [1]

  def _policy_bogus(plan):
    plan["report"]["policy"] = "bogus"

  def _policy_replay(plan):
    plan["report"]["policy"] = "replay"

  def _group_num_params(plan):
    plan["report"]["groups"][0]["num_params"] += 1

  def _allocator(plan):
    plan["report"]["allocator"] = ("fixed_role"
                                   if plan["report"]["policy"] == "observer" else "density")

  def _embed_gradient_policy(plan):
    plan["report"]["policy"] = "gradient"

  def _embed_gradient_key(plan):
    plan["report"]["gradient"] = {}

  return [
    ("high_quant_type", _high_type, "does not match the high precision type"),
    ("high_layers", _high_layers, "high/low layer maps"),
    ("low_layers", _low_layers, "high/low layer maps"),
    ("low_quant_type", _low_type, "report low_quant_type"),
    ("budget_plus", _budget_plus, "budget_params does not match"),
    ("budget_huge", _budget_huge, "budget_params does not match"),
    ("selected_plus", _selected_plus, "selected_params does not match"),
    ("selected_one", _selected_one, "selected_params does not match"),
    ("total_plus", _total_plus, "total_params does not match"),
    ("total_seven", _total_seven, "total_params does not match"),
    ("eligible_plus", _eligible_plus, "eligible_params does not match"),
    ("budget_base", _budget_base, "budget_base does not match"),
    ("budget_scope", _budget_scope, "budget_scope must be"),
    ("scope_total_mismatch", _scope_total_mismatch, "budget_base does not match"),
    ("selected_flip", _selected_flip, "selected does not match the exact plan"),
    ("selected_text", _selected_text, "must be a bool"),
    ("ghost_group", _ghost_group, "non-plan layers"),
    ("duplicate_group", _duplicate_group, "repeats layers"),
    ("mixed_group", _mixed_group, "mixes high and low layers"),
    ("exclude_text", _exclude_text, "exclude_layers must be a list of"),
    ("exclude_item", _exclude_item, "exclude_layers must be a list of"),
    ("policy_bogus", _policy_bogus, "report policy must be one of"),
    ("policy_replay", _policy_replay, "report policy must be one of"),
    ("group_num_params", _group_num_params, "does not match its plan layers"),
    ("allocator", _allocator, "report allocator for a"),
    ("gradient_policy", _embed_gradient_policy, "bounded gradient schema"),
    ("gradient_key", _embed_gradient_key, "bounded gradient schema"),
  ]


@pytest.mark.parametrize("policy", ["fixed_role", "observer"])
@pytest.mark.parametrize("case", [pytest.param(case, id=case[0]) for case in _tamper_cases()])
def test_tampered_report_rejected_on_every_entry(monkeypatch: pytest.MonkeyPatch, tmp_path,
                                                 policy: str, case) -> None:
  """Every tampered embedded report is refused before any layer or weight changes."""

  name, mutate, match = case
  _install_cpu_native(monkeypatch)
  plan, _ = _generate(policy=policy)
  tampered = copy.deepcopy(plan)
  mutate(tampered)
  assert tampered != plan
  _assert_rejected(tampered, match, tmp_path, f"{policy}_{name}")


def test_all_low_report_tampering_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
  """An all-low plan still binds report scalars, groups and high-type claims to the plan."""

  _install_cpu_native(monkeypatch)
  plan, _ = _generate(policy="fixed_role", budget=1e-9)
  assert not plan["high_layers"] and plan["report"]["high_quant_type"] == "float8_per_row"
  for name, mutate, match in (
    ("unknown_high_type", lambda p: p["report"].__setitem__("high_quant_type", "bogus"),
     "is not a supported high precision type"),
    ("budget_plus", lambda p: p["report"].__setitem__("budget_params", 5),
     "budget_params does not match"),
    ("total_plus", lambda p: p["report"].__setitem__("total_params", 7),
     "total_params does not match"),
    ("selected_flip", lambda p: p["report"]["groups"][0].__setitem__("selected", True),
     "selected does not match the exact plan"),
    ("phantom", lambda p: p["report"]["groups"][0]["layer_names"].append("ghost"),
     "non-plan layers"),
  ):
    tampered = copy.deepcopy(plan)
    mutate(tampered)
    _assert_rejected(tampered, match, tmp_path, f"all_low_{name}")


def test_bf16_high_report_tampering_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
  """A bf16-high plan binds the report high type to bf16 rather than a native type."""

  _install_cpu_native(monkeypatch)
  plan, _ = _generate(policy="fixed_role", high="bf16")
  assert set(plan["high_layers"].values()) == {"bf16"}
  tampered = copy.deepcopy(plan)
  tampered["report"]["high_quant_type"] = "float8_per_row"
  _assert_rejected(tampered, "does not match the high precision type", tmp_path, "bf16_high")


def test_report_schema_still_requires_a_json_object(monkeypatch: pytest.MonkeyPatch,
                                                    tmp_path) -> None:
  """A non-object report is refused by the plan schema before any report rule runs."""

  _install_cpu_native(monkeypatch)
  plan, _ = _generate(policy="fixed_role")
  for report in ([], "report", 7):
    broken = copy.deepcopy(plan)
    broken["report"] = report
    with pytest.raises(ValueError, match="report must be a JSON object"):
      dump_auto_precision_plan(tmp_path / "broken.json", broken)
    target, _ = _toy_model(seed=31)
    with pytest.raises(ValueError, match="report must be a JSON object"):
      validate_auto_precision_plan(target, _validation_config(plan), broken)


def test_gradient_embedded_report_gate_and_scalars(monkeypatch: pytest.MonkeyPatch,
                                                   tmp_path) -> None:
  """Gradient reports stay behind the bounded schema and the plan accounting checks."""

  from tests.quantization import test_fp4_backend as backend

  backend._ap6_install_cpu_native(monkeypatch)
  model, inputs = backend._ap6_model(backend._AP6Chain, requires_grad=True)
  cache_dit.quantize(model, backend._ap6_config(backend._ap6_calibrate(inputs), budget_ratio=0.5))
  plan = json.loads(json.dumps(model._auto_precision_plan))
  _validate_plan_report_for_replay(plan)
  target, _ = backend._ap6_model(backend._AP6Chain, requires_grad=True)
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "policy": "replay",
                            "plan_path": str(tmp_path / "unused.json")
                          })
  assert validate_auto_precision_plan(target, config, plan) == plan

  def _drop_policy(p):
    p["report"].pop("policy")

  def _fake_policy(p):
    p["report"]["policy"] = "fixed_role"

  def _drop_gradient(p):
    p["report"].pop("gradient")

  def _budget_plus(p):
    p["report"]["budget_params"] += 1

  def _selected_plus(p):
    p["report"]["selected_params"] += 1

  def _total_plus(p):
    p["report"]["total_params"] += 1

  def _flip_group(p):
    p["report"]["groups"][0]["selected"] = not p["report"]["groups"][0]["selected"]

  for name, mutate, match in (
    ("drop_policy", _drop_policy, "bounded gradient schema"),
    ("fake_policy", _fake_policy, "gradient report policy must be"),
    ("drop_gradient", _drop_gradient, "bounded gradient schema"),
    ("budget_plus", _budget_plus, "budget_params does not match"),
    ("selected_plus", _selected_plus, "selected_params does not match"),
    ("total_plus", _total_plus, "total_params does not match"),
    ("flip_group", _flip_group, "selected does not match the exact plan"),
  ):
    tampered = copy.deepcopy(plan)
    mutate(tampered)
    path = tmp_path / f"gradient_{name}.json"
    dump_auto_precision_plan(path, tampered)
    with pytest.raises(ValueError, match=match):
      _validate_plan_report_for_replay(tampered)
    target, _ = backend._ap6_model(backend._AP6Chain, requires_grad=True)
    snapshot = _snapshot(target)
    with pytest.raises(ValueError, match=match):
      replay_auto_precision(target, _replay_config(path))
    _assert_unchanged(target, snapshot)


requires_native_fp4 = pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available()
  or torch.cuda.get_device_capability()[0] != 12,
  reason="cache-dit native NVFP4 needs the CUDA extension on sm120",
)


@requires_native_fp4
def test_component_manifest_rejects_tampered_report_before_layer_replacement(tmp_path) -> None:
  """The manifest loader runs the same report binding before replacing native layers."""

  from cache_dit.quantization.serialization import load_quantized_component
  from cache_dit.quantization.serialization import save_quantized_component
  from tests.quantization.test_serialization import ToyTransformer

  torch.manual_seed(18)
  source = ToyTransformer().cuda()
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                          })
  quantized = quantize(source, config)
  plan = quantized._auto_precision_plan
  assert plan["report"]["groups"]
  component_dir = tmp_path / "auto_precision"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  restore_config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  honest_shell = ToyTransformer()
  honest_plan = dict(manifest["auto_precision"])
  validate_auto_precision_plan_snapshot(honest_shell, restore_config, honest_plan)
  restored = load_quantized_component(ToyTransformer(), component_dir)
  assert restored._auto_precision_plan == plan

  for name, mutate, match in (
    ("budget_plus", lambda report: report.__setitem__("budget_params", report["budget_params"] + 1),
     "budget_params does not match"),
    ("high_quant_type", lambda report: report.__setitem__("high_quant_type", "nvfp4_weight_only"),
     "does not match the high precision type"),
    ("selected_flip", lambda report: report["groups"][0].__setitem__(
      "selected", not report["groups"][0]["selected"]), "selected does not match the exact plan"),
  ):
    tampered = copy.deepcopy(manifest)
    mutate(tampered["auto_precision"]["report"])
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    shell = ToyTransformer()
    snapshot = _snapshot(shell)
    with pytest.raises(ValueError, match=match):
      load_quantized_component(shell, component_dir)
    _assert_unchanged(shell, snapshot)
  manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
