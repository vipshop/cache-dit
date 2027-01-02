"""Exact auto-precision plans bind the fused-MLP execution switches on replay."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import cache_dit
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.auto_precision_plan import (
  build_auto_precision_plan,
  dump_auto_precision_plan,
  load_auto_precision_plan,
  validate_auto_precision_plan,
  validate_auto_precision_plan_data,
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


def _fake_fused_passes(monkeypatch: pytest.MonkeyPatch):
  calls: list[tuple[bool, bool]] = []

  def _fake(module: nn.Module, config) -> None:
    fp8 = bool(getattr(config, "fp8_fused_mlp", False))
    fp4 = bool(getattr(config, "fp4_fused_mlp", False))
    calls.append((fp8, fp4))
    if fp8:
      module._fp8_fused_mlp_targets = {"gelu_mlp": 1}
    if fp4:
      module._fp4_fused_mlp_targets = {"gelu_mlp": 1}

  import cache_dit.quantization.auto_precision as auto_precision
  import cache_dit.quantization.auto_precision_replay as auto_precision_replay
  import cache_dit.quantization.precision_plan as precision_plan

  monkeypatch.setattr(precision_plan, "apply_fused_passes", _fake)
  monkeypatch.setattr(auto_precision, "apply_fused_passes", _fake)
  monkeypatch.setattr(auto_precision_replay, "apply_fused_passes", _fake)
  return calls


def _install_cpu_native(monkeypatch: pytest.MonkeyPatch) -> None:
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


def _fixed_config(*,
                  quant_type: str = "nvfp4",
                  high: str = "float8_per_row",
                  budget: float = 0.5,
                  fp8_fused_mlp: bool = False,
                  fp4_fused_mlp: bool = False) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type=quant_type,
                        regional_quantize=False,
                        fp8_fused_mlp=fp8_fused_mlp,
                        fp4_fused_mlp=fp4_fused_mlp,
                        auto_precision={
                          "policy": "fixed_role",
                          "high_quant_type": high,
                          "budget_ratio": budget,
                        })


def _calibrate(module, inputs: torch.Tensor) -> None:
  with torch.no_grad():
    module(inputs)


def _observer_config(calibration_fn,
                     *,
                     quant_type: str = "nvfp4",
                     high: str = "float8_per_row",
                     budget: float = 0.5,
                     fp8_fused_mlp: bool = False,
                     fp4_fused_mlp: bool = False) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type=quant_type,
                        regional_quantize=False,
                        fp8_fused_mlp=fp8_fused_mlp,
                        fp4_fused_mlp=fp4_fused_mlp,
                        auto_precision={
                          "policy": "observer",
                          "high_quant_type": high,
                          "budget_ratio": budget,
                          "calibration_fn": calibration_fn,
                        })


def _replay_config(plan,
                   *,
                   fp8_fused_mlp: bool = False,
                   fp4_fused_mlp: bool = False,
                   plan_path: str = "unused.json") -> QuantizeConfig:
  report = plan.get("report")
  excludes = None
  if isinstance(report, dict) and isinstance(report.get("exclude_layers"), list):
    excludes = list(report["exclude_layers"])
  return QuantizeConfig(backend="cache_dit",
                        quant_type=plan["low_quant_type"],
                        regional_quantize=False,
                        exclude_layers=excludes,
                        fp8_fused_mlp=fp8_fused_mlp,
                        fp4_fused_mlp=fp4_fused_mlp,
                        auto_precision={
                          "policy": "replay",
                          "plan_path": plan_path,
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
              hasattr(model, "_is_quantized"), hasattr(model, "_fp8_fused_mlp_targets"),
              hasattr(model, "_fp4_fused_mlp_targets")),
  }


def _assert_unchanged(model: nn.Module, snapshot: dict) -> None:
  assert {
    name: type(module).__name__
    for name, module in model.named_modules()
  } == snapshot["types"]
  assert (hasattr(model, "_auto_precision_plan"), hasattr(model, "_auto_precision_result"),
          hasattr(model, "_is_quantized"), hasattr(model, "_fp8_fused_mlp_targets"),
          hasattr(model, "_fp4_fused_mlp_targets")) == snapshot["flags"]
  assert all(
    torch.equal(value, snapshot["state"][name]) for name, value in model.state_dict().items())


def _generate(monkeypatch: pytest.MonkeyPatch, *, policy: str = "fixed_role", **config_kwargs):
  """Generate one exact plan on CPU fake-quant and return plan plus its source state."""

  _install_cpu_native(monkeypatch)
  fused_calls = _fake_fused_passes(monkeypatch)
  model, inputs = _toy_model(seed=31)
  origin = {name: value.detach().clone() for name, value in model.state_dict().items()}
  if policy == "fixed_role":
    config = _fixed_config(**config_kwargs)
  else:
    config = _observer_config(
      lambda module=None, model=None: _calibrate(module if module is not None else model, inputs),
      **config_kwargs)
  quantize(model, config)
  with torch.no_grad():
    expected = model(inputs).clone()
  plan = json.loads(json.dumps(model._auto_precision_plan))
  return model, inputs, origin, plan, expected, fused_calls


def test_fixed_role_report_records_execution_flags(monkeypatch: pytest.MonkeyPatch) -> None:
  """fixed_role records both fused switches in the plan report (False and True)."""

  model, _, _, plan, _, fused_calls = _generate(monkeypatch)
  assert plan["report"]["execution"] == {"fp8_fused_mlp": False, "fp4_fused_mlp": False}
  assert fused_calls == [(False, False)]
  assert set(plan) == {
    "format_version", "match", "model", "low_quant_type", "high_layers", "low_layers",
    "candidate_layers", "supported_low_layers", "layer_metadata", "fp4_kwargs", "topology", "report"
  }

  model, _, _, plan, _, fused_calls = _generate(monkeypatch, fp4_fused_mlp=True)
  assert plan["report"]["execution"] == {"fp8_fused_mlp": False, "fp4_fused_mlp": True}
  assert fused_calls == [(False, True)]
  assert getattr(model, "_fp4_fused_mlp_targets", None) == {"gelu_mlp": 1}

  model, _, _, plan, _, fused_calls = _generate(monkeypatch,
                                                quant_type="float8_per_row",
                                                high="bf16",
                                                fp8_fused_mlp=True)
  assert plan["report"]["execution"] == {"fp8_fused_mlp": True, "fp4_fused_mlp": False}
  assert fused_calls == [(True, False)]
  assert getattr(model, "_fp8_fused_mlp_targets", None) == {"gelu_mlp": 1}


def test_observer_report_records_execution_flags(monkeypatch: pytest.MonkeyPatch) -> None:
  """Observer records both fused switches and roundtrips through schema validation."""

  _model, _inputs, _origin, plan, _expected, fused_calls = _generate(monkeypatch,
                                                                     policy="observer",
                                                                     fp4_fused_mlp=True)
  assert plan["report"]["execution"] == {"fp8_fused_mlp": False, "fp4_fused_mlp": True}
  assert plan["report"]["policy"] == "observer"
  assert fused_calls == [(False, True)]
  validated = validate_auto_precision_plan_data(plan)
  assert validated["report"]["execution"] == plan["report"]["execution"]


def test_gradient_report_never_records_execution(monkeypatch: pytest.MonkeyPatch) -> None:
  """Gradient plans keep the bounded report schema unchanged (no execution key)."""

  from cache_dit.quantization.auto_precision import _GRADIENT_REPORT_KEYS
  from tests.quantization import test_fp4_backend as backend

  assert "execution" not in _GRADIENT_REPORT_KEYS
  backend._ap6_install_cpu_native(monkeypatch)
  model, inputs = backend._ap6_model(backend._AP6Chain, requires_grad=True)
  cache_dit.quantize(model, backend._ap6_config(backend._ap6_calibrate(inputs), budget_ratio=0.5))
  plan = json.loads(json.dumps(model._auto_precision_plan))
  assert plan["report"]["policy"] == "gradient"
  assert "execution" not in plan["report"]
  assert set(plan["report"]) == set(_GRADIENT_REPORT_KEYS)


def test_validate_plan_execution_direct_matrix() -> None:
  """The private execution validator checks shape and flag equality for every pair."""

  from cache_dit.quantization.auto_precision_plan import _validate_plan_execution

  def _plan(execution):
    return {"report": {"execution": execution}}

  for fp8 in (False, True):
    for fp4 in (False, True):
      planned = {"fp8_fused_mlp": fp8, "fp4_fused_mlp": fp4}
      _validate_plan_execution(SimpleNamespace(fp8_fused_mlp=fp8, fp4_fused_mlp=fp4),
                               _plan(planned))
      for other_fp8 in (False, True):
        for other_fp4 in (False, True):
          if (other_fp8, other_fp4) == (fp8, fp4):
            continue
          with pytest.raises(ValueError, match="execution"):
            _validate_plan_execution(
              SimpleNamespace(fp8_fused_mlp=other_fp8, fp4_fused_mlp=other_fp4), _plan(planned))

  for legacy in ({}, {
      "report": None
  }, {
      "report": {}
  }, {
      "report": {
        "policy": "fixed_role"
      }
  }, {
      "report": {
        "policy": "observer",
        "high_layers": {}
      }
  }):
    _validate_plan_execution(SimpleNamespace(fp8_fused_mlp=True, fp4_fused_mlp=True), legacy)

  malformed = (
    [],
    "execution",
    True,
    {},
    {
      "fp8_fused_mlp": True
    },
    {
      "fp4_fused_mlp": False
    },
    {
      "fp8_fused_mlp": True,
      "fp4_fused_mlp": False,
      "extra": False
    },
    {
      "fp8_fused_mlp": 1,
      "fp4_fused_mlp": False
    },
    {
      "fp8_fused_mlp": 0,
      "fp4_fused_mlp": False
    },
    {
      "fp8_fused_mlp": "true",
      "fp4_fused_mlp": False
    },
    {
      "fp8_fused_mlp": True,
      "fp4_fused_mlp": None
    },
    {
      "fp8_fused_mlp": True,
      "fp4_fused_mlp": "false"
    },
  )
  for bad in malformed:
    with pytest.raises(ValueError, match="execution"):
      _validate_plan_execution(SimpleNamespace(fp8_fused_mlp=True, fp4_fused_mlp=False), _plan(bad))


def test_fp8_fused_plan_replay_requires_matching_flag(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path) -> None:
  """A fused=True fp8 plan only replays with fp8_fused_mlp=True on every entry."""

  _model, inputs, origin, plan, expected, _ = _generate(monkeypatch,
                                                        quant_type="float8_per_row",
                                                        high="bf16",
                                                        fp8_fused_mlp=True)
  assert plan["report"]["execution"] == {"fp8_fused_mlp": True, "fp4_fused_mlp": False}
  plan_path = tmp_path / "fp8-fused.json"
  dump_auto_precision_plan(plan_path, plan)
  loaded = load_auto_precision_plan(plan_path)
  assert loaded["report"]["execution"] == plan["report"]["execution"]

  _install_cpu_native(monkeypatch)
  fused_calls = _fake_fused_passes(monkeypatch)
  matching = _replay_config(plan, fp8_fused_mlp=True, plan_path=str(plan_path))

  fresh, _ = _toy_model(seed=31)
  fresh.load_state_dict(origin)
  assert prepare_auto_precision_replay(fresh, matching, plan=plan) == plan
  fresh, _ = _toy_model(seed=31)
  fresh.load_state_dict(origin)
  replayed = cache_dit.quantize(fresh, matching)
  assert replayed._auto_precision_result["policy"] == "replay"
  assert replayed._auto_precision_result["execution"] == {
    "fp8_fused_mlp": True,
    "fp4_fused_mlp": False
  }
  assert replayed._auto_precision_plan == plan
  assert fused_calls[-1] == (True, False)
  with torch.no_grad():
    assert torch.equal(replayed(inputs), expected)

  mismatch = _replay_config(plan, fp8_fused_mlp=False, plan_path=str(plan_path))
  fused_calls.clear()
  fresh, _ = _toy_model(seed=31)
  fresh.load_state_dict(origin)
  snapshot = _snapshot(fresh)
  with pytest.raises(ValueError, match="fp8_fused_mlp"):
    prepare_auto_precision_replay(fresh, mismatch, plan=plan)
  with pytest.raises(ValueError, match="fp8_fused_mlp"):
    execute_auto_precision_plan(fresh, mismatch, plan)
  with pytest.raises(ValueError, match="fp8_fused_mlp"):
    replay_auto_precision(fresh, mismatch)
  with pytest.raises(ValueError, match="fp8_fused_mlp"):
    cache_dit.quantize(fresh, mismatch)
  assert fused_calls == []
  _assert_unchanged(fresh, snapshot)


def test_fp4_fused_plan_replay_requires_matching_flag(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path) -> None:
  """A fused=True fp4 plan only replays with fp4_fused_mlp=True."""

  _model, inputs, origin, plan, expected, _ = _generate(monkeypatch, fp4_fused_mlp=True)
  assert plan["report"]["execution"] == {"fp8_fused_mlp": False, "fp4_fused_mlp": True}
  plan_path = tmp_path / "fp4-fused.json"
  dump_auto_precision_plan(plan_path, plan)
  loaded = load_auto_precision_plan(plan_path)
  assert loaded["report"]["execution"] == plan["report"]["execution"]

  _install_cpu_native(monkeypatch)
  fused_calls = _fake_fused_passes(monkeypatch)
  mismatch = _replay_config(plan, fp4_fused_mlp=False, plan_path=str(plan_path))
  fresh, _ = _toy_model(seed=31)
  fresh.load_state_dict(origin)
  snapshot = _snapshot(fresh)
  with pytest.raises(ValueError, match="fp4_fused_mlp"):
    prepare_auto_precision_replay(fresh, mismatch, plan=plan)
  with pytest.raises(ValueError, match="fp4_fused_mlp"):
    execute_auto_precision_plan(fresh, mismatch, plan)
  with pytest.raises(ValueError, match="fp4_fused_mlp"):
    replay_auto_precision(fresh, mismatch)
  with pytest.raises(ValueError, match="fp4_fused_mlp"):
    cache_dit.quantize(fresh, mismatch)
  assert fused_calls == []
  _assert_unchanged(fresh, snapshot)

  fresh, _ = _toy_model(seed=31)
  fresh.load_state_dict(origin)
  replayed = replay_auto_precision(
    fresh, _replay_config(plan, fp4_fused_mlp=True, plan_path=str(plan_path)))
  assert replayed._auto_precision_result["execution"] == {
    "fp8_fused_mlp": False,
    "fp4_fused_mlp": True
  }
  assert fused_calls[-1] == (False, True)
  with torch.no_grad():
    assert torch.equal(replayed(inputs), expected)


def test_legacy_plans_without_execution_keep_old_replay_behavior(monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path) -> None:
  """Plans without report.execution replay with either fused flag (backward compatible)."""

  _model, inputs, origin, plan, expected, _ = _generate(monkeypatch)
  legacy = copy.deepcopy(plan)
  legacy["report"].pop("execution")
  path = tmp_path / "legacy.json"
  dump_auto_precision_plan(path, legacy)
  loaded = load_auto_precision_plan(path)
  assert "execution" not in loaded["report"]

  _install_cpu_native(monkeypatch)
  _fake_fused_passes(monkeypatch)
  forms = {
    "no_execution": legacy,
    "empty_report": {
      **copy.deepcopy(legacy), "report": {}
    },
    "no_report": {
      key: value
      for key, value in legacy.items() if key != "report"
    },
  }
  for name, variant in forms.items():
    for fp4 in (False, True):
      config = _replay_config(variant, fp4_fused_mlp=fp4, plan_path=str(path))
      fresh, _ = _toy_model(seed=31)
      fresh.load_state_dict(origin)
      assert validate_auto_precision_plan(fresh, config, variant) == variant
      validate_auto_precision_plan_snapshot(fresh, config, variant)
      assert prepare_auto_precision_replay(fresh, config, plan=variant) == variant
      replayed = replay_auto_precision(fresh, config, plan=variant)
      assert replayed._auto_precision_plan == variant
      with torch.no_grad():
        assert torch.equal(replayed(inputs), expected)
      assert hasattr(replayed, "_fp4_fused_mlp_targets") == fp4, (name, fp4)


@pytest.mark.parametrize("bad_execution", [
  [],
  "execution",
  True,
  {},
  {
    "fp8_fused_mlp": True
  },
  {
    "fp8_fused_mlp": True,
    "fp4_fused_mlp": False,
    "extra": True
  },
  {
    "fp8_fused_mlp": 1,
    "fp4_fused_mlp": False
  },
  {
    "fp8_fused_mlp": "true",
    "fp4_fused_mlp": False
  },
  {
    "fp8_fused_mlp": True,
    "fp4_fused_mlp": None
  },
])
def test_tampered_execution_rejected_on_binding_and_replay(monkeypatch: pytest.MonkeyPatch,
                                                           tmp_path, bad_execution) -> None:
  """A malformed report.execution is refused before any module mutation."""

  _model, _inputs, origin, plan, _expected, _calls = _generate(monkeypatch)
  tampered = copy.deepcopy(plan)
  tampered["report"]["execution"] = bad_execution
  path = tmp_path / "bad-execution.json"
  dump_auto_precision_plan(path, tampered)
  loaded = load_auto_precision_plan(path)
  config = _replay_config(tampered, plan_path=str(path))
  fresh, _ = _toy_model(seed=31)
  fresh.load_state_dict(origin)
  snapshot = _snapshot(fresh)
  with pytest.raises(ValueError, match="execution"):
    prepare_auto_precision_replay(fresh, config, plan=tampered)
  with pytest.raises(ValueError, match="execution"):
    execute_auto_precision_plan(fresh, config, tampered)
  with pytest.raises(ValueError, match="execution"):
    validate_auto_precision_plan(fresh, config, tampered)
  with pytest.raises(ValueError, match="execution"):
    validate_auto_precision_plan_snapshot(fresh, config, tampered)
  with pytest.raises(ValueError, match="execution"):
    cache_dit.quantize(fresh, config)
  _assert_unchanged(fresh, snapshot)
  assert loaded["report"]["execution"] == bad_execution


def test_binding_entry_points_reject_mismatched_execution(monkeypatch: pytest.MonkeyPatch) -> None:
  """validate_auto_precision_plan and snapshot use the caller/restored config flags."""

  _model, _inputs, origin, plan, _expected, _calls = _generate(monkeypatch)
  _install_cpu_native(monkeypatch)
  fresh, _ = _toy_model(seed=31)
  fresh.load_state_dict(origin)
  matching = _replay_config(plan, fp4_fused_mlp=False)
  assert validate_auto_precision_plan(fresh, matching, plan) == plan
  validate_auto_precision_plan_snapshot(fresh, matching, plan)

  mismatched = _replay_config(plan, fp4_fused_mlp=True)
  snapshot = _snapshot(fresh)
  with pytest.raises(ValueError, match="execution"):
    validate_auto_precision_plan(fresh, mismatched, plan)
  with pytest.raises(ValueError, match="execution"):
    validate_auto_precision_plan_snapshot(fresh, mismatched, plan)
  _assert_unchanged(fresh, snapshot)


def test_plan_built_manually_records_execution_and_rejects_mismatch(monkeypatch: pytest.MonkeyPatch,
                                                                    tmp_path) -> None:
  """A hand-built plan with execution binds the replay config before module checks."""

  from cache_dit.quantization.precision_plan import collect_auto_meta

  _install_cpu_native(monkeypatch)
  model, _ = _toy_model(seed=53)
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  metas = collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  eligible = sorted(name for name, meta in metas.items() if meta.low_reason is None)
  high = {eligible[-1]: "float8_per_row"}
  low = {name: "nvfp4" for name in eligible[:-1]}
  report = {
    "policy": "fixed_role",
    "high_layers": high,
    "low_layers": low,
    "low_quant_type": "nvfp4",
    "high_quant_type": "float8_per_row",
    "exclude_layers": [],
    "execution": {
      "fp8_fused_mlp": False,
      "fp4_fused_mlp": False
    },
  }
  plan = build_auto_precision_plan(model, metas, "nvfp4", high, low, report=report)
  assert plan["report"]["execution"] == {"fp8_fused_mlp": False, "fp4_fused_mlp": False}
  path = tmp_path / "manual.json"
  dump_auto_precision_plan(path, plan)
  fresh, _ = _toy_model(seed=53)
  snapshot = _snapshot(fresh)
  replay_config = _replay_config(plan, fp4_fused_mlp=True, plan_path=str(path))
  with pytest.raises(ValueError, match="fp4_fused_mlp"):
    prepare_auto_precision_replay(fresh, replay_config, plan=plan)
  _assert_unchanged(fresh, snapshot)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                   reason="the native fused path requires CUDA")
requires_native_fp8 = pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available()
  or torch.cuda.get_device_capability()[0] != 12,
  reason="cache-dit native FP8 fused MLP needs the CUDA extension on sm120",
)


class FeedForward(nn.Module):
  """Same shape as diffusers ``FeedForward`` so the native FP8 fused pass matches it."""

  def __init__(self, dim: int = 128, hidden: int = 256) -> None:
    super().__init__()
    self.net = nn.ModuleList([
      nn.GELU(approximate="tanh"),
      nn.Identity(),
      nn.Linear(hidden, dim, bias=True),
    ])
    self.net[0].proj = nn.Linear(dim, hidden, bias=True)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    hidden = self.net[0](self.net[0].proj(hidden))
    return self.net[2](hidden)


class _FusedBlock(nn.Module):

  def __init__(self, dim: int = 128) -> None:
    super().__init__()
    self.attn = nn.Module()
    for name in ("to_q", "to_k", "to_v"):
      setattr(self.attn, name, nn.Linear(dim, dim, bias=False))
    self.attn.to_out = nn.Linear(dim, dim, bias=False)
    self.ff = FeedForward(dim, dim * 2)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    attn = self.attn.to_out(attn)
    return hidden + attn + self.ff(hidden)


class _FusedToy(nn.Module):

  def __init__(self, dim: int = 128) -> None:
    super().__init__()
    self.transformer_blocks = nn.ModuleList([_FusedBlock(dim), _FusedBlock(dim)])
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    for block in self.transformer_blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


def _fused_toy(seed: int = 41):
  torch.manual_seed(seed)
  model = _FusedToy().cuda().to(torch.bfloat16).eval()
  inputs = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda")
  return model, inputs


def _fused_config(*, fp8_fused_mlp: bool) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type="float8_per_row",
                        regional_quantize=False,
                        fp8_fused_mlp=fp8_fused_mlp,
                        auto_precision={
                          "policy": "fixed_role",
                          "high_quant_type": "float8_weight_only",
                          "budget_ratio": 0.5,
                        })


@requires_native_fp8
@pytest.mark.parametrize("fp8_fused_mlp", [True, False])
def test_native_fp8_fused_component_roundtrip(tmp_path, fp8_fused_mlp: bool) -> None:
  """Fused and unfused auto-precision checkpoints save and load twice without rejection."""

  from cache_dit.quantization.serialization import (
    load_quantized_component,
    save_quantized_component,
  )

  torch.manual_seed(41)
  source, _ = _fused_toy(seed=41)
  source_state = {name: value.detach().clone() for name, value in source.state_dict().items()}
  inputs = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda")
  config = _fused_config(fp8_fused_mlp=fp8_fused_mlp)
  quantized = quantize(source, config)
  plan = quantized._auto_precision_plan
  assert plan["report"]["execution"] == {
    "fp8_fused_mlp": fp8_fused_mlp,
    "fp4_fused_mlp": False,
  }
  targets = getattr(quantized, "_fp8_fused_mlp_targets", None)
  if fp8_fused_mlp:
    assert targets and targets["gelu_mlp"] >= 1, targets
  else:
    assert targets is None
  with torch.no_grad():
    expected = quantized(inputs).clone()

  component_dir = tmp_path / f"fused_{fp8_fused_mlp}"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  assert manifest["quantize_config"]["fp8_fused_mlp"] is fp8_fused_mlp
  assert manifest["auto_precision"] == plan

  for _round in range(2):
    shell = _FusedToy().cuda().to(torch.bfloat16).eval()
    shell.load_state_dict(source_state)
    restored = load_quantized_component(shell, component_dir)
    assert restored._auto_precision_plan == plan
    assert restored._auto_precision_result["execution"] == plan["report"]["execution"]
    assert getattr(restored, "_fp8_fused_mlp_targets", None) == targets
    with torch.no_grad():
      assert torch.equal(restored(inputs), expected)

  if fp8_fused_mlp:
    shell = _FusedToy().cuda().to(torch.bfloat16).eval()
    shell.load_state_dict(source_state)
    before = {name: value.detach().clone() for name, value in shell.state_dict().items()}
    mismatch = QuantizeConfig(backend="cache_dit",
                              quant_type="float8_per_row",
                              regional_quantize=False,
                              fp8_fused_mlp=False,
                              auto_precision={
                                "policy": "replay",
                                "plan_path": str(tmp_path / "unused.json"),
                              })
    with pytest.raises(ValueError, match="fp8_fused_mlp"):
      replay_auto_precision(shell, mismatch, plan=plan)
    assert all(
      type(module) is nn.Linear for module in shell.modules() if isinstance(module, nn.Linear))
    assert all(torch.equal(value, before[name]) for name, value in shell.state_dict().items())
    assert not hasattr(shell, "_auto_precision_plan")


@requires_native_fp8
def test_native_fp8_fused_matches_unfused_and_replays_bit_exact() -> None:
  """Fused forward matches the unfused reference and a matching plan replay."""

  torch.manual_seed(43)
  base, inputs = _fused_toy(seed=43)
  reference = _FusedToy().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(base.state_dict())
  fused = _FusedToy().cuda().to(torch.bfloat16).eval()
  fused.load_state_dict(base.state_dict())
  quantize(reference, _fused_config(fp8_fused_mlp=False))
  quantize(fused, _fused_config(fp8_fused_mlp=True))
  targets = getattr(fused, "_fp8_fused_mlp_targets", None)
  assert targets and targets.get("gelu_mlp", 0) >= 1, targets
  with torch.no_grad():
    expected = reference(inputs).clone()
    actual = fused(inputs).clone()
  assert torch.equal(actual, expected)

  plan = fused._auto_precision_plan
  fresh, replay_inputs = _fused_toy(seed=43)
  replay_config = QuantizeConfig(backend="cache_dit",
                                 quant_type="float8_per_row",
                                 regional_quantize=False,
                                 fp8_fused_mlp=True,
                                 auto_precision={
                                   "policy": "replay",
                                   "plan_path": "unused.json",
                                 })
  replayed = replay_auto_precision(fresh, replay_config, plan=plan)
  assert replayed._auto_precision_plan == plan
  assert getattr(replayed, "_fp8_fused_mlp_targets", None) == targets
  with torch.no_grad():
    assert torch.equal(replayed(replay_inputs), expected)


@requires_native_fp8
def test_manifest_execution_tamper_rejected_before_layer_replacement(tmp_path) -> None:
  """A checkpoint manifest whose recorded fused flag disagrees is refused on load."""

  from cache_dit.quantization.serialization import (
    load_quantized_component,
    save_quantized_component,
  )

  torch.manual_seed(47)
  source, _ = _fused_toy(seed=47)
  source_state = {name: value.detach().clone() for name, value in source.state_dict().items()}
  config = _fused_config(fp8_fused_mlp=True)
  quantized = quantize(source, config)
  component_dir = tmp_path / "fused_tamper"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

  for label, mutate in (
    ("config_flag", lambda data: data["quantize_config"].__setitem__("fp8_fused_mlp", False)),
    ("plan_execution",
     lambda data: data["auto_precision"]["report"]["execution"].__setitem__("fp8_fused_mlp", False)
     ),
  ):
    tampered = copy.deepcopy(manifest)
    mutate(tampered)
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    shell = _FusedToy().cuda().to(torch.bfloat16).eval()
    shell.load_state_dict(source_state)
    snapshot = _snapshot(shell)
    with pytest.raises(ValueError, match="fp8_fused_mlp|execution"):
      load_quantized_component(shell, component_dir)
    assert all(
      type(module) is nn.Linear for module in shell.modules()
      if isinstance(module, nn.Linear)), label
    assert not hasattr(shell, "_is_quantized"), label
    _assert_unchanged(shell, snapshot)
  manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


class _StreamingCheckpointToy(nn.Module):
  """Unsharded meta toy with one low and one high precision streaming candidate."""

  def __init__(self) -> None:
    super().__init__()
    self.col = nn.Linear(8, 12, bias=True, device="meta", dtype=torch.bfloat16)
    self.rep = nn.Linear(8, 8, bias=True, device="meta", dtype=torch.bfloat16)


def _streaming_recorded_plan(source_report: dict | None) -> tuple[dict, dict, dict]:
  from cache_dit.quantization.precision_plan import LayerMeta
  from cache_dit.quantization.streaming.exact_plan import (
    _recorded_checkpoint_plan,
    validate_streaming_exact_plan,
  )

  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)
  metas = {
    "col":
    LayerMeta(full_name="col",
              candidate_names=("col", ),
              num_params=12 * 8,
              leaf_name="col",
              parent_path="",
              weight_shape=(12, 8),
              shard_mode=None,
              tp_size=1,
              has_bias=True),
    "rep":
    LayerMeta(full_name="rep",
              candidate_names=("rep", ),
              num_params=8 * 8,
              leaf_name="rep",
              parent_path="",
              weight_shape=(8, 8),
              shard_mode=None,
              tp_size=1,
              has_bias=True),
  }
  class_ref = f"{_StreamingCheckpointToy.__module__}:{_StreamingCheckpointToy.__qualname__}"
  source_plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": class_ref,
      "candidate_fingerprint": "1" * 64,
    },
    "low_quant_type": "float8_per_row",
    "high_layers": {
      "rep": "float8_weight_only"
    },
    "low_layers": {
      "col": "float8_per_row"
    },
    "candidate_layers": ["col", "rep"],
    "supported_low_layers": ["col", "rep"],
    "topology": {
      "world_size": 1
    },
  }
  if source_report is not None:
    source_plan["report"] = source_report
  resolved = validate_streaming_exact_plan(source_plan)
  recorded = _recorded_checkpoint_plan(resolved,
                                       metas,
                                       shell=_StreamingCheckpointToy(),
                                       config=config,
                                       tp_size=1)
  return config, resolved, recorded


@pytest.mark.parametrize("flags", [
  {
    "fp8_fused_mlp": True,
    "fp4_fused_mlp": False
  },
  {
    "fp8_fused_mlp": False,
    "fp4_fused_mlp": True
  },
])
def test_streaming_recorded_plan_rebinds_fused_execution_and_loads(flags: dict) -> None:
  """Streaming checkpoints record their own unfused execution flags, not the source plan's."""

  from cache_dit.quantization.auto_precision_plan import _validate_plan_execution
  from cache_dit.quantization.serialization import _config_snapshot, _restore_config

  source_report = {"policy": "fixed_role", "execution": dict(flags)}
  config, resolved, recorded = _streaming_recorded_plan(source_report)
  assert resolved["report"]["execution"] == flags
  assert resolved["report"] == {"policy": "fixed_role", "execution": flags}
  assert source_report == {"policy": "fixed_role", "execution": flags}
  assert recorded["report"]["policy"] == "fixed_role"
  assert recorded["report"]["execution"] == {"fp8_fused_mlp": False, "fp4_fused_mlp": False}
  assert validate_auto_precision_plan_data(recorded) == recorded

  snapshot = _config_snapshot(config)
  assert snapshot["fp8_fused_mlp"] is False and snapshot["fp4_fused_mlp"] is False
  restored = _restore_config(snapshot)
  _validate_plan_execution(restored, recorded)
  assert validate_auto_precision_plan_snapshot(_StreamingCheckpointToy(),
                                               restored,
                                               recorded,
                                               topology={"world_size": 1}) == recorded
  stale = copy.deepcopy(recorded)
  stale["report"] = copy.deepcopy(resolved["report"])
  with pytest.raises(ValueError, match="execution mismatch"):
    _validate_plan_execution(restored, stale)


@pytest.mark.parametrize("source_report", [{"policy": "observer"}, None])
def test_streaming_recorded_plan_without_source_execution_stays_loadable(
    source_report: dict | None) -> None:
  """Legacy source plans without execution keep their recorded report and still load."""

  from cache_dit.quantization.auto_precision_plan import _validate_plan_execution
  from cache_dit.quantization.serialization import _config_snapshot, _restore_config

  config, resolved, recorded = _streaming_recorded_plan(source_report)
  expected = dict(source_report) if source_report is not None else {}
  assert resolved.get("report", {}) == expected
  assert recorded["report"] == expected
  assert validate_auto_precision_plan_data(recorded) == recorded
  restored = _restore_config(_config_snapshot(config))
  _validate_plan_execution(restored, recorded)
  assert validate_auto_precision_plan_snapshot(_StreamingCheckpointToy(),
                                               restored,
                                               recorded,
                                               topology={"world_size": 1}) == recorded


# On CPU-only runners the compiled extension / torchao are unavailable, so QuantizeConfig's
# construction-time platform gate rejects config-only test fixtures. Treat those backends as
# supported on CPU only; real GPU runs always take the passthrough branch.
def _mock_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch

  if torch.cuda.is_available():
    return
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


@pytest.fixture(autouse=True)
def _mock_quant_backend_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  _mock_platform_support(monkeypatch)
