"""Tests for ``budget_ratio=0`` explicit all-low auto-precision plans."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
from cache_dit.cli.quantize import build_quantize_config
from cache_dit.launch_config import load_launch_config
from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.auto_precision_plan import (
  dump_auto_precision_plan,
  load_auto_precision_plan,
  validate_auto_precision_plan_data,
)
from cache_dit.quantization.backend import QuantizeBackend

DEFAULT_HIGH = "float8_per_row"


@pytest.fixture
def allow_native(monkeypatch):
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


class _FakeQuantLinear(nn.Module):

  def __init__(self, linear, tag):
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                               requires_grad=False))

  def forward(self, hidden):
    return torch.nn.functional.linear(hidden, self.weight, self.bias)


class _Block(nn.Module):

  def __init__(self, dim=8):
    super().__init__()
    self.attn = nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
      setattr(self.attn, name, nn.Linear(dim, dim, bias=(name == "to_q")))
    self.ff = nn.Module()
    self.ff.net = nn.ModuleList([nn.Linear(dim, dim * 2), nn.Linear(dim * 2, dim)])

  def forward(self, hidden):
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    return hidden + self.attn.to_out(attn) + self.ff.net[1](self.ff.net[0](hidden))


class _Model(nn.Module):

  def __init__(self, dim=8, nblocks=2):
    super().__init__()
    self.embed = nn.Linear(dim, dim)
    self.blocks = nn.ModuleList([_Block(dim) for _ in range(nblocks)])
    self.modulation = nn.Linear(dim, dim)
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self, hidden):
    hidden = self.embed(hidden)
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(self.modulation(hidden))


def _toy_model():
  torch.manual_seed(7)
  model = _Model().to(torch.bfloat16)
  model._repeated_blocks = ["_Block"]
  return model


@pytest.fixture
def fake_native(monkeypatch):
  from cache_dit.quantization import precision_plan
  from cache_dit.quantization.fp4 import linear as fp4_linear_mod
  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del quantize_device, weight_scale_search
    return _FakeQuantLinear(linear, "fp4")

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del quantize_device
    return _FakeQuantLinear(linear, "fp8:" + str(mode))

  monkeypatch.setattr(fp4_linear_mod.NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(fp4_linear_mod.NVFP4WeightOnlyLinear, "from_linear", _fp4)
  monkeypatch.setattr(fp8_linear_mod.QW8A8Linear, "from_linear", _fp8)
  monkeypatch.setattr(fp8_linear_mod.QW8A16Linear, "from_linear", _fp8)


def _fixed_role(ratio,
                *,
                quant_type="nvfp4",
                high_quant_type=DEFAULT_HIGH,
                budget_scope="eligible",
                regional_quantize=True,
                exclude_layers=None):
  return QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    regional_quantize=regional_quantize,
    exclude_layers=["embed", "modulation"] if exclude_layers is None else exclude_layers,
    auto_precision={
      "policy": "fixed_role",
      "high_quant_type": high_quant_type,
      "budget_ratio": ratio,
      "budget_scope": budget_scope,
    },
  )


def test_budget_ratio_accepts_zero_and_rejects_invalid_values(allow_native):
  for value in (0, 0.0, 1e-6, 0.25, 1, 1.0):
    config = _fixed_role(value)
    resolved = config.get_auto_precision()
    assert resolved["budget_ratio"] == float(value)
    assert isinstance(resolved["budget_ratio"], float)
  default = QuantizeConfig(backend="cache_dit",
                           quant_type="nvfp4",
                           auto_precision={
                             "policy": "fixed_role",
                             "high_quant_type": DEFAULT_HIGH
                           })
  assert default.get_auto_precision()["budget_ratio"] == 0.2
  for value in (-0.1, -1e-9, 1.0001, 2, float("nan"), float("inf"), float("-inf")):
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
      _fixed_role(value)
  for value in (True, False):
    with pytest.raises(TypeError, match="budget_ratio"):
      _fixed_role(value)


def test_budget_ratio_zero_cli_string_and_yaml_mapping(allow_native):
  parser = get_base_args(parse=False)
  args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config",
      "nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=float8_per_row+"
      "budget_ratio=0",
    ]))
  config = build_quantize_config(args)
  assert config.get_auto_precision()["budget_ratio"] == 0.0

  launch = load_launch_config({
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "fixed_role",
        "high_quant_type": DEFAULT_HIGH,
        "budget_ratio": 0,
      },
    }
  })
  from_yaml = launch.cache_kwargs()["quantize_config"]
  assert from_yaml.get_auto_precision()["budget_ratio"] == 0.0
  args = parser.parse_args([])
  args.launch_config = launch
  args = maybe_postprocess_args(args)
  assert build_quantize_config(args).get_auto_precision()["budget_ratio"] == 0.0


def test_fixed_role_budget_zero_matches_tiny_budget_and_replays(fake_native, tmp_path):
  model_zero = _toy_model()
  quantize(model_zero, _fixed_role(0))
  plan_zero = model_zero._auto_precision_plan
  model_tiny = _toy_model()
  quantize(model_tiny, _fixed_role(1e-6))
  plan_tiny = model_tiny._auto_precision_plan

  assert plan_zero["high_layers"] == {}
  assert sorted(plan_zero["low_layers"]) == sorted(plan_zero["supported_low_layers"])
  assert plan_zero["report"]["budget_ratio"] == 0.0
  assert plan_zero["report"]["selected_params"] == 0
  assert plan_zero["report"]["budget_params"] == 0
  assert plan_zero["report"]["policy"] == "fixed_role"
  assert plan_tiny["high_layers"] == {}
  for key in ("high_layers", "low_layers", "supported_low_layers", "candidate_layers",
              "layer_metadata"):
    assert plan_zero[key] == plan_tiny[key], key
  for key in ("selected_params", "budget_params", "total_params", "eligible_params", "budget_base"):
    assert plan_zero["report"][key] == plan_tiny["report"][key], key
  validate_auto_precision_plan_data(plan_zero)

  path = tmp_path / "plan_budget_zero.json"
  dump_auto_precision_plan(path, plan_zero)
  loaded = load_auto_precision_plan(path)
  assert loaded["report"]["budget_ratio"] == 0.0
  assert loaded["high_layers"] == {}

  replay_model = _toy_model()
  replay_config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=True,
    exclude_layers=["embed", "modulation"],
    auto_precision={
      "policy": "replay",
      "plan_path": str(path)
    },
  )
  quantize(replay_model, replay_config)
  assert sorted(getattr(replay_model, "_fp4_quantized_layers",
                        ())) == sorted(plan_zero["low_layers"])
  assert not getattr(replay_model, "_fp8_quantized_layers", ())
  assert replay_model._auto_precision_plan["report"]["budget_ratio"] == 0.0

  inputs = torch.randn(3, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(11))
  with torch.no_grad():
    out_zero = model_zero(inputs)
    out_tiny = model_tiny(inputs)
    out_replay = replay_model(inputs)
  assert torch.equal(out_zero, out_tiny)
  assert torch.equal(out_zero, out_replay)
  assert torch.isfinite(out_zero).all()


def test_fixed_role_budget_zero_with_total_scope_and_fp8_base(fake_native):
  model = _toy_model()
  quantize(
    model,
    _fixed_role(0,
                quant_type="float8_per_row",
                high_quant_type="float8_per_tensor",
                budget_scope="total"))
  plan = model._auto_precision_plan
  assert plan["high_layers"] == {}
  assert plan["low_layers"] and all(q == "float8_per_row" for q in plan["low_layers"].values())
  assert plan["report"]["budget_ratio"] == 0.0
  assert plan["report"]["budget_scope"] == "total"
  assert plan["report"]["selected_params"] == 0
  assert plan["report"]["budget_params"] == 0
  assert sorted(getattr(model, "_fp8_quantized_layers", ())) == sorted(plan["low_layers"])


def test_observer_budget_zero_still_requires_calibration_fn(allow_native):
  with pytest.raises(ValueError, match="calibration_fn"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   auto_precision={
                     "policy": "observer",
                     "high_quant_type": DEFAULT_HIGH,
                     "budget_ratio": 0,
                   })


def test_observer_budget_zero_with_callback_selects_no_high(fake_native):
  inputs = torch.randn(3, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(13))
  calls = []

  def calibrate(module):
    calls.append(1)
    with torch.no_grad():
      module(inputs)

  model = _toy_model()
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=True,
    exclude_layers=["embed", "modulation"],
    auto_precision={
      "policy": "observer",
      "high_quant_type": DEFAULT_HIGH,
      "budget_ratio": 0,
      "calibration_fn": calibrate,
    },
  )
  quantize(model, config)
  assert calls == [1]
  plan = model._auto_precision_plan
  assert plan["high_layers"] == {}
  assert plan["report"]["budget_ratio"] == 0.0
  assert plan["report"]["selected_params"] == 0


def test_legacy_dtensor_bf16_rejection_message_recommends_budget_zero(monkeypatch):
  from cache_dit.quantization import auto_precision

  monkeypatch.setattr(auto_precision, "_legacy_dtensor_candidates", lambda *a, **k: ["q"])
  model = _toy_model()
  surface = SimpleNamespace(native_wrappers=())
  with pytest.raises(NotImplementedError) as exc:
    auto_precision._reject_legacy_bf16_high(model, {}, surface, high_type="bf16")
  message = str(exc.value)
  assert ("high_quant_type='bf16' is rejected for legacy DTensor layers even when the budget "
          "would select no group") in message
  assert "budget_ratio=0" in message
  assert "small enough" not in message
  auto_precision._reject_legacy_bf16_high(model, {}, surface, high_type="float8_per_row")
  with pytest.raises(NotImplementedError, match="budget would select no group"):
    auto_precision._reject_legacy_bf16_high(model, {}, surface, high_layers={"q": "bf16"})


def test_budget_docs_describe_inclusive_range_and_zero_all_low():
  from pathlib import Path

  quant_md = (Path(__file__).resolve().parents[2] /
              "docs/user_guide/QUANTIZATION.md").read_text(encoding="utf-8")
  assert "`budget_ratio` defaults to `0.2` in `[0, 1]`" in quant_md
  assert "small enough that no group fits" not in quant_md
  assert "`budget_ratio=0`" in quant_md
  assert "explicit all-low plan" in quant_md
