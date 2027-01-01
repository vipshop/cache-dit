"""Snapshot binding coverage for auto-precision checkpoint plans."""

from __future__ import annotations

import copy
import logging

import pytest
import torch
from torch import nn

from cache_dit.quantization import QuantizeConfig, precision_plan, quantize
from cache_dit.quantization.auto_precision_plan import build_auto_precision_plan
from cache_dit.quantization.auto_precision_plan import validate_auto_precision_plan_snapshot
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.fp4.linear import NVFP4Linear
from cache_dit.quantization.fp8.linear import QW8A8Linear
from cache_dit.quantization.precision_plan import collect_auto_meta

_PLAN_LOGGER = "cache_dit.quantization.auto_precision_plan"


class _SnapFakeLinear(nn.Module):
  """CPU forward stand-in returned by patched native ``from_linear`` hooks."""

  def __init__(self, linear: nn.Linear, tag: str) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                               requires_grad=False))

  def forward(self, hidden: torch.Tensor, activation=None) -> torch.Tensor:
    del activation
    return torch.nn.functional.linear(hidden, self.weight, self.bias)


class _SnapFeedForward(nn.Module):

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


class _SnapBlock(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.attn = nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
      setattr(self.attn, name, nn.Linear(dim, dim, bias=(name == "to_q")))
    self.ff = _SnapFeedForward(dim)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    attn = self.attn.to_out(attn)
    return hidden + attn + self.ff(hidden)


class _SnapModel(nn.Module):

  def __init__(self, dim: int = 8, blocks: int = 2) -> None:
    super().__init__()
    self.blocks = nn.ModuleList([_SnapBlock(dim) for _ in range(blocks)])
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


def _install_cpu_native(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    return _SnapFakeLinear(linear, "fp4")

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    return _SnapFakeLinear(linear, "fp8:" + mode)

  monkeypatch.setattr(NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(QW8A8Linear, "from_linear", _fp8)


def _make_model(seed: int = 31, blocks: int = 2) -> nn.Module:
  torch.manual_seed(seed)
  return _SnapModel(blocks=blocks).to(torch.bfloat16).eval()


def _make_meta_model(blocks: int = 2) -> nn.Module:
  with torch.device("meta"):
    model = _SnapModel(blocks=blocks)
  return model.eval()


def _fixed_config(high: str = "float8_per_row", budget: float = 0.5) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        exclude_layers=[],
                        auto_precision={
                          "policy": "fixed_role",
                          "high_quant_type": high,
                          "budget_ratio": budget,
                        })


def _restore_config(config: QuantizeConfig) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type=config.quant_type,
                        regional_quantize=config.regional_quantize,
                        repeated_blocks=config.repeated_blocks,
                        exclude_layers=list(config.exclude_layers or []))


def _generate_fixed_plan(seed: int,
                         *,
                         high: str = "float8_per_row",
                         blocks: int = 2,
                         budget: float = 0.5):
  model = _make_model(seed=seed, blocks=blocks)
  config = _fixed_config(high=high, budget=budget)
  quantize(model, config)
  return model._auto_precision_plan, _restore_config(config)


def _generate_observer_plan(seed: int,
                            *,
                            high: str = "float8_per_row",
                            blocks: int = 2,
                            budget: float = 0.5):
  model = _make_model(seed=seed, blocks=blocks)
  torch.manual_seed(seed + 1)
  inputs = torch.randn(4, 8, dtype=torch.bfloat16)

  def _calibration(module=None, model=None, **kwargs):
    del model, kwargs
    with torch.no_grad():
      module(inputs)

  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          exclude_layers=[],
                          auto_precision={
                            "policy": "observer",
                            "high_quant_type": high,
                            "budget_ratio": budget,
                            "calibration_fn": _calibration,
                          })
  quantize(model, config)
  return model._auto_precision_plan, _restore_config(config)


def test_snapshot_accepts_legal_fixed_role_and_observer_plans(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _install_cpu_native(monkeypatch)
  cases = (
    ("fixed_role", "float8_per_row", 31),
    ("fixed_role", "bf16", 32),
    ("observer", "float8_per_row", 33),
  )
  for policy, high, seed in cases:
    if policy == "fixed_role":
      plan, config = _generate_fixed_plan(seed, high=high, blocks=3)
    else:
      plan, config = _generate_observer_plan(seed, high=high, blocks=3)
    assert plan["high_layers"]
    assert all(quant_type == high for quant_type in plan["high_layers"].values())
    assert plan["report"]["high_quant_type"] == high
    assert all(entry["high_reason"] is None for entry in plan["layer_metadata"].values())
    validated = validate_auto_precision_plan_snapshot(_make_model(seed=seed, blocks=3), config,
                                                      plan)
    assert validated["layer_metadata"] == plan["layer_metadata"]
    meta_shell = _make_meta_model(blocks=3)
    assert meta_shell.blocks[0].attn.to_q.weight.dtype == torch.float32
    assert meta_shell.blocks[0].attn.to_q.weight.is_meta
    validate_auto_precision_plan_snapshot(meta_shell, config, plan)


def test_snapshot_accepts_reportless_and_ambiguous_high_plans(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _install_cpu_native(monkeypatch)
  model = _make_model(seed=41)
  config = _restore_config(_fixed_config())
  metas = collect_auto_meta(model, config, "nvfp4", "float8_per_row")

  high = {"blocks.1.attn.to_q": "float8_per_row", "blocks.1.attn.to_k": "bf16"}
  low = {name: "nvfp4" for name in metas if name not in high}
  reportless = build_auto_precision_plan(model,
                                         metas,
                                         "nvfp4",
                                         high,
                                         low,
                                         report={
                                           "policy": "fixed_role",
                                           "exclude_layers": []
                                         })
  assert "high_quant_type" not in reportless["report"]
  validate_auto_precision_plan_snapshot(_make_model(seed=41), config, reportless)
  validate_auto_precision_plan_snapshot(_make_meta_model(), config, reportless)

  bf16_high = {"blocks.0.attn.to_q": "bf16"}
  bf16_low = {name: "nvfp4" for name in metas if name not in bf16_high}
  plan_bf16 = build_auto_precision_plan(model, metas, "nvfp4", bf16_high, bf16_low, report={})
  tampered_bf16 = copy.deepcopy(plan_bf16)
  tampered_bf16["layer_metadata"]["blocks.0.attn.to_q"]["high_reason"] = "skipped bf16 reason"
  validate_auto_precision_plan_snapshot(_make_model(seed=41), config, tampered_bf16)

  plan_all_low = build_auto_precision_plan(model,
                                           metas,
                                           "nvfp4", {}, {name: "nvfp4"
                                                         for name in metas},
                                           report={})
  tampered_all_low = copy.deepcopy(plan_all_low)
  tampered_all_low["layer_metadata"]["blocks.0.attn.to_q"]["high_reason"] = "ambiguous reason"
  validate_auto_precision_plan_snapshot(_make_model(seed=41), config, tampered_all_low)
  tampered_all_low["layer_metadata"]["blocks.0.attn.to_q"]["candidate_names"] = ["fake"]
  with pytest.raises(ValueError, match="geometry/support changed") as exc:
    validate_auto_precision_plan_snapshot(_make_model(seed=41), config, tampered_all_low)
  assert "candidate_names" in str(exc.value)

  mixed_high = {
    "blocks.0.attn.to_q": "float8_per_row",
    "blocks.0.attn.to_k": "nvfp4_weight_only",
  }
  mixed_low = {name: "nvfp4" for name in metas if name not in mixed_high}
  plan_mixed = build_auto_precision_plan(model, metas, "nvfp4", mixed_high, mixed_low, report={})
  tampered_mixed = copy.deepcopy(plan_mixed)
  tampered_mixed["layer_metadata"]["blocks.0.attn.to_q"]["high_reason"] = "ambiguous multi-type"
  validate_auto_precision_plan_snapshot(_make_model(seed=41), config, tampered_mixed)


def test_snapshot_rejects_tampered_candidate_names(monkeypatch: pytest.MonkeyPatch) -> None:
  _install_cpu_native(monkeypatch)
  plan, config = _generate_fixed_plan(seed=51)
  mutations = (
    lambda p:
    [entry.__setitem__("candidate_names", ["fake"]) for entry in p["layer_metadata"].values()],
    lambda p: p["layer_metadata"]["blocks.0.attn.to_q"].__setitem__(
      "candidate_names", ["blocks.0.attn.to_q", "alias"]),
    lambda p: p["layer_metadata"]["blocks.0.attn.to_q"].__setitem__("candidate_names",
                                                                    ["blocks.1.attn.to_q"]),
  )
  for mutate in mutations:
    tampered = copy.deepcopy(plan)
    mutate(tampered)
    with pytest.raises(ValueError, match="geometry/support changed") as exc:
      validate_auto_precision_plan_snapshot(_make_model(seed=51), config, tampered)
    assert "candidate_names" in str(exc.value)


def test_snapshot_candidate_names_support_tensor_parallel_source_names(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _install_cpu_native(monkeypatch)
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import ActivationLayout
  from cache_dit.distributed.tensor_parallel import ColumnParallelLinear
  from cache_dit.distributed.tensor_parallel import LinearShardSpec
  from cache_dit.distributed.tensor_parallel import TPGroupRuntime

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  runtime = TPGroupRuntime(type("_Group", (), {"group_name": "tp"})())
  model = nn.Module()
  model.col = ColumnParallelLinear(
    nn.Linear(8, 6, bias=True, dtype=torch.bfloat16),
    runtime,
    LinearShardSpec(mode="colwise", full_in_features=8, full_out_features=12),
    ActivationLayout(input_layout="replicate", output_layout="shard_last"),
    source_layer_names=("blocks.0.attn.to_q", "blocks.0.attn.to_k"),
  )
  config = _restore_config(_fixed_config())
  metas = collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  assert list(metas["col"].candidate_names) == ["col", "blocks.0.attn.to_q", "blocks.0.attn.to_k"]
  plan = build_auto_precision_plan(model,
                                   metas,
                                   "nvfp4", {}, {"col": "nvfp4"},
                                   report={
                                     "exclude_layers": [],
                                     "high_quant_type": "float8_per_row"
                                   })
  validate_auto_precision_plan_snapshot(model, config, plan)
  tampered = copy.deepcopy(plan)
  tampered["layer_metadata"]["col"]["candidate_names"] = ["col", "blocks.0.attn.to_q"]
  with pytest.raises(ValueError, match="geometry/support changed") as exc:
    validate_auto_precision_plan_snapshot(model, config, tampered)
  assert "candidate_names" in str(exc.value)


def test_snapshot_rejects_tampered_high_support_flags(monkeypatch: pytest.MonkeyPatch) -> None:
  _install_cpu_native(monkeypatch)
  plan, config = _generate_fixed_plan(seed=61)
  high_name = next(iter(plan["high_layers"]))
  low_name = next(iter(plan["low_layers"]))
  assert plan["layer_metadata"][low_name]["high_reason"] is None
  for name in (high_name, low_name):
    tampered = copy.deepcopy(plan)
    tampered["layer_metadata"][name]["high_reason"] = "TAMPERED support reason"
    with pytest.raises(ValueError, match="geometry/support changed") as exc:
      validate_auto_precision_plan_snapshot(_make_model(seed=61), config, tampered)
    message = str(exc.value)
    assert name in message and "high_reason" in message


def test_snapshot_high_support_checks_bool_not_reason_wording(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _install_cpu_native(monkeypatch)
  model = _make_model(seed=62)
  bad = "blocks.0.attn.to_q"
  model.blocks[0].attn.to_q.weight = nn.Parameter(torch.zeros(8, dtype=torch.bfloat16),
                                                  requires_grad=False)
  config = _restore_config(_fixed_config())
  metas = collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  assert metas[bad].low_reason == "weight is not 2D"
  assert metas[bad].high_reason == "weight is not 2D"
  supported = [name for name, meta in metas.items() if meta.low_reason is None]
  high = {"blocks.1.attn.to_q": "float8_per_row"}
  low = {name: "nvfp4" for name in supported if name not in high}
  plan = build_auto_precision_plan(model,
                                   metas,
                                   "nvfp4",
                                   high,
                                   low,
                                   report={
                                     "exclude_layers": [],
                                     "high_quant_type": "float8_per_row"
                                   })
  assert plan["layer_metadata"][bad]["high_reason"] == "weight is not 2D"
  validate_auto_precision_plan_snapshot(model, config, plan)

  reworded = copy.deepcopy(plan)
  reworded["layer_metadata"][bad]["high_reason"] = "renamed unsupported geometry reason"
  validate_auto_precision_plan_snapshot(model, config, reworded)

  downgraded = copy.deepcopy(plan)
  downgraded["layer_metadata"][bad]["high_reason"] = None
  with pytest.raises(ValueError, match="geometry/support changed") as exc:
    validate_auto_precision_plan_snapshot(model, config, downgraded)
  assert bad in str(exc.value) and "high_reason" in str(exc.value)


def test_snapshot_warns_only_for_extra_shell_candidate_layers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
  _install_cpu_native(monkeypatch)
  plan, config = _generate_fixed_plan(seed=71)
  logger = logging.getLogger(_PLAN_LOGGER)
  logger.addHandler(caplog.handler)
  try:
    caplog.clear()
    validate_auto_precision_plan_snapshot(_make_model(seed=71), config, plan)
    assert not any("extra shell candidate" in rec.getMessage() for rec in caplog.records)
    caplog.clear()
    validated = validate_auto_precision_plan_snapshot(_make_model(seed=71, blocks=3), config, plan)
    messages = [rec.getMessage() for rec in caplog.records]
  finally:
    logger.removeHandler(caplog.handler)
  assert validated["candidate_layers"] == plan["candidate_layers"]
  assert any("6 extra shell candidate" in message and "blocks.2." in message
             for message in messages), messages


def test_snapshot_extra_scan_respects_regional_scope(monkeypatch: pytest.MonkeyPatch) -> None:
  _install_cpu_native(monkeypatch)
  model = _make_model(seed=72)
  config = _restore_config(
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=True,
                   repeated_blocks=["_SnapBlock"],
                   exclude_layers=[]))
  metas = collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  assert "proj_out" not in metas
  high = {"blocks.1.attn.to_q": "float8_per_row"}
  low = {name: "nvfp4" for name in metas if name not in high}
  plan = build_auto_precision_plan(model,
                                   metas,
                                   "nvfp4",
                                   high,
                                   low,
                                   report={
                                     "exclude_layers": [],
                                     "high_quant_type": "float8_per_row"
                                   })
  logger = logging.getLogger(_PLAN_LOGGER)
  records: list[str] = []

  class _Capture(logging.Handler):

    def emit(self, record: logging.LogRecord) -> None:
      records.append(record.getMessage())

  handler = _Capture()
  logger.addHandler(handler)
  try:
    validate_auto_precision_plan_snapshot(_make_model(seed=72), config, plan)
  finally:
    logger.removeHandler(handler)
  assert not any("extra shell candidate" in message for message in records), records


def test_snapshot_warns_but_accepts_filtered_subset_plan(monkeypatch: pytest.MonkeyPatch) -> None:
  _install_cpu_native(monkeypatch)
  model = _make_model(seed=73)
  filtered = QuantizeConfig(backend="cache_dit",
                            quant_type="nvfp4",
                            regional_quantize=False,
                            exclude_layers=[],
                            filter_fn=lambda _inner, name: name.endswith(".to_q"))
  metas = collect_auto_meta(model, filtered, "nvfp4", "float8_per_row")
  assert metas and all(name.endswith(".to_q") for name in metas)
  plan = build_auto_precision_plan(model,
                                   metas,
                                   "nvfp4", {}, {name: "nvfp4"
                                                 for name in metas},
                                   report={
                                     "exclude_layers": [],
                                     "high_quant_type": "float8_per_row"
                                   })
  config = _restore_config(_fixed_config())
  records: list[str] = []

  class _Capture(logging.Handler):

    def emit(self, record: logging.LogRecord) -> None:
      records.append(record.getMessage())

  logger = logging.getLogger(_PLAN_LOGGER)
  handler = _Capture()
  logger.addHandler(handler)
  try:
    validate_auto_precision_plan_snapshot(_make_model(seed=73), config, plan)
  finally:
    logger.removeHandler(handler)
  assert any("extra shell candidate" in message and "to_k" in message
             for message in records), (records)
