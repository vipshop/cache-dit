"""CPU guards for the tp_overlap coverage diagnostics over quantized TP layers.

The diagnostics are pure bookkeeping: they must warn once per scan about collective-bearing
quantized layers that stay on the default collective path, without changing overlap decisions,
public signatures, or the SVDQ fail-closed ``ValueError``.
"""

import dataclasses
import inspect
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import cache_dit.distributed.tp_overlap as tp_overlap_mod
from cache_dit.distributed.tensor_parallel.layers import ColumnParallelLinear
from cache_dit.distributed.tensor_parallel.layers import RowParallelLinear
from cache_dit.kernels.gc_tp import GcTpSession


def _spec(n_pad: int, k_pad: int, mode: str, collective: str) -> SimpleNamespace:
  return SimpleNamespace(n_pad=n_pad, k_pad=k_pad, mode=mode, collective=collective)


def _nvfp4_spec_fn(collective: str) -> SimpleNamespace | None:
  if collective != "all_reduce":
    return None
  return _spec(128, 64, "nvfp4", collective)


def _any_collective_spec(mode: str, n_pad: int = 64, k_pad: int = 64):

  def _spec_fn(collective: str) -> SimpleNamespace:
    return _spec(n_pad, k_pad, mode, collective)

  return _spec_fn


def _quantized_inner(spec_fn=None) -> SimpleNamespace:
  inner = SimpleNamespace(qweight=torch.empty(0))
  if spec_fn is not None:
    inner.tp_overlap_spec = spec_fn
  return inner


def _tp_layer(
  cls: type,
  inner: object,
  *,
  tp_size: int = 2,
  input_layout: str,
  output_layout: str,
  group: object = None,
  full_out: int = 0,
) -> nn.Module:
  layer = object.__new__(cls)
  nn.Module.__init__(layer)
  layer.linear = inner
  layer.runtime = SimpleNamespace(tp_size=tp_size, tp_group=group)
  layer.layout = SimpleNamespace(input_layout=input_layout, output_layout=output_layout)
  layer.shard_spec = SimpleNamespace(full_out_features=full_out, packed_blocks=(full_out or 1, ))
  layer._overlap_plan = None
  return layer


def _ar_layer(inner: object, *, tp_size: int = 2, group: object = None) -> nn.Module:
  return _tp_layer(RowParallelLinear,
                   inner,
                   tp_size=tp_size,
                   input_layout="shard_last",
                   output_layout="replicate",
                   group=group)


def _rs_layer(inner: object, *, group: object = None) -> nn.Module:
  return _tp_layer(RowParallelLinear,
                   inner,
                   tp_size=2,
                   input_layout="shard_last",
                   output_layout="shard_seq",
                   group=group)


def _ag_layer(inner: object, *, group: object = None, full_out: int = 0) -> nn.Module:
  return _tp_layer(ColumnParallelLinear,
                   inner,
                   tp_size=2,
                   input_layout="shard_seq",
                   output_layout="shard_last",
                   group=group,
                   full_out=full_out)


def _bf16_inner(n: int = 8, k: int = 8) -> nn.Linear:
  return nn.Linear(k, n, bias=False, dtype=torch.bfloat16)


class _Toy(nn.Module):

  def __init__(self, **layers: nn.Module) -> None:
    super().__init__()
    for name, layer in layers.items():
      setattr(self, name, layer)


@pytest.fixture
def overlap_env(monkeypatch: pytest.MonkeyPatch):
  monkeypatch.setattr(tp_overlap_mod, "current_platform", SimpleNamespace(device_type="cuda"))
  monkeypatch.setattr(tp_overlap_mod, "_device_error_for_layers", lambda modules: None)
  monkeypatch.setattr(tp_overlap_mod.dist, "is_initialized", lambda: False)
  opened: list[tuple[object, list[tuple[int, int, str, str]]]] = []
  warnings: list[str] = []

  def _fake_open(group, specs, **_kwargs):
    opened.append((group, list(specs)))
    return GcTpSession(SimpleNamespace(close=lambda *_args: None), [],
                       list(range(1,
                                  len(specs) + 1)))

  monkeypatch.setattr(tp_overlap_mod, "open_gc_tp_session", _fake_open)
  monkeypatch.setattr(tp_overlap_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  return SimpleNamespace(opened=opened, warnings=warnings)


def test_all_quantized_layers_covered_emits_no_warning(overlap_env) -> None:
  model = _Toy(
    fp8_ar=_ar_layer(_quantized_inner(_any_collective_spec("per_row"))),
    nvfp4_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn)),
    svdq_ar=_ar_layer(_quantized_inner(_any_collective_spec("svdq_w8a8", 128, 128))),
    tp8_allowed=_ar_layer(_quantized_inner(_any_collective_spec("per_row")), tp_size=8),
  )
  sessions = tp_overlap_mod.enable_tp_overlap([model])
  assert sessions
  assert overlap_env.warnings == []
  assert overlap_env.opened[0][1] == [
    (64, 64, "per_row", "all_reduce"),
    (128, 64, "nvfp4", "all_reduce"),
    (128, 128, "svdq_w8a8", "all_reduce"),
    (64, 64, "per_row", "all_reduce"),
  ]
  tp_overlap_mod.release_tp_overlap(model)


def test_mixed_skips_emit_single_aggregated_warning(overlap_env) -> None:
  model = _Toy(
    nvfp4_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn)),
    nvfp4_rs=_rs_layer(_quantized_inner(_nvfp4_spec_fn)),
    nvfp4_ag=_ag_layer(_quantized_inner(_nvfp4_spec_fn)),
    tp8_svdq=_ar_layer(_quantized_inner(_any_collective_spec("svdq_w8a8")), tp_size=8),
    missing_spec=_ar_layer(_quantized_inner()),
    bf16_aligned=_ar_layer(_bf16_inner()),
    bf16_unaligned=_ar_layer(_bf16_inner(n=6)),
  )
  sessions = tp_overlap_mod.enable_tp_overlap([model])
  assert sessions
  assert len(overlap_env.warnings) == 1
  message = overlap_env.warnings[0]
  assert "covers 2/7 collective TP layers" in message
  assert "1 quantized overlapped, 1 non-quantized overlapped" in message
  assert "4 quantized skipped" in message
  assert "collective_unsupported=2" in message
  assert "missing_tp_overlap_spec=1" in message
  assert "tp8_mode_unsupported=1" in message
  assert "1 non-quantized skipped" in message
  assert "keep the default collective path" in message
  assert "results remain correct" in message
  assert "nvfp4_ag (collective_unsupported)" in message
  assert "nvfp4_rs (collective_unsupported)" in message
  assert "missing_spec (missing_tp_overlap_spec)" in message
  assert "nvfp4_ar (" not in message
  assert model.nvfp4_ar.is_overlap_active()
  assert model.bf16_aligned.is_overlap_active()
  for skipped in ("nvfp4_rs", "nvfp4_ag", "tp8_svdq", "missing_spec", "bf16_unaligned"):
    assert not getattr(model, skipped).is_overlap_active(), skipped
  assert overlap_env.opened[0][1] == [
    (8, 8, "bf16", "all_reduce"),
    (128, 64, "nvfp4", "all_reduce"),
  ]
  tp_overlap_mod.release_tp_overlap(model)


def test_unaligned_bf16_skip_is_not_counted_as_quantized(overlap_env) -> None:
  model = _Toy(bf16_unaligned=_ar_layer(_bf16_inner(n=6)))
  scan = tp_overlap_mod._OverlapScan()
  groups = tp_overlap_mod._collect_entries([model], scan=scan)
  assert groups == {}
  coverage = scan.coverage_for(None)
  assert coverage.collective_layers == 1
  assert coverage.overlapped_layers == 0
  assert coverage.overlapped_quantized == 0
  assert coverage.skipped_non_quantized == 1
  assert coverage.skipped_quantized_reasons == {}
  assert tp_overlap_mod._coverage_warning_message([coverage]) is None

  aligned = _Toy(bf16_aligned=_ar_layer(_bf16_inner()))
  sessions = tp_overlap_mod.enable_tp_overlap([aligned])
  assert sessions and overlap_env.warnings == []
  tp_overlap_mod.release_tp_overlap(aligned)


def test_layers_without_collective_are_not_reported(overlap_env) -> None:
  no_collective = _ag_layer(_quantized_inner(_any_collective_spec("per_row")))
  no_collective.layout.input_layout = "replicate"
  model = _Toy(no_collective=no_collective, nvfp4_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn)))
  sessions = tp_overlap_mod.enable_tp_overlap([model])
  assert sessions and overlap_env.warnings == []
  tp_overlap_mod.release_tp_overlap(model)


def test_svdq_without_spec_still_fails_closed(overlap_env) -> None:
  from cache_dit.quantization.svdquant.wNa4 import SVDQW4A4Linear

  svdq = SVDQW4A4Linear(64, 64, rank=32, bias=False, torch_dtype=torch.bfloat16)
  layer = _ar_layer(svdq)
  with pytest.raises(ValueError, match="tp_overlap does not support SVDQ layer 'svdq'"):
    tp_overlap_mod._entry_for_layer(layer, "svdq")
  model = _Toy(svdq=layer)
  with pytest.raises(ValueError, match="tp_overlap does not support SVDQ layer 'svdq'"):
    tp_overlap_mod.enable_tp_overlap([model])
  assert overlap_env.warnings == []


def test_enable_release_reenable_restarts_counts(overlap_env) -> None:
  model = _Toy(
    nvfp4_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn)),
    nvfp4_rs=_rs_layer(_quantized_inner(_nvfp4_spec_fn)),
  )
  first = tp_overlap_mod.enable_tp_overlap([model])
  assert len(overlap_env.warnings) == 1
  assert "covers 1/2 collective TP layers" in overlap_env.warnings[0]
  tp_overlap_mod.release_tp_overlap(model)
  assert not model.nvfp4_ar.is_overlap_active()
  second = tp_overlap_mod.enable_tp_overlap([model])
  assert second is not first
  assert len(overlap_env.warnings) == 2
  assert overlap_env.warnings[1] == overlap_env.warnings[0]
  tp_overlap_mod.release_tp_overlap(model)


def test_multiple_groups_aggregate_into_one_warning(overlap_env) -> None:
  group_a, group_b = object(), object()
  model = _Toy(
    a_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn), group=group_a),
    a_rs=_rs_layer(_quantized_inner(_nvfp4_spec_fn), group=group_a),
    b_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn), group=group_b),
    b_rs=_rs_layer(_quantized_inner(_nvfp4_spec_fn), group=group_b),
    b_missing=_ar_layer(_quantized_inner(), group=group_b),
  )
  sessions = tp_overlap_mod.enable_tp_overlap([model])
  assert len(sessions) == 2
  assert len(overlap_env.warnings) == 1
  message = overlap_env.warnings[0]
  assert "covers 2/5 collective TP layers" in message
  assert "2 quantized overlapped" in message
  assert "3 quantized skipped" in message
  assert "collective_unsupported=2" in message
  assert "missing_tp_overlap_spec=1" in message
  tp_overlap_mod.release_tp_overlap(model)


def test_tp_overlap_context_reports_skipped_layers_once(overlap_env,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
  calls: list[tuple[object, list[object]]] = []

  @contextmanager
  def _fake_plans(group, requests, **_kwargs):
    calls.append((group, list(requests)))
    yield list(range(11, 11 + len(requests)))

  monkeypatch.setattr(tp_overlap_mod, "gc_tp_plans", _fake_plans)
  model = _Toy(
    nvfp4_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn)),
    nvfp4_rs=_rs_layer(_quantized_inner(_nvfp4_spec_fn)),
    bf16_ar=_ar_layer(_bf16_inner()),
  )
  with tp_overlap_mod.tp_overlap_context(model, row_sizes=[16, 32]):
    assert model.nvfp4_ar.is_overlap_active()
    assert not model.nvfp4_rs.is_overlap_active()
  assert not model.nvfp4_ar.is_overlap_active()
  assert len(overlap_env.warnings) == 1
  message = overlap_env.warnings[0]
  assert "covers 2/3 collective TP layers" in message
  assert "1 quantized overlapped" in message
  assert "1 quantized skipped" in message
  assert "collective_unsupported=1" in message
  assert "nvfp4_rs (collective_unsupported)" in message
  assert len(calls) == 1

  covered = _Toy(nvfp4_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn)))
  with tp_overlap_mod.tp_overlap_context(covered, row_sizes=[16]):
    assert covered.nvfp4_ar.is_overlap_active()
  assert len(overlap_env.warnings) == 1


def test_public_surface_unchanged() -> None:
  assert tp_overlap_mod.__all__ == [
    "enable_tp_overlap",
    "release_tp_overlap",
    "tp_overlap_context",
  ]
  assert list(inspect.signature(tp_overlap_mod.enable_tp_overlap).parameters) == ["transformers"]
  assert list(inspect.signature(tp_overlap_mod.release_tp_overlap).parameters) == ["pipe_or_module"]
  context_params = inspect.signature(tp_overlap_mod.tp_overlap_context).parameters
  assert list(context_params) == ["model", "group", "row_sizes"]
  assert [param.default for param in context_params.values()] == [
    inspect.Parameter.empty,
    None,
    None,
  ]
  assert [field.name for field in dataclasses.fields(tp_overlap_mod._OverlapEntry)] == [
    "spec",
    "is_active",
    "bind",
    "name",
  ]
  entry_params = inspect.signature(tp_overlap_mod._entry_for_layer).parameters
  assert list(entry_params) == ["layer", "name"]
  assert entry_params["name"].default == ""


def test_collect_entries_tolerates_two_arg_entry_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(tp_overlap_mod, "current_platform", SimpleNamespace(device_type="cuda"))
  monkeypatch.setattr(tp_overlap_mod.dist, "is_initialized", lambda: False)
  calls: list[str] = []

  def _stub(layer, name=""):
    calls.append(name)
    return None

  monkeypatch.setattr(tp_overlap_mod, "_entry_for_layer", _stub)
  model = _Toy(nvfp4_rs=_rs_layer(_quantized_inner(_nvfp4_spec_fn)))
  scan = tp_overlap_mod._OverlapScan()
  assert tp_overlap_mod._collect_entries([model], scan=scan) == {}
  assert calls == ["", "nvfp4_rs"]
  coverage = scan.coverage_for(None)
  assert coverage.collective_layers == 1
  assert coverage.skipped_quantized_reasons == {"collective_unsupported": ["nvfp4_rs"]}


def test_inner_is_quantized_detects_supported_backends() -> None:
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear
  from cache_dit.quantization.fp6.linear import FP6Linear
  from cache_dit.quantization.fp8.linear import QW8A8Linear
  from cache_dit.quantization.fp8.linear import QW8A16Linear
  from cache_dit.quantization.mxfp4.linear import MXFP4Linear
  from cache_dit.quantization.svdquant.wNa4 import SVDQW4A4Linear
  from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear

  assert not tp_overlap_mod._inner_is_quantized(None)
  assert not tp_overlap_mod._inner_is_quantized(_bf16_inner())
  assert not tp_overlap_mod._inner_is_quantized(nn.Linear(8, 8, bias=False))
  assert tp_overlap_mod._inner_is_quantized(SimpleNamespace(_is_inner_quantized=True))
  assert tp_overlap_mod._inner_is_quantized(SimpleNamespace(qweight=torch.empty(0)))
  assert tp_overlap_mod._inner_is_quantized(SimpleNamespace(weight_packed=torch.empty(0)))
  fp8_weight = SimpleNamespace(dtype=torch.float8_e4m3fn)
  assert tp_overlap_mod._inner_is_quantized(SimpleNamespace(weight=fp8_weight))

  class Float8Tensor:
    dtype = torch.bfloat16

  assert tp_overlap_mod._inner_is_quantized(SimpleNamespace(weight=Float8Tensor()))
  torchao_linear = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
  torchao_linear._is_inner_quantized = True
  assert tp_overlap_mod._inner_is_quantized(torchao_linear)

  real_layers = [
    QW8A8Linear(64, 64, mode="per_row", bias=False),
    QW8A16Linear(64, 64, mode="per_row", bias=False),
    NVFP4Linear(64, 64, bias=False),
    NVFP4WeightOnlyLinear(64, 64, bias=False),
    FP6Linear(64, 64, bias=False),
    MXFP4Linear(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)),
    SVDQW4A4Linear(64, 64, rank=32, bias=False, torch_dtype=torch.bfloat16),
    SVDQW8A8Linear(64, 64, rank=32, bias=False),
  ]
  for layer in real_layers:
    assert tp_overlap_mod._inner_is_quantized(layer), type(layer).__name__


def test_zero_match_group_is_included_in_coverage_warning(overlap_env) -> None:
  group_a, group_b = object(), object()
  model = _Toy(
    a_ar=_ar_layer(_quantized_inner(_nvfp4_spec_fn), group=group_a),
    b_missing_1=_ar_layer(_quantized_inner(), group=group_b),
    b_missing_2=_ar_layer(_quantized_inner(), group=group_b),
  )
  sessions = tp_overlap_mod.enable_tp_overlap([model])
  assert len(sessions) == 1
  assert len(overlap_env.warnings) == 1
  message = overlap_env.warnings[0]
  assert "covers 1/3 collective TP layers" in message
  assert "1 quantized overlapped, 0 non-quantized overlapped" in message
  assert "2 quantized skipped" in message
  assert "missing_tp_overlap_spec=2" in message
  assert "0 non-quantized skipped" in message
  assert "b_missing_1 (missing_tp_overlap_spec)" in message
  assert "b_missing_2 (missing_tp_overlap_spec)" in message
  assert "a_ar (" not in message
  tp_overlap_mod.release_tp_overlap(model)


def test_scan_warning_counts_skipped_only_groups(overlap_env) -> None:
  group_a, group_b = object(), object()
  model = _Toy(
    a_rs=_rs_layer(_quantized_inner(_nvfp4_spec_fn), group=group_a),
    b_missing_1=_ar_layer(_quantized_inner(), group=group_b),
    b_missing_2=_ar_layer(_quantized_inner(), group=group_b),
  )
  scan = tp_overlap_mod._OverlapScan()
  groups = tp_overlap_mod._collect_entries([model], scan=scan)
  assert groups == {}
  assert len(scan.all_coverages()) == 2
  message = tp_overlap_mod._coverage_warning_message(scan.all_coverages())
  assert message is not None
  assert "covers 0/3 collective TP layers" in message
  assert "0 quantized overlapped, 0 non-quantized overlapped" in message
  assert "3 quantized skipped" in message
  assert "collective_unsupported=1" in message
  assert "missing_tp_overlap_spec=2" in message
  # No eligible entry means enable_tp_overlap/tp_overlap_context keep their fail-closed raise
  # before any coverage warning can be emitted.
  with pytest.raises(ValueError, match="none were found"):
    tp_overlap_mod.enable_tp_overlap([model])
  assert overlap_env.warnings == []
