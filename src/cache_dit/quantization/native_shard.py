"""Local-shard lifecycle and online quantization helpers for native TP on DTensor models.

The native quantized modules (``QW8A8Linear`` / ``NVFP4Linear``) keep packed buffers instead of a
``weight`` parameter, so DTensor cannot shard them. For serialized checkpoints the loader densifies
them to bf16, the regular TP plan shards those weights, and each rank re-quantizes its local shard
with the native kernels. For online quantization after TP sharding, :func:`quantize_fp4_linear`
quantizes each rank's local ``DTensor`` shard directly into the same local-shard modules.

This module serves the default legacy PyTorch DTensor TP path; the native zero-DTensor TP runtime
uses ``quantization/shard.py`` for its corresponding helpers.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..logger import init_logger
from .fp4 import linear as fp4_linear_mod
from .fp4.linear import NVFP4Linear
from .fp4.linear import NVFP4WeightOnlyLinear
from .fp4.passes import apply_fused_mlp_passes as apply_fp4_fused_mlp_passes
from .fp8.dtensor import quantize_fp8_linear
from .fp8.linear import QW8A8Linear
from .fp8.passes import apply_fused_mlp_passes as apply_fp8_fused_mlp_passes
from .shard import (
  TpShardLinearMixin,
  finalize_non_rowwise_output,
  localize_linear,
  prepare_non_rowwise_input,
  slice_rowwise_input,
)

logger = init_logger(__name__)

__all__ = [
  "NVFP4ShardLinear",
  "NVFP4WeightOnlyShardLinear",
  "dequantize_native_weights",
  "quantize_fp4_linear",
  "requantize_native_shards",
]

_PACKED_SOURCES_ATTR = "_cache_dit_native_packed_sources"
_SLICE_FULL = "full"
_SLICE_COLUMN = "colwise"
_SLICE_ROW = "rowwise"
_SLICE_REPLICATE = "replicate"
_FALLBACK_GEOMETRY = "geometry_mismatch"
_FALLBACK_ALIGNMENT = "split_alignment"
_FALLBACK_EMPTY = "empty_shard"
_FALLBACK_FUSED = "fused_projection"
_FALLBACK_MISSING_RECORD = "missing_record"
_FALLBACK_WEIGHT_MISMATCH = "dense_weight_mismatch"
_FALLBACK_UNSUPPORTED = "unsupported_record"


@dataclass(frozen=True)
class _NativePackedSource:
  """Global packed buffers captured before native TP densification."""

  kind: str
  mode: str | None
  in_features: int
  out_features: int
  quantized_in_features: int
  quantized_out_features: int
  qweight: torch.Tensor
  wscales: torch.Tensor
  wglobal_scales: torch.Tensor | None


@dataclass(frozen=True)
class _LocalPackedTensors:
  """Packed buffers sliced for one TP rank's local native linear shard."""

  qweight: torch.Tensor
  wscales: torch.Tensor
  wglobal_scales: torch.Tensor | None
  in_features: int
  out_features: int
  quantized_in_features: int
  quantized_out_features: int


def _capture_packed_source(child: torch.nn.Module, kind: str,
                           mode: str | None) -> _NativePackedSource | None:
  """Capture a native layer's packed buffers and geometry for lossless TP slicing.

  :param child: Native quantized layer before it is densified.
  :param kind: Native kind tag (``fp8``, ``fp8_wo``, ``fp4`` or ``fp4_wo``).
  :param mode: FP8 scale granularity for ``fp8`` layers, else ``None``.
  :returns: The captured packed source, or ``None`` when required buffers are missing.
  """
  qweight = getattr(child, "qweight", None)
  wscales = getattr(child, "wscales", None)
  if not isinstance(qweight, torch.Tensor) or not isinstance(wscales, torch.Tensor):
    return None
  wglobal = getattr(child, "wglobal_scales", None)
  return _NativePackedSource(
    kind=kind,
    mode=mode,
    in_features=int(getattr(child, "in_features", 0)),
    out_features=int(getattr(child, "out_features", 0)),
    quantized_in_features=int(getattr(child, "quantized_in_features", 0)),
    quantized_out_features=int(getattr(child, "quantized_out_features", 0)),
    qweight=qweight.detach(),
    wscales=wscales.detach(),
    wglobal_scales=wglobal.detach() if isinstance(wglobal, torch.Tensor) else None,
  )


def _store_packed_sources(module: torch.nn.Module, records: dict[str, _NativePackedSource]) -> None:
  """Attach captured packed sources to the root module, or clear a stale mapping.

  :param module: Root transformer module that will later run ``requantize_native_shards``.
  :param records: Packed sources keyed by module path; an empty mapping clears the attribute.
  """
  if records:
    setattr(module, _PACKED_SOURCES_ATTR, records)
  elif _PACKED_SOURCES_ATTR in module.__dict__:
    delattr(module, _PACKED_SOURCES_ATTR)


def _take_packed_sources(module: torch.nn.Module) -> dict[str, _NativePackedSource]:
  """Pop and return captured packed sources from the root module.

  :param module: Root transformer module passed to ``requantize_native_shards``.
  :returns: Captured packed sources keyed by module path, or an empty mapping.
  """
  records = module.__dict__.pop(_PACKED_SOURCES_ATTR, None)
  return records if isinstance(records, dict) else {}


def _fp8_effective_mode(record: _NativePackedSource) -> str:
  """Return the FP8 weight scale granularity used by a packed FP8 record.

  :param record: Packed source record.
  :returns: ``per_row``, ``per_tensor`` or ``per_block``.
  """
  if record.kind == "fp8_wo":
    return "per_row"
  return record.mode or "per_row"


def _pad_dimension(size: int, multiple: int) -> int:
  """Round ``size`` up to the next multiple.

  :param size: Logical dimension size.
  :param multiple: Required alignment multiple.
  :returns: Smallest multiple of ``multiple`` that is ``>= size``.
  """
  return ((size + multiple - 1) // multiple) * multiple


def _native_quant_dims(
  kind: str,
  mode: str | None,
  out_features: int,
  in_features: int,
) -> tuple[int, int]:
  """Return the padded quantized output and input widths for a native layer.

  :param kind: Native kind tag.
  :param mode: FP8 granularity for ``fp8`` layers, else ``None``.
  :param out_features: Logical local output width.
  :param in_features: Logical local input width.
  :returns: ``(quantized_out_features, quantized_in_features)``.
  """
  if kind in ("fp4", "fp4_wo"):
    return _pad_dimension(out_features, 128), _pad_dimension(in_features, 256)
  granularity = "per_row" if kind == "fp8_wo" else (mode or "per_row")
  if granularity == "per_block":
    return _pad_dimension(out_features, 128), _pad_dimension(in_features, 128)
  if kind == "fp8_wo":
    return _pad_dimension(out_features, 128), _pad_dimension(in_features, 64)
  return _pad_dimension(out_features, 8), _pad_dimension(in_features, 16)


def _record_is_consistent(record: _NativePackedSource) -> bool:
  """Return whether a captured record matches its kind, mode, and padded geometry.

  :param record: Packed source record.
  :returns: ``True`` when all buffers have the expected shapes for direct slicing.
  """
  if record.kind not in ("fp8", "fp8_wo", "fp4", "fp4_wo"):
    return False
  if record.kind == "fp8" and record.mode not in ("per_row", "per_tensor", "per_block"):
    return False
  q_out, q_in = _native_quant_dims(record.kind, record.mode, record.out_features,
                                   record.in_features)
  if (q_out != record.quantized_out_features or q_in != record.quantized_in_features or q_out <= 0
      or q_in <= 0):
    return False
  if record.kind in ("fp4", "fp4_wo"):
    expected_scales = ((q_out + 127) // 128 * 32, (q_in + 63) // 64 * 16)
    return (record.qweight.shape == (q_out, q_in // 2) and record.wscales.shape == expected_scales
            and record.wscales.numel() == q_out * (q_in // 16)
            and isinstance(record.wglobal_scales, torch.Tensor)
            and record.wglobal_scales.shape == (q_out, ))
  if record.qweight.shape != (q_out, q_in):
    return False
  granularity = _fp8_effective_mode(record)
  if granularity == "per_row":
    return record.wscales.shape == (q_out, )
  if granularity == "per_tensor":
    return record.wscales.shape == (1, )
  return record.wscales.shape == (q_out // 128, q_in // 128)


def _all_ranks_aligned(size: int, tp_size: int, align: int) -> bool:
  """Return whether every TP rank's contiguous split starts and lengths are aligned.

  :param size: Logical size of the split dimension.
  :param tp_size: TP group size.
  :param align: Required alignment multiple.
  :returns: ``True`` when all ranks satisfy ``start % align == 0 and len % align == 0``.
  """
  if align <= 1:
    return True
  from ..distributed.tensor_parallel.layers import local_chunk_bounds

  for rank in range(tp_size):
    start, length = local_chunk_bounds(size, tp_size, rank)
    if start % align != 0 or length % align != 0:
      return False
  return True


def _slice_fp4_packed(
  record: _NativePackedSource,
  out_start: int,
  out_len: int,
  in_start: int,
  in_len: int,
  local_q_out: int,
  local_q_in: int,
) -> _LocalPackedTensors:
  """Build local NVFP4 packed buffers by slicing the global packed tensors.

  :param record: Validated global NVFP4 packed source.
  :param out_start: First logical output row of this rank in the global weight.
  :param out_len: Number of logical output rows owned by this rank.
  :param in_start: First logical input column of this rank in the global weight.
  :param in_len: Number of logical input columns owned by this rank.
  :param local_q_out: Padded local output width.
  :param local_q_in: Padded local input width.
  :returns: Local packed buffers with local zero padding.
  """
  from .svdquant.packing import swizzle_fp4_scales
  from .svdquant.packing import unswizzle_fp4_scales
  from .fp4.linear import _scale_shape

  device = record.qweight.device
  n_pad = record.quantized_out_features
  k_pad = record.quantized_in_features
  groups = k_pad // 16
  flat_scales = record.wscales.contiguous().view(torch.uint8).reshape(-1)
  row_major = unswizzle_fp4_scales(flat_scales, n_pad, groups).view(torch.uint8)
  local_groups = local_q_in // 16
  local_scales = torch.zeros((local_q_out, local_groups), dtype=torch.uint8, device=device)
  group_start = in_start // 16
  copy_groups = min(local_groups, groups - group_start)
  if copy_groups > 0:
    local_scales[:out_len, :copy_groups] = row_major[out_start:out_start + out_len,
                                                     group_start:group_start + copy_groups]
  local_wscales = swizzle_fp4_scales(local_scales.view(torch.float8_e4m3fn))
  local_wscales = local_wscales.view(torch.float8_e4m3fn).reshape(
    _scale_shape(local_q_out, local_q_in))

  q_bytes = record.qweight.contiguous().view(torch.uint8)
  local_q = torch.zeros((local_q_out, local_q_in // 2), dtype=torch.uint8, device=device)
  byte_start = in_start // 2
  copy_bytes = min((in_len + 1) // 2, local_q_in // 2, q_bytes.shape[1] - byte_start)
  if copy_bytes > 0:
    local_q[:out_len, :copy_bytes] = q_bytes[out_start:out_start + out_len,
                                             byte_start:byte_start + copy_bytes]

  local_global = torch.zeros((local_q_out, ), dtype=torch.float32, device=device)
  if out_len > 0:
    local_global[:out_len] = record.wglobal_scales[out_start:out_start + out_len]
  return _LocalPackedTensors(
    qweight=local_q.view(torch.float4_e2m1fn_x2),
    wscales=local_wscales,
    wglobal_scales=local_global,
    in_features=in_len,
    out_features=out_len,
    quantized_in_features=local_q_in,
    quantized_out_features=local_q_out,
  )


def _slice_fp8_packed(
  record: _NativePackedSource,
  out_start: int,
  out_len: int,
  in_start: int,
  in_len: int,
  local_q_out: int,
  local_q_in: int,
) -> _LocalPackedTensors:
  """Build local FP8 packed buffers by slicing the global packed tensors.

  :param record: Validated global FP8 packed source.
  :param out_start: First logical output row of this rank in the global weight.
  :param out_len: Number of logical output rows owned by this rank.
  :param in_start: First logical input column of this rank in the global weight.
  :param in_len: Number of logical input columns owned by this rank.
  :param local_q_out: Padded local output width.
  :param local_q_in: Padded local input width.
  :returns: Local packed buffers with local zero padding.
  """
  device = record.qweight.device
  granularity = _fp8_effective_mode(record)
  qweight = torch.zeros((local_q_out, local_q_in), dtype=torch.float8_e4m3fn, device=device)
  if out_len > 0 and in_len > 0:
    qweight[:out_len, :in_len] = record.qweight[out_start:out_start + out_len,
                                                in_start:in_start + in_len]
  if granularity == "per_row":
    wscales = torch.zeros((local_q_out, ), dtype=torch.float32, device=device)
    if out_len > 0:
      wscales[:out_len] = record.wscales[out_start:out_start + out_len]
  elif granularity == "per_tensor":
    wscales = torch.zeros((1, ), dtype=torch.float32, device=device)
    wscales.copy_(record.wscales.reshape(1))
  else:
    global_blocks = record.wscales.shape
    wscales = torch.zeros((local_q_out // 128, local_q_in // 128),
                          dtype=torch.float32,
                          device=device)
    row_start = out_start // 128
    col_start = in_start // 128
    copy_rows = min(local_q_out // 128, global_blocks[0] - row_start)
    copy_cols = min(local_q_in // 128, global_blocks[1] - col_start)
    if copy_rows > 0 and copy_cols > 0:
      wscales[:copy_rows, :copy_cols] = record.wscales[row_start:row_start + copy_rows,
                                                       col_start:col_start + copy_cols]
  return _LocalPackedTensors(
    qweight=qweight,
    wscales=wscales,
    wglobal_scales=None,
    in_features=in_len,
    out_features=out_len,
    quantized_in_features=local_q_in,
    quantized_out_features=local_q_out,
  )


def _slice_packed_tensors(
  record: _NativePackedSource,
  *,
  slice_mode: str,
  tp_size: int,
  tp_rank: int,
  local_out: int,
  local_in: int,
) -> tuple[_LocalPackedTensors | None, str | None]:
  """Slice global packed native buffers for one TP shard without re-quantizing.

  :param record: Global packed source captured before densification.
  :param slice_mode: ``colwise``, ``rowwise``, ``replicate`` or ``full``.
  :param tp_size: TP group size.
  :param tp_rank: Rank inside the TP group.
  :param local_out: Local logical output features of the dense shard.
  :param local_in: Local logical input features of the dense shard.
  :returns: ``(local_packed, None)`` on success, else ``(None, fallback_reason)``.
  """
  if not _record_is_consistent(record):
    return None, _FALLBACK_UNSUPPORTED
  from ..distributed.tensor_parallel.layers import local_chunk_bounds

  out_start, out_len, in_start, in_len = 0, record.out_features, 0, record.in_features
  if slice_mode == _SLICE_COLUMN:
    if local_in != record.in_features:
      return None, _FALLBACK_GEOMETRY
    out_start, out_len = local_chunk_bounds(record.out_features, tp_size, tp_rank)
    if out_len <= 0:
      return None, _FALLBACK_EMPTY
    if out_len != local_out:
      return None, _FALLBACK_GEOMETRY
    align = 128 if record.kind == "fp8" and record.mode == "per_block" else 1
    if not _all_ranks_aligned(record.out_features, tp_size, align):
      return None, _FALLBACK_ALIGNMENT
  elif slice_mode == _SLICE_ROW:
    if local_out != record.out_features:
      return None, _FALLBACK_GEOMETRY
    in_start, in_len = local_chunk_bounds(record.in_features, tp_size, tp_rank)
    if in_len <= 0:
      return None, _FALLBACK_EMPTY
    if in_len != local_in:
      return None, _FALLBACK_GEOMETRY
    if record.kind in ("fp4", "fp4_wo"):
      align = 16
    elif record.kind == "fp8" and record.mode == "per_block":
      align = 128
    else:
      align = 1
    if not _all_ranks_aligned(record.in_features, tp_size, align):
      return None, _FALLBACK_ALIGNMENT
  elif slice_mode in (_SLICE_REPLICATE, _SLICE_FULL):
    if local_out != record.out_features or local_in != record.in_features:
      return None, _FALLBACK_GEOMETRY
  else:
    return None, _FALLBACK_UNSUPPORTED

  local_q_out, local_q_in = _native_quant_dims(record.kind, record.mode, local_out, local_in)
  if record.kind in ("fp4", "fp4_wo"):
    local = _slice_fp4_packed(record, out_start, out_len, in_start, in_len, local_q_out, local_q_in)
  else:
    local = _slice_fp8_packed(record, out_start, out_len, in_start, in_len, local_q_out, local_q_in)
  return local, None


def _dequantize_packed_local(record: _NativePackedSource,
                             local: _LocalPackedTensors) -> torch.Tensor:
  """Dequantize local packed buffers to BF16 with the native ``dequantize_weight`` formula.

  :param record: Packed source record selecting the FP4 or FP8 dequantization recipe.
  :param local: Local packed buffers sliced for one TP rank.
  :returns: BF16 dense weight with logical local ``[out_features, in_features]`` shape.
  """
  if record.kind in ("fp4", "fp4_wo"):
    from .fp4.linear import _dequantize_fp4

    dense = _dequantize_fp4(local.qweight, local.wscales, local.wglobal_scales)
    return dense[:local.out_features, :local.in_features].to(torch.bfloat16)
  weight = local.qweight.float()
  granularity = _fp8_effective_mode(record)
  if granularity == "per_row":
    weight = weight * local.wscales[:, None]
  elif granularity == "per_tensor":
    weight = weight * local.wscales[0]
  else:
    expanded = local.wscales.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    weight = weight * expanded[:local.quantized_out_features, :local.quantized_in_features]
  return weight[:local.out_features, :local.in_features].to(torch.bfloat16)


def _packed_local_matches_dense(
  record: _NativePackedSource,
  local: _LocalPackedTensors,
  dense_weight: torch.Tensor,
) -> bool:
  """Return whether a dense local weight is the exact slice of the packed source record.

  Planners may rearrange weights in place (for example fused SwiGLU/QKV projections) before
  sharding. Comparing the local dense weight bitwise against the dequantized packed slice proves
  direct slicing reproduces the planner's weight; any mismatch falls back to re-quantization.

  :param record: Packed source record captured before densification.
  :param local: Local packed buffers sliced for one TP rank.
  :param dense_weight: Local dense BF16 weight produced by the TP planner.
  :returns: ``True`` when the dense shard equals the dequantized packed slice exactly.
  """
  expected = _dequantize_packed_local(record, local)
  expected = expected.to(device=dense_weight.device)
  if dense_weight.shape != expected.shape:
    return False
  return torch.equal(dense_weight.detach(), expected)


def _build_packed_module(
  record: _NativePackedSource,
  local: _LocalPackedTensors,
  *,
  source_bias: torch.Tensor | None,
  device: torch.device,
  shard_spec: object = None,
) -> torch.nn.Module | None:
  """Instantiate a native quantized module from sliced packed buffers.

  :param record: Original packed source that determined the layer kind and mode.
  :param local: Local packed buffers for this shard.
  :param source_bias: Local dense bias from the planner, or ``None``.
  :param device: Target device of the local dense shard.
  :param shard_spec: Legacy ``ShardSpec`` when building a ``TpShardLinearMixin`` layer.
  :returns: The local native module, or ``None`` when padded dimensions disagree.
  """
  from .fp4.linear import NVFP4Linear
  from .fp4.linear import NVFP4WeightOnlyLinear
  from .fp8.dtensor import QW8A8ShardLinear
  from .fp8.dtensor import QW8A16ShardLinear
  from .fp8.linear import QW8A8Linear
  from .fp8.linear import QW8A16Linear

  sharded = shard_spec is not None
  if record.kind == "fp8":
    cls = QW8A8ShardLinear if sharded else QW8A8Linear
    module = cls(local.in_features,
                 local.out_features,
                 mode=record.mode,
                 bias=source_bias is not None,
                 device=device,
                 dtype=torch.bfloat16)
  elif record.kind == "fp8_wo":
    cls = QW8A16ShardLinear if sharded else QW8A16Linear
    module = cls(local.in_features,
                 local.out_features,
                 mode="per_row",
                 bias=source_bias is not None,
                 device=device,
                 dtype=torch.bfloat16)
  elif record.kind == "fp4":
    cls = NVFP4ShardLinear if sharded else NVFP4Linear
    module = cls(local.in_features, local.out_features, bias=source_bias is not None, device=device)
  else:
    cls = NVFP4WeightOnlyShardLinear if sharded else NVFP4WeightOnlyLinear
    module = cls(local.in_features, local.out_features, bias=source_bias is not None, device=device)
  if (module.quantized_in_features != local.quantized_in_features
      or module.quantized_out_features != local.quantized_out_features):
    return None
  with torch.no_grad():
    module.qweight.copy_(local.qweight.to(device=device))
    module.wscales.copy_(local.wscales.to(device=device))
    if local.wglobal_scales is not None:
      module.wglobal_scales.copy_(local.wglobal_scales.to(device=device))
    if source_bias is not None:
      module.bias.data.zero_()
      module.bias.data[:local.out_features].copy_(source_bias.detach()[:local.out_features].to(
        device=device, dtype=torch.bfloat16))
  module._is_inner_quantized = True
  module.mark_native_buffers_ready()
  if shard_spec is not None:
    module._init_tp_shard(shard_spec)
  return module


def _warn_packed_fallback(fallback_reasons: dict[str, list[str]]) -> None:
  """Emit one aggregated warning when packed native sharding fell back to re-quantizing.

  :param fallback_reasons: Mapping from stable fallback reason code to layer names.
  """
  total = sum(len(names) for names in fallback_reasons.values())
  if total <= 0:
    return
  ordered = sorted(fallback_reasons.items(), key=lambda item: (-len(item[1]), item[0]))
  reason_text = ", ".join(f"{reason}={len(names)}" for reason, names in ordered)
  examples = [f"{name} ({reason})" for reason, names in ordered for name in sorted(names)][:3]
  logger.warning(
    f"Native packed TP re-sharding fell back to dequantize + local re-quantize for {total} "
    f"layer(s): {reason_text}. Examples: {', '.join(examples)}. Those local buffers may differ "
    "from slicing the globally quantized weights.")


def _iter_named_children(
  root: torch.nn.Module, ) -> Iterator[tuple[str, torch.nn.Module, str, torch.nn.Module]]:
  for name, child in list(root.named_modules()):
    if name == "":
      continue
    parent_name, _, child_name = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    yield name, parent, child_name, child


def _restore_fused_mlp_forwards(module: torch.nn.Module) -> int:
  """Undo the native fused-MLP patches before the layers are replaced."""
  restored = 0
  for submodule in module.modules():
    for prefix in ("fp8", "fp4"):
      original = getattr(submodule, f"_{prefix}_original_forward", None)
      if original is None:
        continue
      submodule.forward = original
      delattr(submodule, f"_{prefix}_original_forward")
      restored += 1
  for prefix in ("fp8", "fp4"):
    if hasattr(module, f"_{prefix}_fused_mlp_targets"):
      delattr(module, f"_{prefix}_fused_mlp_targets")
    if hasattr(module, f"_{prefix}_fused_mlp_skipped"):
      delattr(module, f"_{prefix}_fused_mlp_skipped")
  return restored


def dequantize_native_weights(module: torch.nn.Module) -> int:
  """Replace native FP8/NVFP4 modules with dense bf16 ``nn.Linear`` layers.

  The original packed buffers are captured on ``module`` so
  :func:`requantize_native_shards` can slice them directly after the TP plan shards the dense
  weights, avoiding a second local quantization.

  :param module: Transformer whose native quantized layers should be densified.
  :returns: Number of replaced modules.
  """
  _restore_fused_mlp_forwards(module)
  from ..distributed.tensor_parallel.sharding import replace_submodule

  _store_packed_sources(module, {})
  replaced = 0
  records: dict[str, _NativePackedSource] = {}
  for full_name, parent, child_name, child in _iter_named_children(module):
    if not isinstance(child, (QW8A8Linear, NVFP4Linear)):
      continue
    if isinstance(child, TpShardLinearMixin):
      raise ValueError("Cannot densify TP local-shard native layers for runtime re-sharding; "
                       "re-apply TP from an unquantized model or a pre-sharded checkpoint.")
    dense_weight = child.dequantize_weight()
    dense = torch.nn.Linear(
      child.in_features,
      child.out_features,
      bias=child.bias is not None,
      device=dense_weight.device,
      dtype=torch.bfloat16,
    )
    with torch.no_grad():
      dense.weight.copy_(dense_weight)
      if child.bias is not None:
        dense.bias.copy_(child.bias[:child.out_features])
    is_fp8 = isinstance(child, QW8A8Linear)
    weight_only = bool(getattr(child, "weight_only", False))
    kind = ("fp8" if is_fp8 else "fp4") + ("_wo" if weight_only else "")
    mode = child.mode if is_fp8 and not weight_only else None
    dense._cache_dit_native_kind = kind
    dense._cache_dit_native_mode = mode
    source = _capture_packed_source(child, kind, mode)
    if source is not None:
      records[full_name] = source
    replace_submodule(module, full_name, dense)
    replaced += 1
  _store_packed_sources(module, records)
  return replaced


class NVFP4ShardLinear(NVFP4Linear, TpShardLinearMixin):
  """TP local-shard ``NVFP4Linear`` with explicit collectives and no forward bias mutation."""

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    spec = self._cache_dit_tp_spec
    if not spec.is_rowwise:
      local_x = prepare_non_rowwise_input(x, spec)
      out = super().forward(local_x, activation=activation)
      return finalize_non_rowwise_output(out, spec)

    local_x = slice_rowwise_input(x, spec)
    qx, sx, gx = self.quantize_input(local_x)
    padded = fp4_linear_mod.fp4_gemm(qx,
                                     self.qweight,
                                     sx,
                                     self.wscales,
                                     gx,
                                     self.wglobal_scales,
                                     bias=None)
    dist.all_reduce(padded, op=dist.ReduceOp.SUM, group=spec.group)
    out = padded[:, :self.out_features].reshape(*local_x.shape[:-1], self.out_features)
    out = out if self.bias is None else out + self.bias[:self.out_features]
    if activation is None:
      return out
    if activation not in ("gelu", "gelu_tanh"):
      raise ValueError(
        f"Unsupported FP4 activation {activation!r}; expected 'gelu' or 'gelu_tanh'.")
    return F.gelu(out, approximate="tanh" if activation == "gelu_tanh" else "none")


class NVFP4WeightOnlyShardLinear(NVFP4WeightOnlyLinear, TpShardLinearMixin):
  """TP local-shard ``NVFP4WeightOnlyLinear`` with explicit collectives."""

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    if activation is not None:
      raise ValueError("NVFP4 weight-only linear does not support fused activations.")
    spec = self._cache_dit_tp_spec
    if not spec.is_rowwise:
      local_x = prepare_non_rowwise_input(x, spec)
      out = super().forward(local_x)
      return finalize_non_rowwise_output(out, spec)

    local_x = slice_rowwise_input(x, spec)
    out = self._forward_weight_only(local_x, None).contiguous()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    bias = None if self.bias is None else self.bias[:self.out_features]
    return out if bias is None else out + bias


def quantize_fp4_linear(
  linear: torch.nn.Linear,
  quant_type: str,
  style_flags: dict[str, tuple[bool, bool]],
  full_name: str,
  *,
  weight_scale_search: str = "rtn",
) -> NVFP4Linear:
  """Quantize a plain or DTensor TP-sharded BF16 ``nn.Linear`` into a native NVFP4 layer.

  :param linear: Source linear layer; a ``DTensor`` weight is localized to its rank-local shard.
  :param quant_type: Either ``"nvfp4"`` (W4A4) or ``"nvfp4_weight_only"``.
  :param style_flags: Per-layer ``(input_replicate, output_replicate)`` flags from the TP planner.
  :param full_name: Absolute module path used to resolve ``style_flags``.
  :param weight_scale_search: Offline NVFP4 block-scale search (``"rtn"`` or ``"4o6"``).
  :returns: ``NVFP4Linear`` / ``NVFP4WeightOnlyLinear`` or their TP local-shard subclass.
  """
  if quant_type not in ("nvfp4", "nvfp4_weight_only"):
    raise ValueError("quantize_fp4_linear expects 'nvfp4' or 'nvfp4_weight_only', "
                     f"got {quant_type!r}.")
  source, spec = localize_linear(linear, style_flags, full_name)
  weight_only = quant_type == "nvfp4_weight_only"
  if spec is None:
    linear_cls = NVFP4WeightOnlyLinear if weight_only else NVFP4Linear
    return linear_cls.from_linear(source, weight_scale_search=weight_scale_search)
  shard_cls = NVFP4WeightOnlyShardLinear if weight_only else NVFP4ShardLinear
  replacement = shard_cls.from_linear(source, weight_scale_search=weight_scale_search)
  replacement._init_tp_shard(spec)
  return replacement


def requantize_native_shards(module: torch.nn.Module) -> int:
  """Quantize the local bf16 shard of every densified native layer.

  Layers captured by :func:`dequantize_native_weights` reuse their original packed buffers by
  direct slicing when the TP split is lossless; unsupported shapes fall back to local
  re-quantization with one aggregated warning.

  :param module: Transformer whose layers were passed through
    :func:`dequantize_native_weights` and then sharded by the TP plan.
  :returns: Number of re-quantized modules.
  """
  style_flags = getattr(module, "_tp_layer_style_flags", {})
  config = getattr(module, "_quantize_config", None)
  weight_scale_search = ((config.get_fp4_kwargs().get("weight_scale_search", "rtn")
                          if config is not None and hasattr(config, "get_fp4_kwargs") else "rtn"))
  from ..distributed.tensor_parallel.sharding import replace_submodule

  records = _take_packed_sources(module)
  fallback_reasons: dict[str, list[str]] = {}
  replaced = 0
  sharded = False
  for full_name, parent, child_name, child in _iter_named_children(module):
    kind = getattr(child, "_cache_dit_native_kind", None)
    if kind is None:
      continue
    quantized = None
    fallback_reason = None
    record = records.get(full_name)
    if record is not None:
      mode = getattr(child, "_cache_dit_native_mode", None)
      if record.kind != kind or (kind == "fp8" and record.mode != mode):
        fallback_reason = _FALLBACK_UNSUPPORTED
      else:
        source, spec = localize_linear(child, style_flags, full_name)
        if spec is None:
          slice_mode = _SLICE_FULL
          tp_size, tp_rank = 1, 0
        else:
          slice_mode = {
            "col": _SLICE_COLUMN,
            "row": _SLICE_ROW,
            "replicate": _SLICE_REPLICATE,
          }.get(spec.mode)
          tp_size, tp_rank = spec.tp_size, spec.tp_rank
          if slice_mode is None:
            fallback_reason = _FALLBACK_UNSUPPORTED
        if fallback_reason is None:
          local_out, local_in = source.weight.shape
          local, reason = _slice_packed_tensors(
            record,
            slice_mode=slice_mode,
            tp_size=tp_size,
            tp_rank=tp_rank,
            local_out=local_out,
            local_in=local_in,
          )
          if local is None:
            fallback_reason = reason
          elif not _packed_local_matches_dense(record, local, source.weight):
            fallback_reason = _FALLBACK_WEIGHT_MISMATCH
          else:
            quantized = _build_packed_module(record,
                                             local,
                                             source_bias=source.bias,
                                             device=source.weight.device,
                                             shard_spec=spec)
            if quantized is None:
              fallback_reason = _FALLBACK_UNSUPPORTED
    elif records:
      fallback_reason = _FALLBACK_MISSING_RECORD
    if quantized is None:
      if fallback_reason is not None:
        fallback_reasons.setdefault(fallback_reason, []).append(full_name)
      if kind == "fp8":
        quantized = quantize_fp8_linear(child, child._cache_dit_native_mode, style_flags, full_name)
      elif kind == "fp8_wo":
        quantized = quantize_fp8_linear(child, "per_row", style_flags, full_name, weight_only=True)
      elif kind == "fp4_wo":
        quantized = quantize_fp4_linear(child,
                                        "nvfp4_weight_only",
                                        style_flags,
                                        full_name,
                                        weight_scale_search=weight_scale_search)
      else:
        quantized = quantize_fp4_linear(child,
                                        "nvfp4",
                                        style_flags,
                                        full_name,
                                        weight_scale_search=weight_scale_search)
    sharded = sharded or isinstance(quantized, TpShardLinearMixin)
    replace_submodule(module, full_name, quantized)
    replaced += 1

  _warn_packed_fallback(fallback_reasons)
  if config is not None and (config.fp8_fused_mlp or config.fp4_fused_mlp):
    if sharded:
      # Fused passes call quantized GEMMs directly and would bypass the per-layer rowwise all-reduce.
      logger.warning("Fused MLP passes are disabled for TP-sharded native layers: they call the "
                     "quantized GEMMs directly and bypass the per-layer all-reduce.")
    else:
      if config.fp8_fused_mlp:
        module._fp8_fused_mlp_targets = apply_fp8_fused_mlp_passes(module)
      if config.fp4_fused_mlp:
        module._fp4_fused_mlp_targets = apply_fp4_fused_mlp_passes(module)
  if replaced:
    # The TP planner cleared this flag when it densified the layers; the module is quantized again.
    module._is_quantized = True
  return replaced
