"""Model-owned source slicing for the formal 482B MAGI-2 checkpoint.

The released checkpoint stores modality-grouped rows, fused QKV segments, row-parallel input
blocks and head-major ``(head, expert)`` expert banks. This module describes, per source tensor,
which rectangular blocks a TP rank reads (``[row_range, col_range]``) and which local tensor the
formal runtime expects, without instantiating the model (so the real 40-layer config can be
validated on CPU metadata only). The streaming converter reuses these records and attaches
``file`` plus full-tensor ``row_range``/``col_range`` from its source index.

Slice concatenation order is normative: modality-major (modality 0, 1, 2 ascending), then the
segment order inside each modality (``q, k, v`` for ``linear_qkv``; ``gate, up`` for split
projections; whole-modality rows for plain column projections). Row slices concatenate on dim 0,
column slices on dim 1.
"""

import dataclasses
from typing import Any, Dict, Iterable, Mapping, Tuple

import torch

from .formal_configuration import Magi2FormalConfig

__all__ = [
  "FormalBindingRecord",
  "FormalSlice",
  "apply_formal_binding",
  "assert_no_generic_tp_plan",
  "build_formal_source_binding",
  "expected_formal_source_shapes",
  "formal_source_keys",
  "validate_formal_tp_geometry",
]


@dataclasses.dataclass(frozen=True)
class FormalSlice:
  """One rectangular slice of a source tensor.

  :param row_range: Half-open ``(start, stop)`` range on dim 0, or ``None`` for all rows.
  :param col_range: Half-open ``(start, stop)`` range on dim 1, or ``None`` for all columns.
  """

  row_range: Tuple[int, int] | None = None
  col_range: Tuple[int, int] | None = None

  def as_tuple(self):
    """:returns: ``(row_range, col_range)`` tuple form."""

    return (self.row_range, self.col_range)


@dataclasses.dataclass(frozen=True)
class FormalBindingRecord:
  """One source tensor -> local runtime tensor mapping.

  :param source_key: Checkpoint key.
  :param slices: Source slices in the normative concatenation order.
  :param target_key: Local runtime state-dict key (equal to ``source_key``).
  :param target_dtype: Target dtype string (``torch.float32`` / ``torch.bfloat16``).
  :param target_shape: Local target shape.
  :param transform: One of ``copy``, ``grouped_column``, ``grouped_qkv_column``, ``grouped_row``,
    ``column``, ``row`` or ``expert_rows``.
  """

  source_key: str
  slices: Tuple[FormalSlice, ...]
  target_key: str
  target_dtype: str
  target_shape: Tuple[int, ...]
  transform: str

  def as_tuple(self):
    """:returns: ``(source_key, [(row_range, col_range), ...], target_key, dtype, shape,
    transform)`` tuple form matching the streaming binding convention (without the file)."""

    return (
      self.source_key,
      [item.as_tuple() for item in self.slices],
      self.target_key,
      self.target_dtype,
      self.target_shape,
      self.transform,
    )


def _dtype_name(dtype: torch.dtype) -> str:
  """Return the canonical string form of a torch dtype.

  :param dtype: Torch dtype.
  :returns: String such as ``torch.bfloat16``.
  """

  return str(dtype)


def _resolve_dtype(name: str) -> torch.dtype:
  """Resolve a canonical dtype string back to a torch dtype.

  :param name: String such as ``torch.bfloat16``.
  :returns: The torch dtype.
  """

  short = name.removeprefix("torch.")
  dtype = getattr(torch, short, None)
  if not isinstance(dtype, torch.dtype):
    raise ValueError(f"unsupported target dtype {name!r}")
  return dtype


def validate_formal_tp_geometry(config: Magi2FormalConfig,
                                tp_size: int,
                                *,
                                require_formal_tp: bool = False,
                                sp_size: int = 1) -> None:
  """Validate the formal TP geometry before any module mutation.

  :param config: Formal architecture config.
  :param tp_size: Tensor-parallel degree.
  :param require_formal_tp: When true, only the first-release ``tp=8`` layout is accepted.
  :param sp_size: Sequence-parallel degree (must be 1).
  :raises NotImplementedError: For a non-first-release TP degree or SP > 1.
  :raises ValueError: When a head/width dimension does not divide by ``tp_size``.
  """

  if tp_size < 1:
    raise ValueError(f"tp_size must be >= 1, got {tp_size}")
  if sp_size != 1:
    raise NotImplementedError(f"formal MAGI-2 supports SP=1 only, got sp_size={sp_size}")
  if tp_size == 1:
    return
  if require_formal_tp and tp_size != 8:
    raise NotImplementedError(f"formal MAGI-2 tensor parallelism requires tp=8, got tp={tp_size}")
  if config.num_heads_q % tp_size:
    raise ValueError(f"num_heads_q={config.num_heads_q} must divide by TP={tp_size}")
  if config.num_heads_kv % tp_size:
    raise ValueError(f"num_heads_kv={config.num_heads_kv} must divide by TP={tp_size}")
  if config.moe.num_heads % tp_size:
    raise ValueError(f"moe.num_heads={config.moe.num_heads} must divide by TP={tp_size}")
  if config.moe.num_heads // tp_size != 2:
    raise ValueError(f"formal MAGI-2 TP requires exactly 2 local MoE heads per rank; "
                     f"moe.num_heads={config.moe.num_heads} with TP={tp_size} gives "
                     f"{config.moe.num_heads // tp_size}")
  widths = {
    "intermediate_size": config.intermediate_size,
    "moe_width": config.moe_width,
    "shared_expert_intermediate_size": config.moe.shared_expert_intermediate_size,
    "modality_specific_expert_intermediate_size":
    config.moe.modality_specific_expert_intermediate_size,
    "q_size": config.num_heads_q * config.head_dim,
    "kv_size": config.num_heads_kv * config.head_dim,
  }
  for name, width in widths.items():
    if width % tp_size:
      raise ValueError(f"{name}={width} must divide by TP={tp_size}")


def _column_slices(full_rows_per_modality: int,
                   num_modality: int,
                   splits,
                   tp_size: int,
                   tp_rank: int,
                   *,
                   base_offset: int = 0):
  """Return row slices of a column-parallel grouped weight.

  :param full_rows_per_modality: Full output rows of one modality block.
  :param num_modality: Number of modality blocks.
  :param splits: Output segment sizes inside one modality block, or ``None``.
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank.
  :param base_offset: Starting row of the tensor (normally 0).
  :returns: ``(slices, local_out_per_modality)`` in modality-major/segment order.
  """

  segments = tuple(splits) if splits is not None else (full_rows_per_modality, )
  if sum(segments) != full_rows_per_modality:
    raise ValueError(f"segment sizes {segments} do not sum to {full_rows_per_modality}")
  local_per_modality = 0
  for size in segments:
    if size % tp_size:
      raise ValueError(f"column segment {size} must divide by TP={tp_size}")
    local_per_modality += size // tp_size
  collected = []
  for modality in range(num_modality):
    base = base_offset + modality * full_rows_per_modality
    offset = 0
    for size in segments:
      local = size // tp_size
      start = base + offset + tp_rank * local
      collected.append(FormalSlice(row_range=(start, start + local)))
      offset += size
  return collected, local_per_modality


def _grouped_column_record(source_key: str, full_rows_per_modality: int, num_modality: int, splits,
                           in_features: int, tp_size: int, tp_rank: int, dtype: torch.dtype,
                           transform: str) -> FormalBindingRecord:
  """Build one grouped column-parallel weight record."""

  slices, local_out = _column_slices(full_rows_per_modality, num_modality, splits, tp_size, tp_rank)
  return FormalBindingRecord(
    source_key=source_key,
    slices=tuple(slices),
    target_key=source_key,
    target_dtype=_dtype_name(dtype),
    target_shape=(num_modality * local_out, in_features),
    transform=transform,
  )


def _plain_column_record(source_key: str, out_features: int, in_features: int, tp_size: int,
                         tp_rank: int, dtype: torch.dtype) -> FormalBindingRecord:
  """Build one plain (non-grouped) column-parallel weight record."""

  if out_features % tp_size:
    raise ValueError(f"column width {out_features} must divide by TP={tp_size}")
  local = out_features // tp_size
  start = tp_rank * local
  return FormalBindingRecord(
    source_key=source_key,
    slices=(FormalSlice(row_range=(start, start + local)), ),
    target_key=source_key,
    target_dtype=_dtype_name(dtype),
    target_shape=(local, in_features),
    transform="column",
  )


def _row_record(source_key: str, num_modality: int, out_features: int, in_features: int,
                tp_size: int, tp_rank: int, dtype: torch.dtype, *,
                grouped: bool) -> FormalBindingRecord:
  """Build one row-parallel weight record (2-D column block over all rows)."""

  if in_features % tp_size:
    raise ValueError(f"row input width {in_features} must divide by TP={tp_size}")
  local = in_features // tp_size
  start = tp_rank * local
  return FormalBindingRecord(
    source_key=source_key,
    slices=(FormalSlice(col_range=(start, start + local)), ),
    target_key=source_key,
    target_dtype=_dtype_name(dtype),
    target_shape=(num_modality * out_features, local),
    transform="grouped_row" if grouped else "row",
  )


def _copy_record(source_key: str,
                 shape: Tuple[int, ...],
                 dtype: torch.dtype,
                 transform: str = "copy") -> FormalBindingRecord:
  """Build a replicated full-copy record."""

  return FormalBindingRecord(
    source_key=source_key,
    slices=(FormalSlice(), ),
    target_key=source_key,
    target_dtype=_dtype_name(dtype),
    target_shape=tuple(int(dim) for dim in shape),
    transform=transform,
  )


def _layer_source_records(config: Magi2FormalConfig, layer_index: int, tp_size: int,
                          tp_rank: int) -> list:
  """Return every source binding record of one formal transformer layer."""

  hidden = config.hidden_size
  head_dim = config.head_dim
  n = config.num_streams
  mhc_out = 2 * n + n * n
  num_modality = 3 if layer_index in config.multimodal_layers else 1
  q_size = config.num_heads_q * head_dim
  kv_size = config.num_heads_kv * head_dim
  prefix = f"block.layers.{layer_index}"
  records = []

  attention = f"{prefix}.attention"
  records.append(
    _copy_record(f"{attention}.pre_norm.weight", (num_modality * hidden, ), torch.float32))
  records.append(
    _copy_record(f"{attention}.q_norm.weight", (num_modality * head_dim, ), torch.float32))
  records.append(
    _copy_record(f"{attention}.k_norm.weight", (num_modality * head_dim, ), torch.float32))
  # Sinks stay full FP32 on every rank; forward selects the local head slice.
  records.append(_copy_record(f"{attention}.sinks", (config.num_heads_q, ), torch.float32))
  records.append(
    _grouped_column_record(f"{attention}.linear_g.weight", config.num_heads_q, num_modality, None,
                           hidden, tp_size, tp_rank, torch.float32, "grouped_column"))
  records.append(
    _grouped_column_record(f"{attention}.linear_qkv.weight", q_size + 2 * kv_size, num_modality,
                           (q_size, kv_size, kv_size), hidden, tp_size, tp_rank, torch.bfloat16,
                           "grouped_qkv_column"))
  records.append(
    _row_record(f"{attention}.linear_proj.weight",
                num_modality,
                hidden,
                q_size,
                tp_size,
                tp_rank,
                torch.bfloat16,
                grouped=True))

  for branch in ("attn", "mlp"):
    mhc = f"{prefix}.mhc_{branch}"
    records.append(
      _copy_record(f"{mhc}.proj.weight", (num_modality * mhc_out, n * hidden), torch.float32))
    records.append(_copy_record(f"{mhc}.bias", (mhc_out, ), torch.float32))

  mlp = f"{prefix}.mlp"
  if layer_index in config.moe.layers:
    moe = config.moe
    d_head = config.moe_width // moe.num_heads
    d_expert = moe.expert_intermediate_size
    local_heads = moe.num_heads // tp_size
    head_start = tp_rank * local_heads
    row_range = (head_start * moe.num_experts, (head_start + local_heads) * moe.num_experts)
    records.append(_copy_record(f"{mlp}.pre_norm.weight", (3 * hidden, ), torch.float32))
    records.append(
      _plain_column_record(f"{mlp}.split_linear.weight", config.moe_width, hidden, tp_size, tp_rank,
                           torch.bfloat16))
    records.append(
      _row_record(f"{mlp}.merge_linear.weight",
                  1,
                  hidden,
                  config.moe_width,
                  tp_size,
                  tp_rank,
                  torch.bfloat16,
                  grouped=False))
    shared = moe.shared_expert_intermediate_size
    records.append(
      _grouped_column_record(f"{mlp}.shared_gate_up_proj.weight", 2 * shared, 1, (shared, shared),
                             hidden, tp_size, tp_rank, torch.bfloat16, "grouped_column"))
    records.append(
      _row_record(f"{mlp}.shared_down_proj.weight",
                  1,
                  hidden,
                  shared,
                  tp_size,
                  tp_rank,
                  torch.bfloat16,
                  grouped=False))
    specific = moe.modality_specific_expert_intermediate_size
    records.append(
      _grouped_column_record(f"{mlp}.modality_gate_up_proj.weight", 2 * specific, 3,
                             (specific, specific), hidden, tp_size, tp_rank, torch.bfloat16,
                             "grouped_column"))
    records.append(
      _row_record(f"{mlp}.modality_down_proj.weight",
                  3,
                  hidden,
                  specific,
                  tp_size,
                  tp_rank,
                  torch.bfloat16,
                  grouped=True))
    expert_target_rows = local_heads * moe.num_experts
    records.append(
      FormalBindingRecord(
        source_key=f"{mlp}.moe_mlp.W_gate_up",
        slices=(FormalSlice(row_range=row_range), ),
        target_key=f"{mlp}.moe_mlp.W_gate_up",
        target_dtype=_dtype_name(torch.bfloat16),
        target_shape=(expert_target_rows, 2 * d_expert, d_head),
        transform="expert_rows",
      ))
    records.append(
      FormalBindingRecord(
        source_key=f"{mlp}.moe_mlp.W_down",
        slices=(FormalSlice(row_range=row_range), ),
        target_key=f"{mlp}.moe_mlp.W_down",
        target_dtype=_dtype_name(torch.bfloat16),
        target_shape=(expert_target_rows, d_head, d_expert),
        transform="expert_rows",
      ))
    records.append(
      FormalBindingRecord(
        source_key=f"{mlp}.moe_mlp.router.weight",
        slices=(FormalSlice(row_range=row_range), ),
        target_key=f"{mlp}.moe_mlp.router.weight",
        target_dtype=_dtype_name(torch.float32),
        target_shape=(expert_target_rows, d_head),
        transform="expert_rows",
      ))
    records.append(
      FormalBindingRecord(
        source_key=f"{mlp}.moe_mlp.router.expert_bias",
        slices=(FormalSlice(row_range=row_range), ),
        target_key=f"{mlp}.moe_mlp.router.expert_bias",
        target_dtype=_dtype_name(torch.float32),
        target_shape=(expert_target_rows, ),
        transform="expert_rows",
      ))
  else:
    intermediate = config.intermediate_size
    records.append(_copy_record(f"{mlp}.pre_norm.weight", (num_modality * hidden, ), torch.float32))
    records.append(
      _grouped_column_record(f"{mlp}.gate_up_proj.weight", 2 * intermediate, num_modality,
                             (intermediate, intermediate), hidden, tp_size, tp_rank, torch.bfloat16,
                             "grouped_column"))
    records.append(
      _row_record(f"{mlp}.down_proj.weight",
                  num_modality,
                  hidden,
                  intermediate,
                  tp_size,
                  tp_rank,
                  torch.bfloat16,
                  grouped=True))
  return records


def build_formal_source_binding(config: Magi2FormalConfig,
                                tp_size: int,
                                tp_rank: int,
                                *,
                                sp_size: int = 1) -> Tuple[FormalBindingRecord, ...]:
  """Build the model-owned source slicing records for one TP rank.

  For ``tp_size == 1`` every source key is a full ``copy`` (identity); for ``tp_size > 1`` each
  record carries the fixed modality-major / segment-order slices of the formal layout.

  :param config: Formal architecture config.
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank in ``[0, tp_size)``.
  :param sp_size: Sequence-parallel degree; forwarded to the formal geometry validator.
  :returns: Records sorted by ``source_key``.
  :raises ValueError: On an invalid rank or sharded width.
  """

  if tp_size < 1 or not 0 <= tp_rank < tp_size:
    raise ValueError(f"invalid tp_rank {tp_rank} for tp_size {tp_size}")
  validate_formal_tp_geometry(config, tp_size, sp_size=sp_size)

  if tp_size == 1:
    records = []
    for key, (shape, dtype) in expected_formal_source_shapes(config).items():
      records.append(_copy_record(key, shape, dtype))
    return tuple(sorted(records, key=lambda record: record.source_key))

  records = []
  width = config.virtual_width
  records.append(
    _copy_record("pre_adapter.video_embedder.weight", (width, config.video_in_channels),
                 torch.float32))
  records.append(_copy_record("pre_adapter.video_embedder.bias", (width, ), torch.float32))
  records.append(
    _copy_record("pre_adapter.text_embedder.weight", (width, config.text_in_channels),
                 torch.float32))
  records.append(_copy_record("pre_adapter.text_embedder.bias", (width, ), torch.float32))
  records.append(
    _copy_record("pre_adapter.audio_embedder.weight", (width, config.audio_in_channels),
                 torch.float32))
  records.append(_copy_record("pre_adapter.audio_embedder.bias", (width, ), torch.float32))
  records.append(
    _copy_record("post_adapter.final_linear_video.weight", (config.video_in_channels, width),
                 torch.float32))
  records.append(
    _copy_record("post_adapter.final_linear_audio.weight", (config.audio_in_channels, width),
                 torch.float32))
  for layer_index in range(config.num_layers):
    records.extend(_layer_source_records(config, layer_index, tp_size, tp_rank))
  return tuple(sorted(records, key=lambda record: record.source_key))


def expected_formal_source_shapes(config: Magi2FormalConfig) -> Dict[str, Tuple[tuple, Any]]:
  """Return the full source shape and dtype of every formal checkpoint key.

  :param config: Formal architecture config.
  :returns: Mapping ``source_key -> (shape, torch.dtype)``.
  """

  shapes: Dict[str, Tuple[tuple, Any]] = {}
  width = config.virtual_width
  head_dim = config.head_dim
  hidden = config.hidden_size
  n = config.num_streams
  mhc_out = 2 * n + n * n
  q_size = config.num_heads_q * head_dim
  kv_size = config.num_heads_kv * head_dim

  shapes["pre_adapter.video_embedder.weight"] = ((width, config.video_in_channels), torch.float32)
  shapes["pre_adapter.video_embedder.bias"] = ((width, ), torch.float32)
  shapes["pre_adapter.text_embedder.weight"] = ((width, config.text_in_channels), torch.float32)
  shapes["pre_adapter.text_embedder.bias"] = ((width, ), torch.float32)
  shapes["pre_adapter.audio_embedder.weight"] = ((width, config.audio_in_channels), torch.float32)
  shapes["pre_adapter.audio_embedder.bias"] = ((width, ), torch.float32)
  shapes["post_adapter.final_linear_video.weight"] = ((config.video_in_channels, width),
                                                      torch.float32)
  shapes["post_adapter.final_linear_audio.weight"] = ((config.audio_in_channels, width),
                                                      torch.float32)

  for layer_index in range(config.num_layers):
    prefix = f"block.layers.{layer_index}"
    num_modality = 3 if layer_index in config.multimodal_layers else 1
    attention = f"{prefix}.attention"
    shapes[f"{attention}.pre_norm.weight"] = ((num_modality * hidden, ), torch.float32)
    shapes[f"{attention}.q_norm.weight"] = ((num_modality * head_dim, ), torch.float32)
    shapes[f"{attention}.k_norm.weight"] = ((num_modality * head_dim, ), torch.float32)
    shapes[f"{attention}.sinks"] = ((config.num_heads_q, ), torch.float32)
    shapes[f"{attention}.linear_g.weight"] = ((num_modality * config.num_heads_q, hidden),
                                              torch.float32)
    shapes[f"{attention}.linear_qkv.weight"] = ((num_modality * (q_size + 2 * kv_size), hidden),
                                                torch.bfloat16)
    shapes[f"{attention}.linear_proj.weight"] = ((num_modality * hidden, q_size), torch.bfloat16)
    for branch in ("attn", "mlp"):
      mhc = f"{prefix}.mhc_{branch}"
      shapes[f"{mhc}.proj.weight"] = ((num_modality * mhc_out, n * hidden), torch.float32)
      shapes[f"{mhc}.bias"] = ((mhc_out, ), torch.float32)
    mlp = f"{prefix}.mlp"
    if layer_index in config.moe.layers:
      moe = config.moe
      d_head = config.moe_width // moe.num_heads
      d_expert = moe.expert_intermediate_size
      shared = moe.shared_expert_intermediate_size
      specific = moe.modality_specific_expert_intermediate_size
      shapes[f"{mlp}.pre_norm.weight"] = ((3 * hidden, ), torch.float32)
      shapes[f"{mlp}.split_linear.weight"] = ((config.moe_width, hidden), torch.bfloat16)
      shapes[f"{mlp}.merge_linear.weight"] = ((hidden, config.moe_width), torch.bfloat16)
      shapes[f"{mlp}.shared_gate_up_proj.weight"] = ((2 * shared, hidden), torch.bfloat16)
      shapes[f"{mlp}.shared_down_proj.weight"] = ((hidden, shared), torch.bfloat16)
      shapes[f"{mlp}.modality_gate_up_proj.weight"] = ((3 * 2 * specific, hidden), torch.bfloat16)
      shapes[f"{mlp}.modality_down_proj.weight"] = ((3 * hidden, specific), torch.bfloat16)
      expert_rows = moe.num_heads * moe.num_experts
      shapes[f"{mlp}.moe_mlp.W_gate_up"] = ((expert_rows, 2 * d_expert, d_head), torch.bfloat16)
      shapes[f"{mlp}.moe_mlp.W_down"] = ((expert_rows, d_head, d_expert), torch.bfloat16)
      shapes[f"{mlp}.moe_mlp.router.weight"] = ((expert_rows, d_head), torch.float32)
      shapes[f"{mlp}.moe_mlp.router.expert_bias"] = ((expert_rows, ), torch.float32)
    else:
      intermediate = config.intermediate_size
      shapes[f"{mlp}.pre_norm.weight"] = ((num_modality * hidden, ), torch.float32)
      shapes[f"{mlp}.gate_up_proj.weight"] = ((num_modality * 2 * intermediate, hidden),
                                              torch.bfloat16)
      shapes[f"{mlp}.down_proj.weight"] = ((num_modality * hidden, intermediate), torch.bfloat16)
  return shapes


def formal_source_keys(config: Magi2FormalConfig) -> Tuple[str, ...]:
  """Return every formal source key in sorted order.

  :param config: Formal architecture config.
  :returns: Sorted tuple of checkpoint keys.
  """

  return tuple(sorted(expected_formal_source_shapes(config)))


def _apply_slice(source: torch.Tensor, item: FormalSlice) -> torch.Tensor:
  """Apply one rectangular slice to a source tensor."""

  tensor = source
  if item.row_range is not None:
    start, stop = item.row_range
    if start < 0 or stop > tensor.shape[0] or start >= stop:
      raise ValueError(f"row_range {(start, stop)} outside source dim 0 {tensor.shape[0]}")
    tensor = tensor[start:stop]
  if item.col_range is not None:
    if tensor.ndim < 2:
      raise ValueError(f"column slice on a {tensor.ndim}-D tensor")
    start, stop = item.col_range
    if start < 0 or stop > tensor.shape[1] or start >= stop:
      raise ValueError(f"col_range {(start, stop)} outside source dim 1 {tensor.shape[1]}")
    tensor = tensor[:, start:stop]
  return tensor


def apply_formal_binding(records: Iterable[FormalBindingRecord],
                         source_tensors: Mapping[str, torch.Tensor],
                         *,
                         strict: bool = True) -> Dict[str, torch.Tensor]:
  """Apply binding records to in-memory full source tensors (tests / converter oracle).

  :param records: Records from :func:`build_formal_source_binding`.
  :param source_tensors: Mapping of checkpoint key to full source tensor.
  :param strict: Reject missing source tensors and source dtype mismatches.
  :returns: Mapping of target key to local tensor in record order.
  :raises KeyError: On a missing source tensor when ``strict``.
  :raises ValueError: On shape/dtype mismatch.
  """

  bound: Dict[str, torch.Tensor] = {}
  for record in records:
    if record.source_key not in source_tensors:
      if strict:
        raise KeyError(f"source tensor {record.source_key!r} is missing")
      continue
    source = source_tensors[record.source_key]
    target_dtype = _resolve_dtype(record.target_dtype)
    if strict and source.dtype != target_dtype:
      raise ValueError(f"source tensor {record.source_key!r} has dtype {source.dtype}, expected "
                       f"{target_dtype}; the FP32 whitelist must not be cast")
    pieces = [_apply_slice(source, item) for item in record.slices]
    if len(pieces) == 1:
      local = pieces[0]
      if record.slices[0].col_range is not None:
        local = local.contiguous()
    elif all(item.col_range is None for item in record.slices):
      local = torch.cat(pieces, dim=0)
    elif all(item.row_range is None for item in record.slices):
      local = torch.cat(pieces, dim=1)
    else:
      raise ValueError(f"mixed row/column slices are not supported for {record.source_key!r}")
    if tuple(local.shape) != tuple(record.target_shape):
      raise ValueError(f"bound tensor {record.target_key!r} has shape {tuple(local.shape)}, "
                       f"expected {tuple(record.target_shape)}")
    if local.dtype != target_dtype:
      local = local.to(dtype=target_dtype)
    if record.target_key in bound:
      raise ValueError(f"duplicate target tensor {record.target_key!r}")
    bound[record.target_key] = local
  if strict:
    missing = sorted(set(source_tensors) - {record.source_key for record in records})
    if missing:
      raise ValueError(f"source tensors not covered by the formal binding: {missing[:8]}")
  return bound


def assert_no_generic_tp_plan(manifest: Mapping[str, Any]) -> None:
  """Reject any component manifest that carries a generic ``tp_plan`` block.

  Formal MAGI-2 components must use the model-owned TP8 sharding and the ``magi2_packed`` block;
  a generic DTensor ``tp_plan`` would be silently replayed by the TP planner base class.

  :param manifest: Component or packed manifest mapping.
  :raises ValueError: When a truthy ``tp_plan`` entry exists anywhere in the manifest.
  """

  if not isinstance(manifest, Mapping):
    return

  def _walk(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
      for key, child in value.items():
        if key == "tp_plan" and child not in (None, {}, []):
          raise ValueError(f"formal MAGI-2 component manifest must not carry a generic tp_plan "
                           f"(found at {path}.{key})")
        _walk(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
      for index, child in enumerate(value):
        _walk(child, f"{path}[{index}]")

  _walk(manifest, "manifest")
