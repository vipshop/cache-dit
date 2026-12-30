"""Tensor-parallel shard geometry shared by streaming binding and checkpoint loading."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _lazy_chunk_bounds(*args) -> tuple[int, int]:
  from ...distributed.tensor_parallel.layers import local_chunk_bounds

  return local_chunk_bounds(*args)


_SHORT_MODE_ALIASES = {
  "col": "col",
  "colwise": "col",
  "shard0": "col",
  "row": "row",
  "rowwise": "row",
  "shard1": "row",
  "replicate": "replicate",
}


def normalize_shard_mode(mode: Any, *, default: str = "replicate") -> str:
  """Normalize a recorded TP shard mode to ``col``/``row``/``replicate``.

  :param mode: Recorded mode value.
  :param default: Mode used when ``mode`` is ``None`` or empty.
  :returns: Normalized short mode.
  """

  raw = default if mode is None or str(mode) == "" else str(mode)
  normalized = _SHORT_MODE_ALIASES.get(raw.lower())
  if normalized is None:
    raise ValueError(f"Unsupported native TP shard mode {mode!r}.")
  return normalized


def layer_packed_blocks(layer: Mapping[str, Any] | None) -> tuple[int, ...]:
  """Return a plan layer's packed block multiplicities.

  :param layer: Serialized TP plan layer entry, or ``None``.
  :returns: Positive block multiplicities, defaulting to ``(1,)``.
  """

  raw = (layer or {}).get("packed_blocks") or (1, )
  blocks = tuple(int(value) for value in raw)
  if not blocks or any(block <= 0 for block in blocks):
    raise ValueError(f"Invalid packed_blocks {blocks!r} in TP plan layer.")
  return blocks


def packed_local_len(
  full_size: int,
  packed_blocks: tuple[int, ...] = (1, ),
  tp_size: int = 1,
  tp_rank: int = 0,
  *,
  use_packed: bool = True,
) -> int:
  """Return the local feature width matching DTensor chunking and packed blocks.

  This mirrors ``_check_shard_shape`` in ``serialization.py``: packed projections shard each block
  separately and concatenate the local slices; mismatched block counts fall back to plain chunking.

  :param full_size: Full dimension size.
  :param packed_blocks: Block multiplicities along the sharded dimension.
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank.
  :param use_packed: Whether packed block sharding applies on this dimension.
  :returns: Local dimension size.
  """

  total_units = sum(packed_blocks)
  if (not use_packed or len(packed_blocks) <= 1 or total_units <= 0
      or full_size % total_units != 0):
    return _lazy_chunk_bounds(full_size, tp_size, tp_rank)[1]
  unit = full_size // total_units
  return sum(_lazy_chunk_bounds(unit * block, tp_size, tp_rank)[1] for block in packed_blocks)


def col_local_len(
  full_out: int,
  layer: Mapping[str, Any] | None,
  tp_size: int,
  tp_rank: int,
) -> int:
  """Return the local output width of a column-sharded plan layer.

  Fused projections record ``source_out_features``; each source is sharded with the layer's
  ``packed_blocks`` and the local widths are summed so the result matches the concatenated fused
  checkpoint shard.

  :param full_out: Full output width.
  :param layer: Serialized TP plan layer entry.
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank.
  :returns: Local output width.
  """

  packed = layer_packed_blocks(layer)
  source_outs = tuple(int(value) for value in ((layer or {}).get("source_out_features") or ()))
  if source_outs:
    return sum(packed_local_len(size, packed, tp_size, tp_rank) for size in source_outs)
  return packed_local_len(full_out, packed, tp_size, tp_rank)


def local_linear_shape(
  mode: str,
  layer: Mapping[str, Any] | None,
  tp_size: int,
  tp_rank: int,
  *,
  full_in: int,
  full_out: int,
) -> tuple[int, int]:
  """Return the local ``(in_features, out_features)`` of one TP plan layer.

  :param mode: Recorded TP shard mode.
  :param layer: Serialized TP plan layer entry.
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank.
  :param full_in: Full logical input width.
  :param full_out: Full logical output width.
  :returns: Local input and output widths.
  """

  normalized = normalize_shard_mode(mode)
  if normalized == "replicate":
    return full_in, full_out
  if normalized == "col":
    return full_in, col_local_len(full_out, layer, tp_size, tp_rank)
  if normalized == "row":
    local_in = packed_local_len(full_in,
                                layer_packed_blocks(layer),
                                tp_size,
                                tp_rank,
                                use_packed=False)
    return local_in, full_out
  raise ValueError(f"Unsupported native TP shard mode {mode!r}.")


def local_bias_len(
  mode: str,
  layer: Mapping[str, Any] | None,
  tp_size: int,
  tp_rank: int,
  *,
  full_out: int,
) -> int:
  """Return the local bias length for a TP plan layer.

  :param mode: Recorded TP shard mode.
  :param layer: Serialized TP plan layer entry.
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank.
  :param full_out: Full logical output width.
  :returns: Local bias length.
  """

  normalized = normalize_shard_mode(mode)
  if normalized == "col":
    return col_local_len(full_out, layer, tp_size, tp_rank)
  return full_out


def column_slice_ranges(
  full_rows: int,
  layer: Mapping[str, Any] | None,
  tp_size: int,
  tp_rank: int,
) -> tuple[tuple[int, int], ...]:
  """Return half-open row ranges of a column-sharded weight or bias.

  Packed projections slice every block independently and concatenate the local slices, producing
  multiple non-contiguous row ranges.

  :param full_rows: Full row count along dim 0.
  :param layer: Serialized TP plan layer entry.
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank.
  :returns: Tuple of half-open ``(start, end)`` row ranges in concatenation order.
  """

  packed = layer_packed_blocks(layer)
  if len(packed) > 1:
    total_units = sum(packed)
    if full_rows % total_units != 0:
      raise ValueError(f"Cannot split packed projection rows={full_rows} with "
                       f"packed_blocks={packed}.")
    unit = full_rows // total_units
    ranges: list[tuple[int, int]] = []
    offset = 0
    for block in packed:
      block_rows = unit * block
      start, length = _lazy_chunk_bounds(block_rows, tp_size, tp_rank)
      ranges.append((offset + start, offset + start + length))
      offset += block_rows
    return tuple(ranges)
  start, length = _lazy_chunk_bounds(full_rows, tp_size, tp_rank)
  return ((start, start + length), )


def row_slice_range(
  full_cols: int,
  tp_size: int,
  tp_rank: int,
) -> tuple[int, int]:
  """Return the half-open column range of a row-sharded weight.

  :param full_cols: Full column count (input features).
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank.
  :returns: Half-open ``(start, end)`` column range.
  """

  start, length = _lazy_chunk_bounds(full_cols, tp_size, tp_rank)
  return start, start + length
