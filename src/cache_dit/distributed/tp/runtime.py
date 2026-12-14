"""Single TP-group runtime state and pure-int sequence shard geometry."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch._guards import detect_fake_mode

from ...platforms import current_platform

_MAX_GEOMETRY_CACHE = 256


@dataclass(frozen=True)
class SequenceShardGeometry:
  """Pure Python integer geometry matching ``torch.tensor_split(global_seq_len, tp_size)``."""

  batch_size: int
  global_seq_len: int
  tp_size: int
  tp_rank: int
  local_seq_len: int
  local_offset: int
  pad_rows: int

  @property
  def padded_local_seq_len(self) -> int:
    return self.local_seq_len + self.pad_rows


def compute_sequence_shard_geometry(
  batch_size: int,
  global_seq_len: int,
  tp_size: int,
  tp_rank: int,
) -> SequenceShardGeometry:
  """Compute deterministic tensor_split geometry for one TP rank.

  :param batch_size: Batch dimension of the sequence tensor.
  :param global_seq_len: Unsharded sequence length within this TP group.
  :param tp_size: Number of ranks in the TP group.
  :param tp_rank: Local rank in ``[0, tp_size)``.
  :returns: Immutable pure-int shard geometry.
  """

  if batch_size < 0 or global_seq_len < 0:
    raise ValueError(
      f"batch_size and global_seq_len must be non-negative, got ({batch_size}, {global_seq_len}).")
  if tp_size < 1 or not (0 <= tp_rank < tp_size):
    raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={tp_size}.")

  base, rem = divmod(global_seq_len, tp_size)
  if tp_rank < rem:
    local_seq_len = base + 1
    local_offset = tp_rank * (base + 1)
  else:
    local_seq_len = base
    local_offset = rem * (base + 1) + (tp_rank - rem) * base
  padded_local = base + (1 if rem > 0 else 0)
  return SequenceShardGeometry(
    batch_size=int(batch_size),
    global_seq_len=int(global_seq_len),
    tp_size=int(tp_size),
    tp_rank=int(tp_rank),
    local_seq_len=int(local_seq_len),
    local_offset=int(local_offset),
    pad_rows=int(padded_local - local_seq_len),
  )


class TPGroupRuntime:
  """Per-model TP runtime owning pre-resolved ProcessGroup metadata and geometry cache."""

  def __init__(self, tp_group: dist.ProcessGroup) -> None:
    self.tp_group = tp_group
    # Pre-resolve once outside compiled regions to keep ProcessGroup lookups out of FX graphs.
    self.tp_size: int = dist.get_world_size(tp_group)
    self.tp_rank: int = dist.get_rank(tp_group)
    self.group_name: str = tp_group.group_name
    self._geometry_cache: dict[tuple[int, int], SequenceShardGeometry] = {}
    self._active_geometry: SequenceShardGeometry | None = None

  @property
  def active_geometry(self) -> SequenceShardGeometry | None:
    return self._active_geometry

  def get_geometry(
    self,
    batch_size: int,
    global_seq_len: int,
  ) -> SequenceShardGeometry:
    """Return cached pure-int geometry for ``(batch_size, global_seq_len)``."""

    if torch.compiler.is_compiling():
      return compute_sequence_shard_geometry(
        int(batch_size),
        int(global_seq_len),
        self.tp_size,
        self.tp_rank,
      )
    key = (int(batch_size), int(global_seq_len))
    geom = self._geometry_cache.get(key)
    if geom is not None:
      return geom
    if len(self._geometry_cache) >= _MAX_GEOMETRY_CACHE:
      self._geometry_cache.clear()
    geom = compute_sequence_shard_geometry(key[0], key[1], self.tp_size, self.tp_rank)
    self._geometry_cache[key] = geom
    return geom

  def set_active_geometry(
    self,
    batch_size: int,
    global_seq_len: int,
  ) -> SequenceShardGeometry:
    """Set and return the active sequence-parallel geometry for the current forward."""

    geom = self.get_geometry(batch_size, global_seq_len)
    self._active_geometry = geom
    return geom

  def clear_active_geometry(self) -> None:
    """Reset the per-forward active sequence-parallel geometry."""

    self._active_geometry = None

  def check_sequence_shape_consensus(
    self,
    batch_size: int,
    global_seq_len: int,
  ) -> tuple[bool, str | None]:
    """Check all TP ranks observed the same ``(B, S_cp)``; return ``(checked, error_msg)``."""

    if self.tp_size <= 1:
      return True, None
    if not torch.compiler.is_compiling() and detect_fake_mode() is not None:
      return False, None
    backend = (getattr(torch, current_platform.device_type, None)
               if current_platform.is_accelerator_available() else None)
    if getattr(backend, "is_current_stream_capturing", lambda: False)():
      return False, None
    key = (int(batch_size), int(global_seq_len))
    gathered: list[tuple[int, int] | None] = [None] * self.tp_size
    dist.all_gather_object(gathered, key, group=self.tp_group)
    if len(set(gathered)) != 1:
      return False, (
        f"TP sequence-parallel ranks observed mismatched (batch_size, global_seq_len) shapes: "
        f"{gathered}.")
    return True, None

  def verify_sequence_shape_consensus(self, batch_size: int, global_seq_len: int) -> bool:
    """Verify all TP ranks observed the same ``(B, S_cp)``; return False when skipped."""

    checked, error = self.check_sequence_shape_consensus(batch_size, global_seq_len)
    if error is not None:
      raise ValueError(error)
    return checked

  def resolve_local_sequence_geometry(
    self,
    batch_size: int,
    local_seq_len: int,
  ) -> SequenceShardGeometry:
    """Validate and return the active geometry for a sequence-sharded colwise input."""

    geom = self._active_geometry
    if geom is None:
      raise RuntimeError(
        "Sequence-parallel geometry is not active. Install sequence-parallel entry hooks or call "
        "runtime.set_active_geometry(batch_size, global_seq_len) before calling a shard_seq layer.")
    if geom.batch_size != batch_size or geom.local_seq_len != local_seq_len:
      raise ValueError(
        f"Expected local sequence shape ({geom.batch_size}, {geom.local_seq_len}) for "
        f"global_seq_len={geom.global_seq_len}, got ({batch_size}, {local_seq_len}).")
    return geom

  def resolve_global_sequence_geometry(
    self,
    batch_size: int,
    global_seq_len: int,
  ) -> SequenceShardGeometry:
    """Validate or derive the shard geometry for a full-sequence rowwise input."""

    geom = self._active_geometry
    if geom is None:
      return self.get_geometry(batch_size, global_seq_len)
    if geom.batch_size != batch_size or geom.global_seq_len != global_seq_len:
      raise ValueError(
        f"Expected global sequence shape ({geom.batch_size}, {geom.global_seq_len}), "
        f"got ({batch_size}, {global_seq_len}).")
    return geom


__all__ = [
  "SequenceShardGeometry",
  "TPGroupRuntime",
  "compute_sequence_shard_geometry",
]
