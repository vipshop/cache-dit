"""SM120 gc_tp: row-segmented FP8, NVFP4, SVDQ W8A8, and BF16 GEMM + PCIe AR/RS/AG overlap."""

import math
import os
import traceback
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count

import torch
import torch.distributed as dist
from torch.distributed import _symmetric_memory as symm

from ..logger import init_logger
from .cuda_ext import _get_required_ops_module, cuda_ext_is_available
from .fp8 import _MODE_TO_ID

logger = init_logger(__name__)

__all__ = [
  "gc_tp_plans",
  "gc_tp_bf16_allgather_gemm",
  "gc_tp_bf16_gemm_allreduce",
  "gc_tp_bf16_gemm_reducescatter",
  "gc_tp_fp8_allgather_gemm",
  "gc_tp_fp8_gemm_allreduce",
  "gc_tp_fp8_scaled_gemm_allreduce",
  "gc_tp_fp8_scaled_gemm_reducescatter",
  "gc_tp_fp8_weight_only_gemm_allreduce",
  "gc_tp_nvfp4_allgather_gemm",
  "gc_tp_nvfp4_gemm_allreduce",
  "gc_tp_nvfp4_gemm_reducescatter",
  "gc_tp_nvfp4_weight_only_gemm_allreduce",
  "gc_tp_svdq_w8a8_allgather_gemm",
  "gc_tp_svdq_w8a8_gemm_allreduce",
  "gc_tp_svdq_w8a8_gemm_reducescatter",
]

Shape = tuple[int, int, int]
PlanRequest = (tuple[Shape, str | None, Sequence[int] | None]
               | tuple[Shape, str | None, Sequence[int] | None, str]
               | tuple[Shape, str | None, Sequence[int] | None, str, int])

_DEFAULT_FIRST_CHUNK_ROWS = 32
_BF16_ELEMENT_BYTES = 2
_CHUNK_RATIO_MIN_BYTES = 4 << 20
_TP2_CE_SLOTS = 3
_TP8_STAGING_SLOTS = 27
_TP8_ROW_ALIGN = 128
_TP8_CE_MODES = frozenset({"bf16", "per_row", "per_tensor", "per_block", "nvfp4"})
# SM120 dense Tensor Core throughput (FLOP/cycle/SM) and PCIe 5.0 x16 sustained P2P payload ceiling.
_SM120_FLOPS_PER_SM_CYCLE_BF16 = 1024.0
_SM120_FLOPS_PER_SM_CYCLE_FP8 = 2048.0
_SM120_GEMM_EFFICIENCY = 0.90
_PCIE5_X16_PAYLOAD_GB_S = 53.0
_DYNAMIC_PLAN_CACHE_SIZE = 64
_SUPPORTED_TP_SIZES = (2, 4, 8)
_DYNAMIC_TP_SIZES = (2, 4, 8)
_COLLECTIVE_TO_ID: dict[str, int] = {
  "all_reduce": 0,
  "reduce_scatter": 1,
  "all_gather": 2,
}
# Collectives whose plan splits rows into chunks that every rank must agree on.
_ROW_CHUNKED_COLLECTIVES = ("all_reduce", "reduce_scatter")


def _is_capturing() -> bool:
  return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _max_workspace_capacity_bytes(tp_size: int, native_plan: object | None = None) -> int:
  getter = getattr(native_plan, "max_workspace_capacity_bytes", None)
  if callable(getter):
    return int(getter(tp_size))
  # Fallback mirroring csrc/kernels/gc_tp/comm_common.h:max_workspace_capacity_bytes when _C_ops
  # is absent (e.g. CPU unit tests).
  return {2: 12 << 20, 4: 8 << 20, 8: 8 << 20}.get(tp_size, 4 << 20)


def _ipc_marker(rank: int) -> int:
  return ((rank + 1) * 0x517CC1B727220A95) & ((1 << 62) - 1)


@dataclass(frozen=True)
class _ModeSpec:
  mode_id: int
  n_align: int
  k_align: int
  elem_bytes: int
  row_align: int
  target_segs: int


# Per-mode C++ ID, physical alignment, output width, and default row-segmentation parameters.
_MODE_SPECS: dict[str | None, _ModeSpec] = {
  None: _ModeSpec(-1, 16, 16, 1, 0, 0),
  "per_row": _ModeSpec(_MODE_TO_ID["per_row"], 8, 16, 2, 32, 4),
  "per_tensor": _ModeSpec(_MODE_TO_ID["per_tensor"], 8, 16, 2, 32, 4),
  "per_block": _ModeSpec(_MODE_TO_ID["per_block"], 128, 128, 2, 32, 4),
  "bf16": _ModeSpec(3, 8, 1, 2, 8, 6),
  "svdq_w8a8": _ModeSpec(4, 128, 128, 2, 128, 8),
  "nvfp4": _ModeSpec(5, 128, 256, 2, 128, 12),
  "fp8_weight_only": _ModeSpec(6, 128, 64, 2, 32, 8),
  "nvfp4_weight_only": _ModeSpec(7, 128, 64, 2, 32, 8),
}


@dataclass(frozen=True)
class _PeerState:
  request_error: str | None
  signature: list[tuple[tuple[int, ...], str | None, object]]
  device_uuid: str | None
  accessible_uuids: frozenset[str]
  env_error: str | None = None
  device_props: tuple[int, int] | None = None


def _chunked_row_counts(
  m: int,
  n_pad: int,
  align: int,
  target_segs: int,
  *,
  capacity_bytes: int,
) -> tuple[int, ...]:
  max_rows = max(
    align,
    (capacity_bytes // (n_pad * _BF16_ELEMENT_BYTES)) // align * align,
  )
  if m <= max_rows:
    return (m, )
  blocks = m // align
  segs = min(blocks, max(math.ceil(m / max_rows), target_segs))
  base, rem = divmod(blocks, segs)
  counts = [(base + (1 if idx < rem else 0)) * align for idx in range(segs)]
  leftover = m - sum(counts)
  if leftover:
    counts[-1] += leftover
  return tuple(counts)


def _tp8_slot_bytes(capacity_bytes: int, native_plan: object | None = None) -> int:
  getter = getattr(native_plan, "tp8_slot_bytes", None)
  if callable(getter):
    return int(getter(capacity_bytes))
  # Fallback mirroring csrc/kernels/gc_tp/comm_common.h:tp8_ce_slot_cap when _C_ops is absent.
  return ((2 * 8 * capacity_bytes) // _TP8_STAGING_SLOTS) & ~15


def _tp8_row_counts(
  m: int,
  n_pad: int,
  capacity_bytes: int,
  native_plan: object | None = None,
) -> tuple[int, ...]:
  """Split ``m`` rows into TP8 AllReduce segments that fit 27-ring staging slots.

  Non-last segments are 128-aligned. At most ``min(12, blocks)`` base segments are
  targeted so common shapes use each of the 3 ring slots at most once per island
  sequence, while wide ``n_pad`` or very large ``m`` may produce more segments and
  wrap the 3-slot ring. ``m < 128`` returns a single ``(m,)`` segment.

  :param m: Total number of rows to split.
  :param n_pad: Padded output columns used to compute per-row bytes.
  :param capacity_bytes: CE arena byte capacity backing the staging ring.
  :param native_plan: Optional native plan class exposing ``tp8_slot_bytes``.
  :returns: Tuple of row segment sizes summing to ``m``.
  """
  align = _TP8_ROW_ALIGN
  slot_bytes = _tp8_slot_bytes(capacity_bytes, native_plan)
  max_rows = (slot_bytes // (n_pad * _BF16_ELEMENT_BYTES)) // align * align
  blocks = m // align
  rem = m - blocks * align
  if blocks == 0:
    return (m, )
  max_blocks = max(1, max_rows // align)
  segs = max(math.ceil(blocks / max_blocks), min(12, blocks))
  base, extra = divmod(blocks, segs)
  counts = [(base + (1 if i < extra else 0)) * align for i in range(segs)]
  if rem:
    if counts[-1] + rem <= max_rows:
      counts[-1] += rem
    else:
      counts.append(rem)
  return tuple(counts)


def _append_steps(
  counts: list[int],
  rem: int,
  step: int,
  m: int,
  align: int,
  *,
  merge_limit: int = 0,
) -> None:
  while rem > step:
    # Keep a trailing RS sliver from creating a tiny final DMA shorter than penultimate 4-SM reduce.
    if merge_limit and rem <= merge_limit and rem - step < step // 2:
      break
    counts.append(step)
    rem -= step
  # Merge a sub-alignment sliver into the prior chunk when m is not divisible by align.
  if rem > 0 and counts and rem < align and (m % align) != 0:
    counts[-1] += rem
  elif rem > 0:
    counts.append(rem)


def _progressive_row_counts(
  m: int,
  prefix: tuple[int, ...],
  step: int,
  align: int,
  *,
  merge_limit: int = 0,
) -> tuple[int, ...]:
  counts: list[int] = []
  rem = m
  for chunk in prefix:
    if rem <= chunk:
      break
    counts.append(chunk)
    rem -= chunk
  _append_steps(counts, rem, step, m, align, merge_limit=merge_limit)
  return tuple(counts)


def _compute_to_comm_ratio(
  mode: str,
  k_pad: int | None,
  tp_size: int,
  device: torch.device | None,
  *,
  collective: str = "all_reduce",
) -> float | None:
  """Estimate T_gemm / T_comm per row segment from device SM/clock throughput vs PCIe 5.0 x16."""
  if k_pad is None or device is None or not torch.cuda.is_available():
    return None
  props = torch.cuda.get_device_properties(device)
  # TODO(tp-sp): parameterize per-SM FLOPS and PCIe/NVLink bandwidth across NVGPU architectures.
  flops_per_cycle = (_SM120_FLOPS_PER_SM_CYCLE_BF16
                     if mode == "bf16" else _SM120_FLOPS_PER_SM_CYCLE_FP8)
  # props.clock_rate is in kHz; multi_processor_count * (clock_khz * 1e-9) * flops_per_cycle = TFLOPS.
  eff_tflops = (props.multi_processor_count * (props.clock_rate * 1e-9) * flops_per_cycle *
                _SM120_GEMM_EFFICIENCY)
  # Ring/bijection AllReduce transfers 2*(tp-1)/tp copies per rank; TP2 ReduceScatter transfers
  # half the rows per rank while computing all M rows, doubling R_RS = 2 * R_AR.
  eff_bw_gb_s = _PCIE5_X16_PAYLOAD_GB_S * tp_size / (2.0 * max(1, tp_size - 1))
  if collective == "reduce_scatter":
    eff_bw_gb_s *= 2.0
  return (2.0 * k_pad * eff_bw_gb_s) / (_BF16_ELEMENT_BYTES * eff_tflops * 1000.0)


def _ratio_row_counts(
  m: int,
  n_pad: int,
  align: int,
  ratio: float,
  *,
  capacity_bytes: int,
  collective: str = "all_reduce",
) -> tuple[int, ...] | None:
  """Map compute/comm ratio R = T_gemm / T_comm to a ramp, balanced, or reverse-taper schedule."""
  is_rs = collective == "reduce_scatter"
  slot_cap = (4 * capacity_bytes) // _TP2_CE_SLOTS
  tile_align = max(align, 128)
  max_slot_rows = (slot_cap // (n_pad * _BF16_ELEMENT_BYTES)) // tile_align * tile_align
  slot_cap_rows = 896 if is_rs else 512
  slot_rows = max(tile_align, min(slot_cap_rows, max_slot_rows))
  wide_step = slot_rows if is_rs else min(1024, max(slot_rows, slot_rows * 2))
  rs_merge_limit = max_slot_rows if is_rs else 0

  # Comm-bound (T_gemm << T_comm): small first chunk fires DMA immediately, then ramp to SOL.
  if ratio < 0.55 and is_rs:
    prefix: tuple[int, ...] = (max(tile_align, 256), )
    return (None if m < sum(prefix) + align else _progressive_row_counts(
      m, prefix, wide_step, align, merge_limit=rs_merge_limit))
  if ratio < 0.55 and align >= 128:
    return None if m < 768 + align else _progressive_row_counts(m, (256, 512), wide_step, align)
  if ratio < 0.55:
    prefix = (64, 256, 512) if ratio < 0.25 else (128, 256, 512)
    return (None if m < sum(prefix) +
            align else _progressive_row_counts(m, prefix, wide_step, align))

  # Balanced (T_gemm ~= T_comm): steady single-slot chunks align GEMM and DMA 1:1.
  if ratio <= 1.15:
    first = (max(tile_align, 384) if is_rs else max(tile_align, ((slot_rows * 3) // 4) //
                                                    tile_align * tile_align))
    return (None if m < first + slot_rows + align else _progressive_row_counts(
      m, (first, ), slot_rows, align, merge_limit=rs_merge_limit))

  # Compute-bound (T_gemm > T_comm): large early chunks keep GEMM SOL; small tail hides comm.
  suffix = (384, 256, 128)
  if m < sum(suffix) + tile_align:
    return None
  head: list[int] = []
  head_step = min(1024 if is_rs else 768, max(slot_rows, 512))
  _append_steps(head, m - sum(suffix), head_step, m, align)
  return tuple(head) + suffix


def _select_row_counts(
  mode: str | None,
  m: int,
  n_pad: int,
  explicit_counts: tuple[int, ...] | None,
  *,
  k_pad: int | None = None,
  tp_size: int = 2,
  device: torch.device | None = None,
  collective: str = "all_reduce",
  capacity_bytes: int | None = None,
  native_plan: object | None = None,
) -> tuple[int, ...]:
  if explicit_counts is not None:
    return explicit_counts
  if m <= 0:
    return ()
  cap = _max_workspace_capacity_bytes(tp_size) if capacity_bytes is None else capacity_bytes
  if tp_size == 8 and collective == "all_reduce":
    return _tp8_row_counts(m, n_pad, cap, native_plan)
  spec = _MODE_SPECS[mode]
  # Unit-scale E4M3 (row_align == 0) uses a fixed 32-row warmup prefix.
  if spec.row_align == 0:
    return ((_DEFAULT_FIRST_CHUNK_ROWS,
             m - _DEFAULT_FIRST_CHUNK_ROWS) if m > _DEFAULT_FIRST_CHUNK_ROWS else (m, ))

  ratio = (_compute_to_comm_ratio(mode, k_pad, tp_size, device, collective=collective)
           if m * n_pad * _BF16_ELEMENT_BYTES > _CHUNK_RATIO_MIN_BYTES
           and mode in ("per_row", "per_tensor", "per_block", "bf16", "svdq_w8a8") else None)
  counts = (None if ratio is None else _ratio_row_counts(
    m, n_pad, spec.row_align, ratio, capacity_bytes=cap, collective=collective))
  if counts is not None:
    return counts
  return _chunked_row_counts(m,
                             n_pad,
                             align=spec.row_align,
                             target_segs=spec.target_segs,
                             capacity_bytes=cap)


def _rs_row_plans(
  mode: str | None,
  m: int,
  n_pad: int,
  k_pad: int,
  tp_size: int,
  rank: int,
  device: torch.device | None,
  capacity_bytes: int,
  *,
  batch_size: int = 1,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
  m0 = (m + 1) // 2
  m1 = m - m0
  m_local, m_peer = (m0, m1) if rank == 0 else (m1, m0)
  if mode == "svdq_w8a8":
    m_local = ((batch_size * m_local + 127) // 128) * 128
    m_peer = ((batch_size * m_peer + 127) // 128) * 128
  elif mode == "nvfp4":
    m_local = batch_size * m_local
    m_peer = batch_size * m_peer
  local_rows = _select_row_counts(
    mode,
    m_local,
    n_pad,
    None,
    k_pad=k_pad,
    tp_size=tp_size,
    device=device,
    collective="reduce_scatter",
    capacity_bytes=capacity_bytes,
  )
  peer_rows = _select_row_counts(
    mode,
    m_peer,
    n_pad,
    None,
    k_pad=k_pad,
    tp_size=tp_size,
    device=device,
    collective="reduce_scatter",
    capacity_bytes=capacity_bytes,
  )
  return local_rows, peer_rows


def _negotiate_schedule_k(
  group: dist.ProcessGroup,
  size: int,
  layer_k_pads: Sequence[int],
) -> list[int]:
  """Agree on one padded K per row-chunked layer so every rank derives the same row schedule.

  A row-parallel layer shards K across ranks, so an odd full K padded per rank leaves each rank with
  a different physical Kpad. The row schedule depends on K, and every chunk boundary has to match
  the peer (ReduceScatter local/peer chunks, AllReduce chunk spans), so the schedule uses the group-
  maximum Kpad on every rank instead of the rank-local one.

  :param group: TP process group.
  :param size: TP group size.
  :param layer_k_pads: Rank-local padded K of each row-chunked layer, in layer order.
  :returns: Group-agreed padded K per layer, in the same order.

  The empty-list early return skips the collective, which is only safe because the preceding
  :func:`_negotiate_group` call already agreed on the per-layer collectives through ``signature``;
  keep this call after that negotiation.
  """

  local = list(layer_k_pads)
  if not local:
    return []
  gathered: list[list[int]] = [local] * size
  dist.all_gather_object(gathered, local, group=group)
  if any(len(pads) != len(local) for pads in gathered):
    raise ValueError("TP ranks must agree on the number of row-chunked gc_tp layers")
  return [max(pads[idx] for pads in gathered) for idx in range(len(local))]


def _first_group_error(group: dist.ProcessGroup, size: int, exc: RuntimeError | None) -> str | None:
  errors: list[str | None] = [None] * size
  dist.all_gather_object(errors, None if exc is None else str(exc), group=group)
  if exc is not None:
    traceback.clear_frames(exc.__traceback__)
  return next((err for err in errors if err is not None), None)


class _DynamicScaledPlan:
  """Lazy per-(M, batch_size) C++ Plan cache bound to one group-shared PcieWorkspace."""

  def __init__(
    self,
    native_plan: object,
    workspace: object,
    n_pad: int,
    k_pad: int,
    mode: str,
    max_entries: int = _DYNAMIC_PLAN_CACHE_SIZE,
    tp_size: int = 2,
    device: torch.device | None = None,
    *,
    collective: str = "all_reduce",
    rank: int = 0,
    schedule_k_pad: int | None = None,
    group: dist.ProcessGroup | None = None,
  ) -> None:
    self._native_plan = native_plan
    self._workspace: object | None = workspace
    self._n_pad = n_pad
    self._k_pad = k_pad
    # Row-parallel ReduceScatter ranks may hold different local padded K, so the row schedule is
    # derived from the group-agreed K instead of the rank-local one (see _negotiate_schedule_k).
    self._schedule_k_pad = k_pad if schedule_k_pad is None else schedule_k_pad
    self._mode = mode
    self._mode_id = _MODE_SPECS[mode].mode_id
    self._collective = collective
    self._max_entries = max_entries
    self._tp_size = tp_size
    self._rank = rank
    self._device = device
    self._group = group
    self._capacity_bytes = _max_workspace_capacity_bytes(tp_size, native_plan)
    self._cache: OrderedDict[tuple[int, int], object] = OrderedDict()
    self._pinned_keys: set[tuple[int, int]] = set()

  def _build_plan(self, workspace: object, m: int, batch_size: int) -> object:
    if self._collective == "all_reduce":
      rows = _select_row_counts(
        self._mode,
        m,
        self._n_pad,
        None,
        k_pad=self._schedule_k_pad,
        tp_size=self._tp_size,
        device=self._device,
        collective="all_reduce",
        capacity_bytes=self._capacity_bytes,
        native_plan=self._native_plan,
      )
      peer_rows: tuple[int, ...] = ()
    elif self._collective == "reduce_scatter":
      rows, peer_rows = _rs_row_plans(
        self._mode,
        m,
        self._n_pad,
        self._schedule_k_pad,
        self._tp_size,
        self._rank,
        self._device,
        self._capacity_bytes,
        batch_size=batch_size,
      )
    else:
      rows, peer_rows = (), ()
    self._verify_rows(m, batch_size, rows, peer_rows)
    return self._native_plan(*_native_plan_args(workspace, (
      m, self._n_pad, self._k_pad), self._mode_id, rows, peer_rows, self._collective, batch_size))

  def _verify_rows(self, m: int, batch_size: int, rows: tuple[int, ...],
                   peer_rows: tuple[int, ...]) -> None:
    """Fail when the row schedule diverges across ranks (``CACHE_DIT_GC_TP_VERIFY_ROWS=1``).

    :param m: Global row count this plan was built for.
    :param batch_size: Batch size this plan was built for.
    :param rows: Rank-local row chunks.
    :param peer_rows: Peer row chunks for ReduceScatter, empty otherwise.
    """

    if self._group is None or os.getenv("CACHE_DIT_GC_TP_VERIFY_ROWS") != "1":
      return
    local = (m, batch_size, rows, peer_rows)
    gathered: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = [local] * self._tp_size
    dist.all_gather_object(gathered, local, group=self._group)
    for idx, (peer_m, peer_batch, peer_local, peer_peer) in enumerate(gathered):
      if idx == self._rank:
        continue
      # ReduceScatter mirrors the chunks: rank r sends its local chunks to the peer, so the peer's
      # peer chunks have to equal ours and the other way around.
      expected_local = peer_rows if self._collective == "reduce_scatter" else rows
      expected_peer = rows if self._collective == "reduce_scatter" else peer_rows
      if (peer_m, peer_batch, peer_local, peer_peer) != (m, batch_size, expected_local,
                                                         expected_peer):
        raise RuntimeError("gc_tp row schedule diverged across TP ranks: "
                           f"local={local}, peers={gathered}")

  def _plan_for(self, m: int, batch_size: int = 1) -> object:
    key = (m, batch_size)
    capturing = _is_capturing()
    plan = self._cache.get(key)
    if plan is not None and capturing:
      # Pin Graph-captured Plans so subsequent eager shapes cannot evict live device descriptors.
      self._pinned_keys.add(key)
    if plan is not None:
      self._cache.move_to_end(key)
      return plan
    if capturing:
      raise RuntimeError(
        f"Cannot lazily build gc_tp plan for (m={m}, batch_size={batch_size}, "
        f"collective={self._collective!r}) during CUDA Graph capture; warm up eagerly first.")
    workspace = self._workspace
    if workspace is None:
      raise RuntimeError("Dynamic gc_tp plan was called after session teardown")
    plan = self._build_plan(workspace, m, batch_size)
    self._cache[key] = plan
    evict_key = (next((k for k in self._cache if k != key and k not in self._pinned_keys), None)
                 if len(self._cache) > self._max_entries else None)
    if evict_key is not None:
      del self._cache[evict_key]
    return plan

  def run_scaled(self, a: torch.Tensor, weight: torch.Tensor, a_scale: torch.Tensor,
                 w_scale: torch.Tensor, out: torch.Tensor) -> None:
    self._plan_for(a.size(0)).run_scaled(a, weight, a_scale, w_scale, out)

  def run_bf16(self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    self._plan_for(x.size(0)).run_bf16(x, weight, out)

  def run_nvfp4(self, qx: torch.Tensor, weight: torch.Tensor, sx: torch.Tensor,
                wscales: torch.Tensor, gx: torch.Tensor, wglobal_scales: torch.Tensor,
                out: torch.Tensor) -> None:
    self._plan_for(qx.size(0)).run_nvfp4(qx, weight, sx, wscales, gx, wglobal_scales, out)

  def run_nvfp4_rs(
    self,
    qx_local: torch.Tensor,
    sx_local: torch.Tensor,
    gx_local: torch.Tensor,
    qx_peer: torch.Tensor,
    sx_peer: torch.Tensor,
    gx_peer: torch.Tensor,
    weight: torch.Tensor,
    wscales: torch.Tensor,
    wglobal_scales: torch.Tensor,
    out: torch.Tensor,
    global_m: int,
    batch_size: int = 1,
  ) -> None:
    self._plan_for(global_m, batch_size).run_nvfp4_rs(qx_local, sx_local, gx_local, qx_peer,
                                                      sx_peer, gx_peer, weight, wscales,
                                                      wglobal_scales, out, global_m, batch_size)

  def run_nvfp4_ag(
    self,
    x_local: torch.Tensor,
    weight: torch.Tensor,
    wscales: torch.Tensor,
    wglobal_scales: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    global_m: int,
    batch_size: int = 1,
  ) -> None:
    self._plan_for(global_m, batch_size).run_nvfp4_ag(x_local, weight, wscales, wglobal_scales,
                                                      bias, out, global_m, batch_size)

  def run_fp8_weight_only(self, x: torch.Tensor, weight: torch.Tensor, wscales: torch.Tensor,
                          out: torch.Tensor) -> None:
    self._plan_for(x.size(0)).run_fp8_weight_only(x, weight, wscales, out)

  def run_nvfp4_weight_only(self, x: torch.Tensor, weight: torch.Tensor, wscales: torch.Tensor,
                            wglobal_scales: torch.Tensor, out: torch.Tensor) -> None:
    self._plan_for(x.size(0)).run_nvfp4_weight_only(x, weight, wscales, wglobal_scales, out)

  def run_svdq_w8a8(self, act: torch.Tensor, wgt: torch.Tensor, ascales: torch.Tensor,
                    wscales: torch.Tensor, lora_act: torch.Tensor | None,
                    lora_up: torch.Tensor | None, out: torch.Tensor, logical_m: int) -> None:
    self._plan_for(act.size(0)).run_svdq_w8a8(act, wgt, ascales, wscales, lora_act, lora_up, out,
                                              logical_m)

  def run_scaled_rs(self, a: torch.Tensor, weight: torch.Tensor, a_scale: torch.Tensor,
                    w_scale: torch.Tensor, out: torch.Tensor, batch_size: int) -> None:
    self._plan_for(a.size(0) // batch_size, batch_size).run_scaled_rs(a, weight, a_scale, w_scale,
                                                                      out)

  def run_bf16_rs(self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor,
                  batch_size: int) -> None:
    self._plan_for(x.size(0) // batch_size, batch_size).run_bf16_rs(x, weight, out)

  def run_scaled_ag(self, a_local: torch.Tensor, weight: torch.Tensor, a_scale_local: torch.Tensor,
                    w_scale: torch.Tensor, out: torch.Tensor, global_m: int,
                    batch_size: int) -> None:
    self._plan_for(global_m, batch_size).run_scaled_ag(a_local, weight, a_scale_local, w_scale, out)

  def run_bf16_ag(self, x_local: torch.Tensor, weight: torch.Tensor, out: torch.Tensor,
                  global_m: int, batch_size: int) -> None:
    self._plan_for(global_m, batch_size).run_bf16_ag(x_local, weight, out)

  def run_svdq_w8a8_rs(
    self,
    act_local: torch.Tensor,
    ascales_local: torch.Tensor,
    lora_local: torch.Tensor | None,
    act_peer: torch.Tensor,
    ascales_peer: torch.Tensor,
    lora_peer: torch.Tensor | None,
    wgt: torch.Tensor,
    wscales: torch.Tensor,
    lora_up: torch.Tensor | None,
    out: torch.Tensor,
    global_m: int,
    batch_size: int,
  ) -> None:
    self._plan_for(global_m, batch_size).run_svdq_w8a8_rs(
      act_local,
      ascales_local,
      lora_local,
      act_peer,
      ascales_peer,
      lora_peer,
      wgt,
      wscales,
      lora_up,
      out,
    )

  def run_svdq_w8a8_ag(
    self,
    x_local: torch.Tensor,
    wgt: torch.Tensor,
    wscales: torch.Tensor,
    smooth: torch.Tensor,
    lora_down: torch.Tensor | None,
    lora_up: torch.Tensor | None,
    bias: torch.Tensor | None,
    out_local: torch.Tensor,
    out_peer: torch.Tensor,
    global_m: int,
    batch_size: int,
  ) -> None:
    self._plan_for(global_m, batch_size).run_svdq_w8a8_ag(
      x_local,
      wgt,
      wscales,
      smooth,
      lora_down,
      lora_up,
      bias,
      out_local,
      out_peer,
    )

  def clear(self) -> None:
    self._cache.clear()
    self._pinned_keys.clear()
    self._workspace = None


_plans: dict[int, object] = {}
_plan_ranks: dict[int, int] = {}
_plan_ids = count(1)


class _IpcWorkspace:
  """Owns one group-shared symmetric-memory slab, peer mappings, and C++ PcieWorkspace."""

  def __init__(self, group: dist.ProcessGroup, local: torch.Tensor, handle: object,
               slabs: list[torch.Tensor], workspace: object) -> None:
    self.group = group
    self.local: torch.Tensor | None = local
    self.handle: object | None = handle
    self.slabs: list[torch.Tensor] | None = slabs
    self.workspace: object | None = workspace

  def _release(self, plan_ids: Sequence[int]) -> None:
    for plan_id in plan_ids:
      _plan_ranks.pop(plan_id, None)
      plan = _plans.pop(plan_id, None)
      if isinstance(plan, _DynamicScaledPlan):
        plan.clear()
    self.workspace = self.slabs = self.handle = None

  def close(self, plan_ids: Sequence[int] = (), *, sync: bool = True) -> None:
    """Stop active GPU users, unmap peer slabs, and synchronize before releasing local memory."""
    if self.local is None:
      return
    if _is_capturing():
      raise RuntimeError(
        "Cannot close tp_overlap IPC workspace during CUDA Graph capture; close eagerly after "
        "captured graphs using the workspace are retired.")
    if not dist.is_initialized():
      self._release(plan_ids)
      self.local = None
      return
    try:
      dist.get_rank(self.group)
    except ValueError:
      logger.warning(
        "gc_tp process group was destroyed before IPC teardown; releasing local memory "
        "without group barriers.")
      self._release(plan_ids)
      self.local = None
      return
    device = self.local.device
    try:
      if sync:
        try:
          torch.cuda.synchronize(device)
        except RuntimeError as exc:
          logger.warning(f"CUDA synchronize failed during tp_overlap teardown: {exc}")
        dist.barrier(group=self.group)
    finally:
      self._release(plan_ids)
    dist.barrier(group=self.group)
    self.local = None


class GcTpSession:
  """Persistent group-scoped dynamic gc_tp session with idempotent ordered teardown."""

  def __init__(self, ipc: _IpcWorkspace, plan_ids: Sequence[int], bindings: list[int]) -> None:
    self._ipc = ipc
    self._plan_ids = list(plan_ids)
    self.bindings = bindings
    self._detach_callbacks: list[Callable[[], None]] = []
    self._closed = False

  def add_detach(self, callback: Callable[[], None]) -> None:
    """Register a detach callback run before IPC teardown on :meth:`close`.

    :param callback: Zero-argument callback restoring a bound layer.
    """
    self._detach_callbacks.append(callback)

  def close(self) -> None:
    """Detach bound layers and release group IPC mappings idempotently.

    When any dynamic plan was captured into a CUDA Graph, closing calls process-wide
    ``torch._dynamo.reset()`` to retire captured CUDAGraphTrees before freeing symmetric IPC slabs.
    """
    if self._closed:
      return
    if _is_capturing():
      raise RuntimeError(
        "Cannot close tp_overlap IPC workspace during CUDA Graph capture; close eagerly after "
        "captured graphs using the workspace are retired.")
    self._closed = True
    for callback in self._detach_callbacks:
      callback()
    self._detach_callbacks.clear()
    if any(
        isinstance(_plans.get(plan_id), _DynamicScaledPlan) and _plans[plan_id]._pinned_keys
        for plan_id in self._plan_ids):
      # Retire CUDAGraphTrees before releasing symmetric-memory IPC slabs they captured.
      torch._dynamo.reset()
    self._ipc.close(self._plan_ids)


def _check_ipc_addressing(
  group: dist.ProcessGroup,
  size: int,
  slabs: Sequence[torch.Tensor],
  device: torch.device,
) -> str | None:
  """Verify every peer slab mapping writes to the exact offset read locally."""
  rank = group.rank()
  marker_bytes = 8 * size
  push_exc: RuntimeError | None = None
  try:
    marker = _ipc_marker(rank)
    for peer in range(size):
      slabs[peer][rank * 8:(rank + 1) * 8].view(torch.int64).fill_(marker)
    torch.cuda.synchronize(device)
  except RuntimeError as exc:
    push_exc = exc
  first_error = _first_group_error(group, size, push_exc)
  if first_error is not None:
    return f"IPC addressing marker push failed: {first_error}"
  dist.barrier(group=group)

  read_exc: RuntimeError | None = None
  try:
    observed = slabs[rank][:marker_bytes].view(torch.int64).cpu().tolist()
    expected = [_ipc_marker(src) for src in range(size)]
    if observed != expected:
      read_exc = RuntimeError(
        f"IPC addressing mismatch on rank {rank}: observed {observed}, expected {expected}")
  except RuntimeError as exc:
    read_exc = exc
  first_error = _first_group_error(group, size, read_exc)

  try:
    slabs[rank][:marker_bytes].zero_()
    torch.cuda.synchronize(device)
  except RuntimeError as exc:
    logger.warning(f"Failed to clear IPC addressing markers on rank {rank}: {exc}")
  dist.barrier(group=group)
  return first_error


def _open_ipc_workspace(
  group: dist.ProcessGroup,
  size: int,
  capacity: int,
  device: torch.device,
  ops: object,
  *,
  include_flashinfer: bool = True,
) -> _IpcWorkspace:
  if _is_capturing():
    raise RuntimeError(
      "Cannot initialize tp_overlap IPC workspace during CUDA Graph capture; initialize eagerly "
      "before capturing.")
  # Symmetric memory allocation can fail on restricted VMM/IPC environments.
  local: torch.Tensor | None = None
  alloc_exc: RuntimeError | None = None
  try:
    local = symm.empty(capacity, dtype=torch.uint8, device=device)
  except RuntimeError as exc:
    alloc_exc = exc
  first_error = _first_group_error(group, size, alloc_exc)
  if first_error is not None:
    raise RuntimeError(f"Cannot initialize tp_overlap IPC workspace: {first_error}") from alloc_exc

  local.zero_()
  torch.cuda.current_stream(device).synchronize()

  # CUDA IPC rendezvous and local PcieWorkspace share identical barrier-ordered teardown on error.
  handle: object | None = None
  slabs: list[torch.Tensor] | None = None
  workspace: object | None = None
  init_exc: RuntimeError | None = None
  try:
    handle = symm.rendezvous(local, group)
    slabs = [
      local if i == group.rank() else handle.get_buffer(i, local.shape, local.dtype)
      for i in range(size)
    ]
  except RuntimeError as exc:
    init_exc = exc
  first_error = _first_group_error(group, size, init_exc)
  if first_error is None:
    first_error = _check_ipc_addressing(group, size, slabs, device)
  if first_error is None:
    ws_exc: RuntimeError | None = None
    try:
      workspace = ops.gc_tp_pcie_workspace(slabs, group.rank(), include_flashinfer)
    except RuntimeError as exc:
      ws_exc = exc
    first_error = _first_group_error(group, size, ws_exc)
    init_exc = ws_exc
  if first_error is not None:
    # Unmap any peer views and synchronize the group before freeing local symmetric memory.
    del workspace, slabs, handle
    dist.barrier(group=group)
    del local
    raise RuntimeError(f"Cannot initialize tp_overlap IPC workspace: {first_error}") from init_exc

  return _IpcWorkspace(group, local, handle, slabs, workspace)


def _negotiate_group(
  group: dist.ProcessGroup,
  size: int,
  request_error: str | None,
  signature: list[tuple[tuple[int, ...], str | None, object]],
) -> tuple[object, torch.device] | None:
  ops = _get_required_ops_module() if cuda_ext_is_available() else None
  device = (torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else None)
  p2p_level = (os.getenv("NCCL_P2P_LEVEL") or "").strip().upper()

  env_error: str | None = None
  # TODO(tp-sp): relax BF16 tp_overlap gate to >=SM80/SM121 once multi-arch gc_tp is split.
  if device is None or torch.cuda.get_device_capability(device) != (12, 0):
    env_error = "SM120 required"
  elif not _HAS_ORDERED_EFFECTS:
    env_error = "PyTorch ordered custom-op effects required"
  elif ops is None or not hasattr(ops, "gc_tp_fp8_plan"):
    env_error = ("install a Cache-DiT CUDA wheel built with SM120a; rebuild the extension when an "
                 "older _C_ops without the renamed gc_tp_* symbols is loaded")
  elif os.getenv("NCCL_P2P_DISABLE") == "1" or p2p_level == "LOC":
    env_error = "NCCL_P2P_DISABLE=1 and NCCL_P2P_LEVEL=LOC are incompatible with tp_overlap"
  elif size == 8 and callable(getattr(ops.gc_tp_fp8_plan, "memop_available",
                                      None)) and not bool(ops.gc_tp_fp8_plan.memop_available()):
    env_error = "TP8 tp_overlap requires cuStreamBatchMemOp_v2 and cuMemcpyDtoDAsync_v2 support"

  if env_error is not None:
    device_uuid: str | None = None
    accessible_uuids: frozenset[str] = frozenset()
    device_props: tuple[int, int] | None = None
  else:
    # Check distinct local peer-accessible GPUs before symm.rendezvous (UNIX-socket IPC).
    props = torch.cuda.get_device_properties(device)
    device_uuid = str(props.uuid)
    # Row schedules are derived from SM count and clock rate (see _compute_to_comm_ratio), so
    # mixed SM120 SKUs would chunk rows differently per rank and desync the chunked collectives.
    device_props = (props.multi_processor_count, props.clock_rate)
    accessible_uuids = frozenset(
      str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())
      if i == device.index or torch.cuda.can_device_access_peer(device, i))

  local_state = _PeerState(request_error, signature, device_uuid, accessible_uuids, env_error,
                           device_props)
  peers: list[_PeerState] = [local_state] * size
  dist.all_gather_object(peers, local_state, group=group)
  for peer in peers:
    if peer.request_error is not None:
      raise ValueError(f"Invalid gc_tp plan on a TP rank: {peer.request_error}")
    if peer.signature != signature:
      raise ValueError("TP ranks must agree on output shapes, modes, and row counts")
  if not signature:
    return None

  reason = next((peer.env_error for peer in peers if peer.env_error is not None), None)
  if reason is not None:
    raise RuntimeError(f"Cannot enable tp_overlap: {reason}")

  uuids = {peer.device_uuid for peer in peers}
  if len(uuids) != size or any(not uuids.issubset(peer.accessible_uuids) for peer in peers):
    raise RuntimeError(
      "Cannot enable tp_overlap: each TP rank needs a distinct local GPU with access to every peer")
  props_set = {peer.device_props for peer in peers}
  if len(props_set) != 1:
    raise RuntimeError(
      "Cannot enable tp_overlap: every TP rank must use a GPU with the same SM count and clock "
      f"rate, got {sorted(props_set)}")
  return ops, device


def _validate_sp_collective(
  collective: str,
  mode: str | None,
  k_pad: int,
  tp_size: int,
) -> str | None:
  if tp_size != 2:
    # TODO(tp-sp): extend RS/AG gc_tp beyond TP2 (e.g. TP4 Copy Engine).
    return f"tp_overlap with {collective!r} requires TP2, got TP{tp_size}"
  if mode not in ("per_row", "per_block", "bf16", "svdq_w8a8", "nvfp4"):
    return f"Unsupported mode {mode!r} for {collective!r} gc_tp"
  if collective == "all_gather" and mode == "bf16" and k_pad % 8:
    return f"BF16 all_gather gc_tp requires K multiple of 8, got K={k_pad}"
  return None


def _validate_gc_tp_spec(
  n_pad: int,
  k_pad: int,
  mode: str | None,
  collective: str,
  tp_size: int,
  *,
  allow_unit: bool,
) -> str | None:
  spec = _MODE_SPECS.get(mode)
  if spec is None or (not allow_unit and mode is None):
    return f"Unsupported gc_tp mode {mode!r}"
  if collective not in _COLLECTIVE_TO_ID:
    return f"Unsupported gc_tp collective {collective!r}"
  if n_pad <= 0 or k_pad <= 0 or n_pad % spec.n_align or k_pad % spec.k_align:
    return f"Invalid physical N or K (Npad={n_pad}, Kpad={k_pad}) for mode {mode!r}"
  if mode == "nvfp4" and tp_size not in (2, 4, 8):
    return (f"Unsupported gc_tp mode {mode!r} for TP{tp_size} overlap "
            "(supports TP2/TP4/TP8 AllReduce)")
  if tp_size == 8 and collective == "all_reduce" and mode not in _TP8_CE_MODES:
    return f"Unsupported gc_tp mode {mode!r} for TP8 AllReduce overlap"
  if collective in ("reduce_scatter", "all_gather"):
    return _validate_sp_collective(collective, mode, k_pad, tp_size)
  return None


def _native_plan_args(
  workspace: object,
  shape: Shape,
  mode_id: int,
  rows: tuple[int, ...],
  peer_rows: tuple[int, ...],
  collective: str,
  batch_size: int,
) -> tuple[object, ...]:
  if collective == "all_reduce":
    return (workspace, *shape, rows, mode_id)
  if collective == "reduce_scatter":
    return (workspace, *shape, rows, mode_id, _COLLECTIVE_TO_ID[collective], batch_size, peer_rows)
  return (workspace, *shape, (), mode_id, _COLLECTIVE_TO_ID[collective], batch_size)


def open_gc_tp_session(
  group: dist.ProcessGroup,
  layer_specs: Sequence[tuple[int, int, str] | tuple[int, int, str, str]],
  *,
  extra_error: str | None = None,
) -> GcTpSession:
  """Open a group-scoped dynamic gc_tp session for TP AR/RS/AG FP8, NVFP4, SVDQ W8A8, and BF16
  layers.

  TP2 dynamic sessions support AllReduce/ReduceScatter/AllGather overlap for ``bf16``, scaled FP8
  modes, ``svdq_w8a8``, and ``nvfp4``. TP4 and TP8 dynamic sessions support AllReduce overlap for
  ``bf16``, scaled FP8 modes, and ``nvfp4``; TP4 sessions also overlap ``svdq_w8a8``.

  :param group: TP2, TP4, or TP8 process group.
  :param layer_specs: Per-layer ``(Npad, Kpad, mode[, collective])`` tuples in module order.
  :param extra_error: Optional caller-side local error deferred into the same group handshake so
    all ranks fail together instead of raising on one rank and leaving peers blocked.
  :returns: Active :class:`GcTpSession`.
  """
  size = group.size()
  if size not in _DYNAMIC_TP_SIZES:
    raise ValueError(f"tp_overlap requires a TP2, TP4, or TP8 process group, got TP{size}.")
  if not layer_specs:
    raise ValueError("layer_specs must be non-empty for tp_overlap.")

  normalized: list[tuple[int, int, str, str]] = []
  for entry in layer_specs:
    if len(entry) == 3:
      normalized.append((*entry, "all_reduce"))
    elif len(entry) == 4:
      normalized.append(entry)
    else:
      raise ValueError(f"Expected 3- or 4-tuple gc_tp layer spec, got {entry!r}.")
  # Defer local validation errors into the group all_gather so mismatched ranks fail together
  # without deadlocking healthy peers waiting on the collective.
  request_error: str | None = None
  for n_pad, k_pad, mode, collective in normalized:
    request_error = _validate_gc_tp_spec(n_pad, k_pad, mode, collective, size, allow_unit=False)
    if request_error is not None:
      break
  if request_error is None:
    request_error = extra_error

  ops, device = _negotiate_group(
    group,
    size,
    request_error,
    [(((k_pad, ) if collective == "all_gather" else (n_pad, )), mode, collective)
     for n_pad, k_pad, mode, collective in normalized],
  )
  native_plan = ops.gc_tp_fp8_plan
  max_cap = _max_workspace_capacity_bytes(size, native_plan)
  # Negotiate before mapping the IPC workspace so a disagreement fails without leaking symmetric memory.
  schedule_k = iter(
    _negotiate_schedule_k(
      group,
      size,
      [k_pad for _, k_pad, _, collective in normalized if collective in _ROW_CHUNKED_COLLECTIVES],
    ))
  # Dynamic sessions only run CE-capable modes (never unit E4M3), halving slab VRAM.
  include_flashinfer = False
  capacity = native_plan.workspace_bytes(max_cap, size, include_flashinfer)
  ipc = _open_ipc_workspace(
    group,
    size,
    capacity,
    device,
    ops,
    include_flashinfer=include_flashinfer,
  )
  if any(entry[3] == "reduce_scatter" for entry in normalized):
    # Pre-allocate the shared ReduceScatter send scratch on the default CUDA allocator so
    # CUDAGraphTrees warmup never allocates a persistent workspace buffer inside its private pool.
    scratch_exc: RuntimeError | None = None
    try:
      ipc.workspace.ensure_rs_send_scratch()
    except RuntimeError as exc:
      scratch_exc = exc
    first_error = _first_group_error(group, size, scratch_exc)
    if first_error is not None:
      ipc.close(sync=False)
      raise RuntimeError(
        f"Cannot allocate tp_overlap ReduceScatter scratch: {first_error}") from scratch_exc

  rank = group.rank()
  # ReduceScatter plans are keyed by the negotiated schedule K as well, so two layers that share a
  # rank-local spec but negotiated different schedule K never reuse one row schedule.
  key_to_id: dict[tuple[int, int, str, str, int | None], int] = {}
  dynamic_plans: dict[int, _DynamicScaledPlan] = {}
  bindings: list[int] = []
  for n_pad, k_pad, mode, collective in normalized:
    schedule_k_pad = next(schedule_k) if collective in _ROW_CHUNKED_COLLECTIVES else None
    key = (n_pad, k_pad, mode, collective, schedule_k_pad)
    plan_id = key_to_id.get(key)
    if plan_id is None:
      plan_id = next(_plan_ids)
      key_to_id[key] = plan_id
      dynamic_plans[plan_id] = _DynamicScaledPlan(
        native_plan,
        ipc.workspace,
        n_pad,
        k_pad,
        mode,
        tp_size=size,
        device=device,
        collective=collective,
        rank=rank,
        schedule_k_pad=schedule_k_pad,
        group=group,
      )
    bindings.append(plan_id)
  _plans.update(dynamic_plans)
  for plan_id in dynamic_plans:
    _plan_ranks[plan_id] = rank
  if rank == 0:
    logger.info(
      "Enabled tp_overlap on TP%d group (%d layer(s), %d dynamic plan(s)).",
      size,
      len(bindings),
      len(dynamic_plans),
    )
  return GcTpSession(ipc, list(dynamic_plans), bindings)


def _unpack_plan_request(
  req: PlanRequest, ) -> tuple[Shape, str | None, Sequence[int] | None, str, int]:
  if len(req) == 3:
    shape, mode, counts = req
    return shape, mode, counts, "all_reduce", 1
  if len(req) == 4:
    shape, mode, counts, collective = req
    return shape, mode, counts, collective, 1
  if len(req) == 5:
    return req
  raise ValueError(f"Expected 3-, 4-, or 5-tuple gc_tp plan request, got {req!r}.")


@contextmanager
def gc_tp_plans(
  group: dist.ProcessGroup,
  requests: Sequence[PlanRequest],
  *,
  extra_error: str | None = None,
) -> Iterator[list[int]]:
  """Share GEMM + PCIe AR/RS/AG gc_tp plans and one IPC mapping across a TP group.

  Each request is ``((M, Npad, Kpad), mode, row_counts[, collective[, batch_size]])``. Native FP8
  scale modes (``per_row``, ``per_tensor``, ``per_block``), ``bf16``, ``nvfp4`` (AllReduce on
  TP2/TP4/TP8; ReduceScatter/AllGather on TP2), and ``svdq_w8a8`` produce BF16; ``mode=None``
  selects unit-scale E4M3. TP8 CE plans use 128-aligned non-last row segments sized to the
  27-slot staging ring.

  :param group: Tensor-parallel process group (TP2, TP4, or TP8).
  :param requests: Sequence of static plan requests per rank.
  :param extra_error: Optional caller-side local error deferred into the same group handshake so
    all ranks fail together with this message instead of deadlocking healthy peers.
  :returns: List of active plan ids aligned with ``requests``.
  """
  size = group.size()
  if size not in _SUPPORTED_TP_SIZES:
    raise RuntimeError(f"tp_overlap requires a TP2, TP4, or TP8 process group, got TP{size}.")

  parsed: list[tuple[Shape, str | None, tuple[int, ...] | None, str, int]] = []
  request_error: str | None = None
  for req in requests:
    shape, mode, counts, collective, batch_size = _unpack_plan_request(req)
    if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
      request_error = "Expected positive (M, N, K) per rank"
      break
    if type(batch_size) is not int or batch_size <= 0:
      request_error = "Expected positive int batch_size"
      break
    m, n, k = shape
    request_error = _validate_gc_tp_spec(n, k, mode, collective, size, allow_unit=True)
    if request_error is not None:
      break
    if collective != "all_reduce" and counts is not None:
      request_error = f"Explicit row_counts are not supported for {collective!r}"
      break
    if collective != "all_reduce":
      parsed.append(((m, n, k), mode, None, collective, batch_size))
      continue
    if batch_size != 1:
      request_error = "AllReduce gc_tp expects batch_size == 1"
      break
    if mode == "svdq_w8a8" and m % 128:
      request_error = "SVDQ W8A8 gc_tp requires M multiple of 128"
      break
    if counts is not None and (any(type(r) is not int or r <= 0
                                   for r in counts) or sum(counts) != m):
      request_error = "Positive row counts must cover M"
      break
    if mode == "svdq_w8a8" and counts is not None and any(r % 128 for r in counts):
      request_error = "SVDQ W8A8 row segments must be multiples of 128"
      break
    if counts is not None and (mode == "nvfp4" or size == 8) and any(r % 128 for r in counts[:-1]):
      request_error = "Non-last row segments must be multiples of 128 for this TP/mode"
      break
    parsed.append(
      ((m, n, k), mode, None if counts is None else tuple(counts), collective, batch_size))

  # Unit-scale E4M3 requires equal local Kpad; AG requires equal global M & Kpad.
  signatures: list[tuple[tuple[int, ...], str | None, object]] = []
  for shape, mode, counts, collective, batch_size in parsed:
    if collective == "all_reduce":
      signatures.append((shape if mode is None else shape[:2], mode, counts))
    elif collective == "all_gather":
      signatures.append(((shape[0], shape[2]), mode, (collective, batch_size)))
    else:
      signatures.append((shape[:2], mode, (collective, batch_size)))

  if request_error is None:
    request_error = extra_error
  negotiated = _negotiate_group(group, size, request_error, signatures)
  if negotiated is None:
    yield []
    return

  ops, device = negotiated
  native_plan = ops.gc_tp_fp8_plan
  max_cap = _max_workspace_capacity_bytes(size, native_plan)
  rank = group.rank()
  schedule_k = iter(
    _negotiate_schedule_k(
      group,
      size,
      [shape[2] for shape, _, _, collective, _ in parsed if collective in _ROW_CHUNKED_COLLECTIVES],
    ))

  unique_parsed = list(dict.fromkeys(parsed))
  need_whole_bytes = []
  for shape, mode, _, collective, batch_size in unique_parsed:
    if collective != "all_gather":
      if collective == "reduce_scatter" and mode == "svdq_w8a8":
        rows_need = max(128, ((batch_size * ((shape[0] + 1) // 2) + 127) // 128) * 128)
      elif collective == "reduce_scatter" and mode == "nvfp4":
        rows_need = max(128, batch_size * ((shape[0] + 1) // 2))
      else:
        rows_need = shape[0]
      need_whole_bytes.append(rows_need * shape[1] * _MODE_SPECS[mode].elem_bytes)
      continue
    m_half = (shape[0] + 1) // 2
    if mode == "svdq_w8a8":
      m_half = max(128, batch_size * m_half)
    row_bytes = int(native_plan.ag_row_pack_bytes(shape[2], _MODE_SPECS[mode].mode_id))
    need_whole_bytes.append(max(16, ((m_half * row_bytes + 15) // 16) * 16))
  max_whole = max(need_whole_bytes)

  specs: list[tuple[Shape, str | None, tuple[int, ...], tuple[int, ...], str, int]] = []
  for shape, mode, counts, collective, batch_size in parsed:
    m, n, k = shape
    if collective == "all_reduce":
      rows = _select_row_counts(
        mode,
        m,
        n,
        counts,
        k_pad=next(schedule_k),
        tp_size=size,
        device=device,
        collective="all_reduce",
        capacity_bytes=max_cap,
        native_plan=native_plan,
      )
      specs.append((shape, mode, rows, (), collective, batch_size))
    elif collective == "reduce_scatter":
      local_rows, peer_rows = _rs_row_plans(mode,
                                            m,
                                            n,
                                            next(schedule_k),
                                            size,
                                            rank,
                                            device,
                                            max_cap,
                                            batch_size=batch_size)
      specs.append((shape, mode, local_rows, peer_rows, collective, batch_size))
    else:
      specs.append((shape, mode, (), (), collective, batch_size))

  unique_specs = list(dict.fromkeys(specs))
  # TP8 supports only CE AllReduce modes, so static TP8 always uses the single-arena CE slab.
  include_flashinfer = (size != 8 and (any(mode is None for _, mode, _, _, _, _ in unique_specs) or
                                       (size == 4 and max_whole < 256)))
  capacity = native_plan.workspace_bytes(max_cap if size == 8 else max_whole, size,
                                         include_flashinfer)

  ipc = _open_ipc_workspace(
    group,
    size,
    capacity,
    device,
    ops,
    include_flashinfer=include_flashinfer,
  )

  # Aggregate C++ plan construction errors before publishing any plan IDs.
  created: dict[tuple[Shape, str | None, tuple[int, ...], tuple[int, ...], str, int],
                tuple[int, object]] = {}
  build_exc: RuntimeError | None = None
  try:
    for spec in unique_specs:
      shape, mode, rows, peer_rows, collective, batch_size = spec
      args = _native_plan_args(ipc.workspace, shape, _MODE_SPECS[mode].mode_id, rows, peer_rows,
                               collective, batch_size)
      created[spec] = (next(_plan_ids), native_plan(*args))
  except RuntimeError as exc:
    build_exc = exc
  first_error = _first_group_error(group, size, build_exc)
  if first_error is not None:
    created.clear()
    args = ()
    if build_exc is not None and build_exc.__traceback__ is not None:
      traceback.clear_frames(build_exc.__traceback__)
    ipc.close(sync=False)
    raise RuntimeError(f"Cannot initialize tp_overlap plan: {first_error}") from build_exc

  spec_to_id = {spec: plan_id for spec, (plan_id, _) in created.items()}
  _plans.update(created.values())
  for plan_id in spec_to_id.values():
    _plan_ranks[plan_id] = rank
  # Drop local C++ Plan refs before yield so ipc.close() destroys PcieWorkspace before barrier.
  created.clear()
  try:
    yield [spec_to_id[spec] for spec in specs]
  finally:
    # Callers that captured static plans inside CUDA Graphs must retire those graphs before exit.
    ipc.close(list(spec_to_id.values()))


def _check_bf16_matrices(
  x: torch.Tensor,
  weight: torch.Tensor,
  *,
  k_align: int = 1,
  allow_empty_m: bool = False,
) -> None:
  torch._check(x.dim() == 2 and weight.dim() == 2)
  torch._check(x.device == weight.device and x.device.type == "cuda")
  torch._check(x.dtype == weight.dtype == torch.bfloat16)
  torch._check(x.is_contiguous() and weight.is_contiguous())
  torch._check((allow_empty_m or x.size(0) > 0) and weight.size(0) > 0 and x.size(1) > 0)
  torch._check(x.size(1) == weight.size(1) and weight.size(0) % 8 == 0 and x.size(1) % k_align == 0)


def _check_matrices(
  a: torch.Tensor,
  weight: torch.Tensor,
  n_align: int,
  *,
  allow_empty_m: bool = False,
) -> None:
  torch._check(a.dim() == 2 and weight.dim() == 2)
  torch._check(a.device == weight.device and a.device.type == "cuda")
  torch._check(a.dtype == weight.dtype == torch.float8_e4m3fn)
  torch._check(a.is_contiguous() and weight.is_contiguous())
  torch._check(a.size(1) == weight.size(1))
  torch._check((allow_empty_m or a.size(0) > 0) and weight.size(0) > 0 and a.size(1) > 0)
  torch._check(weight.size(0) % n_align == 0 and a.size(1) % 16 == 0)


def _check_fp8_scales(device: torch.device, *scales: torch.Tensor) -> None:
  for scale in scales:
    torch._check(scale.device == device and scale.dtype == torch.float32 and scale.is_contiguous())


def _check_ag_local_rows(local_rows: int, global_m: int, batch_size: int) -> None:
  torch._check(batch_size > 0 and global_m > 0 and local_rows % batch_size == 0)
  m_local = local_rows // batch_size
  m0 = (global_m + 1) // 2
  torch._check(m_local == m0 or m_local == global_m - m0)


def _require_plan(plan: int, label: str = "FP8") -> object:
  plan_obj = _plans.get(plan)
  if plan_obj is None:
    raise ValueError(f"Unknown or expired {label} gc_tp plan id: {plan}")
  return plan_obj


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_fp8_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_fp8_gemm_allreduce(a: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  """Compute the replicated unit-scale E4M3 GEMM + AllReduce result ``[M, Npad]``.

  :param a: Quantized E4M3 activation ``[M, Kpad]`` on CUDA.
  :param weight: Quantized E4M3 weight ``[Npad, Kpad]`` on CUDA.
  :param plan: Active unit-scale plan id created by ``gc_tp_plans``.
  :returns: Replicated E4M3 output ``[M, Npad]``.
  """
  plan_obj = _require_plan(plan)
  out = a.new_empty((a.size(0), weight.size(0)))
  plan_obj.run(a, weight, out)
  return out


@gc_tp_fp8_gemm_allreduce.register_fake
def _fake_e4m3(a: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  _check_matrices(a, weight, 16)
  return a.new_empty((a.size(0), weight.size(0)))


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_fp8_scaled_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_fp8_scaled_gemm_allreduce(
  a: torch.Tensor,
  weight: torch.Tensor,
  a_scale: torch.Tensor,
  w_scale: torch.Tensor,
  plan: int,
) -> torch.Tensor:
  """Sum rank-local scaled, bias-free FP8 GEMMs into replicated BF16 ``[M, Npad]``.

  :param a: Quantized E4M3 activation ``[M, Kpad]`` on CUDA.
  :param weight: Quantized E4M3 weight ``[Npad, Kpad]`` on CUDA.
  :param a_scale: FP32 activation scale tensor matching the plan's granularity.
  :param w_scale: FP32 weight scale tensor matching the plan's granularity.
  :param plan: Active scaled plan id created by ``gc_tp_plans``.
  :returns: Replicated BF16 output ``[M, Npad]``.
  """
  plan_obj = _require_plan(plan)
  out = a.new_empty((a.size(0), weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_scaled(a, weight, a_scale, w_scale, out)
  return out


@gc_tp_fp8_scaled_gemm_allreduce.register_fake
def _fake_bf16(a: torch.Tensor, weight: torch.Tensor, a_scale: torch.Tensor, w_scale: torch.Tensor,
               plan: int) -> torch.Tensor:
  _check_matrices(a, weight, 8)
  _check_fp8_scales(a.device, a_scale, w_scale)
  return a.new_empty((a.size(0), weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_bf16_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_bf16_gemm_allreduce(x: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  """Sum rank-local bias-free BF16 GEMMs into replicated BF16 ``[M, N]``.

  Callers with ``bias=True`` add bias once after the reduction (unlike DTensor's rank-0 ``addmm``
  pre-reduce bias, matching post-reduce reference bit-for-bit).

  :param x: Contiguous BF16 activation ``[M, K]`` on CUDA.
  :param weight: Contiguous BF16 weight ``[N, K]`` on CUDA (``N % 8 == 0``).
  :param plan: Active BF16 gc_tp plan id created by ``open_gc_tp_session`` or
    ``gc_tp_plans``.
  :returns: Replicated BF16 output ``[M, N]``.
  """
  plan_obj = _require_plan(plan, "BF16")
  out = x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_bf16(x, weight, out)
  return out


@gc_tp_bf16_gemm_allreduce.register_fake
def _fake_bf16_dense(x: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  _check_bf16_matrices(x, weight)
  return x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_svdq_w8a8_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_svdq_w8a8_gemm_allreduce(
  act: torch.Tensor,
  wgt: torch.Tensor,
  ascales: torch.Tensor,
  wscales: torch.Tensor,
  lora_act: torch.Tensor | None,
  lora_up: torch.Tensor | None,
  plan: int,
  logical_m: int,
) -> torch.Tensor:
  """Sum rank-local bias-free SVDQ W8A8 GEMMs into replicated BF16 ``[Mpad, Npad]``.

  :param act: Quantized E4M3 activation ``[Mpad, Kpad]`` on CUDA (128-aligned).
  :param wgt: Quantized E4M3 weight ``[Npad, Kpad]`` on CUDA (128-aligned).
  :param ascales: Per-row FP32 activation scales ``[Mpad]`` on CUDA.
  :param wscales: Per-output-channel FP32 weight scales ``[Npad]`` on CUDA.
  :param lora_act: Optional BF16 LoRA-down activation ``[Mpad, rank]``, paired with ``lora_up``.
  :param lora_up: Optional BF16 LoRA-up weight ``[Npad, rank]``, paired with ``lora_act``.
  :param plan: Active SVDQ W8A8 gc_tp plan id created by ``open_gc_tp_session`` or
    ``gc_tp_plans``.
  :param logical_m: Unpadded valid row count ``0 < logical_m <= Mpad`` to reduce across ranks.
  :returns: Replicated BF16 output ``[Mpad, Npad]`` (rows ``< logical_m`` reduced).
  """
  plan_obj = _require_plan(plan, "SVDQ W8A8")
  out = act.new_empty((act.size(0), wgt.size(0)), dtype=torch.bfloat16)
  plan_obj.run_svdq_w8a8(act, wgt, ascales, wscales, lora_act, lora_up, out, logical_m)
  return out


def _check_svdq_lora(
  device: torch.device,
  n_pad: int,
  lora_up: torch.Tensor | None,
  *act_pairs: tuple[torch.Tensor | None, int],
) -> None:
  for lora_act, _ in act_pairs:
    torch._check((lora_act is None) == (lora_up is None))
  if lora_up is None:
    return
  torch._check(lora_up.device == device and lora_up.dtype == torch.bfloat16
               and lora_up.is_contiguous() and lora_up.dim() == 2)
  rank = lora_up.size(1)
  torch._check(lora_up.size(0) == n_pad and rank in (32, 64, 128))
  for lora_act, rows in act_pairs:
    torch._check(lora_act is not None and lora_act.device == device
                 and lora_act.dtype == torch.bfloat16 and lora_act.is_contiguous()
                 and lora_act.dim() == 2 and lora_act.size(0) == rows and lora_act.size(1) == rank)


@gc_tp_svdq_w8a8_gemm_allreduce.register_fake
def _fake_svdq_w8a8(
  act: torch.Tensor,
  wgt: torch.Tensor,
  ascales: torch.Tensor,
  wscales: torch.Tensor,
  lora_act: torch.Tensor | None,
  lora_up: torch.Tensor | None,
  plan: int,
  logical_m: int,
) -> torch.Tensor:
  _check_matrices(act, wgt, 128)
  torch._check(act.size(0) % 128 == 0 and act.size(1) % 128 == 0)
  torch._check(0 < logical_m <= act.size(0))
  _check_fp8_scales(act.device, ascales, wscales)
  _check_svdq_lora(act.device, wgt.size(0), lora_up, (lora_act, act.size(0)))
  return act.new_empty((act.size(0), wgt.size(0)), dtype=torch.bfloat16)


def _resolve_rs_local_m(total_rows: int, batch_size: int, plan: int, local_m: int) -> int:
  torch._check(batch_size > 0 and total_rows > 0 and total_rows % batch_size == 0)
  m_seq = total_rows // batch_size
  m0 = (m_seq + 1) // 2
  m1 = m_seq - m0
  # dynamic=True turns a free plan id into a non-hashable SymInt; skip lookup when local_m is
  # explicit and specialize the handle only when rank is needed to infer local_m.
  rank = _plan_ranks.get(int(plan)) if (isinstance(plan, int) or local_m < 0) else None
  if rank is not None:
    expected = m0 if rank == 0 else m1
    torch._check(local_m < 0 or local_m == expected)
    return expected
  if local_m < 0:
    raise RuntimeError(
      f"Unknown tp_overlap plan id {plan}; pass local_m explicitly or use an active plan.")
  torch._check(local_m == m0 or local_m == m1)
  return local_m


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_fp8_scaled_gemm_reducescatter",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_fp8_scaled_gemm_reducescatter(
  a: torch.Tensor,
  weight: torch.Tensor,
  a_scale: torch.Tensor,
  w_scale: torch.Tensor,
  plan: int,
  batch_size: int = 1,
  local_m: int = -1,
) -> torch.Tensor:
  """Compute scaled FP8 GEMM + TP2 BF16 ReduceScatter returning ``[batch_size * m_local, Npad]``."""
  plan_obj = _require_plan(plan, "FP8 RS")
  out_m = _resolve_rs_local_m(a.size(0), batch_size, plan, local_m)
  out = a.new_empty((batch_size * out_m, weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_scaled_rs(a, weight, a_scale, w_scale, out, batch_size)
  return out


@gc_tp_fp8_scaled_gemm_reducescatter.register_fake
def _fake_fp8_scaled_rs(
  a: torch.Tensor,
  weight: torch.Tensor,
  a_scale: torch.Tensor,
  w_scale: torch.Tensor,
  plan: int,
  batch_size: int = 1,
  local_m: int = -1,
) -> torch.Tensor:
  _check_matrices(a, weight, 8)
  _check_fp8_scales(a.device, a_scale, w_scale)
  out_m = _resolve_rs_local_m(a.size(0), batch_size, plan, local_m)
  return a.new_empty((batch_size * out_m, weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_bf16_gemm_reducescatter",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_bf16_gemm_reducescatter(
  x: torch.Tensor,
  weight: torch.Tensor,
  plan: int,
  batch_size: int = 1,
  local_m: int = -1,
) -> torch.Tensor:
  """Compute BF16 GEMM + TP2 BF16 ReduceScatter returning ``[batch_size * m_local, N]``."""
  plan_obj = _require_plan(plan, "BF16 RS")
  out_m = _resolve_rs_local_m(x.size(0), batch_size, plan, local_m)
  out = x.new_empty((batch_size * out_m, weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_bf16_rs(x, weight, out, batch_size)
  return out


@gc_tp_bf16_gemm_reducescatter.register_fake
def _fake_bf16_rs(
  x: torch.Tensor,
  weight: torch.Tensor,
  plan: int,
  batch_size: int = 1,
  local_m: int = -1,
) -> torch.Tensor:
  _check_bf16_matrices(x, weight)
  out_m = _resolve_rs_local_m(x.size(0), batch_size, plan, local_m)
  return x.new_empty((batch_size * out_m, weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_fp8_allgather_gemm",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_fp8_allgather_gemm(
  a_local: torch.Tensor,
  weight: torch.Tensor,
  a_scale_local: torch.Tensor,
  w_scale: torch.Tensor,
  plan: int,
  global_m: int,
  batch_size: int = 1,
) -> torch.Tensor:
  """Overlap TP2 0-SM CE-DMA FP8 AllGather with full-width GEMM ``[B * global_m, Npad]``."""
  plan_obj = _require_plan(plan, "FP8 AG")
  out = a_local.new_empty((batch_size * global_m, weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_scaled_ag(a_local, weight, a_scale_local, w_scale, out, global_m, batch_size)
  return out


@gc_tp_fp8_allgather_gemm.register_fake
def _fake_fp8_ag(
  a_local: torch.Tensor,
  weight: torch.Tensor,
  a_scale_local: torch.Tensor,
  w_scale: torch.Tensor,
  plan: int,
  global_m: int,
  batch_size: int = 1,
) -> torch.Tensor:
  _check_matrices(a_local, weight, 8, allow_empty_m=True)
  _check_ag_local_rows(a_local.size(0), global_m, batch_size)
  _check_fp8_scales(a_local.device, a_scale_local, w_scale)
  return a_local.new_empty((batch_size * global_m, weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_bf16_allgather_gemm",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_bf16_allgather_gemm(
  x_local: torch.Tensor,
  weight: torch.Tensor,
  plan: int,
  global_m: int,
  batch_size: int = 1,
) -> torch.Tensor:
  """Overlap TP2 0-SM CE-DMA BF16 AllGather with full-width GEMM ``[batch_size * global_m, N]``."""
  plan_obj = _require_plan(plan, "BF16 AG")
  out = x_local.new_empty((batch_size * global_m, weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_bf16_ag(x_local, weight, out, global_m, batch_size)
  return out


@gc_tp_bf16_allgather_gemm.register_fake
def _fake_bf16_ag(
  x_local: torch.Tensor,
  weight: torch.Tensor,
  plan: int,
  global_m: int,
  batch_size: int = 1,
) -> torch.Tensor:
  _check_bf16_matrices(x_local, weight, k_align=8, allow_empty_m=True)
  _check_ag_local_rows(x_local.size(0), global_m, batch_size)
  return x_local.new_empty((batch_size * global_m, weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_svdq_w8a8_gemm_reducescatter",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_svdq_w8a8_gemm_reducescatter(
  act_local: torch.Tensor,
  ascales_local: torch.Tensor,
  lora_local: torch.Tensor | None,
  act_peer: torch.Tensor,
  ascales_peer: torch.Tensor,
  lora_peer: torch.Tensor | None,
  wgt: torch.Tensor,
  wscales: torch.Tensor,
  lora_up: torch.Tensor | None,
  plan: int,
  global_m: int,
  batch_size: int = 1,
  local_m: int = -1,
) -> torch.Tensor:
  """Compute SVDQ W8A8 GEMM + TP2 BF16 ReduceScatter returning ``[B * m_local, Npad]``."""
  plan_obj = _require_plan(plan, "SVDQ W8A8 RS")
  out_m = _resolve_rs_local_m(batch_size * global_m, batch_size, plan, local_m)
  out_pad = act_local.new_empty((act_local.size(0), wgt.size(0)), dtype=torch.bfloat16)
  plan_obj.run_svdq_w8a8_rs(act_local, ascales_local, lora_local, act_peer, ascales_peer, lora_peer,
                            wgt, wscales, lora_up, out_pad, global_m, batch_size)
  return out_pad[:batch_size * out_m]


@gc_tp_svdq_w8a8_gemm_reducescatter.register_fake
def _fake_svdq_w8a8_rs(
  act_local: torch.Tensor,
  ascales_local: torch.Tensor,
  lora_local: torch.Tensor | None,
  act_peer: torch.Tensor,
  ascales_peer: torch.Tensor,
  lora_peer: torch.Tensor | None,
  wgt: torch.Tensor,
  wscales: torch.Tensor,
  lora_up: torch.Tensor | None,
  plan: int,
  global_m: int,
  batch_size: int = 1,
  local_m: int = -1,
) -> torch.Tensor:
  _check_matrices(act_local, wgt, 128, allow_empty_m=True)
  _check_matrices(act_peer, wgt, 128, allow_empty_m=True)
  torch._check(
    act_local.size(0) % 128 == 0 and act_peer.size(0) % 128 == 0 and act_local.size(1) % 128 == 0)
  _check_fp8_scales(act_local.device, ascales_local, ascales_peer, wscales)
  torch._check(ascales_local.numel() == act_local.size(0)
               and ascales_peer.numel() == act_peer.size(0) and wscales.numel() == wgt.size(0))
  out_m = _resolve_rs_local_m(batch_size * global_m, batch_size, plan, local_m)
  peer_m = global_m - out_m
  torch._check(act_local.size(0) == ((batch_size * out_m + 127) // 128) * 128)
  torch._check(act_peer.size(0) == ((batch_size * peer_m + 127) // 128) * 128)
  _check_svdq_lora(act_local.device, wgt.size(0), lora_up, (lora_local, act_local.size(0)),
                   (lora_peer, act_peer.size(0)))
  return act_local.new_empty((batch_size * out_m, wgt.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_svdq_w8a8_allgather_gemm",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_svdq_w8a8_allgather_gemm(
  x_local: torch.Tensor,
  wgt: torch.Tensor,
  wscales: torch.Tensor,
  smooth: torch.Tensor,
  lora_down: torch.Tensor | None,
  lora_up: torch.Tensor | None,
  bias: torch.Tensor | None,
  plan: int,
  global_m: int,
  batch_size: int = 1,
) -> torch.Tensor:
  """Overlap TP2 0-SM CE-DMA BF16 AllGather with full-width SVDQ W8A8 quantize + GEMM."""
  plan_obj = _require_plan(plan, "SVDQ W8A8 AG")
  rank = _plan_ranks[plan]
  n_pad = wgt.size(0)
  m0 = (global_m + 1) // 2
  m1 = global_m - m0
  m_local, m_peer = (m0, m1) if rank == 0 else (m1, m0)
  if batch_size == 1 and m0 % 128 == 0:
    out_buf = x_local.new_empty((m0 + ((m1 + 127) // 128) * 128, n_pad), dtype=torch.bfloat16)
    plan_obj.run_svdq_w8a8_ag(x_local, wgt, wscales, smooth, lora_down, lora_up, bias, out_buf,
                              out_buf, global_m, batch_size)
    return out_buf[:global_m]
  local_pad = ((batch_size * m_local + 127) // 128) * 128
  peer_pad = ((batch_size * m_peer + 127) // 128) * 128
  out_local = x_local.new_empty((local_pad, n_pad), dtype=torch.bfloat16)
  out_peer = x_local.new_empty((peer_pad, n_pad), dtype=torch.bfloat16)
  plan_obj.run_svdq_w8a8_ag(x_local, wgt, wscales, smooth, lora_down, lora_up, bias, out_local,
                            out_peer, global_m, batch_size)
  out_local_v = out_local[:batch_size * m_local].view(batch_size, m_local, n_pad)
  out_peer_v = out_peer[:batch_size * m_peer].view(batch_size, m_peer, n_pad)
  halves = (out_local_v, out_peer_v) if rank == 0 else (out_peer_v, out_local_v)
  return torch.cat(halves, dim=1).reshape(batch_size * global_m, n_pad)


@gc_tp_svdq_w8a8_allgather_gemm.register_fake
def _fake_svdq_w8a8_ag(
  x_local: torch.Tensor,
  wgt: torch.Tensor,
  wscales: torch.Tensor,
  smooth: torch.Tensor,
  lora_down: torch.Tensor | None,
  lora_up: torch.Tensor | None,
  bias: torch.Tensor | None,
  plan: int,
  global_m: int,
  batch_size: int = 1,
) -> torch.Tensor:
  torch._check(x_local.dim() == 2 and wgt.dim() == 2)
  torch._check(x_local.device == wgt.device and x_local.device.type == "cuda")
  torch._check(x_local.dtype == torch.bfloat16 and wgt.dtype == torch.float8_e4m3fn)
  torch._check(x_local.is_contiguous() and wgt.is_contiguous())
  torch._check(wgt.size(0) > 0 and x_local.size(1) == wgt.size(1))
  torch._check(wgt.size(0) % 128 == 0 and x_local.size(1) % 128 == 0)
  _check_ag_local_rows(x_local.size(0), global_m, batch_size)
  _check_fp8_scales(x_local.device, wscales)
  torch._check(wscales.numel() == wgt.size(0))
  torch._check(smooth.device == x_local.device and smooth.dtype == torch.bfloat16
               and smooth.is_contiguous() and smooth.numel() == x_local.size(1))
  torch._check((lora_down is None) == (lora_up is None))
  if lora_down is not None and lora_up is not None:
    torch._check(lora_down.device == x_local.device and lora_up.device == x_local.device)
    torch._check(lora_down.dtype == torch.bfloat16 and lora_up.dtype == torch.bfloat16)
    torch._check(lora_down.is_contiguous() and lora_up.is_contiguous())
    torch._check(lora_down.dim() == 2 and lora_up.dim() == 2)
    rank = lora_up.size(1)
    torch._check(rank in (32, 64, 128) and lora_down.size(0) == rank
                 and lora_down.size(1) == x_local.size(1) and lora_up.size(0) == wgt.size(0))
  if bias is not None:
    torch._check(bias.device == x_local.device and bias.dtype == torch.bfloat16
                 and bias.is_contiguous() and bias.numel() == wgt.size(0))
  return x_local.new_empty((batch_size * global_m, wgt.size(0)), dtype=torch.bfloat16)


def _check_nvfp4_operands(
  qx: torch.Tensor,
  weight: torch.Tensor,
  sx: torch.Tensor,
  wscales: torch.Tensor,
  gx: torch.Tensor,
  wglobal_scales: torch.Tensor,
) -> None:
  torch._check(qx.dim() == 2 and weight.dim() == 2)
  torch._check(qx.device == weight.device and qx.device.type == "cuda")
  torch._check(qx.dtype == weight.dtype == torch.float4_e2m1fn_x2)
  torch._check(qx.is_contiguous() and weight.is_contiguous())
  rows, packed_k = qx.shape
  n_pad = weight.size(0)
  k_pad = packed_k * 2
  torch._check(rows > 0 and weight.size(1) == packed_k and k_pad % 256 == 0 and n_pad % 128 == 0)
  torch._check(sx.dtype == torch.float8_e4m3fn and wscales.dtype == torch.float8_e4m3fn)
  torch._check(sx.is_contiguous() and wscales.is_contiguous())
  torch._check(gx.dtype == torch.float32 and wglobal_scales.dtype == torch.float32)
  torch._check(gx.dim() == 1 and wglobal_scales.dim() == 1)
  torch._check(gx.is_contiguous() and wglobal_scales.is_contiguous())
  torch._check(gx.device == qx.device and wglobal_scales.device == qx.device
               and sx.device == qx.device and wscales.device == qx.device)
  torch._check(sx.numel() == ((rows + 127) // 128) * (k_pad // 64) * 512)
  torch._check(wscales.numel() == (n_pad // 128) * (k_pad // 64) * 512)
  torch._check(gx.numel() == rows and wglobal_scales.numel() == n_pad)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_nvfp4_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_nvfp4_gemm_allreduce(
  qx: torch.Tensor,
  weight: torch.Tensor,
  sx: torch.Tensor,
  wscales: torch.Tensor,
  gx: torch.Tensor,
  wglobal_scales: torch.Tensor,
  plan: int,
) -> torch.Tensor:
  """Sum rank-local two-level NVFP4 GEMMs into replicated BF16 ``[M, Npad]``.

  :param qx: Packed E2M1 activation ``[M, Kpad / 2]`` on CUDA.
  :param weight: Packed E2M1 weight ``[Npad, Kpad / 2]`` on CUDA.
  :param sx: Canonical UE4M3 activation block scales.
  :param wscales: Canonical UE4M3 weight block scales.
  :param gx: Per-row FP32 activation global scales ``[M]``.
  :param wglobal_scales: Per-channel FP32 weight global scales ``[Npad]``.
  :param plan: Active NVFP4 plan id created by ``open_gc_tp_session`` or ``gc_tp_plans``.
  :returns: Replicated BF16 output ``[M, Npad]``.
  """
  plan_obj = _require_plan(plan, "NVFP4")
  out = qx.new_empty((qx.size(0), weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_nvfp4(qx, weight, sx, wscales, gx, wglobal_scales, out)
  return out


@gc_tp_nvfp4_gemm_allreduce.register_fake
def _fake_nvfp4(
  qx: torch.Tensor,
  weight: torch.Tensor,
  sx: torch.Tensor,
  wscales: torch.Tensor,
  gx: torch.Tensor,
  wglobal_scales: torch.Tensor,
  plan: int,
) -> torch.Tensor:
  _check_nvfp4_operands(qx, weight, sx, wscales, gx, wglobal_scales)
  return qx.new_empty((qx.size(0), weight.size(0)), dtype=torch.bfloat16)


def _check_nvfp4_rs_operands(
  qx_local: torch.Tensor,
  sx_local: torch.Tensor,
  gx_local: torch.Tensor,
  qx_peer: torch.Tensor,
  sx_peer: torch.Tensor,
  gx_peer: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  wglobal_scales: torch.Tensor,
  global_m: int,
  batch_size: int,
  local_m: int,
) -> None:
  torch._check(qx_local.dim() == 2 and qx_peer.dim() == 2 and weight.dim() == 2)
  torch._check(qx_local.device == weight.device and qx_local.device.type == "cuda")
  torch._check(qx_local.dtype == qx_peer.dtype == weight.dtype == torch.float4_e2m1fn_x2)
  torch._check(qx_local.is_contiguous() and qx_peer.is_contiguous() and weight.is_contiguous())
  torch._check(batch_size > 0 and global_m >= 2 and local_m > 0)
  torch._check(local_m == (global_m + 1) // 2 or local_m == global_m - (global_m + 1) // 2)
  peer_m = global_m - local_m
  packed_k = weight.size(1)
  n_pad = weight.size(0)
  k_pad = packed_k * 2
  torch._check(k_pad % 256 == 0 and n_pad % 128 == 0)
  torch._check(qx_local.size(0) == batch_size * local_m)
  torch._check(qx_peer.size(0) == batch_size * peer_m)
  torch._check(qx_local.size(1) == packed_k and qx_peer.size(1) == packed_k)
  for qx, sx, gx, rows in ((qx_local, sx_local, gx_local, batch_size * local_m),
                           (qx_peer, sx_peer, gx_peer, batch_size * peer_m)):
    torch._check(sx.device == qx.device and gx.device == qx.device)
    torch._check(qx.dtype == torch.float4_e2m1fn_x2 and qx.is_contiguous())
    torch._check(sx.dtype == torch.float8_e4m3fn and sx.is_contiguous())
    torch._check(sx.numel() == ((rows + 127) // 128) * (k_pad // 64) * 512)
    torch._check(gx.dtype == torch.float32 and gx.dim() == 1 and gx.is_contiguous())
    torch._check(gx.numel() == rows)
  torch._check(wscales.device == weight.device and wscales.dtype == torch.float8_e4m3fn)
  torch._check(wscales.is_contiguous())
  torch._check(wscales.numel() == (n_pad // 128) * (k_pad // 64) * 512)
  torch._check(wglobal_scales.device == weight.device)
  torch._check(wglobal_scales.dtype == torch.float32 and wglobal_scales.dim() == 1)
  torch._check(wglobal_scales.is_contiguous() and wglobal_scales.numel() == n_pad)


def _check_nvfp4_ag_operands(
  x_local: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  wglobal_scales: torch.Tensor,
  bias: torch.Tensor | None,
  global_m: int,
  batch_size: int,
) -> None:
  torch._check(x_local.dim() == 2 and weight.dim() == 2)
  torch._check(x_local.device == weight.device and x_local.device.type == "cuda")
  torch._check(x_local.dtype == torch.bfloat16 and x_local.is_contiguous())
  torch._check(weight.dtype == torch.float4_e2m1fn_x2 and weight.is_contiguous())
  packed_k = weight.size(1)
  n_pad = weight.size(0)
  k_pad = packed_k * 2
  torch._check(global_m >= 2 and batch_size > 0 and x_local.size(1) == k_pad)
  torch._check(k_pad % 256 == 0 and n_pad % 128 == 0)
  _check_ag_local_rows(x_local.size(0), global_m, batch_size)
  torch._check(wscales.device == weight.device and wscales.dtype == torch.float8_e4m3fn)
  torch._check(wscales.is_contiguous())
  torch._check(wscales.numel() == (n_pad // 128) * (k_pad // 64) * 512)
  torch._check(wglobal_scales.device == weight.device)
  torch._check(wglobal_scales.dtype == torch.float32 and wglobal_scales.dim() == 1)
  torch._check(wglobal_scales.is_contiguous() and wglobal_scales.numel() == n_pad)
  if bias is not None:
    torch._check(bias.device == weight.device and bias.dtype == torch.bfloat16)
    torch._check(bias.dim() == 1 and bias.is_contiguous() and bias.numel() == n_pad)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_nvfp4_gemm_reducescatter",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_nvfp4_gemm_reducescatter(
  qx_local: torch.Tensor,
  sx_local: torch.Tensor,
  gx_local: torch.Tensor,
  qx_peer: torch.Tensor,
  sx_peer: torch.Tensor,
  gx_peer: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  wglobal_scales: torch.Tensor,
  plan: int,
  global_m: int,
  batch_size: int = 1,
  local_m: int = -1,
) -> torch.Tensor:
  """Compute TP2 two-level NVFP4 GEMM + BF16 ReduceScatter for this rank's sequence shard.

  :param qx_local: Packed E2M1 activation for this rank's shard ``[B * m_local, Kpad / 2]``.
  :param sx_local: Canonical UE4M3 block scales for ``qx_local``.
  :param gx_local: Per-row FP32 global scales for ``qx_local`` ``[B * m_local]``.
  :param qx_peer: Packed E2M1 activation for the peer shard ``[B * m_peer, Kpad / 2]``.
  :param sx_peer: Canonical UE4M3 block scales for ``qx_peer``.
  :param gx_peer: Per-row FP32 global scales for ``qx_peer`` ``[B * m_peer]``.
  :param weight: Packed E2M1 weight ``[Npad, Kpad / 2]`` on CUDA.
  :param wscales: Canonical UE4M3 weight block scales.
  :param wglobal_scales: Per-output-channel FP32 weight global scales ``[Npad]``.
  :param plan: Active NVFP4 ReduceScatter plan id.
  :param global_m: Global sequence length per batch.
  :param batch_size: Batch size.
  :param local_m: Local sequence shard length (negative infers from the plan rank).
  :returns: Local shard BF16 output ``[B * m_local, Npad]``.
  """
  plan_obj = _require_plan(plan, "NVFP4 RS")
  out_m = _resolve_rs_local_m(batch_size * global_m, batch_size, plan, local_m)
  out = qx_local.new_empty((batch_size * out_m, weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_nvfp4_rs(qx_local, sx_local, gx_local, qx_peer, sx_peer, gx_peer, weight, wscales,
                        wglobal_scales, out, global_m, batch_size)
  return out


@gc_tp_nvfp4_gemm_reducescatter.register_fake
def _fake_nvfp4_rs(
  qx_local: torch.Tensor,
  sx_local: torch.Tensor,
  gx_local: torch.Tensor,
  qx_peer: torch.Tensor,
  sx_peer: torch.Tensor,
  gx_peer: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  wglobal_scales: torch.Tensor,
  plan: int,
  global_m: int,
  batch_size: int = 1,
  local_m: int = -1,
) -> torch.Tensor:
  out_m = _resolve_rs_local_m(batch_size * global_m, batch_size, plan, local_m)
  _check_nvfp4_rs_operands(qx_local, sx_local, gx_local, qx_peer, sx_peer, gx_peer, weight, wscales,
                           wglobal_scales, global_m, batch_size, out_m)
  return qx_local.new_empty((batch_size * out_m, weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_nvfp4_allgather_gemm",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_nvfp4_allgather_gemm(
  x_local: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  wglobal_scales: torch.Tensor,
  bias: torch.Tensor | None,
  plan: int,
  global_m: int,
  batch_size: int = 1,
) -> torch.Tensor:
  """Overlap TP2 CE-DMA BF16 AllGather with full-width NVFP4 quantize + GEMM.

  :param x_local: Local BF16 sequence-shard activation ``[B * m_local, Kpad]`` on CUDA.
  :param weight: Packed E2M1 weight ``[Npad, Kpad / 2]`` on CUDA.
  :param wscales: Canonical UE4M3 weight block scales.
  :param wglobal_scales: Per-output-channel FP32 weight global scales ``[Npad]``.
  :param bias: Optional BF16 output bias ``[Npad]`` applied in the FP32 GEMM epilogue.
  :param plan: Active NVFP4 AllGather plan id.
  :param global_m: Global sequence length per batch.
  :param batch_size: Batch size.
  :returns: Gathered-sequence BF16 output ``[B * global_m, Npad]``.
  """
  plan_obj = _require_plan(plan, "NVFP4 AG")
  out = x_local.new_empty((batch_size * global_m, weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_nvfp4_ag(x_local, weight, wscales, wglobal_scales, bias, out, global_m, batch_size)
  return out


@gc_tp_nvfp4_allgather_gemm.register_fake
def _fake_nvfp4_ag(
  x_local: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  wglobal_scales: torch.Tensor,
  bias: torch.Tensor | None,
  plan: int,
  global_m: int,
  batch_size: int = 1,
) -> torch.Tensor:
  _check_nvfp4_ag_operands(x_local, weight, wscales, wglobal_scales, bias, global_m, batch_size)
  return x_local.new_empty((batch_size * global_m, weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_fp8_weight_only_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_fp8_weight_only_gemm_allreduce(
  x: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  plan: int,
) -> torch.Tensor:
  """Sum rank-local BF16 x FP8 weight-only GEMMs into replicated BF16 ``[M, Npad]``.

  :param x: Contiguous BF16 activation ``[M, Kpad]`` on CUDA.
  :param weight: Packed E4M3 weight ``[Npad, Kpad]`` on CUDA.
  :param wscales: Per-output-channel FP32 weight scales ``[Npad]``.
  :param plan: Active fp8_weight_only plan id.
  :returns: Replicated BF16 output ``[M, Npad]``.
  """
  plan_obj = _require_plan(plan, "FP8 weight-only")
  out = x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_fp8_weight_only(x, weight, wscales, out)
  return out


@gc_tp_fp8_weight_only_gemm_allreduce.register_fake
def _fake_fp8_weight_only(
  x: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  plan: int,
) -> torch.Tensor:
  torch._check(x.dim() == 2 and weight.dim() == 2 and wscales.dim() == 1)
  torch._check(x.device == weight.device and x.device.type == "cuda")
  torch._check(x.dtype == torch.bfloat16 and weight.dtype == torch.float8_e4m3fn)
  torch._check(wscales.dtype == torch.float32 and wscales.device == x.device)
  torch._check(x.is_contiguous() and weight.is_contiguous() and wscales.is_contiguous())
  torch._check(x.size(0) > 0 and x.size(1) == weight.size(1))
  torch._check(x.size(1) % 64 == 0 and weight.size(0) % 128 == 0)
  torch._check(wscales.numel() == weight.size(0))
  return x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::gc_tp_nvfp4_weight_only_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def gc_tp_nvfp4_weight_only_gemm_allreduce(
  x: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  wglobal_scales: torch.Tensor,
  plan: int,
) -> torch.Tensor:
  """Sum rank-local BF16 x NVFP4 weight-only GEMMs into replicated BF16 ``[M, Npad]``.

  :param x: Contiguous BF16 activation ``[M, Kpad]`` on CUDA.
  :param weight: Packed E2M1 weight ``[Npad, Kpad / 2]`` on CUDA.
  :param wscales: Canonical UE4M3 weight block scales.
  :param wglobal_scales: Per-channel FP32 weight global scales ``[Npad]``.
  :param plan: Active nvfp4_weight_only plan id.
  :returns: Replicated BF16 output ``[M, Npad]``.
  """
  plan_obj = _require_plan(plan, "NVFP4 weight-only")
  out = x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_nvfp4_weight_only(x, weight, wscales, wglobal_scales, out)
  return out


@gc_tp_nvfp4_weight_only_gemm_allreduce.register_fake
def _fake_nvfp4_weight_only(
  x: torch.Tensor,
  weight: torch.Tensor,
  wscales: torch.Tensor,
  wglobal_scales: torch.Tensor,
  plan: int,
) -> torch.Tensor:
  torch._check(x.dim() == 2 and weight.dim() == 2)
  torch._check(x.device == weight.device and x.device.type == "cuda")
  torch._check(x.dtype == torch.bfloat16 and weight.dtype == torch.float4_e2m1fn_x2)
  torch._check(x.is_contiguous() and weight.is_contiguous())
  k_pad = weight.size(1) * 2
  n_pad = weight.size(0)
  torch._check(x.size(0) > 0 and x.size(1) == k_pad and k_pad % 64 == 0 and n_pad % 128 == 0)
  torch._check(wscales.dtype == torch.float8_e4m3fn and wscales.is_contiguous())
  torch._check(wscales.device == x.device)
  torch._check(wscales.numel() == (n_pad // 128) * (k_pad // 64) * 512)
  torch._check(wglobal_scales.dtype == torch.float32 and wglobal_scales.dim() == 1)
  torch._check(wglobal_scales.device == x.device and wglobal_scales.is_contiguous())
  torch._check(wglobal_scales.numel() == n_pad)
  return x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)


# Guard import on torch>=2.7.1: CustomOpDef.register_effect requires newer PyTorch,
# and without EffectType.ORDERED torch.compile may reorder or eliminate these collectives.
_HAS_ORDERED_EFFECTS = hasattr(gc_tp_fp8_gemm_allreduce, "register_effect")
if _HAS_ORDERED_EFFECTS:
  for op in (
      gc_tp_fp8_gemm_allreduce,
      gc_tp_fp8_scaled_gemm_allreduce,
      gc_tp_bf16_gemm_allreduce,
      gc_tp_fp8_weight_only_gemm_allreduce,
      gc_tp_nvfp4_gemm_allreduce,
      gc_tp_nvfp4_gemm_reducescatter,
      gc_tp_nvfp4_allgather_gemm,
      gc_tp_nvfp4_weight_only_gemm_allreduce,
      gc_tp_svdq_w8a8_gemm_allreduce,
      gc_tp_fp8_scaled_gemm_reducescatter,
      gc_tp_bf16_gemm_reducescatter,
      gc_tp_svdq_w8a8_gemm_reducescatter,
      gc_tp_fp8_allgather_gemm,
      gc_tp_bf16_allgather_gemm,
      gc_tp_svdq_w8a8_allgather_gemm,
  ):
    op.register_effect(torch.library.EffectType.ORDERED)
