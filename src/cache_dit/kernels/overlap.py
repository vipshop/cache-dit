"""SM120 row-segmented FP8, SVDQ W8A8, and BF16 GEMM + PCIe AllReduce on a single-node TP group."""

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
  "fp8_overlap_plans",
  "overlap_bf16_gemm_allreduce",
  "overlap_fp8_gemm_allreduce",
  "overlap_fp8_scaled_gemm_allreduce",
  "overlap_svdq_w8a8_gemm_allreduce",
]

Shape = tuple[int, int, int]
PlanRequest = tuple[Shape, str | None, Sequence[int] | None]

_DEFAULT_FIRST_CHUNK_ROWS = 32
_BF16_ELEMENT_BYTES = 2
_MAX_WORKSPACE_CAPACITY_BYTES = 4 << 20
_TP2_CE_SLOTS = 3
# SM120 dense Tensor Core throughput (FLOP/cycle/SM) and PCIe 5.0 x16 sustained P2P payload ceiling.
_SM120_FLOPS_PER_SM_CYCLE_BF16 = 1024.0
_SM120_FLOPS_PER_SM_CYCLE_FP8 = 2048.0
_SM120_GEMM_EFFICIENCY = 0.90
_PCIE5_X16_PAYLOAD_GB_S = 53.0
_DYNAMIC_PLAN_CACHE_SIZE = 64
_SUPPORTED_TP_SIZES = (2, 4, 8)
_DYNAMIC_TP_SIZES = (2, 4)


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
}


@dataclass(frozen=True)
class _PeerState:
  request_error: str | None
  signature: list[tuple[tuple[int, ...], str | None, tuple[int, ...] | None]]
  device_uuid: str | None
  accessible_uuids: frozenset[str]
  env_error: str | None = None


def _chunked_row_counts(m: int, n_pad: int, align: int, target_segs: int) -> tuple[int, ...]:
  max_rows = max(
    align,
    (_MAX_WORKSPACE_CAPACITY_BYTES // (n_pad * _BF16_ELEMENT_BYTES)) // align * align,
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


def _append_steps(counts: list[int], rem: int, step: int, m: int, align: int) -> None:
  while rem > step:
    counts.append(step)
    rem -= step
  if rem > 0:
    # Merge a sub-alignment sliver into the prior chunk when m is not divisible by align.
    if counts and rem < align and (m % align) != 0:
      counts[-1] += rem
    else:
      counts.append(rem)


def _progressive_row_counts(
  m: int,
  prefix: tuple[int, ...],
  step: int,
  align: int,
) -> tuple[int, ...]:
  counts: list[int] = []
  rem = m
  for chunk in prefix:
    if rem <= chunk:
      break
    counts.append(chunk)
    rem -= chunk
  _append_steps(counts, rem, step, m, align)
  return tuple(counts)


def _compute_to_comm_ratio(
  mode: str,
  k_pad: int | None,
  tp_size: int,
  device: torch.device | None,
) -> float | None:
  """Estimate T_gemm / T_comm per row segment from device SM/clock throughput vs PCIe 5.0 x16."""
  if k_pad is None or device is None or not torch.cuda.is_available():
    return None
  props = torch.cuda.get_device_properties(device)
  flops_per_cycle = (_SM120_FLOPS_PER_SM_CYCLE_BF16
                     if mode == "bf16" else _SM120_FLOPS_PER_SM_CYCLE_FP8)
  # props.clock_rate is in kHz; multi_processor_count * (clock_khz * 1e-9) * flops_per_cycle = TFLOPS.
  eff_tflops = (props.multi_processor_count * (props.clock_rate * 1e-9) * flops_per_cycle *
                _SM120_GEMM_EFFICIENCY)
  # Ring/bijection AllReduce transfers 2*(tp-1)/tp copies per rank over the same PCIe link.
  eff_bw_gb_s = _PCIE5_X16_PAYLOAD_GB_S * tp_size / (2.0 * max(1, tp_size - 1))
  return (2.0 * k_pad * eff_bw_gb_s) / (_BF16_ELEMENT_BYTES * eff_tflops * 1000.0)


def _ratio_row_counts(
  m: int,
  n_pad: int,
  align: int,
  ratio: float,
) -> tuple[int, ...] | None:
  """Map compute/comm ratio R = T_gemm / T_comm to a ramp, balanced, or reverse-taper schedule."""
  slot_cap = (4 * _MAX_WORKSPACE_CAPACITY_BYTES) // _TP2_CE_SLOTS
  tile_align = max(align, 128)
  slot_rows = max(
    tile_align,
    min(512, (slot_cap // (n_pad * _BF16_ELEMENT_BYTES)) // tile_align * tile_align),
  )
  wide_step = min(1024, slot_rows * 2)

  # Comm-bound (T_gemm << T_comm): small first chunk fires DMA immediately, then ramp to SOL.
  if ratio < 0.55:
    prefix = (256, 512) if align >= 128 else ((64, 256, 512) if ratio < 0.25 else (128, 256, 512))
    return None if m < sum(prefix) + align else _progressive_row_counts(m, prefix, wide_step, align)

  # Balanced (T_gemm ~= T_comm): steady single-slot chunks align GEMM and DMA 1:1.
  if ratio <= 1.15:
    first = max(tile_align, ((slot_rows * 3) // 4) // tile_align * tile_align)
    return None if m < first + slot_rows + align else _progressive_row_counts(
      m, (first, ), slot_rows, align)

  # Compute-bound (T_gemm > T_comm): large early chunks keep GEMM SOL; small tail hides AllReduce.
  suffix = (384, 256, 128)
  if m < sum(suffix) + tile_align:
    return None
  head: list[int] = []
  _append_steps(head, m - sum(suffix), min(768, max(slot_rows, 512)), m, align)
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
) -> tuple[int, ...]:
  if explicit_counts is not None:
    return explicit_counts
  spec = _MODE_SPECS[mode]
  # Unit-scale E4M3 (row_align == 0) uses a fixed 32-row warmup prefix.
  if spec.row_align == 0:
    return ((_DEFAULT_FIRST_CHUNK_ROWS,
             m - _DEFAULT_FIRST_CHUNK_ROWS) if m > _DEFAULT_FIRST_CHUNK_ROWS else (m, ))

  if (m * n_pad * _BF16_ELEMENT_BYTES > _MAX_WORKSPACE_CAPACITY_BYTES
      and mode in ("per_row", "per_tensor", "per_block", "bf16", "svdq_w8a8")):
    ratio = _compute_to_comm_ratio(mode, k_pad, tp_size, device)
    counts = None if ratio is None else _ratio_row_counts(m, n_pad, spec.row_align, ratio)
    if counts is not None:
      return counts
  return _chunked_row_counts(m, n_pad, align=spec.row_align, target_segs=spec.target_segs)


def _first_group_error(group: dist.ProcessGroup, size: int, exc: RuntimeError | None) -> str | None:
  errors: list[str | None] = [None] * size
  dist.all_gather_object(errors, None if exc is None else str(exc), group=group)
  if exc is not None:
    traceback.clear_frames(exc.__traceback__)
  return next((err for err in errors if err is not None), None)


class _DynamicScaledPlan:
  """Lazy per-M C++ Plan cache bound to one group-shared PcieWorkspace for FP8, BF16, and SVDQ."""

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
  ) -> None:
    self._native_plan = native_plan
    self._workspace: object | None = workspace
    self._n_pad = n_pad
    self._k_pad = k_pad
    self._mode = mode
    self._mode_id = _MODE_SPECS[mode].mode_id
    self._max_entries = max_entries
    self._tp_size = tp_size
    self._device = device
    self._cache: OrderedDict[int, object] = OrderedDict()

  def _plan_for(self, m: int) -> object:
    plan = self._cache.get(m)
    if plan is not None:
      self._cache.move_to_end(m)
      return plan
    workspace = self._workspace
    if workspace is None:
      raise RuntimeError("Dynamic overlap plan was called after session teardown")
    rows = _select_row_counts(
      self._mode,
      m,
      self._n_pad,
      None,
      k_pad=self._k_pad,
      tp_size=self._tp_size,
      device=self._device,
    )
    plan = self._native_plan(workspace, m, self._n_pad, self._k_pad, rows, self._mode_id)
    self._cache[m] = plan
    if len(self._cache) > self._max_entries:
      self._cache.popitem(last=False)
    return plan

  def run_scaled(self, a: torch.Tensor, weight: torch.Tensor, a_scale: torch.Tensor,
                 w_scale: torch.Tensor, out: torch.Tensor) -> None:
    self._plan_for(a.size(0)).run_scaled(a, weight, a_scale, w_scale, out)

  def run_bf16(self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    self._plan_for(x.size(0)).run_bf16(x, weight, out)

  def run_svdq_w8a8(self, act: torch.Tensor, wgt: torch.Tensor, ascales: torch.Tensor,
                    wscales: torch.Tensor, lora_act: torch.Tensor | None,
                    lora_up: torch.Tensor | None, out: torch.Tensor, logical_m: int) -> None:
    self._plan_for(act.size(0)).run_svdq_w8a8(act, wgt, ascales, wscales, lora_act, lora_up, out,
                                              logical_m)

  def clear(self) -> None:
    self._cache.clear()
    self._workspace = None


_plans: dict[int, object] = {}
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
      plan = _plans.pop(plan_id, None)
      if isinstance(plan, _DynamicScaledPlan):
        plan.clear()
    self.workspace = self.slabs = self.handle = None

  def close(self, plan_ids: Sequence[int] = (), *, sync: bool = True) -> None:
    """Stop active GPU users, unmap peer slabs, and synchronize before releasing local memory."""
    if self.local is None:
      return
    device = self.local.device
    if not dist.is_initialized():
      self._release(plan_ids)
      self.local = None
      return
    try:
      if sync:
        torch.cuda.synchronize(device)
        dist.barrier(group=self.group)
    finally:
      self._release(plan_ids)
    dist.barrier(group=self.group)
    self.local = None


class Fp8OverlapSession:
  """Persistent group-scoped dynamic overlap session with idempotent ordered teardown."""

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
    """Detach bound layers and release group IPC mappings idempotently."""
    if self._closed:
      return
    self._closed = True
    for callback in self._detach_callbacks:
      callback()
    self._detach_callbacks.clear()
    self._ipc.close(self._plan_ids)


def _open_ipc_workspace(
  group: dist.ProcessGroup,
  size: int,
  capacity: int,
  device: torch.device,
  ops: object,
) -> _IpcWorkspace:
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
    workspace = ops.overlap_pcie_workspace(slabs, group.rank())
  except RuntimeError as exc:
    init_exc = exc
  first_error = _first_group_error(group, size, init_exc)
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
  signature: list[tuple[tuple[int, ...], str | None, tuple[int, ...] | None]],
) -> tuple[object, torch.device] | None:
  ops = _get_required_ops_module() if cuda_ext_is_available() else None
  device = (torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else None)
  p2p_level = (os.getenv("NCCL_P2P_LEVEL") or "").strip().upper()

  env_error: str | None = None
  if device is None or torch.cuda.get_device_capability(device) != (12, 0):
    env_error = "SM120 required"
  elif not _HAS_ORDERED_EFFECTS:
    env_error = "PyTorch ordered custom-op effects required"
  elif ops is None or not hasattr(ops, "overlap_fp8_plan"):
    env_error = "install a Cache-DiT CUDA wheel built with SM120a"
  elif os.getenv("NCCL_P2P_DISABLE") == "1" or p2p_level == "LOC":
    env_error = "NCCL_P2P_DISABLE=1 and NCCL_P2P_LEVEL=LOC are incompatible with tp_overlap"

  if env_error is not None:
    device_uuid: str | None = None
    accessible_uuids: frozenset[str] = frozenset()
  else:
    # Check distinct local peer-accessible GPUs before symm.rendezvous (UNIX-socket IPC).
    device_uuid = str(torch.cuda.get_device_properties(device).uuid)
    accessible_uuids = frozenset(
      str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())
      if i == device.index or torch.cuda.can_device_access_peer(device, i))

  local_state = _PeerState(request_error, signature, device_uuid, accessible_uuids, env_error)
  peers: list[_PeerState] = [local_state] * size
  dist.all_gather_object(peers, local_state, group=group)
  for peer in peers:
    if peer.request_error is not None:
      raise ValueError(f"Invalid overlap plan on a TP rank: {peer.request_error}")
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
  return ops, device


def open_fp8_overlap_session(
  group: dist.ProcessGroup,
  layer_specs: Sequence[tuple[int, int, str]],
) -> Fp8OverlapSession:
  """Open a group-scoped dynamic overlap session for TP rowwise FP8, SVDQ W8A8, and BF16 layers.

  :param group: TP2 or TP4 process group.
  :param layer_specs: Per-layer ``(Npad, Kpad, mode)`` tuples in deterministic module order.
  :returns: Active :class:`Fp8OverlapSession`.
  """
  size = group.size()
  if size not in _DYNAMIC_TP_SIZES:
    raise ValueError(f"tp_overlap requires a TP2 or TP4 process group, got TP{size}.")
  if not layer_specs:
    raise ValueError("layer_specs must be non-empty for tp_overlap.")

  # Defer local validation errors into the group all_gather so mismatched ranks fail together
  # without deadlocking healthy peers waiting on the collective.
  request_error: str | None = None
  for n_pad, k_pad, mode in layer_specs:
    spec = _MODE_SPECS.get(mode)
    if spec is None or mode is None:
      request_error = f"Unsupported overlap mode {mode!r}"
      break
    if n_pad <= 0 or k_pad <= 0 or n_pad % spec.n_align or k_pad % spec.k_align:
      request_error = f"Invalid physical (Npad={n_pad}, Kpad={k_pad}) for mode {mode!r}"
      break

  ops, device = _negotiate_group(
    group,
    size,
    request_error,
    [((n_pad, ), mode, None) for n_pad, _, mode in layer_specs],
  )
  native_plan = ops.overlap_fp8_plan
  capacity = native_plan.workspace_bytes(_MAX_WORKSPACE_CAPACITY_BYTES, size)
  ipc = _open_ipc_workspace(group, size, capacity, device, ops)

  key_to_id: dict[tuple[int, int, str], int] = {}
  dynamic_plans: dict[int, _DynamicScaledPlan] = {}
  bindings: list[int] = []
  for n_pad, k_pad, mode in layer_specs:
    key = (n_pad, k_pad, mode)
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
      )
    bindings.append(plan_id)
  _plans.update(dynamic_plans)
  if group.rank() == 0:
    logger.info(
      "Enabled tp_overlap on TP%d group (%d rowwise layers, %d dynamic plan(s)).",
      size,
      len(bindings),
      len(dynamic_plans),
    )
  return Fp8OverlapSession(ipc, list(dynamic_plans), bindings)


@contextmanager
def fp8_overlap_plans(
  group: dist.ProcessGroup,
  requests: Sequence[PlanRequest],
) -> Iterator[list[int]]:
  """Share GEMM + PCIe AllReduce overlap plans and one IPC mapping across a TP group.

  Each request is ``((M, Npad, Kpad), mode, row_counts)``. Native FP8 scale modes (``per_row``,
  ``per_tensor``, ``per_block``), ``bf16``, and ``svdq_w8a8`` produce BF16; ``mode=None`` selects
  unit-scale E4M3.

  :param group: Tensor-parallel process group (TP2, TP4, or TP8).
  :param requests: Sequence of ``((M, Npad, Kpad), mode, row_counts)`` requests per rank.
  :returns: List of active plan ids aligned with ``requests``.
  """
  size = group.size()
  if size not in _SUPPORTED_TP_SIZES:
    raise RuntimeError(f"tp_overlap requires a TP2, TP4, or TP8 process group, got TP{size}.")

  parsed: list[tuple[Shape, str | None, tuple[int, ...] | None]] = []
  request_error: str | None = None
  for shape, mode, counts in requests:
    if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
      request_error = "Expected positive (M, N, K) per rank"
      break
    spec = _MODE_SPECS.get(mode)
    if spec is None:
      request_error = f"Unsupported FP8 scale mode {mode!r}"
      break
    m, n, k = shape
    if n % spec.n_align or k % spec.k_align:
      request_error = f"Invalid physical N or K for mode {mode!r}"
      break
    if mode == "svdq_w8a8" and m % 128:
      request_error = "SVDQ W8A8 overlap requires M multiple of 128"
      break
    if counts is not None and (any(type(r) is not int or r <= 0
                                   for r in counts) or sum(counts) != m):
      request_error = "Positive row counts must cover M"
      break
    if mode == "svdq_w8a8" and counts is not None and any(r % 128 for r in counts):
      request_error = "SVDQ W8A8 row segments must be multiples of 128"
      break
    parsed.append(((m, n, k), mode, None if counts is None else tuple(counts)))

  # Unit-scale E4M3 requires equal local Kpad; BF16-output modes allow unequal local Kpad.
  negotiated = _negotiate_group(
    group,
    size,
    request_error,
    [(shape if mode is None else shape[:2], mode, counts) for shape, mode, counts in parsed],
  )
  if negotiated is None:
    yield []
    return

  ops, device = negotiated
  specs = [(shape, mode,
            _select_row_counts(mode,
                               shape[0],
                               shape[1],
                               counts,
                               k_pad=shape[2],
                               tp_size=size,
                               device=device)) for shape, mode, counts in parsed]
  unique_specs = list(dict.fromkeys(specs))
  native_plan = ops.overlap_fp8_plan
  capacity = max(
    native_plan.workspace_bytes(shape[0] * shape[1] * _MODE_SPECS[mode].elem_bytes, size)
    for shape, mode, _ in unique_specs)

  ipc = _open_ipc_workspace(group, size, capacity, device, ops)

  # Aggregate C++ plan construction errors before publishing any plan IDs.
  created: dict[tuple[Shape, str | None, tuple[int, ...]], tuple[int, object]] = {}
  build_exc: RuntimeError | None = None
  try:
    for spec in unique_specs:
      shape, mode, rows = spec
      created[spec] = (
        next(_plan_ids),
        native_plan(ipc.workspace, *shape, rows, _MODE_SPECS[mode].mode_id),
      )
  except RuntimeError as exc:
    build_exc = exc
  first_error = _first_group_error(group, size, build_exc)
  if first_error is not None:
    created.clear()
    ipc.close(sync=False)
    raise RuntimeError(f"Cannot initialize tp_overlap plan: {first_error}") from build_exc

  spec_to_id = {spec: plan_id for spec, (plan_id, _) in created.items()}
  _plans.update(created.values())
  # Drop local C++ Plan refs before yield so ipc.close() destroys PcieWorkspace before barrier.
  created.clear()
  try:
    yield [spec_to_id[spec] for spec in specs]
  finally:
    ipc.close(list(spec_to_id.values()))


def _check_matrices(a: torch.Tensor, weight: torch.Tensor, n_align: int) -> None:
  torch._check(a.dim() == 2 and weight.dim() == 2)
  torch._check(a.device == weight.device and a.device.type == "cuda")
  torch._check(a.dtype == weight.dtype == torch.float8_e4m3fn)
  torch._check(a.is_contiguous() and weight.is_contiguous())
  torch._check(a.size(1) == weight.size(1))
  torch._check(a.size(0) > 0 and weight.size(0) > 0 and a.size(1) > 0)
  torch._check(weight.size(0) % n_align == 0 and a.size(1) % 16 == 0)


def _require_plan(plan: int, label: str = "FP8") -> object:
  plan_obj = _plans.get(plan)
  if plan_obj is None:
    raise ValueError(f"Unknown or expired {label} overlap plan id: {plan}")
  return plan_obj


@torch.library.custom_op("cache_dit_cuda_ops::overlap_fp8_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def overlap_fp8_gemm_allreduce(a: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  """Compute the replicated unit-scale E4M3 GEMM + AllReduce result ``[M, Npad]``.

  :param a: Quantized E4M3 activation ``[M, Kpad]`` on CUDA.
  :param weight: Quantized E4M3 weight ``[Npad, Kpad]`` on CUDA.
  :param plan: Active unit-scale plan id created by ``fp8_overlap_plans``.
  :returns: Replicated E4M3 output ``[M, Npad]``.
  """
  plan_obj = _require_plan(plan)
  out = a.new_empty((a.size(0), weight.size(0)))
  plan_obj.run(a, weight, out)
  return out


@overlap_fp8_gemm_allreduce.register_fake
def _fake_e4m3(a: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  _check_matrices(a, weight, 16)
  return a.new_empty((a.size(0), weight.size(0)))


@torch.library.custom_op("cache_dit_cuda_ops::overlap_fp8_scaled_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def overlap_fp8_scaled_gemm_allreduce(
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
  :param plan: Active scaled plan id created by ``fp8_overlap_plans``.
  :returns: Replicated BF16 output ``[M, Npad]``.
  """
  plan_obj = _require_plan(plan)
  out = a.new_empty((a.size(0), weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_scaled(a, weight, a_scale, w_scale, out)
  return out


@overlap_fp8_scaled_gemm_allreduce.register_fake
def _fake_bf16(a: torch.Tensor, weight: torch.Tensor, a_scale: torch.Tensor, w_scale: torch.Tensor,
               plan: int) -> torch.Tensor:
  _check_matrices(a, weight, 8)
  for scale in (a_scale, w_scale):
    torch._check(scale.device == a.device and scale.dtype == torch.float32
                 and scale.is_contiguous())
  return a.new_empty((a.size(0), weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::overlap_bf16_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def overlap_bf16_gemm_allreduce(x: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  """Sum rank-local bias-free BF16 GEMMs into replicated BF16 ``[M, N]``.

  Callers with ``bias=True`` add bias once after the reduction (unlike DTensor's rank-0 ``addmm``
  pre-reduce bias, matching post-reduce reference bit-for-bit).

  :param x: Contiguous BF16 activation ``[M, K]`` on CUDA.
  :param weight: Contiguous BF16 weight ``[N, K]`` on CUDA (``N % 8 == 0``).
  :param plan: Active BF16 overlap plan id created by ``open_fp8_overlap_session`` or
    ``fp8_overlap_plans``.
  :returns: Replicated BF16 output ``[M, N]``.
  """
  plan_obj = _require_plan(plan, "BF16")
  out = x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)
  plan_obj.run_bf16(x, weight, out)
  return out


@overlap_bf16_gemm_allreduce.register_fake
def _fake_bf16_dense(x: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  torch._check(x.dim() == 2 and weight.dim() == 2)
  torch._check(x.device == weight.device and x.device.type == "cuda")
  torch._check(x.dtype == weight.dtype == torch.bfloat16)
  torch._check(x.is_contiguous() and weight.is_contiguous())
  torch._check(x.size(0) > 0 and weight.size(0) > 0 and x.size(1) > 0)
  torch._check(x.size(1) == weight.size(1) and weight.size(0) % 8 == 0)
  return x.new_empty((x.size(0), weight.size(0)), dtype=torch.bfloat16)


@torch.library.custom_op("cache_dit_cuda_ops::overlap_svdq_w8a8_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def overlap_svdq_w8a8_gemm_allreduce(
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
  :param plan: Active SVDQ W8A8 overlap plan id created by ``open_fp8_overlap_session`` or
    ``fp8_overlap_plans``.
  :param logical_m: Unpadded valid row count ``0 < logical_m <= Mpad`` to reduce across ranks.
  :returns: Replicated BF16 output ``[Mpad, Npad]`` (rows ``< logical_m`` reduced).
  """
  plan_obj = _require_plan(plan, "SVDQ W8A8")
  out = act.new_empty((act.size(0), wgt.size(0)), dtype=torch.bfloat16)
  plan_obj.run_svdq_w8a8(act, wgt, ascales, wscales, lora_act, lora_up, out, logical_m)
  return out


@overlap_svdq_w8a8_gemm_allreduce.register_fake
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
  for scale in (ascales, wscales):
    torch._check(scale.device == act.device and scale.dtype == torch.float32
                 and scale.is_contiguous())
  torch._check((lora_act is None) == (lora_up is None))
  if lora_act is not None and lora_up is not None:
    torch._check(lora_act.device == act.device and lora_up.device == act.device)
    torch._check(lora_act.dtype == torch.bfloat16 and lora_up.dtype == torch.bfloat16)
    torch._check(lora_act.is_contiguous() and lora_up.is_contiguous())
    torch._check(lora_act.dim() == 2 and lora_up.dim() == 2)
    torch._check(lora_act.size(0) == act.size(0) and lora_up.size(0) == wgt.size(0))
    torch._check(lora_act.size(1) == lora_up.size(1) and lora_up.size(1) in (32, 64, 128))
  return act.new_empty((act.size(0), wgt.size(0)), dtype=torch.bfloat16)


# Guard import on torch>=2.7.1: CustomOpDef.register_effect requires newer PyTorch,
# and without EffectType.ORDERED torch.compile may reorder or eliminate these collectives.
_HAS_ORDERED_EFFECTS = hasattr(overlap_fp8_gemm_allreduce, "register_effect")
if _HAS_ORDERED_EFFECTS:
  for op in (
      overlap_fp8_gemm_allreduce,
      overlap_fp8_scaled_gemm_allreduce,
      overlap_bf16_gemm_allreduce,
      overlap_svdq_w8a8_gemm_allreduce,
  ):
    op.register_effect(torch.library.EffectType.ORDERED)
