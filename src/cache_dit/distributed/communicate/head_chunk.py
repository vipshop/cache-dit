"""QKVO all-to-all communication for Generalize Async Ulysses with Head Chunk.

Head assignment uses contiguous global blocks. With Ulysses degree ``W``, batch-agnostic
``G`` head groups and ``HC = H_GLOBAL / (W * G)`` heads per rank per group:

* chunk ``g`` covers the global heads ``[g * W * HC, (g + 1) * W * HC)``;
* rank ``r`` owns the sub-block ``[g * W * HC + r * HC, + HC)`` of that chunk.

Every chunk is therefore a full-sequence attention over a disjoint head subset, so groups need no
cross-group softmax merge. The layout is chosen so that a chunk is one contiguous slice of the Q/K/V
head axis: the fused FP4/FP6/FP8 quantizer addresses rows as ``(p * heads + n) * stride_h``, which
makes the slice itself partition-major and needs no head reorder copy. The attention output comes
back partition-major as well, so the merge writes each chunk straight into its global head block.
With ``G == 1`` this is exactly the standard Ulysses layout.
"""

from typing import Callable, Optional, TYPE_CHECKING

import torch
import torch.distributed as dist

from ..quant_utils import normalize_quant_communicate_kwargs, quant_communicate_group_size
from .primitives import (
  _all_to_all_fused_qkv_any_fN_async,
  _all_to_all_fused_qkv_fN_async,
  _all_to_all_single_any_o_fN_async,
  _all_to_all_single_o_fN_async,
  _gather_size,
)

if TYPE_CHECKING:
  from ..parallel.config import _ContextParallelConfig

__all__ = [
  "_All2AllHeadChunkComm",
  "_HeadChunkQKVHandle",
]

_MAX_HEAD_GROUPS = 4


def _receive_plane_to_nhd(plane: torch.Tensor) -> torch.Tensor:
  """Convert one received Q/K/V plane to the backend's logical NHD layout.

  :param plane: Receive-major plane shaped ``(W,B,S_LOCAL,HC,D)``.
  :returns: Tensor shaped ``(B,W*S_LOCAL,HC,D)``; B1 returns a zero-copy view.
  """
  world_size, batch, seq_local, num_heads, head_dim = plane.shape
  if batch == 1:
    row_stride = plane.stride(2)
    # With B=1, adjacent (w,s) rows remain adjacent in receive-major storage.
    return plane.as_strided(
      (1, world_size * seq_local, num_heads, head_dim),
      (world_size * seq_local * row_stride, row_stride, plane.stride(3), plane.stride(4)))
  return plane.permute(1, 0, 2, 3, 4).reshape(batch, world_size * seq_local, num_heads, head_dim)


def _attention_output_to_send_major(out: torch.Tensor, world_size: int,
                                    seq_local: int) -> torch.Tensor:
  """Convert a logical NHD attention output to a contiguous A2A send plane.

  :param out: Attention output shaped ``(B,W*S_LOCAL,HC,D)``.
  :param world_size: Ulysses degree.
  :param seq_local: Sequence length owned by each source rank.
  :returns: Contiguous tensor shaped ``(W,B,S_LOCAL,HC,D)``.
  """
  batch, _, num_heads, head_dim = out.shape
  if batch == 1:
    return out.contiguous().view(world_size, 1, seq_local, num_heads, head_dim)
  return out.reshape(batch, world_size, seq_local, num_heads, head_dim).permute(1, 0, 2, 3,
                                                                                4).contiguous()


def _ragged_planes_to_nhd(flat: torch.Tensor, sizes: list[int], batch: int, num_heads: int,
                          head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Rebuild the three Q/K/V planes from a flat all-to-all receive buffer.

  :param flat: Concatenated per-source receives, each shaped ``(B,S_SRC,3,HC,D)``.
  :param sizes: Per-source local sequence lengths in rank order.
  :param batch: Batch size.
  :param num_heads: Heads carried by this chunk on every rank.
  :param head_dim: Head dimension.
  :returns: Query, key and value tensors shaped ``(B,S_GLOBAL,HC,D)``.
  """
  blocks = []
  offset = 0
  for size in sizes:
    rows = batch * size * 3 * num_heads * head_dim
    blocks.append(flat[offset:offset + rows].view(batch, size, 3, num_heads, head_dim))
    offset += rows
  merged = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=1)
  planes = merged.unbind(dim=2)
  return tuple(plane.contiguous() for plane in planes)


def _ragged_output_to_send_flat(out: torch.Tensor, sizes: list[int]) -> torch.Tensor:
  """Flatten a logical NHD attention output into a destination-major send buffer.

  :param out: Attention output shaped ``(B,S_GLOBAL,HC,D)`` whose sequence shards follow the
    per-rank order of ``sizes``.
  :param sizes: Sequence length owned by each destination rank.
  :returns: Contiguous tensor shaped ``(B*S_GLOBAL*HC*D,)``.
  """
  parts = []
  offset = 0
  for size in sizes:
    parts.append(out[:, offset:offset + size].reshape(-1))
    offset += size
  return parts[0] if len(parts) == 1 else torch.cat(parts)


class _HeadChunkQKVHandle:
  """Own one posted QKV collective and its packed tensors until consumption."""

  def __init__(self,
               wait_fn: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
               packed_send: Optional[torch.Tensor] = None,
               packed_recv: Optional[torch.Tensor] = None):
    self._wait_fn = wait_fn
    self._packed_send = packed_send
    self._packed_recv = packed_recv
    self._tensors: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

  @property
  def waited(self) -> bool:
    """Whether this handle's QKV planes have been materialized for attention."""
    return self._tensors is not None

  def wait(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wait for QKV and return three ordinary ``(B,W*S_LOCAL,HC,D)`` tensors.

    :returns: Query, key and value tensors accepted by a regular attention backend.
    """
    if self._tensors is None:
      self._tensors = self._wait_fn()
    return self._tensors


class _All2AllHeadChunkComm:
  """Run one head-chunked QKVO all-to-all round split along local head groups.

  The communicator owns all NCCL Work objects and packed buffers. Attention implementations only
  consume and produce ordinary NHD tensors; they do not observe the physical A2A layout.

  Two payload paths share the same protocol:

  * plain fp16/bf16: rectangular pack of the three Q/K/V planes, one collective per chunk;
  * FP4/FP6/FP8 communication quantization: the fused QKV quantizer reads the head slice through
    its strides and emits one packed collective per chunk.

  Both paths also support uneven per-rank ``S_LOCAL`` (UAA). The buffer then becomes flat, split
  sizes are exchanged once per forward, and the receives are re-assembled per source rank.
  """

  def __init__(self,
               _cp_config: "_ContextParallelConfig",
               head_groups: int,
               sizes: Optional[list[int]] = None):
    """Create a single-round head-chunk communicator.

    :param _cp_config: Runtime context parallel config with an initialized Ulysses mesh.
    :param head_groups: Number of local head groups, from 1 through 4.
    :param sizes: Optional per-rank local sequence lengths; callers that already gathered them avoid
        a second host-synchronizing all-gather here and in every quantized collective.
    """
    if _cp_config is None or _cp_config._ulysses_mesh is None:
      raise ValueError("head-chunk all-to-all requires an initialized Ulysses mesh.")
    if not isinstance(head_groups, int) or not 1 <= head_groups <= _MAX_HEAD_GROUPS:
      raise ValueError(f"head_groups must be in [1, {_MAX_HEAD_GROUPS}], got {head_groups}.")
    self._group = _cp_config._ulysses_mesh.get_group()
    self._world_size = dist.get_world_size(self._group)
    if self._world_size <= 1:
      raise ValueError("head-chunk all-to-all requires a Ulysses degree greater than one.")
    self._head_groups = head_groups
    comm = normalize_quant_communicate_kwargs(getattr(_cp_config, "quant_communicate_kwargs", {}))
    self._bits = comm.get("bits", 0)
    self._quant_group_size = quant_communicate_group_size(comm)
    self._quantize_k = comm.get("quantize_k", True)
    self._uneven = bool(getattr(_cp_config, "ulysses_anything", False))
    self._state = "new"
    self._shape: Optional[tuple[int, int, int, int, int]] = None
    self._sizes: list[int] = list(sizes) if sizes else []
    self._dtype: Optional[torch.dtype] = None
    self._device: Optional[torch.device] = None
    self._qkv_handles: list[_HeadChunkQKVHandle] = []
    self._packed_send: Optional[torch.Tensor] = None
    self._packed_recv: Optional[torch.Tensor] = None
    self._out_recv: Optional[torch.Tensor] = None
    self._attention_outputs: list[torch.Tensor] = []
    self._out_sends: list = []
    self._out_works: list = []

  @property
  def quantized(self) -> bool:
    """Whether this round exchanges FP4/FP6/FP8 instead of fp16/bf16 payloads."""
    return self._bits in (4, 6, 8)

  @property
  def uneven(self) -> bool:
    """Whether ranks may own different local sequence lengths."""
    return self._uneven

  def _validate_qkv(self, query: torch.Tensor, key: torch.Tensor,
                    value: torch.Tensor) -> tuple[int, int, int, int, int]:
    """Validate and describe one dense-MHA Q/K/V input set.

    :param query: Query shaped ``(B,S_LOCAL,H_GLOBAL,D)``.
    :param key: Key shaped like query.
    :param value: Value shaped like query.
    :returns: Tuple ``(B,S_LOCAL,H_GLOBAL,D,HC)``.
    """
    if query.dim() != 4:
      raise ValueError("head-chunk all-to-all expects Q/K/V shaped (B,S_LOCAL,H_GLOBAL,D), got "
                       f"{tuple(query.shape)}.")
    if key.shape != query.shape or value.shape != query.shape:
      raise ValueError("head-chunk all-to-all requires dense MHA with identical Q/K/V shapes.")
    if query.dtype != key.dtype or query.dtype != value.dtype:
      raise ValueError("head-chunk all-to-all requires Q/K/V to share one dtype.")
    if query.device != key.device or query.device != value.device:
      raise ValueError("head-chunk all-to-all requires Q/K/V to share one device.")
    if self.quantized:
      if query.dtype is not torch.bfloat16:
        raise ValueError("head-chunk quantized communication requires bf16 Q/K/V, got "
                         f"{query.dtype}; the FP4/FP6/FP8 quantizer only accepts bf16.")
    elif query.dtype not in (torch.float16, torch.bfloat16):
      raise ValueError(f"head-chunk all-to-all requires fp16 or bf16 tensors, got {query.dtype}.")
    if query.device.type != "cuda":
      raise ValueError("head-chunk all-to-all requires CUDA tensors.")
    batch, seq_local, num_global_heads, head_dim = query.shape
    if min(batch, seq_local, num_global_heads, head_dim) <= 0:
      raise ValueError("head-chunk all-to-all requires positive B, S_LOCAL, H_GLOBAL and D.")
    divisor = self._world_size * self._head_groups
    if num_global_heads % divisor != 0:
      raise ValueError(f"H_GLOBAL ({num_global_heads}) must be divisible by Ulysses degree "
                       f"({self._world_size}) times head_groups ({self._head_groups}).")
    return batch, seq_local, num_global_heads, head_dim, num_global_heads // divisor

  def send_qkv(self, query: torch.Tensor, key: torch.Tensor,
               value: torch.Tensor) -> list[_HeadChunkQKVHandle]:
    """Pack and post every per-group fused QKV all-to-all before returning.

    :param query: Query shaped ``(B,S_LOCAL,H_GLOBAL,D)``.
    :param key: Key shaped like query.
    :param value: Value shaped like query.
    :returns: One waitable handle per head group, in mandatory collective order.
    """
    if self._state != "new":
      raise RuntimeError(f"send_qkv requires a new communicator, got state {self._state}.")
    batch, seq_local, num_global_heads, head_dim, head_chunk = self._validate_qkv(query, key, value)
    self._shape = batch, seq_local, num_global_heads, head_dim, head_chunk
    self._dtype = query.dtype
    self._device = query.device
    if not self._sizes:
      self._sizes = (_gather_size(seq_local, self._group) if self._uneven else [seq_local] *
                     self._world_size)
    # Every rank must agree on this rank's own split entry: split sizes are shared, so a permuted
    # list keeps the same sum while making each rank resolve a different packed row width, which
    # NCCL cannot detect.
    rank = dist.get_rank(self._group)
    if self._sizes[rank] != seq_local:
      raise ValueError(f"head-chunk split sizes disagree with the local sequence length on rank "
                       f"{rank}: sizes={self._sizes}, S_LOCAL={seq_local}.")
    self._state = "posting_qkv"
    if self.quantized:
      self._post_quantized_qkv(query, key, value)
    else:
      self._post_bf16_qkv(query, key, value)
    self._state = "qkv_posted"
    return list(self._qkv_handles)

  def _post_quantized_qkv(self, query: torch.Tensor, key: torch.Tensor,
                          value: torch.Tensor) -> None:
    """Post one fused FP4/FP6/FP8 QKV collective per head group.

    :param query: Query shaped ``(B,S_LOCAL,H_GLOBAL,D)`` in bf16.
    :param key: Key shaped like query.
    :param value: Value shaped like query.

    `CACHE_DIT_DISABLE_ULYSSES_FUSED_QKV` is intentionally not honored here: head chunks need the
    fused collective to keep the 2G collection count that the overlap depends on.
    """
    batch, seq_local, _, head_dim, head_chunk = self._shape
    chunk_heads = self._world_size * head_chunk
    impl = (_all_to_all_fused_qkv_any_fN_async if self._uneven else _all_to_all_fused_qkv_fN_async)
    # Split sizes here are per-rank sequence rows; the bf16 path below uses element counts.
    extra = {"sizes": self._sizes} if self._uneven else {}
    for chunk_id in range(self._head_groups):
      head_begin = chunk_id * chunk_heads
      head_end = head_begin + chunk_heads
      wait = impl(
        query[:, :, head_begin:head_end],
        key[:, :, head_begin:head_end],
        value[:, :, head_begin:head_end],
        self._group,
        group_size=self._quant_group_size,
        bits=self._bits,
        quantize_k=self._quantize_k,
        **extra,
      )
      self._qkv_handles.append(_HeadChunkQKVHandle(wait))

  def _post_bf16_qkv(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
    """Post one rectangular fused QKV collective per head group.

    :param query: Query shaped ``(B,S_LOCAL,H_GLOBAL,D)`` in fp16 or bf16.
    :param key: Key shaped like query.
    :param value: Value shaped like query.
    """
    batch, seq_local, _, head_dim, head_chunk = self._shape
    chunk_heads = self._world_size * head_chunk
    self._packed_send = torch.empty(
      (self._head_groups, self._world_size, batch, seq_local, 3, head_chunk, head_dim),
      dtype=self._dtype,
      device=self._device,
    )
    for chunk_id in range(self._head_groups):
      for dst in range(self._world_size):
        head_begin = chunk_id * chunk_heads + dst * head_chunk
        head_end = head_begin + head_chunk
        torch.stack(
          (
            query[:, :, head_begin:head_end],
            key[:, :, head_begin:head_end],
            value[:, :, head_begin:head_end],
          ),
          dim=2,
          out=self._packed_send[chunk_id, dst],
        )
    if self._uneven:
      total_rows = sum(self._sizes) * batch * 3 * head_chunk * head_dim
      self._packed_recv = torch.empty((self._head_groups, total_rows),
                                      dtype=self._dtype,
                                      device=self._device)
      output_split_sizes = [batch * size * 3 * head_chunk * head_dim for size in self._sizes]
      input_split_sizes = [batch * seq_local * 3 * head_chunk * head_dim] * self._world_size
    else:
      self._packed_recv = torch.empty_like(self._packed_send)
      output_split_sizes = None
      input_split_sizes = None
    for chunk_id in range(self._head_groups):
      send = self._packed_send[chunk_id]
      recv = self._packed_recv[chunk_id]
      if self._uneven:
        work = dist.all_to_all_single(
          recv.reshape(-1),
          send.reshape(-1),
          output_split_sizes=output_split_sizes,
          input_split_sizes=input_split_sizes,
          group=self._group,
          async_op=True,
        )
      else:
        work = dist.all_to_all_single(
          recv,
          send,
          group=self._group,
          async_op=True,
        )
      self._qkv_handles.append(_HeadChunkQKVHandle(self._make_bf16_wait(work, recv), send, recv))

  def _make_bf16_wait(
      self, work,
      recv: torch.Tensor) -> Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build the bf16 QKV wait closure for one head group.

    :param work: Posted `dist.all_to_all_single` work object for this group.
    :param recv: Flat or rectangular receive buffer owned by this group.
    :returns: A callable that waits once and returns the three NHD planes.
    """
    batch, seq_local, _, head_dim, head_chunk = self._shape

    def wait() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
      work.wait()
      if self._uneven:
        return _ragged_planes_to_nhd(recv, self._sizes, batch, head_chunk, head_dim)
      planes = recv.view(self._world_size, batch, seq_local, 3, head_chunk, head_dim).unbind(dim=3)
      return tuple(_receive_plane_to_nhd(plane) for plane in planes)

    return wait

  def send_o(self, chunk_id: int, out: torch.Tensor) -> None:
    """Post one attention output all-to-all in strict chunk order.

    :param chunk_id: Head-group index; calls must use ``0,1,...,G-1`` in order.
    :param out: Ordinary attention output shaped ``(B,S_GLOBAL,HC,D)``.
    """
    if self._state not in ("qkv_posted", "output_posting"):
      raise RuntimeError(f"send_o is invalid in communicator state {self._state}.")
    expected_chunk = len(self._out_works)
    if expected_chunk >= self._head_groups:
      raise RuntimeError(f"all {self._head_groups} output chunks are already posted.")
    if chunk_id != expected_chunk:
      raise RuntimeError(f"send_o requires chunk_id={expected_chunk}, got {chunk_id}.")
    if not self._qkv_handles[chunk_id].waited:
      raise RuntimeError(f"QKV chunk {chunk_id} must be waited before send_o.")
    if not torch.is_tensor(out):
      raise TypeError("send_o output must be a torch.Tensor.")
    batch, seq_local, _, head_dim, head_chunk = self._shape
    expected_shape = (batch, sum(self._sizes), head_chunk, head_dim)
    if out.dim() != 4 or tuple(out.shape) != expected_shape:
      raise ValueError(f"send_o expects output shape {expected_shape}, got {tuple(out.shape)}.")
    if out.dtype != self._dtype or out.device != self._device:
      raise ValueError("send_o output must retain the QKV dtype and device.")
    if out.stride(3) != 1:
      out = out.contiguous()
    self._state = "output_posting"
    if self.quantized:
      impl = (_all_to_all_single_any_o_fN_async if self._uneven else _all_to_all_single_o_fN_async)
      extra = {"sizes": self._sizes} if self._uneven else {}
      wait = impl(
        out,
        self._group,
        NUM_QO_HEAD=self._world_size * head_chunk,
        Q_S_LOCAL=seq_local,
        group_size=self._quant_group_size,
        bits=self._bits,
        **extra,
      )
      self._attention_outputs.append(out)
      self._out_sends.append(out)
      self._out_works.append(wait)
      return
    if self._uneven:
      send = _ragged_output_to_send_flat(out, self._sizes)
      if self._out_recv is None:
        self._out_recv = torch.empty(
          (self._head_groups, self._world_size * batch * seq_local * head_chunk * head_dim),
          dtype=self._dtype,
          device=self._device,
        )
      work = dist.all_to_all_single(
        self._out_recv[chunk_id],
        send,
        output_split_sizes=[batch * seq_local * head_chunk * head_dim] * self._world_size,
        input_split_sizes=[batch * size * head_chunk * head_dim for size in self._sizes],
        group=self._group,
        async_op=True,
      )
    else:
      if self._out_recv is None:
        self._out_recv = torch.empty(
          (self._head_groups, self._world_size, batch, seq_local, head_chunk, head_dim),
          dtype=self._dtype,
          device=self._device,
        )
      send = _attention_output_to_send_major(out, self._world_size, seq_local)
      work = dist.all_to_all_single(
        self._out_recv[chunk_id],
        send,
        group=self._group,
        async_op=True,
      )
    self._attention_outputs.append(out)
    self._out_sends.append(send)
    self._out_works.append(work)

  def wait_o(self) -> torch.Tensor:
    """Wait for all output collectives and restore global head order.

    :returns: Tensor shaped ``(B,S_LOCAL,H_GLOBAL,D)``.
    """
    if self._state != "output_posting":
      raise RuntimeError(f"wait_o requires all output posts, got state {self._state}.")
    if len(self._out_works) != self._head_groups:
      raise RuntimeError(f"wait_o requires {self._head_groups} output chunks, got "
                         f"{len(self._out_works)}.")
    self._state = "waiting_o"
    batch, seq_local, num_global_heads, head_dim, head_chunk = self._shape
    chunk_heads = self._world_size * head_chunk
    merged = torch.empty((batch, seq_local, num_global_heads, head_dim),
                         dtype=self._dtype,
                         device=self._device)
    for chunk_id in range(self._head_groups):
      work = self._out_works[chunk_id]
      if self.quantized:
        recv = work()
      else:
        work.wait()
        recv = self._out_recv[chunk_id]
      head_begin = chunk_id * chunk_heads
      head_end = head_begin + chunk_heads
      if self.quantized:
        merged[:, :, head_begin:head_end] = recv
      elif self._uneven:
        merged[:, :,
               head_begin:head_end] = recv.reshape(self._world_size, batch, seq_local, head_chunk,
                                                   head_dim).permute(1, 2, 0, 3, 4).reshape(
                                                     batch, seq_local, chunk_heads, head_dim)
      else:
        merged[:, :, head_begin:head_end] = recv.permute(1, 2, 0, 3,
                                                         4).reshape(batch, seq_local, chunk_heads,
                                                                    head_dim)
    self._state = "done"
    return merged
