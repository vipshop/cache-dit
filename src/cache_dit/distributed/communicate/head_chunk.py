"""QKVO all-to-all communication for Generalize Async Ulysses with Head Chunk."""

from typing import Optional, TYPE_CHECKING

import torch
import torch.distributed as dist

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


class _HeadChunkQKVHandle:
  """Own one posted QKV collective and its packed tensors until consumption."""

  def __init__(self, work, packed_send: torch.Tensor, packed_recv: torch.Tensor):
    self._work = work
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
      self._work.wait()
      planes = self._packed_recv.unbind(dim=3)
      self._tensors = tuple(_receive_plane_to_nhd(plane) for plane in planes)
    return self._tensors


class _All2AllHeadChunkComm:
  """Run one head-chunked QKVO all-to-all round split along local head groups.

  The communicator owns all NCCL Work objects and packed buffers. Attention implementations only
  consume and produce ordinary NHD tensors; they do not observe the physical A2A layout. Each group
  covers a disjoint head subset over the full sequence, so groups are mathematically independent and
  need no cross-group softmax merge.
  """

  def __init__(self, _cp_config: "_ContextParallelConfig", head_groups: int):
    """Create a single-round head-chunk communicator.

    :param _cp_config: Runtime context parallel config with an initialized Ulysses mesh.
    :param head_groups: Number of local head groups, from 1 through 4.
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
    self._state = "new"
    self._shape: Optional[tuple[int, int, int, int, int]] = None
    self._qkv_handles: list[_HeadChunkQKVHandle] = []
    self._out_recv: Optional[torch.Tensor] = None
    self._attention_outputs: list[torch.Tensor] = []
    self._out_sends: list[torch.Tensor] = []
    self._out_works: list = []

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
    if query.dtype not in (torch.float16, torch.bfloat16):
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
    packed_send = torch.empty(
      (self._head_groups, self._world_size, batch, seq_local, 3, head_chunk, head_dim),
      dtype=query.dtype,
      device=query.device,
    )
    packed_recv = torch.empty_like(packed_send)
    self._out_recv = torch.empty(
      (self._head_groups, self._world_size, batch, seq_local, head_chunk, head_dim),
      dtype=query.dtype,
      device=query.device,
    )
    self._state = "posting_qkv"
    for chunk_id in range(self._head_groups):
      for dst in range(self._world_size):
        head_begin = (dst * self._head_groups + chunk_id) * head_chunk
        head_end = head_begin + head_chunk
        torch.stack(
          (
            query[:, :, head_begin:head_end],
            key[:, :, head_begin:head_end],
            value[:, :, head_begin:head_end],
          ),
          dim=2,
          out=packed_send[chunk_id, dst],
        )
      work = dist.all_to_all_single(
        packed_recv[chunk_id],
        packed_send[chunk_id],
        group=self._group,
        async_op=True,
      )
      self._qkv_handles.append(
        _HeadChunkQKVHandle(work, packed_send[chunk_id], packed_recv[chunk_id]))
    self._state = "qkv_posted"
    return list(self._qkv_handles)

  def send_o(self, chunk_id: int, out: torch.Tensor) -> None:
    """Post one attention output all-to-all in strict chunk order.

    :param chunk_id: Head-group index; calls must use ``0,1,...,G-1`` in order.
    :param out: Ordinary attention output shaped ``(B,W*S_LOCAL,HC,D)``.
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
    expected_shape = (batch, self._world_size * seq_local, head_chunk, head_dim)
    if out.dim() != 4 or tuple(out.shape) != expected_shape:
      raise ValueError(f"send_o expects output shape {expected_shape}, got {tuple(out.shape)}.")
    reference = self._out_recv
    if out.dtype != reference.dtype or out.device != reference.device:
      raise ValueError("send_o output must retain the QKV dtype and device.")
    send = _attention_output_to_send_major(out, self._world_size, seq_local)
    self._state = "output_posting"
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
    for work in self._out_works:
      work.wait()
    batch, seq_local, num_global_heads, head_dim, _ = self._shape
    merged = self._out_recv.permute(2, 3, 1, 0, 4, 5).reshape(batch, seq_local, num_global_heads,
                                                              head_dim)
    self._state = "done"
    return merged
