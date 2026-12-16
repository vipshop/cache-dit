"""Zero-graph-break functional collectives with deterministic sequence padding."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F

from .runtime import SequenceShardGeometry

# PyTorch >= 2.15 renamed `all_gather_tensor`/`reduce_scatter_tensor` to `*_single`.
_all_gather_single = getattr(funcol, "all_gather_single", funcol.all_gather_tensor)
_reduce_scatter_single = getattr(funcol, "reduce_scatter_single", funcol.reduce_scatter_tensor)


class Fp8GatherPayload(NamedTuple):
  """Pre-quantized FP8 activation payload transferred across TP ranks."""

  qx: torch.Tensor
  sx: torch.Tensor
  mode: str


def _wait_collective(tensor: torch.Tensor) -> torch.Tensor:
  """Unwrap AsyncCollectiveTensor in eager mode and emit wait_tensor under torch.compile."""

  if torch.compiler.is_compiling():
    return funcol.wait_tensor(tensor)
  if isinstance(tensor, funcol.AsyncCollectiveTensor):
    return tensor.wait()
  return tensor


def _pad_dim(tensor: torch.Tensor, dim: int, pad_right: int) -> torch.Tensor:
  if pad_right == 0:
    return tensor.contiguous()
  pad = [0] * (2 * tensor.ndim)
  pad[2 * (tensor.ndim - 1 - dim) + 1] = pad_right
  return F.pad(tensor, pad).contiguous()


def _unpad_gathered_sequence(
  gathered: torch.Tensor,
  geom: SequenceShardGeometry,
  seq_dim: int,
) -> torch.Tensor:
  padded_local = geom.padded_local_seq_len
  if geom.global_seq_len == geom.tp_size * padded_local:
    return gathered
  base, rem = divmod(geom.global_seq_len, geom.tp_size)
  if rem == geom.tp_size - 1:
    return gathered.narrow(seq_dim, 0, geom.global_seq_len)

  shape = gathered.shape
  unflat = gathered.reshape(*shape[:seq_dim], geom.tp_size, padded_local, *shape[seq_dim + 1:])
  head = unflat.narrow(seq_dim, 0, rem).flatten(seq_dim, seq_dim + 1)
  tail = unflat.narrow(seq_dim, rem, geom.tp_size - rem).narrow(seq_dim + 1, 0,
                                                                base).flatten(seq_dim, seq_dim + 1)
  return torch.cat((head, tail), dim=seq_dim)


def _pad_sequence_for_reduce_scatter(
  tensor: torch.Tensor,
  geom: SequenceShardGeometry,
  seq_dim: int,
) -> torch.Tensor:
  padded_local = geom.padded_local_seq_len
  total_padded = geom.tp_size * padded_local
  if geom.global_seq_len == total_padded:
    return tensor.contiguous()
  base, rem = divmod(geom.global_seq_len, geom.tp_size)
  if rem == geom.tp_size - 1:
    return _pad_dim(tensor, seq_dim, total_padded - geom.global_seq_len)

  shape = tensor.shape
  head_len = rem * padded_local
  head = tensor.narrow(seq_dim, 0, head_len)
  tail = tensor.narrow(seq_dim, head_len,
                       geom.global_seq_len - head_len).reshape(*shape[:seq_dim], geom.tp_size - rem,
                                                               base, *shape[seq_dim + 1:])
  tail = _pad_dim(tail, seq_dim + 1, padded_local - base).flatten(seq_dim, seq_dim + 1)
  return torch.cat((head, tail), dim=seq_dim)


def all_gather_sequence(
  tensor: torch.Tensor,
  group_name: str,
  geom: SequenceShardGeometry,
  seq_dim: int = 1,
) -> torch.Tensor:
  """All-gather a tensor_split sequence shard back to ``geom.global_seq_len``."""

  if geom.tp_size <= 1:
    return tensor
  seq_dim = seq_dim if seq_dim >= 0 else tensor.ndim + seq_dim
  padded = _pad_dim(tensor, seq_dim, geom.pad_rows)
  gathered = _wait_collective(_all_gather_single(padded, seq_dim, group_name))
  return _unpad_gathered_sequence(gathered, geom, seq_dim)


def all_gather_fp8_sequence(
  payload: Fp8GatherPayload,
  group_name: str,
  geom: SequenceShardGeometry,
) -> Fp8GatherPayload:
  """All-gather a pre-quantized FP8 activation via uint8 transport and restore E4M3 view."""

  if payload.qx.dtype != torch.float8_e4m3fn:
    raise ValueError(f"Expected float8_e4m3fn qx payload, got {payload.qx.dtype}.")
  if payload.sx.dtype != torch.float32:
    raise ValueError(f"Expected float32 sx payload, got {payload.sx.dtype}.")
  if payload.mode not in ("per_row", "per_block"):
    raise ValueError(f"Unsupported FP8 gather mode: {payload.mode!r}.")
  expected_rows = geom.batch_size * geom.local_seq_len
  if payload.qx.ndim != 2 or payload.qx.shape[0] != expected_rows:
    raise ValueError(f"Expected qx shape ({expected_rows}, Kpad), got {tuple(payload.qx.shape)}.")
  if payload.sx.shape[0] != expected_rows:
    raise ValueError(f"Expected sx leading dim {expected_rows}, got {tuple(payload.sx.shape)}.")
  if geom.tp_size <= 1:
    return payload

  k_pad = payload.qx.shape[1]
  sx_tail = payload.sx.shape[1:]
  qx_u8 = payload.qx.view(torch.uint8).reshape(geom.batch_size, geom.local_seq_len, k_pad)
  sx_3d = payload.sx.reshape(geom.batch_size, geom.local_seq_len, *sx_tail)
  full_qx_u8 = all_gather_sequence(qx_u8, group_name, geom, seq_dim=1)
  full_sx_3d = all_gather_sequence(sx_3d, group_name, geom, seq_dim=1)
  full_rows = geom.batch_size * geom.global_seq_len
  return Fp8GatherPayload(
    qx=full_qx_u8.reshape(full_rows, k_pad).contiguous().view(torch.float8_e4m3fn),
    sx=full_sx_3d.reshape(full_rows, *sx_tail).contiguous(),
    mode=payload.mode,
  )


def reduce_scatter_sequence(
  tensor: torch.Tensor,
  group_name: str,
  geom: SequenceShardGeometry,
  seq_dim: int = 1,
) -> torch.Tensor:
  """Sum-reduce and scatter a full-sequence partial output to this rank's tensor_split shard."""

  if geom.tp_size <= 1:
    return tensor
  seq_dim = seq_dim if seq_dim >= 0 else tensor.ndim + seq_dim
  padded = _pad_sequence_for_reduce_scatter(tensor, geom, seq_dim)
  scattered = _wait_collective(_reduce_scatter_single(padded, "sum", seq_dim, group_name))
  if geom.pad_rows == 0:
    return scattered
  return scattered.narrow(seq_dim, 0, geom.local_seq_len)


def all_gather_features(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
  """All-gather feature shards along the last dimension."""

  return _wait_collective(_all_gather_single(tensor.contiguous(), tensor.ndim - 1, group_name))


def all_reduce_sum(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
  """Sum-reduce a tensor across all ranks in ``group_name``."""

  return _wait_collective(funcol.all_reduce(tensor.contiguous(), "sum", group_name))


__all__ = [
  "Fp8GatherPayload",
  "all_gather_features",
  "all_gather_fp8_sequence",
  "all_gather_sequence",
  "all_reduce_sum",
  "reduce_scatter_sequence",
]
