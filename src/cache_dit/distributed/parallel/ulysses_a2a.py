"""Head-group pipelined Ulysses attention on top of an FFPA QKVO all-to-all kernel."""

from typing import Optional

import torch
import torch.distributed as dist

from .config import _ContextParallelConfig

__all__ = [
  "UlyssesAttentionA2A",
]

# FFPA ships the A2A head-group kernel for these head dimensions only.
_SUPPORTED_HEAD_DIMS = (32, 64, 96, 128)
# First version: at most four head groups in flight.
_MAX_HEAD_GROUPS = 4
# The FFPA persist-D A2A kernel owns 128 query rows per CTA, so one query tile spans exactly
# one (rank, batch) segment while the local sequence length stays a multiple of it.
_QUERY_TILE = 128
# Ulysses groups whose first A2A schedule was cross-checked against every peer rank.
_validated_groups: set[str] = set()


def _ceil_div(value: int, divisor: int) -> int:
  """Return ``value / divisor`` rounded up."""
  return -(-value // divisor)


def _ulysses_process_group(_cp_config: "_ContextParallelConfig") -> dist.ProcessGroup:
  """Resolve the Ulysses process group that carries the pipelined all-to-all.

  :param _cp_config: Runtime context parallel config.
  :returns: Process group of the Ulysses mesh.
  """
  if _cp_config is None or _cp_config._ulysses_mesh is None:
    raise ValueError("ulysses_a2a requires a context parallel config with an initialized "
                     "Ulysses mesh.")
  return _cp_config._ulysses_mesh.get_group()


def _resolve_a2a_head_group_op(forward_op):
  """Return the backend's A2A head-group kernel entry point.

  The generic ``forward_op`` is never used as a substitute: it would silently run the
  unfused attention kernel and drop the head-group pipeline the caller asked for.

  :param forward_op: Attention backend forward op selected by the CP dispatcher.
  :returns: Callable ``(q, k, v, out=None, scale=None)`` over 5-D physical QKV planes.
  """
  head_group_op = getattr(forward_op, "_a2a_head_group_op", None)
  if head_group_op is None:
    forward_op_name = getattr(forward_op, "__name__", repr(forward_op))
    raise RuntimeError(
      f"ulysses_a2a requires an attention backend with an A2A head-group kernel, but "
      f"'{forward_op_name}' does not provide `_a2a_head_group_op`. Use the 'ffpa' backend with "
      "fp16/bf16 inputs on an sm_120 GPU: cache-dit never falls back to the generic forward op "
      "on this path.")
  return head_group_op


def _auto_a2a_head_groups(
  num_local_heads: int,
  seq_local: int,
  world_size: int,
  sm_count: int,
  batch: int = 1,
) -> int:
  """Pick a head-group count that leaves SM room for asynchronous NCCL work.

  The FFPA persist-D A2A kernel launches ``ceil(world_size * seq_local / 128)`` query CTAs per
  head and batch row. Besides matching the resident head count to one CTA wave, candidates must
  leave at least one eighth of the SMs unused in their final wave. This avoids launches that
  almost fill the device and starve the NCCL kernels they are meant to overlap with.

  :param num_local_heads: Head count owned by the current rank after the head split.
  :param seq_local: Sequence length owned by the current rank.
  :param world_size: Ulysses degree.
  :param sm_count: Streaming multiprocessor count of the current device.
  :param batch: Batch size of the attention input.
  :returns: Divisor of ``num_local_heads`` between 1 and 4.
  """
  query_blocks = _ceil_div(world_size * seq_local, _QUERY_TILE)
  min_headroom = max(1, sm_count // 8)
  if batch * num_local_heads * query_blocks <= sm_count - min_headroom:
    return 1

  candidates = [(groups, num_local_heads // groups)
                for groups in range(1,
                                    min(_MAX_HEAD_GROUPS, num_local_heads) + 1)
                if num_local_heads % groups == 0]

  def tail_headroom(head_count: int) -> int:
    total_ctas = batch * head_count * query_blocks
    return (sm_count - total_ctas % sm_count) % sm_count

  headroom_candidates = [
    candidate for candidate in candidates if tail_headroom(candidate[1]) >= min_headroom
  ]
  if headroom_candidates:
    candidates = headroom_candidates

  heads_target = max(1, sm_count // query_blocks)
  return min(candidates, key=lambda candidate: (abs(candidate[1] - heads_target), -candidate[0]))[0]


def _resolve_a2a_head_groups(
  requested: int,
  *,
  num_local_heads: int,
  seq_local: int,
  world_size: int,
  device: torch.device,
  batch: int = 1,
) -> int:
  """Resolve the configured head-group count, auto-tuning when it is zero.

  :param requested: Configured head-group count; zero means auto.
  :param num_local_heads: Head count owned by the current rank after the head split.
  :param seq_local: Sequence length owned by the current rank.
  :param world_size: Ulysses degree.
  :param device: Device that runs the attention kernel.
  :param batch: Batch size of the attention input.
  :returns: Divisor of ``num_local_heads`` between 1 and 4.
  """
  if requested:
    max_groups = min(_MAX_HEAD_GROUPS, num_local_heads)
    if requested < 1 or requested > max_groups:
      raise ValueError(f"ulysses_a2a_head_groups must be in [1, {max_groups}] for "
                       f"{num_local_heads} local heads, got {requested}.")
    if num_local_heads % requested != 0:
      raise ValueError(f"ulysses_a2a_head_groups must divide the {num_local_heads} local heads "
                       f"evenly, got {requested}.")
    return requested
  return _auto_a2a_head_groups(
    num_local_heads=num_local_heads,
    seq_local=seq_local,
    world_size=world_size,
    sm_count=torch.cuda.get_device_properties(device).multi_processor_count,
    batch=batch,
  )


def _check_a2a_schedule(schedule: tuple, group: dist.ProcessGroup) -> None:
  """Cross-check the first A2A schedule against every peer of a Ulysses group.

  The pipelined all-to-all posts one collective per head group, so ranks that disagree on the
  schedule would post different all-to-all counts and hang. Validation is memoized per process
  group, rather than per shape: rank-dependent shapes must not make one rank skip a collective that
  another rank enters. Later calls keep the standard Ulysses requirement that all ranks execute the
  same shapes and group count.

  :param schedule: Schedule identity of the current forward call.
  :param group: Ulysses process group.
  """
  if group.group_name in _validated_groups:
    return
  gathered: list = [None] * dist.get_world_size(group)
  dist.all_gather_object(gathered, schedule, group=group)
  if any(entry != schedule for entry in gathered):
    raise RuntimeError(
      "ulysses_a2a requires every rank of the Ulysses group to resolve the same head-group "
      f"schedule, but rank {dist.get_rank(group)} resolved {schedule} while the group resolved "
      f"{gathered}. Ranks that disagree on device, streaming-multiprocessor count, batch size, "
      "local sequence length, head count, or Ulysses degree cannot share the pipelined "
      "all-to-all counts.")
  _validated_groups.add(group.group_name)


def _validate_a2a_attention_options(
  attn_mask: Optional[torch.Tensor],
  dropout_p: float,
  is_causal: bool,
  enable_gqa: bool,
  return_lse: bool,
  cp_gqa_strategy: Optional[str],
) -> None:
  """Reject the attention options the pipelined all-to-all path cannot honor.

  :param attn_mask: Mask tensor; must be ``None``.
  :param dropout_p: Dropout probability; must be ``0.0``.
  :param is_causal: Causal flag; must be ``False``.
  :param enable_gqa: GQA flag; must be ``False``.
  :param return_lse: LSE flag; must be ``False``.
  :param cp_gqa_strategy: CP GQA strategy name; must be ``None``.
  """
  if attn_mask is not None:
    raise ValueError("ulysses_a2a does not support attn_mask: the fused head-group kernel runs "
                     "dense full attention over the global sequence.")
  if is_causal:
    raise ValueError("ulysses_a2a does not support causal attention.")
  if dropout_p > 0.0:
    raise ValueError("ulysses_a2a does not support dropout.")
  if return_lse:
    raise ValueError("ulysses_a2a does not support return_lse.")
  if enable_gqa:
    raise ValueError("ulysses_a2a only supports dense MHA with one KV head per query head.")
  if cp_gqa_strategy is not None:
    raise ValueError("ulysses_a2a does not support CP GQA strategies.")


def _validate_a2a_qkv(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  world_size: int,
) -> tuple[int, int, int, int]:
  """Validate the Q/K/V contract of the fused head-group kernel.

  :param query: Query tensor shaped ``(B, S_LOCAL, H_GLOBAL, D)``.
  :param key: Key tensor with the same shape as ``query``.
  :param value: Value tensor with the same shape as ``query``.
  :param world_size: Ulysses degree.
  :returns: Tuple ``(batch, seq_local, num_global_heads, head_dim)``.
  """
  if query.dim() != 4:
    raise ValueError("ulysses_a2a expects Q/K/V shaped (B, S_LOCAL, H_GLOBAL, D), got "
                     f"{tuple(query.shape)}.")
  if key.shape != query.shape or value.shape != query.shape:
    raise ValueError("ulysses_a2a requires dense MHA, so Q/K/V must share one shape; got "
                     f"{tuple(query.shape)}, {tuple(key.shape)} and {tuple(value.shape)}.")
  if query.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError(f"ulysses_a2a requires fp16 or bf16 inputs, got {query.dtype}.")
  if query.device.type != "cuda":
    raise ValueError(f"ulysses_a2a requires CUDA tensors, got device {query.device.type}.")
  batch, seq_local, num_global_heads, head_dim = query.shape
  if head_dim not in _SUPPORTED_HEAD_DIMS:
    raise ValueError(f"ulysses_a2a supports head_dim in {list(_SUPPORTED_HEAD_DIMS)}, got "
                     f"{head_dim}.")
  if seq_local % _QUERY_TILE != 0:
    raise ValueError(f"ulysses_a2a requires S_LOCAL to be a multiple of {_QUERY_TILE}, got "
                     f"{seq_local}.")
  if num_global_heads % world_size != 0:
    raise ValueError(f"ulysses_a2a requires H_GLOBAL ({num_global_heads}) to be divisible by the "
                     f"Ulysses degree ({world_size}).")
  return batch, seq_local, num_global_heads, head_dim


@torch.compiler.disable
def _ulysses_a2a_attention(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attn_mask: Optional[torch.Tensor],
  dropout_p: float,
  is_causal: bool,
  scale: Optional[float],
  enable_gqa: bool,
  return_lse: bool,
  cp_gqa_strategy: Optional[str],
  forward_op,
  _cp_config: "_ContextParallelConfig",
) -> torch.Tensor:
  """Run Ulysses attention with one QKVO all-to-all round per head group.

  Each head group packs its local Q/K/V bands into one send buffer shaped
  ``(W, B, S_LOCAL, 3, HC, D)``, posts an async all-to-all, then feeds the received
  ``(W, B, S_LOCAL, HC, D)`` planes to the backend's A2A head-group kernel, which writes the
  attention output straight into that group's output send buffer. Every Q/K/V collective is
  enqueued before the first group waits, so group ``i`` runs attention while groups ``i+1..``
  are still in flight and group ``i-1`` drains its output all-to-all.

  :param query: Query tensor shaped ``(B, S_LOCAL, H_GLOBAL, D)``.
  :param key: Key tensor shaped like ``query``.
  :param value: Value tensor shaped like ``query``.
  :param attn_mask: Must be ``None``.
  :param dropout_p: Must be ``0.0``.
  :param is_causal: Must be ``False``.
  :param scale: Pre-softmax scaling; ``None`` selects ``1/sqrt(D)``.
  :param enable_gqa: Must be ``False``.
  :param return_lse: Must be ``False``.
  :param cp_gqa_strategy: Must be ``None``.
  :param forward_op: Attention backend forward op carrying ``_a2a_head_group_op``.
  :param _cp_config: Runtime context parallel config.
  :returns: Attention output shaped ``(B, S_LOCAL, H_GLOBAL, D)``.
  """
  _validate_a2a_attention_options(attn_mask, dropout_p, is_causal, enable_gqa, return_lse,
                                  cp_gqa_strategy)
  head_group_op = _resolve_a2a_head_group_op(forward_op)
  group = _ulysses_process_group(_cp_config)
  world_size = dist.get_world_size(group)
  batch, seq_local, num_global_heads, head_dim = _validate_a2a_qkv(query, key, value, world_size)
  num_local_heads = num_global_heads // world_size
  head_groups = _resolve_a2a_head_groups(
    int(getattr(_cp_config, "ulysses_a2a_head_groups", 0) or 0),
    num_local_heads=num_local_heads,
    seq_local=seq_local,
    world_size=world_size,
    device=query.device,
    batch=batch,
  )
  if num_local_heads % head_groups != 0:
    raise ValueError(f"ulysses_a2a requires the {num_local_heads} local heads to split evenly "
                     f"into {head_groups} head groups.")
  head_chunk = num_local_heads // head_groups
  schedule = (
    group.group_name,
    torch.cuda.get_device_name(query.device),
    torch.cuda.get_device_properties(query.device).multi_processor_count,
    batch,
    seq_local,
    num_global_heads,
    head_dim,
    str(query.dtype),
    world_size,
    head_groups,
  )
  _check_a2a_schedule(schedule, group)

  packed_send = torch.empty(
    (head_groups, world_size, batch, seq_local, 3, head_chunk, head_dim),
    dtype=query.dtype,
    device=query.device,
  )
  packed_recv = torch.empty_like(packed_send)
  qkv_works = []
  for head_group in range(head_groups):
    for dst in range(world_size):
      head_begin = (dst * head_groups + head_group) * head_chunk
      head_end = head_begin + head_chunk
      torch.stack(
        (
          query[:, :, head_begin:head_end],
          key[:, :, head_begin:head_end],
          value[:, :, head_begin:head_end],
        ),
        dim=2,
        out=packed_send[head_group, dst],
      )
    qkv_works.append(
      dist.all_to_all_single(
        packed_recv[head_group],
        packed_send[head_group],
        group=group,
        async_op=True,
      ))

  out_send = torch.empty(
    (head_groups, world_size, batch, seq_local, head_chunk, head_dim),
    dtype=query.dtype,
    device=query.device,
  )
  out_recv = torch.empty_like(out_send)
  out_works = []
  for head_group in range(head_groups):
    qkv_works[head_group].wait()
    group_query, group_key, group_value = packed_recv[head_group].unbind(dim=3)
    group_output = head_group_op(group_query,
                                 group_key,
                                 group_value,
                                 out=out_send[head_group],
                                 scale=scale)
    if group_output.data_ptr() != out_send[head_group].data_ptr():
      raise RuntimeError("ulysses_a2a requires the backend kernel to write its output into the "
                         "provided all-to-all send buffer.")
    out_works.append(
      dist.all_to_all_single(
        out_recv[head_group],
        out_send[head_group],
        group=group,
        async_op=True,
      ))
  for out_work in out_works:
    out_work.wait()

  return out_recv.permute(2, 3, 1, 0, 4, 5).reshape(batch, seq_local, num_global_heads, head_dim)


class UlyssesAttentionA2A(torch.autograd.Function):
  """Ulysses attention with pipelined per-head-group QKVO all-to-all.

  Selected through ``ParallelismConfig(ulysses_a2a=True)``; the attention backend supplies the
  fused QKV all-to-all kernel through ``forward_op._a2a_head_group_op``. The communication
  schedule of a head group is handled entirely by this class, so the backend must not run any
  further collective of its own.
  """

  @staticmethod
  def forward(
    ctx: torch.autograd.function.FunctionCtx,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    scale: Optional[float],
    enable_gqa: bool,
    return_lse: bool,
    cp_gqa_strategy: Optional[str],
    forward_op,
    backward_op,
    _cp_config: Optional["_ContextParallelConfig"] = None,
  ):
    if _cp_config is None:
      raise ValueError("Context parallel config must be provided for Ulysses A2A attention.")
    ctx._cp_config = _cp_config
    return _ulysses_a2a_attention(
      query,
      key,
      value,
      attn_mask,
      dropout_p,
      is_causal,
      scale,
      enable_gqa,
      return_lse,
      cp_gqa_strategy,
      forward_op,
      _cp_config,
    )

  @staticmethod
  def backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_out: torch.Tensor,
    *args,
  ):
    raise NotImplementedError(
      "Backward pass for Ulysses A2A attention in cache-dit is not implemented yet.")
