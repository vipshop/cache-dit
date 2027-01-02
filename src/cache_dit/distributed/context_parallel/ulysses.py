"""Ulysses attention: the standard all-to-all path and the head-chunk pipeline."""

from typing import Optional

import torch
import torch.distributed as dist

from ..communicate.head_chunk import _All2AllHeadChunkComm, _MAX_HEAD_GROUPS
from ..communicate.primitives import (
  _ensure_ordered_collective_effects,
  _FusedAll2AllComm,
  _gather_size,
)
from ..quant_utils import normalize_quant_communicate_kwargs
from .config import _ContextParallelConfig

__all__ = [
  "UlyssesAttention",
  "UlyssesAttentionHeadChunk",
]

_QUANT_COMM_GQA_STRATEGY_DETAILS = {
  "group_aligned_flash_varlen":
  "it exchanges Q/K/V and O as BF16 all-to-all tensors and never calls the quantized collectives",
  "replicate_kv_sequence":
  "it quantizes only Q and O and gathers K/V as BF16 via all_gather, so quantize_k and V "
  "quantization are ignored",
}


def _reject_quantized_comm_gqa_strategy(
  _cp_config: "_ContextParallelConfig",
  cp_gqa_strategy: Optional[str],
) -> None:
  """Reject CP GQA strategies while low-precision Ulysses communication is enabled.

  The CP GQA strategies bypass the quantized all-to-all used by the standard, UAA, async
  Ulysses, and head-chunk paths, so enabling quantization together with them would silently
  move the transfer back to BF16 while the configuration still reports quantized
  communication. The check runs locally on every rank before the communicator is created or
  any collective is issued, so all ranks fail symmetrically instead of entering NCCL.

  :param _cp_config: Runtime context parallel config carrying the communication options.
  :param cp_gqa_strategy: CP GQA strategy selected for this attention call, or ``None``.
  :raises ValueError: If quantized communication is enabled with a CP GQA strategy.
  """
  if cp_gqa_strategy is None:
    return
  quant = normalize_quant_communicate_kwargs(getattr(_cp_config, "quant_communicate_kwargs", {}))
  bits = quant.get("bits", 0)
  if bits not in (4, 6, 8):
    return
  detail = _QUANT_COMM_GQA_STRATEGY_DETAILS.get(
    cp_gqa_strategy,
    "it does not use the quantized Ulysses all-to-all path",
  )
  raise ValueError(
    f"quant_communicate_kwargs (bits={bits}) is not supported with "
    f"cp_gqa_strategy='{cp_gqa_strategy}': {detail}. Remove --quant-communicate-config / "
    "quant_communicate_kwargs, or avoid the CP GQA strategy so the standard quantized Ulysses "
    "all-to-all path is used.")


class UlyssesAttention(torch.autograd.Function):
  """Ulysses attention with cache-dit's async all-to-all kernels."""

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
      raise ValueError("Context parallel config must be provided for Ulysses attention.")
    _reject_quantized_comm_gqa_strategy(_cp_config, cp_gqa_strategy)

    ctx.forward_op = forward_op
    ctx.backward_op = backward_op
    ctx._cp_config = _cp_config

    num_q_heads = query.shape[2]
    comm = _FusedAll2AllComm(_cp_config)

    if cp_gqa_strategy == "group_aligned_flash_varlen":
      if return_lse:
        raise ValueError("return_lse is not supported for group-aligned GQA Ulysses.")

      query, key, value, attn_mask, q_split_sizes, local_sequence_length = (
        comm.send_group_aligned_gqa_qkv(query, key, value, attn_mask))

      out = forward_op(
        ctx,
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        True,
        return_lse,
        _save_ctx=False,
        _cp_config=_cp_config,
      )
      return comm.send_group_aligned_gqa_o(out, q_split_sizes, local_sequence_length)

    q_splits = k_splits = v_splits = None
    if _cp_config.ulysses_anything:
      q_splits, k_splits, v_splits = comm.resolve_uaa_splits(query, key, value)

    # A broadcast-query key-padding mask (e.g. Qwen's [B,1,1,S_local])
    # follows the sequence shards just like K/V. All-to-all concatenates
    # those shards in rank order, so gather the mask in the same order.
    # A caller-supplied global mask is already long enough and is untouched.
    if (attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[-2] == 1
        and attn_mask.shape[-1] == key.shape[1]):
      attn_mask = _gather_broadcast_attn_mask(comm, attn_mask, k_splits)

    if cp_gqa_strategy != "replicate_kv_sequence" and comm.fused_enabled:
      query, key, value = comm.send_qkv(query, key, value, seq_split_sizes=q_splits).wait()
    elif cp_gqa_strategy == "replicate_kv_sequence":
      query = comm.send_q(query, seq_split_sizes=q_splits).wait()
      key, value = comm.gather_replicated_kv_for_local_q(
        query,
        key,
        value,
        num_q_heads,
        k_splits=k_splits,
        v_splits=v_splits,
      )
      enable_gqa = False
    else:
      # BF16 and separate quantized paths retain Q-first overlap; LSE is always BF16.
      query = comm.send_q(query, seq_split_sizes=q_splits).wait()
      key_wait = comm.send_k(key, seq_split_sizes=k_splits)
      value_wait = comm.send_v(value, seq_split_sizes=v_splits)
      key = key_wait.wait()  # type: torch.Tensor
      value = value_wait.wait()  # type: torch.Tensor

    out = forward_op(
      ctx,
      query,
      key,
      value,
      attn_mask,
      dropout_p,
      is_causal,
      scale,
      enable_gqa,
      return_lse,
      _save_ctx=False,
      _cp_config=_cp_config,
    )
    if return_lse:
      out, lse, *_ = out

    out_wait = comm.send_o(out, seq_split_sizes=q_splits)

    if return_lse:
      lse = lse.unsqueeze(-1)  # (B, S_Q_GLOBAL, H_LOCAL, D=1)
      lse_wait = comm.send_lse(lse, seq_split_sizes=q_splits)
      out = out_wait.wait()  # type: torch.Tensor
      lse = lse_wait.wait()  # type: torch.Tensor
      lse = lse.squeeze(-1).contiguous()  # (B, S_Q_LOCAL, H_GLOBAL)
    else:
      out = out_wait.wait()  # type: torch.Tensor
      lse = None

    return (out, lse) if return_lse else out

  @staticmethod
  def backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_out: torch.Tensor,
    *args,
  ):
    raise NotImplementedError(
      "Backward pass for Ulysses Attention in cache-dit is not implemented yet.")


_QUERY_TILE = 128
_FFPA_FORWARD_OP_NAME = "_ffpa_attention_forward_op"
_NATIVE_FORWARD_OP_NAME = "_native_attention_forward_op"
# Keyed by group name: Dynamo cannot hash an opaque ProcessGroup.
_validated_groups: set[str] = set()
# Trace-time constant for Dynamo: stays False until one group has been validated, so the one-shot
# host check is traced once and then pruned instead of breaking the graph on every layer. Without
# this fast path the disabled wrapper is entered on every forward and costs ~2% end to end.
_head_chunk_schedule_validated = False


def _ceil_div(value: int, divisor: int) -> int:
  """Return ``value / divisor`` rounded up."""
  return -(-value // divisor)


def _ulysses_process_group(_cp_config: "_ContextParallelConfig") -> dist.ProcessGroup:
  """Resolve the Ulysses process group that carries the head-chunk all-to-all.

  :param _cp_config: Runtime context parallel config.
  :returns: Process group of the Ulysses mesh.
  """
  if _cp_config is None or _cp_config._ulysses_mesh is None:
    raise ValueError("ulysses_head_chunk requires a context parallel config with an initialized "
                     "Ulysses mesh.")
  return _cp_config._ulysses_mesh.get_group()


def _auto_head_chunk_groups(
  num_local_heads: int,
  seq_local: int,
  world_size: int,
  sm_count: int,
  batch: int = 1,
) -> int:
  """Pick a head-group count that leaves SM room for asynchronous NCCL work.

  A 128-row query tile provides a backend-neutral wave heuristic. Candidates prefer a final wave
  with at least one eighth of the SMs unused, then match the resident head count to one wave and
  break ties toward more groups. Backends may perform better with an explicit manual group count.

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


def _resolve_head_chunk_groups(
  requested: int,
  *,
  num_local_heads: int,
  seq_local: int,
  world_size: int,
  device: torch.device,
  batch: int = 1,
  forward_op_name: Optional[str] = None,
) -> int:
  """Resolve the configured head-group count, auto-tuning when it is zero.

  :param requested: Configured head-group count; zero means auto.
  :param num_local_heads: Head count owned by the current rank after the head split.
  :param seq_local: Sequence length owned by the current rank.
  :param world_size: Ulysses degree.
  :param device: Device that runs the attention kernel.
  :param batch: Batch size of the attention input.
  :param forward_op_name: Regular backend op name; the SM-wave heuristic is enabled for measured
    PRO 5000 FFPA CP4 and native CP2 workloads with B1 and more than 4096 global tokens.
  :returns: Divisor of ``num_local_heads`` between 1 and 4.
  """
  if requested:
    max_groups = min(_MAX_HEAD_GROUPS, num_local_heads)
    if requested < 1 or requested > max_groups:
      raise ValueError(f"ulysses_head_chunk_groups must be in [1, {max_groups}] for "
                       f"{num_local_heads} local heads, got {requested}.")
    if num_local_heads % requested != 0:
      raise ValueError(f"ulysses_head_chunk_groups must divide the {num_local_heads} local heads "
                       f"evenly, got {requested}.")
    return requested
  # Auto grouping is limited to measured PRO 5000 configurations: FFPA CP4 and native CP2, both B1
  # with more than 4096 global tokens. Other cases retain G1 and the standard Ulysses protocol.
  properties = torch.cuda.get_device_properties(device)
  supported_shape = batch == 1 and world_size * seq_local > 4096 and "RTX PRO 5000" in properties.name
  ffpa_pays_back = forward_op_name == _FFPA_FORWARD_OP_NAME and world_size == 4
  native_pays_back = forward_op_name == _NATIVE_FORWARD_OP_NAME and world_size == 2
  if not supported_shape or not (ffpa_pays_back or native_pays_back):
    return 1
  return _auto_head_chunk_groups(
    num_local_heads=num_local_heads,
    seq_local=seq_local,
    world_size=world_size,
    sm_count=properties.multi_processor_count,
    batch=batch,
  )


@torch.compiler.disable
def _gather_broadcast_attn_mask(comm: _FusedAll2AllComm, attn_mask: torch.Tensor, dim_sizes):
  """Gather a sequence-sharded broadcast-query mask outside the traced graph.

  ``all_gather_tensor_dim`` without pre-gathered sizes falls back to
  ``_gather_size``, a real collective plus a host-syncing ``.item()`` that
  torch 2.15 refuses to trace. Under equipartition every rank owns the same
  local length, so the sizes are resolved here from the Ulysses group
  (``comm.group``) instead of a collective; the gather itself still runs
  once per attention layer, in rank order, matching the flattened
  ring-major mesh used for the K/V all-to-all. UAA callers pass the
  already-resolved ``k_splits``.

  :param comm: The Ulysses all-to-all communicator.
  :param attn_mask: Local mask shard of shape ``[B, 1, 1, S_local]``.
  :param dim_sizes: Pre-gathered per-rank lengths, or `None` under equipartition.
  :returns: Mask gathered across the Ulysses group along the last dimension.
  """
  if dist.get_world_size(comm.group) <= 1:
    return attn_mask
  if dim_sizes is None:
    dim_sizes = [attn_mask.shape[-1]] * dist.get_world_size(comm.group)
  return comm.all_gather_tensor_dim(attn_mask, dim=-1, dim_sizes=dim_sizes)


@torch.compiler.disable
def _gather_size_for_head_chunk(seq_local: int, group: dist.ProcessGroup) -> list[int]:
  """Gather per-rank local sequence lengths outside the traced graph.

  ``_gather_size`` runs a real all-gather and reads host scalars, so it cannot be traced; other
  callers wrap it the same way (see ``context_parallel._all_gather_anything``).

  :param seq_local: Local sequence length owned by the current rank.
  :param group: Ulysses process group.
  :returns: Per-rank local sequence lengths in rank order.
  """
  return _gather_size(seq_local, group)


@torch.compiler.disable
def _resolve_head_chunk_uaa_sizes(
  _cp_config: "_ContextParallelConfig",
  seq_local: int,
  group: dist.ProcessGroup,
) -> list[int]:
  """Resolve per-rank UAA sequence lengths, reusing the lockstep slot cache when active."""
  uaa_cache = getattr(_cp_config, "_uaa_cache", None)
  uaa_slot = getattr(_cp_config, "_uaa_slot", None)
  if uaa_cache is None or uaa_cache[0] is None or uaa_slot is None:
    return _gather_size_for_head_chunk(seq_local, group)
  slot_cache = uaa_cache[1]
  if uaa_slot not in slot_cache:
    sizes = _gather_size_for_head_chunk(seq_local, group)
    slot_cache[uaa_slot] = (sizes, sizes, sizes)
  return slot_cache[uaa_slot][0]


@torch.compiler.disable
def _validate_head_chunk_schedule(
  group: dist.ProcessGroup,
  device: torch.device,
  batch: int,
  local_seq,
  num_global_heads: int,
  head_dim: int,
  dtype: torch.dtype,
  forward_op_name: str,
  world_size: int,
  head_groups: int,
  quant: dict,
  reject_cudagraphs: bool,
) -> None:
  """Cross-check the A2A schedule of one Ulysses group against every peer.

  Validation is memoized per process group, rather than per shape: rank-dependent shapes must not
  make one rank skip a collective that another rank enters. Later calls retain the standard Ulysses
  requirement that all ranks execute identical shapes and collective schedules.

  Host-side validation only, so it stays out of the compiled graph: the object gather and the device
  queries touch opaque members that Dynamo cannot model. Callers decide whether to enter it through
  ``_needs_head_chunk_schedule_validation``, so a compiled run prunes the call once its group has
  been validated.

  :param group: Ulysses process group.
  :param device: Device that runs the attention kernel.
  :param batch: Batch size of the attention input.
  :param local_seq: Local sequence length, or the per-rank size tuple when uneven.
  :param num_global_heads: Head count before the head split.
  :param head_dim: Attention head dimension.
  :param dtype: Q/K/V dtype.
  :param forward_op_name: Regular backend op name.
  :param world_size: Ulysses degree.
  :param head_groups: Resolved head-group count.
  :param quant: Normalized communication quantization settings.
  :param reject_cudagraphs: Whether the caller is tracing with CUDA Graphs enabled.
  """
  _ensure_ordered_collective_effects()
  # A captured stream executes compiled artifacts, not Python, so the eager guard in ``forward``
  # cannot fire under CUDA Graphs. Check this before the per-group memoization early return so an
  # earlier eager forward (for example, an uncompiled token_refiner or warmup step) cannot bypass
  # the compile-time guard.
  if reject_cudagraphs:
    raise RuntimeError("ulysses_head_chunk does not support CUDA Graph capture; "
                       "disable torch._inductor.config.triton.cudagraphs "
                       "(torch.compile(mode='reduce-overhead') enables it).")
  if group.group_name in _validated_groups:
    return
  schedule = (
    group.group_name,
    torch.cuda.get_device_name(device),
    torch.cuda.get_device_properties(device).multi_processor_count,
    batch,
    local_seq,
    num_global_heads,
    head_dim,
    str(dtype),
    forward_op_name,
    world_size,
    head_groups,
    quant.get("bits", 0),
    quant.get("quant_type", ""),
    quant.get("quantize_k", True),
  )
  gathered: list = [None] * dist.get_world_size(group)
  dist.all_gather_object(gathered, schedule, group=group)
  if any(entry != schedule for entry in gathered):
    raise RuntimeError(
      "ulysses_head_chunk requires every rank of the Ulysses group to resolve the same head-group "
      f"schedule, but rank {dist.get_rank(group)} resolved {schedule} while the group resolved "
      f"{gathered}. Ranks that disagree on device, streaming-multiprocessor count, batch size, "
      "local sequence length, head count, backend, or Ulysses degree cannot share the head-chunk "
      "all-to-all counts.")
  _validated_groups.add(group.group_name)
  global _head_chunk_schedule_validated
  _head_chunk_schedule_validated = True


def _needs_head_chunk_schedule_validation(group: dist.ProcessGroup) -> bool:
  """Whether this group still owes its one-shot cross-rank schedule check.

  Reading ``group.group_name`` on the traced path is a graph break, so a compiled run can only
  consult the module-level flag, which Dynamo treats as a constant and prunes after the first
  forward. Entering the disabled wrapper unconditionally instead costs ~2% end to end, because every
  forward then breaks the graph. Eager runs pay no such cost and keep the exact per-group test. The
  remaining gap is a *second* Ulysses group created after a compiled run has validated the first
  one: that group is not re-checked.

  :param group: Ulysses process group.
  :returns: True when this group still needs its cross-rank schedule check.
  """
  if not torch.compiler.is_compiling():
    return group.group_name not in _validated_groups
  return not _head_chunk_schedule_validated


def _validate_head_chunk_attention_options(
  attn_mask: Optional[torch.Tensor],
  dropout_p: float,
  is_causal: bool,
  enable_gqa: bool,
  return_lse: bool,
  cp_gqa_strategy: Optional[str],
) -> None:
  """Reject attention options that the head-chunk communication path cannot honor.

  :param attn_mask: Mask tensor; must be ``None``.
  :param dropout_p: Dropout probability; must be ``0.0``.
  :param is_causal: Causal flag; must be ``False``.
  :param enable_gqa: GQA flag; must be ``False``.
  :param return_lse: LSE flag; must be ``False``.
  :param cp_gqa_strategy: CP GQA strategy name; must be ``None``.
  """
  if attn_mask is not None:
    raise ValueError("ulysses_head_chunk does not support attn_mask; it runs dense full attention.")
  if is_causal:
    raise ValueError("ulysses_head_chunk does not support causal attention.")
  if dropout_p != 0.0:
    raise ValueError("ulysses_head_chunk does not support dropout.")
  if return_lse:
    raise ValueError("ulysses_head_chunk does not support return_lse.")
  if enable_gqa:
    raise ValueError("ulysses_head_chunk only supports dense MHA with one KV head per query head.")
  if cp_gqa_strategy is not None:
    raise ValueError("ulysses_head_chunk does not support CP GQA strategies.")


def _validate_head_chunk_qkv(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  world_size: int,
) -> tuple[int, int, int, int]:
  """Validate the generic communication contract of Q/K/V.

  :param query: Query tensor shaped ``(B,S_LOCAL,H_GLOBAL,D)``.
  :param key: Key tensor with the same shape as ``query``.
  :param value: Value tensor with the same shape as ``query``.
  :param world_size: Ulysses degree.
  :returns: Tuple ``(batch,seq_local,num_global_heads,head_dim)``.
  """
  if query.dim() != 4:
    raise ValueError("ulysses_head_chunk expects Q/K/V shaped (B,S_LOCAL,H_GLOBAL,D), got "
                     f"{tuple(query.shape)}.")
  if key.shape != query.shape or value.shape != query.shape:
    raise ValueError("ulysses_head_chunk requires dense MHA, so Q/K/V must share one shape; got "
                     f"{tuple(query.shape)}, {tuple(key.shape)} and {tuple(value.shape)}.")
  if query.dtype != key.dtype or query.dtype != value.dtype:
    raise ValueError("ulysses_head_chunk requires Q/K/V to share one dtype.")
  if query.device != key.device or query.device != value.device:
    raise ValueError("ulysses_head_chunk requires Q/K/V to share one device.")
  if query.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError(f"ulysses_head_chunk requires fp16 or bf16 inputs, got {query.dtype}.")
  if query.device.type != "cuda":
    raise ValueError(f"ulysses_head_chunk requires CUDA tensors, got device {query.device.type}.")
  batch, seq_local, num_global_heads, head_dim = query.shape
  if min(batch, seq_local, num_global_heads, head_dim) <= 0:
    raise ValueError("ulysses_head_chunk requires positive B, S_LOCAL, H_GLOBAL and D.")
  if num_global_heads % world_size != 0:
    raise ValueError(
      f"ulysses_head_chunk requires H_GLOBAL ({num_global_heads}) to be divisible by the "
      f"Ulysses degree ({world_size}).")
  return batch, seq_local, num_global_heads, head_dim


def _validate_head_chunk_quantized_dtype(
  _cp_config: "_ContextParallelConfig",
  query: torch.Tensor,
) -> dict:
  """Reject non-bf16 Q/K/V when head-chunk quantized communication is configured."""
  quant = normalize_quant_communicate_kwargs(getattr(_cp_config, "quant_communicate_kwargs", {}))
  if quant.get("bits", 0) in (4, 6, 8) and query.dtype is not torch.bfloat16:
    raise ValueError("ulysses_head_chunk quantized communication requires bf16 Q/K/V, got "
                     f"{query.dtype}; the FP4/FP6/FP8 communication quantizer only accepts bf16.")
  return quant


class UlyssesAttentionHeadChunk(torch.autograd.Function):
  """Generalize Async Ulysses with Head Chunk using ordinary attention backends.

  Unlike model-specific async Ulysses QKV-overlap patches, this template needs no per-model
  planner or method-wrapper adaptation beyond the standard Ulysses contract, and it is mutually
  exclusive with ``ulysses_async``. On PRO 5000, FFPA CP4 remains the recommended combination for
  the measured FLUX workloads; native CP2 auto/G3 also has a small shape-specific benefit.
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
      raise ValueError("Context parallel config must be provided for Ulysses head-chunk attention.")
    # Eager-only guard: `is_current_stream_capturing` is a host query Dynamo cannot trace, and a
    # captured stream runs compiled artifacts rather than this Python, so the check could not fire at
    # capture time anyway. Compiled runs are rejected up front by the disabled schedule check below.
    if not torch.compiler.is_compiling() and torch.cuda.is_available(
    ) and torch.cuda.is_current_stream_capturing():
      raise RuntimeError("ulysses_head_chunk does not support CUDA Graph capture.")
    ctx.forward_op = forward_op
    ctx.backward_op = backward_op
    ctx._cp_config = _cp_config
    uneven = bool(getattr(_cp_config, "ulysses_anything", False))
    requested_groups = int(getattr(_cp_config, "ulysses_head_chunk_groups", 0) or 0)
    quant = _validate_head_chunk_quantized_dtype(_cp_config, query)
    ulysses_degree = int(getattr(_cp_config, "ulysses_degree", 1) or 1)
    if (uneven and requested_groups in (0, 1) and query.dim() == 4 and ulysses_degree > 1
        and query.shape[2] % ulysses_degree != 0):
      return UlyssesAttention.forward(ctx, query, key, value, attn_mask, dropout_p, is_causal,
                                      scale, enable_gqa, return_lse, cp_gqa_strategy, forward_op,
                                      backward_op, _cp_config)
    _validate_head_chunk_attention_options(attn_mask, dropout_p, is_causal, enable_gqa, return_lse,
                                           cp_gqa_strategy)
    group = _ulysses_process_group(_cp_config)
    world_size = dist.get_world_size(group)
    batch, seq_local, num_global_heads, head_dim = _validate_head_chunk_qkv(
      query, key, value, world_size)
    num_local_heads = num_global_heads // world_size
    sizes = None
    # An explicit single group is the standard Ulysses protocol, so resolve it without querying the
    # device or gathering sizes: on the traced path that query and the all-gather are pure overhead
    # for a run that never chunks.
    if requested_groups == 1:
      head_groups = 1
    else:
      sizes = _resolve_head_chunk_uaa_sizes(_cp_config, seq_local, group) if uneven else None
      schedule_seq = sum(sizes) // world_size if sizes else seq_local
      head_groups = _resolve_head_chunk_groups(
        requested_groups,
        num_local_heads=num_local_heads,
        seq_local=schedule_seq,
        world_size=world_size,
        device=query.device,
        batch=batch,
        forward_op_name=getattr(forward_op, "__name__", None) or repr(forward_op),
      )
    # Before the G1 delegation below: a rank that resolves G1 issues the standard exchange while a
    # peer that resolves G>1 issues chunked exchanges plus this gather, which would deadlock instead
    # of reporting the disagreement.
    reject_cudagraphs = torch.compiler.is_compiling() and torch._inductor.config.triton.cudagraphs
    if reject_cudagraphs or _needs_head_chunk_schedule_validation(group):
      _validate_head_chunk_schedule(group, query.device, batch,
                                    tuple(sizes) if sizes else seq_local, num_global_heads,
                                    head_dim, query.dtype,
                                    getattr(forward_op, "__name__", None) or repr(forward_op),
                                    world_size, head_groups, quant, reject_cudagraphs)
    if head_groups == 1:
      # One group is a single full-head exchange, i.e. exactly the standard Ulysses protocol. Reuse it
      # instead of paying the pack/unpack of the chunked path for no chunking benefit.
      return UlyssesAttention.forward(
        ctx,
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
        backward_op,
        _cp_config,
      )
    ctx._ulysses_head_chunk_active = True
    comm = _All2AllHeadChunkComm(_cp_config, head_groups=head_groups, sizes=sizes)
    qkv_handles = comm.send_qkv(query, key, value)
    for chunk_id, qkv_handle in enumerate(qkv_handles):
      query_chunk, key_chunk, value_chunk = qkv_handle.wait()
      out = forward_op(
        ctx,
        query_chunk,
        key_chunk,
        value_chunk,
        None,
        0.0,
        False,
        scale,
        False,
        False,
        _save_ctx=False,
        _cp_config=_cp_config,
      )
      comm.send_o(chunk_id, out)
    return comm.wait_o()

  @staticmethod
  def backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_out: torch.Tensor,
    *args,
  ):
    raise NotImplementedError(
      "Backward pass for Ulysses head-chunk attention in cache-dit is not implemented yet.")
