"""Generalize Async Ulysses with Head Chunk using ordinary attention backends."""

from typing import Optional

import torch
import torch.distributed as dist

from ..communicate.head_chunk import _All2AllHeadChunkComm, _MAX_HEAD_GROUPS
from .config import _ContextParallelConfig

__all__ = [
  "UlyssesAttentionA2A",
]

_QUERY_TILE = 128
_FFPA_FORWARD_OP_NAME = "_ffpa_attention_forward_op"
_validated_groups: set[dist.ProcessGroup] = set()


def _ceil_div(value: int, divisor: int) -> int:
  """Return ``value / divisor`` rounded up."""
  return -(-value // divisor)


def _ulysses_process_group(_cp_config: "_ContextParallelConfig") -> dist.ProcessGroup:
  """Resolve the Ulysses process group that carries the head-chunk all-to-all.

  :param _cp_config: Runtime context parallel config.
  :returns: Process group of the Ulysses mesh.
  """
  if _cp_config is None or _cp_config._ulysses_mesh is None:
    raise ValueError("ulysses_a2a requires a context parallel config with an initialized "
                     "Ulysses mesh.")
  return _cp_config._ulysses_mesh.get_group()


def _auto_a2a_head_groups(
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


def _resolve_a2a_head_groups(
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
  :param forward_op_name: Regular backend op name; on PRO 5000 with B1, CP4 and more than 4096
    global tokens, non-FFPA auto scheduling conservatively selects G1.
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
  # PRO 5000 measurements show that non-FFPA B1 pipelines stop paying back chunking overhead above
  # 4096 global tokens at CP4. Other devices and batch sizes retain the generic SM-wave heuristic.
  properties = torch.cuda.get_device_properties(device)
  if (forward_op_name is not None and forward_op_name != _FFPA_FORWARD_OP_NAME and batch == 1
      and world_size == 4 and world_size * seq_local > 4096 and "RTX PRO 5000" in properties.name):
    return 1
  return _auto_a2a_head_groups(
    num_local_heads=num_local_heads,
    seq_local=seq_local,
    world_size=world_size,
    sm_count=properties.multi_processor_count,
    batch=batch,
  )


def _check_a2a_schedule(schedule: tuple, group: dist.ProcessGroup) -> None:
  """Cross-check the first A2A schedule against every peer of a Ulysses group.

  Validation is memoized per process group, rather than per shape: rank-dependent shapes must not
  make one rank skip a collective that another rank enters. Later calls retain the standard Ulysses
  requirement that all ranks execute identical shapes and collective schedules.

  :param schedule: Schedule identity of the current forward call.
  :param group: Ulysses process group.
  """
  if group in _validated_groups:
    return
  gathered: list = [None] * dist.get_world_size(group)
  dist.all_gather_object(gathered, schedule, group=group)
  if any(entry != schedule for entry in gathered):
    raise RuntimeError(
      "ulysses_a2a requires every rank of the Ulysses group to resolve the same head-group "
      f"schedule, but rank {dist.get_rank(group)} resolved {schedule} while the group resolved "
      f"{gathered}. Ranks that disagree on device, streaming-multiprocessor count, batch size, "
      "local sequence length, head count, backend, or Ulysses degree cannot share the head-chunk "
      "all-to-all counts.")
  _validated_groups.add(group)


def _validate_a2a_attention_options(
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
    raise ValueError("ulysses_a2a does not support attn_mask; it runs dense full attention.")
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
  """Validate the generic communication contract of Q/K/V.

  :param query: Query tensor shaped ``(B,S_LOCAL,H_GLOBAL,D)``.
  :param key: Key tensor with the same shape as ``query``.
  :param value: Value tensor with the same shape as ``query``.
  :param world_size: Ulysses degree.
  :returns: Tuple ``(batch,seq_local,num_global_heads,head_dim)``.
  """
  if query.dim() != 4:
    raise ValueError("ulysses_a2a expects Q/K/V shaped (B,S_LOCAL,H_GLOBAL,D), got "
                     f"{tuple(query.shape)}.")
  if key.shape != query.shape or value.shape != query.shape:
    raise ValueError("ulysses_a2a requires dense MHA, so Q/K/V must share one shape; got "
                     f"{tuple(query.shape)}, {tuple(key.shape)} and {tuple(value.shape)}.")
  if query.dtype != key.dtype or query.dtype != value.dtype:
    raise ValueError("ulysses_a2a requires Q/K/V to share one dtype.")
  if query.device != key.device or query.device != value.device:
    raise ValueError("ulysses_a2a requires Q/K/V to share one device.")
  if query.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError(f"ulysses_a2a requires fp16 or bf16 inputs, got {query.dtype}.")
  if query.device.type != "cuda":
    raise ValueError(f"ulysses_a2a requires CUDA tensors, got device {query.device.type}.")
  batch, seq_local, num_global_heads, head_dim = query.shape
  if min(batch, seq_local, num_global_heads, head_dim) <= 0:
    raise ValueError("ulysses_a2a requires positive B, S_LOCAL, H_GLOBAL and D.")
  if num_global_heads % world_size != 0:
    raise ValueError(f"ulysses_a2a requires H_GLOBAL ({num_global_heads}) to be divisible by the "
                     f"Ulysses degree ({world_size}).")
  return batch, seq_local, num_global_heads, head_dim


class UlyssesAttentionA2A(torch.autograd.Function):
  """Generalize Async Ulysses with Head Chunk using ordinary attention backends.

  Unlike model-specific async Ulysses QKV-overlap patches, this template needs no per-model
  planner or method-wrapper adaptation beyond the standard Ulysses contract, and it is mutually
  exclusive with ``ulysses_async``. On PRO 5000, FFPA with head chunks is the recommended
  combination for the measured FLUX workloads; it beat native SDPA, FA2, and FlashInfer there.
  """

  @staticmethod
  # Keep the host-side pipeline in one eager region; tracing the complete chunked pipeline regresses
  # end-to-end performance in the FLUX compile benchmark.
  @torch.compiler.disable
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
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
      raise RuntimeError("ulysses_a2a does not support CUDA Graph capture.")
    ctx.forward_op = forward_op
    ctx.backward_op = backward_op
    ctx._cp_config = _cp_config
    _validate_a2a_attention_options(attn_mask, dropout_p, is_causal, enable_gqa, return_lse,
                                    cp_gqa_strategy)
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
      forward_op_name=getattr(forward_op, "__name__", repr(forward_op)),
    )
    if group not in _validated_groups:
      schedule = (
        group.group_name,
        torch.cuda.get_device_name(query.device),
        torch.cuda.get_device_properties(query.device).multi_processor_count,
        batch,
        seq_local,
        num_global_heads,
        head_dim,
        str(query.dtype),
        getattr(forward_op, "__name__", repr(forward_op)),
        world_size,
        head_groups,
      )
      _check_a2a_schedule(schedule, group)

    comm = _All2AllHeadChunkComm(_cp_config, head_groups=head_groups)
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
      "Backward pass for Ulysses A2A attention in cache-dit is not implemented yet.")
