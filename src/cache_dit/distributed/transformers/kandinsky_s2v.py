"""Kandinsky S2V 1.0 transformer distributed parallelism planners (CP + TP).

`KandinskyS2VTransformer3DModel` denoises one packed visual sequence `[memory | ref | noisy]`
(FramePack memory and the reference frame are clean tokens, the noisy tail is the chunk being
denoised) through `visual_transformer_blocks`. Each block owns three attentions built from one class:

* `self_attention` over the whole packed sequence,
* `cross_attention` to the text tokens,
* `cross_attention_v2a` (only in `audio_inject_layers`): the noisy tail attends **frame by frame**
  to the speech tokens of its own latent frame. The block slices that tail off with
  `visual_embed[-num_visual_tokens:]` and the processor reshapes it to `(frames, tokens_per_frame)`.

That shape drives both planners:

* CP shards the packed visual sequence. Only the visual self-attention is distributed (Ulysses);
  the text cross-attention keeps its complete text KV and runs locally, and so do the text and audio
  towers, whose inputs are replicated. The frame-aligned speech attention cannot run on a local shard
  as is, see `_frame_aligned_audio_attention`.
* TP shards every attention and FFN of the visual, text and audio blocks on one column grid.
"""

import functools
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from diffusers.models.transformers.transformer_kandinsky_s2v import (
  KandinskyS2VAttnProcessor,
  KandinskyS2VTransformer3DModel,
  apply_rotary,
)
from torch.distributed import DeviceMesh
from torch.distributed._tensor import Replicate
from torch.distributed.tensor.parallel import (
  ColwiseParallel,
  ParallelStyle,
  RowwiseParallel,
)

from ...attention import _dispatch_attention_fn
from ...logger import init_logger
from ..config import ParallelismConfig
from ..context_parallel import (
  _ContextParallelInput,
  _ContextParallelModelPlan,
  _ContextParallelOutput,
)
from ..tensor_parallel import parallelize_module
from ..utils import shard_div_attr
from .register import (
  ContextParallelismPlanner,
  ContextParallelismPlannerRegister,
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)

logger = init_logger(__name__)

# Upstream `__call__` captured before the class-level CP patch is installed. Unarmed processors hand
# control back to it, so a cp-free run stays byte-identical to upstream.
_CP_PATCH_ORIGINALS: dict = {}
_ATTN_PROCESSOR_PATCHED = False

# Module attributes the planner sets so the attention patch can tell the attention roles apart.
_SELF_DISTRIBUTED_ATTR = "_cp_self_distributed"
_NUM_VISUAL_TOKENS_ATTR = "_cp_num_visual_tokens"


def _cp_is_armed(processor) -> bool:
  """Whether `processor` was armed by the CP runtime with a multi-rank `_cp_config`.

  :param processor: Attention processor instance.
  :returns: True when context parallelism is active on more than one rank.
  """
  cp_config = getattr(processor, "_cp_config", None)
  return cp_config is not None and cp_config._world_size > 1


def _project(attn, hidden_states: torch.Tensor, cond: torch.Tensor):
  """Q/K/V projections and QK-norm, as in `KandinskyS2VAttnProcessor.__call__`.

  :param attn: The `KandinskyS2VAttention` module.
  :param hidden_states: Query tokens `(S_q, C)`.
  :param cond: Key/value tokens `(S_kv, C)`.
  :returns: `(query, key, value)`, each `(S, heads, head_dim)`.
  """
  query = attn.to_query(hidden_states).reshape(*hidden_states.shape[:-1], attn.num_heads, -1)
  key = attn.to_key(cond).reshape(*cond.shape[:-1], attn.num_heads, -1)
  value = attn.to_value(cond).reshape(*cond.shape[:-1], attn.num_heads, -1)
  query = attn.query_norm(query.float()).type_as(query)
  key = attn.key_norm(key.float()).type_as(key)
  return query, key, value


def _distributed_self_attention(
  processor: KandinskyS2VAttnProcessor,
  attn,
  hidden_states: torch.Tensor,
  rotary_emb: Optional[torch.Tensor],
) -> torch.Tensor:
  """Visual self-attention over the sharded packed sequence (Ulysses through the dispatcher).

  :param processor: The armed processor.
  :param attn: The `KandinskyS2VAttention` module.
  :param hidden_states: Local shard of the packed visual sequence `(S_local, C)`.
  :param rotary_emb: Local shard of the visual rope table.
  :returns: The attention output of the local shard.
  """
  query, key, value = _project(attn, hidden_states, hidden_states)
  if rotary_emb is not None:
    query = apply_rotary(query, rotary_emb).type_as(query)
    key = apply_rotary(key, rotary_emb).type_as(key)
  out = _dispatch_attention_fn(
    query.unsqueeze(0),
    key.unsqueeze(0),
    value.unsqueeze(0),
    backend=processor._attention_backend,
    parallel_config=processor._cp_config,
  ).squeeze(0)
  return attn.out_layer(out.flatten(-2, -1))


def _frame_aligned_audio_attention(
  processor: KandinskyS2VAttnProcessor,
  attn,
  hidden_states: torch.Tensor,
  encoder_hidden_states: torch.Tensor,
  kv_index: torch.Tensor,
  kv_mask: torch.Tensor,
) -> torch.Tensor:
  """Frame-aligned speech cross-attention of one local shard of the packed sequence.

  The block hands over `visual_embed[-num_visual_tokens:]` of its **local** shard. The noisy tail is
  at least as long as a shard (checked below), so that slice is the whole shard, and the block adds
  the returned tensor to every local token. This function therefore returns exact zeros for the
  clean (memory / reference) tokens of the shard and, for its noisy tokens, the upstream per-frame
  attention: the shard is padded with zero queries to whole latent frames, the frames it covers are
  attended against their own speech tokens with the upstream `(frames, tokens_per_frame)` layout,
  and the padding is dropped again. Rows of an attention are independent, so the padding does not
  change the real rows. The speech KV is replicated, so no communication is needed.

  :param processor: The armed processor.
  :param attn: The `cross_attention_v2a` module.
  :param hidden_states: Normalized local shard `(S_local, C)`.
  :param encoder_hidden_states: Speech tokens `(S_audio, C)`, replicated.
  :param kv_index: Speech-token index of every latent frame `(frames, max_len)`.
  :param kv_mask: Mask of the real speech tokens `(frames, max_len)`.
  :returns: The residual to add to the local shard.
  """
  num_visual_tokens = getattr(attn, _NUM_VISUAL_TOKENS_ATTR, None)
  if num_visual_tokens is None:
    raise RuntimeError("Kandinsky S2V speech cross-attention ran under CP without the number of "
                       "noisy tokens; the planner's block pre-hook did not run.")
  cp_config = processor._cp_config
  group = cp_config._flattened_mesh.get_group()
  rank, world_size = dist.get_rank(group), dist.get_world_size(group)

  local_len = hidden_states.shape[0]
  if local_len > num_visual_tokens:
    raise ValueError(
      f"Kandinsky S2V CP needs every shard ({local_len} tokens) to be at most as long "
      f"as the noisy chunk ({num_visual_tokens} tokens); use fewer CP ranks.")
  num_frames = kv_index.shape[0]
  tokens_per_frame = num_visual_tokens // num_frames
  num_clean = local_len * world_size - num_visual_tokens

  # Noisy-token range [q0, q1) held by this shard, and the local row it starts at.
  start = max(rank * local_len, num_clean)
  q0, q1 = start - num_clean, (rank + 1) * local_len - num_clean
  first_row = start - rank * local_len
  out = hidden_states.new_zeros(local_len, hidden_states.shape[-1])
  if q1 <= q0:
    return out

  f0, f1 = q0 // tokens_per_frame, -(-q1 // tokens_per_frame)
  pad_front, pad_back = q0 - f0 * tokens_per_frame, f1 * tokens_per_frame - q1
  query, key, value = _project(attn, hidden_states[first_row:], encoder_hidden_states)
  query = torch.nn.functional.pad(query, (0, 0, 0, 0, pad_front, pad_back))
  query = query.reshape(f1 - f0, tokens_per_frame, *query.shape[1:])
  index = kv_index[f0:f1]
  attn_out = _dispatch_attention_fn(
    query,
    key[index],
    value[index],
    attn_mask=kv_mask[f0:f1, None, None, :],
    backend=processor._attention_backend,
    parallel_config=None,
  ).flatten(0, 1)
  attn_out = attn_out[pad_front:pad_front + (q1 - q0)]
  out[first_row:] = attn.out_layer(attn_out.flatten(-2, -1))
  return out


@functools.wraps(KandinskyS2VAttnProcessor.__call__)
def __patch__KandinskyS2VAttnProcessor__call__(
  self: KandinskyS2VAttnProcessor,
  attn,
  hidden_states: torch.Tensor,
  encoder_hidden_states: Optional[torch.Tensor] = None,
  rotary_emb: Optional[torch.Tensor] = None,
  kv_index: Optional[torch.Tensor] = None,
  kv_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
  original = _CP_PATCH_ORIGINALS[KandinskyS2VAttnProcessor]
  if not _cp_is_armed(self):
    return original(self, attn, hidden_states, encoder_hidden_states, rotary_emb, kv_index, kv_mask)
  if getattr(attn, _SELF_DISTRIBUTED_ATTR, False):
    return _distributed_self_attention(self, attn, hidden_states, rotary_emb)
  if kv_index is not None:
    return _frame_aligned_audio_attention(self, attn, hidden_states, encoder_hidden_states,
                                          kv_index, kv_mask)
  # The CP runtime arms every attention, including the text and audio towers that run outside the
  # block loop on replicated inputs, and the visual->text cross-attention whose KV is complete.
  # They are exact locally, so they run upstream without the armed config.
  saved_parallel_config = self._parallel_config
  self._parallel_config = None
  try:
    return original(self, attn, hidden_states, encoder_hidden_states, rotary_emb, kv_index, kv_mask)
  finally:
    self._parallel_config = saved_parallel_config


def _install_cp_processor_patches() -> None:
  """Install the CP-aware attention processor patch once per process."""
  global _ATTN_PROCESSOR_PATCHED
  if _ATTN_PROCESSOR_PATCHED:
    return
  _CP_PATCH_ORIGINALS[KandinskyS2VAttnProcessor] = KandinskyS2VAttnProcessor.__call__
  KandinskyS2VAttnProcessor.__call__ = __patch__KandinskyS2VAttnProcessor__call__
  _ATTN_PROCESSOR_PATCHED = True


def _record_num_visual_tokens(block, args, kwargs) -> None:
  """Block pre-hook: hand `num_visual_tokens` (a plain int the CP hooks pass through) to the
  block's speech cross-attention."""
  num_visual_tokens = kwargs["num_visual_tokens"] if "num_visual_tokens" in kwargs else args[6]
  setattr(block.cross_attention_v2a, _NUM_VISUAL_TOKENS_ATTR, num_visual_tokens)


def _check_packed_length(ulysses_size: int):
  """Build a block-0 pre-hook that rejects a packed sequence the Ulysses ranks cannot split evenly.

  Torch pre-hooks run before the CP split hook, so this one sees the full `[memory | ref | noisy]`
  sequence, whose length depends on the resolution and the FramePack buckets.

  :param ulysses_size: Number of CP ranks.
  :returns: The pre-hook.
  """

  def hook(block, args, kwargs) -> None:
    visual_embed = kwargs["visual_embed"] if "visual_embed" in kwargs else args[0]
    length = visual_embed.shape[0]
    if length % ulysses_size != 0:
      raise ValueError(
        f"Kandinsky S2V CP: the packed visual sequence has {length} tokens, which ulysses_size="
        f"{ulysses_size} cannot split evenly. The length follows from height/width, so pick a "
        f"resolution where it divides (512x512, 512x768, 768x512 and 720x1280 do for 2/4/8 ranks), "
        f"or run without CP / with `--parallel-config tp=N`.")

  return hook


def _mark_attention_roles(transformer: KandinskyS2VTransformer3DModel) -> None:
  """Tag the distributed attention of every visual block and wire the speech attention.

  :param transformer: Kandinsky S2V transformer being parallelized.
  """
  for block in transformer.visual_transformer_blocks:
    setattr(block.self_attention, _SELF_DISTRIBUTED_ATTR, True)
    if block.enable_audio and getattr(block, "_cp_num_visual_tokens_hook", None) is None:
      block._cp_num_visual_tokens_hook = block.register_forward_pre_hook(_record_num_visual_tokens,
                                                                         with_kwargs=True)


@ContextParallelismPlannerRegister.register("KandinskyS2VTransformer3DModel")
class KandinskyS2VContextParallelismPlanner(ContextParallelismPlanner):
  r"""Hook-based context parallelism for Kandinsky S2V (Ulysses).

  The packed visual sequence is 2-D (`(S, C)`, no batch axis):

  * `visual_transformer_blocks.0` splits `visual_embed` once, after `forward` has packed memory,
    reference and noisy tokens (the 4-D latent grids feed the rope builder and cannot be split at
    the root).
  * every block splits its own copy of `rope` (`(S, 1, head_dim // 2, 2, 2)`) and of
    `time_embed_idx` (`(S,)`, which picks the `t = 0` or `t` modulation row per token); `forward`
    builds both once and passes them to every block.
  * the **last** block's output is gathered: `forward` slices the noisy tail off the full sequence
    right after the loop, so the gather has to happen before that and a block-output hook is the
    only module boundary available.

  Because the gather sits on the last block, **CP with caching requires `Bn_compute_blocks >= 1`**
  (the planner advertises it through `_cp_requires_min_bn_blocks`).

  Ring attention and `ulysses_anything=true` are rejected: the frame-aligned speech attention
  derives the shard offsets from the plain Ulysses equipartition.
  """

  def _apply(
    self,
    transformer: Optional[torch.nn.Module | KandinskyS2VTransformer3DModel] = None,
    parallelism_config: Optional[ParallelismConfig] = None,
    **kwargs,
  ) -> _ContextParallelModelPlan:
    assert transformer is not None, "Transformer must be provided."
    assert parallelism_config is not None, "ParallelismConfig must be provided."
    if parallelism_config.ring_size is not None and parallelism_config.ring_size > 1:
      raise NotImplementedError(
        "Kandinsky S2V Context Parallelism does not support Ring attention: the frame-aligned "
        "speech attention assumes the plain Ulysses equipartition. Use `--parallel-config "
        "ulysses=N`.")
    if parallelism_config.ulysses_anything:
      raise NotImplementedError(
        "Kandinsky S2V Context Parallelism does not support `ulysses_anything=true`: the "
        "frame-aligned speech attention assumes equally sized shards.")

    ulysses_size = parallelism_config.ulysses_size or 1
    tp_size = parallelism_config.tp_size or 1
    heads = transformer.config.model_dim // sum(transformer.config.axes_dims)
    if ulysses_size > 1 and (heads // tp_size) % ulysses_size != 0:
      raise ValueError(
        f"Kandinsky S2V has {heads} attention heads, i.e. {heads // tp_size} per rank after "
        f"tp_size={tp_size}, which is not divisible by ulysses_size={ulysses_size}.")

    blocks = transformer.visual_transformer_blocks
    last_index = len(blocks) - 1
    if last_index < 1:
      raise ValueError("Kandinsky S2V Context Parallelism needs at least two visual blocks: the "
                       "sequence is split at block 0 and gathered on the last block's output.")

    _install_cp_processor_patches()
    _mark_attention_roles(transformer)
    first_block = blocks[0]
    if getattr(first_block, "_cp_packed_length_hook", None) is not None:
      first_block._cp_packed_length_hook.remove()
    first_block._cp_packed_length_hook = first_block.register_forward_pre_hook(
      _check_packed_length(ulysses_size), with_kwargs=True)
    # The gather lives on the last block, which the cached path only executes inside the Bn group.
    transformer._cp_requires_min_bn_blocks = 1

    _cp_plan: _ContextParallelModelPlan = {
      # Must stay first on block 0: the cached path replays this hook to re-derive the residual.
      "visual_transformer_blocks.0": {
        "visual_embed": _ContextParallelInput(split_dim=0, expected_dims=2),
      },
      "visual_transformer_blocks.*": {
        "rope": _ContextParallelInput(split_dim=0, expected_dims=5),
        "time_embed_idx": _ContextParallelInput(split_dim=0, expected_dims=1),
      },
      f"visual_transformer_blocks.{last_index}":
      _ContextParallelOutput(gather_dim=0, expected_dims=2),
    }
    logger.debug(f"Generated Kandinsky S2V CP plan: {_cp_plan}")
    return _cp_plan


@TensorParallelismPlannerRegister.register("KandinskyS2VTransformer3DModel")
class KandinskyS2VTensorParallelismPlanner(TensorParallelismPlanner):
  r"""Tensor-parallel planner for Kandinsky S2V.

  Every attention is a `KandinskyS2VAttention` with `to_query` / `to_key` / `to_value` /
  `out_layer` and a per-head QK RMSNorm, so the columns are sharded on one head grid and
  `num_heads` follows the shard (the processor reshapes with it). The speech cross-attention projects
  the replicated speech tokens with the same `ColwiseParallel`, so query head *i* keeps pairing with
  KV head *i*. The FFNs are plain GELU MLPs (`in_layer` column, `out_layer` row). Every modulation
  shards its weight but keeps a replicated output, because the blocks `chunk` it. Embeddings, time
  embeddings, norms and the output head stay replicated.
  """

  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    transformer, layer_plans = self.parallelize_transformer(
      transformer=transformer,
      tp_mesh=tp_mesh,
    )
    return transformer, layer_plans

  def parallelize_transformer(
    self,
    transformer: KandinskyS2VTransformer3DModel,
    tp_mesh: DeviceMesh,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    tp_size = tp_mesh.size()
    layer_plans: List[Dict[str, ParallelStyle]] = []

    stacks = (
      ("text_transformer_blocks", "text_modulation"),
      ("audio_transformer_blocks", None),
      ("visual_transformer_blocks", "visual_modulation"),
    )
    for stack_name, modulation in stacks:
      for block in getattr(transformer, stack_name):
        attentions = ["self_attention"]
        if stack_name == "visual_transformer_blocks":
          attentions.append("cross_attention")
          if block.enable_audio:
            attentions.append("cross_attention_v2a")
        layer_plan: Dict[str, ParallelStyle] = {}
        for name in attentions:
          shard_div_attr(getattr(block, name), "num_heads", tp_size, context=f"{stack_name}.{name}")
          layer_plan.update({
            f"{name}.to_query": ColwiseParallel(),
            f"{name}.to_key": ColwiseParallel(),
            f"{name}.to_value": ColwiseParallel(),
            f"{name}.out_layer": RowwiseParallel(),
          })
        layer_plan["feed_forward.in_layer"] = ColwiseParallel()
        layer_plan["feed_forward.out_layer"] = RowwiseParallel()
        if modulation is not None:
          layer_plan[f"{modulation}.out_layer"] = ColwiseParallel(output_layouts=Replicate())
        parallelize_module(module=block, device_mesh=tp_mesh, parallelize_plan=layer_plan)
        layer_plans.append(layer_plan)
    return transformer, layer_plans
