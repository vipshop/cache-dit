from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....utils import declare_repeated_blocks
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


@BlockAdapterRegister.register("SanaVideo2", owned=True)
def sana_video2_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for SANA-Video 2.0 (`SanaVideo2Pipeline` / `SanaVideo2Transformer3DModel`).

  The transformer is cache-dit's vendored copy (`cache_dit.models.pipelines.sana_video2`), so no
  diffusers type check applies. Its denoising stack is `transformer.blocks`; each block takes
  `(hidden_states, encoder_hidden_states, temb, encoder_attention_mask, rotary_emb, value_buffer,
  key_buffer, attn_proj_weight, mlp_proj_weight, cp_config)` and returns the updated group residual
  (Pattern_3).

  Three model specifics matter here:

  * The block maps "running Attention-Residual group residual" to "running group residual". The two
    depth aggregations, the running residual and the per-group flush live *inside* the block,
    because upstream performs them in the transformer's loop body, which the cached-block wrapper
    cannot replay. The shared depth buffers and the two aggregation weights are ordinary arguments,
    which the wrapper forwards unchanged to every block.
  * `has_separate_cfg=False`: CFG is folded into the batch axis (`cat([x, x])`), i.e. exactly one
    `transformer.forward()` per denoising step. The pipeline raises if a cached run is asked for
    `guidance_scale <= 1`, which would halve the step bookkeeping.
  * `Fn_compute_blocks` must be a **multiple of `attn_res_block_size`** (8 for the released
    checkpoint, which is also the DBCache default): a group is only consistent when it is cached or
    recomputed as a whole, since a skipped block leaves that group's flushed slot at the previous
    step's value. The transformer warns when the resolved cache config violates it.

  :param pipe: `SanaVideo2Pipeline` instance, or a wrapper exposing only `transformer`.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the `blocks` denoising stack.
  """
  transformer = getattr(pipe, "transformer", None)
  if transformer is None:
    raise ValueError("SANA-Video 2.0 adapter needs a pipeline with a `transformer`.")
  if not getattr(transformer, "blocks", None):
    raise ValueError("SANA-Video 2.0 transformer has no `blocks` stack.")
  return BlockAdapter(
    pipe=pipe,
    transformer=transformer,
    blocks=transformer.blocks,
    blocks_name="blocks",
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    has_separate_cfg=False,
    **kwargs,
  )


@BlockAdapterRegister.register("SanaVideo")
@BlockAdapterRegister.register("SanaImageToVideo")
def sana_video_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for SANA-Video (`SanaVideoPipeline` / `SanaImageToVideoPipeline`).

  Two prefixes are registered because the I2V pipeline class is `SanaImageToVideoPipeline`: without
  the second one it falls through to the 2D `Sana` adapter and trips its transformer assertion.

  The transformer is diffusers' `SanaVideoTransformer3DModel`; its denoising stack is
  `transformer.transformer_blocks`. Each block takes
  `(hidden_states, attention_mask, encoder_hidden_states, encoder_attention_mask, timestep, frames,
  height, width, rotary_emb)` positionally and returns a single tensor, so the cached `Pattern_3`
  wrapper binds `hidden_states` by name and replays the remaining eight arguments untouched — no
  `PatchFunctor` is needed. Everything the block consumes beyond `hidden_states` (the 6-way AdaLN
  modulation from `timestep`, the cross-attention context, the full RoPE table) is computed once per
  step outside the loop, which is what makes block-level caching valid here.

  `has_separate_cfg=False`: both pipelines fold CFG into the batch axis (`torch.cat([latents] * 2)`)
  and run exactly one `transformer.forward()` per denoising step, with or without guidance.

  The registration name must stay **after** `SanaVideo2` (SANA-Video 2.0 shares the `SanaVideo`
  prefix) and **before** `Sana`, because adapter lookup is a first-hit `startswith` over the
  registry: `SanaVideo2*` would otherwise be captured here and `SanaVideo*` by `Sana`.

  :param pipe: SANA-Video pipeline, or a wrapper exposing only `transformer`.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the `transformer_blocks` denoising stack.
  """

  from diffusers import SanaVideoTransformer3DModel

  _relaxed_assert(pipe.transformer, SanaVideoTransformer3DModel)
  # diffusers declares `_repeated_blocks = []` for SANA-Video, so regional quantization and
  # `compile_repeated_blocks()` would otherwise widen to the whole module.
  declare_repeated_blocks(pipe.transformer)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    has_separate_cfg=False,
    **kwargs,
  )


# NOTE: `SanaWMTransformer3DModel` and `SanaWMLTX2RefinerTransformer3DModel` share the `SanaWM`
# prefix, and the registry returns the first matching prefix, so a single registration dispatches
# on the block-stack attribute instead of depending on registration order.
@BlockAdapterRegister.register("SanaWM")
def sana_wm_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for SANA-WM (`SanaWMPipeline` and `SanaWMLTX2Refiner`).

  Two transformers share the `SanaWM` prefix and are dispatched here by their block stack:

  * Stage 1 (`SanaWMTransformer3DModel`) caches `blocks` with `Pattern_3`: the block contract is
    `(x, y, t, mask, THW, rotary_emb, block_mask, camera_conditions, ucpe_ray_transforms,
    plucker_emb, frame_valid_mask, chunk_size) -> x`, called positionally, so the cached
    wrapper's `block(hidden_states, *args)` call carries all eleven extra arguments through
    unchanged and no PatchFunctor is needed. Every one of those extras (text embeddings,
    modulation, RoPE, camera raymaps, UCPE transforms, Plücker embeddings) is built once per
    forward *outside* the loop, so a cached step cannot go stale. The parameters are named `x` /
    `y` instead of `hidden_states` / `encoder_hidden_states`, hence the disabled signature check.
  * Stage 2 (`SanaWMLTX2RefinerTransformer3DModel`) caches `transformer_blocks` with `Pattern_3`
    and needs `SanaWMRefinerPatchFunctor`: the collapsed block loop would hand every layer the
    first layer's KV slot, and the two `kv_cache_mode` passes that *write* the sliding-window
    cache must not be skipped.

  CFG runs inside a single forward (the pipeline concatenates `[negative, conditional]` into one
  batch), so `has_separate_cfg` stays `False`.

  :param pipe: `SanaWMPipeline` or `SanaWMLTX2Refiner` instance.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the stage-1 or stage-2 denoising stack.
  """
  from diffusers import SanaWMTransformer3DModel
  from diffusers.models.transformers.transformer_sana_wm_refiner import (
    SanaWMLTX2RefinerTransformer3DModel, )

  transformer = getattr(pipe, "transformer", None)
  if isinstance(transformer, SanaWMLTX2RefinerTransformer3DModel):
    from ...patch_functors import SanaWMRefinerPatchFunctor

    # The functor only rebinds `forward` and keeps the `ModuleList` object; enable_cache applies
    # it during assembly before pattern checks, after this factory has captured the same list.
    patch_functor = SanaWMRefinerPatchFunctor()
    # Only the `inject` passes read the sliding-window K/V, so they are the ones block caching may
    # skip. `capture_pre_rope` seeds the sink once outside the sampled history (forced, auxiliary),
    # while `inject_and_capture_post_rope` writes the refined K/V every chunk, so it must compute
    # every block and also breaks the history; each chunk's first `inject` after a capture pass
    # therefore refreshes the residual buffers.
    kwargs.setdefault(
      "v2_contract",
      V2Contract(
        allowed_kv_modes=frozenset(
          {None, "inject", "capture_pre_rope", "inject_and_capture_post_rope"}),
        force_compute_kv_modes=frozenset({"capture_pre_rope", "inject_and_capture_post_rope"}),
        auxiliary_kv_modes=frozenset({"capture_pre_rope"}),
        refresh_on_mode_transition=True,
      ),
    )
    return BlockAdapter(
      pipe=pipe,
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=ForwardPattern.Pattern_3,
      patch_functor=patch_functor,
      has_separate_cfg=False,
      **kwargs,
    )

  _relaxed_assert(transformer, SanaWMTransformer3DModel)
  kwargs.setdefault("v2_contract", V2Contract(hidden_name="x", encoder_name=None))
  return BlockAdapter(
    pipe=pipe,
    transformer=transformer,
    blocks=transformer.blocks,
    blocks_name="blocks",
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=False,
    has_separate_cfg=False,
    **kwargs,
  )


@BlockAdapterRegister.register("Sana")
def sana_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import SanaTransformer2DModel

  _relaxed_assert(pipe.transformer, SanaTransformer2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    **kwargs,
  )
