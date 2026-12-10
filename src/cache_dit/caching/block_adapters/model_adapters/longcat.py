from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from .common import _default_call_float, _relaxed_assert


@BlockAdapterRegister.register("LongCatVideoAvatar", owned=True)
def longcat_video_avatar_adapter(pipe, **kwargs) -> BlockAdapter:
  """Adapter for the audio-driven LongCat-Video-Avatar pipeline (A2V / AI2V).

  The transformer is cache-dit's vendored copy (`cache_dit.models.pipelines.longcat_video_avatar`),
  so `_relaxed_assert` only logs a warning for it and the wiring is asserted here instead: a wrong
  stack would otherwise surface as a wrong video, not as an error.

  Two model specifics matter:

  * `LongCatAvatarSingleStreamBlock.forward` takes `hidden_states` first and returns a single tensor
    (Pattern_3), and the block loop body holds nothing but the block call, so no PatchFunctor is
    needed. The audio conditioning is a **block argument** computed once per step before the loop
    (`transformer.audio_proj`), so it never varies per step and cannot be lost by a skipped block.
  * `has_separate_cfg` is not a constant of the model: the undistilled 50-step recipe runs a
    conditional and an unconditional call per step, while the distilled 8-step recipe samples at
    guidance 1.0 and runs a single call. The pipeline records which recipe it loaded
    (`cache_has_separate_cfg`) and rejects a cached run that does not match, because the mismatched
    step bookkeeping silently halves (or doubles) the warmed-up step count.

  :param pipe: `LongCatVideoAvatarPipeline` instance.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the `blocks` denoising stack.
  """

  from ....models.pipelines.longcat_video_avatar.transformer import (
    LongCatAvatarSingleStreamBlock,
    LongCatVideoAvatarTransformer3DModel,
  )

  assert isinstance(pipe.transformer, LongCatVideoAvatarTransformer3DModel), (
    f"LongCatVideoAvatar adapter expects LongCatVideoAvatarTransformer3DModel, got {type(pipe.transformer)}"
  )
  assert isinstance(pipe.transformer.blocks[0], LongCatAvatarSingleStreamBlock), (
    f"LongCatVideoAvatar adapter expects LongCatAvatarSingleStreamBlock, got {type(pipe.transformer.blocks[0])}"
  )

  separate_cfg = getattr(pipe, "cache_has_separate_cfg", None)
  if separate_cfg is None:
    separate_cfg = pipe.do_classifier_free_guidance

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    blocks_name="blocks",
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    has_separate_cfg=separate_cfg,
    **kwargs,
  )


@BlockAdapterRegister.register("LongCatAudioDiT")
def longcat_audio_dit_adapter(pipe, **kwargs) -> BlockAdapter:
  """Adapter for the LongCat-AudioDiT text-to-speech pipeline.

  `AudioDiTBlock.forward` takes `hidden_states` first and returns a single tensor, and the
  transformer calls every block with keyword arguments only, so the cached `Pattern_3` wrapper binds
  `hidden_states` by name and forwards `timestep_embed / cond / mask / cond_mask / rope / cond_rope /
  adaln_global_out` untouched: no PatchFunctor is needed. Everything except `hidden_states` is
  computed once per step before the block loop, which is what makes block-level caching valid on an
  audio sequence of only 58 (5 s) to 351 (30 s) latent frames.

  :param pipe: LongCat-AudioDiT pipeline.
  :param kwargs: Extra `BlockAdapter` arguments.
  :returns: The block adapter for LongCat-AudioDiT.
  """

  try:
    from diffusers import LongCatAudioDiTTransformer
  except ImportError:
    LongCatAudioDiTTransformer = None  # requires a diffusers build with LongCat-AudioDiT

  _relaxed_assert(pipe.transformer, LongCatAudioDiTTransformer)

  # The pipeline always runs the conditional forward and runs the null forward only when
  # `guidance_scale > 1` (default 4.0), so the bookkeeping has to follow the reachable default.
  guidance_scale = _default_call_float(pipe, "guidance_scale")
  has_separate_cfg = True if guidance_scale is None else guidance_scale > 1.0

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )


@BlockAdapterRegister.register("LongCatImage")
def longcat_image_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import LongCatImageTransformer2DModel
  except ImportError:
    LongCatImageTransformer2DModel = None  # requires diffusers>=0.36.dev

  _relaxed_assert(pipe.transformer, LongCatImageTransformer2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=[
      pipe.transformer.transformer_blocks,
      pipe.transformer.single_transformer_blocks,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_1,
    ],
    check_forward_pattern=True,
    has_separate_cfg=True,
    **kwargs,
  )
