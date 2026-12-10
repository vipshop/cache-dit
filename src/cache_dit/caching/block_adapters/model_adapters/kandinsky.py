from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....logger import init_logger
from ...forward_pattern import ForwardPattern
from .common import _default_call_float, _relaxed_assert

logger = init_logger(__name__)


@BlockAdapterRegister.register("Kandinsky5")
def kandinsky5_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import Kandinsky5Transformer3DModel
  except ImportError:
    Kandinsky5Transformer3DModel = None  # requires diffusers>=0.36.dev

  _relaxed_assert(pipe.transformer, Kandinsky5Transformer3DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.visual_transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,  # or Pattern_2
    has_separate_cfg=True,
    check_forward_pattern=False,
    check_num_outputs=False,
    **kwargs,
  )


@BlockAdapterRegister.register("Kandinsky6")
def kandinsky6_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for Kandinsky 6.0 (`Kandinsky6TI2VAPipeline`).

  Only the fused video/audio stack `visual_transformer_blocks` is cached: it holds the 60
  `Kandinsky6FusedTransformerDecoderBlock` layers that carry almost all of the FLOPs, while the
  4+4 text blocks (`video_text_transformer_blocks` / `audio_text_transformer_blocks`) run once per
  step over the prompt and are cheap.

  The block contract is `(vis, aud, text_v, text_a, time_embed, vis_rope, aud_rope, attn_mask)` ->
  `(vis, aud)` (Pattern_0): the second stream is the *evolving audio latent*, not a static text
  context, so it is cached as the pattern's "encoder" residual. `forward` calls the blocks
  positionally, which matches the cached wrapper's `block(hidden_states, encoder_hidden_states,
  *args)` call exactly, so no PatchFunctor is needed. The block parameters are named `vis` / `aud`
  instead of `hidden_states` / `encoder_hidden_states`, hence the disabled signature check.

  `has_separate_cfg` follows the pipeline default (`guidance_scale=5.0`, i.e. two forwards per
  step). The distilled checkpoints must run `guidance_scale=1.0` with `PiflowScheduler`, which is
  one forward per step: such a run has to set `enable_separate_cfg=False` in the cache config,
  otherwise cache-dit pairs two consecutive steps into one and almost nothing is cached.

  The VSR pipeline (`Kandinsky6SRPipeline`) drives a different, text-free transformer
  (`Kandinsky6SRTransformer3DModel`) and is **not** covered by this adapter yet.

  :param pipe: `Kandinsky6TI2VAPipeline` instance.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the `visual_transformer_blocks` denoising stack.
  """
  from diffusers import Kandinsky6Transformer3DModel

  transformer = getattr(pipe, "transformer", None)
  if not isinstance(transformer, Kandinsky6Transformer3DModel):
    raise NotImplementedError(
      f"Kandinsky 6.0 caching needs a `Kandinsky6Transformer3DModel`, got "
      f"{type(transformer).__name__} on {pipe.__class__.__name__}. The VSR pipeline drives "
      "`Kandinsky6SRTransformer3DModel`, which needs its own adapter.")

  guidance_scale = _default_call_float(pipe, "guidance_scale")
  has_separate_cfg = True if guidance_scale is None else guidance_scale > 1.0
  if not has_separate_cfg:
    logger.info(
      f"Kandinsky 6.0 defaults to guidance_scale={guidance_scale}, i.e. a single transformer "
      "forward per step; separate CFG bookkeeping is disabled. Pass `enable_separate_cfg=True` "
      "in the cache config if the run enables guidance.")

  return BlockAdapter(
    pipe=pipe,
    transformer=transformer,
    blocks=transformer.visual_transformer_blocks,
    blocks_name="visual_transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_0,
    # The block parameters are `vis` / `aud`, and the second output slot is the audio stream.
    check_forward_pattern=False,
    check_num_outputs=False,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )
