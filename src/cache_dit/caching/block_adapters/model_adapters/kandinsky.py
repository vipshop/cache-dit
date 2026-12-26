import copy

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


def _kandinsky_s2v_refresh_at_chunk_start(transformer, args, kwargs) -> None:
  """Transformer pre-hook: refresh the cache context on the first forward of a new chunk.

  Timesteps strictly decrease within a chunk and restart from the top at the next one; the
  unconditional pass of a CFG step repeats the timestep and does not trigger.

  :param transformer: The Kandinsky S2V transformer.
  :param args: Positional forward arguments.
  :param kwargs: Keyword forward arguments.
  """
  timestep = kwargs["timestep"] if "timestep" in kwargs else args[5]
  timestep = float(timestep.flatten()[0])
  previous = getattr(transformer, "_kandinsky_s2v_last_timestep", None)
  transformer._kandinsky_s2v_last_timestep = timestep
  if previous is None or timestep <= previous:
    return
  manager = getattr(transformer, "_context_manager", None)
  context = manager.get_context() if manager is not None else None
  if context is None:
    return
  # Same mechanism as the CausVid chunk boundary: the next forward recomputes every block and
  # restarts the step counter. "once" drops the hint again in the refreshed context. The first
  # context of a call shares its config with the template every later call is reset from, so arm a
  # private copy: a hint left on the template would fire at a fixed step of the next call.
  context.cache_config = copy.deepcopy(context.cache_config)
  context.cache_config.force_refresh_step_hint = context.get_current_transformer_step() + 1
  context.cache_config.force_refresh_step_policy = "once"


@BlockAdapterRegister.register("KandinskyS2V")
def kandinsky_s2v_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for Kandinsky S2V 1.0 (`KandinskyS2V[Distilled]ModularPipeline`).

  Only `visual_transformer_blocks` is cached: it runs over the packed `[memory | ref | noisy]`
  sequence and carries almost all of the FLOPs, while the text and audio towers (2+2 blocks on
  Lite, 4+4 on Pro) run once per step over short sequences. The block contract is
  `(visual, text, audio, time_embed, rope, time_embed_idx, num_visual_tokens, audio_index,
  audio_mask) -> visual`, called positionally, so `Pattern_3` matches it without a PatchFunctor;
  the first parameter is named `visual_embed`, hence the disabled signature check. The speech
  cross-attention sits inside the block, so a cached step cannot drop it.

  The base checkpoints run classifier-free guidance as two forwards per step (the guider's
  conditional pass first), the distilled ones have no guider and one forward per step.

  Generation is chunked: every chunk restarts from noise with its own step loop (16 forwards for
  the distilled checkpoints, `num_inference_steps - 1` CFG steps for the base ones), inside one
  pipeline call. A transformer pre-hook therefore arms `force_refresh_step_hint` whenever the
  timestep goes up, i.e. at every chunk start: the first step of a chunk is never served from the
  previous chunk's residuals and every chunk gets its own warmup.

  :param pipe: `KandinskyS2VModularPipeline` or `KandinskyS2VDistilledModularPipeline` instance.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the `visual_transformer_blocks` denoising stack.
  """
  from diffusers import KandinskyS2VTransformer3DModel

  _relaxed_assert(pipe.transformer, KandinskyS2VTransformer3DModel)
  if getattr(pipe.transformer, "_kandinsky_s2v_chunk_hook", None) is None:
    pipe.transformer._kandinsky_s2v_chunk_hook = pipe.transformer.register_forward_pre_hook(
      _kandinsky_s2v_refresh_at_chunk_start, with_kwargs=True)
  guider = getattr(pipe, "guider", None)
  has_separate_cfg = bool(guider is not None and getattr(guider, "num_conditions", 1) > 1)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.visual_transformer_blocks,
    blocks_name="visual_transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=False,
    check_num_outputs=False,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )
