from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ....utils import resolve_transformer
from .common import _relaxed_assert


# NOTE: Registered before "MiniMaxH3" on purpose. The registry returns the first class-name prefix
# that matches and `MiniMaxH3ImageModularPipeline` also starts with "MiniMaxH3", so this entry has to
# come first: the video adapter's `_relaxed_assert(..., MiniMaxH3Transformer3DModel)` is a hard
# assertion for a diffusers transformer and would reject `MiniMaxH3ImageTransformer2DModel`.
@BlockAdapterRegister.register("MiniMaxH3Image")
def minimax_h3_image_adapter(pipe, **kwargs) -> BlockAdapter:
  """Block adapter for MiniMax-H3-Image.

  MiniMax-H3-Image is the MiniMax-H3 transformer **without its audio stream**: one packed 1-D
  sequence of `[text | reference rows | generated rows]` runs through a single stack of blocks, and
  every block rebuilds its AdaLN modulation from the current timestep and reads its per-row
  `adaln_indices`. There is no cross-attention, no attention mask and no classifier-free guidance,
  so every step is exactly one forward pass.

  The checkpoint is distilled with Parallel Decoding Distillation: it samples on a fixed 6-step sigma
  grid and applies **one output head per step** (`pdd_proj_out[step]`). Only the block stack is
  cached. The head is chosen after the stack, so a skipped step still runs its own head and the cache
  decision stays a residual approximation instead of a step/head mismatch. `token_refiner` runs once
  per step over the text stream alone and carries no AdaLN parameters, so caching it would only add
  noise to the residual statistics.

  :param pipe: MiniMax-H3-Image modular pipeline.
  :param kwargs: Forwarded to the `BlockAdapter`.
  :returns: The block adapter for `MiniMaxH3ImageTransformer2DModel`.
  """
  from diffusers import MiniMaxH3ImageTransformer2DModel

  _relaxed_assert(pipe.transformer, MiniMaxH3ImageTransformer2DModel)

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    has_separate_cfg=False,
    **kwargs,
  )


@BlockAdapterRegister.register("PH3Image")
@BlockAdapterRegister.register("PImageOSS")
def ph3_image_adapter(pipe, **kwargs) -> BlockAdapter:
  # P-Image-OSS is the post-trained image MiniMax-H3: same `MiniMaxH3Transformer3DModel`, same packed
  # `[text | audio | image]` block contract, one guidance-free forward per step. Only the pipeline
  # class differs (`PImageOSSModularPipeline`; diffusers 0.43 ships the old `PH3ImageModularPipeline`
  # name, 0.44 keeps it as a deprecated alias, and 0.45 removes it), neither of which the
  # `MiniMaxH3` prefix matches, so the adapter reuses the MiniMax-H3 one instead of duplicating it.
  return minimax_h3_adapter(pipe, **kwargs)


@BlockAdapterRegister.register("MiniMaxH3")
def minimax_h3_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import MiniMaxH3Transformer3DModel

  # One checkpoint repository holds both partitions: `transformer` drives the `t2va` / `fl2va`
  # workflows and `transformer_ref` the `ref2va` one, and a workflow loads only its own.
  _, transformer = resolve_transformer(pipe)
  if transformer is None:
    raise ValueError("The MiniMax-H3 pipeline has neither `transformer` nor `transformer_ref`: "
                     "pass `workflow=` to `from_pretrained` / `load_components` so one of the two "
                     "checkpoint partitions is loaded.")
  _relaxed_assert(transformer, MiniMaxH3Transformer3DModel)

  # MiniMax-H3 denoises **one packed sequence** — text, keyframe, audio and video rows — through a
  # single stack of blocks, and the checkpoint is guidance-distilled, so every step is exactly one
  # forward pass. Only the block stack is cached: `token_refiner` runs once per step over the text
  # stream alone and carries no AdaLN parameters, so caching it would only add noise to the
  # residual statistics.
  return BlockAdapter(
    pipe=pipe,
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    has_separate_cfg=False,
    **kwargs,
  )


@BlockAdapterRegister.register("FastH3")
def fast_h3_adapter(pipe, **kwargs) -> BlockAdapter:
  # FastH3 is MiniMax-H3 with a distilled sigma ladder, a VSA compression gate per block and video
  # sparse attention, so the block contract is unchanged: one packed sequence, one forward per
  # step, no classifier-free guidance. The transformer subclass keeps the parent's module tree,
  # which is why this reuses the MiniMax-H3 adapter instead of duplicating it.
  return minimax_h3_adapter(pipe, **kwargs)


@BlockAdapterRegister.register("PikaH3Flex")
def pika_h3_flex_adapter(pipe, **kwargs) -> BlockAdapter:
  # Pika H3 Flex is the post-trained six-step MiniMax-H3: same `MiniMaxH3Transformer3DModel`, same
  # packed-sequence block contract, one forward per step, no classifier-free guidance. The released
  # pipeline (`diffusers.PikaH3FlexModularPipeline`, diffusers >= 0.43) and the vendored fallback
  # carry the same class name, so both resolve here and the adapter stays the MiniMax-H3 one.
  return minimax_h3_adapter(pipe, **kwargs)
