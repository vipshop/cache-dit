from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


# NOTE: The registry returns the first class-name prefix that matches, so these must be registered
# before "WanAnimate2" and "Wan". Two prefixes on purpose: the model is matched by *pipeline* class
# name, whose upstream name is `WanSpeechToVideoPipeline` and which does not start with "WanS2V";
# "WanS2V" additionally covers the transformer-only path used by the tests.
@BlockAdapterRegister.register("WanSpeechToVideo", owned=True)
@BlockAdapterRegister.register("WanS2V", owned=True)
def wan_s2v_adapter(pipe, **kwargs) -> BlockAdapter:
  from ....models.pipelines.wan_s2v.transformer import (
    WanS2VTransformer3DModel,
    WanS2VTransformerBlock,
  )

  # cache-dit owns this transformer, so `_relaxed_assert` would only log a warning for it; matching
  # the generic "Wan" adapter would then silently run with the wrong block contract.
  assert isinstance(pipe.transformer, WanS2VTransformer3DModel), (
    f"WanS2V adapter expects WanS2VTransformer3DModel, got {type(pipe.transformer)}")
  assert isinstance(pipe.transformer.blocks[0], WanS2VTransformerBlock), (
    f"WanS2V adapter expects WanS2VTransformerBlock, got {type(pipe.transformer.blocks[0])}")

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    # The block list is named `blocks`; blocks take `(hidden_states, encoder_hidden_states, ...)` and
    # return a single tensor (Wan-family Pattern_2). The audio injection and the segment-aware
    # modulation live inside the block, so the loop body has nothing left to do.
    blocks=pipe.transformer.blocks,
    forward_pattern=ForwardPattern.Pattern_2,
    check_forward_pattern=True,
    # `guidance_scale > 1` runs the conditional and the unconditional pass as two sequential
    # transformer calls, same as Wan 2.1/2.2.
    has_separate_cfg=True,
    **kwargs,
  )


# NOTE: The registry returns the first class-name prefix that matches, so "WanAnimate2" must be
# registered before "Wan" ("WanAnimate2*" class names also start with "Wan").
@BlockAdapterRegister.register("WanAnimate2")
def wan_animate_2_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import WanAnimate2Transformer3DModel

  _relaxed_assert(pipe.transformer, WanAnimate2Transformer3DModel)

  from ...patch_functors import WanAnimate2PatchFunctor

  # Wan-Animate-2 guides with `ClassifierFreeGuidance`: `num_conditions == 2` runs the conditional
  # and unconditional passes as two sequential transformer calls (the base checkpoint uses
  # `guidance_scale=3.0`), while the distilled checkpoint keeps `guidance_scale=1.0` and runs a
  # single call per step. The two cases need different cond/uncond cache bookkeeping.
  guider = getattr(pipe, "guider", None)
  has_separate_cfg = bool(guider is not None and getattr(guider, "num_conditions", 1) > 1)

  # Wan-Animate-2 runs two stock passes v2 must be told about: a reference pass with
  # `kv_cache_mode="extract"` that only populates the per-layer KV cache (so it must compute every
  # block and must not advance the sampled cache history), and the sampled `"cached"` passes that
  # consume it. Layer 9 is skipped on the unconditional CFG branch, so a CFG-branch-local skip
  # signature is allowed. Its custom parallel planner is not implemented in v2.
  kwargs.setdefault(
    "v2_contract",
    V2Contract(
      encoder_name=None,
      allow_conditional_skips=True,
      allowed_kv_modes=frozenset({"extract", "cached"}),
      force_compute_kv_modes=frozenset({"extract"}),
      auxiliary_kv_modes=frozenset({"extract"}),
      reject_parallel=True,
    ),
  )

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    # The block list is named `blocks` (not `transformer_blocks`), and the blocks return a single
    # tensor with only `hidden_states` in their signature.
    blocks=pipe.transformer.blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=WanAnimate2PatchFunctor(),
    check_forward_pattern=True,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )


@BlockAdapterRegister.register("CausVid", owned=True)
def causvid_wan_adapter(pipe, **kwargs) -> BlockAdapter:
  # CausVid-Wan is a chunk-causal Wan 2.1 student: the block contract is still Wan's (one packed
  # chunk, one returned tensor), but a block also reads and writes its layer's KV cache, so the
  # clean-latent pass of every chunk must bypass the block-skip wrapper. The vendored transformer
  # does that itself (`force_full_compute=True`), which is why this adapter carries no PatchFunctor.
  from ....models.pipelines.causvid.transformer import CausVidTransformer3DModel

  _relaxed_assert(pipe.transformer, CausVidTransformer3DModel)

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    blocks_name="blocks",
    forward_pattern=ForwardPattern.Pattern_2,
    check_forward_pattern=True,
    # The student is guidance-distilled: every denoising step is a single conditional forward.
    has_separate_cfg=False,
    **kwargs,
  )


@BlockAdapterRegister.register("LongLive2", owned=True)
def longlive2_adapter(pipe, **kwargs) -> BlockAdapter:
  # LongLive 2.0 is a chunk-causal Wan2.2-TI2V-5B generator: the block contract is Wan's (one packed
  # chunk, one returned tensor), but a block also reads and writes its layer's KV cache, so the
  # clean-latent pass of every chunk must bypass the block-skip wrapper. The vendored transformer
  # does that itself (`force_full_compute=True`), which is why this adapter carries no PatchFunctor.
  from ....models.pipelines.longlive2.transformer import (
    LongLive2Transformer3DModel,
    LongLive2TransformerBlock,
  )

  _relaxed_assert(pipe.transformer, LongLive2Transformer3DModel)
  assert isinstance(pipe.transformer, LongLive2Transformer3DModel), (
    f"LongLive2 adapter expects LongLive2Transformer3DModel, got {type(pipe.transformer)}")
  assert isinstance(
    pipe.transformer.blocks[0],
    LongLive2TransformerBlock), (f"LongLive2 adapter expects LongLive2TransformerBlock, got "
                                 f"{type(pipe.transformer.blocks[0])}")

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    blocks_name="blocks",
    forward_pattern=ForwardPattern.Pattern_2,
    check_forward_pattern=True,
    # The generator is guidance-distilled: every denoising step is a single conditional forward.
    has_separate_cfg=False,
    **kwargs,
  )


@BlockAdapterRegister.register("Wan")
def wan_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import (
    WanTransformer3DModel,
    WanVACETransformer3DModel,
  )
  from ...patch_functors import WanVACEPatchFunctor

  _relaxed_assert(
    pipe.transformer,
    (WanTransformer3DModel, WanVACETransformer3DModel),
  )
  cls_name = pipe.transformer.__class__.__name__  # type: str
  patch_functor = WanVACEPatchFunctor() if cls_name.startswith("WanVACE") else None
  if patch_functor is not None:
    # WanVACE pops one `control_hidden_states` per VACE layer from a list that the loop consumes
    # outside the block call, so a cached pass would apply the hints a different number of times;
    # every pass must recompute the stack. Plain Wan keeps the default contract.
    kwargs.setdefault(
      "v2_contract",
      V2Contract(force_compute_inputs=frozenset({"control_hidden_states"})),
    )

  if getattr(pipe, "transformer_2", None):
    _relaxed_assert(
      pipe.transformer_2,
      (WanTransformer3DModel, WanVACETransformer3DModel),
    )
    # Wan 2.2 MoE
    return BlockAdapter(
      pipe=pipe,
      transformer=[
        pipe.transformer,
        pipe.transformer_2,
      ],
      blocks=[
        pipe.transformer.blocks,
        pipe.transformer_2.blocks,
      ],
      forward_pattern=[
        ForwardPattern.Pattern_2,
        ForwardPattern.Pattern_2,
      ],
      patch_functor=patch_functor,
      check_forward_pattern=True,
      has_separate_cfg=True,
      **kwargs,
    )
  else:
    # Wan 2.1 or Transformer only case
    return BlockAdapter(
      pipe=pipe,
      transformer=pipe.transformer,
      blocks=pipe.transformer.blocks,
      forward_pattern=ForwardPattern.Pattern_2,
      patch_functor=patch_functor,
      check_forward_pattern=True,
      has_separate_cfg=True,
      **kwargs,
    )
