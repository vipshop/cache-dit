from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


@BlockAdapterRegister.register("HunyuanVideo")
def hunyuanvideo_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import HunyuanVideoTransformer3DModel

  transformer_cls_name: str = pipe.transformer.__class__.__name__
  supported_transformers = (HunyuanVideoTransformer3DModel, )
  try:
    from diffusers import HunyuanVideo15Transformer3DModel

    supported_transformers += (HunyuanVideo15Transformer3DModel, )
  except ImportError:
    HunyuanVideo15Transformer3DModel = None  # requires diffusers>=0.36.dev0

  _relaxed_assert(pipe.transformer, supported_transformers)

  if transformer_cls_name.startswith("HunyuanVideo15"):
    # HunyuanVideo 1.5, has speparate cfg for conditional and unconditional forward
    # Reference:
    # - https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v/blob/main/guider/guider_config.json#L4
    # - https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/hunyuan_video1_5/pipeline_hunyuan_video1_5.py#L753
    return BlockAdapter(
      pipe=pipe,
      transformer=pipe.transformer,
      blocks=pipe.transformer.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_0,
      check_forward_pattern=True,
      has_separate_cfg=True,
      **kwargs,
    )
  else:
    # HunyuanVideo 1.0
    return BlockAdapter(
      pipe=pipe,
      transformer=pipe.transformer,
      blocks=[
        pipe.transformer.transformer_blocks,
        pipe.transformer.single_transformer_blocks,
      ],
      forward_pattern=[
        ForwardPattern.Pattern_0,
        ForwardPattern.Pattern_0,
      ],
      check_forward_pattern=True,
      # The type hint in diffusers is wrong
      check_num_outputs=False,
      **kwargs,
    )


@BlockAdapterRegister.register("HunyuanDiT")
def hunyuandit_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import HunyuanDiT2DModel, HunyuanDiT2DControlNetModel
  from ...patch_functors import HunyuanDiTPatchFunctor

  _relaxed_assert(
    pipe.transformer,
    (HunyuanDiT2DModel, HunyuanDiT2DControlNetModel),
  )
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=HunyuanDiTPatchFunctor(),
    check_forward_pattern=True,
    # ControlNet applies `controlnet_block_samples` to the residual stream between block calls, so
    # v2 must recompute such passes instead of reusing a cache decision.
    v2_contract=V2Contract(force_compute_inputs=frozenset({"controlnet_block_samples"})),
    **kwargs,
  )


@BlockAdapterRegister.register("HunyuanDiTPAG")
def hunyuanditpag_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import HunyuanDiT2DModel
  from ...patch_functors import HunyuanDiTPatchFunctor

  _relaxed_assert(pipe.transformer, HunyuanDiT2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=HunyuanDiTPatchFunctor(),
    check_forward_pattern=True,
    # ControlNet applies `controlnet_block_samples` to the residual stream between block calls, so
    # v2 must recompute such passes instead of reusing a cache decision.
    v2_contract=V2Contract(force_compute_inputs=frozenset({"controlnet_block_samples"})),
    **kwargs,
  )


@BlockAdapterRegister.register("HunyuanImage")
def hunyuan_image_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import HunyuanImageTransformer2DModel
  except ImportError:
    HunyuanImageTransformer2DModel = None  # requires diffusers>=0.36

  _relaxed_assert(pipe.transformer, HunyuanImageTransformer2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=[
      pipe.transformer.transformer_blocks,
      pipe.transformer.single_transformer_blocks,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_0,
      ForwardPattern.Pattern_0,
    ],
    # set `has_separate_cfg` as True to enable separate cfg caching
    # since in hyimage-2.1 the `guider_state` contains 2 input batches.
    # The cfg is `enabled` by default in AdaptiveProjectedMixGuidance.
    has_separate_cfg=True,
    check_forward_pattern=True,
    **kwargs,
  )
