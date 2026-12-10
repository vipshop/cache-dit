from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert


@BlockAdapterRegister.register("OvisImage")
def ovis_image_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import OvisImageTransformer2DModel
  except ImportError:
    OvisImageTransformer2DModel = None  # requires diffusers>=0.36.dev

  _relaxed_assert(pipe.transformer, OvisImageTransformer2DModel)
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
