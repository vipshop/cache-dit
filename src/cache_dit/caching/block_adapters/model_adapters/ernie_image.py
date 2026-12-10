from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert


@BlockAdapterRegister.register("ErnieImage")
def ernie_image_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import ErnieImageTransformer2DModel
  from ...patch_functors import ErnieImagePatchFunctor

  _relaxed_assert(pipe.transformer, ErnieImageTransformer2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.layers,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=False,
    has_separate_cfg=False,
    patch_functor=ErnieImagePatchFunctor(),
    **kwargs,
  )
