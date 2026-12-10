from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert


@BlockAdapterRegister.register("ZImage")
def zimage_adapter(pipe, **kwargs) -> BlockAdapter:
  from ...patch_functors import ZImageControlNetPatchFunctor

  try:
    from diffusers import ZImageTransformer2DModel
  except ImportError:
    ZImageTransformer2DModel = None  # requires diffusers>=0.36.dev0

  has_controlnet = hasattr(pipe, "controlnet") and pipe.controlnet is not None
  _relaxed_assert(pipe.transformer, ZImageTransformer2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.layers,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=ZImageControlNetPatchFunctor() if has_controlnet else None,
    # ZImage DON'T have 'hidden_states' (use 'x') in its block
    # forward signature. So we disable the forward pattern check here.
    check_forward_pattern=False,
    **kwargs,
  )
