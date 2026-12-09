from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert


@BlockAdapterRegister.register("Lumina")
def lumina2_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import Lumina2Transformer2DModel
  from diffusers import LuminaNextDiT2DModel

  _relaxed_assert(pipe.transformer, (Lumina2Transformer2DModel, LuminaNextDiT2DModel))
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.layers,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    **kwargs,
  )
