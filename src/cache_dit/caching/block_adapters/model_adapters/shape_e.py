from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert


@BlockAdapterRegister.register("ShapE")
def shape_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import PriorTransformer

  _relaxed_assert(pipe.prior, PriorTransformer)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.prior,
    blocks=pipe.prior.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    **kwargs,
  )
