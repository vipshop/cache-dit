from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


@BlockAdapterRegister.register("DiT")
def dit_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import DiTTransformer2DModel
  from ...patch_functors import DiTPatchFunctor

  _relaxed_assert(pipe.transformer, DiTTransformer2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=DiTPatchFunctor(),
    check_forward_pattern=True,
    v2_contract=V2Contract(),
    **kwargs,
  )
