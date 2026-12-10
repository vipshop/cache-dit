from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert


@BlockAdapterRegister.register("SkyReelsV2")
def skyreelsv2_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import SkyReelsV2Transformer3DModel

  _relaxed_assert(pipe.transformer, SkyReelsV2Transformer3DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    # NOTE: Use Pattern_3 instead of Pattern_2 because the
    # encoder_hidden_states will never change in the blocks
    # forward loop.
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    has_separate_cfg=True,
    **kwargs,
  )
