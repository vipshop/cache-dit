from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert


@BlockAdapterRegister.register("ChronoEdit")
def chronoedit_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import ChronoEditTransformer3DModel
  except ImportError:
    ChronoEditTransformer3DModel = None  # requires diffusers>=0.36.dev0

  _relaxed_assert(pipe.transformer, ChronoEditTransformer3DModel)
  # Same as Wan 2.1 adapter
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    forward_pattern=ForwardPattern.Pattern_2,
    check_forward_pattern=True,
    has_separate_cfg=True,
    **kwargs,
  )
