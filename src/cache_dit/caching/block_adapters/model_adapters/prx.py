from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....utils import declare_repeated_blocks
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert


@BlockAdapterRegister.register("PRX")
def prx_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import PRXTransformer2DModel
  except ImportError:
    PRXTransformer2DModel = None  # requires diffusers>=0.36.dev0

  _relaxed_assert(pipe.transformer, PRXTransformer2DModel)
  # diffusers does not declare `_repeated_blocks` for PRX, so regional quantization and
  # `compile_repeated_blocks()` cannot discover the denoising stack on their own.
  declare_repeated_blocks(pipe.transformer)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    check_num_outputs=False,
    **kwargs,
  )
