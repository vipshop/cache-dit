from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern


@BlockAdapterRegister.register("MingImage", owned=True)
def ming_image_adapter(pipe, **kwargs) -> BlockAdapter:
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.layers,
    blocks_name="layers",
    forward_pattern=ForwardPattern.Pattern_3,
    # Ming uses Z-Image blocks whose first argument is named `x`.
    check_forward_pattern=False,
    has_separate_cfg=False,
    **kwargs,
  )
