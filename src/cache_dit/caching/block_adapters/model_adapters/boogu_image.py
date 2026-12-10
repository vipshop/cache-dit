from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern


@BlockAdapterRegister.register("BooguImage", owned=True)
def boogu_image_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for the vendored Boogu-Image transformer.

  Boogu-Image processes two stacks per step: the double-stream layers run the
  joint image+instruction attention (pattern 0, two in / two out) and the
  single-stream layers run the fused sequence (pattern 3, one in / one out).

  `check_forward_pattern` stays off because the double-stream block takes
  `(img_hidden_states, instruct_hidden_states)` rather than a `hidden_states`
  first argument; the stack types are asserted explicitly instead.
  """
  from ....models.pipelines.boogu_image.transformer_boogu import (
    BooguImageDoubleStreamTransformerBlock,
    BooguImageSingleStreamTransformerBlock,
    BooguImageTransformer2DModel,
  )

  transformer = pipe.transformer
  if not isinstance(transformer, BooguImageTransformer2DModel):
    raise TypeError("BooguImage adapter expects the vendored BooguImageTransformer2DModel, "
                    f"got {type(transformer).__name__}.")
  if not isinstance(transformer.double_stream_layers[0], BooguImageDoubleStreamTransformerBlock):
    raise TypeError("BooguImage `double_stream_layers` holds unexpected blocks.")
  if not isinstance(transformer.single_stream_layers[0], BooguImageSingleStreamTransformerBlock):
    raise TypeError("BooguImage `single_stream_layers` holds unexpected blocks.")

  return BlockAdapter(
    pipe=pipe,
    transformer=transformer,
    blocks=[
      transformer.double_stream_layers,
      transformer.single_stream_layers,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_0,
      ForwardPattern.Pattern_3,
    ],
    check_forward_pattern=False,
    has_separate_cfg=True,
    **kwargs,
  )
