from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


@BlockAdapterRegister.register("Chroma")
def chroma_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import ChromaTransformer2DModel
  from ...patch_functors import ChromaPatchFunctor

  _relaxed_assert(pipe.transformer, ChromaTransformer2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=[
      pipe.transformer.transformer_blocks,
      pipe.transformer.single_transformer_blocks,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_3,
    ],
    patch_functor=ChromaPatchFunctor(),
    check_forward_pattern=True,
    has_separate_cfg=True,
    v2_contract=V2Contract(force_compute_inputs=frozenset({
      "controlnet_block_samples",
      "controlnet_single_block_samples",
    })),
    **kwargs,
  )
