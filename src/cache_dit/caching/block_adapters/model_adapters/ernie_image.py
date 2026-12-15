from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


@BlockAdapterRegister.register("ErnieImage")
def ernie_image_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import ErnieImageTransformer2DModel
  from ...patch_functors import ErnieImagePatchFunctor

  _relaxed_assert(pipe.transformer, ErnieImageTransformer2DModel)
  # The block is `forward(x, rotary_pos_emb, temb, attention_mask=None)`: a hidden-only (Pattern_3)
  # stack whose evolving stream is named `x`, so the contract must not look for the default
  # `hidden_states` / `encoder_hidden_states` pair.
  kwargs.setdefault("v2_contract", V2Contract(hidden_name="x", encoder_name=None))
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.layers,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=False,
    has_separate_cfg=False,
    patch_functor=ErnieImagePatchFunctor(),
    **kwargs,
  )
