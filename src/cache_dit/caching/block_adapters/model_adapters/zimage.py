from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


@BlockAdapterRegister.register("ZImage")
def zimage_adapter(pipe, **kwargs) -> BlockAdapter:
  from ...patch_functors import ZImageControlNetPatchFunctor

  try:
    from diffusers import ZImageTransformer2DModel
  except ImportError:
    ZImageTransformer2DModel = None  # requires diffusers>=0.36.dev0

  has_controlnet = hasattr(pipe, "controlnet") and pipe.controlnet is not None
  _relaxed_assert(pipe.transformer, ZImageTransformer2DModel)
  # The stock loop adds the ControlNet residuals outside the block call, so the functor folds
  # them into the blocks for v1. v2 keeps the stock contract: declare the samples as forcing a
  # full-compute pass (the loop then applies them exactly once per pass), and refuse the
  # ControlNet CP plan v2 does not implement.
  v2_contract = V2Contract(
    hidden_name="x",
    encoder_name=None,
    force_compute_inputs=frozenset({"controlnet_block_samples"}),
    reject_parallel=has_controlnet,
  )
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.layers,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=ZImageControlNetPatchFunctor() if has_controlnet else None,
    # ZImage DON'T have 'hidden_states' (use 'x') in its block
    # forward signature. So we disable the forward pattern check here.
    check_forward_pattern=False,
    v2_contract=v2_contract,
    **kwargs,
  )
