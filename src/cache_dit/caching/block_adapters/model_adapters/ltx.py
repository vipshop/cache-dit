from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....logger import init_logger
from ...forward_pattern import ForwardPattern
from .common import _relaxed_assert

logger = init_logger(__name__)


@BlockAdapterRegister.register("LTX")
def ltxvideo_adapter(pipe, **kwargs) -> BlockAdapter:
  # LTX-1 (LTXVideoTransformer3DModel) and LTX-2 / LTX-2.5 (LTX2VideoTransformer3DModel) share
  # the `transformer_blocks` structure, but differ in block forward IO:
  # - LTX-1 blocks return only `hidden_states`  -> Pattern_2
  # - LTX-2 blocks return `(hidden_states, audio_hidden_states)` -> Pattern_0
  from diffusers import LTXVideoTransformer3DModel

  cls_name: str = pipe.transformer.__class__.__name__
  try:
    from diffusers import LTX2VideoTransformer3DModel
    from ...patch_functors import LTX2PatchFunctor
  except ImportError:
    LTX2VideoTransformer3DModel = None  # requires newer diffusers
    LTX2PatchFunctor = None

  # LTX-2.5 ships the same `LTX2VideoTransformer3DModel` class, so the class-name prefix check stays
  # for older diffusers while `isinstance` keeps working if the class is ever renamed.
  is_ltx2: bool = cls_name.startswith("LTX2") or (LTX2VideoTransformer3DModel is not None
                                                  and isinstance(pipe.transformer,
                                                                 LTX2VideoTransformer3DModel))
  forward_pattern = ForwardPattern.Pattern_0 if is_ltx2 else ForwardPattern.Pattern_2

  patch_functor = None
  if is_ltx2:
    if LTX2PatchFunctor is None:
      logger.warning("LTX-2 detected but `LTX2PatchFunctor` is unavailable; block calls keep the "
                     "upstream keyword-argument form and caching will not be applied.")
    else:
      patch_functor = LTX2PatchFunctor()

  supported_transformers = (LTXVideoTransformer3DModel, )
  if LTX2VideoTransformer3DModel is not None:
    supported_transformers = supported_transformers + (LTX2VideoTransformer3DModel, )

  _relaxed_assert(pipe.transformer, supported_transformers)

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=forward_pattern,
    patch_functor=patch_functor,
    # Tips: Treat the audio_hidden_states in LTX-2 as encoder_hidden_states in Pattern_0
    # while using cache. This values will not affect the correctness since audio_hidden_states
    # will be cache and update normally.
    check_forward_pattern=False,
    **kwargs,
  )
