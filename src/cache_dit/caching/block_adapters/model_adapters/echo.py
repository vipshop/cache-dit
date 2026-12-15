from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


@BlockAdapterRegister.register("Echo")
def echo_adapter(pipe, **kwargs) -> BlockAdapter:
  """Adapter for the Echo (JoyAI-Echo) text-to-video+audio modular pipeline.

  Echo reuses the LTX-2 audiovisual backbone (`LTX2VideoTransformer3DModel`), so it shares the LTX-2
  block contract and the `LTX2PatchFunctor` rewrite. The pipeline itself is guidance-free
  (positive-only conditioning, one transformer forward per stochastic DMD step), hence no separate
  CFG bookkeeping.

  :param pipe: Echo modular pipeline.
  :param kwargs: Extra `BlockAdapter` arguments.
  :returns: The block adapter for Echo.
  """
  try:
    from diffusers import LTX2VideoTransformer3DModel
  except ImportError:
    LTX2VideoTransformer3DModel = None  # requires a diffusers build with the LTX-2 backbone

  from ...patch_functors import LTX2PatchFunctor

  _relaxed_assert(pipe.transformer, LTX2VideoTransformer3DModel)

  guider = getattr(pipe, "guider", None)
  has_separate_cfg = bool(guider is not None and getattr(guider, "num_conditions", 1) > 1)

  # Same contract as the LTX-2 backbone it reuses: `audio_hidden_states` is the second cached
  # stream, both conditioning tensors stay read-only, the STG / modality-isolation switches mark
  # passes outside the nominal cache history, and `video_coords` owns the token geometry.
  kwargs.setdefault(
    "v2_contract",
    V2Contract(
      encoder_name="audio_hidden_states",
      readonly_names=frozenset({
        "encoder_hidden_states",
        "audio_encoder_hidden_states",
      }),
      auxiliary_inputs=frozenset({
        "isolate_modalities",
        "spatio_temporal_guidance_blocks",
        "perturbation_mask",
      }),
      auxiliary_geometry_inputs=frozenset({"video_coords"}),
    ),
  )

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    # Same treatment as LTX-2: `audio_hidden_states` plays the `encoder_hidden_states` role of
    # Pattern_0, and the functor rewrites the keyword block call into the positional contract.
    forward_pattern=ForwardPattern.Pattern_0,
    patch_functor=LTX2PatchFunctor(),
    check_forward_pattern=False,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )
