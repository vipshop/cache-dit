"""First-class cache-v2 normalization passes for models migrated from v1 PatchFunctor passes.

The legacy ``LegacyCacheNormalizer`` implementations under this package keep serving mode=v1.
The passes defined here instead describe a canonical block-I/O surface consumed by cache v2's
per-block dispatcher. Most models whose stock loop already matches the per-block contract only
need a registered surface declaration; models whose v1 functor moved loop-side work into blocks
override ``_canonicalize`` to port that work in a cache-hit-safe form.
"""

from typing import ClassVar, Optional

from ..base import NormalizationPass, NormalizationToken, PassCapabilities
from ..contracts import (
  ModelTargetSpec,
  MOTIF_VIDEO_CP_PASS,
  NormalizedModelContract,
  NormalizationRecipe,
  WAN_ANIMATE_2_CP_PASS,
)
from ..guards import (
  NormalizationGuardError,
  model_target_key,
  validate_stock_surface,
)
from ..registry import register_normalization_pass


def _target(module_path: str, qualified_class: str):
  return ModelTargetSpec(
    source_package=module_path.split(".", 1)[0],
    module_path=module_path,
    qualified_class=qualified_class,
  )


class V2NormalizedPass(NormalizationPass):
  """Base class for a versioned cache-v2 normalized surface pass."""

  source_module: ClassVar[str] = ""
  source_class: ClassVar[str] = ""
  surface_id: ClassVar[str] = ""
  surface_fields: ClassVar[dict] = {}
  capabilities = PassCapabilities(
    modes=frozenset({"v2-normalized"}),
    uses=frozenset({"cache"}),
    topology="preserve",
    reversible=False,
    state_dict_policy="unchanged",
  )

  @classmethod
  def build_target(cls) -> ModelTargetSpec:
    return _target(cls.source_module, cls.source_class)

  def surface_contract(self) -> NormalizedModelContract:
    """Return the complete normalized surface contract this pass declares.

    :returns: A contract carrying this pass's stream/scheduling semantics and required pass ref.
    """
    fields = dict(self.surface_fields)
    return NormalizedModelContract(
      surface_id=self.surface_id,
      required_passes=(self.ref, ),
      **fields,
    )

  def preflight(self, model, ctx) -> None:
    if getattr(model, "_is_patched", False):
      raise NormalizationGuardError(
        f"cannot apply v2 normalization pass {self.ref.name}@{self.ref.version} to a model "
        "rewritten by a legacy PatchFunctor.")
    if getattr(model, "_cache_dit_instrumentation", None) is not None:
      raise NormalizationGuardError(
        f"cannot apply v2 normalization pass {self.ref.name}@{self.ref.version} after cache "
        "instrumentation is installed.")
    validate_stock_surface(model)

  def apply(self, model, ctx) -> NormalizationToken:
    self._canonicalize(model, ctx)
    model._cache_dit_normalization_pass = self.ref
    return NormalizationToken(self.ref)

  def postflight(self, model, ctx, token) -> None:
    if getattr(model, "_cache_dit_normalization_pass", None) != self.ref:
      raise RuntimeError(f"normalizer {self.ref.name}@{self.ref.version} marker is missing.")
    if getattr(model, "_is_patched", False):
      raise NormalizationGuardError(
        f"v2 normalization pass {self.ref.name}@{self.ref.version} must not set `_is_patched`.")

  def _canonicalize(self, model, ctx) -> None:
    return None


_PASS_BY_TARGET = {}


def _register(cls):
  cls.target = cls.build_target()
  key = cls.target.key
  if key in _PASS_BY_TARGET:
    raise ValueError(f"duplicate v2 normalization pass for target {key}.")
  register_normalization_pass(cls)
  _PASS_BY_TARGET[key] = cls
  return cls


@_register
class DiTV2Normalizer(V2NormalizedPass):
  name = "dit.v2"
  version = 1
  source_module = "diffusers.models.transformers.dit_transformer_2d"
  source_class = "DiTTransformer2DModel"
  surface_id = "dit.v2"
  surface_fields = {
    "allowed_parallel_axes": frozenset({"cp_ulysses", "cp_ring"}),
  }


@_register
class FluxV2Normalizer(V2NormalizedPass):
  name = "flux.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_flux"
  source_class = "FluxTransformer2DModel"
  surface_id = "flux.v2"
  surface_fields = {
    "force_compute_inputs":
    frozenset({
      "controlnet_block_samples",
      "controlnet_single_block_samples",
    }),
    "allowed_parallel_axes":
    frozenset({"cp_ulysses", "cp_ring", "tp"}),
  }


@_register
class ChromaV2Normalizer(V2NormalizedPass):
  name = "chroma.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_chroma"
  source_class = "ChromaTransformer2DModel"
  surface_id = "chroma.v2"
  surface_fields = {
    "force_compute_inputs":
    frozenset({
      "controlnet_block_samples",
      "controlnet_single_block_samples",
    }),
    "allowed_parallel_axes":
    frozenset({"cp_ulysses", "cp_ring", "tp"}),
  }


@_register
class Cosmos3V2Normalizer(V2NormalizedPass):
  name = "cosmos3.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_cosmos3"
  source_class = "Cosmos3OmniTransformer"
  surface_id = "cosmos3.v2"
  surface_fields = {
    "hidden_name": "gen_seq",
    "encoder_name": "und_seq",
    "hidden_output_index": 1,
    "allowed_parallel_axes": frozenset(),
  }


@_register
class HiDreamV2Normalizer(V2NormalizedPass):
  name = "hidream.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_hidream_image"
  source_class = "HiDreamImageTransformer2DModel"
  surface_id = "hidream.v2"
  surface_fields = {
    "readonly_names": frozenset({"llama31_encoder_hidden_states"}),
    "allowed_parallel_axes": frozenset(),
  }

  def _canonicalize(self, model, ctx) -> None:
    from .hidream import apply_v2
    apply_v2(model)


@_register
class HunyuanDiTV2Normalizer(V2NormalizedPass):
  name = "hunyuan_dit.v2"
  version = 1
  source_module = "diffusers.models.transformers.hunyuan_transformer_2d"
  source_class = "HunyuanDiT2DModel"
  surface_id = "hunyuan_dit.v2"
  surface_fields = {
    "force_compute_inputs": frozenset({"controlnet_block_samples"}),
    "allowed_parallel_axes": frozenset({"tp"}),
  }


@_register
class QwenImageControlNetV2Normalizer(V2NormalizedPass):
  name = "qwen_image_controlnet.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_qwenimage"
  source_class = "QwenImageTransformer2DModel"
  surface_id = "qwen_image_controlnet.v2"
  surface_fields = {
    "force_compute_inputs":
    frozenset({
      "controlnet_block_samples",
      "controlnet_single_block_samples",
    }),
    "allowed_parallel_axes":
    frozenset({"cp_ulysses", "tp"}),
  }


@_register
class BriaFiboV2Normalizer(V2NormalizedPass):
  name = "bria_fibo.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_bria_fibo"
  source_class = "BriaFiboTransformer2DModel"
  surface_id = "bria_fibo.v2"
  surface_fields = {
    "allowed_parallel_axes": frozenset({"cp_ulysses", "tp"}),
  }

  def _canonicalize(self, model, ctx) -> None:
    from .bria_fibo import apply_v2
    apply_v2(model)


@_register
class BriaFibo2V2Normalizer(V2NormalizedPass):
  name = "bria_fibo2.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_bria_fibo2"
  source_class = "BriaFibo2Transformer2DModel"
  surface_id = "bria_fibo2.v2"
  surface_fields = {
    "hidden_name": "x",
    "encoder_name": None,
    "allowed_parallel_axes": frozenset({"cp_ulysses", "tp"}),
  }


@_register
class MotifVideoV2Normalizer(V2NormalizedPass):
  name = "motif_video.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_motif_video"
  source_class = "MotifVideoTransformer3DModel"
  surface_id = "motif_video.v2"
  surface_fields = {
    "allowed_parallel_axes": frozenset({"cp_ulysses", "tp"}),
    "required_passes_by_axis": (("cp_ulysses", MOTIF_VIDEO_CP_PASS), ),
  }


@_register
class ZImageControlNetV2Normalizer(V2NormalizedPass):
  name = "zimage_controlnet.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_z_image"
  source_class = "ZImageTransformer2DModel"
  surface_id = "zimage_controlnet.v2"
  surface_fields = {
    "hidden_name": "x",
    "encoder_name": None,
    "force_compute_inputs": frozenset({"controlnet_block_samples"}),
    "allowed_parallel_axes": frozenset({"cp_ulysses", "cp_ring", "tp"}),
  }


@_register
class GlmImageV2Normalizer(V2NormalizedPass):
  name = "glm_image.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_glm_image"
  source_class = "GlmImageTransformer2DModel"
  surface_id = "glm_image.v2"
  surface_fields = {
    "allowed_parallel_axes": frozenset({"tp"}),
    "allowed_kv_modes": frozenset({None, "write", "read", "skip"}),
    "force_compute_kv_modes": frozenset({"write"}),
    "kv_mode_input": "kv_caches",
    "kv_mode_attribute": "mode",
    "refresh_on_mode_transition": True,
    "refresh_kv_modes": frozenset({"read"}),
  }


@_register
class ErnieImageV2Normalizer(V2NormalizedPass):
  name = "ernie_image.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_ernie_image"
  source_class = "ErnieImageTransformer2DModel"
  surface_id = "ernie_image.v2"
  surface_fields = {
    "hidden_name": "x",
    "encoder_name": None,
    "allowed_parallel_axes": frozenset({"cp_ulysses", "tp"}),
  }


@_register
class LTX2V2Normalizer(V2NormalizedPass):
  name = "ltx2.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_ltx2"
  source_class = "LTX2VideoTransformer3DModel"
  surface_id = "ltx2.v2"
  surface_fields = {
    "encoder_name":
    "audio_hidden_states",
    "readonly_names":
    frozenset({
      "encoder_hidden_states",
      "audio_encoder_hidden_states",
    }),
    "auxiliary_inputs":
    frozenset({
      "isolate_modalities",
      "spatio_temporal_guidance_blocks",
      "perturbation_mask",
    }),
    "auxiliary_geometry_inputs":
    frozenset({"video_coords"}),
    "allowed_parallel_axes":
    frozenset({"cp_ulysses", "cp_ring", "tp"}),
  }


@_register
class SanaWMRefinerV2Normalizer(V2NormalizedPass):
  name = "sana_wm_refiner.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_sana_wm_refiner"
  source_class = "SanaWMLTX2RefinerTransformer3DModel"
  surface_id = "sana_wm_refiner.v2"
  surface_fields = {
    "allowed_parallel_axes":
    frozenset(),
    "allowed_kv_modes":
    frozenset({
      None,
      "inject",
      "capture_pre_rope",
      "inject_and_capture_post_rope",
    }),
    "force_compute_kv_modes":
    frozenset({
      "capture_pre_rope",
      "inject_and_capture_post_rope",
    }),
    "auxiliary_kv_modes":
    frozenset({"capture_pre_rope"}),
    "refresh_on_mode_transition":
    True,
  }


@_register
class WanAnimate2V2Normalizer(V2NormalizedPass):
  name = "wan_animate_2.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_wan_animate_2"
  source_class = "WanAnimate2Transformer3DModel"
  surface_id = "wan_animate_2.v2"
  surface_fields = {
    "encoder_name": None,
    "allow_conditional_skips": True,
    "allowed_kv_modes": frozenset({"extract", "cached"}),
    "force_compute_kv_modes": frozenset({"extract"}),
    "auxiliary_kv_modes": frozenset({"extract"}),
    "allowed_parallel_axes": frozenset({"cp_ulysses", "tp"}),
    "required_passes_by_axis": (("cp_ulysses", WAN_ANIMATE_2_CP_PASS), ),
  }

  def _canonicalize(self, model, ctx) -> None:
    from .wan_animate_2 import apply_v2
    apply_v2(model)


@_register
class WanVACEV2Normalizer(V2NormalizedPass):
  name = "wan_vace.v2"
  version = 1
  source_module = "diffusers.models.transformers.transformer_wan_vace"
  source_class = "WanVACETransformer3DModel"
  surface_id = "wan_vace.v2"
  surface_fields = {
    "allowed_parallel_axes": frozenset({"cp_ulysses", "cp_ring", "tp"}),
  }

  def _canonicalize(self, model, ctx) -> None:
    from .wan_vace import apply_v2
    apply_v2(model)


def v2_normalization_for_model(
    model) -> Optional[tuple[NormalizedModelContract, NormalizationRecipe]]:
  """Return the registered v2 normalization contract and recipe for a model, if any.

  :param model: Transformer module to resolve by its exact target key.
  :returns: ``(surface, recipe)`` or None when no v2 pass is registered for the target.
  """
  pass_cls = _PASS_BY_TARGET.get(model_target_key(model))
  if pass_cls is None:
    return None
  pass_obj = pass_cls()
  surface = pass_obj.surface_contract()
  return surface, NormalizationRecipe(surface=surface, passes=(pass_obj.ref, ))


def has_v2_normalization(model) -> bool:
  """Whether a model target has a registered v2 normalize pass."""
  return model_target_key(model) in _PASS_BY_TARGET
