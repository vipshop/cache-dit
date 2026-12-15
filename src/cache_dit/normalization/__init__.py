"""Independent model normalization pass layer."""

from .base import (
  NormalizationContext,
  NormalizationPass,
  NormalizationToken,
  PassCapabilities,
)
from .contracts import (
  ModelTargetSpec,
  NormalizedModelContract,
  NormalizationRecipe,
  PassRef,
  QWEN_IMAGE21_CACHE_PASS,
  QWEN_IMAGE21_CP_PASS,
)
from .guards import (
  NormalizationGuardError,
  SurfaceFingerprintMismatch,
  block_topology_digest,
  model_target_key,
  state_dict_key_digest,
  surface_fingerprint,
  surface_signature_digest,
  target_from_model,
  validate_normalization_record,
  validate_stock_surface,
  validate_surface_compatibility,
  validate_target,
)
from .parallel import ensure_parallel_normalization
from .pipeline import ModelNormalizer
from .records import InstrumentationRecord, NormalizationRecord
from .registry import (
  NormalizationRegistry,
  get_default_registry,
  register_normalization_pass,
)

__all__ = [
  "InstrumentationRecord",
  "ModelNormalizer",
  "ModelTargetSpec",
  "NormalizationContext",
  "NormalizationGuardError",
  "NormalizationPass",
  "NormalizationRecipe",
  "NormalizationRecord",
  "NormalizationRegistry",
  "NormalizationToken",
  "NormalizedModelContract",
  "PassCapabilities",
  "PassRef",
  "QWEN_IMAGE21_CACHE_PASS",
  "QWEN_IMAGE21_CP_PASS",
  "SurfaceFingerprintMismatch",
  "block_topology_digest",
  "ensure_parallel_normalization",
  "get_default_registry",
  "model_target_key",
  "register_normalization_pass",
  "state_dict_key_digest",
  "surface_fingerprint",
  "surface_signature_digest",
  "target_from_model",
  "validate_normalization_record",
  "validate_stock_surface",
  "validate_surface_compatibility",
  "validate_target",
]

# Built-in model passes are loaded lazily so older diffusers builds can still import
# cache_dit without Qwen-Image 2.1 symbols. Only optional upstream dependency failures are
# downgraded; any other import error is a real defect and must surface.
from ..logger import init_logger as _init_logger  # noqa: E402

_normalization_logger = _init_logger(__name__)
try:
  from .passes import qwen_image21 as _qwen_image21  # noqa: E402,F401
except ImportError as _exc:  # pragma: no cover - older diffusers compatibility
  _optional_root = (getattr(_exc, "name", None) or "").split(".", 1)[0]
  if _optional_root not in ("", "diffusers", "transformers", "torch"):
    raise
  _normalization_logger.warning(
    f"Built-in Qwen-Image 2.1 normalization passes are unavailable: {_exc}")
