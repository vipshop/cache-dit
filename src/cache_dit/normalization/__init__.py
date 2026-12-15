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

# Built-in model passes are registered lazily so older diffusers builds can still import
# cache_dit without Qwen-Image 2.1 symbols. Import them when the optional dependency exists.
from ..logger import init_logger as _init_logger  # noqa: E402

_normalization_logger = _init_logger(__name__)
try:
  from . import passes as _passes  # noqa: E402,F401
except ImportError as _exc:  # pragma: no cover - older diffusers compatibility
  _normalization_logger.debug(f"Built-in normalization passes are unavailable: {_exc}")
