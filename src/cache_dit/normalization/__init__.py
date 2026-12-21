"""Independent model normalization pass layer."""

from .base import (
  NormalizationContext,
  NormalizationPass,
  NormalizationToken,
  PassCapabilities,
)
from .contracts import (
  ModelTargetSpec,
  MOTIF_VIDEO_CP_PASS,
  NormalizedModelContract,
  NormalizationRecipe,
  PassRef,
  QWEN_IMAGE21_CACHE_PASS,
  QWEN_IMAGE21_CP_PASS,
  WAN_ANIMATE_2_CP_PASS,
)
from .guards import (
  NormalizationGuardError,
  SurfaceFingerprintMismatch,
  block_topology_digest,
  model_target_key,
  state_dict_key_digest,
  surface_fingerprint,
  surface_signature_baseline_digest,
  surface_signature_digest,
  target_from_model,
  validate_normalization_record,
  validate_stock_surface,
  validate_surface_compatibility,
  validate_target,
)
from .parallel import ensure_parallel_normalization
from .pipeline import ModelNormalizer, sync_normalization_record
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
  "MOTIF_VIDEO_CP_PASS",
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
  "surface_signature_baseline_digest",
  "surface_signature_digest",
  "sync_normalization_record",
  "target_from_model",
  "validate_normalization_record",
  "validate_stock_surface",
  "validate_surface_compatibility",
  "validate_target",
  "WAN_ANIMATE_2_CP_PASS",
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

# The v2-normalized surface passes carry only target metadata at import time; model imports happen
# lazily inside each pass's ``_canonicalize``.
from .passes import v2 as _v2_passes  # noqa: E402,F401

# Parallel-only v2 passes live in their model pass modules. Import failures from optional upstream
# packages are downgraded to the same compatibility warning used for Qwen-Image 2.1.
try:
  from .passes import motif_video as _motif_video_pass  # noqa: E402,F401
except ImportError as _exc:  # pragma: no cover - older diffusers compatibility
  _optional_root = (getattr(_exc, "name", None) or "").split(".", 1)[0]
  if _optional_root not in ("", "diffusers", "transformers", "torch"):
    raise
  _normalization_logger.warning(
    f"Built-in Motif-Video parallel v2 normalization pass is unavailable: {_exc}")

try:
  from .passes import wan_animate_2 as _wan_animate_2_pass  # noqa: E402,F401
except ImportError as _exc:  # pragma: no cover - older diffusers compatibility
  _optional_root = (getattr(_exc, "name", None) or "").split(".", 1)[0]
  if _optional_root not in ("", "diffusers", "transformers", "torch"):
    raise
  _normalization_logger.warning(
    f"Built-in Wan-Animate-2 parallel v2 normalization pass is unavailable: {_exc}")
