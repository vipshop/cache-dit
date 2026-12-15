"""Deprecated compatibility facade for legacy v1 PatchFunctor classes.

New code must use ``cache_dit.normalization`` or ``cache_dit.caching.v1.lowering``.
This module will be removed after cache-dit v2.0.0.
"""

import warnings

from ...logger import init_logger
from ..v1.lowering import ImportErrorPatchFunctor

logger = init_logger(__name__)

_DEPRECATION_MESSAGE = (
  "cache_dit.caching.patch_functors is deprecated and will be removed after cache-dit v2.0.0. "
  "Use cache_dit.normalization for shared normalization passes or "
  "cache_dit.caching.v1.lowering for v1 stack-collapse lowering.")

_EXPORTS = {
  "PatchFunctor",
  "DiTPatchFunctor",
  "FluxPatchFunctor",
  "ChromaPatchFunctor",
  "Cosmos3OmniPatchFunctor",
  "HiDreamPatchFunctor",
  "HunyuanDiTPatchFunctor",
  "QwenImageControlNetPatchFunctor",
  "QwenImage21PatchFunctor",
  "WanVACEPatchFunctor",
  "WanAnimate2PatchFunctor",
  "LTX2PatchFunctor",
  "BriaFiboPatchFunctor",
  "BriaFibo2PatchFunctor",
  "MotifVideoPatchFunctor",
  "ZImageControlNetPatchFunctor",
  "GlmImagePatchFunctor",
  "ErnieImagePatchFunctor",
  "SanaWMRefinerPatchFunctor",
}


def __getattr__(name: str):
  if name == "ImportErrorPatchFunctor":
    return ImportErrorPatchFunctor
  if name not in _EXPORTS:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=3)
  from ..v1 import lowering as _lowering

  value = getattr(_lowering, name)
  globals()[name] = value
  return value


def __dir__():
  return sorted(__all__)


__all__ = list(_EXPORTS)
