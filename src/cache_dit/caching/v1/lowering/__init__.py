"""Compatibility layer for legacy v1 ``PatchFunctor`` APIs.

All model-specific transformations live in :mod:`cache_dit.normalization.passes`. This package
only keeps the old public classes and forwarding semantics.

TODO(cache-dit v2.0.0): Remove this package together with ``PatchFunctor``,
``BlockAdapter.patch_functor`` and
:class:`cache_dit.normalization.passes._legacy.LegacyCacheNormalizer`. Migrate model adapters,
CLI/distributed callers and tests to :mod:`cache_dit.normalization` first.
"""

import importlib
import importlib.util

from .functor_base import PatchFunctor

from ....logger import init_logger

logger = init_logger(__name__)

_LEGACY_MAP = {
  "BriaFiboPatchFunctor": ("bria_fibo", "BriaFiboCacheNormalizer"),
  "BriaFibo2PatchFunctor": ("bria_fibo2", "BriaFibo2CacheNormalizer"),
  "ChromaPatchFunctor": ("chroma", "ChromaCacheNormalizer"),
  "Cosmos3OmniPatchFunctor": ("cosmos3", "Cosmos3OmniCacheNormalizer"),
  "DiTPatchFunctor": ("dit", "DiTCacheNormalizer"),
  "ErnieImagePatchFunctor": ("ernie_image", "ErnieImageCacheNormalizer"),
  "FluxPatchFunctor": ("flux", "FluxCacheNormalizer"),
  "GlmImagePatchFunctor": ("glm_image", "GlmImageCacheNormalizer"),
  "HiDreamPatchFunctor": ("hidream", "HiDreamCacheNormalizer"),
  "HunyuanDiTPatchFunctor": ("hunyuan_dit", "HunyuanDiTCacheNormalizer"),
  "LTX2PatchFunctor": ("ltx2", "LTX2CacheNormalizer"),
  "MotifVideoPatchFunctor": ("motif_video", "MotifVideoCacheNormalizer"),
  "QwenImage21PatchFunctor": ("qwen_image21", "QwenImage21CacheNormalizer"),
  "QwenImageControlNetPatchFunctor":
  ("qwen_image_controlnet", "QwenImageControlNetCacheNormalizer"),
  "SanaWMRefinerPatchFunctor": ("sana_wm_refiner", "SanaWMRefinerCacheNormalizer"),
  "WanAnimate2PatchFunctor": ("wan_animate_2", "WanAnimate2CacheNormalizer"),
  "WanVACEPatchFunctor": ("wan_vace", "WanVACECacheNormalizer"),
  "ZImageControlNetPatchFunctor": ("zimage_controlnet", "ZImageControlNetCacheNormalizer"),
}


class ImportErrorPatchFunctor(PatchFunctor):

  def _apply(self, transformer, *args, **kwargs):
    raise ImportError("This PatchFunctor requires latest diffusers to be installed. "
                      "Please install diffusers from source.")


def _build_legacy_functor(name: str, module_name: str, pass_name: str):
  passes_package = importlib.util.resolve_name("....normalization.passes", __package__)
  module = importlib.import_module(f".{module_name}", package=passes_package)
  pass_cls = getattr(module, pass_name)

  def _apply(self, transformer, *args, **kwargs):
    return self.normalizer_cls().legacy_apply(transformer, *args, **kwargs)

  return type(
    name,
    (PatchFunctor, ),
    {
      "normalizer_cls": pass_cls,
      "_apply": _apply,
      "__module__": __name__,
      "__doc__": f"Compatibility forwarding for :class:`{pass_cls.__module__}.{pass_name}`.",
    },
  )


def __getattr__(name: str):
  entry = _LEGACY_MAP.get(name)
  if entry is None:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  try:
    functor = _build_legacy_functor(name, *entry)
  except ImportError as exc:
    optional_root = (getattr(exc, "name", None) or "").split(".", 1)[0]
    if optional_root not in ("", "diffusers", "transformers", "torch"):
      raise
    logger.debug(f"Failed to import legacy lowering wrapper {name}: {exc}")
    return ImportErrorPatchFunctor
  globals()[name] = functor
  return functor


def __dir__():
  return sorted(__all__)


__all__ = ["PatchFunctor", "ImportErrorPatchFunctor", *_LEGACY_MAP]
