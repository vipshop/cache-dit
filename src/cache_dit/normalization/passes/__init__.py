"""Built-in normalization passes, grouped by model name."""

from ..contracts import QWEN_IMAGE21_CACHE_PASS, QWEN_IMAGE21_CP_PASS

__all__ = [
  "QWEN_IMAGE21_CACHE_PASS",
  "QWEN_IMAGE21_CP_PASS",
  "QwenImage21CPNormalizer",
  "QwenImage21CacheNormalizer",
]


def __getattr__(name: str):
  if name == "QwenImage21CPNormalizer":
    from .qwen_image21 import QwenImage21CPNormalizer
    return QwenImage21CPNormalizer
  if name == "QwenImage21CacheNormalizer":
    from .qwen_image21 import QwenImage21CacheNormalizer
    return QwenImage21CacheNormalizer
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
