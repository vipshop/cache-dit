# torchada must be imported before Torch ecosystem modules capture CUDA symbols.
# Keep this lazy so CPU and CUDA installations do not require torchada.
import importlib
from typing import TYPE_CHECKING

try:
  import torchada  # noqa: F401
except ImportError:
  torchada = None

import torch

from .platform import (  # noqa: F401
  BasePlatform, CudaPlatform, CpuPlatform, MusaPlatform, NPUPlatform, is_cuda_alike_device,
)


def resolve_obj_by_qualname(qualname: str) -> BasePlatform:
  """Resolve an object by its fully-qualified class name.

  :param qualname: Fully-qualified object path such as `cache_dit.platforms.platform.CudaPlatform`.
  :returns: The resolved platform class or object.
  """
  module_name, obj_name = qualname.rsplit(".", 1)
  module = importlib.import_module(module_name)
  return getattr(module, obj_name)


def resolve_current_platform_cls_qualname() -> str:
  if torch.cuda.is_available():
    return "cache_dit.platforms.platform.CudaPlatform"
  if (hasattr(torch.version, "musa") and torch.version.musa is not None
      and torch.musa.is_available()):
    # Re-import through the normal import hook so embedders and tests that
    # intentionally hide torchada receive the safe CPU fallback.
    try:
      import torchada as _torchada  # noqa: F401
    except ImportError:
      return "cache_dit.platforms.platform.CpuPlatform"

    return "cache_dit.platforms.platform.MusaPlatform"
  try:
    import torch_npu  # type: ignore  # noqa

    return "cache_dit.platforms.platform.NPUPlatform"
  except ImportError:
    return "cache_dit.platforms.platform.CpuPlatform"


_current_platform: BasePlatform = None

if TYPE_CHECKING:
  current_platform: BasePlatform


def __getattr__(name: str):
  if name == "current_platform":
    global _current_platform
    if _current_platform is None:
      platform_cls_qualname = resolve_current_platform_cls_qualname()
      _current_platform = resolve_obj_by_qualname(platform_cls_qualname)()
    return _current_platform
  elif name in globals():
    return globals()[name]
  else:
    raise AttributeError(f"No attribute named '{name}' exists in {__name__}.")


def __setattr__(name: str, value):
  if name == "current_platform":
    global _current_platform
    _current_platform = value
  elif name in globals():
    globals()[name] = value
  else:
    raise AttributeError(f"No attribute named '{name}' exists in {__name__}.")


__all__ = ["BasePlatform", "current_platform", "is_cuda_alike_device"]
