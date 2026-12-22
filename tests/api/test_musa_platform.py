"""MUSA platform detection and CUDA-alike routing tests.

These tests only run on available MUSA hardware. They verify that importing
`cache_dit` selects the MUSA platform instead of silently falling back to CPU
because `torch.cuda.is_available()` is false on MUSA.
"""

import pytest

# Resolve the platform from cache_dit; MUSA resolution imports torchada inline.
from cache_dit.platforms import current_platform
from cache_dit.platforms import is_cuda_alike_device
from cache_dit.platforms import resolve_current_platform_cls_qualname

import torch  # noqa: E402


def _is_musa_available() -> bool:
  return (hasattr(torch.version, "musa") and torch.version.musa is not None
          and torch.musa.is_available())


@pytest.mark.skipif(not _is_musa_available(), reason="requires available MUSA hardware")
def test_musa_platform_is_selected():
  assert (resolve_current_platform_cls_qualname() == "cache_dit.platforms.platform.MusaPlatform")
  assert current_platform.device_type == "musa"
  assert current_platform.dispatch_key == "MUSA"
  assert current_platform.dist_backend == "mccl"
  assert current_platform.full_dist_backend == "musa:mccl"
  assert current_platform.device_control_env_var == "MUSA_VISIBLE_DEVICES"


@pytest.mark.skipif(not _is_musa_available(), reason="requires available MUSA hardware")
def test_musa_device_is_cuda_alike():
  tensor = torch.empty(1, device="musa")
  assert is_cuda_alike_device(tensor) is True
  assert is_cuda_alike_device(tensor.device) is True
  assert current_platform.is_cuda_alike() is True


@pytest.mark.skipif(not _is_musa_available(), reason="requires available MUSA hardware")
def test_musa_platform_falls_back_to_cpu_without_torchada(monkeypatch):
  import builtins

  real_import = builtins.__import__

  def fail_torchada_import(name, *args, **kwargs):
    if name == "torchada":
      raise ImportError("simulated missing torchada")
    return real_import(name, *args, **kwargs)

  monkeypatch.setattr(builtins, "__import__", fail_torchada_import)
  assert (resolve_current_platform_cls_qualname() == "cache_dit.platforms.platform.CpuPlatform")
