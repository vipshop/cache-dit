"""Tests for the CUDA-alike platform capability and device helper."""

import pytest
import torch

from cache_dit.platforms import current_platform, is_cuda_alike_device
from cache_dit.platforms.platform import BasePlatform, CpuPlatform, CudaPlatform, MusaPlatform, NPUPlatform


def test_platform_cuda_alike_capability():
  assert BasePlatform.is_cuda_alike() is False
  assert CudaPlatform.is_cuda_alike() is True
  assert MusaPlatform.is_cuda_alike() is True
  assert CpuPlatform.is_cuda_alike() is False
  assert NPUPlatform.is_cuda_alike() is False


def test_current_platform_cuda_alike_matches_device_type():
  expected = current_platform.device_type in ("cuda", "musa")
  assert current_platform.is_cuda_alike() is expected


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "musa", "musa:1"])
def test_is_cuda_alike_device_accepts_cuda_and_musa(device):
  assert is_cuda_alike_device(device) is True


@pytest.mark.parametrize("device", ["cpu", "cpu:0", "npu", "npu:0", "meta"])
def test_is_cuda_alike_device_rejects_other_devices(device):
  assert is_cuda_alike_device(device) is False


def test_is_cuda_alike_device_handles_cpu_tensor_and_device():
  tensor = torch.empty(0)
  assert is_cuda_alike_device(tensor) is False
  assert is_cuda_alike_device(tensor.device) is False
