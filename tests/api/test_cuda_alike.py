"""Tests for the CUDA-alike platform capability and device helper."""

import pytest
import torch

from cache_dit.platforms import current_platform, is_cuda_alike_device
from cache_dit.platforms.platform import CpuPlatform, CudaPlatform, MusaPlatform, NPUPlatform


def test_platform_cuda_alike_capability():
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


@pytest.mark.parametrize(
  "platform_cls,expected",
  [
    (CudaPlatform, True),
    (MusaPlatform, False),
    (CpuPlatform, False),
    (NPUPlatform, False),
  ],
)
def test_platform_cuda_capability_flags(platform_cls, expected):
  """Only CUDA reports CUDA-only FlashAttention, out_dtype mm and packed NVFP4 support."""
  assert platform_cls.supports_flash_attention() is expected
  assert platform_cls.supports_mixed_dtype_mm() is expected
  assert platform_cls.supports_packed_nvfp4() is expected


@pytest.mark.parametrize("mixed_mm_supported", [True, False])
def test_grouped_linear_cpu_rows_never_use_cuda_out_dtype_mm(monkeypatch, mixed_mm_supported):
  """CPU row-parallel tensors take the fp32 mm path even when platform reports CUDA capability."""
  from types import SimpleNamespace

  import torch.distributed as dist

  from cache_dit.models.pipelines.magi2.base_layers import Magi2BaseGroupedLinear

  tp_group = SimpleNamespace(world_size=2, rank=0, group=None)
  lin = Magi2BaseGroupedLinear(
    in_features=16,
    out_features=6,
    num_modality=2,
    dtype=torch.bfloat16,
    device="cpu",
    parallel_mode="row",
    tp_group=tp_group,
  )
  with torch.no_grad():
    weight_data = torch.randn(lin.weight.shape, generator=torch.Generator().manual_seed(0)) * 0.1
    lin.weight.copy_(weight_data.to(torch.bfloat16))

  mm_kwargs_seen = []
  original_mm = torch.mm

  def spy_mm(a, b, *args, **kwargs):
    mm_kwargs_seen.append(dict(kwargs))
    assert not kwargs.get("out_dtype"), f"unexpected out_dtype on CPU tensor: {kwargs}"
    return original_mm(a, b, *args, **kwargs)

  monkeypatch.setattr(current_platform, "supports_mixed_dtype_mm", lambda: mixed_mm_supported)
  monkeypatch.setattr(torch, "mm", spy_mm)
  monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)

  x = torch.randn(6, lin.local_in_features, dtype=torch.bfloat16)
  with torch.no_grad():
    out = lin(x, modality_dispatcher=[3, 3])

  w_fp32 = lin.weight.detach().float().view(2, 6, lin.local_in_features)
  expected_parts = [
    original_mm(x[:3].float(), w_fp32[0].t()),
    original_mm(x[3:].float(), w_fp32[1].t())
  ]
  expected = torch.cat(expected_parts, dim=0).to(torch.bfloat16)

  assert out.shape == (6, 6)
  assert out.dtype == torch.bfloat16
  assert torch.isfinite(out).all()
  assert len(mm_kwargs_seen) == 2
  assert torch.allclose(out.float(), expected.float(), atol=1e-2, rtol=1e-2)
