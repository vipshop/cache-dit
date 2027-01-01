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


@pytest.mark.skipif(not _is_musa_available(), reason="requires available MUSA hardware")
def test_musa_vsa_auto_uses_gather_and_rejects_flex():
  from cache_dit.attention.vsa_h3 import (
    vsa_h3_attention,
    vsa_h3_attention_reference,
    vsa_h3_impl,
  )
  from cache_dit.attention.vsa_h3_geometry import build_vsa_h3_meta

  assert vsa_h3_impl("auto") == "gather"
  with pytest.raises(ValueError, match="CUDA-only"):
    vsa_h3_impl("flex")

  device = torch.device("musa")
  meta = build_vsa_h3_meta((9, 5), (4, 8, 8), device, sparsity=0.9)
  shape = (1, meta.total_seq_length, 4, 32)
  generator = torch.Generator(device="cpu").manual_seed(0)
  q, k, v = (torch.randn(shape, generator=generator).to(device, torch.float32) for _ in range(3))
  gate = torch.randn(shape, generator=generator).to(device, torch.float32) * 0.1
  reference = vsa_h3_attention_reference(q, k, v, meta, gate=gate, sparsity=0.9)
  out = vsa_h3_attention(q, k, v, meta, gate=gate, sparsity=0.9, impl="auto")
  assert (out - reference).abs().max().item() < 5e-3


@pytest.mark.skipif(not _is_musa_available(), reason="requires available MUSA hardware")
def test_musa_anyflow_far_causal_flex_is_rejected():
  from cache_dit.distributed.transformers.anyflow import _patch_anyflow_far_causal_backend

  class AnyFlowFARTransformer:
    pass

  with pytest.raises(ValueError, match="FlexAttention"):
    _patch_anyflow_far_causal_backend(AnyFlowFARTransformer())


@pytest.mark.skipif(not _is_musa_available(), reason="requires available MUSA hardware")
def test_musa_pixelumm_local_attention_is_disabled():
  from cache_dit.models.pipelines.hy_nomas.components import local_attention_layout

  # FlexAttention's sliding-tile local layout is CUDA-only; MUSA uses full SDPA instead.
  assert local_attention_layout((1, 32, 32), 8, torch.device("musa")) is None
  assert local_attention_layout((1, 32, 32), 8, "musa") is None


@pytest.mark.skipif(not _is_musa_available(), reason="requires available MUSA hardware")
def test_musa_layerwise_cpu_offload_prefetches_and_runs():
  from torch import nn

  from cache_dit.offload import layerwise_cpu_offload

  class Block(nn.Module):

    def __init__(self, dim=64):
      super().__init__()
      self.norm = nn.LayerNorm(dim)
      self.to_q = nn.Linear(dim, dim)
      self.to_k = nn.Linear(dim, dim)
      self.to_v = nn.Linear(dim, dim)
      self.to_out = nn.Linear(dim, dim)

    def forward(self, hidden_states):
      hidden_states = self.norm(hidden_states)
      query = self.to_q(hidden_states)
      key = self.to_k(hidden_states)
      value = self.to_v(hidden_states)
      attended = torch.softmax(query @ key.transpose(-1, -2) /
                               (query.shape[-1] ** 0.5), dim=-1) @ value
      return self.to_out(attended)

  class ProbeModel(nn.Module):

    def __init__(self, dim=64):
      super().__init__()
      self.block = Block(dim)

    def forward(self, hidden_states):
      return self.block(hidden_states)

  torch.manual_seed(123)
  model = ProbeModel().to("musa").eval()
  observed_next_devices = []
  handle = layerwise_cpu_offload(
    model,
    module_names=["block.to_q", "block.to_k", "block.to_v", "block.to_out"],
    onload_device="musa",
    async_transfer=True,
  )
  capture = model.block.to_q.register_forward_pre_hook(
    lambda _module, _args: observed_next_devices.append(model.block.to_k.weight.device.type))
  try:
    with torch.inference_mode():
      output = model(torch.randn(2, 8, 64, device="musa"))
    torch.musa.synchronize()
  finally:
    capture.remove()
    handle.remove()

  assert handle.async_transfer is True
  assert len(handle._onload_copy_streams) == 1
  assert len(handle._offload_copy_streams) == 1
  assert observed_next_devices == ["musa"]
  assert output.device.type == "musa"
  assert bool(torch.isfinite(output).all().item())


def test_cuda_alike_device_routing_without_hardware(monkeypatch):
  """The routing helper must classify CUDA-alike devices without a GPU."""
  from cache_dit.platforms import is_cuda_alike_device

  assert is_cuda_alike_device("cuda") is True
  assert is_cuda_alike_device("musa") is True
  assert is_cuda_alike_device("cpu") is False
  assert is_cuda_alike_device("cuda:0") is True
  assert is_cuda_alike_device("musa:0") is True
