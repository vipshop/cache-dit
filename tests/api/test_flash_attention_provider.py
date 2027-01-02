"""FlashAttention provider selection tests that do not require accelerator hardware."""

import sys
import tomllib
import types
from pathlib import Path
from types import SimpleNamespace

import torch
from cache_dit.platforms import platform


def _set_musa_version(monkeypatch):
  monkeypatch.setattr(torch.version, "musa", "5.2.0", raising=False)


def test_musa_flash_attention_uses_mate_wrapper(monkeypatch):
  _set_musa_version(monkeypatch)
  provider = lambda *args, **kwargs: None
  module = types.ModuleType("flash_attn_interface")
  module.flash_attn_varlen_func = provider
  monkeypatch.setitem(sys.modules, "flash_attn_interface", module)

  assert platform.MusaPlatform.supports_flash_attention() is True
  assert platform.get_flash_attention_varlen_func() is provider


def test_musa_extra_declares_provider_distributions():
  project_root = Path(__file__).parents[2]
  with (project_root / "pyproject.toml").open("rb") as pyproject:
    musa_requirements = tomllib.load(pyproject)["project"]["optional-dependencies"][
      "musa"
    ]
  assert "mate==0.2.9" in musa_requirements
  assert "flash_attn_3==0.2.9+musa" in musa_requirements


def test_musa_flash_attention_fails_closed_when_wrapper_is_missing(monkeypatch):
  _set_musa_version(monkeypatch)
  monkeypatch.setattr(platform, "_musa_flash_attention_provider", lambda: None)

  assert platform.MusaPlatform.supports_flash_attention() is False
  assert platform.get_flash_attention_varlen_func() is None


def test_cuda_flash_attention_keeps_upstream_provider(monkeypatch):
  monkeypatch.setattr(torch.version, "musa", None, raising=False)
  provider = lambda *args, **kwargs: None
  module = types.ModuleType("flash_attn")
  module.flash_attn_varlen_func = provider
  monkeypatch.setitem(sys.modules, "flash_attn", module)

  assert platform.CudaPlatform.supports_flash_attention() is True
  assert platform.get_flash_attention_varlen_func() is provider


def test_magi2_accepts_mate_output_and_lse_tuple(monkeypatch):
  from cache_dit.models.pipelines.magi2 import layers

  calls = []

  def provider(q, k, v, *args, **kwargs):
    calls.append(kwargs)
    return q, torch.zeros(q.shape[1], q.shape[0], dtype=torch.float32)

  monkeypatch.setattr(
    layers,
    "current_platform",
    SimpleNamespace(supports_flash_attention=lambda: True),
  )
  monkeypatch.setattr(layers, "is_cuda_alike_device", lambda _device: True)
  monkeypatch.setattr(layers, "get_flash_attention_varlen_func", lambda: provider)
  q = torch.randn((4, 2, 8), dtype=torch.bfloat16)
  cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)

  output = layers.varlen_attention_with_sink(
    q,
    q,
    q,
    cu_seqlens_q=cu_seqlens,
    cu_seqlens_k=cu_seqlens,
    max_seqlen_q=4,
    max_seqlen_k=4,
  )

  torch.testing.assert_close(output, q)
  assert calls[0]["return_attn_probs"] is True
  assert "dropout_p" not in calls[0]
