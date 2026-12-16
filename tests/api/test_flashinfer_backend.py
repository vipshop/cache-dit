"""Registration, validation, and vendor contract tests for FlashInfer FA2."""

import sys
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.attention_dispatch import AttentionBackendName, _AttentionBackendRegistry

from cache_dit.attention.backends import flashinfer as flashinfer_backend
from cache_dit.attention.backends.register import _AttnBackend, _AttnBackendRegistry, _dispatch_attention_fn
from cache_dit.attention.diffusers_bridge import _register_cache_dit_attn_backends_to_diffusers
from cache_dit.config_specs import resolve_attn_params
from cache_dit.distributed.context_parallel.config import _ContextParallelConfig


def test_flashinfer_backend_is_explicitly_registered_for_context_parallel():
  backend = _AttnBackendRegistry.get_backend(_AttnBackend.FLASHINFER)
  assert backend is flashinfer_backend._flashinfer_attention
  assert _AttnBackendRegistry.is_context_parallel_available(_AttnBackend.FLASHINFER)
  assert resolve_attn_params({"type": "flashinfer"}) == ("flashinfer", {})


def test_diffusers_bridge_registers_flashinfer_opt_in():
  registered = _register_cache_dit_attn_backends_to_diffusers()
  backend = AttentionBackendName("flashinfer")
  assert "flashinfer" in registered
  assert callable(_AttentionBackendRegistry._backends[backend])
  assert _AttentionBackendRegistry._is_context_parallel_available(backend)


@pytest.mark.parametrize("option,value,message", [
  ("attn_mask", torch.zeros(1, 1, 4, 4), "attn_mask"),
  ("dropout_p", 0.1, "dropout"),
  ("is_causal", True, "non-causal"),
  ("enable_gqa", True, "dense MHA"),
  ("return_lse", True, "return_lse"),
  ("cp_gqa_strategy", "replicate_kv_sequence", "CP GQA"),
])
def test_flashinfer_rejects_unsupported_options(option, value, message):
  query = torch.empty(1, 4, 2, 64, dtype=torch.bfloat16)
  kwargs = {option: value}
  with pytest.raises(ValueError, match=message):
    flashinfer_backend._flashinfer_attention(query, query, query, **kwargs)


def test_flashinfer_rejects_b2_before_vendor_dispatch():
  query = torch.empty(2, 4, 2, 64, dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="requires B=1"):
    flashinfer_backend._flashinfer_attention(query, query, query)


def test_flashinfer_rejects_cpu_tensors():
  query = torch.empty(1, 4, 2, 64, dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="CUDA"):
    flashinfer_backend._flashinfer_attention(query, query, query)


def test_flashinfer_rejects_ring_before_vendor_dispatch():
  query = torch.empty(1, 4, 2, 64, dtype=torch.bfloat16)
  cp_config = _ContextParallelConfig(ring_degree=2, ulysses_degree=1)
  with pytest.raises(ValueError, match="pure Ulysses"):
    flashinfer_backend._flashinfer_attention(query, query, query, _cp_config=cp_config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensors are required")
def test_flashinfer_adapter_calls_fa2_with_strided_three_dimensional_nhd(monkeypatch):
  recorded = {}

  def fake_prefill(query, key, value, **kwargs):
    recorded.update(shape=tuple(query.shape),
                    stride=query.stride(),
                    contiguous=query.is_contiguous(),
                    kwargs=kwargs)
    return query.clone()

  monkeypatch.setattr(flashinfer_backend, "_load_flashinfer",
                      lambda: SimpleNamespace(single_prefill_with_kv_cache=fake_prefill))
  packed = torch.randn(8, 3, 4, 64, device="cuda", dtype=torch.bfloat16)
  query, key, value = (packed[:, index].unsqueeze(0) for index in range(3))
  with torch.no_grad():
    out = _dispatch_attention_fn(query, key, value, scale=0.125, backend="flashinfer")
  assert out.shape == query.shape
  assert recorded["shape"] == (8, 4, 64)
  assert recorded["stride"] == (3 * 4 * 64, 64, 1)
  assert not recorded["contiguous"]
  assert recorded["kwargs"]["backend"] == "fa2"
  assert recorded["kwargs"]["kv_layout"] == "NHD"
  assert recorded["kwargs"]["sm_scale"] == 0.125
  assert recorded["kwargs"]["causal"] is False
  assert recorded["kwargs"]["return_lse"] is False


def test_flashinfer_unavailable_raises_loudly(monkeypatch):
  monkeypatch.setitem(sys.modules, "flashinfer", None)
  query = torch.empty(1, 4, 2, 64, dtype=torch.bfloat16)
  with pytest.raises(RuntimeError, match="compatible flashinfer"):
    flashinfer_backend._flashinfer_prefill(query, query, query, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_real_flashinfer_strided_nhd_matches_contiguous(dtype):
  pytest.importorskip("flashinfer")
  packed = torch.randn(32, 3, 4, 64, device="cuda", dtype=dtype)
  query, key, value = (packed[:, index].unsqueeze(0) for index in range(3))
  actual = flashinfer_backend._flashinfer_attention(query, key, value)
  expected = flashinfer_backend._flashinfer_attention(query.contiguous(), key.contiguous(),
                                                      value.contiguous())
  assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype,atol", [(torch.bfloat16, 0.02), (torch.float16, 0.005)])
@pytest.mark.parametrize("head_dim,seq_local", [(64, 200), (128, 256), (128, 1024)])
def test_real_flashinfer_matches_independent_sdpa_reference(dtype, atol, head_dim, seq_local):
  pytest.importorskip("flashinfer")
  torch.manual_seed(700)
  query = torch.randn(1, seq_local, 4, head_dim, device="cuda", dtype=dtype)
  key, value = torch.randn_like(query), torch.randn_like(query)
  actual = flashinfer_backend._flashinfer_attention(query, key, value)
  expected = torch.nn.functional.scaled_dot_product_attention(query.transpose(1, 2),
                                                              key.transpose(1, 2),
                                                              value.transpose(1,
                                                                              2)).transpose(1, 2)
  torch.testing.assert_close(actual, expected, rtol=0.02, atol=atol)
