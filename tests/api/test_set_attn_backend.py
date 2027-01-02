import torch

import cache_dit.caching as caching
from diffusers.models.modeling_utils import ModelMixin

from cache_dit.attention import set_attn_backend
from cache_dit.attention.backends.register import _AttnBackend


class _DummyDiffusersModule(ModelMixin):

  def __init__(self):
    super().__init__()
    self.backends: list[str] = []

  def set_attention_backend(self, backend: str) -> None:
    self.backends.append(backend)


class _DummyProcessor(torch.nn.Module):

  def __init__(self):
    super().__init__()


class _DummyAttentionModule(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.processor = _DummyProcessor()
    self._attention_backend = None


class _DummyNonDiffusersTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.attn = _DummyAttentionModule()


def test_set_attn_backend_is_not_reexported_from_caching_module():
  assert not hasattr(caching, "set_attn_backend")


def test_set_attn_backend_uses_diffusers_api_when_available():
  module = _DummyDiffusersModule()

  set_attn_backend(module, _AttnBackend.NATIVE.value)

  assert module.backends == [_AttnBackend.NATIVE.value]


def test_set_attn_backend_is_noop_when_backend_is_none():
  module = _DummyDiffusersModule()

  set_attn_backend(module, None)

  assert module.backends == []


def test_set_attn_backend_keeps_diffusers_only_backend_strings():
  module = _DummyDiffusersModule()

  set_attn_backend(module, "flash")

  assert module.backends == ["flash"]


def test_set_attn_backend_falls_back_to_local_attention_backend_attr():
  module = _DummyNonDiffusersTransformer()

  set_attn_backend(module, _AttnBackend.NATIVE.value)

  assert module.attn._attention_backend == _AttnBackend.NATIVE.value
  assert module.attn.processor._attention_backend == _AttnBackend.NATIVE.value


def test_set_attn_backend_accepts_cache_dit_flash_backend_for_local_modules():
  module = _DummyNonDiffusersTransformer()

  set_attn_backend(module, _AttnBackend.FLASH.value)

  assert module.attn._attention_backend == _AttnBackend.FLASH.value
  assert module.attn.processor._attention_backend == _AttnBackend.FLASH.value


import pytest  # noqa: E402


def _deco_qkv(shape=(1, 128, 4, 128)):
  return [torch.zeros(shape, dtype=torch.bfloat16) for _ in range(3)]


def test_set_attn_backend_accepts_cache_dit_deco_backend_for_local_modules():
  module = _DummyNonDiffusersTransformer()

  set_attn_backend(module, _AttnBackend.DECO.value)

  assert module.attn._attention_backend == _AttnBackend.DECO.value
  assert module.attn.processor._attention_backend == _AttnBackend.DECO.value


def test_deco_backend_registers_the_full_contract_and_the_ring_gate():
  from cache_dit.attention.backends.register import (
    _AttnBackendRegistry,
    _RETURN_LSE_UNSUPPORTED_BACKENDS,
  )

  assert _AttnBackend.DECO.value == "deco"
  assert _AttnBackendRegistry.get_backend("deco") is not None
  assert {
    "query",
    "key",
    "value",
    "attn_mask",
    "dropout_p",
    "is_causal",
    "scale",
    "enable_gqa",
    "return_lse",
    "cp_gqa_strategy",
    "_cp_config",
  } <= _AttnBackendRegistry.get_supported_arg_names("deco")
  assert _AttnBackendRegistry.is_context_parallel_available("deco") is True
  assert _AttnBackendRegistry.supports_return_lse("deco") is False
  assert "deco" in _RETURN_LSE_UNSUPPORTED_BACKENDS
  assert _AttnBackendRegistry.get_constraints("deco") == []


def test_deco_backend_rejects_shapes_dtype_and_non_cuda_devices():
  from cache_dit.attention.backends import deco

  q, k, v = _deco_qkv()
  with pytest.raises(ValueError, match="expects \\(B, S, H, D\\)"):
    deco._deco_attention(q[0], k[0], v[0])
  with pytest.raises(ValueError, match="head_dim=128"):
    narrow = torch.zeros(1, 128, 4, 64, dtype=torch.bfloat16)
    deco._deco_attention(narrow, narrow, narrow)
  with pytest.raises(ValueError, match="requires BF16"):
    deco._deco_attention(q.float(), k.float(), v.float())
  with pytest.raises(ValueError, match="equal Q/K/V shapes"):
    other = torch.zeros(1, 64, 4, 128, dtype=torch.bfloat16)
    deco._deco_attention(q, other, other)
  with pytest.raises(ValueError, match="non-empty batch and sequence"):
    empty = torch.zeros(1, 0, 4, 128, dtype=torch.bfloat16)
    deco._deco_attention(empty, empty, empty)
  with pytest.raises(ValueError, match="one CUDA device"):
    deco._deco_attention(q, k, v)


def test_deco_backend_rejects_unsupported_options():
  from types import SimpleNamespace

  from cache_dit.attention.backends import deco

  q, k, v = _deco_qkv()
  with pytest.raises(ValueError, match="does not support attn_mask"):
    deco._deco_attention(q, k, v, attn_mask=torch.zeros(1, 128, 128, dtype=torch.bool))
  with pytest.raises(ValueError, match="does not support dropout"):
    deco._deco_attention(q, k, v, dropout_p=0.1)
  with pytest.raises(ValueError, match="non-causal"):
    deco._deco_attention(q, k, v, is_causal=True)
  with pytest.raises(ValueError, match="dense MHA"):
    deco._deco_attention(q, k, v, enable_gqa=True)
  with pytest.raises(ValueError, match="does not return LSE"):
    deco._deco_attention(q, k, v, return_lse=True)
  with pytest.raises(ValueError, match="GQA strategies"):
    deco._deco_attention(q, k, v, cp_gqa_strategy="replicate_kv_sequence")
  with pytest.raises(ValueError, match="pure Ulysses"):
    deco._deco_attention(q, k, v, _cp_config=SimpleNamespace(ring_degree=2))
  with pytest.raises(ValueError, match="default score scale"):
    deco._deco_attention(q, k, v, scale=0.5)


def test_deco_backend_requires_optional_packages(monkeypatch):
  import importlib.metadata
  import sys

  from cache_dit.attention.backends import deco

  real_version = importlib.metadata.version
  monkeypatch.setattr(deco, "_DECO_API", None)

  def missing_flashinfer(package):
    if package == "flashinfer-python":
      raise importlib.metadata.PackageNotFoundError(package)
    return real_version(package)

  monkeypatch.setattr(importlib.metadata, "version", missing_flashinfer)
  with pytest.raises(RuntimeError, match="requires `flashinfer-python`"):
    deco._load_deco_api()

  monkeypatch.setattr(
    importlib.metadata,
    "version",
    lambda package: "0.7.7" if package == "flashinfer-python" else real_version(package),
  )
  with pytest.raises(RuntimeError, match="flashinfer-python>=0.7.8"):
    deco._load_deco_api()

  monkeypatch.setattr(
    importlib.metadata,
    "version",
    lambda package: "4.7.9" if package == "nvidia-cutlass-dsl" else "0.7.8",
  )
  with pytest.raises(RuntimeError, match="nvidia-cutlass-dsl>=4.8.0"):
    deco._load_deco_api()

  monkeypatch.setattr(
    importlib.metadata,
    "version",
    lambda package: "0.7.8" if package == "flashinfer-python" else "4.8.1",
  )
  monkeypatch.setitem(sys.modules, "flashinfer.deco", None)
  with pytest.raises(RuntimeError, match="not importable"):
    deco._load_deco_api()


def test_deco_config_validates_pv_format_and_rank(monkeypatch):
  from cache_dit.attention.backends import deco

  monkeypatch.setattr(deco, "_DECO_CONFIG", {"pv_format": "fp8", "rank": 32})
  deco.set_deco_config(pv_format="fp8", rank=32)
  assert deco.get_deco_config() == {"pv_format": "fp8", "rank": 32}
  deco.set_deco_config()
  assert deco.get_deco_config() == {"pv_format": "fp8", "rank": 32}
  with pytest.raises(ValueError, match="must be one of") as rejected:
    deco.set_deco_config(pv_format="nvfp4")
  assert "not exposed" in str(rejected.value)
  assert deco.get_deco_config() == {"pv_format": "fp8", "rank": 32}
  with pytest.raises(ValueError, match="must be one of"):
    deco.set_deco_config(pv_format="fp16")
  for rank in (0, -1, True, "32"):
    with pytest.raises(ValueError, match="positive integer"):
      deco.set_deco_config(rank=rank)


def test_deco_runtime_config_validates_rank_against_offered_ranks(monkeypatch):
  from cache_dit.attention.backends import deco

  class _RankCheckingApi:

    def deco_attention_workspace_size(self,
                                      batch,
                                      seq_len,
                                      heads,
                                      device,
                                      pv_format=None,
                                      backend_options=None):
      rank = (backend_options or {}).get("rank", 32)
      if rank not in (32, ):
        raise ValueError(f"rank {rank!r} is not offered: the ranks of this target are (32,)")
      return 1024

  api = _RankCheckingApi()
  monkeypatch.setattr(deco, "_DECO_CONFIG", {"pv_format": "fp8", "rank": 32})
  monkeypatch.setattr(deco, "_DECO_VALIDATED_CONFIGS", set())
  assert deco._validate_runtime_config(api, torch.device("cpu")) == ("fp8", 32)
  deco.set_deco_config(rank=64)
  with pytest.raises(ValueError, match="rank 64"):
    deco._validate_runtime_config(api, torch.device("cpu"))

  class _NoImplApi:

    def deco_attention_workspace_size(self, *args, **kwargs):
      raise NotImplementedError("no DeCo attention kernels for this target")

  monkeypatch.setattr(deco, "_DECO_CONFIG", {"pv_format": "fp8", "rank": 32})
  monkeypatch.setattr(deco, "_DECO_VALIDATED_CONFIGS", set())
  with pytest.raises(ValueError, match="no DeCo attention kernels"):
    deco._validate_runtime_config(_NoImplApi(), torch.device("cpu"))


def test_deco_kernel_launch_reuses_workspace_and_counts_calls(monkeypatch):
  from cache_dit.attention.backends import deco

  class _FakeApi:

    def __init__(self):
      self.workspace_bytes = 64
      self.calls = []

    def deco_attention_workspace_size(self,
                                      batch,
                                      seq_len,
                                      heads,
                                      device,
                                      pv_format=None,
                                      backend_options=None):
      return self.workspace_bytes

    def deco_attention(self,
                       q,
                       k,
                       v,
                       out=None,
                       workspace=None,
                       pv_format=None,
                       backend_options=None):
      assert out is not None and workspace is not None
      assert workspace.dtype == torch.uint8
      for tensor in (q, k, v, out, workspace):
        assert tensor.data_ptr() % 256 == 0
      self.calls.append(
        (tuple(q.shape), pv_format, dict(backend_options
                                         or {}), workspace.data_ptr(), workspace.numel()))
      return out

  api = _FakeApi()
  monkeypatch.setattr(deco, "_DECO_API", api)
  deco._reset_deco_stats()
  try:
    q, k, v = (deco._aligned_tensor((1, 128, 4, 128), torch.bfloat16, torch.device("cpu"))
               for _ in range(3))
    out = deco._deco_kernel_launch(q, k, v, "fp8", 32)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert deco._get_deco_stats()["kernel_calls"] == 1
    assert deco._get_deco_stats()["workspace_reallocs"] == 1
    first = api.calls[-1]
    assert first[1:] == ("fp8", {"rank": 32}, first[3], 64)

    deco._deco_kernel_launch(q, k, v, "fp8", 32)
    assert deco._get_deco_stats()["kernel_calls"] == 2
    assert deco._get_deco_stats()["workspace_reallocs"] == 1
    assert api.calls[-1][3] == first[3]

    api.workspace_bytes = 256
    q2, k2, v2 = (deco._aligned_tensor((1, 256, 4, 128), torch.bfloat16, torch.device("cpu"))
                  for _ in range(3))
    deco._deco_kernel_launch(q2, k2, v2, "fp8", 32)
    assert deco._get_deco_stats()["workspace_reallocs"] == 2
    assert api.calls[-1][3] != first[3]
    assert api.calls[-1][4] == 256
  finally:
    deco._reset_deco_stats()


def test_deco_prepare_input_keeps_aligned_views_and_copies_the_rest():
  from cache_dit.attention.backends import deco

  deco._reset_deco_stats()
  try:
    aligned = deco._aligned_tensor((1, 128, 8, 128), torch.bfloat16, torch.device("cpu"))
    aligned.zero_()
    assert aligned.data_ptr() % 256 == 0
    assert deco._prepare_input(aligned) is aligned

    slice_view = aligned[:, :, :4, :]
    assert not slice_view.is_contiguous()
    assert deco._prepare_input(slice_view) is slice_view
    assert deco._get_deco_stats()["contiguous_copies"] == 0
    assert deco._get_deco_stats()["aligned_copies"] == 0

    transposed = slice_view.transpose(1, 2)
    copied = deco._prepare_input(transposed)
    assert copied.is_contiguous() and copied.shape == transposed.shape
    assert copied.data_ptr() % 256 == 0
    assert torch.equal(copied, transposed)
    assert deco._get_deco_stats()["contiguous_copies"] == 1

    flat = torch.zeros(128 * 4 * 128 + 64, dtype=torch.bfloat16)
    shift = 1 if flat.data_ptr() % 256 == 0 else 0
    misaligned = flat[shift:shift + 128 * 4 * 128].view(1, 128, 4, 128)
    assert misaligned.data_ptr() % 256 != 0
    realigned = deco._prepare_input(misaligned)
    assert realigned is not misaligned
    assert realigned.data_ptr() % 256 == 0
    assert torch.equal(realigned, misaligned)
    assert deco._get_deco_stats()["aligned_copies"] == 1
  finally:
    deco._reset_deco_stats()


def test_deco_capture_guard_requires_an_eager_warmup(monkeypatch):
  from cache_dit.attention.backends import deco

  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
  monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
  deco._reset_deco_stats()
  try:
    shape = (1, 128, 24, 128)
    with pytest.raises(RuntimeError, match="run the same shape"):
      deco._capture_guard(torch.device("cuda", 0), "fp8", 32, shape)
    deco._DECO_WARMED.add((0, "fp8", 32, shape))
    deco._capture_guard(torch.device("cuda", 0), "fp8", 32, shape)
  finally:
    deco._reset_deco_stats()
