"""End-to-end GPU tests for the fused SVDQ-FP8 MLP chains and compile path."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from cache_dit import QuantizeConfig
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization.svdquant import fused_w8a8
from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_flux_block_forward
from cache_dit.quantization.svdquant.passes import apply_passes
from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear
from cache_dit.quantization.svdquant.wNa8 import _quantize_svdq_w8a8

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available()
  or torch.cuda.get_device_capability(0)[0] < 12,
  reason="SVDQ-FP8 fused chain requires the CUDA extension on an sm120+ device",
)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
  a = actual.double()
  e = expected.double()
  return ((a - e).norm() / e.norm().clamp_min(1e-12)).item()


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
  a = actual.double().flatten()
  e = expected.double().flatten()
  return (a @ e / (a.norm().clamp_min(1e-12) * e.norm().clamp_min(1e-12))).item()


# The Qwen fused pointwise kernels round through bf16 and keep the chain tolerance at 5e-3.
_QWEN_REL_TOL = 5e-3


def _quantize(linear: nn.Linear, rank: int, strategy: str = "identity") -> SVDQW8A8Linear:
  return _quantize_svdq_w8a8(linear,
                             None,
                             rank=rank,
                             smooth_strategy=strategy,
                             torch_dtype=torch.bfloat16,
                             device=linear.weight.device)


def _make_linear(in_features: int,
                 out_features: int,
                 *,
                 bias: bool = True,
                 seed: int = 0,
                 device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16) -> nn.Linear:
  gen = torch.Generator(device="cpu").manual_seed(seed)
  linear = nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
  with torch.no_grad():
    linear.weight.copy_(
      (torch.randn(out_features, in_features, generator=gen) / in_features ** 0.5).to(dtype))
    if bias:
      linear.bias.copy_((torch.randn(out_features, generator=gen) * 0.1).to(dtype))
  return linear


def _make_flux_feedforward(rank: int, strategy: str = "identity", seed: int = 0):
  from diffusers.models.attention import FeedForward

  ff = FeedForward(dim=256, dim_out=256, activation_fn="gelu-approximate").cuda().bfloat16()
  ff.eval()
  fc1 = _quantize(_make_linear(256, 1024, bias=True, seed=seed + 1), rank, strategy)
  fc2 = _quantize(_make_linear(1024, 256, bias=True, seed=seed + 2), rank, strategy)
  ff.net[0].proj = fc1
  ff.net[2] = fc2
  return ff


@pytest.mark.parametrize("rank,strategy", ((32, "identity"), (128, "identity"), (32, "weight")))
def test_flux_dual_gelu_mlp_fused_matches_unfused(rank, strategy):
  ff = _make_flux_feedforward(rank, strategy)
  gen = torch.Generator(device="cuda").manual_seed(5)
  x = torch.randn(1, 32, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  ref = ff(x)
  state_keys = tuple(ff.state_dict())
  assert apply_passes(ff, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 1}
  fused = ff(x)
  assert fused.shape == ref.shape
  assert _rel_l2(fused, ref) < 5e-3
  assert _cosine(fused, ref) > 0.999
  assert tuple(ff.state_dict()) == state_keys


def _make_flux_single_block(rank: int, strategy: str = "identity", seed: int = 0):
  from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

  block = FluxSingleTransformerBlock(dim=256, num_attention_heads=4, attention_head_dim=64)
  block = block.cuda().bfloat16().eval()
  block.proj_mlp = _quantize(_make_linear(256, 1024, bias=True, seed=seed + 11), rank, strategy)
  block.proj_out = _quantize(_make_linear(1280, 256, bias=True, seed=seed + 12), rank, strategy)
  return block


@pytest.mark.parametrize("rank,strategy", ((32, "identity"), (128, "identity"), (32, "weight")))
def test_flux_single_block_fused_matches_unfused(rank, strategy):
  block = _make_flux_single_block(rank, strategy)
  gen = torch.Generator(device="cuda").manual_seed(7)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  encoder = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  temb = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  enc_ref, hid_ref = block(hidden, encoder, temb, None, {})
  state_keys = tuple(block.state_dict())
  assert apply_passes(block, ["fused_gelu_proj"]) == {"fused_gelu_proj": 1}
  enc_fused, hid_fused = block(hidden, encoder, temb, None, {})
  assert enc_fused.shape == enc_ref.shape and hid_fused.shape == hid_ref.shape
  assert _rel_l2(enc_fused, enc_ref) < 5e-3
  assert _rel_l2(hid_fused, hid_ref) < 5e-3
  assert _cosine(hid_fused, hid_ref) > 0.999
  assert tuple(block.state_dict()) == state_keys


def _make_qwen_block(rank: int, strategy: str = "identity", seed: int = 0, device: str = "cuda"):
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock

  torch.manual_seed(seed + 500)
  block = QwenImage21TransformerBlock(dim=256,
                                      num_attention_heads=4,
                                      attention_head_dim=64,
                                      mlp_ratio=3)
  block = block.to(device=device, dtype=torch.bfloat16).eval()
  block.img_mlp.proj = _quantize(_make_linear(256, 768, bias=False, seed=seed + 21, device=device),
                                 rank, strategy)
  block.img_mlp.gate_layer = _quantize(
    _make_linear(256, 768, bias=False, seed=seed + 22, device=device), rank, strategy)
  block.img_mlp.out = _quantize(_make_linear(768, 256, bias=False, seed=seed + 23, device=device),
                                rank, strategy)
  return block


@pytest.mark.parametrize("rank,strategy", ((32, "identity"), (128, "identity"), (32, "weight")))
@pytest.mark.parametrize("use_mask", (False, True))
def test_qwen_block_fused_matches_unfused(rank, strategy, use_mask):
  block = _make_qwen_block(rank, strategy)
  gen = torch.Generator(device="cuda").manual_seed(9)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  modulation = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
  mask = (torch.rand(16, device="cuda", generator=gen) > 0.4) if use_mask else None
  ref = block(hidden, modulation, target_token_mask=mask)
  state_keys = tuple(block.state_dict())
  assert apply_passes(block, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  fused = block(hidden, modulation, target_token_mask=mask)
  assert fused.shape == ref.shape
  assert _rel_l2(fused, ref) < _QWEN_REL_TOL
  assert _cosine(fused, ref) > 0.999
  assert tuple(block.state_dict()) == state_keys
  assert not any(k.startswith("_svdq_merged") for k in state_keys)


def test_qwen_block_kv_caches_container_resolution():
  block = _make_qwen_block(32, "identity")
  apply_passes(block, ["fused_swiglu_mlp"])

  class _LayerCache:

    def __init__(self) -> None:
      self.seen = False

    def get_layer(self, idx):
      self.seen = True
      assert idx == 3
      return None

  container = _LayerCache()
  block._idx = 3
  gen = torch.Generator(device="cuda").manual_seed(13)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  modulation = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
  mask = torch.ones(16, dtype=torch.bool, device="cuda")
  out = block(hidden, modulation, target_token_mask=mask, kv_caches=container)
  assert container.seen
  assert out.shape == hidden.shape


def test_qwen_mlp_fullgraph_compile_matches_eager():
  block = _make_qwen_block(32, "identity")
  assert apply_passes(block, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  mlp = block.img_mlp
  gen = torch.Generator(device="cuda").manual_seed(15)
  x = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  with torch.inference_mode():
    eager = mlp(x)
    torch.compiler.reset()
    compiled = torch.compile(mlp, fullgraph=True)
    compiled(x)
    out = compiled(x)
    torch.cuda.synchronize()
  assert _rel_l2(out, eager) < 1e-4
  assert (out.view(torch.int16) == eager.view(torch.int16)).float().mean().item() > 0.99


def test_flux_mlp_fullgraph_compile_matches_eager():
  ff = _make_flux_feedforward(32, "identity")
  assert apply_passes(ff, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 1}
  gen = torch.Generator(device="cuda").manual_seed(17)
  x = torch.randn(1, 32, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  with torch.inference_mode():
    eager = ff(x)
    torch.compiler.reset()
    compiled = torch.compile(ff, fullgraph=True)
    compiled(x)
    out = compiled(x)
    torch.cuda.synchronize()
  assert _rel_l2(out, eager) < 1e-4


def test_qwen_merged_weights_built_after_cpu_to_cuda_and_load_refresh():
  fused = _make_qwen_block(32, "identity", seed=31, device="cpu")
  ref = _make_qwen_block(32, "identity", seed=31, device="cpu")
  apply_passes(fused, ["fused_swiglu_mlp"])
  assert getattr(fused.img_mlp.gate_layer, "_svdq_merged_ready", False) is False
  fused = fused.to("cuda")
  ref = ref.to("cuda")
  assert fused.img_mlp.gate_layer._svdq_merged_ready is True
  gen = torch.Generator(device="cuda").manual_seed(19)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  modulation = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
  out = fused(hidden, modulation)
  expected = ref(hidden, modulation)
  assert _rel_l2(out, expected) < _QWEN_REL_TOL

  other = _make_qwen_block(32, "identity", seed=77)
  ref_other = _make_qwen_block(32, "identity", seed=77)
  fused.load_state_dict(other.state_dict())
  out2 = fused(hidden, modulation)
  expected2 = ref_other(hidden, modulation)
  assert _rel_l2(out2, expected2) < _QWEN_REL_TOL


def test_qwen_merged_oom_falls_back_to_unfused(monkeypatch):
  block = _make_qwen_block(32, "identity")
  ref_block = _make_qwen_block(32, "identity")
  gen = torch.Generator(device="cuda").manual_seed(21)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  modulation = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
  expected = ref_block(hidden, modulation)

  def _boom(gate, up):
    raise RuntimeError("simulated out of memory")

  monkeypatch.setattr(fused_w8a8, "_build_merged_weights", _boom)
  assert apply_passes(block, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  assert getattr(block.img_mlp.gate_layer, "_svdq_merged_ready", False) is False
  out = block(hidden, modulation)
  assert _rel_l2(out, expected) < _QWEN_REL_TOL


def test_qwen_block_fused_attention_kv_cache_extract_and_cached():
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVLayerCache

  block = _make_qwen_block(32, "identity")
  _quantize_qwen_attention(block, 32, "identity")
  ref_block = copy.deepcopy(block)
  ref_block.eval()
  gen = torch.Generator(device="cuda").manual_seed(29)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  modulation = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
  mask = torch.zeros(16, dtype=torch.bool, device="cuda")
  mask[4:] = True
  angle = torch.rand(16, 32, device="cuda", generator=gen) * 6.28
  rotary = torch.polar(torch.ones(16, 32, device="cuda"), angle)
  key_valid = torch.ones(1, 16, dtype=torch.bool, device="cuda")
  segments = [(0, 4, True)]
  ref_cache = QwenImage21KVLayerCache()
  fused_cache = QwenImage21KVLayerCache()
  ref_extract = ref_block(hidden,
                          modulation,
                          rotary_emb=rotary,
                          target_token_mask=mask,
                          layer_cache=ref_cache,
                          kv_cache_mode="extract",
                          cache_write_slice=slice(0, 4),
                          segments=segments,
                          key_valid=key_valid)
  assert apply_passes(block, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  fused_extract = block(hidden,
                        modulation,
                        rotary_emb=rotary,
                        target_token_mask=mask,
                        layer_cache=fused_cache,
                        kv_cache_mode="extract",
                        cache_write_slice=slice(0, 4),
                        segments=segments,
                        key_valid=key_valid)
  assert _rel_l2(fused_extract, ref_extract) < _QWEN_REL_TOL
  assert torch.equal(fused_cache.k, ref_cache.k)
  assert torch.equal(fused_cache.v, ref_cache.v)
  target_hidden = hidden[:, 4:]
  target_mod = modulation[:, :]
  target_mask = mask[4:]
  ref_cached = ref_block(target_hidden,
                         target_mod,
                         rotary_emb=rotary[4:],
                         target_token_mask=target_mask,
                         layer_cache=ref_cache,
                         kv_cache_mode="cached")
  fused_cached = block(target_hidden,
                       target_mod,
                       rotary_emb=rotary[4:],
                       target_token_mask=target_mask,
                       layer_cache=fused_cache,
                       kv_cache_mode="cached")
  assert _rel_l2(fused_cached, ref_cached) < _QWEN_REL_TOL


def _quantize_qwen_attention(block, rank: int, strategy: str = "identity") -> None:
  attn = block.attn
  attn.to_q = _quantize(_make_linear(256, 256, bias=False, seed=61), rank, strategy)
  attn.to_k = _quantize(_make_linear(256, 256, bias=False, seed=62), rank, strategy)
  attn.to_v = _quantize(_make_linear(256, 256, bias=False, seed=63), rank, strategy)
  attn.to_out[0] = _quantize(_make_linear(256, 256, bias=False, seed=64), rank, strategy)


@pytest.mark.parametrize("use_segments", (False, True))
def test_qwen_block_fused_attention_and_qkv_sharing_matches_unfused(use_segments):
  block = _make_qwen_block(32, "identity")
  _quantize_qwen_attention(block, 32, "identity")
  gen = torch.Generator(device="cuda").manual_seed(23)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  modulation = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
  mask = torch.rand(16, device="cuda", generator=gen) > 0.4
  angle = torch.rand(16, 32, device="cuda", generator=gen) * 6.28
  rotary = torch.polar(torch.ones(16, 32, device="cuda"), angle)
  key_valid = torch.ones(1, 16, dtype=torch.bool, device="cuda")
  segments = [(0, 4, True), (4, 8, False)] if use_segments else None
  kwargs = dict(rotary_emb=rotary, target_token_mask=mask, segments=segments, key_valid=key_valid)
  ref = block(hidden, modulation, **kwargs)
  state_keys = tuple(block.state_dict())
  assert apply_passes(block, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  fused = block(hidden, modulation, **kwargs)
  assert fused.shape == ref.shape
  assert _rel_l2(fused, ref) < _QWEN_REL_TOL
  assert _cosine(fused, ref) > 0.999
  assert tuple(block.state_dict()) == state_keys


def _make_flux_double_block(rank: int, strategy: str = "identity", seed: int = 0):
  from diffusers.models.transformers.transformer_flux import FluxTransformerBlock

  torch.manual_seed(seed + 700)
  block = FluxTransformerBlock(dim=256, num_attention_heads=4, attention_head_dim=64)
  block = block.cuda().bfloat16().eval()
  for prefix, base_seed in (("ff", 71), ("ff_context", 73)):
    ff = getattr(block, prefix)
    ff.net[0].proj = _quantize(_make_linear(256, 1024, bias=True, seed=seed + base_seed), rank,
                               strategy)
    ff.net[2] = _quantize(_make_linear(1024, 256, bias=True, seed=seed + base_seed + 1), rank,
                          strategy)
  return block


@pytest.mark.parametrize("rank,strategy", ((32, "identity"), (128, "identity"), (32, "weight")))
def test_flux_double_block_fused_matches_unfused(rank, strategy):
  block = _make_flux_double_block(rank, strategy)
  gen = torch.Generator(device="cuda").manual_seed(27)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  encoder = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  temb = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  enc_ref, hid_ref = block(hidden, encoder, temb, None, {})
  state_keys = tuple(block.state_dict())
  assert apply_passes(block, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 2}
  assert block.forward.__func__ is fused_w8a8_flux_block_forward
  assert block._svdq_fused_mlp_pass == "fused_gelu_mlp"
  enc_fused, hid_fused = block(hidden, encoder, temb, None, {})
  assert enc_fused.shape == enc_ref.shape and hid_fused.shape == hid_ref.shape
  assert _rel_l2(enc_fused, enc_ref) < 5e-3
  assert _rel_l2(hid_fused, hid_ref) < 5e-3
  assert _cosine(hid_fused, hid_ref) > 0.999
  assert tuple(block.state_dict()) == state_keys
  assert apply_passes(block, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 0}


def test_quantize_api_fused_mlp_flow_cpu_to_cuda():
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21SwiGLUFeedForward

  torch.manual_seed(3)
  model = QwenImage21SwiGLUFeedForward(hidden_size=256, mlp_hidden_size=768).bfloat16().eval()
  ref_model = copy.deepcopy(model)
  fused = _quantize_model(model, fused_mlp=True)
  unfused = _quantize_model(ref_model, fused_mlp=False)
  assert fused._svdq_fused_mlp_pass == "fused_swiglu_mlp"
  assert not hasattr(unfused, "_svdq_fused_mlp_pass")
  fused = fused.to("cuda")
  unfused = unfused.to("cuda")
  assert fused.gate_layer._svdq_merged_ready is True
  x = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16)
  out = fused(x)
  expected = unfused(x)
  assert _rel_l2(out, expected) < _QWEN_REL_TOL
  assert _cosine(out, expected) > 0.999


def _quantize_flux_attention(block: nn.Module, dim: int, seed: int = 100) -> None:
  attn = block.attn
  for offset, name in enumerate(("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj")):
    if hasattr(attn, name):
      setattr(attn, name,
              _quantize(_make_linear(dim, dim, bias=True, seed=seed + offset), 32, "identity"))
  if hasattr(attn, "to_out"):
    attn.to_out[0] = _quantize(_make_linear(dim, dim, bias=True, seed=seed + 6), 32, "identity")
  if hasattr(attn, "to_add_out"):
    attn.to_add_out = _quantize(_make_linear(dim, dim, bias=True, seed=seed + 7), 32, "identity")


@pytest.mark.parametrize("kind", ("single", "double"))
def test_flux_block_fused_attention_matches_unfused(kind, monkeypatch):
  from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock
  from diffusers.models.transformers.transformer_flux import FluxTransformerBlock

  import cache_dit.kernels as kernels

  dim, heads, head_dim = 256, 2, 128
  torch.manual_seed(41)
  if kind == "single":
    block = FluxSingleTransformerBlock(dim=dim,
                                       num_attention_heads=heads,
                                       attention_head_dim=head_dim)
    block = block.cuda().bfloat16().eval()
    _quantize_flux_attention(block, dim)
    block.proj_mlp = _quantize(_make_linear(dim, 4 * dim, bias=True, seed=111), 32, "identity")
    block.proj_out = _quantize(_make_linear(5 * dim, dim, bias=True, seed=112), 32, "identity")
    block.norm.linear = _quantize(_make_linear(dim, 3 * dim, bias=True, seed=113), 32, "identity")
    pass_name = "fused_gelu_proj"
    expected_passes = 1
  else:
    block = FluxTransformerBlock(dim=dim, num_attention_heads=heads, attention_head_dim=head_dim)
    block = block.cuda().bfloat16().eval()
    _quantize_flux_attention(block, dim)
    for prefix, base in (("ff", 121), ("ff_context", 123)):
      ff = getattr(block, prefix)
      ff.net[0].proj = _quantize(_make_linear(dim, 4 * dim, bias=True, seed=base), 32, "identity")
      ff.net[2] = _quantize(_make_linear(4 * dim, dim, bias=True, seed=base + 1), 32, "identity")
    block.norm1.linear = _quantize(_make_linear(dim, 6 * dim, bias=True, seed=125), 32, "identity")
    block.norm1_context.linear = _quantize(_make_linear(dim, 6 * dim, bias=True, seed=126), 32,
                                           "identity")
    pass_name = "fused_gelu_mlp"
    expected_passes = 2
  gen = torch.Generator(device="cuda").manual_seed(29)
  hidden = torch.randn(1, 16, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
  encoder = torch.randn(1, 4, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
  temb = torch.randn(1, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
  angle = torch.randn(20, head_dim, device="cuda", dtype=torch.float32, generator=gen)
  rotary = (angle.cos().contiguous(), angle.sin().contiguous())
  ref = block(hidden, encoder, temb, rotary, {})
  calls = {"count": 0}
  for name in ("flux2_klein_qk_norm_rope", "flux2_klein_qk_norm_rope_join"):
    original = getattr(kernels, name)

    def wrap(*args, _original=original, **kwargs):
      calls["count"] += 1
      return _original(*args, **kwargs)

    monkeypatch.setattr(kernels, name, wrap)
  assert apply_passes(block, [pass_name]) == {pass_name: expected_passes}
  fused = block(hidden, encoder, temb, rotary, {})
  assert _rel_l2(fused[0], ref[0]) < 5e-3
  assert _rel_l2(fused[1], ref[1]) < 5e-3
  assert _cosine(fused[1], ref[1]) > 0.999
  assert calls["count"] >= 2


def test_qwen_block_fused_qk_norm_rope_matches_unfused(monkeypatch):
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock

  import cache_dit.kernels as kernels

  torch.manual_seed(43)
  block = QwenImage21TransformerBlock(dim=256,
                                      num_attention_heads=2,
                                      attention_head_dim=128,
                                      mlp_ratio=3).cuda().bfloat16().eval()
  _quantize_qwen_attention(block, 32, "identity")
  block.img_mlp.proj = _quantize(_make_linear(256, 768, bias=False, seed=131), 32, "identity")
  block.img_mlp.gate_layer = _quantize(_make_linear(256, 768, bias=False, seed=132), 32, "identity")
  block.img_mlp.out = _quantize(_make_linear(768, 256, bias=False, seed=133), 32, "identity")
  gen = torch.Generator(device="cuda").manual_seed(23)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  modulation = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
  mask = torch.rand(16, device="cuda", generator=gen) > 0.4
  angle = torch.rand(16, 64, device="cuda", generator=gen) * 6.28
  rotary = torch.polar(torch.ones(16, 64, device="cuda"), angle)
  ref = block(hidden, modulation, rotary_emb=rotary, target_token_mask=mask)
  calls = {"count": 0}
  original = kernels.qwen_image21_qk_norm_rope

  def wrap(*args, **kwargs):
    calls["count"] += 1
    return original(*args, **kwargs)

  monkeypatch.setattr(kernels, "qwen_image21_qk_norm_rope", wrap)
  assert apply_passes(block, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  fused = block(hidden, modulation, rotary_emb=rotary, target_token_mask=mask)
  assert _rel_l2(fused, ref) < _QWEN_REL_TOL
  assert _cosine(fused, ref) > 0.999
  assert calls["count"] >= 2


def test_flux_norm_fusion_fullgraph_compile_matches_eager():
  from diffusers.models.normalization import AdaLayerNormZero
  from diffusers.models.normalization import AdaLayerNormZeroSingle

  dim = 1024
  single = AdaLayerNormZeroSingle(dim).cuda().bfloat16().eval()
  double = AdaLayerNormZero(dim).cuda().bfloat16().eval()
  gen = torch.Generator(device="cuda").manual_seed(29)
  hidden = torch.randn(1, 8, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
  encoder = torch.randn(1, 4, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
  temb = torch.randn(1, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
  joint = torch.cat([encoder, hidden], dim=1)
  with torch.inference_mode():
    ref_single, ref_gate = single(joint, emb=temb)
    ref_norm, ref_g1, *_ = double(hidden, emb=temb)
    torch.compiler.reset()
    compiled_single = torch.compile(
      lambda x, e, j, t: fused_w8a8._flux_single_norm(single, x, e, j, t), fullgraph=True)
    out_single, out_gate = compiled_single(hidden, encoder, joint, temb)
    compiled_norm1 = torch.compile(lambda x, t: fused_w8a8._flux_norm1(double, x, t),
                                   fullgraph=True)
    out_norm, out_g1, *_ = compiled_norm1(hidden, temb)
    torch.cuda.synchronize()
  assert _rel_l2(out_single, ref_single) < 5e-3
  assert torch.equal(out_gate, ref_gate)
  assert _rel_l2(out_norm, ref_norm) < 5e-3
  assert torch.equal(out_g1, ref_g1)


def test_flux_single_block_skips_concat_when_attn_not_128_aligned():
  from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

  torch.manual_seed(47)
  block = FluxSingleTransformerBlock(dim=64, num_attention_heads=1, attention_head_dim=64)
  block = block.cuda().bfloat16().eval()
  block.proj_mlp = _quantize(_make_linear(64, 256, bias=True, seed=141), 32, "identity")
  block.proj_out = _quantize(_make_linear(320, 64, bias=True, seed=142), 32, "identity")
  gen = torch.Generator(device="cuda").manual_seed(37)
  hidden = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16, generator=gen)
  encoder = torch.randn(1, 4, 64, device="cuda", dtype=torch.bfloat16, generator=gen)
  temb = torch.randn(1, 64, device="cuda", dtype=torch.bfloat16, generator=gen)
  ref = block(hidden, encoder, temb, None, {})
  assert apply_passes(block, ["fused_gelu_proj"]) == {"fused_gelu_proj": 1}
  fused = block(hidden, encoder, temb, None, {})
  assert _rel_l2(fused[0], ref[0]) < 5e-3
  assert _rel_l2(fused[1], ref[1]) < 5e-3


def test_flux_attention_falls_back_when_guards_fail():
  from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

  torch.manual_seed(53)
  block = FluxSingleTransformerBlock(dim=256, num_attention_heads=2,
                                     attention_head_dim=128).cuda().bfloat16().eval()
  gen = torch.Generator(device="cuda").manual_seed(31)
  hidden = torch.randn(1, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
  angle = torch.randn(16, 128, device="cuda", generator=gen)
  rope = (angle.cos().contiguous(), angle.sin().contiguous())
  assert fused_w8a8._flux_attention(block.attn, hidden, None, rope) is None
  _quantize_flux_attention(block, 256)
  assert fused_w8a8._flux_attention(block.attn, hidden, None, None) is None
  assert fused_w8a8._flux_attention(block.attn, hidden, None, (rope[0][:8], rope[1][:8])) is None
  assert fused_w8a8._flux_attention(block.attn, hidden[:, :8], None, rope) is None
  head64 = FluxSingleTransformerBlock(dim=256, num_attention_heads=4,
                                      attention_head_dim=64).cuda().bfloat16().eval()
  _quantize_flux_attention(head64, 256)
  angle64 = torch.randn(16, 64, device="cuda", generator=gen)
  rope64 = (angle64.cos().contiguous(), angle64.sin().contiguous())
  assert fused_w8a8._flux_attention(head64.attn, hidden, None, rope64) is None


def _quantize_model(model: nn.Module, *, fused_mlp: bool) -> nn.Module:
  import cache_dit

  config = QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                          svdq_kwargs={
                            "fused_mlp": fused_mlp,
                            "quantize_device": "cpu",
                            "smooth_strategy": "identity",
                          })
  return cache_dit.quantize(model, config)
