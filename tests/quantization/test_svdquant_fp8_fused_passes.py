"""CPU structural, lifecycle and configuration tests for SVDQ-FP8 fused MLP passes."""

from __future__ import annotations

import types

import torch
from torch import nn

from cache_dit.quantization.svdquant import passes
from cache_dit.quantization.svdquant.fused_w8a8 import _build_merged_weights
from cache_dit.quantization.svdquant.fused_w8a8 import _fill_interleaved
from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_flux_single_block_forward
from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_gelu_mlp_forward
from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_qwen_block_forward
from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_swiglu_mlp_forward
from cache_dit.quantization.svdquant.fused_w8a8 import prepare_merged_weights
from cache_dit.quantization.svdquant.passes import apply_passes
from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear


def _w8a8(in_features: int,
          out_features: int,
          *,
          rank: int = 32,
          bias: bool = True,
          identity: bool = True) -> SVDQW8A8Linear:
  layer = SVDQW8A8Linear(in_features, out_features, rank=rank, bias=bias)
  layer._identity_smooth = identity
  return layer


class GELU(nn.Module):
  """Diffusers-shaped GELU wrapper owning a projection child."""

  def __init__(self, proj: nn.Module, approximate: str) -> None:
    super().__init__()
    self.proj = proj
    self.approximate = approximate

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(self.proj(x), approximate=self.approximate)


class FeedForward(nn.Module):

  def __init__(self, in_features: int, hidden: int, approximate: str) -> None:
    super().__init__()
    fc1 = _w8a8(in_features, hidden, bias=True)
    fc2 = _w8a8(hidden, in_features, bias=True)
    self.net = nn.ModuleList([GELU(fc1, approximate), nn.Dropout(0.0), fc2])

  def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    return self.net[2](self.net[0](hidden_states))


class SingleGeluBlock(nn.Module):

  def __init__(self, hidden: int = 512, approximate: str = "tanh") -> None:
    super().__init__()
    self.proj_mlp = _w8a8(256, hidden, bias=False)
    self.act_mlp = nn.GELU(approximate=approximate)
    self.proj_out = _w8a8(256 + hidden, 256, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.proj_out(torch.cat((x, self.act_mlp(self.proj_mlp(x))), dim=-1))


class SwiGLUBlock(nn.Module):

  def __init__(self, hidden: int = 512) -> None:
    super().__init__()
    self.proj = _w8a8(256, hidden, bias=False)
    self.gate_layer = _w8a8(256, hidden, bias=False)
    self.out = _w8a8(hidden, 256, bias=False)
    self.activation_fn = nn.SiLU()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.out(self.activation_fn(self.gate_layer(x)) * self.proj(x))


def test_flux_block_patch_requires_both_mlp_branches() -> None:
  from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_flux_block_forward
  from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_gelu_mlp_forward

  class FluxTransformerBlock(nn.Module):

    def __init__(self, context_approximate: str) -> None:
      super().__init__()
      self.norm1 = nn.Identity()
      self.norm1_context = nn.Identity()
      self.attn = nn.Identity()
      self.norm2 = nn.Identity()
      self.norm2_context = nn.Identity()
      self.ff = FeedForward(256, 512, "tanh")
      self.ff_context = FeedForward(256, 512, context_approximate)

    def forward(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb,
                joint_attention_kwargs):
      return hidden_states, encoder_hidden_states

  partial = FluxTransformerBlock("none").eval()
  original_forward = partial.forward
  assert apply_passes(partial, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 1}
  assert partial.forward == original_forward
  assert partial.ff.forward.__func__ is fused_w8a8_gelu_mlp_forward
  assert partial.ff_context.forward.__func__ is not fused_w8a8_gelu_mlp_forward

  both = FluxTransformerBlock("tanh").eval()
  assert apply_passes(both, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 2}
  assert both.forward.__func__ is fused_w8a8_flux_block_forward


def test_gelu_mlp_w8a8_pass_patches_shared_forward_and_is_idempotent() -> None:
  block = FeedForward(256, 512, "tanh").eval()
  state_keys = tuple(block.state_dict())
  original = block.forward
  counts = apply_passes(block, ["fused_gelu_mlp"])
  assert counts == {"fused_gelu_mlp": 1}
  assert block._svdq_fused_mlp_pass == "fused_gelu_mlp"
  assert block._svdq_fused_mlp_original_forward == original
  assert block._svdq_fused_mlp_targets["gelu_mlp"] == 1
  assert block.forward.__func__ is fused_w8a8_gelu_mlp_forward
  assert tuple(block.state_dict()) == state_keys
  patched = block.forward
  assert apply_passes(block, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 0}
  assert block.forward is patched


def test_gelu_mlp_w8a8_skips_guards_and_mixed_geometry() -> None:
  training = FeedForward(256, 512, "tanh").train()
  assert apply_passes(training, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 0}
  assert any("training" in r for r in training._svdq_fused_mlp_skipped["fused_gelu_mlp"])

  exact = FeedForward(256, 512, "none").eval()
  assert apply_passes(exact, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 0}
  assert any("exact_gelu" in r for r in exact._svdq_fused_mlp_skipped["fused_gelu_mlp"])

  dropout = FeedForward(256, 512, "tanh").eval()
  dropout.net[1].p = 0.1
  assert apply_passes(dropout, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 0}
  assert any("active_dropout" in r for r in dropout._svdq_fused_mlp_skipped["fused_gelu_mlp"])

  mismatch = FeedForward(256, 512, "tanh").eval()
  mismatch.net[2] = _w8a8(384, 256, bias=True)
  assert apply_passes(mismatch, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 0}


def test_gelu_proj_w8a8_patches_fc1_and_identity_gelu() -> None:
  block = SingleGeluBlock().eval()
  state_keys = tuple(block.state_dict())
  counts = apply_passes(block, ["fused_gelu_proj"])
  assert counts == {"fused_gelu_proj": 1}
  assert block._svdq_fused_mlp_pass == "fused_gelu_proj"
  assert hasattr(block.proj_mlp, "_svdq_fused_mlp_original_forward")
  assert not hasattr(block.proj_mlp, "_svdq_fused_mlp_pass")
  x = torch.ones(2, 3, 256)
  assert torch.equal(block.act_mlp(x), x)
  assert tuple(block.state_dict()) == state_keys
  assert apply_passes(block, ["fused_gelu_proj"]) == {"fused_gelu_proj": 0}

  exact = SingleGeluBlock(approximate="none").eval()
  assert apply_passes(exact, ["fused_gelu_proj"]) == {"fused_gelu_proj": 0}
  assert any("exact_gelu" in r for r in exact._svdq_fused_mlp_skipped["fused_gelu_proj"])


def test_flux_single_block_w8a8_patches_block_forward() -> None:
  from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock

  block = FluxSingleTransformerBlock(dim=256, num_attention_heads=4, attention_head_dim=64)
  block.proj_mlp = _w8a8(256, 1024, bias=True)
  block.proj_out = _w8a8(1280, 256, bias=True)
  block.eval()
  state_keys = tuple(block.state_dict())
  counts = apply_passes(block, ["fused_gelu_proj"])
  assert counts == {"fused_gelu_proj": 1}
  assert block.forward.__func__ is fused_w8a8_flux_single_block_forward
  assert not hasattr(block.proj_mlp, "_svdq_fused_mlp_original_forward")
  assert tuple(block.state_dict()) == state_keys


def test_qwen_swiglu_w8a8_counts_once_and_patches_block() -> None:
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock

  block = QwenImage21TransformerBlock(dim=256,
                                      num_attention_heads=4,
                                      attention_head_dim=64,
                                      mlp_ratio=3)
  block.img_mlp.proj = _w8a8(256, 768, bias=False)
  block.img_mlp.gate_layer = _w8a8(256, 768, bias=False)
  block.img_mlp.out = _w8a8(768, 256, bias=False)
  block.eval()
  state_keys = tuple(block.state_dict())
  counts = apply_passes(block, ["fused_swiglu_mlp"])
  assert counts == {"fused_swiglu_mlp": 1}
  assert block._svdq_fused_mlp_targets["swiglu"] == 1
  assert block._svdq_fused_mlp_pass == "fused_swiglu_mlp"
  assert block.img_mlp._svdq_fused_mlp_pass == "fused_swiglu_mlp"
  assert block.img_mlp.forward.__func__ is fused_w8a8_swiglu_mlp_forward
  assert block.forward.__func__ is fused_w8a8_qwen_block_forward
  assert tuple(block.state_dict()) == state_keys
  assert apply_passes(block, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 0}


def test_swiglu_w8a8_skips_unsupported_layouts_and_tp() -> None:
  mlp = SwiGLUBlock().eval()
  assert apply_passes(mlp, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  assert mlp.forward.__func__ is fused_w8a8_swiglu_mlp_forward
  assert not hasattr(mlp, "_svdq_fused_mlp_block_original_forward")

  training = SwiGLUBlock().train()
  assert apply_passes(training, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 0}
  assert any("training" in r for r in training._svdq_fused_mlp_skipped["fused_swiglu_mlp"])

  dropout = SwiGLUBlock().eval()
  dropout.add_module("drop", nn.Dropout(0.1))
  assert apply_passes(dropout, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 0}
  assert any("active_dropout" in r for r in dropout._svdq_fused_mlp_skipped["fused_swiglu_mlp"])

  from cache_dit.quantization.svdquant.dtensor import SVDQW8A8ShardLinear

  shard = object.__new__(SVDQW8A8ShardLinear)
  assert passes._is_svdq_tp_sharded(shard)

  from cache_dit.distributed.tensor_parallel.layers import TensorParallelLinear

  wrapper = object.__new__(TensorParallelLinear)
  object.__setattr__(wrapper, "linear", _w8a8(256, 512, bias=False))
  assert passes._is_svdq_w8a8(wrapper)
  assert passes._is_svdq_tp_sharded(wrapper)


def test_text_projection_and_adaln_are_not_matched() -> None:
  from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21AdaLayerNormContinuous,
    QwenImage21TextProjection,
  )

  text = QwenImage21TextProjection(context_in_dim=128, hidden_size=256).eval()
  text.in_layer = _w8a8(128, 256, bias=False)
  text.out_layer = _w8a8(256, 256, bias=False)
  assert apply_passes(text, ["fused_gelu_mlp", "fused_gelu_proj", "fused_swiglu_mlp"]) == {
    "fused_gelu_mlp": 0,
    "fused_gelu_proj": 0,
    "fused_swiglu_mlp": 0,
  }

  adaln = QwenImage21AdaLayerNormContinuous(embedding_dim=128,
                                            conditioning_embedding_dim=256,
                                            eps=1e-6).eval()
  adaln.linear = _w8a8(256, 512, bias=False)
  assert apply_passes(adaln, ["fused_gelu_mlp", "fused_gelu_proj", "fused_swiglu_mlp"]) == {
    "fused_gelu_mlp": 0,
    "fused_gelu_proj": 0,
    "fused_swiglu_mlp": 0,
  }


def test_forward_fallbacks_accept_real_kwargs() -> None:
  ff = FeedForward(256, 512, "tanh").eval()
  calls = []
  ff._svdq_fused_mlp_original_forward = lambda x, *a, **k: calls.append((a, k)) or x
  ff.forward = types.MethodType(fused_w8a8_gelu_mlp_forward, ff)
  x = torch.zeros(2, 256)
  assert ff(x, scale=2.0) is x
  assert calls[-1][1] == {"scale": 2.0}

  block = SingleGeluBlock().eval()
  block_forward_calls = []
  block._svdq_fused_mlp_original_forward = (
    lambda hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs
    =None, **kwargs: block_forward_calls.append(
      (image_rotary_emb, joint_attention_kwargs, kwargs)) or (encoder_hidden_states, hidden_states))
  block.forward = types.MethodType(fused_w8a8_flux_single_block_forward, block)
  h = torch.zeros(1, 4, 256, dtype=torch.bfloat16)
  e = torch.zeros(1, 2, 256, dtype=torch.bfloat16)
  t = torch.zeros(1, 256, dtype=torch.bfloat16)
  out = block(h, e, t, image_rotary_emb="rope", joint_attention_kwargs={"scale": 1.0})
  assert out[0] is e
  assert block_forward_calls[-1][0] == "rope"
  assert block_forward_calls[-1][1] == {"scale": 1.0}

  class _QwenBlock(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.img_mlp = SwiGLUBlock().eval()

    def forward(self, hidden_states, modulation, **kwargs):
      return hidden_states

  qblock = _QwenBlock().eval()
  qblock._svdq_fused_mlp_original_forward = (lambda hidden_states, *a, **k: hidden_states)
  qblock.forward = types.MethodType(fused_w8a8_qwen_block_forward, qblock)
  qblock._svdq_fused_mlp_block_original_forward = (lambda **kwargs: kwargs["hidden_states"])
  qh = torch.zeros(1, 4, 256)
  qm = torch.zeros(2, 512)
  assert qblock(qh, qm, target_token_mask=None) is qh


def test_interleaved_merged_weight_layout_and_lifecycle() -> None:
  rows = torch.arange(128, dtype=torch.float32).view(128, 1)
  gate_w = rows.expand(128, 4).contiguous()
  up_w = (rows + 1000).expand(128, 4).contiguous()
  merged = torch.empty((256, 4), dtype=torch.float32)
  _fill_interleaved(merged, gate_w, up_w)
  for tile in range(2):
    for q in range(8):
      for r in range(8):
        gate_row = tile * 64 + q * 8 + r
        up_row = tile * 64 + q * 8 + r
        base = tile * 128 + q * 16 + r
        assert torch.all(merged[base] == gate_row)
        assert torch.all(merged[base + 8] == up_row + 1000)
  assert merged.shape == (256, 4)

  mlp = SwiGLUBlock().eval()
  prepare_merged_weights(mlp)
  assert getattr(mlp.gate_layer, "_svdq_merged_ready", False) is False
  assert not any(k.startswith("_svdq_merged") for k in mlp.state_dict())

  class _CudaLike(SwiGLUBlock):
    pass

  target = _CudaLike().eval()
  with torch.no_grad():
    target.gate_layer.qweight.copy_(
      torch.randn_like(target.gate_layer.qweight.float()).to(torch.float8_e4m3fn))
    target.proj.qweight.copy_(torch.randn_like(target.proj.qweight.float()).to(torch.float8_e4m3fn))
  _build_merged_weights(target.gate_layer, target.proj)
  assert target.gate_layer._svdq_merged_ready is True
  assert not any(k.startswith("_svdq_merged") for k in target.state_dict())
  merged_qw = target.gate_layer._svdq_merged_qweight
  original_merged = merged_qw.clone()
  with torch.no_grad():
    target.gate_layer.qweight.copy_(torch.zeros_like(target.gate_layer.qweight))
  # Refresh through the same helper the load hook uses.
  from cache_dit.quantization.svdquant.fused_w8a8 import _refresh_merged_buffers

  _refresh_merged_buffers(target.gate_layer, target.proj)
  assert not torch.equal(merged_qw, original_merged)


def test_real_apply_passes_keeps_normalization_record_valid_via_baseline() -> None:
  from cache_dit.caching.v2.contracts import V2Contract
  from cache_dit.normalization import (
    ModelNormalizer,
    NormalizedModelContract,
    surface_signature_baseline_digest,
    surface_signature_digest,
    validate_normalization_record,
  )
  from cache_dit.quantization.svdquant.fused_w8a8 import clear_fused_mlp_patches
  from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_flux_block_forward

  class _Wrapper(nn.Module):

    def __init__(self, block: nn.Module) -> None:
      super().__init__()
      self.transformer_blocks = nn.ModuleList([block])

    def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
      hidden, encoder = hidden_states, encoder_hidden_states
      for block in self.transformer_blocks:
        hidden, encoder = block(hidden_states=hidden, encoder_hidden_states=encoder, **kwargs)
      return hidden, encoder

  class FluxTransformerBlock(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.norm1 = nn.Identity()
      self.norm1_context = nn.Identity()
      self.attn = nn.Identity()
      self.norm2 = nn.Identity()
      self.norm2_context = nn.Identity()
      self.ff = FeedForward(256, 512, "tanh")
      self.ff_context = FeedForward(256, 512, "tanh")

    def forward(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb,
                joint_attention_kwargs):
      return hidden_states, encoder_hidden_states

  block = FluxTransformerBlock().eval()
  transformer = _Wrapper(block)
  record = ModelNormalizer().normalize(transformer, (), surface_id="test.surface")
  contract = V2Contract(normalized_surface=NormalizedModelContract(surface_id="test.surface"))
  validate_normalization_record(transformer, contract)
  assert apply_passes(transformer, ["fused_gelu_mlp"]) == {"fused_gelu_mlp": 2}
  assert block.forward.__func__ is fused_w8a8_flux_block_forward
  assert surface_signature_digest(transformer) != record.post_surface_signature_digest
  assert surface_signature_baseline_digest(transformer) == record.surface_signature_baseline_digest
  validate_normalization_record(transformer, contract)
  clear_fused_mlp_patches(transformer)
  validate_normalization_record(transformer, contract)


def test_real_qwen_apply_passes_keeps_normalization_record_valid_via_baseline() -> None:
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock

  from cache_dit.caching.v2.contracts import V2Contract
  from cache_dit.normalization import (
    ModelNormalizer,
    NormalizedModelContract,
    surface_signature_baseline_digest,
    surface_signature_digest,
    validate_normalization_record,
  )
  from cache_dit.quantization.svdquant.fused_w8a8 import clear_fused_mlp_patches
  from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_qwen_block_forward

  class _Wrapper(nn.Module):

    def __init__(self, block: nn.Module) -> None:
      super().__init__()
      self.transformer_blocks = nn.ModuleList([block])

    def forward(self, hidden_states, modulation, **kwargs):
      return self.transformer_blocks[0](hidden_states=hidden_states,
                                        modulation=modulation,
                                        **kwargs)

  block = QwenImage21TransformerBlock(dim=256,
                                      num_attention_heads=4,
                                      attention_head_dim=64,
                                      mlp_ratio=3)
  block.img_mlp.proj = _w8a8(256, 768, bias=False)
  block.img_mlp.gate_layer = _w8a8(256, 768, bias=False)
  block.img_mlp.out = _w8a8(768, 256, bias=False)
  block.eval()
  transformer = _Wrapper(block)
  record = ModelNormalizer().normalize(transformer, (), surface_id="test.surface")
  contract = V2Contract(normalized_surface=NormalizedModelContract(surface_id="test.surface"))
  validate_normalization_record(transformer, contract)
  assert apply_passes(transformer, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  assert block.forward.__func__ is fused_w8a8_qwen_block_forward
  assert surface_signature_digest(transformer) != record.post_surface_signature_digest
  assert surface_signature_baseline_digest(transformer) == record.surface_signature_baseline_digest
  validate_normalization_record(transformer, contract)
  clear_fused_mlp_patches(transformer)
  validate_normalization_record(transformer, contract)


def test_remove_quantization_stats_restores_patched_forwards() -> None:
  from cache_dit.quantization.dispatch import remove_quantization_stats

  block = FeedForward(256, 512, "tanh").eval()
  original = block.forward
  apply_passes(block, ["fused_gelu_mlp"])
  assert block.forward is not original
  remove_quantization_stats(block)
  assert block.forward == original
  assert not hasattr(block, "_svdq_fused_mlp_pass")
  assert not hasattr(block, "_svdq_fused_mlp_original_forward")

  qwen = SwiGLUBlock().eval()
  apply_passes(qwen, ["fused_swiglu_mlp"])
  prepare_merged_weights(qwen)
  _build_merged_weights(qwen.gate_layer, qwen.proj)
  remove_quantization_stats(qwen)
  assert not hasattr(qwen.gate_layer, "_svdq_merged_qweight")
  assert not hasattr(qwen, "_svdq_fused_mlp_pass")


def test_qwen_install_fused_modules_preserves_svdq_mlp_patch(monkeypatch) -> None:
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock

  from cache_dit.models.pipelines.qwen_image21 import fused_ops
  from cache_dit.models.pipelines.qwen_image21.block import install_fused_modules

  monkeypatch.setattr(fused_ops, "activate_fused_ops", lambda: None)
  monkeypatch.setattr(fused_ops, "FUSED_OPS_ENABLED", False)

  class _Transformer(nn.Module):

    def __init__(self, block: nn.Module) -> None:
      super().__init__()
      self.transformer_blocks = nn.ModuleList([block])

  def _make_block() -> QwenImage21TransformerBlock:
    block = QwenImage21TransformerBlock(dim=256,
                                        num_attention_heads=4,
                                        attention_head_dim=64,
                                        mlp_ratio=3)
    block.img_mlp.proj = _w8a8(256, 768, bias=False)
    block.img_mlp.gate_layer = _w8a8(256, 768, bias=False)
    block.img_mlp.out = _w8a8(768, 256, bias=False)
    return block.eval()

  # Pass before install: install keeps both the fused block and fused mlp forwards.
  block = _make_block()
  apply_passes(block, ["fused_swiglu_mlp"])
  block_forward = block.forward
  mlp_forward = block.img_mlp.forward
  install_fused_modules(_Transformer(block))
  assert block._idx == 0
  assert block.forward is block_forward
  assert block.forward.__func__ is fused_w8a8_qwen_block_forward
  assert block.img_mlp.forward is mlp_forward

  # Install before pass: pass overwrites block.forward but keeps the MLP fusion.
  block2 = _make_block()
  install_fused_modules(_Transformer(block2))
  assert apply_passes(block2, ["fused_swiglu_mlp"]) == {"fused_swiglu_mlp": 1}
  assert block2.img_mlp.forward.__func__ is fused_w8a8_swiglu_mlp_forward
  assert block2.forward.__func__ is fused_w8a8_qwen_block_forward

  # A W4A4-style marker alone also blocks the cache fused SwiGLU override.
  block3 = _make_block()
  block3.img_mlp._svdq_fused_mlp_pass = "fused_swiglu_mlp"
  sentinel = types.MethodType(lambda self, x: x, block3.img_mlp)
  block3.img_mlp.forward = sentinel
  install_fused_modules(_Transformer(block3))
  assert block3.img_mlp.forward is sentinel


def _fp4_tp_runtime(monkeypatch: pytest.MonkeyPatch, rank: int = 0, world: int = 2):
  from types import SimpleNamespace

  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import TPGroupRuntime

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: world)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
  return TPGroupRuntime(SimpleNamespace(group_name="tp"))


def _fp4_tp_col(inner, rt, in_layout: str = "replicate", out_layout: str = "shard_last"):
  from cache_dit.distributed.tensor_parallel import ActivationLayout
  from cache_dit.distributed.tensor_parallel import ColumnParallelLinear
  from cache_dit.distributed.tensor_parallel import LinearShardSpec

  return ColumnParallelLinear(inner, rt, LinearShardSpec(mode="colwise"),
                              ActivationLayout(in_layout, out_layout))


def _fp4_tp_row(inner, rt, in_layout: str = "shard_last", out_layout: str = "replicate", bias=None):
  from cache_dit.distributed.tensor_parallel import ActivationLayout
  from cache_dit.distributed.tensor_parallel import LinearShardSpec
  from cache_dit.distributed.tensor_parallel import RowParallelLinear

  return RowParallelLinear(inner,
                           rt,
                           LinearShardSpec(mode="rowwise"),
                           ActivationLayout(in_layout, out_layout),
                           bias=bias)


def _fp4_tp_gelu_ff(fc1, fc2):

  class GELU(nn.Module):

    def __init__(self, proj) -> None:
      super().__init__()
      self.proj = proj
      self.approximate = "tanh"

    def forward(self, x):
      return torch.nn.functional.gelu(self.proj(x), approximate=self.approximate)

  class FeedForward(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.net = nn.ModuleList([GELU(fc1), nn.Dropout(0.0), fc2])

    def forward(self, hidden_states):
      return self.net[2](self.net[0](hidden_states))

  return FeedForward().eval()


def _fp4_tp_half_swiglu_ff(up, down):

  class SwiGLU(nn.Module):

    def __init__(self, proj) -> None:
      super().__init__()
      self.proj = proj

    def forward(self, x):
      hidden, gate = self.proj(x).chunk(2, dim=-1)
      return torch.nn.functional.silu(gate) * hidden

  class FeedForward(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.net = nn.ModuleList([SwiGLU(up), nn.Dropout(0.0), down])

    def forward(self, hidden_states):
      return self.net[2](self.net[0](hidden_states))

  return FeedForward().eval()


def _fp4_tp_separate_swiglu(proj, gate, out):

  class GatedMLP(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.proj = proj
      self.gate_layer = gate
      self.out = out
      self.activation_fn = nn.SiLU()

    def forward(self, x):
      return self.out(self.activation_fn(self.gate_layer(x)) * self.proj(x))

  return GatedMLP().eval()


def test_fp4_fused_passes_match_native_tp_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.passes import apply_fused_mlp_passes

  rt = _fp4_tp_runtime(monkeypatch)
  kinds = ["gelu", "swiglu", "half_swiglu"]
  for kind in kinds:
    root = nn.Module()
    if kind == "gelu":
      root.ff = _fp4_tp_gelu_ff(
        _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
        _fp4_tp_row(NVFP4Linear(32, 16, bias=False), rt),
      )
    elif kind == "swiglu":
      root.ff = _fp4_tp_separate_swiglu(
        _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
        _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
        _fp4_tp_row(NVFP4Linear(32, 16, bias=False), rt),
      )
    else:
      root.ff = _fp4_tp_half_swiglu_ff(
        _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
        _fp4_tp_row(NVFP4Linear(16, 16, bias=False), rt),
      )
    targets = apply_fused_mlp_passes(root)
    expected_key = "gelu_mlp" if kind == "gelu" else "swiglu"
    expected = {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
    expected[expected_key] = 1
    assert targets == expected, (kind, targets)
    assert root._fp4_fused_mlp_skipped == {}, kind
    assert hasattr(root.ff, "_fp4_original_forward"), kind


def test_fp4_fused_passes_skip_reasons_native_tp(monkeypatch: pytest.MonkeyPatch) -> None:
  from types import SimpleNamespace

  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear
  from cache_dit.quantization.fp4.passes import apply_fused_mlp_passes

  rt = _fp4_tp_runtime(monkeypatch)

  layout_root = nn.Module()
  layout_root.ff = _fp4_tp_gelu_ff(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt, "replicate", "replicate"),
    _fp4_tp_row(NVFP4Linear(32, 16, bias=False), rt),
  )
  assert apply_fused_mlp_passes(layout_root) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
  assert layout_root._fp4_fused_mlp_skipped == {"tp_layout_mismatch": 1}

  gate_mismatch = nn.Module()
  gate_mismatch.ff = _fp4_tp_separate_swiglu(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt, "replicate", "replicate"),
    _fp4_tp_row(NVFP4Linear(32, 16, bias=False), rt),
  )
  assert apply_fused_mlp_passes(gate_mismatch) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
  assert gate_mismatch._fp4_fused_mlp_skipped == {"tp_layout_mismatch": 1}

  mixed = nn.Module()
  mixed.ff = _fp4_tp_gelu_ff(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
    _fp4_tp_row(NVFP4WeightOnlyLinear(32, 16, bias=False), rt),
  )
  assert apply_fused_mlp_passes(mixed) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
  assert mixed._fp4_fused_mlp_skipped == {"mixed_quant_format": 1}

  sp_ok = nn.Module()
  sp_ok.ff = _fp4_tp_gelu_ff(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt, "shard_seq", "shard_last"),
    _fp4_tp_row(NVFP4Linear(32, 16, bias=False), rt, "shard_last", "shard_seq"),
  )
  assert apply_fused_mlp_passes(sp_ok) == {"gelu_mlp": 1, "gelu_proj": 0, "swiglu": 0}
  assert sp_ok._fp4_fused_mlp_skipped == {}

  sp_planned = nn.Module()
  sp_planned._parallelism_config = SimpleNamespace(tp_overlap=True)
  sp_planned.ff = _fp4_tp_gelu_ff(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt, "shard_seq", "shard_last"),
    _fp4_tp_row(NVFP4Linear(32, 16, bias=False), rt, "shard_last", "shard_seq"),
  )
  assert apply_fused_mlp_passes(sp_planned) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
  assert sp_planned._fp4_fused_mlp_skipped == {"tp_overlap_active": 1}

  sp_bound_row = _fp4_tp_row(NVFP4Linear(32, 16, bias=False), rt, "shard_last", "shard_seq")
  sp_bound_row._overlap_plan = 7
  sp_bound = nn.Module()
  sp_bound.ff = _fp4_tp_gelu_ff(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt, "shard_seq", "shard_last"),
    sp_bound_row,
  )
  assert apply_fused_mlp_passes(sp_bound) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
  assert sp_bound._fp4_fused_mlp_skipped == {"tp_overlap_active": 1}


def test_fp4_fused_passes_keep_legacy_tp_shard_skip(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.passes import apply_fused_mlp_passes
  from cache_dit.quantization.shard import TpShardLinearMixin

  class _LegacyShard(NVFP4Linear, TpShardLinearMixin):
    pass

  root = nn.Module()
  root.ff = _fp4_tp_gelu_ff(
    _LegacyShard(16, 32, bias=False),
    _LegacyShard(32, 16, bias=False),
  )
  assert apply_fused_mlp_passes(root) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
  assert root._fp4_fused_mlp_skipped == {"tp_sharded": 1}


def test_fp4_fused_tp_wrappers_forward_reduce_and_leading_shape(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.distributed.tensor_parallel import collectives as tp_collectives
  from cache_dit.quantization.fp4 import fused as fp4_fused_mod
  from cache_dit.quantization.fp4 import linear as fp4_linear_mod
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.passes import apply_fused_mlp_passes

  rt = _fp4_tp_runtime(monkeypatch)
  reduce_calls: list[str] = []
  gather_calls: list[str] = []
  scatter_calls: list[str] = []
  gemm_calls: list[tuple[tuple[int, ...], str | None]] = []

  monkeypatch.setattr(fp4_linear_mod, "fp4_quantize", lambda flat:
                      (flat, torch.ones(1), torch.ones(flat.shape[0])))

  def _fake_gemm(qx, qw, *_args, bias=None, activation=None, **_kwargs):
    gemm_calls.append((tuple(qx.shape), activation))
    return torch.ones((qx.shape[0], qw.shape[0]), dtype=torch.bfloat16)

  monkeypatch.setattr(fp4_linear_mod, "fp4_gemm", _fake_gemm)
  monkeypatch.setattr(tp_collectives, "all_reduce_sum", lambda tensor, group_name:
                      (reduce_calls.append(group_name), tensor * 2)[1])
  monkeypatch.setattr(
    tp_collectives,
    "all_gather_sequence",
    lambda tensor, group_name, geom, seq_dim:
    (gather_calls.append(group_name), torch.cat([tensor, tensor + 1], dim=seq_dim))[1],
  )
  monkeypatch.setattr(
    tp_collectives,
    "reduce_scatter_sequence",
    lambda tensor, group_name, geom, seq_dim:
    (scatter_calls.append(group_name), tensor.narrow(seq_dim, 0, geom.local_seq_len))[1],
  )

  x = torch.randn(2, 3, 16, dtype=torch.bfloat16)

  gelu_root = nn.Module()
  gelu_root.ff = _fp4_tp_gelu_ff(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
    _fp4_tp_row(NVFP4Linear(32, 16, bias=False),
                rt,
                bias=nn.Parameter(torch.full((16, ), 2.0, dtype=torch.bfloat16),
                                  requires_grad=False)),
  )
  assert apply_fused_mlp_passes(gelu_root)["gelu_mlp"] == 1
  with torch.no_grad():
    gelu_out = gelu_root.ff(x)
  assert gelu_out.shape == (2, 3, 16)
  assert reduce_calls == ["tp"]
  assert [activation for _, activation in gemm_calls] == ["gelu_tanh", None]
  assert torch.equal(gelu_out, torch.full_like(gelu_out, 4.0))

  swiglu_quant_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

  def _fake_swiglu(value, gate_value):
    swiglu_quant_shapes.append((tuple(value.shape), tuple(gate_value.shape)))
    rows = value.shape[0]
    return torch.zeros((rows, 1), dtype=torch.bfloat16), torch.ones(1), torch.ones(rows)

  monkeypatch.setattr(fp4_fused_mod, "fp4_quantize_swiglu", _fake_swiglu)
  gemm_calls.clear()
  swiglu_root = nn.Module()
  swiglu_root.ff = _fp4_tp_separate_swiglu(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt),
    _fp4_tp_row(NVFP4Linear(32, 16, bias=False),
                rt,
                bias=nn.Parameter(torch.full((16, ), 2.0, dtype=torch.bfloat16),
                                  requires_grad=False)),
  )
  assert apply_fused_mlp_passes(swiglu_root)["swiglu"] == 1
  reduce_calls.clear()
  with torch.no_grad():
    swiglu_out = swiglu_root.ff(x)
  assert swiglu_out.shape == (2, 3, 16)
  assert reduce_calls == ["tp"]
  assert swiglu_quant_shapes == [((6, 256), (6, 256))]
  assert [activation for _, activation in gemm_calls] == [None, None, None]
  assert torch.equal(swiglu_out, torch.full_like(swiglu_out, 4.0))

  sp_root = nn.Module()
  sp_root.ff = _fp4_tp_half_swiglu_ff(
    _fp4_tp_col(NVFP4Linear(16, 32, bias=False), rt, "shard_seq", "shard_last"),
    _fp4_tp_row(NVFP4Linear(16, 16, bias=False),
                rt,
                "shard_last",
                "shard_seq",
                bias=nn.Parameter(torch.ones(16, dtype=torch.bfloat16), requires_grad=False)),
  )
  assert apply_fused_mlp_passes(sp_root)["swiglu"] == 1
  swiglu_quant_shapes.clear()
  reduce_calls.clear()
  gather_calls.clear()
  scatter_calls.clear()
  rt.set_active_geometry(2, 6)
  with torch.no_grad():
    sp_out = sp_root.ff(x)
  assert sp_out.shape == (2, 3, 16)
  assert gather_calls == ["tp"] and scatter_calls == ["tp"]
  assert reduce_calls == []
  assert swiglu_quant_shapes == [((12, 256), (12, 256))]
  assert torch.equal(sp_out, torch.full_like(sp_out, 2.0))


def test_fp4_row_forward_quant_nvfp4_overlap_and_rs_guard(monkeypatch: pytest.MonkeyPatch) -> None:
  from types import SimpleNamespace

  import pytest

  from cache_dit.distributed.tensor_parallel import collectives as tp_collectives
  from cache_dit.kernels import gc_tp as gc_tp_ops
  from cache_dit.quantization.fp4.linear import NVFP4Linear

  rt = _fp4_tp_runtime(monkeypatch)
  reduce_calls: list[str] = []
  monkeypatch.setattr(tp_collectives, "all_reduce_sum", lambda tensor, group_name:
                      (reduce_calls.append(group_name), tensor)[1])
  overlap_calls: list[tuple[tuple[int, ...], int]] = []

  def _fake_gc_allreduce(qx, weight, sx, wscales, gx, wglobal_scales, plan):
    overlap_calls.append((tuple(qx.shape), plan))
    return torch.full((qx.shape[0], weight.shape[0]), 2.0, dtype=torch.bfloat16)

  monkeypatch.setattr(gc_tp_ops, "gc_tp_nvfp4_gemm_allreduce", _fake_gc_allreduce)

  row = _fp4_tp_row(
    NVFP4Linear(32, 16, bias=False),
    rt,
    bias=nn.Parameter(torch.full((16, ), 1.5, dtype=torch.bfloat16), requires_grad=False),
  )
  row._overlap_plan = 7
  qx = torch.zeros((6, 128), dtype=torch.float4_e2m1fn_x2)
  sx = torch.ones(6, dtype=torch.float32)
  gx = torch.ones(6, dtype=torch.float32)
  out = row.forward_quant_nvfp4(qx, sx, gx, (2, 3))
  assert overlap_calls == [((6, 128), 7)]
  assert reduce_calls == []
  assert out.shape == (2, 3, 16)
  assert torch.equal(out, torch.full_like(out, 3.5))

  direct = NVFP4Linear(32, 16, bias=False)
  with pytest.raises(ValueError, match="AllReduce only"):
    direct.forward_overlap_rowwise_quant(qx, sx, gx, (2, 3), 7, geom=SimpleNamespace())

  sp_row = _fp4_tp_row(NVFP4Linear(32, 16, bias=False), rt, "shard_last", "shard_seq")
  sp_row._overlap_plan = 7
  overlap_calls.clear()
  with pytest.raises(ValueError, match="AllReduce only"):
    sp_row.forward_quant_nvfp4(qx, sx, gx, (2, 6))
  assert overlap_calls == []
  assert reduce_calls == []


def test_fp4_fused_native_tp_quantize_and_overlap_skip_reason(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from types import SimpleNamespace

  import pytest

  from cache_dit.distributed.tensor_parallel import ColumnParallelLinear
  from cache_dit.distributed.tensor_parallel import RowParallelLinear
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.quantize import quantize_fp4

  rt = _fp4_tp_runtime(monkeypatch)

  def _fake_from_linear(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del quantize_device, weight_scale_search
    return cls(linear.in_features, linear.out_features, bias=linear.bias is not None)

  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fake_from_linear))
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))

  matched = nn.Module()
  matched.ff = _fp4_tp_gelu_ff(
    _fp4_tp_col(nn.Linear(16, 32, bias=False, dtype=torch.bfloat16), rt),
    _fp4_tp_row(nn.Linear(32, 16, bias=False, dtype=torch.bfloat16), rt),
  )
  quantize_fp4(
    matched,
    QuantizeConfig(quant_type="nvfp4",
                   backend="cache_dit",
                   regional_quantize=False,
                   fp4_fused_mlp=True),
  )
  assert matched._fp4_fused_mlp_targets == {"gelu_mlp": 1, "gelu_proj": 0, "swiglu": 0}
  assert isinstance(matched.ff.net[0].proj, ColumnParallelLinear)
  assert isinstance(matched.ff.net[0].proj.linear, NVFP4Linear)
  assert isinstance(matched.ff.net[2], RowParallelLinear)
  assert isinstance(matched.ff.net[2].linear, NVFP4Linear)

  sp_overlap = nn.Module()
  sp_overlap._parallelism_config = SimpleNamespace(tp_overlap=True)
  sp_overlap.ff = _fp4_tp_gelu_ff(
    _fp4_tp_col(nn.Linear(16, 32, bias=False, dtype=torch.bfloat16), rt, "shard_seq", "shard_last"),
    _fp4_tp_row(nn.Linear(32, 16, bias=False, dtype=torch.bfloat16), rt, "shard_last", "shard_seq"),
  )
  with pytest.raises(ValueError, match="found no supported GELU or SwiGLU.*tp_overlap_active=1"):
    quantize_fp4(
      sp_overlap,
      QuantizeConfig(quant_type="nvfp4",
                     backend="cache_dit",
                     regional_quantize=False,
                     fp4_fused_mlp=True),
    )
  assert sp_overlap._fp4_fused_mlp_skipped == {"tp_overlap_active": 1}
