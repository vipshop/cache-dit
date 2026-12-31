"""Formal 482B MAGI-2 runtime tests: config, layer semantics and TP1 reference parity.

Arithmetic is checked against a compact independent pure-PyTorch oracle transcribed from the
formal reference network (``vllm-omni`` ``magi2/modeling.py``): direct-gamma RMSNorm, halves
SwiGLU7, 64Q/8KV-style GQA with a full 1-D FP32 sink vector, formal mHC, W_gate_up/W_down
multi-head MoE and 10-axis Fourier RoPE. Preview semantics (``weight + 1``, interleaved SwiGLU,
2-D sinks, EMA router bias) are distinct and covered by negative checks in
``tests/utils/test_magi2_model.py``.
"""

import dataclasses

import pytest
import torch
import torch.nn.functional as F

from cache_dit.models.pipelines.magi2.formal_configuration import (
  Magi2FormalConfig,
  Magi2FormalMoEConfig,
)
from cache_dit.models.pipelines.magi2.formal_layers import (
  Magi2FormalAttention,
  Magi2FormalFourierRope,
  Magi2FormalGroupedLinear,
  Magi2FormalHyperConnection,
  Magi2FormalRMSNorm,
  attention_with_sinks,
  swiglu7,
)
from cache_dit.models.pipelines.magi2.formal_transformer import (
  Magi2FormalTransformer,
  Magi2FormalTransformerBlock,
  assert_formal_fp32_whitelist,
)
from cache_dit.models.pipelines.magi2.parallel import Magi2ParallelGroup, reset_magi2_groups


def tiny_config(**overrides) -> Magi2FormalConfig:
  """Tiny validated formal config covering one multimodal dense and one MoE layer."""

  fields = dict(
    num_layers=2,
    hidden_size=128,
    head_dim=8,
    num_heads_q=16,
    num_heads_kv=8,
    video_in_channels=4,
    audio_in_channels=4,
    text_in_channels=8,
    intermediate_size=16,
    multimodal_layers=(0, ),
    use_multimodal_rope=True,
    num_streams=2,
    sinkhorn_iterations=2,
    sinkhorn_epsilon=1e-12,
    moe=Magi2FormalMoEConfig(
      num_heads=16,
      num_experts=4,
      top_k=2,
      layers=(1, ),
      expert_intermediate_size=8,
      shared_expert_intermediate_size=8,
      modality_specific_expert_intermediate_size=8,
      split_merge_intermediate_size=16,
    ),
  )
  fields.update(overrides)
  config = Magi2FormalConfig(**fields)
  config.validate()
  return config


def tiny_transformer(seed: int = 0) -> Magi2FormalTransformer:
  """Tiny formal transformer with deterministic weights."""

  generator = torch.Generator().manual_seed(seed)
  model = Magi2FormalTransformer(tiny_config()).eval().requires_grad_(False)
  with torch.no_grad():
    for parameter in model.parameters():
      parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
  return model


def _inputs(seed: int = 3, rows: int = 6):
  generator = torch.Generator().manual_seed(seed)
  modality = torch.tensor([2, 0, 1, 0, 2, 1])[:rows]
  x = torch.randn(rows, 4, generator=generator)
  n_text = int((modality == 2).sum())
  text = torch.randn(n_text, 8, generator=generator)
  coords = torch.zeros(rows, 10)
  coords[:, 1:4] = torch.rand(rows, 3, generator=generator) * 4
  coords[:, 4:7] = 4.0
  coords[:, 7:10] = 4.0
  coords[:, 0] = torch.arange(rows, dtype=torch.float32)
  time_features = torch.randn(rows, 64, generator=generator)
  return x, text, coords, modality, time_features


def test_formal_config_defaults_match_released_checkpoint():
  """Config defaults must equal the released MAGI-2 config.json architecture."""

  config = Magi2FormalConfig()
  assert config.num_layers == 40
  assert config.hidden_size == 6144
  assert config.head_dim == 128
  assert config.num_heads_q == 64
  assert config.num_heads_kv == 8
  assert config.video_in_channels == 48
  assert config.audio_in_channels == 64
  assert config.text_in_channels == 5120
  assert config.intermediate_size == 16384
  assert config.multimodal_layers == (0, 1, 38, 39)
  assert config.use_multimodal_rope is True
  assert config.num_streams == 4
  assert config.rope_dim == 96
  assert config.moe_width == 8192
  assert config.moe.num_heads == 16
  assert config.moe.num_experts == 256
  assert config.moe.top_k == 8
  assert config.moe.route_scale == 5.16
  assert config.moe.layers == tuple(range(2, 38))
  assert config.moe.expert_intermediate_size == 2048
  assert config.moe.shared_expert_intermediate_size == 2048
  assert config.moe.modality_specific_expert_intermediate_size == 2048
  assert config.moe.split_merge_intermediate_size == 8192
  assert config.moe.norm_eps == 1e-12
  assert config.moe.swiglu_alpha == 1.702
  assert config.moe.swiglu_limit == 7.0


def test_formal_config_round_trip_and_released_aliases():
  """to_dict/from_dict round trip and the released config.json key aliases."""

  config = Magi2FormalConfig()
  payload = config.to_dict()
  assert payload["moe"]["layers"] == list(range(2, 38))
  assert Magi2FormalConfig.from_dict(payload) == config

  released = {
    "num_layers": 40,
    "hidden_size": 6144,
    "head_dim": 128,
    "num_heads_q": 64,
    "num_heads_kv": 8,
    "video_in_channels": 48,
    "audio_in_channels": 64,
    "text_in_channels": 5120,
    "intermediate_size": 16384,
    "mm_layers": [0, 1, 38, 39],
    "use_multimodal_rope": True,
    "mhc_config": {
      "num_stream": 4
    },
    "moe_config": {
      "num_experts": 256,
      "top_k": 8,
      "route_scale": 5.16,
      "num_heads": 16,
      "moe_layers": list(range(2, 38)),
      "expert_intermediate_size": 2048,
      "shared_expert_intermediate_size": 2048,
      "modality_specific_expert_intermediate_size": 2048,
      "split_merge_intermediate_size": 8192,
    },
    "_class_name": "Magi2FormalTransformerBlock",
    "_diffusers_version": "0.44.0.dev0",
  }
  parsed = Magi2FormalConfig.from_dict(released)
  assert parsed == config


def test_formal_config_rejects_invalid_geometry():
  """Invalid head, MoE-width and RoPE relations must fail validation."""

  bad_cases = [
    dict(num_heads_q=15, num_heads_kv=8),
    dict(hidden_size=130, num_heads_q=16, head_dim=8),
    dict(hidden_size=128, head_dim=2),
  ]
  for overrides in bad_cases:
    try:
      tiny_config(**overrides)
    except ValueError:
      continue
    raise AssertionError(f"config unexpectedly validated: {overrides}")
  bad_moe = Magi2FormalMoEConfig(num_heads=16, split_merge_intermediate_size=15)
  assert bad_moe.num_heads == 16
  try:
    Magi2FormalConfig(moe=bad_moe).validate()
  except ValueError:
    pass
  else:
    raise AssertionError("moe width 15 must not split into 16 heads")


def test_formal_rmsnorm_multiplies_gamma_directly():
  """Formal RMSNorm multiplies ``weight`` (initialized to ones), not ``weight + 1``."""

  norm = Magi2FormalRMSNorm(4)
  assert torch.equal(norm.weight, torch.ones(4))
  x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
  with torch.no_grad():
    norm.weight.fill_(2.0)
  out = norm(x)
  normalized = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
  torch.testing.assert_close(out, normalized * 2.0, atol=1e-6, rtol=1e-6)


def test_formal_swiglu7_uses_halves_not_interleaving():
  """Formal SwiGLU7 takes the first half as gate and the second half as linear."""

  gate = torch.tensor([[0.5, -1.0]])
  linear = torch.tensor([[0.25, 3.0]])
  packed = torch.cat([gate, linear], dim=-1)
  expected = gate.clamp(max=7.0) * torch.sigmoid(
    1.702 * gate.clamp(max=7.0)) * (linear.clamp(-7.0, 7.0) + 1.0)
  torch.testing.assert_close(swiglu7(packed), expected, atol=0, rtol=0)
  interleaved = torch.tensor([[0.5, 0.25, -1.0, 3.0]])
  assert not torch.allclose(swiglu7(interleaved), expected)


def test_formal_fourier_rope_10_axis_and_meta_context():
  """RoPE bands stay CPU truth under a meta context; 10-axis and 3-axis formulas match."""

  with torch.device("meta"):
    rope = Magi2FormalFourierRope(8, True)
  assert rope.bands.device.type == "cpu"
  assert rope.bands.numel() == 1
  coords = torch.tensor([[2.0, 1.0, 2.0, 1.0, 3.0, 4.0, 4.0, 3.0, 4.0, 4.0]])
  out = rope(coords)
  assert out.shape == (1, 8)
  assert torch.isfinite(out).all()

  wide = Magi2FormalFourierRope(96, True)
  coords10 = torch.randn(5, 10)
  coords10[:, 4:7] = coords10[:, 4:7].abs() + 2.0
  coords10[:, 7:10] = coords10[:, 7:10].abs() + 1.0
  out10 = wide(coords10)
  assert out10.shape == (5, 96)
  first = 1
  thw, sizes, refs = coords10[:, first:first + 3], coords10[:, first + 3:first + 6], \
      coords10[:, first + 6:first + 9]
  scales = (refs - 1) / (sizes - 1)
  scales = torch.where((refs == 1) & (sizes == 1), torch.ones_like(scales), scales)
  centers = (sizes - 1) / 2
  centers = centers.clone()
  centers[:, 0] = 0
  pos = torch.cat([coords10[:, :1], (thw - centers) * scales], dim=-1)
  exponent = torch.arange(12, dtype=torch.int64).to(torch.float32) / 12
  bands = 1.0 / (10000.0 ** exponent)
  proj = pos.unsqueeze(-1) * bands
  torch.testing.assert_close(out10,
                             torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1),
                             atol=0,
                             rtol=0)

  wide3 = Magi2FormalFourierRope(96, False)
  coords9 = coords10[:, 1:]
  out9 = wide3(coords9)
  assert out9.shape == (5, 72)


def test_formal_block_meta_shell_and_explicit_config_rebuild():
  """Meta shells keep CPU rope truth; explicit from_dict/from_config rebuild the formal config."""

  with torch.device("meta"):
    block = Magi2FormalTransformerBlock(tiny_config())
  assert block.layers[0].attention.pre_norm.weight.is_meta
  meta_rope = Magi2FormalFourierRope(tiny_config().rope_dim, True)
  assert meta_rope.bands.device.type == "cpu"
  outer = Magi2FormalTransformer(tiny_config())
  assert "pre_adapter.rope.bands" not in dict(outer.named_buffers())
  assert outer.pre_adapter.rope.bands.device.type == "cpu"

  import json
  import tempfile
  from pathlib import Path

  block = Magi2FormalTransformerBlock(tiny_config())
  with tempfile.TemporaryDirectory() as tmp:
    block.save_config(tmp)
    saved = json.loads((Path(tmp) / "config.json").read_text())
    rebuilt = Magi2FormalTransformerBlock.from_dict(saved)
    assert rebuilt.block_config == block.block_config
    rebuilt2 = Magi2FormalTransformerBlock.from_config(saved)
    assert rebuilt2.block_config == block.block_config
    assert "layers.0.attention.linear_g.weight" in rebuilt2.state_dict()


def test_formal_fp32_whitelist_and_rejected_casts_are_atomic():
  """Every FP32-only region is checked and rejected casts leave the whole model untouched."""

  model = tiny_transformer(seed=19)
  assert_formal_fp32_whitelist(model)
  assert_formal_fp32_whitelist(model.block)
  before = {key: (value.dtype, value.detach().clone()) for key, value in model.state_dict().items()}
  for target in (model.block, model):
    with pytest.raises(ValueError, match="FP32 whitelist"):
      target.to(torch.bfloat16)
    for key, value in model.state_dict().items():
      dtype, snapshot = before[key]
      assert value.dtype == dtype, key
      assert torch.equal(value, snapshot), key

  paths = (
    "pre_adapter.video_embedder.weight",
    "post_adapter.final_linear_audio.weight",
    "block.layers.0.attention.q_norm.weight",
    "block.layers.0.attention.k_norm.weight",
    "block.layers.0.attention.linear_g.weight",
    "block.layers.0.attention.sinks",
    "block.layers.0.mhc_attn.proj.weight",
    "block.layers.0.mhc_mlp.bias",
    "block.layers.1.mlp.moe_mlp.router.weight",
    "block.layers.1.mlp.moe_mlp.router.expert_bias",
  )
  for path in paths:
    owner_path, name = path.rsplit(".", 1)
    owner = model.get_submodule(owner_path)
    original = getattr(owner, name)
    replacement = original.detach().bfloat16()
    if isinstance(original, torch.nn.Parameter):
      replacement = torch.nn.Parameter(replacement, requires_grad=original.requires_grad)
    setattr(owner, name, replacement)
    with pytest.raises(ValueError, match="FP32 whitelist"):
      assert_formal_fp32_whitelist(model)
    setattr(owner, name, original)
  assert_formal_fp32_whitelist(model)


def test_formal_fp32_guard_covers_direct_leaf_and_intermediate_casts():
  """Direct leaf/container casts fail atomically, while legal CPU migration remains available."""

  model = tiny_transformer(seed=20)
  targets = (
    ("rms_norm", Magi2FormalRMSNorm(4)),
    ("fp32_grouped_linear", Magi2FormalGroupedLinear(4, 4, dtype=torch.float32)),
    ("fourier_rope", Magi2FormalFourierRope(8, True)),
    ("attention", model.layers[0].attention),
    ("hyper_connection", model.layers[0].mhc_attn),
    ("reference_moe", model.layers[1].mlp.moe_mlp),
    ("dense_mlp", model.layers[0].mlp),
    ("moe_layer", model.layers[1].mlp),
    ("transformer_layer", model.layers[0]),
    ("pre_adapter", model.pre_adapter),
    ("post_adapter", model.post_adapter),
  )
  for name, target in targets:
    before = {
      key: (value.dtype, value.detach().clone())
      for key, value in target.state_dict().items()
    }
    with pytest.raises(ValueError, match="FP32 whitelist"):
      target.to(torch.bfloat16)
    for key, value in target.state_dict().items():
      dtype, snapshot = before[key]
      assert value.dtype == dtype, f"{name}: {key}"
      assert torch.equal(value, snapshot), f"{name}: {key}"
    assert_formal_fp32_whitelist(target)

  before = {key: (value.dtype, value.detach().clone()) for key, value in model.state_dict().items()}
  assert model.to("cpu") is model
  for key, value in model.state_dict().items():
    dtype, snapshot = before[key]
    assert value.device.type == "cpu" and value.dtype == dtype, key
    assert torch.equal(value, snapshot), key
  assert_formal_fp32_whitelist(model)


@pytest.mark.parametrize("heads,groups", [(4, 2), (64, 8)])
def test_formal_attention_gqa_sink_matches_explicit_formula(heads, groups):
  """GQA parity covers 2:1 and the formal 64Q/8KV 8:1 layout with sinks and padding."""

  torch.manual_seed(0)
  rows, dim = 7, 8
  valid = 5
  q = torch.randn(rows, heads, dim).bfloat16()
  k = torch.randn(rows, groups, dim).bfloat16()
  v = torch.randn(rows, groups, dim).bfloat16()
  sinks = torch.randn(heads)
  out = attention_with_sinks(q, k, v, sinks, valid)
  assert out.shape == (rows, heads, dim)
  assert torch.equal(out[valid:], torch.zeros_like(out[valid:]))

  k_full = k[:valid].float().repeat_interleave(heads // groups, dim=1)
  v_full = v[:valid].float().repeat_interleave(heads // groups, dim=1)
  scores = torch.einsum("qhd,khd->hqk", q[:valid].float(), k_full) * dim ** -0.5
  lse = torch.logsumexp(scores, dim=-1)
  base = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_full).to(q.dtype)
  weight = torch.sigmoid(lse.float().T - sinks.float())
  expected = (base.float() * weight[..., None]).to(q.dtype)
  torch.testing.assert_close(out[:valid], expected, atol=0, rtol=0)


def test_formal_attention_valid_zero_is_finite_zero():
  """An empty valid prefix must not evaluate logsumexp/softmax over an empty key axis."""

  q = torch.randn(3, 64, 8).bfloat16()
  k = torch.randn(3, 8, 8).bfloat16()
  v = torch.randn(3, 8, 8).bfloat16()
  out = attention_with_sinks(q, k, v, torch.randn(64), valid=0)
  assert out.shape == q.shape
  assert torch.equal(out, torch.zeros_like(out))
  assert torch.isfinite(out).all()


def test_formal_mhc_pre_post_matches_formula():
  """Formal mHC pre/post reproduce the documented fp32 grouped projection and Sinkhorn math."""

  torch.manual_seed(1)
  n, hidden = 2, 8
  mhc = Magi2FormalHyperConnection(n, hidden, 1, sinkhorn_iterations=2, sinkhorn_epsilon=1e-12)
  with torch.no_grad():
    mhc.proj.weight.normal_(0, 0.05)
    mhc.bias.normal_(0, 0.05)
  s = torch.randn(5, n, hidden).bfloat16()

  class _Ctx:
    sizes = [2, 1, 2]

  ctx = _Ctx()
  h_post, h_res, mixed = mhc.pre(s, ctx)
  flat = s.flatten(1).float()
  normed = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + 1e-6)
  h = F.linear(normed, mhc.proj.weight) + mhc.bias
  pre, post, res = h.split([n, n, n * n], dim=-1)
  weights = torch.sigmoid(pre).to(s.dtype)
  m = torch.softmax(res.view(-1, n, n), dim=-1) + 1e-12
  for _ in range(2):
    m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
    m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
  m = m.to(s.dtype)
  exp_mixed = torch.einsum("tn,tnc->tc", weights.float(), s.float()).to(s.dtype)
  exp_post = (2 * torch.sigmoid(post)).to(s.dtype)
  torch.testing.assert_close(h_post, exp_post, atol=0, rtol=0)
  torch.testing.assert_close(h_res, m, atol=0, rtol=0)
  torch.testing.assert_close(mixed, exp_mixed, atol=0, rtol=0)

  out = torch.randn(5, hidden).bfloat16()
  updated = mhc.post(s, out, h_post, h_res)
  expected = (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) +
              torch.einsum("tn,tc->tnc", h_post.float(), out.float())).to(s.dtype)
  torch.testing.assert_close(updated, expected, atol=0, rtol=0)


def test_formal_attention_keeps_full_sinks_after_tp_shard():
  """TP sharding updates local heads but keeps sinks full FP32 and slices in forward."""

  reset_magi2_groups()
  config = tiny_config()
  attention = Magi2FormalAttention(config, num_modality=3)
  with torch.no_grad():
    attention.sinks.copy_(torch.arange(config.num_heads_q, dtype=torch.float32))
  group = Magi2ParallelGroup(None, 8, 3, replicated_sequence=True)
  attention.shard_for_tp(group)
  assert attention.sinks.shape == (config.num_heads_q, )
  assert attention.sinks.dtype == torch.float32
  assert attention.num_heads_q == 2
  assert attention.num_heads_kv == 1
  torch.testing.assert_close(attention.local_sinks(), attention.sinks[6:8], atol=0, rtol=0)
  reset_magi2_groups()


def _oracle_rms(x, weight, sizes, eps=1e-6, out_dtype=None):
  t = x.float()
  t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
  if weight is None:
    return t.to(out_dtype or x.dtype)
  w = weight.float().view(-1, x.shape[-1])
  if w.shape[0] > 1:
    w = w.repeat_interleave(torch.tensor(sizes), dim=0, output_size=x.shape[0])
    w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
  return (t * w).to(out_dtype or x.dtype)


def _oracle_grouped(x, weight, num_modality, sizes, splits=None):
  if num_modality == 1:
    return F.linear(x, weight)
  weight = weight.view(num_modality, -1, weight.shape[1])
  pieces = []
  inputs = x.split(sizes)
  for index, rows in enumerate(inputs):
    if not rows.shape[0]:
      pieces.append(rows.new_empty(0, weight.shape[1]))
      continue
    pieces.append(rows @ weight[index].t())
  return torch.cat(pieces, dim=0)


def _oracle_rope(x, rope):
  half = rope.shape[-1] // 2
  sin, cos = rope.float()[:, None].tensor_split(2, -1)
  x1, x2, rest = x[..., :half], x[..., half:2 * half], x[..., 2 * half:]
  return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


def _oracle_sink_attention(q, k, v, sinks, valid):
  rows, heads, dim = q.shape
  out = torch.zeros_like(q)
  if valid == 0:
    return out
  repeat = heads // k.shape[1]
  k_full = k[:valid].float().repeat_interleave(repeat, dim=1)
  v_full = v[:valid].float().repeat_interleave(repeat, dim=1)
  scores = torch.einsum("qhd,khd->hqk", q[:valid].float(), k_full) * dim ** -0.5
  lse = torch.logsumexp(scores, dim=-1)
  base = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_full).to(q.dtype)
  weight = torch.sigmoid(lse.float().T - sinks.float())
  out[:valid] = (base.float() * weight[..., None]).to(q.dtype)
  return out


def _oracle_swiglu(x):
  gate, linear = x.float().chunk(2, dim=-1)
  gate = gate.clamp(max=7.0)
  linear = linear.clamp(-7.0, 7.0)
  return gate * torch.sigmoid(1.702 * gate) * (linear + 1.0)


def _oracle_moe(x, sd, prefix, config):
  moe = config.moe
  width = config.moe_width
  d_head = width // moe.num_heads
  d_expert = moe.expert_intermediate_size
  rows = x.shape[0]
  heads = x.view(rows, moe.num_heads, d_head)
  gate = sd[f"{prefix}.router.weight"].view(moe.num_heads, moe.num_experts, d_head).float()
  bias = sd[f"{prefix}.router.expert_bias"].view(moe.num_heads, moe.num_experts)
  logits = torch.einsum("shd,hed->hse", heads.float(), gate)
  scores = torch.sigmoid(logits)
  ids = (scores + bias.view(moe.num_heads, 1, moe.num_experts)).topk(moe.top_k, dim=-1).indices
  probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=moe.norm_eps) * moe.route_scale
  out = torch.zeros(rows, moe.num_heads, d_head, dtype=torch.float32)
  w_gate_up = sd[f"{prefix}.W_gate_up"]
  w_down = sd[f"{prefix}.W_down"]
  for head in range(moe.num_heads):
    flat = ids[head].flatten()
    order = torch.argsort(flat, stable=True)
    tokens = order // moe.top_k
    weights = probs[head].flatten()[order]
    inputs = heads[:, head].index_select(0, tokens)
    outputs = torch.empty_like(inputs)
    start = 0
    for expert, count in enumerate(torch.bincount(flat, minlength=moe.num_experts).tolist()):
      if count:
        gate_up = w_gate_up[head * moe.num_experts + expert]
        down = w_down[head * moe.num_experts + expert]
        w_gate = gate_up[:d_expert].t()
        w_up = gate_up[d_expert:].t()
        piece = inputs[start:start + count]
        hidden = _oracle_swiglu(torch.cat([piece @ w_gate, piece @ w_up], dim=-1)).to(x.dtype)
        outputs[start:start + count] = hidden @ down.t()
        start += count
    out[:, head].index_add_(0, tokens, outputs.float() * weights[:, None])
  return out.to(x.dtype).reshape(rows, -1)


def oracle_forward(sd, config, x, text, coords, modality, time_features, valid):
  """Independent pure-PyTorch reference forward over the shared formal state dict."""

  rows = modality.shape[0]
  perm = torch.argsort(modality, stable=True)
  inv_perm = torch.argsort(perm)
  sizes = [int(v) for v in torch.bincount(modality, minlength=3)]
  width = config.virtual_width
  n = config.num_streams
  head_dim = config.head_dim
  q_size = config.num_heads_q * head_dim
  kv_size = config.num_heads_kv * head_dim

  # 10-axis RoPE.
  first = 1 if config.use_multimodal_rope else 0
  thw, grid, refs = coords[:, first:first + 3], coords[:, first + 3:first + 6], \
      coords[:, first + 6:first + 9]
  scales = (refs - 1) / (grid - 1)
  scales = torch.where((refs == 1) & (grid == 1), torch.ones_like(scales), scales)
  centers = (grid - 1) / 2
  centers = centers.clone()
  centers[:, 0] = 0
  pos = (thw - centers) * scales
  if first:
    pos = torch.cat([coords[:, :1], pos], dim=-1)
  exponent = torch.arange(config.rope_dim // 8, dtype=torch.int64).to(
    torch.float32) / (config.rope_dim // 8)
  bands = 1.0 / (10000.0 ** exponent)
  proj = pos.unsqueeze(-1) * bands
  rope = torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)

  # Pre-adapter into modality order.
  hidden = torch.empty(rows, width, dtype=torch.bfloat16)
  outputs = hidden.split(sizes)
  index_parts = perm.split(sizes)
  if sizes[2]:
    outputs[2].copy_(
      F.linear(text.float(), sd["pre_adapter.text_embedder.weight"],
               sd["pre_adapter.text_embedder.bias"]))
  for kind, name, channels in ((1, "audio", config.audio_in_channels), (0, "video",
                                                                        config.video_in_channels)):
    if sizes[kind]:
      linear = (sd[f"pre_adapter.{name}_embedder.weight"], sd[f"pre_adapter.{name}_embedder.bias"])
      tokens = x[index_parts[kind], :channels].float()
      outputs[kind].copy_(F.linear(tokens, *linear))
  hidden[:, :time_features.shape[-1]] = time_features[perm].to(hidden.dtype)

  def mhc_pre(streams, prefix, num_modality):
    flat = streams.flatten(1)
    normed = _oracle_rms(flat, None, [], 1e-6, torch.float32)
    h = _oracle_grouped(normed, sd[f"{prefix}.proj.weight"], num_modality,
                        sizes) + sd[f"{prefix}.bias"]
    pre, post, res = h.split([n, n, n * n], dim=-1)
    weights = torch.sigmoid(pre).to(streams.dtype)
    m = torch.softmax(res.view(rows, n, n), dim=-1) + 1e-12
    for _ in range(config.sinkhorn_iterations):
      m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
      m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
    m = m.to(streams.dtype)
    mixed = torch.einsum("tn,tnc->tc", weights.float(), streams.float()).to(streams.dtype)
    return (2 * torch.sigmoid(post)).to(streams.dtype), m, mixed

  def mhc_post(streams, branch_out, h_post, h_res):
    spread = torch.einsum("tn,tc->tnc", h_post.float(), branch_out.float())
    return (torch.einsum("tij,tjc->tic", h_res.float(), streams.float()) + spread).to(streams.dtype)

  streams = hidden.view(rows, n, -1)
  for layer in range(config.num_layers):
    prefix = f"block.layers.{layer}"
    attention = f"{prefix}.attention"
    num_modality = 3 if layer in config.multimodal_layers else 1
    h_post, h_res, branch = mhc_pre(streams, f"{prefix}.mhc_attn", num_modality)
    normed = _oracle_rms(branch, sd[f"{attention}.pre_norm.weight"], sizes, 1e-6, torch.bfloat16)
    gate = _oracle_grouped(normed.float(), sd[f"{attention}.linear_g.weight"], num_modality, sizes)
    qkv = _oracle_grouped(normed, sd[f"{attention}.linear_qkv.weight"], num_modality, sizes)
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=1)
    q = q.view(rows, config.num_heads_q, head_dim)
    k = k.view(rows, config.num_heads_kv, head_dim)
    v = v.view(rows, config.num_heads_kv, head_dim)
    q = _oracle_rope(
      _oracle_rms(q, sd[f"{attention}.q_norm.weight"], sizes, 1e-6, torch.float32)[inv_perm], rope)
    k = _oracle_rope(
      _oracle_rms(k, sd[f"{attention}.k_norm.weight"], sizes, 1e-6, torch.float32)[inv_perm], rope)
    v = v[inv_perm]
    attention_out = _oracle_sink_attention(q, k, v, sd[f"{attention}.sinks"], valid)
    gate = torch.sigmoid(gate).view(rows, config.num_heads_q).float()
    proj_in = (attention_out[perm].float() * gate[..., None]).flatten(1).bfloat16()
    attention_out = _oracle_grouped(proj_in, sd[f"{attention}.linear_proj.weight"], num_modality,
                                    sizes)
    streams = mhc_post(streams, attention_out, h_post, h_res)

    h_post, h_res, branch = mhc_pre(streams, f"{prefix}.mhc_mlp", num_modality)
    mlp = f"{prefix}.mlp"
    if layer in config.moe.layers:
      normed = _oracle_rms(branch, sd[f"{mlp}.pre_norm.weight"], sizes, 1e-6, torch.bfloat16)
      split = _oracle_grouped(normed, sd[f"{mlp}.split_linear.weight"], 1, [rows])
      routed = _oracle_grouped(_oracle_moe(split, sd, f"{mlp}.moe_mlp", config),
                               sd[f"{mlp}.merge_linear.weight"], 1, [rows])
      shared = _oracle_grouped(normed, sd[f"{mlp}.shared_gate_up_proj.weight"], 1, [rows])
      shared = _oracle_grouped(
        _oracle_swiglu(shared).to(torch.bfloat16), sd[f"{mlp}.shared_down_proj.weight"], 1, [rows])
      specific = _oracle_grouped(normed, sd[f"{mlp}.modality_gate_up_proj.weight"], 3, sizes)
      specific = _oracle_grouped(
        _oracle_swiglu(specific).to(torch.bfloat16), sd[f"{mlp}.modality_down_proj.weight"], 3,
        sizes)
      mlp_out = routed + (shared + specific)
    else:
      normed = _oracle_rms(branch, sd[f"{mlp}.pre_norm.weight"], sizes, 1e-6, torch.bfloat16)
      gate_up = _oracle_grouped(normed, sd[f"{mlp}.gate_up_proj.weight"], num_modality, sizes)
      activated = _oracle_swiglu(gate_up).to(torch.bfloat16)
      mlp_out = _oracle_grouped(activated, sd[f"{mlp}.down_proj.weight"], num_modality, sizes)
    streams = mhc_post(streams, mlp_out, h_post, h_res)
  hidden = streams.reshape(rows, -1)

  out_dim = max(config.video_in_channels, config.audio_in_channels)
  out = torch.zeros(rows, out_dim, dtype=torch.float32)
  inputs = hidden.split(sizes)
  for kind, name, channels in ((0, "video", config.video_in_channels), (1, "audio",
                                                                        config.audio_in_channels)):
    if sizes[kind]:
      weight = sd[f"post_adapter.final_linear_{name}.weight"].float()
      y = F.linear(_oracle_rms(inputs[kind], None, [], 1e-6, torch.float32), weight)
      out[index_parts[kind], :channels] = y
  return out


def test_formal_transformer_tp1_matches_reference_oracle():
  """TP1 formal transformer must match the independent reference arithmetic."""

  reset_magi2_groups()
  model = tiny_transformer(seed=5)
  sd = {key: value.detach().clone() for key, value in model.state_dict().items()}
  x, text, coords, modality, time_features = _inputs()
  with torch.no_grad():
    actual = model(x, text, coords, modality, time_features, modality.shape[0])
    expected = oracle_forward(sd, model.config, x, text, coords, modality, time_features,
                              modality.shape[0])
  assert actual.shape == expected.shape == (6, 4)
  rel = float((actual - expected).norm() / expected.norm().clamp_min(1e-6))
  max_abs = float((actual - expected).abs().max())
  print(f"[formal TP1 parity] rel_l2={rel:.3e} max_abs={max_abs:.3e}")
  assert rel < 5e-3, f"relative error {rel:.3e} exceeds tolerance"


def test_formal_transformer_padding_time_features_and_text_slice():
  """Cover valid-row padding, time_features overwrite, text slice and SP1 identity."""

  reset_magi2_groups()
  model = tiny_transformer(seed=7)
  sd = {key: value.detach().clone() for key, value in model.state_dict().items()}
  x, text, coords, modality, time_features = _inputs(rows=6)
  valid = 5
  with torch.no_grad():
    actual = model(x, text, coords, modality, time_features, valid)
    expected = oracle_forward(sd, model.config, x, text, coords, modality, time_features, valid)
    padded = model(x, text, coords, modality, torch.zeros_like(time_features), valid)
  rel = float((actual - expected).norm() / expected.norm().clamp_min(1e-6))
  assert rel < 5e-3, f"padded relative error {rel:.3e}"
  assert not torch.equal(actual, padded)
  assert actual.shape == (6, 4)

  # Extra trailing text rows must be ignored by the ``text[first:last]`` slice.
  extra_text = torch.cat([text, torch.full((1, 8), 1000.0)], dim=0)
  with torch.no_grad():
    sliced = model(x, extra_text, coords, modality, time_features, modality.shape[0])
  torch.testing.assert_close(sliced,
                             model(x, text, coords, modality, time_features, modality.shape[0]),
                             atol=0,
                             rtol=0)
  # SP1 identity: output rows stay in sequence order and the model exposes no split/gather.
  assert model.prepare_metadata(coords, modality, 6)[0].split_sizes == [6]


@pytest.mark.parametrize("modality_rows,valid", [
  ([2, 0, 1, 0, 2, 1], 0),
  ([0, 0, 0, 0], 4),
  ([2, 2, 2], 2),
  ([2, 0, 2, 0], 3),
])
def test_formal_transformer_valid_zero_and_missing_modalities(modality_rows, valid):
  """Empty valid prefixes and absent video/audio/text modalities match the independent oracle."""

  reset_magi2_groups()
  model = tiny_transformer(seed=23)
  state = {key: value.detach().clone() for key, value in model.state_dict().items()}
  modality = torch.tensor(modality_rows)
  rows = modality.shape[0]
  generator = torch.Generator().manual_seed(29)
  x = torch.randn(rows, 4, generator=generator)
  text = torch.randn(int((modality == 2).sum()), 8, generator=generator)
  coords = torch.zeros(rows, 10)
  coords[:, 1:4] = torch.rand(rows, 3, generator=generator) * 4
  coords[:, 4:7] = 4.0
  coords[:, 7:10] = 4.0
  coords[:, 0] = torch.arange(rows, dtype=torch.float32)
  time_features = torch.randn(rows, 64, generator=generator)
  with torch.no_grad():
    actual = model(x, text, coords, modality, time_features, valid)
    expected = oracle_forward(state, model.config, x, text, coords, modality, time_features, valid)
  assert actual.shape == expected.shape == (rows, 4)
  assert torch.isfinite(actual).all()
  if not expected.any():
    assert torch.equal(actual, expected)
  else:
    rel = float((actual - expected).norm() / expected.norm().clamp_min(1e-6))
    assert rel < 5e-3, f"degenerate relative error {rel:.3e}"


def test_packed_experts_config_round_trip_never_builds_bf16_banks():
  """The formal config preserves packed mode through both outer and inner reconstruction."""

  moe = dataclasses.replace(Magi2FormalMoEConfig(), layers=(1, ))
  config = dataclasses.replace(
    Magi2FormalConfig(),
    num_layers=2,
    multimodal_layers=(),
    moe=moe,
    packed_experts=True,
  )
  with torch.device("meta"):
    outer = Magi2FormalTransformer(config)
    inner = Magi2FormalTransformerBlock.from_dict(config.to_dict())
  assert outer.packed_experts is True
  assert inner.packed_experts is True
  assert outer.block.block_config.packed_experts is True
  for model in (outer, inner):
    moe_shell = model.layers[1].mlp.moe_mlp
    assert moe_shell.packed is True
    assert list(moe_shell.parameters()) == []
    assert moe_shell.state_dict() == {}
