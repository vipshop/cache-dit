"""Tests for FLUX.2 MLP structures in cache-dit's native FP8 fused-MLP passes."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.fp8.linear import QW8A16Linear, QW8A8Linear
from cache_dit.quantization.fp8.passes import apply_fused_mlp_passes
from cache_dit.quantization.serialization import load_quantized_component, save_quantized_component

requires_native_fp8 = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0)
  or not cuda_ext_is_available(),
  reason="cache-dit native FP8 requires sm120 and the compiled extension",
)


@pytest.fixture(autouse=True)
def _dynamo_guard():
  """Isolate Dynamo caches and allow repeated compilations of patched modules."""

  with torch._dynamo.config.patch(recompile_limit=64):
    yield
  torch._dynamo.reset()


@pytest.fixture
def bypass_symbol_check(monkeypatch):
  """Skip pybind symbol lookup for pure structural tests on CPU-only runners."""

  monkeypatch.setattr("cache_dit.quantization.fp8.passes._check_new_fp8_symbols",
                      lambda names: None)


def _to_cpu_fp8(module: nn.Module, mode: str = "per_row", weight_only: bool = False) -> None:
  """Replace child ``nn.Linear`` with uninitialized native FP8 modules for structure tests."""

  cls = QW8A16Linear if weight_only else QW8A8Linear
  for name, child in list(module.named_children()):
    if isinstance(child, nn.Linear):
      kwargs = {"bias": child.bias is not None}
      if not weight_only:
        kwargs["mode"] = mode
      setattr(module, name, cls(child.in_features, child.out_features, **kwargs))
    else:
      _to_cpu_fp8(child, mode=mode, weight_only=weight_only)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def _make_parallel(dim: int = 256, heads: int = 4, dim_head: int = 64, mlp_ratio: float = 3.0):
  from diffusers.models.transformers.transformer_flux2 import (
    Flux2ParallelSelfAttention,
    Flux2ParallelSelfAttnProcessor,
  )

  return Flux2ParallelSelfAttention(
    query_dim=dim,
    heads=heads,
    dim_head=dim_head,
    mlp_ratio=mlp_ratio,
    out_dim=dim,
    bias=False,
    out_bias=True,
    processor=Flux2ParallelSelfAttnProcessor(),
  )


# Structural pass tests (CPU-friendly, no kernel execution).


def test_flux2_feed_forward_pass_match_and_idempotency(bypass_symbol_check):
  from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward

  root = nn.Module()
  root.ff = Flux2FeedForward(dim=128, inner_dim=256, bias=False)
  _to_cpu_fp8(root.ff)
  assert apply_fused_mlp_passes(root) == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 1,
    "swiglu_parallel": 0
  }
  assert hasattr(root.ff, "_fp8_original_forward")
  bound = root.ff.forward
  assert apply_fused_mlp_passes(root) == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 0,
    "swiglu_parallel": 0
  }
  assert root.ff.forward is bound


def test_flux2_feed_forward_negative_structures(bypass_symbol_check):
  from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward

  ff_plain_in = Flux2FeedForward(dim=128, inner_dim=256).eval()
  ff_plain_in.linear_out = QW8A8Linear(256, 128, "per_row", bias=False)

  ff_bad_act = Flux2FeedForward(dim=128, inner_dim=256).eval()
  _to_cpu_fp8(ff_bad_act)
  ff_bad_act.act_fn.gate_fn = nn.GELU()

  ff_wo = Flux2FeedForward(dim=128, inner_dim=256).eval()
  _to_cpu_fp8(ff_wo, weight_only=True)

  root = nn.ModuleList([ff_plain_in, ff_bad_act, ff_wo])
  assert apply_fused_mlp_passes(root) == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 0,
    "swiglu_parallel": 0
  }


def test_flux2_parallel_pass_match_skip_reasons_and_idempotency(bypass_symbol_check, caplog):
  from diffusers.models.transformers.transformer_flux2 import Flux2KVParallelSelfAttnProcessor

  from cache_dit.models.pipelines.flux2_klein.attention import _FusedFlux2ParallelSelfAttnProcessor

  root = nn.Module()
  root.stock = _make_parallel()
  _to_cpu_fp8(root.stock, mode="per_row")

  root.kv = _make_parallel()
  root.kv.set_processor(Flux2KVParallelSelfAttnProcessor())
  _to_cpu_fp8(root.kv, mode="per_row")

  root.fused_proc = _make_parallel()
  root.fused_proc.set_processor(_FusedFlux2ParallelSelfAttnProcessor())
  _to_cpu_fp8(root.fused_proc, mode="per_row")

  root.unaligned = _make_parallel(dim=100, heads=2, dim_head=50)  # inner_dim=100, 100 % 8 != 0
  _to_cpu_fp8(root.unaligned, mode="per_row")

  # inner_dim=128, mlp_hidden_dim=320 -> cols=448 (cols % 16 == 0 but cols % 128 != 0).
  root.per_block_unaligned = _make_parallel(dim=128, heads=2, dim_head=64, mlp_ratio=2.5)
  _to_cpu_fp8(root.per_block_unaligned, mode="per_block")

  with caplog.at_level("INFO"):
    counts = apply_fused_mlp_passes(root)

  assert counts == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0, "swiglu_parallel": 1}
  assert hasattr(root.stock, "_fp8_original_forward")
  for skipped in (root.kv, root.fused_proc, root.unaligned, root.per_block_unaligned):
    assert not hasattr(skipped, "_fp8_original_forward")
  joined = caplog.text
  assert "FLUX.2 single-stream fused SwiGLU skipped" in joined
  assert "non-stock attention processor" in joined
  assert "unsupported geometry or alignment" in joined

  second = apply_fused_mlp_passes(root)
  assert sum(second.values()) == 0


def test_flux2_parallel_rejects_tp_wrapped_to_out(bypass_symbol_check, monkeypatch):
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    LinearShardSpec,
    RowParallelLinear,
    TPGroupRuntime,
  )

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  rt = TPGroupRuntime(SimpleNamespace(group_name="tp"))
  attn = _make_parallel()
  _to_cpu_fp8(attn)
  attn.to_out = RowParallelLinear(
    attn.to_out,
    rt,
    LinearShardSpec(mode="rowwise"),
    ActivationLayout("shard_last", "replicate"),
  )
  assert apply_fused_mlp_passes(attn) == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 0,
    "swiglu_parallel": 0
  }
  assert not hasattr(attn, "_fp8_original_forward")


def test_flux2_parallel_async_ulysses_pre_patch_skips(bypass_symbol_check, monkeypatch, caplog):
  from diffusers.models.transformers.transformer_flux2 import Flux2ParallelSelfAttnProcessor

  from cache_dit.distributed.transformers.async_ulysses import registry as async_registry

  orig_call = Flux2ParallelSelfAttnProcessor.__call__
  monkeypatch.setattr(Flux2ParallelSelfAttnProcessor, "__call__",
                      lambda *a, **kw: orig_call(*a, **kw))
  monkeypatch.setitem(
    async_registry.AsyncUlyssesRegistry._original_methods,
    (Flux2ParallelSelfAttnProcessor, "__call__"),
    orig_call,
  )
  attn = _make_parallel()
  _to_cpu_fp8(attn)
  with caplog.at_level("INFO"):
    counts = apply_fused_mlp_passes(attn)
  assert sum(counts.values()) == 0
  assert "async Ulysses patched processor" in caplog.text


def test_flux2_passes_fail_fast_when_extension_lacks_new_symbols(monkeypatch):
  import cache_dit.kernels.cuda_ext as cuda_ext
  from diffusers.models.attention import FeedForward
  from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward

  def build_root():
    root = nn.Module()
    root.gelu_ff = FeedForward(dim=128, inner_dim=256, activation_fn="gelu")
    _to_cpu_fp8(root.gelu_ff)
    root.ff = Flux2FeedForward(dim=128, inner_dim=256).eval()
    _to_cpu_fp8(root.ff)
    root.attn = _make_parallel()
    _to_cpu_fp8(root.attn)
    return root

  for fake_ops in (
      SimpleNamespace(),
      SimpleNamespace(fp8_quantize_swiglu_gate_first=lambda *a: None),
      SimpleNamespace(fp8_quantize_swiglu_concat=lambda *a: None),
  ):
    monkeypatch.setattr(cuda_ext, "_get_required_ops_module", lambda ops=fake_ops: ops)
    root = build_root()
    with pytest.raises(RuntimeError, match="Rebuild"):
      apply_fused_mlp_passes(root)
    for child in (root.gelu_ff, root.ff, root.attn):
      assert not hasattr(child, "_fp8_original_forward")


def test_flux2_parallel_source_fingerprint_mismatch_skips(bypass_symbol_check, monkeypatch, caplog):
  import inspect

  from diffusers.models.transformers.transformer_flux2 import Flux2ParallelSelfAttnProcessor

  real_getsource = inspect.getsource

  def swapped_cat(obj):
    source = real_getsource(obj)
    if obj is Flux2ParallelSelfAttnProcessor.__call__:
      source = source.replace("torch.cat([hidden_states, mlp_hidden_states]",
                              "torch.cat([mlp_hidden_states, hidden_states]")
    return source

  monkeypatch.setattr(inspect, "getsource", swapped_cat)
  attn = _make_parallel()
  _to_cpu_fp8(attn)
  with caplog.at_level("INFO"):
    counts = apply_fused_mlp_passes(attn)
  assert counts["swiglu_parallel"] == 0
  assert not hasattr(attn, "_fp8_original_forward")
  assert "upstream processor source changed" in caplog.text

  def unreadable(obj):
    raise OSError("no source available")

  monkeypatch.setattr(inspect, "getsource", unreadable)
  attn_os = _make_parallel()
  _to_cpu_fp8(attn_os)
  with caplog.at_level("INFO"):
    counts_os = apply_fused_mlp_passes(attn_os)
  assert counts_os["swiglu_parallel"] == 0
  assert not hasattr(attn_os, "_fp8_original_forward")


def test_flux2_swiglu_source_fingerprint_swap_skips(bypass_symbol_check, monkeypatch, caplog):
  import inspect

  from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward, Flux2SwiGLU

  real_getsource = inspect.getsource

  def swapped_halves(obj):
    source = real_getsource(obj)
    if obj is Flux2SwiGLU.forward:
      source = source.replace("self.gate_fn(x[..., :half]) * x[..., half:]",
                              "self.gate_fn(x[..., half:]) * x[..., :half]")
    return source

  monkeypatch.setattr(inspect, "getsource", swapped_halves)
  root = nn.Module()
  root.ff = Flux2FeedForward(dim=128, inner_dim=256).eval()
  _to_cpu_fp8(root.ff)
  root.attn = _make_parallel()
  _to_cpu_fp8(root.attn)
  with caplog.at_level("INFO"):
    counts = apply_fused_mlp_passes(root)
  assert counts == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0, "swiglu_parallel": 0}
  assert not hasattr(root.ff, "_fp8_original_forward")
  assert not hasattr(root.attn, "_fp8_original_forward")
  assert "upstream SwiGLU source changed" in caplog.text


def test_flux2_klein_scale_pass_counts(bypass_symbol_check, caplog):
  from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward

  for ff_count, par_count in ((10, 20), (16, 24)):
    root = nn.Module()
    root.ffs = nn.ModuleList(
      [Flux2FeedForward(dim=128, inner_dim=384, bias=False) for _ in range(ff_count)])
    root.par = nn.ModuleList(
      [_make_parallel(dim=128, heads=2, dim_head=64) for _ in range(par_count)])
    _to_cpu_fp8(root)
    assert apply_fused_mlp_passes(root) == {
      "gelu_mlp": 0,
      "gelu_proj": 0,
      "swiglu": ff_count,
      "swiglu_parallel": par_count,
    }

  train_root = nn.Module()
  train_root.attn = _make_parallel()
  _to_cpu_fp8(train_root.attn)
  train_root.train()
  with caplog.at_level("WARNING"):
    apply_fused_mlp_passes(train_root)
  assert "FLUX.2 fused MLP passes defer" in caplog.text


def test_flux2_parallel_skip_reasons_for_linears_and_homonyms(bypass_symbol_check, caplog):
  fake_ff_cls = type("Flux2FeedForward", (nn.Module, ), {"__module__": "user_module"})
  fake_ff = fake_ff_cls()
  fake_ff.act_fn = nn.SiLU()
  fake_ff.linear_in = QW8A8Linear(128, 512, "per_row", bias=False)
  fake_ff.linear_out = QW8A8Linear(256, 128, "per_row", bias=False)

  unquantized_proj = _make_parallel()
  unquantized_proj.to_out = QW8A8Linear(unquantized_proj.to_out.in_features,
                                        unquantized_proj.to_out.out_features,
                                        "per_row",
                                        bias=True)

  weight_only_down = _make_parallel()
  weight_only_down.to_qkv_mlp_proj = QW8A8Linear(
    weight_only_down.to_qkv_mlp_proj.in_features,
    weight_only_down.to_qkv_mlp_proj.out_features,
    "per_row",
    bias=False,
  )
  weight_only_down.to_out = QW8A16Linear(
    weight_only_down.to_out.in_features,
    weight_only_down.to_out.out_features,
    bias=True,
  )

  root = nn.ModuleList([fake_ff, unquantized_proj, weight_only_down])
  with caplog.at_level("INFO"):
    counts = apply_fused_mlp_passes(root)
  assert sum(counts.values()) == 0
  assert "unquantized or excluded linear" in caplog.text
  assert "TP-sharded or weight-only linear" in caplog.text


def test_gate_first_with_gate_and_require_symbol_errors(monkeypatch):
  from cache_dit.kernels import fp8 as fp8_kernels
  from cache_dit.quantization.fp8.fused import fused_swiglu_mlp

  x = torch.randn(2, 128, dtype=torch.bfloat16)
  up = QW8A8Linear(128, 512, "per_row", bias=False)
  down = QW8A8Linear(256, 128, "per_row", bias=False)
  gate = QW8A8Linear(128, 256, "per_row", bias=False)
  with pytest.raises(ValueError, match="gate_first=True"):
    fused_swiglu_mlp(x, up, down, gate=gate, gate_first=True)

  legacy_ops = (
    "fp8_quantize",
    "fp8_quantize_swiglu",
    "fp8_gemm",
    "fp8_gemm_activation",
    "fp8_quantize_gemm",
    "fp8_gemm_weight_only",
  )
  fake_ops = SimpleNamespace(**{name: (lambda *a: None) for name in legacy_ops})
  monkeypatch.setattr(fp8_kernels, "_get_required_ops_module", lambda: fake_ops)
  with pytest.raises(RuntimeError, match="Rebuild") as excinfo:
    fp8_kernels._require_fp8_ops_symbol("fp8_quantize_swiglu_gate_first")
  assert "required by fp8_quantize_swiglu_gate_first" not in str(excinfo.value)


# Numerical, compile and lifecycle tests on native FP8 (sm120).


@requires_native_fp8
@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
@pytest.mark.parametrize("hidden", [512, 500])
@pytest.mark.parametrize("bias", [False, True])
def test_flux2_feed_forward_fused_matches_unfused_and_compiles(mode: str, hidden: int,
                                                               bias: bool) -> None:
  from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward

  torch.manual_seed(1619)
  base = Flux2FeedForward(dim=128, inner_dim=hidden, bias=bias).cuda().to(torch.bfloat16).eval()
  reference = Flux2FeedForward(dim=128, inner_dim=hidden,
                               bias=bias).cuda().to(torch.bfloat16).eval()
  model = Flux2FeedForward(dim=128, inner_dim=hidden, bias=bias).cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(base.state_dict())
  model.load_state_dict(base.state_dict())

  quantize(
    reference,
    QuantizeConfig(backend="cache_dit", quant_type=f"float8_{mode}", regional_quantize=False))
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type=f"float8_{mode}",
                   regional_quantize=False,
                   fp8_fused_mlp=True),
  )
  assert model._fp8_fused_mlp_targets == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 1,
    "swiglu_parallel": 0
  }

  x = torch.randn(2, 7, 128, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected = reference(x)
    actual = model(x)
    assert torch.equal(actual, expected)

    compiled = torch.compile(model, fullgraph=True)
    compiled_actual = compiled(x)
    assert torch.equal(compiled_actual, actual)
    assert torch.equal(compiled_actual, expected)

    x2 = torch.randn(3, 19, 128, dtype=torch.bfloat16, device="cuda")
    assert torch.equal(compiled(x2), reference(x2))

    assert sum(apply_fused_mlp_passes(model).values()) == 0
    assert torch.equal(model(x), expected)

    model.train()
    assert torch.equal(model(x), expected)
    model.eval()
    assert torch.equal(model(x), expected)

  if mode == "per_row" and hidden == 512 and not bias:
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
      model(x)
      torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages()]
    assert any("quantize_swiglu_per_row_kernel" in name for name in names), names
    assert not any("silu_kernel" in name for name in names), names


@requires_native_fp8
@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
def test_flux2_parallel_fused_matches_unfused_compiles_and_falls_back(mode: str,
                                                                      monkeypatch) -> None:
  from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed

  torch.manual_seed(1620)
  dim, heads, dim_head = 256, 4, 64
  reference = _make_parallel(dim, heads, dim_head).cuda().to(torch.bfloat16).eval()
  model = _make_parallel(dim, heads, dim_head).cuda().to(torch.bfloat16).eval()
  model.load_state_dict(reference.state_dict())

  quantize(
    reference,
    QuantizeConfig(backend="cache_dit", quant_type=f"float8_{mode}", regional_quantize=False))
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type=f"float8_{mode}",
                   regional_quantize=False,
                   fp8_fused_mlp=True),
  )
  assert model._fp8_fused_mlp_targets == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 0,
    "swiglu_parallel": 1
  }

  S = 24
  x = torch.randn(2, S, dim, dtype=torch.bfloat16, device="cuda")
  ids = torch.arange(S, device="cuda", dtype=torch.float32).unsqueeze(-1).repeat(1, 4)
  rope = Flux2PosEmbed(theta=2000, axes_dim=[dim_head])(ids)
  mask = torch.zeros(1, 1, S, S, dtype=torch.bfloat16, device="cuda")
  mask[..., :2] = -10000.0

  # Eager fused is bitwise identical to eager unfused for every input combination; under
  # torch.compile(fullgraph=True), norms/SDPA/RoPE also enter Inductor and can round slightly
  # differently than eager, so fused compile must be close to eager unfused and no worse
  # than unfused compile relative to eager unfused.
  for kw in ({}, {"attention_mask": mask}, {"image_rotary_emb": rope}):
    with torch.no_grad():
      expected = reference(x, **kw)
      actual = model(x, **kw)
      assert torch.equal(actual, expected)
      compiled_fused = torch.compile(model, fullgraph=True)(x, **kw)
      compiled_unfused = torch.compile(reference, fullgraph=True)(x, **kw)
      rel_f = _rel_l2(compiled_fused, expected)
      rel_u = _rel_l2(compiled_unfused, expected)
      assert rel_f < 0.03
      assert rel_f <= rel_u + 5e-3

  if mode == "per_row":
    from torch.profiler import ProfilerActivity, profile

    compiled_per_row = torch.compile(model, fullgraph=True)
    torch.cuda.synchronize()
    with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
      compiled_per_row(x)
      torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages()]
    assert any("quantize_swiglu_per_row_kernel" in name for name in names), names
    assert not any("silu_kernel" in name for name in names), names

  x_dyn = torch.randn(2, 40, dim, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected_dyn = reference(x_dyn)
    actual_dyn = model(x_dyn)
    compiled_dyn = torch.compile(model, fullgraph=True)(x_dyn)
  assert torch.equal(actual_dyn, expected_dyn)
  assert _rel_l2(compiled_dyn, expected_dyn) < 0.03

  act_calls = []
  orig_act_forward = model.mlp_act_fn.forward

  def counting_act(x_act):
    act_calls.append(1)
    return orig_act_forward(x_act)

  monkeypatch.setattr(model.mlp_act_fn, "forward", counting_act)

  with torch.no_grad():
    out_extra = model(x, attention_mask=mask, unexpected_kwarg=123)
    expected_extra = reference(x, attention_mask=mask, unexpected_kwarg=123)
  assert torch.equal(out_extra, expected_extra)
  assert len(act_calls) == 1

  act_calls.clear()
  with torch.no_grad():
    model(x, attention_mask=mask)
  assert act_calls == []

  model.train()
  with torch.no_grad():
    out_train = model(x)
    expected_train = reference(x)
  model.eval()
  assert torch.equal(out_train, expected_train)
  assert len(act_calls) == 1

  act_calls.clear()
  stock_cls = model.processor.__class__
  patched_call = stock_cls.__call__

  def wrapped_call(proc_self, *args, **kw):
    act_calls.append(99)
    return patched_call(proc_self, *args, **kw)

  monkeypatch.setattr(stock_cls, "__call__", wrapped_call)
  with torch.no_grad():
    out_after_patch = model(x)
    expected_after_patch = reference(x)
  assert torch.equal(out_after_patch, expected_after_patch)
  assert 99 in act_calls


@requires_native_fp8
@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
def test_flux2_regional_blocks_quantize_and_fuse(mode: str) -> None:
  from diffusers.models.transformers.transformer_flux2 import (
    Flux2SingleTransformerBlock,
    Flux2TransformerBlock,
  )

  class Holder(nn.Module):
    _repeated_blocks = ["Flux2TransformerBlock", "Flux2SingleTransformerBlock"]

    def __init__(self):
      super().__init__()
      self.d = nn.ModuleList([
        Flux2TransformerBlock(dim=128, num_attention_heads=2, attention_head_dim=64, mlp_ratio=3.0)
      ])
      self.s = nn.ModuleList([
        Flux2SingleTransformerBlock(dim=128,
                                    num_attention_heads=2,
                                    attention_head_dim=64,
                                    mlp_ratio=3.0)
      ])

  torch.manual_seed(1621)
  base = Holder().cuda().to(torch.bfloat16).eval()
  reference = Holder().cuda().to(torch.bfloat16).eval()
  model = Holder().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(base.state_dict())
  model.load_state_dict(base.state_dict())

  quantize(reference,
           QuantizeConfig(backend="cache_dit", quant_type=f"float8_{mode}", regional_quantize=True))
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type=f"float8_{mode}",
                   regional_quantize=True,
                   fp8_fused_mlp=True),
  )
  assert model._fp8_fused_mlp_targets == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 2,
    "swiglu_parallel": 1
  }

  h = torch.randn(1, 16, 128, dtype=torch.bfloat16, device="cuda")
  txt = torch.randn(1, 6, 128, dtype=torch.bfloat16, device="cuda")
  temb6 = torch.randn(1, 768, dtype=torch.bfloat16, device="cuda")
  temb3 = torch.randn(1, 384, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    exp_h, exp_txt = reference.d[0](h, txt, temb6, temb6)
    act_h, act_txt = model.d[0](h, txt, temb6, temb6)
    exp_s = reference.s[0](h, None, temb3)
    act_s = model.s[0](h, None, temb3)
  assert torch.equal(act_h, exp_h) and torch.equal(act_txt, exp_txt)
  assert torch.equal(act_s, exp_s)


@requires_native_fp8
def test_flux2_fused_mlp_survives_checkpoint_reload(tmp_path) -> None:
  torch.manual_seed(1622)
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="float8_per_row",
    regional_quantize=False,
    fp8_fused_mlp=True,
  )

  def shell():
    from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward

    m = nn.Module()
    m.ff = Flux2FeedForward(dim=128, inner_dim=256, bias=True)
    m.attn = _make_parallel(dim=128, heads=2, dim_head=64)
    return m

  base = shell().cuda().to(torch.bfloat16).eval()
  quantized = shell().cuda().to(torch.bfloat16).eval()
  quantized.load_state_dict(base.state_dict())
  quantize(quantized, config)
  assert quantized._fp8_fused_mlp_targets == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 1,
    "swiglu_parallel": 1
  }

  component_dir = tmp_path / "transformer"
  save_quantized_component(quantized, component_dir, "transformer", config)
  restored = load_quantized_component(shell().cuda().to(torch.bfloat16), component_dir)
  assert restored.training is False
  assert restored._fp8_fused_mlp_targets == quantized._fp8_fused_mlp_targets
  assert hasattr(restored.ff, "_fp8_original_forward")
  assert hasattr(restored.attn, "_fp8_original_forward")

  x_ff = torch.randn(1, 12, 128, dtype=torch.bfloat16, device="cuda")
  x_attn = torch.randn(1, 12, 128, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    assert torch.equal(quantized.ff(x_ff), restored.ff(x_ff))
    assert torch.equal(quantized.attn(x_attn), restored.attn(x_attn))


@requires_native_fp8
def test_flux2_fused_deepcopy_uses_copied_modules() -> None:
  import copy

  from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward

  torch.manual_seed(1623)
  model = nn.Module()
  model.ff = Flux2FeedForward(dim=128, inner_dim=256, bias=True)
  model.attn = _make_parallel(dim=128, heads=2, dim_head=64)
  model = model.cuda().to(torch.bfloat16).eval()
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   regional_quantize=False,
                   fp8_fused_mlp=True),
  )
  assert model._fp8_fused_mlp_targets == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 1,
    "swiglu_parallel": 1
  }

  x_ff = torch.randn(2, 9, 128, dtype=torch.bfloat16, device="cuda")
  x_attn = torch.randn(2, 9, 128, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    before_ff = model.ff(x_ff)
    before_attn = model.attn(x_attn)
    copied = copy.deepcopy(model)
    assert copied.ff.linear_in is not model.ff.linear_in
    assert copied.attn.to_out is not model.attn.to_out
    assert torch.equal(copied.ff(x_ff), before_ff)
    assert torch.equal(copied.attn(x_attn), before_attn)
    assert torch.equal(torch.compile(copied.ff, fullgraph=True)(x_ff), before_ff)
    assert _rel_l2(torch.compile(copied.attn, fullgraph=True)(x_attn), before_attn) < 0.03

    copied.train()
    assert torch.equal(copied.ff(x_ff), before_ff)
    assert torch.equal(copied.attn(x_attn), before_attn)
    copied.eval()

    model.ff.linear_in.qweight.zero_()
    model.attn.to_out.qweight.zero_()
    assert not torch.equal(model.ff(x_ff), before_ff)
    assert not torch.equal(model.attn(x_attn), before_attn)
    assert torch.equal(copied.ff(x_ff), before_ff)
    assert torch.equal(copied.attn(x_attn), before_attn)
