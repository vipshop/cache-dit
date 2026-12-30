"""Tests for cache-dit's native online FP8 backend and backend routing."""

import pytest
import torch
from torch import nn

from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization import load
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization import quantize
from cache_dit.quantization.backend import QuantizeBackend

requires_native_fp8 = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0)
  or not cuda_ext_is_available(),
  reason="cache-dit native FP8 requires sm120 and the compiled extension",
)


class _Block(nn.Module):
  """Tiny repeated block used by the selection tests."""

  def __init__(self, width: int = 128) -> None:
    super().__init__()
    self.proj = nn.Linear(width, width, bias=True)
    self.bad_shape = nn.Linear(48, 24)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Run the block.

    :param x: Input activation.
    :returns: Output activation.
    """

    return self.proj(x)


class _Transformer(nn.Module):
  """Tiny transformer-shaped module with an excluded modulation branch."""

  def __init__(self) -> None:
    super().__init__()
    self._repeated_blocks = ["_Block"]
    self.blocks = nn.ModuleList([_Block(), _Block()])
    self.modulation = nn.Linear(128, 128)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Run every branch.

    :param x: Input activation.
    :returns: Output activation.
    """

    for block in self.blocks:
      x = block(x)
    return self.modulation(x)


class _MLPModel(nn.Module):

  def __init__(self, block: nn.Module) -> None:
    super().__init__()
    self.block = block

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.block(x)


class _SingleGeluBlock(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.proj_mlp = nn.Linear(128, 512)
    self.act_mlp = nn.GELU(approximate="tanh")
    self.proj_out = nn.Linear(640, 128)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    mlp = self.act_mlp(self.proj_mlp(x))
    return self.proj_out(torch.cat((x, mlp), dim=-1))


class _SeparateSwigluBlock(nn.Module):

  def __init__(self, hidden: int = 512) -> None:
    super().__init__()
    self.proj = nn.Linear(128, hidden)
    self.gate_layer = nn.Linear(128, hidden)
    self.out = nn.Linear(hidden, 128)
    self.activation_fn = nn.SiLU()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.out(self.activation_fn(self.gate_layer(x)) * self.proj(x))


class _PlainSiluBlock(nn.Module):
  """Non-gated MLP exposing ``proj``/``out``/``activation_fn=SiLU`` without a gate projection."""

  def __init__(self, hidden: int = 64) -> None:
    super().__init__()
    self.proj = nn.Linear(128, hidden)
    self.out = nn.Linear(hidden, 128)
    self.activation_fn = nn.SiLU()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.out(self.activation_fn(self.proj(x)))


def _fused_mlp_model(kind: str, hidden: int = 512) -> _MLPModel:
  from diffusers.models.attention import FeedForward

  if kind == "gelu_mlp":
    block = FeedForward(dim=128, activation_fn="gelu-approximate")
  elif kind == "gelu_proj":
    block = _SingleGeluBlock()
  elif kind == "swiglu":
    block = _SeparateSwigluBlock(hidden)
  elif kind == "swiglu_half_split":
    block = FeedForward(dim=128, activation_fn="swiglu", inner_dim=hidden)
  else:
    raise ValueError(kind)
  return _MLPModel(block)


def _plain_state(module: nn.Module) -> dict:
  """Clone float weights before quantization.

  :param module: Float module.
  :returns: State dict copy.
  """

  return {key: value.detach().clone() for key, value in module.state_dict().items()}


@requires_native_fp8
@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
def test_native_fp8_quantizes_only_supported_repeated_blocks(mode: str) -> None:
  torch.manual_seed(0)
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  reference = _Transformer().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))

  out = quantize(
    model,
    QuantizeConfig(
      backend=QuantizeBackend.CACHE_DIT,
      quant_type=f"float8_{mode}",
      exclude_layers=["modulation"],
    ),
  )
  assert all(type(block.proj).__name__ == "QW8A8Linear" for block in out.blocks)
  assert isinstance(out.modulation, nn.Linear)
  assert all(type(block.bad_shape).__name__ == "QW8A8Linear" for block in out.blocks)
  assert len(out._fp8_skipped_layers) == 0
  assert out._quantize_type == f"float8_{mode}"
  assert len(out._fp8_quantized_layers) == 4
  assert out._quantize_config.backend == QuantizeBackend.CACHE_DIT


@requires_native_fp8
def test_native_fp8_releases_replaced_linears_during_quantization(
  monkeypatch: pytest.MonkeyPatch, ) -> None:
  import gc
  import weakref

  from cache_dit.quantization.fp8.linear import QW8A8Linear

  torch.manual_seed(4)
  model = nn.Sequential(*[nn.Linear(128, 128, bias=False)
                          for _ in range(4)]).cuda().to(torch.bfloat16)
  refs = [weakref.ref(layer) for layer in model]
  alive_at_call: list[list[bool]] = []
  original = QW8A8Linear.from_linear

  def _wrapped(cls, linear: nn.Linear, mode: str) -> QW8A8Linear:
    gc.collect()
    alive_at_call.append([ref() is not None for ref in refs])
    return original(linear, mode)

  monkeypatch.setattr(QW8A8Linear, "from_linear", classmethod(_wrapped))
  out = quantize(
    model,
    QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False),
  )
  assert len(out) == 4
  assert len(alive_at_call) == 4
  # Old BF16 linears must be released progressively; otherwise every original weight
  # stays alive until the last replacement and doubles peak quantization memory.
  assert alive_at_call[1][0] is False
  assert alive_at_call[2][:2] == [False, False]
  assert alive_at_call[3][:3] == [False, False, False]


@requires_native_fp8
def test_native_fp8_forward_tracks_bf16_reference() -> None:
  torch.manual_seed(1)
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  reference = _Transformer().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  x = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected = reference(x)
    out = quantize(
      model,
      QuantizeConfig(
        backend="cache_dit",
        quant_type="float8_per_row",
        exclude_layers=["modulation"],
      ),
    )(x)
  diff = (out.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 0.08


@requires_native_fp8
def test_fp8_weight_dequantize_matches_quantized_linear() -> None:
  torch.manual_seed(2)
  linear = nn.Linear(128, 128).cuda().to(torch.bfloat16)
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  packed = QW8A8Linear.from_linear(linear, "per_row")
  dense = packed.dequantize_weight()
  assert dense.shape == linear.weight.shape
  assert dense.dtype == torch.bfloat16
  x = torch.randn(3, 128, dtype=torch.bfloat16, device="cuda")
  from cache_dit.kernels import fp8_quantize

  qx, sx = fp8_quantize(x, "per_row")
  expected = torch.nn.functional.linear(qx.float() * sx[:, None], dense.float(),
                                        packed.bias.float())
  diff = (packed(x) - expected).float().norm() / expected.float().norm()
  assert float(diff.detach()) < 3e-3


@requires_native_fp8
def test_backend_routing_and_validation() -> None:
  auto_svdq = QuantizeConfig(quant_type="svdq_int4_r32_dq")
  assert auto_svdq.backend == QuantizeBackend.CACHE_DIT
  auto_fp8 = QuantizeConfig(quant_type="float8_per_row")
  assert auto_fp8.backend == QuantizeBackend.TORCHAO
  assert auto_fp8.strify() == "float8_per_row"
  explicit = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row")
  assert explicit.strify() == "float8_per_row_cache_dit"
  mixed = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "transformer": {
        "quant_type": "float8_per_row",
        "backend": "cache_dit",
      },
      "text_encoder": {
        "quant_type": "float8_per_row",
        "backend": "torchao",
      },
    },
  )
  assert "<transformer:float8_per_row_cache_dit>" in mixed.strify()
  assert "<text_encoder:float8_per_row>" in mixed.strify()
  assert QuantizeConfig(quant_type="float8_per_row",
                        backend=None).backend == QuantizeBackend.TORCHAO

  with pytest.raises(ValueError, match="backend='cache_dit'"):
    QuantizeConfig(backend="torchao", quant_type="svdq_int4_r32_dq")
  with pytest.raises(ValueError, match="three FP8 types"):
    QuantizeConfig(backend="cache_dit", quant_type="int8_per_row")
  with pytest.raises(ValueError, match="online-only"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   calibrate_fn=lambda **_: None,
                   serialize_to=".tmp/fp8_backend/test-checkpoint")
  weight_only = QuantizeConfig(backend="cache_dit", quant_type="float8_weight_only")
  assert weight_only.backend == QuantizeBackend.CACHE_DIT
  assert weight_only.strify() == "float8_weight_only_cache_dit"
  assert QuantizeConfig(quant_type="float8_weight_only").backend == QuantizeBackend.TORCHAO
  with pytest.raises(ValueError, match="fp8_fused_mlp=True requires"):
    QuantizeConfig(backend="cache_dit", quant_type="float8_weight_only", fp8_fused_mlp=True)


@requires_native_fp8
@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
def test_native_fp8_pads_unaligned_linear(mode: str) -> None:
  torch.manual_seed(3)
  model = nn.Linear(48, 24).cuda().to(torch.bfloat16)
  x = torch.randn(3, 48, dtype=torch.bfloat16, device="cuda")
  expected = model(x).float()
  quantized = quantize(
    model,
    QuantizeConfig(backend="cache_dit", quant_type=f"float8_{mode}", regional_quantize=False),
  )
  actual = quantized(x).float()
  assert actual.shape == expected.shape
  assert (actual - expected).norm() / expected.norm() < 0.08
  assert next(quantized.children()).dequantize_weight().shape == (24, 48)


@requires_native_fp8
def test_native_fp8_rejects_a_selection_with_no_supported_linears() -> None:
  model = nn.Linear(48, 24).cuda()  # FP32 weights are unsupported; unaligned BF16 is padded.
  with pytest.raises(ValueError, match="did not quantize any linear"):
    quantize(
      model,
      QuantizeConfig(
        backend="cache_dit",
        quant_type="float8_per_block",
        regional_quantize=False,
      ),
    )


@requires_native_fp8
def test_native_fp8_config_only_load_is_rejected() -> None:
  module = nn.Linear(128, 128).cuda().to(torch.bfloat16)
  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row")
  with pytest.raises(ValueError, match="QuantizeConfig loading only supports SVDQuant"):
    load(module, config)


@requires_native_fp8
def test_native_fp8_weight_only_quantizes_forward_compiles_and_roundtrips(tmp_path,
                                                                          monkeypatch) -> None:
  from cache_dit.quantization.fp8.linear import QW8A16Linear
  from cache_dit.quantization.serialization import load_quantized_component, save_quantized_component

  torch.manual_seed(31)
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  reference = _Transformer().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  out = quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_weight_only",
                   exclude_layers=["modulation"]),
  )
  assert all(type(block.proj) is QW8A16Linear for block in out.blocks)
  assert isinstance(out.modulation, nn.Linear)
  assert out._quantize_type == "float8_weight_only"
  assert len(out._fp8_quantized_layers) == 4
  x = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    actual = out(x)
    expected = reference(x)
  diff = (actual.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 0.08

  layer = out.blocks[0].proj
  dense = layer.dequantize_weight()
  bias = None if layer.bias is None else layer.bias[:layer.out_features]
  expected_layer = torch.nn.functional.linear(x, dense, bias)
  rel = (layer(x).float() - expected_layer.float()).norm() / expected_layer.float().norm()
  assert float(rel.detach()) < 5e-3

  linear = torch.nn.functional.linear

  def _forbid_dense_linear(*args, **kwargs):
    raise AssertionError("weight-only forward must not call F.linear with a dense weight")

  monkeypatch.setattr(torch.nn.functional, "linear", _forbid_dense_linear)
  try:
    eager = layer(x)
  finally:
    monkeypatch.setattr(torch.nn.functional, "linear", linear)
  compiled = torch.compile(layer, fullgraph=True)
  torch.testing.assert_close(compiled(x), eager, rtol=0, atol=0)

  component = tmp_path / "fp8_wo"
  save_quantized_component(out, component, "transformer", out._quantize_config)
  shell = _Transformer().cuda().to(torch.bfloat16).eval()
  restored = load_quantized_component(shell, component)
  assert isinstance(restored.blocks[0].proj, QW8A16Linear)
  assert restored._quantize_config.quant_type == "float8_weight_only"
  torch.testing.assert_close(restored.blocks[0].proj(x), layer(x), rtol=0, atol=0)


@requires_native_fp8
def test_native_fp8_weight_only_pads_nonaligned_and_rejects_no_linears() -> None:
  torch.manual_seed(32)
  holder = nn.Module()
  holder.proj = nn.Linear(48, 24).cuda().to(torch.bfloat16)
  x = torch.randn(3, 48, dtype=torch.bfloat16, device="cuda")
  quantize(
    holder,
    QuantizeConfig(backend="cache_dit", quant_type="float8_weight_only", regional_quantize=False))
  layer = holder.proj
  assert layer.dequantize_weight().shape == (24, 48)
  assert layer(x).shape == (3, 24)
  bad = nn.Module()
  bad.bad = nn.Linear(48, 24).cuda().float()
  with pytest.raises(ValueError, match="did not quantize any linear"):
    quantize(
      bad,
      QuantizeConfig(backend="cache_dit", quant_type="float8_weight_only", regional_quantize=False))


@requires_native_fp8
@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
@pytest.mark.parametrize("kind", ["gelu_mlp", "gelu_proj", "swiglu", "swiglu_half_split"])
def test_native_fp8_fused_mlp_matches_unfused_and_compiles(kind: str, mode: str, request) -> None:
  config_patch = torch._dynamo.config.patch(recompile_limit=64)
  config_patch.__enter__()
  request.addfinalizer(lambda: config_patch.__exit__(None, None, None))
  torch.manual_seed(51)
  model = _fused_mlp_model(kind).cuda().to(torch.bfloat16).eval()
  reference = _fused_mlp_model(kind).cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type=f"float8_{mode}",
    regional_quantize=False,
  )
  quantize(reference, config)
  quantize(
    model,
    QuantizeConfig(
      backend="cache_dit",
      quant_type=f"float8_{mode}",
      regional_quantize=False,
      fp8_fused_mlp=True,
    ))
  expected_pass = "swiglu" if kind.startswith("swiglu") else kind
  assert model._fp8_fused_mlp_targets[expected_pass] == 1
  assert sum(model._fp8_fused_mlp_targets.values()) == 1

  x = torch.randn(2, 3, 128, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected = reference(x)
    actual = model(x)
  rel_l2 = ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))
  assert float(rel_l2) < 2e-3

  compiled = torch.compile(lambda value: model(value), fullgraph=True)
  with torch.no_grad():
    compiled_actual = compiled(x)
  compiled_rel_l2 = ((compiled_actual.float() - expected.float()).norm() /
                     expected.float().norm().clamp_min(1e-12))
  assert float(compiled_rel_l2) < 2e-3


@requires_native_fp8
@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
@pytest.mark.parametrize("kind", ["swiglu", "swiglu_half_split"])
def test_native_fp8_fused_swiglu_pads_unaligned_hidden(kind: str, mode: str, request) -> None:
  config_patch = torch._dynamo.config.patch(recompile_limit=64)
  config_patch.__enter__()
  request.addfinalizer(lambda: config_patch.__exit__(None, None, None))
  torch.manual_seed(52)
  model = _fused_mlp_model(kind, hidden=500).cuda().to(torch.bfloat16).eval()
  reference = _fused_mlp_model(kind, hidden=500).cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  quantize(
    reference,
    QuantizeConfig(backend="cache_dit", quant_type=f"float8_{mode}", regional_quantize=False))
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type=f"float8_{mode}",
                   regional_quantize=False,
                   fp8_fused_mlp=True))
  x = torch.randn(2, 3, 128, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected = reference(x)
    actual = model(x)
    compiled = torch.compile(lambda value: model(value), fullgraph=True)
    compiled_actual = compiled(x)
  assert torch.equal(actual, expected)
  assert torch.equal(compiled_actual, expected)


@requires_native_fp8
def test_native_fp8_fused_mlp_rejects_zero_targets() -> None:
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  with pytest.raises(ValueError, match="found no supported"):
    quantize(model,
             QuantizeConfig(
               backend="cache_dit",
               quant_type="float8_per_row",
               fp8_fused_mlp=True,
             ))


@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
@pytest.mark.parametrize("bias", [False, True])
def test_native_fp8_dequantize_restore_and_fused_pass_tp(tmp_path, monkeypatch, mode: str,
                                                         bias: bool) -> None:
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    RowParallelLinear,
    TPGroupRuntime,
  )
  from cache_dit.kernels.fp8 import fp8_quantize_torch
  from cache_dit.quantization.fp8.linear import QW8A8Linear
  from cache_dit.quantization.fp8.passes import apply_fused_mlp_passes
  from cache_dit.quantization.serialization import save_quantized_component
  from cache_dit.quantization.shard import dequantize_native_weights

  layer = QW8A8Linear(256, 17, mode, bias)
  weight = torch.zeros(layer.qweight.shape, dtype=torch.bfloat16)
  weight[:17, :256] = 1.0
  layer.qweight, layer.wscales = fp8_quantize_torch(weight, mode=mode, is_weight=True)
  if bias:
    layer.bias.zero_()
    layer.bias[:17] = torch.arange(17, dtype=torch.bfloat16) + 8
  cfg = QuantizeConfig(backend="CACHE_DIT", quant_type=f"float8_{mode}", regional_quantize=False)
  save_quantized_component(nn.Sequential(layer), tmp_path, "transformer", cfg)

  restored = load(nn.Sequential(nn.Linear(256, 17, bias=bias, dtype=torch.bfloat16)), str(tmp_path))
  dequantize_native_weights(restored)
  torch.testing.assert_close(restored[0].weight,
                             torch.ones(17, 256, dtype=torch.bfloat16),
                             rtol=0,
                             atol=0)
  if bias:
    torch.testing.assert_close(restored[0].bias,
                               torch.arange(17, dtype=torch.bfloat16) + 8,
                               rtol=0,
                               atol=0)
  else:
    assert restored[0].bias is None

  from types import SimpleNamespace

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  rt = TPGroupRuntime(SimpleNamespace(group_name="tp"))

  for col_out, expected in (("shard_last", 1), ("replicate", 0)):
    ff = _fused_mlp_model("gelu_mlp").block
    ff.net[0].proj = ColumnParallelLinear(QW8A8Linear(16, 32, mode=mode, bias=bias), rt,
                                          LinearShardSpec(mode="colwise"),
                                          ActivationLayout("replicate", col_out))
    ff.net[2] = RowParallelLinear(QW8A8Linear(32, 16, mode=mode, bias=bias), rt,
                                  LinearShardSpec(mode="rowwise"),
                                  ActivationLayout("shard_last", "replicate"))
    assert apply_fused_mlp_passes(ff) == {
      "gelu_mlp": expected,
      "gelu_proj": 0,
      "swiglu": 0,
      "swiglu_parallel": 0
    }


@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
def test_native_fp8_fused_passes_skip_non_gated_silu_mlp(mode: str) -> None:
  """A plain SiLU MLP without a gate projection must not be patched as a half-split SwiGLU."""

  from cache_dit.quantization.fp8.linear import QW8A8Linear
  from cache_dit.quantization.fp8.passes import apply_fused_mlp_passes

  block = _PlainSiluBlock()
  block.proj = QW8A8Linear(128, 64, mode, False)
  block.out = QW8A8Linear(64, 128, mode, False)
  assert apply_fused_mlp_passes(block) == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 0,
    "swiglu_parallel": 0
  }
  assert not hasattr(block, "_fp8_original_forward")


@pytest.mark.parametrize("capability", [(8, 9), (10, 0), (12, 1)])
def test_native_fp8_rejects_non_sm120_architectures(
  monkeypatch: pytest.MonkeyPatch,
  capability: tuple[int, int],
) -> None:
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kw: capability)
  model = nn.Linear(128, 128, dtype=torch.bfloat16)
  with pytest.raises(RuntimeError, match="require sm120.*backend=torchao"):
    quantize(
      model,
      QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False),
    )


class _SwiGluToy(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.proj = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    self.gate_layer = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    self.out = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
    self.activation_fn = nn.SiLU()

  def forward(self, x):
    return self.out(self.activation_fn(self.gate_layer(x)) * self.proj(x))


class _TwoMlpToy(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.mlp_a = _SwiGluToy()
    self.mlp_b = _SwiGluToy()

  def forward(self, x):
    return self.mlp_b(x + self.mlp_a(x))


@requires_native_fp8
def test_native_fp8_fused_mlp_reports_mixed_quant_format_from_plan(caplog) -> None:
  torch.manual_seed(0)
  model = _TwoMlpToy().eval()
  cfg = QuantizeConfig(backend="cache_dit",
                       quant_type="float8_per_row",
                       regional_quantize=False,
                       fp8_fused_mlp=True,
                       precision_plan={"mlp_b.gate_layer": "float8_weight_only"})
  with caplog.at_level("WARNING"):
    quantize(model, cfg)
  assert model._fp8_fused_mlp_targets["swiglu"] == 1
  assert model._fp8_fused_mlp_skipped.get("mixed_quant_format") == 1
  assert any("mixed_quant_format" in rec.message for rec in caplog.records)

  torch.manual_seed(0)
  all_mixed = _TwoMlpToy().eval()
  bad_cfg = QuantizeConfig(backend="cache_dit",
                           quant_type="float8_per_row",
                           regional_quantize=False,
                           fp8_fused_mlp=True,
                           precision_plan={"gate_layer": "float8_weight_only"})
  with pytest.raises(ValueError, match="found no supported.*mixed_quant_format"):
    quantize(all_mixed, bad_cfg)
  assert all_mixed._fp8_fused_mlp_skipped.get("mixed_quant_format") == 2


@requires_native_fp8
def test_native_fp8_mixed_per_row_per_block_plan_still_fuses() -> None:
  from cache_dit.quantization.dispatch import remove_quantization_stats

  torch.manual_seed(0)
  model = _TwoMlpToy().eval()
  cfg = QuantizeConfig(backend="cache_dit",
                       quant_type="float8_per_row",
                       regional_quantize=False,
                       fp8_fused_mlp=True,
                       precision_plan={"mlp_a": "float8_per_block"})
  quantize(model, cfg)
  assert model._fp8_fused_mlp_targets["swiglu"] == 2
  assert not model._fp8_fused_mlp_skipped.get("mixed_quant_format", 0)
  remove_quantization_stats(model)
  assert not hasattr(model, "_fp8_fused_mlp_skipped")
