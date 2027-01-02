"""Tests for cache-dit's native online NVFP4 backend and routing."""

import contextlib
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cache_dit.kernels import cuda_ext_is_available
from cache_dit.kernels import fp4_quantize
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization import load
from cache_dit.quantization import quantize
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.fp4.linear import NVFP4Linear
from cache_dit.quantization.fp4.linear import _FP4_VALUES
from cache_dit.quantization.fp4.linear import _dequantize_fp4
from cache_dit.quantization.fp4.packing import pack_nvfp4_weight

# Captured before any test monkeypatches `torch.cuda.is_available` (the CPU-native fakes patch it).
_REAL_CUDA_IS_AVAILABLE = torch.cuda.is_available
_CUDA_AVAILABLE = _REAL_CUDA_IS_AVAILABLE()

requires_native_fp4 = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12
  or not cuda_ext_is_available(),
  reason="cache-dit native FP4 requires sm120 and the compiled extension",
)


class _Block(nn.Module):
  """Tiny repeated block used by selection tests."""

  def __init__(self) -> None:
    super().__init__()
    self.proj = nn.Linear(256, 256, bias=True)
    self.bad_shape = nn.Linear(48, 24)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Run the supported projection.

    :param x: Input activation.
    :returns: Projected activation.
    """

    return self.proj(x)


class _Transformer(nn.Module):
  """Tiny transformer-shaped module with an excluded modulation branch."""

  def __init__(self) -> None:
    super().__init__()
    self._repeated_blocks = ["_Block"]
    self.blocks = nn.ModuleList([_Block(), _Block()])
    self.modulation = nn.Linear(256, 128)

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
    self.proj_mlp = nn.Linear(256, 1024)
    self.act_mlp = nn.GELU(approximate="tanh")
    self.proj_out = nn.Linear(1280, 256)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    mlp = self.act_mlp(self.proj_mlp(x))
    return self.proj_out(torch.cat((x, mlp), dim=-1))


class _DoubleGeluBlock(_SingleGeluBlock):

  def __init__(self) -> None:
    super().__init__()
    self.act_extra = nn.GELU(approximate="tanh")

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    mlp = self.act_extra(self.act_mlp(self.proj_mlp(x)))
    return self.proj_out(torch.cat((x, mlp), dim=-1))


class _SeparateSwigluBlock(nn.Module):

  def __init__(self, hidden: int = 1024) -> None:
    super().__init__()
    self.proj = nn.Linear(256, hidden)
    self.gate_layer = nn.Linear(256, hidden)
    self.out = nn.Linear(hidden, 256)
    self.activation_fn = nn.SiLU()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.out(self.activation_fn(self.gate_layer(x)) * self.proj(x))


def _fused_mlp_model(kind: str, hidden: int = 1024) -> _MLPModel:
  from diffusers.models.attention import FeedForward

  if kind == "gelu_mlp":
    block = FeedForward(dim=256, activation_fn="gelu-approximate")
  elif kind == "gelu_proj":
    block = _SingleGeluBlock()
  elif kind == "swiglu":
    block = _SeparateSwigluBlock(hidden)
  elif kind == "swiglu_half_split":
    block = FeedForward(dim=256, activation_fn="swiglu", inner_dim=hidden)
  else:
    raise ValueError(kind)
  return _MLPModel(block)


def _plain_state(module: nn.Module) -> dict:
  """Clone float weights before quantization.

  :param module: Float module.
  :returns: State dict copy.
  """

  return {key: value.detach().clone() for key, value in module.state_dict().items()}


@requires_native_fp4
def test_native_fp4_quantizes_only_supported_repeated_blocks() -> None:
  torch.manual_seed(0)
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  out = quantize(
    model,
    QuantizeConfig(
      backend=QuantizeBackend.CACHE_DIT,
      quant_type="nvfp4",
      exclude_layers=["modulation"],
    ),
  )
  assert all(type(block.proj) is NVFP4Linear for block in out.blocks)
  assert all(type(block.bad_shape) is NVFP4Linear for block in out.blocks)
  assert isinstance(out.modulation, nn.Linear)
  assert out._quantize_type == "nvfp4"
  assert len(out._fp4_quantized_layers) == 4
  assert len(out._fp4_skipped_layers) == 0
  assert out._quantize_config.backend == QuantizeBackend.CACHE_DIT


@requires_native_fp4
def test_native_fp4_forward_tracks_bf16_reference() -> None:
  torch.manual_seed(1)
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  reference = _Transformer().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  x = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected = reference(x)
    out = quantize(
      model,
      QuantizeConfig(
        backend="cache_dit",
        quant_type="nvfp4",
        exclude_layers=["modulation"],
      ),
    )(x)
  diff = (out.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 0.35


@requires_native_fp4
def test_native_fp4_pads_and_depads_nonaligned_linear() -> None:
  torch.manual_seed(7)
  holder = nn.Module()
  holder.proj = nn.Linear(48, 24).cuda().to(torch.bfloat16)
  x = torch.randn(3, 48, dtype=torch.bfloat16, device="cuda")
  expected = holder.proj(x)
  quantize(holder, QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False))
  packed = holder.proj
  assert packed.qweight.shape == (128, 128)
  assert packed.dequantize_weight().shape == (24, 48)
  actual = packed(x)
  assert actual.shape == (3, 24)
  diff = (actual.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 0.35


@requires_native_fp4
def test_fp4_weight_dequantize_matches_quantized_linear() -> None:
  torch.manual_seed(2)
  holder = nn.Module()
  holder.proj = nn.Linear(256, 128).cuda().to(torch.bfloat16)
  quantize(holder, QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False))
  packed = holder.proj
  dense = packed.dequantize_weight()
  assert dense.shape == (128, 256)
  assert dense.dtype == torch.bfloat16
  x = torch.randn(3, 256, dtype=torch.bfloat16, device="cuda")
  qx, sx, gx = fp4_quantize(x)
  from cache_dit.quantization.fp4.linear import _dequantize_fp4

  activation = _dequantize_fp4(qx, sx, gx)
  expected = torch.nn.functional.linear(activation, dense.float(), packed.bias.float())
  diff = (packed(x) - expected).float().norm() / expected.float().norm()
  assert float(diff.detach()) < 5e-3


@requires_native_fp4
def test_native_fp4_weight_only_quantizes_forward_compiles_and_roundtrips(tmp_path,
                                                                          monkeypatch) -> None:
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear
  from cache_dit.quantization.serialization import load_quantized_component, save_quantized_component

  torch.manual_seed(21)
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  reference = _Transformer().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  out = quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4_weight_only",
                   exclude_layers=["modulation"]),
  )
  assert all(type(block.proj) is NVFP4WeightOnlyLinear for block in out.blocks)
  assert isinstance(out.modulation, nn.Linear)
  assert out._quantize_type == "nvfp4_weight_only"
  assert len(out._fp4_quantized_layers) == 4
  x = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    actual = out(x)
    expected = reference(x)
  diff = (actual.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 0.35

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

  component = tmp_path / "nvfp4_wo"
  save_quantized_component(out, component, "transformer", out._quantize_config)
  shell = _Transformer().cuda().to(torch.bfloat16).eval()
  restored = load_quantized_component(shell, component)
  assert isinstance(restored.blocks[0].proj, NVFP4WeightOnlyLinear)
  assert restored._quantize_config.quant_type == "nvfp4_weight_only"
  torch.testing.assert_close(restored.blocks[0].proj(x), layer(x), rtol=0, atol=0)


@requires_native_fp4
def test_native_fp4_weight_only_pads_nonaligned_and_rejects_no_linears() -> None:
  torch.manual_seed(22)
  holder = nn.Module()
  holder.proj = nn.Linear(48, 24).cuda().to(torch.bfloat16)
  x = torch.randn(3, 48, dtype=torch.bfloat16, device="cuda")
  quantize(
    holder,
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4_weight_only", regional_quantize=False))
  layer = holder.proj
  assert layer.dequantize_weight().shape == (24, 48)
  assert layer(x).shape == (3, 24)
  bad = nn.Module()
  bad.bad = nn.Linear(48, 24).cuda().float()
  with pytest.raises(ValueError, match="did not quantize any linear"):
    quantize(
      bad,
      QuantizeConfig(backend="cache_dit", quant_type="nvfp4_weight_only", regional_quantize=False))


@requires_native_fp4
def test_native_fp4_compile_matches_eager() -> None:
  torch.manual_seed(3)
  holder = nn.Module()
  holder.proj = nn.Linear(256, 128).cuda().to(torch.bfloat16)
  quantize(holder, QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False))
  x = torch.randn(2, 4, 256, dtype=torch.bfloat16, device="cuda")
  expected = holder.proj(x)
  actual = torch.compile(holder.proj, fullgraph=True)(x)
  diff = (actual.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 5e-3


def test_backend_routing_and_validation() -> None:
  auto = QuantizeConfig(quant_type="nvfp4")
  assert auto.backend == QuantizeBackend.TORCHAO
  assert auto.strify() == "nvfp4"
  explicit = QuantizeConfig(backend="cache_dit", quant_type="nvfp4")
  assert explicit.strify() == "nvfp4_cache_dit"
  assert explicit.get_fp4_kwargs() == {"weight_scale_search": "rtn"}
  mixed = QuantizeConfig(
    quant_type="nvfp4",
    components_to_quantize={
      "transformer": {
        "quant_type": "nvfp4",
        "backend": "cache_dit",
      },
      "text_encoder": {
        "quant_type": "nvfp4",
        "backend": "torchao",
      },
    },
  )
  assert "<transformer:nvfp4_cache_dit>" in mixed.strify()
  assert "<text_encoder:nvfp4>" in mixed.strify()

  with pytest.raises(ValueError, match="three FP8 types and NVFP4"):
    QuantizeConfig(backend="cache_dit", quant_type="int8_per_row")
  with pytest.raises(ValueError, match="online-only"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   calibrate_fn=lambda **_: None,
                   serialize_to=".tmp/native_nvfp4/test-checkpoint")
  weight_only = QuantizeConfig(backend="cache_dit", quant_type="nvfp4_weight_only")
  assert weight_only.backend == QuantizeBackend.CACHE_DIT
  assert weight_only.strify() == "nvfp4_weight_only_cache_dit"
  assert QuantizeConfig(quant_type="nvfp4_weight_only").backend == QuantizeBackend.TORCHAO
  with pytest.raises(ValueError, match="fp4_fused_mlp=True requires"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4_weight_only", fp4_fused_mlp=True)


@requires_native_fp4
def test_native_fp4_rejects_a_selection_with_no_supported_linears() -> None:
  holder = nn.Module()
  holder.bad = nn.Linear(48, 24).cuda().float()
  with pytest.raises(ValueError, match="did not quantize any linear"):
    quantize(
      holder,
      QuantizeConfig(
        backend="cache_dit",
        quant_type="nvfp4",
        regional_quantize=False,
      ),
    )


@requires_native_fp4
def test_native_fp4_config_only_load_is_rejected() -> None:
  module = nn.Linear(256, 128).cuda().to(torch.bfloat16)
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4")
  with pytest.raises(ValueError, match="QuantizeConfig loading only supports SVDQuant"):
    load(module, config)


@requires_native_fp4
@pytest.mark.parametrize("kind", ["gelu_mlp", "gelu_proj", "swiglu", "swiglu_half_split"])
def test_native_fp4_fused_mlp_matches_unfused_and_compiles(kind: str, request) -> None:
  config_patch = torch._dynamo.config.patch(recompile_limit=64)
  config_patch.__enter__()
  request.addfinalizer(lambda: config_patch.__exit__(None, None, None))
  torch.manual_seed(51)
  model = _fused_mlp_model(kind).cuda().to(torch.bfloat16).eval()
  reference = _fused_mlp_model(kind).cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  quantize(reference,
           QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False))
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=False,
                   fp4_fused_mlp=True))
  expected_pass = "swiglu" if kind.startswith("swiglu") else kind
  assert model._fp4_fused_mlp_targets[expected_pass] == 1
  assert sum(model._fp4_fused_mlp_targets.values()) == 1

  x = torch.randn(2, 3, 256, dtype=torch.bfloat16, device="cuda")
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


@requires_native_fp4
@pytest.mark.parametrize("kind", ["swiglu", "swiglu_half_split"])
def test_native_fp4_fused_swiglu_pads_unaligned_hidden(kind: str, request) -> None:
  config_patch = torch._dynamo.config.patch(recompile_limit=64)
  config_patch.__enter__()
  request.addfinalizer(lambda: config_patch.__exit__(None, None, None))
  torch.manual_seed(52)
  model = _fused_mlp_model(kind, hidden=960).cuda().to(torch.bfloat16).eval()
  reference = _fused_mlp_model(kind, hidden=960).cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  quantize(reference,
           QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False))
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=False,
                   fp4_fused_mlp=True))
  x = torch.randn(2, 3, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected = reference(x)
    actual = model(x)
    compiled = torch.compile(lambda value: model(value), fullgraph=True)
    compiled_actual = compiled(x)
  assert torch.equal(actual, expected)
  assert torch.equal(compiled_actual, expected)


@requires_native_fp4
def test_native_fp4_fused_mlp_regional_and_idempotent() -> None:
  from cache_dit.quantization.fp4.passes import apply_fused_mlp_passes

  model = _fused_mlp_model("gelu_mlp").cuda().to(torch.bfloat16).eval()
  model._repeated_blocks = ["FeedForward"]
  quantize(model, QuantizeConfig(backend="cache_dit", quant_type="nvfp4", fp4_fused_mlp=True))
  assert model._fp4_fused_mlp_targets["gelu_mlp"] == 1
  original_forward = model.block.forward
  assert sum(apply_fused_mlp_passes(model).values()) == 0
  assert model.block.forward is original_forward
  x = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")
  assert model(x).shape == (2, 256)


@requires_native_fp4
def test_native_fp4_fused_mlp_structure_guards() -> None:
  from cache_dit.quantization.fp4.passes import apply_fused_mlp_passes

  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  double_gelu = _MLPModel(_DoubleGeluBlock()).cuda().to(torch.bfloat16).eval()
  quantize(double_gelu, config)
  assert sum(apply_fused_mlp_passes(double_gelu).values()) == 0

  dropout = _fused_mlp_model("gelu_mlp").cuda().to(torch.bfloat16).eval()
  dropout.block.net[1].p = 0.1
  quantize(dropout, config)
  assert sum(apply_fused_mlp_passes(dropout).values()) == 0

  training = _fused_mlp_model("gelu_mlp").cuda().to(torch.bfloat16).train()
  quantize(training, config)
  assert sum(apply_fused_mlp_passes(training).values()) == 0


@requires_native_fp4
def test_native_fp4_fused_mlp_rejects_zero_targets() -> None:
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  with pytest.raises(ValueError, match="found no supported"):
    quantize(model, QuantizeConfig(backend="cache_dit", quant_type="nvfp4", fp4_fused_mlp=True))


def test_fp4_fused_mlp_config_strify_and_validation() -> None:
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    fp4_fused_mlp=True,
    components_to_quantize={"transformer": {
      "fp4_fused_mlp": True
    }},
  )
  assert config.strify() == "<transformer:nvfp4_cache_dit_fused_mlp>"
  expanded = QuantizeConfig.expand_configs(config)
  assert len(expanded) == 1 and expanded[0].fp4_fused_mlp is True
  with pytest.raises(ValueError, match="fp4_fused_mlp=True requires"):
    QuantizeConfig(backend="torchao", quant_type="nvfp4", fp4_fused_mlp=True)
  with pytest.raises(ValueError, match="fp4_fused_mlp=True requires"):
    QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", fp4_fused_mlp=True)


def test_nvfp4_tp_shard_requantize_and_fused_pass_skip(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    RowParallelLinear,
    TPGroupRuntime,
  )
  from cache_dit.quantization.fp4 import linear as fp4_linear_mod
  from cache_dit.quantization.fp4.passes import apply_fused_mlp_passes
  from cache_dit.quantization.shard import requantize_native_shards

  def _fake_from_linear(cls: type[NVFP4Linear],
                        linear: nn.Linear,
                        *,
                        weight_scale_search: str = "rtn") -> NVFP4Linear:
    mod = cls(linear.in_features, linear.out_features, bias=linear.bias is not None)
    if linear.bias is not None:
      mod.bias.data.fill_(-999)
      mod.bias.data[:linear.out_features].copy_(linear.bias.detach())
    return mod

  from types import SimpleNamespace

  group = SimpleNamespace(group_name="tp")
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)
  rt = TPGroupRuntime(group)

  row_bias = torch.arange(5, dtype=torch.bfloat16) + 1
  row_inner = nn.Linear(6, 5, bias=False, dtype=torch.bfloat16)
  row_tp = RowParallelLinear(
    row_inner,
    rt,
    LinearShardSpec(mode="rowwise", full_in_features=12, full_out_features=5),
    ActivationLayout("replicate", "replicate"),
    bias=nn.Parameter(row_bias.clone(), requires_grad=False),
  )
  col_tp = ColumnParallelLinear(
    nn.Linear(8, 5, bias=False, dtype=torch.bfloat16),
    rt,
    LinearShardSpec(mode="colwise"),
    ActivationLayout("replicate", "replicate"),
  )
  plain = nn.Linear(8, 5, bias=False, dtype=torch.bfloat16)
  for mod in (row_tp, col_tp, plain):
    mod._cache_dit_native_kind = "fp4"
    mod._cache_dit_native_mode = None

  model = nn.Module()
  model.add_module("row", row_tp)
  model.add_module("col", col_tp)
  model.add_module("plain", plain)

  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fake_from_linear))
  assert requantize_native_shards(model) == 3
  assert isinstance(model.row, RowParallelLinear) and isinstance(model.row.linear, NVFP4Linear)
  assert isinstance(model.col, ColumnParallelLinear) and isinstance(model.col.linear, NVFP4Linear)
  assert isinstance(model.plain, NVFP4Linear)

  seen_biases: list[object] = []
  reduce_calls: list[object] = []
  monkeypatch.setattr(fp4_linear_mod, "fp4_quantize", lambda flat:
                      (flat, torch.ones(1), torch.ones(flat.shape[0])))
  monkeypatch.setattr(fp4_linear_mod,
                      "fp4_gemm",
                      lambda qx, qw, *_a, bias=None, **_kw:
                      (seen_biases.append(bias),
                       torch.cat([
                         qx[:, :6].sum(dim=-1, keepdim=True).expand(qx.shape[0], 5),
                         torch.zeros(qx.shape[0], qw.shape[0] - 5, dtype=torch.bfloat16),
                       ],
                                 dim=-1))[1])
  from cache_dit.distributed.tensor_parallel import collectives as tp_collectives

  monkeypatch.setattr(tp_collectives, "all_reduce_sum", lambda t, group_name:
                      (reduce_calls.append(group_name), t * 2)[1])
  x_full = torch.cat(
    [torch.ones(2, 3, 6, dtype=torch.bfloat16),
     torch.full((2, 3, 6), 2.0, dtype=torch.bfloat16)],
    dim=-1)
  out = model.row(x_full)
  assert seen_biases == [None] and reduce_calls == ["tp"]
  torch.testing.assert_close(out,
                             torch.full((2, 3, 5), 24.0, dtype=torch.bfloat16) + row_bias,
                             rtol=0,
                             atol=0)

  monkeypatch.setattr(
    fp4_linear_mod, "fp4_gemm", lambda qx, qw, *_a, **_kw: torch.cat([
      torch.full((qx.shape[0], 5), 3.0, dtype=torch.bfloat16),
      torch.zeros(qx.shape[0], qw.shape[0] - 5, dtype=torch.bfloat16)
    ],
                                                                     dim=-1))
  monkeypatch.setattr(
    tp_collectives,
    "all_gather_features",
    lambda t, group_name: torch.cat([t, t + 1], dim=-1),
  )
  col_out = model.col(torch.ones(2, 8, dtype=torch.bfloat16))
  assert col_out.shape == (2, 10)
  torch.testing.assert_close(col_out[:, :5], torch.full((2, 5), 3.0, dtype=torch.bfloat16))
  torch.testing.assert_close(col_out[:, 5:], torch.full((2, 5), 4.0, dtype=torch.bfloat16))

  ff = _fused_mlp_model("gelu_mlp").block.eval()
  ff.net[0].proj = ColumnParallelLinear(NVFP4Linear(16, 32, bias=False), rt,
                                        LinearShardSpec(mode="colwise"),
                                        ActivationLayout("replicate", "shard_last"))
  ff.net[2] = RowParallelLinear(NVFP4Linear(32, 16, bias=False), rt,
                                LinearShardSpec(mode="rowwise"),
                                ActivationLayout("shard_last", "replicate"))
  assert apply_fused_mlp_passes(ff) == {"gelu_mlp": 1, "gelu_proj": 0, "swiglu": 0}

  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp4.quantize import quantize_fp4

  fresh = _fused_mlp_model("gelu_mlp").block.eval()
  fresh.net[0].proj = ColumnParallelLinear(nn.Linear(16, 32, bias=False, dtype=torch.bfloat16), rt,
                                           LinearShardSpec(mode="colwise"),
                                           ActivationLayout("replicate", "shard_last"))
  fresh.net[2] = RowParallelLinear(nn.Linear(32, 16, bias=False, dtype=torch.bfloat16), rt,
                                   LinearShardSpec(mode="rowwise"),
                                   ActivationLayout("shard_last", "replicate"))
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fake_from_linear))
  quantize_fp4(
    fresh,
    QuantizeConfig(quant_type="nvfp4",
                   backend="cache_dit",
                   regional_quantize=False,
                   fp4_fused_mlp=True),
  )
  assert fresh._fp4_fused_mlp_targets == {"gelu_mlp": 1, "gelu_proj": 0, "swiglu": 0}
  assert isinstance(fresh.net[0].proj, ColumnParallelLinear)
  assert isinstance(fresh.net[0].proj.linear, NVFP4Linear)
  assert isinstance(fresh.net[2], RowParallelLinear)
  assert isinstance(fresh.net[2].linear, NVFP4Linear)


class _FakeTpMesh:
  """Minimal 1-D mesh stand-in for CPU DTensor unit tests."""

  def __init__(self, world_size: int = 2, rank: int = 0) -> None:
    self._world_size = world_size
    self._rank = rank

  def size(self) -> int:
    return self._world_size

  def get_local_rank(self) -> int:
    return self._rank

  def get_group(self) -> object:
    return self


class _FakeDTensorWeight:
  """Minimal DTensor stand-in carrying local tensor, dtype, mesh, and placements."""

  def __init__(self, tensor: torch.Tensor, mesh: _FakeTpMesh, placements: tuple) -> None:
    self._t = tensor
    self.device_mesh = mesh
    self.placements = tuple(placements)
    self.dtype = tensor.dtype

  def dim(self) -> int:
    return self._t.dim()

  def to_local(self) -> torch.Tensor:
    return self._t


# Keep type(weight).__name__ == "DTensor" matching this fake so anti-regression runs on the old
# rejection branch fail for the right reason. Set once at import (not via monkeypatch, whose
# teardown runs delattr for dunder names); nothing outside this test module uses the class.
_FakeDTensorWeight.__name__ = "DTensor"


def _fake_dtensor_linear(
  in_features: int,
  out_features: int,
  local_weight: torch.Tensor,
  placements: tuple,
  mesh: _FakeTpMesh,
  local_bias: torch.Tensor | None = None,
) -> nn.Linear:
  from torch.distributed.tensor import Replicate, Shard

  linear = nn.Linear(in_features, out_features, bias=local_bias is not None, dtype=torch.bfloat16)
  linear._parameters["weight"] = _FakeDTensorWeight(local_weight, mesh, placements)
  if local_bias is not None:
    # Colwise bias is Shard(0); rowwise and Replicate weights keep replicated bias.
    is_col = len(placements) == 1 and placements[0].is_shard(0)
    bias_pl = (Shard(0), ) if is_col else (Replicate(), )
    linear._parameters["bias"] = _FakeDTensorWeight(local_bias, mesh, bias_pl)
  return linear


def _fake_nvfp4_from_linear(
  cls: type[NVFP4Linear],
  linear: nn.Linear,
  *,
  quantize_device: torch.device | str | None = None,
  weight_scale_search: str = "rtn",
) -> NVFP4Linear:
  mod = cls(linear.in_features, linear.out_features, bias=linear.bias is not None)
  if linear.bias is not None:
    local_b = linear.bias.to_local() if hasattr(linear.bias, "to_local") else linear.bias
    mod.bias.data.fill_(-999)
    mod.bias.data[:local_b.shape[0]].copy_(local_b.detach())
  return mod


def _patch_fake_dtensor(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch.distributed.tensor as dtensor_mod

  monkeypatch.setattr(dtensor_mod, "DTensor", _FakeDTensorWeight)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (12, 0))
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fake_nvfp4_from_linear))


class _FakeDtensorBlock(nn.Module):

  def __init__(self, mesh: _FakeTpMesh) -> None:
    from types import SimpleNamespace

    super().__init__()
    from torch.distributed.tensor import Replicate, Shard

    self.attn = nn.Module()
    self.attn.to_q = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16),
                                          (Shard(0), ), mesh, torch.arange(8, dtype=torch.bfloat16))
    self.attn.to_out = nn.Sequential(
      _fake_dtensor_linear(16, 16, torch.ones(16, 8, dtype=torch.bfloat16), (Shard(1), ), mesh,
                           torch.arange(16, dtype=torch.bfloat16)))
    self.norm1 = nn.Module()
    self.norm1.linear = _fake_dtensor_linear(16, 16, torch.ones(16, 16, dtype=torch.bfloat16),
                                             (Replicate(), ), mesh,
                                             torch.ones(16, dtype=torch.bfloat16))
    self.keep_row = _fake_dtensor_linear(16, 16, torch.ones(16, 8, dtype=torch.bfloat16),
                                         (Shard(1), ), mesh)
    self.bad_dim = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16),
                                        (Shard(2), ), mesh)
    self.bad_mesh = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16),
                                         (Replicate(), Shard(0)), mesh)
    self.uneven_col = _fake_dtensor_linear(16, 15, torch.ones(8, 15, dtype=torch.bfloat16),
                                           (Shard(0), ), mesh)
    strided_pl = SimpleNamespace(is_shard=lambda d=None: d is None or d == 0,
                                 is_replicate=lambda: False,
                                 split_factor=2)
    self.strided = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16),
                                        (strided_pl, ), mesh)


class _FakeDtensorModel(nn.Module):
  """Nested model for exercising regional quantization on fake DTensor weights."""

  def __init__(self, mesh: _FakeTpMesh) -> None:
    super().__init__()
    self._repeated_blocks = ["_FakeDtensorBlock"]
    self.blocks = nn.ModuleList([_FakeDtensorBlock(mesh), _FakeDtensorBlock(mesh)])
    self._tp_layer_style_flags = {
      "attn.to_q": (True, False),
      "attn.to_out.0": (False, True),
      "norm1.linear": (True, True),
    }


def test_native_fp4_online_dtensor_tp_localizes_and_filters(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from torch.distributed.tensor import Shard

  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear
  from cache_dit.quantization.fp4.quantize import quantize_fp4
  from cache_dit.quantization.native_shard import (
    NVFP4ShardLinear,
    NVFP4WeightOnlyShardLinear,
    quantize_fp4_linear,
  )
  from cache_dit.quantization.shard import TpShardLinearMixin

  _patch_fake_dtensor(monkeypatch)
  mesh = _FakeTpMesh(world_size=2, rank=0)
  model = _FakeDtensorModel(mesh)
  orig_keep = [b.keep_row for b in model.blocks]
  orig_bad = [(b.bad_dim, b.bad_mesh, b.uneven_col, b.strided) for b in model.blocks]

  out = quantize_fp4(
    model,
    QuantizeConfig(quant_type="nvfp4", backend="cache_dit", exclude_layers=["keep_row"]),
  )
  assert out is model
  for idx, block in enumerate(model.blocks):
    to_q = block.attn.to_q
    assert type(to_q) is NVFP4ShardLinear
    spec_q = to_q._cache_dit_tp_spec
    assert spec_q.is_colwise and spec_q.tp_size == 2
    assert spec_q.input_replicate is True and spec_q.output_replicate is False
    assert (to_q.in_features, to_q.out_features) == (16, 8)
    assert (spec_q.full_in_features, spec_q.full_out_features) == (16, 16)

    row = block.attn.to_out[0]
    assert type(row) is NVFP4ShardLinear
    spec_r = row._cache_dit_tp_spec
    assert spec_r.is_rowwise
    assert spec_r.input_replicate is False and spec_r.output_replicate is True
    assert (row.in_features, row.out_features) == (8, 16)
    assert spec_r.full_in_features == 16

    rep = block.norm1.linear
    assert type(rep) is NVFP4ShardLinear
    assert rep._cache_dit_tp_spec.mode == "replicate"
    assert rep._cache_dit_tp_spec.input_replicate is True
    assert rep._cache_dit_tp_spec.output_replicate is True

    assert block.keep_row is orig_keep[idx]
    assert f"blocks.{idx}.keep_row" not in model._fp4_quantized_layers
    assert f"blocks.{idx}.keep_row" not in model._fp4_skipped_layers
    assert block.bad_dim is orig_bad[idx][0]
    assert block.bad_mesh is orig_bad[idx][1]
    assert block.uneven_col is orig_bad[idx][2]
    assert block.strided is orig_bad[idx][3]
    assert model._fp4_skipped_layers[f"blocks.{idx}.bad_dim"].startswith(
      "Unsupported DTensor placement ")
    assert model._fp4_skipped_layers[f"blocks.{idx}.bad_mesh"].startswith(
      "Unsupported DTensor placements ")
    assert model._fp4_skipped_layers[f"blocks.{idx}.strided"].startswith(
      "Unsupported DTensor placement ")
    assert model._fp4_skipped_layers[f"blocks.{idx}.uneven_col"].startswith(
      "Column-wise out_features 15 is not divisible")

  assert len(out._fp4_quantized_layers) == 6
  assert len(out._fp4_skipped_layers) == 8

  row_lin = _fake_dtensor_linear(16, 16, torch.ones(16, 8, dtype=torch.bfloat16), (Shard(1), ),
                                 mesh)
  wo = quantize_fp4_linear(row_lin, "nvfp4_weight_only", {}, "row")
  assert type(wo) is NVFP4WeightOnlyShardLinear and wo._cache_dit_tp_spec.is_rowwise
  assert isinstance(wo, NVFP4WeightOnlyLinear)

  mesh1 = _FakeTpMesh(world_size=1, rank=0)
  tp1_lin = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16), (Shard(0), ),
                                 mesh1)
  tp1_q = quantize_fp4_linear(tp1_lin, "nvfp4", {}, "tp1")
  assert type(tp1_q) is NVFP4Linear and not isinstance(tp1_q, TpShardLinearMixin)

  plain_q = quantize_fp4_linear(nn.Linear(8, 8, dtype=torch.bfloat16), "nvfp4_weight_only", {}, "p")
  assert type(plain_q) is NVFP4WeightOnlyLinear

  with pytest.raises(ValueError, match="nvfp4_weight_only"):
    quantize_fp4_linear(nn.Linear(8, 8), "float8", {}, "bad")


def test_native_fp4_online_dtensor_tp_mixed_plain_and_all_skipped(
  monkeypatch: pytest.MonkeyPatch, ) -> None:
  from torch.distributed.tensor import Shard

  from cache_dit.quantization.fp4.quantize import quantize_fp4
  from cache_dit.quantization.native_shard import NVFP4ShardLinear

  _patch_fake_dtensor(monkeypatch)
  mesh = _FakeTpMesh(world_size=2, rank=0)
  holder = nn.Module()
  holder.plain = nn.Linear(16, 16, dtype=torch.bfloat16)
  holder.dt = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16), (Shard(0), ),
                                   mesh)
  quantize_fp4(
    holder,
    QuantizeConfig(quant_type="nvfp4", backend="cache_dit", regional_quantize=False),
  )
  assert type(holder.plain) is NVFP4Linear
  assert type(holder.dt) is NVFP4ShardLinear
  assert holder._fp4_skipped_layers == {}
  assert holder._fp4_quantized_layers == ("plain", "dt")

  only_bad = nn.Module()
  only_bad.bad = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16), (Shard(2), ),
                                      mesh)
  orig_bad = only_bad.bad
  with pytest.raises(ValueError, match="did not quantize any linear"):
    quantize_fp4(
      only_bad,
      QuantizeConfig(quant_type="nvfp4", backend="cache_dit", regional_quantize=False),
    )
  assert only_bad.bad is orig_bad
  assert not hasattr(only_bad, "_is_quantized")


def test_native_fp4_online_dtensor_tp_gates_fail_before_mutation(monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path) -> None:
  from types import SimpleNamespace

  import torch.distributed as dist
  from torch.distributed.tensor import Shard

  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    TPGroupRuntime,
  )
  from cache_dit.quantization.fp4.quantize import quantize_fp4

  _patch_fake_dtensor(monkeypatch)
  calls: list[type] = []

  def _recording_from_linear(cls: type[NVFP4Linear],
                             linear: nn.Linear,
                             *,
                             quantize_device=None,
                             weight_scale_search: str = "rtn") -> NVFP4Linear:
    calls.append(cls)
    return _fake_nvfp4_from_linear(cls,
                                   linear,
                                   quantize_device=quantize_device,
                                   weight_scale_search=weight_scale_search)

  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_recording_from_linear))
  mesh = _FakeTpMesh(world_size=2, rank=0)

  fused_model = nn.Module()
  fused_model.lin = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16),
                                         (Shard(0), ), mesh)
  orig_fused = fused_model.lin
  with pytest.raises(ValueError,
                     match="fp4_fused_mlp=True is not supported with TP-sharded native NVFP4"):
    quantize_fp4(
      fused_model,
      QuantizeConfig(quant_type="nvfp4",
                     backend="cache_dit",
                     regional_quantize=False,
                     exclude_layers=[],
                     fp4_fused_mlp=True),
    )
  assert fused_model.lin is orig_fused and calls == []

  obs_model = nn.Module()
  obs_model.lin = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16),
                                       (Shard(0), ), mesh)
  orig_obs = obs_model.lin
  with pytest.raises(NotImplementedError,
                     match="QuantizeObserver is not supported with TP-sharded native NVFP4"):
    quantize_fp4(
      obs_model,
      QuantizeConfig(
        quant_type="nvfp4",
        backend="cache_dit",
        regional_quantize=False,
        exclude_layers=[],
        observer={
          "enabled": True,
          "json_path": str(tmp_path / "obs.json")
        },
      ),
    )
  assert obs_model.lin is orig_obs and calls == []

  # An excluded sharded DTensor layer must also block observer capture (which walks all linears).
  obs_excl_model = nn.Module()
  obs_excl_model.plain = nn.Linear(16, 16, dtype=torch.bfloat16)
  obs_excl_model.excluded_dt = _fake_dtensor_linear(16, 16, torch.ones(8, 16, dtype=torch.bfloat16),
                                                    (Shard(0), ), mesh)
  orig_plain = obs_excl_model.plain
  with pytest.raises(NotImplementedError,
                     match="QuantizeObserver is not supported with TP-sharded native NVFP4"):
    quantize_fp4(
      obs_excl_model,
      QuantizeConfig(
        quant_type="nvfp4",
        backend="cache_dit",
        regional_quantize=False,
        exclude_layers=["excluded_dt"],
        observer={
          "enabled": True,
          "json_path": str(tmp_path / "obs_excl.json")
        },
      ),
    )
  assert obs_excl_model.plain is orig_plain and calls == []

  group = SimpleNamespace(group_name="tp")
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)
  rt = TPGroupRuntime(group)
  tp_holder = nn.Module()
  tp_holder.col = ColumnParallelLinear(
    nn.Linear(8, 4, bias=False, dtype=torch.bfloat16),
    rt,
    LinearShardSpec(mode="colwise"),
    ActivationLayout("replicate", "replicate"),
  )
  quantize_fp4(
    tp_holder,
    QuantizeConfig(quant_type="nvfp4",
                   backend="cache_dit",
                   regional_quantize=False,
                   exclude_layers=[]),
  )
  assert isinstance(tp_holder.col, ColumnParallelLinear)
  assert type(tp_holder.col.linear) is NVFP4Linear
  assert tp_holder._fp4_quantized_layers == ("col", )

  tp_fused = nn.Module()
  tp_fused.col = ColumnParallelLinear(
    nn.Linear(8, 4, bias=False, dtype=torch.bfloat16),
    rt,
    LinearShardSpec(mode="colwise"),
    ActivationLayout("replicate", "replicate"),
  )
  with pytest.raises(ValueError, match="found no supported GELU or SwiGLU"):
    quantize_fp4(
      tp_fused,
      QuantizeConfig(quant_type="nvfp4",
                     backend="cache_dit",
                     regional_quantize=False,
                     exclude_layers=[],
                     fp4_fused_mlp=True),
    )
  assert isinstance(tp_fused.col, ColumnParallelLinear)
  assert type(tp_fused.col.linear) is NVFP4Linear


def test_native_fp4_online_dtensor_tp_densify_guard(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.fp4.quantize import quantize_fp4
  from cache_dit.quantization.native_shard import (
    NVFP4ShardLinear,
    dequantize_native_weights,
  )

  _patch_fake_dtensor(monkeypatch)
  mesh = _FakeTpMesh(world_size=2, rank=0)
  model = _FakeDtensorModel(mesh)
  quantize_fp4(
    model,
    QuantizeConfig(quant_type="nvfp4", backend="cache_dit", exclude_layers=["keep_row"]),
  )
  assert isinstance(model.blocks[0].attn.to_q, NVFP4ShardLinear)
  with pytest.raises(ValueError, match="Cannot densify TP local-shard native layers"):
    dequantize_native_weights(model)
  assert isinstance(model.blocks[0].attn.to_q, NVFP4ShardLinear)

  # Plain (non-shard) NVFP4Linear from single-GPU online quantization still densifies for runtime TP.
  plain_holder = nn.Module()
  plain_holder.proj = nn.Linear(16, 16, dtype=torch.bfloat16)
  quantize_fp4(
    plain_holder,
    QuantizeConfig(quant_type="nvfp4",
                   backend="cache_dit",
                   regional_quantize=False,
                   exclude_layers=[]),
  )
  assert type(plain_holder.proj) is NVFP4Linear
  assert dequantize_native_weights(plain_holder) == 1
  assert type(plain_holder.proj) is nn.Linear
  assert plain_holder.proj.in_features == 16 and plain_holder.proj.out_features == 16
  assert plain_holder.proj.bias is not None


def _has_two_sm120_gpus() -> bool:
  if not cuda_ext_is_available() or torch.cuda.device_count() < 2:
    return False
  return all(torch.cuda.get_device_capability(i) == (12, 0) for i in range(2))


requires_two_sm120_gpus = pytest.mark.skipif(
  not _has_two_sm120_gpus(),
  reason="native NVFP4 DTensor TP tests require 2 sm120 GPUs and the compiled extension",
)


class _DtensorToyBlock(nn.Module):

  def __init__(self, dim: int = 512, ff: int = 1408) -> None:
    super().__init__()
    self.norm1 = nn.LayerNorm(dim)
    self.to_q = nn.Linear(dim, dim, bias=True)
    self.to_k = nn.Linear(dim, dim, bias=True)
    self.to_out = nn.Linear(dim, dim, bias=True)
    self.norm2 = nn.LayerNorm(dim)
    self.proj_in = nn.Linear(dim, ff, bias=True)
    self.proj_out = nn.Linear(ff, dim, bias=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.norm1(x)
    q = self.to_q(h)
    k = self.to_k(h)
    x = x + self.to_out(torch.nn.functional.silu(k) + q)
    x = x + self.proj_out(torch.nn.functional.gelu(self.proj_in(self.norm2(x))))
    return x


class _DtensorToyModel(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self._repeated_blocks = ["_DtensorToyBlock"]
    self.blocks = nn.ModuleList([_DtensorToyBlock(), _DtensorToyBlock()])
    self.out = nn.Linear(512, 512)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      x = block(x)
    return self.out(x)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6))


def _assert_cross_rank_equal(tensor: torch.Tensor, world_size: int) -> None:
  import torch.distributed as dist

  gathered = [torch.empty_like(tensor) for _ in range(world_size)]
  dist.all_gather(gathered, tensor.contiguous())
  for peer in gathered[1:]:
    assert torch.equal(gathered[0], peer)


@torch.no_grad()
def _nvfp4_dtensor_tp_worker(rank: int, world_size: int, rdzv_dir: str) -> None:
  import faulthandler
  import os
  import sys
  import traceback
  from datetime import timedelta
  from pathlib import Path

  import torch.distributed as dist
  from torch.distributed.device_mesh import init_device_mesh
  from torch.distributed.tensor import DTensor, Replicate, Shard
  from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

  from cache_dit.quantization.native_shard import (
    NVFP4ShardLinear,
    NVFP4WeightOnlyShardLinear,
  )

  faulthandler.dump_traceback_later(180, exit=True)
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group(
    "nccl",
    init_method=(Path(rdzv_dir) / "rdzv").as_uri(),
    rank=rank,
    world_size=world_size,
    device_id=device,
    timeout=timedelta(minutes=5),
  )
  try:
    mesh = init_device_mesh("cuda", (world_size, ))
    gen = torch.Generator(device="cpu").manual_seed(1234)
    x = torch.randn(2, 64, 512, generator=gen).to(device=device, dtype=torch.bfloat16)

    torch.manual_seed(1234)
    ref_model = _DtensorToyModel().to(device=device, dtype=torch.bfloat16).eval()
    bf16_out = ref_model(x)

    single_model = _DtensorToyModel().to(device=device, dtype=torch.bfloat16).eval()
    single_model.load_state_dict(ref_model.state_dict())
    quantize(
      single_model,
      QuantizeConfig(quant_type="nvfp4", backend="cache_dit", regional_quantize=False),
    )
    rel_single_w4a4 = _rel_l2(single_model(x), bf16_out)

    def _flux_plan(num_blocks: int) -> dict:
      plan: dict = {}
      for idx in range(num_blocks):
        prefix = f"blocks.{idx}"
        plan[f"{prefix}.to_q"] = ColwiseParallel(input_layouts=Replicate(),
                                                 output_layouts=Replicate())
        plan[f"{prefix}.to_k"] = ColwiseParallel(input_layouts=Replicate(),
                                                 output_layouts=Replicate())
        plan[f"{prefix}.to_out"] = RowwiseParallel(input_layouts=Replicate(),
                                                   output_layouts=Replicate())
        plan[f"{prefix}.proj_in"] = ColwiseParallel(input_layouts=Replicate(),
                                                    output_layouts=Replicate())
        plan[f"{prefix}.proj_out"] = RowwiseParallel(input_layouts=Replicate(),
                                                     output_layouts=Replicate())
      plan["out"] = ColwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
      return plan

    def _new_tp_model() -> _DtensorToyModel:
      torch.manual_seed(1234)
      model = _DtensorToyModel().to(device=device, dtype=torch.bfloat16).eval()
      plan = _flux_plan(len(model.blocks))
      parallelize_module(model, mesh, plan)
      assert type(model.blocks[0].to_q.weight) is DTensor
      # Deliberately use relative suffix keys (e.g. "to_q") to exercise resolve_style_flags.
      model._tp_layer_style_flags = {
        key.rpartition(".")[2]: (
          any(p.is_replicate() for p in style.input_layouts),
          any(p.is_replicate() for p in style.output_layouts),
        )
        for key, style in plan.items()
      }
      return model

    # Case 1: regional_quantize=True (CLI default), style flags keyed by relative names.
    model = _new_tp_model()
    quantize(
      model,
      QuantizeConfig(quant_type="nvfp4", backend="cache_dit", exclude_layers=[]),
    )
    assert all(type(b.to_q) is NVFP4ShardLinear for b in model.blocks)
    assert all(type(b.proj_out) is NVFP4ShardLinear for b in model.blocks)
    assert isinstance(model.out, nn.Linear) and type(model.out.weight) is DTensor
    assert len(model._fp4_quantized_layers) == 10 and model._fp4_skipped_layers == {}
    assert model.blocks[0].to_q._cache_dit_tp_spec.output_replicate is True
    assert model.blocks[0].to_out._cache_dit_tp_spec.input_replicate is True
    out_w4a4 = model(x)
    rel_w4a4 = _rel_l2(out_w4a4, bf16_out)
    # Measured ~0.17 W4A4 / ~0.13 weight-only; lower bounds reject BF16 passthrough false-greens.
    assert torch.isfinite(out_w4a4).all() and 0.05 < rel_w4a4 < 0.28, f"rel_w4a4={rel_w4a4}"
    _assert_cross_rank_equal(out_w4a4, world_size)
    del model
    torch.cuda.empty_cache()

    # Case 2: exclude one colwise layer (kept as DTensor nn.Linear) + per-layer weight_only plan.
    model = _new_tp_model()
    quantize(
      model,
      QuantizeConfig(
        quant_type="nvfp4",
        backend="cache_dit",
        regional_quantize=False,
        exclude_layers=["blocks.0.to_q"],
        precision_plan={"blocks.1.to_k": "nvfp4_weight_only"},
      ),
    )
    assert isinstance(model.blocks[0].to_q, nn.Linear)
    assert type(model.blocks[0].to_q.weight) is DTensor
    assert type(model.blocks[0].to_k) is NVFP4ShardLinear
    assert type(model.blocks[1].to_k) is NVFP4WeightOnlyShardLinear
    assert type(model.out) is NVFP4ShardLinear
    out_mixed = model(x)
    rel_mixed = _rel_l2(out_mixed, bf16_out)
    assert torch.isfinite(out_mixed).all() and 0.05 < rel_mixed < 0.28, f"rel_mixed={rel_mixed}"
    _assert_cross_rank_equal(out_mixed, world_size)
    del model
    torch.cuda.empty_cache()

    # Case 3: nvfp4_weight_only on all layers + dequantized weight/bias shard provenance.
    model = _new_tp_model()
    quantize(
      model,
      QuantizeConfig(
        quant_type="nvfp4_weight_only",
        backend="cache_dit",
        regional_quantize=False,
        exclude_layers=[],
      ),
    )
    assert all(type(b.to_out) is NVFP4WeightOnlyShardLinear for b in model.blocks)
    assert type(model.out) is NVFP4WeightOnlyShardLinear
    out_wo = model(x)
    rel_wo = _rel_l2(out_wo, bf16_out)
    assert torch.isfinite(out_wo).all() and 0.005 < rel_wo < rel_single_w4a4, (
      f"rel_wo={rel_wo}, single_w4a4={rel_single_w4a4}")

    col_layer = model.blocks[0].to_q
    col_w_full = ref_model.blocks[0].to_q.weight
    local_n = col_layer.out_features
    deq_col = col_layer.dequantize_weight()
    assert _rel_l2(deq_col, col_w_full[rank * local_n:(rank + 1) * local_n]) < 0.2
    torch.testing.assert_close(col_layer.bias[:col_layer.out_features],
                               ref_model.blocks[0].to_q.bias[rank * local_n:(rank + 1) * local_n],
                               rtol=0,
                               atol=0)
    row_layer = model.blocks[0].proj_out
    row_w_full = ref_model.blocks[0].proj_out.weight
    local_k = row_layer.in_features
    deq_row = row_layer.dequantize_weight()
    assert _rel_l2(deq_row, row_w_full[:, rank * local_k:(rank + 1) * local_k]) < 0.2
    torch.testing.assert_close(row_layer.bias[:row_layer.out_features],
                               ref_model.blocks[0].proj_out.bias,
                               rtol=0,
                               atol=0)
    del model, single_model
    torch.cuda.empty_cache()

    # Case 4: bare PyTorch ColwiseParallel()/RowwiseParallel() with no style flags on model.
    class _PlainChain(nn.Module):

      def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.c = nn.Linear(512, 1536)
        self.r = nn.Linear(1536, 512)

      def forward(self, value: torch.Tensor) -> torch.Tensor:
        h = self.norm(value)
        return self.r(self.c(h))

    torch.manual_seed(42)
    base = _PlainChain().to(device=device, dtype=torch.bfloat16).eval()
    plain = _PlainChain().to(device=device, dtype=torch.bfloat16).eval()
    plain.load_state_dict(base.state_dict())
    parallelize_module(plain, mesh, {"c": ColwiseParallel(), "r": RowwiseParallel()})
    assert not hasattr(plain, "_tp_layer_style_flags")

    # Independent local references built before quantize_fp4 mutates the layers.
    shard_n = 768
    local_c = nn.Linear(512, shard_n, bias=True, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
      local_c.weight.copy_(base.c.weight[rank * shard_n:(rank + 1) * shard_n])
      local_c.bias.copy_(base.c.bias[rank * shard_n:(rank + 1) * shard_n])
    ref_c_local = NVFP4Linear.from_linear(local_c)

    local_r_nobias = nn.Linear(shard_n, 512, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
      local_r_nobias.weight.copy_(base.r.weight[:, rank * shard_n:(rank + 1) * shard_n])
    ref_r_local = NVFP4Linear.from_linear(local_r_nobias)

    quantize(
      plain,
      QuantizeConfig(quant_type="nvfp4", backend="cache_dit", regional_quantize=False),
    )
    assert type(plain.c) is NVFP4ShardLinear and type(plain.r) is NVFP4ShardLinear
    xb = torch.randn(2, 64, 512, generator=gen).to(device=device, dtype=torch.bfloat16)
    h_ref = torch.nn.functional.layer_norm(xb, (512, ), base.norm.weight, base.norm.bias)
    h = plain.norm(xb)

    got_c = plain.c(h)
    assert got_c.shape == (2, 64, shard_n)
    assert torch.equal(got_c, ref_c_local(h_ref))

    got_r = plain.r(got_c)
    padded_ref = ref_r_local(got_c)
    dist.all_reduce(padded_ref, op=dist.ReduceOp.SUM)
    expected_r = padded_ref[:, :512].reshape(*got_c.shape[:-1], 512) + base.r.bias
    assert torch.equal(got_r, expected_r), (
      f"rowwise manual max_abs={(got_r.float() - expected_r.float()).abs().max().item()}")

    full_ref_c = torch.nn.functional.linear(h_ref, base.c.weight, base.c.bias)
    c_part_ref = full_ref_c[..., rank * shard_n:(rank + 1) * shard_n]
    r_part_ref = torch.nn.functional.linear(c_part_ref,
                                            base.r.weight[:, rank * shard_n:(rank + 1) * shard_n])
    dist.all_reduce(r_part_ref, op=dist.ReduceOp.SUM)
    ref_chain_out = r_part_ref + base.r.bias
    out_plain = plain(xb)
    rel_raw = _rel_l2(out_plain, ref_chain_out)
    assert torch.isfinite(out_plain).all() and 0.05 < rel_raw < 0.30, f"rel_raw={rel_raw}"
    _assert_cross_rank_equal(got_r, world_size)
    del plain, ref_c_local, ref_r_local
    torch.cuda.empty_cache()

    # Case 5: single-layer torch.compile(fullgraph=True) on online-quantized shard layers.
    for quant_type in ("nvfp4", "nvfp4_weight_only"):
      torch.manual_seed(777)
      comp_model = nn.Module()
      comp_model.col = nn.Linear(512, 512, bias=True, device=device, dtype=torch.bfloat16)
      comp_model.row = nn.Linear(1024, 512, bias=True, device=device, dtype=torch.bfloat16)
      parallelize_module(
        comp_model, mesh, {
          "col": ColwiseParallel(input_layouts=Replicate(), output_layouts=Replicate()),
          "row": RowwiseParallel(input_layouts=Shard(-1), output_layouts=Replicate()),
        })
      quantize(
        comp_model,
        QuantizeConfig(quant_type=quant_type,
                       backend="cache_dit",
                       regional_quantize=False,
                       exclude_layers=[]),
      )
      assert type(comp_model.col) is (NVFP4ShardLinear
                                      if quant_type == "nvfp4" else NVFP4WeightOnlyShardLinear)
      x_col = torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16)
      x_row_local = torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16)
      x_row_dt = DTensor.from_local(x_row_local, mesh, (Shard(-1), ))
      for layer, x_in in ((comp_model.col, x_col), (comp_model.row, x_row_dt)):
        torch._dynamo.reset()
        eager = layer(x_in)
        compiled = torch.compile(layer, fullgraph=True, dynamic=False)(x_in)
        if quant_type == "nvfp4_weight_only":
          assert torch.equal(compiled, eager), "weight-only shard compile must be bit-exact"
        else:
          assert _rel_l2(compiled, eager) < 5e-3
        torch._dynamo.reset()
      del comp_model
      torch.cuda.empty_cache()

    # Case 6: non-128-aligned rowwise out_features (WO crop is non-contiguous before reduce).
    from cache_dit.quantization.fp4 import linear as fp4_linear_mod
    from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear

    for quant_type in ("nvfp4_weight_only", "nvfp4"):
      torch.manual_seed(888)
      holder = nn.Module()
      holder.lin = nn.Linear(520, 320, bias=True, device=device, dtype=torch.bfloat16)
      full_w = holder.lin.weight.detach().clone()
      full_b = holder.lin.bias.detach().clone()
      parallelize_module(
        holder, mesh,
        {"lin": RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())})
      local_w = holder.lin.weight.to_local().detach().clone()
      local_b = holder.lin.bias.to_local().detach().clone()
      local_shell = nn.Linear(260, 320, bias=False, device=device, dtype=torch.bfloat16)
      with torch.no_grad():
        local_shell.weight.copy_(local_w)
      ref_cls = NVFP4WeightOnlyLinear if quant_type == "nvfp4_weight_only" else NVFP4Linear
      ref_layer = ref_cls.from_linear(local_shell)

      quantize(
        holder,
        QuantizeConfig(quant_type=quant_type,
                       backend="cache_dit",
                       regional_quantize=False,
                       exclude_layers=[]),
      )
      layer = holder.lin
      assert layer.out_features == 320 and layer.in_features == 260
      if quant_type == "nvfp4_weight_only":
        assert layer.quantized_out_features != layer.out_features
      x_in = torch.randn(2, 16, 520, generator=gen).to(device=device, dtype=torch.bfloat16)
      got = layer(x_in)
      assert got.shape == (2, 16, 320) and torch.isfinite(got).all()

      local_x = x_in[..., rank * 260:(rank + 1) * 260]
      if quant_type == "nvfp4_weight_only":
        partial = ref_layer._forward_weight_only(local_x, None).contiguous()
      else:
        qx, sx, gx = ref_layer.quantize_input(local_x)
        raw = fp4_linear_mod.fp4_gemm(qx,
                                      ref_layer.qweight,
                                      sx,
                                      ref_layer.wscales,
                                      gx,
                                      ref_layer.wglobal_scales,
                                      bias=None)
        partial = raw[:, :320].contiguous()
      # Independent all_gather + local sum oracle instead of all_reduce.
      parts = [torch.empty_like(partial) for _ in range(world_size)]
      dist.all_gather(parts, partial)
      summed = parts[0]
      for peer in parts[1:]:
        summed = summed + peer
      expected = summed.reshape(*x_in.shape[:-1], 320) + local_b
      assert torch.equal(got, expected), (
        f"non-aligned {quant_type} max_abs={(got.float() - expected.float()).abs().max().item()}")
      _assert_cross_rank_equal(got, world_size)
      bf16_ref = torch.nn.functional.linear(x_in, full_w, full_b)
      assert _rel_l2(got, bf16_ref) < 0.25
      del holder, ref_layer
      torch.cuda.empty_cache()

    dist.barrier()
  except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


@requires_two_sm120_gpus
def test_native_fp4_online_dtensor_tp_two_gpu(tmp_path) -> None:
  import torch.multiprocessing as mp

  rdzv_dir = tmp_path / "rdzv"
  rdzv_dir.mkdir()
  mp.spawn(
    _nvfp4_dtensor_tp_worker,
    args=(2, str(rdzv_dir)),
    nprocs=2,
    join=True,
  )


class _SwiGluFp4Toy(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.proj = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    self.gate_layer = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    self.out = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
    self.activation_fn = nn.SiLU()

  def forward(self, x):
    return self.out(self.activation_fn(self.gate_layer(x)) * self.proj(x))


class _TwoMlpFp4Toy(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.mlp_a = _SwiGluFp4Toy()
    self.mlp_b = _SwiGluFp4Toy()

  def forward(self, x):
    return self.mlp_b(x + self.mlp_a(x))


@requires_native_fp4
def test_native_fp4_fused_mlp_reports_mixed_quant_format_from_plan() -> None:
  torch.manual_seed(0)
  model = _TwoMlpFp4Toy().eval()
  cfg = QuantizeConfig(backend="cache_dit",
                       quant_type="nvfp4",
                       regional_quantize=False,
                       fp4_fused_mlp=True,
                       precision_plan={"mlp_b.gate_layer": "nvfp4_weight_only"})
  quantize(model, cfg)
  assert model._fp4_fused_mlp_targets["swiglu"] == 1
  assert model._fp4_fused_mlp_skipped.get("mixed_quant_format") == 1

  torch.manual_seed(0)
  all_mixed = _TwoMlpFp4Toy().eval()
  bad_cfg = QuantizeConfig(backend="cache_dit",
                           quant_type="nvfp4",
                           regional_quantize=False,
                           fp4_fused_mlp=True,
                           precision_plan={"gate_layer": "nvfp4_weight_only"})
  with pytest.raises(ValueError, match="found no supported.*mixed_quant_format"):
    quantize(all_mixed, bad_cfg)
  assert all_mixed._fp4_fused_mlp_skipped.get("mixed_quant_format") == 2


def test_fp4_kwargs_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  default = QuantizeConfig(backend="cache_dit", quant_type="nvfp4")
  assert default.get_fp4_kwargs() == {"weight_scale_search": "rtn"}
  four_over_six = QuantizeConfig(backend="cache_dit",
                                 quant_type="nvfp4_weight_only",
                                 fp4_kwargs={"weight_scale_search": "4O6"})
  assert four_over_six.get_fp4_kwargs() == {"weight_scale_search": "4o6"}
  assert QuantizeConfig(backend="cache_dit", quant_type="float8_per_row").get_fp4_kwargs() == {}
  with pytest.raises(ValueError, match="only valid for native NVFP4"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   fp4_kwargs={"weight_scale_search": "4o6"})
  with pytest.raises(TypeError, match="fp4_kwargs must be a dict"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4", fp4_kwargs="4o6")
  with pytest.raises(ValueError, match="Unsupported native NVFP4 kwargs"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4", fp4_kwargs={"unknown": True})
  with pytest.raises(ValueError, match="weight_scale_search"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   fp4_kwargs={"weight_scale_search": "mse"})
  with pytest.raises(TypeError, match="weight_scale_search"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4", fp4_kwargs={"weight_scale_search": 1})

  mixed = QuantizeConfig(quant_type="nvfp4",
                         backend="cache_dit",
                         fp4_kwargs={"weight_scale_search": "4o6"},
                         components_to_quantize={
                           "transformer": {
                             "quant_type": "nvfp4",
                             "backend": "cache_dit"
                           },
                           "text_encoder": {
                             "quant_type": "float8_per_row",
                             "backend": "cache_dit"
                           },
                         })
  expanded = {cfg.components_to_quantize[0]: cfg for cfg in QuantizeConfig.expand_configs(mixed)}
  assert expanded["transformer"].get_fp4_kwargs() == {"weight_scale_search": "4o6"}
  assert expanded["text_encoder"].get_fp4_kwargs() == {}

  mixed_torchao = QuantizeConfig(quant_type="nvfp4",
                                 backend="cache_dit",
                                 components_to_quantize={
                                   "transformer": {
                                     "quant_type": "nvfp4",
                                     "backend": "cache_dit"
                                   },
                                   "text_encoder": {
                                     "quant_type": "nvfp4",
                                     "backend": "torchao"
                                   },
                                 })
  expanded_torchao = {
    cfg.components_to_quantize[0]: cfg
    for cfg in QuantizeConfig.expand_configs(mixed_torchao)
  }
  assert expanded_torchao["transformer"].get_fp4_kwargs() == {"weight_scale_search": "rtn"}
  assert expanded_torchao["text_encoder"].get_fp4_kwargs() == {}


def test_nvfp4_four_over_six_packing_properties() -> None:
  torch.manual_seed(7)
  weight = torch.randn(128, 256, dtype=torch.bfloat16)
  qweight, wscales, wglobal_scales = pack_nvfp4_weight(weight, "4o6")
  assert qweight.shape == (128, 128)
  assert qweight.dtype == torch.float4_e2m1fn_x2
  assert wscales.shape == (32, 64)
  assert wscales.dtype == torch.float8_e4m3fn
  assert wglobal_scales.shape == (128, )
  assert wglobal_scales.dtype == torch.float32
  expected_global = (weight.float().abs().amax(dim=1).double() / (6.0 * 256.0)).float()
  assert torch.equal(wglobal_scales, expected_global)
  assert float(wscales.float().max()) <= 384.0

  dense = _dequantize_fp4(qweight, wscales, wglobal_scales)
  reference = weight.float()
  err_4o6 = float((dense - reference).norm() / reference.norm())
  assert err_4o6 < 0.10

  magnitude_table = torch.tensor(_FP4_VALUES[:8], dtype=torch.float32)

  def _nearest_e2m1(values: torch.Tensor) -> torch.Tensor:
    sign = torch.signbit(values)
    magnitude = values.abs()[..., None]
    dist = (magnitude - magnitude_table).abs()
    min_dist = dist.min(dim=-1, keepdim=True).values
    ties = dist == min_dist
    even_ties = ties & ((torch.arange(8) % 2 == 0)[None, None, :])
    index = torch.where(even_ties.any(dim=-1),
                        even_ties.float().argmax(dim=-1),
                        ties.float().argmax(dim=-1))
    return magnitude_table[index] * torch.where(sign, -1.0, 1.0)

  normalized = (reference * (torch.ones_like(expected_global).double() /
                             expected_global.double()).float()[:, None]).reshape(128, 16, 16)
  scale6 = ((normalized.abs().amax(dim=-1).double() / 6.0).float().to(torch.float8_e4m3fn).float())
  inv_scale6 = torch.where(scale6 > 0, (torch.ones_like(scale6).double() / scale6.double()).float(),
                           torch.zeros_like(scale6))
  dense_m6 = (_nearest_e2m1(normalized * inv_scale6[..., None]) * scale6[..., None] *
              expected_global[:, None, None]).reshape(128, 256)
  err_m6 = float((dense_m6 - reference).norm() / reference.norm())
  assert err_4o6 <= err_m6 + 1e-6

  with pytest.raises(ValueError, match="weight_scale_search"):
    pack_nvfp4_weight(weight, "mse")
  with pytest.raises(TypeError, match="weight_scale_search"):
    pack_nvfp4_weight(weight, 4)
  with pytest.raises(ValueError, match="N % 128"):
    pack_nvfp4_weight(torch.zeros((64, 256), dtype=torch.bfloat16), "4o6")


@requires_native_fp4
@pytest.mark.parametrize("quant_type", ["nvfp4", "nvfp4_weight_only"])
def test_native_fp4_four_over_six_quantize(quant_type: str) -> None:
  torch.manual_seed(11)
  holder = nn.Module()
  holder.proj = nn.Linear(256, 256, bias=True).cuda().to(torch.bfloat16)
  source = holder.proj.weight.detach().clone()
  quantize(
    holder,
    QuantizeConfig(backend="cache_dit",
                   quant_type=quant_type,
                   regional_quantize=False,
                   fp4_kwargs={"weight_scale_search": "4o6"}))
  layer = holder.proj
  assert isinstance(layer, NVFP4Linear)
  expected_global = (source.float().abs().amax(dim=1).double() / (6.0 * 256.0)).float()
  assert torch.equal(layer.wglobal_scales, expected_global)
  assert float(layer.wscales.float().max()) <= 384.0
  reference = source.float()
  err = float((layer.dequantize_weight().float() - reference).norm() / reference.norm())
  assert err < 0.10
  x = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    out = layer(x)
  assert out.dtype == torch.bfloat16
  assert torch.isfinite(out).all()


def test_nvfp4_requantize_forwards_weight_scale_search(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.native_shard import requantize_native_shards as dtensor_requantize
  from cache_dit.quantization.shard import requantize_native_shards as shard_requantize

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  captured: list[str] = []

  def _fake_from_linear(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    captured.append(weight_scale_search)
    return cls(linear.in_features, linear.out_features, bias=linear.bias is not None)

  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fake_from_linear))
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          fp4_kwargs={"weight_scale_search": "4o6"})

  def _make_model() -> nn.Module:
    model = nn.Module()
    model.proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    model.proj._cache_dit_native_kind = "fp4"
    model.proj._cache_dit_native_mode = None
    model._quantize_config = config
    return model

  assert shard_requantize(_make_model()) == 1
  assert captured == ["4o6"]
  captured.clear()
  assert dtensor_requantize(_make_model()) == 1
  assert captured == ["4o6"]


@requires_native_fp4
def test_native_fp4_weight_only_text_encoder_quantize_and_roundtrip(tmp_path) -> None:
  from cache_dit.cli.quantize import _text_encoder_exclude_layers
  from cache_dit.quantization.components import quantize_text_encoder
  from cache_dit.quantization.serialization import load_quantized_component
  from cache_dit.quantization.serialization import save_quantized_component

  class _ToyTextEncoder(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.embed = nn.Embedding(16, 64)
      self.proj = nn.Linear(64, 128, bias=True)
      self.proj_out = nn.Linear(256, 128, bias=True)
      self.modulation = nn.Linear(128, 128, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
      hidden = self.proj(self.embed(ids))
      return self.modulation(self.proj_out(torch.cat([hidden, hidden], dim=-1)))

  class _FakePipe:

    def __init__(self, text_encoder: nn.Module) -> None:
      self.text_encoder = text_encoder

  class _Holder:

    def __init__(self, pipe: _FakePipe) -> None:
      self.pipe = pipe

  torch.manual_seed(13)
  encoder = _ToyTextEncoder().cuda().to(torch.bfloat16).eval()
  reference = _ToyTextEncoder().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(encoder.state_dict())
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4_weight_only",
                          regional_quantize=False,
                          exclude_layers=_text_encoder_exclude_layers())
  holder = _Holder(_FakePipe(encoder))
  quantize_text_encoder(holder, config)
  quantized = holder.pipe.text_encoder
  assert isinstance(quantized.embed, nn.Embedding)
  assert isinstance(quantized.modulation, nn.Linear)
  assert isinstance(quantized.proj, NVFP4Linear)
  assert isinstance(quantized.proj_out, NVFP4Linear)
  ids = torch.randint(0, 16, (2, 5), device="cuda")
  with torch.no_grad():
    expected = reference(ids)
    actual = quantized(ids)
  assert actual.dtype == torch.bfloat16
  assert torch.isfinite(actual).all()
  rel_l2 = float((actual.float() - expected.float()).norm() / expected.float().norm())
  assert rel_l2 < 0.2

  component_dir = tmp_path / "te_nvfp4"
  save_quantized_component(quantized, component_dir, "text_encoder", config)
  restored = load_quantized_component(_ToyTextEncoder().cuda().to(torch.bfloat16).eval(),
                                      component_dir)
  assert isinstance(restored.proj, NVFP4Linear)
  with torch.no_grad():
    restored_out = restored(ids)
  assert torch.equal(actual, restored_out)


@requires_native_fp4
def test_mixed_native_plan_routes_layers_and_merges_metadata() -> None:
  from cache_dit.quantization.dispatch import remove_quantization_stats
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  class _Mixed(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.blocks = nn.ModuleList([nn.Module() for _ in range(2)])
      for block in self.blocks:
        block.proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
      self.head = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      for block in self.blocks:
        hidden_states = block.proj(hidden_states)
      return self.head(hidden_states)

  torch.manual_seed(21)
  model = _Mixed().cuda().eval()
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          precision_plan={"blocks.0.proj": "float8_per_row"})
  quantize(model, config)
  assert isinstance(model.blocks[0].proj, QW8A8Linear)
  assert isinstance(model.blocks[1].proj, NVFP4Linear)
  assert isinstance(model.head, NVFP4Linear)
  assert model._fp8_quantized_layers == ("blocks.0.proj", )
  assert model._fp4_quantized_layers == ("blocks.1.proj", "head")
  assert model._quantize_type == "nvfp4"
  assert model._quantize_config is config
  inputs = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    output = model(inputs)
  assert output.dtype == torch.bfloat16
  assert torch.isfinite(output).all()
  remove_quantization_stats(model)
  assert not hasattr(model, "_quantize_config")
  assert not hasattr(model, "_fp8_quantized_layers")
  assert not hasattr(model, "_fp4_quantized_layers")
  assert not hasattr(model, "_auto_precision_result")


@requires_native_fp4
def test_mixed_native_plan_conflict_and_prevalidation_are_atomic() -> None:

  class _Conflict(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.abcdef = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

  torch.manual_seed(22)
  model = _Conflict().cuda()
  with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
    quantize(
      model,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     precision_plan={
                       "abc": "float8_per_row",
                       "bcd": "nvfp4_weight_only",
                     }))
  assert isinstance(model.abcdef, nn.Linear)
  assert not hasattr(model, "_is_quantized")

  model2 = nn.Module()
  model2.good = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
  model2.bad = nn.Linear(256, 256, bias=False)
  model2 = model2.cuda()
  with pytest.raises(ValueError, match="found no supported layer for quant_type 'nvfp4'"):
    quantize(
      model2,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     precision_plan={"good": "float8_per_row"}))
  assert isinstance(model2.good, nn.Linear)
  assert isinstance(model2.bad, nn.Linear)
  assert not hasattr(model2, "_is_quantized")

  with pytest.raises(ValueError, match="only supports"):
    quantize(
      _Conflict().cuda(),
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     precision_plan={"abcdef": "int8_per_row"}))


@requires_native_fp4
def test_mixed_native_plan_respects_regional_scope() -> None:

  class _Block(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

  class _Regional(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self._repeated_blocks = ["_Block"]
      self.blocks = nn.ModuleList([_Block(), _Block()])
      self.head = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

  torch.manual_seed(23)
  model = _Regional().cuda().eval()
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=True,
                   precision_plan={"blocks.0.proj": "float8_per_row"}))
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  assert isinstance(model.blocks[0].proj, QW8A8Linear)
  assert isinstance(model.blocks[1].proj, NVFP4Linear)
  assert isinstance(model.head, nn.Linear)
  assert model._fp8_quantized_layers == ("blocks.0.proj", )
  assert model._fp4_quantized_layers == ("blocks.1.proj", )


@requires_native_fp4
def test_auto_precision_observer_and_fixed_role_policies() -> None:
  from cache_dit.quantization.dispatch import remove_quantization_stats
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  class FeedForward(nn.Module):

    def __init__(self, dim: int = 256, inner: int = 512) -> None:
      super().__init__()
      self.net = nn.ModuleList([
        nn.GELU(approximate="tanh"),
        nn.Identity(),
        nn.Linear(inner, dim, bias=False),
      ])
      self.net[0].proj = nn.Linear(dim, inner, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      hidden = self.net[0](self.net[0].proj(hidden_states))
      return self.net[2](hidden)

  class _AutoBlock(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.attn = nn.Module()
      for name in ("to_q", "to_k", "to_v"):
        setattr(self.attn, name, nn.Linear(256, 256, bias=False))
      self.attn.to_out = nn.Linear(256, 256, bias=False)
      self.ff = FeedForward()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      attn = self.attn.to_q(hidden_states) + self.attn.to_k(hidden_states) + self.attn.to_v(
        hidden_states)
      attn = self.attn.to_out(attn)
      return hidden_states + attn + self.ff(hidden_states)

  class _AutoModel(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.blocks = nn.ModuleList([_AutoBlock(), _AutoBlock()])
      self.proj_out = nn.Linear(256, 256, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      for block in self.blocks:
        hidden_states = block(hidden_states)
      return self.proj_out(hidden_states)

  def _all_linears(module: nn.Module) -> list[nn.Module]:
    return [
      sub for sub in module.modules() if isinstance(sub, (nn.Linear, NVFP4Linear, QW8A8Linear))
    ]

  torch.manual_seed(31)
  model = _AutoModel().cuda().to(torch.bfloat16).eval()
  inputs = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")

  def _calibrate(module=None, model=None):
    target = module if module is not None else model
    with torch.no_grad():
      target(inputs)

  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                            "policy": "observer",
                            "calibration_fn": _calibrate,
                          })
  quantize(model, config)
  result = model._auto_precision_result
  assert result["policy"] == "observer"
  assert result["high_quant_type"] == "float8_per_row"
  assert result["precision_plan"] == {}
  assert result["high_layers"]
  assert 0 < result["selected_params"] <= result["budget_params"]
  assert any(group["score"] is not None for group in result["groups"])
  selected_names = set(result["high_layers"])
  selected_groups = {group["name"] for group in result["groups"] if group["selected"]}
  expected_groups = {
    group["name"]
    for group in result["groups"] if set(group["layer_names"]) <= selected_names
  }
  assert selected_groups == expected_groups
  assert selected_groups
  high_layers = [layer for layer in _all_linears(model) if isinstance(layer, QW8A8Linear)]
  low_layers = [layer for layer in _all_linears(model) if isinstance(layer, NVFP4Linear)]
  assert high_layers and low_layers
  assert len(high_layers) == len(selected_names)
  assert set(model._fp8_quantized_layers) == selected_names
  assert len(model._fp4_quantized_layers) == len(_all_linears(model)) - len(selected_names)
  with torch.no_grad():
    output = model(inputs)
  assert torch.isfinite(output).all()
  assert not hasattr(model, "_fp8_fused_mlp_targets")

  torch.manual_seed(32)
  fixed_model = _AutoModel().cuda().to(torch.bfloat16).eval()
  fixed_config = QuantizeConfig(backend="cache_dit",
                                quant_type="nvfp4",
                                regional_quantize=False,
                                auto_precision={
                                  "high_quant_type": "float8_per_row",
                                  "budget_ratio": 0.5,
                                  "policy": "fixed_role",
                                })
  quantize(fixed_model, fixed_config)
  fixed_result = fixed_model._auto_precision_result
  assert fixed_result["policy"] == "fixed_role"
  assert fixed_result["precision_plan"] == {}
  selected = set(fixed_result["high_layers"])
  assert selected and all(name.startswith("blocks.1.") for name in selected)
  assert isinstance(fixed_model.blocks[1].attn.to_q, QW8A8Linear)
  assert isinstance(fixed_model.blocks[0].attn.to_q, NVFP4Linear)
  assert isinstance(fixed_model.proj_out, NVFP4Linear)

  torch.manual_seed(33)
  bf16_model = _AutoModel().cuda().to(torch.bfloat16).eval()
  bf16_config = QuantizeConfig(backend="cache_dit",
                               quant_type="nvfp4",
                               regional_quantize=False,
                               auto_precision={
                                 "high_quant_type": "bf16",
                                 "budget_ratio": 0.35,
                                 "policy": "fixed_role",
                               })
  quantize(bf16_model, bf16_config)
  bf16_result = bf16_model._auto_precision_result
  assert bf16_result["precision_plan"] == {}
  assert bf16_result["exclude_layers"] == list(bf16_config.exclude_layers or [])
  selected_excluded = set(bf16_result["high_layers"])
  named_modules = dict(bf16_model.named_modules())
  assert selected_excluded
  assert all(isinstance(named_modules[name], nn.Linear) for name in selected_excluded)
  with torch.no_grad():
    assert torch.isfinite(bf16_model(inputs)).all()
  remove_quantization_stats(bf16_model)
  assert not hasattr(bf16_model, "_auto_precision_result")
  assert not hasattr(bf16_model, "_auto_precision_plan")


class _AP2FakeQuantLinear(nn.Module):
  """CPU forward stand-in returned by patched native ``from_linear`` hooks."""

  def __init__(self, linear: nn.Linear, tag: str) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                               requires_grad=False))

  def forward(self, hidden_states: torch.Tensor, activation=None) -> torch.Tensor:
    del activation
    return torch.nn.functional.linear(hidden_states, self.weight, self.bias)


class _AP2FeedForward(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.net = nn.ModuleList([
      nn.GELU(approximate="tanh"),
      nn.Identity(),
      nn.Linear(dim * 2, dim),
    ])
    self.net[0].proj = nn.Linear(dim, dim * 2)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    hidden = self.net[0](self.net[0].proj(hidden))
    return self.net[2](hidden)


class _AP2Block(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.attn = nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
      setattr(self.attn, name, nn.Linear(dim, dim, bias=(name == "to_q")))
    self.ff = _AP2FeedForward(dim)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    attn = self.attn.to_out(attn)
    return hidden + attn + self.ff(hidden)


class _AP2Model(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.blocks = nn.ModuleList([_AP2Block(dim), _AP2Block(dim)])
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


class _AP2LinearSubclass(nn.Linear):
  pass


def _ap2_model(seed: int = 31, dim: int = 8):
  torch.manual_seed(seed)
  model = _AP2Model(dim).to(torch.bfloat16).eval()
  inputs = torch.randn(4, dim, dtype=torch.bfloat16)
  return model, inputs


def _ap2_install_cpu_native(monkeypatch: pytest.MonkeyPatch, *, fp4_hook=None, fp8_hook=None):
  from cache_dit.quantization import precision_plan
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  # `is_available` is faked, so cache v2's CUDA-graph guard must not touch a real device.
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
  fp4_calls: list[nn.Linear] = []
  fp8_calls: list[tuple[nn.Linear, str]] = []

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    fp4_calls.append(linear)
    if fp4_hook is not None:
      return fp4_hook(linear)
    return _AP2FakeQuantLinear(linear, "fp4")

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    fp8_calls.append((linear, mode))
    if fp8_hook is not None:
      return fp8_hook(linear, mode)
    return _AP2FakeQuantLinear(linear, "fp8:" + mode)

  monkeypatch.setattr(NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(fp8_linear_mod.QW8A8Linear, "from_linear", _fp8)
  return fp4_calls, fp8_calls


def _ap2_tensor_bytes(tensor: torch.Tensor) -> bytes:
  flat = tensor.detach().cpu().contiguous().reshape(-1)
  return flat.view(torch.uint8).numpy().tobytes()


def _ap2_is_managed_root_meta(key: str) -> bool:
  return key in {
    "_is_quantized",
    "_quantize_config",
    "_quantize_type",
    "_exclude_layers",
    "_auto_precision_result",
  } or key.startswith(("_fp8_", "_fp4_", "_fused_", "fused_", "_auto_precision_"))


def _ap2_capture(model: nn.Module) -> dict:
  modules = dict(model.named_modules())

  def _hook_keys(sub: nn.Module) -> dict[str, tuple]:
    result = {}
    for attr in ("_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_forward_hooks",
                 "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                 "_backward_pre_hooks", "_backward_hooks", "_full_backward_hooks",
                 "_state_dict_hooks", "_state_dict_pre_hooks", "_load_state_dict_pre_hooks",
                 "_load_state_dict_post_hooks"):
      hook_dict = getattr(sub, attr, None)
      if isinstance(hook_dict, dict):
        result[attr] = tuple(hook_dict.keys())
    return result

  state = {}
  for name, tensor in model.state_dict().items():
    if isinstance(tensor, torch.Tensor):
      state[name] = (tuple(tensor.shape), str(tensor.dtype), str(tensor.device),
                     _ap2_tensor_bytes(tensor))
    else:
      state[name] = repr(tensor)
  return {
    "state": state,
    "types": {
      name: type(sub).__name__
      for name, sub in modules.items()
    },
    "training": {
      name: bool(sub.training)
      for name, sub in modules.items()
    },
    "requires_grad": {
      name: bool(param.requires_grad)
      for name, param in model.named_parameters()
    },
    "hooks": {
      name: _hook_keys(sub)
      for name, sub in modules.items()
    },
    "registry": {
      name: tuple(getattr(getattr(sub, "_cache_dit_hook", None), "_hook_order", ()))
      for name, sub in modules.items()
    },
    "instance_forward": {
      name: "forward" in sub.__dict__
      for name, sub in modules.items()
    },
    "meta": {
      key: repr(value)
      for key, value in model.__dict__.items() if _ap2_is_managed_root_meta(key)
    },
  }


def _ap2_assert_unchanged(model: nn.Module, snapshot: dict, inputs: torch.Tensor,
                          expected_output: torch.Tensor) -> None:
  after = _ap2_capture(model)
  assert after == snapshot
  with torch.no_grad():
    actual = model(inputs)
  assert torch.equal(actual, expected_output)


def _ap2_observer_config(calibration_fn,
                         *,
                         high: str = "float8_per_row",
                         budget: float = 0.5,
                         fp4_fused_mlp: bool = False,
                         aggregation: str | None = None,
                         allocator: str | None = None):
  auto_precision = {
    "high_quant_type": high,
    "budget_ratio": budget,
    "policy": "observer",
    "calibration_fn": calibration_fn,
  }
  if aggregation is not None:
    auto_precision["score_aggregation"] = aggregation
  if allocator is not None:
    auto_precision["allocator"] = allocator
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        fp4_fused_mlp=fp4_fused_mlp,
                        auto_precision=auto_precision)


def _ap2_fixed_config(*,
                      high: str = "float8_per_row",
                      budget: float = 0.5,
                      fp4_fused_mlp: bool = False,
                      budget_scope: str | None = None):
  auto_precision = {
    "high_quant_type": high,
    "budget_ratio": budget,
    "policy": "fixed_role",
  }
  if budget_scope is not None:
    auto_precision["budget_scope"] = budget_scope
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        fp4_fused_mlp=fp4_fused_mlp,
                        auto_precision=auto_precision)


def _ap2_calibrate(module, inputs):
  with torch.no_grad():
    module(inputs)


def test_auto_precision_callback_forms_are_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  seen_phase: list[tuple[object, bool]] = []

  def _run(factory, seed: int) -> None:
    model, inputs = _ap2_model(seed=seed)
    quantize(model, _ap2_observer_config(factory(model, inputs)))
    assert hasattr(model, "_auto_precision_result")
    assert model._auto_precision_result["groups"]

  _run(
    lambda model, inputs:
    (lambda module=None, model=None: _ap2_calibrate(module
                                                    if module is not None else model, inputs)), 41)
  _run(lambda model, inputs: (lambda module: _ap2_calibrate(module, inputs)), 41)
  _run(lambda model, inputs: (lambda model: _ap2_calibrate(model, inputs)), 41)
  _run(lambda model, inputs: (lambda **kwargs: _ap2_calibrate(kwargs["module"], inputs)), 41)

  def _optional_phase(module=None, model=None, phase="default", **kwargs):
    seen_phase.append((phase, "phase" in kwargs))
    _ap2_calibrate(module if module is not None else model, inputs)

  model, inputs = _ap2_model(seed=42)
  quantize(model, _ap2_observer_config(_optional_phase))
  assert seen_phase == [("default", False)]

  model, inputs = _ap2_model(seed=43)
  quantize(model, _ap2_observer_config(lambda: _ap2_calibrate(model, inputs)))
  assert hasattr(model, "_auto_precision_result")


def test_auto_precision_callback_preflight_and_positional_lambda(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization import auto_precision

  model, inputs = _ap2_model(seed=44)
  original_collect = auto_precision.collect_auto_meta

  def _forbid_collect(*_args, **_kwargs):
    raise AssertionError("collect_auto_meta must not run before callback preflight")

  monkeypatch.setattr(auto_precision, "collect_auto_meta", _forbid_collect)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()

  def _bad_extra(module=None, model=None, *, extra):
    del module, model, extra

  def _bad_phase(module=None, model=None, *, phase):
    del module, model, phase

  for bad in (_bad_extra, _bad_phase):
    with pytest.raises(TypeError, match="unsupported required parameter|never pass phase") as exc:
      quantize(model, _ap2_observer_config(bad))
    assert "extra" in str(exc.value) or "phase" in str(exc.value)
    _ap2_assert_unchanged(model, snapshot, inputs, expected)
  monkeypatch.setattr(auto_precision, "collect_auto_meta", original_collect)

  model, inputs = _ap2_model(seed=45)
  quantize(model, _ap2_observer_config(lambda m: _ap2_calibrate(m, inputs)))
  assert hasattr(model, "_auto_precision_result")


def test_auto_precision_fixed_role_ignores_calibration_fn(monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=47)

  def _ignored(module, model, extra):
    raise AssertionError("fixed_role must ignore calibration_fn")

  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                            "calibration_fn": _ignored,
                          })
  quantize(model, config)
  assert model._auto_precision_result["policy"] == "fixed_role"


def test_auto_precision_live_surface_preflight_rejects_before_mutation(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  # A pending cache v2 installer is the one suspendable live surface; it is covered positively by
  # `test_auto_precision_pending_cache_v2_observer_is_allowed_and_suspends_installer`.
  states = ("cache_v1", "cache_v2_installed", "compiled", "offload")
  for index, state in enumerate(states):
    model, inputs = _ap2_model(seed=50 + index)
    if state == "cache_v1":
      model._is_cached = True
    elif state == "cache_v2_installed":
      model._cache_dit_v2_installer = type("_Installer", (), {"installed": True})()
    elif state == "compiled":
      model.__dict__["_orig_mod"] = object()
    else:
      model.__dict__["_cache_dit_layerwise_offload_handles"] = [object()]
    snapshot = _ap2_capture(model)
    with torch.no_grad():
      expected = model(inputs).clone()
    config = _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs))
    with pytest.raises(RuntimeError, match="fixed_role") as exc:
      quantize(model, config)
    assert "replay" in str(exc.value) and "enable_cache" in str(exc.value)
    _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_tp_packed_layout_attrs_allowed_and_rollback(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Diffusers TP block-split hints pass preflight, survive rollback, and do not loosen other
  attrs."""
  _ap2_install_cpu_native(monkeypatch)

  accepted, inputs = _ap2_model(seed=71)
  accepted.blocks[0].attn.to_out._tp_packed_row_blocks = [4, 4]
  accepted.blocks[1].attn.to_out._tp_packed_col_blocks = [4, 4]
  quantize(accepted, _ap2_fixed_config())
  assert accepted._auto_precision_result["policy"] == "fixed_role"

  rolled_back, inputs = _ap2_model(seed=72)
  rolled_back.blocks[0].attn.to_out._tp_packed_row_blocks = [4, 4]
  rolled_back.blocks[1].attn.to_out._tp_packed_col_blocks = [4, 4]
  original_row_hint = rolled_back.blocks[0].attn.to_out._tp_packed_row_blocks
  snapshot = _ap2_capture(rolled_back)
  with torch.no_grad():
    expected = rolled_back(inputs).clone()

  def failing(module=None, model=None):
    target = module if module is not None else model
    _ap2_calibrate(target, inputs)
    raise RuntimeError("injected calibration abort")

  with pytest.raises(RuntimeError, match="injected calibration abort"):
    quantize(rolled_back, _ap2_observer_config(failing))
  _ap2_assert_unchanged(rolled_back, snapshot, inputs, expected)
  assert type(rolled_back.blocks[0].attn.to_out) is nn.Linear
  assert rolled_back.blocks[0].attn.to_out._tp_packed_row_blocks == [4, 4]
  assert rolled_back.blocks[0].attn.to_out._tp_packed_row_blocks is not original_row_hint
  assert rolled_back.blocks[1].attn.to_out._tp_packed_col_blocks == [4, 4]

  rejected, inputs = _ap2_model(seed=73)
  rejected.blocks[0].attn.to_out._tp_unknown_layout = [4, 4]
  snapshot = _ap2_capture(rejected)
  with torch.no_grad():
    expected = rejected(inputs).clone()
  with pytest.raises(ValueError, match="extra instance state"):
    quantize(rejected, _ap2_fixed_config())
  _ap2_assert_unchanged(rejected, snapshot, inputs, expected)


def test_auto_precision_gradient_releases_source_refs_after_checks(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Phase version/digest checks still see refs, but dead refs are freed before next
  phase/backward."""
  from cache_dit.quantization.auto_precision_gradient import GradientCalibrationError
  from cache_dit.quantization.auto_precision_gradient import _PhaseCapture

  class _FakeLowLinear(nn.Module):

    def __init__(self, linear: nn.Linear) -> None:
      super().__init__()
      w = linear.weight.detach().to(torch.float32)
      self.in_features = int(w.shape[1])
      self.out_features = int(w.shape[0])
      self._weight = w.to(torch.bfloat16)
      self.qweight = w.round().to(torch.int8).contiguous()
      self.wscales = torch.ones((self.out_features, 1), dtype=torch.float32)
      self.wglobal_scales = torch.ones((1, ), dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return torch.nn.functional.linear(x.to(self._weight.dtype), self._weight, None) * 1.05

  class _TinyModel(nn.Module):

    def __init__(self, dim: int = 16) -> None:
      super().__init__()
      self.l1 = nn.Linear(dim, dim)
      self.l2 = nn.Linear(dim, dim)
      self.l3 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return self.l3(torch.relu(self.l2(torch.relu(self.l1(x)))))

  _ap2_install_cpu_native(monkeypatch, fp4_hook=_FakeLowLinear)
  model = _TinyModel().to(torch.bfloat16).eval()
  x = torch.randn(4, 16, dtype=torch.bfloat16)

  check_calls: list[tuple[str, int, int]] = []
  orig_check = _PhaseCapture.check_versions
  grad_captures: list = []

  def spy_check(self):
    check_calls.append((self.phase, len(self.source_refs), len(self.replayed_refs)))
    if self.phase == "reference_grad" and self not in grad_captures:
      grad_captures.append(self)
    return orig_check(self)

  monkeypatch.setattr(_PhaseCapture, "check_versions", spy_check)
  orig_backward = torch.autograd.backward
  backward_refs: list[tuple[int, int]] = []

  def spy_backward(*args, **kwargs):
    assert grad_captures
    cap = grad_captures[-1]
    backward_refs.append((len(cap.source_refs), len(cap.replayed_refs)))
    return orig_backward(*args, **kwargs)

  monkeypatch.setattr(torch.autograd, "backward", spy_backward)

  output_refs: dict[str, list] = {"reference": [], "quantized": [], "reference_grad": []}
  alive_prior_at_grad_start: list[int] = []
  linear_names = ("l1", "l2", "l3")

  def calibration_fn(module=None, phase=None):
    refs = output_refs[phase]
    handles = [
      model.get_submodule(name).register_forward_hook(
        lambda _m, _i, out, _refs=refs: _refs.append(weakref.ref(out))) for name in linear_names
    ]
    if phase == "reference_grad":
      alive_prior_at_grad_start.append(
        sum(r() is not None for r in output_refs["reference"] + output_refs["quantized"]))
    try:
      return module(x)
    finally:
      for handle in handles:
        handle.remove()

  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "policy": "gradient",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                            "calibration_fn": calibration_fn,
                            "gradient_steps": 1,
                          })
  quantize(model, config)
  assert model._auto_precision_result["policy"] == "gradient"
  assert len(output_refs["reference"]) == 3 and len(output_refs["quantized"]) == 3
  assert alive_prior_at_grad_start == [0]
  assert backward_refs == [(0, 0)]
  # Intentionally locks the current 2-check structure for reference_grad (phase end + pre-backward).
  grad_checks = [(s, r) for phase, s, r in check_calls if phase == "reference_grad"]
  assert len(grad_checks) == 2 and all(s > 0 for s, _r in grad_checks)
  assert grad_checks[0][1] > 0 and grad_checks[1][1] == 0
  for phase in ("reference", "quantized"):
    refs = [(s, r) for p, s, r in check_calls if p == phase]
    assert len(refs) == 1 and refs[0][0] > 0

  # In-place mutation of a source input during a phase is still rejected at check time.
  dirty = _TinyModel().to(torch.bfloat16).eval()
  dirty_inputs = x.clone()
  snapshot = _ap2_capture(dirty)
  with torch.no_grad():
    expected = dirty(dirty_inputs).clone()

  def mutating_calibration(module=None, phase=None):
    out = module(dirty_inputs)
    dirty_inputs.mul_(1.0)
    return out

  dirty_config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    auto_precision={
      "policy": "gradient",
      "high_quant_type": "float8_per_row",
      "budget_ratio": 0.5,
      "calibration_fn": mutating_calibration,
      "gradient_steps": 1,
    },
  )
  with pytest.raises(GradientCalibrationError, match="in-place mutation"):
    quantize(dirty, dirty_config)
  _ap2_assert_unchanged(dirty, snapshot, dirty_inputs, expected)


class _PendingV2Installer:
  """Duck-typed pending cache v2 installer for live-calibration preflight tests."""

  def __init__(self, transformer=None, *, installed: bool = False, released: bool = False):
    self.transformer = transformer
    self.installed = installed
    self.released = released
    self.suspensions = 0
    self.suspended = False

  @contextlib.contextmanager
  def suspend_calibration(self):
    self.suspensions += 1
    self.suspended = True
    try:
      yield self
    finally:
      self.suspended = False


def test_auto_precision_pending_cache_v2_observer_is_allowed_and_suspends_installer(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=52)
  installer = _PendingV2Installer(model)
  model._cache_dit_v2_installer = installer
  model._cache_dit_cache_mode = "v2"
  model._is_cached = True
  seen: list[tuple[bool, bool, bool]] = []

  def _calibrate(module=None, model=None):
    target = module if module is not None else model
    seen.append((installer.suspended, installer.installed, installer.released))
    with torch.no_grad():
      target(inputs)

  quantize(model, _ap2_observer_config(_calibrate))
  assert seen == [(True, False, False)]
  assert installer.suspensions == 1
  assert installer.suspended is False
  assert installer.installed is False
  assert model._cache_dit_v2_installer is installer
  assert model._cache_dit_cache_mode == "v2" and model._is_cached is True
  assert model._auto_precision_result["policy"] == "observer"
  with torch.no_grad():
    assert torch.isfinite(model(inputs)).all()


def test_auto_precision_collect_pending_v2_installers_dedupes_in_registration_order() -> None:
  from cache_dit.quantization import auto_precision

  model, _ = _ap2_model(seed=53)
  first = _PendingV2Installer(model)
  second = _PendingV2Installer(model)
  model._cache_dit_v2_installer = first
  model.blocks[0].attn.to_q._cache_dit_v2_installer = first
  model.blocks[1]._cache_dit_v2_installer_ref = weakref.ref(second)
  model.proj_out._cache_dit_v2_installer = second
  model.blocks[1].attn.to_v.__dict__["_cache_dit_v2_installer_ref"] = lambda: None
  assert auto_precision.collect_pending_v2_installers(model) == [first, second]

  installed = _PendingV2Installer(model, installed=True)
  released = _PendingV2Installer(model, released=True)
  model.blocks[0].attn.to_k._cache_dit_v2_installer = installed
  model.blocks[0].attn.to_v._cache_dit_v2_installer = released
  assert auto_precision.collect_pending_v2_installers(model) == [first, second]


def test_auto_precision_assert_calibration_allowed_pending_and_rejections() -> None:
  from cache_dit.quantization import auto_precision

  model, _ = _ap2_model(seed=54)
  pending = _PendingV2Installer(model)
  model._cache_dit_v2_installer = pending
  model._cache_dit_cache_mode = "v2"
  model._is_cached = True
  assert auto_precision.assert_calibration_allowed(model, "observer",
                                                   allow_pending_v2=True) == [pending]
  with pytest.raises(RuntimeError, match="cache v2 installer is pending") as exc:
    auto_precision.assert_calibration_allowed(model, "observer", allow_pending_v2=False)
  assert "fixed_role" in str(exc.value) and "replay" in str(exc.value)
  assert "enable_cache" in str(exc.value)

  rejections = (
    ("cache v2 installer is installed", lambda target: setattr(
      target, "_cache_dit_v2_installer", _PendingV2Installer(target, installed=True))),
    ("cache v2 installer is released", lambda target: setattr(
      target, "_cache_dit_v2_installer", _PendingV2Installer(target, released=True))),
    ("cache v2 is installed", lambda target: setattr(target, "_cache_dit_v2_installed", True)),
    ("cache v2 instrumentation is live",
     lambda target: setattr(target, "_cache_dit_instrumentation", object())),
    ("cache v2 mode is installed", lambda target: setattr(target, "_cache_dit_cache_mode", "v2")),
    ("cache v1 is live", lambda target: setattr(target, "_is_cached", True)),
    ("cache v1 is live", lambda target: setattr(target, "_cache_dit_cached_forward", object())),
    ("cache v1 is live", lambda target: setattr(target, "_original_forward", object())),
    ("layerwise offload is live",
     lambda target: setattr(target, "_cache_dit_layerwise_offload_handles", [object()])),
    ("accelerate/offload hook is live",
     lambda target: setattr(target, "_hf_hook", SimpleNamespace(pre_forward=lambda: None))),
  )
  for index, (reason, mutate) in enumerate(rejections):
    broken, _ = _ap2_model(seed=60 + index)
    mutate(broken)
    with pytest.raises(RuntimeError, match=reason) as exc:
      auto_precision.assert_calibration_allowed(broken, "observer", allow_pending_v2=True)
    assert "fixed_role" in str(exc.value) and "replay" in str(exc.value)
    assert "enable_cache" in str(exc.value)


@pytest.mark.parametrize(
  "kind", ["orig_mod", "compiled_call_impl", "dynamo_ctx", "is_torch_compile", "instance_forward"])
def test_auto_precision_compiled_forms_stay_rejected_for_live_calibration(kind: str) -> None:
  from cache_dit.quantization import auto_precision

  model, _ = _ap2_model(seed=70)
  if kind == "orig_mod":
    model.__dict__["_orig_mod"] = object()
  elif kind == "compiled_call_impl":
    model.__dict__["_compiled_call_impl"] = object()
  elif kind == "dynamo_ctx":
    model.__dict__["dynamo_ctx"] = object()
  elif kind == "is_torch_compile":
    model._is_torch_compile = True
  else:
    model.__dict__["forward"] = torch.compile(model.forward)
  with pytest.raises(RuntimeError, match="compiled") as exc:
    auto_precision.assert_calibration_allowed(model, "observer", allow_pending_v2=True)
  assert "fixed_role" in str(exc.value) and "replay" in str(exc.value)


def test_auto_precision_pending_cache_v2_calibration_failure_restores_state(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=57)
  installer = _PendingV2Installer(model)
  model._cache_dit_v2_installer = installer
  model._cache_dit_cache_mode = "v2"
  model._is_cached = True
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()

  def _calibrate_then_raise(module=None, model=None):
    with torch.no_grad():
      (module if module is not None else model)(inputs)
    assert installer.suspended is True
    raise RuntimeError("calibration boom")

  with pytest.raises(RuntimeError, match="calibration boom"):
    quantize(model, _ap2_observer_config(_calibrate_then_raise))
  assert installer.suspensions == 1
  assert installer.suspended is False
  assert installer.installed is False
  assert model._cache_dit_v2_installer is installer
  assert model._cache_dit_cache_mode == "v2" and model._is_cached is True
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_suspends_every_pending_cache_v2_installer(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=58)
  root_installer = _PendingV2Installer(model)
  block_installer = _PendingV2Installer(model.blocks[0])
  model._cache_dit_v2_installer = root_installer
  model.blocks[0]._cache_dit_v2_installer = block_installer
  model._cache_dit_cache_mode = "v2"
  model._is_cached = True
  seen: list[tuple[bool, bool]] = []

  def _calibrate(module=None, model=None):
    seen.append((root_installer.suspended, block_installer.suspended))
    with torch.no_grad():
      (module if module is not None else model)(inputs)

  quantize(model, _ap2_observer_config(_calibrate))
  assert seen == [(True, True)]
  assert root_installer.suspensions == 1
  assert block_installer.suspensions == 1
  assert root_installer.suspended is False and block_installer.suspended is False
  assert model._cache_dit_v2_installer is root_installer
  assert model.blocks[0]._cache_dit_v2_installer is block_installer


def test_auto_precision_installed_submodule_installer_is_not_shadowed_by_a_pending_root(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization import auto_precision

  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=59)
  pending_root = _PendingV2Installer(model)
  installed_child = _PendingV2Installer(model.blocks[0], installed=True)
  model._cache_dit_v2_installer = pending_root
  model.blocks[0]._cache_dit_v2_installer = installed_child
  model._cache_dit_cache_mode = "v2"
  model._is_cached = True
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  assert auto_precision.collect_pending_v2_installers(model) == [pending_root]
  with pytest.raises(RuntimeError, match="cache v2 installer is installed at 'blocks.0'") as exc:
    auto_precision.assert_calibration_allowed(model, "observer", allow_pending_v2=True)
  assert "fixed_role" in str(exc.value) and "replay" in str(exc.value)
  with pytest.raises(RuntimeError, match="cache v2 installer is installed at 'blocks.0'"):
    quantize(model,
             _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_pending_installer_without_suspend_calibration_is_rejected(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=61)
  model._cache_dit_v2_installer = SimpleNamespace(installed=False, released=False)
  model._cache_dit_cache_mode = "v2"
  model._is_cached = True
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with pytest.raises(RuntimeError, match="without a callable suspend_calibration") as exc:
    quantize(model,
             _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
  assert "BlockDispatchInstaller" in str(exc.value)
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_fused_surface_fail_closed_all_policies(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  states = ("hook", "cache_v1", "cache_v2_pending", "cache_v2_installed", "compiled", "offload")
  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook

  for index, state in enumerate(states):
    model, inputs = _ap2_model(seed=60 + index)
    if state == "hook":
      HookRegistry.check_if_exists_or_initialize(model.blocks[0].attn.to_q).register_hook(
        ModelHook(), "ap2_hook")
    elif state == "cache_v1":
      model._is_cached = True
    elif state == "cache_v2_pending":
      model._cache_dit_v2_installer = type("_Installer", (), {"installed": False})()
    elif state == "cache_v2_installed":
      model._cache_dit_v2_installer = type("_Installer", (), {"installed": True})()
    elif state == "compiled":
      model.__dict__["_orig_mod"] = object()
    else:
      model.__dict__["_cache_dit_layerwise_offload_handles"] = [object()]
    snapshot = _ap2_capture(model)
    with torch.no_grad():
      expected = model(inputs).clone()
    with pytest.raises(RuntimeError, match="fused MLP"):
      quantize(model, _ap2_fixed_config(high="bf16", fp4_fused_mlp=True))
    _ap2_assert_unchanged(model, snapshot, inputs, expected)
    with pytest.raises(RuntimeError, match="fused MLP"):
      quantize(
        model,
        _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs),
                             fp4_fused_mlp=True))
    _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_rejects_unrebuildable_layers_before_mutation(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  import types

  cases = ("custom_linear", "lora_attr", "external_forward", "buffer", "extra_param", "extra_state",
           "aliased")
  for index, case in enumerate(cases):
    model, inputs = _ap2_model(seed=70 + index)
    if case == "custom_linear":
      model.blocks[0].attn.to_out = _AP2LinearSubclass(8, 8, bias=False)
      model.blocks[0].attn.to_out = model.blocks[0].attn.to_out.to(torch.bfloat16)
    elif case == "lora_attr":
      model.blocks[0].attn.to_out.lora_A = nn.Parameter(torch.zeros(2, 8, dtype=torch.bfloat16))
    elif case == "buffer":
      model.blocks[0].attn.to_out.register_buffer("scale", torch.ones(8, dtype=torch.bfloat16))
    elif case == "extra_param":
      model.blocks[0].attn.to_out.register_parameter(
        "scale", nn.Parameter(torch.ones(8, dtype=torch.bfloat16)))
    elif case == "extra_state":
      model.blocks[0].attn.to_out.custom_state = {"scale": 1}
    elif case == "aliased":
      model.blocks[0].attn.to_k = model.blocks[0].attn.to_q
    else:
      linear = model.blocks[0].attn.to_out
      linear.forward = types.MethodType(
        lambda self, hidden: torch.nn.functional.linear(hidden, self.weight, self.bias), linear)
    snapshot = _ap2_capture(model)
    with torch.no_grad():
      expected = model(inputs).clone()
    with pytest.raises(
        ValueError,
        match=("custom Linear|LoRA|external instance forward|child modules|registered buffers|"
               "extra parameters|extra instance state|aliased")):
      quantize(model,
               _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
    _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_low_pass_failure_rolls_back_full_state(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook

  calls = {"n": 0}

  def _fail_second(linear):
    calls["n"] += 1
    if calls["n"] == 2:
      raise RuntimeError("low pass boom")
    return _AP2FakeQuantLinear(linear, "fp4")

  _ap2_install_cpu_native(monkeypatch, fp4_hook=_fail_second)
  model, inputs = _ap2_model(seed=80)
  model.train()
  target = model.blocks[0].attn.to_q
  target.eval()
  target.weight.requires_grad_(False)
  target.bias = nn.Parameter(torch.randn_like(target.bias), requires_grad=False)
  model.blocks[1].ff.eval()
  model._fp4_quantized_layers = ("pre-existing", )
  forward_hook_calls: list[str] = []
  backward_hook_calls: list[str] = []
  target.register_forward_hook(lambda *_args: forward_hook_calls.append("fwd"))
  target.register_full_backward_hook(lambda *_args: backward_hook_calls.append("bwd"))
  registry_events: list[str] = []

  class _Hook(ModelHook):

    def pre_forward(self, module, *args, **kwargs):
      registry_events.append("pre")
      return args, kwargs

    def post_forward(self, module, output):
      registry_events.append("post")
      return output

  HookRegistry.check_if_exists_or_initialize(model.blocks[0].attn.to_k).register_hook(
    _Hook(), "ap2_hook")
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with pytest.raises(RuntimeError, match="low pass boom"):
    quantize(model,
             _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)
  restored = model.blocks[0].attn.to_q
  assert restored.training is False
  assert restored.weight.requires_grad is False
  assert restored.bias.dtype == torch.bfloat16 and restored.bias.requires_grad is False
  assert tuple(model.blocks[0].attn.to_k._cache_dit_hook._hook_order) == ("ap2_hook", )
  registry_events.clear()
  with torch.no_grad():
    model(inputs)
  assert "pre" in registry_events and "post" in registry_events
  assert forward_hook_calls


def test_auto_precision_calibration_failure_rolls_back_full_state(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=81)
  model._fp4_quantized_layers = ("pre-existing", )
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()

  def _calibrate_then_raise(module=None, model=None):
    with torch.no_grad():
      (module if module is not None else model)(inputs)
    raise RuntimeError("calibration boom")

  with pytest.raises(RuntimeError, match="calibration boom"):
    quantize(model, _ap2_observer_config(_calibrate_then_raise))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_low_and_high_set_mismatch_roll_back(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization import auto_precision

  original_run_group = auto_precision.run_group

  def _drop_low(module, config, quant_type, names):
    requested = list(names)
    if quant_type == "nvfp4":
      requested = requested[:-1]
    return original_run_group(module, config, quant_type, requested)

  model, inputs = _ap2_model(seed=82)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with monkeypatch.context() as patch:
    patch.setattr(auto_precision, "run_group", _drop_low)
    with pytest.raises(RuntimeError, match="low pass|do not match|Rolling back"):
      quantize(model,
               _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)

  def _drop_high(module, config, quant_type, names):
    requested = list(names)
    if quant_type == "float8_per_row":
      requested = requested[:-1]
    return original_run_group(module, config, quant_type, requested)

  model, inputs = _ap2_model(seed=83)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with monkeypatch.context() as patch:
    patch.setattr(auto_precision, "run_group", _drop_high)
    with pytest.raises(RuntimeError, match="high pass|do not match|Rolling back"):
      quantize(
        model,
        _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs),
                             budget=0.8))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_high_pass_failure_rolls_back_full_state(
    monkeypatch: pytest.MonkeyPatch) -> None:
  calls = {"n": 0}

  def _fail_high(linear, mode):
    del mode
    calls["n"] += 1
    if calls["n"] == 2:
      raise RuntimeError("high pass boom")
    return _AP2FakeQuantLinear(linear, "fp8")

  _ap2_install_cpu_native(monkeypatch, fp8_hook=_fail_high)
  model, inputs = _ap2_model(seed=84)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with pytest.raises(RuntimeError, match="high pass boom"):
    quantize(
      model,
      _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs),
                           budget=0.8))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_fused_pass_failure_rolls_back(monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  import types

  from cache_dit.quantization import auto_precision, precision_plan

  def _bad_apply(module, config):
    del config
    module._fp4_fused_mlp_targets = {"bad": 1}
    block = module.blocks[0]
    block.forward = types.MethodType(lambda self, hidden: hidden, block)
    block._fp4_original_forward = block.forward
    raise RuntimeError("fused pass boom")

  model, inputs = _ap2_model(seed=85)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with monkeypatch.context() as patch:
    patch.setattr(precision_plan, "apply_fused_passes", _bad_apply)
    patch.setattr(auto_precision, "apply_fused_passes", _bad_apply)
    with pytest.raises(RuntimeError, match="fused pass boom"):
      quantize(model, _ap2_fixed_config(high="bf16", fp4_fused_mlp=True))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)

  model, inputs = _ap2_model(seed=86)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with pytest.raises(ValueError, match="fp4_fused_mlp=True found no supported"):
    quantize(model, _ap2_fixed_config(high="bf16", fp4_fused_mlp=True))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_native_tp_fixed_role_rollback_and_success(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import torch.distributed as dist

  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    RowParallelLinear,
    TPGroupRuntime,
  )

  def _fail_fp8(linear, mode):
    del linear, mode
    raise RuntimeError("tp high boom")

  _ap2_install_cpu_native(monkeypatch, fp8_hook=_fail_fp8)
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  monkeypatch.setattr(dist, "is_initialized", lambda: False)

  def _build():
    from types import SimpleNamespace

    runtime = TPGroupRuntime(SimpleNamespace(group_name="tp"))
    col_inner = nn.Linear(8, 8, bias=True, dtype=torch.bfloat16)
    col = ColumnParallelLinear(
      col_inner, runtime, LinearShardSpec(mode="colwise", full_in_features=8, full_out_features=8),
      ActivationLayout())
    row_inner = nn.Linear(6, 5, bias=False, dtype=torch.bfloat16)
    row = RowParallelLinear(row_inner,
                            runtime,
                            LinearShardSpec(mode="rowwise",
                                            full_in_features=12,
                                            full_out_features=5),
                            ActivationLayout("replicate", "replicate"),
                            bias=nn.Parameter(torch.ones(5, dtype=torch.bfloat16)))
    model = nn.Module()
    model.col = col
    model.row = row
    model.proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    model._cache_dit_tp_runtime = runtime

    def _forward(hidden):
      return model.proj(model.col(hidden))

    model.forward = _forward
    col_inner.weight.requires_grad_(False)
    col.eval()
    col_inner.train()
    col_inner.weight.requires_grad_(False)
    col_inner.register_forward_hook(lambda *_args: None)
    HookRegistry.check_if_exists_or_initialize(col_inner).register_hook(ModelHook(), "tp_hook")
    return model, runtime, col, row

  model, runtime, col, row = _build()
  snapshot = _ap2_capture(model)
  inputs = torch.randn(4, 8, dtype=torch.bfloat16)
  with torch.no_grad():
    expected = model(inputs).clone()
  config = _ap2_fixed_config(high="float8_per_row", budget=0.5)
  with pytest.raises(RuntimeError, match="tp high boom"):
    quantize(model, config)
  assert model.col is col and model.row is row
  assert model.col.runtime is runtime and model.row.runtime is runtime
  assert model.col.layout == ActivationLayout()
  assert model.row.shard_spec == LinearShardSpec(mode="rowwise",
                                                 full_in_features=12,
                                                 full_out_features=5)
  assert type(model.col.linear) is nn.Linear and type(model.row.linear) is nn.Linear
  assert tuple(model.col.linear._cache_dit_hook._hook_order) == ("tp_hook", )
  assert model.col.linear.training is True and model.col.training is False
  assert model.col.linear.weight.requires_grad is False
  _ap2_assert_unchanged(model, snapshot, inputs, expected)

  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  monkeypatch.setattr(
    fp8_linear_mod.QW8A8Linear, "from_linear",
    classmethod(lambda cls, linear, mode, *, quantize_device=None: _AP2FakeQuantLinear(
      linear, "fp8:" + mode)))
  quantize(model, config)
  assert model._auto_precision_result["precision_plan"] == {}
  assert model._auto_precision_result["high_layers"] == {"col": "float8_per_row"}
  assert model.col is col and model.row is row
  assert model.col.runtime is runtime and model.row.runtime is runtime
  assert isinstance(model.row.linear, _AP2FakeQuantLinear)
  assert isinstance(model.col.linear, _AP2FakeQuantLinear)
  assert isinstance(model.proj, _AP2FakeQuantLinear)


def test_auto_precision_native_tp_observer_and_legacy_spec_fail_closed(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    TPGroupRuntime,
  )

  _ap2_install_cpu_native(monkeypatch)
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  monkeypatch.setattr(dist, "is_initialized", lambda: False)
  from types import SimpleNamespace

  runtime = TPGroupRuntime(SimpleNamespace(group_name="tp"))
  model = nn.Module()
  model.col = ColumnParallelLinear(
    nn.Linear(8, 8, dtype=torch.bfloat16), runtime,
    LinearShardSpec(mode="colwise", full_in_features=8, full_out_features=8), ActivationLayout())
  model.forward = lambda hidden: model.col(hidden)
  inputs = torch.randn(4, 8, dtype=torch.bfloat16)
  quantize(model,
           _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
  result = model._auto_precision_result
  assert result["policy"] == "observer"
  assert result["distributed"]["tp_mode"] == "native"
  assert result["distributed"]["parallel_mode"] == "tp"
  plan = model._auto_precision_plan
  assert plan["layer_metadata"]["col"]["shard_mode"] == "colwise"
  assert plan["layer_metadata"]["col"]["tp_size"] == 2
  assert isinstance(model.col, ColumnParallelLinear)
  assert isinstance(model.col.linear, _AP2FakeQuantLinear)
  assert [group["statistics"] for group in result["groups"]] == ["additive"]
  with torch.no_grad():
    assert torch.isfinite(model(inputs)).all()

  legacy, legacy_inputs = _ap2_model(seed=87)
  legacy.blocks[0].attn.to_q._cache_dit_tp_spec = SimpleNamespace(tp_size=2, mode="col")
  legacy_snapshot = _ap2_capture(legacy)
  with torch.no_grad():
    legacy_expected = legacy(legacy_inputs).clone()
  with pytest.raises(NotImplementedError, match="legacy DTensor TP shard metadata"):
    quantize(legacy, _ap2_fixed_config(high="bf16", budget=0.5))
  _ap2_assert_unchanged(legacy, legacy_snapshot, legacy_inputs, legacy_expected)

  overlap_model, overlap_inputs = _ap2_model(seed=88)
  sessions = [object()]
  overlap_model._cache_dit_tp_overlap_sessions = sessions
  overlap_snapshot = _ap2_capture(overlap_model)
  with torch.no_grad():
    overlap_expected = overlap_model(overlap_inputs).clone()
  with pytest.raises(NotImplementedError, match="TP overlap"):
    quantize(overlap_model, _ap2_fixed_config(high="bf16", budget=0.5))
  assert overlap_model._cache_dit_tp_overlap_sessions is sessions
  _ap2_assert_unchanged(overlap_model, overlap_snapshot, overlap_inputs, overlap_expected)


def test_auto_precision_non_bf16_recorded_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization import precision_plan

  monkeypatch.setattr(precision_plan, "layer_support_reason", lambda _child, _inner, _qtype: None)
  model, inputs = _ap2_model(seed=89)
  fp32_layer = nn.Linear(8, 8, bias=False)
  model.blocks[1].attn.to_out = fp32_layer
  config = _ap2_fixed_config(high="bf16", budget=0.5)
  metas = precision_plan.collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  assert metas["blocks.1.attn.to_out"].low_reason
  assert "bfloat16" in metas["blocks.1.attn.to_out"].low_reason
  quantize(model, config)
  assert model.blocks[1].attn.to_out is fp32_layer
  assert all("blocks.1.attn.to_out" not in name
             for name in getattr(model, "_fp4_quantized_layers", ()))
  assert all("blocks.1.attn.to_out" not in name
             for name in getattr(model, "_fp8_quantized_layers", ()))
  unsupported = model._auto_precision_result["unsupported_layers"]
  assert any(item["name"] == "blocks.1.attn.to_out" and "bfloat16" in item["reason"]
             for item in unsupported)


def test_auto_precision_fixed_bf16_substring_collision_uses_exact_plan(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  torch.manual_seed(90)
  model = nn.Module()
  model.x = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
  model.x_extra = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
  model.y = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

  def _forward(hidden):
    return model.y(model.x_extra(model.x(hidden)))

  model.forward = _forward
  inputs = torch.randn(4, 8, dtype=torch.bfloat16)
  config = _ap2_fixed_config(high="bf16", budget=0.4)
  quantize(model, config)
  result = model._auto_precision_result
  assert result["precision_plan"] == {}
  assert result["exclude_layers"] == list(config.exclude_layers or [])
  assert result["high_layers"] == {"x": "bf16"}
  assert set(result["low_layers"]) == {"x_extra", "y"}
  assert type(model.x) is nn.Linear
  assert isinstance(model.x_extra, _AP2FakeQuantLinear)
  assert isinstance(model.y, _AP2FakeQuantLinear)
  with torch.no_grad():
    assert torch.isfinite(model(inputs)).all()


def test_auto_precision_transaction_rollback_failure_still_restores_root_metadata(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization import auto_precision

  transaction_cls = getattr(auto_precision, "AutoPrecisionTransaction", None)
  assert transaction_cls is not None
  model, _inputs = _ap2_model(seed=91)
  second_before = model.blocks[0].attn.to_k.weight.detach().clone()
  model._fp4_quantized_layers = ("pre-existing", )
  model._auto_precision_result = {"old": True}
  transaction = transaction_cls(model, ["blocks.0.attn.to_q", "blocks.0.attn.to_k"])
  model._is_quantized = True
  model._quantize_config = object()
  model._auto_precision_result = {"new": True}
  model._fp4_quantized_layers = ("mutated", )
  model._auto_precision_temp = "temp"
  model.blocks[0].train()
  for name in ("blocks.0.attn.to_q", "blocks.0.attn.to_k"):
    parent_path, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_path)
    setattr(parent, leaf, _AP2FakeQuantLinear(getattr(parent, leaf), "fp4"))
  restore_calls = []
  original_restore_layer = transaction._restore_layer

  def _flaky_restore(snapshot):
    restore_calls.append(snapshot.name)
    if snapshot.name == "blocks.0.attn.to_q":
      raise RuntimeError("restore layer boom")
    return original_restore_layer(snapshot)

  monkeypatch.setattr(transaction, "_restore_layer", _flaky_restore)
  with pytest.raises(RuntimeError, match="rollback failed") as excinfo:
    transaction.rollback()
  message = str(excinfo.value)
  assert "restore layer boom" in message and "blocks.0.attn.to_q" in message
  assert restore_calls == ["blocks.0.attn.to_q", "blocks.0.attn.to_k"]
  restored = model.blocks[0].attn.to_k
  assert type(restored) is nn.Linear
  assert _ap2_tensor_bytes(restored.weight) == _ap2_tensor_bytes(second_before)
  assert model.blocks[0].training is False
  assert model._fp4_quantized_layers == ("pre-existing", )
  assert model._auto_precision_result == {"old": True}
  assert not hasattr(model, "_is_quantized")
  assert not hasattr(model, "_quantize_config")
  assert not hasattr(model, "_auto_precision_temp")
  assert not transaction.refs and not transaction._layers
  transaction.rollback()


def test_auto_precision_rollback_failure_adds_note_and_preserves_original_error(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization import auto_precision

  transaction_cls = getattr(auto_precision, "AutoPrecisionTransaction", None)
  assert transaction_cls is not None

  class _FailingRollbackTransaction(transaction_cls):

    def rollback(self):
      super().rollback()
      raise RuntimeError("secondary rollback boom")

  monkeypatch.setattr(auto_precision, "AutoPrecisionTransaction", _FailingRollbackTransaction)
  model, inputs = _ap2_model(seed=100)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()

  def _calibrate_then_raise(module=None, model=None):
    del module, model
    raise RuntimeError("original calibration boom")

  with pytest.raises(RuntimeError, match="original calibration boom") as excinfo:
    quantize(model, _ap2_observer_config(_calibrate_then_raise))
  notes = getattr(excinfo.value, "__notes__", ())
  assert any("rollback also failed" in note and "secondary rollback boom" in note for note in notes)
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_with_kwargs_and_load_state_dict_hooks_are_live_after_rollback(
    monkeypatch: pytest.MonkeyPatch) -> None:
  calls = {"n": 0}

  def _fail_second(linear):
    calls["n"] += 1
    if calls["n"] == 2:
      raise RuntimeError("hooks rollback boom")
    return _AP2FakeQuantLinear(linear, "fp4")

  _ap2_install_cpu_native(monkeypatch, fp4_hook=_fail_second)
  model, inputs = _ap2_model(seed=92)
  target = model.blocks[0].attn.to_q
  events: list[tuple] = []

  def _pre_hook(module, args, kwargs):
    events.append(("pre", tuple(args), dict(kwargs)))
    return args, kwargs

  def _post_hook(module, args, kwargs, output):
    events.append(("post", tuple(args), dict(kwargs), tuple(output.shape)))
    return output

  def _state_pre_hook(module, prefix, keep_vars):
    events.append(("state_pre", prefix))

  def _state_post_hook(module, state_dict, prefix, local_metadata):
    events.append(("state_post", prefix))

  def _load_pre_hook(module, state_dict, prefix, local_metadata, strict, missing_keys,
                     unexpected_keys, error_msgs):
    events.append(("load_pre", prefix))

  def _load_post_hook(module, incompatible_keys):
    events.append(("load_post", tuple(incompatible_keys.missing_keys)))

  target.register_forward_pre_hook(_pre_hook, with_kwargs=True)
  target.register_forward_hook(_post_hook, with_kwargs=True)
  target.register_state_dict_pre_hook(_state_pre_hook)
  target.register_state_dict_post_hook(_state_post_hook)
  target.register_load_state_dict_pre_hook(_load_pre_hook)
  target.register_load_state_dict_post_hook(_load_post_hook)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  events.clear()
  with pytest.raises(RuntimeError, match="hooks rollback boom"):
    quantize(model,
             _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)
  restored = model.blocks[0].attn.to_q
  assert type(restored) is nn.Linear
  events.clear()
  with torch.no_grad():
    output = model(inputs)
  assert torch.equal(output, expected)
  kinds = [event[0] for event in events]
  assert "pre" in kinds and "post" in kinds
  pre_event = next(event for event in events if event[0] == "pre")
  post_event = next(event for event in events if event[0] == "post")
  assert pre_event[2] == {} and post_event[2] == {} and pre_event[1] == post_event[1]
  events.clear()
  state_dict = restored.state_dict()
  kinds = [event[0] for event in events]
  assert "state_pre" in kinds and "state_post" in kinds
  events.clear()
  result = restored.load_state_dict(state_dict)
  assert not result.missing_keys and not result.unexpected_keys
  kinds = [event[0] for event in events]
  assert "load_pre" in kinds and "load_post" in kinds


def test_auto_precision_empty_hook_registry_restores_without_forward_override(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook

  calls = {"n": 0}

  def _fail_second(linear):
    calls["n"] += 1
    if calls["n"] == 2:
      raise RuntimeError("empty registry boom")
    return _AP2FakeQuantLinear(linear, "fp4")

  _ap2_install_cpu_native(monkeypatch, fp4_hook=_fail_second)
  model, inputs = _ap2_model(seed=93)
  target = model.blocks[0].attn.to_q
  registry = HookRegistry.check_if_exists_or_initialize(target)
  assert tuple(registry._hook_order) == ()
  assert "forward" not in target.__dict__
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with pytest.raises(RuntimeError, match="empty registry boom"):
    quantize(model,
             _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)
  restored = model.blocks[0].attn.to_q
  assert type(restored) is nn.Linear
  restored_registry = getattr(restored, "_cache_dit_hook", None)
  assert restored_registry is not None and restored_registry._module_ref is restored
  assert tuple(restored_registry._hook_order) == ()
  assert "forward" not in restored.__dict__
  events: list[str] = []

  class _Hook(ModelHook):

    def post_forward(self, module, output):
      events.append("post")
      return output

  restored_registry.register_hook(_Hook(), "after_restore")
  with torch.no_grad():
    model(inputs)
  assert events == ["post"]


def test_explicit_precision_plan_partial_skip_keeps_non_strict_execute_groups(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import inspect

  from cache_dit.quantization.precision_plan import execute_groups

  _ap2_install_cpu_native(monkeypatch)
  assert inspect.signature(execute_groups).parameters["strict"].default is False
  model, _inputs = _ap2_model(seed=94)
  skipped = nn.Linear(8, 8, bias=False, dtype=torch.float32)
  model.blocks[0].attn.to_out = skipped
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          precision_plan={"blocks.0.attn.to_q": "float8_per_row"})
  quantize(model, config)
  assert model.blocks[0].attn.to_out is skipped
  assert isinstance(model.blocks[0].attn.to_q, _AP2FakeQuantLinear)
  assert isinstance(model.blocks[1].attn.to_q, _AP2FakeQuantLinear)
  assert "blocks.0.attn.to_out" not in model._fp4_quantized_layers
  assert "blocks.0.attn.to_out" in model._fp4_skipped_layers
  assert "bfloat16" in model._fp4_skipped_layers["blocks.0.attn.to_out"]


def test_explicit_precision_plan_with_overlap_still_releases_and_rebinds(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.distributed import tp_overlap

  model, _inputs = _ap2_model(seed=96)
  sessions = [object()]
  model._cache_dit_tp_overlap_sessions = sessions
  calls: list[str] = []

  def _fake_roots(module):
    calls.append("rebind_roots")
    assert module is model
    return [module]

  def _fake_release(module):
    calls.append("release")
    assert module is model
    assert module.__dict__.get("_cache_dit_tp_overlap_sessions") is sessions
    delattr(module, "_cache_dit_tp_overlap_sessions")

  def _fake_enable(roots):
    calls.append("enable")
    assert roots == [model]
    assert "_cache_dit_tp_overlap_sessions" not in model.__dict__
    model._cache_dit_tp_overlap_sessions = sessions
    return sessions

  monkeypatch.setattr(tp_overlap, "_tp_overlap_rebind_roots", _fake_roots)
  monkeypatch.setattr(tp_overlap, "release_tp_overlap", _fake_release)
  monkeypatch.setattr(tp_overlap, "enable_tp_overlap", _fake_enable)
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          precision_plan={"blocks.0.attn.to_q": "float8_per_row"})
  quantize(model, config)
  assert calls == ["rebind_roots", "release", "enable"]
  assert model._cache_dit_tp_overlap_sessions is sessions
  assert isinstance(model.blocks[0].attn.to_q, _AP2FakeQuantLinear)


def test_auto_precision_result_reports_explicit_total_and_eligible_budget_fields(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, _inputs = _ap2_model(seed=97)
  quantize(model, _ap2_fixed_config(budget=0.5))
  fixed_result = model._auto_precision_result
  for key in ("total_params", "eligible_params", "budget_scope", "budget_params",
              "selected_params"):
    assert key in fixed_result
  assert fixed_result["budget_scope"] == "eligible"
  assert (0 < fixed_result["selected_params"] <= fixed_result["budget_params"] <=
          fixed_result["eligible_params"] <= fixed_result["total_params"])
  assert fixed_result["budget_params"] == int(0.5 * fixed_result["eligible_params"])
  assert fixed_result["allocator"] == "fixed_role"
  assert fixed_result["aggregation"] == "none"
  assert fixed_result["distributed"]["tp_mode"] == "unsharded"
  assert all(group["score"] is None for group in fixed_result["groups"])
  model, inputs = _ap2_model(seed=98)
  quantize(
    model,
    _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs),
                         budget=0.5))
  observer_result = model._auto_precision_result
  assert observer_result["budget_scope"] == "eligible"
  assert (0 < observer_result["selected_params"] <= observer_result["budget_params"] <=
          observer_result["eligible_params"] <= observer_result["total_params"])
  assert observer_result["budget_params"] == int(0.5 * observer_result["eligible_params"])
  assert observer_result["allocator"] == "score"
  assert observer_result["aggregation"] == "weighted"
  assert observer_result["calibration_steps"] == 1
  assert any(group["observed"] for group in observer_result["groups"])
  assert all(
    group["selection_reason"] in {
      "selected_within_budget", "unobserved_zero_score", "budget_exhausted",
      "ineligible_high_precision"
    } for group in observer_result["groups"])
  model, _inputs = _ap2_model(seed=100)
  scoped = _ap2_fixed_config(budget=0.5, budget_scope="total")
  quantize(model, scoped)
  scoped_result = model._auto_precision_result
  assert scoped_result["budget_scope"] == "total"
  assert scoped_result["budget_base"] == scoped_result["total_params"]
  assert scoped_result["budget_params"] == int(0.5 * scoped_result["total_params"])


def test_auto_precision_multi_step_aggregation_and_density_report(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=106)
  inputs_b = inputs + 0.5
  calls = []

  def calibrate(module=None, model=None):
    target = module if module is not None else model
    for value in (inputs, inputs_b):
      calls.append(1)
      _ap2_calibrate(target, value)

  config = _ap2_observer_config(calibrate, budget=0.5, aggregation="mean", allocator="density")
  quantize(model, config)
  result = model._auto_precision_result
  assert len(calls) == 2
  assert result["calibration_steps"] == 2
  assert result["aggregation"] == "mean"
  assert result["allocator"] == "density"
  assert result["groups"]
  assert all("benefit" in group for group in result["groups"])
  assert result["selected_params"] <= result["budget_params"]
  assert not model._forward_hooks and not model._forward_pre_hooks

  weighted_model, _ = _ap2_model(seed=106)
  quantize(weighted_model, _ap2_observer_config(calibrate, budget=0.5))
  weighted = weighted_model._auto_precision_result
  mean_scores = {group["name"]: group["score"] for group in result["groups"]}
  weighted_scores = {group["name"]: group["score"] for group in weighted["groups"]}
  assert mean_scores.keys() == weighted_scores.keys()
  assert any(mean_scores[name] != pytest.approx(weighted_scores[name]) for name in mean_scores)
  assert not weighted_model._forward_hooks and not weighted_model._forward_pre_hooks


def test_auto_precision_rejects_samples_outside_root_steps(monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=107)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()

  def calibrate(module):
    _ap2_calibrate(module, inputs)
    module.blocks[0].attn.to_q(inputs)

  with pytest.raises(RuntimeError, match="fully attributed to root-forward steps"):
    quantize(model, _ap2_observer_config(calibrate))
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_direct_root_forward_call_has_actionable_error(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  model, inputs = _ap2_model(seed=108)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  config = _ap2_observer_config(lambda module: module.forward(inputs))
  with pytest.raises(RuntimeError, match="not module.forward"):
    quantize(model, config)
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_swallowed_forward_error_has_dedicated_depth_error(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)

  class FailingModel(_AP2Model):

    def __init__(self) -> None:
      super().__init__()
      self.fail = True

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
      output = super().forward(hidden)
      if self.fail:
        self.fail = False
        raise RuntimeError("expected forward failure")
      return output

  torch.manual_seed(110)
  model = FailingModel().to(torch.bfloat16).eval()
  inputs = torch.randn(4, 8, dtype=torch.bfloat16)
  snapshot = _ap2_capture(model)
  model.fail = False
  with torch.no_grad():
    expected = model(inputs).clone()
  model.fail = True

  def calibrate(module):
    try:
      module(inputs)
    except RuntimeError as exc:
      assert "expected forward failure" in str(exc)

  with pytest.raises(RuntimeError, match="unclosed root-forward step"):
    quantize(model, _ap2_observer_config(calibrate))
  model.fail = False
  _ap2_assert_unchanged(model, snapshot, inputs, expected)


def test_auto_precision_nested_root_forward_is_one_attributed_step(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)

  class NestedModel(_AP2Model):

    def __init__(self) -> None:
      super().__init__()
      self.nested = False

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
      if self.nested:
        self.nested = False
        return super().forward(hidden)
      self.nested = True
      first = super().forward(hidden)
      second = self(hidden)
      return first + second

  torch.manual_seed(109)
  model = NestedModel().to(torch.bfloat16).eval()
  inputs = torch.randn(4, 8, dtype=torch.bfloat16)
  quantize(model, _ap2_observer_config(lambda module: _ap2_calibrate(module, inputs)))
  assert model._auto_precision_result["calibration_steps"] == 1
  assert not model._forward_hooks and not model._forward_pre_hooks


def test_auto_precision_budget_scope_changes_real_selection_when_high_is_ineligible(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  import dataclasses
  from cache_dit.quantization import auto_precision

  original_collect = auto_precision.collect_auto_meta

  def collect_with_ineligible_early_block(module, config, low_type, high_type):
    metas = original_collect(module, config, low_type, high_type)
    for name, meta in metas.items():
      if name.startswith("blocks.0."):
        metas[name] = dataclasses.replace(meta, high_reason="forced high-precision rejection")
    return metas

  monkeypatch.setattr(auto_precision, "collect_auto_meta", collect_with_ineligible_early_block)
  eligible_model, _ = _ap2_model(seed=102)
  total_model, _ = _ap2_model(seed=102)
  quantize(eligible_model, _ap2_fixed_config(budget=0.5, budget_scope="eligible"))
  quantize(total_model, _ap2_fixed_config(budget=0.5, budget_scope="total"))
  eligible = eligible_model._auto_precision_result
  total = total_model._auto_precision_result
  assert eligible["eligible_params"] < eligible["total_params"]
  assert total["eligible_params"] < total["total_params"]
  assert eligible["ineligible_groups"] and total["ineligible_groups"]
  assert eligible["budget_params"] == int(0.5 * eligible["eligible_params"])
  assert total["budget_params"] == int(0.5 * total["total_params"])
  assert total["budget_params"] > eligible["budget_params"]
  assert total["high_layers"] != eligible["high_layers"]


def test_auto_precision_unused_fp4_recipe_is_empty_when_no_nvfp4_is_selected(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  import dataclasses
  from cache_dit.quantization import auto_precision

  original_collect = auto_precision.collect_auto_meta

  def collect_without_nvfp4_support(module, config, low_type, high_type):
    metas = original_collect(module, config, low_type, high_type)
    return {
      name: dataclasses.replace(meta, high_reason="nvfp4 disabled for test")
      for name, meta in metas.items()
    }

  monkeypatch.setattr(auto_precision, "collect_auto_meta", collect_without_nvfp4_support)

  def _config(fp4_kwargs):
    return QuantizeConfig(backend="cache_dit",
                          quant_type="float8_per_row",
                          regional_quantize=False,
                          fp4_kwargs=fp4_kwargs,
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "nvfp4",
                            "budget_ratio": 0.5,
                          })

  # A plan without any NVFP4 layer records an empty recipe only when the config does not ask for
  # one: an explicit NVFP4 recipe with no NVFP4 layer must fail at plan generation.
  model, _ = _ap2_model(seed=105)
  with pytest.raises(ValueError,
                     match="fp4_kwargs requires at least one NVFP4 layer in the "
                     "exact plan"):
    quantize(model, _config({"weight_scale_search": "4o6"}))
  assert not hasattr(model, "_auto_precision_plan")

  model, _ = _ap2_model(seed=105)
  quantize(model, _config(None))
  assert model._auto_precision_result["high_layers"] == {}
  assert model._auto_precision_plan["fp4_kwargs"] == {}
  assert set(model._auto_precision_result["low_layers"]) == set(
    model._auto_precision_plan["supported_low_layers"])


@pytest.mark.parametrize("policy", ["fixed_role", "observer"])
def test_auto_precision_generated_plan_replays_through_main_entry(
    policy, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  model, inputs = _ap2_model(seed=101)
  if policy == "fixed_role":
    config = _ap2_fixed_config(budget=0.5)
  else:
    config = _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs),
                                  budget=0.5)
  quantize(model, config)
  result = model._auto_precision_result
  plan = model._auto_precision_plan
  assert result["precision_plan"] == {}
  assert result["high_layers"]
  assert model._quantize_config.precision_plan is None
  assert set(plan["high_layers"]) | set(plan["low_layers"]) == set(plan["supported_low_layers"])
  path = tmp_path / f"{policy}.json"
  dump_auto_precision_plan(path, plan)
  with torch.no_grad():
    expected = model(inputs).clone()

  replay_model, _ = _ap2_model(seed=101)
  replay_config = QuantizeConfig(backend="cache_dit",
                                 quant_type="nvfp4",
                                 regional_quantize=False,
                                 auto_precision={"plan_path": str(path)})
  quantize(replay_model, replay_config)
  replay_result = replay_model._auto_precision_result
  assert replay_result["policy"] == "replay"
  assert replay_result["high_layers"] == result["high_layers"]
  assert replay_result["low_layers"] == result["low_layers"]
  assert replay_model._auto_precision_plan == plan
  with torch.no_grad():
    actual = replay_model(inputs)
  assert torch.equal(actual, expected)


def test_auto_precision_replay_rejects_foreign_model_before_snapshot(
    tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  model, _ = _ap2_model(seed=103)
  quantize(model, _ap2_fixed_config())
  path = tmp_path / "foreign.json"
  dump_auto_precision_plan(path, model._auto_precision_plan)
  foreign = nn.Module()
  with pytest.raises(ValueError, match="was built for"):
    quantize(
      foreign,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     auto_precision={"plan_path": str(path)}))
  assert not hasattr(foreign, "_auto_precision_plan")
  assert not hasattr(foreign, "_is_quantized")


def test_auto_precision_replay_failure_rolls_back_main_entry(
    tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization import auto_precision_replay
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  model, _ = _ap2_model(seed=104)
  quantize(model, _ap2_fixed_config())
  path = tmp_path / "rollback.json"
  dump_auto_precision_plan(path, model._auto_precision_plan)
  target, inputs = _ap2_model(seed=104)
  snapshot = _ap2_capture(target)
  with torch.no_grad():
    expected = target(inputs).clone()
  original_run_group = auto_precision_replay.run_group

  def drop_one_low_layer(module, config, quant_type, names):
    quantized, skipped = original_run_group(module, config, quant_type, names)
    if quant_type == "nvfp4":
      return quantized[:-1], skipped
    return quantized, skipped

  monkeypatch.setattr(auto_precision_replay, "run_group", drop_one_low_layer)
  with pytest.raises(RuntimeError, match="mismatch"):
    quantize(
      target,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     auto_precision={"plan_path": str(path)}))
  _ap2_assert_unchanged(target, snapshot, inputs, expected)
  assert not hasattr(target, "_auto_precision_plan")


def test_auto_precision_observer_bf16_substring_collision_uses_exact_plan(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization import auto_precision

  torch.manual_seed(99)
  model = nn.Module()
  model.x = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
  model.x_extra = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
  model.y = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

  def _forward(hidden):
    return model.y(model.x_extra(model.x(hidden)))

  model.forward = _forward
  inputs = torch.randn(4, 8, dtype=torch.bfloat16)
  monkeypatch.setattr(auto_precision, "group_scores",
                      lambda groups, _stats: {group.name: 0.0
                                              for group in groups})
  config = _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs),
                                high="bf16",
                                budget=0.4)
  quantize(model, config)
  result = model._auto_precision_result
  assert result["precision_plan"] == {}
  assert result["exclude_layers"] == list(config.exclude_layers or [])
  assert result["high_layers"] == {"x": "bf16"}
  assert set(result["low_layers"]) == {"x_extra", "y"}
  assert type(model.x) is nn.Linear
  assert isinstance(model.x_extra, _AP2FakeQuantLinear)
  assert isinstance(model.y, _AP2FakeQuantLinear)
  with torch.no_grad():
    assert torch.isfinite(model(inputs)).all()


@requires_native_fp4
def test_auto_precision_observer_calibration_failure_rolls_back_real_native(
    monkeypatch: pytest.MonkeyPatch) -> None:

  class _RealFeedForward(nn.Module):

    def __init__(self, dim: int = 256) -> None:
      super().__init__()
      self.net = nn.ModuleList([
        nn.GELU(approximate="tanh"),
        nn.Identity(),
        nn.Linear(dim * 2, dim),
      ])
      self.net[0].proj = nn.Linear(dim, dim * 2)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
      hidden = self.net[0](self.net[0].proj(hidden))
      return self.net[2](hidden)

  class _RealBlock(nn.Module):

    def __init__(self, dim: int = 256) -> None:
      super().__init__()
      self.attn = nn.Module()
      for name in ("to_q", "to_k", "to_v", "to_out"):
        setattr(self.attn, name, nn.Linear(dim, dim, bias=(name == "to_q")))
      self.ff = _RealFeedForward(dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
      attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
      return hidden + self.attn.to_out(attn) + self.ff(hidden)

  class _RealModel(nn.Module):

    def __init__(self, dim: int = 256) -> None:
      super().__init__()
      self.blocks = nn.ModuleList([_RealBlock(dim), _RealBlock(dim)])
      self.proj_out = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
      for block in self.blocks:
        hidden = block(hidden)
      return self.proj_out(hidden)

  torch.manual_seed(91)
  model = _RealModel().cuda().to(torch.bfloat16).eval()
  inputs = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected = model(inputs).clone()
  before_state = {name: value.detach().clone() for name, value in model.state_dict().items()}

  def _calibrate_then_raise(module=None, model=None):
    with torch.no_grad():
      (module if module is not None else model)(inputs)
    raise RuntimeError("calibration boom")

  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                            "policy": "observer",
                            "calibration_fn": _calibrate_then_raise,
                          })
  with pytest.raises(RuntimeError, match="calibration boom"):
    quantize(model, config)
  assert isinstance(model.blocks[0].attn.to_q, nn.Linear)
  assert isinstance(model.proj_out, nn.Linear)
  assert not hasattr(model, "_is_quantized")
  assert not hasattr(model, "_auto_precision_result")
  current_state = model.state_dict()
  assert set(current_state) == set(before_state)
  for name, value in before_state.items():
    assert torch.equal(current_state[name], value)
  with torch.no_grad():
    actual = model(inputs)
  assert torch.equal(actual, expected)


def _normalized_cache_v2_fixture(family: str = "dit", device: str = "cpu"):
  """Build one tiny normalized cache v2 transformer plus its bfloat16 inputs on ``device``."""
  api_dir = str(Path(__file__).resolve().parent.parent / "api")
  if api_dir not in sys.path:
    sys.path.insert(0, api_dir)
  import test_cache_v2_basic_functors as basic

  transformer, inputs = basic._build(family)
  transformer = transformer.to(device=device, dtype=torch.bfloat16).eval()
  converted = {
    name: (value.to(device=device, dtype=torch.bfloat16)
           if torch.is_tensor(value) and value.is_floating_point() else
           (value.to(device=device) if torch.is_tensor(value) else value))
    for name, value in inputs.items()
  }
  return transformer, converted


def _cache_v2_config(mode: str = "v2"):
  from cache_dit import DBCacheConfig

  return DBCacheConfig(
    mode=mode,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )


def _cache_v2_observer_config(calibration_fn):
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        auto_precision={
                          "policy": "observer",
                          "high_quant_type": "float8_per_row",
                          "budget_ratio": 0.5,
                          "calibration_fn": calibration_fn,
                        })


def _cache_v2_output_tensor(output):
  return output.sample if hasattr(output, "sample") else output


def test_auto_precision_observer_calibration_under_pending_cache_v2_entry_point(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit
  from cache_dit.caching.block_adapters import BlockAdapterRegister
  from cache_dit.caching.v2.coordinator import BlockCoordinator
  from cache_dit.caching.v2.installer import BlockDispatchInstaller
  from cache_dit.normalization import pipeline as normalization_pipeline
  from cache_dit.normalization import validate_normalization_record

  _ap2_install_cpu_native(monkeypatch)
  transformer, inputs = _normalized_cache_v2_fixture("dit")
  adapter = BlockAdapterRegister.get_adapter(transformer)
  observations: list[tuple[int, list]] = []

  def _calibrate(module):
    assert module is transformer
    installer = module._cache_dit_v2_installer
    with torch.no_grad():
      module(**inputs)
    observations.append(
      (installer._calibration_local.depth, list(installer._calibration_local.forward_suspended)))

  calls: list[str] = []

  def _spy(cls, name):
    original = getattr(cls, name)

    def spy(self, *args, **kwargs):
      calls.append(name)
      return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, name, spy)

  _spy(BlockDispatchInstaller, "install")
  for coordinator_call in ("begin", "finish", "abort_pass"):
    _spy(BlockCoordinator, coordinator_call)

  synced: list[str] = []
  original_sync = normalization_pipeline.sync_normalization_record

  def _sync(model, *, reason):
    synced.append(reason)
    return original_sync(model, reason=reason)

  monkeypatch.setattr(normalization_pipeline, "sync_normalization_record", _sync)
  cache_dit.enable_cache(adapter,
                         cache_config=_cache_v2_config(),
                         quantize_config=_cache_v2_observer_config(_calibrate))

  installer = transformer._cache_dit_v2_installer
  assert isinstance(installer, BlockDispatchInstaller)
  assert synced == ["quantize"]
  assert calls == []
  assert installer.installed is False and installer.records == []
  assert observations == [(1, [])]
  assert installer._calibration_local.depth == 0
  assert installer._calibration_local.forward_suspended == []
  context = transformer._context_manager.get_context(transformer._context_names[0])
  assert list(context.get_cached_steps()) == []
  assert context.transformer_executed_steps == 0
  validate_normalization_record(transformer, adapter.v2_contract)

  calls.clear()
  outputs = []
  for _ in range(5):
    with torch.no_grad():
      outputs.append(_cache_v2_output_tensor(transformer(**inputs)).clone())
  assert calls.count("install") == 1
  assert calls.count("begin") == 5 and calls.count("finish") == 5
  assert installer.installed is True
  assert len(installer.records) == 3
  assert installer._instrumentation_record.installer_generation == 1
  assert list(context.get_cached_steps()) == [1, 2, 3, 4]
  assert context.transformer_executed_steps == 5
  assert context.accumulated_cached_steps == 4
  assert installer.coordinators[0].cursor.active is False
  assert all(torch.isfinite(output).all() for output in outputs)

  control, control_inputs = _normalized_cache_v2_fixture("dit")

  def _control_calibrate(module):
    with torch.no_grad():
      module(**control_inputs)

  quantize(control, _cache_v2_observer_config(_control_calibrate))
  control_adapter = BlockAdapterRegister.get_adapter(control)
  cache_dit.enable_cache(control_adapter, cache_config=_cache_v2_config())
  control_installer = control._cache_dit_v2_installer
  control_outputs = []
  for _ in range(5):
    with torch.no_grad():
      control_outputs.append(_cache_v2_output_tensor(control(**control_inputs)).clone())
  control_context = control._context_manager.get_context(control._context_names[0])
  assert list(control_context.get_cached_steps()) == [1, 2, 3, 4]
  assert control_context.transformer_executed_steps == context.transformer_executed_steps
  assert control_context.accumulated_cached_steps == context.accumulated_cached_steps
  assert len(control_installer.records) == len(installer.records) == 3
  assert (control_installer._instrumentation_record.installer_generation ==
          installer._instrumentation_record.installer_generation == 1)
  assert control_installer.coordinators[0].cursor.active is False
  assert (control._auto_precision_result["high_layers"] ==
          transformer._auto_precision_result["high_layers"])
  for actual, expected in zip(outputs, control_outputs):
    assert torch.equal(actual, expected)


def test_auto_precision_reference_stash_is_exact_cpu_and_independent(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization.auto_precision_transaction import AutoPrecisionTransaction
  from cache_dit.quantization.precision_plan import collect_auto_meta

  model, _ = _ap2_model(seed=120)
  config = _ap2_observer_config(lambda module=None, model=None: None)
  metas = collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  supported_low = [name for name, meta in metas.items() if meta.low_reason is None]
  assert supported_low
  transaction = AutoPrecisionTransaction(model, supported_low)
  assert set(transaction.refs) == set(supported_low)
  for name, (weight_ref, bias_ref) in transaction.refs.items():
    module = model.get_submodule(name)
    assert weight_ref.device.type == "cpu" and weight_ref.dtype == torch.bfloat16
    assert weight_ref.data_ptr() != module.weight.data_ptr()
    assert torch.equal(weight_ref, module.weight.detach())
    if module.bias is None:
      assert bias_ref is None
      continue
    assert bias_ref.device.type == "cpu" and bias_ref.dtype == torch.bfloat16
    assert bias_ref.data_ptr() != module.bias.data_ptr()
    assert torch.equal(bias_ref, module.bias.detach())

  stashed = supported_low[0]
  stashed_weight = transaction.refs[stashed][0].clone()
  model.get_submodule(stashed).weight.data.zero_()
  assert torch.equal(transaction.refs[stashed][0], stashed_weight)


def test_auto_precision_private_observer_keeps_reference_copies_on_cpu(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization import auto_precision

  created = []
  original_observer = auto_precision.QuantizeObserver

  def _observer(config):
    created.append(config)
    return original_observer(config)

  monkeypatch.setattr(auto_precision, "QuantizeObserver", _observer)
  model, inputs = _ap2_model(seed=121)
  quantize(model,
           _ap2_observer_config(lambda module=None, model=None: _ap2_calibrate(module, inputs)))
  assert len(created) == 1
  assert created[0].keep_refs_on_gpu is False
  assert created[0].max_steps == 0
  assert created[0].json_path is None
  assert hasattr(model, "_auto_precision_result")


@pytest.mark.parametrize("wrapper", ["cache_v1", "cache_v2", "compile", "offload"])
def test_auto_precision_mixed_model_keeps_supported_wrappers_outside_calibration(
    monkeypatch: pytest.MonkeyPatch, wrapper: str) -> None:
  import cache_dit
  from cache_dit.caching.block_adapters import BlockAdapterRegister

  if wrapper == "offload" and not _CUDA_AVAILABLE:
    pytest.skip("layerwise offload requires CUDA.")
  _ap2_install_cpu_native(monkeypatch)
  device = "cuda" if wrapper == "offload" else "cpu"
  transformer, inputs = _normalized_cache_v2_fixture("dit", device=device)

  def _calibrate(module):
    with torch.no_grad():
      module(**inputs)

  quantize(transformer, _cache_v2_observer_config(_calibrate))
  result = transformer._auto_precision_result
  assert result["high_layers"] and result["low_layers"]
  if wrapper == "compile":
    # The fake quantizer fakes `torch.cuda.is_available`; restore the real probe so Dynamo does
    # not try to initialize CUDA on a CPU-only host.
    monkeypatch.setattr(torch.cuda, "is_available", _REAL_CUDA_IS_AVAILABLE)
    torch._dynamo.reset()
    try:
      compiled = torch.compile(transformer, backend="eager", fullgraph=False)
      with torch.no_grad():
        output = _cache_v2_output_tensor(compiled(**inputs))
    finally:
      torch._dynamo.reset()
    assert torch.isfinite(output).all()
    return
  if wrapper == "offload":
    from cache_dit.offload import layerwise_offload, remove_layerwise_offload

    layerwise_offload(transformer,
                      module_names=["transformer_blocks.0.attn1"],
                      onload_device="cuda")
    try:
      assert getattr(transformer, "_cache_dit_layerwise_offload_handles", None)
      with torch.no_grad():
        output = _cache_v2_output_tensor(transformer(**inputs))
      torch.cuda.synchronize()
    finally:
      remove_layerwise_offload(transformer)
    assert torch.isfinite(output).all()
    assert not getattr(transformer, "_cache_dit_layerwise_offload_handles", None)
    return
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_cache_v2_config(wrapper.removeprefix("cache_")))
  try:
    with torch.no_grad():
      first = _cache_v2_output_tensor(transformer(**inputs))
      second = _cache_v2_output_tensor(transformer(**inputs))
    assert torch.isfinite(first).all() and torch.isfinite(second).all()
  finally:
    cache_dit.disable_cache(adapter)


def _ap2_plan_config(policy: str,
                     *,
                     low: str,
                     high: str,
                     budget: float,
                     fp4_kwargs,
                     calibration_fn=None):
  """Build one auto-precision config with an explicit low/high family and FP4 recipe."""

  auto_precision = {
    "policy": policy,
    "high_quant_type": high,
    "budget_ratio": budget,
  }
  if calibration_fn is not None:
    auto_precision["calibration_fn"] = calibration_fn
  return QuantizeConfig(backend="cache_dit",
                        quant_type=low,
                        regional_quantize=False,
                        fp4_kwargs=fp4_kwargs,
                        auto_precision=auto_precision)


@pytest.mark.parametrize("policy", ["fixed_role", "observer"])
@pytest.mark.parametrize(
  "low,high,budget,plan_fails",
  [
    ("nvfp4", "float8_per_row", 1.0, False),
    ("nvfp4", "float8_per_row", 0.01, False),
    ("float8_per_row", "nvfp4", 1.0, False),
    ("float8_per_row", "nvfp4", 0.01, True),
  ],
)
def test_auto_precision_generated_plan_replays_with_the_same_fp4_recipe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, policy: str, low: str, high: str,
    budget: float, plan_fails: bool) -> None:
  """A plan generated from a config replays with that same config for every budget direction."""

  _ap2_install_cpu_native(monkeypatch)
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  recipe = {"weight_scale_search": "4o6"}
  model, inputs = _ap2_model(seed=107)
  calibrate = None if policy == "fixed_role" else (
    lambda module=None, model=None: _ap2_calibrate(module if module is not None else model, inputs))
  config = _ap2_plan_config(policy,
                            low=low,
                            high=high,
                            budget=budget,
                            fp4_kwargs=recipe,
                            calibration_fn=calibrate)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()

  if plan_fails:
    # No NVFP4 layer in the produced plan: an explicit NVFP4 recipe must fail at plan time with
    # the same error replay would raise, not be dropped silently.
    with pytest.raises(ValueError,
                       match="fp4_kwargs requires at least one NVFP4 layer in the exact plan"):
      quantize(model, config)
    _ap2_assert_unchanged(model, snapshot, inputs, expected)
    assert not hasattr(model, "_auto_precision_plan")
    return

  quantize(model, config)
  plan = model._auto_precision_plan
  assert plan["fp4_kwargs"] == recipe
  assert model._quantize_config.get_fp4_kwargs() == recipe
  assert set(plan["high_layers"]) | set(plan["low_layers"]) == set(plan["supported_low_layers"])
  path = tmp_path / f"{policy}_{low}_{budget}.json"
  dump_auto_precision_plan(path, plan)
  with torch.no_grad():
    produced = model(inputs).clone()

  replay_model, _ = _ap2_model(seed=107)
  replay_config = QuantizeConfig(backend="cache_dit",
                                 quant_type=low,
                                 regional_quantize=False,
                                 fp4_kwargs=recipe,
                                 auto_precision={
                                   "policy": "replay",
                                   "plan_path": str(path),
                                 })
  quantize(replay_model, replay_config)
  assert replay_model._auto_precision_plan == plan
  assert replay_model._quantize_config.get_fp4_kwargs() == recipe
  assert replay_model._auto_precision_result["high_layers"] == plan["high_layers"]
  assert replay_model._auto_precision_result["low_layers"] == plan["low_layers"]
  with torch.no_grad():
    assert torch.equal(replay_model(inputs), produced)


def test_auto_precision_plan_high_type_derivation() -> None:
  """The high type comes from the plan high layers; mixed families are refused."""

  from cache_dit.quantization.auto_precision import _plan_high_type

  assert _plan_high_type({"high_layers": {}}) == "bf16"
  assert _plan_high_type({"high_layers": {"a": "bf16"}}) == "bf16"
  assert _plan_high_type({"high_layers": {"a": "float8_per_row"}}) == "float8_per_row"
  assert _plan_high_type({"high_layers": {"a": "nvfp4", "b": "nvfp4"}}) == "nvfp4"
  with pytest.raises(ValueError, match="mixes bf16 high layers"):
    _plan_high_type({"high_layers": {"a": "bf16", "b": "float8_per_row"}})
  with pytest.raises(ValueError, match="2 native high precision types"):
    _plan_high_type({"high_layers": {"a": "nvfp4", "b": "float8_per_row"}})


def test_auto_precision_plan_payload_rejects_tampered_report(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """A broadcast report that disagrees with the exact plan cannot reach S4/S5."""

  import copy

  from cache_dit.quantization.auto_precision import _validate_plan_payload

  _ap2_install_cpu_native(monkeypatch)
  model, _ = _ap2_model(seed=109)
  quantize(model, _ap2_fixed_config(budget=0.5))
  payload = {
    "plan": copy.deepcopy(model._auto_precision_plan),
    "report": copy.deepcopy(model._auto_precision_result),
  }
  _validate_plan_payload(payload)

  def _mutate(target, mutate, needle):
    tampered = copy.deepcopy(target)
    mutate(tampered)
    with pytest.raises(ValueError, match=needle):
      _validate_plan_payload(tampered)

  _mutate(payload, lambda tp: tp["report"].__setitem__("high_quant_type", "bf16"),
          "does not match the high precision type")
  _mutate(payload, lambda tp: tp["report"].__setitem__("low_quant_type", "float8_per_block"),
          "report low_quant_type")
  _mutate(payload, lambda tp: tp["report"].__setitem__("policy", "replay"),
          "report policy must be one of")
  _mutate(payload, lambda tp: tp["report"].__setitem__("exclude_layers", "bogus"),
          "exclude_layers must be a list of exclude patterns")
  _mutate(payload, lambda tp: tp["report"]["groups"][0].__setitem__("selected", "yes"),
          "selected must be a bool")
  _mutate(payload, lambda tp: tp["report"].__setitem__("exclude_layers", ["blocks.0"]),
          "do not match the exact plan report")
  _mutate(payload, lambda tp: tp["report"].__setitem__("budget_ratio", float("inf")),
          "budget_ratio must be finite")
  _mutate(payload, lambda tp: tp["report"]["groups"][0].__setitem__("score", float("nan")),
          "must be finite")
  _mutate(payload, lambda tp: tp["report"]["groups"][0].__setitem__("num_params", -1),
          "non-negative integer")


def test_auto_precision_finish_uses_plan_high_type_not_report(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """S5 derives the high type from the plan, so a tampered report cannot skip the high pass."""

  from cache_dit.quantization import auto_precision

  _ap2_install_cpu_native(monkeypatch)
  original_publish = auto_precision._publish_plan

  def _tampered_publish(*args, **kwargs):
    payload = original_publish(*args, **kwargs)
    payload["report"]["high_quant_type"] = "bf16"
    payload["plan"]["report"]["high_quant_type"] = "bf16"
    return payload

  monkeypatch.setattr(auto_precision, "_publish_plan", _tampered_publish)
  monkeypatch.setattr(auto_precision, "_validate_plan_payload", lambda payload: None)
  model, inputs = _ap2_model(seed=113)
  quantize(model, _ap2_fixed_config(high="float8_per_row", budget=0.5))
  plan = model._auto_precision_plan
  assert plan["high_layers"]
  for name in plan["high_layers"]:
    layer = model.get_submodule(name)
    assert isinstance(layer, _AP2FakeQuantLinear), (name, type(layer).__name__)
    assert layer.tag.startswith("fp8"), (name, layer.tag)
  with torch.no_grad():
    assert torch.isfinite(model(inputs)).all()


def test_auto_precision_cross_thread_calibration_forward_is_rejected(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """A calibration forward on another thread installs cache v2 behind the suspension.

  The rejected installer is released before the error is raised, so the transformer keeps a plain
  forward surface that matches the rolled-back quantization instead of live dispatchers on layers
  whose quantization was stripped.
  """

  import threading

  import cache_dit
  from cache_dit.caching.block_adapters import BlockAdapterRegister
  from cache_dit.caching.v2.installer import BlockDispatchInstaller, verify_dispatch_wrappers

  _ap2_install_cpu_native(monkeypatch)
  transformer, inputs = _normalized_cache_v2_fixture("dit")
  adapter = BlockAdapterRegister.get_adapter(transformer)
  blocks = list(adapter.blocks)
  assert blocks, "the fixture adapter owns no block"
  observed: list[str] = []
  captured: list[object] = []

  def _calibrate(module):
    with torch.no_grad():
      module(**inputs)
    captured.append(module.__dict__.get("_cache_dit_v2_installer"))
    observed.append("main")

    def _worker():
      with torch.no_grad():
        module(**inputs)
      observed.append("worker")

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join()

  with pytest.raises(RuntimeError, match="no longer pending") as exc:
    cache_dit.enable_cache(adapter,
                           cache_config=_cache_v2_config(),
                           quantize_config=_cache_v2_observer_config(_calibrate))
  assert len(captured) == 1
  installer = captured[0]
  assert isinstance(installer, BlockDispatchInstaller)
  assert observed == ["main", "worker"]
  assert "no longer pending" in str(exc.value)
  assert "calling thread" in str(exc.value)
  # The installer is released instead of staying installed over a rolled-back transformer.
  assert installer.installed is False
  assert installer.released is True
  assert installer.records == []
  assert transformer.__dict__.get("_cache_dit_v2_installer") is None
  assert not hasattr(transformer, "_cache_dit_v2_installed")
  assert not hasattr(transformer, "_cache_dit_cache_mode")
  assert not hasattr(transformer, "_is_cached")
  assert not hasattr(transformer, "_context_manager")
  assert not hasattr(transformer, "_context_names")
  assert not hasattr(transformer, "_cache_dit_instrumentation")
  assert not hasattr(transformer, "_auto_precision_plan")
  # Every block is back on its stock forward: no dispatcher wrapper, no installer back-reference.
  for block in blocks:
    assert block.__dict__.get("forward") is None, type(block).__name__
    assert "_cache_dit_v2_installer_ref" not in block.__dict__, type(block).__name__
  verify_dispatch_wrappers(transformer)
  # The plain transformer still runs and the cache surface can be released cleanly. The fixture
  # forward returns a diffusers `Transformer2DModelOutput`, so unwrap `.sample` explicitly and
  # require a real tensor instead of trusting the wrapper blindly.
  with torch.no_grad():
    raw_output = transformer(**inputs)
  output = _cache_v2_output_tensor(raw_output)
  assert isinstance(output, torch.Tensor), (type(raw_output).__name__, type(output).__name__)
  assert torch.isfinite(output).all()
  cache_dit.disable_cache(adapter)


def test_auto_precision_cross_thread_calibration_failure_releases_installer(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """An exception after a cross-thread install still releases the installer and its markers."""

  import threading

  import cache_dit
  from cache_dit.caching.block_adapters import BlockAdapterRegister
  from cache_dit.caching.v2.installer import BlockDispatchInstaller, verify_dispatch_wrappers

  _ap2_install_cpu_native(monkeypatch)
  transformer, inputs = _normalized_cache_v2_fixture("dit")
  adapter = BlockAdapterRegister.get_adapter(transformer)
  blocks = list(adapter.blocks)
  captured: list[object] = []

  def _calibrate(module):

    def _worker():
      with torch.no_grad():
        module(**inputs)

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join()
    captured.append(module.__dict__.get("_cache_dit_v2_installer"))
    raise RuntimeError("calibration boom after cross-thread install")

  with pytest.raises(RuntimeError, match="calibration boom after cross-thread install") as exc:
    cache_dit.enable_cache(adapter,
                           cache_config=_cache_v2_config(),
                           quantize_config=_cache_v2_observer_config(_calibrate))
  notes = getattr(exc.value, "__notes__", [])
  assert all("releasing cache v2" not in note for note in notes)
  assert len(captured) == 1
  installer = captured[0]
  assert isinstance(installer, BlockDispatchInstaller)
  assert installer.installed is False
  assert installer.released is True
  assert installer.records == []
  for key in ("_cache_dit_v2_installer", "_cache_dit_cache_mode", "_is_cached", "_context_manager",
              "_context_names", "_auto_precision_plan"):
    assert key not in transformer.__dict__, key
  for block in blocks:
    assert block.__dict__.get("forward") is None, type(block).__name__
    assert "_cache_dit_v2_installer_ref" not in block.__dict__, type(block).__name__
  verify_dispatch_wrappers(transformer)
  with torch.no_grad():
    raw_output = transformer(**inputs)
  output = _cache_v2_output_tensor(raw_output)
  assert isinstance(output, torch.Tensor)
  assert torch.isfinite(output).all()
  # A fresh enable_cache on the cleaned transformer must not no-op on a stale `_is_cached` flag.
  cache_dit.enable_cache(adapter, cache_config=_cache_v2_config())
  fresh = transformer.__dict__.get("_cache_dit_v2_installer")
  assert fresh is not None and fresh is not installer
  assert fresh.installed is False and fresh.released is False
  cache_dit.disable_cache(adapter)
  assert "_is_cached" not in transformer.__dict__


def test_auto_precision_release_markers_preserve_sibling_contexts() -> None:
  """Cleaning one released transformer leaves sibling contexts and the pipe anchor intact."""

  from types import SimpleNamespace

  from cache_dit.quantization.auto_precision import _clear_released_v2_markers

  shared_cm = SimpleNamespace(_cached_context_manager={"self_a": 1, "self_b": 2, "sibling": 3})

  def remove_context(name):
    shared_cm._cached_context_manager.pop(name, None)

  shared_cm.remove_context = remove_context
  self_t = SimpleNamespace(_cache_dit_cache_mode="v2",
                           _is_cached=True,
                           _context_manager=shared_cm,
                           _context_names=["self_a", "self_b"])
  sibling_t = SimpleNamespace(_cache_dit_cache_mode="v2",
                              _is_cached=True,
                              _context_manager=shared_cm)
  pipe = SimpleNamespace(_cache_dit_cached_transformers=[self_t, sibling_t])
  installer = SimpleNamespace(transformer=self_t, block_adapter=SimpleNamespace(pipe=pipe))

  _clear_released_v2_markers(installer)

  assert set(shared_cm._cached_context_manager) == {"sibling"}
  assert "_is_cached" not in self_t.__dict__ and "_context_manager" not in self_t.__dict__
  assert sibling_t.__dict__["_is_cached"] is True
  assert pipe._cache_dit_cached_transformers == [sibling_t]


def test_auto_precision_replay_rejects_recorded_high_reason_drift(monkeypatch: pytest.MonkeyPatch,
                                                                  tmp_path: Path) -> None:
  """The recorded high_support reason decides eligibility, so drift must refuse replay."""

  import json

  _ap2_install_cpu_native(monkeypatch)
  model, _ = _ap2_model(seed=117)
  quantize(model, _ap2_fixed_config(high="float8_per_row", budget=0.5))
  plan = model._auto_precision_plan
  tampered = json.loads(json.dumps(plan))
  name = sorted(plan["candidate_layers"])[0]
  tampered["layer_metadata"][name]["high_reason"] = "recorded drift"
  path = tmp_path / "drifted_high_reason.json"
  path.write_text(json.dumps(tampered, sort_keys=True), encoding="utf-8")
  replay_model, _ = _ap2_model(seed=117)
  with pytest.raises(ValueError, match="metadata changed") as exc:
    quantize(
      replay_model,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     auto_precision={
                       "policy": "replay",
                       "plan_path": str(path),
                     }))
  assert "high_reason" in str(exc.value)


def test_auto_precision_replay_requires_matching_exclude_layers(monkeypatch: pytest.MonkeyPatch,
                                                                tmp_path: Path) -> None:
  """The recorded exclude patterns bind the replay config; order is not significant."""

  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  _ap2_install_cpu_native(monkeypatch)
  excludes = ["blocks.1.attn.to_v", "proj_out"]
  model, inputs = _ap2_model(seed=119)
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          exclude_layers=excludes,
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                          })
  quantize(model, config)
  plan = model._auto_precision_plan
  assert plan["report"]["exclude_layers"] == excludes
  assert not any("blocks.1.attn.to_v" in name or name == "proj_out"
                 for name in plan["candidate_layers"])
  path = tmp_path / "excluded_plan.json"
  dump_auto_precision_plan(path, plan)
  with torch.no_grad():
    expected = model(inputs).clone()

  reordered, _ = _ap2_model(seed=119)
  quantize(
    reordered,
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=False,
                   exclude_layers=list(reversed(excludes)),
                   auto_precision={
                     "policy": "replay",
                     "plan_path": str(path),
                   }))
  with torch.no_grad():
    assert torch.equal(reordered(inputs), expected)

  mismatched, _ = _ap2_model(seed=119)
  with pytest.raises(ValueError, match="exclude_layers mismatch") as exc:
    quantize(
      mismatched,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     exclude_layers=["blocks.1.attn.to_v"],
                     auto_precision={
                       "policy": "replay",
                       "plan_path": str(path),
                     }))
  assert "blocks.1.attn.to_v" in str(exc.value)
  assert "proj_out" in str(exc.value)
  assert "order does not matter" in str(exc.value)


def test_auto_precision_pending_installer_release_failure_keeps_primary_error() -> None:
  """Every installer that left pending is released; a failing release is only a note."""

  from cache_dit.quantization.auto_precision import _require_pending_installers_untouched

  class _Installer:

    def __init__(self,
                 name: str,
                 *,
                 installed: bool = False,
                 released: bool = False,
                 fail: bool = False) -> None:
      self.name = name
      self.installed = installed
      self.released = released
      self.fail = fail
      self.release_calls = 0

    def release(self) -> None:
      self.release_calls += 1
      if self.fail:
        raise RuntimeError(f"release of {self.name} refused")
      self.installed = False
      self.released = True

    def __repr__(self) -> str:
      return f"<{self.name}>"

  pending = _Installer("pending")
  installed = _Installer("installed", installed=True)
  released = _Installer("released", released=True)
  broken = _Installer("broken", installed=True, fail=True)

  _require_pending_installers_untouched([pending])
  assert pending.release_calls == 0

  with pytest.raises(RuntimeError, match="no longer pending") as exc:
    _require_pending_installers_untouched([pending, installed, released, broken])
  # A still-pending installer is never touched; every changed one is released.
  assert pending.release_calls == 0 and (pending.installed, pending.released) == (False, False)
  assert installed.release_calls == 1 and (installed.installed, installed.released) == (False, True)
  assert released.release_calls == 1 and (released.installed, released.released) == (False, True)
  assert broken.release_calls == 1 and broken.installed is True
  message = str(exc.value)
  assert "left 3 pending cache v2 installer(s) no longer pending" in message
  assert "<installed>" in message and "<broken>" in message and "calling thread" in message
  notes = getattr(exc.value, "__notes__", [])
  assert len(notes) == 1 and "release of broken refused" in notes[0], notes
  assert "<broken>" in notes[0]


def test_auto_precision_finish_view_requires_recorded_fp4_recipe(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """S5 refuses a plan whose recorded ``fp4_kwargs`` differ from the recipe the plan implies."""

  import copy

  from cache_dit.quantization import auto_precision

  _ap2_install_cpu_native(monkeypatch)
  recipe = {"weight_scale_search": "4o6"}
  model, _ = _ap2_model(seed=121)
  config = _ap2_plan_config("fixed_role",
                            low="nvfp4",
                            high="float8_per_row",
                            budget=1.0,
                            fp4_kwargs=recipe)
  quantize(model, config)
  payload = {
    "plan": copy.deepcopy(model._auto_precision_plan),
    "report": copy.deepcopy(model._auto_precision_result),
  }
  view = auto_precision._plan_finish_view(payload, config)
  assert view["fp4_recipe"] == recipe and view["uses_nvfp4"] is True

  payload["plan"]["fp4_kwargs"] = {}
  with pytest.raises(ValueError, match="do not match the FP4 recipe") as exc:
    auto_precision._plan_finish_view(payload, config)
  assert "regenerate" in str(exc.value)
  payload["plan"]["fp4_kwargs"] = {"weight_scale_search": "rtn"}
  with pytest.raises(ValueError, match="do not match the FP4 recipe"):
    auto_precision._plan_finish_view(payload, config)


def test_auto_precision_fixed_role_log_counts_selected_groups(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """The fixed-role S5 summary reports selected groups, not the layers those groups hold."""

  import logging

  _ap2_install_cpu_native(monkeypatch)
  captured: list[str] = []

  class _Capture(logging.Handler):

    def emit(self, record) -> None:
      captured.append(record.getMessage())

  ap_logger = logging.getLogger("cache_dit.quantization.auto_precision")
  handler = _Capture()
  model, _ = _ap2_model(seed=127)
  ap_logger.addHandler(handler)
  try:
    quantize(model, _ap2_fixed_config(budget=1.0))
  finally:
    ap_logger.removeHandler(handler)
  report = model._auto_precision_result
  selected_groups = sum(1 for row in report["groups"] if row["selected"])
  assert selected_groups == 7 and len(report["high_layers"]) == 13, report["high_layers"]
  lines = [text for text in captured if "policy=fixed_role" in text]
  assert lines, captured
  assert f"selected {selected_groups} group(s)" in lines[-1], lines[-1]
  assert f"selected {len(report['high_layers'])} group(s)" not in lines[-1]


class _AP6Chain(nn.Module):
  """Three-candidate linear chain with distinct shapes and no nonlinearity."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 5, bias=True)
    self.c = nn.Linear(5, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.c(self.b(self.a(hidden)))


class _AP6Branch(nn.Module):
  """Upstream candidate plus two output branches: a multi-output root."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 4, bias=False)
    self.c = nn.Linear(6, 2, bias=True)

  def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    first = self.a(hidden)
    return self.b(first), self.c(-first)


class _AP6NormModel(nn.Module):
  """Default ``requires_grad=True`` model whose forward uses a non-candidate LayerNorm."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.norm = nn.LayerNorm(6)
    self.b = nn.Linear(6, 3, bias=True)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.b(self.norm(self.a(hidden)))


class _AP6Noisy(nn.Module):
  """Stochastic op: phase alignment requires the reference RNG state."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    noise = torch.rand_like(hidden) * 0.2
    return self.b(self.a(hidden) + noise)


class _AP6Sample:
  """Root output object that exposes one tensor through ``.sample``."""

  def __init__(self, sample: torch.Tensor) -> None:
    self.sample = sample


class _AP6Sampled(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> _AP6Sample:
    return _AP6Sample(self.b(self.a(hidden)))


class _AP6GradGate(nn.Module):
  """Branch ``b`` only runs while autograd is disabled: partial missing hooks."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 6, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    out = self.a(hidden)
    if torch.is_grad_enabled():
      return torch.nn.functional.linear(out, self.b.weight, self.b.bias)
    return self.b(out)


class _AP6Skipped(nn.Module):
  """Candidate ``b`` exists but the root forward never calls it."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.a(hidden)


class _AP6NoisyEps(nn.Module):
  """Stochastic root whose noise scale is small enough to hide RNG desynchronisation."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 3, bias=False)
    self.eps = 0.01

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.b(self.a(hidden) + torch.rand_like(hidden) * self.eps)


class _AP6ZeroGrad(nn.Module):
  """Candidate ``b`` participates in the graph with a zero-multiplied output."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 6, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.a(hidden) + self.b(hidden) * 0.0


class _AP6PartialQkv(nn.Module):
  """QKV role group whose ``to_k`` candidate is never called."""

  def __init__(self) -> None:
    super().__init__()
    self.to_q = nn.Linear(6, 6, bias=False)
    self.to_k = nn.Linear(6, 6, bias=False)
    self.to_v = nn.Linear(6, 6, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.to_q(hidden) + self.to_v(hidden)


class _AP6NoBiasChain(nn.Module):
  """Bias-free chain whose zero input produces zero reference and quantized outputs."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 5, bias=False)
    self.c = nn.Linear(5, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.c(self.b(self.a(hidden)))


class _AP6GradBypass(nn.Module):
  """Bypasses every candidate ``__call__`` in grad mode: no candidate hook fires."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)
    self.b = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled():
      return self.b.forward(torch.nn.functional.linear(hidden, self.a.weight, self.a.bias))
    return self.b(self.a(hidden))


class _AP6NoGraph(nn.Module):
  """Root output does not depend on any candidate: no autograd graph to measure."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 6, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    self.a(hidden)
    return hidden * 2.0


class _AP6InplaceInput(nn.Module):
  """Mutates the root input in place after the pre-hook ran."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    hidden.mul_(1.0009765625)
    return self.a(hidden)


class _AP6InplaceOutput(nn.Module):
  """Mutates a candidate output in place after its forward hook ran."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    out = self.a(hidden)
    out.add_(0.0078125)
    return out


class _AP6CallTwice(nn.Module):
  """Calls one candidate twice inside a single root forward."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.a(hidden) + self.a(hidden * 0.5)


class _AP6KwargCall(nn.Module):
  """Calls one candidate with a keyword argument instead of ``layer(input)``."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.a(input=hidden)


class _AP6Single(nn.Module):
  """Single candidate used by the phase-runner unit tests."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)
    self.fail = False

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    if self.fail:
      raise RuntimeError("ap6 forward boom")
    return self.a(hidden)


class _AP6NonFinite(nn.Module):
  """Produces a non-finite root output."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.a(hidden) * float("inf")


class _AP6FakeQuantLinear(nn.Module):
  """CPU low-precision stand-in that keeps every packed fingerprint field."""

  def __init__(self, linear: nn.Linear, scales: dict, omit_fields: tuple[str, ...] = ()) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    key = (linear.out_features, linear.in_features)
    scale = scales.get(key, 0.97)
    weight_scale, bias_scale = scale if isinstance(scale, tuple) else (scale, scale)
    weight = linear.weight.detach()
    self.weight = nn.Parameter((weight.float() * weight_scale).to(weight.dtype),
                               requires_grad=False)
    if linear.bias is None:
      self.bias = None
    else:
      bias = linear.bias.detach()
      self.bias = nn.Parameter((bias.float() * bias_scale).to(bias.dtype), requires_grad=False)
    flat = weight.detach().to("cpu").contiguous().reshape(-1)
    raw = flat.view(torch.uint8).clone()
    packed = {
      "qweight": raw,
      "wscales": torch.tensor([raw.numel() % 251, 11], dtype=torch.uint8),
      "wglobal_scales": torch.tensor([float(weight_scale)], dtype=torch.float32),
    }
    for name, value in packed.items():
      if name in omit_fields:
        continue
      self.register_buffer(name, value, persistent=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(hidden, self.weight, self.bias)


def _ap6_install_cpu_native(monkeypatch: pytest.MonkeyPatch,
                            *,
                            scales: dict | None = None,
                            omit_fields: tuple[str, ...] = ()):
  """Install CPU stand-ins for the native FP4/FP8 low builds used by gradient tests."""

  from cache_dit.quantization import precision_plan
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  resolved = dict(scales or {})
  builds: list[nn.Linear] = []

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    builds.append(linear)
    return _AP6FakeQuantLinear(linear, resolved, omit_fields)

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device, mode
    builds.append(linear)
    return _AP6FakeQuantLinear(linear, resolved, omit_fields)

  monkeypatch.setattr(NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(fp8_linear_mod.QW8A8Linear, "from_linear", _fp8)
  return builds


def _ap6_model(factory, *, seed: int = 71, dim: int = 6, requires_grad: bool = False):
  torch.manual_seed(seed)
  model = factory().to(torch.bfloat16).eval()
  if not requires_grad:
    for parameter in model.parameters():
      parameter.requires_grad_(False)
  inputs = torch.randn(4, dim).to(torch.bfloat16)
  return model, inputs


def _ap6_config(calibration_fn,
                *,
                quant_type: str = "nvfp4",
                high: str = "float8_per_row",
                budget: float = 0.5,
                **extra):
  auto_precision = {
    "policy": "gradient",
    "high_quant_type": high,
    "budget_ratio": budget,
    "calibration_fn": calibration_fn,
  }
  auto_precision.update(extra)
  return QuantizeConfig(backend="cache_dit",
                        quant_type=quant_type,
                        regional_quantize=False,
                        auto_precision=auto_precision)


def _ap6_state(model: nn.Module, config: QuantizeConfig) -> dict:
  from cache_dit.quantization.auto_precision import _preflight_calibration_callback
  from cache_dit.quantization.auto_precision_distributed import resolve_context
  from cache_dit.quantization.auto_precision_transaction import AutoPrecisionTransaction
  from cache_dit.quantization.precision_plan import collect_auto_meta

  auto = config.get_auto_precision()
  metas = collect_auto_meta(model, config, config.quant_type, auto["high_quant_type"])
  supported_low = [name for name, meta in metas.items() if meta.low_reason is None]
  return {
    "model": model,
    "config": config,
    "auto": auto,
    "metas": metas,
    "supported_low": supported_low,
    "transaction": AutoPrecisionTransaction(model, supported_low),
    "plan": _preflight_calibration_callback(auto["calibration_fn"], "gradient"),
    "ctx": resolve_context(model),
  }


def _ap6_run(state: dict, calibration_fn=None, *, pending=None, **overrides):
  from cache_dit.quantization.auto_precision_gradient import run_gradient_calibration

  auto = dict(state["auto"])
  if calibration_fn is not None:
    auto["calibration_fn"] = calibration_fn
  auto.update(overrides)
  return run_gradient_calibration(state["model"], state["config"], auto, state["metas"],
                                  state["supported_low"],
                                  state["transaction"], auto["calibration_fn"], state["plan"],
                                  list(pending or ()), state["ctx"])


def _ap6_calibrate(inputs: torch.Tensor, phases: list[str] | None = None):

  def calibration_fn(module=None, phase=None):
    if phases is not None:
      phases.append(phase)
    module(inputs)

  return calibration_fn


def _ap6_no_grad_calibrate(module=None, phase=None):
  del phase
  with torch.no_grad():
    module(torch.zeros(4, 6, dtype=torch.bfloat16))


def _ap6_packed(model: nn.Module, names: list[str]) -> dict[str, tuple]:
  packed: dict[str, tuple] = {}
  for name in names:
    layer = model.get_submodule(name)
    packed[name] = tuple(
      (field,
       getattr(layer, field).detach().to("cpu").contiguous().reshape(-1).to(torch.uint8).clone())
      for field in ("qweight", "wscales", "wglobal_scales"))
  return packed


def _ap6_assert_packed_equal(first: dict[str, tuple], second: dict[str, tuple]) -> None:
  assert set(first) == set(second)
  for name in first:
    for (field, left), (right_field, right) in zip(first[name], second[name]):
      assert field == right_field
      assert torch.equal(left, right), f"{name}.{field} changed across rebuilds"


def _ap6_runner(model: nn.Module, calibration_fn, candidates: list[str] | None = None):
  from cache_dit.quantization.auto_precision import _preflight_calibration_callback
  from cache_dit.quantization.auto_precision_gradient import _GradientPhaseRunner

  plan = _preflight_calibration_callback(calibration_fn, "gradient")
  return _GradientPhaseRunner(model,
                              calibration_fn,
                              plan,
                              candidates=(list(candidates) if candidates is not None else ["a"]))


def _ap6_capture_hooks(model: nn.Module) -> dict[str, dict]:
  return {name: _ap2_capture(model)["hooks"][name] for name in dict(model.named_modules())}


def test_auto_precision_gradient_phase_contract(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization import auto_precision
  from cache_dit.quantization.auto_precision_distributed import DistributedContext

  _ap6_install_cpu_native(monkeypatch)
  helper = getattr(auto_precision, "_preflight_calibration_callback", None)
  assert helper is not None
  assert helper(lambda module=None, phase=None: None, "gradient") is not None
  assert helper(lambda **kwargs: None, "gradient") is not None
  with pytest.raises(TypeError, match="phase"):
    helper(lambda module: None, "gradient")

  model, inputs = _ap6_model(_AP6Chain)
  with pytest.raises(TypeError, match="phase"):
    _ap6_state(model, _ap6_config(lambda module: None))
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()

  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  widened = DistributedContext(initialized=True,
                               group=None,
                               group_name="world",
                               members=(0, 1),
                               rank=0,
                               world_size=2,
                               world_size_all=2,
                               backend="gloo",
                               native_tp=False,
                               global_rank=0)
  state["ctx"] = widened
  with pytest.raises(NotImplementedError, match="single-rank"):
    _ap6_run(state)
  state["ctx"] = DistributedContext(**{
    **widened.__dict__,
    "members": (0, ),
    "world_size": 1,
    "native_tp": True,
  })
  with pytest.raises(NotImplementedError, match="tensor-parallel"):
    _ap6_run(state)
  _ap2_assert_unchanged(model, snapshot, inputs, expected)

  fresh, fresh_inputs = _ap6_model(_AP6Chain, seed=72)
  live_state = _ap6_state(fresh, _ap6_config(_ap6_calibrate(fresh_inputs)))
  sharded = dict(live_state["metas"])
  layered = sharded["a"]
  sharded["a"] = type(layered)(**{
    **layered.__dict__,
    "shard_mode": "colwise",
    "tp_size": 2,
  })
  live_state["metas"] = sharded
  with pytest.raises(NotImplementedError, match="sharded candidate"):
    _ap6_run(live_state)
  assert isinstance(fresh.a, nn.Linear)

  minimal, minimal_inputs = _ap6_model(_AP6Chain, seed=73)
  minimal_state = _ap6_state(minimal, _ap6_config(_ap6_calibrate(minimal_inputs)))
  result = _ap6_run(minimal_state)
  assert result.observed_layers == {"a", "b", "c"}
  assert result.low_q == ["a", "b", "c"]
  assert result.report_fields["phase_forwards"] == 3

  assert helper(lambda module, phase: None, "gradient") is not None
  assert helper(lambda model=None, phase=None: None, "gradient") is not None
  positional, positional_inputs = _ap6_model(_AP6Chain, seed=74)
  positional_phases: list[str] = []

  def positional_callback(module, phase):
    positional_phases.append(phase)
    module(positional_inputs)

  positional_state = _ap6_state(positional, _ap6_config(positional_callback))
  positional_result = _ap6_run(positional_state)
  assert positional_phases == ["reference", "quantized", "reference_grad"]
  assert positional_result.observed_layers == {"a", "b", "c"}

  kwargs_model, kwargs_inputs = _ap6_model(_AP6Chain, seed=75)
  kwargs_phases: list[str] = []

  def kwargs_callback(**kwargs):
    kwargs_phases.append(kwargs["phase"])
    kwargs["module"](kwargs_inputs)

  kwargs_state = _ap6_state(kwargs_model, _ap6_config(kwargs_callback))
  kwargs_result = _ap6_run(kwargs_state)
  assert kwargs_phases == ["reference", "quantized", "reference_grad"]
  assert kwargs_result.observed_layers == {"a", "b", "c"}


def test_auto_precision_gradient_transaction_restores_repeatably(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision_transaction import AutoPrecisionTransaction
  from cache_dit.quantization.precision_plan import run_group

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Chain)
  config = _ap6_config(_ap6_calibrate(inputs))
  names = ["a", "b", "c"]
  model._is_quantized = True
  model._quantize_type = "float8_per_row"
  model._fp8_quantized_layers = ("a", )
  transaction = AutoPrecisionTransaction(model, names)
  before = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  original_hooks = {name: model.get_submodule(name)._forward_hooks for name in names}
  shell_hooks: list[tuple[int, int]] = []
  for cycle in range(3):
    low_q, low_skip = run_group(model, config, config.quant_type, names)
    assert low_q == names and not low_skip
    packed = _ap6_packed(model, names)
    if cycle == 0:
      first_packed = packed
    else:
      _ap6_assert_packed_equal(first_packed, packed)
    transaction.restore_bf16_surface()
    assert all(transaction.is_bf16_shell(name) for name in names)
    assert not hasattr(model, "_fp4_quantized_layers")
    assert model._is_quantized is True
    assert model._quantize_type == "float8_per_row"
    assert model._fp8_quantized_layers == ("a", )
    with torch.no_grad():
      assert torch.equal(model(inputs), expected)
    for name in names:
      layer = model.get_submodule(name)
      assert isinstance(layer, nn.Linear)
      snapshot = transaction._layers[name]
      assert layer._forward_hooks == original_hooks[name]
      assert layer._forward_hooks is not original_hooks[name]
      assert layer._forward_hooks is not snapshot.hook_attrs["_forward_hooks"]
      assert layer.weight.shape == snapshot.weight_shape
      assert layer.weight.dtype == snapshot.weight_dtype
      assert layer.weight.device == snapshot.weight_device
      shell_hooks.append((id(layer), id(layer._forward_hooks)))
  assert len({item[0] for item in shell_hooks}) == 9
  assert len({item[1] for item in shell_hooks}) == 9
  assert _ap2_capture(model) == before
  assert transaction.refs and transaction._layers
  transaction.rollback()
  assert _ap2_capture(model) == before
  with pytest.raises(RuntimeError, match="open transaction"):
    transaction.restore_bf16_surface()

  fresh = _AP6Chain().to(torch.bfloat16).eval()
  other = AutoPrecisionTransaction(fresh, names)
  other.module = _AP6Chain().to(torch.bfloat16).eval()
  with pytest.raises(RuntimeError, match="captured module root"):
    other.restore_bf16_surface()
  committed = AutoPrecisionTransaction(_AP6Chain().to(torch.bfloat16).eval(), names)
  committed.commit()
  with pytest.raises(RuntimeError, match="open transaction"):
    committed.restore_bf16_surface()


def test_auto_precision_gradient_transaction_preserves_hook_registry(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.quantization.auto_precision_transaction import AutoPrecisionTransaction
  from cache_dit.quantization.precision_plan import run_group

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Chain)
  config = _ap6_config(_ap6_calibrate(inputs))
  names = ["a", "b", "c"]
  HookRegistry.check_if_exists_or_initialize(model.a).register_hook(ModelHook(), "ap6_hook")
  transaction = AutoPrecisionTransaction(model, names)
  assert transaction._layers["a"].registry_names == ("ap6_hook", )
  for cycle in range(2):
    run_group(model, config, config.quant_type, names)
    transaction.restore_bf16_surface()
    registry = model.a.__dict__.get(HookRegistry._registry_attr)
    assert tuple(getattr(registry, "_hook_order", ())) == ("ap6_hook", )
    assert transaction._layers["a"].registry_names == ("ap6_hook", )
  transaction.rollback()
  assert _ap2_capture(model)["registry"]["a"] == ("ap6_hook", )


def test_auto_precision_gradient_minimal_run(monkeypatch: pytest.MonkeyPatch) -> None:
  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Chain)
  phases: list[str] = []
  calibration_fn = _ap6_calibrate(inputs, phases)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  result = _ap6_run(state, calibration_fn)
  assert phases == ["reference", "quantized", "reference_grad"]
  assert result.low_q == ["a", "b", "c"] and result.low_skip == {}
  assert result.observed_layers == {"a", "b", "c"}
  assert set(result.scores) == {"a", "b", "c"}
  assert set(result.benefits) == {"a", "b", "c"}
  report = result.report_fields
  for name in result.scores:
    assert result.benefits[name] == pytest.approx(result.scores[name])
    assert result.benefits[name] == pytest.approx(report["layer_scores"][name])
    assert result.scores[name] >= abs(report["layer_signed_benefits"][name]) - 1e-9
  assert report["gradient_steps"] == 1
  assert report["phase_forwards"] == 3
  assert report["gradient_builds"] == 2
  assert report["signaled_steps"] == 1 and report["no_signal_steps"] == 0
  assert 0.7 <= report["consistency"] <= 1.3
  assert report["reference_grad_alignment_rel_l2"] == 0.0
  assert report["saved_tensor_bytes"] > 0
  assert report["low_fingerprint"]
  assert isinstance(model.a, _AP6FakeQuantLinear)
  assert isinstance(model.c, _AP6FakeQuantLinear)
  assert all(parameter.grad is None for parameter in model.parameters())
  import json

  json.dumps(report, allow_nan=False)
  json.dumps(result.scores, allow_nan=False)


def test_auto_precision_gradient_numerical_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
  import json

  from cache_dit.quantization import auto_precision_gradient

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Branch)
  phases: list[str] = []
  calibration_fn = _ap6_calibrate(inputs, phases)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  backwards: list[int] = []
  original_backward = torch.autograd.backward

  def _spy_backward(tensors, *args, **kwargs):
    backwards.append(len(tensors))
    return original_backward(tensors, *args, **kwargs)

  monkeypatch.setattr(torch.autograd, "backward", _spy_backward)
  saved_spy: list[int] = []
  original_pack = auto_precision_gradient._SavedTensorStash.pack

  def _spy_pack(self, tensor):
    packed = original_pack(self, tensor)
    saved_spy.append(int(packed[1].numel()) * int(packed[1].element_size()))
    return packed

  monkeypatch.setattr(auto_precision_gradient._SavedTensorStash, "pack", _spy_pack)
  dots: list[tuple[str, str, str]] = []
  original_dot = torch.dot

  def _spy_dot(left, right):
    dots.append((str(left.device), str(left.dtype), str(right.dtype)))
    return original_dot(left, right)

  monkeypatch.setattr(torch, "dot", _spy_dot)
  result = _ap6_run(state, calibration_fn)
  assert backwards == [2]
  assert phases == ["reference", "quantized", "reference_grad"]
  assert result.observed_layers == {"a", "b", "c"}
  report = result.report_fields
  assert report["saved_tensor_pack_calls"] == len(saved_spy)
  assert report["saved_tensor_bytes"] == sum(saved_spy)
  assert report["saved_tensor_bytes"] > 0
  assert abs(report["consistency"] - 1.0) < 0.05
  assert dots and all(item == ("cpu", "torch.float64", "torch.float64") for item in dots)
  assert all(parameter.grad is None for parameter in model.parameters())
  assert report["layer_observed_steps"] == {"a": 1, "b": 1, "c": 1}
  json.dumps(report, allow_nan=False)
  first_packed = _ap6_packed(model, ["a", "b", "c"])
  fresh, fresh_inputs = _ap6_model(_AP6Branch, seed=71)
  second = _ap6_run(_ap6_state(fresh, _ap6_config(_ap6_calibrate(fresh_inputs))))
  assert second.report_fields["low_fingerprint"] == report["low_fingerprint"]
  _ap6_assert_packed_equal(first_packed, _ap6_packed(fresh, ["a", "b", "c"]))


def test_auto_precision_gradient_signs_and_multi_step(monkeypatch: pytest.MonkeyPatch) -> None:
  _ap6_install_cpu_native(monkeypatch, scales={(5, 6): (1.03, 1.0)})
  model, inputs = _ap6_model(_AP6Chain)
  generated: list[torch.Tensor] = []

  def calibration_fn(module=None, phase=None):
    torch.manual_seed(1000 + len(generated))
    current = torch.randn(4, 6).to(torch.bfloat16)
    generated.append(current)
    module(current)

  state = _ap6_state(model, _ap6_config(calibration_fn, gradient_steps=2))
  result = _ap6_run(state, calibration_fn)
  report = result.report_fields
  assert report["gradient_steps"] == 2
  assert report["phase_forwards"] == 6
  assert report["gradient_builds"] == 3
  assert report["signaled_steps"] == 2
  assert len(generated) == 6
  assert len(report["consistency_per_step"]) == 2
  assert report["layer_observed_steps"] == {"a": 2, "b": 2, "c": 2}
  for name in ("a", "b", "c"):
    assert result.scores[name] == pytest.approx(report["layer_scores"][name])
    assert result.benefits[name] == pytest.approx(result.scores[name])
    assert result.scores[name] >= abs(report["layer_signed_benefits"][name]) - 1e-9
  assert any(report["layer_signed_benefits"][name] < 0
             for name in report["layer_signed_benefits"]), (
               "the rescaled-weight candidate must produce at least one negative signed dot")
  assert report["consistency"] == pytest.approx(sum(report["consistency_per_step"]) / 2.0)


class _AP6Nested(nn.Module):
  """Re-enters the root module once during a forward."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)
    self.recurse = False
    self._nested = False

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    out = self.a(hidden)
    if self.recurse and not self._nested:
      self._nested = True
      out = out + self(hidden * 0.0)
      self._nested = False
    return out


class _AP6ListOut(nn.Module):
  """Single-level list output."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> list[torch.Tensor]:
    out = self.a(hidden)
    return [out, out * 2.0]


class _AP6UnsupportedOut(nn.Module):
  """Root output the flattener must reject."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6, 3, bias=False)

  def forward(self, hidden: torch.Tensor) -> dict:
    return {"out": self.a(hidden)}


class _AP6GatedTiny(nn.Module):
  """Huge unperturbed output plus a tiny perturbed second output scaled by ``factor``."""

  def __init__(self) -> None:
    super().__init__()
    self.big = nn.Linear(6, 3, bias=False)
    self.tiny = nn.Linear(6, 5, bias=False)
    self.tiny_out = nn.Linear(5, 2, bias=False)
    self.factor = 1e-6

  def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return self.big(hidden), self.tiny_out(self.tiny(hidden)) * self.factor


def test_auto_precision_gradient_forced_replay_and_rng(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision_gradient import (
    GradientCalibrationError,
    _alignment_report,
  )

  _ap6_install_cpu_native(monkeypatch)
  model, _inputs = _ap6_model(_AP6Single)
  seen: list[torch.Tensor] = []
  handle = model.register_forward_hook(lambda _module, args, kwargs, output: seen.append(args[0]),
                                       with_kwargs=True)
  generated: list[torch.Tensor] = []

  def calibration_fn(module=None, phase=None):
    del phase
    torch.manual_seed(2000 + len(generated) * 17)
    current = torch.randn(4, 6).to(torch.bfloat16)
    generated.append(current.clone())
    module(current)

  try:
    runner = _ap6_runner(model, calibration_fn)
    reference = runner.run("reference")
    quantized = runner.run("quantized")
    grad = runner.run("reference_grad")
  finally:
    handle.remove()
  assert len(generated) == 3 and len(seen) == 3
  assert not torch.equal(generated[0], generated[1])
  assert torch.equal(seen[0], generated[0])
  assert torch.equal(seen[1], generated[0])
  assert torch.equal(seen[2], generated[0])
  assert torch.equal(reference.cpu_outputs[0], quantized.cpu_outputs[0])
  assert not torch.equal(seen[1], generated[1])
  assert _alignment_report(grad, reference) == 0.0
  assert grad.gradients == {}
  assert grad.release() == []
  assert all(parameter.grad is None for parameter in model.parameters())

  torch.manual_seed(77)
  noisy, _ = _ap6_model(_AP6Noisy, seed=78)
  noisy_inputs = torch.randn(4, 6).to(torch.bfloat16)
  noisy_runner = _ap6_runner(noisy, _ap6_calibrate(noisy_inputs))
  noisy_reference = noisy_runner.run("reference")
  noisy_quantized = noisy_runner.run("quantized")
  noisy_grad = noisy_runner.run("reference_grad")
  assert _alignment_report(noisy_grad, noisy_reference) == 0.0
  assert _alignment_report(noisy_quantized, noisy_reference) == 0.0
  noisy_grad.release()
  noisy_quantized.release()
  noisy_reference.release()

  monkeypatch.setattr(torch.random, "set_rng_state", lambda state: None)
  noisy_runner = _ap6_runner(noisy, _ap6_calibrate(noisy_inputs))
  noisy_reference = noisy_runner.run("reference")
  stale_quantized = noisy_runner.run("quantized")
  with pytest.raises(GradientCalibrationError, match="rel_l2"):
    _alignment_report(stale_quantized, noisy_reference)
  stale_quantized.release()
  stale = noisy_runner.run("reference_grad")
  with pytest.raises(GradientCalibrationError, match="rel_l2"):
    _alignment_report(stale, noisy_reference)
  stale.release()
  noisy_reference.release()


def test_auto_precision_gradient_capture_is_not_a_cpu_alias(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Single)
  live: list[torch.Tensor] = []
  handle = model.register_forward_hook(lambda _module, _args, _kwargs, output: live.append(output),
                                       with_kwargs=True)
  try:
    runner = _ap6_runner(model, _ap6_calibrate(inputs))
    reference = runner.run("reference")
  finally:
    handle.remove()
  captured = reference.cpu_outputs[0]
  assert captured.data_ptr() != live[0].data_ptr()
  expected = captured.clone()
  live[0].add_(5.0)
  assert torch.equal(captured, expected)
  reference.release()


def test_auto_precision_gradient_phase_runner_errors(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision_gradient import GradientCalibrationError

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Single)

  with pytest.raises(GradientCalibrationError, match="never called the root module"):
    _ap6_runner(model, lambda module=None, phase=None: None).run("reference")
  with pytest.raises(GradientCalibrationError, match="module.forward"):
    _ap6_runner(model, lambda module=None, phase=None: module.forward(inputs)).run("reference")

  def _twice(module=None, phase=None):
    del phase
    module(inputs)
    module(inputs)

  with pytest.raises(GradientCalibrationError, match="multiple root forward calls"):
    _ap6_runner(model, _twice).run("reference")

  nested, nested_inputs = _ap6_model(_AP6Nested, seed=79)
  nested.recurse = True
  with pytest.raises(GradientCalibrationError, match="nested root forward call"):
    _ap6_runner(nested, _ap6_calibrate(nested_inputs)).run("reference")

  failing, failing_inputs = _ap6_model(_AP6Single, seed=80)
  failing.fail = True

  def _swallow(module=None, phase=None):
    del phase
    try:
      module(failing_inputs)
    except RuntimeError:
      return

  with pytest.raises(GradientCalibrationError, match="produced no root output"):
    _ap6_runner(failing, _swallow).run("reference")

  non_finite, non_finite_inputs = _ap6_model(_AP6NonFinite, seed=81)
  with pytest.raises(GradientCalibrationError, match="non-finite"):
    _ap6_runner(non_finite, _ap6_calibrate(non_finite_inputs)).run("reference")

  unsupported, unsupported_inputs = _ap6_model(_AP6UnsupportedOut, seed=82)
  with pytest.raises(GradientCalibrationError, match="can only flatten"):
    _ap6_runner(unsupported, _ap6_calibrate(unsupported_inputs)).run("reference")

  class _Stateful:
    pass

  with pytest.raises(GradientCalibrationError, match="cannot replay root argument"):
    _ap6_runner(model, lambda module=None, phase=None: module(_Stateful())).run("reference")
  with pytest.raises(GradientCalibrationError, match="cannot replay root argument"):
    _ap6_runner(model,
                lambda module=None, phase=None: module(inputs, extra=_Stateful())).run("reference")

  listed, listed_inputs = _ap6_model(_AP6ListOut, seed=83)
  runner = _ap6_runner(listed, _ap6_calibrate(listed_inputs))
  listed_capture = runner.run("reference")
  assert len(listed_capture.signature) == 2
  assert listed_capture.signature[1].offset == listed_capture.signature[0].numel
  listed_capture.release()

  sampled, sampled_inputs = _ap6_model(_AP6Sampled, seed=84)
  runner = _ap6_runner(sampled, _ap6_calibrate(sampled_inputs))
  sampled_capture = runner.run("reference")
  assert len(sampled_capture.signature) == 1
  sampled_capture.release()

  twice, twice_inputs = _ap6_model(_AP6CallTwice, seed=85)
  with pytest.raises(GradientCalibrationError, match="called 2 times") as exc_info:
    _ap6_runner(twice, _ap6_calibrate(twice_inputs)).run("reference")
  assert "'a'" in str(exc_info.value) and "reference" in str(exc_info.value)

  keyword, keyword_inputs = _ap6_model(_AP6KwargCall, seed=86)
  with pytest.raises(GradientCalibrationError, match="called as layer"):
    _ap6_runner(keyword, _ap6_calibrate(keyword_inputs)).run("reference")

  inplace_input, inplace_inputs = _ap6_model(_AP6InplaceInput, seed=87)
  with pytest.raises(GradientCalibrationError, match="in-place mutation"):
    _ap6_runner(inplace_input, _ap6_calibrate(inplace_inputs)).run("reference")

  inplace_output, inplace_outputs = _ap6_model(_AP6InplaceOutput, seed=88)
  with pytest.raises(GradientCalibrationError, match="in-place mutation"):
    _ap6_runner(inplace_output, _ap6_calibrate(inplace_outputs)).run("reference")

  runner = _ap6_runner(model, _ap6_no_grad_calibrate)
  runner.run("reference").release()
  runner.run("quantized").release()
  with pytest.raises(GradientCalibrationError, match="requires grad|no_grad"):
    runner.run("reference_grad")

  inference_model, inference_inputs = _ap6_model(_AP6Single, seed=111)
  inference_runner = _ap6_runner(inference_model, _ap6_calibrate(inference_inputs))
  inference_runner.run("reference").release()
  inference_runner.run("quantized").release()
  with pytest.raises(GradientCalibrationError, match="inference_mode"):
    with torch.inference_mode():
      inference_runner.run("reference_grad")

  quantized_model, quantized_inputs = _ap6_model(_AP6Single, seed=89)
  runner = _ap6_runner(quantized_model, _ap6_calibrate(quantized_inputs))
  runner.run("reference").release()
  runner.run("quantized").release()
  quantized_model.a = _AP6FakeQuantLinear(quantized_model.a, {})
  with pytest.raises(GradientCalibrationError, match="exact nn.Linear"):
    runner.run("reference_grad")


def test_auto_precision_gradient_missing_tensor_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision_gradient import GradientCalibrationError

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6GradGate)
  state = _ap6_state(model, _ap6_config(_ap6_calibrate(inputs)))
  result = _ap6_run(state)
  assert result.observed_layers == {"a"}
  assert result.report_fields["layer_observed_steps"] == {"a": 1}
  assert set(result.report_fields["layer_scores"]) == {"a"}
  assert result.scores["b"] == 0.0
  assert "b" not in result.observed_layers

  bypass, bypass_inputs = _ap6_model(_AP6GradBypass, seed=90)
  state = _ap6_state(bypass, _ap6_config(_ap6_calibrate(bypass_inputs)))
  with pytest.raises(GradientCalibrationError, match="no candidate output tensor hook fired"):
    _ap6_run(state)

  no_graph, no_graph_inputs = _ap6_model(_AP6NoGraph, seed=91)
  state = _ap6_state(no_graph, _ap6_config(_ap6_calibrate(no_graph_inputs)))
  with pytest.raises(GradientCalibrationError, match="does not require grad"):
    _ap6_run(state)


def test_auto_precision_gradient_guard_errors(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.quantization.auto_precision_gradient import GradientCalibrationError

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Chain)
  calibration_fn = _ap6_calibrate(inputs)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()

  dirty = _ap6_state(model, _ap6_config(calibration_fn))
  model.a.weight.grad = torch.zeros_like(model.a.weight)
  with pytest.raises(GradientCalibrationError, match="never overwrite user gradients"):
    _ap6_run(dirty)
  model.a.weight.grad = None
  _ap2_assert_unchanged(model, snapshot, inputs, expected)

  hooked = _ap6_model(_AP6Chain, seed=92)[0]
  HookRegistry.check_if_exists_or_initialize(hooked.a).register_hook(ModelHook(), "ap6_hook")
  hooked_state = _ap6_state(hooked, _ap6_config(calibration_fn))
  with pytest.raises(NotImplementedError, match="HookRegistry"):
    _ap6_run(hooked_state)

  for attribute, value, match in (
    ("_is_cached", True, "cache v1"),
    ("_cache_dit_v2_installed", True, "cache v2"),
    ("_cache_dit_cache_mode", "v2", "cache v2"),
    ("_cache_dit_instrumentation", object(), "instrumentation"),
    ("_cache_dit_v2_installer", type("_Installed", (), {"installed": True})(), "cache v2"),
  ):
    fresh, fresh_inputs = _ap6_model(_AP6Chain, seed=93)
    setattr(fresh, attribute, value)
    state = _ap6_state(fresh, _ap6_config(_ap6_calibrate(fresh_inputs)))
    with pytest.raises(RuntimeError, match=match):
      _ap6_run(state)
    assert isinstance(fresh.a, nn.Linear)

  compiled, compiled_inputs = _ap6_model(_AP6Chain, seed=94)
  compiled.__dict__["_orig_mod"] = object()
  with pytest.raises(RuntimeError, match="compiled"):
    _ap6_run(_ap6_state(compiled, _ap6_config(_ap6_calibrate(compiled_inputs))))

  offloaded, offloaded_inputs = _ap6_model(_AP6Chain, seed=95)
  offloaded.__dict__["_cache_dit_layerwise_offload_handles"] = [object()]
  with pytest.raises(RuntimeError, match="offload"):
    _ap6_run(_ap6_state(offloaded, _ap6_config(_ap6_calibrate(offloaded_inputs))))

  pending, pending_inputs = _ap6_model(_AP6Chain, seed=96)
  suspend_calls: list[str] = []

  class _PendingInstaller:

    installed = False

    def suspend_calibration(self):
      import contextlib

      suspend_calls.append("suspend")
      return contextlib.nullcontext()

  installer = _PendingInstaller()
  pending.__dict__["_cache_dit_v2_installer"] = installer
  state = _ap6_state(pending, _ap6_config(_ap6_calibrate(pending_inputs)))
  with pytest.raises(RuntimeError, match="pending cache-v2 installer"):
    _ap6_run(state)
  with pytest.raises(NotImplementedError, match="suspend_calibration"):
    _ap6_run(state, pending=[object()])
  result = _ap6_run(state, pending=[installer])
  assert suspend_calls == ["suspend"] * 3
  assert result.report_fields["pending_v2_installers"] == 1

  fused, fused_inputs = _ap6_model(_AP6Chain, seed=97)
  fused_config = QuantizeConfig(backend="cache_dit",
                                quant_type="nvfp4",
                                regional_quantize=False,
                                fp4_fused_mlp=True,
                                auto_precision={
                                  "policy": "gradient",
                                  "calibration_fn": _ap6_calibrate(fused_inputs),
                                })
  with pytest.raises(NotImplementedError, match="fp8_fused_mlp/fp4_fused_mlp"):
    _ap6_run(_ap6_state(fused, fused_config))

  torch.manual_seed(98)
  float_model = _AP6Chain().eval()
  float_inputs = torch.randn(4, 6)
  with pytest.raises(ValueError, match="at least one candidate layer"):
    _ap6_run(_ap6_state(float_model, _ap6_config(_ap6_calibrate(float_inputs))))
  mixed_model, mixed_inputs = _ap6_model(_AP6Chain, seed=98)
  mixed_state = _ap6_state(mixed_model, _ap6_config(_ap6_calibrate(mixed_inputs)))
  mixed_model.a = mixed_model.a.float()
  mixed_state["supported_low"] = ["a"]
  mixed_state["metas"] = {"a": mixed_state["metas"]["a"]}
  with pytest.raises(NotImplementedError, match="BF16 candidate weights"):
    _ap6_run(mixed_state)

  _ap6_install_cpu_native(monkeypatch, omit_fields=("qweight", ))
  missing, missing_inputs = _ap6_model(_AP6Chain, seed=99)
  with pytest.raises(RuntimeError, match="missing the required packed field"):
    _ap6_run(_ap6_state(missing, _ap6_config(_ap6_calibrate(missing_inputs))))


def test_auto_precision_gradient_requires_grad_isolation_and_rollback(
    monkeypatch: pytest.MonkeyPatch) -> None:
  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6NormModel, requires_grad=True)
  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  assert model.norm.weight.requires_grad is True
  assert model.a.weight.requires_grad is True
  result = _ap6_run(state)
  assert result.observed_layers == {"a", "b"}
  assert all(parameter.grad is None for parameter in model.parameters())
  assert model.norm.weight.requires_grad is True
  assert model.norm.bias.requires_grad is True
  assert isinstance(model.norm, nn.LayerNorm)
  assert result.report_fields["layer_observed_steps"] == {"a": 1, "b": 1}

  failing, failing_inputs = _ap6_model(_AP6NormModel, seed=104, requires_grad=True)
  calibration_fn = _ap6_calibrate(failing_inputs)
  state = _ap6_state(failing, _ap6_config(calibration_fn))
  before = _ap2_capture(failing)
  flags_before = {name: parameter.requires_grad for name, parameter in failing.named_parameters()}
  hooks_before = _ap6_capture_hooks(failing)
  with torch.no_grad():
    expected = failing(failing_inputs).clone()
  original_backward = torch.autograd.backward

  def _boom(*_args, **_kwargs):
    raise RuntimeError("ap6 backward boom")

  monkeypatch.setattr(torch.autograd, "backward", _boom)
  with pytest.raises(RuntimeError, match="ap6 backward boom"):
    _ap6_run(state)
  monkeypatch.setattr(torch.autograd, "backward", original_backward)
  assert all(parameter.grad is None for parameter in failing.parameters())
  assert {
    name: parameter.requires_grad
    for name, parameter in failing.named_parameters()
  } == flags_before
  assert _ap6_capture_hooks(failing) == hooks_before
  state["transaction"].rollback()
  assert _ap2_capture(failing) == before
  _ap2_assert_unchanged(failing, before, failing_inputs, expected)


def test_auto_precision_gradient_releases_graph_before_final_build(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import weakref

  from cache_dit.quantization import auto_precision_gradient as gradient

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Branch)
  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn, gradient_steps=2))
  saved_refs: list[weakref.ref] = []
  observations: list[tuple] = []
  original_pack = gradient._SavedTensorStash.pack

  def _spy_pack(self, tensor):
    packed = original_pack(self, tensor)
    saved_refs.append(weakref.ref(packed[1]))
    return packed

  monkeypatch.setattr(gradient._SavedTensorStash, "pack", _spy_pack)
  original_build = gradient._build_low_surface

  def _spy_build(module, config, supported_low, fingerprint):
    observations.append(
      ("build", fingerprint.builds, sum(1 for ref in saved_refs if ref() is not None)))
    return original_build(module, config, supported_low, fingerprint)

  monkeypatch.setattr(gradient, "_build_low_surface", _spy_build)
  original_backward = torch.autograd.backward

  def _spy_backward(tensors, *args, **kwargs):
    observations.append(("backward", -1, sum(1 for ref in saved_refs if ref() is not None)))
    return original_backward(tensors, *args, **kwargs)

  monkeypatch.setattr(torch.autograd, "backward", _spy_backward)
  result = _ap6_run(state)
  assert result.report_fields["gradient_builds"] == 3
  builds = [(index, alive) for kind, index, alive in observations if kind == "build"]
  backwards = [alive for kind, _index, alive in observations if kind == "backward"]
  assert builds == [(0, 0), (1, 0), (2, 0)]
  assert len(backwards) == 2 and all(alive > 0 for alive in backwards)


def test_auto_precision_gradient_memory_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision_gradient import (
    GradientCalibrationError,
    _DevicePeakTracker,
  )

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Chain)
  weight_bytes = sum(parameter.numel() * parameter.element_size()
                     for parameter in model.parameters())
  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  result = _ap6_run(state)
  report = result.report_fields
  host = report["host_stash"]
  assert host["weights_bytes"] == weight_bytes
  assert host["peak_bytes"] > host["weights_bytes"]
  assert host["limit_bytes"] is None
  for stage in ("reference", "quantized", "reference_grad", "backward"):
    assert host["peak_by_stage"][stage] > host["weights_bytes"]
  assert report["saved_tensor_bytes"] > 0
  assert report["device_peaks"]["allocated_bytes"] == 0
  assert report["device_peaks"]["limit_bytes"] is None
  assert set(report["device_peaks"]["by_phase"]) == {
    "reference",
    "low_build",
    "quantized",
    "teacher_forced",
    "restore",
    "reference_grad",
    "backward",
    "final_low_build",
  }
  assert host["formula"].startswith("weights + replay + root + saved")
  layers = [model.get_submodule(name) for name in ("a", "b", "c")]
  x_y_bytes = sum(4 * (layer.in_features + layer.out_features) * 2 for layer in layers)
  delta_bytes = sum(4 * layer.out_features * 4 for layer in layers)
  grad_bytes = sum(4 * layer.out_features * 2 for layer in layers)
  components = host["components_by_stage"]
  assert components["quantized"]["layers"] == x_y_bytes + delta_bytes
  assert components["reference_grad"]["layers"] == delta_bytes
  assert components["backward"]["layers"] == delta_bytes + grad_bytes
  assert "process_memory" in report and report["process_memory"]["rss_bytes"] > 0
  assert report["calibration_wall_seconds"] > 0

  below, below_inputs = _ap6_model(_AP6Chain, seed=105)
  below_snapshot = _ap2_capture(below)
  with torch.no_grad():
    below_expected = below(below_inputs).clone()
  below_state = _ap6_state(below,
                           _ap6_config(_ap6_calibrate(below_inputs), gradient_max_host_bytes=8))
  with pytest.raises(GradientCalibrationError, match="smaller than the exact BF16 weight stash"):
    _ap6_run(below_state)
  _ap2_assert_unchanged(below, below_snapshot, below_inputs, below_expected)

  tight, tight_inputs = _ap6_model(_AP6Chain, seed=106)
  tight_state = _ap6_state(
    tight, _ap6_config(_ap6_calibrate(tight_inputs), gradient_max_host_bytes=weight_bytes + 1))
  with pytest.raises(GradientCalibrationError, match="gradient_max_host_bytes"):
    _ap6_run(tight_state)
  assert isinstance(tight.a, nn.Linear)

  resets: list[str] = []
  measured = {"allocated": 0, "reserved": 0, "resident": 0}
  monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats",
                      lambda device: resets.append(str(device)))
  monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: measured["resident"])
  monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: measured["allocated"])
  monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: measured["reserved"])
  tracker = _DevicePeakTracker([torch.device("cuda:0"), torch.device("cpu")], 1024)
  measured["resident"] = 400
  tracker.begin("reference")
  measured["allocated"] = 912
  measured["reserved"] = 768
  assert tracker.end("reference") == {"allocated": 912, "allocated_delta": 512, "reserved": 768}
  assert resets == ["cuda:0"]
  measured["resident"] = 400
  tracker.begin("backward")
  measured["allocated"] = 2048
  with pytest.raises(GradientCalibrationError, match="gradient_max_device_bytes=1024"):
    tracker.end("backward")
  measured["resident"] = 400
  tracker.begin("quantized")
  measured["allocated"] = 656
  measured["reserved"] = 4096
  assert tracker.end("quantized") == {"allocated": 656, "allocated_delta": 256, "reserved": 4096}
  assert tracker.by_phase["reference"] == {
    "allocated": 912,
    "allocated_delta": 512,
    "reserved": 768
  }
  assert tracker.all_allocated == 2048
  assert tracker.all_allocated_delta == 1648
  assert tracker.all_reserved == 4096
  with pytest.raises(RuntimeError, match="not reset before"):
    tracker.end("reference")

  # A cached allocator reserved block that dwarfs the cap never trips it: only the phase's own
  # allocated delta is charged.
  cached = _DevicePeakTracker([torch.device("cuda:0")], 1024)
  measured["resident"] = 1 << 30
  cached.begin("reference")
  measured["allocated"] = (1 << 30) + 256
  measured["reserved"] = 2 << 30
  assert cached.end("reference") == {
    "allocated": (1 << 30) + 256,
    "allocated_delta": 256,
    "reserved": 2 << 30
  }

  # A device cap on a CPU-only tree can not measure anything and fails closed instead of no-oping.
  with pytest.raises(GradientCalibrationError, match="requires at least one CUDA device"):
    _DevicePeakTracker([torch.device("cpu")], 1024)
  _DevicePeakTracker([torch.device("cpu")], None)


def test_auto_precision_gradient_no_signal_and_consistency_action(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization import auto_precision_gradient as gradient
  from cache_dit.quantization.auto_precision_gradient import GradientCalibrationError

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6NoBiasChain)
  zero = torch.zeros_like(inputs)
  calls: list[str] = []

  def calibration_fn(module=None, phase=None):
    current = zero if len(calls) < 3 else inputs
    calls.append(phase)
    module(current)

  state = _ap6_state(model, _ap6_config(calibration_fn, gradient_steps=2))
  result = _ap6_run(state, calibration_fn)
  report = result.report_fields
  assert report["gradient_steps"] == 2
  assert report["no_signal_steps"] == 1
  assert report["signaled_steps"] == 1
  assert len(report["consistency_per_step"]) == 1
  assert report["layer_observed_steps"] == {"a": 1, "b": 1, "c": 1}
  assert report["phase_forwards"] == 6

  _ap6_install_cpu_native(monkeypatch, scales={(3, 6): 1.0})
  tiny_factors = [1.0, 1e-6]
  tiny_calls = [0]

  def tiny_calibration(module=None, phase=None):
    module.factor = tiny_factors[min(tiny_calls[0] // 3, len(tiny_factors) - 1)]
    tiny_calls[0] += 1
    module(tiny_inputs[0])

  tiny, tiny_inputs = _ap6_model(_AP6GatedTiny, seed=107)
  state = _ap6_state(tiny, _ap6_config(tiny_calibration, gradient_steps=2))
  mixed = _ap6_run(state, tiny_calibration)
  assert mixed.report_fields["no_signal_steps"] == 1
  assert mixed.report_fields["signaled_steps"] == 1
  assert mixed.report_fields["layer_observed_steps"] == {"big": 1, "tiny": 1, "tiny_out": 1}
  assert mixed.report_fields["consistency"] == pytest.approx(
    mixed.report_fields["consistency_per_step"][0])

  all_tiny, all_tiny_inputs = _ap6_model(_AP6GatedTiny, seed=110)

  def tiny_only(module=None, phase=None):
    del phase
    module(all_tiny_inputs)

  all_tiny_state = _ap6_state(all_tiny, _ap6_config(tiny_only, gradient_steps=2))
  with pytest.raises(GradientCalibrationError, match="produced no signal"):
    _ap6_run(all_tiny_state)
  monkeypatch.setattr(gradient, "_NO_SIGNAL_RATIO", 0.0)
  forced_model, forced_inputs = _ap6_model(_AP6GatedTiny, seed=110)

  def forced_calibration(module=None, phase=None):
    del phase
    module(forced_inputs)

  forced_state = _ap6_state(forced_model, _ap6_config(forced_calibration, gradient_steps=2))
  forced = _ap6_run(forced_state, forced_calibration)
  assert forced.report_fields["no_signal_steps"] == 0
  assert forced.report_fields["signaled_steps"] == 2
  monkeypatch.setattr(gradient, "_NO_SIGNAL_RATIO", 1e-12)

  _ap6_install_cpu_native(monkeypatch)
  window_model, window_inputs = _ap6_model(_AP6Chain, seed=108)
  window_fn = _ap6_calibrate(window_inputs)
  monkeypatch.setattr(gradient, "_CONSISTENCY_WINDOW", (1.10, 1.30))
  warnings: list[tuple] = []
  monkeypatch.setattr(gradient.logger, "warning", lambda message, *args: warnings.append(
    (message, args)))
  warned = _ap6_run(_ap6_state(window_model, _ap6_config(window_fn)))
  assert warned.report_fields["consistency_window"] == [1.10, 1.30]
  assert any("consistency" in str(message) % args if args else "consistency" in str(message)
             for message, args in warnings)
  error_model, error_inputs = _ap6_model(_AP6Chain, seed=109)
  error_fn = _ap6_calibrate(error_inputs)
  error_state = _ap6_state(error_model, _ap6_config(error_fn, gradient_consistency="error"))
  with pytest.raises(GradientCalibrationError, match="outside the accepted window"):
    _ap6_run(error_state)
  assert isinstance(error_model.a, nn.Linear)


def test_auto_precision_gradient_payload_and_plan(monkeypatch: pytest.MonkeyPatch,
                                                  tmp_path) -> None:
  import json

  from cache_dit.quantization.auto_precision import build_role_groups, select_groups
  from cache_dit.quantization.auto_precision import _preflight_tp_surface
  from cache_dit.quantization.auto_precision_gradient import _build_gradient_payload
  from cache_dit.quantization.auto_precision_plan import (
    dump_auto_precision_plan,
    load_auto_precision_plan,
    validate_auto_precision_plan_data,
  )

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Branch, requires_grad=True)
  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  result = _ap6_run(state, calibration_fn)
  surface = _preflight_tp_surface(model, state["config"])
  payload = _build_gradient_payload(model,
                                    state["config"],
                                    state["metas"],
                                    state["supported_low"],
                                    result,
                                    auto=state["auto"],
                                    surface=surface,
                                    tp_mode="unsharded",
                                    ctx=state["ctx"])
  assert set(payload) == {"plan", "report"}
  validate_auto_precision_plan_data(payload["plan"])
  report = payload["report"]
  json.dumps(report, allow_nan=False)
  assert report["policy"] == "gradient"
  assert report["gradient_steps"] == 1 and report["phase_forwards"] == 3
  assert "calibration_steps" not in report
  assert set(report["high_layers"]).isdisjoint(report["low_layers"])
  assert set(report["high_layers"]) | set(report["low_layers"]) == set(result.low_q)
  for key in ("budget_ratio", "groups", "selected_params", "total_params", "exclude_layers",
              "eligible_params", "budget_scope", "budget_base", "budget_params", "precision_plan",
              "unsupported_layers", "ineligible_groups", "allocator", "aggregation", "distributed",
              "observed_layers", "statistics_notes", "gradient", "low_quant_type",
              "high_quant_type"):
    assert key in report, key
  groups = build_role_groups(model, state["metas"], set(result.low_q))
  selected, budget_params, selected_params = select_groups(groups,
                                                           0.5,
                                                           result.scores,
                                                           policy="gradient",
                                                           eligible_groups=groups,
                                                           budget_scope="eligible",
                                                           allocator="score",
                                                           benefit_by_group=result.benefits)
  assert sorted(report["high_layers"]) == sorted(name for group in selected
                                                 for name in group.layer_names)
  assert report["selected_params"] == selected_params
  assert report["budget_params"] == budget_params
  rows = {row["name"]: row for row in report["groups"]}
  assert set(rows) == set(result.scores)
  assert all(rows[name]["score"] == pytest.approx(result.scores[name]) for name in rows)
  assert all(rows[name]["benefit"] == pytest.approx(result.benefits[name]) for name in rows)
  assert all(rows[name]["benefit"] == pytest.approx(result.scores[name]) for name in rows)

  density = _build_gradient_payload(model,
                                    state["config"],
                                    state["metas"],
                                    state["supported_low"],
                                    result,
                                    auto={
                                      **state["auto"], "allocator": "density"
                                    },
                                    surface=surface,
                                    tp_mode="unsharded",
                                    ctx=state["ctx"])
  density_rows = {row["name"]: row for row in density["report"]["groups"]}
  assert all(density_rows[name]["benefit"] == pytest.approx(result.benefits[name])
             for name in density_rows)
  assert all(density_rows[name]["benefit"] == pytest.approx(result.scores[name])
             for name in density_rows)
  manual, _budget, manual_selected = select_groups(groups,
                                                   0.5,
                                                   result.scores,
                                                   policy="gradient",
                                                   eligible_groups=groups,
                                                   budget_scope="eligible",
                                                   allocator="density",
                                                   benefit_by_group=result.benefits)
  assert sorted(density["report"]["high_layers"]) == sorted(name for group in manual
                                                            for name in group.layer_names)
  assert density["report"]["selected_params"] == manual_selected

  path = tmp_path / "gradient-plan.json"
  dump_auto_precision_plan(str(path), payload["plan"])
  reloaded = load_auto_precision_plan(str(path))
  assert reloaded == payload["plan"]
  assert reloaded["report"]["gradient_steps"] == 1
  assert validate_auto_precision_plan_data(reloaded) == reloaded


def test_auto_precision_gradient_unobserved_candidate_is_ineligible(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision import _preflight_tp_surface
  from cache_dit.quantization.auto_precision_gradient import _build_gradient_payload

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Skipped, seed=112, requires_grad=True)
  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  result = _ap6_run(state, calibration_fn)
  assert result.observed_layers == {"a"}
  assert result.scores["b"] == 0.0
  assert result.report_fields["layer_observed_steps"] == {"a": 1}
  surface = _preflight_tp_surface(model, state["config"])
  for budget, expected_high in ((0.5, []), (1.0, ["a"])):
    payload = _build_gradient_payload(model,
                                      state["config"],
                                      state["metas"],
                                      state["supported_low"],
                                      result,
                                      auto={
                                        **state["auto"], "budget_ratio": budget
                                      },
                                      surface=surface,
                                      tp_mode="unsharded",
                                      ctx=state["ctx"])
    report = payload["report"]
    assert sorted(report["high_layers"]) == expected_high
    assert set(report["low_layers"]) == {"a", "b"} - set(expected_high)
    assert "b" in report["low_layers"]
    rows = {row["name"]: row for row in report["groups"]}
    assert rows["b"]["eligible"] is False
    assert rows["b"]["observed"] is False
    assert rows["b"]["selection_reason"] == "ineligible_high_precision"
    assert [entry["name"] for entry in report["ineligible_groups"]] == ["b"]
    assert report["ineligible_groups"][0]["reasons"] == ["b: unobserved_gradient"]
    assert report["eligible_params"] == state["metas"]["a"].num_params


def test_auto_precision_gradient_density_uses_magnitude_benefit(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision import build_role_groups, select_groups
  from cache_dit.quantization.auto_precision import _preflight_tp_surface
  from cache_dit.quantization.auto_precision_gradient import _build_gradient_payload

  _ap6_install_cpu_native(monkeypatch, scales={(5, 6): (1.03, 1.0)})
  model, inputs = _ap6_model(_AP6Chain, seed=71, requires_grad=True)
  generated: list[torch.Tensor] = []

  def calibration_fn(module=None, phase=None):
    torch.manual_seed(1000 + len(generated))
    current = torch.randn(4, 6).to(torch.bfloat16)
    generated.append(current)
    module(current)

  state = _ap6_state(model, _ap6_config(calibration_fn, gradient_steps=2, budget_ratio=0.7))
  result = _ap6_run(state, calibration_fn)
  signed = result.report_fields["layer_signed_benefits"]
  assert any(value < 0 for value in signed.values())
  assert all(result.benefits[name] == pytest.approx(result.scores[name]) for name in result.scores)
  assert all(result.scores[name] >= abs(signed[name]) - 1e-9 for name in result.scores)
  surface = _preflight_tp_surface(model, state["config"])
  payload = _build_gradient_payload(model,
                                    state["config"],
                                    state["metas"],
                                    state["supported_low"],
                                    result,
                                    auto={
                                      **state["auto"], "allocator": "density"
                                    },
                                    surface=surface,
                                    tp_mode="unsharded",
                                    ctx=state["ctx"])
  report = payload["report"]
  groups = build_role_groups(model, state["metas"], set(result.low_q))
  magnitude_benefit = {group.name: result.scores[group.name] for group in groups}
  expected, _budget, expected_params = select_groups(groups,
                                                     0.7,
                                                     result.scores,
                                                     policy="gradient",
                                                     eligible_groups=groups,
                                                     budget_scope="eligible",
                                                     allocator="density",
                                                     benefit_by_group=magnitude_benefit)
  assert sorted(report["high_layers"]) == sorted(name for group in expected
                                                 for name in group.layer_names)
  assert report["selected_params"] == expected_params
  signed_benefit = {group.name: signed[group.name] for group in groups}
  rejected, _budget, _params = select_groups(groups,
                                             0.7,
                                             result.scores,
                                             policy="gradient",
                                             eligible_groups=groups,
                                             budget_scope="eligible",
                                             allocator="density",
                                             benefit_by_group=signed_benefit)
  assert sorted(name for group in expected for name in group.layer_names) != sorted(
    name for group in rejected for name in group.layer_names), (
      "the signed diagnostic must not reproduce the magnitude selection")
  rows = {row["name"]: row for row in report["groups"]}
  assert all(rows[name]["benefit"] == pytest.approx(result.scores[name]) for name in rows)
  assert sorted(report["high_layers"]) == ["b", "c"]
  assert sorted(name for group in rejected for name in group.layer_names) == ["a", "c"]


def test_auto_precision_gradient_partial_group_is_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision import _preflight_tp_surface
  from cache_dit.quantization.auto_precision_gradient import _build_gradient_payload

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6PartialQkv, seed=115, requires_grad=True)
  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn, budget_ratio=1.0))
  result = _ap6_run(state, calibration_fn)
  assert result.observed_layers == {"to_q", "to_v"}
  assert set(result.scores) == {"<root>:qkv"}
  assert result.scores["<root>:qkv"] > 0
  payload = _build_gradient_payload(model,
                                    state["config"],
                                    state["metas"],
                                    state["supported_low"],
                                    result,
                                    auto=state["auto"],
                                    surface=_preflight_tp_surface(model, state["config"]),
                                    tp_mode="unsharded",
                                    ctx=state["ctx"])
  report = payload["report"]
  assert report["high_layers"] == {}
  assert sorted(report["low_layers"]) == ["to_k", "to_q", "to_v"]
  assert [entry["name"] for entry in report["ineligible_groups"]] == ["<root>:qkv"]
  assert report["ineligible_groups"][0]["reasons"] == ["to_k: unobserved_gradient"]
  rows = {row["name"]: row for row in report["groups"]}
  assert rows["<root>:qkv"]["eligible"] is False
  assert rows["<root>:qkv"]["observed"] is True
  assert rows["<root>:qkv"]["selection_reason"] == "ineligible_high_precision"


def test_auto_precision_gradient_observed_zero_gradient_stays_eligible(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision import _preflight_tp_surface
  from cache_dit.quantization.auto_precision_gradient import _build_gradient_payload

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6ZeroGrad, seed=114, requires_grad=True)
  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  result = _ap6_run(state, calibration_fn)
  assert result.observed_layers == {"a", "b"}
  assert result.scores["a"] > 0
  assert result.scores["b"] == 0.0
  assert result.report_fields["layer_observed_steps"] == {"a": 1, "b": 1}
  payload = _build_gradient_payload(model,
                                    state["config"],
                                    state["metas"],
                                    state["supported_low"],
                                    result,
                                    auto=state["auto"],
                                    surface=_preflight_tp_surface(model, state["config"]),
                                    tp_mode="unsharded",
                                    ctx=state["ctx"])
  report = payload["report"]
  assert report["ineligible_groups"] == []
  assert report["high_layers"] == {"a": "float8_per_row"}
  assert sorted(report["low_layers"]) == ["b"]
  rows = {row["name"]: row for row in report["groups"]}
  assert rows["b"]["eligible"] is True
  assert rows["b"]["observed"] is True
  assert rows["b"]["score"] == 0.0


def test_auto_precision_gradient_stochastic_root_aligns(monkeypatch: pytest.MonkeyPatch) -> None:
  _ap6_install_cpu_native(monkeypatch)
  for steps in (1, 2):
    model, inputs = _ap6_model(_AP6Noisy, seed=113)
    calibration_fn = _ap6_calibrate(inputs)
    state = _ap6_state(model, _ap6_config(calibration_fn, gradient_steps=steps))
    result = _ap6_run(state, calibration_fn)
    report = result.report_fields
    assert report["reference_grad_alignment_rel_l2"] == 0.0
    assert report["signaled_steps"] == steps
    assert len(report["consistency_per_step"]) == steps
    assert all(0.95 <= value <= 1.05 for value in report["consistency_per_step"])
    assert 0.95 <= report["consistency"] <= 1.05
    assert result.observed_layers == {"a", "b"}


@pytest.mark.parametrize("eps", [0.01, 0.001])
def test_auto_precision_gradient_stochastic_root_with_rng_consuming_callback(
    monkeypatch: pytest.MonkeyPatch, eps: float) -> None:
  _ap6_install_cpu_native(monkeypatch)
  model, _inputs = _ap6_model(_AP6NoisyEps, seed=116)
  model.eps = eps
  generated: list[torch.Tensor] = []

  def calibration_fn(module=None, phase=None):
    torch.manual_seed(3000 + len(generated) * 7)
    current = torch.randn(4, 6).to(torch.bfloat16)
    generated.append(current)
    module(current)

  state = _ap6_state(model, _ap6_config(calibration_fn, gradient_steps=2))
  result = _ap6_run(state, calibration_fn)
  report = result.report_fields
  assert report["reference_grad_alignment_rel_l2"] == 0.0
  assert report["signaled_steps"] == 2
  assert len(report["consistency_per_step"]) == 2
  assert len(generated) == 6
  assert all(0.95 <= value <= 1.05 for value in report["consistency_per_step"])
  assert 0.95 <= report["consistency"] <= 1.05
  assert result.observed_layers == {"a", "b"}
  for name in ("a", "b"):
    assert result.scores[name] >= 0.95


def test_auto_precision_gradient_rng_saved_after_replay_recording(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization import auto_precision_gradient as gradient

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Single)
  events: list[str] = []
  original_record = gradient._record_replay
  original_save = gradient._GradientPhaseRunner._save_rng

  def _spy_record(value, path):
    events.append("record")
    return original_record(value, path)

  def _spy_save(self):
    events.append("save")
    assert self._replay_args is not None
    assert gradient._replay_devices(self._replay_args) == {inputs.device}
    return original_save(self)

  monkeypatch.setattr(gradient, "_record_replay", _spy_record)
  monkeypatch.setattr(gradient._GradientPhaseRunner, "_save_rng", _spy_save)
  runner = _ap6_runner(model, _ap6_calibrate(inputs))
  reference = runner.run("reference")
  assert events.count("save") == 1
  assert events.index("save") > events.index("record")
  assert runner._rng_cpu is not None
  reference.release()


def test_auto_precision_gradient_cpu_endpoint_counterproof() -> None:
  """A CPU ``to(copy=True)`` intermediate endpoint is not a valid autograd input."""

  leaf = torch.randn(4, dtype=torch.float64, requires_grad=True)
  intermediate = leaf * 2.0
  cpu_endpoint = intermediate.to("cpu", copy=True)
  surrogate = (intermediate * 3.0).sum()
  gradients = torch.autograd.grad(surrogate, [cpu_endpoint], allow_unused=True)
  assert type(cpu_endpoint.grad_fn).__name__ == "ToCopyBackward0"
  assert gradients == (None, )
  direct = torch.autograd.grad(surrogate, [intermediate], allow_unused=True)
  assert direct[0] is not None
  assert torch.equal(direct[0], torch.full((4, ), 3.0, dtype=torch.float64))


def _ap6_public_quantize(monkeypatch: pytest.MonkeyPatch,
                         model_factory,
                         calibration_fn,
                         *,
                         seed: int = 71,
                         requires_grad: bool = True,
                         **config_kwargs):
  """Run the public ``cache_dit.quantize`` entry point for ``policy="gradient"``."""

  import cache_dit

  model, inputs = _ap6_model(model_factory, seed=seed, requires_grad=requires_grad)
  config = _ap6_config(calibration_fn, **config_kwargs)
  cache_dit.quantize(model, config)
  return model, inputs, config


def test_auto_precision_gradient_public_entry_point_runs(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.auto_precision import _validate_plan_payload
  from cache_dit.quantization.auto_precision_plan import validate_auto_precision_plan_data

  builds = _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Chain, requires_grad=True)
  snapshot = _ap2_capture(model)
  phases: list[str] = []
  calibration_fn = _ap6_calibrate(inputs, phases)
  import cache_dit

  cache_dit.quantize(model, _ap6_config(calibration_fn))
  assert phases == ["reference", "quantized", "reference_grad"]
  report = model._auto_precision_result
  plan = model._auto_precision_plan
  assert report["gradient"]["gradient_builds"] == 2
  assert len(builds) == 6 + len(report["high_layers"]), (
    "one gradient step builds three low layers twice plus the high pass")
  assert report["policy"] == "gradient" and plan["report"]["policy"] == "gradient"
  assert report["gradient_steps"] == 1 and report["phase_forwards"] == 3
  assert "calibration_steps" not in report
  _validate_plan_payload({"plan": plan, "report": report})
  validate_auto_precision_plan_data(plan)
  assert sorted(report["high_layers"]) == sorted(plan["high_layers"])
  assert set(report["high_layers"]) | set(report["low_layers"]) == {"a", "b", "c"}
  assert set(report["high_layers"].values()) <= {"float8_per_row"}
  assert set(report["low_layers"].values()) <= {"nvfp4"}
  assert report["gradient"]["consistency"] > 0.0
  assert report["gradient"]["observed_layers"] == ["a", "b", "c"]
  assert all(isinstance(model.get_submodule(name), _AP6FakeQuantLinear) for name in ("a", "b", "c"))
  assert all(parameter.grad is None for parameter in model.parameters())
  after = _ap2_capture(model)
  assert after["hooks"] == snapshot["hooks"], "gradient calibration leaked torch hooks"
  assert after["training"] == snapshot["training"]
  assert after["instance_forward"] == snapshot["instance_forward"]
  assert after["registry"] == snapshot["registry"]
  with torch.no_grad():
    assert torch.isfinite(model(inputs)).all()


@pytest.mark.parametrize("allocator", ["score", "density"])
def test_auto_precision_gradient_public_selection_matches_report(monkeypatch: pytest.MonkeyPatch,
                                                                 allocator: str) -> None:
  from cache_dit.quantization.auto_precision import RoleGroup, select_groups

  _ap6_install_cpu_native(monkeypatch)
  model, _inputs, _config = _ap6_public_quantize(monkeypatch,
                                                 _AP6Branch,
                                                 _ap6_calibrate(
                                                   torch.randn(4, 6, dtype=torch.bfloat16)),
                                                 allocator=allocator,
                                                 budget_ratio=0.5)
  report = model._auto_precision_result
  gradient = report["gradient"]
  layer_scores = gradient["layer_scores"]
  signed = gradient["layer_signed_benefits"]
  rows = report["groups"]
  groups = [
    RoleGroup(name=row["name"],
              role=row["role"],
              layer_names=tuple(row["layer_names"]),
              num_params=row["num_params"]) for row in rows
  ]
  scores = {row["name"]: row["score"] for row in rows}
  for row in rows:
    expected = sum(layer_scores[name] for name in row["layer_names"])
    assert row["score"] == pytest.approx(expected), row["name"]
    assert row["benefit"] == pytest.approx(row["score"]), row["name"]
  assert all(layer_scores[name] >= abs(signed[name]) - 1e-9 for name in layer_scores)
  benefits = {row["name"]: row["benefit"] for row in rows}
  eligible = [group for group, row in zip(groups, rows) if row["eligible"]]
  expected, budget_params, selected_params = select_groups(
    groups,
    report["budget_ratio"],
    scores,
    policy="gradient",
    eligible_groups=eligible,
    budget_scope=report["budget_scope"],
    allocator=allocator,
    benefit_by_group=(benefits if allocator == "density" else None))
  assert report["high_layers"] == {
    name: "float8_per_row"
    for name in sorted(name for group in expected for name in group.layer_names)
  }
  assert report["selected_params"] == selected_params
  assert report["budget_params"] == budget_params
  assert report["allocator"] == allocator
  assert report["aggregation"] == "gradient_step_mean"


@pytest.mark.parametrize("allocator", ["score", "density"])
def test_auto_precision_gradient_report_is_bounded_and_json_safe(monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path, allocator: str) -> None:
  import json

  from cache_dit.quantization.auto_precision import _validate_plan_payload
  from cache_dit.quantization.auto_precision_plan import (
    dump_auto_precision_plan,
    load_auto_precision_plan,
    validate_auto_precision_plan_data,
  )

  _ap6_install_cpu_native(monkeypatch)
  model, _inputs, _config = _ap6_public_quantize(monkeypatch,
                                                 _AP6NormModel,
                                                 _ap6_calibrate(
                                                   torch.randn(4, 6, dtype=torch.bfloat16)),
                                                 allocator=allocator,
                                                 budget_ratio=0.6,
                                                 gradient_steps=2)
  report = model._auto_precision_result
  plan = model._auto_precision_plan
  encoded = json.dumps(report, allow_nan=False)
  assert json.loads(encoded) == report
  gradient = report["gradient"]
  assert gradient["gradient_steps"] == 2 and gradient["phase_forwards"] == 6
  assert gradient["no_signal_steps"] + gradient["signaled_steps"] == 2
  assert len(gradient["consistency_per_step"]) == gradient["signaled_steps"]
  assert all(not isinstance(value, (dict, list)) for value in gradient["layer_scores"].values())
  assert all(not isinstance(value, (dict, list))
             for value in gradient["layer_observed_steps"].values())
  path = tmp_path / "gradient-plan.json"
  dump_auto_precision_plan(str(path), plan)
  reloaded = load_auto_precision_plan(str(path))
  assert reloaded == plan
  assert validate_auto_precision_plan_data(reloaded) == reloaded
  assert reloaded["report"] == report

  def _tampered(mutate):
    payload = json.loads(json.dumps({"plan": plan, "report": report}, allow_nan=False))
    mutate(payload["report"]["gradient"])
    payload["plan"]["report"] = payload["report"]
    return payload

  with pytest.raises(ValueError, match="bounded gradient schema"):
    _validate_plan_payload(_tampered(lambda block: block.__setitem__("layer_steps", {})))
  with pytest.raises(ValueError, match="gradient.layer_scores"):
    _validate_plan_payload(
      _tampered(lambda block: block.__setitem__("layer_scores", {"a": {
        "0": 1.0
      }})))

  def _bad_phase_count(block):
    block["phase_forwards"] = 4

  bad = _tampered(_bad_phase_count)
  bad["report"]["phase_forwards"] = 4
  with pytest.raises(ValueError, match="three phases"):
    _validate_plan_payload(bad)
  with pytest.raises(ValueError, match="must match the gradient block"):
    _validate_plan_payload(_tampered(lambda block: block.__setitem__("phase_forwards", 4)))
  with pytest.raises(ValueError, match="one value per signaled"):
    _validate_plan_payload(
      _tampered(lambda block: block.__setitem__("consistency_per_step", [1.0] * 5)))
  with pytest.raises(ValueError, match="non-candidate layers"):
    _validate_plan_payload(_tampered(lambda block: block.__setitem__("observed_layers", ["nope"])))
  with pytest.raises(ValueError, match="gradient"):
    payload = _tampered(lambda block: block.pop("consistency"))
    _validate_plan_payload(payload)


def test_auto_precision_gradient_plan_replays_bitexact_without_callback(
    monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization import auto_precision
  from cache_dit.quantization import auto_precision_gradient
  from cache_dit.quantization.auto_precision_plan import (
    dump_auto_precision_plan,
    load_auto_precision_plan,
  )

  _ap6_install_cpu_native(monkeypatch)
  generated, generated_inputs, _config = _ap6_public_quantize(monkeypatch,
                                                              _AP6Branch,
                                                              _ap6_calibrate(
                                                                torch.randn(4,
                                                                            6,
                                                                            dtype=torch.bfloat16)),
                                                              budget_ratio=0.5)
  plan = generated._auto_precision_plan
  report = generated._auto_precision_result
  path = tmp_path / "gradient-replay.json"
  dump_auto_precision_plan(str(path), plan)
  loaded = load_auto_precision_plan(str(path))
  assert loaded == plan

  def _forbidden(*_args, **_kwargs):
    raise AssertionError("gradient replay must not run any calibration callback")

  monkeypatch.setattr(auto_precision_gradient, "run_gradient_calibration", _forbidden)
  monkeypatch.setattr(auto_precision, "_preflight_calibration_callback", _forbidden)
  monkeypatch.setattr(auto_precision, "_stage_calibrate", _forbidden)
  monkeypatch.setattr(auto_precision, "_stage_low_pass", _forbidden)
  replay, replay_inputs = _ap6_model(_AP6Branch, requires_grad=True)
  assert torch.equal(generated_inputs, replay_inputs)
  replay_config = QuantizeConfig(backend="cache_dit",
                                 quant_type="nvfp4",
                                 regional_quantize=False,
                                 auto_precision={
                                   "policy": "replay",
                                   "plan_path": str(path),
                                 })
  import cache_dit

  cache_dit.quantize(replay, replay_config)
  assert replay._auto_precision_plan == plan
  replay_report = replay._auto_precision_result
  assert replay_report["policy"] == "replay"
  for key in ("high_layers", "low_layers", "budget_ratio", "groups", "selected_params",
              "total_params", "eligible_params", "budget_params", "exclude_layers",
              "gradient_steps", "phase_forwards", "gradient"):
    assert key in replay_report and key in report, key
  assert replay_report["high_layers"] == report["high_layers"]
  assert replay_report["gradient"] == report["gradient"]
  with torch.no_grad():
    for left, right in zip(generated(generated_inputs), replay(replay_inputs), strict=True):
      assert torch.equal(left, right), "replay of the gradient plan is not bit-exact"


def test_auto_precision_gradient_s0_rejections_happen_before_mutation(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import weakref

  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.quantization import QuantizeConfig
  import cache_dit

  cases = []

  def _cache_v2_installed(model, inputs):
    model.__dict__["_cache_dit_v2_installed"] = True

  cases.append(("_cache_dit_v2_installed", _cache_v2_installed, RuntimeError, "cache v2"))
  cases.append(("_cache_dit_cache_mode",
                lambda model, inputs: model.__dict__.__setitem__("_cache_dit_cache_mode", "v2"),
                RuntimeError, "cache v2 mode"))
  cases.append(
    ("_cache_dit_instrumentation",
     lambda model, inputs: model.__dict__.__setitem__("_cache_dit_instrumentation", object()),
     RuntimeError, "instrumentation"))
  cases.append(("cache_v1", lambda model, inputs: model.__dict__.__setitem__("_is_cached", True),
                RuntimeError, "cache v1"))
  cases.append(("compiled", lambda model, inputs: model.__dict__.__setitem__("_orig_mod", object()),
                RuntimeError, "compiled"))
  cases.append(("offload", lambda model, inputs: model.__dict__.__setitem__(
    "_cache_dit_layerwise_offload_handles", [object()]), RuntimeError, "offload"))
  cases.append(
    ("tp_overlap",
     lambda model, inputs: model.__dict__.__setitem__("_cache_dit_tp_overlap_pending", True),
     NotImplementedError, "TP overlap"))
  cases.append(("legacy_tp",
                lambda model, inputs: model.a.__dict__.__setitem__("_cache_dit_tp_spec", object()),
                NotImplementedError, "legacy DTensor TP shard metadata"))
  cases.append(("hook_registry", lambda model, inputs: HookRegistry.check_if_exists_or_initialize(
    model.a).register_hook(ModelHook(), "ap6_s0_hook"), NotImplementedError, "HookRegistry"))
  cases.append(("cp_gather", lambda model, inputs: HookRegistry.check_if_exists_or_initialize(
    model).register_hook(ModelHook(), "cp_output---ap6"), NotImplementedError,
                "context-parallel output-gather"))
  cases.append(("cp_size", lambda model, inputs: model.__dict__.__setitem__(
    "_parallelism_config", SimpleNamespace(_flat_cp_mesh=SimpleNamespace(size=lambda: 2))),
                NotImplementedError, "context parallelism"))

  keepalive: list[object] = []

  def _installed_ref(model, inputs):

    class _Installed:
      installed = True

      def release(self):
        return None

    installer = _Installed()
    keepalive.append(installer)
    model.__dict__["_cache_dit_v2_installer_ref"] = weakref.ref(installer)

  cases.append(("installed_installer_ref", _installed_ref, RuntimeError, "cache v2 installer"))

  def _dirty_grad(model, inputs):
    model.a.weight.grad = torch.zeros_like(model.a.weight)

  cases.append(("dirty_grad", _dirty_grad, RuntimeError, "never overwrite user gradients"))

  for label, corrupt, error, match in cases:
    _ap6_install_cpu_native(monkeypatch)
    model, inputs = _ap6_model(_AP6Chain, requires_grad=True)
    with torch.no_grad():
      expected = model(inputs).clone()
    corrupt(model, inputs)
    corrupt_snapshot = _ap2_capture(model)
    calls: list[str] = []
    config = _ap6_config(_ap6_calibrate(inputs, calls))
    with pytest.raises(error, match=match):
      cache_dit.quantize(model, config)
    assert calls == [], label
    assert not hasattr(model, "_auto_precision_plan"), label
    assert not hasattr(model, "_auto_precision_result"), label
    assert not hasattr(model, "_is_quantized"), label
    assert _ap2_capture(model) == corrupt_snapshot, label
    with torch.no_grad():
      assert torch.equal(model(inputs), expected), label

  _ap6_install_cpu_native(monkeypatch)
  fused, fused_inputs = _ap6_model(_AP6Chain, requires_grad=True)
  fused_snapshot = _ap2_capture(fused)
  fused_config = QuantizeConfig(backend="cache_dit",
                                quant_type="nvfp4",
                                regional_quantize=False,
                                fp4_fused_mlp=True,
                                auto_precision={
                                  "policy": "gradient",
                                  "calibration_fn": _ap6_calibrate(fused_inputs),
                                })
  with pytest.raises(NotImplementedError, match="fp8_fused_mlp/fp4_fused_mlp"):
    cache_dit.quantize(fused, fused_config)
  assert _ap2_capture(fused) == fused_snapshot


@pytest.mark.parametrize(
  "phase_failure",
  ["reference", "quantized", "reference_grad", "backward", "selection", "s5", "final_low_build"])
def test_auto_precision_gradient_injected_failures_roll_back(monkeypatch: pytest.MonkeyPatch,
                                                             phase_failure: str) -> None:
  """Every injected failure restores the module, its flags, hooks and gradients."""

  from cache_dit.quantization import auto_precision
  from cache_dit.quantization import auto_precision_gradient
  import cache_dit

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6NormModel, requires_grad=True)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  phases: list[str] = []

  def calibration_fn(module=None, phase=None):
    phases.append(phase)
    if phase == phase_failure:
      raise RuntimeError(f"injected {phase_failure} failure")
    module(inputs)

  if phase_failure == "backward":

    def _backward(*_args, **_kwargs):
      raise RuntimeError("injected backward failure")

    monkeypatch.setattr(torch.autograd, "backward", _backward)
  elif phase_failure == "selection":

    def _select(*_args, **_kwargs):
      raise RuntimeError("injected selection failure")

    monkeypatch.setattr(auto_precision, "select_groups", _select)
  elif phase_failure == "s5":

    def _mix(*_args, **_kwargs):
      raise RuntimeError("injected s5 failure")

    monkeypatch.setattr(auto_precision, "set_mixed_metadata", _mix)
  elif phase_failure == "final_low_build":
    original_run_group = auto_precision_gradient.run_group
    calls = {"low": 0}

    def _run_group(module, config, quant_type, names, *args, **kwargs):
      if quant_type == config.quant_type:
        calls["low"] += 1
        if calls["low"] == 2:
          raise RuntimeError("injected final_low_build failure")
      return original_run_group(module, config, quant_type, names, *args, **kwargs)

    monkeypatch.setattr(auto_precision_gradient, "run_group", _run_group)

  with pytest.raises(RuntimeError, match=f"injected {phase_failure} failure"):
    cache_dit.quantize(model, _ap6_config(calibration_fn))
  assert all(parameter.grad is None for parameter in model.parameters())
  assert _ap2_capture(model) == snapshot
  assert not hasattr(model, "_is_quantized")
  with torch.no_grad():
    assert torch.equal(model(inputs), expected)
  if phase_failure in ("reference", "quantized", "reference_grad"):
    assert phases == ["reference", "quantized", "reference_grad"][:len(phases)]


def test_auto_precision_gradient_cross_thread_install_is_released(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """A calibration forward on another thread installs behind the suspension: fail and release."""

  import contextlib
  import threading

  import cache_dit

  _ap6_install_cpu_native(monkeypatch)

  class _PendingInstaller:
    installed = False
    released = False

    def suspend_calibration(self):
      return contextlib.nullcontext()

    def release(self):
      self.installed = False
      self.released = True

  for inject_error in (False, True):
    model, inputs = _ap6_model(_AP6Chain, requires_grad=True)
    installer = _PendingInstaller()
    model.__dict__["_cache_dit_v2_installer"] = installer
    snapshot = _ap2_capture(model)
    with torch.no_grad():
      expected = model(inputs).clone()

    def calibration_fn(module=None, phase=None):
      module(inputs)
      if phase != "quantized":
        return

      worker_errors: list[BaseException] = []

      def _worker():
        try:
          with torch.no_grad():
            module(inputs)
        except BaseException as exc:  # noqa: BLE001 - the phase guard rejects the extra call
          worker_errors.append(exc)

      installer.installed = True
      thread = threading.Thread(target=_worker)
      thread.start()
      thread.join()
      assert worker_errors, "the second root forward must be rejected by the phase guard"
      if inject_error:
        raise RuntimeError("calibration boom")

    matcher = "calibration boom" if inject_error else "no longer pending"
    with pytest.raises(RuntimeError, match=matcher):
      cache_dit.quantize(model, _ap6_config(calibration_fn))
    assert installer.released is True and installer.installed is False
    assert _ap2_capture(model) == snapshot
    assert all(parameter.grad is None for parameter in model.parameters())
    with torch.no_grad():
      assert torch.equal(model(inputs), expected)


def test_auto_precision_gradient_under_pending_cache_v2_installs_after_calibration(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """A pending cache v2 installer is suspended per phase and stays pending until after quantize."""

  import cache_dit
  from cache_dit.caching.block_adapters import BlockAdapterRegister
  from cache_dit.caching.v2.installer import BlockDispatchInstaller

  _ap6_install_cpu_native(monkeypatch)
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
  transformer, inputs = _normalized_cache_v2_fixture("dit")
  adapter = BlockAdapterRegister.get_adapter(transformer)
  phases: list[str] = []
  suspensions: list[tuple[int, int]] = []

  def _calibrate(module=None, phase=None):
    phases.append(phase)
    local = module._cache_dit_v2_installer._calibration_local
    before = getattr(local, "depth", 0)
    module(**inputs)
    suspensions.append((before, len(getattr(local, "forward_suspended", []) or [])))

  installs: list[str] = []
  original_install = BlockDispatchInstaller.install

  def _install(self, *args, **kwargs):
    installs.append("install")
    return original_install(self, *args, **kwargs)

  monkeypatch.setattr(BlockDispatchInstaller, "install", _install)
  config = _ap6_config(_calibrate, budget_ratio=0.5)
  cache_dit.enable_cache(adapter, cache_config=_cache_v2_config(), quantize_config=config)
  installer = transformer._cache_dit_v2_installer
  assert isinstance(installer, BlockDispatchInstaller)
  assert phases == ["reference", "quantized", "reference_grad"]
  assert suspensions == [(1, 0), (1, 0),
                         (1, 0)], ("every gradient callback must run inside the AP-8 suspension")
  assert installs == [], "calibration forwards installed the cache v2 dispatchers"
  assert installer.installed is False and installer.records == []
  assert getattr(installer._calibration_local, "depth", 0) == 0
  report = transformer._auto_precision_result
  assert report["policy"] == "gradient"
  assert report["gradient"]["pending_v2_installers"] == 1
  assert report["high_layers"]

  with torch.no_grad():
    output = transformer(**inputs)
  assert installs.count("install") == 1
  assert installer.installed is True, "the pending installer must only install after calibration"
  assert torch.isfinite(output.sample if hasattr(output, "sample") else output).all()


def test_auto_precision_gradient_negative_consistency_is_not_absolute(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """A negative consistency warns with the signed value (never an absolute shortcut)."""

  import logging
  import math

  from cache_dit.quantization import auto_precision_gradient as gradient
  from cache_dit.quantization.auto_precision_gradient import GradientCalibrationError

  _ap6_install_cpu_native(monkeypatch)
  original_local_delta = gradient._local_delta

  def _flipping_delta(name, module, x_ref, x_device, y_ref):
    delta = original_local_delta(name, module, x_ref, x_device, y_ref)
    return -delta if name in ("a", "b") else delta

  monkeypatch.setattr(gradient, "_local_delta", _flipping_delta)
  captured: list[str] = []

  class _Capture(logging.Handler):

    def emit(self, record) -> None:
      captured.append(record.getMessage())

  log = logging.getLogger("cache_dit.quantization.auto_precision_gradient")
  handler = _Capture()
  model, inputs = _ap6_model(_AP6Chain, seed=321)
  calibration_fn = _ap6_calibrate(inputs)
  state = _ap6_state(model, _ap6_config(calibration_fn))
  log.addHandler(handler)
  try:
    result = _ap6_run(state, calibration_fn)
  finally:
    log.removeHandler(handler)
  report = result.report_fields
  signed = report["layer_signed_benefits"]
  scores = report["layer_scores"]
  assert report["consistency"] < 0.0
  assert report["consistency_action"] == "warn"
  assert report["consistency_window"] == [0.7, 1.3]
  for name in ("a", "b"):
    assert signed[name] < 0.0, name
    assert scores[name] > 0.0, name
  assert signed["c"] > 0.0
  assert report["consistency"] == pytest.approx(math.fsum(signed.values()) / 2.0, abs=1e-6)
  assert any(f"{report['consistency']:.6g}" in message for message in captured), captured

  strict, strict_inputs = _ap6_model(_AP6Chain, seed=321)
  strict_state = _ap6_state(
    strict, _ap6_config(_ap6_calibrate(strict_inputs), gradient_consistency="error"))
  with pytest.raises(GradientCalibrationError, match="outside the accepted window"):
    _ap6_run(strict_state)
  assert type(strict.a) is nn.Linear
  assert all(parameter.grad is None for parameter in strict.parameters())


def test_auto_precision_gradient_replay_rejects_tampered_report(monkeypatch: pytest.MonkeyPatch,
                                                                tmp_path) -> None:
  """A tampered gradient report is rejected on every replay path, never adopted silently."""

  import json

  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.auto_precision_plan import (
    dump_auto_precision_plan,
    validate_auto_precision_plan,
  )
  from cache_dit.quantization.auto_precision_replay import (
    execute_auto_precision_plan,
    prepare_auto_precision_replay,
  )
  import cache_dit

  _ap6_install_cpu_native(monkeypatch)
  generated, _inputs, _config = _ap6_public_quantize(monkeypatch,
                                                     _AP6Chain,
                                                     _ap6_calibrate(
                                                       torch.randn(4, 6, dtype=torch.bfloat16)),
                                                     budget_ratio=0.5)
  honest = json.loads(json.dumps(generated._auto_precision_plan, allow_nan=False))

  def _replay_config(path):
    return QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "policy": "replay",
                            "plan_path": str(path),
                          })

  honest_path = tmp_path / "honest.json"
  dump_auto_precision_plan(honest_path, honest)
  shell, shell_inputs = _ap6_model(_AP6Chain, requires_grad=True)
  prepared = prepare_auto_precision_replay(shell, _replay_config(honest_path))
  assert prepared == honest
  assert validate_auto_precision_plan(shell, _replay_config(honest_path), honest) == honest

  def _tamper_phase_count(plan):
    plan["report"]["gradient"]["phase_forwards"] = 99
    plan["report"]["phase_forwards"] = 99

  def _tamper_consistency(plan):
    plan["report"]["gradient"]["consistency"] = 12345.0

  def _tamper_report_matrix(plan):
    plan["report"]["per_step_matrix"] = [[1.0, 2.0], [3.0, 4.0]]

  def _tamper_gradient_matrix(plan):
    plan["report"]["gradient"]["per_step_matrix"] = {"a": [0.5, 0.5]}

  def _tamper_per_step_length(plan):
    plan["report"]["gradient"]["consistency_per_step"] = [1.0, 1.0, 1.0]

  def _tamper_group_flag(plan):
    plan["report"]["groups"][0]["selected"] = "yes"

  def _tamper_layer_maps(plan):
    plan["report"]["high_layers"] = dict(plan["low_layers"])
    plan["report"]["low_layers"] = dict(generated._auto_precision_result["high_layers"])

  cases = (
    ("phase_forwards=99", _tamper_phase_count, "three phases"),
    ("consistency=12345", _tamper_consistency, "not the mean of consistency_per_step"),
    ("report per_step_matrix", _tamper_report_matrix, "bounded gradient schema"),
    ("gradient per_step_matrix", _tamper_gradient_matrix, "bounded gradient schema"),
    ("consistency_per_step length", _tamper_per_step_length, "signaled"),
    ("groups[].selected", _tamper_group_flag, "must be a bool"),
    ("report layer maps", _tamper_layer_maps, "do not match the exact plan"),
  )
  for label, mutate, match in cases:
    plan = json.loads(json.dumps(honest, allow_nan=False))
    mutate(plan)
    path = tmp_path / f"tampered-{label.replace(' ', '-').replace('/', '-')}.json"
    dump_auto_precision_plan(path, plan)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    for run in ("prepare", "binding", "execute", "quantize"):
      target, target_inputs = _ap6_model(_AP6Chain, requires_grad=True)
      snapshot = _ap2_capture(target)
      with torch.no_grad():
        expected = target(target_inputs).clone()
      config = _replay_config(path)
      if run == "prepare":
        call = lambda: prepare_auto_precision_replay(target, config, plan=loaded)
      elif run == "binding":
        call = lambda: validate_auto_precision_plan(target, config, loaded)
      elif run == "execute":
        call = lambda: execute_auto_precision_plan(target, config, loaded)
      else:
        call = lambda: cache_dit.quantize(target, config)
      with pytest.raises(ValueError, match=match):
        call()
      assert _ap2_capture(target) == snapshot, (label, run)
      with torch.no_grad():
        assert torch.equal(target(target_inputs), expected), (label, run)
      assert not hasattr(target, "_auto_precision_plan"), (label, run)

  stripped = json.loads(json.dumps(honest, allow_nan=False))
  stripped["report"].pop("gradient")
  with pytest.raises(ValueError, match="bounded gradient schema"):
    validate_auto_precision_plan(shell, _replay_config(honest_path), stripped)


def test_auto_precision_gradient_device_cap_needs_cuda_before_mutation(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """A device cap on a CPU-only module fails closed instead of silently doing nothing."""

  from cache_dit.quantization.auto_precision_gradient import GradientCalibrationError
  import cache_dit

  _ap6_install_cpu_native(monkeypatch)
  model, inputs = _ap6_model(_AP6Chain, requires_grad=True)
  snapshot = _ap2_capture(model)
  with torch.no_grad():
    expected = model(inputs).clone()
  with pytest.raises(GradientCalibrationError, match="requires at least one CUDA device"):
    cache_dit.quantize(model, _ap6_config(_ap6_calibrate(inputs), gradient_max_device_bytes=1024))
  assert _ap2_capture(model) == snapshot
  assert not hasattr(model, "_is_quantized")
  with torch.no_grad():
    assert torch.equal(model(inputs), expected)


def test_auto_precision_gradient_run_fingerprint_covers_memory_caps(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Ranks that disagree on the gradient memory caps fail symmetrically in S0."""

  from cache_dit.quantization import auto_precision

  monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  calibration = lambda module=None, phase=None: None

  def _fingerprint(**caps):
    config = _ap6_config(calibration, **caps)
    auto = config.get_auto_precision()
    payload = auto_precision._run_config_payload(config, auto, "gradient")
    assert payload["gradient_steps"] == 1 and payload["gradient_consistency"] == "warn"
    return payload, auto_precision._run_fingerprint("fingerprint", config, auto, "gradient")

  base_payload, base = _fingerprint()
  assert base_payload["gradient_max_host_bytes"] is None
  assert base_payload["gradient_max_device_bytes"] is None
  host_payload, host = _fingerprint(gradient_max_host_bytes=4096)
  device_payload, device = _fingerprint(gradient_max_device_bytes=4096)
  both_payload, both = _fingerprint(gradient_max_host_bytes=4096, gradient_max_device_bytes=4096)
  assert host_payload["gradient_max_host_bytes"] == 4096
  assert device_payload["gradient_max_device_bytes"] == 4096
  assert both_payload["gradient_max_host_bytes"] == 4096
  assert both_payload["gradient_max_device_bytes"] == 4096
  assert len({base, host, device, both}) == 4
  assert _fingerprint(gradient_max_host_bytes=4096)[1] == host


# On CPU-only runners the compiled extension / torchao are unavailable, so QuantizeConfig's
# construction-time platform gate rejects config-only test fixtures. Treat those backends as
# supported on CPU only; real GPU runs always take the passthrough branch.
def _mock_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch

  if torch.cuda.is_available():
    return
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


@pytest.fixture(autouse=True)
def _mock_quant_backend_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  _mock_platform_support(monkeypatch)
