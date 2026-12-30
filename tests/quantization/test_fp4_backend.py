"""Tests for cache-dit's native online NVFP4 backend and routing."""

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

  ff = _fused_mlp_model("gelu_mlp").block
  ff.net[0].proj = ColumnParallelLinear(NVFP4Linear(16, 32, bias=False), rt,
                                        LinearShardSpec(mode="colwise"),
                                        ActivationLayout("replicate", "shard_last"))
  ff.net[2] = RowParallelLinear(NVFP4Linear(32, 16, bias=False), rt,
                                LinearShardSpec(mode="rowwise"),
                                ActivationLayout("shard_last", "replicate"))
  assert apply_fused_mlp_passes(ff) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}

  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp4.quantize import quantize_fp4

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  with pytest.raises(ValueError, match="fp4_fused_mlp=True is not supported"):
    quantize_fp4(
      ff,
      QuantizeConfig(quant_type="nvfp4",
                     backend="cache_dit",
                     regional_quantize=False,
                     fp4_fused_mlp=True),
    )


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
  with pytest.raises(ValueError, match="fp4_fused_mlp=True is not supported"):
    quantize_fp4(
      tp_fused,
      QuantizeConfig(quant_type="nvfp4",
                     backend="cache_dit",
                     regional_quantize=False,
                     exclude_layers=[],
                     fp4_fused_mlp=True),
    )
  assert not isinstance(tp_fused.col.linear, NVFP4Linear)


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
  assert result["precision_plan"]
  assert 0 < result["selected_params"] <= result["budget_params"]
  assert any(group["score"] is not None for group in result["groups"])
  selected_names = set(result["precision_plan"])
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
  assert fixed_result["precision_plan"]
  selected = set(fixed_result["precision_plan"])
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
  assert bf16_result["exclude_layers"]
  excluded = set(bf16_result["exclude_layers"])
  named_modules = dict(bf16_model.named_modules())
  selected_excluded = [name for name in excluded if name in named_modules]
  assert selected_excluded
  assert all(isinstance(named_modules[name], nn.Linear) for name in selected_excluded)
  with torch.no_grad():
    assert torch.isfinite(bf16_model(inputs)).all()
  remove_quantization_stats(bf16_model)
  assert not hasattr(bf16_model, "_auto_precision_result")
