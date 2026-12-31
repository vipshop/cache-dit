"""Cd cache-dit pytest tests/quantization/test_svdquant_imports.py -v -s."""

from types import SimpleNamespace

import pytest
import torch

from cache_dit.distributed.tensor_parallel import ActivationLayout, LinearShardSpec, RowParallelLinear
from cache_dit.kernels import cuda_ext_get_load_error
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization.svdquant.ptq import (
  _svdq_rule_for_mode,
  gather_tp_svdq_w4a4_state_dict,
  shard_tp_svdq_w4a4_state_dict,
)
from cache_dit.quantization.svdquant import SVDQW4A4Linear


def test_svdquant_import_safe_without_extension() -> None:
  available = cuda_ext_is_available()
  error = cuda_ext_get_load_error()

  if available:
    assert error is None
  else:
    assert error is None or isinstance(error, Exception)


def test_svdq_w4a4_linear_int4_parameter_shapes() -> None:
  layer = SVDQW4A4Linear(
    in_features=128,
    out_features=64,
    rank=32,
    precision="int4",
    torch_dtype=torch.bfloat16,
  )

  assert layer.group_size == 64
  assert layer._padded_out_features == 128
  assert layer.qweight.shape == (128, 64)
  assert layer.wscales.shape == (2, 128)
  assert layer.smooth_factor.shape == (128, )
  assert layer.smooth_factor_orig.shape == (128, )
  assert layer.proj_down.shape == (128, 32)
  assert layer.proj_up.shape == (128, 32)
  assert layer.wtscale is None
  assert layer.wcscales is None
  assert layer.runtime_kernel == "native"


def test_svdq_w4a4_linear_nvfp4_runtime_kernel_default() -> None:
  default_layer = SVDQW4A4Linear(
    in_features=128,
    out_features=128,
    rank=32,
    precision="nvfp4",
    torch_dtype=torch.bfloat16,
  )
  cute_layer = SVDQW4A4Linear(
    in_features=128,
    out_features=128,
    rank=32,
    precision="nvfp4",
    runtime_kernel="cute",
    torch_dtype=torch.bfloat16,
  )

  assert default_layer.runtime_kernel == "native"
  assert cute_layer.runtime_kernel == "cute"


def test_svdq_w4a4_linear_rejects_unsupported_geometry() -> None:
  try:
    SVDQW4A4Linear(in_features=95, out_features=64, rank=32, precision="int4")
  except ValueError as exc:
    assert "divisible by 2" in str(exc)
  else:
    raise AssertionError("Expected an odd in_features value to raise ValueError.")


def test_svdq_w4a4_linear_rejects_unknown_runtime_kernel() -> None:
  try:
    SVDQW4A4Linear(
      in_features=128,
      out_features=64,
      rank=32,
      precision="int4",
      runtime_kernel="v4",
    )
  except ValueError as exc:
    assert "runtime_kernel" in str(exc)
  else:
    raise AssertionError("Expected unsupported runtime_kernel to raise ValueError.")


def test_svdq_w4a4_linear_forward_accepts_2d_input(monkeypatch: pytest.MonkeyPatch, ) -> None:
  layer = SVDQW4A4Linear(
    in_features=128,
    out_features=64,
    rank=32,
    precision="int4",
    torch_dtype=torch.bfloat16,
  )

  def fake_quantize(x: torch.Tensor, pad_size: int = 256):
    del pad_size
    token_count = x.shape[0]
    quantized_x = torch.zeros(token_count + 2, 64, dtype=torch.int8)
    ascales = torch.ones(token_count + 2, 1, dtype=torch.bfloat16)
    lora_act = torch.zeros(token_count + 2, layer.rank, dtype=torch.bfloat16)
    return quantized_x, ascales, lora_act

  def fake_forward_quant(
    quantized_x: torch.Tensor,
    ascales: torch.Tensor,
    lora_act: torch.Tensor,
    output: torch.Tensor | None = None,
  ) -> torch.Tensor:
    del ascales, lora_act
    result = torch.arange(
      quantized_x.shape[0] * layer.out_features,
      dtype=torch.bfloat16,
    ).reshape(quantized_x.shape[0], layer.out_features)
    if output is not None:
      output.copy_(result)
      return output
    return result

  monkeypatch.setattr(layer, "quantize", fake_quantize)
  monkeypatch.setattr(layer, "forward_quant", fake_forward_quant)

  x = torch.randn(3, 128, dtype=torch.bfloat16)
  output = layer(x)

  assert output.shape == (3, 64)
  torch.testing.assert_close(
    output,
    torch.arange(3 * 64, dtype=torch.bfloat16).reshape(3, 64),
    rtol=0.0,
    atol=0.0,
  )


def test_svdq_tp_state_dict_rules_cover_lowrank_and_nvfp4_cases() -> None:
  assert _svdq_rule_for_mode("colwise", "qweight") == ("cat", 0)
  assert _svdq_rule_for_mode("colwise", "wscales") == ("cat", 1)
  assert _svdq_rule_for_mode("colwise", "proj_up") == ("cat", 0)
  assert _svdq_rule_for_mode("colwise", "proj_down") == ("stack", 0)
  assert _svdq_rule_for_mode("colwise", "wcscales") == ("cat", 0)
  assert _svdq_rule_for_mode("colwise", "wtscale") == ("replicate", None)

  assert _svdq_rule_for_mode("rowwise", "qweight") == ("cat", 1)
  assert _svdq_rule_for_mode("rowwise", "wscales") == ("cat", 0)
  assert _svdq_rule_for_mode("rowwise", "proj_down") == ("cat", 0)
  assert _svdq_rule_for_mode("rowwise", "proj_up") == ("stack", 0)
  # nvfp4 per-output-channel coarse scales depend on the rank-local K slab, so a rowwise gather
  # keeps one copy per rank; colwise shards share one MAX-reduced weight span, which makes the
  # smooth factors true replicates.
  assert _svdq_rule_for_mode("rowwise", "wcscales") == ("stack", 0)
  assert _svdq_rule_for_mode("colwise", "smooth_factor") == ("replicate", None)
  assert _svdq_rule_for_mode("colwise", "smooth_factor_orig") == ("replicate", None)
  assert _svdq_rule_for_mode("rowwise", "wtscale") == ("replicate", None)

  # RowParallelLinear pads unaligned outer bias on gather and slices back to out_features on load.
  rt = SimpleNamespace(tp_group=None, tp_size=1, tp_rank=0, group_name="tp")
  bias = torch.arange(192, dtype=torch.bfloat16)
  tp_row = RowParallelLinear(
    SVDQW4A4Linear(128, 192, rank=32, bias=False, precision="int4", torch_dtype=torch.bfloat16),
    rt,
    LinearShardSpec(mode="rowwise"),
    ActivationLayout("shard_last", "replicate"),
    bias=bias,
  )
  gathered, is_writer = gather_tp_svdq_w4a4_state_dict(tp_row)
  assert is_writer and tuple(gathered["bias"].shape) == (256, )
  assert torch.equal(gathered["bias"][:192], bias) and torch.all(gathered["bias"][192:] == 0)
  local_sd, outer_bias = shard_tp_svdq_w4a4_state_dict(gathered, tp_row)
  assert "bias" not in local_sd and outer_bias is not None and torch.equal(outer_bias, bias)


def test_svdquant_package_exports_every_shard_class() -> None:
  """Every legacy DTensor shard class is importable from the package root and listed in
  `__all__`."""

  import cache_dit.quantization.svdquant as svdq_package

  from cache_dit.quantization.svdquant import dtensor as dtensor_mod

  for name in ("SVDQW4A4ShardLinear", "SVDQW4A8ShardLinear", "SVDQW6A6ShardLinear",
               "SVDQW8A8ShardLinear", "SVDQWNA4ShardLinear"):
    assert getattr(svdq_package, name) is getattr(dtensor_mod, name), name
    assert name in svdq_package.__all__, name
