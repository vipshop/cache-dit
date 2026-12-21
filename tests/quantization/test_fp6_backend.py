"""Tests for cache-dit's native MXFP6 quantization backend and config routing."""

import pytest
import torch
from torch import nn

from cache_dit import QuantizeConfig
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.kernels import fp6_gemm
from cache_dit.kernels import fp6_quantize
from cache_dit.quantization import load
from cache_dit.quantization import quantize
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.fp6 import FP6Linear
from cache_dit.quantization.fp6 import FP6W6A6Linear
from cache_dit.quantization.serialization import load_quantized_component
from cache_dit.quantization.serialization import save_quantized_component

requires_native_fp6 = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0)
  or not cuda_ext_is_available(),
  reason="cache-dit native FP6 requires sm120 and the compiled extension",
)


def test_fp6_config_aliases_routing_and_validation(monkeypatch) -> None:
  import cache_dit.kernels as kernels

  monkeypatch.setattr(kernels, "cuda_ext_is_available", lambda: True)
  aliases = {
    "fp6_w6a6": "fp6_w6a6",
    "fp6_weight_only": "fp6_weight_only",
    "mxfp6_w6a6": "fp6_w6a6",
    "mxfp6_weight_only": "fp6_weight_only",
    "w6a6": "fp6_w6a6",
  }
  for alias, canonical in aliases.items():
    config = QuantizeConfig(quant_type=alias)
    assert config.quant_type == canonical
    assert config.backend == QuantizeBackend.CACHE_DIT
    assert config.is_fp6()
    assert config.is_fp6_w6a6() is (canonical == "fp6_w6a6")
    assert config.is_fp6_weight_only() is (canonical == "fp6_weight_only")
    assert config.strify() == f"{canonical}_cache_dit"

  with pytest.raises(ValueError, match="precision_plan is not supported for FP6"):
    QuantizeConfig(quant_type="fp6_w6a6", precision_plan={"proj": "fp6_w6a6"})
  with pytest.raises(ValueError, match="online-only"):
    QuantizeConfig(quant_type="fp6_w6a6", calibrate_fn=lambda **_: None)
  with pytest.raises(ValueError, match="online-only"):
    QuantizeConfig(quant_type="fp6_weight_only", serialize_to="unused")

  monkeypatch.setattr(kernels, "cuda_ext_is_available", lambda: False)
  assert QuantizeBackend.is_supported(QuantizeBackend.CACHE_DIT, "fp6_w6a6") is False
  assert QuantizeBackend.is_supported(QuantizeBackend.CACHE_DIT, "fp6_weight_only") is False


def test_fp6_cli_accepts_canonical_and_alias_types() -> None:
  from cache_dit.cli import utils as cli_utils

  parser = cli_utils.get_args(parse=False)
  for quant_type in ("fp6_w6a6", "fp6_weight_only", "mxfp6_w6a6", "mxfp6_weight_only", "w6a6"):
    args = cli_utils.maybe_postprocess_args(
      parser.parse_args(["--quantize-params", f"quant_type={quant_type}"]))
    assert args.quantize is True
    assert args.quantize_type == quant_type
  args = cli_utils.maybe_postprocess_args(parser.parse_args(["--quantize-config", "fp6_w6a6"]))
  assert args.quantize is True
  assert args.quantize_type == "fp6_w6a6"


class _Block(nn.Module):
  """Tiny repeated block used by selection tests."""

  def __init__(self, width: int = 256) -> None:
    super().__init__()
    self.proj = nn.Linear(width, width, bias=True)
    self.bad_shape = nn.Linear(48, 24)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.proj(x)


class _Transformer(nn.Module):
  """Tiny transformer-shaped module with an excluded modulation branch."""

  def __init__(self) -> None:
    super().__init__()
    self._repeated_blocks = ["_Block"]
    self.blocks = nn.ModuleList([_Block(), _Block()])
    self.modulation = nn.Linear(256, 256)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      x = block(x)
    return self.modulation(x)


class _Holder(nn.Module):

  def __init__(self, in_features: int, out_features: int) -> None:
    super().__init__()
    self.proj = nn.Linear(in_features, out_features)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.proj(x)


def _plain_state(module: nn.Module) -> dict:
  return {key: value.detach().clone() for key, value in module.state_dict().items()}


@requires_native_fp6
@pytest.mark.parametrize("quant_type", ["fp6_w6a6", "fp6_weight_only"])
def test_native_fp6_quantizes_only_supported_repeated_blocks(quant_type: str) -> None:
  torch.manual_seed(0)
  model = _Transformer().cuda().to(torch.bfloat16).eval()
  reference = _Transformer().cuda().to(torch.bfloat16).eval()
  reference.load_state_dict(_plain_state(model))
  target_cls = FP6W6A6Linear if quant_type == "fp6_w6a6" else FP6Linear
  out = quantize(
    model,
    QuantizeConfig(
      backend="cache_dit",
      quant_type=quant_type,
      exclude_layers=["modulation"],
    ),
  )
  assert all(type(block.proj) is target_cls for block in out.blocks)
  assert all(type(block.bad_shape) is target_cls for block in out.blocks)
  assert isinstance(out.modulation, nn.Linear)
  assert out._quantize_type == quant_type
  assert len(out._fp6_quantized_layers) == 4
  assert len(out._fp6_skipped_layers) == 0
  x = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    expected = reference(x)
    actual = out(x)
  diff = (actual.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 0.25


@requires_native_fp6
@pytest.mark.parametrize("quant_type", ["fp6_w6a6", "fp6_weight_only"])
@pytest.mark.parametrize("in_features,out_features", [(48, 24), (130, 190)])
def test_native_fp6_pads_and_depads_nonaligned_linear(quant_type: str, in_features: int,
                                                      out_features: int) -> None:
  torch.manual_seed(7)
  holder = _Holder(in_features, out_features).cuda().to(torch.bfloat16)
  reference = _Holder(in_features, out_features).cuda().to(torch.bfloat16)
  reference.load_state_dict(_plain_state(holder))
  x = torch.randn(3, in_features, dtype=torch.bfloat16, device="cuda")
  expected = reference(x)
  out = quantize(
    holder,
    QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False),
  )
  target_cls = FP6W6A6Linear if quant_type == "fp6_w6a6" else FP6Linear
  assert isinstance(out.proj, target_cls)
  assert out.proj.quantized_in_features == (in_features + 127) // 128 * 128
  assert out.proj.quantized_out_features == (out_features + 127) // 128 * 128
  assert out.proj.dequantize_weight().shape == (out_features, in_features)
  actual = out(x)
  assert actual.shape == (3, out_features)
  diff = (actual.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 0.25


@requires_native_fp6
@pytest.mark.parametrize("quant_type", ["fp6_w6a6", "fp6_weight_only"])
def test_native_fp6_compile_matches_eager(quant_type: str) -> None:
  torch.manual_seed(3)
  holder = _Holder(256, 128).cuda().to(torch.bfloat16)
  quantize(holder,
           QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False))
  x = torch.randn(2, 4, 256, dtype=torch.bfloat16, device="cuda")
  expected = holder(x)
  actual = torch.compile(holder, fullgraph=True)(x)
  diff = (actual.float() - expected.float()).norm() / expected.float().norm()
  assert float(diff.detach()) < 1e-5


@requires_native_fp6
def test_w6a6_forward_matches_manual_producer_and_gemm() -> None:
  torch.manual_seed(8)
  linear = nn.Linear(192, 256, bias=True, dtype=torch.bfloat16, device="cuda")
  packed = FP6W6A6Linear.from_linear(linear)
  x = torch.randn(3, 130, 192, dtype=torch.bfloat16, device="cuda")
  out = packed(x)
  flat = x.reshape(-1, 192)
  flat = torch.nn.functional.pad(flat, (0, packed.quantized_in_features - 192))
  qact, scales = fp6_quantize(flat)
  rows = flat.shape[0]
  assert scales.numel() == (rows + 127) // 128 * (packed.quantized_in_features // 128) * 512
  ref = fp6_gemm(qact, packed.qweight, scales, packed.wscales, bias=packed.bias)
  ref = ref[:rows, :256].reshape(3, 130, 256)
  assert torch.equal(out, ref)


@requires_native_fp6
def test_weight_only_forward_uses_dequantized_weight() -> None:
  torch.manual_seed(9)
  linear = nn.Linear(192, 130, bias=True, dtype=torch.bfloat16, device="cuda")
  packed = FP6Linear.from_linear(linear)
  x = torch.randn(4, 192, dtype=torch.bfloat16, device="cuda")
  weight = packed.qweight, packed.wscales
  from cache_dit.kernels import fp6_dequantize

  dense = fp6_dequantize(*weight)
  expected = torch.nn.functional.linear(
    torch.nn.functional.pad(x, (0, packed.quantized_in_features - 192)), dense,
    packed.bias)[:, :130]
  actual = packed(x)
  assert torch.allclose(actual, expected, atol=0, rtol=0)


@requires_native_fp6
def test_native_fp6_rejects_selection_with_no_supported_linears() -> None:
  holder = nn.Module()
  holder.bad = nn.Linear(64, 64).cuda().float()
  with pytest.raises(ValueError, match="did not quantize any linear"):
    quantize(holder,
             QuantizeConfig(backend="cache_dit", quant_type="fp6_w6a6", regional_quantize=False))


@requires_native_fp6
@pytest.mark.parametrize("quant_type", ["fp6_w6a6", "fp6_weight_only"])
def test_native_fp6_component_checkpoint_roundtrip(tmp_path, quant_type: str) -> None:
  torch.manual_seed(11)
  model = _Holder(256, 128).cuda().to(torch.bfloat16)
  config = QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False)
  quantized = quantize(model, config)
  component_dir = tmp_path / "transformer"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  import json

  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  assert manifest["serialization"] == "native_fp6"
  shell = _Holder(256, 128).cuda().to(torch.bfloat16)
  restored = load_quantized_component(shell, component_dir)
  target_cls = FP6W6A6Linear if quant_type == "fp6_w6a6" else FP6Linear
  assert isinstance(restored.proj, target_cls)
  x = torch.randn(2, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    assert torch.equal(restored(x), quantized(x))


@requires_native_fp6
def test_native_fp6_config_only_load_is_rejected() -> None:
  module = nn.Linear(256, 128).cuda().to(torch.bfloat16)
  config = QuantizeConfig(backend="cache_dit", quant_type="fp6_weight_only")
  with pytest.raises(ValueError, match="QuantizeConfig loading only supports SVDQuant"):
    load(module, config)


@requires_native_fp6
@pytest.mark.parametrize("quant_type", ["fp6_w6a6", "fp6_weight_only"])
def test_native_fp6_bias_free_and_empty_batch(quant_type: str) -> None:
  torch.manual_seed(13)

  class _BiasFree(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.proj = nn.Linear(192, 130, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return self.proj(x)

  holder = _BiasFree().cuda().to(torch.bfloat16)
  out = quantize(
    holder,
    QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False),
  )
  target_cls = FP6W6A6Linear if quant_type == "fp6_w6a6" else FP6Linear
  assert isinstance(out.proj, target_cls)
  assert out.proj.bias is None
  empty = torch.empty(0, 192, dtype=torch.bfloat16, device="cuda")
  assert out(empty).shape == (0, 130)
  actual = out(torch.randn(2, 192, dtype=torch.bfloat16, device="cuda"))
  assert actual.shape == (2, 130)
  assert torch.isfinite(actual).all()


def test_fp6_converter_rejects_non_bf16_aliases(tmp_path) -> None:
  from cache_dit.quantization.converter import entrypoint

  for quant_type in ("fp6_w6a6", "mxfp6_w6a6", "w6a6"):
    with pytest.raises(SystemExit):
      entrypoint([
        "--model-path", "unused", "--save-dir",
        str(tmp_path), "--quantize-config", quant_type, "--torch-dtype", "float16"
      ])
