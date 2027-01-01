"""Coverage for quantized component/pipeline checkpoint serialization.

Every test builds a tiny module or pipeline; no real diffusion checkpoint is loaded. The TorchAO and
cache-dit native round trips run one GPU forward because those runtimes are CUDA kernels, while
manifest handling and the SVDQ DQ layout stay on the CPU.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from diffusers import DiffusionPipeline, ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

import cache_dit
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.fp4.linear import NVFP4Linear
from cache_dit.quantization.fp8.linear import QW8A8Linear
from cache_dit.quantization.serialization import (
  _config_snapshot,
  _restore_config,
  _verify_copied_source,
  _verify_in_place_source,
  detect_quantized_pipeline,
  get_quantized_pipeline_source,
  load_quantized_component,
  load_quantized_pipeline_components,
  save_quantized_component,
  save_quantized_pipeline,
  snapshot_source_files,
)

WORK_ROOT = Path(__file__).resolve().parents[2] / ".tmp" / "quantized_workflow_tests"
COMPONENT_MANIFEST = "component_manifest.json"
PIPELINE_MANIFEST = "quant_manifest.json"

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                   reason="the quantized forward path requires CUDA")

requires_native_fp8 = pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available()
  or torch.cuda.get_device_capability() < (10, 0),
  reason="cache-dit native FP8 configs need the CUDA extension on sm100+",
)

requires_native_fp4 = pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available()
  or torch.cuda.get_device_capability()[0] != 12,
  reason="cache-dit native NVFP4 needs the CUDA extension on sm120",
)

requires_torchao_nvfp4 = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0)
  or importlib.util.find_spec("mslk") is None,
  reason="TorchAO dynamic NVFP4 needs MSLK on sm100+",
)


class ToyBlock(nn.Module):
  """Attention-shaped block so nested layer names are covered."""

  def __init__(self, dim: int = 128, hidden: int = 256) -> None:
    super().__init__()
    self.attn = nn.Module()
    self.attn.to_q = nn.Linear(dim, hidden, dtype=torch.bfloat16)
    self.attn.to_out = nn.Linear(hidden, dim, dtype=torch.bfloat16)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.attn.to_out(self.attn.to_q(hidden_states))


class ToyTransformer(nn.Module):
  """Two-block transformer stand-in with prefixed and top-level layer names."""

  def __init__(self, dim: int = 256, hidden: int = 512) -> None:
    super().__init__()
    self.blocks = nn.ModuleList([ToyBlock(dim, hidden), ToyBlock(dim, hidden)])
    self.proj_out = nn.Linear(dim, dim, dtype=torch.bfloat16)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      hidden_states = block(hidden_states)
    return self.proj_out(hidden_states)


class WideLinear(nn.Module):
  """Single wide linear, the smallest shape TorchAO NVFP4 does not filter out."""

  def __init__(self, dim: int = 2048) -> None:
    super().__init__()
    self.large = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.large(hidden_states)


class SVDQToy(nn.Module):
  """Tiny SVDQ target with one embedding-like layer kept in float."""

  def __init__(self) -> None:
    super().__init__()
    self.embed_proj = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    self.linear_1 = nn.Linear(128, 192, bias=False, dtype=torch.bfloat16)
    self.linear_2 = nn.Linear(192, 128, dtype=torch.bfloat16)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.linear_2(self.linear_1(self.embed_proj(hidden_states)))


class GELU(nn.Module):
  """GELU module named like the diffusers activation the fused pass matches."""

  def __init__(self, dim: int) -> None:
    super().__init__()
    self.proj = nn.Linear(dim, 4 * dim, dtype=torch.bfloat16)
    self.approximate = "none"

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return F.gelu(self.proj(hidden_states), approximate=self.approximate)


class FeedForward(nn.Module):
  """Diffusers-shaped feed-forward whose name the fused pass keys on."""

  def __init__(self, dim: int) -> None:
    super().__init__()
    self.net = nn.ModuleList([
      GELU(dim),
      nn.Dropout(0.0),
      nn.Linear(4 * dim, dim, dtype=torch.bfloat16),
    ])

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    for layer in self.net:
      hidden_states = layer(hidden_states)
    return hidden_states


class FusedToy(nn.Module):

  def __init__(self, dim: int = 256) -> None:
    super().__init__()
    self.ff = FeedForward(dim)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.ff(hidden_states)


class TinyTransformer(ModelMixin, ConfigMixin):
  """Component with the diffusers save_config/load_config/from_config contract."""

  @register_to_config
  def __init__(self, in_features: int = 64, out_features: int = 64) -> None:
    super().__init__()
    self.proj_in = nn.Linear(in_features, out_features, dtype=torch.bfloat16)
    self.proj_out = nn.Linear(out_features, out_features, dtype=torch.bfloat16)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.proj_out(torch.tanh(self.proj_in(hidden_states)))


class TinyVAE(ModelMixin, ConfigMixin):
  """Unquantized component, saved with its float weights."""

  @register_to_config
  def __init__(self, channels: int = 4) -> None:
    super().__init__()
    self.conv = nn.Conv2d(channels, channels, 3, padding=1)


class TinyPipeline(DiffusionPipeline):

  def __init__(self, transformer, vae, sample_sigmas=None) -> None:
    super().__init__()
    self.register_modules(transformer=transformer, vae=vae)
    self.register_to_config(sample_sigmas=sample_sigmas)


class FakePipeline:
  """Minimal pipeline surface for the manifest/argument validation tests."""

  def __init__(self, components: dict) -> None:
    self.components = components
    self.saved_configs = []

  def save_config(self, save_directory: str) -> None:
    self.saved_configs.append(save_directory)
    Path(save_directory, "model_index.json").write_text("{}\n", encoding="utf-8")


@pytest.fixture()
def work_dir(request) -> Path:
  """Fresh directory under the repository's `.tmp` scratch space."""

  name = request.node.name
  for character in "[]:/\\ ,":
    name = name.replace(character, "-")
  path = WORK_ROOT / name
  shutil.rmtree(path, ignore_errors=True)
  path.mkdir(parents=True, exist_ok=True)
  yield path
  shutil.rmtree(path, ignore_errors=True)


def _read_json(path: Path) -> dict:
  return json.loads(path.read_text(encoding="utf-8"))


def _torchao_config(quant_type: str, **overrides) -> QuantizeConfig:
  return QuantizeConfig(backend="TORCHAO",
                        quant_type=quant_type,
                        regional_quantize=False,
                        **overrides)


def _native_config(quant_type: str, **overrides) -> QuantizeConfig:
  return QuantizeConfig(backend="CACHE_DIT",
                        quant_type=quant_type,
                        regional_quantize=False,
                        **overrides)


def _fp8_component_model(in_features: int = 16, out_features: int = 32) -> nn.Module:
  """CPU module holding one pre-filled native FP8 layer; no kernel runs here."""

  module = nn.Module()
  module.proj = QW8A8Linear.from_linear_meta(
    nn.Linear(in_features, out_features, dtype=torch.bfloat16), "per_row")
  with torch.no_grad():
    module.proj.qweight.copy_(torch.randn(module.proj.qweight.shape).to(torch.float8_e4m3fn))
    module.proj.wscales.copy_(torch.rand(module.proj.wscales.shape) + 0.5)
  return module


def _fp8_float_shell(in_features: int = 16, out_features: int = 32) -> nn.Module:
  shell = nn.Module()
  shell.proj = nn.Linear(in_features, out_features, dtype=torch.bfloat16)
  return shell


def _probe_input(batch: int, dim: int) -> torch.Tensor:
  """Deterministic CUDA input shared by the round-trip comparisons."""

  torch.manual_seed(1234)
  return torch.randn(batch, dim, dtype=torch.bfloat16, device="cuda")


def _assert_same_outputs(reference: nn.Module, restored: nn.Module, inputs: torch.Tensor) -> None:
  assert all(not parameter.requires_grad for parameter in restored.parameters())
  with torch.no_grad():
    expected = reference(inputs)
    actual = restored(inputs)
  assert expected.dtype == actual.dtype
  assert torch.equal(expected, actual)


@pytest.mark.parametrize(
  "quant_type",
  ["float8_per_row", "float8_per_tensor", "float8_per_block", "float8_weight_only"],
)
@requires_cuda
def test_torchao_component_roundtrip_preserves_output(work_dir: Path, quant_type: str) -> None:
  """Every serializable TorchAO float8 flavour reloads with identical outputs."""

  torch.manual_seed(0)
  config = _torchao_config(quant_type)
  quantized = quantize(ToyTransformer().cuda(), config)
  component_dir = work_dir / "transformer"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)

  manifest = _read_json(manifest_path)
  assert manifest["format"] == "cache_dit_quantized_component"
  assert manifest["component"] == "transformer"
  assert manifest["backend"] == "TORCHAO"
  assert manifest["serialization"] == "torchao"
  assert manifest["quant_type"] == quant_type
  assert manifest["version"] == 1
  assert manifest["torchao_version"]
  assert manifest["quantize_config"]["quant_type"] == quant_type
  assert (component_dir / manifest["weights"]).is_file()

  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  assert restored.training is False
  assert restored._is_quantized is True
  assert restored._quantize_type == quant_type
  assert restored._quantize_config.quant_type == quant_type
  assert type(restored.blocks[0].attn.to_q.weight).__name__ == "Float8Tensor"
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))


@pytest.mark.parametrize("quant_type", ["nvfp4", "nvfp4_weight_only"])
@requires_torchao_nvfp4
def test_torchao_nvfp4_component_roundtrip_preserves_output(work_dir: Path,
                                                            quant_type: str) -> None:
  """TorchAO NVFP4, dynamic and weight-only, survives save/load bit-exactly."""

  torch.manual_seed(1)
  config = _torchao_config(quant_type)
  quantized = quantize(WideLinear().cuda(), config)
  assert type(quantized.large.weight).__name__ == "NVFP4Tensor"

  component_dir = work_dir / quant_type
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = _read_json(manifest_path)
  assert manifest["serialization"] == "torchao"
  assert manifest["quant_type"] == quant_type

  restored = load_quantized_component(WideLinear().cuda(), component_dir)
  assert type(restored.large.weight).__name__ == "NVFP4Tensor"
  _assert_same_outputs(quantized, restored, _probe_input(2, 2048))


@pytest.mark.parametrize("quant_type", ["int8_per_row", "int4_weight_only"])
def test_torchao_unserializable_quant_type_is_rejected(work_dir: Path, quant_type: str) -> None:
  """Only the six supported TorchAO types may be written to a component checkpoint."""

  with pytest.raises(ValueError, match="does not support checkpoint serialization"):
    save_quantized_component(nn.Linear(8, 8), work_dir / "component", "transformer",
                             _torchao_config(quant_type))


@pytest.mark.parametrize(
  "quant_type,mode",
  [("float8_per_row", "per_row"), ("float8_per_tensor", "per_tensor"),
   ("float8_per_block", "per_block")],
)
@requires_native_fp8
def test_native_fp8_component_roundtrip(work_dir: Path, quant_type: str, mode: str) -> None:
  """All three native FP8 granularities reload equal outputs, including nested names."""

  torch.manual_seed(2)
  config = _native_config(quant_type)
  quantized = quantize(ToyTransformer().cuda(), config)
  component_dir = work_dir / mode
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)

  manifest = _read_json(manifest_path)
  assert manifest["serialization"] == "native_fp8"
  assert manifest["backend"] == "CACHE_DIT"
  assert {"blocks.0.attn.to_q", "blocks.1.attn.to_out",
          "proj_out"} <= set(manifest["native_layers"])
  assert manifest["native_layers"]["blocks.1.attn.to_q"] == {"type": "QW8A8Linear", "mode": mode}
  assert manifest["storage_dtypes"]["blocks.0.attn.to_q.qweight"] == "torch.float8_e4m3fn"
  assert manifest["storage_dtypes"]["proj_out.wscales"] == "torch.float32"

  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  assert isinstance(restored.blocks[0].attn.to_q, QW8A8Linear)
  assert restored.blocks[0].attn.to_q.mode == mode
  assert restored._fp8_quantized_layers == tuple(manifest["native_layers"])
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))


@requires_native_fp4
def test_native_fp4_component_roundtrip_packed_buffers(work_dir: Path) -> None:
  """Native NVFP4 packs `qweight` as uint8 in the checkpoint and un-packs it on load."""

  torch.manual_seed(3)
  config = _native_config("nvfp4")
  quantized = quantize(ToyTransformer().cuda(), config)
  component_dir = work_dir / "nvfp4"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)

  manifest = _read_json(manifest_path)
  assert manifest["serialization"] == "native_fp4"
  assert manifest["native_layers"]["proj_out"] == {
    "type": "NVFP4Linear",
    "weight_scale_search": "rtn"
  }
  storage = manifest["storage_dtypes"]
  assert storage["blocks.0.attn.to_q.qweight"] == "torch.float4_e2m1fn_x2"
  assert storage["blocks.0.attn.to_q.wglobal_scales"] == "torch.float32"
  assert storage["blocks.0.attn.to_q.wscales"] == "torch.float8_e4m3fn"

  packed_shape = quantized.blocks[0].attn.to_q.qweight.shape
  with safe_open(str(component_dir / manifest["weights"]), framework="pt", device="cpu") as handle:
    stored = handle.get_tensor("blocks.0.attn.to_q.qweight")
    assert stored.dtype == torch.uint8
    assert stored.shape == packed_shape
    assert "blocks.0.attn.to_q.wglobal_scales" in handle.keys()

  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  layer = restored.blocks[0].attn.to_q
  assert isinstance(layer, NVFP4Linear)
  assert layer.qweight.dtype == torch.float4_e2m1fn_x2
  assert layer.qweight.shape == packed_shape
  assert torch.equal(layer.wglobal_scales, quantized.blocks[0].attn.to_q.wglobal_scales)
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))


@requires_native_fp4
def test_native_fp4_four_over_six_component_roundtrip(work_dir: Path) -> None:
  """4-over-6 packed weights record provenance and reload bit-identically."""

  torch.manual_seed(6)
  model = ToyTransformer().cuda()
  source_weight = model.blocks[0].attn.to_q.weight.detach().clone()
  rtn_model = ToyTransformer().cuda()
  rtn_model.load_state_dict(model.state_dict())
  rtn = quantize(rtn_model, _native_config("nvfp4"))
  config = _native_config("nvfp4", fp4_kwargs={"weight_scale_search": "4o6"})
  quantized = quantize(model, config)

  layer = quantized.blocks[0].attn.to_q
  rtn_layer = rtn.blocks[0].attn.to_q
  expected_global = (source_weight.float().abs().amax(dim=1).double() / (6.0 * 256.0)).float()
  assert layer.qweight.dtype == torch.float4_e2m1fn_x2
  assert layer.wscales.dtype == torch.float8_e4m3fn
  assert torch.equal(layer.wglobal_scales, expected_global)
  assert float(layer.wscales.float().max()) <= 384.0
  assert not torch.equal(layer.wglobal_scales, rtn_layer.wglobal_scales)

  reference = source_weight.float()
  err_4o6 = (layer.dequantize_weight().float() - reference).norm() / reference.norm()
  err_rtn = (rtn_layer.dequantize_weight().float() - reference).norm() / reference.norm()
  assert float(err_4o6) < float(err_rtn)

  component_dir = work_dir / "nvfp4_four_over_six"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = _read_json(manifest_path)
  assert manifest["serialization"] == "native_fp4"
  assert manifest["native_layers"]["blocks.0.attn.to_q"] == {
    "type": "NVFP4Linear",
    "weight_scale_search": "4o6",
  }
  assert manifest["quantize_config"]["fp4_kwargs"] == {"weight_scale_search": "4o6"}

  with safe_open(str(component_dir / manifest["weights"]), framework="pt", device="cpu") as handle:
    saved_qweight = handle.get_tensor("blocks.0.attn.to_q.qweight")
    saved_wscales = handle.get_tensor("blocks.0.attn.to_q.wscales")
    saved_wglobal = handle.get_tensor("blocks.0.attn.to_q.wglobal_scales")
  assert torch.equal(saved_qweight, layer.qweight.view(torch.uint8).cpu())
  assert torch.equal(saved_wscales, layer.wscales.cpu())
  assert torch.equal(saved_wglobal, layer.wglobal_scales.cpu())

  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  restored_layer = restored.blocks[0].attn.to_q
  assert isinstance(restored_layer, NVFP4Linear)
  assert restored._quantize_config.get_fp4_kwargs() == {"weight_scale_search": "4o6"}
  assert torch.equal(restored_layer.qweight.view(torch.uint8), layer.qweight.view(torch.uint8))
  assert torch.equal(restored_layer.wscales, layer.wscales)
  assert torch.equal(restored_layer.wglobal_scales, layer.wglobal_scales)
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))


@requires_native_fp8
def test_native_component_loads_into_meta_shell(work_dir: Path) -> None:
  """A meta-device shell loads on the CPU and still reproduces the source outputs."""

  torch.manual_seed(4)
  config = _native_config("float8_per_row")
  quantized = quantize(ToyTransformer().cuda(), config)
  component_dir = work_dir / "meta"
  save_quantized_component(quantized, component_dir, "transformer", config)

  with torch.device("meta"):
    shell = ToyTransformer()
  assert shell.proj_out.weight.device.type == "meta"

  restored = load_quantized_component(shell, component_dir)
  assert isinstance(restored.proj_out, QW8A8Linear)
  assert restored.proj_out.qweight.device.type == "cpu"
  _assert_same_outputs(quantized, restored.to("cuda"), _probe_input(4, 256))


@requires_native_fp8
def test_native_root_linear_component_roundtrip(work_dir: Path) -> None:
  """A checkpoint whose only layer is the root linear reloads as a new root module."""

  torch.manual_seed(5)
  config = _native_config("float8_per_row")
  quantized = QW8A8Linear.from_linear(nn.Linear(128, 256, dtype=torch.bfloat16, device="cuda"),
                                      "per_row")
  component_dir = work_dir / "root"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  assert _read_json(manifest_path)["native_layers"] == {
    "": {
      "type": "QW8A8Linear",
      "mode": "per_row"
    }
  }

  restored = load_quantized_component(nn.Linear(128, 256, dtype=torch.bfloat16, device="cuda"),
                                      component_dir)
  assert isinstance(restored, QW8A8Linear)
  assert restored is not quantized
  _assert_same_outputs(quantized, restored, _probe_input(4, 128))


@requires_native_fp8
def test_native_root_layer_requires_linear_shell(work_dir: Path) -> None:
  """Replacing the root layer inside a non-linear shell fails loudly."""

  config = _native_config("float8_per_row")
  quantized = QW8A8Linear.from_linear(nn.Linear(8, 16, dtype=torch.bfloat16, device="cuda"),
                                      "per_row")
  component_dir = work_dir / "root"
  save_quantized_component(quantized, component_dir, "transformer", config)

  with pytest.raises(TypeError, match="root native quantized layer must replace an nn.Linear"):
    load_quantized_component(nn.Sequential(nn.Linear(8, 8)), component_dir)


def test_svdq_dq_component_roundtrip_keeps_legacy_load(work_dir: Path) -> None:
  """The SVDQ DQ checkpoint in a component dir stays loadable by the old `cache_dit.load`."""

  torch.manual_seed(6)
  component_dir = work_dir / "transformer"
  config = QuantizeConfig(quant_type="svdq_int4_r32_dq",
                          regional_quantize=False,
                          serialize_to=str(component_dir),
                          svdq_kwargs={
                            "smooth_strategy": "weight",
                            "quantize_device": "cpu",
                          })
  quantized = quantize(SVDQToy(), config)
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)

  manifest = _read_json(manifest_path)
  assert manifest["serialization"] == "svdq"
  assert manifest["checkpoint"] == "svdq_int4_r32_dq.safetensors"
  assert manifest["base_weights"] == "base.safetensors"
  assert manifest["quantized_layers"] == ["linear_1", "linear_2"]
  checkpoint = component_dir / manifest["checkpoint"]
  assert checkpoint.is_file()
  assert (component_dir / "quant_config.json").is_file()
  base_state = load_file(str(component_dir / manifest["base_weights"]))
  assert "embed_proj.weight" in base_state
  assert not any(key.startswith("linear_1.") for key in base_state)

  restored = load_quantized_component(SVDQToy(), component_dir)
  assert type(restored.linear_1).__name__ == "SVDQW4A4Linear"
  assert restored._quantize_type == "svdq_int4_r32_dq"
  assert torch.equal(restored.linear_1.qweight, quantized.linear_1.qweight)
  assert torch.equal(restored.embed_proj.weight, quantized.embed_proj.weight)
  assert torch.equal(restored.linear_2.bias, quantized.linear_2.bias)

  # The pre-existing public API keeps working on the checkpoint file itself.
  legacy = cache_dit.load(SVDQToy(), str(checkpoint))
  assert type(legacy.linear_1).__name__ == "SVDQW4A4Linear"
  assert torch.equal(legacy.linear_1.qweight, quantized.linear_1.qweight)

  # `cache_dit.load` on the component directory routes through the manifest loader.
  by_dir = cache_dit.load(SVDQToy(), str(component_dir))
  assert type(by_dir.linear_2).__name__ == "SVDQW4A4Linear"
  assert torch.equal(by_dir.linear_2.wscales, quantized.linear_2.wscales)


def test_svdq_runtime_override_reaches_the_runtime(work_dir: Path) -> None:
  """`svdq_overrides` only adjusts the runtime dispatch keys on reload."""

  torch.manual_seed(7)
  component_dir = work_dir / "transformer"
  config = QuantizeConfig(quant_type="svdq_int4_r32_dq",
                          regional_quantize=False,
                          serialize_to=str(component_dir),
                          svdq_kwargs={
                            "smooth_strategy": "identity",
                            "quantize_device": "cpu",
                          })
  quantized = quantize(SVDQToy(), config)
  save_quantized_component(quantized, component_dir, "transformer", config)

  restored = load_quantized_component(SVDQToy(),
                                      component_dir,
                                      svdq_overrides={"runtime_kernel": "native"})
  assert restored._svdq_kwargs["runtime_kernel"] == "native"
  assert restored._svdq_kwargs["smooth_strategy"] == "identity"
  assert restored._quantize_config.get_svdq_kwargs()["runtime_kernel"] == "native"

  by_config = cache_dit.load(SVDQToy(), config, svdq_overrides={"runtime_kernel": "native"})
  assert by_config._svdq_kwargs["runtime_kernel"] == "native"
  assert by_config._svdq_kwargs["smooth_strategy"] == "identity"
  with pytest.raises(ValueError, match="svdq_overrides requires a QuantizeConfig or a component"):
    cache_dit.load(SVDQToy(), str(config.serialize_to), svdq_overrides={"runtime_kernel": "native"})


def test_restore_config_merges_runtime_overrides() -> None:
  """The manifest snapshot plus overrides rebuilds the config recorded at convert time."""

  config = QuantizeConfig(quant_type="svdq_int4_r32_dq",
                          regional_quantize=False,
                          serialize_to="/tmp/component",
                          svdq_kwargs={"smooth_strategy": "weight"})
  restored = _restore_config(_config_snapshot(config),
                             serialize_to="/tmp/component/svdq_int4_r32_dq.safetensors",
                             svdq_overrides={"lora_layout": "native"})
  assert restored.quant_type == config.quant_type
  assert restored.backend == config.backend
  assert restored.serialize_to == "/tmp/component/svdq_int4_r32_dq.safetensors"
  merged = restored.get_svdq_kwargs()
  assert merged["smooth_strategy"] == "weight"
  assert merged["lora_layout"] == "native"


def test_config_snapshot_covers_every_serializable_field() -> None:
  """New QuantizeConfig fields cannot disappear silently from future checkpoints."""
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={"transformer": {
      "quant_type": "float8_per_row"
    }},
  )
  snapshot = _config_snapshot(config)
  transient = {
    "calibrate_fn", "serialize_to", "filter_fn", "observer", "auto_precision",
    "_auto_precision_has_nvfp4", "_svdq_inference_load"
  }
  assert set(snapshot) == {field.name for field in dataclasses.fields(config)} - transient
  assert snapshot["components_to_quantize"] == config.components_to_quantize


def test_svdq_serialize_to_outside_component_dir_is_rejected(work_dir: Path) -> None:
  """SVDQ checkpoints must be written inside the component directory they belong to."""

  config = QuantizeConfig(quant_type="svdq_int4_r32_dq",
                          regional_quantize=False,
                          serialize_to=str(work_dir / "elsewhere"),
                          svdq_kwargs={
                            "smooth_strategy": "identity",
                            "quantize_device": "cpu",
                          })
  quantized = quantize(SVDQToy(), config)
  with pytest.raises(ValueError, match="must point inside the component checkpoint directory"):
    save_quantized_component(quantized, work_dir / "transformer", "transformer", config)


@requires_native_fp8
def test_component_manifest_errors(work_dir: Path) -> None:
  """Every malformed component manifest variant raises a specific error."""

  config = _native_config("float8_per_row")
  good_dir = work_dir / "good"
  save_quantized_component(_fp8_component_model(), good_dir, "transformer", config)

  with pytest.raises(FileNotFoundError, match="Quantization manifest not found"):
    load_quantized_component(_fp8_float_shell(), work_dir / "absent")

  def _mutated(name: str, mutate) -> Path:
    target = work_dir / name
    shutil.copytree(good_dir, target)
    payload = _read_json(target / COMPONENT_MANIFEST)
    mutate(payload)
    (target / COMPONENT_MANIFEST).write_text(json.dumps(payload), encoding="utf-8")
    return target

  bad_format = _mutated("bad-format", lambda payload: payload.update(format="other"))
  with pytest.raises(ValueError, match="Invalid component manifest format"):
    load_quantized_component(_fp8_float_shell(), bad_format)

  bad_version = _mutated("bad-version", lambda payload: payload.update(version=99))
  with pytest.raises(ValueError, match="Unsupported component manifest version"):
    load_quantized_component(_fp8_float_shell(), bad_version)

  bad_kind = _mutated("bad-kind", lambda payload: payload.update(serialization="mystery"))
  with pytest.raises(ValueError, match="Unsupported quantized component serialization"):
    load_quantized_component(_fp8_float_shell(), bad_kind)

  no_layers = _mutated("no-layers", lambda payload: payload.pop("native_layers"))
  with pytest.raises(ValueError, match="has no native_layers"):
    load_quantized_component(_fp8_float_shell(), no_layers)

  unknown_type = _mutated("unknown-type",
                          lambda payload: payload["native_layers"]["proj"].update(type="Mystery"))
  with pytest.raises(ValueError, match="Unknown native quantized layer type"):
    load_quantized_component(_fp8_float_shell(), unknown_type)

  missing_weights = _mutated("missing-weights", lambda payload: None)
  (missing_weights / "weights.safetensors").unlink()
  with pytest.raises(FileNotFoundError):
    load_quantized_component(_fp8_float_shell(), missing_weights)

  non_object = work_dir / "non-object"
  non_object.mkdir()
  (non_object / COMPONENT_MANIFEST).write_text("[]", encoding="utf-8")
  with pytest.raises(ValueError, match="must contain a JSON object"):
    load_quantized_component(_fp8_float_shell(), non_object)


@requires_native_fp8
def test_native_checkpoint_tensor_content_is_validated(work_dir: Path) -> None:
  """Missing and unexpected tensors in a native checkpoint are both reported."""

  config = _native_config("float8_per_row")
  good_dir = work_dir / "good"
  save_quantized_component(_fp8_component_model(), good_dir, "transformer", config)
  weights = load_file(str(good_dir / "weights.safetensors"))
  assert "proj.bias" in weights

  dropped = dict(weights)
  dropped.pop("proj.bias")
  dropped_dir = work_dir / "dropped"
  shutil.copytree(good_dir, dropped_dir)
  save_file(dropped, str(dropped_dir / "weights.safetensors"))
  with pytest.raises(ValueError, match="missing tensors"):
    load_quantized_component(_fp8_float_shell(), dropped_dir)

  extra = dict(weights)
  extra["proj.extra"] = torch.zeros(2)
  extra_dir = work_dir / "extra"
  shutil.copytree(good_dir, extra_dir)
  save_file(extra, str(extra_dir / "weights.safetensors"))
  with pytest.raises(ValueError, match="unexpected tensors"):
    load_quantized_component(_fp8_float_shell(), extra_dir)

  wrong_host = work_dir / "wrong-host"
  shutil.copytree(good_dir, wrong_host)
  shell = nn.Module()
  shell.proj = nn.Sequential(nn.Linear(16, 32))
  with pytest.raises(TypeError, match="Expected nn.Linear at 'proj'"):
    load_quantized_component(shell, wrong_host)


def test_component_without_save_config_is_rejected(work_dir: Path) -> None:
  """Quantized components must expose a serializable config (diffusers `save_config`)."""

  pipe = FakePipeline({"transformer": nn.Linear(4, 4)})
  with pytest.raises(TypeError, match="does not provide"):
    save_quantized_pipeline(pipe,
                            work_dir / "pipe", {"transformer": _torchao_config("float8_per_row")},
                            source_model="org/tiny",
                            source_dir=work_dir)


def test_pipeline_manifest_detection(work_dir: Path) -> None:
  """Only a real pipeline manifest is detected; malformed manifests raise."""

  empty_dir = work_dir / "pipeline"
  empty_dir.mkdir()
  assert detect_quantized_pipeline(empty_dir) is None
  assert get_quantized_pipeline_source(empty_dir) is None
  assert detect_quantized_pipeline(work_dir / "absent") is None
  assert detect_quantized_pipeline("org/not-a-local-dir") is None

  manifest = {
    "format": "cache_dit_quantized_pipeline",
    "version": 1,
    "pipeline_class": "x:Y",
    "source_model": "org/tiny-model",
    "components": {
      "transformer": {
        "config": "cache_dit_quant/transformer/config.json",
        "manifest": "cache_dit_quant/transformer/component_manifest.json"
      }
    },
  }
  good = work_dir / "good"
  good.mkdir()
  (good / PIPELINE_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
  assert detect_quantized_pipeline(good) == manifest
  assert get_quantized_pipeline_source(good) == "org/tiny-model"

  def _mutated(name: str, mutate) -> Path:
    target = work_dir / name
    target.mkdir()
    payload = json.loads(json.dumps(manifest))
    mutate(payload)
    (target / PIPELINE_MANIFEST).write_text(json.dumps(payload), encoding="utf-8")
    return target

  with pytest.raises(ValueError, match="Invalid quantized pipeline manifest format"):
    detect_quantized_pipeline(_mutated("bad-format", lambda payload: payload.update(format="x")))
  with pytest.raises(ValueError, match="Unsupported quantized pipeline manifest version"):
    detect_quantized_pipeline(_mutated("bad-version", lambda payload: payload.update(version=7)))
  with pytest.raises(ValueError, match="has no source_model"):
    detect_quantized_pipeline(_mutated("no-source",
                                       lambda payload: payload.update(source_model="")))
  with pytest.raises(ValueError, match="has no components"):
    detect_quantized_pipeline(
      _mutated("no-components", lambda payload: payload.update(components={})))

  def _old_layout(payload):
    payload["components"]["transformer"] = {
      "config": "transformer/config.json",
      "manifest": "quantized/transformer/component_manifest.json",
    }

  with pytest.raises(ValueError, match="must live under cache_dit_quant"):
    detect_quantized_pipeline(_mutated("old-layout", _old_layout))


def test_copy_verification_rejects_missing_and_empty_sources(work_dir: Path) -> None:
  destination = work_dir / "destination"
  destination.mkdir()
  with pytest.raises(RuntimeError, match="not a directory"):
    _verify_copied_source(work_dir / "missing", destination)
  empty = work_dir / "empty"
  empty.mkdir()
  with pytest.raises(RuntimeError, match="no source files"):
    _verify_copied_source(empty, destination)


def test_in_place_verification_detects_changed_files(work_dir: Path) -> None:
  source_file = work_dir / "config.json"
  source_file.write_text("{}\n", encoding="utf-8")
  snapshot = snapshot_source_files(work_dir)
  source_file.write_text('{"changed": true}\n', encoding="utf-8")
  with pytest.raises(RuntimeError, match="changed=.*config.json"):
    _verify_in_place_source(work_dir, snapshot)


@requires_cuda
def test_pipeline_save_preserves_config_and_skips_float_weights(work_dir: Path) -> None:
  """A copied pipeline keeps source configs and removes only quantized float weights."""

  torch.manual_seed(9)
  config = _torchao_config("float8_per_row")
  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE(), sample_sigmas=[1.0, 0.5, 0.0])
  source = work_dir / "source"
  pipe.save_pretrained(str(source))
  pipe.transformer = quantize(pipe.transformer, config)

  save_dir = work_dir / "quantized-pipeline"
  shutil.copytree(source, save_dir)
  manifest_path = save_quantized_pipeline(pipe,
                                          save_dir, {"transformer": config},
                                          source_model="org/tiny-model",
                                          source_dir=source)
  manifest = _read_json(manifest_path)
  assert manifest["format"] == "cache_dit_quantized_pipeline"
  assert manifest["pipeline_class"] == f"{__name__}:TinyPipeline"
  assert manifest["source_model"] == "org/tiny-model"
  assert manifest["local_components"] == ["transformer", "vae"]
  assert manifest["components"]["transformer"] == {
    "class": f"{__name__}:TinyTransformer",
    "config": "cache_dit_quant/transformer/config.json",
    "manifest": "cache_dit_quant/transformer/component_manifest.json",
    "serialization": "torchao",
    "tp_sharded": False,
  }

  pipeline_config = _read_json(save_dir / "model_index.json")
  assert pipeline_config["sample_sigmas"] == [1.0, 0.5, 0.0]
  assert pipeline_config["_class_name"] == "TinyPipeline"
  assert (source / "model_index.json").read_bytes() == (save_dir / "model_index.json").read_bytes()
  assert (source / "transformer" / "config.json").read_bytes() == (save_dir / "transformer" /
                                                                   "config.json").read_bytes()
  assert not any(path.suffix == ".safetensors" for path in (save_dir / "transformer").iterdir())
  assert (save_dir / "cache_dit_quant" / "transformer" / "weights.safetensors").is_file()
  assert any(path.suffix == ".safetensors" for path in (save_dir / "vae").iterdir())

  components = load_quantized_pipeline_components(save_dir)
  assert set(components) == {"transformer"}
  restored = components["transformer"]
  assert isinstance(restored, TinyTransformer)
  assert type(restored.proj_in.weight).__name__ == "Float8Tensor"
  with torch.no_grad():
    assert torch.equal(pipe.transformer.proj_in.weight.dequantize().cpu(),
                       restored.proj_in.weight.dequantize().cpu())
    assert torch.equal(pipe.transformer.proj_out.bias.cpu(), restored.proj_out.bias.cpu())


@requires_cuda
def test_pipeline_verification_failure_keeps_float_weights(work_dir: Path) -> None:
  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE())
  source = work_dir / "source"
  pipe.save_pretrained(str(source))
  config = _torchao_config("float8_per_row")
  pipe.transformer = quantize(pipe.transformer, config)
  save_dir = work_dir / "out"
  shutil.copytree(source, save_dir)
  with (save_dir / "model_index.json").open("ab") as file:
    file.write(b" ")

  with pytest.raises(RuntimeError, match="changed source file contents"):
    save_quantized_pipeline(pipe,
                            save_dir, {"transformer": config},
                            source_model=str(source),
                            source_dir=source)
  assert any(path.suffix == ".safetensors" for path in (save_dir / "transformer").iterdir())
  assert not (save_dir / PIPELINE_MANIFEST).exists()


def test_pipeline_save_rejects_unselected_component(work_dir: Path) -> None:
  """A quantization config naming a component the pipeline lacks is a hard error."""

  pipe = FakePipeline({"transformer": nn.Linear(4, 4)})
  with pytest.raises(ValueError, match="are not present in the pipeline"):
    save_quantized_pipeline(pipe,
                            work_dir / "pipe", {"image_encoder": _torchao_config("float8_per_row")},
                            source_model="org/tiny",
                            source_dir=work_dir)
  assert pipe.saved_configs == []


@requires_native_fp8
def test_native_fp8_reload_reapplies_fused_mlp_passes(work_dir: Path, monkeypatch) -> None:
  """Reload re-runs the fused-MLP pass and records its targets.

  The pass is stubbed here: this test only proves the reload branch is wired, while
  `test_native_fp8_fused_mlp_survives_reload` exercises the real kernels.
  """

  config = _native_config("float8_per_row", fp8_fused_mlp=True)
  component_dir = work_dir / "transformer"
  save_quantized_component(_fp8_component_model(), component_dir, "transformer", config)

  calls = []

  def _fake_apply(module):
    calls.append(module)
    return {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}

  monkeypatch.setattr("cache_dit.quantization.fp8.passes.apply_fused_mlp_passes", _fake_apply)
  restored = load_quantized_component(_fp8_float_shell(), component_dir)
  assert calls == [restored]
  assert restored._fp8_fused_mlp_targets == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
  assert restored._quantize_config.fp8_fused_mlp is True


@requires_native_fp4
def test_native_fp4_reload_reapplies_fused_mlp_passes(work_dir: Path, monkeypatch) -> None:
  """The FP4 manifest branch re-runs its own fused-MLP pass on reload."""

  source = nn.Module()
  source.proj = NVFP4Linear.from_linear_meta(nn.Linear(64, 128, dtype=torch.bfloat16))
  config = _native_config("nvfp4", fp4_fused_mlp=True)
  component_dir = work_dir / "transformer"
  save_quantized_component(source, component_dir, "transformer", config)

  calls = []

  def _fake_apply(module):
    calls.append(module)
    return {"swiglu": 1}

  monkeypatch.setattr("cache_dit.quantization.fp4.passes.apply_fused_mlp_passes", _fake_apply)
  shell = nn.Module()
  shell.proj = nn.Linear(64, 128, dtype=torch.bfloat16)
  restored = load_quantized_component(shell, component_dir)
  assert calls == [restored]
  assert restored._fp4_fused_mlp_targets == {"swiglu": 1}
  assert restored._quantize_config.fp4_fused_mlp is True


def test_native_fp4_fused_mlp_reloads_from_training_shell(work_dir: Path, monkeypatch) -> None:
  """Fresh float shells default to training mode but must still reinstall inference fusion."""

  from cache_dit.quantization.backend import QuantizeBackend

  class SwiGLUToy(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.proj = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
      self.gate_layer = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
      self.out = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)
      self.activation_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      return self.out(self.activation_fn(self.gate_layer(hidden_states)) * self.proj(hidden_states))

  monkeypatch.setattr(QuantizeBackend, "is_supported", lambda *_args, **_kwargs: True)
  config = _native_config("nvfp4", fp4_fused_mlp=True)
  source = SwiGLUToy()
  for name in ("proj", "gate_layer", "out"):
    layer = getattr(source, name)
    quantized = NVFP4Linear.from_linear_meta(layer)
    quantized.qweight.zero_()
    quantized.wscales.zero_()
    quantized.wglobal_scales.zero_()
    setattr(source, name, quantized)

  component_dir = work_dir / "fp4_training_shell"
  save_quantized_component(source, component_dir, "transformer", config)
  shell = SwiGLUToy()
  assert shell.training
  restored = load_quantized_component(shell, component_dir)

  assert not restored.training
  assert restored._fp4_fused_mlp_targets["swiglu"] == 1
  assert hasattr(restored, "_fp4_original_forward")


@requires_native_fp8
def test_native_fp8_fused_mlp_survives_reload(work_dir: Path) -> None:
  """A fused GELU MLP is patched again after reload and produces identical outputs."""

  torch.manual_seed(10)
  config = _native_config("float8_per_row", fp8_fused_mlp=True)
  quantized = quantize(FusedToy().cuda(), config)
  assert quantized._fp8_fused_mlp_targets["gelu_mlp"] == 1
  assert hasattr(quantized.ff, "_fp8_original_forward")

  component_dir = work_dir / "fused"
  save_quantized_component(quantized, component_dir, "transformer", config)
  restored = load_quantized_component(FusedToy().cuda(), component_dir)

  assert restored._fp8_fused_mlp_targets == quantized._fp8_fused_mlp_targets
  assert restored._quantize_config.fp8_fused_mlp is True
  assert hasattr(restored.ff, "_fp8_original_forward")
  _assert_same_outputs(quantized, restored, _probe_input(8, 256))


class BufferToy(nn.Module):
  """Linear component with a RoPE-like buffer excluded from the persistent state dict."""

  def __init__(self) -> None:
    super().__init__()
    self.linear = nn.Linear(128, 192, dtype=torch.bfloat16)
    self.register_buffer("rope_freqs", torch.arange(16, dtype=torch.float32), persistent=False)
    self.rope_table = [
      torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64),
      torch.tensor([5 + 6j, 7 + 8j], dtype=torch.complex64),
    ]

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.linear(hidden_states)


@requires_native_fp8
def test_nonpersistent_buffers_roundtrip_torchao_and_native(work_dir: Path) -> None:
  """RoPE-like non-persistent buffers are saved separately and materialized on reload."""

  configs = [
    _torchao_config("float8_weight_only"),
    _native_config("float8_per_row"),
  ]
  for index, config in enumerate(configs):
    torch.manual_seed(30 + index)
    quantized = quantize(BufferToy().cuda(), config)
    component_dir = work_dir / config.quant_type
    save_quantized_component(quantized, component_dir, "transformer", config)
    manifest = _read_json(component_dir / COMPONENT_MANIFEST)
    assert manifest["nonpersistent_buffers"]["tensors"] == ["rope_freqs"]
    assert manifest["tensor_attributes"]["entries"] == [{
      "path": "rope_table",
      "kind": "list",
      "length": 2,
    }]

    shell = BufferToy().to("meta")
    shell.rope_table = [tensor.to("meta") for tensor in shell.rope_table]
    restored = load_quantized_component(shell, component_dir)
    assert not any(tensor.is_meta for tensor in restored.buffers())
    assert not any(tensor.is_meta for tensor in restored.rope_table)
    assert torch.equal(restored.rope_freqs, quantized.rope_freqs.cpu())
    assert all(
      torch.equal(actual.cpu(), expected.cpu())
      for actual, expected in zip(restored.rope_table, quantized.rope_table))
    restored_device = torch.device("cuda") if config.quant_type == "float8_per_row" else "cpu"
    restored = restored.to(restored_device)
    inputs = _probe_input(4, 128)
    with torch.no_grad():
      expected = quantized(inputs)
      actual = restored(inputs.to(restored_device))
    assert torch.equal(expected.cpu(), actual.cpu())


def test_nonpersistent_buffers_roundtrip_svdq(work_dir: Path) -> None:
  """The SVDQ base checkpoint also restores non-persistent buffers outside quantized layers."""

  component_dir = work_dir / "svdq"
  config = QuantizeConfig(
    quant_type="svdq_int4_r32_dq",
    serialize_to=str(component_dir),
    svdq_kwargs={"quantize_device": "cpu"},
  )
  quantized = quantize(BufferToy(), config)
  save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = _read_json(component_dir / COMPONENT_MANIFEST)
  assert manifest["nonpersistent_buffers"]["tensors"] == ["rope_freqs"]
  assert manifest["tensor_attributes"]["complex"] == {
    "rope_table.0": "torch.complex64",
    "rope_table.1": "torch.complex64",
  }

  shell = BufferToy().to("meta")
  shell.rope_table = [tensor.to("meta") for tensor in shell.rope_table]
  restored = load_quantized_component(shell, component_dir)
  assert not any(tensor.is_meta for tensor in restored.buffers())
  assert not any(tensor.is_meta for tensor in restored.rope_table)
  assert torch.equal(restored.rope_freqs, quantized.rope_freqs)
  assert all(
    torch.equal(actual, expected)
    for actual, expected in zip(restored.rope_table, quantized.rope_table))


def _fill_native_shell(layer: nn.Module) -> nn.Module:
  with torch.no_grad():
    q_bytes = layer.qweight.view(torch.uint8)
    q_bytes.copy_(torch.randint(1, 100, q_bytes.shape, dtype=torch.uint8))
    if hasattr(layer, "wscales"):
      if layer.wscales.dtype == torch.float8_e4m3fn:
        layer.wscales.view(torch.uint8).fill_(56)
      elif layer.wscales.is_floating_point():
        layer.wscales.fill_(0.5)
      else:
        layer.wscales.fill_(2)
    if hasattr(layer, "wglobal_scales"):
      layer.wglobal_scales.fill_(1.0)
  return layer


@pytest.mark.parametrize(
  "cls_name",
  [
    "QW8A8Linear",
    "QW8A16Linear",
    "NVFP4Linear",
    "NVFP4WeightOnlyLinear",
    "FP6Linear",
    "FP6W6A6Linear",
  ],
)
def test_native_uninitialized_buffers_reject_plain_load_state_dict(cls_name: str) -> None:
  from cache_dit.quantization.fp4 import linear as fp4_lin
  from cache_dit.quantization.fp6 import linear as fp6_lin
  from cache_dit.quantization.fp8 import linear as fp8_lin

  factories = {
    "QW8A8Linear": (fp8_lin.QW8A8Linear,
                    lambda dev: fp8_lin.QW8A8Linear(16, 32, mode="per_row", bias=True, device=dev)),
    "QW8A16Linear":
    (fp8_lin.QW8A16Linear, lambda dev: fp8_lin.QW8A16Linear(16, 32, bias=True, device=dev)),
    "NVFP4Linear":
    (fp4_lin.NVFP4Linear, lambda dev: fp4_lin.NVFP4Linear(16, 32, bias=True, device=dev)),
    "NVFP4WeightOnlyLinear":
    (fp4_lin.NVFP4WeightOnlyLinear,
     lambda dev: fp4_lin.NVFP4WeightOnlyLinear(16, 32, bias=True, device=dev)),
    "FP6Linear": (fp6_lin.FP6Linear, lambda dev: fp6_lin.FP6Linear(16, 32, bias=True, device=dev)),
    "FP6W6A6Linear":
    (fp6_lin.FP6W6A6Linear, lambda dev: fp6_lin.FP6W6A6Linear(16, 32, bias=True, device=dev)),
  }
  meta_cls, build_on = factories[cls_name]
  layer = build_on("cpu")
  assert getattr(layer, "_cache_dit_native_buffers_ready") is False

  for state, strict in (({}, True), ({}, False), ({
      "bias": torch.ones(32, dtype=torch.bfloat16)
  }, True), ({
      "bias": torch.ones(32, dtype=torch.bfloat16)
  }, False)):
    with pytest.raises(RuntimeError, match="load_quantized_component"):
      layer.load_state_dict(state, strict=strict)

  dense = {"weight": torch.randn(32, 16, dtype=torch.bfloat16)}
  with pytest.raises(RuntimeError, match="load_quantized_component"):
    layer.load_state_dict(dense, strict=False)

  meta_shell = build_on("meta")
  assert meta_shell.qweight.is_meta
  with pytest.raises(RuntimeError, match="load_quantized_component"):
    meta_shell.load_state_dict({}, strict=False)
  with pytest.raises(RuntimeError, match="load_quantized_component"):
    meta_shell.load_state_dict({}, strict=True)

  _fill_native_shell(layer)
  layer.mark_native_buffers_ready()
  layer.load_state_dict({"bias": torch.zeros_like(layer.bias)}, strict=True)


def test_native_load_quantized_component_exempt_and_bias_false_roundtrip(tmp_path: Path) -> None:
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp6.linear import FP6Linear

  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)

  model = _fp8_component_model()
  model.proj.mark_native_buffers_ready()
  cdir = tmp_path / "fp8_comp"
  save_quantized_component(model, cdir, "transformer", config)
  restored = load_quantized_component(_fp8_float_shell(), cdir)
  assert torch.equal(restored.proj.qweight, model.proj.qweight)
  assert restored.proj._cache_dit_native_buffers_ready is True
  # Already materialized native modules may still receive bias updates via state_dict.
  restored.load_state_dict(restored.state_dict(), strict=True)

  for cls, qtype in ((QW8A8Linear, "float8_per_row"), (NVFP4Linear, "nvfp4"), (FP6Linear,
                                                                               "fp6_weight_only")):
    cfg = QuantizeConfig(backend="cache_dit", quant_type=qtype, regional_quantize=False)
    src = nn.Module()
    lin = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    if cls is QW8A8Linear:
      layer = cls.from_linear_meta(lin, "per_row")
    else:
      layer = cls.from_linear_meta(lin)
    _fill_native_shell(layer)
    src.proj = layer
    cdir = tmp_path / f"nobias_{qtype}"
    save_quantized_component(src, cdir, "transformer", cfg)
    shell = nn.Module()
    shell.proj = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    out = load_quantized_component(shell, cdir)
    assert out.proj.bias is None
    assert torch.equal(out.proj.qweight.view(torch.uint8), layer.qweight.view(torch.uint8))
    assert out.proj._cache_dit_native_buffers_ready is True


def test_save_quantized_component_rejects_tp_shards_without_plan(tmp_path: Path,
                                                                 monkeypatch) -> None:
  from types import SimpleNamespace
  from torch.distributed.tensor import DTensor as _RealDTensor  # noqa: F401
  import torch.distributed.tensor as dtensor_mod

  from cache_dit.quantization.shard import TpShardLinearMixin, has_tp_sharded_weights

  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)

  # Attribute-only sharded spec: use a real quantized CPU model to test tp_plan pass-through too.
  spec_model = _fp8_component_model()
  spec_model.proj._cache_dit_tp_spec = SimpleNamespace(tp_size=2)
  out_dir = tmp_path / "should_not_exist"
  with pytest.raises(ValueError, match="TP-sharded"):
    save_quantized_component(spec_model, out_dir, "transformer", config)
  assert not out_dir.exists()

  manifest = save_quantized_component(spec_model,
                                      tmp_path / "allowed_plan",
                                      "transformer",
                                      config,
                                      tp_plan={"tp_size": 2})
  assert manifest.is_file()

  class _DummyShard(TpShardLinearMixin, nn.Module):

    def __init__(self):
      super().__init__()
      self.weight = nn.Parameter(torch.ones(4, 4))

    def forward(self, x):
      return x

  cases = []

  attr_model = nn.Module()
  attr_model.lin = nn.Linear(4, 4)
  attr_model.lin._tp_spec = SimpleNamespace(tp_size=2)
  cases.append(attr_model)

  mixin_model = nn.Module()
  mixin_model.lin = _DummyShard()
  cases.append(mixin_model)

  cases.append(_make_cpu_tp_linear(monkeypatch))

  mesh = SimpleNamespace(size=lambda: 2)

  class _FakeDTensor:

    def __init__(self, t):
      self._t = t
      self.device_mesh = mesh

    def to_local(self):
      return self._t

  monkeypatch.setattr(dtensor_mod, "DTensor", _FakeDTensor)
  dt_model = nn.Module()
  dt_model.lin = nn.Linear(4, 4)
  dt_model.lin._parameters["weight"] = _FakeDTensor(torch.ones(2, 4))
  cases.append(dt_model)

  for i, m in enumerate(cases):
    assert has_tp_sharded_weights(m) is True
    target = tmp_path / f"case_{i}"
    with pytest.raises(ValueError, match="TP-sharded"):
      save_quantized_component(m, target, "transformer", config)
    assert not target.exists()

  plain_model = _fp8_component_model()
  assert has_tp_sharded_weights(plain_model) is False


def _make_cpu_tp_linear(monkeypatch) -> nn.Module:
  from types import SimpleNamespace
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    TPGroupRuntime,
  )

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  runtime = TPGroupRuntime(SimpleNamespace(group_name="tp"))
  inner = nn.Linear(16, 32, bias=False)
  wrapper = ColumnParallelLinear(inner, runtime, LinearShardSpec(mode="colwise"),
                                 ActivationLayout("shard_seq", "shard_last"))
  return wrapper


def test_native_load_state_dict_guard_reports_nested_prefix() -> None:
  inner = _fp8_component_model()
  branch = nn.Module()
  branch.leaf = inner
  root = nn.Module()
  root.branch = branch
  with pytest.raises(RuntimeError, match="branch\\.leaf\\.proj"):
    root.load_state_dict({}, strict=False)


def test_save_quantized_pipeline_prewrites_nothing_on_tp_shard_and_allows_replicate(
    tmp_path: Path) -> None:
  from types import SimpleNamespace
  from cache_dit.quantization.serialization import save_quantized_pipeline
  from cache_dit.quantization.shard import has_tp_sharded_weights

  rep_model = nn.Module()
  rep_model.lin = nn.Linear(4, 4)
  rep_model.lin._cache_dit_tp_spec = SimpleNamespace(tp_size=2, mode="replicate")
  assert has_tp_sharded_weights(rep_model) is False

  rep_place = nn.Module()
  rep_place.lin = nn.Linear(4, 4)
  rep_place.lin._tp_spec = SimpleNamespace(tp_size=2,
                                           placement=SimpleNamespace(is_replicate=lambda: True))
  assert has_tp_sharded_weights(rep_place) is False

  good = _fp8_component_model()
  bad = _fp8_component_model()
  bad.proj._cache_dit_tp_spec = SimpleNamespace(tp_size=2, mode="col")
  pipe = SimpleNamespace(components={"alpha_first": good, "zeta_second": bad}, _component_specs={})
  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)
  save_dir = tmp_path / "pipeline_out"
  with pytest.raises(ValueError, match="TP-sharded"):
    save_quantized_pipeline(pipe,
                            save_dir, {
                              "alpha_first": config,
                              "zeta_second": config
                            },
                            source_model="dummy",
                            source_dir=tmp_path / "pipeline_src",
                            tp_size=1)
  assert not save_dir.exists()


def test_save_rejects_pending_few_shot_before_creating_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.svdquant.deferred import assert_no_pending_few_shot

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))

  class _Pending(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.child = nn.Module()
      self.child.proj = nn.Linear(8, 8)
      self.child._svdq_pending_quantization = True

  module = _Pending()
  with pytest.raises(RuntimeError, match="few_shot quantization has not materialized"):
    assert_no_pending_few_shot(module)
  config = QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                          backend="cache_dit",
                          regional_quantize=False)
  target = tmp_path / "pending_component"
  with pytest.raises(RuntimeError, match="few_shot quantization has not materialized"):
    save_quantized_component(module, target, "transformer", config)
  assert not target.exists()


@requires_native_fp4
def test_mixed_native_component_preserves_per_family_metadata(work_dir: Path) -> None:
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  torch.manual_seed(8)
  config = _native_config("nvfp4", precision_plan={"blocks.0.attn.to_q": "float8_per_row"})
  quantized = quantize(ToyTransformer().cuda(), config)
  component_dir = work_dir / "mixed_native"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = _read_json(manifest_path)
  assert manifest["native_layers"]["blocks.0.attn.to_q"]["type"] == "QW8A8Linear"
  assert manifest["native_layers"]["proj_out"]["type"] == "NVFP4Linear"
  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  assert isinstance(restored.blocks[0].attn.to_q, QW8A8Linear)
  assert isinstance(restored.proj_out, NVFP4Linear)
  assert restored._fp8_quantized_layers == ("blocks.0.attn.to_q", )
  assert restored._fp4_quantized_layers is not None
  assert "blocks.0.attn.to_q" not in restored._fp4_quantized_layers
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))


@requires_native_fp4
def test_auto_precision_component_and_standalone_plan_roundtrip(work_dir: Path) -> None:
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import load_auto_precision_plan

  torch.manual_seed(18)
  source = ToyTransformer().cuda()
  source_state = {name: value.detach().clone() for name, value in source.state_dict().items()}
  config = _native_config("nvfp4",
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                          })
  quantized = quantize(source, config)
  generated_plan = quantized._auto_precision_plan
  assert generated_plan["high_layers"]
  assert quantized._auto_precision_result["precision_plan"] == {}

  component_dir = work_dir / "auto_precision"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = _read_json(manifest_path)
  assert manifest["version"] == 1
  assert manifest["auto_precision"] == generated_plan
  assert manifest["quantize_config"]["precision_plan"] is None
  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  assert restored._auto_precision_plan == generated_plan
  assert restored._auto_precision_result["high_layers"] == generated_plan["high_layers"]
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))

  plan_path = work_dir / "auto_precision.json"
  dump_auto_precision_plan(plan_path, generated_plan)
  assert load_auto_precision_plan(plan_path) == generated_plan
  replay_shell = ToyTransformer().cuda()
  replay_shell.load_state_dict(source_state)
  replay_config = _native_config("nvfp4", auto_precision={"plan_path": str(plan_path)})
  replayed = quantize(replay_shell, replay_config)
  assert replayed._auto_precision_result["policy"] == "replay"
  assert replayed._auto_precision_plan == generated_plan
  _assert_same_outputs(quantized, replayed, _probe_input(4, 256))

  tampered = copy.deepcopy(manifest)
  first_high = next(iter(tampered["auto_precision"]["high_layers"]))
  tampered["auto_precision"]["high_layers"][first_high] = "bf16"
  manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
  with pytest.raises(ValueError,
                     match="(?:do|does) not match (the exact plan|native checkpoint layers)"):
    load_quantized_component(ToyTransformer().cuda(), component_dir)


@requires_native_fp4
def test_auto_precision_gradient_component_manifest_roundtrip(work_dir: Path) -> None:
  """A gradient-generated plan survives the component manifest and replays bit-exactly."""

  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import load_auto_precision_plan

  torch.manual_seed(31)
  source = ToyTransformer().cuda()
  source_state = {name: value.detach().clone() for name, value in source.state_dict().items()}
  inputs = _probe_input(4, 256)
  phases: list[str] = []

  def calibration_fn(module=None, phase=None):
    phases.append(phase)
    module(inputs)

  config = _native_config("nvfp4",
                          auto_precision={
                            "policy": "gradient",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                            "calibration_fn": calibration_fn,
                          })
  quantized = quantize(source, config)
  assert phases == ["reference", "quantized", "reference_grad"]
  generated_plan = quantized._auto_precision_plan
  report = quantized._auto_precision_result
  assert report["policy"] == "gradient"
  assert report["gradient_steps"] == 1 and report["phase_forwards"] == 3
  assert report["gradient"]["consistency"] > 0.0
  assert generated_plan["report"] == report
  assert generated_plan["high_layers"] and generated_plan["low_layers"]

  component_dir = work_dir / "gradient_auto_precision"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = _read_json(manifest_path)
  assert manifest["version"] == 1
  assert manifest["auto_precision"] == generated_plan
  assert manifest["quantize_config"]["precision_plan"] is None
  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  assert restored._auto_precision_plan == generated_plan
  assert restored._auto_precision_result["policy"] == "gradient"
  assert restored._auto_precision_result["gradient"] == report["gradient"]
  assert restored._auto_precision_result["high_layers"] == generated_plan["high_layers"]
  _assert_same_outputs(quantized, restored, inputs)

  plan_path = work_dir / "gradient_auto_precision.json"
  dump_auto_precision_plan(plan_path, generated_plan)
  assert load_auto_precision_plan(plan_path) == generated_plan
  replay_shell = ToyTransformer().cuda()
  replay_shell.load_state_dict(source_state)
  replayed = quantize(replay_shell,
                      _native_config("nvfp4", auto_precision={"plan_path": str(plan_path)}))
  assert replayed._auto_precision_result["policy"] == "replay"
  assert replayed._auto_precision_result["gradient"] == report["gradient"]
  assert replayed._auto_precision_plan == generated_plan
  _assert_same_outputs(quantized, replayed, inputs)


@requires_native_fp4
def test_auto_precision_fp8_base_nvfp4_high_recipe_roundtrip(work_dir: Path) -> None:
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  torch.manual_seed(21)
  source = ToyTransformer().cuda()
  source_state = {name: value.detach().clone() for name, value in source.state_dict().items()}
  config = _native_config("float8_per_row",
                          fp4_kwargs={"weight_scale_search": "4o6"},
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "nvfp4",
                            "budget_ratio": 0.5,
                          })
  quantized = quantize(source, config)
  generated_plan = quantized._auto_precision_plan
  assert generated_plan["high_layers"] and generated_plan["low_layers"]
  assert quantized._quantize_config._auto_precision_has_nvfp4 is True
  assert quantized._quantize_config.get_fp4_kwargs() == {"weight_scale_search": "4o6"}
  high_name = next(iter(generated_plan["high_layers"]))
  high_layer = quantized.get_submodule(high_name)
  expected_global = (source_state[f"{high_name}.weight"].float().abs().amax(dim=1).double() /
                     (6.0 * 256.0)).float()
  assert torch.equal(high_layer.wglobal_scales, expected_global)

  component_dir = work_dir / "auto_precision_fp8_nvfp4_4o6"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = _read_json(manifest_path)
  assert "_auto_precision_has_nvfp4" not in manifest["quantize_config"]
  assert manifest["quantize_config"]["fp4_kwargs"] == {"weight_scale_search": "4o6"}
  nvfp4_layers = [
    layer for layer in manifest["native_layers"].values() if layer["type"].startswith("NVFP4")
  ]
  assert nvfp4_layers
  assert all(layer["weight_scale_search"] == "4o6" for layer in nvfp4_layers)
  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  assert restored._auto_precision_plan == generated_plan
  assert restored._quantize_config._auto_precision_has_nvfp4 is True
  assert restored._quantize_config.get_fp4_kwargs() == {"weight_scale_search": "4o6"}
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))

  plan_path = work_dir / "auto_precision_fp8_nvfp4_4o6.json"
  dump_auto_precision_plan(plan_path, generated_plan)
  replay_shell = ToyTransformer().cuda()
  replay_shell.load_state_dict(source_state)
  replay_config = _native_config("float8_per_row",
                                 fp4_kwargs={"weight_scale_search": "4o6"},
                                 auto_precision={"plan_path": str(plan_path)})
  replayed = quantize(replay_shell, replay_config)
  assert replayed._quantize_config._auto_precision_has_nvfp4 is True
  assert replayed._auto_precision_plan == generated_plan
  _assert_same_outputs(quantized, replayed, _probe_input(4, 256))


@requires_native_fp4
def test_auto_precision_component_loads_default_dtype_meta_shell(work_dir: Path) -> None:

  class DefaultDtypeToy(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.proj_out = nn.Linear(256, 256, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      return self.proj_out(hidden_states)

  torch.manual_seed(20)
  source = DefaultDtypeToy().cuda().to(torch.bfloat16)
  config = _native_config("nvfp4",
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                          })
  quantized = quantize(source, config)
  component_dir = work_dir / "auto_precision_meta_shell"
  save_quantized_component(quantized, component_dir, "transformer", config)
  with torch.device("meta"):
    shell = DefaultDtypeToy()
  assert shell.proj_out.weight.dtype == torch.float32
  assert shell.proj_out.weight.is_meta
  restored = load_quantized_component(shell, component_dir, device="cuda")
  assert restored._auto_precision_plan == quantized._auto_precision_plan
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))


@requires_native_fp4
def test_auto_precision_native_tp_checkpoint_loads_unsharded_shell(work_dir: Path,
                                                                   monkeypatch) -> None:
  from types import SimpleNamespace
  import torch.distributed as dist
  from cache_dit.distributed.tensor_parallel import ActivationLayout
  from cache_dit.distributed.tensor_parallel import ColumnParallelLinear
  from cache_dit.distributed.tensor_parallel import LinearShardSpec
  from cache_dit.distributed.tensor_parallel import TPGroupRuntime

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  monkeypatch.setattr(dist, "is_initialized", lambda: False)
  runtime = TPGroupRuntime(SimpleNamespace(group_name="tp"))
  model = nn.Module()
  inner = nn.Linear(8, 6, bias=False, dtype=torch.bfloat16, device="cuda")
  model.col = ColumnParallelLinear(
    inner,
    runtime,
    LinearShardSpec(mode="colwise", full_in_features=8, full_out_features=12),
    ActivationLayout(),
  )
  model.proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16, device="cuda")
  config = _native_config("nvfp4",
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.75,
                          })
  quantized = quantize(model, config)
  assert quantized._auto_precision_plan["high_layers"] == {"col": "float8_per_row"}
  tp_plan = {
    "tp_size": 2,
    "layers": {
      "col": {
        "mode": "col",
        "full_in_features": 8,
        "full_out_features": 12,
      },
      "proj": {
        "full_in_features": 8,
        "full_out_features": 8,
      },
    },
    "fused_projections": [],
  }
  component_dir = work_dir / "auto_precision_native_tp"
  manifest_path = save_quantized_component(quantized,
                                           component_dir,
                                           "transformer",
                                           config,
                                           tp_plan=tp_plan)
  manifest = _read_json(manifest_path)

  def make_shell() -> nn.Module:
    shell = nn.Module()
    shell.col = nn.Linear(8, 12, bias=False, dtype=torch.bfloat16, device="cuda")
    shell.proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16, device="cuda")
    return shell

  restored = load_quantized_component(make_shell(), component_dir, assign_local=True, tp_rank=0)
  assert isinstance(restored.col, QW8A8Linear)
  assert isinstance(restored.proj, NVFP4Linear)
  assert restored.col.out_features == 6
  assert restored._auto_precision_plan == quantized._auto_precision_plan
  assert restored._auto_precision_result["distributed"]["tp_mode"] == "native"

  for mutation, error in (("degree", "TP degree changed"), ("mode", "TP mode changed"),
                          ("missing", "TP plan entry is missing"),
                          ("unexpected", "unexpectedly has a TP plan entry")):
    tampered = copy.deepcopy(manifest)
    if mutation == "degree":
      tampered["tp_plan"]["tp_size"] = 4
    elif mutation == "mode":
      tampered["tp_plan"]["layers"]["col"]["mode"] = "row"
    elif mutation == "missing":
      del tampered["tp_plan"]["layers"]["col"]
    else:
      tampered["tp_plan"]["layers"]["proj"] = {
        "mode": "col",
        "full_in_features": 8,
        "full_out_features": 8,
      }
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
      load_quantized_component(make_shell(), component_dir, assign_local=True, tp_rank=0)

  fused = copy.deepcopy(manifest)
  col_spec = fused["tp_plan"]["layers"].pop("col")
  fused["tp_plan"]["fused_projections"] = [{
    "target_path": "col",
    "source_paths": ["col"],
    **col_spec,
  }]
  manifest_path.write_text(json.dumps(fused), encoding="utf-8")
  restored = load_quantized_component(make_shell(), component_dir, assign_local=True, tp_rank=0)
  assert isinstance(restored.col, QW8A8Linear)
  assert restored.col.out_features == 6


@requires_native_fp4
def test_auto_precision_component_roundtrip_does_not_require_filter_fn(work_dir: Path) -> None:
  torch.manual_seed(19)
  config = _native_config("nvfp4",
                          filter_fn=lambda _module, name: name == "proj_out",
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                          })
  quantized = quantize(ToyTransformer().cuda(), config)
  assert set(quantized._auto_precision_plan["candidate_layers"]) == {"proj_out"}
  component_dir = work_dir / "auto_precision_filter_fn"
  manifest_path = save_quantized_component(quantized, component_dir, "transformer", config)
  manifest = _read_json(manifest_path)
  assert "filter_fn" not in manifest["quantize_config"]
  restored = load_quantized_component(ToyTransformer().cuda(), component_dir)
  assert restored._auto_precision_plan == quantized._auto_precision_plan
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))


def test_component_serialization_helpers_are_exported() -> None:
  import cache_dit.quantization as quantization

  for name in ("save_quantized_component", "load_quantized_component", "save_quantized_pipeline",
               "load_quantized_pipeline_components"):
    assert getattr(cache_dit, name) is getattr(quantization, name)
  for name in ("build_auto_precision_plan", "dump_auto_precision_plan", "load_auto_precision_plan",
               "validate_auto_precision_plan"):
    assert getattr(cache_dit, name) is getattr(quantization, name)


def _convert_to_streaming_component_dir(source_dir: Path,
                                        target_dir: Path,
                                        shard_size_bytes: int = 4096) -> dict:
  from safetensors import safe_open
  from safetensors.torch import save_file
  from cache_dit.quantization.streaming.writer import storage_tensor_sha256

  shutil.copytree(source_dir, target_dir)
  manifest_path = target_dir / COMPONENT_MANIFEST
  manifest = _read_json(manifest_path)
  weights_path = target_dir / manifest.pop("weights")
  with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
    state = {key: handle.get_tensor(key) for key in handle.keys()}
  weights_path.unlink()
  items = list(state.items())
  midpoint = max(len(items) // 2, 1)
  groups = [items[:midpoint], items[midpoint:]]
  files = []
  tensors = {}
  for index, group in enumerate(groups):
    if not group:
      continue
    name = f"weights-{index:05d}.safetensors"
    tensors_in_file = {key: value for key, value in group}
    save_file(tensors_in_file, str(target_dir / name))
    file_size = (target_dir / name).stat().st_size
    files.append({
      "name": name,
      "size_bytes": file_size,
      "indivisible": False,
      "keys": [key for key, _ in group],
    })
    for key, value in group:
      tensors[key] = {
        "file": name,
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "bytes": value.numel() * value.element_size(),
        "sha256": storage_tensor_sha256(value),
      }
  index_name = "streaming_index.json"
  (target_dir / index_name).write_text(
    json.dumps({
      "format_version": 1,
      "files": files,
      "tensors": tensors,
    }),
    encoding="utf-8",
  )
  manifest["streaming"] = {
    "format_version": 1,
    "weight_files": [entry["name"] for entry in files],
    "index": index_name,
    "shard_size_bytes": shard_size_bytes,
    "file_count": len(files),
    "output_bytes": sum(entry["bytes"] for entry in tensors.values()),
    "digests": {
      "source": "s",
      "config": "c",
      "tp_plan": "p",
      "jobs": "j",
      "output": "o",
    },
  }
  manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
  return manifest


@requires_native_fp8
def test_streaming_native_component_direct_load_and_corrupt_index(
  work_dir: Path,
  monkeypatch,
) -> None:
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  torch.manual_seed(17)
  config = _native_config("float8_per_row")
  quantized = quantize(ToyTransformer().cuda(), config)
  source_dir = work_dir / "single"
  save_quantized_component(quantized, source_dir, "transformer", config)
  stream_dir = work_dir / "streaming"
  manifest = _convert_to_streaming_component_dir(source_dir, stream_dir)
  assert manifest["streaming"]["file_count"] == 2
  calls = []
  original = nn.Module.load_state_dict

  def forbidden(self, *args, **kwargs):
    calls.append(1)
    raise AssertionError("streaming load must not merge a full state dict")

  shell = ToyTransformer().cuda()
  from collections import Counter
  import safetensors
  import cache_dit.quantization.streaming.journal as journal_mod

  reads = Counter()
  real_safe_open = safetensors.safe_open

  class SafeOpenSpy:

    def __init__(self, context) -> None:
      self.context = context
      self.handle = None

    def __enter__(self):
      self.handle = self.context.__enter__()
      return self

    def __exit__(self, exc_type, exc, tb):
      return self.context.__exit__(exc_type, exc, tb)

    def keys(self):
      return self.handle.keys()

    def get_slice(self, key):
      return self.handle.get_slice(key)

    def get_tensor(self, key):
      reads[key] += 1
      return self.handle.get_tensor(key)

  def spying_safe_open(*args, **kwargs):
    return SafeOpenSpy(real_safe_open(*args, **kwargs))

  streaming_index = _read_json(stream_dir / "streaming_index.json")
  with monkeypatch.context() as patch:
    patch.setattr(nn.Module, "load_state_dict", forbidden)
    patch.setattr(safetensors, "safe_open", spying_safe_open)
    patch.setattr(journal_mod, "safe_open", spying_safe_open)
    restored = load_quantized_component(shell, stream_dir)
  assert reads == Counter({key: 1 for key in streaming_index["tensors"]})
  assert calls == []
  assert nn.Module.load_state_dict is original
  assert isinstance(restored.proj_out, QW8A8Linear)
  assert restored._fp8_quantized_layers == tuple(manifest["native_layers"])
  _assert_same_outputs(quantized, restored, _probe_input(4, 256))

  # Same-size payload flips are detected by the assignment pass itself, including a failure on
  # the very last key of the last shard after every earlier tensor has already been assigned.
  first_key = next(iter(streaming_index["tensors"]))
  last_file = streaming_index["files"][-1]
  last_key = last_file["keys"][-1]
  assert last_file["name"] == manifest["streaming"]["weight_files"][-1]
  assert streaming_index["tensors"][last_key]["file"] == last_file["name"]
  for tampered_key in (first_key, last_key):
    shard_path = stream_dir / streaming_index["tensors"][tampered_key]["file"]
    original_shard = shard_path.read_bytes()
    tensors = load_file(str(shard_path))
    tensors[tampered_key].view(torch.uint8).reshape(-1)[0] ^= 1
    save_file(tensors, str(shard_path))
    assert shard_path.stat().st_size == len(original_shard)
    try:
      reads.clear()
      with monkeypatch.context() as patch:
        patch.setattr(safetensors, "safe_open", spying_safe_open)
        patch.setattr(journal_mod, "safe_open", spying_safe_open)
        with pytest.raises(ValueError, match="SHA-256 mismatch") as exc:
          load_quantized_component(ToyTransformer().cuda(), stream_dir)
      assert tampered_key in str(exc.value)
      if tampered_key == last_key:
        assert reads == Counter({key: 1 for key in streaming_index["tensors"]})
    finally:
      shard_path.write_bytes(original_shard)

  # Corrupt index metadata fails closed.
  index_path = stream_dir / "streaming_index.json"
  index = _read_json(index_path)
  first_key = next(iter(index["tensors"]))
  index["tensors"][first_key]["shape"] = [1, 2, 3]
  index_path.write_text(json.dumps(index), encoding="utf-8")
  with pytest.raises(ValueError, match="metadata|byte size"):
    load_quantized_component(ToyTransformer().cuda(), stream_dir)


def test_pipeline_manifest_streaming_block_validation(tmp_path: Path) -> None:
  manifest = {
    "format": "cache_dit_quantized_pipeline",
    "version": 1,
    "pipeline_class": "x:Y",
    "source_model": "org/tiny-model",
    "components": {
      "transformer": {
        "config": "cache_dit_quant/transformer/config.json",
        "manifest": "cache_dit_quant/transformer/component_manifest.json",
      }
    },
    "streaming": {
      "format_version": 1,
      "components": {
        "transformer": {
          "tp_size": 1,
          "rank_dirs": ["cache_dit_quant/transformer"],
          "digest": "abc",
        }
      },
    },
  }

  def _write(name: str, payload: dict) -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / PIPELINE_MANIFEST).write_text(json.dumps(payload), encoding="utf-8")
    return root

  assert detect_quantized_pipeline(_write("good", manifest)) == manifest
  bad_version = json.loads(json.dumps(manifest))
  bad_version["streaming"]["format_version"] = 2
  with pytest.raises(ValueError, match="format_version"):
    detect_quantized_pipeline(_write("bad_version", bad_version))
  bad_dir = json.loads(json.dumps(manifest))
  bad_dir["streaming"]["components"]["transformer"]["rank_dirs"] = ["../outside"]
  with pytest.raises(ValueError, match="cache_dit_quant"):
    detect_quantized_pipeline(_write("bad_dir", bad_dir))
  unhashable_ranks = json.loads(json.dumps(manifest))
  unhashable_ranks["streaming"]["components"]["transformer"]["rank_dirs"] = [[]]
  with pytest.raises(ValueError, match="relative strings"):
    detect_quantized_pipeline(_write("unhashable_ranks", unhashable_ranks))
  no_digest = json.loads(json.dumps(manifest))
  del no_digest["streaming"]["components"]["transformer"]["digest"]
  with pytest.raises(ValueError, match="digest"):
    detect_quantized_pipeline(_write("no_digest", no_digest))
  bad_rank_count = json.loads(json.dumps(manifest))
  bad_rank_count["streaming"]["components"]["transformer"]["tp_size"] = 2
  with pytest.raises(ValueError, match="rank_dirs.*tp_size=2"):
    detect_quantized_pipeline(_write("bad_rank_count", bad_rank_count))
  duplicate_ranks = json.loads(json.dumps(manifest))
  duplicate_ranks["streaming"]["components"]["transformer"].update(
    tp_size=2,
    rank_dirs=["cache_dit_quant/transformer", "cache_dit_quant/transformer"],
  )
  with pytest.raises(ValueError, match="duplicate rank_dirs"):
    detect_quantized_pipeline(_write("duplicate_ranks", duplicate_ranks))


def test_magi2_pipeline_rank_dirs_are_complete_and_digest_bound(tmp_path: Path) -> None:
  """Packed pipeline loading validates all rank directories, not just the current rank."""

  from cache_dit.quantization.serialization import _magi2_streaming_rank_dir

  rank_dirs = [f"cache_dit_quant/transformer/tp8/rank{rank}" for rank in range(8)]
  rank_digests = {str(rank): f"output-{rank}" for rank in range(8)}
  for rank, relative in enumerate(rank_dirs):
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    (directory / COMPONENT_MANIFEST).write_text(json.dumps({
      "serialization": "magi2_flashinfer_nvfp4",
      "streaming": {
        "digests": {
          "output": f"output-{rank}"
        }
      },
    }),
                                                encoding="utf-8")
  manifest = {
    "streaming": {
      "components": {
        "transformer": {
          "tp_size": 8,
          "rank_dirs": rank_dirs,
          "rank_digests": rank_digests,
        }
      }
    }
  }
  assert _magi2_streaming_rank_dir(manifest, tmp_path, "transformer",
                                   3) == (tmp_path / rank_dirs[3])
  (tmp_path / rank_dirs[6] / COMPONENT_MANIFEST).unlink()
  with pytest.raises(FileNotFoundError, match="rank6"):
    _magi2_streaming_rank_dir(manifest, tmp_path, "transformer", 0)
  (tmp_path / rank_dirs[6] / COMPONENT_MANIFEST).write_text(json.dumps({
    "serialization": "magi2_flashinfer_nvfp4",
    "streaming": {
      "digests": {
        "output": "stale"
      }
    },
  }),
                                                            encoding="utf-8")
  with pytest.raises(ValueError, match="rank6.*digest"):
    _magi2_streaming_rank_dir(manifest, tmp_path, "transformer", 0)
