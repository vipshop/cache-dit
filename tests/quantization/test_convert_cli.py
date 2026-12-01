"""Coverage for the `cache_dit.convert` CLI (positional MODEL_DIR + --quantize-config).

The end-to-end cases swap `DiffusionPipeline.from_pretrained` for a tiny pipeline, so the real
argument resolution, component iteration, quantization and manifest writing all run while no
diffusion checkpoint is downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from diffusers import DiffusionPipeline, ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch import nn

from cache_dit.quantization import converter
from cache_dit.quantization.serialization import (
  detect_quantized_pipeline,
  load_quantized_pipeline_components,
)

requires_torchao_quant = pytest.mark.skipif(
  not torch.cuda.is_available(),
  reason="cache-dit TorchAO quantization requires CUDA",
)


class TinyTransformer(ModelMixin, ConfigMixin):

  @register_to_config
  def __init__(self, in_features: int = 128, out_features: int = 128) -> None:
    super().__init__()
    self.proj_in = nn.Linear(in_features, out_features, dtype=torch.bfloat16)
    self.proj_out = nn.Linear(out_features, out_features, dtype=torch.bfloat16)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.proj_out(torch.tanh(self.proj_in(hidden_states)))


class TinyVAE(ModelMixin, ConfigMixin):

  @register_to_config
  def __init__(self, channels: int = 4) -> None:
    super().__init__()
    self.conv = nn.Conv2d(channels, channels, 3, padding=1)


class TinyPipeline(DiffusionPipeline):

  def __init__(self, transformer, vae, sample_sigmas=None) -> None:
    super().__init__()
    self.register_modules(transformer=transformer, vae=vae)
    self.register_to_config(sample_sigmas=sample_sigmas)


class VAEPipeline(DiffusionPipeline):
  """Pipeline without a denoising transformer, used for the empty-selection guard."""

  def __init__(self, vae, sample_sigmas=None) -> None:
    super().__init__()
    self.register_modules(vae=vae)
    self.register_to_config(sample_sigmas=sample_sigmas)


def _source_dir(root: Path) -> Path:
  source = root / "source"
  source.mkdir(parents=True, exist_ok=True)
  (source / "model_index.json").write_text("{}\n", encoding="utf-8")
  return source


def _stub_from_pretrained(monkeypatch, pipe: DiffusionPipeline) -> None:

  def _from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
    return pipe

  monkeypatch.setattr(DiffusionPipeline, "from_pretrained", classmethod(_from_pretrained))


def _read_json(path: Path) -> dict:
  return json.loads(path.read_text(encoding="utf-8"))


def test_convert_args_take_positional_model_dir_and_quantize_config() -> None:
  """MODEL_DIR is positional and --quantize-config drives the component config."""

  args = converter._get_args([
    "/models/FLUX.1-dev", "--save-dir", "/models/out", "--quantize-config",
    "float8_per_row,text:float8_weight_only"
  ])
  assert args.model_path == "/models/FLUX.1-dev"
  assert args.legacy_model_path is None
  assert args.save_dir == "/models/out"
  assert args.quantize is True
  assert args.quantize_type == "float8_per_row"
  assert args.quantize_fields["text_encoder"] == "float8_weight_only"
  assert args.svdq_kwargs is None
  assert args.compile is False
  assert args.offload_type is None
  assert args.offload_fields == {}


def test_convert_args_resolve_svdq_overrides() -> None:
  """SVDQ options come from --svdq-params and reach the resolved kwargs."""

  args = converter._get_args([
    "/models/FLUX.1-dev", "--save-dir", "/models/out", "--quantize-config", "svdq_int4_r32_dq",
    "--svdq-params", "quantize_device=cpu,smooth_strategy=weight"
  ])
  assert args.quantize_type == "svdq_int4_r32_dq"
  assert args.svdq_kwargs["quantize_device"] == "cpu"
  assert args.svdq_kwargs["smooth_strategy"] == "weight"


@pytest.mark.parametrize(
  "argv",
  [
    ["--save-dir", "/models/out", "--quantize-config", "float8_per_row"],
    ["/models/src", "--save-dir", "/models/out"],
    [
      "/models/src", "--model-path", "/models/src2", "--save-dir", "/models/out",
      "--quantize-config", "float8_per_row"
    ],
    [
      "/models/src", "--save-dir", "/models/out", "--quantize-config", "float8_per_row",
      "--quant-type", "float8_per_row"
    ],
  ],
)
def test_convert_args_require_exactly_one_model_source(argv: list[str]) -> None:
  """A missing MODEL_DIR or a conflicting alias exits through argparse."""

  with pytest.raises(SystemExit):
    converter._get_args(argv)


def test_convert_args_reject_few_shot_svdq() -> None:
  """Offline conversion cannot serialize the few-shot smoothing strategy."""

  with pytest.raises(SystemExit):
    converter._get_args([
      "/models/src", "--save-dir", "/models/out", "--quantize-config", "svdq_int4_r32_dq",
      "--svdq-params", "smooth_strategy=few_shot"
    ])


def test_convert_args_warn_for_deprecated_aliases(recwarn) -> None:
  """--model-path and --quant-type keep working but emit a deprecation warning."""

  args = converter._get_args(
    ["--model-path", "/models/src", "--save-dir", "/models/out", "--quant-type", "float8_per_row"])
  assert args.model_path == "/models/src"
  assert args.quantize_type == "float8_per_row"
  messages = [
    str(warning.message) for warning in recwarn.list
    if issubclass(warning.category, DeprecationWarning)
  ]
  assert any("--model-path and --quant-type are deprecated" in message for message in messages)


def test_prepare_save_dir_guards(tmp_path: Path) -> None:
  """The output directory must be new and distinct from the source model."""

  source = _source_dir(tmp_path)
  resolved_source, destination = converter._prepare_save_dir(str(source), str(tmp_path / "out"))
  assert resolved_source == str(source)
  assert destination.is_dir()

  with pytest.raises(ValueError, match="must differ from the source model directory"):
    converter._prepare_save_dir(str(source), str(source))

  busy = tmp_path / "busy"
  busy.mkdir()
  (busy / "keep.txt").write_text("x", encoding="utf-8")
  with pytest.raises(FileExistsError, match="must be empty"):
    converter._prepare_save_dir(str(source), str(busy))

  empty = tmp_path / "empty"
  empty.mkdir()
  assert converter._prepare_save_dir(str(source), str(empty))[1] == empty.resolve()


def test_component_checkpoint_dir_layout(tmp_path: Path) -> None:
  """Component checkpoints live under `<save-dir>/quantized/<component>`."""

  path = converter._component_checkpoint_dir(tmp_path, "transformer_2")
  assert path == tmp_path / "quantized" / "transformer_2"
  assert path.is_dir()


def test_resolve_torch_dtype() -> None:
  """The dtype flag maps onto the torch dtypes used to load the float pipeline."""

  assert converter._resolve_torch_dtype("bfloat16") is torch.bfloat16
  assert converter._resolve_torch_dtype("float16") is torch.float16
  assert converter._resolve_torch_dtype("float32") is torch.float32


@requires_torchao_quant
def test_convert_entrypoint_writes_torchao_pipeline(tmp_path: Path, monkeypatch) -> None:
  """A TorchAO conversion produces the documented pipeline layout."""

  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE(), sample_sigmas=[1.0, 0.5, 0.0])
  _stub_from_pretrained(monkeypatch, pipe)
  source = _source_dir(tmp_path)
  save_dir = tmp_path / "out"

  converter.entrypoint([
    str(source), "--save-dir",
    str(save_dir), "--quantize-config", "float8_weight_only", "--device", "cpu"
  ])

  manifest = detect_quantized_pipeline(save_dir)
  assert manifest is not None
  assert manifest["source_model"] == str(source)
  assert manifest["components"]["transformer"]["serialization"] == "torchao"
  assert manifest["components"]["transformer"]["config"] == "transformer/config.json"
  assert (save_dir / "transformer" / "config.json").is_file()
  assert not any(path.suffix == ".safetensors" for path in (save_dir / "transformer").iterdir())
  assert (save_dir / "quantized" / "transformer" / "weights.safetensors").is_file()
  assert _read_json(save_dir / "model_index.json")["sample_sigmas"] == [1.0, 0.5, 0.0]

  components = load_quantized_pipeline_components(save_dir)
  assert set(components) == {"transformer"}
  assert components["transformer"]._quantize_type == "float8_weight_only"


def test_convert_entrypoint_writes_svdq_pipeline(tmp_path: Path, monkeypatch) -> None:
  """The SVDQ branch points serialize_to at the component dir and writes its checkpoint."""

  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE(), sample_sigmas=[1.0, 0.0])
  _stub_from_pretrained(monkeypatch, pipe)
  source = _source_dir(tmp_path)
  save_dir = tmp_path / "out"

  converter.entrypoint([
    str(source), "--save-dir",
    str(save_dir), "--quantize-config", "svdq_int4_r32_dq", "--svdq-params", "quantize_device=cpu",
    "--device", "cpu"
  ])

  manifest = detect_quantized_pipeline(save_dir)
  assert manifest is not None
  assert manifest["components"]["transformer"]["serialization"] == "svdq"
  component_dir = save_dir / "quantized" / "transformer"
  assert (component_dir / "svdq_int4_r32_dq.safetensors").is_file()
  assert (component_dir / "quant_config.json").is_file()
  component_manifest = _read_json(component_dir / "component_manifest.json")
  assert component_manifest["checkpoint"] == "svdq_int4_r32_dq.safetensors"
  assert component_manifest["quantize_config"]["svdq_kwargs"]["quantize_device"] == "cpu"

  restored = load_quantized_pipeline_components(save_dir)["transformer"]
  assert type(restored.proj_in).__name__ == "SVDQW4A4Linear"


@requires_torchao_quant
def test_convert_entrypoint_requires_a_text_encoder(tmp_path: Path, monkeypatch) -> None:
  """Asking to quantize the text encoder of a pipeline that has none fails early."""

  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE(), sample_sigmas=[1.0, 0.0])
  _stub_from_pretrained(monkeypatch, pipe)
  source = _source_dir(tmp_path)

  with pytest.raises(ValueError, match="no primary text encoder exists"):
    converter.entrypoint([
      str(source), "--save-dir",
      str(tmp_path / "out"), "--quantize-config", "float8_weight_only,text:float8_weight_only",
      "--device", "cpu"
    ])


def test_convert_entrypoint_requires_a_selected_component(tmp_path: Path, monkeypatch) -> None:
  """A conversion that quantizes nothing is rejected instead of writing an empty manifest."""

  pipe = VAEPipeline(vae=TinyVAE(), sample_sigmas=[1.0, 0.0])
  _stub_from_pretrained(monkeypatch, pipe)
  source = _source_dir(tmp_path)

  with pytest.raises(ValueError, match="did not select any pipeline component"):
    converter.entrypoint([
      str(source), "--save-dir",
      str(tmp_path / "out"), "--quantize-config", "float8_weight_only", "--device", "cpu"
    ])
