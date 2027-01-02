"""Coverage for the `cache_dit.convert` CLI (positional MODEL_DIR + --quantize-config).

The end-to-end cases swap `DiffusionPipeline.from_pretrained` for a tiny pipeline, so the real
argument resolution, component iteration, quantization and manifest writing all run while no
diffusion checkpoint is downloaded.
"""

from __future__ import annotations

import errno
import filecmp
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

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
  (source / "transformer").mkdir(parents=True, exist_ok=True)
  (source / "vae").mkdir(parents=True, exist_ok=True)
  (source / "assets").mkdir(parents=True, exist_ok=True)
  (source / "model_index.json").write_text(
    json.dumps({
      "_class_name": "TinyPipeline",
      "sample_sigmas": [1.0, 0.5, 0.0],
      "transformer": ["test", "TinyTransformer"],
      "vae": ["test", "TinyVAE"],
    }),
    encoding="utf-8",
  )
  (source / "transformer" / "config.json").write_text('{"in_features": 128}\n', encoding="utf-8")
  (source / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"float-weights")
  (source / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
    "{}\n", encoding="utf-8")
  (source / "transformer" / "helper.pt").write_bytes(b"non-weight-asset")
  (source / "transformer" / "modeling.py").write_text("CUSTOM = True\n", encoding="utf-8")
  (source / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"vae-weights")
  (source / "assets" / "reference.txt").write_text("reference\n", encoding="utf-8")
  (source / "custom_pipeline.py").write_text("PIPELINE = True\n", encoding="utf-8")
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


@pytest.mark.parametrize("quant_type", [
  "svdq_fp8_r32_dq", "svdq_w8a8_r32_dq", "svdq_fp6_r32_dq", "svdq_w6a6_r32_dq", "svdq_w4a8_r32_dq",
  "svdq_w1a4_r32_dq", "svdq_w2a4_r32_dq", "svdq_w3a4_r32_dq"
])
def test_convert_args_require_bf16_for_svdq_bf16_only_families(
    quant_type: str, capsys: pytest.CaptureFixture) -> None:
  """Families with BF16 low-rank and smooth tensors reject a non-bf16 pipeline dtype."""

  with pytest.raises(SystemExit):
    converter._get_args([
      "/models/src", "--save-dir", "/models/out", "--quantize-config", quant_type, "--torch-dtype",
      "float16"
    ])
  assert "requires --torch-dtype bfloat16" in capsys.readouterr().err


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
  """Independent output is empty; the source directory itself enables in-place mode."""

  source = _source_dir(tmp_path)
  resolved_source, destination, in_place = converter._prepare_save_dir(
    str(source), str(tmp_path / "out"))
  assert resolved_source == str(source)
  assert destination.is_dir()
  assert not in_place

  assert converter._prepare_save_dir(str(source), str(source))[2] is True

  with pytest.raises(ValueError, match="must not contain one another"):
    converter._prepare_save_dir(str(source), str(source / "nested"))

  busy = tmp_path / "busy"
  busy.mkdir()
  (busy / "keep.txt").write_text("x", encoding="utf-8")
  with pytest.raises(FileExistsError, match="must be empty"):
    converter._prepare_save_dir(str(source), str(busy))

  empty = tmp_path / "empty"
  empty.mkdir()
  assert converter._prepare_save_dir(str(source), str(empty))[1] == empty.resolve()

  (source / "quant_manifest.json").write_text("{}\n", encoding="utf-8")
  with pytest.raises(ValueError, match="already been converted"):
    converter._prepare_save_dir(str(source), str(tmp_path / "another-out"))


def test_selected_quantization_reserve_ignores_unloaded_partitions(tmp_path: Path,
                                                                   monkeypatch) -> None:
  root = tmp_path / "checkpoint"
  (root / "transformer").mkdir(parents=True)
  (root / "transformer_ref").mkdir()
  (root / "transformer" / "weights.safetensors").write_bytes(b"x" * 10)
  (root / "transformer_ref" / "weights.safetensors").write_bytes(b"x" * 100)
  spec = SimpleNamespace(subfolder="transformer")
  pipe = SimpleNamespace(_component_specs={"transformer": spec})
  monkeypatch.setattr(converter, "iter_transformer_modules",
                      lambda pipeline: [("transformer", object())])
  args = SimpleNamespace(quantize_fields={})
  assert converter._selected_quantization_reserve(pipe, root, args) == 10


def test_component_checkpoint_dir_layout(tmp_path: Path) -> None:
  """Component checkpoints live under `<save-dir>/cache_dit_quant/<component>`."""

  path = converter._component_checkpoint_dir(tmp_path, "transformer_2")
  assert path == tmp_path / "cache_dit_quant" / "transformer_2"
  assert path.is_dir()


def test_insufficient_disk_rejects_before_copy(tmp_path: Path, monkeypatch) -> None:
  source = _source_dir(tmp_path)
  destination = tmp_path / "out"
  monkeypatch.setattr(converter.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
  with pytest.raises(OSError, match="Not enough disk space") as error:
    converter.entrypoint([
      str(source), "--save-dir",
      str(destination), "--quantize-config", "float8_weight_only", "--device", "cpu"
    ])
  assert error.value.errno == errno.ENOSPC
  assert f"--save-dir {source}" in str(error.value)
  assert destination.is_dir() and not any(destination.iterdir())


def test_hub_snapshot_disk_precheck_happens_before_download(tmp_path: Path, monkeypatch) -> None:
  from huggingface_hub.errors import LocalEntryNotFoundError

  calls = []

  def _snapshot(repo_id, local_files_only=False):
    calls.append((repo_id, local_files_only))
    if local_files_only:
      raise LocalEntryNotFoundError("not cached")
    return str(tmp_path / "snapshot")

  info = SimpleNamespace(siblings=[SimpleNamespace(size=1024 ** 3)])
  monkeypatch.setattr("huggingface_hub.snapshot_download", _snapshot)
  monkeypatch.setattr("huggingface_hub.HfApi.model_info", lambda self, repo_id, **kwargs: info)
  monkeypatch.setattr(converter.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
  with pytest.raises(OSError, match="Hub snapshot and copy require"):
    converter._resolve_source_tree("org/large-model", tmp_path / "out")
  assert calls == [("org/large-model", True)]


def test_hub_target_disk_precheck_happens_before_download(tmp_path: Path, monkeypatch) -> None:
  from huggingface_hub.errors import LocalEntryNotFoundError

  calls = []

  def _snapshot(repo_id, local_files_only=False):
    calls.append((repo_id, local_files_only))
    raise LocalEntryNotFoundError("not cached")

  fake_cache = tmp_path / "fake_hf_cache"
  fake_cache.mkdir()

  def _disk_usage(path):
    free = 10 * 1024 ** 3 if Path(path) == fake_cache else 1
    return SimpleNamespace(free=free)

  info = SimpleNamespace(siblings=[SimpleNamespace(size=1024 ** 3)])
  monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(fake_cache))
  monkeypatch.setattr("huggingface_hub.snapshot_download", _snapshot)
  monkeypatch.setattr("huggingface_hub.HfApi.model_info", lambda self, repo_id, **kwargs: info)
  monkeypatch.setattr(converter.shutil, "disk_usage", _disk_usage)
  with pytest.raises(OSError, match="Not enough disk space"):
    converter._resolve_source_tree("org/large-model", tmp_path / "out")
  assert calls == [("org/large-model", True)]


def test_unsupported_quant_type_fails_before_copy(tmp_path: Path) -> None:
  source = _source_dir(tmp_path)
  destination = tmp_path / "out"
  with pytest.raises(ValueError, match="does not support checkpoint serialization"):
    converter.entrypoint([
      str(source), "--save-dir",
      str(destination), "--quantize-config", "int4_weight_only", "--device", "cpu"
    ])
  assert not destination.exists()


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
  assert manifest["components"]["transformer"]["config"] == (
    "cache_dit_quant/transformer/config.json")
  assert (save_dir / "cache_dit_quant" / "transformer" / "config.json").is_file()
  assert not (save_dir / "transformer" / "diffusion_pytorch_model.safetensors").exists()
  assert not (save_dir / "transformer" / "diffusion_pytorch_model.safetensors.index.json").exists()
  assert (save_dir / "transformer" / "helper.pt").is_file()
  assert filecmp.cmp(source / "transformer" / "config.json",
                     save_dir / "transformer" / "config.json",
                     shallow=False)
  assert filecmp.cmp(source / "vae" / "diffusion_pytorch_model.safetensors",
                     save_dir / "vae" / "diffusion_pytorch_model.safetensors",
                     shallow=False)
  assert filecmp.cmp(source / "assets" / "reference.txt",
                     save_dir / "assets" / "reference.txt",
                     shallow=False)
  assert (save_dir / "custom_pipeline.py").read_bytes() == (source /
                                                            "custom_pipeline.py").read_bytes()
  assert (save_dir / "cache_dit_quant" / "transformer" / "weights.safetensors").is_file()
  assert _read_json(save_dir / "model_index.json")["sample_sigmas"] == [1.0, 0.5, 0.0]

  components = load_quantized_pipeline_components(save_dir)
  assert set(components) == {"transformer"}
  assert components["transformer"]._quantize_type == "float8_weight_only"


@requires_torchao_quant
def test_convert_entrypoint_in_place_preserves_every_source_file(tmp_path: Path,
                                                                 monkeypatch) -> None:
  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE(), sample_sigmas=[1.0, 0.5, 0.0])
  _stub_from_pretrained(monkeypatch, pipe)
  source = _source_dir(tmp_path)
  original = {
    path.relative_to(source): path.read_bytes()
    for path in source.rglob("*") if path.is_file()
  }

  converter.entrypoint([
    str(source), "--save-dir",
    str(source), "--quantize-config", "float8_weight_only", "--device", "cpu"
  ])

  for relative, content in original.items():
    assert (source / relative).read_bytes() == content
  assert (source / "transformer" / "diffusion_pytorch_model.safetensors").is_file()
  assert (source / "cache_dit_quant" / "transformer" / "weights.safetensors").is_file()
  assert detect_quantized_pipeline(source) is not None
  assert load_quantized_pipeline_components(source)["transformer"]._quantize_type == (
    "float8_weight_only")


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
  component_dir = save_dir / "cache_dit_quant" / "transformer"
  assert (component_dir / "svdq_int4_r32_dq.safetensors").is_file()
  assert (component_dir / "quant_config.json").is_file()
  component_manifest = _read_json(component_dir / "component_manifest.json")
  assert component_manifest["checkpoint"] == "svdq_int4_r32_dq.safetensors"
  assert component_manifest["quantize_config"]["svdq_kwargs"]["quantize_device"] == "cpu"

  restored = load_quantized_pipeline_components(save_dir)["transformer"]
  assert type(restored.proj_in).__name__ == "SVDQW4A4Linear"


def test_convert_entrypoint_svdq_in_place_preserves_source(tmp_path: Path, monkeypatch) -> None:
  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE(), sample_sigmas=[1.0, 0.0])
  _stub_from_pretrained(monkeypatch, pipe)
  source = _source_dir(tmp_path)
  original = {
    path.relative_to(source): path.read_bytes()
    for path in source.rglob("*") if path.is_file()
  }

  converter.entrypoint([
    str(source), "--save-dir",
    str(source), "--quantize-config", "svdq_int4_r32_dq", "--svdq-params", "quantize_device=cpu",
    "--device", "cpu"
  ])

  for relative, content in original.items():
    assert (source / relative).read_bytes() == content
  assert (source / "transformer" / "diffusion_pytorch_model.safetensors").is_file()
  assert (source / "cache_dit_quant" / "transformer" / "svdq_int4_r32_dq.safetensors").is_file()
  assert detect_quantized_pipeline(source) is not None


@requires_torchao_quant
def test_copied_checkpoint_reloads_offline_after_source_removal(tmp_path: Path,
                                                                monkeypatch) -> None:
  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE(), sample_sigmas=[1.0, 0.5, 0.0])
  source = tmp_path / "real-source"
  pipe.save_pretrained(str(source))
  (source / "assets").mkdir()
  (source / "assets" / "reference.txt").write_text("reference\n", encoding="utf-8")
  (source / "custom_pipeline.py").write_text("CUSTOM = True\n", encoding="utf-8")
  save_dir = tmp_path / "out"
  with monkeypatch.context() as patch:
    _stub_from_pretrained(patch, pipe)
    converter.entrypoint([
      str(source), "--save-dir",
      str(save_dir), "--quantize-config", "float8_weight_only", "--device", "cpu"
    ])

  moved = tmp_path / "relocated"
  shutil.move(str(save_dir), str(moved))
  shutil.rmtree(source)
  empty_cache = tmp_path / "empty-hf-cache"
  empty_cache.mkdir()
  monkeypatch.setenv("HF_HOME", str(empty_cache))
  monkeypatch.setenv("HF_HUB_OFFLINE", "1")
  monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

  transformer = load_quantized_pipeline_components(moved)["transformer"]
  restored = TinyPipeline.from_pretrained(
    moved,
    transformer=transformer,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
  )
  assert restored.transformer._quantize_type == "float8_weight_only"
  assert torch.equal(restored.vae.conv.weight, pipe.vae.conv.weight.to(torch.bfloat16))
  assert (moved / "assets" / "reference.txt").is_file()
  assert (moved / "custom_pipeline.py").is_file()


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


def test_streaming_cli_args_and_shard_size_default(tmp_path: Path) -> None:
  """--streaming parses the shard budget with GiB/GB and defaults to 4GiB."""

  root = tmp_path / "model"
  root.mkdir()
  base = [
    str(root), "--save-dir",
    str(root), "--quantize-config", "float8_per_row,backend=cache_dit"
  ]
  args = converter._get_args(base + ["--streaming"])
  assert args.streaming is True
  assert args.resume is False
  assert args.streaming_output_shard_size == 4 * 2 ** 30
  args = converter._get_args(base + ["--streaming", "--streaming-output-shard-size", "1GB"])
  assert args.streaming_output_shard_size == 10 ** 9
  args = converter._get_args(base +
                             ["--streaming", "--streaming-output-shard-size", "2GiB", "--resume"])
  assert args.streaming_output_shard_size == 2 * 2 ** 30
  assert args.resume is True
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--resume"])
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--streaming-output-shard-size", "1GiB"])


def test_streaming_resume_skips_quantized_checkpoint_guard(tmp_path: Path) -> None:
  """Streaming resume may re-apply --quantize-config for validation; normal requant stays
  blocked."""

  root = tmp_path / "checkpoint"
  root.mkdir()
  manifest = {
    "format": "cache_dit_quantized_pipeline",
    "version": 1,
    "pipeline_class": "x:Y",
    "source_model": str(root),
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
  (root / "quant_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  base = [
    str(root), "--save-dir",
    str(root), "--quantize-config", "float8_per_row,backend=cache_dit"
  ]
  with pytest.raises(ValueError, match="already contains quantized weights"):
    converter._get_args(base)
  args = converter._get_args(base + ["--streaming", "--resume"])
  assert args.streaming is True and args.resume is True
  assert args.quantize is True
  assert args.quantize_type == "float8_per_row"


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
