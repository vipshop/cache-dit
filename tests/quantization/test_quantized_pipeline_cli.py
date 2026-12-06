"""Coverage for the generate/serve CLI path that consumes a quantized pipeline checkpoint.

Quantized checkpoints are detected from their manifest, so these tests focus on model
selection, the guards that forbid re-quantizing or silently mis-configuring them, and the
single `ModelConfig.get_pipe` path shared by the local CLI and the Ray worker.
"""

from __future__ import annotations

import inspect
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from diffusers import DiffusionPipeline, ModelMixin, ModularPipeline
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import nn

from cache_dit.cli import generate, ray
from cache_dit.cli.registers import ModelAdapter, ModelConfig, ModelRegistry, TaskType
from cache_dit.cli.utils import get_args, maybe_postprocess_args
from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.serialization import (
  bind_quantized_pipeline_components,
  save_quantized_pipeline,
)

SOURCE_MODEL = "unit-test/quantized-source"
MODEL_NAME = "unit_test_quantized_model"


class TinyTransformer(ModelMixin, ConfigMixin):

  @register_to_config
  def __init__(self, dim: int = 64) -> None:
    super().__init__()
    self.proj_in = nn.Linear(dim, dim, dtype=torch.bfloat16)
    self.proj_out = nn.Linear(dim, dim, dtype=torch.bfloat16)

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


class StubModularPipeline(ModularPipeline):
  """Modular pipeline stub recording component injection before normal loading."""

  calls: list[str] = []

  def __init__(self) -> None:
    self.updated_components = {}
    self.load_kwargs = None
    self._component_specs = {
      "transformer":
      ComponentSpec(name="transformer",
                    type_hint=TinyTransformer,
                    subfolder="transformer",
                    pretrained_model_name_or_path="org/source",
                    default_creation_method="from_pretrained"),
      "vae":
      ComponentSpec(name="vae",
                    type_hint=TinyVAE,
                    subfolder="vae",
                    pretrained_model_name_or_path="org/source",
                    default_creation_method="from_pretrained"),
    }

  @classmethod
  def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
    StubModularPipeline.calls.append(pretrained_model_name_or_path)
    return cls()

  def update_components(self, **kwargs):
    self.updated_components.update(kwargs)

  def load_components(self, **kwargs):
    self.load_kwargs = kwargs


class RecordingAdapter:
  """Adapter stub recording why the CLI reached it."""

  instances: list["RecordingAdapter"] = []

  def __init__(self, args) -> None:
    self.args = args
    self.ran = False
    RecordingAdapter.instances.append(self)

  def run(self) -> None:
    self.ran = True


class StubPipeline:
  """Pipeline class capturing the kwargs `ModelConfig.get_pipe` passes to diffusers."""

  calls: list[dict] = []

  @classmethod
  def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
    cls.calls.append({"path": pretrained_model_name_or_path, "kwargs": kwargs})
    return SimpleNamespace(**kwargs)


@pytest.fixture(autouse=True)
def _clear_recorders():
  RecordingAdapter.instances.clear()
  StubPipeline.calls.clear()
  StubModularPipeline.calls.clear()
  yield
  RecordingAdapter.instances.clear()
  StubPipeline.calls.clear()
  StubModularPipeline.calls.clear()


@pytest.fixture()
def registered_model():
  """Register a model whose default checkpoint is the manifest's `source_model`."""

  ModelRegistry.register(MODEL_NAME, SOURCE_MODEL, task=TaskType.T2I,
                         path_slot="model_path")(lambda args, **kwargs: RecordingAdapter(args))
  try:
    yield MODEL_NAME
  finally:
    ModelRegistry.unregister(MODEL_NAME)


@pytest.fixture()
def quantized_pipeline(tmp_path: Path) -> Path:
  """Real quantized pipeline save whose directory name says nothing about the model."""

  if not torch.cuda.is_available():
    pytest.skip("cache-dit TorchAO quantization requires CUDA")
  pipe = TinyPipeline(transformer=TinyTransformer(), vae=TinyVAE(), sample_sigmas=[1.0, 0.5, 0.0])
  source = tmp_path / "source"
  pipe.save_pretrained(str(source))
  config = QuantizeConfig(backend="TORCHAO",
                          quant_type="float8_weight_only",
                          regional_quantize=False)
  pipe.transformer = quantize(pipe.transformer, config)
  save_dir = tmp_path / "renamed-export-0001"
  shutil.copytree(source, save_dir)
  save_quantized_pipeline(pipe,
                          save_dir, {"transformer": config},
                          source_model=SOURCE_MODEL,
                          source_dir=source)
  return save_dir


def _manifest_dir(
  root: Path,
  serialization: str,
  *,
  component_name: str = "transformer",
  fused_adapters: dict[str, str] | None = None,
) -> Path:
  """Hand-written pipeline manifest for the pure argument-resolution cases."""

  path = root / f"checkpoint-{serialization}"
  path.mkdir(parents=True, exist_ok=True)
  manifest = {
    "format": "cache_dit_quantized_pipeline",
    "version": 1,
    "pipeline_class": "test:TinyPipeline",
    "source_model": SOURCE_MODEL,
    "components": {
      component_name: {
        "class": "test:TinyTransformer",
        "config": f"cache_dit_quant/{component_name}/config.json",
        "manifest": f"cache_dit_quant/{component_name}/component_manifest.json",
        "serialization": serialization,
      }
    },
  }
  if fused_adapters is not None:
    manifest["fused_adapters"] = fused_adapters
  (path / "quant_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  return path


def _postprocess(argv: list[str]):
  return maybe_postprocess_args(get_args(parse=False).parse_args(argv))


def _cli_args(**overrides) -> SimpleNamespace:
  base = {
    "model_path": None,
    "device_map_balance": False,
    "quantize": False,
    "quantize_type": None,
    "parallel_text_encoder": False,
    "quantized_svdq_overrides": None,
  }
  base.update(overrides)
  return SimpleNamespace(**base)


def test_selector_uses_the_manifest_source_model(tmp_path: Path, registered_model,
                                                 quantized_pipeline: Path) -> None:
  """An arbitrarily renamed checkpoint still maps to its registered model."""

  assert quantized_pipeline.name == "renamed-export-0001"
  parser = get_args(parse=False)
  generate.add_selector_args(parser)
  args = generate.resolve_selector(parser, parser.parse_args([str(quantized_pipeline)]))

  assert args.model == registered_model
  assert args.model_path == str(quantized_pipeline)
  assert args.task == "generate"


def test_selector_rejects_a_checkpoint_without_manifest(tmp_path: Path) -> None:
  """Without a manifest nothing identifies the model, so the selector fails."""

  unknown = tmp_path / "not-a-model"
  unknown.mkdir()
  parser = get_args(parse=False)
  generate.add_selector_args(parser)
  with pytest.raises(SystemExit):
    generate.resolve_selector(parser, parser.parse_args([str(unknown)]))


def test_quantized_checkpoint_rejects_second_quantization(tmp_path: Path) -> None:
  """A pre-quantized checkpoint must never be quantized again from the CLI."""

  checkpoint = _manifest_dir(tmp_path, "torchao")
  with pytest.raises(ValueError, match="cannot be applied again"):
    _postprocess(["--model-path", str(checkpoint), "--quantize-config", "float8_per_row"])


def test_svdq_params_require_an_svdq_component(tmp_path: Path) -> None:
  """--svdq-params on a checkpoint without SVDQ weights is rejected."""

  checkpoint = _manifest_dir(tmp_path, "torchao")
  with pytest.raises(ValueError, match="requires a checkpoint containing an SVDQ component"):
    _postprocess(["--model-path", str(checkpoint), "--svdq-params", "runtime_kernel=cute"])


@pytest.mark.parametrize(
  "params",
  ["smooth_strategy=weight", "quantize_device=cpu", "fused_mlp=true"],
)
def test_svdq_overrides_reject_non_runtime_options(tmp_path: Path, params: str) -> None:
  """Only runtime_kernel and lora_layout may override a serialized SVDQ checkpoint."""

  checkpoint = _manifest_dir(tmp_path, "svdq")
  with pytest.raises(ValueError, match="Only runtime_kernel and lora_layout may override"):
    _postprocess(["--model-path", str(checkpoint), "--svdq-params", params])


def test_svdq_runtime_override_is_accepted(tmp_path: Path) -> None:
  """A runtime-only override is forwarded to the loader and quantization stays off."""

  checkpoint = _manifest_dir(tmp_path, "svdq")
  args = _postprocess([
    "--model-path",
    str(checkpoint), "--svdq-params", "runtime_kernel=native,lora_layout=row_major"
  ])
  assert args.quantized_pipeline_manifest is not None
  assert args.quantized_svdq_overrides == {
    "runtime_kernel": "native",
    "lora_layout": "row_major",
  }
  assert args.quantize is False
  assert args.quantize_type is None
  assert args.quantize_fields == {}
  assert args.svdq_kwargs is None


@pytest.mark.parametrize("serialization", ["native_fp8", "native_fp4"])
def test_native_checkpoint_allows_tensor_parallel(tmp_path: Path, serialization: str) -> None:
  """Native FP8/FP4 checkpoints are densified and re-quantized per TP shard."""

  checkpoint = _manifest_dir(tmp_path, serialization)
  args = _postprocess(["--model-path", str(checkpoint), "--parallel-params", "tp=2"])
  assert args.quantize is False
  assert args.quantized_pipeline_manifest is not None


def test_svdq_offload_requires_svdq_component(tmp_path: Path) -> None:
  """Layerwise SVDQ offload only applies to a checkpoint that has SVDQ layers."""

  torchao_checkpoint = _manifest_dir(tmp_path, "torchao")
  with pytest.raises(ValueError, match="requires an SVDQ checkpoint"):
    _postprocess(["--model-path", str(torchao_checkpoint), "--offload-params", "type=svdq"])

  svdq_checkpoint = _manifest_dir(tmp_path, "svdq")
  args = _postprocess(["--model-path", str(svdq_checkpoint), "--offload-params", "type=svdq"])
  assert args.module_layerwise_cpu_offload is True


def test_model_config_get_pipe_restores_quantized_components(quantized_pipeline: Path) -> None:
  """The CLI restores the quantized component and hands it to `from_pretrained`."""

  config = ModelConfig(task_type=TaskType.T2I,
                       model_name_or_path="unused",
                       pipeline_class=StubPipeline)
  config.get_pipe(_cli_args(model_path=str(quantized_pipeline)))

  assert len(StubPipeline.calls) == 1
  call = StubPipeline.calls[0]
  assert call["path"] == str(quantized_pipeline)
  transformer = call["kwargs"]["transformer"]
  assert isinstance(transformer, TinyTransformer)
  assert transformer._quantize_type == "float8_weight_only"
  assert type(transformer.proj_in.weight).__name__ == "Float8Tensor"
  assert call["kwargs"]["torch_dtype"] is torch.bfloat16
  assert call["kwargs"]["local_files_only"] is True


def test_relocated_checkpoint_loads_offline_without_source(quantized_pipeline: Path,
                                                           monkeypatch) -> None:
  moved = quantized_pipeline.parent / "relocated"
  shutil.move(str(quantized_pipeline), str(moved))
  shutil.rmtree(quantized_pipeline.parent / "source")
  empty_cache = quantized_pipeline.parent / "empty-hf-cache"
  empty_cache.mkdir()
  monkeypatch.setenv("HF_HOME", str(empty_cache))
  monkeypatch.setenv("HF_HUB_OFFLINE", "1")
  monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

  config = ModelConfig(task_type=TaskType.T2I,
                       model_name_or_path="unused",
                       pipeline_class=TinyPipeline)
  pipe = config.get_pipe(_cli_args(model_path=str(moved)))
  assert pipe.transformer._quantize_type == "float8_weight_only"
  assert isinstance(pipe.vae, TinyVAE)


def test_modular_binding_only_rewrites_local_component_specs(tmp_path: Path) -> None:
  root = tmp_path / "checkpoint"
  (root / "vae").mkdir(parents=True)
  local = ComponentSpec(name="vae",
                        type_hint=TinyVAE,
                        subfolder="vae",
                        pretrained_model_name_or_path="/old/source",
                        revision="main",
                        default_creation_method="from_pretrained")
  external = ComponentSpec(name="text_encoder",
                           type_hint=TinyVAE,
                           subfolder="vae",
                           pretrained_model_name_or_path="org/external",
                           revision="main",
                           default_creation_method="from_pretrained")
  pipe = SimpleNamespace(_component_specs={"vae": local, "text_encoder": external})

  assert bind_quantized_pipeline_components(pipe, root, ["vae"]) == ["vae"]
  assert local.pretrained_model_name_or_path == str(root)
  assert local.revision is None
  assert local.subfolder == "vae"
  assert external.pretrained_model_name_or_path == "org/external"
  assert external.revision == "main"


def test_modular_get_pipe_injects_quantized_components_before_load(
    quantized_pipeline: Path) -> None:
  """Modular loaders receive restored objects before loading the remaining workflow components."""

  config = ModelConfig(
    task_type=TaskType.T2VA,
    model_name_or_path="unused",
    pipeline_class=StubModularPipeline,
    modular_workflow="t2va",
    modular_component_dtypes={
      "transformer": torch.bfloat16,
      "default": torch.float32
    },
  )
  pipe = config.get_pipe(_cli_args(model_path=str(quantized_pipeline)))

  transformer = pipe.updated_components["transformer"]
  assert isinstance(transformer, TinyTransformer)
  assert transformer._quantize_type == "float8_weight_only"
  assert pipe.load_kwargs == {
    "workflow": "t2va",
    "dtype": {
      "transformer": torch.bfloat16,
      "default": torch.float32
    },
    "local_files_only": {
      "transformer": True,
      "vae": True,
    },
  }


@pytest.mark.parametrize("invalid_option", ["device_map", "lora"])
def test_modular_get_pipe_rejects_invalid_prequantized_options(tmp_path: Path,
                                                               quantized_pipeline: Path,
                                                               invalid_option: str) -> None:
  """Modular pipelines share the same LoRA and balanced-device-map guards."""
  lora_kwargs = {}
  if invalid_option == "lora":
    lora_dir = tmp_path / "lora"
    lora_dir.mkdir()
    (lora_dir / "adapter.safetensors").write_bytes(b"")
    lora_kwargs = {
      "lora_weights_path": str(lora_dir),
      "lora_weights_name": "adapter.safetensors",
    }
  config = ModelConfig(task_type=TaskType.T2VA,
                       model_name_or_path="unused",
                       pipeline_class=StubModularPipeline,
                       modular_workflow="t2va",
                       **lora_kwargs)
  match = ("LoRA fusion into a pre-quantized checkpoint"
           if invalid_option == "lora" else "device_map=balanced is not supported")
  with pytest.raises(ValueError, match=match):
    config.get_pipe(
      _cli_args(model_path=str(quantized_pipeline),
                device_map_balance=invalid_option == "device_map"))


def test_model_config_get_pipe_rejects_device_map_balance(quantized_pipeline: Path) -> None:
  """Balanced device maps cannot be applied to pre-quantized components."""

  config = ModelConfig(task_type=TaskType.T2I,
                       model_name_or_path="unused",
                       pipeline_class=StubPipeline)
  with pytest.raises(ValueError, match="device_map=balanced is not supported"):
    config.get_pipe(_cli_args(model_path=str(quantized_pipeline), device_map_balance=True))
  assert StubPipeline.calls == []


def test_model_config_get_pipe_rejects_custom_quantized_component(quantized_pipeline: Path) -> None:
  """A custom float component must not silently replace the restored quantized object."""
  config = ModelConfig(task_type=TaskType.T2I,
                       model_name_or_path="unused",
                       pipeline_class=StubPipeline,
                       transformer=TinyTransformer())
  with pytest.raises(ValueError, match="Custom component overrides cannot replace"):
    config.get_pipe(_cli_args(model_path=str(quantized_pipeline)))
  assert StubPipeline.calls == []


def test_model_config_get_pipe_rejects_lora_fusion(tmp_path: Path,
                                                   quantized_pipeline: Path) -> None:
  """LoRA must be fused before conversion, so a quantized checkpoint refuses it."""

  lora_dir = tmp_path / "lora"
  lora_dir.mkdir()
  (lora_dir / "adapter.safetensors").write_bytes(b"")
  config = ModelConfig(task_type=TaskType.T2I,
                       model_name_or_path="unused",
                       pipeline_class=StubPipeline,
                       lora_weights_path=str(lora_dir),
                       lora_weights_name="adapter.safetensors")
  assert config.has_lora is True
  with pytest.raises(ValueError, match="LoRA fusion into a pre-quantized checkpoint"):
    config.get_pipe(_cli_args(model_path=str(quantized_pipeline)))
  assert StubPipeline.calls == []


def test_generate_entrypoint_resolves_quantized_checkpoint(monkeypatch, registered_model,
                                                           quantized_pipeline: Path) -> None:
  """`cache_dit.generate <checkpoint>` reaches the registered model adapter."""

  monkeypatch.setattr(sys, "argv", ["cache-dit-generate", str(quantized_pipeline)])
  generate.entrypoint()

  assert len(RecordingAdapter.instances) == 1
  adapter = RecordingAdapter.instances[0]
  assert adapter.ran is True
  assert adapter.args.model == registered_model
  assert adapter.args.model_path == str(quantized_pipeline)


def test_ray_worker_reuses_the_generate_entrypoint(monkeypatch, registered_model,
                                                   quantized_pipeline: Path) -> None:
  """A Ray rank runs the very same entrypoint, so it resolves the checkpoint identically."""

  monkeypatch.delenv("CACHE_DIT_LAUNCH_CWD", raising=False)
  monkeypatch.setattr(sys, "argv", ["unused"])

  ray._run_rank_in_process(0, [str(quantized_pipeline)])

  assert sys.argv == ["cache_dit.generate", str(quantized_pipeline)]
  assert len(RecordingAdapter.instances) == 1
  adapter = RecordingAdapter.instances[0]
  assert adapter.ran is True
  assert adapter.args.model == registered_model
  assert adapter.args.model_path == str(quantized_pipeline)


def test_model_adapter_setup_uses_model_config_get_pipe() -> None:
  """Every adapter builds its pipeline through the single quantized-aware loader."""

  source = inspect.getsource(ModelAdapter.setup)
  assert "self.init_config.get_pipe(self.args)" in source


def test_qwen_turbo_cache_config_honors_explicit_threshold() -> None:
  """The quantized workflow example keeps an explicit rdt instead of the tuned default."""

  from cache_dit.cli.models.qwen_image_21 import _qwen_image_21_cache_config

  args = _postprocess(["--cache-config", "DBCache,rdt=0.12,ws=3"])
  config = _qwen_image_21_cache_config(args, 8, separate_cfg=False, distilled=True)
  assert config.residual_diff_threshold == 0.12
  assert config.max_warmup_steps == 3

  default_config = _qwen_image_21_cache_config(_postprocess(["--cache-config", "DBCache"]),
                                               8,
                                               separate_cfg=False,
                                               distilled=True)
  assert default_config.residual_diff_threshold == 0.24
  assert default_config.max_warmup_steps == 2


class _FakeTunerLayer(BaseTunerLayer, nn.Module):

  def __init__(self) -> None:
    nn.Module.__init__(self)


class LoraModularPipeline(StubModularPipeline):
  """`StubModularPipeline` subclass tracking LoRA load/fuse/unload with PEFT tuner layers."""

  trunk_name: str | None = "transformer"
  attach_lora: bool = True
  leave_tuner_layer: bool = False

  def __init__(self) -> None:
    super().__init__()
    self.events: list[tuple] = []
    self.text_encoder = SimpleNamespace(lm_head=object())

  def load_components(self, **kwargs):
    super().load_components(**kwargs)
    self.events.append(("load_components", kwargs))
    if self.trunk_name is not None:
      setattr(self, self.trunk_name, TinyTransformer())

  def load_lora_weights(self, path, **kwargs):
    self.events.append(("load_lora_weights", path, kwargs))
    if self.attach_lora:
      getattr(self, self.trunk_name).tuner = _FakeTunerLayer()

  def fuse_lora(self, **kwargs):
    self.events.append(("fuse_lora", kwargs))

  def unload_lora_weights(self):
    self.events.append(("unload_lora_weights", ))
    if not self.leave_tuner_layer:
      delattr(getattr(self, self.trunk_name), "tuner")


def _modular_lora_config(pipe_cls=LoraModularPipeline, **overrides) -> ModelConfig:
  kwargs = {
    "task_type": TaskType.T2VA,
    "model_name_or_path": "org/source",
    "pipeline_class": pipe_cls,
    "modular_workflow": "fl2va",
    "lora_weights_path": "/tmp/lora-weights",
    "lora_weights_name": "fl2va/adapter.safetensors",
  }
  kwargs.update(overrides)
  return ModelConfig(**kwargs)


@pytest.mark.parametrize(
  "trunk_name, workflow, lora_name",
  [
    ("transformer", "fl2va", "fl2va/adapter.safetensors"),
    ("transformer_ref", "ref2va", None),
  ],
)
def test_modular_get_pipe_fuses_and_unloads_lora_before_post_init(monkeypatch, trunk_name: str,
                                                                  workflow: str,
                                                                  lora_name: str | None) -> None:
  """Modular pipelines fuse and unload LoRA in fp32 and clear PEFT layers before post_init."""
  monkeypatch.setattr(LoraModularPipeline, "trunk_name", trunk_name)
  config = _modular_lora_config(
    modular_workflow=workflow,
    lora_weights_name=lora_name,
    post_init_hook=lambda pipe: pipe.events.append(("post_init_hook", )),
  )
  pipe = config.get_pipe(_cli_args())

  expected_load_kwargs = {"weight_name": lora_name} if lora_name is not None else {}
  assert [event[0] for event in pipe.events] == [
    "load_components",
    "load_lora_weights",
    "fuse_lora",
    "unload_lora_weights",
    "post_init_hook",
  ]
  assert pipe.events[1] == ("load_lora_weights", "/tmp/lora-weights", expected_load_kwargs)
  assert pipe.events[2] == ("fuse_lora", {"components": [trunk_name], "safe_fusing": True})
  assert not any(isinstance(m, BaseTunerLayer) for m in getattr(pipe, trunk_name).modules())


def test_modular_get_pipe_disable_fuse_lora_keeps_tuner_layers() -> None:
  """--disable-fuse-lora keeps the attached PEFT layers unfused on modular pipelines."""
  pipe = _modular_lora_config().get_pipe(_cli_args(disable_fuse_lora=True))

  assert [event[0] for event in pipe.events] == ["load_components", "load_lora_weights"]
  assert any(isinstance(m, BaseTunerLayer) for m in pipe.transformer.modules())


@pytest.mark.parametrize(
  "pipe_cls, patch_attr, patch_value, exc_type, match",
  [
    (StubModularPipeline, None, None, ValueError, "does not support loading LoRA"),
    (LoraModularPipeline, "trunk_name", None, ValueError, "no active transformer"),
    (LoraModularPipeline, "attach_lora", False, RuntimeError, "did not land"),
    (LoraModularPipeline, "leave_tuner_layer", True, RuntimeError, "left PEFT layers behind"),
  ],
)
def test_modular_get_pipe_lora_guards(monkeypatch, pipe_cls, patch_attr, patch_value, exc_type,
                                      match) -> None:
  """Modular LoRA loading rejects unsupported pipes, missing trunks, and failed fuse/unload."""
  if patch_attr is not None:
    monkeypatch.setattr(pipe_cls, patch_attr, patch_value)
  with pytest.raises(exc_type, match=match):
    _modular_lora_config(pipe_cls).get_pipe(_cli_args())


@pytest.mark.parametrize(
  "component_name, workflow, adapter_name",
  [
    ("transformer", "fl2va", "fl2va/adapter.safetensors"),
    ("transformer_ref", "ref2va", "ref2va/adapter.safetensors"),
  ],
)
def test_modular_get_pipe_skips_lora_when_manifest_records_fused_adapter(
    tmp_path: Path, monkeypatch, component_name: str, workflow: str, adapter_name: str) -> None:
  """Pre-quantized checkpoints with matching fused_adapters skip LoRA fusion and run post_init."""
  from cache_dit.cli.models.pika_h3_flex import _pika_h3_flex_drop_lm_head
  from cache_dit.quantization import serialization

  checkpoint = _manifest_dir(
    tmp_path,
    "torchao",
    component_name=component_name,
    fused_adapters={component_name: adapter_name},
  )
  monkeypatch.setattr(
    serialization,
    "load_quantized_pipeline_components",
    lambda *args, **kwargs: {component_name: TinyTransformer()},
  )
  config = _modular_lora_config(
    model_name_or_path=str(checkpoint),
    modular_workflow=workflow,
    lora_weights_path=str(checkpoint),
    lora_weights_name=adapter_name,
    post_init_hook=_pika_h3_flex_drop_lm_head,
  )
  pipe = config.get_pipe(_cli_args(model_path=str(checkpoint)))
  assert [event[0] for event in pipe.events] == ["load_components"]
  assert pipe.text_encoder.lm_head is None

  non_modular = ModelConfig(
    task_type=TaskType.T2I,
    model_name_or_path=str(checkpoint),
    pipeline_class=StubPipeline,
    lora_weights_path=str(checkpoint),
    lora_weights_name=adapter_name,
  )
  non_modular.get_pipe(_cli_args(model_path=str(checkpoint)))
  assert len(StubPipeline.calls) == 1


@pytest.mark.parametrize(
  "fused_adapters, has_contract_lora, lora_weights_name, cli_lora_path",
  [
    (None, True, "fl2va/adapter.safetensors", None),
    ({
      "transformer": "other/adapter.safetensors"
    }, True, "fl2va/adapter.safetensors", None),
    ({
      "transformer_ref": "fl2va/adapter.safetensors"
    }, True, "fl2va/adapter.safetensors", None),
    ({}, True, None, None),
    ({
      "transformer": "fl2va/adapter.safetensors"
    }, True, "fl2va/adapter.safetensors", "/tmp/extra.safetensors"),
    ({
      "transformer": "fl2va/adapter.safetensors"
    }, False, None, "/tmp/extra.safetensors"),
  ],
)
def test_modular_get_pipe_rejects_unfused_or_cli_lora_on_quantized_checkpoint(
    tmp_path: Path, fused_adapters: dict[str, str] | None, has_contract_lora: bool,
    lora_weights_name: str | None, cli_lora_path: str | None) -> None:
  """Quantized checkpoints fail fast on missing/mismatched fused_adapters or any --lora-path."""
  checkpoint = _manifest_dir(tmp_path, "torchao", fused_adapters=fused_adapters)
  config = _modular_lora_config(
    StubModularPipeline,
    model_name_or_path=str(checkpoint),
    lora_weights_path=str(checkpoint) if has_contract_lora else None,
    lora_weights_name=lora_weights_name,
  )
  with pytest.raises(ValueError, match="LoRA fusion into a pre-quantized checkpoint"):
    config.get_pipe(_cli_args(model_path=str(checkpoint), lora_path=cli_lora_path))
  assert StubModularPipeline.calls == []


@pytest.mark.parametrize("model_name", ["minimax_h3", "minimax_h3_fl2va", "minimax_h3_ref2va"])
def test_minimax_h3_models_forward_lora_path(model_name: str) -> None:
  """All MiniMax-H3 workflows forward --lora-path into ModelConfig.lora_weights_path."""
  base_argv = [
    "--image-path", "unused", "--last-image-path", "unused", "--reference-image-path", "unused"
  ]

  without_lora = ModelRegistry.get_model(_postprocess(base_argv), model_name)
  assert without_lora.init_config.lora_weights_path is None
  assert without_lora.init_config.has_lora is False

  with_lora = ModelRegistry.get_model(
    _postprocess([*base_argv, "--lora-path", "/tmp/turbo.safetensors"]),
    model_name,
  )
  assert with_lora.init_config.lora_weights_path == "/tmp/turbo.safetensors"
  assert with_lora.init_config.lora_weights_name is None
  assert with_lora.init_config.has_lora is True
