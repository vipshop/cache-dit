"""Check the Ascend serving entry point without starting Ray or uvicorn."""

import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from cache_dit.cli import optimize
from cache_dit.cli.registers import TaskType
from cache_dit.cli.serve import cli
from cache_dit.quantization.backend import QuantizeBackend


@pytest.fixture
def serve_startup(monkeypatch):
  """Use a fake model to check startup ordering and cleanup."""
  uvicorn = pytest.importorskip("uvicorn")
  args = Namespace(
    task=None,
    model="flux",
    executor="ray",
    ray_device="npu",
    parallel_type=None,
    quantize_fields={},
    quantized_pipeline_manifest=None,
    warmup=1,
    ray_transfer_backend="auto",
    host="127.0.0.1",
    port=8000,
  )
  model = Mock()
  model.init_config.torch_dtype = torch.bfloat16
  task = Mock(return_value=TaskType.T2I)
  get_model = Mock(return_value=model)
  create_app = Mock()
  run = Mock()
  lifecycle = Mock()
  lifecycle.attach_mock(model.setup, "setup")
  lifecycle.attach_mock(model.warmup, "warmup")
  lifecycle.attach_mock(create_app, "create_app")
  lifecycle.attach_mock(run, "run")
  monkeypatch.setattr(cli, "get_serve_args", lambda: args)
  monkeypatch.setattr(cli.ModelRegistry, "get_task", task)
  monkeypatch.setattr(cli.ModelRegistry, "get_model", get_model)
  monkeypatch.setattr(cli, "few_shot_ready", lambda pipe: True)
  monkeypatch.setattr("cache_dit.cli.serve.app.create_app", create_app)
  monkeypatch.setattr(uvicorn, "run", run)
  return SimpleNamespace(args=args,
                         model=model,
                         task=task,
                         get_model=get_model,
                         lifecycle=lifecycle,
                         run=run)


@pytest.mark.parametrize("quantize", [False, True], ids=["bf16", "w8a8"])
def test_ray_device_option_reaches_pipeline_configuration(monkeypatch, quantize):
  """Translate the serving switch to the Ray scheduler's resource name."""
  quantize_flags = ["--quantize-config", "w8a8_npu,backend=mindiesd"] if quantize else []
  monkeypatch.setattr(sys, "argv",
                      ["cache-dit-serve", "flux", "--ray-device", "npu", *quantize_flags])
  enable_cache = Mock()
  monkeypatch.setattr(optimize, "enable_cache", enable_cache)

  optimize.maybe_apply_optimization(cli.get_serve_args(), SimpleNamespace())

  config = enable_cache.call_args.kwargs["parallelism_config"]
  assert config.ray_worker_options == {"resources": {"NPU": 1}}
  quantize_config = enable_cache.call_args.kwargs["quantize_config"]
  if quantize:
    assert quantize_config.backend == QuantizeBackend.MINDIESD
    assert quantize_config.quant_type == "w8a8_npu"
  else:
    assert quantize_config is None


def test_w8a8_requires_the_default_ray_transfer(serve_startup):
  """Keep W8A8 on the worker-side pipeline factory."""
  serve_startup.args.quantize_fields = {"backend": "mindiesd"}
  serve_startup.args.ray_transfer_backend = "object_store"
  with pytest.raises(ValueError, match="requires --ray-transfer-backend auto"):
    cli.entrypoint()
  serve_startup.get_model.assert_not_called()
  serve_startup.run.assert_not_called()


def test_serve_defaults_to_cuda_with_the_shared_parser(monkeypatch):
  """Keep the existing GPU executor when no accelerator is supplied."""
  monkeypatch.setattr(sys, "argv", ["cache-dit-serve", "flux"])
  args = cli.get_serve_args()
  assert args.executor == "ray" and args.ray_device == "cuda"


@pytest.mark.parametrize(("name", "task"), [("flux", TaskType.T2I),
                                            ("flux2_klein_4b_edit", TaskType.IE2I)])
@pytest.mark.parametrize("quantize_fields", [{}, {"backend": "mindiesd"}], ids=["bf16", "w8a8"])
def test_npu_http_listens_after_setup_and_warmup(serve_startup, quantize_fields, name, task):
  """Complete startup work before opening the HTTP listener."""
  serve_startup.args.model = name
  serve_startup.task.return_value = task
  serve_startup.args.quantize_fields = quantize_fields
  cli.entrypoint()
  assert [call[0] for call in serve_startup.lifecycle.mock_calls
          ] == ["setup", "warmup", "create_app", "run"]


def test_npu_http_rejects_other_edit_models(serve_startup):
  serve_startup.args.model = "flux2_klein_9b_edit"
  serve_startup.task.return_value = TaskType.IE2I
  with pytest.raises(ValueError, match="flux2_klein_4b_edit"):
    cli.entrypoint()
  serve_startup.get_model.assert_not_called()


@pytest.mark.parametrize("step", ["setup", "warmup"])
def test_npu_http_startup_failure_closes_the_model(serve_startup, step):
  """Release loaded workers and keep the port closed on startup failure."""
  getattr(serve_startup.model, step).side_effect = RuntimeError("startup failure")
  with pytest.raises(RuntimeError, match="startup failure"):
    cli.entrypoint()
  serve_startup.model.close.assert_called_once_with()
  serve_startup.run.assert_not_called()


@pytest.mark.parametrize(
  ("task", "parallel_type", "warmup", "message"),
  [
    (TaskType.T2V, None, 1, "requires a text-to-image model"),
    (TaskType.T2I, "ulysses", 1, "one worker"),
    (TaskType.T2I, None, 0, "requires at least one warmup call"),
  ],
)
def test_npu_http_rejects_unsupported_configuration(serve_startup, task, parallel_type, warmup,
                                                    message):
  """Reject unsupported startup options before loading the model."""
  serve_startup.task.return_value = task
  serve_startup.args.parallel_type = parallel_type
  serve_startup.args.warmup = warmup
  with pytest.raises(ValueError, match=message):
    cli.entrypoint()
  serve_startup.get_model.assert_not_called()
  serve_startup.run.assert_not_called()


def test_npu_http_rejects_non_bf16_model(serve_startup):
  """Enforce the supported precision before loading model weights."""
  serve_startup.model.init_config.torch_dtype = torch.float16
  with pytest.raises(ValueError, match="requires a BF16 model"):
    cli.entrypoint()
  serve_startup.model.setup.assert_not_called()


@pytest.mark.parametrize(("field", "value"), [
  ("quantize_fields", {
    "text_encoder": "int8_weight_only"
  }),
  ("quantize_fields", {
    "quant_type": "float8_per_row"
  }),
  ("quantized_pipeline_manifest", object()),
])
def test_npu_http_rejects_quantized_weights(serve_startup, field, value):
  """Reject CLI quantization and quantized checkpoints before creating the model."""
  setattr(serve_startup.args, field, value)
  with pytest.raises(ValueError, match="only supports online w8a8_npu"):
    cli.entrypoint()
  serve_startup.get_model.assert_not_called()
