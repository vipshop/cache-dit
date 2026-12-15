"""Verify that offline generation actually selects the single-NPU Ray executor."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from cache_dit.cli import generate, optimize, ray
from cache_dit.quantization.backend import QuantizeBackend


@pytest.mark.parametrize("model_name", ["flux", "flux2_klein_4b_edit"])
@pytest.mark.parametrize("quantize", [False, True], ids=["bf16", "w8a8"])
def test_generate_routes_npu_to_ray_pipeline(monkeypatch, quantize, model_name):
  """Exercise the real CLI and optimization dispatch up to the Ray wrapper."""
  quantize_flags = ["--quantize-config", "w8a8_npu"] if quantize else []
  monkeypatch.setattr(sys, "argv",
                      ["cache-dit-generate", model_name, "--ray-device", "npu", *quantize_flags])
  monkeypatch.setattr(ray, "maybe_launch_parallel", Mock(side_effect=AssertionError))
  enable_cache = Mock()
  monkeypatch.setattr(optimize, "enable_cache", enable_cache)
  model = Mock()
  model.init_config.torch_dtype = torch.bfloat16

  def get_model(args, name):
    assert name == model_name
    assert args.executor == "ray" and not args.init_distributed
    model.run.side_effect = lambda: optimize.maybe_apply_optimization(args, SimpleNamespace())
    return model

  monkeypatch.setattr(generate.ModelRegistry, "get_model", get_model)
  generate.entrypoint()

  model.run.assert_called_once_with()
  config = enable_cache.call_args.kwargs["parallelism_config"]
  assert config.use_ray and config.ray_allow_single_worker
  assert config.ray_worker_options == {"resources": {"NPU": 1}}
  assert config.ray_transfer_backend == "auto" and callable(config.ray_transfer_fn)
  quantize_config = enable_cache.call_args.kwargs["quantize_config"]
  if quantize:
    assert quantize_config.backend == QuantizeBackend.MINDIESD
    assert quantize_config.quant_type == "w8a8_npu"
  else:
    assert quantize_config is None


@pytest.mark.parametrize(("flags", "message"), [
  (["--launcher", "local"], "cannot use --launcher local"),
  (["--repeat", "0"], "at least one inference call"),
  (["--warmup", "0"], "at least one warmup call"),
  (["--parallel-config", "ulysses=2"], "requires one worker"),
  (["--quantize-config", "float8_per_row"], "only supports online w8a8_npu"),
])
def test_generate_rejects_incompatible_npu_options(monkeypatch, flags, message):
  """Reject incompatible settings before constructing a model or starting Ray."""
  monkeypatch.setattr(sys, "argv", ["cache-dit-generate", "flux", "--ray-device", "npu", *flags])
  get_model = Mock()
  monkeypatch.setattr(generate.ModelRegistry, "get_model", get_model)
  with pytest.raises(ValueError, match=message):
    generate.entrypoint()
  get_model.assert_not_called()


def test_generate_closes_ray_after_inference_failure(monkeypatch):
  """Release the pipeline and preserve the original inference error."""
  monkeypatch.setattr(sys, "argv", ["cache-dit-generate", "flux", "--ray-device", "npu"])
  model = Mock()
  model.init_config.torch_dtype = torch.bfloat16
  model.run.side_effect = RuntimeError("inference failed")
  monkeypatch.setattr(generate.ModelRegistry, "get_model", Mock(return_value=model))

  with pytest.raises(RuntimeError, match="inference failed"):
    generate.entrypoint()
  model.close.assert_called_once_with()


def test_generate_rejects_external_multi_process_launch(monkeypatch):
  """Avoid starting one independent Ray pipeline per torchrun process."""
  monkeypatch.setenv("WORLD_SIZE", "2")
  monkeypatch.setattr(sys, "argv", ["cache-dit-generate", "flux", "--ray-device", "npu"])
  get_model = Mock()
  monkeypatch.setattr(generate.ModelRegistry, "get_model", get_model)
  with pytest.raises(ValueError, match="requires one worker"):
    generate.entrypoint()
  get_model.assert_not_called()


def test_generate_default_keeps_existing_launcher(monkeypatch):
  """With no NPU opt-in, generation still uses its existing launch and model path."""
  monkeypatch.setattr(sys, "argv", ["cache-dit-generate", "flux"])
  launcher = Mock(return_value=False)
  model = Mock()
  get_model = Mock(return_value=model)
  monkeypatch.setattr(ray, "maybe_launch_parallel", launcher)
  monkeypatch.setattr(generate.ModelRegistry, "get_model", get_model)

  generate.entrypoint()

  launcher.assert_called_once()
  args, name = get_model.call_args.args
  assert args.ray_device == "cuda" and not hasattr(args, "executor") and name == "flux"
  model.run.assert_called_once_with()
