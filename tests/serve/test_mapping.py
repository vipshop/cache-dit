from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import pytest

from cache_dit.cli.optimize import _maybe_apply_ray_optimization
from cache_dit.cli.optimize import _validate_ray_flags
from cache_dit.cli.registers import ModelAdapter, ModelInput
from cache_dit.cli.serve import cli as serve_cli
from cache_dit.cli.serve.mapping import RequestMapper
from cache_dit.cli.serve.protocol import ServeError
from cache_dit.cli.utils import get_args, maybe_postprocess_args
from cache_dit.ray.tree import RayGeneratorSpec
from PIL import Image


def test_mapping_clears_demo_media_and_wraps_multiple_images(edit_model):
  mapper = RequestMapper(edit_model, "fake")
  first = Image.new("RGB", (16, 16), "white")
  second = Image.new("RGB", (16, 16), "black")
  kwargs, seed, size = mapper.map(
    {
      "prompt": "new prompt",
      "size": "32x32",
      "seed": 11,
    },
    images=[first, second],
  )
  assert kwargs["prompt"] == "new prompt"
  assert len(kwargs["image"]) == 2
  assert all(image.size == (32, 32) for image in kwargs["image"])
  assert "mask_image" not in kwargs
  assert seed == 11
  assert size == "32x32"


def test_mapping_guidance_falls_back_to_true_cfg(edit_model):
  mapper = RequestMapper(edit_model, "fake")
  mapper.allowed.discard("guidance_scale")
  kwargs, _, _ = mapper.map(
    {
      "prompt": "new prompt",
      "guidance_scale": 2.5,
    },
    images=[Image.new("RGB", (16, 16))],
  )
  assert kwargs["true_cfg_scale"] == 2.5


def test_example_infer_reuses_generator_and_call_pipe():
  model = object.__new__(ModelAdapter)
  model.args = argparse.Namespace(executor="local")
  model.input_kwargs = {"prompt": "x"}
  model.pipe = object()
  model.new_generator = Mock(return_value={"generator": "cpu"})
  model.call_pipe = Mock(return_value="output")
  with patch("cache_dit.cli.registers.maybe_finalize_deferred_svdq_pipe_move") as finalize:
    assert model.infer(seed=7) == "output"
  model.new_generator.assert_called_once_with({"prompt": "x"}, model.args, seed=7)
  model.call_pipe.assert_called_once_with(model.pipe, {"generator": "cpu"})
  finalize.assert_called_once_with(model.pipe)


def _ray_args(**overrides):
  values = {
    "cuda_graph": False,
    "compile_full_graph": False,
    "force_compile_dynamic": False,
    "max_autotune": False,
    "disable_compile_repeated_blocks": False,
    "compile": False,
    "compile_text_encoder": False,
    "compile_controlnet": False,
    "compile_vae": False,
    "compile_dynamic": None,
    "device_map_balance": False,
    "cpu_offload": False,
    "sequential_cpu_offload": False,
    "module_layerwise_cpu_offload": False,
    "adaln_host_residency": False,
    "adaln_online": False,
    "vae_tiling": False,
    "vae_slicing": False,
    "profile": False,
    "track_memory": False,
    "quantize_fields": {},
    "parallel_text_encoder": False,
    "parallel_vae": False,
    "parallel_controlnet": False,
    "parallel_degrees": {
      "ulysses": 1,
      "ring": 1,
      "tp": 1
    },
    "parallel_axes": (),
  }
  values.update(overrides)
  return argparse.Namespace(**values)


def test_new_generator_returns_a_fresh_instance_with_the_same_seed():
  input_data = ModelInput(seed=7, gen_device="cpu")
  first = input_data.new_generator()
  second = input_data.new_generator()
  assert first is not second
  assert first.initial_seed() == second.initial_seed() == 7
  assert first.device.type == second.device.type == "cpu"


def test_ray_generator_defers_default_device_and_preserves_request_seed():
  input_data = ModelInput(seed=7)
  args = argparse.Namespace(executor="ray", generator_device=None, seed=None)
  default = input_data.new_generator(args)
  requested = input_data.new_generator(args, seed_override=11)
  assert default == RayGeneratorSpec(seed=7)
  assert requested == RayGeneratorSpec(seed=11)

  with patch("cache_dit.ray.tree.torch.Generator") as constructor:
    generator = constructor.return_value
    generator.manual_seed.return_value = generator
    assert default.materialize(torch.device("cuda")) is generator
  constructor.assert_called_once_with(torch.device("cuda"))
  generator.manual_seed.assert_called_once_with(7)


def test_ray_generator_keeps_explicit_cpu_device():
  input_data = ModelInput(seed=7)
  args = argparse.Namespace(executor="ray", generator_device="cpu", seed=13)
  generator = input_data.new_generator(args)
  assert generator == RayGeneratorSpec(seed=13, device="cpu")
  materialized = generator.materialize(torch.device("cuda"))
  assert materialized.device.type == "cpu"
  assert materialized.initial_seed() == 13


def test_ray_flag_validation_accepts_supported_components_and_rejects_component_noop():
  pipe = SimpleNamespace(vae=object())
  try:
    _validate_ray_flags(_ray_args(cuda_graph=True), pipe)
    raise AssertionError("cuda_graph should be rejected")
  except ValueError as error:
    assert "--cuda-graph" in str(error)

  _validate_ray_flags(
    _ray_args(quantize_fields={"text_encoder": "int8"}),
    pipe,
  )

  try:
    _validate_ray_flags(_ray_args(parallel_text_encoder=True), pipe)
    raise AssertionError("component parallelism without an active degree should be rejected")
  except ValueError as error:
    assert "degree greater than 1" in str(error)


def test_serve_cli_propagates_auto_precision_to_quantize_config(monkeypatch):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr("sys.argv", [
    "cache-dit-serve",
    "--quantize-config",
    "nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=bf16",
  ])
  args = serve_cli.get_serve_args()
  config = build_quantize_config(args)
  assert config.get_auto_precision()["policy"] == "fixed_role"
  assert config.get_auto_precision()["high_quant_type"] == "bf16"


def test_ray_cli_branch_forwards_supplied_cache_config_once():
  parser = get_args(parse=False)
  args = maybe_postprocess_args(parser.parse_args([]))
  args.ray_address = None
  args.ray_runtime_env = None
  args.ray_transfer_backend = "object_store"
  args.ray_transfer_fn = Mock()
  cache_config = SimpleNamespace(steps_computation_mask=[True, False, True, False])
  quantize_config = SimpleNamespace()
  with patch("cache_dit.cli.optimize.enable_cache", return_value="enabled") as enable_cache:
    assert _maybe_apply_ray_optimization(
      args,
      SimpleNamespace(),
      cache_config=cache_config,
      quantize_config=quantize_config,
    ) == "enabled"
  assert enable_cache.call_args.kwargs["cache_config"] is cache_config
  assert enable_cache.call_args.kwargs["quantize_config"] is quantize_config
  assert enable_cache.call_args.kwargs["parallelism_config"].ray_transfer_fn is args.ray_transfer_fn
  assert args._serve_locked_steps == 4


def test_worker_factory_rebuilds_without_ray_parallelism(monkeypatch):
  from cache_dit.cli.ray_pipeline import _worker_pipeline_factory

  marker = object()
  captured = {}

  class _Adapter:
    init_config = SimpleNamespace(get_pipe=lambda args: marker)

  def get_model(args, name):
    captured["args"] = args
    captured["name"] = name
    return _Adapter()

  monkeypatch.setattr(serve_cli.ModelRegistry, "get_model", get_model)
  args = SimpleNamespace(
    executor="ray",
    init_distributed=False,
    parallel_type="tp",
    parallel_degrees={"tp": 2},
    ray_transfer_fn=lambda: None,
    model="flux",
    load_path="/models/flux",
  )
  factory = _worker_pipeline_factory(args)

  assert factory() is marker
  assert captured["name"] == "flux"
  worker_args = captured["args"]
  assert worker_args is not args
  assert worker_args.executor == "local"
  assert worker_args.init_distributed is False
  assert worker_args.parallel_type is None
  assert worker_args.parallel_degrees == {"tp": 2}
  assert worker_args.ray_transfer_fn is None
  assert worker_args.load_path == "/models/flux"


@pytest.mark.parametrize("mode", ["host", "online"])
def test_ray_cli_branch_forwards_adaln_options(mode):
  parser = get_args(parse=False)
  args = maybe_postprocess_args(parser.parse_args(["--offload-config", f"adaln_{mode}"]))
  args.ray_address = None
  args.ray_runtime_env = None
  args.ray_transfer_backend = "object_store"
  with patch("cache_dit.cli.optimize.enable_cache", return_value="enabled") as enable_cache:
    assert _maybe_apply_ray_optimization(args, SimpleNamespace()) == "enabled"
  config = enable_cache.call_args.kwargs["parallelism_config"]
  assert config.ray_adaln_host_residency is (mode == "host")
  assert config.ray_adaln_online is (mode == "online")
  assert config.ray_adaln_kwargs["parallel_type"] is None
  assert config.ray_adaln_kwargs["quantize"] is False


def test_ray_adaln_modes_are_mutually_exclusive():
  with pytest.raises(ValueError, match="mutually exclusive"):
    _validate_ray_flags(
      _ray_args(adaln_host_residency=True, adaln_online=True),
      SimpleNamespace(),
    )


def test_ray_rejects_unsupported_flags_before_loading():
  args = _ray_args(cuda_graph=True)
  with (patch("cache_dit.cli.optimize.enable_cache") as
        enable_cache, pytest.raises(ValueError, match="cuda-graph")):
    _maybe_apply_ray_optimization(args, SimpleNamespace())
  enable_cache.assert_not_called()


def test_config_loader_applies_single_worker_override_before_validation():
  from cache_dit.caching import load_configs

  configs = load_configs(
    {"parallelism_config": {
      "use_ray": True
    }},
    parallelism_config_overrides={"ray_allow_single_worker": True},
  )
  assert configs["parallelism_config"].ray_allow_single_worker
  assert configs["parallelism_config"]._get_world_size() == 1


def test_mapping_uses_images_only_pipeline_parameter(edit_model):
  mapper = RequestMapper(edit_model, "fake")
  mapper.base_kwargs.pop("image", None)
  mapper.base_kwargs["images"] = [Image.new("RGB", (8, 8))]
  mapper.allowed.discard("image")
  mapper.allowed.add("images")
  kwargs, _, _ = mapper.map(
    {
      "prompt": "combine",
      "size": "32x32"
    },
    images=[Image.new("RGB", (16, 16)), Image.new("RGB", (16, 16))],
  )
  assert "image" not in kwargs
  assert len(kwargs["images"]) == 2


def test_mapping_rejects_mask_when_pipeline_has_no_mask_parameter(edit_model):
  mapper = RequestMapper(edit_model, "fake")
  mapper.allowed.discard("mask_image")
  with pytest.raises(ServeError, match="does not accept a mask") as error:
    mapper.map(
      {"prompt": "edit"},
      images=[Image.new("RGB", (16, 16))],
      mask=Image.new("L", (16, 16)),
    )
  assert error.value.status_code == 400


@pytest.mark.parametrize(
  "field,schedule,expected_steps",
  [
    ("sample_sigmas", [1.0, 0.5, 0.0], 2),
    ("sample_sigmas", [1.0, 0.5], 2),
    ("denoising_step_list", [1000, 750, 500, 250, 100, 40, 0], 6),
    ("denoising_step_list", [0.999, 0.866, 0.634, 0.342], 4),
  ],
)
def test_mapping_schedule_counts_only_terminal_zero_as_an_extra_point(audio_video_model, field,
                                                                      schedule, expected_steps):
  setattr(audio_video_model.pipe.config, field, schedule)
  mapper = RequestMapper(audio_video_model, "fake")
  assert mapper.native_steps == expected_steps
  assert mapper.locked_steps == expected_steps


def test_mapping_denoising_step_list_locks_steps(audio_video_model):
  audio_video_model.pipe.config.denoising_step_list = [1000, 750, 500, 250, 100, 40, 0]
  audio_video_model.input_data.use_num_inference_steps = False
  audio_video_model.input_kwargs.pop("num_inference_steps", None)
  mapper = RequestMapper(audio_video_model, "pika_h3_flex")

  assert mapper.native_steps == 6
  assert mapper.locked_steps == 6
  with pytest.raises(ServeError, match="locked to 6") as error:
    mapper.map_video({"prompt": "fox", "num_inference_steps": 4})
  assert error.value.status_code == 400
  assert error.value.code == "steps_locked"
  assert error.value.param == "num_inference_steps"

  kwargs, _, _, _, _ = mapper.map_video({"prompt": "fox", "num_inference_steps": 6})
  assert "num_inference_steps" not in kwargs
  kwargs, _, _, _, _ = mapper.map_video({"prompt": "fox"})
  assert "num_inference_steps" not in kwargs


def test_mapping_video_aligns_max_duration_boundary_like_the_pipeline(audio_video_model):
  mapper = RequestMapper(audio_video_model, "pika_h3_flex")

  for key, value, expected_frames in (
    ("seconds", "15", 362),
    ("num_frames", 360, 362),
    ("num_frames", 340, 345),
    ("num_frames", 345, 345),
    ("seconds", "5", 124),
  ):
    kwargs, _, _, num_frames, fps = mapper.map_video({"prompt": "fox", key: value})
    assert num_frames == expected_frames
    # The pipeline validates then aligns its input; only the response reports the aligned count.
    assert kwargs["num_frames"] == min(expected_frames, 360)
    assert fps == 24.0

  for key, value in (("seconds", "15.01"), ("num_frames", 361)):
    with pytest.raises(ServeError, match="requested duration") as error:
      mapper.map_video({"prompt": "fox", key: value})
    assert error.value.status_code == 400
    assert error.value.param == key
    assert error.value.code == "unsupported_value"
