from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import pytest

from cache_dit.cli.optimize import _maybe_apply_ray_optimization
from cache_dit.cli.optimize import _validate_ray_flags
from cache_dit.cli.registers import Example, ExampleInputData
from cache_dit.cli.serve.mapping import RequestMapper
from cache_dit.cli.serve.protocol import ServeError
from cache_dit.cli.utils import get_args, maybe_postprocess_args
from cache_dit.ray.tree import RayGeneratorSpec
from PIL import Image


def test_mapping_clears_demo_media_and_wraps_multiple_images(edit_example):
  mapper = RequestMapper(edit_example, "fake")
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


def test_mapping_guidance_falls_back_to_true_cfg(edit_example):
  mapper = RequestMapper(edit_example, "fake")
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
  example = object.__new__(Example)
  example.args = argparse.Namespace(executor="local")
  example.input_kwargs = {"prompt": "x"}
  example.pipe = object()
  example.new_generator = Mock(return_value={"generator": "cpu"})
  example.call_pipe = Mock(return_value="output")
  with patch("cache_dit.cli.registers.maybe_finalize_deferred_svdq_pipe_move") as finalize:
    assert example.infer(seed=7) == "output"
  example.new_generator.assert_called_once_with({"prompt": "x"}, example.args, seed=7)
  example.call_pipe.assert_called_once_with(example.pipe, {"generator": "cpu"})
  finalize.assert_called_once_with(example.pipe)


def _ray_args(**overrides):
  values = {
    "cuda_graph": False,
    "compile_full_graph": False,
    "force_compile_dynamic": False,
    "max_autotune": False,
    "disable_compile_repeated_blocks": False,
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
  input_data = ExampleInputData(seed=7, gen_device="cpu")
  first = input_data.new_generator()
  second = input_data.new_generator()
  assert first is not second
  assert first.initial_seed() == second.initial_seed() == 7
  assert first.device.type == second.device.type == "cpu"


def test_ray_generator_defers_default_device_and_preserves_request_seed():
  input_data = ExampleInputData(seed=7)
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
  input_data = ExampleInputData(seed=7)
  args = argparse.Namespace(executor="ray", generator_device="cpu", seed=13)
  generator = input_data.new_generator(args)
  assert generator == RayGeneratorSpec(seed=13, device="cpu")
  materialized = generator.materialize(torch.device("cuda"))
  assert materialized.device.type == "cpu"
  assert materialized.initial_seed() == 13


def test_ray_flag_validation_rejects_unsupported_and_component_noop():
  pipe = SimpleNamespace(vae=object())
  try:
    _validate_ray_flags(_ray_args(cuda_graph=True), pipe)
    raise AssertionError("cuda_graph should be rejected")
  except ValueError as error:
    assert "--cuda-graph" in str(error)

  try:
    _validate_ray_flags(
      _ray_args(
        parallel_text_encoder=True,
        quantize_fields={"text_encoder": "int8"},
      ),
      pipe,
    )
    raise AssertionError("TE quantization should be rejected")
  except ValueError as error:
    assert "text_encoder" in str(error)

  try:
    _validate_ray_flags(_ray_args(parallel_text_encoder=True), pipe)
    raise AssertionError("component parallelism without an active degree should be rejected")
  except ValueError as error:
    assert "degree greater than 1" in str(error)


def test_ray_cli_branch_forwards_supplied_cache_config_once():
  parser = get_args(parse=False)
  args = maybe_postprocess_args(parser.parse_args([]))
  args.ray_address = None
  args.ray_runtime_env = None
  args.ray_transfer_backend = "object_store"
  cache_config = SimpleNamespace(steps_computation_mask=None)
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


def test_ray_config_branch_sets_single_worker_and_actual_steps_lock():
  args = _ray_args(config_path="config.yaml")
  configs = {
    "parallelism_config": SimpleNamespace(use_ray=True),
    "cache_config": SimpleNamespace(steps_computation_mask=[True, False, True, False]),
  }
  with (patch("cache_dit.cli.optimize.load_configs", return_value=configs) as
        load_configs, patch("cache_dit.cli.optimize.enable_cache",
                            return_value="enabled") as enable_cache):
    assert _maybe_apply_ray_optimization(args, SimpleNamespace()) == "enabled"
  load_configs.assert_called_once_with(
    "config.yaml",
    parallelism_config_overrides={
      "ray_allow_single_worker": True,
      "ray_shutdown_timeout_s": 30.0,
    },
  )
  enable_cache.assert_called_once()
  assert args._serve_locked_steps == 4


@pytest.mark.parametrize("mode", ["host", "online"])
def test_ray_config_branch_forwards_adaln_options(mode):
  args = _ray_args(
    config_path="config.yaml",
    adaln_host_residency=mode == "host",
    adaln_online=mode == "online",
    parallel_type="tp",
    quantize=True,
  )
  configs = {
    "parallelism_config": SimpleNamespace(use_ray=True),
    "cache_config": None,
  }
  with (patch("cache_dit.cli.optimize.load_configs", return_value=configs),
        patch("cache_dit.cli.optimize.enable_cache", return_value="enabled")):
    assert _maybe_apply_ray_optimization(args, SimpleNamespace()) == "enabled"
  config = configs["parallelism_config"]
  assert config.ray_adaln_host_residency is (mode == "host")
  assert config.ray_adaln_online is (mode == "online")
  assert config.ray_adaln_kwargs["parallel_type"] == "tp"
  assert config.ray_adaln_kwargs["quantize"] is True


def test_ray_adaln_modes_are_mutually_exclusive():
  with pytest.raises(ValueError, match="mutually exclusive"):
    _validate_ray_flags(
      _ray_args(adaln_host_residency=True, adaln_online=True),
      SimpleNamespace(),
    )


def test_ray_config_branch_rejects_unsupported_flags_before_loading():
  args = _ray_args(config_path="config.yaml", cuda_graph=True)
  with (patch("cache_dit.cli.optimize.load_configs") as
        load_configs, pytest.raises(ValueError, match="cuda-graph")):
    _maybe_apply_ray_optimization(args, SimpleNamespace())
  load_configs.assert_not_called()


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


def test_mapping_uses_images_only_pipeline_parameter(edit_example):
  mapper = RequestMapper(edit_example, "fake")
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


def test_mapping_rejects_mask_when_pipeline_has_no_mask_parameter(edit_example):
  mapper = RequestMapper(edit_example, "fake")
  mapper.allowed.discard("mask_image")
  with pytest.raises(ServeError, match="does not accept a mask") as error:
    mapper.map(
      {"prompt": "edit"},
      images=[Image.new("RGB", (16, 16))],
      mask=Image.new("L", (16, 16)),
    )
  assert error.value.status_code == 400
