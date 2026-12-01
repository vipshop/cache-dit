"""Checks for the LingBot-Video `cache_dit.generate` registration.

Usage:
  python -m pytest tests/utils/test_lingbot_video_model.py -q
"""

import argparse

import pytest

from cache_dit.cli.models.lingbot_video import lingbot_video_model as public_model
from cache_dit.cli import registers
from cache_dit.cli.models._paths import _env_path_mapping, _path_env_mapping
from cache_dit.cli.models.lingbot_video import lingbot_video_model
from cache_dit.cli.registers import ModelRegistry, TaskType


@pytest.fixture(autouse=True)
def _cpu_distributed(monkeypatch):
  """`ModelAdapter.__init__` asks the distributed helpers whether this run is parallel."""
  monkeypatch.setattr(registers, "maybe_init_distributed", lambda _args: (0, "cpu"))


@pytest.fixture(autouse=True)
def _clear_model_env(monkeypatch):
  """Developer shells may export the model dir; the default assertions need it absent."""
  monkeypatch.delenv("LINGBOT_VIDEO_DIR", raising=False)


def _factory_args(**overrides) -> argparse.Namespace:
  values = dict(
    model_path=None,
    height=None,
    width=None,
    num_frames=None,
    num_inference_steps=None,
    parallel_type=None,
    config_path=None,
  )
  values.update(overrides)
  return argparse.Namespace(**values)


def test_example_is_registered():
  models = ModelRegistry.list_models()
  assert "lingbot_video" in models
  assert ModelRegistry.get_default("lingbot_video") == "robbyant/lingbot-video-dense-1.3b"


def test_public_export_is_not_a_stub():
  # `_safe_import` degrades to an `import_error_adapter`-style stub on a broken import chain.
  assert public_model is lingbot_video_model


def test_env_mapping_round_trips():
  assert _env_path_mapping["LINGBOT_VIDEO_DIR"] == "robbyant/lingbot-video-dense-1.3b"
  assert _path_env_mapping["robbyant/lingbot-video-dense-1.3b"] == "LINGBOT_VIDEO_DIR"


def test_defaults_follow_the_official_recipe():
  model = lingbot_video_model(_factory_args())
  assert model.init_config.task_type == TaskType.T2V
  assert model.input_data.height == 480
  assert model.input_data.width == 832
  assert model.input_data.num_frames == 81
  assert model.input_data.num_inference_steps == 40
  assert model.input_data.guidance_scale == 3.0
  # The writer takes PIL frames; the pipeline default returns `(T, H, W, C)` arrays.
  assert model.input_data.extra_input_kwargs["output_type"] == "pil"
  # LingBot-Video conditions on the structured JSON caption form, not on a plain sentence.
  assert model.input_data.prompt.lstrip().startswith('{"comprehensive_description"')


def test_cli_overrides_are_honoured():
  model = lingbot_video_model(
    _factory_args(height=256, width=256, num_frames=9, num_inference_steps=4))
  assert model.input_data.height == 256
  assert model.input_data.width == 256
  assert model.input_data.num_frames == 9
  assert model.input_data.num_inference_steps == 4
