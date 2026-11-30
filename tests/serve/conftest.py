from __future__ import annotations

import argparse
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from cache_dit.cli.registers import Example, ExampleType

pytest.importorskip("fastapi")
pytest.importorskip("ray")


class FakePipe:
  """Small pipeline with an explicit image-generation signature."""

  def __init__(self, sample_sigmas=None):
    self.config = SimpleNamespace(sample_sigmas=sample_sigmas)

  def __call__(
    self,
    prompt,
    negative_prompt=None,
    height=64,
    width=64,
    num_inference_steps=4,
    guidance_scale=1.0,
    true_cfg_scale=None,
    image=None,
    mask_image=None,
    generator=None,
  ):
    color = (40, 120, 200) if image is None else (200, 100, 40)
    return SimpleNamespace(images=[Image.new("RGB", (width, height), color)])


class FakeVideoPipe(FakePipe):
  """Small Wan/H3-shaped pipeline that returns real frames and optional audio."""

  def __init__(self, task, sample_sigmas=None):
    super().__init__(sample_sigmas)
    self.task = task
    if task is ExampleType.T2VA:
      self.fps = 24
      self.min_duration = 5.0
      self.max_duration = 15.0
      self.vae_frames_per_chunk = 17
      self.vae_latents_per_chunk = 5
    else:
      self.vae_scale_factor_temporal = 4

  def __call__(self, **kwargs):
    width = kwargs.get("width", 64)
    height = kwargs.get("height", 64)
    num_frames = kwargs.get("num_frames", 5)
    frames = [
      Image.new("RGB", (width, height), (40, 120, index % 256)) for index in range(num_frames)
    ]
    if self.task is ExampleType.T2VA:
      samples = round(num_frames / self.fps * 32000)
      audio = torch.zeros(1, 2, samples, dtype=torch.float32)
      return {"videos": [frames], "audio": audio, "sampling_rate": 32000}
    return SimpleNamespace(frames=np.stack([np.asarray(frame) for frame in frames]))


class FakeExample:
  """Example-shaped test double used by mapping and FastAPI tests."""

  def __init__(self, task=ExampleType.T2I, sample_sigmas=None, steps_mask=False):
    is_video = task in (ExampleType.T2V, ExampleType.T2VA)
    self.pipe = FakeVideoPipe(task, sample_sigmas) if is_video else FakePipe(sample_sigmas)
    self.args = argparse.Namespace(seed=None, steps_mask=steps_mask, saved_fps=1)
    self.init_config = SimpleNamespace(task_type=task, preserve_image_list=False)
    self.input_data = SimpleNamespace(
      seed=0,
      use_num_inference_steps=True,
      skip_image_resize=False,
    )
    self.input_kwargs = {
      "prompt": "default prompt",
      "height": 64,
      "width": 64,
      "num_inference_steps": 4,
      "guidance_scale": 1.0,
    }
    if is_video:
      self.input_kwargs["num_frames"] = 124 if task is ExampleType.T2VA else 5
    if task is ExampleType.IE2I:
      self.input_kwargs["image"] = Image.new("RGB", (8, 8), "white")
      self.input_kwargs["mask_image"] = Image.new("RGB", (8, 8), "black")
    self.closed = False
    self.seeds = []

  def infer(self, kwargs, *, seed=None):
    self.seeds.append(seed)
    return self.pipe(**kwargs)

  def images_from_output(self, output):
    return output.images[0]

  def output_from_output(self, output):
    return Example.output_from_output(self, output)

  def close(self):
    self.closed = True


def make_args(tmp_path, **overrides):
  values = {
    "example": "fake",
    "served_model_name": "fake",
    "output_dir": str(tmp_path),
    "public_url": None,
    "api_key": None,
    "max_image_mb": 1,
  }
  values.update(overrides)
  return argparse.Namespace(**values)


def png_bytes(size=(16, 16), color="white"):
  buffer = io.BytesIO()
  Image.new("RGB", size, color).save(buffer, format="PNG")
  return buffer.getvalue()


@pytest.fixture
def example():
  return FakeExample()


@pytest.fixture
def edit_example():
  return FakeExample(ExampleType.IE2I)


@pytest.fixture
def video_example():
  return FakeExample(ExampleType.T2V)


@pytest.fixture
def audio_video_example():
  return FakeExample(ExampleType.T2VA)
