from __future__ import annotations

import argparse
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from cache_dit.cli.registers import ExampleType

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


class FakeExample:
  """Example-shaped test double used by mapping and FastAPI tests."""

  def __init__(self, task=ExampleType.T2I, sample_sigmas=None, steps_mask=False):
    self.pipe = FakePipe(sample_sigmas)
    self.args = argparse.Namespace(seed=None, steps_mask=steps_mask)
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
