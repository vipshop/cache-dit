from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from comfyui.media import (
  comfy_image_to_pil,
  comfy_mask_to_pil,
  output_to_comfy,
  pil_images_to_comfy,
)


def test_comfy_image_roundtrip():
  array = np.zeros((1, 4, 6, 3), dtype=np.float32)
  array[..., 0] = 1.0
  images = comfy_image_to_pil(torch.from_numpy(array))
  assert len(images) == 1
  assert images[0].size == (6, 4)
  restored = pil_images_to_comfy(images)
  assert restored.shape == (1, 4, 6, 3)
  assert torch.allclose(restored, torch.from_numpy(array))


def test_mask_conversion():
  mask = torch.tensor([[[0.0, 1.0], [0.5, 0.25]]])
  image = comfy_mask_to_pil(mask)
  assert image.mode == "L"
  assert image.size == (2, 2)


def test_image_output_conversion():
  output = SimpleNamespace(image=[Image.new("RGB", (8, 6), "red")], video=None)
  image, video = output_to_comfy(output)
  assert video is None
  assert image.shape == (1, 6, 8, 3)


def test_missing_output_is_error():
  with pytest.raises(ValueError, match="neither"):
    output_to_comfy(SimpleNamespace(image=None, video=None))
