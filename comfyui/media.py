"""Conversions between ComfyUI media tensors and cache-dit outputs."""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image


def comfy_image_to_pil(image: Any) -> list[Image.Image]:
  """Convert a ComfyUI IMAGE batch to RGB PIL images.

  :param image: NHWC float tensor or a single HWC tensor.
  :returns: RGB images in batch order.
  """

  if image is None:
    return []
  if not isinstance(image, torch.Tensor):
    raise TypeError(f"Expected a ComfyUI IMAGE tensor, got {type(image).__name__}.")
  batch = image.detach().cpu()
  if batch.ndim == 3:
    batch = batch.unsqueeze(0)
  if batch.ndim != 4 or batch.shape[-1] not in (3, 4):
    raise ValueError(f"Expected NHWC IMAGE, got shape {tuple(batch.shape)}.")
  images = []
  for index in range(int(batch.shape[0])):
    array = (batch[index].clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    if array.shape[-1] == 4:
      array = array[..., :3]
    images.append(Image.fromarray(array, mode="RGB"))
  return images


def comfy_mask_to_pil(mask: Any) -> Optional[Image.Image]:
  """Convert a ComfyUI MASK to an 8-bit L image.

  :param mask: ``[H,W]`` or ``[B,H,W]`` mask tensor.
  :returns: The first mask as PIL, or None.
  """

  if mask is None:
    return None
  if not isinstance(mask, torch.Tensor):
    raise TypeError(f"Expected a ComfyUI MASK tensor, got {type(mask).__name__}.")
  value = mask.detach().cpu()
  if value.ndim == 3:
    value = value[0]
  if value.ndim != 2:
    raise ValueError(f"Expected [H,W] or [B,H,W] MASK, got shape {tuple(mask.shape)}.")
  array = (value.clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
  return Image.fromarray(array, mode="L")


def _pil_to_array(image: Any) -> np.ndarray:
  if not isinstance(image, Image.Image):
    image = Image.fromarray(np.asarray(image))
  return np.asarray(image.convert("RGB"))


def pil_images_to_comfy(images: Any) -> torch.Tensor:
  """Convert PIL images or an image list to a ComfyUI IMAGE batch.

  :param images: PIL image, image list, numpy array or tensor.
  :returns: ``[N,H,W,3]`` float tensor in ``[0,1]``.
  """

  if images is None:
    raise ValueError("cache-dit returned no image.")
  if isinstance(images, torch.Tensor):
    value = images.detach().cpu().float()
    if value.ndim == 3:
      value = value.unsqueeze(0)
    if value.ndim != 4:
      raise ValueError(f"Unsupported image tensor shape {tuple(value.shape)}.")
    if value.shape[1] in (1, 3, 4) and value.shape[-1] not in (1, 3, 4):
      value = value.permute(0, 2, 3, 1)
    if value.shape[-1] == 4:
      value = value[..., :3]
    return value.clamp(0, 1)
  if isinstance(images, (list, tuple)):
    arrays = [_pil_to_array(item) for item in images]
  else:
    arrays = [_pil_to_array(images)]
  return torch.from_numpy(np.stack(arrays)).float().div_(255.0)


def _video_frames(video: Any) -> list[np.ndarray]:
  if hasattr(video, "frames"):
    video = video.frames
  if isinstance(video, (list, tuple)):
    if video and isinstance(video[0], (list, tuple)):
      video = video[0]
    if video and hasattr(video[0], "convert"):
      return [_pil_to_array(item) for item in video]
  value = video.detach().cpu().numpy() if isinstance(video, torch.Tensor) else np.asarray(video)
  if value.ndim == 5:
    value = value[0]
  if value.ndim == 4 and value.shape[1] in (1, 3):
    value = np.transpose(value, (0, 2, 3, 1))
  if value.ndim != 4:
    raise ValueError(f"Unsupported video output shape {getattr(value, 'shape', None)}.")
  if value.dtype == np.uint8:
    return [value[index] for index in range(value.shape[0])]
  if float(value.max(initial=0.0)) <= 1.0:
    value = (value * 255.0).round().clip(0, 255).astype(np.uint8)
  return [value[index].astype(np.uint8) for index in range(value.shape[0])]


def _audio_components(audio: Any, sample_rate: Optional[int]) -> Optional[dict[str, Any]]:
  if audio is None or not sample_rate:
    return None
  waveform = audio.detach().cpu().float() if isinstance(audio,
                                                        torch.Tensor) else torch.as_tensor(audio)
  if waveform.ndim == 1:
    waveform = waveform.unsqueeze(0).unsqueeze(0)
  elif waveform.ndim == 2:
    waveform = waveform.unsqueeze(0)
  if waveform.ndim != 3:
    raise ValueError(f"Unsupported audio shape {tuple(waveform.shape)}.")
  return {"waveform": waveform.contiguous(), "sample_rate": int(sample_rate)}


def output_to_comfy(output_data: Any) -> tuple[Optional[torch.Tensor], Any]:
  """Convert a cache-dit ``ModelOutput`` to ComfyUI IMAGE/VIDEO values.

  :param output_data: Result of ``ModelAdapter.output_from_output``.
  :returns: ``(image_batch_or_none, video_or_none)``.
  """

  image = getattr(output_data, "image", None)
  video = getattr(output_data, "video", None)
  if image is not None:
    return pil_images_to_comfy(image), None
  if video is None:
    raise ValueError("cache-dit returned neither an image nor a video.")

  frames = _video_frames(video)
  image_batch = torch.from_numpy(np.stack(frames)).float().div_(255.0)
  fps = getattr(output_data, "video_fps", None) or 24
  audio = _audio_components(
    getattr(output_data, "audio", None),
    getattr(output_data, "audio_sampling_rate", None),
  )
  try:
    from comfy_api.latest import VideoComponents, VideoFromComponents
  except Exception:
    try:
      from comfy_api.latest._input_impl.video_types import VideoFromComponents
      from comfy_api.latest._util.video_types import VideoComponents
    except Exception as error:
      raise RuntimeError(
        "ComfyUI's video API is unavailable; generated frames cannot be returned as VIDEO."
      ) from error
  components = {"images": image_batch, "frame_rate": Fraction(int(fps), 1)}
  if audio is not None:
    components["audio"] = audio
  return None, VideoFromComponents(VideoComponents(**components))
