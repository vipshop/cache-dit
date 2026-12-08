"""Map OpenAI image requests onto a ModelAdapter's pipeline kwargs."""

import inspect
import math
import secrets
from typing import Any, Optional

from PIL import Image

from ...logger import init_logger
from ..registers import TaskType
from .protocol import ServeError

logger = init_logger(__name__)

_MEDIA_KEYS = ("image", "images", "mask_image", "last_image", "control_image", "control_mask",
               "references")


def _bad_request(message: str, *, param: Optional[str] = None, code: str = "invalid_value"):
  return ServeError(400, message, param=param, code=code)


def _parse_size(value: Optional[str]) -> Optional[tuple[int, int]]:
  if value is None or value == "auto":
    return None
  try:
    width_text, height_text = value.lower().split("x", 1)
    width, height = int(width_text), int(height_text)
  except (ValueError, AttributeError) as exc:
    raise _bad_request(f"size must be 'WxH' or 'auto', got {value!r}.", param="size") from exc
  if width <= 0 or height <= 0 or width % 8 or height % 8:
    raise _bad_request("size width and height must be positive multiples of 8.", param="size")
  return width, height


class RequestMapper:
  """Build per-request pipeline inputs without mutating the ModelAdapter defaults."""

  def __init__(self, model: Any, served_model_name: str):
    self.model = model
    self.args = model.args
    self.pipe = model.pipe
    self.served_model_name = served_model_name
    self.task = model.init_config.task_type
    supported_tasks = (TaskType.T2I, TaskType.IE2I, TaskType.T2V, TaskType.T2VA)
    if self.task not in supported_tasks:
      raise ServeError(400,
                       f"cache_dit.serve only supports T2I/IE2I/T2V/T2VA, got {self.task.name}.",
                       code="unsupported_task")
    self.base_kwargs = dict(model.input_kwargs)
    original_class = getattr(self.pipe, "_cache_dit_ray_pipeline_original_class",
                             self.pipe.__class__)
    parameters = inspect.signature(original_class.__call__).parameters
    explicit = {
      name
      for name, parameter in parameters.items()
      if name != "self" and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    }
    self.allowed = set(self.base_kwargs) | explicit
    if self.task is TaskType.IE2I and not ({"image", "images"} & self.allowed):
      raise ServeError(400,
                       "The selected IE2I pipeline does not accept an image input.",
                       code="unsupported_task")

    pipe_config = getattr(self.pipe, "config", None)
    sample_sigmas = getattr(pipe_config, "sample_sigmas", None)
    denoising_step_list = getattr(pipe_config, "denoising_step_list", None)
    configured_steps = getattr(self.args, "_serve_locked_steps", None)
    schedule = sample_sigmas if sample_sigmas is not None else denoising_step_list
    if schedule is not None:
      # Schedules store N+1 points for N denoising steps only when a terminal zero marks the end.
      values = list(schedule)
      native_steps = len(values) - 1 if values and float(values[-1]) == 0 else len(values)
    else:
      native_steps = configured_steps or self.base_kwargs.get("num_inference_steps")
    self.native_steps = native_steps
    self.locked_steps = (native_steps if
                         (configured_steps is not None or self.args.steps_mask or sample_sigmas
                          is not None or denoising_step_list is not None) else None)
    extensions = {
      "seed", "num_inference_steps", "guidance_scale", "true_cfg_scale", "negative_prompt"
    }
    if self.task in (TaskType.T2V, TaskType.T2VA):
      extensions.update(("seconds", "num_frames", "fps"))
    self.supported_fields = sorted(self.allowed | extensions)

  def _seed(self, value: Optional[int]) -> int:
    if value is not None:
      return int(value)
    if self.args.seed is not None:
      return int(self.args.seed)
    if self.model.input_data.seed is not None:
      return int(self.model.input_data.seed)
    return secrets.randbits(32)

  def _validate_common(self, data: dict[str, Any]) -> None:
    if data.get("input_reference") is not None:
      raise _bad_request("input_reference is not supported by this T2V/T2VA server.",
                         param="input_reference",
                         code="unsupported_value")
    if data.get("n", 1) != 1:
      raise _bad_request(f"n must be 1 (bs=1 only), got {data.get('n')}.",
                         param="n",
                         code="unsupported_value")
    if data.get("stream"):
      raise _bad_request("stream=true is not supported.", param="stream", code="unsupported_value")
    if data.get("partial_images") not in (None, 0):
      raise _bad_request("partial_images is not supported.",
                         param="partial_images",
                         code="unsupported_value")
    if data.get("background") == "transparent":
      raise _bad_request("background=transparent is not supported.",
                         param="background",
                         code="unsupported_value")
    if data.get("model") not in (None, self.served_model_name):
      raise ServeError(404,
                       f"Unknown model {data['model']!r}; serving {self.served_model_name!r}.",
                       param="model",
                       code="not_found")
    for name in ("quality", "style", "moderation", "user", "output_compression"):
      if data.get(name) is not None:
        logger.warning("Ignoring advisory OpenAI field %s=%r.", name, data[name])

  def _map_guidance(self, kwargs: dict[str, Any], data: dict[str, Any]) -> None:
    guidance = data.get("guidance_scale")
    true_cfg = data.get("true_cfg_scale")
    if true_cfg is not None:
      if "true_cfg_scale" in self.allowed:
        kwargs["true_cfg_scale"] = true_cfg
      else:
        logger.warning("Ignoring true_cfg_scale: the pipeline does not declare it.")
    if guidance is None:
      return
    if "guidance_scale" in self.allowed:
      kwargs["guidance_scale"] = guidance
    elif "true_cfg_scale" in self.allowed:
      kwargs["true_cfg_scale"] = guidance
      logger.info("Mapped request guidance_scale to true_cfg_scale for this pipeline.")
    else:
      logger.warning("Ignoring guidance_scale: the pipeline declares no guidance parameter.")

  def _map_steps(self, kwargs: dict[str, Any], value: Optional[int]) -> None:
    if value is None:
      return
    if self.locked_steps is not None and value != self.locked_steps:
      raise _bad_request(
        f"num_inference_steps is locked to {self.locked_steps} for this model, "
        f"got {value}.",
        param="num_inference_steps",
        code="steps_locked")
    if not getattr(self.model.input_data, "use_num_inference_steps", True):
      logger.warning("Ignoring num_inference_steps: this pipeline owns its sampling schedule.")
      return
    kwargs["num_inference_steps"] = value

  def _map_size(self, kwargs: dict[str, Any], data: dict[str, Any],
                images: list[Image.Image]) -> str:
    size = _parse_size(data.get("size"))
    width, height = size if size is not None else (data.get("width"), data.get("height"))
    if width is not None:
      kwargs["width"] = int(width)
    if height is not None:
      kwargs["height"] = int(height)
    if self.task is TaskType.IE2I and images:
      kwargs.setdefault("width", (images[0].width // 16) * 16)
      kwargs.setdefault("height", (images[0].height // 16) * 16)
    if "width" not in kwargs or "height" not in kwargs:
      return data.get("size") or "auto"
    return f"{kwargs['width']}x{kwargs['height']}"

  def map(
    self,
    data: dict[str, Any],
    *,
    images: Optional[list[Image.Image]] = None,
    mask: Optional[Image.Image] = None,
  ) -> tuple[dict[str, Any], int, str]:
    """Map one request to pipeline kwargs, seed and actual output size.

    :param data: Request fields, including extension fields from ``extra_body``.
    :param images: Condition images for IE2I.
    :param mask: Optional inpainting mask.
    :returns: ``(pipeline kwargs, seed, size)``.
    """
    self._validate_common(data)
    images = images or []
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
      raise _bad_request("prompt is required and must be a non-empty string.", param="prompt")
    if self.task is not TaskType.IE2I and images:
      raise _bad_request(f"{self.task.name} does not accept image inputs.", param="image")
    if self.task is TaskType.IE2I and not images:
      raise _bad_request("image is required for IE2I edits.", param="image")

    kwargs = {key: value for key, value in self.base_kwargs.items() if key not in _MEDIA_KEYS}
    kwargs.pop("generator", None)
    if "num_images_per_prompt" in kwargs:
      kwargs["num_images_per_prompt"] = 1
    kwargs["prompt"] = prompt
    if data.get("negative_prompt") is not None:
      if "negative_prompt" in self.allowed:
        kwargs["negative_prompt"] = data["negative_prompt"]
      else:
        logger.warning("Ignoring negative_prompt: the pipeline does not declare it.")
    size_text = self._map_size(kwargs, data, images)
    self._map_steps(kwargs, data.get("num_inference_steps"))
    self._map_guidance(kwargs, data)

    if images:
      image_key = "images" if "images" in self.allowed and "image" not in self.allowed else "image"
      base_image = self.base_kwargs.get(image_key)
      resized = images
      if not getattr(self.model.input_data, "skip_image_resize", False):
        width, height = kwargs.get("width"), kwargs.get("height")
        if width is not None and height is not None:
          resized = [image.resize((width, height)) for image in images]
      kwargs[image_key] = resized[0] if len(resized) == 1 and not isinstance(base_image,
                                                                             list) else resized
    if mask is not None:
      if "mask_image" not in self.allowed:
        raise _bad_request("The selected pipeline does not accept a mask.",
                           param="mask",
                           code="unsupported_value")
      base_mask = self.base_kwargs.get("mask_image")
      width, height = kwargs.get("width"), kwargs.get("height")
      if not getattr(self.model.input_data, "skip_image_resize",
                     False) and width is not None and height is not None:
        mask = mask.resize((width, height))
      kwargs["mask_image"] = [mask] if isinstance(base_mask, list) else mask

    return kwargs, self._seed(data.get("seed")), size_text

  def _align_num_frames(self, num_frames: int) -> int:
    frames_per_chunk = getattr(self.pipe, "vae_frames_per_chunk", None)
    latents_per_chunk = getattr(self.pipe, "vae_latents_per_chunk", None)
    if frames_per_chunk is not None and latents_per_chunk is not None:
      return num_frames + (latents_per_chunk - num_frames) % frames_per_chunk
    temporal_scale = getattr(self.pipe, "vae_scale_factor_temporal", None)
    if temporal_scale and num_frames % temporal_scale != 1:
      num_frames = num_frames // temporal_scale * temporal_scale + 1
    return max(num_frames, 1)

  def _map_video(self, kwargs: dict[str, Any], data: dict[str, Any]) -> tuple[int, float]:
    seconds_value = data.get("seconds")
    frames_value = data.get("num_frames")
    if seconds_value is not None and frames_value is not None:
      raise _bad_request("seconds and num_frames are mutually exclusive.", param="num_frames")
    native_fps = getattr(self.pipe, "fps", None)
    requested_fps = data.get("fps")
    if native_fps is not None and requested_fps is not None and float(requested_fps) != float(
        native_fps):
      raise _bad_request(f"This pipeline has a fixed native fps of {native_fps}.",
                         param="fps",
                         code="unsupported_value")
    fps = float(native_fps or requested_fps or getattr(self.args, "saved_fps", 16) or 16)
    if not math.isfinite(fps) or fps <= 0:
      raise _bad_request("fps must be a finite positive number.", param="fps")
    if seconds_value is not None:
      try:
        seconds = float(seconds_value)
      except (TypeError, ValueError) as exc:
        raise _bad_request("seconds must be a positive number.", param="seconds") from exc
      if not math.isfinite(seconds) or seconds <= 0:
        raise _bad_request("seconds must be a finite positive number.", param="seconds")
      num_frames = max(1, round(seconds * fps))
    elif frames_value is not None:
      num_frames = int(frames_value)
      if num_frames <= 0:
        raise _bad_request("num_frames must be positive.", param="num_frames")
    else:
      num_frames = int(kwargs.get("num_frames", round(4 * fps)))
    min_duration = getattr(self.pipe, "min_duration", None)
    max_duration = getattr(self.pipe, "max_duration", None)
    # Match the pipeline contract: bound the request, then align it up to the next valid chunk.
    requested_duration = seconds if seconds_value is not None else num_frames / fps
    if max_duration is not None and requested_duration > max_duration:
      raise _bad_request(
        f"The requested duration {requested_duration:g}s exceeds this model's maximum "
        f"{max_duration:g}s at {fps:g} fps.",
        param="seconds" if seconds_value is not None else "num_frames",
        code="unsupported_value")
    aligned_frames = self._align_num_frames(num_frames)
    duration = aligned_frames / fps
    if min_duration is not None and duration < min_duration:
      raise _bad_request(
        f"The aligned duration {duration:g}s is shorter than this model's minimum "
        f"{min_duration:g}s at {fps:g} fps.",
        param="seconds" if seconds_value is not None else "num_frames",
        code="unsupported_value")
    # The pipeline validates its input before aligning it, so do not feed back an aligned value
    # above the input ceiling; it will produce the same aligned frame count internally.
    kwargs["num_frames"] = (min(aligned_frames, math.floor(max_duration * fps))
                            if max_duration is not None else aligned_frames)
    return aligned_frames, fps

  def map_video(self, data: dict[str, Any]) -> tuple[dict[str, Any], int, str, int, float]:
    """Map and validate one T2V/T2VA request before creating its asynchronous job.

    :param data: OpenAI video fields and cache-dit sampling extensions.
    :returns: ``(pipeline kwargs, seed, size, aligned frame count, fps)``.
    """
    if self.task not in (TaskType.T2V, TaskType.T2VA):
      raise ServeError(400,
                       f"{self.task.name} is not a video-generation task.",
                       code="unsupported_task")
    kwargs, seed, size = self.map(data)
    num_frames, fps = self._map_video(kwargs, data)
    return kwargs, seed, size, num_frames, fps
