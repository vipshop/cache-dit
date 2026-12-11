"""ComfyUI V1 nodes backed by cache-dit's resident model runtime."""

from __future__ import annotations

from typing import Any

from .config import build_args
from .media import comfy_image_to_pil, comfy_mask_to_pil, output_to_comfy
from .runtime import RUNTIMES

NODE_CATEGORY = "Cache-DiT"


class CacheDiTModel:
  """Load and keep one cache-dit model resident."""

  @classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {
        "model": ("STRING", {
          "default": "flux"
        }),
        "task": (["AUTO", "T2I", "IE2I", "T2V", "T2VA"], {
          "default": "AUTO"
        }),
        "launch_yaml": ("STRING", {
          "default": "",
          "multiline": True
        }),
        "warmup": ("INT", {
          "default": 1,
          "min": 0,
          "max": 10,
          "step": 1
        }),
        "warmup_num_inference_steps": ("INT", {
          "default": 0,
          "min": 0,
          "max": 100,
          "step": 1
        }),
        "ray_address": ("STRING", {
          "default": ""
        }),
        "ray_runtime_env": ("STRING", {
          "default": "",
          "multiline": True
        }),
        "ray_transfer_backend": (["auto", "save_pretrained", "from_pretrained", "object_store"], ),
      },
      "optional": {
        "ray_device": (["cuda", "npu"], {
          "default": "cuda"
        }),
      },
    }

  RETURN_TYPES = ("CACHE_DIT_MODEL", )
  RETURN_NAMES = ("model", )
  FUNCTION = "load"
  CATEGORY = NODE_CATEGORY
  DESCRIPTION = "Load a cache-dit model with cache/quantization/parallel/compile/offload."

  @classmethod
  def IS_CHANGED(cls, **kwargs):
    del kwargs
    return float("nan")

  def load(
    self,
    model,
    task,
    launch_yaml,
    warmup,
    warmup_num_inference_steps,
    ray_address,
    ray_runtime_env,
    ray_transfer_backend,
    ray_device="cuda",
  ):
    args = build_args(
      model,
      task=task,
      launch_yaml=launch_yaml,
      warmup=warmup,
      warmup_num_inference_steps=warmup_num_inference_steps,
      ray_address=ray_address or None,
      ray_runtime_env=ray_runtime_env or None,
      ray_transfer_backend=ray_transfer_backend,
      ray_device=ray_device,
    )
    runtime = RUNTIMES.acquire(args)
    return (runtime, )


class CacheDiTSample:
  """Run one image or video generation with the resident model."""

  @classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {
        "model": ("CACHE_DIT_MODEL", ),
        "prompt": ("STRING", {
          "default": "",
          "multiline": True
        }),
        "negative_prompt": ("STRING", {
          "default": "",
          "multiline": True
        }),
        "width": ("INT", {
          "default": 0,
          "min": 0,
          "max": 8192,
          "step": 8
        }),
        "height": ("INT", {
          "default": 0,
          "min": 0,
          "max": 8192,
          "step": 8
        }),
        "num_inference_steps": ("INT", {
          "default": 0,
          "min": 0,
          "max": 200,
          "step": 1
        }),
        "seed": ("INT", {
          "default": 0,
          "min": 0,
          "max": 0xFFFFFFFFFFFFFFFF
        }),
        "guidance_scale": ("FLOAT", {
          "default": -1.0,
          "min": -1.0,
          "max": 100.0,
          "step": 0.01
        }),
        "true_cfg_scale": ("FLOAT", {
          "default": -1.0,
          "min": -1.0,
          "max": 100.0,
          "step": 0.01
        }),
        "seconds": ("FLOAT", {
          "default": 0.0,
          "min": 0.0,
          "max": 60.0,
          "step": 0.1
        }),
        "num_frames": ("INT", {
          "default": 0,
          "min": 0,
          "max": 1000,
          "step": 1
        }),
        "fps": ("FLOAT", {
          "default": 0.0,
          "min": 0.0,
          "max": 120.0,
          "step": 0.1
        }),
      },
      "optional": {
        "images": ("IMAGE", ),
        "mask": ("MASK", ),
      },
    }

  RETURN_TYPES = ("IMAGE", "VIDEO")
  RETURN_NAMES = ("images", "video")
  FUNCTION = "generate"
  CATEGORY = NODE_CATEGORY
  DESCRIPTION = "Generate with cache-dit. Leave numeric overrides at their auto values."

  @classmethod
  def IS_CHANGED(cls, **kwargs):
    del kwargs
    return float("nan")

  def generate(
    self,
    model,
    prompt,
    negative_prompt,
    width,
    height,
    num_inference_steps,
    seed,
    guidance_scale,
    true_cfg_scale,
    seconds,
    num_frames,
    fps,
    images=None,
    mask=None,
  ):
    requested_steps = int(num_inference_steps)
    if requested_steps > 0 and hasattr(RUNTIMES, "ensure_steps"):
      model = RUNTIMES.ensure_steps(model, requested_steps)

    data: dict[str, Any] = {"prompt": prompt, "seed": int(seed)}
    if negative_prompt:
      data["negative_prompt"] = negative_prompt
    if int(width) > 0:
      data["width"] = int(width)
    if int(height) > 0:
      data["height"] = int(height)
    if requested_steps > 0:
      data["num_inference_steps"] = requested_steps
    if float(guidance_scale) >= 0:
      data["guidance_scale"] = float(guidance_scale)
    if float(true_cfg_scale) >= 0:
      data["true_cfg_scale"] = float(true_cfg_scale)
    if float(seconds) > 0:
      data["seconds"] = float(seconds)
    if int(num_frames) > 0:
      data["num_frames"] = int(num_frames)
    if float(fps) > 0:
      data["fps"] = float(fps)

    pil_images = comfy_image_to_pil(images)
    pil_mask = comfy_mask_to_pil(mask)
    output_data, cache_stats, metadata = model.infer(
      data,
      images=pil_images or None,
      mask=pil_mask,
    )
    image_batch, video = output_to_comfy(output_data)
    ui = {"cache_dit": {"metadata": metadata, "cache_stats": cache_stats}}
    return {"ui": ui, "result": (image_batch, video)}


NODE_CLASS_MAPPINGS = {
  "CacheDiTModel": CacheDiTModel,
  "CacheDiTSample": CacheDiTSample,
}

NODE_DISPLAY_NAME_MAPPINGS = {
  "CacheDiTModel": "Cache-DiT Model",
  "CacheDiTSample": "Cache-DiT Sample",
}
