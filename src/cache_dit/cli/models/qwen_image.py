import argparse
import math
import os
from typing import Optional

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import load_image

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


def _qwen_light_scheduler() -> FlowMatchEulerDiscreteScheduler:
  # From https://github.com/ModelTC/Qwen-Image-Lightning/blob/342260e8f5468d2f24d084ce04f55e101007118b/generate_with_diffusers.py#L82C9-L97C10
  scheduler_config = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),  # We use shift=3 in distillation
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),  # We use shift=3 in distillation
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,  # set shift_terminal to None
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
  }
  return FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)


def _qwen_light_cache_config(args: argparse.Namespace) -> Optional[DBCacheConfig]:
  if not args.cache:
    return None
  steps = 8 if args.num_inference_steps is None else args.num_inference_steps
  return DBCacheConfig(
    Fn_compute_blocks=16,
    Bn_compute_blocks=16,
    max_warmup_steps=4 if steps > 4 else 2,
    max_cached_steps=2 if steps > 4 else 1,
    max_continuous_cached_steps=1,
    enable_separate_cfg=False,  # true_cfg_scale=1.0
    residual_diff_threshold=0.50 if steps > 4 else 0.8,
  )


@ModelRegistry.register("qwen_image", default="Qwen/Qwen-Image", task=TaskType.T2I)
@ModelRegistry.register("qwen_image_2512", default="Qwen/Qwen-Image-2512", task=TaskType.T2I)
@ModelRegistry.register("qwen_image_lightning",
                        default="lightx2v/Qwen-Image-Lightning",
                        task=TaskType.T2I,
                        path_slot="lora_path")
def qwen_image_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImagePipeline

  if "lightning" in args.model.lower():
    scheduler = _qwen_light_scheduler()
  else:
    scheduler = None

  if "lightning" in args.model.lower():
    # For lightning model, only 8 or 4 inference steps are supported
    steps = 8 if args.num_inference_steps is None else args.num_inference_steps
    assert steps in [8, 4]
    lora_weights_path = _path("lightx2v/Qwen-Image-Lightning", args=args, lora=True)
    lora_weight_name = f"Qwen-Image-Lightning-{steps}steps-V1.0-bf16.safetensors"
    cache_config = _qwen_light_cache_config(args)
    true_cfg_scale = 1.0  # means no separate cfg for lightning models
  else:
    steps = 50 if args.num_inference_steps is None else args.num_inference_steps
    lora_weights_path = None
    lora_weight_name = None
    cache_config = None
    true_cfg_scale = 4.0

  positive_magic = {
    "en": ", Ultra HD, 4K, cinematic composition.",  # for english prompt
    "zh": ", 超清，4K，电影级构图.",  # for chinese prompt
  }
  prompt = ("A coffee shop entrance features a chalkboard sign reading "
            '"Qwen Coffee 😊 $2 per cup," with a neon light beside it '
            'displaying "通义千问". Next to it hangs a poster showing a '
            "beautiful Chinese woman, and beneath the poster is written "
            '"π≈3.1415926-53589793-23846264-33832795-02384197". '
            "Ultra HD, 4K, cinematic composition")
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Qwen/Qwen-Image-2512" if "2512" in
                               args.model.lower() else "Qwen/Qwen-Image"),
      pipeline_class=QwenImagePipeline,
      scheduler=scheduler,
      bnb_4bit_components=["text_encoder", "transformer"],
      lora_weights_path=lora_weights_path,
      lora_weights_name=lora_weight_name,
      force_fuse_lora=True,  # For parallelism compatibility
      extra_optimize_kwargs={
        "cache_config": cache_config,
      },
    ),
    input_data=ModelInput(
      prompt=prompt + positive_magic["en"],
      negative_prompt=" ",
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=true_cfg_scale,
    ),
  )


@ModelRegistry.register("qwen_image_edit", default="Qwen/Qwen-Image-Edit-2509", task=TaskType.IE2I)
@ModelRegistry.register("qwen_image_edit_lightning",
                        default="lightx2v/Qwen-Image-Lightning",
                        task=TaskType.IE2I,
                        path_slot="lora_path")
@ModelRegistry.register("qwen_image_edit_2511",
                        default="Qwen/Qwen-Image-Edit-2511",
                        task=TaskType.IE2I)
@ModelRegistry.register("qwen_image_edit_2511_lightning",
                        default="lightx2v/Qwen-Image-Edit-2511-Lightning",
                        task=TaskType.IE2I,
                        path_slot="lora_path")
def qwen_image_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImageEditPlusPipeline

  if "lightning" in args.model.lower():
    scheduler = _qwen_light_scheduler()
  else:
    scheduler = None

  if "lightning" in args.model.lower():
    # For lightning model, only 8 or 4 inference steps are supported
    steps = 8 if args.num_inference_steps is None else args.num_inference_steps
    assert steps in [8, 4]
    if "2511" in args.model.lower():
      lora_weights_path = _path("lightx2v/Qwen-Image-Edit-2511-Lightning", args, lora=True)
      lora_weight_name = f"Qwen-Image-Edit-2511-Lightning-{steps}steps-V1.0-bf16.safetensors"
    else:
      lora_weights_path = os.path.join(
        _path("lightx2v/Qwen-Image-Lightning", args, lora=True),
        "Qwen-Image-Edit-2509",
      )
      lora_weight_name = f"Qwen-Image-Edit-2509-Lightning-{steps}steps-V1.0-bf16.safetensors"
    cache_config = _qwen_light_cache_config(args)
    true_cfg_scale = 1.0  # means no separate cfg for lightning models
  else:
    steps = 50 if args.num_inference_steps is None else args.num_inference_steps
    lora_weights_path = None
    lora_weight_name = None
    cache_config = None
    true_cfg_scale = 4.0

  if "2511" in args.model.lower():
    model_path_or_name = _path("Qwen/Qwen-Image-Edit-2511", args)
  else:
    model_path_or_name = _path("Qwen/Qwen-Image-Edit-2509", args)

  if _force_use_local_data():
    image1 = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/edit2509_1.jpg"))
    image2 = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/edit2509_2.jpg"))
  else:
    image1 = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/edit2509_1.jpg")
    image2 = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/edit2509_2.jpg")

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=model_path_or_name,
      pipeline_class=QwenImageEditPlusPipeline,
      scheduler=scheduler,
      bnb_4bit_components=["text_encoder", "transformer"],
      lora_weights_path=lora_weights_path,
      lora_weights_name=lora_weight_name,
      force_fuse_lora=True,  # For parallelism compatibility
      extra_optimize_kwargs={
        "cache_config": cache_config,
      },
    ),
    input_data=ModelInput(
      prompt=("The magician bear is on the left, the alchemist bear is on the right, "
              "facing each other in the central park square."),
      negative_prompt=" ",
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=true_cfg_scale,  # 1.0 means no separate cfg for lightning models
      image=[image1, image2],
    ),
  )


@ModelRegistry.register("qwen_image_controlnet",
                        default="InstantX/Qwen-Image-ControlNet-Inpainting",
                        task=TaskType.T2I,
                        path_slot="controlnet_path",
                        base_default="Qwen/Qwen-Image")
def qwen_image_controlnet_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImageControlNetModel, QwenImageControlNetInpaintPipeline

  # make sure controlnet is on cuda to avoid device mismatch while using cpu offload
  controlnet = QwenImageControlNetModel.from_pretrained(
    _path(
      "InstantX/Qwen-Image-ControlNet-Inpainting",
      args=args,
      controlnet=True,
    ),
    torch_dtype=torch.bfloat16,
  )

  base_image_url = (
    "https://huggingface.co/InstantX/Qwen-Image-ControlNet-Inpainting/resolve/main/assets")
  control_image = load_image(f"{base_image_url}/images/image1.png").convert("RGB")
  control_mask = load_image(f"{base_image_url}/masks/mask1.png")

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Qwen/Qwen-Image"),
      pipeline_class=QwenImageControlNetInpaintPipeline,
      controlnet=controlnet,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt="一辆绿色的出租车行驶在路上",
      negative_prompt="worst quality, low quality, blurry, text, watermark, logo",
      control_image=control_image,
      control_mask=control_mask,
      controlnet_conditioning_scale=1.0,
      height=control_mask.size[1] if args.height is None else args.height,
      width=control_mask.size[0] if args.width is None else args.width,
      num_inference_steps=50,
      true_cfg_scale=4.0,
    ),
  )


@ModelRegistry.register("qwen_image_layered", default="Qwen/Qwen-Image-Layered", task=TaskType.T2I)
def qwen_image_layered_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImageLayeredPipeline

  model_name_or_path = _path("Qwen/Qwen-Image-Layered", args=args)
  if _force_use_local_data():
    image = load_image(os.path.join(CACHE_DIT_DIR,
                                    "examples/data/yarn-art-pikachu.png")).convert("RGBA")
  else:
    image = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/yarn-art-pikachu.png").convert(
        "RGBA")

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=model_name_or_path,
      pipeline_class=QwenImageLayeredPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "enable_separate_cfg": False,  # negative prompt is not used in model
      },
    ),
    input_data=ModelInput(
      image=image,
      prompt="",
      num_inference_steps=50,
      true_cfg_scale=4.0,
      layers=4,
      resolution=640,
      cfg_normalize=False,
      use_en_prompt=True,
    ),
  )
