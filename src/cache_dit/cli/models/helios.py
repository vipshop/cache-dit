import argparse

import torch

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("helios_t2v", default="BestWishYsh/Helios-Base", task=TaskType.T2V)
def helios_t2v_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import HeliosPipeline, AutoencoderKLWan
  from ...platforms import current_platform

  model_name_or_path = _path("BestWishYsh/Helios-Base", args=args)
  vae = AutoencoderKLWan.from_pretrained(model_name_or_path,
                                         subfolder="vae",
                                         torch_dtype=torch.float32)

  num_frames = 49  # < Hopper (Ada, Ampere)
  if current_platform.device_type == "cuda":
    if current_platform.get_device_capability() >= (9, 0):
      num_frames = 132  # >= Hopper

  num_inference_steps = 50 if args.num_inference_steps is None else args.num_inference_steps
  # update cache context per num_inference_steps (e.g, 50) since Helios will split the num_frames
  # into multiple chunks and do multiple passes of transformer denoise loop, and the cache context
  # should be refreshed at the end of each loop to ensure the previous cache will never be used
  # in the next loop.
  force_refresh_step_hint = num_inference_steps
  # repeat the same hint for multiple passes of transformer denoise loop
  force_refresh_step_policy = "repeat"  # 'once' or 'repeat'

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,  # Text to Video
      model_name_or_path=model_name_or_path,
      pipeline_class=HeliosPipeline,
      vae=vae,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "force_refresh_step_hint": force_refresh_step_hint,
        "force_refresh_step_policy": force_refresh_step_policy,
      },
    ),
    input_data=ModelInput(
      prompt=(
        "A cat and a dog baking a cake together in a kitchen. The cat is "
        "carefully measuring flour, while the dog is stirring the batter with a wooden spoon. "
        "The kitchen is cozy, with sunlight streaming through the window."),
      negative_prompt=(
        "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
        "images, static, overall gray, worst quality, low quality, JPEG compression residue, "
        "ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, "
        "disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, "
        "many people in the background, walking backwards"),
      height=384,
      width=640,
      num_frames=num_frames,
      num_inference_steps=num_inference_steps,
      guidance_scale=5.0,
    ),
  )


@ModelRegistry.register("helios_t2v_distill",
                        default="BestWishYsh/Helios-Distilled",
                        task=TaskType.T2V)
def helios_t2v_distill_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import HeliosPyramidPipeline, AutoencoderKLWan
  from ...platforms import current_platform

  assert args.num_inference_steps is None, (
    "Helios Distilled model should use the default pyramid_num_inference_steps_list "
    "which is [2,2,2] for better performance. Please do not set num_inference_steps for "
    "this model since it will break the step hint logic and lead to worse performance.")

  model_name_or_path = _path("BestWishYsh/Helios-Distilled", args=args)
  vae = AutoencoderKLWan.from_pretrained(model_name_or_path,
                                         subfolder="vae",
                                         torch_dtype=torch.float32)

  num_frames = 49  # < Hopper (Ada, Ampere)
  if current_platform.device_type == "cuda":
    if current_platform.get_device_capability() >= (9, 0):
      num_frames = 132  # >= Hopper

  force_refresh_step_hint = 2
  # repeat the same hint for multiple passes of transformer denoise loop
  force_refresh_step_policy = "repeat"  # 'once' or 'repeat'

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,  # Text to Video
      model_name_or_path=model_name_or_path,
      pipeline_class=HeliosPyramidPipeline,
      vae=vae,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "force_refresh_step_hint": force_refresh_step_hint,
        "force_refresh_step_policy": force_refresh_step_policy,
        "enable_seperate_cfg": False,  # For distilled models (guidance_scale=1.0).
      },
    ),
    input_data=ModelInput(
      prompt=(
        "A cat and a dog baking a cake together in a kitchen. The cat is "
        "carefully measuring flour, while the dog is stirring the batter with a wooden spoon. "
        "The kitchen is cozy, with sunlight streaming through the window."),
      negative_prompt=(
        "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
        "images, static, overall gray, worst quality, low quality, JPEG compression residue, "
        "ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, "
        "disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, "
        "many people in the background, walking backwards"),
      height=384,
      width=640,
      num_frames=num_frames,
      guidance_scale=1.0,
      gen_device="cuda",  # align with the official model.
      extra_input_kwargs={
        "pyramid_num_inference_steps_list": [2, 2, 2],
        "is_amplify_first_chunk": True,
      },
    ),
  )
