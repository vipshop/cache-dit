import argparse

import torch

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("skyreels_v2",
                        default="Skywork/SkyReels-V2-T2V-14B-720P-Diffusers",
                        task=TaskType.T2V)
def skyreels_v2_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import AutoModel, SkyReelsV2Pipeline, UniPCMultistepScheduler

  model_name_or_path = _path(
    "Skywork/SkyReels-V2-T2V-14B-720P-Diffusers",
    args=args,
  )
  vae = AutoModel.from_pretrained(
    model_name_or_path if args.model_path is None else args.model_path,
    subfolder="vae",
    torch_dtype=torch.float32,
  )  # Use float32 VAE to reduce video generation artifacts

  def post_init_hook(pipe: SkyReelsV2Pipeline, **kwargs):
    flow_shift = 8.0  # 8.0 for T2V, 5.0 for I2V
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config,
                                                         flow_shift=flow_shift)
    logger.info(f"Set UniPCMultistepScheduler with flow_shift={flow_shift} "
                f"for {pipe.__class__.__name__}.")

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,  # Text to Video
      model_name_or_path=model_name_or_path,
      pipeline_class=SkyReelsV2Pipeline,
      vae=vae,
      post_init_hook=post_init_hook,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=("A cat and a dog baking a cake together in a kitchen. The cat is "
              "carefully measuring flour, while the dog is stirring the batter "
              "with a wooden spoon. The kitchen is cozy, with sunlight streaming "
              "through the window."),
      height=720,
      width=1280,
      num_frames=21,
      num_inference_steps=50,
    ),
  )
