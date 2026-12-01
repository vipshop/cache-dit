import argparse
import os

from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


@ModelRegistry.register("joy_image_edit",
                        default="jdopensource/JoyAI-Image-Edit-Diffusers",
                        task=TaskType.IE2I)
def joy_image_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import JoyImageEditPipeline

  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  elif _force_use_local_data():
    image = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/joy_test.png")).convert("RGB")
  else:
    image = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/joy_test.png").convert("RGB")

  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  image = image.resize((width, height))

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,
      model_name_or_path=_path("jdopensource/JoyAI-Image-Edit-Diffusers"),
      pipeline_class=JoyImageEditPipeline,
    ),
    input_data=ModelInput(
      prompt="Remove the construction structure from the top of the crane.",
      height=height,
      width=width,
      num_inference_steps=40,
      guidance_scale=4.0,
      image=image,
    ),
  )
