import argparse
import os

from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


@ModelRegistry.register("glm_image", default="zai-org/GLM-Image", task=TaskType.T2I)
def glm_image_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import GlmImagePipeline

  force_refresh_step_hint = None  # Set to 1 if the 'image' parameter is used in input_data

  model_name_or_path = _path("zai-org/GLM-Image", args=args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=model_name_or_path,
      pipeline_class=GlmImagePipeline,
      bnb_4bit_components=["vision_language_encoder", "transformer"],
      extra_optimize_kwargs={
        "force_refresh_step_hint": force_refresh_step_hint,
      },
    ),
    input_data=ModelInput(
      prompt="A photo of an astronaut riding a horse on mars",
      num_inference_steps=50,
      height=1024,
      width=1024,
    ),
  )


@ModelRegistry.register("glm_image_edit", default="zai-org/GLM-Image", task=TaskType.IE2I)
def glm_image_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import GlmImagePipeline

  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  elif _force_use_local_data():
    image_url = os.path.join(CACHE_DIT_DIR, "examples/data/snow_cat.png")
    image = load_image(image_url).convert("RGB")
  else:
    image_url = "https://github.com/vipshop/cache-dit/raw/main/examples/data/snow_cat.png"
    image = load_image(image_url).convert("RGB")

  # Since 'image' parameter is used in input_data, we have set the value of
  # force_refresh_step_hint to the number of prompts x number of images
  # which is 1 x 1 = 1 here. GLM-Image will do processing for the prompt
  # and image at each pipeline inference by calling the transformer, so,
  # we need to force refresh the cached hidden states at after the
  # preprocessing done.
  force_refresh_step_hint = 1

  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  image = image.resize((width, height))

  model_name_or_path = _path("zai-org/GLM-Image", args=args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=model_name_or_path,
      pipeline_class=GlmImagePipeline,
      bnb_4bit_components=["vision_language_encoder", "transformer"],
      extra_optimize_kwargs={
        "force_refresh_step_hint": force_refresh_step_hint,
      },
    ),
    input_data=ModelInput(
      prompt=
      "Replace the background of the snow forest with an underground station featuring an automatic escalator.",
      image=[image],  # pass as a list for GLM-Image Edit
      height=height,
      width=width,
      num_inference_steps=50,
    ),
  )
