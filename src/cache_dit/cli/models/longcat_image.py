import argparse

from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("longcat_image", default="meituan-longcat/LongCat-Image", task=TaskType.T2I)
def longcat_image_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import LongCatImagePipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("meituan-longcat/LongCat-Image"),
      pipeline_class=LongCatImagePipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=
      ("A young Asian woman wearing a yellow knit sweater paired with a white necklace. "
       "Her hands rest on her knees, with a serene expression. The background features a "
       "rough brick wall, with warm afternoon sunlight casting upon her, creating a tranquil "
       "and cozy atmosphere. The shot uses a medium-distance perspective, highlighting her "
       "demeanor and the details of her attire. Soft lighting illuminates her face, emphasizing "
       "her facial features and the texture of her accessories, adding depth and warmth to the image. "
       "The overall composition is simple and elegant, with the brick wall's texture complementing "
       "the interplay of sunlight and shadows, showcasing the character's grace and composure."),
      height=1024,
      width=1024,
      num_inference_steps=50,
      guidance_scale=4.5,
    ),
  )


@ModelRegistry.register("longcat_image_edit",
                        default="meituan-longcat/LongCat-Image-Edit",
                        task=TaskType.IE2I)
def longcat_image_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import LongCatImageEditPipeline

  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  else:
    image_url = (
      "https://huggingface.co/meituan-longcat/LongCat-Image-Edit/resolve/main/assets/test.png")
    image = load_image(image_url).convert("RGB")

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=_path("meituan-longcat/LongCat-Image-Edit"),
      pipeline_class=LongCatImageEditPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=("Turn the cat into a dog"),
      negative_prompt="",
      num_inference_steps=50,
      guidance_scale=4.5,
      image=image,
    ),
  )
