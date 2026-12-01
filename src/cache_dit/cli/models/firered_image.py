import argparse
import os

from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


@ModelRegistry.register("firered_image_edit_1.0",
                        default="FireRedTeam/FireRed-Image-Edit-1.0",
                        task=TaskType.IE2I)
@ModelRegistry.register("firered_image_edit_1.1",
                        default="FireRedTeam/FireRed-Image-Edit-1.1",
                        task=TaskType.IE2I)
def firered_image_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImageEditPlusPipeline

  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  elif _force_use_local_data():
    image = load_image(os.path.join(CACHE_DIT_DIR,
                                    "examples/data/firered_edit_example.png")).convert("RGB")
  else:
    image = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/firered_edit_example.png"
    ).convert("RGB")

  if args.input_height is not None and args.input_width is not None:
    image = image.resize((args.input_width, args.input_height))

  if args.model.lower() == "firered_image_edit_1.1":
    model_name_or_path = _path("FireRedTeam/FireRed-Image-Edit-1.1", args=args)
  else:
    model_name_or_path = _path("FireRedTeam/FireRed-Image-Edit-1.0", args=args)

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=model_name_or_path,
      pipeline_class=QwenImageEditPlusPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=("在书本封面Python的下方，添加一行英文文字2nd Edition"),
      negative_prompt=" ",
      height=1024,
      width=1024,
      seed=43,
      gen_device="cuda",  # align with the official model.
      num_inference_steps=40,
      true_cfg_scale=4.0,
      image=[image],
    ),
  )
