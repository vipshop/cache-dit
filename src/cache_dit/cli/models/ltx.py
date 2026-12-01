import argparse

from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("ltx2_t2v", default="Lightricks/LTX-2", task=TaskType.T2V)
def ltx2_t2v_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import LTX2Pipeline

  model_name_or_path = _path(
    "Lightricks/LTX-2",
    args=args,
  )
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,  # Text to Video
      model_name_or_path=model_name_or_path,
      pipeline_class=LTX2Pipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=(
        "A cinematic tracking shot through a neon-lit rainy cyberpunk street at night. "
        "Reflections shimmer on wet asphalt, holographic signs flicker, and steam rises from vents. "
        "Smooth camera motion, natural parallax, ultra-realistic detail, cinematic lighting."),
      negative_prompt=(
        "shaky, glitchy, low quality, worst quality, deformed, distorted, disfigured, motion artifacts, "
        "bad anatomy, ugly, transition, static, text, watermark"),
      height=512,
      width=768,
      num_frames=121,
      num_inference_steps=40,
      guidance_scale=4.0,
      extra_input_kwargs={
        "frame_rate": 24.0,
      },
    ),
  )


@ModelRegistry.register("ltx2_i2v", default="Lightricks/LTX-2", task=TaskType.I2V)
def ltx2_i2v_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import LTX2ImageToVideoPipeline

  model_name_or_path = _path(
    "Lightricks/LTX-2",
    args=args,
  )

  height = 512 if args.height is None else args.height
  width = 768 if args.width is None else args.width
  if args.image_path is not None:
    image = load_image(args.image_path)
  else:
    image = load_image(
      "https://huggingface.co/datasets/a-r-r-o-w/tiny-meme-dataset-captioned/resolve/main/images/8.png"
    )
  image = image.resize((width, height))

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.I2V,  # Image to Video
      model_name_or_path=model_name_or_path,
      pipeline_class=LTX2ImageToVideoPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=("A young girl stands calmly in the foreground, looking directly at the camera, "
              "as a house fire rages in the background."),
      negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted",
      image=image,
      height=height,
      width=width,
      num_frames=121,
      num_inference_steps=40,
      guidance_scale=4.0,
      extra_input_kwargs={
        "frame_rate": 24.0,
      },
    ),
  )
