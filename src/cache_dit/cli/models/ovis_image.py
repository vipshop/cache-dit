import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("ovis_image", default="AIDC-AI/Ovis-Image-7B", task=TaskType.T2I)
def ovis_image_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import OvisImagePipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("AIDC-AI/Ovis-Image-7B"),
      pipeline_class=OvisImagePipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=(
        'A creative 3D artistic render where the text "OVIS-IMAGE" is written in a bold, '
        "expressive handwritten brush style using thick, wet oil paint. The paint is a mix "
        "of vibrant rainbow colors (red, blue, yellow) swirling together like toothpaste "
        "or impasto art. You can see the ridges of the brush bristles and the glossy, wet "
        "texture of the paint. The background is a clean artist's canvas. Dynamic lighting "
        "creates soft shadows behind the floating paint strokes. Colorful, expressive, tactile "
        "texture, 4k detail."),
      height=1024,
      width=1024,
      num_inference_steps=25,
      guidance_scale=5.0,  # has separate cfg for ovis image
    ),
  )
