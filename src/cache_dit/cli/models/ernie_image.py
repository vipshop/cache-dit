import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("ernie_image", default="baidu/ERNIE-Image", task=TaskType.T2I)
def ernie_image_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import ErnieImagePipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=_path("baidu/ERNIE-Image"),
      pipeline_class=ErnieImagePipeline,
    ),
    input_data=ModelInput(
      prompt="一只黑白相间的中华田园犬",
      height=1024,
      width=1024,
      num_inference_steps=50,
      guidance_scale=4.0,
      extra_input_kwargs={
        "use_pe": False,
      },
    ),
  )


@ModelRegistry.register("ernie_image_turbo", default="baidu/ERNIE-Image-Turbo", task=TaskType.T2I)
def ernie_image_turbo_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import ErnieImagePipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=_path("baidu/ERNIE-Image-Turbo"),
      pipeline_class=ErnieImagePipeline,
    ),
    input_data=ModelInput(
      prompt="一只黑白相间的中华田园犬",
      height=1024,
      width=1024,
      num_inference_steps=8,
      guidance_scale=1.0,
      extra_input_kwargs={
        "use_pe": False,
      },
    ),
  )
