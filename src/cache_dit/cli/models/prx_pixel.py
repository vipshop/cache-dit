import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("prx_pixel", default="Photoroom/prxpixel-t2i", task=TaskType.T2I)
def prx_pixel_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import PRXPixelPipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=_path("Photoroom/prxpixel-t2i", args=args),
      pipeline_class=PRXPixelPipeline,
      extra_optimize_kwargs={
        "enable_separate_cfg": False,  # CFG is batch-concatenated, single forward
      },
    ),
    input_data=ModelInput(
      prompt="A front-facing portrait of a lion in the golden savanna at sunset.",
      height=1024,
      width=1024,
      num_inference_steps=28,
      guidance_scale=5.0,
    ),
  )
