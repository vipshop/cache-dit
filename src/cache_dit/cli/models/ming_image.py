import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


def _ming_image_model(args: argparse.Namespace, layered: bool) -> ModelAdapter:
  from ...models.pipelines.ming_image import MingImagePipeline

  default = ("inclusionAI/Ming-Image-0.1-Design-Layer"
             if layered else "inclusionAI/Ming-Image-0.1-Design")
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I if layered else TaskType.T2I,
      model_name_or_path=_path(default, args=args),
      pipeline_class=MingImagePipeline,
      preserve_image_list=layered,
      extra_optimize_kwargs={"enable_separate_cfg": False},
    ),
    input_data=ModelInput(
      prompt=(
        "Decompose this design into 4 editable RGBA layers." if layered else
        "A minimal transparent sticker of a red paper airplane, centered on a blank background."),
      height=1024,
      width=1024,
      num_inference_steps=12,
      guidance_scale=2.0 if layered else 1.0,
      keep_alpha=True,
      skip_image_resize=True,
      extra_input_kwargs={"num_layers": 4} if layered else {},
    ),
  )


@ModelRegistry.register("ming_image_design",
                        default="inclusionAI/Ming-Image-0.1-Design",
                        task=TaskType.T2I)
def ming_image_design_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  return _ming_image_model(args, layered=False)


@ModelRegistry.register("ming_image_design_layer",
                        default="inclusionAI/Ming-Image-0.1-Design-Layer",
                        task=TaskType.IE2I)
def ming_image_design_layer_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  return _ming_image_model(args, layered=True)
