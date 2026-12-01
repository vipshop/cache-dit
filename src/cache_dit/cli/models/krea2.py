import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("krea2", default="krea/Krea-2-Turbo", task=TaskType.T2I)
def krea2_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Krea2Pipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=_path("krea/Krea-2-Turbo"),
      pipeline_class=Krea2Pipeline,
      extra_optimize_kwargs={
        "enable_separate_cfg": False,  # guidance_scale=0.0 → no CFG at runtime
      },
    ),
    input_data=ModelInput(
      prompt="A fox in the snow, detailed, vibrant colors",
      height=1024,
      width=1024,
      num_inference_steps=8,
      guidance_scale=0.0,
    ),
  )
