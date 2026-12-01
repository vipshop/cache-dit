import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

_MOSS_IMAGE_PROMPT = "A wide view of a refrigerator beside a kitchen counter with a fruit bowl."


def _moss_image_model(args: argparse.Namespace, default: str) -> ModelAdapter:
  """Build a MOSS-Image model; SFT and Base differ only by checkpoint.

  Caching assumes one `transformer.forward()` per CFG branch, so `guidance_scale` must stay above 1
  (`do_cfg=True`) and `num_images_per_prompt` at 1; SLG is not part of the cached path.

  :param args: Parsed CLI arguments.
  :param default: Default checkpoint id or path of the variant.
  :returns: The configured model.
  """
  from ...models.pipelines.moss_image import MOSSImagePipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=_path(default, args=args),
      pipeline_class=MOSSImagePipeline,
    ),
    input_data=ModelInput(
      prompt=_MOSS_IMAGE_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=50,
      guidance_scale=3.0,
      extra_input_kwargs={
        # Default CFG recipe of the release: skip block 22 in the negative branch.
        "uncond_skip_layers": [22],
      },
    ),
  )


@ModelRegistry.register("moss_image_sft", default="OpenMOSS-Team/MOSS-Image-SFT", task=TaskType.T2I)
def moss_image_sft_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  return _moss_image_model(args, "OpenMOSS-Team/MOSS-Image-SFT")


@ModelRegistry.register("moss_image_base",
                        default="OpenMOSS-Team/MOSS-Image-Base",
                        task=TaskType.T2I)
def moss_image_base_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  return _moss_image_model(args, "OpenMOSS-Team/MOSS-Image-Base")
