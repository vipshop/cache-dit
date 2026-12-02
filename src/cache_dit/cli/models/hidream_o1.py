import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

_HIDREAM_O1_IMAGE_PROMPT = ("A vintage travel poster of a mountain lake at sunrise, layered "
                            "silhouettes of pine trees in the foreground, and the words "
                            "\"SUNRISE LAKE\" printed in bold serif letters at the bottom")


@ModelRegistry.register("hidream_o1_image",
                        default="HiDream-ai/HiDream-O1-Image",
                        task=TaskType.T2I)
def hidream_o1_image_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """HiDream-O1-Image text-to-image model.

  Defaults follow the release recipe: 2048x2048, 50 steps, CFG 5.0 with the empty-ish `" "`
  unconditional prompt. The pipeline snaps a requested size to the closest trained aspect ratio;
  pass `--extra-input-kwargs "{'snap_resolution': False}"` to render an arbitrary multiple of 32.

  The model is pixel-space and embeds its own token ids, so there is no VAE and no text encoder to
  shard: `vae=true` / `text=true` in `--parallel-config` cannot work and are rejected here instead
  of being silently ignored.

  :param args: Parsed CLI arguments.
  :param kwargs: Unused extra keyword arguments.
  :returns: The configured model.
  """
  from ...models.pipelines.hidream_o1_image import HiDreamO1ImagePipeline

  if getattr(args, "parallel_text_encoder", False):
    raise NotImplementedError("HiDream-O1-Image embeds its own token ids: it has no text encoder, "
                              "so `text=true` in `--parallel-config` is not applicable.")
  if getattr(args, "parallel_vae", False):
    raise NotImplementedError("HiDream-O1-Image is pixel-space: it has no VAE, so `vae=true` in "
                              "`--parallel-config` is not applicable.")
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=_path("HiDream-ai/HiDream-O1-Image", args=args),
      pipeline_class=HiDreamO1ImagePipeline,
    ),
    input_data=ModelInput(
      prompt=_HIDREAM_O1_IMAGE_PROMPT,
      height=2048,
      width=2048,
      num_inference_steps=50,
      guidance_scale=5.0,
    ),
  )
