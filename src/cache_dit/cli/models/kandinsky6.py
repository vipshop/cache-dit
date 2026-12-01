import argparse
from typing import Any, Optional

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

_KANDINSKY6_PROMPT = ("A cinematic close-up of a glass teapot on a wooden table, steam curling "
                      "upward in warm afternoon light, the quiet hiss of the kettle in the "
                      "background")

# The distilled checkpoint runs `PiflowScheduler`, which requires guidance_scale=1.0 and therefore
# exactly one transformer forward per step.
_KANDINSKY6_DEFAULT_STEPS = 16


def _kandinsky6_cache_config(
  args: argparse.Namespace,
  steps: int,
) -> Optional[DBCacheConfig]:
  """DBCache config for the distilled Kandinsky 6.0 TI2VA pipeline.

  The distilled checkpoint is guidance-free (`guidance_scale=1.0`), so `enable_separate_cfg` must be
  False: with the pipeline default of 5.0 left in place cache-dit pairs two consecutive forwards
  into one step and almost nothing is cached. 16 steps leaves little room, hence the short warmup.

  :param args: CLI arguments.
  :param steps: Denoising steps the pipeline will actually run.
  :returns: The DBCache config, or None when caching is disabled.
  """
  if not args.cache:
    return None
  return DBCacheConfig(
    Fn_compute_blocks=1,
    # The CP planner gathers the video stream on the last block's output, so a CP run needs at
    # least one tail block; keep it here as well so the two paths share one config.
    Bn_compute_blocks=1,
    max_warmup_steps=min(args.max_warmup_steps, 4),
    num_inference_steps=steps,
    enable_separate_cfg=False,
    residual_diff_threshold=args.residual_diff_threshold,
    max_cached_steps=args.max_cached_steps,
    max_continuous_cached_steps=args.max_continuous_cached_steps,
  )


def _kandinsky6_post_init_hook(pipe: Any) -> None:
  """Report Kandinsky 6.0's native frame rate to the video writer.

  :param pipe: The loaded pipeline.
  """
  # `__call__` defaults to `frame_rate=24.0`, and the writer falls back to 8 fps without this.
  pipe.fps = 24.0


@ModelRegistry.register(
  "kandinsky6_ti2va",
  default="kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers",
  task=TaskType.T2VA,
)
def kandinsky6_ti2va_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Kandinsky 6.0 text-to-video+audio model (distilled 5s checkpoint).

  The released distilled recipe is 16 steps at `guidance_scale=1.0`. 512×768×121 frames is the
  pipeline default canvas; the verification runs in this repo shrink it further, so pass
  `--height/--width/--num-frames` when the whole matrix has to stay under the time budget.

  :param args: CLI arguments.
  :returns: The Kandinsky 6.0 t2va model.
  """
  from diffusers import Kandinsky6TI2VAPipeline

  steps = _KANDINSKY6_DEFAULT_STEPS if args.num_inference_steps is None else args.num_inference_steps
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2VA,
      model_name_or_path=_path("kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers", args),
      pipeline_class=Kandinsky6TI2VAPipeline,
      post_init_hook=_kandinsky6_post_init_hook,
      extra_optimize_kwargs={
        "cache_config": _kandinsky6_cache_config(args, steps),
      },
    ),
    input_data=ModelInput(
      prompt=_KANDINSKY6_PROMPT,
      height=512,
      width=768,
      num_frames=121,
      num_inference_steps=steps,
      guidance_scale=1.0,
      extra_input_kwargs={
        "frame_rate": 24.0,
      },
    ),
  )
