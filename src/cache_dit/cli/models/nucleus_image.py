import argparse
from typing import Optional

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

_NUCLEUS_IMAGE_PROMPT = ("A studio photograph of an orange cat holding a wooden sign that says "
                         "hello world, soft window light, shallow depth of field")


def _nucleus_image_cache_config(
  args: argparse.Namespace,
  steps: int,
) -> Optional[DBCacheConfig]:
  """DBCache config for the NucleusMoE-Image t2i pipeline.

  The pipeline samples with classifier-free guidance (`guidance_scale=4.0`), i.e. a conditional and
  an unconditional forward per step, so `enable_separate_cfg` stays True. The stack mixes three
  dense blocks with 29 MoE blocks but every block shares one I/O contract, so a single
  `Fn_compute_blocks=1` prologue anchors the cached residuals well enough.

  :param args: CLI arguments.
  :param steps: Denoising steps the pipeline will actually run.
  :returns: The DBCache config, or None when caching is disabled.
  """
  if not args.cache:
    return None
  warmup = args.max_warmup_steps if args.max_warmup_steps != 8 else min(4, max(1, steps // 4))
  return DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=warmup,
    num_inference_steps=steps,
    enable_separate_cfg=True,
    residual_diff_threshold=args.residual_diff_threshold,
  )


@ModelRegistry.register("nucleus_image", default="NucleusAI/Nucleus-Image", task=TaskType.T2I)
def nucleus_image_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """NucleusMoE-Image text-to-image model.

  28 steps instead of the model card's 50 keeps the benchmark matrix affordable; height/width must
  be multiples of `vae_scale_factor * patch_size` (16) and 1024² gives 4096 image tokens, which
  divides by the CP sizes used in the tests.

  :param args: CLI arguments.
  :returns: The NucleusMoE-Image t2i model.
  """
  from diffusers import NucleusMoEImagePipeline

  steps = 28 if args.num_inference_steps is None else args.num_inference_steps
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=_path("NucleusAI/Nucleus-Image", args),
      pipeline_class=NucleusMoEImagePipeline,
      extra_optimize_kwargs={
        "cache_config": _nucleus_image_cache_config(args, steps),
      },
    ),
    input_data=ModelInput(
      prompt=_NUCLEUS_IMAGE_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
      guidance_scale=4.0,
    ),
  )
