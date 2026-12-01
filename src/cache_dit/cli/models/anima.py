import argparse
from typing import Optional

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


def _anima_cache_config(
  args: argparse.Namespace,
  steps: int,
) -> Optional[DBCacheConfig]:
  """DBCache config for the Anima (Cosmos Predict2 backbone) t2i pipeline.

  Anima samples with classifier-free guidance (the modular guider component holds
  `guidance_scale=4.0`, i.e. a conditional and an unconditional forward per step), so
  `enable_separate_cfg` stays True. The uniform 28-block stack recomputes its first block
  every step (`Fn_compute_blocks=1`) to keep the cached residuals anchored. The residual
  threshold is the generic CLI default (0.12), tuned against this model's 30-step
  schedule; the model card's 50-step default moves less per step and only caches more.

  :param args: CLI arguments.
  :param steps: Denoising steps the pipeline will actually run.
  :returns: The DBCache config, or None when caching is disabled.
  """
  if not args.cache:
    return None
  # A model-provided cache config normally overrides the CLI knobs, so `--ws` would be
  # silently ignored. Honour an explicit value and fall back to the tuned default otherwise
  # (8 is the `--ws` CLI default).
  warmup = args.max_warmup_steps if args.max_warmup_steps != 8 else min(4, max(1, steps // 4))
  return DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=warmup,
    num_inference_steps=steps,
    enable_separate_cfg=True,
    residual_diff_threshold=args.residual_diff_threshold,
  )


_ANIMA_PROMPT = ("A front-facing portrait of a lion in the golden savanna at sunset, detailed fur, "
                 "cinematic lighting, photorealistic")
_ANIMA_NEGATIVE_PROMPT = "blurry, low quality, watermark, text, deformed"


@ModelRegistry.register("anima",
                        default="circlestone-labs/Anima-Base-v1.0-Diffusers",
                        task=TaskType.T2I)
def anima_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import AnimaModularPipeline

  # 30 steps instead of the 50-step default keeps the benchmark matrix comparable across
  # configs; height/width must be multiples of 16 (vae_scale_factor * patch).
  steps = 30 if args.num_inference_steps is None else args.num_inference_steps
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("circlestone-labs/Anima-Base-v1.0-Diffusers", args),
      pipeline_class=AnimaModularPipeline,
      bnb_4bit_components=[],  # ignored: modular pipelines take no quantization_config
      # The repo ships `modular_model_index.json`, so `from_pretrained` resolves the blocks
      # and no `modular_blocks_factory` is needed.
      # Guidance lives in the modular guider component (guidance_scale=4.0 by default):
      # `ModularPipeline.__call__` does not route a `guidance_scale` input into it.
      extra_optimize_kwargs={
        "cache_config": _anima_cache_config(args, steps),
      },
    ),
    input_data=ModelInput(
      prompt=_ANIMA_PROMPT,
      negative_prompt=_ANIMA_NEGATIVE_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
    ),
  )
