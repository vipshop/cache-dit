import argparse
import os
from typing import Optional

import PIL.Image
from diffusers.utils import load_image

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


@ModelRegistry.register("bria_fibo", default="briaai/FIBO", task=TaskType.T2I)
def bria_fibo_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import BriaFiboPipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=_path("briaai/FIBO"),
      pipeline_class=BriaFiboPipeline,
    ),
    input_data=ModelInput(
      prompt="A cat holding a sign that says hello world",
      height=1024,
      width=1024,
      num_inference_steps=28,
      guidance_scale=5,
    ),
  )


def _bria_fibo2_cache_config(
  args: argparse.Namespace,
  steps: int,
  enable_separate_cfg: bool,
) -> Optional[DBCacheConfig]:
  """DBCache config for Bria Fibo 2.0.

  `Fibo-2.0-dev` runs classifier-free guidance (guidance 5, two transformer forwards per step) and
  needs the separate-CFG bookkeeping; the distilled `Fibo-2.0-edit-turbo` samples without guidance
  in 4 steps and must turn it off, otherwise every step only counts as half a step.

  :param args: CLI arguments.
  :param steps: Denoising steps the pipeline will actually run.
  :param enable_separate_cfg: Whether the checkpoint runs cond/uncond in separate forwards.
  :returns: The DBCache config, or None when caching is disabled.
  """

  if not args.cache:
    return None
  return DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=min(args.max_warmup_steps, max(1, steps // 4)),
    num_inference_steps=steps,
    enable_separate_cfg=enable_separate_cfg,
    residual_diff_threshold=args.residual_diff_threshold,
    max_cached_steps=args.max_cached_steps,
    max_continuous_cached_steps=args.max_continuous_cached_steps,
  )


def _bria_fibo2_input_image(args: argparse.Namespace) -> PIL.Image.Image:
  """Load (and resize) the image both Fibo 2.0 edit models run on.

  :param args: CLI arguments, `--image-path` overrides the bundled sample.
  :returns: The edit source image at the requested output resolution.
  """
  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  elif _force_use_local_data():
    image = load_image(os.path.join(CACHE_DIT_DIR,
                                    "examples/data/yarn-art-pikachu.png")).convert("RGB")
  else:
    image = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/yarn-art-pikachu.png").convert(
        "RGB")
  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  return image.resize((width, height))


@ModelRegistry.register("bria_fibo2", default="briaai/Fibo-2.0-dev", task=TaskType.IE2I)
def bria_fibo2_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Bria Fibo 2.0 image edit model (full 30-step, guidance 5 checkpoint).

  :param args: CLI arguments.
  :returns: The Fibo 2.0 edit model.
  """
  from diffusers import BriaFibo2Pipeline

  steps = 30 if args.num_inference_steps is None else args.num_inference_steps
  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,
      model_name_or_path=_path("briaai/Fibo-2.0-dev", args),
      pipeline_class=BriaFibo2Pipeline,
      extra_optimize_kwargs={
        "cache_config": _bria_fibo2_cache_config(args, steps, enable_separate_cfg=True),
      },
    ),
    input_data=ModelInput(
      prompt="Make the background a snowy forest",
      height=height,
      width=width,
      num_inference_steps=steps,
      guidance_scale=5.0,
      image=_bria_fibo2_input_image(args),
    ),
  )


@ModelRegistry.register("bria_fibo2_turbo",
                        default="briaai/Fibo-2.0-edit-turbo",
                        task=TaskType.IE2I)
def bria_fibo2_turbo_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Bria Fibo 2.0 distilled edit model (4 steps, guidance 1).

  :param args: CLI arguments.
  :returns: The Fibo 2.0 turbo edit model.
  """
  from diffusers import BriaFibo2Pipeline

  steps = 4 if args.num_inference_steps is None else args.num_inference_steps
  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,
      model_name_or_path=_path("briaai/Fibo-2.0-edit-turbo", args),
      pipeline_class=BriaFibo2Pipeline,
      extra_optimize_kwargs={
        "cache_config": _bria_fibo2_cache_config(args, steps, enable_separate_cfg=False),
      },
    ),
    input_data=ModelInput(
      prompt="Make the background a snowy forest",
      height=height,
      width=width,
      num_inference_steps=steps,
      guidance_scale=1.0,
      image=_bria_fibo2_input_image(args),
    ),
  )
