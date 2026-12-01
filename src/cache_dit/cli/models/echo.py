import argparse
from typing import Any, Optional

import torch

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


def _echo_dmd_steps() -> int:
  """Return the number of denoising steps the released Echo DMD schedule runs.

  :returns: `len(sigmas) - 1`, or 8 when the schedule cannot be imported.
  """
  try:
    from diffusers.modular_pipelines.echo.denoise import DEFAULT_ECHO_SIGMAS

    return len(DEFAULT_ECHO_SIGMAS) - 1
  except ImportError:
    return 8


def _echo_cache_config(
  args: argparse.Namespace,
  steps: int,
) -> Optional[DBCacheConfig]:
  """DBCache config for Echo (JoyAI-Echo).

  Echo is guidance-free and runs one transformer forward per stochastic DMD step, so
  `enable_separate_cfg` stays False. The released schedule is only 8 steps, so the default warmup
  would leave nothing to reuse.

  :param args: CLI arguments.
  :param steps: Denoising steps the DMD schedule runs.
  :returns: The DBCache config, or None when caching is disabled.
  """

  if not args.cache:
    return None
  return DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=min(args.max_warmup_steps, 2),
    num_inference_steps=steps,
    enable_separate_cfg=False,
    residual_diff_threshold=args.residual_diff_threshold,
    max_cached_steps=args.max_cached_steps,
    max_continuous_cached_steps=args.max_continuous_cached_steps,
  )


_ECHO_PROMPT = (
  "A cinematic dialogue scene in a quiet cafe: warm afternoon light falls through the "
  "window, steam rises from a cup on the table, and the camera slowly pushes in.")


def _echo_post_init_hook(pipe: Any) -> None:
  """Report Echo's native container rate to the video writer.

  :param pipe: The loaded Echo modular pipeline.
  """
  # A modular pipeline exposes no `fps`, and `encode_video` would fall back to 8 fps, which makes the
  # saved clip play at a third of the rate it was generated for.
  pipe.fps = 25.0


@ModelRegistry.register("echo_t2va", default="jdopensource/JoyAI-Echo", task=TaskType.T2VA)
def echo_t2va_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Echo (JoyAI-Echo) text-to-video+audio model.

  Echo is a modular pipeline whose DMD schedule is fixed at 8 sigma steps, so
  `num_inference_steps` is not forwarded. Its text encoder lives in the gated
  `google/gemma-3-12b-it` repo instead of the checkpoint, hence the load override.

  :param args: CLI arguments.
  :returns: The Echo t2va model.
  """
  from diffusers import EchoModularPipeline

  gemma_dir = _path("google/gemma-3-12b-it")
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2VA,
      model_name_or_path=_path("jdopensource/JoyAI-Echo", args),
      pipeline_class=EchoModularPipeline,
      bnb_4bit_components=[],  # ignored: modular pipelines take no quantization_config
      # The reference parity recipe keeps `audio_vae` in float32.
      modular_component_dtypes={
        "default": torch.bfloat16,
        "audio_vae": torch.float32,
      },
      modular_load_overrides={
        # The checkpoint points its text encoder at the gated `google/gemma-3-12b-it`; both entries
        # have to be redirected together, otherwise the tokenizer and the embeddings disagree.
        "pretrained_model_name_or_path": {
          "text_encoder": gemma_dir,
          "tokenizer": gemma_dir,
        },
        # The spec leaves `subfolder=None`, which transformers cannot join onto a local path.
        "subfolder": {
          "text_encoder": "",
          "tokenizer": "",
        },
      },
      post_init_hook=_echo_post_init_hook,
      extra_optimize_kwargs={
        "cache_config": _echo_cache_config(args, _echo_dmd_steps()),
      },
    ),
    input_data=ModelInput(
      prompt=_ECHO_PROMPT,
      height=384,
      width=640,
      num_frames=121,
      use_num_inference_steps=False,
      extra_input_kwargs={
        "frame_rate": 25.0,
        "model_frame_rate": 24.0,
      },
    ),
  )
