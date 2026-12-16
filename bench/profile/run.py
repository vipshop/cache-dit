"""Profile registered pipelines without adding instrumentation to the generate CLI."""

import importlib
import sys
import time
from contextlib import ExitStack, nullcontext

import numpy as np
import torch

from cache_dit import ProfilerContext, summary
from cache_dit.cli.registers import (
  ModelOutput,
  ModelRegistry,
  TaskType,
  _AUDIO_TASKS,
  _AUDIO_VIDEO_TASKS,
  _VIDEO_TASKS,
  parse_audio_output,
  parse_audio_video_output,
)
from cache_dit.cli.utils import (
  MemoryTracker,
  get_args as get_base_args,
  maybe_apply_optimization,
  maybe_destroy_distributed,
  maybe_finalize_deferred_svdq_pipe_move,
  maybe_postprocess_args,
  strify,
)
from cache_dit.logger import init_logger
from cache_dit.platforms import current_platform
from cache_dit.profile.nvtx import LayerwiseNvtxMarker, nvtx_scope
from cache_dit.utils import iter_transformer_modules

logger = init_logger(__name__)


def get_args(parse=True):
  """Extend the existing model parser with standalone profiling options.

  :param parse: Parse command-line arguments or return the parser.
  :returns: Processed arguments or an independent parser.
  """
  parser = get_base_args(parse=False)
  parser.add_argument("model", choices=ModelRegistry.list_models())
  parser.add_argument(
    "--model-factory",
    "--example-factory",
    dest="model_factory",
    help=("Optional module:function that creates a ModelAdapter from the parsed arguments; "
          "the example-named flag is a deprecated alias."),
  )
  parser.add_argument(
    "--profile-collector",
    choices=["torch", "nsys"],
    default="torch",
    help="Use Torch export or CUDA gates for an external Nsight Systems session",
  )
  parser.add_argument(
    "--profile-ranges",
    default="all",
    help="Whole request ('all') or inclusive denoising steps (e.g. '0-2,8-10')",
  )
  parser.add_argument(
    "--no-profile-with-stack",
    dest="profile_with_stack",
    action="store_false",
    help="Collect an operator/kernel timeline without Python stacks",
  )
  parser.add_argument(
    "--nvtx",
    action="store_true",
    help="Enable stage NVTX annotations after warmup, independently of --profile",
  )
  parser.add_argument(
    "--layerwise-nvtx",
    action="store_true",
    help="Enable stage and transformer module NVTX annotations after warmup",
  )
  return maybe_postprocess_args(parser.parse_args()) if parse else parser


def run(model):
  """Own the profiling lifecycle while reusing the model's model and media helpers.

  :param model: Registered model with its ordinary initialization and input configuration.
  """
  args = model.args
  pipe = None
  try:
    model.check_valid()
    input_kwargs, extra_optimize_kwargs = model.prepare_input_data()
    start_time = time.time()
    pipe = model.init_config.get_pipe(args)
    load_time = time.time() - start_time
    maybe_apply_optimization(args, pipe, **extra_optimize_kwargs)
    pipe.set_progress_bar_config(disable=model.rank != 0)

    with (MemoryTracker() if args.track_memory else nullcontext()) as memory_tracker:
      warmup_time = _warmup(model, pipe, input_kwargs)
      with ExitStack() as annotations:
        if args.layerwise_nvtx:
          annotations.enter_context(LayerwiseNvtxMarker(dict(iter_transformer_modules(pipe))))
        elif args.nvtx:
          annotations.enter_context(nvtx_scope())

        start_time = time.time()
        for _ in range(args.repeat):
          with (ProfilerContext(
              activities=args.profile_activities,
              output_dir=args.profile_dir,
              profile_name=args.profile_name or f"{args.model}_profile",
              with_stack=args.profile_with_stack,
              record_shapes=args.profile_record_shapes,
              collector=args.profile_collector,
              ranges=args.profile_ranges,
              devices=(list(range(current_platform.device_count()))
                       if args.device_map_balance else [model.device]),
          ) if args.profile else nullcontext()) as profiler:
            step_kwargs = model.new_generator(dict(input_kwargs), args)
            output = model.call_pipe(pipe, step_kwargs)
            maybe_finalize_deferred_svdq_pipe_move(pipe)
          if args.profile and model.rank == 0:
            if not profiler.results:
              logger.info("Profiler produced no windows: %s", profiler.empty_reason)
            for result in profiler.results:
              logger.info(
                "Profiler loop=%s window=%s requested=%s actual=%s status=%s "
                "last_step_complete=%s trace=%s memory=%s summary=%s", result.loop_id,
                result.window_id, result.requested_range, result.actual_range, result.status,
                result.last_step_complete, result.trace_path, result.memory_snapshot_path,
                result.memory_summary_path)
        inference_time = (time.time() - start_time) / args.repeat if args.repeat > 0 else None

      if args.cache_summary and model.rank == 0:
        summary(pipe)

    _save_output(
      model, pipe, output,
      ModelOutput(
        model_tag=args.model,
        strify_tag=strify(args, pipe),
        load_time=load_time,
        warmup_time=warmup_time,
        inference_time=inference_time,
        memory_usage=memory_tracker.report() if memory_tracker else None,
      ))
  finally:
    try:
      # Only release if tp_overlap was imported so non-overlap runs avoid loading kernel modules.
      tp_overlap_mod = sys.modules.get("cache_dit.distributed.tp_overlap")
      if pipe is not None and tp_overlap_mod is not None:
        tp_overlap_mod.release_tp_overlap(pipe)
    finally:
      maybe_destroy_distributed()


def _warmup(model, pipe, input_kwargs):
  """Keep the model's warmup inputs and deferred device move unchanged.

  :param model: Registered model.
  :param pipe: Loaded and optimized pipeline.
  :param input_kwargs: Formal inference inputs.
  :returns: Average warmup duration, or None when warmup is disabled.
  """
  args = model.args
  start_time = time.time()
  for _ in range(args.warmup):
    warmup_kwargs = model.new_generator(dict(input_kwargs), args, warmup=True)
    if args.warmup_num_inference_steps is not None:
      warmup_kwargs["num_inference_steps"] = args.warmup_num_inference_steps
    model.call_pipe(pipe, warmup_kwargs)
    maybe_finalize_deferred_svdq_pipe_move(pipe)
  return (time.time() - start_time) / args.warmup if args.warmup > 0 else None


def _save_output(model, pipe, output, output_data):
  """Reuse the CLI's media parsers and output writer for the final result.

  :param model: Registered model.
  :param pipe: Pipeline that produced the output.
  :param output: Raw pipeline output.
  :param output_data: Timing and memory metadata.
  """
  task = model.init_config.task_type
  if task in (TaskType.T2I, TaskType.IE2I):
    images = output.images if hasattr(output, "images") else output
    if isinstance(images, list) and not model.init_config.preserve_image_list:
      images = images[0]
    output_data.image = images
  elif task in _AUDIO_VIDEO_TASKS:
    parsed = parse_audio_video_output(output,
                                      task,
                                      native_fps=getattr(pipe, "fps", None),
                                      pipe=pipe)
    output_data.video = parsed["video"]
    output_data.audio = parsed["audio"]
    output_data.audio_sampling_rate = parsed["audio_sampling_rate"]
    output_data.video_fps = parsed["video_fps"]
  elif task in _AUDIO_TASKS:
    parsed = parse_audio_output(output, task, pipe=pipe)
    output_data.audio = parsed["audio"]
    output_data.audio_sampling_rate = parsed["audio_sampling_rate"]
  elif task in _VIDEO_TASKS:
    if isinstance(output, dict):
      videos = output.get("videos")
      if videos is None:
        videos = output.get("frames", output)
    elif getattr(output, "videos", None) is not None:
      videos = output.videos
    else:
      videos = getattr(output, "frames", output)
    # Unwrap one batch level, keeping the CLI's tensor/list distinction.
    if torch.is_tensor(videos) or isinstance(videos, np.ndarray):
      if videos.ndim == 5:
        videos = videos[0]
    elif isinstance(videos, (list, tuple)):
      videos = videos[0]
    output_data.video = videos

  model.output_data = output_data
  if model.rank == 0:
    model.init_config.summary(model.args,
                              extra_model_path=ModelRegistry.get_default(model.args.model))
    model.input_data.summary(model.args)
    output_data.summary(model.args)
    output_data.save(model.args)


def main():
  args = get_args()
  if args.model_factory:
    module, name = args.model_factory.split(":")
    model = getattr(importlib.import_module(module), name)(args)
  else:
    model = ModelRegistry.get_model(args, args.model)
  run(model)


if __name__ == "__main__":
  main()
