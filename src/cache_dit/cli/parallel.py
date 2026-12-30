"""`--parallel-config` resolution, extra parallel modules and distributed lifecycle."""

import os
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from diffusers import DiffusionPipeline

from ..caching import BlockAdapter
from ..logger import init_logger
from ..platforms import current_platform
from ..utils import get_rank_device
from .params import resolve_parallel_params

logger = init_logger(__name__)


def _validate_cfg_parallel_args(args, parallelism_config=None, extra_parallel_modules=None) -> int:
  cfg_size = getattr(args, "cfg_parallel_size", 1)
  configured_size = getattr(parallelism_config, "cfg_size", None) or 1
  if cfg_size == 2 and parallelism_config is not None and configured_size != 2:
    raise ValueError("--parallel-config 'cfg=2' conflicts with the supplied parallelism_config.")
  cfg_size = max(cfg_size, configured_size)
  if cfg_size == 2:
    if getattr(args, "auto", False):
      raise ValueError("CFG parallelism does not currently support --auto block probing.")
    if getattr(args, "executor", None) == "ray" or getattr(args, "launcher", None) == "ray":
      raise ValueError("CFG parallelism requires torchrun and does not support Ray.")
    if getattr(args, "ulysses_async", False) or getattr(parallelism_config, "ulysses_async", False):
      raise ValueError("CFG parallelism requires synchronous Ulysses; disable ulysses_async.")
    few_shot_compile = (getattr(args, "svdq_kwargs", None) or {}).get("few_shot_auto_compile",
                                                                      False)
    if few_shot_compile or any(
        getattr(args, name, False) for name in (
          "compile",
          "cuda_graph",
          "compile_text_encoder",
          "compile_controlnet",
          "compile_vae",
        )):
      raise ValueError("CFG parallelism requires eager execution; disable --compile-config and "
                       "SVDQ few_shot_auto_compile.")
    if extra_parallel_modules or any(
        getattr(args, name, False) for name in (
          "parallel_text_encoder",
          "parallel_vae",
          "parallel_controlnet",
        )):
      raise ValueError("CFG parallelism cannot parallelize extra pipeline components.")
  return cfg_size


def _resolve_cli_parallelism(args) -> None:
  """Resolve `--parallel-config` into the plain attributes the pipeline code reads.

  `parallel_type` names the active axes as the former `--parallel` values did (`ulysses`, `tp`,
  `ring`, `usp`, `ulysses_tp`, `ring_tp`, `usp_tp`), so the readers of `args.parallel_type` and
  the output naming keep working. The CFG degree is written back as `args.cfg_parallel_size`;
  it deliberately does not enter `parallel_degrees` or `parallel_type`. The degrees are
  validated against the world size where the parallelism groups are built.

  :param args: Parsed CLI namespace, updated in place.
  """

  args.parallel_type, args.parallel_axes, fields = resolve_parallel_params(args.parallel_params)
  if (args.parallel_params is not None and args.parallel_type is None and fields.get("cfg", 1) != 2
      and any(axis in fields for axis in ("ulysses", "ring", "tp"))):
    logger.warning("--parallel-config only has degrees of 1, so parallelism is not enabled; "
                   "raise a degree, e.g. 'ulysses=2'.")
  args.parallel_vae = bool(fields.get("vae", False))
  args.parallel_text_encoder = bool(fields.get("text", False))
  args.parallel_controlnet = bool(fields.get("controlnet", False))
  args.ulysses_anything = bool(fields.get("ulysses_anything", False))
  args.ulysses_async = bool(fields.get("ulysses_async", False))
  args.ulysses_head_chunk = bool(fields.get("ulysses_head_chunk", False))
  args.ulysses_head_chunk_groups = int(fields.get("ulysses_head_chunk_groups", 0))
  args.ring_rotate_method = fields.get("ring_rotate_method", "p2p")
  args.ring_no_convert_to_fp32 = not fields.get("ring_convert_to_fp32", True)
  args.parallel_degrees = {axis: fields.get(axis, 1) for axis in ("ulysses", "ring", "tp")}
  args.local_weight_shards = bool(fields.get("local_weight_shards", False))
  args.tp_overlap = bool(fields.get("tp_overlap", False))
  args.tp_sequence_parallel = bool(fields.get("tp_sequence_parallel", False))
  degrees = args.parallel_degrees
  product = degrees["ulysses"] * degrees["ring"] * degrees["tp"]
  if args.local_weight_shards and not (degrees["tp"] > 1 or
                                       (args.parallel_text_encoder and product > 1)):
    raise ValueError("local_weight_shards requires tp > 1 or text=true with a parallel degree > 1.")
  if args.local_weight_shards and getattr(args, "executor", None) == "ray":
    raise ValueError("--parallel-config local_weight_shards=true is not supported by the Ray "
                     "serve executor; use --launcher ray or a local launcher.")
  if args.tp_overlap and degrees["tp"] not in (2, 4, 8):
    raise ValueError(
      f"--parallel-config tp_overlap=true requires tp in (2, 4, 8), got tp={degrees['tp']}.")
  if args.tp_sequence_parallel and degrees["tp"] <= 1:
    raise ValueError(
      f"--parallel-config tp_sequence_parallel=true requires tp > 1, got tp={degrees['tp']}.")
  # The CFG degree comes only from `--parallel-config 'cfg=N'` (alias
  # `cfg_size`); keep it on `args.cfg_parallel_size` for the downstream
  # readers, without adding `cfg` to `parallel_degrees` or `PARALLEL_AXES`.
  args.cfg_parallel_size = int(fields.get("cfg", 1))
  cfg_size = args.cfg_parallel_size
  if cfg_size == 2 and os.environ.get("WORLD_SIZE") is None:
    raise ValueError("--parallel-config 'cfg=2' requires torchrun with an explicit WORLD_SIZE.")
  if args.parallel_type is not None or cfg_size == 2:
    product *= cfg_size
    # torchrun exports WORLD_SIZE; fail here rather than after the model has been loaded. Without it
    # (plain `python`), the world size is checked where the groups are built.
    world_size = os.environ.get("WORLD_SIZE")
    if world_size is not None and product != int(world_size):
      raise ValueError(f"--parallel-config degrees (ulysses={degrees['ulysses']},"
                       f"ring={degrees['ring']},tp={degrees['tp']},cfg={cfg_size}) multiply to "
                       f"{product}, which must equal the world size {world_size}.")


def get_text_encoder_from_pipe(
  pipe: DiffusionPipeline, ) -> Tuple[Optional[torch.nn.Module], Optional[str]]:
  pipe_cls_name = pipe.__class__.__name__
  if (hasattr(pipe, "text_encoder_2") and not pipe_cls_name.startswith("Hunyuan")
      and not pipe_cls_name.startswith("Kandinsky")):
    # Specific for FluxPipeline, FLUX.1-dev
    return getattr(pipe, "text_encoder_2"), "text_encoder_2"
  elif hasattr(pipe, "text_encoder_3"):  # HiDream pipeline
    return getattr(pipe, "text_encoder_3"), "text_encoder_3"
  elif hasattr(
      pipe,
      "vision_language_encoder") and pipe_cls_name.startswith("GlmImage"):  # GLM Image pipeline
    return getattr(pipe, "vision_language_encoder"), "vision_language_encoder"
  elif hasattr(pipe, "text_encoder"):  # General case
    return getattr(pipe, "text_encoder"), "text_encoder"
  else:
    return None, None


def prepare_extra_parallel_modules(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
  custom_extra_modules: Optional[List[torch.nn.Module]] = None,
) -> list:
  if custom_extra_modules is not None:
    return custom_extra_modules

  if isinstance(pipe_or_adapter, BlockAdapter):
    pipe = pipe_or_adapter.pipe
    assert pipe is not None, "Please set extra_parallel_modules manually if pipe is None."
  else:
    pipe = pipe_or_adapter

  extra_parallel_modules = []

  if args.parallel_text_encoder:
    text_encoder, _ = get_text_encoder_from_pipe(pipe)
    if text_encoder is not None:
      extra_parallel_modules.append(text_encoder)
    else:
      logger.warning("`text=true` in `--parallel-config` was requested but no text encoder found "
                     "in the pipeline.")

  if args.parallel_vae:
    assert not args.vae_tiling, "VAE tiling is not compatible with VAE parallelism."
    assert not args.vae_slicing, "VAE slicing is not compatible with VAE parallelism."
    if hasattr(pipe, "vae"):
      extra_parallel_modules.append(getattr(pipe, "vae"))
    else:
      logger.warning("`vae=true` in `--parallel-config` was requested but no VAE found in the "
                     "pipeline.")

  if args.parallel_controlnet:
    if hasattr(pipe, "controlnet"):
      extra_parallel_modules.append(getattr(pipe, "controlnet"))
    else:
      logger.warning("`controlnet=true` in `--parallel-config` was requested but no ControlNet "
                     "found in the pipeline.")

  return extra_parallel_modules


def maybe_init_distributed(args=None):
  from ..platforms.platform import CpuPlatform
  from ..logger import suppress_stdout

  platform_full_backend = current_platform.full_dist_backend
  cpu_full_backend = CpuPlatform.full_dist_backend
  # Always use hybrid comm backend since there no side effect.
  backend = f"{cpu_full_backend},{platform_full_backend}"
  if args is not None:
    cfg_size = _validate_cfg_parallel_args(args)
    if getattr(args, "parallel_type", None) is not None or cfg_size == 2:
      if cfg_size == 2:
        degrees = getattr(args, "parallel_degrees", {})
        expected = cfg_size * degrees.get("ulysses", 1) * degrees.get("ring", 1) * degrees.get(
          "tp", 1)
        world = dist.get_world_size() if dist.is_initialized() else int(
          os.environ.get("WORLD_SIZE", "1"))
        if world != expected:
          raise ValueError(f"WORLD_SIZE={world} must equal the CFG/CP/TP product {expected}.")
      if not dist.is_initialized():
        with suppress_stdout():
          dist.init_process_group(backend=backend, )
      rank, device = get_rank_device()
      current_platform.set_device(device)
      return rank, device
    else:
      # no distributed needed
      rank, device = get_rank_device()
      return rank, device
  else:
    # always init distributed for other models
    if not dist.is_initialized():
      with suppress_stdout():
        dist.init_process_group(backend=backend, )
    rank, device = get_rank_device()
    current_platform.set_device(device)
    return rank, device


def maybe_destroy_distributed():
  if dist.is_initialized():
    dist.destroy_process_group()
