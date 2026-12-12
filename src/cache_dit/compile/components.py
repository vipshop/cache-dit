"""Compile non-transformer pipeline components."""

from typing import Any, Dict, Optional

import torch
from diffusers import DiffusionPipeline

from ..caching import BlockAdapter
from ..logger import init_logger
from ..utils import parse_text_encoder

logger = init_logger(__name__)


def _resolve_pipe(pipe_or_adapter: DiffusionPipeline | BlockAdapter) -> DiffusionPipeline:
  if isinstance(pipe_or_adapter, BlockAdapter):
    pipe = pipe_or_adapter.pipe
    assert pipe is not None, "Please compile pipeline components manually if pipe is None."
    return pipe
  return pipe_or_adapter


def compile_text_encoder(
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
  *,
  mode: Optional[str] = None,
  options: Optional[Dict[str, Any]] = None,
) -> DiffusionPipeline | BlockAdapter:
  """Compile the pipeline's primary text encoder.

  :param pipe_or_adapter: Pipeline or block adapter owning the text encoder.
  :param mode: Optional ``torch.compile`` mode.
  :param options: Optional ``torch.compile`` options.
  :returns: The input pipeline or adapter.
  """
  torch.set_float32_matmul_precision("high")
  pipe = _resolve_pipe(pipe_or_adapter)
  text_encoder, name = parse_text_encoder(pipe)
  if text_encoder is None or isinstance(text_encoder, torch._dynamo.OptimizedModule):
    logger.warning("compile-text-encoder is set but no uncompilable text encoder was found.")
    return pipe_or_adapter

  module_to_compile = text_encoder
  if hasattr(module_to_compile, "model"):
    if hasattr(module_to_compile.model, "language_model"):
      module_to_compile = module_to_compile.model.language_model
    else:
      module_to_compile = module_to_compile.model
  if hasattr(module_to_compile, "encoder"):
    module_to_compile = module_to_compile.encoder

  if not isinstance(module_to_compile, torch.nn.Module):
    logger.warning("Cannot compile text encoder module %s:%s: not a torch.nn.Module.", name,
                   module_to_compile.__class__.__name__)
    return pipe_or_adapter

  logger.info("Compiling text encoder module %s:%s:%s ...", name, text_encoder.__class__.__name__,
              module_to_compile.__class__.__name__)
  module_to_compile = torch.compile(module_to_compile, mode=mode, options=options)
  if hasattr(text_encoder, "model"):
    if hasattr(text_encoder.model, "language_model"):
      text_encoder.model.language_model = module_to_compile
    else:
      text_encoder.model = module_to_compile
  if hasattr(text_encoder, "encoder"):
    text_encoder.encoder = module_to_compile
  setattr(pipe, name, text_encoder)
  return pipe_or_adapter


def compile_controlnet(
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
  *,
  mode: Optional[str] = None,
  options: Optional[Dict[str, Any]] = None,
) -> DiffusionPipeline | BlockAdapter:
  """Compile the pipeline ControlNet.

  :param pipe_or_adapter: Pipeline or block adapter owning the ControlNet.
  :param mode: Optional ``torch.compile`` mode.
  :param options: Optional ``torch.compile`` options.
  :returns: The input pipeline or adapter.
  """
  torch.set_float32_matmul_precision("high")
  pipe = _resolve_pipe(pipe_or_adapter)
  if not hasattr(pipe, "controlnet"):
    logger.warning("compile-controlnet is set but no ControlNet found in the pipeline.")
    return pipe_or_adapter

  controlnet = getattr(pipe, "controlnet", None)
  if controlnet is None or isinstance(controlnet, torch._dynamo.OptimizedModule):
    return pipe_or_adapter
  if not isinstance(controlnet, torch.nn.Module):
    logger.warning("Cannot compile ControlNet module %s: not a torch.nn.Module.",
                   controlnet.__class__.__name__)
    return pipe_or_adapter

  logger.info("Compiling controlnet module: %s ...", controlnet.__class__.__name__)
  controlnet = torch.compile(controlnet, mode=mode, options=options)
  setattr(pipe, "controlnet", controlnet)
  return pipe_or_adapter


def compile_vae(
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
  *,
  mode: Optional[str] = None,
  dynamic: Optional[bool] = False,
  options: Optional[Dict[str, Any]] = None,
) -> DiffusionPipeline | BlockAdapter:
  """Compile the VAE encoder and decoder when present.

  :param pipe_or_adapter: Pipeline or block adapter owning the VAE.
  :param mode: Optional ``torch.compile`` mode.
  :param dynamic: Optional ``torch.compile`` dynamic-shape setting. VAEs default to static graphs.
  :param options: Optional ``torch.compile`` options.
  :returns: The input pipeline or adapter.
  """
  torch.set_float32_matmul_precision("high")
  pipe = _resolve_pipe(pipe_or_adapter)
  if not hasattr(pipe, "vae"):
    logger.warning("compile-vae is set but no VAE found in the pipeline.")
    return pipe_or_adapter

  vae = getattr(pipe, "vae", None)
  if vae is None or isinstance(vae, torch._dynamo.OptimizedModule):
    return pipe_or_adapter
  if not isinstance(vae, torch.nn.Module):
    logger.warning("Cannot compile VAE module %s: not a torch.nn.Module.", vae.__class__.__name__)
    return pipe_or_adapter

  vae_tiled_or_sliced = getattr(vae, "use_tiling", False) or getattr(vae, "use_slicing", False)
  # Tiled/sliced VAEs retain all tile outputs in Python before stitching, causing CUDAGraphTrees
  # to record a deep per-tile graph tree (60+ tiles on 2K). Compile VAE without CUDA Graphs.
  if vae_tiled_or_sliced and mode == "max-autotune":
    mode = "max-autotune-no-cudagraphs"
  elif vae_tiled_or_sliced and mode == "reduce-overhead":
    mode = None
    options = {**(options or {}), "triton.cudagraphs": False}
  elif vae_tiled_or_sliced and mode is None and (
      (options or {}).get("triton.cudagraphs")
      or getattr(torch._inductor.config.triton, "cudagraphs", False)):
    options = {**(options or {}), "triton.cudagraphs": False}

  if hasattr(vae, "encoder"):
    if isinstance(vae.encoder, torch.nn.Module):
      logger.info("Compiling VAE encoder module: %s.encoder ...", vae.__class__.__name__)
      vae.encoder = torch.compile(vae.encoder, mode=mode, dynamic=dynamic, options=options)
    else:
      logger.warning("Cannot compile VAE encoder %s.encoder: not a torch.nn.Module.",
                     vae.__class__.__name__)
  if hasattr(vae, "decoder"):
    if isinstance(vae.decoder, torch.nn.Module):
      logger.info("Compiling VAE decoder module: %s.decoder ...", vae.__class__.__name__)
      vae.decoder = torch.compile(vae.decoder, mode=mode, dynamic=dynamic, options=options)
    else:
      logger.warning("Cannot compile VAE decoder %s.decoder: not a torch.nn.Module.",
                     vae.__class__.__name__)
  setattr(pipe, "vae", vae)
  return pipe_or_adapter
