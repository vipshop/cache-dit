"""Convert a diffusion pipeline into a deployable quantized checkpoint.

Usage::

  python3 -m cache_dit.convert /path/to/FLUX.1-dev \
    --quantize-config "svdq_nvfp4_r32_dq,text:float8_wo" \
    --save-dir /path/to/FLUX.1-dev-quantized

The output is a complete diffusers pipeline directory. ``cache_dit.generate``
and ``cache_dit.serve`` detect its manifest and restore the quantized components
without applying online quantization again.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import shlex
import warnings

import torch

from ..cli.params import pairs_parser
from ..cli.quantize import (
  _resolve_cli_quantization,
  _text_encoder_exclude_layers,
  build_quantize_config,
)
from ..config_specs import parse_quantize_params
from ..logger import init_logger
from ..utils import (
  assign_transformer,
  declare_repeated_blocks,
  iter_transformer_modules,
  parse_text_encoder,
)

logger = init_logger(__name__)


def _get_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Quantize and serialize a complete diffusion pipeline.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument(
    "model_dir",
    type=str,
    nargs="?",
    default=None,
    help="Source diffusers pipeline directory or Hub repository id.",
  )
  parser.add_argument(
    "--model-path",
    dest="legacy_model_path",
    type=str,
    default=None,
    help="Deprecated alias for the positional MODEL_DIR.",
  )
  parser.add_argument(
    "--save-dir",
    type=str,
    required=True,
    help="Empty directory receiving the quantized pipeline checkpoint.",
  )
  parser.add_argument(
    "--quantize-params",
    "--quantize-config",
    type=parse_quantize_params,
    default=None,
    help="Transformer and optional text-encoder quantization, for example "
    "'float8_per_row,text:float8_wo' or 'backend=cache_dit,nvfp4'.",
  )
  parser.add_argument(
    "--quant-type",
    type=str,
    default=None,
    help="Deprecated alias for --quantize-config.",
  )
  parser.add_argument(
    "--svdq-params",
    "--svdq-config",
    type=pairs_parser("--svdq-params", "'smooth_strategy=weight,runtime_kernel=cute'"),
    default=None,
    help="SVDQ options as comma-separated key=value pairs.",
  )
  parser.add_argument(
    "--workflow",
    type=str,
    default=None,
    help="Workflow used to prune components of a ModularPipeline, for example 't2va'.",
  )
  parser.add_argument(
    "--torch-dtype",
    type=str,
    default="bfloat16",
    choices=("float16", "bfloat16", "float32"),
    help="Torch dtype used when loading the float pipeline.",
  )
  parser.add_argument(
    "--device",
    type=str,
    default="cuda",
    help="Device on which the pipeline is quantized.",
  )
  parser.add_argument(
    "--verbose",
    action="store_true",
    default=False,
    help="Print detailed quantization information.",
  )
  args = parser.parse_args(argv)
  if args.model_dir is not None and args.legacy_model_path is not None:
    parser.error("MODEL_DIR and --model-path cannot be used together.")
  args.model_path = args.model_dir or args.legacy_model_path
  if args.model_path is None:
    parser.error("MODEL_DIR is required (or use deprecated --model-path).")
  if args.quantize_params is not None and args.quant_type is not None:
    parser.error("--quantize-config and --quant-type cannot be used together.")
  if args.quantize_params is None:
    if args.quant_type is None:
      parser.error("--quantize-config is required (or use deprecated --quant-type).")
    warnings.warn(
      "--model-path and --quant-type are deprecated; use positional MODEL_DIR and "
      "--quantize-config instead.",
      DeprecationWarning,
      stacklevel=2,
    )
    args.quantize_params = parse_quantize_params(args.quant_type)
  elif args.legacy_model_path is not None:
    warnings.warn(
      "--model-path is deprecated; pass MODEL_DIR positionally instead.",
      DeprecationWarning,
      stacklevel=2,
    )
  if args.verbose:
    args.quantize_params["verbose"] = "true"
  args.compile = False
  args.offload_type = None
  args.offload_fields = {}
  _resolve_cli_quantization(args)
  if args.quantize_type is not None and args.quantize_type.startswith("svdq"):
    if not args.quantize_type.endswith("_dq"):
      parser.error("Offline conversion supports SVDQ dynamic quantization (_dq) only; "
                   "PTQ requires a calibration callback.")
    bf16_only = ("svdq_fp8", "svdq_fp6", "svdq_w4a8", "svdq_w6a6", "svdq_w1a4", "svdq_w2a4",
                 "svdq_w3a4")
    if args.torch_dtype != "bfloat16" and args.quantize_type.startswith(bf16_only):
      parser.error(f"{args.quantize_type} requires --torch-dtype bfloat16.")
    if args.svdq_kwargs.get("smooth_strategy") == "few_shot":
      parser.error("SVDQ smooth_strategy=few_shot cannot be serialized as an offline checkpoint; "
                   "use identity, weight or weight_inv.")
  return args


def _resolve_torch_dtype(torch_dtype: str) -> torch.dtype:
  return {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
  }[torch_dtype]


def _prepare_save_dir(model_path: str, save_dir: str) -> tuple[str, Path]:
  source = os.path.abspath(os.path.expandvars(os.path.expanduser(model_path)))
  if not os.path.exists(source):
    source = model_path
  destination = Path(os.path.abspath(os.path.expandvars(os.path.expanduser(save_dir))))
  if os.path.exists(source) and Path(source).resolve() == destination.resolve():
    raise ValueError("--save-dir must differ from the source model directory.")
  if destination.exists() and any(destination.iterdir()):
    raise FileExistsError(f"--save-dir must be empty: {destination}")
  destination.mkdir(parents=True, exist_ok=True)
  return source, destination


def _component_checkpoint_dir(save_dir: Path, name: str) -> Path:
  path = save_dir / "quantized" / name
  path.mkdir(parents=True, exist_ok=True)
  return path


def entrypoint(argv: list[str] | None = None) -> None:
  args = _get_args(argv)
  from diffusers import DiffusionPipeline

  from .components import quantize_text_encoder
  from .dispatch import quantize
  from .serialization import save_quantized_pipeline

  source_model, save_dir = _prepare_save_dir(args.model_path, args.save_dir)
  torch_dtype = _resolve_torch_dtype(args.torch_dtype)
  device = torch.device(args.device)
  modular = (Path(source_model) / "modular_model_index.json").is_file()
  logger.info("Loading pipeline from %s ...", source_model)
  if modular:
    if args.workflow is None:
      raise ValueError("--workflow is required when converting a ModularPipeline.")
    from diffusers import ModularPipeline

    pipe = ModularPipeline.from_pretrained(source_model)
    component_dtypes = {
      name: torch_dtype
      for name in (
        "transformer",
        "transformer_ref",
        "transformer_2",
        "unconditional_transformer",
        "text_encoder",
      )
    }
    pipe.load_components(workflow=args.workflow, dtype=component_dtypes)
  else:
    if args.workflow is not None:
      raise ValueError("--workflow is only valid for a ModularPipeline source checkpoint.")
    pipe = DiffusionPipeline.from_pretrained(source_model, torch_dtype=torch_dtype)
    pipe.to(device)
  logger.info("Pipeline loaded: %s", type(pipe).__name__)
  if type(pipe).__name__ == "MiniMaxH3ModularPipeline":
    from ..cli.models.minimax_h3 import _minimax_h3_quantize_exclusions

    _minimax_h3_quantize_exclusions(args)

  component_configs = {}
  if args.quantize:
    for name, transformer in iter_transformer_modules(pipe):
      if not isinstance(transformer, torch.nn.Module):
        raise TypeError(f"Cannot quantize {name}: {type(transformer).__name__} is not nn.Module.")
      declare_repeated_blocks(transformer)
      if modular:
        transformer.to(device)
      overrides = {}
      if args.quantize_type.startswith("svdq"):
        overrides["serialize_to"] = str(_component_checkpoint_dir(save_dir, name))
      config = build_quantize_config(args, **overrides)
      logger.info("Quantizing transformer %s (%s) to %s (backend=%s) ...", name,
                  type(transformer).__name__, config.quant_type, config.backend.name)
      transformer = quantize(transformer, config)
      assign_transformer(pipe, transformer, name=name)
      component_configs[name] = config
      if modular:
        transformer.to("cpu")
        gc.collect()
        if device.type == "cuda":
          torch.cuda.empty_cache()

  text_type = args.quantize_fields.get("text_encoder")
  if text_type is not None:
    text_encoder, text_name = parse_text_encoder(pipe)
    if text_encoder is None:
      raise ValueError(
        "Text-encoder quantization was requested, but no primary text encoder exists.")
    config = build_quantize_config(
      args,
      quant_type=text_type,
      svdq_kwargs=None,
      fp8_fused_mlp=False,
      fp4_fused_mlp=False,
      exclude_layers=_text_encoder_exclude_layers(),
    )
    if modular:
      text_encoder.to(device)
    quantize_text_encoder(pipe, config)
    component_configs[text_name] = config
    if modular:
      text_encoder = getattr(pipe, text_name)
      text_encoder.to("cpu")
      gc.collect()
      if device.type == "cuda":
        torch.cuda.empty_cache()

  if not component_configs:
    raise ValueError("The quantization config did not select any pipeline component.")
  manifest = save_quantized_pipeline(pipe, save_dir, component_configs, source_model=source_model)
  logger.info("Quantized pipeline manifest saved to %s", manifest)
  logger.info("Conversion complete. Generate with:")
  logger.info("  python3 -m cache_dit.generate %s", shlex.quote(str(save_dir)))
  logger.info("Serve with:")
  logger.info("  python3 -m cache_dit.serve %s", shlex.quote(str(save_dir)))


def main() -> None:
  entrypoint()


if __name__ == "__main__":
  main()
