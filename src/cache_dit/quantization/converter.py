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
import errno
import gc
import json
import os
from pathlib import Path
import shlex
import shutil
from typing import Any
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
    help="Output pipeline directory, or the source directory for in-place quantization.",
  )
  parser.add_argument(
    "--quantize-config",
    "--quantize-params",
    dest="quantize_params",
    type=parse_quantize_params,
    default=None,
    help="Transformer and optional text-encoder quantization, for example "
    "'float8_per_row,text:float8_wo' or 'backend=cache_dit,nvfp4'. Common values: 'float8', "
    "'float8,cache_dit', 'nvfp4', 'SVDQ,rank=32'.",
  )
  parser.add_argument(
    "--quant-type",
    type=str,
    default=None,
    help="Deprecated alias for --quantize-config.",
  )
  parser.add_argument(
    "--svdq-config",
    "--svdq-params",
    dest="svdq_params",
    type=pairs_parser("--svdq-config", "'smooth_strategy=weight,runtime_kernel=cute'"),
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


def _expand_path(path: str) -> str:
  return os.path.abspath(os.path.expandvars(os.path.expanduser(path)))


def _prepare_save_dir(model_path: str, save_dir: str) -> tuple[str, Path, bool]:
  source = _expand_path(model_path)
  local_source = os.path.isdir(source)
  if not local_source:
    source = model_path
  destination = Path(_expand_path(save_dir))
  source_root = Path(source).resolve()
  destination_root = destination.resolve()
  in_place = local_source and source_root == destination_root
  nested = source_root in destination_root.parents or destination_root in source_root.parents
  if local_source and not in_place and nested:
    raise ValueError("MODEL_DIR and --save-dir must not contain one another.")
  if not in_place and destination.exists() and any(destination.iterdir()):
    raise FileExistsError(f"--save-dir must be empty unless it is MODEL_DIR: {destination}")
  if local_source:
    if (Path(source) / "quant_manifest.json").exists():
      raise ValueError(f"{source} has already been converted to a quantized checkpoint.")
    if (Path(source) / "cache_dit_quant").exists():
      raise FileExistsError(f"Quantization artifacts already exist: "
                            f"{Path(source) / 'cache_dit_quant'}")
  destination.mkdir(parents=True, exist_ok=True)
  return source, destination, in_place


def _directory_size(root: Path) -> int:
  return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _nearest_existing_path(path: Path) -> Path:
  while not path.exists():
    path = path.parent
  return path


def _check_disk_space(path: Path,
                      required: int,
                      source_model: str,
                      *,
                      in_place: bool = False) -> None:
  available = shutil.disk_usage(_nearest_existing_path(path)).free
  if available < required:
    local_source = Path(source_model).expanduser().is_dir()
    if in_place:
      suggestion = "Free space for the additional cache_dit_quant/ artifacts and retry."
    elif local_source:
      suggestion = (f"Re-run with --save-dir {shlex.quote(source_model)} to quantize in place and "
                    "add cache_dit_quant/ without copying the source checkpoint.")
    else:
      suggestion = ("Download MODEL_DIR locally, then pass that local directory as both "
                    "MODEL_DIR and --save-dir to quantize in place and add cache_dit_quant/.")
    raise OSError(
      errno.ENOSPC, f"Not enough disk space: {required / 2**30:.1f} GiB required, "
      f"{available / 2**30:.1f} GiB available at {path}. {suggestion}")


def _quantization_reserve(source: Path, args: argparse.Namespace) -> int:
  component_names = set()
  for filename in ("model_index.json", "modular_model_index.json"):
    config_path = source / filename
    if config_path.is_file():
      with config_path.open("r", encoding="utf-8") as file:
        component_names.update(json.load(file))
      break
  selected = {name for name in component_names if name.startswith("transformer")}
  if args.quantize_fields.get("text_encoder") is not None:
    selected.update(name for name in component_names if name.startswith("text_encoder"))
  return sum(_directory_size(source / name) for name in selected if (source / name).is_dir())


def _selected_quantization_reserve(pipe: Any, save_dir: Path, args: argparse.Namespace) -> int:
  names = [name for name, _ in iter_transformer_modules(pipe)]
  if args.quantize_fields.get("text_encoder") is not None:
    text_encoder, text_name = parse_text_encoder(pipe)
    if text_encoder is not None:
      names.append(text_name)
  specs = getattr(pipe, "_component_specs", {}) or {}
  total = 0
  for name in names:
    spec = specs.get(name)
    subfolder = getattr(spec, "subfolder", None) if spec is not None else None
    component_dir = save_dir / str(subfolder or name)
    if component_dir.is_dir():
      total += _directory_size(component_dir)
  return total


def _resolve_source_tree(source_model: str, destination: Path) -> Path:
  if Path(source_model).expanduser().is_dir():
    return Path(source_model).expanduser().resolve()
  from huggingface_hub import HfApi, snapshot_download
  from huggingface_hub.errors import LocalEntryNotFoundError

  try:
    return Path(snapshot_download(source_model, local_files_only=True))
  except LocalEntryNotFoundError:
    info = HfApi().model_info(source_model, files_metadata=True)
    if any(item.size is None for item in info.siblings):
      raise ValueError(f"Cannot determine Hub snapshot size for {source_model!r}; "
                       "download MODEL_DIR locally before quantization.")
    required = sum(item.size for item in info.siblings)
    from huggingface_hub.constants import HF_HUB_CACHE

    cache_probe = _nearest_existing_path(Path(HF_HUB_CACHE))
    destination_probe = _nearest_existing_path(destination)
    same_filesystem = cache_probe.stat().st_dev == destination_probe.stat().st_dev
    cache_required = required * 2 if same_filesystem else required
    available = shutil.disk_usage(cache_probe).free
    if available < cache_required:
      raise OSError(
        errno.ENOSPC, f"Hub snapshot and copy require {cache_required / 2**30:.1f} GiB, but only "
        f"{available / 2**30:.1f} GiB is available in {HF_HUB_CACHE}.")
    _check_disk_space(destination, required, source_model)
    return Path(snapshot_download(source_model))


def _copy_source_tree(source: Path, destination: Path, source_model: str,
                      args: argparse.Namespace) -> None:
  source_size = _directory_size(source)
  required = source_size + _quantization_reserve(source, args)
  logger.info("Copying %s (%.1f GiB) to %s ...", source, source_size / 2 ** 30, destination)
  _check_disk_space(destination, required, source_model)
  shutil.copytree(source, destination, dirs_exist_ok=True, symlinks=False)
  logger.info("Copied %s.", source)


def _component_checkpoint_dir(save_dir: Path, name: str) -> Path:
  from .serialization import component_checkpoint_dir

  return component_checkpoint_dir(save_dir, name)


def _validate_checkpoint_quantization(args: argparse.Namespace) -> None:
  from .serialization import _serialization_kind

  if args.quantize:
    _serialization_kind(build_quantize_config(args))
  text_type = args.quantize_fields.get("text_encoder")
  if text_type is not None:
    config = build_quantize_config(
      args,
      quant_type=text_type,
      svdq_kwargs=None,
      fp8_fused_mlp=False,
      fp4_fused_mlp=False,
      exclude_layers=_text_encoder_exclude_layers(),
    )
    _serialization_kind(config)


def entrypoint(argv: list[str] | None = None) -> None:
  args = _get_args(argv)
  _validate_checkpoint_quantization(args)
  from diffusers import DiffusionPipeline

  from .components import quantize_text_encoder
  from .dispatch import quantize
  from .serialization import (
    save_quantized_pipeline,
    snapshot_source_files,
  )

  source_model, save_dir, in_place = _prepare_save_dir(args.model_path, args.save_dir)
  source_dir = save_dir if in_place else _resolve_source_tree(source_model, save_dir)
  if in_place:
    source_snapshot = snapshot_source_files(source_dir)
    logger.info("Quantizing in place; original files will remain unchanged.")
  else:
    _copy_source_tree(source_dir, save_dir, source_model, args)
    source_snapshot = None
  logger.info("Loading pipeline from %s ...", save_dir)
  torch_dtype = _resolve_torch_dtype(args.torch_dtype)
  device = torch.device(args.device)
  modular = (save_dir / "modular_model_index.json").is_file()
  if modular:
    if args.workflow is None:
      raise ValueError("--workflow is required when converting a ModularPipeline.")
    from diffusers import ModularPipeline

    pipe = ModularPipeline.from_pretrained(save_dir)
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
    pipe = DiffusionPipeline.from_pretrained(save_dir, torch_dtype=torch_dtype)
    pipe.to(device)
  logger.info("Pipeline loaded: %s", type(pipe).__name__)
  if type(pipe).__name__ == "MiniMaxH3ModularPipeline":
    from ..cli.models.minimax_h3 import _minimax_h3_quantize_exclusions

    _minimax_h3_quantize_exclusions(args)

  _check_disk_space(save_dir,
                    _selected_quantization_reserve(pipe, save_dir, args),
                    source_model,
                    in_place=in_place)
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
  manifest = save_quantized_pipeline(
    pipe,
    save_dir,
    component_configs,
    source_model=source_model,
    source_dir=source_dir,
    source_snapshot=source_snapshot,
    in_place=in_place,
  )
  logger.info("Quantized pipeline manifest saved to %s", manifest)
  logger.info("Conversion complete. Generate with:")
  logger.info("  python3 -m cache_dit.generate %s", shlex.quote(str(save_dir)))
  logger.info("Serve with:")
  logger.info("  python3 -m cache_dit.serve %s", shlex.quote(str(save_dir)))


def main() -> None:
  entrypoint()


if __name__ == "__main__":
  main()
