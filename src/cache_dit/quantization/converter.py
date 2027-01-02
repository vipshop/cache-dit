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
import sys
from typing import Any
import warnings

import torch

from ..cli.params import pairs_parser
from ..cli.quantize import (
  _resolve_cli_quantization,
  _text_encoder_exclude_layers,
  _text_encoder_fp4_kwargs,
  build_quantize_config,
)
from ..config_specs import parse_byte_size, parse_quantize_params, resolve_parallel_params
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
    "--parallel-config",
    "--parallel-params",
    dest="parallel_params",
    type=pairs_parser("--parallel-config", "'tp=2'", allow_empty=False),
    default=None,
    help="Tensor-parallel layout to bake into the checkpoint. Only `tp=N` is supported: the "
    "remaining degrees (ulysses/ring, VAE, text encoder) are runtime-only. Workers start "
    "automatically; no manual torchrun is needed.",
  )
  parser.add_argument(
    "--launcher",
    choices=["auto", "local"],
    default="auto",
    help="How to start TP workers when the conversion is not already running under torchrun. "
    "'auto' and 'local' both spawn one process per rank with the torchrun environment.",
  )
  parser.add_argument(
    "--streaming",
    action="store_true",
    default=False,
    help="Convert in place with bounded memory by streaming rank-local weight slices through "
    "native FP8/NVFP4 quantization into multiple sharded safetensors files. The primary text "
    "encoder can be quantized as one atomic component when its quant_type is in the streaming "
    "text-encoder whitelist.",
  )
  parser.add_argument(
    "--allow-non-persistent-buffers",
    type=str,
    default=None,
    metavar="NAMES",
    help="Comma-separated exact names of meta (unmaterialized) non-persistent buffers or tensor "
    "attributes (for example 'time_text_embed.time_proj.freqs,pos_embed.freqs') that are "
    "deterministic constructor constants computed from the component config in __init__; only "
    "valid with --streaming, and every name must match on every streamed component. Concrete "
    "constructor values need no opt-in; unlisted meta non-persistent state still fails closed.",
  )
  parser.add_argument(
    "--streaming-output-shard-size",
    type=parse_byte_size,
    default=None,
    metavar="SIZE",
    help="Maximum payload bytes per streaming output shard; supports GiB (2^30) and GB (10^9). "
    "Defaults to 4GiB with --streaming.",
  )
  parser.add_argument(
    "--auto-precision-plan",
    default=None,
    metavar="JSON",
    help="Replay a standalone AP-4/AP-5 exact plan during --streaming conversion. Only ordinary "
    "nn.Linear layers are eligible; grouped, fused and packed-expert targets fail closed.",
  )
  parser.add_argument(
    "--resume",
    action="store_true",
    default=False,
    help="Resume a streaming conversion after validating its journal and output shards.",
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
  # The converter routes SVDQ PTQ through its own streaming sidecar gate below rather than the
  # generate/serve online rejection in `_resolve_cli_quantization`.
  args._allow_svdq_ptq_quantize = True
  _resolve_cli_quantization(args)
  if args.quantize_fields.get("backend") == "mindiesd":
    parser.error("MindIE-SD W8A8 is online-only. Use --quantize-config w8a8_npu at inference time.")
  _resolve_convert_parallelism(args, parser)
  _gate_svdq_ptq_conversion(args, parser)
  if args.tp_size > 1:
    from .config import is_offline_svdq_dq_tp_supported
    from .serialization import _serialization_kind
    from .streaming.support import SUPPORTED_STREAMING_DESCRIPTION
    from .streaming.support import streaming_quant_supported

    config = build_quantize_config(args)
    kind = _serialization_kind(config)
    if args.streaming:
      allowed = streaming_quant_supported(config, serialization_kind=kind)[0]
      if not allowed:
        parser.error(f"--streaming --parallel-config supports {SUPPORTED_STREAMING_DESCRIPTION}; "
                     f"{config.quant_type!r} cannot be streamed at tp={args.tp_size}.")
    else:
      allowed = kind in ("native_fp8", "native_fp4") or (
        kind == "torchao" and config.quant_type.startswith("nvfp4")) or (
          kind == "svdq" and is_offline_svdq_dq_tp_supported(config.quant_type))
      if not allowed:
        parser.error("--parallel-config currently supports TorchAO NVFP4, native FP8/NVFP4, and "
                     "SVDQ DQ checkpoints whose family has a verified baked TP conversion; convert "
                     "without it and use TP at serve time for other quantization types.")
  _resolve_streaming_args(args, parser)
  if args.quantize_type is not None and args.quantize_type.startswith("svdq"):
    bf16_only = ("svdq_fp8", "svdq_w8a8", "svdq_fp6", "svdq_w4a8", "svdq_w6a6", "svdq_w1a4",
                 "svdq_w2a4", "svdq_w3a4")
    if args.torch_dtype != "bfloat16" and args.quantize_type.startswith(bf16_only):
      parser.error(f"{args.quantize_type} requires --torch-dtype bfloat16.")
    if args.svdq_kwargs.get("smooth_strategy") == "few_shot":
      parser.error("SVDQ smooth_strategy=few_shot needs forward passes to materialize and cannot "
                   "be serialized offline by cache-dit-convert; quantize at runtime with "
                   "QuantizeConfig(serialize_to=..., svdq_kwargs={'smooth_strategy': 'few_shot'}) "
                   "and run the configured few_shot_steps forwards before saving.")
  elif args.quantize_type is not None and args.quantize_type.startswith(("fp6_", "mxfp6_", "w6a6")):
    if args.torch_dtype != "bfloat16":
      parser.error(f"{args.quantize_type} requires --torch-dtype bfloat16.")
  return args


def _gate_svdq_ptq_conversion(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
  """Reject non-streaming SVDQ PTQ and gate streaming SVDQ PTQ with clean ``parser.error`` exits.

  Streaming SVDQ conversion is dynamic quantization, or post-training quantization whose activation
  spans come from a calibration sidecar. The check runs before any ``QuantizeConfig`` is built for
  ``--streaming``, so a request without a sidecar reports the calibration-span contract instead of
  the config constructor's missing-calibration error. A non-streaming SVDQ PTQ request has no
  calibration callback to offer, so it is rejected here as well instead of surfacing a config
  constructor error from a later gate.

  :param args: Parsed conversion arguments with resolved ``quantize_type``.
  :param parser: Converter argument parser used for the user-facing error.
  """

  quant_type = args.quantize_type
  if quant_type is None or not quant_type.startswith("svdq"):
    return
  if quant_type.endswith("_dq"):
    return
  if not args.streaming:
    parser.error("Offline conversion supports SVDQ dynamic quantization (_dq) only; PTQ requires "
                 "a calibration callback. Stream PTQ from a calibration-span sidecar with "
                 "--streaming --svdq-config calibration_spans_path=<sidecar dir>.")
  if not (getattr(args, "svdq_kwargs", None) or {}).get("calibration_spans_path"):
    parser.error("--streaming supports SVDQ dynamic quantization (_dq) and post-training "
                 "quantization from a calibration-span sidecar: pass --svdq-config "
                 "calibration_spans_path=<sidecar dir> built by build_svdq_calibration_spans, or "
                 "quantize PTQ online with QuantizeConfig(calibrate_fn=...).")
  from .streaming.support import svdq_streaming_ptq_supported

  try:
    config = build_quantize_config(args)
  except (TypeError, ValueError) as exc:
    parser.error(f"--streaming SVDQ PTQ configuration is invalid: {exc}")
  supported, reason = svdq_streaming_ptq_supported(config)
  if not supported:
    parser.error(f"--streaming cannot convert {quant_type!r}: {reason}")
  from .svdquant.calibration_spans import (
    load_svdq_calibration_spans_manifest,
    validate_svdq_sidecar_manifest,
  )

  tp_size = int(getattr(args, "tp_size", 1) or 1)
  tp_path = "native" if tp_size > 1 else "none"
  try:
    manifest = load_svdq_calibration_spans_manifest(
      str(config.get_svdq_kwargs()["calibration_spans_path"]))
    validate_svdq_sidecar_manifest(manifest,
                                   config,
                                   tp_path=tp_path,
                                   tp_size=tp_size,
                                   tp_group_ranks=list(range(tp_size)) if tp_size > 1 else [0],
                                   device=torch.device(str(getattr(args, "device", "cuda"))))
  except (TypeError, ValueError) as exc:
    parser.error(f"--streaming SVDQ PTQ sidecar cannot serve this conversion: {exc}")
  _gate_streaming_sidecar_transformer_count(args, parser)


def _gate_streaming_sidecar_transformer_count(args: argparse.Namespace,
                                              parser: argparse.ArgumentParser) -> None:
  """Fail with ``parser.error`` when a sidecar conversion does not have one transformer component.

  Reads ``model_index.json`` structurally without importing component classes, so multi-transformer
  and transformer-less pipelines fail at the CLI gate with exit 2 instead of a traceback later.

  :param args: Parsed conversion arguments carrying ``model_path``.
  :param parser: Converter argument parser used for the user-facing error.
  """

  model_path = getattr(args, "model_path", None)
  if not model_path:
    return
  model_index_path = Path(str(model_path)) / "model_index.json"
  if not model_index_path.is_file():
    return
  try:
    model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
  except (OSError, ValueError) as exc:
    parser.error(f"--streaming SVDQ PTQ cannot read {str(model_index_path)!r}: {exc}")
  entries = []
  if isinstance(model_index, dict):
    for name in ("transformer", "transformer_ref", "transformer_2", "unconditional_transformer"):
      raw = model_index.get(name)
      if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        entries.append(name)
  if len(entries) != 1:
    parser.error("Streaming SVDQ PTQ conversion requires exactly one transformer component: a "
                 "calibration-span sidecar covers the layers of one module, but model_index.json "
                 f"declares {entries or 'no transformer components'}.")


def _validate_streaming_text_encoder(args: argparse.Namespace,
                                     parser: argparse.ArgumentParser) -> None:
  """Gate text-encoder quantization under ``--streaming`` against the atomic whitelist.

  :param args: Parsed conversion arguments with resolved quantization options.
  :param parser: Converter argument parser used for the user-facing error.
  """

  text_type = args.quantize_fields.get("text_encoder")
  if text_type is None:
    return
  if not args.quantize:
    parser.error("--streaming requires a transformer quant_type; text-encoder-only "
                 "quantization is not a streaming conversion (run without --streaming).")
  if args.tp_size > 1:
    parser.error("--streaming text-encoder quantization supports a single-rank conversion "
                 "only; drop --parallel-config or the text encoder.")
  if args.quantize_fields.get("precision_plan") is not None:
    parser.error("--streaming text-encoder quantization uses one uniform quant_type; drop "
                 "precision_plan or the text encoder.")
  from .streaming.support import STREAMING_TEXT_ENCODER_QUANT_TYPES
  from .streaming.support import streaming_text_encoder_supported
  from .streaming.text_encoder import text_encoder_quantize_config

  if text_type not in STREAMING_TEXT_ENCODER_QUANT_TYPES:
    parser.error(f"--streaming text-encoder quantization supports quant_type in "
                 f"{sorted(STREAMING_TEXT_ENCODER_QUANT_TYPES)} with backend=cache_dit; got "
                 f"quant_type={text_type!r}.")
  try:
    config = text_encoder_quantize_config(args, text_type)
  except (TypeError, ValueError) as exc:
    parser.error(f"--streaming text-encoder quantization configuration is invalid: {exc}")
  supported, reason = streaming_text_encoder_supported(config)
  if not supported:
    parser.error(f"--streaming text-encoder quantization rejected {text_type!r}: {reason}")


def _resolve_streaming_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
  """Validate streaming flags and resolve the output shard budget."""

  if not args.streaming:
    if args.allow_non_persistent_buffers is not None:
      parser.error("--allow-non-persistent-buffers requires --streaming.")
    if args.resume:
      parser.error("--resume requires --streaming.")
    if args.streaming_output_shard_size is not None:
      parser.error("--streaming-output-shard-size requires --streaming.")
    if args.auto_precision_plan is not None:
      parser.error("--auto-precision-plan requires --streaming.")
    return
  from .streaming.support import parse_non_persistent_buffer_names

  try:
    args.allow_non_persistent_buffers = parse_non_persistent_buffer_names(
      args.allow_non_persistent_buffers)
  except ValueError as exc:
    parser.error(str(exc))
  if args.streaming_output_shard_size is None:
    args.streaming_output_shard_size = parse_byte_size("4GiB")
  if args.workflow is not None:
    parser.error("--streaming does not support --workflow or ModularPipeline sources.")
  _validate_streaming_text_encoder(args, parser)
  if args.quantize_fields.get("fp8_fused_mlp") or args.quantize_fields.get("fp4_fused_mlp"):
    parser.error("--streaming does not support fused MLP post-passes.")
  if args.quantize_fields.get("observer") is not None:
    parser.error("--streaming does not support quantization observers.")
  if args.torch_dtype != "bfloat16":
    parser.error("--streaming requires --torch-dtype bfloat16.")
  from .serialization import _serialization_kind
  from .streaming.support import SUPPORTED_STREAMING_DESCRIPTION
  from .streaming.support import streaming_quant_supported

  config = build_quantize_config(args)
  kind = _serialization_kind(config)
  supported, reason = streaming_quant_supported(config, serialization_kind=kind)
  if not supported:
    parser.error(f"--streaming cannot convert {config.quant_type!r}: {reason} Streaming "
                 f"conversion covers {SUPPORTED_STREAMING_DESCRIPTION}.")
  source, _, in_place = _resolve_paths(args.model_path, args.save_dir)
  if not in_place:
    parser.error("--streaming converts in place; pass --save-dir equal to MODEL_DIR.")
  if not os.path.isdir(source):
    parser.error("--streaming requires a local MODEL_DIR directory.")


def _resolve_convert_parallelism(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
  """Resolve `--parallel-config` into the TP degree baked into the checkpoint."""

  args.tp_size = 1
  args.parallel_type = None
  args.parallel_axes = ()
  if args.parallel_params is None:
    return
  _, axes, fields = resolve_parallel_params(args.parallel_params)
  unsupported = sorted(key for key in fields if key != "tp")
  if unsupported:
    parser.error("--parallel-config for conversion supports `tp=N` only; "
                 f"{', '.join(unsupported)} affect runtime only and must be set when serving.")
  tp_size = int(fields.get("tp", 1) or 1)
  if tp_size < 1:
    parser.error(f"--parallel-config tp must be >= 1, got {tp_size}.")
  args.tp_size = tp_size
  if tp_size > 1:
    args.parallel_type = "tp"
    args.parallel_axes = ("tp", )


def _destroy_process_group() -> None:
  import torch.distributed as dist

  if dist.is_initialized():
    dist.destroy_process_group()


def _maybe_launch_tp(args: argparse.Namespace, argv: list[str]) -> bool:
  """Start one worker per TP rank unless torchrun already did."""

  if args.tp_size <= 1 or os.environ.get("WORLD_SIZE"):
    return False
  from ..cli.ray import _free_port, _run_local, _visible_devices

  devices = _visible_devices()
  if len(devices) < args.tp_size:
    raise ValueError(
      f"--parallel-config tp={args.tp_size} needs {args.tp_size} visible GPU(s), but "
      f"{len(devices)} are visible; expose at least {args.tp_size} devices through "
      "CUDA_VISIBLE_DEVICES.")
  logger.info("Launching %d TP conversion workers (launcher=%s) ...", args.tp_size, args.launcher)
  _run_local(argv, args.tp_size, _free_port(), module="cache_dit.convert")
  return True


def _resolve_torch_dtype(torch_dtype: str) -> torch.dtype:
  return {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
  }[torch_dtype]


def _expand_path(path: str) -> str:
  return os.path.abspath(os.path.expandvars(os.path.expanduser(path)))


def _resolve_paths(model_path: str, save_dir: str) -> tuple[str, Path, bool]:
  source = _expand_path(model_path)
  local_source = os.path.isdir(source)
  if not local_source:
    source = model_path
  destination = Path(_expand_path(save_dir))
  source_root = Path(source).resolve()
  destination_root = destination.resolve()
  in_place = local_source and source_root == destination_root
  return source, destination, in_place


def _prepare_save_dir(model_path: str, save_dir: str) -> tuple[str, Path, bool]:
  source, destination, in_place = _resolve_paths(model_path, save_dir)
  source_root = Path(source).resolve()
  destination_root = destination.resolve()
  nested = source_root in destination_root.parents or destination_root in source_root.parents
  if Path(source).expanduser().is_dir() and not in_place and nested:
    raise ValueError("MODEL_DIR and --save-dir must not contain one another.")
  if not in_place and destination.exists() and any(destination.iterdir()):
    raise FileExistsError(f"--save-dir must be empty unless it is MODEL_DIR: {destination}")
  if Path(source).expanduser().is_dir():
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


def _component_checkpoint_dir(save_dir: Path,
                              name: str,
                              tp_size: int = 1,
                              tp_rank: int = 0) -> Path:
  """Component directory for checkpoints a quantizer writes itself (SVDQ)."""

  from .serialization import component_checkpoint_dir

  path = component_checkpoint_dir(save_dir, name, tp_size, tp_rank)
  path.mkdir(parents=True, exist_ok=True)
  return path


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
      fp4_kwargs=_text_encoder_fp4_kwargs(args, text_type),
      exclude_layers=_text_encoder_exclude_layers(),
    )
    _serialization_kind(config)


def entrypoint(argv: list[str] | None = None, *, planner_allowlist: Any = None) -> None:
  args = _get_args(argv)
  _validate_checkpoint_quantization(args)
  argv = list(argv) if argv is not None else sys.argv[1:]
  if _maybe_launch_tp(args, argv):
    return
  from diffusers import DiffusionPipeline

  from .components import quantize_text_encoder
  from .dispatch import quantize
  from .serialization import (
    save_quantized_pipeline,
    snapshot_source_files,
  )

  rank = 0
  device = torch.device(args.device)
  dist = None
  if args.tp_size > 1:
    import torch.distributed as torch_dist

    from ..cli.parallel import maybe_init_distributed

    world_size = int(os.environ.get("WORLD_SIZE", args.tp_size))
    if world_size != args.tp_size:
      raise ValueError(f"--parallel-config tp={args.tp_size} started {world_size} processes; "
                       "launch one process per TP rank and let the converter spawn them, or pass "
                       "a matching --parallel-config.")
    dist = torch_dist
    rank, device = maybe_init_distributed(args)
    # A rank that dies mid-conversion must not leave its peers stuck in a barrier: tearing the
    # group down on exit makes the remaining ranks fail fast instead of hanging.
    import atexit

    atexit.register(_destroy_process_group)
    logger.info("TP conversion rank %d/%d on %s.", rank, args.tp_size, device)
    args.device = str(device)
  if args.streaming:
    from .streaming.runner import run_streaming_conversion

    run_streaming_conversion(args,
                             dist=dist,
                             rank=rank,
                             device=device,
                             planner_allowlist=planner_allowlist)
    return
  if rank == 0:
    source_model, save_dir, in_place = _prepare_save_dir(args.model_path, args.save_dir)
  if dist is not None:
    dist.barrier()
  if rank != 0:
    source_model, save_dir, in_place = _resolve_paths(args.model_path, args.save_dir)

  source_dir = save_dir if in_place else _resolve_source_tree(source_model, save_dir)
  if in_place:
    source_snapshot = snapshot_source_files(source_dir)
    logger.info("Quantizing in place; original files will remain unchanged.")
  elif rank == 0:
    _copy_source_tree(source_dir, save_dir, source_model, args)
    source_snapshot = None
  else:
    source_snapshot = None
  if dist is not None:
    dist.barrier()
  logger.info("Loading pipeline from %s ...", save_dir)
  torch_dtype = _resolve_torch_dtype(args.torch_dtype)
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
  tp_plans = {}
  global_configs = {}
  if args.tp_size > 1:
    import copy
    from contextlib import ExitStack

    from ..caching import enable_cache
    from ..distributed import ParallelismBackend, ParallelismConfig
    from ..distributed.config import force_native_tp_runtime
    from ..quantization.presharded import TpPlanCollector

    logger.info("Sharding the transformer for TP=%d before quantization ...", args.tp_size)
    collectors = {}
    with force_native_tp_runtime(), ExitStack() as stack:
      for name, transformer in iter_transformer_modules(pipe):
        if hasattr(transformer, "config"):
          global_configs[name] = copy.deepcopy(transformer.config)
        collectors[name] = stack.enter_context(TpPlanCollector(transformer))
      pipe = enable_cache(
        pipe,
        cache_config=None,
        parallelism_config=ParallelismConfig(
          tp_size=args.tp_size,
          backend=ParallelismBackend.AUTO,
        ),
      )
    for name, transformer in iter_transformer_modules(pipe):
      if name in collectors:
        tp_plans[name] = collectors[name].plan(transformer, args.tp_size)
        if not tp_plans[name]["layers"] and not tp_plans[name].get("fused_projections"):
          raise ValueError(f"The TP planner of {name} ({type(transformer).__name__}) recorded no "
                           "sharded layer, so the per-rank checkpoint would not be replayable. "
                           "Convert without --parallel-config and use runtime TP for it.")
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
        overrides["serialize_to"] = str(
          _component_checkpoint_dir(save_dir, name, args.tp_size, rank))
      config = build_quantize_config(args, **overrides)
      if args.tp_size > 1 and config.is_svdq():
        config._tp_baked_local_shards = True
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
      fp4_kwargs=_text_encoder_fp4_kwargs(args, text_type),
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
  sharded_components = [
    name for name, _ in iter_transformer_modules(pipe)
    if args.tp_size > 1 and name in tp_plans and name in component_configs
  ]
  if dist is not None:
    dist.barrier()
  manifest = save_quantized_pipeline(
    pipe,
    save_dir,
    component_configs,
    source_model=source_model,
    source_dir=source_dir,
    source_snapshot=source_snapshot,
    in_place=in_place,
    tp_size=args.tp_size,
    tp_rank=rank,
    sharded_components=sharded_components,
    tp_plans=tp_plans,
    global_configs=global_configs,
  )
  if dist is not None:
    dist.barrier()
    dist.destroy_process_group()
  if rank != 0:
    return
  logger.info("Quantized pipeline manifest saved to %s", manifest)
  parallel_arg = f" --parallel-config 'tp={args.tp_size}'" if args.tp_size > 1 else ""
  logger.info("Conversion complete. Generate with:")
  logger.info("  python3 -m cache_dit.generate %s%s", shlex.quote(str(save_dir)), parallel_arg)
  logger.info("Serve with:")
  logger.info("  python3 -m cache_dit.serve %s%s", shlex.quote(str(save_dir)), parallel_arg)


def main() -> None:
  entrypoint()


if __name__ == "__main__":
  main()
