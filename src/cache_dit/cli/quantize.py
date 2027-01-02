"""`--quantize-config` / `--svdq-config` resolution and quantization application."""

import json
import os
import tempfile
from typing import Any, Dict, List, Optional

import torch
from diffusers import DiffusionPipeline
from diffusers.quantizers import PipelineQuantizationConfig

from ..caching import BlockAdapter
from ..launch_config import _normalize_exclude_layers, _replay_plan_exclude_layers
from ..logger import init_logger
from ..quantization import quantize, QuantizeConfig
from ..quantization.backend import QuantizeBackend
from ..quantization.components import quantize_text_encoder
from ..quantization.config import DEFAULT_EXCLUDE_LAYERS
from ..quantization.config import _resolve_svdq_kwargs
from ..quantization.config import TEXT_ENCODER_QUANT_TYPES
from ..quantization.coverage_report import maybe_report_transformer_quant_coverage
from ..quantization.svdquant.deferred import (
  maybe_finalize_deferred_svdq_pipe_move as maybe_finalize_deferred_svdq_pipe_move,
  register_deferred_few_shot_pipeline_move_callbacks as _register_shared_move_callbacks,
  should_defer_few_shot_pipeline_move as _should_defer_shared_move,
  should_skip_initial_few_shot_pipeline_move as _should_skip_shared_move,
)
from ..utils import assign_transformer
from ..utils import declare_repeated_blocks
from ..utils import iter_transformer_modules
from ..utils import parse_text_encoder
from ..utils import resolve_pipe
from ..utils import resolve_transformer
from .params import (
  normalize_quantize_params,
  parse_param_pairs,
  resolve_param_pairs,
  QUANTIZE_PARAM_SPECS,
  SVDQ_PARAM_SPECS,
)
from .parallel import get_rank_device

logger = init_logger(__name__)

__all__ = ["maybe_finalize_deferred_svdq_pipe_move"]


class SvdqPtqCliQuantizationError(ValueError):
  """Raised when an online generate/serve CLI requests an SVDQ PTQ quant type."""


def _reject_online_svdq_ptq_quant_type(quant_type: str | None) -> None:
  """Fail closed on SVDQ PTQ names passed to generate/serve instead of ``cache-dit-convert``.

  :param quant_type: Resolved ``--quantize-config`` quant type, or ``None`` when disabled.
  :raises SvdqPtqCliQuantizationError: If ``quant_type`` is an SVDQ PTQ (non-``_dq``) type.
  """

  if not quant_type:
    return
  from ..quantization.serialization import _is_svdq_ptq_quant_type

  if _is_svdq_ptq_quant_type(str(quant_type)):
    raise SvdqPtqCliQuantizationError(
      f"SVDQ PTQ quant type {quant_type!r} is not supported for generate/serve online "
      "quantization: SVDQ PTQ quant types require cache-dit-convert --streaming with a "
      "calibration_spans_path sidecar (or Python QuantizeConfig with calibrate_fn). Convert the "
      "model first with cache-dit-convert, or choose an SVDQ _dq quant type.")


def parse_quant_communicate_params(value: str) -> Optional[Dict[str, str]]:
  """Parse `--quant-communicate-config "k=v,k=v"` into raw options.

  :param value: Raw argument value.
  :returns: Raw string options, or None for an empty value.
  """
  return parse_param_pairs(value, "--quant-communicate-config", "'bits=6,quant_type=per_group_32'")


def _base_svdq_kwargs(args) -> Dict[str, Any]:
  """Build SVDQ kwargs, including the unified SVDQ offload mode options."""

  offload = getattr(args, "offload_fields", None) or {}
  svdq_offload = offload.get("type") == "svdq"
  quant_type = getattr(args, "quantize_type", None) or ""
  # Post-training quantization smooths from the calibrated activation spans, so its CLI default is
  # `activation`; only dynamic quantization keeps the data-free `identity` default.
  is_ptq = quant_type.startswith("svdq") and not quant_type.endswith("_dq")
  return {
    "smooth_strategy": "activation" if is_ptq else "identity",
    "calibrate_precision": "low",
    "runtime_kernel": None,
    "lora_layout": None,
    "quantize_device": "cuda",
    "offload_quantized_layers_to_cpu": offload.get("offload_quantized_layers_to_cpu", False),
    "layerwise_offload": svdq_offload,
    "async_transfer": offload.get("async_transfer", True),
    "transfer_buckets": offload.get("transfer_buckets", 4),
    "prefetch_limit": offload.get("prefetch_limit", False),
    "max_copy_streams": offload.get("max_copy_streams"),
    "max_inflight_prefetch_bytes": offload.get("max_inflight_prefetch_bytes"),
    "persistent_buckets": offload.get("persistent_buckets", 0),
    "persistent_bins": offload.get("persistent_bins", 1),
    "defer_move_to_execution_device": offload.get("defer_move_to_execution_device", False),
    "few_shot_steps": 1,
    "few_shot_relax_factor": 1.5,
    "few_shot_relax_top_ratio": 0.25,
    "few_shot_relax_strategy": "auto",
    "few_shot_auto_compile": False,
    "fused_mlp": False,
  }


def _derive_cli_svdq_kwargs(kwargs: Dict[str, Any], args, explicit: set) -> None:
  """Apply the CLI rules that tie SVDQ options to each other and to `--compile`.

  A key the user passed explicitly always wins over the derived value.

  :param kwargs: Resolved SVDQ kwargs, updated in place.
  :param args: Parsed CLI namespace.
  :param explicit: Keys the user passed on the command line.
  """

  if kwargs["layerwise_offload"] and "offload_quantized_layers_to_cpu" not in explicit:
    kwargs["offload_quantized_layers_to_cpu"] = True
  few_shot = kwargs["smooth_strategy"] == "few_shot"
  if "few_shot_auto_compile" not in explicit and few_shot and args.compile:
    kwargs["few_shot_auto_compile"] = True
  if ("defer_move_to_execution_device" not in explicit and few_shot
      and kwargs["offload_quantized_layers_to_cpu"]):
    kwargs["defer_move_to_execution_device"] = True


def _resolve_cli_quantization(args) -> None:
  """Resolve `--quantize-config` / `--svdq-config` into `args`.

  Any `--quantize-config` key other than `text_encoder` turns on transformer quantization, so
  `args.quantize` is derived here. `args.quantize_fields` and `args.svdq_kwargs` hold the
  resolved options and are what the quantization helpers read; `quantize_type` and
  `quantize_exclude_layers` are also exposed as plain attributes because models set them
  programmatically.
  """

  from ..quantization.serialization import detect_quantized_pipeline

  model_path = getattr(args, "model_path", None)
  manifest = detect_quantized_pipeline(model_path) if model_path else None
  args.quantized_pipeline_manifest = manifest
  args.quantized_svdq_overrides = {}
  streaming_resume = (manifest is not None and bool(getattr(args, "streaming", False))
                      and bool(getattr(args, "resume", False))
                      and isinstance(manifest.get("streaming"), dict))
  if manifest is not None and not streaming_resume:
    if getattr(args, "explain_quant_plan", False):
      raise ValueError("--explain-quant-plan requires --quantize-config on a float model; a "
                       "pre-quantized pipeline checkpoint already contains quantized weights.")
    if args.quantize_params is not None:
      raise ValueError("A quantized pipeline checkpoint already contains quantized weights; "
                       "--quantize-config cannot be applied again.")
    entries = list(manifest["components"].values())
    has_svdq = any(entry.get("serialization") == "svdq" for entry in entries)
    raw_svdq = args.svdq_params or {}
    if raw_svdq and not has_svdq:
      raise ValueError("--svdq-config requires a checkpoint containing an SVDQ component.")
    resolved_svdq = resolve_param_pairs(raw_svdq, SVDQ_PARAM_SPECS, "--svdq-config")
    unsupported = set(resolved_svdq) - {"runtime_kernel", "lora_layout"}
    if unsupported:
      raise ValueError("Only runtime_kernel and lora_layout may override a serialized SVDQ "
                       f"checkpoint; got {sorted(unsupported)}.")
    args.quantized_svdq_overrides = resolved_svdq
    if getattr(args, "offload_type", None) == "svdq":
      if not has_svdq:
        raise ValueError("--offload-config type=svdq requires an SVDQ checkpoint.")
      args.module_layerwise_cpu_offload = True
    args.quantize = False
    args.quantize_type = None
    args.quantize_exclude_layers = None
    args._quantize_exclude_layers_inherited = None
    args.quantize_fields = {}
    args.svdq_kwargs = None
    return

  args.quantize_params = normalize_quantize_params(args.quantize_params)
  fields = resolve_param_pairs(args.quantize_params, QUANTIZE_PARAM_SPECS, "--quantize-config")

  auto_precision = fields.get("auto_precision")
  disabled_auto_only = (auto_precision is not None and auto_precision.get("enabled") is False
                        and set(fields) == {"auto_precision"})
  if auto_precision is not None and "quant_type" not in fields and not disabled_auto_only:
    raise ValueError("--quantize-config auto_precision requires an explicit quant_type in the "
                     "same option group; only auto_precision=enabled=false may appear alone.")
  # `text_encoder` on its own only quantizes the text encoder. A disabled auto-precision block on
  # its own is a no-op; with an explicit base type it deliberately requests all-low quantization.
  args.quantize = False if disabled_auto_only else bool(set(fields) - {"text_encoder"})
  args.quantize_type = (fields.get("quant_type") or "float8_per_row") if args.quantize else None
  if getattr(args, "explain_quant_plan", False):
    if not args.quantize:
      raise ValueError("--explain-quant-plan requires --quantize-config with transformer "
                       "quantization (e.g. 'nvfp4,cache_dit').")
    if fields.get("auto_precision") is not None:
      raise ValueError("--explain-quant-plan audits explicit precision_plan/quant_type "
                       "configurations; it does not support auto_precision.")
    if (args.quantize_type in ("bitsandbytes_4bit", "bnb_4bit", "w8a8_npu")
        or fields.get("backend") in ("torchao", "mindiesd") or str(args.quantize_type).startswith(
          ("svdq", "fp6_", "mxfp6_", "w6a6", "mxfp4"))):
      raise ValueError("--explain-quant-plan supports only native cache_dit FP8/NVFP4 "
                       "quantization.")
  if fields.get("text_encoder") is True:
    if args.quantize_type is None:
      raise ValueError("--quantize-config 'text_encoder=true' needs a transformer quant_type, "
                       "e.g. 'quant_type=float8_per_row,text_encoder=true'.")
    if args.quantize_type not in TEXT_ENCODER_QUANT_TYPES:
      raise ValueError(
        f"--quantize-config 'text_encoder=true' got quant_type {args.quantize_type}, "
        f"which is not a text encoder type: {TEXT_ENCODER_QUANT_TYPES}.")
    fields["text_encoder"] = args.quantize_type

  args.quantize_exclude_layers = fields.get("exclude_layers")
  args._quantize_exclude_layers_inherited = None
  if args.quantize_exclude_layers is None:
    # Resolve replay inheritance before any model factory injects its own exclusions: the
    # inherited exact list must reach `build_quantize_config` untouched by the additive merge,
    # and a non-empty inherited list also keeps a model hook from overwriting it.
    inherited = _replay_plan_exclude_layers(auto_precision)
    if inherited is not None:
      args.quantize_exclude_layers = list(inherited)
      args._quantize_exclude_layers_inherited = list(inherited)
  args.quantize_fields = fields

  # The converter sets `_allow_svdq_ptq_quantize` and applies its own streaming sidecar gate.
  if not getattr(args, "_allow_svdq_ptq_quantize", False):
    _reject_online_svdq_ptq_quant_type(args.quantize_type)

  is_svdq = args.quantize_type is not None and args.quantize_type.startswith("svdq")
  if getattr(args, "offload_type", None) == "svdq" and not is_svdq:
    raise ValueError("--offload-config type=svdq requires an svdq_* transformer quant_type.")
  raw_svdq = args.svdq_params or {}
  if raw_svdq and not is_svdq:
    raise ValueError(f"--svdq-config requires an svdq_* quant_type, got {args.quantize_type!r}.")
  kwargs = None
  if is_svdq:
    kwargs = _base_svdq_kwargs(args)
    kwargs.update(resolve_param_pairs(raw_svdq, SVDQ_PARAM_SPECS, "--svdq-config"))
    explicit = set(raw_svdq) | set(getattr(args, "offload_fields", None) or {})
    _derive_cli_svdq_kwargs(kwargs, args, explicit)
    # Fail on a bad value here rather than after the model has been loaded.
    _resolve_svdq_kwargs(kwargs)
  args.svdq_kwargs = kwargs

  backend = _resolve_cli_quantize_backend(args)
  if backend == QuantizeBackend.MINDIESD or args.quantize_type == "w8a8_npu":
    # Use the resolved backend for generate preflight and the converter guard.
    fields["backend"] = build_quantize_config(args).backend.value.lower()
    executor = getattr(args, "executor", None)
    if executor is not None and (executor != "ray" or getattr(args, "ray_device", None) != "npu"):
      raise ValueError("MindIE-SD W8A8 requires native Ascend generate or --ray-device npu.")
    if (any(
        getattr(args, flag, False)
        for flag in ("parallel_type", "parallel_text_encoder", "parallel_vae",
                     "parallel_controlnet")) or int(os.environ.get("WORLD_SIZE", "1")) > 1):
      raise ValueError("MindIE-SD W8A8 requires single-device inference.")
    if getattr(args, "compile", False) or getattr(args, "offload_type", None) is not None:
      raise ValueError("MindIE-SD W8A8 requires eager Transformer inference without offload.")
    if fields.get("text_encoder") is not None:
      raise ValueError("MindIE-SD W8A8 supports Transformer quantization only.")


def _should_defer_few_shot_pipeline_move(transformer) -> bool:
  return _should_defer_shared_move(transformer)


def _should_skip_initial_few_shot_pipeline_move(transformer) -> bool:
  return _should_skip_shared_move(transformer)


def _register_deferred_few_shot_pipeline_move_callbacks(args, pipe) -> bool:
  if (pipe is None or args.device_map_balance or args.cpu_offload or args.sequential_cpu_offload
      or args.module_layerwise_cpu_offload):
    return False
  _, device = get_rank_device()
  return _register_shared_move_callbacks(pipe, device)


def _resolve_cli_quantize_exclude_layers(args) -> Optional[List[str]]:
  """Resolve `--quantize-config exclude_layers` for `QuantizeConfig`.

  A ``policy="replay"`` plan without an explicit user ``exclude_layers`` inherits the exact
  patterns recorded in its report; those were written to ``args`` before model-specific exclusion
  hooks ran and are returned verbatim (no additive default merge) unless a hook replaced them.
  Explicit values keep the additive CLI semantics: unset (``None``) lets ``QuantizeConfig`` apply
  its built-in default table, an explicit empty value requests no user-level exclusions, and a
  non-empty list appends to the default table.

  :param args: CLI arguments.
  :returns: The resolved patterns, or None when the flag is absent.
  """
  extra = getattr(args, "quantize_exclude_layers", None)
  inherited = getattr(args, "_quantize_exclude_layers_inherited", None)
  if inherited is not None and extra == inherited:
    return list(inherited)
  return _normalize_exclude_layers(extra)


def _quantize_fields(args) -> Dict[str, Any]:
  """Return the resolved `--quantize-config`, or an empty mapping when post-processing was skipped.

  :param args: Parsed CLI namespace.
  :returns: The resolved options.
  """

  return getattr(args, "quantize_fields", None) or {}


def _resolve_cli_quantize_backend(args) -> QuantizeBackend:
  """Resolve the quantization backend, mapping an omitted value to AUTO.

  :param args: Parsed CLI namespace.
  :returns: Resolved backend enum.
  """

  value = _quantize_fields(args).get("backend")
  return QuantizeBackend.AUTO if value is None else QuantizeBackend.from_str(value)


def build_quantize_config(args, **overrides) -> QuantizeConfig:
  """Build the transformer `QuantizeConfig` from the resolved CLI quantization options.

  :param args: Parsed CLI namespace, post-processed or with `quantize_type` set directly.
  :param overrides: Fields that replace the CLI values.
  :returns: The validated config.
  """

  svdq_kwargs = getattr(args, "svdq_kwargs", None)
  # `quantize_type` is None when only the text encoder is quantized (`text_encoder` override below).
  if (args.quantize_type or "").startswith("svdq") and svdq_kwargs is None:
    # `quantize_type` was set after post-processing, so no SVDQ options were resolved yet.
    svdq_kwargs = _base_svdq_kwargs(args)
    _derive_cli_svdq_kwargs(svdq_kwargs, args, explicit=set())
  fields = _quantize_fields(args)
  return QuantizeConfig(
    **{
      "backend": _resolve_cli_quantize_backend(args),
      "quant_type": args.quantize_type,
      "regional_quantize": fields.get("regional_quantize", True),
      "per_tensor_fallback": fields.get("per_tensor_fallback", True),
      "exclude_layers": _resolve_cli_quantize_exclude_layers(args),
      "precision_plan": fields.get("precision_plan"),
      "observer": fields.get("observer"),
      "auto_precision": fields.get("auto_precision"),
      "fp4_kwargs": fields.get("fp4_kwargs"),
      "svdq_kwargs": svdq_kwargs,
      "fp8_fused_mlp": bool(fields.get("fp8_fused_mlp")),
      "fp4_fused_mlp": bool(fields.get("fp4_fused_mlp")),
      "mxfp4_quantize_device": fields.get("mxfp4_quantize_device", "auto"),
      "verbose": bool(fields.get("verbose")),
      **overrides,
    })


def _maybe_enable_opaque_torchao_fp8(args, backend: QuantizeBackend) -> None:
  if (args.compile and args.cuda_graph and args.quantize_type == "float8_per_row"
      and backend == QuantizeBackend.TORCHAO):
    from ..quantization.torchao.scaled_mm import enable_opaque_torchao_float8_scaled_mm

    enable_opaque_torchao_float8_scaled_mm()


def _quant_plan_report_path(args) -> str:
  """Return the report path next to ``--save-path`` or in the working directory.

  :param args: Parsed CLI namespace.
  :returns: Destination path for ``quant_plan_report.json``.
  """

  save_path = getattr(args, "save_path", None)
  directory = os.path.dirname(os.path.abspath(save_path)) if save_path else os.getcwd()
  return os.path.join(directory, "quant_plan_report.json")


def _is_rank_zero() -> bool:
  """Return whether the current process writes the shared rank-0 report."""

  return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0


def _write_json_report(path: str, payload: Any) -> None:
  """Atomically write a JSON document next to its destination directory.

  :param path: Destination path.
  :param payload: JSON-serializable report object.
  """

  directory = os.path.dirname(path)
  os.makedirs(directory, exist_ok=True)
  tmp_name = None
  try:
    with tempfile.NamedTemporaryFile(mode="w",
                                     encoding="utf-8",
                                     dir=directory,
                                     prefix=".quant_plan_report_",
                                     suffix=".tmp",
                                     delete=False) as handle:
      tmp_name = handle.name
      json.dump(payload, handle, indent=2, sort_keys=True)
      handle.write("\n")
    os.replace(tmp_name, path)
  finally:
    if tmp_name is not None and os.path.exists(tmp_name):
      os.remove(tmp_name)


def _maybe_explain_quant_plan(args, pipe_or_adapter) -> None:
  """Write the read-only quantization plan report before any quantization happens.

  Every rank validates and computes the report so failures stay symmetric; only rank 0 writes
  ``quant_plan_report.json`` (atomically) and logs the summary.

  :param args: Parsed CLI namespace.
  :param pipe_or_adapter: Pipeline or block adapter whose primary transformer is audited.
  """

  if not getattr(args, "explain_quant_plan", False):
    return
  if not getattr(args, "quantize", False):
    raise ValueError("--explain-quant-plan requires --quantize-config with transformer "
                     "quantization (e.g. 'nvfp4,cache_dit').")
  pipe = pipe_or_adapter.pipe if isinstance(pipe_or_adapter, BlockAdapter) else pipe_or_adapter
  _, transformer = resolve_transformer(pipe)
  if not isinstance(transformer, torch.nn.Module):
    raise ValueError("--explain-quant-plan could not find a transformer module in the pipeline.")
  from ..quantization.plan_report import explain_quantize_plan

  report = explain_quantize_plan(transformer, build_quantize_config(args))
  if not _is_rank_zero():
    return
  path = _quant_plan_report_path(args)
  _write_json_report(path, report)
  counts = {qtype: entry["count"] for qtype, entry in report["quantized_by_type"].items()}
  logger.info("Quantization plan report written to %s", path)
  logger.info(
    "[explain] scope=%s types=%s excluded=%d filtered=%d skipped=%d "
    "zero-match patterns=%s", report["scope"], counts, report["excluded_layers_count"],
    report["filter_rejected_count"], report["skipped_layers_count"], report["zero_match_patterns"])


def _transformer_quantize_targets(pipe_or_adapter) -> List[tuple[str, Any]]:
  """Return the transformer components a CLI quantization request will quantize.

  :param pipe_or_adapter: Pipeline or block adapter resolved by the CLI.
  :returns: ``(component_name, module)`` pairs, primary transformer first.
  """

  if isinstance(pipe_or_adapter, BlockAdapter) and pipe_or_adapter.transformer is not None:
    flattened = BlockAdapter.flatten(pipe_or_adapter.transformer)
    modules = flattened if isinstance(flattened, list) else [flattened]
    return [("transformer", module) for module in modules]
  return [(name or "transformer", module)
          for name, module in iter_transformer_modules(pipe_or_adapter)]


def preflight_online_quantize_targets(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> None:
  """Fail fast when a component requested for online quantization was already quantized.

  Runs before any block declaration, module replacement, explain-plan report or cache hook so a
  rejected call leaves the pipeline untouched. The ``bitsandbytes_4bit`` path is skipped on
  purpose: cache-dit leaves it to diffusers (`PipelineQuantizationConfig`) and never quantizes
  those components online.

  :param args: Parsed CLI namespace, post-processed or with quantization fields set directly.
  :param pipe_or_adapter: Pipeline or block adapter the CLI is about to optimize.
  :raises ValueError: When a requested target component was already quantized by diffusers.
  """

  from ..quantization.diffusers_guard import assert_not_diffusers_quantized

  quantize_type = getattr(args, "quantize_type", None)
  skip_types = ("bitsandbytes_4bit", "bnb_4bit")
  if getattr(args, "quantize", False) and quantize_type not in skip_types:
    for name, transformer in _transformer_quantize_targets(pipe_or_adapter):
      if isinstance(transformer, torch.nn.Module):
        assert_not_diffusers_quantized(transformer, component=name)
  text_encoder_type = _quantize_fields(args).get("text_encoder")
  if text_encoder_type not in (None, *skip_types):
    pipe = resolve_pipe(pipe_or_adapter)
    if pipe is None:
      pipe = pipe_or_adapter
    text_encoder, text_encoder_name = parse_text_encoder(pipe)
    if isinstance(text_encoder, torch.nn.Module):
      assert_not_diffusers_quantized(text_encoder, component=text_encoder_name or "text_encoder")


def _tp_parallel_requested(args) -> bool:
  """Return whether the CLI request enables tensor parallelism.

  :param args: Parsed CLI namespace.
  :returns: True when TP degrees, tp_overlap or tp_sequence_parallel are active.
  """

  if getattr(args, "tp_overlap", False) or getattr(args, "tp_sequence_parallel", False):
    return True
  degrees = getattr(args, "parallel_degrees", None) or {}
  if int(degrees.get("tp", 1) or 1) > 1:
    return True
  parallel_type = getattr(args, "parallel_type", None)
  return isinstance(parallel_type, str) and "tp" in parallel_type.split("_")


def preflight_unfused_lora_targets(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> None:
  """Fail fast on tensor parallelism combined with an unfused LoRA adapter.

  ``--disable-fuse-lora`` keeps PEFT LoRA wrappers around ``base_layer`` modules; tensor
  parallel plans target the logical linear paths (for example ``...to_q``), which then resolve to
  the PEFT wrapper instead of a linear layer, so TP cannot shard the quantized base weights. This
  preflight runs before any block declaration, module replacement or parallel planner setup.

  :param args: Parsed CLI namespace, post-processed or with parallel/quantization fields set.
  :param pipe_or_adapter: Pipeline or block adapter the CLI is about to optimize.
  :raises ValueError: When tensor parallelism is requested with an unfused PEFT LoRA adapter.
  """

  if not getattr(args, "disable_fuse_lora", False) or not _tp_parallel_requested(args):
    return
  from ..quantization.shard import has_peft_lora_wrapper

  for name, transformer in _transformer_quantize_targets(pipe_or_adapter):
    if isinstance(transformer, torch.nn.Module) and has_peft_lora_wrapper(transformer):
      raise ValueError(
        f"--disable-fuse-lora keeps the LoRA adapter on {name} as unfused PEFT layers, which "
        "is not supported with tensor parallelism (tp>1, tp_overlap or tp_sequence_parallel): "
        "the TP plan shards fused base weights only. Drop --disable-fuse-lora to fuse the LoRA "
        "weights before tensor parallelism, or run the unfused LoRA adapter on a single device.")


def prepare_cli_transformer_quantize_config(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> Optional[QuantizeConfig]:
  """Prepare transformer quantization metadata and return a ``QuantizeConfig`` for ``enable_cache``.

  Returns ``None`` for loaders/backends handled outside ``quantize()`` (bitsandbytes, MindIE-SD) or
  when transformer quantization is disabled.
  """
  preflight_unfused_lora_targets(args, pipe_or_adapter)
  if not getattr(args, "quantize", False):
    return None
  if not getattr(args, "_allow_svdq_ptq_quantize", False):
    _reject_online_svdq_ptq_quant_type(getattr(args, "quantize_type", None))
  if args.quantize_type in ("bitsandbytes_4bit", "bnb_4bit"):
    return None
  preflight_online_quantize_targets(args, pipe_or_adapter)
  backend = _resolve_cli_quantize_backend(args)
  if backend == QuantizeBackend.MINDIESD:
    return None
  _maybe_enable_opaque_torchao_fp8(args, backend)
  if isinstance(pipe_or_adapter, BlockAdapter) and pipe_or_adapter.transformer is not None:
    transformers = BlockAdapter.flatten(pipe_or_adapter.transformer)
  else:
    transformers = [transformer for _, transformer in iter_transformer_modules(pipe_or_adapter)]
  for transformer in transformers:
    if isinstance(transformer, torch.nn.Module):
      declare_repeated_blocks(transformer)
  _maybe_explain_quant_plan(args, pipe_or_adapter)
  return build_quantize_config(args)


def maybe_quantize_transformer(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> DiffusionPipeline | BlockAdapter:
  preflight_unfused_lora_targets(args, pipe_or_adapter)
  # Quantize transformer by default if quantization is enabled
  if args.quantize:
    if not getattr(args, "_allow_svdq_ptq_quantize", False):
      _reject_online_svdq_ptq_quant_type(getattr(args, "quantize_type", None))
    backend = _resolve_cli_quantize_backend(args)
    _maybe_enable_opaque_torchao_fp8(args, backend)

    if args.quantize_type in ("bitsandbytes_4bit", "bnb_4bit"):
      logger.debug("bitsandbytes_4bit quantization should be handled by"
                   " PipelineQuantizationConfig in from_pretrained.")
      return pipe_or_adapter

    if isinstance(pipe_or_adapter, BlockAdapter):
      pipe = pipe_or_adapter.pipe
      assert pipe is not None, "Please quantize transformer manually if pipe is None."
    else:
      pipe = pipe_or_adapter

    preflight_online_quantize_targets(args, pipe_or_adapter)

    if backend == QuantizeBackend.MINDIESD:
      from ..quantization.mindiesd import quantize_mindiesd_transformer

      quantize_mindiesd_transformer(pipe, build_quantize_config(args))
      return pipe_or_adapter

    # A pipeline may keep its denoising transformer under another name — MiniMax-H3 loads
    # `transformer_ref` for `ref2va` — and only ever one of the two exists.
    transformer_name, transformer = resolve_transformer(pipe)
    # Regional scoping needs `_repeated_blocks`, which a few diffusers models never declare.
    declare_repeated_blocks(transformer)
    _maybe_explain_quant_plan(args, pipe_or_adapter)
    if transformer is None:
      logger.warning("quantize is set but no transformer found in the pipeline.")
    elif not isinstance(transformer, torch.nn.Module):
      logger.warning("Cannot quantize %s: %s is not a torch.nn.Module.", transformer_name,
                     transformer.__class__.__name__)
    else:
      logger.info("Quantizing transformer module '%s' (%s) to %s (backend=%s) ...",
                  transformer_name, transformer.__class__.__name__, args.quantize_type,
                  backend.name)
      transformer = quantize(
        transformer,
        quantize_config=build_quantize_config(args),
      )
      assign_transformer(pipe, transformer, name=transformer_name)

    for secondary_name, secondary in iter_transformer_modules(pipe)[1:]:
      declare_repeated_blocks(secondary)
      logger.info("Quantizing transformer module '%s' (%s) to %s (backend=%s) ...", secondary_name,
                  secondary.__class__.__name__, args.quantize_type, backend.name)
      secondary = quantize(
        secondary,
        quantize_config=build_quantize_config(args),
      )
      assign_transformer(pipe, secondary, name=secondary_name)

  return pipe_or_adapter


def _text_encoder_exclude_layers() -> List[str]:
  """Return exclusions suitable for Transformers text encoders.

  The DiT-only bare ``mod`` pattern also matches every ``model.*`` submodule in
  Qwen3-VL, which would silently leave all transformer layers unquantized.

  :returns: Default exclusions without the DiT-only bare ``mod`` pattern.
  """

  return [pattern for pattern in DEFAULT_EXCLUDE_LAYERS if pattern != "mod"]


def _text_encoder_fp4_kwargs(args, text_encoder_type: str) -> Optional[Dict[str, Any]]:
  """Return the transformer ``fp4_kwargs`` only for NVFP4 text-encoder quantization.

  :param args: Parsed CLI namespace.
  :param text_encoder_type: Resolved text-encoder quant type.
  :returns: Inherited ``fp4_kwargs`` for NVFP4 encoders, else ``None``.
  """

  if text_encoder_type not in ("nvfp4", "nvfp4_weight_only"):
    return None
  return _quantize_fields(args).get("fp4_kwargs")


def maybe_quantize_text_encoder(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> DiffusionPipeline | BlockAdapter:
  maybe_report_transformer_quant_coverage(args, pipe_or_adapter)
  text_encoder_type = _quantize_fields(args).get("text_encoder")
  if text_encoder_type is None:
    return pipe_or_adapter
  if text_encoder_type in ("bitsandbytes_4bit", "bnb_4bit"):
    logger.debug("bitsandbytes_4bit quantization is handled by PipelineQuantizationConfig.")
    return pipe_or_adapter
  preflight_online_quantize_targets(args, pipe_or_adapter)
  fp4_kwargs = _text_encoder_fp4_kwargs(args, text_encoder_type)
  return quantize_text_encoder(
    pipe_or_adapter,
    build_quantize_config(
      args,
      quant_type=text_encoder_type,
      svdq_kwargs=None,
      fp8_fused_mlp=False,
      fp4_fused_mlp=False,
      fp4_kwargs=fp4_kwargs,
      exclude_layers=_text_encoder_exclude_layers(),
    ),
  )


def pipe_quant_bnb_4bit_config(
  args,
  components_to_quantize: Optional[List[str]] = ["text_encoder"],
) -> Optional[PipelineQuantizationConfig]:
  text_encoder_type = _quantize_fields(args).get("text_encoder")
  if text_encoder_type is None and not args.quantize:
    return None

  if components_to_quantize:
    # Remove all components if quantize type is not bitsandbytes_4bit
    if args.quantize_type != "bitsandbytes_4bit":
      if "transformer" in components_to_quantize:
        components_to_quantize.remove("transformer")
      if "transformer_2" in components_to_quantize:
        components_to_quantize.remove("transformer_2")
    if text_encoder_type != "bitsandbytes_4bit":
      if "text_encoder" in components_to_quantize:
        components_to_quantize.remove("text_encoder")
      if "text_encoder_2" in components_to_quantize:
        components_to_quantize.remove("text_encoder_2")

    # Remove text encoder if parallel_text_encoder is enabled
    if args.parallel_text_encoder:
      if "text_encoder" in components_to_quantize:
        components_to_quantize.remove("text_encoder")
      if "text_encoder_2" in components_to_quantize:
        components_to_quantize.remove("text_encoder_2")

  if components_to_quantize:
    quantization_config = ((PipelineQuantizationConfig(
      quant_backend="bitsandbytes_4bit",
      quant_kwargs={
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.bfloat16,
      },
      components_to_quantize=components_to_quantize,
    )) if args.quantize or text_encoder_type is not None else None)
  else:
    quantization_config = None

  return quantization_config
