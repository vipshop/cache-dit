"""Post-quantization linear coverage reports and the optional parameter-coverage gate.

The report inspects the actual modules of the primary transformer after online quantization and
counts linear layers with two metrics: ``layer_coverage`` (quantized linear layers over scanned
linear layers) and ``param_coverage`` (quantized logical weight elements over all scanned logical
weight elements). The optional ``--quant-min-coverage`` gate applies to ``param_coverage`` only.
Missing per-backend details are reported as ``null`` rather than zero.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch import nn

from ..logger import init_logger
from .config import QuantizeConfig
from .fp4.linear import NVFP4Linear, NVFP4WeightOnlyLinear
from .fp8.linear import QW8A8Linear, QW8A16Linear
from .native_guard import NativeQuantizedLinearMixin

logger = init_logger(__name__)

DEFAULT_COVERAGE_REPORT_NAME = "quant_coverage_report.json"
REPORT_VERSION = 1
GATE_METRIC = "param_coverage"

_QUANTIZED_ATTRS = (
  "_fp8_quantized_layers",
  "_fp4_quantized_layers",
  "_fp6_quantized_layers",
  "_mxfp4_quantized_layers",
)
_SKIPPED_ATTRS = (
  "_fp8_skipped_layers",
  "_fp4_skipped_layers",
  "_fp6_skipped_layers",
  "_mxfp4_skipped_layers",
)
_TORCHAO_FALLBACK_ATTR = "_torchao_tp_rowwise_fallback_layers"
_TP_LINEAR_CLASS = None


def _tp_linear_class():
  global _TP_LINEAR_CLASS
  if _TP_LINEAR_CLASS is None:
    from ..distributed.tensor_parallel.layers import TensorParallelLinear
    _TP_LINEAR_CLASS = TensorParallelLinear
  return _TP_LINEAR_CLASS


def _validate_min_coverage(value: Any) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"--quant-min-coverage must be a finite float in [0, 1], got {value!r}.")
  threshold = float(value)
  if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
    raise ValueError(f"--quant-min-coverage must be a finite float in [0, 1], got {value!r}.")
  return threshold


def _flag_label(report_requested: bool, min_coverage_requested: bool) -> str:
  if report_requested and min_coverage_requested:
    return "--quant-coverage-report/--quant-min-coverage"
  if report_requested:
    return "--quant-coverage-report"
  return "--quant-min-coverage"


def validate_quant_coverage_args(args: Any) -> None:
  """Validate the coverage CLI flags and enable the default report for a bare gate request.

  Must run during argument post-processing before any model weights are loaded. Passing neither
  flag has zero side effects.

  :param args: Parsed CLI namespace, updated in place when only ``--quant-min-coverage`` is given.
  :raises ValueError: For an out-of-range threshold, missing transformer quantization, or an
      unsupported executor/parallel configuration.
  """

  report_requested = getattr(args, "quant_coverage_report", None) is not None
  min_coverage_requested = getattr(args, "quant_min_coverage", None) is not None
  if not report_requested and not min_coverage_requested:
    return
  label = _flag_label(report_requested, min_coverage_requested)
  min_coverage = getattr(args, "quant_min_coverage", None)
  if min_coverage is not None:
    _validate_min_coverage(min_coverage)
  if not getattr(args, "quantize", False):
    raise ValueError(f"{label} requires --quantize-config with transformer quantization "
                     "(e.g. 'float8_per_row,backend=cache_dit').")
  if getattr(args, "executor", None) == "ray" or getattr(args, "ray_device", None) == "npu":
    raise ValueError(f"{label} supports only local single-process execution; the Ray executor "
                     "is not supported.")
  degrees = getattr(args, "parallel_degrees", None) or {}
  world_raw = os.environ.get("WORLD_SIZE")
  world_size = int(world_raw) if world_raw not in (None, "") else 1
  parallel_enabled = (getattr(args, "parallel_type", None) is not None
                      or int(getattr(args, "cfg_parallel_size", 1) or 1) == 2
                      or any(int(degree) > 1 for degree in degrees.values()) or world_size > 1)
  if parallel_enabled:
    raise ValueError(f"{label} supports only local single-process execution; multi-process "
                     "parallelism (--parallel-config / torchrun) is not supported for coverage "
                     "reporting or the coverage gate.")
  if min_coverage_requested and not report_requested:
    args.quant_coverage_report = True


def quant_coverage_report_path(args: Any) -> str:
  """Return the coverage report destination path.

  :param args: Post-processed CLI namespace.
  :returns: Explicit ``--quant-coverage-report PATH`` target, or the default file next to
    ``--save-path`` (or in the working directory when no save path is set).
  """

  report = getattr(args, "quant_coverage_report", None)
  if isinstance(report, str) and report.strip():
    return os.path.abspath(os.path.expanduser(os.path.expandvars(report)))
  save_path = getattr(args, "save_path", None)
  directory = (os.path.dirname(os.path.abspath(os.fspath(save_path))) if save_path else os.getcwd())
  return os.path.join(directory, DEFAULT_COVERAGE_REPORT_NAME)


def _write_report_json(path: str, payload: Dict[str, Any]) -> None:
  directory = os.path.dirname(path) or os.getcwd()
  os.makedirs(directory, exist_ok=True)
  fd, tmp_path = tempfile.mkstemp(prefix=".quant_coverage_report_", suffix=".tmp", dir=directory)
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
      json.dump(payload, handle, indent=2, sort_keys=True)
      handle.write("\n")
    os.replace(tmp_path, path)
  finally:
    if os.path.exists(tmp_path):
      os.remove(tmp_path)


def _is_torchao_weight(weight: Any) -> bool:
  return type(weight).__module__.startswith("torchao") and hasattr(weight, "dequantize")


def _module_has_quantized_payload(module: nn.Module) -> bool:
  if isinstance(module, NativeQuantizedLinearMixin):
    return True
  if getattr(module, "_is_inner_quantized", False):
    return True
  if hasattr(module, "qweight"):
    return True
  if hasattr(module, "weight_packed") and hasattr(module, "weight_scales"):
    return True
  weight = getattr(module, "weight", None)
  if weight is not None:
    if _is_torchao_weight(weight):
      return True
    if getattr(weight, "dtype", None) in (torch.float8_e4m3fn, torch.float8_e5m2, torch.int8):
      return True
  return False


def _is_linear_leaf(module: nn.Module) -> bool:
  if isinstance(module, _tp_linear_class()):
    return True
  if isinstance(module, nn.Linear):
    return True
  if isinstance(module, NativeQuantizedLinearMixin):
    return True
  if hasattr(module, "in_features") and hasattr(module, "out_features"):
    return _module_has_quantized_payload(module)
  return False


def _linear_numel(logical: nn.Module, inner: nn.Module) -> int:
  for candidate in (logical, inner):
    in_features = getattr(candidate, "in_features", None)
    out_features = getattr(candidate, "out_features", None)
    if isinstance(in_features, int) and isinstance(out_features, int) and in_features > 0 \
        and out_features > 0:
      return in_features * out_features
  weight = getattr(inner, "weight", None)
  numel = getattr(weight, "numel", None)
  if callable(numel):
    return int(numel())
  return 0


def _scope_regions(module: nn.Module,
                   config: Optional[QuantizeConfig]) -> List[Tuple[str, nn.Module]]:
  if config is None or not bool(getattr(config, "regional_quantize", True)):
    return [("", module)]
  repeated_blocks = getattr(module, "_repeated_blocks", None) or getattr(
    config, "repeated_blocks", None)
  if not repeated_blocks:
    return [("", module)]
  regions = []
  for name, submodule in module.named_modules():
    if name and submodule.__class__.__name__ in repeated_blocks:
      regions.append((name, submodule))
  return regions or [("", module)]


def _iter_scope_linears(
    module: nn.Module,
    config: Optional[QuantizeConfig]) -> Iterator[Tuple[str, nn.Module, nn.Module]]:
  seen: set[int] = set()
  for prefix, region in _scope_regions(module, config):

    def walk(parent: nn.Module, parent_name: str) -> Iterator[Tuple[str, nn.Module, nn.Module]]:
      for child_name, child in parent.named_children():
        full_name = f"{parent_name}.{child_name}" if parent_name else child_name
        if isinstance(child, _tp_linear_class()):
          if id(child) not in seen:
            seen.add(id(child))
            yield full_name, child, child.linear
          continue
        if _is_linear_leaf(child):
          if id(child) not in seen:
            seen.add(id(child))
            yield full_name, child, child
          continue
        yield from walk(child, full_name)

    yield from walk(region, prefix)


def _metadata_name_sets(module: nn.Module) -> Tuple[set[str], Dict[str, str], bool]:
  quantized_names: set[str] = set()
  for attr in _QUANTIZED_ATTRS:
    value = getattr(module, attr, None)
    if value:
      quantized_names.update(str(name) for name in value)
  skipped_names: Dict[str, str] = {}
  skipped_available = False
  for attr in _SKIPPED_ATTRS:
    value = getattr(module, attr, None)
    if isinstance(value, dict):
      skipped_available = True
      for name, reason in value.items():
        skipped_names[str(name)] = str(reason)
  return quantized_names, skipped_names, skipped_available


def _backend_family(backend: Optional[str], quant_type: Optional[str]) -> str:
  if backend == "torchao":
    return "torchao"
  if backend == "cache_dit":
    qtype = str(quant_type or "").lower()
    if qtype.startswith("svdq") or qtype == "w8a8_npu":
      return "incomplete"
    return "native"
  if backend == "mindiesd":
    return "incomplete"
  return "unknown"


def _infer_backend(module: nn.Module) -> Optional[str]:
  if any(getattr(module, attr, None)
         for attr in _QUANTIZED_ATTRS) or any(hasattr(module, attr) for attr in _SKIPPED_ATTRS):
    return "cache_dit"
  for submodule in module.modules():
    for candidate in (submodule, getattr(submodule, "linear", None)):
      if candidate is None:
        continue
      if isinstance(candidate, (NativeQuantizedLinearMixin, QW8A8Linear, QW8A16Linear, NVFP4Linear,
                                NVFP4WeightOnlyLinear)):
        return "cache_dit"
      if _is_torchao_weight(getattr(candidate, "weight", None)):
        return "torchao"
  return None


def _resolve_quant_type(inner: nn.Module, config: Optional[QuantizeConfig],
                        family: str) -> Optional[str]:
  if isinstance(inner, NVFP4WeightOnlyLinear):
    return "nvfp4_weight_only"
  if isinstance(inner, NVFP4Linear):
    return "nvfp4"
  if isinstance(inner, QW8A16Linear):
    return "float8_weight_only"
  if isinstance(inner, QW8A8Linear):
    mode = getattr(inner, "mode", None)
    if mode in ("per_row", "per_tensor", "per_block"):
      return f"float8_{mode}"
    return None
  class_name = type(inner).__name__
  if class_name == "FP6Linear":
    return "fp6_weight_only"
  if class_name == "FP6W6A6Linear":
    return "fp6_w6a6"
  if class_name == "MXFP4Linear" or (hasattr(inner, "weight_packed")
                                     and hasattr(inner, "weight_scales")):
    config_type = str(getattr(config, "quant_type", "")).lower() if config is not None else ""
    return config_type if config_type.startswith("mxfp4") else "mxfp4_weight_only"
  config_type = str(getattr(config, "quant_type", "")).lower() if config is not None else ""
  if hasattr(inner, "qweight") and (class_name.startswith("SVDQ")
                                    or config_type.startswith("svdq")):
    return config_type if config_type.startswith("svdq") else None
  if family == "incomplete" and config_type:
    return config_type
  return None


def _torchao_type(name: str, config: Optional[QuantizeConfig],
                  fallback_names: set[str]) -> Optional[str]:
  if config is None or getattr(config, "precision_plan", None):
    return None
  if name in fallback_names:
    return "float8_per_tensor"
  quant_type = str(getattr(config, "quant_type", "") or "").lower()
  return quant_type or None


def build_transformer_coverage_report(module: nn.Module,
                                      config: Optional[QuantizeConfig] = None,
                                      *,
                                      component: str = "transformer") -> Dict[str, Any]:
  """Build the post-quantization coverage report for one transformer module.

  :param module: Transformer module after online quantization.
  :param config: Effective quantization config, or ``None`` to infer the backend from modules.
  :param component: Component label recorded in the report.
  :returns: JSON-serializable coverage report (without the gate decision).
  """

  if not isinstance(module, nn.Module):
    raise TypeError(f"Coverage reporting expects an nn.Module, got {type(module)}.")
  backend: Optional[str] = None
  if config is not None and getattr(config, "backend", None) is not None:
    backend = str(getattr(config.backend, "value", config.backend)).lower()
  if backend is None:
    backend = _infer_backend(module)
  quant_type = str(getattr(config, "quant_type", "") or "").lower() or None if config else None
  family = _backend_family(backend, quant_type)

  quantized_meta, skipped_meta, skipped_meta_available = _metadata_name_sets(module)
  fallback_attr = getattr(module, _TORCHAO_FALLBACK_ATTR, None)
  torchao_fallback = set(str(name) for name in fallback_attr) if fallback_attr else set()

  linears = list(_iter_scope_linears(module, config))
  scanned_names = {name for name, _, _ in linears}
  scanned = len(linears)
  quantized = 0
  total_weight = 0
  quantized_weight = 0
  type_counts: Dict[str, int] = {}
  type_resolved = True
  metadata_missing = False
  for name in quantized_meta:
    if name not in scanned_names:
      metadata_missing = True
  for name, logical, inner in linears:
    weight_numel = _linear_numel(logical, inner)
    total_weight += weight_numel
    structural = _module_has_quantized_payload(inner)
    name_quantized = name in quantized_meta
    quantized_flag = structural or name_quantized
    if not quantized_flag:
      continue
    quantized += 1
    quantized_weight += weight_numel
    resolved: Optional[str]
    if family == "torchao" or _is_torchao_weight(getattr(inner, "weight", None)):
      resolved = _torchao_type(name, config, torchao_fallback)
    else:
      resolved = _resolve_quant_type(inner, config, family)
    if resolved is None:
      type_resolved = False
    else:
      type_counts[resolved] = type_counts.get(resolved, 0) + 1

  by_quant_type: Optional[Dict[str, int]]
  if type_resolved and not metadata_missing:
    by_quant_type = dict(sorted(type_counts.items()))
  else:
    by_quant_type = None

  skipped_hist: Optional[Dict[str, int]]
  skipped_names_in_scope: Optional[set[str]]
  excluded_layers: Optional[int]
  if family == "native" and (skipped_meta_available or quantized == 0):
    skipped_names_in_scope = {name for name in skipped_meta if name in scanned_names}
    skipped_hist = {}
    for name in skipped_names_in_scope:
      reason = skipped_meta[name]
      skipped_hist[reason] = skipped_hist.get(reason, 0) + 1
    skipped_hist = dict(sorted(skipped_hist.items()))
    skipped_layers = len(skipped_names_in_scope)
    excluded_layers = max(0, scanned - quantized - skipped_layers)
  else:
    skipped_names_in_scope = None
    skipped_hist = None
    skipped_layers = None
    excluded_layers = None

  fallback: Optional[Dict[str, Any]] = None
  if family == "torchao" and not (config is not None and getattr(config, "precision_plan", None)):
    fallback = {
      "count": len(torchao_fallback),
      "layers": sorted(torchao_fallback),
      "quant_type": "float8_per_tensor",
    }

  layer_coverage = (float(quantized) / scanned) if scanned > 0 else None
  param_coverage = (float(quantized_weight) / total_weight) if total_weight > 0 else None
  details_complete = bool(family == "native" and by_quant_type is not None
                          and skipped_hist is not None and excluded_layers is not None
                          and not metadata_missing)

  report = {
    "report_version": REPORT_VERSION,
    "scope": "transformer",
    "component": component,
    "component_class": type(module).__name__,
    "backend": backend,
    "quant_type": quant_type,
    "coverage_details_complete": details_complete,
    "scanned_linears": scanned,
    "quantized_linears": quantized,
    "unquantized_linears": scanned - quantized,
    "layer_coverage": layer_coverage,
    "total_linear_weight_numel": total_weight,
    "quantized_linear_weight_numel": quantized_weight,
    "param_coverage": param_coverage,
    "by_quant_type": by_quant_type,
    "excluded_layers": excluded_layers,
    "excluded_patterns": list(getattr(config, "exclude_layers", None) or []),
    "skipped_layers": skipped_layers,
    "skipped": skipped_hist,
    "fallback": fallback,
  }
  _apply_gate(report, None)
  return report


def _top_skip_reasons(skipped: Optional[Dict[str, int]], backend: Optional[str]) -> str:
  if skipped is None:
    return f"skip metadata unavailable for backend {backend!r}"
  if not skipped:
    return "none"
  ordered = sorted(skipped.items(), key=lambda item: (-item[1], item[0]))
  return ", ".join(f"{reason}={count}" for reason, count in ordered[:3])


def _apply_gate(report: Dict[str, Any], min_coverage: Optional[float]) -> Optional[str]:
  threshold = None if min_coverage is None else float(min_coverage)
  gate = {
    "metric": GATE_METRIC,
    "min_param_coverage": threshold,
    "enforced": threshold is not None,
    "passed": None,
    "actual_param_coverage": report["param_coverage"],
    "failure_reason": None,
  }
  failure: Optional[str] = None
  if threshold is not None:
    param_coverage = report["param_coverage"]
    if param_coverage is None:
      failure = (f"param_coverage is undefined (total_linear_weight_numel="
                 f"{report['total_linear_weight_numel']}); min_param_coverage={threshold:.6f}")
    elif param_coverage < threshold:
      failure = (f"param_coverage={param_coverage:.6f} is below min_param_coverage={threshold:.6f} "
                 f"(layer_coverage={report['layer_coverage']}); top skipped reasons: "
                 f"{_top_skip_reasons(report['skipped'], report['backend'])}; "
                 f"excluded_layers={report['excluded_layers']}")
    gate["passed"] = failure is None
    gate["failure_reason"] = failure
  report["gate"] = gate
  return failure


def _resolve_report_config(args: Any, transformer: nn.Module) -> Optional[QuantizeConfig]:
  config = getattr(transformer, "_quantize_config", None)
  if isinstance(config, QuantizeConfig):
    return config
  from ..cli.quantize import build_quantize_config
  return build_quantize_config(args)


def maybe_report_transformer_quant_coverage(args: Any, pipe_or_adapter: Any) -> None:
  """Write the coverage report and enforce the optional gate on the primary transformer.

  Called at the top of ``maybe_quantize_text_encoder`` so both the cache/parallel path (quantized
  inside ``enable_cache``) and the non-cache path (quantized in ``maybe_quantize_transformer``)
  have completed transformer quantization before inference or output saving. Passing neither
  coverage flag returns immediately with zero side effects.

  :param args: Parsed CLI namespace.
  :param pipe_or_adapter: Pipeline or block adapter whose primary transformer is reported.
  :raises ValueError: When distributed multi-process execution is detected or the gate fails.
  """

  report_requested = getattr(args, "quant_coverage_report", None) is not None
  min_coverage = getattr(args, "quant_min_coverage", None)
  if not report_requested and min_coverage is None:
    return
  label = _flag_label(report_requested, min_coverage is not None)
  if (torch.distributed.is_available() and torch.distributed.is_initialized()
      and torch.distributed.get_world_size() > 1):
    raise ValueError(f"{label} supports only local single-process execution; the distributed "
                     "process group has world_size > 1.")
  threshold = None if min_coverage is None else _validate_min_coverage(min_coverage)
  from ..utils import resolve_transformer
  _, transformer = resolve_transformer(pipe_or_adapter)
  if not isinstance(transformer, nn.Module):
    raise ValueError(f"{label} could not find a transformer module in the pipeline.")
  config = _resolve_report_config(args, transformer)
  report = build_transformer_coverage_report(transformer, config=config, component="transformer")
  failure = _apply_gate(report, threshold)
  path = quant_coverage_report_path(args)
  _write_report_json(path, report)
  logger.info(
    "Quantization coverage report written to %s (layer_coverage=%s, param_coverage=%s, "
    "gate=%s)", path, report["layer_coverage"], report["param_coverage"],
    "not enforced" if threshold is None else ("passed" if failure is None else "failed"))
  if failure is not None:
    raise ValueError(f"--quant-min-coverage gate failed: {failure}. Report written to {path}.")
