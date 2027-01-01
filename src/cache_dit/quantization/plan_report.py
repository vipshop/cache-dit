"""Read-only audit and explanation reports for native quantization plans."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .backend import QuantizeBackend
from .config import QuantizeConfig, _CACHE_DIT_NATIVE_TYPES
from .precision_plan import (
  _global_weight_num_params,
  _global_weight_shape,
  _is_excluded,
  iter_region_linears,
  layer_support_reason,
  native_family,
  needs_unified_router,
  resolve_quant_type,
)

REPORT_VERSION = 1
SMALL_GEMM_THRESHOLD = 1024
_SKIPPED_EXAMPLE_LIMIT = 10
_WEIGHT_BYTES_NOTE = (
  "Approximate packed weight bytes only (FP8: 1 byte/weight, NVFP4: 0.5 byte/weight); "
  "excludes scales, biases and non-linear parameters.")


def _validate_inputs(module: nn.Module, config: QuantizeConfig) -> None:
  """Reject inputs outside the native static-plan scope of the report."""

  if not isinstance(module, nn.Module):
    raise TypeError(f"explain_quantize_plan expects nn.Module, got {type(module)}.")
  if not isinstance(config, QuantizeConfig):
    raise TypeError(f"explain_quantize_plan expects QuantizeConfig, got {type(config)}.")
  if config.auto_precision is not None:
    raise NotImplementedError(
      "explain_quantize_plan audits explicit precision_plan/quant_type configurations; "
      "auto_precision resolves its plan during quantization (inspect module._auto_precision_plan "
      "after quantization or replay a dumped plan).")
  if config.backend != QuantizeBackend.CACHE_DIT:
    raise NotImplementedError(
      "explain_quantize_plan supports only the native cache_dit backend (native FP8/NVFP4 "
      f"plans), got backend={config.backend.value!r}.")
  if config.is_svdq() or config.is_mxfp4() or config.is_fp6():
    raise NotImplementedError(
      "explain_quantize_plan supports only native FP8/NVFP4 quantization, got quant_type "
      f"{config.quant_type!r}.")


def _new_pattern_stats(plan: dict[str, str]) -> dict[str, dict[str, Any]]:
  return {
    pattern: {
      "quant_type": str(quant_type).strip().lower(),
      "matched_total": 0,
      "matched_effective": 0,
      "matched_but_excluded": 0,
      "matched_but_filtered": 0,
      "matched_but_overridden": 0,
      "matched_but_unsupported": 0,
    }
    for pattern, quant_type in plan.items()
  }


def _winning_patterns(matched: list[str]) -> tuple[str, ...]:
  """Return the longest matching patterns that decide one layer's target type."""

  if not matched:
    return ()
  max_len = max(len(pattern) for pattern in matched)
  return tuple(pattern for pattern in matched if len(pattern) == max_len)


def _record_patterns(stats: dict[str, dict[str, Any]], matched: list[str], outcome: str) -> None:
  """Bucket one layer's matched patterns into mutually exclusive outcome counters.

  Buckets partition ``matched_total``: exclusion and filtering take precedence over the
  longest-pattern priority, which in turn takes precedence over support and selection.
  """

  winners = set(_winning_patterns(matched))
  for pattern in matched:
    entry = stats[pattern]
    entry["matched_total"] += 1
    if outcome == "excluded":
      entry["matched_but_excluded"] += 1
    elif outcome == "filtered":
      entry["matched_but_filtered"] += 1
    elif pattern not in winners:
      entry["matched_but_overridden"] += 1
    elif outcome == "unsupported":
      entry["matched_but_unsupported"] += 1
    else:
      entry["matched_effective"] += 1


def _first_skip_reasons(skipped: dict[str, str]) -> str:
  reasons = "; ".join(f"{name}: {reason}" for name, reason in list(skipped.items())[:5])
  return reasons or "no linear found"


def _single_family_selection(module: nn.Module, config: QuantizeConfig,
                             plan: dict[str, str]) -> dict[str, Any]:
  """Prediction for one native family through the production target selector."""

  from .native_select import (
    NATIVE_FP8_TYPES,
    NATIVE_NVFP4_TYPES,
    resolve_native_regions,
    select_native_targets,
  )
  from .shard import iter_quantizable_linears

  is_fp4 = config.quant_type in NATIVE_NVFP4_TYPES
  allowed_types = NATIVE_NVFP4_TYPES if is_fp4 else NATIVE_FP8_TYPES
  label = "cache-dit NVFP4" if is_fp4 else "cache-dit FP8"
  kwargs: dict[str, Any] = {
    "allowed_types": allowed_types,
    "label": label,
    "log_tag": "FP4" if is_fp4 else "FP8",
    "resolve_conflicts": True,
  }
  if is_fp4:
    kwargs["skip_unsupported_types"] = True
    kwargs["plan_error_label"] = "cache-dit FP4"
  selection = select_native_targets(module, config, **kwargs)
  selected = {target.full_name: target.quant_type for target in selection.targets}
  skipped = dict(selection.skipped_layers)
  excluded = list(config.exclude_layers or [])
  stats = _new_pattern_stats(plan)
  total = 0
  excluded_count = 0
  filtered_count = 0
  linears: dict[str, tuple[nn.Module, nn.Module]] = {}
  seen_linears: set[int] = set()
  candidates = [
    item for prefix, region in resolve_native_regions(module, config, label=label)
    for item in iter_quantizable_linears(region, prefix, seen_linears)
  ]
  for _, full_name, child, inner, candidate_names in candidates:
    total += 1
    linears[full_name] = (child, inner)
    qtype, matched, _conflicts = resolve_quant_type(candidate_names, config.quant_type, plan)
    if _is_excluded(candidate_names, excluded):
      excluded_count += 1
      _record_patterns(stats, matched, "excluded")
    elif full_name in selected:
      _record_patterns(stats, matched, "effective")
    elif full_name in skipped:
      _record_patterns(stats, matched, "unsupported")
    elif qtype not in allowed_types:
      skipped[full_name] = f"resolved quant_type {qtype!r} is not supported by {label}"
      _record_patterns(stats, matched, "unsupported")
    else:
      filtered_count += 1
      _record_patterns(stats, matched, "filtered")

  selected_order = [target.full_name for target in selection.targets]
  weight_params: dict[str, int] = {}
  weight_shapes: dict[str, tuple[int, ...]] = {}
  for full_name in selected_order:
    child, inner = linears[full_name]
    weight_params[full_name] = _global_weight_num_params(child, inner, full_name)
    weight_shapes[full_name] = _global_weight_shape(child, inner, full_name)

  errors: list[str] = []
  if not selected_order:
    errors.append(
      f"{label} did not quantize any linear layer. Check repeated_blocks/exclude_layers/"
      f"precision_plan. First skip reasons: {_first_skip_reasons(selection.skipped_layers)}.")
  return {
    "scope": "native",
    "selected": selected,
    "selected_order": selected_order,
    "skipped": skipped,
    "stats": stats,
    "total_linears": total,
    "excluded_layers_count": excluded_count,
    "filter_rejected_count": filtered_count,
    "weight_params": weight_params,
    "weight_shapes": weight_shapes,
    "quantize_errors": errors,
  }


def _mixed_selection(module: nn.Module, config: QuantizeConfig, plan: dict[str,
                                                                           str]) -> dict[str, Any]:
  """Prediction for a cross-family native plan, mirroring ``collect_explicit_meta``."""

  for value in plan.values():
    if value not in _CACHE_DIT_NATIVE_TYPES:
      raise ValueError(f"precision_plan contains {value!r}, but unified native mixed precision "
                       f"only supports {sorted(_CACHE_DIT_NATIVE_TYPES)}.")
  excluded = list(config.exclude_layers or [])
  filter_fn = config.filter_fn
  stats = _new_pattern_stats(plan)
  groups: dict[str, list[str]] = {}
  supports: dict[str, dict[str, bool]] = {}
  skipped: dict[str, str] = {}
  selected: dict[str, str] = {}
  selected_order: list[str] = []
  weight_params: dict[str, int] = {}
  weight_shapes: dict[str, tuple[int, ...]] = {}
  total = 0
  excluded_count = 0
  filtered_count = 0
  for _, full_name, child, inner, candidate_names in iter_region_linears(module, config):
    total += 1
    qtype, matched, conflicts = resolve_quant_type(candidate_names, config.quant_type, plan)
    if conflicts:
      raise ValueError(f"Conflicting precision_plan patterns for layer {full_name!r}: "
                       f"{conflicts}; use different pattern lengths to set priority.")
    if _is_excluded(candidate_names, excluded):
      excluded_count += 1
      _record_patterns(stats, matched, "excluded")
      continue
    if filter_fn is not None and not filter_fn(inner, full_name):
      filtered_count += 1
      _record_patterns(stats, matched, "filtered")
      continue
    if qtype not in _CACHE_DIT_NATIVE_TYPES:
      raise ValueError(f"precision_plan resolves {full_name!r} to unsupported quant_type "
                       f"{qtype!r}; unified native mixed precision supports "
                       f"{sorted(_CACHE_DIT_NATIVE_TYPES)}.")
    reason = layer_support_reason(child, inner, qtype)
    supports.setdefault(qtype, {})[full_name] = reason is None
    groups.setdefault(qtype, []).append(full_name)
    if reason is None:
      selected[full_name] = qtype
      selected_order.append(full_name)
      weight_params[full_name] = _global_weight_num_params(child, inner, full_name)
      weight_shapes[full_name] = _global_weight_shape(child, inner, full_name)
      _record_patterns(stats, matched, "effective")
    else:
      skipped[full_name] = reason
      _record_patterns(stats, matched, "unsupported")

  errors: list[str] = []
  if not groups:
    errors.append("cache-dit precision_plan did not select any quantizable layer. Check "
                  "repeated_blocks/exclude_layers/precision_plan.")
  else:
    for qtype, names in groups.items():
      if any(supports.get(qtype, {}).get(name, False) for name in names):
        continue
      details = "; ".join(f"{name}: unsupported for {qtype}" for name in names[:5])
      errors.append(f"cache-dit mixed precision found no supported layer for quant_type "
                    f"{qtype!r}. First skip reasons: {details}.")
  return {
    "scope": "mixed",
    "selected": selected,
    "selected_order": selected_order,
    "skipped": skipped,
    "stats": stats,
    "total_linears": total,
    "excluded_layers_count": excluded_count,
    "filter_rejected_count": filtered_count,
    "weight_params": weight_params,
    "weight_shapes": weight_shapes,
    "quantize_errors": errors,
  }


def _hardware_notes(types: set[str]) -> dict[str, Any]:
  """Informational GPU capability summary; never raises on a CPU-only host."""

  families = sorted({native_family(qtype) for qtype in types if native_family(qtype)})
  cuda_available = bool(torch.cuda.is_available())
  capability = tuple(torch.cuda.get_device_capability()) if cuda_available else None
  if not families:
    meets = True
  elif not cuda_available or capability is None:
    meets = False
  else:
    meets = True
    if "fp8" in families and capability != (12, 0):
      meets = False
    if "nvfp4" in families and capability[0] != 12:
      meets = False
  requirement = ("native FP8 requires compute capability 12.0 (sm120); native NVFP4 requires "
                 "compute capability major 12 (sm120)")
  return {
    "native_families":
    families,
    "cuda_available":
    cuda_available,
    "device_capability":
    f"sm{capability[0]}{capability[1]}" if capability is not None else None,
    "meets_device_gate":
    meets,
    "requirement":
    requirement,
    "note":
    "Informational only; explain_quantize_plan never enforces the device gate and works "
    "offline on CPU.",
  }


def _small_gemm_advisory(selected_order: list[str],
                         weight_shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
  """Advisory list of quantized layers whose smallest weight dimension is small."""

  small = [
    name for name in selected_order
    if weight_shapes.get(name) and min(weight_shapes[name]) < SMALL_GEMM_THRESHOLD
  ]
  return {
    "threshold":
    SMALL_GEMM_THRESHOLD,
    "quantized_layers_below_threshold":
    len(small),
    "examples":
    small[:_SKIPPED_EXAMPLE_LIMIT],
    "advisory_only":
    True,
    "message":
    "Advisory heuristic only: layers whose smallest weight dimension is below 1024 "
    "may gain little from quantization. This note never changes the selection.",
  }


def _group_skipped(skipped: dict[str, str]) -> dict[str, dict[str, Any]]:
  grouped: dict[str, dict[str, Any]] = {}
  for name, reason in skipped.items():
    entry = grouped.setdefault(reason, {"count": 0, "examples": []})
    entry["count"] += 1
    if len(entry["examples"]) < _SKIPPED_EXAMPLE_LIMIT:
      entry["examples"].append(name)
  return grouped


def _estimated_weight_bytes(weight_param_count: int, qtype: str) -> int:
  if native_family(qtype) == "nvfp4":
    return (weight_param_count + 1) // 2
  return weight_param_count


def explain_quantize_plan(module: nn.Module,
                          config: QuantizeConfig,
                          *,
                          include_layers: bool = True) -> dict[str, Any]:
  """Explain what one static native quantization plan would do, without mutating ``module``.

  The prediction reuses the production selection helpers and pattern resolver, so the layer
  sets, resolved types and skip reasons match the subsequent :func:`cache_dit.quantize` run.
  Native single-family plans go through :func:`native_select.select_native_targets`; mixed
  FP8/NVFP4 plans mirror :func:`precision_plan.collect_explicit_meta` without its runtime CUDA
  gate, so a report can be generated offline on a CPU-only host.

  :param module: Root module to audit. It is never modified.
  :param config: Native ``backend="cache_dit"`` FP8/NVFP4 config with an explicit
    ``precision_plan`` and/or base ``quant_type``. ``auto_precision``, TorchAO, SVDQ, MXFP4 and
    FP6 configs raise :class:`NotImplementedError`.
  :param include_layers: Include each quantized type's full layer-name list in
    ``quantized_by_type``.
  :returns: A JSON-safe report dict. Per-pattern outcome buckets partition ``matched_total``:
    ``matched_total == matched_effective + matched_but_excluded + matched_but_filtered +
    matched_but_overridden + matched_but_unsupported``. ``quantize_errors`` lists the messages
    quantization would raise for an empty selection (the report itself does not raise for that).
  :raises TypeError: For a non-module target or a non-``QuantizeConfig`` config.
  :raises NotImplementedError: For configs outside native FP8/NVFP4 static plans.
  :raises ValueError: For invalid/conflicting plans, matching the quantization-time errors.
  """

  _validate_inputs(module, config)
  plan = dict(config.precision_plan or {})
  unified = needs_unified_router(config)
  if unified and config.observer is not None:
    raise ValueError("QuantizeObserver is not supported with cross-family native precision "
                     "plans; use a single-family plan for per-layer observers.")
  if unified:
    data = _mixed_selection(module, config, plan)
  else:
    data = _single_family_selection(module, config, plan)

  for entry in data["stats"].values():
    entry["zero_match"] = entry["matched_total"] == 0
  zero_match_patterns = [pattern for pattern in plan if data["stats"][pattern]["zero_match"]]
  patterns_with_no_effect = [
    pattern for pattern in plan if data["stats"][pattern]["matched_total"] > 0
    and data["stats"][pattern]["matched_effective"] == 0
  ]

  target_types = sorted({config.quant_type, *plan.values()})
  quantized_by_type: dict[str, dict[str, Any]] = {}
  for qtype in target_types:
    layers = [name for name in data["selected_order"] if data["selected"][name] == qtype]
    weight_param_count = sum(data["weight_params"][name] for name in layers)
    entry: dict[str, Any] = {
      "count": len(layers),
      "weight_param_count": weight_param_count,
      "estimated_weight_bytes": _estimated_weight_bytes(weight_param_count, qtype),
    }
    if include_layers:
      entry["layers"] = layers
    quantized_by_type[qtype] = entry

  return {
    "report_version": REPORT_VERSION,
    "scope": data["scope"],
    "backend": "cache_dit",
    "base_quant_type": config.quant_type,
    "precision_plan": dict(plan),
    "exclude_layers": list(config.exclude_layers or []),
    "has_filter_fn": config.filter_fn is not None,
    "total_linears": data["total_linears"],
    "excluded_layers_count": data["excluded_layers_count"],
    "filter_rejected_count": data["filter_rejected_count"],
    "skipped_layers_count": len(data["skipped"]),
    "quantized_layers_count": len(data["selected_order"]),
    "quantized_by_type": quantized_by_type,
    "total_weight_param_count": sum(data["weight_params"].values()),
    "estimated_weight_bytes_note": _WEIGHT_BYTES_NOTE,
    "skipped_layers": _group_skipped(data["skipped"]),
    "patterns": data["stats"],
    "zero_match_patterns": zero_match_patterns,
    "patterns_with_no_effect": patterns_with_no_effect,
    "small_gemm_advisory": _small_gemm_advisory(data["selected_order"], data["weight_shapes"]),
    "hardware_notes": _hardware_notes({config.quant_type, *plan.values()}),
    "quantize_errors": data["quantize_errors"],
  }


__all__ = ["REPORT_VERSION", "SMALL_GEMM_THRESHOLD", "explain_quantize_plan"]
