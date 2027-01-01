"""Offline velocity-error diagnostics for comparing AutoPrecision exact plans.

This module provides a **read-only diagnostic evaluation tool**: it executes candidate plans on
temporary copies of one unquantized float model and reports the fixed-input velocity relative L2
error against that float reference. It does not mutate the caller's module or inputs, does not
register hooks or cache state, and never enters any default quantization path.

**Honesty boundary (important).** Fixed-input velocity relative L2 is only an offline **proxy
screening metric for candidate plans**. It measures deviations of the model's velocity tensor on the
supplied inputs; it **cannot replace RGB image three-layer visual acceptance (PSNR/SSIM plus local
no-ROI heatmap review)** and it **cannot guarantee freedom from visual or semantic structural
artifacts**. AP-9 and the C05 calibration-capture evaluation showed that a candidate with higher
global PSNR/SSIM can still drift local object structure. Use this tool to pre-screen plans cheaply,
then always validate the chosen plan with the full visual acceptance gates.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

_EVAL_VERSION = 1
_VALID_KINDS = ("exact_plan", "fixed_role", "all_low")
_PLAN_PATH_PLACEHOLDER = "<in-memory-auto-precision-plan>"
_HONESTY_NOTE = (
  "velocity rel-L2 is an offline proxy screening metric for candidate plans; it measures "
  "fixed-input velocity tensor deviation and cannot replace RGB three-layer visual acceptance "
  "(PSNR/SSIM plus local no-ROI heatmap review), nor does it guarantee freedom from visual or "
  "semantic structural artifacts (see AP-9 and C05 evidence where a higher global PSNR/SSIM "
  "still showed local structural drift).")


def _quant_bits(quant_type: Any) -> int:
  name = str(quant_type).strip().lower()
  if name == "bf16":
    return 16
  if name.startswith("float8"):
    return 8
  if name.startswith("nvfp4") or name.startswith("mxfp4"):
    return 4
  return 16


def _validate_budget(value: Any, label: str) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise TypeError(f"{label} must be a number in (0, 1], got {value!r}.")
  resolved = float(value)
  if not math.isfinite(resolved) or not 0.0 < resolved <= 1.0:
    raise ValueError(f"{label} must be in (0, 1], got {value!r}.")
  return resolved


def _optional_ratio(value: Any) -> float | None:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    return None
  resolved = float(value)
  if not math.isfinite(resolved) or not 0.0 < resolved <= 1.0:
    return None
  return resolved


def _json_safe_float(value: Any) -> float | None:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    return None
  resolved = float(value)
  return resolved if math.isfinite(resolved) else None


def _normalize_inputs(inputs: Any) -> list[dict[str, Any]]:
  if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
    raise TypeError("inputs must be a non-empty sequence of keyword-argument mappings.")
  if len(inputs) == 0:
    raise ValueError("inputs must contain at least one keyword-argument mapping.")
  normalized: list[dict[str, Any]] = []
  for index, item in enumerate(inputs):
    if not isinstance(item, Mapping):
      raise TypeError(f"inputs[{index}] must be a mapping of keyword arguments, got "
                      f"{type(item).__name__}.")
    for key in item:
      if not isinstance(key, str) or not key:
        raise TypeError(f"inputs[{index}] keys must be non-empty strings, got {key!r}.")
    normalized.append(dict(item))
  return normalized


def _validate_plan(plan: Any, name: str) -> dict[str, Any]:
  from .auto_precision_plan import validate_auto_precision_plan_data

  if not isinstance(plan, Mapping):
    raise TypeError(f"exact_plan candidate {name!r} requires 'plan' to be a mapping.")
  try:
    resolved = validate_auto_precision_plan_data(plan)
  except (ValueError, TypeError, KeyError) as exc:
    raise ValueError(f"exact_plan candidate {name!r} has an invalid exact plan: {exc}") from exc
  return copy.deepcopy(resolved)


def _normalize_candidates(candidates: Any) -> list[dict[str, Any]]:
  if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
    raise TypeError("candidates must be a non-empty sequence of candidate mappings.")
  if len(candidates) == 0:
    raise ValueError("candidates must contain at least one candidate mapping.")
  normalized: list[dict[str, Any]] = []
  for index, item in enumerate(candidates):
    if not isinstance(item, Mapping):
      raise TypeError(f"candidates[{index}] must be a mapping, got {type(item).__name__}.")
    spec = dict(item)
    name = spec.get("name")
    if not isinstance(name, str) or not name.strip():
      raise ValueError(f"candidates[{index}] requires a non-empty string 'name'.")
    kind = spec.get("kind")
    if kind is None:
      if "plan" in spec or "high_layers" in spec:
        kind = "exact_plan"
      else:
        raise ValueError(f"candidate {name!r} requires 'kind' to be one of {_VALID_KINDS}.")
    if not isinstance(kind, str) or kind not in _VALID_KINDS:
      raise ValueError(f"candidate {name!r} has unsupported kind {kind!r}; expected one of "
                       f"{_VALID_KINDS}.")
    spec["kind"] = kind
    if kind == "exact_plan":
      if "plan" not in spec:
        raise ValueError(f"exact_plan candidate {name!r} requires a 'plan' mapping.")
      spec["plan"] = _validate_plan(spec["plan"], name)
    elif kind == "fixed_role":
      if "quant_type" in spec:
        if not isinstance(spec["quant_type"], str) or not spec["quant_type"].strip():
          raise ValueError(f"candidate {name!r} 'quant_type' must be a non-empty string.")
      if "high_quant_type" in spec:
        if not isinstance(spec["high_quant_type"], str) or not spec["high_quant_type"].strip():
          raise ValueError(f"candidate {name!r} 'high_quant_type' must be a non-empty string.")
      if "budget_ratio" in spec:
        spec["budget_ratio"] = _validate_budget(spec["budget_ratio"],
                                                f"candidate {name!r} budget_ratio")
    elif "quant_type" in spec:
      if not isinstance(spec["quant_type"], str) or not spec["quant_type"].strip():
        raise ValueError(f"candidate {name!r} 'quant_type' must be a non-empty string.")
    normalized.append(spec)
  return normalized


def _config_auto(fixed_role_config: Any) -> dict[str, Any]:
  if fixed_role_config is None:
    return {}
  getter = getattr(fixed_role_config, "get_auto_precision", None)
  if callable(getter):
    resolved = getter()
    return dict(resolved) if isinstance(resolved, Mapping) else {}
  auto = getattr(fixed_role_config, "auto_precision", None)
  return dict(auto) if isinstance(auto, Mapping) else {}


def _resolve_explicit_spec(spec: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
  kind = spec["kind"]
  fixed = context["fixed_role_config"]
  if kind == "exact_plan":
    spec = dict(spec)
    spec["low_quant_type"] = spec["plan"]["low_quant_type"]
    return spec
  low_type = spec.get("quant_type") or context["quant_type"]
  if low_type is None and fixed is not None:
    low_type = getattr(fixed, "quant_type", None)
  if not isinstance(low_type, str) or not low_type.strip():
    raise ValueError(f"candidate {spec.get('name')!r} ({kind}) requires a base quant_type; pass "
                     "the top-level quant_type argument or set it on the candidate.")
  resolved = dict(spec)
  resolved["low_quant_type"] = low_type.strip()
  if kind == "all_low":
    return resolved
  auto = _config_auto(fixed)
  budget = spec.get("budget_ratio")
  if budget is None:
    budget = context["budget_ratio"]
  if budget is None:
    budget = auto.get("budget_ratio")
  if budget is None:
    raise ValueError(f"fixed_role candidate {spec['name']!r} requires a budget_ratio (on the "
                     "candidate, as the top-level budget_ratio argument, or in "
                     "fixed_role_config.auto_precision).")
  resolved["budget_ratio"] = _validate_budget(
    budget, f"fixed_role candidate {spec['name']!r} "
    "budget_ratio")
  high_type = spec.get("high_quant_type") or auto.get("high_quant_type") or "float8_per_row"
  if not isinstance(high_type, str) or not high_type.strip():
    raise ValueError(f"fixed_role candidate {spec['name']!r} 'high_quant_type' must be a "
                     "non-empty string.")
  resolved["high_quant_type"] = high_type.strip().lower()
  return resolved


def _plan_accounting(plan: Mapping[str, Any]) -> dict[str, Any]:
  metadata = plan["layer_metadata"]
  high_layers = plan["high_layers"]
  low_layers = plan["low_layers"]
  selected_params = sum(int(metadata[name]["num_params"]) for name in high_layers)
  eligible_params = sum(int(metadata[name]["num_params"]) for name in plan["supported_low_layers"])
  total_params = sum(int(metadata[name]["num_params"]) for name in plan["candidate_layers"])
  report = plan.get("report") or {}
  report_budget_ratio = _optional_ratio(report.get("budget_ratio"))
  raw_budget = report.get("budget_params")
  report_budget_params = (int(raw_budget) if isinstance(raw_budget, int)
                          and not isinstance(raw_budget, bool) else None)
  if report_budget_params is not None:
    budget_params = report_budget_params
  elif report_budget_ratio is not None and eligible_params > 0:
    budget_params = int(report_budget_ratio * eligible_params)
  else:
    budget_params = selected_params
  budget_ratio = report_budget_ratio
  if budget_ratio is None and eligible_params > 0:
    budget_ratio = selected_params / float(eligible_params)
  weight_bits = sum(
    int(metadata[name]["num_params"]) * _quant_bits(quant_type)
    for name, quant_type in (*low_layers.items(), *high_layers.items()))
  high_values = sorted({str(quant_type) for quant_type in high_layers.values()})
  high_quant_type = None
  recorded_high = report.get("high_quant_type")
  if isinstance(recorded_high, str) and recorded_high.strip():
    high_quant_type = recorded_high.strip().lower()
  elif len(high_values) == 1:
    high_quant_type = high_values[0]
  plan_json = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
  return {
    "selected_params": int(selected_params),
    "eligible_params": int(eligible_params),
    "total_params": int(total_params),
    "budget_params": int(budget_params),
    "report_budget_params": report_budget_params,
    "budget_ratio": budget_ratio,
    "selected_layer_count": len(high_layers),
    "estimated_weight_bytes": int(round(weight_bits / 8.0)),
    "low_quant_type": plan["low_quant_type"],
    "high_quant_type": high_quant_type,
    "plan_policy": report.get("policy"),
    "plan_hash": hashlib.sha256(plan_json.encode("utf-8")).hexdigest(),
  }


def _resolve_auto_low_type(explicit: list[dict[str, Any]], context: dict[str, Any]) -> str:
  quant_type = context["quant_type"]
  if isinstance(quant_type, str) and quant_type.strip():
    return quant_type.strip()
  fixed = context["fixed_role_config"]
  if fixed is not None:
    fixed_type = getattr(fixed, "quant_type", None)
    if isinstance(fixed_type, str) and fixed_type.strip():
      return fixed_type.strip()
  exact_types = {
    spec["plan"]["low_quant_type"]
    for spec in explicit if spec["kind"] == "exact_plan"
  }
  if len(exact_types) == 1:
    return next(iter(exact_types))
  if len(exact_types) > 1:
    raise ValueError("include_baselines=True needs an explicit top-level quant_type when exact "
                     f"plan candidates use different low quant types: {sorted(exact_types)}.")
  explicit_types = {spec["low_quant_type"] for spec in explicit if spec.get("low_quant_type")}
  if len(explicit_types) == 1:
    return next(iter(explicit_types))
  raise ValueError("include_baselines=True requires a resolvable base quant_type; pass the "
                   "top-level quant_type argument or use exact plan candidates.")


def _derive_fixed_role_baseline(plan: Mapping[str, Any],
                                fixed_role_config: Any) -> tuple[float | None, str]:
  accounting = _plan_accounting(plan)
  report = plan.get("report") or {}
  ratio = _optional_ratio(report.get("budget_ratio"))
  high_type = None
  recorded_high = report.get("high_quant_type")
  if isinstance(recorded_high, str) and recorded_high.strip():
    high_type = recorded_high.strip().lower()
  if ratio is None and fixed_role_config is not None:
    auto = _config_auto(fixed_role_config)
    ratio = _optional_ratio(auto.get("budget_ratio"))
    if high_type is None:
      config_high = auto.get("high_quant_type")
      if isinstance(config_high, str) and config_high.strip():
        high_type = config_high.strip().lower()
  if ratio is None:
    if (accounting["report_budget_params"] is not None and accounting["eligible_params"] > 0):
      ratio = accounting["report_budget_params"] / float(accounting["eligible_params"])
    elif accounting["eligible_params"] > 0:
      ratio = accounting["selected_params"] / float(accounting["eligible_params"])
  if high_type is None:
    high_values = sorted({str(value) for value in plan["high_layers"].values()})
    if len(high_values) == 1:
      high_type = high_values[0]
    elif high_values and set(high_values) == {"bf16"}:
      high_type = "bf16"
    else:
      high_type = "float8_per_row"
  if ratio is None or ratio <= 0.0:
    return None, high_type
  return min(float(ratio), 1.0), high_type


def _build_baseline_specs(explicit: list[dict[str, Any]],
                          context: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
  specs: list[dict[str, Any]] = []
  notes: list[str] = []
  low_type = _resolve_auto_low_type(explicit, context)
  specs.append({"name": "all_low", "kind": "all_low", "low_quant_type": low_type})
  fixed = context["fixed_role_config"]
  exact_specs = [spec for spec in explicit if spec["kind"] == "exact_plan"]
  baseline_map: dict[tuple[float, str], dict[str, Any]] = {}
  if exact_specs:
    for spec in exact_specs:
      ratio, high_type = _derive_fixed_role_baseline(spec["plan"], fixed)
      if ratio is None:
        notes.append("Skipped fixed_role baseline for candidate "
                     f"{spec['name']!r}: could not derive a positive budget ratio.")
        continue
      key = (round(ratio, 6), high_type)
      if key not in baseline_map:
        baseline_map[key] = {
          "first_candidate": spec["name"],
          "budget_ratio": ratio,
          "high_quant_type": high_type,
          "low_quant_type": low_type,
        }
    for index, entry in enumerate(baseline_map.values()):
      name = "fixed_role_baseline"
      if len(baseline_map) > 1:
        name = f"fixed_role_baseline_for:{entry['first_candidate']}"
      specs.append({
        "name": name,
        "kind": "fixed_role",
        "low_quant_type": low_type,
        "high_quant_type": entry["high_quant_type"],
        "budget_ratio": entry["budget_ratio"],
        "_baseline_index": index,
      })
    return specs, notes
  auto = _config_auto(fixed)
  budget = context["budget_ratio"]
  if budget is None:
    budget = _optional_ratio(auto.get("budget_ratio"))
  if budget is not None:
    high_type = auto.get("high_quant_type") or "float8_per_row"
    if not isinstance(high_type, str) or not high_type.strip():
      raise ValueError("fixed_role_config high_quant_type must be a non-empty string.")
    specs.append({
      "name": "fixed_role_baseline",
      "kind": "fixed_role",
      "low_quant_type": low_type,
      "high_quant_type": high_type.strip().lower(),
      "budget_ratio": _validate_budget(budget, "baseline fixed_role budget_ratio"),
    })
  return specs, notes


def _instantiate(module_or_builder: Any, label: str) -> nn.Module:
  if isinstance(module_or_builder, nn.Module):
    module = copy.deepcopy(module_or_builder)
  elif callable(module_or_builder):
    module = module_or_builder()
    if not isinstance(module, nn.Module):
      raise TypeError(f"{label}: builder must return an nn.Module instance, got "
                      f"{type(module).__name__}.")
  else:
    raise TypeError("module_or_builder must be an unquantized nn.Module or a zero-argument "
                    "callable returning one.")
  if getattr(module, "_is_quantized", False) or getattr(module, "_auto_precision_plan",
                                                        None) is not None:
    raise ValueError(f"{label} must be an unquantized module; received an already quantized or "
                     "auto-precision-planned module. Pass the float base model.")
  return module


def _model_device_dtype(module: nn.Module) -> tuple[torch.device, torch.dtype | None]:
  parameter = next(module.parameters(), None)
  if parameter is not None:
    if parameter.device.type == "meta":
      raise ValueError("evaluation requires materialized parameters; got a meta-device module.")
    return parameter.device, (parameter.dtype if parameter.is_floating_point() else None)
  for buffer in module.buffers():
    if buffer.device.type == "meta":
      raise ValueError("evaluation requires materialized buffers; got a meta-device module.")
    return buffer.device, (buffer.dtype if buffer.is_floating_point() else None)
  return torch.device("cpu"), None


def _prepare_value(value: Any, device: torch.device, dtype: torch.dtype | None) -> Any:
  if isinstance(value, torch.Tensor):
    target_dtype = dtype if (value.is_floating_point() and dtype is not None) else value.dtype
    return value.to(device=device, dtype=target_dtype).clone()
  if isinstance(value, tuple):
    return tuple(_prepare_value(item, device, dtype) for item in value)
  if isinstance(value, list):
    return [_prepare_value(item, device, dtype) for item in value]
  if isinstance(value, Mapping):
    return {key: _prepare_value(item, device, dtype) for key, item in value.items()}
  return copy.deepcopy(value)


def _extract_velocity(output: Any, label: str) -> torch.Tensor:
  if isinstance(output, torch.Tensor):
    return output
  sample = getattr(output, "sample", None)
  if isinstance(sample, torch.Tensor):
    return sample
  if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
    return output[0]
  raise ValueError(f"{label}: unsupported velocity output type {type(output).__name__}; expected "
                   "a Tensor, an object with a Tensor '.sample' attribute, or a tuple/list whose "
                   "first element is a Tensor.")


def _forward_velocity(module: nn.Module, inputs: list[dict[str, Any]],
                      label: str) -> list[torch.Tensor]:
  device, dtype = _model_device_dtype(module)
  velocities: list[torch.Tensor] = []
  with torch.no_grad():
    for index, kwargs in enumerate(inputs):
      prepared = {key: _prepare_value(value, device, dtype) for key, value in kwargs.items()}
      output = module(**prepared)
      velocity = _extract_velocity(output, f"{label} input {index}")
      velocities.append(velocity.detach().to("cpu").clone())
  return velocities


def _linear_param_count(module: nn.Module) -> int:
  total = 0
  for submodule in module.modules():
    if isinstance(submodule, nn.Linear):
      weight = getattr(submodule, "weight", None)
      if isinstance(weight, torch.Tensor):
        total += int(weight.numel())
  return total


def _execute_exact_plan(module: nn.Module, plan: Mapping[str, Any],
                        context: dict[str, Any]) -> nn.Module:
  from .auto_precision_replay import replay_auto_precision
  from .config import QuantizeConfig

  report = plan.get("report") or {}
  excludes = report.get("exclude_layers")
  exclude_layers = list(excludes) if isinstance(excludes, list) else None
  execution = report.get("execution")
  fp8_fused = False
  fp4_fused = False
  if isinstance(execution, Mapping):
    fp8_fused = bool(execution.get("fp8_fused_mlp", False))
    fp4_fused = bool(execution.get("fp4_fused_mlp", False))
  fp4_kwargs = dict(plan.get("fp4_kwargs") or {}) or None
  config = QuantizeConfig(backend="cache_dit",
                          quant_type=plan["low_quant_type"],
                          regional_quantize=context["regional_quantize"],
                          exclude_layers=exclude_layers,
                          fp4_kwargs=fp4_kwargs,
                          fp8_fused_mlp=fp8_fused,
                          fp4_fused_mlp=fp4_fused,
                          auto_precision={
                            "policy": "replay",
                            "plan_path": _PLAN_PATH_PLACEHOLDER,
                          })
  return replay_auto_precision(module, config, plan=plan)


def _execute_fixed_role(module: nn.Module, spec: Mapping[str, Any],
                        context: dict[str, Any]) -> nn.Module:
  from .config import QuantizeConfig
  from .dispatch import quantize

  auto_precision = {
    "policy": "fixed_role",
    "high_quant_type": spec["high_quant_type"],
    "budget_ratio": spec["budget_ratio"],
  }
  fixed = context["fixed_role_config"]
  if fixed is not None:
    config = dataclasses.replace(fixed,
                                 backend="cache_dit",
                                 quant_type=spec["low_quant_type"],
                                 auto_precision=auto_precision)
  else:
    config = QuantizeConfig(backend="cache_dit",
                            quant_type=spec["low_quant_type"],
                            auto_precision=auto_precision)
  return quantize(module, config)


def _execute_all_low(module: nn.Module, spec: Mapping[str, Any], context: dict[str,
                                                                               Any]) -> nn.Module:
  del context
  from .config import QuantizeConfig
  from .dispatch import quantize

  config = QuantizeConfig(backend="cache_dit", quant_type=spec["low_quant_type"])
  return quantize(module, config)


def _execute_candidate(module: nn.Module, spec: Mapping[str, Any], context: dict[str,
                                                                                 Any]) -> nn.Module:
  kind = spec["kind"]
  if kind == "exact_plan":
    return _execute_exact_plan(module, spec["plan"], context)
  if kind == "fixed_role":
    return _execute_fixed_role(module, spec, context)
  return _execute_all_low(module, spec, context)


def _config_summary(spec: Mapping[str, Any], model: nn.Module,
                    context: dict[str, Any]) -> dict[str, Any]:
  config = getattr(model, "_quantize_config", None)
  if config is not None:
    backend = getattr(config, "backend", "cache_dit")
    return {
      "backend": str(getattr(backend, "value", backend)),
      "quant_type": getattr(config, "quant_type", spec.get("low_quant_type")),
      "regional_quantize": bool(getattr(config, "regional_quantize", True)),
      "exclude_layers": list(getattr(config, "exclude_layers", None) or []),
      "fp4_kwargs": dict(getattr(config, "fp4_kwargs", None) or {}),
    }
  plan = spec.get("plan")
  report = plan.get("report") if isinstance(plan, Mapping) else None
  report = report if isinstance(report, Mapping) else {}
  excludes = report.get("exclude_layers")
  return {
    "backend": "cache_dit",
    "quant_type": spec.get("low_quant_type"),
    "regional_quantize": bool(context["regional_quantize"]),
    "exclude_layers": list(excludes) if isinstance(excludes, list) else [],
    "fp4_kwargs": dict(plan.get("fp4_kwargs") or {}) if isinstance(plan, Mapping) else {},
  }


def _row_accounting(spec: Mapping[str, Any], model: nn.Module, pre_linear_params: int,
                    context: dict[str, Any]) -> dict[str, Any]:
  eval_meta = getattr(model, "_eval_meta", None)
  if isinstance(eval_meta, Mapping):
    resolved = {
      "selected_params": int(eval_meta.get("selected_params", 0)),
      "budget_params": int(eval_meta.get("budget_params", 0)),
      "selected_layer_count": int(eval_meta.get("selected_layer_count", 0)),
      "estimated_weight_bytes": int(eval_meta.get("estimated_weight_bytes", 0)),
      "budget_ratio": _json_safe_float(eval_meta.get("budget_ratio")),
      "low_quant_type": eval_meta.get("low_quant_type", spec.get("low_quant_type")),
      "high_quant_type": eval_meta.get("high_quant_type"),
      "plan_policy": eval_meta.get("plan_policy"),
      "plan_hash": eval_meta.get("plan_hash"),
    }
  elif spec["kind"] == "exact_plan":
    resolved = _plan_accounting(spec["plan"])
  elif spec["kind"] == "fixed_role":
    plan = getattr(model, "_auto_precision_plan", None)
    if isinstance(plan, Mapping):
      accounting = _plan_accounting(plan)
      resolved = accounting
      resolved["budget_ratio"] = accounting["budget_ratio"]
    else:
      low_type = spec.get("low_quant_type")
      resolved = {
        "selected_params": 0,
        "budget_params": 0,
        "selected_layer_count": 0,
        "estimated_weight_bytes": int(round(pre_linear_params * _quant_bits(low_type) / 8.0)),
        "budget_ratio": spec.get("budget_ratio"),
        "low_quant_type": low_type,
        "high_quant_type": spec.get("high_quant_type"),
        "plan_policy": "fixed_role",
        "plan_hash": None,
      }
  else:
    low_type = spec.get("low_quant_type")
    resolved = {
      "selected_params": 0,
      "budget_params": 0,
      "selected_layer_count": 0,
      "estimated_weight_bytes": int(round(pre_linear_params * _quant_bits(low_type) / 8.0)),
      "budget_ratio": None,
      "low_quant_type": low_type,
      "high_quant_type": None,
      "plan_policy": "all_low",
      "plan_hash": None,
    }
  result = {
    "selected_params": int(resolved.get("selected_params", 0)),
    "budget_params": int(resolved.get("budget_params", 0)),
    "selected_layer_count": int(resolved.get("selected_layer_count", 0)),
    "estimated_weight_bytes": int(resolved.get("estimated_weight_bytes", 0)),
    "budget_ratio": _json_safe_float(resolved.get("budget_ratio")),
    "low_quant_type": resolved.get("low_quant_type", spec.get("low_quant_type")),
    "high_quant_type": resolved.get("high_quant_type"),
    "plan_policy": resolved.get("plan_policy"),
    "plan_hash": resolved.get("plan_hash"),
  }
  result["config"] = _config_summary(spec, model, context)
  return result


def _compute_rel_l2(reference: list[torch.Tensor], candidate: list[torch.Tensor],
                    name: str) -> tuple[dict[str, Any], bool]:
  if len(candidate) != len(reference):
    raise ValueError(f"candidate {name!r} produced {len(candidate)} velocity outputs; expected "
                     f"{len(reference)}.")
  per_sample: list[float | None] = []
  finite = True
  for index, (ref, cand) in enumerate(zip(reference, candidate)):
    if tuple(cand.shape) != tuple(ref.shape):
      raise ValueError(f"velocity shape mismatch for candidate {name!r} input {index}: "
                       f"candidate {tuple(cand.shape)} != reference {tuple(ref.shape)}.")
    ref64 = ref.double()
    cand64 = cand.double()
    denominator = float(torch.linalg.vector_norm(ref64, ord=2))
    numerator = float(torch.linalg.vector_norm(cand64 - ref64, ord=2))
    if denominator == 0.0:
      rel = 0.0 if numerator == 0.0 else float("inf")
    else:
      rel = numerator / denominator
    if math.isfinite(rel):
      per_sample.append(rel)
    else:
      finite = False
      per_sample.append(None)
  if finite and per_sample:
    finite_values = [float(value) for value in per_sample if value is not None]
    rel_l2 = {
      "mean": math.fsum(finite_values) / len(finite_values),
      "min": min(finite_values),
      "max": max(finite_values),
      "per_sample": per_sample,
    }
  else:
    rel_l2 = {
      "mean": None,
      "min": None,
      "max": None,
      "per_sample": per_sample,
    }
  return rel_l2, finite


def _run_evaluation(
  module_or_builder: Any,
  explicit: list[dict[str, Any]],
  inputs: list[dict[str, Any]],
  context: dict[str, Any],
  *,
  include_baselines: bool,
  seed: int,
) -> dict[str, Any]:
  all_specs = list(explicit)
  notes: list[str] = [_HONESTY_NOTE]
  if include_baselines:
    baseline_specs, baseline_notes = _build_baseline_specs(explicit, context)
    all_specs.extend(baseline_specs)
    notes.extend(baseline_notes)
  reference_model = _instantiate(module_or_builder, "reference")
  try:
    reference_velocity = _forward_velocity(reference_model, inputs, "reference")
  finally:
    del reference_model
    gc.collect()
  velocity_shapes = [list(velocity.shape) for velocity in reference_velocity]
  rows: list[dict[str, Any]] = []
  for spec in all_specs:
    temp_model = _instantiate(module_or_builder, f"candidate {spec['name']!r}")
    result_model: nn.Module | None = None
    try:
      pre_linear = _linear_param_count(temp_model)
      result_model = _execute_candidate(temp_model, spec, context)
      if not isinstance(result_model, nn.Module):
        raise TypeError(f"candidate execution for {spec['name']!r} must return an nn.Module.")
      candidate_velocity = _forward_velocity(result_model, inputs, f"candidate {spec['name']!r}")
      accounting = _row_accounting(spec, result_model, pre_linear, context)
    finally:
      if result_model is not None:
        del result_model
      del temp_model
      gc.collect()
    rel_l2, is_finite = _compute_rel_l2(reference_velocity, candidate_velocity, spec["name"])
    del candidate_velocity
    rows.append({
      "name": spec["name"],
      "kind": spec["kind"],
      "rel_l2": rel_l2,
      "is_finite": bool(is_finite),
      **accounting,
    })
  return {
    "version":
    _EVAL_VERSION,
    "metric":
    "velocity_rel_l2",
    "num_inputs":
    len(inputs),
    "seed":
    int(seed),
    "inputs_shape_note": ("each candidate's velocity output is compared sample-by-sample "
                          f"against the float reference for {len(inputs)} fixed input(s); "
                          "shapes must match exactly (see velocity_shapes)."),
    "velocity_shapes":
    velocity_shapes,
    "rows":
    rows,
    "notes":
    notes,
  }


def evaluate_auto_precision_plans(
  module_or_builder: nn.Module | Callable[[], nn.Module],
  candidates: Sequence[Mapping[str, Any]],
  inputs: Sequence[Mapping[str, Any]],
  *,
  quant_type: str | None = None,
  budget_ratio: float | None = None,
  fixed_role_config: Any | None = None,
  include_baselines: bool = True,
  seed: int = 0,
) -> dict[str, Any]:
  """Evaluate candidate AutoPrecision plans by fixed-input velocity relative L2 error.

  **Honesty boundary.** The returned ``velocity rel-L2`` is only an offline **proxy screening
  diagnostic** for candidate plans. It measures fixed-input velocity tensor deviations and
  **cannot replace RGB image three-layer visual acceptance (PSNR/SSIM plus local no-ROI heatmap
  review)**, nor does it guarantee the absence of visual or semantic structural artifacts. AP-9
  and the C05 calibration-capture evaluation showed that a plan with higher global PSNR/SSIM can
  still exhibit local structural drift; always validate the selected plan with the full visual
  acceptance gates. This function never mutates the caller's module or inputs, never registers
  cache/observer state, and never enters a default quantization path or changes plan schema.

  The tool builds temporary copies of ``module_or_builder`` (an unquantized module or a
  zero-argument builder returning fresh unquantized modules), runs every input through the float
  reference and each candidate, and reports
  ``rel_l2_i = ||v_cand_i - v_ref_i||_2 / ||v_ref_i||_2`` computed in float64 with
  ``torch.linalg.vector_norm(..., ord=2)``. Precomputed modules are never reused; candidate
  execution uses production replay/quantize paths on temporary modules only. Global CPU and CUDA
  RNG state are saved before evaluation and restored in a ``finally`` block; the evaluator itself
  consumes no RNG. ``seed`` is recorded in the report metadata only.

  Candidate entries are mappings with a non-empty ``name`` and ``kind``:

  * ``kind="exact_plan"``: ``plan`` is a schema-validated exact plan executed in memory with
    ``replay_auto_precision`` (nothing is written to disk). Its replay config derives base
    ``quant_type``, recorded ``exclude_layers``, FP4 recipe and fused-MLP flags from the plan.
  * ``kind="fixed_role"``: builds a deterministic ``policy="fixed_role"`` plan/execution with
    ``budget_ratio`` (item, top-level argument, or ``fixed_role_config.auto_precision``) and
    ``high_quant_type`` (item, config, or ``"float8_per_row"``).
  * ``kind="all_low"``: quantizes only the base low precision type with the plain production
    ``quantize`` path (no ``auto_precision``); its defaults match the CLI ``nvfp4,cache_dit``
    configuration summary.

  With ``include_baselines=True`` (default) the rows always contain an ``all_low`` baseline and
  matching same-budget ``fixed_role`` baseline row(s) for exact-plan candidates (derived budget:
  plan report ``budget_ratio`` first, then ``fixed_role_config.auto_precision``, then recorded
  ``budget_params / eligible_params`` or the plan's ``layer_metadata`` high/eligible parameter
  ratio; deduplicated by budget and high type and named ``fixed_role_baseline`` or
  ``fixed_role_baseline_for:<first candidate>``). With ``include_baselines=False`` only the
  caller's candidates are evaluated.

  Output rows report ``name``, ``kind``, ``rel_l2`` (``mean``/``min``/``max``/``per_sample``),
  ``is_finite``, ``selected_params``, ``budget_params``, ``selected_layer_count``,
  ``estimated_weight_bytes`` plus plan provenance. Non-finite relative errors are serialized as
  ``None`` with ``is_finite=False`` (and aggregate ``mean``/``min``/``max`` set to ``None`` so
  the report always passes ``json.dumps(report, allow_nan=False)``). ``estimated_weight_bytes``
  approximates weight storage only (``bf16`` 16 bit, ``float8_*`` 8 bit, ``nvfp4*``/``mxfp4*``
  4 bit, rounded sum of per-layer ``num_params``); it excludes scales, packed metadata and
  activations.

  :param module_or_builder: Unquantized ``nn.Module`` (deep-copied for every temporary run; the
    caller's module is untouched) or zero-argument callable returning a fresh unquantized module.
  :param candidates: Non-empty sequence of candidate mappings (``name`` + ``kind`` + kind fields).
  :param inputs: Non-empty sequence of keyword-argument mappings passed as ``model(**kwargs)``;
    tensors are cloned/moved to the temporary model's device and floating dtype without mutating
    the caller's tensors.
  :param quant_type: Optional base low quant type for ``fixed_role``/``all_low`` candidates and
    auto baselines; exact-plan candidates take their own ``low_quant_type``.
  :param budget_ratio: Optional default budget ratio for ``fixed_role`` candidates/baselines.
  :param fixed_role_config: Optional ``QuantizeConfig`` supplying defaults/extra settings for
    ``fixed_role`` execution and baseline budget derivation.
  :param include_baselines: Whether to append ``all_low`` and same-budget ``fixed_role`` baselines.
  :param seed: Recorded in report metadata; the evaluator consumes no RNG.
  :returns: JSON-safe report mapping with ``version``, ``metric``, ``num_inputs``, ``seed``,
    ``inputs_shape_note``, ``velocity_shapes``, ``rows`` and ``notes``.
  :raises TypeError: For malformed argument types (inputs/candidates/module_or_builder/config).
  :raises ValueError: For empty/invalid candidate plans, unsupported kinds, invalid budgets,
    quantized modules, shape mismatches or non-finite/unsupported velocity outputs.
  """

  if not isinstance(module_or_builder, nn.Module) and not callable(module_or_builder):
    raise TypeError("module_or_builder must be an unquantized nn.Module or a zero-argument "
                    "callable returning one.")
  if not isinstance(include_baselines, bool):
    raise TypeError("include_baselines must be a bool.")
  if isinstance(seed, bool) or not isinstance(seed, int):
    raise TypeError("seed must be an integer (bool is not accepted).")
  if quant_type is not None:
    if not isinstance(quant_type, str) or not quant_type.strip():
      raise ValueError("quant_type must be a non-empty string or None.")
    quant_type = quant_type.strip()
  if budget_ratio is not None:
    budget_ratio = _validate_budget(budget_ratio, "budget_ratio")
  if fixed_role_config is not None:
    from .config import QuantizeConfig

    if not isinstance(fixed_role_config, QuantizeConfig):
      raise TypeError("fixed_role_config must be a QuantizeConfig instance or None.")
  normalized_inputs = _normalize_inputs(inputs)
  explicit = _normalize_candidates(candidates)
  context = {
    "quant_type":
    quant_type,
    "budget_ratio":
    budget_ratio,
    "fixed_role_config":
    fixed_role_config,
    "seed":
    int(seed),
    "regional_quantize": (bool(getattr(fixed_role_config, "regional_quantize", True))
                          if fixed_role_config is not None else True),
  }
  resolved_explicit = [_resolve_explicit_spec(spec, context) for spec in explicit]
  cpu_rng_state = torch.get_rng_state()
  cuda_rng_state = (torch.cuda.get_rng_state()
                    if torch.cuda.is_available() and torch.cuda.is_initialized() else None)
  try:
    return _run_evaluation(module_or_builder,
                           resolved_explicit,
                           normalized_inputs,
                           context,
                           include_baselines=include_baselines,
                           seed=seed)
  finally:
    torch.set_rng_state(cpu_rng_state)
    if cuda_rng_state is not None:
      torch.cuda.set_rng_state(cuda_rng_state)


__all__ = ["evaluate_auto_precision_plans"]
