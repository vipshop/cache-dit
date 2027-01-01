"""Exact, versioned persistence for auto-precision allocation plans."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from ..logger import init_logger
from .precision_plan import _global_weight_num_params
from .precision_plan import _global_weight_shape
from .precision_plan import _layer_shard_metadata
from .precision_plan import collect_auto_meta
from .precision_plan import layer_support_reason
from .precision_plan import native_family

logger = init_logger(__name__)

AUTO_PRECISION_PLAN_FORMAT_VERSION = 1
_AUTO_PLAN_KEYS = {
  "format_version",
  "match",
  "model",
  "low_quant_type",
  "high_layers",
  "low_layers",
  "candidate_layers",
  "supported_low_layers",
  "layer_metadata",
  "fp4_kwargs",
  "topology",
  "report",
}


def _module_class_ref(module: nn.Module) -> str:
  cls = type(module)
  return f"{cls.__module__}:{cls.__qualname__}"


def _default_topology() -> dict[str, int]:
  if torch.distributed.is_available() and torch.distributed.is_initialized():
    return {"world_size": torch.distributed.get_world_size()}
  return {"world_size": 1}


def _json_clone(value: Any, label: str) -> Any:
  try:
    return json.loads(json.dumps(value, allow_nan=False))
  except (TypeError, ValueError) as exc:
    raise ValueError(f"{label} must be JSON-safe: {exc}") from exc


def _layer_map(value: Any, label: str, *, allow_bf16: bool) -> dict[str, str]:
  if not isinstance(value, Mapping):
    raise ValueError(f"{label} must be an object mapping exact layer names to quant types.")
  result = {}
  for name, quant_type in value.items():
    if not isinstance(name, str) or not name:
      raise ValueError(f"{label} contains an invalid exact layer name {name!r}.")
    if not isinstance(quant_type, str):
      raise ValueError(f"{label}[{name!r}] must be a quant type string.")
    normalized = quant_type.strip().lower()
    if normalized == "bf16":
      if not allow_bf16:
        raise ValueError(f"{label}[{name!r}] cannot be bf16.")
    elif native_family(normalized) is None:
      raise ValueError(f"{label}[{name!r}] has unsupported quant type {quant_type!r}.")
    result[name] = normalized
  return dict(sorted(result.items()))


def _string_list(value: Any, label: str) -> list[str]:
  if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
    raise ValueError(f"{label} must be a list of non-empty exact layer names.")
  if len(set(value)) != len(value):
    raise ValueError(f"{label} contains duplicate layer names.")
  if value != sorted(value):
    raise ValueError(f"{label} must be sorted for deterministic replay.")
  return list(value)


def _metadata_payload(metas: Mapping[str, Any]) -> dict[str, Any]:
  return {
    name: {
      "candidate_names": list(meta.candidate_names),
      "num_params": int(meta.num_params),
      "weight_shape": list(meta.weight_shape),
      "low_reason": meta.low_reason,
      "high_reason": meta.high_reason,
      "shard_mode": meta.shard_mode,
      "tp_size": int(meta.tp_size),
      "has_bias": bool(meta.has_bias),
    }
    for name, meta in sorted(metas.items())
  }


def _validate_layer_metadata(value: Any, candidate_layers: list[str]) -> dict[str, Any]:
  if not isinstance(value, Mapping) or set(value) != set(candidate_layers):
    raise ValueError("layer_metadata must contain exactly the candidate_layers entries.")
  required = {
    "candidate_names", "num_params", "weight_shape", "low_reason", "high_reason", "shard_mode",
    "tp_size", "has_bias"
  }
  result = {}
  for name in candidate_layers:
    entry = value[name]
    if not isinstance(entry, Mapping) or set(entry) != required:
      raise ValueError(f"layer_metadata[{name!r}] has an invalid schema.")
    names = entry["candidate_names"]
    if (not isinstance(names, list) or not names
        or any(not isinstance(item, str) or not item for item in names)):
      raise ValueError(f"layer_metadata[{name!r}].candidate_names must be non-empty strings.")
    num_params = entry["num_params"]
    if type(num_params) is not int or num_params < 0:
      raise ValueError(f"layer_metadata[{name!r}].num_params must be a non-negative integer.")
    shape = entry["weight_shape"]
    if (not isinstance(shape, list) or any(type(dim) is not int or dim <= 0 for dim in shape)):
      raise ValueError(f"layer_metadata[{name!r}].weight_shape must contain positive integers.")
    for key in ("low_reason", "high_reason", "shard_mode"):
      if entry[key] is not None and not isinstance(entry[key], str):
        raise ValueError(f"layer_metadata[{name!r}].{key} must be a string or null.")
    if type(entry["tp_size"]) is not int or entry["tp_size"] <= 0:
      raise ValueError(f"layer_metadata[{name!r}].tp_size must be positive.")
    if type(entry["has_bias"]) is not bool:
      raise ValueError(f"layer_metadata[{name!r}].has_bias must be a bool.")
    result[name] = _json_clone(dict(entry), f"layer_metadata[{name!r}]")
  return result


def _validate_fp4_recipe(value: Any, quant_types: set[str]) -> dict[str, str]:
  if value is None:
    value = {}
  if not isinstance(value, Mapping) or set(value) - {"weight_scale_search"}:
    raise ValueError("fp4_kwargs only supports weight_scale_search.")
  has_nvfp4 = any(native_family(quant_type) == "nvfp4" for quant_type in quant_types)
  if not has_nvfp4:
    if value:
      raise ValueError("fp4_kwargs requires at least one NVFP4 layer in the exact plan.")
    return {}
  search = value.get("weight_scale_search", "rtn")
  if not isinstance(search, str) or search.strip().lower() not in ("rtn", "4o6"):
    raise ValueError("fp4_kwargs.weight_scale_search must be 'rtn' or '4o6'.")
  return {"weight_scale_search": search.strip().lower()}


def _candidate_fingerprint(model_class: str, metas: Mapping[str, Any],
                           topology: Mapping[str, Any]) -> str:
  payload = {
    "model_class": model_class,
    "topology": topology,
    "layers": {
      name: {
        "candidate_names": list(meta.candidate_names),
        "num_params": int(meta.num_params),
        "weight_shape": list(getattr(meta, "weight_shape", ())),
        "low_reason": meta.low_reason,
        "shard_mode": meta.shard_mode,
        "tp_size": int(meta.tp_size),
        "has_bias": bool(meta.has_bias),
      }
      for name, meta in sorted(metas.items())
    },
  }
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  return hashlib.sha256(encoded).hexdigest()


def _validate_schema(plan: Any) -> dict[str, Any]:
  if not isinstance(plan, Mapping):
    raise ValueError("Auto-precision plan must be a JSON object.")
  unknown = sorted(set(plan) - _AUTO_PLAN_KEYS)
  if unknown:
    raise ValueError(f"Unsupported auto-precision plan fields: {unknown}.")
  version = plan.get("format_version")
  if type(version) is not int or version != AUTO_PRECISION_PLAN_FORMAT_VERSION:
    raise ValueError(f"Unsupported auto-precision plan format_version {version!r}; expected "
                     f"{AUTO_PRECISION_PLAN_FORMAT_VERSION}.")
  if plan.get("match") != "exact":
    raise ValueError("Auto-precision plan match must be 'exact'.")
  low_type = plan.get("low_quant_type")
  if not isinstance(low_type, str) or native_family(low_type) is None:
    raise ValueError(f"Invalid auto-precision low_quant_type {low_type!r}.")
  high_layers = _layer_map(plan.get("high_layers"), "high_layers", allow_bf16=True)
  low_layers = _layer_map(plan.get("low_layers"), "low_layers", allow_bf16=False)
  if any(quant_type == low_type for quant_type in high_layers.values()):
    raise ValueError("high_layers must differ from the plan low_quant_type.")
  if any(quant_type != low_type for quant_type in low_layers.values()):
    raise ValueError("Every low_layers entry must equal low_quant_type.")
  overlap = sorted(set(high_layers) & set(low_layers))
  if overlap:
    raise ValueError(f"high_layers and low_layers overlap: {overlap[:8]}.")
  candidate_layers = _string_list(plan.get("candidate_layers"), "candidate_layers")
  supported_low_layers = _string_list(plan.get("supported_low_layers"), "supported_low_layers")
  if not candidate_layers or not supported_low_layers:
    raise ValueError("Auto-precision plan must contain candidate and supported-low layers.")
  if not set(supported_low_layers) <= set(candidate_layers):
    raise ValueError("supported_low_layers must be a subset of candidate_layers.")
  if set(high_layers) | set(low_layers) != set(supported_low_layers):
    raise ValueError("high_layers and low_layers must partition supported_low_layers exactly.")
  model = plan.get("model")
  if not isinstance(model, dict) or set(model) != {"class", "candidate_fingerprint"}:
    raise ValueError("Auto-precision plan model must contain class and candidate_fingerprint.")
  if not isinstance(model["class"], str) or not model["class"]:
    raise ValueError("Auto-precision plan model.class must be non-empty.")
  fingerprint = model["candidate_fingerprint"]
  if not isinstance(fingerprint, str) or len(fingerprint) != 64:
    raise ValueError("Auto-precision plan candidate_fingerprint must be a SHA-256 hex digest.")
  try:
    int(fingerprint, 16)
  except ValueError as exc:
    raise ValueError("Auto-precision plan candidate_fingerprint must be hexadecimal.") from exc
  topology = plan.get("topology")
  if not isinstance(topology, dict) or set(topology) != {"world_size"}:
    raise ValueError("Auto-precision plan topology must contain exactly world_size.")
  world_size = topology["world_size"]
  if type(world_size) is not int:
    raise ValueError("Auto-precision plan topology must contain integer world_size.")
  if world_size <= 0:
    raise ValueError("Auto-precision plan topology.world_size must be positive.")
  _json_clone(topology, "Auto-precision plan topology")
  if "report" in plan:
    if not isinstance(plan["report"], Mapping):
      raise ValueError("Auto-precision plan report must be a JSON object.")
    _json_clone(plan["report"], "Auto-precision plan report")
  layer_metadata = _validate_layer_metadata(plan.get("layer_metadata"), candidate_layers)
  quant_types = {low_type, *high_layers.values(), *low_layers.values()}
  fp4_kwargs = _validate_fp4_recipe(plan.get("fp4_kwargs"), quant_types)
  return {
    **plan,
    "high_layers": high_layers,
    "low_layers": low_layers,
    "candidate_layers": candidate_layers,
    "supported_low_layers": supported_low_layers,
    "layer_metadata": layer_metadata,
    "fp4_kwargs": fp4_kwargs,
  }


def candidate_fingerprint(module: nn.Module,
                          metas: Mapping[str, Any],
                          topology: Mapping[str, Any] | None = None) -> str:
  """Return the canonical candidate fingerprint every rank must agree on.

  :param module: Root module whose class identity is fingerprinted.
  :param metas: Collected candidate metadata for the base low type.
  :param topology: Optional topology override; defaults to the active process-group size.
  :returns: SHA-256 hex digest of the canonical metadata payload.
  """
  resolved = _json_clone(dict(topology or _default_topology()), "Auto-precision topology")
  return _candidate_fingerprint(_module_class_ref(module), metas, resolved)


def build_auto_precision_plan(module: nn.Module,
                              metas: Mapping[str, Any],
                              low_quant_type: str,
                              high_layers: Mapping[str, str],
                              low_layers: Mapping[str, str],
                              *,
                              fp4_kwargs: Mapping[str, Any] | None = None,
                              topology: Mapping[str, Any] | None = None,
                              report: Mapping[str, Any] | None = None) -> dict[str, Any]:
  """Build a deterministic exact plan from collected layer metadata.

  :param module: Root module whose class identity is recorded.
  :param metas: Candidate metadata collected for the base low type.
  :param low_quant_type: Base low-precision type shared by all low entries.
  :param high_layers: Exact high-precision layer-to-type mapping, optionally BF16.
  :param low_layers: Exact low-precision layer-to-type mapping.
  :param fp4_kwargs: NVFP4 packing recipe; an unset value means the default RTN recipe.
  :param topology: Distributed topology; defaults to the active process-group size.
  :param report: Optional JSON-safe allocation provenance.
  :returns: A schema-validated exact plan.
  """
  model_class = _module_class_ref(module)
  resolved_topology = _json_clone(dict(topology or _default_topology()),
                                  "Auto-precision plan topology")
  plan = {
    "format_version": AUTO_PRECISION_PLAN_FORMAT_VERSION,
    "match": "exact",
    "model": {
      "class": model_class,
      "candidate_fingerprint": _candidate_fingerprint(model_class, metas, resolved_topology),
    },
    "low_quant_type": low_quant_type,
    "high_layers": dict(high_layers),
    "low_layers": dict(low_layers),
    "candidate_layers": sorted(metas),
    "supported_low_layers": sorted(name for name, meta in metas.items() if meta.low_reason is None),
    "layer_metadata": _metadata_payload(metas),
    "fp4_kwargs": dict(fp4_kwargs or {}),
    "topology": resolved_topology,
    "report": _json_clone(dict(report or {}), "Auto-precision plan report"),
  }
  return _validate_schema(plan)


def validate_auto_precision_plan_data(plan: Mapping[str, Any]) -> dict[str, Any]:
  """Validate one standalone plan without binding it to a model.

  :param plan: Exact plan data loaded from JSON or a component manifest.
  :returns: The normalized, schema-validated plan.
  """
  return _validate_schema(plan)


def _validate_plan_execution(config: Any, plan: Mapping[str, Any]) -> None:
  """Bind the fused-MLP switches recorded by an exact plan to the replay config.

  ``policy="fixed_role"`` and ``policy="observer"`` plans record the fused MLP switches in
  ``report["execution"]``. A replay whose config disagrees would silently change which layers
  run through fused forward passes, so it is rejected here. Gradient plans never record
  ``execution`` and legacy plans without the key keep their previous replay behaviour.

  :param config: Quantization config that replays the plan.
  :param plan: Exact plan, possibly with an embedded report.
  :raises ValueError: When ``report["execution"]`` is malformed or disagrees with ``config``.
  """

  report = plan.get("report")
  if not isinstance(report, Mapping) or "execution" not in report:
    return
  execution = report["execution"]
  if (not isinstance(execution, Mapping) or set(execution) != {"fp8_fused_mlp", "fp4_fused_mlp"}
      or any(not isinstance(execution[key], bool) for key in execution)):
    raise ValueError("Auto-precision plan report execution must be an object with exactly the "
                     "boolean fp8_fused_mlp and fp4_fused_mlp fields.")
  planned_fp8 = execution["fp8_fused_mlp"]
  planned_fp4 = execution["fp4_fused_mlp"]
  config_fp8 = bool(getattr(config, "fp8_fused_mlp", False))
  config_fp4 = bool(getattr(config, "fp4_fused_mlp", False))
  if planned_fp8 != config_fp8 or planned_fp4 != config_fp4:
    raise ValueError(
      f"Auto-precision plan execution mismatch: plan was generated with "
      f"fp8_fused_mlp={planned_fp8}, fp4_fused_mlp={planned_fp4}; the replay config uses "
      f"fp8_fused_mlp={config_fp8}, fp4_fused_mlp={config_fp4}. replay with matching flags.")


def _validate_plan_binding(module: nn.Module, config: Any, plan: Mapping[str, Any],
                           topology: Mapping[str, Any] | None) -> dict[str, Any]:
  if getattr(module, "_is_quantized", False):
    raise ValueError("Auto-precision replay requires a pristine, unquantized module.")
  if getattr(config, "precision_plan", None):
    raise ValueError("Auto-precision exact replay requires an empty precision_plan.")
  resolved = _validate_schema(plan)
  low_type = config.quant_type
  if resolved["low_quant_type"] != low_type:
    raise ValueError(f"Auto-precision plan low type {resolved['low_quant_type']!r} does not match "
                     f"the configured base type {low_type!r}.")
  model_class = _module_class_ref(module)
  if resolved["model"]["class"] != model_class:
    raise ValueError(f"Auto-precision plan was built for {resolved['model']['class']!r}, not "
                     f"{model_class!r}.")
  resolved_topology = _json_clone(dict(topology or _default_topology()),
                                  "Auto-precision replay topology")
  if resolved["topology"] != resolved_topology:
    raise ValueError(f"Auto-precision plan topology {resolved['topology']} does not match replay "
                     f"topology {resolved_topology}.")
  quant_types = {low_type, *resolved["high_layers"].values(), *resolved["low_layers"].values()}
  recipe = _validate_fp4_recipe(config.get_fp4_kwargs(), quant_types)
  if recipe != resolved["fp4_kwargs"]:
    raise ValueError(f"Auto-precision FP4 recipe mismatch: plan={resolved['fp4_kwargs']}, "
                     f"config={recipe}.")
  _validate_plan_exclusions(resolved, config)
  from .auto_precision import _validate_plan_report_for_replay

  _validate_plan_report_for_replay(resolved)
  _validate_plan_execution(config, resolved)
  return resolved


def _validate_plan_exclusions(plan: Mapping[str, Any], config: Any) -> None:
  """Bind the recorded exclude patterns to the config that replays the plan.

  :param plan: Schema-validated exact plan.
  :param config: Config replaying the plan.
  :raises ValueError: When the plan and the replay config disagree on the exclude patterns.
  """

  report = plan.get("report")
  if not isinstance(report, Mapping) or "exclude_layers" not in report:
    return
  planned = report.get("exclude_layers")
  if planned is None:
    planned = []
  if not isinstance(planned, list) or any(not isinstance(item, str) for item in planned):
    raise ValueError("Auto-precision plan report exclude_layers must be a list of patterns.")
  configured = list(getattr(config, "exclude_layers", None) or [])
  if sorted(planned) != sorted(configured):
    raise ValueError(
      "Auto-precision plan exclude_layers mismatch: plan="
      f"{sorted(planned)}, config={sorted(configured)}. The exact plan records the exclude "
      "patterns it was built with, so replay must pass the same exclude_layers (order does not "
      "matter) or drop them from the replay config.")


def _recorded_high_type(plan: Mapping[str, Any]) -> str | None:
  """Return the high precision type a plan was generated with, when it recorded one."""

  report = plan.get("report")
  if not isinstance(report, Mapping):
    return None
  recorded = report.get("high_quant_type")
  if not isinstance(recorded, str) or not recorded.strip():
    return None
  return recorded.strip().lower()


def validate_auto_precision_plan(module: nn.Module,
                                 config: Any,
                                 plan: Mapping[str, Any],
                                 *,
                                 topology: Mapping[str, Any] | None = None) -> dict[str, Any]:
  """Validate model identity, exact candidates and high-precision support for replay.

  :param module: Pristine, unquantized root module targeted by the plan.
  :param config: Replay quantization config with an empty substring precision plan.
  :param plan: Exact plan to validate.
  :param topology: Replay topology; defaults to the active process-group size.
  :returns: The validated plan.
  """
  resolved = _validate_plan_binding(module, config, plan, topology)
  low_type = config.quant_type
  metas = collect_auto_meta(module, config, low_type, "bf16")
  if resolved["candidate_layers"] != sorted(metas):
    raise ValueError("Auto-precision candidate set changed: missing or newly eligible layers.")
  supported_low = sorted(name for name, meta in metas.items() if meta.low_reason is None)
  if resolved["supported_low_layers"] != supported_low:
    raise ValueError("Auto-precision low-support set changed; replay is not exact.")
  fingerprint = _candidate_fingerprint(_module_class_ref(module), metas, resolved["topology"])
  if resolved["model"]["candidate_fingerprint"] != fingerprint:
    raise ValueError("Auto-precision candidate fingerprint mismatch; layer geometry or support "
                     "metadata changed.")
  recorded = resolved["layer_metadata"]
  recorded_high_type = _recorded_high_type(resolved)
  high_metas: dict[str, Any] | None = None
  if recorded_high_type not in (None, "bf16"):
    high_metas = collect_auto_meta(module, config, low_type, recorded_high_type)
  for name, meta in sorted(metas.items()):
    entry = recorded.get(name)
    if entry is None:
      continue
    actual = {
      "candidate_names": list(meta.candidate_names),
      "num_params": int(meta.num_params),
      "weight_shape": list(meta.weight_shape),
      "low_reason": meta.low_reason,
      "shard_mode": meta.shard_mode,
      "tp_size": int(meta.tp_size),
      "has_bias": bool(meta.has_bias),
    }
    if recorded_high_type == "bf16":
      actual["high_reason"] = None
    elif high_metas is not None:
      actual["high_reason"] = (high_metas[name].high_reason
                               if name in high_metas else "layer is missing")
    drifted = {key: (entry[key], value) for key, value in actual.items() if entry[key] != value}
    if drifted:
      raise ValueError(f"Auto-precision layer {name!r} metadata changed; replay refused: "
                       f"{drifted}. Rebuild the exact plan instead of tampering with its recorded "
                       "sharding metadata.")
  for high_type in sorted(set(resolved["high_layers"].values()) - {"bf16"}):
    high_metas = collect_auto_meta(module, config, low_type, high_type)
    for name, quant_type in resolved["high_layers"].items():
      if quant_type != high_type:
        continue
      if name not in high_metas or high_metas[name].high_reason is not None:
        reason = high_metas[name].high_reason if name in high_metas else "layer is missing"
        raise ValueError(f"Auto-precision replay cannot restore {name!r} to {high_type!r}: "
                         f"{reason}.")
  return resolved


def validate_auto_precision_plan_snapshot(
    module: nn.Module,
    config: Any,
    plan: Mapping[str, Any],
    *,
    topology: Mapping[str, Any] | None = None,
    unsharded_tp_plan: Mapping[str, Any] | None = None) -> dict[str, Any]:
  """Validate recorded layer geometry without reconstructing transient selection callbacks.

  Component checkpoints intentionally do not serialize ``filter_fn``. This validator binds every
  recorded candidate to the current shell and checks candidate names, high-precision support and
  geometry; the native layer map is checked separately by the checkpoint loader. It does not
  recompute the candidate fingerprint. Meta shells may have the default FP32 dtype, and an
  unsharded TP shell is compared using global geometry before ``tp_plan`` localization. Extra
  shell candidate linears outside the recorded ``candidate_layers`` are reported with a warning
  only, so checkpoints built with a transient ``filter_fn`` or a candidate subset still load.

  :param module: Pristine float shell targeted by the checkpoint.
  :param config: Restored quantization config without transient callbacks.
  :param plan: Exact plan stored in the component manifest.
  :param topology: Optional active process-group topology override.
  :param unsharded_tp_plan: TP plan used to localize an unsharded shell after this validation.
  :returns: The validated plan.
  """
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  def support_reason(target: nn.Module, inner: nn.Module, quant_type: str,
                     expected_reason: str | None) -> str | None:
    weight = getattr(inner, "weight", None)
    reason = layer_support_reason(target, inner, quant_type)
    dtype_reason = (None if weight is None else f"weight dtype {weight.dtype} != bfloat16")
    if expected_reason is None and weight is not None and weight.is_meta and reason == dtype_reason:
      return None
    if reason is None:
      if weight is None or weight.dim() != 2:
        return "weight is not 2D"
      if weight.dtype != torch.bfloat16:
        return dtype_reason
    return reason

  resolved = _validate_plan_binding(module, config, plan, topology)
  recorded_high_type = _recorded_high_type(resolved)
  if recorded_high_type is None:
    native_high_types = set(resolved["high_layers"].values()) - {"bf16"}
    recorded_high_type = (next(iter(native_high_types)) if len(native_high_types) == 1 else None)
  elif recorded_high_type != "bf16" and native_family(recorded_high_type) is None:
    recorded_high_type = None
  for name, expected in resolved["layer_metadata"].items():
    try:
      target = module.get_submodule(name)
    except AttributeError as exc:
      raise ValueError(
        f"Auto-precision checkpoint layer {name!r} is missing from the shell.") from exc
    inner = target.linear if isinstance(target, TensorParallelLinear) else target
    low_reason = support_reason(target, inner, resolved["low_quant_type"], expected["low_reason"])
    if isinstance(target, TensorParallelLinear):
      candidate_names = [name, *target._source_layer_names]
    else:
      candidate_names = [name]
    high_reason = expected["high_reason"]
    if recorded_high_type not in (None, "bf16"):
      current_high_reason = support_reason(target, inner, recorded_high_type,
                                           expected["high_reason"])
      if (current_high_reason is None) != (expected["high_reason"] is None):
        high_reason = current_high_reason
    shard_mode, tp_size, has_bias = _layer_shard_metadata(target, inner)
    actual = {
      "candidate_names": candidate_names,
      "num_params": _global_weight_num_params(target, inner, name),
      "weight_shape": list(_global_weight_shape(target, inner, name)),
      "low_reason": low_reason,
      "high_reason": high_reason,
      "shard_mode": shard_mode,
      "tp_size": tp_size,
      "has_bias": has_bias,
    }
    if unsharded_tp_plan is not None:
      tp_layers = unsharded_tp_plan.get("layers") or {}
      if not isinstance(tp_layers, Mapping):
        raise ValueError("Auto-precision checkpoint tp_plan.layers must be an object.")
      tp_spec = tp_layers.get(name)
      default_mode = "replicate"
      if tp_spec is None:
        tp_spec = next(
          (fused for fused in (unsharded_tp_plan.get("fused_projections") or ())
           if isinstance(fused, Mapping) and fused.get("target_path") == name),
          None,
        )
        default_mode = "colwise"
      checkpoint_mode = None
      if tp_spec is not None:
        if not isinstance(tp_spec, Mapping):
          raise ValueError(
            f"Auto-precision checkpoint layer {name!r} has an invalid TP plan entry.")
        checkpoint_mode = str(tp_spec.get("mode") or default_mode).strip().lower()
        checkpoint_mode = {
          "col": "colwise",
          "row": "rowwise",
          "shard0": "colwise",
          "shard1": "rowwise",
        }.get(checkpoint_mode, checkpoint_mode)
      if expected["shard_mode"] is None:
        if tp_spec is not None and checkpoint_mode != "replicate":
          raise ValueError(f"Auto-precision checkpoint layer {name!r} unexpectedly has a TP plan "
                           "entry, but the exact plan recorded an unsharded layer.")
      else:
        if tp_spec is None:
          raise ValueError(f"Auto-precision checkpoint layer {name!r} TP plan entry is missing.")
        plan_tp_size = int(unsharded_tp_plan.get("tp_size", 1) or 1)
        if plan_tp_size != expected["tp_size"]:
          raise ValueError(f"Auto-precision checkpoint layer {name!r} TP degree changed: "
                           f"plan={expected['tp_size']}, checkpoint={plan_tp_size}.")
        if checkpoint_mode != expected["shard_mode"]:
          raise ValueError(f"Auto-precision checkpoint layer {name!r} TP mode changed: "
                           f"plan={expected['shard_mode']}, checkpoint={checkpoint_mode}.")
        if not isinstance(target, TensorParallelLinear):
          actual["shard_mode"] = expected["shard_mode"]
          actual["tp_size"] = expected["tp_size"]
    expected_fields = {key: expected[key] for key in actual}
    if actual != expected_fields:
      raise ValueError(f"Auto-precision checkpoint layer {name!r} geometry/support changed: "
                       f"expected {expected_fields}, got {actual}.")
  for name, high_type in resolved["high_layers"].items():
    if high_type == "bf16":
      continue
    target = module.get_submodule(name)
    inner = target.linear if isinstance(target, TensorParallelLinear) else target
    high_reason = support_reason(target, inner, high_type, None)
    if high_reason is not None:
      raise ValueError(f"Auto-precision checkpoint cannot restore {name!r} to {high_type!r}: "
                       f"{high_reason}.")
  from .precision_plan import _is_excluded
  from .shard import iter_quantizable_linears

  repeated_blocks = (getattr(module, "_repeated_blocks", None)
                     or getattr(config, "repeated_blocks", None))
  if getattr(config, "regional_quantize", False) and repeated_blocks:
    regions = [(region_name, submodule) for region_name, submodule in module.named_modules()
               if submodule.__class__.__name__ in repeated_blocks]
  else:
    regions = [("", module)]
  excluded = list(getattr(config, "exclude_layers", None) or [])
  filter_fn = getattr(config, "filter_fn", None)
  seen: set[int] = set()
  shell_candidates: set[str] = set()
  for prefix, region in regions:
    for _local_name, full_name, _child, inner, candidate_names in iter_quantizable_linears(
        region, prefix, seen):
      if _is_excluded(candidate_names, excluded):
        continue
      if filter_fn is not None and not filter_fn(inner, full_name):
        continue
      shell_candidates.add(full_name)
  extra = sorted(shell_candidates - set(resolved["candidate_layers"]))
  if extra:
    logger.warning(
      "Auto-precision checkpoint plan covers %d candidate layer(s); %d extra shell candidate "
      "linear layer(s) are not in the plan candidate_layers and keep their current precision: %s.",
      len(resolved["candidate_layers"]), len(extra), extra[:8])
  return resolved


def dump_auto_precision_plan(path: str | os.PathLike[str], plan: Mapping[str, Any]) -> None:
  """Atomically write a validated exact plan JSON file.

  :param path: Destination JSON path.
  :param plan: Exact plan to validate and write.
  """
  resolved = _validate_schema(plan)
  destination = Path(path).expanduser()
  destination.parent.mkdir(parents=True, exist_ok=True)
  payload = json.dumps(resolved, indent=2, sort_keys=True, allow_nan=False) + "\n"
  temporary = None
  try:
    with tempfile.NamedTemporaryFile("w",
                                     encoding="utf-8",
                                     dir=destination.parent,
                                     prefix=f".{destination.name}.",
                                     suffix=".tmp",
                                     delete=False) as handle:
      temporary = Path(handle.name)
      handle.write(payload)
      handle.flush()
      os.fsync(handle.fileno())
    os.chmod(temporary, 0o644)
    os.replace(temporary, destination)
    directory_fd = os.open(destination.parent, os.O_RDONLY)
    try:
      os.fsync(directory_fd)
    finally:
      os.close(directory_fd)
  finally:
    if temporary is not None:
      with suppress(OSError):
        temporary.unlink()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
  result = {}
  for key, value in pairs:
    if key in result:
      raise ValueError(f"Duplicate JSON key {key!r} in auto-precision plan.")
    result[key] = value
  return result


def load_auto_precision_plan(path: str | os.PathLike[str]) -> dict[str, Any]:
  """Read and schema-validate an exact plan without executing it.

  :param path: Source JSON path.
  :returns: The schema-validated exact plan.
  """
  source = Path(path).expanduser()
  try:
    with source.open("r", encoding="utf-8-sig") as handle:
      plan = json.load(handle, object_pairs_hook=_reject_duplicate_keys)
  except json.JSONDecodeError as exc:
    raise ValueError(f"Invalid auto-precision plan JSON at {source}: {exc}") from exc
  return _validate_schema(plan)


__all__ = [
  "AUTO_PRECISION_PLAN_FORMAT_VERSION",
  "build_auto_precision_plan",
  "candidate_fingerprint",
  "dump_auto_precision_plan",
  "load_auto_precision_plan",
  "validate_auto_precision_plan",
  "validate_auto_precision_plan_data",
  "validate_auto_precision_plan_snapshot",
]
