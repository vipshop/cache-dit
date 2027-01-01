"""Strict AP-4/AP-5 exact-plan ingestion for generic streaming Linear conversion."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from torch import nn

from ...distributed.tensor_parallel.layers import TensorParallelLinear
from ..config import QuantizeConfig
from ..native_select import NATIVE_QUANT_TYPES, native_layer_support

_STREAMING_PLAN_KEYS = {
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


class StreamingExactResolution(NamedTuple):
  """Streaming exact target mapping plus the strict plan recorded in the manifest."""

  targets: dict[str, str]
  recorded_plan: dict[str, Any]
  source_world_size: int


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
  result = {}
  for key, value in pairs:
    if key in result:
      raise ValueError(f"Duplicate JSON key {key!r} in streaming auto-precision plan.")
    result[key] = value
  return result


def _json_safe(value: Any, label: str) -> None:
  try:
    json.dumps(value, allow_nan=False)
  except (TypeError, ValueError) as exc:
    raise ValueError(f"Streaming auto-precision plan {label} must be JSON-safe: {exc}") from exc


def _layer_map(value: Any, label: str, *, allow_bf16: bool) -> dict[str, str]:
  if not isinstance(value, Mapping):
    raise ValueError(f"Streaming auto-precision plan {label} must be an exact layer mapping.")
  result = {}
  for name, quant_type in value.items():
    if not isinstance(name, str) or not name or not isinstance(quant_type, str):
      raise ValueError(f"Streaming auto-precision plan {label} has an invalid entry {name!r}.")
    normalized = quant_type.strip().lower()
    if normalized == "bf16":
      if not allow_bf16:
        raise ValueError(f"Streaming auto-precision plan {label}[{name!r}] cannot be bf16.")
    elif normalized not in NATIVE_QUANT_TYPES:
      raise ValueError(f"Streaming auto-precision plan {label}[{name!r}] has unsupported type "
                       f"{quant_type!r}.")
    result[name] = normalized
  return dict(sorted(result.items()))


def _string_list(value: Any, label: str) -> list[str]:
  if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
    raise ValueError(f"Streaming auto-precision plan {label} must contain exact layer names.")
  if len(set(value)) != len(value) or value != sorted(value):
    raise ValueError(f"Streaming auto-precision plan {label} must be sorted and duplicate-free.")
  return list(value)


def _validate_layer_metadata(value: Any, candidates: list[str]) -> None:
  if not isinstance(value, Mapping) or set(value) != set(candidates):
    raise ValueError("Streaming auto-precision layer_metadata must exactly cover candidate_layers.")
  required = {
    "candidate_names", "num_params", "weight_shape", "low_reason", "high_reason", "shard_mode",
    "tp_size", "has_bias"
  }
  for name in candidates:
    entry = value[name]
    if not isinstance(entry, Mapping) or set(entry) != required:
      raise ValueError(f"Streaming auto-precision layer_metadata[{name!r}] has an invalid schema.")
    names = entry["candidate_names"]
    if (not isinstance(names, list) or not names
        or any(not isinstance(item, str) or not item for item in names)):
      raise ValueError(f"layer_metadata[{name!r}].candidate_names must be non-empty strings.")
    if type(entry["num_params"]) is not int or entry["num_params"] < 0:
      raise ValueError(f"layer_metadata[{name!r}].num_params must be non-negative.")
    shape = entry["weight_shape"]
    if not isinstance(shape, list) or any(type(dim) is not int or dim <= 0 for dim in shape):
      raise ValueError(f"layer_metadata[{name!r}].weight_shape must contain positive integers.")
    for key in ("low_reason", "high_reason", "shard_mode"):
      if entry[key] is not None and not isinstance(entry[key], str):
        raise ValueError(f"layer_metadata[{name!r}].{key} must be a string or null.")
    if type(entry["tp_size"]) is not int or entry["tp_size"] <= 0:
      raise ValueError(f"layer_metadata[{name!r}].tp_size must be positive.")
    if type(entry["has_bias"]) is not bool:
      raise ValueError(f"layer_metadata[{name!r}].has_bias must be a bool.")


def validate_streaming_exact_plan(plan: Any) -> dict[str, Any]:
  """Validate the AP-4 schema while tolerating additive AP-5 metadata fields.

  :param plan: Standalone exact-plan JSON object.
  :returns: A shallow-normalized, JSON-safe plan.
  """

  if not isinstance(plan, Mapping):
    raise ValueError("Streaming auto-precision plan must be a JSON object.")
  unknown = sorted(set(plan) - _STREAMING_PLAN_KEYS)
  if unknown:
    raise ValueError(f"Unsupported streaming auto-precision plan fields: {unknown}.")
  if type(plan.get("format_version")) is not int or plan.get("format_version") != 1:
    raise ValueError("Streaming auto-precision plan requires format_version=1.")
  if plan.get("match") != "exact":
    raise ValueError("Streaming auto-precision plan requires match='exact'.")
  low_type = plan.get("low_quant_type")
  if not isinstance(low_type, str) or low_type not in NATIVE_QUANT_TYPES:
    raise ValueError(f"Invalid streaming auto-precision low_quant_type {low_type!r}.")
  high = _layer_map(plan.get("high_layers"), "high_layers", allow_bf16=True)
  low = _layer_map(plan.get("low_layers"), "low_layers", allow_bf16=False)
  if any(value == low_type for value in high.values()):
    raise ValueError("Streaming auto-precision high_layers must differ from low_quant_type.")
  if any(value != low_type for value in low.values()):
    raise ValueError("Every streaming auto-precision low_layers entry must equal low_quant_type.")
  candidates = _string_list(plan.get("candidate_layers"), "candidate_layers")
  supported = _string_list(plan.get("supported_low_layers"), "supported_low_layers")
  if not candidates or not supported or not set(supported) <= set(candidates):
    raise ValueError(
      "Streaming auto-precision plan requires non-empty nested candidate/support sets.")
  if set(high) & set(low) or set(high) | set(low) != set(supported):
    raise ValueError(
      "Streaming auto-precision high/low layers must partition supported_low_layers.")
  model = plan.get("model")
  if not isinstance(model, Mapping) or set(model) != {"class", "candidate_fingerprint"}:
    raise ValueError("Streaming auto-precision model requires class and candidate_fingerprint.")
  fingerprint = model.get("candidate_fingerprint")
  if not isinstance(model.get("class"), str) or not model["class"]:
    raise ValueError("Streaming auto-precision model.class must be non-empty.")
  if not isinstance(fingerprint, str) or len(fingerprint) != 64:
    raise ValueError("Streaming auto-precision candidate_fingerprint must be SHA-256.")
  try:
    int(fingerprint, 16)
  except ValueError as exc:
    raise ValueError("Streaming auto-precision candidate_fingerprint must be hexadecimal.") from exc
  topology = plan.get("topology")
  world_size = topology.get("world_size") if isinstance(topology, Mapping) else None
  if type(world_size) is not int or world_size <= 0:
    raise ValueError("Streaming auto-precision topology.world_size must be a positive integer.")
  for key in ("topology", "layer_metadata", "fp4_kwargs", "report"):
    if key in plan:
      _json_safe(plan[key], key)
  if "layer_metadata" in plan:
    _validate_layer_metadata(plan["layer_metadata"], candidates)
  if "fp4_kwargs" in plan and not isinstance(plan["fp4_kwargs"], Mapping):
    raise ValueError("Streaming auto-precision fp4_kwargs must be an object.")
  return {
    **plan,
    "high_layers": high,
    "low_layers": low,
    "candidate_layers": candidates,
    "supported_low_layers": supported,
  }


def load_streaming_exact_plan(path: str | os.PathLike[str]) -> dict[str, Any]:
  """Load one AP exact plan with duplicate-key and schema validation.

  :param path: Standalone AP-4/AP-5 plan JSON path.
  :returns: The normalized exact plan.
  """

  source = Path(path).expanduser()
  try:
    with source.open("r", encoding="utf-8-sig") as handle:
      payload = json.load(handle, object_pairs_hook=_reject_duplicate_keys)
  except json.JSONDecodeError as exc:
    raise ValueError(f"Invalid streaming auto-precision plan JSON at {source}: {exc}") from exc
  return validate_streaming_exact_plan(payload)


def _normalized_fp4_recipe(value: Any, quant_types: set[str]) -> dict[str, str]:
  if not isinstance(value, Mapping) or set(value) - {"weight_scale_search"}:
    raise ValueError("Streaming auto-precision fp4_kwargs only supports weight_scale_search.")
  has_nvfp4 = any(quant_type.startswith("nvfp4") for quant_type in quant_types)
  if not has_nvfp4:
    if value:
      raise ValueError("Streaming auto-precision fp4_kwargs requires an NVFP4 layer.")
    return {}
  search = value.get("weight_scale_search", "rtn")
  if not isinstance(search, str) or search.strip().lower() not in ("rtn", "4o6"):
    raise ValueError("Streaming auto-precision weight_scale_search must be 'rtn' or '4o6'.")
  return {"weight_scale_search": search.strip().lower()}


def _global_weight_shape(entry: Any) -> list[int]:
  child = entry.child
  if isinstance(child, TensorParallelLinear):
    spec = child.shard_spec
    full_in = int(spec.full_in_features or 0)
    full_out = int(spec.full_out_features or 0)
    if full_in <= 0 or full_out <= 0:
      raise ValueError(f"TP layer {entry.full_name!r} has no full input/output geometry.")
    return [full_out, full_in]
  return [int(dim) for dim in entry.inner.weight.shape]


def _actual_layer_metadata(
  entry: Any,
  meta: Any,
  *,
  source_world_size: int,
  target_tp_size: int,
) -> dict[str, Any]:
  child = entry.child
  has_bias = getattr(child, "bias", None) is not None or getattr(entry.inner, "bias",
                                                                 None) is not None
  if source_world_size == 1:
    shard_mode, tp_size = None, 1
  elif isinstance(child, TensorParallelLinear):
    shard_mode = {
      "col": "colwise",
      "row": "rowwise",
      "shard0": "colwise",
      "shard1": "rowwise",
    }.get(str(child.shard_spec.mode), str(child.shard_spec.mode))
    tp_size = int(getattr(child.runtime, "tp_size", 1) or 1)
    if tp_size != target_tp_size:
      raise ValueError(f"TP layer {entry.full_name!r} has runtime tp={tp_size}, expected "
                       f"{target_tp_size}.")
  else:
    shard_mode, tp_size = None, 1
  return {
    "candidate_names": list(meta.candidate_names),
    "num_params": int(meta.num_params),
    "weight_shape": _global_weight_shape(entry),
    "low_reason": meta.low_reason,
    "shard_mode": shard_mode,
    "tp_size": tp_size,
    "has_bias": has_bias,
  }


def _candidate_fingerprint(
  class_ref: str,
  metadata: Mapping[str, Any],
  topology: Mapping[str, Any],
  *,
  extended: bool,
) -> str:
  layers = {}
  for name, meta in sorted(metadata.items()):
    entry = {
      "candidate_names": list(meta["candidate_names"]),
      "num_params": int(meta["num_params"]),
      "weight_shape": list(meta["weight_shape"]),
      "low_reason": meta["low_reason"],
    }
    if extended:
      entry.update({
        "shard_mode": meta["shard_mode"],
        "tp_size": int(meta["tp_size"]),
        "has_bias": bool(meta["has_bias"]),
      })
    layers[name] = entry
  payload = {"model_class": class_ref, "topology": topology, "layers": layers}
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  return hashlib.sha256(encoded).hexdigest()


def _validate_plan_against_shell(
  resolved: Mapping[str, Any],
  *,
  shell: nn.Module,
  class_ref: str,
  linears: Mapping[str, Any],
  config: QuantizeConfig,
  tp_size: int,
) -> dict[str, Any]:
  """Bind one schema-validated plan to the planned shell and return the shell metadata."""

  from ..precision_plan import collect_auto_meta

  metas = collect_auto_meta(shell, config, resolved["low_quant_type"], "bf16")
  if sorted(metas) != resolved["candidate_layers"]:
    raise ValueError("Streaming auto-precision candidate set changed; exact replay is refused.")
  supported = sorted(name for name, meta in metas.items() if meta.low_reason is None)
  if supported != resolved["supported_low_layers"]:
    raise ValueError("Streaming auto-precision low-support set changed; exact replay is refused.")
  source_world_size = resolved["topology"]["world_size"]
  actual = {
    name:
    _actual_layer_metadata(
      linears[name],
      meta,
      source_world_size=source_world_size,
      target_tp_size=tp_size,
    )
    for name, meta in metas.items()
  }
  extended = "layer_metadata" in resolved
  fingerprint = _candidate_fingerprint(class_ref, actual, resolved["topology"], extended=extended)
  if fingerprint != resolved["model"]["candidate_fingerprint"]:
    raise ValueError("Streaming auto-precision candidate fingerprint mismatch; geometry or support "
                     "metadata changed.")
  if extended:
    for name, expected in resolved["layer_metadata"].items():
      expected_fields = {key: expected[key] for key in actual[name]}
      if actual[name] != expected_fields:
        raise ValueError(f"Streaming auto-precision layer {name!r} geometry/support changed: "
                         f"expected {expected_fields}, got {actual[name]}.")
  for name, high_type in resolved["high_layers"].items():
    if high_type == "bf16":
      continue
    entry = linears[name]
    reason, _mode, _weight_only = native_layer_support(entry.child, entry.inner, high_type)
    if reason is not None:
      raise ValueError(f"Streaming auto-precision cannot restore {name!r} to {high_type!r}: "
                       f"{reason}.")
  return metas


def _recorded_checkpoint_plan(
  resolved: Mapping[str, Any],
  metas: Mapping[str, Any],
  *,
  shell: nn.Module,
  config: QuantizeConfig,
  tp_size: int,
) -> dict[str, Any]:
  """Build the strict AP-4 plan the component manifest records for one checkpoint.

  ``--auto-precision-plan`` ingestion accepts a source replay plan: its ``topology`` and its
  optional ``layer_metadata`` describe the checkpoint the allocation was generated for and are
  verified against the planned shell before replay. The recorded manifest plan describes the
  checkpoint that is written, so the public loader can bind it to the loaded shell: its topology
  is the conversion topology, its layer metadata comes from the planned shell and its fingerprint
  is the canonical one over that metadata. Recorded ``execution`` reflects this checkpoint's
  streaming fused flags, not the source plan's.

  :param resolved: Schema-validated source replay plan.
  :param metas: Planned-shell metadata of the candidate set.
  :param shell: Planned meta shell the checkpoint is written from.
  :param config: Effective native quantization configuration.
  :param tp_size: Baked TP degree of the checkpoint.
  :returns: Strict AP-4 plan stored in the component manifest.
  """

  from ..auto_precision_plan import _recorded_high_type, build_auto_precision_plan
  from ..precision_plan import collect_auto_meta, native_family

  low_type = str(resolved["low_quant_type"])
  recorded_metas = metas
  declared_high = _recorded_high_type(resolved)
  if declared_high not in (None, "bf16") and native_family(declared_high) is not None:
    # AP-4 records the high-support reason relative to the high type the plan declares.
    recorded_metas = collect_auto_meta(shell, config, low_type, declared_high)
  report = resolved.get("report")
  if isinstance(report, Mapping):
    report = dict(report)
    if "execution" in report:
      report["execution"] = {
        "fp8_fused_mlp": bool(getattr(config, "fp8_fused_mlp", False)),
        "fp4_fused_mlp": bool(getattr(config, "fp4_fused_mlp", False)),
      }
  return build_auto_precision_plan(
    shell,
    dict(recorded_metas),
    low_type,
    resolved["high_layers"],
    resolved["low_layers"],
    fp4_kwargs=config.get_fp4_kwargs(),
    topology={"world_size": int(tp_size)},
    report=report,
  )


def resolve_streaming_exact_plan(
  plan: Mapping[str, Any],
  *,
  shell: nn.Module,
  linears: Mapping[str, Any],
  config: QuantizeConfig,
  tp_size: int,
) -> StreamingExactResolution:
  """Resolve exact ordinary-Linear targets without fuzzy or fused-name matching.

  Layers outside the AP candidate set and candidates without low support are explicitly retained as
  BF16. Any plan reference to a missing, grouped, custom or fused module fails closed.

  :param plan: Schema-validated AP exact plan.
  :param shell: Current component shell used for exact class validation.
  :param linears: The same ordinary-Linear entries used by the streaming binding.
  :param config: Effective native quantization configuration.
  :param tp_size: Target baked TP degree.
  :returns: Complete exact target mapping for every generic streaming Linear, the strict plan
    recorded in the component manifest, and the source plan's topology world size.
  """

  resolved = validate_streaming_exact_plan(plan)
  cls = type(shell)
  class_ref = f"{cls.__module__}:{cls.__qualname__}"
  if resolved["model"]["class"] != class_ref:
    raise ValueError(f"Streaming auto-precision plan targets {resolved['model']['class']!r}, not "
                     f"{class_ref!r}.")
  if resolved["low_quant_type"] != config.quant_type:
    raise ValueError(f"Streaming auto-precision low type {resolved['low_quant_type']!r} does not "
                     f"match configured {config.quant_type!r}.")
  world_size = resolved["topology"]["world_size"]
  if world_size not in (1, tp_size):
    raise ValueError(f"Streaming auto-precision topology world_size={world_size} is incompatible "
                     f"with source-replay TP={tp_size}; expected 1 or {tp_size}.")
  if "fp4_kwargs" in resolved and hasattr(config, "get_fp4_kwargs"):
    quant_types = set(resolved["high_layers"].values()) | set(resolved["low_layers"].values())
    expected_recipe = _normalized_fp4_recipe(resolved["fp4_kwargs"], quant_types)
    configured_recipe = _normalized_fp4_recipe(config.get_fp4_kwargs(), quant_types)
    if expected_recipe != configured_recipe:
      raise ValueError("Streaming auto-precision fp4_kwargs do not match the conversion config.")
  plan_names = set(resolved["candidate_layers"])
  unknown = sorted(plan_names - set(linears))
  if unknown:
    raise ValueError(f"Streaming auto-precision source-to-target mapping is incomplete or fused; "
                     f"unknown/non-Linear target(s): {unknown[:8]}.")
  non_plain = sorted(name for name in plan_names if type(linears[name].inner) is not nn.Linear)
  if non_plain:
    raise ValueError(f"Streaming auto-precision supports ordinary nn.Linear only; grouped/custom "
                     f"target(s): {non_plain[:8]}.")
  metas = _validate_plan_against_shell(
    resolved,
    shell=shell,
    class_ref=class_ref,
    linears=linears,
    config=config,
    tp_size=tp_size,
  )
  targets = {name: "bf16" for name in linears}
  targets.update(resolved["low_layers"])
  targets.update(resolved["high_layers"])
  return StreamingExactResolution(
    targets=targets,
    recorded_plan=_recorded_checkpoint_plan(resolved,
                                            metas,
                                            shell=shell,
                                            config=config,
                                            tp_size=tp_size),
    source_world_size=int(world_size),
  )
