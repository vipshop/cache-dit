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

from .precision_plan import collect_auto_meta
from .precision_plan import native_family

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
  world_size = topology.get("world_size") if isinstance(topology, dict) else None
  if type(world_size) is not int:
    raise ValueError("Auto-precision plan topology must contain integer world_size.")
  if world_size <= 0:
    raise ValueError("Auto-precision plan topology.world_size must be positive.")
  _json_clone(topology, "Auto-precision plan topology")
  if "report" in plan:
    _json_clone(plan["report"], "Auto-precision plan report")
  return {
    **plan,
    "high_layers": high_layers,
    "low_layers": low_layers,
    "candidate_layers": candidate_layers,
    "supported_low_layers": supported_low_layers,
  }


def build_auto_precision_plan(module: nn.Module,
                              metas: Mapping[str, Any],
                              low_quant_type: str,
                              high_layers: Mapping[str, str],
                              low_layers: Mapping[str, str],
                              *,
                              topology: Mapping[str, Any] | None = None,
                              report: Mapping[str, Any] | None = None) -> dict[str, Any]:
  """Build a deterministic exact plan from collected layer metadata.

  :param module: Root module whose class identity is recorded.
  :param metas: Candidate metadata collected for the base low type.
  :param low_quant_type: Base low-precision type shared by all low entries.
  :param high_layers: Exact high-precision layer-to-type mapping, optionally BF16.
  :param low_layers: Exact low-precision layer-to-type mapping.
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
  metas = collect_auto_meta(module, config, low_type, "bf16")
  if resolved["candidate_layers"] != sorted(metas):
    raise ValueError("Auto-precision candidate set changed: missing or newly eligible layers.")
  supported_low = sorted(name for name, meta in metas.items() if meta.low_reason is None)
  if resolved["supported_low_layers"] != supported_low:
    raise ValueError("Auto-precision low-support set changed; replay is not exact.")
  fingerprint = _candidate_fingerprint(model_class, metas, resolved_topology)
  if resolved["model"]["candidate_fingerprint"] != fingerprint:
    raise ValueError("Auto-precision candidate fingerprint mismatch; layer geometry or support "
                     "metadata changed.")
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
  "dump_auto_precision_plan",
  "load_auto_precision_plan",
  "validate_auto_precision_plan",
  "validate_auto_precision_plan_data",
]
