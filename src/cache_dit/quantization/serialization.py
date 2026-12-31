"""Serialization of quantized diffusion pipelines and their components."""

from __future__ import annotations

import copy
import dataclasses
import filecmp
import importlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from ..logger import init_logger
from .backend import QuantizeBackend
from .config import QuantizeConfig, canonical_svdq_quant_type
from .streaming import geometry as _geometry

logger = init_logger(__name__)

_PIPELINE_MANIFEST = "quant_manifest.json"
_COMPONENT_MANIFEST = "component_manifest.json"
_QUANTIZED_COMPONENTS_DIR = "cache_dit_quant"
_PIPELINE_FORMAT = "cache_dit_quantized_pipeline"
_COMPONENT_FORMAT = "cache_dit_quantized_component"
_MANIFEST_VERSION = 1
_TORCHAO_PREFIX = "_cache_dit."
_TORCHAO_SERIALIZABLE_TYPES = frozenset({
  "float8_per_row",
  "float8_per_tensor",
  "float8_per_block",
  "float8_weight_only",
  "nvfp4",
  "nvfp4_weight_only",
})


def _read_json(path: Path) -> dict[str, Any]:
  if not path.is_file():
    raise FileNotFoundError(f"Quantization manifest not found: {path}")
  from .auto_precision_plan import _reject_duplicate_keys

  with path.open("r", encoding="utf-8") as file:
    payload = json.load(file, object_pairs_hook=_reject_duplicate_keys)
  if not isinstance(payload, dict):
    raise ValueError(f"Quantization manifest at {path} must contain a JSON object.")
  return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w", encoding="utf-8") as file:
    json.dump(payload, file, indent=2, sort_keys=True)
    file.write("\n")


def _class_ref(cls: type) -> str:
  return f"{cls.__module__}:{cls.__qualname__}"


def _resolve_class(class_ref: str) -> type:
  try:
    module_name, qualname = class_ref.split(":", 1)
    value = importlib.import_module(module_name)
    for part in qualname.split("."):
      value = getattr(value, part)
  except (ImportError, AttributeError, ValueError) as exc:
    raise ValueError(f"Cannot resolve quantized component class {class_ref!r}.") from exc
  if not isinstance(value, type):
    raise TypeError(f"Quantized component class {class_ref!r} is not a class.")
  return value


def _config_snapshot(config: QuantizeConfig) -> dict[str, Any]:
  transient_fields = {
    "calibrate_fn", "serialize_to", "filter_fn", "observer", "auto_precision",
    "_auto_precision_has_nvfp4", "_svdq_inference_load"
  }
  snapshot = {}
  for field in dataclasses.fields(config):
    if field.name in transient_fields:
      continue
    value = getattr(config, field.name)
    if field.name == "backend":
      snapshot[field.name] = value.value
      continue
    if field.name == "svdq_kwargs" and isinstance(value, dict):
      # The calibration sidecar path is machine-local provenance. A checkpoint keeps the sidecar
      # content digest instead, so it still loads after the sidecar directory is gone and the
      # snapshot never depends on where the sidecar used to live.
      value = {key: item for key, item in value.items() if key != "calibration_spans_path"}
    snapshot[field.name] = copy.deepcopy(value)
  return snapshot


def _restore_config(
  snapshot: Mapping[str, Any],
  *,
  serialize_to: str | None = None,
  svdq_overrides: Mapping[str, Any] | None = None,
  auto_precision_has_nvfp4: bool = False,
  svdq_inference_load: bool = False,
) -> QuantizeConfig:
  kwargs = copy.deepcopy(dict(snapshot))
  kwargs.pop("_auto_precision_has_nvfp4", None)
  kwargs["_auto_precision_has_nvfp4"] = auto_precision_has_nvfp4
  # An untrusted manifest can never switch the inference-load bypass on: the loader decides, and
  # the flag is cleared again at the end of `QuantizeConfig.__post_init__`.
  kwargs.pop("_svdq_inference_load", None)
  kwargs["_svdq_inference_load"] = bool(svdq_inference_load)
  if serialize_to is not None:
    kwargs["serialize_to"] = serialize_to
  if svdq_overrides:
    svdq_kwargs = dict(kwargs.get("svdq_kwargs") or {})
    svdq_kwargs.update(svdq_overrides)
    kwargs["svdq_kwargs"] = svdq_kwargs
  return QuantizeConfig(**kwargs)


def _is_svdq_ptq_quant_type(quant_type: str) -> bool:
  """Return whether a recorded quant_type is an SVDQ post-training (non-``_dq``) type.

  The streaming loader decides from the recorded type whether the restored config snapshot is
  allowed to skip the calibration-source requirements: a PTQ checkpoint records neither a
  calibration callback nor a sidecar path, because inference load reads the packed tensors only.

  :param quant_type: Recorded SVDQ or non-SVDQ quantization type.
  :returns: ``True`` for an SVDQ type without the ``_dq`` suffix.
  """

  from .streaming.svdq import svdq_quant_type_details

  if not str(quant_type).startswith("svdq"):
    return False
  try:
    return not svdq_quant_type_details(str(quant_type))["is_dq"]
  except ValueError:
    return False


def _serialization_kind(config: QuantizeConfig) -> str:
  if config.backend == QuantizeBackend.TORCHAO:
    if config.quant_type not in _TORCHAO_SERIALIZABLE_TYPES:
      raise ValueError(f"TorchAO quant_type {config.quant_type!r} does not support checkpoint "
                       "serialization yet.")
    return "torchao"
  if config.is_svdq():
    return "svdq"
  if config.is_fp6():
    return "native_fp6"
  if config.quant_type in {"nvfp4", "nvfp4_weight_only"}:
    return "native_fp4"
  if config.quant_type in {
      "float8_per_row", "float8_per_tensor", "float8_per_block", "float8_weight_only"
  }:
    return "native_fp8"
  raise ValueError(f"Quantization config {config.quant_type!r} does not support checkpoint "
                   "serialization yet.")


def _safe_tensor(tensor: torch.Tensor) -> torch.Tensor:
  return tensor.detach().to("cpu").contiguous().clone()


def _save_nonpersistent_buffers(
  module: nn.Module,
  component_dir: Path,
  excluded: set[str],
) -> dict[str, Any] | None:
  from safetensors.torch import save_file

  persistent = set(module.state_dict())
  state = {
    name: _safe_tensor(tensor)
    for name, tensor in module.named_buffers() if name not in persistent and name not in excluded
  }
  if not state:
    return None
  save_file(state, str(component_dir / "buffers.safetensors"))
  return {"weights": "buffers.safetensors", "tensors": sorted(state)}


def _assign_buffer(module: nn.Module, name: str, tensor: torch.Tensor) -> None:
  parent_name, _, child_name = name.rpartition(".")
  parent = module.get_submodule(parent_name) if parent_name else module
  target = getattr(parent, child_name)
  if tensor.shape != target.shape or tensor.dtype != target.dtype:
    raise ValueError(f"Buffer {name!r} has shape/dtype {tensor.shape}/{tensor.dtype}, "
                     f"expected {target.shape}/{target.dtype}.")
  setattr(parent, child_name, tensor)


def _load_nonpersistent_buffers(
  module: nn.Module,
  component_dir: Path,
  manifest: Mapping[str, Any],
) -> None:
  from safetensors.torch import load_file

  spec = manifest.get("nonpersistent_buffers")
  if spec is None:
    return
  state = load_file(str(component_dir / str(spec["weights"])), device="cpu")
  expected = set(spec["tensors"])
  if set(state) != expected:
    raise ValueError("Non-persistent buffer checkpoint keys do not match its manifest: "
                     f"missing={sorted(expected - set(state))[:8]}, "
                     f"unexpected={sorted(set(state) - expected)[:8]}")
  for name, tensor in state.items():
    _assign_buffer(module, name, tensor)


def _iter_tensor_attributes(module: nn.Module):
  for module_name, submodule in module.named_modules():
    for attribute, value in vars(submodule).items():
      path = f"{module_name}.{attribute}" if module_name else attribute
      if isinstance(value, torch.Tensor):
        yield path, "tensor", value
      elif (isinstance(value, (list, tuple)) and value
            and all(isinstance(item, torch.Tensor) for item in value)):
        yield path, type(value).__name__, value


def _save_tensor_attributes(module: nn.Module, component_dir: Path) -> dict[str, Any] | None:
  from safetensors.torch import save_file

  state = {}
  entries = []
  complex_tensors = {}
  for path, kind, value in _iter_tensor_attributes(module):
    values = [value] if kind == "tensor" else list(value)
    entry = {"path": path, "kind": kind}
    if kind != "tensor":
      entry["length"] = len(values)
    entries.append(entry)
    for index, tensor in enumerate(values):
      key = path if kind == "tensor" else f"{path}.{index}"
      if tensor.is_complex():
        complex_tensors[key] = str(tensor.dtype)
        tensor = torch.view_as_real(tensor)
      state[key] = _safe_tensor(tensor)
  if not state:
    return None
  save_file(state, str(component_dir / "attributes.safetensors"))
  return {"weights": "attributes.safetensors", "entries": entries, "complex": complex_tensors}


def _load_tensor_attributes(
  module: nn.Module,
  component_dir: Path,
  manifest: Mapping[str, Any],
  device: torch.device,
) -> None:
  from safetensors.torch import load_file

  spec = manifest.get("tensor_attributes")
  if spec is None:
    return
  state = load_file(str(component_dir / str(spec["weights"])), device="cpu")
  complex_tensors = spec.get("complex") or {}
  for key, dtype in complex_tensors.items():
    state[key] = torch.view_as_complex(state[key])
  expected = set(state)
  for entry in spec["entries"]:
    path = entry["path"]
    module_name, _, attribute = path.rpartition(".")
    submodule = module.get_submodule(module_name) if module_name else module
    kind = entry["kind"]
    values = [state[path]] if kind == "tensor" else [
      state[f"{path}.{index}"] for index in range(entry["length"])
    ]
    target = getattr(submodule, attribute)
    targets = [target] if kind == "tensor" else list(target)
    if len(values) != len(targets):
      raise ValueError(f"Tensor attribute {path!r} length does not match the component shell.")
    for key, tensor, target_tensor in zip(
      [path] if kind == "tensor" else [f"{path}.{index}" for index in range(len(values))],
        values,
        targets,
    ):
      if tensor.shape != target_tensor.shape or tensor.dtype != target_tensor.dtype:
        raise ValueError(f"Tensor attribute {key!r} has shape/dtype "
                         f"{tensor.shape}/{tensor.dtype}, expected "
                         f"{target_tensor.shape}/{target_tensor.dtype}.")
    values = [tensor.to(device) for tensor in values]
    if kind == "tensor":
      setattr(submodule, attribute, values[0])
    else:
      setattr(submodule, attribute, tuple(values) if kind == "tuple" else values)
    expected.discard(path)
    if kind != "tensor":
      expected.difference_update(f"{path}.{index}" for index in range(len(values)))
  if expected:
    raise ValueError(f"Tensor attribute checkpoint has unprocessed tensors: {sorted(expected)[:8]}")


def _assert_materialized(module: nn.Module) -> None:
  meta = [name for name, tensor in module.named_parameters() if tensor.is_meta]
  meta.extend(name for name, tensor in module.named_buffers() if tensor.is_meta)
  for path, kind, value in _iter_tensor_attributes(module):
    values = [value] if kind == "tensor" else value
    meta.extend(f"{path}.{index}" for index, tensor in enumerate(values) if tensor.is_meta)
  if meta:
    raise ValueError("Quantized checkpoint left parameters/buffers/attributes on the meta device; "
                     f"reconvert with complete tensor-state support: {meta[:8]}")


def _save_component_config(component: nn.Module, config_dir: Path) -> None:
  config_dir.mkdir(parents=True, exist_ok=True)
  saver = getattr(component, "save_config", None)
  if callable(saver):
    saver(str(config_dir))
    return
  config = getattr(component, "config", None)
  saver = getattr(config, "save_pretrained", None)
  if callable(saver):
    saver(str(config_dir))
    return
  raise TypeError(f"{type(component).__name__} does not provide a serializable config.")


def _save_component_config_value(component: nn.Module, config: Any, config_dir: Path) -> None:
  if callable(getattr(component, "save_config", None)) and hasattr(component, "_internal_dict"):
    internal = component._internal_dict
    try:
      component._internal_dict = config
      _save_component_config(component, config_dir)
    finally:
      component._internal_dict = internal
    return
  if hasattr(component, "config"):
    original = component.config
    try:
      component.config = config
      _save_component_config(component, config_dir)
    finally:
      component.config = original
    return
  _save_component_config(component, config_dir)


def _load_component_config(cls: type, config_path: Path) -> Any:
  if hasattr(cls, "load_config"):
    return cls.load_config(str(config_path))
  from transformers import AutoConfig

  return AutoConfig.from_pretrained(str(config_path.parent), local_files_only=True)


def _build_component_shell(cls: type, config: Any) -> nn.Module:
  if hasattr(cls, "from_config"):
    with torch.device("meta"):
      return cls.from_config(copy.deepcopy(config))
  with torch.device("meta"):
    return cls(copy.deepcopy(config))


def _native_layer_entry(submodule: nn.Module) -> dict[str, str] | None:
  from .fp4.linear import NVFP4Linear
  from .fp4.linear import NVFP4WeightOnlyLinear
  from .fp6.linear import FP6Linear
  from .fp6.linear import FP6W6A6Linear
  from .fp8.linear import QW8A8Linear
  from .fp8.linear import QW8A16Linear

  if isinstance(submodule, QW8A16Linear):
    return {"type": "QW8A16Linear"}
  if isinstance(submodule, QW8A8Linear):
    return {"type": "QW8A8Linear", "mode": submodule.mode}
  if isinstance(submodule, NVFP4WeightOnlyLinear):
    return {"type": "NVFP4WeightOnlyLinear"}
  if isinstance(submodule, NVFP4Linear):
    return {"type": "NVFP4Linear"}
  if isinstance(submodule, FP6Linear):
    return {"type": "FP6Linear"}
  if isinstance(submodule, FP6W6A6Linear):
    return {"type": "FP6W6A6Linear"}
  return None


def _validate_auto_precision_native_layers(manifest: Mapping[str, Any]) -> dict[str, Any]:
  from .auto_precision_plan import validate_auto_precision_plan_data
  from .precision_plan import native_family

  plan = validate_auto_precision_plan_data(manifest["auto_precision"])
  expected = {
    name: quant_type
    for name, quant_type in (*plan["low_layers"].items(), *plan["high_layers"].items())
    if quant_type != "bf16"
  }
  actual = {}
  for name, layer in (manifest.get("native_layers") or {}).items():
    layer_type = layer.get("type")
    if layer_type == "QW8A8Linear":
      quant_type = f"float8_{layer.get('mode')}"
    elif layer_type == "QW8A16Linear":
      quant_type = "float8_weight_only"
    elif layer_type == "NVFP4Linear":
      quant_type = "nvfp4"
    elif layer_type == "NVFP4WeightOnlyLinear":
      quant_type = "nvfp4_weight_only"
    else:
      raise ValueError(f"Auto-precision manifest layer {name!r} has unsupported type "
                       f"{layer_type!r}.")
    if native_family(quant_type) is None:
      raise ValueError(f"Auto-precision manifest layer {name!r} has invalid quant type "
                       f"{quant_type!r}.")
    actual[name] = quant_type
  if actual != expected:
    changed = sorted(name for name in set(actual) | set(expected)
                     if actual.get(name) != expected.get(name))
    details = [(name, expected.get(name), actual.get(name)) for name in changed[:8]]
    raise ValueError("Auto-precision plan does not match native checkpoint layers "
                     f"(name, planned, actual): {details}.")
  return plan


def _native_layer_map(module: nn.Module) -> dict[str, dict[str, str]]:
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  config = getattr(module, "_quantize_config", None)
  fp4_kwargs = config.get_fp4_kwargs() if config is not None and hasattr(config,
                                                                         "get_fp4_kwargs") else {}
  weight_scale_search = fp4_kwargs.get("weight_scale_search", "rtn")
  layers = {}
  skipped: set[str] = set()
  for name, submodule in module.named_modules():
    if name in skipped:
      continue
    wrapper = submodule if isinstance(submodule, TensorParallelLinear) else None
    target = wrapper.linear if wrapper is not None else submodule
    entry = _native_layer_entry(target)
    if entry is None:
      continue
    if entry["type"] in {"NVFP4Linear", "NVFP4WeightOnlyLinear"}:
      entry["weight_scale_search"] = weight_scale_search
    if wrapper is not None:
      entry["tp_mode"] = wrapper.shard_spec.mode
      skipped.add(f"{name}.linear" if name else "linear")
    layers[name] = entry
  if not layers:
    raise ValueError("No cache-dit native FP8/FP4/FP6 layers were found for serialization.")
  return layers


def _native_buffer_names(layer: Mapping[str, str]) -> tuple[str, ...]:
  if layer["type"] in {"QW8A8Linear", "QW8A16Linear"}:
    return ("qweight", "wscales")
  if layer["type"] in {"NVFP4Linear", "NVFP4WeightOnlyLinear"}:
    return ("qweight", "wscales", "wglobal_scales")
  if layer["type"] in {"FP6Linear", "FP6W6A6Linear"}:
    return ("qweight", "wscales")
  raise ValueError(f"Unknown native quantized layer type {layer['type']!r}.")


def _native_state_dict(
  module: nn.Module,
  layers: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  excluded_prefixes = [f"{name}." if name else "" for name in layers]
  state = {}
  for key, value in module.state_dict().items():
    if any(key.startswith(prefix) for prefix in excluded_prefixes if prefix):
      continue
    state[key] = _safe_tensor(value)
  if "" in layers:
    state = {}
  storage_dtypes = {}
  for name, layer in layers.items():
    submodule = module if not name else module.get_submodule(name)
    wrapper = submodule if isinstance(submodule, TensorParallelLinear) else None
    target = wrapper.linear if wrapper is not None else submodule
    for buffer_name in _native_buffer_names(layer):
      key = f"{name}.{buffer_name}" if name else buffer_name
      tensor = getattr(target, buffer_name)
      storage_dtypes[key] = str(tensor.dtype)
      if tensor.dtype == torch.float4_e2m1fn_x2:
        tensor = tensor.view(torch.uint8)
      state[key] = _safe_tensor(tensor)
    if getattr(target, "bias",
               None) is not None or (wrapper is not None
                                     and getattr(wrapper, "bias", None) is not None):
      bias_key = f"{name}.bias" if name else "bias"
      if wrapper is not None and layer.get("tp_mode") == "rowwise" and getattr(
          wrapper, "bias", None) is not None:
        padded = torch.zeros(target.quantized_out_features,
                             dtype=torch.bfloat16,
                             device=wrapper.bias.device)
        padded[:target.out_features].copy_(wrapper.bias[:target.out_features].detach().bfloat16())
        bias_tensor = padded
      elif getattr(target, "bias", None) is not None:
        bias_tensor = target.bias.detach()
      else:
        bias_tensor = wrapper.bias.detach()
      state[bias_key] = _safe_tensor(bias_tensor)
  return state, storage_dtypes


def _save_native_component(
  module: nn.Module,
  component_dir: Path,
  layers: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
  from safetensors.torch import save_file

  state, storage_dtypes = _native_state_dict(module, layers)
  save_file(state, str(component_dir / "weights.safetensors"))
  return {
    "weights": "weights.safetensors",
    "native_layers": dict(layers),
    "storage_dtypes": storage_dtypes,
  }


def _local_native_shell(name: str, layer: Mapping[str, str], shell_linear: nn.Linear,
                        tp_plan: Mapping[str, Any] | None, tp_rank: int) -> nn.Linear:
  mode = layer.get("tp_mode")
  if not mode:
    return shell_linear
  if tp_plan is None:
    raise ValueError(f"Native TP layer {name!r} requires a recorded tp_plan to load local shards.")
  spec = (tp_plan.get("layers") or {}).get(name)
  if spec is None:
    spec = next(
      (fused
       for fused in (tp_plan.get("fused_projections") or ()) if fused.get("target_path") == name),
      None)
  full_in = int((spec or {}).get("full_in_features") or getattr(shell_linear, "in_features", 0))
  full_out = int((spec or {}).get("full_out_features") or getattr(shell_linear, "out_features", 0))
  tp_size = max(int(tp_plan.get("tp_size", 1) or 1), 1)
  try:
    local_in, local_out = _geometry.local_linear_shape(
      str(mode),
      spec,
      tp_size,
      tp_rank,
      full_in=full_in,
      full_out=full_out,
    )
  except ValueError as exc:
    raise ValueError(f"Unsupported native TP shard mode {mode!r} for layer {name!r}.") from exc
  if local_in <= 0 or local_out <= 0:
    raise ValueError(f"Invalid local shard geometry for {name!r}: local_in={local_in}, "
                     f"local_out={local_out}.")
  return nn.Linear(local_in,
                   local_out,
                   bias=getattr(shell_linear, "bias", None) is not None,
                   device="meta",
                   dtype=torch.bfloat16)


def _replace_native_layers(
  module: nn.Module,
  layers: Mapping[str, Mapping[str, str]],
  *,
  tp_plan: Mapping[str, Any] | None = None,
  tp_rank: int = 0,
) -> nn.Module:
  from .fp4.linear import NVFP4Linear
  from .fp4.linear import NVFP4WeightOnlyLinear
  from .fp6.linear import FP6Linear
  from .fp6.linear import FP6W6A6Linear
  from .fp8.linear import QW8A8Linear
  from .fp8.linear import QW8A16Linear

  def _make_layer(spec: Mapping[str, str], linear: nn.Linear) -> nn.Module:
    layer_type = spec["type"]
    if layer_type == "QW8A8Linear":
      return QW8A8Linear.from_linear_meta(linear, spec["mode"])
    if layer_type == "QW8A16Linear":
      return QW8A16Linear.from_linear_meta(linear, spec.get("mode", "per_row"))
    if layer_type == "NVFP4Linear":
      return NVFP4Linear.from_linear_meta(linear)
    if layer_type == "NVFP4WeightOnlyLinear":
      return NVFP4WeightOnlyLinear.from_linear_meta(linear)
    if layer_type == "FP6Linear":
      return FP6Linear.from_linear_meta(linear)
    if layer_type == "FP6W6A6Linear":
      return FP6W6A6Linear.from_linear_meta(linear)
    raise ValueError(f"Unknown native quantized layer type {layer_type!r}.")

  for name, layer in layers.items():
    if not name:
      if not isinstance(module, nn.Linear):
        raise TypeError("The root native quantized layer must replace an nn.Linear.")
      module = _make_layer(layer, _local_native_shell(name, layer, module, tp_plan, tp_rank))
      continue
    parent_name, _, child_name = name.rpartition(".")
    parent = module.get_submodule(parent_name) if parent_name else module
    child = getattr(parent, child_name)
    if not isinstance(child, nn.Linear):
      raise TypeError(f"Expected nn.Linear at {name!r}, got {type(child).__name__}.")
    local_child = _local_native_shell(name, layer, child, tp_plan, tp_rank)
    setattr(parent, child_name, _make_layer(layer, local_child))
  return module


def _component_load_device(module: nn.Module) -> torch.device:
  for tensor in module.parameters():
    if tensor.device.type != "meta":
      return tensor.device
  for tensor in module.buffers():
    if tensor.device.type != "meta":
      return tensor.device
  return torch.device("cpu")


def _replace_tp_bf16_shells(
  module: nn.Module,
  layers: Mapping[str, Mapping[str, str]],
  tp_plan: Mapping[str, Any] | None,
  tp_rank: int,
) -> nn.Module:
  """Rewrite unquantized sharded ``nn.Linear`` layers into local meta shells."""

  if tp_plan is None:
    return module
  plan_layers: dict[str, Mapping[str, Any]] = dict(tp_plan.get("layers") or {})
  for fused in tp_plan.get("fused_projections") or ():
    target_path = fused.get("target_path")
    if target_path and str(fused.get("mode", "col")) != "replicate":
      plan_layers.setdefault(str(target_path), fused)
  for path, raw_layer in plan_layers.items():
    if path in layers:
      continue
    try:
      mode = _geometry.normalize_shard_mode(raw_layer.get("mode"))
    except ValueError:
      continue
    if mode == "replicate":
      continue
    if not path:
      if isinstance(module, nn.Linear):
        module = _local_native_shell("", {"tp_mode": str(raw_layer.get("mode"))}, module, tp_plan,
                                     tp_rank)
      continue
    try:
      target = module.get_submodule(path)
    except AttributeError:
      continue
    if not isinstance(target, nn.Linear):
      continue
    parent_name, _, child_name = path.rpartition(".")
    parent = module.get_submodule(parent_name) if parent_name else module
    setattr(
      parent, child_name,
      _local_native_shell(path, {"tp_mode": str(raw_layer.get("mode"))}, target, tp_plan, tp_rank))
  return module


def _tp_saved_key_mapping(module: nn.Module, tp_plan: Mapping[str, Any] | None) -> dict[str, str]:
  """Map saved wrapper keys (``*.linear.weight``) to local ``nn.Linear`` shell keys."""

  if tp_plan is None:
    return {}
  paths = set((tp_plan.get("layers") or {}).keys())
  paths.update(
    str(fused.get("target_path")) for fused in (tp_plan.get("fused_projections") or ())
    if fused.get("target_path"))
  mapping: dict[str, str] = {}
  for path in paths:
    if not path:
      if isinstance(module, nn.Linear):
        mapping["linear.weight"] = "weight"
        mapping["linear.bias"] = "bias"
      continue
    try:
      target = module.get_submodule(path)
    except AttributeError:
      continue
    if not isinstance(target, nn.Linear):
      continue
    mapping[f"{path}.linear.weight"] = f"{path}.weight"
    mapping[f"{path}.linear.bias"] = f"{path}.bias"
  return mapping


def _assign_streaming_native_tensor(
  module: nn.Module,
  key: str,
  tensor: torch.Tensor,
  buffer_layers: Mapping[str, tuple[str, str]],
  storage_dtypes: Mapping[str, str],
) -> None:
  if key in buffer_layers:
    name, buffer_name = buffer_layers[key]
    if storage_dtypes.get(key) == str(torch.float4_e2m1fn_x2):
      tensor = tensor.view(torch.float4_e2m1fn_x2)
    submodule = module if not name else module.get_submodule(name)
    target = getattr(submodule, buffer_name)
    if tensor.shape != target.shape or tensor.dtype != target.dtype:
      raise ValueError(f"Native buffer {key!r} has shape/dtype {tensor.shape}/{tensor.dtype}, "
                       f"expected {target.shape}/{target.dtype}.")
    setattr(submodule, buffer_name, tensor)
    return
  parent_name, _, child_name = key.rpartition(".")
  parent = module.get_submodule(parent_name) if parent_name else module
  tensor = tensor.detach()
  if child_name in parent._parameters:
    parent._parameters[child_name] = nn.Parameter(tensor, requires_grad=False)
  elif child_name in parent._buffers:
    parent._buffers[child_name] = tensor
  else:
    raise ValueError(f"Native checkpoint entry {key!r} does not match a parameter or buffer.")


def _validate_streaming_native_entry(
  module: nn.Module,
  key: str,
  meta: Mapping[str, Any],
  buffer_layers: Mapping[str, tuple[str, str]],
  storage_dtypes: Mapping[str, str],
  target_state: Mapping[str, torch.Tensor],
) -> None:
  shape = tuple(int(dim) for dim in meta["shape"])
  stored_dtype = str(meta["dtype"])
  if key in buffer_layers:
    name, buffer_name = buffer_layers[key]
    submodule = module if not name else module.get_submodule(name)
    target = getattr(submodule, buffer_name)
    if storage_dtypes.get(key) == str(torch.float4_e2m1fn_x2):
      if stored_dtype != str(torch.uint8):
        raise ValueError(f"Native buffer {key!r} has stored dtype {stored_dtype!r}, expected "
                         f"{torch.uint8} for packed float4 storage.")
      logical_dtype = str(torch.float4_e2m1fn_x2)
    else:
      logical_dtype = stored_dtype
    if shape != tuple(int(dim) for dim in target.shape) or logical_dtype != str(target.dtype):
      raise ValueError(f"Native buffer {key!r} has shape/dtype {shape}/{logical_dtype}, expected "
                       f"{tuple(target.shape)}/{target.dtype}.")
    return
  target = target_state.get(key)
  if target is None:
    return
  expected_dtype = str(torch.bfloat16) if target.is_floating_point() else str(target.dtype)
  if shape != tuple(int(dim) for dim in target.shape) or stored_dtype != expected_dtype:
    raise ValueError(f"Native checkpoint tensor {key!r} has shape/dtype {shape}/{stored_dtype}, "
                     f"expected {tuple(target.shape)}/{expected_dtype}.")


def _load_streaming_native_tensors(
  module: nn.Module,
  component_dir: Path,
  manifest: Mapping[str, Any],
  expected: set[str],
  buffer_layers: Mapping[str, tuple[str, str]],
  key_map: Mapping[str, str],
  storage_dtypes: Mapping[str, str],
) -> None:
  from safetensors import safe_open

  from .streaming.journal import _validate_streaming_spec_metadata
  from .streaming.writer import verify_streaming_tensor_sha256

  # Validate every key and its metadata before mutating the shell. Hashing is deferred to the
  # assignment pass below so each tensor is read exactly once, never skipped.
  index = _validate_streaming_spec_metadata(manifest, component_dir)
  weight_files = list(manifest["streaming"]["weight_files"])
  normalized: dict[str, tuple[str, Mapping[str, Any]]] = {}
  for raw_key, meta in index["tensors"].items():
    mapped = key_map.get(raw_key, raw_key)
    if mapped in normalized:
      raise ValueError(f"Native checkpoint maps multiple tensors to {mapped!r}.")
    normalized[mapped] = (raw_key, meta)
  required = expected | set(buffer_layers)
  missing = required - set(normalized)
  unexpected = set(normalized) - required
  if missing:
    raise ValueError(f"Native checkpoint is missing tensors: {sorted(missing)[:8]}")
  if unexpected:
    raise ValueError(f"Native checkpoint has unexpected tensors: {sorted(unexpected)[:8]}")
  target_state = module.state_dict()
  for key, (_, meta) in normalized.items():
    _validate_streaming_native_entry(module, key, meta, buffer_layers, storage_dtypes, target_state)
  index_files = {entry["name"]: entry["keys"] for entry in index["files"]}
  from .native_guard import native_component_load

  with native_component_load():
    hashed: set[str] = set()
    for file_name in weight_files:
      file_path = component_dir / file_name
      with safe_open(str(file_path), framework="pt", device="cpu") as handle:
        for raw_key in index_files[file_name]:
          mapped = key_map.get(raw_key, raw_key)
          tensor = verify_streaming_tensor_sha256(
            handle,
            raw_key,
            index["tensors"][raw_key]["sha256"],
            context=f"Streaming weight file {file_path} tensor",
          )
          hashed.add(raw_key)
          _assign_streaming_native_tensor(module, mapped, tensor, buffer_layers, storage_dtypes)
          del tensor
    expected_hashed = set(index["tensors"])
    if hashed != expected_hashed:
      raise ValueError(f"Streaming native load did not hash every indexed tensor: "
                       f"missing={sorted(expected_hashed - hashed)[:8]}, "
                       f"unexpected={sorted(hashed - expected_hashed)[:8]}")


def _load_native_component(
  module: nn.Module,
  component_dir: Path,
  manifest: Mapping[str, Any],
  device: torch.device,
  *,
  assign_local: bool = False,
  tp_rank: int = 0,
) -> nn.Module:
  from safetensors import safe_open

  layers = manifest.get("native_layers")
  if not isinstance(layers, dict) or not layers:
    raise ValueError(f"Native quantization manifest at {component_dir} has no native_layers.")
  snapshot = manifest["quantize_config"]
  auto_plan_data = None
  auto_has_nvfp4 = False
  if "auto_precision" in manifest:
    from .auto_precision_plan import validate_auto_precision_plan_data
    from .precision_plan import native_family

    auto_plan_data = validate_auto_precision_plan_data(manifest["auto_precision"])
    quant_types = {
      auto_plan_data["low_quant_type"],
      *auto_plan_data["high_layers"].values(),
      *auto_plan_data["low_layers"].values(),
    }
    auto_has_nvfp4 = any(native_family(quant_type) == "nvfp4" for quant_type in quant_types)
  restored_config = _restore_config(snapshot, auto_precision_has_nvfp4=auto_has_nvfp4)
  auto_plan = None
  if auto_plan_data is not None:
    from .auto_precision_plan import validate_auto_precision_plan_snapshot

    auto_plan = validate_auto_precision_plan_snapshot(
      module,
      restored_config,
      auto_plan_data,
      unsharded_tp_plan=manifest.get("tp_plan") if assign_local else None)
    _validate_auto_precision_native_layers(manifest)
  tp_plan = manifest.get("tp_plan") if assign_local else None
  module = _replace_native_layers(module, layers, tp_plan=tp_plan, tp_rank=tp_rank)
  module = _replace_tp_bf16_shells(module, layers, tp_plan, tp_rank)
  key_map = _tp_saved_key_mapping(module, tp_plan)

  expected = set(module.state_dict())
  buffer_layers = {}
  for name, layer in layers.items():
    for buffer_name in _native_buffer_names(layer):
      key = f"{name}.{buffer_name}" if name else buffer_name
      buffer_layers[key] = (name, buffer_name)
  allowed_extra = set(buffer_layers)
  storage_dtypes = manifest.get("storage_dtypes") or {}

  if manifest.get("streaming") is not None:
    _load_streaming_native_tensors(module, component_dir, manifest, expected, buffer_layers,
                                   key_map, storage_dtypes)
  else:
    weights_path = component_dir / str(manifest["weights"])
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
      saved_state = {key: handle.get_tensor(key) for key in handle.keys()}
    state: dict[str, torch.Tensor] = {}
    for raw_key, tensor in saved_state.items():
      mapped = key_map.get(raw_key, raw_key)
      if mapped in state:
        raise ValueError(f"Native checkpoint maps multiple tensors to {mapped!r}.")
      state[mapped] = tensor
    missing = expected - set(state)
    unexpected = set(state) - expected - allowed_extra
    if missing:
      raise ValueError(f"Native checkpoint is missing tensors: {sorted(missing)[:8]}")
    if unexpected:
      raise ValueError(f"Native checkpoint has unexpected tensors: {sorted(unexpected)[:8]}")

    # Non-persistent buffers are restored manually below (bias=False leaves expected empty), so
    # this internal load must run inside the native_component_load exemption context.
    from .native_guard import native_component_load

    with native_component_load():
      module.load_state_dict({key: state[key] for key in expected}, assign=True, strict=True)
    for key, (name, buffer_name) in buffer_layers.items():
      tensor = state[key]
      if storage_dtypes.get(key) == str(torch.float4_e2m1fn_x2):
        tensor = tensor.view(torch.float4_e2m1fn_x2)
      submodule = module if not name else module.get_submodule(name)
      target = getattr(submodule, buffer_name)
      if tensor.shape != target.shape or tensor.dtype != target.dtype:
        raise ValueError(f"Native buffer {key!r} has shape/dtype {tensor.shape}/{tensor.dtype}, "
                         f"expected {target.shape}/{target.dtype}.")
      setattr(submodule, buffer_name, tensor)
  for layer_name in layers:
    layer_obj = module if not layer_name else module.get_submodule(layer_name)
    for non_persistent in layer_obj._non_persistent_buffers_set:
      buf = layer_obj._buffers.get(non_persistent)
      if buf is not None and buf.is_meta:
        raise RuntimeError(
          f"Native buffer {layer_name}.{non_persistent} remained on meta after load.")
  for layer_name in layers:
    layer_obj = module if not layer_name else module.get_submodule(layer_name)
    layer_obj.mark_native_buffers_ready()

  snapshot = manifest["quantize_config"]
  module._is_quantized = True
  module._quantize_config = restored_config
  module._quantize_type = manifest["quant_type"]
  module._exclude_layers = list(snapshot.get("exclude_layers") or [])
  fp8_layers = tuple(name for name, layer in layers.items()
                     if layer["type"] in {"QW8A8Linear", "QW8A16Linear"})
  fp4_layers = tuple(name for name, layer in layers.items()
                     if layer["type"] in {"NVFP4Linear", "NVFP4WeightOnlyLinear"})
  fp6_layers = tuple(name for name, layer in layers.items()
                     if layer["type"] in {"FP6Linear", "FP6W6A6Linear"})
  if fp8_layers:
    module._fp8_quantized_layers = fp8_layers
  if fp4_layers:
    module._fp4_quantized_layers = fp4_layers
  if fp6_layers:
    module._fp6_quantized_layers = fp6_layers
  if auto_plan is not None:
    for name, quant_type in auto_plan["high_layers"].items():
      if quant_type != "bf16":
        continue
      target = module.get_submodule(name)
      target = getattr(target, "linear", target)
      if type(target) is not nn.Linear or target.weight.dtype != torch.bfloat16:
        raise ValueError(f"Auto-precision checkpoint BF16 layer {name!r} is not an exact "
                         "BF16 nn.Linear after loading.")
    module._auto_precision_plan = copy.deepcopy(auto_plan)
    auto_result = copy.deepcopy(auto_plan.get("report") or {})
    auto_result.update({
      "policy": auto_result.get("policy", "replay"),
      "low_quant_type": auto_plan["low_quant_type"],
      "high_layers": copy.deepcopy(auto_plan["high_layers"]),
      "low_layers": copy.deepcopy(auto_plan["low_layers"]),
      "precision_plan": {},
      "exclude_layers": list(snapshot.get("exclude_layers") or []),
    })
    module._auto_precision_result = auto_result
  # Native checkpoints are inference-only. FP4 fused passes intentionally skip training modules,
  # so restore the final eval state before replaying them rather than after.
  module.eval()
  if snapshot.get("fp8_fused_mlp"):
    from .fp8.passes import apply_fused_mlp_passes

    module._fp8_fused_mlp_targets = apply_fused_mlp_passes(module)
  if snapshot.get("fp4_fused_mlp"):
    from .fp4.passes import apply_fused_mlp_passes

    module._fp4_fused_mlp_targets = apply_fused_mlp_passes(module)

  from ..caching.v2.installer import verify_dispatch_wrappers

  verify_dispatch_wrappers(module)
  return module.eval()


def _save_torchao_component(module: nn.Module, component_dir: Path) -> dict[str, Any]:
  from importlib.metadata import version

  from safetensors.torch import save_file
  from torchao.prototype.safetensors.safetensors_support import flatten_tensor_state_dict

  state = {f"{_TORCHAO_PREFIX}{key}": value for key, value in module.state_dict().items()}
  flattened, metadata = flatten_tensor_state_dict(state)
  flattened = {key: _safe_tensor(value) for key, value in flattened.items()}
  save_file(flattened, str(component_dir / "weights.safetensors"), metadata=metadata)
  return {
    "weights": "weights.safetensors",
    "torchao_version": version("torchao"),
  }


def _check_shard_shape(
  module: nn.Module,
  plan: Mapping[str, Any],
  name: str,
  tensor: torch.Tensor,
  tp_rank: int = 0,
) -> None:
  """Verify a saved local shard has the shape the recorded plan implies."""

  path, _, leaf = name.rpartition(".")
  if leaf not in ("weight", "bias"):
    return
  layer = (plan.get("layers") or {}).get(path) or next(
    (fused for fused in (plan.get("fused_projections") or ()) if fused.get("target_path") == path),
    None,
  )
  if layer is None:
    return
  raw_mode = str(layer.get("mode", "replicate"))
  mode = {"colwise": "col", "rowwise": "row"}.get(raw_mode, raw_mode)
  tp_size = max(int(plan.get("tp_size", 1)), 1)
  packed_blocks = tuple(int(v) for v in (layer.get("packed_blocks") or (1, )))

  def _local_len(full_size: int, use_packed: bool = False) -> int:
    return _geometry.packed_local_len(full_size,
                                      packed_blocks,
                                      tp_size,
                                      tp_rank,
                                      use_packed=use_packed)

  def _col_local_len(full_out: int) -> int:
    return _geometry.col_local_len(full_out, layer, tp_size, tp_rank)

  submodule = module.get_submodule(path) if path else module
  if mode == "embedding_colwise":
    full_rows = int(getattr(submodule, "num_embeddings", 0))
    full_cols = int(getattr(submodule, "embedding_dim", 0))
    expected = (full_rows, _local_len(full_cols))
  elif leaf == "weight":
    full_in = int(layer.get("full_in_features") or getattr(submodule, "in_features", 0))
    full_out = int(layer.get("full_out_features") or getattr(submodule, "out_features", 0))
    expected = (_col_local_len(full_out) if mode == "col" else full_out,
                _local_len(full_in) if mode == "row" else full_in)
  else:
    full_out = int(layer.get("full_out_features") or getattr(submodule, "out_features", 0))
    expected = (_col_local_len(full_out), ) if mode == "col" else (full_out, )
  if tuple(tensor.shape) != expected:
    raise ValueError(f"TP shard {name!r} has shape {tuple(tensor.shape)}, but the recorded plan "
                     f"({mode}-sharded, tp={tp_size}, rank={tp_rank}) expects {expected}.")


def _prepare_fused_shells(
  module: nn.Module,
  state: Mapping[str, torch.Tensor],
  plan: Mapping[str, Any],
) -> None:
  for fused in plan.get("fused_projections") or ():
    target_path = str(fused["target_path"])
    parent_path, _, child_name = target_path.rpartition(".")
    parent = module.get_submodule(parent_path) if parent_path else module
    if hasattr(parent, child_name):
      continue
    in_features = int(fused.get("full_in_features") or 0)
    out_features = int(fused.get("full_out_features") or 0)
    inferred_out = 0
    has_bias = (f"{target_path}.linear.bias" in state or f"{target_path}.bias" in state)
    for src_path in fused.get("source_paths") or ():
      src_parent_path, _, src_attr = str(src_path).rpartition(".")
      src_parent = module.get_submodule(src_parent_path) if src_parent_path else module
      src_mod = getattr(src_parent, src_attr, None)
      if isinstance(src_mod, nn.Linear):
        in_features = in_features or src_mod.in_features
        inferred_out += src_mod.out_features
      if hasattr(src_parent, src_attr):
        delattr(src_parent, src_attr)
    out_features = out_features or inferred_out
    setattr(parent, child_name, nn.Linear(in_features, out_features, bias=has_bias, device="meta"))
    flag_attr = fused.get("flag_attr")
    if flag_attr:
      setattr(parent, str(flag_attr), True)


def _assign_state_entries(
  module: nn.Module,
  state: Mapping[str, torch.Tensor],
  plan: Mapping[str, Any] | None = None,
  tp_rank: int = 0,
) -> None:
  """Assign saved tensors by name, skipping the shape check of ``load_state_dict``.

  Per-rank TP checkpoints hold local shards whose shapes differ from the float shell built from
  the component config. ``load_state_dict(assign=True)`` still validates shapes, so the entries
  are written directly into the module's parameter and buffer tables instead; the shapes are then
  checked against the recorded plan.
  """

  if plan is not None:
    _prepare_fused_shells(module, state, plan)
  tp_paths = (set((plan.get("layers") or {}).keys())
              | {str(f["target_path"])
                 for f in (plan.get("fused_projections") or ())} if plan is not None else set())

  normalized_state: dict[str, torch.Tensor] = {}
  for name, tensor in state.items():
    mapped = name
    for suffix, flat_leaf in ((".linear.weight", ".weight"), (".linear.bias", ".bias")):
      if not name.endswith(suffix):
        continue
      prefix = name[:-len(suffix)]
      if prefix in tp_paths and isinstance(module.get_submodule(prefix), nn.Linear):
        mapped = f"{prefix}{flat_leaf}"
        break
    normalized_state[mapped] = tensor

  for name, tensor in normalized_state.items():
    parent_name, _, child_name = name.rpartition(".")
    parent = module.get_submodule(parent_name) if parent_name else module
    tensor = tensor.detach()
    if plan is not None:
      _check_shard_shape(module, plan, name, tensor, tp_rank=tp_rank)
    if child_name in parent._parameters:
      parent._parameters[child_name] = (tensor if isinstance(tensor, nn.Parameter) else
                                        nn.Parameter(tensor, requires_grad=False))
    elif child_name in parent._buffers:
      parent._buffers[child_name] = tensor
    else:
      raise ValueError(f"Checkpoint entry {name!r} does not match a parameter or buffer.")
  missing = set(module.state_dict()) - set(normalized_state)
  if missing:
    raise ValueError(f"TP shard checkpoint is missing tensors: {sorted(missing)[:8]}")


def _load_torchao_component(
  module: nn.Module,
  component_dir: Path,
  manifest: Mapping[str, Any],
  device: torch.device,
  assign_local: bool = False,
  tp_rank: int = 0,
) -> nn.Module:
  from importlib.metadata import version

  from safetensors import safe_open
  from torchao.prototype.safetensors.safetensors_support import unflatten_tensor_state_dict
  from torchao.prototype.safetensors.safetensors_utils import ALLOWED_CLASSES
  from torchao.quantization import PerBlock

  saved_version = manifest.get("torchao_version")
  current_version = version("torchao")
  if saved_version is not None and saved_version != current_version:
    logger.warning(
      "Loading TorchAO checkpoint written by %s with installed TorchAO %s; "
      "verify the tensor-subclass layout if loading fails.", saved_version, current_version)
  # TorchAO 0.18 can serialize PerBlock but omits it from the deserializer allowlist.
  ALLOWED_CLASSES.setdefault("PerBlock", PerBlock)
  weights_path = component_dir / str(manifest["weights"])
  with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
    metadata = handle.metadata() or {}
    state = {key: handle.get_tensor(key) for key in handle.keys()}
  restored, leftover = unflatten_tensor_state_dict(state, metadata)
  if leftover:
    raise ValueError(f"TorchAO checkpoint has unprocessed tensors: {sorted(leftover)[:8]}")
  if any(not key.startswith(_TORCHAO_PREFIX) for key in restored):
    raise ValueError("TorchAO checkpoint contains a tensor outside the cache-dit namespace.")
  restored = {key[len(_TORCHAO_PREFIX):]: value for key, value in restored.items()}
  if assign_local:
    plan = manifest.get("tp_plan")
    if plan is None:
      raise ValueError("Per-rank TP component manifest has no tp_plan, so its local shard shapes "
                       "cannot be validated. Re-convert the checkpoint.")
    _assign_state_entries(module, restored, plan, tp_rank=tp_rank)
  else:
    module.load_state_dict(restored, assign=True, strict=True)
  module._is_quantized = True
  module._quantize_config = _restore_config(manifest["quantize_config"])
  module._quantize_type = manifest["quant_type"]
  module._exclude_layers = list(manifest["quantize_config"].get("exclude_layers") or [])
  return module.eval()


def _save_svdq_component(
  module: nn.Module,
  component_dir: Path,
  config: QuantizeConfig,
) -> dict[str, Any]:
  from safetensors.torch import save_file
  from .svdquant.deferred import assert_no_pending_few_shot

  assert_no_pending_few_shot(module)
  if config.serialize_to is None:
    raise ValueError(
      "SVDQ serialization requires serialize_to to point at the component directory.")
  checkpoint = Path(config.serialize_to)
  if checkpoint.parent.resolve() != component_dir.resolve():
    raise ValueError("SVDQ serialize_to must point inside the component checkpoint directory.")
  if not checkpoint.is_file():
    raise FileNotFoundError(f"SVDQ checkpoint not found: {checkpoint}")

  layers = list(getattr(module, "_svdq_quantized_layers", ()))
  if not layers:
    raise ValueError("SVDQ module has no serialized quantized layer metadata.")
  prefixes = tuple(f"{name}." for name in layers if name)
  base_state = {
    key: _safe_tensor(value)
    for key, value in module.state_dict().items()
    if "" not in layers and not any(key.startswith(prefix) for prefix in prefixes)
  }
  base_weights = None
  if base_state:
    save_file(base_state, str(component_dir / "base.safetensors"))
    base_weights = "base.safetensors"
  return {
    "checkpoint": checkpoint.name,
    "base_weights": base_weights,
    "quantized_layers": layers,
  }


def _streaming_svdq_plan_layer(
  tp_plan: Mapping[str, Any],
  layer: str,
  shard_mode: str,
) -> Mapping[str, Any]:
  """Return the recorded TP plan entry of one streaming SVDQ layer.

  Conversion records the linears a TP planner shards and leaves every other linear out of
  ``tp_plan["layers"]``: those layers are replicated, so the checkpoint stores their full widths
  and the loader keeps them at full width. A layer the checkpoint recorded as sharded must have a
  plan entry, otherwise the plan and the stored shard geometry disagree.

  :param tp_plan: Recorded TP plan of the component.
  :param layer: Full module path of the SVDQ layer.
  :param shard_mode: Normalized shard mode recorded in the layer entry.
  :returns: The plan entry of the layer, or a synthetic ``replicate`` entry.
  :raises ValueError: If a sharded layer has no plan entry.
  :raises NotImplementedError: If the plan entry packs multiple projections.
  """

  spec = (tp_plan.get("layers") or {}).get(layer)
  if spec is None:
    if shard_mode != "replicate":
      raise ValueError(f"Streaming SVDQ checkpoint records {layer!r} as {shard_mode!r} but its "
                       "tp_plan has no entry for it.")
    return {"mode": "replicate"}
  if len(_geometry.layer_packed_blocks(spec)) > 1:
    raise NotImplementedError("Streaming SVDQ checkpoints do not support packed_blocks "
                              f"{spec.get('packed_blocks')!r} at {layer!r}.")
  plan_mode = _geometry.normalize_shard_mode(spec.get("mode"))
  if plan_mode != shard_mode:
    raise ValueError(f"Streaming SVDQ layer {layer!r} records shard mode {shard_mode!r} but its "
                     f"tp_plan entry records {spec.get('mode')!r}.")
  return spec


def _streaming_svdq_local_shape(
  *,
  layer: str,
  entry: Mapping[str, Any],
  tp_plan: Mapping[str, Any] | None,
  tp_size: int,
  tp_rank: int,
  tp_mode: str,
) -> tuple[int, int]:
  """Return the verified local ``(in_features, out_features)`` of one SVDQ layer."""

  local_in = int(entry["local_in_features"])
  local_out = int(entry["local_out_features"])
  if "shard_mode" not in entry:
    raise ValueError(f"Streaming SVDQ layer {layer!r} records no shard mode, so its local geometry "
                     "cannot be verified against the tp_plan.")
  shard_mode = _geometry.normalize_shard_mode(entry.get("shard_mode"))
  if tp_mode != "native":
    if shard_mode != "replicate":
      raise ValueError(f"Streaming SVDQ checkpoint records {layer!r} as {shard_mode!r} but the "
                       "component was converted without TP.")
    return local_in, local_out
  if tp_plan is None:
    raise ValueError(f"Streaming SVDQ TP checkpoint requires a recorded tp_plan at {layer!r}.")
  spec = _streaming_svdq_plan_layer(tp_plan, layer, shard_mode)
  full_in = int(spec.get("full_in_features") or local_in)
  full_out = int(spec.get("full_out_features") or local_out)
  expected_in, expected_out = _geometry.local_linear_shape(
    str(spec.get("mode", "replicate")),
    spec,
    tp_size,
    tp_rank,
    full_in=full_in,
    full_out=full_out,
  )
  if (expected_in, expected_out) != (local_in, local_out):
    raise ValueError(f"Streaming SVDQ layer {layer!r} records local shape "
                     f"{(local_in, local_out)} but the tp_plan implies "
                     f"{(expected_in, expected_out)}.")
  return local_in, local_out


def _validate_streaming_svdq_entry(
  *,
  layer: str,
  entry: Mapping[str, Any],
  block: Mapping[str, Any],
  svdq_kwargs: Mapping[str, Any],
  torch_dtype: torch.dtype,
  tp_plan: Mapping[str, Any] | None,
  tp_size: int,
  tp_rank: int,
  tp_mode: str,
) -> tuple[int, int]:
  """Validate one SVDQ layer record against the family's meta runtime layout.

  :returns: The verified local ``(in_features, out_features)`` of the layer.
  :raises ValueError: If the record disagrees with the family's meta ``state_dict()`` layout or
    with the family provenance the loader would otherwise silently recompute.
  """

  from .streaming.svdq import (
    build_svdq_meta_module,
    svdq_buffer_specs,
    svdq_packed_a4_selection,
    svdq_packed_layout_id,
    svdq_padded_features,
    svdq_quant_type_details,
    svdq_serialize_prefix,
    svdq_weight_bits,
  )

  missing_fields = [field for field in _STREAMING_SVDQ_ENTRY_FIELDS if field not in entry]
  if missing_fields:
    raise ValueError(f"Streaming SVDQ layer {layer!r} record is missing required field(s) "
                     f"{sorted(missing_fields)}.")
  recorded_kwargs = entry.get("resolved_svdq_kwargs")
  if not isinstance(recorded_kwargs, Mapping):
    raise ValueError(f"Streaming SVDQ layer {layer!r} records no resolved_svdq_kwargs mapping.")
  component_kwargs = block.get("resolved_svdq_kwargs")
  if not isinstance(component_kwargs, Mapping) or dict(recorded_kwargs) != dict(component_kwargs):
    raise ValueError(f"Streaming SVDQ layer {layer!r} records resolved_svdq_kwargs "
                     f"{sorted(recorded_kwargs.items())}, which differ from the component's "
                     f"{sorted((component_kwargs or {}).items())}.")
  precision = str(entry.get("precision") or "")
  canonical = str(entry.get("canonical_precision") or "")
  if canonical != str(block.get("canonical_precision") or ""):
    raise ValueError(f"Streaming SVDQ layer {layer!r} records canonical_precision {canonical!r} "
                     f"but the component records {block.get('canonical_precision')!r}.")
  expected_prefix = svdq_serialize_prefix(layer)
  if str(entry.get("serialize_prefix") or "") != expected_prefix:
    raise ValueError(f"Streaming SVDQ layer {layer!r} records serialize_prefix "
                     f"{entry.get('serialize_prefix')!r}, expected {expected_prefix!r}.")
  details = svdq_quant_type_details(str(entry.get("quant_type") or ""))
  if details["precision"] != precision or details["canonical_precision"] != canonical:
    raise ValueError(f"Streaming SVDQ layer {layer!r} quant_type {entry.get('quant_type')!r} does "
                     "not match its recorded precision.")
  if int(entry.get("rank", -1)) != int(details["rank"]):
    raise ValueError(f"Streaming SVDQ layer {layer!r} records rank {entry.get('rank')!r} but its "
                     f"quant_type {entry.get('quant_type')!r} implies rank {details['rank']}.")
  if int(entry.get("weight_bits", -1)) != svdq_weight_bits(canonical):
    raise ValueError(f"Streaming SVDQ layer {layer!r} records weight_bits "
                     f"{entry.get('weight_bits')!r} but the {canonical} family stores "
                     f"{svdq_weight_bits(canonical)} bits.")
  expected_layout = svdq_packed_layout_id(canonical)
  if str(entry.get("packed_layout_id") or "") != expected_layout:
    raise ValueError(f"Streaming SVDQ layer {layer!r} records packed_layout_id "
                     f"{entry.get('packed_layout_id')!r}, expected {expected_layout!r}.")
  # The packed stage/group selection changes the stored tensor layout, so a recorded value the
  # loader would replace with the component's kwargs has to fail here instead of loading silently.
  packed_stages, packed_inner_group = svdq_packed_a4_selection(canonical, svdq_kwargs)
  if entry.get("packed_a4_stages") != packed_stages:
    raise ValueError(f"Streaming SVDQ layer {layer!r} records packed_a4_stages "
                     f"{entry.get('packed_a4_stages')!r}, expected {packed_stages!r}.")
  if entry.get("packed_a4_inner_group") != packed_inner_group:
    raise ValueError(f"Streaming SVDQ layer {layer!r} records packed_a4_inner_group "
                     f"{entry.get('packed_a4_inner_group')!r}, expected {packed_inner_group!r}.")
  local_in, local_out = _streaming_svdq_local_shape(
    layer=layer,
    entry=entry,
    tp_plan=tp_plan,
    tp_size=tp_size,
    tp_rank=tp_rank,
    tp_mode=tp_mode,
  )
  expected_source_bias = local_out if bool(entry["has_bias"]) else 0
  if int(entry.get("source_bias_features", -1)) != expected_source_bias:
    raise ValueError(f"Streaming SVDQ layer {layer!r} records source_bias_features "
                     f"{entry.get('source_bias_features')!r}, expected {expected_source_bias}.")
  meta = build_svdq_meta_module(
    precision=precision,
    in_features=local_in,
    out_features=local_out,
    rank=int(entry["rank"]),
    bias=bool(entry["has_bias"]),
    torch_dtype=torch_dtype,
    svdq_kwargs=svdq_kwargs,
  )
  expected_buffers = svdq_buffer_specs(meta)
  recorded_buffers = entry.get("buffers")
  if not isinstance(recorded_buffers, Mapping) or set(recorded_buffers) != set(expected_buffers):
    raise ValueError(f"Streaming SVDQ layer {layer!r} buffer set does not match the {canonical} "
                     f"runtime layout: recorded {sorted(recorded_buffers or ())}, expected "
                     f"{sorted(expected_buffers)}.")
  for name, spec in expected_buffers.items():
    recorded = recorded_buffers[name]
    if (list(spec["shape"]) != [int(dim) for dim in recorded.get("shape") or ()]
        or str(spec["dtype"]) != str(recorded.get("dtype"))
        or spec["kind"] != recorded.get("kind")):
      raise ValueError(f"Streaming SVDQ layer {layer!r} buffer {name!r} records {recorded}, "
                       f"expected {spec}.")
  padded = svdq_padded_features(meta)
  recorded_padded = (int(entry["padded_in_features"]), int(entry["padded_out_features"]))
  if padded != recorded_padded:
    raise ValueError(f"Streaming SVDQ layer {layer!r} records padded widths {recorded_padded}, "
                     f"expected {padded}.")
  return local_in, local_out


class _StreamingShardFiles:
  """Open streaming shards one at a time and read single tensors through ``get_slice``."""

  def __init__(self, component_dir: Path, key_to_file: Mapping[str, str]) -> None:
    self.component_dir = Path(component_dir)
    self._key_to_file = dict(key_to_file)
    self._file_name: str | None = None
    self._context: Any | None = None
    self._handle: Any | None = None

  def _open(self, file_name: str) -> Any:
    if self._file_name == file_name and self._handle is not None:
      return self._handle
    from safetensors import safe_open

    self.close()
    context = safe_open(str(self.component_dir / file_name), framework="pt", device="cpu")
    self._context = context
    self._handle = context.__enter__()
    self._file_name = file_name
    return self._handle

  def close(self) -> None:
    if self._context is not None:
      try:
        self._context.__exit__(None, None, None)
      finally:
        self._context = None
        self._handle = None
        self._file_name = None

  def read(self, key: str, expected_sha256: str) -> torch.Tensor:
    """Read and hash one stored tensor.

    :param key: Streaming index key.
    :param expected_sha256: Digest recorded in the streaming index.
    :returns: The verified tensor.
    """

    from .streaming.writer import verify_streaming_tensor_sha256

    handle = self._open(self._key_to_file[key])
    return verify_streaming_tensor_sha256(
      handle,
      key,
      expected_sha256,
      context=f"Streaming weight file {self._file_name} tensor",
    )


def _validate_streaming_svdq_block(block: Mapping[str, Any], component_dir: Path) -> None:
  """Validate the component-wide provenance of a streaming SVDQ manifest block.

  :param block: ``manifest["svdq"]`` of the component.
  :param component_dir: Component checkpoint directory used in error messages.
  :raises ValueError: If the recorded quant type, aliases or span digests are inconsistent.
  """

  from .streaming.svdq import SVDQ_PRECISION_ALIASES, svdq_quant_type_details
  details = svdq_quant_type_details(str(block.get("quant_type") or ""))
  for key in ("canonical_quant_type", "canonical_precision"):
    if str(block.get(key) or "") != str(details[key]):
      raise ValueError(f"Streaming SVDQ manifest at {component_dir} records {key} "
                       f"{block.get(key)!r}, but its quant_type {block.get('quant_type')!r} "
                       f"implies {details[key]!r}.")
  aliases = block.get("precision_aliases")
  if not isinstance(aliases, Mapping):
    raise ValueError(f"Streaming SVDQ manifest at {component_dir} records no precision_aliases "
                     "mapping.")
  for alias, precision in aliases.items():
    if SVDQ_PRECISION_ALIASES.get(str(alias)) != str(precision):
      raise ValueError(f"Streaming SVDQ manifest at {component_dir} records the unknown precision "
                       f"alias {alias!r} -> {precision!r}.")
  for key in ("colwise_spans_sha256", "sidecar_sha256"):
    digest = block.get(key)
    if digest is not None and (not isinstance(digest, str) or len(digest) != 64
                               or any(char not in "0123456789abcdef" for char in digest)):
      raise ValueError(f"Streaming SVDQ manifest at {component_dir} records an invalid "
                       f"{key} {digest!r}.")
  if not details["is_dq"] and block.get("sidecar_sha256") is None:
    raise ValueError(f"Streaming SVDQ manifest at {component_dir} records a PTQ quant_type "
                     f"{block.get('quant_type')!r} without a sidecar_sha256 digest; a streamed "
                     "PTQ checkpoint has to bind the calibration sidecar it consumed.")


_STREAMING_SVDQ_RUNTIME_OVERRIDE_KEYS = frozenset({"runtime_kernel", "lora_layout"})
# Entry fields the validator reads directly: a manifest that dropped one reports it by name
# instead of surfacing a bare ``KeyError`` from the middle of the layout checks.
_STREAMING_SVDQ_ENTRY_FIELDS = (
  "buffers",
  "has_bias",
  "local_in_features",
  "local_out_features",
  "padded_in_features",
  "padded_out_features",
)


def _validate_streaming_svdq_overrides(svdq_overrides: Mapping[str, Any] | None) -> None:
  """Reject streaming SVDQ load overrides that are not runtime dispatch choices.

  :param svdq_overrides: Runtime-only overrides requested by the caller.
  :raises ValueError: If any override key would change the stored tensors.
  """

  unsupported_keys = sorted(set(svdq_overrides or ()) - _STREAMING_SVDQ_RUNTIME_OVERRIDE_KEYS)
  if unsupported_keys:
    raise ValueError("Streaming SVDQ loading only accepts runtime-only overrides "
                     f"{sorted(_STREAMING_SVDQ_RUNTIME_OVERRIDE_KEYS)}; got {unsupported_keys}.")


def _streaming_svdq_runtime_kwargs(
  block: Mapping[str, Any],
  restored_config: QuantizeConfig,
  svdq_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Merge the serialized SVDQ kwargs with the runtime-only override request.

  Mirrors :func:`~cache_dit.quantization.svdquant.ptq.load_svdq`: the serialized kwargs are the
  base, and only the runtime dispatch choices (`runtime_kernel`, `lora_layout`) can be overridden
  because every other kwarg changes the stored tensors. The merged dictionary is re-validated with
  the same cross-checks a freshly built config clears, and with the streaming support predicate so
  a manifest whose recorded kwargs no streaming conversion could produce fails closed.

  :param block: ``manifest["svdq"]`` of the component.
  :param restored_config: Restored config snapshot carrying the requested overrides.
  :param svdq_overrides: Runtime-only overrides requested by the caller; every key must be one of
    the runtime dispatch choices.
  :returns: The resolved SVDQ kwargs the layer modules must be built with.
  :raises ValueError: If the overrides are inconsistent with the serialized kwargs.
  """

  from .streaming.svdq import svdq_quant_type_details
  from .streaming.support import svdq_streaming_kwargs_reason
  from .svdquant.ptq import _validate_svdq_runtime_kwargs

  _validate_streaming_svdq_overrides(svdq_overrides)
  requested = restored_config.get_svdq_kwargs()
  svdq_kwargs = dict(block.get("resolved_svdq_kwargs") or requested)
  for runtime_key in ("runtime_kernel", "lora_layout"):
    requested_value = requested.get(runtime_key)
    if requested_value is None:
      continue
    serialized_value = svdq_kwargs.get(runtime_key)
    if serialized_value != requested_value:
      logger.info("Overriding the serialized SVDQ %s=%r with the requested %r.", runtime_key,
                  serialized_value, requested_value)
    svdq_kwargs[runtime_key] = requested_value
  rank = int(svdq_quant_type_details(str(block.get("quant_type") or ""))["rank"])
  _validate_svdq_runtime_kwargs(svdq_kwargs, rank)
  reason = svdq_streaming_kwargs_reason(svdq_kwargs, recorded=True)
  if reason:
    raise ValueError("Streaming SVDQ manifest records resolved_svdq_kwargs that cannot stream: "
                     f"{reason}")
  return svdq_kwargs


def _load_streaming_svdq_component(
  module: nn.Module,
  component_dir: Path,
  manifest: Mapping[str, Any],
  device: torch.device,
  *,
  svdq_overrides: Mapping[str, Any] | None = None,
  assign_local: bool = False,
  tp_rank: int = 0,
) -> nn.Module:
  """Load a bounded-memory streaming SVDQ component without densifying any layer.

  Streaming SVDQ checkpoints already hold the quantized tensor set, so loading never reads a
  monolithic checkpoint, never densifies and never re-quantizes. Every tensor streams through
  ``safe_open.get_slice``, is hashed against the streaming index, and is assigned into the exact
  runtime class the family would have produced online.

  The manifest, layout and index preflight runs before the shell is touched. Per-tensor shape and
  SHA-256 verification happens while each tensor streams, which is the bounded-memory trade-off
  the native streaming loader makes as well: a late mismatch can therefore raise after earlier
  layers were already replaced.

  :param module: Config-built float shell with global dimensions.
  :param component_dir: Component checkpoint directory holding the streaming artifacts.
  :param manifest: Parsed ``component_manifest.json``.
  :param device: Device the runtime modules are materialized on.
  :param svdq_overrides: Optional runtime-only SVDQ keyword overrides.
  :param assign_local: Whether this rank loads its own baked per-rank shard.
  :param tp_rank: Rank whose shard is loading.
  :returns: The quantized component with local SVDQ runtime modules installed.
  :raises ValueError: If the manifest, the streaming index or the stored tensors disagree with
    the family layout.
  """

  from .streaming.journal import _validate_streaming_spec_metadata
  from .streaming.svdq import SVDQ_STREAMING_FORMAT_VERSION, svdq_serialize_prefix
  from .svdquant.ptq import (
    _apply_identity_smooth_flag,
    _attach_quantization_metadata,
    _build_local_svdq_module,
    _get_named_submodule,
    _get_parent_and_child,
    _svdq_local_linear_type,
  )
  from ..distributed.context_parallel.hooks import HookRegistry
  from ..distributed.tensor_parallel.layers import TensorParallelLinear
  _validate_streaming_svdq_overrides(svdq_overrides)
  block = manifest.get("svdq")
  if not isinstance(block, Mapping):
    raise ValueError(f"Streaming SVDQ manifest at {component_dir} has no svdq block.")
  if block.get("format_version") != SVDQ_STREAMING_FORMAT_VERSION:
    raise ValueError(f"Unsupported streaming SVDQ format_version at {component_dir}: "
                     f"{block.get('format_version')!r}.")
  _validate_streaming_svdq_block(block, component_dir)
  layers = block.get("layers")
  if not isinstance(layers, Mapping) or not layers:
    raise ValueError(f"Streaming SVDQ manifest at {component_dir} has no svdq layers.")
  quantized_layers = manifest.get("quantized_layers")
  # Layer payloads are looked up by key below (`layers.items()`), and on-disk JSON is dumped with
  # sort_keys=True which sorts `svdq.layers` keys independently of any list. Validate that the list
  # names exactly one entry per svdq layer (count + set equality reject omissions and duplicates)
  # instead of requiring list order to equal dict key order. Also accepts older manifests whose
  # quantized_layers list kept model traversal order.
  if (not isinstance(quantized_layers, list) or len(quantized_layers) != len(layers)
      or {str(name)
          for name in quantized_layers} != set(layers)):
    raise ValueError(f"Streaming SVDQ manifest at {component_dir} records quantized_layers that "
                     "do not match the svdq layer set.")
  restored_config = _restore_config(
    manifest["quantize_config"],
    svdq_overrides=svdq_overrides,
    svdq_inference_load=_is_svdq_ptq_quant_type(
      str((manifest["quantize_config"] or {}).get("quant_type") or block.get("quant_type") or "")),
  )
  quant_type = str(block.get("quant_type") or "")
  if canonical_svdq_quant_type(str(
      restored_config.quant_type)) != canonical_svdq_quant_type(quant_type):
    raise ValueError(f"Streaming SVDQ manifest at {component_dir} records quant_type "
                     f"{quant_type!r} but its config snapshot records "
                     f"{restored_config.quant_type!r}.")
  svdq_kwargs = _streaming_svdq_runtime_kwargs(block, restored_config, svdq_overrides)
  if not (restored_config.is_svdq_dq() or restored_config.is_svdq_ptq()):
    raise ValueError("Streaming SVDQ checkpoints capture dynamic quantization (_dq) or "
                     "calibration-sidecar post-training quantization only; "
                     f"{quant_type!r} is neither.")

  tp_mode = str(block.get("tp_mode") or "none")
  tp_size = int(block.get("tp_size", 1) or 1)
  if tp_mode not in ("none", "native"):
    raise ValueError(f"Unsupported streaming SVDQ tp_mode {tp_mode!r} at {component_dir}.")
  tp_plan = manifest.get("tp_plan")
  if tp_mode == "none":
    if tp_size != 1 or assign_local:
      raise ValueError(f"Streaming SVDQ checkpoint at {component_dir} was converted without TP; "
                       "load it without a TP degree.")
    tp_plan = None
  else:
    if not assign_local:
      raise ValueError(f"Streaming SVDQ checkpoint at {component_dir} holds per-rank TP shards; "
                       "load it with the matching TP degree and rank.")
    if not 0 <= int(tp_rank) < tp_size:
      raise ValueError(f"tp_rank {tp_rank} is outside [0, {tp_size}).")
    if not isinstance(tp_plan, Mapping):
      raise ValueError(f"Streaming SVDQ checkpoint at {component_dir} is missing its tp_plan.")
    if int(tp_plan.get("tp_size", 1) or 1) != tp_size:
      raise ValueError(f"Streaming SVDQ tp_plan records tp={tp_plan.get('tp_size')} but the "
                       f"checkpoint records tp={tp_size}.")

  torch_dtype = torch.bfloat16
  local_shapes: dict[str, tuple[int, int]] = {}
  for layer, entry in layers.items():
    if not isinstance(entry, Mapping):
      raise ValueError(f"Invalid streaming SVDQ layer record at {layer!r}.")
    local_shapes[layer] = _validate_streaming_svdq_entry(
      layer=layer,
      entry=entry,
      block=block,
      svdq_kwargs=svdq_kwargs,
      torch_dtype=torch_dtype,
      tp_plan=tp_plan,
      tp_size=tp_size,
      tp_rank=int(tp_rank),
      tp_mode=tp_mode,
    )
  for layer in layers:
    target = module if layer == "" else _get_named_submodule(module, layer)
    if isinstance(target, TensorParallelLinear):
      raise ValueError(
        "Streaming SVDQ checkpoints load into a float shell before apply_tp_plan; got a "
        f"tensor-parallel wrapper at {layer!r}. Load into the compact shell and let "
        "apply_tp_plan wrap the local shards.")

  index = _validate_streaming_spec_metadata(manifest, component_dir)
  key_map = _tp_saved_key_mapping(module, tp_plan)
  svdq_keys: dict[str, tuple[str, str]] = {}
  for layer, entry in layers.items():
    prefix = svdq_serialize_prefix(layer)
    for buffer_name in entry["buffers"]:
      svdq_keys[f"{prefix}.{buffer_name}"] = (layer, buffer_name)
  consumed_shell_keys: set[str] = set()
  for layer in layers:
    prefix = svdq_serialize_prefix(layer)
    consumed_shell_keys.update({f"{prefix}.weight", f"{prefix}.bias"})
  base_keys = set(module.state_dict()) - consumed_shell_keys
  index_keys = set(index["tensors"])
  index_base_keys = {key: key_map.get(key, key) for key in index_keys - set(svdq_keys)}
  expected_keys = set(svdq_keys) | set(index_base_keys)
  missing = expected_keys - index_keys
  unexpected = index_keys - expected_keys
  if missing or unexpected:
    raise ValueError(f"Streaming SVDQ checkpoint at {component_dir} does not match the manifest: "
                     f"missing={sorted(missing)[:8]}, unexpected={sorted(unexpected)[:8]}")
  if set(index_base_keys.values()) != base_keys:
    raise ValueError(
      f"Streaming SVDQ checkpoint at {component_dir} base tensors do not match the "
      f"component shell: missing={sorted(base_keys - set(index_base_keys.values()))[:8]}"
      f", unexpected={sorted(set(index_base_keys.values()) - base_keys)[:8]}")
  key_to_file = {
    key: file_entry["name"]
    for file_entry in index["files"]
    for key in file_entry["keys"]
  }
  reader = _StreamingShardFiles(component_dir, key_to_file)
  hashed: set[str] = set()
  loaded_layers: list[str] = []

  try:
    for layer, entry in layers.items():
      target_module = module if layer == "" else _get_named_submodule(module, layer)
      payload: dict[str, torch.Tensor] = {}
      for buffer_name in entry["buffers"]:
        index_key = f"{entry['serialize_prefix']}.{buffer_name}"
        tensor = reader.read(index_key, index["tensors"][index_key]["sha256"])
        hashed.add(index_key)
        spec = entry["buffers"][buffer_name]
        if (list(int(dim) for dim in tensor.shape) != [int(dim) for dim in spec["shape"]]
            or str(tensor.dtype) != str(spec["dtype"])):
          raise ValueError(f"Streaming SVDQ tensor {index_key!r} has "
                           f"{tuple(tensor.shape)}/{tensor.dtype}, expected "
                           f"{spec['shape']}/{spec['dtype']}.")
        payload[buffer_name] = tensor
        del tensor
      local_in, local_out = local_shapes[layer]
      quantized_module = _build_local_svdq_module(
        linear_type=_svdq_local_linear_type(str(entry["precision"])),
        precision=str(entry["precision"]),
        in_features=local_in,
        out_features=local_out,
        rank=int(entry["rank"]),
        bias=bool(entry["has_bias"]),
        torch_dtype=torch_dtype,
        device=device,
        svdq_kwargs=svdq_kwargs,
      )
      quantized_module.load_state_dict(payload, strict=True)
      del payload
      _apply_identity_smooth_flag(quantized_module, svdq_kwargs, str(entry["precision"]))
      HookRegistry.transfer_hooks(target_module, quantized_module)
      if layer == "":
        module = quantized_module
      else:
        parent, child_name = _get_parent_and_child(module, layer)
        setattr(parent, child_name, quantized_module)
      loaded_layers.append(layer)
      del quantized_module
    module = _replace_tp_bf16_shells(module, layers, tp_plan, int(tp_rank))
    target_state = module.state_dict()
    for index_key in sorted(index_base_keys):
      tensor = reader.read(index_key, index["tensors"][index_key]["sha256"])
      hashed.add(index_key)
      mapped = index_base_keys[index_key]
      target = target_state.get(mapped)
      if target is None:
        raise ValueError(f"Streaming SVDQ base tensor {index_key!r} maps to unknown shell tensor "
                         f"{mapped!r}.")
      if tuple(target.shape) != tuple(tensor.shape):
        raise ValueError(f"Streaming SVDQ base tensor {index_key!r} has shape "
                         f"{tuple(tensor.shape)}, expected {tuple(target.shape)}.")
      _assign_base_tensor(module, mapped, tensor)
      del tensor
    if hashed != index_keys:
      raise ValueError("Streaming SVDQ load did not hash every indexed tensor: "
                       f"missing={sorted(index_keys - hashed)[:8]}")
  finally:
    reader.close()
  svdq_targets = {
    f"{layer}.{buffer_name}" if layer else buffer_name
    for layer in layers
    for buffer_name in layers[layer]["buffers"]
  }
  uncovered = set(target_state) - svdq_targets - base_keys
  if uncovered:
    raise ValueError("Streaming SVDQ base tensors do not cover the component: "
                     f"missing={sorted(uncovered)[:8]}")
  _attach_quantization_metadata(
    module,
    quant_type=quant_type,
    quantized_layer_names=loaded_layers,
    exclude_layers=list(manifest["quantize_config"].get("exclude_layers") or []),
    svdq_kwargs=svdq_kwargs,
    checkpoint_path=None,
    quantize_config=restored_config,
  )
  # Streaming provenance of the loaded component: which per-rank shard this module holds and the
  # shared colwise span digest the conversion recorded for it.
  module._svdq_streaming = {
    "tp_mode": tp_mode,
    "tp_size": tp_size,
    "tp_rank": int(tp_rank),
    "colwise_spans_sha256": block.get("colwise_spans_sha256"),
  }
  return module.eval()


def _assign_base_tensor(module: nn.Module, key: str, tensor: torch.Tensor) -> None:
  """Assign one streamed base tensor into the shell, replacing a parameter or buffer."""

  parent_name, _, child_name = key.rpartition(".")
  parent = module.get_submodule(parent_name) if parent_name else module
  tensor = tensor.detach()
  if child_name in parent._parameters:
    parent._parameters[child_name] = nn.Parameter(tensor, requires_grad=False)
  elif child_name in parent._buffers:
    parent._buffers[child_name] = tensor
  else:
    raise ValueError(f"Streaming SVDQ base entry {key!r} matches no parameter or buffer.")


def _load_svdq_component(
  module: nn.Module,
  component_dir: Path,
  manifest: Mapping[str, Any],
  svdq_overrides: Mapping[str, Any] | None,
  device: torch.device,
  *,
  assign_local: bool = False,
  tp_rank: int = 0,
) -> nn.Module:
  from safetensors.torch import load_file
  from .svdquant.ptq import load_svdq

  if manifest.get("streaming") is not None:
    return _load_streaming_svdq_component(module,
                                          component_dir,
                                          manifest,
                                          device,
                                          svdq_overrides=svdq_overrides,
                                          assign_local=assign_local,
                                          tp_rank=tp_rank)

  checkpoint = component_dir / str(manifest["checkpoint"])
  config_snapshot = manifest["quantize_config"]
  config = _restore_config(
    config_snapshot,
    serialize_to=str(checkpoint),
    svdq_overrides=svdq_overrides,
    svdq_inference_load=_is_svdq_ptq_quant_type(
      str(manifest.get("quant_type") or (config_snapshot or {}).get("quant_type") or "")),
  )
  module = load_svdq(module,
                     config,
                     device=device,
                     assign_local=assign_local,
                     tp_plan=manifest.get("tp_plan"),
                     tp_rank=tp_rank)

  base_weights = manifest.get("base_weights")
  if base_weights:
    state = load_file(str(component_dir / str(base_weights)), device="cpu")
    incompatible = module.load_state_dict(state, assign=True, strict=False)
    layers = [str(name) for name in manifest.get("quantized_layers", [])]
    missing = [
      key for key in incompatible.missing_keys
      if not any(key == name or key.startswith(f"{name}.") for name in layers)
    ]
    if missing or incompatible.unexpected_keys:
      raise ValueError("SVDQ base weights do not match the quantized module: "
                       f"missing={missing[:8]}, unexpected={incompatible.unexpected_keys[:8]}")
  return module.eval()


_TP_SHARD_SAVE_ERROR = (
  "save_quantized_component refuses to write TP-sharded local slices without an explicit TP plan; "
  "saving rank-local shard tensors silently produces broken checkpoints. Use baked TP export "
  "(cache-dit-convert --parallel-config tp=N) or pass tp_plan explicitly for a per-rank shard.")


def save_quantized_component(
  module: nn.Module,
  component_dir: str | os.PathLike[str],
  component_name: str,
  config: QuantizeConfig,
  tp_plan: Mapping[str, Any] | None = None,
  *,
  allow_tp_shards: bool = False,
) -> Path:
  """Serialize one quantized pipeline component and its manifest.

  :param module: Quantized component.
  :param component_dir: Directory receiving the component checkpoint.
  :param component_name: Pipeline component name, such as ``transformer``.
  :param config: Quantization config used to produce the component.
  :param tp_plan: Plan recorded while the component was sharded, for planner-free loading.
  :param allow_tp_shards: Explicitly allow serializing TP-local shard tensors (used by baked TP
    pipeline export together with ``sharded_components``).
  :returns: Path to the component manifest.
  """

  if tp_plan is None and not allow_tp_shards:
    from .shard import has_tp_sharded_weights

    if has_tp_sharded_weights(module):
      raise ValueError(_TP_SHARD_SAVE_ERROR)
  from .svdquant.deferred import assert_no_pending_few_shot

  assert_no_pending_few_shot(module)
  component_dir = Path(component_dir)
  component_dir.mkdir(parents=True, exist_ok=True)
  kind = _serialization_kind(config)
  snapshot_config = config
  if getattr(module, "_auto_precision_plan", None) is not None:
    snapshot_config = getattr(module, "_quantize_config", None)
    if not isinstance(snapshot_config, QuantizeConfig):
      raise ValueError("Auto-precision component is missing its effective quantization config.")
    if (snapshot_config.backend != config.backend
        or snapshot_config.quant_type != config.quant_type):
      raise ValueError("Auto-precision component config does not match its effective base type.")
  manifest = {
    "format": _COMPONENT_FORMAT,
    "version": _MANIFEST_VERSION,
    "component": component_name,
    "backend": config.backend.value,
    "quant_type": config.quant_type,
    "serialization": kind,
    "class": _class_ref(type(module)),
    "quantize_config": _config_snapshot(snapshot_config),
  }
  if tp_plan is not None:
    manifest["tp_plan"] = tp_plan
  if kind == "torchao":
    manifest.update(_save_torchao_component(module, component_dir))
  elif kind in {"native_fp8", "native_fp4", "native_fp6"}:
    manifest.update(_save_native_component(module, component_dir, _native_layer_map(module)))
  else:
    manifest.update(_save_svdq_component(module, component_dir, config))
  if getattr(module, "_auto_precision_plan", None) is not None:
    if kind not in {"native_fp8", "native_fp4"}:
      raise ValueError(f"Auto-precision plans cannot be serialized with {kind!r} components.")
    manifest["auto_precision"] = copy.deepcopy(module._auto_precision_plan)
    _validate_auto_precision_native_layers(manifest)
  excluded = set()
  if kind in {"native_fp8", "native_fp4", "native_fp6"}:
    for name, layer in manifest["native_layers"].items():
      prefixes = [name]
      if layer.get("tp_mode"):
        prefixes.append(f"{name}.linear" if name else "linear")
      for prefix in prefixes:
        excluded.update(f"{prefix}.{buffer}" if prefix else buffer
                        for buffer in _native_buffer_names(layer))
  elif kind == "svdq":
    layers = manifest["quantized_layers"]
    excluded = {
      name
      for name, _ in module.named_buffers()
      if any(name == layer or name.startswith(f"{layer}.") for layer in layers)
    }
  nonpersistent = _save_nonpersistent_buffers(module, component_dir, excluded)
  if nonpersistent is not None:
    manifest["nonpersistent_buffers"] = nonpersistent
  tensor_attributes = _save_tensor_attributes(module, component_dir)
  if tensor_attributes is not None:
    manifest["tensor_attributes"] = tensor_attributes
  manifest_path = component_dir / _COMPONENT_MANIFEST
  _write_json(manifest_path, manifest)
  return manifest_path


def load_quantized_component(
  module: nn.Module,
  component_dir: str | os.PathLike[str],
  *,
  svdq_overrides: Mapping[str, Any] | None = None,
  assign_local: bool = False,
  tp_rank: int = 0,
  device: torch.device | str | None = None,
) -> nn.Module:
  """Load a quantized component into a float module shell.

  :param module: Float module with the same architecture as the checkpoint.
  :param component_dir: Directory containing ``component_manifest.json``.
  :param svdq_overrides: Optional runtime-only SVDQ keyword overrides.
  :param assign_local: Assign per-rank TP shards whose shapes differ from the float shell.
  :param tp_rank: Rank of the per-rank shard to load when ``assign_local`` is set.
  :param device: Optional target device; defaults to the shell's execution device.
  :returns: The quantized module.
  """

  component_dir = Path(component_dir)
  manifest = _read_json(component_dir / _COMPONENT_MANIFEST)
  if manifest.get("format") != _COMPONENT_FORMAT:
    raise ValueError(f"Invalid component manifest format at {component_dir}.")
  if manifest.get("version") != _MANIFEST_VERSION:
    raise ValueError(f"Unsupported component manifest version at {component_dir}: "
                     f"{manifest.get('version')!r}.")
  kind = manifest.get("serialization")
  device = torch.device(device) if device is not None else _component_load_device(module)
  if assign_local and kind not in ("torchao", "native_fp8", "native_fp4", "svdq",
                                   "magi2_flashinfer_nvfp4"):
    raise ValueError(f"Per-rank TP checkpoints currently support TorchAO, native FP8/NVFP4, "
                     f"SVDQ-FP8 and packed MAGI-2 serialization, but this component was saved as "
                     f"{kind!r}.")
  if kind == "magi2_flashinfer_nvfp4":
    if not assign_local:
      raise ValueError("Packed MAGI-2 components are per-rank TP8 checkpoints; pass "
                       "assign_local=True and the current tp_rank.")
    from .streaming.magi2 import load_magi2_packed_component

    module = load_magi2_packed_component(module, component_dir, manifest, device, tp_rank)
  elif kind == "torchao":
    module = _load_torchao_component(module,
                                     component_dir,
                                     manifest,
                                     device,
                                     assign_local=assign_local,
                                     tp_rank=tp_rank)
  elif kind in {"native_fp8", "native_fp4", "native_fp6"}:
    module = _load_native_component(module,
                                    component_dir,
                                    manifest,
                                    device,
                                    assign_local=assign_local,
                                    tp_rank=tp_rank)
  elif kind == "svdq":
    module = _load_svdq_component(module,
                                  component_dir,
                                  manifest,
                                  svdq_overrides,
                                  device,
                                  assign_local=assign_local,
                                  tp_rank=tp_rank)
  else:
    raise ValueError(f"Unsupported quantized component serialization {kind!r}.")
  _load_nonpersistent_buffers(module, component_dir, manifest)
  _load_tensor_attributes(module, component_dir, manifest, device)
  _assert_materialized(module)
  module = module.to(device)
  module.requires_grad_(False)
  if manifest.get("tp_plan"):
    module._cache_dit_tp_plan = manifest["tp_plan"]
  module = module.eval()
  if getattr(module, "_cache_dit_normalization", None) is not None:
    from ..normalization.pipeline import sync_normalization_record

    sync_normalization_record(module, reason="load_quantized_component")
  return module


def component_checkpoint_dir(
  save_dir: str | os.PathLike[str],
  name: str,
  tp_size: int = 1,
  tp_rank: int = 0,
) -> Path:
  """Return the deterministic checkpoint directory for one quantized component.

  The path is a pure mapping; callers that write into it create the directories.

  :param save_dir: Root pipeline checkpoint directory.
  :param name: Pipeline component name.
  :param tp_size: TP degree baked into the component, or 1 for a full checkpoint.
  :param tp_rank: Rank whose shard the directory holds.
  :returns: Component directory under ``cache_dit_quant/``.
  """

  path = Path(save_dir) / _QUANTIZED_COMPONENTS_DIR / name
  if tp_size > 1:
    path = path / f"tp{tp_size}" / f"rank{tp_rank}"
  return path


def _component_subfolder(pipe: Any, name: str) -> str:
  specs = getattr(pipe, "_component_specs", {}) or {}
  spec = specs.get(name)
  subfolder = getattr(spec, "subfolder", None) if spec is not None else None
  return str(subfolder) if subfolder else name


def _model_weight_files(component_dir: Path) -> list[Path]:
  from diffusers.pipelines.pipeline_loading_utils import filter_model_files

  files = [path for path in component_dir.iterdir() if path.is_file()]
  names = set(filter_model_files([path.name for path in files]))
  names.update(path.name for path in files if path.name.endswith(".index.json"))
  return [path for path in files if path.name in names]


def _source_files(root: Path, *, exclude_quantization: bool = False):
  for path in root.rglob("*"):
    relative = path.relative_to(root)
    if exclude_quantization and relative.parts[0] in {
        _QUANTIZED_COMPONENTS_DIR,
        _PIPELINE_MANIFEST,
    }:
      continue
    if path.is_file():
      yield relative, path


def snapshot_source_files(root: str | os.PathLike[str]) -> dict[str, tuple[int, int]]:
  """Record source file signatures before an in-place conversion.

  :param root: Source pipeline directory.
  :returns: Relative path to size and mtime mapping, excluding quantization artifacts.
  """

  root = Path(root)
  return {
    relative.as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
    for relative, path in _source_files(root, exclude_quantization=True)
  }


def _verify_in_place_source(root: Path, expected: Mapping[str, tuple[int, int]]) -> None:
  actual = snapshot_source_files(root)
  if actual != dict(expected):
    missing = sorted(set(expected) - set(actual))
    added = sorted(set(actual) - set(expected))
    changed = sorted(name for name in set(actual) & set(expected) if actual[name] != expected[name])
    raise RuntimeError("In-place quantization modified source files: "
                       f"missing={missing[:8]}, added={added[:8]}, changed={changed[:8]}")


def _verify_copied_source(source: Path, destination: Path) -> None:
  if not source.is_dir():
    raise RuntimeError(f"Copy verification source is not a directory: {source}")
  checked = 0
  for relative, source_path in _source_files(source):
    destination_path = destination / relative
    if not destination_path.is_file():
      raise RuntimeError(f"Copied pipeline is missing source file: {relative}")
    if not filecmp.cmp(source_path, destination_path, shallow=False):
      raise RuntimeError(f"Copied pipeline changed source file contents: {relative}")
    checked += 1
  if checked == 0:
    raise RuntimeError(f"Copy verification found no source files in {source}.")
  logger.info("Verified %d copied source files byte-for-byte.", checked)


def save_quantized_pipeline(
  pipe: Any,
  save_dir: str | os.PathLike[str],
  component_configs: Mapping[str, QuantizeConfig],
  *,
  source_model: str,
  source_dir: str | os.PathLike[str],
  source_snapshot: Mapping[str, tuple[int, int]] | None = None,
  in_place: bool | None = None,
  tp_size: int = 1,
  tp_rank: int = 0,
  sharded_components: list[str] | None = None,
  tp_plans: Mapping[str, Mapping[str, Any]] | None = None,
  global_configs: Mapping[str, Any] | None = None,
) -> Path:
  """Finalize a copied or in-place pipeline with quantized components.

  :param pipe: Loaded diffusion pipeline containing the quantized components.
  :param save_dir: Copied output directory, or the source directory for in-place conversion.
  :param component_configs: Quantization config keyed by pipeline component name.
  :param source_model: Original model path or repo id used for model selection.
  :param source_dir: Original local tree used for copy verification.
  :param source_snapshot: Source signatures required for in-place verification.
  :param in_place: Whether original float weights must remain in place.
  :param tp_size: TP degree baked into ``sharded_components``.
  :param tp_rank: Rank this process writes.
  :param sharded_components: Components whose weights are already per-rank local shards.
  :returns: Path to the pipeline manifest.
  """

  save_dir = Path(save_dir).resolve()
  source_dir = Path(source_dir).expanduser().resolve()
  if in_place is None:
    in_place = source_dir == save_dir
  if in_place and source_dir != save_dir:
    raise ValueError("In-place source_dir must equal save_dir.")
  if not in_place and source_dir == save_dir:
    raise ValueError("Independent conversion requires source_dir to differ from save_dir.")

  components = dict(pipe.components)
  unknown = set(component_configs) - set(components)
  if unknown:
    raise ValueError(f"Quantized components are not present in the pipeline: {sorted(unknown)}")
  component_specs = getattr(pipe, "_component_specs", {}) or {}
  for name in component_configs:
    component = components[name]
    if component is None:
      raise ValueError(f"Quantized component {name!r} is not loaded.")
    spec = component_specs.get(name)
    if spec is not None and spec.default_creation_method == "from_config":
      raise ValueError(f"Quantized component {name!r} must be loaded from pretrained weights.")

  local_components = []
  for name, component in components.items():
    if component is None:
      continue
    spec = component_specs.get(name)
    if spec is None:
      subfolder = name
    elif spec.default_creation_method == "from_pretrained":
      subfolder = getattr(spec, "subfolder", None)
    else:
      continue
    if subfolder and (save_dir / str(subfolder)).is_dir():
      local_components.append(name)

  sharded = set(sharded_components or ())
  plans = dict(tp_plans or {})
  configs = dict(global_configs or {})
  manifest_components = {}
  from .shard import has_tp_sharded_weights

  # Preflight every component before writing any config.json or component checkpoint so a
  # rejected sharded component cannot leave a half-written pipeline directory behind.
  from .svdquant.deferred import assert_no_pending_few_shot

  for name in component_configs:
    assert_no_pending_few_shot(components[name])
    if not (name in sharded and tp_size > 1) and has_tp_sharded_weights(components[name]):
      raise ValueError(_TP_SHARD_SAVE_ERROR)

  for name, config in component_configs.items():
    allow_shards = name in sharded and tp_size > 1
    if name not in sharded and tp_rank != 0:
      continue
    component_tp = tp_size if name in sharded else 1
    component_rank = tp_rank if name in sharded else 0
    component_dir = component_checkpoint_dir(save_dir, name, component_tp, component_rank)
    if name in configs:
      _save_component_config_value(components[name], configs[name], component_dir)
    else:
      _save_component_config(components[name], component_dir)
    manifest_path = save_quantized_component(components[name],
                                             component_dir,
                                             name,
                                             config,
                                             tp_plan=plans.get(name),
                                             allow_tp_shards=allow_shards)
    manifest_components[name] = {
      "manifest": manifest_path.relative_to(save_dir).as_posix(),
      "config": (component_dir / "config.json").relative_to(save_dir).as_posix(),
      "class": _class_ref(type(components[name])),
      "serialization": _serialization_kind(config),
      "tp_sharded": name in sharded and tp_size > 1,
    }

  if tp_rank != 0:
    return save_dir / _PIPELINE_MANIFEST

  if in_place:
    if source_snapshot is None:
      raise ValueError("In-place conversion requires a source_snapshot.")
    _verify_in_place_source(save_dir, source_snapshot)
  else:
    _verify_copied_source(source_dir, save_dir)
    copied_weight_files = {}
    for name in component_configs:
      component_dir = (save_dir / _component_subfolder(pipe, name)).resolve()
      if component_dir == save_dir:
        raise RuntimeError(f"Quantized component {name!r} resolves to the pipeline root.")
      if not component_dir.is_dir():
        raise RuntimeError(
          f"Quantized component {name!r} has no local component directory at "
          f"{component_dir}; the converted checkpoint would not be self-contained.")
      copied_weight_files[name] = (component_dir, _model_weight_files(component_dir))
    for name, (component_dir, weight_files) in copied_weight_files.items():
      for path in weight_files:
        logger.info("Removing copied float weights: %s", path.relative_to(save_dir))
        path.unlink()
      remaining = _model_weight_files(component_dir)
      if remaining:
        raise RuntimeError(f"Failed to remove copied float weights for {name}: {remaining}")

  manifest = {
    "format": _PIPELINE_FORMAT,
    "version": _MANIFEST_VERSION,
    "pipeline_class": _class_ref(type(pipe)),
    "source_model": source_model,
    "components": manifest_components,
    "local_components": local_components,
    "tp_size": tp_size if sharded else 1,
  }
  manifest_path = save_dir / _PIPELINE_MANIFEST
  _write_json(manifest_path, manifest)
  return manifest_path


def _quantized_artifact_path(model_path: Path, value: Any) -> Path:
  if not isinstance(value, str):
    raise ValueError("Quantized component artifact paths must be relative strings.")
  relative = Path(value)
  if relative.is_absolute() or not relative.parts or relative.parts[0] != _QUANTIZED_COMPONENTS_DIR:
    raise ValueError(f"Quantized component artifacts must live under "
                     f"{_QUANTIZED_COMPONENTS_DIR}/: {value!r}")
  path = (model_path / relative).resolve()
  if not path.is_relative_to(model_path.resolve()):
    raise ValueError(f"Quantized component artifact escapes the checkpoint: {value!r}")
  return path


def detect_quantized_pipeline(model_path: str | os.PathLike[str]) -> dict[str, Any] | None:
  """Return the pipeline quantization manifest for a local model directory.

  :param model_path: Local model directory or repository id.
  :returns: Manifest dictionary, or ``None`` when the path has no manifest.
  """

  path = Path(model_path)
  if not path.is_dir():
    return None
  manifest_path = path / _PIPELINE_MANIFEST
  if not manifest_path.is_file():
    return None
  manifest = _read_json(manifest_path)
  if manifest.get("format") != _PIPELINE_FORMAT:
    raise ValueError(f"Invalid quantized pipeline manifest format at {manifest_path}.")
  if manifest.get("version") != _MANIFEST_VERSION:
    raise ValueError(f"Unsupported quantized pipeline manifest version at {manifest_path}: "
                     f"{manifest.get('version')!r}.")
  if not isinstance(manifest.get("source_model"), str) or not manifest["source_model"]:
    raise ValueError(f"Quantized pipeline manifest at {manifest_path} has no source_model.")
  if not isinstance(manifest.get("components"), dict) or not manifest["components"]:
    raise ValueError(f"Quantized pipeline manifest at {manifest_path} has no components.")
  for name, entry in manifest["components"].items():
    if not isinstance(entry, dict):
      raise ValueError(f"Invalid quantized component entry for {name!r}.")
    _quantized_artifact_path(path, entry.get("config"))
    _quantized_artifact_path(path, entry.get("manifest"))
  tp_size = manifest.get("tp_size", 1)
  if not isinstance(tp_size, int) or tp_size < 1:
    raise ValueError(f"Quantized pipeline manifest at {manifest_path} has an invalid tp_size: "
                     f"{tp_size!r}.")
  if tp_size > 1 and not any(
      bool(entry.get("tp_sharded")) for entry in manifest["components"].values()):
    raise ValueError(f"Quantized pipeline manifest at {manifest_path} records tp_size={tp_size} "
                     "but no TP-sharded component.")
  _validate_pipeline_streaming_block(manifest, path)
  return manifest


def _validate_pipeline_streaming_block(manifest: Mapping[str, Any], root: Path) -> None:
  """Validate the optional top-level streaming block of a pipeline manifest."""

  spec = manifest.get("streaming")
  if spec is None:
    return
  if not isinstance(spec, Mapping):
    raise ValueError(f"Invalid streaming block in quantized pipeline manifest at {root}.")
  if spec.get("format_version") != 1:
    raise ValueError(f"Unsupported streaming format_version in quantized pipeline manifest at "
                     f"{root}: {spec.get('format_version')!r}.")
  components = spec.get("components")
  if not isinstance(components, Mapping) or not components:
    raise ValueError(f"Streaming pipeline manifest at {root} has no components.")
  unknown = set(components) - set(manifest["components"])
  if unknown:
    raise ValueError(f"Streaming pipeline manifest at {root} lists unknown components: "
                     f"{sorted(unknown)[:8]}")
  for name, entry in components.items():
    if not isinstance(entry, Mapping):
      raise ValueError(f"Invalid streaming entry for component {name!r} at {root}.")
    rank_dirs = entry.get("rank_dirs")
    if not isinstance(rank_dirs, list) or not rank_dirs:
      raise ValueError(f"Streaming entry for component {name!r} at {root} has no rank_dirs.")
    component_tp = entry.get("tp_size")
    if not isinstance(component_tp, int) or component_tp < 1:
      raise ValueError(f"Streaming entry for component {name!r} at {root} has invalid tp_size "
                       f"{component_tp!r}.")
    if len(rank_dirs) != component_tp:
      raise ValueError(f"Streaming entry for component {name!r} at {root} has {len(rank_dirs)} "
                       f"rank_dirs, expected exactly tp_size={component_tp}.")
    for rank_dir in rank_dirs:
      _quantized_artifact_path(root, rank_dir)
    if len(set(rank_dirs)) != len(rank_dirs):
      raise ValueError(f"Streaming entry for component {name!r} at {root} has duplicate "
                       "rank_dirs.")
    digest = entry.get("digest")
    if not isinstance(digest, str) or not digest:
      raise ValueError(f"Streaming entry for component {name!r} at {root} has no digest.")
    rank_digests = entry.get("rank_digests")
    if rank_digests is not None:
      if not isinstance(rank_digests, Mapping) or set(rank_digests) != {
          str(rank)
          for rank in range(component_tp)
      } or not all(isinstance(value, str) and value for value in rank_digests.values()):
        raise ValueError(f"Streaming entry for component {name!r} at {root} must map every rank "
                         "to a non-empty rank_digests value.")
      from .streaming.journal import canonical_digest

      if canonical_digest(rank_digests) != digest:
        raise ValueError(f"Streaming entry for component {name!r} at {root} has a digest that "
                         "does not match rank_digests.")


def get_quantized_pipeline_source(model_path: str | os.PathLike[str]) -> str | None:
  """Return the source model id recorded in a quantized pipeline manifest.

  :param model_path: Local model directory or repository id.
  :returns: Source model path/repo id, or ``None`` when no manifest exists.
  """

  manifest = detect_quantized_pipeline(model_path)
  return None if manifest is None else manifest["source_model"]


def _magi2_streaming_rank_dir(
  manifest: Mapping[str, Any],
  model_path: Path,
  name: str,
  tp_rank: int,
) -> Path:
  """Validate all eight base rank directories and return the requested rank."""

  from .magi2_packed import MAGI2_PACKED_SERIALIZATION

  streaming = manifest.get("streaming")
  entry = (streaming.get("components", {}) or {}).get(name) if isinstance(streaming,
                                                                          Mapping) else None
  if not isinstance(entry, Mapping) or entry.get("tp_size") != 8:
    raise ValueError(f"Packed MAGI-2 component {name!r} requires a TP8 streaming rank_dirs entry.")
  rank_dirs = entry["rank_dirs"]
  rank_digests = entry.get("rank_digests")
  if not isinstance(rank_digests, Mapping) or set(rank_digests) != {str(rank) for rank in range(8)}:
    raise ValueError(f"Packed MAGI-2 component {name!r} requires rank_digests for ranks 0..7.")
  selected = None
  for rank, raw_dir in enumerate(rank_dirs):
    rank_dir = _quantized_artifact_path(model_path, raw_dir)
    rank_manifest_path = rank_dir / _COMPONENT_MANIFEST
    if not rank_manifest_path.is_file():
      raise FileNotFoundError(f"Packed MAGI-2 rank{rank} component manifest is missing: "
                              f"{rank_manifest_path}")
    rank_manifest = _read_json(rank_manifest_path)
    if rank_manifest.get("serialization") != MAGI2_PACKED_SERIALIZATION:
      raise ValueError(f"Packed MAGI-2 rank{rank} has serialization "
                       f"{rank_manifest.get('serialization')!r}.")
    output_digest = ((rank_manifest.get("streaming") or {}).get("digests") or {}).get("output")
    if output_digest != rank_digests[str(rank)]:
      raise ValueError(f"Packed MAGI-2 rank{rank} output digest does not match the pipeline "
                       "manifest rank_digests.")
    if rank == tp_rank:
      selected = rank_dir
  expected = component_checkpoint_dir(model_path, name, 8, tp_rank).resolve()
  if selected is None or selected.resolve() != expected:
    raise ValueError(f"Packed MAGI-2 rank_dirs[{tp_rank}] does not resolve to the canonical "
                     f"per-rank directory {expected}.")
  return selected


def _validate_svdq_component_tp(
  component_dir: Path,
  component: str,
  stored_tp: int,
  *,
  sharded: bool,
) -> None:
  """Cross-check one SVDQ component's recorded TP geometry against the pipeline manifest.

  A directory that pairs a tp=4 component with a tp=2 pipeline manifest would otherwise feed
  per-rank shards of the wrong degree into the loader; the component block records its own TP
  geometry, so the mismatch fails here instead of surfacing as a shape error mid-load. A component
  the pipeline manifest records as unsharded was converted without TP, so its block has to record
  the single-rank geometry rather than the pipeline degree.

  :param component_dir: Component checkpoint directory holding ``component_manifest.json``.
  :param component: Pipeline component name used in error messages.
  :param stored_tp: TP degree recorded by the pipeline manifest.
  :param sharded: Whether the pipeline manifest records this component as TP-sharded.
  :raises ValueError: If the component's recorded TP geometry disagrees with the pipeline.
  """

  manifest_path = component_dir / _COMPONENT_MANIFEST
  if not manifest_path.is_file():
    return
  block = _read_json(manifest_path).get("svdq")
  if not isinstance(block, Mapping):
    return
  component_tp = int(block.get("tp_size", 1) or 1)
  if sharded and component_tp != int(stored_tp):
    raise ValueError(f"SVDQ component {component!r} records tp_size={component_tp} but the "
                     f"pipeline manifest records tp_size={stored_tp}; re-convert the pipeline "
                     "with a single TP degree.")
  if not sharded and component_tp != 1:
    raise ValueError(f"SVDQ component {component!r} records tp_size={component_tp} but the "
                     "pipeline manifest records it as unsharded; re-convert the pipeline with a "
                     "single TP degree.")
  expected_mode = "native" if component_tp > 1 else "none"
  if str(block.get("tp_mode") or "none") != expected_mode:
    raise ValueError(f"SVDQ component {component!r} records tp_mode={block.get('tp_mode')!r} for "
                     f"tp_size={component_tp}, expected {expected_mode!r}.")


def load_quantized_pipeline_components(
  model_path: str | os.PathLike[str],
  *,
  svdq_overrides: Mapping[str, Any] | None = None,
  tp_size: int = 1,
  tp_rank: int = 0,
  device: torch.device | str | None = None,
) -> dict[str, nn.Module]:
  """Build and load every quantized component recorded by a pipeline manifest.

  :param model_path: Local quantized pipeline directory.
  :param svdq_overrides: Optional runtime-only SVDQ keyword overrides.
  :param tp_size: Runtime TP degree.
  :param tp_rank: Rank whose per-rank shards must be loaded.
  :param device: Optional target device. Packed MAGI-2 defaults to the current CUDA device.
  :returns: Loaded components keyed by pipeline component name.
  """

  model_path = Path(model_path)
  manifest = detect_quantized_pipeline(model_path)
  if manifest is None:
    return {}
  stored_tp = int(manifest.get("tp_size", 1) or 1)
  components = {}
  for name, entry in manifest["components"].items():
    sharded = bool(entry.get("tp_sharded"))
    component_dir = _quantized_artifact_path(model_path, entry["manifest"]).parent
    if sharded:
      if stored_tp <= 1:
        raise ValueError(f"Component {name!r} is marked TP-sharded but the manifest records "
                         "no TP degree.")
      if tp_size != stored_tp:
        raise ValueError(
          f"Checkpoint {model_path} was converted for tp={stored_tp}, but tp={tp_size} was "
          "requested. Re-convert with the TP degree used at serve time.")
      if not 0 <= tp_rank < stored_tp:
        raise ValueError(f"tp_rank {tp_rank} is outside [0, {stored_tp}).")
      component_dir = component_checkpoint_dir(model_path, name, stored_tp, tp_rank)
    if entry.get("serialization") == "magi2_flashinfer_nvfp4":
      if not sharded or stored_tp != 8:
        raise ValueError(f"Packed MAGI-2 component {name!r} requires a baked TP8 checkpoint.")
      component_dir = _magi2_streaming_rank_dir(manifest, model_path, name, tp_rank)
    if entry.get("serialization") == "svdq":
      _validate_svdq_component_tp(component_dir, name, stored_tp, sharded=sharded)
    cls = _resolve_class(str(entry["class"]))
    config_path = _quantized_artifact_path(model_path, entry["config"])
    config = _load_component_config(cls, config_path)
    shell = _build_component_shell(cls, config)
    component_device = device
    if entry.get("serialization") == "magi2_flashinfer_nvfp4" and component_device is None:
      if not torch.cuda.is_available():
        raise ValueError("Packed MAGI-2 direct loading requires an SM120 CUDA device; pass "
                         "device explicitly to load_quantized_pipeline_components.")
      component_device = torch.device("cuda", torch.cuda.current_device())
    components[name] = load_quantized_component(
      shell,
      component_dir,
      svdq_overrides=svdq_overrides if entry.get("serialization") == "svdq" else None,
      assign_local=sharded,
      tp_rank=tp_rank if sharded else 0,
      device=component_device,
    )
  return components


def bind_quantized_pipeline_components(
  pipe: Any,
  model_path: str | os.PathLike[str],
  component_names: list[str],
) -> list[str]:
  """Bind copied Modular components to the current checkpoint directory.

  :param pipe: Modular pipeline whose component specs have been loaded from disk.
  :param model_path: Current quantized pipeline directory.
  :param component_names: Components recorded as local by the pipeline manifest.
  :returns: Names of components bound to local files.
  """

  root = Path(model_path).expanduser().resolve()
  bound = []
  specs = getattr(pipe, "_component_specs", None) or {}
  for name in component_names:
    spec = specs.get(name)
    if spec is None or getattr(spec, "default_creation_method", None) != "from_pretrained":
      continue
    subfolder = getattr(spec, "subfolder", None)
    if not subfolder or not (root / str(subfolder)).is_dir():
      continue
    spec.pretrained_model_name_or_path = str(root)
    spec.revision = None
    bound.append(name)
  return bound
