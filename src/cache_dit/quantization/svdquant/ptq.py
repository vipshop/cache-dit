from __future__ import annotations

import dataclasses
import gc
import inspect
import json
import os
import time
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from ...distributed.context_parallel.hooks import HookRegistry
from ...offload import LayerwiseOffloadHandle
from ...offload import _apply_layerwise_offload
from ...offload import _find_offload_related_hf_hook
from ...offload import get_layerwise_offload_handles
from ...logger import init_logger
from ..config import QuantizeConfig
from ..config import SVDQ_FAMILY_RANKS
from ..config import _get_svdq_precision
from ..config import _parse_svdq_quant_type
from ..config import _resolve_svdq_kwargs
from ..config import canonical_svdq_manifest_precision
from ..config import canonical_svdq_quant_type
from .linear import SVDQW4A4Linear
from .passes import _is_tp_linear
from .quantizer import _ActivationSpanAccumulator
from .quantizer import _apply_few_shot_relaxation
from .quantizer import _compute_weight_span
from .quantizer import _normalize_dtype
from .quantizer import _quantize_from_activation_span
from .quantizer import _quantize_from_smooth_scale
from .quantizer import _resolve_math_dtype

logger = init_logger(__name__)

_SVDQ_METADATA_KEY = "cache_dit_svdq_ptq"
_SVDQ_FORMAT_VERSION = 2
_SVDQ_QUANT_CONFIG_FORMAT = "cache_dit_svdq_quant_config"
_SVDQ_QUANT_CONFIG_VERSION = 2
_SVDQ_QUANT_CONFIG_FILENAME = "quant_config.json"
_ROOT_LAYER_NAME = "__root__"
_RUNTIME_LAYERWISE_OFFLOAD_HANDLE_ATTR = "_svdq_runtime_layerwise_offload_handle"


def _unwrap_linear(module: nn.Module) -> nn.Linear | None:
  inner = module.linear if _is_tp_linear(module) else module
  return inner if isinstance(inner, nn.Linear) else None


def _localize_calibration_input(activation: torch.Tensor) -> torch.Tensor:
  """Return the rank-local tensor of a calibration activation, unwrapping DTensor inputs.

  :param activation: Activation captured by a forward pre-hook. Legacy DTensor tensor-parallel wraps
    the module input into a DTensor before the local linear runs.
  :returns: The rank-local tensor with the same dtype and device.
  """

  to_local = getattr(activation, "to_local", None)
  if to_local is not None and hasattr(activation, "device_mesh"):
    return to_local()
  return activation


def _svdq_w4a4_output_replicate(module: nn.Module, layer_name: str) -> bool:
  """Return whether a W4A4 colwise shard must all-gather its output.

  Uses the TP planner's recorded style flags (matched by the longest suffix, like
  ``resolve_style_flags``), falling back to the historical ``.norm`` layer-name rule only when no
  recorded style matches the layer.
  """
  style_flags = getattr(module, "_tp_layer_style_flags", None) or {}
  matched = None
  for key in style_flags:
    if key and (layer_name == key or layer_name.endswith(f".{key}")):
      if matched is None or len(key) > len(matched):
        matched = key
  if matched is not None:
    return bool(style_flags[matched][1])
  return ".norm" in layer_name


def _svdq_rule_for_mode(mode: str, param_name: str, family: str = "w4a4") -> tuple[str, int | None]:
  """Return the ``(kind, dim)`` checkpoint shard rule of one SVDQ tensor.

  Every padded family delegates to the `_SVDQ_PADDED_FAMILY_RULES` table in `dtensor.py`, so the
  online legacy-DTensor runtime and the checkpoint save/load path share one rule authority.

  :param mode: `"colwise"` or `"rowwise"`.
  :param param_name: State-dict key of the tensor being saved or loaded.
  :param family: Padded rule family key (`w4a4`, `w4a8`, `w6a6` or `wNa4`).
  :returns: The shard kind plus its shard axis, or `("replicate", None)` for unlisted keys.
  :raises NotImplementedError: For a mode other than colwise/rowwise, or for a family without
    padded rules (`fp8`, whose W8A8 checkpoints use dedicated rules).
  """

  if mode not in ("colwise", "rowwise"):
    raise NotImplementedError(
      f"SVDQ TP checkpoint support only handles colwise and rowwise layers, got {mode!r}.")
  from .dtensor import _SVDQ_PADDED_FAMILY_RULES
  from .dtensor import _padded_shard_rule

  if family not in _SVDQ_PADDED_FAMILY_RULES:
    raise NotImplementedError(
      f"SVDQ TP checkpoint support has no padded-family shard rules for family {family!r}; "
      "W8A8 checkpoints use their own dedicated rules.")
  return _padded_shard_rule(family, mode, param_name)


def _svdq_padded_out_features(module: nn.Module) -> int:
  """Return the padded output width of one local SVDQ runtime module."""

  padded = getattr(module, "quantized_out_features", None)
  if padded is None:
    padded = getattr(module, "_padded_out_features", None)
  if padded is None:
    raise TypeError(f"Module {type(module).__name__} exposes no padded output width.")
  return int(padded)


def gather_tp_svdq_w4a4_state_dict(
  tp_layer: TensorParallelLinear,
  *,
  family: str = "w4a4",
) -> tuple[dict[str, torch.Tensor], bool]:
  """Gather rank-local padded-family SVDQ tensors inside a ``TensorParallelLinear`` for save.

  :param tp_layer: Native zero-DTensor TP wrapper holding a local SVDQ module.
  :param family: Shard-rule family key (`w4a4`, `w4a8`, `w6a6` or `wNa4`).
  :returns: ``(state_dict, is_writer)``; only rank 0 receives global tensors.
  :raises NotImplementedError: For fused ``packed_blocks`` projections or when per-rank shapes
    differ across the group.
  """

  if len(tp_layer.shard_spec.packed_blocks) > 1:
    raise NotImplementedError(
      "SVDQ W4A4 TP checkpoint gather does not support packed_blocks "
      f"{tp_layer.shard_spec.packed_blocks!r}; un-fuse the projection before saving.")
  mode = tp_layer.shard_spec.mode
  tp_size = tp_layer.runtime.tp_size
  tp_rank = tp_layer.runtime.tp_rank
  state_dict: dict[str, torch.Tensor] = {}
  inner = tp_layer.linear
  from .dtensor import _all_gather_state_tensors

  for key, tensor in inner.state_dict().items():
    shard_kind, shard_dim = _svdq_rule_for_mode(mode, key, family)
    local_tensor = tensor.detach().cpu().contiguous()
    if tp_size == 1 or not dist.is_initialized():
      state_dict[key] = local_tensor
      continue
    gathered: list[torch.Tensor] = _all_gather_state_tensors(local_tensor,
                                                             tp_layer.runtime.tp_group, tp_size)
    if tp_rank != 0:
      continue
    if shard_kind == "replicate":
      for other in gathered[1:]:
        if other.shape != local_tensor.shape or not torch.equal(other, local_tensor):
          raise ValueError(f"SVDQ-{family.upper()} TP replicated tensor {key!r} differs across "
                           "ranks; cannot gather a consistent checkpoint.")
      state_dict[key] = gathered[0]
    elif shard_kind == "stack":
      for other in gathered[1:]:
        if other.shape != local_tensor.shape:
          raise ValueError(f"SVDQ-{family.upper()} TP stacked tensor {key!r} shapes differ "
                           f"across ranks: {[tuple(item.shape) for item in gathered]}.")
      state_dict[key] = torch.stack(gathered, dim=0).contiguous()
    else:
      if any(other.shape != local_tensor.shape for other in gathered[1:]):
        raise NotImplementedError(
          f"SVDQ-{family.upper()} TP checkpoint gather requires identical per-rank local buffer "
          f"shapes; got {[tuple(item.shape) for item in gathered]} for {key!r}. Use "
          "cache-dit-convert --parallel-config tp=N to write per-rank baked checkpoints.")
      assert shard_dim is not None
      state_dict[key] = torch.cat(gathered, dim=shard_dim).contiguous()
  if _is_tp_linear(tp_layer, "RowParallelLinear") and tp_layer.bias is not None and tp_rank == 0:
    bias = tp_layer.bias.detach().cpu().contiguous()
    pad = _svdq_padded_out_features(inner) - bias.numel()
    state_dict["bias"] = torch.nn.functional.pad(bias, (0, pad)) if pad > 0 else bias
  return state_dict, tp_rank == 0


def shard_tp_svdq_w4a4_state_dict(
  state_dict: dict[str, torch.Tensor],
  tp_layer: TensorParallelLinear,
  *,
  family: str = "w4a4",
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
  """Slice a full SVDQ layer state dict for one ``TensorParallelLinear`` rank.

  :param state_dict: Full or TP-gathered SVDQ state dict.
  :param tp_layer: Target native TP wrapper.
  :param family: Shard-rule family key (`w4a4`, `w4a8`, `w6a6` or `wNa4`).
  :returns: ``(local_state_dict, outer_bias)``.
  """

  if len(tp_layer.shard_spec.packed_blocks) > 1:
    raise NotImplementedError(
      "SVDQ W4A4 TP checkpoint sharding does not support packed_blocks "
      f"{tp_layer.shard_spec.packed_blocks!r}; un-fuse the projection before loading.")
  mode = tp_layer.shard_spec.mode
  tp_size = tp_layer.runtime.tp_size
  tp_rank = tp_layer.runtime.tp_rank
  local_state_dict: dict[str, torch.Tensor] = {}
  outer_bias: torch.Tensor | None = None
  for key, tensor in state_dict.items():
    if _is_tp_linear(tp_layer, "RowParallelLinear") and key == "bias":
      outer_bias = tensor[:tp_layer.linear.out_features].detach().contiguous()
      continue
    shard_kind, shard_dim = _svdq_rule_for_mode(mode, key, family)
    if shard_kind == "replicate":
      local_state_dict[key] = tensor
    elif shard_kind == "stack":
      local_state_dict[key] = tensor[tp_rank].contiguous()
    else:
      assert shard_dim is not None
      shards = tensor.chunk(tp_size, dim=shard_dim)
      local_state_dict[key] = shards[tp_rank].contiguous()
  return local_state_dict, outer_bias


def _w8a8_mode(mode: str) -> str:
  normalized = str(mode).lower()
  if normalized in ("col", "colwise", "shard0", "shard(0)"):
    return "colwise"
  if normalized in ("row", "rowwise", "shard1", "shard(1)"):
    return "rowwise"
  raise NotImplementedError(
    f"SVDQ-FP8 TP checkpoint support only handles colwise and rowwise layers, got {mode!r}.")


def _w8a8_tp_rule(mode: str, key: str) -> tuple[str, int | None]:
  if mode == "colwise":
    rules = {
      "qweight": ("cat", 0),
      "wscales": ("cat", 0),
      "bias": ("cat", 0),
      "proj_up": ("cat", 0),
      "proj_down": ("stack", 0),
      "smooth_factor": ("stack", 0),
    }
  else:
    rules = {
      "qweight": ("cat", 1),
      "smooth_factor": ("cat", 0),
      "proj_down": ("cat", 1),
      "wscales": ("stack", 0),
      "proj_up": ("stack", 0),
      "bias": ("replicate", None),
    }
  if key not in rules:
    raise NotImplementedError(f"Unsupported SVDQ-FP8 TP checkpoint tensor {key!r}.")
  return rules[key]


def _w8a8_single_gpu_shard_rule(mode: str, key: str) -> tuple[str, int | None]:
  if mode == "colwise":
    rules = {
      "qweight": ("cat", 0),
      "wscales": ("cat", 0),
      "bias": ("cat", 0),
      "proj_up": ("cat", 0),
      "proj_down": ("replicate", None),
      "smooth_factor": ("replicate", None),
    }
  else:
    rules = {
      "qweight": ("cat", 1),
      "smooth_factor": ("cat", 0),
      "proj_down": ("cat", 1),
      "wscales": ("replicate", None),
      "proj_up": ("replicate", None),
      "bias": ("replicate", None),
    }
  if key not in rules:
    raise NotImplementedError(f"Unsupported SVDQ-FP8 checkpoint tensor {key!r}.")
  return rules[key]


def _w8a8_logical_view(key: str, tensor: torch.Tensor, local_in: int,
                       local_out: int) -> torch.Tensor:
  if key == "qweight":
    return tensor[:local_out, :local_in]
  if key in ("wscales", "bias"):
    return tensor[:local_out]
  if key == "proj_up":
    return tensor[:local_out, :]
  if key == "proj_down":
    return tensor[:, :local_in]
  if key == "smooth_factor":
    return tensor[:local_in]
  raise NotImplementedError(f"Unsupported SVDQ-FP8 TP checkpoint tensor {key!r}.")


def _w8a8_pad_local(key: str, logical: torch.Tensor, local_in: int, local_out: int) -> torch.Tensor:
  kp = (local_in + 127) // 128 * 128
  np_ = (local_out + 127) // 128 * 128
  if key == "qweight":
    expected, shape, fill = (local_out, local_in), (np_, kp), 0.0
  elif key in ("wscales", "bias"):
    expected, shape, fill = (local_out, ), (np_, ), 0.0
  elif key == "proj_up":
    expected, shape, fill = (local_out, logical.shape[1]), (np_, logical.shape[1]), 0.0
  elif key == "proj_down":
    expected, shape, fill = (logical.shape[0], local_in), (logical.shape[0], kp), 0.0
  elif key == "smooth_factor":
    expected, shape, fill = (local_in, ), (kp, ), 1.0
  else:
    raise NotImplementedError(f"Unsupported SVDQ-FP8 TP checkpoint tensor {key!r}.")
  if tuple(logical.shape) != expected:
    raise ValueError(f"SVDQ-FP8 {key!r} local logical shape {tuple(logical.shape)} does not match "
                     f"expected {expected}.")
  if tuple(logical.shape) == shape:
    return logical.contiguous()
  out = torch.full(shape, fill, dtype=logical.dtype)
  slices = tuple(slice(0, extent) for extent in logical.shape)
  out[slices] = logical
  return out.contiguous()


def _encode_tp_tensor(tensor: torch.Tensor) -> tuple[str, tuple[int, ...], bytes]:
  cpu = tensor.detach().cpu().contiguous()
  return (str(cpu.dtype).removeprefix("torch."), tuple(cpu.shape),
          bytes(cpu.view(torch.uint8).numpy().tobytes()))


def _decode_tp_tensor(encoded: tuple[str, tuple[int, ...], bytes]) -> torch.Tensor:
  dtype_name, shape, raw = encoded
  dtype = getattr(torch, dtype_name)
  flat = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
  return flat.view(dtype).reshape(shape).clone()


def _gather_svdq_w8a8_state_dict(
  inner: nn.Module,
  mode: str,
  tp_size: int,
  tp_rank: int,
  group: Any,
  *,
  wrapper_bias: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], bool]:
  mode = _w8a8_mode(mode)
  local_in = int(inner.in_features)
  local_out = int(inner.out_features)
  state: dict[str, torch.Tensor] = {}
  for key, tensor in inner.state_dict().items():
    kind, dim = _w8a8_tp_rule(mode, key)
    logical = _w8a8_logical_view(key, tensor.detach(), local_in, local_out).cpu().contiguous()
    if tp_size <= 1 or not dist.is_initialized():
      state[key] = logical
      continue
    encoded = _encode_tp_tensor(logical)
    payloads: list[Any] = [encoded] * tp_size
    dist.all_gather_object(payloads, encoded, group=group)
    if tp_rank != 0:
      continue
    parts = [_decode_tp_tensor(payload) for payload in payloads]
    if kind == "replicate":
      for part in parts[1:]:
        if part.shape != logical.shape or not torch.equal(part, logical):
          raise ValueError(f"SVDQ-FP8 TP replicate tensor {key!r} differs across ranks; cannot "
                           "gather a consistent checkpoint.")
      state[key] = parts[0]
    elif kind == "stack":
      for part in parts[1:]:
        if part.shape != parts[0].shape:
          raise ValueError(f"SVDQ-FP8 TP stacked tensor {key!r} shapes differ across ranks: "
                           f"{[tuple(p.shape) for p in parts]}.")
      state[key] = torch.stack(parts, dim=0).contiguous()
    else:
      assert dim is not None
      state[key] = torch.cat(parts, dim=dim).contiguous()
  if wrapper_bias is not None:
    bias = wrapper_bias.detach().cpu().contiguous()[:local_out]
    if tp_size > 1 and dist.is_initialized():
      encoded = _encode_tp_tensor(bias)
      payloads = [encoded] * tp_size
      dist.all_gather_object(payloads, encoded, group=group)
      if tp_rank == 0:
        parts = [_decode_tp_tensor(payload) for payload in payloads]
        for part in parts[1:]:
          if part.shape != bias.shape or not torch.equal(part, bias):
            raise ValueError("SVDQ-FP8 TP wrapper bias differs across ranks; cannot gather a "
                             "consistent checkpoint.")
    if tp_rank == 0:
      state["bias"] = bias
  return state, tp_rank == 0


def gather_tp_svdq_w8a8_state_dict(
  tp_layer: TensorParallelLinear, ) -> tuple[dict[str, torch.Tensor], bool]:
  """Gather rank-local SVDQ-FP8 tensors inside a ``TensorParallelLinear`` for full save."""

  if len(getattr(tp_layer.shard_spec, "packed_blocks", ())) > 1:
    raise NotImplementedError(
      "SVDQ-FP8 TP checkpoint gather does not support packed_blocks "
      f"{tp_layer.shard_spec.packed_blocks!r}; un-fuse the projection before saving.")
  wrapper_bias = (getattr(tp_layer, "bias", None)
                  if _is_tp_linear(tp_layer, "RowParallelLinear") else None)
  return _gather_svdq_w8a8_state_dict(tp_layer.linear,
                                      tp_layer.shard_spec.mode,
                                      tp_layer.runtime.tp_size,
                                      tp_layer.runtime.tp_rank,
                                      tp_layer.runtime.tp_group,
                                      wrapper_bias=wrapper_bias)


def gather_svdq_w8a8_shard_state_dict(
  shard_layer: nn.Module, ) -> tuple[dict[str, torch.Tensor], bool]:
  """Gather a legacy ``SVDQW8A8ShardLinear`` state dict for full save."""

  spec = shard_layer._cache_dit_tp_spec
  mode = "colwise" if spec.is_colwise else "rowwise"
  return _gather_svdq_w8a8_state_dict(shard_layer, mode, spec.tp_size, spec.tp_rank, spec.group)


def _w8a8_shard_full_extent(key: str, dim: int, full_in: int, full_out: int) -> int:
  """Return the full extent a sharded SVDQ-FP8 tensor axis holds across the TP group.

  The shard rules encode tensor-local axis indices, so `proj_down` and `smooth_factor` shrink
  along the input axis (dim 1 and dim 0 respectively) while the other tensors shrink along the
  output axis. Mapping with ``full_out if dim == 0`` alone silently mis-slices rowwise layers
  whose input and output widths differ.

  :param key: Serialized tensor name.
  :param dim: Sharded axis from the family shard rule.
  :param full_in: Global logical input width.
  :param full_out: Global logical output width.
  :returns: The global extent of `dim` before the TP split.
  """

  if key == "proj_down":
    return full_in if dim == 1 else full_out
  if key == "smooth_factor":
    return full_in if dim == 0 else full_out
  if key == "qweight":
    return full_out if dim == 0 else full_in
  return full_out if dim == 0 else full_in


def _shard_svdq_w8a8_state_dict(
  state_dict: dict[str, torch.Tensor],
  *,
  mode: str,
  tp_size: int,
  tp_rank: int,
  local_in: int,
  local_out: int,
  full_in: int,
  full_out: int,
  tp_gathered: bool,
  rowwise_outer_bias: bool,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
  mode = _w8a8_mode(mode)
  if full_in <= 0 or full_out <= 0:
    raise ValueError("SVDQ-FP8 TP checkpoint load requires known full in/out features, got "
                     f"full_in={full_in}, full_out={full_out}.")
  from ...distributed.tensor_parallel.layers import local_chunk_bounds

  qweight = state_dict.get("qweight")
  if qweight is None:
    raise ValueError("SVDQ-FP8 TP checkpoint state dict has no qweight.")
  local_state: dict[str, torch.Tensor] = {}
  outer_bias = None
  if tp_gathered:
    if tuple(qweight.shape) != (full_out, full_in):
      raise ValueError("SVDQ-FP8 TP-sharded checkpoint qweight shape "
                       f"{tuple(qweight.shape)} does not match logical ({full_out}, {full_in}).")
    for key, tensor in state_dict.items():
      if rowwise_outer_bias and key == "bias":
        outer_bias = tensor[:local_out].contiguous()
        continue
      kind, dim = _w8a8_tp_rule(mode, key)
      if kind == "replicate":
        logical = tensor
      elif kind == "stack":
        if tensor.dim() < 1 or tensor.shape[0] != tp_size:
          raise ValueError(f"SVDQ-FP8 TP stacked tensor {key!r} has shape {tuple(tensor.shape)}, "
                           f"expected leading rank dim {tp_size}.")
        logical = tensor[tp_rank]
      else:
        assert dim is not None
        full_dim = _w8a8_shard_full_extent(key, dim, full_in, full_out)
        start, length = local_chunk_bounds(full_dim, tp_size, tp_rank)
        logical = tensor.narrow(dim, start, length)
      local_state[key] = _w8a8_pad_local(key, logical.contiguous(), local_in, local_out)
    return local_state, outer_bias
  for key, tensor in state_dict.items():
    if key == "qweight":
      logical_full = tensor[:full_out, :full_in]
    elif key in ("wscales", "bias"):
      logical_full = tensor[:full_out]
    elif key == "proj_up":
      logical_full = tensor[:full_out, :]
    elif key == "proj_down":
      logical_full = tensor[:, :full_in]
    elif key == "smooth_factor":
      logical_full = tensor[:full_in]
    else:
      raise NotImplementedError(f"Unsupported SVDQ-FP8 checkpoint tensor {key!r}.")
    if rowwise_outer_bias and key == "bias":
      outer_bias = logical_full[:local_out].contiguous()
      continue
    kind, dim = _w8a8_single_gpu_shard_rule(mode, key)
    if kind == "replicate":
      logical = logical_full
    else:
      assert dim is not None
      full_dim = _w8a8_shard_full_extent(key, dim, full_in, full_out)
      start, length = local_chunk_bounds(full_dim, tp_size, tp_rank)
      logical = logical_full.narrow(dim, start, length)
    local_state[key] = _w8a8_pad_local(key, logical.contiguous(), local_in, local_out)
  return local_state, outer_bias


def shard_tp_svdq_w8a8_state_dict(
  state_dict: dict[str, torch.Tensor],
  tp_layer: TensorParallelLinear,
  *,
  tp_gathered: bool,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
  """Slice a full or TP-gathered SVDQ-FP8 layer state dict for one TP rank."""

  if len(getattr(tp_layer.shard_spec, "packed_blocks", ())) > 1:
    raise NotImplementedError(
      "SVDQ-FP8 TP checkpoint sharding does not support packed_blocks "
      f"{tp_layer.shard_spec.packed_blocks!r}; un-fuse the projection before loading.")
  inner = tp_layer.linear
  full_in = int(
    getattr(tp_layer.shard_spec, "full_in_features", 0) or getattr(inner, "in_features", 0))
  full_out = int(
    getattr(tp_layer.shard_spec, "full_out_features", 0) or getattr(inner, "out_features", 0))
  return _shard_svdq_w8a8_state_dict(
    state_dict,
    mode=tp_layer.shard_spec.mode,
    tp_size=tp_layer.runtime.tp_size,
    tp_rank=tp_layer.runtime.tp_rank,
    local_in=int(inner.in_features),
    local_out=int(inner.out_features),
    full_in=full_in,
    full_out=full_out,
    tp_gathered=tp_gathered,
    rowwise_outer_bias=_is_tp_linear(tp_layer, "RowParallelLinear"),
  )


def _validate_svdq_manifest_rank(precision: str, rank: Any, path: str) -> None:
  allowed_ranks = SVDQ_FAMILY_RANKS.get(precision)
  if allowed_ranks is None:
    allowed_ranks = SVDQ_FAMILY_RANKS.get(canonical_svdq_manifest_precision(precision))
  if allowed_ranks is None:
    return
  if rank not in allowed_ranks:
    raise ValueError(f"SVDQ-{precision.upper()} checkpoint at {path} has invalid rank {rank}; "
                     f"expected {allowed_ranks}.")


@dataclasses.dataclass(frozen=True)
class _ResolvedSVDQLoadSource:
  checkpoint_path: str
  quant_config_snapshot: dict[str, Any] | None = None


def _import_safetensors():
  try:
    from safetensors import safe_open
    from safetensors.torch import save_file
  except ImportError as exc:
    raise ImportError(
      "SVDQ PTQ serialization/loading requires `safetensors`. "
      "Install with `pip install cache-dit[quantization]` or `pip install safetensors`.") from exc
  return safe_open, save_file


def _serialize_layer_name(layer_name: str) -> str:
  return _ROOT_LAYER_NAME if layer_name == "" else layer_name


def _deserialize_layer_name(layer_name: str) -> str:
  return "" if layer_name == _ROOT_LAYER_NAME else layer_name


def _get_named_submodule(module: nn.Module, module_name: str) -> nn.Module:
  return module if module_name == "" else module.get_submodule(module_name)


def _get_parent_and_child(module: nn.Module, module_name: str) -> tuple[nn.Module, str]:
  if not module_name:
    raise ValueError("The root module does not have a parent/child path.")
  if "." not in module_name:
    return module, module_name
  parent_name, child_name = module_name.rsplit(".", 1)
  return module.get_submodule(parent_name), child_name


def _call_with_supported_kwargs(callback: Any, **kwargs) -> Any:
  try:
    signature = inspect.signature(callback)
  except (TypeError, ValueError):
    return callback(**kwargs)

  if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
         for parameter in signature.parameters.values()):
    return callback(**kwargs)

  accepted_kwargs = {name: value for name, value in kwargs.items() if name in signature.parameters}
  return callback(**accepted_kwargs)


def _infer_module_execution_device(module: nn.Module) -> torch.device:
  for submodule in module.modules():
    hook = getattr(submodule, "_hf_hook", None)
    execution_device = getattr(hook, "execution_device", None)
    if execution_device is not None:
      return torch.device(execution_device)

  # Prioritise nn.Linear (pre-quantisation) and SVDQW4A4Linear (post-quantisation)
  # parameters — they are the SVDQ target layers and may reside on a different
  # device than the rest of the model after CPU-side materialisation.
  for submodule in module.modules():
    if isinstance(submodule, (nn.Linear, SVDQW4A4Linear)):
      try:
        parameter = next(submodule.parameters())
        if parameter.device.type != "meta":
          return parameter.device
      except StopIteration:
        pass

  try:
    parameter = next(module.parameters())
    if parameter.device.type != "meta":
      return parameter.device
  except StopIteration:
    pass

  try:
    buffer = next(module.buffers())
    if buffer.device.type != "meta":
      return buffer.device
  except StopIteration:
    pass

  return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_svdq_quantize_device(module: nn.Module, svdq_kwargs: dict[str, Any]) -> torch.device:
  requested = str(svdq_kwargs.get("quantize_device", "auto")).lower()
  inferred = _infer_module_execution_device(module)

  if requested == "auto":
    return inferred

  if requested == "cpu":
    return torch.device("cpu")

  if requested != "cuda":
    raise ValueError(f"Unsupported SVDQ quantize_device: {requested!r}.")

  if not torch.cuda.is_available():
    raise RuntimeError(
      "svdq_kwargs['quantize_device'] = 'cuda' was requested, but CUDA is unavailable. "
      "Use 'auto' or 'cpu' instead.")

  if inferred.type == "cuda":
    return inferred
  return torch.device("cuda", torch.cuda.current_device())


def _resolve_quantized_layer_storage_device(
  svdq_kwargs: dict[str, Any],
  quantize_device: torch.device,
) -> torch.device:
  if bool(svdq_kwargs.get("offload_quantized_layers_to_cpu", False)):
    return torch.device("cpu")
  return quantize_device


def _maybe_collect_svdq_garbage(device: torch.device | None = None) -> None:
  gc.collect()
  if device is None:
    if torch.cuda.is_available():
      torch.cuda.empty_cache()
    return
  if device.type == "cuda" and torch.cuda.is_available():
    torch.cuda.empty_cache()


def _maybe_enable_layerwise_collection_offload(
  module: nn.Module,
  *,
  onload_device: torch.device,
  async_transfer: bool = False,
  transfer_buckets: int = 1,
  prefetch_limit: bool = False,
  max_copy_streams: int | None = None,
  max_inflight_prefetch_bytes: int | None = None,
  persistent_buckets: int = 0,
  persistent_bins: int = 1,
) -> LayerwiseOffloadHandle | None:
  """Enable temporary collection-time layerwise offload on the root module.

  Collection-time offload intentionally applies to all parameterized leaf submodules in the root
  module, not only to the candidate quantized linear layers. Otherwise non-quantized parameterized
  layers, such as norms or embeddings, would stay on CPU during calibration / few-shot collection
  and slow the observed forward path.

  :param module: Root module whose collection-time forward path should run through layerwise
    onload/offload.
  :param onload_device: Execution device used for the temporary collection-time offload handle.
  :param async_transfer: Whether collection-time offload should use async transfer.
  :param transfer_buckets: Prefetch budget used by async collection-time offload.
  :param prefetch_limit: Whether collection-time offload should enable the conservative future-
    prefetch target-count limit.
  :param max_copy_streams: Maximum number of async copy streams used by collection-time offload.
  :param max_inflight_prefetch_bytes: Maximum total CUDA residency budget, in bytes, used by future-
    target collection-time prefetch.
  :param persistent_buckets: How many selected targets should remain resident on the execution
    device during collection-time offload.
  :param persistent_bins: How many evenly distributed bins should be used when placing the
    persistent collection-time targets.
  :returns: The temporary collection-time layerwise offload handle, if enabled.
  """

  if onload_device.type != "cuda":
    return None
  existing_layerwise_handles = get_layerwise_offload_handles(module)
  if existing_layerwise_handles:
    logger.warning(
      "Skipping cache-dit layerwise CPU offload for SVDQ activation collection on %s because "
      "%d cache-dit layerwise offload handle(s) are already registered on the same module.",
      module.__class__.__name__,
      len(existing_layerwise_handles),
    )
    return None
  existing_offload_hook = _find_offload_related_hf_hook(module)
  if existing_offload_hook is not None:
    hook_module_name, hook = existing_offload_hook
    logger.warning(
      "Skipping cache-dit layerwise CPU offload for SVDQ activation collection on %s because "
      "an existing accelerate offload hook %s is already registered on %s.",
      module.__class__.__name__,
      type(hook).__name__,
      hook_module_name or _ROOT_LAYER_NAME,
    )
    return None
  if _infer_module_execution_device(module).type == "cuda":
    return None
  return _apply_layerwise_offload(
    module,
    onload_device=onload_device,
    offload_device=torch.device("cpu"),
    async_transfer=async_transfer,
    transfer_buckets=transfer_buckets,
    prefetch_limit=prefetch_limit,
    max_copy_streams=max_copy_streams,
    max_inflight_prefetch_bytes=max_inflight_prefetch_bytes,
    persistent_buckets=persistent_buckets,
    persistent_bins=persistent_bins,
  )


def _log_boxed_summary(lines: list[str]) -> None:
  if not lines:
    return
  max_length = max(len(line) for line in lines) + 2
  logger.info("-" * max_length)
  logger.info("\n".join(line.ljust(max_length) + "|" for line in lines))
  logger.info("-" * max_length)


def _log_skipped_reasons(skipped_reasons: list[str], *, verbose: bool) -> None:
  if not verbose or not skipped_reasons:
    return

  skipped_reasons_counter: dict[str, int] = {}
  for reason in skipped_reasons:
    skipped_reasons_counter[reason] = skipped_reasons_counter.get(reason, 0) + 1

  rows: list[tuple[str, str, int]] = []
  name_width = 0
  reason_width = 0
  for entry, count in skipped_reasons_counter.items():
    layer_name, reason = entry.split(" -> ", 1)
    rows.append((layer_name, reason, count))
    name_width = max(name_width, len(layer_name))
    reason_width = max(reason_width, len(reason))

  detail_lines = [
    f"{layer_name.ljust(name_width)}: {reason.ljust(reason_width)}: {count:<4} layers"
    for layer_name, reason, count in rows
  ]
  _log_boxed_summary(detail_lines)


def _get_checkpoint_dir(checkpoint_path: str) -> str:
  return os.path.dirname(os.path.abspath(checkpoint_path))


def _get_quant_config_path(checkpoint_path: str) -> str:
  return os.path.join(_get_checkpoint_dir(checkpoint_path), _SVDQ_QUANT_CONFIG_FILENAME)


def _attach_quantization_metadata(
  module: nn.Module,
  *,
  quant_type: str,
  quantized_layer_names: list[str],
  exclude_layers: list[str],
  svdq_kwargs: dict[str, Any],
  checkpoint_path: str | None,
  quantize_config: QuantizeConfig | None = None,
) -> None:
  module._is_quantized = True
  module._quantize_type = quant_type
  module._exclude_layers = list(exclude_layers)
  module._svdq_quantized_layers = tuple(quantized_layer_names)
  module._svdq_kwargs = dict(svdq_kwargs)
  module._svdq_checkpoint_path = checkpoint_path
  if quantize_config is not None:
    module._quantize_config = quantize_config
  if isinstance(module, nn.Module) and not module.training:
    module.eval()


def _register_post_quantize_callback(
  module: nn.Module,
  callback: Any,
  *,
  callback_name: str | None = None,
) -> None:
  """Register a root-module callback for work that must run after few-shot materialization.

  Callbacks are attached to the owner/root module being quantized, not to the individual linear
  submodules that get replaced. Follow-up work such as compilation is generally a root-module
  concern, so this registry intentionally lives at that level.
  """

  callbacks = getattr(module, "_svdq_post_quantize_callbacks", None)
  if callbacks is None:
    callbacks = []
    module._svdq_post_quantize_callbacks = callbacks

  if callback_name is not None:
    callback_names = getattr(module, "_svdq_post_quantize_callback_names", None)
    if callback_names is None:
      callback_names = set()
      module._svdq_post_quantize_callback_names = callback_names
    if callback_name in callback_names:
      return
    callback_names.add(callback_name)

  callbacks.append(callback)


def _pop_post_quantize_callbacks(module: nn.Module) -> tuple[list[Any], set[str]]:
  callbacks = list(getattr(module, "_svdq_post_quantize_callbacks", []))
  callback_names = set(getattr(module, "_svdq_post_quantize_callback_names", ()))
  if hasattr(module, "_svdq_post_quantize_callbacks"):
    del module._svdq_post_quantize_callbacks
  if hasattr(module, "_svdq_post_quantize_callback_names"):
    del module._svdq_post_quantize_callback_names
  return callbacks, callback_names


def _run_post_quantize_callbacks(
  module: nn.Module,
  *,
  few_shot_auto_compile: bool,
) -> None:
  """Run root-level post-quantize callbacks and any generic in-place compile fallback."""

  callbacks, callback_names = _pop_post_quantize_callbacks(module)
  for callback in callbacks:
    try:
      callback(module)
    except Exception as exc:
      logger.warning("Deferred post-quantize callback failed with %s: %s", type(exc).__name__, exc)

  has_compile_callback = any(name.startswith("compile:") for name in callback_names)
  # TODO(tp-sp): defer few_shot_auto_compile until multi-transformer tp_overlap callback binds.
  if few_shot_auto_compile and not has_compile_callback:
    try:
      from torch._inductor import config as inductor_config

      from ...compile.utils import set_compile_configs

      use_cudagraphs = bool(getattr(getattr(inductor_config, "triton", None), "cudagraphs", False))
      has_tp_overlap = bool(getattr(module, "_cache_dit_tp_overlap_sessions", None))
      set_compile_configs(cuda_graphs=use_cudagraphs, tp_overlap=has_tp_overlap)
      torch.set_float32_matmul_precision("high")
      compile_device = _infer_module_execution_device(module)
      if compile_device.type != "cuda":
        cuda_device = torch.device("cuda", torch.cuda.current_device())
        logger.info(
          "Moving quantized module from %s to %s before compile.",
          compile_device,
          cuda_device,
        )
        module.to(cuda_device)
      if (not use_cudagraphs and hasattr(module, "compile_repeated_blocks")
          and callable(module.compile_repeated_blocks)):
        logger.info("Few-shot runtime quantization completed; compiling repeated blocks in-place.")
        module.compile_repeated_blocks()
      elif hasattr(module, "compile") and callable(module.compile):
        logger.info("Few-shot runtime quantization completed; compiling root module in-place via "
                    "nn.Module.compile().")
        module.compile()
      else:
        logger.warning(
          "few_shot_auto_compile was requested, but no owner callback was registered and the "
          "module does not support compile_repeated_blocks() or nn.Module.compile(); skipping "
          "automatic compile.")
    except Exception as exc:
      logger.warning(
        "few_shot_auto_compile fallback failed with %s: %s",
        type(exc).__name__,
        exc,
      )


def _clear_pending_quantization_state(module: nn.Module) -> None:
  for attr_name in (
      "_svdq_pending_quantization",
      "_svdq_few_shot_controller",
      "_svdq_cleanup_pending_quantization",
  ):
    if hasattr(module, attr_name):
      delattr(module, attr_name)


def _remove_runtime_layerwise_offload_handle(module: nn.Module) -> bool:
  handle = getattr(module, _RUNTIME_LAYERWISE_OFFLOAD_HANDLE_ATTR, None)
  if handle is None:
    return False
  if isinstance(handle, LayerwiseOffloadHandle):
    handle.remove()
  delattr(module, _RUNTIME_LAYERWISE_OFFLOAD_HANDLE_ATTR)
  return True


def _maybe_enable_layerwise_runtime_offload(
  module: nn.Module,
  *,
  quantized_layer_names: list[str],
  onload_device: torch.device,
  svdq_kwargs: dict[str, Any],
) -> LayerwiseOffloadHandle | None:
  """Enable temporary low-memory runtime offload after few-shot quantization materializes.

  The temporary handle is intentionally broader than the quantized layer list: it applies
  layerwise offload to all parameterized leaf submodules in the root module so non-quantized
  parameterized layers do not stay on CPU for the remainder of the current pipeline/module call.

  :param module: Root module whose current call should finish on the low-memory path.
  :param quantized_layer_names: Names of the SVDQ layers that were just materialized.
  :param onload_device: Execution device used by the temporary runtime offload handle.
  :param svdq_kwargs: Resolved SVDQ kwargs for the current quantization flow.
  :returns: The temporary runtime layerwise offload handle, if enabled.
  """

  if onload_device.type != "cuda":
    return None
  if not bool(svdq_kwargs.get("layerwise_offload", False)):
    return None
  if not bool(svdq_kwargs.get("offload_quantized_layers_to_cpu", False)):
    return None

  _remove_runtime_layerwise_offload_handle(module)
  existing_layerwise_handles = get_layerwise_offload_handles(module)
  if existing_layerwise_handles:
    logger.warning(
      "Skipping temporary runtime layerwise offload on %s because %d cache-dit layerwise "
      "offload handle(s) are already registered on the same module.",
      module.__class__.__name__,
      len(existing_layerwise_handles),
    )
    return None
  existing_offload_hook = _find_offload_related_hf_hook(module)
  if existing_offload_hook is not None:
    hook_module_name, hook = existing_offload_hook
    logger.warning(
      "Skipping temporary runtime layerwise offload on %s because an existing accelerate "
      "offload hook %s is already registered on %s.",
      module.__class__.__name__,
      type(hook).__name__,
      hook_module_name or _ROOT_LAYER_NAME,
    )
    return None

  handle = _apply_layerwise_offload(
    module,
    onload_device=onload_device,
    offload_device=torch.device("cpu"),
    async_transfer=bool(svdq_kwargs.get("async_transfer", False)),
    transfer_buckets=int(svdq_kwargs.get("transfer_buckets", 1)),
    prefetch_limit=bool(svdq_kwargs.get("prefetch_limit", False)),
    max_copy_streams=svdq_kwargs.get("max_copy_streams"),
    max_inflight_prefetch_bytes=svdq_kwargs.get("max_inflight_prefetch_bytes"),
    persistent_buckets=int(svdq_kwargs.get("persistent_buckets", 0)),
    persistent_bins=int(svdq_kwargs.get("persistent_bins", 1)),
  )
  setattr(module, _RUNTIME_LAYERWISE_OFFLOAD_HANDLE_ATTR, handle)
  logger.info(
    "Enabled temporary layerwise offload for %d parameterized leaf submodules on %s after "
    "\nquantizing %d SVDQ layers so the current pipeline/module call can finish before the final "
    "move to %s.",
    len(handle.targets),
    module.__class__.__name__,
    len(quantized_layer_names),
    onload_device,
  )
  return handle


@dataclasses.dataclass
class SVDQPTQContext:
  """Resolved plan for a module-level SVDQ PTQ run.

  The context snapshots the quantization scope, discovered candidate `nn.Linear` layers, skip
  reasons, and resolved SVDQ kwargs derived from the `QuantizeConfig`. It is shared between
  calibration, replacement, serialization, and summary logging.
  """

  root_module: nn.Module
  quantize_config: QuantizeConfig
  rank: int
  precision: str = "int4"
  regional_quantize: bool = True
  repeated_blocks: list[str] | None = None
  exclude_layers: list[str] = dataclasses.field(default_factory=list)
  filter_fn: Any = None
  svdq_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
  verbose: bool = False
  linear_layer_names: list[str] = dataclasses.field(default_factory=list)
  candidate_layer_names: list[str] = dataclasses.field(default_factory=list)
  skipped_reasons: list[str] = dataclasses.field(default_factory=list)

  @property
  def quantized_region(self) -> str:
    # NOTE: This field is used for logging purpose only.
    if self.regional_quantize and self.repeated_blocks is not None:
      # chunk repeated blocks for better logging format (max 2)
      chunk_repeated_blocks = self.repeated_blocks[:2]
      if len(self.repeated_blocks) > 2:
        # show: [block_0, block_1, ...]
        chunk_repeated_blocks.append("...")
      return str(chunk_repeated_blocks)
    return self.root_module.__class__.__name__

  @property
  def workflow_name(self) -> str:
    return "SVDQ DQ" if self.quantize_config.is_svdq_dq() else "SVDQ PTQ"

  @classmethod
  def from_config(cls, root_module: nn.Module, quantize_config: QuantizeConfig) -> "SVDQPTQContext":
    """Resolve a PTQ execution context from a root module and config.

    This gathers the repeated-block scope, exclusion rules, resolved SVDQ kwargs, and the final list
    of candidate linear layers that satisfy the migrated W4A4 geometry constraints.

    :param root_module: Root module that will be searched for quantizable linear layers.
    :param quantize_config: Structured quantization configuration.
    :returns: A resolved PTQ context describing scope, candidates, and SVDQ settings.
    """

    repeated_blocks = getattr(
      root_module,
      "_repeated_blocks",
      quantize_config.repeated_blocks if quantize_config.repeated_blocks else None,
    )
    regional_quantize = quantize_config.regional_quantize and bool(repeated_blocks)
    if quantize_config.regional_quantize and not repeated_blocks:
      logger.warning(
        f"{root_module.__class__.__name__} declares no repeated blocks, so regional quantization "
        "cannot scope the denoising stack. Falling back to whole-module quantization; check the "
        "layer allow/deny lists if that is unintended.")
    context = cls(
      root_module=root_module,
      quantize_config=quantize_config,
      rank=quantize_config.get_svdq_rank(),
      precision=quantize_config.get_svdq_precision(),
      regional_quantize=regional_quantize,
      repeated_blocks=list(repeated_blocks) if repeated_blocks is not None else None,
      exclude_layers=list(quantize_config.exclude_layers or []),
      filter_fn=quantize_config.filter_fn,
      svdq_kwargs=quantize_config.get_svdq_kwargs(),
      verbose=quantize_config.verbose,
    )
    context.candidate_layer_names = context._collect_candidate_layer_names()
    return context

  def _record_skip(self, layer_name: str, reason: str) -> None:
    self.skipped_reasons.append(f"{layer_name or _ROOT_LAYER_NAME} -> {reason}")

  def _collect_candidate_layer_names(self) -> list[str]:
    from ..shard import iter_quantizable_linears
    from .quantizer import svdq_layer_candidate_reason

    regions = ([(block_name, block) for block_name, block in self.root_module.named_modules()
                if block_name and block.__class__.__name__ in self.repeated_blocks]
               if self.regional_quantize and self.repeated_blocks else [("", self.root_module)])
    if not regions:
      raise ValueError(
        f"Regional SVDQ PTQ failed because repeated block classes {self.repeated_blocks} "
        "were not found in the target module.")

    candidate_layer_names: list[str] = []
    seen_names: set[str] = set()
    seen_linears: set[int] = set()
    for prefix, region in regions:
      for _, layer_name, _, inner, candidate_names in iter_quantizable_linears(
          region, prefix, seen_linears):
        if layer_name in seen_names:
          continue
        seen_names.add(layer_name)
        self.linear_layer_names.append(layer_name)

        reason = svdq_layer_candidate_reason(
          layer_name,
          inner,
          rank=self.rank,
          precision=self.precision,
          exclude_layers=self.exclude_layers,
          filter_fn=self.filter_fn,
          candidate_names=candidate_names,
        )
        if reason is not None:
          self._record_skip(layer_name, reason)
          continue

        candidate_layer_names.append(layer_name)

    if not candidate_layer_names:
      raise ValueError("SVDQ found no quantizable Linear layers in the target module. "
                       f"Skipped layers: {self.skipped_reasons}.")
    return candidate_layer_names

  def quantize_summary_lines(
    self,
    *,
    observed_layer_names: list[str] | None,
    quantized_layer_names: list[str],
    serialize_to: str | None,
  ) -> list[str]:
    skipped_total = max(len(self.linear_layer_names) - len(quantized_layer_names), 0)
    lines = [
      f"SVDQuant    Region: {self.quantized_region}",
      f"SVDQuant      Type: {self.quantize_config.quant_type}",  # dq or no-dq
      f"SVDQuant      Rank: {self.rank}",
      f"Quantized   Layers: {len(quantized_layer_names)} / {len(self.candidate_layer_names)}",
      f"Skipped     Layers: {skipped_total}",
      f"Linear      Layers: {len(self.linear_layer_names)}",
    ]
    if observed_layer_names is not None:
      lines.insert(
        3,
        f"Observed    Layers: {len(observed_layer_names)} / {len(self.candidate_layer_names)}",
      )
    if self.verbose:
      lines.append(f"SVDQuant    Kwargs: {self.svdq_kwargs}")
      lines.append(f"Skipped   Patterns: {self.exclude_layers}")
      if serialize_to is not None:
        lines.append(f"Checkpoint      Path: {serialize_to}")
    return lines


class SVDQPTQCalibrator:
  """Collect per-layer activation spans for module-level SVDQ PTQ.

  The calibrator registers forward-pre-hooks on candidate float `nn.Linear`
  layers, reduces each observed activation batch to a per-channel span vector,
  and exposes the finalized spans to `wNa4._quantize_svdq_w4a4`.
  """

  def __init__(self, context: SVDQPTQContext) -> None:
    self.context = context
    self.activation_spans: dict[str, torch.Tensor] = {}
    self._handles: list[Any] = []
    self._accumulators: dict[str, _ActivationSpanAccumulator] = {}
    self._offload_handle: LayerwiseOffloadHandle | None = None

  def _make_hook(self, layer_name: str):
    accumulator = self._accumulators[layer_name]

    def hook(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
      if not args or not isinstance(args[0], torch.Tensor):
        raise TypeError(
          f"SVDQ PTQ expected tensor inputs for layer {layer_name or _ROOT_LAYER_NAME}.")
      if not isinstance(module, nn.Linear):
        raise TypeError(f"Expected nn.Linear during calibration, got {type(module)}.")

      activation = _localize_calibration_input(args[0])
      acceptable_widths = {module.in_features}
      weight = getattr(module, "weight", None)
      if weight is not None and hasattr(weight, "to_local"):
        # Legacy DTensor rowwise TP pre-slices the activation to the rank-local input width.
        acceptable_widths.add(int(weight.to_local().shape[1]))
      if activation.shape[-1] not in acceptable_widths:
        raise ValueError(
          f"Expected activation last dim in {sorted(acceptable_widths)} for layer {layer_name}, "
          f"got {activation.shape[-1]}.")

      accumulator.add_tensor(activation.detach().reshape(-1, activation.shape[-1]))

    return hook

  def register(self, *, observation_device: torch.device | None = None) -> None:
    """Register calibration hooks on all candidate float linear layers."""

    calibrate_precision = self.context.svdq_kwargs["calibrate_precision"]
    flush_sample_count = self.context.svdq_kwargs["activation_buffer_flush_sample_count"]
    flush_cpu_bytes = self.context.svdq_kwargs["activation_buffer_flush_cpu_bytes"]

    if (observation_device is not None
        and bool(self.context.svdq_kwargs.get("layerwise_offload", False))):
      self._offload_handle = _maybe_enable_layerwise_collection_offload(
        self.context.root_module,
        onload_device=observation_device,
        async_transfer=bool(self.context.svdq_kwargs.get("async_transfer", False)),
        transfer_buckets=int(self.context.svdq_kwargs.get("transfer_buckets", 1)),
        prefetch_limit=bool(self.context.svdq_kwargs.get("prefetch_limit", False)),
        max_copy_streams=self.context.svdq_kwargs.get("max_copy_streams"),
        max_inflight_prefetch_bytes=self.context.svdq_kwargs.get("max_inflight_prefetch_bytes"),
        persistent_buckets=int(self.context.svdq_kwargs.get("persistent_buckets", 0)),
        persistent_bins=int(self.context.svdq_kwargs.get("persistent_bins", 1)),
      )

    for layer_name in self.context.candidate_layer_names:
      submodule = _unwrap_linear(_get_named_submodule(self.context.root_module, layer_name))
      if submodule is None:
        raise TypeError(f"Expected nn.Linear during calibration registration for {layer_name!r}.")
      accumulator_device = observation_device or submodule.weight.device
      torch_dtype = _normalize_dtype(None, accumulator_device)
      math_dtype = _resolve_math_dtype(torch_dtype, calibrate_precision)
      self._accumulators[layer_name] = _ActivationSpanAccumulator(
        device=accumulator_device,
        torch_dtype=torch_dtype,
        math_dtype=math_dtype,
        flush_sample_count=flush_sample_count,
        flush_cpu_bytes=flush_cpu_bytes,
      )
      self._handles.append(submodule.register_forward_pre_hook(self._make_hook(layer_name)))

  def remove(self) -> None:
    """Remove calibration hooks and finalize any buffered activation spans."""

    for handle in self._handles:
      handle.remove()
    self._handles.clear()
    self.finalize()
    for accumulator in self._accumulators.values():
      accumulator.release()
    self._accumulators.clear()
    if self._offload_handle is not None:
      self._offload_handle.remove()
      self._offload_handle = None
    _maybe_collect_svdq_garbage()

  def finalize(self) -> None:
    """Materialize finalized activation spans for all observed layers."""

    for layer_name, accumulator in self._accumulators.items():
      if accumulator.has_observations:
        self.activation_spans[layer_name] = accumulator.finalize()


def _validate_few_shot_dtensor_tp(
  module: nn.Module,
  quantize_config: QuantizeConfig,
  candidate_layer_names: list[str] | None = None,
) -> None:
  """Reject SVDQ few_shot on legacy DTensor TP weights before hooks are armed.

  Legacy DTensor weights break few_shot smooth-scale computation (data-dependent scalar
  branching on DTensor) and the few_shot packers for both W4A4 and W8A8. Native zero-DTensor
  TP layers hold plain local tensors and are intentionally not matched here.

  :param module: Root module being quantized.
  :param quantize_config: SVDQ quantization config to inspect for ``smooth_strategy``.
  :param candidate_layer_names: Optional candidate layer names to restrict the check to.
  """
  if not quantize_config.is_svdq():
    return
  if quantize_config.get_svdq_kwargs().get("smooth_strategy") != "few_shot":
    return
  from torch.distributed.tensor import DTensor

  if candidate_layer_names is not None:
    targets = [_get_named_submodule(module, name) for name in candidate_layer_names]
  else:
    targets = [sub for sub in module.modules() if isinstance(sub, nn.Linear)]
  for target in targets:
    for sub in target.modules():
      if not isinstance(sub, nn.Linear):
        continue
      weight = sub.weight
      if isinstance(weight, DTensor) and weight.device_mesh.size() > 1:
        raise ValueError(
          "SVDQ few_shot quantization does not support legacy DTensor tensor parallel weights "
          f"(found DTensor weight on mesh size {weight.device_mesh.size()}). Use native "
          "zero-DTensor tensor parallel (e.g. tp_overlap=True / tp_sequence_parallel=True for "
          "W8A8 few_shot) or disable few_shot.")


@dataclasses.dataclass
class SVDQFewShotRuntimeController:
  """Defer SVDQ DQ materialization until enough runtime activations are observed.

  `few_shot_steps` counts root-module forward passes on the armed transformer/module, not
  top-level pipeline calls. The counter is cumulative for the lifetime of this controller, so
  reusing the same pipeline/module instance across multiple runs keeps accumulating toward the
  threshold instead of resetting to zero per pipeline invocation.
  """

  context: SVDQPTQContext
  quantize_device: torch.device
  serialize_to: str | None = None
  completed_forwards: int = 0
  collect_current_forward: bool = False
  activation_spans: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
  _handles: list[Any] = dataclasses.field(default_factory=list)
  _accumulators: dict[str, _ActivationSpanAccumulator] = dataclasses.field(default_factory=dict)
  _finalized: bool = False
  _offload_handle: LayerwiseOffloadHandle | None = None

  def _make_layer_hook(self, layer_name: str):
    accumulator = self._accumulators[layer_name]

    def hook(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
      if not self.collect_current_forward or self._finalized:
        return
      if not args or not isinstance(args[0], torch.Tensor):
        raise TypeError(
          f"SVDQuant few-shot expected tensor inputs for layer {layer_name or _ROOT_LAYER_NAME}.")
      if not isinstance(module, nn.Linear):
        raise TypeError(f"Expected nn.Linear during few-shot collection, got {type(module)}.")

      activation = _localize_calibration_input(args[0])
      if activation.shape[-1] != module.in_features:
        raise ValueError(
          f"Expected activation last dim {module.in_features} for layer {layer_name}, "
          f"got {activation.shape[-1]}.")
      accumulator.add_tensor(activation.detach().reshape(-1, module.in_features))

    return hook

  def _on_root_forward_pre(self, _module: nn.Module, _args: tuple[Any, ...]) -> None:
    # few_shot_steps is defined in terms of root-module forwards. If the same transformer/module
    # instance is reused across multiple pipeline runs, this counter keeps accumulating until the
    # threshold is reached and runtime quantization is materialized.
    self.collect_current_forward = self.completed_forwards < self.context.svdq_kwargs[
      "few_shot_steps"]

  def _on_root_forward_post(
    self,
    module: nn.Module,
    _args: tuple[Any, ...],
    output: Any,
  ) -> Any:
    if not self.collect_current_forward or self._finalized:
      return output

    self.completed_forwards += 1
    if self.completed_forwards >= self.context.svdq_kwargs["few_shot_steps"]:
      self._finalize_runtime_quantization(module)
    return output

  def arm(self) -> nn.Module:
    _validate_few_shot_dtensor_tp(
      self.context.root_module,
      self.context.quantize_config,
      self.context.candidate_layer_names,
    )
    if "" in self.context.candidate_layer_names:
      raise NotImplementedError(
        "SVDQuant few-shot DQ does not support quantizing a root nn.Linear directly; wrap it in a "
        "parent module or use immediate SVDQ DQ instead.")

    calibrate_precision = self.context.svdq_kwargs["calibrate_precision"]
    flush_sample_count = self.context.svdq_kwargs["activation_buffer_flush_sample_count"]
    flush_cpu_bytes = self.context.svdq_kwargs["activation_buffer_flush_cpu_bytes"]

    if bool(self.context.svdq_kwargs.get("layerwise_offload", False)):
      self._offload_handle = _maybe_enable_layerwise_collection_offload(
        self.context.root_module,
        onload_device=self.quantize_device,
        async_transfer=bool(self.context.svdq_kwargs.get("async_transfer", False)),
        transfer_buckets=int(self.context.svdq_kwargs.get("transfer_buckets", 1)),
        prefetch_limit=bool(self.context.svdq_kwargs.get("prefetch_limit", False)),
        max_copy_streams=self.context.svdq_kwargs.get("max_copy_streams"),
        max_inflight_prefetch_bytes=self.context.svdq_kwargs.get("max_inflight_prefetch_bytes"),
        persistent_buckets=int(self.context.svdq_kwargs.get("persistent_buckets", 0)),
        persistent_bins=int(self.context.svdq_kwargs.get("persistent_bins", 1)),
      )

    for layer_name in self.context.candidate_layer_names:
      submodule = _unwrap_linear(_get_named_submodule(self.context.root_module, layer_name))
      if submodule is None:
        raise TypeError(f"Expected nn.Linear during few-shot registration for {layer_name!r}.")
      torch_dtype = _normalize_dtype(None, self.quantize_device)
      math_dtype = _resolve_math_dtype(torch_dtype, calibrate_precision)
      self._accumulators[layer_name] = _ActivationSpanAccumulator(
        device=self.quantize_device,
        torch_dtype=torch_dtype,
        math_dtype=math_dtype,
        flush_sample_count=flush_sample_count,
        flush_cpu_bytes=flush_cpu_bytes,
      )
      self._handles.append(submodule.register_forward_pre_hook(self._make_layer_hook(layer_name)))

    self._handles.append(
      self.context.root_module.register_forward_pre_hook(self._on_root_forward_pre))
    self._handles.append(self.context.root_module.register_forward_hook(self._on_root_forward_post))

    self.context.root_module._svdq_pending_quantization = True
    self.context.root_module._svdq_few_shot_controller = self
    self.context.root_module._svdq_cleanup_pending_quantization = self.cleanup
    logger.info(
      "SVDQuant few-shot runtime quantization for %s. \nObserving %d cumulative root forwards "
      "before materializing quantized linear layers; \nRerunning the same pipeline/module keeps "
      "advancing the same counter.",
      self.context.root_module.__class__.__name__,
      self.context.svdq_kwargs["few_shot_steps"],
    )
    return self.context.root_module

  def cleanup(self) -> None:
    for handle in self._handles:
      handle.remove()
    self._handles.clear()
    if self._offload_handle is not None:
      self._offload_handle.remove()
      self._offload_handle = None
    for accumulator in self._accumulators.values():
      accumulator.release()
    self._accumulators.clear()
    self.activation_spans.clear()
    _clear_pending_quantization_state(self.context.root_module)
    _maybe_collect_svdq_garbage(self.quantize_device)

  def _finalize_runtime_quantization(self, module: nn.Module) -> None:
    if self._finalized:
      return

    self._finalized = True
    for layer_name, accumulator in self._accumulators.items():
      if accumulator.has_observations:
        self.activation_spans[layer_name] = accumulator.finalize()

    quantize_start_time = time.perf_counter()
    resolved_smooth_scales = _resolve_few_shot_smooth_scales(
      module,
      self.context,
      self.activation_spans,
      quantize_device=self.quantize_device,
    )
    try:
      module, quantized_layer_names = _quantize_context_layers(
        module,
        self.context,
        quantize_device=self.quantize_device,
        activation_spans=self.activation_spans,
        resolved_smooth_scales=resolved_smooth_scales,
      )
    except Exception:
      resolved_smooth_scales.clear()
      self.cleanup()
      raise
    observed_layer_names = sorted(self.activation_spans)
    resolved_smooth_scales.clear()
    _maybe_collect_svdq_garbage(self.quantize_device)
    runtime_quantize_time_s = time.perf_counter() - quantize_start_time

    if not quantized_layer_names:
      self.cleanup()
      raise RuntimeError(
        "SVDQuant few-shot dynamic quantization completed activation collection but no layers were "
        f"quantized. Skipped layers: {self.context.skipped_reasons}.")

    if self.context.svdq_kwargs.get("fused_mlp", False):
      from .passes import apply_passes
      apply_passes(module)
      from ...caching.v2.installer import verify_dispatch_wrappers
      verify_dispatch_wrappers(module)

    self.cleanup()
    _attach_quantization_metadata(
      module,
      quant_type=self.context.quantize_config.quant_type,
      quantized_layer_names=quantized_layer_names,
      exclude_layers=self.context.exclude_layers,
      svdq_kwargs=self.context.svdq_kwargs,
      checkpoint_path=self.serialize_to,
      quantize_config=self.context.quantize_config,
    )
    if self.serialize_to is not None:
      local_shard = bool(getattr(self.context.quantize_config, "_tp_baked_local_shards", False))
      writer_rank = _save_quantized_module(
        module,
        serialize_to=self.serialize_to,
        quant_type=self.context.quantize_config.quant_type,
        rank=self.context.rank,
        precision=self.context.precision,
        quantized_layer_names=quantized_layer_names,
        svdq_kwargs=self.context.svdq_kwargs,
        local_shard=local_shard,
      )
      if writer_rank:
        _save_quant_config_snapshot(
          _build_quant_config_snapshot(
            checkpoint_path=self.serialize_to,
            quant_type=self.context.quantize_config.quant_type,
            rank=self.context.rank,
            exclude_layers=self.context.exclude_layers,
            regional_quantize=self.context.regional_quantize,
            repeated_blocks=self.context.repeated_blocks,
            verbose=self.context.verbose,
            svdq_kwargs=self.context.svdq_kwargs,
            backend=self.context.quantize_config.backend,
          ),
          checkpoint_path=self.serialize_to,
          all_ranks=local_shard,
        )
    _maybe_enable_layerwise_runtime_offload(
      module,
      quantized_layer_names=quantized_layer_names,
      onload_device=self.quantize_device,
      svdq_kwargs=self.context.svdq_kwargs,
    )
    if getattr(module, "_cache_dit_normalization", None) is not None:
      from ...normalization.pipeline import sync_normalization_record

      sync_normalization_record(module, reason="svdq_few_shot_materialization")
    module._svdq_runtime_quantize_time_s = runtime_quantize_time_s
    module._svdq_runtime_quantized_after_forwards = self.completed_forwards
    _log_quantize_summary(
      self.context,
      quantized_layer_names=quantized_layer_names,
      serialize_to=self.serialize_to,
      observed_layer_names=observed_layer_names,
    )
    _run_post_quantize_callbacks(
      module,
      few_shot_auto_compile=bool(self.context.svdq_kwargs.get("few_shot_auto_compile", False)),
    )


def _filter_serialized_svdq_kwargs(precision: str, svdq_kwargs: dict[str, Any]) -> dict[str, Any]:
  """Drop the fields that must not reach a serialized checkpoint.

  Older cache-dit releases reject unknown svdq_kwargs keys. Two-stage checkpoints should therefore
  look exactly like their legacy manifests; only the three-stage W1/W2/W3 formats need the key.
  The calibration sidecar path is machine-local provenance and is omitted from both these metadata
  kwargs and ``quant_config.json`` ``svdq_kwargs``: the packed tensors are self-contained,
  so a checkpoint has to load after the sidecar directory is gone. The sidecar content digest is
  recorded beside the kwargs instead.
  """
  filtered = dict(svdq_kwargs)
  filtered.pop("calibration_spans_path", None)
  if precision not in ("w1a4", "w2a4", "w3a4") or int(filtered.get("packed_a4_stages", 2)) == 2:
    filtered.pop("packed_a4_stages", None)
  if (precision not in ("w1a4", "w2a4") or int(filtered.get("packed_a4_inner_group", 4)) == 4):
    filtered.pop("packed_a4_inner_group", None)
  return filtered


def _calibration_spans_digest(svdq_kwargs: dict[str, Any]) -> str | None:
  """Return the content digest of the calibration sidecar a run consumed, if any.

  :param svdq_kwargs: Resolved SVDQ kwargs of the run.
  :returns: Hex SHA-256 digest of the sidecar content, or ``None`` for a hook-calibrated run.
  """

  sidecar_dir = svdq_kwargs.get("calibration_spans_path")
  if sidecar_dir is None:
    return None
  from .calibration_spans import calibration_spans_sha256

  return calibration_spans_sha256(sidecar_dir)


def _build_serialized_metadata(
  *,
  quant_type: str,
  rank: int,
  precision: str,
  quantized_layer_names: list[str],
  svdq_kwargs: dict[str, Any],
  tp_size: int = 1,
  tp_layout: str | None = None,
) -> dict[str, str]:
  payload = {
    "format": "cache_dit_svdq_ptq",
    "version": _SVDQ_FORMAT_VERSION,
    "quant_type": quant_type,
    "rank": rank,
    "precision": precision,
    "canonical_precision": canonical_svdq_manifest_precision(precision),
    "canonical_quant_type": canonical_svdq_quant_type(quant_type),
    "quantized_layer_names": [_serialize_layer_name(name) for name in quantized_layer_names],
    "svdq_kwargs": _filter_serialized_svdq_kwargs(precision, svdq_kwargs),
    "calibration_spans_sha256": _calibration_spans_digest(svdq_kwargs),
  }
  if tp_size > 1:
    payload["tp_size"] = int(tp_size)
  if tp_layout is not None:
    payload["tp_layout"] = tp_layout
  return {_SVDQ_METADATA_KEY: json.dumps(payload, sort_keys=True)}


def _build_quant_config_snapshot(
  *,
  checkpoint_path: str,
  quant_type: str,
  rank: int,
  exclude_layers: list[str],
  regional_quantize: bool,
  repeated_blocks: list[str] | None,
  verbose: bool,
  svdq_kwargs: dict[str, Any],
  backend: Any,
) -> dict[str, Any]:
  checkpoint_dir = _get_checkpoint_dir(checkpoint_path)
  # quant_config.json omits calibration_spans_path unconditionally (non-sidecar runs too) so older
  # cache-dit releases with strict _resolve_svdq_kwargs accept the snapshot and no machine-local
  # path is persisted. Every other resolved key, including packed_a4_*, is preserved.
  snapshot_kwargs = {
    key: value
    for key, value in svdq_kwargs.items() if key != "calibration_spans_path"
  }
  return {
    "format": _SVDQ_QUANT_CONFIG_FORMAT,
    "version": _SVDQ_QUANT_CONFIG_VERSION,
    "backend": backend.value if hasattr(backend, "value") else str(backend),
    "quant_type": quant_type,
    "rank": rank,
    "checkpoint_path": os.path.relpath(checkpoint_path, checkpoint_dir),
    "exclude_layers": list(exclude_layers),
    "regional_quantize": regional_quantize,
    "repeated_blocks": list(repeated_blocks) if repeated_blocks is not None else None,
    "verbose": verbose,
    "svdq_kwargs": snapshot_kwargs,
    "calibration_spans_sha256": _calibration_spans_digest(svdq_kwargs),
  }


def _save_quant_config_snapshot(snapshot: dict[str, Any],
                                *,
                                checkpoint_path: str,
                                all_ranks: bool = False) -> str:
  quant_config_path = _get_quant_config_path(checkpoint_path)
  if not all_ranks and dist.is_initialized() and dist.get_rank() != 0:
    return quant_config_path
  with open(quant_config_path, "w", encoding="utf-8") as file:
    json.dump(snapshot, file, indent=2, sort_keys=True)
    file.write("\n")
  return quant_config_path


def _svdq_local_linear_type(precision: str) -> type[nn.Module]:
  """Return the local SVDQ runtime class for one manifest precision.

  :param precision: Manifest precision such as `int4`, `nvfp4`, `fp8`, `w4a8`, `w6a6`, `fp6`
    or a packed precision (`w1a4`, `w2a4`, `w3a4`).
  :returns: The local (non-shard) SVDQ module class of that family.
  :raises ValueError: If `precision` is not a known SVDQ precision.
  """

  from .linear import SVDQW1A4Linear
  from .linear import SVDQW2A4Linear
  from .linear import SVDQW3A4Linear
  from .linear import SVDQW4A4Linear
  from .linear import SVDQW4A8Linear
  from .linear import SVDQW6A6Linear
  from .linear import SVDQW8A8Linear

  linear_types: dict[str, type[nn.Module]] = {
    "int4": SVDQW4A4Linear,
    "nvfp4": SVDQW4A4Linear,
    "w4a4": SVDQW4A4Linear,
    "fp8": SVDQW8A8Linear,
    "w8a8": SVDQW8A8Linear,
    "w4a8": SVDQW4A8Linear,
    "w6a6": SVDQW6A6Linear,
    "fp6": SVDQW6A6Linear,
    "w1a4": SVDQW1A4Linear,
    "w2a4": SVDQW2A4Linear,
    "w3a4": SVDQW3A4Linear,
  }
  linear_type = linear_types.get(str(precision).lower())
  if linear_type is None:
    raise ValueError(f"Unsupported SVDQ precision {precision!r}.")
  return linear_type


def _build_local_svdq_module(
  *,
  linear_type: type[nn.Module],
  precision: str,
  in_features: int,
  out_features: int,
  rank: int,
  bias: bool,
  torch_dtype: torch.dtype,
  device: torch.device,
  svdq_kwargs: dict[str, Any],
) -> nn.Module:
  """Materialize an empty local SVDQ runtime module for one precision.

  :param linear_type: Local runtime class resolved from `precision`.
  :param precision: Manifest precision used to pick family constructor arguments.
  :param in_features: Logical input width of the local shard.
  :param out_features: Logical output width of the local shard.
  :param rank: Low-rank residual rank.
  :param bias: Whether the module owns a bias parameter.
  :param torch_dtype: Dtype of the module's floating-point tensors.
  :param device: Allocation device.
  :param svdq_kwargs: Resolved SVDQ kwargs providing packed stages/inner_group and the runtime.
  :returns: The freshly allocated local SVDQ module.
  """

  normalized = str(precision).lower()
  kwargs: dict[str, Any] = {}
  if normalized in ("int4", "nvfp4", "w4a4"):
    kwargs["precision"] = "nvfp4" if normalized == "nvfp4" else "int4"
    kwargs["runtime_kernel"] = svdq_kwargs.get("runtime_kernel")
    kwargs["lora_layout"] = svdq_kwargs.get("lora_layout")
  elif normalized in ("w1a4", "w2a4", "w3a4"):
    from .linear import SVDQW1A4Linear
    from .linear import SVDQW2A4Linear
    from .linear import SVDQW3A4Linear

    if linear_type not in (SVDQW1A4Linear, SVDQW2A4Linear, SVDQW3A4Linear):
      # The W1/W2/W3 subclasses inject their own `bits`; the shared base and its TP shard
      # subclasses need the stored bit width as an explicit constructor argument.
      kwargs["bits"] = {"w1a4": 1, "w2a4": 2, "w3a4": 3}[normalized]
    kwargs["stages"] = int(svdq_kwargs.get("packed_a4_stages", 2))
    kwargs["inner_group"] = int(svdq_kwargs.get("packed_a4_inner_group", 4))
  return linear_type(
    in_features=in_features,
    out_features=out_features,
    rank=rank,
    bias=bias,
    torch_dtype=torch_dtype,
    device=device,
    **kwargs,
  )


def _validate_svdq_runtime_kwargs(svdq_kwargs: dict[str, Any], rank: int) -> None:
  """Re-check runtime-only SVDQ kwargs against the rules a fresh config enforces.

  `runtime_kernel` and `lora_layout` are pure runtime dispatch choices, so an explicit request wins
  over the serialized value, but the merged dictionary can pair a runtime with an option it
  forbids (for example a FlashInfer runtime with `fused_mlp=True`). Both the online loader and the
  streaming loader call this after merging so an override can never bypass those cross-checks.

  :param svdq_kwargs: Merged SVDQ kwargs the layer modules are built with.
  :param rank: Low-rank residual rank of the checkpoint.
  :raises ValueError: If the requested runtime kernel is invalid for this rank or option set.
  """

  runtime_kernel = str(svdq_kwargs.get("runtime_kernel") or "")
  if not runtime_kernel.startswith("flashinfer"):
    return
  from ...kernels.flashinfer import chain_for_runtime
  from ...kernels.flashinfer import check_chain_support

  if rank == 0 or rank % 32 != 0:
    raise ValueError(f"svdq_kwargs['runtime_kernel'] = {runtime_kernel!r} requires rank > 0 and a "
                     f"multiple of 32; got rank={rank}.")
  check_chain_support(chain_for_runtime(runtime_kernel), rank)
  if svdq_kwargs.get("fused_mlp"):
    raise ValueError(f"svdq_kwargs['runtime_kernel'] = {runtime_kernel!r} is not supported "
                     "with svdq_kwargs['fused_mlp'] = True; the fused MLP passes consume the "
                     "native packs.")
  if svdq_kwargs.get("layerwise_offload"):
    raise ValueError(f"svdq_kwargs['runtime_kernel'] = {runtime_kernel!r} is not supported "
                     "with svdq_kwargs['layerwise_offload'] = True.")


def _apply_identity_smooth_flag(
  quantized_module: nn.Module,
  svdq_kwargs: dict[str, Any],
  precision: str,
) -> None:
  """Restore the `_identity_smooth` fast-path flag on families that expose it.

  :param quantized_module: Freshly loaded local SVDQ module.
  :param svdq_kwargs: Serialized SVDQ kwargs that recorded the smooth strategy.
  :param precision: Manifest precision name used in the warning text.
  """

  if not hasattr(quantized_module, "_identity_smooth"):
    return
  identity = svdq_kwargs.get("smooth_strategy") == "identity"
  if identity:
    smooth = quantized_module.smooth_factor[:quantized_module.in_features]
    if not torch.equal(smooth, torch.ones_like(smooth)):
      logger.warning(
        "SVDQ-%s checkpoint metadata claims identity smoothing, but a loaded "
        "layer has non-unit smooth factors; disabling the identity fast path.", precision.upper())
      identity = False
  quantized_module._identity_smooth = identity


def _svdq_shard_linear_type(precision: str) -> type[nn.Module]:
  """Return the legacy DTensor shard class for one SVDQ precision family.

  :param precision: Manifest precision such as `int4`, `w4a8`, `w6a6` or `w2a4`.
  :returns: The legacy shard class matching the family.
  """

  from .dtensor import SVDQW4A4ShardLinear
  from .dtensor import SVDQW4A8ShardLinear
  from .dtensor import SVDQW6A6ShardLinear
  from .dtensor import SVDQW8A8ShardLinear
  from .dtensor import SVDQWNA4ShardLinear
  from .dtensor import svdq_family_for_precision

  family_types = {
    "w4a4": SVDQW4A4ShardLinear,
    "fp8": SVDQW8A8ShardLinear,
    "w4a8": SVDQW4A8ShardLinear,
    "w6a6": SVDQW6A6ShardLinear,
    "wNa4": SVDQWNA4ShardLinear,
  }
  return family_types[svdq_family_for_precision(precision)]


def _save_quantized_module(
  module: nn.Module,
  *,
  serialize_to: str,
  quant_type: str,
  rank: int,
  precision: str,
  quantized_layer_names: list[str],
  svdq_kwargs: dict[str, Any],
  local_shard: bool = False,
) -> bool:
  _, save_file = _import_safetensors()
  tensors: dict[str, torch.Tensor] = {}
  should_write = True
  expected_linear_type = _svdq_local_linear_type(precision)
  from .dtensor import SVDQW4A4ShardLinear
  from .dtensor import SVDQW4A8ShardLinear
  from .dtensor import SVDQW6A6ShardLinear
  from .dtensor import SVDQW8A8ShardLinear
  from .dtensor import SVDQWNA4ShardLinear
  from .dtensor import svdq_family_for_precision
  from .wNa4 import SVDQWNA4Linear

  legacy_shard_types = (SVDQW4A4ShardLinear, SVDQW8A8ShardLinear, SVDQW4A8ShardLinear,
                        SVDQW6A6ShardLinear, SVDQWNA4ShardLinear)
  # Every non-packed shard class derives from its own online class, so `isinstance` already
  # covers it; only the packed W1/W2/W3 family shares the `SVDQWNA4Linear` base across shards.
  expected_types = ((expected_linear_type,
                     SVDQWNA4ShardLinear) if issubclass(expected_linear_type, SVDQWNA4Linear) else
                    (expected_linear_type, ))

  detected_tp_size = 1
  for layer_name in quantized_layer_names:
    submodule = _get_named_submodule(module, layer_name)
    serialized_name = _serialize_layer_name(layer_name)
    is_tp = _is_tp_linear(submodule)
    is_legacy_shard = isinstance(submodule, legacy_shard_types)
    inner = submodule.linear if is_tp else submodule
    if not isinstance(inner, expected_types):
      raise TypeError(f"Expected {expected_linear_type.__name__} at "
                      f"{layer_name or _ROOT_LAYER_NAME}, got {type(inner)}.")
    if local_shard:
      if is_tp and len(submodule.shard_spec.packed_blocks) > 1:
        raise NotImplementedError(
          "SVDQ local-shard TP checkpoints do not support packed_blocks "
          f"{submodule.shard_spec.packed_blocks!r}; un-fuse the projection before saving.")
      layer_state_dict = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in inner.state_dict().items()
      }
      if is_tp and _is_tp_linear(submodule, "RowParallelLinear") and getattr(
          submodule, "bias", None) is not None:
        padded = torch.zeros(_svdq_padded_out_features(inner), dtype=torch.bfloat16)
        padded[:inner.out_features].copy_(submodule.bias.detach().cpu().bfloat16())
        layer_state_dict["bias"] = padded
      layer_should_write = True
    elif precision == "fp8" and isinstance(submodule, SVDQW8A8ShardLinear):
      layer_state_dict, layer_should_write = gather_svdq_w8a8_shard_state_dict(submodule)
      detected_tp_size = max(detected_tp_size, int(submodule._cache_dit_tp_spec.tp_size))
    elif precision == "fp8" and is_tp:
      layer_state_dict, layer_should_write = gather_tp_svdq_w8a8_state_dict(submodule)
      detected_tp_size = max(detected_tp_size, int(submodule.runtime.tp_size))
    elif is_legacy_shard:
      layer_state_dict, layer_should_write = submodule.gather_for_save()
      tp_spec = getattr(submodule, "_tp_spec", None)
      if tp_spec is None:
        tp_spec = getattr(submodule, "_cache_dit_tp_spec", None)
      detected_tp_size = max(detected_tp_size, int(getattr(tp_spec, "tp_size", 1) or 1))
    elif is_tp:
      family = svdq_family_for_precision(precision)
      layer_state_dict, layer_should_write = gather_tp_svdq_w4a4_state_dict(submodule,
                                                                            family=family)
      detected_tp_size = max(detected_tp_size, int(submodule.runtime.tp_size))
    else:
      layer_state_dict = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in inner.state_dict().items()
      }
      layer_should_write = True
    should_write = should_write and layer_should_write
    for key, tensor in layer_state_dict.items():
      tensors[f"{serialized_name}.{key}"] = tensor

  # All ranks completed any TP gather collectives above; only global rank 0 writes the file
  # so replicated ranks or extra TP groups never race on the same checkpoint path. Baked local
  # shard checkpoints are written by every rank into its own per-rank directory.
  if local_shard:
    for layer_name in quantized_layer_names:
      submodule = _get_named_submodule(module, layer_name)
      if _is_tp_linear(submodule):
        detected_tp_size = max(detected_tp_size, int(submodule.runtime.tp_size))
        break
  should_write = should_write and (local_shard or not dist.is_initialized() or dist.get_rank() == 0)
  if not should_write:
    return False

  save_file(
    tensors,
    serialize_to,
    metadata=_build_serialized_metadata(
      quant_type=quant_type,
      rank=rank,
      precision=precision,
      quantized_layer_names=quantized_layer_names,
      svdq_kwargs=svdq_kwargs,
      tp_size=detected_tp_size,
      tp_layout="local_shard" if local_shard else None,
    ),
  )
  return True


def _validate_quant_config_snapshot(path: str, payload: dict[str, Any]) -> dict[str, Any]:
  if payload.get("format") != _SVDQ_QUANT_CONFIG_FORMAT:
    raise ValueError(f"Invalid SVDQ quant_config format in {path}: {payload.get('format')!r}.")
  if payload.get("version") != _SVDQ_QUANT_CONFIG_VERSION:
    raise ValueError(f"Unsupported SVDQ quant_config version {payload.get('version')} in {path}.")

  quant_type = payload.get("quant_type")
  if not isinstance(quant_type, str):
    raise ValueError(f"SVDQ quant_config at {path} is missing a valid quant_type.")
  _parse_svdq_quant_type(quant_type)
  payload["precision"] = _get_svdq_precision(quant_type)

  rank = payload.get("rank")
  if not isinstance(rank, int):
    raise ValueError(f"SVDQ quant_config at {path} is missing a valid integer rank.")
  _validate_svdq_manifest_rank(payload["precision"], rank, path)

  checkpoint_path = payload.get("checkpoint_path")
  if not isinstance(checkpoint_path, str) or not checkpoint_path:
    raise ValueError(f"SVDQ quant_config at {path} is missing a valid checkpoint_path.")

  exclude_layers = payload.get("exclude_layers", [])
  if not isinstance(exclude_layers, list) or any(not isinstance(layer_name, str)
                                                 for layer_name in exclude_layers):
    raise ValueError(f"SVDQ quant_config at {path} has an invalid exclude_layers field.")

  repeated_blocks = payload.get("repeated_blocks")
  if repeated_blocks is not None and (not isinstance(repeated_blocks, list)
                                      or any(not isinstance(block_name, str)
                                             for block_name in repeated_blocks)):
    raise ValueError(f"SVDQ quant_config at {path} has an invalid repeated_blocks field.")

  regional_quantize = payload.get("regional_quantize", True)
  if not isinstance(regional_quantize, bool):
    raise ValueError(f"SVDQ quant_config at {path} has an invalid regional_quantize field.")

  verbose = payload.get("verbose", False)
  if not isinstance(verbose, bool):
    raise ValueError(f"SVDQ quant_config at {path} has an invalid verbose field.")

  svdq_kwargs = payload.get("svdq_kwargs", {})
  payload["svdq_kwargs"] = _resolve_svdq_kwargs(svdq_kwargs)
  if (payload["svdq_kwargs"]["packed_a4_stages"] == 3
      and payload["precision"] not in ("w1a4", "w2a4", "w3a4")):
    raise ValueError(f"SVDQ quant_config at {path} enables three-stage scales for "
                     f"{payload['precision']!r}; only W1A4/W2A4/W3A4 support it.")
  payload["exclude_layers"] = exclude_layers
  payload["regional_quantize"] = regional_quantize
  payload["repeated_blocks"] = repeated_blocks
  payload["verbose"] = verbose
  return payload


def _load_quant_config_snapshot(path: str) -> dict[str, Any]:
  if not os.path.isfile(path):
    raise FileNotFoundError(f"SVDQ quant_config.json not found: {path}")

  with open(path, "r", encoding="utf-8") as file:
    try:
      payload = json.load(file)
    except json.JSONDecodeError as exc:
      raise ValueError(f"Invalid SVDQ quant_config JSON in {path}: {exc.msg}.") from exc

  if not isinstance(payload, dict):
    raise ValueError(f"SVDQ quant_config at {path} must contain a JSON object.")
  return _validate_quant_config_snapshot(path, payload)


def _maybe_load_quant_config_snapshot_for_checkpoint(checkpoint_path: str) -> dict[str, Any] | None:
  quant_config_path = _get_quant_config_path(checkpoint_path)
  if not os.path.isfile(quant_config_path):
    return None
  return _load_quant_config_snapshot(quant_config_path)


def _resolve_directory_load_source(directory_path: str) -> _ResolvedSVDQLoadSource:
  normalized_directory_path = os.path.abspath(directory_path)
  if not os.path.isdir(normalized_directory_path):
    raise FileNotFoundError(f"SVDQ PTQ checkpoint directory not found: {directory_path}")

  quant_config_path = os.path.join(normalized_directory_path, _SVDQ_QUANT_CONFIG_FILENAME)
  snapshot = _load_quant_config_snapshot(quant_config_path)
  checkpoint_path = snapshot["checkpoint_path"]
  resolved_checkpoint_path = (checkpoint_path
                              if os.path.isabs(checkpoint_path) else os.path.normpath(
                                os.path.join(normalized_directory_path, checkpoint_path)))
  if not os.path.isfile(resolved_checkpoint_path):
    raise FileNotFoundError("SVDQ PTQ checkpoint referenced by quant_config.json not found: "
                            f"{resolved_checkpoint_path}")
  return _ResolvedSVDQLoadSource(
    checkpoint_path=resolved_checkpoint_path,
    quant_config_snapshot=snapshot,
  )


def _resolve_load_path(quantize_config_or_path: QuantizeConfig | str, ) -> _ResolvedSVDQLoadSource:
  if isinstance(quantize_config_or_path, QuantizeConfig):
    if quantize_config_or_path.serialize_to is None:
      raise ValueError("serialize_to must be set when loading SVDQ PTQ from QuantizeConfig.")
    return _ResolvedSVDQLoadSource(
      checkpoint_path=os.path.abspath(quantize_config_or_path.serialize_to))
  if isinstance(quantize_config_or_path, str):
    if os.path.isdir(quantize_config_or_path):
      return _resolve_directory_load_source(quantize_config_or_path)
    checkpoint_path = os.path.abspath(quantize_config_or_path)
    return _ResolvedSVDQLoadSource(
      checkpoint_path=checkpoint_path,
      quant_config_snapshot=_maybe_load_quant_config_snapshot_for_checkpoint(checkpoint_path),
    )
  raise TypeError("quantize_config_or_path must be a QuantizeConfig or a safetensors file path, "
                  f"got {type(quantize_config_or_path)}.")


def _validate_serialized_payload(path: str, payload: dict[str, Any]) -> dict[str, Any]:
  if payload.get("format") != "cache_dit_svdq_ptq":
    raise ValueError(f"Invalid SVDQ PTQ checkpoint format in {path}: {payload.get('format')!r}.")
  if payload.get("version") != _SVDQ_FORMAT_VERSION:
    raise ValueError(f"Unsupported SVDQ PTQ checkpoint version {payload.get('version')} in {path}.")

  quant_type = payload.get("quant_type")
  if not isinstance(quant_type, str):
    raise ValueError(f"SVDQ PTQ checkpoint at {path} is missing a valid quant_type.")
  _parse_svdq_quant_type(quant_type)
  precision = payload.get("precision", _get_svdq_precision(quant_type))
  if not isinstance(precision, str):
    raise ValueError(f"SVDQ PTQ checkpoint at {path} is missing a valid precision.")
  precision = precision.lower()
  expected_precision = _get_svdq_precision(quant_type)
  if canonical_svdq_manifest_precision(precision) != canonical_svdq_manifest_precision(
      expected_precision):
    raise ValueError(
      f"SVDQ PTQ checkpoint at {path} has precision {precision!r}, expected {expected_precision!r} "
      f"for quant_type {quant_type!r}.")
  payload["precision"] = precision

  rank = payload.get("rank")
  if not isinstance(rank, int):
    raise ValueError(f"SVDQ PTQ checkpoint at {path} is missing a valid integer rank.")
  _validate_svdq_manifest_rank(precision, rank, path)

  quantized_layer_names = payload.get("quantized_layer_names")
  if not isinstance(quantized_layer_names, list) or not quantized_layer_names:
    raise ValueError(
      f"SVDQ PTQ checkpoint at {path} must contain a non-empty quantized_layer_names list.")

  svdq_kwargs = payload.get("svdq_kwargs", {})
  payload["svdq_kwargs"] = _resolve_svdq_kwargs(svdq_kwargs)
  if (payload["svdq_kwargs"]["packed_a4_stages"] == 3
      and precision not in ("w1a4", "w2a4", "w3a4")):
    raise ValueError(f"SVDQ PTQ checkpoint at {path} enables three-stage scales for "
                     f"{precision!r}; only W1A4/W2A4/W3A4 support it.")
  return payload


def _load_serialized_checkpoint(path: str) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
  if not os.path.isfile(path):
    raise FileNotFoundError(f"SVDQ PTQ checkpoint not found: {path}")

  safe_open, _ = _import_safetensors()
  with safe_open(path, framework="pt", device="cpu") as handle:
    metadata = handle.metadata() or {}
    payload_raw = metadata.get(_SVDQ_METADATA_KEY)
    if payload_raw is None:
      raise ValueError(f"SVDQ PTQ metadata key {_SVDQ_METADATA_KEY!r} not found in {path}.")
    try:
      payload = json.loads(payload_raw)
    except json.JSONDecodeError as exc:
      raise ValueError(f"Invalid SVDQ PTQ metadata JSON in {path}: {exc.msg}.") from exc
    tensors = {key: handle.get_tensor(key) for key in handle.keys()}

  return tensors, _validate_serialized_payload(path, payload)


def _log_quantize_summary(
  context: SVDQPTQContext,
  *,
  quantized_layer_names: list[str],
  serialize_to: str | None,
  observed_layer_names: list[str] | None,
) -> None:
  _log_boxed_summary(
    context.quantize_summary_lines(
      observed_layer_names=observed_layer_names,
      quantized_layer_names=quantized_layer_names,
      serialize_to=serialize_to,
    ))
  _log_skipped_reasons(context.skipped_reasons, verbose=context.verbose)


def _log_load_summary(
  *,
  module: nn.Module,
  quant_type: str,
  rank: int,
  loaded_layer_names: list[str],
  checkpoint_path: str,
  svdq_kwargs: dict[str, Any],
  verbose: bool,
) -> None:
  lines = [
    f"SVDQ Load       Region: {module.__class__.__name__}",
    f"SVDQ Load   Quant Type: {quant_type}",
    f"SVDQ Load         Rank: {rank}",
    f"Loaded   Linear Layers: {len(loaded_layer_names)}",
  ]
  if verbose:
    lines.append(f"SVDQ            Kwargs: {svdq_kwargs}")
    lines.append(f"Loaded          Layers: {loaded_layer_names}")
    lines.append(f"Checkpoint        Path: {checkpoint_path}")
  _log_boxed_summary(lines)


def _resolve_few_shot_smooth_scales(
  module: nn.Module,
  context: SVDQPTQContext,
  activation_spans: dict[str, torch.Tensor],
  *,
  quantize_device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
  resolved: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
  calibrate_precision = context.svdq_kwargs["calibrate_precision"]
  relax_factor = float(context.svdq_kwargs["few_shot_relax_factor"])
  relax_top_ratio = float(context.svdq_kwargs["few_shot_relax_top_ratio"])
  relax_strategy = str(context.svdq_kwargs["few_shot_relax_strategy"])
  alpha = 0.5

  for layer_name, activation_span in activation_spans.items():
    if layer_name not in context.candidate_layer_names:
      continue
    target_module = _get_named_submodule(module, layer_name)
    float_module = _unwrap_linear(target_module)
    if float_module is None:
      raise TypeError(f"Expected nn.Linear at {layer_name or _ROOT_LAYER_NAME}.")
    torch_dtype = _normalize_dtype(None, quantize_device)
    math_dtype = _resolve_math_dtype(torch_dtype, calibrate_precision)
    weight = float_module.weight.detach().to(device=quantize_device, dtype=torch_dtype)
    colwise_tp_group = (target_module.runtime.tp_group
                        if _is_tp_linear(target_module, "ColumnParallelLinear")
                        and target_module.runtime.tp_size > 1 else None)
    weight_span = _compute_weight_span(weight,
                                       math_dtype,
                                       colwise_tp_group,
                                       precision=context.precision)
    smooth_scale, smooth_scale_orig = _apply_few_shot_relaxation(
      activation_span,
      weight_span,
      alpha=alpha,
      relax_factor=relax_factor,
      relax_top_ratio=relax_top_ratio,
      relax_strategy=relax_strategy,
      math_dtype=math_dtype,
      output_dtype=torch_dtype,
    )
    resolved[layer_name] = (smooth_scale, smooth_scale_orig)
    del weight, weight_span
  return resolved


def _quantize_context_layers(
  module: nn.Module,
  context: SVDQPTQContext,
  *,
  quantize_device: torch.device,
  activation_spans: dict[str, torch.Tensor] | None = None,
  resolved_smooth_scales: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[nn.Module, list[str]]:
  quantized_layer_names: list[str] = []
  offload_quantized_layers_to_cpu = bool(
    context.svdq_kwargs.get("offload_quantized_layers_to_cpu", False))
  quantized_layer_device = _resolve_quantized_layer_storage_device(
    context.svdq_kwargs,
    quantize_device,
  )
  for layer_name in context.candidate_layer_names:
    activation_span = None if activation_spans is None else activation_spans.get(layer_name)
    smooth_scales = None if resolved_smooth_scales is None else resolved_smooth_scales.get(
      layer_name)
    if activation_spans is not None and activation_span is None and smooth_scales is None:
      context._record_skip(layer_name, "not observed during calibration")
      continue

    target_module = _get_named_submodule(module, layer_name)
    is_tp = _is_tp_linear(target_module)
    float_module = _unwrap_linear(target_module)
    if float_module is None:
      raise TypeError(f"Expected nn.Linear at {layer_name or _ROOT_LAYER_NAME}.")
    float_module_device = float_module.weight.device
    quantized_torch_dtype = _normalize_dtype(None, quantize_device)

    if smooth_scales is not None and context.precision in ("w1a4", "w2a4", "w3a4"):
      smooth_scale, _ = smooth_scales
      # Packed A4 uses _quantize_linear instead of the W4A4 quantizer. Few-shot has already
      # resolved the activation-derived smooth vector, so pass it through directly.
      from .wNa4 import _quantize_linear
      bits = {"w1a4": 1, "w2a4": 2, "w3a4": 3}[context.precision]
      quantized_module = _quantize_linear(
        float_module,
        bits,
        rank=context.rank,
        smooth_factor=smooth_scale,
        torch_dtype=quantized_torch_dtype,
        device=quantize_device,
        calibrate_precision=context.svdq_kwargs["calibrate_precision"],
        stages=int(context.svdq_kwargs["packed_a4_stages"]),
        inner_group=int(context.svdq_kwargs["packed_a4_inner_group"]),
      )
    elif smooth_scales is not None and context.precision in ("fp8", "w8a8"):
      smooth_scale, _ = smooth_scales
      from .wNa8 import SVDQW8A8Linear

      quantized_module = SVDQW8A8Linear.from_linear(
        float_module,
        rank=context.rank,
        smooth_factor=smooth_scale,
        torch_dtype=quantized_torch_dtype,
        device=quantize_device,
        calibrate_precision=context.svdq_kwargs["calibrate_precision"],
      )
    elif smooth_scales is not None:
      smooth_scale, smooth_scale_orig = smooth_scales
      quantized_module = _quantize_from_smooth_scale(
        float_module,
        smooth_scale,
        smooth_scale_orig=smooth_scale_orig,
        quant_type=context.quantize_config.quant_type,
        rank=context.rank,
        precision=context.precision,
        torch_dtype=quantized_torch_dtype,
        device=quantize_device,
        calibrate_precision=context.svdq_kwargs["calibrate_precision"],
        runtime_kernel=context.svdq_kwargs["runtime_kernel"],
        lora_layout=context.svdq_kwargs["lora_layout"],
        svd_refine_iters=context.svdq_kwargs["svd_refine_iters"],
        nvfp4_residual_scale_search=context.svdq_kwargs["nvfp4_residual_scale_search"],
      )
    else:
      colwise_tp_group = (target_module.runtime.tp_group
                          if _is_tp_linear(target_module, "ColumnParallelLinear")
                          and target_module.runtime.tp_size > 1 else None)
      quantized_module = _quantize_from_activation_span(
        float_module,
        activation_span,
        quant_type=context.quantize_config.quant_type,
        rank=context.rank,
        smooth_strategy=context.svdq_kwargs["smooth_strategy"],
        precision=context.precision,
        torch_dtype=quantized_torch_dtype,
        device=quantize_device,
        calibrate_precision=context.svdq_kwargs["calibrate_precision"],
        runtime_kernel=context.svdq_kwargs["runtime_kernel"],
        lora_layout=context.svdq_kwargs["lora_layout"],
        svd_refine_iters=context.svdq_kwargs["svd_refine_iters"],
        colwise_tp_group=colwise_tp_group,
        nvfp4_residual_scale_search=context.svdq_kwargs["nvfp4_residual_scale_search"],
      )

    if quantized_layer_device != quantize_device:
      quantized_module = quantized_module.to(device=quantized_layer_device)

    if _svdq_w4a4_output_replicate(module, layer_name):
      from .dtensor import SVDQW4A4ShardLinear

      if isinstance(quantized_module, SVDQW4A4ShardLinear):
        quantized_module.mark_replicate()

    if is_tp:
      target_module.replace_local_linear(quantized_module)
    elif layer_name == "":
      HookRegistry.transfer_hooks(target_module, quantized_module)
      module = quantized_module
    else:
      HookRegistry.transfer_hooks(target_module, quantized_module)
      parent, child_name = _get_parent_and_child(module, layer_name)
      setattr(parent, child_name, quantized_module)
    quantized_layer_names.append(layer_name)

    del float_module, quantized_module
    if quantize_device.type == "cuda" and (offload_quantized_layers_to_cpu
                                           or float_module_device.type != "cuda"):
      _maybe_collect_svdq_garbage(quantize_device)

  return module, quantized_layer_names


def load_svdq(
  module: nn.Module,
  quantize_config_or_path: QuantizeConfig | str,
  device: torch.device | str | None = None,
  *,
  assign_local: bool = False,
  tp_plan: dict[str, Any] | None = None,
  tp_rank: int = 0,
) -> nn.Module:
  """Load a serialized SVDQ checkpoint into a float module in place.

  :param module: Root module containing float `nn.Linear` layers that match the
    serialized checkpoint layout.
  :param quantize_config_or_path: Either a `QuantizeConfig` whose `serialize_to`
    points at an SVDQ checkpoint or a direct checkpoint path.
  :param device: Optional device for the restored quantized modules. Defaults to
    the module's inferred execution device.
  :param assign_local: Whether to load per-rank baked TP shards directly into
    local-dimension modules instead of sharding a gathered checkpoint.
  :param tp_plan: TP plan recorded by the baked per-rank checkpoint.
  :param tp_rank: Rank of the local-shard checkpoint to load.

  :returns: The module with serialized layers replaced by the matching SVDQ runtime modules.
  The return value may be a new module if the root layer itself was
  serialized and loaded.
  """

  if not isinstance(module, nn.Module):
    raise TypeError(f"Expected nn.Module, got {type(module)}.")

  resolved_load_source = _resolve_load_path(quantize_config_or_path)
  checkpoint_path = resolved_load_source.checkpoint_path
  tensors, payload = _load_serialized_checkpoint(checkpoint_path)
  quant_type = payload["quant_type"]
  rank = int(payload["rank"])
  precision = str(payload["precision"])
  tp_size_stored = int(payload.get("tp_size", 1) or 1)
  local_shard = payload.get("tp_layout") == "local_shard"
  quantized_layer_names = [
    _deserialize_layer_name(name) for name in payload.get("quantized_layer_names", [])
  ]
  svdq_kwargs = dict(payload.get("svdq_kwargs", {}))
  quant_config_snapshot = resolved_load_source.quant_config_snapshot

  if (quant_config_snapshot is not None and canonical_svdq_quant_type(
      quant_config_snapshot["quant_type"]) != canonical_svdq_quant_type(quant_type)):
    raise ValueError("The SVDQ checkpoint quant_type does not match quant_config.json: "
                     f"{quant_type} vs {quant_config_snapshot['quant_type']}.")
  if quant_config_snapshot is not None and quant_config_snapshot["rank"] != rank:
    raise ValueError("The SVDQ checkpoint rank does not match quant_config.json: "
                     f"{rank} vs {quant_config_snapshot['rank']}.")

  if isinstance(quantize_config_or_path, QuantizeConfig):
    if not quantize_config_or_path.is_svdq():
      raise ValueError(
        "load_svdq only supports QuantizeConfig entries whose quant_type starts with 'svdq'.")
    if canonical_svdq_quant_type(
        quantize_config_or_path.quant_type) != canonical_svdq_quant_type(quant_type):
      raise ValueError("The SVDQ checkpoint quant_type does not match QuantizeConfig: "
                       f"{quant_type} vs {quantize_config_or_path.quant_type}.")
    # `runtime_kernel` and `lora_layout` are pure runtime dispatch choices that do not change the
    # checkpoint tensors, so an explicit value in the user config wins over the serialized one.
    requested_svdq_kwargs = quantize_config_or_path.get_svdq_kwargs()
    for runtime_key in ("runtime_kernel", "lora_layout"):
      requested_value = requested_svdq_kwargs.get(runtime_key)
      if requested_value is None:
        continue
      serialized_value = svdq_kwargs.get(runtime_key)
      if serialized_value != requested_value:
        logger.info("Overriding the serialized SVDQ %s=%r with the requested %r.", runtime_key,
                    serialized_value, requested_value)
      svdq_kwargs[runtime_key] = requested_value
    # The override above can pair a runtime with a serialized option it forbids (for example
    # a FlashInfer runtime with a serialized `fused_mlp=True`), so the merged dictionary has to
    # clear the same cross-checks as a freshly built config.
    _validate_svdq_runtime_kwargs(svdq_kwargs, rank)

  load_device = (torch.device(device)
                 if device is not None else _infer_module_execution_device(module))
  was_training = module.training
  loaded_layer_names: list[str] = []
  for layer_name in quantized_layer_names:
    serialized_name = _serialize_layer_name(layer_name)
    layer_state_dict = {
      key.removeprefix(f"{serialized_name}."): tensor
      for key, tensor in tensors.items() if key.startswith(f"{serialized_name}.")
    }
    if not layer_state_dict:
      raise ValueError(f"No serialized tensors found for SVDQ layer {layer_name!r}.")

    target_module = _get_named_submodule(module, layer_name)
    is_tp_layer = _is_tp_linear(target_module)
    float_module = target_module.linear if is_tp_layer else target_module
    if not isinstance(float_module, nn.Linear):
      raise TypeError(
        f"Expected a float nn.Linear at {layer_name or _ROOT_LAYER_NAME} when loading SVDQ PTQ, "
        f"got {type(target_module)}.")

    torch_dtype = layer_state_dict["smooth_factor"].dtype
    if local_shard:
      if is_tp_layer:
        raise ValueError(
          "Local-shard SVDQ checkpoints load into a float shell before apply_tp_plan; "
          f"got a tensor-parallel wrapper at {layer_name!r}. Load into the compact shell and "
          "let apply_tp_plan wrap the local shards.")
      if not assign_local or tp_plan is None:
        raise ValueError("Local-shard SVDQ checkpoint requires assign_local=True and its tp_plan.")
      spec = (tp_plan.get("layers") or {}).get(layer_name)
      if spec is None:
        spec = next((fused for fused in (tp_plan.get("fused_projections") or ())
                     if fused.get("target_path") == layer_name), None)
      if spec is None:
        raise ValueError(f"Local-shard SVDQ checkpoint has no tp_plan entry for {layer_name!r}.")
      if len(spec.get("packed_blocks") or (1, )) > 1:
        raise NotImplementedError(
          "SVDQ local-shard TP checkpoints do not support packed_blocks "
          f"{spec.get('packed_blocks')!r} at {layer_name!r}; un-fuse the projection and write "
          "the checkpoint again.")
      from ...distributed.tensor_parallel.layers import local_chunk_bounds

      tp_size = max(int(tp_plan.get("tp_size", 1) or 1), 1)
      full_in = int(spec.get("full_in_features") or float_module.in_features)
      full_out = int(spec.get("full_out_features") or float_module.out_features)
      mode = str(spec.get("mode", "replicate")).lower()
      if mode in ("col", "colwise"):
        local_in, local_out = full_in, local_chunk_bounds(full_out, tp_size, tp_rank)[1]
      elif mode in ("row", "rowwise"):
        local_in, local_out = local_chunk_bounds(full_in, tp_size, tp_rank)[1], full_out
      elif mode == "replicate":
        local_in, local_out = full_in, full_out
      else:
        raise ValueError(f"Unsupported local-shard TP mode {mode!r} for {layer_name!r}.")
      if torch_dtype != torch.bfloat16:
        raise ValueError(f"SVDQ-{precision.upper()} checkpoints require BF16 LoRA/smooth tensors, "
                         f"got {torch_dtype}.")
      quantized_module = _build_local_svdq_module(
        linear_type=_svdq_local_linear_type(precision),
        precision=precision,
        in_features=local_in,
        out_features=local_out,
        rank=rank,
        bias="bias" in layer_state_dict,
        torch_dtype=torch_dtype,
        device=load_device,
        svdq_kwargs=svdq_kwargs,
      )
      quantized_module.load_state_dict(layer_state_dict, strict=True)
      _apply_identity_smooth_flag(quantized_module, svdq_kwargs, precision)
      if layer_name == "":
        HookRegistry.transfer_hooks(target_module, quantized_module)
        module = quantized_module
      else:
        HookRegistry.transfer_hooks(target_module, quantized_module)
        parent, child_name = _get_parent_and_child(module, layer_name)
        setattr(parent, child_name, quantized_module)
      loaded_layer_names.append(layer_name)
      continue
    legacy_weight = None
    legacy_tp_spec = None
    if not is_tp_layer:
      from .dtensor import SVDQW4A4ShardLinear

      legacy_weight, legacy_tp_spec = SVDQW4A4ShardLinear.resolve_local(float_module.weight)
    if is_tp_layer:
      target_tp_size = int(target_module.runtime.tp_size)
    elif legacy_tp_spec is not None:
      target_tp_size = int(legacy_tp_spec.tp_size)
    else:
      target_tp_size = 1
    # A gathered TP checkpoint stores per-rank padded shards concatenated/stacked for one fixed
    # TP degree, so its per-layer geometry only matches a target sharded with the same degree.
    if tp_size_stored > 1 and target_tp_size != tp_size_stored:
      raise ValueError(
        f"SVDQ checkpoint was saved from a tp_size={tp_size_stored} sharded module but the target "
        f"layer {layer_name or _ROOT_LAYER_NAME!r} has tp_size={target_tp_size}; load it into a "
        f"target sharded with the same degree (for example --parallel-config tp={tp_size_stored}), "
        "or write per-rank baked checkpoints and load them with "
        "load_svdq(..., assign_local=True, tp_plan=..., tp_rank=rank).")
    outer_bias = None
    if precision == "fp8" and is_tp_layer:
      if torch_dtype != torch.bfloat16:
        raise ValueError(f"SVDQ-{precision.upper()} checkpoints require BF16 LoRA/smooth tensors, "
                         f"got {torch_dtype}.")
      from .linear import SVDQW8A8Linear

      local_layer_state_dict, outer_bias = shard_tp_svdq_w8a8_state_dict(layer_state_dict,
                                                                         target_module,
                                                                         tp_gathered=tp_size_stored
                                                                         > 1)
      quantized_module = SVDQW8A8Linear(
        in_features=float_module.in_features,
        out_features=float_module.out_features,
        rank=rank,
        bias="bias" in local_layer_state_dict,
        torch_dtype=torch_dtype,
        device=load_device,
      )
    elif precision == "fp8" and legacy_tp_spec is not None:
      if torch_dtype != torch.bfloat16:
        raise ValueError(f"SVDQ-{precision.upper()} checkpoints require BF16 LoRA/smooth tensors, "
                         f"got {torch_dtype}.")
      from .dtensor import SVDQW8A8ShardLinear
      from ..shard import localize_linear

      local_linear, shard_spec = localize_linear(float_module,
                                                 getattr(module, "_tp_layer_style_flags", {}) or {},
                                                 layer_name)
      if shard_spec is None:
        raise ValueError("SVDQ-FP8 legacy TP load requires a tensor-parallel shard spec.")
      local_in = int(local_linear.in_features)
      local_out = int(local_linear.out_features)
      local_layer_state_dict, outer_bias = _shard_svdq_w8a8_state_dict(
        layer_state_dict,
        mode="colwise" if shard_spec.is_colwise else "rowwise",
        tp_size=shard_spec.tp_size,
        tp_rank=shard_spec.tp_rank,
        local_in=local_in,
        local_out=local_out,
        full_in=int(float_module.in_features),
        full_out=int(float_module.out_features),
        tp_gathered=tp_size_stored > 1,
        rowwise_outer_bias=False,
      )
      quantized_module = SVDQW8A8ShardLinear(
        in_features=local_in,
        out_features=local_out,
        rank=rank,
        bias="bias" in local_layer_state_dict,
        torch_dtype=torch_dtype,
        device=load_device,
      )
      quantized_module._init_tp_shard(shard_spec)
    elif precision in ("w4a8", "w6a6", "fp6", "w1a4", "w2a4", "w3a4") and is_tp_layer:
      if torch_dtype != torch.bfloat16:
        raise ValueError(f"SVDQ-{precision.upper()} checkpoints require BF16 LoRA/smooth tensors, "
                         f"got {torch_dtype}.")
      from .dtensor import svdq_family_for_precision

      family = svdq_family_for_precision(precision)
      shard_result = shard_tp_svdq_w4a4_state_dict(layer_state_dict, target_module, family=family)
      local_layer_state_dict, outer_bias = shard_result
      quantized_module = _build_local_svdq_module(
        linear_type=_svdq_local_linear_type(precision),
        precision=precision,
        in_features=float_module.in_features,
        out_features=float_module.out_features,
        rank=rank,
        bias="bias" in local_layer_state_dict,
        torch_dtype=torch_dtype,
        device=load_device,
        svdq_kwargs=svdq_kwargs,
      )
    elif precision in ("w4a8", "w6a6", "fp6", "w1a4", "w2a4",
                       "w3a4") and legacy_tp_spec is not None:
      if torch_dtype != torch.bfloat16:
        raise ValueError(f"SVDQ-{precision.upper()} checkpoints require BF16 LoRA/smooth tensors, "
                         f"got {torch_dtype}.")
      from ..shard import localize_linear

      shard_linear_type = _svdq_shard_linear_type(precision)
      local_linear, shard_spec = localize_linear(float_module,
                                                 getattr(module, "_tp_layer_style_flags", {}) or {},
                                                 layer_name)
      if shard_spec is None:
        raise ValueError(f"SVDQ-{precision.upper()} legacy TP load requires a shard spec.")
      local_layer_state_dict = shard_linear_type.shard_for_load(layer_state_dict, shard_spec)
      quantized_module = _build_local_svdq_module(
        linear_type=shard_linear_type,
        precision=precision,
        in_features=int(local_linear.in_features),
        out_features=int(local_linear.out_features),
        rank=rank,
        bias="bias" in local_layer_state_dict,
        torch_dtype=torch_dtype,
        device=load_device,
        svdq_kwargs=svdq_kwargs,
      )
      quantized_module._init_tp_shard(shard_spec)
    elif precision in ("fp8", "w4a8", "w6a6", "fp6", "w1a4", "w2a4", "w3a4"):
      if precision == "fp8":
        from .linear import SVDQW8A8Linear

        linear_type = SVDQW8A8Linear
      elif precision == "w4a8":
        from .linear import SVDQW4A8Linear

        linear_type = SVDQW4A8Linear
      elif precision in ("w6a6", "fp6"):
        from .linear import SVDQW6A6Linear

        linear_type = SVDQW6A6Linear
      else:
        from .linear import SVDQW1A4Linear
        from .linear import SVDQW2A4Linear
        from .linear import SVDQW3A4Linear

        linear_type = {
          "w1a4": SVDQW1A4Linear,
          "w2a4": SVDQW2A4Linear,
          "w3a4": SVDQW3A4Linear
        }[precision]
      if torch_dtype != torch.bfloat16:
        raise ValueError(f"SVDQ-{precision.upper()} checkpoints require BF16 LoRA/smooth tensors, "
                         f"got {torch_dtype}.")
      constructor_kwargs = {
        "stages": int(svdq_kwargs.get("packed_a4_stages", 2)),
        "inner_group": int(svdq_kwargs.get("packed_a4_inner_group", 4)),
      } if precision in ("w1a4", "w2a4", "w3a4") else {}
      quantized_module = linear_type(
        in_features=float_module.in_features,
        out_features=float_module.out_features,
        rank=rank,
        bias=float_module.bias is not None,
        torch_dtype=torch_dtype,
        device=load_device,
        **constructor_kwargs,
      )
      local_layer_state_dict = layer_state_dict
    elif is_tp_layer:
      local_layer_state_dict, outer_bias = shard_tp_svdq_w4a4_state_dict(
        layer_state_dict, target_module)
      quantized_module = SVDQW4A4Linear(
        in_features=float_module.in_features,
        out_features=float_module.out_features,
        rank=rank,
        bias="bias" in local_layer_state_dict,
        precision=precision,
        runtime_kernel=svdq_kwargs["runtime_kernel"],
        lora_layout=svdq_kwargs.get("lora_layout"),
        torch_dtype=torch_dtype,
        device=load_device,
      )
    elif legacy_tp_spec is not None:
      from .dtensor import SVDQW4A4ShardLinear

      local_layer_state_dict = SVDQW4A4ShardLinear.shard_for_load(layer_state_dict, legacy_tp_spec)
      quantized_module = SVDQW4A4ShardLinear(
        in_features=int(legacy_weight.shape[1]),
        out_features=int(legacy_weight.shape[0]),
        rank=rank,
        bias=float_module.bias is not None,
        precision=precision,
        runtime_kernel=svdq_kwargs["runtime_kernel"],
        lora_layout=svdq_kwargs.get("lora_layout"),
        torch_dtype=torch_dtype,
        device=load_device,
        tp_spec=legacy_tp_spec,
      )
      if _svdq_w4a4_output_replicate(module, layer_name):
        quantized_module.mark_replicate()
    else:
      local_layer_state_dict = layer_state_dict
      quantized_module = SVDQW4A4Linear.from_linear(
        float_module,
        rank=rank,
        precision=precision,
        runtime_kernel=svdq_kwargs["runtime_kernel"],
        lora_layout=svdq_kwargs.get("lora_layout"),
        torch_dtype=torch_dtype,
        device=load_device,
      )
    quantized_module.load_state_dict(local_layer_state_dict, strict=True)
    if precision in ("fp8", "w8a8"):
      _apply_identity_smooth_flag(quantized_module, svdq_kwargs, precision)
    if outer_bias is not None:
      target_module.bias = nn.Parameter(outer_bias.to(device=load_device, dtype=torch_dtype),
                                        requires_grad=False)

    if is_tp_layer:
      target_module.replace_local_linear(quantized_module)
    elif layer_name == "":
      HookRegistry.transfer_hooks(target_module, quantized_module)
      module = quantized_module
    else:
      HookRegistry.transfer_hooks(target_module, quantized_module)
      parent, child_name = _get_parent_and_child(module, layer_name)
      setattr(parent, child_name, quantized_module)
    loaded_layer_names.append(layer_name)

  if svdq_kwargs.get("fused_mlp", False):
    from .passes import apply_passes
    if module.training:
      module.eval()
    apply_passes(module)
    module.train(was_training)
    from ...caching.v2.installer import verify_dispatch_wrappers
    verify_dispatch_wrappers(module)

  _attach_quantization_metadata(
    module,
    quant_type=quant_type,
    quantized_layer_names=loaded_layer_names,
    exclude_layers=(list(quantize_config_or_path.exclude_layers or []) if isinstance(
      quantize_config_or_path, QuantizeConfig) else list((quant_config_snapshot or {}).get(
        "exclude_layers", getattr(module, "_exclude_layers", [])))),
    svdq_kwargs=svdq_kwargs,
    checkpoint_path=checkpoint_path,
    quantize_config=(quantize_config_or_path
                     if isinstance(quantize_config_or_path, QuantizeConfig) else None),
  )
  if getattr(module, "_cache_dit_normalization", None) is not None:
    from ...normalization.pipeline import sync_normalization_record

    sync_normalization_record(module, reason="svdq_load")
  module.train(was_training)
  _log_load_summary(
    module=module,
    quant_type=quant_type,
    rank=rank,
    loaded_layer_names=loaded_layer_names,
    checkpoint_path=checkpoint_path,
    svdq_kwargs=svdq_kwargs,
    verbose=isinstance(quantize_config_or_path, QuantizeConfig) and quantize_config_or_path.verbose,
  )
  return module


__all__ = ["load_svdq", "SVDQPTQCalibrator"]
