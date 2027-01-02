"""Pure-local quantization helpers for TorchAO and cache-dit native checkpoints under TP.

This module serves the native zero-DTensor TP runtime (`TensorParallelLinear`); the default legacy
PyTorch DTensor TP path uses ``quantization/native_shard.py`` for its native checkpoint
dequantize/requantize entry points.
"""

import dataclasses
import fnmatch
import functools
import re
import types
from collections.abc import Callable, Iterator
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass
class ShardSpec:
  """TP placement of a quantized linear whose weight is a local shard."""

  mesh: object
  tp_size: int
  tp_rank: int
  mode: str
  input_replicate: bool = False
  output_replicate: bool = False
  full_in_features: int = 0
  full_out_features: int = 0

  @property
  def group(self):
    return self.mesh.get_group()

  @property
  def is_colwise(self) -> bool:
    return self.mode == "col"

  @property
  def is_rowwise(self) -> bool:
    return self.mode == "row"

  @property
  def is_replicate(self) -> bool:
    return self.mode == "replicate"


class TpShardLinearMixin:
  """Protocol mixin for legacy DTensor-localized quantized TP layers."""

  _cache_dit_tp_spec: ShardSpec
  _overlap_plan: int | dict[int, int] | None

  def _init_tp_shard(self, spec: ShardSpec) -> None:
    self._cache_dit_tp_spec = spec
    self._overlap_plan = None

  def tp_overlap_spec(self) -> tuple[int, int, str] | None:
    return None

  def is_tp_overlap_active(self) -> bool:
    return self._overlap_plan is not None

  def bind_tp_overlap(self, plan: int | dict[int, int]) -> Callable[[], None]:
    self._overlap_plan = plan

    def _detach() -> None:
      self._overlap_plan = None

    return _detach

  def _active_overlap_plan(self, rows: int) -> int | None:
    plan = self._overlap_plan
    return plan.get(rows) if isinstance(plan, dict) else plan


def spec_from_dtensor(
  weight: "torch.distributed.tensor.DTensor",
  full_in_features: int,
  full_out_features: int,
  input_replicate: bool = False,
  output_replicate: bool = False,
) -> ShardSpec:
  placement = weight.placements[0]
  if placement.is_shard(0):
    mode = "col"
  elif placement.is_shard(1):
    mode = "row"
  elif placement.is_replicate():
    mode = "replicate"
  else:
    raise NotImplementedError(
      f"Quantized TP supports Shard(0), Shard(1) or Replicate weights, got {placement}.")
  mesh = weight.device_mesh
  return ShardSpec(
    mesh=mesh,
    tp_size=mesh.size(),
    tp_rank=mesh.get_local_rank(),
    mode=mode,
    input_replicate=input_replicate,
    output_replicate=output_replicate,
    full_in_features=full_in_features,
    full_out_features=full_out_features,
  )


def _all_gather_last_dim(tensor: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
  parts = [
    torch.empty_like(tensor, memory_format=torch.contiguous_format) for _ in range(spec.tp_size)
  ]
  dist.all_gather(parts, tensor.contiguous(), group=spec.group)
  return torch.cat(parts, dim=-1)


def slice_rowwise_input(x: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
  """Return the rank-local input slice for a rowwise TP shard."""
  from ..distributed.tensor_parallel.layers import require_non_empty_local_chunk
  from torch.distributed.tensor import DTensor

  local_x = x.to_local() if isinstance(x, DTensor) else x
  if local_x.shape[-1] == spec.full_in_features:
    start, end = require_non_empty_local_chunk(spec.full_in_features, spec.tp_size, spec.tp_rank)
    return local_x[..., start:end]
  return local_x


def prepare_non_rowwise_input(x: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
  """Unwrap DTensor and all-gather sharded activations for colwise/replicate shards."""
  from torch.distributed.tensor import DTensor

  local_x = x.to_local() if isinstance(x, DTensor) else x
  if local_x.shape[-1] != spec.full_in_features:
    return _all_gather_last_dim(local_x, spec)
  return local_x


def finalize_non_rowwise_output(out: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
  """All-gather colwise shard outputs when the TP style requests Replicate output."""
  if spec.is_colwise and spec.output_replicate:
    return _all_gather_last_dim(out, spec)
  return out


def _local_shard_forward(self, x: torch.Tensor) -> torch.Tensor:
  spec: ShardSpec = self._cache_dit_tp_spec
  if spec.is_rowwise:
    local_x = slice_rowwise_input(x, spec).contiguous()
    out = F.linear(local_x, self.weight, None)
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    return out if self.bias is None else out + self.bias

  local_x = prepare_non_rowwise_input(x, spec)
  out = F.linear(local_x, self.weight, self.bias)
  return finalize_non_rowwise_output(out, spec)


def resolve_style_flags(style_flags: dict, name: str) -> tuple[bool, bool]:
  """Resolve ``(input_replicate, output_replicate)`` for an absolute module path."""
  matched = None
  for key in style_flags:
    if name == key or name.endswith(f".{key}"):
      if matched is None or len(key) > len(matched):
        matched = key
  if matched is None:
    return False, False
  return style_flags[matched]


def resolve_local_weight(
  module: torch.nn.Module,
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor], Optional[ShardSpec]]]:
  """Return the local bf16 shard of a DTensor weight, or ``None`` for plain weights."""
  from torch.distributed.tensor import DTensor

  weight = getattr(module, "weight", None)
  if not isinstance(weight, DTensor):
    return None
  full_in = getattr(module, "in_features", 0)
  full_out = getattr(module, "out_features", 0)
  spec = spec_from_dtensor(weight, full_in, full_out)
  local_w = weight.to_local().contiguous()
  bias = getattr(module, "bias", None)
  local_b = None
  if bias is not None:
    local_b = bias.to_local().contiguous() if isinstance(bias, DTensor) else bias.contiguous()
  return local_w, local_b, spec


def localize_linear(
  linear: torch.nn.Linear,
  style_flags: dict[str, tuple[bool, bool]],
  full_name: str,
) -> tuple[torch.nn.Linear, ShardSpec | None]:
  """Return a rank-local ``nn.Linear`` shell and its ``ShardSpec`` when ``linear`` is sharded."""
  resolved = resolve_local_weight(linear)
  if resolved is None:
    return linear, None
  local_weight, local_bias, spec = resolved
  local = torch.nn.Linear(
    local_weight.shape[1],
    local_weight.shape[0],
    bias=False,
    device="meta",
  )
  local.weight = torch.nn.Parameter(local_weight, requires_grad=False)
  if local_bias is not None:
    local.bias = torch.nn.Parameter(local_bias, requires_grad=False)
  if spec.tp_size <= 1:
    return local, None
  spec.input_replicate, spec.output_replicate = resolve_style_flags(style_flags, full_name)
  return local, spec


def clear_tp_hooks(module: torch.nn.Module) -> None:
  """Remove the hooks ``distribute_module`` installed on a tensor-parallel layer."""
  for attr in (
      "_forward_pre_hooks",
      "_forward_hooks",
      "_backward_pre_hooks",
      "_backward_hooks",
      "_full_backward_hooks",
      "_state_dict_hooks",
      "_load_state_dict_pre_hooks",
  ):
    hooks = getattr(module, attr, None)
    if isinstance(hooks, dict):
      hooks.clear()


def install_sharded_linear(module: torch.nn.Module, spec: ShardSpec) -> None:
  """Run ``module`` as a local quantized shard with explicit TP collectives."""
  previous = getattr(module, "forward", None)
  if previous is not None and getattr(previous, "__func__",
                                      None) not in (torch.nn.Linear.forward, None):
    logger.warning(
      "Overriding a patched forward on a quantized TP layer (%s); check that no CP/offload hook "
      "depends on it.", module.__class__.__name__)
  clear_tp_hooks(module)
  module._cache_dit_tp_spec = spec
  module.forward = types.MethodType(_local_shard_forward, module)


def has_tp_sharded_weights(module: torch.nn.Module) -> bool:
  """Return whether a module holds TP-local sharded weights or TP wrapper layers.

  Covers native zero-DTensor ``TensorParallelLinear`` wrappers, legacy ``TpShardLinearMixin``
  modules, localized layers carrying ``_cache_dit_tp_spec``, SVDQ ``_tp_spec`` shard modules,
  and unlocalized parameters/buffers that are sharded (non-Replicate) DTensor instances.

  :param module: Root module to inspect.
  :returns: ``True`` when TP sharding is present; ``False`` for replicated/unsharded modules.
  """
  from ..distributed.tensor_parallel.layers import TensorParallelLinear
  from torch.distributed.tensor import DTensor, Shard

  def _spec_is_sharded(spec: object) -> bool:
    if spec is None:
      return False
    tp_size = getattr(spec, "tp_size", None)
    if not (isinstance(tp_size, int) and tp_size > 1):
      return False
    if getattr(spec, "mode", None) == "replicate":
      return False
    placement = getattr(spec, "placement", None)
    if placement is not None and hasattr(placement, "is_replicate") and placement.is_replicate():
      return False
    return True

  for sub in module.modules():
    if isinstance(sub, TensorParallelLinear):
      return True
    spec = getattr(sub, "_cache_dit_tp_spec", None)
    if spec is None:
      spec = getattr(sub, "_tp_spec", None)
    if spec is not None:
      if _spec_is_sharded(spec):
        return True
    elif isinstance(sub, TpShardLinearMixin):
      return True
  for _, value in list(module.named_parameters()) + list(module.named_buffers()):
    if isinstance(value, DTensor) and value.device_mesh.size() > 1:
      placements = getattr(value, "placements", None)
      if placements is None or any(isinstance(p, Shard) for p in placements):
        return True
  return False


def _restore_fused_mlp_forwards(module: torch.nn.Module) -> int:
  """Undo native fused-MLP forward patches before replacing quantized layers."""
  restored = 0
  for submodule in module.modules():
    for prefix in ("fp8", "fp4"):
      original = getattr(submodule, f"_{prefix}_original_forward", None)
      if original is None:
        continue
      submodule.forward = original
      delattr(submodule, f"_{prefix}_original_forward")
      restored += 1
  for prefix in ("fp8", "fp4"):
    if hasattr(module, f"_{prefix}_fused_mlp_targets"):
      delattr(module, f"_{prefix}_fused_mlp_targets")
    if hasattr(module, f"_{prefix}_fused_mlp_skipped"):
      delattr(module, f"_{prefix}_fused_mlp_skipped")
  return restored


def dequantize_native_weights(module: torch.nn.Module) -> int:
  """Replace native FP8/NVFP4 modules with dense bf16 ``nn.Linear`` layers.

  The original packed buffers are captured on ``module`` so
  :func:`requantize_native_shards` can slice them directly after the native TP plan shards the
  dense weights, avoiding a second local quantization.

  :param module: Transformer whose native quantized layers should be densified.
  :returns: Number of replaced modules.
  """
  from .fp4.linear import NVFP4Linear
  from .fp8.linear import QW8A8Linear
  from ..distributed.tensor_parallel.sharding import replace_submodule
  from .native_shard import _capture_packed_source
  from .native_shard import _store_packed_sources

  _restore_fused_mlp_forwards(module)
  _store_packed_sources(module, {})
  replaced = 0
  records = {}
  for name, child in list(module.named_modules()):
    if not name or not isinstance(child, (QW8A8Linear, NVFP4Linear)):
      continue
    dense_weight = child.dequantize_weight()
    dense = torch.nn.Linear(
      child.in_features,
      child.out_features,
      bias=child.bias is not None,
      device=dense_weight.device,
      dtype=torch.bfloat16,
    )
    with torch.no_grad():
      dense.weight.copy_(dense_weight)
      if child.bias is not None:
        dense.bias.copy_(child.bias[:child.out_features])
    is_fp8 = isinstance(child, QW8A8Linear)
    weight_only = bool(getattr(child, "weight_only", False))
    kind = ("fp8" if is_fp8 else "fp4") + ("_wo" if weight_only else "")
    mode = child.mode if is_fp8 and not weight_only else None
    dense._cache_dit_native_kind = kind
    dense._cache_dit_native_mode = mode
    if not isinstance(child, TpShardLinearMixin):
      source = _capture_packed_source(child, kind, mode)
      if source is not None:
        records[name] = source
    replace_submodule(module, name, dense)
    replaced += 1
  _store_packed_sources(module, records)
  return replaced


def reject_tp_sp_per_tensor_fp8(layer: torch.nn.Module, mode: str) -> None:
  """Fail fast when a sequence-parallel TP layer is assigned per-tensor FP8."""
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  if (mode == "per_tensor" and isinstance(layer, TensorParallelLinear)
      and (layer.layout.input_layout == "shard_seq" or layer.layout.output_layout == "shard_seq")):
    from ..distributed.config import validate_tp_compatibility

    validate_tp_compatibility(tp_sequence_parallel=True, quant_type="float8_per_tensor")


def _is_fused_tp_layer(layer: torch.nn.Module) -> bool:
  """Return whether a native TP wrapper represents a fused or multi-block projection.

  :param layer: Candidate ``TensorParallelLinear`` wrapper.
  :returns: ``True`` when the wrapper merges multiple projections or packed blocks.
  """
  shard_spec = getattr(layer, "shard_spec", None)
  if tuple(getattr(shard_spec, "packed_blocks", (1, ))) != (1, ):
    return True
  if len(getattr(layer, "_source_layer_names", ())) > 1:
    return True
  return hasattr(layer, "_source_out_features")


def requantize_native_shards(module: torch.nn.Module) -> int:
  """Re-quantize rank-local bf16 shards of densified native FP8/NVFP4 layers.

  Layers captured by :func:`dequantize_native_weights` reuse their original packed buffers by
  direct slicing when the TP split is lossless; unsupported shapes fall back to local
  re-quantization with one aggregated warning.

  :param module: Transformer whose layers were passed through
    :func:`dequantize_native_weights` and then sharded by the native TP plan.
  :returns: Number of re-quantized modules.
  """
  from .fp4.linear import NVFP4Linear
  from .fp4.linear import NVFP4WeightOnlyLinear
  from .fp4.passes import apply_fused_mlp_passes as apply_fp4_fused_mlp_passes
  from .fp8.linear import QW8A8Linear
  from .fp8.linear import QW8A16Linear
  from .fp8.passes import apply_fused_mlp_passes as apply_fp8_fused_mlp_passes
  from ..distributed.tensor_parallel.layers import TensorParallelLinear
  from ..distributed.tensor_parallel.sharding import replace_submodule
  from .native_shard import _build_packed_module
  from .native_shard import _FALLBACK_FUSED
  from .native_shard import _FALLBACK_MISSING_RECORD
  from .native_shard import _FALLBACK_UNSUPPORTED
  from .native_shard import _FALLBACK_WEIGHT_MISMATCH
  from .native_shard import _packed_local_matches_dense
  from .native_shard import _SLICE_COLUMN
  from .native_shard import _SLICE_FULL
  from .native_shard import _SLICE_REPLICATE
  from .native_shard import _SLICE_ROW
  from .native_shard import _slice_packed_tensors
  from .native_shard import _take_packed_sources
  from .native_shard import _warn_packed_fallback

  replaced = 0
  sharded = False
  config = getattr(module, "_quantize_config", None)
  weight_scale_search = ((config.get_fp4_kwargs().get("weight_scale_search", "rtn")
                          if config is not None and hasattr(config, "get_fp4_kwargs") else "rtn"))
  records = _take_packed_sources(module)
  fallback_reasons: dict[str, list[str]] = {}
  for name, child in list(module.named_modules()):
    kind = getattr(child, "_cache_dit_native_kind", None) if name else None
    if kind is None:
      continue
    is_tp = isinstance(child, TensorParallelLinear)
    if kind == "fp8":
      reject_tp_sp_per_tensor_fp8(child, child._cache_dit_native_mode)
    source = child.linear if is_tp else child
    quantized = None
    fallback_reason = None
    record = records.get(name)
    if record is not None:
      mode = getattr(child, "_cache_dit_native_mode", None)
      if record.kind != kind or (kind == "fp8" and record.mode != mode):
        fallback_reason = _FALLBACK_UNSUPPORTED
      else:
        if is_tp:
          if _is_fused_tp_layer(child):
            fallback_reason = _FALLBACK_FUSED
          else:
            slice_mode = {
              "colwise": _SLICE_COLUMN,
              "rowwise": _SLICE_ROW,
              "replicate": _SLICE_REPLICATE,
            }.get(child.shard_spec.mode)
            tp_size, tp_rank = child.runtime.tp_size, child.runtime.tp_rank
            if slice_mode is None:
              fallback_reason = _FALLBACK_UNSUPPORTED
        else:
          slice_mode = _SLICE_FULL
          tp_size, tp_rank = 1, 0
        if fallback_reason is None:
          local_out, local_in = source.weight.shape
          local, reason = _slice_packed_tensors(record,
                                                slice_mode=slice_mode,
                                                tp_size=tp_size,
                                                tp_rank=tp_rank,
                                                local_out=local_out,
                                                local_in=local_in)
          if local is None:
            fallback_reason = reason
          elif not _packed_local_matches_dense(record, local, source.weight):
            fallback_reason = _FALLBACK_WEIGHT_MISMATCH
          else:
            quantized = _build_packed_module(record,
                                             local,
                                             source_bias=getattr(source, "bias", None),
                                             device=source.weight.device,
                                             shard_spec=None)
            if quantized is None:
              fallback_reason = _FALLBACK_UNSUPPORTED
    elif records:
      fallback_reason = (_FALLBACK_FUSED
                         if is_tp and _is_fused_tp_layer(child) else _FALLBACK_MISSING_RECORD)
    if quantized is None:
      if fallback_reason is not None:
        fallback_reasons.setdefault(fallback_reason, []).append(name)
      if kind == "fp8":
        quantized = QW8A8Linear.from_linear(source, child._cache_dit_native_mode)
      elif kind == "fp8_wo":
        quantized = QW8A16Linear.from_linear(source)
      elif kind == "fp4":
        quantized = NVFP4Linear.from_linear(source, weight_scale_search=weight_scale_search)
      elif kind == "fp4_wo":
        quantized = NVFP4WeightOnlyLinear.from_linear(source,
                                                      weight_scale_search=weight_scale_search)
      else:
        raise ValueError(f"Unknown native quantization kind {kind!r} at {name!r}.")
    if is_tp:
      child.replace_local_linear(quantized)
      delattr(child, "_cache_dit_native_kind")
      delattr(child, "_cache_dit_native_mode")
      sharded = True
      replaced += 1
      continue
    replace_submodule(module, name, quantized)
    replaced += 1

  _warn_packed_fallback(fallback_reasons)
  if config is not None and config.fp8_fused_mlp:
    module._fp8_fused_mlp_targets = apply_fp8_fused_mlp_passes(module)
  if config is not None and config.fp4_fused_mlp:
    if sharded:
      logger.debug("Applying FP4 fused MLP passes to native TP-sharded layers.")
    module._fp4_fused_mlp_targets = apply_fp4_fused_mlp_passes(module)
  if replaced:
    module._is_quantized = True
  return replaced


def is_torchao_quantized_weight(weight: object) -> bool:
  """Whether ``weight`` is a TorchAO inference tensor subclass."""
  return type(weight).__module__.startswith("torchao") and hasattr(weight, "dequantize")


def dequantize_torchao_weights(module: torch.nn.Module) -> int:
  """Replace quantized TorchAO linear weights with dense bf16 parameters."""
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  count = 0
  for submodule in module.modules():
    if isinstance(submodule, TensorParallelLinear):
      continue
    weight = getattr(submodule, "weight", None)
    if not is_torchao_quantized_weight(weight):
      continue
    dense = weight.dequantize()
    dtype = getattr(weight, "orig_dtype", dense.dtype)
    submodule.weight = torch.nn.Parameter(dense.to(dtype=dtype).contiguous(), requires_grad=False)
    if hasattr(submodule, "_is_inner_quantized"):
      del submodule._is_inner_quantized
    count += 1
  return count


def _full_name(prefix: str, local_name: str) -> str:
  return f"{prefix}.{local_name}" if prefix and local_name else (local_name or prefix)


def iter_quantizable_linears(
  region: torch.nn.Module,
  prefix: str,
  seen_linears: set[int],
) -> Iterator[tuple[str, str, torch.nn.Module, torch.nn.Linear, tuple[str, ...]]]:
  """Yield ``(local_name, full_name, target, inner_linear, candidate_names)`` once per linear.

  PEFT LoRA adapter factors (the ``lora_A``/``lora_B``/``lora_embedding_*`` modules under a
  structural LoRA wrapper) are never yielded: only the wrapper's ``base_layer`` stays a candidate,
  with names such as ``transformer_blocks.0.attn.to_q.base_layer``. Substring patterns like
  ``to_q`` still match that name, while explicit ``@glob``/``=regex`` patterns have to include
  ``.base_layer``.
  """
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  lora_factor_ids = collect_lora_factor_module_ids(region)
  for local_name, child in list(region.named_modules()):
    is_tp = isinstance(child, TensorParallelLinear)
    inner = child.linear if is_tp else child
    if (not isinstance(inner, torch.nn.Linear) or id(inner) in lora_factor_ids
        or id(inner) in seen_linears):
      continue
    seen_linears.add(id(inner))
    full_name = _full_name(prefix, local_name)
    candidate_names = (full_name, *child._source_layer_names) if is_tp else (full_name, )
    yield local_name, full_name, child, inner, candidate_names


_LORA_ADAPTER_FACTOR_CONTAINERS = (
  "lora_A",
  "lora_B",
  "lora_embedding_A",
  "lora_embedding_B",
)


def is_peft_lora_wrapper(module: torch.nn.Module) -> bool:
  """Return whether ``module`` is a PEFT LoRA tuner wrapper, identified by structure only.

  The predicate reads ``nn.Module._modules`` only, so it never imports ``peft``: a LoRA wrapper
  owns a ``base_layer`` module plus ``lora_A`` and ``lora_B`` module dictionaries.

  :param module: Candidate submodule.
  :returns: True when ``module`` has the structural shape of a PEFT LoRA wrapper.
  """

  if not isinstance(module, torch.nn.Module):
    return False
  children = module._modules
  return (isinstance(children.get("base_layer"), torch.nn.Module)
          and isinstance(children.get("lora_A"), torch.nn.ModuleDict)
          and isinstance(children.get("lora_B"), torch.nn.ModuleDict))


def collect_lora_factor_module_ids(module: torch.nn.Module) -> set[int]:
  """Return the ``id`` of every module under a PEFT LoRA wrapper's adapter-factor containers.

  ``base_layer`` is never included: only the adapter factors (``lora_A``, ``lora_B`` and any
  ``lora_embedding_A``/``lora_embedding_B`` modules) must keep their original precision.

  :param module: Root module to scan.
  :returns: Set of ``id()`` values for adapter-factor modules.
  """

  factor_ids: set[int] = set()
  for child in module.modules():
    if not is_peft_lora_wrapper(child):
      continue
    for container_name in _LORA_ADAPTER_FACTOR_CONTAINERS:
      container = child._modules.get(container_name)
      if not isinstance(container, torch.nn.Module):
        continue
      factor_ids.add(id(container))
      factor_ids.update(id(sub) for sub in container.modules())
  return factor_ids


def lora_factor_module_names(module: torch.nn.Module, prefix: str = "") -> set[str]:
  """Return full names of every module under a PEFT LoRA wrapper's adapter-factor containers.

  Names follow the :func:`iter_quantizable_linears` convention (``prefix.local_name``), so they can
  be compared directly with ``only_layers`` entries.

  :param module: Region or root module to scan.
  :param prefix: Region prefix prepended to local names.
  :returns: Full names of the factor containers and their submodules.
  """

  names: set[str] = set()
  for local_name, child in module.named_modules():
    if not is_peft_lora_wrapper(child):
      continue
    base = _full_name(prefix, local_name)
    for container_name in _LORA_ADAPTER_FACTOR_CONTAINERS:
      container = child._modules.get(container_name)
      if not isinstance(container, torch.nn.Module):
        continue
      container_path = f"{base}.{container_name}" if base else container_name
      names.add(container_path)
      for sub_name, _ in container.named_modules():
        if sub_name:
          names.add(f"{container_path}.{sub_name}")
  return names


def has_peft_lora_wrapper(module: torch.nn.Module) -> bool:
  """Return whether any submodule of ``module`` is a PEFT LoRA wrapper.

  :param module: Root module to scan.
  :returns: True when at least one structural LoRA wrapper exists.
  """

  return any(is_peft_lora_wrapper(child) for child in module.modules())


@functools.lru_cache(maxsize=512)
def _compile_plan_regex(pattern: str) -> re.Pattern[str]:
  """Compile and cache one ``=pattern`` precision-plan regular expression.

  :param pattern: Regular expression body without the leading ``=``.
  :returns: The compiled regular expression.
  """
  return re.compile(pattern)


def _pattern_matches(pattern: str, candidate_names: str | tuple[str, ...]) -> bool:
  """Return whether one precision-plan pattern matches any candidate layer name.

  ``@body`` uses case-sensitive glob matching (``fnmatchcase``), ``=body`` uses a full
  regular-expression match (``re.fullmatch``), and every other pattern keeps the substring
  semantics exactly as before.

  :param pattern: Raw precision-plan key, including any ``@`` or ``=`` opt-in prefix.
  :param candidate_names: Full layer name or tuple of candidate names including TP aliases.
  :returns: ``True`` when the pattern matches at least one candidate name.
  :raises ValueError: For an empty ``@``/``=`` body or an invalid ``=`` regex body.
  """
  names = (candidate_names, ) if isinstance(candidate_names, str) else tuple(candidate_names)
  if pattern.startswith("@"):
    body = pattern[1:]
    if not body:
      raise ValueError("precision_plan glob pattern '@' must be followed by a pattern body.")
    return any(fnmatch.fnmatchcase(name, body) for name in names)
  if pattern.startswith("="):
    body = pattern[1:]
    if not body:
      raise ValueError("precision_plan regex pattern '=' must be followed by a pattern body.")
    try:
      compiled = _compile_plan_regex(body)
    except re.error as exc:
      raise ValueError(f"Invalid precision_plan regex pattern {pattern!r}: {exc}.") from exc
    return any(compiled.fullmatch(name) is not None for name in names)
  return any(pattern in name for name in names)


def _resolve_plan_type_for_names(
  candidate_names: str | tuple[str, ...],
  base_type: str,
  precision_plan: dict[str, str] | None,
) -> tuple[str, list[str], list[tuple[str, str]]]:
  """Resolve one layer's planned quantization type with longest-pattern priority.

  ``@glob`` and ``=regex`` patterns opt in to glob/fullmatch matching; all other patterns keep
  substring matching. Longest-match priority and equal-length conflicts compare the raw key
  string length, including any prefix character.

  :param candidate_names: Layer full name or tuple of candidate names including TP aliases.
  :param base_type: Fallback quantization type when no pattern matches.
  :param precision_plan: Pattern-to-quantization-type mapping, or ``None``.
  :returns: ``(quant_type, matched_patterns, conflicts)`` where ``conflicts`` lists the
    equal-length longest patterns that matched with different quantization types.
  """
  names = (candidate_names, ) if isinstance(candidate_names, str) else tuple(candidate_names)
  plan = precision_plan or {}
  matches = [(pattern, qtype.strip().lower()) for pattern, qtype in plan.items()
             if _pattern_matches(pattern, names)]
  matched_patterns = [pattern for pattern, _ in matches]
  if not matches:
    return base_type, matched_patterns, []
  max_len = max(len(pattern) for pattern, _ in matches)
  top = [(pattern, qtype) for pattern, qtype in matches if len(pattern) == max_len]
  if len({qtype for _, qtype in top}) > 1:
    return base_type, matched_patterns, top
  return top[0][1], matched_patterns, []


def resolve_layer_quant_type(
  full_name: str | tuple[str, ...],
  base_type: str,
  precision_plan: dict[str, str] | None,
) -> str:
  """Resolve the effective quantization type for one layer using longest pattern match.

  :param full_name: Layer full name or tuple of candidate names including TP aliases.
  :param base_type: Fallback quantization type when no pattern matches.
  :param precision_plan: Pattern-to-quantization-type mapping, or ``None``.
  :returns: The resolved quantization type.
  :raises ValueError: When equal-length patterns resolve the layer to different types.
  """
  quant_type, _matched, conflicts = _resolve_plan_type_for_names(full_name, base_type,
                                                                 precision_plan)
  if conflicts:
    layer = full_name if isinstance(full_name,
                                    str) else (full_name[0] if full_name else "<unknown>")
    raise ValueError(f"Conflicting precision_plan patterns for layer {layer!r}: {conflicts}; "
                     "use different pattern lengths to set priority.")
  return quant_type


__all__ = [
  "ShardSpec",
  "TpShardLinearMixin",
  "clear_tp_hooks",
  "collect_lora_factor_module_ids",
  "dequantize_native_weights",
  "dequantize_torchao_weights",
  "finalize_non_rowwise_output",
  "has_peft_lora_wrapper",
  "install_sharded_linear",
  "is_peft_lora_wrapper",
  "is_torchao_quantized_weight",
  "iter_quantizable_linears",
  "localize_linear",
  "lora_factor_module_names",
  "prepare_non_rowwise_input",
  "reject_tp_sp_per_tensor_fp8",
  "requantize_native_shards",
  "resolve_layer_quant_type",
  "resolve_local_weight",
  "resolve_style_flags",
  "slice_rowwise_input",
  "spec_from_dtensor",
]
