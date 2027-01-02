"""Cross-backend native precision-plan routing for cache-dit quantization.

The native FP8 and NVFP4 backends each accept only their own quant_type family.
When a ``precision_plan`` mixes both families (or ``auto_precision`` resolves a
mixed plan), this module partitions the eligible linear layers by exact full name
and invokes each backend with an ``only_layers`` allowlist so every layer is
quantized exactly once with its target family.
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..logger import init_logger
from .config import (
  QuantizeConfig,
  _CACHE_DIT_FP8_TYPES,
  _CACHE_DIT_FP8_WEIGHT_ONLY_TYPES,
  _CACHE_DIT_NATIVE_TYPES,
  _CACHE_DIT_NVFP4_TYPES,
)

logger = init_logger(__name__)

_FP8_FAMILY_TYPES = _CACHE_DIT_FP8_TYPES | _CACHE_DIT_FP8_WEIGHT_ONLY_TYPES
_NVFP4_FAMILY_TYPES = _CACHE_DIT_NVFP4_TYPES


@dataclass(frozen=True)
class LayerMeta:
  """Lightweight metadata for one eligible linear layer."""

  full_name: str
  candidate_names: tuple[str, ...]
  num_params: int
  leaf_name: str
  parent_path: str
  low_reason: str | None = None
  high_reason: str | None = None
  weight_shape: tuple[int, ...] = ()
  shard_mode: str | None = None
  tp_size: int = 1
  has_bias: bool = False


def native_family(quant_type: str) -> str | None:
  """Return the native backend family for a quant_type, or None for unsupported types."""

  if quant_type in _FP8_FAMILY_TYPES:
    return "fp8"
  if quant_type in _NVFP4_FAMILY_TYPES:
    return "nvfp4"
  return None


def needs_unified_router(config: QuantizeConfig) -> bool:
  """Whether ``config`` needs the cross-family native precision-plan router."""

  if config.backend.value != "CACHE_DIT":
    return False
  if config.is_svdq() or config.is_mxfp4() or config.is_fp6():
    return False
  if config.auto_precision is not None:
    return True
  plan = config.precision_plan
  if not plan:
    return False
  families = {native_family(config.quant_type)}
  for value in plan.values():
    if not isinstance(value, str):
      raise ValueError(f"precision_plan values must be strings, got {value!r}.")
    families.add(native_family(value.strip().lower()))
  return len(families - {None}) > 1 or (None in families and len(families) > 1)


def _check_cuda_gate(types: set[str]) -> None:
  families = {native_family(qtype) for qtype in types if native_family(qtype) is not None}
  if not families:
    return
  if not torch.cuda.is_available():
    raise RuntimeError("cache-dit native mixed precision requires CUDA.")
  capability = torch.cuda.get_device_capability()
  if "fp8" in families and capability != (12, 0):
    raise RuntimeError(f"cache-dit native FP8 kernels require sm120, got sm{capability[0]}"
                       f"{capability[1]}.")
  if "nvfp4" in families and capability[0] != 12:
    raise RuntimeError(f"cache-dit native NVFP4 kernels require sm120, got sm{capability[0]}"
                       f"{capability[1]}.")


def layer_support_reason(child: nn.Module, inner: nn.Module, quant_type: str) -> str | None:
  """Return why a layer cannot be quantized with ``quant_type``, or None when supported."""

  family = native_family(quant_type)
  if family is None:
    raise ValueError(f"native mixed precision only supports {sorted(_CACHE_DIT_NATIVE_TYPES)}, "
                     f"got {quant_type!r}.")
  from .native_select import native_layer_support

  reason, _mode, _weight_only = native_layer_support(child, inner, quant_type)
  return reason


def iter_region_linears(module: nn.Module, config: QuantizeConfig):
  """Yield the backend-compatible eligible linear tuples for ``module`` and ``config``."""

  from .native_select import resolve_native_regions
  from .shard import iter_quantizable_linears

  seen: set[int] = set()
  for prefix, region in resolve_native_regions(module, config, label="cache-dit mixed precision"):
    yield from iter_quantizable_linears(region, prefix, seen)


def resolve_quant_type(candidate_names: tuple[str, ...], base_type: str,
                       plan: dict[str, str]) -> tuple[str, list[str], list[tuple[str, str]]]:
  """Resolve one layer's plan target with longest-pattern priority.

  :param candidate_names: Layer name candidates including TP aliases.
  :param base_type: Fallback quantization type when no pattern matches.
  :param plan: Pattern-to-quantization-type mapping.
  :returns: ``(quant_type, matched_patterns, conflicts)`` where ``conflicts`` lists
    equal-length patterns that matched with different quant types.
  """

  from .shard import _resolve_plan_type_for_names

  return _resolve_plan_type_for_names(candidate_names, base_type, plan)


def _is_excluded(candidate_names: tuple[str, ...], excluded: list[str]) -> bool:
  return any(pattern in name for pattern in excluded for name in candidate_names)


def _require_full_tp_geometry(child: nn.Module, full_name: str) -> tuple[int, int]:
  """Return the declared full TP layer geometry, never the local shard geometry."""

  spec = child.shard_spec
  full_in = int(spec.full_in_features or 0)
  full_out = int(spec.full_out_features or 0)
  if full_in <= 0 or full_out <= 0:
    raise ValueError(f"TP layer {full_name!r} declares full_in_features={spec.full_in_features} "
                     f"and full_out_features={spec.full_out_features}; auto_precision needs the "
                     "full layer geometry to size its plan and budget. Pass the global "
                     "full_in_features/full_out_features on the LinearShardSpec.")
  return full_in, full_out


def _global_weight_num_params(child: nn.Module, inner: nn.Module, full_name: str) -> int:
  """Return global weight elements, never a native-TP local shard count."""
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  if isinstance(child, TensorParallelLinear):
    full_in, full_out = _require_full_tp_geometry(child, full_name)
    return full_in * full_out
  weight = getattr(inner, "weight", None)
  return int(weight.numel()) if weight is not None else 0


def _global_weight_shape(child: nn.Module,
                         inner: nn.Module,
                         full_name: str = "<unknown>") -> tuple[int, ...]:
  """Return global weight geometry using the same TP contract as the budget."""
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  if isinstance(child, TensorParallelLinear):
    full_in, full_out = _require_full_tp_geometry(child, full_name)
    return (full_out, full_in)
  weight = getattr(inner, "weight", None)
  return tuple(weight.shape) if weight is not None else ()


def dtensor_shard_mode(weight: object) -> str:
  """Map legacy DTensor placements onto the native ``colwise/rowwise/replicate`` vocabulary.

  :param weight: Candidate DTensor weight.
  :returns: ``colwise``, ``rowwise``, ``replicate``, ``strided`` or ``unsupported``.
  """

  placements = tuple(getattr(weight, "placements", ()) or ())
  if len(placements) != 1:
    return "unsupported"
  placement = placements[0]
  # Older PyTorch _StridedShard inherits Shard.is_shard; reject strided layouts explicitly.
  if getattr(placement, "split_factor", None) is not None:
    return "strided"
  if placement.is_shard(0):
    return "colwise"
  if placement.is_shard(1):
    return "rowwise"
  if placement.is_replicate():
    return "replicate"
  return "unsupported"


def _layer_shard_metadata(child: nn.Module, inner: nn.Module) -> tuple[str | None, int, bool]:
  from torch.distributed.tensor import DTensor

  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  has_bias = getattr(child, "bias", None) is not None or getattr(inner, "bias", None) is not None
  if isinstance(child, TensorParallelLinear):
    tp_size = int(getattr(child.runtime, "tp_size", 1) or 1)
    return str(child.shard_spec.mode), tp_size, has_bias
  weight = getattr(inner, "weight", None)
  if isinstance(weight, DTensor):
    return dtensor_shard_mode(weight), int(weight.device_mesh.size()), has_bias
  return None, 1, has_bias


def collect_explicit_meta(module: nn.Module, config: QuantizeConfig, groups: dict[str, list[str]],
                          supports: dict[str, dict[str, bool]]) -> dict[str, LayerMeta]:
  """Resolve plan targets and collect metadata without retaining layer modules."""

  plan = dict(config.precision_plan or {})
  for value in plan.values():
    if value not in _CACHE_DIT_NATIVE_TYPES:
      raise ValueError(f"precision_plan contains {value!r}, but unified native mixed precision "
                       f"only supports {sorted(_CACHE_DIT_NATIVE_TYPES)}.")
  target_types = {config.quant_type, *plan.values()}
  _check_cuda_gate(target_types)
  excluded = list(config.exclude_layers or [])
  matched_any: set[str] = set()
  matched_effective: set[str] = set()
  metas: dict[str, LayerMeta] = {}
  for local_name, full_name, child, inner, candidate_names in iter_region_linears(module, config):
    qtype, matched, conflicts = resolve_quant_type(candidate_names, config.quant_type, plan)
    matched_any.update(matched)
    if conflicts:
      raise ValueError(f"Conflicting precision_plan patterns for layer {full_name!r}: "
                       f"{conflicts}; use different pattern lengths to set priority.")
    if _is_excluded(candidate_names, excluded):
      continue
    if config.filter_fn is not None and not config.filter_fn(inner, full_name):
      continue
    matched_effective.update(matched)
    num_params = _global_weight_num_params(child, inner, full_name)
    parent_path, _, leaf_name = full_name.rpartition(".")
    if qtype not in _CACHE_DIT_NATIVE_TYPES:
      raise ValueError(f"precision_plan resolves {full_name!r} to unsupported quant_type "
                       f"{qtype!r}; unified native mixed precision supports "
                       f"{sorted(_CACHE_DIT_NATIVE_TYPES)}.")
    reason = layer_support_reason(child, inner, qtype)
    supports.setdefault(qtype, {})[full_name] = reason is None
    groups.setdefault(qtype, []).append(full_name)
    metas[full_name] = LayerMeta(full_name=full_name,
                                 candidate_names=tuple(candidate_names),
                                 num_params=num_params,
                                 weight_shape=_global_weight_shape(child, inner, full_name),
                                 leaf_name=leaf_name,
                                 parent_path=parent_path,
                                 low_reason=reason)
  for pattern in plan:
    if pattern not in matched_any:
      logger.warning("precision_plan pattern %r did not match any quantizable layer.", pattern)
    elif pattern not in matched_effective:
      logger.warning(
        "precision_plan pattern %r matched layer(s) that were excluded by "
        "exclude_layers/filter_fn; check the exclusion patterns.", pattern)
  return metas


def validate_group_supports(quant_type: str, names: list[str],
                            supports: dict[str, dict[str, bool]]) -> None:
  supported = [name for name in names if supports.get(quant_type, {}).get(name, False)]
  if supported:
    return
  skipped = "; ".join(f"{name}: unsupported for {quant_type}" for name in names[:5])
  raise ValueError(f"cache-dit mixed precision found no supported layer for quant_type "
                   f"{quant_type!r}. First skip reasons: {skipped or 'no linear found'}.")


def collect_auto_meta(module: nn.Module, config: QuantizeConfig, low_type: str,
                      high_type: str) -> dict[str, LayerMeta]:
  """Collect eligible layer metadata and low/high support flags for auto precision."""

  _check_cuda_gate({low_type, high_type} - {"bf16"})
  excluded = list(config.exclude_layers or [])
  metas: dict[str, LayerMeta] = {}
  for _local_name, full_name, child, inner, candidate_names in iter_region_linears(module, config):
    if _is_excluded(candidate_names, excluded):
      continue
    if config.filter_fn is not None and not config.filter_fn(inner, full_name):
      continue
    num_params = _global_weight_num_params(child, inner, full_name)
    parent_path, _, leaf_name = full_name.rpartition(".")
    weight = getattr(inner, "weight", None)
    dtype_reason: str | None = None
    if weight is None or weight.dim() != 2:
      dtype_reason = "weight is not 2D"
    elif weight.dtype != torch.bfloat16:
      dtype_reason = f"weight dtype {weight.dtype} != bfloat16"
    low_reason = layer_support_reason(child, inner, low_type)
    if low_reason is None:
      low_reason = dtype_reason
    high_reason = None
    if high_type != "bf16":
      high_reason = layer_support_reason(child, inner, high_type)
      if high_reason is None:
        high_reason = dtype_reason
    shard_mode, tp_size, has_bias = _layer_shard_metadata(child, inner)
    metas[full_name] = LayerMeta(full_name=full_name,
                                 candidate_names=tuple(candidate_names),
                                 num_params=num_params,
                                 weight_shape=_global_weight_shape(child, inner, full_name),
                                 leaf_name=leaf_name,
                                 parent_path=parent_path,
                                 low_reason=low_reason,
                                 high_reason=high_reason,
                                 shard_mode=shard_mode,
                                 tp_size=tp_size,
                                 has_bias=has_bias)
  return metas


def derived_group_config(config: QuantizeConfig, quant_type: str) -> QuantizeConfig:
  """Build a single-family config for one native backend pass."""

  family = native_family(quant_type)
  if family is None:
    raise ValueError(f"Unsupported native quant_type {quant_type!r}.")
  import dataclasses

  return dataclasses.replace(
    config,
    quant_type=quant_type,
    precision_plan=None,
    observer=None,
    auto_precision=None,
    fp4_kwargs=config.fp4_kwargs if family == "nvfp4" else None,
    fp8_fused_mlp=False,
    fp4_fused_mlp=False,
  )


def run_group(module: nn.Module, config: QuantizeConfig, quant_type: str,
              names: list[str]) -> tuple[list[str], dict[str, str]]:
  """Run one native backend pass restricted to ``names`` and return its metadata."""

  if not names:
    return [], {}
  derived = derived_group_config(config, quant_type)
  if hasattr(module, "_is_quantized"):
    delattr(module, "_is_quantized")
  if native_family(quant_type) == "fp8":
    from .fp8.quantize import quantize_fp8

    quantize_fp8(module, derived, only_layers=set(names))
    quantized = list(getattr(module, "_fp8_quantized_layers", ()))
    skipped = dict(getattr(module, "_fp8_skipped_layers", {}))
    for attr in ("_fp8_quantized_layers", "_fp8_skipped_layers"):
      if hasattr(module, attr):
        delattr(module, attr)
    for attr in ("_fp8_fused_mlp_targets", "_fp8_fused_mlp_skipped"):
      if hasattr(module, attr):
        delattr(module, attr)
    return quantized, skipped
  from .fp4.quantize import quantize_fp4

  quantize_fp4(module, derived, only_layers=set(names))
  quantized = list(getattr(module, "_fp4_quantized_layers", ()))
  skipped = dict(getattr(module, "_fp4_skipped_layers", {}))
  for attr in ("_fp4_quantized_layers", "_fp4_skipped_layers"):
    if hasattr(module, attr):
      delattr(module, attr)
  for attr in ("_fp4_fused_mlp_targets", "_fp4_fused_mlp_skipped"):
    if hasattr(module, attr):
      delattr(module, attr)
  return quantized, skipped


def set_mixed_metadata(module: nn.Module, config: QuantizeConfig, fp8_layers: list[str],
                       fp8_skipped: dict[str, str], fp4_layers: list[str],
                       fp4_skipped: dict[str, str]) -> None:
  """Attach root quantization metadata for a mixed-family module.

  ``_is_quantized`` reflects whether the module actually has at least one native FP8 or NVFP4
  replacement layer. A plan that keeps every layer in BF16 (zero native quantized layers) sets
  ``_is_quantized`` to ``False`` and clears stale ``_quantize_config``/``_quantize_type``/
  ``_exclude_layers`` root attributes, leaving the module indistinguishable from a plain BF16
  module for cache, adapter, Ray transfer and tensor-parallel paths; auto-precision provenance is
  still recorded separately by the caller on ``_auto_precision_plan``/``_auto_precision_result``.
  With at least one native quantized layer the config/type/exclude provenance is recorded as
  before.

  :param module: Root module whose metadata is recorded.
  :param config: Effective quantization config retained as provenance for native layers.
  :param fp8_layers: Names of layers actually replaced by native FP8 modules.
  :param fp8_skipped: FP8 skip reasons keyed by layer name.
  :param fp4_layers: Names of layers actually replaced by native NVFP4 modules.
  :param fp4_skipped: FP4 skip reasons keyed by layer name.
  """

  module._is_quantized = bool(fp8_layers or fp4_layers)
  if module._is_quantized:
    module._quantize_config = config
    module._quantize_type = config.quant_type
    module._exclude_layers = list(config.exclude_layers or [])
  else:
    for attr in ("_quantize_config", "_quantize_type", "_exclude_layers"):
      if hasattr(module, attr):
        delattr(module, attr)
  if fp8_layers:
    module._fp8_quantized_layers = tuple(fp8_layers)
    module._fp8_skipped_layers = dict(fp8_skipped)
  else:
    for attr in ("_fp8_quantized_layers", "_fp8_skipped_layers"):
      if hasattr(module, attr):
        delattr(module, attr)
  if fp4_layers:
    module._fp4_quantized_layers = tuple(fp4_layers)
    module._fp4_skipped_layers = dict(fp4_skipped)
  else:
    for attr in ("_fp4_quantized_layers", "_fp4_skipped_layers"):
      if hasattr(module, attr):
        delattr(module, attr)


def apply_fused_passes(module: nn.Module, config: QuantizeConfig) -> None:
  """Apply configured native fused-MLP passes once after all layer replacements."""

  if config.fp8_fused_mlp:
    from .fp8.passes import apply_fused_mlp_passes

    fused_targets = apply_fused_mlp_passes(module)
    skipped_info = getattr(module, "_fp8_fused_mlp_skipped", {})
    total = sum(fused_targets.values())
    if total == 0:
      details = ", ".join(f"{k}={v}" for k, v in skipped_info.items()) or "no candidate MLP layers"
      raise ValueError(
        "fp8_fused_mlp=True found no supported GELU or SwiGLU MLP structures. "
        f"Skipped candidates: {details}. Check precision_plan/exclude_layers (weight-only or "
        "unquantized sides cannot fuse with activation-quantized layers).")
    module._fp8_fused_mlp_targets = fused_targets
    mixed = skipped_info.get("mixed_quant_format", 0)
    if mixed:
      logger.warning(
        "[FP8] fused_mlp skipped %d MLP candidate(s) with mixed_quant_format "
        "(e.g., precision_plan weight-only downgrade); fused targets: %s.", mixed, fused_targets)
    logger.info("[FP8] Applied fused MLP passes to %d target(s): %s.", total, fused_targets)
  if config.fp4_fused_mlp:
    from .fp4.passes import apply_fused_mlp_passes

    fused_targets = apply_fused_mlp_passes(module)
    skipped_info = getattr(module, "_fp4_fused_mlp_skipped", {})
    total = sum(fused_targets.values())
    if total == 0:
      details = ", ".join(f"{k}={v}" for k, v in skipped_info.items()) or "no candidate MLP layers"
      raise ValueError(
        "fp4_fused_mlp=True found no supported GELU or SwiGLU MLP structures. "
        f"Skipped candidates: {details}. Check precision_plan/exclude_layers (weight-only or "
        "unquantized sides cannot fuse with activation-quantized layers).")
    module._fp4_fused_mlp_targets = fused_targets
    mixed = skipped_info.get("mixed_quant_format", 0)
    if mixed:
      logger.warning(
        "[FP4] fused_mlp skipped %d MLP candidate(s) with mixed_quant_format "
        "(e.g., precision_plan weight-only downgrade); fused targets: %s.", mixed, fused_targets)
    logger.info("[FP4] Applied fused MLP passes to %d target(s): %s.", total, fused_targets)


def require_exact_quantized_layers(stage: str, requested: list[str] | tuple[str, ...] | set[str],
                                   actual: list[str] | tuple[str, ...]) -> None:
  """Raise when a quantization pass did not quantize exactly the requested layer set.

  :param stage: Human-readable pass name included in the error.
  :param requested: Requested full layer names.
  :param actual: Layer names the native backend reported as quantized.
  :raises RuntimeError: When names are missing, extra or duplicated.
  """

  requested_set = set(requested)
  actual_list = list(actual)
  actual_set = set(actual_list)
  duplicates = sorted({name for name in actual_list if actual_list.count(name) > 1})
  if len(actual_list) == len(actual_set) and actual_set == requested_set:
    return
  missing = sorted(requested_set - actual_set)
  extra = sorted(actual_set - requested_set)
  raise RuntimeError(
    f"auto_precision {stage} pass quantized layers {actual_list!r} do not match the requested "
    f"set {sorted(requested_set)!r}; missing={missing}, extra={extra}, duplicates={duplicates}. "
    "Rolling back the whole transaction.")


def execute_groups(module: nn.Module,
                   config: QuantizeConfig,
                   effective_config: QuantizeConfig,
                   groups: dict[str, list[str]],
                   auto_result: dict[str, Any] | None = None,
                   *,
                   strict: bool = False) -> nn.Module:
  """Execute one or more native family passes and finalize mixed metadata.

  :param module: Root module mutated in place.
  :param config: Original config carrying fused-MLP pass switches; ``filter_fn`` is cleared on the
      per-group copy passed to ``run_group`` because ``groups`` already holds the resolved names.
  :param effective_config: Resolved config stored on the quantized root.
  :param groups: Mapping from native quant_type to requested exact layer names.
  :param auto_result: Optional auto-precision result attached to the root.
  :param strict: When True, each backend pass must quantize exactly its requested names.
  :returns: The mutated root module.
  """

  import dataclasses

  group_config = (config if config.filter_fn is None else dataclasses.replace(config,
                                                                              filter_fn=None))
  fp8_layers: list[str] = []
  fp8_skipped: dict[str, str] = {}
  fp4_layers: list[str] = []
  fp4_skipped: dict[str, str] = {}
  for quant_type, names in groups.items():
    if not names:
      continue
    quantized, skipped = run_group(module, group_config, quant_type, names)
    if strict:
      require_exact_quantized_layers(f"fixed_role {native_family(quant_type)}", names, quantized)
    if native_family(quant_type) == "fp8":
      fp8_layers.extend(quantized)
      fp8_skipped.update(skipped)
    else:
      fp4_layers.extend(quantized)
      fp4_skipped.update(skipped)
  set_mixed_metadata(module, effective_config, fp8_layers, fp8_skipped, fp4_layers, fp4_skipped)
  if auto_result is not None:
    module._auto_precision_result = auto_result
  apply_fused_passes(module, config)
  return module


def quantize_mixed_native(module: nn.Module, config: QuantizeConfig) -> nn.Module:
  """Route a mixed native precision plan or auto precision config."""

  if not isinstance(module, nn.Module):
    raise TypeError(f"cache-dit mixed precision expects nn.Module, got {type(module)}.")
  from ..utils import check_quantized

  if check_quantized(module):
    logger.warning("Module %s is already quantized, skipping cache-dit mixed precision.",
                   module.__class__.__name__)
    return module
  if config.auto_precision is not None:
    from .auto_precision import run_auto_precision

    return run_auto_precision(module, config)
  if getattr(config, "observer", None) is not None:
    raise ValueError("QuantizeObserver is not supported with cross-family native precision plans; "
                     "use a single-family plan for per-layer observers.")
  groups: dict[str, list[str]] = {}
  supports: dict[str, dict[str, bool]] = {}
  collect_explicit_meta(module, config, groups, supports)
  if not groups:
    raise ValueError("cache-dit precision_plan did not select any quantizable layer. Check "
                     "repeated_blocks/exclude_layers/precision_plan.")
  for quant_type, names in groups.items():
    validate_group_supports(quant_type, names, supports)
  logger.info("[mixed] Quantizing %d layer(s) across %d native type group(s): %s.",
              sum(len(names) for names in groups.values()), len(groups), {
                qtype: len(names)
                for qtype, names in groups.items()
              })
  return execute_groups(module, config, config, groups)


__all__ = [
  "LayerMeta",
  "apply_fused_passes",
  "collect_auto_meta",
  "collect_explicit_meta",
  "derived_group_config",
  "dtensor_shard_mode",
  "execute_groups",
  "iter_region_linears",
  "layer_support_reason",
  "native_family",
  "needs_unified_router",
  "quantize_mixed_native",
  "require_exact_quantized_layers",
  "resolve_quant_type",
  "run_group",
  "set_mixed_metadata",
  "validate_group_supports",
]
