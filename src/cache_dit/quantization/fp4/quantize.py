"""Online NVFP4 quantization workflow for cache-dit's native backend."""

from typing import NamedTuple

import torch
from torch import nn

from ...logger import init_logger
from ..config import QuantizeConfig
from ..observers import QuantizeObserver
from ..shard import iter_quantizable_linears, resolve_layer_quant_type
from .linear import NVFP4Linear
from .linear import NVFP4WeightOnlyLinear

logger = init_logger(__name__)

_NVFP4_SUPPORTED_TYPES = frozenset({"nvfp4", "nvfp4_weight_only"})
_FUSED_TP_ERROR = ("fp4_fused_mlp=True is not supported with TP-sharded native NVFP4 layers: "
                   "fused MLP passes call quantized GEMMs directly and bypass the per-layer "
                   "rowwise all-reduce.")
_OBSERVER_TP_ERROR = ("QuantizeObserver is not supported with TP-sharded native NVFP4 "
                      "layers.")


class _Nvfp4Target(NamedTuple):
  region: nn.Module
  local_name: str
  full_name: str
  quant_type: str
  is_tp: bool
  is_dtensor: bool
  is_sharded_dtensor: bool


def _supported_reason(linear: nn.Linear) -> str | None:
  """Return why one linear cannot use native NVFP4, if any.

  :param linear: Candidate linear layer.
  :returns: Human-readable reason, or None when supported.
  """

  weight = getattr(linear, "weight", None)
  if weight is None or weight.dim() != 2:
    return "weight is not 2D"
  if weight.dtype != torch.bfloat16:
    return f"weight dtype {weight.dtype} != bfloat16"

  # Keep function-local so tests can monkeypatch torch.distributed.tensor.DTensor.
  from torch.distributed.tensor import DTensor

  if isinstance(weight, DTensor):
    placements = tuple(weight.placements or ())
    if len(placements) != 1:
      return f"Unsupported DTensor placements {placements!r} for native NVFP4"
    placement = placements[0]
    # Older PyTorch _StridedShard inherits Shard.is_shard; reject strided layouts explicitly.
    if getattr(placement, "split_factor", None) is not None:
      return f"Unsupported DTensor placement {placement!r} for native NVFP4"
    if not (placement.is_shard(0) or placement.is_shard(1) or placement.is_replicate()):
      return f"Unsupported DTensor placement {placement!r} for native NVFP4"
    if placement.is_shard(0):
      tp_size = weight.device_mesh.size()
      full_out = getattr(linear, "out_features", 0)
      if tp_size > 1 and full_out % tp_size != 0:
        return f"Column-wise out_features {full_out} is not divisible by TP size {tp_size}"
  return None


def quantize_fp4(module: nn.Module,
                 quantize_config: QuantizeConfig,
                 *,
                 only_layers: set[str] | None = None) -> nn.Module:
  """Quantize supported linear layers with native online NVFP4.

  :param module: Transformer or other module to quantize in place.
  :param quantize_config: Validated quantization configuration.
  :param only_layers: Optional exact full-name allowlist used by the unified
    mixed-precision router; layers outside it are skipped.
  :returns: The same module with supported layers replaced by ``NVFP4Linear``.
  """

  if not isinstance(module, nn.Module):
    raise TypeError(f"quantize_fp4 expects nn.Module, got {type(module)}.")
  if quantize_config.quant_type not in _NVFP4_SUPPORTED_TYPES:
    raise ValueError(f"cache-dit FP4 backend only supports quant_type in "
                     f"{sorted(_NVFP4_SUPPORTED_TYPES)}, got "
                     f"{quantize_config.quant_type!r}.")
  if quantize_config.calibrate_fn is not None or quantize_config.serialize_to is not None:
    raise ValueError("cache-dit NVFP4 is online-only; calibrate_fn and serialize_to are not "
                     "supported.")
  if not torch.cuda.is_available():
    raise RuntimeError("cache-dit NVFP4 quantization requires CUDA.")
  capability = torch.cuda.get_device_capability()
  if capability[0] != 12:
    raise RuntimeError(f"cache-dit NVFP4 kernels require sm120, got sm{capability[0]}"
                       f"{capability[1]}. Use --quantize-config backend=torchao on this device.")

  from ...utils import check_quantized

  if check_quantized(module):
    logger.warning("Module %s is already quantized, skipping cache-dit NVFP4.",
                   module.__class__.__name__)
    return module

  # Keep function-local so tests can monkeypatch torch.distributed.tensor.DTensor.
  from torch.distributed.tensor import DTensor

  from ...distributed.tensor_parallel.layers import TensorParallelLinear
  from ...distributed.tensor_parallel.sharding import replace_submodule
  from ..native_shard import quantize_fp4_linear

  # TODO(tp-sp): support TP-sharded native NVFP4 layers in fp4_fused_mlp passes.
  if quantize_config.fp4_fused_mlp and any(
      isinstance(submod, TensorParallelLinear) for submod in module.modules()):
    raise ValueError(_FUSED_TP_ERROR)

  repeated_blocks = getattr(module, "_repeated_blocks", None) or quantize_config.repeated_blocks
  plan = dict(quantize_config.precision_plan or {})
  for quant_type in plan.values():
    if quant_type not in _NVFP4_SUPPORTED_TYPES:
      raise ValueError(f"precision_plan contains {quant_type!r}, but the cache-dit FP4 backend "
                       f"only supports {sorted(_NVFP4_SUPPORTED_TYPES)}.")
  excluded = list(quantize_config.exclude_layers or [])
  filter_fn = quantize_config.filter_fn

  if quantize_config.regional_quantize:
    if not repeated_blocks:
      logger.warning(
        "%s declares no repeated blocks; cache-dit NVFP4 will quantize the whole "
        "module. Set repeated_blocks explicitly to keep regional scoping.",
        module.__class__.__name__)
      regions: list[tuple[str, nn.Module]] = [("", module)]
    else:
      regions = [(name, submodule) for name, submodule in module.named_modules()
                 if submodule.__class__.__name__ in repeated_blocks]
      if not regions:
        raise ValueError(f"Regional cache-dit NVFP4 found no blocks matching {repeated_blocks}.")
  else:
    regions = [("", module)]

  targets: list[_Nvfp4Target] = []
  skipped_layers: dict[str, str] = {}
  seen_linears: set[int] = set()
  num_linear = 0
  for prefix, region in regions:
    for local_name, full_name, child, inner, candidate_names in iter_quantizable_linears(
        region, prefix, seen_linears):
      if only_layers is not None and full_name not in only_layers:
        continue
      num_linear += 1
      if any(pattern in name for pattern in excluded for name in candidate_names):
        continue
      if filter_fn is not None and not filter_fn(inner, full_name):
        continue
      quant_type = resolve_layer_quant_type(candidate_names, quantize_config.quant_type, plan)
      if quant_type not in _NVFP4_SUPPORTED_TYPES:
        continue
      reason = _supported_reason(inner)
      if reason is not None:
        skipped_layers[full_name] = reason
        logger.warning("[FP4] skipping %s: %s", full_name, reason)
        continue
      is_tp = isinstance(child, TensorParallelLinear)
      weight = getattr(inner, "weight", None)
      is_dtensor = isinstance(weight, DTensor)
      is_sharded_dtensor = is_dtensor and weight.device_mesh.size() > 1
      # Keep only paths/metadata here: holding old linear modules in this list keeps every
      # original BF16 weight alive until the last layer is replaced and doubles peak memory.
      targets.append(
        _Nvfp4Target(region, local_name, full_name, quant_type, is_tp, is_dtensor,
                     is_sharded_dtensor))

  if not targets:
    reasons = "; ".join(f"{name}: {reason}" for name, reason in list(skipped_layers.items())[:5])
    raise ValueError(
      "cache-dit NVFP4 did not quantize any linear layer. Check repeated_blocks/"
      f"exclude_layers/precision_plan. First skip reasons: {reasons or 'no linear found'}.")

  observer = QuantizeObserver(getattr(quantize_config, "observer", None))
  style_flags = getattr(module, "_tp_layer_style_flags", {})

  if quantize_config.fp4_fused_mlp and any(target.is_sharded_dtensor for target in targets):
    raise ValueError(_FUSED_TP_ERROR)
  # capture_references walks every linear module, so reject sharded DTensor weights even if excluded.
  if observer.enabled and any(
      isinstance(getattr(submod, "weight", None), DTensor) and submod.weight.device_mesh.size() > 1
      for submod in module.modules()):
    raise NotImplementedError(_OBSERVER_TP_ERROR)
  observer_refs = observer.capture_references(module)
  weight_scale_search = quantize_config.get_fp4_kwargs().get("weight_scale_search", "rtn")
  quantized_layers: list[str] = []
  for target in targets:
    linear_cls = (NVFP4WeightOnlyLinear
                  if target.quant_type == "nvfp4_weight_only" else NVFP4Linear)
    if target.is_tp:
      child = target.region.get_submodule(target.local_name)
      child.replace_local_linear(
        linear_cls.from_linear(child.linear, weight_scale_search=weight_scale_search))
    else:
      source = target.region.get_submodule(target.local_name)
      if target.is_dtensor:
        replacement = quantize_fp4_linear(source,
                                          target.quant_type,
                                          style_flags,
                                          target.full_name,
                                          weight_scale_search=weight_scale_search)
      else:
        replacement = linear_cls.from_linear(source, weight_scale_search=weight_scale_search)
      replace_submodule(target.region, target.local_name, replacement)
    quantized_layers.append(target.full_name)

  logger.info("[FP4] Quantized %d/%d linear layers with %s (cache_dit backend); "
              "%d skipped.", len(quantized_layers), num_linear, quantize_config.quant_type,
              len(skipped_layers))

  module._is_quantized = True
  module._quantize_config = quantize_config
  module._quantize_type = quantize_config.quant_type
  module._exclude_layers = excluded
  module._fp4_quantized_layers = tuple(quantized_layers)
  module._fp4_skipped_layers = dict(skipped_layers)
  if quantize_config.fp4_fused_mlp:
    from .passes import apply_fused_mlp_passes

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
        "(e.g. precision_plan weight-only downgrade); fused targets: %s.", mixed, fused_targets)
    logger.info("[FP4] Applied fused MLP passes to %d target(s): %s.", total, fused_targets)
  if observer_refs:
    observer.attach(module, observer_refs)
  return module


__all__ = ["NVFP4Linear", "NVFP4WeightOnlyLinear", "quantize_fp4"]
