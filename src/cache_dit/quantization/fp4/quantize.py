"""Online NVFP4 quantization workflow for cache-dit's native backend."""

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


def _supported_reason(linear: nn.Linear) -> str | None:
  """Return why one linear cannot use native NVFP4, if any.

  :param linear: Candidate linear layer.
  :returns: Human-readable reason, or None when supported.
  """

  weight = getattr(linear, "weight", None)
  if weight is None or weight.dim() != 2:
    return "weight is not 2D"
  if type(weight).__name__ == "DTensor":
    return "DTensor/TP weights are not supported by cache-dit NVFP4"
  if weight.dtype != torch.bfloat16:
    return f"weight dtype {weight.dtype} != bfloat16"
  return None


def quantize_fp4(module: nn.Module, quantize_config: QuantizeConfig) -> nn.Module:
  """Quantize supported linear layers with native online NVFP4.

  :param module: Transformer or other module to quantize in place.
  :param quantize_config: Validated quantization configuration.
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

  from ...distributed.tensor_parallel.layers import TensorParallelLinear
  from ...distributed.tensor_parallel.sharding import replace_submodule

  # TODO(tp-sp): support TP-sharded native NVFP4 layers in fp4_fused_mlp passes.
  if quantize_config.fp4_fused_mlp and any(
      isinstance(submod, TensorParallelLinear) for submod in module.modules()):
    raise ValueError("fp4_fused_mlp=True is not supported with TP-sharded native NVFP4 layers: "
                     "fused MLP passes call quantized GEMMs directly and bypass the per-layer "
                     "rowwise all-reduce.")

  observer = QuantizeObserver(getattr(quantize_config, "observer", None))
  observer_refs = observer.capture_references(module)
  repeated_blocks = getattr(module, "_repeated_blocks", None) or quantize_config.repeated_blocks
  plan = dict(quantize_config.precision_plan or {})
  for quant_type in plan.values():
    if quant_type not in _NVFP4_SUPPORTED_TYPES:
      raise ValueError(f"precision_plan contains {quant_type!r}, but the cache-dit FP4 backend "
                       f"only supports {sorted(_NVFP4_SUPPORTED_TYPES)}.")
  excluded = list(quantize_config.exclude_layers or [])
  filter_fn = quantize_config.filter_fn
  quantized_layers: list[str] = []
  skipped_layers: dict[str, str] = {}
  seen_linears: set[int] = set()
  num_linear = 0

  def quantize_region(region: nn.Module, prefix: str) -> None:
    nonlocal num_linear
    for local_name, full_name, child, inner, candidate_names in iter_quantizable_linears(
        region, prefix, seen_linears):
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
      linear_cls = (NVFP4WeightOnlyLinear if quant_type == "nvfp4_weight_only" else NVFP4Linear)
      replacement = linear_cls.from_linear(inner)
      if isinstance(child, TensorParallelLinear):
        child.replace_local_linear(replacement)
      else:
        replace_submodule(region, local_name, replacement)
      quantized_layers.append(full_name)

  if quantize_config.regional_quantize:
    if not repeated_blocks:
      logger.warning(
        "%s declares no repeated blocks; cache-dit NVFP4 will quantize the whole "
        "module. Set repeated_blocks explicitly to keep regional scoping.",
        module.__class__.__name__)
      quantize_region(module, "")
    else:
      blocks = [(name, submodule) for name, submodule in module.named_modules()
                if submodule.__class__.__name__ in repeated_blocks]
      if not blocks:
        raise ValueError(f"Regional cache-dit NVFP4 found no blocks matching {repeated_blocks}.")
      for name, block in blocks:
        quantize_region(block, name)
  else:
    quantize_region(module, "")

  logger.info("[FP4] Quantized %d/%d linear layers with %s (cache_dit backend); "
              "%d skipped.", len(quantized_layers), num_linear, quantize_config.quant_type,
              len(skipped_layers))
  if not quantized_layers:
    reasons = "; ".join(f"{name}: {reason}" for name, reason in list(skipped_layers.items())[:5])
    raise ValueError(
      "cache-dit NVFP4 did not quantize any linear layer. Check repeated_blocks/"
      f"exclude_layers/precision_plan. First skip reasons: {reasons or 'no linear found'}.")

  module._is_quantized = True
  module._quantize_config = quantize_config
  module._quantize_type = quantize_config.quant_type
  module._exclude_layers = excluded
  module._fp4_quantized_layers = tuple(quantized_layers)
  module._fp4_skipped_layers = dict(skipped_layers)
  if quantize_config.fp4_fused_mlp:
    from .passes import apply_fused_mlp_passes

    targets = apply_fused_mlp_passes(module)
    total = sum(targets.values())
    if total == 0:
      raise ValueError("fp4_fused_mlp=True found no supported GELU or SwiGLU MLP structures.")
    module._fp4_fused_mlp_targets = targets
    logger.info("[FP4] Applied fused MLP passes to %d target(s): %s.", total, targets)
  if observer_refs:
    observer.attach(module, observer_refs)
  return module


__all__ = ["NVFP4Linear", "NVFP4WeightOnlyLinear", "quantize_fp4"]
