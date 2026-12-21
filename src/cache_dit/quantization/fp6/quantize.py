"""Online quantize workflow for cache-dit's native MXFP6 backend."""

import torch
from torch import nn

from ...logger import init_logger
from ..config import QuantizeConfig
from ..observers import QuantizeObserver
from .linear import FP6Linear
from .linear import FP6W6A6Linear

logger = init_logger(__name__)

_FP6_W6A6_TYPES = frozenset({"fp6_w6a6", "mxfp6_w6a6", "w6a6"})
_FP6_WEIGHT_ONLY_TYPES = frozenset({"fp6_weight_only", "mxfp6_weight_only"})


def _supported_reason(linear: nn.Linear) -> str | None:
  """Return why one linear cannot use native FP6, if any.

  :param linear: Candidate linear layer.
  :returns: Human-readable reason, or None when supported.
  """

  weight = getattr(linear, "weight", None)
  if weight is None or weight.dim() != 2:
    return "weight is not 2D"
  if type(weight).__name__ == "DTensor":
    return "DTensor/TP weights are not supported by cache-dit FP6"
  if weight.dtype != torch.bfloat16:
    return f"weight dtype {weight.dtype} != bfloat16"
  return None


def quantize_fp6(module: nn.Module, quantize_config: QuantizeConfig) -> nn.Module:
  """Replace supported linear layers with native MXFP6 runtime modules.

  :param module: Transformer or module to quantize in place.
  :param quantize_config: Validated quantization configuration for ``fp6_weight_only`` or
    ``fp6_w6a6``.
  :returns: The same module with eligible layers replaced.
  """

  if not isinstance(module, nn.Module):
    raise TypeError(f"quantize_fp6 expects nn.Module, got {type(module)}.")
  quant_type = str(quantize_config.quant_type).lower()
  if quant_type in _FP6_W6A6_TYPES:
    target_cls = FP6W6A6Linear
    canonical_type = "fp6_w6a6"
  elif quant_type in _FP6_WEIGHT_ONLY_TYPES:
    target_cls = FP6Linear
    canonical_type = "fp6_weight_only"
  else:
    raise ValueError(f"cache-dit FP6 backend only supports fp6_weight_only and fp6_w6a6, got "
                     f"{quantize_config.quant_type!r}.")
  if quantize_config.calibrate_fn is not None or quantize_config.serialize_to is not None:
    raise ValueError("cache-dit FP6 is online-only; calibrate_fn and serialize_to are not "
                     "supported.")
  if quantize_config.precision_plan is not None:
    raise ValueError("precision_plan is not supported for FP6 quantization yet.")
  if not torch.cuda.is_available():
    raise RuntimeError("cache-dit FP6 quantization requires CUDA.")
  capability = torch.cuda.get_device_capability()
  if capability != (12, 0):
    raise RuntimeError(f"cache-dit FP6 kernels require sm120 (12.0), got sm{capability[0]}"
                       f"{capability[1]}.")

  from ...utils import check_quantized

  if check_quantized(module):
    logger.warning("Module %s is already quantized, skipping cache-dit FP6.",
                   module.__class__.__name__)
    return module

  observer = QuantizeObserver(getattr(quantize_config, "observer", None))
  observer_refs = observer.capture_references(module)
  repeated_blocks = getattr(module, "_repeated_blocks", None) or quantize_config.repeated_blocks
  excluded = list(quantize_config.exclude_layers or [])
  filter_fn = quantize_config.filter_fn
  from ...distributed.tensor_parallel.layers import TensorParallelLinear
  from ...distributed.tensor_parallel.sharding import replace_submodule
  from ..shard import iter_quantizable_linears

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
      if isinstance(child, TensorParallelLinear):
        reason = "TP/DTensor weights are not supported by cache-dit FP6"
        skipped_layers[full_name] = reason
        logger.warning("[FP6] skipping %s: %s", full_name, reason)
        continue
      reason = _supported_reason(inner)
      if reason is not None:
        skipped_layers[full_name] = reason
        logger.warning("[FP6] skipping %s: %s", full_name, reason)
        continue
      replacement = target_cls.from_linear(inner)
      replace_submodule(region, local_name, replacement)
      quantized_layers.append(full_name)

  if quantize_config.regional_quantize:
    if not repeated_blocks:
      logger.warning(
        "%s declares no repeated blocks; cache-dit FP6 will quantize the whole "
        "module. Set repeated_blocks explicitly to keep regional scoping.",
        module.__class__.__name__)
      quantize_region(module, "")
    else:
      blocks = [(name, submodule) for name, submodule in module.named_modules()
                if submodule.__class__.__name__ in repeated_blocks]
      if not blocks:
        raise ValueError(f"Regional cache-dit FP6 found no blocks matching {repeated_blocks}.")
      for name, block in blocks:
        quantize_region(block, name)
  else:
    quantize_region(module, "")

  logger.info("[FP6] Quantized %d/%d linear layers with %s (cache_dit backend); %d skipped.",
              len(quantized_layers), num_linear, canonical_type, len(skipped_layers))
  if not quantized_layers:
    reasons = "; ".join(f"{name}: {reason}" for name, reason in list(skipped_layers.items())[:5])
    raise ValueError("cache-dit FP6 did not quantize any linear layer. Check repeated_blocks/"
                     f"exclude_layers. First skip reasons: {reasons or 'no linear found'}.")

  module._is_quantized = True
  module._quantize_config = quantize_config
  module._quantize_type = canonical_type
  module._exclude_layers = excluded
  module._fp6_quantized_layers = tuple(quantized_layers)
  module._fp6_skipped_layers = dict(skipped_layers)
  if observer_refs:
    observer.attach(module, observer_refs)
  return module


__all__ = ["quantize_fp6"]
