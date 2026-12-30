"""Online FP8 quantization workflow for cache-dit's native backend.

This module owns *where* quantization is applied; :mod:`fp8.linear` owns the
runtime math. Supported public types map to :class:`QW8A8Linear` modes as
``float8_per_row -> per_row``, ``float8_per_tensor -> per_tensor`` and
``float8_per_block -> per_block``. Weights are quantized once during module
replacement; activations are quantized dynamically on every forward.
``float8_weight_only`` selects :class:`QW8A16Linear`, which uses the per-row
E4M3 weight recipe but keeps BF16 activations.

The flow is: validate config/device -> select repeated-block regions -> resolve
each layer's precision mode -> capture optional observer references -> replace
eligible ``nn.Linear`` modules (including rank-local inner linears inside
``TensorParallelLinear``) -> attach observers and metadata. Selection honors ``exclude_layers``,
``filter_fn`` and the longest matching ``precision_plan`` pattern. Shape
misalignment is not a skip reason: ``QW8A8Linear`` pads before quantization and
depads after GEMM. This is an online-only backend, so calibration, serialized
FP8 checkpoints and loading quantized weights are intentionally rejected.
"""

import torch
from torch import nn

from ...logger import init_logger
from ..config import QuantizeConfig
from ..observers import QuantizeObserver
from .linear import QW8A8Linear
from .linear import QW8A16Linear

logger = init_logger(__name__)

_FP8_QUANT_TYPES = frozenset({"float8_per_row", "float8_per_tensor", "float8_per_block"})
_FP8_SUPPORTED_TYPES = _FP8_QUANT_TYPES | {"float8_weight_only"}


def _mode_supported_reason(linear: nn.Linear, mode: str) -> str | None:
  """Return a hard incompatibility reason, or None when replacement is allowed.

  This check intentionally does not reject K/N misalignment or select a fallback
  mode. ``QW8A8Linear.from_linear`` zero-pads before quantization, and
  ``fp8_gemm`` depads output, so all ordinary Linear shapes remain on the
  requested recipe. Only structural/semantic incompatibilities skip a layer:
  non-2D weights and non-BF16 weights. ``mode`` is retained in this helper's
  interface for backend symmetry; it does not alter these hard checks.
  """

  weight = getattr(linear, "weight", None)
  if weight is None or weight.dim() != 2:
    return "weight is not 2D"
  if weight.dtype != torch.bfloat16:
    return f"weight dtype {weight.dtype} != bfloat16"
  return None


def quantize_fp8(module: nn.Module,
                 quantize_config: QuantizeConfig,
                 *,
                 only_layers: set[str] | None = None) -> nn.Module:
  """Replace eligible Linear layers with online W8A8 modules, in place.

  With ``regional_quantize=True`` and repeated-block metadata, only blocks whose
  class name matches ``repeated_blocks`` are traversed. Otherwise the whole
  module is traversed. Within each region, exclusion/filter rules run first,
  then the longest matching precision-plan pattern chooses the FP8 granularity.
  A shared Linear encountered through multiple names is replaced only once.

  Each replacement pads and quantizes the BF16 weight immediately. Activation
  quantization remains dynamic: no activation statistics are collected here.
  Shape alignment does not cause a skip because ``QW8A8Linear`` handles it.
  Non-BF16 weights are skipped with diagnostics; if every candidate is excluded
  or unsupported, this function raises instead of returning a deceptively
  unquantized module.

  :param module: Transformer or other module to modify. The function is not a
    functional/pure transformation: descendants are replaced in place.
  :param quantize_config: Validated config selecting one native FP8 type.
    ``calibrate_fn`` and ``serialize_to`` must be absent; this backend is
    online-only. The current device must satisfy the backend architecture gate.
  :param only_layers: Optional exact full-name allowlist used by the unified
    mixed-precision router; layers outside it are skipped.
  :returns: The same ``module`` object with ``QW8A8Linear`` or
    ``QW8A16Linear`` descendants and quantization metadata. Optional observers
    are attached after replacement, using references captured before mutation.
  """

  if not isinstance(module, nn.Module):
    raise TypeError(f"quantize_fp8 expects nn.Module, got {type(module)}.")
  if quantize_config.quant_type not in _FP8_SUPPORTED_TYPES:
    raise ValueError(f"cache-dit FP8 backend does not support quant_type "
                     f"{quantize_config.quant_type!r}; expected one of "
                     f"{sorted(_FP8_SUPPORTED_TYPES)}.")
  if quantize_config.calibrate_fn is not None or quantize_config.serialize_to is not None:
    raise ValueError("cache-dit FP8 is online-only; calibrate_fn and serialize_to are not "
                     "supported.")
  if not torch.cuda.is_available():
    raise RuntimeError("cache-dit FP8 quantization requires CUDA.")
  capability = torch.cuda.get_device_capability()
  # TODO(tp-sp): add SM100/SM121 CUTLASS FP8 mainloops to enable native FP8 TP-SP/overlap there.
  if capability != (12, 0):
    raise RuntimeError(f"cache-dit FP8 kernels require sm120, got sm{capability[0]}"
                       f"{capability[1]}. Use --quantize-config backend=torchao on this device.")

  from ...utils import check_quantized

  if check_quantized(module):
    logger.warning("Module %s is already quantized, skipping cache-dit FP8.",
                   module.__class__.__name__)
    return module

  repeated_blocks = getattr(module, "_repeated_blocks", None) or quantize_config.repeated_blocks
  plan = dict(quantize_config.precision_plan or {})
  for quant_type in plan.values():
    if quant_type not in _FP8_SUPPORTED_TYPES:
      raise ValueError(f"precision_plan contains {quant_type!r}, but the cache-dit FP8 backend "
                       f"only supports {sorted(_FP8_SUPPORTED_TYPES)}.")
  excluded = list(quantize_config.exclude_layers or [])
  filter_fn = quantize_config.filter_fn

  if quantize_config.regional_quantize and not repeated_blocks:
    logger.warning(
      "%s declares no repeated blocks; cache-dit FP8 will quantize the whole "
      "module. Set repeated_blocks explicitly to keep regional scoping.", module.__class__.__name__)
    regions: list[tuple[str, nn.Module]] = [("", module)]
  elif quantize_config.regional_quantize:
    regions = [(name, submodule) for name, submodule in module.named_modules()
               if submodule.__class__.__name__ in repeated_blocks]
    if not regions:
      raise ValueError(f"Regional cache-dit FP8 found no blocks matching {repeated_blocks}.")
  else:
    regions = [("", module)]

  from ...distributed.tensor_parallel.layers import TensorParallelLinear
  from ...distributed.tensor_parallel.sharding import replace_submodule
  from ..shard import (
    iter_quantizable_linears,
    reject_tp_sp_per_tensor_fp8,
    resolve_layer_quant_type,
  )

  from torch.distributed.tensor import DTensor

  targets: list[tuple[nn.Module, str, str, bool, bool, bool, str, bool]] = []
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
      weight_only = quant_type == "float8_weight_only"
      mode = "per_row" if weight_only else quant_type.removeprefix("float8_")
      reject_tp_sp_per_tensor_fp8(child, mode)
      reason = _mode_supported_reason(inner, mode)
      if reason is not None:
        skipped_layers[full_name] = reason
        logger.warning("[FP8] skipping %s: %s", full_name, reason)
        continue
      is_tp = isinstance(child, TensorParallelLinear)
      weight = getattr(inner, "weight", None)
      is_dtensor = isinstance(weight, DTensor)
      is_sharded_dtensor = is_dtensor and weight.device_mesh.size() > 1
      # Keep only paths/metadata here: holding old linear modules in this list keeps every
      # original BF16 weight alive until the last layer is replaced and doubles peak memory.
      targets.append(
        (region, local_name, full_name, is_tp, is_dtensor, is_sharded_dtensor, mode, weight_only))

  if not targets:
    reasons = "; ".join(f"{name}: {reason}" for name, reason in list(skipped_layers.items())[:5])
    raise ValueError(
      "cache-dit FP8 did not quantize any linear layer. Check repeated_blocks/"
      f"exclude_layers/precision_plan. First skip reasons: {reasons or 'no linear found'}.")

  observer = QuantizeObserver(getattr(quantize_config, "observer", None))

  style_flags = getattr(module, "_tp_layer_style_flags", {})
  if quantize_config.fp8_fused_mlp or observer.enabled:
    if any(is_sharded for _, _, _, _, _, is_sharded, _, _ in targets):
      if quantize_config.fp8_fused_mlp:
        raise ValueError("fp8_fused_mlp=True is not supported with TP-sharded native FP8 layers: "
                         "fused MLP passes call quantized GEMMs directly and bypass the per-layer "
                         "rowwise all-reduce.")
      raise NotImplementedError("QuantizeObserver is not supported with TP-sharded native FP8 "
                                "layers.")
  observer_refs = observer.capture_references(module)
  quantized_layers: list[str] = []
  for region, local_name, full_name, is_tp, is_dtensor, _, mode, weight_only in targets:
    linear_cls = QW8A16Linear if weight_only else QW8A8Linear
    if is_tp:
      child = region.get_submodule(local_name)
      child.replace_local_linear(linear_cls.from_linear(child.linear, mode))
    else:
      source = region.get_submodule(local_name)
      if is_dtensor:
        from .dtensor import quantize_fp8_linear

        replacement = quantize_fp8_linear(source,
                                          mode,
                                          style_flags,
                                          full_name,
                                          weight_only=weight_only)
      else:
        replacement = linear_cls.from_linear(source, mode)
      replace_submodule(region, local_name, replacement)
    quantized_layers.append(full_name)

  logger.info("[FP8] Quantized %d/%d linear layers with %s (cache_dit backend); "
              "%d skipped.", len(quantized_layers), num_linear, quantize_config.quant_type,
              len(skipped_layers))

  module._is_quantized = True
  module._quantize_config = quantize_config
  module._quantize_type = quantize_config.quant_type
  module._exclude_layers = excluded
  module._fp8_quantized_layers = tuple(quantized_layers)
  module._fp8_skipped_layers = dict(skipped_layers)
  if quantize_config.fp8_fused_mlp:
    from .passes import apply_fused_mlp_passes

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
        "(e.g. precision_plan weight-only downgrade); fused targets: %s.", mixed, fused_targets)
    logger.info("[FP8] Applied fused MLP passes to %d target(s): %s.", total, fused_targets)
  if observer_refs:
    observer.attach(module, observer_refs)
  return module


__all__ = ["QW8A8Linear", "QW8A16Linear", "quantize_fp8"]
