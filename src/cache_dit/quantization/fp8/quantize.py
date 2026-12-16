"""Online FP8 quantization workflow for cache-dit's native backend.

This module owns *where* quantization is applied; :mod:`fp8.linear` owns the
runtime W8A8 math. Supported public types map to :class:`QW8A8Linear` modes as
``float8_per_row -> per_row``, ``float8_per_tensor -> per_tensor`` and
``float8_per_block -> per_block``. Weights are quantized once during module
replacement; activations are quantized dynamically on every forward.

The flow is: validate config/device -> select repeated-block regions -> resolve
each layer's precision mode -> capture optional observer references -> replace
eligible ``nn.Linear`` modules (via :mod:`fp8.dtensor` for TP-sharded DTensor
weights) -> attach observers and metadata. Selection honors ``exclude_layers``,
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
from .dtensor import quantize_fp8_linear
from .linear import QW8A8Linear

logger = init_logger(__name__)

_FP8_QUANT_TYPES = frozenset({"float8_per_row", "float8_per_tensor", "float8_per_block"})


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


def _resolve_layer_mode(
  candidate_names: tuple[str, ...],
  base_mode: str,
  precision_plan: dict[str, str] | None,
) -> str:
  """Resolve the longest matching ``precision_plan`` override across ``candidate_names``."""

  if not precision_plan:
    return base_mode
  matches = [(pattern, mode) for pattern, mode in precision_plan.items()
             if any(pattern in name for name in candidate_names)]
  if not matches:
    return base_mode
  return max(matches, key=lambda item: len(item[0]))[1]


def _replace_module(root: nn.Module, local_name: str, replacement: nn.Module) -> None:
  """Replace a descendant module in place.

  :param root: Region root.
  :param local_name: Dot-separated descendant name.
  :param replacement: New module.
  """

  parent_name, _, child_name = local_name.rpartition(".")
  parent = root.get_submodule(parent_name) if parent_name else root
  setattr(parent, child_name, replacement)


def quantize_fp8(module: nn.Module, quantize_config: QuantizeConfig) -> nn.Module:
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
  :returns: The same ``module`` object with ``QW8A8Linear`` descendants and
    quantization metadata. Optional observers are attached after replacement,
    using references captured before mutation.
  """

  if not isinstance(module, nn.Module):
    raise TypeError(f"quantize_fp8 expects nn.Module, got {type(module)}.")
  if quantize_config.quant_type not in _FP8_QUANT_TYPES:
    raise ValueError(f"cache-dit FP8 backend does not support quant_type "
                     f"{quantize_config.quant_type!r}; expected one of {sorted(_FP8_QUANT_TYPES)}.")
  if quantize_config.calibrate_fn is not None or quantize_config.serialize_to is not None:
    raise ValueError("cache-dit FP8 is online-only; calibrate_fn and serialize_to are not "
                     "supported.")
  if not torch.cuda.is_available():
    raise RuntimeError("cache-dit FP8 quantization requires CUDA.")
  capability = torch.cuda.get_device_capability()
  if capability < (10, 0):
    raise RuntimeError(f"cache-dit FP8 kernels require sm100 or newer, got sm{capability[0]}"
                       f"{capability[1]}. Use --quantize-config backend=torchao on this device.")

  from ...utils import check_quantized

  if check_quantized(module):
    logger.warning("Module %s is already quantized, skipping cache-dit FP8.",
                   module.__class__.__name__)
    return module

  repeated_blocks = getattr(module, "_repeated_blocks", None) or quantize_config.repeated_blocks
  plan = dict(quantize_config.precision_plan or {})
  for quant_type in plan.values():
    if quant_type not in _FP8_QUANT_TYPES:
      raise ValueError(f"precision_plan contains {quant_type!r}, but the cache-dit FP8 backend "
                       f"only supports {sorted(_FP8_QUANT_TYPES)}.")
  excluded = list(quantize_config.exclude_layers or [])
  filter_fn = quantize_config.filter_fn
  style_flags = getattr(module, "_tp_layer_style_flags", {})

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

  # TODO(tp-sp): Zero-DTensor native TP wraps local nn.Linear inside TensorParallelLinear; unwrap it
  # here so native FP8 quantizes child.linear in place and matches pre-fusion source layer names.
  from ...distributed.config import (
    tp_linear_candidate_names,
    tp_linear_class,
    validate_tp_compatibility,
  )

  tp_linear_cls = tp_linear_class()
  targets: list[tuple[nn.Module, str, str, nn.Module, str]] = []
  skipped_layers: dict[str, str] = {}
  seen_linears: set[int] = set()
  num_linear = 0
  for prefix, region in regions:
    for local_name, child in region.named_modules():
      is_tp_linear = tp_linear_cls is not None and isinstance(child, tp_linear_cls)
      inner = child.linear if is_tp_linear else child
      if not isinstance(inner, nn.Linear) or id(inner) in seen_linears:
        continue
      seen_linears.add(id(inner))
      full_name = f"{prefix}.{local_name}" if prefix and local_name else (local_name or prefix)
      # Match wrapper, inner `.linear`, and pre-fusion source names consistently with TorchAO.
      candidate_names = (
        tp_linear_candidate_names(full_name, child) if is_tp_linear else (full_name, ))
      num_linear += 1
      if any(pattern in name for pattern in excluded for name in candidate_names):
        continue
      if filter_fn is not None and not filter_fn(inner, full_name):
        continue
      quant_type = _resolve_layer_mode(candidate_names, quantize_config.quant_type, plan)
      # TODO(tp-sp): float8_per_tensor is not yet supported on shard_seq TP-SP layers.
      if is_tp_linear and child.is_sequence_parallel:
        validate_tp_compatibility(
          tp_backend="native",
          tp_sequence_parallel=True,
          quant_type=quant_type,
        )
      mode = quant_type.removeprefix("float8_")
      reason = _mode_supported_reason(inner, mode)
      if reason is not None:
        skipped_layers[full_name] = reason
        logger.warning("[FP8] skipping %s: %s", full_name, reason)
        continue
      targets.append((region, local_name, full_name, child, mode))

  if not targets:
    reasons = "; ".join(f"{name}: {reason}" for name, reason in list(skipped_layers.items())[:5])
    raise ValueError(
      "cache-dit FP8 did not quantize any linear layer. Check repeated_blocks/"
      f"exclude_layers/precision_plan. First skip reasons: {reasons or 'no linear found'}.")

  observer = QuantizeObserver(getattr(quantize_config, "observer", None))
  if quantize_config.fp8_fused_mlp or observer.enabled:
    from torch.distributed.tensor import DTensor

    if any(
        isinstance(child.weight, DTensor) and child.weight.device_mesh.size() > 1
        for _, _, _, child, _ in targets):
      if quantize_config.fp8_fused_mlp:
        raise ValueError("fp8_fused_mlp=True is not supported with TP-sharded native FP8 layers: "
                         "fused MLP passes call quantized GEMMs directly and bypass the per-layer "
                         "rowwise all-reduce.")
      raise NotImplementedError("QuantizeObserver is not supported with TP-sharded native FP8 "
                                "layers.")

  observer_refs = observer.capture_references(module)
  quantized_layers: list[str] = []
  for region, local_name, full_name, child, mode in targets:
    if tp_linear_cls is not None and isinstance(child, tp_linear_cls):
      # TODO(tp-sp): Replace inner local linear on TensorParallelLinear without DTensor wrapping.
      child.replace_local_linear(QW8A8Linear.from_linear(child.linear, mode))
    else:
      replacement = quantize_fp8_linear(child, mode, style_flags, full_name)
      _replace_module(region, local_name, replacement)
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
    total = sum(fused_targets.values())
    if total == 0:
      raise ValueError("fp8_fused_mlp=True found no supported GELU or SwiGLU MLP structures.")
    module._fp8_fused_mlp_targets = fused_targets
    logger.info("[FP8] Applied fused MLP passes to %d target(s): %s.", total, fused_targets)
  if observer_refs:
    observer.attach(module, observer_refs)
  return module


__all__ = ["QW8A8Linear", "quantize_fp8"]
