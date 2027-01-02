"""Shared native FP8/NVFP4 layer selection used by online quantization and streaming.

Public contract:

- :class:`NativeTarget` carries every field the online FP8 path needs for its legacy
  8-tuple ``(region, local_name, full_name, is_tp, is_dtensor, is_sharded_dtensor, mode,
  weight_only)`` plus ``candidate_names`` and the FP4 ``quant_type`` field. ``quantize_fp8``
  consumes those fields; ``quantize_fp4`` consumes ``quant_type``.
- :func:`select_native_targets` returns :class:`NativeSelection` with ``targets`` (in scan
  order), ``skipped_layers`` (support-rejection reasons), ``num_linear`` (candidates after
  ``only_layers`` filtering) and ``regions``. It preserves the online skip/log/error
  semantics: equal-length conflicting ``precision_plan`` matches raise ``ValueError`` before
  exclusions or any layer replacement; non-conflicting excluded/filtered layers are skipped,
  with one aggregated warning when explicit plan patterns matched only excluded/filtered
  layers; unsupported layers are recorded in ``skipped_layers`` with a ``log_tag`` warning;
  and an unsupported resolved type raises unless ``skip_unsupported_types`` is set (the FP4
  backend historically skipped it).
- :func:`native_layer_support` returns ``(skip_reason, mode, weight_only)`` and runs the
  per-backend TP-SP guards, so streaming binding and online quantization share one rule set.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from ..logger import init_logger

logger = init_logger(__name__)

NATIVE_NVFP4_TYPES = frozenset({"nvfp4", "nvfp4_weight_only"})
NATIVE_FP8_TYPES = frozenset({
  "float8_per_row",
  "float8_per_tensor",
  "float8_per_block",
  "float8_weight_only",
})
NATIVE_QUANT_TYPES = NATIVE_FP8_TYPES | NATIVE_NVFP4_TYPES


class NativeTarget(NamedTuple):
  """One layer selected for native FP8/NVFP4 quantization.

  The record holds metadata only (no strong ``child``/``inner`` module references) so the
  online FP8 replacement loop can release each replaced BF16 linear immediately. ``region`` is
  the scanned root/repeated block, matching the legacy 8-tuple layout
  ``(region, local_name, full_name, is_tp, is_dtensor, is_sharded_dtensor, mode, weight_only)``
  plus the FP4 ``quant_type`` and ``candidate_names`` fields.
  """

  region: nn.Module
  local_name: str
  full_name: str
  candidate_names: tuple[str, ...]
  quant_type: str
  mode: str | None
  weight_only: bool
  is_tp: bool
  is_dtensor: bool
  is_sharded_dtensor: bool


class NativeSelection(NamedTuple):
  """Result of one shared native selection pass."""

  targets: tuple[NativeTarget, ...]
  skipped_layers: dict[str, str]
  num_linear: int
  regions: tuple[tuple[str, nn.Module], ...]


def resolve_native_regions(
  module: torch.nn.Module,
  config,
  *,
  label: str,
) -> list[tuple[str, torch.nn.Module]]:
  """Return ``(prefix, region)`` pairs honoring ``regional_quantize`` and ``repeated_blocks``."""

  repeated_blocks = getattr(module, "_repeated_blocks", None) or config.repeated_blocks
  if config.regional_quantize:
    if not repeated_blocks:
      logger.warning(
        "%s declares no repeated blocks; %s will quantize the whole module. "
        "Set repeated_blocks explicitly to keep regional scoping.", module.__class__.__name__,
        label)
      return [("", module)]
    regions = [(name, submodule) for name, submodule in module.named_modules()
               if submodule.__class__.__name__ in repeated_blocks]
    if not regions:
      raise ValueError(f"Regional {label} found no blocks matching {repeated_blocks}.")
    return regions
  return [("", module)]


def native_layer_support(child: nn.Module, inner: nn.Linear,
                         quant_type: str) -> tuple[str | None, str | None, bool]:
  """Return ``(skip_reason, mode, weight_only)`` for one native target type."""

  if quant_type in NATIVE_FP8_TYPES:
    from .fp8.quantize import _mode_supported_reason
    from .shard import reject_tp_sp_per_tensor_fp8

    weight_only = quant_type == "float8_weight_only"
    mode = "per_row" if weight_only else quant_type.removeprefix("float8_")
    reject_tp_sp_per_tensor_fp8(child, mode)
    return _mode_supported_reason(inner, mode), mode, weight_only
  if quant_type in NATIVE_NVFP4_TYPES:
    from .fp4.quantize import _supported_reason

    return _supported_reason(inner), None, quant_type == "nvfp4_weight_only"
  raise ValueError(f"Unsupported native quant_type {quant_type!r}.")


def select_native_targets(
  module: nn.Module,
  config,
  *,
  allowed_types: frozenset[str],
  label: str,
  log_tag: str,
  only_layers: set[str] | None = None,
  resolve_conflicts: bool = False,
  skip_unsupported_types: bool = False,
  plan_error_label: str | None = None,
) -> NativeSelection:
  """Select native FP8/NVFP4 targets with the shared online/streaming rules.

  :param module: Module to scan.
  :param config: Quantization config providing quant_type/precision_plan/exclude_layers.
  :param allowed_types: Quant types accepted by the caller.
  :param label: Backend label used in regional error and warning messages.
  :param log_tag: Log prefix used for skipped layers.
  :param only_layers: Optional exact full-name allowlist.
  :param resolve_conflicts: Retained for signature backward compatibility; equal-length
    conflicting precision_plan matches are always rejected before exclusions.
  :param skip_unsupported_types: Silently skip a resolved type outside ``allowed_types``
    (preserves the legacy FP4 behavior) instead of raising.
  :param plan_error_label: Backend label used in precision_plan validation errors; defaults
    to ``label``.
  :returns: The selected targets, skipped reasons, linear count, and scanned regions.
  """

  plan = dict(config.precision_plan or {})
  error_label = plan_error_label or label
  for quant_type in plan.values():
    if quant_type not in allowed_types:
      raise ValueError(f"precision_plan contains {quant_type!r}, but the {error_label} backend "
                       f"only supports {sorted(allowed_types)}.")
  excluded = list(config.exclude_layers or [])
  filter_fn = config.filter_fn
  regions = resolve_native_regions(module, config, label=label)
  from torch.distributed.tensor import DTensor

  from ..distributed.tensor_parallel.layers import TensorParallelLinear
  from .shard import _resolve_plan_type_for_names, iter_quantizable_linears
  from .shard import lora_factor_module_names
  if only_layers is not None:
    lora_names = set()
    for prefix, region in regions:
      lora_names.update(lora_factor_module_names(region, prefix))
    explicit_lora = sorted(lora_names & only_layers)
    if explicit_lora:
      raise ValueError(
        f"only_layers names LoRA adapter factor modules {explicit_lora}; cache-dit keeps LoRA "
        "factors in their original precision and only quantizes the wrapper's base_layer "
        "(e.g. '<module>.base_layer'). Remove the LoRA factor names from only_layers.")

  targets: list[NativeTarget] = []
  skipped_layers: dict[str, str] = {}
  seen_linears: set[int] = set()
  num_linear = 0
  effective_patterns: set[str] = set()
  blocked_by_exclude: dict[str, int] = {}
  blocked_by_filter: dict[str, int] = {}
  for prefix, region in regions:
    for local_name, full_name, child, inner, candidate_names in iter_quantizable_linears(
        region, prefix, seen_linears):
      quant_type, matched, conflicts = _resolve_plan_type_for_names(candidate_names,
                                                                    config.quant_type, plan)
      if conflicts:
        raise ValueError(f"Conflicting precision_plan patterns for layer {full_name!r}: "
                         f"{conflicts}; use different pattern lengths to set priority.")
      if only_layers is not None and full_name not in only_layers:
        continue
      num_linear += 1
      excluded_hit = any(pattern in name for pattern in excluded for name in candidate_names)
      filtered_hit = (not excluded_hit and filter_fn is not None
                      and not filter_fn(inner, full_name))
      if matched:
        if excluded_hit or filtered_hit:
          blocked = blocked_by_exclude if excluded_hit else blocked_by_filter
          for pattern in matched:
            blocked[pattern] = blocked.get(pattern, 0) + 1
        else:
          effective_patterns.update(matched)
      if excluded_hit or filtered_hit:
        continue
      if quant_type not in allowed_types:
        if skip_unsupported_types:
          continue
        raise ValueError(f"Resolved quant_type {quant_type!r} for layer {full_name!r} is not "
                         f"supported by the {label} backend; expected {sorted(allowed_types)}.")
      reason, mode, weight_only = native_layer_support(child, inner, quant_type)
      if reason is not None:
        skipped_layers[full_name] = reason
        logger.warning("[%s] skipping %s: %s", log_tag, full_name, reason)
        continue
      is_tp = isinstance(child, TensorParallelLinear)
      weight = getattr(inner, "weight", None)
      is_dtensor = isinstance(weight, DTensor)
      is_sharded_dtensor = is_dtensor and weight.device_mesh.size() > 1
      targets.append(
        NativeTarget(
          region=region,
          local_name=local_name,
          full_name=full_name,
          candidate_names=tuple(candidate_names),
          quant_type=quant_type,
          mode=mode,
          weight_only=weight_only,
          is_tp=is_tp,
          is_dtensor=is_dtensor,
          is_sharded_dtensor=is_sharded_dtensor,
        ))
  swallowed = sorted(pattern for pattern in plan if pattern not in effective_patterns and (
    blocked_by_exclude.get(pattern) or blocked_by_filter.get(pattern)))
  if swallowed:
    details = ", ".join(f"{pattern!r} ({blocked_by_exclude.get(pattern, 0)} excluded, "
                        f"{blocked_by_filter.get(pattern, 0)} filtered)"
                        for pattern in swallowed[:8])
    if len(swallowed) > 8:
      details = f"{details}, +{len(swallowed) - 8} more"
    logger.warning(
      "[%s] precision_plan pattern(s) %s matched only layers removed by exclude_layers/filter_fn; "
      "no layer used them. Check exclude_layers (default substrings include 'mod'/'embed') or "
      "filter_fn.", log_tag, details)
  return NativeSelection(targets=tuple(targets),
                         skipped_layers=skipped_layers,
                         num_linear=num_linear,
                         regions=tuple(regions))


def svdq_candidate_regions(module: nn.Module, config) -> list[tuple[str, nn.Module]]:
  """Return the ``(prefix, region)`` pairs an SVDQ run scans.

  Online SVDQ quantization keeps the legacy scope rule, which differs from
  :func:`resolve_native_regions`: the root module is never treated as a repeated block and a
  missing ``repeated_blocks`` declaration falls back to whole-module quantization. A declared
  ``repeated_blocks`` class that matches nothing fails closed with the same error online
  quantization raises, so an offline run never silently widens to the whole model.

  :param module: Module to scan.
  :param config: SVDQ quantization config providing ``repeated_blocks``.
  :returns: Non-empty list of ``(prefix, region)`` pairs.
  :raises ValueError: If ``regional_quantize`` names block classes the module does not contain.
  """

  repeated_blocks = getattr(module, "_repeated_blocks",
                            config.repeated_blocks if config.repeated_blocks else None)
  if config.regional_quantize and not repeated_blocks:
    logger.warning(
      "%s declares no repeated blocks, so regional quantization cannot scope the denoising "
      "stack. Falling back to whole-module quantization; check the layer allow/deny lists if "
      "that is unintended.", module.__class__.__name__)
  if config.regional_quantize and repeated_blocks:
    regions = [(name, submodule) for name, submodule in module.named_modules()
               if name and submodule.__class__.__name__ in repeated_blocks]
    if not regions:
      raise ValueError(f"Regional SVDQ PTQ failed because repeated block classes {repeated_blocks} "
                       "were not found in the target module.")
    return regions
  return [("", module)]


def select_svdq_targets(module: nn.Module, config) -> list[str]:
  """Return the SVDQ candidate layer names of one module or meta shell.

  Selection runs the same :func:`~cache_dit.quantization.svdquant.quantizer.
  svdq_layer_candidate_reason` predicate that :class:`~cache_dit.quantization.svdquant.ptq.
  SVDQPTQContext` uses online, so an offline streaming conversion selects exactly the layers
  online quantization would repack.

  :param module: Module or ``device="meta"`` shell to scan.
  :param config: SVDQ quantization config.
  :returns: Candidate full module names in scan order.
  :raises ValueError: If the declared repeated blocks are missing, or if no candidate survives
    the filter, exclude and geometry rules.
  """

  from .shard import iter_quantizable_linears
  from .svdquant.quantizer import svdq_layer_candidate_reason

  rank = config.get_svdq_rank()
  precision = config.get_svdq_precision()
  excluded = tuple(config.exclude_layers or ())
  filter_fn = config.filter_fn
  names: list[str] = []
  skipped: list[str] = []
  seen_names: set[str] = set()
  seen_linears: set[int] = set()
  for prefix, region in svdq_candidate_regions(module, config):
    for _, layer_name, _, inner, candidate_names in iter_quantizable_linears(
        region, prefix, seen_linears):
      if layer_name in seen_names:
        continue
      seen_names.add(layer_name)
      reason = svdq_layer_candidate_reason(
        layer_name,
        inner,
        rank=rank,
        precision=precision,
        exclude_layers=excluded,
        filter_fn=filter_fn,
        candidate_names=candidate_names,
      )
      if reason is not None:
        skipped.append(f"{layer_name} -> {reason}")
        continue
      names.append(layer_name)
  if not names:
    raise ValueError("SVDQ found no quantizable Linear layers in the target module. "
                     f"Skipped layers: {skipped}.")
  return names
