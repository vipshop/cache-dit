"""Execution of exact auto-precision plans without calibration or substring routing."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Mapping

import torch
from torch import nn

from .auto_precision_plan import _validate_plan_execution
from .auto_precision_plan import load_auto_precision_plan
from .auto_precision_plan import validate_auto_precision_plan
from .auto_precision_plan import validate_auto_precision_plan_data
from .precision_plan import apply_fused_passes
from .precision_plan import native_family
from .precision_plan import run_group
from .precision_plan import set_mixed_metadata


def _require_exact(stage: str, requested: list[str], actual: list[str]) -> None:
  requested_set = set(requested)
  actual_set = set(actual)
  duplicates = sorted({name for name in actual if actual.count(name) > 1})
  if requested_set == actual_set and len(actual) == len(actual_set):
    return
  missing = sorted(requested_set - actual_set)
  extra = sorted(actual_set - requested_set)
  raise RuntimeError(f"auto_precision replay {stage} mismatch: missing={missing}, extra={extra}, "
                     f"duplicates={duplicates}.")


def _validate_bf16_layers(module: nn.Module, names: list[str]) -> None:
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  for name in names:
    target = module.get_submodule(name)
    if isinstance(target, TensorParallelLinear):
      target = target.linear
    if type(target) is not nn.Linear or target.weight.dtype != torch.bfloat16:
      raise RuntimeError(f"auto_precision replay BF16 layer {name!r} was not restored as an exact "
                         "BF16 nn.Linear shell.")


def execute_auto_precision_plan(module: nn.Module, config: Any, plan: Mapping[str,
                                                                              Any]) -> nn.Module:
  """Execute a previously validated exact plan and verify every resulting layer set."""
  plan = validate_auto_precision_plan_data(plan)
  from .auto_precision import _validate_plan_report_for_replay

  _validate_plan_report_for_replay(plan)
  _validate_plan_execution(config, plan)
  low_layers = dict(plan["low_layers"])
  high_layers = dict(plan["high_layers"])
  bf16_high = sorted(name for name, quant_type in high_layers.items() if quant_type == "bf16")
  groups: dict[str, list[str]] = {}
  for name, quant_type in low_layers.items():
    groups.setdefault(quant_type, []).append(name)
  for name, quant_type in high_layers.items():
    if quant_type != "bf16":
      groups.setdefault(quant_type, []).append(name)
  for names in groups.values():
    names.sort()

  fp8_layers: list[str] = []
  fp8_skipped: dict[str, str] = {}
  fp4_layers: list[str] = []
  fp4_skipped: dict[str, str] = {}
  for quant_type, names in groups.items():
    quantized, skipped = run_group(module, config, quant_type, names)
    _require_exact(f"{quant_type} pass", names, quantized)
    if native_family(quant_type) == "fp8":
      fp8_layers.extend(quantized)
      fp8_skipped.update(skipped)
    else:
      fp4_layers.extend(quantized)
      fp4_skipped.update(skipped)

  expected_fp8 = sorted(name for name, quant_type in (*low_layers.items(), *high_layers.items())
                        if native_family(quant_type) == "fp8")
  expected_fp4 = sorted(name for name, quant_type in (*low_layers.items(), *high_layers.items())
                        if native_family(quant_type) == "nvfp4")
  _require_exact("final FP8 set", expected_fp8, fp8_layers)
  _require_exact("final NVFP4 set", expected_fp4, fp4_layers)
  _validate_bf16_layers(module, bf16_high)

  uses_nvfp4 = any(
    native_family(quant_type) == "nvfp4"
    for quant_type in (plan["low_quant_type"], *low_layers.values(), *high_layers.values()))
  recipe = dict(plan["fp4_kwargs"])
  effective = dataclasses.replace(config,
                                  auto_precision=None,
                                  precision_plan=None,
                                  exclude_layers=list(config.exclude_layers or []),
                                  _auto_precision_has_nvfp4=uses_nvfp4,
                                  fp4_kwargs=recipe or None)
  set_mixed_metadata(module, effective, fp8_layers, fp8_skipped, fp4_layers, fp4_skipped)
  actual_fp8 = list(getattr(module, "_fp8_quantized_layers", ()))
  actual_fp4 = list(getattr(module, "_fp4_quantized_layers", ()))
  _require_exact("metadata FP8 set", expected_fp8, actual_fp8)
  _require_exact("metadata NVFP4 set", expected_fp4, actual_fp4)
  auto_result = {
    **dict(plan.get("report") or {}),
    "policy": "replay",
    "low_quant_type": plan["low_quant_type"],
    "high_layers": dict(high_layers),
    "low_layers": dict(low_layers),
    "precision_plan": {},
    "exclude_layers": list(config.exclude_layers or []),
  }
  module._auto_precision_result = auto_result
  module._auto_precision_plan = copy.deepcopy(plan)
  apply_fused_passes(module, config)
  return module


def prepare_auto_precision_replay(module: nn.Module,
                                  config: Any,
                                  *,
                                  plan: Mapping[str, Any] | None = None) -> dict[str, Any]:
  """Validate a replay plan before any transactional weight snapshot is taken."""
  from .auto_precision import _validate_plan_report_for_replay

  auto = config.get_auto_precision()
  if auto.get("policy") != "replay":
    raise ValueError("auto_precision replay execution requires policy='replay' and plan_path.")
  if plan is None:
    plan = load_auto_precision_plan(auto["plan_path"])
  _validate_plan_report_for_replay(plan)
  _validate_plan_execution(config, plan)
  quant_types = {plan["low_quant_type"], *plan["high_layers"].values()}
  if config.fp4_kwargs is not None and not any(
      native_family(qtype) == "nvfp4" for qtype in quant_types):
    raise ValueError("auto_precision fp4_kwargs requires at least one NVFP4 layer in the exact "
                     "replay plan.")
  return validate_auto_precision_plan(module, config, plan)


def replay_auto_precision(module: nn.Module,
                          config: Any,
                          *,
                          plan: Mapping[str, Any] | None = None) -> nn.Module:
  """Load, validate and execute the exact plan named by ``auto_precision.plan_path``."""
  resolved = prepare_auto_precision_replay(module, config, plan=plan)
  return execute_auto_precision_plan(module, config, resolved)


__all__ = ["execute_auto_precision_plan", "prepare_auto_precision_replay", "replay_auto_precision"]
