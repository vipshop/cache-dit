"""Lightweight automatic mixed-precision planning and quantization (v1).

Role groups (QKV, SwiGLU/GEGLU MLP, fused MLP pairs) are allocated the high precision type under a
parameter budget, either from QuantizeObserver group-level error statistics or from a calibration-
free late-block role ordering.
"""

import dataclasses
import inspect
import itertools
import math
import re
import statistics
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..distributed.context_parallel.hooks import HookRegistry
from ..logger import init_logger
from .auto_precision_plan import build_auto_precision_plan
from .auto_precision_transaction import AutoPrecisionTransaction
from .config import QuantizeConfig
from .observers import QuantizationObserverConfig, QuantizeObserver
from .precision_plan import (
  LayerMeta,
  apply_fused_passes,
  collect_auto_meta,
  execute_groups,
  native_family,
  require_exact_quantized_layers,
  run_group,
  set_mixed_metadata,
)

logger = init_logger(__name__)

_QKV_TOKENS = frozenset({
  "to_q",
  "to_k",
  "to_v",
  "q_proj",
  "k_proj",
  "v_proj",
  "add_q_proj",
  "add_k_proj",
  "add_v_proj",
  "query",
  "key",
  "value",
  "to_qkv",
  "qkv_proj",
})
_BLOCK_RE = re.compile(r"(?:^|\.)(?:single_transformer_blocks|double_blocks|transformer_blocks|"
                       r"blocks|layers)\.(\d+)(?:\.|$)")
_ROLE_PRIORITY = {"proj_out": 0, "attn_out": 0, "mlp": 1, "qkv": 2, "norm": 3, "other": 4}


@dataclass(frozen=True)
class RoleGroup:
  """One atomic precision-allocation unit."""

  name: str
  role: str
  layer_names: tuple[str, ...]
  num_params: int


@dataclass(frozen=True)
class _CalibrationCallPlan:
  """Resolved way to call one calibration callback for a policy."""

  positional: bool
  keyword_names: tuple[str, ...]


def _preflight_calibration_callback(callback: Any, policy: str) -> _CalibrationCallPlan:
  """Validate ``calibration_fn`` before any layer collection or module mutation.

  Observer callbacks may be zero-argument callables, single positional ``lambda m`` callables,
  ``module=`` / ``model=`` keyword callbacks or ``**kwargs`` callbacks; observers never receive
  ``phase``. Gradient callbacks (reserved for AP-6) must accept ``phase`` or ``**kwargs``.

  :param callback: User calibration callable.
  :param policy: ``observer`` or reserved ``gradient``.
  :returns: Invocation plan consumed by :func:`_invoke_calibration_callback`.
  :raises TypeError: When the signature has required parameters the policy cannot supply.
  """

  if policy not in ("observer", "gradient"):
    raise ValueError(f"Unsupported calibration callback policy {policy!r}.")
  if not callable(callback):
    raise TypeError(f"auto_precision calibration_fn must be callable, got {type(callback)}.")
  try:
    signature = inspect.signature(callback)
  except (TypeError, ValueError) as exc:
    raise TypeError(
      f"auto_precision calibration_fn {callback!r} has no inspectable signature; pass a Python "
      "callable with explicit parameters or **kwargs.") from exc

  parameters = list(signature.parameters.values())
  has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)
  has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters)
  if policy == "gradient":
    phase_param = next((p for p in parameters if p.name == "phase"), None)
    phase_accepts_keyword = phase_param is not None and phase_param.kind in (
      inspect.Parameter.POSITIONAL_OR_KEYWORD,
      inspect.Parameter.KEYWORD_ONLY,
    )
    if not has_var_kw and not phase_accepts_keyword:
      raise TypeError(
        "auto_precision policy='gradient' calibration_fn must accept a keyword 'phase' "
        f"parameter or **kwargs; got signature {signature}.")
  required = [
    p for p in parameters
    if p.default is inspect.Parameter.empty and p.kind not in (inspect.Parameter.VAR_POSITIONAL,
                                                               inspect.Parameter.VAR_KEYWORD)
  ]
  if policy == "observer":
    required_phase = [p.name for p in required if p.name == "phase"]
    if required_phase:
      raise TypeError(
        f"auto_precision calibration_fn {callback!r} has unsupported required parameter(s) "
        "['phase'] for policy='observer'; observer calibration never passes phase. Remove the "
        "required phase parameter or accept **kwargs.")

  available = ("module", "model") + (("phase", ) if policy == "gradient" else ())
  subsets = []
  for size in range(len(available), -1, -1):
    for indices in itertools.combinations(range(len(available)), size):
      subsets.append(tuple(available[index] for index in indices))

  probe = object()
  candidates: list[_CalibrationCallPlan] = []
  for positional in (False, True):
    for keyword_names in subsets:
      args = (probe, ) if positional else ()
      kwargs = {name: probe for name in keyword_names}
      try:
        signature.bind(*args, **kwargs)
      except TypeError:
        continue
      candidates.append(_CalibrationCallPlan(positional, keyword_names))
  if not candidates:
    best_unbound: list[str] | None = None
    for positional in (False, True):
      for keyword_names in subsets:
        args = (probe, ) if positional else ()
        kwargs = {name: probe for name in keyword_names}
        try:
          bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
          continue
        unbound = [p.name for p in required if p.name not in bound.arguments]
        if best_unbound is None or len(unbound) < len(best_unbound):
          best_unbound = unbound
    unbound_names = best_unbound if best_unbound is not None else [p.name for p in required]
    supported = ("fn(), fn(m), fn(module=..., model=...), or fn(**kwargs)" +
                 (" with phase=..." if policy == "gradient" else ""))
    raise TypeError(
      f"auto_precision calibration_fn {callback!r} has unsupported required parameter(s) "
      f"{unbound_names} for policy={policy!r}; supported forms are {supported}; observer calls "
      "never pass phase.")

  def _preference(plan: _CalibrationCallPlan):
    prefer_positional_varargs = 0 if (plan.positional and has_var_pos and not has_var_kw) else 1
    return (-len(plan.keyword_names), prefer_positional_varargs, 0 if plan.positional else 1)

  return sorted(candidates, key=_preference)[0]


def _invoke_calibration_callback(callback: Any,
                                 module: nn.Module,
                                 plan: _CalibrationCallPlan,
                                 *,
                                 policy: str,
                                 phase: str | None = None) -> Any:
  """Invoke a preflighted calibration callback for ``policy``."""

  args = (module, ) if plan.positional else ()
  kwargs: dict[str, Any] = {}
  for name in plan.keyword_names:
    if name == "module":
      kwargs["module"] = module
    elif name == "model":
      kwargs["model"] = module
    elif name == "phase" and policy == "gradient":
      if phase is None:
        raise ValueError("auto_precision gradient calibration requires a phase.")
      kwargs["phase"] = phase
  return callback(*args, **kwargs)


def _compiled_callable_reason(fn: Any) -> bool:
  """Whether ``fn`` carries a Dynamo compile context in its closure."""

  pending = [fn]
  seen: set[int] = set()
  while pending:
    current = pending.pop()
    if current is None or id(current) in seen:
      continue
    seen.add(id(current))
    if type(current).__name__ in ("OptimizeContext", "_TorchDynamoContext", "OptimizedModule"):
      return True
    if getattr(current, "_torchdynamo_orig_callable", None) is not None:
      return True
    for cell in getattr(current, "__closure__", None) or ():
      try:
        contents = cell.cell_contents
      except ValueError:
        continue
      if type(contents).__name__ in ("OptimizeContext", "_TorchDynamoContext"):
        return True
    for attribute in ("__wrapped__", "__func__", "func"):
      nested = getattr(current, attribute, None)
      if nested is not None and nested is not current:
        pending.append(nested)
  return False


def _compiled_surface_reason(module: nn.Module) -> str | None:
  dynamo = getattr(torch, "_dynamo", None)
  optimized_cls = getattr(dynamo, "OptimizedModule", ()) if dynamo is not None else ()
  for name, sub in module.named_modules():
    label = name or "<root>"
    if getattr(sub, "_orig_mod", None) is not None or (optimized_cls
                                                       and isinstance(sub, optimized_cls)):
      return f"a compiled wrapper is live at {label!r}"
    if getattr(sub, "_compiled_call_impl", None) is not None:
      return f"a compiled call implementation is live at {label!r}"
    if getattr(sub, "dynamo_ctx", None) is not None:
      return f"a torch.compile context is attached at {label!r}"
    if getattr(sub, "_is_torch_compile", False):
      return f"a compiled transformer marker is set at {label!r}"
    instance_forward = sub.__dict__.get("forward")
    if instance_forward is not None and _compiled_callable_reason(instance_forward):
      return f"a compiled instance forward is installed at {label!r}"
  return None


def _live_calibration_surface_reason(module: nn.Module) -> str | None:
  for name, sub in module.named_modules():
    label = name or "<root>"
    installer = getattr(sub, "_cache_dit_v2_installer", None)
    if installer is not None:
      state = "installed" if getattr(installer, "installed", False) else "pending"
      return f"cache v2 installer is {state} at {label!r}"
    if getattr(sub, "_cache_dit_v2_installed", False):
      return f"cache v2 is installed at {label!r}"
    installer_ref = sub.__dict__.get("_cache_dit_v2_installer_ref")
    if installer_ref is not None:
      target = installer_ref() if callable(installer_ref) else installer_ref
      state = "installed" if getattr(target, "installed", False) else "pending"
      return f"cache v2 installer is {state} at {label!r}"
    if getattr(sub, "_cache_dit_instrumentation", None) is not None:
      return f"cache v2 instrumentation is live at {label!r}"
    if getattr(sub, "_cache_dit_cache_mode", None) == "v2":
      return f"cache v2 mode is installed at {label!r}"
  for name, sub in module.named_modules():
    label = name or "<root>"
    if getattr(sub, "_cache_dit_cache_mode", None) == "v2":
      continue
    if (getattr(sub, "_is_cached", False)
        or getattr(sub, "_cache_dit_cached_forward", None) is not None
        or getattr(sub, "_original_forward", None) is not None):
      return f"cache v1 is live at {label!r}"
  compiled_reason = _compiled_surface_reason(module)
  if compiled_reason is not None:
    return compiled_reason
  for name, sub in module.named_modules():
    label = name or "<root>"
    handles = getattr(sub, "_cache_dit_layerwise_offload_handles", None)
    if handles:
      return f"layerwise offload is live at {label!r}"
    hf_hook = getattr(sub, "_hf_hook", None)
    if hf_hook is not None and (getattr(hf_hook, "pre_forward", None) is not None
                                or getattr(hf_hook, "hooks", None) is not None):
      return f"accelerate/offload hook is live at {label!r}"
  return None


def _hook_registry_forward_reason(module: nn.Module) -> str | None:
  for name, sub in module.named_modules():
    registry = sub.__dict__.get(HookRegistry._registry_attr)
    if registry is None or getattr(registry, "_module_ref", None) is not sub:
      continue
    if sub.__dict__.get("forward") is not None:
      return f"HookRegistry owns an instance forward at {(name or '<root>')!r}"
  return None


def _preflight_live_calibration_surface(module: nn.Module, policy: str) -> None:
  reason = _live_calibration_surface_reason(module)
  if reason is None:
    return
  raise RuntimeError(
    f"auto_precision policy={policy!r} live calibration cannot run while {reason}; PR-AP-1 does "
    "not suspend cache, compile or offload wrappers. Use policy='fixed_role' or policy='replay', "
    "or quantize before enable_cache()/compile/offload (quantize before enable_cache).")


def _preflight_fused_surface(module: nn.Module, config: QuantizeConfig) -> None:
  if not (getattr(config, "fp8_fused_mlp", False) or getattr(config, "fp4_fused_mlp", False)):
    return
  reasons = []
  surface = _live_calibration_surface_reason(module)
  if surface is not None:
    reasons.append(surface)
  hook_registry = _hook_registry_forward_reason(module)
  if hook_registry is not None:
    reasons.append(hook_registry)
  if not reasons:
    return
  raise RuntimeError(
    "auto_precision fused MLP passes (fp8_fused_mlp/fp4_fused_mlp) are not supported while "
    f"{'; '.join(reasons)}; AP-2 keeps cache/compile/offload/HookRegistry state untouched. "
    "Disable fp8_fused_mlp/fp4_fused_mlp or quantize before enable_cache()/compile/offload.")


def _active_tp_overlap_reason(module: nn.Module) -> str | None:
  for name, sub in module.named_modules():
    label = name or "<root>"
    if getattr(sub, "_cache_dit_tp_overlap_sessions", None):
      return f"TP overlap sessions are active at {label!r}"
    if getattr(sub, "_cache_dit_tp_overlap_pending", False):
      return f"TP overlap is pending at {label!r}"
    if getattr(sub, "_overlap_plan", None) is not None:
      return f"TP overlap is bound at {label!r}"
  return None


def preflight_tp_overlap_sessions(module: nn.Module) -> None:
  """Reject active TP overlap sessions before dispatch releases or rebinds them.

  :param module: Root module or compiled wrapper about to be quantized.
  :raises NotImplementedError: When TP overlap sessions or pending overlap markers are live.
  """

  from ..distributed.context_parallel.hooks import unwrap_module

  reason = _active_tp_overlap_reason(module)
  if reason is None and unwrap_module(module) is not module:
    reason = _active_tp_overlap_reason(unwrap_module(module))
  if reason is not None:
    raise NotImplementedError(
      f"auto_precision does not support active TP overlap: {reason}; release TP overlap before "
      "quantizing or disable tp_overlap.")


def _preflight_tp_support(module: nn.Module, *, policy: str, config: QuantizeConfig) -> str | None:
  from torch.distributed.tensor import DTensor

  from ..distributed.tensor_parallel.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelLinear,
  )
  from .shard import TpShardLinearMixin

  overlap_reason = _active_tp_overlap_reason(module)
  if overlap_reason is not None:
    raise NotImplementedError(
      f"auto_precision does not support active TP overlap: {overlap_reason}.")
  native_wrappers: list[str] = []
  for name, sub in module.named_modules():
    label = name or "<root>"
    if isinstance(sub, TpShardLinearMixin):
      raise NotImplementedError(
        f"auto_precision does not support legacy DTensor TP layer {label!r}.")
    spec = getattr(sub, "_cache_dit_tp_spec", None)
    if spec is None:
      spec = getattr(sub, "_tp_spec", None)
    if spec is not None:
      raise NotImplementedError(
        f"auto_precision does not support legacy DTensor TP shard metadata at {label!r}.")
    if isinstance(sub, TensorParallelLinear):
      if type(sub) not in (ColumnParallelLinear, RowParallelLinear):
        raise NotImplementedError(
          f"auto_precision does not support TensorParallelLinear subclass "
          f"{type(sub).__name__} at {label!r}; only ColumnParallelLinear and RowParallelLinear "
          "are supported.")
      native_wrappers.append(label)
  for name, value in list(module.named_parameters()) + list(module.named_buffers()):
    if isinstance(value, DTensor):
      raise NotImplementedError(
        f"auto_precision does not support legacy DTensor weights/buffers at {name!r}.")
  if torch.distributed.is_available() and torch.distributed.is_initialized():
    raise NotImplementedError(
      "auto_precision distributed execution is not supported yet; use a single process "
      "without an initialized process group.")
  if getattr(module, "_cache_dit_tp_runtime", None) is not None and not native_wrappers:
    raise NotImplementedError("auto_precision v1 supports single-GPU unsharded modules only.")
  if native_wrappers:
    if policy in ("observer", "gradient"):
      raise NotImplementedError(
        "QuantizeObserver is not supported with TensorParallelLinear layers.")
    if getattr(config, "fp8_fused_mlp", False) or getattr(config, "fp4_fused_mlp", False):
      raise ValueError(
        "auto_precision fused MLP passes are not supported with TensorParallelLinear layers; "
        "disable fp8_fused_mlp/fp4_fused_mlp.")
    return "native"
  return None


def _validate_fixed_role_invariants(module: nn.Module, supported_low: list[str],
                                    high_names: list[str], high_type: str) -> None:
  high_set = set(high_names)
  expected_low = [name for name in supported_low if name not in high_set]
  actual_quantized = list(getattr(module, "_fp8_quantized_layers",
                                  ())) + list(getattr(module, "_fp4_quantized_layers", ()))
  expected_final = expected_low if high_type == "bf16" else supported_low
  require_exact_quantized_layers("fixed_role final", expected_final, actual_quantized)


def _child_dim(module: nn.Module, name: str) -> tuple[int, int] | None:
  value = getattr(module, name, None)
  if value is None:
    return None
  if not isinstance(value, nn.Module):
    return None
  inner = getattr(value, "linear", value)
  in_features = getattr(inner, "in_features", None)
  out_features = getattr(inner, "out_features", None)
  if isinstance(in_features, int) and isinstance(out_features, int):
    return in_features, out_features
  return None


def _descendant_names(path: str, record_names: set[str]) -> list[str]:
  prefix = f"{path}." if path else ""
  if path and path in record_names:
    return [path]
  return sorted(name for name in record_names if name.startswith(prefix))


def build_role_groups(module: nn.Module, records: dict[str, LayerMeta],
                      eligible: set[str]) -> list[RoleGroup]:
  """Group eligible linears into atomic role units.

  Fused MLP projection pairs and QKV projections are never split across groups.
  """

  record_names = set(eligible)
  assigned: set[str] = set()
  groups: list[RoleGroup] = []

  def _make_group(name: str, role: str, names: list[str]) -> None:
    names = sorted(n for n in names if n in record_names and n not in assigned)
    if not names:
      return
    assigned.update(names)
    groups.append(
      RoleGroup(name=name,
                role=role,
                layer_names=tuple(names),
                num_params=sum(records[n].num_params for n in names)))

  for path, submodule in module.named_modules():
    cls_name = submodule.__class__.__name__
    leaf_path = path.rsplit(".", 1)[-1] if path else ""
    remains = record_names - assigned
    if not remains:
      break
    if (cls_name in ("FeedForward", "Flux2FeedForward") or cls_name.endswith("FeedForward")
        or leaf_path in ("ff", "feed_forward", "mlp")):
      names = _descendant_names(path, remains)
      if names:
        _make_group(f"{path or '<root>'}:mlp", "mlp", names)
        continue
      names = sorted(f"{path}.{attr}" if path else attr for attr in ("linear_in", "linear_out")
                     if (f"{path}.{attr}" if path else attr) in remains)
      if names:
        _make_group(f"{path or '<root>'}:mlp", "mlp", names)
        continue
    flux2_pair = []
    for attr in ("to_qkv_mlp_proj", "to_out"):
      name = f"{path}.{attr}" if path else attr
      if name in remains:
        flux2_pair.append(name)
    if len(flux2_pair) == 2:
      _make_group(f"{path or '<root>'}:mlp", "mlp", flux2_pair)
      continue
    gate_proj_names = []
    for attr in ("gate_proj", "up_proj", "down_proj"):
      name = f"{path}.{attr}" if path else attr
      if name in remains:
        gate_proj_names.append(name)
    if gate_proj_names:
      _make_group(f"{path or '<root>'}:mlp", "mlp", gate_proj_names)
      continue
    swiglu_names = []
    for attr in ("proj", "gate_layer", "out"):
      name = f"{path}.{attr}" if path else attr
      if name in remains:
        swiglu_names.append(name)
    if (swiglu_names and getattr(submodule, "gate_layer", None) is not None
        and isinstance(getattr(submodule, "activation_fn", None), nn.SiLU)):
      _make_group(f"{path or '<root>'}:mlp", "mlp", swiglu_names)
      continue
    if any(isinstance(child, nn.GELU) for child in submodule.children()):
      direct = []
      for child_name, child in submodule.named_children():
        full = f"{path}.{child_name}" if path else child_name
        if full not in remains:
          continue
        dims = _child_dim(submodule, child_name)
        if dims is not None:
          direct.append((full, dims))
      pair = None
      for name1, (in1, out1) in direct:
        for name2, (in2, out2) in direct:
          if name1 != name2 and out1 > in1 and in2 > out2 and in2 == in1 + out1:
            pair = [name1, name2]
            break
        if pair is not None:
          break
      if pair is not None:
        _make_group(f"{path or '<root>'}:mlp", "mlp", pair)
        continue
    qkv_names = []
    for child_name, _child in submodule.named_children():
      if child_name in _QKV_TOKENS:
        full = f"{path}.{child_name}" if path else child_name
        if full in remains:
          qkv_names.append(full)
    if qkv_names:
      _make_group(f"{path or '<root>'}:qkv", "qkv", qkv_names)

  for full_name in sorted(records):
    if full_name in assigned:
      continue
    leaf = records[full_name].leaf_name
    if "norm" in leaf:
      role = "norm"
    elif leaf in ("to_out", "to_add_out") or leaf.startswith("to_out."):
      role = "attn_out"
    elif leaf == "proj_out":
      role = "proj_out"
    else:
      role = "other"
    _make_group(full_name, role, [full_name])
  return groups


def _scores_for_step(
  groups: list[RoleGroup],
  stats: dict[str, dict[str, float]],
) -> tuple[dict[str, float], set[str]]:
  scores: dict[str, float] = {}
  observed: set[str] = set()
  for group in groups:
    entries = [stats[name] for name in group.layer_names if stats.get(name, {}).get("sref", 0) > 0]
    if entries:
      observed.add(group.name)
      sse = math.fsum(entry["sse"] for entry in entries)
      sref = math.fsum(entry["sref"] for entry in entries)
      scores[group.name] = math.sqrt(sse / sref)
    else:
      scores[group.name] = 0.0
  return scores, observed


def _warn_unobserved(groups: list[RoleGroup], observed: set[str]) -> None:
  missing = [group.name for group in groups if group.name not in observed]
  if missing:
    logger.warning(
      "[auto_precision] %d role group(s) had no observer samples and receive "
      "score 0: %s.", len(missing), missing[:5])


def group_scores(groups: list[RoleGroup], stats: dict[str, dict[str, float]]) -> dict[str, float]:
  """Compute ``sqrt(sum(sse) / sum(sref))`` per role group."""

  scores, observed = _scores_for_step(groups, stats)
  _warn_unobserved(groups, observed)
  return scores


def aggregate_group_scores(groups: list[RoleGroup],
                           step_stats: list[dict[str, dict[str, float]]],
                           aggregation: str = "weighted") -> dict[str, float]:
  """Aggregate per-root-forward observer statistics without treating missing steps as zeros.

  :param groups: Atomic role groups used for allocation.
  :param step_stats: Per-forward raw ``sse/sref`` accumulators.
  :param aggregation: ``weighted``, ``mean``, ``median`` or ``max``.
  :returns: One deterministic score per role group.
  """
  if aggregation not in ("weighted", "mean", "median", "max"):
    raise ValueError(f"Unknown auto_precision score_aggregation {aggregation!r}.")
  if aggregation == "weighted":
    combined: dict[str, dict[str, float]] = {}
    for stats in step_stats:
      for name, entry in stats.items():
        row = combined.setdefault(name, {"sse": 0.0, "sref": 0.0})
        row["sse"] += entry["sse"]
        row["sref"] += entry["sref"]
    return group_scores(groups, combined)
  per_step = [_scores_for_step(groups, stats) for stats in step_stats]
  observed = set().union(*(seen for _scores, seen in per_step)) if per_step else set()
  scores: dict[str, float] = {}
  for group in groups:
    values = [
      scores_by_group[group.name] for scores_by_group, seen in per_step if group.name in seen
    ]
    if not values:
      scores[group.name] = 0.0
    elif aggregation == "mean":
      scores[group.name] = math.fsum(values) / len(values)
    elif aggregation == "median":
      scores[group.name] = float(statistics.median(values))
    else:
      scores[group.name] = max(values)
  _warn_unobserved(groups, observed)
  return scores


def group_benefits(groups: list[RoleGroup],
                   step_stats: list[dict[str, dict[str, float]]]) -> dict[str, float]:
  """Sum per-layer mean relative errors, an additive benefit for density allocation."""
  benefits: dict[str, float] = {}
  for group in groups:
    layer_benefits = []
    for name in group.layer_names:
      values = [
        math.sqrt(stats[name]["sse"] / stats[name]["sref"]) for stats in step_stats
        if stats.get(name, {}).get("sref", 0) > 0
      ]
      if values:
        layer_benefits.append(math.fsum(values) / len(values))
    benefits[group.name] = math.fsum(layer_benefits)
  return benefits


def _block_index(group: RoleGroup) -> int:
  indices = []
  for name in group.layer_names:
    match = _BLOCK_RE.search(name)
    if match is not None:
      indices.append(int(match.group(1)))
  return max(indices) if indices else -1


def fixed_role_key(group: RoleGroup) -> tuple[int, int, str]:
  """Late-block role ordering used by the calibration-free policy."""

  return (-_block_index(group), _ROLE_PRIORITY.get(group.role, 4), group.name)


def _density_is_better(candidate: list[RoleGroup], candidate_benefit: float,
                       incumbent: list[RoleGroup], incumbent_benefit: float) -> bool:
  if candidate_benefit != incumbent_benefit:
    return candidate_benefit > incumbent_benefit
  candidate_cost = sum(group.num_params for group in candidate)
  incumbent_cost = sum(group.num_params for group in incumbent)
  if candidate_cost != incumbent_cost:
    return candidate_cost < incumbent_cost
  candidate_names = sorted(group.name for group in candidate)
  incumbent_names = sorted(group.name for group in incumbent)
  return candidate_names < incumbent_names


def select_groups(
    groups: list[RoleGroup],
    budget_ratio: float,
    score_by_group: dict[str, float] | None = None,
    policy: str = "observer",
    *,
    eligible_groups: list[RoleGroup] | None = None,
    budget_scope: str = "eligible",
    allocator: str = "score",
    benefit_by_group: dict[str, float] | None = None) -> tuple[list[RoleGroup], int, int]:
  """Select role groups under a parameter budget with deterministic tie-breaking.

  :param groups: All low-supported role groups; also the budget base for ``scope='total'``.
  :param budget_ratio: Fraction of the selected budget base available for high precision.
  :param score_by_group: Observer scores, or ``None`` for fixed-role selection.
  :param policy: Allocation ordering policy.
  :param eligible_groups: High-precision candidates; defaults to ``groups``.
  :param budget_scope: ``eligible`` budgets from candidates, ``total`` from all groups.
  :param allocator: ``score`` preserves legacy ordering; ``density`` optimizes additive benefit.
  :param benefit_by_group: Additive per-group benefits required by density allocation.
  :returns: ``(selected_groups, integer_budget_params, selected_params)``.
  """
  if budget_scope not in ("eligible", "total"):
    raise ValueError(f"Unknown auto_precision budget_scope {budget_scope!r}.")
  if allocator not in ("score", "density"):
    raise ValueError(f"Unknown auto_precision allocator {allocator!r}.")
  candidates = groups if eligible_groups is None else eligible_groups
  budget_groups = candidates if budget_scope == "eligible" else groups
  total_params = sum(group.num_params for group in budget_groups)
  budget = budget_ratio * total_params
  if policy == "fixed_role":
    if allocator != "score":
      raise ValueError("fixed_role selection only supports allocator='score'.")
    ordered = sorted(candidates, key=fixed_role_key)
  elif allocator == "score":
    scores = score_by_group or {}
    ordered = sorted(candidates, key=lambda g: (-scores.get(g.name, 0.0), g.name))
  else:
    if benefit_by_group is None:
      raise ValueError("allocator='density' requires additive benefit_by_group values.")
    ordered = sorted(candidates,
                     key=lambda g:
                     (-benefit_by_group.get(g.name, 0.0) / max(g.num_params, 1), g.name))
  selected: list[RoleGroup] = []
  used = 0
  for group in ordered:
    if used + group.num_params <= budget + 1e-9:
      selected.append(group)
      used += group.num_params
  if allocator == "density":
    selected_benefit = math.fsum(benefit_by_group.get(group.name, 0.0) for group in selected)
    for group in candidates:
      if group.num_params > budget + 1e-9:
        continue
      single_benefit = benefit_by_group.get(group.name, 0.0)
      if _density_is_better([group], single_benefit, selected, selected_benefit):
        selected = [group]
        selected_benefit = single_benefit
    used = sum(group.num_params for group in selected)
  return selected, int(budget), int(used)


def _group_payload(groups: list[RoleGroup],
                   scores: dict[str, float] | None,
                   selected_names: set[str],
                   *,
                   ineligible_reasons: dict[str, list[str]] | None = None,
                   observed_layers: set[str] | None = None,
                   benefits: dict[str, float] | None = None) -> list[dict[str, Any]]:
  payload = []
  ineligible_reasons = ineligible_reasons or {}
  for group in groups:
    selected = group.name in selected_names
    reasons = ineligible_reasons.get(group.name, [])
    observed = (None if observed_layers is None else any(name in observed_layers
                                                         for name in group.layer_names))
    if reasons:
      selection_reason = "ineligible_high_precision"
    elif selected:
      selection_reason = "selected_within_budget"
    elif observed is False:
      selection_reason = "unobserved_zero_score"
    else:
      selection_reason = "budget_exhausted"
    row = {
      "name": group.name,
      "role": group.role,
      "layer_names": list(group.layer_names),
      "num_params": group.num_params,
      "score": None if scores is None else scores.get(group.name, 0.0),
      "selected": selected,
      "eligible": not reasons,
      "observed": observed,
      "reason": (reasons[0] if reasons else
                 ("unobserved_zero_score" if observed is False else None)),
      "selection_reason": selection_reason,
    }
    if benefits is not None:
      row["benefit"] = benefits.get(group.name, 0.0)
    payload.append(row)
  return payload


def _uses_nvfp4_layers(low_type: str, high_type: str, low_names: list[str],
                       high_names: list[str]) -> bool:
  return ((bool(low_names) and native_family(low_type) == "nvfp4")
          or (bool(high_names) and native_family(high_type) == "nvfp4"))


def _attach_exact_plan(module: nn.Module, metas: dict[str, LayerMeta], low_type: str,
                       high_type: str, high_names: list[str], low_names: list[str],
                       auto_result: dict[str, Any], *, fp4_kwargs: dict[str, Any]) -> None:
  high_layers = {name: high_type for name in sorted(high_names)}
  low_layers = {name: low_type for name in sorted(low_names)}
  auto_result["high_layers"] = high_layers
  auto_result["low_layers"] = low_layers
  auto_result["precision_plan"] = {}
  module._auto_precision_result = auto_result
  uses_nvfp4 = _uses_nvfp4_layers(low_type, high_type, low_names, high_names)
  module._auto_precision_plan = build_auto_precision_plan(
    module,
    metas,
    low_type,
    high_layers,
    low_layers,
    fp4_kwargs=fp4_kwargs if uses_nvfp4 else {},
    report=auto_result)


def _split_by_family(layers: list[str], quant_type: str) -> tuple[list[str], list[str]]:
  if native_family(quant_type) == "fp8":
    return list(layers), []
  return [], list(layers)


def _safe_detach_observer(observer: QuantizeObserver | None, *, clear_refs: bool) -> None:
  if observer is None:
    return
  try:
    observer.detach(clear_refs=clear_refs)
  except Exception:
    logger.exception("[auto_precision] failed to detach observer during cleanup.")


def _install_observer_step_hooks(
  module: nn.Module,
  observer: QuantizeObserver,
) -> tuple[list[dict[str, dict[str, float]]], list[Any]]:
  """Capture per-root-forward observer deltas without changing the public observer lifecycle.

  :param module: Root module whose forward boundaries define calibration steps.
  :param observer: Private auto-precision observer with cumulative statistics.
  :returns: Per-step raw statistics and removable root hook handles.
  """
  step_stats: list[dict[str, dict[str, float]]] = []
  snapshots: list[dict[str, dict[str, float]]] = []

  def pre_forward(_module, _args) -> None:
    snapshots.append(observer.error_stats())

  def post_forward(_module, _args, _output) -> None:
    before = snapshots.pop()
    after = observer.error_stats()
    delta: dict[str, dict[str, float]] = {}
    for name, entry in after.items():
      previous = before.get(name, {"sse": 0.0, "sref": 0.0})
      sse = entry["sse"] - previous["sse"]
      sref = entry["sref"] - previous["sref"]
      if sse < 0.0 or sref < 0.0:
        raise RuntimeError(f"auto_precision observer statistics went backwards for {name!r}.")
      if sref > 0.0:
        delta[name] = {"sse": sse, "sref": sref}
    if delta:
      step_stats.append(delta)

  handles = [
    module.register_forward_pre_hook(pre_forward),
    module.register_forward_hook(post_forward),
  ]
  return step_stats, handles


def run_auto_precision(module: nn.Module, config: QuantizeConfig) -> nn.Module:
  """Resolve auto_precision and quantize ``module`` with the resulting plan."""

  auto = config.get_auto_precision()
  low_type = config.quant_type
  policy = auto["policy"]
  replay_plan = None
  if policy == "replay":
    from .auto_precision_replay import prepare_auto_precision_replay

    replay_plan = prepare_auto_precision_replay(module, config)
    _preflight_fused_surface(module, config)
    _preflight_tp_support(module, policy=policy, config=config)
    supported_low = list(replay_plan["supported_low_layers"])
  else:
    if policy not in ("observer", "fixed_role", "gradient"):
      raise ValueError(f"Unsupported auto_precision policy {policy!r}.")
    calibration_fn = auto.get("calibration_fn")
    calibration_plan: _CalibrationCallPlan | None = None
    if policy in ("observer", "gradient"):
      if calibration_fn is None:
        raise ValueError(f"auto_precision policy={policy!r} requires calibration_fn.")
      calibration_plan = _preflight_calibration_callback(calibration_fn, policy)
    _preflight_fused_surface(module, config)
    if policy in ("observer", "gradient"):
      _preflight_live_calibration_surface(module, policy)
    tp_mode = _preflight_tp_support(module, policy=policy, config=config)
    if policy == "gradient":
      raise NotImplementedError(
        "auto_precision policy='gradient' is reserved for AP-6 and is not implemented yet.")
    high_type = auto["high_quant_type"]
    budget_ratio = auto["budget_ratio"]

    metas = collect_auto_meta(module, config, low_type, high_type)
    if not metas:
      raise ValueError("auto_precision did not find any quantizable linear layer. Check "
                       "repeated_blocks/exclude_layers.")
    supported_low = [name for name, meta in metas.items() if meta.low_reason is None]
    if not supported_low:
      details = "; ".join(f"{name}: {meta.low_reason}" for name, meta in list(metas.items())[:5])
      raise ValueError(f"auto_precision found no layer supported by {low_type!r}. First skip "
                       f"reasons: {details}")
  transaction = AutoPrecisionTransaction(module, supported_low)
  observer: QuantizeObserver | None = None
  try:
    if replay_plan is not None:
      from .auto_precision_replay import execute_auto_precision_plan

      module = execute_auto_precision_plan(module, config, replay_plan)
      transaction.commit()
      return module
    if policy == "fixed_role":
      groups = build_role_groups(module, metas, set(supported_low))
      if not groups:
        raise ValueError("auto_precision found no eligible role group.")
      eligible_groups = [
        group for group in groups
        if high_type == "bf16" or all(metas[name].high_reason is None for name in group.layer_names)
      ]
      ineligible_reasons = {
        group.name: [
          f"{name}: {metas[name].high_reason}" for name in group.layer_names
          if metas[name].high_reason is not None
        ]
        for group in groups if group not in eligible_groups
      }
      ineligible = sorted(ineligible_reasons)
      if ineligible:
        logger.warning(
          "[auto_precision] %d group(s) ineligible for %s and excluded from the high "
          "budget: %s.", len(ineligible), high_type, ineligible[:5])
      budget_scope = auto.get("budget_scope", "eligible")
      selected, budget_params, selected_params = select_groups(groups,
                                                               budget_ratio,
                                                               policy="fixed_role",
                                                               eligible_groups=eligible_groups,
                                                               budget_scope=budget_scope)
      high_names = sorted(name for group in selected for name in group.layer_names)
      high_set = set(high_names)
      total_params = sum(group.num_params for group in groups)
      eligible_params = sum(group.num_params for group in eligible_groups)
      low_names = [name for name in supported_low if name not in high_set]
      exclude_layers = list(config.exclude_layers or [])
      groups_to_run = {}
      if low_names:
        groups_to_run[low_type] = low_names
      if high_type != "bf16" and high_names:
        groups_to_run[high_type] = high_names
      uses_nvfp4 = _uses_nvfp4_layers(low_type, high_type, low_names, high_names)
      effective = dataclasses.replace(config,
                                      auto_precision=None,
                                      precision_plan=None,
                                      exclude_layers=exclude_layers,
                                      _auto_precision_has_nvfp4=uses_nvfp4,
                                      fp4_kwargs=config.fp4_kwargs if uses_nvfp4 else None)
      auto_result = {
        "policy":
        policy,
        "low_quant_type":
        low_type,
        "high_quant_type":
        high_type,
        "budget_ratio":
        budget_ratio,
        "total_params":
        total_params,
        "eligible_params":
        eligible_params,
        "budget_scope":
        budget_scope,
        "budget_base":
        total_params if budget_scope == "total" else eligible_params,
        "budget_params":
        budget_params,
        "selected_params":
        selected_params,
        "precision_plan": {},
        "exclude_layers":
        list(exclude_layers),
        "unsupported_layers": [{
          "name": name,
          "reason": meta.low_reason,
        } for name, meta in metas.items() if meta.low_reason is not None],
        "ineligible_groups": [{
          "name": name,
          "reasons": reasons,
        } for name, reasons in sorted(ineligible_reasons.items())],
        "allocator":
        "fixed_role",
        "aggregation":
        "none",
        "distributed": {
          "world_size": 1,
          "selection_rank": 0,
          "statistics": "local",
          "tp_mode": tp_mode or "unsharded",
        },
        "groups":
        _group_payload(groups,
                       None, {group.name
                              for group in selected},
                       ineligible_reasons=ineligible_reasons),
      }
      logger.info(
        "[auto_precision] policy=fixed_role budget=%.2f selected %d/%d groups "
        "(%.2f%% params); high=%s low=%s.", budget_ratio, len(selected), len(groups),
        100.0 * selected_params / max(total_params, 1), high_type, low_type)
      module = execute_groups(module, config, effective, groups_to_run, auto_result, strict=True)
      _attach_exact_plan(module,
                         metas,
                         low_type,
                         high_type,
                         high_names,
                         low_names,
                         auto_result,
                         fp4_kwargs=config.get_fp4_kwargs())
      _validate_fixed_role_invariants(module, supported_low, high_names, high_type)
      transaction.commit()
      return module

    observer = QuantizeObserver(
      QuantizationObserverConfig(enabled=True, json_path=None, max_steps=0, keep_refs_on_gpu=False))
    refs = transaction.refs
    if not refs:
      raise RuntimeError("auto_precision found no BF16 linear references for calibration.")
    low_q, low_skip = run_group(module, config, low_type, supported_low)
    if not low_q and supported_low:
      raise RuntimeError(f"auto_precision low-precision quantization produced no layers; requested "
                         f"{len(supported_low)} layer(s). Rolling back the whole transaction.")
    require_exact_quantized_layers("low", supported_low, low_q)
    low_fp8, low_fp4 = _split_by_family(low_q, low_type)
    quantized_map = {name: module.get_submodule(name) for name in low_q}
    attach_refs = {name: refs[name] for name in low_q if name in refs}
    observer.attach(module, attach_refs, quantized_linears=quantized_map)
    step_stats, step_hooks = _install_observer_step_hooks(module, observer)
    try:
      _invoke_calibration_callback(calibration_fn, module, calibration_plan, policy=policy)
      if not observer.has_samples():
        raise RuntimeError(
          "auto_precision calibration_fn did not run any observed quantized layer; no observer "
          "samples were collected.")
      if not step_stats:
        raise RuntimeError(
          "auto_precision calibration collected layer samples but no root-forward step statistics.")
      stats = observer.error_stats()
    finally:
      for handle in step_hooks:
        handle.remove()
      _safe_detach_observer(observer, clear_refs=False)
    low_set = set(low_q)
    groups = build_role_groups(module, metas, low_set)
    eligible_groups = []
    ineligible_reasons = {}
    for group in groups:
      reasons: list[str] = []
      for name in group.layer_names:
        if name not in refs:
          reasons.append(f"{name}: missing bf16 reference")
        elif high_type != "bf16" and metas[name].high_reason is not None:
          reasons.append(f"{name}: {metas[name].high_reason}")
      if reasons:
        ineligible_reasons[group.name] = reasons
        logger.warning("[auto_precision] group %s ineligible for high precision: %s", group.name,
                       reasons[0])
        continue
      eligible_groups.append(group)
    aggregation = auto.get("score_aggregation", "weighted")
    allocator = auto.get("allocator", "score")
    scores = aggregate_group_scores(groups, step_stats, aggregation)
    benefits = group_benefits(groups, step_stats) if allocator == "density" else None
    budget_scope = auto.get("budget_scope", "eligible")
    selected, budget_params, selected_params = select_groups(groups,
                                                             budget_ratio,
                                                             scores,
                                                             policy="observer",
                                                             eligible_groups=eligible_groups,
                                                             budget_scope=budget_scope,
                                                             allocator=allocator,
                                                             benefit_by_group=benefits)
    selected_names = {name for group in selected for name in group.layer_names}
    high_names = sorted(selected_names)
    total_params = sum(group.num_params for group in groups)
    eligible_params = sum(group.num_params for group in eligible_groups)
    for name in high_names:
      transaction.replace_with_bf16_shell(name)
    if high_names:
      require_exact_quantized_layers(
        "high", high_names, [name for name in high_names if transaction.is_bf16_shell(name)])
    exclude_layers = list(config.exclude_layers or [])
    if high_type == "bf16":
      high_q: list[str] = []
      high_skip: dict[str, str] = {}
    elif high_names:
      high_q, high_skip = run_group(module, config, high_type, high_names)
      require_exact_quantized_layers("high", high_names, high_q)
    else:
      high_q, high_skip = [], {}
    remaining_low = [name for name in low_q if name not in selected_names]
    fp8_layers, fp4_layers = [], []
    for name in remaining_low:
      if name in low_fp8:
        fp8_layers.append(name)
      elif name in low_fp4:
        fp4_layers.append(name)
    high_fp8, high_fp4 = _split_by_family(high_q, high_type) if high_names else ([], [])
    fp8_layers.extend(high_fp8)
    fp4_layers.extend(high_fp4)
    expected_final = ([name for name in supported_low
                       if name not in selected_names] if high_type == "bf16" else supported_low)
    require_exact_quantized_layers("final", expected_final, fp8_layers + fp4_layers)
    fp8_skip = {}
    fp4_skip = {}
    low_skip_remaining = {k: v for k, v in low_skip.items() if k not in selected_names}
    if native_family(low_type) == "fp8":
      fp8_skip.update(low_skip_remaining)
    else:
      fp4_skip.update(low_skip_remaining)
    if high_names:
      if native_family(high_type) == "fp8":
        fp8_skip.update(high_skip)
      else:
        fp4_skip.update(high_skip)
    uses_nvfp4 = _uses_nvfp4_layers(low_type, high_type, remaining_low, high_names)
    effective = dataclasses.replace(config,
                                    auto_precision=None,
                                    precision_plan=None,
                                    exclude_layers=exclude_layers,
                                    _auto_precision_has_nvfp4=uses_nvfp4,
                                    fp4_kwargs=config.fp4_kwargs if uses_nvfp4 else None)
    set_mixed_metadata(module, effective, fp8_layers, fp8_skip, fp4_layers, fp4_skip)
    auto_result = {
      "policy":
      policy,
      "low_quant_type":
      low_type,
      "high_quant_type":
      high_type,
      "budget_ratio":
      budget_ratio,
      "total_params":
      total_params,
      "eligible_params":
      eligible_params,
      "budget_scope":
      budget_scope,
      "budget_base":
      total_params if budget_scope == "total" else eligible_params,
      "budget_params":
      budget_params,
      "selected_params":
      selected_params,
      "precision_plan": {},
      "exclude_layers":
      list(exclude_layers),
      "unsupported_layers": [{
        "name": name,
        "reason": meta.low_reason,
      } for name, meta in metas.items() if meta.low_reason is not None],
      "ineligible_groups": [{
        "name": name,
        "reasons": reasons,
      } for name, reasons in sorted(ineligible_reasons.items())],
      "allocator":
      allocator,
      "aggregation":
      aggregation,
      "calibration_steps":
      len(step_stats),
      "distributed": {
        "world_size": 1,
        "selection_rank": 0,
        "statistics": "local",
        "tp_mode": tp_mode or "unsharded",
      },
      "groups":
      _group_payload(groups,
                     scores, {group.name
                              for group in selected},
                     ineligible_reasons=ineligible_reasons,
                     observed_layers=set(stats),
                     benefits=benefits),
    }
    _attach_exact_plan(module,
                       metas,
                       low_type,
                       high_type,
                       high_names,
                       remaining_low,
                       auto_result,
                       fp4_kwargs=config.get_fp4_kwargs())
    apply_fused_passes(module, config)
    logger.info(
      "[auto_precision] policy=observer budget=%.2f selected %d/%d groups "
      "(%.2f%% params); high=%s low=%s.", budget_ratio, len(selected), len(groups),
      100.0 * selected_params / max(total_params, 1), high_type, low_type)
    transaction.commit()
    return module
  except BaseException as exc:
    try:
      transaction.rollback()
    except BaseException as rollback_exc:
      logger.exception("[auto_precision] transaction rollback failed.")
      exc.add_note(
        "auto_precision rollback also failed "
        f"({type(rollback_exc).__name__}: {rollback_exc}); the module may be partially restored.")
    raise
  finally:
    _safe_detach_observer(observer, clear_refs=True)


__all__ = [
  "RoleGroup",
  "aggregate_group_scores",
  "build_role_groups",
  "fixed_role_key",
  "group_benefits",
  "group_scores",
  "preflight_tp_overlap_sessions",
  "run_auto_precision",
  "select_groups",
]
