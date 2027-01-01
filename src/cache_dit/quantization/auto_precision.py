"""Lightweight automatic mixed-precision planning and quantization (v1).

Role groups (QKV, SwiGLU/GEGLU MLP, fused MLP pairs) are allocated the high precision type under a
parameter budget, either from QuantizeObserver group-level error statistics or from a calibration-
free late-block role ordering.
"""

import contextlib
import dataclasses
import hashlib
import inspect
import itertools
import json
import math
import re
import statistics
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..distributed.context_parallel.hooks import HookRegistry
from ..logger import init_logger
from .auto_precision_distributed import (
  DistributedContext,
  broadcast_plan,
  context_report,
  gather_fingerprint,
  group_members,
  reduce_error_stats,
  resolve_context,
  run_symmetric,
)
from .auto_precision_plan import (
  _validate_fp4_recipe,
  build_auto_precision_plan,
  candidate_fingerprint,
  load_auto_precision_plan,
  validate_auto_precision_plan_data,
)
from .auto_precision_transaction import AutoPrecisionTransaction
from .config import QuantizeConfig
from .config import _GRADIENT_CONSISTENCY_ACTIONS
from .observers import QuantizationObserverConfig, QuantizeObserver
from .precision_plan import (
  LayerMeta,
  apply_fused_passes,
  collect_auto_meta,
  dtensor_shard_mode,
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
_BLOCK_RE = re.compile(r"(?:^|\.)([A-Za-z0-9_]*(?:blocks|layers))\.(\d+)(?:\.|$)")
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
  ``phase``. Gradient callbacks must accept ``phase`` or ``**kwargs`` because gradient calibration
  invokes one callback per measured phase.

  :param callback: User calibration callable.
  :param policy: ``observer`` or ``gradient``.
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
    phase_note = ("; observer calls never pass phase" if policy == "observer" else
                  "; gradient calibration invokes one callback per measured phase")
    raise TypeError(
      f"auto_precision calibration_fn {callback!r} has unsupported required parameter(s) "
      f"{unbound_names} for policy={policy!r}; supported forms are {supported}{phase_note}.")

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


def _iter_v2_installer_references(module: nn.Module):
  """Yield every ``(label, module, installer)`` cache v2 installer reference under ``module``.

  Both the direct ``_cache_dit_v2_installer`` attribute and the ``_cache_dit_v2_installer_ref``
  weakref left on installed blocks are read, in ``named_modules()`` registration order.

  :param module: Root module whose subtree is scanned.
  :returns: Iterator of ``(label, submodule, installer)`` triples; dead weakrefs are skipped.
  """
  for name, sub in module.named_modules():
    label = name or "<root>"
    installer = getattr(sub, "_cache_dit_v2_installer", None)
    if installer is not None:
      yield label, sub, installer
    installer_ref = sub.__dict__.get("_cache_dit_v2_installer_ref")
    if installer_ref is not None:
      target = installer_ref() if callable(installer_ref) else installer_ref
      if target is not None:
        yield label, sub, target


def collect_pending_v2_installers(module: nn.Module) -> list[Any]:
  """Collect every suspendable pending cache v2 installer attached to ``module``.

  The full module tree is scanned for ``_cache_dit_v2_installer`` attributes and
  ``_cache_dit_v2_installer_ref`` weakrefs; installers are deduplicated by identity and returned in
  deterministic ``named_modules()`` registration order. Installed or released installers can not be
  suspended and are left for :func:`assert_calibration_allowed` to reject.

  :param module: Root module whose subtree is scanned.
  :returns: Pending installers, deduplicated, in registration order.
  """
  pending: list[Any] = []
  seen: set[int] = set()
  for _label, _sub, installer in _iter_v2_installer_references(module):
    if id(installer) in seen:
      continue
    seen.add(id(installer))
    if getattr(installer, "installed", False) or getattr(installer, "released", False):
      continue
    pending.append(installer)
  return pending


def _calibration_surface_reason(module: nn.Module, *, allow_pending_v2: bool) -> str | None:
  """Describe the first cache/compile/offload surface live calibration can not suspend.

  Installer collection and rejection are separate full-tree passes, so an allowed pending installer
  never hides another transformer's installed, compiled or offloaded state.

  :param module: Root module whose subtree is inspected.
  :param allow_pending_v2: Whether a pending cache v2 installer may be suspended.
  :returns: A human readable reason, or None when every present surface could be suspended.
  """
  pending = collect_pending_v2_installers(module)
  pending_ids = {id(installer) for installer in pending}
  pending_owners: set[int] = set()
  for label, sub, installer in _iter_v2_installer_references(module):
    if getattr(installer, "released", False):
      return f"cache v2 installer is released at {label!r}"
    if getattr(installer, "installed", False):
      return f"cache v2 installer is installed at {label!r}"
    if not allow_pending_v2:
      return f"cache v2 installer is pending at {label!r}"
    if id(installer) in pending_ids:
      pending_owners.add(id(sub))
  for installer in pending:
    transformer = getattr(installer, "transformer", None)
    if transformer is not None:
      pending_owners.add(id(transformer))
  for name, sub in module.named_modules():
    label = name or "<root>"
    if getattr(sub, "_cache_dit_v2_installed", False):
      return f"cache v2 is installed at {label!r}"
    if getattr(sub, "_cache_dit_instrumentation", None) is not None:
      return f"cache v2 instrumentation is live at {label!r}"
    if getattr(sub, "_cache_dit_cache_mode", None) == "v2" and id(sub) not in pending_owners:
      return f"cache v2 mode is installed at {label!r}"
  for name, sub in module.named_modules():
    label = name or "<root>"
    if (getattr(sub, "_is_cached", False) and getattr(sub, "_cache_dit_cache_mode", None) != "v2"):
      return f"cache v1 is live at {label!r}"
    if (getattr(sub, "_cache_dit_cached_forward", None) is not None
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


def _live_calibration_surface_reason(module: nn.Module) -> str | None:
  """Return the first surface live calibration can not suspend, pending cache v2 included.

  Fused MLP passes keep this strict view: a pending cache v2 installer is not suspended for them.

  :param module: Root module whose subtree is inspected.
  :returns: A human readable reason, or None when fused calibration could proceed.
  """
  return _calibration_surface_reason(module, allow_pending_v2=False)


def _hook_registry_forward_reason(module: nn.Module) -> str | None:
  for name, sub in module.named_modules():
    registry = sub.__dict__.get(HookRegistry._registry_attr)
    if registry is None or getattr(registry, "_module_ref", None) is not sub:
      continue
    if sub.__dict__.get("forward") is not None:
      return f"HookRegistry owns an instance forward at {(name or '<root>')!r}"
  return None


def assert_calibration_allowed(
  module: nn.Module,
  policy: str,
  *,
  allow_pending_v2: bool,
) -> list[Any]:
  """Reject unsupported surfaces and return every suspendable pending installer.

  A pending cache v2 installer is the only cache surface live calibration can suspend: its forwards
  skip lazy installation and pass accounting until the calibration callback returns. Installed
  cache v2, cache v1, compiled wrappers and offload surfaces stay fail-closed, and the whole module
  tree is inspected so one pending installer can not hide another transformer's state.

  :param module: Root module whose subtree is inspected.
  :param policy: Live calibration policy name used in the error message.
  :param allow_pending_v2: Whether pending cache v2 installers may be suspended.
  :returns: Pending cache v2 installers to suspend for the calibration callback.
  :raises RuntimeError: When the module carries a surface live calibration can not suspend.
  """
  pending = collect_pending_v2_installers(module) if allow_pending_v2 else []
  reason = _calibration_surface_reason(module, allow_pending_v2=allow_pending_v2)
  if reason is not None:
    raise RuntimeError(
      f"auto_precision policy={policy!r} live calibration cannot run while {reason}; only a "
      "pending cache v2 installer is suspended during calibration, so installed cache v2, cache "
      "v1, compiled and offloaded surfaces remain rejected. Use policy='fixed_role' or "
      "policy='replay', or quantize before enable_cache()/compile/offload (quantize before "
      "enable_cache).")
  for installer in pending:
    if not callable(getattr(installer, "suspend_calibration", None)):
      raise RuntimeError(
        f"auto_precision policy={policy!r} live calibration found a pending cache v2 installer "
        f"{installer!r} without a callable suspend_calibration(); a pending installer must be a "
        "cache-dit BlockDispatchInstaller so calibration can suspend its forwards.")
  return pending


def _preflight_live_calibration_surface(module: nn.Module,
                                        policy: str,
                                        *,
                                        allow_pending_v2: bool = True) -> list[Any]:
  """Preflight the live calibration surface and return the installers to suspend.

  :param module: Root module whose subtree is inspected.
  :param policy: Live calibration policy name used in the error message.
  :param allow_pending_v2: Whether pending cache v2 installers may be suspended.
  :returns: Pending cache v2 installers that must be suspended during calibration.
  :raises RuntimeError: When the module carries a surface live calibration can not suspend.
  """
  return assert_calibration_allowed(module, policy, allow_pending_v2=allow_pending_v2)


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


_CP_OUTPUT_HOOK_PREFIX = "cp_output---"
_ROW_SHARD_UNMEASURABLE = "row_shard_unmeasurable"
_REPLICATE_SHARD_UNMEASURABLE = "replicate_shard_unmeasurable"


@dataclass(frozen=True)
class _TpSurface:
  """Preflight view of the tensor-parallel and context-parallel surface of one module."""

  tp_mode: str
  native_wrappers: tuple[str, ...]
  cp_size: int
  cp_hook_owners: tuple[tuple[str, tuple[str, ...]], ...]


def _cp_gather_description(surface: _TpSurface) -> str | None:
  """Describe the first context-parallel output-gather hook, or ``None`` when there is none."""

  if not surface.cp_hook_owners:
    return None
  label, hooks = surface.cp_hook_owners[0]
  return (f"context-parallel output-gather hook {hooks[0]!r} is installed on "
          f"{(label or '<root>')!r}")


def _cp_output_hook_owners(module: nn.Module) -> list[tuple[str, nn.Module, tuple[str, ...]]]:
  """Find every ``cp_output---*`` hook owner in the whole module tree."""

  owners: list[tuple[str, nn.Module, tuple[str, ...]]] = []
  for name, sub in module.named_modules():
    registry = sub.__dict__.get(HookRegistry._registry_attr)
    if registry is None or getattr(registry, "_module_ref", None) is not sub:
      continue
    registered = getattr(registry, "hooks", None) or {}
    order = getattr(registry, "_hook_order", ()) or ()
    found = tuple(hook for hook in order
                  if hook in registered and hook.startswith(_CP_OUTPUT_HOOK_PREFIX))
    if found:
      owners.append((name, sub, found))
  return owners


def _cp_group_size(module: nn.Module) -> int:
  """Return the context-parallel degree recorded on the module.

  Only a real CP mesh reports a degree above one. A ``cp_output---*`` hook without any recorded
  mesh does not fabricate one: the degree stays ``1`` and the gather surface itself carries the
  fail-closed information.
  """

  for holder_attr, mesh_attrs in (("_parallelism_config", ("_flat_cp_mesh", )),
                                  ("_cp_config", ("_flattened_mesh", "_flat_cp_mesh"))):
    holder = getattr(module, holder_attr, None)
    if holder is None:
      continue
    for attr in mesh_attrs:
      size = getattr(getattr(holder, attr, None), "size", None)
      if callable(size):
        try:
          degree = int(size())
        except (TypeError, ValueError):
          continue
        if degree > 0:
          return degree
  return 1


def _preflight_tp_surface(module: nn.Module, config: QuantizeConfig | None) -> _TpSurface:
  """Reject unsupported TP layers and record the CP output-gather surface."""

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
  if native_wrappers and config is not None:
    if getattr(config, "fp8_fused_mlp", False) or getattr(config, "fp4_fused_mlp", False):
      raise ValueError(
        "auto_precision fused MLP passes are not supported with TensorParallelLinear layers; "
        "disable fp8_fused_mlp/fp4_fused_mlp.")
  owners = _cp_output_hook_owners(module)
  return _TpSurface(tp_mode="native" if native_wrappers else "unsharded",
                    native_wrappers=tuple(native_wrappers),
                    cp_size=_cp_group_size(module),
                    cp_hook_owners=tuple((label, hooks) for label, _sub, hooks in owners))


def _prequantized_gather_reason(module: nn.Module) -> str | None:
  """Describe the first native TP layer exposing the pre-quantized all-gather path."""

  from ..distributed.tensor_parallel.layers import (
    ColumnParallelLinear,
    supports_prequantized_all_gather,
  )

  for name, sub in module.named_modules():
    if not isinstance(sub, ColumnParallelLinear):
      continue
    if supports_prequantized_all_gather(sub.linear):
      return (f"native TP layer {(name or '<root>')!r} exposes the pre-quantized "
              "all-gather/forward_quant path")
  return None


def _preflight_gradient_tp_surface(module: nn.Module,
                                   config: QuantizeConfig,
                                   *,
                                   policy: str = "gradient") -> _TpSurface:
  """Reject every TP/CP surface gradient calibration can not measure on one rank.

  Gradient calibration measures one plain single-rank root forward, so native and legacy
  tensor-parallel layers, context-parallel output-gather hooks, a context-parallel degree above one,
  the pre-quantized all-gather path and active TP overlap all change what that forward measures and
  fail closed before any mutation.

  :param module: Root module about to be calibrated.
  :param config: Quantization configuration.
  :param policy: Policy name used in the error messages.
  :returns: The validated TP surface, ``unsharded`` with no CP hooks.
  :raises NotImplementedError: For every TP, CP, prequantized or overlap surface.
  """

  surface = _preflight_tp_surface(module, config)
  if surface.native_wrappers:
    raise NotImplementedError(
      f"auto_precision policy={policy!r} does not support native TensorParallelLinear layers "
      f"{list(surface.native_wrappers)[:5]}.")
  prequantized = _prequantized_gather_reason(module)
  if prequantized is not None:
    raise NotImplementedError(
      f"auto_precision policy={policy!r} cannot measure while {prequantized}; the pre-quantized "
      "all-gather/forward_quant path bypasses per-layer measurement. Use policy='fixed_role' or "
      "policy='replay'.")
  gather = _cp_gather_description(surface)
  if gather is not None:
    raise NotImplementedError(
      f"auto_precision policy={policy!r} cannot measure while {gather}; a context-parallel output "
      "gather decides per execution graph which layers see gathered tokens. Use "
      "policy='fixed_role' or policy='replay'.")
  if surface.cp_size > 1:
    raise NotImplementedError(
      f"auto_precision policy={policy!r} does not support context parallelism "
      f"(cp_size={surface.cp_size}).")
  preflight_tp_overlap_sessions(module)
  return surface


def _preflight_gradient_candidates(module: nn.Module,
                                   metas: dict[str, LayerMeta],
                                   supported_low: list[str],
                                   *,
                                   policy: str = "gradient") -> None:
  """Fail closed on candidate surfaces and dirty gradients before any mutation.

  Gradient calibration restores candidate layers to BF16 shells, replaces them repeatedly and runs
  its own autograd graph, so every candidate must be a plain BF16 ``nn.Linear`` without an instance
  forward or a HookRegistry, and no parameter in the tree may already carry a gradient.

  :param module: Root module about to be calibrated.
  :param metas: Candidate layer metadata collected by S0.
  :param supported_low: Exact candidate set for the low-precision surface.
  :param policy: Policy name used in the error messages.
  :raises ValueError: When a candidate has no metadata.
  :raises NotImplementedError: For a sharded, wrapped or non-BF16 candidate surface.
  :raises RuntimeError: When any parameter already carries a gradient.
  """

  from ..distributed.context_parallel.hooks import HookRegistry
  from .shard import TpShardLinearMixin

  for name in supported_low:
    meta = metas.get(name)
    if meta is None:
      raise ValueError(f"auto_precision {policy} candidate {name!r} has no layer metadata.")
    if meta.tp_size != 1 or meta.shard_mode is not None:
      raise NotImplementedError(
        f"auto_precision policy={policy!r} does not support sharded candidate layer {name!r} "
        f"(shard_mode={meta.shard_mode!r}, tp_size={meta.tp_size}).")
    layer = module.get_submodule(name)
    if isinstance(layer, TpShardLinearMixin):
      raise NotImplementedError(
        f"auto_precision policy={policy!r} does not support legacy DTensor TP layer {name!r}.")
    if type(layer) is not nn.Linear:
      raise NotImplementedError(
        f"auto_precision policy={policy!r} requires every candidate to be a plain nn.Linear BF16 "
        f"shell; candidate {name!r} is {type(layer).__name__}.")
    registry = layer.__dict__.get(HookRegistry._registry_attr)
    if registry is not None and getattr(registry, "_module_ref", None) is layer:
      raise NotImplementedError(
        f"auto_precision policy={policy!r} cannot calibrate candidate {name!r} carrying a "
        "HookRegistry: backend replacement does not preserve it and a later restore would fail "
        "closed. Remove the registered hooks before quantizing.")
    if "forward" in layer.__dict__:
      raise NotImplementedError(
        f"auto_precision policy={policy!r} requires candidate {name!r} to use the plain "
        "nn.Linear forward without an instance forward wrapper.")
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
      raise NotImplementedError(
        f"auto_precision policy={policy!r} requires BF16 candidate weights; candidate {name!r} "
        f"has dtype {getattr(weight, 'dtype', type(weight).__name__)}.")
  dirty = [name for name, parameter in module.named_parameters() if parameter.grad is not None]
  if dirty:
    raise RuntimeError(
      f"auto_precision policy={policy!r} refuses to calibrate while {len(dirty)} parameter(s) "
      f"already carry gradients ({dirty[:5]}); calibration must never overwrite user gradients. "
      "Call optimizer.zero_grad(set_to_none=True) before quantizing.")


def _token_domain(surface: _TpSurface) -> str:
  """Classify the measured token domain of every candidate in one module.

  A ``cp_output---*`` gather hook moves measurements into an execution domain that cannot be
  proven statically: the gather runs after its owner's forward, so which layers observe gathered
  tokens depends on the execution graph. Such a surface is reported as ``unprovable`` and the
  live observer fails closed for it. Without any gather hook, a context-parallel topology keeps
  the local input/output pairing of token-disjoint inputs additive.
  """

  if surface.cp_hook_owners:
    return "unprovable"
  if surface.cp_size > 1:
    return "token_disjoint"
  return "replicated"


def _measurement_semantics(meta: LayerMeta) -> str:
  """Describe what summing this layer's raw statistics across ranks actually measures.

  A single-rank shard layout, and any sharded layout that no rank splits, measures the full output
  and stays additive.
  """

  if meta.shard_mode in (None, "colwise") or meta.tp_size <= 1:
    return "additive"
  if meta.shard_mode == "replicate":
    return "replicated"
  return "row_partial_heuristic"


def _validate_dtensor_candidates(module: nn.Module, metas: dict[str,
                                                                LayerMeta], surface: _TpSurface, *,
                                 policy: str, ctx: DistributedContext) -> str:
  """Reject non-candidate or unsupported legacy DTensor layouts and refine ``tp_mode``."""

  from torch.distributed.tensor import DTensor

  allowed = set()
  for name in metas:
    allowed.add(f"{name}.weight")
    allowed.add(f"{name}.bias")
  for param_name, value in list(module.named_parameters()) + list(module.named_buffers()):
    if isinstance(value, DTensor) and param_name not in allowed:
      raise NotImplementedError(
        f"auto_precision does not support legacy DTensor weights/buffers at {param_name!r}; only "
        "candidate layer weights and biases may stay sharded.")
  legacy_modes: list[str] = []
  for name, meta in sorted(metas.items()):
    if name in surface.native_wrappers:
      if (policy == "observer" and meta.shard_mode == "replicate" and meta.tp_size > 1):
        raise NotImplementedError(
          f"auto_precision live observer cannot measure replicated native TP layer {name!r} "
          f"({_REPLICATE_SHARD_UNMEASURABLE}): every rank would measure the same full output, so "
          "summed statistics double count. Use policy='fixed_role' or policy='replay'.")
      continue
    weight = getattr(module.get_submodule(name), "weight", None)
    if not isinstance(weight, DTensor):
      continue
    mode = dtensor_shard_mode(weight)
    if mode not in ("colwise", "rowwise", "replicate"):
      raise NotImplementedError(
        f"auto_precision only supports one-dimensional Shard(0), Shard(1) or Replicate DTensor "
        f"layouts; layer {name!r} uses {tuple(weight.placements)}.")
    if int(getattr(weight.device_mesh, "ndim", 1) or 1) != 1:
      raise NotImplementedError(
        f"auto_precision only supports one-dimensional DTensor meshes; layer {name!r} uses "
        f"{weight.device_mesh.ndim} mesh dimensions.")
    members = group_members(weight.device_mesh.get_group())
    if ctx.world_size > 1 and members != ctx.members:
      raise NotImplementedError(
        f"auto_precision reduces statistics across ranks {list(ctx.members)}, but legacy DTensor "
        f"layer {name!r} is sharded over ranks {list(members)}; run the planner on the TP group "
        "only or disable context parallelism.")
    legacy_modes.append(mode)
    if policy != "observer":
      continue
    if meta.shard_mode == "rowwise" and meta.tp_size > 1:
      raise NotImplementedError(
        f"auto_precision live observer cannot measure legacy row-wise DTensor TP layer {name!r} "
        f"({_ROW_SHARD_UNMEASURABLE}): the shard module all-reduces inside its own forward, so the "
        "post-forward output is the global sum while the local reference GEMM only reproduces a "
        "partial sum. Use policy='fixed_role' or policy='replay'.")
    if meta.shard_mode == "replicate" and meta.tp_size > 1:
      raise NotImplementedError(
        f"auto_precision live observer cannot measure replicated legacy DTensor layer {name!r} "
        f"({_REPLICATE_SHARD_UNMEASURABLE}): every rank measures the same full output, so summed "
        "statistics double count. Use policy='fixed_role' or policy='replay'.")
  if surface.tp_mode != "unsharded":
    return surface.tp_mode
  if legacy_modes:
    return "legacy_dtensor" if any(mode != "replicate" for mode in legacy_modes) else "replicated"
  return "unsharded"


def _preflight_observer_surface(module: nn.Module, metas: dict[str, LayerMeta], surface: _TpSurface,
                                *, policy: str) -> None:
  """Fail closed for observer surfaces whose hook would silently miss or mis-pair samples."""

  if policy != "observer":
    return
  gather = _cp_gather_description(surface)
  if gather is not None:
    raise NotImplementedError(
      "auto_precision live observer cannot run while " + gather +
      "; a context-parallel output gather decides per execution graph which layers see gathered "
      "tokens, so the measured token domain and the input/output pairing are not statically "
      "provable. Use policy='fixed_role' or policy='replay'.")
  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  for name in sorted(metas):
    layer = module.get_submodule(name)
    if not isinstance(layer, TensorParallelLinear):
      continue
    if layer.layout.input_layout == "shard_seq":
      raise NotImplementedError(
        f"auto_precision live observer cannot measure native TP layer {name!r}: "
        "input_layout='shard_seq' all-gathers before the inner linear call, so the inner hook "
        "would silently omit samples. Use policy='fixed_role' or policy='replay'.")


def _preflight_quantized_observer_surface(module: nn.Module, names: list[str], *,
                                          policy: str) -> None:
  """Reject quantized inner surfaces that bypass the inner ``__call__`` hook."""

  if policy != "observer":
    return
  from ..distributed.tensor_parallel.layers import (
    ColumnParallelLinear,
    TensorParallelLinear,
    supports_prequantized_all_gather,
  )

  for name in names:
    layer = module.get_submodule(name)
    if not isinstance(layer, TensorParallelLinear):
      continue
    inner = layer.linear
    if isinstance(layer, ColumnParallelLinear) and supports_prequantized_all_gather(inner):
      raise NotImplementedError(
        f"auto_precision live observer cannot measure native TP layer {name!r}: its quantized "
        "inner linear exposes the pre-quantized all-gather/forward_quant path, which bypasses the "
        "inner __call__ hook.")
    if getattr(layer, "is_overlap_active", lambda: False)():
      raise NotImplementedError(
        f"auto_precision live observer cannot measure native TP layer {name!r}: TP overlap is "
        "active on the wrapper.")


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
    w123_names = []
    for attr in ("w1", "w2", "w3"):
      name = f"{path}.{attr}" if path else attr
      if name in remains:
        w123_names.append(name)
    if len(w123_names) == 3:
      w1_dim = _child_dim(submodule, "w1")
      w2_dim = _child_dim(submodule, "w2")
      w3_dim = _child_dim(submodule, "w3")
      if (w1_dim is not None and w2_dim is not None and w3_dim is not None and w3_dim == w1_dim
          and w2_dim == (w1_dim[1], w1_dim[0])):
        _make_group(f"{path or '<root>'}:mlp", "mlp", w123_names)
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
    owner = records[full_name].parent_path.rsplit(".", 1)[-1]
    if "norm" in leaf:
      role = "norm"
    elif (leaf in ("to_out", "to_add_out") or leaf.startswith("to_out.")
          or owner in ("to_out", "to_add_out")):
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
  """Sum per-layer mean relative errors, an additive benefit for density allocation.

  :param groups: Atomic role groups used for allocation.
  :param step_stats: Per-forward raw ``sse/sref`` accumulators.
  :returns: Additive benefit per role group, independent of score aggregation mode.
  """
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
      indices.append(int(match.group(2)))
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
                   benefits: dict[str, float] | None = None,
                   statistics: dict[str, str] | None = None,
                   token_domain: dict[str, str] | None = None) -> list[dict[str, Any]]:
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
    if statistics is not None:
      row["statistics"] = statistics.get(group.name, "not_measured")
    if token_domain is not None:
      row["token_domain"] = token_domain.get(group.name)
    payload.append(row)
  return payload


def _plan_quant_types(low_type: str, high_layers: Mapping[str, str]) -> set[str]:
  """Exact quant-type set of one plan: the base type plus every declared high type."""

  return {low_type, *high_layers.values()}


def _plan_fp4_recipe(config: QuantizeConfig, low_type: str,
                     high_layers: Mapping[str, str]) -> dict[str, str]:
  """Resolve the FP4 recipe of one exact plan through the replay-side validator.

  This is the single rule shared by plan generation, replay and checkpoint restoration: the base
  type declares the recipe even with zero low layers, a native NVFP4 high layer only counts once
  ``plan.high_layers`` actually declares it, and a configured recipe without any NVFP4 layer in the
  plan fails closed here with the same error replay would raise later.

  :param config: Config that generated the plan.
  :param low_type: Base low-precision type of the plan.
  :param high_layers: Exact high-precision layer-to-type map of the plan.
  :returns: Validated recipe to store in the plan and in the effective quantize config.
  :raises ValueError: When the configured recipe has no NVFP4 layer to apply to.
  """

  return _validate_fp4_recipe(config.get_fp4_kwargs(), _plan_quant_types(low_type, high_layers))


def _plan_high_type(plan: Mapping[str, Any]) -> str:
  """Derive the single high precision type from the exact plan high layers.

  An empty ``high_layers`` map means no layer was promoted, so no native high pass runs and the
  derived type is ``bf16``; the report may still record the configured high type for that all-low
  plan. A map holding only BF16 entries also derives ``bf16``. Any mixture of BF16 with a native
  type, or of two native types, is rejected instead of silently picking one.

  :param plan: Schema-validated exact plan.
  :returns: ``bf16`` when no native high pass runs, else the one native high type of the plan.
  :raises ValueError: When the plan mixes high precision types.
  """

  types = set(plan["high_layers"].values())
  if not types or types == {"bf16"}:
    return "bf16"
  if "bf16" in types:
    raise ValueError(f"Auto-precision plan mixes bf16 high layers with native high types "
                     f"{sorted(types - {'bf16'})}; a plan may use one high precision family.")
  if len(types) > 1:
    raise ValueError(f"Auto-precision plan declares {len(types)} native high precision types "
                     f"{sorted(types)}; a plan may declare only one.")
  return next(iter(types))


def _plan_payload(module: nn.Module, metas: dict[str, LayerMeta], low_type: str, high_type: str,
                  high_names: list[str], low_names: list[str], auto_result: dict[str, Any], *,
                  config: QuantizeConfig) -> dict[str, Any]:
  """Attach the exact high/low layer maps to ``auto_result`` and build the exact plan."""

  high_layers = {name: high_type for name in sorted(high_names)}
  low_layers = {name: low_type for name in sorted(low_names)}
  auto_result["high_layers"] = high_layers
  auto_result["low_layers"] = low_layers
  auto_result["precision_plan"] = {}
  plan = build_auto_precision_plan(module,
                                   metas,
                                   low_type,
                                   high_layers,
                                   low_layers,
                                   fp4_kwargs=_plan_fp4_recipe(config, low_type, high_layers),
                                   report=auto_result)
  return {"plan": plan, "report": auto_result}


def _adopt_payload(module: nn.Module, payload: dict[str, Any]) -> None:
  """Attach the rank-0 exact plan and report that every rank received."""

  module._auto_precision_result = payload["report"]
  module._auto_precision_plan = payload["plan"]


_PLAN_POLICIES = ("fixed_role", "observer", "gradient")

_GRADIENT_COUNT_FIELDS = ("gradient_steps", "phase_forwards", "gradient_builds", "no_signal_steps",
                          "signaled_steps", "observed_layer_steps", "saved_tensor_bytes",
                          "saved_tensor_pack_calls", "pending_v2_installers")
_GRADIENT_NUMBER_FIELDS = ("consistency", "reference_grad_alignment_rel_l2",
                           "calibration_wall_seconds")
_GRADIENT_BLOCK_KEYS = frozenset({
  *_GRADIENT_COUNT_FIELDS,
  *_GRADIENT_NUMBER_FIELDS,
  "consistency_action",
  "consistency_window",
  "consistency_per_step",
  "observed_layers",
  "layer_scores",
  "layer_signed_benefits",
  "layer_observed_steps",
  "low_fingerprint",
  "host_stash",
  "process_memory",
  "device_peaks",
})
_GRADIENT_REPORT_KEYS = frozenset({
  "policy",
  "low_quant_type",
  "high_quant_type",
  "high_layers",
  "low_layers",
  "budget_ratio",
  "budget_scope",
  "budget_base",
  "budget_params",
  "selected_params",
  "total_params",
  "eligible_params",
  "exclude_layers",
  "unsupported_layers",
  "ineligible_groups",
  "allocator",
  "aggregation",
  "precision_plan",
  "observed_layers",
  "statistics_notes",
  "distributed",
  "gradient_steps",
  "phase_forwards",
  "gradient",
  "groups",
})


def _require_report_number(label: str, value: Any) -> None:
  """Require one finite JSON number in a planning report."""

  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"Auto-precision report {label} must be a number, got {type(value)}.")
  if not math.isfinite(float(value)):
    raise ValueError(f"Auto-precision report {label} must be finite, got {value!r}.")


def _require_report_count(label: str, value: Any) -> None:
  """Require one non-negative integer count in a planning report."""

  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(f"Auto-precision report {label} must be a non-negative integer, got "
                     f"{value!r}.")


def _require_report_name_map(label: str, value: Any, *, numbers: bool) -> dict[str, Any]:
  """Require one bounded ``layer -> number/count`` mapping in a gradient report."""

  if not isinstance(value, Mapping):
    raise ValueError(f"Auto-precision report {label} must be an object keyed by layer names.")
  for name, entry in value.items():
    if not isinstance(name, str) or not name:
      raise ValueError(f"Auto-precision report {label} must be keyed by non-empty layer names.")
    if numbers:
      _require_report_number(f"{label}[{name!r}]", entry)
    else:
      _require_report_count(f"{label}[{name!r}]", entry)
  return dict(value)


def _validate_gradient_report(report: Mapping[str, Any], candidates: set[str]) -> None:
  """Validate the bounded gradient report schema and its plan consistency.

  The report persists aggregate and per-layer gradient evidence only: every top-level key and
  every ``gradient`` key is fixed and every mapping is keyed by candidate layer names, so a
  per-layer-per-step matrix or a tensor can not be added to a plan report without failing the
  broadcast validation needs or the replay validation.

  :param report: Gradient planning report.
  :param candidates: Exact candidate layer names of the plan.
  :raises ValueError: When a field is missing, unbounded, mistyped or inconsistent.
  """

  unknown_report = sorted(set(report) - _GRADIENT_REPORT_KEYS)
  missing_report = sorted(_GRADIENT_REPORT_KEYS - set(report))
  if unknown_report or missing_report:
    raise ValueError(f"Auto-precision gradient report is not the bounded gradient schema: "
                     f"missing={missing_report}, unknown={unknown_report}.")
  for key in ("gradient_steps", "phase_forwards"):
    _require_report_count(key, report.get(key))
  gradient = report.get("gradient")
  if not isinstance(gradient, Mapping):
    raise ValueError("Auto-precision gradient report must contain a 'gradient' object.")
  keys = set(gradient)
  missing = sorted(_GRADIENT_BLOCK_KEYS - keys)
  unknown = sorted(keys - _GRADIENT_BLOCK_KEYS)
  if missing or unknown:
    raise ValueError(f"Auto-precision gradient report fields are not the bounded gradient schema: "
                     f"missing={missing}, unknown={unknown}.")
  for key in _GRADIENT_COUNT_FIELDS:
    _require_report_count(f"gradient.{key}", gradient[key])
  for key in _GRADIENT_NUMBER_FIELDS:
    _require_report_number(f"gradient.{key}", gradient[key])
  steps = gradient["gradient_steps"]
  if steps < 1 or report["gradient_steps"] != steps:
    raise ValueError("Auto-precision report gradient_steps must be a positive count that matches "
                     "the gradient block.")
  if report["phase_forwards"] != gradient["phase_forwards"]:
    raise ValueError("Auto-precision report phase_forwards must match the gradient block.")
  if gradient["phase_forwards"] != 3 * steps:
    raise ValueError(f"Auto-precision gradient report records {gradient['phase_forwards']} phase "
                     f"forwards for {steps} gradient step(s); every step measures exactly three "
                     "phases.")
  if gradient["no_signal_steps"] + gradient["signaled_steps"] != steps:
    raise ValueError("Auto-precision gradient report no_signal_steps + signaled_steps must equal "
                     "gradient_steps.")
  if gradient["signaled_steps"] < 1:
    raise ValueError("Auto-precision gradient report must record at least one signaled gradient "
                     "step; an all-no-signal calibration fails instead of planning.")
  if gradient["gradient_builds"] < steps:
    raise ValueError("Auto-precision gradient report gradient_builds must cover every step.")
  if gradient["consistency_action"] not in _GRADIENT_CONSISTENCY_ACTIONS:
    raise ValueError(f"Auto-precision gradient consistency_action must be one of "
                     f"{list(_GRADIENT_CONSISTENCY_ACTIONS)}, got "
                     f"{gradient['consistency_action']!r}.")
  window = gradient["consistency_window"]
  if not isinstance(window, list) or len(window) != 2:
    raise ValueError("Auto-precision gradient consistency_window must be a two-number list.")
  for index, bound in enumerate(window):
    _require_report_number(f"gradient.consistency_window[{index}]", bound)
  per_step = gradient["consistency_per_step"]
  if not isinstance(per_step, list) or len(per_step) != gradient["signaled_steps"]:
    raise ValueError("Auto-precision gradient consistency_per_step must hold one value per "
                     "signaled gradient step.")
  for index, value in enumerate(per_step):
    _require_report_number(f"gradient.consistency_per_step[{index}]", value)
  expected_consistency = math.fsum(per_step) / float(gradient["signaled_steps"])
  if not math.isclose(gradient["consistency"], expected_consistency, rel_tol=1e-9, abs_tol=1e-12):
    raise ValueError(
      f"Auto-precision gradient consistency {gradient['consistency']!r} is not the mean of "
      f"consistency_per_step ({expected_consistency!r}); the report was edited instead of "
      "regenerated.")
  high_layers = report.get("high_layers")
  groups = report.get("groups")
  if isinstance(high_layers, Mapping) and isinstance(groups, list):
    for index, row in enumerate(groups):
      if not isinstance(row, Mapping):
        continue
      members = row.get("layer_names") or []
      if row.get("selected") is not all(name in high_layers for name in members):
        raise ValueError(
          f"Auto-precision gradient report groups[{index}].selected does not match the exact plan "
          "high_layers; the report was edited instead of regenerated.")
  observed = gradient["observed_layers"]
  if (not isinstance(observed, list)
      or any(not isinstance(name, str) or not name for name in observed)
      or observed != sorted(set(observed))):
    raise ValueError("Auto-precision gradient observed_layers must be a sorted list of unique "
                     "layer names.")
  outside = sorted(set(observed) - candidates)
  if outside:
    raise ValueError(f"Auto-precision gradient observed_layers contains non-candidate layers "
                     f"{outside[:5]}.")
  scores = _require_report_name_map("gradient.layer_scores", gradient["layer_scores"], numbers=True)
  signed = _require_report_name_map("gradient.layer_signed_benefits",
                                    gradient["layer_signed_benefits"],
                                    numbers=True)
  counts = _require_report_name_map("gradient.layer_observed_steps",
                                    gradient["layer_observed_steps"],
                                    numbers=False)
  if set(scores) != set(signed) or set(scores) != set(counts):
    raise ValueError("Auto-precision gradient layer_scores, layer_signed_benefits and "
                     "layer_observed_steps must cover the same layers.")
  if sorted(scores) != sorted(set(scores) & candidates):
    raise ValueError("Auto-precision gradient per-layer evidence must stay inside the candidate "
                     "layers of the exact plan.")
  fingerprint = gradient["low_fingerprint"]
  if (not isinstance(fingerprint, str) or len(fingerprint) != 64
      or any(char not in "0123456789abcdef" for char in fingerprint)):
    raise ValueError("Auto-precision gradient low_fingerprint must be a lowercase SHA-256 digest.")
  host_stash = gradient["host_stash"]
  if not isinstance(host_stash, Mapping) or set(host_stash) != {
      "limit_bytes", "weights_bytes", "peak_bytes", "peak_by_stage", "components_by_stage",
      "formula"
  }:
    raise ValueError("Auto-precision gradient host_stash has an invalid schema.")
  if host_stash["limit_bytes"] is not None:
    _require_report_count("gradient.host_stash.limit_bytes", host_stash["limit_bytes"])
  for key in ("weights_bytes", "peak_bytes"):
    _require_report_count(f"gradient.host_stash.{key}", host_stash[key])
  for label in ("peak_by_stage", "components_by_stage"):
    stages = host_stash[label]
    if not isinstance(stages, Mapping):
      raise ValueError(f"Auto-precision gradient host_stash.{label} must be an object.")
    for stage, record in stages.items():
      if label == "peak_by_stage":
        _require_report_count(f"gradient.host_stash.peak_by_stage[{stage!r}]", record)
        continue
      if not isinstance(record, Mapping):
        raise ValueError("Auto-precision gradient host_stash.components_by_stage entries must be "
                         "objects.")
      for component, value in record.items():
        _require_report_count(f"gradient.host_stash.components_by_stage[{stage!r}][{component!r}]",
                              value)
  _require_report_name_map("gradient.process_memory", gradient["process_memory"], numbers=False)
  peaks = gradient["device_peaks"]
  if not isinstance(peaks, Mapping) or set(peaks) != {
      "limit_bytes", "allocated_bytes", "allocated_delta_bytes", "reserved_bytes", "by_phase"
  }:
    raise ValueError("Auto-precision gradient device_peaks has an invalid schema.")
  if peaks["limit_bytes"] is not None:
    _require_report_count("gradient.device_peaks.limit_bytes", peaks["limit_bytes"])
  for key in ("allocated_bytes", "allocated_delta_bytes", "reserved_bytes"):
    _require_report_count(f"gradient.device_peaks.{key}", peaks[key])
  if not isinstance(peaks["by_phase"], Mapping):
    raise ValueError("Auto-precision gradient device_peaks.by_phase must be an object.")
  for phase, record in peaks["by_phase"].items():
    if (not isinstance(record, Mapping)
        or set(record) != {"allocated", "allocated_delta", "reserved"}):
      raise ValueError("Auto-precision gradient device_peaks.by_phase entries must hold "
                       "allocated, allocated_delta and reserved byte counts.")
    for key in ("allocated", "allocated_delta", "reserved"):
      _require_report_count(f"gradient.device_peaks.by_phase[{phase!r}].{key}", record[key])


def _validate_report_scalars(report: Mapping[str, Any], *, partial: bool = False) -> None:
  """Type-check and finiteness-check the report scalars the planning stages rely on.

  :param report: Planning report to validate.
  :param partial: When true, only fields present in ``report`` are checked so a hand-written
    provenance report stays valid; generated and broadcast reports require every scalar.
  :raises ValueError: When a present field is mistyped or a required scalar is missing.
  """

  for key in ("budget_ratio", "total_params", "eligible_params", "budget_params",
              "selected_params"):
    if partial and key not in report:
      continue
    if key == "budget_ratio":
      _require_report_number(key, report.get(key))
    else:
      _require_report_count(key, report.get(key))
  for key in ("calibration_steps", "budget_base"):
    if key in report:
      _require_report_count(key, report[key])
  observed_layers = report.get("observed_layers")
  if observed_layers is not None and (not isinstance(observed_layers, list)
                                      or any(not isinstance(name, str) or not name
                                             for name in observed_layers)):
    raise ValueError("Auto-precision report observed_layers must be a list of layer names.")
  groups = report.get("groups")
  if groups is None and partial:
    return
  if not isinstance(groups, list):
    raise ValueError("Auto-precision report groups must be a list.")
  for index, row in enumerate(groups):
    if not isinstance(row, Mapping):
      raise ValueError(f"Auto-precision report groups[{index}] must be an object.")
    names = row.get("layer_names")
    if (not isinstance(names, list)
        or any(not isinstance(name, str) or not name for name in names)):
      raise ValueError(f"Auto-precision report groups[{index}].layer_names must be non-empty "
                       "layer names.")
    if not partial or "num_params" in row:
      _require_report_count(f"groups[{index}].num_params", row.get("num_params"))
    if row.get("score") is not None:
      _require_report_number(f"groups[{index}].score", row["score"])
    if "benefit" in row:
      _require_report_number(f"groups[{index}].benefit", row["benefit"])
    if "selected" in row and not isinstance(row["selected"], bool):
      raise ValueError(f"Auto-precision report groups[{index}].selected must be a bool.")


def _validate_report_groups(report: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
  """Check the recorded report role groups against the exact plan layer maps.

  Planner reports group the plan layers into atomic role units: every group lists existing plan
  layers once, stays on one side of the high/low boundary and records ``selected`` exactly when
  its members were promoted. Only the invariants every generator satisfies are required, so a
  partial provenance report that records groups keeps working.

  :param report: Planning report holding an optional ``groups`` list.
  :param plan: Schema-validated exact plan the report describes.
  :raises ValueError: When a group is malformed or disagrees with the plan high layers.
  """

  groups = report.get("groups")
  if groups is None:
    return
  high_layers = plan["high_layers"]
  plan_layers = set(plan["supported_low_layers"])
  seen: set[str] = set()
  for index, row in enumerate(groups):
    names = row["layer_names"]
    if not names:
      raise ValueError(f"Auto-precision report groups[{index}] must list at least one layer.")
    repeated = sorted({name for name in names if name in seen or names.count(name) > 1})
    if repeated:
      raise ValueError(f"Auto-precision report groups[{index}] repeats layers {repeated[:5]}; "
                       "role groups must not overlap.")
    seen.update(names)
    ghost = sorted(set(names) - plan_layers)
    if ghost:
      raise ValueError(f"Auto-precision report groups[{index}] names non-plan layers "
                       f"{ghost[:5]}.")
    promoted = {name in high_layers for name in names}
    if len(promoted) != 1:
      raise ValueError(f"Auto-precision report groups[{index}] mixes high and low layers; every "
                       "role group must stay on one side of the exact plan.")
    selected = row.get("selected")
    if not isinstance(selected, bool):
      raise ValueError(f"Auto-precision report groups[{index}].selected must be a bool.")
    if selected is not promoted.pop():
      raise ValueError(f"Auto-precision report groups[{index}].selected does not match the exact "
                       "plan high_layers; the report was edited instead of regenerated.")


def _validate_report_accounting(report: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
  """Recompute the recorded report accounting from the exact plan layers and budget rule.

  Planner reports record parameter counts that follow from the plan: ``total_params`` sums the
  supported low layers, ``selected_params`` sums the promoted layers, every group sums its own
  members and ``budget_params`` truncates ``budget_ratio`` times the recorded budget base. A rule
  runs only when every field it reads is present, so a partial provenance report stays valid
  while an edited scalar disagrees with the plan.

  :param report: Planning report holding optional accounting fields.
  :param plan: Schema-validated exact plan the report describes.
  :raises ValueError: When a recorded scalar contradicts the plan layers or the budget rule.
  """

  metadata = plan["layer_metadata"]
  layer_params = {name: entry["num_params"] for name, entry in metadata.items()}

  def _sum_params(names) -> int:
    return sum(layer_params[name] for name in names)

  if "total_params" in report and report["total_params"] != _sum_params(
      plan["supported_low_layers"]):
    raise ValueError("Auto-precision report total_params does not match the exact plan supported "
                     "low layers.")
  if "selected_params" in report and report["selected_params"] != _sum_params(plan["high_layers"]):
    raise ValueError("Auto-precision report selected_params does not match the exact plan high "
                     "layers.")
  groups = report.get("groups")
  if isinstance(groups, list) and all(
      isinstance(row, Mapping) and "num_params" in row for row in groups):
    for index, row in enumerate(groups):
      if row["num_params"] != _sum_params(row["layer_names"]):
        raise ValueError(f"Auto-precision report groups[{index}].num_params does not match its "
                         "plan layers.")
    if "eligible_params" in report and all(isinstance(row.get("eligible"), bool) for row in groups):
      eligible = sum(row["num_params"] for row in groups if row["eligible"])
      if report["eligible_params"] != eligible:
        raise ValueError("Auto-precision report eligible_params does not match its eligible role "
                         "groups.")
  if "budget_scope" in report and report["budget_scope"] not in ("eligible", "total"):
    raise ValueError("Auto-precision report budget_scope must be 'eligible' or 'total'.")
  base = report.get("budget_base")
  scope = report.get("budget_scope")
  if base is not None and scope in ("eligible", "total"):
    base_key = "total_params" if scope == "total" else "eligible_params"
    if base_key in report and report[base_key] != base:
      raise ValueError(f"Auto-precision report budget_base does not match {base_key} for "
                       f"budget_scope {scope!r}.")
  if base is None and scope in ("eligible", "total"):
    base = report.get("total_params" if scope == "total" else "eligible_params")
  if (isinstance(base, int) and not isinstance(base, bool) and "budget_ratio" in report
      and "budget_params" in report):
    if report["budget_params"] != int(report["budget_ratio"] * base):
      raise ValueError("Auto-precision report budget_params does not match budget_ratio times the "
                       "exact plan budget base.")
  if "allocator" in report:
    allocator = report["allocator"]
    if allocator not in ("fixed_role", "score", "density"):
      raise ValueError("Auto-precision report allocator must be one of 'fixed_role', 'score' or "
                       f"'density', got {allocator!r}.")
    if report.get("policy") == "fixed_role" and allocator != "fixed_role":
      raise ValueError("Auto-precision report allocator for a fixed_role plan must be "
                       "'fixed_role'.")
    if report.get("policy") in ("observer", "gradient") and allocator == "fixed_role":
      raise ValueError(f"Auto-precision report allocator for a {report['policy']} plan must be "
                       "'score' or 'density'.")


def _validate_report_against_plan(report: Mapping[str, Any], plan: Mapping[str, Any], *,
                                  partial: bool) -> None:
  """Check one auto-precision report against its exact plan with the generation rules.

  :param report: Embedded report or broadcast payload report to check.
  :param plan: Schema-validated exact plan the report must describe.
  :param partial: When true, report fields the planner did not record are tolerated so hand-written
    provenance stays valid; broadcast payloads require every planner field.
  :raises ValueError: When a recorded field is malformed or disagrees with the plan.
  """

  if not partial:
    missing = sorted({
      "policy", "low_quant_type", "high_quant_type", "high_layers", "low_layers", "exclude_layers"
    } - set(report))
    if missing:
      raise ValueError(f"Auto-precision planning report is missing planner fields {missing}.")
  for key in ("high_layers", "low_layers"):
    if key in report and report[key] != plan[key]:
      raise ValueError("Auto-precision report high/low layer maps do not match the exact plan.")
  if "low_quant_type" in report and report["low_quant_type"] != plan["low_quant_type"]:
    raise ValueError(f"Auto-precision report low_quant_type {report['low_quant_type']!r} does not "
                     f"match the exact plan low_quant_type {plan['low_quant_type']!r}.")
  if "high_quant_type" in report:
    expected_high = _plan_high_type(plan)
    declared_high = report["high_quant_type"]
    if plan["high_layers"] and declared_high != expected_high:
      raise ValueError(f"Auto-precision report high_quant_type {declared_high!r} does not match "
                       f"the high precision type {expected_high!r} derived from the exact plan "
                       "high_layers.")
    if not plan["high_layers"] and (not isinstance(declared_high, str) or
                                    (declared_high != "bf16"
                                     and native_family(declared_high) is None)):
      raise ValueError(f"Auto-precision report high_quant_type {declared_high!r} is not a "
                       "supported high precision type; an all-low plan reports either 'bf16' or "
                       "the configured native high type.")
  policy = report.get("policy")
  if "policy" in report and policy not in _PLAN_POLICIES:
    raise ValueError(f"Auto-precision report policy must be one of {list(_PLAN_POLICIES)}, got "
                     f"{policy!r}.")
  if "exclude_layers" in report:
    exclude_layers = report["exclude_layers"]
    if not isinstance(exclude_layers, list) or any(not isinstance(pattern, str)
                                                   for pattern in exclude_layers):
      raise ValueError("Auto-precision report exclude_layers must be a list of exclude patterns.")
  _validate_report_scalars(report, partial=partial)
  if policy == "gradient" or any(key in report
                                 for key in ("gradient", "gradient_steps", "phase_forwards")):
    _validate_gradient_report(report, set(plan["supported_low_layers"]))
    if report.get("policy") != "gradient":
      raise ValueError("Auto-precision gradient report policy must be 'gradient'.")
  _validate_report_groups(report, plan)
  _validate_report_accounting(report, plan)


def _validate_plan_payload(payload: Any) -> None:
  """Schema-validate the broadcast plan and require the report to match it exactly."""

  if not isinstance(payload, dict) or set(payload) != {"plan", "report"}:
    raise ValueError("Auto-precision planning payload must contain exactly plan and report.")
  plan = validate_auto_precision_plan_data(payload["plan"])
  report = payload["report"]
  if not isinstance(report, dict):
    raise ValueError("Auto-precision planning report must be a JSON object.")
  _validate_report_against_plan(report, plan, partial=False)
  embedded = plan.get("report")
  if isinstance(embedded, Mapping) and report != dict(embedded):
    drifted = sorted(key for key in set(report) | set(embedded)
                     if report.get(key) != embedded.get(key))
    raise ValueError(f"Auto-precision report fields {drifted} do not match the exact plan report; "
                     "regenerate the plan instead of editing the broadcast report.")


def _validate_plan_report_for_replay(plan: Mapping[str, Any]) -> None:
  """Validate the report embedded in a loaded plan before any replay execution.

  Plan generation validates the whole ``plan``/``report`` payload, but a plan loaded from disk or
  from a component manifest only passed the JSON plan schema: replay copies its embedded report
  into ``module._auto_precision_result``. Every embedded report is therefore re-validated against
  the exact plan with the generation rules for all planning policies: its high/low layer maps,
  quant types, policy, exclude patterns, scalar accounting and role groups must still describe
  the plan, and a gradient report must also pass the bounded gradient schema. A plan without an
  embedded report (omitted, ``null`` or the empty object written by
  ``build_auto_precision_plan(report=None)``) keeps its replay compatibility, and a hand-written
  provenance report only checks the fields it records.

  :param plan: Schema-validated exact plan whose embedded report is checked.
  :raises ValueError: When the embedded report is malformed or disagrees with the exact plan.
  """

  report = plan.get("report")
  if not isinstance(report, Mapping) or not report:
    return
  resolved = validate_auto_precision_plan_data(plan)
  _validate_report_against_plan(report, resolved, partial=True)


def _validate_replay_plan_data(plan: Any) -> dict[str, Any]:
  """Schema-validate one broadcast replay plan and its embedded report."""

  resolved = validate_auto_precision_plan_data(plan)
  _validate_plan_report_for_replay(resolved)
  return resolved


def _payload_fingerprint(payload: dict[str, Any]) -> str:
  return payload["plan"]["model"]["candidate_fingerprint"]


def _run_config_payload(config: QuantizeConfig, auto: dict[str, Any],
                        policy: str) -> dict[str, Any]:
  """Return every config field that changes plan generation or execution.

  ``calibration_fn`` is a callable and ``plan_path`` is deliberately read on rank 0 only, so
  neither can take part in a cross-rank comparison. The gradient memory caps are generation
  inputs too: they decide whether a calibration is allowed to finish, so ranks that disagree on
  them must fail symmetrically before any forward.
  """

  gradient_only = policy == "gradient"
  return {
    "low_quant_type": config.quant_type,
    "policy": policy,
    "high_quant_type": auto.get("high_quant_type"),
    "budget_ratio": auto.get("budget_ratio"),
    "budget_scope": auto.get("budget_scope", "eligible"),
    "score_aggregation": auto.get("score_aggregation", "weighted"),
    "allocator": auto.get("allocator", "score"),
    "gradient_steps": auto.get("gradient_steps", 1) if gradient_only else None,
    "gradient_consistency": auto.get("gradient_consistency", "warn") if gradient_only else None,
    "gradient_max_host_bytes": auto.get("gradient_max_host_bytes") if gradient_only else None,
    "gradient_max_device_bytes": auto.get("gradient_max_device_bytes") if gradient_only else None,
    "fp4_kwargs": dict(sorted((config.get_fp4_kwargs() or {}).items())),
    "fp8_fused_mlp": bool(getattr(config, "fp8_fused_mlp", False)),
    "fp4_fused_mlp": bool(getattr(config, "fp4_fused_mlp", False)),
    "exclude_layers": list(config.exclude_layers or ()),
  }


def _run_fingerprint(candidate: str, config: QuantizeConfig, auto: dict[str, Any],
                     policy: str) -> str:
  """Hash the candidate fingerprint together with the run config every rank must agree on."""

  payload = {
    "candidate_fingerprint": candidate,
    "config": _run_config_payload(config, auto, policy),
  }
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  return hashlib.sha256(encoded).hexdigest()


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
) -> tuple[list[dict[str, dict[str, float]]], list[Any], Callable[[], int]]:
  """Capture per-root-forward observer deltas without changing the public observer lifecycle.

  :param module: Root module whose forward boundaries define calibration steps.
  :param observer: Private auto-precision observer with cumulative statistics.
  :returns: Per-step raw statistics, removable root hooks, and a depth consistency probe.
  """
  step_stats: list[dict[str, dict[str, float]]] = []
  depth = 0
  before: dict[str, dict[str, float]] | None = None

  def pre_forward(_module, _args) -> None:
    nonlocal depth, before
    if depth == 0:
      before = observer.error_stats()
    depth += 1

  def post_forward(_module, _args, _output) -> None:
    nonlocal depth
    depth -= 1
    if depth != 0:
      return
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

  handles = [module.register_forward_pre_hook(pre_forward)]
  try:
    handles.append(module.register_forward_hook(post_forward))
  except BaseException:
    handles[0].remove()
    raise
  return step_stats, handles, lambda: depth


def _validate_observer_step_attribution(
  step_stats: list[dict[str, dict[str, float]]],
  stats: dict[str, dict[str, float]],
) -> None:
  """Require per-step deltas to account for every cumulative observer sample."""
  attributed: dict[str, dict[str, float]] = {}
  for step in step_stats:
    for name, entry in step.items():
      row = attributed.setdefault(name, {"sse": 0.0, "sref": 0.0})
      row["sse"] += entry["sse"]
      row["sref"] += entry["sref"]
  mismatch = set(attributed) != set(stats)
  if not mismatch:
    for name, entry in stats.items():
      for key in ("sse", "sref"):
        if not math.isclose(attributed[name][key], entry[key], rel_tol=1e-9, abs_tol=1e-12):
          mismatch = True
          break
      if mismatch:
        break
  if mismatch:
    raise RuntimeError(
      "auto_precision observer samples were not fully attributed to root-forward steps. "
      "calibration_fn must call the root module through module(...); direct module.forward(...) "
      "calls bypass root hooks. Nested or interrupted forwards must be paired and not silently "
      "swallowed.")


def _legacy_dtensor_candidates(module: nn.Module, metas: dict[str, LayerMeta],
                               surface: _TpSurface) -> list[str]:
  """Candidate layers whose weight keeps a legacy DTensor mesh layout."""

  from torch.distributed.tensor import DTensor

  names: list[str] = []
  for name, meta in sorted(metas.items()):
    if name in surface.native_wrappers or meta.shard_mode is None:
      continue
    if not isinstance(getattr(module.get_submodule(name), "weight", None), DTensor):
      continue
    names.append(name)
  return names


def _reject_legacy_bf16_high(module: nn.Module,
                             metas: dict[str, LayerMeta],
                             surface: _TpSurface,
                             *,
                             high_type: str | None = None,
                             high_layers: Mapping[str, str] | None = None) -> None:
  """Fail closed for any legacy DTensor plan that keeps a layer in BF16.

  A legacy quantized DTensor shard layer returns a plain local tensor, while a BF16 DTensor layer
  can only consume DTensor activations through ``F.linear``. No layer order makes that executable:
  the BF16 layer may be the very first layer that receives a plain input. ``high_quant_type="bf16"``
  is therefore rejected for legacy DTensor layers even when the budget would select no group; an
  all-low legacy plan needs a native high type (for example ``float8_per_row``) plus a
  ``budget_ratio`` small enough that no group fits.
  """

  legacy = _legacy_dtensor_candidates(module, metas, surface)
  if not legacy:
    return
  if high_layers is not None:
    bf16_layers = sorted(name for name, quant_type in high_layers.items() if quant_type == "bf16")
  else:
    bf16_layers = list(legacy) if high_type == "bf16" else []
  if not bf16_layers:
    return
  raise NotImplementedError(
    f"auto_precision cannot keep legacy DTensor layer(s) {bf16_layers[:4]} in BF16: quantized "
    "legacy DTensor shards return plain local tensors and a BF16 DTensor layer cannot consume "
    "them through F.linear. high_quant_type='bf16' is rejected for legacy DTensor layers even "
    "when the budget would select no group; for an all-low legacy plan use a native high type "
    "(for example 'float8_per_row') together with a budget_ratio small enough that no group fits.")


def _s0_policy_surface(module: nn.Module,
                       config: QuantizeConfig,
                       auto: dict[str, Any],
                       policy: str,
                       ctx: DistributedContext | None = None) -> tuple[_TpSurface, list[Any]]:
  """Validate policy-level surfaces before any layer collection or module mutation.

  Gradient calibration is strictly single-rank: it measures three phases of one root forward, so a
  resolved group with more than one rank, native TP groups, fused MLP passes and every TP/CP surface
  are rejected here, before the transaction is taken.

  :param module: Root module being quantized.
  :param config: Quantization configuration.
  :param auto: Resolved auto precision config mapping.
  :param policy: Resolved auto precision policy name.
  :param ctx: Resolved distributed context, when the caller already resolved it.
  :returns: The resolved TP surface and the pending cache v2 installers to suspend during S2.
  """

  pending_v2_installers: list[Any] = []
  if policy != "replay":
    if policy not in ("observer", "fixed_role", "gradient"):
      raise ValueError(f"Unsupported auto_precision policy {policy!r}.")
    if policy in ("observer", "gradient"):
      if auto.get("calibration_fn") is None:
        raise ValueError(f"auto_precision policy={policy!r} requires calibration_fn.")
      _preflight_calibration_callback(auto["calibration_fn"], policy)
  if policy == "gradient":
    if getattr(config, "fp8_fused_mlp", False) or getattr(config, "fp4_fused_mlp", False):
      raise NotImplementedError(
        "auto_precision policy='gradient' does not support fp8_fused_mlp/fp4_fused_mlp passes; "
        "disable the fused MLP passes.")
    if ctx is not None and getattr(ctx, "native_tp", False):
      raise NotImplementedError(
        "auto_precision policy='gradient' does not support native tensor-parallel groups.")
    if ctx is not None and ctx.world_size != 1:
      raise NotImplementedError(
        "auto_precision policy='gradient' only supports single-rank calibration; the resolved "
        f"group has world_size={ctx.world_size}. Distributed gradient generation is unsupported.")
  _preflight_fused_surface(module, config)
  if policy in ("observer", "gradient"):
    pending_v2_installers = _preflight_live_calibration_surface(module, policy)
  if policy == "gradient":
    return _preflight_gradient_tp_surface(module, config, policy=policy), pending_v2_installers
  surface = _preflight_tp_surface(module, config)
  return surface, pending_v2_installers


def _s0_metadata(module: nn.Module, config: QuantizeConfig, auto: dict[str, Any], policy: str,
                 surface: _TpSurface, replay_plan: dict[str, Any] | None,
                 ctx: DistributedContext) -> dict[str, Any]:
  """Collect candidate metadata, validate the DTensor/observer surface and fingerprint locally."""

  low_type = config.quant_type
  if replay_plan is not None:
    high_type = "bf16"
    metas = collect_auto_meta(module, config, low_type, high_type)
    supported_low = list(replay_plan["supported_low_layers"])
  else:
    high_type = auto["high_quant_type"]
    metas = collect_auto_meta(module, config, low_type, high_type)
    if not metas:
      raise ValueError("auto_precision did not find any quantizable linear layer. Check "
                       "repeated_blocks/exclude_layers.")
    supported_low = [name for name, meta in metas.items() if meta.low_reason is None]
    if not supported_low:
      details = "; ".join(f"{name}: {meta.low_reason}" for name, meta in list(metas.items())[:5])
      raise ValueError(f"auto_precision found no layer supported by {low_type!r}. First skip "
                       f"reasons: {details}")
  tp_mode = _validate_dtensor_candidates(module, metas, surface, policy=policy, ctx=ctx)
  _preflight_observer_surface(module, metas, surface, policy=policy)
  if policy == "gradient":
    _preflight_gradient_candidates(module, metas, supported_low, policy=policy)
  if replay_plan is not None:
    _reject_legacy_bf16_high(module, metas, surface, high_layers=replay_plan["high_layers"])
  else:
    _reject_legacy_bf16_high(module, metas, surface, high_type=high_type)
  fingerprint = candidate_fingerprint(module, metas)
  return {
    "metas": metas,
    "supported_low": supported_low,
    "high_type": high_type,
    "tp_mode": tp_mode,
    "fingerprint": fingerprint,
    "run_fingerprint": _run_fingerprint(fingerprint, config, auto, policy),
  }


def _replay_plan(module: nn.Module, config: QuantizeConfig,
                 ctx: DistributedContext) -> dict[str, Any]:
  """Load the exact replay plan on rank 0 only, broadcast it and validate it on every rank."""

  from .auto_precision_replay import prepare_auto_precision_replay

  auto = config.get_auto_precision()
  loaded = broadcast_plan(ctx,
                          lambda: load_auto_precision_plan(auto["plan_path"]),
                          stage="S0-replay",
                          validate=_validate_replay_plan_data)
  return run_symmetric(ctx, "S0-replay",
                       lambda: prepare_auto_precision_replay(module, config, plan=loaded))


def _distributed_section(ctx: DistributedContext, surface: _TpSurface, tp_mode: str, *,
                         statistics: str) -> dict[str, Any]:
  """Build the ``distributed`` report section for one auto-precision result."""

  tp_active = tp_mode != "unsharded"
  if tp_active and surface.cp_size > 1:
    parallel_mode = "tp_context_parallel"
  elif tp_active:
    parallel_mode = "tp"
  elif surface.cp_size > 1:
    parallel_mode = "context_parallel"
  else:
    parallel_mode = "unsharded"
  return context_report(ctx,
                        parallel_mode=parallel_mode,
                        tp_mode=tp_mode,
                        statistics=statistics,
                        reduction="rank_order_fsum" if ctx.reduces else "none",
                        cp_size=surface.cp_size)


def _group_semantics(groups: list[RoleGroup], metas: dict[str, LayerMeta], surface: _TpSurface, *,
                     measure: bool) -> tuple[dict[str, str], dict[str, str]]:
  """Report per-group statistics semantics and the module-wide measured token domain."""

  domain = _token_domain(surface)
  statistics: dict[str, str] = {}
  token_domain: dict[str, str] = {}
  for group in groups:
    token_domain[group.name] = domain
    if not measure:
      statistics[group.name] = "not_measured"
      continue
    kinds = {_measurement_semantics(metas[name]) for name in group.layer_names}
    if "replicated" in kinds:
      raise NotImplementedError(
        f"auto_precision cannot reduce replicated measurements of role group {group.name!r}; "
        "every rank would measure the same output.")
    if kinds == {"additive"}:
      statistics[group.name] = "additive"
    elif kinds == {"row_partial_heuristic"}:
      statistics[group.name] = "row_partial_heuristic"
    else:
      statistics[group.name] = "mixed_additive_row_partial"
  return statistics, token_domain


def _statistics_notes(groups: list[RoleGroup], statistics: dict[str, str], surface: _TpSurface,
                      ctx: DistributedContext) -> list[str]:
  """Describe heuristic statistics explicitly so reports never claim global error."""

  notes: list[str] = []
  for group in groups:
    kind = statistics.get(group.name)
    if kind == "row_partial_heuristic":
      notes.append(
        f"group {group.name!r} only exposes local-row-partial heuristic statistics: native "
        "row-wise TP inner outputs are partial sums, so the reduced score is a local-row-partial "
        "sensitivity heuristic, not post-collective global error.")
    elif kind == "mixed_additive_row_partial":
      notes.append(
        f"group {group.name!r} mixes additive column statistics with local-row-partial heuristic "
        "statistics: row-wise native TP inner outputs are partial sums, so the mixture is a "
        "local-row-partial sensitivity heuristic, not post-collective global error.")
  if surface.cp_size > 1:
    notes.append(f"statistics were reduced across {ctx.world_size} rank(s) with context-parallel "
                 f"degree {surface.cp_size}; token-disjoint inputs keep local input/output "
                 "pairing additive.")
  return notes


def _build_fixed_role_payload(module: nn.Module, config: QuantizeConfig, metas: dict[str,
                                                                                     LayerMeta],
                              supported_low: list[str], auto: dict[str, Any], surface: _TpSurface,
                              tp_mode: str, ctx: DistributedContext) -> dict[str, Any]:
  """Select fixed-role groups on the calling (rank 0) process and build plan plus report."""

  low_type = config.quant_type
  high_type = auto["high_quant_type"]
  budget_ratio = auto["budget_ratio"]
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
  statistics, token_domain = _group_semantics(groups, metas, surface, measure=False)
  auto_result = {
    "policy":
    "fixed_role",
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
    list(config.exclude_layers or []),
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
    "distributed":
    _distributed_section(ctx, surface, tp_mode, statistics="not_measured"),
    "groups":
    _group_payload(groups,
                   None, {group.name
                          for group in selected},
                   ineligible_reasons=ineligible_reasons,
                   statistics=statistics,
                   token_domain=token_domain),
    "execution": {
      "fp8_fused_mlp": bool(getattr(config, "fp8_fused_mlp", False)),
      "fp4_fused_mlp": bool(getattr(config, "fp4_fused_mlp", False)),
    },
  }
  return _plan_payload(module,
                       metas,
                       low_type,
                       high_type,
                       high_names,
                       low_names,
                       auto_result,
                       config=config)


def _build_observer_payload(module: nn.Module, config: QuantizeConfig, metas: dict[str, LayerMeta],
                            supported_low: list[str], low_q: list[str],
                            step_stats: list[dict[str, dict[str, float]]], *, ref_names: set[str],
                            observed_layers: set[str], auto: dict[str, Any], surface: _TpSurface,
                            tp_mode: str, ctx: DistributedContext) -> dict[str, Any]:
  """Select observer groups on the calling (rank 0) process and build plan plus report."""

  low_type = config.quant_type
  high_type = auto["high_quant_type"]
  budget_ratio = auto["budget_ratio"]
  groups = build_role_groups(module, metas, set(low_q))
  eligible_groups = []
  ineligible_reasons: dict[str, list[str]] = {}
  for group in groups:
    reasons: list[str] = []
    for name in group.layer_names:
      if name not in ref_names:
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
  remaining_low = [name for name in low_q if name not in selected_names]
  statistics, token_domain = _group_semantics(groups, metas, surface, measure=True)
  auto_result = {
    "policy":
    "observer",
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
    list(config.exclude_layers or []),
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
    "distributed":
    _distributed_section(ctx,
                         surface,
                         tp_mode,
                         statistics="global_rank_order_fsum" if ctx.reduces else "local"),
    "observed_layers":
    sorted(observed_layers),
    "statistics_notes":
    _statistics_notes(groups, statistics, surface, ctx),
    "groups":
    _group_payload(groups,
                   scores, {group.name
                            for group in selected},
                   ineligible_reasons=ineligible_reasons,
                   observed_layers=observed_layers,
                   benefits=benefits,
                   statistics=statistics,
                   token_domain=token_domain),
    "execution": {
      "fp8_fused_mlp": bool(getattr(config, "fp8_fused_mlp", False)),
      "fp4_fused_mlp": bool(getattr(config, "fp4_fused_mlp", False)),
    },
  }
  return _plan_payload(module,
                       metas,
                       low_type,
                       high_type,
                       high_names,
                       remaining_low,
                       auto_result,
                       config=config)


def _observer_attach_targets(
    module: nn.Module,
    names: list[str]) -> tuple[dict[str, nn.Module], dict[str, nn.Module], dict[str, Any]]:
  """Map wrapper-qualified layer names onto private observer hook targets and shard specs."""

  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  quantized: dict[str, nn.Module] = {}
  targets: dict[str, nn.Module] = {}
  shards: dict[str, Any] = {}
  for name in names:
    layer = module.get_submodule(name)
    quantized[name] = layer
    if isinstance(layer, TensorParallelLinear):
      targets[name] = layer.linear
      continue
    spec = getattr(layer, "_cache_dit_tp_spec", None)
    if spec is not None:
      shards[name] = spec
  return quantized, targets, shards


def _stage_low_pass(
  module: nn.Module, config: QuantizeConfig, policy: str, observer: QuantizeObserver | None,
  supported_low: list[str], transaction: AutoPrecisionTransaction, step_hooks: list[Any]
) -> tuple[list[str], dict[str, str], list[dict[str, dict[str, float]]], Callable[[], int]]:
  """S1: low-precision pass plus private observer attachment and step hooks."""

  if observer is None:
    return [], {}, [], lambda: 0
  refs = transaction.refs
  if not refs:
    raise RuntimeError("auto_precision found no BF16 linear references for calibration.")
  low_q, low_skip = run_group(module, config, config.quant_type, supported_low)
  if not low_q and supported_low:
    raise RuntimeError(f"auto_precision low-precision quantization produced no layers; requested "
                       f"{len(supported_low)} layer(s). Rolling back the whole transaction.")
  require_exact_quantized_layers("low", supported_low, low_q)
  _preflight_quantized_observer_surface(module, low_q, policy=policy)
  quantized_map, hook_targets, shard_specs = _observer_attach_targets(module, low_q)
  attach_refs = {name: refs[name] for name in low_q if name in refs}
  observer.attach(module,
                  attach_refs,
                  quantized_linears=quantized_map,
                  hook_targets=hook_targets,
                  shard_specs=shard_specs)
  step_stats, handles, step_depth = _install_observer_step_hooks(module, observer)
  step_hooks.extend(handles)
  return low_q, low_skip, step_stats, step_depth


def _clear_released_v2_markers(installer: Any) -> None:
  """Remove cache-v2 cached-mode markers left on the transformer after ``release()``.

  ``BlockDispatchInstaller.__init__`` records ``_cache_dit_cache_mode='v2'``, ``_is_cached`` and
  context bookkeeping on the transformer and registers it in ``pipe._cache_dit_cached_transformers``
  before it is ever installed. ``release()`` restores callables and pass hooks only; clearing those
  pending markers here keeps a later ``enable_cache`` from treating the released surface as already
  cached. Only this transformer's own context names are removed from the shared pipeline context
  manager, so sibling transformers' live contexts and schedulers survive; the pipeline anchor list
  itself is kept so ``disable_cache(pipe)`` still finds non-canonically named transformers. Markers
  are left untouched if another live installer now owns the transformer.

  :param installer: Installer whose ``release()`` just succeeded.
  """

  transformer = getattr(installer, "transformer", None)
  if transformer is None or "_cache_dit_v2_installer" in transformer.__dict__:
    return
  if transformer.__dict__.get("_cache_dit_cache_mode") != "v2":
    return
  context_manager = transformer.__dict__.get("_context_manager")
  context_names = transformer.__dict__.get("_context_names")
  if (context_manager is not None and hasattr(context_manager, "remove_context")
      and isinstance(context_names, (list, tuple))):
    for name in context_names:
      context_manager.remove_context(name)
  for key in ("_cache_dit_cache_mode", "_is_cached", "_context_manager", "_context_names"):
    transformer.__dict__.pop(key, None)
  pipe = getattr(getattr(installer, "block_adapter", None), "pipe", None)
  if pipe is None:
    return
  wired = pipe.__dict__.get("_cache_dit_cached_transformers")
  if isinstance(wired, list):
    wired[:] = [module for module in wired if module is not transformer]


def _release_calibration_installers(installers: list[Any], error: BaseException) -> None:
  """Release every suspended installer the calibration callback no longer leaves pending.

  Quantization rolls back its transaction on a calibration failure, so a cache v2 installer that
  installed itself behind the thread-local suspension would keep block dispatchers on layers whose
  quantization is gone. The released installer reports ``installed=False, released=True`` and its
  blocks and cached-mode markers are restored. A failing release never replaces ``error``: it is
  attached as a note so the calibration failure stays the primary error.

  :param installers: Pending installers that were suspended for the calibration callback.
  :param error: The calibration failure whose identity must survive the cleanup.
  """

  for installer in installers:
    if not (getattr(installer, "installed", False) or getattr(installer, "released", False)):
      continue
    try:
      installer.release()
      _clear_released_v2_markers(installer)
    except BaseException as release_exc:
      error.add_note(
        f"releasing cache v2 installer {installer!r} after the calibration failure also failed "
        f"({type(release_exc).__name__}: {release_exc}); its block dispatchers may still be "
        "attached.")


def _require_pending_installers_untouched(installers: list[Any]) -> None:
  """Fail when calibration let a suspended pending cache v2 installer install or release itself.

  :func:`BlockDispatchInstaller.suspend_calibration` only suspends the calling thread, so a
  calibration forward on another thread installs the cache v2 dispatchers behind the suspension's
  back. Quantization must not continue with a cache surface it never validated, and it must not
  roll its transaction back while those dispatchers stay active either: every installer that is no
  longer pending is released before the error is raised, so the transformer keeps a plain forward
  surface that matches the rolled-back quantization.

  :param installers: Pending installers that were suspended for the calibration callback.
  :raises RuntimeError: When any suspended installer is no longer pending.
  """

  changed = [
    installer for installer in installers
    if getattr(installer, "installed", False) or getattr(installer, "released", False)
  ]
  if not changed:
    return
  described = ", ".join(repr(installer) for installer in changed)
  error = RuntimeError(
    f"auto_precision calibration left {len(changed)} pending cache v2 installer(s) no longer "
    f"pending ({described}); they are released before rollback. Calibration forwards must run "
    "on the calling thread of the calibration_fn: the suspension only covers this thread, so a "
    "forward on another thread installs the cache v2 dispatchers and begins real cache passes "
    "behind quantization.")
  _release_calibration_installers(changed, error)
  raise error


def _stage_calibrate(module: nn.Module, auto: dict[str, Any], policy: str,
                     observer: QuantizeObserver, step_stats: list[dict[str, dict[str, float]]],
                     step_depth: Callable[[], int], pending_v2_installers: list[Any]) -> None:
  """S2: symmetric user calibration and local sample checks.

  Every pending cache v2 installer is suspended for the callback only: its forwards skip lazy
  installation and pass accounting, so calibration can measure the transformer without installing
  dispatchers or committing cached steps. The suspension is thread-local, so the calibration
  callback must run its forwards on the calling thread; every suspended installer is re-checked to
  be still pending once the suspension exits. A calibration failure that leaves such an installer
  installed releases it as well, so the transaction rollback never meets live cache v2 dispatchers.
  The AP-7 step-depth guard and observer attribution run after the suspension exits.
  """
  calibration_fn = auto.get("calibration_fn")
  calibration_plan = _preflight_calibration_callback(calibration_fn, policy)
  try:
    with contextlib.ExitStack() as suspend:
      for installer in pending_v2_installers:
        suspend.enter_context(installer.suspend_calibration())
      _invoke_calibration_callback(calibration_fn, module, calibration_plan, policy=policy)
  except BaseException as exc:
    _release_calibration_installers(pending_v2_installers, exc)
    raise
  _require_pending_installers_untouched(pending_v2_installers)
  if step_depth() != 0:
    raise RuntimeError(
      "auto_precision calibration ended with an unclosed root-forward step. A forward "
      "exception was raised and swallowed before the root post-forward hook ran.")
  if not observer.has_samples():
    raise RuntimeError(
      "auto_precision calibration_fn did not run any observed quantized layer; no observer "
      "samples were collected.")
  if not step_stats:
    raise RuntimeError(
      "auto_precision calibration collected layer samples but no root-forward step statistics; "
      "calibration_fn must call the root module through module(...), not module.forward(...).")
  _validate_observer_step_attribution(step_stats, observer.error_stats())


def _reduce_step_stats(
  ctx: DistributedContext, step_stats: list[dict[str, dict[str, float]]]
) -> tuple[list[dict[str, dict[str, float]]], set[str]]:
  """Reduce per-step observer accumulators across ranks and union the observed layers."""

  if not ctx.reduces:
    reduced = []
    observed: set[str] = set()
    for stats in step_stats:
      global_stats, step_observed = reduce_error_stats(ctx, stats, stage="S3")
      reduced.append(global_stats)
      observed |= step_observed
    return reduced, observed
  gather_fingerprint(ctx,
                     str(len(step_stats)),
                     stage="S3",
                     label="calibration root-forward step count")
  reduced = []
  observed = set()
  for index in range(len(step_stats)):
    global_stats, step_observed = reduce_error_stats(ctx, step_stats[index], stage="S3")
    reduced.append(global_stats)
    observed |= step_observed
  return reduced, observed


def _accept_selection(module: nn.Module, payload: dict[str, Any], metas: dict[str, LayerMeta],
                      surface: _TpSurface, *, config: QuantizeConfig) -> None:
  """Validate the received selection against the local config and legacy surfaces, then adopt."""

  plan = payload["plan"]
  if config.quant_type != plan["low_quant_type"]:
    raise ValueError(f"auto_precision plan low type {plan['low_quant_type']!r} does not match the "
                     f"locally configured base type {config.quant_type!r}.")
  _reject_legacy_bf16_high(module, metas, surface, high_layers=plan["high_layers"])
  _adopt_payload(module, payload)


def _replace_with_bf16_shells(transaction: AutoPrecisionTransaction, high_names: list[str]) -> None:
  """S4: replace every selected high-precision layer with a BF16 shell."""

  for name in high_names:
    transaction.replace_with_bf16_shell(name)
  if high_names:
    require_exact_quantized_layers("high", high_names,
                                   [name for name in high_names if transaction.is_bf16_shell(name)])


def _plan_finish_view(payload: Mapping[str, Any], config: QuantizeConfig) -> dict[str, Any]:
  """Derive the S5 inputs from the exact plan instead of trusting report fields.

  The FP4 recipe is recomputed from the plan's own quant types and required to equal the recipe
  the plan records, so S5 can never quantize with a different NVFP4 recipe than the plan (or its
  replay) declares.

  :param payload: Validated ``plan``/``report`` payload adopted from rank 0.
  :param config: Config that generated the plan.
  :returns: Low type, plan-derived high type, exact layer sets, exclude list and FP4 recipe.
  :raises ValueError: When the plan records a different FP4 recipe than the plan implies.
  """

  plan = payload["plan"]
  low_type = plan["low_quant_type"]
  recipe = _plan_fp4_recipe(config, low_type, plan["high_layers"])
  recorded = dict(plan.get("fp4_kwargs") or {})
  if recipe != recorded:
    raise ValueError(f"Auto-precision plan fp4_kwargs {recorded} do not match the FP4 recipe "
                     f"{recipe} derived from the plan quant types and the configured fp4_kwargs; "
                     "the plan was generated with a different NVFP4 recipe, regenerate it.")
  return {
    "low_type": low_type,
    "high_type": _plan_high_type(plan),
    "high_names": sorted(plan["high_layers"]),
    "low_names": sorted(plan["low_layers"]),
    "exclude_layers": list(payload["report"]["exclude_layers"]),
    "fp4_recipe": recipe,
    "uses_nvfp4": bool(recipe),
  }


def _selected_group_count(report: Mapping[str, Any]) -> int:
  """Count the groups the report marks as selected, independent of their layer count."""

  return sum(1 for row in report["groups"] if row.get("selected"))


def _finish_fixed_role(module: nn.Module, config: QuantizeConfig, payload: dict[str, Any],
                       supported_low: list[str]) -> nn.Module:
  """S5: run the fixed-role quantize passes and validate the resulting layer sets."""

  report = payload["report"]
  view = _plan_finish_view(payload, config)
  low_type = view["low_type"]
  high_type = view["high_type"]
  high_names = view["high_names"]
  low_names = view["low_names"]
  groups_to_run: dict[str, list[str]] = {}
  if low_names:
    groups_to_run[low_type] = low_names
  if high_type != "bf16" and high_names:
    groups_to_run[high_type] = high_names
  effective = dataclasses.replace(config,
                                  auto_precision=None,
                                  precision_plan=None,
                                  exclude_layers=view["exclude_layers"],
                                  _auto_precision_has_nvfp4=view["uses_nvfp4"],
                                  fp4_kwargs=view["fp4_recipe"] or None)
  module = execute_groups(module, config, effective, groups_to_run, None, strict=True)
  _validate_fixed_role_invariants(module, supported_low, high_names, high_type)
  logger.info(
    "[auto_precision] policy=fixed_role budget=%.2f selected %d group(s) (%.2f%% params); "
    "high=%s low=%s.", report["budget_ratio"], _selected_group_count(report),
    100.0 * report["selected_params"] / max(report["total_params"], 1), high_type, low_type)
  return module


def _finish_live_calibration(module: nn.Module, config: QuantizeConfig, payload: dict[str, Any],
                             policy: str, supported_low: list[str], low_q: list[str],
                             low_skip: dict[str, str]) -> nn.Module:
  """S5: high precision pass, mixed metadata, final invariants and fused passes.

  Observer and gradient share this terminal stage: both arrive here with their low-precision
  surface already built, so they reuse the same plan-derived high pass, the same mixed metadata and
  the same fused passes. Only the logged policy name differs.

  :param module: Root module in its low-precision surface.
  :param config: Quantization configuration.
  :param payload: Validated plan/report payload adopted from rank 0.
  :param policy: ``observer`` or ``gradient``, used only for the completion log line.
  :param supported_low: Exact candidate set for the low-precision surface.
  :param low_q: Layers the low-precision pass quantized.
  :param low_skip: Layers the low-precision pass skipped, with reasons.
  :returns: The fully quantized module.
  """

  report = payload["report"]
  view = _plan_finish_view(payload, config)
  low_type = view["low_type"]
  high_type = view["high_type"]
  high_names = view["high_names"]
  selected_names = set(high_names)
  if high_type == "bf16":
    high_q: list[str] = []
    high_skip: dict[str, str] = {}
  elif high_names:
    high_q, high_skip = run_group(module, config, high_type, high_names)
    require_exact_quantized_layers("high", high_names, high_q)
  else:
    high_q, high_skip = [], {}
  remaining_low = [name for name in low_q if name not in selected_names]
  if native_family(low_type) == "fp8":
    fp8_layers, fp4_layers = list(remaining_low), []
  else:
    fp8_layers, fp4_layers = [], list(remaining_low)
  high_fp8, high_fp4 = _split_by_family(high_q, high_type) if high_names else ([], [])
  fp8_layers.extend(high_fp8)
  fp4_layers.extend(high_fp4)
  expected_final = ([name for name in supported_low
                     if name not in selected_names] if high_type == "bf16" else supported_low)
  require_exact_quantized_layers("final", expected_final, fp8_layers + fp4_layers)
  fp8_skip: dict[str, str] = {}
  fp4_skip: dict[str, str] = {}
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
  uses_nvfp4 = view["uses_nvfp4"]
  effective = dataclasses.replace(config,
                                  auto_precision=None,
                                  precision_plan=None,
                                  exclude_layers=view["exclude_layers"],
                                  _auto_precision_has_nvfp4=uses_nvfp4,
                                  fp4_kwargs=view["fp4_recipe"] or None)
  set_mixed_metadata(module, effective, fp8_layers, fp8_skip, fp4_layers, fp4_skip)
  apply_fused_passes(module, config)
  logger.info(
    "[auto_precision] policy=%s budget=%.2f selected %d/%d groups "
    "(%.2f%% params); high=%s low=%s.", policy, report["budget_ratio"],
    _selected_group_count(report), len(report["groups"]),
    100.0 * report["selected_params"] / max(report["total_params"], 1), high_type, low_type)
  return module


def _require_observed_samples(low_q: list[str], observed_layers: set[str]) -> None:
  """Every hooked low layer needs a global sample; absence is a hard error, not a zero score."""

  missing = [name for name in low_q if name not in observed_layers]
  if missing:
    raise RuntimeError(
      f"auto_precision observer collected no global samples for {len(missing)} hooked layer(s): "
      f"{missing[:5]}. A missing sample is a hard error, not a zero score.")


def _publish_plan(ctx: DistributedContext,
                  module: nn.Module,
                  config: QuantizeConfig,
                  auto: dict[str, Any],
                  policy: str,
                  surface: _TpSurface,
                  tp_mode: str,
                  metas: dict[str, LayerMeta],
                  supported_low: list[str],
                  low_q: list[str],
                  step_stats: list[dict[str, dict[str, float]]],
                  observed_layers: set[str],
                  ref_names: set[str],
                  fingerprint: str,
                  gradient_result: Any = None) -> dict[str, Any]:
  """S3: rank 0 selects groups, builds the exact plan/report and broadcasts both.

  ``gradient_result`` carries the already aggregated gradient scores and benefits; unlike the
  observer path, gradient planning reduces no ``step_stats``.
  """

  if policy == "fixed_role":

    def _factory() -> dict[str, Any]:
      return _build_fixed_role_payload(module, config, metas, supported_low, auto, surface, tp_mode,
                                       ctx)
  elif policy == "gradient":
    if gradient_result is None:
      raise ValueError("auto_precision gradient planning requires a gradient calibration result.")
    from .auto_precision_gradient import _build_gradient_payload

    result = gradient_result

    def _factory() -> dict[str, Any]:
      return _build_gradient_payload(module,
                                     config,
                                     metas,
                                     supported_low,
                                     result,
                                     auto=auto,
                                     surface=surface,
                                     tp_mode=tp_mode,
                                     ctx=ctx)
  else:

    def _factory() -> dict[str, Any]:
      return _build_observer_payload(module,
                                     config,
                                     metas,
                                     supported_low,
                                     low_q,
                                     step_stats,
                                     ref_names=ref_names,
                                     observed_layers=observed_layers,
                                     auto=auto,
                                     surface=surface,
                                     tp_mode=tp_mode,
                                     ctx=ctx)

  return broadcast_plan(ctx,
                        _factory,
                        stage="S3",
                        validate=_validate_plan_payload,
                        fingerprint_of=_payload_fingerprint,
                        local_fingerprint=fingerprint)


def run_auto_precision(module: nn.Module, config: QuantizeConfig) -> nn.Module:
  """Resolve auto_precision and quantize ``module`` with the resulting plan.

  The pipeline is symmetric across the resolved process group: S0 validates replay, preflight,
  TP/CP surface, metadata and the transaction before any forward, S1 runs the low-precision pass
  and attaches the private observer, S2 runs user calibration, S3 reduces statistics and lets rank
  0 build plus broadcast the exact plan, S4 replaces selected layers with BF16 shells and S5 runs
  the high pass, metadata, invariants and fused passes. The transaction commits only after S5
  succeeded on every rank; any stage failure rolls every rank back.

  ``policy="gradient"`` replaces S1/S2 with the gradient state machine: it runs the three measured
  phases per gradient step itself (the low surface, the BF16 restore and the final low rebuild all
  happen inside that stage), publishes the already aggregated per-group scores, and then reuses the
  same S4/S5 stages as the observer.
  """

  auto = config.get_auto_precision()
  policy = auto["policy"]
  ctx = resolve_context(module)
  transaction: AutoPrecisionTransaction | None = None
  observer: QuantizeObserver | None = None
  gradient_result: Any = None
  low_q: list[str] = []
  low_skip: dict[str, str] = {}
  step_hooks: list[Any] = []
  pending_v2_installers: list[Any] = []
  try:
    surface, pending_v2_installers = run_symmetric(
      ctx, "S0", lambda: _s0_policy_surface(module, config, auto, policy, ctx))
    replay_plan = _replay_plan(module, config, ctx) if policy == "replay" else None
    state = run_symmetric(
      ctx, "S0", lambda: _s0_metadata(module, config, auto, policy, surface, replay_plan, ctx))
    metas: dict[str, LayerMeta] = state["metas"]
    supported_low: list[str] = state["supported_low"]
    tp_mode: str = state["tp_mode"]
    fingerprint = gather_fingerprint(ctx, state["fingerprint"])
    gather_fingerprint(ctx,
                       state["run_fingerprint"],
                       label="candidate metadata and run-config fingerprint")
    transaction = run_symmetric(ctx, "S0", lambda: AutoPrecisionTransaction(module, supported_low))
    if replay_plan is not None:
      from .auto_precision_replay import execute_auto_precision_plan

      module = run_symmetric(ctx, "S5-replay",
                             lambda: execute_auto_precision_plan(module, config, replay_plan))
      transaction.commit()
      return module
    if policy == "observer":
      observer = QuantizeObserver(
        QuantizationObserverConfig(enabled=True,
                                   json_path=None,
                                   max_steps=0,
                                   keep_refs_on_gpu=False))
      try:
        low_q, low_skip, step_stats, step_depth = run_symmetric(
          ctx, "S1", lambda: _stage_low_pass(module, config, policy, observer, supported_low,
                                             transaction, step_hooks))
        run_symmetric(
          ctx, "S2", lambda: _stage_calibrate(module, auto, policy, observer, step_stats,
                                              step_depth, pending_v2_installers))
      finally:
        for handle in step_hooks:
          handle.remove()
        step_hooks.clear()
        _safe_detach_observer(observer, clear_refs=False)
      global_step_stats, observed_layers = _reduce_step_stats(ctx, step_stats)
      run_symmetric(ctx, "S3", lambda: _require_observed_samples(low_q, observed_layers))
    elif policy == "gradient":
      from .auto_precision_gradient import run_gradient_calibration

      calibration_fn = auto.get("calibration_fn")
      calibration_plan = _preflight_calibration_callback(calibration_fn, policy)
      gradient_result = run_symmetric(
        ctx, "S1", lambda:
        run_gradient_calibration(module, config, auto, metas, supported_low, transaction,
                                 calibration_fn, calibration_plan, pending_v2_installers, ctx))
      low_q, low_skip = list(gradient_result.low_q), dict(gradient_result.low_skip)
      observed_layers = set(gradient_result.observed_layers)
      global_step_stats = []
    else:
      low_q, low_skip, step_stats, observed_layers = [], {}, [], set()
      global_step_stats = []
    payload = _publish_plan(ctx,
                            module,
                            config,
                            auto,
                            policy,
                            surface,
                            tp_mode,
                            metas,
                            supported_low,
                            low_q,
                            global_step_stats,
                            observed_layers,
                            set(transaction.refs),
                            fingerprint,
                            gradient_result=gradient_result)
    run_symmetric(ctx, "S3",
                  lambda: _accept_selection(module, payload, metas, surface, config=config))
    high_names = sorted(payload["report"]["high_layers"])
    if policy in ("observer", "gradient"):
      run_symmetric(ctx, "S4", lambda: _replace_with_bf16_shells(transaction, high_names))
      module = run_symmetric(
        ctx, "S5", lambda: _finish_live_calibration(module, config, payload, policy, supported_low,
                                                    low_q, low_skip))
    else:
      module = run_symmetric(ctx, "S5",
                             lambda: _finish_fixed_role(module, config, payload, supported_low))
    transaction.commit()
    return module
  except BaseException as exc:
    if transaction is not None:
      try:
        transaction.rollback()
      except BaseException as rollback_exc:
        logger.exception("[auto_precision] transaction rollback failed.")
        exc.add_note(
          "auto_precision rollback also failed "
          f"({type(rollback_exc).__name__}: {rollback_exc}); the module may be partially "
          "restored.")
    raise
  finally:
    for handle in step_hooks:
      handle.remove()
    step_hooks.clear()
    _safe_detach_observer(observer, clear_refs=True)


__all__ = [
  "RoleGroup",
  "aggregate_group_scores",
  "assert_calibration_allowed",
  "build_role_groups",
  "collect_pending_v2_installers",
  "fixed_role_key",
  "group_benefits",
  "group_scores",
  "preflight_tp_overlap_sessions",
  "run_auto_precision",
  "select_groups",
]
