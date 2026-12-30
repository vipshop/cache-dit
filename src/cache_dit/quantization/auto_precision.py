"""Lightweight automatic mixed-precision planning and quantization (v1).

Role groups (QKV, SwiGLU/GEGLU MLP, fused MLP pairs) are allocated the high precision type under a
parameter budget, either from QuantizeObserver group-level error statistics or from a calibration-
free late-block role ordering.
"""

import inspect
import math
import re
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..logger import init_logger
from .config import QuantizeConfig
from .observers import QuantizationObserverConfig, QuantizeObserver
from .precision_plan import (
  LayerMeta,
  apply_fused_passes,
  collect_auto_meta,
  execute_groups,
  native_family,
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


def _call_with_supported_kwargs(callback: Any, **kwargs) -> Any:
  try:
    signature = inspect.signature(callback)
  except (TypeError, ValueError):
    return callback(**kwargs)
  if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
         for parameter in signature.parameters.values()):
    return callback(**kwargs)
  accepted = {name: value for name, value in kwargs.items() if name in signature.parameters}
  return callback(**accepted)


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


def group_scores(groups: list[RoleGroup], stats: dict[str, dict[str, float]]) -> dict[str, float]:
  """Compute ``sqrt(sum(sse) / sum(sref))`` per role group."""

  scores: dict[str, float] = {}
  missing: list[str] = []
  for group in groups:
    sse = 0.0
    sref = 0.0
    observed = False
    for name in group.layer_names:
      entry = stats.get(name)
      if entry is None:
        continue
      observed = True
      sse += entry["sse"]
      sref += entry["sref"]
    if observed and sref > 0.0:
      scores[group.name] = math.sqrt(sse / sref)
    else:
      scores[group.name] = 0.0
      missing.append(group.name)
  if missing:
    logger.warning(
      "[auto_precision] %d role group(s) had no observer samples and receive "
      "score 0: %s.", len(missing), missing[:5])
  return scores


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


def select_groups(groups: list[RoleGroup],
                  budget_ratio: float,
                  score_by_group: dict[str, float] | None = None,
                  policy: str = "observer",
                  *,
                  eligible_groups: list[RoleGroup] | None = None,
                  budget_scope: str = "eligible") -> tuple[list[RoleGroup], int, int]:
  """Greedy first-fit selection with independently explicit candidates and budget base."""
  if budget_scope not in ("eligible", "total"):
    raise ValueError(f"Unknown auto_precision budget_scope {budget_scope!r}.")
  candidates = groups if eligible_groups is None else eligible_groups
  budget_groups = candidates if budget_scope == "eligible" else groups
  total_params = sum(group.num_params for group in budget_groups)
  budget = budget_ratio * total_params
  if policy == "fixed_role":
    ordered = sorted(candidates, key=fixed_role_key)
  else:
    scores = score_by_group or {}
    ordered = sorted(candidates, key=lambda g: (-scores.get(g.name, 0.0), g.name))
  selected: list[RoleGroup] = []
  used = 0
  for group in ordered:
    if used + group.num_params <= budget + 1e-9:
      selected.append(group)
      used += group.num_params
  return selected, int(budget), int(used)


def _module_device(module: nn.Module) -> torch.device:
  for parameter in module.parameters():
    if not parameter.is_meta:
      return parameter.device
  for buffer in module.buffers():
    if buffer is not None and not buffer.is_meta:
      return buffer.device
  return torch.device("cpu")


def _replace_with_bf16_shell(module: nn.Module, name: str,
                             refs: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
                             device: torch.device) -> None:
  parent_path, _, child_name = name.rpartition(".")
  parent = module.get_submodule(parent_path) if parent_path else module
  ref_w, ref_b = refs[name]
  linear = nn.Linear(ref_w.shape[1],
                     ref_w.shape[0],
                     bias=ref_b is not None,
                     device=device,
                     dtype=torch.bfloat16)
  with torch.no_grad():
    linear.weight.copy_(ref_w.to(device))
    if ref_b is not None:
      linear.bias.copy_(ref_b.to(device))
  setattr(parent, child_name, linear)


def _group_payload(groups: list[RoleGroup], scores: dict[str, float] | None,
                   selected_names: set[str]) -> list[dict[str, Any]]:
  payload = []
  for group in groups:
    payload.append({
      "name": group.name,
      "role": group.role,
      "layer_names": list(group.layer_names),
      "num_params": group.num_params,
      "score": None if scores is None else scores.get(group.name, 0.0),
      "selected": group.name in selected_names,
    })
  return payload


def _dedupe_layers(layers: list[str]) -> list[str]:
  seen: set[str] = set()
  result = []
  for name in layers:
    if name not in seen:
      seen.add(name)
      result.append(name)
  return result


def _split_by_family(layers: list[str], quant_type: str) -> tuple[list[str], list[str]]:
  if native_family(quant_type) == "fp8":
    return list(layers), []
  return [], list(layers)


def run_auto_precision(module: nn.Module, config: QuantizeConfig) -> nn.Module:
  """Resolve auto_precision and quantize ``module`` with the resulting plan."""

  auto = config.get_auto_precision()
  low_type = config.quant_type
  policy = auto["policy"]
  if policy == "replay":
    raise NotImplementedError("auto_precision exact-plan replay execution is not implemented yet; "
                              "the current release only validates replay configuration.")
  high_type = auto["high_quant_type"]
  budget_ratio = auto["budget_ratio"]
  from .shard import has_tp_sharded_weights

  if has_tp_sharded_weights(module):
    raise NotImplementedError("auto_precision v1 supports single-GPU unsharded modules only.")
  if getattr(
      module, "_cache_dit_tp_runtime",
      None) is not None or torch.distributed.is_available() and torch.distributed.is_initialized():
    raise NotImplementedError("auto_precision v1 supports single-GPU unsharded modules only.")
  if auto["calibration_fn"] is None and policy == "observer":
    raise ValueError("auto_precision policy='observer' requires calibration_fn.")
  metas = collect_auto_meta(module, config, low_type, high_type)
  if not metas:
    raise ValueError("auto_precision did not find any quantizable linear layer. Check "
                     "repeated_blocks/exclude_layers.")
  supported_low = [name for name, meta in metas.items() if meta.low_reason is None]
  if not supported_low:
    details = "; ".join(f"{name}: {meta.low_reason}" for name, meta in list(metas.items())[:5])
    raise ValueError(f"auto_precision found no layer supported by {low_type!r}. First skip "
                     f"reasons: {details}")

  if policy == "fixed_role":
    groups = build_role_groups(module, metas, set(supported_low))
    if not groups:
      raise ValueError("auto_precision found no eligible role group.")
    eligible_groups = [
      group for group in groups
      if high_type == "bf16" or all(metas[name].high_reason is None for name in group.layer_names)
    ]
    ineligible = [group.name for group in groups if group not in eligible_groups]
    if ineligible:
      logger.warning(
        "[auto_precision] %d group(s) ineligible for %s and excluded from the high "
        "budget: %s.", len(ineligible), high_type, ineligible[:5])
    selected, budget_params, selected_params = select_groups(eligible_groups,
                                                             budget_ratio,
                                                             policy="fixed_role")
    high_names = sorted(name for group in selected for name in group.layer_names)
    high_set = set(high_names)
    total_params = sum(group.num_params for group in groups)
    low_names = [name for name in supported_low if name not in high_set]
    if high_type == "bf16":
      exclude_layers = _dedupe_layers(list(config.exclude_layers or []) + high_names)
      precision_plan = None
      groups_to_run = {low_type: low_names} if low_names else {}
    else:
      exclude_layers = list(config.exclude_layers or [])
      precision_plan = {name: high_type for name in high_names} if high_names else None
      groups_to_run = {}
      if low_names:
        groups_to_run[low_type] = low_names
      if high_names:
        if high_type in groups_to_run:
          groups_to_run[high_type] = list(groups_to_run[high_type]) + high_names
        else:
          groups_to_run[high_type] = high_names
    import dataclasses

    effective = dataclasses.replace(config,
                                    auto_precision=None,
                                    precision_plan=precision_plan,
                                    exclude_layers=exclude_layers)
    auto_result = {
      "policy": policy,
      "low_quant_type": low_type,
      "high_quant_type": high_type,
      "budget_ratio": budget_ratio,
      "total_params": total_params,
      "budget_params": budget_params,
      "selected_params": selected_params,
      "precision_plan": dict(precision_plan or {}),
      "exclude_layers": list(exclude_layers),
      "groups": _group_payload(groups, None, {group.name
                                              for group in selected}),
    }
    logger.info(
      "[auto_precision] policy=fixed_role budget=%.2f selected %d/%d groups "
      "(%.2f%% params); high=%s low=%s.", budget_ratio, len(selected), len(groups),
      100.0 * selected_params / max(total_params, 1), high_type, low_type)
    module = execute_groups(module, config, effective, groups_to_run, auto_result)
    return module

  observer = QuantizeObserver(
    QuantizationObserverConfig(enabled=True, json_path=None, max_steps=0, keep_refs_on_gpu=False))
  refs = observer.capture_references(module, layer_names=set(metas))
  if not refs:
    raise RuntimeError("auto_precision found no BF16 linear references for calibration.")
  low_q, low_skip = run_group(module, config, low_type, supported_low)
  low_fp8, low_fp4 = _split_by_family(low_q, low_type)
  if not low_q:
    set_mixed_metadata(module, config, low_fp8, low_skip, low_fp4, {})
    raise RuntimeError("auto_precision low-precision quantization produced no layers.")
  quantized_map = {name: module.get_submodule(name) for name in low_q}
  attach_refs = {name: refs[name] for name in low_q if name in refs}
  observer.attach(module, attach_refs, quantized_linears=quantized_map)
  try:
    _call_with_supported_kwargs(auto["calibration_fn"], module=module, model=module)
    if not observer.has_samples():
      raise RuntimeError(
        "auto_precision calibration_fn did not run any observed quantized layer; no observer "
        "samples were collected.")
    stats = observer.error_stats()
  except Exception:
    observer.detach(clear_refs=True)
    set_mixed_metadata(module, config, low_fp8, low_skip, low_fp4, {})
    raise
  observer.detach(clear_refs=False)
  low_set = set(low_q)
  groups = build_role_groups(module, metas, low_set)
  eligible_groups = []
  for group in groups:
    reasons: list[str] = []
    for name in group.layer_names:
      if name not in refs:
        reasons.append("missing bf16 reference")
      elif high_type != "bf16" and metas[name].high_reason is not None:
        reasons.append(str(metas[name].high_reason))
    if reasons:
      logger.warning("[auto_precision] group %s ineligible for high precision: %s", group.name,
                     reasons[0])
      continue
    eligible_groups.append(group)
  scores = group_scores(groups, stats)
  selected, budget_params, selected_params = select_groups(eligible_groups,
                                                           budget_ratio,
                                                           scores,
                                                           policy="observer")
  selected_names = {name for group in selected for name in group.layer_names}
  high_names = sorted(selected_names)
  total_params = sum(group.num_params for group in groups)
  try:
    device = _module_device(module)
    for name in high_names:
      _replace_with_bf16_shell(module, name, refs, device)
    refs.clear()
    if high_type == "bf16":
      exclude_layers = _dedupe_layers(list(config.exclude_layers or []) + high_names)
      precision_plan = None
      high_q: list[str] = []
      high_skip: dict[str, str] = {}
    else:
      exclude_layers = list(config.exclude_layers or [])
      precision_plan = {name: high_type for name in high_names} if high_names else None
      if high_names:
        high_q, high_skip = run_group(module, config, high_type, high_names)
      else:
        high_q, high_skip = [], {}
  finally:
    observer.detach(clear_refs=True)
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
  import dataclasses

  effective = dataclasses.replace(config,
                                  auto_precision=None,
                                  precision_plan=precision_plan,
                                  exclude_layers=exclude_layers)
  set_mixed_metadata(module, effective, fp8_layers, fp8_skip, fp4_layers, fp4_skip)
  auto_result = {
    "policy": policy,
    "low_quant_type": low_type,
    "high_quant_type": high_type,
    "budget_ratio": budget_ratio,
    "total_params": total_params,
    "budget_params": budget_params,
    "selected_params": selected_params,
    "precision_plan": dict(precision_plan or {}),
    "exclude_layers": list(exclude_layers),
    "groups": _group_payload(groups, scores, {group.name
                                              for group in selected}),
  }
  module._auto_precision_result = auto_result
  apply_fused_passes(module, config)
  logger.info(
    "[auto_precision] policy=observer budget=%.2f selected %d/%d groups "
    "(%.2f%% params); high=%s low=%s.", budget_ratio, len(selected), len(groups),
    100.0 * selected_params / max(total_params, 1), high_type, low_type)
  return module


__all__ = [
  "RoleGroup",
  "build_role_groups",
  "fixed_role_key",
  "group_scores",
  "run_auto_precision",
  "select_groups",
]
