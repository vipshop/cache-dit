"""SM120 TP-Overlap session orchestration and BF16 RowwiseParallel adapter.

Discovers TP-sharded rowwise quantized layers via :class:`TpShardLinearMixin` (without backend
imports) and unquantized BF16 ``RowwiseParallel`` ``nn.Linear`` layers, sharing one group-scoped
PCIe IPC workspace across all eligible layers on the same TP process group.
"""

import types
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.parallel import RowwiseParallel

from ..kernels.overlap import (
  Fp8OverlapSession,
  fp8_overlap_plans,
  open_fp8_overlap_session,
  overlap_bf16_gemm_allreduce,
)
from ..quantization.shard import (
  ShardSpec,
  TpShardLinearMixin,
  slice_rowwise_input,
  spec_from_dtensor,
)
from ..utils import iter_transformer_modules

__all__ = [
  "enable_tp_overlap",
  "release_tp_overlap",
  "tp_overlap_context",
]

_DTENSOR_HOOK_MODULE = "torch.distributed.tensor._api"


@dataclass(frozen=True)
class _OverlapEntry:
  spec: tuple[int, int, str]
  is_active: bool
  bind: Callable[[int | dict[int, int]], Callable[[], None]]


def _tp_hook_partial(hook: object) -> partial | None:
  for cell in getattr(hook, "__closure__", None) or ():
    if isinstance(cell.cell_contents, partial):
      return cell.cell_contents
  return None


def _bf16_rowwise_hooks_supported(layer: torch.nn.Linear) -> bool:
  """Verify PyTorch RowwiseParallel hooks produce a replicated local tensor (not SequenceParallel
  Shard(1) or DTensor output), which is the exact collective semantics overlap replaces."""
  has_output_hook = False
  for hook in layer._forward_hooks.values():
    if getattr(hook, "__module__", "") != _DTENSOR_HOOK_MODULE:
      continue
    fn = _tp_hook_partial(hook)
    if (fn is None or fn.func is not RowwiseParallel._prepare_output_fn
        or fn.args != ((Replicate(), ), True)):
      return False
    has_output_hook = True
  for hook in layer._forward_pre_hooks.values():
    if getattr(hook, "__module__", "") != _DTENSOR_HOOK_MODULE:
      continue
    fn = _tp_hook_partial(hook)
    if (fn is None or fn.func is not RowwiseParallel._prepare_input_fn
        or fn.args[0] not in ((Shard(-1), ), (Replicate(), ))):
      return False
  return has_output_hook


def _bf16_rowwise_linear_forward(self: torch.nn.Linear, x: torch.Tensor) -> torch.Tensor:
  spec: ShardSpec = self._cache_dit_tp_spec
  local_x = slice_rowwise_input(x, spec)
  weight = self._cache_dit_bf16_weight
  rows = local_x.numel() // local_x.shape[-1]
  if rows == 0:
    return local_x.new_empty((*local_x.shape[:-1], weight.shape[0]))
  flat = local_x.reshape(rows, local_x.shape[-1]).contiguous()
  plan = self._cache_dit_bf16_plan
  plan = plan.get(rows) if isinstance(plan, dict) else plan
  if plan is None:
    out = torch.nn.functional.linear(flat, weight, None)
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
  else:
    out = overlap_bf16_gemm_allreduce(flat, weight, plan)
  out = out.view(*local_x.shape[:-1], weight.shape[0])
  bias = self._cache_dit_bf16_bias
  return out if bias is None else out + bias


def _bind_bf16_linear(
  layer: torch.nn.Linear,
  spec: ShardSpec,
  plan: int | dict[int, int],
) -> Callable[[], None]:
  saved_hooks: list[tuple[dict[int, object], int, object]] = []
  for hook_dict in (layer._forward_pre_hooks, layer._forward_hooks):
    tp_ids = [
      hid for hid, hook in hook_dict.items()
      if getattr(hook, "__module__", "") == _DTENSOR_HOOK_MODULE
    ]
    for hid in tp_ids:
      saved_hooks.append((hook_dict, hid, hook_dict.pop(hid)))
  saved_forward = layer.__dict__.get("forward")
  local_w = layer.weight.to_local().detach().contiguous()
  bias = layer.bias
  local_b = (None if bias is None else
             (bias.to_local() if isinstance(bias, DTensor) else bias).detach().contiguous())
  layer._cache_dit_tp_spec = spec
  # Register contiguous local shards as non-persistent buffers so .to()/offload tracks them
  # without entering state_dict(), and delete them in _detach() to release VRAM immediately.
  layer.register_buffer("_cache_dit_bf16_weight", local_w, persistent=False)
  layer.register_buffer("_cache_dit_bf16_bias", local_b, persistent=False)
  layer._cache_dit_bf16_plan = plan
  layer.forward = types.MethodType(_bf16_rowwise_linear_forward, layer)

  def _detach() -> None:
    if saved_forward is None:
      del layer.forward
    else:
      layer.forward = saved_forward
    for hook_dict, hid, hook in saved_hooks:
      hook_dict[hid] = hook
    delattr(layer, "_cache_dit_bf16_weight")
    delattr(layer, "_cache_dit_bf16_bias")
    delattr(layer, "_cache_dit_tp_spec")
    delattr(layer, "_cache_dit_bf16_plan")

  return _detach


def _entry_for_layer(layer: torch.nn.Module) -> tuple[dist.ProcessGroup, _OverlapEntry] | None:
  if isinstance(layer, TpShardLinearMixin):
    ov_spec = layer.tp_overlap_spec()
    if ov_spec is None:
      return None
    return layer._cache_dit_tp_spec.group, _OverlapEntry(
      spec=ov_spec,
      is_active=layer.is_tp_overlap_active(),
      bind=layer.bind_tp_overlap,
    )

  if not isinstance(layer, torch.nn.Linear) or getattr(layer, "_is_inner_quantized", False):
    return None
  weight = layer.weight
  if (not isinstance(weight, DTensor) or not weight.is_cuda or len(weight.placements) != 1
      or not weight.placements[0].is_shard(1) or weight.dtype != torch.bfloat16
      or weight.device_mesh.size() <= 1 or not _bf16_rowwise_hooks_supported(layer)):
    return None
  local_w = weight.to_local()
  # TorchAO tensor subclasses (e.g. Float8Tensor wrapped in DTensor) still report dtype==bfloat16.
  if type(local_w) is not torch.Tensor or local_w.shape[0] % 8 != 0:
    return None
  lin_spec = spec_from_dtensor(weight, layer.in_features, layer.out_features)
  return lin_spec.group, _OverlapEntry(
    spec=(local_w.shape[0], local_w.shape[1], "bf16"),
    is_active=hasattr(layer, "_cache_dit_bf16_plan"),
    bind=partial(_bind_bf16_linear, layer, lin_spec),
  )


def _collect_entries(
  modules: Sequence[torch.nn.Module], ) -> dict[dist.ProcessGroup, list[_OverlapEntry]]:
  seen: set[int] = set()
  groups: dict[dist.ProcessGroup, list[_OverlapEntry]] = {}
  for root in modules:
    for layer in root.modules():
      if id(layer) in seen:
        continue
      seen.add(id(layer))
      matched = _entry_for_layer(layer)
      if matched is not None:
        groups.setdefault(matched[0], []).append(matched[1])
  return groups


def _attached_sessions(transformers: Sequence[torch.nn.Module], ) -> list[Fp8OverlapSession]:
  sessions: dict[int, Fp8OverlapSession] = {}
  for transformer in transformers:
    for session in getattr(transformer, "_cache_dit_tp_overlap_sessions", None) or ():
      sessions[id(session)] = session
  return list(sessions.values())


def _tp_overlap_rebind_roots(module: torch.nn.Module) -> list[torch.nn.Module]:
  roots: dict[int, torch.nn.Module] = {id(module): module}
  for session in _attached_sessions([module]):
    for owner_ref in getattr(session, "_cache_dit_tp_overlap_owners", ()):
      owner = owner_ref()
      if owner is not None:
        roots.setdefault(id(owner), owner)
  return list(roots.values())


def enable_tp_overlap(transformers: Sequence[torch.nn.Module]) -> list[Fp8OverlapSession]:
  """Attach dynamic SM120 GEMM + PCIe AllReduce overlap sessions across TP rowwise layers.

  Supports TP-sharded native FP8, SVDQ W8A8, and unquantized BF16 ``RowwiseParallel`` layers on
  the same TP group sharing one IPC workspace. Repeating the same fully attached call is a no-op.

  :param transformers: Parallelized and optionally quantized transformer modules.
  :returns: Active sessions attached to ``transformers``.
  """
  attached = [
    getattr(transformer, "_cache_dit_tp_overlap_sessions", None) for transformer in transformers
  ]
  if any(attached):
    sessions = _attached_sessions(transformers)
    if any(session._closed for session in sessions):
      raise RuntimeError("TP overlap has stale closed sessions; release them before re-enabling.")
    pending = [transformer for transformer, current in zip(transformers, attached) if not current]
    if not pending:
      return sessions
    return sessions + enable_tp_overlap(pending)

  groups = _collect_entries(transformers)
  if not groups:
    raise ValueError("tp_overlap requires TP rowwise native FP8 (QW8A8ShardLinear), SVDQ W8A8 "
                     "(SVDQW8A8ShardLinear), or BF16 RowwiseParallel layers, but none were found.")
  if any(entry.is_active for entries in groups.values() for entry in entries):
    raise RuntimeError("TP overlap is already active on one or more rowwise layers.")

  sessions: list[Fp8OverlapSession] = []
  try:
    for group, entries in groups.items():
      session = open_fp8_overlap_session(group, [entry.spec for entry in entries])
      sessions.append(session)
      for entry, plan_id in zip(entries, session.bindings):
        session.add_detach(entry.bind(plan_id))
  except BaseException:
    for session in sessions:
      session.close()
    raise

  for session in sessions:
    session._cache_dit_tp_overlap_owners = [
      weakref.ref(transformer) for transformer in transformers
    ]
  for transformer in transformers:
    transformer._cache_dit_tp_overlap_sessions = list(sessions)
  return sessions


def release_tp_overlap(pipe_or_module: object) -> None:
  """Close and detach any persistent TP overlap sessions on ``pipe_or_module``.

  :param pipe_or_module: Pipeline, ``BlockAdapter``, transformer module, or ``None``.
  """
  if pipe_or_module is None:
    return
  modules = [
    item for _, candidate in iter_transformer_modules(pipe_or_module)
    for item in (candidate if isinstance(candidate, (list, tuple)) else (candidate, ))
  ]
  sessions: dict[int, Fp8OverlapSession] = {}
  for module in modules:
    attached = getattr(module, "_cache_dit_tp_overlap_sessions", None)
    if not attached:
      continue
    delattr(module, "_cache_dit_tp_overlap_sessions")
    for session in attached:
      sessions[id(session)] = session
  for session in sessions.values():
    for owner_ref in getattr(session, "_cache_dit_tp_overlap_owners", ()):
      owner = owner_ref()
      if owner is None:
        continue
      attached = getattr(owner, "_cache_dit_tp_overlap_sessions", None)
      if not attached:
        continue
      remaining = [item for item in attached if item is not session]
      if remaining:
        owner._cache_dit_tp_overlap_sessions = remaining
      else:
        delattr(owner, "_cache_dit_tp_overlap_sessions")
    session.close()


@contextmanager
def tp_overlap_context(
  model: torch.nn.Module,
  group: dist.ProcessGroup | None = None,
  row_sizes: Sequence[int] | None = None,
) -> Iterator[torch.nn.Module]:
  """Prepare static SM120 TP-Overlap plans for explicit flattened M values on one TP group.

  Every rank enters before compilation/capture and exits after its last graph replay. Unprepared
  row counts fall back to the layer's normal whole-GEMM + NCCL path. Supports TP-sharded native
  FP8, SVDQ W8A8, and BF16 ``RowwiseParallel`` layers.

  :param model: TP-sharded module containing eligible rowwise layers.
  :param group: Optional TP process group; inferred from the model's rowwise layers when omitted.
  :param row_sizes: Flattened token row counts ``M`` to prepare overlap plans for.
  :returns: Context manager yielding ``model`` with static overlap plans attached.
  """
  if not row_sizes:
    raise ValueError("row_sizes is required for tp_overlap_context.")

  rows = tuple(dict.fromkeys(row_sizes))
  groups = _collect_entries([model])
  if not groups:
    raise ValueError("No eligible TP rowwise layers found for tp_overlap_context.")

  if group is None and len(groups) > 1:
    raise ValueError(
      "Model has eligible rowwise layers on multiple TP groups; pass group explicitly.")
  active_group = next(iter(groups)) if group is None else group
  entries = groups.get(active_group)
  if not entries:
    raise ValueError("No eligible rowwise layers match the provided TP process group; "
                     "pass the model's TP group or omit group to infer it.")

  if any(entry.is_active for entry in entries):
    raise RuntimeError("Nested tp_overlap_context on the same layers is not supported.")

  entry_rows = [(entry,
                 tuple(
                   dict.fromkeys((m + 127) // 128 * 128 if entry.spec[2] == "svdq_w8a8" else m
                                 for m in rows))) for entry in entries]
  requests = [((m, entry.spec[0], entry.spec[1]), entry.spec[2], None)
              for entry, planned_rows in entry_rows for m in planned_rows]
  with fp8_overlap_plans(active_group, requests) as keys:
    detaches: list[Callable[[], None]] = []
    try:
      plan_ids = iter(keys)
      for entry, planned_rows in entry_rows:
        detaches.append(entry.bind({m: next(plan_ids) for m in planned_rows}))
      yield model
    finally:
      for detach in detaches:
        detach()
