"""SM120 TP-Overlap session orchestration over pure-local ``TensorParallelLinear`` layers.

Discovers eligible ``ColumnParallelLinear`` (AG) and ``RowParallelLinear`` (AR / RS) layers
without importing quantization backends or DTensor, merging all eligible AR/RS/AG layers on the
same TP process group into one shared PCIe IPC workspace and session.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

from ..kernels.gc_tp import (
  _TP8_CE_MODES,
  GcTpSession,
  gc_tp_plans,
  open_gc_tp_session,
)
from ..platforms import current_platform
from ..utils import iter_transformer_modules
from .config import validate_tp_compatibility
from .context_parallel.hooks import unwrap_module
from .tensor_parallel.layers import (
  ColumnParallelLinear,
  RowParallelLinear,
  TensorParallelLinear,
  local_chunk_bounds,
)

__all__ = [
  "enable_tp_overlap",
  "release_tp_overlap",
  "tp_overlap_context",
]


@dataclass(frozen=True)
class _OverlapEntry:
  spec: tuple[int, int, str, str]
  is_active: bool
  bind: Callable[[int | dict[int, int]], Callable[[], None]]
  name: str = ""


def _layer_collective(layer: TensorParallelLinear) -> str | None:
  if layer.runtime.tp_size <= 1:
    return None
  if isinstance(layer, RowParallelLinear) and layer.layout.output_layout == "replicate":
    return "all_reduce"
  # TODO(tp-sp): extend ReduceScatter/AllGather overlap discovery beyond TP2.
  if (isinstance(layer, RowParallelLinear) and layer.layout.output_layout == "shard_seq"
      and layer.runtime.tp_size == 2):
    return "reduce_scatter"
  if (isinstance(layer, ColumnParallelLinear) and layer.runtime.tp_size == 2
      and layer.layout.input_layout == "shard_seq" and layer.layout.output_layout == "shard_last"):
    return "all_gather"
  return None


def _bf16_col_n_aligned(layer: TensorParallelLinear) -> bool:
  """Return whether every rank's sharded BF16 colwise output width is 8-aligned.

  :param layer: Column-parallel layer whose output width is sharded across ranks.
  :returns: ``True`` when every rank's local width is a multiple of 8. Layers whose spec does not
    record ``full_out_features`` are rejected, because a rank-local check can disagree with the
    peer and desync the group negotiation.
  """

  # Uneven colwise widths (e.g. full_out=4865 -> 2433 on rank 0 vs 2432 on rank 1) would pass the
  # local alignment check on only a subset of ranks and diverge during group negotiation.
  full_out = layer.shard_spec.full_out_features
  if full_out <= 0:
    return False
  blocks = layer.shard_spec.packed_blocks
  unit, rem = divmod(full_out, sum(blocks))
  if rem != 0:
    return False
  tp_size = layer.runtime.tp_size
  return all(
    sum(local_chunk_bounds(block * unit, tp_size, rank)[1] for block in blocks) % 8 == 0
    for rank in range(tp_size))


def _svdq_overlap_unsupported(inner: torch.nn.Module, name: str) -> str | None:
  """Return the fail-closed message for an SVDQ layer without an overlap spec.

  :param inner: Local module inside a ``TensorParallelLinear`` wrapper.
  :param name: Qualified layer name used in the error message.
  :returns: The error message for a packed or otherwise unsupported SVDQ layer, else ``None``.
  """

  from ..quantization.svdquant.linear import SVDQW4A4Linear
  from ..quantization.svdquant.linear import SVDQW4A8Linear
  from ..quantization.svdquant.linear import SVDQW6A6Linear
  from ..quantization.svdquant.linear import SVDQW8A8Linear
  from ..quantization.svdquant.linear import SVDQWNA4Linear

  if isinstance(inner,
                (SVDQW4A4Linear, SVDQW4A8Linear, SVDQW6A6Linear, SVDQWNA4Linear, SVDQW8A8Linear)):
    return (f"tp_overlap does not support SVDQ layer {name or '<root>'!r} "
            f"({type(inner).__name__}); SVDQ W4A4/W4A8/W6A6/W1-W3 and unsupported W8A8 "
            "geometries have no overlap spec. Run the model with tp_overlap=False.")
  return None


def _entry_for_layer(
  layer: torch.nn.Module,
  name: str = "",
) -> tuple[dist.ProcessGroup, _OverlapEntry] | None:
  if not isinstance(layer, TensorParallelLinear):
    return None
  collective = _layer_collective(layer)
  if collective is None:
    # A colwise layer whose input is not sequence-sharded issues no collective at all, so there
    # is nothing to overlap and skipping it leaves the numerics unchanged. Layers that do have a
    # collective and no overlap spec still fail closed through `_svdq_overlap_unsupported` below.
    return None
  inner = layer.linear
  spec_fn = getattr(inner, "tp_overlap_spec", None)
  if callable(spec_fn):
    ov_spec = spec_fn(collective)
    if ov_spec is None:
      svdq_message = _svdq_overlap_unsupported(inner, name)
      if svdq_message is not None:
        raise ValueError(svdq_message)
      return None
    if layer.runtime.tp_size == 8 and ov_spec.mode not in _TP8_CE_MODES:
      return None
    return (
      layer.runtime.tp_group,
      _OverlapEntry(
        spec=(ov_spec.n_pad, ov_spec.k_pad, ov_spec.mode, ov_spec.collective),
        is_active=layer.is_overlap_active(),
        bind=layer.bind_overlap_comm,
        name=name,
      ),
    )
  svdq_message = _svdq_overlap_unsupported(inner, name)
  if svdq_message is not None:
    raise ValueError(svdq_message)
  # TODO(tp-sp): add tp_overlap_spec support for TorchAO and MXFP4 TP layers.
  if (isinstance(inner, torch.nn.Linear) and inner.weight.dtype == torch.bfloat16
      and type(inner.weight.data) is torch.Tensor):
    n_local, k_local = inner.weight.shape
    aligned = (n_local % 8 == 0 and _bf16_col_n_aligned(layer) and k_local % 8 == 0
               if collective == "all_gather" else n_local % 8 == 0)
    if aligned:
      return layer.runtime.tp_group, _OverlapEntry(
        spec=(n_local, k_local, "bf16", collective),
        is_active=layer.is_overlap_active(),
        bind=layer.bind_overlap_comm,
        name=name,
      )
  return None


def _pending_few_shot_error(modules: Sequence[torch.nn.Module]) -> str | None:
  """Return the pending few_shot overlap incompatibility message, if any.

  :param modules: Root modules to inspect for pending few-shot SVDQ quantization.
  :returns: Error string when pending few-shot is incompatible, else ``None``.
  """
  for root in modules:
    if getattr(root, "_svdq_pending_quantization", False):
      # TODO(tp-sp): remove runtime pending guard only if overlap can bind without bypassing hooks.
      try:
        validate_tp_compatibility(tp_overlap=True, svdq_few_shot=True)
      except ValueError as exc:
        return str(exc)
  return None


def _device_error_for_layers(modules: Sequence[torch.nn.Module]) -> str | None:
  """Return an error message if any TP layer's local weight is not resident on CUDA.

  :param modules: Root modules to inspect for ``TensorParallelLinear`` residency.
  :returns: Error string for non-CUDA local weights, else ``None``.
  """
  seen: set[int] = set()
  for root in modules:
    for layer in root.modules():
      if not isinstance(layer, TensorParallelLinear) or id(layer) in seen:
        continue
      seen.add(id(layer))
      inner = layer.linear
      weight = getattr(inner, "qweight", None)
      if not isinstance(weight, torch.Tensor):
        weight = getattr(inner, "weight", None)
      if isinstance(weight, torch.Tensor) and not weight.is_cuda:
        return ("tp_overlap requires TP layer weights on CUDA before enabling overlap; "
                f"found local weight on {weight.device}. Move modules to CUDA before enabling "
                "tp_overlap.")
  return None


def _collect_entries(
  modules: Sequence[torch.nn.Module], ) -> dict[dist.ProcessGroup, list[_OverlapEntry]]:
  # TODO(tp-sp): add non-CUDA (e.g. Ascend NPU) or multi-arch fallback for tp_overlap.
  if current_platform.device_type != "cuda":
    raise RuntimeError("tp_overlap=True requires CUDA SM120 GPUs, got "
                       f"device_type={current_platform.device_type!r}.")
  pending_err = _pending_few_shot_error(modules)
  if pending_err is not None and not dist.is_initialized():
    raise ValueError(pending_err)
  from dataclasses import replace

  seen: set[int] = set()
  groups: dict[dist.ProcessGroup, list[_OverlapEntry]] = {}
  for root_index, root in enumerate(modules):
    for module_name, layer in root.named_modules():
      if id(layer) in seen:
        continue
      seen.add(id(layer))
      layer_name = module_name if root_index == 0 else f"{root_index}:{module_name}"
      matched = _entry_for_layer(layer, layer_name)
      if matched is not None:
        groups.setdefault(matched[0],
                          []).append(replace(matched[1], name=f"{root_index}:{module_name}"))
  for entries in groups.values():
    entries.sort(key=lambda entry: entry.name)
  return groups


def _attached_sessions(transformers: Sequence[torch.nn.Module]) -> list[GcTpSession]:
  """Return every distinct session currently attached to ``transformers``.

  :param transformers: Transformer modules to inspect, including wrappers around them.
  :returns: Deduplicated active sessions.
  """

  sessions: dict[int, GcTpSession] = {}
  for transformer in transformers:
    for owner in (transformer, unwrap_module(transformer)):
      for session in getattr(owner, "_cache_dit_tp_overlap_sessions", None) or ():
        sessions[id(session)] = session
  return list(sessions.values())


def _tp_group_of(modules: Sequence[torch.nn.Module]) -> dist.ProcessGroup | None:
  """Return the TP process group of ``modules`` even when no layer is eligible for overlap.

  :param modules: Transformer modules to inspect.
  :returns: The TP group of the first TP runtime or sharded layer, or ``None`` when absent.
  """

  for root in modules:
    runtime = getattr(unwrap_module(root), "_cache_dit_tp_runtime", None)
    group = getattr(runtime, "tp_group", None)
    if group is not None:
      return group
    for layer in root.modules():
      if isinstance(layer, TensorParallelLinear):
        return layer.runtime.tp_group
  return None


def _raise_no_eligible_layers(
  modules: Sequence[torch.nn.Module],
  message: str,
  group: dist.ProcessGroup | None = None,
) -> None:
  """Fail on every TP rank when any rank discovered no eligible overlap layer.

  :param modules: Modules that were scanned for eligible layers.
  :param message: Error raised when no TP group is available to negotiate with.
  :param group: Optional TP group; resolved from ``modules`` when omitted.
  """

  if group is None and dist.is_initialized():
    group = _tp_group_of(modules)
  if group is not None:
    # Ranks that did discover layers enter the session handshake, so negotiate through the same
    # first all_gather_object instead of raising locally and leaving the peer blocked.
    with gc_tp_plans(group, []):
      pass
  raise ValueError(message)


def _tp_overlap_rebind_roots(module: torch.nn.Module) -> list[torch.nn.Module]:
  """Return every module that has to re-enable TP overlap after quantization replaced layers.

  :param module: Module passed to :func:`cache_dit.quantization.quantize`.
  :returns: ``module`` plus every live session owner still attached to it.
  """

  roots: dict[int, torch.nn.Module] = {id(module): module}
  for session in _attached_sessions([module]):
    for owner_ref in getattr(session, "_cache_dit_tp_overlap_owners", ()):
      owner = owner_ref()
      if owner is not None:
        roots.setdefault(id(owner), owner)
  return list(roots.values())


def enable_tp_overlap(transformers: Sequence[torch.nn.Module]) -> list[GcTpSession]:
  """Attach dynamic SM120 GEMM + PCIe AR/RS/AG overlap sessions across eligible TP layers.

  Merges all eligible native FP8, native NVFP4 (AllReduce on TP2/TP8), SVDQ W8A8, and BF16
  ``RowParallelLinear`` / ``ColumnParallelLinear`` layers on the same TP process group into one
  shared IPC workspace. TP8 sessions support AllReduce overlap only.
  Repeating the same fully attached call is a no-op.

  :param transformers: Parallelized and optionally quantized transformer modules.
  :returns: Active sessions attached to ``transformers``.
  """
  attached = [
    getattr(transformer, "_cache_dit_tp_overlap_sessions", None) for transformer in transformers
  ]
  existing = list({id(session): session
                   for current in attached
                   for session in (current or ())}.values())
  if any(session._closed for session in existing):
    raise RuntimeError("TP overlap has stale closed sessions; release them before re-enabling.")
  if existing:
    pending = [transformer for transformer, current in zip(transformers, attached) if not current]
    return existing + enable_tp_overlap(pending) if pending else existing

  groups = _collect_entries(transformers)
  distributed = dist.is_initialized()
  pending_err = _pending_few_shot_error(transformers) if distributed else None
  device_err = _device_error_for_layers(transformers)
  active_err = ("TP overlap is already active on one or more layers." if any(
    entry.is_active for entries in groups.values() for entry in entries) else None)
  local_error = (pending_err or device_err or active_err) if distributed else None

  if not distributed:
    if not groups:
      _raise_no_eligible_layers(
        transformers,
        "tp_overlap requires TP native FP8 (including float8_weight_only), native NVFP4 "
        "(W4A4 and nvfp4_weight_only, AllReduce), SVDQ W8A8, or BF16 "
        "TensorParallelLinear layers, but none were found.")
    if active_err is not None:
      raise RuntimeError(active_err)
    if device_err is not None:
      raise ValueError(device_err)

  sessions: list[GcTpSession] = []
  try:
    if not groups:
      _raise_no_eligible_layers(
        transformers, local_error
        or "tp_overlap requires TP native FP8 (including float8_weight_only), native NVFP4 "
        "(W4A4 and nvfp4_weight_only, AllReduce), SVDQ W8A8, or BF16 TensorParallelLinear "
        "layers, but none were found.")
    for group, entries in groups.items():
      specs = [entry.spec for entry in entries]
      if local_error is not None:
        session = open_gc_tp_session(group, specs, extra_error=local_error)
      else:
        session = open_gc_tp_session(group, specs)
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
  sessions: dict[int, GcTpSession] = {}
  for module in modules:
    owner = (module
             if "_cache_dit_tp_overlap_sessions" in module.__dict__ else unwrap_module(module))
    attached = owner.__dict__.get("_cache_dit_tp_overlap_sessions")
    if not attached:
      continue
    delattr(owner, "_cache_dit_tp_overlap_sessions")
    for session in attached:
      sessions[id(session)] = session
  for session in sessions.values():
    for owner_ref in getattr(session, "_cache_dit_tp_overlap_owners", ()):
      owner = owner_ref()
      if owner is None:
        continue
      owner = (owner
               if "_cache_dit_tp_overlap_sessions" in owner.__dict__ else unwrap_module(owner))
      attached = owner.__dict__.get("_cache_dit_tp_overlap_sessions")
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
  """Prepare static SM120 TP-Overlap plans for explicit row counts on one TP group.

  Every rank enters before compilation/capture and exits after its last graph replay. Unprepared
  row counts fall back to the layer's normal whole-GEMM + collective path.

  :param model: TP-sharded module containing eligible ``TensorParallelLinear`` layers.
  :param group: Optional TP process group; inferred from the model's layers when omitted.
  :param row_sizes: Flattened token row counts ``M`` (or per-batch global sequence lengths for SP).
  :returns: Context manager yielding ``model`` with static overlap plans attached.
  """
  if not row_sizes:
    raise ValueError("row_sizes is required for tp_overlap_context.")

  rows = tuple(dict.fromkeys(row_sizes))
  groups = _collect_entries([model])
  if not groups:
    _raise_no_eligible_layers([model],
                              "No eligible TP layers found for tp_overlap_context.",
                              group=group)

  if group is None and len(groups) > 1:
    raise ValueError("Model has eligible layers on multiple TP groups; pass group explicitly.")
  active_group = next(iter(groups)) if group is None else group
  entries = groups.get(active_group)
  if not entries:
    _raise_no_eligible_layers([model], "No eligible layers match the provided TP process group; "
                              "pass the model's TP group or omit group to infer it.",
                              group=active_group)

  pending_err = _pending_few_shot_error([model]) if dist.is_initialized() else None
  device_err = _device_error_for_layers([model])
  local_error = pending_err or device_err
  if local_error is not None and not dist.is_initialized():
    raise ValueError(local_error)

  if any(entry.is_active for entry in entries):
    raise RuntimeError("Nested tp_overlap_context on the same layers is not supported.")

  entry_rows = [(entry,
                 tuple(
                   dict.fromkeys(
                     (m + 127) // 128 * 128 if entry.spec[2:] == ("svdq_w8a8", "all_reduce") else m
                     for m in rows))) for entry in entries]
  requests = [((m, entry.spec[0], entry.spec[1]), entry.spec[2], None, entry.spec[3])
              for entry, planned_rows in entry_rows for m in planned_rows]
  if local_error is not None:
    plans_ctx = gc_tp_plans(active_group, requests, extra_error=local_error)
  else:
    plans_ctx = gc_tp_plans(active_group, requests)
  with plans_ctx as keys:
    detaches: list[Callable[[], None]] = []
    try:
      plan_ids = iter(keys)
      for entry, planned_rows in entry_rows:
        by_planned = {m: next(plan_ids) for m in planned_rows}
        if entry.spec[2:] == ("svdq_w8a8", "all_reduce"):
          by_planned.update({m: by_planned[(m + 127) // 128 * 128] for m in rows})
        detaches.append(entry.bind(by_planned))
      yield model
    finally:
      for detach in detaches:
        detach()
