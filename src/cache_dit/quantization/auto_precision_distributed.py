"""Symmetric distributed protocol for ``auto_precision`` planning and replay.

Every collective the auto-precision planner performs runs through the helpers in this module so a
local failure on one rank cannot leave the other ranks waiting inside a later collective. The only
distributed gate is ``torch.distributed.is_available() and torch.distributed.is_initialized()``: an
initialized world-size-1 group is valid and skips every collective.

Group resolution itself runs inside a symmetric bootstrap on the default world group
(:func:`resolve_context`), so a rank with a malformed ``runtime.tp_group`` fails together with the
other ranks instead of raising before the first collective. Callers stay responsible for invoking
:func:`resolve_context` / :func:`run_symmetric` on every rank of the process group.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch
import torch.distributed as dist

from ..logger import init_logger

logger = init_logger(__name__)


class SymmetricStageError(RuntimeError):
  """Raised on every rank when any rank failed the same symmetric stage."""


@dataclass(frozen=True)
class DistributedContext:
  """Resolved collective-group view for one auto-precision run.

  :param initialized: Whether a process group is initialized.
  :param group: Process group used for every collective; ``None`` means the default world group.
  :param group_name: Group name used for identity comparisons and reports.
  :param members: Global ranks participating in ``group``.
  :param rank: Rank inside ``group``.
  :param world_size: Number of ranks in ``group``.
  :param world_size_all: Number of ranks in the default world group.
  :param backend: ``group`` backend name, or ``None`` when distributed is not initialized.
  :param native_tp: Whether ``group`` was resolved from native ``TensorParallelLinear`` wrappers.
  :param global_rank: Rank inside the default world group, used to disambiguate errors.
  """

  initialized: bool
  group: Any
  group_name: str
  members: tuple[int, ...]
  rank: int
  world_size: int
  world_size_all: int
  backend: str | None
  native_tp: bool
  global_rank: int

  @property
  def reduces(self) -> bool:
    """:returns: Whether cross-rank statistics reduction is meaningful."""

    return self.world_size > 1


def group_members(group: Any) -> tuple[int, ...]:
  """Return the global ranks of ``group``; ``None`` means the default world group."""

  return tuple(int(rank) for rank in dist.get_process_group_ranks(group))


def _group_identity(group: Any) -> tuple[str, tuple[int, ...]]:
  """Return process-group identity metadata instead of Python object identity."""

  members = group_members(group)
  name = getattr(group, "group_name", None) or f"group-{list(members)}"
  return str(name), members


def _native_tp_group(module: Any) -> tuple[Any, tuple[str, ...]]:
  """Collect ``runtime.tp_group`` from every native TP wrapper and require one shared group."""

  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  identities: dict[tuple[str, tuple[int, ...]], Any] = {}
  wrappers: list[str] = []
  for name, sub in module.named_modules():
    if not isinstance(sub, TensorParallelLinear):
      continue
    runtime = getattr(sub, "runtime", None)
    group = getattr(runtime, "tp_group", None)
    if group is None:
      raise ValueError(f"native TP wrapper {(name or '<root>')!r} has no runtime.tp_group; "
                       "auto_precision cannot resolve the reduction group.")
    identity = _group_identity(group)
    identities.setdefault(identity, group)
    wrappers.append(name or "<root>")
  if len(identities) > 1:
    raise ValueError(
      "auto_precision native TP wrappers reference different process groups "
      f"{[list(identity) for identity in identities]}; every wrapper must share one TP group.")
  if not identities:
    return None, tuple(wrappers)
  return next(iter(identities.values())), tuple(wrappers)


def _world_context(world_members: tuple[int, ...]) -> DistributedContext:
  """Return the default world group view used for the symmetric bootstrap."""

  rank = int(dist.get_rank())
  return DistributedContext(initialized=True,
                            group=None,
                            group_name="world",
                            members=world_members,
                            rank=rank,
                            world_size=int(dist.get_world_size()),
                            world_size_all=len(world_members),
                            backend=str(dist.get_backend()),
                            native_tp=False,
                            global_rank=rank)


def _local_group_resolution(module: Any) -> dict[str, Any]:
  """Validate the local TP surface and describe the group to use without any collective."""

  group, wrappers = _native_tp_group(module)
  world_members = group_members(None)
  if group is None:
    return {
      "group": None,
      "group_name": "world",
      "members": list(world_members),
      "rank": int(dist.get_rank()),
      "world_size": len(world_members),
      "backend": str(dist.get_backend()),
      "native_tp": False,
    }
  group_name, members = _group_identity(group)
  outside = sorted(set(members) - set(world_members))
  if outside:
    raise ValueError(
      f"native TP wrappers {list(wrappers)} reference process-group ranks {outside} that are not "
      f"part of the default world group {list(world_members)}.")
  return {
    "group": group,
    "group_name": group_name,
    "members": list(members),
    "rank": int(dist.get_rank(group)),
    "world_size": int(dist.get_world_size(group)),
    "backend": str(dist.get_backend(group)),
    "native_tp": True,
  }


def _group_partition_problems(gathered: list[Any], world_members: tuple[int, ...]) -> list[str]:
  """Return readable problems with the per-rank resolved group partition.

  Every rank reports whether it resolved a native TP group (``native_tp``) together with that
  group's name and members. A native TP group spanning the whole world group is still a native TP
  resolution and is never rewritten into a world-group one: the rank would run its stages on
  communicator A while a peer staying on the world group runs them on communicator B, and both
  would wait for each other until the process-group timeout. The only accepted shapes are "every
  rank stays on the world group" and a complete, disjoint partition of the world ranks into native
  TP groups whose members all report the same ``(group_name, members)`` pair.

  :param gathered: One entry per world rank with ``rank``, ``native_tp``, ``group_name`` and
    ``members``.
  :param world_members: Global ranks of the default world group.
  :returns: Human readable problem descriptions; empty when the partition is valid.
  """

  world_ranks = set(world_members)
  native = [entry for entry in gathered if entry.get("native_tp")]
  world_only = sorted(int(entry["rank"]) for entry in gathered if not entry.get("native_tp"))
  if world_only and native:
    native_ranks = sorted(int(entry["rank"]) for entry in native)
    return [
      f"ranks {native_ranks} resolve a native TP subgroup while ranks {world_only} stay on the "
      "world group; every world rank must resolve the same planning topology"
    ]
  if not native:
    return []
  incomplete = sorted(
    int(entry["rank"]) for entry in native
    if entry.get("members") is None or entry.get("group_name") is None)
  if incomplete:
    return [f"ranks {incomplete} report a native TP group without a group name and member list"]
  problems: list[str] = []
  groups: dict[tuple[int, ...], list[Any]] = {}
  for entry in native:
    groups.setdefault(tuple(sorted(int(item) for item in entry["members"])), []).append(entry)
  covered: set[int] = set()
  for members, entries in sorted(groups.items()):
    names = sorted({str(entry["group_name"]) for entry in entries})
    reporters = sorted(int(entry["rank"]) for entry in entries)
    if len(names) > 1:
      problems.append(f"group ranks {list(members)} report different group names {names}")
    if not set(members) <= world_ranks:
      problems.append(f"group ranks {list(members)} are not all inside the world group "
                      f"{sorted(world_ranks)}")
    if reporters != sorted(members):
      problems.append(f"ranks {reporters} report group members {list(members)}; only the members "
                      "of a group may report it and every member must report it")
    overlap = sorted(covered & set(members))
    if overlap:
      problems.append(f"ranks {overlap} resolve more than one planning group")
    covered |= set(members)
  if covered != world_ranks:
    missing = sorted(world_ranks - covered)
    problems.append(f"the resolved planning groups cover ranks {sorted(covered)}, leaving "
                    f"{missing} out of the world group {sorted(world_ranks)}")
  return problems


def _validate_group_partition(world: DistributedContext, description: dict[str, Any]) -> None:
  """Compare every rank's resolved group across the world group before any stage uses one.

  The bootstrap only transports failures. A rank that resolves a different topology than its peers
  would otherwise run its stages on the wrong group and hang until the process-group timeout, so
  every rank gathers the resolved identities and validates the same partition locally. A native TP
  group that equals the world group stays native in the exchange: folding it into the world group
  would accept a world where one rank plans on the TP group and its peer plans on the world group.

  :param world: World-group context used for the exchange.
  :param description: This rank's resolved group description.
  :raises SymmetricStageError: When the resolved groups do not form one valid world partition.
  """

  if world.world_size <= 1:
    # An initialized world-size-1 group skips every collective; there is no peer to compare with.
    return
  local = {
    "rank": world.global_rank,
    "native_tp": bool(description["native_tp"]),
    "group_name": description["group_name"] if description["native_tp"] else None,
    "members": list(description["members"]) if description["native_tp"] else None,
  }
  gathered: list[Any] = [None] * world.world_size
  dist.all_gather_object(gathered, local, group=world.group)
  problems = _group_partition_problems(gathered, world.members)
  if problems:
    raise _stage_error("S0-bootstrap", [{
      "rank": None,
      "type": "GroupResolutionMismatch",
      "message": "; ".join(problems),
    }])


def resolve_context(module: Any) -> DistributedContext:
  """Resolve the collective group shared by every rank running ``module``.

  Group resolution and validation run inside a symmetric bootstrap on the default world group, so
  one rank with a malformed ``runtime.tp_group`` cannot raise locally while the others walk into a
  collective that will never complete. Every rank that initialized the process group must call
  this function (or :func:`run_auto_precision`) symmetrically. The bootstrap also gathers every
  rank's resolved group and validates one consistent partition of the world ranks, so rank-local
  topology drift fails on all ranks instead of waiting for a process-group timeout. After the
  bootstrap every stage uses the resolved group, which may be a native TP subgroup of the world
  group; a warning is logged whenever that subgroup is smaller than the world group, because every
  world rank still has to take part in the bootstrap.

  :param module: Root module about to be planned or replayed.
  :returns: The resolved context; uninitialized distributed runs stay purely local.
  :raises SymmetricStageError: When any rank cannot resolve its group or the resolved groups do not
    form one valid partition of the world group.
  """

  if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
    return DistributedContext(initialized=False,
                              group=None,
                              group_name="world",
                              members=(0, ),
                              rank=0,
                              world_size=1,
                              world_size_all=1,
                              backend=None,
                              native_tp=False,
                              global_rank=0)
  world = _world_context(group_members(None))
  description = run_symmetric(world, "S0-bootstrap", lambda: _local_group_resolution(module))
  _validate_group_partition(world, description)
  if description["group"] is None:
    return world
  context = DistributedContext(initialized=True,
                               group=description["group"],
                               group_name=description["group_name"],
                               members=tuple(description["members"]),
                               rank=int(description["rank"]),
                               world_size=int(description["world_size"]),
                               world_size_all=world.world_size_all,
                               backend=description["backend"],
                               native_tp=bool(description["native_tp"]),
                               global_rank=world.global_rank)
  if context.world_size < context.world_size_all:
    logger.warning(
      "[auto_precision] the S0-bootstrap runs on the world group of %d rank(s) while the "
      "planning group %r only holds %d rank(s) (%s); every world rank must call the planner "
      "symmetrically, otherwise the ranks left out of %r wait in the bootstrap until the "
      "process-group timeout. Initialize the process group with an explicit short "
      "init_process_group(timeout=...) when only a subgroup plans.", context.world_size_all,
      context.group_name, context.world_size, list(context.members), context.group_name)
  return context


def _object_device(ctx: DistributedContext) -> torch.device | None:
  """Return the broadcast device: NCCL needs the current CUDA device, Gloo takes none."""

  if ctx.backend == "nccl":
    return torch.device("cuda", torch.cuda.current_device())
  return None


def _stage_error(stage: str,
                 failures: list[Mapping[str, Any]],
                 *,
                 suffix: str = "") -> SymmetricStageError:
  parts = []
  for failure in failures:
    rank = failure.get("rank")
    global_rank = failure.get("global_rank")
    if rank is None:
      prefix = ""
    elif global_rank is None or int(global_rank) == int(rank):
      prefix = f"rank {rank}: "
    else:
      prefix = f"rank {rank} (global rank {global_rank}): "
    parts.append(f"{prefix}{failure['type']}: {failure['message']}")
  details = "; ".join(parts)
  return SymmetricStageError(f"auto_precision stage {stage} failed symmetrically "
                             f"({details}){suffix}.")


def run_symmetric(ctx: DistributedContext, stage: str, fn: Callable[[], Any]) -> Any:
  """Run ``fn`` locally on every rank and raise the same failure everywhere.

  ``fn`` must not perform collectives: a collective inside ``fn`` could be skipped by the failing
  rank and would deadlock the survivors. Collectives live in the sibling helpers of this module,
  which every rank reaches only after the previous stage succeeded.

  :param ctx: Resolved distributed context.
  :param stage: Stage label reported in the symmetric error and in rank logs.
  :param fn: Zero-argument callable executed locally on every rank.
  :returns: The local ``fn`` return value.
  :raises SymmetricStageError: When any rank failed; every rank raises the same error.
  """

  if ctx.world_size <= 1:
    return fn()
  local_error: BaseException | None = None
  result = None
  try:
    result = fn()
  except BaseException as exc:
    local_error = exc
  status = None
  if local_error is not None:
    status = {
      "rank": ctx.rank,
      "global_rank": ctx.global_rank,
      "stage": stage,
      "type": type(local_error).__name__,
      "message": str(local_error),
    }
    logger.error("[auto_precision] stage %s failed on rank %d (global rank %d): %s: %s", stage,
                 ctx.rank, ctx.global_rank,
                 type(local_error).__name__, local_error)
  statuses: list[Any] = [None] * ctx.world_size
  dist.all_gather_object(statuses, status, group=ctx.group)
  failures = [entry for entry in statuses if entry is not None]
  if failures:
    error = _stage_error(stage, failures)
    if local_error is not None:
      raise error from local_error
    raise error
  logger.info("[auto_precision] stage %s ok on rank %d (global rank %d)", stage, ctx.rank,
              ctx.global_rank)
  return result


def gather_fingerprint(ctx: DistributedContext,
                       local: str,
                       *,
                       stage: str = "S0",
                       label: str = "candidate metadata fingerprint") -> str:
  """Gather every rank's canonical metadata fingerprint and require byte equality.

  :param ctx: Resolved distributed context.
  :param local: Locally computed fingerprint.
  :param stage: Stage label reported in the symmetric error.
  :param label: Human-readable fingerprint label.
  :returns: ``local`` once every rank reported the same value.
  :raises SymmetricStageError: When the ranks disagree.
  """

  if ctx.world_size <= 1:
    return local
  gathered: list[Any] = [None] * ctx.world_size
  dist.all_gather_object(gathered, local, group=ctx.group)
  if all(item == local for item in gathered):
    return local
  abbreviated = [item if not isinstance(item, str) else item[:16] for item in gathered]
  raise _stage_error(stage, [{
    "rank": None,
    "type": "FingerprintMismatch",
    "message": f"{label} differs across ranks: {abbreviated}",
  }])


def _json_clone(value: Any, label: str) -> Any:
  try:
    return json.loads(json.dumps(value, allow_nan=False))
  except (TypeError, ValueError) as exc:
    raise ValueError(f"{label} must be JSON-safe: {exc}") from exc


def broadcast_plan(
  ctx: DistributedContext,
  factory: Callable[[], Any],
  *,
  stage: str,
  validate: Callable[[Any], None] | None = None,
  fingerprint_of: Callable[[Any], Any] | None = None,
  local_fingerprint: str | None = None,
) -> Any:
  """Build the exact plan on rank 0, JSON-validate it and broadcast it to every rank.

  Rank 0 alone runs ``factory``; its failure is transported in the broadcast envelope, so no rank
  waits for a payload that will never arrive. Every rank then validates the received object and
  compares the locally recomputed candidate fingerprint.

  :param ctx: Resolved distributed context.
  :param factory: Zero-argument callable invoked on rank 0 only.
  :param stage: Stage label reported in the symmetric error.
  :param validate: Optional callable applied to the received payload on every rank.
  :param fingerprint_of: Optional accessor returning the payload's candidate fingerprint.
  :param local_fingerprint: Locally recomputed candidate fingerprint to compare against.
  :returns: The JSON round-tripped payload, byte-identical on every rank.
  :raises SymmetricStageError: When rank 0 failed or any rank rejected the payload.
  """

  if ctx.world_size <= 1:
    payload = _json_clone(factory(), "Auto-precision planning payload")
    _validate_payload(payload, validate, fingerprint_of, local_fingerprint)
    return payload
  envelope: dict[str, Any] = {"ok": False, "rank": 0, "stage": stage, "type": "", "message": ""}
  if ctx.rank == 0:
    try:
      envelope = {"ok": True, "payload": _json_clone(factory(), "Auto-precision planning payload")}
    except BaseException as exc:
      logger.error("[auto_precision] stage %s planning failed on rank 0: %s: %s", stage,
                   type(exc).__name__, exc)
      envelope = {
        "ok": False,
        "rank": 0,
        "stage": stage,
        "type": type(exc).__name__,
        "message": str(exc),
      }
  holder: list[Any] = [envelope if ctx.rank == 0 else None]
  dist.broadcast_object_list(holder, group_src=0, group=ctx.group, device=_object_device(ctx))
  received = holder[0]
  if not isinstance(received, Mapping) or "ok" not in received:
    raise SymmetricStageError(f"auto_precision stage {stage} broadcast returned an invalid "
                              f"envelope {type(received).__name__}.")
  if not received["ok"]:
    raise _stage_error(stage, [received], suffix="; no rank adopted a plan")
  payload = received["payload"]

  def _check() -> Any:
    _validate_payload(payload, validate, fingerprint_of, local_fingerprint)
    return payload

  return run_symmetric(ctx, f"{stage}-validate", _check)


def _validate_payload(payload: Any, validate: Callable[[Any], None] | None,
                      fingerprint_of: Callable[[Any], Any] | None,
                      local_fingerprint: str | None) -> None:
  if validate is not None:
    validate(payload)
  if fingerprint_of is None or local_fingerprint is None:
    return
  remote = fingerprint_of(payload)
  if remote != local_fingerprint:
    raise ValueError(f"Broadcast candidate fingerprint {remote!r} does not match the locally "
                     f"recomputed fingerprint {local_fingerprint!r}.")


def _require_finite(name: str, entry: Mapping[str, Any]) -> None:
  for key in ("sse", "sref"):
    value = float(entry[key])
    if not math.isfinite(value):
      raise ValueError(f"auto_precision statistics for {name!r}.{key} are not finite: {value!r}.")


def reduce_error_stats(ctx: DistributedContext,
                       local: Mapping[str, Mapping[str, float]],
                       *,
                       stage: str = "S3") -> tuple[dict[str, dict[str, float]], set[str]]:
  """Reduce raw observer statistics into one rank-ordered global accumulator.

  Layer keys come from the union of every rank; ``sse`` and ``sref`` are summed in rank order with
  :func:`math.fsum`. Plan-selection floats never travel through tensor ``all_reduce``.

  :param ctx: Resolved distributed context.
  :param local: Local ``layer -> {"sse", "sref"}`` accumulator.
  :param stage: Stage label reported in the symmetric error.
  :returns: ``(global_stats, observed_layers)`` with the global observed-layer union.
  :raises ValueError: When a statistic is not finite.
  """

  if ctx.world_size <= 1:
    reduced = {
      name: {
        "sse": float(entry["sse"]),
        "sref": float(entry["sref"])
      }
      for name, entry in local.items()
    }
    for name, entry in reduced.items():
      _require_finite(name, entry)
    return reduced, {name for name, entry in reduced.items() if entry["sref"] > 0.0}
  gathered: list[Any] = [None] * ctx.world_size
  dist.all_gather_object(gathered, dict(local), group=ctx.group)
  names: set[str] = set()
  for stats in gathered:
    names.update(stats)
  reduced: dict[str, dict[str, float]] = {}
  for name in sorted(names):
    entries = [stats[name] for stats in gathered if name in stats]
    for entry in entries:
      _require_finite(name, entry)
    reduced[name] = {
      "sse": math.fsum(float(entry["sse"]) for entry in entries),
      "sref": math.fsum(float(entry["sref"]) for entry in entries),
    }
  observed = {name for name, entry in reduced.items() if entry["sref"] > 0.0}
  return reduced, observed


def context_report(ctx: DistributedContext, *, parallel_mode: str, tp_mode: str, statistics: str,
                   reduction: str, cp_size: int) -> dict[str, Any]:
  """Describe the distributed topology used for one auto-precision result.

  :param ctx: Resolved distributed context.
  :param parallel_mode: ``unsharded``, ``tp``, ``context_parallel`` or ``tp_context_parallel``.
  :param tp_mode: ``unsharded``, ``native``, ``legacy_dtensor`` or ``replicated``.
  :param statistics: ``local`` or ``global_rank_order_fsum``.
  :param reduction: ``none`` or ``rank_order_fsum``.
  :param cp_size: Context-parallel degree detected on the module.
  :returns: JSON-safe provenance dictionary.
  """

  return {
    "world_size": int(ctx.world_size_all),
    "group_size": int(ctx.world_size),
    "group_name": ctx.group_name,
    "group_members": list(ctx.members),
    "selection_rank": 0,
    "statistics": statistics,
    "reduction": reduction,
    "tp_mode": tp_mode,
    "parallel_mode": parallel_mode,
    "cp_size": int(cp_size),
  }


__all__ = [
  "DistributedContext",
  "SymmetricStageError",
  "broadcast_plan",
  "context_report",
  "gather_fingerprint",
  "group_members",
  "reduce_error_stats",
  "resolve_context",
  "run_symmetric",
]
