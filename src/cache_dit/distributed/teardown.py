"""Ordered undo records for legacy tensor-parallel installation on one owner module."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch.nn as nn
from torch.distributed.tensor import DTensor

from .utils import ATTR_SHARD_LISTENERS

SESSION_ATTR = "_cache_dit_parallel_session"

_ACTIVE_TEARDOWN: ContextVar["ParallelTeardown | None"] = ContextVar("_ACTIVE_TEARDOWN",
                                                                     default=None)


class ParallelTeardown:
  """Ordered undo actions recorded while parallelism is installed on one owner module."""

  def __init__(self) -> None:
    self._actions: list[tuple[str, Any]] = []

  def add(self, label: str, action: Any) -> None:
    self._actions.append((label, action))

  def extend(self, other: "ParallelTeardown") -> None:
    self._actions.extend(other._actions)

  def __bool__(self) -> bool:
    return bool(self._actions)

  def run(self) -> None:
    while self._actions:
      _, action = self._actions[-1]
      action()
      self._actions.pop()


class ParallelSession:
  """Marker proving cache-dit itself installed the parallelism torn down on one owner.

  Only :func:`record_parallel_teardown` writes it during cache-dit's own legacy tensor-parallel
  installation. ``remove_parallelism_stats`` therefore never unshards or rewrites the weights of
  a module that merely carries ``_is_parallelized`` (for example a downstream framework that
  manages its own parallelism and only mirrors cache-dit's bookkeeping attributes).
  """

  def __init__(self) -> None:
    self.teardown = ParallelTeardown()


def _session(owner: nn.Module) -> ParallelSession | None:
  session = owner.__dict__.get(SESSION_ATTR)
  return session if isinstance(session, ParallelSession) else None


def has_parallel_session(owner: nn.Module) -> bool:
  """Return whether cache-dit's own installation recorded a session on `owner`.

  :param owner: Root module that may carry ``_cache_dit_parallel_session``.
  :returns: Whether the session marker is present.
  """

  return _session(owner) is not None


def _snapshot_hooks(module: nn.Module) -> dict[int, tuple[frozenset, frozenset, bool]]:
  snapshot = {}
  for submodule in module.modules():
    snapshot[id(submodule)] = (
      frozenset(submodule._forward_pre_hooks),
      frozenset(submodule._forward_hooks),
      bool(submodule.__dict__.get("_distribute_module_applied", False)),
    )
  return snapshot


def _has_dtensor_state(module: nn.Module) -> bool:
  if any(isinstance(param, DTensor) for param in module._parameters.values()):
    return True
  return any(isinstance(buffer, DTensor) for buffer in module._buffers.values())


@contextmanager
def record_legacy_distribution(module: nn.Module) -> Iterator[None]:
  """Record how legacy ``parallelize_module`` distributes `module` so teardown can undo it.

  Only active while a legacy tensor-parallel planner runs inside
  :func:`record_parallel_teardown`; outside that scope the wrapped call is unchanged.

  :param module: Module passed to ``parallelize_module``.
  """

  teardown = _ACTIVE_TEARDOWN.get()
  if teardown is None:
    yield
    return

  before = _snapshot_hooks(module)
  yield

  entries = []
  for submodule in module.modules():
    previous = before.get(id(submodule))
    pre_keys = frozenset(submodule._forward_pre_hooks)
    post_keys = frozenset(submodule._forward_hooks)
    applied = bool(submodule.__dict__.get("_distribute_module_applied", False))
    if previous is None:
      added_pre, added_post, was_applied = pre_keys, post_keys, False
    else:
      previous_pre, previous_post, was_applied = previous
      added_pre = pre_keys - previous_pre
      added_post = post_keys - previous_post
    if not (added_pre or added_post or
            (applied and not was_applied) or _has_dtensor_state(submodule)):
      continue
    entries.append((submodule, added_pre, added_post, was_applied))

  def _undo(entries=entries) -> None:
    for submodule, added_pre, added_post, was_applied in entries:
      for key in added_pre:
        submodule._forward_pre_hooks.pop(key, None)
      for key in added_post:
        submodule._forward_hooks.pop(key, None)
      if not was_applied:
        submodule.__dict__.pop("_distribute_module_applied", None)
      for name, param in list(submodule._parameters.items()):
        if not isinstance(param, DTensor):
          continue
        full = param.detach().full_tensor().contiguous()
        submodule.register_parameter(
          name,
          nn.Parameter(full, requires_grad=param.requires_grad),
        )
      for name, buffer in list(submodule._buffers.items()):
        if isinstance(buffer, DTensor):
          submodule._buffers[name] = buffer.detach().full_tensor().contiguous()

  if entries:
    teardown.add("distribute_module", _undo)


@contextmanager
def record_parallel_teardown(owner: nn.Module) -> Iterator[ParallelTeardown]:
  """Record legacy TP weight-distribution and ``shard_div_attr`` undos for `owner`.

  :param owner: Module tree that receives the legacy tensor-parallel plan.
  :returns: The active teardown record for the duration of the context.
  """

  teardown = ParallelTeardown()

  def _attr_listener(obj: object, attr: str, divisor: int) -> None:
    # `shard_div_attr` invokes its listeners after `setattr(obj, attr, value // divisor)`.
    original = getattr(obj, attr) * divisor

    def _restore(target: object = obj, name: str = attr, value: int = original) -> None:
      setattr(target, name, value)

    teardown.add(f"attr:{attr}", _restore)

  previous = _ACTIVE_TEARDOWN.get()
  _ACTIVE_TEARDOWN.set(teardown)
  ATTR_SHARD_LISTENERS.append(_attr_listener)
  try:
    yield teardown
  finally:
    _ACTIVE_TEARDOWN.set(previous)
    ATTR_SHARD_LISTENERS.remove(_attr_listener)
    session = _session(owner)
    if session is None:
      session = ParallelSession()
      owner.__dict__[SESSION_ATTR] = session
    session.teardown.extend(teardown)


def run_parallel_teardown(owner: nn.Module) -> bool:
  """Run and drop the teardown of the cache-dit session recorded on `owner`, if any.

  :param owner: Root module that may carry ``_cache_dit_parallel_session``.
  :returns: Whether a cache-dit session was recorded and torn down.
  """

  session = _session(owner)
  if session is None:
    return False
  session.teardown.run()
  owner.__dict__.pop(SESSION_ATTR, None)
  return True
