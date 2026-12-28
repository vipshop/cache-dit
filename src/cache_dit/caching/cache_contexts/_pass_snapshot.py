"""Transactional pass snapshots for cache context state (internal).

Only Python containers, scalars and tensor references are copied: no tensor is ever cloned.
This relies on `CachedContext.buffers` and the calibrator implementations rebinding tensor
attributes rather than mutating stored tensors in place. SoftCache is excluded from pass
atomicity because its jump path rewrites scheduler sigmas in place; physical cumulative
scheduling counters on `BlockCoordinator` (`total_*`) and warn-once flags are also not rolled
back. When snapshotting itself fails (e.g. an exotic `__slots__` custom calibrator), it returns
`None` with a single warning and runs the pass without rollback (baseline behavior) rather than
breaking forward.
"""

from collections import defaultdict, deque
from typing import Any, Callable, Optional, Tuple

import torch

from ...logger import init_logger
from .cache_context import CachedContext
from .cache_manager import ContextNotExistError

logger = init_logger(__name__)

_SCALAR_FIELDS = (
  "executed_steps",
  "transformer_executed_steps",
  "accumulated_executed_steps",
  "accumulated_transformer_executed_steps",
  "accumulated_cached_steps",
  "cfg_accumulated_cached_steps",
  "accumulated_residual_diff",
  "cfg_accumulated_residual_diff",
  "continuous_cached_steps",
  "cfg_continuous_cached_steps",
  "_bn_value_stored",
  "_bn_value_stored_cfg",
)
_LIST_FIELDS = ("cached_steps", "cfg_cached_steps")
_DICT_FIELDS = ("residual_diffs", "cfg_residual_diffs", "buffers")
_CALIBRATOR_ATTRS = ("calibrator", "encoder_calibrator", "cfg_calibrator", "cfg_encoder_calibrator")

_WARNED_SNAPSHOT_FAILURE = False


def _shallow_container(value: Any, _seen: Optional[set] = None) -> Any:
  """Copy nested containers on the current path while keeping leaf objects by reference.

  :param value: Container or leaf object to copy shallowly.
  :param _seen: Container ids on the active recursion path (cycle guard).
  :returns: A container copy preserving `defaultdict` factories and `deque` maxlens, or `value`.
  """
  if _seen is None:
    _seen = set()
  if isinstance(value, (dict, list, deque, tuple, set, frozenset)):
    if id(value) in _seen:
      return value
    _seen.add(id(value))
    try:
      if isinstance(value, defaultdict):
        out = value.copy()
        for key, item in list(out.items()):
          out[key] = _shallow_container(item, _seen)
        return out
      if isinstance(value, dict):
        return {key: _shallow_container(item, _seen) for key, item in value.items()}
      if isinstance(value, list):
        return [_shallow_container(item, _seen) for item in value]
      if isinstance(value, deque):
        return deque((_shallow_container(item, _seen) for item in value), maxlen=value.maxlen)
      if isinstance(value, tuple):
        return tuple(_shallow_container(item, _seen) for item in value)
      return type(value)(value)
    finally:
      _seen.discard(id(value))
  return value


def _snapshot_calibrator(calibrator) -> Tuple[Any, dict, Optional[dict]]:
  attrs = {
    key: _shallow_container(val)
    for key, val in getattr(calibrator, "__dict__", {}).items() if key != "states"
  }
  states_map = getattr(calibrator, "states", None)
  states = None
  if isinstance(states_map, dict):
    states = {
      name: (state, {
        key: _shallow_container(val)
        for key, val in getattr(state, "__dict__", {}).items()
      })
      for name, state in states_map.items()
    }
  return calibrator, attrs, states


def _restore_calibrator(entry: Tuple[Any, dict, Optional[dict]]) -> None:
  calibrator, attrs, states = entry
  cal_dict = getattr(calibrator, "__dict__", None)
  if cal_dict is not None:
    cal_dict.clear()
    cal_dict.update({key: _shallow_container(val) for key, val in attrs.items()})
  if states is not None:
    for state, state_attrs in states.values():
      state_dict = getattr(state, "__dict__", None)
      if state_dict is not None:
        state_dict.clear()
        state_dict.update({key: _shallow_container(val) for key, val in state_attrs.items()})
    calibrator.states = {name: state for name, (state, _) in states.items()}


@torch.compiler.disable
def snapshot_pass_state(context: CachedContext) -> Optional[Tuple[dict, list]]:
  """Capture a pass-start snapshot of context state without copying tensors.

  :param context: Cache context about to run one pass.
  :returns: Opaque `(fields, calibrators)` payload for `restore_pass_state`, or `None` when
    SoftCache is enabled or snapshotting fails (non-transactional fallback).
  """
  global _WARNED_SNAPSHOT_FAILURE
  if getattr(context.cache_config, "enable_softcache", False):
    return None
  try:
    fields = {name: getattr(context, name) for name in _SCALAR_FIELDS}
    for name in _LIST_FIELDS + _DICT_FIELDS:
      fields[name] = _shallow_container(getattr(context, name))
    calibrators = [(attr, _snapshot_calibrator(calibrator)) for attr in _CALIBRATOR_ATTRS
                   for calibrator in [getattr(context, attr, None)] if calibrator is not None]
    return fields, calibrators
  except Exception as exc:  # noqa: BLE001 - snapshot failure must degrade, not break forward
    if not _WARNED_SNAPSHOT_FAILURE:
      _WARNED_SNAPSHOT_FAILURE = True
      logger.warning(f"cache pass snapshot failed; running without pass rollback: {exc!r}")
    return None


@torch.compiler.disable
def restore_pass_state(context: CachedContext, snap: Optional[Tuple[dict, list]]) -> None:
  """Restore context fields and calibrator state captured by `snapshot_pass_state`.

  :param context: Cache context to restore in place.
  :param snap: The `(fields, calibrators)` part of a snapshot token, or `None` for a no-op.
  :returns: None.
  """
  if snap is None:
    return
  fields, calibrators = snap
  for name in _SCALAR_FIELDS:
    setattr(context, name, fields[name])
  for name in _LIST_FIELDS:
    target = getattr(context, name)
    target.clear()
    target.extend(fields[name])
  for name in _DICT_FIELDS:
    target = getattr(context, name)
    target.clear()
    target.update(_shallow_container(fields[name]))
  for attr, entry in calibrators:
    _restore_calibrator(entry)


def rollback_token_quietly(
    token: Optional[Tuple[CachedContext, Optional[Tuple[dict, list]]]]) -> None:
  """Roll back a snapshot token without ever masking an in-flight exception.

  :param token: `(context, snap)` token, or `None` when no snapshot was taken.
  :returns: None.
  """
  if token is None:
    return
  context, snap = token
  if snap is None:
    return
  try:
    restore_pass_state(context, snap)
  except Exception:  # noqa: BLE001 - rollback failure must not hide the pass failure
    logger.warning("cache pass rollback failed after a pass error", exc_info=True)


@torch.compiler.disable
def run_v1_forward_with_snapshot(context_manager, cache_context, impl: Callable, *args,
                                 **kwargs) -> Any:
  """Run a v1 `CachedBlocks` forward with pass-level rollback on exception.

  `impl` is the original forward implementation; calling `set_context` here and inside `impl`
  is idempotent for all supported refresh policies (and `set_context` re-resolves `CachedContext`
  instances to the currently registered context so a refreshed context is not detached).
  Note `_current_step_refreshed` after `impl` reflects `impl`'s own `set_context` call.

  :param context_manager: Manager owning `cache_context`.
  :param cache_context: Context instance or logical name used by the `CachedBlocks` group.
  :param impl: Original `_cached_forward_impl` bound method.
  :returns: The return value of `impl`.
  """
  token = None
  try:
    context_manager.set_context(cache_context)
  except ContextNotExistError:
    token = None
  else:
    context = context_manager.get_context()
    if context is not None:
      snap = snapshot_pass_state(context)
      token = (context, snap)
  try:
    return impl(*args, **kwargs)
  except BaseException:
    rollback_token_quietly(token)
    raise
