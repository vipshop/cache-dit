"""Publish effective auto stack Fn/Bn budget from `enable_cache` to probing (internal).

Mirrors `parallel_request.py`'s ContextVar pattern: `enable_cache` resolves the final
`cache_config` before `AutoBlockAdapter` construction, and `AutoBlockAdapter.__post_init__`
snapshots the published budget onto the instance so a deferred probe on first inference still
sees the budget from `enable_cache`. When the budget is unknown (an adapter probed before
`enable_cache`) or `params_modifiers` override `Fn`/`Bn` per context, no selection-time budget
filter is applied; per-stack validation runs after context merging before v2 installation.
"""

import contextlib
import contextvars
from typing import Iterator, Optional, Tuple

_AUTO_STACK_BUDGET: contextvars.ContextVar = contextvars.ContextVar("cache_dit_auto_stack_budget",
                                                                    default=None)


def _flatten_modifiers(modifiers):
  """Yield individual modifiers from arbitrarily nested lists/tuples or a single modifier.

  :param modifiers: `None`, a single `ParamsModifier`, or nested list/tuple of them.
  :returns: Iterator over non-list modifiers.
  """
  if modifiers is None:
    return
  if isinstance(modifiers, (list, tuple)):
    for item in modifiers:
      yield from _flatten_modifiers(item)
  else:
    yield modifiers


def auto_stack_budget_of(cache_config, params_modifiers) -> Optional[Tuple[int, int]]:
  """Resolve the selection-time `(Fn, Bn)` budget for auto stack selection.

  :param cache_config: Effective `cache_config` passed to `enable_cache`, or `None`.
  :param params_modifiers: Optional `ParamsModifier` or nested list of them. When any modifier
    overrides `Fn_compute_blocks` or `Bn_compute_blocks`, returns `None` because modifiers map
    to contexts by index and different stacks may legitimately receive different `Fn`.
  :returns: `(Fn, Bn)` budget tuple, or `None` when selection-time pre-filtering is disabled.
  """
  if cache_config is None:
    return None
  fn = getattr(cache_config, "Fn_compute_blocks", None)
  bn = getattr(cache_config, "Bn_compute_blocks", None)
  if fn is None or bn is None:
    return None
  for modifier in _flatten_modifiers(params_modifiers):
    kwargs = getattr(modifier, "_context_kwargs", None)
    if not isinstance(kwargs, dict):
      continue
    mc = kwargs.get("cache_config")
    if mc is None:
      continue
    if (getattr(mc, "Fn_compute_blocks", None) is not None
        or getattr(mc, "Bn_compute_blocks", None) is not None):
      return None
  return fn, bn


def auto_stack_budget() -> Optional[Tuple[int, int]]:
  """Return the currently published auto stack budget, or `None`.

  :returns: `(Fn, Bn)` budget tuple or `None`.
  """
  return _AUTO_STACK_BUDGET.get()


@contextlib.contextmanager
def auto_stack_budget_scope(budget: Optional[Tuple[int, int]]) -> Iterator[None]:
  """Publish `budget` to `AutoBlockAdapter` construction within the `with` block.

  :param budget: `(Fn, Bn)` tuple to publish, or `None` to clear.
  :returns: None.
  """
  token = _AUTO_STACK_BUDGET.set(budget)
  try:
    yield
  finally:
    _AUTO_STACK_BUDGET.reset(token)
