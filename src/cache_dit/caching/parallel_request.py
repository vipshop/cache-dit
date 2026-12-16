"""Tell an adapter factory which parallel axes `enable_cache` was asked to apply.

A registered adapter decides its cache v2 contract when it is built, which happens before
`enable_cache` applies parallelism. A model whose CP planner installs its split/gather through a
normalization pass therefore has to know up front whether CP is coming: the pass has to be part of
the surface the cache selects, otherwise the CP planner finds no normalization record and falls
back to the legacy PatchFunctor path.

Reading an environment variable for this would make the natural command line depend on a
process-level switch. The requested axes are published here instead, so `--parallel-config
'ulysses=2' --cache-config 'DBCache,mode=v2'` resolves the normalized surface on its own.
"""

import contextvars
from contextlib import contextmanager
from typing import FrozenSet, Optional

_requested_parallel_axes: contextvars.ContextVar[Optional[FrozenSet[str]]] = contextvars.ContextVar(
  "cache_dit_requested_parallel_axes", default=None)


def requested_parallel_axes() -> Optional[FrozenSet[str]]:
  """Parallel axes the in-flight `enable_cache` call was asked to apply.

  :returns: Axis names (`cp_ulysses`, `cp_ring`, `tp`), or None outside `enable_cache`.
  """

  return _requested_parallel_axes.get()


def set_requested_parallel_axes(axes: Optional[FrozenSet[str]]):
  """Publish the axes of the current `enable_cache` call.

  :param axes: Axis names, or None to clear.
  :returns: The token that restores the previous value.
  """

  return _requested_parallel_axes.set(axes)


def reset_requested_parallel_axes(token) -> None:
  """Restore the axes published before this call.

  :param token: Token returned by :func:`set_requested_parallel_axes`.
  """

  _requested_parallel_axes.reset(token)


@contextmanager
def publish_requested_parallel_axes(axes: Optional[FrozenSet[str]]):
  """Publish axes for the duration of a scope that resolves a registered adapter.

  :param axes: Axis names, or None to clear.
  :returns: A context manager restoring the previous publication on exit.
  """

  token = set_requested_parallel_axes(axes)
  try:
    yield
  finally:
    reset_requested_parallel_axes(token)


def axes_of(parallelism_config) -> FrozenSet[str]:
  """Axis names a `ParallelismConfig` asks for.

  :param parallelism_config: Config passed to `enable_cache`, or None.
  :returns: Axis names with a degree above one.
  """

  if parallelism_config is None:
    return frozenset()
  axes = set()
  if int(getattr(parallelism_config, "ulysses_size", 1) or 1) > 1:
    axes.add("cp_ulysses")
  if int(getattr(parallelism_config, "ring_size", 1) or 1) > 1:
    axes.add("cp_ring")
  if int(getattr(parallelism_config, "tp_size", 1) or 1) > 1:
    axes.add("tp")
  return frozenset(axes)
