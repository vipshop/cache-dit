import torch

from typing import Any
from ..cache_contexts import CachedContext
from ..cache_contexts import CachedContextManager
from ...logger import init_logger

logger = init_logger(__name__)

_WARNED_MISSING_STATS_CONTEXTS = set()


def apply_stats(
  module: torch.nn.Module | Any,
  cache_context: CachedContext | str = None,
  context_manager: CachedContextManager = None,
):
  # Patch the cached stats to the module, the cached stats
  # will be reset for each calling of pipe.__call__(**kwargs).
  if module is None or context_manager is None:
    return

  if cache_context is not None:
    # Stats reading must never trigger a pass-boundary refresh or leave `_current_context`
    # pointing at another context after post-forward hooks.
    target = (cache_context if isinstance(cache_context, CachedContext) else
              context_manager._cached_context_manager.get(cache_context))
    if target is None:
      key = (id(context_manager), cache_context if isinstance(cache_context, str) else getattr(
        cache_context, "name", None))
      if key not in _WARNED_MISSING_STATS_CONTEXTS:
        _WARNED_MISSING_STATS_CONTEXTS.add(key)
        logger.warning(f"apply_stats skipped missing cache context {cache_context!r}; "
                       "module cache stats are left unchanged.")
      return
    with context_manager.enter_context(target):
      _patch_stats(module, context_manager)
  else:
    _patch_stats(module, context_manager)


def _patch_stats(module: torch.nn.Module, context_manager: CachedContextManager) -> None:
  # Cache stats for Dual Block Cache
  module._cached_steps = context_manager.get_cached_steps()
  module._residual_diffs = context_manager.get_residual_diffs()
  module._cfg_cached_steps = context_manager.get_cfg_cached_steps()
  module._cfg_residual_diffs = context_manager.get_cfg_residual_diffs()
  module._accumulated_cached_steps = context_manager.get_accumulated_cached_steps()
  module._cfg_accumulated_cached_steps = context_manager.get_cfg_accumulated_cached_steps()
  module._accumulated_executed_steps = context_manager.get_accumulated_executed_steps()
  module._accumulated_transformer_executed_steps = (
    context_manager.get_accumulated_transformer_executed_steps())


def remove_stats(module: torch.nn.Module | Any, ):
  if module is None:
    return

  # Dual Block Cache
  if hasattr(module, "_cached_steps"):
    del module._cached_steps
  if hasattr(module, "_residual_diffs"):
    del module._residual_diffs
  if hasattr(module, "_cfg_cached_steps"):
    del module._cfg_cached_steps
  if hasattr(module, "_cfg_residual_diffs"):
    del module._cfg_residual_diffs
  if hasattr(module, "_accumulated_cached_steps"):
    del module._accumulated_cached_steps
  if hasattr(module, "_cfg_accumulated_cached_steps"):
    del module._cfg_accumulated_cached_steps
  if hasattr(module, "_accumulated_executed_steps"):
    del module._accumulated_executed_steps
  if hasattr(module, "_accumulated_transformer_executed_steps"):
    del module._accumulated_transformer_executed_steps
