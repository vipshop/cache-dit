import copy
import math
import statistics
import torch
import inspect
import unittest
import unittest.mock
import functools
from contextlib import ExitStack
from typing import Dict, List, Tuple, Any, Union, Callable, Optional

from diffusers import DiffusionPipeline, ModelMixin

from ..cache_types import CacheType
from ..block_adapters import BlockAdapter
from ..block_adapters import FakeDiffusionPipeline
from ..block_adapters import ParamsModifier
from ..block_adapters import BlockAdapterRegister
from ..cache_contexts import ContextManager
from ..cache_contexts import BasicCacheConfig
from ..cache_contexts import CalibratorConfig
from ..cache_contexts.cache_config import normalize_cache_mode
from ..cache_contexts.calibrators import validate_calibrator_config
from ..cache_blocks import UnifiedBlocks
from ...utils import has_quantized_modules
from ...utils import is_pipeline
from ...utils import iter_transformer_modules
from ...utils import resolve_pipe
from ...logger import init_logger

try:
  from accelerate import hooks

  _accelerate_is_availble = True
except ImportError:
  _accelerate_is_availble = False

logger = init_logger(__name__)

_KEPT_CONTEXT_HINT = ("The cache context of this pipeline is kept with the configuration it was "
                      "enabled with; only the transformers are wired again. Release the pipeline "
                      "with `disable_cache(pipe)` before enabling it again to apply the new "
                      "configuration.")
# The context providers read a scheduler that is an argument of the enable call rather than part
# of the stored configuration.
PROVIDER_SCHEDULERS = ("seacache_scheduler", "residual_motion_scheduler")


def _comparable_residual_diffs(residual_diffs: Any) -> List[float]:
  """Collect finite, non-negative residual diff scalars from a context record.

  Threshold sentinels recorded in place of a real diff (`-1.0` for always-similar and `-2.0` for a
  shape/device mismatch) and non-finite values are skipped, matching the rule the summary quantiles
  use.

  :param residual_diffs: Mapping of step index to a residual diff float or list of floats.
  :returns: The comparable residual diff values, possibly empty.
  """
  if not residual_diffs:
    return []
  values: List[float] = []
  for entry in residual_diffs.values():
    items = entry if isinstance(entry, (list, tuple)) else [entry]
    for item in items:
      if isinstance(item, (int, float)) and math.isfinite(item) and item >= 0.0:
        values.append(float(item))
  return values


def _quantized_residual_hint(transformer: Optional[torch.nn.Module], context: Any) -> str:
  """Explain a zero-hit quantized context whose residual diffs never reach the threshold.

  :param transformer: Transformer that owns the cache context, when known.
  :param context: Cache context that ran its steps without a single cache hit.
  :returns: A sentence to append to the zero-hit warning, or an empty string when the context is not
    quantized or its comparable residual diffs are not all above the threshold.
  """
  if transformer is None or not has_quantized_modules(transformer):
    return ""
  diffs = _comparable_residual_diffs(getattr(context, "residual_diffs", None))
  diffs += _comparable_residual_diffs(getattr(context, "cfg_residual_diffs", None))
  if not diffs:
    return ""
  threshold = context.get_residual_diff_threshold()
  min_diff = min(diffs)
  if min_diff < threshold:
    return ""
  median_diff = statistics.median(diffs)
  return (f" Quantized residuals (min={min_diff:.3f}, P50={median_diff:.3f}) are all >= "
          f"residual_diff_threshold={threshold:g}: consider a higher residual_diff_threshold "
          f"(e.g. around {round(median_diff, 3)}) or a calibrator, and verify output quality "
          "with PSNR/SSIM.")


def _is_sync_call_wrapper(call: Any) -> bool:
  """Return whether `call` is a per-call cache wrapper installed by `create_context`.

  The wrappers live on the pipeline class, where a sibling instance or a third party may stack its
  own `__call__`, and `functools.wraps` copies a wrapper's attributes onto whoever wraps it. A
  copied attribute therefore cannot identify a wrapper, while the pointer a wrapper holds to itself
  can: on a copy it names the wrapper that was wrapped.

  :param call: Callable to inspect, usually a pipeline class `__call__`.
  :returns: Whether the callable is one of cache-dit's own per-call wrappers.
  """

  return call is not None and getattr(call, "_cache_dit_call_self", None) is call


def _is_deferred_call_wrapper(call: Any) -> bool:
  """Return whether `call` is a deferred wrapper installed by `AutoCacheAdapter.apply`.

  :param call: Callable to inspect, usually a pipeline class `__call__`.
  :returns: Whether the callable is one of cache-dit's own deferred wrappers.
  """

  return call is not None and getattr(call, "_cache_dit_deferred_self", None) is call


def _wrapper_link(call: Any) -> Optional[Tuple[str, Any, bool]]:
  """Return how a cache-dit wrapper is linked into the `__call__` chain it sits in.

  :param call: Callable to inspect.
  :returns: `(attribute, wrapped call, released)` when `call` is a cache-dit wrapper, else `None`.
  """

  if _is_sync_call_wrapper(call):
    return ("_cache_dit_call_original", call._cache_dit_call_original,
            call._cache_dit_call_released)
  if _is_deferred_call_wrapper(call):
    return ("_cache_dit_deferred_original", call._cache_dit_deferred_original,
            getattr(call, "_cache_dit_deferred_released", False))
  return None


def _skip_released_calls(call: Callable) -> Callable:
  """Walk past cache-dit wrappers that were already released.

  :param call: Callable to start from, usually the call a released wrapper wrapped.
  :returns: The first callable in the chain that is not a released cache-dit wrapper.
  """

  seen = set()
  while (link := _wrapper_link(call)) is not None and id(call) not in seen:
    _, original, released = link
    if not released:
      break
    seen.add(id(call))
    call = original
  return call


def _unlink_call_wrapper(cls: type, wrapper: Callable) -> None:
  """Bypass a released per-call wrapper wherever the class `__call__` chain refers to it.

  A sibling's wrapper calls through the released one and would keep the pipeline it closed over,
  weights included, alive for as long as that sibling stays cached.

  :param cls: Pipeline class whose own `__call__` chain is inspected.
  :param wrapper: Released per-call wrapper to bypass.
  """

  call = cls.__dict__.get("__call__", None)
  seen = set()
  while (link := _wrapper_link(call)) is not None and id(call) not in seen:
    attribute, original, _ = link
    if original is wrapper:
      setattr(call, attribute, wrapper._cache_dit_call_original)
      # `functools.wraps` recorded the same link a second time.
      if getattr(call, "__wrapped__", None) is wrapper:
        call.__wrapped__ = wrapper._cache_dit_call_original
      return
    seen.add(id(call))
    call = original


def _chain_has_sync_wrapper(cls: type) -> bool:
  """Return whether a per-call cache wrapper sits anywhere in the class `__call__` chain.

  :param cls: Pipeline class whose own `__call__` chain is inspected.
  :returns: Whether one of cache-dit's per-call wrappers is part of the chain.
  """

  call = cls.__dict__.get("__call__", None)
  seen = set()
  while (link := _wrapper_link(call)) is not None and id(call) not in seen:
    if _is_sync_call_wrapper(call):
      return True
    seen.add(id(call))
    call = link[1]
  return False


def _has_live_call_wrapper(cls: type) -> bool:
  """Return whether the class `__call__` chain still holds a live cache-dit wrapper.

  `_is_cached` and `_original_call` belong to the class, so they may only be removed once no
  instance of the class runs a cache context anymore, neither through a per-call wrapper nor
  through the deferred one that installs it on the first inference.

  :param cls: Pipeline class whose own `__call__` is inspected.
  :returns: Whether an instance of this class still owns a cache wrapper.
  """

  call = cls.__dict__.get("__call__", None)
  seen = set()
  while (link := _wrapper_link(call)) is not None and id(call) not in seen:
    if not link[2]:
      return True
    seen.add(id(call))
    call = link[1]
  return False


def _repoint_current_context(context_manager, context_name: str) -> None:
  """Point a manager at `context_name` when the context it holds as current is gone.

  Releasing a transformer clears the contexts of the shared manager, and rebuilding or refreshing
  one replaces its object; the manager would otherwise hand out that stale context from
  `get_context()` until the next forward rebinds the current one.

  :param context_manager: Manager that owns the contexts.
  :param context_name: Name of the context that was just built.
  """

  current = context_manager.current_context
  if current is not None and all(current is not context
                                 for context in context_manager._cached_context_manager.values()):
    context_manager._current_context = context_manager.get_context(context_name)


# Unified Cached Adapter
class CachedAdapter:

  def __call__(self, *args, **kwargs):
    return self.apply(*args, **kwargs)

  @classmethod
  def apply(
    cls,
    pipe_or_adapter: Union[
      DiffusionPipeline,
      BlockAdapter,
      # Transformer-only
      torch.nn.Module,
      ModelMixin,
    ],
    **context_kwargs,
  ) -> Union[
      DiffusionPipeline,
      BlockAdapter,
      torch.nn.Module,
      ModelMixin,
  ]:
    assert pipe_or_adapter is not None, "pipe or block_adapter can not both None!"

    if isinstance(pipe_or_adapter,
                  (DiffusionPipeline, torch.nn.Module, ModelMixin)) or is_pipeline(pipe_or_adapter):
      if BlockAdapterRegister.is_supported(pipe_or_adapter):
        logger.info(f"{pipe_or_adapter.__class__.__name__} is officially "
                    "supported by cache-dit. Use it's pre-defined BlockAdapter "
                    "directly!")
        block_adapter = BlockAdapterRegister.get_adapter(pipe_or_adapter)
        assert block_adapter is not None, (f"BlockAdapter for {pipe_or_adapter.__class__.__name__} "
                                           "should not be None!")
        if params_modifiers := context_kwargs.pop(
            "params_modifiers",
            None,
        ):
          block_adapter.params_modifiers = params_modifiers

        block_adapter = cls.cachify(block_adapter, **context_kwargs)
        if is_pipeline(pipe_or_adapter):
          return block_adapter.pipe

        # Transformer-only: hand back the module that was passed in, not the adapter's list.
        transformers = BlockAdapter.flatten(block_adapter.transformer)
        if isinstance(transformers, list) and len(transformers) == 1:
          return transformers[0]
        return block_adapter.transformer

      else:
        raise ValueError(f"{pipe_or_adapter.__class__.__name__} is not officially supported "
                         "by cache-dit, please set BlockAdapter instead!")
    else:
      assert isinstance(pipe_or_adapter, BlockAdapter)
      logger.info("Adapting Cache Acceleration using custom BlockAdapter!")
      if pipe_or_adapter.params_modifiers is None:
        if params_modifiers := context_kwargs.pop("params_modifiers", None):
          pipe_or_adapter.params_modifiers = params_modifiers

      return cls.cachify(
        pipe_or_adapter,
        **context_kwargs,
      )

  @classmethod
  def cachify(
    cls,
    block_adapter: BlockAdapter,
    **context_kwargs,
  ) -> BlockAdapter:

    cache_config = context_kwargs.get("cache_config")
    requested_mode = normalize_cache_mode(getattr(cache_config, "mode", None))
    transformers = block_adapter.transformer
    if transformers is None:
      transformers = getattr(block_adapter.pipe, "transformer", None)
    if isinstance(transformers, list):
      transformers = BlockAdapter.flatten(transformers)
    elif transformers is not None:
      transformers = [transformers]
    else:
      transformers = []
    installed_modes = set()
    for transformer in transformers:
      installed_mode = normalize_cache_mode(getattr(transformer, "_cache_dit_cache_mode", None))
      if installed_mode is not None:
        installed_modes.add(installed_mode)
      elif getattr(transformer, "_is_cached", False):
        installed_modes.add("v1")
    kept_contexts = getattr(block_adapter.pipe, "__dict__", {}).get("_cache_dit_kept_contexts")
    if kept_contexts is not None:
      installed_modes.add(normalize_cache_mode(kept_contexts[1][0]["cache_config"].mode) or "v1")
    if len(installed_modes) > 1:
      raise ValueError(f"Conflicting installed cache modes on one adapter: {installed_modes}.")
    installed_mode = next(iter(installed_modes), None)
    required_mode = normalize_cache_mode(getattr(block_adapter, "required_cache_mode", None))
    target_name = type(getattr(block_adapter, "pipe", None)).__name__
    if target_name == "FakeDiffusionPipeline":
      target_name = type(block_adapter.transformer).__name__
    if required_mode is not None:
      for source, value in (("requested", requested_mode), ("installed", installed_mode)):
        if value is not None and value != required_mode:
          raise ValueError(
            f"{target_name} requires cache mode '{required_mode}', but the {source} cache mode "
            f"is '{value}': this model's per-call KV-cache protocol (kv_cache_mode "
            "extract/cached) is not preserved by the v1 block lowering. Use a cache config with "
            "mode='v2' (DBCacheConfig(mode='v2') or --cache-config 'DBCache,mode=v2').")
    if (requested_mode is not None and installed_mode is not None
        and requested_mode != installed_mode):
      raise ValueError(f"Cannot change cache mode from {installed_mode} to {requested_mode}; "
                       "disable_cache first and use a fresh model contract.")
    from ..block_adapters.auto_block_adapters import AutoBlockAdapter

    adapter_mode = normalize_cache_mode(getattr(block_adapter, "cache_mode", None))
    auto = isinstance(block_adapter, AutoBlockAdapter) or bool(getattr(
      block_adapter, "auto", False))
    mode = (requested_mode or installed_mode or adapter_mode or required_mode
            or ("v2" if auto else "v1"))
    if adapter_mode is not None and adapter_mode != mode:
      raise ValueError(f"AutoBlockAdapter was probed for cache mode '{adapter_mode}' but "
                       f"enable_cache requested '{mode}'.")
    if required_mode is not None and mode != required_mode:
      raise ValueError(
        f"{target_name} requires cache mode '{required_mode}', but enable_cache resolved mode "
        f"'{mode}': this model's per-call KV-cache protocol (kv_cache_mode extract/cached) is "
        "not preserved by the v1 block lowering. Use a cache config with mode='v2'.")
    if mode == "v2":
      unsupported_reason = getattr(block_adapter, "v2_unsupported_reason", None)
      if not unsupported_reason:
        for transformer in transformers:
          unsupported_reason = getattr(transformer, "_cache_dit_v2_unsupported_reason", None)
          if unsupported_reason:
            break
      if unsupported_reason:
        raise NotImplementedError(unsupported_reason)
    if cache_config is not None:
      cache_config.mode = mode
      context_kwargs["cache_config"] = cache_config
    if mode == "v2" and (
        cls.mock_transformer.__func__ is not CachedAdapter.mock_transformer.__func__ or
        cls.collect_unified_blocks.__func__ is not CachedAdapter.collect_unified_blocks.__func__):
      raise NotImplementedError("cache v2 cannot preserve downstream UnifiedBlocks overrides; "
                                "use the stock per-block contract or mode=v1.")
    if block_adapter.auto:
      block_adapter = BlockAdapter.auto_block_adapter(block_adapter, cache_mode=mode)

    modifiers = (BlockAdapter.flatten([block_adapter.params_modifiers])
                 if block_adapter.params_modifiers is not None else [])
    for modifier in modifiers:
      modifier_config = modifier._context_kwargs.get("cache_config")
      modifier_mode = normalize_cache_mode(getattr(modifier_config, "mode", None))
      if modifier_mode is not None and modifier_mode != mode:
        raise ValueError(f"Cannot change cache mode from {mode} to {modifier_mode} in one "
                         "installation; use a consistent mode for every cache context.")

    if BlockAdapter.check_block_adapter(block_adapter):

      # 0. Must normalize block_adapter before apply cache
      block_adapter = BlockAdapter.normalize(block_adapter, cache_mode=mode)
      if cls._is_fully_cached(block_adapter):
        transformers = (block_adapter.transformer if isinstance(block_adapter.transformer, list)
                        else [block_adapter.transformer])
        installed_modes = {
          "v2" if getattr(transformer, "_cache_dit_cache_mode", None) == "v2" else "v1"
          for transformer in transformers if getattr(transformer, "_is_cached", False)
        }
        if requested_mode is not None and installed_modes and mode not in installed_modes:
          installed_mode = sorted(installed_modes)[0]
          raise ValueError(f"Cannot change cache mode from {installed_mode} to {mode} on an active "
                           "installation; disable_cache first and use a fresh contract.")
        logger.warning(
          "enable_cache is a no-op on an already-cached target: keeping the existing cache "
          "configuration and ignoring new cache_config/params_modifiers. Call "
          "cache_dit.disable_cache(...) followed by enable_cache(...) to change pipeline cache "
          "settings, or cache_dit.refresh_context(transformer, cache_config=...) on a persistent "
          "transformer-only context to rebuild its cache context.")
        return block_adapter

      if mode == "v2":
        from ...normalization.pipeline import (
          apply_v2_normalization_recipe,
          validate_v2_normalization_recipe,
        )

        recipe = block_adapter.v2_normalization
        validate_v2_normalization_recipe(block_adapter.v2_contract, recipe)
        if recipe is not None:
          for transformer in BlockAdapter.flatten(block_adapter.transformer):
            if not isinstance(transformer, torch.nn.Module):
              continue
            apply_v2_normalization_recipe(transformer, block_adapter.v2_contract, recipe)

      # 1. Apply cache on pipeline: wrap cache context, must
      # call create_context before mock_blocks.
      created = cls.create_context(
        block_adapter,
        **context_kwargs,
      )
      pipe = block_adapter.pipe
      installed = (isinstance(created, tuple) and len(created) == 2
                   and isinstance(created[0], list) and isinstance(created[1], list))
      if installed:
        flatten_contexts, contexts_kwargs = created
        # A `create_context` override may answer a later call for this cached pipeline with the
        # pipeline itself: keep what this installation entered, for the call that wires again.
        # Written through `__dict__`: rewriting an attribute makes diffusers look the name up in
        # the pipeline config, which a pipeline built without one does not have.
        pipe.__dict__["_cache_dit_kept_contexts"] = (flatten_contexts, contexts_kwargs,
                                                     cls._block_groups(block_adapter))
      else:
        # A `create_context` override in a downstream framework returns the pipeline itself
        # when the pipeline already carries a context. What it installed keeps entering the
        # contexts recorded for that installation, so the transformers are wired with those. The
        # configuration of this call is checked and, as with cache-dit's own wrapper, not applied.
        context_kwargs = cls.check_context_kwargs(block_adapter, **context_kwargs)
        kept_contexts = getattr(pipe, "__dict__", {}).get("_cache_dit_kept_contexts", None)
        if kept_contexts is None:
          # Installed without `cachify`: nothing knows the contexts the wrapper enters, so the
          # blocks are wired under their own adapter's names, as before.
          contexts_kwargs = cls.modify_context_params(block_adapter, **context_kwargs)[1]
        else:
          flatten_contexts, contexts_kwargs = copy.deepcopy(kept_contexts[:2])
          cls._adopt_context_names(block_adapter, flatten_contexts, kept_contexts[2])
          context_manager = pipe._context_manager
          # The release cleared the providers together with the contexts, as on cache-dit's own path.
          cache_config = contexts_kwargs[0]["cache_config"]
          provider_kwargs = cls._providers_of_the_call(contexts_kwargs[0], context_kwargs)
          cls._maybe_configure_seacache(block_adapter, context_manager, cache_config,
                                        provider_kwargs)
          cls._maybe_configure_residual_motion(block_adapter, context_manager, cache_config,
                                               provider_kwargs)
          cls._maybe_configure_softcache(block_adapter, context_manager, cache_config)
          if context_manager.persistent_context:
            cls._rebuild_contexts(context_manager, flatten_contexts, contexts_kwargs)
          cls.apply_params_hooks(block_adapter, contexts_kwargs, set_pipe_kwargs=False)
          logger.warning(_KEPT_CONTEXT_HINT)

      # 2. Apply the selected implementation without ever falling back between modes.
      modes = {item["cache_config"].mode or "v1" for item in contexts_kwargs}
      if len(modes) != 1:
        raise ValueError(f"All cache contexts in one installation must use one mode, got {modes}.")
      if modes == {"v2"}:
        from ..v2 import install_block_cache
        from ..v2.coordinator import validate_cache_v2_config

        try:
          # Validate every merged stack budget before constructing any installer, using the
          # exact per-transformer stack layout of `install_block_cache` / `BlockDispatchInstaller`
          # (Python `list` stacks are flattened by `BlockAdapter.flatten`, so do not flatten here).
          offset = 0
          for index, stacks in enumerate(block_adapter.blocks):
            if getattr(block_adapter.transformer[index], "_is_cached", False):
              offset += len(stacks)
              continue
            for stack_index, stack_blocks in enumerate(stacks):
              config = contexts_kwargs[offset + stack_index].get("cache_config")
              if config is not None:
                stack_name = block_adapter.blocks_name[index][stack_index]
                validate_cache_v2_config(config, len(stack_blocks), stack_name)
            offset += len(stacks)
          install_block_cache(block_adapter, contexts_kwargs)
        except BaseException:
          cls.maybe_release_hooks(block_adapter)
          raise
      else:
        cls.mock_blocks(
          block_adapter,
          contexts_kwargs,
        )

    return block_adapter

  @staticmethod
  def _usable_context_manager(pipe: Any):
    """Return the context manager this pipeline can keep using, or `None`.

    A non-persistent pipeline resets its contexts from the per-call wrapper installed for this
    instance, so its manager is only usable while that wrapper is still installed. A persistent
    one owns its contexts itself.

    :param pipe: Pipeline instance to inspect.
    :returns: The manager to reuse, or `None` when a new one has to be created.
    """

    context_manager = getattr(pipe, "_context_manager", None)
    if not isinstance(context_manager, ContextManager._supported_managers):
      return None
    if not context_manager.persistent_context:
      wrapper = getattr(pipe, "__dict__", {}).get("_cache_dit_call_wrapper", None)
      if wrapper is None or getattr(wrapper, "_cache_dit_call_released", True):
        return None
    return context_manager

  @classmethod
  def _is_fully_cached(cls, block_adapter: BlockAdapter) -> bool:
    """Return whether the pipeline and every transformer of the adapter are already wired.

    `_is_cached` is a class attribute while the context manager lives on the instance, so the
    class flag alone says nothing about this pipeline; and a release can hit a single
    transformer, so every transformer has to be checked.

    :param block_adapter: Normalized adapter to inspect.
    :returns: Whether enabling the cache again would have nothing to do.
    """

    pipe = block_adapter.pipe
    transformers = BlockAdapter.flatten(block_adapter.transformer)
    if hasattr(pipe, "_context_manager"):
      # A pipeline that still carries a manager it can no longer run, because the per-call wrapper
      # was released, has to be wired again rather than trusted.
      return cls._usable_context_manager(pipe) is not None and all(
        getattr(transformer, "_is_cached", False) for transformer in transformers)
    # Transformer-only: every adapter gets a fresh placeholder pipeline, so the pipeline says
    # nothing about this call; the transformers carry the manager they were wired with.
    return bool(transformers) and all(
      getattr(transformer, "_is_cached", False)
      and getattr(transformer, "_context_manager", None) is not None
      for transformer in transformers)

  @staticmethod
  def _block_groups(block_adapter: BlockAdapter) -> List[Tuple[torch.nn.Module, str, int]]:
    """Describe the block groups a normalized adapter wires, in the order of its context names.

    The transformer a group belongs to, the attribute it was read from and its number of blocks
    tell a group apart across adapters: an adapter built again for the same pipeline describes the
    same groups, only under new context names.

    :param block_adapter: Normalized adapter to describe.
    :returns: One `(transformer, blocks_name, number of blocks)` per block group.
    """

    groups = []
    for transformer, names, stacks in zip(block_adapter.transformer, block_adapter.blocks_name,
                                          block_adapter.blocks):
      groups.extend((transformer, name, len(blocks)) for name, blocks in zip(names, stacks))
    return groups

  @classmethod
  def _adopt_context_names(
    cls,
    block_adapter: BlockAdapter,
    flatten_contexts: List[str],
    groups: List[Tuple[torch.nn.Module, str, int]],
  ) -> None:
    """Point an adapter that wires transformers again at the contexts the pipeline keeps.

    A context is named after the identity of its block list, and every adapter built for a pipeline
    (each `enable_cache(pipe)` call) carries a new block list, hence new names. What the cached
    pipeline keeps entering is the contexts it was enabled with, so blocks wired under other
    names would find no context and skip the cache on every step. Only an adapter for the same
    block groups can take those names: the contexts hold what was computed for exactly those.

    :param block_adapter: Normalized adapter about to wire transformers of a cached pipeline. Its
      `unique_blocks_name` is replaced with `flatten_contexts`.
    :param flatten_contexts: Context names the pipeline keeps entering, one per block group.
    :param groups: Block groups the pipeline was enabled with, as `_block_groups` describes them.
    :raises ValueError: When the adapter wires other block groups than the pipeline was enabled
      with.
    """

    wired = cls._block_groups(block_adapter)
    if wired != groups:
      raise ValueError(
        f"The adapter wires {len(wired)} block group(s), not the {len(groups)} the pipeline was "
        "enabled with, which the cache context it keeps cannot serve. Release the pipeline with "
        "`disable_cache(pipe)` before enabling it again with other block groups.")
    kept = iter(flatten_contexts)
    block_adapter.unique_blocks_name = [[next(kept) for _ in group]
                                        for group in block_adapter.unique_blocks_name]

  @staticmethod
  def _rebuild_contexts(context_manager, flatten_contexts: List[str],
                        contexts_kwargs: List[Dict[str, Any]]) -> None:
    """(Re)create the contexts of a manager that no per-call wrapper enters on every call.

    :param context_manager: Manager that owns the contexts.
    :param flatten_contexts: Context names, in the order of `contexts_kwargs`.
    :param contexts_kwargs: Per-context keyword arguments.
    """

    for context_name, context_kwargs in zip(flatten_contexts, contexts_kwargs):
      context_manager.reset_context(context_name, **context_kwargs)
    _repoint_current_context(context_manager, flatten_contexts[0])

  @staticmethod
  def _providers_of_the_call(kept: Dict[str, Any], call: Dict[str, Any]) -> Dict[str, Any]:
    """Return the arguments the context providers are bound from when a kept configuration runs.

    :param kept: Per-context arguments of the configuration that runs.
    :param call: Arguments of the call that wires the transformers again. A provider scheduler
      found there is an argument of the enable call rather than part of the stored configuration,
      so it still names the scheduler to bind.
    :returns: `kept` with the provider schedulers of the call.
    """

    return {
      **kept,
      **{
        key: call[key]
        for key in PROVIDER_SCHEDULERS if key in call
      },
    }

  @classmethod
  def check_context_kwargs(
    cls,
    block_adapter: BlockAdapter,
    **context_kwargs,
  ):
    # Check context_kwargs
    cache_config: BasicCacheConfig = context_kwargs["cache_config"]  # ref
    assert cache_config is not None, "cache_config can not be None."
    cache_config.mode = normalize_cache_mode(cache_config.mode) or "v1"
    cache_config._resolve_steps_computation_mask()
    cache_config._validate_steps_computation_mask_policy()
    # Non-field provenance markers: preserved by deepcopy, ignored by as_dict/strify/update/reset.
    # Re-checking a reused config keeps inference provenance when the value is unchanged from our
    # last inference, and treats an explicit value change (or reset to None) by the caller as explicit.
    value = cache_config.enable_separate_cfg
    prev_inferred = getattr(cache_config, "_separate_cfg_inferred", None)
    if not hasattr(cache_config,
                   "_separate_cfg_explicit") or value is None or value != prev_inferred:
      cache_config._separate_cfg_explicit = value is not None
    if cache_config.enable_separate_cfg is None:
      # Check cfg for some specific case if users don't set it as True
      if BlockAdapterRegister.has_separate_cfg(block_adapter):
        cache_config.enable_separate_cfg = True
        logger.info(f"Use custom 'enable_separate_cfg' from BlockAdapter: True. "
                    f"Pipeline: {block_adapter.pipe.__class__.__name__}.")
      else:
        cache_config.enable_separate_cfg = BlockAdapterRegister.has_separate_cfg(block_adapter.pipe)
        logger.info(f"Use default 'enable_separate_cfg' from block adapter "
                    f"register: {cache_config.enable_separate_cfg}, "
                    f"Pipeline: {block_adapter.pipe.__class__.__name__}.")
    else:
      logger.info(f"Use custom 'enable_separate_cfg' from cache context "
                  f"kwargs: {cache_config.enable_separate_cfg}. "
                  f"Pipeline: {block_adapter.pipe.__class__.__name__}.")
    if not cache_config._separate_cfg_explicit:
      cache_config._separate_cfg_inferred = cache_config.enable_separate_cfg

    cache_type = context_kwargs.pop("cache_type", None)
    if cache_type is not None:
      assert isinstance(
        cache_type, CacheType), f"cache_type must be CacheType Enum, but got {type(cache_type)}."
      assert cache_type == cache_config.cache_type, (
        f"cache_type from context_kwargs ({cache_type}) must be the same "
        f"as that from cache_config ({cache_config.cache_type}).")

    calibrator_config: CalibratorConfig = context_kwargs.get("calibrator_config", None)
    if calibrator_config is not None:
      # Nothing merges a `reset()` fragment at this entry, so it must not pass as a config.
      validate_calibrator_config(calibrator_config)

    return context_kwargs

  @classmethod
  def create_context(
    cls,
    block_adapter: BlockAdapter,
    **context_kwargs,
  ) -> Tuple[List[str], List[Dict[str, Any]]]:

    BlockAdapter.assert_normalized(block_adapter)

    # `_context_manager` lives on the instance while `_is_cached` is set on the class further down,
    # and instances of one class (sibling pipelines, the placeholder of dual/multi-DiT models)
    # share that class: only the context this specific instance owns may be reused.
    pipe = block_adapter.pipe
    context_manager = cls._usable_context_manager(pipe)
    pipe_has_context = context_manager is not None

    # Check context_kwargs
    context_kwargs = cls.check_context_kwargs(block_adapter, **context_kwargs)

    # Each Pipeline should have it's own context manager instance.
    # Different transformers (Wan2.2, etc) should shared the same
    # cache manager but with different cache context (according
    # to their unique instance id).
    cache_config: BasicCacheConfig = context_kwargs.get("cache_config", None)
    assert cache_config is not None, "cache_config can not be None."
    if not pipe_has_context:
      # Apply cache on pipeline: wrap cache context
      pipe_cls_name = pipe.__class__.__name__
      context_manager = ContextManager(
        name=f"{pipe_cls_name}_{hash(id(pipe))}",
        cache_type=cache_config.cache_type,
        # Force use persistent_context for FakeDiffusionPipeline
        persistent_context=isinstance(pipe, FakeDiffusionPipeline),
      )
    elif context_manager.persistent_context:
      logger.warning("Pipeline has been already cached, skip creating cache context again.")

    # A non-persistent pipeline resets its contexts from the wrapper that was installed for it, so
    # the configuration captured there is what runs. This call only re-wires the transformers
    # (e.g. after `disable_cache(transformer)`) and must not change that configuration, nor the
    # parameters reported for the transformers.
    keeps_first_config = pipe_has_context and not context_manager.persistent_context
    if keeps_first_config:
      kept_contexts = pipe._cache_dit_call_wrapper._cache_dit_contexts
      flatten_contexts, contexts_kwargs = copy.deepcopy(kept_contexts[:2])
      cls._adopt_context_names(block_adapter, flatten_contexts, kept_contexts[2])
      cache_config = contexts_kwargs[0]["cache_config"]
      context_kwargs = cls._providers_of_the_call(contexts_kwargs[0], context_kwargs)
      logger.warning(_KEPT_CONTEXT_HINT)

    # These providers live on the manager, and releasing a transformer clears them together
    # with its contexts: bind them on a fresh manager and on a reused one alike, from the
    # configuration that runs.
    cls._maybe_configure_seacache(block_adapter, context_manager, cache_config, context_kwargs)
    cls._maybe_configure_residual_motion(block_adapter, context_manager, cache_config,
                                         context_kwargs)
    cls._maybe_configure_softcache(block_adapter, context_manager, cache_config)

    if not keeps_first_config:
      flatten_contexts, contexts_kwargs = cls.modify_context_params(block_adapter, **context_kwargs)

    if not pipe_has_context:
      pipe._context_manager = context_manager  # instance level

      if not context_manager.persistent_context:

        original_call = pipe.__class__.__call__

        @functools.wraps(original_call)
        def new_call(self, *args, **kwargs):
          # Installed on the class, so a sibling instance and the caller of a released
          # pipeline reach it too: only the pipeline it was installed for may open its
          # cache context, anything else passes straight through.
          if new_call._cache_dit_call_released or self is not pipe:
            return _skip_released_calls(new_call._cache_dit_call_original)(self, *args, **kwargs)
          with ExitStack() as stack:
            # cache context will be reset for each pipe inference
            for context_name, context_kwargs in zip(flatten_contexts, contexts_kwargs):
              stack.enter_context(
                context_manager.enter_context(
                  context_manager.reset_context(
                    context_name,
                    **context_kwargs,
                  ), ))
            context_manager.reset_softcache()
            for transformer in BlockAdapter.flatten(block_adapter.transformer):
              if hasattr(transformer, "_cache_forward_marker"):
                delattr(transformer, "_cache_forward_marker")
            # Through the link, not the closed-over variable: releasing a sibling bypasses its
            # wrapper on this link, and that has to cut the call path and the reference alike.
            outputs = new_call._cache_dit_call_original(self, *args, **kwargs)
            context_manager.reset_softcache_outputs()
            cls.apply_stats_hooks(block_adapter)
            cls._warn_zero_cache(block_adapter, context_manager)
            return outputs

        # Assigned after `functools.wraps`, which copies the wrapped call's `__dict__` over;
        # strip inherited cache-dit internal keys so unlinking a sibling wrapper releases its GC
        # edge while preserving any user attributes on `original_call`.
        for key in list(new_call.__dict__):
          if key.startswith("_cache_dit_"):
            del new_call.__dict__[key]
        new_call._cache_dit_call_original = original_call
        new_call._cache_dit_call_released = False
        new_call._cache_dit_contexts = (flatten_contexts, contexts_kwargs,
                                        cls._block_groups(block_adapter))
        new_call._cache_dit_call_self = new_call

        pipe.__class__.__call__ = new_call
        pipe.__class__._original_call = original_call
        pipe._cache_dit_call_wrapper = new_call  # instance level

    if context_manager.persistent_context:
      # Init persistent cache context for transformer. A reused manager has lost its
      # contexts together with the released transformer, so they are rebuilt here as well.
      cls._rebuild_contexts(context_manager, flatten_contexts, contexts_kwargs)

    pipe.__class__._is_cached = True

    # A reused context keeps describing the same pipeline, so its pipeline-level parameters are
    # left untouched: rewriting an existing attribute makes diffusers look the name up in the
    # pipeline config, which a pipeline built without one does not have.
    cls.apply_params_hooks(block_adapter, contexts_kwargs, set_pipe_kwargs=not pipe_has_context)

    return flatten_contexts, contexts_kwargs

  @classmethod
  def _maybe_configure_seacache(
    cls,
    block_adapter: BlockAdapter,
    context_manager,
    cache_config: BasicCacheConfig,
    context_kwargs: Dict[str, Any],
  ):
    """Bind the scheduler and the CP/TP metadata SeaCache's probe reads."""

    if not cache_config.enable_seacache:
      return
    scheduler = context_kwargs.pop("seacache_scheduler", None)
    if scheduler is None:
      scheduler = getattr(block_adapter.pipe, "scheduler", None)
    if scheduler is None and cache_config.seacache_ab_schedule is None:
      raise ValueError("SeaCache requires a pipeline scheduler or seacache_ab_schedule.")
    if context_manager.persistent_context and cache_config.num_inference_steps is None:
      if cache_config.seacache_ab_schedule is not None and len(
          cache_config.seacache_ab_schedule) > 0:
        cache_config.num_inference_steps = len(cache_config.seacache_ab_schedule)
      else:
        raise ValueError("Transformer-only SeaCache requires num_inference_steps or an explicit "
                         "seacache_ab_schedule so later requests cannot run past the schedule.")
    parallelism_config = None
    for transformer in BlockAdapter.flatten(block_adapter.transformer):
      parallel_config = getattr(transformer, "_parallelism_config", None)
      if getattr(parallel_config, "tp_sequence_parallel", False):
        parallelism_config = parallel_config
        break
      cp_config = getattr(transformer, "_cp_config", None)
      parallelism_config = cp_config if cp_config is not None else parallel_config
      if parallelism_config is not None:
        break
    context_manager.configure_seacache(
      scheduler,
      parallelism_config,
      transformers=BlockAdapter.flatten(block_adapter.transformer),
    )

  @classmethod
  def _maybe_configure_residual_motion(
    cls,
    block_adapter: BlockAdapter,
    context_manager,
    cache_config: BasicCacheConfig,
    context_kwargs: Dict[str, Any],
  ):
    """Bind the scheduler whose sigmas Residual Motion reads, mirroring SeaCache's binding."""

    from ..cache_contexts.calibrators import normalize_calibrator_type

    scheduler = context_kwargs.get("residual_motion_scheduler", None)
    calibrator_config = context_kwargs.get("calibrator_config", None)
    if (calibrator_config is None
        or not (calibrator_config.enable_calibrator or calibrator_config.enable_encoder_calibrator)
        or normalize_calibrator_type(calibrator_config.calibrator_type) != "residual_motion"):
      if scheduler is not None:
        raise ValueError("`residual_motion_scheduler` only applies to the `residual_motion` "
                         "calibrator, which is not enabled.")
      return
    context_kwargs.pop("residual_motion_scheduler", None)
    if scheduler is None:
      scheduler = getattr(block_adapter.pipe, "scheduler", None)
    if scheduler is None:
      raise ValueError("Residual Motion requires a pipeline scheduler with flow-matching sigmas, "
                       "or `residual_motion_scheduler` for transformer-only caching.")
    if context_manager.persistent_context and cache_config.num_inference_steps is None:
      raise ValueError("Transformer-only Residual Motion requires num_inference_steps so later "
                       "requests cannot run past the schedule.")
    context_manager.configure_residual_motion(scheduler)

  @classmethod
  def _maybe_configure_softcache(
    cls,
    block_adapter: BlockAdapter,
    context_manager,
    cache_config: BasicCacheConfig,
  ):
    """Validate SoftCache's scope, then bind the live scheduler and the probe module."""

    from ..cache_contexts.softcache_utils import validate_softcache_scheduler

    if not cache_config.enable_softcache:
      return
    if not cache_config.enable_seacache or cache_config.seacache_mode != "flow":
      raise ValueError("SoftCache requires enable_seacache=True with seacache_mode='flow'.")
    if cache_config.seacache_ab_schedule is not None:
      raise ValueError(
        "SoftCache regrids the live scheduler, so it cannot use seacache_ab_schedule.")
    if context_manager.persistent_context:
      raise ValueError(
        "SoftCache needs the pipeline loop; transformer-only caching is not supported.")
    if cache_config.enable_separate_cfg:
      raise NotImplementedError("SoftCache does not support enable_separate_cfg yet.")
    if cache_config.steps_computation_mask is not None:
      raise ValueError("SoftCache decides which steps run, and a jump moves the schedule position "
                       "that steps_computation_mask indices are read against.")
    if cache_config.Fn_compute_blocks < 1:
      raise ValueError("SoftCache probes the first block, so it needs Fn_compute_blocks >= 1.")
    if cache_config.softcache_tau <= 0.0 or cache_config.softcache_jf_max < 1.0:
      raise ValueError("SoftCache needs softcache_tau > 0 and softcache_jf_max >= 1.")
    if not 0.0 < cache_config.softcache_sigma_hi <= 1.0:
      raise ValueError("SoftCache needs 0 < softcache_sigma_hi <= 1.")
    if cache_config.softcache_raw_rel_l1_max < 0.0:
      raise ValueError("SoftCache needs softcache_raw_rel_l1_max >= 0.")
    validate_softcache_scheduler(getattr(block_adapter.pipe, "scheduler", None))
    transformers = BlockAdapter.flatten(block_adapter.transformer)
    if len(transformers) != 1:
      raise NotImplementedError("SoftCache binds one transformer's probe and output; "
                                f"got {len(transformers)}.")
    # The first block DBCache always runs (Fn); SoftCache reads its modulated input, as SeaCache
    # does.
    first_block = block_adapter.blocks[0][0][0]
    probe_module = getattr(first_block, "norm1", None)
    if probe_module is None:
      raise NotImplementedError(
        "SoftCache reads the modulated input from the first block's `norm1`; "
        f"{type(first_block).__name__} has none.")
    context_manager.configure_softcache(block_adapter.pipe, probe_module)

  @classmethod
  def modify_context_params(
    cls,
    block_adapter: BlockAdapter,
    **context_kwargs,
  ) -> Tuple[List[str], List[Dict[str, Any]]]:

    flatten_contexts = BlockAdapter.flatten(block_adapter.unique_blocks_name)
    contexts_kwargs = [
      copy.deepcopy(context_kwargs)  # must deep copy
      for _ in range(len(flatten_contexts), )
    ]

    for i in range(len(contexts_kwargs)):
      contexts_kwargs[i]["name"] = flatten_contexts[i]

    if block_adapter.params_modifiers is None:
      for i in range(len(contexts_kwargs)):
        cls._config_messages(**contexts_kwargs[i])
      return flatten_contexts, contexts_kwargs

    # Wrap before flattening so a bare ParamsModifier on an already-normalized adapter stays a list.
    flatten_modifiers: List[ParamsModifier] = BlockAdapter.flatten([block_adapter.params_modifiers])

    if len(flatten_modifiers) < len(contexts_kwargs):
      logger.warning(f"params_modifiers supplies {len(flatten_modifiers)} modifier(s) for "
                     f"{len(contexts_kwargs)} cache context(s); context(s) "
                     f"{flatten_contexts[len(flatten_modifiers):]} keep the base cache config. "
                     "Pass one ParamsModifier per cache context (per block group) to configure "
                     "them all.")

    for i in range(min(len(contexts_kwargs), len(flatten_modifiers)), ):
      contexts_kwargs[i] = cls._modify_context_params(
        flatten_modifiers[i]._context_kwargs,
        contexts_kwargs[i],
      )
      cls._config_messages(**contexts_kwargs[i])

    return flatten_contexts, contexts_kwargs

  @classmethod
  @torch.compiler.disable
  def _warn_zero_cache(
    cls,
    block_adapter: BlockAdapter,
    context_manager: Any,
    only_when_run_finished: bool = False,
  ) -> None:
    """Warn once per context that ran denoising steps without ever hitting the cache.

    :param block_adapter: Normalized adapter whose contexts are inspected.
    :param context_manager: Manager that owns the contexts.
    :param only_when_run_finished: Judge only once configured `num_inference_steps` have completed
      (used on the persistent transformer-only path, which runs after every forward).
    """

    warned = getattr(context_manager, "_cache_dit_zero_cache_warned", None)
    if warned is None:
      warned = set()
      context_manager._cache_dit_zero_cache_warned = warned

    contexts = getattr(context_manager, "_cached_context_manager", None)
    if not isinstance(contexts, dict):
      return
    coordinators = {}
    transformers = (block_adapter.transformer
                    if isinstance(block_adapter.transformer, list) else [block_adapter.transformer])
    for transformer in transformers:
      installer = getattr(transformer, "_cache_dit_v2_installer", None)
      if installer is not None:
        coordinators.update({item.context_name: item for item in installer.coordinators})
    transformer_by_context = {}
    for transformer in transformers:
      context_names = getattr(transformer, "_context_names", None)
      if not isinstance(context_names, (list, tuple)):
        continue
      for context_name in BlockAdapter.flatten(list(context_names)):
        transformer_by_context.setdefault(context_name, transformer)
    single_transformer = transformers[0] if len(transformers) == 1 else None

    for name in BlockAdapter.flatten(block_adapter.unique_blocks_name):
      if name in warned:
        continue
      context = contexts.get(name)
      if context is None:
        continue
      cache_config = context.cache_config
      executed = context.executed_steps
      steps = cache_config.num_inference_steps
      if only_when_run_finished and (steps is None or executed < steps):
        continue
      hits = context.get_accumulated_cached_steps() + context.get_cfg_accumulated_cached_steps()
      if executed <= 0 or hits > 0:
        continue
      warned.add(name)
      if cache_config.max_cached_steps == 0:
        continue
      coordinator = coordinators.get(name)
      if (coordinator is not None and coordinator.total_decision_calls > 0
          and coordinator.total_forced_compute_passes >= coordinator.total_decision_calls):
        logger.info(f"Cache context '{name}' computed all {coordinator.total_decision_calls} "
                    "pass(es) under its stock-loop contract; zero cache hits are intentional.")
        continue
      warmup = set(context.warmup_steps)
      if all(step in warmup for step in range(executed)):
        logger.warning(f"Cache context '{name}' ran {executed} step(s) and hit the cache 0 times: "
                       f"every step fell inside max_warmup_steps={cache_config.max_warmup_steps}, "
                       "which is a warmup window rather than a cache. Lower it "
                       "(DBCacheConfig(max_warmup_steps=...) / --cache-config 'ws=...'), or give "
                       "this transformer its own ParamsModifier when it runs only part of the "
                       "schedule.")
      else:
        hint = _quantized_residual_hint(transformer_by_context.get(name, single_transformer),
                                        context)
        logger.warning(f"Cache context '{name}' ran {executed} step(s) and hit the cache 0 times "
                       f"(residual_diff_threshold={cache_config.residual_diff_threshold}, "
                       f"max_cached_steps={cache_config.max_cached_steps}). The threshold may be "
                       "too strict, or steps_computation_mask may mark every step as compute."
                       f"{hint}")

  @staticmethod
  def _is_explicit_separate_cfg_fragment(fragment: BasicCacheConfig) -> bool:
    """Return whether a fragment explicitly sets ``enable_separate_cfg``.

    Fresh fragments (or fragments that set the field directly) count as explicit when the field
    is non-None. A config object already resolved by ``check_context_kwargs`` carries an inferred
    leftover value in ``enable_separate_cfg``; it only counts as explicit here if the caller changed
    that value after inference.

    :param fragment: Incoming ``cache_config`` fragment from refresh or ParamsModifier.
    :returns: True when the fragment explicitly requests an ``enable_separate_cfg`` value.
    """
    value = fragment.enable_separate_cfg
    if value is None:
      return False
    if not getattr(fragment, "_separate_cfg_explicit", True):
      inferred = getattr(fragment, "_separate_cfg_inferred", None)
      return inferred is not None and value != inferred
    return True

  @classmethod
  def _modify_context_params(
    cls,
    new_context_kwargs: Dict[str, Any],
    old_context_kwargs: Dict[str, Any],
  ) -> Dict[str, Any]:
    modified_context_kwargs = copy.deepcopy(old_context_kwargs)
    if "cache_config" in new_context_kwargs:
      new_cache_config = new_context_kwargs.get("cache_config", None)
      # Modify cache_config
      if new_cache_config is not None:
        assert isinstance(new_cache_config,
                          BasicCacheConfig), (f"cache_config must be BasicCacheConfig, but got "
                                              f"{type(new_cache_config)}.")
        current_config = modified_context_kwargs.get("cache_config", None)
        if current_config is not None and new_cache_config.mode is not None:
          current_mode = current_config.mode or "v1"
          requested_mode = normalize_cache_mode(new_cache_config.mode)
          if requested_mode != current_mode:
            raise ValueError(f"Cannot change cache mode from {current_mode} to {requested_mode} "
                             "through refresh_context or ParamsModifier. Call disable_cache and "
                             "enable_cache again to reinstall the block wrappers.")
        if current_config is None:
          merged_config = copy.deepcopy(new_cache_config)
          if cls._is_explicit_separate_cfg_fragment(new_cache_config):
            merged_config._separate_cfg_explicit = True
          modified_context_kwargs["cache_config"] = merged_config
        else:
          assert isinstance(current_config,
                            BasicCacheConfig), (f"cache_config must be BasicCacheConfig, but got "
                                                f"{type(current_config)}.")
          fragment_fields = new_cache_config.as_dict()
          if (getattr(new_cache_config, "_steps_mask_derived_policy", None) is not None
              and new_cache_config.steps_computation_mask_policy is not None):
            # A policy-derived mask belongs to the fragment's own `num_inference_steps`; drop it
            # together with the target's mask and provenance so the merged config regenerates the
            # mask from the merged policy and step count.
            fragment_fields.pop("steps_computation_mask", None)
            current_config.steps_computation_mask = None
            current_config._steps_mask_derived_policy = None
          current_config.update(
            comm_group=new_cache_config.comm_group,
            **fragment_fields,
          )
          # Explicit fragment values mark the merged config explicit; an inferred leftover value
          # merged into the target overwrites enable_separate_cfg and stays inference-derived.
          if cls._is_explicit_separate_cfg_fragment(new_cache_config):
            current_config._separate_cfg_explicit = True
          elif new_cache_config.enable_separate_cfg is not None:
            current_config._separate_cfg_explicit = False
            current_config._separate_cfg_inferred = current_config.enable_separate_cfg
    # Modify calibrator_config (a `ParamsModifier` may carry `calibrator_config` alone)
    new_calibrator_config = new_context_kwargs.get("calibrator_config", None)
    if new_calibrator_config is not None:
      assert isinstance(new_calibrator_config,
                        CalibratorConfig), (f"calibrator_config must be CalibratorConfig, but got "
                                            f"{type(new_calibrator_config)}.")
      if modified_context_kwargs.get("calibrator_config", None) is None:
        modified_context_kwargs["calibrator_config"] = new_calibrator_config
      else:
        assert isinstance(
          modified_context_kwargs["calibrator_config"],
          CalibratorConfig), (f"calibrator_config must be CalibratorConfig, but got "
                              f"{type(modified_context_kwargs['calibrator_config'])}.")
        modified_context_kwargs["calibrator_config"].update(**new_calibrator_config.as_dict())
    return modified_context_kwargs

  @classmethod
  def _config_messages(cls, logging: bool = True, **contexts_kwargs):
    cache_config: BasicCacheConfig = contexts_kwargs.get("cache_config", None)
    calibrator_config: CalibratorConfig = contexts_kwargs.get("calibrator_config", None)
    message = ""
    if cache_config is not None:
      message = f"Collected Context Config: {cache_config.strify()}"
      if calibrator_config is not None:
        message += f", Calibrator Config: {calibrator_config.strify(details=True)}"
      else:
        message += ", Calibrator Config: None"
    if logging:
      logger.info(message)
    return message

  @classmethod
  def mock_blocks(
    cls,
    block_adapter: BlockAdapter,
    contexts_kwargs: List[Dict],
  ) -> List[torch.nn.Module]:

    BlockAdapter.assert_normalized(block_adapter)
    if block_adapter.patch_functor is not None:
      targets = (block_adapter.transformer
                 if isinstance(block_adapter.transformer, list) else [block_adapter.transformer])
      if any(not getattr(transformer, "_is_patched", False) for transformer in targets):
        block_adapter.apply_patch_functor("v1")

    # Apply cache on transformer: mock cached transformer blocks
    for (
        unified_blocks,
        transformer,
        blocks_name,
        unique_blocks_name,
        dummy_blocks_names,
    ) in zip(
        cls.collect_unified_blocks(
          block_adapter,
          contexts_kwargs,
        ),
        block_adapter.transformer,
        block_adapter.blocks_name,
        block_adapter.unique_blocks_name,
        block_adapter.dummy_blocks_names,
    ):
      if getattr(transformer, "_is_cached", False):
        # Already wired, e.g. only some transformers of the adapter were released.
        continue
      cls.mock_transformer(
        unified_blocks,
        transformer,
        blocks_name,
        unique_blocks_name,
        dummy_blocks_names,
        block_adapter,
      )

    return block_adapter.transformer

  @classmethod
  def mock_transformer(
    cls,
    unified_blocks: Dict[str, torch.nn.ModuleList],
    transformer: torch.nn.Module,
    blocks_name: List[str],
    unique_blocks_name: List[str],
    dummy_blocks_names: List[str],
    block_adapter: BlockAdapter,
  ) -> torch.nn.Module:
    dummy_blocks = torch.nn.ModuleList()

    original_forward = transformer.forward

    assert isinstance(dummy_blocks_names, list)

    if _accelerate_is_availble:
      _hf_hook: Optional[hooks.ModelHook] = None
      if getattr(transformer, "_hf_hook", None) is not None:
        _hf_hook = transformer._hf_hook  # hooks from accelerate.hooks
        if hasattr(transformer, "_old_forward"):
          logger.warning("_hf_hook is not None, so, we have to re-direct transformer's "
                         f"original_forward({id(original_forward)}) to transformer's "
                         f"_old_forward({id(transformer._old_forward)})")
          original_forward = transformer._old_forward
    else:
      _hf_hook = None

    # TODO: remove group offload hooks the re-apply after cache applied.
    # hooks = _diffusers_hook.hooks.copy(); _diffusers_hook.hooks.clear()
    # re-apply hooks to transformer after cache applied.
    # from diffusers.hooks.hooks import HookFunctionReference, HookRegistry
    # from diffusers.hooks.group_offloading import apply_group_offloading
    context_manager: ContextManager = block_adapter.pipe._context_manager
    assert isinstance(context_manager, ContextManager._supported_managers)
    # NOTE: Also assign context manager to transformer for transformer-only case
    transformer._context_manager = context_manager  # instance level
    transformer._context_names = unique_blocks_name  # instance level

    def _patch_blocks(stack: ExitStack, owner: torch.nn.Module, name: str, value: Any):
      # A stack nested in an `nn.ModuleDict` is addressed by a dotted path (e.g.
      # `mode_blocks.image`), which `patch.object` rejects because it treats the whole string as one
      # attribute. Resolve the parent module and patch the leaf instead.
      parent: Any = owner
      leaf = name
      if "." in name:
        parent_name, _, leaf = name.rpartition(".")
        for part in parent_name.split("."):
          if isinstance(parent, torch.nn.ModuleDict):
            parent = parent[part]
          else:
            parent = getattr(parent, part)

      modules = getattr(parent, "_modules", None)
      if modules is None or leaf not in modules:
        stack.enter_context(unittest.mock.patch.object(parent, leaf, value))
        return

      # `patch.object` on an `nn.Module` child deletes and re-adds the entry, which rotates the
      # parent's `_modules` order. A transformer that iterates a multi-key `ModuleDict` would then
      # run its modes in a different order, and `state_dict()` keys would move. Overwriting the
      # entry in place keeps the order and is restored on exit.
      original = modules[leaf]
      modules[leaf] = value
      stack.callback(modules.__setitem__, leaf, original)

    def new_forward(self, *args, **kwargs):
      with ExitStack() as stack:
        for name, context_name in zip(
            blocks_name,
            unique_blocks_name,
        ):
          _patch_blocks(stack, self, name, unified_blocks[context_name])
        for dummy_name in dummy_blocks_names:
          _patch_blocks(stack, self, dummy_name, dummy_blocks)
        outputs = original_forward(*args, **kwargs)
        context_manager.softcache_record_outputs(outputs)

        if context_manager.persistent_context and context_manager.is_pre_refreshed():
          cls.apply_stats_hooks(block_adapter)
          cls._warn_zero_cache(block_adapter, context_manager, only_when_run_finished=True)

      return outputs

    def new_forward_with_hf_hook(self, *args, **kwargs):
      if context_manager.softcache_is_padded_step():
        # dt=0 padding after a SoftCache jump: the sampler ignores this output, so skip all
        # compute and every cache counter, and hand back the previous call's output object. This
        # runs before the offload hook, which would otherwise move the weights for nothing.
        context_manager.softcache_stats["padded_calls"] += 1
        return context_manager.softcache_last_outputs()
      # Compatible with model cpu offload
      if _hf_hook is not None and hasattr(_hf_hook, "pre_forward"):
        args, kwargs = _hf_hook.pre_forward(self, *args, **kwargs)

      outputs = new_forward(self, *args, **kwargs)

      if _hf_hook is not None and hasattr(_hf_hook, "post_forward"):
        outputs = _hf_hook.post_forward(self, outputs)

      return outputs

    # NOTE: Still can't fully compatible with group offloading
    patched_forward = functools.partial(new_forward_with_hf_hook, transformer)
    # Keep the original forward signature discoverable. Modular pipelines (e.g. FLUX.3) build the
    # transformer kwargs by inspecting `transformer.forward`, which would otherwise collapse into
    # `(*args, **kwargs)` after the patch and silently drop required inputs like `img_ids`.
    try:
      patched_forward.__signature__ = inspect.signature(original_forward)
    except (TypeError, ValueError) as e:
      logger.debug(f"Failed to preserve the forward signature: {e}")
    transformer.forward = functools.update_wrapper(patched_forward, new_forward_with_hf_hook)

    transformer._original_forward = original_forward
    transformer._cache_dit_cached_forward = transformer.forward
    transformer._is_cached = True

    # Releasing the cache takes the auto adapter's probe guard with it, so wiring the cache again
    # has to bring it back; otherwise a per-layer switch the probe never saw would freeze silently.
    reinstall = getattr(block_adapter, "reinstall_probe_guards", None)
    if callable(reinstall):
      reinstall()

    # Remember the module that was actually wired: `disable_cache(pipe)` walks the canonical
    # pipeline attributes, which miss a nested stack or a transformer registered under another
    # name. This adds no reference of its own: the adapter wired around the module holds it for
    # exactly as long as the cache is installed.
    wired_transformers = block_adapter.pipe.__dict__.setdefault("_cache_dit_cached_transformers",
                                                                [])
    if all(wired is not transformer for wired in wired_transformers):
      wired_transformers.append(transformer)

    return transformer

  @classmethod
  def collect_unified_blocks(
    cls,
    block_adapter: BlockAdapter,
    contexts_kwargs: List[Dict],
  ) -> List[Dict[str, torch.nn.ModuleList]]:

    BlockAdapter.assert_normalized(block_adapter)

    total_cached_blocks: List[Dict[str, torch.nn.ModuleList]] = []
    assert hasattr(block_adapter.pipe, "_context_manager")
    assert isinstance(
      block_adapter.pipe._context_manager,
      ContextManager._supported_managers,
    )

    for i in range(len(block_adapter.transformer)):

      unified_blocks_bind_context = {}
      for j in range(len(block_adapter.blocks[i])):
        cache_config: BasicCacheConfig = contexts_kwargs[i * len(block_adapter.blocks[i]) +
                                                         j]["cache_config"]
        unified_blocks_bind_context[block_adapter.unique_blocks_name[i][j]] = (
          torch.nn.ModuleList([
            UnifiedBlocks(
              # 0. Transformer blocks configuration
              block_adapter.blocks[i][j],
              transformer=block_adapter.transformer[i],
              forward_pattern=block_adapter.forward_pattern[i][j],
              check_forward_pattern=block_adapter.check_forward_pattern,
              check_num_outputs=block_adapter.check_num_outputs,
              # 1. Cache context configuration
              cache_prefix=block_adapter.blocks_name[i][j],
              cache_context=block_adapter.unique_blocks_name[i][j],
              context_manager=block_adapter.pipe._context_manager,
              cache_type=cache_config.cache_type,
            )
          ]))

      total_cached_blocks.append(unified_blocks_bind_context)

    return total_cached_blocks

  @classmethod
  def apply_params_hooks(
    cls,
    block_adapter: BlockAdapter,
    contexts_kwargs: List[Dict],
    *,
    set_pipe_kwargs: bool = True,
  ):
    """Attach the per-context parameters to the pipeline and to every wired transformer.

    :param block_adapter: Normalized adapter whose modules receive the parameters.
    :param contexts_kwargs: Per-context keyword arguments, in adapter order.
    :param set_pipe_kwargs: Whether to (re)write the pipeline-level parameters; a pipeline that
        keeps its context already carries the ones in effect.
    """

    if set_pipe_kwargs:
      block_adapter.pipe._context_kwargs = contexts_kwargs[0]

    pipe_manager = getattr(block_adapter.pipe, "_context_manager", None)
    params_shift = 0
    for i in range(len(block_adapter.transformer)):

      transformer = block_adapter.transformer[i]
      blocks = block_adapter.blocks[i]
      # A transformer that stays wired to the manager of another adapter keeps running that
      # one's configuration, so the parameters reported for it are left alone.
      foreign_manager = (getattr(transformer, "_context_manager", None) is not None
                         and transformer._context_manager is not pipe_manager)
      if not foreign_manager:
        transformer._forward_pattern = block_adapter.forward_pattern
        transformer._has_separate_cfg = block_adapter.has_separate_cfg
        transformer._context_kwargs = contexts_kwargs[params_shift]

        for j in range(len(blocks)):
          blocks[j]._forward_pattern = block_adapter.forward_pattern[i][j]
          blocks[j]._context_kwargs = contexts_kwargs[params_shift + j]

      params_shift += len(blocks)

  @classmethod
  @torch.compiler.disable
  def apply_stats_hooks(
    cls,
    block_adapter: BlockAdapter,
  ):
    from ..cache_blocks import (
      apply_stats, )

    context_manager = block_adapter.pipe._context_manager

    for i in range(len(block_adapter.transformer)):
      apply_stats(
        block_adapter.transformer[i],
        cache_context=block_adapter.unique_blocks_name[i][-1],
        context_manager=context_manager,
      )
      installer = getattr(block_adapter.transformer[i], "_cache_dit_v2_installer", None)
      if installer is not None:
        for coordinator in installer.coordinators:
          stats = ", ".join(f"{key}={value}" for key, value in coordinator.stats().items())
          logger.info(f"Cache V2 Stats: {block_adapter.transformer[i].__class__.__name__}, "
                      f"context={coordinator.context_name}, {stats}")
      for blocks, unique_name in zip(
          block_adapter.blocks[i],
          block_adapter.unique_blocks_name[i],
      ):
        apply_stats(
          blocks,
          cache_context=unique_name,
          context_manager=context_manager,
        )

  @classmethod
  def maybe_release_hooks(
    cls,
    pipe_or_adapter: Union[
      DiffusionPipeline,
      BlockAdapter,
      torch.nn.Module,  # Transformer-only
    ],
  ):
    # release model hooks
    def _release_blocks_hooks(blocks):
      return

    def _release_transformer_hooks(transformer):
      from ...ray import disable_ray_module_parallelism

      disable_ray_module_parallelism(transformer)
      # The auto adapter's probe guard refuses forwards that turn on an argument the probe never
      # exercised. Once the cache is off the loop runs every layer again, so keeping the guard
      # would refuse a forward that is now correct.
      for handle in getattr(transformer, "_cache_dit_probe_guards", []):
        handle.remove()
      if hasattr(transformer, "_cache_dit_probe_guards"):
        del transformer._cache_dit_probe_guards
      installer = getattr(transformer, "_cache_dit_v2_installer", None)
      if installer is not None:
        installer.release()
      if hasattr(transformer, "_cache_dit_cache_mode"):
        del transformer._cache_dit_cache_mode
      if hasattr(transformer, "_original_forward"):
        original_forward = transformer._original_forward
        cached_forward = getattr(transformer, "_cache_dit_cached_forward", None)
        registry = getattr(transformer, "_cache_dit_hook", None)
        # CP may have wrapped the cached forward at the transformer root.
        # Splice out just that cached callable, keeping CP split/gather hooks.
        restored_in_chain = False
        if getattr(transformer, "_cache_dit_preserve_model_parallel",
                   False) and registry is not None:
          for fn_ref in registry._fn_refs:
            if fn_ref.forward is cached_forward:
              fn_ref.forward = original_forward
              restored_in_chain = True
              break
        if not restored_in_chain:
          transformer.forward = (original_forward.__get__(transformer) if hasattr(
            original_forward, "__get__") else original_forward)
        del transformer._original_forward
      if hasattr(transformer, "_cache_dit_cached_forward"):
        del transformer._cache_dit_cached_forward
      if hasattr(transformer, "_is_cached"):
        del transformer._is_cached
      if hasattr(transformer, "_context_manager"):
        context_manager = transformer._context_manager
        if isinstance(context_manager, ContextManager._supported_managers):
          context_manager.clear_contexts()
        try:
          del transformer._context_manager
        except Exception:
          pass
      if hasattr(transformer, "_context_names"):
        del transformer._context_names

    def _release_pipeline_hooks(pipe):
      from ...ray import disable_ray_pipeline_parallelism

      disable_ray_pipeline_parallelism(pipe)
      pipeline_cls = pipe.__class__
      installed = pipeline_cls.__dict__.get("__call__", None)
      wrapper = getattr(pipe, "__dict__", {}).get("_cache_dit_call_wrapper", None)
      if wrapper is not None:
        # Only the instance that installed the per-call wrapper may unlink it.
        del pipe._cache_dit_call_wrapper
        wrapper._cache_dit_call_released = True
        if installed is wrapper:
          pipeline_cls.__call__ = _skip_released_calls(wrapper._cache_dit_call_original)
        else:
          _unlink_call_wrapper(pipeline_cls, wrapper)
      elif (getattr(pipeline_cls, "_original_call", None) is not None
            and not _chain_has_sync_wrapper(pipeline_cls)):
        # A `create_context` override in a downstream framework installs its own wrapper
        # without the instance anchor and only records `_original_call`. Restore from that slot
        # as before, but never above one of cache-dit's per-call wrappers: an instance that was
        # never enabled, or a repeated release, must not touch a wrapper another instance runs.
        pipeline_cls.__call__ = _skip_released_calls(pipeline_cls._original_call)
      if hasattr(pipe, "_context_manager"):
        context_manager = pipe._context_manager
        if isinstance(context_manager, ContextManager._supported_managers):
          context_manager.clear_contexts()
        del pipe._context_manager
      # The contexts kept for a re-wiring belong to the installation that just ended.
      getattr(pipe, "__dict__", {}).pop("_cache_dit_kept_contexts", None)
      cls._settle_class_call(pipeline_cls)

    cls.release_hooks(
      pipe_or_adapter,
      _release_blocks_hooks,
      _release_transformer_hooks,
      _release_pipeline_hooks,
    )

    # release params hooks
    def _release_blocks_params(blocks):
      if hasattr(blocks, "_forward_pattern"):
        del blocks._forward_pattern
      if hasattr(blocks, "_context_kwargs"):
        del blocks._context_kwargs

    def _release_transformer_params(transformer):
      if hasattr(transformer, "_forward_pattern"):
        del transformer._forward_pattern
      if hasattr(transformer, "_has_separate_cfg"):
        del transformer._has_separate_cfg
      if hasattr(transformer, "_context_kwargs"):
        del transformer._context_kwargs
      for blocks in BlockAdapter.find_blocks(transformer):
        _release_blocks_params(blocks)

    def _release_pipeline_params(pipe):
      if hasattr(pipe, "_context_kwargs"):
        del pipe._context_kwargs

    cls.release_hooks(
      pipe_or_adapter,
      _release_blocks_params,
      _release_transformer_params,
      _release_pipeline_params,
    )

    # maybe release cache stats
    from ..cache_blocks import remove_stats

    cls.release_hooks(
      pipe_or_adapter,
      remove_stats,
      remove_stats,
      remove_stats,
    )

    # Keep `disable_cache` at its bookkeeping-only parallelism cleanup: only an explicit
    # `remove_parallelism_stats()` undoes TP weight sharding so shutting the cache off never
    # gathers DTensor shards or rewrites weight layouts.
    from ...distributed import remove_parallelism_stats

    def _release_parallelism_stats(module):
      return remove_parallelism_stats(module, release_overlap=False, restore_parallelism=False)

    cls.release_hooks(
      pipe_or_adapter,
      _release_parallelism_stats,
      _release_parallelism_stats,
      _release_parallelism_stats,
    )

    # maybe release quantization stats
    from ...quantization import remove_quantization_stats

    cls.release_hooks(
      pipe_or_adapter,
      remove_quantization_stats,
      remove_quantization_stats,
      remove_quantization_stats,
    )

    # The transformer anchor was needed by every pass above; nothing refers to it anymore.
    pipe = resolve_pipe(pipe_or_adapter)
    if pipe is not None:
      getattr(pipe, "__dict__", {}).pop("_cache_dit_cached_transformers", None)

  @classmethod
  def _settle_class_call(cls, pipeline_cls: type):
    """Bring the class-level bookkeeping in line with the wrappers still installed.

    `_is_cached` and `_original_call` belong to the class. The flags may only go once no
    instance of it runs a cache anymore, and `_original_call` may be the wrapper of an instance
    released in the meantime: with two instances it is the call the later one wrapped, i.e. the
    earlier instance's wrapper, which would keep that pipeline alive from the class dict.

    :param pipeline_cls: Pipeline class whose own attributes are settled.
    """

    original_call = pipeline_cls.__dict__.get("_original_call", None)
    if original_call is not None:
      target = _skip_released_calls(original_call)
      if target is not original_call:
        pipeline_cls._original_call = target
    if not _has_live_call_wrapper(pipeline_cls):
      for attribute in ("_original_call", "_is_cached"):
        if attribute in pipeline_cls.__dict__:
          delattr(pipeline_cls, attribute)

  @classmethod
  def settle_call_chain(
    cls,
    pipe_or_adapter: Union[
      DiffusionPipeline,
      BlockAdapter,
      torch.nn.Module,  # Transformer-only
    ],
  ):
    """Drop what the releases left on the `__call__` chain of the pipeline class.

    Runs once every wrapper of the pipeline could be released, the deferred one included. The head
    of the chain may then still be a wrapper an earlier release marked as released, which keeps the
    pipeline it closed over alive, and the class-level flags may have outlived the wrapper that
    needed them.

    :param pipe_or_adapter: Pipeline or adapter that was just released.
    """

    pipe = resolve_pipe(pipe_or_adapter)
    if pipe is None:
      return
    pipeline_cls = pipe.__class__
    installed = pipeline_cls.__dict__.get("__call__", None)
    target = _skip_released_calls(installed)
    if target is not installed:
      pipeline_cls.__call__ = target
    cls._settle_class_call(pipeline_cls)

  @classmethod
  def release_hooks(
    cls,
    pipe_or_adapter: Union[
      DiffusionPipeline,
      BlockAdapter,
    ],
    _release_blocks: Optional[Callable] = None,
    _release_transformer: Optional[Callable] = None,
    _release_pipeline: Optional[Callable] = None,
  ):
    if is_pipeline(pipe_or_adapter):
      pipe = pipe_or_adapter
      transformers = [transformer for _, transformer in iter_transformer_modules(pipe)]
      # Read before `_release_pipeline` runs. The anchor only supplements the canonical walk
      # with the transformers cache-dit wired under a nested stack or a non-canonical name,
      # and every release pass has to reach them.
      for transformer in getattr(pipe, "__dict__", {}).get("_cache_dit_cached_transformers", []):
        if all(transformer is not wired for wired in transformers):
          transformers.append(transformer)
      if _release_pipeline is not None:
        _release_pipeline(pipe)
      for transformer in transformers:
        if _release_transformer is not None:
          _release_transformer(transformer)
    elif isinstance(pipe_or_adapter, BlockAdapter):
      adapter = pipe_or_adapter
      BlockAdapter.assert_normalized(adapter)
      if _release_pipeline is not None:
        _release_pipeline(adapter.pipe)
      for transformer in BlockAdapter.flatten(adapter.transformer):
        if _release_transformer is not None:
          _release_transformer(transformer)
      for blocks in BlockAdapter.flatten(adapter.blocks):
        if _release_blocks is not None:
          _release_blocks(blocks)
    elif isinstance(pipe_or_adapter, torch.nn.Module):
      transformer = pipe_or_adapter
      if _release_transformer is not None:
        _release_transformer(transformer)
      for blocks in BlockAdapter.find_blocks(transformer):
        if _release_blocks is not None:
          _release_blocks(blocks)

  @classmethod
  def maybe_refresh_context(
    cls,
    transformer: torch.nn.Module,
    **force_refresh_kwargs,
  ):
    verbose = force_refresh_kwargs.pop("verbose", False)
    # Get context manager from transformer
    if not hasattr(transformer, "_context_manager"):
      logger.warning(
        "Transformer has no attribute '_context_manager', skip refreshing cache context.")
      return
    context_manager: ContextManager = transformer._context_manager
    assert isinstance(context_manager, ContextManager._supported_managers)
    if not context_manager.persistent_context:
      logger.warning(
        "Transformer's context manager is not persistent, skip refreshing cache context.")
      return
    context_names: List[str] = getattr(transformer, "_context_names", [])
    if not context_names:
      logger.warning("Transformer has no attribute '_context_names' or it's empty, "
                     "skip refreshing cache context.")
      return

    from ..cache_contexts import CachedContext
    from ..v2.coordinator import validate_cache_v2_config

    installer = getattr(transformer, "_cache_dit_v2_installer", None)
    v2_stacks = ({
      c.context_name: (c.num_blocks, c.blocks_name)
      for c in installer.coordinators
    } if installer is not None else {})

    # Stage 1: merge, validate and construct every replacement without touching registered
    # contexts, buffers or pointers. Any merge error, invalid v2 Fn/Bn or SoftCache config, or
    # `CachedContext.__post_init__` failure leaves all old contexts untouched.
    built = []
    for context_name in context_names:
      old_context = context_manager.get_context(context_name)
      old_init_kwargs = getattr(old_context, "_init_kwargs", {})  # type: dict
      new_init_kwargs = cls._modify_context_params(
        force_refresh_kwargs,
        old_init_kwargs,
      )
      new_init_kwargs["name"] = context_name
      new_cache_config = new_init_kwargs.get("cache_config", None)
      if new_cache_config is not None and context_name in v2_stacks:
        num_blocks, blocks_name = v2_stacks[context_name]
        validate_cache_v2_config(new_cache_config, num_blocks, blocks_name)
      new_context = CachedContext(**new_init_kwargs)
      new_context._init_args = ()
      new_context._init_kwargs = dict(new_init_kwargs)
      built.append((context_name, old_context, new_init_kwargs, new_context))

    # Stage 2: all validation and construction already succeeded; commit registrations.
    for context_name, _, _, new_context in built:
      context_manager._cached_context_manager[context_name] = new_context
    for context_name, old_context, new_init_kwargs, _ in built:
      old_context.clear_buffers()
      _repoint_current_context(context_manager, context_name)
      if verbose:
        logger.info(f"✅ Refreshed cache context: {context_name}, "
                    f"{cls._config_messages(logging=False, **new_init_kwargs)}")
      # reset _context_kwargs for transformer
      if hasattr(transformer, "_context_kwargs"):
        # Will overwrite the _context_kwargs by last context kwargs.
        # Only used for strify utilization.
        transformer._context_kwargs = new_init_kwargs
