"""Lifecycle tests for the cache-dit wiring: enable, release, re-enable and refresh.

The cache lives partly on the pipeline class (`__call__`) and partly on instances (the context
manager, the mocked transformer). These tests pin the ownership rules that keep sibling instances,
downstream `CachedAdapter` subclasses and repeated enable/disable cycles from crashing, or from
silently leaving the cache disabled.
"""
import argparse
import functools
import importlib.util
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import types
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

import cache_dit
from cache_dit import (
  BlockAdapter,
  DBCacheConfig,
  DMDCalibratorConfig,
  ForwardPattern,
  ParamsModifier,
  ResidualMotionCalibratorConfig,
)
from cache_dit.caching.cache_adapters import cache_adapter as cache_adapter_module
from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter
from cache_dit.caching.cache_blocks.pattern_utils import apply_stats
from cache_dit.summary import _summary, logger as summary_logger
from cache_dit.caching.cache_contexts.calibrators import (
  BRACECalibratorConfig,
  BeziCastCalibratorConfig,
  FoCaCalibratorConfig,
  HiCacheCalibratorConfig,
  SVDCalibratorConfig,
  TaylorSeerCalibratorConfig,
)
from cache_dit.caching.cache_contexts.context_manager import ContextManager
from cache_dit.caching.v2.contracts import V2Contract
from utils import (
  RandPipeline,
  RandPipelineOutput,
  RandTransformer2DModel_Pattern_0_1_2,
  RandTransformer2DModel_Pattern_3_4_5,
)

# With `max_warmup_steps=1` and identical inputs every step, step 0 computes (nothing to reuse
# yet) and steps 1..3 are cached.
CACHED_STEPS = [1, 2, 3]
# V1 full steps run all four blocks and cached steps only Fn; v2 hooks observe every dispatch.
FULL_STEP_CALLS = 4
CACHED_STEP_CALLS = 1
NUM_BLOCKS = 4
STEPS = 4


class _ScaleBlock(torch.nn.Module):
  """Deterministic Pattern_0 block, so equal inputs give bit-equal outputs."""

  def __init__(self, with_norm: bool = False):
    super().__init__()
    if with_norm:
      # SoftCache reads its probe from the first block's `norm1`.
      self.norm1 = torch.nn.Identity()

  def forward(self, hidden_states, encoder_hidden_states, *args, **kwargs):
    if hasattr(self, "norm1"):
      hidden_states = self.norm1(hidden_states)
    return hidden_states * 0.7, encoder_hidden_states * 0.7


class _RampPipeline(RandPipeline):
  """Pipeline whose transformer input grows by 10% every step.

  Consecutive Fn residuals then differ by a relative 0.1..0.08, so a threshold of 0.05 never
  caches while 0.3 does.
  """

  def __call__(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    num_inference_steps: int = STEPS,
    return_dict: bool = True,
  ):
    noise_pred = None
    for step in range(num_inference_steps):
      scale = 1.0 + 0.1 * step
      noise_pred = self.transformer(
        hidden_states=hidden_states * scale,
        encoder_hidden_states=encoder_hidden_states * scale,
        return_dict=False,
      )
    return RandPipelineOutput(sample=noise_pred)


class _InnerStack(torch.nn.Module):
  """A block stack nested inside the module the pipeline exposes as `transformer`."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(NUM_BLOCKS))

  def forward(self, hidden_states, *args, **kwargs):
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states, *args, **kwargs)
    return hidden_states


class _OuterModule(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.inner = _InnerStack()

  def forward(self, hidden_states, **kwargs):
    kwargs.pop("encoder_hidden_states", None)
    kwargs.pop("return_dict", None)
    return self.inner(hidden_states=hidden_states, **kwargs)


class _NestedPipeline(RandPipeline):
  """Pipeline whose cached transformer (`transformer.inner`) is not a canonical attribute."""

  def __init__(self):
    self.is_pattern_0_1_2 = False
    self.transformer = _OuterModule()


class _DualStackModule(torch.nn.Module):
  """One transformer running two block stacks, the shape FLUX has without its dummy blocks."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = _blocks()
    self.single_transformer_blocks = _blocks()

  def forward(self, hidden_states, encoder_hidden_states, *args, **kwargs):
    for stack in (self.transformer_blocks, self.single_transformer_blocks):
      for block in stack:
        hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states)
    return hidden_states


class _DualStackPipeline(RandPipeline):

  def __init__(self):
    self.is_pattern_0_1_2 = False
    self.transformer = _DualStackModule()


class _LegacyForkAdapter(CachedAdapter):
  """Mirror of a downstream `create_context` override.

  vllm-omni's Bagel adapter installs its own wrapper on the pipeline class and only records
  `__class__._original_call`, with none of cache-dit's own bookkeeping, and returns the pipeline
  itself when the pipeline is already cached.
  """

  persistent_context = False

  @classmethod
  def create_context(
    cls,
    block_adapter: BlockAdapter,
    **context_kwargs,
  ):
    BlockAdapter.assert_normalized(block_adapter)

    if BlockAdapter.is_cached(block_adapter.pipe):
      return block_adapter.pipe

    context_kwargs = cls.check_context_kwargs(block_adapter, **context_kwargs)
    cache_config = context_kwargs["cache_config"]
    context_manager = ContextManager(
      name="legacy_fork",
      cache_type=cache_config.cache_type,
      persistent_context=cls.persistent_context,
    )
    flatten_contexts, contexts_kwargs = cls.modify_context_params(block_adapter, **context_kwargs)

    block_adapter.pipe._context_manager = context_manager

    if cls.persistent_context:
      for context_name, context_kwargs in zip(flatten_contexts, contexts_kwargs):
        context_manager.reset_context(context_name, **context_kwargs)
    else:
      original_call = block_adapter.pipe.__class__.__call__

      @functools.wraps(original_call)
      def new_call(self, *args, **kwargs):
        with ExitStack() as stack:
          for context_name, context_kwargs in zip(flatten_contexts, contexts_kwargs):
            stack.enter_context(
              context_manager.enter_context(
                context_manager.reset_context(context_name, **context_kwargs), ))
          outputs = original_call(self, *args, **kwargs)
          cls.apply_stats_hooks(block_adapter)
          return outputs

      block_adapter.pipe.__class__.__call__ = new_call
      block_adapter.pipe.__class__._original_call = original_call
    block_adapter.pipe.__class__._is_cached = True

    cls.apply_params_hooks(block_adapter, contexts_kwargs)

    return flatten_contexts, contexts_kwargs


class _PersistentLegacyForkAdapter(_LegacyForkAdapter):
  """Same override around a persistent manager, which is entered by no wrapper at all."""

  persistent_context = True


class _TupleEarlyReturnForkAdapter(_LegacyForkAdapter):
  """Same as above, but early-returns the `(None, pipe)` shape cache-dit itself used to return."""

  @classmethod
  def create_context(cls, block_adapter: BlockAdapter, **context_kwargs):
    if BlockAdapter.is_cached(block_adapter.pipe):
      return None, block_adapter.pipe
    return super().create_context(block_adapter, **context_kwargs)


class _DelegatingForkAdapter(CachedAdapter):
  """An override that only adds the early return and leaves the installation to cache-dit.

  The installation is then cache-dit's own, per-call wrapper and context providers included, and the
  override still answers a later call for the cached pipeline with the pipeline itself.
  """

  @classmethod
  def create_context(cls, block_adapter: BlockAdapter, **context_kwargs):
    if BlockAdapter.is_cached(block_adapter.pipe):
      return block_adapter.pipe
    return super().create_context(block_adapter, **context_kwargs)


# Every shape of a `create_context` override that answers a cached pipeline with the pipeline.
FORKS = [_LegacyForkAdapter, _TupleEarlyReturnForkAdapter, _DelegatingForkAdapter]
# The entry points a re-wiring can come through: cache-dit's own, and each of those shapes.
ENTRIES = [
  pytest.param(cache_dit.enable_cache, id="native"),
  pytest.param(_LegacyForkAdapter.cachify, id="legacy-fork"),
  pytest.param(_TupleEarlyReturnForkAdapter.cachify, id="tuple-fork"),
  pytest.param(_DelegatingForkAdapter.cachify, id="delegating-fork"),
]


def _pipeline_cls(base=RandPipeline):
  # cache-dit patches `pipe.__class__.__call__`: every test needs a class of its own.
  return type("LifecyclePipeline", (base, ), {})


def _blocks(**kwargs):
  return torch.nn.ModuleList(_ScaleBlock(**kwargs) for _ in range(NUM_BLOCKS))


def _small_pipe(pipeline_cls, **kwargs):
  pipe = pipeline_cls(pattern=ForwardPattern.Pattern_0)
  pipe.transformer.transformer_blocks = _blocks(**kwargs)
  return pipe


def _adapter(pipe) -> BlockAdapter:
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )


def _fresh_adapter(pipe) -> BlockAdapter:
  """What `enable_cache(pipe)` gets from the registry: a new adapter with a new block list.

  A registered adapter builds its block list on every call (FLUX concatenates its two stacks), and
  the context names are derived from the identity of that list.
  """

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=torch.nn.ModuleList(pipe.transformer.transformer_blocks),
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_0,
  )


def _fresh_two_transformer_adapter(pipe, other, *, swapped=False) -> BlockAdapter:
  """A fresh adapter for two transformers, the second one last unless `swapped`."""

  transformers = [other, pipe.transformer] if swapped else [pipe.transformer, other]
  return BlockAdapter(
    pipe=pipe,
    transformer=transformers,
    blocks=[torch.nn.ModuleList(transformer.transformer_blocks) for transformer in transformers],
    blocks_name=["transformer_blocks", "transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
  )


def _fresh_dual_stack_adapter(pipe) -> BlockAdapter:
  """A fresh adapter for the two stacks of a `_DualStackPipeline`, with a configuration each."""

  transformer = pipe.transformer
  return BlockAdapter(
    pipe=pipe,
    transformer=transformer,
    blocks=[
      torch.nn.ModuleList(transformer.transformer_blocks),
      torch.nn.ModuleList(transformer.single_transformer_blocks),
    ],
    blocks_name=["transformer_blocks", "single_transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
    # The first stack starts caching one step later than the second, so a stack that ran on the
    # other's context shows in the number of blocks it executes.
    params_modifiers=[[
      ParamsModifier(cache_config=_config(max_warmup_steps=2)),
      ParamsModifier(cache_config=_config()),
    ]],
  )


def _config(**overrides) -> DBCacheConfig:
  values = dict(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    residual_diff_threshold=0.05,
    num_inference_steps=STEPS,
  )
  values.update(overrides)
  return DBCacheConfig(**values)


def _run(pipe, steps: int = STEPS) -> torch.Tensor:
  torch.manual_seed(0)
  with torch.no_grad():
    output = pipe(
      hidden_states=torch.ones(1, 4, 8),
      encoder_hidden_states=torch.ones(1, 4, 8),
      num_inference_steps=steps,
    )
  return output.sample


def _forward_steps(transformer, steps: int = STEPS) -> None:
  """Drive a transformer-only cache the way a sampling loop would."""

  torch.manual_seed(0)
  with torch.no_grad():
    for _ in range(steps):
      transformer(
        hidden_states=torch.ones(1, 4, 8),
        encoder_hidden_states=torch.ones(1, 4, 8),
        return_dict=False,
      )


@contextmanager
def _stack_call_counter(stack):
  """Count the forward calls of the blocks in a block stack."""

  calls = []
  handles = [
    block.register_forward_pre_hook(lambda module, args: calls.append(1)) for block in stack
  ]
  try:
    yield calls
  finally:
    for handle in handles:
      handle.remove()


@contextmanager
def _block_call_counter(transformer):
  """Count block forward hooks; v1 skips cached calls, while v2 hooks see every dispatch."""

  with _stack_call_counter(transformer.transformer_blocks) as calls:
    yield calls


def _expected_calls(cached_steps):
  return FULL_STEP_CALLS * (STEPS - len(cached_steps)) + CACHED_STEP_CALLS * len(cached_steps)


def _cached_steps(transformer) -> list:
  return list(getattr(transformer, "_cached_steps", []))


def _record_context_resets(manager) -> list:
  """Record every context reset; one pipeline call resets once per installed wrapper."""

  recorded = []
  original_reset = manager.reset_context

  def reset_context(*args, **kwargs):
    recorded.append(args[0] if args else kwargs.get("name"))
    return original_reset(*args, **kwargs)

  manager.reset_context = reset_context
  return recorded


def _transformer(num_blocks: int = NUM_BLOCKS,
                 pattern=ForwardPattern.Pattern_0) -> RandTransformer2DModel_Pattern_0_1_2:
  transformer = RandTransformer2DModel_Pattern_0_1_2(num_blocks=num_blocks, pattern=pattern)
  transformer.transformer_blocks = torch.nn.ModuleList(_ScaleBlock() for _ in range(num_blocks))
  return transformer


def _transformer_only(**config_overrides):
  """A transformer-only adapter: its fake pipeline holds a persistent context manager."""

  transformer = _transformer()
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )
  cache_dit.enable_cache(adapter, cache_config=_config(**config_overrides))
  return adapter, transformer


def _cache_dit_attributes(module) -> list:
  """Every `_cache_dit*` attribute of `module`: anchors included, whatever they are named."""

  return [name for name in vars(module) if name.startswith("_cache_dit")]


def _assert_fully_released(pipeline_cls, original_call, *pipes):
  assert pipeline_cls.__call__ is original_call
  # Set-style on purpose: an anchor that is renamed or added later has to fail here as well,
  # instead of slipping through a check for one particular name.
  assert not _cache_dit_attributes(pipeline_cls)
  assert "_original_call" not in pipeline_cls.__dict__
  assert "_is_cached" not in pipeline_cls.__dict__
  for pipe in pipes:
    assert not _cache_dit_attributes(pipe)
    assert not hasattr(pipe, "_context_manager")
    assert not hasattr(pipe.transformer, "_is_cached")


# R02: instance ownership of the class-level `__call__` patch.


def test_sibling_release_keeps_the_other_instance_cached():
  pipeline_cls = _pipeline_cls()
  original_call = pipeline_cls.__call__
  first = _small_pipe(pipeline_cls)
  second = _small_pipe(pipeline_cls)
  adapter_a = _adapter(first)
  config = _config()
  cache_dit.enable_cache(adapter_a, cache_config=config)
  cache_dit.enable_cache(_adapter(second), cache_config=config)
  manager_a = first._context_manager

  cache_dit.disable_cache(second)
  # Releasing the sibling must neither unlink this instance's wrapper nor clear the class flag.
  assert BlockAdapter.is_cached(adapter_a)
  resets = _record_context_resets(manager_a)
  with _block_call_counter(first.transformer) as calls:
    _run(first)
  assert _cached_steps(first.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  assert len(resets) == 1

  # Enabling the still-cached instance again is a no-op: same manager, still one wrapper.
  cache_dit.enable_cache(adapter_a, cache_config=config)
  assert first._context_manager is manager_a
  resets.clear()
  with _block_call_counter(first.transformer) as calls:
    _run(first)
  assert _cached_steps(first.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  assert len(resets) == 1

  cache_dit.disable_cache(first)
  _assert_fully_released(pipeline_cls, original_call, first, second)
  with _block_call_counter(first.transformer) as calls:
    uncached = _run(first)
  assert len(calls) == _expected_calls([])
  with _block_call_counter(second.transformer) as calls:
    assert torch.equal(_run(second), uncached)
  assert len(calls) == _expected_calls([])


def test_sibling_release_in_reverse_order_restores_the_original_call():
  pipeline_cls = _pipeline_cls()
  original_call = pipeline_cls.__call__
  first = _small_pipe(pipeline_cls)
  second = _small_pipe(pipeline_cls)
  adapter_a = _adapter(first)
  adapter_b = _adapter(second)
  config = _config()
  cache_dit.enable_cache(adapter_a, cache_config=config)
  cache_dit.enable_cache(adapter_b, cache_config=config)

  cache_dit.disable_cache(first)
  assert BlockAdapter.is_cached(adapter_b)
  with _block_call_counter(second.transformer) as calls:
    _run(second)
  assert _cached_steps(second.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)

  cache_dit.disable_cache(second)
  _assert_fully_released(pipeline_cls, original_call, first, second)
  with _block_call_counter(second.transformer) as calls:
    uncached = _run(second)
  assert len(calls) == _expected_calls([])
  assert torch.equal(_run(first), uncached)


def test_sibling_call_does_not_rebuild_the_other_instance_context():
  pipeline_cls = _pipeline_cls()
  first = _small_pipe(pipeline_cls)
  second = _small_pipe(pipeline_cls)
  cache_dit.enable_cache(_adapter(first), cache_config=_config())
  cache_dit.enable_cache(_adapter(second), cache_config=_config())

  with _block_call_counter(first.transformer) as calls:
    _run(second)

  # The sibling's wrapper must not run for another instance.
  assert calls == []
  assert first._context_manager._cached_context_manager == {}
  assert not hasattr(first.transformer, "_cached_steps")
  cache_dit.disable_cache(first)
  cache_dit.disable_cache(second)


def test_releasing_a_sibling_that_was_never_enabled_keeps_the_cache_installed():
  pipeline_cls = _pipeline_cls()
  original_call = pipeline_cls.__call__
  first = _small_pipe(pipeline_cls)
  adapter_a = _adapter(first)
  cache_dit.enable_cache(adapter_a, cache_config=_config())

  cache_dit.disable_cache(_small_pipe(pipeline_cls))

  assert BlockAdapter.is_cached(adapter_a)
  with _block_call_counter(first.transformer) as calls:
    _run(first)
  assert _cached_steps(first.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)

  cache_dit.disable_cache(first)
  _assert_fully_released(pipeline_cls, original_call, first)


def test_repeated_release_of_one_instance_keeps_the_others_cached():
  pipeline_cls = _pipeline_cls()
  original_call = pipeline_cls.__call__
  first, second, third = (_small_pipe(pipeline_cls) for _ in range(3))
  config = _config()
  for pipe in (first, second, third):
    cache_dit.enable_cache(_adapter(pipe), cache_config=config)

  cache_dit.disable_cache(second)
  cache_dit.disable_cache(second)
  # A released instance runs uncached while its siblings keep a wrapper on the very same class.
  with _block_call_counter(second.transformer) as calls:
    released = _run(second)
  assert len(calls) == _expected_calls([])
  assert not hasattr(second.transformer, "_cached_steps")

  for pipe in (first, third):
    with _block_call_counter(pipe.transformer) as calls:
      _run(pipe)
    assert _cached_steps(pipe.transformer) == CACHED_STEPS
    assert len(calls) == _expected_calls(CACHED_STEPS)

  for pipe in (third, first, second):
    cache_dit.disable_cache(pipe)
  _assert_fully_released(pipeline_cls, original_call, first, second, third)
  with _block_call_counter(first.transformer) as calls:
    uncached = _run(first)
  assert len(calls) == _expected_calls([])
  assert torch.equal(_run(third), uncached)
  assert torch.equal(released, uncached)


def test_releasing_a_sibling_lets_its_pipeline_be_collected():
  import gc
  import weakref

  pipeline_cls = _pipeline_cls()
  first = _small_pipe(pipeline_cls)
  second = _small_pipe(pipeline_cls)
  config = _config()
  cache_dit.enable_cache(_adapter(first), cache_config=config)
  cache_dit.enable_cache(_adapter(second), cache_config=config)
  reference = weakref.ref(first)

  cache_dit.disable_cache(first)
  del first
  gc.collect()

  # The sibling's wrapper no longer calls through the released one, so nothing on the class
  # holds the released pipeline (weights included) anymore.
  assert reference() is None
  with _block_call_counter(second.transformer) as calls:
    _run(second)
  assert _cached_steps(second.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  cache_dit.disable_cache(second)


def _cached_and_deferred_siblings(probe: bool):
  """A cached instance and an auto-deferred one of one class; the deferred wrapper is on top."""

  pipeline_cls = _pipeline_cls()
  cached = _small_pipe(pipeline_cls)
  deferred = _small_pipe(pipeline_cls)
  cache_dit.enable_cache(_adapter(cached), cache_config=_config())
  wrapper = pipeline_cls.__call__
  cache_dit.enable_cache(deferred, cache_config=_config(), auto=True)
  assert deferred._cache_dit_auto_adapter.cache_mode == "v2"
  if probe:
    _run(deferred)
    assert _cached_steps(deferred.transformer) == CACHED_STEPS
  return pipeline_cls, cached, deferred, wrapper


def _assert_cached_instance_untouched(pipeline_cls, cached, deferred, wrapper):
  # Releasing the deferred instance must neither unlink the cached instance's wrapper nor drop
  # the class flags that instance still runs with.
  assert pipeline_cls.__call__ is wrapper
  with _block_call_counter(cached.transformer) as calls:
    _run(cached)
  assert _cached_steps(cached.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  with _block_call_counter(deferred.transformer) as calls:
    _run(deferred)
  assert len(calls) == _expected_calls([])


@pytest.mark.parametrize("probe", [False, True], ids=["before-probe", "after-probe"])
def test_disabling_a_deferred_sibling_keeps_the_cached_instance_installed(probe):
  # `_pipeline_cls` has no `__call__` of its own: the inherited one is what a release restores.
  original_call = RandPipeline.__call__
  pipeline_cls, cached, deferred, wrapper = _cached_and_deferred_siblings(probe)

  cache_dit.disable_cache(deferred)

  _assert_cached_instance_untouched(pipeline_cls, cached, deferred, wrapper)
  cache_dit.disable_cache(cached)
  _assert_fully_released(pipeline_cls, original_call, cached, deferred)


def test_releasing_the_cached_sibling_first_still_ends_at_the_original_call():
  pipeline_cls, cached, deferred, wrapper = _cached_and_deferred_siblings(probe=True)

  cache_dit.disable_cache(cached)
  assert pipeline_cls.__call__ is not wrapper
  with _block_call_counter(deferred.transformer) as calls:
    _run(deferred)
  assert _cached_steps(deferred.transformer) == CACHED_STEPS
  # Auto defaults to v2: block hooks observe every dispatch, including cache-skipped forwards.
  assert len(calls) == FULL_STEP_CALLS * STEPS

  cache_dit.disable_cache(deferred)
  assert pipeline_cls.__call__ is RandPipeline.__call__
  assert not _cache_dit_attributes(pipeline_cls)
  assert not _cache_dit_attributes(deferred)
  for pipe in (cached, deferred):
    with _block_call_counter(pipe.transformer) as calls:
      _run(pipe)
    assert len(calls) == _expected_calls([])


def test_releasing_the_cached_sibling_before_the_deferred_one_ends_at_the_original_call():
  original_call = RandPipeline.__call__
  pipeline_cls, cached, deferred, wrapper = _cached_and_deferred_siblings(probe=True)

  cache_dit.disable_cache(cached)

  # The deferred instance keeps its own wrapper and keeps caching.
  with _block_call_counter(deferred.transformer) as calls:
    _run(deferred)
  assert _cached_steps(deferred.transformer) == CACHED_STEPS
  # Auto defaults to v2: block hooks observe every dispatch, including cache-skipped forwards.
  assert len(calls) == FULL_STEP_CALLS * STEPS

  cache_dit.disable_cache(deferred)
  # The deferred wrapper was installed above the cached instance's wrapper, so releasing it
  # hands that wrapper back: released by now, it must not remain the class `__call__`.
  assert pipeline_cls.__call__ is original_call
  assert not _cache_dit_attributes(pipeline_cls)
  for pipe in (cached, deferred):
    with _block_call_counter(pipe.transformer) as calls:
      _run(pipe)
    assert len(calls) == _expected_calls([])


def test_release_hooks_alone_settle_the_pipeline_class():
  # Downstream frameworks call this entry point directly instead of `disable_cache`.
  pipeline_cls = _pipeline_cls()
  original_call = pipeline_cls.__call__
  first = _small_pipe(pipeline_cls)
  second = _small_pipe(pipeline_cls)
  config = _config()
  cache_dit.enable_cache(_adapter(first), cache_config=config)
  cache_dit.enable_cache(_adapter(second), cache_config=config)

  CachedAdapter.maybe_release_hooks(first)
  CachedAdapter.maybe_release_hooks(second)

  _assert_fully_released(pipeline_cls, original_call, first, second)


# A lock rather than a red test: a lone legacy instance was released the same way before. The gate
# that keeps a legacy release off a cached sibling's wrapper is exercised by
# `test_releasing_a_sibling_that_was_never_enabled_keeps_the_cache_installed`.
def test_downstream_legacy_wrapper_is_still_released():
  pipeline_cls = _pipeline_cls()
  original_call = pipeline_cls.__call__
  pipe = _small_pipe(pipeline_cls)
  _LegacyForkAdapter.cachify(_adapter(pipe), cache_config=_config())
  _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS

  cache_dit.disable_cache(pipe)

  _assert_fully_released(pipeline_cls, original_call, pipe)
  with _block_call_counter(pipe.transformer) as calls:
    _run(pipe)
  assert len(calls) == _expected_calls([])


# R03: re-enabling after a partial release.


def test_reenable_after_a_transformer_release_rewires_the_transformer():
  pipeline_cls = _pipeline_cls()
  pipe = _small_pipe(pipeline_cls)
  adapter = _adapter(pipe)
  config = _config()
  cache_dit.enable_cache(adapter, cache_config=config)
  first = _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS

  cache_dit.disable_cache(pipe.transformer)
  cache_dit.enable_cache(adapter, cache_config=config)

  second = _run(pipe)
  assert torch.equal(second, first)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  cache_dit.disable_cache(pipe)


def test_reenable_through_a_fresh_adapter_after_a_transformer_release():
  """`enable_cache(pipe)` builds a new adapter on every call, and so new context names.

  The wrapper the pipeline keeps enters the contexts it was installed with, so the blocks wired
  again have to point at those names; with their own they would find no context and, step after
  step, silently skip the cache.
  """

  pipeline_cls = _pipeline_cls()
  pipe = _small_pipe(pipeline_cls)
  cache_dit.enable_cache(_fresh_adapter(pipe), cache_config=_config())
  first = _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS

  cache_dit.disable_cache(pipe.transformer)
  cache_dit.enable_cache(_fresh_adapter(pipe), cache_config=_config())

  with _block_call_counter(pipe.transformer) as calls:
    second = _run(pipe)
  assert torch.equal(second, first)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("entry", ENTRIES)
def test_reenable_with_other_block_groups_is_refused_after_a_transformer_release(entry):
  """What the cached pipeline keeps enters only the block groups it was enabled with."""

  pipeline_cls = _pipeline_cls()
  pipe = _small_pipe(pipeline_cls)
  entry(_fresh_adapter(pipe), cache_config=_config())
  _run(pipe)
  cache_dit.disable_cache(pipe.transformer)
  other = _transformer()

  with pytest.raises(ValueError, match="disable_cache"):
    entry(_fresh_two_transformer_adapter(pipe, other), cache_config=_config())

  # Nothing was wired for the refused call: the pipeline still runs, uncached ...
  with _block_call_counter(pipe.transformer) as calls:
    _run(pipe)
  assert len(calls) == _expected_calls([])
  # ... and the contexts it keeps still serve the block groups they were enabled for.
  entry(_fresh_adapter(pipe), cache_config=_config())
  with _block_call_counter(pipe.transformer) as calls:
    _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  cache_dit.disable_cache(pipe)
  cache_dit.disable_cache(other)


@pytest.mark.parametrize("entry", ENTRIES)
def test_reenable_with_the_same_block_groups_in_another_order_is_refused(entry):
  """As many block groups as before, but not in the same order: their contexts would be swapped.

  The released transformer would take the context of the one that stayed wired, and cache by its
  configuration.
  """

  pipeline_cls = _pipeline_cls()
  pipe = _small_pipe(pipeline_cls)
  other = _transformer()
  entry(_fresh_two_transformer_adapter(pipe, other), cache_config=_config())
  _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  cache_dit.disable_cache(pipe.transformer)

  with pytest.raises(ValueError, match="disable_cache"):
    entry(_fresh_two_transformer_adapter(pipe, other, swapped=True), cache_config=_config())

  with _block_call_counter(pipe.transformer) as calls:
    _run(pipe)
  assert len(calls) == _expected_calls([])
  cache_dit.disable_cache(pipe)
  cache_dit.disable_cache(other)


@pytest.mark.parametrize("entry", ENTRIES)
def test_reenable_through_a_fresh_adapter_reproduces_the_first_cached_output(entry):
  """On a pipeline whose steps differ, a cached run is told from a full one by its output.

  Every other fixture feeds the same input on every step, where reusing a residual and computing it
  give the same output, so an output comparison could not tell a hit from a miss there.
  """

  pipeline_cls = _pipeline_cls(_RampPipeline)
  uncached = _run(_small_pipe(pipeline_cls))

  pipe = _small_pipe(pipeline_cls)
  entry(_fresh_adapter(pipe), cache_config=_config(residual_diff_threshold=0.3))
  first = _run(pipe)
  cached_steps = _cached_steps(pipe.transformer)
  assert cached_steps
  assert not torch.equal(first, uncached)

  cache_dit.disable_cache(pipe.transformer)
  entry(_fresh_adapter(pipe), cache_config=_config(residual_diff_threshold=0.3))

  with _block_call_counter(pipe.transformer) as calls:
    second = _run(pipe)
  assert torch.equal(second, first)
  assert _cached_steps(pipe.transformer) == cached_steps
  assert len(calls) == _expected_calls(cached_steps)
  cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("entry", ENTRIES)
def test_reenable_through_a_fresh_adapter_keeps_each_stack_on_its_own_context(entry):
  """Two block groups of one transformer, each enabled with a configuration of its own.

  Both take the names of the installation, in its order: a stack left on a name of its own finds no
  context, and one put on the other's context caches by the other's configuration.
  """

  pipe = _DualStackPipeline()
  transformer = pipe.transformer
  entry(_fresh_dual_stack_adapter(pipe), cache_config=_config())
  _run(pipe)
  cache_dit.disable_cache(pipe.transformer)
  entry(_fresh_dual_stack_adapter(pipe), cache_config=_config())

  with _stack_call_counter(transformer.transformer_blocks) as late, \
      _stack_call_counter(transformer.single_transformer_blocks) as eager:
    _run(pipe)
  # The first stack caches steps 2 and 3, the second one steps 1 to 3.
  assert len(late) == _expected_calls([2, 3])
  assert len(eager) == _expected_calls(CACHED_STEPS)
  cache_dit.disable_cache(pipe)


def test_reenable_through_a_fresh_adapter_leaves_a_sibling_untouched():
  """The contexts a re-wiring takes are those of its own pipeline, never of another of its class.

  Only cache-dit's own entry can cache a sibling: the early return of a downstream override reads
  the class-level flag, which the first instance of a class sets for all of them.
  """

  pipeline_cls = _pipeline_cls()
  first, second = _small_pipe(pipeline_cls), _small_pipe(pipeline_cls)
  cache_dit.enable_cache(_fresh_adapter(first), cache_config=_config())
  second_adapter = _fresh_adapter(second)
  cache_dit.enable_cache(second_adapter, cache_config=_config())
  _run(first)
  _run(second)
  assert _cached_steps(first.transformer) == CACHED_STEPS
  assert _cached_steps(second.transformer) == CACHED_STEPS
  wired_second = second.transformer.forward
  names_second = list(second_adapter.unique_blocks_name[0])

  cache_dit.disable_cache(first.transformer)
  rewired = _fresh_adapter(first)
  cache_dit.enable_cache(rewired, cache_config=_config())

  assert rewired.unique_blocks_name[0] != names_second
  assert second_adapter.unique_blocks_name[0] == names_second
  assert second.transformer.forward is wired_second
  with _block_call_counter(first.transformer) as calls_first, \
      _block_call_counter(second.transformer) as calls_second:
    _run(first)
    _run(second)
  assert len(calls_first) == _expected_calls(CACHED_STEPS)
  assert len(calls_second) == _expected_calls(CACHED_STEPS)
  cache_dit.disable_cache(first)
  cache_dit.disable_cache(second)


def test_reenable_rewires_only_the_released_transformer():
  transformer_a = _transformer()
  transformer_b = _transformer()
  adapter = BlockAdapter(
    transformer=[transformer_a, transformer_b],
    blocks=[transformer_a.transformer_blocks, transformer_b.transformer_blocks],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
  )
  config = _config()
  cache_dit.enable_cache(adapter, cache_config=config)
  wired_a, wired_b = transformer_a.forward, transformer_b.forward
  _forward_steps(transformer_a)
  _forward_steps(transformer_b)
  assert _cached_steps(transformer_a) == CACHED_STEPS
  assert _cached_steps(transformer_b) == CACHED_STEPS

  cache_dit.disable_cache(transformer_b)
  cache_dit.enable_cache(adapter, cache_config=config)

  # Only the released transformer is wired again; the live one keeps the forward it runs.
  assert transformer_a.forward is wired_a
  assert transformer_b.forward is not wired_b
  assert BlockAdapter.is_cached(transformer_a)
  assert BlockAdapter.is_cached(transformer_b)
  _forward_steps(transformer_a)
  _forward_steps(transformer_b)
  assert _cached_steps(transformer_a) == CACHED_STEPS
  assert _cached_steps(transformer_b) == CACHED_STEPS
  cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("fork", FORKS)
def test_legacy_fork_early_return_shapes_are_tolerated_on_reenable(fork):
  pipeline_cls = _pipeline_cls()
  pipe = _small_pipe(pipeline_cls)
  adapter = _adapter(pipe)
  config = _config()
  fork.cachify(adapter, cache_config=config)
  _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS

  cache_dit.disable_cache(pipe.transformer)
  fork.cachify(adapter, cache_config=config)

  with _block_call_counter(pipe.transformer) as calls:
    _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("fork", FORKS)
def test_fork_reenable_through_a_fresh_adapter_keeps_the_configuration_that_runs(fork):
  """An override answers an already cached pipeline with the pipeline, not with its contexts.

  What it installed keeps entering the contexts of the adapter that was enabled first, so the
  transformer wired again has to point at those. The configuration of this call is checked and, as
  with cache-dit's own wrapper, not applied.
  """

  pipeline_cls = _pipeline_cls()
  pipe = _small_pipe(pipeline_cls)
  fork.cachify(_fresh_adapter(pipe), cache_config=_config())
  first = _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  manager = pipe._context_manager

  cache_dit.disable_cache(pipe.transformer)
  with pytest.raises(ValueError, match="refresh_context"):
    fork.cachify(
      _fresh_adapter(pipe),
      cache_config=_config(),
      calibrator_config=DMDCalibratorConfig().reset(dmd_rank=8),
    )
  fork.cachify(_fresh_adapter(pipe), cache_config=_config(max_warmup_steps=STEPS))

  with _block_call_counter(pipe.transformer) as calls:
    second = _run(pipe)
  assert pipe._context_manager is manager
  assert torch.equal(second, first)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  assert _reported_threshold(pipe.transformer) == pytest.approx(0.05)
  assert pipe.transformer._context_kwargs["cache_config"].max_warmup_steps == 1
  # The transformers report a copy, so what they show cannot drift into what the wrapper enters.
  assert pipe.transformer._context_kwargs is not pipe.__dict__["_cache_dit_kept_contexts"][1][0]

  # What was recorded for the installation goes with it.
  cache_dit.disable_cache(pipe)
  assert "_cache_dit_kept_contexts" not in pipe.__dict__


def test_fork_pipeline_installed_outside_cachify_is_rewired_with_its_own_contexts():
  """A wrapper installed without `cachify` leaves no record of the contexts it enters.

  A re-wiring then has nothing to take but the names of its own adapter, which only serve the
  adapter that did the installation.
  """

  # A lock: this path wired the same adapter the same way before.
  pipeline_cls = _pipeline_cls()
  pipe = _small_pipe(pipeline_cls)
  adapter = BlockAdapter.normalize(_adapter(pipe))
  _, contexts_kwargs = _LegacyForkAdapter.create_context(adapter, cache_config=_config())
  _LegacyForkAdapter.mock_blocks(adapter, contexts_kwargs)
  assert "_cache_dit_kept_contexts" not in pipe.__dict__
  _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS

  cache_dit.disable_cache(pipe.transformer)
  _LegacyForkAdapter.cachify(adapter, cache_config=_config())

  with _block_call_counter(pipe.transformer) as calls:
    _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  cache_dit.disable_cache(pipe)


def test_persistent_fork_reenable_through_a_fresh_adapter_rebuilds_the_kept_contexts():
  """No wrapper enters the contexts of a persistent manager on every call.

  Releasing the transformer empties the manager, and the override answers the cached pipeline
  without building them again, so the re-wiring has to.
  """

  pipeline_cls = _pipeline_cls()
  pipe = _small_pipe(pipeline_cls)
  _PersistentLegacyForkAdapter.cachify(_fresh_adapter(pipe), cache_config=_config())
  first = _run(pipe)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  manager = pipe._context_manager

  cache_dit.disable_cache(pipe.transformer)
  assert not manager._cached_context_manager
  _PersistentLegacyForkAdapter.cachify(_fresh_adapter(pipe), cache_config=_config())

  with _block_call_counter(pipe.transformer) as calls:
    second = _run(pipe)
  assert pipe._context_manager is manager
  assert torch.equal(second, first)
  assert _cached_steps(pipe.transformer) == CACHED_STEPS
  assert len(calls) == _expected_calls(CACHED_STEPS)
  cache_dit.disable_cache(pipe)


PROVIDER_CONFIGS = {
  "seacache":
  dict(
    max_warmup_steps=0,
    enable_seacache=True,
    seacache_feature_shape=(2, 2),
    seacache_ab_schedule=((0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4)),
  ),
  "residual_motion":
  dict(calibrator_config=ResidualMotionCalibratorConfig()),
  "softcache":
  dict(
    enable_seacache=True,
    seacache_feature_shape=(2, 2),
    enable_softcache=True,
  ),
}
PROVIDER_UNBOUND = {
  "seacache": lambda manager: manager._seacache_transformers == [],
  "residual_motion": lambda manager: manager._residual_motion_scheduler is None,
  "softcache": lambda manager: manager._softcache_pipe is None,
}
# SeaCache and Residual Motion reuse steps on this fixture. SoftCache's jump rule never fires for
# it, so its sub-cases pin the wiring only; the hits are covered by `test_softcache.py`.
PROVIDER_CACHES = {"seacache": True, "residual_motion": True, "softcache": False}


def _provider_case(provider):
  """A pipeline for `provider`, with the keyword arguments its enable call needs."""

  pipe = _small_pipe(_pipeline_cls(), with_norm=(provider == "softcache"))
  kwargs = {}
  if provider == "softcache":
    # SoftCache reads the scheduler off the pipeline. diffusers refuses a plain attribute on
    # a pipeline without a registered config, hence the direct assignment.
    object.__setattr__(pipe, "scheduler",
                       FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True))
  if provider == "residual_motion":
    # A bare sigma holder: `calibrator_sigma` reads index 0 off it.
    kwargs["residual_motion_scheduler"] = SimpleNamespace(
      step_index=None,
      begin_index=0,
      sigmas=torch.linspace(1.0, 0.0, STEPS + 1),
    )
  return pipe, _adapter(pipe), kwargs


def _enable_with_provider(adapter, provider, entry=cache_dit.enable_cache, **kwargs):
  config_overrides = dict(PROVIDER_CONFIGS[provider])
  calibrator_config = config_overrides.pop("calibrator_config", None)
  entry(
    adapter,
    cache_config=_config(**config_overrides),
    calibrator_config=calibrator_config,
    **kwargs,
  )


def _softcache_probe_is_installed(pipe) -> bool:
  return (pipe._context_manager._softcache_probe_module
          is pipe.transformer.transformer_blocks[0].norm1)


@pytest.mark.parametrize("provider", list(PROVIDER_CONFIGS))
def test_partial_rewire_rebinds_the_context_providers(provider):
  pipe, adapter, scheduler_kwargs = _provider_case(provider)
  unbound = PROVIDER_UNBOUND[provider]
  _enable_with_provider(adapter, provider, **scheduler_kwargs)
  first = _run(pipe)
  first_steps = _cached_steps(pipe.transformer)
  manager = pipe._context_manager
  assert not unbound(manager)
  assert bool(first_steps) is PROVIDER_CACHES[provider]

  # Releasing the transformer clears the manager's contexts together with these bindings.
  cache_dit.disable_cache(pipe.transformer)
  assert unbound(manager)

  _enable_with_provider(adapter, provider, **scheduler_kwargs)
  assert pipe._context_manager is manager
  assert not unbound(manager)
  if provider == "softcache":
    assert _softcache_probe_is_installed(pipe)
  assert torch.equal(_run(pipe), first)
  assert _cached_steps(pipe.transformer) == first_steps
  cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("provider", list(PROVIDER_CONFIGS))
def test_fork_reenable_through_a_fresh_adapter_rebinds_the_context_providers(provider):
  """An override that leaves the installation to cache-dit loses the providers on a release too.

  It answers the re-wiring with the pipeline itself, so that branch has to bind them again.
  """

  pipe, _, scheduler_kwargs = _provider_case(provider)
  unbound = PROVIDER_UNBOUND[provider]
  entry = _DelegatingForkAdapter.cachify
  _enable_with_provider(_fresh_adapter(pipe), provider, entry, **scheduler_kwargs)
  first = _run(pipe)
  first_steps = _cached_steps(pipe.transformer)
  manager = pipe._context_manager
  cache_dit.disable_cache(pipe.transformer)
  assert unbound(manager)

  _enable_with_provider(_fresh_adapter(pipe), provider, entry, **scheduler_kwargs)

  assert pipe._context_manager is manager
  assert not unbound(manager)
  if provider == "softcache":
    assert _softcache_probe_is_installed(pipe)
  assert torch.equal(_run(pipe), first)
  assert _cached_steps(pipe.transformer) == first_steps
  cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("provider", list(PROVIDER_CONFIGS))
def test_partial_rewire_binds_the_providers_of_the_configuration_that_runs(provider):
  pipe, adapter, scheduler_kwargs = _provider_case(provider)
  unbound = PROVIDER_UNBOUND[provider]
  _enable_with_provider(adapter, provider, **scheduler_kwargs)
  first = _run(pipe)
  first_steps = _cached_steps(pipe.transformer)
  manager = pipe._context_manager
  cache_dit.disable_cache(pipe.transformer)
  assert unbound(manager)

  # The configuration passed now is not the one that runs, so it must not decide either whether
  # the providers are bound again. The scheduler is an argument of the enable call rather than
  # part of that configuration, so it is passed again.
  cache_dit.enable_cache(adapter, cache_config=_config(), **scheduler_kwargs)

  assert pipe._context_manager is manager
  assert not unbound(manager)
  if provider == "softcache":
    assert _softcache_probe_is_installed(pipe)
  assert torch.equal(_run(pipe), first)
  assert _cached_steps(pipe.transformer) == first_steps
  cache_dit.disable_cache(pipe)


def test_partial_rewire_keeps_the_configuration_that_actually_runs():
  pipeline_cls = _pipeline_cls(_RampPipeline)
  # Positive control for the empty results below: the looser threshold does cache on this pipeline.
  control = _small_pipe(pipeline_cls)
  cache_dit.enable_cache(_adapter(control), cache_config=_config(residual_diff_threshold=0.3))
  _run(control)
  assert _cached_steps(control.transformer) == CACHED_STEPS
  cache_dit.disable_cache(control)

  pipe = _small_pipe(pipeline_cls)
  adapter = _adapter(pipe)
  cache_dit.enable_cache(adapter, cache_config=_config(residual_diff_threshold=0.05))
  _run(pipe)
  assert _cached_steps(pipe.transformer) == []

  cache_dit.disable_cache(pipe.transformer)
  # A non-persistent pipeline resets its contexts from the wrapper it was installed with, so
  # this looser threshold must not take effect, and the summary must not claim it did.
  cache_dit.enable_cache(adapter, cache_config=_config(residual_diff_threshold=0.3))
  _run(pipe)

  assert _cached_steps(pipe.transformer) == []
  stats = cache_dit.summary(pipe.transformer, logging=False)[0]
  assert stats.cache_options["cache_config"].residual_diff_threshold == 0.05
  cache_dit.disable_cache(pipe)


def _reported_threshold(transformer) -> float:
  return cache_dit.summary(transformer,
                           logging=False)[0].cache_options["cache_config"].residual_diff_threshold


def test_transformer_only_reenable_through_another_adapter_is_a_no_op():
  transformer = _transformer()
  first_adapter = BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )
  cache_dit.enable_cache(first_adapter, cache_config=_config())
  _forward_steps(transformer)
  first_steps = _cached_steps(transformer)
  manager = transformer._context_manager

  # Every transformer-only adapter gets a placeholder pipeline of its own. A second one must
  # neither build a manager nor relabel a transformer that keeps running the first configuration.
  second_adapter = BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )
  cache_dit.enable_cache(second_adapter, cache_config=_config(residual_diff_threshold=0.3))

  assert transformer._context_manager is manager
  assert not hasattr(second_adapter.pipe, "_context_manager")
  assert _reported_threshold(transformer) == pytest.approx(0.05)
  _forward_steps(transformer)
  assert _cached_steps(transformer) == first_steps
  cache_dit.disable_cache(first_adapter)


def test_an_adapter_leaves_the_parameters_of_a_transformer_it_does_not_rewire():
  shared, added = _transformer(), _transformer()
  cache_dit.enable_cache(
    BlockAdapter(
      transformer=shared,
      blocks=shared.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_0,
    ),
    cache_config=_config(residual_diff_threshold=0.05),
  )
  # A wider adapter reaches the transformer that is already wired and a new one.
  wider = BlockAdapter(
    transformer=[shared, added],
    blocks=[shared.transformer_blocks, added.transformer_blocks],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
  )
  cache_dit.enable_cache(wider, cache_config=_config(residual_diff_threshold=0.3))

  # The first transformer stays on its own manager, so it also keeps the parameters reported
  # for it; the new one runs the new configuration.
  assert _reported_threshold(shared) == pytest.approx(0.05)
  assert _reported_threshold(added) == pytest.approx(0.3)
  for transformer in (shared, added):
    _forward_steps(transformer)
    assert _cached_steps(transformer) == CACHED_STEPS
  cache_dit.disable_cache(wider)
  cache_dit.disable_cache(shared)


# R04: the transformer-only entry point returns the transformer it was given.


def test_transformer_only_enable_cache_returns_the_transformer():
  # The class name has to hit a family the adapter registry knows: `enable_cache` looks the
  # adapter up by name and rejects anything else, which would fail for a reason unrelated to R04.
  transformer_cls = type("DiTTransformer2DModel", (RandTransformer2DModel_Pattern_3_4_5, ), {})
  transformer = transformer_cls(num_blocks=NUM_BLOCKS, pattern=ForwardPattern.Pattern_3)
  returned = cache_dit.enable_cache(transformer, cache_config=_config())
  assert returned is transformer
  cache_dit.disable_cache(transformer)


def test_enable_cache_returns_the_adapter_it_was_given():
  adapter = _adapter(_small_pipe(_pipeline_cls()))
  assert cache_dit.enable_cache(adapter, cache_config=_config()) is adapter
  cache_dit.disable_cache(adapter)


def test_enable_cache_returns_the_pipeline_it_was_given():
  # A lock: the pipeline entry point always handed the pipeline back.
  pipe = _small_pipe(_pipeline_cls())
  returned = cache_dit.enable_cache(pipe, cache_config=_config(), auto=True)

  assert returned is pipe
  assert pipe._cache_dit_auto_adapter.cache_mode == "v2"
  cache_dit.disable_cache(pipe)


# R11: `refresh_context` is transactional and keeps the current context in sync.


def test_failed_refresh_merge_keeps_the_old_context_registered():
  adapter, transformer = _transformer_only()
  _forward_steps(transformer)
  manager = transformer._context_manager
  name = transformer._context_names[0]
  old_context = manager.get_context(name)

  # The exception type is the implementation's choice; the message names what was rejected.
  with pytest.raises((AssertionError, TypeError, ValueError), match="cache_config must be"):
    cache_dit.refresh_context(transformer, cache_config="not a config")

  assert manager.get_context(name) is old_context
  assert list(manager._cached_context_manager) == [name]
  _forward_steps(transformer)
  assert _cached_steps(transformer) == CACHED_STEPS
  cache_dit.disable_cache(adapter)


def test_failed_refresh_construction_keeps_the_old_context_registered():
  adapter, transformer = _transformer_only()
  _forward_steps(transformer)
  manager = transformer._context_manager
  name = transformer._context_names[0]
  old_context = manager.get_context(name)
  invalid = _config(
    enable_separate_cfg=True,
    cfg_diff_compute_separate=True,
    cfg_compute_first=True,
  )

  with pytest.raises((AssertionError, TypeError, ValueError),
                     match="cfg_compute_first must set as False"):
    cache_dit.refresh_context(transformer, cache_config=invalid)

  assert manager.get_context(name) is old_context
  assert old_context.get_residual_diff_threshold() == pytest.approx(0.05)
  _forward_steps(transformer)
  assert _cached_steps(transformer) == CACHED_STEPS
  cache_dit.disable_cache(adapter)


def test_refresh_switches_the_current_context_to_the_new_one():
  adapter, transformer = _transformer_only()
  _forward_steps(transformer)
  manager = transformer._context_manager
  old_context = manager.get_context()

  cache_dit.refresh_context(
    transformer,
    cache_config=_config(residual_diff_threshold=0.3),
    verbose=False,
  )

  new_context = manager.get_context()
  assert new_context is not old_context
  assert new_context.get_residual_diff_threshold() == pytest.approx(0.3)
  assert manager.current_context is new_context
  assert all(context is not old_context for context in manager._cached_context_manager.values())
  cache_dit.disable_cache(adapter)


def test_implicit_refresh_uses_the_last_explicit_refresh():
  adapter, transformer = _transformer_only()
  _forward_steps(transformer)
  manager = transformer._context_manager
  name = transformer._context_names[0]
  for threshold in (0.2, 0.3):
    cache_dit.refresh_context(
      transformer,
      cache_config=_config(residual_diff_threshold=threshold),
      verbose=False,
    )
  refreshed = manager.get_context(name)
  assert refreshed.cache_config.residual_diff_threshold == pytest.approx(0.3)

  # Two more forwards than `num_inference_steps`: `set_context` rebuilds the context itself.
  _forward_steps(transformer, steps=STEPS + 2)

  assert manager.get_context(name) is not refreshed
  assert manager.get_context(name).cache_config.residual_diff_threshold == pytest.approx(0.3)
  cache_dit.disable_cache(adapter)


def test_incremental_refresh_only_changes_the_given_fields():
  adapter, transformer = _transformer_only()
  _forward_steps(transformer)
  manager = transformer._context_manager
  name = transformer._context_names[0]

  cache_dit.refresh_context(transformer, num_inference_steps=2, verbose=False)

  config = manager.get_context(name).cache_config
  assert config.num_inference_steps == 2
  assert config.residual_diff_threshold == pytest.approx(0.05)
  assert config.Fn_compute_blocks == 1
  cache_dit.disable_cache(adapter)


def test_persistent_rewire_points_the_manager_at_the_rebuilt_context():
  adapter, transformer = _transformer_only()
  _forward_steps(transformer)
  manager = transformer._context_manager
  name = transformer._context_names[0]

  cache_dit.disable_cache(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())

  # The release cleared the context the manager held as current; `get_context()` must not hand
  # out that dead object until a forward happens to rebind it.
  assert manager.get_context() is manager.get_context(name)
  _forward_steps(transformer)
  assert _cached_steps(transformer) == CACHED_STEPS
  cache_dit.disable_cache(adapter)


# R13: `disable_cache(pipe)` must reach transformers the canonical attribute walk misses.


def test_disable_through_the_pipeline_releases_a_nested_transformer():
  pipe = _pipeline_cls(_NestedPipeline)()
  inner = pipe.transformer.inner
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=inner,
    blocks=inner.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
  )
  config = _config(Fn_compute_blocks=1,
                   max_warmup_steps=0,
                   residual_diff_threshold=1.0,
                   num_inference_steps=2)

  cache_dit.enable_cache(adapter, cache_config=config)
  _run(pipe, steps=2)
  assert _cached_steps(inner) == [1]

  with mock.patch(
      "cache_dit.quantization.remove_quantization_stats",
      wraps=cache_dit.quantization.remove_quantization_stats,
  ) as quantized, mock.patch(
      "cache_dit.distributed.remove_parallelism_stats",
      wraps=cache_dit.distributed.remove_parallelism_stats,
  ) as parallelized:
    cache_dit.disable_cache(pipe)

  for attr in ("_is_cached", "_original_forward", "_context_manager", "_context_names",
               "_forward_pattern", "_context_kwargs", "_cached_steps", "_residual_diffs"):
    assert not hasattr(inner, attr), attr
  assert any(call.args[0] is inner for call in quantized.call_args_list)
  assert any(call.args[0] is inner for call in parallelized.call_args_list)
  assert "_cache_dit_cached_transformers" not in vars(pipe)

  cache_dit.enable_cache(adapter, cache_config=config)
  _run(pipe, steps=2)
  assert _cached_steps(inner) == [1]
  cache_dit.disable_cache(pipe)


def test_deferred_auto_sibling_unlinks_released_pipeline_and_preserves_call_attrs():
  """Releasing a sibling wrapped by a deferred auto pipeline must allow GC and keep user attrs."""
  import gc
  import weakref

  pipe_cls = _pipeline_cls(_RampPipeline)
  pipe_cls.__call__.user_marker = "keep_me"
  p1 = _small_pipe(pipe_cls)
  p_auto = _small_pipe(pipe_cls)
  cfg = _config(Fn_compute_blocks=1, max_warmup_steps=0, residual_diff_threshold=1.0)
  auto_cfg = _config(Fn_compute_blocks=1, max_warmup_steps=0, residual_diff_threshold=1.0)

  cache_dit.enable_cache(_adapter(p1), cache_config=cfg)
  assert getattr(pipe_cls.__call__, "user_marker", None) == "keep_me"
  # The manual enable writes mode=v1 into cfg; auto needs a fresh config to exercise its default.
  cache_dit.enable_cache(p_auto, cache_config=auto_cfg, auto=True)
  assert p_auto._cache_dit_auto_adapter.cache_mode == "v2"
  assert getattr(pipe_cls.__call__, "user_marker", None) == "keep_me"

  ref_p1 = weakref.ref(p1)
  cache_dit.disable_cache(p1)
  del p1
  gc.collect()
  assert ref_p1() is None

  _run(p_auto, steps=2)
  cache_dit.disable_cache(p_auto)
  assert getattr(pipe_cls.__call__, "user_marker", None) == "keep_me"


def test_import_cache_dit_does_not_eagerly_load_tp_or_overlap():
  """Plain `import cache_dit` must stay lightweight and avoid loading TP or overlap custom ops."""
  import subprocess
  import sys

  code = ("import sys, cache_dit, torch\n"
          "leaked = [m for m in sys.modules if "
          "m.startswith('cache_dit.distributed.tensor_parallel') or "
          "m.startswith('cache_dit.distributed.tp_overlap') or "
          "m.startswith('cache_dit.kernels.gc_tp')]\n"
          "assert not leaked, leaked\n"
          "ops = [n for n in dir(torch.ops.cache_dit_cuda_ops) if 'gc_tp' in n]\n"
          "assert not ops, ops\n")
  proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert proc.returncode == 0, proc.stdout + proc.stderr


def test_disable_cache_preserves_tp_overlap_sessions_until_explicit_release():
  """Sharded TP layers depend on persistent overlap sessions; disable_cache keeps them alive."""
  from cache_dit.distributed.tp_overlap import release_tp_overlap

  pipe = _small_pipe(_RampPipeline)
  closed = []

  class _FakeOverlapSession:

    def __init__(self) -> None:
      self._closed = False

    def close(self) -> None:
      if not self._closed:
        self._closed = True
        closed.append(1)

  session = _FakeOverlapSession()
  pipe.transformer._cache_dit_tp_overlap_sessions = [session]
  cfg = _config(Fn_compute_blocks=1, max_warmup_steps=0, residual_diff_threshold=1.0)
  cache_dit.enable_cache(_adapter(pipe), cache_config=cfg)
  cache_dit.disable_cache(pipe)
  assert pipe.transformer.__dict__.get("_cache_dit_tp_overlap_sessions") == [session]
  assert closed == []
  release_tp_overlap(pipe)
  assert closed == [1]
  assert "_cache_dit_tp_overlap_sessions" not in pipe.transformer.__dict__
  release_tp_overlap(pipe)
  assert closed == [1]


class _PassBoundaryBlock(torch.nn.Module):

  def __init__(self, owner, index):
    super().__init__()
    self.owner = owner
    self.index = index

  def forward(self, hidden_states):
    owner = self.owner
    if owner.fail_block == self.index:
      owner.fail_block = -1
      raise RuntimeError(f"injected failure at block {self.index}")
    if self.index == 0:
      return hidden_states + owner.fn_offset
    if self.index < owner.num_blocks - 1:
      return hidden_states + owner.mn_delta
    return hidden_states + 0.5


class _PassBoundaryTransformer(torch.nn.Module):

  def __init__(self, num_blocks=8):
    super().__init__()
    self.num_blocks = num_blocks
    self.fn_offset = 0.0
    self.mn_delta = 10.0
    self.fail_block = -1
    self.transformer_blocks = torch.nn.ModuleList(
      [_PassBoundaryBlock(self, index) for index in range(num_blocks)])

  def forward(self, hidden_states, **kwargs):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden_states=hidden)
    return hidden


def _pass_boundary_make(mode="v2",
                        rdt=1e9,
                        warmup=0,
                        num_steps=None,
                        calibrator=None,
                        extra=None,
                        contract=None):
  t = _PassBoundaryTransformer(num_blocks=8)
  adapter = BlockAdapter(
    transformer=t,
    blocks=t.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
    v2_contract=contract,
  )
  cfg_kwargs = dict(
    mode=mode,
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=warmup,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=rdt,
    enable_separate_cfg=False,
    num_inference_steps=num_steps,
  )
  cfg_kwargs.update(extra or {})
  cfg = DBCacheConfig(**cfg_kwargs)
  try:
    cache_dit.enable_cache(adapter, cache_config=cfg, calibrator_config=calibrator)
  except BaseException:
    cache_dit.disable_cache(adapter)
    raise
  return t, adapter


def _pass_boundary_run(t, x, fn_off, mn_d):
  t.fn_offset = fn_off
  t.mn_delta = mn_d
  with torch.no_grad():
    return t(hidden_states=x.clone()).clone()


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_persistent_num_steps_refreshes_before_request_boundary(mode):
  t, adapter = _pass_boundary_make(mode=mode, rdt=1e9, warmup=1, num_steps=4)
  try:
    manager = t._context_manager
    name = t._context_names[0]
    x = torch.ones(1, 4)
    ids, ordinal = {}, {}
    # Keep every context received in this loop strongly referenced until the
    # assertions finish: otherwise CPython may free an old context and reuse
    # its address for the next epoch, making `id(ctx)` collide across epochs.
    contexts, epoch_first_ctxs = [], []
    for req in range(3):
      for step in range(4):
        with torch.no_grad():
          t(hidden_states=(x * (1.0 + req)).clone())
        ctx = manager.get_context(name)
        contexts.append(ctx)
        if step == 0:
          assert all(ctx is not prev for prev in epoch_first_ctxs)
          epoch_first_ctxs.append(ctx)
        else:
          assert ctx is epoch_first_ctxs[-1]
        ordinal.setdefault(id(ctx), len(ordinal) + 1)
        ids.setdefault(ordinal[id(ctx)], []).append(ctx.get_current_step())
    assert len(epoch_first_ctxs) == 3
    flat_ids = [k for k, vals in ids.items() for _ in vals]
    assert flat_ids == [1] * 4 + [2] * 4 + [3] * 4
    for vals in ids.values():
      assert vals == [0, 1, 2, 3]
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode", ["v1", "v2"])
@pytest.mark.parametrize("cfg_first", [False, True])
def test_persistent_separate_cfg_refreshes_only_between_pairs(mode, cfg_first):
  t, adapter = _pass_boundary_make(
    mode=mode,
    rdt=1e9,
    warmup=0,
    num_steps=2,
    extra={
      "enable_separate_cfg": True,
      "cfg_compute_first": cfg_first,
      "cfg_diff_compute_separate": False,
    },
  )
  try:
    manager = t._context_manager
    name = t._context_names[0]
    x = torch.ones(1, 4)
    pair_states = []
    seen = {}
    for pair in range(3):
      before_a = manager.get_context(name)
      _pass_boundary_run(t, x, 0.0 + pair, 10.0 + pair)
      after_a = manager.get_context(name)
      _pass_boundary_run(t, x, 100.0 + pair, 1000.0 + pair)
      after_b = manager.get_context(name)
      for c in (after_a, after_b):
        seen.setdefault(id(c), len(seen) + 1)
      pair_states.append(
        (before_a is after_a, after_a is after_b, seen[id(after_a)], seen[id(after_b)],
         after_b.transformer_executed_steps, after_b.executed_steps))
    assert pair_states == [
      (True, True, 1, 1, 2, 1),
      (True, True, 1, 1, 4, 2),
      (False, True, 2, 2, 2, 1),
    ]
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode", ["v1", "v2"])
@pytest.mark.parametrize(
  "extra",
  [
    {
      "num_inference_steps": 2
    },
    {
      "force_refresh_step_hint": 1,
      "force_refresh_step_policy": "repeat"
    },
    {
      "force_refresh_step_hint": 2,
      "force_refresh_step_policy": "once"
    },
  ],
)
def test_double_set_context_per_pass_refreshes_at_most_once(mode, extra, monkeypatch):
  t, adapter = _pass_boundary_make(mode=mode, rdt=1e9, warmup=0, num_steps=None, extra=extra)
  try:
    manager = t._context_manager
    resets = []
    orig_reset = manager.reset_context

    def spy_reset(*args, **kwargs):
      resets.append(1)
      return orig_reset(*args, **kwargs)

    monkeypatch.setattr(manager, "reset_context", spy_reset)
    x = torch.ones(1, 4)
    saw_refresh = False
    for p in range(5):
      before = len(resets)
      _pass_boundary_run(t, x, float(p), 10.0)
      delta = len(resets) - before
      assert delta <= 1, f"{mode} pass {p} refreshed {delta} times"
      saw_refresh = saw_refresh or delta == 1
    assert saw_refresh
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode", ["v1", "v2"])
@pytest.mark.parametrize("cfg_first", [False, True])
@pytest.mark.parametrize("policy", ["once", "repeat"])
def test_separate_cfg_force_refresh_hint_preserves_pair_parity(mode, cfg_first, policy):
  common = {
    "enable_separate_cfg": True,
    "cfg_compute_first": cfg_first,
    "cfg_diff_compute_separate": False,
  }

  def collect(hint):
    extra = dict(common)
    if hint is not None:
      extra["force_refresh_step_hint"] = hint
      extra["force_refresh_step_policy"] = policy
    t, adapter = _pass_boundary_make(mode=mode, rdt=1e9, warmup=0, num_steps=None, extra=extra)
    labels, refresh_pre_tes = [], []
    try:
      manager = t._context_manager
      name = t._context_names[0]
      handle = t.transformer_blocks[-1].register_forward_hook(
        lambda *args: labels.append(manager.get_context(name).is_separate_cfg_step()))
      orig_bound = manager.reset_context

      def spy_reset(*args, **kwargs):
        refresh_pre_tes.append(manager.get_context(name).transformer_executed_steps)
        return orig_bound(*args, **kwargs)

      manager.reset_context = spy_reset
      try:
        x = torch.ones(1, 4)
        for p in range(10):
          _pass_boundary_run(t, x, 0.1 * p, 1.0)
      finally:
        manager.reset_context = orig_bound
        handle.remove()
      return labels, refresh_pre_tes
    finally:
      cache_dit.disable_cache(adapter)

  ref_labels, _ = collect(None)
  labels, refresh_pre_tes = collect(3)
  assert labels == ref_labels
  assert refresh_pre_tes == ([4] if policy == "once" else [4, 4])
  assert all(t % 2 == 0 for t in refresh_pre_tes)


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_persistent_cross_request_first_pass_is_cold_and_mc0_bitwise(mode):
  t, adapter = _pass_boundary_make(mode=mode, rdt=1e9, warmup=0, num_steps=4)
  stock = _PassBoundaryTransformer(num_blocks=8)
  x = torch.ones(1, 4)
  try:
    for s in range(4):
      _pass_boundary_run(t, x, 0.5 * s, 50.0)
    got = _pass_boundary_run(t, x, 100.0, 500.0)
    expected = _pass_boundary_run(stock, x, 100.0, 500.0)
    assert torch.equal(got, expected)
    ctx = t._context_manager.get_context(t._context_names[0])
    assert ctx.get_cached_steps() == []
    for s in range(3):
      _pass_boundary_run(t, x, 100.0 + 0.1 * s, 500.0)
    assert len(ctx.get_cached_steps()) > 0
  finally:
    cache_dit.disable_cache(adapter)

  t0, ad0 = _pass_boundary_make(mode=mode,
                                rdt=1e9,
                                warmup=0,
                                num_steps=4,
                                extra={"max_cached_steps": 0})
  stock0 = _PassBoundaryTransformer(num_blocks=8)
  try:
    for s in range(10):
      fn_off, mn_d = 0.3 * s, (50.0 if s < 4 else 900.0 + s)
      assert torch.equal(_pass_boundary_run(t0, x, fn_off, mn_d),
                         _pass_boundary_run(stock0, x, fn_off, mn_d))
  finally:
    cache_dit.disable_cache(ad0)


def _context_state_signature(ctx):
  cal_states = []
  for cal in ctx.get_calibrators() + ctx.get_cfg_calibrators():
    if cal is not None and hasattr(cal, "states"):
      cal_states.append({name: tuple(sorted(vars(st).keys())) for name, st in cal.states.items()})
  return {
    "es": ctx.executed_steps,
    "tes": ctx.transformer_executed_steps,
    "aes": ctx.accumulated_executed_steps,
    "ates": ctx.accumulated_transformer_executed_steps,
    "acs": ctx.accumulated_cached_steps,
    "cac_s": ctx.cfg_accumulated_cached_steps,
    "ard": ctx.accumulated_residual_diff,
    "card": ctx.cfg_accumulated_residual_diff,
    "ccs": ctx.continuous_cached_steps,
    "cccs": ctx.cfg_continuous_cached_steps,
    "cached": list(ctx.cached_steps),
    "cfg_cached": list(ctx.cfg_cached_steps),
    "rd": dict(ctx.residual_diffs),
    "crd": dict(ctx.cfg_residual_diffs),
    "bn": (ctx._bn_value_stored, ctx._bn_value_stored_cfg),
    "bufs": {
      k: v.clone()
      for k, v in ctx.buffers.items() if torch.is_tensor(v)
    },
    "buf_keys": set(ctx.buffers.keys()),
    "cal_keys": cal_states,
  }


def _assert_same_context_state(a, b):
  for key in a:
    if key != "bufs":
      assert a[key] == b[key], f"context state field {key} differs: {a[key]} vs {b[key]}"
  assert set(a["bufs"]) == set(b["bufs"])
  for key in a["bufs"]:
    assert torch.equal(a["bufs"][key], b["bufs"][key])


@pytest.mark.parametrize("mode", ["v1", "v2"])
@pytest.mark.parametrize("site", ["mn_compute", "tail_after_hit"])
def test_pass_exception_rolls_back_context_like_call_never_ran(mode, site):
  t_f, ad_f = _pass_boundary_make(mode=mode, rdt=0.2 if site == "mn_compute" else 1e9, warmup=0)
  t_c, ad_c = _pass_boundary_make(mode=mode, rdt=0.2 if site == "mn_compute" else 1e9, warmup=0)
  x = torch.ones(1, 4)
  try:
    if site == "mn_compute":
      _pass_boundary_run(t_f, x, 0.0, 10.0)
      _pass_boundary_run(t_c, x, 0.0, 10.0)
      seq = [(1.0, -50.0), (1.05, -50.0), (1.02, -50.0), (50.0, 300.0)]
      fault_index, fault_block = 0, 4
    else:
      _pass_boundary_run(t_f, x, 0.0, 10.0)
      _pass_boundary_run(t_c, x, 0.0, 10.0)
      seq = [(0.0, 10.0), (0.0, 10.0), (0.0, 10.0), (0.0, 10.0)]
      fault_index, fault_block = 0, 7

    pre_state = _context_state_signature(t_f._context_manager.get_context(t_f._context_names[0]))
    t_f.fail_block = fault_block
    with pytest.raises(RuntimeError, match="injected failure"):
      _pass_boundary_run(t_f, x, *seq[fault_index])
    post_state = _context_state_signature(t_f._context_manager.get_context(t_f._context_names[0]))
    _assert_same_context_state(pre_state, post_state)

    for item in seq[fault_index:]:
      got = _pass_boundary_run(t_f, x, *item)
      ref = _pass_boundary_run(t_c, x, *item)
      assert torch.equal(got, ref)
    ctx = t_f._context_manager.get_context(t_f._context_names[0])
    assert len(ctx.get_cached_steps()) > 0
  finally:
    cache_dit.disable_cache(ad_f)
    cache_dit.disable_cache(ad_c)


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_pass_exception_on_hit_does_not_leave_fake_hit_in_context(mode):
  t, adapter = _pass_boundary_make(mode=mode, rdt=1e9, warmup=0)
  x = torch.ones(1, 4)
  try:
    _pass_boundary_run(t, x, 0.0, 10.0)
    name = t._context_names[0]
    ctx = t._context_manager.get_context(name)
    before = list(ctx.get_cached_steps())
    acc_before = ctx.accumulated_cached_steps
    t.fail_block = 7
    with pytest.raises(RuntimeError, match="injected failure"):
      _pass_boundary_run(t, x, 0.0, 10.0)
    assert ctx.get_cached_steps() == before
    assert ctx.accumulated_cached_steps == acc_before
  finally:
    cache_dit.disable_cache(adapter)


class _TxCalibBlock(torch.nn.Module):

  def __init__(self, index):
    super().__init__()
    self.scale = 0.85 + index * 0.03
    self.index = index
    self.fail = False

  def forward(self, hidden_states):
    if self.fail:
      raise RuntimeError("injected calibrator rollback failure")
    return hidden_states * self.scale + 0.01 * (self.index + 1)


class _TxCalibTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_TxCalibBlock(i) for i in range(8)])

  def forward(self, hidden_states):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden_states=hidden)
    return hidden


_ROLLBACK_CALIBRATOR_CONFIGS = {
  "taylorseer": TaylorSeerCalibratorConfig,
  "hicache": HiCacheCalibratorConfig,
  "brace": BRACECalibratorConfig,
  "bezicast": BeziCastCalibratorConfig,
  "dmd": DMDCalibratorConfig,
  "foca": FoCaCalibratorConfig,
  "svd": SVDCalibratorConfig,
  "residual_motion": ResidualMotionCalibratorConfig,
}


@pytest.mark.parametrize("mode", ["v1", "v2"])
@pytest.mark.parametrize("calib_name", list(_ROLLBACK_CALIBRATOR_CONFIGS))
def test_calibrator_internal_state_rolls_back_on_pass_exception(mode, calib_name):
  sigmas = torch.linspace(1.0, 0.0, 64)

  def make():
    t = _TxCalibTransformer()
    adapter = BlockAdapter(
      transformer=t,
      blocks=t.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=ForwardPattern.Pattern_3,
    )
    cfg = DBCacheConfig(
      mode=mode,
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
      max_warmup_steps=1,
      max_cached_steps=-1,
      max_continuous_cached_steps=-1,
      residual_diff_threshold=1e9,
      num_inference_steps=50 if calib_name == "residual_motion" else None,
    )
    kwargs = {
      "calibrator_config": _ROLLBACK_CALIBRATOR_CONFIGS[calib_name](enable_calibrator=True),
    }
    if calib_name == "residual_motion":
      kwargs["residual_motion_scheduler"] = SimpleNamespace(sigmas=sigmas.clone())
    cache_dit.enable_cache(adapter, cache_config=cfg, **kwargs)
    return t, adapter

  ad_f = ad_c = None
  seq = [1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.8, 3.1, 3.4, 3.7]
  try:
    t_f, ad_f = make()
    t_c, ad_c = make()
    for s in seq[:4]:
      with torch.no_grad():
        torch.testing.assert_close(t_f(torch.full((1, 6), s)),
                                   t_c(torch.full((1, 6), s)),
                                   rtol=0,
                                   atol=1e-5)
    t_f.transformer_blocks[7].fail = True
    with pytest.raises(RuntimeError, match="injected calibrator rollback failure"):
      with torch.no_grad():
        t_f(torch.full((1, 6), seq[4]))
    t_f.transformer_blocks[7].fail = False

    ctx_f = t_f._context_manager.get_context(t_f._context_names[0])
    ctx_c = t_c._context_manager.get_context(t_c._context_names[0])
    assert ctx_f.executed_steps == ctx_c.executed_steps
    assert ctx_f.get_cached_steps() == ctx_c.get_cached_steps()
    assert ctx_f.get_residual_diffs() == ctx_c.get_residual_diffs()

    for s in seq[4:]:
      with torch.no_grad():
        o1 = t_f(torch.full((1, 6), s))
        o2 = t_c(torch.full((1, 6), s))
      torch.testing.assert_close(o1, o2, rtol=0, atol=1e-5)
  finally:
    if ad_f is not None:
      cache_dit.disable_cache(ad_f)
    if ad_c is not None:
      cache_dit.disable_cache(ad_c)


def test_v2_finish_error_lazily_rolls_back_on_next_begin():
  t_f, ad_f = _pass_boundary_make(mode="v2", rdt=0.0, warmup=0)
  t_c, ad_c = _pass_boundary_make(mode="v2", rdt=0.0, warmup=0)
  x = torch.ones(1, 4)
  try:
    _pass_boundary_run(t_f, x, 0.0, 10.0)
    _pass_boundary_run(t_c, x, 0.0, 10.0)
    coord = t_f._cache_dit_v2_installer.coordinators[0]
    orig_store_bn = coord._store_bn
    fired = []

    def bad_store_bn(*args, **kwargs):
      if not fired:
        fired.append(True)
        raise RuntimeError("injected finish failure")
      return orig_store_bn(*args, **kwargs)

    coord._store_bn = bad_store_bn
    try:
      with pytest.raises(RuntimeError, match="injected finish failure"):
        _pass_boundary_run(t_f, x, 2.0, -20.0)
    finally:
      coord._store_bn = orig_store_bn
    assert fired == [True]

    for fn_off, mn_d in [(2.0, -20.0), (2.5, -30.0), (3.0, -40.0)]:
      assert torch.equal(_pass_boundary_run(t_f, x, fn_off, mn_d),
                         _pass_boundary_run(t_c, x, fn_off, mn_d))
  finally:
    cache_dit.disable_cache(ad_f)
    cache_dit.disable_cache(ad_c)


def test_cached_blocks_forward_signatures_preserved():
  from cache_dit.caching.cache_blocks.pattern_3_4_5 import CachedBlocks_Pattern_3_4_5
  from cache_dit.caching.cache_blocks.pattern_base import CachedBlocks_Pattern_Base

  assert list(inspect.signature(CachedBlocks_Pattern_Base.forward).parameters) == [
    "self", "hidden_states", "encoder_hidden_states", "args", "kwargs"
  ]
  assert list(inspect.signature(
    CachedBlocks_Pattern_3_4_5.forward).parameters) == ["self", "hidden_states", "args", "kwargs"]


def test_apply_stats_neither_refreshes_nor_leaks_current_context():
  t, adapter = _pass_boundary_make(mode="v2", rdt=1e9, warmup=0, num_steps=2)
  x = torch.ones(1, 4)
  try:
    _pass_boundary_run(t, x, 0.0, 10.0)
    _pass_boundary_run(t, x, 0.0, 10.0)
    manager = t._context_manager
    name = t._context_names[0]
    ctx1 = manager.get_context(name)
    assert ctx1.executed_steps == 2
    apply_stats(t, cache_context=name, context_manager=manager)
    assert manager.get_context() is ctx1
    assert manager.get_context(name) is ctx1
    assert t._cached_steps == [1]
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_pass_exception_rollback_with_regional_eager_compile(mode):
  t_f, ad_f = _pass_boundary_make(mode=mode, rdt=1e9, warmup=0)
  t_c, ad_c = _pass_boundary_make(mode=mode, rdt=1e9, warmup=0)
  x = torch.ones(1, 4)
  try:
    t_f.forward = torch.compile(t_f.forward, backend="eager", fullgraph=False)
    t_c.forward = torch.compile(t_c.forward, backend="eager", fullgraph=False)
    for item in [(0.0, 10.0), (0.0, 10.0)]:
      assert torch.equal(_pass_boundary_run(t_f, x, *item), _pass_boundary_run(t_c, x, *item))
    assert t_f._context_manager.get_context(t_f._context_names[0]).get_cached_steps()

    t_f.fail_block = 7
    with pytest.raises(RuntimeError, match="injected failure"):
      _pass_boundary_run(t_f, x, 0.0, 10.0)
    for item in [(0.0, 10.0), (0.0, 10.0), (5.0, 50.0)]:
      assert torch.equal(_pass_boundary_run(t_f, x, *item), _pass_boundary_run(t_c, x, *item))
  finally:
    cache_dit.disable_cache(ad_f)
    cache_dit.disable_cache(ad_c)


def test_v2_auxiliary_pass_does_not_advance_step_or_boundary_phase():
  t_aux, ad_aux = _pass_boundary_make(
    mode="v2",
    rdt=1e9,
    warmup=1,
    num_steps=4,
    contract=V2Contract(auxiliary_inputs=frozenset({"aux_flag"})),
  )
  t_ref, ad_ref = _pass_boundary_make(mode="v2", rdt=1e9, warmup=1, num_steps=4)
  stock = _PassBoundaryTransformer(num_blocks=8)
  x = torch.ones(1, 4)
  try:
    name = t_aux._context_names[0]
    ref_name = t_ref._context_names[0]
    trace = []
    for p in range(5):
      t_aux.fn_offset = t_ref.fn_offset = stock.fn_offset = 0.1 * p
      t_aux.mn_delta = t_ref.mn_delta = stock.mn_delta = 10.0
      if p == 2:
        es_before = t_aux._context_manager.get_context(name).executed_steps
        with torch.no_grad():
          aux_out = t_aux(hidden_states=x.clone(), aux_flag=True)
          stock_out = stock(hidden_states=x.clone())
        assert torch.equal(aux_out, stock_out)
        assert t_aux._context_manager.get_context(name).executed_steps == es_before
      with torch.no_grad():
        out_aux = t_aux(hidden_states=x.clone())
        out_ref = t_ref(hidden_states=x.clone())
      assert torch.equal(out_aux, out_ref)
      ctx = t_aux._context_manager.get_context(name)
      ref_ctx = t_ref._context_manager.get_context(ref_name)
      trace.append(
        (ctx.executed_steps, list(ctx.get_cached_steps()), list(ref_ctx.get_cached_steps())))
    assert [item[0] for item in trace] == [1, 2, 3, 4, 1]
    assert [item[1] for item in trace] == [item[2] for item in trace]
  finally:
    cache_dit.disable_cache(ad_aux)
    cache_dit.disable_cache(ad_ref)


def test_calibrator_only_params_modifier_is_merged_on_enable():
  for mode in ("v1", "v2"):
    t = _PassBoundaryTransformer(num_blocks=8)
    adapter = BlockAdapter(
      transformer=t,
      blocks=t.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=ForwardPattern.Pattern_3,
    )
    ts_cfg = TaylorSeerCalibratorConfig(enable_calibrator=True, taylorseer_order=2)
    try:
      cache_dit.enable_cache(
        adapter,
        cache_config=DBCacheConfig(mode=mode, Fn_compute_blocks=1, Bn_compute_blocks=1),
        params_modifiers=[ParamsModifier(calibrator_config=ts_cfg)],
      )
      ctx = t._context_manager.get_context(t._context_names[0])
      assert ctx.calibrator_config is not None and ctx.calibrator_config.taylorseer_order == 2
      assert ctx.get_calibrators()[0] is not None
    finally:
      cache_dit.disable_cache(adapter)


class _PassBoundaryDualModuleListTransformer(_PassBoundaryTransformer):

  def __init__(self):
    super().__init__(num_blocks=10)
    self.single_transformer_blocks = torch.nn.ModuleList(
      [_PassBoundaryBlock(self, 100 + index) for index in range(6)])

  def forward(self, hidden_states, **kwargs):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden_states=hidden)
    for block in self.single_transformer_blocks:
      hidden = block(hidden_states=hidden)
    return hidden


def test_v2_prevalidation_per_stack_params_modifier_rejects_before_wiring():
  t = _PassBoundaryDualModuleListTransformer()
  x = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32).reshape(1, 6, 4)
  with torch.no_grad():
    expected = t(hidden_states=x)
  adapter = BlockAdapter(
    transformer=t,
    blocks=[t.transformer_blocks, t.single_transformer_blocks],
    blocks_name=["transformer_blocks", "single_transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_3, ForwardPattern.Pattern_3],
  )
  # Stack 0 has N=10 (Fn=6, Bn=1 valid); stack 1 has N=6 (same Fn=6 invalid via modifier).
  # `params_modifiers` override Fn per context, so selection-time budget pre-filtering is skipped
  # and only post-merge per-stack validation before v2 installation can catch this.
  modifier = ParamsModifier(
    cache_config=DBCacheConfig().reset(Fn_compute_blocks=6, Bn_compute_blocks=1))
  with pytest.raises(ValueError, match="at least one block can be skipped"):
    cache_dit.enable_cache(
      adapter,
      cache_config=DBCacheConfig(mode="v2", Fn_compute_blocks=1, Bn_compute_blocks=1),
      params_modifiers=[modifier, modifier],
    )
  try:
    assert not hasattr(t, "_cache_dit_v2_installer")
    assert not getattr(t, "_is_cached", False)
    with torch.no_grad():
      actual = t(hidden_states=x)
    assert torch.equal(actual, expected)
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_prevalidation_across_transformers_leaves_first_unwired():
  t_first = _PassBoundaryTransformer(num_blocks=8)
  t_second = _PassBoundaryTransformer(num_blocks=6)
  adapter = BlockAdapter(
    transformer=[t_first, t_second],
    blocks=[t_first.transformer_blocks, t_second.transformer_blocks],
    forward_pattern=[ForwardPattern.Pattern_3, ForwardPattern.Pattern_3],
  )
  # Fn=6, Bn=1 is valid for the 8-block first transformer and invalid for the 6-block second.
  with pytest.raises(ValueError, match="at least one block can be skipped"):
    cache_dit.enable_cache(
      adapter,
      cache_config=DBCacheConfig(mode="v2", Fn_compute_blocks=6, Bn_compute_blocks=1),
    )
  try:
    for t in (t_first, t_second):
      assert not hasattr(t, "_cache_dit_v2_installer")
      assert not getattr(t, "_is_cached", False)
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode", ["v1", "v2"])
@pytest.mark.parametrize("cfg_first", [False, True])
def test_separate_cfg_chunk_hook_hint_fires_on_next_pair_boundary(mode, cfg_first):
  # Mirrors KandinskyS2V / CausVid chunk hooks: `hint = cts + 1` (transformer-call units),
  # `policy="once"`, with `num_inference_steps=None` (B1 pre-pass refresh does not mask hint).
  import copy

  t, adapter = _pass_boundary_make(
    mode=mode,
    rdt=1e9,
    warmup=1,
    num_steps=None,
    extra={
      "enable_separate_cfg": True,
      "cfg_compute_first": cfg_first,
      "cfg_diff_compute_separate": False,
    },
  )
  x = torch.ones(1, 4)
  try:
    mgr = t._context_manager
    name = t._context_names[0]

    def run_chunk():
      trace, ctx_ids = [], []
      for _ in range(6):
        with torch.no_grad():
          t(hidden_states=x.clone())
        ctx = mgr.get_context(name)
        trace.append((ctx.executed_steps, len(ctx.get_cached_steps())))
        ctx_ids.append(id(ctx))
      return trace, ctx_ids

    chunk0_trace, chunk0_ids = run_chunk()
    ctx = mgr.get_context(name)
    ctx.cache_config = copy.deepcopy(ctx.cache_config)
    ctx.cache_config.force_refresh_step_hint = ctx.get_current_transformer_step() + 1
    ctx.cache_config.force_refresh_step_policy = "once"

    chunk1_trace, chunk1_ids = run_chunk()
    assert len(set(chunk0_ids)) == 1 and len(set(chunk1_ids)) == 1
    assert chunk1_ids[0] != chunk0_ids[0], "chunk hint failed to refresh context on next pass"
    assert chunk1_trace == chunk0_trace
    assert mgr.get_context(name).cache_config.force_refresh_step_hint is None
  finally:
    cache_dit.disable_cache(adapter)


def test_set_context_stale_instance_rebinds_registered_context():
  t, adapter = _pass_boundary_make(mode="v2", rdt=1e9, warmup=0, num_steps=2)
  x = torch.ones(1, 4)
  try:
    mgr = t._context_manager
    name = t._context_names[0]
    stale_ctx = mgr.get_context(name)
    for _ in range(3):
      with torch.no_grad():
        t(hidden_states=x.clone())
    live_ctx = mgr.get_context(name)
    assert live_ctx is not stale_ctx and mgr._cached_context_manager[name] is live_ctx
    assert live_ctx.executed_steps == 1  # mid-request on live context: must not refresh again

    resets = []
    orig_reset = mgr.reset_context

    def spy_reset(*args, **kwargs):
      resets.append(True)
      return orig_reset(*args, **kwargs)

    mgr.reset_context = spy_reset
    try:
      mgr.set_context(stale_ctx)
      assert mgr.get_context() is live_ctx
      mgr.set_context(stale_ctx)
      assert mgr.get_context() is live_ctx
    finally:
      mgr.reset_context = orig_reset
    assert resets == []
    assert mgr._cached_context_manager[name] is live_ctx
  finally:
    cache_dit.disable_cache(adapter)


def test_auxiliary_clear_history_pass_fault_rolls_back_history():
  t, adapter = _pass_boundary_make(
    mode="v2",
    rdt=1e9,
    warmup=0,
    num_steps=None,
    contract=V2Contract(
      auxiliary_inputs=frozenset({"aux_flag"}),
      force_compute_inputs=frozenset({"force_flag"}),
    ),
  )
  x = torch.ones(1, 4)
  try:
    with torch.no_grad():
      t(hidden_states=x.clone())
    ctx = t._context_manager.get_context(t._context_names[0])
    assert ctx.buffers, "expected residual buffers before auxiliary clear-history pass"
    es_before = ctx.executed_steps
    cached_before = list(ctx.get_cached_steps())
    bufs_before = {k: v.clone() for k, v in ctx.buffers.items()}

    t.fail_block = 7
    try:
      with pytest.raises(RuntimeError, match="injected failure"):
        with torch.no_grad():
          t(hidden_states=x.clone(), aux_flag=True, force_flag=True)
    finally:
      t.fail_block = -1

    assert ctx.executed_steps == es_before
    assert list(ctx.get_cached_steps()) == cached_before
    assert set(ctx.buffers) == set(bufs_before)
    for k, v in bufs_before.items():
      assert torch.equal(ctx.buffers[k], v)
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_snapshot_failure_degrades_without_breaking_forward(mode, monkeypatch, caplog):
  import logging
  from cache_dit.caching.cache_contexts import _pass_snapshot as ps

  def broken_shallow_copy(_val, _seen=None):
    raise TypeError("simulated container snapshot failure")

  monkeypatch.setattr(ps, "_shallow_container", broken_shallow_copy)
  monkeypatch.setattr(ps, "_WARNED_SNAPSHOT_FAILURE", False)

  # All 3 passes stay in warmup (full compute), so outputs must match uncached stock exactly.
  t, adapter = _pass_boundary_make(mode=mode, rdt=1e9, warmup=10, num_steps=None)
  stock = _PassBoundaryTransformer(num_blocks=8)
  x = torch.ones(1, 4)
  try:
    with caplog.at_level(logging.WARNING):
      for fn_off, mn_d in [(0.0, 10.0), (1.0, -20.0), (2.0, 30.0)]:
        got = _pass_boundary_run(t, x, fn_off, mn_d)
        exp = _pass_boundary_run(stock, x, fn_off, mn_d)
        assert torch.equal(got, exp)
    assert t._context_manager.get_context(t._context_names[0]).executed_steps == 3
    warns = [r for r in caplog.records if "cache pass snapshot failed" in r.getMessage()]
    assert len(warns) == 1
  finally:
    cache_dit.disable_cache(adapter)


_FAKE_GH_PY = '''#!/usr/bin/env python3
import json
import os
import subprocess
import sys


def _method_and_path(args):
  method = None
  if "-X" in args:
    method = args[args.index("-X") + 1]
  elif "--method" in args:
    method = args[args.index("--method") + 1]
  elif any(a in ("-f", "-F") for a in args):
    method = "POST"
  else:
    method = "GET"
  path = next((a for a in args if a.startswith("repos/")), "")
  return method, path


def _load_state():
  p = os.environ.get("FAKE_GH_STATE", "")
  if p and os.path.isfile(p):
    return json.loads(open(p, encoding="utf-8").read())
  return {}


def _save_state(state):
  p = os.environ.get("FAKE_GH_STATE", "")
  if p:
    with open(p, "w", encoding="utf-8") as fh:
      fh.write(json.dumps(state))


def main():
  args = sys.argv[1:]
  record = {"args": args}
  if "--input" in args:
    p = args[args.index("--input") + 1]
    if p != "-" and os.path.isfile(p):
      record["body"] = json.loads(open(p, encoding="utf-8").read())
  fields = {}
  for i, a in enumerate(args[:-1]):
    if a in ("-f", "-F"):
      kv = args[i + 1]
      if "=" in kv:
        k, v = kv.split("=", 1)
        if a == "-F" and v.startswith("@") and os.path.isfile(v[1:]):
          v = open(v[1:], encoding="utf-8").read()
        fields[k] = v
  if fields:
    record["fields"] = fields
  with open(os.environ["GH_CALLS_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(record) + "\\n")

  state = _load_state()
  method, raw_path = _method_and_path(args)
  path = raw_path.split("?", 1)[0]
  sha = os.environ.get("FAKE_GH_SHA", "a" * 40)
  if args and args[0] == "pr" and "view" in args:
    raw = {
      "state": os.environ.get("FAKE_GH_PR_STATE", "OPEN"),
      "isCrossRepository": False,
      "headRefOid": sha,
    }
  elif "/permission" in path:
    raw = {"role_name": "admin"}
  elif path.endswith("/check-runs") and method == "POST":
    if "--input" not in args:
      sys.stderr.write("fake gh: POST on check-runs list endpoint is invalid\\n")
      sys.exit(2)
    if os.environ.get("FAKE_GH_FAIL_CHECK_CREATE") == "1":
      sys.stderr.write("gh: Resource not accessible by integration (HTTP 403)\\n")
      sys.exit(1)
    if os.environ.get("FAKE_GH_FAIL_CHECK_CREATE_ONCE") == "1" and not state.get("create_timed_out"):
      state["create_timed_out"] = True
      created = state.setdefault("created_checks", [])
      created.append({
        "id": 777,
        "external_id": (record.get("body") or {}).get("external_id", ""),
      })
      _save_state(state)
      sys.stderr.write("fake gh: simulated client timeout after server created check run\\n")
      sys.exit(1)
    created = state.setdefault("created_checks", [])
    created.append({
      "id": 777,
      "external_id": (record.get("body") or {}).get("external_id", ""),
    })
    _save_state(state)
    raw = {"id": 777}
  elif path.endswith("/check-runs") and method == "GET":
    raw = {
      "check_runs": json.loads(os.environ.get("FAKE_GH_EXISTING_CHECKS", "[]"))
      + state.get("created_checks", []),
    }
  elif "/check-runs/" in path and method == "PATCH":
    fail_mode = os.environ.get("FAKE_GH_FAIL_CHECK_PATCH", "")
    if fail_mode == "always":
      sys.stderr.write("fake gh: simulated HTTP 500 on PATCH\\n")
      sys.exit(1)
    if fail_mode == "reject_summary" and len((record.get("body") or {}).get("output", {}).get("summary", "")) > 1000:
      sys.stderr.write("fake gh: simulated 422 on large output summary\\n")
      sys.exit(1)
    if fail_mode == "once" and not state.get("patch_failed_once"):
      state["patch_failed_once"] = True
      _save_state(state)
      sys.stderr.write("fake gh: simulated transient HTTP 500 on first PATCH\\n")
      sys.exit(1)
    raw = {"id": int(path.rsplit("/", 1)[-1])}
  elif path.endswith("/comments") and method == "GET":
    raw = json.loads(os.environ.get("FAKE_GH_EXISTING_COMMENTS", "[]"))
  elif "/comments" in path:
    raw = {"id": 888}
  elif "/commits/" in path:
    raw = {"sha": sha}
  else:
    raw = []

  if "--jq" in args:
    expr = args[args.index("--jq") + 1]
    proc = subprocess.run(["jq", "-r", expr], input=json.dumps(raw), text=True, capture_output=True)
    if proc.returncode != 0:
      sys.stderr.write(proc.stderr)
      sys.exit(proc.returncode)
    sys.stdout.write(proc.stdout)
  else:
    sys.stdout.write(json.dumps(raw))


if __name__ == "__main__":
  main()
'''


def _gh_call_method(call):
  args = call["args"]
  if "-X" in args:
    return args[args.index("-X") + 1]
  if "--method" in args:
    return args[args.index("--method") + 1]
  return "POST" if any(a in ("-f", "-F") for a in args) else "GET"


def _gpu_ci_script_dir():
  return Path(__file__).resolve().parents[2] / ".github" / "scripts" / "gpu-ci"


def _load_run_matrix():
  script = _gpu_ci_script_dir() / "run_matrix.py"
  spec = importlib.util.spec_from_file_location("gpu_ci_run_matrix_tests", script)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def _gpu_ci_threshold_args():
  return argparse.Namespace(
    python="python3",
    min_psnr_ulysses_baseline=20.0,
    min_psnr_cache=24.0,
    min_psnr_fp8_compile=18.0,
    min_psnr_ulysses_combo=17.0,
    min_ssim_ulysses_baseline=0.85,
    min_ssim_cache=0.85,
    min_ssim_fp8_compile=0.82,
    min_ssim_ulysses_combo=0.82,
  )


_HAS_SHELL_DEPS = all(shutil.which(cmd) is not None for cmd in ("bash", "jq", "python3"))


def _install_fake_gh(tmp_path, monkeypatch):
  tmp_path.mkdir(parents=True, exist_ok=True)
  gh_path = tmp_path / "gh"
  gh_path.write_text(_FAKE_GH_PY, encoding="utf-8")
  gh_path.chmod(0o755)
  calls_log = tmp_path / "gh_calls.jsonl"
  calls_log.write_text("", encoding="utf-8")
  monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
  monkeypatch.setenv("GH_CALLS_LOG", str(calls_log))
  monkeypatch.setenv("FAKE_GH_STATE", str(tmp_path / "fake_gh_state.json"))
  monkeypatch.setenv("FAKE_GH_SHA", "a" * 40)
  return calls_log


def _read_gh_calls(calls_log):
  return [
    json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines() if line.strip()
  ]


def _v1_cache_metrics():
  return {
    "optimization": "C0_DBCache_F1B0_W8I1M0MC3_R0.12_CFG0_T0O0_S12",
    "inference_time_s": 8.5,
    "cache_steps": 12,
    "s_tag_steps": 12,
    "compile_log_lines": 0,
    "v2_active_count": 0,
    "v2_stats_contexts": [],
    "v2_skipping_contexts": [],
    "auto_selected_stacks": [],
  }


def _v2_auto_metrics():
  metrics = _v1_cache_metrics()
  metrics.update({
    "optimization":
    "C0_DBCache_F1B0_W8I1M0MC3_R0.12_CFG0_V2_T0O0_S12",
    "v2_active_count":
    1,
    "v2_stats_contexts": [
      "single_transformer_blocks_222",
      "transformer_blocks_111",
    ],
    "v2_skipping_contexts": [
      "single_transformer_blocks_222",
      "transformer_blocks_111",
    ],
    "auto_selected_stacks": ["transformer_blocks", "single_transformer_blocks"],
  })
  return metrics


def _post_result_env(tmp_path, monkeypatch, gpu_result="success", check_run_id="777"):
  calls_log = _install_fake_gh(tmp_path / "bin", monkeypatch)
  runner_temp = tmp_path / "runner_temp"
  runner_temp.mkdir(exist_ok=True)
  results_dir = tmp_path / "results"
  results_dir.mkdir(exist_ok=True)
  # Intentionally non-conforming summary.md (raw HTML/link outside code spans) to
  # verify the Check Run path's own escaping as defense-in-depth.
  (results_dir / "summary.md").write_text(
    "### GPU CI matrix — PASS\n\n| Model | Cell | Details |\n|---|---|---|\n| flux | cache_v2 | <script>x</script> [link](https://evil.example) |\n",
    encoding="utf-8",
  )
  n_pass = 14 if gpu_result == "success" else (3 if gpu_result == "failure" else 0)
  cells_payload = [{"passed": i < n_pass} for i in range(14)]
  (results_dir / "summary.json").write_text(json.dumps({"cells": cells_payload}), encoding="utf-8")
  env = {
    "GH_TOKEN": "dummy-token",
    "REPOSITORY": "vipshop/cache-dit",
    "PR": "123",
    "GPU_RESULT": gpu_result,
    "RUN_URL": "https://github.com/vipshop/cache-dit/actions/runs/12345",
    "HEAD_SHA": "b" * 40,
    "RESULTS_DIR": str(results_dir),
    "RUNNER_TEMP": str(runner_temp),
    "CHECK_RUN_ID": check_run_id,
  }
  return env, calls_log


def test_gpu_ci_run_matrix_cell_specs_and_cache_overrides():
  rm = _load_run_matrix()
  args = _gpu_ci_threshold_args()
  cells = rm.build_cells("4", "5", "DBCache", args)
  kinds = [c["kind"] for c in cells]
  assert kinds == [
    "baseline",
    "ulysses2_baseline",
    "cache",
    "cache_v2",
    "auto_v2",
    "fp8_compile",
    "ulysses2_cache_fp8_compile",
  ]
  by_kind = {c["kind"]: c for c in cells}
  assert by_kind["cache"]["extra"] == ["--cache-config", "DBCache"]
  assert by_kind["cache"]["expect_v2"] is False and by_kind["cache"]["forbid_auto"] is True
  assert by_kind["cache_v2"]["extra"] == ["--cache-config", "type=DBCache,mode=v2,auto=false"]
  assert by_kind["cache_v2"]["expect_v2"] is True and by_kind["cache_v2"]["expect_auto"] is False
  assert by_kind["cache_v2"]["forbid_auto"] is True
  assert by_kind["auto_v2"]["extra"] == ["--cache-config", "type=DBCache,mode=v2,auto=true"]
  assert by_kind["auto_v2"]["expect_v2"] is True and by_kind["auto_v2"]["expect_auto"] is True
  assert by_kind["auto_v2"]["forbid_auto"] is False
  for kind in ("cache_v2", "auto_v2"):
    c = by_kind[kind]
    assert c["ref"] == "baseline" and c["dual"] is False
    assert c["min_psnr"] == args.min_psnr_cache and c["min_ssim"] == args.min_ssim_cache
    assert c["expect_cache"] is True and c["expect_compile"] is False

  got = rm.with_cache_overrides("DBCache,rdt=0.2", mode="v2", auto="true")
  assert got == "type=DBCache,rdt=0.2,mode=v2,auto=true"
  got = rm.with_cache_overrides("SeaCache,rdt=0.1", mode="v2", auto="false")
  assert got == "type=SeaCache,rdt=0.1,mode=v2,auto=false"
  got = rm.with_cache_overrides("type=DBCache,mode=v1,auto=true", mode="v2", auto="false")
  assert got == "type=DBCache,mode=v2,auto=false"

  v2_override_cells = rm.build_cells("4", "5", "type=DBCache,mode=v2", args)
  v2_by_kind = {c["kind"]: c for c in v2_override_cells}
  assert v2_by_kind["cache"]["expect_v2"] is True
  assert v2_by_kind["ulysses2_cache_fp8_compile"]["expect_v2"] is True
  assert v2_by_kind["baseline"]["expect_v2"] is False
  auto_override = rm.build_cells("4", "5", "DBCache,auto=true", args)
  assert auto_override[2]["forbid_auto"] is False and auto_override[2]["expect_v2"] is False


def test_gpu_ci_parse_log_metrics_rank_and_marker_filters(tmp_path):
  rm = _load_run_matrix()
  lines = [
    "\x1b[32m[12-29 00:26:19] [Cache-DiT]\x1b[0m Cache V2 pending on ToyModel: stacks=['a']",
    "[12-29 00:26:20] [Cache-DiT] Cache V2 active on ToyModel: 4 block dispatcher(s) installed.\r",
    "[rank1]: [12-29 00:26:20] [Cache-DiT] Cache V2 active on ToyModel: 4 block dispatcher(s) installed.",
    "(DiTWorker pid=12345) [12-29 00:26:20] [Cache-DiT] Auto selected stack 'ray_rank0_stack': ToyBlock x4, pattern X.",
    "[rank1]: [12-29 00:26:21] [Cache-DiT] Auto selected stack 'fake_stack': ToyBlock x4",
    "[12-29 00:26:21] [Cache-DiT] Auto selected stack 'blk_a': ToyBlock x4, pattern X.",
    "[12-29 00:26:21] [Cache-DiT] Auto selected stack 'blk_a': ToyBlock x4, pattern X.",
    "[12-29 00:26:21] [Cache-DiT] Auto selected stack 'blk_b': ToyBlock x4, pattern X.",
    "[12-29 00:26:22] [Cache-DiT] Cache V2 Stats: ToyModel, context=blk_a_111, dispatch_blocks=100, compute_blocks=100, decisions=4, cached_steps=3, forced_compute_passes=0",
    "[12-29 00:26:23] [Cache-DiT] Cache V2 Stats: ToyModel, context=blk_a_111, dispatch_blocks=200, compute_blocks=150, decisions=8, cached_steps=6, forced_compute_passes=0",
    "[12-29 00:26:23] [Cache-DiT] Cache V2 Stats: ToyModel, context=blk_b_222, dispatch_blocks=200, compute_blocks=200, decisions=8, cached_steps=0, forced_compute_passes=8",
    "[rank1]: [12-29 00:26:23] [Cache-DiT] Cache V2 Stats: ToyModel, context=evil_ctx, dispatch_blocks=200, compute_blocks=10, decisions=8, cached_steps=6",
    "- Optimization: C0_DBCache_F1B0_W8I1M0MC3_R0.12_CFG0_V2_T0O0_S6",
    "| Cache Steps | Diffs P00 |",
    "|---|---|",
    "| 6 | 0.1 |",
    "plain non-table line",
  ]
  log_path = tmp_path / "sample.log"
  log_path.write_bytes("\r\n".join(lines).encode("utf-8"))
  m = rm.parse_log_metrics(log_path)
  assert m["v2_active_count"] == 1, "pending and non-rank0 lines must not count as v2 active"
  assert m["v2_stats_contexts"] == ["blk_a_111", "blk_b_222"], "rank1 stats must be ignored"
  assert m["v2_skipping_contexts"] == ["blk_a_111"], "compute==dispatch or cached=0 must not count"
  assert m["auto_selected_stacks"] == ["ray_rank0_stack", "blk_a", "blk_b"]
  assert m["cache_steps"] == 6 and m["s_tag_steps"] == 6

  cells = {c["kind"]: c for c in rm.build_cells("4", "5", "DBCache", _gpu_ci_threshold_args())}
  # blk_b_222 reported Stats without skipping -> cache_v2 rejects it even though blk_a_111 skipped.
  assert rm.evaluate_runtime_gates(cells["cache_v2"], m) != []
  only_a = dict(m, v2_stats_contexts=["blk_a_111"], auto_selected_stacks=[])
  assert rm.evaluate_runtime_gates(cells["cache_v2"], only_a) == []


def test_gpu_ci_evaluate_runtime_gates_positive_and_false_green_controls():
  rm = _load_run_matrix()
  cells = {c["kind"]: c for c in rm.build_cells("4", "5", "DBCache", _gpu_ci_threshold_args())}
  v1_m = _v1_cache_metrics()
  v2_auto_m = _v2_auto_metrics()
  v2_plain_m = dict(
    v1_m,
    optimization="C0_DBCache_F1B0_W8I1M0MC3_R0.12_CFG0_V2_T0O0_S12",
    v2_active_count=1,
    v2_stats_contexts=["transformer_blocks_111"],
    v2_skipping_contexts=["transformer_blocks_111"],
  )

  assert rm.evaluate_runtime_gates(cells["cache"], v1_m) == []
  assert rm.evaluate_runtime_gates(cells["cache_v2"], v2_plain_m) == []
  assert rm.evaluate_runtime_gates(cells["auto_v2"], v2_auto_m) == []

  # Silent fallback to v1: DBCache tag and Cache Steps>0 are still present, v2 gates must fail.
  assert rm.evaluate_runtime_gates(cells["cache_v2"], v1_m) != []
  assert rm.evaluate_runtime_gates(cells["auto_v2"], v1_m) != []
  # V1 cache cell must also reject a silent flip to v2; auto_v2 rejects non-auto v2.
  assert rm.evaluate_runtime_gates(cells["cache"], v2_plain_m) != []
  assert rm.evaluate_runtime_gates(cells["auto_v2"], v2_plain_m) != []

  # auto=false cell that actually ran auto probing must fail forbid_auto even with V2 active.
  assert rm.evaluate_runtime_gates(cells["cache_v2"], v2_auto_m) != []

  # Auto selected two stacks but only one physically skipped -> both gates fail.
  partial_skip = dict(v2_auto_m, v2_skipping_contexts=["transformer_blocks_111"])
  errs = rm.evaluate_runtime_gates(cells["auto_v2"], partial_skip)
  assert any("single_transformer_blocks" in e for e in errs)
  assert rm.evaluate_runtime_gates(cells["cache_v2"], partial_skip) != []

  # Stack-name prefix collision: stack 'blocks' must not match context 'blocks_2_123'.
  collision = dict(
    v2_auto_m,
    auto_selected_stacks=["blocks"],
    v2_stats_contexts=["blocks_2_123"],
    v2_skipping_contexts=["blocks_2_123"],
  )
  assert rm.evaluate_runtime_gates(cells["auto_v2"], collision) != []
  exact_dotted = dict(
    v2_auto_m,
    auto_selected_stacks=["blocks_2"],
    v2_stats_contexts=["blocks_2_123"],
    v2_skipping_contexts=["blocks_2_123"],
  )
  assert rm.evaluate_runtime_gates(cells["auto_v2"], exact_dotted) == []

  # Tag claims V2 and active log exists, but all dispatched blocks ran -> fail.
  no_skip = dict(v2_plain_m, v2_skipping_contexts=[])
  assert rm.evaluate_runtime_gates(cells["cache_v2"], no_skip) != []


@pytest.mark.parametrize("cell_kind,overrides,expected", [
  ("cache_v2", {
    "optimization": ""
  }, "Optimization tag not found in log"),
  ("fp8_compile", {
    "optimization": "C1_float8_per_row",
    "compile_log_lines": 0
  }, "compile log line 'Compiling repeated blocks in transformer' not found"),
  ("cache_v2", {
    "compile_log_lines": 2
  }, "non-compile cell logged transformer compilation unexpectedly"),
  ("cache", {
    "s_tag_steps": 0
  }, "_S tag step count not > 0 (0)"),
  ("baseline", {
    "cache_steps": 3
  }, "non-cache cell unexpectedly cached 3 steps"),
])
def test_gpu_ci_legacy_gate_error_messages_pinned(cell_kind, overrides, expected):
  rm = _load_run_matrix()
  cells = {c["kind"]: c for c in rm.build_cells("4", "5", "DBCache", _gpu_ci_threshold_args())}
  base = _v1_cache_metrics()
  errs = rm.evaluate_runtime_gates(cells[cell_kind], dict(base, **overrides))
  assert expected in errs


def test_gpu_ci_run_one_cell_end_to_end_with_stubbed_subprocess(tmp_path, monkeypatch):
  import time

  import numpy as np
  from PIL import Image

  rm = _load_run_matrix()
  cells = {c["kind"]: c for c in rm.build_cells("4", "5", "DBCache", _gpu_ci_threshold_args())}
  checker = (np.indices((32, 32)).sum(axis=0) % 2 * 200).astype(np.uint8)
  pixels = np.stack([checker, checker, checker], axis=-1)
  base_img = tmp_path / "base.png"
  Image.fromarray(pixels).save(base_img)
  results_by_kind = {"baseline": {"image_path": str(base_img)}}

  log_text = "\n".join([
    "Cache V2 active on ToyModel: 8 block dispatcher(s) installed.",
    "Cache V2 Stats: ToyModel, context=transformer_blocks_1, dispatch_blocks=200, compute_blocks=120, decisions=10, cached_steps=4, forced_compute_passes=0",
    "| Cache Steps | Diffs P00 |",
    "|---|---|",
    "| 4 | 0.02 |",
    "- Optimization: C0_DBCache_F1B0_W8I1M0MC3_R0.12_CFG0_V2_T0O0_S4",
    "- Inference Time: 1.00s",
  ]) + "\n"

  def fake_run(cmd, cwd, env, log_path, timeout_s):
    Path(log_path).write_text(log_text, encoding="utf-8")
    save_idx = cmd.index("--save-path") + 1
    Image.fromarray(pixels).save(cmd[save_idx])
    assert env["CUDA_VISIBLE_DEVICES"] == "4"
    return 0, False, 1.0

  monkeypatch.setattr(rm, "run_cli_process", fake_run)
  monkeypatch.setattr(rm, "compute_psnr", lambda a, b: 99.0)
  monkeypatch.setattr(rm, "compute_ssim", lambda a, b: 0.99)

  rec = rm.run_one_cell(cells["cache_v2"], "flux", tmp_path, _gpu_ci_threshold_args(), tmp_path,
                        results_by_kind,
                        time.monotonic() + 600)
  assert rec["passed"] is True and rec["errors"] == []
  assert rec["cache_steps"] == 4 and rec["v2_skipping_contexts"] == ["transformer_blocks_1"]

  # Swap in a v1-looking log: the same cell fails its v2 gates and summary.json stays strict.
  log_text = log_text.replace("C0_DBCache_F1B0_W8I1M0MC3_R0.12_CFG0_V2_T0O0_S4",
                              "C0_DBCache_F1B0_W8I1M0MC3_R0.12_CFG0_T0O0_S4")
  rec2 = rm.run_one_cell(cells["cache_v2"], "flux", tmp_path, _gpu_ci_threshold_args(), tmp_path,
                         results_by_kind,
                         time.monotonic() + 600)
  assert rec2["passed"] is False and any("V2" in e for e in rec2["errors"])
  rm.write_summary([rec, rec2], tmp_path, "unit-test context")
  payload = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
  assert payload["passed"] is False and len(payload["cells"]) == 2
  skipped = rm.blank_record(cells["auto_v2"], "flux", "skipped_deadline")
  assert set(skipped) == set(rec)


def _gate_env(tmp_path, monkeypatch, input_pr="123"):
  calls_log = _install_fake_gh(tmp_path / "bin", monkeypatch)
  runner_temp = tmp_path / "runner_temp"
  runner_temp.mkdir(parents=True, exist_ok=True)
  event_file = tmp_path / "event.json"
  event_file.write_text(json.dumps({"sender": {"login": "DefTruth"}}), encoding="utf-8")
  out_file = tmp_path / "github_output"
  out_file.write_text("", encoding="utf-8")
  env = {
    "EVENT_NAME": "workflow_dispatch",
    "EVENT_PATH": str(event_file),
    "REPOSITORY": "vipshop/cache-dit",
    "GITHUB_OUTPUT": str(out_file),
    "GITHUB_SERVER_URL": "https://github.com",
    "GITHUB_RUN_ID": "12345",
    "GITHUB_RUN_ATTEMPT": "1",
    "ALLOWED_USERS": "DefTruth",
    "DEFAULT_GPUS": "4,5",
    "SENDER_LOGIN": "DefTruth",
    "INPUT_PR": input_pr,
    "INPUT_REF": "main",
    "INPUT_GPUS": "4,5",
    "INPUT_RECREATE_ENV": "false",
    "RUNNER_TEMP": str(runner_temp),
    "GH_TOKEN": "dummy-token",
  }
  return env, out_file, calls_log


def _parse_github_output(out_file):
  result = {}
  for line in out_file.read_text(encoding="utf-8").splitlines():
    if "=" in line:
      k, v = line.split("=", 1)
      result[k] = v
  return result


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
def test_gpu_ci_gate_creates_pr_check_run_and_is_idempotent(tmp_path, monkeypatch):
  env, out_file, calls_log = _gate_env(tmp_path, monkeypatch, input_pr="123")
  script = str(_gpu_ci_script_dir() / "gate.sh")

  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  out = _parse_github_output(out_file)
  assert out["run"] == "true" and out["check_run_id"] == "777" and out["pr"] == "123"

  calls = _read_gh_calls(calls_log)
  creates = [
    c for c in calls
    if "repos/vipshop/cache-dit/check-runs" in c["args"] and _gh_call_method(c) == "POST"
  ]
  assert len(creates) == 1
  body = creates[0]["body"]
  assert body["name"] == "GPU CI / matrix" and body["head_sha"] == "a" * 40
  assert body["status"] == "in_progress" and body["external_id"] == "cache-dit-gpu-ci:12345:1"
  assert "Content-Type: application/json" in creates[0]["args"]
  gets = [
    c for c in calls if "/commits/" in " ".join(c["args"]) and "check-runs" in " ".join(c["args"])
  ]
  assert gets and all(_gh_call_method(c) == "GET" and "--method" in c["args"] for c in gets)
  assert all(
    c.get("fields") == {
      "check_name": "GPU CI / matrix",
      "filter": "all",
      "per_page": "100"
    } for c in gets)
  ack_posts = [
    c for c in calls
    if "/issues/123/comments" in " ".join(c["args"]) and _gh_call_method(c) == "POST"
  ]
  assert len(ack_posts) == 1 and "GPU CI queued by @DefTruth" in ack_posts[0]["fields"]["body"]

  # Retry with an existing check run carrying our external_id: reuse id, never POST again.
  out_file.write_text("", encoding="utf-8")
  calls_log.write_text("", encoding="utf-8")
  Path(os.environ["FAKE_GH_STATE"]).unlink(missing_ok=True)
  monkeypatch.setenv("FAKE_GH_EXISTING_CHECKS",
                     json.dumps([{
                       "id": 555,
                       "external_id": "cache-dit-gpu-ci:12345:1",
                     }]))
  proc2 = subprocess.run(["bash", script],
                         env={
                           **os.environ,
                           **env
                         },
                         capture_output=True,
                         text=True)
  assert proc2.returncode == 0, proc2.stderr
  out2 = _parse_github_output(out_file)
  assert out2["check_run_id"] == "555"
  calls2 = _read_gh_calls(calls_log)
  posts2 = [
    c for c in calls2
    if "repos/vipshop/cache-dit/check-runs" in c["args"] and _gh_call_method(c) == "POST"
  ]
  assert posts2 == []


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
def test_gpu_ci_gate_create_timeout_recovers_via_external_id_without_second_post(
    tmp_path, monkeypatch):
  env, out_file, calls_log = _gate_env(tmp_path, monkeypatch, input_pr="123")
  monkeypatch.setenv("FAKE_GH_FAIL_CHECK_CREATE_ONCE", "1")
  script = str(_gpu_ci_script_dir() / "gate.sh")
  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  assert _parse_github_output(out_file)["check_run_id"] == "777"
  calls = _read_gh_calls(calls_log)
  posts = [
    c for c in calls
    if "repos/vipshop/cache-dit/check-runs" in c["args"] and _gh_call_method(c) == "POST"
  ]
  gets = [
    c for c in calls if "/commits/" in " ".join(c["args"]) and "check-runs" in " ".join(c["args"])
  ]
  assert len(posts) == 1, "timeout after server-side create must recover via GET, not re-POST"
  assert len(gets) == 2


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
def test_gpu_ci_gate_issue_comment_production_path_and_dedupe(tmp_path, monkeypatch):
  env, out_file, calls_log = _gate_env(tmp_path, monkeypatch, input_pr="")
  env["EVENT_NAME"] = "issue_comment"
  event_file = Path(env["EVENT_PATH"])
  comment_payload = {
    "issue": {
      "number": 123,
      "pull_request": {
        "url": "https://api.github.com/repos/vipshop/cache-dit/pulls/123"
      },
    },
    "comment": {
      "body": "/run-gpu-ci",
      "user": {
        "login": "DefTruth"
      },
      "id": 987654,
      "html_url": "https://github.com/vipshop/cache-dit/pull/123#issuecomment-987654",
    },
  }
  event_file.write_text(json.dumps(comment_payload), encoding="utf-8")
  script = str(_gpu_ci_script_dir() / "gate.sh")

  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  out = _parse_github_output(out_file)
  assert out["run"] == "true" and out["pr"] == "123" and out["check_run_id"] == "777"
  creates = [
    c for c in _read_gh_calls(calls_log)
    if "repos/vipshop/cache-dit/check-runs" in c["args"] and _gh_call_method(c) == "POST"
  ]
  assert len(creates) == 1 and creates[0]["body"]["head_sha"] == "a" * 40

  # Non-command comment skips without creating a check run.
  out_file.write_text("", encoding="utf-8")
  calls_log.write_text("", encoding="utf-8")
  Path(os.environ["FAKE_GH_STATE"]).unlink(missing_ok=True)
  comment_payload["comment"]["body"] = "please mention /run-gpu-ci inline only"
  event_file.write_text(json.dumps(comment_payload), encoding="utf-8")
  proc2 = subprocess.run(["bash", script],
                         env={
                           **os.environ,
                           **env
                         },
                         capture_output=True,
                         text=True)
  assert proc2.returncode == 0 and _parse_github_output(out_file).get("run") == "false"
  assert all("check-runs" not in " ".join(c["args"]) for c in _read_gh_calls(calls_log))

  # Duplicate delivery of an already-queued comment id skips via dedupe check.
  out_file.write_text("", encoding="utf-8")
  comment_payload["comment"]["body"] = "/run-gpu-ci"
  event_file.write_text(json.dumps(comment_payload), encoding="utf-8")
  monkeypatch.setenv(
    "FAKE_GH_EXISTING_COMMENTS",
    json.dumps([{
      "id": 888,
      "user": {
        "login": "github-actions[bot]"
      },
      "body": "<!-- cache-dit-gpu-ci:ack -->\ncomment_id=987654\n",
    }]))
  proc3 = subprocess.run(["bash", script],
                         env={
                           **os.environ,
                           **env
                         },
                         capture_output=True,
                         text=True)
  assert proc3.returncode == 0 and _parse_github_output(out_file).get("run") == "false"
  assert all("check-runs" not in " ".join(c["args"]) for c in _read_gh_calls(calls_log))


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
def test_gpu_ci_gate_without_pr_or_check_permission_failure_still_runs(tmp_path, monkeypatch):
  env, out_file, calls_log = _gate_env(tmp_path, monkeypatch, input_pr="")
  script = str(_gpu_ci_script_dir() / "gate.sh")
  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  out = _parse_github_output(out_file)
  assert out["run"] == "true" and out["check_run_id"] == ""
  calls = _read_gh_calls(calls_log)
  assert all("check-runs" not in " ".join(c["args"]) for c in calls)

  # PR mode with failing Check Run creation: fail-open after ack comment succeeded.
  out_file.write_text("", encoding="utf-8")
  calls_log.write_text("", encoding="utf-8")
  Path(os.environ["FAKE_GH_STATE"]).unlink(missing_ok=True)
  monkeypatch.setenv("FAKE_GH_FAIL_CHECK_CREATE", "1")
  env_pr = dict(env, INPUT_PR="123")
  proc2 = subprocess.run(["bash", script],
                         env={
                           **os.environ,
                           **env_pr
                         },
                         capture_output=True,
                         text=True)
  assert proc2.returncode == 0, proc2.stderr
  out2 = _parse_github_output(out_file)
  assert out2["run"] == "true" and out2["check_run_id"] == ""
  assert "::warning::Could not create GitHub Check Run" in proc2.stdout
  ack_posts = [
    c for c in _read_gh_calls(calls_log)
    if "/issues/123/comments" in " ".join(c["args"]) and _gh_call_method(c) == "POST"
  ]
  assert len(ack_posts) == 1


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
@pytest.mark.parametrize("gpu_result,expected_conclusion,expected_prefix", [
  ("success", "success", "GPU CI: PASS (14/14 cells)"),
  ("failure", "failure", "GPU CI: FAIL (3/14 cells)"),
  ("cancelled", "cancelled", "GPU CI: CANCELLED (0/14 cells)"),
])
def test_gpu_ci_post_result_updates_check_run_and_comment(tmp_path, monkeypatch, gpu_result,
                                                          expected_conclusion, expected_prefix):
  env, calls_log = _post_result_env(tmp_path, monkeypatch, gpu_result, check_run_id="777")
  script = str(_gpu_ci_script_dir() / "post_result.sh")
  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr

  calls = _read_gh_calls(calls_log)
  patches = [
    c for c in calls
    if "repos/vipshop/cache-dit/check-runs/777" in c["args"] and _gh_call_method(c) == "PATCH"
  ]
  assert len(patches) == 1
  assert "Content-Type: application/json" in patches[0]["args"]
  body = patches[0]["body"]
  assert body["status"] == "completed" and body["conclusion"] == expected_conclusion
  assert body["output"]["title"] == expected_prefix
  summary = body["output"]["summary"]
  assert "<script>" not in summary and "[link](" not in summary
  assert "&lt;script&gt;" in summary and len(summary) < 65535
  comment_posts = [
    c for c in calls
    if "issues/123/comments" in " ".join(c["args"]) and _gh_call_method(c) == "POST"
  ]
  assert len(comment_posts) == 1 and "## GPU CI:" in comment_posts[0]["fields"]["body"]


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
@pytest.mark.parametrize("mode,expect_rc,n_patches", [
  ("once", 0, 2),
  ("reject_summary", 0, 3),
  ("always", 1, 3),
])
def test_gpu_ci_post_result_patch_retry_and_minimal_fallback(tmp_path, monkeypatch, mode, expect_rc,
                                                             n_patches):
  env, calls_log = _post_result_env(tmp_path / mode, monkeypatch, "success", check_run_id="777")
  if mode == "reject_summary":
    md_file = Path(env["RESULTS_DIR"]) / "summary.md"
    md_file.write_text(md_file.read_text(encoding="utf-8") + "\n" + "x" * 5000, encoding="utf-8")
  monkeypatch.setenv("FAKE_GH_FAIL_CHECK_PATCH", mode)
  script = str(_gpu_ci_script_dir() / "post_result.sh")
  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == expect_rc, proc.stderr
  calls = _read_gh_calls(calls_log)
  patches = [
    c for c in calls
    if "repos/vipshop/cache-dit/check-runs/777" in c["args"] and _gh_call_method(c) == "PATCH"
  ]
  assert len(patches) == n_patches
  if mode == "reject_summary":
    first_out = patches[0]["body"]["output"]
    last_out = patches[-1]["body"]["output"]
    assert last_out["title"] == first_out["title"]
    assert len(last_out["summary"]) < 100 < len(first_out["summary"])
  comment_posts = [
    c for c in calls
    if "issues/123/comments" in " ".join(c["args"]) and _gh_call_method(c) == "POST"
  ]
  assert len(comment_posts) == 1, "sticky result comment must be posted before check-run update"
  if expect_rc != 0:
    assert "::error::" in proc.stdout and "in_progress" in proc.stdout


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
@pytest.mark.parametrize("check_run_id", ["", None, "abc; echo bad"])
def test_gpu_ci_post_result_without_valid_check_run_keeps_comment_only(
    tmp_path, monkeypatch, check_run_id):
  env, calls_log = _post_result_env(tmp_path, monkeypatch, "failure", check_run_id="")
  if check_run_id is None:
    env.pop("CHECK_RUN_ID")
  else:
    env["CHECK_RUN_ID"] = check_run_id
  script = str(_gpu_ci_script_dir() / "post_result.sh")
  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  calls = _read_gh_calls(calls_log)
  assert all("check-runs" not in " ".join(c["args"]) for c in calls)
  comment_posts = [
    c for c in calls
    if "issues/123/comments" in " ".join(c["args"]) and _gh_call_method(c) == "POST"
  ]
  assert len(comment_posts) == 1
  assert "authoritative GPU CI result" in comment_posts[0]["fields"]["body"]


def _strip_inline_code(text):
  """Strip complete single-line CommonMark inline code spans for assertions."""
  return re.sub(r"(?<!`)(`+)(?!`)(.*?)(?<!`)\1(?!`)", "", text)


def _unescaped_pipe_count(line):
  return len(re.findall(r"(?<!\\)\|", line))


def _injection_summary_records(rm):
  cells = {c["kind"]: c for c in rm.build_cells("4", "5", "DBCache", _gpu_ci_threshold_args())}
  base = rm.blank_record(cells["baseline"], "flux", "pass")
  base.update({"passed": True, "inference_time_s": 14.45, "optimization": "C0"})

  evil_opt = rm.blank_record(cells["cache"], "flux", "pass")
  evil_opt.update({
    "passed":
    True,
    "inference_time_s":
    8.5,
    "cache_steps":
    12,
    "psnr_db":
    31.72,
    "ssim":
    0.9706,
    "optimization":
    "`lead` a\\|b | <img src=x onerror=alert(1)> @DefTruth "
    "[click](https://evil.example) \x00 \r\n `tail",
  })

  evil_err = rm.blank_record(cells["cache_v2"], "flux", "fail")
  evil_err.update({
    "inference_time_s":
    9.1,
    "cache_steps":
    12,
    "psnr_db":
    30.0,
    "ssim":
    0.9,
    "errors": [
      "<script>alert(1)</script> @DefTruth [x](https://evil.example) <!-- hide -->",
      "pipe a\\|b and `tick` and ``double`` and trailing\\ \r\n next",
    ],
  })

  empty_opt = rm.blank_record(cells["auto_v2"], "flux", "pass")
  empty_opt.update({"passed": True, "inference_time_s": 8.6})
  return [base, evil_opt, evil_err, empty_opt]


_SUMMARY_HEADER = "| Model | Cell | GPUs | Result | Infer (s) | Speedup | Cache Steps | PSNR (dB) | SSIM | vs |"
_SUMMARY_SEP = "|---|---|---|---|---:|---:|---:|---:|---:|---|"
_DETAILS_HEADER = "| Cell | Details |"
_DETAILS_SEP = "|---|---|"


def _assert_split_summary_tables(text, n_rows):
  summary_part, marker, details_part = text.partition("#### Cell details")
  assert marker
  summary_lines = summary_part.splitlines()
  summary_tables = [line for line in summary_lines if line.startswith("|")]
  assert len(summary_tables) == 2 + n_rows
  assert summary_tables[0] == _SUMMARY_HEADER and summary_tables[1] == _SUMMARY_SEP
  assert all(_unescaped_pipe_count(line) == 11 for line in summary_tables)

  details_tables = [line for line in details_part.splitlines() if line.startswith("|")]
  assert len(details_tables) == 2 + n_rows
  assert details_tables[0] == _DETAILS_HEADER and details_tables[1] == _DETAILS_SEP
  assert all(_unescaped_pipe_count(line) == 3 for line in details_tables)
  return summary_tables, details_tables


def test_gpu_ci_write_summary_confines_untrusted_markdown_to_code_spans(tmp_path):
  rm = _load_run_matrix()
  records = _injection_summary_records(rm)
  context = "gpus=4,5, hf_models=`bad` @DefTruth <b>x</b>\r\nnext"
  rm.write_summary(records, tmp_path, context)
  md = (tmp_path / "summary.md").read_text(encoding="utf-8")

  assert "\x00" not in md and "\r" not in md
  assert not any(re.fullmatch(r"`+\s*", line) for line in md.splitlines())
  _, details_tables = _assert_split_summary_tables(md, len(records))
  for r, line in zip(records, details_tables[2:]):
    assert line.startswith(f"| {r['cell_id']} | ")

  outside = _strip_inline_code(md)
  for forbidden in ("<script", "<img", "<b>", "@DefTruth", "](", "https://evil.example", "<!--"):
    assert forbidden not in outside
  assert "<script>alert(1)</script>" in md and "@DefTruth" in md
  auto_line = next(line for line in details_tables if line.startswith("| flux_auto_v2 |"))
  assert "opt=`-`" in auto_line


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
def test_gpu_ci_post_result_comment_renders_markdown_table(tmp_path, monkeypatch):
  env, calls_log = _post_result_env(tmp_path, monkeypatch, "success", check_run_id="777")
  rm = _load_run_matrix()
  records = _injection_summary_records(rm)
  out_dir = Path(env["RESULTS_DIR"])
  rm.write_summary(records, out_dir, "gpus=4,5 @DefTruth <script>x</script>")

  script = str(_gpu_ci_script_dir() / "post_result.sh")
  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr

  calls = _read_gh_calls(calls_log)
  comment_posts = [
    c for c in calls
    if "issues/123/comments" in " ".join(c["args"]) and _gh_call_method(c) == "POST"
  ]
  assert len(comment_posts) == 1
  body = comment_posts[0]["fields"]["body"]
  assert "## GPU CI: PASS" in body
  assert not any(re.fullmatch(r"`+\s*", line) for line in body.splitlines())
  _assert_split_summary_tables(body, len(records))

  outside = _strip_inline_code(body.replace("<!-- cache-dit-gpu-ci:result -->", ""))
  for forbidden in ("<script", "<img", "@DefTruth", "https://evil.example", "<!--"):
    assert forbidden not in outside


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
def test_gpu_ci_post_result_truncates_summary_on_line_boundary(tmp_path, monkeypatch):
  env, calls_log = _post_result_env(tmp_path, monkeypatch, "success", check_run_id="777")
  rm = _load_run_matrix()
  cells = {c["kind"]: c for c in rm.build_cells("4", "5", "DBCache", _gpu_ci_threshold_args())}
  base = rm.blank_record(cells["cache"], "flux", "pass")
  base.update({
    "passed": True,
    "inference_time_s": 8.5,
    "cache_steps": 12,
    "optimization": "C0_DBCache"
  })
  rm.write_summary([base] * 1200, tmp_path, "gpus=4,5")
  summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
  n_table_lines = sum(1 for line in summary.splitlines() if line.startswith("|"))
  assert len(summary) > 60000
  (Path(env["RESULTS_DIR"]) / "summary.md").write_text(summary, encoding="utf-8")

  script = str(_gpu_ci_script_dir() / "post_result.sh")
  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr

  calls = _read_gh_calls(calls_log)
  comment_posts = [
    c for c in calls
    if "issues/123/comments" in " ".join(c["args"]) and _gh_call_method(c) == "POST"
  ]
  assert len(comment_posts) == 1
  body = comment_posts[0]["fields"]["body"]
  note = "... (summary truncated; see run artifacts) ..."
  assert len(body) < 65536
  assert f"\n\n{note}" in body
  assert body.rstrip().endswith(note)
  table_lines = [line for line in body.splitlines() if line.startswith("|")]
  assert 0 < len(table_lines) < n_table_lines
  assert all(_unescaped_pipe_count(line) in (3, 11) and line.endswith("|") for line in table_lines)


@pytest.mark.skipif(not _HAS_SHELL_DEPS, reason="bash, jq and python3 are required")
def test_gpu_ci_post_result_check_run_renders_split_tables(tmp_path, monkeypatch):
  env, calls_log = _post_result_env(tmp_path, monkeypatch, "success", check_run_id="777")
  rm = _load_run_matrix()
  records = _injection_summary_records(rm)
  rm.write_summary(records, Path(env["RESULTS_DIR"]), "gpus=4,5 <b>x</b>")

  script = str(_gpu_ci_script_dir() / "post_result.sh")
  proc = subprocess.run(["bash", script], env={**os.environ, **env}, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr

  patches = [
    c for c in _read_gh_calls(calls_log)
    if "repos/vipshop/cache-dit/check-runs/777" in c["args"] and _gh_call_method(c) == "PATCH"
  ]
  assert len(patches) == 1
  summary = patches[0]["body"]["output"]["summary"]
  assert len(summary) < 65535
  assert "<script" not in summary and "&lt;script&gt;" in summary
  _assert_split_summary_tables(summary, len(records))


@pytest.mark.parametrize("raw,expected", [
  ("", "`-`"),
  ("   \x00\x01 ", "`-`"),
  ("a|b", "`a|b`"),
  ("a\nb\tc", "`a b c`"),
  ("cat`", "`` cat` ``"),
  ("`cat", "`` `cat ``"),
  ("``x``", "``` ``x`` ```"),
])
def test_gpu_ci_inline_code_edge_cases(raw, expected):
  rm = _load_run_matrix()
  assert rm._inline_code(raw) == expected
  assert rm._inline_code("a|b", escape_pipe=True) == "`a\\|b`"
  long_run = "`" * 300
  span = rm._inline_code(long_run)
  assert span == "`" * 301 + " " + long_run + " " + "`" * 301


@contextmanager
def _capture_logger_records(logger_obj, level=logging.WARNING):
  """Capture records emitted to a specific logger even when propagate is False."""
  records = []

  class _Collector(logging.Handler):

    def emit(self, record):
      records.append(record)

  handler = _Collector(level=level)
  old_level = logger_obj.level
  logger_obj.addHandler(handler)
  logger_obj.setLevel(level)
  try:
    yield records
  finally:
    logger_obj.removeHandler(handler)
    logger_obj.setLevel(old_level)


def test_repeated_enable_cache_warns_and_keeps_existing_manager():
  """Repeated `enable_cache` keeps the original context manager and warns with remedies."""
  pipe = _small_pipe(_pipeline_cls())
  manager_before = None
  cache_dit.enable_cache(_adapter(pipe), cache_config=_config())
  try:
    manager_before = pipe._context_manager
    with _capture_logger_records(cache_adapter_module.logger) as records:
      cache_dit.enable_cache(
        _adapter(pipe),
        cache_config=_config(residual_diff_threshold=0.42),
      )
    no_op_warnings = [
      r.getMessage() for r in records
      if "enable_cache is a no-op on an already-cached target" in r.getMessage()
    ]
    assert len(no_op_warnings) == 1, [r.getMessage() for r in records]
    assert "refresh_context" in no_op_warnings[0]
    assert "disable_cache" in no_op_warnings[0]
    assert pipe._context_manager is manager_before
  finally:
    cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("cache_type_kwarg", [cache_dit.CacheType.NONE, "none", "NO_CACHE"])
def test_enable_cache_cache_type_none_kwarg_skips_cache(cache_type_kwarg):
  """`cache_type=NONE` via kwarg must skip cache wiring instead of enabling default DBCache."""
  pipe = _small_pipe(_pipeline_cls())
  adapter = _adapter(pipe)
  try:
    cache_dit.enable_cache(adapter, cache_type=cache_type_kwarg)
    assert not BlockAdapter.is_cached(pipe.transformer)
    assert not getattr(pipe, "_is_cached", False)
    assert not hasattr(pipe, "_context_manager")
  finally:
    cache_dit.disable_cache(pipe)


def test_enable_cache_cache_type_none_kwarg_preserves_other_configs(monkeypatch):
  """`cache_type=NONE` skips cache wiring while still applying `parallelism_config`."""
  from cache_dit import ParallelismConfig
  from cache_dit.caching import cache_interface as ci_module

  called = []

  def _fake_enable_parallelism(transformers, *args, **kwargs):
    called.append(list(transformers))
    return transformers

  monkeypatch.setattr(ParallelismConfig, "_get_world_size", lambda self: 2)
  monkeypatch.setattr(ci_module, "_enable_parallelism", _fake_enable_parallelism)
  monkeypatch.setattr(ci_module, "check_min_bn_blocks", lambda *args, **kwargs: None)
  monkeypatch.setattr(ci_module, "check_controlnet", lambda pipe: False)
  monkeypatch.setattr(ci_module, "validate_tp_compatibility", lambda *args, **kwargs: None)
  parallel_cfg = ParallelismConfig(ulysses_size=2)

  pipe = _small_pipe(_pipeline_cls())
  try:
    with mock.patch.object(ci_module, "CachedAdapter") as cached_cls:
      out = ci_module._enable_cache_impl(pipe,
                                         cache_type=cache_dit.CacheType.NONE,
                                         parallelism_config=parallel_cfg)
    assert out is pipe
    assert cached_cls.apply.call_count == 0
    assert len(called) == 1 and len(called[0]) >= 1
    assert not BlockAdapter.is_cached(pipe.transformer)
  finally:
    cache_dit.disable_cache(pipe)


def test_enable_cache_cache_type_dbcache_string_kwarg_enables_db_cache(monkeypatch):
  """Explicit `cache_type='DBCache'` string enables DBCache, also alongside `parallelism_config`."""
  from cache_dit import ParallelismConfig
  from cache_dit.caching import cache_interface as ci_module

  pipe = _small_pipe(_pipeline_cls())
  adapter = _adapter(pipe)
  try:
    cache_dit.enable_cache(adapter, cache_type="dbcache", cache_config=_config())
    assert BlockAdapter.is_cached(pipe.transformer) is True
  finally:
    cache_dit.disable_cache(pipe)

  monkeypatch.setattr(ParallelismConfig, "_get_world_size", lambda self: 2)
  called = []

  def _fake_enable_parallelism(transformers, *args, **kwargs):
    called.append(list(transformers))
    return transformers

  monkeypatch.setattr(ci_module, "_enable_parallelism", _fake_enable_parallelism)
  monkeypatch.setattr(ci_module, "check_min_bn_blocks", lambda *args, **kwargs: None)
  monkeypatch.setattr(ci_module, "check_controlnet", lambda pipe: False)
  monkeypatch.setattr(ci_module, "validate_tp_compatibility", lambda *args, **kwargs: None)
  parallel_cfg = ParallelismConfig(ulysses_size=2)

  pipe2 = _small_pipe(_pipeline_cls())
  adapter2 = _adapter(pipe2)
  try:
    out = ci_module._enable_cache_impl(adapter2,
                                       cache_type="DBCache",
                                       parallelism_config=parallel_cfg)
    assert out is adapter2
    assert BlockAdapter.is_cached(pipe2.transformer) is True
    assert len(called) == 1
  finally:
    cache_dit.disable_cache(pipe2)


def test_enable_cache_cache_type_none_kwarg_invalid_target_raises():
  """`cache_type=NONE` still validates the target type instead of silently ignoring it."""
  pipe = _small_pipe(_pipeline_cls())
  with pytest.raises(ValueError, match="not valid"):
    cache_dit.enable_cache({"a": 1}, cache_type=cache_dit.CacheType.NONE)
  cache_dit.disable_cache(pipe)


@pytest.mark.parametrize(
  "kwargs, match_text",
  [
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "cache_config": DBCacheConfig()
      },
      "conflicts with the cache_type in",
      id="none_vs_dbcache_config",
    ),
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "mode": "v2"
      },
      "cannot be combined with an explicit",
      id="none_vs_mode_kwarg_v2",
    ),
    pytest.param(
      {
        "cache_type": "NONE",
        "mode": "v1"
      },
      "cannot be combined with an explicit",
      id="none_vs_mode_kwarg_v1_str",
    ),
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "Fn_compute_blocks": 1
      },
      "deprecated cache kwargs",
      id="none_vs_deprecated_cache_kwarg",
    ),
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "enable_taylorseer": True
      },
      "deprecated TaylorSeer kwargs",
      id="none_vs_taylorseer_kwarg",
    ),
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "taylorseer_order": 2
      },
      "deprecated TaylorSeer kwargs",
      id="none_vs_taylorseer_order_kwarg",
    ),
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "residual_motion_scheduler": object()
      },
      "residual_motion_scheduler",
      id="none_vs_residual_motion_scheduler",
    ),
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "params_modifiers": ParamsModifier(cache_config=DBCacheConfig())
      },
      "`params_modifiers`",
      id="none_vs_params_modifiers",
    ),
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "calibrator_config": TaylorSeerCalibratorConfig()
      },
      "`calibrator_config`",
      id="none_vs_calibrator_config",
    ),
    pytest.param(
      {
        "cache_type": cache_dit.CacheType.NONE,
        "auto": True
      },
      "auto=True",
      id="none_vs_auto_true",
    ),
    pytest.param(
      {"cache_type": "not-a-cache-type"},
      "Unsupported cache_type value",
      id="typo_string",
    ),
    pytest.param(
      {"cache_type": 123},
      "Unsupported cache_type value",
      id="non_string_int",
    ),
    pytest.param(
      {
        "cache_type": "NONE",
        "cache_config": DBCacheConfig()
      },
      "conflicts with the cache_type in",
      id="str_none_vs_dbcache_config",
    ),
  ],
)
def test_enable_cache_cache_type_kwarg_conflicts_and_typos_raise(kwargs, match_text):
  """Contradictory or unrecognized `cache_type` kwarg values must fail closed with clear errors."""
  pipe = _small_pipe(_pipeline_cls())
  adapter = _adapter(pipe)
  try:
    with pytest.raises(ValueError, match=match_text):
      cache_dit.enable_cache(adapter, **kwargs)
    assert not BlockAdapter.is_cached(pipe.transformer)
  finally:
    cache_dit.disable_cache(pipe)


def test_dbcache_config_cache_type_none_still_rejected():
  """The documented `DBCacheConfig(cache_type=NONE)` rejection is unchanged."""
  pipe = _small_pipe(_pipeline_cls())
  adapter = _adapter(pipe)
  try:
    with pytest.raises(ValueError, match="Unsupported cache_type"):
      cache_dit.enable_cache(adapter,
                             cache_config=DBCacheConfig(cache_type=cache_dit.CacheType.NONE))
  finally:
    cache_dit.disable_cache(pipe)


def _summary_stats_module(residual_diffs, cfg_residual_diffs=None, accumulated_cached_steps=1):
  module = torch.nn.Module()
  module._cached_steps = [1]
  module._residual_diffs = dict(residual_diffs)
  module._accumulated_cached_steps = accumulated_cached_steps
  module._accumulated_executed_steps = 2
  module._accumulated_transformer_executed_steps = 2
  if cfg_residual_diffs is not None:
    module._cfg_cached_steps = [1]
    module._cfg_residual_diffs = dict(cfg_residual_diffs)
    module._cfg_accumulated_cached_steps = accumulated_cached_steps
  return module


def test_summary_quantiles_filter_negative_sentinels():
  """Summary residual diff quantiles ignore `-1.0`/`-2.0` markers and keep finite values."""
  module = _summary_stats_module({"0": -2.0, "1": -1.0, "2": 0.25, "3": 0.75})
  with _capture_logger_records(summary_logger, level=logging.INFO) as records:
    stats = _summary(module, details=True, logging=True)
  lines = [r.getMessage() for r in records]
  header_idx = next((i for i, line in enumerate(lines) if line.startswith("| Cache Steps |")), None)
  assert header_idx is not None, lines
  table_row = lines[header_idx + 2]
  cells = [c.strip() for c in table_row.strip("|").split("|")]
  assert cells[1] == "0.25", table_row
  assert cells[3] == "0.5", table_row
  assert cells[6] == "0.25", table_row
  assert "-2.0" not in table_row and "-1.0" not in table_row
  assert stats.residual_diffs == {"0": -2.0, "1": -1.0, "2": 0.25, "3": 0.75}
  assert any("Residual Diffs:" in line for line in lines)


def test_summary_quantiles_placeholder_row_when_only_sentinels():
  """All-sentinel diffs keep the `Cache Steps` integer row with `-` placeholders in diff columns."""
  module = _summary_stats_module(
    {
      "0": -1.0,
      "1": -2.0
    },
    cfg_residual_diffs={"0": -1.0},
    accumulated_cached_steps=4,
  )
  with _capture_logger_records(summary_logger, level=logging.INFO) as records:
    stats = _summary(module, details=True, logging=True)
  lines = [r.getMessage() for r in records]
  header_idx = next(i for i, line in enumerate(lines) if line.startswith("| Cache Steps |"))
  table_row = lines[header_idx + 2]
  cells = [c.strip() for c in table_row.strip("|").split("|")]
  assert cells == ["4"] + ["-"] * 7, table_row
  assert cells[0].isdigit()

  cfg_header_idx = next(i for i, line in enumerate(lines) if line.startswith("| CFG Cache Steps |"))
  cfg_row = lines[cfg_header_idx + 2]
  cfg_cells = [c.strip() for c in cfg_row.strip("|").split("|")]
  assert cfg_cells == ["4"] + ["-"] * 7, cfg_row

  assert stats.residual_diffs == {"0": -1.0, "1": -2.0}
  assert stats.accumulated_cached_steps == 4
  assert any("Residual Diffs:" in line for line in lines)
  assert any("showing '-' placeholders" in line for line in lines)


def test_summary_quantiles_normal_and_negative_zero_unchanged():
  """Finite non-negative residual diffs (including `-0.0`) keep exact prior quantiles."""
  module = _summary_stats_module({"0": -0.0, "1": 0.5, "2": 1.0})
  with _capture_logger_records(summary_logger, level=logging.INFO) as records:
    _summary(module, logging=True)
  lines = [r.getMessage() for r in records]
  header_idx = next(i for i, line in enumerate(lines) if line.startswith("| Cache Steps |"))
  table_row = lines[header_idx + 2]
  cells = [c.strip() for c in table_row.strip("|").split("|")]
  # p0=0.0, p25=0.25, p50=0.5, p75=0.75, p95=0.95, min=-0.0, max=1.0
  assert cells == ["1", "0.0", "0.25", "0.5", "0.75", "0.95", "-0.0", "1.0"], table_row


class _FindBlocksTinyBlock(torch.nn.Module):

  def forward(self, hidden_states, encoder_hidden_states=None):
    return hidden_states


def test_find_match_blocks_skips_empty_modulelist_and_selects_valid_stack():
  """`find_match_blocks` ignores empty ModuleLists across pattern and prefix modes."""
  from cache_dit.caching.block_adapters.block_adapters import logger as ba_logger

  class _WithValid(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.blocks = torch.nn.ModuleList()
      self.transformer_blocks = torch.nn.ModuleList(
        [_FindBlocksTinyBlock(), _FindBlocksTinyBlock()])

  combos = [
    (None, True),
    (None, False),
    (ForwardPattern.Pattern_0, True),
    (ForwardPattern.Pattern_0, False),
  ]
  with _capture_logger_records(ba_logger, level=logging.WARNING) as records:
    for pattern, check_prefixes in combos:
      before = len(records)
      blocks, name = BlockAdapter.find_match_blocks(
        _WithValid(),
        forward_pattern=pattern,
        check_prefixes=check_prefixes,
      )
      assert name == "transformer_blocks"
      assert len(blocks) == 2
      new_warnings = [r.getMessage() for r in records[before:]]
      assert new_warnings == [
        "Ignoring empty ModuleList attributes during block matching: blocks."
      ], new_warnings

  class _NoEmpty(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_FindBlocksTinyBlock()])

  with _capture_logger_records(ba_logger, level=logging.WARNING) as clean_records:
    blocks, name = BlockAdapter.find_match_blocks(_NoEmpty(),
                                                  forward_pattern=ForwardPattern.Pattern_0)
    assert name == "transformer_blocks" and len(blocks) == 1
  assert clean_records == [], [r.getMessage() for r in clean_records]


def test_find_match_blocks_all_empty_modulelists_raises_readable_value_error():
  """All-empty ModuleList candidates raise a readable ValueError naming the empty stacks."""
  from cache_dit.caching.block_adapters.block_adapters import logger as ba_logger

  class _OnlyEmpty(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.blocks = torch.nn.ModuleList()

  with _capture_logger_records(ba_logger, level=logging.WARNING) as records:
    with pytest.raises(ValueError,
                       match=re.escape("Auto selected transformer blocks failed")) as excinfo:
      BlockAdapter.find_match_blocks(_OnlyEmpty())
  assert str(excinfo.value).endswith("Empty ModuleList attributes were ignored: blocks.")
  warn_msgs = [r.getMessage() for r in records]
  assert warn_msgs == ["Ignoring empty ModuleList attributes during block matching: blocks."]


# R14: Ray wrapper teardown restores local state when actor shutdown fails.


class _RayTeardownSource:
  """Stand-in for the main-process transformer, recording `.to(device)` restores."""

  def __init__(self):
    self.moves = []

  def to(self, device):
    self.moves.append(device)
    return self


class _RayTeardownPipe:
  """Minimal callable whose class `enable_ray_pipeline_parallelism` swaps."""

  def __call__(self, value):
    return ("original", value)


class _RayShutdownActor:
  """Fake Ray actor whose `shutdown.remote()` returns a reference token."""

  def __init__(self, name):
    self.name = name
    self.shutdown_remote_calls = 0
    self.shutdown = SimpleNamespace(remote=self._shutdown_remote)

  def _shutdown_remote(self):
    self.shutdown_remote_calls += 1
    return f"ref:{self.name}"


def _ray_parallel_config():
  from cache_dit import ParallelismConfig

  return ParallelismConfig(ulysses_size=2, use_ray=True)


@pytest.fixture
def ray_engine_module(monkeypatch):
  """Import `cache_dit.ray.engine` without requiring the optional `ray` package.

  Real Ray is detected by its `ray.get` attribute: with `tests/` on `sys.path` (`python -m
  pytest`), the `tests/ray` namespace package can be imported as a top-level `ray` module even
  though it is not the Ray library. New fake-Ray tests must stay at the end of this file because
  the imported `cache_dit.ray.*` modules keep the fake bindings for the rest of the process (CI
  runs one test file per process).
  """

  try:
    imported_ray = importlib.import_module("ray")
  except ImportError:
    imported_ray = None
  if imported_ray is None or not hasattr(imported_ray, "get"):
    monkeypatch.setitem(sys.modules, "ray", types.ModuleType("ray"))
  from cache_dit.ray import engine as ray_engine

  return ray_engine


@pytest.fixture
def fake_ray_engines(ray_engine_module, monkeypatch):
  """Swap the engine classes so wrapper enable/disable never starts a Ray cluster."""

  state = {"fail_shutdown": True, "created": []}

  class _FakeEngine:

    def __init__(self, *args, **kwargs):
      self.world_size = 2
      self.shutdown_calls = 0
      state["created"].append(self)

    def shutdown(self):
      self.shutdown_calls += 1
      if state["fail_shutdown"]:
        raise RuntimeError("RayActorError: worker died (OOM)")

  monkeypatch.setattr(ray_engine_module, "RayParallelEngine", _FakeEngine)
  monkeypatch.setattr(ray_engine_module, "RayPipelineEngine", _FakeEngine)
  return state


def _ray_parallel_engine_stub(ray_engine_module, *, actors, timeout=None, auto_shutdown=True):
  engine = object.__new__(ray_engine_module.RayParallelEngine)
  engine._actors = list(actors)
  engine.parallelism_config = SimpleNamespace(ray_shutdown_timeout_s=timeout,
                                              ray_auto_shutdown=auto_shutdown)
  engine._ray_initialized_by_engine = True
  engine._source_transformer = None
  engine._source_device = None
  engine._transfer_dir = None
  return engine


def test_ray_module_disable_restores_the_transformer_after_engine_shutdown_error(fake_ray_engines):
  from cache_dit.ray import wrapper

  transformer = _transformer()
  hidden_states = torch.ones(1, 4, 8)
  encoder_hidden_states = torch.ones(1, 4, 8)
  with torch.no_grad():
    expected = transformer(hidden_states=hidden_states,
                           encoder_hidden_states=encoder_hidden_states,
                           return_dict=False)
  original_forward = transformer.forward
  original_to = transformer.to
  config = _ray_parallel_config()

  assert wrapper.enable_ray_module_parallelism(transformer, config) is transformer
  assert getattr(transformer, "_cache_dit_ray_enabled", False)
  engine = fake_ray_engines["created"][-1]
  assert transformer._cache_dit_ray_engine is engine

  with _capture_logger_records(wrapper.logger) as records:
    wrapper.disable_ray_module_parallelism(transformer)

  assert engine.shutdown_calls == 1
  messages = [r.getMessage() for r in records]
  assert any("worker died (OOM)" in message for message in messages), messages
  # A failed engine shutdown must not leak any wrapper state or the proxied methods.
  assert not hasattr(transformer, "_cache_dit_ray_enabled")
  assert not hasattr(transformer, "_cache_dit_ray_engine")
  assert not hasattr(transformer, "_cache_dit_ray_original_forward")
  assert not hasattr(transformer, "_cache_dit_ray_original_to")
  assert transformer.forward == original_forward
  assert transformer.to == original_to
  with torch.no_grad():
    restored = transformer(hidden_states=hidden_states,
                           encoder_hidden_states=encoder_hidden_states,
                           return_dict=False)
  assert torch.equal(restored, expected)

  # The restored transformer must be enable-able again instead of being skipped.
  with _capture_logger_records(wrapper.logger) as records:
    wrapper.enable_ray_module_parallelism(transformer, config)
  assert [m for m in (r.getMessage() for r in records) if "already enabled" in m] == []
  assert len(fake_ray_engines["created"]) == 2
  assert transformer._cache_dit_ray_engine is fake_ray_engines["created"][-1]
  assert getattr(transformer, "_cache_dit_ray_enabled", False)
  wrapper.disable_ray_module_parallelism(transformer)
  assert not hasattr(transformer, "_cache_dit_ray_enabled")


def test_ray_pipeline_disable_restores_the_class_after_engine_shutdown_error(fake_ray_engines):
  from cache_dit.ray import wrapper

  pipe = _RayTeardownPipe()
  original_class = pipe.__class__
  config = _ray_parallel_config()
  wrapper.enable_ray_pipeline_parallelism(pipe, config)
  engine = fake_ray_engines["created"][-1]
  assert pipe.__class__ is not original_class
  assert getattr(pipe, "_cache_dit_ray_pipeline_enabled", False)
  assert pipe._cache_dit_ray_pipeline_engine is engine

  with _capture_logger_records(wrapper.logger) as records:
    wrapper.disable_ray_pipeline_parallelism(pipe)

  assert engine.shutdown_calls == 1
  assert any("worker died (OOM)" in r.getMessage() for r in records)
  assert pipe.__class__ is original_class
  assert not hasattr(pipe, "_cache_dit_ray_pipeline_enabled")
  assert not hasattr(pipe, "_cache_dit_ray_pipeline_engine")
  assert not hasattr(pipe, "_cache_dit_ray_pipeline_original_class")
  assert pipe("x") == ("original", "x")

  with _capture_logger_records(wrapper.logger) as records:
    wrapper.enable_ray_pipeline_parallelism(pipe, config)
  assert [m for m in (r.getMessage() for r in records) if "already enabled" in m] == []
  assert pipe.__class__ is not original_class
  assert len(fake_ray_engines["created"]) == 2
  wrapper.disable_ray_pipeline_parallelism(pipe)
  assert pipe.__class__ is original_class


def test_ray_disable_normal_shutdown_keeps_a_quiet_and_idempotent_restore(fake_ray_engines):
  from cache_dit.ray import wrapper

  fake_ray_engines["fail_shutdown"] = False
  config = _ray_parallel_config()
  transformer = _transformer()
  wrapper.enable_ray_module_parallelism(transformer, config)
  engine = fake_ray_engines["created"][-1]
  with _capture_logger_records(wrapper.logger) as records:
    wrapper.disable_ray_module_parallelism(transformer)
  assert engine.shutdown_calls == 1
  assert [r for r in records if r.levelno >= logging.WARNING] == []
  assert not _cache_dit_attributes(transformer)
  wrapper.disable_ray_module_parallelism(transformer)
  assert engine.shutdown_calls == 1

  pipe = _RayTeardownPipe()
  original_class = pipe.__class__
  wrapper.enable_ray_pipeline_parallelism(pipe, config)
  pipe_engine = fake_ray_engines["created"][-1]
  with _capture_logger_records(wrapper.logger) as records:
    wrapper.disable_ray_pipeline_parallelism(pipe)
  assert pipe_engine.shutdown_calls == 1
  assert pipe.__class__ is original_class
  assert [r for r in records if r.levelno >= logging.WARNING] == []
  wrapper.disable_ray_pipeline_parallelism(pipe)
  assert pipe_engine.shutdown_calls == 1


def test_ray_parallel_engine_shutdown_cleans_up_after_actor_error(ray_engine_module, monkeypatch):
  killed = []
  shutdown = mock.Mock()
  get = mock.Mock(side_effect=RuntimeError("RayActorError: worker died (OOM)"))
  fake_ray = SimpleNamespace(get=get, kill=killed.append, shutdown=shutdown)
  monkeypatch.setattr(ray_engine_module, "ray", fake_ray)
  monkeypatch.setattr(ray_engine_module, "maybe_empty_cache", lambda: None)
  actors = [_RayShutdownActor("rank0"), _RayShutdownActor("rank1")]
  source = _RayTeardownSource()
  engine = _ray_parallel_engine_stub(ray_engine_module, actors=actors, timeout=None)
  engine._source_transformer = source
  engine._source_device = torch.device("cuda", 0)

  with pytest.raises(RuntimeError, match="worker died"):
    engine.shutdown()

  # timeout=None keeps the original unbounded wait over every shutdown reference.
  assert get.call_args.args[0] == ["ref:rank0", "ref:rank1"]
  assert killed == actors
  assert engine._actors == []
  shutdown.assert_called_once_with()
  assert engine._ray_initialized_by_engine is False
  assert source.moves == [torch.device("cuda", 0)]
  assert engine._source_device is None


def test_ray_parallel_engine_shutdown_timeout_kills_pending_actors(ray_engine_module, monkeypatch):
  actors = [_RayShutdownActor("rank0"), _RayShutdownActor("rank1")]
  killed = []
  wait = mock.Mock(return_value=(["ref:rank0"], ["ref:rank1"]))
  get = mock.Mock(return_value=["ok"])
  fake_ray = SimpleNamespace(get=get, kill=killed.append, wait=wait, shutdown=mock.Mock())
  monkeypatch.setattr(ray_engine_module, "ray", fake_ray)
  engine = _ray_parallel_engine_stub(ray_engine_module,
                                     actors=actors,
                                     timeout=0.5,
                                     auto_shutdown=False)

  with _capture_logger_records(ray_engine_module.logger) as records:
    engine.shutdown()

  wait.assert_called_once_with(["ref:rank0", "ref:rank1"], num_returns=2, timeout=0.5)
  assert get.call_args.args[0] == ["ref:rank0"]
  assert killed == actors
  assert engine._actors == []
  fake_ray.shutdown.assert_not_called()
  assert any("Timed out waiting for 1 Ray worker(s) to shutdown" in r.getMessage()
             for r in records), [r.getMessage() for r in records]


def test_ray_parallel_engine_shutdown_success_is_idempotent(ray_engine_module, monkeypatch,
                                                            tmp_path):
  actors = [_RayShutdownActor("rank0"), _RayShutdownActor("rank1")]
  killed = []
  get = mock.Mock(return_value=["ok", "ok"])
  shutdown = mock.Mock()
  fake_ray = SimpleNamespace(get=get, kill=killed.append, shutdown=shutdown)
  monkeypatch.setattr(ray_engine_module, "ray", fake_ray)
  monkeypatch.setattr(ray_engine_module, "maybe_empty_cache", lambda: None)
  source = _RayTeardownSource()
  transfer_dir = tmp_path / "ray-transfer"
  transfer_dir.mkdir()
  (transfer_dir / "transformer.safetensors").write_bytes(b"weights")
  engine = _ray_parallel_engine_stub(ray_engine_module, actors=actors, timeout=None)
  engine._source_transformer = source
  engine._source_device = torch.device("cuda", 1)
  engine._transfer_dir = transfer_dir

  engine.shutdown()

  assert [actor.shutdown_remote_calls for actor in actors] == [1, 1]
  assert killed == actors
  assert engine._actors == []
  shutdown.assert_called_once_with()
  assert source.moves == [torch.device("cuda", 1)]
  assert engine._source_device is None
  assert not transfer_dir.exists()
  assert engine._transfer_dir is None

  engine.shutdown()
  assert len(killed) == 2
  shutdown.assert_called_once_with()
  assert source.moves == [torch.device("cuda", 1)]


def test_ray_module_disable_restores_to_before_engine_shutdown(ray_engine_module, monkeypatch):
  """The engine must restore the main-process device through the restored `.to`, not the stub."""
  from cache_dit.ray import wrapper

  restored_to_calls = []

  class _FakeEngine:

    def __init__(self, transformer, *args, **kwargs):
      self.transformer = transformer
      self.world_size = 2

    def shutdown(self):
      # Mirrors RayParallelEngine.shutdown restoring the main-process transformer device.
      self.transformer.to(torch.device("cuda", 0))
      restored_to_calls.append(self.transformer.to)

  monkeypatch.setattr(ray_engine_module, "RayParallelEngine", _FakeEngine)
  transformer = _transformer()
  to_calls = []

  def recording_to(self, *args, **kwargs):
    to_calls.append(args[0] if args else kwargs.get("device"))
    return self

  transformer.to = types.MethodType(recording_to, transformer)
  original_to = transformer.to
  wrapper.enable_ray_module_parallelism(transformer, _ray_parallel_config())
  assert transformer.to != original_to

  wrapper.disable_ray_module_parallelism(transformer)

  assert to_calls == [torch.device("cuda", 0)]
  assert restored_to_calls == [original_to]
  assert transformer.to == original_to
  assert not hasattr(transformer, "_cache_dit_ray_original_to")


def test_ray_parallel_engine_shutdown_cleanup_survives_runtime_shutdown_error(
    ray_engine_module, monkeypatch, tmp_path):
  actors = [_RayShutdownActor("rank0"), _RayShutdownActor("rank1")]
  killed = []
  get = mock.Mock(return_value=["ok", "ok"])
  shutdown = mock.Mock(side_effect=RuntimeError("ray.shutdown failed"))
  fake_ray = SimpleNamespace(get=get, kill=killed.append, shutdown=shutdown)
  monkeypatch.setattr(ray_engine_module, "ray", fake_ray)
  monkeypatch.setattr(ray_engine_module, "maybe_empty_cache", lambda: None)
  source = _RayTeardownSource()
  transfer_dir = tmp_path / "ray-transfer"
  transfer_dir.mkdir()
  (transfer_dir / "transformer.safetensors").write_bytes(b"weights")
  engine = _ray_parallel_engine_stub(ray_engine_module, actors=actors, timeout=None)
  engine._source_transformer = source
  engine._source_device = torch.device("cuda", 0)
  engine._transfer_dir = transfer_dir

  with _capture_logger_records(ray_engine_module.logger) as records:
    engine.shutdown()

  shutdown.assert_called_once_with()
  assert killed == actors
  assert engine._actors == []
  assert source.moves == [torch.device("cuda", 0)]
  assert engine._source_device is None
  assert not transfer_dir.exists()
  assert engine._transfer_dir is None
  assert any(r.exc_info is not None for r in records), [r.getMessage() for r in records]

  # A secondary ray.shutdown failure must not mask the original actor error.
  fake_ray.get = mock.Mock(side_effect=RuntimeError("RayActorError: worker died (OOM)"))
  second_source = _RayTeardownSource()
  second = _ray_parallel_engine_stub(ray_engine_module,
                                     actors=[_RayShutdownActor("rank0")],
                                     timeout=None)
  second._source_transformer = second_source
  second._source_device = torch.device("cuda", 1)
  with pytest.raises(RuntimeError, match="worker died"):
    second.shutdown()
  assert second_source.moves == [torch.device("cuda", 1)]
  assert second._source_device is None


def _quant_route_module():

  class _QuantRouteModule(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.linear = torch.nn.Linear(2, 2)

    def forward(self, x):
      return self.linear(x)

  return _QuantRouteModule()


def _quant_route_pipe(components):
  from diffusers import DiffusionPipeline

  class _QuantRoutePipe(DiffusionPipeline):

    def __init__(self):
      super().__init__()
      self.register_modules(**components)

  return _QuantRoutePipe()


def _patch_quant_route(monkeypatch):
  import cache_dit.caching.cache_interface as ci_module
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))
  calls = []

  def fake_quantize(module, quantize_config=None):
    calls.append((module, quantize_config))
    return module

  monkeypatch.setattr(ci_module, "quantize", fake_quantize)
  return calls


def test_quantize_components_missing_rejected_before_any_quantize(monkeypatch):
  from cache_dit import QuantizeConfig

  calls = _patch_quant_route(monkeypatch)
  transformer = _quant_route_module()
  text_encoder = _quant_route_module()
  pipe = _quant_route_pipe({"transformer": transformer, "text_encoder": text_encoder})
  config = QuantizeConfig(quant_type="float8_per_row",
                          components_to_quantize=["transformer", "nonexistent_component_xyz"])
  with pytest.raises(ValueError) as excinfo:
    cache_dit.enable_cache(pipe, quantize_config=config)
  message = str(excinfo.value)
  assert "nonexistent_component_xyz" in message
  assert "transformer" in message
  assert "Available components" in message
  assert "are not found in the pipeline" in message
  assert calls == []
  assert pipe.transformer is transformer

  dict_config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "transformer": {},
      "missing_dict_component": {},
    },
  )
  with pytest.raises(ValueError, match="missing_dict_component"):
    cache_dit.enable_cache(pipe, quantize_config=dict_config)
  assert calls == []


def test_quantize_components_list_dict_mapping_unchanged(monkeypatch):
  from cache_dit import QuantizeConfig

  calls = _patch_quant_route(monkeypatch)
  transformer = _quant_route_module()
  text_encoder = _quant_route_module()
  text_encoder_2 = _quant_route_module()
  pipe = _quant_route_pipe({
    "transformer": transformer,
    "text_encoder": text_encoder,
    "text_encoder_2": text_encoder_2,
  })
  list_config = QuantizeConfig(quant_type="float8_per_row",
                               components_to_quantize=["transformer", "text_encoder"])
  cache_dit.enable_cache(pipe, quantize_config=list_config)
  assert len(calls) == 2
  assert calls[0][0] is transformer
  assert calls[0][1].components_to_quantize == ["transformer"]
  assert calls[1][0] is text_encoder_2
  assert calls[1][1].components_to_quantize == ["text_encoder"]
  assert getattr(text_encoder_2, "_actual_module_name", None) == "text_encoder_2"

  calls.clear()
  pipe2 = _quant_route_pipe({
    "transformer": _quant_route_module(),
    "text_encoder": _quant_route_module(),
  })
  transformer2 = pipe2.transformer
  text_encoder2 = pipe2.text_encoder
  dict_config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "text_encoder": {
        "quant_type": "float8_weight_only"
      },
      "transformer": {
        "quant_type": "float8_per_block"
      },
    },
  )
  cache_dit.enable_cache(pipe2, quantize_config=dict_config)
  by_module = {id(module): cfg for module, cfg in calls}
  assert len(calls) == 2
  assert by_module[id(transformer2)].components_to_quantize == ["transformer"]
  assert by_module[id(transformer2)].quant_type == "float8_per_block"
  assert by_module[id(text_encoder2)].components_to_quantize == ["text_encoder"]
  assert by_module[id(text_encoder2)].quant_type == "float8_weight_only"

  calls.clear()
  default_pipe = _quant_route_pipe({
    "transformer": _quant_route_module(),
    "text_encoder": _quant_route_module(),
  })
  default_transformer = default_pipe.transformer
  cache_dit.enable_cache(default_pipe, quantize_config=QuantizeConfig(quant_type="float8_per_row"))
  assert len(calls) == 1
  assert calls[0][0] is default_transformer
  assert calls[0][1].components_to_quantize is None


def test_quantize_config_type_guard_and_optimized_subprocess(monkeypatch, tmp_path):
  calls = _patch_quant_route(monkeypatch)
  pipe = _quant_route_pipe({"transformer": _quant_route_module()})
  with pytest.raises(TypeError, match="quantize_config should be of type QuantizeConfig"):
    cache_dit.enable_cache(pipe, quantize_config="not-a-config")
  assert calls == []

  script = """\
import sys

import torch
from diffusers import DiffusionPipeline

import cache_dit
import cache_dit.caching.cache_interface as ci_module
from cache_dit import QuantizeConfig
from cache_dit.quantization.backend import QuantizeBackend

expected_optimize = __EXPECTED_OPTIMIZE__
if sys.flags.optimize != expected_optimize:
  raise SystemExit(f"optimize flag mismatch: {sys.flags.optimize} != {expected_optimize}")
QuantizeBackend.is_supported = classmethod(lambda cls, *args, **kwargs: True)

calls = []
ci_module.quantize = (
  lambda module, quantize_config=None: calls.append((module, quantize_config)) or module)


class ToyModule(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.linear = torch.nn.Linear(2, 2)

  def forward(self, x):
    return self.linear(x)


class ToyPipe(DiffusionPipeline):

  def __init__(self):
    super().__init__()
    self.register_modules(transformer=ToyModule(), text_encoder=ToyModule())


pipe = ToyPipe()
config = QuantizeConfig(quant_type="float8_per_row",
                        components_to_quantize=["transformer", "nonexistent_component_xyz"])
try:
  cache_dit.enable_cache(pipe, quantize_config=config)
except ValueError as error:
  message = str(error)
  if ("nonexistent_component_xyz" not in message or "Available components" not in message
      or calls):
    raise SystemExit(f"unexpected ValueError state: {message!r} / {calls!r}")
else:
  raise SystemExit("missing component was silently accepted")

try:
  cache_dit.enable_cache(ToyPipe(), quantize_config="not-a-config")
except TypeError as error:
  if "should be of type QuantizeConfig" not in str(error):
    raise SystemExit(f"unexpected TypeError: {error!r}")
else:
  raise SystemExit("non-QuantizeConfig was silently accepted")

print("OPTIMIZE_OK", sys.flags.optimize, len(calls))
"""
  src_root = Path(cache_dit.__file__).resolve().parents[1]
  repo_root = src_root.parent
  env = os.environ.copy()
  entries = [str(src_root), str(repo_root)]
  existing = env.get("PYTHONPATH")
  if existing:
    entries.append(existing)
  env["PYTHONPATH"] = os.pathsep.join(entries)
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ""
  for optimized in (False, True):
    args = [sys.executable]
    if optimized:
      args.append("-O")
    args += ["-B", "-c", script.replace("__EXPECTED_OPTIMIZE__", str(int(optimized)))]
    result = subprocess.run(args,
                            cwd=str(tmp_path),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=180)
    assert result.returncode == 0, (optimized, result.stdout, result.stderr)
    assert f"OPTIMIZE_OK {int(optimized)} 0" in result.stdout
