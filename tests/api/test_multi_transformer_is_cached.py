"""Regression test for the class-vs-instance `_is_cached` bug.

`CachedAdapter.create_context` sets `_is_cached` on `block_adapter.pipe.__class__`
but `_context_manager` on the instance. Transformer-only usage (no real pipeline)
wraps each transformer in its own `FakeDiffusionPipeline()` instance, but all such
instances share one class -- exactly what happens for multi-DiT pipelines like
MiniMax-H3, which build one BlockAdapter per DiT module. Enabling cache on a second
transformer used to see the first transformer's class-level `_is_cached` flag and
skip creating its own context manager, crashing with an AttributeError.
"""
import gc

import pytest

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern
from utils import RandTransformer2DModel_Pattern_0_1_2


def test_enable_cache_on_two_independent_transformers():
  gc.collect()

  transformer_a = RandTransformer2DModel_Pattern_0_1_2(pattern=ForwardPattern.Pattern_0)
  transformer_b = RandTransformer2DModel_Pattern_0_1_2(pattern=ForwardPattern.Pattern_0)

  adapter_a = cache_dit.enable_cache(
    BlockAdapter(
      transformer=transformer_a,
      blocks=transformer_a.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_0,
    ),
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      residual_diff_threshold=0.05,
    ),
  )

  # Second, independent transformer: its BlockAdapter gets its own fresh
  # FakeDiffusionPipeline() instance, but that instance shares a class with
  # transformer_a's. This used to crash with:
  #   AttributeError: 'FakeDiffusionPipeline' object has no attribute '_context_manager'
  adapter_b = cache_dit.enable_cache(
    BlockAdapter(
      transformer=transformer_b,
      blocks=transformer_b.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_0,
    ),
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      residual_diff_threshold=0.05,
    ),
  )

  assert hasattr(transformer_b, "_context_manager")
  assert transformer_a._context_manager is not transformer_b._context_manager

  cache_dit.disable_cache(adapter_a)
  cache_dit.disable_cache(adapter_b)

  del transformer_a, transformer_b, adapter_a, adapter_b
  gc.collect()


def test_is_cached_multi_transformer_adapter_and_list_require_all():
  """`is_cached` must report all wired transformers, not only the first one."""
  gc.collect()
  transformer_a = RandTransformer2DModel_Pattern_0_1_2(pattern=ForwardPattern.Pattern_0)
  transformer_b = RandTransformer2DModel_Pattern_0_1_2(pattern=ForwardPattern.Pattern_0)
  adapter = cache_dit.enable_cache(
    BlockAdapter(
      transformer=[transformer_a, transformer_b],
      blocks=[transformer_a.transformer_blocks, transformer_b.transformer_blocks],
      forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
    ),
    cache_config=DBCacheConfig(Fn_compute_blocks=1, Bn_compute_blocks=0),
  )
  try:
    assert BlockAdapter.is_cached(transformer_a) is True
    assert BlockAdapter.is_cached(transformer_b) is True
    assert BlockAdapter.is_cached([transformer_a, transformer_b]) is True

    cache_dit.disable_cache(transformer_b)
    assert BlockAdapter.is_cached(transformer_a) is True
    assert BlockAdapter.is_cached(transformer_b) is False
    assert BlockAdapter.is_cached([transformer_a, transformer_b]) is False

    # Shadow the shared FakeDiffusionPipeline class flag with an instance attribute so only the
    # transformers' wiring state decides this adapter's result.
    adapter.pipe._is_cached = True
    assert BlockAdapter.is_cached(adapter) is False

    cache_dit.enable_cache(
      adapter,
      cache_config=DBCacheConfig(Fn_compute_blocks=1, Bn_compute_blocks=0),
    )
    assert BlockAdapter.is_cached([transformer_a, transformer_b]) is True
    assert BlockAdapter.is_cached(adapter) is True
  finally:
    cache_dit.disable_cache(transformer_a)
    cache_dit.disable_cache(transformer_b)
    adapter.pipe._is_cached = False

  assert BlockAdapter.is_cached([]) is False
  with pytest.raises(AssertionError):
    BlockAdapter.is_cached([object()])
