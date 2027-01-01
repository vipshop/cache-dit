"""Warnings for cache configurations that run without ever hitting the cache.

A zero-hit context is not an error on its own, but two silent misconfigurations look identical to a
working cache: a warmup window longer than the steps a transformer actually runs, and a
`params_modifiers` list shorter than the cache contexts.
"""
import pytest
import torch

import cache_dit
from cache_dit import (
  BlockAdapter,
  DBCacheConfig,
  ForwardPattern,
  ParamsModifier,
)
from cache_dit.caching.cache_adapters import cache_adapter as cache_adapter_mod
from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter
from utils import RandTransformer2DModel_Pattern_0_1_2

NUM_BLOCKS = 4
STEPS = 4
LONG_WARMUP = STEPS + 4


@pytest.fixture(autouse=True)
def _propagate_cache_adapter_logs(monkeypatch):
  # pytest < 9.1 does not capture loggers with propagate=False in caplog.
  monkeypatch.setattr(cache_adapter_mod.logger, "propagate", True)


class _Pipe:
  """Local pipeline class so patching `__call__` stays isolated from other test files."""

  def __init__(self):
    self.transformer = RandTransformer2DModel_Pattern_0_1_2(num_blocks=NUM_BLOCKS)

  def __call__(self, hidden_states, encoder_hidden_states, num_inference_steps: int = STEPS):
    for _ in range(num_inference_steps):
      self.transformer(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        return_dict=False,
      )


def _adapter(pipe):
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )


def _run(pipe, steps: int = STEPS):
  pipe(
    hidden_states=torch.randn(1, 4, 8, 8),
    encoder_hidden_states=torch.randn(1, 4, 8, 8),
    num_inference_steps=steps,
  )


def _run_transformer_only(cache_config: DBCacheConfig):
  transformer = RandTransformer2DModel_Pattern_0_1_2(num_blocks=NUM_BLOCKS)
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )
  cache_dit.enable_cache(adapter, cache_config=cache_config)
  hidden_states = torch.randn(1, 4, 8, 8)
  encoder_hidden_states = torch.randn(1, 4, 8, 8)
  for _ in range(STEPS):
    transformer(
      hidden_states=hidden_states,
      encoder_hidden_states=encoder_hidden_states,
      return_dict=False,
    )


def _zero_hit_warnings(caplog):
  return [r.getMessage() for r in caplog.records if "hit the cache 0 times" in r.getMessage()]


def test_zero_hit_context_warns_about_the_warmup_window(caplog):
  """A warmup window longer than the run leaves every step a warmup step."""

  pipe = _Pipe()
  cache_dit.enable_cache(
    _adapter(pipe),
    cache_config=DBCacheConfig(
      max_warmup_steps=LONG_WARMUP,
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
    ),
  )

  with caplog.at_level("WARNING"):
    _run(pipe)

  warnings = _zero_hit_warnings(caplog)
  assert warnings, "a context that never hit the cache did not warn"
  assert any("max_warmup_steps" in message for message in warnings), warnings


def test_hitting_context_does_not_warn(caplog):
  """The warning must not fire for a cache that actually engaged."""

  pipe = _Pipe()
  cache_dit.enable_cache(
    _adapter(pipe),
    cache_config=DBCacheConfig(
      max_warmup_steps=1,
      residual_diff_threshold=1e9,
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
    ),
  )

  with caplog.at_level("WARNING"):
    _run(pipe)

  assert not _zero_hit_warnings(caplog), _zero_hit_warnings(caplog)


def test_zero_hit_context_warns_once_per_context(caplog):
  """A second inference must not repeat the warning for the same context."""

  pipe = _Pipe()
  cache_dit.enable_cache(
    _adapter(pipe),
    cache_config=DBCacheConfig(
      max_warmup_steps=LONG_WARMUP,
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
    ),
  )

  with caplog.at_level("WARNING"):
    _run(pipe)
    first = len(_zero_hit_warnings(caplog))
    caplog.clear()
    _run(pipe)
    second = len(_zero_hit_warnings(caplog))

  assert first == 1
  assert second == 0, "the same context warned twice"


def test_max_cached_steps_zero_is_not_reported_as_a_misconfiguration(caplog):
  """`max_cached_steps=0` is an explicit opt-out, so zero hits is the requested behaviour."""

  pipe = _Pipe()
  cache_dit.enable_cache(
    _adapter(pipe),
    cache_config=DBCacheConfig(
      max_warmup_steps=1,
      max_cached_steps=0,
      residual_diff_threshold=1e9,
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
    ),
  )

  with caplog.at_level("WARNING"):
    _run(pipe)

  assert not _zero_hit_warnings(caplog), _zero_hit_warnings(caplog)


def test_transformer_only_context_warns_about_the_warmup_window(caplog):
  """A transformer-only adapter has no per-call wrapper, so the persistent path must warn too."""

  with caplog.at_level("WARNING"):
    _run_transformer_only(
      DBCacheConfig(
        max_warmup_steps=LONG_WARMUP,
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        num_inference_steps=STEPS,
      ))

  assert _zero_hit_warnings(caplog), "the persistent path did not warn about a zero-hit context"


def test_healthy_transformer_only_cache_does_not_warn(caplog):
  """A persistent context must not warn while it is still inside its warmup window."""

  with caplog.at_level("WARNING"):
    _run_transformer_only(
      DBCacheConfig(
        max_warmup_steps=1,
        residual_diff_threshold=1e9,
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        num_inference_steps=STEPS,
      ))

  assert not _zero_hit_warnings(caplog), _zero_hit_warnings(caplog)


def test_too_few_params_modifiers_warns_about_the_unconfigured_contexts(caplog):
  """A modifier list shorter than the block groups leaves the tail on the base config."""

  pipe = _Pipe()
  blocks = pipe.transformer.transformer_blocks
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=[blocks, blocks],
    blocks_name=["transformer_blocks", "transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
    params_modifiers=[ParamsModifier(cache_config=DBCacheConfig(max_warmup_steps=1))],
    skip_post_init=True,
  )
  adapter = BlockAdapter.normalize(adapter)

  with caplog.at_level("WARNING"):
    flatten_contexts, _ = CachedAdapter.modify_context_params(
      adapter,
      cache_config=DBCacheConfig(max_warmup_steps=8),
    )

  assert len(flatten_contexts) == 2
  warnings = [
    r.getMessage() for r in caplog.records if "keep the base cache config" in r.getMessage()
  ]
  assert warnings, "a modifier list shorter than the block groups did not warn"


def test_params_modifiers_shorter_than_the_transformer_list_is_rejected():
  """One modifier for two transformers must raise a clear ValueError instead of a bare assert."""

  pipe = _Pipe()
  blocks = pipe.transformer.transformer_blocks
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=[pipe.transformer, pipe.transformer],
    blocks=[blocks, blocks],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
    params_modifiers=[ParamsModifier(cache_config=DBCacheConfig(max_warmup_steps=1))],
    skip_post_init=True,
  )

  with pytest.raises(ValueError, match="one ParamsModifier per cache context"):
    BlockAdapter.normalize(adapter)


def test_transformer_only_context_without_a_step_count_is_not_judged(caplog):
  """Without `num_inference_steps` there is no run-finished signal, so nothing is reported."""

  with caplog.at_level("WARNING"):
    _run_transformer_only(
      DBCacheConfig(
        max_warmup_steps=LONG_WARMUP,
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
      ))

  assert not _zero_hit_warnings(caplog), _zero_hit_warnings(caplog)


def test_grouped_params_modifiers_with_an_empty_group_are_accepted():
  """`[[PM], []]` states per transformer which groups it configures, so it is not a mismatch."""

  pipe = _Pipe()
  blocks = pipe.transformer.transformer_blocks
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=[pipe.transformer, pipe.transformer],
    blocks=[blocks, blocks],
    blocks_name=["transformer_blocks", "transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
    params_modifiers=[[ParamsModifier(cache_config=DBCacheConfig(max_warmup_steps=1))], []],
    skip_post_init=True,
  )

  normalized = BlockAdapter.normalize(adapter)
  assert len(normalized.params_modifiers) == 2


def test_bare_params_modifier_still_works_for_one_transformer():
  """`params_modifiers=ParamsModifier(...)` is a documented spelling and must not be rejected."""

  pipe = _Pipe()
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
    params_modifiers=ParamsModifier(cache_config=DBCacheConfig(max_warmup_steps=1)),
  )

  normalized = BlockAdapter.normalize(adapter)
  assert len(normalized.params_modifiers) == 1


def test_params_modifiers_matching_the_transformer_list_is_accepted():
  """The rejection must not fire for the documented shape: one modifier per transformer."""

  pipe = _Pipe()
  blocks = pipe.transformer.transformer_blocks
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=[pipe.transformer, pipe.transformer],
    blocks=[blocks, blocks],
    blocks_name=["transformer_blocks", "transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
    params_modifiers=[
      ParamsModifier(cache_config=DBCacheConfig(max_warmup_steps=1)),
      ParamsModifier(cache_config=DBCacheConfig(max_warmup_steps=2)),
    ],
    skip_post_init=True,
  )

  normalized = BlockAdapter.normalize(adapter)
  assert len(normalized.params_modifiers) == 2


def _enable_transformer_cache(transformer, cache_config: DBCacheConfig):
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )
  cache_dit.enable_cache(adapter, cache_config=cache_config)
  return adapter


def _run_fresh_transformer(transformer, steps: int = STEPS):
  for _ in range(steps):
    transformer(
      hidden_states=torch.randn(1, 4, 8, 8),
      encoder_hidden_states=torch.randn(1, 4, 8, 8),
      return_dict=False,
    )


def _zero_hit_cache_config(**overrides) -> DBCacheConfig:
  config = dict(
    max_warmup_steps=1,
    residual_diff_threshold=0.1,
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    num_inference_steps=STEPS,
  )
  config.update(overrides)
  return DBCacheConfig(**config)


def _single_context(transformer):
  context, = transformer._context_manager._cached_context_manager.values()
  return context


def test_quantized_zero_hit_hints_residual_diffs_above_the_threshold(caplog):
  """A quantized context whose residuals never reach the threshold gets a concrete hint."""

  import statistics

  torch.manual_seed(0)
  transformer = RandTransformer2DModel_Pattern_0_1_2(num_blocks=NUM_BLOCKS)
  transformer._is_quantized = True
  adapter = _enable_transformer_cache(transformer, _zero_hit_cache_config())

  with caplog.at_level("WARNING"):
    _run_fresh_transformer(transformer)

  context = _single_context(transformer)
  diffs = sorted(float(value) for value in context.residual_diffs.values())
  assert diffs and min(diffs) >= 0.1, diffs
  warnings = _zero_hit_warnings(caplog)
  assert len(warnings) == 1, warnings
  message = warnings[0]
  assert "Quantized residuals" in message, message
  assert f"min={min(diffs):.3f}" in message, message
  assert f"P50={statistics.median(diffs):.3f}" in message, message
  assert "residual_diff_threshold=0.1" in message, message
  assert f"around {round(statistics.median(diffs), 3)}" in message, message
  assert "PSNR/SSIM" in message, message

  caplog.clear()
  with caplog.at_level("WARNING"):
    _run_fresh_transformer(transformer)
  assert not _zero_hit_warnings(caplog), _zero_hit_warnings(caplog)
  cache_dit.disable_cache(adapter)


def test_unquantized_zero_hit_keeps_the_original_threshold_warning(caplog):
  """The quantized hint must not leak into a regular float transformer's warning."""

  torch.manual_seed(0)
  transformer = RandTransformer2DModel_Pattern_0_1_2(num_blocks=NUM_BLOCKS)
  adapter = _enable_transformer_cache(transformer, _zero_hit_cache_config())

  with caplog.at_level("WARNING"):
    _run_fresh_transformer(transformer)

  context = _single_context(transformer)
  warnings = _zero_hit_warnings(caplog)
  expected = (
    f"Cache context '{context.name}' ran {STEPS} step(s) and hit the cache 0 times "
    f"(residual_diff_threshold=0.1, max_cached_steps={context.cache_config.max_cached_steps}). "
    "The threshold may be too strict, or steps_computation_mask may mark every step as compute.")
  assert warnings == [expected], warnings
  cache_dit.disable_cache(adapter)


def test_quantized_hitting_context_does_not_warn(caplog):
  """A quantized cache that actually engages must stay silent."""

  torch.manual_seed(0)
  transformer = RandTransformer2DModel_Pattern_0_1_2(num_blocks=NUM_BLOCKS)
  transformer._is_quantized = True
  adapter = _enable_transformer_cache(transformer,
                                      _zero_hit_cache_config(residual_diff_threshold=1e9))

  with caplog.at_level("WARNING"):
    _run_fresh_transformer(transformer)

  assert not _zero_hit_warnings(caplog), _zero_hit_warnings(caplog)
  cache_dit.disable_cache(adapter)


def test_quantized_warmup_zero_hit_does_not_blame_residual_diffs(caplog):
  """A warmup-only zero-hit context blames the warmup window, not the residual threshold."""

  torch.manual_seed(0)
  transformer = RandTransformer2DModel_Pattern_0_1_2(num_blocks=NUM_BLOCKS)
  transformer._is_quantized = True
  adapter = _enable_transformer_cache(transformer,
                                      _zero_hit_cache_config(max_warmup_steps=LONG_WARMUP))

  with caplog.at_level("WARNING"):
    _run_fresh_transformer(transformer)

  warnings = _zero_hit_warnings(caplog)
  assert warnings, "a warmup-only zero-hit context did not warn"
  assert all("max_warmup_steps" in message for message in warnings), warnings
  assert all("Quantized residuals" not in message for message in warnings), warnings
  cache_dit.disable_cache(adapter)
