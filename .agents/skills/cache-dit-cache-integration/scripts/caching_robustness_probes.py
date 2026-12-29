import logging
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

import cache_dit
from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter
from cache_dit.caching.cache_interface import _enable_cache_impl
from cache_dit.caching.cache_blocks.pattern_utils import apply_stats
from cache_dit.caching.cache_contexts.cache_manager import CachedContextManager
from cache_dit.caching.cache_contexts.calibrators.dmd import DMDState
import cache_dit.caching.cache_contexts.calibrators.foca as foca_module
from cache_dit.caching.cache_contexts.calibrators.foca import FoCaState
from cache_dit.caching.cache_contexts.calibrators.svd import SVDCalibrator
from cache_dit.caching.cache_contexts.context_manager import ContextManager


def make_manager(config):
  manager = CachedContextManager(persistent_context=True)
  manager.new_context(name="probe", cache_config=config)
  manager.set_context("probe")
  return manager


def probe_yaml_cache_type(repo):
  path = repo / "examples" / "configs" / "cache_seacache.yaml"
  config = cache_dit.load_configs(str(path))["cache_config"]
  result = {
    "type": type(config.cache_type).__name__,
    "value": str(config.cache_type),
  }
  try:
    ContextManager(config.cache_type)
    result["manager"] = "accepted"
  except Exception as error:
    result["manager"] = f"{type(error).__name__}: {error}"
  return result


def apply_as_a_forward_would(manager):
  # A forward only applies the cached value after `can_cache` said yes, so a refusal is the
  # observation and never a defect of `apply_cache`.
  try:
    manager.apply_cache(torch.ones(1), prefix="Bn")
    return "accepted"
  except Exception as error:
    return f"{type(error).__name__}: {error}"


def probe_static_mask_cold_start():
  config = cache_dit.DBCacheConfig(
    max_warmup_steps=0,
    steps_computation_mask=[0, 1],
    steps_computation_policy="static",
  )
  manager = make_manager(config)
  manager.mark_step_begin()
  decision = manager.can_cache(torch.ones(1), prefix="Fn")
  outcome = apply_as_a_forward_would(manager) if decision else "not reached"
  return {"can_cache": decision, "apply_cache": outcome}


def probe_threshold_precedes_shape_check():
  manager = make_manager(cache_dit.DBCacheConfig())
  similar = manager.similarity(torch.ones(2), torch.ones(3), threshold=1.0)
  return {"different_shapes_similar_at_threshold_1": similar}


def probe_zero_denominator():
  manager = make_manager(cache_dit.DBCacheConfig())
  similar = manager.similarity(torch.zeros(2), torch.zeros(2), threshold=0.1)
  diff = manager.get_current_step_residual_diff()
  return {"similar": similar, "diff": diff, "diff_is_nan": math.isnan(diff)}


def probe_static_mask_bounds():
  cold = {}
  for warmup in (0, 8):
    manager = make_manager(
      cache_dit.DBCacheConfig(
        max_warmup_steps=warmup,
        steps_computation_mask=[0, 1],
        steps_computation_policy="static",
      ))
    manager.mark_step_begin()
    decision = manager.can_cache(torch.ones(1), prefix="Fn")
    outcome = (apply_as_a_forward_would(manager) if decision else "not reached")
    cold[f"warmup_{warmup}"] = {"can_cache": decision, "apply_cache": outcome}
  manager = make_manager(
    cache_dit.DBCacheConfig(
      max_warmup_steps=0,
      steps_computation_mask=[1, 0, 1],
      steps_computation_policy="static",
    ))
  # The way a sampling loop drives it: a computed step stores its Fn and Bn values, a cached
  # step reuses them. Without the stores the static branch would only ever see a cold start.
  tail = []
  for step in range(7):
    manager.mark_step_begin()
    value = torch.full((1, ), 10.0 * (step + 1))
    if manager.can_cache(value, prefix="Fn"):
      tail.append(True)
    else:
      tail.append(False)
      manager.set_Fn_buffer(value, prefix="Fn")
      manager.set_Bn_buffer(value, prefix="Bn")
  return {"cold_start": cold, "mask_101_seven_steps": tail}


def probe_similarity_nonfinite():
  manager = make_manager(cache_dit.DBCacheConfig())
  manager.similarity(torch.zeros(2), torch.zeros(2), threshold=0.1)
  nan_diff = manager.get_current_step_residual_diff()
  nan_accumulated = manager.get_accumulated_residual_diff()
  manager = make_manager(cache_dit.DBCacheConfig())
  manager.similarity(torch.zeros(2), torch.ones(2), threshold=0.1)
  inf_diff = manager.get_current_step_residual_diff()
  inf_accumulated = manager.get_accumulated_residual_diff()
  manager = make_manager(cache_dit.DBCacheConfig())
  manager.get_context().extra_cache_config.important_condition_threshold = 0.1
  t1 = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])
  manager.similarity(t1, torch.ones_like(t1), threshold=0.1)
  return {
    "zero_zero_diff": nan_diff,
    "zero_zero_accumulated": nan_accumulated,
    "zero_one_diff": inf_diff,
    "zero_one_accumulated": inf_accumulated,
    "partial_zero_token_diff": manager.get_current_step_residual_diff(),
    "partial_zero_token_accumulated": manager.get_accumulated_residual_diff(),
  }


def probe_svd_zero_then_nonzero():
  calibrator = SVDCalibrator(tau=0.9, beta=0.9, predictor="ema")
  calibrator.mark_step_begin()
  calibrator.update(torch.zeros(1, 2, 4))
  calibrator.mark_step_begin()
  calibrator.update(torch.full((1, 2, 4), 5.0))
  calibrator.mark_step_begin()
  prediction = calibrator.approximate()
  return {
    "all_finite": bool(torch.isfinite(prediction).all()),
    "has_nan": bool(torch.isnan(prediction).any()),
    "has_inf": bool(torch.isinf(prediction).any()),
  }


def probe_dmd_invalid_precision():
  try:
    state = DMDState(history=4, svd_precision="typo")
  except ValueError as error:
    # The typo is refused when the state is built; nothing is left to drive.
    return {"refused_at_construction": True, "message": str(error)}
  for value in (0.0, 1.0, 2.0, 3.0):
    state.mark_step_begin()
    state.update(torch.full((1, 2), value))
  state.mark_step_begin()
  prediction = state.approximate()
  fit = state._fit[0][0] if state._fit is not None else "fit_missing"
  return {
    "refused_at_construction": False,
    "fit": fit,
    "plain_reuse": bool(torch.equal(prediction, state.snapshots[-1][1])),
  }


def _damped_foca_state():
  state = FoCaState()
  state.mark_step_begin()
  state.update(torch.tensor([0.0]))
  state.mark_step_begin()
  state.update(torch.tensor([1.0]))
  for _ in range(5):
    state.mark_step_begin()
  return state


def probe_foca_reentry():
  # FoCa is a recursive predictor: approximate() advances F_k/F_km1 on every call, so it is only
  # well-defined once per logical step. Damping (elapsed > 3) breaks collinearity so a repeated
  # same-step call yields a visibly different value rather than the collinear 10.0 -> 10.0 coincidence.
  warnings = []

  class _Capture(logging.Handler):

    def emit(self, record):
      warnings.append(record.getMessage())

  handler = _Capture(level=logging.WARNING)
  old_level = foca_module.logger.level
  foca_module.logger.addHandler(handler)
  foca_module.logger.setLevel(logging.WARNING)
  try:
    state = _damped_foca_state()
    first = state.approximate().item()
    state.mark_step_begin()
    next_step = state.approximate().item()
    repeat_state = _damped_foca_state()
    r1 = repeat_state.approximate().item()
    r2 = repeat_state.approximate().item()
  finally:
    foca_module.logger.removeHandler(handler)
    foca_module.logger.setLevel(old_level)

  messages = [w for w in warnings if "same logical step" in w]
  # One warning for the second call on repeat_state only; none for the one-call-per-step states.
  assert len(messages) == 1, messages
  assert first != next_step and r1 != r2
  return {
    "first": round(first, 4),
    "same_step_first": round(r1, 4),
    "same_step_second": round(r2, 4),
    "next_step_forecast": round(next_step, 4),
    "same_step_warnings": len(messages),
  }


def probe_force_refresh_stats():
  config = cache_dit.DBCacheConfig(
    max_warmup_steps=0,
    residual_diff_threshold=1.0,
    force_refresh_step_hint=1,
    force_refresh_step_policy="repeat",
  )
  manager = make_manager(config)
  manager.mark_step_begin()
  manager.add_cached_step()
  module = SimpleNamespace()
  apply_stats(module, cache_context="probe", context_manager=manager)
  return {
    "cached_steps": module._cached_steps,
    "accumulated_cached_steps": module._accumulated_cached_steps,
  }


def probe_maybe_refresh_default():
  manager = make_manager(cache_dit.DBCacheConfig())
  try:
    manager.maybe_refresh()
    return "accepted"
  except Exception as error:
    return f"{type(error).__name__}: {error}"


def rand_pipeline_class(repo):
  tests_api = str(repo / "tests" / "api")
  if tests_api not in sys.path:
    sys.path.insert(0, tests_api)
  from utils import RandPipeline
  return RandPipeline


def make_adapter(pipe):
  return cache_dit.BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=cache_dit.ForwardPattern.Pattern_0,
  )


def small_pipeline(pipeline_cls):
  pipe = pipeline_cls(pattern=cache_dit.ForwardPattern.Pattern_0)
  pipe.transformer.transformer_blocks = pipe.transformer.transformer_blocks[:4]
  return pipe


def probe_multi_instance_release(repo):
  base = rand_pipeline_class(repo)
  pipeline_cls = type("MultiInstancePipeline", (base, ), {})
  original_call = pipeline_cls.__call__
  first = small_pipeline(pipeline_cls)
  second = small_pipeline(pipeline_cls)
  config = cache_dit.DBCacheConfig(Fn_compute_blocks=1, max_warmup_steps=1, num_inference_steps=2)
  cache_dit.enable_cache(make_adapter(first), cache_config=config)
  cache_dit.enable_cache(make_adapter(second), cache_config=config)
  cache_dit.disable_cache(second)
  restored_after_second = pipeline_cls.__call__ is original_call
  cache_dit.disable_cache(first)
  outcome = {
    "restored_after_second_disable": restored_after_second,
    "restored_after_both_disabled": pipeline_cls.__call__ is original_call,
  }
  try:
    with torch.no_grad():
      first(hidden_states=torch.ones(1, 4, 8),
            encoder_hidden_states=torch.ones(1, 4, 8),
            num_inference_steps=1)
    outcome["call_after_both_disabled"] = "accepted"
  except Exception as error:
    outcome["call_after_both_disabled"] = f"{type(error).__name__}: {error}"
  return outcome


def probe_reenable_after_transformer_release(repo):
  base = rand_pipeline_class(repo)
  pipeline_cls = type("TransformerReleasePipeline", (base, ), {})
  pipe = small_pipeline(pipeline_cls)
  adapter = make_adapter(pipe)
  config = cache_dit.DBCacheConfig(Fn_compute_blocks=1, max_warmup_steps=1, num_inference_steps=2)
  cache_dit.enable_cache(adapter, cache_config=config)
  cache_dit.disable_cache(pipe.transformer)
  try:
    cache_dit.enable_cache(adapter, cache_config=config)
    return "accepted"
  except Exception as error:
    return f"{type(error).__name__}: {error}"


def probe_transformer_only_return(repo):
  tests_api = str(repo / "tests" / "api")
  if tests_api not in sys.path:
    sys.path.insert(0, tests_api)
  from utils import RandTransformer2DModel_Pattern_3_4_5
  transformer_cls = type("DiTTransformer2DModel", (RandTransformer2DModel_Pattern_3_4_5, ), {})
  transformer = transformer_cls(num_blocks=4, pattern=cache_dit.ForwardPattern.Pattern_3)
  result = cache_dit.enable_cache(
    transformer,
    cache_config=cache_dit.DBCacheConfig(
      Fn_compute_blocks=1,
      max_warmup_steps=1,
      num_inference_steps=2,
    ),
  )
  outcome = {
    "return_type": type(result).__name__,
    "element_type": type(result[0]).__name__ if isinstance(result, list) else None,
  }
  cache_dit.disable_cache(transformer)
  return outcome


def probe_cache_type_none(repo):
  base = rand_pipeline_class(repo)
  pipeline_cls = type("CacheTypeNonePipeline", (base, ), {})
  pipe = small_pipeline(pipeline_cls)
  adapter = make_adapter(pipe)
  with mock.patch.object(CachedAdapter, "apply", return_value=adapter) as apply:
    _enable_cache_impl(adapter, cache_type=cache_dit.CacheType.NONE)
  assert apply.call_count == 0, f"cache_type=NONE still called CachedAdapter.apply {apply.call_count}x"
  assert not cache_dit.BlockAdapter.is_cached(pipe.transformer)
  return {"cached_adapter_apply_calls": apply.call_count}


def probe_noncanonical_release(repo):
  base = rand_pipeline_class(repo)

  class Inner(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])

    def forward(self, hidden_states, *args, **kwargs):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states, *args, **kwargs)
      return hidden_states

  class Outer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.inner = Inner()

    def forward(self, hidden_states, **kwargs):
      kwargs.pop("encoder_hidden_states", None)
      kwargs.pop("return_dict", None)
      return self.inner(hidden_states=hidden_states, **kwargs)

  class Pipeline(base):

    def __init__(self):
      self.is_pattern_0_1_2 = False
      self.transformer = Outer()

  pipe = Pipeline()
  inner = pipe.transformer.inner
  adapter = cache_dit.BlockAdapter(
    pipe=pipe,
    transformer=inner,
    blocks=inner.transformer_blocks,
    forward_pattern=cache_dit.ForwardPattern.Pattern_3,
  )
  config = cache_dit.DBCacheConfig(
    Fn_compute_blocks=1,
    max_warmup_steps=0,
    residual_diff_threshold=1.0,
    num_inference_steps=2,
  )
  cache_dit.enable_cache(adapter, cache_config=config)
  with torch.no_grad():
    pipe(hidden_states=torch.ones(1, 4, 8), num_inference_steps=2)
  initial_cached_steps = list(getattr(inner, "_cached_steps", []))
  cache_dit.disable_cache(pipe)
  outcome = {
    "initial_cached_steps": initial_cached_steps,
    "inner_still_cached": hasattr(inner, "_is_cached"),
    "inner_forward_patched": hasattr(inner, "_original_forward"),
  }
  cache_dit.enable_cache(adapter, cache_config=config)
  with torch.no_grad():
    pipe(hidden_states=torch.ones(1, 4, 8), num_inference_steps=2)
  outcome["reenable_cached_steps"] = list(getattr(inner, "_cached_steps", []))
  cache_dit.disable_cache(pipe)
  cache_dit.disable_cache(inner)
  return outcome


def main():
  repo = Path(__file__).resolve().parents[4]
  assert (repo / "src" / "cache_dit").is_dir(), f"Cache-DiT repository root not found: {repo}"
  probes = (
    ("yaml_cache_type", lambda: probe_yaml_cache_type(repo)),
    ("static_mask_cold_start", probe_static_mask_cold_start),
    ("static_mask_bounds", probe_static_mask_bounds),
    ("threshold_precedes_shape_check", probe_threshold_precedes_shape_check),
    ("zero_denominator", probe_zero_denominator),
    ("similarity_nonfinite", probe_similarity_nonfinite),
    ("svd_zero_then_nonzero", probe_svd_zero_then_nonzero),
    ("dmd_invalid_precision", probe_dmd_invalid_precision),
    ("foca_reentry", probe_foca_reentry),
    ("force_refresh_stats", probe_force_refresh_stats),
    ("maybe_refresh_default", probe_maybe_refresh_default),
    ("multi_instance_release", lambda: probe_multi_instance_release(repo)),
    ("reenable_after_transformer_release", lambda: probe_reenable_after_transformer_release(repo)),
    ("transformer_only_return", lambda: probe_transformer_only_return(repo)),
    ("cache_type_none", lambda: probe_cache_type_none(repo)),
    ("noncanonical_release", lambda: probe_noncanonical_release(repo)),
  )
  for name, probe in probes:
    try:
      result = probe()
    except Exception as error:
      result = f"UNEXPECTED {type(error).__name__}: {error}"
    print(f"{name}: {result}", flush=True)


if __name__ == "__main__":
  main()
