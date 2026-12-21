"""CPU parity and boundary tests for calibrators under cache v2.

Every calibrator (TaylorSeer, HiCache, BRACE, BeziCast, DMD, FoCa, SVD-Cache and Residual Motion)
runs through the shared cache context in v1 and v2. These tests pin that v2 reproduces the v1 output
on a step-varying trajectory, applies/updates once per boundary, keeps `mc=0` bit-exact with stock
execution, and handles v2-only forced and auxiliary passes.
"""

from types import SimpleNamespace

import pytest
import torch

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern
from cache_dit.caching.cache_contexts.calibrators import (
  BRACECalibratorConfig,
  BeziCastCalibratorConfig,
  DMDCalibratorConfig,
  FoCaCalibratorConfig,
  HiCacheCalibratorConfig,
  ResidualMotionCalibratorConfig,
  SVDCalibratorConfig,
  TaylorSeerCalibratorConfig,
)
from cache_dit.caching.v2.contracts import V2Contract

_CALIBRATORS = {
  "taylorseer": TaylorSeerCalibratorConfig,
  "hicache": HiCacheCalibratorConfig,
  "brace": BRACECalibratorConfig,
  "bezicast": BeziCastCalibratorConfig,
  "dmd": DMDCalibratorConfig,
  "foca": FoCaCalibratorConfig,
  "svd": SVDCalibratorConfig,
  "residual_motion": ResidualMotionCalibratorConfig,
}
_SIGMAS = torch.tensor([1.0, 0.97, 0.93, 0.87, 0.78, 0.65, 0.48, 0.27, 0.0])


class _CalibBlock(torch.nn.Module):

  def __init__(self, pattern, index):
    super().__init__()
    self.pattern = pattern
    self.scale = 0.8 + index * 0.03
    self.offset = 0.01 * (index + 1)

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states * self.scale + self.offset
    if self.pattern == ForwardPattern.Pattern_0:
      hidden = hidden + encoder_hidden_states * 0.01
      return hidden, encoder_hidden_states * self.scale
    return hidden


class _CalibTransformer(torch.nn.Module):

  def __init__(self, pattern, num_blocks=4):
    super().__init__()
    self.pattern = pattern
    self.transformer_blocks = torch.nn.ModuleList(
      [_CalibBlock(pattern, index) for index in range(num_blocks)])

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      if self.pattern == ForwardPattern.Pattern_0:
        hidden, encoder = block(hidden_states=hidden, encoder_hidden_states=encoder)
      else:
        hidden = block(hidden_states=hidden)
    return hidden if encoder is None else hidden + encoder


def _inputs(pattern, scale=1.0):
  hidden = torch.linspace(-1.0, 1.0, 24).reshape(1, 6, 4) * scale
  if pattern == ForwardPattern.Pattern_0:
    encoder = torch.linspace(0.5, 1.5, 24).reshape(1, 6, 4) * scale
    return {"hidden_states": hidden, "encoder_hidden_states": encoder}
  return {"hidden_states": hidden}


def _adapter(transformer, pattern, **kwargs):
  return BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=pattern,
    **kwargs,
  )


def _cache_config(mode="v2", **kwargs):
  values = dict(
    mode=mode,
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=0,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    num_inference_steps=4,
    enable_separate_cfg=False,
  )
  values.update(kwargs)
  return DBCacheConfig(**values)


def _calibrator_kwargs(name, **extra):
  values = dict(enable_calibrator=True, enable_encoder_calibrator=True)
  values.update(extra)
  if name == "residual_motion":
    return values, {"residual_motion_scheduler": SimpleNamespace(sigmas=_SIGMAS.clone())}
  return values, {}


def _cached_steps(transformer):
  context = transformer._context_manager.get_context(transformer._context_names[0])
  return list(context.get_cached_steps())


def _calibrator_step(calibrator):
  steps = [
    getattr(state, "current_step", None) for state in getattr(calibrator, "states", {}).values()
  ]
  steps = [step for step in steps if step is not None]
  assert steps, "calibrator does not expose current_step states"
  return max(steps)


@pytest.fixture
def _clean_dynamo():
  torch._dynamo.reset()
  try:
    yield
  finally:
    torch._dynamo.reset()


@pytest.mark.parametrize("name", sorted(_CALIBRATORS))
def test_v2_calibrator_matches_v1_on_a_varying_trajectory(name):
  kwargs, extra = _calibrator_kwargs(name)
  calibrator_config = _CALIBRATORS[name](**kwargs)
  v1 = _CalibTransformer(ForwardPattern.Pattern_3)
  v2 = _CalibTransformer(ForwardPattern.Pattern_3)
  a1 = _adapter(v1, ForwardPattern.Pattern_3)
  a2 = _adapter(v2, ForwardPattern.Pattern_3)
  config_kwargs = dict(max_warmup_steps=4, num_inference_steps=7)
  cache_dit.enable_cache(a1,
                         cache_config=_cache_config("v1", **config_kwargs),
                         calibrator_config=calibrator_config,
                         **extra)
  cache_dit.enable_cache(a2,
                         cache_config=_cache_config("v2", **config_kwargs),
                         calibrator_config=calibrator_config,
                         **extra)
  try:
    for step in range(7):
      inputs = _inputs(ForwardPattern.Pattern_3, scale=1.0 + 0.15 * step)
      expected = v1(**inputs)
      actual = v2(**inputs)
      torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    assert len(_cached_steps(v2)) > 0
  finally:
    cache_dit.disable_cache(a1)
    cache_dit.disable_cache(a2)


@pytest.mark.parametrize("name", sorted(_CALIBRATORS))
def test_v2_calibrator_differs_from_plain_dbcache_on_a_multi_anchor_trajectory(name):
  kwargs, extra = _calibrator_kwargs(name)
  calibrated = _CalibTransformer(ForwardPattern.Pattern_3)
  plain = _CalibTransformer(ForwardPattern.Pattern_3)
  calibrated_adapter = _adapter(calibrated, ForwardPattern.Pattern_3)
  plain_adapter = _adapter(plain, ForwardPattern.Pattern_3)
  config_kwargs = dict(max_warmup_steps=4, num_inference_steps=7)
  cache_dit.enable_cache(calibrated_adapter,
                         cache_config=_cache_config("v2", **config_kwargs),
                         calibrator_config=_CALIBRATORS[name](**kwargs),
                         **extra)
  cache_dit.enable_cache(plain_adapter, cache_config=_cache_config("v2", **config_kwargs))
  try:
    outputs = []
    for step in range(7):
      inputs = _inputs(ForwardPattern.Pattern_3, scale=1.0 + 0.15 * step)
      outputs.append((calibrated(**inputs), plain(**inputs)))
    assert any(
      not torch.equal(left, right)
      for left, right in outputs), (f"{name} produced the same trajectory as plain DBCache")
    assert len(_cached_steps(calibrated)) > 0
  finally:
    cache_dit.disable_cache(calibrated_adapter)
    cache_dit.disable_cache(plain_adapter)


@pytest.mark.parametrize("name", sorted(_CALIBRATORS))
def test_v2_calibrator_pattern0_encoder_matches_v1(name):
  kwargs, extra = _calibrator_kwargs(name)
  calibrator_config = _CALIBRATORS[name](**kwargs)
  v1 = _CalibTransformer(ForwardPattern.Pattern_0)
  v2 = _CalibTransformer(ForwardPattern.Pattern_0)
  a1 = _adapter(v1, ForwardPattern.Pattern_0)
  a2 = _adapter(v2, ForwardPattern.Pattern_0)
  config_kwargs = dict(Bn_compute_blocks=0, max_warmup_steps=4, num_inference_steps=7)
  cache_dit.enable_cache(a1,
                         cache_config=_cache_config("v1", **config_kwargs),
                         calibrator_config=calibrator_config,
                         **extra)
  cache_dit.enable_cache(a2,
                         cache_config=_cache_config("v2", **config_kwargs),
                         calibrator_config=calibrator_config,
                         **extra)
  try:
    for step in range(7):
      inputs = _inputs(ForwardPattern.Pattern_0, scale=1.0 + 0.1 * step)
      torch.testing.assert_close(v2(**inputs), v1(**inputs), atol=1e-6, rtol=0)
    assert len(_cached_steps(v2)) > 0
  finally:
    cache_dit.disable_cache(a1)
    cache_dit.disable_cache(a2)


@pytest.mark.parametrize("name", sorted(_CALIBRATORS))
def test_v2_calibrator_hidden_states_cache_type_matches_v1(name):
  kwargs, extra = _calibrator_kwargs(name, calibrator_cache_type="hidden_states")
  calibrator_config = _CALIBRATORS[name](**kwargs)
  v1 = _CalibTransformer(ForwardPattern.Pattern_3)
  v2 = _CalibTransformer(ForwardPattern.Pattern_3)
  a1 = _adapter(v1, ForwardPattern.Pattern_3)
  a2 = _adapter(v2, ForwardPattern.Pattern_3)
  config_kwargs = dict(max_warmup_steps=4, num_inference_steps=7)
  cache_dit.enable_cache(a1,
                         cache_config=_cache_config("v1", **config_kwargs),
                         calibrator_config=calibrator_config,
                         **extra)
  cache_dit.enable_cache(a2,
                         cache_config=_cache_config("v2", **config_kwargs),
                         calibrator_config=calibrator_config,
                         **extra)
  try:
    for step in range(7):
      inputs = _inputs(ForwardPattern.Pattern_3, scale=1.0 + 0.1 * step)
      torch.testing.assert_close(v2(**inputs), v1(**inputs), atol=1e-6, rtol=0)
    assert len(_cached_steps(v2)) > 0
  finally:
    cache_dit.disable_cache(a1)
    cache_dit.disable_cache(a2)


@pytest.mark.parametrize("name", sorted(_CALIBRATORS))
def test_v2_calibrator_mc0_is_bit_exact_with_stock(name):
  kwargs, extra = _calibrator_kwargs(name)
  calibrator_config = _CALIBRATORS[name](**kwargs)
  stock = _CalibTransformer(ForwardPattern.Pattern_3)
  cached = _CalibTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(cached, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter,
                         cache_config=_cache_config("v2", max_cached_steps=0),
                         calibrator_config=calibrator_config,
                         **extra)
  try:
    for step in range(3):
      inputs = _inputs(ForwardPattern.Pattern_3, scale=1.0 + 0.2 * step)
      assert torch.equal(cached(**inputs), stock(**inputs))
    assert _cached_steps(cached) == []
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_calibrator_applies_once_per_hit_and_updates_once_per_full_pass():
  transformer = _CalibTransformer(ForwardPattern.Pattern_0)
  adapter = _adapter(transformer, ForwardPattern.Pattern_0)
  cache_dit.enable_cache(
    adapter,
    cache_config=_cache_config("v2", Bn_compute_blocks=0, num_inference_steps=3),
    calibrator_config=TaylorSeerCalibratorConfig(taylorseer_order=1,
                                                 enable_calibrator=True,
                                                 enable_encoder_calibrator=True),
  )
  context = transformer._context_manager.get_context(transformer._context_names[0])
  calibrator, encoder_calibrator = context.get_calibrators()
  calls = []

  def spy(calibrator_obj, label):
    original_approximate = calibrator_obj.approximate
    original_update = calibrator_obj.update

    def approximate(*args, **kwargs):
      calls.append((label, "approximate"))
      return original_approximate(*args, **kwargs)

    def update(*args, **kwargs):
      calls.append((label, "update"))
      return original_update(*args, **kwargs)

    calibrator_obj.approximate = approximate
    calibrator_obj.update = update

  spy(calibrator, "hidden")
  spy(encoder_calibrator, "encoder")
  try:
    for step in range(3):
      transformer(**_inputs(ForwardPattern.Pattern_0, scale=1.0 + 0.1 * step))
    assert _cached_steps(transformer) == [1, 2]
    assert calls.count(("hidden", "approximate")) == 2
    assert calls.count(("encoder", "approximate")) == 2
    assert calls.count(("hidden", "update")) == 1
    assert calls.count(("encoder", "update")) == 1
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_calibrator_forced_pass_resets_and_auxiliary_keeps_state():
  contract = V2Contract(force_compute_inputs=frozenset({"cache_hint"}),
                        auxiliary_inputs=frozenset({"aux_hint"}))
  transformer = _CalibTransformer(ForwardPattern.Pattern_3)
  stock = _CalibTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, v2_contract=contract)
  cache_dit.enable_cache(
    adapter,
    cache_config=_cache_config("v2", num_inference_steps=6),
    calibrator_config=TaylorSeerCalibratorConfig(taylorseer_order=1),
  )
  context = transformer._context_manager.get_context(transformer._context_names[0])
  calibrator, _ = context.get_calibrators()
  inputs = _inputs(ForwardPattern.Pattern_3, scale=1.1)
  try:
    transformer(**inputs)
    assert _cached_steps(transformer) == []
    step_before = _calibrator_step(calibrator)
    transformer(**inputs, aux_hint=torch.ones(1))
    assert _calibrator_step(calibrator) == step_before
    transformer(**inputs)
    assert _cached_steps(transformer) == [1]

    transformer(**inputs, cache_hint=torch.ones(1))
    assert context.buffers == {}
    assert _cached_steps(transformer) == [1]
    assert torch.equal(transformer(**inputs), stock(**inputs))
    assert _cached_steps(transformer) == [1]
    transformer(**inputs)
    assert _cached_steps(transformer) == [1, 4]
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("name", sorted(_CALIBRATORS))
def test_v2_calibrator_with_whole_module_compile_matches_eager(name, _clean_dynamo):
  kwargs, extra = _calibrator_kwargs(name)
  eager = _CalibTransformer(ForwardPattern.Pattern_3)
  compiled = _CalibTransformer(ForwardPattern.Pattern_3)
  eager_adapter = _adapter(eager, ForwardPattern.Pattern_3)
  compiled_adapter = _adapter(compiled, ForwardPattern.Pattern_3)
  eager_config = _CALIBRATORS[name](**kwargs)
  compiled_config = _CALIBRATORS[name](**kwargs)
  cache_dit.enable_cache(eager_adapter,
                         cache_config=_cache_config("v2", num_inference_steps=3),
                         calibrator_config=eager_config,
                         **extra)
  cache_dit.enable_cache(compiled_adapter,
                         cache_config=_cache_config("v2", num_inference_steps=3),
                         calibrator_config=compiled_config,
                         **extra)
  compiled_call = torch.compile(compiled, backend="eager", fullgraph=False)
  try:
    for step in range(3):
      inputs = _inputs(ForwardPattern.Pattern_3, scale=1.0 + 0.1 * step)
      assert torch.equal(compiled_call(**inputs), eager(**inputs))
    assert _cached_steps(compiled) == _cached_steps(eager)
    assert len(_cached_steps(compiled)) > 0
  finally:
    cache_dit.disable_cache(eager_adapter)
    cache_dit.disable_cache(compiled_adapter)
