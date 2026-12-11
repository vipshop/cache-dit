import gc
from types import SimpleNamespace

import pytest
import torch

import cache_dit
import cache_dit.caching.cache_contexts.cache_context as context_module
from cache_dit import (
  BlockAdapter,
  DBCacheConfig,
  ForwardPattern,
)
from cache_dit.caching.cache_contexts.calibrators import (
  BRACECalibratorConfig,
  BeziCastCalibratorConfig,
  Calibrator,
  CalibratorConfig,
  DMDCalibratorConfig,
  FoCaCalibratorConfig,
  HiCacheCalibratorConfig,
  ResidualMotionCalibratorConfig,
  SVDCalibratorConfig,
  TaylorSeerCalibrator,
  TaylorSeerCalibratorConfig,
  validate_calibrator_config,
)
from cache_dit.caching.load_configs import load_cache_config
from cache_dit.caching.params_modifier import ParamsModifier
from utils import RandPipeline

# `cache_dit.refresh_context(transformer, **shorthand)` is the only `reset=True` caller. It rebuilds
# the config through `CalibratorConfig.empty()`, which nulls every non-constant field including
# `calibrator_kwargs`, so every `to_kwargs()` has to tolerate `None`.
_CALIBRATORS = {
  "enable_taylorseer": "TaylorSeerCalibrator",
  "enable_dmd": "DMDCalibrator",
  "enable_foca": "FoCaCalibrator",
  "enable_svd": "SVDCalibrator",
  "enable_hicache": "HiCacheCalibrator",
  "enable_brace": "BRACECalibrator",
  "enable_bezicast": "BeziCastCalibrator",
  "enable_residual_motion": "ResidualMotionCalibrator",
}


@pytest.mark.parametrize("switch,expected", _CALIBRATORS.items())
def test_reset_path_still_builds_the_calibrator(switch, expected):
  """A reset config carries `calibrator_kwargs=None`; the factory must still build."""
  _, config = load_cache_config({"cache_config": {switch: True}}, reset=True)
  assert config.calibrator_kwargs is None
  assert type(Calibrator(config)).__name__ == expected


def test_base_config_survives_reset_too():
  """The base `CalibratorConfig.to_kwargs()` is reachable through the same reset path."""
  from cache_dit.caching.cache_contexts import CalibratorConfig

  config = CalibratorConfig()
  config.reset()
  assert config.calibrator_kwargs is None
  assert config.to_kwargs() == {}


@pytest.mark.parametrize(
  "switch,field,value,attr",
  [
    ("enable_taylorseer", "taylorseer_order", 2, "n_derivatives"),
    ("enable_dmd", "dmd_history", 4, "history"),
    ("enable_svd", "svd_tau", 0.8, "tau"),
    ("enable_hicache", "hicache_sigma", 0.4, "sigma"),
    ("enable_brace", "brace_gamma", 0.6, "gamma"),
    ("enable_bezicast", "bezicast_control_points", 3, "control_points"),
    ("enable_residual_motion", "residual_motion_beta", 0.5, "beta"),
  ],
)
def test_reset_path_preserves_explicit_params(switch, field, value, attr):
  """Re-filling after `empty()` must reach the calibrator, not just the config."""
  _, config = load_cache_config({"cache_config": {switch: True, field: value}}, reset=True)
  calibrator = Calibrator(config)
  assert getattr(calibrator, attr) == value


def test_refresh_context_accepts_calibrator_shorthand():
  """The public `refresh_context` entry rebuilds through the reset path and keeps working.

  `enable_cache` deliberately starts WITHOUT a calibrator: only then does the refresh replace the
  `calibrator_config` object wholesale (the buggy branch), instead of merging into an existing
  config whose `calibrator_kwargs` is still `{}` and hides the crash.
  """
  gc.collect()
  torch.manual_seed(0)
  pipe = RandPipeline(pattern=ForwardPattern.Pattern_0)
  transformer = pipe.transformer
  adapter = cache_dit.enable_cache(
    BlockAdapter(
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_0,
    ),
    cache_config=DBCacheConfig(max_warmup_steps=1, residual_diff_threshold=0.99),
  )
  cache_dit.refresh_context(transformer, enable_taylorseer=True, taylorseer_order=2)
  output = pipe(
    torch.randn(1, 64, 16),
    encoder_hidden_states=torch.randn(1, 64, 16),
    num_inference_steps=2,
  )
  sample = output.sample if hasattr(output, "sample") else output
  assert torch.isfinite(sample).all()
  assert "T1O2" in cache_dit.strify(transformer)
  # The context object exists right after the refresh; only `_current_context` is bound lazily,
  # in the forward pass (`pattern_base` sets it), which is why `get_context()` needs one run.
  calibrator, _ = transformer._context_manager.get_context().get_calibrators()
  assert isinstance(calibrator, TaylorSeerCalibrator)
  assert calibrator.n_derivatives == 2
  cache_dit.disable_cache(adapter)
  del pipe, adapter
  gc.collect()


_CALIBRATOR_CONFIGS = {
  "taylorseer": TaylorSeerCalibratorConfig,
  "dmd": DMDCalibratorConfig,
  "foca": FoCaCalibratorConfig,
  "svd": SVDCalibratorConfig,
  "hicache": HiCacheCalibratorConfig,
  "brace": BRACECalibratorConfig,
  "bezicast": BeziCastCalibratorConfig,
  "residual_motion": ResidualMotionCalibratorConfig,
}
# One hyper-parameter per calibrator and the attribute the built calibrator exposes it through.
# FoCa has no hyper-parameter.
_CALIBRATOR_PARAMS = {
  "taylorseer": ("taylorseer_order", 2, "n_derivatives"),
  "dmd": ("dmd_history", 4, "history"),
  "foca": None,
  "svd": ("svd_tau", 0.8, "tau"),
  "hicache": ("hicache_sigma", 0.4, "sigma"),
  "brace": ("brace_gamma", 0.6, "gamma"),
  "bezicast": ("bezicast_control_points", 3, "control_points"),
  "residual_motion": ("residual_motion_beta", 0.5, "beta"),
}
STEPS = 8
# A non-uniform flow-matching schedule (N + 1 entries, last is 0); Residual Motion reads it.
SIGMAS = torch.tensor([1.0, 0.97, 0.93, 0.87, 0.78, 0.65, 0.48, 0.27, 0.0])


def _fragment(name, **switches):
  """Return a `reset()` fragment carrying one real hyper-parameter, the way an increment does."""
  params = _CALIBRATOR_PARAMS[name]
  overrides = {params[0]: params[1]} if params else {}
  return _CALIBRATOR_CONFIGS[name]().reset(**overrides, **switches)


def _scheduler():
  """Return the smallest scheduler Residual Motion reads: only the sigmas."""
  return SimpleNamespace(sigmas=SIGMAS.clone())


def _pipeline():
  """Return a small Pattern_0 pipeline.

  Every test gives it a scheduler even though only Residual Motion needs one, so that all the
  calibrators go through the same code path.
  """
  gc.collect()
  torch.manual_seed(0)
  pipe = RandPipeline(pattern=ForwardPattern.Pattern_0)
  pipe.transformer.transformer_blocks = pipe.transformer.transformer_blocks[:4]
  pipe.scheduler = _scheduler()
  return pipe


def _adapter(pipe, with_pipe=True, **kwargs):
  return BlockAdapter(
    pipe=pipe if with_pipe else None,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
    **kwargs,
  )


def _cache_config(**overrides):
  """Return DBCache settings that fit the four blocks of `_pipeline()`."""
  values = dict(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    residual_diff_threshold=0.99,
  )
  values.update(overrides)
  return DBCacheConfig(**values)


def _run(pipe):
  output = pipe(
    torch.randn(1, 32, 16),
    encoder_hidden_states=torch.randn(1, 32, 16),
    num_inference_steps=STEPS,
  )
  sample = output.sample if hasattr(output, "sample") else output
  assert torch.isfinite(sample).all()


def _encoder_switch_explicitly_off():
  return TaylorSeerCalibratorConfig(enable_encoder_calibrator=False)


def _loader_reset_path_config():
  """Return the config the loader builds for `refresh_context`.

  That path re-fills the switches and the hyper-parameters; only `calibrator_kwargs` stays `None`.
  """
  return load_cache_config({"cache_config": {"enable_svd": True}}, reset=True)[1]


def test_every_calibrator_config_is_listed():
  """A new config has to join the table, or the per-calibrator cases silently skip it."""
  listed = {cls.__name__ for cls in _CALIBRATOR_CONFIGS.values()}
  assert {cls.__name__ for cls in CalibratorConfig.__subclasses__()} == listed


@pytest.mark.parametrize(
  "config,refused",
  [
    pytest.param(TaylorSeerCalibratorConfig, False, id="constructor"),
    pytest.param(_encoder_switch_explicitly_off, False, id="explicit-off-is-not-unset"),
    pytest.param(BeziCastCalibratorConfig, False, id="optional-hyper-parameter-may-be-None"),
    pytest.param(_loader_reset_path_config, False, id="loader-reset-path-refills-the-switches"),
    pytest.param(lambda: _fragment("taylorseer"), True, id="both-switches-unset"),
    pytest.param(
      lambda: _fragment("taylorseer", enable_calibrator=True), True, id="main-switch-unset"),
    pytest.param(
      lambda: _fragment("brace", enable_encoder_calibrator=True), True, id="encoder-switch-unset"),
  ],
)
def test_validate_calibrator_config_judges_the_two_switches_only(config, refused):
  """Only an unset enable switch marks a fragment; other `None` fields are legitimate."""
  if refused:
    with pytest.raises(ValueError, match="refresh_context"):
      validate_calibrator_config(config())
  else:
    validate_calibrator_config(config())


@pytest.mark.parametrize("switch_set", [False, True], ids=["switches-unset", "one-switch-set"])
@pytest.mark.parametrize("name", _CALIBRATOR_CONFIGS)
def test_enable_cache_rejects_a_partially_reset_config_for_every_calibrator(name, switch_set):
  """A partial reset has nothing to merge with at `enable_cache`, whichever the calibrator is.

  The check used to cover DMD only, so the fragments reached the context builders. With both
  switches unset no calibrator was built and the pipeline ran as plain DBCache under the
  calibrator's tag, while a tag that formats a `None` hyper-parameter raised a `TypeError` in the
  first log line. With one switch set, the calibrator's constructor raised on the `None`
  hyper-parameters without a word about the config.
  """
  pipe = _pipeline()
  transformer = pipe.transformer
  adapter = _adapter(pipe, with_pipe=False)
  fragment = _fragment(name, enable_calibrator=True) if switch_set else _fragment(name)
  with pytest.raises(ValueError, match="refresh_context") as info:
    cache_dit.enable_cache(
      adapter,
      cache_config=_cache_config(),
      calibrator_config=fragment,
    )
  assert _CALIBRATOR_CONFIGS[name].__name__ in str(info.value)
  # Refused before anything is installed, which is why there is nothing to disable.
  assert not hasattr(transformer, "_context_manager")
  assert not hasattr(transformer, "_context_names")
  del pipe, adapter
  gc.collect()


@pytest.mark.parametrize("name", _CALIBRATOR_CONFIGS)
def test_enable_cache_still_builds_a_complete_config_for_every_calibrator(name, monkeypatch):
  """A config built by its constructor passes the check and really builds its calibrator."""
  built = []
  real_calibrator = context_module.Calibrator

  def spy(config):
    built.append(config.calibrator_type)
    return real_calibrator(config)

  monkeypatch.setattr(context_module, "Calibrator", spy)
  pipe = _pipeline()
  adapter = cache_dit.enable_cache(
    _adapter(pipe),
    cache_config=_cache_config(),
    calibrator_config=_CALIBRATOR_CONFIGS[name](),
  )
  try:
    _run(pipe)
    assert set(built) == {name}
  finally:
    cache_dit.disable_cache(adapter)
    del pipe, adapter
    gc.collect()


_ENCODER_SWITCH_NONE = {"enable_taylorseer": True, "enable_encoder_taylorseer": None}
_MAIN_SWITCH_NONE = {"enable_taylorseer": None, "enable_encoder_taylorseer": True}


@pytest.mark.parametrize(
  "kwargs,switches",
  [
    pytest.param({"enable_taylorseer": True}, (True, False), id="main-switch-only"),
    pytest.param({"enable_encoder_taylorseer": True}, (False, True), id="encoder-switch-only"),
    pytest.param({"enable_taylorseer": False}, (False, False), id="explicitly-off"),
    pytest.param(_ENCODER_SWITCH_NONE, (True, False), id="encoder-switch-passed-as-none"),
    pytest.param(_MAIN_SWITCH_NONE, (False, True), id="main-switch-passed-as-none"),
  ],
)
def test_deprecated_taylorseer_switches_still_enable_cache(kwargs, switches):
  """A deprecated switch that was not passed, or passed as `None`, means off, not an unset field.

  These keyword arguments make `enable_cache` build the config for the caller. Such a switch used
  to stay `None`, which is exactly what `reset()` leaves behind, so the check would have refused
  the call.
  """
  pipe = _pipeline()
  transformer = pipe.transformer
  adapter = cache_dit.enable_cache(
    _adapter(pipe),
    cache_config=_cache_config(),
    **kwargs,
  )
  try:
    _run(pipe)
    # The pipeline drops its current context when the call ends, so the context is looked up by
    # name; this pipeline installs exactly one.
    names = transformer._context_names
    assert len(names) == 1
    config = transformer._context_manager.get_context(names[0]).calibrator_config
    assert isinstance(config, TaylorSeerCalibratorConfig)
    assert (config.enable_calibrator, config.enable_encoder_calibrator) == switches
  finally:
    cache_dit.disable_cache(adapter)
    del pipe, adapter
    gc.collect()


@pytest.mark.parametrize("entry", ["refresh_context", "params_modifier"])
@pytest.mark.parametrize("name", [n for n, params in _CALIBRATOR_PARAMS.items() if params])
def test_partially_reset_config_stays_an_increment(name, entry):
  """`refresh_context` and a `ParamsModifier` merge the fragment into the existing config."""
  pipe = _pipeline()
  transformer = pipe.transformer
  _, value, attr = _CALIBRATOR_PARAMS[name]
  # Transformer-only caching keeps a persistent context, which is what `refresh_context` updates.
  # Residual Motion has no pipeline to read the schedule from there, so it takes the scheduler.
  cache_config = _cache_config(num_inference_steps=STEPS)
  modifiers = None
  scheduler_kwargs = {}
  if entry == "params_modifier":
    modifiers = [ParamsModifier(cache_config=cache_config, calibrator_config=_fragment(name))]
  if name == "residual_motion":
    scheduler_kwargs["residual_motion_scheduler"] = _scheduler()
  adapter = cache_dit.enable_cache(
    _adapter(pipe, with_pipe=False, params_modifiers=modifiers),
    cache_config=cache_config,
    calibrator_config=_CALIBRATOR_CONFIGS[name](),
    **scheduler_kwargs,
  )
  try:
    if entry == "refresh_context":
      cache_dit.refresh_context(transformer, calibrator_config=_fragment(name))
    _run(pipe)
    calibrator, _ = transformer._context_manager.get_context().get_calibrators()
    assert getattr(calibrator, attr) == value
  finally:
    cache_dit.disable_cache(adapter)
    del pipe, adapter
    gc.collect()
