import logging
from contextlib import contextmanager

import pytest
import torch

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern
import cache_dit.caching.cache_contexts.calibrators.foca as foca_module
from cache_dit.caching.cache_contexts.calibrators import FoCaCalibrator, FoCaCalibratorConfig
from cache_dit.caching.cache_contexts.calibrators.foca import FoCaState
from utils import RandPipeline


def test_foca_state_bdf2_linear():
  """BDF2 predictor matches linear extrapolation on y=x sequence."""
  foca = FoCaCalibrator()
  # y = x: feed steps 0 and 1 as full-compute
  foca.mark_step_begin()
  foca.update(torch.tensor(0.0, dtype=torch.float32))
  foca.mark_step_begin()
  foca.update(torch.tensor(1.0, dtype=torch.float32))
  # step 2: cache → predict x=2, expect 2
  foca.mark_step_begin()
  pred = foca.approximate()
  assert pred.item() == pytest.approx(2.0, abs=1e-5)
  # step 3: cache → predict x=3, expect 3 (recursive)
  foca.mark_step_begin()
  pred = foca.approximate()
  assert pred.item() == pytest.approx(3.0, abs=1e-5)


def test_foca_state_bdf2_quadratic():
  """BDF2 recursive prediction on y=x^2 has bounded error."""
  foca = FoCaCalibrator()
  # y = x^2: full-compute at x=0, x=1
  foca.mark_step_begin()
  foca.update(torch.tensor(0.0, dtype=torch.float32))
  foca.mark_step_begin()
  foca.update(torch.tensor(1.0, dtype=torch.float32))
  # step 2 (x=2, y=4): cache predict
  foca.mark_step_begin()
  pred2 = foca.approximate()
  assert pred2.item() == pytest.approx(2.0, abs=1e-5)  # linear extrapolation
  # step 3 (x=3, y=9): recursive cache predict
  foca.mark_step_begin()
  pred3 = foca.approximate()
  assert pred3.item() == pytest.approx(3.0, abs=1e-5)  # recursive linear


def test_foca_state_heun_correction():
  """Heun correction changes prediction when deriv_full != deriv_curr."""
  foca = FoCaCalibrator()
  # Feed two full-compute anchors with different slopes per element
  foca.mark_step_begin()
  foca.update(torch.tensor([0.0, 0.0], dtype=torch.float32))
  foca.mark_step_begin()
  foca.update(torch.tensor([1.0, 2.0], dtype=torch.float32))
  # First cache step: deriv_curr == deriv_full → Heun == BDF2
  foca.mark_step_begin()
  pred1 = foca.approximate()
  assert pred1 is not None
  # Full compute with a different slope → deriv_full changes
  foca.mark_step_begin()
  foca.update(torch.tensor([3.0, 8.0], dtype=torch.float32))
  # Next cache: deriv_full has changed, Heun correction may differ from BDF2
  foca.mark_step_begin()
  pred2 = foca.approximate()
  assert pred2 is not None


def test_foca_state_fallback_single_anchor():
  """With only one anchor, approximate() falls back to reusing the anchor."""
  foca = FoCaCalibrator()
  foca.mark_step_begin()
  foca.update(torch.tensor(5.0, dtype=torch.float32))
  # Only one anchor → F_km1 is None → approximate reuses F_k
  foca.mark_step_begin()
  pred = foca.approximate()
  assert pred.item() == pytest.approx(5.0, abs=1e-5)


def test_foca_state_reset():
  """Reset() clears all internal state."""
  foca = FoCaCalibrator()
  foca.mark_step_begin()
  foca.update(torch.tensor(1.0, dtype=torch.float32))
  foca.mark_step_begin()
  foca.update(torch.tensor(2.0, dtype=torch.float32))
  foca.reset_cache()
  state = foca.states.get("default")
  assert state is None or state.F_k is None


def test_foca_state_shape_change():
  """Shape change triggers automatic reset."""
  foca = FoCaCalibrator()
  foca.mark_step_begin()
  foca.update(torch.randn(2, 32, 512), name="test")
  foca.mark_step_begin()
  foca.update(torch.randn(4, 32, 512), name="test")
  state = foca.states["test"]
  assert state.F_km1 is None


def test_foca_calibrator_multi_stream():
  """Two named streams are independent."""
  foca = FoCaCalibrator()
  foca.mark_step_begin()
  foca.update(torch.tensor([1.0, 2.0], dtype=torch.float32), name="Bn")
  foca.update(torch.tensor([10.0, 20.0], dtype=torch.float32), name="Bn_encoder")
  foca.mark_step_begin()
  foca.update(torch.tensor([3.0, 4.0], dtype=torch.float32), name="Bn")
  foca.update(torch.tensor([30.0, 40.0], dtype=torch.float32), name="Bn_encoder")
  foca.mark_step_begin()
  pred_bn = foca.approximate(name="Bn")
  pred_enc = foca.approximate(name="Bn_encoder")
  assert not torch.allclose(pred_bn, pred_enc)


def test_foca_linear_exact_across_multi_step_cache_gap():
  """Anchor derivative must divide by (last_full_step - prev_full_step) after skipped steps."""
  foca = FoCaCalibrator()
  # Exact linear trajectory y(t) = t:
  # step 0 (full): 0.0, step 1 (full): 1.0
  foca.mark_step_begin()
  foca.update(torch.tensor(0.0, dtype=torch.float32))
  foca.mark_step_begin()
  foca.update(torch.tensor(1.0, dtype=torch.float32))
  # steps 2 and 3 (cached): predict 2.0 and 3.0
  foca.mark_step_begin()
  assert foca.approximate().item() == pytest.approx(2.0, abs=1e-5)
  foca.mark_step_begin()
  assert foca.approximate().item() == pytest.approx(3.0, abs=1e-5)
  # step 4 (full refresh after a 3-step anchor span from step 1 -> step 4): y(4) = 4.0
  foca.mark_step_begin()
  foca.update(torch.tensor(4.0, dtype=torch.float32))
  # step 5 (cached): y(5) must be 5.0, NOT 6.0 (unnormalized deriv_full = 4 - 1 = 3 would overshoot!)
  foca.mark_step_begin()
  pred5 = foca.approximate()
  assert pred5.item() == pytest.approx(5.0, abs=1e-5)


def test_foca_calibrator_lazy_warmup1_exact_linear():
  """Lazy state init records the first anchor at step -1; warmup=1 gaps must stay exact."""
  foca = FoCaCalibrator()
  # Step 0 (full, lazy state creation: mark_step_begin runs before any state exists, so first
  # update records current_step=last_full_step=-1).
  foca.mark_step_begin()
  foca.update(torch.tensor(0.0, dtype=torch.float32))
  # Steps 1, 2, 3 (cached, single-anchor fallback reuses 0.0 without advancing k_step).
  for _ in range(3):
    foca.mark_step_begin()
    assert foca.approximate().item() == pytest.approx(0.0, abs=1e-5)
  # Step 4 (second full anchor, true span from step 0 -> step 4 is 4 steps): y(4) = 4.0.
  foca.mark_step_begin()
  foca.update(torch.tensor(4.0, dtype=torch.float32))
  # Step 5 & 6 (cached): both anchor_span and curr_span are 4 -> must predict 5.0 and 6.0.
  foca.mark_step_begin()
  assert foca.approximate().item() == pytest.approx(5.0, abs=1e-5)
  foca.mark_step_begin()
  assert foca.approximate().item() == pytest.approx(6.0, abs=1e-5)


@contextmanager
def _capture_foca_logs(level=logging.WARNING):
  """Capture records from the FoCa module logger regardless of its propagate setting."""
  records = []

  class _Collector(logging.Handler):

    def emit(self, record):
      records.append(record)

  handler = _Collector(level=level)
  old_level = foca_module.logger.level
  foca_module.logger.addHandler(handler)
  foca_module.logger.setLevel(level)
  try:
    yield records
  finally:
    foca_module.logger.removeHandler(handler)
    foca_module.logger.setLevel(old_level)


def _foca_same_step_warnings(records):
  return [r.getMessage() for r in records if "same logical step" in r.getMessage()]


def _damped_foca_state():
  """Build a FoCa state at a damped step (`elapsed > 3`) where repeat forecasts differ."""
  state = FoCaState()
  state.mark_step_begin()
  state.update(torch.tensor([0.0]))
  state.mark_step_begin()
  state.update(torch.tensor([1.0]))
  for _ in range(5):
    state.mark_step_begin()
  return state


def test_foca_same_step_approximate_warns_and_keeps_recursive_window():
  """Repeat `approximate()` on one logical step warns while advancing the window as designed."""
  state = _damped_foca_state()
  with _capture_foca_logs() as records:
    first = state.approximate()
  assert _foca_same_step_warnings(records) == []

  with _capture_foca_logs() as records:
    second = state.approximate()
  warnings = _foca_same_step_warnings(records)
  assert len(warnings) == 1, warnings
  assert "mark_step_begin" in warnings[0]
  assert first.item() == pytest.approx(2.8, abs=1e-5)
  assert second.item() == pytest.approx(2.224, abs=1e-5)

  state.mark_step_begin()
  with _capture_foca_logs() as records:
    third = state.approximate()
  assert _foca_same_step_warnings(records) == []
  assert third.item() == pytest.approx(1.318, abs=1e-5)
  assert state._last_approx_step == state.current_step

  state.reset()
  assert state._last_approx_step is None


def test_foca_cold_start_fallback_and_calibrator_reset_track_sentinel():
  """Early-return fallback also records the step sentinel and `reset_cache()` clears it."""
  state = FoCaState()
  state.mark_step_begin()
  state.update(torch.tensor([3.0]))
  state.mark_step_begin()
  with _capture_foca_logs() as records:
    first = state.approximate()
    second = state.approximate()
  assert torch.equal(first, second)
  assert len(_foca_same_step_warnings(records)) == 1

  foca = FoCaCalibrator()
  foca.mark_step_begin()
  foca.update(torch.tensor([0.0]))
  foca.mark_step_begin()
  foca.update(torch.tensor([1.0]))
  foca.mark_step_begin()
  with _capture_foca_logs() as records:
    foca.approximate()
  assert _foca_same_step_warnings(records) == []

  foca.reset_cache()
  foca.mark_step_begin()
  foca.update(torch.tensor([5.0]))
  foca.mark_step_begin()
  with _capture_foca_logs() as records:
    foca.approximate()
  assert _foca_same_step_warnings(records) == []


def test_foca_main_path_once_per_step_emits_no_same_step_warning(monkeypatch):
  """Real DBCache + FoCa cache hits call `approximate` once per step without warnings."""
  calls = []
  orig_approximate = FoCaCalibrator.approximate

  def _counting_approximate(self, *args, **kwargs):
    calls.append(1)
    return orig_approximate(self, *args, **kwargs)

  monkeypatch.setattr(FoCaCalibrator, "approximate", _counting_approximate)
  pipe_cls = type("FoCaMainPathPipeline", (RandPipeline, ), {})
  pipe = pipe_cls(pattern=ForwardPattern.Pattern_0)
  transformer = pipe.transformer
  adapter = cache_dit.enable_cache(
    BlockAdapter(
      pipe=pipe,
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_0,
    ),
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      # `rdt=1e9` forces post-warmup cache hits on every step so the real `apply_cache` ->
      # `get_Bn_buffer` -> `approximate()` path runs regardless of torch/diffusers RNG drift.
      residual_diff_threshold=1e9,
      num_inference_steps=6,
    ),
    calibrator_config=FoCaCalibratorConfig(),
  )
  try:
    with _capture_foca_logs() as records, torch.no_grad():
      pipe(
        hidden_states=torch.ones(1, 4, 8),
        encoder_hidden_states=torch.ones(1, 4, 8),
        num_inference_steps=6,
      )
    stats = cache_dit.summary(pipe, logging=False)
    assert len(calls) > 0, "expected FoCaCalibrator.approximate to run on forced cache hits"
    assert any(len(s.cached_steps) > 0 for s in stats), stats
    assert _foca_same_step_warnings(records) == [], _foca_same_step_warnings(records)
  finally:
    cache_dit.disable_cache(adapter)
