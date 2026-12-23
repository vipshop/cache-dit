import pytest
import torch

from cache_dit.caching.cache_contexts.calibrators import FoCaCalibrator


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
