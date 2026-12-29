import pytest
import torch

from cache_dit.caching.cache_contexts.calibrators import TaylorSeerCalibrator

N_DERIVATIVES = [1, 2, 3]
MAX_WARMUP_STEPS = [2, 5]
SKIP_INTERVAL_STEPS = [1, 2]


def _evaluate_trajectory(
  n_derivatives: int,
  max_warmup_steps: int,
  skip_interval_steps: int,
) -> dict:
  """Run a quadratic trajectory and collect exact-step and forecast errors.

  :param n_derivatives: Taylor derivative order passed to the calibrator.
  :param max_warmup_steps: Full-compute warmup steps passed to the calibrator.
  :param skip_interval_steps: Full-compute refresh interval passed to the calibrator.
  :returns: Dict with compute/approximation counts, mean errors, and signal scale.
  """
  calibrator = TaylorSeerCalibrator(
    n_derivatives=n_derivatives,
    max_warmup_steps=max_warmup_steps,
    skip_interval_steps=skip_interval_steps,
  )
  values = torch.arange(0, 10, 0.1, dtype=torch.float64) ** 2
  approx_errors = []
  naive_errors = []
  last_anchor = None
  n_compute = 0
  for target in values:
    y = target.reshape(1)
    out = calibrator.step(y.clone())
    assert torch.isfinite(out).all()
    state = calibrator.states["default"]
    if state.last_non_approximated_step == state.current_step:
      assert torch.equal(out, y)
      last_anchor = out.clone()
      n_compute += 1
    else:
      assert last_anchor is not None
      approx_errors.append(float((out - y).abs().item()))
      naive_errors.append(float((last_anchor - y).abs().item()))
  mean_approx = sum(approx_errors) / len(approx_errors) if approx_errors else 0.0
  mean_naive = sum(naive_errors) / len(naive_errors) if naive_errors else 0.0
  return {
    "mean_approx_error": mean_approx,
    "mean_naive_error": mean_naive,
    "n_approx": len(approx_errors),
    "n_compute": n_compute,
    "total": len(values),
    "y_max": float(values.abs().max()),
  }


def _assert_forecast_quality(result: dict) -> None:
  """Assert that forecast errors beat naive last-anchor reuse by a wide margin.

  :param result: Summary dict returned by `_evaluate_trajectory`.
  """
  assert result["n_approx"] > 0
  assert result["n_compute"] > 0
  assert result["mean_approx_error"] > 0.0
  assert result["mean_approx_error"] < 0.1 * result["mean_naive_error"]
  assert result["mean_approx_error"] < 0.001 * result["y_max"]


@pytest.mark.parametrize("n_derivatives", N_DERIVATIVES)
@pytest.mark.parametrize("max_warmup_steps", MAX_WARMUP_STEPS)
@pytest.mark.parametrize("skip_interval_steps", SKIP_INTERVAL_STEPS)
def test_taylor_seer_calibrator(
  n_derivatives,
  max_warmup_steps,
  skip_interval_steps,
):
  """Compute steps return exact inputs and skipped steps forecast far better than naive reuse."""
  result = _evaluate_trajectory(n_derivatives, max_warmup_steps, skip_interval_steps)
  assert result["n_compute"] + result["n_approx"] == result["total"]
  if skip_interval_steps == 1:
    assert result["n_approx"] == 0
    assert result["n_compute"] == result["total"]
    assert result["mean_approx_error"] == 0.0
  else:
    _assert_forecast_quality(result)


@pytest.mark.parametrize("max_warmup_steps", MAX_WARMUP_STEPS)
def test_taylor_seer_second_order_beats_first_order_on_quadratic(max_warmup_steps):
  """On a quadratic signal with skip_interval=2, order 2 forecasts better than order 1."""
  first = _evaluate_trajectory(1, max_warmup_steps, 2)
  second = _evaluate_trajectory(2, max_warmup_steps, 2)
  assert second["mean_approx_error"] < first["mean_approx_error"]


def test_taylor_seer_reset_cache_matches_fresh_instance():
  """`reset_cache` clears counters and ladders while keeping names, matching a fresh instance."""
  calibrator = TaylorSeerCalibrator(n_derivatives=2, max_warmup_steps=2, skip_interval_steps=2)
  for i in range(15):
    calibrator.step(torch.tensor([float(i * i + i)], dtype=torch.float64))
  assert "default" in calibrator.states
  keys_before = set(calibrator.states)
  calibrator.reset_cache()
  assert set(calibrator.states) == keys_before
  state = calibrator.states["default"]
  assert state.current_step == -1
  assert state.last_non_approximated_step == -1
  assert all(entry is None for entry in state.state["dY_current"])

  fresh = TaylorSeerCalibrator(n_derivatives=2, max_warmup_steps=2, skip_interval_steps=2)
  for i in range(20):
    y = torch.tensor([float(i * i + 3 * i)], dtype=torch.float64)
    assert torch.equal(calibrator.step(y.clone()), fresh.step(y.clone()))


def test_taylor_seer_named_streams_are_independent():
  """Interleaved named streams match stepping separate single-stream calibrators."""
  calibrator = TaylorSeerCalibrator(n_derivatives=1, max_warmup_steps=2, skip_interval_steps=2)
  stream_a = TaylorSeerCalibrator(n_derivatives=1, max_warmup_steps=2, skip_interval_steps=2)
  stream_b = TaylorSeerCalibrator(n_derivatives=1, max_warmup_steps=2, skip_interval_steps=2)
  for i in range(12):
    ya = torch.tensor([0.3 * i + 1.0], dtype=torch.float64)
    yb = torch.tensor([-0.7 * i - 2.0], dtype=torch.float64)
    assert torch.equal(calibrator.step(ya, name="a"), stream_a.step(ya))
    assert torch.equal(calibrator.step(yb, name="b"), stream_b.step(yb))
    assert torch.equal(calibrator.step(ya, name="a"), stream_a.step(ya))


def test_taylor_seer_forecast_checks_detect_broken_approximation(monkeypatch):
  """The numerical assertions fail loudly on stale-anchor or zero forecasts."""
  target = "cache_dit.caching.cache_contexts.calibrators.taylorseer.TaylorSeerState.approximate"
  monkeypatch.setattr(target, lambda self: self.state["dY_current"][0].clone())
  with pytest.raises(AssertionError):
    _assert_forecast_quality(_evaluate_trajectory(1, 2, 2))

  monkeypatch.setattr(target, lambda self: torch.zeros_like(self.state["dY_current"][0]))
  with pytest.raises(AssertionError):
    _assert_forecast_quality(_evaluate_trajectory(1, 2, 2))
