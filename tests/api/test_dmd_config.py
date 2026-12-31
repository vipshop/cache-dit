import os
import tempfile

import pytest
import torch
import yaml

from cache_dit.caching.load_configs import load_configs, load_cache_config
from cache_dit.caching.cache_contexts import (
  DMDCalibratorConfig,
  TaylorSeerCalibratorConfig,
  DBCacheConfig,
)
from cache_dit.caching.cache_contexts.calibrators import dmd as dmd_module
from cache_dit.caching.cache_contexts.calibrators.dmd import DMDState


class TestDMDConfigLoading:

  def test_load_dmd_from_dict_basic(self):
    """Load DMD config from a dict with only enable_dmd set, verify defaults."""
    result = load_configs(
      {"cache_config": {
        "enable_dmd": True
      }},
      return_dict=True,
    )
    calibrator = result["calibrator_config"]
    assert isinstance(calibrator, DMDCalibratorConfig), \
        f"Expected DMDCalibratorConfig, got {type(calibrator).__name__}"
    assert calibrator.enable_calibrator is True
    assert calibrator.enable_encoder_calibrator is True  # follows enable_dmd
    assert calibrator.dmd_history == 6
    assert calibrator.dmd_rank == 0
    assert calibrator.dmd_ridge == 1e-8
    assert calibrator.dmd_svd_precision == "medium"
    assert calibrator.calibrator_type == "dmd"

  def test_load_dmd_from_dict_full(self):
    """Load DMD config from a dict with all fields explicitly set."""
    result = load_configs(
      {
        "cache_config": {
          "enable_dmd": True,
          "enable_encoder_dmd": False,
          "calibrator_cache_type": "hidden_states",
          "dmd_history": 4,
          "dmd_rank": 2,
          "dmd_ridge": 1e-6,
          "dmd_svd_precision": "high",
        },
      },
      return_dict=True,
    )
    calibrator = result["calibrator_config"]
    assert isinstance(calibrator, DMDCalibratorConfig)
    assert calibrator.enable_calibrator is True
    assert calibrator.enable_encoder_calibrator is False
    assert calibrator.calibrator_cache_type == "hidden_states"
    assert calibrator.dmd_history == 4
    assert calibrator.dmd_rank == 2
    assert calibrator.dmd_ridge == 1e-6
    assert calibrator.dmd_svd_precision == "high"

  def test_load_dmd_from_yaml(self):
    """Load DMD config from examples/configs/cache_dmd.yaml."""
    yaml_path = os.path.join(
      os.path.dirname(__file__),
      "..",
      "..",
      "examples",
      "configs",
      "cache_dmd.yaml",
    )
    result = load_configs(yaml_path, return_dict=True)
    calibrator = result["calibrator_config"]
    assert isinstance(calibrator, DMDCalibratorConfig)
    assert calibrator.enable_calibrator is True
    assert calibrator.dmd_history == 6
    assert calibrator.dmd_svd_precision == "medium"

  def test_load_dmd_from_temp_yaml(self):
    """Load DMD config from a temporary YAML file to avoid fs dependency."""
    yaml_content = {
      "cache_config": {
        "enable_dmd": True,
        "dmd_history": 3,
        "dmd_svd_precision": "low",
        "max_warmup_steps": 4,
      },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
      yaml.dump(yaml_content, f)
      tmp_path = f.name

    try:
      result = load_configs(tmp_path, return_dict=True)
      calibrator = result["calibrator_config"]
      cache = result["cache_config"]
      assert isinstance(calibrator, DMDCalibratorConfig)
      assert calibrator.dmd_history == 3
      assert calibrator.dmd_svd_precision == "low"
      assert isinstance(cache, DBCacheConfig)
      assert cache.max_warmup_steps == 4
    finally:
      os.unlink(tmp_path)

  def test_load_cache_config_dmd(self):
    """load_cache_config returns correct tuple for DMD."""
    cache_config, calibrator_config = load_cache_config(
      {"cache_config": {
        "enable_dmd": True,
        "dmd_history": 5
      }}, )
    assert isinstance(cache_config, DBCacheConfig)
    assert isinstance(calibrator_config, DMDCalibratorConfig)
    assert calibrator_config.dmd_history == 5

  def test_dmd_and_taylorseer_mutual_exclusion(self):
    """Setting both enable_dmd and enable_taylorseer must raise ValueError."""
    with pytest.raises(ValueError, match="mutually exclusive"):
      load_configs(
        {
          "cache_config": {
            "enable_taylorseer": True,
            "enable_dmd": True,
          },
        },
        return_dict=True,
      )

  def test_taylorseer_still_works(self):
    """Regression: TaylorSeer config loading still functions."""
    result = load_configs(
      {
        "cache_config": {
          "enable_taylorseer": True,
          "taylorseer_order": 2,
        },
      },
      return_dict=True,
    )
    calibrator = result["calibrator_config"]
    assert isinstance(calibrator, TaylorSeerCalibratorConfig)
    assert calibrator.taylorseer_order == 2

  def test_dmd_to_kwargs(self):
    """DMDCalibratorConfig.to_kwargs() maps fields to DMDCalibrator kwargs."""
    result = load_configs(
      {"cache_config": {
        "enable_dmd": True,
        "dmd_history": 7
      }},
      return_dict=True,
    )
    kwargs = result["calibrator_config"].to_kwargs()
    assert kwargs["history"] == 7
    assert kwargs["rank"] == 0
    assert kwargs["ridge"] == 1e-8
    assert kwargs["svd_precision"] == "medium"


def _dmd_trajectory(t: int) -> torch.Tensor:
  """Build a rank-3 decaying linear-dynamics snapshot at the given step.

  :param t: Integer step index along the decay trajectory.
  :returns: Snapshot tensor shaped `(1, 4, 8)`.
  """
  gen = torch.Generator().manual_seed(0)
  basis = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float64, generator=gen))[0][:, :3]
  coeffs = torch.tensor([0.95 ** t, 0.9 ** t, 0.8 ** t], dtype=torch.float64)
  return (basis @ coeffs).float().reshape(1, 4, 8)


@pytest.mark.parametrize("svd_precision", ["low", "medium", "high"])
def test_dmd_state_forecasts_linear_dynamics_not_last_frame(svd_precision):
  """DMD extrapolates rank-3 linear dynamics rather than reusing the last snapshot.

  :param svd_precision: SVD precision level forwarded to ``DMDState``.
  """
  state = DMDState(history=6, svd_precision=svd_precision)
  for t in range(6):
    state.mark_step_begin()
    state.update(_dmd_trajectory(t))
  state.mark_step_begin()
  pred = state.approximate()
  assert torch.isfinite(pred).all()
  assert not torch.equal(pred, _dmd_trajectory(5))
  assert torch.allclose(pred, _dmd_trajectory(6), rtol=1e-4, atol=1e-5)


def test_dmd_lowrank_svd_does_not_seed_other_devices(monkeypatch):
  """A CPU fit must not even enqueue a seed for a lazily initialized CUDA device."""
  seeds = []
  monkeypatch.setattr(torch.cuda, "manual_seed_all", seeds.append)
  matrix = torch.arange(32, dtype=torch.float64).reshape(8, 4)
  before = torch.get_rng_state()
  dmd_module._dmd_svd(matrix, "low")
  assert torch.equal(torch.get_rng_state(), before)
  assert seeds == []


def test_dmd_lowrank_svd_ignores_the_caller_rng():
  """The scoped seed keeps low-rank fits deterministic for any caller RNG state."""
  matrix = torch.arange(32, dtype=torch.float64).reshape(8, 4)
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(1)
    first = dmd_module._dmd_svd(matrix, "low")
    torch.manual_seed(2)
    second = dmd_module._dmd_svd(matrix, "low")
  for left, right in zip(first, second):
    assert torch.equal(left, right)


@pytest.mark.parametrize(
  "kwargs,match",
  [
    pytest.param({
      "history": 4,
      "svd_precision": "typo"
    }, "svd_precision", id="precision"),
    pytest.param({"history": 0}, "history", id="history"),
    pytest.param({"rank": -1}, "rank", id="rank"),
    pytest.param({"ridge": -1.0}, "ridge", id="negative-ridge"),
    pytest.param({"ridge": float("nan")}, "ridge", id="nan-ridge"),
  ],
)
def test_dmd_state_validates_its_parameters(kwargs, match):
  """A hand-built `DMDState` fails loudly instead of degrading to a silent reuse."""
  with pytest.raises(ValueError, match=match):
    DMDState(**kwargs)


def test_dmd_config_rejects_an_unknown_precision_at_parse_time():
  """The config dataclass catches a bad precision while the YAML/CLI values are parsed."""
  with pytest.raises(ValueError, match="svd_precision"):
    DMDCalibratorConfig(dmd_svd_precision="typo")


def test_load_cache_config_rejects_an_unknown_precision():
  """The public loader reports the bad precision instead of failing at the first cached step."""
  with pytest.raises(ValueError, match="svd_precision"):
    load_cache_config({"cache_config": {"enable_dmd": True, "dmd_svd_precision": "typo"}})


@pytest.mark.parametrize("anchors", [(0, 1, 2), (0, 2, 5), (0, 1, 2, 3, 6)])
def test_dmd_taylor_uses_consecutive_compute_anchors(anchors):
  """A linear signal stays linear during warmup and after a change of cadence."""
  state = DMDState()
  for t in range(anchors[-1] + 1):
    state.mark_step_begin()
    if t in anchors:
      state.update(torch.full((1, 2, 3), float(t)))
    else:
      state.approximate()
  state.mark_step_begin()
  expected = torch.full((1, 2, 3), float(anchors[-1] + 1))
  torch.testing.assert_close(state.approximate(), expected)


def test_dmd_taylor_keeps_anchors_when_the_input_buffer_is_reused():
  """Both the value and its slope must survive writes to the caller's tensor."""
  state = DMDState(history=1)
  buffer = torch.empty(1, 2, 3)
  for t in range(3):
    state.mark_step_begin()
    state.update(buffer.fill_(t))
  buffer.fill_(-1)
  state.mark_step_begin()
  torch.testing.assert_close(state.approximate(), torch.full_like(buffer, 3.0))


def test_dmd_shape_change_resets_snapshots_and_taylor_ladder():
  """A new shape must drop the old ladder instead of broadcasting stale anchors."""
  state = DMDState(history=3)
  for t in range(3):
    state.mark_step_begin()
    state.update(torch.full((1, 4, 3), float(t)))
  state.mark_step_begin()
  state.update(torch.full((1, 1, 3), 10.0))
  assert len(state.snapshots) == 1
  assert state.snapshots[0][1].shape == (1, 1, 3)
  assert state.state["dY_prev"][0] is None
  assert state.state["dY_current"][0].shape == (1, 1, 3)
  torch.testing.assert_close(state.approximate(), torch.full((1, 1, 3), 10.0))
  for t in range(3):
    state.mark_step_begin()
    state.update(torch.full((1, 1, 3), 11.0 + t))
  state.mark_step_begin()
  torch.testing.assert_close(state.approximate(), torch.full((1, 1, 3), 14.0))


def test_dmd_amplitude_includes_the_newest_snapshot_outside_the_input_span():
  """The final snapshot adds a new direction that must enter the least-squares fit."""
  state = DMDState(history=4, rank=1, ridge=0.0)
  for a, b in [(1, 0), (2, 0), (4, 0), (8, 5)]:
    state.mark_step_begin()
    state.update(torch.tensor([a, b] + [0] * 30, dtype=torch.float64))
  state.mark_step_begin()
  # X's right singular vector is proportional to [1, 2, 4]. The exact mode
  # points along X' @ [1, 2, 4] = [42, 20, ...], with eigenvalue 2.
  mode = torch.tensor([42, 20] + [0] * 30, dtype=torch.float64)
  projection = mode * ((8 * 42 + 5 * 20) / (42 ** 2 + 20 ** 2))
  torch.testing.assert_close(state.approximate(), 2 * projection)


@pytest.mark.parametrize("width", [3, 1027])
def test_dmd_oscillatory_batch_at_fractional_horizons(width, monkeypatch):
  """Reuse each batch item's decay and rotation fit over several skips."""
  t = torch.arange(width, dtype=torch.float64)
  basis = torch.stack([torch.ones_like(t), t.cos(), t.sin()], dim=1)
  rates = torch.tensor([0.96, 0.91], dtype=torch.float64)
  angles = torch.tensor([0.4, 0.7], dtype=torch.float64)

  def signal(step):
    phase = angles * step
    coeffs = torch.stack([rates ** step, phase.cos(), phase.sin()])
    return (basis @ coeffs).mT

  rows = []
  lstsq = torch.linalg.lstsq

  def record_rows(modes, target):
    rows.append(modes.shape[0])
    return lstsq(modes, target)

  monkeypatch.setattr(torch.linalg, "lstsq", record_rows)
  # Include a final chunk shorter than the history window.
  monkeypatch.setattr(dmd_module, "_DMD_CHUNK_ROWS", 512)
  state = DMDState(history=6, ridge=0.0)
  for step in range(11):
    state.mark_step_begin()
    if step % 2 == 0:
      state.update(signal(step / 2))
  for step in (11, 12, 13):
    state.mark_step_begin()
    torch.testing.assert_close(state.approximate(), signal(step / 2), rtol=1e-9, atol=1e-9)
  assert rows == [min(width, state.history)] * 2
  assert state._fallback_count == 0
