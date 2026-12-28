import gc

import pytest
import torch

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern
from cache_dit.caching.cache_contexts.calibrators import DMDCalibratorConfig
from cache_dit.caching.cache_contexts.calibrators import dmd as dmd_module
from cache_dit.caching.cache_contexts.calibrators.dmd import DMDState
from cache_dit.caching.load_configs import load_cache_config
from cache_dit.caching.params_modifier import ParamsModifier
from utils import RandPipeline


def _trajectory(t: int) -> torch.Tensor:
  gen = torch.Generator().manual_seed(0)
  basis = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float64, generator=gen))[0][:, :3]
  coeffs = torch.tensor([0.95 ** t, 0.9 ** t, 0.8 ** t], dtype=torch.float64)
  return (basis @ coeffs).float().reshape(1, 4, 8)


def test_dmd_lowrank_svd_does_not_seed_other_devices(monkeypatch):
  """A CPU fit must not even enqueue a seed for a lazily initialized CUDA device."""
  seeds = []
  monkeypatch.setattr(torch.cuda, "manual_seed_all", seeds.append)
  matrix = torch.arange(32, dtype=torch.float64).reshape(8, 4)
  before = torch.get_rng_state()
  dmd_module._dmd_svd(matrix, "low")
  assert torch.equal(torch.get_rng_state(), before)
  assert seeds == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dmd_lowrank_svd_preserves_rng_states(device):
  matrix = torch.arange(32, device=device, dtype=torch.float64).reshape(8, 4)
  with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
    torch.cuda.manual_seed_all(123)
    cpu_state = torch.get_rng_state()
    gpu_states = torch.cuda.get_rng_state_all()
    dmd_module._dmd_svd(matrix, "low")
    assert torch.equal(torch.get_rng_state(), cpu_state)
    for old, new in zip(gpu_states, torch.cuda.get_rng_state_all()):
      assert torch.equal(old, new)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dmd_lowrank_svd_ignores_the_caller_rng(device):
  """The scoped seed keeps low-rank fits deterministic for any caller RNG state."""
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("requires CUDA")
  matrix = torch.arange(32, device=device, dtype=torch.float64).reshape(8, 4)
  torch.manual_seed(1)
  first = dmd_module._dmd_svd(matrix, "low")
  torch.manual_seed(2)
  second = dmd_module._dmd_svd(matrix, "low")
  for left, right in zip(first, second):
    assert torch.equal(left, right)


@pytest.mark.parametrize("svd_precision", ["low", "medium", "high"])
def test_dmd_forecast_on_cpu_for_every_svd_precision(svd_precision):
  # Rank-3 linear dynamics are exactly representable by DMD, so every precision
  # level must extrapolate instead of silently falling back to the last snapshot.
  state = DMDState(history=6, svd_precision=svd_precision)
  for t in range(6):
    state.mark_step_begin()
    state.update(_trajectory(t))
  state.mark_step_begin()
  pred = state.approximate()
  target = _trajectory(6)
  assert not torch.equal(pred, _trajectory(5))
  assert torch.allclose(pred, target, rtol=1e-4, atol=1e-5)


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


@pytest.mark.parametrize(
  "fragment",
  [
    pytest.param(
      lambda: DMDCalibratorConfig().reset(dmd_svd_precision="typo"),
      id="switches-unset",
    ),
    pytest.param(
      lambda: DMDCalibratorConfig().reset(enable_calibrator=True, dmd_svd_precision="typo"),
      id="switch-set",
    ),
  ],
)
def test_enable_cache_rejects_a_partially_reset_calibrator_config(fragment):
  """A partial reset has no previous values to merge, so `enable_cache` must explain itself.

  The first fragment used to be accepted silently: with both switches left as `None` it built no
  calibrator at all, so the bad precision was never looked at.
  """
  gc.collect()
  pipe = RandPipeline(pattern=ForwardPattern.Pattern_0)
  transformer = pipe.transformer
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )
  with pytest.raises(ValueError, match="refresh_context"):
    cache_dit.enable_cache(
      adapter,
      cache_config=DBCacheConfig(),
      calibrator_config=fragment(),
    )
  del pipe, adapter
  gc.collect()


@pytest.mark.parametrize("details,expected", [(False, "DMDH?"), (True, "DMD_H(?, ?)")])
def test_partially_reset_config_still_strifies(details, expected):
  """Logging calls `strify()` on every config, including one that was reset before re-filling."""
  assert DMDCalibratorConfig().reset(dmd_rank=8).strify(details=details) == expected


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


def _four_snapshot_state() -> DMDState:
  state = DMDState(history=6)
  for t in range(4):
    state.mark_step_begin()
    state.update(_trajectory(t))
  state.mark_step_begin()
  return state


def test_dmd_fit_oom_is_raised(monkeypatch):
  """An OOM inside the fit must abort the forward instead of silently reusing a snapshot."""
  state = _four_snapshot_state()

  def boom(*args, **kwargs):
    raise torch.OutOfMemoryError("out of memory")

  monkeypatch.setattr(dmd_module, "_dmd_svd", boom)
  with pytest.raises(torch.OutOfMemoryError):
    state.approximate()


def test_dmd_fit_failure_falls_back_and_is_counted(monkeypatch, caplog):
  """A non-OOM fit failure still reuses the newest snapshot, but records and reports it once."""
  state = _four_snapshot_state()

  def boom(*args, **kwargs):
    raise RuntimeError("degenerate fit")

  monkeypatch.setattr(dmd_module, "_dmd_svd", boom)
  with caplog.at_level("WARNING"):
    pred = state.approximate()
  assert torch.equal(pred, state.snapshots[-1][1])
  assert state._fit_failures == 1
  assert sum("DMD" in record.message for record in caplog.records) == 1


def test_dmd_non_finite_forecast_falls_back_and_is_reported_once(monkeypatch, caplog):
  """A forecast that is not finite reuses the newest snapshot, and says so once."""

  state = _four_snapshot_state()
  monkeypatch.setattr(dmd_module, "_dmd_eval", lambda fit, k: None)
  with caplog.at_level("WARNING"):
    for _ in range(2):
      assert torch.equal(state.approximate(), state.snapshots[-1][1])

  assert state._fit_failures == 0
  assert state._fallback_count == 2
  reports = [record for record in caplog.records if "DMD forecast" in record.message]
  assert len(reports) == 1, reports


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("chunk_rows", [None, 512])
def test_dmd_cuda_tall_skinny_qr_matches_cpu(chunk_rows, monkeypatch):
  """The CUDA two-level QR reduction must match the CPU reduction on the same window."""
  if chunk_rows is not None:
    monkeypatch.setattr(dmd_module, "_DMD_CHUNK_ROWS", chunk_rows)
  gen = torch.Generator().manual_seed(0)
  width = 1027
  basis = torch.linalg.qr(torch.randn(width, 4, generator=gen, dtype=torch.float64))[0][:, :3]
  steps = torch.arange(8, dtype=torch.float64)
  coeffs = torch.stack([0.95 ** steps, (0.4 * steps).cos(), (0.4 * steps).sin()])
  frames = (basis @ coeffs).mT.float().reshape(len(steps), 1, width)

  def forecast(device):
    state = DMDState(history=6)
    for t in range(6):
      state.mark_step_begin()
      state.update(frames[t].to(device))
    state.mark_step_begin()
    assert state._fit_failures == 0
    assert state._fallback_count == 0
    return state.approximate().cpu()

  cuda_pred = forecast("cuda")
  torch.testing.assert_close(cuda_pred, forecast("cpu"), rtol=1e-5, atol=1e-5)
  torch.testing.assert_close(cuda_pred, frames[6], rtol=1e-4, atol=1e-4)


def test_partial_reset_dmd_config_works_as_a_refresh_increment():
  """Re-filled fields merge into an existing DMD config, which is the supported entry point."""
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
    calibrator_config=DMDCalibratorConfig(),
  )
  try:
    cache_dit.refresh_context(
      transformer,
      calibrator_config=DMDCalibratorConfig().reset(dmd_rank=8),
    )
    output = pipe(
      torch.randn(1, 32, 16),
      encoder_hidden_states=torch.randn(1, 32, 16),
      num_inference_steps=2,
    )
    sample = output.sample if hasattr(output, "sample") else output
    assert torch.isfinite(sample).all()
    calibrator, _ = transformer._context_manager.get_context().get_calibrators()
    assert calibrator.rank == 8
  finally:
    cache_dit.disable_cache(adapter)
    del pipe, adapter
    gc.collect()


def test_partial_reset_dmd_config_works_as_a_params_modifier():
  """The same increment reaches the contexts through `ParamsModifier`'s merge."""
  gc.collect()
  torch.manual_seed(0)
  pipe = RandPipeline(pattern=ForwardPattern.Pattern_0)
  transformer = pipe.transformer
  cache_config = DBCacheConfig(max_warmup_steps=1, residual_diff_threshold=0.99)
  adapter = cache_dit.enable_cache(
    BlockAdapter(
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_0,
      params_modifiers=[
        ParamsModifier(
          cache_config=DBCacheConfig(max_warmup_steps=1, residual_diff_threshold=0.99),
          calibrator_config=DMDCalibratorConfig().reset(dmd_rank=8),
        )
      ],
    ),
    cache_config=cache_config,
    calibrator_config=DMDCalibratorConfig(),
  )
  try:
    output = pipe(
      torch.randn(1, 32, 16),
      encoder_hidden_states=torch.randn(1, 32, 16),
      num_inference_steps=2,
    )
    sample = output.sample if hasattr(output, "sample") else output
    assert torch.isfinite(sample).all()
    calibrator, _ = transformer._context_manager.get_context().get_calibrators()
    assert calibrator.rank == 8
  finally:
    cache_dit.disable_cache(adapter)
    del pipe, adapter
    gc.collect()
