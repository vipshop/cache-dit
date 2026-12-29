# FoCa (Forecast then Calibrate) calibrator — an ODE-based predictor-corrector
# alternative to the TaylorSeer polynomial forecaster.
#
# FoCa: Forecast then Calibrate: Feature Caching as ODE for Efficient Diffusion
# Transformers (Zheng et al., 2025, https://arxiv.org/abs/2508.16211).
#
# Why an ODE solver: across denoising steps, the hidden feature evolution follows
# a near-linear ODE dF/dt = g_θ(F, t). While g_θ is not directly solvable,
# classical linear multi-step integration methods — which only depend on cached
# historical values — can integrate this ODE stably. FoCa pairs a BDF2 predictor
# (2nd-order backward differentiation formula) with a Heun corrector (explicit
# trapezoidal rule) to achieve stable long-skip prediction.
#
# ============================================================
# KEY DIFFERENCE from TaylorSeer — recursive vs. anchored prediction
# ============================================================
#
#   TaylorSeer: always predicts from the MOST RECENT FULL-COMPUTE anchor.
#     F_pred(t+k) = F(t) + dF/dt * k + d²F/dt² * k²/2! + ...
#     Polynomial extrapolation from a single anchor → diverges at large k.
#
#   FoCA: predicts RECURSIVELY using the TWO MOST RECENT values (full-compute
#     OR cached predictions), then CORRECTS with the most recent full-compute
#     anchor to prevent drift.
#
#     Step 0(FC) → F0          Step 1(FC) → F1
#     Step 2(cache): BDF2(F1, F0) → P2, Heun(P2, anchor=F1)
#     Step 3(cache): BDF2(P2, F1) → P3, Heun(P3, anchor=F1)  ← recursive!
#     Step 4(FC)   → F4 (new anchor)
#     Step 5(cache): BDF2(F4, P3) → P5, Heun(P5, anchor=F4)
#
#   This recursive approach better preserves local smoothness across adjacent
#   cached steps. The Heun corrector prevents error accumulation by anchoring
#   the prediction to the most recent full-compute step's derivative.
#
# ============================================================
# Relationship with DBCache — a drop-in forecast layer
# ============================================================
#
#   DBCache's residual fusion formula is fixed (apply_cache):
#       hidden_states = Bn_residual(t) + Fn_output(t+1)
#   The calibrator only forecasts the LEFT operand (Bn_residual from step t).
#   The RIGHT operand, Fn_output(t+1), is ALWAYS freshly computed by the Fn
#   blocks — this is how current-step information is injected.
#   Without a calibrator, Bn_residual(t) is the stale value from the last
#   full-compute step. With FoCaCalibrator, it is replaced by the FoCA
#   forecast of what the Bn residual should be at the CURRENT step.
#   The calibrator does not touch DBCache's threshold logic, diff tracking,
#   or accumulation guards; it only provides a better `hidden_states_prev`
#   via get_Bn_buffer() → calibrator.approximate().
#
# ============================================================
# Core algorithm (per-step slopes normalized by step spans)
# ============================================================
#
#   State per stream (4 tensors + 5 step counters):
#     current_step    — logical step counter, advanced by mark_step_begin()
#                        on EVERY denoising step (full-compute or cache)
#     F_k, F_km1      — rolling window of the two most recent values
#                        (updated in both update() and approximate())
#     k_step, km1_step — logical steps at which F_k and F_km1 were recorded
#                        (tracked alongside F_k/F_km1 on every advance)
#     F_full, F_full_prev — anchors from the two most recent FULL-COMPUTE steps
#                        (updated only on full-compute steps via update())
#     last_full_step, prev_full_step — logical steps of F_full and F_full_prev
#
#   Span-normalized derivatives (per logical denoising step):
#     elapsed = current_step - last_full_step
#     anchor_span = max(1.0, last_full_step - prev_full_step)
#     curr_span = max(1.0, k_step - km1_step)
#     deriv_full = (F_full - F_full_prev) / anchor_span
#                        # anchor slope normalized by anchor step span
#     deriv_curr = (F_k - F_km1) / curr_span
#                        # local slope normalized by rolling-window span
#                        # (may contain cache drift)
#
#   Heun corrector (anchored to most recent full-compute step):
#     # For elapsed <= 3:
#     F_pred = F_full + (elapsed / 2) * (deriv_full + deriv_curr)
#     # For elapsed > 3 (damped toward anchor, w = 3 / elapsed):
#     F_pred = w * (F_full + (3 / 2) * (deriv_full + deriv_curr)) + (1 - w) * F_full
#
#   The Heun formula is the trapezoidal rule: start from the full-compute
#   anchor F_full, advance by elapsed steps, using the average of (a) the
#   span-normalized derivative between the two most recent full-compute
#   anchors, and (b) the span-normalized local derivative estimated from the
#   two most recent values. Dividing by anchor_span / curr_span keeps both
#   slopes per-step quantities even when full-compute anchors or rolling
#   window entries are separated by multiple cached steps (or lazy state
#   init shifts the logical step indices). This is fundamentally different
#   from TaylorSeer which multiplies deriv_full by elapsed directly — the
#   Heun average suppresses overshoot when the local derivative is noisy.
#
#   After approximate() returns, F_k/F_km1 (and k_step/km1_step) are advanced
#   with the predicted value and current_step, enabling recursive prediction
#   on the next cache step.
#
# ============================================================
# Calling chain
# ============================================================
#
#   cache_manager.mark_step_begin()        # every step → advance logical clock
#     → FoCaCalibrator.mark_step_begin()
#       → FoCaState.mark_step_begin()      # current_step += 1
#
#   cache_manager.get_Bn_buffer()          # cache hit → need forecast
#     → FoCaCalibrator.approximate()
#       → FoCaState.approximate()
#         → span-normalized deriv_full (/ anchor_span), deriv_curr (/ curr_span)
#         → Heun: F_full + (elapsed / 2) * (deriv_full + deriv_curr)
#           (damped toward F_full when elapsed > 3)
#         → advance F_k, F_km1 and k_step, km1_step with prediction
#
#   cache_manager.set_Bn_buffer()          # full-compute step → store truth
#     → FoCaCalibrator.update()
#       → FoCaState.update()
#         → advance F_full, F_full_prev anchors and last_full_step, prev_full_step
#         → advance F_k, F_km1 rolling window and k_step, km1_step

from typing import Dict

import torch

from .base import CalibratorBase

from ....logger import init_logger

logger = init_logger(__name__)


class FoCaState:
  """Per-stream Heun forecast state for one named calibration stream.

  Stores the two most recent feature values (full-compute or cached) for local derivative estimation
  and the two most recent full-compute anchors for the reliable anchor derivative. Predicts via the
  Heun trapezoidal rule anchored to the most recent full-compute step.
  """

  def __init__(self):
    self.current_step = -1
    self.last_full_step = -1
    self.prev_full_step = -1
    self.k_step = -1
    self.km1_step = -1
    self.F_k: torch.Tensor | None = None
    self.F_km1: torch.Tensor | None = None
    self.F_full: torch.Tensor | None = None
    self.F_full_prev: torch.Tensor | None = None
    self._last_approx_step: int | None = None

  def reset(self):
    """Clear all stored tensors and step counters."""

    self.current_step = -1
    self.last_full_step = -1
    self.prev_full_step = -1
    self.k_step = -1
    self.km1_step = -1
    self.F_k = None
    self.F_km1 = None
    self.F_full = None
    self.F_full_prev = None
    self._last_approx_step = None

  def mark_step_begin(self):
    """Advance the logical step counter by one."""

    self.current_step += 1

  def _check_shape(self, Y: torch.Tensor):
    """Reset state if the incoming tensor shape differs from the stored one.

    :param Y: Incoming tensor to compare against stored F_k.
    """

    if self.F_k is not None and Y.shape != self.F_k.shape:
      self.reset()

  def update(self, Y: torch.Tensor):
    """Commit a fully computed tensor as the newest full-compute anchor.

    Advances both the full-compute anchor pair (F_full, F_full_prev) and the rolling window (F_k,
    F_km1).  The rolling window is replaced entirely with the fresh full-compute value so that the
    next BDF2 step starts from a clean anchor.

    :param Y: Fully computed tensor to record at the current step.
    """

    self._check_shape(Y)
    self.prev_full_step = self.last_full_step
    self.last_full_step = self.current_step
    self.km1_step = self.k_step
    self.k_step = self.current_step
    self.F_full_prev = self.F_full
    self.F_full = Y.detach().clone()
    self.F_km1 = self.F_k
    self.F_k = Y.detach().clone()

  def approximate(self) -> torch.Tensor:
    """Forecast the tensor for the current step using the Heun trapezoidal rule.

    Anchors the prediction to the most recent full-compute step F_full and advances by
    ``elapsed`` steps using the average of the anchor derivative (divided by ``anchor_span``)
    and the local derivative (divided by ``curr_span``), where the spans come from the
    tracked ``last_full_step``/``prev_full_step`` and ``k_step``/``km1_step`` counters.
    For large cache gaps (elapsed > 3), the extrapolation is damped toward the anchor to
    prevent divergence on non-linear feature trajectories.  Falls back to reusing F_full
    when insufficient data is available.

    Expected to be called at most once per logical step after ``mark_step_begin()``. Calling it
    again on the same logical step still advances the recursive ``F_k``/``F_km1`` window (it is
    not a pure function) and logs a warning so accidental re-entry is visible.

    :returns: The forecast tensor for the current logical step.
    """

    if self.F_k is None:
      raise RuntimeError("FoCaState.approximate() called before any update().")
    if self.current_step == self._last_approx_step:
      logger.warning(f"FoCaState.approximate() called again on the same logical step "
                     f"{self.current_step}; each call advances the recursive F_k/F_km1 window. "
                     "Call approximate() at most once per logical step after mark_step_begin().")
    self._last_approx_step = self.current_step
    if self.F_km1 is None or self.F_full_prev is None:
      return self.F_full.clone() if self.F_full is not None else self.F_k.clone()

    elapsed = float(self.current_step - self.last_full_step)
    anchor_span = max(1.0, float(self.last_full_step - self.prev_full_step))
    curr_span = max(1.0, float(self.k_step - self.km1_step))
    deriv_full = (self.F_full - self.F_full_prev) / anchor_span
    deriv_curr = (self.F_k - self.F_km1) / curr_span
    # Heun trapezoidal rule anchored to the most recent full-compute step.
    # Clamp the effective horizon to at most 3 steps — beyond that the linear
    # assumption breaks down on real denoising trajectories and the prediction
    # is damped toward the anchor to suppress overshoot / blur.
    max_horizon = 3.0
    if elapsed <= max_horizon:
      F_pred = self.F_full + (elapsed / 2.0) * (deriv_full + deriv_curr)
    else:
      # Blend: Heun-at-horizon-3 weighted toward F_full for longer gaps.
      w = max_horizon / elapsed
      F_heun3 = self.F_full + (max_horizon / 2.0) * (deriv_full + deriv_curr)
      F_pred = w * F_heun3 + (1.0 - w) * self.F_full

    self.km1_step = self.k_step
    self.k_step = self.current_step
    self.F_km1 = self.F_k
    self.F_k = F_pred.detach().clone()
    return F_pred

  def step(self, Y: torch.Tensor) -> torch.Tensor:
    """Advance one step and return either the true tensor or its forecast.

    The first step (cold start) always records a full-compute anchor;
    every subsequent step returns a forecast via :meth:`approximate`.

    :param Y: Fully computed tensor when compute is required.
    :returns: The exact tensor (first step) or the FoCA forecast.
    """

    self.mark_step_begin()
    if self.last_full_step < 0:
      self.update(Y)
      return Y
    return self.approximate()


class FoCaCalibrator(CalibratorBase):
  """Calibrator that forecasts tensors with a BDF2 predictor + Heun corrector — drop-in alternative
  to `TaylorSeerCalibrator` and `DMDCalibrator`."""

  def __init__(self, **kwargs):
    """Create a calibrator whose states are keyed by logical tensor names.

    FoCA has no hyper-parameters — the step intervals are derived automatically from the step
    counters.  Any extra keyword arguments are silently accepted for forward compatibility.

    :param kwargs: Ignored; accepted for config-to-kwargs compatibility.
    """

    self.states: Dict[str, FoCaState] = {}
    self.reset_cache()

  def reset_cache(self):
    """Reset every tracked `FoCaState` without dropping the key mapping."""

    if self.states:
      for state in self.states.values():
        state.reset()

  def maybe_init_state(self, name: str = "default"):
    """Lazily create one FoCa state for a named tensor stream.

    :param name: Logical tensor-stream name.
    """

    if name not in self.states:
      self.states[name] = FoCaState()

  def mark_step_begin(self, *args, **kwargs):
    """Advance every tracked state's step counter.

    :param args: Additional positional arguments forwarded to the underlying implementation.
    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    """

    if self.states:
      for state in self.states.values():
        state.mark_step_begin()

  def approximate(self, name: str = "default") -> torch.Tensor:
    """Forecast the next tensor for one named stream.

    :param name: Logical tensor-stream name.
    :returns: The forecast tensor for the named stream.
    """

    assert name in self.states, f"State '{name}' not found."
    state = self.states[name]
    return state.approximate()

  def update(self, Y: torch.Tensor, name: str = "default"):
    """Feed a fully computed tensor into one named FoCa state.

    :param Y: Fully computed tensor for the named stream.
    :param name: Logical tensor-stream name.
    """

    self.maybe_init_state(name)
    state = self.states[name]
    state.update(Y)

  def step(self, Y: torch.Tensor, name: str = "default") -> torch.Tensor:
    """Advance one named stream and return either computed or forecast output.

    :param Y: Fully computed tensor for the named stream when computation is required.
    :param name: Logical tensor-stream name.
    :returns: The exact tensor or FoCA forecast for the named stream.
    """

    self.maybe_init_state(name)
    state = self.states[name]
    return state.step(Y)

  def __repr__(self):
    return "FoCaCalibrator"
