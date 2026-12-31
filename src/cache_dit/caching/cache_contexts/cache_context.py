# The cache context codebase is adapted from FBCache. Over time its codebase
# diverged a lot, and context API is no longer compatible with FBCache.
import dataclasses
import logging
import math
from collections import defaultdict
from typing import Any, DefaultDict, Dict, List, Optional, Union, Tuple

import torch

from .cache_config import (
  BasicCacheConfig,
  ExtraCacheConfig,
  DBCacheConfig,
)
from .calibrators import (
  Calibrator,
  CalibratorBase,
  CalibratorConfig,
)
from ...logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass
class CachedContext:
  """Runtime state container for one cache-enabled inference context.

  A `CachedContext` owns the mutable buffers, per-step counters, cached-step history,
  residual-diff statistics, and optional calibrators used while one pipeline or transformer
  executes under DBCache.
  """

  name: str = "default"
  # Buffer for storing the residuals and other tensors
  buffers: Dict[str, Any] = dataclasses.field(default_factory=dict)
  # Basic Dual Block Cache Config
  cache_config: Union[
    BasicCacheConfig,
    DBCacheConfig,
  ] = dataclasses.field(default_factory=BasicCacheConfig, )
  # NOTE: Users should never use these extra configurations.
  extra_cache_config: ExtraCacheConfig = dataclasses.field(default_factory=ExtraCacheConfig, )
  # Calibrator config for Dual Block Cache: TaylorSeer, FoCa, etc.
  calibrator_config: Optional[CalibratorConfig] = None

  # Calibrators for both CFG and non-CFG
  calibrator: Optional[CalibratorBase] = None
  encoder_calibrator: Optional[CalibratorBase] = None
  cfg_calibrator: Optional[CalibratorBase] = None
  cfg_encoder_calibrator: Optional[CalibratorBase] = None

  # Record the steps that have been cached, both cached and non-cache
  executed_steps: int = 0  # cache + non-cache steps pippeline
  # steps for transformer, for CFG, transformer_executed_steps will
  # be double of executed_steps.
  transformer_executed_steps: int = 0
  # Accumulated excuted steps, this value will large than executed_steps
  # if force_refresh_step_hint is set.
  accumulated_executed_steps: int = 0
  accumulated_transformer_executed_steps: int = 0

  # CFG & non-CFG cached steps
  cached_steps: List[int] = dataclasses.field(default_factory=list)
  residual_diffs: DefaultDict[str, float | list] = dataclasses.field(
    default_factory=lambda: defaultdict(float), )
  accumulated_residual_diff: float = 0.0
  continuous_cached_steps: int = 0
  accumulated_cached_steps: int = 0
  cfg_cached_steps: List[int] = dataclasses.field(default_factory=list)
  cfg_residual_diffs: DefaultDict[str, float | list] = dataclasses.field(
    default_factory=lambda: defaultdict(float), )
  cfg_accumulated_residual_diff: float = 0.0
  cfg_continuous_cached_steps: int = 0
  cfg_accumulated_cached_steps: int = 0

  def __post_init__(self):
    if logger.isEnabledFor(logging.DEBUG):
      logger.info(f"Created CachedContext: {self.name}")
    # Some checks for settings
    self.cache_config._resolve_steps_computation_mask()
    self.cache_config._validate_steps_computation_mask_policy()
    if self.cache_config.enable_separate_cfg:
      if self.cache_config.cfg_diff_compute_separate:
        assert self.cache_config.cfg_compute_first is False, (
          "cfg_compute_first must set as False if "
          "cfg_diff_compute_separate is enabled.")

    if self.calibrator_config is not None:
      if self.calibrator_config.enable_calibrator:
        self.calibrator = Calibrator(self.calibrator_config)
        if self.cache_config.enable_separate_cfg:
          self.cfg_calibrator = Calibrator(self.calibrator_config)

      if self.calibrator_config.enable_encoder_calibrator:
        self.encoder_calibrator = Calibrator(self.calibrator_config)
        if self.cache_config.enable_separate_cfg:
          self.cfg_encoder_calibrator = Calibrator(self.calibrator_config)

    # Whether a full compute step already stored this branch's Bn value. Kept per CFG branch,
    # and as plain attributes rather than dataclass fields, so the config surface is unchanged.
    self._bn_value_stored = False
    self._bn_value_stored_cfg = False

  def enable_calibrator(self):
    if self.calibrator_config is not None:
      return self.calibrator_config.enable_calibrator
    return False

  def enable_encoder_calibrator(self):
    if self.calibrator_config is not None:
      return self.calibrator_config.enable_encoder_calibrator
    return False

  def calibrator_cache_type(self):
    if self.calibrator_config is not None:
      return self.calibrator_config.calibrator_cache_type
    return "residual"

  def has_calibrators(self) -> bool:
    if self.calibrator_config is not None:
      return (self.calibrator_config.enable_calibrator
              or self.calibrator_config.enable_encoder_calibrator)
    return False

  def get_residual_diff_threshold(self):
    """Return the active residual threshold after extra overrides are applied.

    :returns: The resolved residual diff threshold.
    """

    residual_diff_threshold = self.cache_config.residual_diff_threshold
    if self.extra_cache_config.l1_hidden_states_diff_threshold is not None:
      # Use the L1 hidden states diff threshold if set
      residual_diff_threshold = self.extra_cache_config.l1_hidden_states_diff_threshold
    if isinstance(residual_diff_threshold, torch.Tensor):
      residual_diff_threshold = residual_diff_threshold.item()
    return residual_diff_threshold

  def get_buffer(self, name):
    return self.buffers.get(name)

  def set_buffer(self, name, buffer):
    self.buffers[name] = buffer

  def remove_buffer(self, name):
    if name in self.buffers:
      del self.buffers[name]

  def clear_buffers(self):
    self.buffers.clear()
    # Without the buffers there is nothing left to reuse, so the static step mask has to see
    # the flags go with them.
    self._bn_value_stored = False
    self._bn_value_stored_cfg = False

  def mark_Bn_value_stored(self):
    """Record that a full compute step stored a reusable Bn value for the current branch."""

    if self.is_separate_cfg_step():
      self._bn_value_stored_cfg = True
    else:
      self._bn_value_stored = True

  def has_stored_Bn_value(self) -> bool:
    """Return whether the current CFG branch stored a reusable Bn value in this inference.

    A static step computation mask may only reuse a Bn value that a full compute step of the same
    branch already wrote, e.g. not when `mask[0] == 0` truncates warmup to nothing. The answer is
    per context and CFG branch: every block group owns a context of its own.

    :returns: Whether the current branch has a stored Bn value.
    """

    if self.is_separate_cfg_step():
      return self._bn_value_stored_cfg
    return self._bn_value_stored

  def mark_step_begin(self):
    """Advance step counters and reset per-inference state when needed."""

    # Always increase transformer executed steps
    # incr     step: prev 0 -> 1; prev 1 -> 2
    # current  step: incr step - 1
    self.transformer_executed_steps += 1
    self.accumulated_transformer_executed_steps += 1
    if not self.cache_config.enable_separate_cfg:
      self.executed_steps += 1
      self.accumulated_executed_steps += 1
    else:
      # 0,1 -> 0 + 1, 2,3 -> 1 + 1, ...
      if not self.cache_config.cfg_compute_first:
        if not self.is_separate_cfg_step():
          # transformer step: 0,2,4,...
          self.executed_steps += 1
          self.accumulated_executed_steps += 1
      else:
        if self.is_separate_cfg_step():
          # transformer step: 1,3,5,...
          self.executed_steps += 1
          self.accumulated_executed_steps += 1

    # Reset the cached steps and residual diffs at the beginning
    # of each inference.
    if self.get_current_transformer_step() == 0:
      self.cached_steps.clear()
      self.residual_diffs.clear()
      self.cfg_cached_steps.clear()
      self.cfg_residual_diffs.clear()
      self._bn_value_stored = False
      self._bn_value_stored_cfg = False
      # Reset the calibrators cache at the beginning of each inference.
      # reset_cache will set the current step to -1 for calibrator,
      if self.has_calibrators():
        calibrator, encoder_calibrator = self.get_calibrators()
        if calibrator is not None:
          calibrator.reset_cache()
        if encoder_calibrator is not None:
          encoder_calibrator.reset_cache()
        cfg_calibrator, cfg_encoder_calibrator = self.get_cfg_calibrators()
        if cfg_calibrator is not None:
          cfg_calibrator.reset_cache()
        if cfg_encoder_calibrator is not None:
          cfg_encoder_calibrator.reset_cache()

    # A compute step breaks the cache streak
    previous_step = self.get_current_step() - 1
    if not self.is_separate_cfg_step():
      if not self.cached_steps or self.cached_steps[-1] != previous_step:
        self.continuous_cached_steps = 0
    else:
      if not self.cfg_cached_steps or self.cfg_cached_steps[-1] != previous_step:
        self.cfg_continuous_cached_steps = 0

    # mark_step_begin of calibrator must be called after the cache is reset.
    if self.has_calibrators():
      if self.cache_config.enable_separate_cfg:
        # Assume non-CFG steps: 0, 2, 4, 6, ...
        if not self.is_separate_cfg_step():
          calibrator, encoder_calibrator = self.get_calibrators()
          if calibrator is not None:
            calibrator.mark_step_begin()
          if encoder_calibrator is not None:
            encoder_calibrator.mark_step_begin()
        else:
          cfg_calibrator, cfg_encoder_calibrator = self.get_cfg_calibrators()
          if cfg_calibrator is not None:
            cfg_calibrator.mark_step_begin()
          if cfg_encoder_calibrator is not None:
            cfg_encoder_calibrator.mark_step_begin()
      else:
        calibrator, encoder_calibrator = self.get_calibrators()
        if calibrator is not None:
          calibrator.mark_step_begin()
        if encoder_calibrator is not None:
          encoder_calibrator.mark_step_begin()

  def get_calibrators(self) -> Tuple[CalibratorBase, CalibratorBase]:
    return self.calibrator, self.encoder_calibrator

  def get_cfg_calibrators(self) -> Tuple[CalibratorBase, CalibratorBase]:
    return self.cfg_calibrator, self.cfg_encoder_calibrator

  def add_residual_diff(self, diff: float | torch.Tensor):
    if isinstance(diff, torch.Tensor):
      diff = diff.item()
    if not math.isfinite(diff):
      # A non-finite diff has no meaning for the accumulated threshold, so it neither
      # enters the per-step statistics nor the accumulation.
      return
    # step: executed_steps - 1, not transformer_steps - 1
    step = str(self.get_current_step())
    # Only add the diff if it is not already recorded for this step
    if not self.is_separate_cfg_step():
      if step not in self.residual_diffs:
        self.residual_diffs[step] = diff
        if diff > 0.0:
          self.accumulated_residual_diff += diff
    else:
      if step not in self.cfg_residual_diffs:
        self.cfg_residual_diffs[step] = diff
        if diff > 0.0:
          self.cfg_accumulated_residual_diff += diff

  def get_residual_diffs(self):
    return self.residual_diffs.copy()

  def get_cfg_residual_diffs(self):
    return self.cfg_residual_diffs.copy()

  def get_accumulated_residual_diff(self):
    return self.accumulated_residual_diff

  def get_cfg_accumulated_residual_diff(self):
    return self.cfg_accumulated_residual_diff

  def add_cached_step(self):
    curr_cached_step = self.get_current_step()
    if not self.is_separate_cfg_step():
      self.continuous_cached_steps += 1

      self.cached_steps.append(curr_cached_step)
      self.accumulated_cached_steps += 1
    else:
      self.cfg_continuous_cached_steps += 1

      self.cfg_cached_steps.append(curr_cached_step)
      self.cfg_accumulated_cached_steps += 1

  def get_cached_steps(self):
    return self.cached_steps.copy()

  def get_cfg_cached_steps(self):
    return self.cfg_cached_steps.copy()

  def get_accumulated_cached_steps(self):
    return self.accumulated_cached_steps

  def get_cfg_accumulated_cached_steps(self):
    return self.cfg_accumulated_cached_steps

  def get_current_step(self):
    return self.executed_steps - 1

  def get_current_transformer_step(self):
    return self.transformer_executed_steps - 1

  def get_accumulated_executed_steps(self):
    return self.accumulated_executed_steps

  def get_accumulated_transformer_executed_steps(self):
    return self.accumulated_transformer_executed_steps

  def get_force_refresh_step_hint(self) -> Optional[int]:
    return self.cache_config.force_refresh_step_hint

  def is_separate_cfg_step(self):
    """Return whether the current transformer call belongs to the CFG branch.

    :returns: Whether the requested condition is satisfied.
    """

    if not self.cache_config.enable_separate_cfg:
      return False
    if self.cache_config.cfg_compute_first:
      # CFG steps: 0, 2, 4, 6, ...
      return self.get_current_transformer_step() % 2 == 0
    # CFG steps: 1, 3, 5, 7, ...
    return self.get_current_transformer_step() % 2 != 0

  @property
  def warmup_steps(self) -> List[int]:
    # Truncate the warmup steps if steps_compute_mask is provided
    if self.cache_config.steps_computation_mask is not None:
      first_continuous_compute_steps = 0  # first continuous compute steps
      for m in self.cache_config.steps_computation_mask:
        if m == 1:
          first_continuous_compute_steps += 1
        else:
          break
      max_warmup = min(
        self.cache_config.max_warmup_steps,
        first_continuous_compute_steps,
      )
      return list(range(
        0,
        max_warmup,
        self.cache_config.warmup_interval,
      ))

    return list(range(
      0,
      self.cache_config.max_warmup_steps,
      self.cache_config.warmup_interval,
    ))

  def is_in_warmup(self):
    return self.get_current_step() in self.warmup_steps

  def is_in_full_compute_steps(self):
    if self.cache_config.steps_computation_mask is None:
      return False
    current_step = self.get_current_step()
    if current_step < len(self.cache_config.steps_computation_mask):
      return self.cache_config.steps_computation_mask[current_step] == 1
    return False

  def is_step_covered_by_mask(self) -> bool:
    """Return whether the step computation mask addresses the current executed step.

    :returns: Whether `steps_computation_mask` has an entry for the current step index.
    """

    if self.cache_config.steps_computation_mask is None:
      return False
    return self.get_current_step() < len(self.cache_config.steps_computation_mask)

  def get_steps_computation_policy(self):
    # If enabled steps_computation_mask w/ static cache, maybe use at the very
    # beginning of cache blocks forward. TODO: maybe support NO-Fn blocks compute
    # first for static cache.
    return self.cache_config.steps_computation_policy
