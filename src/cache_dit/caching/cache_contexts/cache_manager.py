import copy
import logging
import contextlib
import weakref
from typing import Dict, Optional, Tuple, Union, List

import torch
import torch.distributed as dist

from .calibrators import CalibratorBase
from .cache_context import CachedContext
from .seacache_uitls import (
  build_seacache_indicator,
  resolve_seacache_ab,
  restore_seacache_geometry,
)
from .softcache_utils import (
  softcache_decide,
  softcache_rel_l1,
  softcache_rewrite_tail,
  softcache_step_index,
)
from ...logger import init_logger

logger = init_logger(__name__)

# Marks a scheduler that exposes no `step_index` at all, as a bare sigmas holder does.
_NO_STEP_INDEX = object()


class ContextNotExistError(Exception):
  pass


class CachedContextManager:
  """Manage creation, refresh, and lookup of `CachedContext` instances."""

  def __init__(self, name: str = None, persistent_context: bool = False):
    self.name = name
    self._current_context: CachedContext = None
    self._cached_context_manager: Dict[str, CachedContext] = {}
    # Whether to create new context automatically when setting
    # a non-exist context name. Persistent context is useful when
    # the pipeline class is not provided and users want to use
    # cache-dit in a transformer-only way.
    self._persistent_context = persistent_context
    self._current_step_refreshed: bool = False
    self._seacache_scheduler = None
    self._seacache_parallelism_config = None
    self._seacache_transformers = []
    self._residual_motion_scheduler = None
    self._softcache_pipe = None
    self._softcache_probe_module = None
    self._softcache_probe_forward = None
    self._softcache_probe_installed = None
    self._softcache_warned_no_probe = False
    self._softcache_warned_unconditioned_probe = False
    self._warned_step_mask_past_end = False
    self._warned_static_mask_cold_start = False
    self.reset_softcache()

  def configure_seacache(self, scheduler=None, parallelism_config=None, transformers=()):
    """Bind generic runtime providers used only when SeaCache is explicitly enabled."""

    self._seacache_scheduler = scheduler
    self._seacache_parallelism_config = parallelism_config
    self._seacache_transformers = [weakref.ref(transformer) for transformer in transformers]

  def configure_residual_motion(self, scheduler):
    """Bind the scheduler whose flow-matching sigmas sigma-aware calibrators (Residual Motion)
    extrapolate in.

    Used only when such a calibrator is explicitly enabled.
    """

    self._residual_motion_scheduler = scheduler

  def calibrator_sigma(self) -> float:
    """Sigma of the step about to run, read at the scheduler's own step index."""

    scheduler = self._residual_motion_scheduler
    if self.is_softcache_enabled():
      # After a jump the executed-step count no longer tracks the scheduler: read the step's sigma
      # from SoftCache's float64 schedule at the scheduler's own index.
      return self.softcache_sigma(scheduler, softcache_step_index(scheduler))
    # The scheduler's index is the schedule position; the executed-step counter is not: a true-CFG
    # pipeline runs two transformer calls per step. Only count forwards when the scheduler exposes
    # no index at all (transformer-only caching over a bare sigmas holder).
    index = getattr(scheduler, "step_index", _NO_STEP_INDEX)
    if index is _NO_STEP_INDEX:
      index = self.get_accumulated_executed_steps() - 1
    elif index is None:  # diffusers: no `step()` has run yet in this request
      index = getattr(scheduler, "begin_index", None)
      index = 0 if index is None else index
    index = int(index)
    sigmas = getattr(scheduler, "sigmas", None)
    if sigmas is None or not 0 <= index < len(sigmas):
      raise ValueError(f"Residual Motion requires scheduler.sigmas covering step {index}.")
    return float(sigmas[index])

  def _get_seacache_parallelism_config(self):
    """Resolve CP/TP metadata lazily because cache enablement precedes parallel dispatch."""

    for transformer_ref in self._seacache_transformers:
      transformer = transformer_ref()
      if transformer is None:
        continue
      parallel_config = getattr(transformer, "_parallelism_config", None)
      if getattr(parallel_config, "tp_sequence_parallel", False):
        return parallel_config
      cp_config = getattr(transformer, "_cp_config", None)
      config = cp_config if cp_config is not None else parallel_config
      if config is not None:
        return config
    return self._seacache_parallelism_config

  def _get_seacache_tp_group(self):
    """Resolve the TP process group attached by zero-DTensor TP, if present."""

    for transformer_ref in self._seacache_transformers:
      runtime = getattr(transformer_ref(), "_cache_dit_tp_runtime", None)
      tp_group = getattr(runtime, "tp_group", None)
      if tp_group is not None:
        return tp_group
    tp_mesh = getattr(self._seacache_parallelism_config, "_tp_mesh", None)
    return tp_mesh.get_group() if tp_mesh is not None else None

  def _get_softcache_reduce_groups(
    self,
    parallelism_config,
    tp_group,
  ) -> Tuple[dist.ProcessGroup, ...]:
    """Resolve explicit CP/TP process groups for SoftCache reduction without touching WORLD."""

    if not dist.is_initialized():
      return ()
    flat_mesh = getattr(parallelism_config, "_flat_mesh", None)
    if flat_mesh is not None:
      group = flat_mesh.get_group()
      return (group, ) if dist.get_world_size(group) > 1 else ()
    cp_source = next(
      (src for src in (
        getattr(parallelism_config, "_flat_cp_mesh", None),
        getattr(parallelism_config, "_flattened_mesh", None),
        *(getattr(getattr(ref(), "_cp_config", None), "_flattened_mesh", None)
          for ref in self._seacache_transformers),
      ) if src is not None),
      None,
    )
    tp_source = next(
      (src for src in (
        tp_group,
        getattr(parallelism_config, "_flat_tp_mesh", None),
        getattr(parallelism_config, "_tp_mesh", None),
      ) if src is not None),
      None,
    )
    groups: List[dist.ProcessGroup] = []
    for src in (tp_source, cp_source):
      if src is None:
        continue
      group = src.get_group() if hasattr(src, "get_group") else src
      if group not in groups and dist.get_world_size(group) > 1:
        groups.append(group)
    return tuple(groups)

  def configure_softcache(self, pipe, probe_module: Optional[torch.nn.Module] = None):
    """Bind the pipeline whose live `scheduler` SoftCache reads sigmas from and regrids, and wrap
    the module whose first output is SoftCache's probe (the first block's modulated input)."""

    self._softcache_pipe = weakref.ref(pipe)
    self._remove_softcache_probe()
    if probe_module is not None:
      self._softcache_probe_module = probe_module
      self._softcache_probe_forward = probe_module.forward
      probe_module.forward = self._softcache_probe_wrapper
      self._softcache_probe_installed = probe_module.forward

  def _remove_softcache_probe(self):
    module = self._softcache_probe_module
    installed = self._softcache_probe_installed
    if module is not None and installed is not None and module.forward is installed:
      # Only unwrap our own probe: another library installed afterwards (diffusers' offload hooks
      # rewrite `forward` too) must keep its chain.
      module.forward = self._softcache_probe_forward
    self._softcache_probe_module = None
    self._softcache_probe_forward = None
    self._softcache_probe_installed = None

  @torch.compiler.disable
  def _softcache_probe_wrapper(self, *args, **kwargs):
    """Record the probe, then run the wrapped module.

    A forward hook would be cheaper, but `torch.compile` calls a submodule's `forward` directly
    instead of its `__call__`, so a hook on it fires only while tracing, never at runtime. Wrapping
    `forward` behind `torch.compiler.disable` costs one graph break per step and keeps the probe
    working in eager too.
    """

    output = self._softcache_probe_forward(*args, **kwargs)
    if not isinstance(output, (tuple, list)):
      # FLUX-style modulation returns (modulated input, gates, shifts, ...); a plain normalization
      # returns the tensor alone and loses the timestep conditioning the tau budget is tuned on.
      if not self._softcache_warned_unconditioned_probe:
        self._softcache_warned_unconditioned_probe = True
        logger.warning(
          "SoftCache's probe module returned a bare tensor instead of a modulated tuple, so the "
          "probe is not timestep-conditioned and the paper's `softcache_tau` values do not "
          "transfer. Use a first block whose `norm1` applies the timestep embedding (FLUX-style).")
    first = output[0] if isinstance(output, (tuple, list)) else output
    self._softcache_probe = first.detach()
    return output

  def reset_softcache(self):
    """Clear per-request SoftCache state; called at the start of every pipeline call."""

    self._softcache_jumped_step: Optional[int] = None
    self._softcache_sigmas: Optional[List[float]] = None  # float64 schedule after the last jump
    self._softcache_last_outputs = None
    self._softcache_probe: Optional[torch.Tensor] = None  # this step's modulated input, unfiltered
    self._softcache_prev: Optional[torch.Tensor] = None  # previous step's probe
    self._softcache_observed_step: Optional[int] = None  # last sampler step measured
    self._softcache_accumulated = 0.0  # SeaCache change accumulated since the last full compute
    self._softcache_decision: Optional[Tuple[str, Optional[float]]] = None
    self.softcache_stats = {"jumps": 0, "skipped_steps": 0, "padded_calls": 0}

  def reset_softcache_outputs(self):
    """Drop the per-step tensors once the request finishes, so an idle pipeline holds none."""

    self._softcache_last_outputs = None
    self._softcache_probe = None
    self._softcache_prev = None

  def softcache_record_outputs(self, outputs):
    """Keep the latest transformer output so dt=0 padded steps can return it uncomputed."""

    if self._softcache_pipe is not None:
      self._softcache_last_outputs = outputs

  def softcache_last_outputs(self):
    if self._softcache_last_outputs is None:
      raise RuntimeError("SoftCache padded step reached before any transformer output.")
    return self._softcache_last_outputs

  def get_softcache_scheduler(self):
    """Return the running pipeline's scheduler, or `None` when SoftCache sigmas are unbound."""

    pipe = self._softcache_pipe() if self._softcache_pipe is not None else None
    return getattr(pipe, "scheduler", None)

  def softcache_sigma(self, scheduler, index: int) -> float:
    """Sigma of step `index`, from the float64 schedule once a jump has rewritten it."""

    if self._softcache_sigmas is not None and index < len(self._softcache_sigmas):
      return self._softcache_sigmas[index]
    return float(scheduler.sigmas[index])

  def is_softcache_enabled(self) -> bool:
    """Return whether the current DBCache context enabled SoftCache jumps."""

    cached_context = self.get_context()
    return bool(cached_context is not None and cached_context.cache_config.enable_softcache)

  @torch.compiler.disable
  def softcache_is_padded_step(self) -> bool:
    """Whether the scheduler step about to run is dt=0 padding left by an earlier jump."""

    if self._softcache_pipe is None:
      return False
    scheduler = self.get_softcache_scheduler()
    if scheduler is None or getattr(scheduler, "sigmas", None) is None:
      return False
    index = softcache_step_index(scheduler)
    return 0 < index < len(scheduler.sigmas) and float(scheduler.sigmas[index]) <= 0.0

  def _softcache_observe(self):
    """Once per real step, before the cache decision: filter this step's probe, accumulate its
    change since the previous step and decide fresh / cache / jump exactly as the reference loop
    does."""

    scheduler = self.get_softcache_scheduler()
    index = softcache_step_index(scheduler)
    if index == self._softcache_observed_step:
      # A second transformer call in the same sampler step (true CFG) measured the same schedule
      # point: one measurement per step, as in the reference loop.
      return
    self._softcache_observed_step = index
    probe, self._softcache_probe = self._softcache_probe, None
    if probe is None:  # the probe module did not run this step: compute in full
      if not self._softcache_warned_no_probe:
        self._softcache_warned_no_probe = True
        logger.warning(
          "SoftCache got no probe from the first block's `norm1`, so every step is computed in "
          "full. Enabling the cache on a transformer that `torch.compile` already traced leaves "
          "the probe out of the compiled graph; call `enable_cache` before compiling, or "
          "`torch._dynamo.reset()` after enabling it.")
      self._softcache_decision = ("fresh", None)
      return
    sigma = self.softcache_sigma(scheduler, index)
    config = self.get_context().cache_config
    parallelism_config = self._get_seacache_parallelism_config()
    tp_group = self._get_seacache_tp_group()
    if index == 0 or self._softcache_prev is None:
      # At sigma = 1 the filter output is ~0, so the next step compares against the raw input.
      raw = 0.0
      prev = restore_seacache_geometry(
        probe,
        feature_shape=config.seacache_feature_shape,
        parallelism_config=parallelism_config,
        tp_group=tp_group,
      )
    else:
      # Same clamp SeaCache applies to flow sigmas, so a schedule that repeats an endpoint sigma
      # cannot push a zero coefficient into the filter.
      signal_sigma = min(1.0 - 1e-6, max(1e-6, sigma))
      prev = build_seacache_indicator(
        probe,
        1.0 - signal_sigma,
        signal_sigma,
        feature_shape=config.seacache_feature_shape,
        power_exp=config.seacache_power_exp,
        parallelism_config=parallelism_config,
        tp_group=tp_group,
      )
      reduce_groups = self._get_softcache_reduce_groups(parallelism_config, tp_group)
      raw = softcache_rel_l1(prev, self._softcache_prev, group=reduce_groups or None)
    self._softcache_prev = prev
    self._softcache_accumulated += raw
    self._softcache_decision = softcache_decide(
      index,
      sigma,
      raw,
      self._softcache_accumulated,
      tau=config.softcache_tau,
      jf_max=config.softcache_jf_max,
      sigma_hi=config.softcache_sigma_hi,
      raw_rel_l1_max=config.softcache_raw_rel_l1_max,
    )

  def _softcache_can_cache(self) -> bool:
    """Apply this step's SoftCache decision; a jump rewrites the rest of the schedule."""

    action, jf = self._softcache_decision or ("fresh", None)
    if action == "fresh":
      return False
    if action == "jump":
      scheduler = self.get_softcache_scheduler()
      index = softcache_step_index(scheduler)
      if self._softcache_jumped_step != index:  # one jump per sampler step
        self._softcache_jumped_step = index
        removed, self._softcache_sigmas = softcache_rewrite_tail(scheduler, index, jf,
                                                                 self._softcache_sigmas)
        if removed:  # a jump on the last node removes no scheduled step
          self.softcache_stats["jumps"] += 1
          self.softcache_stats["skipped_steps"] += removed
    return True

  def is_seacache_enabled(self) -> bool:
    """Return whether the current DBCache context selected the SEA probe metric."""

    cached_context = self.get_context()
    return bool(cached_context is not None and cached_context.cache_config.enable_seacache)

  def _seacache_current_key(self, prefix: str) -> str:
    branch = "cfg" if self.is_separate_cfg_step() else "default"
    return f"__seacache_current_{prefix}_{branch}"

  def _seacache_anchor_key(self, prefix: str) -> str:
    branch = "cfg" if self.is_separate_cfg_step() else "default"
    return f"__seacache_anchor_{prefix}_{branch}"

  def get_seacache_Fn_buffer(self, prefix: str = "Fn") -> torch.Tensor:
    """Read the filtered probe anchor separately from the raw Fn value buffer."""

    return self.get_buffer(self._seacache_anchor_key(prefix))

  def _seacache_step_index(self) -> int:
    """Zero-based step index for SeaCache AB lookup, preferring the scheduler's own position.

    The accumulated executed-step counter is not a schedule position: it is not reset at the
    request boundary for persistent contexts, and a late context refresh can leave the first pass
    of the next request pointing one step past the schedule. Diffusers schedulers expose the
    schedule position directly (the pipeline must drive `scheduler.step()`); only a bare sigmas
    holder falls back to the counter, which is meant for single-request or explicit-schedule use.

    :returns: The zero-based step index to read from the AB schedule.
    :raises ValueError: When the scheduler exposes a non-integer step index.
    """

    scheduler = self._seacache_scheduler
    index = getattr(scheduler, "step_index", _NO_STEP_INDEX)
    if index is _NO_STEP_INDEX:
      index = self.get_accumulated_executed_steps() - 1
    elif index is None:  # diffusers: no `step()` has run yet in this request
      index = getattr(scheduler, "begin_index", None)
      index = 0 if index is None else index
    if (isinstance(index, torch.Tensor) and index.numel() == 1 and not index.is_floating_point()
        and index.dtype is not torch.bool):
      return int(index.item())
    if isinstance(index, bool) or not isinstance(index, int):
      raise ValueError(f"SeaCache scheduler step index must be an integer, got {index!r}.")
    return index

  def _build_seacache_indicator(self, tensor: torch.Tensor) -> torch.Tensor:
    """Filter one tensor with its own AB coefficients and existing CP/TP layout."""

    config = self.get_context().cache_config
    index = self._seacache_step_index()
    a, b = resolve_seacache_ab(
      scheduler=self._seacache_scheduler,
      index=index,
      mode=config.seacache_mode,
      ab_schedule=config.seacache_ab_schedule,
    )
    return build_seacache_indicator(
      tensor,
      a,
      b,
      feature_shape=config.seacache_feature_shape,
      power_exp=config.seacache_power_exp,
      parallelism_config=self._get_seacache_parallelism_config(),
      tp_group=self._get_seacache_tp_group(),
    )

  @property
  def persistent_context(self) -> bool:
    return self._persistent_context

  @property
  def current_context(self) -> CachedContext:
    return self._current_context

  @property
  @torch.compiler.disable
  def current_step_refreshed(self) -> bool:
    return self._current_step_refreshed

  @torch.compiler.disable
  def is_pre_refreshed(self) -> bool:
    _context = self._current_context
    if _context is None:
      return False

    num_inference_steps = _context.cache_config.num_inference_steps
    if num_inference_steps is not None:
      current_step = _context.get_current_step()  # e.g, 0~49,50~99,...
      return current_step == num_inference_steps - 1
    # If num_inference_steps is None, always return True, thus will make
    # `apply_stats_hooks` called after each forward when persistent_context is True.
    # Otherwise, we will lost the accurate cached stats after each request.
    return True

  @torch.compiler.disable
  def new_context(self, *args, **kwargs) -> CachedContext:
    """Create and register a new cache context with remembered init args.

    :param args: Additional positional arguments forwarded to the underlying implementation.
    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: The newly created `CachedContext`.
    """

    _context = CachedContext(*args, **kwargs)
    # NOTE: Patch args and kwargs for implicit refresh.
    _context._init_args = args  # maybe empty tuple: ()
    _context._init_kwargs = kwargs  # maybe empty dict: {}
    self._cached_context_manager[_context.name] = _context
    return _context

  @torch.compiler.disable
  def maybe_refresh(
    self,
    cached_context: Optional[CachedContext | str] = None,
  ) -> Tuple[bool, str]:  # bool, reason
    """Decide whether the current context should be recreated before reuse.

    :param cached_context: Optional context instance or context name to inspect.
    :returns: A tuple `(should_refresh, reason)` describing whether recreation is required.
    """

    if cached_context is None:
      _context = self._current_context
      assert _context is not None, "Current context is not set!"
    elif isinstance(cached_context, CachedContext):
      _context = cached_context
    else:
      if cached_context not in self._cached_context_manager:
        raise ContextNotExistError("Context not exist!")
      _context = self._cached_context_manager[cached_context]

    if getattr(_context, "_cache_dit_v2_refresh", False):
      # KV/mode transitions are assumed to happen at request boundaries and intentionally
      # take precedence over the CFG pair-start gate below.
      return True, "v2_mode_transition"

    num_inference_steps = _context.cache_config.num_inference_steps
    if num_inference_steps is not None and num_inference_steps > 0:
      # `set_context` runs pre-pass, before `mark_step_begin`, so `executed_steps` counts
      # completed denoising steps. Refresh before the first step of the next request rather
      # than one step into it. Under separate CFG each pair advances `executed_steps` once
      # (on odd `transformer_executed_steps` after `mark_step_begin`), so only refresh at a
      # pair boundary (`transformer_executed_steps` even) to never split a cond/uncond pair.
      pair_start = (not _context.cache_config.enable_separate_cfg
                    or _context.transformer_executed_steps % 2 == 0)
      if ((0 < num_inference_steps <= _context.executed_steps) and pair_start):
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug(f"Refreshing cache context '{_context.name}' "
                       f"as executed steps: {_context.executed_steps} >= "
                       f"num_inference_steps: {num_inference_steps}.")
        return True, "num_inference_steps"

    force_refresh_step_hint = _context.get_force_refresh_step_hint()
    if force_refresh_step_hint is not None and force_refresh_step_hint > 0:
      # `hint` is in transformer-call units (`cts + 1` in chunk hooks). Non-separate CFG keeps
      # `cts == hint - 1` (equivalent to `tes == hint`); separate CFG fires at the first pair
      # boundary (`tes` even) with `tes >= hint`, so chunk-boundary hints fire on the very next
      # pair start without splitting a cond/uncond pair.
      if _context.cache_config.enable_separate_cfg:
        hit_hint = (_context.transformer_executed_steps % 2 == 0
                    and _context.transformer_executed_steps >= force_refresh_step_hint)
        step_label = _context.transformer_executed_steps
      else:
        step_label = _context.get_current_transformer_step()
        hit_hint = step_label == force_refresh_step_hint - 1
      if hit_hint:
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug(f"Force refreshing cache context '{_context.name}' "
                       f"at step: {step_label} as force_refresh_step_hint "
                       f"is set to {force_refresh_step_hint}.")
        return True, "force_refresh_step_hint"

    return False, ""

  @torch.compiler.disable
  def activate_context(self, cached_context: CachedContext | str) -> CachedContext:
    """Activate an existing context without running pass-boundary refresh policies.

    :param cached_context: Existing context instance or logical context name.
    :returns: The activated current context.
    """
    if isinstance(cached_context, CachedContext):
      self._current_context = cached_context
    else:
      self._current_context = self.get_context(cached_context)
    return self._current_context

  @torch.compiler.disable
  def set_context(
    self,
    cached_context: CachedContext | str,
    *args,
    **kwargs,
  ) -> CachedContext:
    """Activate an existing context or create one on demand when allowed.

    :param cached_context: Existing context instance or logical context name.
    :param args: Additional positional arguments forwarded to the underlying implementation.
    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: The activated current context.
    """

    if isinstance(cached_context, CachedContext):
      # Re-resolve by name when registered so a caller holding an older instance (e.g. a v1
      # `CachedBlocks` wrapper's stored `self.cache_context`) follows context replacement
      # instead of resurrecting a detached object and re-triggering refresh every pass.
      registered = self._cached_context_manager.get(cached_context.name)
      self._current_context = cached_context if registered is None else registered
    else:
      if cached_context not in self._cached_context_manager:
        if not self._persistent_context:
          raise ContextNotExistError("Context not exist and persistent_context is False. Please "
                                     "create new context first or set persistent_context=True.")
        else:
          # Create new context if not exist
          if any((bool(args), bool(kwargs))):
            kwargs["name"] = cached_context
            self._current_context = self.new_context(*args, **kwargs)
          else:
            raise ValueError("To create new context, please provide args and kwargs.")
      else:
        self._current_context = self._cached_context_manager[cached_context]

    should_refresh, reason = self.maybe_refresh(self._current_context)
    if should_refresh:
      if not any((bool(args), bool(kwargs))):
        assert hasattr(self._current_context, "_init_args")
        assert hasattr(self._current_context, "_init_kwargs")
        args = self._current_context._init_args
        kwargs = self._current_context._init_kwargs

      # Saved some global stats before refresh, which will be used for some special
      # refresh policies like `force_refresh_step_hint`.
      cached_steps = self._current_context.get_cached_steps()
      cfg_cached_steps = self._current_context.get_cfg_cached_steps()
      residual_diffs = self._current_context.get_residual_diffs()
      cfg_residual_diffs = self._current_context.get_cfg_residual_diffs()
      prev_accumulated_cached_steps = self._current_context.get_accumulated_cached_steps()
      prev_cfg_accumulated_cached_steps = (self._current_context.get_cfg_accumulated_cached_steps())
      prev_accumulated_executed_steps = self._current_context.get_accumulated_executed_steps()
      prev_accumulated_transformer_executed_steps = (
        self._current_context.get_accumulated_transformer_executed_steps())

      self._current_context = self.reset_context(self._current_context, *args, **kwargs)
      if reason in ("force_refresh_step_hint", "v2_mode_transition"):
        # For force_refresh_step_hint, we will keep the accumulated_cached_steps before refresh,
        # as the steps before refresh and after refresh are in the same inference context.
        self._current_context.accumulated_cached_steps = prev_accumulated_cached_steps
        self._current_context.cfg_accumulated_cached_steps = (prev_cfg_accumulated_cached_steps)
        self._current_context.cached_steps = copy.deepcopy(cached_steps)
        self._current_context.cfg_cached_steps = copy.deepcopy(cfg_cached_steps)
        self._current_context.residual_diffs = copy.deepcopy(residual_diffs)
        self._current_context.cfg_residual_diffs = copy.deepcopy(cfg_residual_diffs)
        self._current_context.accumulated_executed_steps = prev_accumulated_executed_steps
        self._current_context.accumulated_transformer_executed_steps = (
          prev_accumulated_transformer_executed_steps)
        # Set force_refresh_step_hint to None after refresh once. Use deepcopy to avoid
        # modifying original cache_config (may shared across different users' requests).
        self._current_context.cache_config = copy.deepcopy(self._current_context.cache_config)
        if (reason == "force_refresh_step_hint"
            and self._current_context.cache_config.force_refresh_step_policy == "once"):
          self._current_context.cache_config.force_refresh_step_hint = None

      self._current_step_refreshed = True
    else:
      self._current_step_refreshed = False

    return self._current_context

  def get_context(self, name: str = None) -> CachedContext:
    if name is not None:
      if name not in self._cached_context_manager:
        raise ContextNotExistError("Context not exist!")
      return self._cached_context_manager[name]
    return self._current_context

  def reset_context(
    self,
    cached_context: CachedContext | str,
    *args,
    **kwargs,
  ) -> CachedContext:
    """Recreate one named context while preserving its logical identity.

    :param cached_context: Existing context instance or logical context name.
    :param args: Additional positional arguments forwarded to the underlying implementation.
    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: The recreated context instance.
    """

    if isinstance(cached_context, CachedContext):
      old_context_name = cached_context.name
      if cached_context.name in self._cached_context_manager:
        cached_context.clear_buffers()
        del self._cached_context_manager[cached_context.name]
      # force use old_context name
      kwargs["name"] = old_context_name
      _context = self.new_context(*args, **kwargs)
    else:
      old_context_name = cached_context
      if cached_context in self._cached_context_manager:
        self._cached_context_manager[cached_context].clear_buffers()
        del self._cached_context_manager[cached_context]
      # force use old_context name
      kwargs["name"] = old_context_name
      _context = self.new_context(*args, **kwargs)
    return _context

  def remove_context(self, cached_context: CachedContext | str):
    if isinstance(cached_context, CachedContext):
      cached_context.clear_buffers()
      if cached_context.name in self._cached_context_manager:
        del self._cached_context_manager[cached_context.name]
    else:
      if cached_context in self._cached_context_manager:
        self._cached_context_manager[cached_context].clear_buffers()
        del self._cached_context_manager[cached_context]

  def clear_contexts(self):
    """Remove every cached context and release their stored buffers."""

    for context_name in list(self._cached_context_manager.keys()):
      self.remove_context(context_name)
    self._seacache_scheduler = None
    self._seacache_parallelism_config = None
    self._seacache_transformers.clear()
    self._residual_motion_scheduler = None
    self._softcache_pipe = None
    self._remove_softcache_probe()
    self.reset_softcache()
    self._warned_step_mask_past_end = False
    self._warned_static_mask_cold_start = False

  @contextlib.contextmanager
  def enter_context(self, cached_context: CachedContext | str):
    old_cached_context = self._current_context
    if isinstance(cached_context, CachedContext):
      self._current_context = cached_context
    else:
      self._current_context = self._cached_context_manager[cached_context]
    try:
      yield
    finally:
      self._current_context = old_cached_context

  @torch.compiler.disable
  def get_residual_diff_threshold(self) -> float:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_residual_diff_threshold()

  @torch.compiler.disable
  def get_buffer(self, name) -> torch.Tensor:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_buffer(name)

  @torch.compiler.disable
  def set_buffer(self, name, buffer):
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    cached_context.set_buffer(name, buffer)

  @torch.compiler.disable
  def remove_buffer(self, name):
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    cached_context.remove_buffer(name)

  @torch.compiler.disable
  def mark_step_begin(self):
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    cached_context.mark_step_begin()
    if self.is_softcache_enabled():
      self._softcache_observe()
    if self._residual_motion_scheduler is not None and cached_context.has_calibrators():
      # Sigma-aware calibrators (Residual Motion) extrapolate in sigma, not in step count.
      sigma = self.calibrator_sigma()
      for calibrator in (*cached_context.get_calibrators(), *cached_context.get_cfg_calibrators()):
        if calibrator is not None and hasattr(calibrator, "set_sigma"):
          calibrator.set_sigma(sigma)

  @torch.compiler.disable
  def get_current_step(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_current_step()

  @torch.compiler.disable
  def get_current_step_residual_diff(self) -> float:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    step = str(self.get_current_step())
    residual_diffs = self.get_residual_diffs()
    if step in residual_diffs:
      return residual_diffs[step]
    return None

  @torch.compiler.disable
  def get_current_step_cfg_residual_diff(self) -> float:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    step = str(self.get_current_step())
    cfg_residual_diffs = self.get_cfg_residual_diffs()
    if step in cfg_residual_diffs:
      return cfg_residual_diffs[step]
    return None

  @torch.compiler.disable
  def get_current_transformer_step(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_current_transformer_step()

  @torch.compiler.disable
  def get_force_refresh_step_hint(self) -> Optional[int]:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_force_refresh_step_hint()

  @torch.compiler.disable
  def get_cached_steps(self) -> List[int]:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_cached_steps()

  @torch.compiler.disable
  def get_cfg_cached_steps(self) -> List[int]:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_cfg_cached_steps()

  @torch.compiler.disable
  def get_max_cached_steps(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.cache_config.max_cached_steps

  @torch.compiler.disable
  def get_max_continuous_cached_steps(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.cache_config.max_continuous_cached_steps

  @torch.compiler.disable
  def get_continuous_cached_steps(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.continuous_cached_steps

  @torch.compiler.disable
  def get_cfg_continuous_cached_steps(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.cfg_continuous_cached_steps

  @torch.compiler.disable
  def get_accumulated_cached_steps(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.accumulated_cached_steps

  @torch.compiler.disable
  def get_cfg_accumulated_cached_steps(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.cfg_accumulated_cached_steps

  @torch.compiler.disable
  def get_accumulated_executed_steps(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_accumulated_executed_steps()

  @torch.compiler.disable
  def get_accumulated_transformer_executed_steps(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_accumulated_transformer_executed_steps()

  @torch.compiler.disable
  def add_cached_step(self):
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    cached_context.add_cached_step()

  @torch.compiler.disable
  def add_residual_diff(self, diff):
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    cached_context.add_residual_diff(diff)

  @torch.compiler.disable
  def get_comm_group(self):
    cached_context = self.get_context()
    if cached_context is None:
      return None
    return getattr(cached_context.cache_config, "comm_group", None)

  @torch.compiler.disable
  def get_residual_diffs(self) -> Dict[str, float]:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_residual_diffs()

  @torch.compiler.disable
  def get_cfg_residual_diffs(self) -> Dict[str, float]:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_cfg_residual_diffs()

  @torch.compiler.disable
  def get_accumulated_residual_diff(self) -> float:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_accumulated_residual_diff()

  @torch.compiler.disable
  def get_cfg_accumulated_residual_diff(self) -> float:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_cfg_accumulated_residual_diff()

  @torch.compiler.disable
  def max_accumulated_residual_diff_threshold(self) -> float:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.cache_config.max_accumulated_residual_diff_threshold

  @torch.compiler.disable
  def is_calibrator_enabled(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.enable_calibrator()

  @torch.compiler.disable
  def is_encoder_calibrator_enabled(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.enable_encoder_calibrator()

  def get_calibrator(self) -> Tuple[CalibratorBase, CalibratorBase]:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_calibrators()

  def get_cfg_calibrator(self) -> Tuple[CalibratorBase, CalibratorBase]:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_cfg_calibrators()

  @torch.compiler.disable
  def is_calibrator_cache_residual(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.calibrator_cache_type() == "residual"

  @torch.compiler.disable
  def is_cache_residual(self) -> bool:
    if self.is_calibrator_enabled():
      # residual or hidden_states
      return self.is_calibrator_cache_residual()
    return True

  @torch.compiler.disable
  def is_encoder_cache_residual(self) -> bool:
    if self.is_encoder_calibrator_enabled():
      # residual or hidden_states
      return self.is_calibrator_cache_residual()
    return True

  @torch.compiler.disable
  def is_in_warmup(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.is_in_warmup()

  @torch.compiler.disable
  def is_in_full_compute_steps(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.is_in_full_compute_steps()

  @torch.compiler.disable
  def is_step_covered_by_mask(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.is_step_covered_by_mask()

  @torch.compiler.disable
  def has_stored_Bn_value(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.has_stored_Bn_value()

  @torch.compiler.disable
  def is_steps_computation_mask_enabled(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.cache_config.steps_computation_mask is not None

  @torch.compiler.disable
  def get_steps_computation_policy(self) -> str:  # dynamic/static
    # If enabled steps_computation_mask w/ static cache, maybe use
    # at the very beginning of cache blocks forward. NO, Fn blocks
    # compute first.
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.get_steps_computation_policy()

  @torch.compiler.disable
  def is_l1_diff_enabled(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return (cached_context.extra_cache_config.l1_hidden_states_diff_threshold is not None
            and cached_context.extra_cache_config.l1_hidden_states_diff_threshold > 0.0)

  @torch.compiler.disable
  def get_important_condition_threshold(self) -> float:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.extra_cache_config.important_condition_threshold

  @torch.compiler.disable
  def Fn_compute_blocks(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    assert cached_context.cache_config.Fn_compute_blocks >= 1, "Fn_compute_blocks must be >= 1"
    return cached_context.cache_config.Fn_compute_blocks

  @torch.compiler.disable
  def Bn_compute_blocks(self) -> int:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    assert cached_context.cache_config.Bn_compute_blocks >= 0, "Bn_compute_blocks must be >= 0"
    return cached_context.cache_config.Bn_compute_blocks

  @torch.compiler.disable
  def enable_separate_cfg(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.cache_config.enable_separate_cfg

  @torch.compiler.disable
  def is_separate_cfg_step(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.is_separate_cfg_step()

  @torch.compiler.disable
  def cfg_diff_compute_separate(self) -> bool:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.cache_config.cfg_diff_compute_separate

  @torch.compiler.disable
  def similarity(
      self,
      t1: torch.Tensor,  # prev residual R(t-1,n) = H(t-1,n) - H(t-1,0)
      t2: torch.Tensor,  # curr residual R(t  ,n) = H(t  ,n) - H(t  ,0)
      *,
      threshold: float,
      parallelized: bool = False,
      prefix: str = "Fn",  # for debugging
  ) -> bool:
    # Recorded diff sentinels: -0.0 means the threshold is disabled, -2.0 means the two probes do
    # not share a shape and a device, -1.0 means the threshold is always enabled. The probes are
    # compared first, so a mismatching pair answers -2.0 even for a threshold of 1.0 or more.
    if threshold <= 0.0:
      self.add_residual_diff(-0.0)
      return False

    if t1.shape != t2.shape or t1.device != t2.device:
      # The shape/device comparison has to run before the "always similar" bypass below,
      # otherwise a mismatched pair would be reported as cacheable.
      if logger.isEnabledFor(logging.DEBUG):
        if t1.shape != t2.shape:
          logger.debug(f"{prefix}, shape error: {t1.shape} != {t2.shape}")
        else:
          logger.debug(f"{prefix}, device error: {t1.device} != {t2.device}")
      self.add_residual_diff(-2.0)
      return False

    if threshold >= 1.0:
      # If threshold is 1.0 or more, we consider them always similar.
      self.add_residual_diff(-1.0)
      return True

    if all((
        self.enable_separate_cfg(),
        self.is_separate_cfg_step(),
        not self.cfg_diff_compute_separate(),
        self.get_current_step_residual_diff() is not None,
    )):
      # Reuse computed diff value from non-CFG step
      diff = self.get_current_step_residual_diff()
    else:
      # Find the most significant token through t1 and t2, and
      # consider the diff of the significant token. The more significant,
      # the more important.
      condition_thresh = self.get_important_condition_threshold()
      if condition_thresh > 0.0:
        raw_diff = (t1 - t2).abs()  # [B, seq_len, d]
        token_m_df = raw_diff.mean(dim=-1)  # [B, seq_len]
        token_m_t1 = t1.abs().mean(dim=-1)  # [B, seq_len]
        # D = (t1 - t2) / t1 = 1 - (t2 / t1), if D = 0, then t1 = t2. The divisor is clamped so
        # that an unchanged zero reference token gives 0 instead of nan. A zero reference token
        # that did change has an unbounded relative diff: it stays selected as an important
        # token, and the zero-reference rule below then answers for the whole step.
        token_diff = token_m_df / token_m_t1.clamp_min(torch.finfo(token_m_t1.dtype).tiny)
        condition: torch.Tensor = token_diff > condition_thresh  # [B, seq_len]
        if condition.sum() > 0:
          condition = condition.unsqueeze(-1)  # [B, seq_len, 1]
          condition = condition.expand_as(raw_diff)  # [B, seq_len, d]
          mean_diff = raw_diff[condition].mean()
          mean_t1 = t1[condition].abs().mean()
        else:
          mean_diff = (t1 - t2).abs().mean()
          mean_t1 = t1.abs().mean()
      else:
        # Use the mean of the absolute difference of the tensors
        mean_diff = (t1 - t2).abs().mean()
        mean_t1 = t1.abs().mean()

      # One collective and one read-back for both means: runs on every dynamic decision.
      stats = torch.stack([mean_diff, mean_t1])
      if parallelized:
        comm_group = self.get_comm_group()
        world_size = dist.get_world_size(comm_group)
        if world_size > 1:
          dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=comm_group)
          stats.div_(world_size)
      mean_diff_v, mean_t1_v = stats.tolist()
      if mean_t1_v > 0.0:
        # D = (t1 - t2) / t1 = 1 - (t2 / t1), if D = 0, then t1 = t2.
        # Futher, if we assume that (H(t,  0) - H(t-1,0)) ~ 0, then,
        # H(t-1,n) ~ H(t  ,n), which means the hidden states are similar.
        diff = mean_diff_v / mean_t1_v
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug(f"{prefix}, diff: {diff:.6f}, threshold: {threshold:.6f}")
        self.add_residual_diff(diff)
        return diff < threshold

      # A zero reference has no relative diff. Two bit-identical all-zero tensors carry no
      # change at all, so they are similar; anything else is explicitly not cacheable and
      # must not be folded into the residual statistics.
      if mean_diff_v == 0.0:
        self.add_residual_diff(0.0)
        return True
      return False

    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(f"{prefix}, diff: {diff:.6f}, threshold: {threshold:.6f}")

    self.add_residual_diff(diff)

    return diff < threshold

  @torch.compiler.disable
  def _states_comparable(self, prev: torch.Tensor, cur: torch.Tensor) -> bool:
    """Check that two probe tensors may be handed to `similarity` at all.

    This is the only guard a class-level `similarity` patch cannot bypass, so it records the
    `-2.0` sentinel itself instead of relying on the threshold comparison. It returns before any
    collective of `similarity`, so under `parallelized=True` every rank has to reach the same
    verdict, which holds because the ranks compare shards of one shape on one device.

    :param prev: Probe tensor stored by the previous full compute step.
    :param cur: Probe tensor of the current step.
    :returns: Whether both tensors share a shape and a device.
    """

    if prev.shape != cur.shape or prev.device != cur.device:
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"probe states not comparable: {tuple(prev.shape)}@{prev.device} vs "
                     f"{tuple(cur.shape)}@{cur.device}")
      self.add_residual_diff(-2.0)
      return False
    return True

  @torch.compiler.disable
  def cfg_parallel_similarity(
    self,
    t1: torch.Tensor,
    t2: torch.Tensor,
    *,
    threshold: float,
    process_group,
    prefix: str = "Fn",
  ) -> bool:
    """Similarity for one CFG branch, reduced over its own MP subgroup.

    Kept separate from `similarity` on purpose: the shared method keeps its
    upstream signature and semantics for every other caller (including
    downstream frameworks that patch it), while CFG ranks need sufficient
    statistics reduced within a single conditioning branch. The comparability
    verdict is MIN-reduced over the same subgroup so a shape/device change on
    one shard sends the entire branch to recompute instead of hanging the
    statistics collective.

    :param t1: Probe tensor stored by the previous full compute step.
    :param t2: Probe tensor of the current step.
    :param threshold: Relative residual-diff threshold.
    :param process_group: MP subgroup spanning this conditioning branch.
    :param prefix: Debug prefix for the residual-diff record.
    :returns: Whether the branch may reuse its cached residual.
    """
    if threshold <= 0.0:
      self.add_residual_diff(-0.0)
      return False

    comparable = t1.shape == t2.shape and t1.device == t2.device
    verdict = torch.tensor(int(comparable), device=t2.device, dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=process_group)
    if not bool(verdict.item()):
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"{prefix}, CFG probe states not comparable: {tuple(t1.shape)}@{t1.device} "
                     f"vs {tuple(t2.shape)}@{t2.device}")
      self.add_residual_diff(-2.0)
      return False

    if threshold >= 1.0:
      self.add_residual_diff(-1.0)
      return True

    # Sum sufficient statistics within ONE CFG branch. This also handles
    # uneven CP shards and differing numbers of important tokens. Averaging
    # local means would overweight shorter shards or sparse selections.
    condition_thresh = self.get_important_condition_threshold()
    raw_diff = (t1 - t2).abs()
    base = t1.abs()
    full_diff, full_base = raw_diff.float().sum(), base.float().sum()
    if condition_thresh > 0.0:
      condition = (raw_diff.mean(dim=-1) /
                   base.mean(dim=-1).clamp_min(torch.finfo(base.dtype).tiny)) > condition_thresh
      selected = condition.unsqueeze(-1).expand_as(raw_diff)
      stats = torch.stack((raw_diff[selected].float().sum(), base[selected].float().sum(),
                           selected.sum().float(), full_diff, full_base))
      dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=process_group)
      mean_diff, mean_t1 = (stats[0], stats[1]) if stats[2].item() > 0 else (stats[3], stats[4])
    else:
      stats = torch.stack((full_diff, full_base))
      dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=process_group)
      mean_diff, mean_t1 = stats.unbind()

    mean_diff_v, mean_t1_v = torch.stack([mean_diff, mean_t1]).tolist()
    if mean_t1_v > 0.0:
      diff = mean_diff_v / mean_t1_v
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"{prefix}, CFG branch diff: {diff:.6f}, threshold: {threshold:.6f}")
      self.add_residual_diff(diff)
      return diff < threshold

    # Same zero-reference rule as `similarity`: identical all-zero probes are
    # similar; any other zero reference is not cacheable.
    if mean_diff_v == 0.0:
      self.add_residual_diff(0.0)
      return True
    return False

  @torch.compiler.disable
  def seacache_similarity(
    self,
    t1: torch.Tensor,
    t2: torch.Tensor,
    *,
    threshold: float,
    parallelized: bool = False,
    prefix: str = "Fn",
  ) -> bool:
    """Compute a SEA-filtered probe distance without changing the patchable `similarity` API.

    :param t1: Filtered indicator stored by the previous full-compute step.
    :param t2: Current raw probe tensor, possibly holding a CP-local token shard.
    :param threshold: Existing DBCache relative-L1 threshold.
    :param parallelized: Whether to retain the existing distributed reduction.
    :param prefix: Probe prefix used for buffers, diagnostics, and statistics.
    :returns: Whether the filtered probes satisfy the existing threshold.
    """

    if threshold >= 1.0:
      # Always similar, answered here rather than through `similarity`: the anchor and the raw
      # probe legitimately differ in shape (a context-parallel probe is a local shard), which
      # `similarity` would report as not comparable.
      self.add_residual_diff(-1.0)
      return True
    if threshold <= 0.0:
      self.add_residual_diff(-0.0)
      return False
    if all((
        self.enable_separate_cfg(),
        self.is_separate_cfg_step(),
        not self.cfg_diff_compute_separate(),
        self.get_current_step_residual_diff() is not None,
    )):
      if t1.shape != t2.shape:
        config = self.get_context().cache_config
        t2 = restore_seacache_geometry(
          t2,
          feature_shape=config.seacache_feature_shape,
          parallelism_config=self._get_seacache_parallelism_config(),
          tp_group=self._get_seacache_tp_group(),
        )
      return self.similarity(
        t1,
        t2,
        threshold=threshold,
        parallelized=parallelized,
        prefix=prefix,
      )
    current = self._build_seacache_indicator(t2)
    self.set_buffer(self._seacache_current_key(prefix), current)
    return self.similarity(
      t1,
      current,
      threshold=threshold,
      parallelized=parallelized,
      prefix=prefix,
    )

  @torch.compiler.disable
  def seacache_cfg_parallel_similarity(
    self,
    t1: torch.Tensor,
    t2: torch.Tensor,
    *,
    threshold: float,
    process_group,
    prefix: str = "Fn",
  ) -> bool:
    """Compare SEA-filtered probes over one CFG branch's MP subgroup.

    Kept separate from `seacache_similarity` and `similarity` so both keep their signatures
    and `comm_group` behavior for non-subgroup callers and downstream patches. The current
    SEA indicator is built and cached under `_seacache_current_key` exactly like
    `seacache_similarity`, then compared with the stored anchor via `cfg_parallel_similarity`
    on `process_group`.

    In the separate-CFG reuse branch this delegates to `seacache_similarity`, which reuses
    the current step's computed diff without a similarity `all_reduce`; when `t2` is a local
    CP/TP-SP token shard, restoring token geometry gathers only within the branch's CP/TP groups.

    :param t1: Filtered indicator stored by the previous full-compute step.
    :param t2: Current raw probe tensor, possibly holding a CP-local token shard.
    :param threshold: Existing DBCache relative-L1 threshold.
    :param process_group: MP process group spanning one conditioning branch.
    :param prefix: Probe prefix used for buffers, diagnostics, and statistics.
    :returns: Whether the filtered probes satisfy the threshold on this conditioning branch.
    """
    if threshold >= 1.0:
      self.add_residual_diff(-1.0)
      return True
    if threshold <= 0.0:
      self.add_residual_diff(-0.0)
      return False
    if all((
        self.enable_separate_cfg(),
        self.is_separate_cfg_step(),
        not self.cfg_diff_compute_separate(),
        self.get_current_step_residual_diff() is not None,
    )):
      return self.seacache_similarity(
        t1,
        t2,
        threshold=threshold,
        parallelized=False,
        prefix=prefix,
      )
    current = self._build_seacache_indicator(t2)
    self.set_buffer(self._seacache_current_key(prefix), current)
    return self.cfg_parallel_similarity(
      t1,
      current,
      threshold=threshold,
      process_group=process_group,
      prefix=prefix,
    )

  def _debugging_set_buffer(self, prefix):
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(f"set {prefix}, "
                   f"transformer step: {self.get_current_transformer_step()}, "
                   f"executed step: {self.get_current_step()}")

  def _debugging_get_buffer(self, prefix):
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(f"get {prefix}, "
                   f"transformer step: {self.get_current_transformer_step()}, "
                   f"executed step: {self.get_current_step()}")

  # Fn buffers
  @torch.compiler.disable
  def set_Fn_buffer(self, buffer: torch.Tensor, prefix: str = "Fn"):
    # DON'T set None Buffer
    if buffer is None:
      return
    # Set hidden_states or residual for Fn blocks.
    # This buffer is only use for L1 diff calculation.
    downsample_factor = self.get_downsample_factor()
    if downsample_factor > 1:
      buffer = buffer[..., ::downsample_factor]
      buffer = buffer.contiguous()
    if self.is_softcache_enabled():
      # A full compute: SoftCache's accumulated change restarts, as in SeaCache's own loop. SoftCache
      # decides from its own probe, so the DBCache SEA anchor below is not needed.
      self._softcache_accumulated = 0.0
    elif self.is_seacache_enabled():
      current_key = self._seacache_current_key(prefix)
      current_indicator = self.get_buffer(current_key)
      if current_indicator is None:
        current_indicator = self._build_seacache_indicator(buffer)
      else:
        self.remove_buffer(current_key)
      self.set_buffer(self._seacache_anchor_key(prefix), current_indicator)
    if self.is_separate_cfg_step():
      self._debugging_set_buffer(f"{prefix}_buffer_cfg")
      self.set_buffer(f"{prefix}_buffer_cfg", buffer)
    else:
      self._debugging_set_buffer(f"{prefix}_buffer")
      self.set_buffer(f"{prefix}_buffer", buffer)

  @torch.compiler.disable
  def get_Fn_buffer(self, prefix: str = "Fn") -> torch.Tensor:
    if self.is_separate_cfg_step():
      self._debugging_get_buffer(f"{prefix}_buffer_cfg")
      return self.get_buffer(f"{prefix}_buffer_cfg")
    self._debugging_get_buffer(f"{prefix}_buffer")
    return self.get_buffer(f"{prefix}_buffer")

  @torch.compiler.disable
  def set_Fn_encoder_buffer(self, buffer: torch.Tensor, prefix: str = "Fn"):
    # DON'T set None Buffer
    if buffer is None:
      return
    if self.is_separate_cfg_step():
      self._debugging_set_buffer(f"{prefix}_encoder_buffer_cfg")
      self.set_buffer(f"{prefix}_encoder_buffer_cfg", buffer)
    else:
      self._debugging_set_buffer(f"{prefix}_encoder_buffer")
      self.set_buffer(f"{prefix}_encoder_buffer", buffer)

  @torch.compiler.disable
  def get_Fn_encoder_buffer(self, prefix: str = "Fn") -> torch.Tensor:
    if self.is_separate_cfg_step():
      self._debugging_get_buffer(f"{prefix}_encoder_buffer_cfg")
      return self.get_buffer(f"{prefix}_encoder_buffer_cfg")
    self._debugging_get_buffer(f"{prefix}_encoder_buffer")
    return self.get_buffer(f"{prefix}_encoder_buffer")

  # Bn buffers
  @torch.compiler.disable
  def set_Bn_buffer(self, buffer: torch.Tensor, prefix: str = "Bn"):
    # DON'T set None Buffer
    if buffer is None:
      return
    # Set hidden_states or residual for Bn blocks.
    # This buffer is use for hidden states approximation.
    if self.is_calibrator_enabled():
      # calibrator, encoder_calibrator
      if self.is_separate_cfg_step():
        calibrator, _ = self.get_cfg_calibrator()
      else:
        calibrator, _ = self.get_calibrator()

      if calibrator is not None:
        # Use calibrator to update the buffer
        calibrator.update(buffer, name=prefix)
      else:
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug("calibrator is enabled but not set in the cache context. "
                       "Falling back to default buffer retrieval.")
        if self.is_separate_cfg_step():
          self._debugging_set_buffer(f"{prefix}_buffer_cfg")
          self.set_buffer(f"{prefix}_buffer_cfg", buffer)
        else:
          self._debugging_set_buffer(f"{prefix}_buffer")
          self.set_buffer(f"{prefix}_buffer", buffer)
    else:
      if self.is_separate_cfg_step():
        self._debugging_set_buffer(f"{prefix}_buffer_cfg")
        self.set_buffer(f"{prefix}_buffer_cfg", buffer)
      else:
        self._debugging_set_buffer(f"{prefix}_buffer")
        self.set_buffer(f"{prefix}_buffer", buffer)
    # This method is the only write point of a full compute step, so a static step mask
    # reads its "is there anything to reuse" answer from here.
    self.get_context().mark_Bn_value_stored()

  @torch.compiler.disable
  def get_Bn_buffer(self, prefix: str = "Bn") -> torch.Tensor:
    if self.is_calibrator_enabled():
      # calibrator, encoder_calibrator
      if self.is_separate_cfg_step():
        calibrator, _ = self.get_cfg_calibrator()
      else:
        calibrator, _ = self.get_calibrator()

      if calibrator is not None:
        return calibrator.approximate(name=prefix)
      else:
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug("calibrator is enabled but not set in the cache context. "
                       "Falling back to default buffer retrieval.")
        # Fallback to default buffer retrieval
        if self.is_separate_cfg_step():
          self._debugging_get_buffer(f"{prefix}_buffer_cfg")
          return self.get_buffer(f"{prefix}_buffer_cfg")
        self._debugging_get_buffer(f"{prefix}_buffer")
        return self.get_buffer(f"{prefix}_buffer")
    else:
      if self.is_separate_cfg_step():
        self._debugging_get_buffer(f"{prefix}_buffer_cfg")
        return self.get_buffer(f"{prefix}_buffer_cfg")
      self._debugging_get_buffer(f"{prefix}_buffer")
      return self.get_buffer(f"{prefix}_buffer")

  @torch.compiler.disable
  def set_Bn_encoder_buffer(self, buffer: torch.Tensor | None, prefix: str = "Bn"):
    # DON'T set None Buffer
    if buffer is None:
      return

    # This buffer is use for encoder hidden states approximation.
    if self.is_encoder_calibrator_enabled():
      # calibrator, encoder_calibrator
      if self.is_separate_cfg_step():
        _, encoder_calibrator = self.get_cfg_calibrator()
      else:
        _, encoder_calibrator = self.get_calibrator()

      if encoder_calibrator is not None:
        # Use CalibratorBase to update the buffer
        encoder_calibrator.update(buffer, name=prefix)
      else:
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug("CalibratorBase is enabled but not set in the cache context. "
                       "Falling back to default buffer retrieval.")
        if self.is_separate_cfg_step():
          self._debugging_set_buffer(f"{prefix}_encoder_buffer_cfg")
          self.set_buffer(f"{prefix}_encoder_buffer_cfg", buffer)
        else:
          self._debugging_set_buffer(f"{prefix}_encoder_buffer")
          self.set_buffer(f"{prefix}_encoder_buffer", buffer)
    else:
      if self.is_separate_cfg_step():
        self._debugging_set_buffer(f"{prefix}_encoder_buffer_cfg")
        self.set_buffer(f"{prefix}_encoder_buffer_cfg", buffer)
      else:
        self._debugging_set_buffer(f"{prefix}_encoder_buffer")
        self.set_buffer(f"{prefix}_encoder_buffer", buffer)

  @torch.compiler.disable
  def get_Bn_encoder_buffer(self, prefix: str = "Bn") -> torch.Tensor:
    if self.is_encoder_calibrator_enabled():
      if self.is_separate_cfg_step():
        _, encoder_calibrator = self.get_cfg_calibrator()
      else:
        _, encoder_calibrator = self.get_calibrator()

      if encoder_calibrator is not None:
        # Use calibrator to approximate the value
        return encoder_calibrator.approximate(name=prefix)
      else:
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug("calibrator is enabled but not set in the cache context. "
                       "Falling back to default buffer retrieval.")
        # Fallback to default buffer retrieval
        if self.is_separate_cfg_step():
          self._debugging_get_buffer(f"{prefix}_encoder_buffer_cfg")
          return self.get_buffer(f"{prefix}_encoder_buffer_cfg")
        self._debugging_get_buffer(f"{prefix}_encoder_buffer")
        return self.get_buffer(f"{prefix}_encoder_buffer")
    else:
      if self.is_separate_cfg_step():
        self._debugging_get_buffer(f"{prefix}_encoder_buffer_cfg")
        return self.get_buffer(f"{prefix}_encoder_buffer_cfg")
      self._debugging_get_buffer(f"{prefix}_encoder_buffer")
      return self.get_buffer(f"{prefix}_encoder_buffer")

  @torch.compiler.disable
  def apply_cache(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    prefix: str = "Bn",
    encoder_prefix: str = "Bn_encoder",
  ) -> Tuple[torch.Tensor, Union[torch.Tensor, None]]:
    # Allow Bn and Fn prefix to be used for residual cache.
    if "Bn" in prefix:
      hidden_states_prev = self.get_Bn_buffer(prefix)
    else:
      hidden_states_prev = self.get_Fn_buffer(prefix)

    assert hidden_states_prev is not None, f"{prefix}_buffer must be set before"

    if self.is_cache_residual():
      hidden_states = hidden_states_prev + hidden_states
    else:
      # If cache is not residual, we use the hidden states directly
      hidden_states = hidden_states_prev

    hidden_states = hidden_states.contiguous()

    if encoder_hidden_states is not None:
      if "Bn" in encoder_prefix:
        encoder_hidden_states_prev = self.get_Bn_encoder_buffer(encoder_prefix)
      else:
        encoder_hidden_states_prev = self.get_Fn_encoder_buffer(encoder_prefix)

      if encoder_hidden_states_prev is not None:

        if self.is_encoder_cache_residual():
          encoder_hidden_states = encoder_hidden_states_prev + encoder_hidden_states
        else:
          # If encoder cache is not residual, we use the encoder hidden states directly
          encoder_hidden_states = encoder_hidden_states_prev

      encoder_hidden_states = encoder_hidden_states.contiguous()

    return hidden_states, encoder_hidden_states

  @torch.compiler.disable
  def get_downsample_factor(self) -> float:
    cached_context = self.get_context()
    assert cached_context is not None, "cached_context must be set before"
    return cached_context.extra_cache_config.downsample_factor

  @torch.compiler.disable
  def can_cache(
    self,
    states_tensor: torch.Tensor,  # hidden_states or residual
    parallelized: bool = False,
    threshold: Optional[float] = None,  # can manually set threshold
    prefix: str = "Fn",
    process_group=None,
  ) -> bool:

    if self.is_in_warmup():
      return False

    # if enabled steps_computation_mask w/ dyanamic cache
    if self.is_steps_computation_mask_enabled():
      if self.is_in_full_compute_steps():
        return False
      # In cache steps, dynaimic/static cache allowed
      if not self.is_step_covered_by_mask():
        # Past the end of the mask nothing declares the step cacheable, so judge it exactly
        # like a dynamic step instead of caching it forever.
        if not self._warned_step_mask_past_end:
          mask = self.get_context().cache_config.steps_computation_mask
          logger.warning(f"{prefix}, step {self.get_current_step()} is past the end of "
                         f"steps_computation_mask ({len(mask)} entries), falling back to "
                         "the dynamic residual-diff judgement.")
          self._warned_step_mask_past_end = True
      elif self.get_steps_computation_policy() == "static":
        if not self.has_stored_Bn_value():
          # This branch has nothing to reuse yet, e.g. a mask whose first entry is 0
          # truncates warmup to nothing, or the first step after a refresh. Compute it.
          if not self._warned_static_mask_cold_start:
            logger.warning(f"{prefix}, static steps_computation_mask has no stored Bn value "
                           "for the current CFG branch yet, so the step is computed instead "
                           "of reusing a missing buffer.")
            self._warned_static_mask_cold_start = True
          return False
        return True

    # max cached steps
    max_cached_steps = self.get_max_cached_steps()
    if not self.is_separate_cfg_step():
      cached_steps = self.get_cached_steps()
    else:
      cached_steps = self.get_cfg_cached_steps()

    if max_cached_steps >= 0 and (len(cached_steps) >= max_cached_steps):
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"{prefix}, max_cached_steps reached: {max_cached_steps}, "
                     "can not use cache.")
      return False

    # max continuous cached steps
    max_continuous_cached_steps = self.get_max_continuous_cached_steps()
    if not self.is_separate_cfg_step():
      continuous_cached_steps = self.get_continuous_cached_steps()
    else:
      continuous_cached_steps = self.get_cfg_continuous_cached_steps()

    if max_continuous_cached_steps >= 0 and (continuous_cached_steps
                                             >= max_continuous_cached_steps):
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"{prefix}, max_continuous_cached_steps "
                     f"reached: {max_continuous_cached_steps}, "
                     "can not use cache.")
      return False

    # max accumulated residual diff threshold
    max_accumulated_residual_diff_threshold = self.max_accumulated_residual_diff_threshold()
    if (max_accumulated_residual_diff_threshold is not None
        and max_accumulated_residual_diff_threshold > 0.0):
      if not self.is_separate_cfg_step():
        accumulated_residual_diff = self.get_accumulated_residual_diff()
      else:
        accumulated_residual_diff = self.get_cfg_accumulated_residual_diff()
      if accumulated_residual_diff >= max_accumulated_residual_diff_threshold:
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug(f"{prefix}, max_accumulated_residual_diff_threshold "
                       f"reached: {max_accumulated_residual_diff_threshold:.6f}, "
                       f"accumulated_residual_diff: {accumulated_residual_diff:.6f}, "
                       "can not use cache.")
        return False

    if self.is_softcache_enabled():
      # SoftCache decides from its own probe (official SeaCache rule); DBCache's guards above apply.
      return self._softcache_can_cache()

    if threshold is None or threshold <= 0.0:
      threshold = self.get_residual_diff_threshold()
    if threshold <= 0.0:
      return False

    downsample_factor = self.get_downsample_factor()
    if downsample_factor > 1 and "Bn" not in prefix:
      states_tensor = states_tensor[..., ::downsample_factor]
      states_tensor = states_tensor.contiguous()

    # Allow Bn and Fn prefix to be used for diff calculation.
    if "Bn" in prefix:
      if self.is_seacache_enabled():
        raise ValueError("SeaCache is a probe metric for Fn diff buffers, not Bn cache values.")
      prev_states_tensor = self.get_Bn_buffer(prefix)
    elif self.is_seacache_enabled():
      prev_states_tensor = self.get_seacache_Fn_buffer(prefix)
    else:
      prev_states_tensor = self.get_Fn_buffer(prefix)

    # Dynamic cache according to the residual diff
    if self.is_seacache_enabled():
      # SeaCache compares a probe against a filtered anchor of another shape on purpose, so the
      # comparability guard must not run here (it would skip the SeaCache bookkeeping too).
      # Like DBCache below, a branch MP group must reduce inside that subgroup instead of
      # falling back to `similarity` (`comm_group`, WORLD when unset). Keep the public
      # `seacache_similarity` signature unchanged for all non-subgroup callers.
      can_cache = prev_states_tensor is not None
      if can_cache and process_group is not None:
        can_cache = self.seacache_cfg_parallel_similarity(
          prev_states_tensor,
          states_tensor,
          threshold=threshold,
          process_group=process_group,
          prefix=prefix,
        )
      elif can_cache:
        can_cache = self.seacache_similarity(
          prev_states_tensor,
          states_tensor,
          threshold=threshold,
          parallelized=parallelized,
          prefix=prefix,
        )
    else:
      # Short-circuit in the original order: no previous value, then comparability, then diff.
      # A CFG branch takes the dedicated subgroup method so the shared
      # `similarity` keeps its upstream signature for every other caller.
      can_cache = prev_states_tensor is not None
      if can_cache and process_group is not None:
        can_cache = self.cfg_parallel_similarity(
          prev_states_tensor,
          states_tensor,
          threshold=threshold,
          process_group=process_group,
          prefix=prefix,
        )
      else:
        if can_cache:
          can_cache = self._states_comparable(prev_states_tensor, states_tensor)
        if can_cache:
          can_cache = self.similarity(
            prev_states_tensor,
            states_tensor,
            threshold=threshold,
            parallelized=parallelized,
            prefix=prefix,
          )
    if can_cache and self.is_seacache_enabled():
      self.remove_buffer(self._seacache_current_key(prefix))
    return can_cache
