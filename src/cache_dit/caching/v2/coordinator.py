"""Per-block DBCache scheduling with the existing context manager as its policy engine."""

import weakref
from typing import Optional

import torch
import torch.distributed as dist

from ..cache_types import CacheType
from ..cache_blocks.cp_residual import get_fn_residual
from ..cache_contexts._pass_snapshot import (
  rollback_token_quietly,
  snapshot_pass_state,
)
from ..forward_pattern import ForwardPattern
from ...logger import init_logger
from .contracts import BlockCall, BlockContract, V2Contract, switched_on
from .cursor import BlockCursor

logger = init_logger(__name__)


def validate_cache_v2_config(cache_config, num_blocks: int, blocks_name: str) -> None:
  """Validate cache v2 configuration and stack size constraints without touching state.

  :param cache_config: Cache configuration with `cache_type`, `Fn_compute_blocks` and
    `Bn_compute_blocks` attributes.
  :param num_blocks: Number of blocks in the target stack.
  :param blocks_name: Stack name used in error messages.
  :raises ValueError: When cache type, SoftCache or `Fn`/`Bn` budget is invalid for v2.
  """
  if CacheType.type(cache_config.cache_type) != CacheType.DBCache:
    raise ValueError(f"cache v2 requires DBCache, got {cache_config.cache_type}.")
  if getattr(cache_config, "enable_softcache", False):
    raise ValueError("cache v2 does not support SoftCache's transformer-level padded calls.")
  if num_blocks == 0:
    raise ValueError(f"cache v2 cannot install an empty stack '{blocks_name}'.")
  fn = cache_config.Fn_compute_blocks
  bn = cache_config.Bn_compute_blocks
  if fn < 1 or bn < 0 or fn + bn >= num_blocks:
    raise ValueError(
      f"Invalid cache v2 Fn/Bn for '{blocks_name}': Fn={fn}, Bn={bn}, "
      f"N={num_blocks}; require Fn >= 1, Bn >= 0 and Fn + Bn < N so at least one "
      "block can be skipped. Reduce Fn/Bn or disable caching for this zero-savings stack.")


class BlockDispatchHandle:
  """Opaque handle connecting a traceable block wrapper to its v2 coordinator state.

  The wrapper only forwards this object to disabled helpers; reading its attributes inside a traced
  block body would make Dynamo guard on Python state and recompile per call.
  """

  __slots__ = ("coordinator", "record")

  def __init__(self, coordinator: "BlockCoordinator", record: BlockCall):
    self.coordinator = coordinator
    self.record = record


class BlockCoordinator:
  """Drive one logical block stack without collapsing its module list or loop."""

  def __init__(self,
               *,
               transformer,
               blocks,
               blocks_name: str,
               context_name: str,
               context_manager,
               cache_config,
               forward_pattern: ForwardPattern,
               contract: Optional[V2Contract] = None,
               auto_switch_inputs: tuple = ()):
    self.transformer = transformer
    self.blocks = blocks
    self.blocks_name = blocks_name
    self.context_name = context_name
    self.context_manager = context_manager
    self.cache_config = cache_config
    self.contract = BlockContract(forward_pattern, contract)
    self.forward_pattern = forward_pattern
    self.num_blocks = len(blocks)
    self.fn = cache_config.Fn_compute_blocks
    self.bn = cache_config.Bn_compute_blocks
    self.fn_index = self.fn - 1
    self.store_index = self.num_blocks - self.bn - 1
    self.cursor = BlockCursor(active=False)
    self.auto_switch_inputs = tuple(auto_switch_inputs or ())
    self._warned_auto_switch = False
    self._pass_snapshot = None
    self._pass_coordinator_state = None
    self.total_dispatch_calls = 0
    self.total_compute_calls = 0
    self.total_decision_calls = 0
    self.total_apply_cache_calls = 0
    # Whole transformer passes forced to full computation by the contract gate (forced denoising or
    # auxiliary), not a per-block count; incremented in `begin()` when a forcing reason fires.
    # Common cases: `force_compute_all` / enabled `force_compute_inputs`, changed geometry, `extract`
    # and the first `cached` pass after it, and auxiliary inputs/KV modes.
    self.total_forced_compute_passes = 0
    self._kv_extracted = False
    self._kv_cache_ref = None
    self._kv_needs_refresh = False
    self._last_kv_mode = None
    self._skip_signatures = {}
    self._skip_decision_index = None
    self._geometry_markers = {}
    self._cfg_cadence_state = None
    self._cfg_cadence_after_gap = False

    self._validate_cache_config()

  def _validate_cache_config(self) -> None:
    validate_cache_v2_config(self.cache_config, self.num_blocks, self.blocks_name)

  @torch.compiler.disable
  def _validate_context_fn_override(self) -> None:
    """Fail closed when a downstream library instance-overrides `manager.Fn_compute_blocks`.

    Cache v2 dispatches blocks from `cache_config.Fn_compute_blocks` and never calls
    `context_manager.Fn_compute_blocks()`, so an instance attribute override (for example a
    PipeFusion static Fn bypass that logs `F0`) would be silently ignored. The check runs in the
    Python pre-forward path outside compiled block graphs and costs one dict lookup per pass; a
    class method never lives in the instance `__dict__`, so a normal v2 install never trips it.
    Class-level monkeypatches are intentionally out of scope.

    :raises ValueError: When `Fn_compute_blocks` is an instance attribute of the context manager.
    """

    manager = self.context_manager
    if manager is None or "Fn_compute_blocks" not in vars(manager):
      return
    raise ValueError(
      f"cache v2 stack '{self.blocks_name}', context '{self.context_name}': "
      "`context_manager.Fn_compute_blocks` was overridden as an instance attribute (for example "
      "by a downstream PipeFusion static Fn bypass that logs F0). Cache v2 dispatches blocks from "
      "`cache_config.Fn_compute_blocks` and never calls `context_manager.Fn_compute_blocks()`, "
      "so the override would be silently ignored and the cached plan would not match the logged "
      "F0 behavior. Use cache v1 (`mode='v1'`, e.g. `cache_config.mode = 'v1'` or "
      "`enable_cache(..., mode='v1')`) when overriding `Fn_compute_blocks`, or remove the "
      "override.")

  def _refresh_cache_config(self) -> None:
    self._set_context()
    previous_layout = (self.fn, self.bn)
    self.cache_config = self.context_manager.get_context().cache_config
    self.fn = self.cache_config.Fn_compute_blocks
    self.bn = self.cache_config.Bn_compute_blocks
    self.fn_index = self.fn - 1
    self.store_index = self.num_blocks - self.bn - 1
    self._validate_cache_config()
    if previous_layout != (self.fn, self.bn):
      self._skip_signatures.clear()
      self._skip_decision_index = None
    if self.context_manager.current_step_refreshed:
      self._kv_extracted = False
      self._kv_cache_ref = None
      self._kv_needs_refresh = False
      self._skip_signatures.clear()
      self._skip_decision_index = None

  def stats(self) -> dict[str, int]:
    """Return cumulative physical scheduling counters for this context.

    These physical totals are never rolled back by pass-failure recovery, so after a failed
    pass they may temporarily exceed the rolled-back context-level `cached_steps`.

    :returns: Dispatch, compute, decision, cache-application and forced-compute counts.
    """
    return {
      "dispatch_blocks": self.total_dispatch_calls,
      "compute_blocks": self.total_compute_calls,
      "decisions": self.total_decision_calls,
      "cached_steps": self.total_apply_cache_calls,
      "forced_compute_passes": self.total_forced_compute_passes,
    }

  def _error(self, message: str) -> RuntimeError:
    return RuntimeError(f"cache v2 stack '{self.blocks_name}', context '{self.context_name}': "
                        f"{message}")

  @staticmethod
  def _enabled(value) -> bool:
    if value is None:
      return False
    if isinstance(value, bool):
      return value
    if isinstance(value, (list, tuple, dict, set, frozenset)):
      return len(value) > 0
    return True

  def _kv_mode(self, inputs: dict):
    input_name = self.contract.kv_mode_input
    if input_name is None:
      return inputs.get("kv_cache_mode")
    container = inputs.get(input_name)
    if container is None:
      return None
    attribute = self.contract.kv_mode_attribute
    owner = container if hasattr(container, attribute) else container[0]
    return getattr(owner, attribute)

  def _parallel_axes(self) -> set[str]:
    axes = set()
    cp_config = getattr(self.transformer, "_cp_config", None)
    if cp_config is not None:
      if int(getattr(cp_config, "ulysses_degree", 1) or 1) > 1:
        axes.add("cp_ulysses")
      if int(getattr(cp_config, "ring_degree", 1) or 1) > 1:
        axes.add("cp_ring")
    parallel_config = getattr(self.transformer, "_parallelism_config", None)
    if int(getattr(parallel_config, "tp_size", 1) or 1) > 1:
      axes.add("tp")
    if self._is_parallelized() and not axes:
      axes.add("unknown")
    return axes

  def validate_parallel(self) -> None:
    """Check the parallel axes a normalized surface declares before any block callable is
    replaced."""
    surface = self.contract.surface
    if surface is not None:
      actual = self._parallel_axes()
      allowed = surface.allowed_parallel_axes or frozenset()
      if "unknown" in actual:
        if not allowed:
          raise self._error(
            f"parallelized transformer has no identifiable parallel axis, but normalized surface "
            f"'{surface.surface_id}' allows no parallel axes.")
        # A transformer marked parallelized without a readable config has no identifiable axis.
        # The surface allows some axes, so keep the stock warn-once behavior and validate the
        # identifiable axes below.
        self._warn_unverified_parallel_axes()
        actual.discard("unknown")
      disallowed = actual - set(allowed)
      if disallowed:
        raise self._error(
          f"parallel axes {sorted(disallowed)} are not allowed for normalized surface "
          f"'{surface.surface_id}'.")
      record = getattr(self.transformer, "_cache_dit_normalization", None)
      applied = set(record.applied_passes) if record is not None else set()
      # An axis the surface allows but does not name a pass for needs none: a planner that only
      # shards submodules inside a block leaves the contract alone, so it composes with the surface
      # the way an axis that does rewrite the contract does not. Naming a pass still requires it.
      required = dict(surface.required_passes_by_axis)
      for axis in sorted(actual):
        if axis not in required:
          continue
        ref = required[axis]
        if ref not in applied:
          raise self._error(f"parallel axis '{axis}' requires normalization pass "
                            f"{ref.name}@{ref.version} on surface '{surface.surface_id}'.")
      return
    self._warn_unverified_parallel_axes()

  def _warn_unverified_parallel_axes(self) -> None:
    """Say once that a stock surface is running parallel without a declared, verified contract.

    A stock surface has no `allowed_parallel_axes` to check, so the axes are accepted as they are --
    FLUX under Ulysses 2 is verified on real hardware. An axis cache-dit can not even name is a
    different matter: the transformer reports itself parallel but carries no config this module
    knows, so nothing about the layout can be checked. That is reported instead of passing silently,
    and only once per coordinator because `begin()` runs on every forward.

    :returns: None.
    """

    axes = self._parallel_axes()
    if not axes:
      return
    if getattr(self, "_cache_dit_parallel_axes_warned", None) == axes:
      return
    self._cache_dit_parallel_axes_warned = axes
    if "unknown" in axes:
      logger.warning(
        f"cache v2 stack '{self.blocks_name}' runs on a parallelized transformer whose axis "
        "cache-dit can not identify, so the parallel layout is used without a contract check. "
        "Verify the output, or use mode=v1 for this model.")
    else:
      logger.info(f"cache v2 stack '{self.blocks_name}' runs on a stock surface with parallel "
                  f"axes {sorted(axes)}; no normalized contract restricts them.")

  def _validate_forward_inputs(self, inputs: dict) -> None:
    for name in ("controlnet_block_samples", "controlnet_single_block_samples"):
      if self._enabled(inputs.get(name)) and name not in self.contract.force_compute_inputs:
        raise self._error(f"{name} applies per-block stream updates outside the block call; "
                          "this loop contract is not safe for cached reconstruction.")
    self.validate_parallel()

  @staticmethod
  def _reference(value):
    try:
      return weakref.ref(value)
    except TypeError:
      return lambda: value

  def _clear_residual_history(self) -> None:
    context = self.context_manager.get_context(self.context_name)
    context.clear_buffers()
    for calibrators in (context.get_calibrators(), context.get_cfg_calibrators()):
      for calibrator in calibrators:
        if calibrator is not None:
          calibrator.reset_cache()

  @staticmethod
  def _geometry_marker(value) -> tuple:
    if not isinstance(value, torch.Tensor) or value.numel() == 0:
      raise ValueError("v2 geometry inputs must be non-empty torch tensors.")
    return tuple(value.shape), value.reshape(-1)[0].item()

  def _prepare_chunk_refresh(self, kv_mode) -> None:
    if not self.contract.refresh_on_mode_transition:
      return
    read_modes = self.contract.refresh_kv_modes or frozenset({"inject"})
    if kv_mode not in read_modes or self._last_kv_mode in read_modes:
      return
    context = self.context_manager.get_context(self.context_name)
    context._cache_dit_v2_refresh = True

  def _default_kv_reason(self, inputs: dict, kv_mode=None) -> Optional[str]:
    kv_mode = inputs.get("kv_cache_mode") if kv_mode is None else kv_mode
    if kv_mode not in (None, "extract", "cached"):
      raise self._error(f"unknown kv_cache_mode={kv_mode!r}; expected None, 'extract' or 'cached'.")
    if kv_mode == "extract":
      self._kv_extracted = False
      self._kv_cache_ref = None
      self._kv_needs_refresh = True
      return "kv_cache_mode=extract must populate every block's caller-owned KV state"
    if kv_mode != "cached":
      return None
    if not self._kv_extracted:
      raise self._error("kv_cache_mode=cached requires a successful extract pass in this "
                        "installation; refusing to reuse an unknown prefix-KV state.")
    kv_cache = inputs.get("kv_cache")
    if kv_cache is None:
      raise self._error("kv_cache_mode=cached requires the explicit kv_cache object used by the "
                        "block loop.")
    previous = self._kv_cache_ref() if self._kv_cache_ref is not None else None
    if self._kv_cache_ref is not None and previous is None:
      raise self._error("the previous kv_cache object is no longer alive; run extract again for "
                        "the new prefix-KV state.")
    if previous is not None and previous is not kv_cache:
      raise self._error("kv_cache object changed without a new extract pass; refusing to reuse "
                        "residuals across prefix-KV states.")
    if self._kv_needs_refresh or previous is None:
      return "the first cached pass for this prefix-KV state must refresh residual buffers"
    return None

  def abort_pass(self, *, rollback_committed: bool = False) -> None:
    """Roll back context state recorded for an unfinished or failed pass, if any.

    Idempotent; safe to call when no pass is open. Physical cumulative scheduling counters
    (`total_*`) are intentionally left untouched. When a pass was actually open (or
    `rollback_committed=True` after a sibling stack's `finish()` failed), its pass-start KV,
    geometry and skip-signature bookkeeping is restored and its uncommitted inferred CFG cadence
    tracking state is reset so the next run is treated as post-gap.

    :param rollback_committed: Also roll back stacks whose `finish()` already completed in the
        current multi-stack pass.
    :returns: None.
    """
    was_open = self.cursor.active
    token = self._pass_snapshot
    coordinator_state = self._pass_coordinator_state
    self._pass_snapshot = None
    self._pass_coordinator_state = None
    self.cursor.active = False
    if was_open or rollback_committed:
      self._cfg_cadence_state = None
      self._cfg_cadence_after_gap = True
      if coordinator_state is not None:
        (self._kv_extracted, self._kv_cache_ref, self._kv_needs_refresh, self._last_kv_mode,
         geometry_markers, skip_signatures, skip_decision_index) = coordinator_state
        self._geometry_markers = geometry_markers
        self._skip_signatures = skip_signatures
        self._skip_decision_index = skip_decision_index
      rollback_token_quietly(token)

  def begin(self, inputs: dict) -> None:
    """Start a transformer pass and validate its model-level cache contract."""
    # Lazily roll back a pass that failed without running `finish()` (or whose `finish()` itself
    # raised, in which case PyTorch does not invoke an `always_call` hook a second time).
    self.abort_pass()
    self._validate_context_fn_override()
    contract = self.contract
    kv_mode = self._kv_mode(inputs)
    self._prepare_chunk_refresh(kv_mode)
    self._refresh_cache_config()
    try:
      self._validate_forward_inputs(inputs)
      reasons = []
      record_step = True
      preserve_history = True
      if contract.force_compute_all:
        reasons.append("the stock loop has functional updates outside block calls")
        preserve_history = False
      for name in sorted(contract.force_compute_inputs):
        if self._enabled(inputs.get(name)):
          reasons.append(f"{name} requires every stock block and loop update")
          preserve_history = False
      for name in sorted(self.auto_switch_inputs):
        if switched_on(inputs.get(name)):
          reasons.append(f"{name} switched on after the auto probe")
          preserve_history = False
          if not self._warned_auto_switch:
            self._warned_auto_switch = True
            logger.warning(
              f"cache v2 stack '{self.blocks_name}' disabled caching for this pass because "
              f"optional per-layer argument '{name}' was switched on after the auto probe; "
              "residual history (including the other CFG branch's buffers in separate-CFG mode) "
              "is cleared and re-established over subsequent full-compute passes before "
              "caching resumes.")
      for name in sorted(contract.auxiliary_inputs):
        if self._enabled(inputs.get(name)):
          reasons.append(f"{name} is an auxiliary pass outside the nominal cache history")
          record_step = False
      geometry_markers = {}
      for name in sorted(contract.geometry_inputs | contract.auxiliary_geometry_inputs):
        value = inputs.get(name)
        if value is None:
          continue
        marker = self._geometry_marker(value)
        geometry_markers[name] = marker
        if name in self._geometry_markers and self._geometry_markers[name] != marker:
          reasons.append(f"{name} changed the token geometry")
          if name in contract.auxiliary_geometry_inputs:
            record_step = False
          else:
            preserve_history = False
      allowed_kv_modes = contract.allowed_kv_modes
      if allowed_kv_modes is None:
        reason = self._default_kv_reason(inputs, kv_mode)
        if reason is not None:
          reasons.append(reason)
      else:
        if kv_mode not in allowed_kv_modes:
          raise self._error(f"unknown kv_cache_mode={kv_mode!r}; expected {allowed_kv_modes}.")
        if kv_mode == "extract":
          self._kv_extracted = False
          self._kv_cache_ref = None
          self._kv_needs_refresh = True
        if kv_mode in contract.force_compute_kv_modes:
          reasons.append(f"kv_cache_mode={kv_mode} must populate caller-owned KV state")
          preserve_history = False
          if kv_mode in contract.auxiliary_kv_modes:
            record_step = False
        if kv_mode == "cached":
          reason = self._default_kv_reason(inputs, kv_mode)
          if reason is not None:
            reasons.append(reason)
      self.cursor = BlockCursor(
        force_compute_reason="; ".join(reasons) or None,
        record_step=record_step,
        preserve_history=preserve_history,
      )
      self.cursor.metadata["kv_mode"] = kv_mode
      self.cursor.metadata["geometry_markers"] = geometry_markers
      if not getattr(self.cache_config, "_separate_cfg_explicit", True):
        self.cursor.metadata["cfg_cadence_timestep"] = self._timestep_key(inputs.get("timestep"))
      if kv_mode == "cached":
        self.cursor.metadata["kv_cache_ref"] = self._reference(inputs["kv_cache"])
      if self.cursor.record_step or (reasons and not preserve_history):
        # Also snapshot passes that do not advance step counters but clear residual history
        # (`record_step=False, preserve_history=False`), so an exception can restore them.
        context = self.context_manager.get_context(self.context_name)
        snap = snapshot_pass_state(context)
        if snap is not None:
          self._pass_snapshot = (context, snap)
        self._pass_coordinator_state = (
          self._kv_extracted,
          self._kv_cache_ref,
          self._kv_needs_refresh,
          self._last_kv_mode,
          dict(self._geometry_markers),
          dict(self._skip_signatures),
          self._skip_decision_index,
        )
      if reasons and not preserve_history:
        self._clear_residual_history()
      if reasons:
        self.total_forced_compute_passes += 1
    except BaseException:
      self.abort_pass()
      raise

  def _set_context(self) -> None:
    self.context_manager.set_context(self.context_name)

  def _activate_context(self) -> None:
    self.context_manager.activate_context(self.context_name)

  @torch.compiler.disable
  def _cache_process_group(self):
    """Resolve the branch MP process group for cache-dit CFG parallelism.

    Only takes over when `cfg_size == 2` and `_flat_mesh` is initialized (non-None).
    Foreign metadata without `_flat_mesh` and uninitialized `ParallelismConfig`
    instances return `None` here and keep the caller's existing `similarity` path.

    :returns: The branch MP process group when `_flat_mesh` spans multiple ranks,
      otherwise `None`.
    """
    config = getattr(self.transformer, "_parallelism_config", None)
    mesh = getattr(config, "_flat_mesh", None)
    if getattr(config, "cfg_size", None) == 2 and mesh is not None and mesh.size() > 1:
      return mesh.get_group()
    return None

  @torch.compiler.disable
  def _is_parallelized(self) -> bool:
    """Return whether similarity statistics participate in collective reduction.

    Unlike v1, when `_flat_mesh` is missing or not yet initialized this keeps v2's
    pre-existing formula so downstream-patched `similarity` methods or explicit
    `comm_group` settings are not silently switched to local-only decisions.

    :returns: `False` for pure CFG branches (one rank per branch) so no collective
      runs; otherwise `True` when parallel execution or `world_size > 1` applies.
    """
    config = getattr(self.transformer, "_parallelism_config", None)
    if getattr(config, "cfg_size", None) == 2 and getattr(config, "_flat_mesh", None) is not None:
      # Only route pure CFG (size-1 `_flat_mesh`) to no-collective local similarity.
      # With a branch MP group, `process_group` routes `can_cache` to subgroup reduction
      # (`cfg_parallel_similarity` for DBCache, `seacache_cfg_parallel_similarity` for SeaCache).
      return self._cache_process_group() is not None
    return bool(
      getattr(self.transformer, "_is_parallelized", False)
      or (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1))

  def _fn_residual(self, original, current):
    return get_fn_residual(self.blocks, original, current)

  @staticmethod
  def _residual_baseline_version(tensor) -> Optional[int]:
    """Return a baseline tensor's version counter, or `None` when untracked.

    Inference tensors do not track version counters and raise on `_version` access.

    :param tensor: Candidate residual baseline tensor (may be `None`).
    :returns: The tensor `_version` for tracked tensors, otherwise `None`.
    """
    if isinstance(tensor, torch.Tensor) and not torch.is_inference(tensor):
      return tensor._version
    return None

  def _assert_residual_baseline_unchanged(self, stream_label: str, tensor,
                                          expected_version: Optional[int]) -> None:
    """Fail closed if a saved residual baseline tensor was mutated in place.

    :param stream_label: Stream name reported in the error message.
    :param tensor: Saved residual baseline tensor captured before the blocks ran.
    :param expected_version: Version counter recorded when the baseline was captured.
      `None` (for example, inference tensors) skips the check.
    :raises RuntimeError: When the baseline tensor's version counter has changed.
    """
    if expected_version is None:
      return
    current_version = self._residual_baseline_version(tensor)
    if current_version != expected_version:
      raise self._error(
        f"{stream_label} residual baseline tensor was mutated in place while computing "
        f"residuals (tensor version {expected_version} -> {current_version}); DBCache v2 "
        "residual caching requires out-of-place updates on residual baseline tensors. "
        "Disable cache or update the block to modify its streams out of place.")

  def _assert_mn_block_baseline_unchanged(self) -> None:
    """Reject an Mn block that mutated `fn_hidden` or `fn_encoder` inside its own forward.

    Comparing versions between a block's dispatch entry and finish (until `bn_stored` ends
    the Mn baseline window) scopes the guard to block-internal mutations; loop-level stream
    updates between blocks keep their existing replay-transport handling (`_assert_transport`).

    :raises RuntimeError: When an Mn block mutated a residual baseline in place.
    """
    cursor = self.cursor
    if not cursor.record_step or not cursor.preserve_history or cursor.bn_stored:
      return
    entry_versions = cursor.metadata.get("mn_block_entry_versions")
    if entry_versions is None:
      return
    self._assert_residual_baseline_unchanged("hidden_states", cursor.fn_hidden, entry_versions[0])
    if cursor.fn_encoder is not None:
      self._assert_residual_baseline_unchanged("encoder_hidden_states", cursor.fn_encoder,
                                               entry_versions[1])

  def _record_output(self, hidden, encoder) -> None:
    self.cursor.last_hidden = hidden
    self.cursor.last_encoder = encoder

  def _store_fn(self, residual, hidden) -> None:
    prefix = f"{self.blocks_name}_Fn_residual"
    self.context_manager.set_Fn_buffer(residual, prefix=prefix)
    if self.context_manager.is_l1_diff_enabled():
      self.context_manager.set_Fn_buffer(hidden, f"{self.blocks_name}_Fn_hidden_states")

  def _store_bn(self, hidden, encoder) -> None:
    cursor = self.cursor
    if cursor.bn_stored or not cursor.record_step or not cursor.preserve_history:
      return
    if hidden is None or cursor.fn_hidden is None:
      raise self._error("cannot store the Mn boundary before both Fn and Mn outputs exist.")

    hidden = hidden.contiguous()
    if self.forward_pattern in (ForwardPattern.Pattern_3, ForwardPattern.Pattern_4,
                                ForwardPattern.Pattern_5):
      residual = hidden - cursor.fn_hidden.to(hidden.device)
    else:
      residual = hidden - cursor.fn_hidden
    prefix = (f"{self.blocks_name}_Bn_residual" if self.context_manager.is_cache_residual() else
              f"{self.blocks_name}_Bn_hidden_states")
    self.context_manager.set_Bn_buffer(
      residual if self.context_manager.is_cache_residual() else hidden, prefix=prefix)

    if encoder is not None and cursor.fn_encoder is not None:
      encoder = encoder.contiguous()
      encoder_residual = encoder - cursor.fn_encoder
      encoder_prefix = (f"{self.blocks_name}_Bn_residual"
                        if self.context_manager.is_encoder_cache_residual() else
                        f"{self.blocks_name}_Bn_hidden_states")
      self.context_manager.set_Bn_encoder_buffer(
        encoder_residual if self.context_manager.is_encoder_cache_residual() else encoder,
        prefix=encoder_prefix,
      )
    cursor.bn_stored = True

  def _decide(self, call: BlockCall, output, hidden, encoder):
    cursor = self.cursor
    cursor.fn_hidden = hidden
    cursor.fn_encoder = encoder
    if cursor.record_step and cursor.preserve_history:
      self._assert_residual_baseline_unchanged(
        "hidden_states", cursor.original_hidden,
        cursor.metadata.get("original_hidden_baseline_version"))
    residual = self._fn_residual(cursor.original_hidden, hidden)
    if cursor.record_step:
      self.context_manager.mark_step_begin()
      if self.cache_config.enable_separate_cfg:
        # `is_separate_cfg_step()` reads the step counter that `mark_step_begin()` just advanced, so
        # this has to run after the advance to label the branch this pass actually executes in.
        context = self.context_manager.get_context(self.context_name)
        cursor.cfg_branch = context.is_separate_cfg_step()
    cursor.decision_calls += 1
    cursor.metadata["decision_index"] = call.index
    self.total_decision_calls += 1
    can_use_cache = False
    if cursor.record_step and cursor.preserve_history and cursor.force_compute_reason is None:
      can_use_cache = self.context_manager.can_cache(
        hidden if self.context_manager.is_l1_diff_enabled() else residual,
        parallelized=self._is_parallelized(),
        process_group=self._cache_process_group(),
        prefix=(f"{self.blocks_name}_Fn_hidden_states" if self.context_manager.is_l1_diff_enabled()
                else f"{self.blocks_name}_Fn_residual"),
      )

    if not can_use_cache:
      cursor.phase = "computing"
      if cursor.record_step and cursor.preserve_history:
        self._store_fn(residual, hidden)
        if call.index == self.store_index:
          self._store_bn(hidden, encoder)
      return output

    cursor.cache_hit = True
    cursor.phase = "skipping"
    self.context_manager.add_cached_step()
    if call.index >= self.store_index:
      return self._apply_cached(call, output, hidden, encoder)
    cursor.fn_hidden, cursor.fn_encoder = self._track_transport(hidden, encoder, "fn_versions")
    if cursor.fn_hidden is not hidden or cursor.fn_encoder is not encoder:
      self._record_output(cursor.fn_hidden, cursor.fn_encoder)
      return self.contract.make_output(cursor.fn_hidden, cursor.fn_encoder, call)
    return output

  @property
  def _transports_encoder(self) -> bool:
    return not self.forward_pattern.Forward_H_only and not self.forward_pattern.Return_H_Only

  def _track_transport(self, hidden, encoder, key):
    # Inference tensors have no version counter. Only on hits, give the loop
    # a versioned tensor at each replay boundary. The same object then passes
    # through every skipped block, with no per-block copies or device syncs.
    def versioned(tensor):
      if isinstance(tensor, torch.Tensor) and torch.is_inference(tensor):
        with torch.inference_mode(False), torch.no_grad():
          return tensor.clone()
      return tensor

    hidden = versioned(hidden)
    if self._transports_encoder:
      encoder = versioned(encoder)
    self.cursor.metadata[key] = self._stream_versions(hidden, encoder)
    return hidden, encoder

  def _stream_versions(self, hidden, encoder) -> tuple:
    encoder_version = getattr(encoder, "_version", None) if self._transports_encoder else None
    return getattr(hidden, "_version", None), encoder_version

  def _assert_transport(self, hidden, encoder, expected_hidden, expected_encoder) -> None:
    cursor = self.cursor
    if hidden is not expected_hidden:
      raise self._error(f"the loop transformed hidden_states around block {cursor.last_index}; "
                        "cached identity replay cannot preserve that side effect.")
    if self._transports_encoder and expected_encoder is not None and encoder is not expected_encoder:
      raise self._error(f"the loop transformed encoder_hidden_states around block "
                        f"{cursor.last_index}; cached identity replay is unsafe.")
    versions_key = None
    if expected_hidden is cursor.fn_hidden:
      versions_key = "fn_versions"
    elif expected_hidden is cursor.skip_hidden:
      versions_key = "skip_versions"
    expected_versions = cursor.metadata.get(versions_key) if versions_key else None
    if (expected_versions is not None
        and self._stream_versions(hidden, encoder) != expected_versions):
      raise self._error(f"the loop mutated a cached stream in place around block "
                        f"{cursor.last_index}; cached identity replay is unsafe.")

  def _apply_cached(self, call: BlockCall, output, hidden, encoder):
    cursor = self.cursor
    if cursor.apply_cache_calls:
      raise self._error("apply_cache was requested more than once in one cache-hit pass.")
    self._assert_transport(hidden, encoder, cursor.fn_hidden, cursor.fn_encoder)
    prefix = (f"{self.blocks_name}_Bn_residual" if self.context_manager.is_cache_residual() else
              f"{self.blocks_name}_Bn_hidden_states")
    encoder_prefix = (f"{self.blocks_name}_Bn_residual"
                      if self.context_manager.is_encoder_cache_residual() else
                      f"{self.blocks_name}_Bn_hidden_states")
    encoder_for_cache = (cursor.fn_encoder if self.forward_pattern
                         in (ForwardPattern.Pattern_4, ForwardPattern.Pattern_5) else encoder)
    hidden, encoder = self.context_manager.apply_cache(hidden,
                                                       encoder_for_cache,
                                                       prefix=prefix,
                                                       encoder_prefix=encoder_prefix)
    cursor.apply_cache_calls = 1
    self.total_apply_cache_calls += 1
    if call.index < self.num_blocks - 1:
      hidden, encoder = self._track_transport(hidden, encoder, "skip_versions")
    cursor.skip_hidden = hidden
    cursor.skip_encoder = encoder
    self._record_output(hidden, encoder)
    return self.contract.make_output(hidden, encoder, call)

  def _prepare_dispatch(self, call: BlockCall, args, kwargs):
    """Run all pre-compute scheduling and return either a cached output or compute arguments."""
    cursor = self.cursor
    if not cursor.active:
      raise self._error("block dispatch occurred without an active transformer pass.")
    self._activate_context()
    if call.index in cursor.seen_indices or call.index <= cursor.last_index:
      raise self._error(f"out-of-order or reentrant block index {call.index} after "
                        f"{cursor.last_index}.")
    if call.index > self.store_index and cursor.decision_calls == 0:
      raise self._error(f"block {call.index} crossed the Mn/Bn boundary before the Fn decision.")

    if cursor.calls == 0 and call.index != 0:
      raise self._error(f"the first dispatched block is {call.index}, not 0; the Fn probe cannot "
                        "be reconstructed from a partial prefix.")
    if (cursor.phase == "prefix" and call.index > self.fn_index
        and not self.contract.allow_conditional_skips):
      raise self._error(f"block {call.index} crossed the Fn boundary {self.fn_index} before a "
                        "decision; model control flow bypassed the probe boundary.")

    hidden, encoder = self.contract.bind(call, args, kwargs)
    self.contract.validate_readonly(call, args, kwargs, cursor)
    cursor.calls += 1
    self.total_dispatch_calls += 1
    cursor.seen_indices.append(call.index)
    if cursor.calls == 1:
      self._activate_context()
      cursor.original_hidden = hidden
      cursor.original_encoder = encoder
      cursor.metadata["original_hidden_baseline_version"] = self._residual_baseline_version(
        cursor.original_hidden)

    if cursor.phase == "skipping":
      if cursor.apply_cache_calls == 0:
        self._assert_transport(hidden, encoder, cursor.fn_hidden, cursor.fn_encoder)
        output = self._apply_cached(call, None, hidden, encoder)
        if call.index <= self.store_index:
          cursor.last_index = call.index
          return True, output, None, None, None
        args, kwargs = self.contract.replace(call, args, kwargs, cursor.skip_hidden,
                                             cursor.skip_encoder)
      else:
        self._assert_transport(hidden, encoder, cursor.skip_hidden, cursor.skip_encoder)
        if call.index <= self.store_index:
          cursor.last_index = call.index
          self._record_output(cursor.skip_hidden, cursor.skip_encoder)
          return True, self.contract.make_output(cursor.skip_hidden, cursor.skip_encoder,
                                                 call), None, None, None
        args, kwargs = self.contract.replace(call, args, kwargs, cursor.skip_hidden,
                                             cursor.skip_encoder)
      cursor.phase = "tailing"

    if cursor.phase == "computing" and not cursor.bn_stored and call.index > self.store_index:
      self._store_bn(hidden, encoder)

    if cursor.phase == "tailing" and self.forward_pattern == ForwardPattern.Pattern_2:
      args, kwargs = self.contract.replace(call, args, kwargs, hidden, cursor.skip_encoder)

    if cursor.phase == "computing" and call.index > self.fn_index and not cursor.bn_stored:
      cursor.metadata["mn_block_entry_versions"] = (
        self._residual_baseline_version(cursor.fn_hidden),
        self._residual_baseline_version(cursor.fn_encoder),
      )

    return False, None, args, kwargs, encoder

  def _finish_dispatch(self, call: BlockCall, output, encoder):
    """Record one computed block output and return its possibly cache-reconstructed result."""
    cursor = self.cursor
    cursor.compute_calls += 1
    self.total_compute_calls += 1
    hidden_out, encoder_out = self.contract.split_output(output, encoder, call)
    self._record_output(hidden_out, encoder_out)

    if cursor.phase == "prefix" and call.index >= self.fn_index:
      output = self._decide(call, output, hidden_out, encoder_out)
    elif cursor.phase == "computing":
      if call.index > self.fn_index:
        self._assert_mn_block_baseline_unchanged()
      if call.index == self.store_index:
        self._store_bn(hidden_out, encoder_out)
    cursor.last_index = call.index
    return output

  def _validate_skip_signature(self) -> None:
    if not self.cursor.record_step:
      return
    cursor = self.cursor
    decision_index = cursor.metadata.get("decision_index")
    if self._skip_decision_index is not None and self._skip_decision_index != decision_index:
      raise self._error(
        f"the Fn decision moved from block {self._skip_decision_index} to "
        f"{decision_index} across conditional skip branches; reduce Fn_compute_blocks "
        "so every branch probes the same physical block.")
    self._skip_decision_index = decision_index
    signature = (tuple(cursor.seen_indices), decision_index)
    previous = self._skip_signatures.get(cursor.cfg_branch)
    if previous is not None and previous != signature:
      cfg_hint = (" Enable enable_separate_cfg so conditional and unconditional branches keep "
                  "independent signatures."
                  if self.contract.allow_conditional_skips and cursor.cfg_branch is None else "")
      raise self._error(
        f"conditional skip signature changed within CFG branch {cursor.cfg_branch}: "
        f"{previous} -> {signature}; residual histories would be incomparable.{cfg_hint}")
    self._skip_signatures[cursor.cfg_branch] = signature

  @staticmethod
  def _timestep_key(value):
    """Build a comparable marker for `timestep` without reading across model assumptions.

    NaN values return None so they never look like a constant stream; infinities are kept as
    comparable markers. Scalars and small tensors normalize to numeric tuples, though different
    dtypes/rounding (e.g. float32 tensor vs python float) may compare unequal, which only splits
    runs conservatively. Exotic tensors (meta/Fake/sparse/fp8) that fail conversion return None
    so optional cadence observation never introduces a new forward failure.

    :param value: Raw `timestep` entry from the transformer forward arguments.
    :returns: Tuple of numeric elements for equality comparison, or None to skip tracking.
    """
    try:
      if isinstance(value, bool):
        return None
      if isinstance(value, (int, float)):
        number = float(value)
        return None if number != number else (number, )
      if not isinstance(value, torch.Tensor):
        return None
      if value.numel() == 0 or value.numel() > 256:
        return None
      values = tuple(value.detach().to("cpu").reshape(-1).tolist())
      for item in values:
        if isinstance(item, float) and item != item:
          return None
      return values
    except Exception:  # noqa: BLE001 - observation must never break the model's forward
      return None

  def _update_cfg_cadence(self) -> None:
    """Check inferred separate-CFG step cadence on completed nominal step-recorded passes.

    Only runs when `enable_separate_cfg` was inferred (None on entry at `enable_cache`), never
    overrides or warns on an explicit caller setting. Uses `transformer_executed_steps` lockstep
    so auxiliary/refresh boundaries resync cleanly. Runs and runs adjacent to untracked
    auxiliary/KV passes are marked untrusted and skipped at close; persistent mismatches are
    still caught on subsequent clean runs.

    :raises RuntimeError: When a trusted run proves an inferred CFG cadence mismatch.
    """
    # Missing marker means a foreign/unmanaged config object: keep the guard off (fail-safe).
    if getattr(self.cache_config, "_separate_cfg_explicit", True):
      self._cfg_cadence_state = None
      self._cfg_cadence_after_gap = False
      return
    cursor = self.cursor
    if not cursor.record_step:
      self._cfg_cadence_after_gap = True
      if self._cfg_cadence_state is not None:
        self._cfg_cadence_state["trusted"] = False
      return
    kv_mode = cursor.metadata.get("kv_mode")
    t_key = cursor.metadata.get("cfg_cadence_timestep")
    if kv_mode is not None or t_key is None:
      self._cfg_cadence_after_gap = True
      self._cfg_cadence_state = None
      return

    separate_cfg = bool(self.cache_config.enable_separate_cfg)
    context = self.context_manager.get_context(self.context_name)
    t_steps = context.transformer_executed_steps
    was_after_gap = self._cfg_cadence_after_gap
    state = self._cfg_cadence_state
    continuous = (state is not None and state["separate_cfg"] == separate_cfg
                  and t_steps == state["t_steps"] + 1)
    if not continuous:
      self._cfg_cadence_state = {
        "t_key": t_key,
        "count": 1,
        "trusted": not was_after_gap,
        "separate_cfg": separate_cfg,
        "t_steps": t_steps,
      }
      self._cfg_cadence_after_gap = False
      return

    if t_key == state["t_key"]:
      state["count"] += 1
      if state["count"] >= 3:
        self._cfg_cadence_state["trusted"] = False
      state["t_steps"] = t_steps
      self._cfg_cadence_after_gap = False
      return

    error_kind = None
    if state["trusted"]:
      if separate_cfg and state["count"] == 1:
        error_kind = "single_call"
      elif not separate_cfg and state["count"] >= 2:
        error_kind = "paired_calls"
    if error_kind is None:
      self._cfg_cadence_state = {
        "t_key": t_key,
        "count": 1,
        "trusted": not was_after_gap,
        "separate_cfg": separate_cfg,
        "t_steps": t_steps,
      }
      self._cfg_cadence_after_gap = False
      return

    count = state["count"]
    prev_label = state["t_key"][0] if len(state["t_key"]) == 1 else state["t_key"][:4]
    next_label = t_key[0] if len(t_key) == 1 else t_key[:4]
    self._cfg_cadence_state = None
    self._cfg_cadence_after_gap = True
    self.abort_pass()
    if error_kind == "single_call":
      raise self._error(
        "enable_separate_cfg was inferred (not explicitly set in DBCacheConfig), but timestep "
        f"{prev_label} ran only {count} recorded transformer pass(es) before advancing to "
        f"timestep {next_label}; separate-CFG branch parity would alternate across denoising "
        "steps. Set enable_separate_cfg=False in DBCacheConfig (or enable CFG so each denoising "
        "step runs separate cond/uncond forwards). If this cadence is intentional, pass "
        "enable_separate_cfg explicitly.")
    raise self._error(
      "enable_separate_cfg was inferred (not explicitly set in DBCacheConfig), but timestep "
      f"{prev_label} ran for {count} recorded transformer passes before advancing to timestep "
      f"{next_label}, which looks like separate sequential CFG calls; with "
      "enable_separate_cfg=False logical steps advance on every call and cond/uncond residuals "
      "mix. Set enable_separate_cfg=True in DBCacheConfig (or has_separate_cfg=True on "
      "BlockAdapter). If this cadence is intentional, pass enable_separate_cfg explicitly.")

  def finish(self) -> None:
    """Close the current pass and reject an incomplete cache state transition."""
    cursor = self.cursor
    if not cursor.active:
      return
    if cursor.calls == 0:
      cursor.active = False
      # Keep _pass_snapshot until the installer closes all stacks (or the next begin/abort).
      self._cfg_cadence_state = None
      self._cfg_cadence_after_gap = True
      return
    if cursor.decision_calls != 1:
      raise self._error(f"the pass reached the Fn decision {cursor.decision_calls} times; "
                        f"expected exactly once (last block index {cursor.last_index}).")
    if cursor.cache_hit and cursor.apply_cache_calls != 1:
      raise self._error("a cache hit never injected its reconstructed Mn output; the model's "
                        "control flow bypassed every remaining block.")
    # Run cadence check before skip-signature bookkeeping so an abort rolls back context state
    # before this pass mutates _skip_signatures / _skip_decision_index.
    self._update_cfg_cadence()
    self._validate_skip_signature()
    if not cursor.cache_hit and not cursor.bn_stored:
      self._activate_context()
      self._store_bn(cursor.last_hidden, cursor.last_encoder)
    if cursor.metadata.get("kv_mode") == "extract":
      self._kv_extracted = True
      self._kv_cache_ref = None
      self._kv_needs_refresh = True
    elif cursor.metadata.get("kv_mode") == "cached":
      self._kv_cache_ref = cursor.metadata["kv_cache_ref"]
      self._kv_needs_refresh = False
    self._geometry_markers.update(cursor.metadata["geometry_markers"])
    if self.contract.refresh_on_mode_transition:
      self._last_kv_mode = cursor.metadata.get("kv_mode")
    cursor.phase = "done"
    cursor.active = False
    # Keep _pass_snapshot open so a sibling stack's failing finish() can roll back this
    # already-finished stack too; the installer releases all snapshots once every stack commits.
    for name in ("original_hidden", "original_encoder", "fn_hidden", "fn_encoder", "last_hidden",
                 "last_encoder", "skip_hidden", "skip_encoder"):
      setattr(cursor, name, None)


@torch.compiler.disable
def prepare_block_dispatch(handle: BlockDispatchHandle, args, kwargs):
  """Run v2 scheduling for one block call without tracing its Python state into Dynamo."""
  return handle.coordinator._prepare_dispatch(handle.record, args, kwargs)


@torch.compiler.disable
def finish_block_dispatch(handle: BlockDispatchHandle, output, encoder):
  """Finalize one computed block output outside the compiled block region."""
  return handle.coordinator._finish_dispatch(handle.record, output, encoder)
