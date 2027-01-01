"""Install and release per-block cache dispatchers without replacing transformer.forward."""

import contextlib
import functools
import inspect
import threading
import weakref
from typing import Any, Iterator, Optional

import torch

from ...logger import init_logger
from ...normalization.guards import validate_normalization_record, validate_surface_compatibility
from ...normalization.records import InstrumentationRecord
from .contracts import BlockCall
from .coordinator import (
  BlockCoordinator,
  BlockDispatchHandle,
  finish_block_dispatch,
  prepare_block_dispatch,
)

logger = init_logger(__name__)


def _block_forward_attribute(block: torch.nn.Module) -> str:
  """Return the attribute cache v2 owns for ``block`` (``_old_forward`` under offload).

  :param block: Block module to inspect.
  :returns: ``"_old_forward"`` when an accelerate-style pre-forward hook wraps ``_old_forward``,
    else ``"forward"``.
  """
  hook = getattr(block, "_hf_hook", None)
  if getattr(hook, "pre_forward", None) is not None and getattr(block, "_old_forward",
                                                                None) is not None:
    return "_old_forward"
  return "forward"


def _record_detached(record: BlockCall) -> bool:
  """Return whether an owned block attribute or outer ``block.forward`` left its wrapper.

  :param record: Block call record created by the installer.
  :returns: ``True`` if the block would no longer call ``record.wrapper``.
  """
  block = record.block
  if block.__dict__.get(record.attribute) is not record.wrapper:
    return True
  if record.outer_forward is not None and block.__dict__.get("forward") is not record.outer_forward:
    return True
  return False


def _callable_fullgraph(fn: Any) -> bool:
  """Whether a callable carries a `fullgraph=True` Dynamo context in its closure.

  `torch.compile(module.forward, fullgraph=True)` returns a plain function whose closure holds the
  `OptimizeContext`; neither `dynamo_ctx` nor `_compiled_call_impl` exists on the module in that
  spelling.

  :param fn: Callable to inspect.
  :returns: Whether the callable wraps a full-graph compile.
  """

  pending = [fn]
  seen: set = set()
  while pending:
    current = pending.pop()
    if current is None or id(current) in seen:
      continue
    seen.add(id(current))
    for cell in getattr(current, "__closure__", None) or ():
      try:
        contents = cell.cell_contents
      except ValueError:
        continue
      if (type(contents).__name__ in ("OptimizeContext", "_TorchDynamoContext")
          and getattr(contents, "fullgraph", False) is True):
        return True
    for attribute in ("__wrapped__", "__func__", "func"):
      nested = getattr(current, attribute, None)
      if nested is not None and nested is not current:
        pending.append(nested)
  return False


def _compiled_fullgraph(module: torch.nn.Module) -> bool:
  """Whether the module was already compiled with `fullgraph=True`.

  Both spellings leave a readable trace: `torch.compile(module)` returns an `OptimizedModule` whose
  `dynamo_ctx` carries the flag, `module.compile(...)` binds a call implementation whose closure
  holds the same context, and `module.forward = torch.compile(module.forward, ...)` puts the
  context in the instance `forward` function's closure. Reading them here is what turns a
  trace-time failure into a message that names the cause.

  :param module: Transformer (or block) to inspect, possibly an `OptimizedModule`.
  :returns: Whether a full-graph compilation is in effect.
  """

  context = getattr(module, "dynamo_ctx", None)
  if context is not None and getattr(context, "fullgraph", False):
    return True

  compiled_call = module.__dict__.get("_compiled_call_impl")
  if _callable_fullgraph(compiled_call):
    return True
  instance_forward = module.__dict__.get("forward")
  if instance_forward is not None and _callable_fullgraph(instance_forward):
    return True
  bound_forward = getattr(module, "forward", None)
  return bound_forward is not None and _callable_fullgraph(bound_forward)


def _optimized_wrapper_of(module: torch.nn.Module) -> Optional[torch.nn.Module]:
  """The `OptimizedModule` wrapping this module, when the module itself is one.

  `torch.compile(module)` returns a new `OptimizedModule` and only marks the original with
  `_is_torch_compile`; the `fullgraph` flag lives on the wrapper. A caller who stores the wrapper
  back on the pipeline hands cache-dit the wrapper directly, which is what this reads -- scanning
  `gc.get_referrers` instead would depend on when the collector last ran.

  :param module: Module that may be an `OptimizedModule`.
  :returns: The wrapper, or None.
  """

  if getattr(module, "_orig_mod", None) is None:
    return None
  return module if _compiled_fullgraph(module) else None


def _iter_owner_modules(values: Any, depth: int = 2):
  """Yield modules nested in owner containers, limited to avoid walking whole model graphs."""

  if depth < 0:
    return
  if isinstance(values, torch.nn.Module):
    yield values
    return
  if isinstance(values, (list, tuple, set, frozenset)):
    for value in values:
      yield from _iter_owner_modules(value, depth - 1)
  elif isinstance(values, dict):
    for value in values.values():
      yield from _iter_owner_modules(value, depth - 1)


def _fullgraph_wrapper_on(owner: Any, module: torch.nn.Module) -> Optional[torch.nn.Module]:
  """A full-graph `OptimizedModule` an owner holds for this module, if any.

  :param owner: Pipeline or module whose attributes may hold the compiled wrapper.
  :param module: Module that may be wrapped by `torch.compile`.
  :returns: The wrapper, or None.
  """

  if owner is None or not hasattr(owner, "__dict__"):
    return None
  for value in vars(owner).values():
    for candidate in _iter_owner_modules(value):
      if (getattr(candidate, "_orig_mod", None) is module and _compiled_fullgraph(candidate)):
        return candidate
  return None


def _reject_fullgraph_compilation(transformer: torch.nn.Module,
                                  owner: Any = None,
                                  blocks: Optional[Any] = None) -> None:
  """Refuse a transformer or block compiled with `fullgraph=True` before the cache is enabled.

  v2 schedules every block from Python, which a full graph can not represent. The failure surfaces
  only when the graph is traced, as `Unsupported: Skip calling torch.compiler.disable()d function`
  -- after the dispatchers were already installed, and naming neither v2 nor the compile flag. A
  compile marker placed on the module before the first forward is caught at install time; compiling
  after the cache is already installed can only be reported by Dynamo while tracing.

  :param transformer: Transformer the cache is about to instrument.
  :param owner: Pipeline that may hold the compiled wrapper instead of the module.
  :param blocks: Optional iterable of block modules belonging to the transformer.
  :raises ValueError: When the transformer or a block is already compiled with `fullgraph=True`.
  """

  compiled = (_compiled_fullgraph(transformer) or _optimized_wrapper_of(transformer) is not None
              or _fullgraph_wrapper_on(owner, transformer) is not None)
  if compiled:
    raise ValueError(
      f"{transformer.__class__.__name__} is already compiled with fullgraph=True, which cache v2 "
      "can not support: every block is dispatched from Python, so the schedule needs a graph "
      "break. Use regional compile (`--compile-config 'transformer'`), whole-module "
      "`fullgraph=False`, or mode=v1.")
  if blocks:
    names = {id(module): name for name, module in transformer.named_modules()}
    for block in blocks:
      if (not isinstance(block, torch.nn.Module) or block is transformer):
        continue
      if _compiled_fullgraph(block) or _optimized_wrapper_of(block) is not None:
        name = names.get(id(block), block.__class__.__name__)
        raise ValueError(
          f"block '{name}' of {transformer.__class__.__name__} is already compiled with "
          "fullgraph=True, which cache v2 can not support: every block is dispatched from "
          "Python, so the schedule needs a graph break. Compile blocks with fullgraph=False "
          "(or disable regional full-graph compile via `--disable-compile-repeated-blocks`), or "
          "use mode=v1.")


def _reject_unexpected_v1_patch(transformer: torch.nn.Module, *, after_assembly: bool) -> None:
  """Refuse a transformer rewritten by a v1 lowering pass outside a parallel plan.

  Parallel planners apply their model's legacy PatchFunctor themselves and mark the transformer
  parallelized, so those rewrites are expected under v2. A transformer a v1 lowering pass rewrote
  without parallelism was shaped for the collapsed stack wrapper and must not silently enter v2.

  :param transformer: Transformer the cache is about to instrument or install on.
  :param after_assembly: Whether this runs at install time rather than at cache assembly.
  :raises ValueError: When the transformer carries an unexpected v1 rewrite marker.
  """

  if not getattr(transformer, "_is_patched", False):
    return
  if (getattr(transformer, "_is_parallelized", False)
      or getattr(transformer, "_parallelism_config", None) is not None):
    return
  stage = "was applied after cache assembly" if after_assembly else "has already rewritten this module"
  raise ValueError(f"cache v2 requires the stock transformer contract; a PatchFunctor {stage}. "
                   "Use a fresh model or mode=v1.")


class BlockDispatchInstaller:
  """Own all block wrappers and pass hooks for one transformer (cache v2 instrumentation)."""

  def __init__(self, block_adapter, transformer_index: int, contexts_kwargs, context_offset: int):
    self.block_adapter = block_adapter
    self.transformer = block_adapter.transformer[transformer_index]
    self.context_manager = block_adapter.pipe._context_manager
    self.coordinators: list[BlockCoordinator] = []
    self.records: list[BlockCall] = []
    self.installed = False
    self.released = False
    self._instrumentation_record = None
    self._forward_signature = None
    self._positional_names: list[str] = []
    self._calibration_local = threading.local()

    transformer = self.transformer
    _reject_unexpected_v1_patch(transformer, after_assembly=False)
    _reject_fullgraph_compilation(
      transformer,
      block_adapter.pipe,
      blocks=[block for stack in block_adapter.blocks[transformer_index] for block in stack])
    validate_surface_compatibility(block_adapter.v2_contract)
    validate_normalization_record(transformer, block_adapter.v2_contract)
    names = block_adapter.unique_blocks_name[transformer_index]
    switch_map = getattr(block_adapter, "_auto_v2_switch_inputs", {}) or {}
    switch_by_stack = switch_map.get(transformer_index, {}) if isinstance(switch_map, dict) else {}
    for stack_index, (blocks, blocks_name, pattern, context_name) in enumerate(
        zip(block_adapter.blocks[transformer_index], block_adapter.blocks_name[transformer_index],
            block_adapter.forward_pattern[transformer_index], names)):
      config = contexts_kwargs[context_offset + stack_index]["cache_config"]
      if config.mode != "v2":
        raise ValueError(f"cache v2 installer received mode={config.mode!r} for {context_name}.")
      self.coordinators.append(
        BlockCoordinator(
          transformer=transformer,
          blocks=blocks,
          blocks_name=blocks_name,
          context_name=context_name,
          context_manager=self.context_manager,
          cache_config=config,
          forward_pattern=pattern,
          contract=block_adapter.v2_contract,
          auto_switch_inputs=switch_by_stack.get(blocks_name, ()),
        ))

    self._pre_handle = transformer.register_forward_pre_hook(self._pre_forward, with_kwargs=True)
    self._post_handle = transformer.register_forward_hook(self._post_forward, always_call=True)

    transformer._context_manager = self.context_manager
    transformer._context_names = names
    transformer._cache_dit_cache_mode = "v2"
    transformer._cache_dit_v2_installer = self
    transformer._is_cached = True
    wired = block_adapter.pipe.__dict__.setdefault("_cache_dit_cached_transformers", [])
    if all(module is not transformer for module in wired):
      wired.append(transformer)
    logger.info(f"Cache V2 pending on {transformer.__class__.__name__}: "
                f"stacks={block_adapter.blocks_name[transformer_index]}, contexts={names}.")

  @contextlib.contextmanager
  def suspend_calibration(self) -> Iterator["BlockDispatchInstaller"]:
    """Suspend lazy installation and pass accounting for this installer on the current thread.

    A pending cache v2 installer is allowed to stay attached while a live calibration forward
    runs: the transformer keeps its pass hooks, but a suspended forward neither installs block
    dispatchers nor begins, finishes or aborts a cache pass. The context is re-entrant per thread;
    only the outermost exit owns the marker cleanup, so nested suspending callers restore the
    previous depth exactly. Depth and markers live in a per-installer `threading.local()`, so two
    threads never pop each other's markers.

    :returns: Context manager yielding this installer.
    :raises RuntimeError: On a normal exit that still has unclosed suspended forward markers.
    """
    local = self._calibration_local
    depth = getattr(local, "depth", 0)
    outermost = depth == 0
    if outermost:
      local.marker_base = len(getattr(local, "forward_suspended", None) or [])
    local.depth = depth + 1
    try:
      yield self
    except BaseException:
      # PyTorch skips an `always_call` post-hook for a `BaseException`, so the marker of the
      # interrupted forward is still on the stack here. Drop it and keep the original exception.
      self._end_suspension(local, depth, outermost)
      raise
    residual = self._end_suspension(local, depth, outermost)
    if residual:
      raise RuntimeError(
        f"cache v2 calibration suspension on {self.transformer.__class__.__name__} ended with "
        f"{residual} unclosed suspended forward marker(s): a suspended forward raised and its "
        "post-hook never unwound the marker, so the next real pass would reuse it. Propagate "
        "forward failures out of calibration instead of swallowing them.")

  def _suspended_markers(self) -> list[bool]:
    """Return the calling thread's per-forward suspension markers, created on first use.

    :returns: Marker stack owned by this installer for the calling thread.
    """
    local = self._calibration_local
    stack = getattr(local, "forward_suspended", None)
    if stack is None:
      stack = []
      local.forward_suspended = stack
    return stack

  def _end_suspension(self, local: threading.local, depth: int, outermost: bool) -> int:
    """Release one suspension level and drop the markers an interrupted forward left behind.

    :param local: Calling thread's calibration state.
    :param depth: Depth that was current before this level was entered.
    :param outermost: Whether this level is the outermost suspension on the thread.
    :returns: Number of residual markers removed by the outermost level, else zero.
    """
    local.depth = depth
    if local.depth < 0:
      raise RuntimeError(f"cache v2 calibration suspension depth went negative on "
                         f"{self.transformer.__class__.__name__}: previous depth {depth}.")
    if not outermost:
      return 0
    stack = getattr(local, "forward_suspended", None)
    base = getattr(local, "marker_base", 0)
    if not stack or len(stack) <= base:
      return 0
    residual = len(stack) - base
    del stack[base:]
    return residual

  def _capture_forward_signature(self) -> None:
    self._forward_signature = inspect.signature(self.transformer.forward)
    self._positional_names = [
      name for name, parameter in self._forward_signature.parameters.items()
      if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]

  def _inputs(self, args, kwargs) -> dict[str, Any]:
    if self._forward_signature is None:
      raise RuntimeError("cache v2 inputs requested before instrumentation was finalized.")
    if len(args) > len(self._positional_names):
      raise RuntimeError("cache v2 cannot map positional transformer inputs after an external "
                         "forward wrapper changed the signature; enable cache before offload.")
    inputs = dict(zip(self._positional_names, args))
    inputs.update(kwargs)
    return inputs

  @torch.compiler.disable
  def _pre_forward(self, module, args, kwargs) -> None:
    if self.released:
      raise RuntimeError("A released cache v2 installer was called by a remaining forward hook.")
    depth = getattr(self._calibration_local, "depth", 0)
    stack = self._suspended_markers()
    if depth == 0 and any(stack):
      raise RuntimeError("cache v2 installer refused a real forward while a suspended calibration "
                         "forward is still open on this thread; exit the suspension context "
                         "before the next real pass.")
    stack.append(depth > 0)
    if depth > 0:
      return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
      raise RuntimeError("cache v2 does not support CUDA Graph capture/replay; use regional "
                         "compile or torch.compile with fullgraph=False (mode='default'), or "
                         "mode=v1 for CUDA Graphs.")
    if not self.installed:
      self.install()
    inputs = self._inputs(args, kwargs)
    for coordinator in self.coordinators:
      coordinator.begin(inputs)

  @torch.compiler.disable
  def _post_forward(self, module, args, output) -> None:
    local = self._calibration_local
    stack = getattr(local, "forward_suspended", None) or []
    # A nested forward whose pre-hook never ran (an earlier root pre-hook raised) still gets this
    # `always_call` hook and pops the marker of the outer suspended forward. An empty stack inside
    # a suspension therefore still belongs to that suspended forward: fall back to the thread's
    # depth so a suspended post-hook never aborts, finishes or reports statistics.
    suspended = stack.pop() if stack else getattr(local, "depth", 0) > 0
    if suspended:
      # A suspended forward never installed, began or finished a pass, so it must not abort,
      # commit cached steps or emit zero-cache warnings either. `always_call` still delivers
      # `output=None` here for an ordinary Exception raised inside the suspended forward.
      return
    if output is None:
      # Called by PyTorch with `output=None` when pre-hooks or `forward` raised and this hook
      # has `always_call=True`. Commit nothing from an incomplete pass.
      for coordinator in self.coordinators:
        coordinator.abort_pass()
      return
    try:
      for coordinator in self.coordinators:
        coordinator.finish()
    except BaseException:
      # `always_call` hooks are not re-entered when a post-hook itself raises: abort every
      # stack so sibling passes on this transformer never keep open snapshots or cursors.
      # Snapshots are only released once every stack's finish() succeeds, so stacks that
      # finished earlier in the loop are rolled back to the same pre-pass state as well.
      for coordinator in self.coordinators:
        coordinator.abort_pass(rollback_committed=True)
      raise
    for coordinator in self.coordinators:
      coordinator._pass_snapshot = None
      coordinator._pass_coordinator_state = None
    if self.context_manager.persistent_context and self.context_manager.is_pre_refreshed():
      from ..cache_adapters.cache_adapter import CachedAdapter

      CachedAdapter.apply_stats_hooks(self.block_adapter)
      CachedAdapter._warn_zero_cache(self.block_adapter,
                                     self.context_manager,
                                     only_when_run_finished=True)

  @torch.compiler.disable
  def install(self) -> None:
    """Validate the final normalized surface and wrap current block callables."""
    if self.installed:
      return
    if self.released:
      raise RuntimeError("A released cache v2 installer cannot be installed again.")
    if any(getattr(self._calibration_local, "forward_suspended", None) or []):
      raise RuntimeError("cache v2 installer cannot install while a suspended calibration forward "
                         "is in flight on this thread.")
    try:
      _reject_unexpected_v1_patch(self.transformer, after_assembly=True)
      _reject_fullgraph_compilation(
        self.transformer,
        self.block_adapter.pipe,
        blocks=[block for coordinator in self.coordinators for block in coordinator.blocks])
      validate_surface_compatibility(self.block_adapter.v2_contract)
      validate_normalization_record(self.transformer, self.block_adapter.v2_contract)
      self._capture_forward_signature()
      for coordinator in self.coordinators:
        coordinator.validate_parallel()
        if len({id(block) for block in coordinator.blocks}) != len(coordinator.blocks):
          raise ValueError(
            f"cache v2 stack '{coordinator.blocks_name}' contains duplicate modules.")
        for index, block in enumerate(coordinator.blocks):
          attribute = _block_forward_attribute(block)
          original = getattr(block, attribute)
          record = BlockCall(
            block=block,
            index=index,
            original_forward=original,
            signature=inspect.signature(original),
            had_instance_forward=attribute in block.__dict__,
            attribute=attribute,
            outer_forward=(getattr(block, "forward", None) if attribute != "forward" else None),
          )

          record.wrapper = self._build_block_wrapper(coordinator, record, original)
          setattr(block, attribute, record.wrapper)
          block.__dict__["_cache_dit_v2_installer_ref"] = weakref.ref(self)
          self.records.append(record)
      normalized = getattr(self.block_adapter.v2_contract, "normalized_surface", None)
      surface_id = normalized.surface_id if normalized is not None else "stock"
      self._instrumentation_record = InstrumentationRecord(mode="v2",
                                                           surface_id=surface_id,
                                                           installer_generation=1)
      self.transformer._cache_dit_instrumentation = self._instrumentation_record
      self.installed = True
      self.transformer._cache_dit_v2_installed = True
      logger.info(f"Cache V2 active on {self.transformer.__class__.__name__}: "
                  f"{len(self.records)} block dispatcher(s) installed.")
    except BaseException:
      self.release()
      from ..cache_adapters.cache_adapter import CachedAdapter

      CachedAdapter.maybe_release_hooks(self.block_adapter)
      raise

  @staticmethod
  def _build_block_wrapper(coordinator: BlockCoordinator, record: BlockCall, original: Any) -> Any:
    """Build one dispatcher callable wrapping ``original`` for an owned ``record``.

    :param coordinator: Coordinator that schedules the wrapped block.
    :param record: Owned block call record shared with ``coordinator``.
    :param original: Callable to invoke on compute passes.
    :returns: A partial dispatcher wrapping ``original``.
    """
    handle = BlockDispatchHandle(coordinator, record)

    def dispatch(*args, _cache_dit_handle=handle, _cache_dit_forward=original, **kwargs):
      skip, cached, compute_args, compute_kwargs, encoder = prepare_block_dispatch(
        _cache_dit_handle, args, kwargs)
      if skip:
        return cached
      output = _cache_dit_forward(*compute_args, **compute_kwargs)
      return finish_block_dispatch(_cache_dit_handle, output, encoder)

    wrapped = functools.partial(dispatch)
    functools.update_wrapper(wrapped, original)
    wrapped.__signature__ = inspect.signature(original)
    return wrapped

  @torch.compiler.disable
  def replace_block_forward(self, block: torch.nn.Module, new_forward: Any) -> Any:
    """Replace an installed block's underlying forward while keeping its v2 dispatcher.

    The ``BlockCall`` identity and coordinator linkage stay unchanged so cache scheduling,
    release(), and normalization baseline digests keep working. ``new_forward`` must preserve
    the block's output structure contract.

    :param block: Installed block whose underlying forward should be replaced.
    :param new_forward: Replacement callable to wrap in the dispatcher (e.g. a bound method or
      ``functools.partial`` of ``block``; must not be another module's bound method).
    :returns: The previous pre-dispatch ``record.original_forward`` callable.
    """
    if not self.installed or self.released:
      raise RuntimeError(
        "replace_block_forward requires an installed, unreleased cache v2 installer.")
    record = next((r for r in reversed(self.records) if r.block is block), None)
    coordinator = next((c for c in self.coordinators if any(b is block for b in c.blocks)), None)
    if record is None or coordinator is None:
      raise ValueError(f"Block {type(block).__name__} is not managed by this cache v2 installer.")
    if _record_detached(record):
      raise RuntimeError(
        f"{type(block).__name__} block forward was rewritten outside cache v2; use "
        "enable_cache(..., quantize_config=...), a supported fused-MLP pass, or disable_cache "
        "first.")
    owner = getattr(new_forward, "__self__", None)
    if owner is not None and owner is not block:
      raise ValueError(f"new_forward is bound to {type(owner).__name__}, expected "
                       f"{type(block).__name__} instance.")

    old_forward = record.original_forward
    record.original_forward = new_forward
    record.signature = inspect.signature(new_forward)
    # The replacement lives on the instance even when the stock forward did not, so release()
    # restores it via setattr instead of delattr (which would drop the replacement).
    record.had_instance_forward = True
    record.wrapper = self._build_block_wrapper(coordinator, record, new_forward)
    setattr(block, record.attribute, record.wrapper)
    return old_forward

  def release(self) -> None:
    """Restore every owned callable and remove this installer's pass hooks."""
    if self.released:
      return
    for record in reversed(self.records):
      current = record.block.__dict__.get(record.attribute)
      if current is not record.wrapper:
        continue
      if record.had_instance_forward:
        setattr(record.block, record.attribute, record.original_forward)
      else:
        delattr(record.block, record.attribute)
    for record in self.records:
      ref = record.block.__dict__.get("_cache_dit_v2_installer_ref")
      if ref is not None and ref() is self:
        record.block.__dict__.pop("_cache_dit_v2_installer_ref", None)
    self.records.clear()
    for handle in (self._pre_handle, self._post_handle):
      handle.remove()
    for coordinator in self.coordinators:
      coordinator.abort_pass()
    self.installed = False
    self.released = True
    if (self._instrumentation_record is not None
        and self.transformer.__dict__.get("_cache_dit_instrumentation")
        is self._instrumentation_record):
      del self.transformer._cache_dit_instrumentation
    if self.transformer.__dict__.get("_cache_dit_v2_installer") is self:
      del self.transformer._cache_dit_v2_installer
      if self.transformer.__dict__.get("_cache_dit_v2_installed"):
        del self.transformer._cache_dit_v2_installed


BlockCacheInstaller = BlockDispatchInstaller


@torch.compiler.disable
def verify_dispatch_wrappers(module: torch.nn.Module) -> None:
  """Fail fast if a quantization flow overwrote an active v2 block dispatcher.

  Sanctioned rewrites go through :meth:`BlockDispatchInstaller.replace_block_forward`, which
  updates ``record.wrapper`` in place; any other top-level assignment leaves the current block
  attribute pointing at a non-dispatcher callable and silently bypasses caching.

  :param module: Root module whose subtree (and owning v2 installers) should be verified.
  """
  installers: dict[int, BlockDispatchInstaller] = {}
  for sub in module.modules():
    inst = getattr(sub, "_cache_dit_v2_installer", None)
    if isinstance(inst, BlockDispatchInstaller):
      installers[id(inst)] = inst
    ref = sub.__dict__.get("_cache_dit_v2_installer_ref")
    inst = ref() if ref is not None else None
    if isinstance(inst, BlockDispatchInstaller):
      installers[id(inst)] = inst

  detached: list[str] = []
  for inst in installers.values():
    if not inst.installed or inst.released:
      continue
    latest_by_block: dict[int, BlockCall] = {}
    for record in inst.records:
      latest_by_block[id(record.block)] = record
    for record in latest_by_block.values():
      if _record_detached(record):
        detached.append(type(record.block).__name__)
  if detached:
    raise RuntimeError(
      "Quantization pass rewrote top-level block.forward outside cache v2's dispatcher "
      f"(blocks: {', '.join(sorted(set(detached)))}). Enable cache before the first forward with "
      "enable_cache(..., quantize_config=...), or disable_cache before applying such passes.")


def install_block_cache(block_adapter, contexts_kwargs) -> list[BlockDispatchInstaller]:
  """Create one pending instrumentation installer per transformer in a normalized adapter."""
  installers: list[BlockDispatchInstaller] = []
  offset = 0
  try:
    for index, stacks in enumerate(block_adapter.blocks):
      if getattr(block_adapter.transformer[index], "_is_cached", False):
        offset += len(stacks)
        continue
      installers.append(BlockDispatchInstaller(block_adapter, index, contexts_kwargs, offset))
      offset += len(stacks)
  except BaseException:
    for installer in reversed(installers):
      installer.release()
    raise
  return installers
