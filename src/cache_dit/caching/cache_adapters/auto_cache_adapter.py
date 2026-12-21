"""Deferred cache wiring for `AutoBlockAdapter`.

`AutoBlockAdapter` can defer its probe to the first inference: the probe needs the transformer's
real inputs, which only exist once the pipeline runs. Nothing can therefore be installed at
`enable_cache` time, so this module wraps the pipeline's `__call__` and applies the cache from
inside the first call.

It lives beside `cache_adapter.py` rather than in it on purpose: `CachedAdapter` is the path every
downstream framework goes through (`enable_cache(pipe)` for a registered pipeline), so the deferred
logic must not widen or reorder that path. Here it only calls `CachedAdapter.cachify` once the
adapter has real blocks.
"""

import functools
import inspect
import threading
import torch

from typing import Any, Dict, List, Tuple

from ..block_adapters import BlockAdapter
from ..block_adapters.auto_block_adapters import _ProbeCaptured, fork_rng_for
from ..cache_contexts.cache_config import normalize_cache_mode
from .cache_adapter import CachedAdapter

from ...logger import init_logger

logger = init_logger(__name__)


def _live_call(call: Any) -> Any:
  """Walk past deferred wrappers that were already released.

  Two instances of one pipeline class each install a wrapper on the shared `__call__`, so releasing
  one leaves its wrapper in the chain the other one restores. A released wrapper would then pin the
  pipeline it closed over -- weights included -- in the class dict forever.

  :param call: Callable to start from, usually the wrapper being released.
  :returns: The first callable in the chain that has not been released.
  """

  seen: set = set()
  while getattr(call, "_cache_dit_deferred_released", False) and id(call) not in seen:
    seen.add(id(call))
    call = call._cache_dit_deferred_original
  return call


def _explicit_generators(call_args: Tuple[Any, ...], call_kwargs: Dict[str, Any]) -> List[Any]:
  """Collect every `torch.Generator` the caller passed into the pipeline call.

  `fork_rng_for` only covers the global RNG, so an explicit generator -- which the CLI always
  passes -- would keep its advanced state after the capture run and every later same-seed
  generation would differ from a run without auto.

  :param call_args: Positional arguments of the pipeline call.
  :param call_kwargs: Keyword arguments of the pipeline call.
  :returns: The generators found, in argument order.
  """

  generators: List[Any] = []
  seen: set = set()

  def _visit(value: Any) -> None:
    if isinstance(value, torch.Generator):
      if id(value) not in seen:
        seen.add(id(value))
        generators.append(value)
      return
    # diffusers accepts one generator per batch item, and a caller may nest the call arguments in
    # a dict, so containers are walked rather than only the top level.
    if isinstance(value, (list, tuple, set)):
      for item in value:
        _visit(item)
    elif isinstance(value, dict):
      for item in value.values():
        _visit(item)

  for value in (*call_args, *call_kwargs.values()):
    _visit(value)
  return generators


class AutoCacheAdapter(CachedAdapter):
  """Applies the cache on the first inference of a deferred `AutoBlockAdapter`.

  Subclasses `CachedAdapter` so it reuses `cachify`, `create_context` and `mock_blocks` unchanged;
  only the entry point differs, because there is nothing to install yet when `enable_cache` runs.
  """

  @classmethod
  def apply(
    cls,
    pipe_or_adapter: BlockAdapter,
    **context_kwargs,
  ) -> BlockAdapter:
    """Wrap the pipeline so the first inference probes and then wires the cache.

    The wrapper captures the transformer's inputs from a short probe run, infers the block stacks
    and patterns, and calls `CachedAdapter.apply` before the real inference starts.

    Deferring to the transformer's own forward would be too late: a real pipeline creates its cache
    context by wrapping `__call__`, so a context created from inside the first forward would never
    exist and every step would skip the cache.

    :param pipe_or_adapter: A deferred `AutoBlockAdapter`, i.e. one whose `_deferred_transformer`
      is still set.
    :param context_kwargs: Cache context arguments forwarded to `apply`.
    :returns: The adapter, completed on the first inference.
    """

    cache_config = context_kwargs.get("cache_config")
    cache_mode = None
    if cache_config is not None:
      requested_mode = normalize_cache_mode(getattr(cache_config, "mode", None))
      adapter_mode = normalize_cache_mode(pipe_or_adapter.cache_mode)
      # Auto cache defaults to v2, which keeps block-loop control flow. An explicit v1 mode still
      # wins over that default; a probed adapter carrying a conflicting mode is rejected.
      cache_mode = requested_mode or adapter_mode or "v2"
      if (requested_mode is not None and adapter_mode is not None
          and requested_mode != adapter_mode):
        raise ValueError(f"AutoBlockAdapter was probed for cache mode '{adapter_mode}' but "
                         f"enable_cache requested '{cache_mode}'.")
      # The deferred probe runs on first inference while the mode is resolved here. Carry the
      # effective mode before probing so v1's loop-body rejection and v2's per-block dispatch are
      # selected from the actual installation mode.
      pipe_or_adapter.cache_mode = cache_mode
      # Parallelism and quantization normalize the adapter before the deferred probe. Keep their
      # `BlockAdapter.normalize(cache_mode=...)` input on the same v2/v1 path as the probe.
      cache_config.mode = cache_mode

    transformers = getattr(pipe_or_adapter, "_deferred_transformers", None)
    if not transformers:
      transformers = [pipe_or_adapter._deferred_transformer]
    # Apply any registered v2 normalization before enable_cache reaches the parallelism planner,
    # and before the first deferred probe reads the block contract. Explicit v1 skips it.
    pipe_or_adapter._prepare_deferred_v2_normalization(transformers)
    if (cache_mode == "v2" and getattr(pipe_or_adapter, "patch_functor", None) is not None
        and any(getattr(item, "_is_patched", False) for item in transformers)):
      raise ValueError(
        "AutoBlockAdapter applied a legacy v1 patch_functor before the effective cache mode was "
        "known; the transformer is already rewritten for v1. Recreate the model without a "
        "patch_functor for v2, or use mode=v1.")
    transformer = transformers[0]
    pipe = pipe_or_adapter.pipe
    if getattr(pipe, "_cache_dit_auto_release", None) is not None:
      raise RuntimeError("This pipeline already carries a deferred AutoBlockAdapter. Call "
                         "`disable_cache` before enabling the cache again.")
    state: Dict[str, Any] = {
      "installed": False,
      "ready": False,
      "probing": False,
      "owner": None,
      "cancelled": False,
      "callback_error": None,
      "callbacks_remaining": 0,
    }
    # A second thread reaching the first inference while the probe runs must wait for it rather
    # than read a half-installed state: returning early would make `new_call` report a bogus
    # probe failure, and probing twice would install two cache contexts.
    probe_lock = threading.Lock()

    def _capture_transformer_inputs(call_args: Tuple[Any, ...],
                                    call_kwargs: Dict[str, Any]) -> Dict[str, Any]:
      """Run the pipeline far enough to capture a transformer's real forward inputs.

      Every denoiser is hooked and whichever one the pipeline reaches first aborts the run.
      """

      captured: Dict[str, Any] = {}

      def _capture(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
        if captured:
          return
        inputs = dict(kwargs)
        names = [
          name for name, param in inspect.signature(module.forward).parameters.items()
          if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
        ]
        for name, value in zip(names, args):
          inputs[name] = value
        captured.update(inputs)
        raise _ProbeCaptured()

      handles = []
      states: List[Tuple[Any, Any]] = []
      try:
        for candidate in transformers:
          handles.append(candidate.register_forward_pre_hook(_capture, with_kwargs=True))
        # An explicit generator is not covered by `fork_rng_for`, so its state is snapshotted and
        # restored around the capture run: without this, `enable_cache(..., auto=True)` would
        # silently change the output of every later same-seed call.
        generators = _explicit_generators(call_args, call_kwargs)
        states = [(generator, generator.get_state()) for generator in generators]
        # Fork the RNG: this run reaches the pipeline's latent sampling before the capture aborts
        # it, and a shifted stream would change every later same-seed generation.
        with fork_rng_for(transformer, all_devices=True):
          with torch.no_grad():
            new_call._cache_dit_deferred_original(pipe, *call_args, **call_kwargs)
      except _ProbeCaptured:
        pass
      finally:
        # Inside `finally`, and the snapshot lives inside `try`, so a hook can never outlive the
        # capture run -- a leaked pre-hook would raise `_ProbeCaptured` on every later forward.
        for handle in handles:
          handle.remove()
        for generator, state in states:
          generator.set_state(state)
      return captured

    def _probe_and_cachify(call_args: Tuple[Any, ...], call_kwargs: Dict[str, Any]) -> None:
      if state["installed"]:
        return
      # Re-entry from the thread that is already probing (a pipeline that calls itself) must not
      # start a second probe: the lock below is not reentrant, so it would deadlock.
      if state["probing"] and state["owner"] == threading.get_ident():
        return
      # A different thread waits here instead of racing the probe: reading a half-installed state
      # would raise a bogus "probe did not install the cache" error, and probing twice would
      # install two cache contexts.
      with probe_lock:
        if state["installed"] or state["cancelled"]:
          return
        state["probing"] = True
        state["owner"] = threading.get_ident()

        logger.warning(
          "AutoBlockAdapter is experimental: the block stacks and forward patterns are probed from "
          "the first inference. Verify the output quality, and set a `BlockAdapter` manually if it "
          "is off.")

        # `finally` covers every exit, including one raised by the capture run itself and any
        # `BaseException` such as Ctrl-C. Leaving `probing` set would make every later call return
        # early, and `new_call` would then re-enter itself forever.
        try:
          captured = _capture_transformer_inputs(call_args, call_kwargs)
          if not captured:
            raise ValueError("The first inference never reached "
                             f"{transformer.__class__.__name__}.forward, so no transformer inputs "
                             "could be captured for the probe.")
          pipe_or_adapter._auto_populate(transformers, captured_inputs=captured)
          pipe_or_adapter._finish_post_init()
          # Clear the markers before recursing, otherwise `apply` would defer again.
          pipe_or_adapter._deferred_transformer = None
          pipe_or_adapter._deferred_transformers = None
          # `enable_cache` may already have normalized this adapter for parallelism or
          # quantization, which happened while `blocks` was still empty. Drop that state so `apply`
          # normalizes again against the blocks the probe just found.
          pipe_or_adapter._is_normalized = False
          # A `disable_cache` that landed while the probe was running must win: installing the
          # cache now would make the release a silent no-op.
          if state["cancelled"]:
            raise RuntimeError("disable_cache was called while the auto probe was running.")
          # Go through `apply`, not `cachify`: it is the entry point that moves `params_modifiers`
          # onto the adapter, and calling `cachify` directly would leak that kwarg into the cache
          # context.
          try:
            CachedAdapter.apply(pipe_or_adapter, **context_kwargs)
          except BaseException:
            # A half-installed context would make every retry re-probe and then fail inside
            # `cachify` with an unrelated error, so the partial state is rolled back. Contract
            # validation can fail before normalization; clean the transformers directly then,
            # rather than masking the original error with BlockAdapter.assert_normalized.
            if getattr(pipe_or_adapter, "_is_normalized", False):
              CachedAdapter.maybe_release_hooks(pipe_or_adapter)
            else:
              for candidate in transformers:
                CachedAdapter.maybe_release_hooks(candidate)
            pipe_or_adapter._deferred_transformer = transformer
            pipe_or_adapter._deferred_transformers = transformers
            pipe_or_adapter._is_normalized = False
            raise
          # `cancelled` is checked again because `apply` takes long enough for a release to land in
          # between; undoing it here keeps `disable_cache` from being silently ignored.
          if state["cancelled"]:
            CachedAdapter.maybe_release_hooks(pipe_or_adapter)
            raise RuntimeError("disable_cache was called while the auto probe was running.")
          state["installed"] = True
        finally:
          state["probing"] = False
          state["owner"] = None
        # Read the callbacks now, not when `apply` ran: `enable_cache` returns before its caller
        # registers them (deferred compilation does exactly that), so a snapshot taken here would
        # be an empty list and the work would never run. The queue is consumed so a callback that
        # raises does not silently drop the ones behind it, and `ready` is only set once the queue
        # is empty so a waiting thread cannot infer before deferred compilation has been applied.
        callbacks = getattr(pipe_or_adapter, "_after_probe_callbacks", None)
        try:
          while callbacks:
            callbacks.pop(0)()
        except BaseException as exc:
          state["callback_error"] = exc
          state["callbacks_remaining"] = len(callbacks or ())
          raise
        state["ready"] = True

    def _raise_callback_error() -> None:
      if state["cancelled"] or state["callback_error"] is None:
        return
      remaining = state["callbacks_remaining"]
      raise RuntimeError(
        "AutoBlockAdapter after-probe initialization failed after the cache was installed; "
        f"{remaining} callback(s) were not executed. Disable and re-enable the cache before "
        "retrying.") from state["callback_error"]

    original_call = pipe.__class__.__call__

    @functools.wraps(original_call)
    def new_call(self, *args: Any, **kwargs: Any):
      # The wrapper is installed on the class, so a second instance of the same pipeline class
      # reaches it too. Only this instance may probe; anything else runs untouched.
      if self is not pipe:
        return new_call._cache_dit_deferred_original(self, *args, **kwargs)
      _raise_callback_error()
      if not state["installed"]:
        # A pipeline that calls itself while its own probe runs cannot install anything yet, and
        # waiting on the lock would deadlock. The nested call just runs uncached.
        if state["probing"] and state["owner"] == threading.get_ident():
          return new_call._cache_dit_deferred_original(self, *args, **kwargs)
        _probe_and_cachify(args, kwargs)
        if not state["installed"]:
          # The probe raised, so no context wrapper was installed. Re-reading the class `__call__`
          # would land back here and recurse forever, so surface the failure instead.
          raise RuntimeError("The auto probe did not install the cache; see the error above.")
        # `apply` just replaced `__call__` with its own context wrapper, so re-read it here:
        # calling the saved `original_call` would skip the context and leave the cache disabled.
        return self.__class__.__call__(self, *args, **kwargs)
      if not state["ready"]:
        # The cache is in but the after-probe callbacks (deferred compilation) are still running,
        # and they may swap modules on the pipeline. Wait for them instead of racing them.
        with probe_lock:
          pass
        _raise_callback_error()
      return new_call._cache_dit_deferred_original(self, *args, **kwargs)

    # Strip inherited cache-dit internal keys copied by `functools.wraps` so unlinking a sibling
    # wrapper releases its GC edge while preserving user attributes on `original_call`.
    for key in list(new_call.__dict__):
      if key.startswith("_cache_dit_"):
        del new_call.__dict__[key]
    # The pointer to itself is what tells the release in `cache_adapter.py` that this is one of
    # cache-dit's wrappers: `functools.wraps` copies every other attribute onto whoever wraps it.
    new_call._cache_dit_deferred_original = original_call
    new_call._cache_dit_deferred_self = new_call

    def _release() -> None:
      """Undo the deferred wrapper, so `disable_cache` is not a silent no-op.

      `CachedAdapter` restores `__call__` only from `_original_call`, which the deferred wrapper
      never sets, so `disable_cache` inside the deferred window would otherwise leave the wrapper
      in place and the next inference would still probe and install the cache. After the probe has
      run, `cachify` stored this wrapper as `_original_call`, so releasing there restores the
      wrapper too and this puts the real `__call__` back.
      """

      # An in-flight probe must not install the cache afterwards, and `probing` / `owner` are left
      # alone: clearing them would let the probing thread block on the lock it already holds.
      state["cancelled"] = True
      # Mark the wrapper dead so a sibling instance restoring it later skips past it instead of
      # leaving a dead chain on the class, which would pin the released pipeline in its closure.
      new_call._cache_dit_deferred_released = True
      if pipe.__class__.__call__ is new_call:
        pipe.__class__.__call__ = _live_call(new_call._cache_dit_deferred_original)
      # Any surviving reference to `new_call` (e.g. a stored `_original_call`) must pass straight
      # through instead of probing again.
      state["installed"] = state["ready"] = True
      callbacks = getattr(pipe_or_adapter, "_after_probe_callbacks", None)
      if callbacks:
        callbacks.clear()
      # Every denoiser carries the release, so `disable_cache(pipe.transformer_2)` finds it too.
      for holder in (pipe, *transformers):
        for attr in ("_cache_dit_auto_adapter", "_cache_dit_auto_release"):
          if hasattr(holder, attr):
            delattr(holder, attr)

    pipe.__class__.__call__ = new_call
    # `enable_cache` builds this adapter internally and does not hand it back to its caller, so
    # park it on the pipeline for later stages (e.g. deferred compilation) to reach. The release is
    # parked on every transformer too, so `disable_cache(transformer)` can find it.
    pipe._cache_dit_auto_adapter = pipe_or_adapter
    pipe._cache_dit_auto_release = _release
    for candidate in transformers:
      candidate._cache_dit_auto_release = _release
    logger.info("Deferred AutoBlockAdapter on "
                f"{', '.join(t.__class__.__name__ for t in transformers)}: the cache is "
                "wired from the first inference.")
    return pipe_or_adapter

  @classmethod
  def release_deferred(cls, pipe_or_adapter: Any) -> None:
    """Release a deferred wrapper installed by :meth:`apply`, if any.

    Called by ``disable_cache`` after the regular hook release: the deferred wrapper owns
    ``pipe.__class__.__call__`` without recording an ``_original_call``, so the regular release
    path cannot see it.

    :param pipe_or_adapter: Pipeline, adapter or transformer that may carry a deferred wrapper.
    """

    transformer = getattr(pipe_or_adapter, "transformer", None)
    candidates = [pipe_or_adapter, getattr(pipe_or_adapter, "pipe", None)]
    # An adapter's `transformer` is a list once several denoisers were probed, and `disable_cache`
    # may be called with any single one of them.
    if isinstance(transformer, list):
      candidates.extend(transformer)
    else:
      candidates.append(transformer)
    for candidate in candidates:
      release = getattr(candidate, "_cache_dit_auto_release", None)
      if release is not None:
        logger.info("Releasing the deferred AutoBlockAdapter wrapper.")
        release()
        return
