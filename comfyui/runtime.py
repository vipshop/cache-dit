"""Resident cache-dit model runtime used by the ComfyUI nodes."""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from typing import Any, Optional

from .config import load_key

LOGGER = logging.getLogger(__name__)
_START_TIMEOUT_S = 1800


class RuntimeFailure(RuntimeError):
  """Runtime failure with a node-facing message."""


class ModelRuntime:
  """Own one ``ModelAdapter`` and serialize inference through it."""

  def __init__(self, args, node_id: Optional[str] = None):
    self.args = args
    self.node_id = node_id
    self.key = load_key(args)
    self.model = None
    self.mapper = None
    self.state = "UNINITIALIZED"
    self.last_error: Optional[str] = None
    self.last_cache_stats: list[dict[str, Any]] = []
    self.world_size = 1
    self.load_time = 0.0
    self.warmup_time = 0.0
    self.last_inference_time = 0.0
    self.start_event = threading.Event()
    self._lock = threading.RLock()

  def start(self) -> None:
    """Load the pipeline, apply optimizations and warm up."""

    from cache_dit.cli.ray_pipeline import prepare_ray_model
    from cache_dit.cli.registers import ModelRegistry
    from cache_dit.cli.serve.mapping import RequestMapper

    with self._lock:
      self.state = "STARTING"
      started = time.perf_counter()
      try:
        # ComfyUI sets cudaMallocAsync at import time. Ray workers inherit the
        # variable, but NCCL2's process-group snapshot aborts under that backend.
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        task = ModelRegistry.get_task(self.args.model)
        self.model = prepare_ray_model(self.args, task)
        self.model.setup()
        engine = getattr(getattr(self.model, "pipe", None), "_cache_dit_ray_pipeline_engine", None)
        self.world_size = int(getattr(engine, "world_size", 1))
        self.load_time = time.perf_counter() - started
        warmup_started = time.perf_counter()
        self.model.warmup()
        self._wait_few_shot()
        self.warmup_time = time.perf_counter() - warmup_started
        self.mapper = RequestMapper(self.model, self.args.served_model_name)
        self.state = "READY"
        self.last_error = None
      except Exception as error:
        self.last_error = str(error)
        self.state = "FAILED"
        self._close_model()
        raise RuntimeFailure(str(error)) from error
      finally:
        if self.state == "STARTING":
          self.state = "FAILED"
          self._close_model()
        self.start_event.set()

  def _wait_few_shot(self) -> None:
    from cache_dit.quantization.svdquant.deferred import few_shot_ready

    for _ in range(32):
      if few_shot_ready(self.model.pipe):
        return
      self.model.infer()
    if not few_shot_ready(self.model.pipe):
      raise RuntimeError("SVDQ few-shot quantization did not finish after 32 calls.")

  def infer(self, data: dict[str, Any], *, images=None, mask=None):
    """Run one image or video request.

    :param data: Request fields consumed by ``RequestMapper``.
    :param images: Optional ComfyUI IMAGE batch for IE2I.
    :param mask: Optional ComfyUI MASK.
    :returns: ``(ModelOutput, cache_stats, metadata)``.
    """

    from cache_dit.cli.serve.protocol import ServeError

    with self._lock:
      if self.state != "READY" or self.model is None or self.mapper is None:
        raise RuntimeFailure(f"Model is not ready (state={self.state}).")
      self.state = "RUNNING"
      started = time.perf_counter()
      try:
        data = dict(data)
        data["model"] = self.args.served_model_name
        if self.mapper.task.name in ("T2V", "T2VA"):
          kwargs, seed, size, num_frames, fps = self.mapper.map_video(data)
          metadata = {"size": size, "num_frames": num_frames, "fps": fps}
        else:
          kwargs, seed, size = self.mapper.map(data, images=images, mask=mask)
          metadata = {"size": size}
        output = self.model.infer(kwargs, seed=seed)
        output_data = self.model.output_from_output(output)
        self.last_inference_time = time.perf_counter() - started
        metadata["inference_time_s"] = round(self.last_inference_time, 3)
        self.last_cache_stats = self._read_cache_stats()
        self.last_error = None
        return output_data, self.last_cache_stats, metadata
      except ServeError as error:
        raise RuntimeFailure(error.message) from error
      except Exception as error:
        self.last_error = str(error)
        raise RuntimeFailure(str(error)) from error
      finally:
        if self.state == "RUNNING":
          self.state = "READY"

  def with_steps(self, steps: int) -> "ModelRuntime":
    """Return a runtime whose loaded cache recipe matches the requested steps.

    Fixed-step models return themselves; RequestMapper then rejects the mismatch. Models
    without a fixed schedule are rebuilt through the manager so the cache preset and
    warmup are derived from the new step count.

    :param steps: Requested denoising steps; ``0`` keeps the current recipe.
    :returns: This runtime or the rebuilt runtime.
    """

    return RUNTIMES.ensure_steps(self, steps)

  def _read_cache_stats(self) -> list[dict[str, Any]]:
    pipe = getattr(self.model, "pipe", None)
    engine = getattr(pipe, "_cache_dit_ray_pipeline_engine", None)
    if engine is None or not hasattr(engine, "cache_stats"):
      return []
    try:
      return engine.cache_stats(logging=False)
    except Exception as error:
      LOGGER.warning("Unable to read cache statistics: %s", error)
      return []

  def close(self) -> None:
    """Close the Ray engine and mark the runtime closed."""

    with self._lock:
      if self.state == "CLOSED":
        return
      self.state = "CLOSED"
      self._close_model()
      self.mapper = None

  def _close_model(self) -> None:
    if self.model is None:
      return
    try:
      if getattr(self.model, "pipe", None) is not None:
        self.model.close()
    except Exception as error:
      self.last_error = f"{self.last_error or ''} close failed: {error}".strip()
    finally:
      self.model = None

  def status(self) -> dict[str, Any]:
    """Return JSON-serializable runtime status."""

    cache_steps_by_rank = [
      int(stats.get("accumulated_cached_steps", 0)) for stats in self.last_cache_stats
    ]
    cache_hits = cache_steps_by_rank[0] if cache_steps_by_rank else 0
    task = getattr(getattr(self.model, "init_config", None), "task_type", None)
    return {
      "node_id": self.node_id,
      "model": getattr(self.args, "model", None),
      "task": getattr(task, "name", None),
      "state": self.state,
      "load_key": self.key,
      "world_size": self.world_size,
      "load_time_s": round(self.load_time, 3),
      "warmup_time_s": round(self.warmup_time, 3),
      "last_inference_time_s": round(self.last_inference_time, 3),
      "cache_steps": cache_hits,
      "cache_steps_by_rank": cache_steps_by_rank,
      "last_error": self.last_error,
    }


class RuntimeManager:
  """Single active runtime registry, matching the serve single-model boundary."""

  def __init__(self):
    self._lock = threading.RLock()
    self._runtime: Optional[ModelRuntime] = None

  def acquire(self, args, node_id: Optional[str] = None) -> ModelRuntime:
    key = load_key(args)
    while True:
      wait_event = None
      with self._lock:
        current = self._runtime
        if current is not None and current.key == key and current.state in ("READY", "RUNNING"):
          current.node_id = node_id or current.node_id
          return current
        if current is not None and current.state == "STARTING":
          wait_event = current.start_event
        else:
          if current is not None:
            current.close()
          runtime = ModelRuntime(args, node_id=node_id)
          self._runtime = runtime
          break

      if not wait_event.wait(timeout=_START_TIMEOUT_S):
        raise RuntimeFailure("Timed out waiting for the model to finish starting.")
      current = self.current()
      if current is None:
        continue
      if current.key == key and current.state in ("READY", "RUNNING"):
        return current
      if current.state == "FAILED":
        raise RuntimeFailure(current.last_error or "Model failed to start.")

    try:
      runtime.start()
    except Exception:
      with self._lock:
        if self._runtime is runtime:
          self._runtime = None
      runtime.close()
      raise
    return runtime

  def ensure_steps(self, runtime: ModelRuntime, steps: int) -> ModelRuntime:
    """Reuse or rebuild the runtime so its cache recipe matches ``steps``.

    :param runtime: Runtime handle held by the Sample node.
    :param steps: Requested denoising steps; ``0`` keeps the current recipe.
    :returns: A runtime with the requested step-dependent cache recipe.
    """

    requested = int(steps)
    if requested <= 0 or runtime.mapper is None:
      return runtime
    current = self.current()
    if current is not None and current is not runtime and current.state in ("READY", "RUNNING"):
      current_steps = getattr(current.mapper, "native_steps", None)
      if current_steps is not None and int(current_steps) == requested:
        return current
      # The Sample handle is stale (an earlier steps change replaced the runtime).
      # Rebuild from the current model recipe instead of trusting the old handle.
      args = copy.copy(current.args)
      args.num_inference_steps = requested
      return self.acquire(args)

    native_steps = getattr(runtime.mapper, "native_steps", None)
    if native_steps is not None and requested == int(native_steps):
      return runtime
    if getattr(runtime.mapper, "locked_steps", None) is not None:
      return runtime

    args = copy.copy(runtime.args)
    args.num_inference_steps = requested
    return self.acquire(args)

  def current(self) -> Optional[ModelRuntime]:
    with self._lock:
      return self._runtime

  def unload(self) -> bool:
    with self._lock:
      runtime = self._runtime
      if runtime is None or runtime.state == "STARTING":
        return False
      runtime.close()
      self._runtime = None
      return True

  def status(self) -> dict[str, Any]:
    runtime = self.current()
    return runtime.status() if runtime is not None else {"state": "UNINITIALIZED"}


RUNTIMES = RuntimeManager()
