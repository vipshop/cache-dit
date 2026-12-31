"""Serialized inference engine for the OpenAI-compatible server."""

import asyncio
import time
from typing import Any, Optional

from PIL import Image

from ..registers import TaskType
from .mapping import RequestMapper
from .protocol import ImagesResponse, ServeError
from .store import OutputStore


class ServeEngine:
  """Own one loaded ModelAdapter and execute one request at a time."""

  def __init__(
    self,
    model: Any,
    *,
    served_model_name: str,
    output_dir: str,
    public_url: Optional[str] = None,
    max_history: Optional[int] = 256,
    request_timeout_s: Optional[float] = None,
  ):
    if request_timeout_s is not None and request_timeout_s <= 0:
      raise ValueError("request_timeout_s must be positive or None.")
    self.model = model
    self.served_model_name = served_model_name
    self.mapper = RequestMapper(model, served_model_name)
    self.store = OutputStore(output_dir, max_records=max_history)
    self.public_url = public_url
    self.request_timeout_s = request_timeout_s
    self._lock = asyncio.Lock()
    self._closed = False
    self._started = time.time()

  @property
  def _ray_engine(self) -> Any:
    return getattr(self.model.pipe, "_cache_dit_ray_pipeline_engine", None)

  def health(self) -> dict[str, Any]:
    """Return process and Ray worker health information.

    :returns: Health payload for ``GET /health``.
    """
    if self._closed:
      raise ServeError(503,
                       "The inference engine is closed.",
                       error_type="server_error",
                       code="engine_closed")
    ray_engine = self._ray_engine
    return {
      "status": "ok",
      "model": self.served_model_name,
      "task": self.mapper.task.name,
      "world_size": getattr(ray_engine, "world_size", 1),
      "ray_actors": len(getattr(ray_engine, "_actors", [])),
      "uptime_s": round(time.time() - self._started, 3),
    }

  def models(self) -> dict[str, Any]:
    """Return the single loaded model and its accepted extension fields.

    :returns: OpenAI-compatible model list.
    """
    return {
      "object":
      "list",
      "data": [{
        "id": self.served_model_name,
        "object": "model",
        "created": int(self._started),
        "owned_by": "cache-dit",
        "task": self.mapper.task.name,
        "supported_fields": self.mapper.supported_fields,
      }],
    }

  def infer_output(self, kwargs: dict[str, Any], seed: int) -> tuple[Any, float]:
    """Run inference and parse its output through the owning ModelAdapter.

    :param kwargs: Mapped pipeline inputs.
    :param seed: Per-request generator seed.
    :returns: Parsed ``ModelOutput`` and elapsed inference seconds.
    """
    started = time.perf_counter()
    output = self.model.infer(kwargs, seed=seed)
    return self.model.output_from_output(output), time.perf_counter() - started

  def _infer(self, kwargs: dict[str, Any], seed: int) -> tuple[Image.Image, float]:
    output_data, elapsed = self.infer_output(kwargs, seed)
    image = output_data.image
    if isinstance(image, (list, tuple)):
      image = image[0]
    if not isinstance(image, Image.Image):
      raise ServeError(500,
                       f"The pipeline returned no PIL image: {type(image).__name__}.",
                       error_type="server_error",
                       code="inference_failed")
    return image, elapsed

  async def _acquire_slot(self) -> None:
    """Wait for the single inference slot, honoring the optional execution-slot timeout.

    The timeout bounds queue wait only; an already running inference is never interrupted so two
    requests never share the model concurrently.

    :raises ServeError: 504 when the slot does not become free within ``request_timeout_s``.
    """
    if self.request_timeout_s is None:
      await self._lock.acquire()
      return
    try:
      await asyncio.wait_for(self._lock.acquire(), timeout=self.request_timeout_s)
    except asyncio.TimeoutError as exc:
      raise ServeError(504, f"Timed out after {self.request_timeout_s:g}s waiting for the single "
                       "inference slot; an earlier request is still running.",
                       error_type="server_error",
                       code="request_timeout") from exc

  async def run(
    self,
    data: dict[str, Any],
    *,
    images: Optional[list[Image.Image]] = None,
    mask: Optional[Image.Image] = None,
    base_url: str,
  ) -> ImagesResponse:
    """Run one image request while holding the single-inference lock.

    :param data: OpenAI and cache-dit sampling fields.
    :param images: Condition images for edits.
    :param mask: Optional inpainting mask.
    :param base_url: Base URL used for URL responses.
    :returns: OpenAI-compatible images response.
    """
    if self._closed:
      raise ServeError(503,
                       "The inference engine is closed.",
                       error_type="server_error",
                       code="engine_closed")
    if self.mapper.task not in (TaskType.T2I, TaskType.IE2I):
      raise ServeError(400,
                       f"{self.mapper.task.name} is not an image-generation task.",
                       code="unsupported_task")
    kwargs, seed, size = self.mapper.map(data, images=images, mask=mask)
    await self._acquire_slot()
    try:
      task = asyncio.create_task(asyncio.to_thread(self._infer, kwargs, seed))
      try:
        image, elapsed = await asyncio.shield(task)
      except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise
    finally:
      self._lock.release()
    response_format = data.get("response_format") or "b64_json"
    output_format = data.get("output_format") or "jpeg"
    serialization_started = time.perf_counter()
    record, b64_json, output_bytes = await asyncio.to_thread(
      self.store.save,
      image,
      output_format=output_format,
      seed=seed,
      size=size,
      include_b64=response_format != "url",
    )
    serialization_elapsed = time.perf_counter() - serialization_started
    if response_format == "url":
      prefix = (self.public_url or base_url).rstrip("/")
      item = {"url": f"{prefix}/v1/images/{record.id}/content"}
    else:
      item = {"b64_json": b64_json}
    return ImagesResponse(
      created=record.created,
      data=[item],
      size=size,
      seed=seed,
      model=self.served_model_name,
      inference_time_s=round(elapsed, 3),
      output_format=output_format,
      output_bytes=output_bytes,
      serialization_time_s=round(serialization_elapsed, 4),
    )

  def close(self) -> None:
    """Shut down the Ray engine and mark the server unavailable."""
    if self._closed:
      return
    self._closed = True
    self.model.close()
