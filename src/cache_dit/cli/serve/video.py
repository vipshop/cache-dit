"""Asynchronous OpenAI-compatible video jobs and local MP4 persistence."""

import asyncio
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ...logger import init_logger
from ..registers import ExampleType
from .protocol import (
  ServeError,
  VideoDeleteResponse,
  VideoError,
  VideoListResponse,
  VideoResponse,
)

logger = init_logger(__name__)


@dataclass
class VideoJob:
  """Mutable process-local state for one video request."""

  id: str
  sequence: int
  model: str
  created_at: int
  kwargs: dict[str, Any]
  seed: int
  size: str
  num_frames: int
  fps: float
  path: Path
  status: str = "queued"
  completed_at: Optional[int] = None
  error: Optional[dict[str, str]] = None
  inference_time_s: Optional[float] = None
  serialization_time_s: Optional[float] = None
  output_bytes: Optional[int] = None
  audio_sampling_rate: Optional[int] = None
  task: Optional[asyncio.Task] = None
  active_downloads: int = 0
  deleting: bool = False


class VideoJobManager:
  """Own local video jobs while sharing the server's single inference lock."""

  def __init__(self, engine: Any):
    self.engine = engine
    self.example = engine.example
    self.mapper = engine.mapper
    self.output_dir = Path(engine.store.output_dir) / "videos"
    self.output_dir.mkdir(parents=True, exist_ok=True)
    self._jobs: dict[str, VideoJob] = {}
    self._sequence = 0
    self._closed = False

  def _get(self, video_id: str) -> VideoJob:
    job = self._jobs.get(video_id)
    if job is None:
      raise ServeError(404,
                       f"Unknown video id {video_id!r}.",
                       error_type="invalid_request_error",
                       code="not_found")
    return job

  @staticmethod
  def _seconds(job: VideoJob) -> str:
    return f"{job.num_frames / job.fps:.6f}".rstrip("0").rstrip(".")

  def response(self, job: VideoJob) -> VideoResponse:
    """Serialize the current job state.

    :param job: Job to serialize.
    :returns: OpenAI-compatible video response.
    """
    return VideoResponse(
      id=job.id,
      model=job.model,
      status=job.status,
      progress=100 if job.status == "completed" else 0,
      created_at=job.created_at,
      completed_at=job.completed_at,
      seconds=self._seconds(job),
      size=job.size,
      error=VideoError(**job.error) if job.error is not None else None,
      num_frames=job.num_frames,
      fps=job.fps,
      seed=job.seed,
      inference_time_s=job.inference_time_s,
      serialization_time_s=job.serialization_time_s,
      output_bytes=job.output_bytes,
      audio_sampling_rate=job.audio_sampling_rate,
    )

  def create(self, data: dict[str, Any]) -> VideoResponse:
    """Validate a request, enqueue it and return without waiting for inference.

    :param data: OpenAI video fields and cache-dit sampling extensions.
    :returns: The initial ``queued`` job.
    """
    if self._closed or self.engine._closed:
      raise ServeError(503,
                       "The video service is closed.",
                       error_type="server_error",
                       code="engine_closed")
    kwargs, seed, size, num_frames, fps = self.mapper.map_video(data)
    self._sequence += 1
    video_id = f"video_{uuid.uuid4().hex}"
    job = VideoJob(
      id=video_id,
      sequence=self._sequence,
      model=self.engine.served_model_name,
      created_at=int(time.time()),
      kwargs=kwargs,
      seed=seed,
      size=size,
      num_frames=num_frames,
      fps=fps,
      path=self.output_dir / f"{video_id}.mp4",
    )
    self._jobs[video_id] = job
    job.task = asyncio.create_task(self._run(job))
    return self.response(job)

  @staticmethod
  def _actual_geometry(video: Any) -> tuple[int, int, int]:
    if video is None:
      raise RuntimeError("The pipeline returned no video frames.")
    num_frames = len(video)
    if num_frames == 0:
      raise RuntimeError("The pipeline returned an empty video.")
    first = video[0]
    if hasattr(first, "size") and isinstance(first.size, tuple):
      width, height = first.size
    else:
      shape = tuple(getattr(first, "shape", ()))
      if len(shape) != 3:
        raise RuntimeError(f"Cannot determine video frame geometry from shape {shape}.")
      if shape[0] in (1, 3, 4) and shape[-1] not in (1, 3, 4):
        height, width = shape[1], shape[2]
      else:
        height, width = shape[:2]
    return int(width), int(height), int(num_frames)

  async def _run(self, job: VideoJob) -> None:
    try:
      async with self.engine._lock:
        job.status = "in_progress"
        inference = asyncio.create_task(
          asyncio.to_thread(self.engine.infer_output, job.kwargs, job.seed))
        try:
          output, job.inference_time_s = await asyncio.shield(inference)
        except asyncio.CancelledError:
          await asyncio.gather(inference, return_exceptions=True)
          raise
      width, height, job.num_frames = self._actual_geometry(output.video)
      if self.mapper.task is ExampleType.T2VA and output.audio is None:
        raise RuntimeError("The T2VA pipeline returned no audio track.")
      job.size = f"{width}x{height}"
      job.fps = float(output.video_fps or job.fps)
      job.audio_sampling_rate = output.audio_sampling_rate
      started = time.perf_counter()
      await asyncio.to_thread(output.save_video, str(job.path), fps=job.fps, strict_audio=True)
      job.serialization_time_s = time.perf_counter() - started
      job.output_bytes = job.path.stat().st_size
      job.status = "completed"
      job.completed_at = int(time.time())
    except asyncio.CancelledError:
      raise
    except ServeError as exc:
      job.status = "failed"
      job.completed_at = int(time.time())
      job.error = {"code": exc.code, "message": exc.message}
    except Exception as exc:
      job.status = "failed"
      job.completed_at = int(time.time())
      job.error = {"code": "inference_failed", "message": str(exc)}
      logger.exception("Video job %s failed.", job.id)

  def retrieve(self, video_id: str) -> VideoResponse:
    """Return one job snapshot.

    :param video_id: Job identifier.
    :returns: Current video response.
    """
    return self.response(self._get(video_id))

  def list(self, *, after: Optional[str], limit: int, order: str) -> VideoListResponse:
    """Return a stable creation-order cursor page.

    :param after: Last job identifier from the preceding page.
    :param limit: Maximum number of jobs, from 1 to 100.
    :param order: ``asc`` or ``desc`` creation order.
    :returns: Cursor page with stable first and last identifiers.
    """
    if not 1 <= limit <= 100:
      raise ServeError(400, "limit must be between 1 and 100.", param="limit")
    if order not in ("asc", "desc"):
      raise ServeError(400, "order must be asc or desc.", param="order")
    jobs = sorted(self._jobs.values(), key=lambda job: (job.created_at, job.sequence))
    if order == "desc":
      jobs.reverse()
    start = 0
    if after is not None:
      indices = [index for index, job in enumerate(jobs) if job.id == after]
      if not indices:
        raise ServeError(400, f"Unknown after cursor {after!r}.", param="after")
      start = indices[0] + 1
    page = jobs[start:start + limit]
    return VideoListResponse(
      data=[self.response(job) for job in page],
      first_id=page[0].id if page else None,
      last_id=page[-1].id if page else None,
      has_more=start + limit < len(jobs),
    )

  def acquire_content(self, video_id: str, *, variant: Optional[str]) -> VideoJob:
    """Pin a completed MP4 until its streaming response finishes.

    :param video_id: Job identifier.
    :param variant: Only ``video`` or None is supported.
    :returns: Job whose path can be streamed and must be passed to :meth:`release_content`.
    """
    if variant not in (None, "video"):
      raise ServeError(400,
                       "Only variant=video is supported.",
                       param="variant",
                       code="unsupported_value")
    job = self._get(video_id)
    if job.status != "completed":
      raise ServeError(409, f"Video {video_id!r} is {job.status}; content is available only after "
                       "completion.",
                       code="video_not_ready")
    job.active_downloads += 1
    return job

  async def release_content(self, job: VideoJob) -> None:
    """Release one streaming response and unlink a deleted job after its last download.

    :param job: Previously acquired video job.
    :returns: None.
    """
    job.active_downloads -= 1
    if job.active_downloads == 0 and job.deleting:
      job.path.unlink(missing_ok=True)

  async def delete(self, video_id: str) -> VideoDeleteResponse:
    """Delete a terminal or queued job; reject cancellation of active Ray inference.

    :param video_id: Job identifier.
    :returns: OpenAI deletion confirmation.
    """
    job = self._get(video_id)
    if job.status == "in_progress":
      raise ServeError(409,
                       "A video already executing in Ray cannot be cancelled.",
                       code="video_running")
    if job.task is not None and job.status == "queued":
      job.task.cancel()
      await asyncio.gather(job.task, return_exceptions=True)
    job.deleting = True
    self._jobs.pop(video_id, None)
    if job.active_downloads == 0:
      job.path.unlink(missing_ok=True)
    return VideoDeleteResponse(id=video_id, deleted=True)

  async def close(self) -> None:
    """Cancel queued jobs, wait for active inference and stop accepting new jobs."""
    if self._closed:
      return
    self._closed = True
    jobs = list(self._jobs.values())
    for job in jobs:
      if job.status == "queued" and job.task is not None:
        job.task.cancel()
    await asyncio.gather(*(job.task for job in jobs if job.task is not None),
                         return_exceptions=True)
