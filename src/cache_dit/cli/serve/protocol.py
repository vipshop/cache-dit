"""OpenAI-compatible request, response and error models."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict


class ServeError(Exception):
  """An error that can be returned using the OpenAI error envelope."""

  def __init__(
    self,
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: str = "invalid_value",
  ):
    super().__init__(message)
    self.status_code = status_code
    self.message = message
    self.error_type = error_type
    self.param = param
    self.code = code


class ImageGenerationRequest(BaseModel):
  """Request body for ``POST /v1/images/generations``."""

  model_config = ConfigDict(extra="allow")

  model: Optional[str] = None
  prompt: str
  n: int = 1
  size: Optional[str] = None
  response_format: Literal["b64_json", "url"] = "b64_json"
  output_format: Literal["png", "jpeg", "webp"] = "jpeg"
  seed: Optional[int] = None
  num_inference_steps: Optional[int] = None
  guidance_scale: Optional[float] = None
  true_cfg_scale: Optional[float] = None
  negative_prompt: Optional[str] = None
  quality: Optional[str] = None
  style: Optional[str] = None
  moderation: Optional[str] = None
  user: Optional[str] = None
  background: Optional[str] = None
  output_compression: Optional[int] = None
  partial_images: Optional[int] = None
  stream: Optional[bool] = None


class ImageData(BaseModel):
  """One generated image, encoded inline or referenced by URL."""

  b64_json: Optional[str] = None
  url: Optional[str] = None


class ImagesResponse(BaseModel):
  """OpenAI-compatible images response with cache-dit diagnostics."""

  created: int
  data: list[ImageData]
  size: str
  seed: int
  model: str
  inference_time_s: float
  output_format: str
  output_bytes: int
  serialization_time_s: float


class VideoCreateRequest(BaseModel):
  """Request body for ``POST /v1/videos`` with cache-dit sampling extensions."""

  model_config = ConfigDict(extra="allow")

  model: Optional[str] = None
  prompt: str
  seconds: Optional[str | int | float] = None
  size: Optional[str] = None
  input_reference: Optional[Any] = None
  n: int = 1
  num_frames: Optional[int] = None
  fps: Optional[float] = None
  seed: Optional[int] = None
  num_inference_steps: Optional[int] = None
  guidance_scale: Optional[float] = None
  true_cfg_scale: Optional[float] = None
  negative_prompt: Optional[str] = None
  stream: Optional[bool] = None


class VideoError(BaseModel):
  """Failure attached to a completed video job."""

  code: str
  message: str


class VideoResponse(BaseModel):
  """OpenAI-compatible asynchronous video job and cache-dit diagnostics."""

  id: str
  object: Literal["video"] = "video"
  model: str
  status: Literal["queued", "in_progress", "completed", "failed"]
  progress: int
  created_at: int
  completed_at: Optional[int] = None
  expires_at: Optional[int] = None
  remixed_from_video_id: Optional[str] = None
  seconds: str
  size: str
  error: Optional[VideoError] = None
  num_frames: int
  fps: float
  seed: int
  inference_time_s: Optional[float] = None
  serialization_time_s: Optional[float] = None
  output_bytes: Optional[int] = None
  audio_sampling_rate: Optional[int] = None


class VideoListResponse(BaseModel):
  """Stable cursor page of video jobs."""

  object: Literal["list"] = "list"
  data: list[VideoResponse]
  first_id: Optional[str] = None
  last_id: Optional[str] = None
  has_more: bool


class VideoDeleteResponse(BaseModel):
  """Confirmation that a video record and its local content were deleted."""

  id: str
  object: Literal["video.deleted"] = "video.deleted"
  deleted: bool


class ErrorDetail(BaseModel):
  """OpenAI error detail."""

  message: str
  type: str
  param: Optional[str] = None
  code: Optional[str] = None


class ErrorResponse(BaseModel):
  """OpenAI error envelope."""

  error: ErrorDetail


def error_response(error: ServeError) -> dict[str, Any]:
  """Convert a serve error to its HTTP payload.

  :param error: Error raised by protocol, mapping or engine code.
  :returns: JSON-compatible error envelope.
  """
  return {
    "error": {
      "message": error.message,
      "type": error.error_type,
      "param": error.param,
      "code": error.code,
    }
  }
