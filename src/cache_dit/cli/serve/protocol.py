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
