"""FastAPI application factory for cache_dit.serve."""

import io
import json
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from starlette.background import BackgroundTask

from ...logger import init_logger
from .engine import ServeEngine
from .protocol import ImageGenerationRequest, ServeError, VideoCreateRequest, error_response
from .video import VideoJobManager

logger = init_logger(__name__)


class _ReleasingFileResponse(FileResponse):
  """File response that always releases its pinned store record, even on failures."""

  def __init__(self, path, *, release: Callable[[], None], **kwargs) -> None:
    super().__init__(path, **kwargs)
    self._release = release
    self._released = False

  def _release_once(self) -> None:
    if self._released:
      return
    self._released = True
    self._release()

  async def __call__(self, scope, receive, send) -> None:
    try:
      await super().__call__(scope, receive, send)
    finally:
      self._release_once()


def create_app(model, args) -> FastAPI:
  """Create the HTTP application around one already initialized ModelAdapter.

  :param model: ModelAdapter whose setup and warmup have completed.
  :param args: Parsed serve CLI arguments.
  :returns: Configured FastAPI application.
  """
  engine = ServeEngine(
    model,
    served_model_name=args.served_model_name or args.model,
    output_dir=args.output_dir,
    public_url=args.public_url,
    max_history=getattr(args, "max_history", 256),
    request_timeout_s=getattr(args, "request_timeout", None),
  )
  videos = VideoJobManager(
    engine,
    max_history=getattr(args, "max_history", 256),
    max_queue_depth=getattr(args, "max_queue_depth", None),
    shutdown_grace_timeout_s=getattr(args, "shutdown_grace_timeout", 5.0),
  )

  @asynccontextmanager
  async def lifespan(_app: FastAPI):
    yield
    import asyncio

    try:
      try:
        await videos.close()
      except Exception:
        logger.exception("Failed to close video jobs cleanly; closing the engine anyway.")
    finally:
      await asyncio.to_thread(engine.close)

  app = FastAPI(title="cache-dit OpenAI-compatible media server", lifespan=lifespan)
  app.state.engine = engine
  app.state.videos = videos

  @app.exception_handler(ServeError)
  async def handle_serve_error(_request: Request, error: ServeError):
    return JSONResponse(status_code=error.status_code, content=error_response(error))

  @app.exception_handler(RequestValidationError)
  async def handle_validation_error(_request: Request, error: RequestValidationError):
    serve_error = ServeError(422, str(error.errors()), code="validation_error")
    return JSONResponse(status_code=422, content=error_response(serve_error))

  @app.exception_handler(Exception)
  async def handle_unexpected_error(_request: Request, error: Exception):
    logger.exception("Unhandled serve error: %s", error)
    serve_error = ServeError(500, str(error), error_type="server_error", code="inference_failed")
    return JSONResponse(status_code=500, content=error_response(serve_error))

  def authorize(request: Request) -> None:
    expected = args.api_key
    if expected and request.headers.get("Authorization") != f"Bearer {expected}":
      raise ServeError(401,
                       "Missing or invalid bearer token.",
                       error_type="authentication_error",
                       code="unauthorized")

  @app.get("/health")
  async def health():
    return engine.health()

  @app.get("/v1/models")
  async def models(request: Request):
    authorize(request)
    return engine.models()

  @app.get("/v1/models/{model_id}")
  async def model_info(model_id: str, request: Request):
    authorize(request)
    models = engine.models()
    if model_id != models["data"][0]["id"]:
      raise ServeError(404, f"Unknown model {model_id!r}.", code="not_found")
    return models["data"][0]

  async def parse_video_request(request: Request) -> dict:
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("application/json"):
      try:
        raw = await request.json()
      except json.JSONDecodeError as exc:
        raise ServeError(400, "Malformed JSON request body.", code="invalid_json") from exc
    elif content_type.startswith("multipart/form-data"):
      form = await request.form()
      if "input_reference" in form:
        raise ServeError(400,
                         "input_reference is not supported by this T2V/T2VA server.",
                         param="input_reference",
                         code="unsupported_value")
      raw = dict(form)
    else:
      raise ServeError(400,
                       "Videos create requires JSON or multipart/form-data.",
                       code="invalid_content_type")
    try:
      return VideoCreateRequest.model_validate(raw).model_dump()
    except ValidationError as exc:
      raise ServeError(422, str(exc), code="validation_error") from exc

  @app.post("/v1/videos")
  async def create_video(request: Request):
    authorize(request)
    return videos.create(await parse_video_request(request))

  @app.get("/v1/videos")
  async def list_videos(
    request: Request,
    after: Optional[str] = None,
    limit: int = 20,
    order: str = "desc",
  ):
    authorize(request)
    return videos.list(after=after, limit=limit, order=order)

  @app.get("/v1/videos/{video_id}")
  async def retrieve_video(video_id: str, request: Request):
    authorize(request)
    return videos.retrieve(video_id)

  @app.get("/v1/videos/{video_id}/content")
  async def video_content(video_id: str, request: Request, variant: Optional[str] = None):
    authorize(request)
    job = videos.acquire_content(video_id, variant=variant)
    return FileResponse(
      job.path,
      media_type="video/mp4",
      filename=job.path.name,
      background=BackgroundTask(videos.release_content, job),
    )

  @app.delete("/v1/videos/{video_id}")
  async def delete_video(video_id: str, request: Request):
    authorize(request)
    return await videos.delete(video_id)

  @app.post("/v1/videos/{video_id}/remix")
  async def remix_video(video_id: str, request: Request):
    authorize(request)
    raise ServeError(400, "Video remix is not supported.", code="unsupported_value")

  @app.post("/v1/images/generations")
  async def generations(payload: ImageGenerationRequest, request: Request):
    authorize(request)
    return await engine.run(payload.model_dump(), base_url=str(request.base_url))

  async def read_image(upload: UploadFile, *, decode_mask: bool = False) -> Image.Image:
    max_bytes = args.max_image_mb * 1024 * 1024
    content = await upload.read(max_bytes + 1)
    param = "mask" if decode_mask else "image"
    if len(content) > max_bytes:
      raise ServeError(400,
                       f"Uploaded image exceeds --max-image-mb={args.max_image_mb}.",
                       param=param,
                       code="image_too_large")
    try:
      image = Image.open(io.BytesIO(content))
      if decode_mask:
        if image.mode not in ("RGBA", "LA") and "transparency" not in image.info:
          raise ServeError(400,
                           "OpenAI image masks require an alpha channel.",
                           param="mask",
                           code="invalid_mask")
        alpha = image.convert("RGBA").getchannel("A")
        return alpha.point(lambda value: 255 - value)
      return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
      raise ServeError(400, f"Cannot decode uploaded image {upload.filename!r}.",
                       param=param) from exc

  @app.post("/v1/images/edits")
  async def edits(
      request: Request,
      image: Optional[list[UploadFile]] = File(None),
      image_array: Optional[list[UploadFile]] = File(None, alias="image[]"),
      prompt: str = Form(...),
      mask: Optional[UploadFile] = File(None),
      model: Optional[str] = Form(None),
      n: int = Form(1),
      size: Optional[str] = Form(None),
      response_format: str = Form("b64_json"),
      output_format: str = Form("jpeg"),
      seed: Optional[int] = Form(None),
      num_inference_steps: Optional[int] = Form(None),
      guidance_scale: Optional[float] = Form(None),
      true_cfg_scale: Optional[float] = Form(None),
      negative_prompt: Optional[str] = Form(None),
      quality: Optional[str] = Form(None),
      style: Optional[str] = Form(None),
      moderation: Optional[str] = Form(None),
      user: Optional[str] = Form(None),
      background: Optional[str] = Form(None),
      output_compression: Optional[int] = Form(None),
      partial_images: Optional[int] = Form(None),
      stream: Optional[bool] = Form(None),
  ):
    authorize(request)
    if response_format not in ("b64_json", "url"):
      raise ServeError(400, "response_format must be b64_json or url.", param="response_format")
    if output_format not in ("png", "jpeg", "webp"):
      raise ServeError(400, "output_format must be png, jpeg or webp.", param="output_format")
    uploads = [*(image or []), *(image_array or [])]
    if not uploads:
      raise ServeError(400,
                       "At least one input image is required.",
                       param="image",
                       code="missing_image")
    images = [await read_image(upload) for upload in uploads]
    mask_image = await read_image(mask, decode_mask=True) if mask is not None else None
    data = {
      "model": model,
      "prompt": prompt,
      "n": n,
      "size": size,
      "response_format": response_format,
      "output_format": output_format,
      "seed": seed,
      "num_inference_steps": num_inference_steps,
      "guidance_scale": guidance_scale,
      "true_cfg_scale": true_cfg_scale,
      "negative_prompt": negative_prompt,
      "quality": quality,
      "style": style,
      "moderation": moderation,
      "user": user,
      "background": background,
      "output_compression": output_compression,
      "partial_images": partial_images,
      "stream": stream,
    }
    return await engine.run(data, images=images, mask=mask_image, base_url=str(request.base_url))

  @app.get("/v1/images/{image_id}/content")
  async def image_content(image_id: str, request: Request):
    authorize(request)
    record = engine.store.acquire_content(image_id)
    try:
      return _ReleasingFileResponse(
        record.path,
        media_type=record.media_type,
        filename=record.path.name,
        release=lambda: engine.store.release_content(record),
      )
    except Exception:
      engine.store.release_content(record)
      raise

  return app
