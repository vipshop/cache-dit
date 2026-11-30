"""FastAPI application factory for cache_dit.serve."""

import io
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError

from ...logger import init_logger
from .engine import ServeEngine
from .protocol import ImageGenerationRequest, ServeError, error_response

logger = init_logger(__name__)


def create_app(example, args) -> FastAPI:
  """Create the HTTP application around one already initialized Example.

  :param example: Example whose setup and warmup have completed.
  :param args: Parsed serve CLI arguments.
  :returns: Configured FastAPI application.
  """
  engine = ServeEngine(
    example,
    served_model_name=args.served_model_name or args.example,
    output_dir=args.output_dir,
    public_url=args.public_url,
  )

  @asynccontextmanager
  async def lifespan(_app: FastAPI):
    yield
    import asyncio

    await asyncio.to_thread(engine.close)

  app = FastAPI(title="cache-dit OpenAI-compatible image server", lifespan=lifespan)
  app.state.engine = engine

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
    record = engine.store.get(image_id)
    return FileResponse(record.path, media_type=record.media_type, filename=record.path.name)

  return app
