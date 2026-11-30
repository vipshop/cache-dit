"""Generated image persistence and lookup."""

import base64
import io
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .protocol import ServeError

_FORMATS = {
  "png": ("PNG", ".png", "image/png"),
  "jpeg": ("JPEG", ".jpg", "image/jpeg"),
  "webp": ("WEBP", ".webp", "image/webp"),
}


@dataclass
class OutputRecord:
  """One generated file and its response metadata."""

  id: str
  path: Path
  size: str
  created: int
  seed: int
  output_format: str

  @property
  def media_type(self) -> str:
    return _FORMATS[self.output_format][2]


class OutputStore:
  """Store generated images on disk with a small in-memory index."""

  def __init__(self, output_dir: str):
    self.output_dir = Path(output_dir)
    self.output_dir.mkdir(parents=True, exist_ok=True)
    self._records: dict[str, OutputRecord] = {}

  def save(self, image: Image.Image, *, output_format: str, seed: int, size: str,
           include_b64: bool) -> tuple[OutputRecord, str | None, int]:
    """Encode and save an image, optionally returning its base64 payload.

    :param image: Generated PIL image.
    :param output_format: ``png``, ``jpeg`` or ``webp``.
    :param seed: Seed used for this generation.
    :param size: Actual output size in ``WxH`` form.
    :param include_b64: Whether to base64-encode the in-memory image bytes.
    :returns: ``(record, optional base64 payload, encoded byte count)``.
    """
    if output_format not in _FORMATS:
      raise ServeError(400, f"Unsupported output_format {output_format!r}.", param="output_format")
    pil_format, extension, _media_type = _FORMATS[output_format]
    save_kwargs = {"quality": 95} if output_format == "jpeg" else {}
    if output_format == "jpeg" and image.mode != "RGB":
      image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format=pil_format, **save_kwargs)
    payload = buffer.getvalue()
    record = OutputRecord(
      id=f"img_{uuid.uuid4().hex}",
      path=self.output_dir / f"img_{uuid.uuid4().hex}{extension}",
      size=size,
      created=int(time.time()),
      seed=seed,
      output_format=output_format,
    )
    record.path.write_bytes(payload)
    self._records[record.id] = record
    b64_json = base64.b64encode(payload).decode("ascii") if include_b64 else None
    return record, b64_json, len(payload)

  def get(self, image_id: str) -> OutputRecord:
    """Return one stored image record or raise a 404 error.

    :param image_id: Identifier returned in an image URL.
    :returns: Stored output record.
    """
    record = self._records.get(image_id)
    if record is None:
      raise ServeError(404,
                       f"Unknown image id {image_id!r}.",
                       error_type="invalid_request_error",
                       code="not_found")
    return record
