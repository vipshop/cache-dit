"""Generated image persistence and lookup."""

import base64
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

  def save(self, image: Image.Image, *, output_format: str, seed: int,
           size: str) -> tuple[OutputRecord, str]:
    """Save an image and return its record and base64 payload.

    :param image: Generated PIL image.
    :param output_format: ``png``, ``jpeg`` or ``webp``.
    :param seed: Seed used for this generation.
    :param size: Actual output size in ``WxH`` form.
    :returns: ``(record, base64 encoded bytes)``.
    """
    if output_format not in _FORMATS:
      raise ServeError(400, f"Unsupported output_format {output_format!r}.", param="output_format")
    pil_format, extension, _media_type = _FORMATS[output_format]
    record = OutputRecord(
      id=f"img_{uuid.uuid4().hex}",
      path=self.output_dir / f"img_{uuid.uuid4().hex}{extension}",
      size=size,
      created=int(time.time()),
      seed=seed,
      output_format=output_format,
    )
    image.save(record.path, format=pil_format)
    self._records[record.id] = record
    return record, base64.b64encode(record.path.read_bytes()).decode("ascii")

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
