"""Generated image persistence and lookup."""

import base64
import io
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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
  active_downloads: int = 0
  deleting: bool = False

  @property
  def media_type(self) -> str:
    return _FORMATS[self.output_format][2]


class OutputStore:
  """Store generated images on disk with a bounded in-memory index."""

  def __init__(self, output_dir: str, max_records: Optional[int] = 256):
    if max_records is not None and max_records < 1:
      raise ValueError("max_records must be a positive integer or None.")
    self.output_dir = Path(output_dir)
    self.output_dir.mkdir(parents=True, exist_ok=True)
    self.max_records = max_records
    self._records: dict[str, OutputRecord] = {}
    # `save` runs in worker threads, `release_content` in the response thread pool and
    # `acquire_content`/`_drop` on the event loop, so the index and pin counts share an RLock.
    self._lock = threading.RLock()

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
    token = uuid.uuid4().hex
    record = OutputRecord(
      id=f"img_{token}",
      path=self.output_dir / f"img_{token}{extension}",
      size=size,
      created=int(time.time()),
      seed=seed,
      output_format=output_format,
    )
    record.path.write_bytes(payload)
    with self._lock:
      self._records[record.id] = record
      self._prune()
    b64_json = base64.b64encode(payload).decode("ascii") if include_b64 else None
    return record, b64_json, len(payload)

  def _drop(self, image_id: str) -> OutputRecord | None:
    with self._lock:
      record = self._records.pop(image_id, None)
      if record is None:
        return None
      record.deleting = True
      if record.active_downloads == 0:
        record.path.unlink(missing_ok=True)
      return record

  def _prune(self) -> None:
    if self.max_records is None:
      return
    with self._lock:
      while len(self._records) > self.max_records:
        self._drop(next(iter(self._records)))

  def acquire_content(self, image_id: str) -> OutputRecord:
    """Pin one stored image so eviction keeps its file until the download finishes.

    :param image_id: Identifier returned in an image URL.
    :returns: Stored output record that must be passed to :meth:`release_content`.
    """
    with self._lock:
      record = self.get(image_id)
      record.active_downloads += 1
      return record

  def release_content(self, record: OutputRecord) -> None:
    """Release one pinned download and unlink an evicted record after its last reader.

    :param record: Previously acquired stored output record.
    :returns: None.
    """
    with self._lock:
      record.active_downloads -= 1
      if record.active_downloads == 0 and record.deleting:
        record.path.unlink(missing_ok=True)

  def get(self, image_id: str) -> OutputRecord:
    """Return one stored image record or raise a 404 error.

    :param image_id: Identifier returned in an image URL.
    :returns: Stored output record.
    """
    with self._lock:
      record = self._records.get(image_id)
    if record is None:
      raise ServeError(404,
                       f"Unknown image id {image_id!r}.",
                       error_type="invalid_request_error",
                       code="not_found")
    return record
