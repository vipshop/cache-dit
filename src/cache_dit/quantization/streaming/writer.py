"""Bounded multi-file safetensors writer for streaming quantization."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import time
from typing import Any

import torch

from ...logger import init_logger

logger = init_logger(__name__)

_FP4_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)


@dataclass(frozen=True)
class TensorRecord:
  """One tensor stored in a streaming output shard."""

  key: str
  shape: tuple[int, ...]
  dtype: str
  bytes: int
  sha256: str

  def to_dict(self) -> dict[str, Any]:
    """:returns: JSON-ready tensor metadata."""

    return {
      "key": self.key,
      "shape": list(self.shape),
      "dtype": self.dtype,
      "bytes": self.bytes,
      "sha256": self.sha256,
    }


@dataclass(frozen=True)
class FileRecord:
  """One completed streaming output shard."""

  name: str
  size_bytes: int
  tensors: tuple[TensorRecord, ...]
  indivisible: bool = False

  def to_dict(self) -> dict[str, Any]:
    """:returns: JSON-ready file metadata."""

    return {
      "name": self.name,
      "size_bytes": self.size_bytes,
      "indivisible": self.indivisible,
      "tensors": [record.to_dict() for record in self.tensors],
    }


def storage_dtype_name(dtype: torch.dtype) -> str:
  """Return the manifest string for a torch dtype.

  :param dtype: Torch dtype.
  :returns: Stable ``torch.<name>`` representation.
  """

  return str(dtype)


def _fsync_file(path: Path) -> None:
  descriptor = os.open(path, os.O_RDONLY)
  try:
    os.fsync(descriptor)
  finally:
    os.close(descriptor)


def _prepare_storage(tensor: torch.Tensor) -> torch.Tensor:
  """Move a tensor to CPU for pending storage, viewing packed FP4 as uint8.

  :param tensor: Tensor to store.
  :returns: CPU tensor suitable for safetensors saving.
  """

  tensor = tensor.detach()
  if _FP4_DTYPE is not None and tensor.dtype == _FP4_DTYPE:
    tensor = tensor.contiguous().view(torch.uint8)
  if tensor.device.type != "cpu":
    tensor = tensor.cpu()
  return tensor


def storage_tensor_sha256(tensor: torch.Tensor) -> str:
  """Hash the exact contiguous storage bytes written for one tensor.

  Packed FP4 tensors must already have their writer-facing uint8 view. The uint8 view also covers
  other dtypes without converting their values or including unused storage capacity.

  :param tensor: CPU tensor in its storage layout.
  :returns: Hex SHA-256 digest of the contiguous payload bytes.
  """

  if tensor.device.type != "cpu":
    raise ValueError("Streaming content hashes require a CPU storage tensor.")
  stored = tensor.detach().contiguous()
  if stored.numel() == 0:
    return hashlib.sha256(b"").hexdigest()
  byte_view = stored.reshape(-1).view(torch.uint8).numpy()
  return hashlib.sha256(memoryview(byte_view)).hexdigest()


def verify_streaming_tensor_sha256(
  handle: Any,
  key: str,
  expected: str,
  *,
  context: str = "Streaming tensor",
) -> torch.Tensor:
  """Read a tensor once, verify its storage digest, and return it for optional assignment.

  :param handle: Open safetensors-compatible handle.
  :param key: Tensor key to read.
  :param expected: Expected hex SHA-256 digest.
  :param context: Artifact description used in errors.
  :returns: The verified tensor without a second read.
  """

  try:
    stored = handle.get_tensor(key)
    actual = storage_tensor_sha256(stored)
  except Exception as exc:
    raise ValueError(f"{context} {key!r} cannot be read and hashed: {exc}") from exc
  if actual != expected:
    raise ValueError(f"{context} {key!r} SHA-256 mismatch: expected={expected}, actual={actual}.")
  return stored


def _materialize_for_flush(
  pending: dict[str, torch.Tensor],
  seen_storages: set[int],
) -> dict[str, torch.Tensor]:
  """Make pending tensors contiguous and remove storage aliasing before saving.

  :param pending: Pending key to tensor mapping.
  :param seen_storages: Storage pointers already emitted in this file.
  :returns: Contiguous tensors that own their storage.
  """

  state: dict[str, torch.Tensor] = {}
  for key, tensor in pending.items():
    current = tensor if tensor.is_contiguous() else tensor.contiguous()
    byte_count = current.numel() * current.element_size()
    if byte_count == 0:
      state[key] = current
      continue
    storage = current.untyped_storage()
    pointer = storage.data_ptr()
    owns_storage = (current.storage_offset() == 0 and storage.nbytes() == byte_count)
    if not owns_storage or pointer in seen_storages:
      current = current.clone()
      pointer = current.untyped_storage().data_ptr()
    seen_storages.add(pointer)
    state[key] = current
  return state


class ShardedSafetensorsWriter:
  """Write tensors into size-bounded safetensors shards with atomic renames.

  Pending tensors are kept on CPU and flushed whenever adding another tensor would exceed
  ``shard_size_bytes``. A single tensor larger than the budget is written as its own file and
  marked ``indivisible`` because it cannot be split further.
  """

  def __init__(
    self,
    component_dir: str | os.PathLike[str],
    shard_size_bytes: int,
    *,
    start_file_index: int = 0,
    existing_keys: Sequence[str] = (),
    on_file_written: Callable[[FileRecord], None] | None = None,
  ) -> None:
    """Initialize the writer.

    :param component_dir: Directory that receives ``weights-*.safetensors`` files.
    :param shard_size_bytes: Maximum pending payload bytes per output shard.
    :param start_file_index: First numeric shard index (resume continues after existing files).
    :param existing_keys: Keys already present in resumed files; duplicates are rejected.
    :param on_file_written: Optional callback invoked after each atomic file rename.
    """

    if not isinstance(shard_size_bytes, int) or shard_size_bytes <= 0:
      raise ValueError(f"shard_size_bytes must be a positive integer, got {shard_size_bytes!r}.")
    self.component_dir = Path(component_dir)
    self.component_dir.mkdir(parents=True, exist_ok=True)
    self.shard_size_bytes = shard_size_bytes
    self._pending: dict[str, torch.Tensor] = {}
    self._pending_meta: dict[str, TensorRecord] = {}
    self._pending_bytes = 0
    self._existing_keys = set(existing_keys)
    self._emitted_keys: set[str] = set()
    self._next_index = int(start_file_index)
    self._files: list[FileRecord] = []
    self._on_file_written = on_file_written
    self.output_bytes = 0
    self.io_seconds = 0.0

  @property
  def pending_bytes(self) -> int:
    """:returns: Payload bytes currently buffered on CPU."""

    return self._pending_bytes

  @property
  def file_records(self) -> tuple[FileRecord, ...]:
    """:returns: Shard metadata written by this writer instance."""

    return tuple(self._files)

  @property
  def next_file_index(self) -> int:
    """:returns: Next shard index this writer will use."""

    return self._next_index

  @property
  def emitted_keys(self) -> set[str]:
    """:returns: Keys already written or pending."""

    return self._emitted_keys | set(self._pending)

  @staticmethod
  def prepare_storage(tensor: torch.Tensor) -> torch.Tensor:
    """:returns: CPU storage-layout tensor exactly as the writer would save it."""

    return _prepare_storage(tensor)

  def _check_new_key(self, key: str) -> None:
    if not isinstance(key, str) or not key:
      raise ValueError(f"Streaming tensor keys must be non-empty strings, got {key!r}.")
    if key in self._existing_keys or key in self._emitted_keys or key in self._pending:
      raise ValueError(f"Streaming tensor {key!r} was already written or is pending.")

  def add(self, key: str, tensor: torch.Tensor) -> None:
    """Buffer one tensor for the next shard flush.

    :param key: Tensor key written to safetensors.
    :param tensor: Tensor on CPU or CUDA; CUDA tensors are copied to CPU immediately.
    """

    if not isinstance(tensor, torch.Tensor):
      raise TypeError(f"Streaming writer expects a torch.Tensor for {key!r}, "
                      f"got {type(tensor).__name__}.")
    self._check_new_key(key)
    stored = _prepare_storage(tensor)
    byte_count = stored.numel() * stored.element_size()
    shape = tuple(int(value) for value in stored.shape)
    dtype = storage_dtype_name(stored.dtype)
    if self._pending and self._pending_bytes + byte_count > self.shard_size_bytes:
      self.flush()
    self._pending[key] = stored
    self._pending_meta[key] = TensorRecord(key=key,
                                           shape=shape,
                                           dtype=dtype,
                                           bytes=byte_count,
                                           sha256="")
    self._pending_bytes += byte_count
    if self._pending_bytes > self.shard_size_bytes:
      # The only pending tensor is larger than the budget: emit it as an indivisible shard.
      self.flush()

  def flush(self) -> FileRecord | None:
    """Write all pending tensors to one atomically renamed shard file.

    :returns: Metadata of the written shard, or ``None`` when nothing was pending.
    """

    from safetensors.torch import save_file

    if not self._pending:
      return None
    started = time.monotonic()
    pending = self._pending
    pending_meta = self._pending_meta
    total_pending = self._pending_bytes
    self._pending = {}
    self._pending_meta = {}
    self._pending_bytes = 0

    name = f"weights-{self._next_index:05d}.safetensors"
    final_path = self.component_dir / name
    if final_path.exists():
      raise FileExistsError(f"Streaming output shard already exists: {final_path}")
    partial_path = self.component_dir / f"{name}.partial"
    state = _materialize_for_flush(pending, set())
    indivisible = len(state) == 1 and total_pending > self.shard_size_bytes
    try:
      save_file(state, str(partial_path))
      _fsync_file(partial_path)
      os.replace(partial_path, final_path)
    except Exception:
      if partial_path.exists():
        partial_path.unlink()
      raise
    size_bytes = final_path.stat().st_size
    tensors = tuple(
      TensorRecord(key=pending_meta[key].key,
                   shape=pending_meta[key].shape,
                   dtype=pending_meta[key].dtype,
                   bytes=pending_meta[key].bytes,
                   sha256=storage_tensor_sha256(state[key])) for key in pending)
    record = FileRecord(name=name, size_bytes=size_bytes, tensors=tensors, indivisible=indivisible)
    self._next_index += 1
    self._files.append(record)
    for tensor_record in tensors:
      self._emitted_keys.add(tensor_record.key)
    self.output_bytes += sum(tensor_record.bytes for tensor_record in tensors)
    logger.debug("Wrote streaming shard %s (%d tensors, %d bytes).", name, len(tensors), size_bytes)
    if self._on_file_written is not None:
      try:
        self._on_file_written(record)
      except Exception:
        logger.exception("Streaming journal update failed after writing %s.", name)
        raise
    self.io_seconds += time.monotonic() - started
    return record

  def close(self) -> tuple[FileRecord, ...]:
    """Flush pending tensors and return every shard written by this writer.

    :returns: Shard metadata records in write order.
    """

    self.flush()
    return self.file_records
