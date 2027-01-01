"""Crash-safe journal and index helpers for streaming quantization artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import torch
from safetensors import safe_open

from .writer import (
  FileRecord,
  TensorRecord,
  storage_tensor_sha256,
  verify_streaming_tensor_sha256,
)

JOURNAL_FILENAME = "streaming_journal.json"
INDEX_FILENAME = "streaming_index.json"
STREAMING_FORMAT_VERSION = 1
_SHARD_NAME_RE = re.compile(r"^weights-(\d{5,})\.safetensors$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_SAFETENSORS_DTYPE_NAMES = {
  "F64": "torch.float64",
  "F32": "torch.float32",
  "F16": "torch.float16",
  "BF16": "torch.bfloat16",
  "I64": "torch.int64",
  "I32": "torch.int32",
  "I16": "torch.int16",
  "I8": "torch.int8",
  "U8": "torch.uint8",
  "BOOL": "torch.bool",
  "F8_E4M3": "torch.float8_e4m3fn",
  "F8_E5M2": "torch.float8_e5m2",
  "F8_E4M3FNUZ": "torch.float8_e4m3fnuz",
  "F8_E5M2FNUZ": "torch.float8_e5m2fnuz",
  "C64": "torch.complex64",
  "U64": "torch.uint64",
  "U32": "torch.uint32",
  "U16": "torch.uint16",
}


def canonical_digest(payload: Any) -> str:
  """Hash a JSON-compatible payload deterministically.

  :param payload: JSON-safe object.
  :returns: Hex SHA-256 digest.
  """

  text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
  return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json_atomic(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
  """Write JSON through a ``.partial`` file and atomically replace the target.

  :param path: Destination path.
  :param payload: JSON-safe mapping.
  """

  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  partial = path.with_name(f"{path.name}.partial")
  try:
    with partial.open("w", encoding="utf-8") as handle:
      json.dump(payload, handle, indent=2, sort_keys=True)
      handle.write("\n")
      handle.flush()
      os.fsync(handle.fileno())
    os.replace(partial, path)
  except Exception:
    if partial.exists():
      partial.unlink()
    raise


def read_json_strict(path: str | os.PathLike[str], kind: str) -> dict[str, Any]:
  """Read a JSON object and fail closed on missing/corrupt files.

  :param path: JSON file path.
  :param kind: Human-readable artifact name for error messages.
  :returns: Parsed JSON object.
  """

  path = Path(path)
  if not path.is_file():
    raise FileNotFoundError(f"{kind} not found: {path}")
  try:
    with path.open("r", encoding="utf-8") as handle:
      payload = json.load(handle)
  except (OSError, json.JSONDecodeError) as exc:
    raise ValueError(f"Corrupt {kind} at {path}: {exc}") from exc
  if not isinstance(payload, dict):
    raise ValueError(f"{kind} at {path} must contain a JSON object.")
  return payload


def validate_relative_artifact_name(name: Any, kind: str) -> str:
  """Validate a single relative file name inside a component directory.

  :param name: Raw file name.
  :param kind: Artifact name for error messages.
  :returns: The validated name.
  """

  if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
    raise ValueError(f"Invalid {kind} file name {name!r}; expected a relative file name.")
  return name


def safetensors_dtype_to_torch_name(code: str) -> str:
  """Map a safetensors dtype code to a ``torch.<name>`` string.

  :param code: Dtype code reported by ``safe_open.get_slice(...).get_dtype()``.
  :returns: Matching torch dtype string.
  """

  resolved = _SAFETENSORS_DTYPE_NAMES.get(str(code))
  if resolved is None:
    raise ValueError(f"Unsupported safetensors dtype code {code!r}.")
  return resolved


def _torch_dtype_from_name(name: str) -> torch.dtype:
  if not name.startswith("torch."):
    raise ValueError(f"Unsupported dtype name {name!r}.")
  value = getattr(torch, name.split(".", 1)[1], None)
  if not isinstance(value, torch.dtype):
    raise ValueError(f"Unsupported dtype name {name!r}.")
  return value


def tensor_nbytes(shape: Sequence[int], dtype: str) -> int:
  """Return the expected payload bytes for a shape and torch dtype string.

  :param shape: Tensor shape.
  :param dtype: Torch dtype string such as ``torch.bfloat16``.
  :returns: Payload bytes.
  """

  count = 1
  for dim in shape:
    count *= int(dim)
  itemsize = torch.empty((), dtype=_torch_dtype_from_name(dtype)).element_size()
  return count * itemsize


def _file_records_to_payload(files: Sequence[FileRecord]) -> list[dict[str, Any]]:
  return [record.to_dict() for record in files]


def output_digest_from_files(files: Sequence[FileRecord]) -> str:
  """Hash the complete output layout recorded in the journal.

  :param files: Completed file records.
  :returns: Hex SHA-256 digest.
  """

  return canonical_digest(_file_records_to_payload(files))


def _file_index(name: str) -> int:
  match = _SHARD_NAME_RE.match(str(name))
  if match is None:
    raise ValueError(f"Invalid streaming shard file name {name!r}.")
  return int(match.group(1))


_REQUIRED_DIGESTS = ("source", "config", "tp_plan", "jobs", "output")
# Optional digests. `sidecar` records the calibration-span sidecar (None for DQ, the sidecar content
# digest for streaming PTQ) and `colwise_spans` records the reduced colwise SVDQ weight spans. Both are absent from
# journals written before they existed, so a missing key reads as `null` and every older journal
# stays resumable; native streaming journals record `colwise_spans: null`.
_OPTIONAL_DIGESTS = ("sidecar", "colwise_spans")


def _validate_optional_digest(value: Any, key: str, where: str) -> None:
  if value is None:
    return
  if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
    raise ValueError(f"Streaming journal {key} digest at {where} must be a 64-character "
                     f"lowercase hex string or null, got {value!r}.")


class StreamingJournal:
  """Persistent journal tracking streaming source digests and completed shards."""

  def __init__(self, path: Path, payload: dict[str, Any]) -> None:
    self.path = path
    self.payload = payload

  @property
  def component(self) -> str:
    return str(self.payload["component"])

  @property
  def tp_size(self) -> int:
    return int(self.payload["tp_size"])

  @property
  def tp_rank(self) -> int:
    return int(self.payload["tp_rank"])

  @property
  def shard_size_bytes(self) -> int:
    return int(self.payload["shard_size_bytes"])

  @property
  def completed(self) -> bool:
    return bool(self.payload["completed"])

  @property
  def digests(self) -> dict[str, str | None]:
    return dict(self.payload["digests"])

  @property
  def files(self) -> tuple[FileRecord, ...]:
    records = []
    for entry in self.payload["files"]:
      tensors = tuple(
        TensorRecord(key=item["key"],
                     shape=tuple(int(dim) for dim in item["shape"]),
                     dtype=item["dtype"],
                     bytes=int(item["bytes"]),
                     sha256=item["sha256"]) for item in entry["tensors"])
      records.append(
        FileRecord(name=entry["name"],
                   size_bytes=int(entry["size_bytes"]),
                   tensors=tensors,
                   indivisible=bool(entry["indivisible"])))
    return tuple(records)

  @property
  def output_bytes(self) -> int:
    return int(self.payload["output_bytes"])

  @classmethod
  def path_for(cls, component_dir: str | os.PathLike[str]) -> Path:
    """Return the journal path inside a component directory.

    :param component_dir: Component checkpoint directory.
    :returns: Journal path.
    """

    return Path(component_dir) / JOURNAL_FILENAME

  @classmethod
  def create(
    cls,
    component_dir: str | os.PathLike[str],
    *,
    component: str,
    tp_size: int,
    tp_rank: int,
    shard_size_bytes: int,
    digests: Mapping[str, str],
    sidecar_digest: str | None = None,
    colwise_spans_digest: str | None = None,
  ) -> "StreamingJournal":
    """Create and persist a fresh incomplete journal.

    :param component_dir: Component checkpoint directory.
    :param component: Pipeline component name.
    :param tp_size: Tensor-parallel degree baked into the checkpoint.
    :param tp_rank: Rank whose shard is being produced.
    :param shard_size_bytes: Output shard budget.
    :param digests: Source/config/TP-plan/job digests.
    :param sidecar_digest: Optional digest of the calibration sidecar the run consumed.
    :param colwise_spans_digest: Optional digest of the reduced colwise weight spans.
    :returns: The new journal.
    """

    if not isinstance(shard_size_bytes, int) or shard_size_bytes <= 0:
      raise ValueError(f"shard_size_bytes must be positive, got {shard_size_bytes!r}.")
    if not 0 <= tp_rank < tp_size:
      raise ValueError(f"tp_rank {tp_rank} is outside [0, {tp_size}).")
    _validate_optional_digest(sidecar_digest, "sidecar", str(component_dir))
    _validate_optional_digest(colwise_spans_digest, "colwise_spans", str(component_dir))
    resolved: dict[str, Any] = {
      name: str(digests.get(name, ""))
      for name in ("source", "config", "tp_plan", "jobs")
    }
    resolved["output"] = ""
    resolved["sidecar"] = sidecar_digest
    resolved["colwise_spans"] = colwise_spans_digest
    payload: dict[str, Any] = {
      "format_version": STREAMING_FORMAT_VERSION,
      "component": component,
      "tp_size": int(tp_size),
      "tp_rank": int(tp_rank),
      "shard_size_bytes": int(shard_size_bytes),
      "digests": resolved,
      "files": [],
      "completed": False,
      "output_bytes": 0,
    }
    path = cls.path_for(component_dir)
    journal = cls(path, payload)
    journal.save()
    return journal

  @classmethod
  def load(cls, component_dir: str | os.PathLike[str]) -> "StreamingJournal | None":
    """Load and schema-validate a journal, or return ``None`` when absent.

    :param component_dir: Component checkpoint directory.
    :returns: Loaded journal, or ``None``.
    """

    path = cls.path_for(component_dir)
    if not path.exists():
      return None
    payload = read_json_strict(path, "streaming journal")
    cls._validate_payload(payload, path)
    return cls(path, payload)

  @staticmethod
  def _validate_payload(payload: dict[str, Any], path: Path) -> None:
    if payload.get("format_version") != STREAMING_FORMAT_VERSION:
      raise ValueError(f"Unsupported streaming journal format_version at {path}: "
                       f"{payload.get('format_version')!r}.")
    component = payload.get("component")
    if not isinstance(component, str) or not component:
      raise ValueError(f"Streaming journal at {path} has no component name.")
    tp_size = payload.get("tp_size")
    tp_rank = payload.get("tp_rank")
    if not isinstance(tp_size, int) or tp_size < 1:
      raise ValueError(f"Streaming journal at {path} has invalid tp_size {tp_size!r}.")
    if not isinstance(tp_rank, int) or not 0 <= tp_rank < tp_size:
      raise ValueError(f"Streaming journal at {path} has invalid tp_rank {tp_rank!r}.")
    shard_size = payload.get("shard_size_bytes")
    if not isinstance(shard_size, int) or shard_size <= 0:
      raise ValueError(f"Streaming journal at {path} has invalid shard_size_bytes "
                       f"{shard_size!r}.")
    digests = payload.get("digests")
    if not isinstance(digests, dict) or not all(
        isinstance(digests.get(name), str) for name in _REQUIRED_DIGESTS):
      raise ValueError(f"Streaming journal at {path} has incomplete digests.")
    for name in _OPTIONAL_DIGESTS:
      _validate_optional_digest(digests.get(name), name, str(path))
    if not isinstance(payload.get("completed"), bool):
      raise ValueError(f"Streaming journal at {path} has invalid completed flag.")
    output_bytes = payload.get("output_bytes")
    if not isinstance(output_bytes, int) or output_bytes < 0:
      raise ValueError(f"Streaming journal at {path} has invalid output_bytes.")
    files = payload.get("files")
    if not isinstance(files, list):
      raise ValueError(f"Streaming journal at {path} has invalid files list.")
    seen_files: set[str] = set()
    seen_keys: set[str] = set()
    for entry in files:
      if not isinstance(entry, dict):
        raise ValueError(f"Corrupt file entry in streaming journal at {path}.")
      name = validate_relative_artifact_name(entry.get("name"), "streaming journal")
      if name in seen_files:
        raise ValueError(f"Duplicate streaming journal file {name!r} at {path}.")
      seen_files.add(name)
      if not isinstance(entry.get("size_bytes"), int) or entry["size_bytes"] <= 0:
        raise ValueError(f"Invalid file size for {name!r} in streaming journal at {path}.")
      if not isinstance(entry.get("indivisible"), bool):
        raise ValueError(f"Invalid indivisible flag for {name!r} in streaming journal at {path}.")
      tensors = entry.get("tensors")
      if not isinstance(tensors, list) or not tensors:
        raise ValueError(f"Streaming journal file {name!r} at {path} has no tensors.")
      for item in tensors:
        if not isinstance(item, dict):
          raise ValueError(f"Corrupt tensor entry in streaming journal at {path}.")
        key = item.get("key")
        if not isinstance(key, str) or not key or key in seen_keys:
          raise ValueError(
            f"Invalid or duplicate tensor key {key!r} in streaming journal at {path}.")
        seen_keys.add(key)
        shape = item.get("shape")
        if not isinstance(shape, list) or any(not isinstance(dim, int) or dim < 0 for dim in shape):
          raise ValueError(f"Invalid shape for tensor {key!r} in streaming journal at {path}.")
        dtype = item.get("dtype")
        if not isinstance(dtype, str) or not dtype.startswith("torch."):
          raise ValueError(f"Invalid dtype for tensor {key!r} in streaming journal at {path}.")
        if item.get("bytes") != tensor_nbytes(shape, dtype):
          raise ValueError(f"Byte size mismatch for tensor {key!r} in streaming journal at {path}.")
        sha256 = item.get("sha256")
        if not isinstance(sha256, str) or _SHA256_RE.fullmatch(sha256) is None:
          raise ValueError(f"Invalid SHA-256 for tensor {key!r} in streaming journal at {path}.")

  def save(self) -> None:
    """Persist the journal atomically."""

    write_json_atomic(self.path, self.payload)

  def record_file(self, record: FileRecord) -> None:
    """Append one completed shard record and persist the journal.

    :param record: Completed shard metadata.
    """

    self.payload["files"].append(record.to_dict())
    self.payload["output_bytes"] = int(self.payload["output_bytes"]) + sum(
      item.bytes for item in record.tensors)
    self.save()

  def mark_completed(self) -> None:
    """Mark the journal completed after every shard has been written and indexed."""

    self.payload["digests"]["output"] = output_digest_from_files(self.files)
    self.payload["completed"] = True
    self.save()

  def existing_keys(self) -> set[str]:
    """:returns: Keys already recorded in completed shards."""

    return {item.key for record in self.files for item in record.tensors}

  def next_file_index(self) -> int:
    """:returns: Next shard index after the recorded files."""

    indexes = []
    for record in self.files:
      stem = record.name.removeprefix("weights-").removesuffix(".safetensors")
      if stem.isdigit():
        indexes.append(int(stem))
    return max(indexes, default=-1) + 1

  def validate_resume(
    self,
    component_dir: str | os.PathLike[str],
    *,
    component: str,
    tp_size: int,
    tp_rank: int,
    shard_size_bytes: int,
    digests: Mapping[str, str],
    target_specs: Mapping[str, tuple[tuple[int, ...], str]] | None = None,
    expected_sidecar_digest: str | None = None,
    expected_colwise_spans_digest: str | None = None,
  ) -> tuple[FileRecord, ...]:
    """Validate every journaled artifact and the recorded digests for resume.

    :param component_dir: Component checkpoint directory.
    :param component: Expected pipeline component name.
    :param tp_size: Expected TP degree.
    :param tp_rank: Expected rank.
    :param shard_size_bytes: Requested shard budget; must match the recorded budget.
    :param digests: Current source/config/TP-plan/job digests.
    :param target_specs: Optional expected ``key -> (shape, stored dtype)`` geometry.
    :param expected_sidecar_digest: Optional calibration-sidecar digest the current run would
      consume; compared against the recorded ``sidecar`` digest before any per-tensor work.
    :param expected_colwise_spans_digest: Optional reduced colwise weight-span digest the current
      run computed; compared against the recorded ``colwise_spans`` digest before any per-tensor
      work.
    :returns: Verified complete file records.
    """

    for label, actual, expected in (
      ("component", self.component, component),
      ("tp_size", self.tp_size, int(tp_size)),
      ("tp_rank", self.tp_rank, int(tp_rank)),
      ("shard_size_bytes", self.shard_size_bytes, int(shard_size_bytes)),
    ):
      if actual != expected:
        raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: {label} "
                         f"{actual!r} does not match the requested {expected!r}.")
    recorded = self.digests
    for name in ("source", "config", "tp_plan", "jobs"):
      if recorded.get(name) != str(digests.get(name, "")):
        raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: {name} "
                         "digest changed since the journal was written.")
    if recorded.get("sidecar") != expected_sidecar_digest:
      raise ValueError(f"Resume sidecar mismatch at {component_dir}: recorded "
                       f"{recorded.get('sidecar')!r} != expected "
                       f"{expected_sidecar_digest!r}.")
    if recorded.get("colwise_spans") != expected_colwise_spans_digest:
      raise ValueError(f"Resume colwise smooth span digest mismatch at {component_dir}: recorded "
                       f"{recorded.get('colwise_spans')!r} != expected "
                       f"{expected_colwise_spans_digest!r}.")
    records = self.files
    expected_total = 0
    for position, record in enumerate(records):
      index = _file_index(record.name)
      if index != position:
        raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: journaled "
                         f"shard {record.name!r} is out of sequence (expected index {position}).")
      tensor_bytes = sum(item.bytes for item in record.tensors)
      expected_total += tensor_bytes
      expected_indivisible = len(record.tensors) == 1 and tensor_bytes > self.shard_size_bytes
      if record.indivisible != expected_indivisible:
        raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: shard "
                         f"{record.name!r} has an inconsistent indivisible flag.")
      if target_specs is not None:
        for item in record.tensors:
          spec = target_specs.get(item.key)
          if spec is None:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: journaled "
                             f"tensor {item.key!r} is not part of the binding.")
          shape, dtype = spec
          if tuple(item.shape) != tuple(shape) or item.dtype != dtype:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: journaled "
                             f"tensor {item.key!r} metadata ({tuple(item.shape)}, {item.dtype}) "
                             f"does not match the binding ({tuple(shape)}, {dtype}).")
    if expected_total != self.output_bytes:
      raise ValueError(f"Streaming journal at {self.path} has inconsistent output_bytes.")
    validate_artifact_files(component_dir, records)
    if self.completed:
      if recorded.get("output") != output_digest_from_files(records):
        raise ValueError(f"Streaming journal output digest mismatch at {component_dir}.")
    return records

  def adopt_unrecorded_shards(
    self,
    component_dir: str | os.PathLike[str],
    *,
    expected_specs: Mapping[str, tuple[tuple[int, ...], str]],
    shard_size_bytes: int,
  ) -> tuple[FileRecord, ...]:
    """Validate and atomically adopt unrecorded shard files left by an interrupted rename.

    Only files produced by :class:`ShardedSafetensorsWriter` with contiguous sequence numbers
    after the journaled shards, valid safetensors keys/shapes/dtypes from the binding, and a
    recomputed ``indivisible`` flag are adopted; any other artifact fails closed.

    :param component_dir: Component checkpoint directory.
    :param expected_specs: Expected ``key -> (shape, stored dtype)`` geometry from the binding.
    :param shard_size_bytes: Output shard budget used to recompute ``indivisible``.
    :returns: The adopted file records in sequence order.
    """

    root = Path(component_dir)
    known = {record.name for record in self.files}
    existing_keys = self.existing_keys()
    candidates = []
    for path in root.glob("weights-*.safetensors"):
      if path.name in known:
        continue
      match = _SHARD_NAME_RE.match(path.name)
      if match is None:
        raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unexpected "
                         f"artifact {path.name!r} is not a streaming shard file.")
      candidates.append((int(match.group(1)), path))
    candidates.sort()
    if not candidates:
      return ()
    next_index = self.next_file_index()
    adopted: list[FileRecord] = []
    seen_keys = set(existing_keys)
    for offset, (index, path) in enumerate(candidates):
      expected_index = next_index + offset
      if index != expected_index:
        raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                         f"shard {path.name!r} breaks contiguous shard numbering (expected "
                         f"index {expected_index}).")
      if not path.is_file():
        raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                         f"shard {path.name!r} is not a regular file.")
      try:
        handle = safe_open(str(path), framework="pt", device="cpu")
      except Exception as exc:
        raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                         f"shard {path.name!r} is corrupt: {exc}") from exc
      with handle:
        keys = list(handle.keys())
        if not keys:
          raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                           f"shard {path.name!r} has no tensors.")
        tensors = []
        total_bytes = 0
        for key in keys:
          if key in seen_keys:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                             f"shard {path.name!r} duplicates tensor {key!r}.")
          seen_keys.add(key)
          spec = expected_specs.get(key)
          if spec is None:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                             f"shard {path.name!r} has unknown tensor {key!r}.")
          shape, dtype = spec
          try:
            tensor_slice = handle.get_slice(key)
            actual_shape = tuple(int(dim) for dim in tensor_slice.get_shape())
            actual_dtype = safetensors_dtype_to_torch_name(tensor_slice.get_dtype())
          except Exception as exc:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                             f"shard {path.name!r} tensor {key!r} is unreadable: {exc}") from exc
          if actual_shape != tuple(shape) or actual_dtype != dtype:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                             f"shard {path.name!r} tensor {key!r} metadata "
                             f"({actual_shape}, {actual_dtype}) does not match the binding "
                             f"({tuple(shape)}, {dtype}).")
          byte_count = tensor_nbytes(shape, dtype)
          total_bytes += byte_count
          try:
            stored = handle.get_tensor(key)
            sha256 = storage_tensor_sha256(stored)
            del stored
          except Exception as exc:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: unrecorded "
                             f"shard {path.name!r} tensor {key!r} cannot be hashed: {exc}") from exc
          tensors.append(
            TensorRecord(key=key, shape=tuple(shape), dtype=dtype, bytes=byte_count, sha256=sha256))
      indivisible = len(tensors) == 1 and total_bytes > shard_size_bytes
      adopted.append(
        FileRecord(name=path.name,
                   size_bytes=int(path.stat().st_size),
                   tensors=tuple(tensors),
                   indivisible=indivisible))
    payload_files = self.payload["files"]
    for record in adopted:
      payload_files.append(record.to_dict())
    self.payload["output_bytes"] = int(self.payload["output_bytes"]) + sum(
      item.bytes for record in adopted for item in record.tensors)
    self.save()
    return tuple(adopted)

  def validate_incomplete_resume_artifacts(self, component_dir: str | os.PathLike[str]) -> None:
    """Remove stale ``.partial`` files before resuming; unrecorded shards are handled by
    :meth:`adopt_unrecorded_shards`.

    :param component_dir: Component checkpoint directory.
    """

    root = Path(component_dir)
    for partial in root.glob("weights-*.safetensors.partial"):
      partial.unlink()


def validate_artifact_files(
  component_dir: str | os.PathLike[str],
  records: Sequence[FileRecord],
) -> None:
  """Validate journaled shard files against their recorded metadata.

  :param component_dir: Component checkpoint directory.
  :param records: Expected file records.
  """

  root = Path(component_dir)
  for record in records:
    name = validate_relative_artifact_name(record.name, "streaming artifact")
    path = root / name
    if not path.is_file():
      raise ValueError(f"Streaming artifact is missing: {path}")
    if path.stat().st_size != record.size_bytes:
      raise ValueError(f"Streaming artifact {path} has size {path.stat().st_size}, expected "
                       f"{record.size_bytes}.")
    try:
      handle = safe_open(str(path), framework="pt", device="cpu")
    except Exception as exc:
      raise ValueError(f"Streaming artifact {path} cannot be opened: {exc}") from exc
    with handle:
      keys = set(handle.keys())
      expected = {item.key for item in record.tensors}
      if keys != expected:
        raise ValueError(f"Streaming artifact {path} key set mismatches the journal: "
                         f"missing={sorted(expected - keys)[:8]}, "
                         f"unexpected={sorted(keys - expected)[:8]}")
      for item in record.tensors:
        try:
          tensor_slice = handle.get_slice(item.key)
          shape = tuple(int(dim) for dim in tensor_slice.get_shape())
          dtype = safetensors_dtype_to_torch_name(tensor_slice.get_dtype())
        except Exception as exc:
          raise ValueError(f"Streaming artifact {path} tensor {item.key!r} is unreadable: "
                           f"{exc}") from exc
        if shape != tuple(item.shape) or dtype != item.dtype:
          raise ValueError(f"Streaming artifact {path} tensor {item.key!r} metadata "
                           f"({shape}, {dtype}) mismatches the journal "
                           f"({tuple(item.shape)}, {item.dtype}).")
        verify_streaming_tensor_sha256(
          handle,
          item.key,
          item.sha256,
          context=f"Streaming artifact {path} tensor",
        )


def build_index(files: Sequence[FileRecord]) -> dict[str, Any]:
  """Build the deterministic streaming index payload.

  :param files: Completed file records.
  :returns: JSON-ready index mapping.
  """

  file_entries = []
  tensors: dict[str, dict[str, Any]] = {}
  for record in files:
    file_entries.append({
      "name": record.name,
      "size_bytes": record.size_bytes,
      "indivisible": record.indivisible,
      "keys": [item.key for item in record.tensors],
    })
    for item in record.tensors:
      if item.key in tensors:
        raise ValueError(f"Duplicate streaming index key {item.key!r}.")
      tensors[item.key] = {
        "file": record.name,
        "shape": list(item.shape),
        "dtype": item.dtype,
        "bytes": item.bytes,
        "sha256": item.sha256,
      }
  return {
    "format_version": STREAMING_FORMAT_VERSION,
    "files": file_entries,
    "tensors": tensors,
  }


def write_index(component_dir: str | os.PathLike[str],
                files: Sequence[FileRecord]) -> dict[str, Any]:
  """Write the streaming index file atomically.

  :param component_dir: Component checkpoint directory.
  :param files: Completed file records.
  :returns: The written index payload.
  """

  index = build_index(files)
  write_json_atomic(Path(component_dir) / INDEX_FILENAME, index)
  return index


def validate_streaming_spec(manifest: Mapping[str, Any], component_dir: Path) -> dict[str, Any]:
  """Validate a streaming block, its index/artifact metadata, and every tensor digest.

  :param manifest: Component manifest carrying the optional ``streaming`` block.
  :param component_dir: Component checkpoint directory.
  :returns: Validated index payload.
  """

  return _validate_streaming_spec(manifest, component_dir, metadata_only=False)


def _validate_streaming_spec_metadata(manifest: Mapping[str, Any],
                                      component_dir: Path) -> dict[str, Any]:
  """Validate metadata for the loader, which must hash every tensor during assignment."""

  return _validate_streaming_spec(manifest, component_dir, metadata_only=True)


def _validate_streaming_spec(
  manifest: Mapping[str, Any],
  component_dir: Path,
  *,
  metadata_only: bool,
) -> dict[str, Any]:
  spec = manifest.get("streaming")
  if not isinstance(spec, Mapping):
    raise ValueError(f"Component manifest at {component_dir} has an invalid streaming block.")
  if spec.get("format_version") != STREAMING_FORMAT_VERSION:
    raise ValueError(f"Unsupported streaming format_version at {component_dir}: "
                     f"{spec.get('format_version')!r}.")
  weight_files = spec.get("weight_files")
  if not isinstance(weight_files, list) or not weight_files:
    raise ValueError(f"Streaming manifest at {component_dir} has no weight_files.")
  normalized = [validate_relative_artifact_name(name, "streaming weight") for name in weight_files]
  if len(set(normalized)) != len(normalized):
    raise ValueError(f"Streaming manifest at {component_dir} lists duplicate weight_files.")
  index_name = validate_relative_artifact_name(spec.get("index"), "streaming index")
  index_path = component_dir / index_name
  index = read_json_strict(index_path, "streaming index")
  if index.get("format_version") != STREAMING_FORMAT_VERSION:
    raise ValueError(f"Unsupported streaming index format_version at {index_path}: "
                     f"{index.get('format_version')!r}.")
  file_entries = index.get("files")
  tensors = index.get("tensors")
  if not isinstance(file_entries, list) or not isinstance(tensors, dict):
    raise ValueError(f"Corrupt streaming index at {index_path}.")
  indexed_files = [entry.get("name") if isinstance(entry, dict) else None for entry in file_entries]
  if indexed_files != normalized:
    raise ValueError(f"Streaming index at {index_path} does not match manifest weight_files.")
  seen_keys: set[str] = set()
  for entry in file_entries:
    if not isinstance(entry, dict):
      raise ValueError(f"Corrupt file entry in streaming index at {index_path}.")
    name = entry["name"]
    keys = entry.get("keys")
    if not isinstance(keys, list) or not keys or len(set(keys)) != len(keys):
      raise ValueError(f"Corrupt key list for {name!r} in streaming index at {index_path}.")
    path = component_dir / name
    if not path.is_file():
      raise ValueError(f"Streaming weight file is missing: {path}")
    if entry.get("size_bytes") != path.stat().st_size:
      raise ValueError(f"Streaming index size mismatch for {path}: "
                       f"index={entry.get('size_bytes')}, actual={path.stat().st_size}.")
    try:
      handle = safe_open(str(path), framework="pt", device="cpu")
    except Exception as exc:
      raise ValueError(f"Streaming weight file {path} cannot be opened: {exc}") from exc
    with handle:
      actual_keys = set(handle.keys())
      if actual_keys != set(keys):
        raise ValueError(f"Streaming weight file {path} keys mismatch the index: "
                         f"missing={sorted(set(keys) - actual_keys)[:8]}, "
                         f"unexpected={sorted(actual_keys - set(keys))[:8]}")
      for key in keys:
        if key in seen_keys:
          raise ValueError(f"Duplicate streaming tensor {key!r} in index at {index_path}.")
        seen_keys.add(key)
        meta = tensors.get(key)
        if not isinstance(meta, dict) or meta.get("file") != name:
          raise ValueError(f"Streaming index has no valid entry for tensor {key!r}.")
        shape = meta.get("shape")
        dtype = meta.get("dtype")
        if not isinstance(shape, list) or not isinstance(dtype, str):
          raise ValueError(f"Streaming index tensor {key!r} has invalid metadata.")
        if meta.get("bytes") != tensor_nbytes(shape, dtype):
          raise ValueError(f"Streaming index tensor {key!r} has inconsistent byte size.")
        expected_sha256 = meta.get("sha256")
        if not isinstance(expected_sha256, str) or _SHA256_RE.fullmatch(expected_sha256) is None:
          raise ValueError(f"Streaming index tensor {key!r} has an invalid SHA-256.")
        try:
          tensor_slice = handle.get_slice(key)
          actual_shape = tuple(int(dim) for dim in tensor_slice.get_shape())
          actual_dtype = safetensors_dtype_to_torch_name(tensor_slice.get_dtype())
        except Exception as exc:
          raise ValueError(f"Streaming weight file {path} tensor {key!r} is unreadable: "
                           f"{exc}") from exc
        if actual_shape != tuple(shape) or actual_dtype != dtype:
          raise ValueError(f"Streaming index tensor {key!r} metadata "
                           f"({tuple(shape)}, {dtype}) mismatches {path} "
                           f"({actual_shape}, {actual_dtype}).")
        if not metadata_only:
          verify_streaming_tensor_sha256(
            handle,
            key,
            expected_sha256,
            context=f"Streaming weight file {path} tensor",
          )
  if set(tensors) != seen_keys:
    raise ValueError(f"Streaming index tensor table does not match its file key lists at "
                     f"{index_path}: "
                     f"missing={sorted(seen_keys - set(tensors))[:8]}, "
                     f"unexpected={sorted(set(tensors) - seen_keys)[:8]}")
  return index
