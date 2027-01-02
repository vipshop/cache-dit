"""Bounded-memory streaming conversion for generic native Linear transformer components."""

from __future__ import annotations

import copy
import contextlib
import dataclasses
import errno
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence

import torch
from safetensors import safe_open

from ...logger import init_logger
from ..config import QuantizeConfig
from ..serialization import (
  _build_component_shell,
  _class_ref,
  _config_snapshot,
  _load_component_config,
  _save_component_config_value,
  _serialization_kind,
  component_checkpoint_dir,
)
from .binding import (
  ComponentBinding,
  CopyJob,
  LinearJob,
  SourceWeightIndex,
  build_binding,
  plan_tensor_parallel,
)
from .journal import (
  INDEX_FILENAME,
  STREAMING_FORMAT_VERSION,
  StreamingJournal,
  canonical_digest,
  read_json_strict,
  tensor_nbytes,
  write_index,
  write_json_atomic,
)
from .magi2 import (
  Magi2ComponentBinding,
  Magi2PackedJob,
  build_magi2_binding,
  is_magi2_base_class,
  is_magi2_base_shell,
)
from .support import (
  SUPPORTED_STREAMING_DESCRIPTION,
  meta_non_persistent_state_candidates,
  normalize_non_persistent_buffer_names,
  resolve_non_persistent_state_allowlist,
  streaming_dtype_error,
  streaming_quant_supported,
  streaming_text_encoder_supported,
)
from .svdq import (
  SVDQ_PRECISION_ALIASES,
  SVDQ_STREAMING_FORMAT_VERSION,
  SvdqJobContext,
  colwise_spans_digest,
  local_svdq_colwise_weight_span,
  quantize_svdq_local_linear,
  reduce_svdq_colwise_weight_span,
  svdq_colwise_span_spec,
  svdq_entry_manifest_view,
  svdq_path_free_kwargs,
  svdq_quant_type_details,
  svdq_rowwise_bias_record,
  svdq_serialize_prefix,
)
from .text_encoder import (
  convert_text_encoder_component,
  resolve_primary_text_encoder_name,
  text_encoder_disk_requirement,
  text_encoder_expected_identity,
  text_encoder_manifest_entry,
  text_encoder_quantize_config,
  text_encoder_report,
  text_encoder_resume_action,
)

logger = init_logger(__name__)

_TRANSFORMER_NAMES = ("transformer", "transformer_ref", "transformer_2",
                      "unconditional_transformer")
_COMPONENT_MANIFEST = "component_manifest.json"
_PIPELINE_MANIFEST = "quant_manifest.json"
_NONPERSISTENT_BUFFERS_FILENAME = "buffers.safetensors"
_NONPERSISTENT_ATTRIBUTES_FILENAME = "attributes.safetensors"
_REPORT_PREFIX = "streaming_report"
DEFAULT_STREAMING_SHARD_SIZE = 4 * 1024 ** 3
STREAMING_MAX_SOURCE_READ_BYTES = 2 * 1024 ** 3
MAGI2_STREAMING_MAX_SOURCE_READ_BYTES = 4 * 1024 ** 3
_FP4_DTYPE_NAME = "torch.float4_e2m1fn_x2"
_NATIVE_WEIGHT_RATIO_SCOPE = (
  "rank-local weight tensors; biases excluded; packed expert W_gate_up/W_down are quantized")
_SVDQ_WEIGHT_RATIO_SCOPE = (
  "rank-local logical weight matrices; the SVDQ payload ratio counts packed weights, scales, "
  "low-rank factors, smooth factors and bias in svdq_quantized_payload_bytes")


class SourceReader:
  """Read rank-local source slices through ``safe_open.get_slice``.

  Only one source file handle is kept open at a time so bounded-memory conversion never holds every
  source shard mmap simultaneously.
  """

  def __init__(self, index: SourceWeightIndex) -> None:
    self._index = index
    self._file_name: str | None = None
    self._context: Any | None = None
    self._handle: Any | None = None
    self.io_seconds = 0.0

  def _open(self, file_name: str) -> Any:
    if self._file_name == file_name and self._handle is not None:
      return self._handle
    self.close()
    path = self._index.component_dir / file_name
    try:
      context = safe_open(str(path), framework="pt", device="cpu")
      handle = context.__enter__()
    except Exception as exc:
      raise ValueError(f"Cannot open source weight file {path}: {exc}") from exc
    self._file_name = file_name
    self._context = context
    self._handle = handle
    return handle

  def close(self) -> None:
    if self._context is not None:
      try:
        self._context.__exit__(None, None, None)
      finally:
        self._context = None
        self._handle = None
        self._file_name = None

  def read(self, key: str, slices: tuple[Any, ...]) -> torch.Tensor:
    """Read and concatenate the requested slices of one source tensor."""

    started = time.monotonic()
    if not slices:
      raise ValueError(f"Binding for source tensor {key!r} has no slices.")
    parts: list[torch.Tensor] = []
    for item in slices:
      handle = self._open(item.file)
      try:
        tensor_slice = handle.get_slice(key)
        shape = tensor_slice.get_shape()
        if len(shape) == 0:
          # 0-D scalars stay on the bounded slice path too, so no source tensor is ever read
          # through a whole-tensor accessor.
          part = tensor_slice[()]
        elif item.row_range is None and item.col_range is None:
          part = tensor_slice[:]
        elif item.col_range is None:
          start, end = item.row_range
          part = tensor_slice[start:end]
        elif item.row_range is None:
          start, end = item.col_range
          part = tensor_slice[:, start:end]
        else:
          row_start, row_end = item.row_range
          col_start, col_end = item.col_range
          part = tensor_slice[row_start:row_end, col_start:col_end]
      except Exception as exc:
        raise ValueError(f"Cannot read source tensor {key!r} from {item.file!r}: {exc}") from exc
      parts.append(part)
    if len(parts) == 1:
      result = parts[0]
    else:
      if not all(item.row_range is not None and item.col_range is None for item in slices):
        raise ValueError(f"Binding for source tensor {key!r} concatenates non-row slices.")
      result = torch.cat(parts, dim=0)
    self.io_seconds += time.monotonic() - started
    return result

  def read_bytes(self, key: str, slices: tuple[Any, ...]) -> int:
    """Estimate source payload bytes read through ``safe_open.get_slice``."""

    meta = self._index.tensors.get(key)
    if meta is None:
      raise ValueError(f"Source index has no tensor {key!r}.")
    if not slices:
      raise ValueError(f"Binding for source tensor {key!r} has no slices.")
    torch_dtype = _dtype_from_name(meta.dtype)
    itemsize = torch_dtype.itemsize
    shape = tuple(int(dim) for dim in meta.shape)
    total = 0
    for item in slices:
      dims = list(shape)
      if item.row_range is not None and dims:
        dims[0] = int(item.row_range[1]) - int(item.row_range[0])
      if item.col_range is not None:
        if len(dims) < 2:
          raise ValueError(f"Column slice bound for non-2D source tensor {key!r}.")
        dims[1] = int(item.col_range[1]) - int(item.col_range[0])
      count = 1
      for dim in dims:
        count *= int(dim)
      total += count * itemsize
    return total


def _dtype_from_name(name: str) -> torch.dtype:
  if not isinstance(name, str) or not name.startswith("torch."):
    raise ValueError(f"Unsupported dtype name {name!r}.")
  value = getattr(torch, name.split(".", 1)[1], None)
  if not isinstance(value, torch.dtype):
    raise ValueError(f"Unsupported dtype name {name!r}.")
  return value


def _cast_to_target(tensor: torch.Tensor, target_dtype: str, key: str) -> torch.Tensor:
  expected = _dtype_from_name(target_dtype)
  if tensor.dtype == expected:
    return tensor
  if tensor.is_floating_point() and expected.is_floating_point:
    return tensor.to(dtype=expected)
  raise ValueError(f"Source tensor {key!r} has dtype {tensor.dtype}, expected {target_dtype}.")


def _storage_dtype_name(dtype_name: str) -> str:
  if dtype_name == _FP4_DTYPE_NAME:
    return str(torch.uint8)
  return dtype_name


def _storage_target_specs(
  target_specs: Mapping[str, tuple[tuple[int, ...], str]],
) -> dict[str, tuple[tuple[int, ...], str]]:
  return {
    key: (tuple(shape), _storage_dtype_name(dtype))
    for key, (shape, dtype) in target_specs.items()
  }


class ExistingOutputReader:
  """Read already-written streaming tensors for resume consistency checks."""

  def __init__(self, journal: StreamingJournal, component_dir: Path) -> None:
    self.component_dir = Path(component_dir)
    self._key_to_file = {
      item.key: record.name
      for record in journal.files
      for item in record.tensors
    }
    self._file_name: str | None = None
    self._context: Any | None = None
    self._handle: Any | None = None
    self.io_seconds = 0.0

  def _open(self, file_name: str) -> Any:
    if self._file_name == file_name and self._handle is not None:
      return self._handle
    self.close()
    path = self.component_dir / file_name
    context = safe_open(str(path), framework="pt", device="cpu")
    self._context = context
    self._handle = context.__enter__()
    self._file_name = file_name
    return self._handle

  def close(self) -> None:
    if self._context is not None:
      try:
        self._context.__exit__(None, None, None)
      finally:
        self._context = None
        self._handle = None
        self._file_name = None

  def read(self, key: str) -> torch.Tensor:
    file_name = self._key_to_file.get(key)
    if file_name is None:
      raise ValueError(f"Existing streaming tensor {key!r} is not recorded in the journal.")
    handle = self._open(file_name)
    started = time.monotonic()
    try:
      tensor = handle.get_tensor(key)
    except Exception as exc:
      raise ValueError(f"Cannot read existing streaming tensor {key!r} from {file_name!r}: "
                       f"{exc}") from exc
    self.io_seconds += time.monotonic() - started
    return tensor


def _verify_existing_tensor(
  existing_reader: ExistingOutputReader,
  key: str,
  tensor: torch.Tensor,
  writer: Any,
) -> None:
  existing = existing_reader.read(key)
  expected = writer.prepare_storage(tensor)
  if tuple(existing.shape) != tuple(expected.shape) or existing.dtype != expected.dtype:
    raise RuntimeError(f"Resume recomputation mismatch for existing streaming tensor {key!r}: "
                       f"existing metadata ({tuple(existing.shape)}, {existing.dtype}) differs "
                       f"from recomputed ({tuple(expected.shape)}, {expected.dtype}).")
  values_match = torch.equal(existing, expected)
  if not values_match and (existing.is_floating_point() or existing.is_complex()):
    existing_nan = torch.isnan(existing)
    expected_nan = torch.isnan(expected)
    values_match = (torch.equal(existing_nan, expected_nan)
                    and torch.equal(existing[~existing_nan], expected[~expected_nan]))
  if not values_match:
    raise RuntimeError(f"Resume recomputation mismatch for existing streaming tensor {key!r}; "
                       "existing output cannot be stitched deterministically.")


def _read_smaps_rollup() -> dict[str, int]:
  values = {"rss": 0, "anonymous": 0}
  try:
    lines = Path("/proc/self/smaps_rollup").read_text(encoding="utf-8").splitlines()
  except OSError:
    return values
  for line in lines:
    name, _, rest = line.partition(":")
    key = name.strip().lower()
    if key not in ("rss", "anonymous"):
      continue
    parts = rest.split()
    if parts and parts[0].isdigit():
      values[key] = int(parts[0]) * 1024
  return values


class ResourceMonitor:
  """Track CPU anonymous/file-backed RSS and CUDA peak memory during conversion."""

  def __init__(self, device: torch.device) -> None:
    self.device = device
    baseline = _read_smaps_rollup()
    self.cpu_baseline_rss = baseline["rss"]
    self.cpu_baseline_anonymous = baseline["anonymous"]
    self.cpu_peak_rss = baseline["rss"]
    self.cpu_peak_anonymous = baseline["anonymous"]
    self.cpu_peak_file_backed = max(baseline["rss"] - baseline["anonymous"], 0)
    if device.type == "cuda" and torch.cuda.is_available():
      torch.cuda.reset_peak_memory_stats(device)

  def sample(self) -> None:
    current = _read_smaps_rollup()
    rss = current["rss"]
    anonymous = current["anonymous"]
    self.cpu_peak_rss = max(self.cpu_peak_rss, rss)
    self.cpu_peak_anonymous = max(self.cpu_peak_anonymous, anonymous)
    self.cpu_peak_file_backed = max(self.cpu_peak_file_backed, max(rss - anonymous, 0))

  def finish(self) -> dict[str, Any]:
    self.sample()
    stats: dict[str, Any] = {
      "cpu_baseline_rss_bytes": self.cpu_baseline_rss,
      "cpu_baseline_anonymous_bytes": self.cpu_baseline_anonymous,
      "cpu_peak_rss_bytes": self.cpu_peak_rss,
      "cpu_peak_anonymous_bytes": self.cpu_peak_anonymous,
      "cpu_peak_file_backed_bytes": self.cpu_peak_file_backed,
      "cpu_anonymous_delta_bytes": self.cpu_peak_anonymous - self.cpu_baseline_anonymous,
    }
    if self.device.type == "cuda" and torch.cuda.is_available():
      stats["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
      stats["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(self.device))
    else:
      stats["cuda_peak_allocated_bytes"] = 0
      stats["cuda_peak_reserved_bytes"] = 0
    return stats


def _resolve_component_class(library: Any, class_name: Any) -> type:
  if not isinstance(library, str) or not library:
    raise ValueError(f"Invalid component library {library!r}.")
  if not isinstance(class_name, str) or not class_name:
    raise ValueError(f"Invalid component class {class_name!r}.")
  cls = None
  if library == "diffusers":
    import diffusers
    import diffusers.models

    cls = getattr(diffusers, class_name, None) or getattr(diffusers.models, class_name, None)
    if cls is None:
      from diffusers.pipelines.pipeline_loading_utils import simple_get_class_obj

      cls = simple_get_class_obj(library, class_name)
  elif library == "transformers":
    import transformers

    cls = getattr(transformers, class_name, None)
    if cls is None:
      raise ValueError(f"Cannot resolve transformers component class {class_name!r}.")
  else:
    module = importlib.import_module(library)
    cls = getattr(module, class_name, None)
  if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
    raise TypeError(f"Resolved component {library}:{class_name} is not an nn.Module subclass.")
  return cls


def _resolve_pipeline_class_ref(model_index: Mapping[str, Any]) -> str:
  class_name = model_index.get("_class_name")
  if not isinstance(class_name, str) or not class_name:
    return "diffusers:UnknownPipeline"
  try:
    cls = _resolve_component_class("diffusers", class_name)
  except Exception:
    return f"diffusers:{class_name}"
  return _class_ref(cls)


def _transformer_components(model_index: Mapping[str, Any]) -> list[tuple[str, type]]:
  components = []
  for name in _TRANSFORMER_NAMES:
    raw = model_index.get(name)
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
      continue
    cls = _resolve_component_class(raw[0], raw[1])
    components.append((name, cls))
  if not components:
    raise ValueError("Streaming conversion found no transformer component in model_index.json; "
                     "expected one of "
                     f"{list(_TRANSFORMER_NAMES)}.")
  return components


def _validate_exact_target_components(
  exact_targets: Mapping[str, Mapping[str, str]],
  component_names: Sequence[str],
) -> None:
  """Require exact targets to cover exactly the components discovered in the model index."""

  if not isinstance(exact_targets, Mapping):
    raise TypeError("exact_targets must map every component name to an exact layer mapping.")
  expected = set(component_names)
  actual = set(exact_targets)
  missing = sorted(expected - actual)
  unexpected = sorted(actual - expected)
  if missing or unexpected:
    raise ValueError(f"exact_targets component coverage mismatch: missing={missing}, "
                     f"unexpected={unexpected}; expected exactly {sorted(expected)}.")


def _validate_streaming_runtime(args: Any) -> tuple[torch.dtype, int]:
  if getattr(args, "torch_dtype", "bfloat16") != "bfloat16":
    raise ValueError(streaming_dtype_error(getattr(args, "torch_dtype", "bfloat16")))
  shard_size = getattr(args, "streaming_output_shard_size", None)
  if shard_size is None:
    shard_size = DEFAULT_STREAMING_SHARD_SIZE
  if not isinstance(shard_size, int) or shard_size <= 0:
    raise ValueError(f"Invalid --streaming-output-shard-size: {shard_size!r}.")
  return torch.bfloat16, shard_size


def _validate_streaming_config(config: QuantizeConfig) -> None:
  if config.backend is None or getattr(config.backend, "name", str(config.backend)) != "CACHE_DIT":
    raise ValueError(f"Streaming conversion requires backend='cache_dit', got "
                     f"{getattr(config.backend, 'name', config.backend)!r}.")
  # `streaming_quant_supported` is the single source of truth for the accepted quant types, so a
  # config rejected here can never be accepted by the CLI gates (or the other way round).
  kind = _serialization_kind(config)
  supported, reason = streaming_quant_supported(config, serialization_kind=kind)
  if not supported:
    raise ValueError(f"Streaming conversion does not support {config.quant_type!r}: {reason} "
                     f"Supported streaming conversion covers {SUPPORTED_STREAMING_DESCRIPTION}.")
  if config.fp8_fused_mlp or config.fp4_fused_mlp:
    raise ValueError("Streaming conversion does not support fused MLP post-passes.")
  if config.observer is not None and getattr(config.observer, "enabled", False):
    raise ValueError("Streaming conversion does not support quantization observers.")
  if config.auto_precision is not None:
    policy = config.auto_precision.get("policy")
    if policy == "replay":
      raise ValueError(
        "Streaming conversion does not run live auto_precision calibration and does not replay a "
        "plan from --quantize-config. Pass the saved plan with --auto-precision-plan <plan.json> "
        "and keep --quantize-config to the base quantization only (e.g. 'nvfp4,cache_dit').")
    raise ValueError(
      "Streaming conversion does not run live auto_precision calibration "
      f"(got policy={policy!r}). Use non-streaming conversion or generate/serve for online "
      "auto_precision, or pass a saved exact plan with --auto-precision-plan <plan.json>.")
  if config.calibrate_fn is not None or config.serialize_to is not None:
    raise ValueError("Streaming conversion does not support calibration or per-component "
                     "serialize_to.")
  if config.components_to_quantize is not None:
    raise ValueError("Streaming conversion quantizes transformer components from model_index.json; "
                     "components_to_quantize is not supported.")


def _exchange(dist: Any, world_size: int, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
  if dist is None:
    return [dict(payload)]
  gathered: list[Any] = [None] * world_size
  dist.all_gather_object(gathered, dict(payload))
  return gathered


def _open_streaming_svdq_sidecar(
  config: QuantizeConfig,
  *,
  model_index: Mapping[str, Any],
  device: torch.device,
  tp_path: str,
  tp_size: int,
  tp_group_ranks: Sequence[int],
  tp_rank: int,
) -> tuple[Any, str]:
  """Open the calibration-span sidecar of a streaming SVDQ PTQ conversion.

  The manifest has to describe the very quantization this conversion runs and the topology it runs
  it on, so the check happens before the conversion reads a single weight: a sidecar built for
  another family, calibration precision, calibration dtype or parallel layout fails closed here.

  :param config: SVDQ PTQ config of the conversion.
  :param model_index: Parsed ``model_index.json`` of the pipeline.
  :param device: Device the conversion runs on.
  :param tp_path: Topology path of this conversion.
  :param tp_size: Tensor-parallel size of this conversion.
  :param tp_group_ranks: Ordered global ranks of the conversion's tensor-parallel group.
  :param tp_rank: Position of this rank inside the topology.
  :returns: ``(span_provider, sidecar_digest)``.
  :raises ValueError: If the pipeline is not single-transformer or the sidecar disagrees.
  """

  from ..svdquant.calibration_spans import validate_svdq_sidecar_manifest
  from .svdq import SidecarSpanProvider

  components = _transformer_components(model_index)
  if len(components) != 1:
    raise ValueError("Streaming SVDQ PTQ conversion requires exactly one transformer component: a "
                     "calibration-span sidecar covers the layers of one module, but the model "
                     f"declares {[name for name, _cls in components]}.")
  sidecar_dir = str(config.get_svdq_kwargs()["calibration_spans_path"])
  provider = SidecarSpanProvider(sidecar_dir, tp_rank=tp_rank)
  validate_svdq_sidecar_manifest(provider.manifest,
                                 config,
                                 tp_path=tp_path,
                                 tp_size=tp_size,
                                 tp_group_ranks=tp_group_ranks,
                                 device=device)
  return provider, provider.digest


def _preflight_streaming_svdq_sidecar_layers(
  provider: Any,
  config: QuantizeConfig,
  bindings: Mapping[str, ComponentBinding],
  component_names: Sequence[str],
  *,
  device: torch.device,
  tp_path: str,
  tp_size: int,
  tp_group_ranks: Sequence[int],
  tp_rank: int,
) -> str:
  """Verify the sidecar covers every streaming SVDQ target layer of this rank.

  :param provider: Opened sidecar span provider.
  :param config: SVDQ PTQ config of the conversion.
  :param bindings: Component bindings keyed by component name.
  :param component_names: Component order used by the conversion.
  :param device: Device the conversion runs on.
  :param tp_path: Topology path of this conversion.
  :param tp_size: Tensor-parallel size of this conversion.
  :param tp_group_ranks: Ordered global ranks of the conversion's tensor-parallel group.
  :param tp_rank: Position of this rank inside the topology.
  :returns: The verified sidecar content digest.
  :raises ValueError: If a target layer has no usable span in the sidecar.
  """

  from ..svdquant.calibration_spans import preflight_streaming_svdq_sidecar

  layers: list[tuple[str, int, int]] = []
  for name in component_names:
    for job in bindings[name].jobs:
      if not isinstance(job, LinearJob) or job.svdq_entry is None:
        continue
      layers.append((job.path, int(job.local_shape[0]), int(job.full_shape[0])))
  digest = preflight_streaming_svdq_sidecar(provider.sidecar_dir,
                                            config,
                                            layers=layers,
                                            tp_path=tp_path,
                                            tp_size=tp_size,
                                            tp_group_ranks=tp_group_ranks,
                                            tp_rank=tp_rank,
                                            device=device,
                                            manifest=provider.manifest)
  if digest != provider.digest:
    raise ValueError(f"SVDQ calibration sidecar digest {digest} disagrees with the opened "
                     f"provider digest {provider.digest}; rebuild or reopen the sidecar.")
  # Verify rank-file and per-span hashes against provider.manifest and materialize the verified
  # spans into the provider cache before Phase E0/D/E. Phase E then consumes only cached tensors
  # bound to provider.digest and never re-reads sidecar files after preflight.
  provider.spans()
  return provider.digest


def _sync_phase(
  dist: Any,
  world_size: int,
  label: str,
  fn: Any,
) -> tuple[Any, list[dict[str, Any]]]:
  """Run one local phase and synchronize failures across ranks before proceeding."""

  if dist is None:
    value = fn()
    return value, [{"ok": True, "value": value}]
  try:
    value = fn()
    local = {"ok": True, "value": value}
  except Exception as exc:
    value = None
    local = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
  gathered = _exchange(dist, world_size, local)
  errors = [
    f"rank{index}: {item.get('error', 'unknown error')}" for index, item in enumerate(gathered)
    if not item.get("ok")
  ]
  if errors:
    raise RuntimeError(f"Streaming conversion {label} failed on " + "; ".join(errors))
  return value, gathered


def _consensus_sidecar_digest(gathered: Sequence[Mapping[str, Any]]) -> str | None:
  """Return the sidecar digest shared by every rank, or raise on cross-rank mismatch.

  :param gathered: Per-rank ``_sync_phase`` result records carrying ``value`` digests.
  :returns: The consensus digest, or ``None`` when no sidecar is used (all values ``None``).
  :raises RuntimeError: If two ranks hold different sidecar digests.
  """

  if not gathered:
    raise RuntimeError("Streaming conversion sidecar digest check received no rank results.")
  first = gathered[0].get("value")
  for index, item in enumerate(gathered):
    if item.get("value") != first:
      raise RuntimeError(f"Streaming conversion sidecar content digest mismatch across ranks: "
                         f"rank0 has {first!r} but rank{index} has {item.get('value')!r}.")
  return None if first is None else str(first)


def _open_streaming_svdq_sidecar_synced(
  dist: Any,
  world_size: int,
  label: str,
  **open_kwargs: Any,
) -> tuple[Any, str]:
  """Open and validate the sidecar on every rank inside ``_sync_phase``, then check its digest.

  :param dist: Process-group module, or ``None`` for a single-rank run.
  :param world_size: Number of participating conversion ranks.
  :param label: Phase label used by ``_sync_phase`` failure messages.
  :param open_kwargs: Keyword arguments forwarded to ``_open_streaming_svdq_sidecar``.
  :returns: ``(span_provider, consensus_digest)`` on this rank.
  :raises RuntimeError: If any rank fails preflight or ranks hold different sidecar digests.
  """

  holder: dict[str, Any] = {}

  def _local_open() -> str:
    provider, digest = _open_streaming_svdq_sidecar(**open_kwargs)
    holder["provider"] = provider
    return str(digest)

  _, gathered = _sync_phase(dist, int(world_size), label, _local_open)
  digest = _consensus_sidecar_digest(gathered)
  provider = holder["provider"]
  if digest is None or digest != provider.digest:
    raise RuntimeError(f"Streaming conversion sidecar digest {digest!r} disagrees with provider "
                       f"digest {provider.digest!r}.")
  return provider, digest


def _preflight_streaming_svdq_sidecar_layers_synced(
  dist: Any,
  world_size: int,
  label: str,
  provider: Any,
  config: QuantizeConfig,
  bindings: Mapping[str, ComponentBinding],
  component_names: Sequence[str],
  *,
  device: torch.device,
  tp_path: str,
  tp_size: int,
  tp_group_ranks: Sequence[int],
  tp_rank: int,
) -> str:
  """Verify per-layer sidecar coverage on every rank via ``_sync_phase`` and check consensus.

  :param dist: Process-group module, or ``None`` for a single-rank run.
  :param world_size: Number of participating conversion ranks.
  :param label: Phase label used by ``_sync_phase`` failure messages.
  :param provider: Opened sidecar span provider of this rank.
  :param config: SVDQ PTQ config of the conversion.
  :param bindings: Component bindings keyed by component name.
  :param component_names: Component order used by the conversion.
  :param device: Device the conversion runs on.
  :param tp_path: Topology path of this conversion.
  :param tp_size: Tensor-parallel size of this conversion.
  :param tp_group_ranks: Ordered global ranks of the conversion's tensor-parallel group.
  :param tp_rank: Position of this rank inside the topology.
  :returns: The consensus sidecar content digest.
  :raises RuntimeError: If any rank fails layer preflight or ranks hold different digests.
  """

  def _local_layers() -> str:
    return _preflight_streaming_svdq_sidecar_layers(
      provider,
      config,
      bindings,
      component_names,
      device=device,
      tp_path=tp_path,
      tp_size=tp_size,
      tp_group_ranks=tp_group_ranks,
      tp_rank=tp_rank,
    )

  _, gathered = _sync_phase(dist, int(world_size), label, _local_layers)
  digest = _consensus_sidecar_digest(gathered)
  if digest is None or digest != provider.digest:
    raise RuntimeError(f"Streaming conversion layer preflight sidecar digest {digest!r} disagrees "
                       f"with provider digest {provider.digest!r}.")
  return digest


def _job_output_keys(job: LinearJob | CopyJob | Magi2PackedJob) -> list[str]:
  if isinstance(job, LinearJob):
    return [record.target_key for record in job.records]
  if isinstance(job, Magi2PackedJob):
    return list(job.target_keys)
  return [job.record.target_key]


def _flush_before_read(writer: Any, read_bytes: int, shard_size_bytes: int) -> None:
  if writer.pending_bytes and writer.pending_bytes + read_bytes > shard_size_bytes:
    writer.flush()


def _emit_tensor(
  writer: Any,
  existing_reader: ExistingOutputReader | None,
  existing_keys: set[str],
  key: str,
  tensor: torch.Tensor,
) -> None:
  if key in existing_keys:
    if existing_reader is None:
      raise RuntimeError(f"Resume state for existing tensor {key!r} has no output reader.")
    _verify_existing_tensor(existing_reader, key, tensor, writer)
    return
  writer.add(key, tensor)


def _svdq_quantized_module(
  job: LinearJob,
  linear: torch.nn.Linear,
  svdq_context: Any,
  device: torch.device,
) -> Any:
  """Quantize one rank-local linear with the job's SVDQ family entry.

  A colwise layer must consume the weight span that was MAX-reduced before this phase; without it
  the layer would need a collective inside the conversion phase. Rowwise and replicated layers keep
  their rank-local span, exactly like online quantization.

  :param job: Streaming job carrying the SVDQ layer entry.
  :param linear: Local floating-point linear holding this rank's source weights.
  :param svdq_context: Conversion-wide SVDQ context holding the pre-reduced spans.
  :param device: Device the quantization runs on.
  :returns: The packed local SVDQ runtime module.
  :raises ValueError: If the context or a required colwise span is missing.
  """

  entry = job.svdq_entry
  if entry is None:
    raise ValueError(f"Streaming job {job.path!r} has no SVDQ layer entry.")
  if svdq_context is None:
    raise ValueError(f"Streaming SVDQ job {job.path!r} requires an SVDQ job context.")
  if str(job.quant_type or "") != str(entry["quant_type"]):
    raise ValueError(f"Streaming SVDQ job {job.path!r} records quant_type {job.quant_type!r} but "
                     f"its layer entry records {entry['quant_type']!r}.")
  colwise = str(job.shard_mode) == "col"
  span_spec = svdq_colwise_span_spec(entry, job.shard_mode)
  precomputed = svdq_context.weight_span(job.path) if colwise else None
  if span_spec is not None and precomputed is None:
    raise ValueError(f"Streaming SVDQ colwise layer {job.path!r} needs a pre-reduced weight span "
                     "for its smooth strategy.")
  return quantize_svdq_local_linear(
    linear,
    entry=entry,
    device=device,
    torch_dtype=torch.bfloat16,
    colwise_tp_group=svdq_context.colwise_tp_group if colwise else None,
    precomputed_weight_span=precomputed,
    activation_span=svdq_context.activation_span(job.path),
  )


def _quantized_job(
  job: LinearJob,
  reader: SourceReader,
  writer: Any,
  device: torch.device,
  existing_keys: set[str],
  existing_reader: ExistingOutputReader | None,
  shard_size_bytes: int,
  timings: dict[str, float],
  *,
  svdq_context: Any = None,
) -> None:
  from ..fp4.linear import NVFP4Linear, NVFP4WeightOnlyLinear
  from ..fp8.linear import QW8A8Linear, QW8A16Linear

  weight_records = [record for record in job.records if record.transform.endswith(":qweight")]
  if len(weight_records) != 1:
    raise ValueError(f"Streaming quantize job for {job.path!r} has no unique qweight record.")
  bias_records = [record for record in job.records if record.transform.endswith(":bias")]
  if bool(bias_records) != job.has_bias:
    raise ValueError(f"Streaming quantize job for {job.path!r} has inconsistent bias metadata.")
  local_in, local_out = job.local_shape
  read_bytes = reader.read_bytes(job.weight_source_key, job.weight_slices)
  if job.has_bias:
    assert job.bias_source_key is not None and job.bias_slices is not None
    read_bytes += reader.read_bytes(job.bias_source_key, job.bias_slices)
  _flush_before_read(writer, read_bytes, shard_size_bytes)

  weight_cpu = reader.read(job.weight_source_key, job.weight_slices)
  if tuple(weight_cpu.shape) != (local_out, local_in):
    raise ValueError(f"Source weight slices for {job.path!r} produced shape "
                     f"{tuple(weight_cpu.shape)}, expected {(local_out, local_in)}.")
  gpu_weight = weight_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
  del weight_cpu
  gpu_bias = None
  if job.has_bias:
    assert job.bias_source_key is not None and job.bias_slices is not None
    bias_cpu = reader.read(job.bias_source_key, job.bias_slices)
    if tuple(bias_cpu.shape) != (local_out, ):
      raise ValueError(f"Source bias slices for {job.path!r} produced shape "
                       f"{tuple(bias_cpu.shape)}, expected {(local_out,)}.")
    gpu_bias = bias_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
    del bias_cpu

  linear = torch.nn.Linear(local_in, local_out, bias=False, device="meta", dtype=torch.bfloat16)
  linear.weight = torch.nn.Parameter(gpu_weight, requires_grad=False)
  if job.has_bias:
    assert gpu_bias is not None
    linear.bias = torch.nn.Parameter(gpu_bias, requires_grad=False)
  quant_type = job.quant_type or ""
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  started = time.monotonic()
  if job.svdq_entry is not None:
    module = _svdq_quantized_module(job, linear, svdq_context, device)
  elif quant_type == "float8_weight_only":
    module = QW8A16Linear.from_linear(linear, "per_row")
  elif quant_type in ("float8_per_row", "float8_per_tensor", "float8_per_block"):
    module = QW8A8Linear.from_linear(linear, quant_type.removeprefix("float8_"))
  elif quant_type in ("nvfp4", "nvfp4_weight_only"):
    layer_cls = NVFP4WeightOnlyLinear if quant_type == "nvfp4_weight_only" else NVFP4Linear
    module = layer_cls.from_linear(linear, weight_scale_search=job.weight_scale_search)
  else:
    raise ValueError(f"Unsupported streaming quant_type {quant_type!r}.")
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  timings["quantization_seconds"] += time.monotonic() - started
  del linear, gpu_weight

  for record in job.records:
    slot = record.transform.rsplit(":", 1)[-1]
    tensor = getattr(module, slot)
    if slot == "bias" and job.svdq_entry is not None and str(job.shard_mode) == "row":
      assert gpu_bias is not None
      tensor = svdq_rowwise_bias_record(gpu_bias,
                                        local_out_features=local_out,
                                        padded_out_features=int(record.target_shape[0]))
    if tuple(int(dim) for dim in tensor.shape) != tuple(record.target_shape):
      raise ValueError(f"Quantized tensor {record.target_key!r} has shape "
                       f"{tuple(tensor.shape)}, expected {tuple(record.target_shape)}.")
    if str(tensor.dtype) != record.target_dtype:
      raise ValueError(f"Quantized tensor {record.target_key!r} has dtype {tensor.dtype}, "
                       f"expected {record.target_dtype}.")
    _emit_tensor(writer, existing_reader, existing_keys, record.target_key, tensor)
  del module, gpu_bias
  if device.type == "cuda":
    torch.cuda.empty_cache()


def _magi2_packed_job(
  job: Magi2PackedJob,
  reader: SourceReader,
  writer: Any,
  device: torch.device,
  existing_keys: set[str],
  existing_reader: ExistingOutputReader | None,
  shard_size_bytes: int,
  timings: dict[str, float],
) -> None:
  """Pack one rank-local base MoE layer and emit its seven canonical tensors."""

  from .. import magi2_packed as packed_module

  local = {}
  for record in job.sources:
    read_bytes = reader.read_bytes(record.source_key, record.slices)
    _flush_before_read(writer, read_bytes, shard_size_bytes)
    source = reader.read(record.source_key, record.slices)
    if tuple(source.shape) != tuple(record.target_shape) or str(
        source.dtype) != record.target_dtype:
      raise ValueError(f"Base packed source {record.source_key!r} produced "
                       f"{tuple(source.shape)}/{source.dtype}, expected "
                       f"{record.target_shape}/{record.target_dtype}.")
    local[record.target_key] = source.to(device=device).contiguous()
    del source
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  started = time.monotonic()
  payload = packed_module.pack_sm120_nvfp4_experts(
    local[f"{job.path}.W_gate_up"],
    local[f"{job.path}.W_down"],
    local[f"{job.path}.router.weight"],
    local[f"{job.path}.router.expert_bias"],
  )
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  timings["quantization_seconds"] += time.monotonic() - started
  del local
  packed_module.validate_magi2_packed_tensors(job.entry, payload)
  for target in job.targets:
    tensor = payload[target.payload_key]
    if tuple(tensor.shape) != target.shape or str(tensor.dtype) != target.dtype:
      raise ValueError(f"Base packed output {target.key!r} has {tuple(tensor.shape)}/"
                       f"{tensor.dtype}, expected {target.shape}/{target.dtype}.")
    _emit_tensor(writer, existing_reader, existing_keys, target.key, tensor)
  del tensor, payload
  if device.type == "cuda":
    torch.cuda.empty_cache()


def _bf16_job(
  job: LinearJob,
  reader: SourceReader,
  writer: Any,
  existing_keys: set[str],
  existing_reader: ExistingOutputReader | None,
  shard_size_bytes: int,
) -> None:
  weight_record = job.records[0]
  _flush_before_read(writer, reader.read_bytes(job.weight_source_key, job.weight_slices),
                     shard_size_bytes)
  weight_cpu = reader.read(job.weight_source_key, job.weight_slices)
  if tuple(weight_cpu.shape) != tuple(weight_record.target_shape):
    raise ValueError(f"Source weight slices for {job.path!r} produced shape "
                     f"{tuple(weight_cpu.shape)}, expected {tuple(weight_record.target_shape)}.")
  weight_cpu = _cast_to_target(weight_cpu, weight_record.target_dtype, weight_record.target_key)
  _emit_tensor(writer, existing_reader, existing_keys, weight_record.target_key, weight_cpu)
  del weight_cpu
  if job.has_bias:
    assert job.bias_source_key is not None and job.bias_slices is not None
    bias_record = job.records[1]
    _flush_before_read(writer, reader.read_bytes(job.bias_source_key, job.bias_slices),
                       shard_size_bytes)
    bias_cpu = reader.read(job.bias_source_key, job.bias_slices)
    if tuple(bias_cpu.shape) != tuple(bias_record.target_shape):
      raise ValueError(f"Source bias slices for {job.path!r} produced shape "
                       f"{tuple(bias_cpu.shape)}, expected {tuple(bias_record.target_shape)}.")
    bias_cpu = _cast_to_target(bias_cpu, bias_record.target_dtype, bias_record.target_key)
    _emit_tensor(writer, existing_reader, existing_keys, bias_record.target_key, bias_cpu)
    del bias_cpu


def _copy_job(
  job: CopyJob,
  reader: SourceReader,
  writer: Any,
  existing_keys: set[str],
  existing_reader: ExistingOutputReader | None,
  shard_size_bytes: int,
) -> None:
  record = job.record
  _flush_before_read(writer, reader.read_bytes(record.source_key, record.slices), shard_size_bytes)
  tensor = reader.read(record.source_key, record.slices)
  if tuple(tensor.shape) != tuple(record.target_shape):
    raise ValueError(f"Copied tensor {record.source_key!r} has shape {tuple(tensor.shape)}, "
                     f"expected {tuple(record.target_shape)}.")
  tensor = _cast_to_target(tensor, record.target_dtype, record.target_key)
  _emit_tensor(writer, existing_reader, existing_keys, record.target_key, tensor)
  del tensor


def _conversion_resource_report(
  binding: ComponentBinding,
  source_index: SourceWeightIndex,
  config: QuantizeConfig,
  device: torch.device,
  journal: StreamingJournal,
  *,
  source_io_seconds: float,
  output_io_seconds: float,
  resume_verify_io_seconds: float,
  quantization_seconds: float,
  resume_check_seconds: float,
  colwise_weight_span_source_bytes: int = 0,
  colwise_weight_span_seconds: float = 0.0,
) -> dict[str, Any]:
  """Compute rank-local byte, weight-ratio, timing and backend provenance metrics."""

  source_records = {}
  for job in binding.jobs:
    if isinstance(job, LinearJob):
      records = job.records
    elif isinstance(job, Magi2PackedJob):
      records = job.sources
    else:
      records = (job.record, )
    for record in records:
      source_records.setdefault(record.source_key, record.slices)
  metadata_reader = SourceReader(source_index)
  local_sources = {
    key: metadata_reader.read_bytes(key, slices)
    for key, slices in source_records.items()
  }
  metadata_reader.close()
  full_sources = {
    key: tensor_nbytes(tensor.shape, tensor.dtype)
    for key, tensor in source_index.tensors.items()
  }
  replicated = {key: value for key, value in local_sources.items() if value == full_sources[key]}
  quantized_weights = 0
  bf16_weights = 0
  fp32_weights = 0
  svdq_payload_bytes = 0
  svdq_source_bytes = 0
  for job in binding.jobs:
    if isinstance(job, LinearJob):
      count = int(job.local_shape[0]) * int(job.local_shape[1])
      if job.svdq_entry is not None:
        # SVDQ reports the logical local weight matrix here so coverage ratios stay comparable,
        # and the actual on-disk payload separately.
        svdq_payload_bytes += sum(
          tensor_nbytes(record.target_shape, record.target_dtype) for record in job.records)
        svdq_source_bytes += local_sources.get(job.weight_source_key, 0)
        if job.bias_source_key is not None:
          svdq_source_bytes += local_sources.get(job.bias_source_key, 0)
      if job.quant_type is not None:
        quantized_weights += count
      elif job.records[0].target_dtype == "torch.bfloat16":
        bf16_weights += count
      elif job.records[0].target_dtype == "torch.float32":
        fp32_weights += count
    elif isinstance(job, Magi2PackedJob):
      for record in job.sources:
        if record.target_key.endswith(("W_gate_up", "W_down")):
          quantized_weights += math.prod(record.target_shape)
        elif record.target_key.endswith("router.weight"):
          fp32_weights += math.prod(record.target_shape)
    elif job.record.target_key.endswith(".weight"):
      count = math.prod(job.record.target_shape)
      if job.record.target_dtype == "torch.bfloat16":
        bf16_weights += count
      elif job.record.target_dtype == "torch.float32":
        fp32_weights += count
  total_weights = quantized_weights + bf16_weights + fp32_weights
  backend = getattr(config.backend, "name", str(config.backend))
  provenance = {
    "backend": backend,
    "serialization": getattr(binding, "serialization", _serialization_kind(config)),
    "device": str(device),
  }
  if device.type == "cuda" and torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(device)
    provenance["arch"] = f"sm{major}{minor}"
  if isinstance(binding, Magi2ComponentBinding):
    entry = next(iter(binding.packed_layers.values()))
    provenance.update({
      "packed_backend": entry["packed"]["backend"],
      "packed_quantization": entry["packed"]["quantization"],
      "flashinfer_version": entry["flashinfer"]["flashinfer_version"],
      "flashinfer_source_commit": entry["flashinfer"]["source_commit"],
      "arch": entry["arch"],
    })
  if getattr(binding, "auto_precision", None) is not None:
    provenance["auto_precision"] = {
      "format_version":
      binding.auto_precision["format_version"],
      "match":
      binding.auto_precision["match"],
      "model_class":
      binding.auto_precision["model"]["class"],
      "candidate_fingerprint":
      binding.auto_precision["model"]["candidate_fingerprint"],
      "source_world_size":
      (int(binding.auto_precision_source_world_size) if binding.auto_precision_source_world_size
       is not None else int(binding.auto_precision["topology"]["world_size"])),
      "checkpoint_world_size":
      int(binding.auto_precision["topology"]["world_size"]),
    }
  return {
    "source_bytes":
    sum(full_sources.values()),
    "rank_local_source_bytes":
    sum(local_sources.values()),
    "target_bytes":
    journal.output_bytes,
    "source_tensor_count":
    len(full_sources),
    "rank_local_source_tensor_count":
    len(local_sources),
    "max_local_source_tensor_bytes":
    max(local_sources.values(), default=0),
    "max_local_source_job_bytes":
    binding.max_source_read_bytes(),
    "max_local_target_tensor_bytes":
    max(
      (tensor_nbytes(shape, dtype) for shape, dtype in binding.target_specs.values()),
      default=0,
    ),
    "replicated_tensor_count":
    len(replicated),
    "replicated_source_bytes":
    sum(replicated.values()),
    "replicated_source_full_bytes":
    sum(full_sources[key] for key in replicated),
    "colwise_weight_span_source_bytes":
    int(colwise_weight_span_source_bytes),
    "quantized_weight_params":
    quantized_weights,
    "bf16_weight_params":
    bf16_weights,
    "fp32_weight_params":
    fp32_weights,
    "actual_quantized_weight_ratio":
    quantized_weights / total_weights if total_weights else 0.0,
    "actual_bf16_weight_ratio":
    bf16_weights / total_weights if total_weights else 0.0,
    "actual_fp32_weight_ratio":
    fp32_weights / total_weights if total_weights else 0.0,
    "svdq_quantized_payload_bytes":
    svdq_payload_bytes,
    "svdq_source_weight_bytes":
    svdq_source_bytes,
    "svdq_payload_byte_ratio":
    (svdq_payload_bytes / svdq_source_bytes if svdq_source_bytes else 0.0),
    "weight_ratio_scope":
    (_SVDQ_WEIGHT_RATIO_SCOPE if svdq_payload_bytes else _NATIVE_WEIGHT_RATIO_SCOPE),
    "source_tree_copied":
    False,
    "timing_scope":
    "stage wall-time; includes reads, concatenation/copies, hashing and journal updates",
    "timing": {
      "source_io_seconds": source_io_seconds,
      "output_io_seconds": output_io_seconds,
      "resume_verify_io_seconds": resume_verify_io_seconds,
      "io_seconds": source_io_seconds + output_io_seconds + resume_verify_io_seconds,
      "quantization_seconds": quantization_seconds,
      "resume_check_seconds": resume_check_seconds,
      "colwise_weight_span_seconds": colwise_weight_span_seconds,
    },
    "provenance":
    provenance,
  }


def _require_tp_group_success(
  dist: Any,
  colwise_tp_group: Any,
  *,
  label: str,
  local_error: str | None,
  local_exception: BaseException | None = None,
) -> None:
  """Fail on every rank when any rank failed to prepare one colwise span input.

  The status exchange reaches the whole TP group before any rank enters a span ``all_reduce``, so
  a rank whose local read, shape check or allocation failed reports the failure to its peers
  instead of leaving them blocked in a collective that can never complete. A single-rank run has
  no peer to synchronize with, so its original exception propagates instead of being wrapped into
  a symmetric-failure ``RuntimeError``.

  :param dist: Initialized ``torch.distributed`` module, or ``None`` to import it on demand. A
    missing module never skips the exchange while a TP group is present, so a caller that forgets
    it cannot silently reintroduce the asymmetric-collective hang.
  :param colwise_tp_group: TP process group, or ``None`` when no reduction is needed.
  :param label: Phase label naming the component in the error message.
  :param local_error: ``None`` when this rank prepared its input, else the error summary.
  :param local_exception: The exception ``local_error`` summarizes; re-raised unchanged when this
    rank has no peer to synchronize with.
  :raises RuntimeError: If this rank or any peer rank failed while a TP group is present.
  """

  module = dist
  if colwise_tp_group is not None and module is None:
    import torch.distributed

    module = torch.distributed
  if colwise_tp_group is None or not module.is_initialized():
    if local_exception is not None:
      raise local_exception
    if local_error is not None:
      raise RuntimeError(f"Streaming conversion {label} failed: {local_error}")
    return
  gathered: list[Any] = [None] * int(colwise_tp_group.size())
  module.all_gather_object(gathered, {"error": local_error or ""}, group=colwise_tp_group)
  errors = [f"rank{index}: {item['error']}" for index, item in enumerate(gathered) if item["error"]]
  if errors:
    raise RuntimeError(f"Streaming conversion {label} failed on " + "; ".join(errors))


def _reduce_svdq_colwise_spans(
  *,
  bindings: Mapping[str, ComponentBinding],
  component_names: Sequence[str],
  source_indexes: Mapping[str, Any],
  device: torch.device,
  colwise_tp_group: Any,
  dist: Any = None,
) -> tuple[dict[tuple[str, str], torch.Tensor], dict[str, str], dict[str, dict[str, Any]]]:
  """MAX-reduce every colwise SVDQ layer's weight span once, before the conversion phase.

  The reduction runs for all components and all layers on every rank in a fixed order and never
  consults per-rank journal state, so the collective sequence is rank-invariant. Each layer's
  rank-local read and shape check happens first and its status is exchanged across the TP group
  before the span ``all_reduce``, so a rank-local failure raises on every rank instead of
  deadlocking the group. Each component's spans are hashed in job order into the digest recorded
  in the journal.

  :param bindings: Component bindings keyed by component name.
  :param component_names: Component order used by the conversion.
  :param source_indexes: Source weight indexes keyed by component name.
  :param device: Device the span arithmetic runs on.
  :param colwise_tp_group: TP process group, or ``None`` for single-rank conversion.
  :param dist: Initialized ``torch.distributed`` module of the TP group, or ``None`` to let the
    status exchange import it on demand.
  :returns: ``(spans, digests, stats)`` keyed by ``(component, layer)``/component.
  """

  spans: dict[tuple[str, str], torch.Tensor] = {}
  digests: dict[str, str] = {}
  stats: dict[str, dict[str, Any]] = {}
  for name in component_names:
    binding = bindings[name]
    started = time.monotonic()
    reader = SourceReader(source_indexes[name])
    label = f"svdq colwise weight span of component {name!r}"
    read_bytes = 0
    component_spans: list[tuple[str, torch.Tensor]] = []
    try:
      pending: list[tuple[LinearJob, str, torch.dtype]] = []
      prepare_error: str | None = None
      prepare_exception: BaseException | None = None
      try:
        for job in binding.jobs:
          if not isinstance(job, LinearJob) or job.svdq_entry is None:
            continue
          span_spec = svdq_colwise_span_spec(job.svdq_entry, job.shard_mode)
          if span_spec is None:
            continue
          pending.append((job, span_spec[0], span_spec[1]))
      except Exception as exc:
        prepare_error = f"{type(exc).__name__}: {exc}"
        prepare_exception = exc
      _require_tp_group_success(dist,
                                colwise_tp_group,
                                label=f"{label} plan",
                                local_error=prepare_error,
                                local_exception=prepare_exception)
      for job, precision, math_dtype in pending:
        local_error = None
        local_exception = None
        local_span: torch.Tensor | None = None
        try:
          read_bytes += reader.read_bytes(job.weight_source_key, job.weight_slices)
          local_weight = reader.read(job.weight_source_key, job.weight_slices)
          expected_shape = (int(job.local_shape[1]), int(job.local_shape[0]))
          if tuple(local_weight.shape) != expected_shape:
            raise ValueError(f"Source weight slices for SVDQ colwise layer {job.path!r} produced "
                             f"shape {tuple(local_weight.shape)}, expected {expected_shape}.")
          local_span = local_svdq_colwise_weight_span(
            local_weight.to(device=device, dtype=torch.bfloat16),
            precision=precision,
            math_dtype=math_dtype,
            device=device,
          )
          del local_weight
        except Exception as exc:
          local_error = f"{job.path!r}: {type(exc).__name__}: {exc}"
          local_exception = exc
        _require_tp_group_success(dist,
                                  colwise_tp_group,
                                  label=label,
                                  local_error=local_error,
                                  local_exception=local_exception)
        assert local_span is not None
        span = reduce_svdq_colwise_weight_span(local_span, colwise_tp_group=colwise_tp_group)
        spans[(name, job.path)] = span
        component_spans.append((job.path, span))
    finally:
      reader.close()
    digests[name] = colwise_spans_digest(name, component_spans)
    stats[name] = {
      "source_bytes": int(read_bytes),
      "layer_count": len(component_spans),
      "seconds": round(time.monotonic() - started, 4),
    }
  return spans, digests, stats


def _phase_e0_colwise_check(
  component_dir: Path,
  expected_digest: str,
  *,
  resume: bool = True,
) -> None:
  """Reject a stale journal whose recorded colwise smooth span digest differs.

  A fresh run never compares the digest: Phase D owns the "artifacts already exist" guard, so a
  leftover directory reports the actionable ``pass --resume`` error instead of a digest mismatch
  that names a resume the caller never asked for.

  :param component_dir: Component checkpoint directory that may already hold a journal.
  :param expected_digest: Digest the current run would record.
  :param resume: Whether this run resumes an existing checkpoint.
  :raises ValueError: If a journal exists with a different ``colwise_spans`` digest.
  """

  if not resume:
    return
  if not component_dir.is_dir():
    return
  existing = StreamingJournal.load(component_dir)
  if existing is None:
    return
  recorded = existing.digests.get("colwise_spans")
  if recorded != expected_digest:
    raise ValueError(f"Resume colwise smooth span digest mismatch at {component_dir}: recorded "
                     f"{recorded!r} != expected {expected_digest!r}.")


def _svdq_manifest_block(
  binding: ComponentBinding,
  config: QuantizeConfig,
  *,
  colwise_spans_sha256: str | None,
  quantize_device: str,
  sidecar_sha256: str | None = None,
) -> dict[str, Any]:
  """Build the ``manifest["svdq"]`` block from the binding's SVDQ layer records.

  :param binding: Component binding whose jobs hold the SVDQ layer entries.
  :param config: Quantization config of the run.
  :param colwise_spans_sha256: Digest of the reduced colwise weight spans, or ``None`` for
    non-SVDQ runs.
  :param quantize_device: Device type the conversion actually quantized on. Streaming decomposes
    and packs on its compute device, so this replaces the requested ``quantize_device`` value and
    the recorded provenance never claims a device the run did not use.
  :param sidecar_sha256: Digest of the calibration sidecar a post-training run consumed, or
    ``None`` for a dynamic-quantization run.
  :returns: The manifest block, or an empty mapping when the binding carries no SVDQ layers.
  """

  layers: dict[str, Any] = {}
  for job in binding.jobs:
    if not isinstance(job, LinearJob) or job.svdq_entry is None:
      continue
    entry = job.svdq_entry
    layers[job.path] = svdq_entry_manifest_view(
      entry,
      serialize_prefix=svdq_serialize_prefix(job.path),
    )
  if not layers:
    return {}
  details = svdq_quant_type_details(str(config.quant_type))
  tp_size = int(getattr(binding, "tp_size", 1) or 1)
  resolved_svdq_kwargs = svdq_path_free_kwargs(config.get_svdq_kwargs())
  resolved_svdq_kwargs["quantize_device"] = str(quantize_device)
  # Every layer record repeats the component's resolved kwargs so the loader can reject a
  # manifest whose per-layer provenance disagrees with the component block. The in-memory job
  # entries keep the config kwargs the conversion ran with.
  for view in layers.values():
    view["resolved_svdq_kwargs"] = dict(resolved_svdq_kwargs)
  return {
    "format_version": SVDQ_STREAMING_FORMAT_VERSION,
    "tp_mode": "native" if tp_size > 1 else "none",
    "tp_size": tp_size,
    "quant_type": str(config.quant_type),
    "canonical_quant_type": details["canonical_quant_type"],
    "canonical_precision": details["canonical_precision"],
    "precision_aliases": dict(SVDQ_PRECISION_ALIASES),
    "resolved_svdq_kwargs": resolved_svdq_kwargs,
    "sidecar_sha256": sidecar_sha256,
    "colwise_spans_sha256": colwise_spans_sha256,
    "layers": layers,
  }


def _component_manifest(
  *,
  component: str,
  class_ref: str,
  config: QuantizeConfig,
  binding: ComponentBinding,
  journal: StreamingJournal,
  shard_size_bytes: int,
  colwise_spans_sha256: str | None = None,
  sidecar_sha256: str | None = None,
  quantize_device: str = "cuda",
  nonpersistent_buffers: Mapping[str, Any] | None = None,
  tensor_attributes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  files = journal.files
  manifest: dict[str, Any] = {
    "format": "cache_dit_quantized_component",
    "version": 1,
    "component": component,
    "backend": config.backend.value,
    "quant_type": config.quant_type,
    "serialization": _serialization_kind(config),
    "class": class_ref,
    "quantize_config": _config_snapshot(config),
    "native_layers": {
      name: dict(entry)
      for name, entry in binding.native_layers.items()
    },
    "storage_dtypes": dict(binding.storage_dtypes),
    "streaming": {
      "format_version": STREAMING_FORMAT_VERSION,
      "weight_files": [record.name for record in files],
      "index": INDEX_FILENAME,
      "shard_size_bytes": int(shard_size_bytes),
      "file_count": len(files),
      "output_bytes": journal.output_bytes,
      "digests": journal.digests,
    },
  }
  if isinstance(binding, Magi2ComponentBinding):
    from ..magi2_packed import build_magi2_packed_component_block

    manifest["serialization"] = binding.serialization
    manifest["magi2_packed"] = build_magi2_packed_component_block(binding.packed_layers)
    manifest.pop("native_layers")
    manifest.pop("storage_dtypes")
  svdq_block = _svdq_manifest_block(binding,
                                    config,
                                    colwise_spans_sha256=colwise_spans_sha256,
                                    quantize_device=quantize_device,
                                    sidecar_sha256=sidecar_sha256)
  if svdq_block:
    manifest["svdq"] = svdq_block
    # Component manifests are dumped with sort_keys=True, which sorts svdq.layers keys on disk but
    # never sorts lists; emit quantized_layers in canonical sorted order so it matches on reload.
    manifest["quantized_layers"] = sorted(str(name) for name in svdq_block["layers"])
  if binding.tp_plan is not None:
    manifest["tp_plan"] = dict(binding.tp_plan)
  if getattr(binding, "auto_precision", None) is not None:
    manifest["auto_precision"] = dict(binding.auto_precision)
  if nonpersistent_buffers:
    manifest["nonpersistent_buffers"] = copy.deepcopy(dict(nonpersistent_buffers))
  if tensor_attributes:
    manifest["tensor_attributes"] = copy.deepcopy(dict(tensor_attributes))
  return manifest


def _write_component_artifacts(
  *,
  component: str,
  component_dir: Path,
  shell: torch.nn.Module,
  class_ref: str,
  component_config: Any,
  config: QuantizeConfig,
  binding: ComponentBinding,
  journal: StreamingJournal,
  shard_size_bytes: int,
  colwise_spans_sha256: str | None = None,
  sidecar_sha256: str | None = None,
  quantize_device: str = "cuda",
  nonpersistent_buffers: Mapping[str, torch.Tensor] | None = None,
  tensor_attributes: Mapping[str, tuple[str, Any]] | None = None,
) -> dict[str, Any]:
  files = journal.files
  write_index(component_dir, files)
  _save_component_config_value(shell, component_config, component_dir)
  buffer_spec = _save_nonpersistent_buffers(component_dir, nonpersistent_buffers)
  attribute_spec = _save_tensor_attributes(component_dir, tensor_attributes)
  manifest = _component_manifest(
    component=component,
    class_ref=class_ref,
    config=config,
    binding=binding,
    journal=journal,
    shard_size_bytes=shard_size_bytes,
    colwise_spans_sha256=colwise_spans_sha256,
    sidecar_sha256=sidecar_sha256,
    quantize_device=quantize_device,
    nonpersistent_buffers=buffer_spec,
    tensor_attributes=attribute_spec,
  )
  write_json_atomic(component_dir / _COMPONENT_MANIFEST, manifest)
  return manifest


def _component_dir_rel(save_dir: Path, component_dir: Path) -> str:
  return component_dir.relative_to(save_dir).as_posix()


def _convert_one_component(
  *,
  component: str,
  component_dir: Path,
  shell: torch.nn.Module,
  class_ref: str,
  component_config: Any,
  config: QuantizeConfig,
  binding: ComponentBinding,
  source_index: SourceWeightIndex,
  state: Mapping[str, Any],
  device: torch.device,
  shard_size_bytes: int,
  journal_tp_size: int,
  journal_tp_rank: int,
  resume: bool,
  monitor: ResourceMonitor,
  rank: int,
  resume_check_seconds: float,
  svdq_context: Any = None,
  colwise_spans_sha256: str | None = None,
  sidecar_sha256: str | None = None,
  colwise_weight_span_source_bytes: int = 0,
  colwise_weight_span_seconds: float = 0.0,
  nonpersistent_buffers: Mapping[str, torch.Tensor] | None = None,
  tensor_attributes: Mapping[str, tuple[str, Any]] | None = None,
) -> dict[str, Any]:
  from .writer import ShardedSafetensorsWriter

  started = time.monotonic()
  component_context = (dataclasses.replace(svdq_context, component=component)
                       if svdq_context is not None else None)
  # Streaming decomposes and packs on `device`, so that device is the SVDQ quantize device the
  # manifest has to record.
  quantize_device = str(torch.device(device).type)
  existing_keys: set[str] = set(state["existing_keys"])
  initial_existing_keys = set(existing_keys)
  completed_resume = bool(state["completed"])
  report_name = f"{_REPORT_PREFIX}.rank{rank}.json"
  journal: StreamingJournal
  if completed_resume:
    journal = state["journal"]
    assert journal is not None
    _write_component_artifacts(
      component=component,
      component_dir=component_dir,
      shell=shell,
      class_ref=class_ref,
      component_config=component_config,
      config=config,
      binding=binding,
      journal=journal,
      shard_size_bytes=shard_size_bytes,
      colwise_spans_sha256=colwise_spans_sha256,
      sidecar_sha256=sidecar_sha256,
      quantize_device=quantize_device,
      nonpersistent_buffers=nonpersistent_buffers,
      tensor_attributes=tensor_attributes,
    )
    stats = {
      "rank":
      rank,
      "output_digest":
      journal.digests["output"],
      "output_bytes":
      journal.output_bytes,
      "file_count":
      len(journal.files),
      "weight_files": [record.name for record in journal.files],
      "resumed":
      True,
      "resume_existing_keys":
      len(initial_existing_keys),
      "adopted_files":
      int(state.get("adopted_files", 0)),
      "completed_by_resume":
      True,
      "resume_invocations":
      int(bool(resume)),
      "recomputed_partial_jobs":
      0,
      "quantized_layers":
      len(binding.native_layers) + len(getattr(binding, "packed_layers", {})) +
      sum(1 for job in binding.jobs if isinstance(job, LinearJob) and job.svdq_entry is not None),
      "packed_layers":
      len(getattr(binding, "packed_layers", {})),
      "packed_bytes":
      sum(target.geometry_entry()["bytes"] for job in binding.jobs
          if isinstance(job, Magi2PackedJob) for target in job.targets),
      "bf16_layers":
      sum(1 for job in binding.jobs if isinstance(job, LinearJob) and job.quant_type is None),
      "copy_tensors":
      sum(1 for job in binding.jobs if isinstance(job, CopyJob)),
    }
    stats.update(
      _conversion_resource_report(
        binding,
        source_index,
        config,
        device,
        journal,
        source_io_seconds=0.0,
        output_io_seconds=0.0,
        resume_verify_io_seconds=0.0,
        quantization_seconds=0.0,
        resume_check_seconds=resume_check_seconds,
        colwise_weight_span_source_bytes=colwise_weight_span_source_bytes,
        colwise_weight_span_seconds=colwise_weight_span_seconds,
      ))
    stats["resources"] = monitor.finish()
    write_json_atomic(component_dir / report_name, stats)
    return stats

  journal = state["journal"]
  if journal is None:
    journal = StreamingJournal.create(
      component_dir,
      component=component,
      tp_size=journal_tp_size,
      tp_rank=journal_tp_rank,
      shard_size_bytes=shard_size_bytes,
      digests=binding.digests(),
      sidecar_digest=sidecar_sha256,
      colwise_spans_digest=colwise_spans_sha256,
    )
  existing_reader = ExistingOutputReader(journal, component_dir)
  timings = {"quantization_seconds": 0.0}
  writer = ShardedSafetensorsWriter(
    component_dir,
    shard_size_bytes,
    start_file_index=journal.next_file_index(),
    existing_keys=existing_keys,
    on_file_written=journal.record_file,
  )
  reader = SourceReader(source_index)
  recomputed_partial_jobs = 0
  try:
    monitor.sample()
    for job in binding.jobs:
      keys = _job_output_keys(job)
      missing = [key for key in keys if key not in existing_keys]
      if not missing:
        continue
      if len(missing) != len(keys):
        recomputed_partial_jobs += 1
      if isinstance(job, Magi2PackedJob):
        _magi2_packed_job(job, reader, writer, device, existing_keys, existing_reader,
                          shard_size_bytes, timings)
      elif isinstance(job, LinearJob):
        if job.quant_type is None:
          _bf16_job(job, reader, writer, existing_keys, existing_reader, shard_size_bytes)
        else:
          _quantized_job(job,
                         reader,
                         writer,
                         device,
                         existing_keys,
                         existing_reader,
                         shard_size_bytes,
                         timings,
                         svdq_context=component_context)
      else:
        _copy_job(job, reader, writer, existing_keys, existing_reader, shard_size_bytes)
      monitor.sample()
    writer.close()
    monitor.sample()
  finally:
    reader.close()
    existing_reader.close()

  journal = StreamingJournal.load(component_dir)
  if journal is None:
    raise RuntimeError(f"Streaming journal disappeared during conversion at {component_dir}.")
  written = journal.existing_keys()
  expected = set(binding.target_specs)
  if written != expected:
    raise RuntimeError(f"Streaming output keys for {component!r} do not match the binding: "
                       f"missing={sorted(expected - written)[:8]}, "
                       f"unexpected={sorted(written - expected)[:8]}")
  journal.mark_completed()
  _write_component_artifacts(
    component=component,
    component_dir=component_dir,
    shell=shell,
    class_ref=class_ref,
    component_config=component_config,
    config=config,
    binding=binding,
    journal=journal,
    shard_size_bytes=shard_size_bytes,
    colwise_spans_sha256=colwise_spans_sha256,
    sidecar_sha256=sidecar_sha256,
    quantize_device=quantize_device,
    nonpersistent_buffers=nonpersistent_buffers,
    tensor_attributes=tensor_attributes,
  )
  stats = {
    "rank":
    rank,
    "output_digest":
    journal.digests["output"],
    "output_bytes":
    journal.output_bytes,
    "file_count":
    len(journal.files),
    "weight_files": [record.name for record in journal.files],
    "resumed":
    bool(resume and initial_existing_keys),
    "resume_existing_keys":
    len(initial_existing_keys),
    "recomputed_partial_jobs":
    recomputed_partial_jobs,
    "adopted_files":
    int(state.get("adopted_files", 0)),
    "completed_by_resume":
    False,
    "resume_invocations":
    int(bool(resume)),
    "quantized_layers":
    len(binding.native_layers) + len(getattr(binding, "packed_layers", {})) +
    sum(1 for job in binding.jobs if isinstance(job, LinearJob) and job.svdq_entry is not None),
    "packed_layers":
    len(getattr(binding, "packed_layers", {})),
    "packed_bytes":
    sum(target.geometry_entry()["bytes"] for job in binding.jobs if isinstance(job, Magi2PackedJob)
        for target in job.targets),
    "bf16_layers":
    sum(1 for job in binding.jobs if isinstance(job, LinearJob) and job.quant_type is None),
    "copy_tensors":
    sum(1 for job in binding.jobs if isinstance(job, CopyJob)),
  }
  stats.update(
    _conversion_resource_report(
      binding,
      source_index,
      config,
      device,
      journal,
      source_io_seconds=reader.io_seconds,
      output_io_seconds=writer.io_seconds,
      resume_verify_io_seconds=existing_reader.io_seconds,
      quantization_seconds=timings["quantization_seconds"],
      resume_check_seconds=resume_check_seconds,
      colwise_weight_span_source_bytes=colwise_weight_span_source_bytes,
      colwise_weight_span_seconds=colwise_weight_span_seconds,
    ))
  stats["resources"] = monitor.finish()
  stats["elapsed_seconds"] = round(time.monotonic() - started, 4)
  write_json_atomic(component_dir / report_name, stats)
  return stats


@contextlib.contextmanager
def _meta_parameter_context():
  """Construct module parameters on meta while constructor-computed buffers stay concrete.

  Not thread-safe; component construction is process-serial in streaming conversion.
  """

  original = torch.nn.Module.register_parameter

  def register_meta_parameter(module, name, param):
    original(module, name, param)
    if param is None:
      return
    entry = module._parameters[name]
    if entry is None or entry.is_meta:
      return
    kwargs = dict(entry.__dict__)
    kwargs["requires_grad"] = param.requires_grad
    hf_initialized = kwargs.pop("_is_hf_initialized", None)
    module._parameters[name] = type(entry)(entry.to("meta"), **kwargs)
    if hf_initialized is not None:
      module._parameters[name]._is_hf_initialized = hf_initialized

  torch.nn.Module.register_parameter = register_meta_parameter
  try:
    yield
  finally:
    torch.nn.Module.register_parameter = original


def _tensor_leaf_matches(name: str, expected: torch.Tensor, tensor: torch.Tensor,
                         kind_label: str) -> torch.Tensor:
  """Validate one constructor tensor against the meta shell leaf and clone it on CPU."""

  if tensor.is_meta:
    raise ValueError(f"{kind_label} {name!r} is still on the meta device after construction; "
                     "it cannot be stored as a concrete constructor constant.")
  if tuple(tensor.shape) != tuple(expected.shape) or tensor.dtype != expected.dtype:
    raise ValueError(f"{kind_label} {name!r} has shape/dtype "
                     f"{tuple(tensor.shape)}/{tensor.dtype}, expected "
                     f"{tuple(expected.shape)}/{expected.dtype} from the meta shell.")
  value = tensor.detach().to("cpu").contiguous().clone()
  if value.is_complex():
    finite = bool(torch.isfinite(value.real).all()) and bool(torch.isfinite(value.imag).all())
  elif value.is_floating_point():
    finite = bool(torch.isfinite(value).all())
  else:
    finite = True
  if not finite:
    raise ValueError(f"{kind_label} {name!r} has non-finite values; refusing to store it in the "
                     "streaming checkpoint.")
  return value


def _materialize_constructor_state(
  component_cls: type,
  component_config: Any,
  buffer_names: Sequence[str] = (),
  attribute_names: Sequence[str] = (),
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[str, Any]]]:
  """Extract constructor-computed values for approved non-persistent state.

  The component shell is rebuilt with meta parameters but concrete constructor buffers and
  tensor attributes, so fixed constants (for example sinusoidal frequency tables and RoPE
  tables) keep their real values without allocating model weights. Approved names must be
  deterministic pure functions of the component config computed in ``__init__``; values that
  depend on loaded checkpoint weights or random state are not safe to opt in.

  :param component_cls: Pipeline component model class.
  :param component_config: Saved component config snapshot passed to the constructor.
  :param buffer_names: Exact non-persistent buffer names approved by the caller.
  :param attribute_names: Exact tensor attribute paths approved by the caller.
  :returns: ``(buffers, attributes)`` mappings holding detached CPU values.
  :raises ValueError: When approved state is missing, stays on meta, changes shape or dtype
    relative to the meta shell, or holds non-finite floating-point values.
  """

  from ..serialization import _iter_tensor_attributes

  def construct():
    if hasattr(component_cls, "from_config"):
      return component_cls.from_config(copy.deepcopy(component_config))
    return component_cls(copy.deepcopy(component_config))

  with torch.device("meta"):
    meta_shell = construct()
  with _meta_parameter_context():
    constructor_shell = construct()
  meta_buffers = dict(meta_shell.named_buffers())
  shell_buffers = dict(constructor_shell.named_buffers())
  buffers: dict[str, torch.Tensor] = {}
  for name in buffer_names:
    expected = meta_buffers.get(name)
    if expected is None:
      raise ValueError(f"Non-persistent buffer {name!r} is missing from the component meta "
                       "shell.")
    tensor = shell_buffers.get(name)
    if tensor is None:
      raise ValueError(f"Constructor shell has no non-persistent buffer {name!r} to allow.")
    buffers[name] = _tensor_leaf_matches(name, expected, tensor, "Non-persistent buffer")

  meta_attributes = {
    path: (kind, value)
    for path, kind, value in _iter_tensor_attributes(meta_shell)
  }
  shell_attributes = {
    path: (kind, value)
    for path, kind, value in _iter_tensor_attributes(constructor_shell)
  }
  attributes: dict[str, tuple[str, Any]] = {}
  for name in attribute_names:
    expected_entry = meta_attributes.get(name)
    if expected_entry is None:
      raise ValueError(f"Tensor attribute {name!r} is missing from the component meta shell.")
    expected_kind, expected_value = expected_entry
    actual_entry = shell_attributes.get(name)
    if actual_entry is None:
      raise ValueError(f"Tensor attribute {name!r} is missing from the constructor shell.")
    actual_kind = actual_entry[0]
    if actual_kind != expected_kind:
      raise ValueError(f"Tensor attribute {name!r} kind mismatch: constructor shell has "
                       f"{actual_kind}, expected {expected_kind}.")
    actual_value = actual_entry[1]
    expected_values = [expected_value] if expected_kind == "tensor" else list(expected_value)
    actual_values = [actual_value] if expected_kind == "tensor" else list(actual_value)
    if len(expected_values) != len(actual_values):
      raise ValueError(f"Tensor attribute {name!r} length {len(actual_values)} does not match "
                       f"the meta shell length {len(expected_values)}.")
    values = [
      _tensor_leaf_matches(name, expected_leaf, actual_leaf, "Tensor attribute")
      for expected_leaf, actual_leaf in zip(expected_values, actual_values)
    ]
    attributes[name] = (expected_kind, values[0] if expected_kind == "tensor" else values)
  return buffers, attributes


def _materialize_constructor_buffers(
  component_cls: type,
  component_config: Any,
  names: Sequence[str],
) -> dict[str, torch.Tensor]:
  """Extract constructor-computed values for approved non-persistent buffers.

  :param component_cls: Pipeline component model class.
  :param component_config: Saved component config snapshot passed to the constructor.
  :param names: Exact non-persistent buffer names approved by the caller.
  :returns: Mapping from buffer name to a detached CPU tensor.
  :raises ValueError: When an approved buffer is missing, stays on meta, changes shape or dtype
    relative to the meta shell, or holds non-finite floating-point values.
  """

  buffers, _ = _materialize_constructor_state(component_cls, component_config, buffer_names=names)
  return buffers


def _save_safetensors_atomic(
  component_dir: Path,
  filename: str,
  state: Mapping[str, torch.Tensor],
) -> None:
  """Write one component safetensors file through a same-directory temporary file.

  :param component_dir: Component checkpoint directory.
  :param filename: Final file name inside ``component_dir``.
  :param state: Tensors to serialize.
  """

  from safetensors.torch import save_file

  handle, temp_name = tempfile.mkstemp(prefix=f".{filename}.", suffix=".tmp", dir=component_dir)
  os.close(handle)
  try:
    save_file(dict(state), temp_name)
    os.replace(temp_name, component_dir / filename)
  finally:
    if os.path.exists(temp_name):
      os.unlink(temp_name)


def _save_nonpersistent_buffers(
  component_dir: Path,
  buffers: Mapping[str, torch.Tensor] | None,
) -> dict[str, Any] | None:
  """Write approved constructor buffers and return their manifest block.

  :param component_dir: Component checkpoint directory.
  :param buffers: Mapping from exact buffer name to CPU tensor, or ``None``.
  :returns: The ``nonpersistent_buffers`` manifest block, or ``None`` when empty.
  """

  if not buffers:
    return None
  state = {
    name: tensor.detach().to("cpu").contiguous().clone()
    for name, tensor in sorted(buffers.items())
  }
  _save_safetensors_atomic(component_dir, _NONPERSISTENT_BUFFERS_FILENAME, state)
  return {"weights": _NONPERSISTENT_BUFFERS_FILENAME, "tensors": sorted(state)}


def _save_tensor_attributes(
  component_dir: Path,
  attributes: Mapping[str, tuple[str, Any]] | None,
) -> dict[str, Any] | None:
  """Write approved constructor tensor attributes and return their manifest block.

  :param component_dir: Component checkpoint directory.
  :param attributes: Mapping from attribute path to ``(kind, value)``, or ``None``.
  :returns: The ``tensor_attributes`` manifest block, or ``None`` when empty.
  """

  if not attributes:
    return None
  state: dict[str, torch.Tensor] = {}
  entries = []
  complex_tensors: dict[str, str] = {}
  for path, (kind, value) in sorted(attributes.items()):
    values = [value] if kind == "tensor" else list(value)
    entry = {"path": path, "kind": kind}
    if kind != "tensor":
      entry["length"] = len(values)
    entries.append(entry)
    for index, tensor in enumerate(values):
      key = path if kind == "tensor" else f"{path}.{index}"
      if tensor.is_complex():
        complex_tensors[key] = str(tensor.dtype)
        tensor = torch.view_as_real(tensor)
      state[key] = tensor.detach().to("cpu").contiguous().clone()
  _save_safetensors_atomic(component_dir, _NONPERSISTENT_ATTRIBUTES_FILENAME, state)
  return {
    "weights": _NONPERSISTENT_ATTRIBUTES_FILENAME,
    "entries": entries,
    "complex": complex_tensors,
  }


def _prepare_component(
  *,
  name: str,
  cls: type,
  component_dir: Path,
  config: QuantizeConfig,
  allow_non_persistent_buffers: Sequence[str] | None = None,
) -> dict[str, Any]:
  from ...utils import declare_repeated_blocks

  config_path = component_dir / "config.json"
  if not config_path.is_file():
    raise FileNotFoundError(f"Component config not found: {config_path}")
  component_config = _load_component_config(cls, config_path)
  config_snapshot = copy.deepcopy(component_config)
  base = is_magi2_base_class(cls)
  if base:
    config_snapshot = dict(config_snapshot)
    config_snapshot["packed_experts"] = True
  component_config_digest = canonical_digest(json.loads(json.dumps(dict(config_snapshot))))
  shell = _build_component_shell(cls, config_snapshot)
  if not isinstance(shell, torch.nn.Module):
    raise TypeError(f"Component {name!r} shell is not an nn.Module.")
  if not (hasattr(shell, "save_config")
          or hasattr(getattr(shell, "config", None), "save_pretrained")):
    raise TypeError(f"Component {name!r} ({cls.__name__}) does not expose a serializable config.")
  if not base:
    shell = shell.to(dtype=torch.bfloat16)
  declare_repeated_blocks(shell)
  non_persistent, tensor_attribute_paths = meta_non_persistent_state_candidates(shell)
  allowed_non_persistent, allowed_tensor_attributes = resolve_non_persistent_state_allowlist(
    non_persistent, tensor_attribute_paths, allow_non_persistent_buffers)
  nonpersistent_buffers: dict[str, torch.Tensor] = {}
  tensor_attributes: dict[str, tuple[str, Any]] = {}
  if allowed_non_persistent or allowed_tensor_attributes:
    nonpersistent_buffers, tensor_attributes = _materialize_constructor_state(
      cls, config_snapshot, allowed_non_persistent, allowed_tensor_attributes)
  if allowed_non_persistent:
    logger.warning(f"[STREAM] Saving constructor-only non-persistent buffer(s) "
                   f"{list(allowed_non_persistent)[:8]} for --allow-non-persistent-buffers; "
                   "values must be deterministic pure functions of the component config in "
                   "__init__ (not derived from checkpoint weights or random state).")
  if allowed_tensor_attributes:
    logger.warning(f"[STREAM] Saving constructor-only tensor attribute(s) "
                   f"{list(allowed_tensor_attributes)[:8]} for --allow-non-persistent-buffers; "
                   "values must be deterministic pure functions of the component config in "
                   "__init__ (not derived from checkpoint weights or random state).")
  source_index = SourceWeightIndex.load(component_dir)
  return {
    "name": name,
    "cls": cls,
    "class_ref": _class_ref(cls),
    "config": config_snapshot,
    "component_config_digest": component_config_digest,
    "shell": shell,
    "source_index": source_index,
    "source_digest": source_index.digest(),
    "nonpersistent_buffers": nonpersistent_buffers,
    "tensor_attributes": tensor_attributes,
  }


def _aggregate_conversion_reports(
  rank_stats: list[dict[str, Any]],
  component_names: Sequence[str],
) -> dict[str, Any]:
  """Aggregate rank-local conversion reports without hiding replication or mixed precision."""

  components = {}
  for name in component_names:
    reports = [stats[name] for stats in rank_stats]
    source_bytes = reports[0]["source_bytes"]
    if any(report["source_bytes"] != source_bytes for report in reports):
      raise RuntimeError(f"Streaming source byte totals differ across ranks for {name!r}.")
    quantized = sum(report["quantized_weight_params"] for report in reports)
    bf16 = sum(report["bf16_weight_params"] for report in reports)
    fp32 = sum(report["fp32_weight_params"] for report in reports)
    total_weights = quantized + bf16 + fp32
    replicated_full = reports[0]["replicated_source_full_bytes"]
    replicated_local = sum(report["replicated_source_bytes"] for report in reports)
    svdq_payload = sum(report["svdq_quantized_payload_bytes"] for report in reports)
    svdq_source = sum(report["svdq_source_weight_bytes"] for report in reports)
    components[name] = {
      "source_bytes":
      source_bytes,
      "rank_local_source_bytes":
      sum(report["rank_local_source_bytes"] for report in reports),
      "target_bytes":
      sum(report["target_bytes"] for report in reports),
      "source_read_amplification":
      (sum(report["rank_local_source_bytes"]
           for report in reports) / source_bytes if source_bytes else 1.0),
      "replicated_tensor_multiplier":
      (replicated_local / replicated_full if replicated_full else 1.0),
      "max_local_source_tensor_bytes":
      max(report["max_local_source_tensor_bytes"] for report in reports),
      "max_local_source_job_bytes":
      max(report["max_local_source_job_bytes"] for report in reports),
      "max_local_target_tensor_bytes":
      max(report["max_local_target_tensor_bytes"] for report in reports),
      "quantized_weight_params":
      quantized,
      "bf16_weight_params":
      bf16,
      "fp32_weight_params":
      fp32,
      "actual_quantized_weight_ratio":
      quantized / total_weights if total_weights else 0.0,
      "actual_bf16_weight_ratio":
      bf16 / total_weights if total_weights else 0.0,
      "actual_fp32_weight_ratio":
      fp32 / total_weights if total_weights else 0.0,
      "svdq_quantized_payload_bytes":
      svdq_payload,
      "svdq_source_weight_bytes":
      svdq_source,
      "svdq_payload_byte_ratio": (svdq_payload / svdq_source if svdq_source else 0.0),
      "colwise_weight_span_source_bytes":
      sum(report["colwise_weight_span_source_bytes"] for report in reports),
      "resume_invocations":
      sum(report["resume_invocations"] for report in reports),
      "recomputed_partial_jobs":
      sum(report["recomputed_partial_jobs"] for report in reports),
      "peak": {
        "host_rss_bytes":
        max(report["resources"]["cpu_peak_rss_bytes"] for report in reports),
        "host_anonymous_bytes":
        max(report["resources"]["cpu_peak_anonymous_bytes"] for report in reports),
        "host_file_backed_bytes":
        max(report["resources"]["cpu_peak_file_backed_bytes"] for report in reports),
        "cuda_allocated_bytes":
        max(report["resources"]["cuda_peak_allocated_bytes"] for report in reports),
        "cuda_reserved_bytes":
        max(report["resources"]["cuda_peak_reserved_bytes"] for report in reports),
      },
      "timing_aggregation":
      "rank-sum stage wall-time, not pipeline wall-clock",
      "timing": {
        key: sum(report["timing"][key] for report in reports)
        for key in ("source_io_seconds", "output_io_seconds", "resume_verify_io_seconds",
                    "io_seconds", "quantization_seconds", "resume_check_seconds",
                    "colwise_weight_span_seconds")
      },
      "provenance":
      reports[0]["provenance"],
      "source_tree_copied":
      False,
      "per_rank": [{
        "rank": report["rank"],
        "source_bytes": report["rank_local_source_bytes"],
        "output_bytes": report["target_bytes"],
        "file_count": report["file_count"],
        "resumed": report["resumed"],
        "resume_invocations": report["resume_invocations"],
      } for report in reports],
    }
  return {
    "components":
    components,
    "total_output_bytes":
    sum(component["target_bytes"] for component in components.values()),
    "total_output_files":
    sum(item["file_count"] for component in components.values() for item in component["per_rank"]),
    "source_tree_copied":
    False,
  }


def _top_manifest(
  *,
  save_dir: Path,
  source_model: str,
  model_index: Mapping[str, Any],
  component_names: list[str],
  rank_stats: list[dict[str, Any]],
  tp_size: int,
  text_encoder_entry: tuple[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
  components: dict[str, Any] = {}
  streaming_components: dict[str, Any] = {}
  for name in component_names:
    first = rank_stats[0][name]
    components[name] = {
      "manifest": f"{first['component_dir_rel']}/{_COMPONENT_MANIFEST}",
      "config": f"{first['component_dir_rel']}/config.json",
      "class": first["class"],
      "serialization": first["serialization"],
      "tp_sharded": bool(tp_size > 1),
    }
    rank_dirs = []
    digests = {}
    for index, stats in enumerate(rank_stats):
      entry = stats[name]
      rank_dirs.append(entry["component_dir_rel"])
      digests[str(index)] = entry["output_digest"]
    streaming_components[name] = {
      "tp_size": tp_size,
      "rank_dirs": rank_dirs,
      "digest": canonical_digest(digests),
      "rank_digests": digests,
    }
  if text_encoder_entry is not None:
    te_name, te_entry = text_encoder_entry
    components[te_name] = dict(te_entry)
  local_components = [
    name for name, entry in model_index.items()
    if not name.startswith("_") and isinstance(entry, (list, tuple)) and (save_dir / name).is_dir()
  ]
  return {
    "format": "cache_dit_quantized_pipeline",
    "version": 1,
    "pipeline_class": _resolve_pipeline_class_ref(model_index),
    "source_model": source_model,
    "components": components,
    "local_components": local_components,
    "tp_size": tp_size if tp_size > 1 else 1,
    "streaming": {
      "format_version": STREAMING_FORMAT_VERSION,
      "components": streaming_components,
    },
  }


def run_streaming_conversion(
  args: Any,
  *,
  exact_targets: Mapping[str, Mapping[str, str]] | None = None,
  config: QuantizeConfig | None = None,
  dist: Any = None,
  rank: int | None = None,
  device: torch.device | str | None = None,
  planner_allowlist: Any = None,
) -> dict[str, Any]:
  """Run the in-place bounded-memory streaming conversion described by ``args``.

  ``dist``/``rank``/``device`` are supplied by :func:`cache_dit.quantization.converter.entrypoint`
  after its existing distributed initialization; this function never initializes or destroys the
  process group itself.

  :param args: Parsed ``cache_dit.convert`` arguments with streaming flags.
  :param exact_targets: Optional per-component in-memory exact target mappings.
  :param config: Optional pre-built quantization config (tests/API).
  :param dist: Initialized ``torch.distributed`` module, or ``None`` for single-rank runs.
  :param rank: TP rank from the entrypoint initialization.
  :param device: CUDA device from the entrypoint initialization.
  :param planner_allowlist: Optional injected TP planner allowlist (tests only).
  :returns: Conversion summary including per-rank stats and resource peaks.
  """

  from ..converter import _expand_path

  if not getattr(args, "streaming", False):
    raise ValueError("run_streaming_conversion requires --streaming.")
  if config is None:
    from ...cli.quantize import build_quantize_config

    config = build_quantize_config(args)
  _validate_streaming_config(config)
  config = copy.deepcopy(config)
  _torch_dtype, shard_size_bytes = _validate_streaming_runtime(args)
  allow_non_persistent_buffers = normalize_non_persistent_buffer_names(
    getattr(args, "allow_non_persistent_buffers", None))

  source = _expand_path(args.model_path)
  if not os.path.isdir(source):
    raise ValueError("Streaming conversion requires a local MODEL_DIR directory.")
  save_dir = Path(_expand_path(args.save_dir)).resolve()
  source_root = Path(source).resolve()
  if source_root != save_dir:
    raise ValueError("Streaming conversion currently converts in place; pass --save-dir equal to "
                     "MODEL_DIR.")
  if (save_dir / "modular_model_index.json").is_file():
    raise ValueError("Streaming conversion does not support ModularPipeline checkpoints.")
  model_index_path = save_dir / "model_index.json"
  model_index = read_json_strict(model_index_path, "model index")

  tp_size = int(getattr(args, "tp_size", 1) or 1)
  if tp_size < 1:
    raise ValueError(f"--parallel-config tp must be >= 1, got {tp_size}.")
  world_size_env = int(os.environ.get("WORLD_SIZE", "1") or "1")
  resolved_device = torch.device(device if device is not None else args.device)
  if tp_size > 1:
    if dist is None:
      raise ValueError(f"--parallel-config tp={tp_size} requires the entrypoint distributed "
                       "initialization; launch one process per TP rank and run "
                       "cache_dit.convert without calling run_streaming_conversion directly.")
    world_size = int(dist.get_world_size())
    if world_size != tp_size or world_size_env != tp_size:
      raise ValueError(f"--parallel-config tp={tp_size} expects {tp_size} process(es), but "
                       f"world_size={world_size} and WORLD_SIZE={world_size_env}; launch one "
                       "process per TP rank.")
    resolved_rank = int(rank if rank is not None else dist.get_rank())
    if not 0 <= resolved_rank < tp_size:
      raise ValueError(f"Streaming TP rank {resolved_rank} is outside [0, {tp_size}).")
  else:
    if dist is not None:
      raise ValueError("Streaming distributed conversion requires --parallel-config tp>1; "
                       "got tp=1 with an initialized process group.")
    if world_size_env != 1:
      raise ValueError(f"--streaming with tp=1 expects one process, but WORLD_SIZE="
                       f"{world_size_env}; drop --parallel-config or launch a single process.")
    world_size = 1
    resolved_rank = 0 if rank is None else int(rank)
    if resolved_rank != 0:
      raise ValueError(f"Single-rank streaming conversion requires rank=0, got {resolved_rank}.")
  rank = resolved_rank
  device = resolved_device
  if device.type != "cuda":
    raise ValueError(f"Streaming conversion requires a CUDA device, got {device}.")
  if torch.cuda.is_available():
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 12:
      raise RuntimeError(f"Streaming conversion kernels require sm120, got sm"
                         f"{capability[0]}{capability[1]}.")
  text_encoder: dict[str, Any] | None = None
  quantize_fields = getattr(args, "quantize_fields", None) or {}
  text_type = quantize_fields.get("text_encoder")
  if text_type is not None:
    if tp_size > 1:
      raise ValueError("Streaming text-encoder quantization supports a single-rank conversion "
                       "only; drop --parallel-config or the text encoder.")
    te_config = text_encoder_quantize_config(args, text_type)
    supported, reason = streaming_text_encoder_supported(te_config)
    if not supported:
      raise ValueError(f"--streaming text-encoder quantization rejected {text_type!r}: {reason}")
    te_name = resolve_primary_text_encoder_name(model_index)
    if te_name is None:
      raise ValueError("Text-encoder quantization was requested, but no primary text encoder "
                       "exists.")
    raw = model_index[te_name]
    te_source_dir = save_dir / te_name
    if not te_source_dir.is_dir():
      raise FileNotFoundError(f"Text-encoder component directory not found: {te_source_dir}")
    text_encoder = {
      "name": te_name,
      "cls": _resolve_component_class(raw[0], raw[1]),
      "config": te_config,
      "source_dir": te_source_dir,
      "component_dir": component_checkpoint_dir(save_dir, te_name, 1, 0),
    }
  resume = bool(getattr(args, "resume", False))
  # Streaming writes one checkpoint per TP rank, so a multi-rank conversion is always the native
  # topology; `tp_size == 1` is topology-free regardless of whether `--parallel-config tp=1` was
  # given. A sidecar has to declare the same topology the conversion will produce.
  streaming_tp_path = "native" if tp_size > 1 else "none"
  streaming_tp_group_ranks = list(range(tp_size)) if tp_size > 1 else [0]
  svdq_sidecar_provider: Any = None
  sidecar_digest: str | None = None
  if config.is_svdq() and config.is_svdq_ptq():
    svdq_sidecar_provider, sidecar_digest = _open_streaming_svdq_sidecar_synced(
      dist,
      world_size,
      "sidecar-preflight",
      config=config,
      model_index=model_index,
      device=device,
      tp_path=streaming_tp_path,
      tp_size=tp_size,
      tp_group_ranks=streaming_tp_group_ranks,
      tp_rank=rank,
    )
  exact_plans = None
  exact_plan_path = getattr(args, "auto_precision_plan", None)
  if exact_plan_path is not None:
    if config.is_svdq():
      raise ValueError("Streaming SVDQ conversion cannot be combined with --auto-precision-plan; "
                       "auto precision plans replay native FP8/NVFP4 layers only.")
    if exact_targets is not None:
      raise ValueError("exact_targets and --auto-precision-plan cannot be combined.")
    from .exact_plan import load_streaming_exact_plan

    exact_plan = load_streaming_exact_plan(exact_plan_path)
    components = _transformer_components(model_index)
    if len(components) != 1:
      raise ValueError("A standalone AP exact plan requires exactly one transformer component; "
                       f"found {[name for name, _cls in components]}.")
    name, cls = components[0]
    expected_class = f"{cls.__module__}:{cls.__qualname__}"
    if exact_plan["model"]["class"] != expected_class:
      raise ValueError(f"AP exact plan targets {exact_plan['model']['class']!r}, not "
                       f"{expected_class!r}.")
    exact_plans = {name: exact_plan}

  # Phase A: resolve classes/configs/source indexes and meta shells locally, then synchronize.
  # Keep the locally built component infos outside the exchanged payload.
  phase_a_infos: dict[str, dict[str, Any]] = {}

  def _phase_a() -> dict[str, Any]:
    components = _transformer_components(model_index)
    if exact_targets is not None:
      _validate_exact_target_components(exact_targets, [name for name, _cls in components])
    summary = []
    for name, cls in components:
      component_dir = save_dir / name
      if not component_dir.is_dir():
        raise FileNotFoundError(f"Transformer component directory not found: {component_dir}")
      info = _prepare_component(name=name,
                                cls=cls,
                                component_dir=component_dir,
                                config=config,
                                allow_non_persistent_buffers=allow_non_persistent_buffers)
      phase_a_infos[name] = info
      summary.append({
        "name":
        name,
        "class":
        info["class_ref"],
        "source_digest":
        info["source_digest"],
        "component_config_digest":
        info["component_config_digest"],
        "auto_precision_digest":
        (canonical_digest(exact_plans[name]) if exact_plans is not None else None),
      })
    return {"components": summary, "shard_size_bytes": shard_size_bytes}

  _, gathered_a = _sync_phase(dist, world_size, "preflight", _phase_a)
  first_a = gathered_a[0]["value"]
  for index, item in enumerate(gathered_a):
    value = item["value"]
    if value["components"] != first_a["components"] or (value["shard_size_bytes"]
                                                        != first_a["shard_size_bytes"]):
      raise RuntimeError(f"Streaming conversion preflight digests differ between rank0 and "
                         f"rank{index}.")
  component_names = list(phase_a_infos)
  expected_names = [entry["name"] for entry in first_a["components"]]
  if component_names != expected_names:
    raise RuntimeError(f"Streaming conversion component order differs across ranks: "
                       f"{component_names} vs {expected_names}.")

  # Phase B: record TP plans on meta shells.
  planned_shells: dict[str, tuple[torch.nn.Module, dict | None]] = {}

  def _phase_b() -> dict[str, Any]:
    plans = {}
    for name, info in phase_a_infos.items():
      if is_magi2_base_shell(info["shell"]):
        from ...models.pipelines.magi2.parallel import Magi2ParallelGroup

        shell = info["shell"]
        shell.shard_for_tp(Magi2ParallelGroup(None, tp_size, rank, replicated_sequence=True))
        plan = None
      elif tp_size > 1:
        shell, plan = plan_tensor_parallel(info["shell"],
                                           tp_size,
                                           planner_allowlist=planner_allowlist)
      else:
        shell, plan = info["shell"], None
      planned_shells[name] = (shell, plan)
      plans[name] = canonical_digest(plan)
    return {"plans": plans}

  _, gathered_b = _sync_phase(dist, world_size, "tp-plan", _phase_b)
  first_b = gathered_b[0]["value"]
  for index, item in enumerate(gathered_b):
    if item["value"]["plans"] != first_b["plans"]:
      raise RuntimeError(f"Streaming conversion TP plans differ between rank0 and rank{index}.")

  # Phase C: build bindings and verify rank-invariant digests plus per-rank local geometry.
  bindings: dict[str, ComponentBinding] = {}

  def _phase_c() -> dict[str, Any]:
    summary = {}
    for name, info in phase_a_infos.items():
      shell, plan = planned_shells[name]
      component_targets = exact_targets[name] if exact_targets is not None else None
      component_plan = exact_plans[name] if exact_plans is not None else None
      if is_magi2_base_shell(shell):
        if component_plan is not None:
          raise ValueError("AP exact plans do not support MAGI grouped Linear or packed experts; "
                           "the fixed base NVFP4 format must remain unchanged.")
        binding = build_magi2_binding(
          component=name,
          shell=shell,
          config=config,
          source_index=info["source_index"],
          tp_size=tp_size,
          tp_rank=rank,
          component_config_digest=info["component_config_digest"],
          exact_targets=component_targets,
        )
      else:
        binding = build_binding(
          component=name,
          shell=shell,
          config=config,
          source_index=info["source_index"],
          tp_plan=plan,
          tp_size=tp_size,
          tp_rank=rank if tp_size > 1 else 0,
          exact_targets=component_targets,
          exact_plan=component_plan,
          torch_dtype=torch.bfloat16,
          component_config_digest=info["component_config_digest"],
          allow_non_persistent_buffers=allow_non_persistent_buffers,
        )
      peak = binding.max_source_read_bytes()
      budget = (MAGI2_STREAMING_MAX_SOURCE_READ_BYTES
                if isinstance(binding, Magi2ComponentBinding) else STREAMING_MAX_SOURCE_READ_BYTES)
      if peak > budget:
        raise ValueError(f"Streaming conversion source read budget exceeded for component "
                         f"{name!r}: one job reads {peak} bytes, budget is {budget} bytes "
                         f"({budget / 2 ** 30:.1f} GiB); non-Linear copy tensors are subject to "
                         "the same budget.")
      bindings[name] = binding
      summary[name] = {
        "digests": binding.structural_digests(),
        "geometry": binding.geometry_summary(),
      }
    return {"components": summary, "shard_size_bytes": shard_size_bytes}

  _, gathered_c = _sync_phase(dist, world_size, "binding", _phase_c)
  first_c = gathered_c[0]["value"]
  for name in component_names:
    reference = first_c["components"][name]["digests"]
    for index, item in enumerate(gathered_c):
      value = item["value"]
      if value["components"][name]["digests"] != reference:
        raise RuntimeError(f"Streaming conversion binding digests for component {name!r} differ "
                           f"between rank0 and rank{index}: "
                           f"{reference} vs {value['components'][name]['digests']}.")
    for index, item in enumerate(gathered_c):
      if item["value"]["shard_size_bytes"] != first_c["shard_size_bytes"]:
        raise RuntimeError("Streaming conversion shard size differs across TP ranks.")
      actual_geometry = item["value"]["components"][name]["geometry"]
      expected_geometry = bindings[name].expected_geometry(index)
      if actual_geometry != expected_geometry:
        raise RuntimeError(f"Streaming conversion local geometry mismatch for component {name!r} "
                           f"rank{index}: expected {expected_geometry}, got {actual_geometry}.")

  # The sidecar preflight needs the binding's target layers, so it runs once Phase C has resolved
  # them and before Phase E0 or Phase D touch any artifact.
  if svdq_sidecar_provider is not None:
    sidecar_digest = _preflight_streaming_svdq_sidecar_layers_synced(
      dist,
      world_size,
      "sidecar-layer-preflight",
      svdq_sidecar_provider,
      config,
      bindings,
      component_names,
      device=device,
      tp_path=streaming_tp_path,
      tp_size=tp_size,
      tp_group_ranks=streaming_tp_group_ranks,
      tp_rank=rank,
    )

  # Phase E0: pre-reduce the colwise SVDQ weight spans so the conversion phase stays
  # collective-free. It runs for every rank on every component and never consults the per-rank
  # journal of completed keys, so the collective sequence is identical on every rank.
  colwise_tp_group = dist.group.WORLD if dist is not None and world_size > 1 else None
  colwise_spans: dict[tuple[str, str], torch.Tensor] = {}
  colwise_spans_digests: dict[str, str] = {}
  colwise_span_stats: dict[str, dict[str, Any]] = {}

  def _phase_e0() -> dict[str, Any]:
    summary = {}
    spans, digests, stats = _reduce_svdq_colwise_spans(
      bindings=bindings,
      component_names=component_names,
      source_indexes={name: phase_a_infos[name]["source_index"]
                      for name in component_names},
      device=device,
      colwise_tp_group=colwise_tp_group,
      dist=dist,
    )
    colwise_spans.update(spans)
    colwise_spans_digests.update(digests)
    component_tp = tp_size if tp_size > 1 else 1
    component_rank = rank if tp_size > 1 else 0
    for name in component_names:
      component_dir = component_checkpoint_dir(save_dir, name, component_tp, component_rank)
      _phase_e0_colwise_check(component_dir, digests[name], resume=resume)
      colwise_span_stats[name] = {
        "source_bytes": stats[name]["source_bytes"],
        "seconds": stats[name]["seconds"],
      }
      summary[name] = {
        "colwise_spans_sha256": digests[name],
        "colwise_span_layer_count": stats[name]["layer_count"],
        "colwise_weight_span_source_bytes": stats[name]["source_bytes"],
      }
    return {"components": summary}

  if config.is_svdq():
    _, gathered_e0 = _sync_phase(dist, world_size, "svdq-weight-span", _phase_e0)
    first_e0 = gathered_e0[0]["value"]
    for index, item in enumerate(gathered_e0):
      value = item["value"]
      for name in component_names:
        if (value["components"][name]["colwise_spans_sha256"]
            != first_e0["components"][name]["colwise_spans_sha256"]):
          raise RuntimeError(
            f"Streaming conversion colwise smooth span digest for component {name!r} differs "
            f"between rank0 and rank{index}: "
            f"{first_e0['components'][name]['colwise_spans_sha256']} vs "
            f"{value['components'][name]['colwise_spans_sha256']}.")

  # Phase D: validate journals/artifacts for resume and check disk budgets before any writes.
  top_manifest_exists = (save_dir / _PIPELINE_MANIFEST).exists()
  component_dirs: dict[str, Path] = {}
  resume_states: dict[str, dict[str, Any]] = {}

  def _nearest_existing_path(path: Path) -> Path:
    current = path
    while not current.exists() and current.parent != current:
      current = current.parent
    return current

  def _phase_d() -> dict[str, Any]:
    summary = {}
    required_total = 0
    for name in component_names:
      binding = bindings[name]
      component_tp = tp_size if tp_size > 1 else 1
      component_rank = rank if tp_size > 1 else 0
      component_dir = component_checkpoint_dir(save_dir, name, component_tp, component_rank)
      component_dirs[name] = component_dir
      if component_dir.exists() and not component_dir.is_dir():
        raise FileExistsError(f"Streaming component checkpoint path is not a directory: "
                              f"{component_dir}.")
      artifacts_exist = component_dir.is_dir() and any(component_dir.iterdir())
      expected_keys = set(binding.target_specs)
      storage_specs = _storage_target_specs(binding.target_specs)
      adopted_files = 0
      if resume:
        journal = StreamingJournal.load(component_dir) if component_dir.is_dir() else None
        if journal is None:
          if artifacts_exist:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: journal "
                             "not found.")
          if top_manifest_exists:
            raise ValueError(f"Cannot resume: {save_dir / _PIPELINE_MANIFEST} exists but the "
                             f"streaming journal for {name!r} rank{component_rank} is missing.")
          state = {
            "journal": None,
            "existing_keys": set(),
            "completed": False,
            "existing_output_bytes": 0,
            "adopted_files": 0,
          }
        else:
          journal.validate_resume(
            component_dir,
            component=name,
            tp_size=component_tp,
            tp_rank=component_rank,
            shard_size_bytes=shard_size_bytes,
            digests=binding.digests(),
            target_specs=storage_specs,
            expected_sidecar_digest=sidecar_digest,
            expected_colwise_spans_digest=colwise_spans_digests.get(name),
          )
          journal.validate_incomplete_resume_artifacts(component_dir)
          adopted = journal.adopt_unrecorded_shards(
            component_dir,
            expected_specs=storage_specs,
            shard_size_bytes=shard_size_bytes,
          )
          adopted_files = len(adopted)
          existing_keys = journal.existing_keys()
          extra = existing_keys - expected_keys
          if extra:
            raise ValueError(f"Cannot resume streaming checkpoint at {component_dir}: recorded "
                             f"keys do not match the binding: {sorted(extra)[:8]}")
          if top_manifest_exists and not journal.completed:
            raise ValueError(f"Cannot resume: {save_dir / _PIPELINE_MANIFEST} exists but the "
                             f"streaming journal for {name!r} rank{component_rank} is "
                             "incomplete.")
          if journal.completed and existing_keys != expected_keys:
            raise ValueError(f"Cannot resume completed streaming checkpoint at {component_dir}: "
                             f"missing={sorted(expected_keys - existing_keys)[:8]}")
          state = {
            "journal": journal,
            "existing_keys": existing_keys,
            "completed": journal.completed,
            "existing_output_bytes": journal.output_bytes,
            "adopted_files": adopted_files,
          }
      else:
        if top_manifest_exists:
          raise ValueError(f"{save_dir} has already been converted to a quantized checkpoint.")
        if artifacts_exist:
          raise FileExistsError(f"Quantization artifacts already exist: {component_dir}; pass "
                                "--resume to continue or remove them.")
        state = {
          "journal": None,
          "existing_keys": set(),
          "completed": False,
          "existing_output_bytes": 0,
          "adopted_files": 0,
        }
      resume_states[name] = state
      requirement = binding.disk_requirement(shard_size_bytes)["required_bytes"]
      required_total += max(requirement - int(state["existing_output_bytes"]), 0)
      summary[name] = {
        "completed": state["completed"],
        "existing_keys": len(state["existing_keys"]),
        "adopted_files": adopted_files,
      }
    if text_encoder is not None and rank == 0:
      expected = text_encoder_expected_identity(
        component=text_encoder["name"],
        class_ref=_class_ref(text_encoder["cls"]),
        config=text_encoder["config"],
      )
      te_state = text_encoder_resume_action(text_encoder["component_dir"],
                                            expected=expected,
                                            resume=resume)
      required_total += text_encoder_disk_requirement(text_encoder["source_dir"],
                                                      te_state["action"])
    free_bytes = int(shutil.disk_usage(_nearest_existing_path(save_dir)).free)
    return {
      "components": summary,
      "required_bytes": required_total,
      "available_bytes": free_bytes,
    }

  monitor = ResourceMonitor(device)
  resume_check_started = time.monotonic()
  _, gathered_d = _sync_phase(dist, world_size, "resume-check", _phase_d)
  resume_check_seconds = time.monotonic() - resume_check_started
  required_total = sum(int(item["value"]["required_bytes"]) for item in gathered_d)
  free_bytes = min(int(item["value"]["available_bytes"]) for item in gathered_d)
  if free_bytes < required_total:
    raise OSError(
      errno.ENOSPC, f"Streaming conversion across {world_size} rank(s) requires "
      f"{required_total} bytes ({required_total / 2 ** 30:.2f} GiB) free under {save_dir}, "
      f"but the conservative rank-visible minimum is only {free_bytes} bytes "
      f"({free_bytes / 2 ** 30:.2f} GiB).")

  # Phase E: actual bounded conversion (no collectives inside; errors sync at the end).
  conversion_result: dict[str, Any] = {}
  svdq_context = (SvdqJobContext(config=config,
                                 weight_spans=colwise_spans,
                                 spans=svdq_sidecar_provider,
                                 colwise_tp_group=colwise_tp_group) if config.is_svdq() else None)

  def _phase_e() -> dict[str, Any]:
    component_stats = {}
    for name in component_names:
      info = phase_a_infos[name]
      shell, _plan = planned_shells[name]
      binding = bindings[name]
      component_dir = component_dirs[name]
      component_dir.mkdir(parents=True, exist_ok=True)
      component_tp = tp_size if tp_size > 1 else 1
      component_rank = rank if tp_size > 1 else 0
      span_stats = colwise_span_stats.get(name, {})
      stats = _convert_one_component(
        component=name,
        component_dir=component_dir,
        shell=shell,
        class_ref=info["class_ref"],
        component_config=info["config"],
        config=config,
        binding=binding,
        source_index=info["source_index"],
        state=resume_states[name],
        device=device,
        shard_size_bytes=shard_size_bytes,
        journal_tp_size=component_tp,
        journal_tp_rank=component_rank,
        resume=resume,
        monitor=monitor,
        rank=rank,
        resume_check_seconds=resume_check_seconds,
        svdq_context=svdq_context,
        colwise_spans_sha256=colwise_spans_digests.get(name),
        sidecar_sha256=sidecar_digest,
        colwise_weight_span_source_bytes=int(span_stats.get("source_bytes", 0)),
        colwise_weight_span_seconds=float(span_stats.get("seconds", 0.0)),
        nonpersistent_buffers=info.get("nonpersistent_buffers") or None,
        tensor_attributes=info.get("tensor_attributes") or None,
      )
      stats["class"] = info["class_ref"]
      stats["serialization"] = getattr(binding, "serialization", _serialization_kind(config))
      stats["component_dir_rel"] = _component_dir_rel(save_dir, component_dir)
      component_stats[name] = stats
    te_stats = None
    if text_encoder is not None and rank == 0:
      te_stats = convert_text_encoder_component(
        component=text_encoder["name"],
        source_dir=text_encoder["source_dir"],
        component_dir=text_encoder["component_dir"],
        cls=text_encoder["cls"],
        config=text_encoder["config"],
        device=device,
        resume=resume,
      )
    conversion_result["components"] = component_stats
    return {"components": component_stats, "text_encoder": te_stats}

  _, gathered_e = _sync_phase(dist, world_size, "conversion", _phase_e)
  rank_stats = [item["value"]["components"] for item in gathered_e]
  text_encoder_stats: dict[str, Any] | None = None
  if text_encoder is not None:
    for item in gathered_e:
      candidate = item["value"].get("text_encoder")
      if candidate is not None:
        text_encoder_stats = candidate
        break
  resource_report = _aggregate_conversion_reports(rank_stats, component_names)

  # Phase F: publish the top-level manifest after all ranks complete.
  if dist is not None:
    dist.barrier()
  publish_error = None
  top_manifest = None
  if rank == 0:
    try:
      text_encoder_entry = None
      if text_encoder is not None and text_encoder_stats is not None:
        text_encoder_entry = (
          text_encoder["name"],
          text_encoder_manifest_entry(
            save_dir=save_dir,
            component_dir=text_encoder["component_dir"],
            class_ref=text_encoder_stats["class"],
            serialization=text_encoder_stats["serialization"],
          ),
        )
      top_manifest = _top_manifest(
        save_dir=save_dir,
        source_model=source_root.as_posix(),
        model_index=model_index,
        component_names=component_names,
        rank_stats=rank_stats,
        tp_size=tp_size,
        text_encoder_entry=text_encoder_entry,
      )
      report_payload = dict(resource_report)
      if text_encoder_stats is not None:
        report_payload["text_encoder"] = text_encoder_report(text_encoder_stats)
      write_json_atomic(save_dir / "streaming_report.json", report_payload)
      top_manifest["streaming_report"] = "streaming_report.json"
      write_json_atomic(save_dir / _PIPELINE_MANIFEST, top_manifest)
    except Exception as exc:
      publish_error = f"{type(exc).__name__}: {exc}"
  if dist is not None:
    publish_payload = {"ok": publish_error is None, "error": publish_error or ""}
    gathered_f = _exchange(dist, world_size, publish_payload)
    errors = [
      f"rank{index}: {item.get('error', 'unknown error')}" for index, item in enumerate(gathered_f)
      if not item.get("ok")
    ]
    if errors:
      raise RuntimeError("Streaming conversion publish failed on " + "; ".join(errors))
    dist.barrier()
  elif publish_error is not None:
    raise RuntimeError(f"Streaming conversion publish failed on rank0: {publish_error}")

  summary = {
    "manifest": str(save_dir / _PIPELINE_MANIFEST),
    "source_model": source_root.as_posix(),
    "tp_size": tp_size,
    "tp_rank": rank,
    "components": conversion_result["components"],
    "resource_report": resource_report,
    "top_manifest": top_manifest if top_manifest is not None else None,
  }
  if text_encoder is not None:
    summary["text_encoder"] = text_encoder_stats
  if rank == 0:
    logger.info("Streaming conversion complete: %s", summary["manifest"])
  return summary
