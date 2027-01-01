"""Source-to-target binding for generic native Linear streaming conversion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import torch
from safetensors import safe_open
from torch.utils._python_dispatch import TorchDispatchMode

from ...distributed.tensor_parallel.layers import TensorParallelLinear
from ...logger import init_logger
from ..config import QuantizeConfig
from ..native_select import (
  NATIVE_QUANT_TYPES,
  native_layer_support,
  select_native_targets,
  select_svdq_targets,
)
from ..shard import iter_quantizable_linears
from .exact_plan import resolve_streaming_exact_plan
from .geometry import (
  column_slice_ranges,
  layer_packed_blocks,
  local_bias_len,
  local_linear_shape,
  normalize_shard_mode,
  row_slice_range,
)
from .journal import (
  canonical_digest,
  read_json_strict,
  safetensors_dtype_to_torch_name,
  tensor_nbytes,
  validate_relative_artifact_name,
)
from .support import resolve_non_persistent_state_allowlist
from .support import streaming_dtype_error
from .svdq import (
  build_svdq_layer_entry,
  svdq_entry_structural_view,
  svdq_target_key,
)

logger = init_logger(__name__)

# Allowlist keyed by the resolved planner class identity (``module:qualname``), never by
# registry name prefix, so aliases of a rejected class cannot slip through. The production
# default contains only planners with source-verified pure geometry; tests inject additional
# planner classes through the ``planner_allowlist`` parameter. Adding a default entry requires
# a committed test.
STREAMING_TP_PLANNER_ALLOWLIST: dict[str, str] = {
  "cache_dit.distributed.transformers.glm_image:GlmImageTensorParallelismPlanner":
  ("pure geometry: shard_div_attr(attn1.heads) + parallelize_module on transformer_blocks "
   "only (no weight/config rewrites); verified by "
   "test_streaming_convert.py::test_glm_image_real_component_streaming"),
}


class _ParameterMutationGuard(TorchDispatchMode):
  """Reject in-place writes to original parameters/buffers while a TP planner runs on meta."""

  def __init__(self, tracked_storages: Mapping[int, Any]) -> None:
    super().__init__()
    # Values hold strong references to the ``UntypedStorage`` wrappers: meta storages are
    # identified by their allocation address (``_cdata``), which the allocator otherwise reuses.
    self._tracked_storages = dict(tracked_storages)

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    kwargs = kwargs or {}
    schema = getattr(func, "_schema", None)
    if schema is not None and schema.is_mutable:
      tracked = False

      def _scan(value: Any) -> None:
        nonlocal tracked
        if isinstance(value, torch.Tensor):
          storage = value.untyped_storage()
          if getattr(storage, "_cdata", None) in self._tracked_storages:
            tracked = True
        elif isinstance(value, (tuple, list)):
          for item in value:
            _scan(item)

      _scan(args)
      _scan(list(kwargs.values()))
      if tracked:
        raise RuntimeError(
          f"TP planner attempted an in-place write ({func}) to an original parameter or "
          "buffer; streaming conversion only allows pure-geometry planners.")
    return func(*args, **kwargs)


def _storage_signature(tensor: torch.Tensor) -> tuple[tuple[str, int], Any]:
  """Return a stable storage identity plus a strong reference preventing address reuse."""

  storage = tensor.untyped_storage()
  pointer = int(storage.data_ptr())
  if tensor.is_meta or pointer == 0:
    return ("meta", int(storage._cdata)), storage
  return ("ptr", pointer), storage


def _tracked_parameter_storages(module: torch.nn.Module) -> dict[int, Any]:
  tracked: dict[int, Any] = {}
  for tensor in list(module.parameters()) + list(module.buffers()):
    _signature, storage = _storage_signature(tensor)
    tracked[int(storage._cdata)] = storage
  return tracked


def _snapshot_plan_inputs(module: torch.nn.Module) -> dict[str, dict[str, Any]]:
  snapshot: dict[str, dict[str, Any]] = {}
  for name, tensor in list(module.named_parameters()) + list(module.named_buffers()):
    identity, storage = _storage_signature(tensor)
    snapshot[name] = {
      "tensor":
      tensor,
      "storage":
      storage,
      "signature": (identity, tuple(int(dim) for dim in tensor.shape),
                    tuple(int(step) for step in tensor.stride())),
    }
  return snapshot


def _verify_plan_preserved(
  original_classes: Mapping[str, str],
  snapshot: Mapping[str, Mapping[str, Any]],
  planned: torch.nn.Module,
  plan: Mapping[str, Any],
) -> None:
  """Fail closed when a planner mutates or replaces tensors beyond pure geometry."""

  sharded_paths = [
    path for path, layer in (plan.get("layers") or {}).items()
    if normalize_shard_mode(layer.get("mode")) != "replicate"
  ]
  for path in sharded_paths:
    if original_classes.get(path) != "Linear":
      raise ValueError(f"TP plan records a sharded layer at {path!r}, but the transformer "
                       f"shell holds {original_classes.get(path)!r}; streaming conversion "
                       "supports plain nn.Linear sharded layers only.")
    try:
      module = planned.get_submodule(path) if path else planned
    except AttributeError as exc:
      raise ValueError(f"TP plan records missing module {path!r}.") from exc
    if not isinstance(module, TensorParallelLinear) or not isinstance(module.linear,
                                                                      torch.nn.Linear):
      raise ValueError(f"TP plan records a sharded layer at {path!r}, but the planned shell "
                       f"holds {type(module).__name__}; streaming conversion supports plain "
                       "nn.Linear layers only.")

  # Any in-place replacement of an original tensor (including ``tensor.data = ...`` which
  # TorchDispatchMode cannot see) changes the storage/shape/stride of the original object.
  for name, entry in snapshot.items():
    tensor = entry["tensor"]
    identity, storage = _storage_signature(tensor)
    current = (identity, tuple(int(dim) for dim in tensor.shape),
               tuple(int(step) for step in tensor.stride()))
    if current != entry["signature"]:
      raise ValueError(f"TP planner mutated original parameter/buffer {name!r} "
                       f"(storage/shape/stride changed during planning); streaming conversion "
                       "only allows pure-geometry planners.")
    del storage

  # Every original tensor outside the declared sharded layers must survive planning with the
  # same storage identity, shape and stride. Wrapper moves (e.g. RowParallelLinear bias) keep
  # the storage identity, so comparing storage signatures avoids name-based false positives.
  # Counters (not sets) prevent alias collapsing when two original tensors share one storage.
  from collections import Counter

  planned_signatures: Counter[tuple[Any, tuple[int, ...], tuple[int, ...]]] = Counter()
  for tensor in list(planned.parameters()) + list(planned.buffers()):
    identity, _storage = _storage_signature(tensor)
    planned_signatures[(identity, tuple(int(dim) for dim in tensor.shape),
                        tuple(int(step) for step in tensor.stride()))] += 1
  sharded_set = set(sharded_paths)
  for name, entry in snapshot.items():
    layer_path = name.rpartition(".")[0]
    if layer_path in sharded_set:
      continue
    signature = entry["signature"]
    if planned_signatures[signature] <= 0:
      raise ValueError(f"TP planner replaced or dropped original parameter/buffer {name!r} "
                       "outside the declared sharded layers; streaming conversion only allows "
                       "pure-geometry planners.")
    planned_signatures[signature] -= 1


def _validate_plan_classes(
  original_classes: Mapping[str, str],
  planned: torch.nn.Module,
  plan: Mapping[str, Any],
) -> None:
  """Compare recorded plan classes with the pre-planning shell classes."""

  recorded = plan.get("classes")
  if not isinstance(recorded, Mapping) or not recorded:
    raise ValueError("TP plan is missing recorded module classes.")
  for name, original in original_classes.items():
    if name not in recorded:
      continue
    expected = recorded[name]
    if expected == original:
      continue
    try:
      planned_module = planned.get_submodule(name) if name else planned
    except AttributeError:
      planned_module = None
    if expected == "Linear" and isinstance(planned_module, TensorParallelLinear):
      continue
    raise ValueError(f"TP plan recorded class {expected!r} at {name!r}, but the pre-planning "
                     f"shell held {original!r}; streaming conversion cannot replay planners that "
                     "replace modules.")


def _check_plan_supported(plan: Mapping[str, Any]) -> None:
  if plan.get("fused_projections"):
    raise ValueError("Streaming generic native Linear conversion does not support fused "
                     "projections; un-fuse the projection or use the existing converter.")
  sequence_layout = plan.get("sequence_layout")
  if sequence_layout not in (None, "replicated"):
    raise ValueError(f"Streaming conversion does not support sequence_layout="
                     f"{sequence_layout!r}.")
  for path, raw_layer in (plan.get("layers") or {}).items():
    if not isinstance(raw_layer, Mapping):
      raise ValueError(f"Invalid TP plan layer entry at {path!r}.")
    mode = raw_layer.get("mode")
    if mode is None or str(mode).lower() not in ("col", "colwise", "row", "rowwise", "replicate"):
      raise ValueError(f"Streaming conversion does not support TP shard mode {mode!r} at "
                       f"{path!r}.")
    if "source_out_features" in raw_layer:
      raise ValueError("Streaming conversion does not support source_out_features in TP plan "
                       f"layer {path!r}; fused source geometry cannot be bound to one source "
                       "Linear weight.")
    layer_packed_blocks(raw_layer)


@dataclass(frozen=True)
class SourceTensor:
  """Metadata of one tensor in the source float checkpoint."""

  key: str
  file: str
  shape: tuple[int, ...]
  dtype: str


class LinearEntry(NamedTuple):
  """One quantizable linear found in the planned component shell."""

  local_name: str
  full_name: str
  child: torch.nn.Module
  inner: torch.nn.Linear
  candidate_names: tuple[str, ...]


class SourceWeightIndex:
  """Metadata-only index over one component's source safetensors files."""

  def __init__(
    self,
    component_dir: Path,
    tensors: dict[str, SourceTensor],
    files: tuple[str, ...],
    file_stats: dict[str, tuple[int, int]],
    index_name: str | None,
  ) -> None:
    self.component_dir = component_dir
    self.tensors = tensors
    self.files = files
    self._file_stats = file_stats
    self.index_name = index_name

  @classmethod
  def load(cls, component_dir: str | Path) -> "SourceWeightIndex":
    """Read source safetensors metadata without materializing any tensor.

    :param component_dir: Component directory containing float weights.
    :returns: The loaded metadata index.
    """

    root = Path(component_dir)
    if not root.is_dir():
      raise FileNotFoundError(f"Source component directory not found: {root}")
    index_files = sorted(path for path in root.glob("*.safetensors.index.json") if path.is_file())
    if len(index_files) > 1:
      raise ValueError(f"Multiple safetensors index files found in {root}: "
                       f"{[path.name for path in index_files]}.")
    weight_map: dict[str, str] | None = None
    index_name: str | None = None
    if index_files:
      index_path = index_files[0]
      index_name = index_path.name
      payload = read_json_strict(index_path, "source weight index")
      raw_map = payload.get("weight_map")
      if not isinstance(raw_map, Mapping) or not raw_map:
        raise ValueError(f"Source weight index {index_path} has no weight_map.")
      weight_map = {}
      for key, filename in raw_map.items():
        if not isinstance(key, str) or not key:
          raise ValueError(f"Invalid tensor key {key!r} in source weight index {index_path}.")
        if not isinstance(filename, str) or not filename:
          raise ValueError(f"Invalid file entry for {key!r} in source weight index {index_path}.")
        weight_map[key] = validate_relative_artifact_name(filename, "source weight index")
      file_names = sorted(set(weight_map.values()))
    else:
      file_names = sorted(path.name for path in root.glob("*.safetensors")
                          if path.is_file() and not path.name.startswith("."))
      if not file_names:
        raise ValueError(f"No source safetensors weights found in {root}.")
    tensors: dict[str, SourceTensor] = {}
    file_stats: dict[str, tuple[int, int]] = {}
    for name in file_names:
      path = root / name
      if not path.is_file():
        raise FileNotFoundError(f"Source weight file referenced by the index is missing: {path}")
      stat = path.stat()
      file_stats[name] = (int(stat.st_size), int(stat.st_mtime_ns))
      try:
        handle = safe_open(str(path), framework="pt", device="cpu")
      except Exception as exc:
        raise ValueError(f"Source weight file {path} cannot be opened: {exc}") from exc
      with handle:
        for key in handle.keys():
          if key in tensors:
            raise ValueError(f"Source tensor {key!r} appears in multiple weight files "
                             f"({tensors[key].file!r} and {name!r}).")
          try:
            tensor_slice = handle.get_slice(key)
            shape = tuple(int(dim) for dim in tensor_slice.get_shape())
            dtype = safetensors_dtype_to_torch_name(tensor_slice.get_dtype())
          except Exception as exc:
            raise ValueError(f"Source tensor {key!r} in {path} has unreadable metadata: "
                             f"{exc}") from exc
          tensors[key] = SourceTensor(key=key, file=name, shape=shape, dtype=dtype)
    if weight_map is not None:
      indexed_keys = set(weight_map)
      actual_keys = set(tensors)
      if indexed_keys != actual_keys:
        raise ValueError(f"Source weight index {index_files[0]} key set mismatches the files: "
                         f"missing={sorted(indexed_keys - actual_keys)[:8]}, "
                         f"unexpected={sorted(actual_keys - indexed_keys)[:8]}")
      for key, filename in weight_map.items():
        if tensors[key].file != filename:
          raise ValueError(f"Source weight index maps {key!r} to {filename!r}, but the tensor "
                           f"lives in {tensors[key].file!r}.")
    return cls(root, tensors, tuple(file_names), file_stats, index_name)

  def digest(self) -> str:
    """:returns: Source fingerprint used for provenance and resume validation."""

    return canonical_digest({
      "files": [{
        "name": name,
        "size": self._file_stats[name][0],
        "mtime_ns": self._file_stats[name][1],
      } for name in self.files],
      "tensors": [{
        "key": item.key,
        "file": item.file,
        "shape": list(item.shape),
        "dtype": item.dtype,
      } for item in sorted(self.tensors.values(), key=lambda entry: entry.key)],
      "index":
      self.index_name,
    })

  def file_order(self) -> dict[str, int]:
    """:returns: Stable source file order mapping."""

    return {name: index for index, name in enumerate(self.files)}


@dataclass(frozen=True)
class SourceSlice:
  """One rectangular source tensor slice read through ``safe_open.get_slice``."""

  file: str
  row_range: tuple[int, int] | None = None
  col_range: tuple[int, int] | None = None

  def as_tuple(self) -> tuple[str, tuple[int, int] | None, tuple[int, int] | None]:
    """:returns: Tuple form used in journal/job digests."""

    return (self.file, self.row_range, self.col_range)


@dataclass(frozen=True)
class BindingRecord:
  """Unified source-to-target mapping record.

  ``(source_key, [(file, row_range, col_range), ...], target_key, target_dtype, target_shape,
  transform)``.
  """

  source_key: str
  slices: tuple[SourceSlice, ...]
  target_key: str
  target_dtype: str
  target_shape: tuple[int, ...]
  transform: str

  def as_tuple(self) -> tuple[Any, ...]:
    """:returns: Tuple form ``(source_key, [(file,row,col),...], target_key, dtype, shape,
    transform)``."""

    return (
      self.source_key,
      [item.as_tuple() for item in self.slices],
      self.target_key,
      self.target_dtype,
      self.target_shape,
      self.transform,
    )

  def structural_dict(self) -> dict[str, Any]:
    """:returns: Rank-invariant record description (shapes/ranges excluded)."""

    return {
      "source_key": self.source_key,
      "slice_files": [item.file for item in self.slices],
      "slice_count": len(self.slices),
      "target_key": self.target_key,
      "target_dtype": self.target_dtype,
      "transform": self.transform,
    }

  def local_dict(self) -> dict[str, Any]:
    """:returns: Rank-specific record description including slice ranges."""

    payload = self.structural_dict()
    payload["slices"] = [list(item.as_tuple()) for item in self.slices]
    return payload

  def geometry_entry(self) -> dict[str, Any]:
    """:returns: Local tensor geometry (shape, logical dtype, byte size)."""

    return {
      "shape": list(self.target_shape),
      "dtype": self.target_dtype,
      "bytes": tensor_nbytes(self.target_shape, self.target_dtype),
    }


@dataclass(frozen=True)
class LinearJob:
  """One linear layer converted either by native quantization or by a BF16 copy."""

  path: str
  quant_type: str | None
  shard_mode: str
  raw_tp_mode: str | None
  records: tuple[BindingRecord, ...]
  layer_entry: Mapping[str, str] | None
  storage_dtypes: Mapping[str, str]
  weight_source_key: str
  weight_slices: tuple[SourceSlice, ...]
  bias_source_key: str | None
  bias_slices: tuple[SourceSlice, ...] | None
  has_bias: bool
  local_shape: tuple[int, int]
  full_shape: tuple[int, int]
  plan_layer: Mapping[str, Any] | None
  candidate_names: tuple[str, ...]
  weight_scale_search: str
  svdq_entry: Mapping[str, Any] | None = None

  @property
  def source_keys(self) -> tuple[str, ...]:
    return (self.weight_source_key, ) if self.bias_source_key is None else (self.weight_source_key,
                                                                            self.bias_source_key)

  def structural_dict(self) -> dict[str, Any]:
    payload = {
      "kind": "linear",
      "path": self.path,
      "quant_type": self.quant_type or "bf16",
      "shard_mode": self.shard_mode,
      "raw_tp_mode": self.raw_tp_mode,
      "layer_entry": dict(self.layer_entry) if self.layer_entry is not None else None,
      "storage_dtypes": dict(self.storage_dtypes),
      "weight_source_key": self.weight_source_key,
      "bias_source_key": self.bias_source_key,
      "has_bias": self.has_bias,
      "full_shape": list(self.full_shape),
      "plan_layer": dict(self.plan_layer) if self.plan_layer is not None else None,
      "candidate_names": list(self.candidate_names),
      "weight_scale_search": self.weight_scale_search,
      "records": [record.structural_dict() for record in self.records],
    }
    if self.svdq_entry is not None:
      # SVDQ jobs bind the family, rank, packed stages, smooth strategy and per-buffer layout into
      # the shared jobs digest. Rank-local widths and shapes stay out so the digest remains
      # rank-invariant; the per-rank geometry check and journal metadata cover those.
      payload["svdq_entry"] = svdq_entry_structural_view(self.svdq_entry)
    return payload

  def local_dict(self) -> dict[str, Any]:
    payload = self.structural_dict()
    payload["weight_slices"] = [item.as_tuple() for item in self.weight_slices]
    payload["bias_slices"] = ([item.as_tuple() for item in self.bias_slices]
                              if self.bias_slices is not None else None)
    payload["records"] = [record.local_dict() for record in self.records]
    if self.svdq_entry is not None:
      payload["svdq_entry"] = dict(self.svdq_entry)
    return payload


@dataclass(frozen=True)
class CopyJob:
  """One non-quantized tensor copied (or sliced) into the output checkpoint."""

  record: BindingRecord

  @property
  def source_keys(self) -> tuple[str, ...]:
    return (self.record.source_key, )

  @property
  def primary_source_key(self) -> str:
    return self.record.source_key

  def structural_dict(self) -> dict[str, Any]:
    return {"kind": "copy", "record": self.record.structural_dict()}

  def local_dict(self) -> dict[str, Any]:
    return {"kind": "copy", "record": self.record.local_dict()}


Job = LinearJob | CopyJob


@dataclass(frozen=True)
class ComponentBinding:
  """Complete bounded-memory conversion binding for one transformer component."""

  component: str
  jobs: tuple[Job, ...]
  native_layers: Mapping[str, dict[str, str]]
  storage_dtypes: Mapping[str, str]
  target_specs: Mapping[str, tuple[tuple[int, ...], str]]
  source_digest: str
  config_digest: str
  tp_plan_digest: str
  structural_job_digest: str
  source_read_peak_bytes: int
  tp_plan: Mapping[str, Any] | None
  tp_size: int
  tp_rank: int
  auto_precision: Mapping[str, Any] | None = None
  auto_precision_source_world_size: int | None = None
  allowed_non_persistent_buffers: tuple[str, ...] = ()
  allowed_tensor_attributes: tuple[str, ...] = ()

  def records(self) -> tuple[BindingRecord, ...]:
    """:returns: Flattened unified binding records in job order."""

    collected: list[BindingRecord] = []
    for job in self.jobs:
      if isinstance(job, LinearJob):
        collected.extend(job.records)
      else:
        collected.append(job.record)
    return tuple(collected)

  def digests(self) -> dict[str, str]:
    """:returns: Rank-invariant journal digests (jobs digest excludes local shapes)."""

    return {
      "source": self.source_digest,
      "config": self.config_digest,
      "tp_plan": self.tp_plan_digest,
      "jobs": self.structural_job_digest,
    }

  def structural_digests(self) -> dict[str, str]:
    """:returns: Rank-independent digests that must match across TP ranks."""

    return self.digests()

  def geometry_summary(self) -> dict[str, Any]:
    """:returns: Rank-local geometry of every job and emitted tensor."""

    summary: dict[str, Any] = {}
    for job in self.jobs:
      if isinstance(job, LinearJob):
        summary[f"linear:{job.path}"] = {
          "local_shape": [job.local_shape[0], job.local_shape[1]],
          "records": {
            record.target_key: record.geometry_entry()
            for record in job.records
          },
        }
      else:
        record = job.record
        summary[f"copy:{record.target_key}"] = {
          "local_shape": None,
          "records": {
            record.target_key: record.geometry_entry()
          },
        }
    return summary

  def expected_geometry(self, tp_rank: int) -> dict[str, Any]:
    """Compute the geometry ``tp_rank`` must produce from the recorded structural binding."""

    summary: dict[str, Any] = {}
    for job in self.jobs:
      if isinstance(job, LinearJob):
        full_in, full_out = job.full_shape
        local_in, local_out = local_linear_shape(job.shard_mode,
                                                 job.plan_layer,
                                                 self.tp_size,
                                                 tp_rank,
                                                 full_in=full_in,
                                                 full_out=full_out)
        records: dict[str, Any] = {}
        if job.quant_type is None:
          weight_record = job.records[0]
          weight_shape = (local_out, local_in)
          records[weight_record.target_key] = {
            "shape": list(weight_shape),
            "dtype": weight_record.target_dtype,
            "bytes": tensor_nbytes(weight_shape, weight_record.target_dtype),
          }
          if job.has_bias:
            bias_record = job.records[1]
            local_bias = local_bias_len(job.shard_mode,
                                        job.plan_layer,
                                        self.tp_size,
                                        tp_rank,
                                        full_out=full_out)
            records[bias_record.target_key] = {
              "shape": [local_bias],
              "dtype": bias_record.target_dtype,
              "bytes": tensor_nbytes((local_bias, ), bias_record.target_dtype),
            }
        elif job.svdq_entry is not None:
          # SVDQ families pad and pack their local buffers, so the per-rank target layout is
          # rebuilt from the family layout entry instead of the native FP8/NVFP4 meta modules.
          buffers = build_svdq_layer_entry(
            quant_type=str(job.quant_type),
            svdq_kwargs=job.svdq_entry["resolved_svdq_kwargs"],
            in_features=local_in,
            out_features=local_out,
            bias=job.has_bias,
            torch_dtype=torch.bfloat16,
          )["buffers"]
          for record in job.records:
            slot = record.transform.rsplit(":", 1)[-1]
            spec = buffers[slot]
            shape = tuple(int(dim) for dim in spec["shape"])
            dtype = str(spec["dtype"])
            records[record.target_key] = {
              "shape": list(shape),
              "dtype": dtype,
              "bytes": tensor_nbytes(shape, dtype),
            }
        else:
          module, _entry = _quant_meta_module(job.quant_type, local_in, local_out, job.has_bias,
                                              job.weight_scale_search)
          for record in job.records:
            slot = record.transform.rsplit(":", 1)[-1]
            tensor = getattr(module, slot)
            shape = tuple(int(dim) for dim in tensor.shape)
            dtype = str(tensor.dtype)
            records[record.target_key] = {
              "shape": list(shape),
              "dtype": dtype,
              "bytes": tensor_nbytes(shape, dtype),
            }
        summary[f"linear:{job.path}"] = {
          "local_shape": [local_in, local_out],
          "records": records,
        }
      else:
        record = job.record
        summary[f"copy:{record.target_key}"] = {
          "local_shape": None,
          "records": {
            record.target_key: record.geometry_entry()
          },
        }
    return summary

  def output_bytes(self) -> int:
    """:returns: Total emitted payload bytes for this rank."""

    return sum(tensor_nbytes(record.target_shape, record.target_dtype) for record in self.records())

  def max_target_tensor_bytes(self) -> int:
    """:returns: Largest emitted tensor payload size."""

    sizes = [tensor_nbytes(record.target_shape, record.target_dtype) for record in self.records()]
    return max(sizes, default=0)

  def max_source_read_bytes(self) -> int:
    """:returns: Largest local source read (source dtype bytes) required by one job."""

    if self.source_read_peak_bytes > 0:
      return self.source_read_peak_bytes
    maximum = 0
    for job in self.jobs:
      if isinstance(job, LinearJob):
        local_in, local_out = job.local_shape
        weight_record = job.records[0]
        needed = tensor_nbytes((local_out, local_in), weight_record.target_dtype)
        if job.has_bias:
          bias_record = job.records[1]
          needed += tensor_nbytes(bias_record.target_shape, bias_record.target_dtype)
      else:
        record = job.record
        needed = tensor_nbytes(record.target_shape, record.target_dtype)
      maximum = max(maximum, needed)
    return maximum

  def disk_requirement(self, shard_size_bytes: int) -> dict[str, int]:
    """:returns: Conservative preflight disk requirement estimate."""

    output = self.output_bytes()
    max_tensor = self.max_target_tensor_bytes()
    partial_peak = max(int(shard_size_bytes), max_tensor)
    metadata = 65536 + len(self.target_specs) * 256
    return {
      "output_bytes": output,
      "max_target_tensor_bytes": max_tensor,
      "partial_peak_bytes": partial_peak,
      "metadata_bytes": metadata,
      "required_bytes": output + partial_peak + metadata,
    }


def _planner_class_ref(planner_cls: type) -> str:
  return f"{planner_cls.__module__}:{planner_cls.__qualname__}"


def _planner_allowlist_entries(planner_allowlist: Any) -> dict[str, str]:
  """Normalize an optional planner allowlist injection (class refs or planner classes)."""

  if planner_allowlist is None:
    return dict(STREAMING_TP_PLANNER_ALLOWLIST)
  entries: dict[str, str] = {}
  if isinstance(planner_allowlist, Mapping):
    for key, value in planner_allowlist.items():
      ref = _planner_class_ref(key) if isinstance(key, type) else str(key)
      entries[ref] = str(value)
    return entries
  for item in planner_allowlist:
    ref = _planner_class_ref(item) if isinstance(item, type) else str(item)
    entries[ref] = "injected planner allowlist entry"
  return entries


def _matched_planner_registration(transformer_name: str) -> tuple[str | None, type | None]:
  """Return the first registry key whose prefix matches ``transformer_name``."""

  from ...distributed.transformers.register import TensorParallelismPlannerRegister

  for planner_name, planner_cls in TensorParallelismPlannerRegister._tp_planner_registry.items():
    if transformer_name.startswith(planner_name):
      return planner_name, planner_cls
  return None, None


def _planner_config_digest(module: torch.nn.Module) -> str:
  """Hash the JSON-compatible config surfaces visible to a TP planner."""

  surfaces = {}
  has_mapping = False
  for name in ("config", "_internal_dict"):
    if not hasattr(module, name):
      continue
    value = getattr(module, name)
    if isinstance(value, Mapping):
      has_mapping = True
      value = dict(value)
    surfaces[name] = value
  if not has_mapping:
    raise ValueError("Streaming TP planning requires a mapping config or _internal_dict; "
                     f"cannot fingerprint {type(module).__name__}.")
  try:
    return canonical_digest(surfaces)
  except TypeError as exc:
    raise ValueError("Streaming TP planning requires a JSON-compatible transformer config; "
                     f"cannot fingerprint {type(module).__name__}.") from exc


def plan_tensor_parallel(
  shell: torch.nn.Module,
  tp_size: int,
  *,
  planner_allowlist: Any = None,
) -> tuple[torch.nn.Module, dict]:
  """Record the native ``TPPlan`` of a meta transformer shell.

  Only allowlisted pure-geometry planners run; any in-place write to an original
  parameter/buffer (including ``.data = ...`` assignment) fails closed.

  :param shell: Meta transformer shell (``ModelMixin``) before TP planning.
  :param tp_size: Tensor-parallel degree.
  :param planner_allowlist: Optional override of the planner allowlist; accepts planner
    classes, ``module:qualname`` strings, or a ``{ref: evidence}`` mapping. ``None`` uses
    :data:`STREAMING_TP_PLANNER_ALLOWLIST`.
  :returns: ``(planned_shell, plan_dict)``.
  """

  from ...distributed.config import ParallelismBackend, ParallelismConfig, force_native_tp_runtime
  from ...distributed.tensor_parallel.sharding import defer_tp_device_move
  from ...distributed.transformers.dispatch import _ensure_tp_planners_activated
  from ...distributed.transformers.planners import _activate_tp_planners
  from ...distributed.transformers.register import (
    TensorParallelismPlannerRegister,
    validate_planner_tp_sp,
  )
  from ..presharded import TpPlanCollector

  _ensure_tp_planners_activated()
  # A plugin/test planner registered earlier makes supported_planners() non-zero and would
  # otherwise skip the built-in planner activation. Importing cached modules is idempotent.
  _activate_tp_planners()
  planner_cls = TensorParallelismPlannerRegister.get_planner(shell)
  transformer_ref = f"{type(shell).__module__}:{type(shell).__qualname__}"
  matched_key, registered_cls = _matched_planner_registration(type(shell).__name__)
  planner_ref = _planner_class_ref(planner_cls)
  allowlist = _planner_allowlist_entries(planner_allowlist)
  if registered_cls is not planner_cls or matched_key is None:
    raise ValueError(f"TP planner resolution for transformer {transformer_ref} is inconsistent "
                     f"(matched registration {matched_key!r}, planner {planner_ref}).")
  if planner_ref not in allowlist:
    raise ValueError(f"TP planner {planner_ref} (registration {matched_key!r}, matched for "
                     f"transformer {transformer_ref}) is not in the verified pure-geometry "
                     f"streaming allowlist {sorted(allowlist)}; streaming "
                     "conversion refuses planners that may rewrite weights or config outside "
                     "the recorded TPPlan.")
  parallelism_config = ParallelismConfig(tp_size=tp_size, backend=ParallelismBackend.AUTO)
  validate_planner_tp_sp(planner_cls, parallelism_config)
  planner = planner_cls()
  original_classes = {
    name: ("Linear" if isinstance(module, torch.nn.Linear) else type(module).__name__)
    for name, module in shell.named_modules()
  }
  tracked = _tracked_parameter_storages(shell)
  snapshot = _snapshot_plan_inputs(shell)
  config_digest = _planner_config_digest(shell)
  with _ParameterMutationGuard(tracked), force_native_tp_runtime(), defer_tp_device_move():
    collector = TpPlanCollector(shell)
    with collector:
      planned = planner.apply(transformer=shell, parallelism_config=parallelism_config)
    plan = collector.plan(planned, tp_size)
  if not plan.get("layers") and not plan.get("fused_projections"):
    raise ValueError(f"The TP planner of {type(planned).__name__} recorded no sharded layer, so "
                     "the per-rank checkpoint would not be replayable. Convert without "
                     "--parallel-config and use runtime TP for it.")
  # Check the input shell independently: a planner may return a different object while having
  # already rewritten the original config in place.
  if _planner_config_digest(shell) != config_digest:
    raise ValueError("TP planner rewrote shell.config or shell._internal_dict in place without "
                     "an authoritative TPPlan config record; streaming conversion only allows "
                     "pure-geometry planners and recorded shard_div_attr module updates.")
  if planned is not shell and _planner_config_digest(planned) != config_digest:
    raise ValueError("TP planner returned a new transformer with rewritten shell.config or "
                     "shell._internal_dict without an authoritative TPPlan config record; "
                     "streaming conversion only allows pure-geometry planners and recorded "
                     "shard_div_attr module updates.")
  _check_plan_supported(plan)
  _validate_plan_classes(original_classes, planned, plan)
  _verify_plan_preserved(original_classes, snapshot, planned, plan)
  return planned, plan


def _join_path(path: str, leaf: str) -> str:
  return f"{path}.{leaf}" if path else leaf


def _quant_meta_module(
  quant_type: str,
  local_in: int,
  local_out: int,
  has_bias: bool,
  weight_scale_search: str,
) -> tuple[torch.nn.Module, dict[str, str]]:
  """Build an empty native quantized module to read output shapes/dtypes."""

  from ..fp4.linear import NVFP4Linear, NVFP4WeightOnlyLinear
  from ..fp8.linear import QW8A8Linear, QW8A16Linear

  local_shell = torch.nn.Linear(local_in,
                                local_out,
                                bias=has_bias,
                                device="meta",
                                dtype=torch.bfloat16)
  if quant_type == "float8_weight_only":
    module = QW8A16Linear.from_linear_meta(local_shell, "per_row")
    entry = {"type": "QW8A16Linear"}
  elif quant_type in ("float8_per_row", "float8_per_tensor", "float8_per_block"):
    mode = quant_type.removeprefix("float8_")
    module = QW8A8Linear.from_linear_meta(local_shell, mode)
    entry = {"type": "QW8A8Linear", "mode": mode}
  elif quant_type == "nvfp4":
    module = NVFP4Linear.from_linear_meta(local_shell)
    entry = {"type": "NVFP4Linear", "weight_scale_search": weight_scale_search}
  elif quant_type == "nvfp4_weight_only":
    module = NVFP4WeightOnlyLinear.from_linear_meta(local_shell)
    entry = {"type": "NVFP4WeightOnlyLinear", "weight_scale_search": weight_scale_search}
  else:
    raise ValueError(f"Unsupported streaming native quant_type {quant_type!r}.")
  return module, entry


def _native_buffer_names(module: torch.nn.Module) -> tuple[str, ...]:
  names = []
  for name in ("qweight", "wscales", "wglobal_scales"):
    if getattr(module, name, None) is not None:
      names.append(name)
  return tuple(names)


def _linear_target_mode(
  path: str,
  wrapper: TensorParallelLinear | None,
  plan_layer: Mapping[str, Any] | None,
) -> tuple[str, str | None]:
  if wrapper is not None:
    if plan_layer is None:
      raise ValueError(f"TP wrapper at {path!r} is not recorded in the TP plan.")
    wrapper_mode = normalize_shard_mode(wrapper.shard_spec.mode)
    plan_mode = normalize_shard_mode(plan_layer.get("mode"))
    if wrapper_mode != plan_mode:
      raise ValueError(f"TP wrapper mode {wrapper.shard_spec.mode!r} at {path!r} mismatches the "
                       f"recorded plan mode {plan_layer.get('mode')!r}.")
    return wrapper_mode, str(wrapper.shard_spec.mode)
  if plan_layer is not None:
    plan_mode = normalize_shard_mode(plan_layer.get("mode"))
    if plan_mode != "replicate":
      raise ValueError(f"TP plan marks {path!r} as {plan_layer.get('mode')!r}, but the planned "
                       "shell holds no TensorParallelLinear wrapper.")
    return plan_mode, None
  return "replicate", None


def _resolve_linear_geometry(
  path: str,
  inner: torch.nn.Linear,
  wrapper: TensorParallelLinear | None,
  plan_layer: Mapping[str, Any] | None,
  source_weight: SourceTensor,
  tp_size: int,
  tp_rank: int,
) -> tuple[int, int, int, int]:
  if len(source_weight.shape) != 2:
    raise ValueError(f"Source weight for {path!r} is not 2D: shape={source_weight.shape}.")
  full_out, full_in = int(source_weight.shape[0]), int(source_weight.shape[1])
  if plan_layer is not None:
    plan_full_out = int(plan_layer.get("full_out_features") or 0)
    plan_full_in = int(plan_layer.get("full_in_features") or 0)
    if plan_full_out and plan_full_out != full_out:
      raise ValueError(f"TP plan full_out_features={plan_full_out} for {path!r} mismatches the "
                       f"source weight shape {tuple(source_weight.shape)}.")
    if plan_full_in and plan_full_in != full_in:
      raise ValueError(f"TP plan full_in_features={plan_full_in} for {path!r} mismatches the "
                       f"source weight shape {tuple(source_weight.shape)}.")
  if wrapper is not None:
    spec = wrapper.shard_spec
    if spec.full_out_features and int(spec.full_out_features) != full_out:
      raise ValueError(f"TP wrapper full_out_features={spec.full_out_features} for {path!r} "
                       f"mismatches the source weight shape {tuple(source_weight.shape)}.")
    if spec.full_in_features and int(spec.full_in_features) != full_in:
      raise ValueError(f"TP wrapper full_in_features={spec.full_in_features} for {path!r} "
                       f"mismatches the source weight shape {tuple(source_weight.shape)}.")
  mode, _ = _linear_target_mode(path, wrapper, plan_layer)
  local_in, local_out = local_linear_shape(mode,
                                           plan_layer,
                                           tp_size,
                                           tp_rank,
                                           full_in=full_in,
                                           full_out=full_out)
  if local_in != inner.in_features or local_out != inner.out_features:
    raise ValueError(f"Planned local shell for {path!r} has shape "
                     f"({inner.in_features}, {inner.out_features}), but the recorded TP geometry "
                     f"for rank {tp_rank}/{tp_size} expects ({local_in}, {local_out}).")
  return full_in, full_out, local_in, local_out


def _weight_slices(
  mode: str,
  plan_layer: Mapping[str, Any] | None,
  source: SourceTensor,
  full_out: int,
  full_in: int,
  tp_size: int,
  tp_rank: int,
) -> tuple[tuple[SourceSlice, ...], str]:
  if mode == "replicate":
    return (SourceSlice(source.file), ), "copy"
  if mode == "col":
    ranges = column_slice_ranges(full_out, plan_layer, tp_size, tp_rank)
    slices = tuple(SourceSlice(source.file, row_range=item) for item in ranges)
    return slices, ("concat_rows" if len(slices) > 1 else "slice")
  if mode == "row":
    col_range = row_slice_range(full_in, tp_size, tp_rank)
    return (SourceSlice(source.file, col_range=col_range), ), "slice"
  raise ValueError(f"Unsupported shard mode {mode!r}.")


def _bias_slices(
  mode: str,
  plan_layer: Mapping[str, Any] | None,
  source: SourceTensor,
  full_out: int,
  tp_size: int,
  tp_rank: int,
) -> tuple[tuple[SourceSlice, ...], str]:
  if mode == "col":
    ranges = column_slice_ranges(full_out, plan_layer, tp_size, tp_rank)
    slices = tuple(SourceSlice(source.file, row_range=item) for item in ranges)
    return slices, ("concat_rows" if len(slices) > 1 else "slice")
  if mode in ("row", "replicate"):
    return (SourceSlice(source.file), ), "copy"
  raise ValueError(f"Unsupported shard mode {mode!r}.")


def _validate_exact_targets(
  config: QuantizeConfig,
  linears: Mapping[str, Any],
  exact_targets: Mapping[str, str],
) -> dict[str, str]:
  if not isinstance(exact_targets, Mapping):
    raise TypeError("exact_targets must be a mapping of full layer name to quant type or 'bf16'.")
  if config.precision_plan is not None:
    raise ValueError("exact_targets and precision_plan cannot be combined.")
  if config.filter_fn is not None:
    raise ValueError("exact_targets and filter_fn cannot be combined.")
  excluded = list(config.exclude_layers or [])
  normalized: dict[str, str] = {}
  for raw_name, raw_type in exact_targets.items():
    if not isinstance(raw_name, str) or not raw_name:
      raise ValueError(f"exact_targets keys must be non-empty layer names, got {raw_name!r}.")
    if not isinstance(raw_type, str) or not raw_type.strip():
      raise ValueError(f"exact_targets[{raw_name!r}] must be a quant type or 'bf16'.")
    value = raw_type.strip().lower()
    if value != "bf16" and value not in NATIVE_QUANT_TYPES:
      raise ValueError(f"exact_targets[{raw_name!r}] has unsupported target {raw_type!r}.")
    normalized[raw_name] = value
  missing = sorted(set(linears) - set(normalized))
  if missing:
    raise ValueError(f"exact target mapping is incomplete; missing linear layer(s): {missing[:8]}")
  extra = sorted(set(normalized) - set(linears))
  if extra:
    raise ValueError(f"exact target mapping references unknown or non-linear layer(s): "
                     f"{extra[:8]}")
  for name, value in normalized.items():
    entry = linears[name]
    if value == "bf16":
      continue
    if any(pattern in candidate for pattern in excluded for candidate in entry.candidate_names):
      raise ValueError(f"exact target mapping quantizes {name!r}, but exclude_layers excludes it; "
                       "keep the layer 'bf16' or remove the exclude pattern.")
    reason, _mode, _weight_only = native_layer_support(entry.child, entry.inner, value)
    if reason is not None:
      raise ValueError(f"exact target mapping quantizes {name!r} to {value!r}, but the layer is "
                       f"unsupported: {reason}")
  return normalized


_FLOAT_SOURCE_DTYPES = frozenset({
  "torch.float16",
  "torch.bfloat16",
  "torch.float32",
  "torch.float64",
})


def _copy_target_dtype(source_dtype: str) -> str:
  """Mirror the converter's ``torch_dtype=bfloat16`` cast for floating source tensors."""

  return str(torch.bfloat16) if source_dtype in _FLOAT_SOURCE_DTYPES else source_dtype


def _config_digest(
  config: QuantizeConfig,
  class_ref: str,
  component: str,
  component_config_digest: str | None = None,
) -> str:
  from ..serialization import _config_snapshot

  payload: dict[str, Any] = {
    "component": component,
    "class": class_ref,
    "quantize_config": _config_snapshot(config),
  }
  if component_config_digest is not None:
    payload["component_config"] = component_config_digest
  return canonical_digest(payload)


def build_binding(
  *,
  component: str,
  shell: torch.nn.Module,
  config: QuantizeConfig,
  source_index: SourceWeightIndex,
  tp_plan: Mapping[str, Any] | None = None,
  tp_size: int = 1,
  tp_rank: int = 0,
  exact_targets: Mapping[str, str] | None = None,
  exact_plan: Mapping[str, Any] | None = None,
  torch_dtype: torch.dtype = torch.bfloat16,
  component_config_digest: str | None = None,
  allow_non_persistent_buffers: Sequence[str] | None = None,
) -> ComponentBinding:
  """Bind source float weights to target streaming outputs for one component.

  The meta shell is cast to ``torch_dtype`` before layer selection because config-built meta
  shells default to float32, which the native FP8/FP4 selection would skip.

  :param component: Pipeline component name.
  :param shell: Meta component shell after TP planning.
  :param config: Validated quantization config.
  :param source_index: Metadata index of the source float weights.
  :param tp_plan: Recorded TP plan when ``tp_size > 1``.
  :param tp_size: Tensor-parallel degree.
  :param tp_rank: Tensor-parallel rank.
  :param exact_targets: Optional in-memory exact ``full_name -> quant_type|'bf16'`` mapping.
  :param exact_plan: Optional AP-4/AP-5 exact plan for ordinary ``nn.Linear`` replay.
  :param torch_dtype: Required runtime dtype of the bundled shell (native FP8/FP4 needs bf16).
  :param component_config_digest: Optional digest of the pre-planning component config snapshot.
  :param allow_non_persistent_buffers: Exact non-persistent buffer and tensor attribute names the
    caller explicitly allows; every other non-persistent buffer or tensor attribute still fails
    closed. Names must be deterministic pure functions of the component config computed in
    ``__init__``, never values derived from loaded checkpoint weights or random state.
  :returns: The validated component binding.
  """

  from ...utils import declare_repeated_blocks
  from ..precision_plan import needs_unified_router
  from ..serialization import _class_ref

  if tp_size < 1:
    raise ValueError(f"tp_size must be >= 1, got {tp_size}.")
  if not 0 <= tp_rank < tp_size:
    raise ValueError(f"tp_rank {tp_rank} is outside [0, {tp_size}).")
  if torch_dtype != torch.bfloat16:
    raise ValueError(streaming_dtype_error(torch_dtype))
  plan: Mapping[str, Any] | None = None
  plan_layers: dict[str, Mapping[str, Any]] = {}
  if tp_size > 1:
    if tp_plan is None:
      raise ValueError("Streaming TP conversion requires a recorded tp_plan.")
    if int(tp_plan.get("tp_size", 1) or 1) != tp_size:
      raise ValueError(f"tp_plan records tp={tp_plan.get('tp_size')} but tp_size={tp_size}.")
    _check_plan_supported(tp_plan)
    plan = tp_plan
    plan_layers = dict(tp_plan.get("layers") or {})
  elif tp_plan is not None and int(tp_plan.get("tp_size", 1) or 1) > 1:
    raise ValueError("A tp_plan for tp_size > 1 was provided to a single-rank streaming binding.")
  if config.backend is None or getattr(config.backend, "name", str(config.backend)) != "CACHE_DIT":
    raise ValueError(f"Streaming conversion requires backend='cache_dit', got "
                     f"{getattr(config.backend, 'name', config.backend)!r}.")
  if config.is_svdq() and (exact_plan is not None or exact_targets is not None):
    raise ValueError("Streaming SVDQ conversion cannot be combined with --auto-precision-plan or "
                     "an exact target mapping; auto precision plans replay native FP8/NVFP4 "
                     "layers only.")

  shell = shell.to(dtype=torch_dtype)
  declare_repeated_blocks(shell)
  seen_linears: set[int] = set()
  entries = [LinearEntry(*entry) for entry in iter_quantizable_linears(shell, "", seen_linears)]
  linears = {entry.full_name: entry for entry in entries}
  for module_name, submodule in shell.named_modules():
    is_wrapper = isinstance(submodule, TensorParallelLinear)
    if is_wrapper and not isinstance(submodule.linear, torch.nn.Linear):
      raise ValueError(f"TensorParallelLinear at {module_name!r} does not wrap nn.Linear; "
                       "streaming conversion supports plain nn.Linear layers only.")
  recorded_auto_precision: dict[str, Any] | None = None
  recorded_source_world_size: int | None = None
  if exact_plan is not None:
    if exact_targets is not None:
      raise ValueError("exact_targets and exact_plan cannot be combined.")
    resolution = resolve_streaming_exact_plan(
      exact_plan,
      shell=shell,
      linears=linears,
      config=config,
      tp_size=tp_size,
    )
    exact_targets = resolution.targets
    recorded_auto_precision = resolution.recorded_plan
    recorded_source_world_size = resolution.source_world_size
  for path in plan_layers:
    raw_layer = plan_layers[path]
    if path:
      try:
        shell.get_submodule(path)
      except AttributeError as exc:
        raise ValueError(f"TP plan records missing module {path!r}.") from exc
    if normalize_shard_mode(raw_layer.get("mode")) != "replicate" and path not in linears:
      raise ValueError(f"Streaming conversion does not support TP-sharded non-Linear layer "
                       f"{path!r}.")

  # Selection is shared with the online native FP8/FP4 backends. Layers skipped by support
  # checks or not selected (exclude/filter/regional scope) remain BF16 copy/bf16 jobs so the
  # emitted ``native_layers`` key set matches online quantization.
  targets: dict[str, str] = {}
  svdq_target_names: set[str] = set()
  if exact_targets is not None:
    normalized = _validate_exact_targets(config, linears, exact_targets)
    if config.regional_quantize:
      from ..native_select import resolve_native_regions

      selected_names = set()
      for prefix, region in resolve_native_regions(shell, config, label="cache-dit streaming"):
        from ..shard import iter_quantizable_linears as _iter_linears

        for _local_name, full_name, _child, _inner, _candidates in _iter_linears(
            region, prefix, set()):
          selected_names.add(full_name)
      outside = sorted(name for name, value in normalized.items()
                       if value != "bf16" and name not in selected_names)
      if outside:
        raise ValueError(f"exact target mapping quantizes layer(s) {outside[:8]} outside the "
                         "regional_quantize repeated blocks; keep them 'bf16' or disable "
                         "regional_quantize.")
    targets = {name: value for name, value in normalized.items() if value != "bf16"}
  elif config.is_svdq():
    svdq_target_names = set(select_svdq_targets(shell, config))
  else:
    resolve_conflicts = needs_unified_router(config)
    selection = select_native_targets(
      shell,
      config,
      allowed_types=NATIVE_QUANT_TYPES,
      label="cache-dit streaming",
      log_tag="STREAM",
      resolve_conflicts=resolve_conflicts,
      skip_unsupported_types=True,
    )
    targets = {target.full_name: target.quant_type for target in selection.targets}
  if not targets and not svdq_target_names:
    raise ValueError("Streaming conversion did not select any quantized linear layer. Check "
                     "exclude_layers, repeated_blocks, and the requested quant_type.")

  from ..serialization import _iter_tensor_attributes

  persistent = set(shell.state_dict())
  non_persistent = sorted(name for name, _ in shell.named_buffers() if name not in persistent)
  tensor_attributes = sorted(path for path, _kind, _value in _iter_tensor_attributes(shell))
  allowed_non_persistent, allowed_tensor_attributes = resolve_non_persistent_state_allowlist(
    non_persistent, tensor_attributes, allow_non_persistent_buffers)
  if allowed_non_persistent or allowed_tensor_attributes:
    logger.warning(f"[STREAM] Allowing non-persistent constructor state via "
                   f"--allow-non-persistent-buffers: buffers="
                   f"{list(allowed_non_persistent)[:8]}, tensor_attributes="
                   f"{list(allowed_tensor_attributes)[:8]}; their constructor values are "
                   "stored separately for loading and must be deterministic pure functions of "
                   "the component config in __init__ (not derived from checkpoint weights).")

  weight_scale_search = "rtn"
  if hasattr(config, "get_fp4_kwargs"):
    weight_scale_search = config.get_fp4_kwargs().get("weight_scale_search", "rtn")

  jobs: list[Job] = []
  native_layers: dict[str, dict[str, str]] = {}
  storage_dtypes: dict[str, str] = {}
  target_specs: dict[str, tuple[tuple[int, ...], str]] = {}
  consumed_source_keys: set[str] = set()
  consumed_shell_keys: set[str] = set()
  src_files = source_index.file_order()
  shell_state = shell.state_dict()
  source_read_peak = 0

  def _record_target(record: BindingRecord) -> None:
    if record.target_key in target_specs:
      raise ValueError(f"Duplicate streaming target tensor {record.target_key!r}.")
    target_specs[record.target_key] = (tuple(record.target_shape), record.target_dtype)

  for path, entry in linears.items():
    child = entry.child
    inner = entry.inner
    candidate_names = entry.candidate_names
    wrapper = child if isinstance(child, TensorParallelLinear) else None
    plan_layer = plan_layers.get(path)
    weight_key = _join_path(path, "weight")
    bias_key = _join_path(path, "bias")
    source_weight = source_index.tensors.get(weight_key)
    if source_weight is None:
      raise ValueError(f"Source checkpoint is missing weight tensor {weight_key!r} required by "
                       f"linear layer {path!r}.")
    full_in, full_out, local_in, local_out = _resolve_linear_geometry(path, inner, wrapper,
                                                                      plan_layer, source_weight,
                                                                      tp_size, tp_rank)
    shard_mode, raw_tp_mode = _linear_target_mode(path, wrapper, plan_layer)
    source_bias = source_index.tensors.get(bias_key)
    shell_has_bias = inner.bias is not None or (wrapper is not None
                                                and getattr(wrapper, "bias", None) is not None)
    if (source_bias is not None) != shell_has_bias:
      raise ValueError(f"Bias presence for {path!r} mismatches the source checkpoint "
                       f"({source_bias is not None} in source vs {shell_has_bias} in the shell).")
    if source_bias is not None and len(source_bias.shape) != 1:
      raise ValueError(f"Source bias for {path!r} is not 1D: shape={source_bias.shape}.")
    if source_bias is not None and int(source_bias.shape[0]) != full_out:
      raise ValueError(f"Source bias for {path!r} has shape {source_bias.shape}, expected "
                       f"({full_out},).")

    weight_slices, weight_transform = _weight_slices(shard_mode, plan_layer, source_weight,
                                                     full_out, full_in, tp_size, tp_rank)
    bias_slices: tuple[SourceSlice, ...] | None = None
    bias_transform: str | None = None
    if source_bias is not None:
      bias_slices, bias_transform = _bias_slices(shard_mode, plan_layer, source_bias, full_out,
                                                 tp_size, tp_rank)

    consumed_source_keys.add(weight_key)
    if bias_key in source_index.tensors:
      consumed_source_keys.add(bias_key)
    owned_shell_keys = {_join_path(path, "weight"), _join_path(path, "bias")}
    if wrapper is not None:
      owned_shell_keys.update({
        _join_path(path, "linear.weight"),
        _join_path(path, "linear.bias"),
        _join_path(path, "bias"),
      })
    for shell_key in owned_shell_keys:
      if shell_key in shell_state:
        consumed_shell_keys.add(shell_key)
    quant_type = targets.get(path)
    if quant_type is None and path not in svdq_target_names:
      weight_target = (_join_path(path, "linear.weight") if wrapper is not None else _join_path(
        path, "weight"))
      if wrapper is not None and shard_mode == "row":
        bias_target = _join_path(path, "bias")
      elif wrapper is not None:
        bias_target = _join_path(path, "linear.bias")
      else:
        bias_target = _join_path(path, "bias")
      weight_dtype = _copy_target_dtype(source_weight.dtype)
      records = [
        BindingRecord(
          source_key=weight_key,
          slices=weight_slices,
          target_key=weight_target,
          target_dtype=weight_dtype,
          target_shape=(local_out, local_in),
          transform=weight_transform,
        )
      ]
      if source_bias is not None:
        assert bias_slices is not None and bias_transform is not None
        local_bias = local_bias_len(shard_mode, plan_layer, tp_size, tp_rank, full_out=full_out)
        records.append(
          BindingRecord(
            source_key=bias_key,
            slices=bias_slices,
            target_key=bias_target,
            target_dtype=_copy_target_dtype(source_bias.dtype),
            target_shape=(local_bias, ),
            transform=bias_transform,
          ))
      for record in records:
        _record_target(record)
      needed_read = tensor_nbytes((local_out, local_in), source_weight.dtype)
      if source_bias is not None:
        assert bias_slices is not None
        local_bias = local_bias_len(shard_mode, plan_layer, tp_size, tp_rank, full_out=full_out)
        needed_read += tensor_nbytes((local_bias, ), source_bias.dtype)
      source_read_peak = max(source_read_peak, needed_read)
      jobs.append(
        LinearJob(
          path=path,
          quant_type=None,
          shard_mode=shard_mode,
          raw_tp_mode=raw_tp_mode,
          records=tuple(records),
          layer_entry=None,
          storage_dtypes={},
          weight_source_key=weight_key,
          weight_slices=weight_slices,
          bias_source_key=bias_key if source_bias is not None else None,
          bias_slices=bias_slices,
          has_bias=source_bias is not None,
          local_shape=(local_in, local_out),
          full_shape=(full_in, full_out),
          plan_layer=plan_layer,
          candidate_names=tuple(candidate_names),
          weight_scale_search=weight_scale_search,
        ))
      continue

    if source_weight.dtype not in _FLOAT_SOURCE_DTYPES:
      raise ValueError(f"Streaming native quantization requires a floating-point source weight "
                       f"for {path!r}, got {source_weight.dtype!r}.")
    if source_bias is not None and source_bias.dtype not in _FLOAT_SOURCE_DTYPES:
      raise ValueError(f"Streaming native quantization requires a floating-point source bias "
                       f"for {path!r}, got {source_bias.dtype!r}.")

    if path in svdq_target_names:
      # Every SVDQ buffer of the layer is emitted from one quantization job: the target layout
      # comes from a meta runtime module of the family, and the source bias keeps its logical
      # length while the target bias carries the family's padded width. The shard mode is
      # recorded beside the layout so the loader can tell a replicated layer (no tp_plan entry)
      # from a sharded one whose tp_plan entry went missing.
      svdq_entry = build_svdq_layer_entry(
        quant_type=str(config.quant_type),
        svdq_kwargs=config.get_svdq_kwargs(),
        in_features=local_in,
        out_features=local_out,
        bias=source_bias is not None,
        torch_dtype=torch.bfloat16,
      )
      svdq_entry["shard_mode"] = shard_mode
      buffers = dict(svdq_entry["buffers"])
      if ("bias" in buffers) != (source_bias is not None):
        raise ValueError(f"SVDQ layer {path!r} declares bias={source_bias is not None} but the "
                         f"family layout {'has' if 'bias' in buffers else 'has no'} bias buffer.")
      records = []
      for buffer_name, spec in buffers.items():
        if buffer_name == "bias":
          assert bias_slices is not None
          source_key, slices = bias_key, bias_slices
        else:
          source_key, slices = weight_key, weight_slices
        key = svdq_target_key(path, buffer_name)
        records.append(
          BindingRecord(
            source_key=source_key,
            slices=slices,
            target_key=key,
            target_dtype=str(spec["dtype"]),
            target_shape=tuple(int(dim) for dim in spec["shape"]),
            transform=f"quantize:{config.quant_type}:{buffer_name}",
          ))
        storage_dtypes[key] = str(spec["dtype"])
      for record in records:
        _record_target(record)
      needed_read = tensor_nbytes((local_out, local_in), source_weight.dtype)
      if source_bias is not None:
        assert bias_slices is not None
        local_bias = local_bias_len(shard_mode, plan_layer, tp_size, tp_rank, full_out=full_out)
        needed_read += tensor_nbytes((local_bias, ), source_bias.dtype)
      source_read_peak = max(source_read_peak, needed_read)
      jobs.append(
        LinearJob(
          path=path,
          quant_type=str(config.quant_type),
          shard_mode=shard_mode,
          raw_tp_mode=raw_tp_mode,
          records=tuple(records),
          layer_entry=None,
          storage_dtypes={record.target_key: record.target_dtype
                          for record in records},
          weight_source_key=weight_key,
          weight_slices=weight_slices,
          bias_source_key=bias_key if source_bias is not None else None,
          bias_slices=bias_slices,
          has_bias=source_bias is not None,
          local_shape=(local_in, local_out),
          full_shape=(full_in, full_out),
          plan_layer=plan_layer,
          candidate_names=tuple(candidate_names),
          weight_scale_search=weight_scale_search,
          svdq_entry=svdq_entry,
        ))
      continue

    module, layer_entry = _quant_meta_module(quant_type, local_in, local_out, source_bias
                                             is not None, weight_scale_search)
    layer_entry = dict(layer_entry)
    if wrapper is not None:
      layer_entry["tp_mode"] = raw_tp_mode or str(wrapper.shard_spec.mode)
    records = []
    for buffer_name in _native_buffer_names(module):
      tensor = getattr(module, buffer_name)
      key = _join_path(path, buffer_name)
      record = BindingRecord(
        source_key=weight_key,
        slices=weight_slices,
        target_key=key,
        target_dtype=str(tensor.dtype),
        target_shape=tuple(int(dim) for dim in tensor.shape),
        transform=f"quantize:{quant_type}:{buffer_name}",
      )
      records.append(record)
      storage_dtypes[key] = str(tensor.dtype)
    if source_bias is not None:
      assert bias_slices is not None
      bias_tensor = module.bias
      if bias_tensor is None:
        raise ValueError(f"Quantized layer metadata for {path!r} did not allocate a bias.")
      records.append(
        BindingRecord(
          source_key=bias_key,
          slices=bias_slices,
          target_key=_join_path(path, "bias"),
          target_dtype=str(bias_tensor.dtype),
          target_shape=tuple(int(dim) for dim in bias_tensor.shape),
          transform=f"quantize:{quant_type}:bias",
        ))
    for record in records:
      _record_target(record)
    needed_read = tensor_nbytes((local_out, local_in), source_weight.dtype)
    if source_bias is not None:
      assert bias_slices is not None
      local_bias = local_bias_len(shard_mode, plan_layer, tp_size, tp_rank, full_out=full_out)
      needed_read += tensor_nbytes((local_bias, ), source_bias.dtype)
    source_read_peak = max(source_read_peak, needed_read)
    native_layers[path] = layer_entry
    jobs.append(
      LinearJob(
        path=path,
        quant_type=quant_type,
        shard_mode=shard_mode,
        raw_tp_mode=raw_tp_mode,
        records=tuple(records),
        layer_entry=layer_entry,
        storage_dtypes={
          key: storage_dtypes[key]
          for key in storage_dtypes if key.startswith(f"{path}.")
        },
        weight_source_key=weight_key,
        weight_slices=weight_slices,
        bias_source_key=bias_key if source_bias is not None else None,
        bias_slices=bias_slices,
        has_bias=source_bias is not None,
        local_shape=(local_in, local_out),
        full_shape=(full_in, full_out),
        plan_layer=plan_layer,
        candidate_names=tuple(candidate_names),
        weight_scale_search=weight_scale_search,
      ))

  for key, tensor in shell_state.items():
    if key in consumed_shell_keys:
      continue
    source_tensor = source_index.tensors.get(key)
    if source_tensor is None:
      raise ValueError(f"Source checkpoint is missing tensor {key!r} required by the component "
                       "shell.")
    shell_shape = tuple(int(dim) for dim in tensor.shape)
    if tuple(source_tensor.shape) != shell_shape:
      raise ValueError(f"Source tensor {key!r} has shape {source_tensor.shape}, but the component "
                       f"shell expects {shell_shape}; sharded non-Linear tensors are not "
                       "supported by streaming conversion.")
    record = BindingRecord(
      source_key=key,
      slices=(SourceSlice(source_tensor.file), ),
      target_key=key,
      target_dtype=_copy_target_dtype(source_tensor.dtype),
      target_shape=tuple(source_tensor.shape),
      transform="copy",
    )
    _record_target(record)
    consumed_source_keys.add(key)
    source_read_peak = max(source_read_peak,
                           tensor_nbytes(tuple(source_tensor.shape), source_tensor.dtype))
    jobs.append(CopyJob(record=record))

  unbound_source = sorted(set(source_index.tensors) - consumed_source_keys)
  if unbound_source:
    raise ValueError(f"Source checkpoint has tensors that cannot be bound by streaming "
                     f"conversion: {unbound_source[:8]}")
  missing_targets = sorted(key for key in shell_state
                           if key not in consumed_shell_keys and key not in target_specs)
  if missing_targets:
    raise ValueError(f"Streaming binding does not cover shell tensor(s): {missing_targets[:8]}")

  def _primary_key(job: Job) -> tuple[int, str]:
    if isinstance(job, LinearJob):
      source_key = job.weight_source_key
      source_file = job.weight_slices[0].file
    else:
      source_key = job.record.source_key
      source_file = job.record.slices[0].file
    return (src_files.get(source_file, len(src_files)), source_key)

  jobs.sort(key=_primary_key)
  structural_job_digest = canonical_digest([job.structural_dict() for job in jobs])
  config_digest = _config_digest(config,
                                 _class_ref(type(shell)),
                                 component,
                                 component_config_digest=component_config_digest)
  if recorded_auto_precision is not None:
    config_digest = canonical_digest({
      "base": config_digest,
      "auto_precision": recorded_auto_precision,
    })
  return ComponentBinding(
    component=component,
    jobs=tuple(jobs),
    native_layers=native_layers,
    storage_dtypes=storage_dtypes,
    target_specs=target_specs,
    source_digest=source_index.digest(),
    config_digest=config_digest,
    tp_plan_digest=canonical_digest(plan),
    structural_job_digest=structural_job_digest,
    source_read_peak_bytes=source_read_peak,
    tp_plan=plan,
    tp_size=tp_size,
    tp_rank=tp_rank,
    auto_precision=dict(recorded_auto_precision) if recorded_auto_precision is not None else None,
    auto_precision_source_world_size=recorded_source_world_size,
    allowed_non_persistent_buffers=allowed_non_persistent,
    allowed_tensor_attributes=allowed_tensor_attributes,
  )
