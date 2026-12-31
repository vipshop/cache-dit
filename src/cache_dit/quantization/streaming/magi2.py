"""Formal MAGI-2 TP8 binding and direct loading for packed FlashInfer NVFP4 experts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch

from ...models.pipelines.magi2.formal_binding import (
  build_formal_source_binding,
  expected_formal_source_shapes,
)
from ...models.pipelines.magi2.formal_configuration import Magi2FormalConfig
from ...models.pipelines.magi2.formal_transformer import Magi2FormalTransformer
from ...models.pipelines.magi2.parallel import Magi2ParallelGroup
from .. import magi2_packed as _packed
from ..config import QuantizeConfig
from .binding import BindingRecord, CopyJob, SourceSlice, SourceWeightIndex
from .journal import canonical_digest, tensor_nbytes


@dataclass(frozen=True)
class PackedTarget:
  """One canonical packed output tensor of a formal MoE layer."""

  key: str
  shape: tuple[int, ...]
  dtype: str
  payload_key: str

  def geometry_entry(self) -> dict[str, Any]:
    """:returns: Shape, logical storage dtype and byte size."""

    return {
      "shape": list(self.shape),
      "dtype": self.dtype,
      "bytes": tensor_nbytes(self.shape, self.dtype),
    }

  def structural_dict(self) -> dict[str, Any]:
    """:returns: Rank-invariant output description."""

    return {
      "key": self.key,
      "shape": list(self.shape),
      "dtype": self.dtype,
      "payload_key": self.payload_key,
    }


@dataclass(frozen=True)
class Magi2PackedJob:
  """Four rank-local source banks packed into seven FlashInfer tensors."""

  path: str
  layer_index: int
  entry: Mapping[str, Any]
  sources: tuple[BindingRecord, ...]
  targets: tuple[PackedTarget, ...]

  @property
  def target_keys(self) -> tuple[str, ...]:
    """:returns: Canonical output keys in payload order."""

    return tuple(target.key for target in self.targets)

  def structural_dict(self) -> dict[str, Any]:
    """:returns: Rank-invariant job description for the shared journal digest."""

    return {
      "kind": "magi2_packed",
      "path": self.path,
      "layer_index": self.layer_index,
      "sources": [record.structural_dict() for record in self.sources],
      "targets": [target.structural_dict() for target in self.targets],
    }


Magi2Job = CopyJob | Magi2PackedJob


def is_magi2_formal_class(cls: type) -> bool:
  """:returns: Whether ``cls`` is exactly the supported formal transformer class."""

  return isinstance(cls, type) and issubclass(cls, Magi2FormalTransformer)


def is_magi2_formal_shell(shell: torch.nn.Module) -> bool:
  """:returns: Whether ``shell`` is the supported formal transformer."""

  return isinstance(shell, Magi2FormalTransformer)


def _source_record(record: Any, source_index: SourceWeightIndex) -> BindingRecord:
  source = source_index.tensors.get(record.source_key)
  if source is None:
    raise ValueError(f"Formal source checkpoint is missing tensor {record.source_key!r}.")
  if source.dtype != record.target_dtype:
    raise ValueError(f"Formal source tensor {record.source_key!r} has dtype {source.dtype}, "
                     f"expected {record.target_dtype}; the FP32 whitelist must not be cast.")
  slices = tuple(
    SourceSlice(source.file, row_range=item.row_range, col_range=item.col_range)
    for item in record.slices)
  return BindingRecord(
    source_key=record.source_key,
    slices=slices,
    target_key=record.target_key,
    target_dtype=record.target_dtype,
    target_shape=tuple(record.target_shape),
    transform=record.transform,
  )


def _packed_targets(path: str, entry: Mapping[str, Any]) -> tuple[PackedTarget, ...]:
  packed = entry["packed"]
  specs = {
    "router3": packed["router3"],
    "bias": packed["bias"],
  }
  for index, spec in enumerate(packed["experts"]):
    specs[f"expert_{index}"] = spec
  targets = []
  for payload_key in _packed.MAGI2_PACKED_PAYLOAD_KEYS:
    spec = specs[payload_key]
    shape = tuple(int(dim) for dim in spec["shape"])
    dtype = str(spec["dtype"])
    tensor_nbytes(shape, dtype)
    targets.append(PackedTarget(f"{path}.{payload_key}", shape, dtype, payload_key))
  return tuple(targets)


def _geometry_for_jobs(jobs: tuple[Magi2Job, ...], entries: Mapping[str, Mapping[str, Any]],
                       tp_rank: int) -> dict[str, Any]:
  summary: dict[str, Any] = {}
  for job in jobs:
    if isinstance(job, Magi2PackedJob):
      entry = entries[job.path]
      geometry = entry["geometry"]
      summary[f"packed:{job.path}"] = {
        "local_shape": None,
        "tp_rank": tp_rank,
        "head_start": geometry["head_start"],
        "head_stop": geometry["head_stop"],
        "source_rows": list(entry["source"]["rows"]),
        "records": {
          target.key: target.geometry_entry()
          for target in job.targets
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


@dataclass(frozen=True)
class Magi2ComponentBinding:
  """Complete rank-local binding for a formal packed transformer component."""

  component: str
  config: Magi2FormalConfig
  jobs: tuple[Magi2Job, ...]
  packed_layers: Mapping[str, Mapping[str, Any]]
  target_specs: Mapping[str, tuple[tuple[int, ...], str]]
  source_digest: str
  config_digest: str
  tp_plan_digest: str
  structural_job_digest: str
  source_read_peak_bytes: int
  tp_size: int
  tp_rank: int
  serialization: str = _packed.MAGI2_PACKED_SERIALIZATION
  native_layers: Mapping[str, dict[str, str]] = field(default_factory=dict)
  storage_dtypes: Mapping[str, str] = field(default_factory=dict)
  tp_plan: Mapping[str, Any] | None = None

  def digests(self) -> dict[str, str]:
    """:returns: Source/config/formal-topology/job digests for the streaming journal."""

    return {
      "source": self.source_digest,
      "config": self.config_digest,
      "tp_plan": self.tp_plan_digest,
      "jobs": self.structural_job_digest,
    }

  def structural_digests(self) -> dict[str, str]:
    """:returns: Digests required to match on every TP rank."""

    return self.digests()

  def geometry_summary(self) -> dict[str, Any]:
    """:returns: Rank-local output geometry and packed head range."""

    return _geometry_for_jobs(self.jobs, self.packed_layers, self.tp_rank)

  def expected_geometry(self, tp_rank: int) -> dict[str, Any]:
    """Recompute the expected packed rank fields for cross-rank verification."""

    if not 0 <= tp_rank < self.tp_size:
      raise ValueError(f"tp_rank {tp_rank} is outside [0, {self.tp_size}).")
    entries = {
      path:
      _packed.build_magi2_packed_entry(
        layer_path=path,
        layer_index=int(entry["source"]["layer"]),
        tp_rank=tp_rank,
      )
      for path, entry in self.packed_layers.items()
    }
    return _geometry_for_jobs(self.jobs, entries, tp_rank)

  def max_source_read_bytes(self) -> int:
    """:returns: Largest single rank-local source read, before any packed allocation."""

    return self.source_read_peak_bytes

  def disk_requirement(self, shard_size_bytes: int) -> dict[str, int]:
    """:returns: Conservative output plus one partial-shard disk requirement."""

    output = sum(tensor_nbytes(shape, dtype) for shape, dtype in self.target_specs.values())
    max_tensor = max(
      (tensor_nbytes(shape, dtype) for shape, dtype in self.target_specs.values()),
      default=0,
    )
    partial_peak = max(int(shard_size_bytes), max_tensor)
    metadata = 1048576 + len(self.target_specs) * 256
    return {
      "output_bytes": output,
      "max_target_tensor_bytes": max_tensor,
      "partial_peak_bytes": partial_peak,
      "metadata_bytes": metadata,
      "required_bytes": output + partial_peak + metadata,
    }


def build_magi2_binding(
  *,
  component: str,
  shell: torch.nn.Module,
  config: QuantizeConfig,
  source_index: SourceWeightIndex,
  tp_size: int,
  tp_rank: int,
  component_config_digest: str,
  exact_targets: Mapping[str, str] | None = None,
) -> Magi2ComponentBinding:
  """Build a validated formal TP8 binding without reading source tensor payloads.

  :param component: Pipeline component name.
  :param shell: Packed meta formal transformer shell.
  :param config: Native NVFP4 configuration; generic Linear routing is not used.
  :param source_index: Metadata-only index of the released source checkpoint.
  :param tp_size: Baked tensor-parallel degree; must be 8.
  :param tp_rank: Rank whose local source slices are recorded.
  :param component_config_digest: Digest of the emitted formal component config.
  :param exact_targets: Rejected; packed experts do not use generic Linear target selection.
  :returns: The rank-local formal streaming binding.
  """

  if tp_size != _packed.MAGI2_PACKED_TP_SIZE or not 0 <= tp_rank < tp_size:
    raise ValueError(f"Packed MAGI-2 streaming conversion requires tp=8 and a valid rank, got "
                     f"tp={tp_size}, rank={tp_rank}.")
  if not is_magi2_formal_shell(shell) or not getattr(shell, "packed_experts", False):
    raise ValueError("Formal streaming conversion requires a Magi2FormalTransformer packed shell.")
  if exact_targets is not None:
    raise ValueError("exact_targets cannot select layers inside packed MAGI-2 experts.")
  backend = getattr(config.backend, "name", config.backend)
  if config.quant_type != "nvfp4" or backend != "CACHE_DIT":
    raise ValueError("Formal packed streaming conversion requires backend=cache_dit, nvfp4.")
  formal_config = shell.config
  if not isinstance(formal_config, Magi2FormalConfig):
    raise TypeError("Formal streaming conversion requires Magi2FormalConfig on the shell.")
  records = build_formal_source_binding(formal_config, tp_size, tp_rank, sp_size=1)
  expected_sources = expected_formal_source_shapes(formal_config)
  for key, (shape, dtype) in expected_sources.items():
    source = source_index.tensors.get(key)
    if source is None:
      raise ValueError(f"Formal source checkpoint is missing tensor {key!r}.")
    if tuple(source.shape) != tuple(shape) or source.dtype != str(dtype):
      raise ValueError(f"Formal source tensor {key!r} has {source.shape}/{source.dtype}, "
                       f"expected {shape}/{dtype}.")
  if set(source_index.tensors) != set(expected_sources):
    extra = sorted(set(source_index.tensors) - set(expected_sources))
    raise ValueError(f"Formal source checkpoint has unexpected tensors: {extra[:8]}")

  expert_paths = {f"block.layers.{index}.mlp.moe_mlp": index for index in formal_config.moe.layers}
  grouped: dict[str, list[Any]] = {path: [] for path in expert_paths}
  copies = []
  for record in records:
    if record.transform == "expert_rows":
      path = record.source_key.rsplit(".", 2)[0]
      if record.source_key.endswith("W_gate_up") or record.source_key.endswith("W_down"):
        path = record.source_key.rsplit(".", 1)[0]
      if path not in grouped:
        raise ValueError(f"Unexpected formal expert source record {record.source_key!r}.")
      grouped[path].append(record)
    else:
      copies.append(record)

  jobs: list[Magi2Job] = []
  entries: dict[str, Mapping[str, Any]] = {}
  target_specs: dict[str, tuple[tuple[int, ...], str]] = {}
  source_read_peak = 0
  file_order = source_index.file_order()

  def _record_target(key: str, shape: tuple[int, ...], dtype: str) -> None:
    if key in target_specs:
      raise ValueError(f"Duplicate formal streaming target tensor {key!r}.")
    target_specs[key] = (shape, dtype)

  for record in copies:
    bound = _source_record(record, source_index)
    _record_target(bound.target_key, bound.target_shape, bound.target_dtype)
    source_read_peak = max(source_read_peak, tensor_nbytes(bound.target_shape, bound.target_dtype))
    jobs.append(CopyJob(bound))

  source_suffixes = ("W_gate_up", "W_down", "router.weight", "router.expert_bias")
  for path, layer_index in expert_paths.items():
    layer_records = grouped[path]
    by_suffix = {}
    for record in layer_records:
      for suffix in source_suffixes:
        if record.source_key == f"{path}.{suffix}":
          by_suffix[suffix] = record
    if set(by_suffix) != set(source_suffixes) or len(layer_records) != len(source_suffixes):
      raise ValueError(f"Formal packed layer {path!r} does not have all four expert sources.")
    sources = tuple(_source_record(by_suffix[suffix], source_index) for suffix in source_suffixes)
    packed_read = sum(tensor_nbytes(record.target_shape, record.target_dtype) for record in sources)
    source_read_peak = max(source_read_peak, packed_read)
    entry = _packed.build_magi2_packed_entry(
      layer_path=path,
      layer_index=layer_index,
      tp_size=tp_size,
      tp_rank=tp_rank,
      sp_size=1,
      source={
        "layer": layer_index,
        "rank": tp_rank
      },
    )
    entries[path] = entry
    targets = _packed_targets(path, entry)
    for target in targets:
      _record_target(target.key, target.shape, target.dtype)
    jobs.append(Magi2PackedJob(path, layer_index, entry, sources, targets))

  def _order(job: Magi2Job) -> tuple[int, str]:
    record = job.record if isinstance(job, CopyJob) else job.sources[0]
    return file_order.get(record.slices[0].file, len(file_order)), record.source_key

  jobs.sort(key=_order)
  from ..serialization import _class_ref, _config_snapshot

  config_digest = canonical_digest({
    "component": component,
    "class": _class_ref(type(shell)),
    "quantize_config": _config_snapshot(config),
    "component_config": component_config_digest,
  })
  structural = []
  for job in jobs:
    structural.append(job.structural_dict() if isinstance(job, Magi2PackedJob) else {
      "kind": "copy",
      "record": job.record.structural_dict()
    })
  return Magi2ComponentBinding(
    component=component,
    config=formal_config,
    jobs=tuple(jobs),
    packed_layers=entries,
    target_specs=target_specs,
    source_digest=source_index.digest(),
    config_digest=config_digest,
    tp_plan_digest=canonical_digest({
      "kind": "magi2_formal_model_owned",
      "tp_size": tp_size,
      "sp_size": 1,
    }),
    structural_job_digest=canonical_digest(structural),
    source_read_peak_bytes=source_read_peak,
    tp_size=tp_size,
    tp_rank=tp_rank,
  )


def _validate_loaded_metadata(
  key: str,
  meta: Mapping[str, Any],
  expected_specs: Mapping[str, tuple[tuple[int, ...], str]],
) -> None:
  shape = tuple(int(dim) for dim in meta["shape"])
  dtype = str(meta["dtype"])
  if key not in expected_specs:
    raise ValueError(f"Packed MAGI-2 checkpoint has unexpected tensor {key!r}.")
  expected_shape, expected_dtype = expected_specs[key]
  if shape != expected_shape or dtype != expected_dtype:
    raise ValueError(f"Packed MAGI-2 tensor {key!r} has {shape}/{dtype}, expected "
                     f"{expected_shape}/{expected_dtype}.")


def load_magi2_packed_component(
  module: torch.nn.Module,
  component_dir: Path,
  manifest: Mapping[str, Any],
  device: torch.device,
  tp_rank: int,
  *,
  weights_cls=None,
  allow_unverified: bool = False,
) -> torch.nn.Module:
  """Directly load one rank of a streaming packed formal MAGI-2 component.

  :param module: Parameter-free-expert formal shell built with ``packed_experts=True``.
  :param component_dir: Current rank's streaming component directory.
  :param manifest: Validated component manifest mapping.
  :param device: Target SM120 CUDA device (CPU is available only to explicit fake-class tests).
  :param tp_rank: Current TP8 rank.
  :param weights_cls: Private fake-class injection for targeted CPU tests.
  :param allow_unverified: Private test exemption forwarded to the packed layer loader.
  :returns: The fully materialized rank-local module.
  """

  from safetensors import safe_open

  from .journal import _validate_streaming_spec_metadata
  from .writer import verify_streaming_tensor_sha256

  if not is_magi2_formal_shell(module) or not getattr(module, "packed_experts", False):
    raise ValueError("Packed MAGI-2 loading requires Magi2FormalTransformer(packed_experts=True).")
  if not 0 <= tp_rank < _packed.MAGI2_PACKED_TP_SIZE:
    raise ValueError(f"Packed MAGI-2 tp_rank {tp_rank} is outside [0, 8).")
  device = torch.device(device)
  if device.type == "meta":
    raise ValueError("Packed MAGI-2 direct loading requires a materialized target device.")
  block = manifest.get("magi2_packed")
  if not isinstance(block, Mapping):
    raise ValueError("Packed MAGI-2 component manifest has no magi2_packed block.")
  _packed.validate_magi2_packed_component_block(
    block,
    device=device,
    allow_unverified=allow_unverified,
  )
  entries = block["layers"]
  expected_paths = {f"block.layers.{index}.mlp.moe_mlp" for index in module.config.moe.layers}
  if set(entries) != expected_paths:
    raise ValueError(f"Packed MAGI-2 layer coverage mismatch: missing="
                     f"{sorted(expected_paths - set(entries))[:8]}, unexpected="
                     f"{sorted(set(entries) - expected_paths)[:8]}.")
  packed_specs: dict[str, tuple[tuple[int, ...], str]] = {}
  owners: dict[str, tuple[str, str]] = {}
  for path, entry in entries.items():
    geometry = entry["geometry"]
    if geometry["tp_size"] != 8 or geometry["sp_size"] != 1 or geometry["tp_rank"] != tp_rank:
      raise ValueError(f"Packed MAGI-2 layer {path!r} topology/rank {geometry} does not match "
                       f"requested tp=8, sp=1, rank={tp_rank}.")
    for target in _packed_targets(path, entry):
      packed_specs[target.key] = (target.shape, target.dtype)
      owners[target.key] = (path, target.payload_key)

  formal_records = build_formal_source_binding(module.config, 8, tp_rank, sp_size=1)
  expected_specs = {
    record.target_key: (tuple(record.target_shape), record.target_dtype)
    for record in formal_records if record.transform != "expert_rows"
  }
  expected_specs.update(packed_specs)
  index = _validate_streaming_spec_metadata(manifest, component_dir)
  actual = set(index["tensors"])
  expected = set(expected_specs)
  if actual != expected:
    raise ValueError(f"Packed MAGI-2 streaming key mismatch: missing="
                     f"{sorted(expected - actual)[:8]}, unexpected="
                     f"{sorted(actual - expected)[:8]}.")
  for key, meta in index["tensors"].items():
    _validate_loaded_metadata(key, meta, expected_specs)

  if module.block._is_tp_sharded:
    raise ValueError("Packed MAGI-2 direct loading requires a fresh, unsharded meta shell.")
  module.shard_for_tp(Magi2ParallelGroup(None, 8, tp_rank, replicated_sequence=True))
  target_state = module.state_dict()
  if set(target_state) != set(expected_specs) - set(packed_specs):
    raise ValueError("Packed MAGI-2 sharded shell keys disagree with the formal source binding.")
  for key, target in target_state.items():
    expected_shape, expected_dtype = expected_specs[key]
    if tuple(target.shape) != expected_shape or str(target.dtype) != expected_dtype:
      raise ValueError(f"Packed MAGI-2 sharded shell tensor {key!r} has "
                       f"{tuple(target.shape)}/{target.dtype}, expected "
                       f"{expected_shape}/{expected_dtype}.")

  pending: dict[str, dict[str, torch.Tensor]] = {}
  hashed: set[str] = set()
  for file_entry in index["files"]:
    file_name = file_entry["name"]
    file_path = component_dir / file_name
    with safe_open(str(file_path), framework="pt", device="cpu") as handle:
      for key in file_entry["keys"]:
        tensor = verify_streaming_tensor_sha256(
          handle,
          key,
          index["tensors"][key]["sha256"],
          context=f"Packed MAGI-2 streaming file {file_path} tensor",
        )
        hashed.add(key)
        if key in owners:
          path, payload_key = owners[key]
          payload = pending.setdefault(path, {})
          payload[payload_key] = tensor
          if len(payload) == len(_packed.MAGI2_PACKED_PAYLOAD_KEYS):
            payload = {name: payload[name].to(device) for name in _packed.MAGI2_PACKED_PAYLOAD_KEYS}
            layer = module.get_submodule(path)
            _packed.from_packed(
              layer,
              entries[path],
              payload,
              device=device,
              weights_cls=weights_cls,
              allow_unverified=allow_unverified,
            )
            del pending[path]
            del payload
        else:
          tensor = tensor.to(device)
          parent_name, _, child_name = key.rpartition(".")
          parent = module.get_submodule(parent_name) if parent_name else module
          tensor = tensor.detach()
          if child_name in parent._parameters:
            parent._parameters[child_name] = torch.nn.Parameter(tensor, requires_grad=False)
          elif child_name in parent._buffers:
            parent._buffers[child_name] = tensor
          else:
            raise ValueError(f"Packed MAGI-2 tensor {key!r} has no formal shell destination.")
        del tensor
  if hashed != actual or pending:
    raise ValueError(
      f"Packed MAGI-2 direct load is incomplete: hashed={len(hashed)}/{len(actual)}, "
      f"pending_layers={sorted(pending)[:8]}.")
  for path in entries:
    _packed.assert_packed_ready(module.get_submodule(path))
  from ...models.pipelines.magi2.formal_layers import assert_formal_fp32_whitelist

  assert_formal_fp32_whitelist(module)
  return module.eval()
