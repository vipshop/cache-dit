"""Calibration-span sidecars for SVDQ post-training quantization.

SVDQ PTQ normally derives its per-layer activation spans from calibration forward passes. A
sidecar stores those spans as their own artifact, so quantization can later run with no
calibration data at all: streaming conversion reads each layer's 1-D span (``O(K)`` values) and
reduces one bounded weight slice, without ever materializing a float model or running a forward
pass.

The producer is an explicit pre-step that runs the caller's calibration callback, so its memory
footprint is the floating-point model plus bounded span buffers and is *not* bounded by the
streaming conversion envelope. Consumers only read the manifest and the tiny span vectors; the
artifact never carries weights, so a checkpoint that consumed a sidecar still loads after the
sidecar directory is gone.

Sidecar layout::

  <sidecar_dir>/manifest.json
  <sidecar_dir>/spans_rank0.safetensors
  <sidecar_dir>/spans_rank1.safetensors   # one file per tensor-parallel rank

``manifest.json`` records rank-invariant provenance plus, under ``layers[layer]["ranks"]``, the
per-rank width, dtype and digest of one span. The per-rank nesting is required instead of one flat
per-layer record because a native tensor-parallel row-sharded layer observes a rank-local input
width and a rank-local span value while its full input width is rank-invariant.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

from ...logger import init_logger

logger = init_logger(__name__)

SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION = 1
SVDQ_CALIBRATION_SPANS_MANIFEST = "manifest.json"
SVDQ_CALIBRATION_SPANS_RANK_FILE = "spans_rank{tp_rank}.safetensors"
SVDQ_SPAN_TP_PATHS = ("none", "native", "legacy")
SVDQ_SPAN_WIDTH_KINDS = ("local", "global")
# The PTQ family quantizers take no `alpha` argument on this path, so every quantization call uses
# the shared default. Recording the resolved value keeps a sidecar and the run consuming it from
# silently disagreeing if that default ever changes.
SVDQ_SPAN_ALPHA = 0.5
_SVDQ_W4A4_SPAN_PRECISIONS = ("int4", "nvfp4", "w4a4")
_SPAN_TENSOR_METADATA_KEY = "cache_dit_svdq_calibration_spans"
_SHA256_HEX_CHARS = frozenset("0123456789abcdef")
_PROVENANCE_KEYS = (
  "quant_type",
  "canonical_quant_type",
  "canonical_precision",
  "rank",
  "smooth_strategy",
  "calibrate_precision",
  "math_dtype",
  "torch_dtype",
  "alpha",
  "tp_path",
  "tp_size",
  "tp_group_ranks",
)


def canonical_digest(payload: Any) -> str:
  """Hash a JSON-compatible payload exactly like the streaming journal does.

  The sidecar digest, the journal ``sidecar`` digest and the streaming manifest
  ``svdq.sidecar_sha256`` must agree byte-for-byte, so all of them share this one canonical JSON
  encoding (``sort_keys=True``, separators ``(",", ":")``, ASCII-escaped).

  :param payload: JSON-safe object.
  :returns: Hex SHA-256 digest of the canonical JSON text.
  """

  from ..streaming.journal import canonical_digest as _canonical_digest

  return _canonical_digest(payload)


def span_tensor_sha256(tensor: torch.Tensor) -> str:
  """Hash the exact contiguous storage bytes of one CPU span tensor.

  :param tensor: CPU span tensor.
  :returns: Hex SHA-256 digest of the contiguous payload bytes.
  """

  from ..streaming.writer import storage_tensor_sha256

  return storage_tensor_sha256(tensor.detach().to("cpu").contiguous())


def sidecar_rank_file_name(tp_rank: int) -> str:
  """Return the rank file name of one tensor-parallel rank.

  :param tp_rank: Position of the rank inside the sidecar topology.
  :returns: File name relative to the sidecar directory.
  """

  return SVDQ_CALIBRATION_SPANS_RANK_FILE.format(tp_rank=int(tp_rank))


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
  if not isinstance(value, Mapping):
    raise ValueError(f"SVDQ calibration sidecar {label} must be a JSON object, got "
                     f"{type(value).__name__}.")
  return value


def _require_digest(value: Any, label: str) -> str:
  if (not isinstance(value, str) or len(value) != 64
      or any(char not in _SHA256_HEX_CHARS for char in value)):
    raise ValueError(f"SVDQ calibration sidecar {label} must be a 64-character hex SHA-256 "
                     f"digest, got {value!r}.")
  return value


def _require_positive_int(value: Any, label: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value < 1:
    raise ValueError(f"SVDQ calibration sidecar {label} must be a positive integer, got "
                     f"{value!r}.")
  return int(value)


def validate_svdq_calibration_spans_dir(sidecar_dir: str | os.PathLike[str]) -> Path:
  """Validate that a directory holds a readable schema-version-1 sidecar manifest.

  Only the directory and the manifest schema are checked here, so a config constructor can fail
  closed before it creates any output directory. Provenance against a concrete quantization config
  is validated by :func:`validate_svdq_sidecar_manifest`.

  :param sidecar_dir: Sidecar directory path.
  :returns: The sidecar directory path.
  :raises ValueError: If the directory, the manifest or its schema is invalid.
  :raises TypeError: If `sidecar_dir` is not a path.
  """

  if not isinstance(sidecar_dir, (str, os.PathLike)):
    raise TypeError(f"calibration_spans_path must be a path, got {type(sidecar_dir)}.")
  directory = Path(os.fspath(sidecar_dir))
  if not directory.is_dir():
    raise ValueError(f"calibration_spans_path {str(directory)!r} is not an existing directory; "
                     "build a sidecar with build_svdq_calibration_spans first.")
  manifest_path = directory / SVDQ_CALIBRATION_SPANS_MANIFEST
  if not manifest_path.is_file():
    raise ValueError(f"calibration_spans_path {str(directory)!r} has no "
                     f"{SVDQ_CALIBRATION_SPANS_MANIFEST}; build a sidecar with "
                     "build_svdq_calibration_spans first.")
  try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  except (OSError, ValueError) as exc:
    raise ValueError(f"calibration_spans_path {str(directory)!r} has an unreadable "
                     f"{SVDQ_CALIBRATION_SPANS_MANIFEST}: {exc}") from exc
  manifest = _require_mapping(manifest, "manifest")
  schema_version = manifest.get("schema_version")
  if schema_version != SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION:
    raise ValueError(f"calibration_spans_path {str(directory)!r} records schema_version "
                     f"{schema_version!r}, expected {SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION}.")
  return directory


def _validate_svdq_manifest_fields(manifest: Any, label: str) -> Mapping[str, Any]:
  """Structurally validate an already-parsed sidecar manifest mapping.

  :param manifest: Parsed manifest object (must be a mapping).
  :param label: Human-readable source label used in error messages.
  :returns: The validated manifest mapping.
  :raises ValueError: If any manifest field is malformed.
  """

  manifest = _require_mapping(manifest, label)
  schema_version = manifest.get("schema_version")
  if schema_version != SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION:
    raise ValueError(f"SVDQ calibration sidecar {label} records schema_version "
                     f"{schema_version!r}, expected {SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION}.")
  for key in _PROVENANCE_KEYS:
    if key not in manifest:
      raise ValueError(f"SVDQ calibration sidecar {label} is missing the {key!r} "
                       "provenance field.")
  tp_path = str(manifest.get("tp_path") or "")
  if tp_path not in SVDQ_SPAN_TP_PATHS:
    raise ValueError(f"SVDQ calibration sidecar {label} records tp_path {tp_path!r}, "
                     f"expected one of {SVDQ_SPAN_TP_PATHS}.")
  tp_size = _require_positive_int(manifest.get("tp_size"), "tp_size")
  if tp_path == "none" and tp_size != 1:
    raise ValueError(f"SVDQ calibration sidecar {label} records tp_path='none' with "
                     f"tp_size={tp_size}; a topology-free sidecar covers one rank.")
  tp_group_ranks = manifest.get("tp_group_ranks")
  if (not isinstance(tp_group_ranks, list) or len(tp_group_ranks) != tp_size
      or any(isinstance(rank, bool) or not isinstance(rank, int) for rank in tp_group_ranks)):
    raise ValueError(f"SVDQ calibration sidecar {label} records tp_group_ranks "
                     f"{tp_group_ranks!r}, expected {tp_size} integer rank index(es).")
  rank_files = _require_mapping(manifest.get("rank_files"), "rank_files")
  expected_rank_keys = {str(rank) for rank in range(tp_size)}
  if set(rank_files) != expected_rank_keys:
    raise ValueError(f"SVDQ calibration sidecar {label} records rank_files "
                     f"{sorted(rank_files)}, expected every rank in 0..{tp_size - 1}.")
  for rank, digest in rank_files.items():
    _require_digest(digest, f"rank_files[{rank!r}]")
  layers = _require_mapping(manifest.get("layers"), "layers")
  if not layers:
    raise ValueError(f"SVDQ calibration sidecar {label} records no layers.")
  for layer, entry in layers.items():
    entry = _require_mapping(entry, f"layers[{layer!r}]")
    if not str(entry.get("serialize_prefix") or ""):
      raise ValueError(f"SVDQ calibration sidecar layer {layer!r} records no serialize_prefix.")
    width_kind = str(entry.get("span_width_kind") or "")
    if width_kind not in SVDQ_SPAN_WIDTH_KINDS:
      raise ValueError(f"SVDQ calibration sidecar layer {layer!r} records span_width_kind "
                       f"{width_kind!r}, expected one of {SVDQ_SPAN_WIDTH_KINDS}.")
    _require_positive_int(entry.get("full_in_features"), f"layers[{layer!r}].full_in_features")
    ranks = _require_mapping(entry.get("ranks"), f"layers[{layer!r}].ranks")
    if set(ranks) != expected_rank_keys:
      raise ValueError(f"SVDQ calibration sidecar layer {layer!r} records per-rank spans for "
                       f"{sorted(ranks)}, expected every rank in 0..{tp_size - 1}.")
    for rank, rank_entry in ranks.items():
      rank_entry = _require_mapping(rank_entry, f"layers[{layer!r}].ranks[{rank!r}]")
      _require_positive_int(rank_entry.get("span_numel"),
                            f"layers[{layer!r}].ranks[{rank!r}].span_numel")
      _require_positive_int(rank_entry.get("local_in_features"),
                            f"layers[{layer!r}].ranks[{rank!r}].local_in_features")
      _require_digest(rank_entry.get("sha256"), f"layers[{layer!r}].ranks[{rank!r}].sha256")
      if not str(rank_entry.get("span_dtype") or ""):
        raise ValueError(f"SVDQ calibration sidecar layer {layer!r} rank {rank} records no "
                         "span_dtype.")
  unobserved = manifest.get("unobserved_layers")
  if not isinstance(unobserved, list) or any(not isinstance(name, str) for name in unobserved):
    raise ValueError(f"SVDQ calibration sidecar {label} records unobserved_layers "
                     f"{unobserved!r}, expected a list of layer names.")
  return manifest


def load_svdq_calibration_spans_manifest(sidecar_dir: str | os.PathLike[str]) -> dict[str, Any]:
  """Load and structurally validate one sidecar manifest.

  :param sidecar_dir: Sidecar directory path.
  :returns: The parsed manifest mapping.
  :raises ValueError: If the sidecar directory or any manifest field is malformed.
  """

  directory = validate_svdq_calibration_spans_dir(sidecar_dir)
  raw = json.loads((directory / SVDQ_CALIBRATION_SPANS_MANIFEST).read_text(encoding="utf-8"))
  return dict(_validate_svdq_manifest_fields(raw, repr(str(directory))))


def canonical_sidecar_manifest_sha256(manifest: Mapping[str, Any]) -> str:
  """Hash the canonical JSON of one sidecar manifest.

  :param manifest: Sidecar manifest mapping.
  :returns: Hex SHA-256 digest of the canonical manifest JSON.
  """

  return canonical_digest(dict(manifest))


def sidecar_manifest_digest(manifest: Mapping[str, Any]) -> str:
  """Return the content digest that binds a sidecar to a conversion run.

  The digest covers the manifest hash, the topology fields and the per-rank file hashes, so it
  identifies a sidecar by content only: the same sidecar copied to another directory keeps the same
  digest, and any change to a span value, a span width or the topology changes it.

  :param manifest: Sidecar manifest mapping.
  :returns: Hex SHA-256 digest recorded as the journal ``sidecar`` digest.
  """

  payload = {
    "schema_version": SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION,
    "tp_path": str(manifest["tp_path"]),
    "tp_size": int(manifest["tp_size"]),
    "tp_group_ranks": [int(rank) for rank in manifest["tp_group_ranks"]],
    "manifest_canonical_sha256": canonical_sidecar_manifest_sha256(manifest),
    "rank_files": {
      str(rank): str(digest)
      for rank, digest in dict(manifest["rank_files"]).items()
    },
  }
  return canonical_digest(payload)


def calibration_spans_sha256(sidecar_dir: str | os.PathLike[str]) -> str:
  """Return the content digest of one sidecar directory.

  :param sidecar_dir: Sidecar directory path.
  :returns: Hex SHA-256 digest recorded as the journal ``sidecar`` digest.
  """

  return sidecar_manifest_digest(load_svdq_calibration_spans_manifest(sidecar_dir))


def _module_linear_dtype(module: nn.Module) -> torch.dtype | None:
  """Return the weight dtype of the first linear candidate under ``module``."""

  from ...distributed.tensor_parallel.layers import TensorParallelLinear

  for sub in module.modules():
    if isinstance(sub, TensorParallelLinear):
      return sub.linear.weight.dtype
    if isinstance(sub, nn.Linear):
      return sub.weight.dtype
  return None


def resolve_svdq_span_dtypes(
  precision: str,
  svdq_kwargs: Mapping[str, Any],
  *,
  module: nn.Module | None = None,
  device: torch.device | str | None = None,
  torch_dtype: torch.dtype | None = None,
) -> tuple[torch.dtype, torch.dtype]:
  """Return the ``(torch_dtype, math_dtype)`` span dtypes of one SVDQ calibration run.

  W4A4 casts observations to the run's ``torch_dtype`` (bfloat16 on a BF16-capable device, float16
  on CPU), reduces in ``math_dtype`` and stores the span in ``math_dtype`` (``torch_dtype`` for
  ``calibrate_precision="low"``, float32 for ``"medium"``/``"high"``). Every other family hooks the
  raw activation and reduces it in its native dtype — the linear's activation/weight dtype — while
  family workers read the span as float32 math. For non-W4A4 families ``torch_dtype`` is therefore
  the activation dtype and ``math_dtype`` is float32.

  :param precision: Runtime SVDQ precision spelling such as `int4`, `fp8` or `w2a4`.
  :param svdq_kwargs: Resolved SVDQ kwargs of the run.
  :param module: Module holding the candidate layers, when the caller has one; its device decides
    the calibration dtype of an `auto` quantize device and its linear weights give the activation
    dtype of non-W4A4 spans.
  :param device: Calibration device to assume when no module is available yet.
  :param torch_dtype: Explicit activation dtype override; defaults to the module's linear weight
    dtype for non-W4A4 families (or bfloat16 when neither is known, matching streaming BF16).
  :returns: ``(torch_dtype, math_dtype)``.
  """

  from .quantizer import _normalize_dtype, _resolve_math_dtype

  if precision not in _SVDQ_W4A4_SPAN_PRECISIONS:
    activation_dtype = torch_dtype
    if activation_dtype is None and module is not None:
      activation_dtype = _module_linear_dtype(module)
    if activation_dtype is None:
      activation_dtype = torch.bfloat16
    return activation_dtype, torch.float32
  calibrate_precision = str(svdq_kwargs.get("calibrate_precision", "low"))
  if torch_dtype is not None:
    resolved_torch_dtype = torch_dtype
  else:
    if module is not None:
      from .ptq import _resolve_svdq_quantize_device

      resolved_device = _resolve_svdq_quantize_device(module, dict(svdq_kwargs))
    elif device is not None:
      resolved_device = torch.device(device)
    elif str(svdq_kwargs.get("quantize_device", "auto") or "auto") == "cpu":
      resolved_device = torch.device("cpu")
    else:
      resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved_torch_dtype = _normalize_dtype(None, resolved_device)
  return resolved_torch_dtype, _resolve_math_dtype(resolved_torch_dtype, calibrate_precision)


def _expected_svdq_span_dtype(
  precision: str,
  torch_dtype: torch.dtype,
  math_dtype: torch.dtype,
) -> torch.dtype:
  """Return the dtype of stored span tensors for the resolved calibration dtypes."""

  return math_dtype if precision in _SVDQ_W4A4_SPAN_PRECISIONS else torch_dtype


def _tp_group_ranks(group: Any, tp_size: int) -> list[int]:
  import torch.distributed as dist

  if group is None or not dist.is_initialized():
    return list(range(int(tp_size)))
  return [int(rank) for rank in dist.get_process_group_ranks(group)]


def _mesh_group_ranks(mesh: Any, tp_size: int) -> list[int]:
  import torch.distributed as dist

  flat = getattr(mesh, "mesh", None)
  if flat is not None:
    ranks = [int(rank) for rank in flat.reshape(-1).tolist()]
    if len(ranks) == int(tp_size):
      return ranks
  if dist.is_initialized():
    try:
      return [int(rank) for rank in dist.get_process_group_ranks(mesh.get_group())]
    except (AttributeError, RuntimeError, ValueError):
      return list(range(int(tp_size)))
  return list(range(int(tp_size)))


def layer_span_geometry(module: nn.Module, layer_name: str) -> tuple[int, int]:
  """Return the ``(local, full)`` input width of one candidate layer.

  :param module: Module holding the candidate layers.
  :param layer_name: Candidate layer name, or ``""`` for the root module.
  :returns: Local input width the layer observes and its full logical input width.
  :raises TypeError: If the candidate is neither a native TP wrapper nor a linear layer.
  """

  from ...distributed.tensor_parallel.layers import TensorParallelLinear
  from .ptq import _get_named_submodule

  target = _get_named_submodule(module, layer_name)
  if isinstance(target, TensorParallelLinear):
    return int(target.linear.in_features), int(target.in_features)
  weight = getattr(target, "weight", None)
  if weight is not None and hasattr(weight, "to_local"):
    return int(weight.to_local().shape[1]), int(weight.shape[1])
  if not isinstance(target, nn.Linear):
    raise TypeError(f"SVDQ calibration candidate {layer_name or '<root>'!r} is neither a tensor-"
                    f"parallel wrapper nor an nn.Linear, got {type(target).__name__}.")
  return int(target.in_features), int(target.in_features)


def resolve_svdq_span_topology(
  module: nn.Module,
  layer_names: Sequence[str],
) -> tuple[str, int, list[int]]:
  """Return the sidecar topology of a module and its candidate layers.

  :param module: Module holding the candidate layers.
  :param layer_names: Candidate layer names, or ``""`` for a root layer.
  :returns: ``(tp_path, tp_size, tp_group_ranks)`` where ``tp_path`` is ``"none"``, ``"native"``
    or ``"legacy"``.
  :raises ValueError: If the candidate layers disagree on the parallel layout.
  """

  from ...distributed.tensor_parallel.layers import TensorParallelLinear
  from .ptq import _get_named_submodule

  found: set[tuple[str, int, tuple[int, ...]]] = set()
  for name in layer_names:
    target = _get_named_submodule(module, name)
    if isinstance(target, TensorParallelLinear):
      tp_size = int(target.runtime.tp_size)
      if tp_size > 1:
        ranks = _tp_group_ranks(target.runtime.tp_group, tp_size)
        found.add(("native", tp_size, tuple(ranks)))
      continue
    weight = getattr(target, "weight", None)
    if weight is not None and hasattr(weight, "to_local"):
      mesh = getattr(weight, "device_mesh", None)
      tp_size = int(mesh.size()) if mesh is not None else 1
      if tp_size > 1:
        found.add(("legacy", tp_size, tuple(_mesh_group_ranks(mesh, tp_size))))
  if not found:
    return "none", 1, [0]
  if len(found) > 1:
    raise ValueError("SVDQ calibration candidate layers disagree on the tensor-parallel layout: "
                     f"{sorted(found)}. Calibrate one layout per sidecar.")
  tp_path, tp_size, ranks = found.pop()
  return tp_path, int(tp_size), list(ranks)


def _sidecar_quant_type_fields(quantize_config: Any) -> dict[str, Any]:
  from ..config import canonical_svdq_manifest_precision, canonical_svdq_quant_type

  quant_type = str(quantize_config.quant_type)
  return {
    "quant_type": quant_type,
    "canonical_quant_type": canonical_svdq_quant_type(quant_type),
    "canonical_precision": canonical_svdq_manifest_precision(quantize_config.get_svdq_precision()),
    "rank": int(quantize_config.get_svdq_rank()),
  }


def validate_svdq_sidecar_manifest(
  manifest: Mapping[str, Any],
  quantize_config: Any,
  *,
  tp_path: str,
  tp_size: int,
  tp_group_ranks: Sequence[int],
  module: nn.Module | None = None,
  device: torch.device | str | None = None,
  torch_dtype: torch.dtype | None = None,
) -> None:
  """Validate a sidecar manifest against the run that is about to consume it.

  Every provenance field has to describe the quantization the consumer would have run itself, so a
  sidecar built for another family, rank, calibration precision, calibration dtype, span dtype or
  parallel layout fails closed before any layer is quantized.

  :param manifest: Sidecar manifest mapping.
  :param quantize_config: SVDQ PTQ config of the consuming run.
  :param tp_path: Topology path of the consuming surface.
  :param tp_size: Tensor-parallel size of the consuming surface.
  :param tp_group_ranks: Ordered global ranks of the consuming tensor-parallel group.
  :param module: Module holding the candidate layers, when the caller has one.
  :param device: Calibration device to assume when no module is available yet.
  :param torch_dtype: Explicit activation dtype override for non-W4A4 consumers (or W4A4 calibration
    dtype override); defaults to module weight dtype or the calibration device.
  :raises ValueError: If any provenance field disagrees with the consuming run.
  """

  from ..config import canonical_svdq_quant_type

  if not quantize_config.is_svdq() or quantize_config.is_svdq_dq():
    raise ValueError("SVDQ calibration sidecars serve SVDQ PTQ (non-_dq) quant types only, got "
                     f"{quantize_config.quant_type!r}.")
  expected = _sidecar_quant_type_fields(quantize_config)
  if str(manifest.get("canonical_precision")) != str(expected["canonical_precision"]):
    raise ValueError(f"SVDQ calibration sidecar records canonical_precision "
                     f"{manifest.get('canonical_precision')!r}, but the "
                     f"{quantize_config.quant_type!r} run would quantize "
                     f"{expected['canonical_precision']!r}.")
  recorded_rank = manifest.get("rank")
  if isinstance(
      recorded_rank,
      bool) or not isinstance(recorded_rank, int) or int(recorded_rank) != expected["rank"]:
    raise ValueError(f"SVDQ calibration sidecar records rank {recorded_rank!r}, but the "
                     f"{quantize_config.quant_type!r} run uses rank {expected['rank']}.")
  if str(manifest.get("canonical_quant_type")) != str(expected["canonical_quant_type"]):
    raise ValueError(f"SVDQ calibration sidecar records canonical_quant_type "
                     f"{manifest.get('canonical_quant_type')!r}, but the "
                     f"{quantize_config.quant_type!r} run would quantize "
                     f"{expected['canonical_quant_type']!r}.")
  try:
    recorded_quant_type = canonical_svdq_quant_type(str(manifest.get("quant_type")))
  except ValueError:
    recorded_quant_type = str(manifest.get("quant_type"))
  if recorded_quant_type != str(expected["canonical_quant_type"]):
    raise ValueError(f"SVDQ calibration sidecar records quant_type {manifest.get('quant_type')!r},"
                     f" but the {quantize_config.quant_type!r} run would quantize "
                     f"{expected['canonical_quant_type']!r}.")
  svdq_kwargs = quantize_config.get_svdq_kwargs()
  smooth_strategy = str(manifest.get("smooth_strategy") or "")
  if smooth_strategy != str(svdq_kwargs.get("smooth_strategy", "activation")):
    raise ValueError(f"SVDQ calibration sidecar records smooth_strategy {smooth_strategy!r}, but "
                     f"the run would use {svdq_kwargs.get('smooth_strategy')!r}.")
  calibrate_precision = str(manifest.get("calibrate_precision") or "")
  if calibrate_precision != str(svdq_kwargs.get("calibrate_precision", "low")):
    raise ValueError(f"SVDQ calibration sidecar records calibrate_precision "
                     f"{calibrate_precision!r}, but the run would calibrate with "
                     f"{svdq_kwargs.get('calibrate_precision')!r}.")
  precision = str(expected["canonical_precision"])
  torch_dtype, math_dtype = resolve_svdq_span_dtypes(precision,
                                                     svdq_kwargs,
                                                     module=module,
                                                     device=device,
                                                     torch_dtype=torch_dtype)
  if str(manifest.get("torch_dtype")) != str(torch_dtype):
    raise ValueError(f"SVDQ calibration sidecar records torch_dtype "
                     f"{manifest.get('torch_dtype')!r}, but the run would collect spans in "
                     f"{str(torch_dtype)!r}.")
  if str(manifest.get("math_dtype")) != str(math_dtype):
    raise ValueError(f"SVDQ calibration sidecar records math_dtype {manifest.get('math_dtype')!r},"
                     f" but the run would accumulate them in {str(math_dtype)!r}.")
  expected_span_dtype = _expected_svdq_span_dtype(precision, torch_dtype, math_dtype)
  for layer_name, entry in _require_mapping(manifest.get("layers"), "layers").items():
    for rank, rank_entry in _require_mapping(entry.get("ranks"), "ranks").items():
      span_dtype = str(_require_mapping(rank_entry, "rank entry").get("span_dtype") or "")
      if span_dtype != str(expected_span_dtype):
        raise ValueError(f"SVDQ calibration sidecar layer {layer_name or '<root>'!r} rank {rank} "
                         f"has span dtype {span_dtype!r}, but this consumer requires span dtype "
                         f"{str(expected_span_dtype)!r} for bitwise parity.")
  alpha = manifest.get("alpha")
  if (isinstance(alpha, bool) or not isinstance(alpha, (int, float))
      or float(alpha) != SVDQ_SPAN_ALPHA):
    raise ValueError(f"SVDQ calibration sidecar records alpha {alpha!r}, but SVDQ PTQ quantizes "
                     f"with alpha={SVDQ_SPAN_ALPHA}.")
  recorded_tp_path = str(manifest.get("tp_path") or "")
  if recorded_tp_path != str(tp_path):
    raise ValueError(f"SVDQ calibration sidecar records tp_path {recorded_tp_path!r}, but the run "
                     f"consumes it on the {str(tp_path)!r} path.")
  if int(manifest.get("tp_size", 0) or 0) != int(tp_size):
    raise ValueError(f"SVDQ calibration sidecar records tp_size {manifest.get('tp_size')!r}, but "
                     f"the run uses tp_size={int(tp_size)}.")
  recorded_ranks = [int(rank) for rank in manifest.get("tp_group_ranks") or []]
  if recorded_ranks != [int(rank) for rank in tp_group_ranks]:
    raise ValueError(f"SVDQ calibration sidecar records tp_group_ranks {recorded_ranks}, but the "
                     f"run uses {[int(rank) for rank in tp_group_ranks]}.")


def sidecar_layer_metadata(manifest: Mapping[str, Any], layer_name: str) -> Mapping[str, Any]:
  """Return the manifest record of one layer.

  :param manifest: Sidecar manifest mapping.
  :param layer_name: Layer name as recorded in the manifest.
  :returns: The layer record.
  :raises ValueError: If the layer is missing or was not observed during calibration.
  """

  layers = _require_mapping(manifest.get("layers"), "layers")
  unobserved = manifest.get("unobserved_layers") or []
  if layer_name in unobserved:
    raise ValueError(f"SVDQ calibration sidecar lists layer {layer_name or '<root>'!r} as "
                     "unobserved; run more calibration batches so the layer sees at least one "
                     "input before building the sidecar.")
  entry = layers.get(layer_name)
  if entry is None:
    raise ValueError(f"SVDQ calibration sidecar has no activation span for layer "
                     f"{layer_name or '<root>'!r}; collect calibration coverage for every "
                     "quantized layer before building the sidecar.")
  return _require_mapping(entry, f"layers[{layer_name!r}]")


def _verify_rank_file(directory: Path, manifest: Mapping[str, Any], tp_rank: int) -> Path:
  rank_files = _require_mapping(manifest.get("rank_files"), "rank_files")
  expected = _require_digest(rank_files.get(str(int(tp_rank))), f"rank_files[{int(tp_rank)!r}]")
  path = directory / sidecar_rank_file_name(tp_rank)
  if not path.is_file():
    raise ValueError(f"SVDQ calibration sidecar {str(directory)!r} is missing "
                     f"{sidecar_rank_file_name(tp_rank)} for tp_rank={int(tp_rank)}.")
  digest = hashlib.sha256(path.read_bytes()).hexdigest()
  if digest != expected:
    raise ValueError(f"SVDQ calibration sidecar {str(directory)!r} rank file "
                     f"{sidecar_rank_file_name(tp_rank)} has sha256 {digest}, but the manifest "
                     f"records {expected}.")
  return path


def _read_rank_spans(
  directory: Path,
  manifest: Mapping[str, Any],
  tp_rank: int,
) -> dict[str, torch.Tensor]:
  """Read every span tensor of one rank file, verifying the file digest first."""

  from safetensors import safe_open

  rank_file = _verify_rank_file(directory, manifest, int(tp_rank))
  expected_keys = {
    str(entry["serialize_prefix"])
    for entry in _require_mapping(manifest["layers"], "layers").values()
  }
  spans: dict[str, torch.Tensor] = {}
  with safe_open(str(rank_file), framework="pt", device="cpu") as handle:
    keys = set(handle.keys())
    if keys != expected_keys:
      raise ValueError(f"SVDQ calibration sidecar rank file "
                       f"{sidecar_rank_file_name(int(tp_rank))} holds span keys {sorted(keys)}, "
                       f"but the manifest records {sorted(expected_keys)}.")
    for key in sorted(keys):
      spans[key] = handle.get_tensor(key)
  return spans


def _verify_layer_tensor(
  layer_name: str,
  entry: Mapping[str, Any],
  tp_rank: int,
  tensor: torch.Tensor,
  *,
  expected_local_in_features: int | None = None,
  expected_full_in_features: int | None = None,
) -> torch.Tensor:
  ranks = _require_mapping(entry.get("ranks"), f"layers[{layer_name!r}].ranks")
  rank_entry = _require_mapping(ranks.get(str(int(tp_rank))),
                                f"layers[{layer_name!r}].ranks[{int(tp_rank)!r}]")
  # Clone off the safetensors mmap: to("cpu").contiguous() is a no-op on mmap-backed CPU tensors,
  # so without an owned copy an in-place rank-file overwrite would mutate verified spans.
  stored = tensor.detach().to("cpu").contiguous().clone()
  label = layer_name or "<root>"
  if stored.ndim != 1:
    raise ValueError(f"SVDQ calibration sidecar span of layer {label!r} is {stored.ndim}-D, "
                     "expected a 1-D per-input-channel vector.")
  recorded_numel = _require_positive_int(rank_entry.get("span_numel"),
                                         f"layers[{label!r}] span_numel")
  if int(stored.numel()) != recorded_numel:
    raise ValueError(f"SVDQ calibration sidecar span of layer {label!r} has "
                     f"{int(stored.numel())} entries, but the manifest records {recorded_numel}.")
  recorded_dtype = str(rank_entry.get("span_dtype"))
  if str(stored.dtype) != recorded_dtype:
    raise ValueError(f"SVDQ calibration sidecar span of layer {label!r} has dtype {stored.dtype}, "
                     f"but the manifest records {recorded_dtype}.")
  digest = span_tensor_sha256(stored)
  if digest != rank_entry.get("sha256"):
    raise ValueError(f"SVDQ calibration sidecar span of layer {label!r} for tp_rank="
                     f"{int(tp_rank)} has sha256 {digest}, but the manifest records "
                     f"{rank_entry.get('sha256')}.")
  width_kind = str(entry.get("span_width_kind"))
  full_in_features = int(entry["full_in_features"])
  if expected_full_in_features is not None and int(expected_full_in_features) != full_in_features:
    raise ValueError(f"SVDQ calibration sidecar span of layer {label!r} covers "
                     f"full_in_features={full_in_features}, but the run expects "
                     f"{int(expected_full_in_features)}.")
  if width_kind == "global":
    if int(stored.numel()) != full_in_features:
      raise ValueError(f"SVDQ calibration sidecar span of layer {label!r} is marked global but has"
                       f" {int(stored.numel())} entries instead of full_in_features="
                       f"{full_in_features}.")
  else:
    recorded_local = _require_positive_int(rank_entry.get("local_in_features"),
                                           f"layers[{label!r}] local_in_features")
    if int(stored.numel()) != recorded_local:
      raise ValueError(f"SVDQ calibration sidecar span of layer {label!r} has "
                       f"{int(stored.numel())} entries, but the manifest records a local width of "
                       f"{recorded_local}.")
    if (expected_local_in_features is not None
        and int(stored.numel()) != int(expected_local_in_features)):
      raise ValueError(f"SVDQ calibration sidecar span of layer {label!r} has "
                       f"{int(stored.numel())} entries, but the run expects a local width of "
                       f"{int(expected_local_in_features)}.")
  return stored


def load_svdq_calibration_span(
  sidecar_dir: str | os.PathLike[str],
  layer_name: str,
  *,
  tp_rank: int = 0,
  expected_local_in_features: int,
  expected_full_in_features: int | None = None,
  expected_tp_size: int = 1,
  expected_tp_group_ranks: Sequence[int] | None = None,
) -> torch.Tensor:
  """Load and verify the activation span of one layer from a sidecar.

  The rank file digest, the span tensor bytes, its width, dtype and entry count are all verified
  against the manifest before the span is returned, so a corrupted or swapped sidecar fails closed
  with the offending layer named.

  :param sidecar_dir: Sidecar directory path.
  :param layer_name: Layer name as recorded in the manifest, or ``""`` for a root layer.
  :param tp_rank: Position of the consuming rank inside the sidecar topology.
  :param expected_local_in_features: Local input width the consuming layer expects.
  :param expected_full_in_features: Full logical input width of the consuming layer, when known.
  :param expected_tp_size: Tensor-parallel size of the consuming surface.
  :param expected_tp_group_ranks: Ordered global ranks of the consuming tensor-parallel group,
    when the caller has a process group to check against.
  :returns: The verified 1-D CPU span tensor.
  :raises ValueError: If the sidecar, its topology or the layer span is inconsistent.
  """

  directory = validate_svdq_calibration_spans_dir(sidecar_dir)
  manifest = load_svdq_calibration_spans_manifest(directory)
  if int(manifest["tp_size"]) != int(expected_tp_size):
    raise ValueError(f"SVDQ calibration sidecar {str(directory)!r} records tp_size "
                     f"{manifest['tp_size']}, but the caller expects tp_size="
                     f"{int(expected_tp_size)}.")
  if expected_tp_group_ranks is not None:
    recorded_ranks = [int(rank) for rank in manifest["tp_group_ranks"]]
    if recorded_ranks != [int(rank) for rank in expected_tp_group_ranks]:
      raise ValueError(f"SVDQ calibration sidecar {str(directory)!r} records tp_group_ranks "
                       f"{recorded_ranks}, but the caller expects "
                       f"{[int(rank) for rank in expected_tp_group_ranks]}.")
  if not 0 <= int(tp_rank) < int(manifest["tp_size"]):
    raise ValueError(f"tp_rank={int(tp_rank)} is outside the sidecar tp_size="
                     f"{int(manifest['tp_size'])}.")
  entry = sidecar_layer_metadata(manifest, layer_name)
  tensors = _read_rank_spans(directory, manifest, int(tp_rank))
  prefix = str(entry["serialize_prefix"])
  if prefix not in tensors:
    raise ValueError(f"SVDQ calibration sidecar rank file "
                     f"{sidecar_rank_file_name(int(tp_rank))} has no span for layer "
                     f"{layer_name or '<root>'!r} (key {prefix!r}).")
  return _verify_layer_tensor(
    layer_name,
    entry,
    int(tp_rank),
    tensors[prefix],
    expected_local_in_features=int(expected_local_in_features),
    expected_full_in_features=expected_full_in_features,
  )


def load_svdq_sidecar_spans(
  sidecar_dir: str | os.PathLike[str],
  *,
  tp_rank: int = 0,
  manifest: Mapping[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
  """Load and verify every span of one sidecar rank.

  Spans are tiny ``O(K)`` vectors, so a whole rank is verified and materialized at once: every
  layer digest is checked before a single layer is quantized, which is what makes a bad sidecar
  fail closed without leaving a half-quantized model behind.

  :param sidecar_dir: Sidecar directory path.
  :param tp_rank: Position of the consuming rank inside the sidecar topology.
  :param manifest: Optional pre-opened manifest to bind verification to. When provided, it is
    structurally validated in memory and ``manifest.json`` is never used for span verification;
    when None, load and validate the directory manifest from disk.
  :returns: ``layer -> verified 1-D CPU span`` for every observed layer (owned CPU copies, not
    views into the rank file's mmap).
  :raises ValueError: If the manifest, the rank file or a span tensor is inconsistent.
  """

  directory = validate_svdq_calibration_spans_dir(sidecar_dir)
  if manifest is None:
    bound_manifest: Mapping[str, Any] = load_svdq_calibration_spans_manifest(directory)
  else:
    bound_manifest = _validate_svdq_manifest_fields(manifest, repr(str(directory)))
  if not 0 <= int(tp_rank) < int(bound_manifest["tp_size"]):
    raise ValueError(f"tp_rank={int(tp_rank)} is outside the sidecar tp_size="
                     f"{int(bound_manifest['tp_size'])}.")
  tensors = _read_rank_spans(directory, bound_manifest, int(tp_rank))
  spans: dict[str, torch.Tensor] = {}
  for layer_name, entry in _require_mapping(bound_manifest["layers"], "layers").items():
    entry = _require_mapping(entry, f"layers[{layer_name!r}]")
    spans[layer_name] = _verify_layer_tensor(layer_name, entry, int(tp_rank),
                                             tensors[str(entry["serialize_prefix"])])
  return spans


def _source_signature(module: nn.Module) -> str:
  payload = {
    "module_class":
    type(module).__name__,
    "params": [[name, list(parameter.shape), str(parameter.dtype)]
               for name, parameter in sorted(module.named_parameters(), key=lambda item: item[0])],
  }
  return canonical_digest(payload)


def _collect_sidecar_spans(module, quantize_config, context, calibrate_fn, quantize_device):
  from .ptq import SVDQPTQCalibrator, _call_with_supported_kwargs

  if str(context.precision) in _SVDQ_W4A4_SPAN_PRECISIONS:
    was_training = module.training
    calibrator = SVDQPTQCalibrator(context)
    calibrator.register(observation_device=quantize_device)
    module.eval()
    try:
      with torch.inference_mode():
        _call_with_supported_kwargs(
          calibrate_fn,
          model=module,
          quantize_config=quantize_config,
          calibrator=calibrator,
          component_name=getattr(module, "_actual_module_name", module.__class__.__name__),
          svdq_kwargs=context.svdq_kwargs,
        )
    finally:
      calibrator.remove()
      module.train(was_training)
    return dict(calibrator.activation_spans)

  from .wNaN import collect_svdq_activation_spans

  return collect_svdq_activation_spans(module, context.candidate_layer_names, calibrate_fn)


def _tp_rank_and_world(dist: Any, tp_group_ranks: Sequence[int]) -> tuple[int, int]:
  """Return ``(tp_rank, world_size)`` after validating single-TP-group topology.

  Only a process group that spans exactly the whole TP group ``[0, ..., tp_size - 1]`` is supported:
  a DP x TP topology (where ``dist.get_world_size() != tp_size``) or non-covering ranks is rejected
  locally before any collective runs, so a mismatched rank can never hang a peer inside a gather.

  :param dist: The ``torch.distributed`` module (or a stand-in with the same interface).
  :param tp_group_ranks: Ordered global ranks recorded for the sidecar topology.
  :returns: ``(tp_rank_in_group, world_size)``.
  :raises ValueError: If the initialized world does not exactly match ``tp_group_ranks``.
  """

  if dist is None or not dist.is_initialized():
    return 0, 1
  global_rank = int(dist.get_rank())
  world = int(dist.get_world_size())
  ranks = [int(rank) for rank in tp_group_ranks]
  if world != len(ranks) or ranks != list(range(world)):
    raise ValueError(f"SVDQ calibration sidecar requires a single tensor-parallel group covering "
                     f"the whole process group (tp_group_ranks == [0..world-1]), got "
                     f"world_size={world} and tp_group_ranks={ranks}; DP x TP topologies are not "
                     "supported for sidecar collectives.")
  if global_rank not in ranks:
    raise ValueError(f"SVDQ calibration sidecar runs on global rank {global_rank}, which is not "
                     f"part of the recorded tp_group_ranks {ranks}.")
  return ranks.index(global_rank), world


def _resolve_tp_group(dist: Any, module: nn.Module, layer_names, tp_group_ranks):
  from ...distributed.tensor_parallel.layers import TensorParallelLinear
  from .ptq import _get_named_submodule

  if dist is None or not dist.is_initialized():
    return None
  for name in layer_names:
    target = _get_named_submodule(module, name)
    if isinstance(target, TensorParallelLinear) and int(target.runtime.tp_size) > 1:
      return target.runtime.tp_group
    weight = getattr(target, "weight", None)
    mesh = getattr(weight, "device_mesh", None)
    if weight is not None and hasattr(weight, "to_local") and mesh is not None:
      try:
        return mesh.get_group()
      except (AttributeError, RuntimeError, ValueError):
        return dist.group.WORLD
  return dist.group.WORLD


def build_svdq_calibration_spans(
  module: nn.Module,
  quantize_config: Any,
  calibrate_fn: Callable[..., Any] | None,
  output_dir: str | os.PathLike[str],
  *,
  source_fingerprint: str | None = None,
) -> dict[str, Any]:
  """Build a calibration-span sidecar for one module.

  The producer runs the caller's calibration callback once, using the same collectors the online
  PTQ path uses, so an online quantization that later consumes this sidecar reproduces the
  bitwise-identical spans of a ``calibrate_fn`` run. In a tensor-parallel run every rank calls this
  function on its own shard of the same model; each rank writes ``spans_rank<r>.safetensors`` and
  rank 0 writes the shared manifest.

  :param module: Module whose candidate SVDQ layers are observed during calibration.
  :param quantize_config: SVDQ PTQ config of the run. It must calibrate from ``calibrate_fn`` (no
    ``calibration_spans_path``) and resolve the same quant type, calibration precision and topology
    as the run that will consume the sidecar.
  :param calibrate_fn: Calibration callback, invoked with the same keyword convention the online
    SVDQ PTQ path uses. Pass ``None`` to use ``quantize_config.calibrate_fn``; passing a different
    callable from ``quantize_config.calibrate_fn`` is rejected rather than silently ignored.
  :param output_dir: Directory that receives the manifest and the per-rank span files.
  :param source_fingerprint: Caller-supplied provenance label. Defaults to a SHA-256 over the
    module class name and the sorted ``(name, shape, dtype)`` parameter signature, which labels the
    module structure only and never identifies trained weights.
  :returns: Summary with the manifest path, the sidecar digest, the layer count, the unobserved
    layers and the producer's peak host RSS.
  :raises ValueError: If the config is not an SVDQ PTQ config, two distinct calibration callbacks
    are supplied, no candidate layer exists, or a span has unexpected width or dtype.
  """

  import torch.distributed as dist

  from .ptq import SVDQPTQContext, _resolve_svdq_quantize_device

  if not isinstance(module, nn.Module):
    raise TypeError(f"Expected nn.Module, got {type(module)}.")
  if not quantize_config.is_svdq() or quantize_config.is_svdq_dq():
    raise ValueError("build_svdq_calibration_spans supports SVDQ PTQ (non-_dq) quant types only, "
                     f"got {quantize_config.quant_type!r}.")
  config_calibrate = getattr(quantize_config, "calibrate_fn", None)
  if calibrate_fn is not None and config_calibrate is not None and calibrate_fn is not config_calibrate:
    raise ValueError(
      "build_svdq_calibration_spans got conflicting calibration callbacks: "
      "quantize_config.calibrate_fn and the calibrate_fn argument are different "
      "callables; pass one callback (or pass calibrate_fn=None to use the config's).")
  resolved_calibrate = calibrate_fn if calibrate_fn is not None else config_calibrate
  if not callable(resolved_calibrate):
    raise TypeError("calibrate_fn must be callable (or set quantize_config.calibrate_fn).")
  context = SVDQPTQContext.from_config(module, quantize_config)
  svdq_kwargs = context.svdq_kwargs
  if str(svdq_kwargs.get("smooth_strategy", "activation")) != "activation":
    raise ValueError("SVDQ PTQ sidecars serve the 'activation' smooth strategy only, got "
                     f"{svdq_kwargs.get('smooth_strategy')!r}.")
  if svdq_kwargs.get("calibration_spans_path") is not None:
    raise ValueError("build_svdq_calibration_spans builds the sidecar a later run consumes, so the "
                     "producer config must leave svdq_kwargs['calibration_spans_path'] unset.")
  quantize_device = _resolve_svdq_quantize_device(module, svdq_kwargs)
  precision = str(context.precision)
  layer_names = list(context.candidate_layer_names)
  tp_path, tp_size, tp_group_ranks = resolve_svdq_span_topology(module, layer_names)
  tp_rank, world = _tp_rank_and_world(dist, tp_group_ranks)
  if world != tp_size:
    raise ValueError(f"SVDQ calibration sidecar producer runs on {world} rank(s), but the recorded "
                     f"topology has tp_size={tp_size}.")
  torch_dtype, math_dtype = resolve_svdq_span_dtypes(precision, svdq_kwargs, module=module)
  expected_span_dtype = _expected_svdq_span_dtype(precision, torch_dtype, math_dtype)

  collected = _collect_sidecar_spans(module, quantize_config, context, resolved_calibrate,
                                     quantize_device)
  spans = {
    name: collected[name].detach().to("cpu").contiguous()
    for name in layer_names if name in collected
  }
  unobserved = [name for name in layer_names if name not in spans]
  if not spans:
    raise ValueError("SVDQ calibration observed no candidate layer; run at least one calibration "
                     f"batch through the module. Skipped layers: {context.skipped_reasons}.")

  local_widths: dict[str, int] = {}
  full_widths: dict[str, int] = {}
  for name in spans:
    local_widths[name], full_widths[name] = layer_span_geometry(module, name)
    span = spans[name]
    if span.ndim != 1:
      raise ValueError(f"Calibration produced a {span.ndim}-D span for layer "
                       f"{name or '<root>'!r}.")
    if int(span.numel()) != local_widths[name]:
      raise ValueError(f"Calibration produced a span of {int(span.numel())} entries for layer "
                       f"{name or '<root>'!r}, but its local input width is {local_widths[name]}.")
    if str(span.dtype) != str(expected_span_dtype):
      raise ValueError(f"Calibration collected a {span.dtype} span for layer {name or '<root>'!r},"
                       f" but the resolved span dtype of the run is {expected_span_dtype}.")

  tp_group = _resolve_tp_group(dist, module, layer_names, tp_group_ranks)
  width_kinds = {name: "local" for name in spans}
  if tp_path == "legacy":
    spans = _gather_legacy_spans(dist, spans, local_widths, full_widths, tp_size, group=tp_group)
    width_kinds = {name: "global" for name in spans}
    for name, span in spans.items():
      if int(span.numel()) != full_widths[name]:
        raise ValueError(f"Legacy tensor-parallel span of layer {name or '<root>'!r} has "
                         f"{int(span.numel())} entries, expected full_in_features="
                         f"{full_widths[name]}.")
  elif tp_path == "native":
    _require_replicated_spans_agree(dist, spans, local_widths, full_widths, tp_size, group=tp_group)
  elif world > 1:
    raise ValueError("A topology-free SVDQ calibration sidecar must be produced by a single "
                     f"process, got world_size={world}.")

  directory = Path(os.fspath(output_dir))
  directory.mkdir(parents=True, exist_ok=True)
  rank_file = directory / sidecar_rank_file_name(tp_rank)
  _write_rank_file(rank_file, spans, tp_rank, tp_path)
  rank_payload = {
    "rank": int(tp_rank),
    "rank_file": sidecar_rank_file_name(tp_rank),
    "rank_file_sha256": hashlib.sha256(rank_file.read_bytes()).hexdigest(),
    "layer_names": sorted(spans),
    "layer_shapes": {
      name: {
        "local_in_features": int(local_widths[name]),
        "span_numel": int(span.numel()),
        "span_dtype": str(span.dtype),
        "full_in_features": int(full_widths[name]),
      }
      for name, span in spans.items()
    },
    "layer_digests": {
      name: span_tensor_sha256(span)
      for name, span in spans.items()
    },
  }
  gathered = _all_gather_object(dist, rank_payload, world, group=tp_group)
  rank_files: dict[str, str] = {}
  for index, payload in enumerate(gathered):
    rank_files[str(int(payload["rank"]))] = str(payload["rank_file_sha256"])
  expected_rank_keys = {str(rank) for rank in range(int(tp_size))}
  if set(rank_files) != expected_rank_keys:
    raise ValueError(f"SVDQ calibration sidecar producer gathered rank payloads for "
                     f"{sorted(rank_files)}, expected ranks {sorted(expected_rank_keys)}.")

  layers = _build_sidecar_layers(gathered, width_kinds)

  manifest = {
    "schema_version":
    SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION,
    **_sidecar_quant_type_fields(quantize_config),
    "smooth_strategy":
    "activation",
    "calibrate_precision":
    str(svdq_kwargs.get("calibrate_precision", "low")),
    "math_dtype":
    str(math_dtype),
    "torch_dtype":
    str(torch_dtype),
    "alpha":
    SVDQ_SPAN_ALPHA,
    "tp_path":
    tp_path,
    "tp_size":
    int(tp_size),
    "tp_group_ranks": [int(rank) for rank in tp_group_ranks],
    "source_fingerprint":
    (str(source_fingerprint) if source_fingerprint is not None else _source_signature(module)),
    "layers":
    layers,
    "unobserved_layers":
    list(unobserved),
    "producer_cache_dit_version":
    _cache_dit_version(),
    "rank_files":
    rank_files,
  }
  if tp_rank == 0:
    _write_manifest(directory, manifest)
  if world > 1:
    dist.barrier(group=tp_group)
  return {
    "manifest": str(directory / SVDQ_CALIBRATION_SPANS_MANIFEST),
    "sidecar_dir": str(directory),
    "sidecar_digest": sidecar_manifest_digest(manifest),
    "layer_count": len(layers),
    "unobserved_layers": list(unobserved),
    "tp_path": tp_path,
    "tp_size": int(tp_size),
    "tp_rank": tp_rank,
    "producer_peak_rss_bytes": _peak_rss_bytes(),
  }


def _build_sidecar_layers(
  gathered: Sequence[Mapping[str, Any]],
  width_kinds: Mapping[str, str],
) -> dict[str, Any]:
  """Assemble manifest ``layers`` entries from per-rank payloads.

  Every per-rank ``local_in_features`` / ``span_numel`` / ``span_dtype`` value is read from that
  rank's own payload, never from the writer process's geometry, so uneven row-sharded widths are
  recorded faithfully.

  :param gathered: Per-rank ``rank_payload`` mappings.
  :param width_kinds: ``layer -> span_width_kind`` mapping shared by all ranks.
  :returns: Manifest ``layers`` mapping.
  :raises ValueError: If ranks disagree on observed layer names or full logical widths.
  """

  by_rank = {int(payload["rank"]): payload for payload in gathered}
  reference_names = list(gathered[0]["layer_names"])
  for payload in gathered:
    if list(payload["layer_names"]) != reference_names:
      raise ValueError("SVDQ calibration sidecar producer ranks observed different layer sets: "
                       f"{payload['layer_names']} vs {reference_names}.")
  layers: dict[str, Any] = {}
  for name in reference_names:
    ranks: dict[str, Any] = {}
    full_width: int | None = None
    for rank in sorted(by_rank):
      payload = by_rank[rank]
      shape = _require_mapping(
        _require_mapping(payload.get("layer_shapes"), "layer_shapes").get(name),
        f"layer_shapes[{name!r}]")
      rank_full = int(shape["full_in_features"])
      if full_width is None:
        full_width = rank_full
      elif rank_full != full_width:
        raise ValueError(f"SVDQ calibration sidecar layer {name or '<root>'!r} has rank-dependent "
                         f"full_in_features ({full_width} vs {rank_full} on rank{rank}).")
      ranks[str(rank)] = {
        "local_in_features": int(shape["local_in_features"]),
        "span_numel": int(shape["span_numel"]),
        "span_dtype": str(shape["span_dtype"]),
        "sha256": str(payload["layer_digests"][name]),
      }
    layers[name] = {
      "serialize_prefix": _serialize_prefix(name),
      "span_width_kind": width_kinds[name],
      "full_in_features": int(full_width),
      "ranks": ranks,
    }
  return layers


def _gather_legacy_spans(
  dist: Any,
  spans: Mapping[str, torch.Tensor],
  local_widths: Mapping[str, int],
  full_widths: Mapping[str, int],
  tp_size: int,
  *,
  group: Any = None,
) -> dict[str, torch.Tensor]:
  """Reconstruct the global span of every legacy tensor-parallel layer.

  A legacy row-sharded layer observes the rank-local input slice, so its per-channel spans are
  concatenated in the deterministic rank order the sharding uses (``local_chunk_bounds`` yields
  rank 0, 1, ... order). A layer whose input is replicated observes the full width on every rank,
  so the ranks have to agree on the values.
  """

  gathered: list[Any] = [None] * int(tp_size)
  dist.all_gather_object(gathered, {str(name): span for name, span in spans.items()}, group=group)
  global_spans: dict[str, torch.Tensor] = {}
  for name in spans:
    key = str(name)
    if int(local_widths[name]) != int(full_widths[name]):
      global_spans[name] = torch.cat([payload[key] for payload in gathered], dim=0)
      continue
    reference = gathered[0][key]
    for index, payload in enumerate(gathered):
      if not torch.equal(reference, payload[key]):
        raise ValueError(f"Legacy tensor-parallel rank{index} observed a different activation span "
                         f"for the replicated-input layer {name or '<root>'!r}; calibrate with "
                         "identical inputs on every rank.")
    global_spans[name] = reference
  return global_spans


def _require_replicated_spans_agree(
  dist: Any,
  spans: Mapping[str, torch.Tensor],
  local_widths: Mapping[str, int],
  full_widths: Mapping[str, int],
  tp_size: int,
  *,
  group: Any = None,
) -> None:
  """Reject a native tensor-parallel sidecar whose full-width layer spans disagree per rank."""

  replicated = [name for name in spans if int(local_widths[name]) == int(full_widths[name])]
  if not replicated or int(tp_size) < 2 or not dist.is_initialized():
    return
  payload = {str(name): span_tensor_sha256(spans[name]) for name in replicated}
  gathered: list[Any] = [None] * int(tp_size)
  dist.all_gather_object(gathered, payload, group=group)
  for name in replicated:
    digests = {payload[str(name)]} | {item[str(name)] for item in gathered}
    if len(digests) != 1:
      raise ValueError(f"Native tensor-parallel ranks observed different activation spans for the "
                       f"replicated-input layer {name or '<root>'!r}; calibrate with identical "
                       "inputs on every rank.")


def _all_gather_object(dist: Any, payload: Any, world: int, group: Any = None) -> list[Any]:
  if dist is None or not dist.is_initialized() or int(world) < 2:
    return [payload]
  gathered: list[Any] = [None] * int(world)
  dist.all_gather_object(gathered, payload, group=group)
  return gathered


def _serialize_prefix(layer_name: str) -> str:
  from .ptq import _serialize_layer_name

  return _serialize_layer_name(layer_name)


def _write_rank_file(path: Path, spans: Mapping[str, torch.Tensor], tp_rank: int,
                     tp_path: str) -> None:
  from safetensors.torch import save_file

  payload = {_serialize_prefix(name): span.contiguous() for name, span in spans.items()}
  staging = path.with_name(f".{path.name}.{os.getpid()}.partial")
  save_file(
    payload,
    str(staging),
    metadata={
      _SPAN_TENSOR_METADATA_KEY:
      json.dumps(
        {
          "schema_version": SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION,
          "tp_rank": int(tp_rank),
          "tp_path": str(tp_path),
        },
        sort_keys=True,
        separators=(",", ":"),
      ),
    },
  )
  os.replace(staging, path)


def _write_manifest(directory: Path, manifest: Mapping[str, Any]) -> None:
  path = directory / SVDQ_CALIBRATION_SPANS_MANIFEST
  staging = path.with_name(f".{path.name}.{os.getpid()}.partial")
  staging.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  os.replace(staging, path)


def _cache_dit_version() -> str:
  from ... import __version__

  return str(__version__)


def _peak_rss_bytes() -> int | None:
  try:
    import resource
  except ImportError:
    return None
  return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _check_sidecar_width_contract(
  manifest: Mapping[str, Any],
  layer_name: str,
  entry: Mapping[str, Any],
  tp_path: str,
  local_width: int,
  full_width: int,
) -> None:
  label = layer_name or "<root>"
  width_kind = str(entry["span_width_kind"])
  if width_kind == "global" and tp_path != "legacy":
    raise ValueError(f"SVDQ calibration sidecar layer {label!r} records a global span, but the "
                     f"{str(tp_path)!r} topology observes rank-local spans.")
  if width_kind == "local" and tp_path == "legacy" and int(local_width) != int(full_width):
    raise ValueError(f"SVDQ calibration sidecar layer {label!r} records a local span, but a legacy"
                     " tensor-parallel row-sharded layer needs a global span; rebuild the sidecar "
                     "under the legacy topology.")


def preflight_streaming_svdq_sidecar(
  sidecar_dir: str | os.PathLike[str],
  quantize_config: Any,
  *,
  layers: Sequence[tuple[str, int, int]],
  tp_path: str,
  tp_size: int,
  tp_group_ranks: Sequence[int],
  tp_rank: int = 0,
  device: torch.device | str | None = None,
  manifest: Mapping[str, Any] | None = None,
) -> str:
  """Validate a sidecar against a streaming conversion and return its content digest.

  A streamed layer is quantized from one rank-local weight slice, so it needs a rank-local span:
  the preflight rejects a global-width sidecar, a sidecar built for another topology and any target
  layer the calibration never observed, all before the conversion writes a single tensor.

  :param sidecar_dir: Sidecar directory path.
  :param quantize_config: SVDQ PTQ config of the conversion.
  :param layers: ``(layer, local_in_features, full_in_features)`` of every streaming SVDQ job.
  :param tp_path: Topology path of the conversion.
  :param tp_size: Tensor-parallel size of the conversion.
  :param tp_group_ranks: Ordered global ranks of the conversion's tensor-parallel group.
  :param tp_rank: Position of this rank inside the topology.
  :param device: Conversion device, used to resolve the expected span dtypes.
  :param manifest: Already loaded and structurally validated manifest to check, avoiding a second
    read from disk; defaults to loading it from ``sidecar_dir``.
  :returns: The sidecar content digest to bind into the journal and the manifest.
  :raises ValueError: If the sidecar disagrees with the conversion or misses a target layer.
  """

  if manifest is None:
    manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
  else:
    manifest = _require_mapping(manifest, "manifest")
  validate_svdq_sidecar_manifest(manifest,
                                 quantize_config,
                                 tp_path=tp_path,
                                 tp_size=tp_size,
                                 tp_group_ranks=tp_group_ranks,
                                 device=device)
  if not 0 <= int(tp_rank) < int(tp_size):
    raise ValueError(f"tp_rank={int(tp_rank)} is outside tp_size={int(tp_size)}.")
  for layer_name, local_in_features, full_in_features in layers:
    entry = sidecar_layer_metadata(manifest, layer_name)
    label = layer_name or "<root>"
    if str(entry["span_width_kind"]) != "local":
      raise ValueError(
        f"SVDQ calibration sidecar layer {label!r} records a "
        f"{str(entry['span_width_kind'])!r} span, but streaming conversion quantizes "
        "each rank-local weight slice from a local span.")
    if int(entry["full_in_features"]) != int(full_in_features):
      raise ValueError(f"SVDQ calibration sidecar layer {label!r} covers full_in_features="
                       f"{int(entry['full_in_features'])}, but the streaming layer records "
                       f"{int(full_in_features)}.")
    rank_entry = _require_mapping(
      _require_mapping(entry["ranks"], f"layers[{label!r}].ranks").get(str(int(tp_rank))),
      f"layers[{label!r}].ranks[{int(tp_rank)!r}]")
    if int(rank_entry["local_in_features"]) != int(local_in_features):
      raise ValueError(f"SVDQ calibration sidecar layer {label!r} rank{int(tp_rank)} observes "
                       f"local_in_features={int(rank_entry['local_in_features'])}, but the "
                       f"streaming layer is {int(local_in_features)} wide.")
    if int(rank_entry["span_numel"]) != int(local_in_features):
      raise ValueError(f"SVDQ calibration sidecar layer {label!r} rank{int(tp_rank)} stores a span "
                       f"of {int(rank_entry['span_numel'])} entries, but the streaming layer is "
                       f"{int(local_in_features)} wide.")
  return sidecar_manifest_digest(manifest)


def resolve_svdq_sidecar_spans(
  module: nn.Module,
  quantize_config: Any,
  candidate_layer_names: Sequence[str],
) -> dict[str, torch.Tensor]:
  """Load and validate the spans an online SVDQ PTQ run consumes from a sidecar.

  The manifest is validated against the run first (quant type, rank, smooth strategy, calibration
  precision and dtypes, then the topology detected on this module), then every candidate layer is
  resolved and verified. Because the whole candidate set is validated before the first layer is
  quantized, a bad sidecar can never leave a half-quantized model behind, and a candidate that
  calibration never observed fails closed instead of being silently skipped the way the hook path
  skips it.

  :param module: Module holding the candidate layers.
  :param quantize_config: SVDQ PTQ config whose ``calibration_spans_path`` names the sidecar.
  :param candidate_layer_names: Candidate layer names of the run.
  :returns: ``layer -> verified 1-D CPU span`` for every candidate layer.
  :raises ValueError: If the sidecar disagrees with the run or misses a candidate layer.
  """

  import torch.distributed as dist

  svdq_kwargs = quantize_config.get_svdq_kwargs()
  sidecar_dir = svdq_kwargs.get("calibration_spans_path")
  if sidecar_dir is None:
    raise ValueError("calibration_spans_path is not set on this SVDQ PTQ config.")
  tp_path, tp_size, tp_group_ranks = resolve_svdq_span_topology(module, candidate_layer_names)
  manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
  validate_svdq_sidecar_manifest(manifest,
                                 quantize_config,
                                 tp_path=tp_path,
                                 tp_size=tp_size,
                                 tp_group_ranks=tp_group_ranks,
                                 module=module)
  tp_rank, world = _tp_rank_and_world(dist, tp_group_ranks)
  if world != tp_size:
    raise ValueError(f"SVDQ PTQ sidecar consumption runs on {world} rank(s), but the sidecar "
                     f"topology has tp_size={tp_size}.")
  loaded = load_svdq_sidecar_spans(sidecar_dir, tp_rank=tp_rank, manifest=manifest)
  resolved: dict[str, torch.Tensor] = {}
  for name in candidate_layer_names:
    entry = sidecar_layer_metadata(manifest, name)
    local_width, full_width = layer_span_geometry(module, name)
    _check_sidecar_width_contract(manifest, name, entry, tp_path, local_width, full_width)
    resolved[name] = _verify_layer_tensor(
      name,
      entry,
      tp_rank,
      loaded[name],
      expected_local_in_features=local_width,
      expected_full_in_features=full_width,
    )
  return resolved


__all__ = [
  "SVDQ_CALIBRATION_SPANS_MANIFEST",
  "SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION",
  "SVDQ_SPAN_ALPHA",
  "SVDQ_SPAN_TP_PATHS",
  "build_svdq_calibration_spans",
  "calibration_spans_sha256",
  "canonical_digest",
  "canonical_sidecar_manifest_sha256",
  "layer_span_geometry",
  "load_svdq_calibration_span",
  "load_svdq_calibration_spans_manifest",
  "load_svdq_sidecar_spans",
  "preflight_streaming_svdq_sidecar",
  "resolve_svdq_sidecar_spans",
  "resolve_svdq_span_dtypes",
  "resolve_svdq_span_topology",
  "sidecar_layer_metadata",
  "sidecar_manifest_digest",
  "sidecar_rank_file_name",
  "span_tensor_sha256",
  "validate_svdq_calibration_spans_dir",
  "validate_svdq_sidecar_manifest",
]
