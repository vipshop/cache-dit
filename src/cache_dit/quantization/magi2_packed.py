"""Packed FlashInfer NVFP4 expert protocol for the formal 482B MAGI-2 MoE.

Schema and provenance follow the fixed FlashInfer PR #11229 source
(``flashinfer.fused_moe.multi_head_latent_moe``, source commit
``0b0eb3a696ddc98a9908c512341403d138f82721``): ``prepare_weights(..., backend="auto",
quantization="nvfp4")`` at ``(H,E,D,I)=(2,256,512,2048)`` yields one BF16 ``router3`` tensor
``[3,2,256,512]``, five expert tensors and an FP32 ``[2,256]`` expert bias.

Provenance is pinned by a whole-directory manifest of the 27 ``*.py`` files under
``flashinfer/fused_moe/multi_head_latent_moe`` (per-file sha256 plus a sorted directory digest).
Validation compares **installed actual -> code constants -> manifest**; the manifest is never
authoritative. The manifest carries the full file map so a tampered file or duplicate installation
fails closed at load time, not at the first forward.

``from_packed`` registers non-persistent buffers on a packed-mode
:class:`~cache_dit.models.pipelines.magi2.formal_layers.Magi2FormalMultiHeadMoE` shell, rebuilds
the FlashInfer packed object without calling ``prepare_weights`` or allocating BF16 expert banks,
and sets a readiness flag because the packed shell's ``state_dict()`` is empty by design.
"""

import copy
import functools
import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import torch
import torch.nn as nn

__all__ = [
  "MAGI2_FLASHINFER_DIR_DIGEST",
  "MAGI2_FLASHINFER_FILES",
  "MAGI2_FLASHINFER_SOURCE_COMMIT",
  "MAGI2_FLASHINFER_VERSION",
  "MAGI2_PACKED_ARCH",
  "MAGI2_PACKED_BACKEND",
  "MAGI2_PACKED_CLASS_REF",
  "MAGI2_PACKED_EXPERT_NAMES",
  "MAGI2_PACKED_FORMAT_VERSION",
  "MAGI2_PACKED_PAYLOAD_KEYS",
  "MAGI2_PACKED_SERIALIZATION",
  "apply_packed_to_module",
  "assert_packed_ready",
  "build_magi2_packed_component_block",
  "build_magi2_packed_entry",
  "build_packed_weights",
  "from_packed",
  "installed_flashinfer_provenance",
  "load_magi2_packed_artifact",
  "load_magi2_packed_tensors",
  "magi2_packed_expert_layout",
  "pack_sm120_nvfp4_experts",
  "payload_from_module",
  "run_packed_experts",
  "save_magi2_packed_tensors",
  "validate_flashinfer_provenance",
  "validate_magi2_arch",
  "validate_magi2_packed_component_block",
  "validate_magi2_packed_entry",
  "validate_magi2_packed_tensors",
]

MAGI2_PACKED_SERIALIZATION = "magi2_flashinfer_nvfp4"
MAGI2_PACKED_FORMAT_VERSION = 1
MAGI2_PACKED_CLASS_REF = ("flashinfer.fused_moe.multi_head_latent_moe.api:"
                          "MultiHeadLatentMoEWeights")
MAGI2_PACKED_BACKEND = "sm120"
MAGI2_PACKED_QUANTIZATION = "nvfp4"
MAGI2_PACKED_ARCH = "sm120"
MAGI2_PACKED_INTER = 2048
MAGI2_PACKED_NUM_HEADS = 16
MAGI2_PACKED_LOCAL_HEADS = 2
MAGI2_PACKED_NUM_EXPERTS = 256
MAGI2_PACKED_D_HEAD = 512
MAGI2_PACKED_D_EXPERT = 2048
MAGI2_PACKED_TOP_K = 8
MAGI2_PACKED_ROUTE_SCALE = 5.16
MAGI2_PACKED_NORM_EPS = 1e-12
MAGI2_PACKED_SWIGLU_ALPHA = 1.702
MAGI2_PACKED_SWIGLU_LIMIT = 7.0
MAGI2_PACKED_TP_SIZE = 8
MAGI2_PACKED_SP_SIZE = 1

MAGI2_FLASHINFER_VERSION = "0.7.8"
MAGI2_FLASHINFER_SOURCE_COMMIT = "0b0eb3a696ddc98a9908c512341403d138f82721"
MAGI2_FLASHINFER_DIR_DIGEST = "6548778c97b062f6c93972c9a6bccfcabbe59a6338f3d0b3a1fafccce06c45eb"
MAGI2_FLASHINFER_FILES = {
  "__init__.py": "d2c3494b782247556c7e058a2056628f3447a159d7e19e36190df46569e81d85",
  "_combine_cute.py": "ae4a6fa7159091df00474642013622d400afffb838476f853ff97ce4999af79f",
  "_fp8.py": "d1ae44fcefbcdd2c7380324f8ac74256441feaf4c7941f5cb43199915670c2ce",
  "_fp8_2cta.py": "3624e4a5c0aff655f172e203ff2deeda5ba5e076ac812bcbc262a22b941d34d0",
  "_fp8_2cta_cu.py": "ea694828a4c1695b92a7fea87c66854fbd84a88520ee1ae07d18acf1745537fb",
  "_fp8_2cta_launch.py": "9e4329cba8dc5caf82fb7c9235deb4079d223a390aada3bdcd68dd1292c3dd79",
  "_layout.py": "476596ef419c1c6d47362689c42331bf9cdb32b4c5634fbc5db6585bf8f66203",
  "_mxfp8.py": "727ce3587cfe050cb8a48d673ad74f515dcc984c33158ea03e535960e089da9f",
  "_nvfp4.py": "fc6d35c774ed97e71f5caec8d65c8db8c5a1df70b3e05bd12f8bd070dc4df50d",
  "_pipeline.py": "53636f2a61768b656a491c625f521535c5a468f64ef721cc77e9b43125509a10",
  "_plan_cute.py": "deb76e3eb76c7f4f44eca86e0d3ded199f5f9e037928c13870745e15929f0479",
  "_route_cute.py": "85f06d03d81a74f88cce8015ca3758dd56f2142219369c7ca862a3c39b1f8cc0",
  "_route_cute_sm100.py": "86b80b124c555e37c7d2898e8bd4bdbb5f7224c19defc1f0df10844605e25d2b",
  "_route_cute_sm90.py": "6aad70b5dde7f770f1628baa0047e54217653a2eee4bd4ac42e3d80cc2762cdd",
  "_sm100.py": "0b83d02346be9342ca930858a3eb2bc8773d632e731ba49aa0b486f716a4ce0a",
  "_sm100_fused.py": "046f25f918a1b957a5b40929c07b9fd9f16d720333f573ba58c413503b334593",
  "_sm100_gemm.py": "d471dfacde2f8994e800aee104c7ed500794975ca0934b50fb9f3cdc4d6e38c5",
  "_sm100_gemm2cta.py": "e4e872add43efe465d045b6d2c6a335ccd75585f7086860457cee6f066703d8c",
  "_sm100_locality.py": "9bcdc61395d85068c2d91222c726274140e56d00a4f8f34142ad32bd6b811c15",
  "_sm120.py": "17a9c38b2e61a243183af4f83afb3b8aa543c2bc290b564b7c4cccb8e150b86e",
  "_sm120_bf16_l2.py": "fc3ebc70100a4da6d38fc5f7a514c8541f5be27ee262926c1335b7a43a3c9004",
  "_sm120_d512.py": "b21354965a92325a93b70909b62809d6c285f353be427803451eb843e16dd8b3",
  "_sm120_fp8.py": "5cce8f1fa770128c845d45bc993633a2543bc71d34776981550ca96ec6a22726",
  "_sm120_nvfp4.py": "2e1a7e1338ea1fd6b6d3861fd4346cf26e8734da2674a3493699d5ded588186d",
  "_sm90.py": "95babb69ca67a2bd20f471a873b6f24dff02b50d0a0e3fd894a3bedb1c2cfd73",
  "_sm90_kernels.py": "2629e09c00bd84688ba5dacc22264e0076c79e1712a29d8a568286395318e241",
  "api.py": "1defaf49bfe43170d2e84d515c2210bdf802c2158b66dc9c7e07efa4de1a5664",
}

MAGI2_PACKED_EXPERT_NAMES = (
  "gate_up_codes",
  "gate_up_scales",
  "down_codes",
  "down_scales",
  "gate_bound",
)
MAGI2_PACKED_PAYLOAD_KEYS = ("router3", "bias", "expert_0", "expert_1", "expert_2", "expert_3",
                             "expert_4")

_MULTI_HEAD_PACKAGE = "flashinfer.fused_moe.multi_head_latent_moe"


def magi2_packed_expert_layout() -> Tuple[Tuple[str, Tuple[int, ...], torch.dtype], ...]:
  """Return the fixed five-tensor SM120 NVFP4 expert layout.

  Mirrors ``quantized_layout("sm120", "nvfp4", gate_bound=True)`` of the fixed FlashInfer source
  without importing FlashInfer.

  :returns: ``(name, shape, dtype)`` tuple in prepared tensor order.
  """

  groups = MAGI2_PACKED_LOCAL_HEADS * MAGI2_PACKED_NUM_EXPERTS
  dim, inter = MAGI2_PACKED_D_HEAD, MAGI2_PACKED_D_EXPERT
  layout = []
  for name, rows, width in (("gate_up", 2 * inter, dim), ("down", dim, inter)):
    layout.append((f"{name}_codes", (groups * rows, width // 2), torch.uint8))
    layout.append((
      f"{name}_scales",
      (groups * rows // 128, width // (16 * 4), 32, 4, 4),
      torch.float8_e4m3fn,
    ))
  layout.append(("gate_bound", (1, ), torch.float32))
  return tuple(layout)


def _dtype_name(dtype: torch.dtype) -> str:
  """Return the canonical string form of a torch dtype."""

  return str(dtype)


def _resolve_dtype(name: Any) -> torch.dtype:
  """Resolve a canonical dtype string back to a torch dtype."""

  if isinstance(name, torch.dtype):
    return name
  if not isinstance(name, str):
    raise ValueError(f"unsupported dtype value {name!r}")
  dtype = getattr(torch, name.removeprefix("torch."), None)
  if not isinstance(dtype, torch.dtype):
    raise ValueError(f"unsupported dtype string {name!r}")
  return dtype


def _compute_directory_provenance(package_dir) -> Tuple[str, Dict[str, str]]:
  """Hash every ``*.py`` file under a package directory.

  :param package_dir: Directory holding the ``multi_head_latent_moe`` package sources.
  :returns: ``(directory_digest, files)`` with sorted relative names and per-file sha256.
  :raises ValueError: When the directory is missing or holds no Python files.
  """

  root = Path(package_dir)
  if not root.is_dir():
    raise ValueError(f"FlashInfer multi_head_latent_moe package dir not found: {root}")
  names = sorted(path.relative_to(root).as_posix() for path in root.rglob("*.py"))
  if not names:
    raise ValueError(f"FlashInfer multi_head_latent_moe package dir {root} has no *.py files")
  total = hashlib.sha256()
  files: Dict[str, str] = {}
  for name in names:
    digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
    files[name] = digest
    total.update(name.encode())
    total.update(b"\0")
    total.update(digest.encode())
    total.update(b"\n")
  return total.hexdigest(), files


def _locate_installed_multi_head_latent_moe_dir() -> Path:
  """Locate the imported ``multi_head_latent_moe`` package directory safely.

  ``flashinfer.fused_moe`` re-exports a function with the same name as the package, so the
  package is located through its ``api`` submodule and cross-checked against the imported package
  module and the ``flashinfer`` root to catch duplicate installations.

  :returns: Resolved package directory of the imported FlashInfer build.
  :raises ValueError: When the API is missing or imports disagree on the installation root.
  """

  try:
    import flashinfer
    from flashinfer.fused_moe.multi_head_latent_moe import api as multi_head_api
  except (ImportError, AttributeError) as exc:
    raise ValueError(
      "FlashInfer with the multi_head_latent_moe API is required for packed MAGI-2 experts"
    ) from exc
  package_module = importlib.import_module(_MULTI_HEAD_PACKAGE)
  api_file = Path(multi_head_api.__file__).resolve()
  package_dir = api_file.parent
  package_init = Path(package_module.__file__).resolve()
  if package_init.parent != package_dir:
    raise ValueError(f"multi_head_latent_moe is split across {package_dir} and "
                     f"{package_init.parent}")
  flashinfer_root = Path(flashinfer.__file__).resolve().parent
  expected_dir = (flashinfer_root / "fused_moe" / "multi_head_latent_moe").resolve()
  if package_dir != expected_dir:
    raise ValueError(f"multi_head_latent_moe package dir {package_dir} does not belong to the "
                     f"imported flashinfer installation {flashinfer_root} (duplicate install?)")
  try:
    import flashinfer.version as flashinfer_version
  except ImportError as exc:
    raise ValueError(
      "flashinfer.version is unavailable; cannot verify the FlashInfer build") from exc
  if not Path(flashinfer_version.__file__).resolve().is_relative_to(flashinfer_root):
    raise ValueError("flashinfer.version resolves outside the imported flashinfer installation")
  return package_dir


@functools.cache
def _installed_flashinfer_provenance_cached() -> Dict[str, Any]:
  """Read and cache the private, mutable provenance snapshot."""

  try:
    import flashinfer
  except ImportError as exc:
    raise ValueError("flashinfer is not importable") from exc
  package_dir = _locate_installed_multi_head_latent_moe_dir()
  digest, files = _compute_directory_provenance(package_dir)
  version = getattr(flashinfer, "__version__", None)
  if not isinstance(version, str) or not version:
    raise ValueError("flashinfer.__version__ is unavailable")
  return {
    "flashinfer_version": version,
    "directory_digest": digest,
    "directory_files": files,
    "installed_package": str(Path(flashinfer.__file__).resolve().parent),
    "installed_api_file": str(package_dir / "api.py"),
  }


def installed_flashinfer_provenance() -> Dict[str, Any]:
  """Return an isolated copy of the imported FlashInfer build's cached provenance.

  :returns: Fresh mapping with ``flashinfer_version``, ``directory_digest``, ``directory_files``,
    ``installed_package`` and ``installed_api_file``. Mutating it cannot poison the cache.
  :raises ValueError: When the package is missing or its files cannot be hashed.
  """

  return copy.deepcopy(_installed_flashinfer_provenance_cached())


installed_flashinfer_provenance.cache_clear = _installed_flashinfer_provenance_cached.cache_clear
installed_flashinfer_provenance.cache_info = _installed_flashinfer_provenance_cached.cache_info


def _normalize_flashinfer_block(block: Mapping[str, Any]) -> Dict[str, Any]:
  """Normalize the accepted FlashInfer manifest key spellings.

  :param block: Manifest ``flashinfer`` mapping.
  :returns: Dict with ``flashinfer_version``, ``source_commit``, ``directory_digest`` and
    optional ``directory_files``.
  """

  if not isinstance(block, Mapping):
    raise ValueError("manifest flashinfer block must be a mapping")
  version = block.get("flashinfer_version", block.get("version"))
  files = block.get("directory_files", block.get("files"))
  normalized = {
    "flashinfer_version": version,
    "source_commit": block.get("source_commit"),
    "directory_digest": block.get("directory_digest"),
  }
  if files is not None:
    normalized["directory_files"] = {str(key): str(value) for key, value in dict(files).items()}
  return normalized


def validate_flashinfer_provenance(provenance: Mapping[str, Any]) -> None:
  """Validate an observed FlashInfer provenance against the code constants.

  :param provenance: Mapping returned by :func:`installed_flashinfer_provenance` (or a fabricated
    mapping in tests).
  :raises ValueError: When the version, directory digest or any per-file hash differs.
  """

  if not isinstance(provenance, Mapping):
    raise ValueError("FlashInfer provenance must be a mapping")
  version = provenance.get("flashinfer_version", provenance.get("version"))
  if version != MAGI2_FLASHINFER_VERSION:
    raise ValueError(f"FlashInfer version mismatch: expected {MAGI2_FLASHINFER_VERSION}, got "
                     f"{version!r}")
  commit = provenance.get("source_commit")
  if commit is not None and commit != MAGI2_FLASHINFER_SOURCE_COMMIT:
    raise ValueError(f"FlashInfer source commit mismatch: expected "
                     f"{MAGI2_FLASHINFER_SOURCE_COMMIT}, got {commit!r}")
  digest = provenance.get("directory_digest")
  if digest != MAGI2_FLASHINFER_DIR_DIGEST:
    raise ValueError(f"FlashInfer multi_head_latent_moe directory digest mismatch: expected "
                     f"{MAGI2_FLASHINFER_DIR_DIGEST}, got {digest!r}")
  files = provenance.get("directory_files", provenance.get("files"))
  if not isinstance(files, Mapping):
    raise ValueError("FlashInfer provenance is missing its per-file hash map")
  normalized = {str(key): str(value) for key, value in files.items()}
  if normalized != MAGI2_FLASHINFER_FILES:
    missing = sorted(set(MAGI2_FLASHINFER_FILES) - set(normalized))
    extra = sorted(set(normalized) - set(MAGI2_FLASHINFER_FILES))
    changed = sorted(name for name in set(normalized) & set(MAGI2_FLASHINFER_FILES)
                     if normalized[name] != MAGI2_FLASHINFER_FILES[name])
    raise ValueError(f"FlashInfer multi_head_latent_moe files mismatch (missing={missing[:4]}, "
                     f"extra={extra[:4]}, changed={changed[:4]})")


def _validate_flashinfer_manifest_block(block: Mapping[str, Any],
                                        *,
                                        observed: Mapping[str, Any] = None,
                                        require_files: bool = True) -> None:
  """Validate a manifest FlashInfer block against code constants and optional observed build."""

  normalized = _normalize_flashinfer_block(block)
  if normalized["source_commit"] != MAGI2_FLASHINFER_SOURCE_COMMIT:
    raise ValueError(f"manifest source_commit mismatch: expected "
                     f"{MAGI2_FLASHINFER_SOURCE_COMMIT}, got "
                     f"{normalized['source_commit']!r}")
  if normalized["flashinfer_version"] != MAGI2_FLASHINFER_VERSION:
    raise ValueError(f"manifest FlashInfer version mismatch: expected "
                     f"{MAGI2_FLASHINFER_VERSION}, got {normalized['flashinfer_version']!r}")
  if normalized["directory_digest"] != MAGI2_FLASHINFER_DIR_DIGEST:
    raise ValueError(f"manifest FlashInfer directory digest mismatch: expected "
                     f"{MAGI2_FLASHINFER_DIR_DIGEST}, got "
                     f"{normalized['directory_digest']!r}")
  files = normalized.get("directory_files")
  if files is None:
    if require_files:
      raise ValueError("manifest flashinfer block is missing its per-file directory_files map")
  elif files != MAGI2_FLASHINFER_FILES:
    raise ValueError("manifest flashinfer directory_files do not match the pinned build")
  if observed is not None:
    validate_flashinfer_provenance(observed)
    if normalized["flashinfer_version"] != observed.get("flashinfer_version"):
      raise ValueError("manifest FlashInfer version differs from the installed build")
    if normalized["directory_digest"] != observed.get("directory_digest"):
      raise ValueError("manifest FlashInfer directory digest differs from the installed build")
    if files is not None and files != {
        str(key): str(value)
        for key, value in dict(observed.get("directory_files") or {}).items()
    }:
      raise ValueError("manifest FlashInfer files differ from the installed build")


def _packed_tensor_specs() -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
  """Return the expected payload tensor shapes and dtypes."""

  specs = {
    "router3":
    ((3, MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS, MAGI2_PACKED_D_HEAD), torch.bfloat16),
    "bias": ((MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS), torch.float32),
  }
  for index, (_, shape, dtype) in enumerate(magi2_packed_expert_layout()):
    specs[f"expert_{index}"] = (shape, dtype)
  return specs


def build_magi2_packed_entry(*,
                             layer_path: str = None,
                             layer_index: int = None,
                             tp_size: int = 8,
                             tp_rank: int = 0,
                             sp_size: int = 1,
                             weight_file: str = None,
                             weight_sha256: str = None,
                             weight_bytes: int = None,
                             source: Mapping[str, Any] = None) -> Dict[str, Any]:
  """Build a complete standalone packed manifest entry for one formal MoE layer.

  :param layer_path: Optional module path (``block.layers.<i>.mlp.moe_mlp``).
  :param layer_index: Optional layer index recorded in ``source.layer``.
  :param tp_size: Tensor-parallel degree (first release: 8).
  :param tp_rank: Tensor-parallel rank in ``[0, tp_size)``.
  :param sp_size: Sequence-parallel degree (must be 1).
  :param weight_file: Optional safetensors filename holding the packed payload.
  :param weight_sha256: Optional sha256 of the weight file.
  :param weight_bytes: Optional byte size of the weight file.
  :param source: Optional provenance mapping recorded verbatim.
  :returns: JSON-safe layer manifest matching the fixed packed schema.
  :raises NotImplementedError: For ``tp_size != 8`` or ``sp_size != 1``.
  """

  if tp_size != MAGI2_PACKED_TP_SIZE or sp_size != MAGI2_PACKED_SP_SIZE:
    raise NotImplementedError(f"packed MAGI-2 experts require tp=8, sp=1; got tp={tp_size}, "
                              f"sp={sp_size}")
  if not 0 <= tp_rank < MAGI2_PACKED_TP_SIZE:
    raise ValueError(f"tp_rank {tp_rank} outside [0, {MAGI2_PACKED_TP_SIZE})")
  if layer_index is not None and not 0 <= int(layer_index) < 40:
    raise ValueError(f"layer_index {layer_index} outside [0, 40)")
  layout = magi2_packed_expert_layout()
  local_experts = MAGI2_PACKED_LOCAL_HEADS * MAGI2_PACKED_NUM_EXPERTS
  head_start = tp_rank * MAGI2_PACKED_LOCAL_HEADS
  entry = {
    "format_version": MAGI2_PACKED_FORMAT_VERSION,
    "serialization": MAGI2_PACKED_SERIALIZATION,
    "arch": MAGI2_PACKED_ARCH,
    "packed": {
      "class":
      MAGI2_PACKED_CLASS_REF,
      "backend":
      MAGI2_PACKED_BACKEND,
      "inter":
      MAGI2_PACKED_INTER,
      "paired":
      False,
      "quantization":
      MAGI2_PACKED_QUANTIZATION,
      "localized_experts":
      None,
      "router3": {
        "shape": [3, MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS, MAGI2_PACKED_D_HEAD],
        "dtype": _dtype_name(torch.bfloat16),
      },
      "experts": [{
        "shape": list(shape),
        "dtype": _dtype_name(dtype),
        "bytes": int(math.prod(shape) * torch.empty(0, dtype=dtype).element_size()),
      } for _, shape, dtype in layout],
      "bias": {
        "shape": [MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS],
        "dtype": _dtype_name(torch.float32),
      },
    },
    "geometry": {
      "heads": MAGI2_PACKED_LOCAL_HEADS,
      "experts": MAGI2_PACKED_NUM_EXPERTS,
      "dim": MAGI2_PACKED_D_HEAD,
      "inter": MAGI2_PACKED_INTER,
      "top_k": MAGI2_PACKED_TOP_K,
      "num_heads": MAGI2_PACKED_NUM_HEADS,
      "num_experts": MAGI2_PACKED_NUM_EXPERTS,
      "local_heads": MAGI2_PACKED_LOCAL_HEADS,
      "head_start": head_start,
      "head_stop": head_start + MAGI2_PACKED_LOCAL_HEADS,
      "local_experts": local_experts,
      "d_head": MAGI2_PACKED_D_HEAD,
      "d_expert": MAGI2_PACKED_D_EXPERT,
      "tp_size": MAGI2_PACKED_TP_SIZE,
      "tp_rank": tp_rank,
      "sp_size": MAGI2_PACKED_SP_SIZE,
    },
    "route_scale": MAGI2_PACKED_ROUTE_SCALE,
    "norm_eps": MAGI2_PACKED_NORM_EPS,
    "swiglu_alpha": MAGI2_PACKED_SWIGLU_ALPHA,
    "swiglu_limit": MAGI2_PACKED_SWIGLU_LIMIT,
    "flashinfer": {
      "source_commit": MAGI2_FLASHINFER_SOURCE_COMMIT,
      "flashinfer_version": MAGI2_FLASHINFER_VERSION,
      "directory_digest": MAGI2_FLASHINFER_DIR_DIGEST,
      "directory_files": dict(MAGI2_FLASHINFER_FILES),
    },
  }
  if layer_path is not None:
    entry["layer_path"] = str(layer_path)
  if layer_index is not None or source is not None:
    recorded_source = dict(source or {})
    if layer_index is not None:
      recorded_source.setdefault("layer", int(layer_index))
    recorded_source.setdefault("rank", int(tp_rank))
    recorded_source.setdefault("rows", [
      head_start * MAGI2_PACKED_NUM_EXPERTS,
      (head_start + MAGI2_PACKED_LOCAL_HEADS) * MAGI2_PACKED_NUM_EXPERTS
    ])
    entry["source"] = recorded_source
  if weight_file is not None:
    entry["weight_file"] = str(weight_file)
  if weight_sha256 is not None:
    entry["weight_sha256"] = str(weight_sha256)
  if weight_bytes is not None:
    entry["weight_bytes"] = int(weight_bytes)
  return entry


def _check_number(value: Any, expected: float, name: str) -> None:
  """Require an exactly matching finite numeric constant."""

  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"{name} must be a number, got {value!r}")
  if float(value) != float(expected):
    raise ValueError(f"{name} mismatch: expected {expected}, got {value!r}")


def _entry_geometry(entry: Mapping[str, Any]) -> Dict[str, int]:
  """Validate and normalize the geometry fields of a packed entry.

  :param entry: Packed layer manifest (standalone artifact shape or canonical builder shape).
  :returns: Canonical geometry dict with local/global head and rank fields.
  :raises ValueError: On any geometry mismatch.
  """

  geometry = entry.get("geometry")
  if not isinstance(geometry, Mapping):
    raise ValueError("packed entry is missing its geometry mapping")

  def _paired(name: str, alias: str, expected: int, *, required: bool = True) -> int:
    present = [key for key in (name, alias) if geometry.get(key) is not None]
    if not present:
      if required:
        raise ValueError(f"packed entry geometry is missing {name}")
      return expected
    for key in present:
      if geometry[key] != expected:
        raise ValueError(f"packed entry {key} must be {expected}, got {geometry[key]!r}")
    return expected

  local_heads = _paired("local_heads", "heads", MAGI2_PACKED_LOCAL_HEADS)
  num_experts = _paired("num_experts", "experts", MAGI2_PACKED_NUM_EXPERTS)
  _paired("d_head", "dim", MAGI2_PACKED_D_HEAD)
  _paired("d_expert", "inter", MAGI2_PACKED_D_EXPERT, required=False)
  if geometry.get("num_heads") is not None and geometry["num_heads"] != MAGI2_PACKED_NUM_HEADS:
    raise ValueError(f"packed entry num_heads must be {MAGI2_PACKED_NUM_HEADS}, got "
                     f"{geometry['num_heads']!r}")
  local_experts = local_heads * num_experts
  if geometry.get("local_experts") is not None and geometry["local_experts"] != local_experts:
    raise ValueError(f"packed entry local_experts must be {local_experts}, got "
                     f"{geometry['local_experts']!r}")
  top_k = geometry.get("top_k")
  if top_k != MAGI2_PACKED_TOP_K:
    raise ValueError(f"packed entry top_k must be {MAGI2_PACKED_TOP_K}, got {top_k!r}")
  tp_size = geometry.get("tp_size", MAGI2_PACKED_NUM_HEADS // MAGI2_PACKED_LOCAL_HEADS)
  if tp_size != MAGI2_PACKED_TP_SIZE:
    raise ValueError(f"packed entry tp_size must be {MAGI2_PACKED_TP_SIZE}, got {tp_size!r}")
  sp_size = geometry.get("sp_size", MAGI2_PACKED_SP_SIZE)
  if sp_size != MAGI2_PACKED_SP_SIZE:
    raise ValueError(f"packed entry sp_size must be {MAGI2_PACKED_SP_SIZE}, got {sp_size!r}")
  source = entry.get("source") if isinstance(entry.get("source"), Mapping) else {}
  head_start = geometry.get("head_start")
  head_stop = geometry.get("head_stop")
  rows = source.get("rows")
  if rows is not None:
    if not isinstance(rows, (list, tuple)) or len(rows) != 2:
      raise ValueError(f"packed entry source.rows must be [start, stop], got {rows!r}")
    row_start, row_stop = int(rows[0]), int(rows[1])
    expected_rows = MAGI2_PACKED_LOCAL_HEADS * MAGI2_PACKED_NUM_EXPERTS
    if row_stop - row_start != expected_rows or row_start % MAGI2_PACKED_NUM_EXPERTS:
      raise ValueError(f"packed entry source.rows {rows!r} is not one local head block of "
                       f"{expected_rows} expert rows")
    derived_start = row_start // MAGI2_PACKED_NUM_EXPERTS
    derived_stop = row_stop // MAGI2_PACKED_NUM_EXPERTS
    if head_start is not None and int(head_start) != derived_start:
      raise ValueError(f"packed entry head_start {head_start} disagrees with source.rows {rows}")
    if head_stop is not None and int(head_stop) != derived_stop:
      raise ValueError(f"packed entry head_stop {head_stop} disagrees with source.rows {rows}")
    head_start, head_stop = derived_start, derived_stop
  tp_rank = geometry.get("tp_rank")
  source_rank = source.get("rank")
  if tp_rank is not None and source_rank is not None and int(tp_rank) != int(source_rank):
    raise ValueError(f"packed entry tp_rank {tp_rank} disagrees with source.rank {source_rank}")
  if tp_rank is None:
    tp_rank = source_rank
  if head_start is None:
    if tp_rank is None:
      raise ValueError("packed entry geometry is missing head_start/tp_rank")
    head_start = int(tp_rank) * MAGI2_PACKED_LOCAL_HEADS
    head_stop = head_start + MAGI2_PACKED_LOCAL_HEADS
  head_start, head_stop = int(head_start), int(head_stop)
  if head_stop - head_start != MAGI2_PACKED_LOCAL_HEADS:
    raise ValueError(f"packed entry head range [{head_start}, {head_stop}) must cover "
                     f"{MAGI2_PACKED_LOCAL_HEADS} heads")
  if head_start < 0 or head_stop > MAGI2_PACKED_NUM_HEADS or head_start % MAGI2_PACKED_LOCAL_HEADS:
    raise ValueError(f"packed entry head range [{head_start}, {head_stop}) is not a local TP8 "
                     "block of the 16-head formal MoE")
  derived_rank = head_start // MAGI2_PACKED_LOCAL_HEADS
  if tp_rank is None:
    tp_rank = derived_rank
  elif int(tp_rank) != derived_rank:
    raise ValueError(f"packed entry tp_rank {tp_rank} disagrees with head_start {head_start}")
  return {
    "local_heads": MAGI2_PACKED_LOCAL_HEADS,
    "num_heads": MAGI2_PACKED_NUM_HEADS,
    "num_experts": MAGI2_PACKED_NUM_EXPERTS,
    "d_head": MAGI2_PACKED_D_HEAD,
    "d_expert": MAGI2_PACKED_D_EXPERT,
    "inter": MAGI2_PACKED_INTER,
    "top_k": MAGI2_PACKED_TOP_K,
    "local_experts": MAGI2_PACKED_LOCAL_HEADS * MAGI2_PACKED_NUM_EXPERTS,
    "head_start": head_start,
    "head_stop": head_stop,
    "tp_size": tp_size,
    "tp_rank": int(tp_rank),
    "sp_size": sp_size,
  }


def _entry_recipe(entry: Mapping[str, Any]) -> Dict[str, float]:
  """Return the validated routing/SwiGLU constants of an entry."""

  recipe = entry.get("recipe") if isinstance(entry.get("recipe"), Mapping) else {}
  values = {}
  for name, expected in (
    ("route_scale", MAGI2_PACKED_ROUTE_SCALE),
    ("norm_eps", MAGI2_PACKED_NORM_EPS),
    ("swiglu_alpha", MAGI2_PACKED_SWIGLU_ALPHA),
    ("swiglu_limit", MAGI2_PACKED_SWIGLU_LIMIT),
  ):
    raw = recipe.get(name, entry.get(name))
    _check_number(raw, expected, name)
    values[name] = expected
  return values


def validate_magi2_arch(entry_or_arch: Mapping[str, Any] | str, capability) -> None:
  """Validate the SM120 architecture against a device compute capability.

  :param entry_or_arch: Packed entry mapping or an arch string.
  :param capability: ``(major, minor)`` compute capability tuple.
  :raises ValueError: When the arch is not ``sm120`` or the capability is not major 12.
  """

  if isinstance(entry_or_arch, Mapping):
    packed = entry_or_arch.get("packed") or {}
    arch = entry_or_arch.get("arch", packed.get("backend") if isinstance(packed, Mapping) else None)
  else:
    arch = entry_or_arch
  if arch != MAGI2_PACKED_ARCH:
    raise ValueError(f"packed MAGI-2 experts require arch {MAGI2_PACKED_ARCH}, got {arch!r}")
  if not isinstance(capability, (tuple, list)) or len(capability) < 2:
    raise ValueError(f"invalid CUDA compute capability {capability!r}")
  major = int(capability[0])
  if major != 12:
    raise ValueError(f"packed MAGI-2 experts require an SM120 GPU, got compute capability "
                     f"{tuple(capability)}")


def validate_magi2_packed_entry(entry: Mapping[str, Any],
                                *,
                                device=None,
                                observed_provenance: Mapping[str, Any] = None,
                                require_provenance_files: bool = True) -> Dict[str, Any]:
  """Validate the full schema of one packed layer manifest entry.

  :param entry: Packed layer manifest (standalone artifact or canonical builder shape).
  :param device: Optional device; CUDA devices are checked for SM120 capability, meta is rejected.
  :param observed_provenance: Observed installed FlashInfer provenance when validating the real
    runtime; when omitted the manifest is checked against the code constants only.
  :param require_provenance_files: Require the full per-file hash map in the manifest.
  :returns: Canonical geometry dict of the validated entry.
  :raises ValueError: On any schema, geometry, recipe, architecture or provenance mismatch.
  """

  if not isinstance(entry, Mapping):
    raise ValueError("packed MAGI-2 entry must be a mapping")
  from ..models.pipelines.magi2.formal_binding import assert_no_generic_tp_plan

  assert_no_generic_tp_plan(entry)
  if entry.get("format_version") != MAGI2_PACKED_FORMAT_VERSION:
    raise ValueError(f"unsupported packed format_version {entry.get('format_version')!r}")
  if entry.get("serialization") != MAGI2_PACKED_SERIALIZATION:
    raise ValueError(f"unsupported packed serialization {entry.get('serialization')!r}")
  packed = entry.get("packed")
  if not isinstance(packed, Mapping):
    raise ValueError("packed entry is missing its packed block")
  if packed.get("class") != MAGI2_PACKED_CLASS_REF:
    raise ValueError(f"packed class mismatch: expected {MAGI2_PACKED_CLASS_REF}, got "
                     f"{packed.get('class')!r}")
  if packed.get("backend") != MAGI2_PACKED_BACKEND:
    raise ValueError(f"packed backend mismatch: expected {MAGI2_PACKED_BACKEND}, got "
                     f"{packed.get('backend')!r}")
  if packed.get("inter") != MAGI2_PACKED_INTER:
    raise ValueError(f"packed inter mismatch: expected {MAGI2_PACKED_INTER}, got "
                     f"{packed.get('inter')!r}")
  if packed.get("paired") is not False:
    raise ValueError(f"packed paired must be false, got {packed.get('paired')!r}")
  if packed.get("quantization") != MAGI2_PACKED_QUANTIZATION:
    raise ValueError(f"packed quantization mismatch: expected {MAGI2_PACKED_QUANTIZATION}, got "
                     f"{packed.get('quantization')!r}")
  if packed.get("localized_experts") is not None:
    raise ValueError("packed localized_experts must be null for the formal geometry")
  arch = entry.get("arch", packed.get("backend"))
  if arch != MAGI2_PACKED_ARCH:
    raise ValueError(f"packed arch mismatch: expected {MAGI2_PACKED_ARCH}, got {arch!r}")
  geometry = _entry_geometry(entry)
  _entry_recipe(entry)

  layout = magi2_packed_expert_layout()
  router3 = packed.get("router3")
  expected_router = _packed_tensor_specs()["router3"]
  _validate_manifest_tensor("router3", router3, expected_router[0], expected_router[1])
  bias = packed.get("bias", packed.get("expert_bias"))
  expected_bias = _packed_tensor_specs()["bias"]
  _validate_manifest_tensor("bias", bias, expected_bias[0], expected_bias[1])
  experts = packed.get("experts")
  if not isinstance(experts, list) or len(experts) != len(layout):
    raise ValueError(f"packed experts must be a list of {len(layout)} entries, got "
                     f"{None if not isinstance(experts, list) else len(experts)}")
  for index, (expert, (name, shape, dtype)) in enumerate(zip(experts, layout)):
    _validate_manifest_tensor(f"expert_{index} ({name})", expert, shape, dtype)

  flashinfer = entry.get("flashinfer")
  if not isinstance(flashinfer, Mapping):
    raise ValueError("packed entry is missing its flashinfer provenance block")
  _validate_flashinfer_manifest_block(flashinfer,
                                      observed=observed_provenance,
                                      require_files=require_provenance_files)

  if device is not None:
    device = torch.device(device)
    if device.type == "meta":
      raise ValueError("packed MAGI-2 tensors must not live on the meta device")
    if device.type == "cuda":
      index = device.index if device.index is not None else torch.cuda.current_device()
      validate_magi2_arch(entry, torch.cuda.get_device_capability(index))
  return geometry


def _validate_manifest_tensor(name: str, spec: Any, shape: Tuple[int, ...],
                              dtype: torch.dtype) -> None:
  """Validate one manifest tensor spec (shape/dtype/optional bytes)."""

  if not isinstance(spec, Mapping):
    raise ValueError(f"packed manifest tensor {name} must be a mapping")
  got_shape = spec.get("shape")
  if not isinstance(got_shape, (list, tuple)) or tuple(got_shape) != tuple(shape):
    raise ValueError(f"packed manifest tensor {name} shape mismatch: expected {list(shape)}, got "
                     f"{got_shape!r}")
  got_dtype = spec.get("dtype")
  if _resolve_dtype(got_dtype) != dtype:
    raise ValueError(f"packed manifest tensor {name} dtype mismatch: expected "
                     f"{_dtype_name(dtype)}, got {got_dtype!r}")
  if "bytes" in spec:
    expected_bytes = int(math.prod(shape) * torch.empty(0, dtype=dtype).element_size())
    if int(spec["bytes"]) != expected_bytes:
      raise ValueError(f"packed manifest tensor {name} bytes mismatch: expected "
                       f"{expected_bytes}, got {spec['bytes']!r}")


def validate_magi2_packed_tensors(entry: Mapping[str, Any],
                                  payload: Mapping[str, torch.Tensor],
                                  *,
                                  check_alignment: bool = True) -> Dict[str, torch.Tensor]:
  """Validate the packed payload tensors against their manifest entry.

  :param entry: Validated packed manifest entry.
  :param payload: Mapping with the canonical keys ``router3``, ``bias``, ``expert_0`` ..
    ``expert_4``.
  :param check_alignment: Require 16-byte aligned data pointers for router3 and experts.
  :returns: The validated payload mapping.
  :raises ValueError: On missing/extra keys, wrong shape/dtype, non-contiguous or meta tensors.
  """

  if not isinstance(payload, Mapping):
    raise ValueError("packed payload must be a mapping of tensor key to tensor")
  expected_keys = set(MAGI2_PACKED_PAYLOAD_KEYS)
  got_keys = set(payload)
  missing = sorted(expected_keys - got_keys)
  extra = sorted(got_keys - expected_keys)
  if missing or extra:
    raise ValueError(f"packed payload keys mismatch: missing={missing}, extra={extra}")
  specs = _packed_tensor_specs()
  validated: Dict[str, torch.Tensor] = {}
  for key in MAGI2_PACKED_PAYLOAD_KEYS:
    tensor = payload[key]
    if not isinstance(tensor, torch.Tensor):
      raise ValueError(f"packed payload {key} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.is_meta:
      raise ValueError(f"packed payload {key} is still on the meta device")
    shape, dtype = specs[key]
    if tuple(tensor.shape) != tuple(shape):
      raise ValueError(f"packed payload {key} shape mismatch: expected {list(shape)}, got "
                       f"{list(tensor.shape)}")
    if tensor.dtype != dtype:
      raise ValueError(f"packed payload {key} dtype mismatch: expected {_dtype_name(dtype)}, got "
                       f"{_dtype_name(tensor.dtype)}")
    if not tensor.is_contiguous():
      raise ValueError(f"packed payload {key} must be contiguous")
    if check_alignment and key.startswith("expert_") and tensor.numel() and tensor.data_ptr() % 16:
      raise ValueError(f"packed payload {key} is not 16-byte aligned "
                       f"(data_ptr % 16 == {tensor.data_ptr() % 16})")
    validated[key] = tensor
  return validated


def _load_prepare_fn() -> Any:
  """Import the fixed FlashInfer ``prepare_weights`` entry point lazily."""

  try:
    module = importlib.import_module(_MULTI_HEAD_PACKAGE)
    prepare = getattr(module, "prepare_multi_head_latent_moe_weights")
  except (ImportError, AttributeError) as exc:
    raise ValueError("FlashInfer prepare_multi_head_latent_moe_weights is unavailable") from exc
  return prepare


def _load_run_fn() -> Any:
  """Import the fixed FlashInfer ``multi_head_latent_moe`` forward entry point lazily."""

  try:
    module = importlib.import_module(_MULTI_HEAD_PACKAGE)
    run = getattr(module, "multi_head_latent_moe")
  except (ImportError, AttributeError) as exc:
    raise ValueError("FlashInfer multi_head_latent_moe is unavailable") from exc
  return run


def pack_sm120_nvfp4_experts(w_gate_up: torch.Tensor,
                             w_down: torch.Tensor,
                             router_weight: torch.Tensor,
                             expert_bias: torch.Tensor,
                             *,
                             backend: str = "auto",
                             prepare_fn=None) -> Dict[str, torch.Tensor]:
  """Quantize one local BF16 expert bank into the fixed SM120 NVFP4 packed payload.

  This is the only function that calls FlashInfer ``prepare_weights``.

  :param w_gate_up: Local BF16 bank ``[local_heads * E, 2 * I, D]`` (gate then up halves).
  :param w_down: Local BF16 bank ``[local_heads * E, D, I]``.
  :param router_weight: Local FP32 router rows ``[H, E, D]`` or ``[H * E, D]``.
  :param expert_bias: Local FP32 expert bias ``[H, E]`` or ``[H * E]``.
  :param backend: FlashInfer backend selector (default ``auto`` resolves to ``sm120``).
  :param prepare_fn: Optional injected prepare callable (tests); defaults to the fixed FlashInfer
    entry point.
  :returns: Canonical payload mapping (``router3``, ``bias``, ``expert_0`` .. ``expert_4``).
  :raises ValueError: On a geometry/dtype mismatch or an unexpected prepared layout.
  """

  local_experts = MAGI2_PACKED_LOCAL_HEADS * MAGI2_PACKED_NUM_EXPERTS
  d_head = MAGI2_PACKED_D_HEAD
  d_expert = MAGI2_PACKED_D_EXPERT
  if tuple(w_gate_up.shape) != (local_experts, 2 * d_expert, d_head):
    raise ValueError(f"w_gate_up must be [{local_experts}, {2 * d_expert}, {d_head}], got "
                     f"{tuple(w_gate_up.shape)}")
  if tuple(w_down.shape) != (local_experts, d_head, d_expert):
    raise ValueError(f"w_down must be [{local_experts}, {d_head}, {d_expert}], got "
                     f"{tuple(w_down.shape)}")
  if w_gate_up.dtype != torch.bfloat16 or w_down.dtype != torch.bfloat16:
    raise ValueError("packed expert banks must be BF16")
  if w_gate_up.device != w_down.device:
    raise ValueError("packed expert banks must share one device")
  router = router_weight
  if router.dtype != torch.float32:
    raise ValueError("router_weight must be FP32")
  if tuple(router.shape) == (local_experts, d_head):
    router = router.view(MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS, d_head)
  elif tuple(router.shape) != (MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS, d_head):
    raise ValueError(f"router_weight must be [H,E,D]=[{MAGI2_PACKED_LOCAL_HEADS},"
                     f"{MAGI2_PACKED_NUM_EXPERTS},{d_head}] or flat, got {tuple(router.shape)}")
  if router.device != w_gate_up.device:
    raise ValueError("router_weight must share the expert bank device")
  bias = expert_bias
  if bias.dtype != torch.float32:
    raise ValueError("expert_bias must be FP32")
  if tuple(bias.shape) == (MAGI2_PACKED_LOCAL_HEADS * MAGI2_PACKED_NUM_EXPERTS, ):
    bias = bias.view(MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS)
  elif tuple(bias.shape) != (MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS):
    raise ValueError(f"expert_bias must be [H,E]=[{MAGI2_PACKED_LOCAL_HEADS},"
                     f"{MAGI2_PACKED_NUM_EXPERTS}], got {tuple(bias.shape)}")
  if bias.device != w_gate_up.device:
    raise ValueError("expert_bias must share the expert bank device")
  prepare = prepare_fn or _load_prepare_fn()
  gate, up = w_gate_up.chunk(2, dim=1)
  packed = prepare(gate.mT,
                   up.mT,
                   w_down.mT,
                   router,
                   backend=backend,
                   quantization=MAGI2_PACKED_QUANTIZATION)
  if getattr(packed, "backend", None) != MAGI2_PACKED_BACKEND:
    raise ValueError(f"FlashInfer resolved backend {getattr(packed, 'backend', None)!r} != "
                     f"{MAGI2_PACKED_BACKEND}")
  if getattr(packed, "inter", None) != MAGI2_PACKED_INTER:
    raise ValueError(f"FlashInfer packed inter {getattr(packed, 'inter', None)!r} != "
                     f"{MAGI2_PACKED_INTER}")
  if bool(getattr(packed, "paired", False)):
    raise ValueError("FlashInfer packed experts must not be paired")
  if getattr(packed, "quantization", None) != MAGI2_PACKED_QUANTIZATION:
    raise ValueError(f"FlashInfer packed quantization {getattr(packed, 'quantization', None)!r} "
                     f"!= {MAGI2_PACKED_QUANTIZATION}")
  if getattr(packed, "localized_experts", None) is not None:
    raise ValueError("FlashInfer packed localized_experts must be None")
  experts = tuple(getattr(packed, "experts", ()) or ())
  layout = magi2_packed_expert_layout()
  if len(experts) != len(layout):
    raise ValueError(f"FlashInfer prepared {len(experts)} expert tensors, expected {len(layout)}")
  for index, (tensor, (name, shape, dtype)) in enumerate(zip(experts, layout)):
    if tuple(tensor.shape) != shape or tensor.dtype != dtype:
      raise ValueError(f"FlashInfer prepared expert_{index} ({name}) layout mismatch: got "
                       f"{tuple(tensor.shape)} {tensor.dtype}, expected {shape} {dtype}")
  router3 = packed.router3
  if tuple(router3.shape) != (3, MAGI2_PACKED_LOCAL_HEADS, MAGI2_PACKED_NUM_EXPERTS,
                              MAGI2_PACKED_D_HEAD) or router3.dtype != torch.bfloat16:
    raise ValueError(f"FlashInfer prepared router3 layout mismatch: got {tuple(router3.shape)} "
                     f"{router3.dtype}")
  payload = {
    "router3": router3,
    "bias": bias.detach().clone(),
  }
  for index, tensor in enumerate(experts):
    payload[f"expert_{index}"] = tensor
  return payload


def _runtime_flashinfer_provenance(observed_provenance: Mapping[str, Any] = None,
                                   allow_unverified: bool = False):
  """Resolve and validate installed provenance unless a test explicitly opts out."""

  if not isinstance(allow_unverified, bool):
    raise ValueError("allow_unverified must be a bool")
  observed = observed_provenance
  if observed is None and not allow_unverified:
    observed = installed_flashinfer_provenance()
  if observed is not None:
    validate_flashinfer_provenance(observed)
  return observed


def build_packed_weights(entry: Mapping[str, Any],
                         payload: Mapping[str, torch.Tensor],
                         *,
                         weights_cls=None,
                         allow_unverified: bool = False,
                         observed_provenance: Mapping[str, Any] = None,
                         require_cuda: bool = True) -> Any:
  """Construct the FlashInfer packed weights object without calling ``prepare_weights``.

  :param entry: Validated packed manifest entry.
  :param payload: Validated payload mapping.
  :param weights_cls: Optional packed class. Injection does not bypass production identity,
    installed-provenance or single-CUDA-device checks.
  :param allow_unverified: Explicit test-only exemption for an injected fake class. The default
    class still requires installed provenance and identity verification.
  :param observed_provenance: Optional already-observed installed provenance.
  :param require_cuda: For a verified production class, require the payload to share one CUDA
    device. ``False`` permits a verified object on one CPU or CUDA device during ``_apply`` device
    migration. The explicit ``allow_unverified`` fake-class test exemption bypasses this check.
  :returns: The packed weights object.
  :raises ValueError: When the class cannot be imported, has the wrong identity, the payload schema
    is invalid, or its device does not satisfy the requested runtime contract.
  """

  if not isinstance(require_cuda, bool):
    raise ValueError("require_cuda must be a bool")
  unverified_class = allow_unverified and weights_cls is not None
  observed = _runtime_flashinfer_provenance(observed_provenance, unverified_class)
  if weights_cls is None:
    try:
      api = importlib.import_module(f"{_MULTI_HEAD_PACKAGE}.api")
      weights_cls = getattr(api, "MultiHeadLatentMoEWeights")
    except (ImportError, AttributeError) as exc:
      raise ValueError("FlashInfer MultiHeadLatentMoEWeights is unavailable") from exc
  payload = validate_magi2_packed_tensors(
    entry,
    payload,
    check_alignment=any(tensor.is_cuda for tensor in payload.values()),
  )
  if not unverified_class:
    class_ref = f"{weights_cls.__module__}:{weights_cls.__qualname__}"
    if class_ref != MAGI2_PACKED_CLASS_REF:
      raise ValueError(f"packed class identity mismatch: expected {MAGI2_PACKED_CLASS_REF}, got "
                       f"{class_ref}")
    devices = {tensor.device for tensor in payload.values()}
    if len(devices) != 1:
      raise ValueError("real packed MAGI-2 weights require all payload tensors on one device")
    payload_device = next(iter(devices))
    if require_cuda and payload_device.type != "cuda":
      raise ValueError("real packed MAGI-2 direct loads require CUDA payload tensors")
    if payload_device.type not in ("cpu", "cuda"):
      raise ValueError("packed MAGI-2 weights support CPU/CUDA device migration only")
    validate_magi2_packed_entry(entry, device=payload_device, observed_provenance=observed)
  geometry = _entry_geometry(entry)
  experts = tuple(payload[f"expert_{index}"] for index in range(len(MAGI2_PACKED_EXPERT_NAMES)))
  return weights_cls(
    backend=MAGI2_PACKED_BACKEND,
    router3=payload["router3"],
    experts=experts,
    inter=geometry["inter"],
    paired=False,
    quantization=MAGI2_PACKED_QUANTIZATION,
    localized_experts=None,
  )


def payload_from_module(module: nn.Module) -> Dict[str, torch.Tensor]:
  """Collect the packed payload tensors stored as non-persistent module buffers.

  :param module: Packed ``Magi2FormalMultiHeadMoE`` module.
  :returns: Canonical payload mapping.
  :raises ValueError: When a packed buffer is missing.
  """

  payload = {}
  for key in MAGI2_PACKED_PAYLOAD_KEYS:
    tensor = getattr(module, key, None)
    if not isinstance(tensor, torch.Tensor):
      raise ValueError(f"packed buffer {key!r} is missing on {type(module).__name__}")
    payload[key] = tensor
  return payload


def assert_packed_ready(module: nn.Module) -> None:
  """Ready guard for packed MoE shells whose ``state_dict()`` is empty by design.

  Loaders must call this (or rely on the packed forward guard) instead of treating an empty
  ``state_dict()`` as successful materialization.

  :param module: Packed ``Magi2FormalMultiHeadMoE`` module.
  :raises RuntimeError: When the module was not loaded through :func:`from_packed`.
  :raises ValueError: When any non-persistent packed buffer is missing or invalid, packed tensors
    span devices, or the packed object no longer references the exact module buffers.
  """

  if not getattr(module, "magi2_packed_ready", False):
    raise RuntimeError("packed MAGI-2 MoE is not ready; load it through "
                       "cache_dit.quantization.magi2_packed.from_packed")
  entry = getattr(module, "_magi2_packed_entry", None)
  if not isinstance(entry, Mapping):
    raise RuntimeError("packed MAGI-2 MoE has no loaded manifest entry")
  packed_weights = getattr(module, "_magi2_packed_weights", None)
  if packed_weights is None:
    raise RuntimeError("packed MAGI-2 MoE has no packed weights object")
  payload = payload_from_module(module)
  validate_magi2_packed_tensors(
    entry,
    payload,
    check_alignment=any(tensor.is_cuda for tensor in payload.values()),
  )
  devices = {tensor.device for tensor in payload.values()}
  if len(devices) != 1:
    raise ValueError(f"packed MAGI-2 MoE buffers (including bias) must share one device, got "
                     f"{sorted(map(str, devices))}")
  if getattr(packed_weights, "router3", None) is not payload["router3"]:
    raise ValueError("packed weights router3 identity/device no longer matches the module buffer; "
                     "direct buffer rebinding is unsupported")
  experts = getattr(packed_weights, "experts", None)
  if not isinstance(experts, (tuple, list)) or len(experts) != len(MAGI2_PACKED_EXPERT_NAMES):
    raise ValueError("packed weights experts do not match the five module expert buffers")
  for index in range(len(MAGI2_PACKED_EXPERT_NAMES)):
    key = f"expert_{index}"
    if experts[index] is not payload[key]:
      raise ValueError(f"packed weights {key} identity/device no longer matches the module buffer; "
                       "direct buffer rebinding is unsupported")
  geometry = _entry_geometry(entry)
  expected_attrs = {
    "local_heads": geometry["local_heads"],
    "head_start": geometry["head_start"],
    "head_stop": geometry["head_stop"],
    "local_experts": geometry["local_experts"],
    "tp_size": geometry["tp_size"],
    "tp_rank": geometry["tp_rank"],
  }
  for name, expected in expected_attrs.items():
    actual = getattr(module, name, None)
    if actual != expected:
      raise ValueError(f"packed module {name}={actual!r} disagrees with manifest value "
                       f"{expected!r}")


def _adopt_or_check_geometry(module: nn.Module, geometry: Mapping[str, int]) -> None:
  """Adopt entry geometry on an unsharded packed shell or verify an already-sharded one."""

  sharded = bool(getattr(module, "_is_tp_sharded", False)) or getattr(module, "tp_size", 1) > 1
  current = {
    "local_heads": getattr(module, "local_heads", None),
    "head_start": getattr(module, "head_start", None),
    "head_stop": getattr(module, "head_stop", None),
    "local_experts": getattr(module, "local_experts", None),
    "tp_size": getattr(module, "tp_size", None),
    "tp_rank": getattr(module, "tp_rank", None),
  }
  if sharded:
    mismatched = {
      name: (current[name], geometry[name])
      for name in geometry if name in current and current[name] != geometry[name]
    }
    if mismatched:
      raise ValueError(f"packed shell geometry disagrees with the manifest: {mismatched}")
    module._is_tp_sharded = True
    return
  module.local_heads = geometry["local_heads"]
  module.tp_heads = geometry["local_heads"]
  module.head_start = geometry["head_start"]
  module.head_stop = geometry["head_stop"]
  module.local_experts = geometry["local_experts"]
  module.router_rows = geometry["local_experts"]
  module.tp_size = geometry["tp_size"]
  module.tp_rank = geometry["tp_rank"]
  if getattr(module, "packed", False):
    from ..models.pipelines.magi2.parallel import Magi2ParallelGroup

    module.tp_group = Magi2ParallelGroup(
      group=None,
      world_size=geometry["tp_size"],
      rank=geometry["tp_rank"],
      replicated_sequence=True,
    )
  module._is_tp_sharded = True


def from_packed(module: nn.Module,
                entry: Mapping[str, Any],
                payload: Mapping[str, torch.Tensor],
                *,
                device=None,
                weights_cls=None,
                allow_unverified: bool = False) -> nn.Module:
  """Load one packed FlashInfer NVFP4 MoE layer into a packed shell.

  Registers the seven packed tensors as non-persistent buffers, rebuilds the FlashInfer packed
  weights object and marks the shell ready. Never calls ``prepare_weights`` and never allocates
  BF16 expert banks.

  :param module: Packed-mode :class:`Magi2FormalMultiHeadMoE` shell without BF16/router params.
  :param entry: Packed layer manifest (standalone artifact shape or canonical builder shape).
  :param payload: Mapping with keys ``router3``, ``bias``, ``expert_0`` .. ``expert_4``.
  :param device: Optional target device for the packed tensors; meta is rejected.
  :param weights_cls: Optional packed class. Injection does not bypass installed provenance,
    class identity or single-CUDA-device validation in the production default.
  :param allow_unverified: Explicit CPU-test-only exemption for fake classes and host payloads.
  :returns: The loaded module.
  :raises ValueError: On schema/geometry/provenance/tensor mismatch or a non-packed module.
  """

  from ..models.pipelines.magi2.formal_layers import (
    Magi2FormalMultiHeadMoE,
    assert_formal_fp32_whitelist,
  )

  if not isinstance(module, Magi2FormalMultiHeadMoE):
    raise ValueError(f"from_packed expects a Magi2FormalMultiHeadMoE, got "
                     f"{type(module).__name__}")
  if not getattr(module, "packed", False):
    raise ValueError("from_packed requires a packed=True shell; a reference-mode module holds "
                     "BF16 expert banks and must not be loaded through packed weights")
  if len(list(module.parameters())) != 0:
    raise ValueError("packed MoE shell must not hold any parameters (BF16 bank staging is "
                     "forbidden)")
  if any(isinstance(submodule, nn.Linear) for submodule in module.modules()):
    raise ValueError("packed MoE shell must not expose nn.Linear regions")
  for attr in ("_quantize_config", "_is_quantized", "_regional_quantize"):
    if getattr(module, attr, None):
      raise ValueError(f"packed MAGI-2 MoE cannot carry generic quantization state {attr}")

  unverified_class = allow_unverified and weights_cls is not None
  observed = _runtime_flashinfer_provenance(allow_unverified=unverified_class)
  geometry = validate_magi2_packed_entry(entry, device=device, observed_provenance=observed)
  validated = validate_magi2_packed_tensors(entry, payload, check_alignment=False)
  recipe = _entry_recipe(entry)
  module_recipe = {
    "top_k": int(module.top_k),
    "route_scale": float(module.route_scale),
    "norm_eps": float(module.norm_eps),
    "swiglu_alpha": float(module.swiglu_alpha),
    "swiglu_limit": float(module.swiglu_limit),
  }
  expected_recipe = {
    "top_k": geometry["top_k"],
    "route_scale": recipe["route_scale"],
    "norm_eps": recipe["norm_eps"],
    "swiglu_alpha": recipe["swiglu_alpha"],
    "swiglu_limit": recipe["swiglu_limit"],
  }
  if module_recipe != expected_recipe:
    raise ValueError(f"packed MoE shell recipe {module_recipe} disagrees with manifest "
                     f"{expected_recipe}")
  module_geometry = {
    "num_heads": int(module.num_heads),
    "num_experts": int(module.num_experts),
    "d_head": int(module.d_head),
    "d_expert": int(module.d_expert),
    "hidden_size": int(module.hidden_size),
  }
  if module_geometry != {
      "num_heads": geometry["num_heads"],
      "num_experts": geometry["num_experts"],
      "d_head": geometry["d_head"],
      "d_expert": geometry["d_expert"],
      "hidden_size": geometry["num_heads"] * geometry["d_head"],
  }:
    raise ValueError(f"packed MoE shell dimensions {module_geometry} disagree with manifest")
  _adopt_or_check_geometry(module, geometry)

  if device is not None:
    device = torch.device(device)
    if device.type == "meta":
      raise ValueError("packed MAGI-2 tensors must not live on the meta device")
    validated = {
      key: (tensor if tensor.device == device else tensor.to(device))
      for key, tensor in validated.items()
    }
  # safetensors CPU reads need not be 16-byte aligned; the pinned kernel only imposes that
  # requirement after the payload has been moved to CUDA.
  validated = validate_magi2_packed_tensors(
    entry,
    validated,
    check_alignment=any(tensor.is_cuda for tensor in validated.values()),
  )
  if not allow_unverified:
    devices = {tensor.device for tensor in validated.values()}
    if len(devices) != 1:
      raise ValueError("real packed MAGI-2 load requires all payload tensors on one CUDA device")
    payload_device = next(iter(devices))
    if payload_device.type != "cuda":
      raise ValueError("real packed MAGI-2 load requires CUDA payload tensors; pass device or "
                       "move the tensors to the SM120 device first")
    validate_magi2_packed_entry(entry, device=payload_device, observed_provenance=observed)

  for key in MAGI2_PACKED_PAYLOAD_KEYS:
    module.register_buffer(key, validated[key].detach(), persistent=False)
  stored = payload_from_module(module)
  packed_object = build_packed_weights(
    entry,
    stored,
    weights_cls=weights_cls,
    allow_unverified=allow_unverified,
    observed_provenance=observed,
    require_cuda=not allow_unverified,
  )
  module._magi2_packed_entry = copy.deepcopy(dict(entry))
  module._magi2_weights_cls = weights_cls
  module._magi2_allow_unverified = allow_unverified
  module._magi2_packed_weights = packed_object
  module.magi2_packed_ready = True
  assert_packed_ready(module)
  assert_formal_fp32_whitelist(module)
  return module


def apply_packed_to_module(module: nn.Module, fn, *, recurse: bool = True, super_apply=None):
  """``_apply`` hook for loaded packed MoE shells: device moves only, never dtype casts.

  :param module: Loaded packed MoE module.
  :param fn: The tensor transform supplied by ``nn.Module._apply``.
  :param recurse: Recurse flag forwarded to ``nn.Module._apply``.
  :param super_apply: Bound ``super()._apply`` callable of the module.
  :returns: The result of the underlying ``_apply``.
  :raises ValueError: On a dtype/shape/meta/alignment change of any packed buffer.
  """

  assert_packed_ready(module)
  entry = module._magi2_packed_entry
  before = payload_from_module(module)
  # Reject dtype conversion before mutating any buffer: probe tiny tensors of every packed dtype.
  for dtype in (torch.uint8, torch.bfloat16, torch.float32):
    probe = fn(torch.empty(0, dtype=dtype, device=before["router3"].device))
    if not isinstance(probe, torch.Tensor):
      raise ValueError("packed MAGI-2 MoE only supports tensor-preserving device moves")
    if probe.dtype != dtype:
      raise ValueError("packed MAGI-2 MoE buffers cannot be cast to another dtype; only device "
                       "migration is allowed")
    if probe.is_meta:
      raise ValueError("packed MAGI-2 MoE buffers cannot move to the meta device")
  applied = super_apply(fn, recurse=recurse) if super_apply is not None else None
  after = payload_from_module(module)
  validate_magi2_packed_tensors(
    entry,
    after,
    check_alignment=any(tensor.is_cuda for tensor in after.values()),
  )
  devices = {tensor.device for tensor in after.values()}
  if len(devices) != 1:
    raise ValueError(
      f"packed MAGI-2 MoE buffers ended on multiple devices: {sorted(map(str, devices))}")
  module._magi2_packed_weights = build_packed_weights(
    entry,
    after,
    weights_cls=getattr(module, "_magi2_weights_cls", None),
    allow_unverified=getattr(module, "_magi2_allow_unverified", False),
    require_cuda=False,
  )
  return applied


def run_packed_experts(module: nn.Module, x_heads: torch.Tensor) -> torch.Tensor:
  """Run the packed FlashInfer experts for ``[T, local_heads, d_head]`` BF16 CUDA activations.

  :param module: Loaded packed MoE module.
  :param x_heads: ``[T, 2, 512]`` BF16 CUDA tensor.
  :returns: ``[T, 2, 512]`` BF16 expert output.
  :raises RuntimeError: Under ``torch.compile``, deterministic algorithms, wrong device/dtype or
    an unloaded shell.
  """

  if torch.compiler.is_compiling():
    raise RuntimeError("packed MAGI-2 experts are eager-only and cannot run under torch.compile")
  if torch.are_deterministic_algorithms_enabled():
    raise RuntimeError("packed MAGI-2 experts are incompatible with deterministic execution")
  assert_packed_ready(module)
  if not isinstance(x_heads, torch.Tensor) or not x_heads.is_cuda:
    raise RuntimeError("packed MAGI-2 experts require a CUDA input tensor")
  if x_heads.dtype != torch.bfloat16:
    raise RuntimeError(f"packed MAGI-2 experts require BF16 input, got {x_heads.dtype}")
  weight_device = module.router3.device
  if weight_device != x_heads.device:
    raise RuntimeError(f"packed MAGI-2 experts require input and weights on the same CUDA device, "
                       f"got input {x_heads.device} and weights {weight_device}")
  if x_heads.ndim != 3 or tuple(x_heads.shape[1:]) != (module.local_heads, module.d_head):
    raise ValueError(f"packed MAGI-2 experts expect [T, {module.local_heads}, {module.d_head}], "
                     f"got {tuple(x_heads.shape)}")
  x_heads = x_heads.contiguous()
  if x_heads.numel() and x_heads.data_ptr() % 16:
    x_heads = x_heads.clone()
  run = getattr(module, "_magi2_run_fn", None) or _load_run_fn()
  return run(
    x_heads,
    module._magi2_packed_weights,
    module.bias,
    top_k=module.top_k,
    route_scale=module.route_scale,
    norm_eps=module.norm_eps,
    swiglu_alpha=module.swiglu_alpha,
    swiglu_limit=module.swiglu_limit,
    return_routing=False,
  )


def save_magi2_packed_tensors(path, payload: Mapping[str, torch.Tensor]) -> None:
  """Save a packed payload with the canonical safetensors keys.

  :param path: Destination ``.safetensors`` path.
  :param payload: Mapping with keys ``router3``, ``bias``, ``expert_0`` .. ``expert_4``.
  """

  from safetensors.torch import save_file

  keys = set(payload)
  if keys != set(MAGI2_PACKED_PAYLOAD_KEYS):
    raise ValueError(f"packed payload keys mismatch: {sorted(keys)}")
  tensors = {}
  for key in MAGI2_PACKED_PAYLOAD_KEYS:
    tensor = payload[key]
    if not isinstance(tensor, torch.Tensor) or tensor.is_meta:
      raise ValueError(f"packed payload {key} must be a materialized tensor")
    tensors[key] = tensor.detach().cpu().contiguous()
  save_file(tensors, str(path))


def load_magi2_packed_tensors(path) -> Dict[str, torch.Tensor]:
  """Load a packed safetensors payload and verify its canonical key set.

  :param path: Source ``.safetensors`` path.
  :returns: Mapping with keys ``router3``, ``bias``, ``expert_0`` .. ``expert_4``.
  :raises ValueError: When keys are missing or unexpected.
  """

  from safetensors.torch import load_file

  tensors = load_file(str(path))
  keys = set(tensors)
  if keys != set(MAGI2_PACKED_PAYLOAD_KEYS):
    raise ValueError(f"packed tensor file keys mismatch: missing="
                     f"{sorted(set(MAGI2_PACKED_PAYLOAD_KEYS) - keys)}, extra="
                     f"{sorted(keys - set(MAGI2_PACKED_PAYLOAD_KEYS))}")
  return {key: tensors[key] for key in MAGI2_PACKED_PAYLOAD_KEYS}


def load_magi2_packed_artifact(manifest_path, *, weights_path=None, verify_weights: bool = True):
  """Load a standalone packed layer manifest plus its safetensors payload.

  :param manifest_path: Path to the JSON layer manifest.
  :param weights_path: Optional explicit safetensors path; defaults to ``weight_file`` next to the
    manifest.
  :param verify_weights: Verify recorded ``weight_bytes`` / ``weight_sha256`` when present.
  :returns: ``(manifest, payload)``.
  :raises ValueError: When the weight file is missing or its digest/size differs.
  """

  manifest_path = Path(manifest_path)
  manifest = json.loads(manifest_path.read_text())
  weight_name = manifest.get("weight_file")
  if weights_path is None:
    if not weight_name:
      raise ValueError(f"packed manifest {manifest_path} does not record weight_file")
    weights_path = manifest_path.parent / weight_name
  weights_path = Path(weights_path)
  if not weights_path.is_file():
    raise ValueError(f"packed weight file not found: {weights_path}")
  if verify_weights:
    if "weight_bytes" in manifest and weights_path.stat().st_size != int(manifest["weight_bytes"]):
      raise ValueError(f"packed weight file size {weights_path.stat().st_size} != recorded "
                       f"{manifest['weight_bytes']}")
    if "weight_sha256" in manifest:
      digest = hashlib.sha256()
      with open(weights_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
          digest.update(chunk)
      if digest.hexdigest() != manifest["weight_sha256"]:
        raise ValueError(f"packed weight file sha256 mismatch for {weights_path}")
  return manifest, load_magi2_packed_tensors(weights_path)


def build_magi2_packed_component_block(entries: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
  """Build the ``magi2_packed`` component manifest block (never emits a generic ``tp_plan``).

  :param entries: Mapping of layer path -> full packed layer entry.
  :returns: Component block with shared ``flashinfer`` provenance and per-layer entries.
  :raises ValueError: On empty entries or inconsistent provenance/recipe.
  """

  if not entries:
    raise ValueError("magi2_packed component block needs at least one layer entry")
  block = {
    "format_version": MAGI2_PACKED_FORMAT_VERSION,
    "serialization": MAGI2_PACKED_SERIALIZATION,
    "packed_class": MAGI2_PACKED_CLASS_REF,
    "arch": MAGI2_PACKED_ARCH,
    "recipe": {
      "top_k": MAGI2_PACKED_TOP_K,
      "route_scale": MAGI2_PACKED_ROUTE_SCALE,
      "norm_eps": MAGI2_PACKED_NORM_EPS,
      "swiglu_alpha": MAGI2_PACKED_SWIGLU_ALPHA,
      "swiglu_limit": MAGI2_PACKED_SWIGLU_LIMIT,
    },
    "flashinfer": {
      "source_commit": MAGI2_FLASHINFER_SOURCE_COMMIT,
      "flashinfer_version": MAGI2_FLASHINFER_VERSION,
      "directory_digest": MAGI2_FLASHINFER_DIR_DIGEST,
      "directory_files": dict(MAGI2_FLASHINFER_FILES),
    },
    "layers": {
      str(path): copy.deepcopy(dict(entry))
      for path, entry in entries.items()
    },
  }
  return block


def validate_magi2_packed_component_block(block: Mapping[str, Any],
                                          *,
                                          device=None,
                                          observed_provenance: Mapping[str, Any] = None,
                                          allow_unverified: bool = False) -> None:
  """Validate a ``magi2_packed`` component block and every layer entry.

  :param block: Component block from :func:`build_magi2_packed_component_block` (or an artifact
    manifest with ``layers``).
  :param device: Optional target device forwarded to the layer entry checks.
  :param observed_provenance: Optional observed FlashInfer provenance. By default the installed
    build is inspected; passing a fake class elsewhere never disables this check.
  :param allow_unverified: Explicit CPU-test-only exemption when no observed provenance is given.
  :raises ValueError: On a generic ``tp_plan``, missing/inconsistent provenance, recipe or geometry.
  """

  from ..models.pipelines.magi2.formal_binding import assert_no_generic_tp_plan

  assert_no_generic_tp_plan(block)
  if not isinstance(block, Mapping):
    raise ValueError("magi2_packed component block must be a mapping")
  observed_provenance = _runtime_flashinfer_provenance(observed_provenance, allow_unverified)
  if block.get("format_version") != MAGI2_PACKED_FORMAT_VERSION:
    raise ValueError(f"unsupported magi2_packed format_version {block.get('format_version')!r}")
  if block.get("serialization") != MAGI2_PACKED_SERIALIZATION:
    raise ValueError(f"unsupported magi2_packed serialization {block.get('serialization')!r}")
  if block.get("packed_class") != MAGI2_PACKED_CLASS_REF:
    raise ValueError(f"magi2_packed class mismatch: {block.get('packed_class')!r}")
  if block.get("arch", MAGI2_PACKED_ARCH) != MAGI2_PACKED_ARCH:
    raise ValueError(f"magi2_packed arch mismatch: {block.get('arch')!r}")
  recipe = block.get("recipe")
  if not isinstance(recipe, Mapping):
    raise ValueError("magi2_packed block is missing its recipe mapping")
  _check_number(recipe.get("top_k"), MAGI2_PACKED_TOP_K, "top_k")
  for name, expected in (
    ("route_scale", MAGI2_PACKED_ROUTE_SCALE),
    ("norm_eps", MAGI2_PACKED_NORM_EPS),
    ("swiglu_alpha", MAGI2_PACKED_SWIGLU_ALPHA),
    ("swiglu_limit", MAGI2_PACKED_SWIGLU_LIMIT),
  ):
    _check_number(recipe.get(name), expected, name)
  flashinfer = block.get("flashinfer")
  if not isinstance(flashinfer, Mapping):
    raise ValueError("magi2_packed block is missing its flashinfer block")
  _validate_flashinfer_manifest_block(flashinfer, observed=observed_provenance)
  normalized_block_flashinfer = _normalize_flashinfer_block(flashinfer)
  layers = block.get("layers")
  if not isinstance(layers, Mapping) or not layers:
    raise ValueError("magi2_packed block must map at least one layer path to an entry")
  for path, entry in layers.items():
    if not isinstance(entry, Mapping):
      raise ValueError(f"magi2_packed layer {path!r} entry must be a mapping")
    validate_magi2_packed_entry(entry, device=device, observed_provenance=observed_provenance)
    if entry.get("serialization") != MAGI2_PACKED_SERIALIZATION:
      raise ValueError(f"magi2_packed layer {path!r} serialization disagrees with the block")
    if entry.get("arch", MAGI2_PACKED_ARCH) != MAGI2_PACKED_ARCH:
      raise ValueError(f"magi2_packed layer {path!r} arch disagrees with the block")
    layer_flashinfer = _normalize_flashinfer_block(entry.get("flashinfer"))
    if layer_flashinfer != normalized_block_flashinfer:
      raise ValueError(f"magi2_packed layer {path!r} flashinfer provenance disagrees with the "
                       "component block")
    layer_recipe = _entry_recipe(entry)
    if layer_recipe["route_scale"] != recipe["route_scale"] or layer_recipe["norm_eps"] != \
        recipe["norm_eps"] or layer_recipe["swiglu_alpha"] != recipe["swiglu_alpha"] or \
        layer_recipe["swiglu_limit"] != recipe["swiglu_limit"]:
      raise ValueError(f"magi2_packed layer {path!r} recipe disagrees with the component block")
    if entry.get("layer_path") is not None and str(entry["layer_path"]) != str(path):
      raise ValueError(f"magi2_packed layer {path!r} entry records layer_path="
                       f"{entry['layer_path']!r}")
