"""Explicit opt-in DeCo-Attention backend (compensated NVFP4 QK, FP8 PV).

The kernels come from FlashInfer ``>=0.7.8`` (``flashinfer.deco.deco_attention``, CuTe DSL on
sm_120) and are imported lazily, so importing cache-dit never requires the optional package.
The backend accepts BF16 self-attention tensors shaped ``(B, S, H, 128)`` with the default
``1 / sqrt(128)`` scale and raises ``ValueError`` for every call outside that contract instead
of falling back to a lower-precision or other backend.
"""

import importlib.metadata
import math
from typing import Any, Optional

import torch
from packaging.version import Version
from torch.distributed.tensor import DTensor

from ...logger import init_logger
from .register import (
  _AttnBackend,
  _AttnBackendRegistry,
  _context_parallel_attention,
  _ContextParallelConfig,
)

logger = init_logger(__name__)

_DECO_MIN_FLASHINFER = "0.7.8"
_DECO_MIN_CUTLASS_DSL = "4.8.0"
_DECO_PV_FORMATS = ("fp8", )
_DECO_DEFAULT_PV_FORMAT = "fp8"
_DECO_DEFAULT_RANK = 32
_DECO_HEAD_DIM = 128
_DECO_ALIGNMENT_BYTES = 256
_DECO_WORKSPACE_CACHE_BYTES = 2 * 1024 ** 3
_DECO_INSTALL_HINT = 'pip install "flashinfer-python>=0.7.8" "nvidia-cutlass-dsl>=4.8.0"'
_DECO_OP_NAME = "cache_dit_deco_attention_ops::forward"
_DECO_DEFAULT_SCALE = _DECO_HEAD_DIM ** -0.5
_DECO_SCALE_TOLERANCE = 1e-7

_DECO_CONFIG: dict[str, Any] = {
  "pv_format": _DECO_DEFAULT_PV_FORMAT,
  "rank": _DECO_DEFAULT_RANK,
}
_DECO_STATS: dict[str, int] = {
  "kernel_calls": 0,
  "contiguous_copies": 0,
  "aligned_copies": 0,
  "workspace_reallocs": 0,
}
_DECO_WORKSPACES: dict[tuple[int, str, int], torch.Tensor] = {}
_DECO_WORKSPACE_BYTES: dict[tuple[int, str, int, int, int, int], int] = {}
_DECO_WARMED: set[tuple[int, str, int, tuple[int, ...]]] = set()
_DECO_VALIDATED_CONFIGS: set[tuple[str, int]] = set()
_DECO_API: Any = None
_DECO_OP_DEFINED = False


def _runtime_error(message: str) -> RuntimeError:
  return RuntimeError(f"{message} Install the optional dependency with `{_DECO_INSTALL_HINT}`.")


def _validate_package_version(package: str, minimum: str) -> None:
  try:
    version = importlib.metadata.version(package)
  except importlib.metadata.PackageNotFoundError as exc:
    raise _runtime_error(f"DeCo attention requires `{package}`.") from exc
  if Version(version) < Version(minimum):
    raise _runtime_error(f"DeCo attention requires `{package}>={minimum}`, found `{version}`.")


def _load_deco_api() -> Any:
  """Lazily import the optional FlashInfer DeCo API with its package-version guards.

  :returns: The ``flashinfer.deco`` module exposing ``deco_attention`` and
    ``deco_attention_workspace_size``.
  """
  global _DECO_API
  if _DECO_API is not None:
    return _DECO_API
  _validate_package_version("flashinfer-python", _DECO_MIN_FLASHINFER)
  _validate_package_version("nvidia-cutlass-dsl", _DECO_MIN_CUTLASS_DSL)
  try:
    import flashinfer.deco as deco_api
  except ImportError as error:
    raise _runtime_error(f"FlashInfer DeCo attention is not importable: {error}.") from error
  _DECO_API = deco_api
  return deco_api


def set_deco_config(
  *,
  pv_format: str = _DECO_DEFAULT_PV_FORMAT,
  rank: int = _DECO_DEFAULT_RANK,
) -> None:
  """Configure the process-wide DeCo attention backend before inference or compilation.

  The GPU-dependent membership of `rank` in the offered compensation ranks is checked on the
  first call, once ``flashinfer.deco`` is loaded for an actual device.

  :param pv_format: PV precision; only ``fp8`` is exposed. The ``nvfp4`` PV mode is rejected
    because it did not pass the multi-prompt structural quality validation.
  :param rank: Compensation rank; only the ranks offered by the current GPU run.
  """
  if pv_format not in _DECO_PV_FORMATS:
    message = f"DeCo attention `pv_format` must be one of {list(_DECO_PV_FORMATS)}, got {pv_format!r}."
    if pv_format == "nvfp4":
      message += (" The NVFP4 PV mode is not exposed: it did not pass the multi-prompt structural "
                  "quality validation.")
    raise ValueError(message)
  if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
    raise ValueError(f"DeCo attention `rank` must be a positive integer, got {rank!r}.")
  _DECO_CONFIG.update(pv_format=str(pv_format), rank=int(rank))
  logger.info(f"DeCo attention config: pv_format={pv_format}, rank={rank}.")


def get_deco_config() -> dict[str, Any]:
  """Return the process-wide DeCo attention configuration."""
  return dict(_DECO_CONFIG)


def _get_deco_stats() -> dict[str, int]:
  """Return internal call statistics for validation and performance reports."""
  return dict(_DECO_STATS)


def _reset_deco_stats() -> None:
  for key in _DECO_STATS:
    _DECO_STATS[key] = 0
  _DECO_WORKSPACES.clear()
  _DECO_WORKSPACE_BYTES.clear()
  _DECO_WARMED.clear()
  _DECO_VALIDATED_CONFIGS.clear()


def _device_index(device: torch.device) -> int:
  if device.index is not None:
    return device.index
  return torch.cuda.current_device() if device.type == "cuda" else 0


def _token_rows(x: torch.Tensor) -> bool:
  """Whether `x` is a token-row view the kernels read in place at one pitch."""
  return (x.stride(3) == 1 and x.stride(2) == _DECO_HEAD_DIM
          and x.stride(1) >= x.shape[2] * _DECO_HEAD_DIM
          and x.stride(1) % (_DECO_ALIGNMENT_BYTES // x.element_size()) == 0
          and x.stride(0) == x.shape[1] * x.stride(1))


def _aligned_tensor(shape: tuple[int, ...], dtype: torch.dtype,
                    device: torch.device) -> torch.Tensor:
  """Allocate a contiguous tensor of `shape` at a 256-byte aligned base address."""
  nbytes = math.prod(shape) * dtype.itemsize
  raw = torch.empty(nbytes + _DECO_ALIGNMENT_BYTES, dtype=torch.uint8, device=device)
  offset = (-raw.data_ptr()) % _DECO_ALIGNMENT_BYTES
  return raw[offset:offset + nbytes].view(dtype).view(shape)


def _prepare_input(x: torch.Tensor) -> torch.Tensor:
  """Return an input that satisfies the kernels' 256-byte aligned token-row layout.

  :param x: Input tensor shaped ``(B, S, H, 128)``, BF16 on CUDA.
  :returns: `x` itself when it already fits, else an aligned contiguous copy.
  """
  if x.data_ptr() % _DECO_ALIGNMENT_BYTES == 0 and (x.is_contiguous() or _token_rows(x)):
    return x
  y = _aligned_tensor(tuple(x.shape), x.dtype, x.device)
  y.copy_(x)
  if x.is_contiguous():
    _DECO_STATS["aligned_copies"] += 1
  else:
    _DECO_STATS["contiguous_copies"] += 1
  return y


def _validate_call(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attn_mask: Optional[torch.Tensor],
  dropout_p: float,
  is_causal: bool,
  scale: Optional[float],
  enable_gqa: bool,
  return_lse: bool,
  cp_gqa_strategy: Optional[str],
  _cp_config: Optional["_ContextParallelConfig"],
) -> None:
  """Reject calls outside the DeCo forward contract with a ``ValueError``."""
  tensors = (query, key, value)
  if any(not isinstance(x, torch.Tensor) or isinstance(x, DTensor) for x in tensors):
    raise ValueError("DeCo attention expects local torch.Tensor Q/K/V inputs.")
  if any(x.ndim != 4 for x in tensors):
    raise ValueError("DeCo attention expects (B, S, H, D) Q/K/V tensors, got shapes "
                     f"{[tuple(x.shape) for x in tensors]}.")
  if query.shape[-1] != _DECO_HEAD_DIM:
    raise ValueError(f"DeCo attention requires head_dim={_DECO_HEAD_DIM}, got {query.shape[-1]}.")
  if any(x.dtype != torch.bfloat16 for x in tensors):
    raise ValueError("DeCo attention requires BF16 Q/K/V.")
  if key.shape != query.shape or value.shape != query.shape:
    raise ValueError(
      "DeCo attention supports self-attention with equal Q/K/V shapes only (no cross-attention "
      f"or GQA/MQA), got {tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}.")
  if query.numel() == 0:
    raise ValueError("DeCo attention requires a non-empty batch and sequence.")
  if attn_mask is not None:
    raise ValueError("DeCo attention does not support attn_mask.")
  if dropout_p != 0.0:
    raise ValueError("DeCo attention does not support dropout.")
  if is_causal:
    raise ValueError("DeCo attention supports dense non-causal attention only.")
  if enable_gqa:
    raise ValueError("DeCo attention supports dense MHA only.")
  if return_lse:
    raise ValueError("DeCo attention does not return LSE; Ring attention is not supported.")
  if cp_gqa_strategy is not None:
    raise ValueError("DeCo attention does not support context-parallel GQA strategies.")
  if _cp_config is not None and _cp_config.ring_degree > 1:
    raise ValueError("DeCo attention context parallelism requires pure Ulysses.")
  if scale is not None and (not math.isfinite(scale)
                            or abs(scale - _DECO_DEFAULT_SCALE) > _DECO_SCALE_TOLERANCE):
    raise ValueError(
      f"DeCo attention kernels are fixed to the default score scale {_DECO_DEFAULT_SCALE}, "
      f"got {scale}.")
  if any(x.device != query.device for x in tensors) or query.device.type != "cuda":
    raise ValueError("DeCo attention requires Q/K/V on one CUDA device.")


def _validate_runtime_config(api: Any, device: torch.device) -> tuple[str, int]:
  """Validate the configured ``pv_format``/``rank`` against the kernels offered on `device`.

  :param api: The loaded ``flashinfer.deco`` module.
  :param device: Device the call targets.
  :returns: The validated ``(pv_format, rank)`` pair.
  """
  pv_format = str(_DECO_CONFIG["pv_format"])
  rank = int(_DECO_CONFIG["rank"])
  key = (pv_format, rank)
  if key in _DECO_VALIDATED_CONFIGS:
    return key
  try:
    api.deco_attention_workspace_size(1,
                                      _DECO_HEAD_DIM,
                                      1,
                                      device,
                                      pv_format,
                                      backend_options={"rank": rank})
  except NotImplementedError as error:
    raise ValueError(
      f"DeCo attention configuration (pv_format={pv_format!r}, rank={rank}) is not supported "
      f"on {device}: {error}") from error
  _DECO_VALIDATED_CONFIGS.add(key)
  return key


def _workspace_bytes(api: Any, batch: int, seq_len: int, heads: int, device: torch.device,
                     pv_format: str, rank: int) -> int:
  return int(
    api.deco_attention_workspace_size(batch,
                                      seq_len,
                                      heads,
                                      device,
                                      pv_format,
                                      backend_options={"rank": rank}))


def _reserve_workspace(api: Any, device: torch.device, batch: int, seq_len: int, heads: int,
                       pv_format: str, rank: int) -> torch.Tensor:
  """Return a 256-byte aligned uint8 workspace, cached and grown per (device, pv, rank)."""
  device_index = _device_index(device)
  shape_key = (device_index, pv_format, rank, batch, seq_len, heads)
  needed = _DECO_WORKSPACE_BYTES.get(shape_key)
  if needed is None:
    needed = _workspace_bytes(api, batch, seq_len, heads, device, pv_format, rank)
    _DECO_WORKSPACE_BYTES[shape_key] = needed
  if needed > _DECO_WORKSPACE_CACHE_BYTES:
    return _aligned_tensor((needed, ), torch.uint8, device)
  key = (device_index, pv_format, rank)
  workspace = _DECO_WORKSPACES.get(key)
  if workspace is None or workspace.numel() < needed:
    workspace = _aligned_tensor((needed, ), torch.uint8, device)
    _DECO_WORKSPACES[key] = workspace
    _DECO_STATS["workspace_reallocs"] += 1
  return workspace


def _capture_guard(device: torch.device, pv_format: str, rank: int, shape: tuple[int, ...]) -> None:
  """Reject a first-use CUDA graph capture: the kernels compile and seed constants eagerly."""
  if not torch.cuda.is_available() or not torch.cuda.is_current_stream_capturing():
    return
  if (_device_index(device), pv_format, rank, shape) in _DECO_WARMED:
    return
  raise RuntimeError(
    "DeCo attention compiles its kernels and builds per-device constants on the first eager "
    "call; run the same shape, pv_format and rank once before capturing it in a CUDA graph.")


def _deco_kernel_launch(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pv_format: str,
                        rank: int) -> torch.Tensor:
  """Run the DeCo kernel on validated, aligned tensors (CUDA only)."""
  api = _load_deco_api()
  device = q.device
  shape = tuple(q.shape)
  _capture_guard(device, pv_format, rank, shape)
  workspace = _reserve_workspace(api, device, shape[0], shape[1], shape[2], pv_format, rank)
  out = _aligned_tensor(shape, q.dtype, device)
  result = api.deco_attention(q,
                              k,
                              v,
                              out=out,
                              workspace=workspace,
                              pv_format=pv_format,
                              backend_options={"rank": rank})
  _DECO_STATS["kernel_calls"] += 1
  _DECO_WARMED.add((_device_index(device), pv_format, rank, shape))
  return result


def _ensure_deco_op_defined() -> None:
  """Define the opaque ``torch.library`` op that keeps the CuTe DSL kernels compile-safe."""
  global _DECO_OP_DEFINED
  if _DECO_OP_DEFINED:
    return
  torch.library.define(
    _DECO_OP_NAME,
    "(Tensor q, Tensor k, Tensor v, str pv_format, int rank) -> Tensor",
  )

  @torch.library.impl(_DECO_OP_NAME, "CUDA")
  def _deco_op_impl(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pv_format: str,
                    rank: int) -> torch.Tensor:
    return _deco_kernel_launch(q, k, v, pv_format, rank)

  @torch.library.register_fake(_DECO_OP_NAME)
  def _deco_op_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pv_format: str,
                    rank: int) -> torch.Tensor:
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)

  _DECO_OP_DEFINED = True


def _deco_attention_op(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
  api = _load_deco_api()
  pv_format, rank = _validate_runtime_config(api, query.device)
  q = _prepare_input(query)
  k = _prepare_input(key)
  v = _prepare_input(value)
  _ensure_deco_op_defined()
  return torch.ops.cache_dit_deco_attention_ops.forward(q, k, v, pv_format, rank)


def _deco_attention_forward_op(
  ctx: torch.autograd.function.FunctionCtx,
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attn_mask: Optional[torch.Tensor] = None,
  dropout_p: float = 0.0,
  is_causal: bool = False,
  scale: Optional[float] = None,
  enable_gqa: bool = False,
  return_lse: bool = False,
  _save_ctx: bool = True,
  _cp_config: Optional["_ContextParallelConfig"] = None,
):
  """Adapt the standard CP forward-op signature to DeCo attention."""
  if return_lse:
    raise ValueError("DeCo attention does not return LSE; Ring attention is not supported.")
  return _deco_attention_op(query, key, value)


def _deco_attention_backward_op(
  ctx: torch.autograd.function.FunctionCtx,
  grad_out: torch.Tensor,
  *args,
):
  raise NotImplementedError("DeCo attention is inference-only; backward is not implemented.")


@_AttnBackendRegistry.register(
  _AttnBackend.DECO,
  constraints=[],
  supports_context_parallel=True,
  supports_return_lse=False,
)
def _deco_attention(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attn_mask: Optional[torch.Tensor] = None,
  dropout_p: float = 0.0,
  is_causal: bool = False,
  scale: Optional[float] = None,
  enable_gqa: bool = False,
  return_lse: bool = False,
  cp_gqa_strategy: Optional[str] = None,
  _cp_config: Optional["_ContextParallelConfig"] = None,
) -> torch.Tensor:
  """Run DeCo attention on eligible BF16 ``(B, S, H, 128)`` self-attention inputs.

  :param query: Query shaped ``(B, S, H, 128)``, BF16 on CUDA.
  :param key: Key shaped like query.
  :param value: Value shaped like query.
  :param attn_mask: Unsupported; must be ``None``.
  :param dropout_p: Unsupported; must be zero.
  :param is_causal: Unsupported; must be ``False``.
  :param scale: Unsupported unless ``None`` or ``1 / sqrt(128)``.
  :param enable_gqa: Unsupported; must be ``False``.
  :param return_lse: Unsupported; must be ``False``.
  :param cp_gqa_strategy: Unsupported; must be ``None``.
  :param _cp_config: Optional pure-Ulysses context parallel config.
  :returns: Attention output shaped ``(B, S, H, 128)``.
  """
  _validate_call(
    query,
    key,
    value,
    attn_mask,
    dropout_p,
    is_causal,
    scale,
    enable_gqa,
    return_lse,
    cp_gqa_strategy,
    _cp_config,
  )
  if _cp_config is None:
    return _deco_attention_op(query, key, value)
  return _context_parallel_attention(
    query,
    key,
    value,
    None,
    0.0,
    False,
    scale,
    False,
    False,
    None,
    forward_op=_deco_attention_forward_op,
    backward_op=_deco_attention_backward_op,
    _cp_config=_cp_config,
  )


__all__ = ["get_deco_config", "set_deco_config"]
