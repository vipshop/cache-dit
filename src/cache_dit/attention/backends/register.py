import inspect
import os
import re
from enum import Enum
from typing import Any, Callable, Optional

import torch

from ...logger import init_logger
from ...distributed.context_parallel import (
  _ContextParallelConfig,
  _normalize_parallel_config,
  RingAttention,
  UlyssesAttention,
  UlyssesAttentionHeadChunk,
  USPAttention,
)
from ...distributed.context_parallel.ulysses import _validate_head_chunk_quantized_dtype

logger = init_logger(__name__)
_TRUE_VALUES = {"1", "true", "yes", "on"}
_CACHE_DIT_ATTN_BACKEND_ENV = "CACHE_DIT_ATTN_BACKEND"
_CACHE_DIT_ATTN_CHECKS_ENV = "CACHE_DIT_ATTN_CHECKS"


def _head_chunk_groups_are_chunked(_cp_config: "_ContextParallelConfig", forward_op,
                                   query: torch.Tensor) -> bool:
  """Whether this configuration actually splits the local heads into several groups.

  A single group is the standard Ulysses protocol, so dispatching it through
  ``UlyssesAttentionHeadChunk`` only adds an autograd boundary plus the schedule check. Configurations
  that always resolve to G1 from rank-invariant settings take the standard path directly. Device-
  dependent auto decisions stay on the chunked entry, where one cross-rank schedule check runs before
  either the chunked pipeline or the G1 delegation.

  :param _cp_config: Runtime context parallel config.
  :param forward_op: Regular backend forward op, used for rank-invariant backend dispatch.
  :param query: Query shaped ``(B,S_LOCAL,H_GLOBAL,D)``.
  :returns: True when the chunked entry must resolve and validate the schedule.
  """
  requested = int(getattr(_cp_config, "ulysses_head_chunk_groups", 0) or 0)
  if requested == 1:
    return False
  if requested > 1:
    return True
  # Auto UAA depends on gathered per-rank sizes, except when post-TP heads do not divide the
  # Ulysses degree: head-chunk cannot chunk uneven heads, so fall back to standard UAA Ulysses.
  if getattr(_cp_config, "ulysses_anything", False):
    return query.dim() != 4 or query.shape[2] % _cp_config.ulysses_degree == 0
  forward_op_name = getattr(forward_op, "__name__", None) or repr(forward_op)
  if forward_op_name == "_ffpa_attention_forward_op":
    return _cp_config.ulysses_degree == 4
  if forward_op_name == "_native_attention_forward_op":
    return _cp_config.ulysses_degree == 2
  if forward_op_name in ("_flash_attention_forward_op", "_flashinfer_attention_forward_op"):
    return False
  return True


def _probe_supports_enable_gqa() -> bool:
  # enable_gqa was added to SDPA in torch 2.5. Recent torch builds expose SDPA
  # as a C builtin without a Python signature, so signature probing alone fails
  # and must fall back to a version check.
  try:
    return "enable_gqa" in inspect.signature(
      torch.nn.functional.scaled_dot_product_attention).parameters
  except (TypeError, ValueError):
    match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    return match is not None and tuple(int(g) for g in match.groups()) >= (2, 5)


# Probed once at import: probing `inspect.signature` per call breaks
# torch.compile tracing from every dispatch site (gb0191) - dynamo traces
# through `lru_cache` wrappers, and the probe unwraps the builtin to an
# `id()`-based pseudo signature, so caching the probe cannot hide it from the
# tracer. The answer cannot change within a process unless something
# monkeypatches `scaled_dot_product_attention` after import, which nothing in
# cache-dit does. Other runtime probes follow the same rule;
# `_maybe_register_diffusers_backend_proxy` probes only at registration time.
_SUPPORTS_ENABLE_GQA = _probe_supports_enable_gqa()


def _supports_enable_gqa() -> bool:
  return _SUPPORTS_ENABLE_GQA


class _AttnBackend(str, Enum):
  """Cache-DiT owned attention backend identifiers."""

  NATIVE = "native"
  FLASH = "flash"
  FLASH_VARLEN = "flash_varlen"
  FLASHINFER = "flashinfer"
  SAGE = "sage"
  SAGE3 = "sage3"
  SOL_ATTN = "sol_attn"
  DECO = "deco"
  _FLASH_3 = "_flash_3"
  _SDPA_CUDNN = "_sdpa_cudnn"
  FFPA = "ffpa"
  FFPA_FP8 = "ffpa_fp8"
  FFPA_FP4 = "ffpa_fp4"
  FFPA_FP8_PER_BLOCK = "ffpa_fp8_per_block"
  _NATIVE_NPU = "_native_npu"
  _NPU_FIA = "_npu_fia"
  _MINDIESD_LASER = "_mindiesd_laser"


# Backends whose attention function or context-parallel forward op cannot return log-sum-exp
# (`return_lse=True` raises or returns a single tensor). Ring attention always requests
# `return_lse=True` (distributed/context_parallel/ring.py), so these backends must fail fast
# before the first ring iteration instead of inside the model forward:
# - sol_attn.py / sage3.py / cudnn.py: forward op raises ValueError on return_lse=True;
# - deco.py: forward op raises ValueError on return_lse=True and rejects Ring;
# - ffpa.py: all four variants raise ValueError and the CP forward op ignores return_lse;
# - flash_varlen.py: raises ValueError on return_lse=True;
# - flashinfer.py: rejects return_lse=True and ring_degree > 1;
# - npu.py: all three NPU variants raise ValueError on return_lse=True.
# The set mirrors the `supports_return_lse=False` registration flags and stays authoritative for
# backends whose optional dependency is not installed (their registration decorators never run).
# Backends absent from this set (including unknown or downstream custom names) are treated as
# supported so the Ring gate never rejects an untested backend.
_RETURN_LSE_UNSUPPORTED_BACKENDS: frozenset[str] = frozenset({
  _AttnBackend.SOL_ATTN.value,
  _AttnBackend.DECO.value,
  _AttnBackend.SAGE3.value,
  _AttnBackend._SDPA_CUDNN.value,
  _AttnBackend.FFPA.value,
  _AttnBackend.FFPA_FP8.value,
  _AttnBackend.FFPA_FP4.value,
  _AttnBackend.FFPA_FP8_PER_BLOCK.value,
  _AttnBackend.FLASH_VARLEN.value,
  _AttnBackend.FLASHINFER.value,
  _AttnBackend._NATIVE_NPU.value,
  _AttnBackend._NPU_FIA.value,
  _AttnBackend._MINDIESD_LASER.value,
})


def _default_active_backend() -> _AttnBackend:
  try:
    return _AttnBackend(os.getenv(_CACHE_DIT_ATTN_BACKEND_ENV, _AttnBackend.NATIVE.value))
  except ValueError:
    logger.warning(f"Unsupported {_CACHE_DIT_ATTN_BACKEND_ENV} value, falling back to native.")
    return _AttnBackend.NATIVE


def _resolve_cp_config(
  _cp_config: Optional[Any] = None,
  _parallel_config: Optional[Any] = None,
) -> Optional[_ContextParallelConfig]:
  if _cp_config is not None and _parallel_config is not None and _cp_config is not _parallel_config:
    logger.warning("Both _cp_config and legacy _parallel_config were provided; "
                   "preferring _cp_config.")

  config = _cp_config if _cp_config is not None else _parallel_config
  if config is None:
    return None
  if isinstance(config, _ContextParallelConfig):
    return config
  return _normalize_parallel_config(config)


class _AttnBackendRegistry:
  _backends: dict[_AttnBackend, Callable[..., torch.Tensor]] = {}
  _constraints: dict[_AttnBackend, list[Callable[..., None]]] = {}
  _supported_arg_names: dict[_AttnBackend, set[str]] = {}
  _supports_context_parallel: set[str] = set()
  _bridge_to_diffusers: set[str] = set()
  _no_return_lse: set[str] = set()
  _active_backend: _AttnBackend = _default_active_backend()
  _checks_enabled: bool = os.getenv(_CACHE_DIT_ATTN_CHECKS_ENV, "0").lower() in _TRUE_VALUES

  @classmethod
  def normalize_backend(cls, backend: str | _AttnBackend) -> _AttnBackend:
    if isinstance(backend, _AttnBackend):
      return backend
    return _AttnBackend(backend)

  @classmethod
  def register(
    cls,
    backend: str | _AttnBackend,
    constraints: Optional[list[Callable[..., None]]] = None,
    supports_context_parallel: bool = False,
    bridge_to_diffusers: bool = True,
    supports_return_lse: bool = True,
  ):

    backend_name = cls.normalize_backend(backend)

    def decorator(func: Callable[..., torch.Tensor]):
      cls._backends[backend_name] = func
      cls._constraints[backend_name] = constraints or []
      cls._supported_arg_names[backend_name] = set(inspect.signature(func).parameters.keys())
      if supports_context_parallel:
        cls._supports_context_parallel.add(backend_name.value)
      else:
        cls._supports_context_parallel.discard(backend_name.value)
      if bridge_to_diffusers:
        cls._bridge_to_diffusers.add(backend_name.value)
      else:
        cls._bridge_to_diffusers.discard(backend_name.value)
      if supports_return_lse:
        cls._no_return_lse.discard(backend_name.value)
      else:
        cls._no_return_lse.add(backend_name.value)
      return func

    return decorator

  @classmethod
  def get_active_backend(cls) -> tuple[_AttnBackend, Callable[..., torch.Tensor]]:
    cls.ensure_backend_registered(cls._active_backend)
    return cls._active_backend, cls._backends[cls._active_backend]

  @classmethod
  def set_active_backend(cls, backend: str | _AttnBackend) -> None:
    cls._active_backend = cls.normalize_backend(backend)
    cls.ensure_backend_registered(cls._active_backend)

  @classmethod
  def get_backend(cls, backend: str | _AttnBackend) -> Optional[Callable[..., torch.Tensor]]:
    backend_name = cls.normalize_backend(backend)
    cls.ensure_backend_registered(backend_name)
    return cls._backends.get(backend_name)

  @classmethod
  def get_constraints(cls, backend: str | _AttnBackend) -> list[Callable[..., None]]:
    return cls._constraints.get(cls.normalize_backend(backend), [])

  @classmethod
  def get_supported_arg_names(cls, backend: str | _AttnBackend) -> set[str]:
    return cls._supported_arg_names.get(cls.normalize_backend(backend), set())

  @classmethod
  def list_context_parallel_backends(cls) -> list[str]:
    return sorted(cls._supports_context_parallel)

  @classmethod
  def list_bridge_backends(cls) -> list[_AttnBackend]:
    return [backend for backend in cls._backends if backend.value in cls._bridge_to_diffusers]

  @classmethod
  def ensure_backend_registered(cls, backend: str | _AttnBackend) -> bool:
    backend_name = cls.normalize_backend(backend)
    if backend_name in cls._backends:
      return True
    return _maybe_register_diffusers_backend_proxy(backend_name)

  @classmethod
  def is_context_parallel_available(cls, backend: str | _AttnBackend) -> bool:
    backend_name = cls.normalize_backend(backend)
    cls.ensure_backend_registered(backend_name)
    return backend_name.value in cls._supports_context_parallel

  @classmethod
  def supports_return_lse(cls, backend: str | _AttnBackend) -> bool:
    """Whether `backend` can return log-sum-exp, which Ring attention requires.

    Unknown or not-yet-registered backend names are treated as supported so downstream/custom
    backends are never rejected by the Ring LSE gate.

    :param backend: Attention backend name or enum value.
    :returns: True unless `backend` is explicitly known to reject ``return_lse=True``.
    """

    name = getattr(backend, "value", backend)
    if not isinstance(name, str):
      return True
    try:
      backend_name = cls.normalize_backend(name)
    except ValueError:
      return True
    return (backend_name.value not in _RETURN_LSE_UNSUPPORTED_BACKENDS
            and backend_name.value not in cls._no_return_lse)


def _maybe_register_diffusers_backend_proxy(backend: _AttnBackend) -> bool:
  try:
    from diffusers.models.attention_dispatch import (
      AttentionBackendName as _DiffusersAttentionBackendName,
      _AttentionBackendRegistry as _DiffusersAttentionBackendRegistry,
      dispatch_attention_fn as _diffusers_dispatch_attention_fn,
    )
  except ImportError:
    return False

  try:
    diffusers_backend = _DiffusersAttentionBackendName(backend.value)
  except ValueError:
    return False

  if diffusers_backend not in _DiffusersAttentionBackendRegistry._backends:
    return False

  def _diffusers_attention_proxy(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
    attention_kwargs: Optional[dict[str, Any]] = None,
    _cp_config: Optional["_ContextParallelConfig"] = None,
    _parallel_config: Optional["_ContextParallelConfig"] = None,
  ) -> torch.Tensor:
    cp_config = _resolve_cp_config(
      _cp_config=_cp_config,
      _parallel_config=_parallel_config,
    )
    if cp_config is not None and cp_config.ulysses_head_chunk:
      raise ValueError(
        f"Attention backend '{backend.value}' is proxied through diffusers and does not support "
        "ulysses_head_chunk. Use a cache-dit registered attention backend instead.")
    return _diffusers_dispatch_attention_fn(
      query,
      key,
      value,
      attn_mask=attn_mask,
      dropout_p=dropout_p,
      is_causal=is_causal,
      scale=scale,
      enable_gqa=enable_gqa,
      attention_kwargs=attention_kwargs,
      backend=diffusers_backend,
      parallel_config=cp_config,
    )

  _AttnBackendRegistry._backends[backend] = _diffusers_attention_proxy
  _AttnBackendRegistry._constraints[backend] = list(
    _DiffusersAttentionBackendRegistry._constraints.get(diffusers_backend, []))
  _AttnBackendRegistry._supported_arg_names[backend] = set(
    inspect.signature(_diffusers_attention_proxy).parameters.keys())
  if _DiffusersAttentionBackendRegistry._is_context_parallel_available(diffusers_backend):
    _AttnBackendRegistry._supports_context_parallel.add(backend.value)
  _AttnBackendRegistry._bridge_to_diffusers.discard(backend.value)
  return True


# Helper checks moved from former _attention_dispatch.py
def _check_device(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs) -> None:
  if query.device != key.device or query.device != value.device:
    raise ValueError("Query, key, and value must be on the same device.")
  if query.dtype != key.dtype or query.dtype != value.dtype:
    raise ValueError("Query, key, and value must have the same dtype.")


def _check_device_cuda(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                       **kwargs) -> None:
  _check_device(query, key, value)
  if query.device.type != "cuda":
    raise ValueError("Query, key, and value must be on a CUDA device.")


def _check_qkv_dtype_bf16_or_fp16(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  **kwargs,
) -> None:
  if query.dtype != key.dtype or query.dtype != value.dtype:
    raise ValueError("Query, key, and value must have the same dtype.")
  if query.dtype not in (torch.bfloat16, torch.float16):
    raise ValueError("Query, key, and value must be either bfloat16 or float16.")


def _check_shape(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attn_mask: Optional[torch.Tensor] = None,
  **kwargs,
) -> None:
  if query.shape[-1] != key.shape[-1]:
    raise ValueError("Query and key must have the same head dimension.")
  if key.shape[-3] != value.shape[-3]:
    raise ValueError("Key and value must have the same sequence length.")
  if attn_mask is not None and attn_mask.shape[-1] != key.shape[-3]:
    raise ValueError("Attention mask must match the key's sequence length.")


# Context-parallel dispatcher helper moved here so backends can import it
def _context_parallel_attention(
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
  *,
  forward_op,
  backward_op,
  _cp_config: Optional["_ContextParallelConfig"] = None,
):
  if attn_mask is not None:
    forward_op_name = forward_op.__name__
    # allowlist of forward op names that support attn_mask
    _ATTENTION_OPS_ALLOW_ATTN_MASK = [
      "_native_attention_forward_op",
      "_cudnn_attention_forward_op",
      "_flash_varlen_attention_forward_op",
      "_npu_attention_forward_op",
      "_npu_fused_infer_attention_forward_op",
    ]
    if forward_op_name not in _ATTENTION_OPS_ALLOW_ATTN_MASK:
      raise ValueError("Templated context parallel attention with attn_mask "
                       "is only supported for native attention backend.")
  if is_causal:
    raise ValueError("Causal attention is not yet supported for templated attention.")
  if cp_gqa_strategy not in (None, "replicate_kv_sequence", "group_aligned_flash_varlen"):
    raise ValueError(f"Unsupported CP GQA strategy: {cp_gqa_strategy}.")
  if enable_gqa and cp_gqa_strategy is None:
    raise ValueError("GQA is not yet supported for templated attention.")

  if _cp_config is None:
    raise ValueError("Context parallel config must be provided for templated attention.")

  if _cp_config.ring_degree > 1 and _cp_config.ulysses_degree > 1:
    if cp_gqa_strategy is not None:
      raise ValueError("CP GQA strategy is only supported for pure Ulysses attention.")
    return USPAttention.apply(
      query,
      key,
      value,
      attn_mask,
      dropout_p,
      is_causal,
      scale,
      enable_gqa,
      return_lse,
      forward_op,
      backward_op,
      _cp_config,
    )
  elif _cp_config.ring_degree > 1:
    if cp_gqa_strategy is not None:
      raise ValueError("CP GQA strategy is only supported for pure Ulysses attention.")
    return RingAttention.apply(
      query,
      key,
      value,
      attn_mask,
      dropout_p,
      is_causal,
      scale,
      enable_gqa,
      return_lse,
      forward_op,
      backward_op,
      _cp_config,
    )
  elif _cp_config.ulysses_degree > 1:
    if getattr(_cp_config, "ulysses_head_chunk", False):
      # The quantized communicator only accepts bf16, and this must hold even when the resolved
      # grouping is G1 and the standard path runs instead.
      _validate_head_chunk_quantized_dtype(_cp_config, query)
      if _head_chunk_groups_are_chunked(_cp_config, forward_op, query):
        return UlyssesAttentionHeadChunk.apply(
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
          forward_op,
          backward_op,
          _cp_config,
        )
    return UlyssesAttention.apply(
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
      forward_op,
      backward_op,
      _cp_config,
    )
  else:
    raise ValueError("Reaching this branch of code is unexpected. Please report a bug.")


# Dispatcher moved here
def _dispatch_attention_fn(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attn_mask: Optional[torch.Tensor] = None,
  dropout_p: float = 0.0,
  is_causal: bool = False,
  scale: Optional[float] = None,
  enable_gqa: bool = False,
  attention_kwargs: Optional[dict[str, Any]] = None,
  cp_gqa_strategy: Optional[str] = None,
  *,
  backend: Optional[str | _AttnBackend] = None,
  cp_config: Optional[_ContextParallelConfig] = None,
  parallel_config: Optional[_ContextParallelConfig] = None,
) -> torch.Tensor:
  attention_kwargs = attention_kwargs or {}
  cp_config = _resolve_cp_config(
    _cp_config=cp_config,
    _parallel_config=parallel_config,
  )

  if backend is None:
    backend_name, backend_fn = _AttnBackendRegistry.get_active_backend()
  else:
    backend_name = _AttnBackendRegistry.normalize_backend(backend)
    if not _AttnBackendRegistry.ensure_backend_registered(backend_name):
      raise ValueError(f"Backend {backend_name.value} is not registered.")
    backend_fn = _AttnBackendRegistry.get_backend(backend_name)
    if backend_fn is None:
      raise ValueError(f"Backend {backend_name.value} is not registered.")

  kwargs = {
    "query": query,
    "key": key,
    "value": value,
    "attn_mask": attn_mask,
    "dropout_p": dropout_p,
    "is_causal": is_causal,
    "scale": scale,
    **attention_kwargs,
    "cp_gqa_strategy": cp_gqa_strategy,
    "_cp_config": cp_config,
  }
  if _supports_enable_gqa():
    kwargs["enable_gqa"] = enable_gqa

  if _AttnBackendRegistry._checks_enabled:
    supported_arg_names = _AttnBackendRegistry.get_supported_arg_names(backend_name)
    removed_kwargs = set(kwargs) - supported_arg_names
    if removed_kwargs:
      logger.warning(
        f"Removing unsupported arguments for attention backend {backend_name.value}: {removed_kwargs}."
      )
    for check in _AttnBackendRegistry.get_constraints(backend_name):
      check(**kwargs)

  kwargs = {
    key: value
    for key, value in kwargs.items()
    if key in _AttnBackendRegistry.get_supported_arg_names(backend_name)
  }
  return backend_fn(**kwargs)
