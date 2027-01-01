"""Adapted from diffusers config normalization and attention-backend checks."""

from typing import Optional

import torch

from ...logger import init_logger
from .config import _ContextParallelConfig

logger = init_logger(__name__)


def _normalize_parallel_config(config) -> _ContextParallelConfig:
  """Normalize diffusers or cache-dit CP configs into `_ContextParallelConfig`.

  :param config: Parallel config-like object from cache-dit or diffusers.
  :returns: Cache-dit owned internal `_ContextParallelConfig`.
  """

  if isinstance(config, _ContextParallelConfig):
    return config

  context_parallel_config = getattr(config, "context_parallel_config", None)
  if context_parallel_config is not None:
    return _normalize_context_parallel_config(context_parallel_config)

  if hasattr(config, "ring_degree") or hasattr(config, "ulysses_degree"):
    return _normalize_context_parallel_config(config)

  raise TypeError(f"Unsupported parallel config type: {type(config)}")


def _normalize_context_parallel_config(config) -> _ContextParallelConfig:
  if isinstance(config, _ContextParallelConfig):
    return config

  normalized = _ContextParallelConfig(
    ring_degree=getattr(config, "ring_degree", None),
    ulysses_degree=getattr(config, "ulysses_degree", None),
    convert_to_fp32=getattr(config, "convert_to_fp32", True),
    rotate_method=getattr(config, "rotate_method", "p2p"),
    mesh=getattr(config, "mesh", None),
    ulysses_anything=getattr(config, "ulysses_anything", False),
    quant_communicate_kwargs=dict(getattr(config, "quant_communicate_kwargs", {})),
    ulysses_async=getattr(config, "ulysses_async", False),
    ulysses_head_chunk=getattr(config, "ulysses_head_chunk", False),
    ulysses_head_chunk_groups=getattr(config, "ulysses_head_chunk_groups", 0),
    extra_kwargs=getattr(config, "extra_kwargs", None),
  )

  normalized._rank = getattr(config, "_rank", None)
  normalized._world_size = getattr(config, "_world_size", None)
  normalized._device = getattr(config, "_device", None)
  normalized._mesh = getattr(config, "_mesh", None) or normalized.mesh
  normalized._flattened_mesh = getattr(config, "_flattened_mesh", None)
  normalized._ring_mesh = getattr(config, "_ring_mesh", None)
  normalized._ulysses_mesh = getattr(config, "_ulysses_mesh", None)
  normalized._ring_local_rank = getattr(config, "_ring_local_rank", None)
  normalized._ulysses_local_rank = getattr(config, "_ulysses_local_rank", None)
  return normalized


def get_diffusers_attention_classes(attn_classes_extra: Optional[tuple] = None) -> tuple[type, ...]:
  """Load diffusers attention classes used by CP backend validation.

  :param attn_classes_extra: Optional additional attention-like classes.
  :returns: Tuple of diffusers attention classes.
  """

  from diffusers.models.attention_processor import Attention

  attention_classes: list[type] = [Attention]
  try:
    from diffusers.models.attention import AttentionModuleMixin

    attention_classes.append(AttentionModuleMixin)
  except ImportError:
    pass

  try:
    from diffusers.models.attention_processor import MochiAttention

    attention_classes.append(MochiAttention)
  except ImportError:
    pass

  attention_classes = list(dict.fromkeys(attention_classes))
  if attn_classes_extra is not None:
    attention_classes.extend(attn_classes_extra)
  return tuple(attention_classes)


def validate_context_parallel_return_lse(
  attention_backend: Optional[str | object],
  ring_degree: Optional[int],
) -> None:
  """Reject Ring attention configurations whose backend cannot return LSE.

  Ring attention (``ring_degree > 1``) always requests ``return_lse=True``
  (``context_parallel/ring.py``). Backends that reject ``return_lse=True`` must fail during
  context-parallel validation instead of inside the first ring iteration. Pure Ulysses
  (``ring_degree`` is None or 1) and unknown backend names are never rejected by this check.

  :param attention_backend: Resolved attention backend name or enum value.
  :param ring_degree: Ring degree of the CP layout; None or 1 disables the check.
  :raises ValueError: When Ring attention is enabled with a backend that cannot return LSE.
  """

  if attention_backend is None or (ring_degree or 1) <= 1:
    return
  from ...attention.backends.register import _AttnBackendRegistry

  if _AttnBackendRegistry.supports_return_lse(attention_backend):
    return
  backend_name = getattr(attention_backend, "value", attention_backend)
  raise ValueError(
    f"Ring attention (ring_degree={ring_degree}) requires return_lse=True, which attention "
    f"backend '{backend_name}' does not support. Use pure Ulysses context parallelism "
    "(e.g. --parallel-config 'ulysses=N') instead of ring, or choose an LSE-capable backend "
    "such as 'native'.")


def _model_attention_backends(
  model: torch.nn.Module,
  attention_classes: tuple[type, ...],
) -> list[str]:
  """Collect explicit attention backends from the CP target's attention modules only.

  ``validate_context_parallel_attention_backend`` is invoked with the transformer (or
  controlnet) that context parallelism targets, never with a whole pipeline. Restricting the
  scan to ``attention_classes`` (the same modules the CP runtime writes ``_cp_config`` to) keeps
  non-CP components such as a VAE or text encoder that may carry their own backend marker from
  affecting the Ring LSE gate.
  """

  backends: list[str] = []
  for module in model.modules():
    if not isinstance(module, attention_classes):
      continue
    processor = getattr(module, "processor", None)
    backend = getattr(processor, "_attention_backend", None) if processor is not None else None
    if backend is None:
      backend = getattr(module, "_attention_backend", None)
    backend = getattr(backend, "value", backend)
    if isinstance(backend, str):
      backends.append(backend)
  return backends


def _validate_model_ring_return_lse(
  model: torch.nn.Module,
  parallel_config: _ContextParallelConfig,
  attention_classes: tuple[type, ...],
) -> None:
  ring_degree = getattr(parallel_config, "ring_degree", None) or 1
  if ring_degree <= 1:
    return
  from ...attention.backends.register import _AttnBackendRegistry

  backends = _model_attention_backends(model, attention_classes)
  if not backends:
    backends = [_AttnBackendRegistry._active_backend.value]
  for backend in dict.fromkeys(backends):
    validate_context_parallel_return_lse(backend, ring_degree)


def validate_context_parallel_attention_backend(
  model: torch.nn.Module,
  parallel_config: _ContextParallelConfig,
  *,
  attn_classes_extra: Optional[tuple] = None,
) -> None:
  """Ensure diffusers attention processors use CP-compatible backends.

  :param model: Module tree to inspect.
  :param parallel_config: Cache-dit normalized parallel config.
  :param attn_classes_extra: Optional additional attention classes.
  """

  from ...attention.backends.register import _AttnBackendRegistry

  attention_classes = get_diffusers_attention_classes(attn_classes_extra=attn_classes_extra)
  for module in model.modules():
    if not isinstance(module, attention_classes):
      continue

    processor = getattr(module, "processor", None)
    if processor is None:
      continue
    if not hasattr(processor, "_attention_backend"):
      processor._attention_backend = None

    attention_backend = processor._attention_backend
    if attention_backend is None:
      attention_backend, _ = _AttnBackendRegistry.get_active_backend()

    try:
      attention_backend = _AttnBackendRegistry.normalize_backend(attention_backend)
    except ValueError as exc:
      compatible_backends = sorted(_AttnBackendRegistry.list_context_parallel_backends())
      raise ValueError(
        "Context parallelism requires a cache-dit registered attention backend. "
        f"Got unsupported backend: {attention_backend}. Compatible backends: {compatible_backends}."
      ) from exc
    _AttnBackendRegistry.ensure_backend_registered(attention_backend)

    if not _AttnBackendRegistry.is_context_parallel_available(attention_backend):
      compatible_backends = sorted(_AttnBackendRegistry.list_context_parallel_backends())
      raise ValueError(
        f"Context parallelism is enabled but attention processor '{processor.__class__.__name__}' "
        f"uses backend '{attention_backend.value}' which does not support context parallelism. "
        f"Compatible backends: {compatible_backends}.")
    if (parallel_config.ulysses_head_chunk
        and attention_backend.value not in _AttnBackendRegistry._bridge_to_diffusers):
      raise ValueError(
        f"Attention backend '{attention_backend.value}' is proxied through diffusers and does not "
        "support ulysses_head_chunk. Use a cache-dit registered attention backend instead.")
    break

  _validate_model_ring_return_lse(model, parallel_config, attention_classes)
