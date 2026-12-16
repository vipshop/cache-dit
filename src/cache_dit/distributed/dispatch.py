from collections.abc import Callable

import torch
from diffusers.models.modeling_utils import ModelMixin
from .backend import ParallelismBackend
from .config import ParallelismConfig
from ..utils import maybe_empty_cache
from ..utils import check_text_encoder
from ..utils import check_auto_encoder
from ..utils import check_controlnet
from ..utils import check_parallelized
from ..logger import init_logger

logger = init_logger(__name__)


def enable_parallelism(
  transformer: torch.nn.Module | ModelMixin,
  parallelism_config: ParallelismConfig,
) -> torch.nn.Module:
  """Enable cache-dit parallelism on one transformer and any configured extra modules.

  :param transformer: Transformer module to parallelize.
  :param parallelism_config: Validated parallelism configuration describing the target layout.
  :returns: The parallelized transformer module.
  """

  transformer = _enable_parallelism([transformer], parallelism_config,
                                    parallelism_config.extra_parallel_modules)[0]
  if getattr(parallelism_config, "tp_overlap", False):
    from .tp_overlap import enable_tp_overlap

    enable_tp_overlap([transformer])
  return transformer


def _prepare_tp_planners(
  transformers: list[torch.nn.Module],
  parallelism_config: ParallelismConfig,
  extra_parallel_modules: list[torch.nn.Module],
) -> dict[torch.nn.Module, Callable[..., torch.nn.Module]]:
  pending_transformers = dict.fromkeys(transformer for transformer in transformers
                                       if not check_parallelized(transformer))
  if not pending_transformers:
    # `_apply_parallelism` also skips extras once every transformer is already parallelized.
    return {}

  from .text_encoders.dispatch import _prepare_text_encoder_tp
  from .transformers.dispatch import _prepare_transformer_tp

  tp_apply_by_module = {}
  local_components = []
  if parallelism_config.tp_enabled():
    for transformer in pending_transformers:
      tp_apply_by_module[transformer], uses_local = _prepare_transformer_tp(
        transformer, parallelism_config)
      if uses_local:
        local_components.append(transformer)

  for module in extra_parallel_modules:
    if (check_text_encoder(module) and not check_parallelized(module)
        and module not in tp_apply_by_module):
      tp_apply_by_module[module], uses_local = _prepare_text_encoder_tp(module, parallelism_config)
      if uses_local:
        local_components.append(module)

  if not local_components:
    raise ValueError("local_weight_shards requires a selected TP planner with CPU weight sharding "
                     "support.")
  logger.info("local_weight_shards: preflight passed for %s.",
              ", ".join(type(module).__name__ for module in local_components))
  return tp_apply_by_module


def _enable_parallelism(
  transformers: list[torch.nn.Module],
  parallelism_config: ParallelismConfig,
  extra_parallel_modules: list[str | torch.nn.Module] | None,
  *,
  _pipeline_cfg: bool = False,
) -> list[torch.nn.Module]:
  if getattr(parallelism_config, "cfg_size", None) == 2 and not _pipeline_cfg:
    raise ValueError("CFG parallelism requires cache_dit.enable_cache() on a complete pipeline.")
  extra_modules = [] if extra_parallel_modules is None else extra_parallel_modules
  assert isinstance(
    extra_modules,
    list), "extra_parallel_modules should be a list of module names or module instances."

  tp_apply_by_module = {}
  if parallelism_config.local_weight_shards:
    # Finish every local weight check before the first CP or TP hook is installed.
    tp_apply_by_module = _prepare_tp_planners(transformers, parallelism_config, extra_modules)

  parallelism_config.extra_parallel_modules = extra_parallel_modules
  return [
    _apply_parallelism(transformer, parallelism_config, extra_modules, tp_apply_by_module)
    for transformer in transformers
  ]


def _apply_parallelism(
  transformer: torch.nn.Module | ModelMixin,
  parallelism_config: ParallelismConfig,
  extra_parallel_modules: list[torch.nn.Module],
  tp_apply_by_module: dict[torch.nn.Module, Callable[..., torch.nn.Module]],
) -> torch.nn.Module:
  assert isinstance(
    transformer,
    (torch.nn.Module,
     ModelMixin)), ("transformer must be an instance of torch.nn.Module or ModelMixin, "
                    f"but got {type(transformer)}")
  # CFG is optional on legacy/config-like objects used by existing CP/TP callers.
  cfg_enabled = getattr(parallelism_config, "cfg_size", None) == 2
  if getattr(transformer, "_is_parallelized", False):
    if cfg_enabled and getattr(transformer, "_parallelism_config", None) is not parallelism_config:
      raise ValueError(
        "The transformer retains a different model-parallel topology; reload it or reuse its original ParallelismConfig."
      )
    logger.warning("The transformer is already parallelized. Skipping parallelism enabling.")
    return transformer

  from ..attention import _maybe_register_custom_attn_backends, set_attn_backend

  # Ensure custom attention backends are registered in cache-dit.
  _maybe_register_custom_attn_backends()

  def _set_module_attn_backend(module: torch.nn.Module | ModelMixin) -> None:
    attention_backend = parallelism_config.attention_backend
    backend = ParallelismBackend.canonicalize(parallelism_config.backend)
    if (attention_backend is None and isinstance(module, ModelMixin)
        and hasattr(module, "set_attention_backend")
        and backend in (ParallelismBackend.CACHE_DIT, ParallelismBackend.NATIVE_HYBRID)):
      attention_backend = "native"

    set_attn_backend(module, attention_backend=attention_backend)

  # Parallelize Transformer: The check of parallelism backend is only for transformer
  # here. Text Encoder and VAE does not have different parallelism backends now.
  from .transformers import parallelize_transformer

  transformer = parallelize_transformer(
    transformer=transformer,
    parallelism_config=parallelism_config,
    tp_apply=tp_apply_by_module.get(transformer),
  )
  if cfg_enabled:
    # These sharded parameters and CP hooks survive disable_cache().
    transformer._cache_dit_preserve_model_parallel = True

  for module in extra_parallel_modules:
    if check_parallelized(module):
      continue
    if check_text_encoder(module):
      from .text_encoders import parallelize_text_encoder

      parallelize_text_encoder(
        text_encoder=module,
        parallelism_config=parallelism_config,
        tp_apply=tp_apply_by_module.get(module),
      )
    elif check_controlnet(module):
      from .controlnets import parallelize_controlnet

      parallelize_controlnet(controlnet=module, parallelism_config=parallelism_config)
      _set_module_attn_backend(module)
    elif check_auto_encoder(module):
      from .autoencoders import parallelize_autoencoder

      parallelize_autoencoder(auto_encoder=module, parallelism_config=parallelism_config)

  # Set attention backend for both context parallelism and tensor parallelism if the
  # transformer is from diffusers and supports setting attention backend.
  _set_module_attn_backend(transformer)

  transformer._extra_parallel_modules = extra_parallel_modules  # type: ignore[attr-defined]
  # NOTE: Workaround for potential memory peak issue after parallelism
  # enabling, specially for tensor parallelism in native pytorch backend.
  maybe_empty_cache()

  return transformer


def remove_parallelism_stats(
  module: torch.nn.Module,
  *,
  release_overlap: bool = True,
) -> torch.nn.Module:
  """Remove cache-dit parallelism bookkeeping attributes from a module tree.

  Structural TP-SP hooks and ``_cache_dit_tp_runtime`` are intentionally preserved because
  sharded ``TensorParallelLinear`` layers still depend on them for uncached inference; call
  :func:`remove_sequence_parallel_hooks` explicitly to strip them.

  :param module: Module whose parallelism metadata should be cleared.
  :param release_overlap: Whether to also close active ``tp_overlap`` sessions.
  :returns: The same module with cache-dit parallelism markers removed.
  """

  if release_overlap:
    from .tp_overlap import release_tp_overlap

    release_tp_overlap(module)

  if not getattr(module, "_is_parallelized", False):
    return module

  from .context_parallel.sharding import _remove_uaa_split_hook
  from .context_parallel.hooks import unwrap_module

  def _remove_parallel_stats(module: torch.nn.Module) -> None:
    target = unwrap_module(module)
    owners = (module, target) if target is not module else (module, )
    if any(getattr(owner, "_cache_dit_preserve_model_parallel", False) for owner in owners):
      return
    for owner in owners:
      for attr in (
          "_is_parallelized",
          "_parallelism_config",
          "_parallelized_component",
      ):
        if attr in owner.__dict__:
          delattr(owner, attr)
    _remove_uaa_split_hook(target)

    # Only use 1 depth for the recursion of removing parallel stats in extra sub modules,
    # since the extra parallel modules should not have nested extra parallel modules.
    extra_parallel_modules = getattr(target, "_extra_parallel_modules", [])
    for extra_module in extra_parallel_modules:
      _remove_parallel_stats(extra_module)

    for owner in owners:
      if "_extra_parallel_modules" in owner.__dict__:
        delattr(owner, "_extra_parallel_modules")

  _remove_parallel_stats(module)

  return module
