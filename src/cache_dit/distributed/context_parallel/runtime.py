"""Adapted from diffusers' parallelism enablement entrypoint for model modules."""

import dataclasses
from typing import Any, Dict, Optional

import torch
from diffusers import ModelMixin
from ...logger import init_logger
from ..topology import warn_if_cross_numa
from .config import (
  _ContextParallelModelPlan,
  _ContextParallelConfig,
)
from .sharding import _apply_context_parallel, _remove_uaa_split_hook
from .diffusers_bridge import (
  _normalize_parallel_config,
  get_diffusers_attention_classes,
  validate_context_parallel_attention_backend,
)

logger = init_logger(__name__)


def _tensor_shapes_key(value):
  if isinstance(value, torch.Tensor):
    return value.shape
  if isinstance(value, (tuple, list)):
    return tuple(_tensor_shapes_key(item) for item in value)
  if isinstance(value, dict):
    return tuple((key, _tensor_shapes_key(item)) for key, item in value.items())
  return None


def _uaa_slot_name(
  model: torch.nn.Module,
  module_name: str,
  repeated_blocks: set[str],
) -> str:
  if not repeated_blocks or not module_name:
    return module_name
  parts: list[str] = []
  current = model
  for part in module_name.split("."):
    child = current._modules[part]
    is_repeated = (isinstance(current, torch.nn.ModuleList)
                   and child.__class__.__name__ in repeated_blocks)
    parts.append("*" if is_repeated else part)
    current = child
  return ".".join(parts)


def _install_uaa_split_cache(
  model: torch.nn.Module,
  config: _ContextParallelConfig,
) -> list[Any] | None:
  _remove_uaa_split_hook(model)
  if not config.ulysses_anything:
    return None

  # Share one `[global_shape_key, slot_splits]` box across the root hook, attention views, and
  # gather hooks. PyTorch runs `prepend=True` pre-hooks before `HookRegistry`'s rewritten
  # `forward`, so every CP rank sees identical unsharded input shapes and invalidates in lockstep.
  uaa_cache: list[Any] = [None, {}]
  config._uaa_cache = uaa_cache

  @torch.compiler.disable
  def _uaa_begin_forward(_module, args, kwargs):
    key = (_tensor_shapes_key(args), _tensor_shapes_key(kwargs))
    if key != uaa_cache[0]:
      uaa_cache[0] = key
      uaa_cache[1].clear()

  model._uaa_split_hook = model.register_forward_pre_hook(
    _uaa_begin_forward,
    with_kwargs=True,
    prepend=True,
  )
  return uaa_cache


# Adapted from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/modeling_utils.py#L1510
def _enable_context_parallelism(
  model: ModelMixin | torch.nn.Module,  # e.g Transformer
  *,
  config: _ContextParallelConfig,
  cp_plan: Optional[Dict[str, _ContextParallelModelPlan]] = None,
  attn_classes_extra: Optional[tuple] = None,
):
  logger.debug("Dispatch parallelism using the cache-dit internal context parallelism api.")

  if not torch.distributed.is_available() or not torch.distributed.is_initialized():
    raise RuntimeError(
      "torch.distributed must be available and initialized before calling `enable_parallelism`.")

  config = _normalize_parallel_config(config)

  rank = torch.distributed.get_rank()
  world_size = torch.distributed.get_world_size()
  device_type = torch._C._get_accelerator().type
  device_module = torch.get_device_module(device_type)
  device = torch.device(device_type, rank % device_module.device_count())

  validate_context_parallel_attention_backend(
    model,
    config,
    attn_classes_extra=attn_classes_extra,
  )

  # NOTE(DefTruth): Allow user to pass in a custom mesh outside this function.
  # We only create a new mesh when `config._mesh` is None. So, that we can
  # support both custom mesh (e.g, hybrid parallelism) and auto-created mesh.
  if config._mesh is None:
    mesh = torch.distributed.device_mesh.init_device_mesh(
      device_type=device_type,
      mesh_shape=config.mesh_shape,
      mesh_dim_names=config.mesh_dim_names,
    )
    config.setup(rank, world_size, device, mesh=mesh)
  elif config._rank is None or config._world_size is None or config._device is None:
    config.setup(rank, world_size, device, mesh=config._mesh)

  if rank == 0 and config._flattened_mesh is not None:
    warn_if_cross_numa(config._flattened_mesh.mesh.flatten().tolist())

  if cp_plan is None and model._cp_plan is None:
    raise ValueError(
      "`cp_plan` must be provided either as an argument or set in the model's `_cp_plan` attribute."
    )
  cp_plan = cp_plan if cp_plan is not None else model._cp_plan

  # Re-enabling context parallelism on an owner that still carries the previous CP hooks would
  # collide on the stable hook names; detach the old hooks before installing the new ones.
  if (getattr(model, "_cp_config", None) is not None
      or getattr(model, "_parallel_config", None) is not None):
    from .sharding import _remove_context_parallel

    _remove_context_parallel(model, getattr(model, "_cp_plan", None))
  model._cp_plan = cp_plan

  uaa_cache = _install_uaa_split_cache(model, config)

  # `_cp_config` is the primary cache-dit runtime attribute. `_parallel_config`
  # intentionally aliases the same object for diffusers-style call sites that
  # dereference `parallel_config.context_parallel_config`; cache-dit's
  # `_ContextParallelConfig.context_parallel_config` returns `self` to preserve
  # that access pattern without an extra wrapper object.
  model._cp_config = config  # type: ignore[attr-defined]
  model._parallel_config = config  # type: ignore[attr-defined]

  attention_classes = get_diffusers_attention_classes(attn_classes_extra=attn_classes_extra)
  repeated_blocks = set(getattr(model, "_repeated_blocks", None) or ())
  slot_views: dict[str, _ContextParallelConfig] = {}

  for module_name, module in model.named_modules():
    if not isinstance(module, attention_classes):
      continue

    processor = getattr(module, "processor", None)
    if processor is None:
      continue
    if uaa_cache is None:
      processor._cp_config = config
      processor._parallel_config = config
      continue
    slot = _uaa_slot_name(model, module_name, repeated_blocks)
    prev = getattr(processor, "_cp_config", None)
    if getattr(prev, "_uaa_cache", None) is uaa_cache:
      # Shared processor across distinct slots cannot pin one cache slot; downgrade to unslotted.
      target = prev if prev._uaa_slot == slot else config
    elif slot in slot_views:
      target = slot_views[slot]
    else:
      target = dataclasses.replace(config, _uaa_slot=slot)
      slot_views[slot] = target
    processor._cp_config = target
    processor._parallel_config = target

  # NOTE: _apply_context_parallel only requires the model is an instance of
  # torch.nn.Module, thus, it open the possibility to support non-diffusers
  # models in the future.
  _apply_context_parallel(model, config, cp_plan)
