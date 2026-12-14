"""Install and release per-block cache dispatchers without replacing transformer.forward."""

import functools
import inspect
from typing import Any

import torch

from ...logger import init_logger
from .contracts import BlockCall
from .coordinator import BlockCoordinator

logger = init_logger(__name__)


class BlockCacheInstaller:
  """Own all wrappers and pass hooks for one transformer."""

  def __init__(self, block_adapter, transformer_index: int, contexts_kwargs, context_offset: int):
    self.block_adapter = block_adapter
    self.transformer = block_adapter.transformer[transformer_index]
    self.context_manager = block_adapter.pipe._context_manager
    self.coordinators: list[BlockCoordinator] = []
    self.records: list[BlockCall] = []
    self.installed = False
    self.released = False

    transformer = self.transformer
    if getattr(transformer, "_is_patched", False):
      raise ValueError("cache v2 requires the stock transformer contract; a PatchFunctor has "
                       "already rewritten this module. Use a fresh model or mode=v1.")
    names = block_adapter.unique_blocks_name[transformer_index]
    for stack_index, (blocks, blocks_name, pattern, context_name) in enumerate(
        zip(block_adapter.blocks[transformer_index], block_adapter.blocks_name[transformer_index],
            block_adapter.forward_pattern[transformer_index], names)):
      config = contexts_kwargs[context_offset + stack_index]["cache_config"]
      if config.mode != "v2":
        raise ValueError(f"cache v2 installer received mode={config.mode!r} for {context_name}.")
      self.coordinators.append(
        BlockCoordinator(
          transformer=transformer,
          blocks=blocks,
          blocks_name=blocks_name,
          context_name=context_name,
          context_manager=self.context_manager,
          cache_config=config,
          forward_pattern=pattern,
          contract=block_adapter.v2_contract,
        ))

    self._forward_signature = inspect.signature(transformer.forward)
    self._positional_names = [
      name for name, parameter in self._forward_signature.parameters.items()
      if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    self._pre_handle = transformer.register_forward_pre_hook(self._pre_forward, with_kwargs=True)
    self._post_handle = transformer.register_forward_hook(self._post_forward)

    transformer._context_manager = self.context_manager
    transformer._context_names = names
    transformer._cache_dit_cache_mode = "v2"
    transformer._cache_dit_v2_installer = self
    transformer._is_cached = True
    wired = block_adapter.pipe.__dict__.setdefault("_cache_dit_cached_transformers", [])
    if all(module is not transformer for module in wired):
      wired.append(transformer)
    logger.info(f"Cache V2 pending on {transformer.__class__.__name__}: "
                f"stacks={block_adapter.blocks_name[transformer_index]}, contexts={names}.")

  def _inputs(self, args, kwargs) -> dict[str, Any]:
    if len(args) > len(self._positional_names):
      raise RuntimeError("cache v2 cannot map positional transformer inputs after an external "
                         "forward wrapper changed the signature; enable cache before offload.")
    inputs = dict(zip(self._positional_names, args))
    inputs.update(kwargs)
    return inputs

  @torch.compiler.disable
  def _pre_forward(self, module, args, kwargs) -> None:
    if self.released:
      raise RuntimeError("A released cache v2 installer was called by a remaining forward hook.")
    if not self.installed:
      self.install()
    inputs = self._inputs(args, kwargs)
    for coordinator in self.coordinators:
      coordinator.begin(inputs)

  @torch.compiler.disable
  def _post_forward(self, module, args, output) -> None:
    for coordinator in self.coordinators:
      coordinator.finish()
    if self.context_manager.persistent_context and self.context_manager.is_pre_refreshed():
      from ..cache_adapters.cache_adapter import CachedAdapter

      CachedAdapter.apply_stats_hooks(self.block_adapter)
      CachedAdapter._warn_zero_cache(self.block_adapter,
                                     self.context_manager,
                                     only_when_run_finished=True)

  @torch.compiler.disable
  def install(self) -> None:
    """Wrap the current compute callables after compile/parallel/quantization setup."""
    if self.installed:
      return
    try:
      if getattr(self.transformer, "_is_patched", False):
        raise ValueError("cache v2 requires the stock transformer contract; a PatchFunctor was "
                         "applied after cache assembly. Use a fresh model or mode=v1.")
      for coordinator in self.coordinators:
        coordinator.validate_parallel()
        if len({id(block) for block in coordinator.blocks}) != len(coordinator.blocks):
          raise ValueError(
            f"cache v2 stack '{coordinator.blocks_name}' contains duplicate modules.")
        for index, block in enumerate(coordinator.blocks):
          hook = getattr(block, "_hf_hook", None)
          use_inner = (getattr(hook, "pre_forward", None) is not None
                       and getattr(block, "_old_forward", None) is not None)
          attribute = "_old_forward" if use_inner else "forward"
          original = getattr(block, attribute)
          record = BlockCall(
            block=block,
            index=index,
            original_forward=original,
            signature=inspect.signature(original),
            had_instance_forward=attribute in block.__dict__,
            attribute=attribute,
          )

          def dispatch(*args, _record=record, _coordinator=coordinator, **kwargs):
            return _coordinator.dispatch(_record, args, kwargs)

          wrapped = functools.partial(dispatch)
          functools.update_wrapper(wrapped, original)
          wrapped.__signature__ = inspect.signature(original)
          record.wrapper = wrapped
          setattr(block, attribute, wrapped)
          self.records.append(record)
      self.installed = True
      self.transformer._cache_dit_v2_installed = True
      logger.info(f"Cache V2 active on {self.transformer.__class__.__name__}: "
                  f"{len(self.records)} block dispatcher(s) installed.")
    except BaseException:
      self.release()
      from ..cache_adapters.cache_adapter import CachedAdapter

      CachedAdapter.maybe_release_hooks(self.block_adapter)
      raise

  def release(self) -> None:
    """Restore every owned callable and remove this installer's pass hooks."""
    for record in reversed(self.records):
      current = record.block.__dict__.get(record.attribute)
      if current is not record.wrapper:
        continue
      if record.had_instance_forward:
        setattr(record.block, record.attribute, record.original_forward)
      else:
        delattr(record.block, record.attribute)
    self.records.clear()
    for handle in (self._pre_handle, self._post_handle):
      handle.remove()
    self.installed = False
    self.released = True
    if self.transformer.__dict__.get("_cache_dit_v2_installer") is self:
      del self.transformer._cache_dit_v2_installer
    if hasattr(self.transformer, "_cache_dit_v2_installed"):
      del self.transformer._cache_dit_v2_installed


def install_block_cache(block_adapter, contexts_kwargs) -> list[BlockCacheInstaller]:
  """Create one pending installer per transformer in a normalized adapter."""
  installers = []
  offset = 0
  try:
    for index, stacks in enumerate(block_adapter.blocks):
      if getattr(block_adapter.transformer[index], "_is_cached", False):
        offset += len(stacks)
        continue
      installers.append(BlockCacheInstaller(block_adapter, index, contexts_kwargs, offset))
      offset += len(stacks)
  except BaseException:
    for installer in reversed(installers):
      installer.release()
    raise
  return installers
