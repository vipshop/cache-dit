"""Shared context-parallel handling for Fn residual computation."""

import logging

import torch

from ...logger import init_logger

logger = init_logger(__name__)

try:
  from diffusers.hooks.context_parallel import ContextParallelSplitHook
except ImportError:
  ContextParallelSplitHook = None
  logger.debug("Context parallelism in cache-dit requires 'diffusers>=0.36.dev0.\n"
               "Please install latest version of diffusers from source via: \n"
               "pip install git+https://github.com/huggingface/diffusers.git")

try:
  from ...distributed.parallel.context_parallel import (
    _ContextParallelSplitHook as _CacheDiTContextParallelSplitHook, )
except ImportError:
  _CacheDiTContextParallelSplitHook = None
  logger.debug("cache-dit context parallelism hooks are unavailable; the "
               "cache residual will not be sharded under context parallelism.")


@torch.compiler.disable
def iter_cp_split_hooks(module: torch.nn.Module):
  """Yield native diffusers and cache-dit context-parallel split hooks."""
  if hasattr(module, "_diffusers_hook"):
    for hook in module._diffusers_hook.hooks.values():
      if ContextParallelSplitHook is not None and isinstance(hook, ContextParallelSplitHook):
        yield hook
  if _CacheDiTContextParallelSplitHook is not None:
    registry = getattr(module, "_cache_dit_hook", None)
    if registry is not None:
      for hook in registry.hooks.values():
        if isinstance(hook, _CacheDiTContextParallelSplitHook):
          yield hook


@torch.compiler.disable
def shard_with_cp_split_hook(hook, hidden_states: torch.Tensor,
                             target_shape: torch.Size) -> torch.Tensor | None:
  """Replay a block's CP input split on a full-sequence hidden state."""
  metadata = getattr(hook, "metadata", None)
  if not metadata:
    return None
  for cpm in metadata.values():
    if not hasattr(cpm, "split_dim") or getattr(cpm, "split_output", False):
      continue
    sharded = hook._prepare_cp_input(hidden_states, cpm)
    if sharded is not None and sharded.shape == target_shape:
      return sharded
  return None


def get_fn_residual(transformer_blocks: torch.nn.ModuleList, original_hidden_states: torch.Tensor,
                    hidden_states: torch.Tensor) -> torch.Tensor:
  """Compute an Fn residual with the same CP sharding semantics in cache v1 and v2."""
  cp_split_hook = next(iter_cp_split_hooks(transformer_blocks[0]), None)
  if cp_split_hook is not None and original_hidden_states.shape != hidden_states.shape:
    sharded_original = shard_with_cp_split_hook(
      cp_split_hook,
      original_hidden_states,
      hidden_states.shape,
    )
    if sharded_original is not None and sharded_original.shape == hidden_states.shape:
      return hidden_states - sharded_original.to(hidden_states.device)
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(f"Context parallelism is enabled in Fn blocks, and the shape of "
                   f"original_hidden_states {original_hidden_states.shape} and "
                   f"hidden_states {hidden_states.shape} are different after Fn blocks, "
                   f"but no matching CP split hook was found. Use hidden_states as "
                   f"Fn_hidden_states_residual directly.")
    return hidden_states
  return hidden_states - original_hidden_states.to(hidden_states.device)
