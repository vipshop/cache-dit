"""Shared context-parallel handling for Fn residual computation."""

import logging
import sys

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
  """Yield outer CP split hooks in registration order first, then inner TP-SP split hooks."""
  if hasattr(module, "_diffusers_hook"):
    for hook in module._diffusers_hook.hooks.values():
      if ContextParallelSplitHook is not None and isinstance(hook, ContextParallelSplitHook):
        yield hook
  registry = getattr(module, "_cache_dit_hook", None)
  if registry is None:
    return
  if _CacheDiTContextParallelSplitHook is not None:
    for hook in registry.hooks.values():
      if isinstance(hook, _CacheDiTContextParallelSplitHook):
        yield hook
  # TODO(tp-sp): Patch yielding inner zero-DTensor TP-SP split hooks after outer CP split hooks
  # until CP and TP-SP share a unified sequence-split hook base class.
  tp_sp = sys.modules.get("cache_dit.distributed.tp.sequence_parallel")
  sp_hook_cls = None if tp_sp is None else tp_sp.SequenceParallelSplitHook
  if sp_hook_cls is not None:
    for hook in registry.hooks.values():
      if isinstance(hook, sp_hook_cls):
        yield hook


@torch.compiler.disable
def shard_with_cp_split_hook(hook, hidden_states: torch.Tensor,
                             target_shape: torch.Size) -> torch.Tensor | None:
  """Replay one CP or TP-SP primary hidden_states split hook.

  Returns an exact match immediately or the first changed intermediate shard so outer-CP +
  inner-TP-SP hooks compose without double-splitting.
  """
  metadata = getattr(hook, "metadata", None)
  if not metadata:
    return None
  is_sp = hasattr(hook, "_prepare_split_input")
  prepare = hook._prepare_split_input if is_sp else hook._prepare_cp_input
  fallback: torch.Tensor | None = None
  for spec in metadata.values():
    if is_sp and not getattr(spec, "is_primary", False):
      continue
    if not hasattr(spec, "split_dim") or getattr(spec, "split_output", False):
      continue
    expected_dims = getattr(spec, "expected_dims", None)
    if expected_dims is not None and hidden_states.ndim != expected_dims:
      continue
    sharded = prepare(hidden_states, spec)
    if sharded is None:
      continue
    if sharded.shape == target_shape:
      return sharded
    if (fallback is None and sharded.shape != hidden_states.shape
        and sharded.ndim == hidden_states.ndim == len(target_shape)
        and all(t <= s <= h
                for t, s, h in zip(target_shape, sharded.shape, hidden_states.shape, strict=True))):
      fallback = sharded
  return fallback


def get_fn_residual(transformer_blocks: torch.nn.ModuleList,
                    original_hidden_states: torch.Tensor,
                    hidden_states: torch.Tensor,
                    iter_hooks=None,
                    shard_fn=None) -> torch.Tensor:
  """Compute an Fn residual with the same CP/TP-SP sharding semantics in cache v1 and v2.

  :param transformer_blocks: Physical block stack owning the first block's split hooks.
  :param original_hidden_states: Full-sequence input to the Fn blocks.
  :param hidden_states: Output of the Fn blocks.
  :param iter_hooks: Optional overridable split-hook iterator (defaults to shared iterator).
  :param shard_fn: Optional overridable shard helper paired with ``iter_hooks``.
  :returns: The hidden-state residual in the Fn output geometry.
  """
  if original_hidden_states.shape == hidden_states.shape:
    return hidden_states - original_hidden_states.to(hidden_states.device)
  iter_hooks = iter_cp_split_hooks if iter_hooks is None else iter_hooks
  shard_fn = shard_with_cp_split_hook if shard_fn is None else shard_fn
  # TODO(tp-sp): Patch replaying outer CP + inner TP-SP primary split hooks for DBCache Fn
  # residual; simplify once CP and TP-SP share a single split-hook contract.
  split_hooks = list(iter_hooks(transformer_blocks[0]))
  if not split_hooks:
    return hidden_states - original_hidden_states.to(hidden_states.device)
  current = original_hidden_states
  applied_cp = False
  applied_sp = False
  for split_hook in split_hooks:
    is_sp = hasattr(split_hook, "_prepare_split_input")
    if (is_sp and applied_sp) or (not is_sp and applied_cp):
      continue
    sharded = shard_fn(split_hook, current, hidden_states.shape)
    if sharded is None:
      continue
    current = sharded
    if is_sp:
      applied_sp = True
    else:
      applied_cp = True
    if current.shape == hidden_states.shape:
      return hidden_states - current.to(hidden_states.device)
  if logger.isEnabledFor(logging.DEBUG):
    logger.debug(f"Sequence split hooks are active in Fn blocks, and the shape of "
                 f"original_hidden_states {original_hidden_states.shape} and "
                 f"hidden_states {hidden_states.shape} differ after Fn blocks, "
                 f"but no matching split hook chain produced the target shape. Use "
                 f"hidden_states as Fn_hidden_states_residual directly.")
  return hidden_states
