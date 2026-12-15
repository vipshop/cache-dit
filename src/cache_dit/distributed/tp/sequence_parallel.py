"""Inner-layer sequence-parallel split and gather hooks for 2D SP."""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn

from ..parallel.context_parallel import _ModuleForwardMetadata
from ..parallel.hooks import HookRegistry, ModelHook, unwrap_module
from . import collectives
from .plans import SequenceGatherSpec, SequenceSplitSpec
from .runtime import SequenceShardGeometry, TPGroupRuntime

_SP_SPLIT_HOOK_PREFIX = "tp_sp_input---"
_SP_GATHER_HOOK_PREFIX = "tp_sp_output---"
_SP_SCOPE_HOOK_NAME = "tp_sp_scope---root"
TP_SP_HOOKS_ATTR = "_cache_dit_tp_sp_hooks"
_MAX_VERIFIED_SHAPES = 64


def _slice_sequence(
  tensor: torch.Tensor,
  split_dim: int,
  geom: SequenceShardGeometry,
) -> torch.Tensor:
  dim = split_dim if split_dim >= 0 else tensor.ndim + split_dim
  return tensor.narrow(dim, geom.local_offset, geom.local_seq_len)


class SequenceParallelSplitHook(ModelHook):
  """Shard sequence inputs at the TP-SP entry boundary and match auxiliary per-token tables."""
  # TODO(tp-sp): Currently shards a single 1D sequence axis (`split_dim`) per primary input and
  # checks cross-rank shape consensus via `all_gather_object` outside CUDA graph capture.

  def __init__(
    self,
    metadata: Mapping[str, SequenceSplitSpec],
    runtime: TPGroupRuntime,
  ) -> None:
    super().__init__()
    self.metadata = dict(metadata)
    # Process primary sequence inputs before auxiliary tables so active_geometry is established.
    self._ordered_metadata = tuple(
      sorted(self.metadata.items(), key=lambda item: not item[1].is_primary))
    self.runtime = runtime
    self.module_forward_metadata: _ModuleForwardMetadata | None = None
    self._verified_shapes: set[tuple[int, int]] = set()

  def initialize_hook(self, module: nn.Module) -> nn.Module:
    self.module_forward_metadata = _ModuleForwardMetadata(_cls=unwrap_module(module).__class__)
    return module

  @torch._dynamo.assume_constant_result
  def _check_shape_consensus(self, batch_size: int, seq_len: int) -> str | None:
    shape_key = (int(batch_size), int(seq_len))
    if shape_key in self._verified_shapes:
      return None
    checked, error = self.runtime.check_sequence_shape_consensus(shape_key[0], shape_key[1])
    if error is not None:
      return error
    if checked:
      if len(self._verified_shapes) >= _MAX_VERIFIED_SHAPES:
        self._verified_shapes.clear()
      self._verified_shapes.add(shape_key)
    return None

  def _prepare_split_input(
    self,
    tensor: torch.Tensor,
    spec: SequenceSplitSpec,
    *,
    activate: bool = False,
  ) -> torch.Tensor | None:
    """Slice ``tensor`` along ``spec.split_dim`` using active or derived shard geometry."""

    if tensor.ndim != spec.expected_dims:
      return None
    dim = spec.split_dim if spec.split_dim >= 0 else tensor.ndim + spec.split_dim
    seq_len = int(tensor.shape[dim])
    if not spec.is_primary:
      geom = self.runtime.active_geometry
      return (None if geom is None or seq_len != geom.global_seq_len else _slice_sequence(
        tensor, dim, geom))
    batch_size = int(tensor.shape[0]) if dim != 0 else 1
    if activate:
      consensus_error = self._check_shape_consensus(batch_size, seq_len)
      if consensus_error is not None:
        raise ValueError(consensus_error)
    geom = (self.runtime.set_active_geometry(batch_size, seq_len)
            if activate else self.runtime.get_geometry(batch_size, seq_len))
    return _slice_sequence(tensor, dim, geom)

  def pre_forward(self, module: nn.Module, *args, **kwargs):
    assert self.module_forward_metadata is not None
    args_list = list(args)
    for name, spec in self._ordered_metadata:
      val, is_kwarg, index = self.module_forward_metadata.get_parameter_from_args_kwargs(
        name, args_list, kwargs)
      if not isinstance(val, torch.Tensor):
        continue
      sharded = self._prepare_split_input(val, spec, activate=True)
      if sharded is None:
        continue
      if is_kwarg:
        kwargs[name] = sharded
      elif index is not None and index < len(args_list):
        args_list[index] = sharded
    return tuple(args_list), kwargs


class SequenceParallelGatherHook(ModelHook):
  """Restore full sequence length at the TP-SP exit boundary without graph breaks."""

  def __init__(self, spec: SequenceGatherSpec, runtime: TPGroupRuntime) -> None:
    super().__init__()
    self.spec = spec
    self.runtime = runtime

  def post_forward(self, module: nn.Module, output):
    geom = self.runtime.active_geometry
    if geom is None:
      raise RuntimeError(
        "SequenceParallelGatherHook ran without an active sequence-parallel geometry; "
        "ensure the entry SequenceParallelSplitHook executed first.")
    if isinstance(output, torch.Tensor):
      return (collectives.all_gather_sequence(output, self.runtime.group_name, geom,
                                              self.spec.gather_dim)
              if output.ndim == self.spec.expected_dims else output)
    if isinstance(output, (list, tuple)):
      gathered = [
        (collectives.all_gather_sequence(item, self.runtime.group_name, geom, self.spec.gather_dim)
         if isinstance(item, torch.Tensor) and item.ndim == self.spec.expected_dims else item)
        for item in output
      ]
      return tuple(gathered) if isinstance(output, tuple) else gathered
    return output


class _SequenceParallelScopeHook(ModelHook):
  """Clear per-model active geometry once the root module exits or hooks detach."""

  def __init__(self, runtime: TPGroupRuntime) -> None:
    super().__init__()
    self.runtime = runtime

  def new_forward(self, module: nn.Module, *args, **kwargs):
    try:
      return self.fn_ref.original_forward(*args, **kwargs)
    finally:
      self.runtime.clear_active_geometry()

  def deinitalize_hook(self, module: nn.Module) -> nn.Module:
    self.runtime.clear_active_geometry()
    return module


def _resolve_target_modules(root: nn.Module, pattern: str) -> list[tuple[str, nn.Module]]:
  if pattern == "":
    return [("", root)]
  if not pattern.endswith(".*"):
    return [(pattern, root.get_submodule(pattern))]
  prefix = pattern[:-2]
  container = root.get_submodule(prefix) if prefix else root
  return [(f"{prefix}.{name}" if prefix else name, child)
          for name, child in container.named_children()]


def install_sequence_parallel_hooks(
  module: nn.Module,
  sp_boundary_plan: Mapping[str, dict[str, SequenceSplitSpec] | SequenceGatherSpec],
  runtime: TPGroupRuntime,
) -> list[str]:
  """Register inner TP-SP split/gather hooks on ``module``."""

  installed: list[str] = []
  for pattern, entry in sp_boundary_plan.items():
    for _, target_module in _resolve_target_modules(module, pattern):
      registry = HookRegistry.check_if_exists_or_initialize(target_module)
      if isinstance(entry, dict):
        hook_name = f"{_SP_SPLIT_HOOK_PREFIX}{pattern}"
        hook: ModelHook = SequenceParallelSplitHook(entry, runtime)
      elif isinstance(entry, SequenceGatherSpec):
        hook_name = f"{_SP_GATHER_HOOK_PREFIX}{pattern}"
        hook = SequenceParallelGatherHook(entry, runtime)
      else:
        raise ValueError(f"Unsupported SP boundary plan entry at {pattern!r}: {type(entry)}.")
      # Register innermost so outer CP hooks split before TP-SP and gather after TP-SP.
      registry.register_hook(hook, hook_name, inner=True)
      installed.append(hook_name)
  # Register outermost on the root module so multi-exit gathers share geometry until root exit.
  root_registry = HookRegistry.check_if_exists_or_initialize(module)
  if _SP_SCOPE_HOOK_NAME not in root_registry.hooks:
    root_registry.register_hook(_SequenceParallelScopeHook(runtime), _SP_SCOPE_HOOK_NAME)
    installed.append(_SP_SCOPE_HOOK_NAME)
  existing = list(getattr(module, TP_SP_HOOKS_ATTR, ()))
  setattr(module, TP_SP_HOOKS_ATTR, existing + installed)
  return installed


def remove_sequence_parallel_hooks(module: nn.Module) -> None:
  """Remove all TP-SP boundary hooks previously installed on ``module``."""

  root = unwrap_module(module)
  owner = module if TP_SP_HOOKS_ATTR in module.__dict__ else root
  hook_names = list(getattr(owner, TP_SP_HOOKS_ATTR, ()))
  if not hook_names:
    return
  unique_names = tuple(dict.fromkeys(hook_names))
  candidates = (module, *root.modules()) if module is not root else root.modules()
  for submod in candidates:
    target = (submod if HookRegistry._registry_attr in submod.__dict__ else unwrap_module(submod))
    registry = target.__dict__.get(HookRegistry._registry_attr)
    if registry is None:
      continue
    for hook_name in unique_names:
      registry.remove_hook(hook_name, recurse=False)
    if not registry.hooks:
      delattr(target, HookRegistry._registry_attr)
  delattr(owner, TP_SP_HOOKS_ATTR)


__all__ = [
  "SequenceParallelGatherHook",
  "SequenceParallelSplitHook",
  "TP_SP_HOOKS_ATTR",
  "install_sequence_parallel_hooks",
  "remove_sequence_parallel_hooks",
]
