"""Weight sharding execution and sequence-parallel static audit."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

import torch
import torch.distributed as dist
import torch.nn as nn

from ...platforms import current_platform
from ..utils import shard_div_attr
from ..parallel.hooks import HookRegistry
from .layers import (
  ColumnParallelLinear,
  RowParallelLinear,
  TensorParallelLinear,
  local_chunk_bounds,
)
from .plans import (
  ActivationLayout,
  FusedProjectionSpec,
  LinearShardSpec,
  TPPlan,
)
from .runtime import TPGroupRuntime
from .sequence_parallel import install_sequence_parallel_hooks

# TODO(tp-sp): Temporary ContextVar patch keeping native TP sharded weights on CPU until AdaLN
# host/online offload moves resident subtrees to GPU (replaces DTensor's lazy host placement).
_DEFER_TP_DEVICE_MOVE: ContextVar[bool] = ContextVar("_DEFER_TP_DEVICE_MOVE", default=False)


def is_tp_device_move_deferred() -> bool:
  """Return whether TP sharding currently keeps sharded weights on their source device."""

  return _DEFER_TP_DEVICE_MOVE.get()


@contextmanager
def defer_tp_device_move(enabled: bool = True) -> Iterator[None]:
  """Keep TP-sharded weights on their source device until offload/placement moves resident parts."""

  if not enabled:
    yield
    return
  token = _DEFER_TP_DEVICE_MOVE.set(True)
  try:
    yield
  finally:
    _DEFER_TP_DEVICE_MOVE.reset(token)


def _slice_packed_dim0(
  tensor: torch.Tensor,
  tp_size: int,
  tp_rank: int,
  packed_blocks: tuple[int, ...],
  path: str,
) -> torch.Tensor:
  if len(packed_blocks) == 1:
    start, length = local_chunk_bounds(tensor.shape[0], tp_size, tp_rank)
    return tensor.narrow(0, start, length).clone(memory_format=torch.contiguous_format)
  total_weight = sum(packed_blocks)
  if tensor.shape[0] % total_weight != 0:
    raise ValueError(f"Cannot split packed projection {path!r} with rows={tensor.shape[0]} using "
                     f"packed_blocks={packed_blocks}.")
  unit = tensor.shape[0] // total_weight
  chunks: list[torch.Tensor] = []
  offset = 0
  for block_units in packed_blocks:
    block_rows = block_units * unit
    block = tensor.narrow(0, offset, block_rows)
    start, length = local_chunk_bounds(block_rows, tp_size, tp_rank)
    chunks.append(block.narrow(0, start, length))
    offset += block_rows
  return torch.cat(chunks, dim=0).contiguous()


def replace_submodule(root: nn.Module, path: str, replacement: nn.Module) -> None:
  parent_path, _, child_name = path.rpartition(".")
  parent = root.get_submodule(parent_path) if parent_path else root
  old = getattr(parent, child_name, None)
  if isinstance(old, nn.Module) and old is not replacement:
    HookRegistry.transfer_hooks(old, replacement)
  setattr(parent, child_name, replacement)


def _build_local_linear(
  weight: torch.Tensor,
  bias: torch.Tensor | None,
  *,
  requires_grad: bool = False,
) -> nn.Linear:
  local = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
  local.weight = nn.Parameter(weight, requires_grad=requires_grad)
  if bias is not None:
    local.bias = nn.Parameter(bias, requires_grad=requires_grad)
  return local


# TODO(tp-sp): Patch preserving native FP8 checkpoint tags across sharding/QKV fusion for
# requantize_native_shards() (native FP4 checkpoint requantization is not yet supported).
def _copy_native_quant_tags(source: nn.Module, dest: nn.Module) -> None:
  kind = getattr(source, "_cache_dit_native_kind", None)
  if kind is not None:
    dest._cache_dit_native_kind = kind
    dest._cache_dit_native_mode = getattr(source, "_cache_dit_native_mode", None)


def mesh_target_device(device_mesh: dist.DeviceMesh) -> torch.device | None:
  """Return the target accelerator device implied by ``device_mesh``, or ``None`` on CPU."""

  if _DEFER_TP_DEVICE_MOVE.get():
    return None
  device_type = getattr(device_mesh, "device_type", None)
  if not device_type or device_type == "cpu":
    return None
  if device_type == current_platform.device_type:
    return torch.device(device_type, current_platform.current_device())
  return torch.device(device_type)


def _shard_single_linear(
  linear: nn.Linear,
  spec: LinearShardSpec,
  layout: ActivationLayout,
  runtime: TPGroupRuntime,
  path: str,
  *,
  source_layer_names: tuple[str, ...] = (),
  device: torch.device | None = None,
) -> TensorParallelLinear:
  weight = linear.weight.detach()
  bias = linear.bias.detach() if linear.bias is not None else None
  resolved_spec = LinearShardSpec(
    mode=spec.mode,
    packed_blocks=spec.packed_blocks,
    full_in_features=spec.full_in_features or linear.in_features,
    full_out_features=spec.full_out_features or linear.out_features,
  )

  if spec.mode == "colwise":
    local_w = _slice_packed_dim0(weight, runtime.tp_size, runtime.tp_rank, spec.packed_blocks, path)
    local_b = (None if bias is None else _slice_packed_dim0(
      bias, runtime.tp_size, runtime.tp_rank, spec.packed_blocks, path))
    local_w = local_w if device is None else local_w.to(device)
    local_b = local_b if (device is None or local_b is None) else local_b.to(device)
    local_linear = _build_local_linear(local_w, local_b, requires_grad=linear.weight.requires_grad)
    layer: TensorParallelLinear = ColumnParallelLinear(
      linear=local_linear,
      runtime=runtime,
      shard_spec=resolved_spec,
      layout=layout,
      source_layer_names=source_layer_names,
    )
    _copy_native_quant_tags(linear, layer)
    return layer

  if spec.mode != "rowwise":
    raise ValueError(f"Unsupported linear shard mode {spec.mode!r} at {path!r}.")

  start, length = local_chunk_bounds(weight.shape[1], runtime.tp_size, runtime.tp_rank)
  local_w = weight.narrow(1, start, length).clone(memory_format=torch.contiguous_format)
  local_w = local_w if device is None else local_w.to(device)
  local_linear = _build_local_linear(local_w, None, requires_grad=linear.weight.requires_grad)
  outer_bias = None
  if bias is not None:
    local_b = bias.contiguous()
    local_b = local_b if device is None else local_b.to(device)
    outer_bias = nn.Parameter(local_b, requires_grad=linear.bias.requires_grad)
  layer = RowParallelLinear(
    linear=local_linear,
    runtime=runtime,
    shard_spec=resolved_spec,
    layout=layout,
    bias=outer_bias,
    source_layer_names=source_layer_names,
  )
  _copy_native_quant_tags(linear, layer)
  return layer


def _apply_fused_projection(
  module: nn.Module,
  fused_spec: FusedProjectionSpec,
  layout: ActivationLayout,
  runtime: TPGroupRuntime,
  *,
  device: torch.device | None = None,
) -> None:
  sources = [module.get_submodule(src) for src in fused_spec.source_paths]
  for src_path, src_mod in zip(fused_spec.source_paths, sources):
    if not isinstance(src_mod, nn.Linear):
      raise TypeError(
        f"Fused projection source {src_path!r} must be nn.Linear, got {type(src_mod)}.")
    registry = getattr(src_mod, HookRegistry._registry_attr, None)
    if registry is not None and getattr(registry, "hooks", None):
      raise ValueError(f"Fused projection source {src_path!r} has registered hooks "
                       f"{list(registry.hooks.keys())} that cannot be preserved when fusing into "
                       f"{fused_spec.target_path!r}.")
  in_features = sources[0].in_features
  if any(src.in_features != in_features for src in sources):
    raise ValueError(
      f"Fused projection {fused_spec.target_path!r} sources have mismatched in_features.")
  has_bias = [src.bias is not None for src in sources]
  if any(has_bias) and not all(has_bias):
    raise ValueError(
      f"Fused projection {fused_spec.target_path!r} sources disagree on bias presence.")
  quant_tags = [(getattr(src, "_cache_dit_native_kind",
                         None), getattr(src, "_cache_dit_native_mode", None)) for src in sources]
  if len(set(quant_tags)) > 1:
    details = dict(zip(fused_spec.source_paths, quant_tags))
    raise ValueError(f"Fused projection {fused_spec.target_path!r} sources have mismatched native "
                     f"quantization tags: {details}.")

  spec = fused_spec.shard_spec
  local_weights: list[torch.Tensor] = []
  local_biases: list[torch.Tensor] = []
  full_out = 0
  for src_path, src_mod in zip(fused_spec.source_paths, sources):
    w = src_mod.weight.detach()
    full_out += w.shape[0]
    local_weights.append(
      _slice_packed_dim0(w, runtime.tp_size, runtime.tp_rank, spec.packed_blocks, src_path))
    if src_mod.bias is not None:
      b = src_mod.bias.detach()
      local_biases.append(
        _slice_packed_dim0(b, runtime.tp_size, runtime.tp_rank, spec.packed_blocks, src_path))

  fused_w = torch.cat(local_weights, dim=0).contiguous()
  fused_b = torch.cat(local_biases, dim=0).contiguous() if local_biases else None
  if device is not None:
    fused_w = fused_w.to(device)
    fused_b = None if fused_b is None else fused_b.to(device)
  local_linear = _build_local_linear(fused_w,
                                     fused_b,
                                     requires_grad=sources[0].weight.requires_grad)
  resolved_spec = LinearShardSpec(
    mode=spec.mode,
    packed_blocks=spec.packed_blocks,
    full_in_features=spec.full_in_features or in_features,
    full_out_features=spec.full_out_features or full_out,
  )
  parallel_layer = ColumnParallelLinear(
    linear=local_linear,
    runtime=runtime,
    shard_spec=resolved_spec,
    layout=layout,
    source_layer_names=fused_spec.source_paths,
  )
  _copy_native_quant_tags(sources[0], parallel_layer)
  replace_submodule(module, fused_spec.target_path, parallel_layer)
  for src_path in fused_spec.source_paths:
    parent_path, _, child_name = src_path.rpartition(".")
    delattr(module.get_submodule(parent_path) if parent_path else module, child_name)
  if fused_spec.flag_attr:
    parent_path, _, _ = fused_spec.target_path.rpartition(".")
    parent = module.get_submodule(parent_path) if parent_path else module
    setattr(parent, fused_spec.flag_attr, True)


def _group_sp_blocks(module: nn.Module) -> dict[str, list[tuple[str, nn.Module]]]:
  """Collect outermost ``nn.ModuleList`` stacks containing ``TensorParallelLinear`` layers."""

  stacks: dict[str, list[tuple[str, nn.Module]]] = {}

  def _walk(curr: nn.Module, prefix: str) -> None:
    children = ([
      (f"{prefix}.{idx}" if prefix else str(idx), block) for idx, block in enumerate(curr)
    ] if isinstance(curr, nn.ModuleList) and len(curr) > 0 else [])
    if children and any(
        isinstance(m, TensorParallelLinear) for _, block in children for m in block.modules()):
      stacks[prefix] = children
      return
    for name, child in curr.named_children():
      _walk(child, f"{prefix}.{name}" if prefix else name)

  _walk(module, "")
  return stacks


def validate_sequence_parallel_plan(module: nn.Module, tp_plan: TPPlan) -> None:
  """Statically audit a ``token_sharded`` TP module before execution."""

  if tp_plan.sequence_layout != "token_sharded":
    return
  stacks = _group_sp_blocks(module)
  blocks_to_check: list[tuple[str, list[tuple[str, nn.Module]]]] = (list(stacks.items()) if stacks
                                                                    else [("", [("", module)])])

  for stack_name, blocks in blocks_to_check:
    signatures: list[tuple[tuple[str, str, str, str], ...]] = []
    for block_path, block in blocks:
      has_rs_row = False
      block_sig: list[tuple[str, str, str, str]] = []
      for rel_name, submod in block.named_modules():
        if not isinstance(submod, TensorParallelLinear):
          continue
        block_sig.append((rel_name, submod.shard_spec.mode, submod.layout.input_layout,
                          submod.layout.output_layout))
        if not isinstance(submod, RowParallelLinear):
          continue
        if submod.layout.output_layout == "shard_seq":
          has_rs_row = True
        else:
          raise ValueError(
            f"SP block {block_path!r} contains residual AllReduce RowParallelLinear {rel_name!r}.")
      if not has_rs_row:
        raise ValueError(
          f"SP block {block_path!r} has no RowParallelLinear with output_layout='shard_seq'.")
      signatures.append(tuple(block_sig))

    if len(set(signatures)) > 1:
      raise ValueError(
        f"Repeated SP block stack {stack_name!r} has inconsistent per-block TP layout signatures.")


def apply_tensor_parallel_plan(
  module: nn.Module,
  tp_plan: TPPlan,
  tp_group: dist.ProcessGroup,
  *,
  runtime: TPGroupRuntime | None = None,
  device: torch.device | str | None = None,
) -> TPGroupRuntime:
  """Apply a declarative ``TPPlan`` in place using plain local tensors and zero DTensor."""

  group_runtime = runtime if runtime is not None else TPGroupRuntime(tp_group)
  target_device = torch.device(device) if device is not None else None
  for attr_spec in tp_plan.weight_plan.attr_shards:
    target = module.get_submodule(attr_spec.module_path) if attr_spec.module_path else module
    shard_div_attr(target, attr_spec.attr_name, attr_spec.divisor)

  for fused_spec in tp_plan.weight_plan.fused_projections:
    layout = tp_plan.layout_for(fused_spec.target_path, fused_spec.shard_spec.mode)
    _apply_fused_projection(module,
                            fused_spec,
                            layout,
                            group_runtime,
                            device=target_device)

  for path, spec in tp_plan.weight_plan.linear_specs.items():
    target = module.get_submodule(path) if path else module
    layout = tp_plan.layout_for(path, spec.mode)
    if not isinstance(target, nn.Linear):
      raise TypeError(f"Expected nn.Linear at {path!r}, got {type(target)}.")
    if not path:
      raise ValueError(
        "apply_tensor_parallel_plan cannot replace a bare root nn.Linear in place (path=''); "
        "wrap it in a parent nn.Module and shard by child path.")
    replacement = _shard_single_linear(target,
                                       spec,
                                       layout,
                                       group_runtime,
                                       path,
                                       device=target_device)
    replace_submodule(module, path, replacement)

  if tp_plan.sequence_layout == "token_sharded":
    validate_sequence_parallel_plan(module, tp_plan)
    if tp_plan.sp_boundary_plan:
      install_sequence_parallel_hooks(module, tp_plan.sp_boundary_plan, group_runtime)

  module._cache_dit_tp_runtime = group_runtime
  return group_runtime


__all__ = [
  "apply_tensor_parallel_plan",
  "defer_tp_device_move",
  "is_tp_device_move_deferred",
  "mesh_target_device",
  "replace_submodule",
  "validate_sequence_parallel_plan",
]
