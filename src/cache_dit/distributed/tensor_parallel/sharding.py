"""Weight sharding execution, SP static audit, and legacy PyTorch TP style bridging."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Mapping

import torch
import torch.distributed as dist
import torch.nn as nn

from ...platforms import current_platform
from ..utils import ATTR_SHARD_LISTENERS, shard_div_attr
from ..context_parallel.hooks import HookRegistry
from .layers import (
  ColumnParallelLinear,
  RowParallelLinear,
  TensorParallelLinear,
  local_chunk_bounds,
)
from .plans import (
  ActivationLayout,
  AttrShardSpec,
  FusedProjectionSpec,
  LinearShardSpec,
  ShardMode,
  TPPlan,
  TPWeightPlan,
)
from .runtime import TPGroupRuntime
from .sequence_parallel import install_sequence_parallel_hooks


@dataclass(eq=False)
class _PlanRecorder:
  root: nn.Module
  paths: dict[int, str]
  plan: TPPlan


_ACTIVE_PLAN_RECORDERS: list[_PlanRecorder] = []
_DEFER_TP_DEVICE_MOVE: ContextVar[bool] = ContextVar("_DEFER_TP_DEVICE_MOVE", default=False)
_LEGACY_DTENSOR_TP: ContextVar[bool] = ContextVar("_LEGACY_DTENSOR_TP", default=False)


@contextmanager
def use_legacy_dtensor_tp(enabled: bool = True) -> Iterator[None]:
  """Route legacy planner ``parallelize_module`` calls to PyTorch DTensor styles."""

  if not enabled:
    yield
    return
  token = _LEGACY_DTENSOR_TP.set(True)
  try:
    yield
  finally:
    _LEGACY_DTENSOR_TP.reset(token)


def legacy_dtensor_tp_enabled() -> bool:
  """Return whether the current planner context routes to legacy PyTorch DTensor TP."""

  return _LEGACY_DTENSOR_TP.get()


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


def _path_in_recorder(recorder: _PlanRecorder, target: object) -> str | None:
  target_id = id(target)
  path = recorder.paths.get(target_id)
  if path is not None:
    return path
  recorder.paths.update({id(mod): name for name, mod in recorder.root.named_modules()})
  return recorder.paths.get(target_id)


def _find_recorders(target: object) -> list[tuple[_PlanRecorder, str]]:
  matches = []
  for recorder in reversed(_ACTIVE_PLAN_RECORDERS):
    path = _path_in_recorder(recorder, target)
    if path is not None:
      matches.append((recorder, path))
  return matches


@contextmanager
def record_applied_tp_plans(root: nn.Module) -> Iterator[TPPlan]:
  """Collect applied TPPlans and attr shards on ``root`` without sys.modules monkey-patching."""

  recorder = _PlanRecorder(
    root=root,
    paths={
      id(mod): name
      for name, mod in root.named_modules()
    },
    plan=TPPlan(weight_plan=TPWeightPlan()),
  )
  _ACTIVE_PLAN_RECORDERS.append(recorder)

  def _recorder_attr_listener(obj: object, attr: str, divisor: int) -> None:
    path = _path_in_recorder(recorder, obj)
    if path is None:
      return
    entry = AttrShardSpec(path, attr, int(divisor))
    shards = recorder.plan.weight_plan.attr_shards
    if not any(existing.module_path == entry.module_path and existing.attr_name == entry.attr_name
               for existing in shards):
      shards.append(entry)

  ATTR_SHARD_LISTENERS.append(_recorder_attr_listener)
  try:
    yield recorder.plan
  finally:
    if _recorder_attr_listener in ATTR_SHARD_LISTENERS:
      ATTR_SHARD_LISTENERS.remove(_recorder_attr_listener)
    for index, active in enumerate(_ACTIVE_PLAN_RECORDERS):
      if active is recorder:
        del _ACTIVE_PLAN_RECORDERS[index]
        break


def _record_applied_plan(module: nn.Module, tp_plan: TPPlan) -> None:
  if not _ACTIVE_PLAN_RECORDERS:
    return
  for recorder, prefix in _find_recorders(module):
    _merge_applied_plan(recorder.plan, module, prefix, tp_plan)


def _merge_applied_plan(combined: TPPlan, module: nn.Module, prefix: str, tp_plan: TPPlan) -> None:
  if tp_plan.sequence_layout == "token_sharded":
    combined.sequence_layout = "token_sharded"
  for rel_path, spec in tp_plan.weight_plan.linear_specs.items():
    full_path = f"{prefix}.{rel_path}" if prefix and rel_path else (rel_path or prefix)
    installed = module.get_submodule(rel_path) if rel_path else module
    recorded_spec = installed.shard_spec if isinstance(installed, TensorParallelLinear) else spec
    combined.weight_plan.linear_specs[full_path] = recorded_spec
    combined.activation_layouts[full_path] = tp_plan.layout_for(rel_path, recorded_spec.mode)
  for fused in tp_plan.weight_plan.fused_projections:
    full_target = (f"{prefix}.{fused.target_path}" if prefix and fused.target_path else
                   (fused.target_path or prefix))
    full_sources = tuple(f"{prefix}.{src}" if prefix and src else (src or prefix)
                         for src in fused.source_paths)
    installed = module.get_submodule(fused.target_path) if fused.target_path else module
    recorded_spec = (installed.shard_spec
                     if isinstance(installed, TensorParallelLinear) else fused.shard_spec)
    combined.weight_plan.fused_projections.append(
      FusedProjectionSpec(
        target_path=full_target,
        source_paths=full_sources,
        shard_spec=recorded_spec,
        flag_attr=fused.flag_attr,
        source_out_features=getattr(installed, "_source_out_features", fused.source_out_features),
      ))
    combined.activation_layouts[full_target] = tp_plan.layout_for(fused.target_path,
                                                                  recorded_spec.mode)
  combined.exceptions.update(tp_plan.exceptions)
  if tp_plan.sp_boundary_plan:
    combined.sp_boundary_plan = dict(tp_plan.sp_boundary_plan)


def _check_quant_block_alignment(
  path: str,
  dim_size: int,
  tp_size: int,
  quant_block_size: int,
) -> None:
  if quant_block_size <= 1:
    return
  for rank in range(tp_size):
    start, length = local_chunk_bounds(dim_size, tp_size, rank)
    end = start + length
    if start % quant_block_size != 0 or end % quant_block_size != 0:
      raise ValueError(
        f"TP shard for {path!r} (dim={dim_size}, tp_size={tp_size}, rank={rank}, "
        f"range=[{start}, {end})) is not aligned to quant_block_size={quant_block_size}.")


def _slice_packed_dim0(
  tensor: torch.Tensor,
  tp_size: int,
  tp_rank: int,
  packed_blocks: tuple[int, ...],
  quant_block_size: int,
  path: str,
) -> torch.Tensor:
  if len(packed_blocks) == 1:
    _check_quant_block_alignment(path, tensor.shape[0], tp_size, quant_block_size)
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
    _check_quant_block_alignment(path, block_rows, tp_size, quant_block_size)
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


def _copy_native_quant_tags(source: nn.Module, dest: nn.Module) -> None:
  kind = getattr(source, "_cache_dit_native_kind", None)
  if kind is not None:
    dest._cache_dit_native_kind = kind
    dest._cache_dit_native_mode = getattr(source, "_cache_dit_native_mode", None)


def _is_native_quantized_layer(module: nn.Module) -> bool:
  """Return whether ``module`` is a local native/SVDQ quantized linear shard."""

  return (not isinstance(module, nn.Linear) and hasattr(module, "qweight")
          and hasattr(module, "in_features") and hasattr(module, "out_features"))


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
  already_sharded: bool = False,
  source_layer_names: tuple[str, ...] = (),
  device: torch.device | None = None,
) -> TensorParallelLinear | nn.Linear:
  if spec.mode == "replicate":
    return linear if device is None else linear.to(device)

  weight = linear.weight.detach()
  bias = linear.bias.detach() if linear.bias is not None else None
  full_in = spec.full_in_features or (linear.in_features if not already_sharded
                                      or linear.in_features != weight.shape[1] else 0)
  full_out = spec.full_out_features or (linear.out_features if not already_sharded
                                        or linear.out_features != weight.shape[0] else 0)
  resolved_spec = LinearShardSpec(
    mode=spec.mode,
    packed_blocks=spec.packed_blocks,
    quant_block_size=spec.quant_block_size,
    full_in_features=full_in,
    full_out_features=full_out,
  )

  if spec.mode == "colwise":
    local_w = (weight if already_sharded else _slice_packed_dim0(
      weight, runtime.tp_size, runtime.tp_rank, spec.packed_blocks, spec.quant_block_size, path))
    local_b = (bias if already_sharded or bias is None else _slice_packed_dim0(
      bias, runtime.tp_size, runtime.tp_rank, spec.packed_blocks, spec.quant_block_size, path))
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

  if already_sharded:
    local_w = weight
  else:
    _check_quant_block_alignment(path, weight.shape[1], runtime.tp_size, spec.quant_block_size)
    start, length = local_chunk_bounds(weight.shape[1], runtime.tp_size, runtime.tp_rank)
    local_w = weight.narrow(1, start, length).clone(memory_format=torch.contiguous_format)
  local_w = local_w if device is None else local_w.to(device)
  local_linear = _build_local_linear(local_w, None, requires_grad=linear.weight.requires_grad)
  outer_bias = None
  if bias is not None:
    local_b = bias if already_sharded else bias.contiguous()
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


def _shard_embedding(
  embedding: nn.Embedding,
  spec: LinearShardSpec,
  layout: ActivationLayout,
  runtime: TPGroupRuntime,
  path: str,
  *,
  already_sharded: bool = False,
  device: torch.device | None = None,
) -> nn.Embedding:
  if spec.mode == "replicate":
    if device is not None and embedding.weight.device != device:
      embedding.weight = nn.Parameter(embedding.weight.detach().to(device),
                                      requires_grad=embedding.weight.requires_grad)
    return embedding
  if spec.mode not in ("embedding_colwise", "colwise"):
    raise ValueError(f"Unsupported nn.Embedding shard mode {spec.mode!r} at {path!r}; expected "
                     "'embedding_colwise', 'colwise', or 'replicate'.")
  if layout.output_layout == "replicate":
    raise ValueError(
      f"Embedding colwise sharding at {path!r} does not support output_layout='replicate'.")
  weight = embedding.weight.detach()
  if already_sharded:
    local_w = weight
  else:
    _check_quant_block_alignment(path, weight.shape[1], runtime.tp_size, spec.quant_block_size)
    start, length = local_chunk_bounds(weight.shape[1], runtime.tp_size, runtime.tp_rank)
    local_w = weight.narrow(1, start, length).clone(memory_format=torch.contiguous_format)
  if device is not None:
    local_w = local_w.to(device)
  if local_w is not weight:
    embedding.weight = nn.Parameter(local_w, requires_grad=embedding.weight.requires_grad)
  embedding.embedding_dim = int(local_w.shape[1])
  return embedding


def _apply_fused_projection(
  module: nn.Module,
  fused_spec: FusedProjectionSpec,
  layout: ActivationLayout,
  runtime: TPGroupRuntime,
  *,
  already_sharded: bool = False,
  device: torch.device | None = None,
) -> None:
  target = module.get_submodule(fused_spec.target_path) if already_sharded else None
  if already_sharded and not isinstance(target, nn.Linear):
    raise TypeError(
      f"Already-sharded fused projection {fused_spec.target_path!r} must be nn.Linear, "
      f"got {type(target)}.")
  if already_sharded:
    replacement = _shard_single_linear(
      target,
      fused_spec.shard_spec,
      layout,
      runtime,
      fused_spec.target_path,
      already_sharded=True,
      source_layer_names=fused_spec.source_paths,
      device=device,
    )
    replace_submodule(module, fused_spec.target_path, replacement)
    return
  sources = [module.get_submodule(src) for src in fused_spec.source_paths]
  for src_path, src_mod in zip(fused_spec.source_paths, sources):
    if not isinstance(src_mod, nn.Linear):
      raise TypeError(
        f"Fused projection source {src_path!r} must be nn.Linear, got {type(src_mod)}.")
    registry = getattr(src_mod, HookRegistry._registry_attr, None)
    # TODO(tp-sp): support hook transfer or preservation when fusing hooked source QKV linears.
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
      _slice_packed_dim0(w, runtime.tp_size, runtime.tp_rank, spec.packed_blocks,
                         spec.quant_block_size, src_path))
    if src_mod.bias is not None:
      b = src_mod.bias.detach()
      local_biases.append(
        _slice_packed_dim0(b, runtime.tp_size, runtime.tp_rank, spec.packed_blocks,
                           spec.quant_block_size, src_path))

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
    quant_block_size=spec.quant_block_size,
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
  parallel_layer._source_out_features = tuple(int(src.out_features) for src in sources)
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
        full_name = (f"{block_path}.{rel_name}" if block_path and rel_name else
                     (rel_name or block_path))
        block_sig.append((rel_name, submod.shard_spec.mode, submod.layout.input_layout,
                          submod.layout.output_layout))
        if not isinstance(submod, RowParallelLinear):
          continue
        if submod.layout.output_layout == "shard_seq":
          has_rs_row = True
        elif rel_name not in tp_plan.exceptions and full_name not in tp_plan.exceptions:
          raise ValueError(f"SP block {block_path!r} contains residual AllReduce RowParallelLinear "
                           f"{rel_name!r} not declared in TPPlan.exceptions.")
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
  already_sharded: bool = False,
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
                            already_sharded=already_sharded,
                            device=target_device)

  for path, spec in tp_plan.weight_plan.linear_specs.items():
    target = module.get_submodule(path) if path else module
    layout = tp_plan.layout_for(path, spec.mode)
    if isinstance(target, nn.Embedding):
      _shard_embedding(target,
                       spec,
                       layout,
                       group_runtime,
                       path,
                       already_sharded=already_sharded,
                       device=target_device)
      continue
    if not isinstance(target, nn.Linear):
      if not _is_native_quantized_layer(target):
        raise TypeError(f"Expected nn.Linear or nn.Embedding at {path!r}, got {type(target)}.")
      if spec.mode == "replicate":
        if target_device is not None:
          target = target.to(target_device)
        replace_submodule(module, path, target)
      elif spec.mode == "colwise":
        replacement = ColumnParallelLinear(linear=target,
                                           runtime=group_runtime,
                                           shard_spec=spec,
                                           layout=layout)
        _copy_native_quant_tags(target, replacement)
        replace_submodule(module, path, replacement)
      elif spec.mode == "rowwise":
        bias = getattr(target, "bias", None)
        if bias is not None:
          bias = bias[:int(getattr(target, "out_features", bias.numel()))]
        replacement = RowParallelLinear(linear=target,
                                        runtime=group_runtime,
                                        shard_spec=spec,
                                        layout=layout,
                                        bias=bias)
        _copy_native_quant_tags(target, replacement)
        replace_submodule(module, path, replacement)
      else:
        raise ValueError(f"Unsupported native quantized shard mode {spec.mode!r} at {path!r}.")
      continue
    # TODO(tp-sp): support bare root nn.Linear wrapping if callers invoke TP without a parent.
    if not path:
      raise ValueError(
        "apply_tensor_parallel_plan cannot replace a bare root nn.Linear in place (path=''); "
        "wrap it in a parent nn.Module and shard by child path.")
    replacement = _shard_single_linear(target,
                                       spec,
                                       layout,
                                       group_runtime,
                                       path,
                                       already_sharded=already_sharded,
                                       device=target_device)
    replace_submodule(module, path, replacement)

  if tp_plan.sequence_layout == "token_sharded":
    validate_sequence_parallel_plan(module, tp_plan)
  if tp_plan.sequence_layout == "token_sharded" and tp_plan.sp_boundary_plan:
    install_sequence_parallel_hooks(module, tp_plan.sp_boundary_plan, group_runtime)

  module._cache_dit_tp_runtime = group_runtime
  _record_applied_plan(module, tp_plan)
  return group_runtime


def convert_legacy_parallel_styles(
  parallelize_plan: Mapping[str, object],
  module: nn.Module | None = None,
) -> TPPlan:
  """Translate a legacy PyTorch ``ColwiseParallel``/``RowwiseParallel`` dict to a ``TPPlan``."""

  from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

  weight_plan = TPWeightPlan()
  activation_layouts: dict[str, ActivationLayout] = {}
  for path, style in parallelize_plan.items():
    if getattr(style, "use_local_output", True) is False:
      raise ValueError(
        f"Unsupported legacy ParallelStyle at {path!r}: use_local_output=False requires DTensor "
        "outputs, which are unsupported under zero-DTensor TP.")
    input_layouts = getattr(style, "input_layouts", ()) or ()
    output_layouts = getattr(style, "output_layouts", ()) or ()
    if len(input_layouts) > 1 or len(output_layouts) > 1:
      raise ValueError(f"Unsupported multi-mesh placements at {path!r}: "
                       f"input_layouts={input_layouts!r}, output_layouts={output_layouts!r}.")
    in_rep = any(placement.is_replicate() for placement in input_layouts)
    out_rep = any(placement.is_replicate() for placement in output_layouts)

    target = module.get_submodule(path) if (module is not None and path) else module
    if isinstance(style, ColwiseParallel):
      if any(not p.is_replicate() for p in input_layouts):
        raise ValueError(
          f"Unsupported ColwiseParallel input_layouts {input_layouts!r} at {path!r}; expected "
          "Replicate().")
      if any(not (p.is_replicate() or p.is_shard(-1)) for p in output_layouts):
        raise ValueError(
          f"Unsupported ColwiseParallel output_layouts {output_layouts!r} at {path!r}; expected "
          "Replicate() or Shard(-1).")
      mode: ShardMode = "embedding_colwise" if isinstance(target, nn.Embedding) else "colwise"
      layout = ActivationLayout(
        input_layout="replicate",
        output_layout="replicate" if out_rep else "shard_last",
      )
    elif isinstance(style, RowwiseParallel):
      if any(not (p.is_replicate() or p.is_shard(-1)) for p in input_layouts):
        raise ValueError(
          f"Unsupported RowwiseParallel input_layouts {input_layouts!r} at {path!r}; expected "
          "Replicate() or Shard(-1).")
      if any(not p.is_replicate() for p in output_layouts):
        raise ValueError(
          f"Unsupported RowwiseParallel output_layouts {output_layouts!r} at {path!r}; expected "
          "Replicate().")
      mode = "rowwise"
      layout = ActivationLayout(
        input_layout="replicate" if in_rep else "shard_last",
        output_layout="replicate",
      )
    else:
      raise TypeError(
        f"Unsupported legacy ParallelStyle {type(style).__name__} at {path!r}; expected "
        "ColwiseParallel or RowwiseParallel.")

    full_in = int(getattr(target, "in_features", 0)) if isinstance(target, nn.Linear) else 0
    full_out = int(getattr(target, "out_features", 0)) if isinstance(target, nn.Linear) else 0
    weight_plan.linear_specs[path] = LinearShardSpec(
      mode=mode,
      full_in_features=full_in,
      full_out_features=full_out,
    )
    activation_layouts[path] = layout

  return TPPlan(
    weight_plan=weight_plan,
    sequence_layout="replicated",
    activation_layouts=activation_layouts,
  )


def parallelize_module(
  module: nn.Module,
  device_mesh: dist.DeviceMesh,
  parallelize_plan: Mapping[str, object],
) -> nn.Module:
  """Drop-in PyTorch ``parallelize_module`` compatible legacy TP planner hook.

  Legacy planners (no ``tp_overlap`` / ``tp_sequence_parallel``) run inside
  :func:`use_legacy_dtensor_tp` and delegate to PyTorch's DTensor ``parallelize_module`` so
  weights, ``DTensor`` placements, ``.bias`` / assignable ``.weight`` and state-dict keys keep
  their existing behavior. Explicit native opt-in paths keep the zero-DTensor ``TPPlan`` runtime.
  """

  if _LEGACY_DTENSOR_TP.get():
    from torch.distributed.tensor.parallel import parallelize_module as torch_parallelize_module
    from ..teardown import record_legacy_distribution

    with record_legacy_distribution(module):
      return torch_parallelize_module(module,
                                      device_mesh=device_mesh,
                                      parallelize_plan=parallelize_plan)

  plan = convert_legacy_parallel_styles(parallelize_plan, module)
  apply_tensor_parallel_plan(module,
                             plan,
                             device_mesh.get_group(),
                             device=mesh_target_device(device_mesh))
  return module


__all__ = [
  "apply_tensor_parallel_plan",
  "convert_legacy_parallel_styles",
  "defer_tp_device_move",
  "is_tp_device_move_deferred",
  "legacy_dtensor_tp_enabled",
  "mesh_target_device",
  "parallelize_module",
  "record_applied_tp_plans",
  "replace_submodule",
  "use_legacy_dtensor_tp",
  "validate_sequence_parallel_plan",
]
