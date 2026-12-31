"""Transactional snapshot and semantic rollback for ``auto_precision``.

The automatic mixed-precision planner quantizes a module in place, calibrates the low-precision
surface, rebuilds selected layers as BF16 shells, runs the high-precision pass and finally applies
structural fused-MLP passes. Every one of those steps mutates the caller's module tree. This module
captures the pre-mutation state needed to restore a semantically equivalent tree when any step
fails, without depending on the identity of the old layer objects.
"""

from dataclasses import dataclass
from typing import Any, Iterable

import torch
from torch import nn

from ..distributed.context_parallel.hooks import HookRegistry
from ..logger import init_logger

logger = init_logger(__name__)

_MISSING = object()
_REGISTRY_FORWARD = object()
_SELF_BOUND_FORWARD = object()
_TORCH_HOOK_ATTRS = (
  "_forward_pre_hooks",
  "_forward_pre_hooks_with_kwargs",
  "_forward_hooks",
  "_forward_hooks_with_kwargs",
  "_forward_hooks_always_called",
  "_backward_pre_hooks",
  "_backward_hooks",
  "_full_backward_hooks",
  "_is_full_backward_hook",
  "_state_dict_hooks",
  "_state_dict_pre_hooks",
  "_load_state_dict_pre_hooks",
  "_load_state_dict_post_hooks",
)
_FUSED_FORWARD_ATTRS = ("_fp8_original_forward", "_fp4_original_forward")
# Diffusers PackedColwiseParallel / PackedRowwiseParallel layout hints (plain ``list[int]`` set at
# ``__init__`` on FLUX/FLUX.2 Linear modules). Never read by ``nn.Linear.forward`` or weight
# copy; only read when diffusers TP hooks are explicitly applied.
_TP_PACKED_LAYOUT_ATTRS = ("_tp_packed_col_blocks", "_tp_packed_row_blocks")
_SAFE_LINEAR_INSTANCE_ATTRS = frozenset({
  "training",
  "in_features",
  "out_features",
  "_parameters",
  "_buffers",
  "_non_persistent_buffers_set",
  "_modules",
  "forward",
  HookRegistry._registry_attr,
  *_TORCH_HOOK_ATTRS,
  *_FUSED_FORWARD_ATTRS,
  *_TP_PACKED_LAYOUT_ATTRS,
})
_LORA_ATTRS = (
  "lora_A",
  "lora_B",
  "lora_embedding_A",
  "lora_embedding_B",
  "lora_alpha",
  "lora_dropout",
  "active_adapters",
  "base_layer",
)
_ROOT_METADATA_EXACT = frozenset({
  "_is_quantized",
  "_quantize_config",
  "_quantize_type",
  "_exclude_layers",
  "_auto_precision_result",
})
_ROOT_METADATA_PREFIXES = ("_fp8_", "_fp4_", "_fused_", "fused_", "_auto_precision_")


def _is_root_managed_attr(name: str) -> bool:
  """Return whether a root attribute belongs to the auto-precision metadata surface."""

  return name in _ROOT_METADATA_EXACT or name.startswith(_ROOT_METADATA_PREFIXES)


def _module_label(name: str) -> str:
  return name or "<root>"


def _is_hook_registry_forward(module: nn.Module, forward: Any) -> bool:
  """Whether an instance ``forward`` override is owned by this module's HookRegistry."""

  del forward
  registry = module.__dict__.get(HookRegistry._registry_attr)
  return registry is not None and getattr(registry, "_module_ref", None) is module


def _lora_attr_names(module: nn.Module) -> list[str]:
  found = []
  for attr in _LORA_ATTRS:
    value = getattr(module, attr, None)
    if value is None or value is False:
      continue
    if isinstance(value, (list, tuple, dict, set)) and not value:
      continue
    found.append(attr)
  return found


def _validate_plain_linear(module: nn.Module, name: str, role: str) -> None:
  from torch.nn.utils import parametrize

  from ..distributed.tensor_parallel.layers import TensorParallelLinear

  label = _module_label(name)
  if isinstance(module, TensorParallelLinear):
    raise ValueError(f"auto_precision cannot treat {label!r} ({role}) as a plain Linear; "
                     "it is a TensorParallelLinear wrapper.")
  if type(module) is not nn.Linear:
    raise ValueError(
      f"auto_precision cannot safely roll back custom Linear layer {label!r} of type "
      f"{type(module).__name__}; only plain torch.nn.Linear or supported "
      "ColumnParallelLinear/RowParallelLinear wrappers with a plain inner nn.Linear are "
      "supported.")
  if module._modules:
    child_names = sorted(module._modules)
    raise ValueError(f"auto_precision cannot safely roll back Linear layer {label!r} that owns "
                     f"child modules {child_names} (for example LoRA or parametrization "
                     "wrappers).")
  lora_attrs = _lora_attr_names(module)
  if lora_attrs:
    raise ValueError(f"auto_precision cannot safely roll back Linear layer {label!r} with LoRA "
                     f"attributes {lora_attrs}.")
  if parametrize.is_parametrized(module):
    raise ValueError(f"auto_precision cannot safely roll back parametrized Linear layer "
                     f"{label!r}.")
  extra_params = sorted(set(module._parameters) - {"weight", "bias"})
  if extra_params:
    raise ValueError(f"auto_precision cannot safely roll back Linear layer {label!r} with extra "
                     f"parameters {extra_params}.")
  buffers = sorted(module._buffers)
  if buffers or getattr(module, "_non_persistent_buffers_set", None):
    raise ValueError(f"auto_precision cannot safely roll back Linear layer {label!r} with "
                     f"registered buffers {buffers}.")
  extra_state = sorted(key for key in module.__dict__ if key not in _SAFE_LINEAR_INSTANCE_ATTRS)
  if extra_state:
    raise ValueError(f"auto_precision cannot safely roll back Linear layer {label!r} with extra "
                     f"instance state {extra_state}.")
  weight = getattr(module, "weight", None)
  if weight is not None and weight.is_meta:
    raise ValueError(f"auto_precision cannot snapshot meta-device Linear layer {label!r}.")
  _validate_dtensor_layout(weight, label, "weight")
  bias_value = getattr(module, "bias", None)
  if bias_value is not None:
    _validate_dtensor_layout(bias_value, label, "bias")
  instance_forward = module.__dict__.get("forward", _MISSING)
  if instance_forward is not _MISSING and not _is_hook_registry_forward(module, instance_forward):
    raise ValueError(f"auto_precision cannot safely roll back Linear layer {label!r} with an "
                     "external instance forward wrapper; remove the forward override or use "
                     "plain nn.Linear.")
  bound_forward = getattr(module, "forward", None)
  bound_func = getattr(bound_forward, "__func__", None)
  if instance_forward is _MISSING and bound_func is not nn.Linear.forward:
    raise ValueError(f"auto_precision cannot safely roll back Linear layer {label!r} with a "
                     "custom forward implementation.")


def _validate_tp_wrapper(wrapper: nn.Module, name: str) -> nn.Module:
  from ..distributed.tensor_parallel.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelLinear,
  )

  label = _module_label(name)
  if not isinstance(wrapper, TensorParallelLinear):
    raise ValueError(f"auto_precision expected a TensorParallelLinear wrapper at {label!r}.")
  if type(wrapper) not in (ColumnParallelLinear, RowParallelLinear):
    raise NotImplementedError(
      f"auto_precision does not support TensorParallelLinear subclass "
      f"{type(wrapper).__name__} at {label!r}; only ColumnParallelLinear and RowParallelLinear "
      "are supported.")
  if getattr(wrapper, "_overlap_plan", None) is not None:
    raise NotImplementedError(f"auto_precision does not support active TP overlap on {label!r}.")
  children = list(wrapper.named_children())
  if len(children) != 1 or children[0][0] != "linear":
    names = [child_name for child_name, _ in children]
    raise ValueError(f"auto_precision cannot safely roll back TensorParallelLinear {label!r} "
                     f"with extra child modules {names}.")
  inner = getattr(wrapper, "linear", None)
  if inner is None:
    raise ValueError(f"auto_precision found no inner linear on TensorParallelLinear {label!r}.")
  _validate_plain_linear(inner, f"{name}.linear" if name else "linear", "TP inner")
  wrapper_forward = wrapper.__dict__.get("forward", _MISSING)
  if (wrapper_forward is not _MISSING and not _is_hook_registry_forward(wrapper, wrapper_forward)):
    raise ValueError(f"auto_precision cannot safely roll back TensorParallelLinear {label!r} "
                     "with an external instance forward wrapper.")
  return inner


def _snapshot_attr_values(module: nn.Module, attrs: tuple[str, ...]) -> dict[str, Any]:
  return {attr: module.__dict__.get(attr, _MISSING) for attr in attrs}


def _restore_attr_values(module: nn.Module, values: dict[str, Any]) -> None:
  for attr, value in values.items():
    if value is _MISSING:
      module.__dict__.pop(attr, None)
    else:
      setattr(module, attr, list(value) if isinstance(value, list) else value)


def _copy_hook_mapping(value: Any) -> Any:
  """Return an independent copy of one torch hook mapping, or ``value`` unchanged."""

  if isinstance(value, dict):
    return value.copy()
  return value


def _snapshot_hook_attrs(module: nn.Module) -> dict[str, Any]:
  """Snapshot torch hook attributes without sharing any hook mapping with the live module."""

  return {
    attr: _copy_hook_mapping(module.__dict__.get(attr, _MISSING))
    for attr in _TORCH_HOOK_ATTRS
  }


def _install_hook_attrs(module: nn.Module, values: dict[str, Any]) -> None:
  """Install snapshotted hook attributes on a fresh shell with fresh mapping copies."""

  for attr, value in values.items():
    if value is _MISSING:
      module.__dict__.pop(attr, None)
      continue
    setattr(module, attr, _copy_hook_mapping(value))


def _snapshot_registry(module: nn.Module) -> tuple[bool, tuple[str, ...]]:
  registry = module.__dict__.get(HookRegistry._registry_attr)
  if registry is None:
    return False, ()
  names = tuple(name for name in getattr(registry, "_hook_order", ())
                if name in getattr(registry, "hooks", {}))
  return True, names


@dataclass(frozen=True)
class _DtensorLayout:
  """Placement and global geometry needed to rebuild one legacy DTensor parameter."""

  device_mesh: Any
  placements: tuple[Any, ...]
  global_shape: tuple[int, ...]
  global_stride: tuple[int, ...]


def _dtensor_layout(tensor: Any) -> _DtensorLayout | None:
  from torch.distributed.tensor import DTensor

  if not isinstance(tensor, DTensor):
    return None
  return _DtensorLayout(device_mesh=tensor.device_mesh,
                        placements=tuple(tensor.placements),
                        global_shape=tuple(int(dim) for dim in tensor.shape),
                        global_stride=tuple(int(step) for step in tensor.stride()))


def _validate_dtensor_layout(tensor: Any, label: str, role: str) -> None:
  """Accept one-dimensional ``Shard(0)``, ``Shard(1)`` or ``Replicate`` placements only."""

  layout = _dtensor_layout(tensor)
  if layout is None:
    return
  if len(layout.placements) != 1:
    raise ValueError(f"auto_precision cannot snapshot legacy DTensor {role} of {label!r} with "
                     f"multi-dimensional placements {list(layout.placements)}; only "
                     "one-dimensional Shard(0), Shard(1) or Replicate are supported.")
  placement = layout.placements[0]
  # Older PyTorch _StridedShard inherits Shard.is_shard; reject strided layouts explicitly.
  if getattr(placement, "split_factor", None) is not None:
    raise ValueError(f"auto_precision cannot snapshot strided legacy DTensor {role} of {label!r} "
                     f"with placement {placement!r}.")
  is_partial = getattr(placement, "is_partial", None)
  if callable(is_partial) and is_partial():
    raise ValueError(f"auto_precision cannot snapshot partial legacy DTensor {role} of {label!r} "
                     f"with placement {placement!r}; all-reduce partial placements first.")
  if not (placement.is_shard(0) or placement.is_shard(1) or placement.is_replicate()):
    raise ValueError(f"auto_precision cannot snapshot legacy DTensor {role} of {label!r} with "
                     f"placement {placement!r}; only Shard(0), Shard(1) or Replicate are "
                     "supported.")
  if int(getattr(layout.device_mesh, "ndim", 1) or 1) != 1:
    raise ValueError(f"auto_precision cannot snapshot legacy DTensor {role} of {label!r} on a "
                     f"{layout.device_mesh.ndim}-dimensional device mesh.")


def _local_plain_copy(tensor: torch.Tensor) -> torch.Tensor:
  """Return a plain, detached CPU copy of a local weight shard."""

  from torch.distributed.tensor import DTensor

  local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
  return local.detach().to("cpu", copy=True)


def _rebuild_parameter_value(ref: torch.Tensor, layout: _DtensorLayout | None, device: torch.device,
                             dtype: torch.dtype) -> torch.Tensor:
  local = ref.to(device=device, dtype=dtype, copy=True)
  if layout is None:
    return local
  from torch.distributed.tensor import DTensor

  return DTensor.from_local(local,
                            layout.device_mesh,
                            layout.placements,
                            shape=layout.global_shape,
                            stride=layout.global_stride,
                            run_check=False)


@dataclass
class _LayerSnapshot:
  name: str
  parent_path: str
  parent_id: int
  leaf_name: str
  is_tp: bool
  wrapper_type: type | None
  wrapper_training: bool
  inner_type: type
  in_features: int
  out_features: int
  weight_ref: torch.Tensor
  weight_device: torch.device
  weight_dtype: torch.dtype
  weight_requires_grad: bool
  weight_layout: _DtensorLayout | None
  bias_ref: torch.Tensor | None
  bias_device: torch.device | None
  bias_dtype: torch.dtype | None
  bias_requires_grad: bool | None
  bias_layout: _DtensorLayout | None
  training: bool
  hook_attrs: dict[str, Any]
  registry_present: bool
  registry_names: tuple[str, ...]
  instance_forward: Any
  fused_markers: dict[str, Any]

  @property
  def weight_shape(self) -> tuple[int, ...]:
    """:returns: Global weight geometry, independent of the local shard layout."""

    if self.weight_layout is not None:
      return self.weight_layout.global_shape
    return tuple(int(dim) for dim in self.weight_ref.shape)


@dataclass
class _ModuleTreeState:
  name: str
  module_id: int
  training: bool
  forward: Any
  fused_markers: dict[str, Any]


class AutoPrecisionTransaction:
  """Snapshot a module tree before auto-precision mutation and restore it on failure."""

  def __init__(self, module: nn.Module, layer_names: Iterable[str]) -> None:
    self.module = module
    self.layer_names = tuple(dict.fromkeys(layer_names))
    self.refs: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
    self._layers: dict[str, _LayerSnapshot] = {}
    self._owned_paths: set[str] = set()
    self._module_states: list[_ModuleTreeState] = []
    self._root_attrs: dict[str, Any] = {}
    self._committed = False
    self._rolled_back = False
    self._validate_layers()
    self._capture_root_attrs()
    self._capture_layers()
    self._capture_module_tree()

  def _target(self, name: str) -> tuple[nn.Module, nn.Module, bool]:
    if not name:
      raise ValueError(
        "auto_precision cannot safely roll back a bare root Linear layer; wrap it in a parent "
        "nn.Module before enabling auto_precision.")
    target = self.module.get_submodule(name)
    from ..distributed.tensor_parallel.layers import TensorParallelLinear

    is_tp = isinstance(target, TensorParallelLinear)
    if is_tp:
      inner = _validate_tp_wrapper(target, name)
      return target, inner, True
    _validate_plain_linear(target, name, "target")
    return target, target, False

  def _validate_layers(self) -> None:
    paths_by_id: dict[int, list[str]] = {}
    for path, sub in self.module.named_modules(remove_duplicate=False):
      paths_by_id.setdefault(id(sub), []).append(path)
    for name in self.layer_names:
      target, inner, is_tp = self._target(name)
      self._owned_paths.add(name)
      managed = [(name, target)]
      if is_tp:
        self._owned_paths.add(f"{name}.linear")
        managed.append((f"{name}.linear", inner))
      for path, module in managed:
        aliases = [other for other in paths_by_id.get(id(module), ()) if other != path]
        if aliases:
          raise ValueError(
            f"auto_precision cannot safely roll back aliased Linear layer {path!r}; the same "
            f"module is also registered as {aliases}.")

  def _capture_root_attrs(self) -> None:
    self._root_attrs = {
      key: value
      for key, value in self.module.__dict__.items() if _is_root_managed_attr(key)
    }

  def _capture_layers(self) -> None:
    for name in self.layer_names:
      target, inner, is_tp = self._target(name)
      parent_path, _, leaf_name = name.rpartition(".")
      parent = self.module.get_submodule(parent_path) if parent_path else self.module
      wrapper_type = type(target) if is_tp else None
      wrapper_training = bool(target.training) if is_tp else bool(inner.training)
      weight = inner.weight
      bias = getattr(inner, "bias", None)
      weight_layout = _dtensor_layout(weight)
      bias_layout = None if bias is None else _dtensor_layout(bias)
      weight_ref = _local_plain_copy(weight)
      bias_ref = None if bias is None else _local_plain_copy(bias)
      global_shape = (weight_layout.global_shape if weight_layout is not None else tuple(
        int(d) for d in weight.shape))
      registry_present, registry_names = _snapshot_registry(inner)
      if registry_present and registry_names:
        instance_forward: Any = _REGISTRY_FORWARD
      else:
        raw_forward = inner.__dict__.get("forward", _MISSING)
        if raw_forward is not _MISSING and getattr(raw_forward, "__self__", None) is inner:
          instance_forward = _SELF_BOUND_FORWARD
        else:
          instance_forward = raw_forward
      markers = _snapshot_attr_values(inner, _FUSED_FORWARD_ATTRS + _TP_PACKED_LAYOUT_ATTRS)
      self._layers[name] = _LayerSnapshot(
        name=name,
        parent_path=parent_path,
        parent_id=id(parent),
        leaf_name=leaf_name,
        is_tp=is_tp,
        wrapper_type=wrapper_type,
        wrapper_training=wrapper_training,
        inner_type=type(inner),
        in_features=int(global_shape[1]),
        out_features=int(global_shape[0]),
        weight_ref=weight_ref,
        weight_device=weight.device,
        weight_dtype=weight.dtype,
        weight_requires_grad=bool(weight.requires_grad),
        weight_layout=weight_layout,
        bias_ref=bias_ref,
        bias_device=None if bias is None else bias.device,
        bias_dtype=None if bias is None else bias.dtype,
        bias_requires_grad=None if bias is None else bool(bias.requires_grad),
        bias_layout=bias_layout,
        training=bool(inner.training),
        hook_attrs=_snapshot_hook_attrs(inner),
        registry_present=registry_present,
        registry_names=registry_names,
        instance_forward=instance_forward,
        fused_markers=markers,
      )
      self.refs[name] = (weight_ref, bias_ref)

  def _capture_module_tree(self) -> None:
    for name, sub in self.module.named_modules():
      if name in self._owned_paths:
        continue
      self._module_states.append(
        _ModuleTreeState(
          name=name,
          module_id=id(sub),
          training=bool(sub.training),
          forward=sub.__dict__.get("forward", _MISSING),
          fused_markers=_snapshot_attr_values(sub, _FUSED_FORWARD_ATTRS + _TP_PACKED_LAYOUT_ATTRS),
        ))

  def _build_shell(self, snapshot: _LayerSnapshot) -> nn.Linear:
    linear = nn.Linear(
      snapshot.in_features,
      snapshot.out_features,
      bias=False,
      device="meta",
      dtype=snapshot.weight_dtype,
    )
    weight = nn.Parameter(
      _rebuild_parameter_value(snapshot.weight_ref, snapshot.weight_layout, snapshot.weight_device,
                               snapshot.weight_dtype),
      requires_grad=snapshot.weight_requires_grad,
    )
    linear.weight = weight
    if snapshot.bias_ref is not None:
      bias = nn.Parameter(
        _rebuild_parameter_value(snapshot.bias_ref, snapshot.bias_layout, snapshot.bias_device,
                                 snapshot.bias_dtype),
        requires_grad=bool(snapshot.bias_requires_grad),
      )
      linear.bias = bias
    else:
      linear.register_parameter("bias", None)
    linear.training = snapshot.training
    _install_hook_attrs(linear, snapshot.hook_attrs)
    _restore_attr_values(linear, snapshot.fused_markers)
    return linear

  def _restore_registry(self, snapshot: _LayerSnapshot, current: nn.Module | None,
                        shell: nn.Module) -> None:
    attr = HookRegistry._registry_attr
    if not snapshot.registry_present:
      if attr in shell.__dict__:
        delattr(shell, attr)
      return
    if snapshot.registry_names:
      current_registry = (current.__dict__.get(attr) if isinstance(current, nn.Module) else None)
      if current_registry is None or not getattr(current_registry, "_hook_order", None):
        raise RuntimeError(
          f"auto_precision rollback lost HookRegistry hooks for {snapshot.name!r}; expected "
          f"{list(snapshot.registry_names)} on the current layer.")
      HookRegistry.transfer_hooks(current, shell)
      new_registry = shell.__dict__.get(attr)
      actual_names = (tuple(getattr(new_registry, "_hook_order",
                                    ())) if new_registry is not None else ())
      if actual_names != snapshot.registry_names:
        raise RuntimeError(
          f"auto_precision rollback restored HookRegistry hooks {actual_names!r} for "
          f"{snapshot.name!r}, expected {snapshot.registry_names!r}.")
      return
    if attr not in shell.__dict__:
      HookRegistry.check_if_exists_or_initialize(shell)

  def _restore_instance_forward(self, snapshot: _LayerSnapshot, shell: nn.Module) -> None:
    if snapshot.registry_present and snapshot.registry_names:
      return
    if snapshot.instance_forward is _MISSING:
      shell.__dict__.pop("forward", None)
    elif snapshot.instance_forward is _SELF_BOUND_FORWARD:
      forward = getattr(type(shell), "forward")
      setattr(shell, "forward", forward.__get__(shell, type(shell)))
    elif snapshot.instance_forward is not _REGISTRY_FORWARD:
      setattr(shell, "forward", snapshot.instance_forward)

  def _restore_layer(self, snapshot: _LayerSnapshot) -> None:
    parent = (self.module.get_submodule(snapshot.parent_path)
              if snapshot.parent_path else self.module)
    if snapshot.is_tp:
      current_wrapper = getattr(parent, snapshot.leaf_name, None)
      if current_wrapper is None or not isinstance(current_wrapper, snapshot.wrapper_type):
        raise RuntimeError(f"auto_precision rollback expected {snapshot.name!r} to remain a "
                           f"{snapshot.wrapper_type.__name__} wrapper.")
      shell = self._build_shell(snapshot)
      current_wrapper.replace_local_linear(shell)
      self._verify_transferred_registry(snapshot, shell)
      self._restore_instance_forward(snapshot, shell)
      current_wrapper.training = snapshot.wrapper_training
      return
    current = getattr(parent, snapshot.leaf_name, None)
    shell = self._build_shell(snapshot)
    self._restore_registry(snapshot, current, shell)
    self._restore_instance_forward(snapshot, shell)
    setattr(parent, snapshot.leaf_name, shell)

  def _verify_transferred_registry(self, snapshot: _LayerSnapshot, shell: nn.Module) -> None:
    attr = HookRegistry._registry_attr
    if not snapshot.registry_present:
      return
    if snapshot.registry_names:
      registry = shell.__dict__.get(attr)
      actual_names = (tuple(getattr(registry, "_hook_order", ())) if registry is not None else ())
      if actual_names != snapshot.registry_names:
        raise RuntimeError(
          f"auto_precision rollback did not transfer HookRegistry hooks {actual_names!r} to "
          f"{snapshot.name!r}, expected {snapshot.registry_names!r}.")
      return
    if attr not in shell.__dict__:
      HookRegistry.check_if_exists_or_initialize(shell)

  def _restore_module_tree(self) -> None:
    for state in self._module_states:
      try:
        current = self.module.get_submodule(state.name) if state.name else self.module
      except AttributeError:
        continue
      if id(current) != state.module_id:
        continue
      current.training = state.training
      if state.forward is _MISSING:
        current.__dict__.pop("forward", None)
      else:
        setattr(current, "forward", state.forward)
      _restore_attr_values(current, state.fused_markers)

  def _restore_root_attrs(self) -> None:
    for key in list(self.module.__dict__):
      if _is_root_managed_attr(key):
        delattr(self.module, key)
    for key, value in self._root_attrs.items():
      setattr(self.module, key, value)

  def replace_with_bf16_shell(self, name: str) -> nn.Module:
    """Replace one selected high-precision layer with a BF16 shell on its original device."""

    snapshot = self._layers[name]
    parent = (self.module.get_submodule(snapshot.parent_path)
              if snapshot.parent_path else self.module)
    if snapshot.is_tp:
      target = getattr(parent, snapshot.leaf_name)
      shell = self._build_shell(snapshot)
      target.replace_local_linear(shell)
      self._verify_transferred_registry(snapshot, shell)
      self._restore_instance_forward(snapshot, shell)
      target.training = snapshot.wrapper_training
      return shell
    current = getattr(parent, snapshot.leaf_name)
    shell = self._build_shell(snapshot)
    self._restore_registry(snapshot, current, shell)
    self._restore_instance_forward(snapshot, shell)
    setattr(parent, snapshot.leaf_name, shell)
    return shell

  def is_bf16_shell(self, name: str) -> bool:
    snapshot = self._layers[name]
    try:
      target = self.module.get_submodule(name)
    except AttributeError:
      return False
    if snapshot.is_tp:
      if not isinstance(target, snapshot.wrapper_type):
        return False
      inner = getattr(target, "linear", None)
    else:
      inner = target
    weight = getattr(inner, "weight", None)
    if not (type(inner) is nn.Linear and isinstance(weight, torch.Tensor)
            and weight.dtype == snapshot.weight_dtype):
      return False
    if snapshot.weight_layout is not None:
      layout = _dtensor_layout(weight)
      return (layout is not None and layout.global_shape == snapshot.weight_layout.global_shape
              and layout.placements == snapshot.weight_layout.placements
              and layout.global_stride == snapshot.weight_layout.global_stride)
    return tuple(weight.shape) == snapshot.weight_shape

  def _assert_same_root(self, stage: str) -> None:
    for snapshot in self._layers.values():
      parent = (self.module.get_submodule(snapshot.parent_path)
                if snapshot.parent_path else self.module)
      if id(parent) != snapshot.parent_id:
        raise RuntimeError(
          f"auto_precision {stage} expected layer {snapshot.name!r} to still live under the "
          "captured module root; the module tree was replaced.")

  def _assert_shell_geometry(self, snapshot: _LayerSnapshot) -> None:
    if not self.is_bf16_shell(snapshot.name):
      raise RuntimeError(
        f"auto_precision restore_bf16_surface() did not restore {snapshot.name!r} to its captured "
        "BF16 shell geometry.")
    target = self.module.get_submodule(snapshot.name)
    inner = getattr(target, "linear", None) if snapshot.is_tp else target
    bias = getattr(inner, "bias", None)
    if snapshot.bias_ref is None:
      if bias is not None:
        raise RuntimeError(f"auto_precision restore_bf16_surface() installed an unexpected bias on "
                           f"{snapshot.name!r}.")
      return
    if not isinstance(bias, torch.Tensor):
      raise RuntimeError(
        f"auto_precision restore_bf16_surface() lost the captured bias of {snapshot.name!r}.")
    if tuple(bias.shape) != tuple(snapshot.bias_ref.shape) or bias.dtype != snapshot.bias_dtype:
      raise RuntimeError(f"auto_precision restore_bf16_surface() restored bias geometry "
                         f"{tuple(bias.shape)}/{bias.dtype} for {snapshot.name!r}, expected "
                         f"{tuple(snapshot.bias_ref.shape)}/{snapshot.bias_dtype}.")

  def restore_bf16_surface(self) -> None:
    """Restore all captured layers and root metadata without consuming snapshots.

    The method is repeatable: every call rebuilds fresh BF16 shells with the captured weight and
    bias geometry, restores the root-managed attributes and verifies the restored surface. It
    keeps ``refs``, ``_layers``, ``_module_states`` and ``_root_attrs`` intact, never rewrites
    unrelated module-tree forwards and never takes the one-shot :meth:`rollback` failure path.

    :raises RuntimeError: When the transaction is committed or rolled back, when the captured
      module root changed, or when a restored target is not the captured BF16 shell.
    """

    if self._rolled_back or self._committed:
      raise RuntimeError(
        "auto_precision restore_bf16_surface() requires an open transaction; this transaction is "
        f"{'committed' if self._committed else 'already rolled back'}.")
    if not self._layers:
      raise RuntimeError("auto_precision restore_bf16_surface() has no layer snapshots left.")
    self._assert_same_root("restore_bf16_surface()")
    errors: list[tuple[str, BaseException]] = []
    for snapshot in list(self._layers.values()):
      try:
        self._restore_layer(snapshot)
        self._assert_shell_geometry(snapshot)
      except BaseException as exc:
        errors.append((f"layer {snapshot.name!r}", exc))
    try:
      self._restore_root_attrs()
    except BaseException as exc:
      errors.append(("root metadata", exc))
    if errors:
      details = "; ".join(f"{label}: {type(exc).__name__}: {exc}" for label, exc in errors)
      raise RuntimeError(
        f"auto_precision restore_bf16_surface() failed while restoring {len(errors)} item(s): "
        f"{details}") from errors[0][1]

  def rollback(self) -> None:
    """Restore layers, forward wrappers, hooks, HookRegistry and root metadata.

    Every layer is attempted even when an earlier layer fails to restore; the module tree and
    root metadata are always restored afterwards. Snapshot references are released in a
    ``finally`` block and the transaction stays idempotently rolled back. All restoration
    failures are reported together in one ``RuntimeError``.
    """

    if self._rolled_back or self._committed:
      return
    errors: list[tuple[str, BaseException]] = []
    try:
      for snapshot in list(self._layers.values()):
        try:
          self._restore_layer(snapshot)
        except BaseException as exc:
          errors.append((f"layer {snapshot.name!r}", exc))
      try:
        self._restore_module_tree()
      except BaseException as exc:
        errors.append(("module tree", exc))
      try:
        self._restore_root_attrs()
      except BaseException as exc:
        errors.append(("root metadata", exc))
    finally:
      self._rolled_back = True
      self.refs.clear()
      self._layers.clear()
      self._module_states.clear()
      self._root_attrs.clear()
    if errors:
      details = "; ".join(f"{label}: {type(exc).__name__}: {exc}" for label, exc in errors)
      raise RuntimeError(f"auto_precision rollback failed while restoring {len(errors)} item(s): "
                         f"{details}") from errors[0][1]

  def commit(self) -> None:
    """Release snapshot references after a successful transaction."""

    if self._rolled_back or self._committed:
      return
    self._committed = True
    self.refs.clear()
    self._layers.clear()
    self._module_states.clear()
    self._root_attrs.clear()


__all__ = ["AutoPrecisionTransaction"]
