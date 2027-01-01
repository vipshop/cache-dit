"""Layerwise CPU/GPU offload for ``nn.Module`` trees.

This module implements cache-dit's bucket-style layerwise offload. Selected submodules of a root
module act as the units of onload/offload. Instead of strictly streaming one layer in and one
layer out, runtime treats them as a short pipeline so the host-to-device transfer of one bucket
can overlap with compute of nearby buckets. See ``docs/user_guide/OFFLOAD.md`` for usage.

Key design ingredients
======================

* **Pinned CPU mirror.** Every selected target keeps its parameters and buffers on a pinned CPU
  tensor (``_LayerwiseTensorState``). Onload H2D and offload D2H copy directly between this
  mirror and reusable GPU storage, never going through pageable memory. Pinning is best-effort: a
  refused host allocation degrades that mirror to pageable memory (correct, but the prefetch
  overlap mostly collapses into synchronous copies).

* **Two independent CUDA copy stream pools.** Onload and offload each own a stream pool sized by
  ``transfer_buckets`` / ``max_copy_streams`` and bookkept by ``_CopyStreamPool``. Streams are
  picked round-robin with a least-loaded tiebreaker so a slow offload D2H does not block the next
  onload H2D on the same lane.

* **Forward prefetch with two budgets.** When a target's pre-hook fires, runtime first consumes
  any pending prefetch slot for the current target, then refills the lookahead window for future
  targets. The window is bounded by an optional target-count cap (``prefetch_limit`` =>
  ``min(4 * transfer_buckets, 8)``) and an optional byte-budget cap
  (``max_inflight_prefetch_bytes``).

* **Persistent bins.** ``persistent_buckets`` targets stay resident on the onload device for the
  full handle lifetime. ``persistent_bins`` spreads them across evenly distributed contiguous
  ranges so deeper models do not concentrate all hot weights at the prefix.

* **keep_activations_onload_device fast path.** When the selected targets cover every
  parameterized leaf submodule, runtime registers a pair of root-level hooks that move inputs
  onto the onload device once and the final output back to the caller's device once, eliminating
  per-leaf activation device round-trips.

Public API
==========

* :func:`layerwise_offload` / :func:`layerwise_cpu_offload` — generic and CPU-specific entry points.
* :func:`get_layerwise_offload_handles` / :func:`remove_layerwise_offload` — lifecycle helpers.
* :class:`LayerwiseOffloadHandle` / :class:`LayerwiseOffloadHandleGroup` — handle objects returned
  by the entry points and discoverable via ``get_layerwise_offload_handles``.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import inspect
import re
from decimal import Decimal
from typing import Any, Callable, Iterable

import torch
from torch import nn

from ..distributed.config import validate_tp_compatibility
from ..logger import init_logger
from ..platforms import current_platform, is_cuda_alike_device

_TP_SP_HOOKS_ATTR = "_cache_dit_tp_sp_hooks"

try:
  from diffusers import DiffusionPipeline
except ImportError:
  DiffusionPipeline = None

try:
  from ..caching import BlockAdapter
except ImportError:
  BlockAdapter = None

from ..utils import is_modular_pipeline

try:
  from accelerate.hooks import AlignDevicesHook as _AccelerateAlignDevicesHook
  from accelerate.hooks import CpuOffload as _AccelerateCpuOffload
except ImportError:
  _AccelerateAlignDevicesHook = None
  _AccelerateCpuOffload = None

logger = init_logger(__name__)

_LAYERWISE_OFFLOAD_HANDLES_ATTR = "_cache_dit_layerwise_offload_handles"
_ROOT_TARGET_NAME = "<root>"
_MAX_EFFECTIVE_ASYNC_TRANSFER_BUCKETS = 4
_MAX_FUTURE_PREFETCH_WINDOW = 8
_BYTE_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?i?b)?\s*$", re.IGNORECASE)
_BYTE_SIZE_UNITS = {
  None: 1,
  "b": 1,
  "kib": 1024,
  "mib": 1024 ** 2,
  "gib": 1024 ** 3,
  "tib": 1024 ** 4,
  "kb": 1024,
  "mb": 1024 ** 2,
  "gb": 1024 ** 3,
  "tb": 1024 ** 4,
}


def _parse_byte_size_arg(value: str) -> int:
  """Parse a positive byte-size string.

  Accepts raw byte integers such as ``4096`` and binary-size suffixes such as ``512MiB`` or
  ``4GiB``. Decimal values are allowed when a suffix is present, for example ``0.5GiB``.

  :param value: Raw byte-size string.
  :returns: Parsed positive size in bytes.
  """

  match = _BYTE_SIZE_RE.match(value)
  if match is None:
    raise argparse.ArgumentTypeError("Expected a positive byte value like 4096, 512MiB, or 4GiB.")

  number_text, unit_text = match.groups()
  try:
    number = Decimal(number_text)
  except Exception as exc:
    raise argparse.ArgumentTypeError(
      f"Invalid byte-size value {value!r}; expected a positive number.") from exc

  if number <= 0:
    raise argparse.ArgumentTypeError(f"Byte-size value must be > 0, got {value!r}.")

  normalized_unit = unit_text.lower() if unit_text is not None else None
  multiplier = _BYTE_SIZE_UNITS.get(normalized_unit)
  if multiplier is None:
    raise argparse.ArgumentTypeError(
      f"Unsupported byte-size suffix in {value!r}; use bytes or KiB/MiB/GiB/TiB.")

  byte_value = number * multiplier
  if byte_value != byte_value.to_integral_value():
    raise argparse.ArgumentTypeError(
      f"Byte-size value {value!r} does not resolve to a whole number of bytes.")
  return int(byte_value)


def _normalize_max_inflight_prefetch_bytes_arg(value: int | str | None) -> int | None:
  """Normalize ``max_inflight_prefetch_bytes`` user input to a positive int or ``None``.

  Accepts ``int`` (must be ``>= 1``), ``str`` (parsed via :func:`_parse_byte_size_arg`,
  e.g. ``"8gib"``), or ``None`` (no byte budget).

  :param value: Raw user value to validate and convert.
  :returns: Byte budget as an ``int``, or ``None`` when no cap is requested.
  :raises TypeError: When ``value`` has an unsupported type (including ``bool``).
  :raises ValueError: When ``value`` is ``< 1`` or fails byte-size parsing.
  """
  if value is None:
    return None
  if isinstance(value, bool):
    raise TypeError(f"max_inflight_prefetch_bytes must be an int, str, or None, got {type(value)}.")
  if isinstance(value, int):
    if value < 1:
      raise ValueError(f"max_inflight_prefetch_bytes must be >= 1, got {value}.")
    return value
  if isinstance(value, str):
    try:
      return _parse_byte_size_arg(value)
    except argparse.ArgumentTypeError as exc:
      raise ValueError(str(exc)) from exc
  raise TypeError(f"max_inflight_prefetch_bytes must be an int, str, or None, got {type(value)}.")


def _resolve_persistent_target_spans(
  *,
  target_count: int,
  persistent_buckets: int,
  persistent_bins: int,
) -> list[tuple[int, int]]:
  """Compute contiguous persistent ranges over the target list.

  Splits the targets into ``persistent_bins`` evenly distributed bins, then round-robin allocates
  ``persistent_buckets`` slots starting from each bin's prefix. This avoids concentrating all hot
  weights at the model prefix when ``persistent_buckets`` is small.

  :param target_count: Total number of selected targets.
  :param persistent_buckets: Requested count of persistent targets (clamped to ``target_count``).
  :param persistent_bins: Number of bins to spread persistent ranges across.
  :returns: List of ``(start, end)`` half-open index ranges, in original target order.
  """
  effective_persistent_buckets = min(persistent_buckets, target_count)
  if target_count <= 0 or effective_persistent_buckets <= 0:
    return []

  effective_persistent_bins = min(max(persistent_bins, 1), effective_persistent_buckets,
                                  target_count)
  boundaries = [(index * target_count) // effective_persistent_bins
                for index in range(effective_persistent_bins + 1)]
  capacities = [
    boundaries[index + 1] - boundaries[index] for index in range(effective_persistent_bins)
  ]
  allocations = [0 for _ in range(effective_persistent_bins)]

  remaining = effective_persistent_buckets
  while remaining > 0:
    made_progress = False
    for index, capacity in enumerate(capacities):
      if allocations[index] >= capacity:
        continue
      allocations[index] += 1
      remaining -= 1
      made_progress = True
      if remaining == 0:
        break
    if not made_progress:
      break

  return [(boundaries[index], boundaries[index] + allocated)
          for index, allocated in enumerate(allocations) if allocated > 0]


def _collect_persistent_target_spans(targets: list["_LayerwiseTarget"]) -> list[tuple[int, int]]:
  """Collect contiguous index ranges of targets currently flagged ``persistent=True``.

  :param targets: Ordered target list.
  :returns: List of ``(start, end)`` half-open ranges where every contained target is persistent.
  """
  spans: list[tuple[int, int]] = []
  span_start: int | None = None
  for index, target in enumerate(targets):
    if target.persistent:
      if span_start is None:
        span_start = index
      continue
    if span_start is not None:
      spans.append((span_start, index))
      span_start = None
  if span_start is not None:
    spans.append((span_start, len(targets)))
  return spans


def _target_prefetch_residency_bytes(target: "_LayerwiseTarget") -> int:
  """Return the total CPU-mirror byte size of a target's pinned tensor states."""
  return sum(tensor_state.cpu_tensor.numel() * tensor_state.cpu_tensor.element_size()
             for tensor_state in target.tensor_states)


_FORWARD_HOOK_SUPPORTS_ALWAYS_CALL = "always_call" in inspect.signature(
  nn.Module.register_forward_hook).parameters
_FORWARD_HOOK_SUPPORTS_PREPEND = "prepend" in inspect.signature(
  nn.Module.register_forward_hook).parameters
_FORWARD_PRE_HOOK_SUPPORTS_PREPEND = "prepend" in inspect.signature(
  nn.Module.register_forward_pre_hook).parameters


def _map_tensors(value: Any, *, transform: Callable[[torch.Tensor], torch.Tensor]) -> Any:
  """Recursively apply ``transform`` to every tensor in a tuple/list/dict/dataclass tree."""
  if isinstance(value, torch.Tensor):
    return transform(value)
  if dataclasses.is_dataclass(value) and not isinstance(value, type):
    init_field_values: dict[str, Any] = {}
    non_init_field_values: dict[str, Any] = {}
    for field in dataclasses.fields(value):
      mapped_value = _map_tensors(getattr(value, field.name), transform=transform)
      if field.init:
        init_field_values[field.name] = mapped_value
      else:
        non_init_field_values[field.name] = mapped_value

    rebuilt_value = dataclasses.replace(value, **init_field_values)
    for field_name, mapped_value in non_init_field_values.items():
      object.__setattr__(rebuilt_value, field_name, mapped_value)
    return rebuilt_value
  if isinstance(value, tuple):
    return tuple(_map_tensors(item, transform=transform) for item in value)
  if isinstance(value, list):
    return [_map_tensors(item, transform=transform) for item in value]
  if isinstance(value, dict):
    return {key: _map_tensors(item, transform=transform) for key, item in value.items()}
  return value


def _find_first_tensor_device(value: Any) -> torch.device | None:
  """Walk a tuple/list/dict tree and return the device of the first :class:`torch.Tensor` found."""
  if isinstance(value, torch.Tensor):
    return value.device
  if isinstance(value, tuple) or isinstance(value, list):
    for item in value:
      device = _find_first_tensor_device(item)
      if device is not None:
        return device
    return None
  if isinstance(value, dict):
    for item in value.values():
      device = _find_first_tensor_device(item)
      if device is not None:
        return device
  return None


def _move_tree_to_device(
  value: Any,
  device: torch.device,
  *,
  non_blocking: bool,
) -> Any:
  """Return a copy of ``value`` with every contained :class:`torch.Tensor` moved to ``device``."""
  return _map_tensors(
    value,
    transform=lambda tensor: tensor.to(device=device, non_blocking=non_blocking),
  )


def _module_has_direct_state(module: nn.Module) -> bool:
  """Return ``True`` when ``module`` has at least one direct (non-recursive) parameter or buffer."""
  try:
    next(module.parameters(recurse=False))
    return True
  except StopIteration:
    pass

  try:
    next(module.buffers(recurse=False))
    return True
  except StopIteration:
    pass
  return False


def _module_uses_meta_tensors(module: nn.Module) -> bool:
  """Return ``True`` when any parameter or buffer of ``module`` lives on the meta device."""
  for tensor in list(module.parameters()) + list(module.buffers()):
    if tensor.device.type == "meta":
      return True
  return False


def _move_module_state(module: nn.Module, device: torch.device, *, non_blocking: bool) -> None:
  """Move ``module`` parameters and buffers to ``device``, refusing meta tensors."""
  if _module_uses_meta_tensors(module):
    raise ValueError(
      "Layerwise offload does not support modules with meta tensors. Remove external meta-based "
      "offload hooks or materialize the module before applying cache_dit.offload.")
  module.to(device=device, non_blocking=non_blocking)


class _LayerwiseExecutionDeviceHook:
  """Stand-in for an accelerate offload hook that only advertises the execution device.

  `DiffusionPipeline._execution_device` — and every modular pipeline that creates step tensors for
  itself — reads the device from accelerate's offload hooks. Once cache-dit streams a component by
  itself there is no accelerate hook, so the pipeline falls back to the residency device (CPU) and
  builds its latents there. This marker carries the single attribute that contract reads, plus the
  two methods `accelerate.remove_hook_from_module` calls, and nothing else: it installs no wrapper
  and changes no forward.
  """

  def __init__(self, execution_device: torch.device):
    self.execution_device = torch.device(execution_device)

  def init_hook(self, module: nn.Module) -> nn.Module:
    """Return the module unchanged, mirroring accelerate's hook protocol."""
    return module

  def detach_hook(self, module: nn.Module) -> nn.Module:
    """Return the module unchanged, mirroring accelerate's hook protocol."""
    return module


def _mark_execution_device(module: nn.Module, device: torch.device) -> None:
  """Advertise where an offloaded root runs, unless something else already does.

  A real accelerate offload hook is left untouched: it stays authoritative, and cache-dit refuses
  to stream a module that already has one.

  :param module: Offload root that was just wrapped.
  :param device: Device its forward now runs on.
  """
  existing = getattr(module, "_hf_hook", None)
  if existing is None or isinstance(existing, _LayerwiseExecutionDeviceHook):
    module._hf_hook = _LayerwiseExecutionDeviceHook(device)


def _find_offload_related_hf_hook(module: nn.Module) -> tuple[str, Any] | None:
  """Find an existing HuggingFace ``accelerate`` offload hook attached to any submodule.

  Walks through ``module.named_modules()``, inspects each ``_hf_hook`` attribute (recursing into
  ``hook.hooks`` chains), and returns the first hook that performs CPU offloading. This is used
  by callers that want to detect when accelerate has already wired its own offload behavior so
  cache-dit can skip or unwrap it.

  :param module: Root module to search.
  :returns: ``(submodule_name, hook)`` for the first offload-related accelerate hook found, or
    ``None`` if none is registered.
  """

  def _iter(hook: Any):
    if hook is None:
      return
    yield hook
    nested = getattr(hook, "hooks", None)
    if isinstance(nested, (list, tuple)):
      for inner in nested:
        yield from _iter(inner)

  def _is_offload(hook: Any) -> bool:
    if hook is None:
      return False
    if _AccelerateCpuOffload is not None and isinstance(hook, _AccelerateCpuOffload):
      return True
    if _AccelerateAlignDevicesHook is not None and isinstance(hook, _AccelerateAlignDevicesHook):
      return bool(getattr(hook, "offload", False))
    cls_name = type(hook).__name__
    if cls_name == "CpuOffload":
      return True
    if cls_name == "AlignDevicesHook":
      return bool(getattr(hook, "offload", False))
    return False

  for submodule_name, submodule in module.named_modules():
    registered_hook = getattr(submodule, "_hf_hook", None)
    if registered_hook is None:
      continue
    for hook in _iter(registered_hook):
      if _is_offload(hook):
        return submodule_name, hook
  return None


def _call_module_filter(
  module_filter: Callable[[str, nn.Module], bool],
  *,
  name: str,
  module: nn.Module,
) -> bool:
  """Invoke a user-provided module filter with the standard ``(name, module)`` signature.

  :param module_filter: Predicate used to decide whether a discovered submodule should participate
    in layerwise offload.
  :param name: Submodule name relative to the root module.
  :param module: Submodule instance under consideration.
  :returns: Truthy filter result coerced to ``bool``.
  """

  return bool(module_filter(name, module))


def _default_module_filter(name: str, module: nn.Module) -> bool:
  """Default predicate selecting parameterized leaf submodules (children-free, has
  params/buffers)."""
  if name == "":
    return False
  if any(True for _ in module.children()):
    return False
  if not _module_has_direct_state(module):
    return False
  # Streaming relies on the pre/post `forward` hooks of `module.__call__`. A state holder whose class
  # never implements `forward` — e.g. Stable Audio 3's `SoftNormBottleneck`, consumed through a plain
  # `decode()` method — would be parked on the offload device and never brought back, so it has to stay
  # resident instead of being selected.
  return type(module).forward is not nn.Module.forward


def _iter_unstreamable_state_holders(
  root_module: nn.Module,
  *,
  resolved_targets: list[tuple[str, nn.Module]],
) -> list[tuple[str, nn.Module]]:
  """Collect leaf state holders that are not selected and can never be streamed.

  A leaf module whose class does not implement `forward` (Stable Audio 3's `SoftNormBottleneck` is
  consumed through a plain `decode()` method) has no call boundary for the streaming hooks, so if it
  is left on the offload device its parameters never come back and the next use fails on a device
  mismatch.

  :param root_module: Module the offload hooks are installed on.
  :param resolved_targets: Submodules selected for streaming.
  :returns: `(name, module)` pairs, in `named_modules` order.
  """

  selected_ids = {id(module) for _, module in resolved_targets}
  holders: list[tuple[str, nn.Module]] = []
  for name, module in root_module.named_modules():
    if id(module) in selected_ids:
      continue
    if any(True for _ in module.children()):
      continue
    if type(module).forward is not nn.Module.forward:
      continue
    if not _module_has_direct_state(module):
      continue
    holders.append((name, module))
  return holders


def _keep_unstreamable_state_resident(
  root_module: nn.Module,
  *,
  resolved_targets: list[tuple[str, nn.Module]],
  device: torch.device,
) -> None:
  """Pin forward-less state holders on the execution device (auto-discovery mode).

  :param root_module: Module the offload hooks are installed on.
  :param resolved_targets: Submodules selected for streaming.
  :param device: Execution (onload) device.
  """

  for _, module in _iter_unstreamable_state_holders(root_module, resolved_targets=resolved_targets):
    _move_module_state(module, device, non_blocking=False)


def _warn_unselected_unstreamable_state(
  root_module: nn.Module,
  *,
  resolved_targets: list[tuple[str, nn.Module]],
) -> None:
  """Warn about forward-less state holders left out of an explicit `module_names` selection.

  :param root_module: Module the offload hooks are installed on.
  :param resolved_targets: Submodules selected for streaming.
  """

  holders = _iter_unstreamable_state_holders(root_module, resolved_targets=resolved_targets)
  if not holders:
    return
  logger.warning(
    "Layerwise offload: %d state holder(s) have no `forward` (consumed through custom methods) and "
    "were not part of the explicit selection, so they stay where they are: %s. Add them to "
    "`module_names` if their forward runs on the onload device.",
    len(holders),
    [name for name, _ in holders],
  )


def _resolve_target_modules(
  root_module: nn.Module,
  *,
  module_names: Iterable[str] | None,
  module_filter: Callable[..., bool] | None,
) -> list[tuple[str, nn.Module]]:
  """Resolve the list of submodules that will participate in layerwise offload.

  When ``module_names`` is provided, each name is looked up via ``nn.Module.get_submodule`` (with
  ``""`` denoting the root). Otherwise every submodule from ``named_modules`` is filtered with
  ``module_filter`` (defaulting to :func:`_default_module_filter`). Duplicate modules are removed.

  :param root_module: Root module from which submodules are discovered.
  :param module_names: Optional explicit submodule names. Mutually exclusive with discovery.
  :param module_filter: Optional predicate ``(name, module) -> bool`` for discovery mode.
  :returns: Ordered list of ``(name, submodule)`` pairs in original ``named_modules`` order.
  """
  resolved: list[tuple[str, nn.Module]] = []
  seen_module_ids: set[int] = set()

  if module_names is not None:
    for module_name in module_names:
      submodule = root_module if module_name == "" else root_module.get_submodule(module_name)
      if id(submodule) in seen_module_ids:
        continue
      seen_module_ids.add(id(submodule))
      resolved.append((module_name, submodule))
    return resolved

  effective_filter = module_filter or _default_module_filter
  for module_name, submodule in root_module.named_modules():
    if id(submodule) in seen_module_ids:
      continue
    if not _call_module_filter(effective_filter, name=module_name, module=submodule):
      continue
    seen_module_ids.add(id(submodule))
    resolved.append((module_name, submodule))

  return resolved


def _targets_cover_all_parameterized_leaf_modules(
  root_module: nn.Module,
  *,
  resolved_targets: list[tuple[str, nn.Module]],
) -> bool:
  """Return ``True`` iff ``resolved_targets`` matches the default leaf-module discovery set.

  This precondition gates the ``keep_activations_onload_device`` fast path, which keeps
  intermediate activations on the onload device across the whole root forward.
  """
  expected_targets = _resolve_target_modules(
    root_module,
    module_names=None,
    module_filter=None,
  )
  return {id(module)
          for _name, module in resolved_targets
          } == {id(module)
                for _name, module in expected_targets}


def _iter_direct_state_entries(module: nn.Module):
  """Yield ``(kind, name, tensor, requires_grad)`` for each direct parameter and buffer."""
  for name, parameter in module.named_parameters(recurse=False):
    yield "parameter", name, parameter, parameter.requires_grad
  for name, buffer in module.named_buffers(recurse=False):
    yield "buffer", name, buffer, False


def _get_direct_state_tensor(module: nn.Module, *, kind: str, name: str) -> torch.Tensor:
  """Return the live tensor for a direct parameter (``kind="parameter"``) or buffer."""
  if kind == "parameter":
    parameter = module._parameters.get(name)
    if parameter is None:
      raise KeyError(f"Missing parameter {name!r} on module {module.__class__.__name__}.")
    return parameter.data
  tensor = module._buffers.get(name)
  if tensor is None:
    raise KeyError(f"Missing buffer {name!r} on module {module.__class__.__name__}.")
  return tensor


def _assign_direct_state_tensor(
  module: nn.Module,
  *,
  kind: str,
  name: str,
  tensor: torch.Tensor,
  requires_grad: bool,
) -> None:
  """Replace ``module``'s direct parameter or buffer with ``tensor`` (preserving
  ``requires_grad``)."""
  if kind == "parameter":
    parameter = module._parameters.get(name)
    if parameter is None:
      raise KeyError(f"Missing parameter {name!r} on module {module.__class__.__name__}.")
    parameter.data = tensor
    if parameter.requires_grad != requires_grad:
      parameter.requires_grad_(requires_grad)
    return
  if name not in module._buffers:
    raise KeyError(f"Missing buffer {name!r} on module {module.__class__.__name__}.")
  module._buffers[name] = tensor


def _infer_module_state_device(module: nn.Module) -> torch.device:
  """Return the device of the first direct parameter/buffer, or CPU when ``module`` has none."""
  for _kind, _name, tensor, _requires_grad in _iter_direct_state_entries(module):
    return tensor.device
  return torch.device("cpu")


def _move_unmanaged_direct_state(
  root_module: nn.Module,
  *,
  targets: list,
  device: torch.device,
) -> None:
  """Move the **orphan** parameter and buffer state of a fully streamed root onto ``device``.

  Discovery selects children-free modules, so a tensor that hangs directly on a *non-leaf* module
  belongs to no target — the `register_tokens` of MiniMax-H3's ViT-style VAE decoder, for instance,
  sits on a module that owns a whole block stack. Once layerwise offload is installed the caller
  skips `module.to(device)`, so without this move such a tensor stays on the offload device and the
  first forward that reads it fails with a device mismatch.

  Only non-leaf modules are considered. A leaf module that was **not** selected (the narrow
  `module_names=[...]` case the offload guide documents) is the caller's explicit choice to keep
  offloaded, so its weights must stay where they are.

  :param root_module: Module the offload handle is being installed on.
  :param targets: Resolved targets, whose own state is managed by the handle.
  :param device: Device the unmanaged state has to live on.
  """
  # A target may be a subtree (an explicit filter selecting whole transformer layers), in which case
  # every module below it is already managed by the handle and must not be pinned here.
  target_ids: set[int] = set()
  for target in targets:
    for managed_module in target.module.modules():
      target_ids.add(id(managed_module))
  for module in root_module.modules():
    if id(module) in target_ids:
      continue
    if next(module.children(), None) is None:
      continue
    for kind, name, _tensor, requires_grad in _iter_direct_state_entries(module):
      # Read `parameter.data` rather than the `Parameter` wrapper, the same way the mirror path
      # does, so a quantized wrapper subclass is left alone.
      tensor = _get_direct_state_tensor(module, kind=kind, name=name)
      if type(tensor) is not torch.Tensor or tensor.device == device:
        continue
      if tensor.device.type == "meta":
        continue
      _assign_direct_state_tensor(
        module,
        kind=kind,
        name=name,
        tensor=tensor.to(device),
        requires_grad=requires_grad,
      )


def _supports_tensor_state_mirror(module: nn.Module) -> bool:
  """Whether a target can be onload/offloaded by swapping ``parameter.data``.

  The pinned CPU mirror stages tensors on dedicated copy streams and binds them back with a
  cross-device ``parameter.data = ...`` assignment. That only works for plain tensors: wrapper
  subclasses keep device bookkeeping of their own (torchao ``Float8Tensor`` does not even implement
  ``aten.empty_like`` during packing, and reading ``.data`` after a cross-device bind raises
  ``Attempted to set the storage of a tensor on device cuda:0 to a storage on different device
  cpu``). Those targets fall back to a whole-module ``module.to(device)`` move instead.

  A target that owns submodules is streamed as a whole subtree (`module.to(device)`); the mirror only
  covers *direct* state, so a subtree target would leave its children's weights on the offload
  device.

  :param module: Candidate offload target.
  :returns: Whether the pinned tensor-state mirror can be used for this target.
  """
  if next(module.children(), None) is not None:
    return False
  for kind, name, _tensor, _requires_grad in _iter_direct_state_entries(module):
    if type(_get_direct_state_tensor(module, kind=kind, name=name)) is not torch.Tensor:
      return False
  return True


def _state_is_immutable(module: nn.Module, kind: str, name: str) -> bool:
  """Return whether a direct module buffer is declared inference-immutable by its class."""
  if kind != "buffer":
    return False
  immutable = getattr(module, "_cache_dit_immutable_state", None)
  return bool(immutable) and name in immutable


@dataclasses.dataclass
class _LayerwiseTensorState:
  """Pinned CPU mirror entry for a single parameter or buffer of a target module.

  :ivar kind: ``"parameter"`` or ``"buffer"``.
  :ivar name: Direct attribute name on the target module.
  :ivar requires_grad: Original ``requires_grad`` flag (only meaningful for parameters).
  :ivar cpu_tensor: CPU storage backing the mirror (pinned when the host allocator allows it).
  :ivar immutable: Whether inference never mutates this buffer, skipping D2H sync-back.
  """
  kind: str
  name: str
  requires_grad: bool
  cpu_tensor: torch.Tensor
  immutable: bool = False


@dataclasses.dataclass
class _LayerwiseTarget:
  """Runtime bookkeeping record for a selected submodule.

  Tracks per-target state used by hooks: original name/index, persistence flag, the stack of
  caller-visible return devices for nested forwards, the pinned CPU mirror tensor states, the
  most recently observed resident device, prefetch event handles, and cached residency byte size.
  """
  name: str
  module: nn.Module
  index: int
  persistent: bool = False
  # True when tie-dedup dropped this target's duplicate shared states (kept
  # states, if any, still move normally); dropped states are owned by another
  # target and must not be moved through this one.
  tie_deduped: bool = False
  return_devices: list[torch.device] = dataclasses.field(default_factory=list)
  tensor_states: list[_LayerwiseTensorState] = dataclasses.field(default_factory=list)
  resident_device: torch.device = dataclasses.field(default_factory=lambda: torch.device("cpu"))
  pending_onload_event: torch.cuda.Event | None = None
  pending_offload_event: torch.cuda.Event | None = None
  pending_onload_stream_index: int | None = None
  pending_offload_stream_index: int | None = None
  prefetch_residency_bytes: int = 0


class _CopyStreamPool:
  """A pool of CUDA copy streams with round-robin + least-loaded selection.

  Internal helper that consolidates the previously duplicated onload/offload bookkeeping
  (``streams`` / ``loads`` / ``rr_cursor``) and their selection / release logic.

  :ivar streams: The underlying CUDA copy streams. Empty pool means async transfers are disabled.
  :ivar loads: Per-stream outstanding-transfer counter, parallel to :attr:`streams`.
  :ivar kind: Human-readable label (``"onload"`` / ``"offload"``) used in error messages only.
  """

  __slots__ = ("streams", "loads", "_rr_cursor", "kind")

  def __init__(self, *, streams: list[torch.cuda.Stream], kind: str) -> None:
    self.streams = streams
    self.loads = [0 for _ in streams]
    self._rr_cursor = 0
    self.kind = kind

  def select(self) -> tuple[int, torch.cuda.Stream]:
    """Pick a stream using round-robin starting from the cursor, breaking ties by lowest load.

    :returns: ``(stream_index, stream)`` for the selected lane (load counter incremented).
    """
    if not self.streams:
      raise RuntimeError(f"Async layerwise {self.kind} requires a CUDA copy stream pool.")
    start = self._rr_cursor
    selected_index = start
    selected_load: int | None = None
    for offset in range(len(self.streams)):
      idx = (start + offset) % len(self.streams)
      load = self.loads[idx]
      if selected_load is None or load < selected_load:
        selected_index = idx
        selected_load = load
        if load == 0:
          break
    self._rr_cursor = (selected_index + 1) % len(self.streams)
    self.loads[selected_index] += 1
    return selected_index, self.streams[selected_index]

  def release(self, stream_index: int | None) -> None:
    """Decrement the outstanding-transfer counter for the lane at ``stream_index``."""
    if stream_index is None:
      return
    if 0 <= stream_index < len(self.loads) and self.loads[stream_index] > 0:
      self.loads[stream_index] -= 1


class LayerwiseOffloadHandleGroup:
  """Aggregate multiple per-root layerwise offload handles.

  This is returned when the public layerwise offload API is applied to a pipeline-like object that
  resolves to multiple root modules. Each underlying handle still owns its own leaf-module hooks;
  the group only provides a single lifecycle object for callers.
  """

  def __init__(
    self,
    *,
    source: Any,
    handles: Iterable["LayerwiseOffloadHandle"],
    root_names: Iterable[str],
  ) -> None:
    """Wrap multiple per-root :class:`LayerwiseOffloadHandle` into a single group object.

    :param source: The original user object (e.g. ``DiffusionPipeline``) the group was built for.
    :param handles: Underlying per-root handles.
    :param root_names: Names matching ``handles`` in order, used to qualify ``module_names``.
    """
    self.source = source
    self.handles = tuple(handles)
    self.root_names = tuple(root_names)

  @property
  def module_names(self) -> list[str]:
    """Aggregate all submodule names across underlying handles, prefixed by their root name."""
    aggregated_names: list[str] = []
    for root_name, handle in zip(self.root_names, self.handles):
      prefix = f"{root_name}." if root_name else ""
      for module_name in handle.module_names:
        if module_name:
          aggregated_names.append(f"{prefix}{module_name}")
        else:
          aggregated_names.append(root_name)
    return aggregated_names

  def __len__(self) -> int:
    """Number of underlying :class:`LayerwiseOffloadHandle` instances."""
    return len(self.handles)

  def __iter__(self):
    """Iterate the underlying :class:`LayerwiseOffloadHandle` instances."""
    return iter(self.handles)

  def remove(self, *, offload: bool = True) -> None:
    """Remove every underlying handle's hooks.

    :param offload: Forwarded to :meth:`LayerwiseOffloadHandle.remove`.
    """
    for handle in self.handles:
      handle.remove(offload=offload)


def _is_diffusion_pipeline_instance(value: Any) -> bool:
  """Return ``True`` when ``value`` is a ``diffusers.DiffusionPipeline`` instance."""
  return DiffusionPipeline is not None and isinstance(value, DiffusionPipeline)


def _is_block_adapter_instance(value: Any) -> bool:
  """Return ``True`` when ``value`` is a cache-dit ``BlockAdapter`` instance."""
  return BlockAdapter is not None and isinstance(value, BlockAdapter)


def _append_public_offload_root(
  roots: list[tuple[str, nn.Module]],
  seen_module_ids: set[int],
  name: str,
  module: Any,
) -> None:
  """Append ``(name, module)`` into ``roots`` when ``module`` is a previously unseen
  ``nn.Module``."""
  if not isinstance(module, nn.Module):
    return
  if id(module) in seen_module_ids:
    return
  seen_module_ids.add(id(module))
  roots.append((name, module))


def _resolve_named_public_offload_root(root_or_adapter: Any, module_name: str) -> nn.Module:
  """Resolve an explicit ``module_names`` entry to an ``nn.Module`` instance.

  Two resolution paths are supported:

  * If the input is an ``nn.Module``, the name is forwarded to ``get_submodule`` directly.
  * Otherwise (``DiffusionPipeline`` / ``BlockAdapter``), the name is split on ``.`` and walked
    via ``getattr`` until an ``nn.Module`` is encountered, after which the remainder is resolved
    with ``get_submodule``.

  :param root_or_adapter: Pipeline-like object or root ``nn.Module``.
  :param module_name: Dotted module path expected to resolve to an ``nn.Module``.
  :returns: The resolved ``nn.Module``.
  """

  if isinstance(root_or_adapter, nn.Module):
    return root_or_adapter if module_name == "" else root_or_adapter.get_submodule(module_name)

  parts = module_name.split(".") if module_name else []
  current: Any = root_or_adapter
  for index, part in enumerate(parts):
    if isinstance(current, nn.Module):
      remainder = ".".join(parts[index:])
      return current if remainder == "" else current.get_submodule(remainder)
    if not hasattr(current, part):
      raise AttributeError(f"{type(current).__name__} has no attribute {part!r}.")
    current = getattr(current, part)

  if not isinstance(current, nn.Module):
    raise TypeError(
      f"Resolved object for module name {module_name!r} is not an nn.Module: {type(current)}.")
  return current


def _collect_public_offload_roots(root_or_adapter: Any) -> list[tuple[str, nn.Module]]:
  """Discover root ``nn.Module`` instances from a pipeline-like object.

  Supports plain ``nn.Module`` (returns itself), ``BlockAdapter`` (uses ``transformer``, possibly
  flattened), ``DiffusionPipeline`` / ``ModularPipeline`` (uses the ``components`` mapping), or any
  object exposing modules through ``__dict__`` attributes. Order is preserved and duplicates are
  de-duplicated by ``id``.

  :param root_or_adapter: User-provided source object.
  :returns: List of ``(name, module)`` pairs in discovery order.
  """
  roots: list[tuple[str, nn.Module]] = []
  seen_module_ids: set[int] = set()

  if isinstance(root_or_adapter, nn.Module):
    return [("", root_or_adapter)]

  if _is_block_adapter_instance(root_or_adapter):
    transformer = getattr(root_or_adapter, "transformer", None)
    if isinstance(transformer, list):
      flattened_transformers = (BlockAdapter.flatten(transformer)
                                if BlockAdapter is not None else transformer)
      for index, module in enumerate(flattened_transformers):
        _append_public_offload_root(roots, seen_module_ids, f"transformer[{index}]", module)
    else:
      _append_public_offload_root(roots, seen_module_ids, "transformer", transformer)
    if roots:
      return roots
    root_or_adapter = getattr(root_or_adapter, "pipe", root_or_adapter)

  if _is_diffusion_pipeline_instance(root_or_adapter) or is_modular_pipeline(root_or_adapter):
    # A modular pipeline owns the same component names (`transformer`, `text_encoder`, `vae`, ...)
    # but is not a `DiffusionPipeline`, so it has to be handled explicitly: resolve the roots from
    # the public `components` mapping (like a diffusion pipeline does) instead of depending on the
    # internal `__dict__` layout.
    components = getattr(root_or_adapter, "components", None)
    if isinstance(components, dict):
      for name, module in components.items():
        _append_public_offload_root(roots, seen_module_ids, str(name), module)
      if roots:
        return roots

  if hasattr(root_or_adapter, "__dict__"):
    for name, module in vars(root_or_adapter).items():
      _append_public_offload_root(roots, seen_module_ids, str(name), module)

  return roots


def _resolve_public_offload_root_specs(
  root_or_adapter: Any,
  *,
  module_names: Iterable[str] | None,
  module_filter: Callable[..., bool] | None,
) -> list[tuple[str, nn.Module, Iterable[str] | None, Callable[..., bool] | None]]:
  """Map the public ``layerwise_offload`` arguments to per-root spec tuples.

  When ``root_or_adapter`` is already an ``nn.Module``, a single spec carries through the user's
  ``module_names`` / ``module_filter``. When it is a pipeline-like object, ``module_names`` (if
  provided) selects roots directly; otherwise modules are auto-discovered and optionally filtered
  with ``module_filter`` at the root level. The per-root submodule discovery defaults are reset
  to ``None`` so each handle uses its own default leaf-module selection.
  """
  if isinstance(root_or_adapter, nn.Module):
    return [("", root_or_adapter, module_names, module_filter)]

  if module_names is not None:
    resolved_roots: list[tuple[str, nn.Module, None, None]] = []
    seen_module_ids: set[int] = set()
    for module_name in module_names:
      resolved_module = _resolve_named_public_offload_root(root_or_adapter, module_name)
      if id(resolved_module) in seen_module_ids:
        continue
      seen_module_ids.add(id(resolved_module))
      resolved_roots.append((module_name, resolved_module, None, None))
    return resolved_roots

  resolved_roots = _collect_public_offload_roots(root_or_adapter)
  if module_filter is None:
    return [(name, module, None, None) for name, module in resolved_roots]
  return [(name, module, None, None) for name, module in resolved_roots
          if _call_module_filter(module_filter, name=name, module=module)]


class LayerwiseOffloadHandle:
  """Registered layerwise offload hooks for a root module.

  The handle owns the forward pre/post hooks that move selected submodules to the onload device
  just in time, preserve the caller-visible tensor device for outputs, and offload the submodule
  state back after execution. When ``async_transfer=True``, the handle owns separate CUDA-like
  onload and offload copy stream pools sized by ``transfer_buckets`` so offload waits on the current
  compute stream do not serialize later onload prefetch behind the same copy lane.

  :param root_module: Root module that owns the registered hooks.
  :param targets: Selected submodules that participate in layerwise offload.
  :param handles: Torch hook handles registered on each target module.
  :param onload_device: Device used during the target module forward.
  :param offload_device: Residency device used after the target module forward.
  :param output_device: Optional fixed output device. When omitted, outputs are returned to the
    first tensor device observed in the input tree for each call.
  :param non_blocking: Whether visible tensor transfers should request non-blocking copies.
  :param async_transfer: Whether module state onload/offload should use dedicated CUDA-like onload
    and offload copy stream pools.
  :param keep_activations_onload_device: Whether the root module forward should keep intermediate
    activations on the onload device and only move the final root output back to the caller-
    visible device. This is the runtime behavior toggle, not a parameter-residency toggle:
    parameters are still offloaded layer-by-layer after each leaf forward. It is enabled only
    when the selected targets cover every parameterized leaf submodule in the root module.
  :param transfer_buckets: Base future-prefetch depth when async transfer is enabled. Runtime
    uses this to size the async copy-stream pools and as the base depth for optional future-
    prefetch target limiting.
  :param prefetch_limit: Whether async transfer should enable the conservative future-
    prefetch target-count limit. When enabled, runtime caps pending/ready future targets to
    ``min(4 * transfer_buckets, 8)``. When disabled, target-count limiting is off and only other
    explicit constraints such as ``max_inflight_prefetch_bytes`` can stop additional future
    prefetch.
  :param max_copy_streams: Maximum size of the async onload/offload copy stream pools. This caps
    copy-lane concurrency without reducing the logical prefetch lookahead depth.
  :param max_inflight_prefetch_bytes: Maximum total CUDA residency budget, in bytes, that async
    future-target prefetch may consume at once across both pending transfers and ready-but-not-
    yet-consumed prefetched targets. When omitted, runtime leaves byte-budget limiting disabled.
  :param persistent_buckets: How many selected targets should stay resident on the onload device
    for the full handle lifetime instead of participating in per-forward onload/offload.
  :param persistent_bins: How many evenly distributed bins should be used when selecting the
    persistent targets. A value of 1 keeps the original prefix behavior, while larger values split
    the persistent budget across multiple uniformly spaced target ranges.

  The created handle is also attached to ``root_module`` so callers can manage the lifecycle via
  ``get_layerwise_offload_handles(root_module)`` or ``remove_layerwise_offload(root_module)``
  without keeping a separate owner object.
  """

  def __init__(
    self,
    *,
    root_module: nn.Module,
    targets: list[_LayerwiseTarget],
    handles: list[Any],
    onload_device: torch.device,
    offload_device: torch.device,
    output_device: torch.device | None,
    non_blocking: bool,
    async_transfer: bool,
    keep_activations_onload_device: bool,
    transfer_buckets: int,
    prefetch_limit: bool,
    max_copy_streams: int | None,
    max_inflight_prefetch_bytes: int | None,
    persistent_buckets: int,
    persistent_bins: int,
  ) -> None:
    """Initialize bookkeeping state.

    See :class:`LayerwiseOffloadHandle` docstring for params.
    """
    self.root_module = root_module
    self.targets = targets
    self.module_names = [target.name for target in targets]
    self._handles = handles
    self.onload_device = onload_device
    self.offload_device = offload_device
    self.output_device = output_device
    self.non_blocking = non_blocking
    self.async_transfer = async_transfer
    self.keep_activations_onload_device = keep_activations_onload_device
    self.transfer_buckets = transfer_buckets
    self.prefetch_limit = prefetch_limit
    self.max_copy_streams = max_copy_streams
    self.max_inflight_prefetch_bytes = max_inflight_prefetch_bytes
    self.persistent_buckets = persistent_buckets
    self.persistent_bins = persistent_bins
    self._init_persistent_metadata(targets)
    self._init_copy_stream_config(
      async_transfer=async_transfer,
      max_copy_streams=max_copy_streams,
      transfer_buckets=transfer_buckets,
      prefetch_limit=prefetch_limit,
      max_inflight_prefetch_bytes=max_inflight_prefetch_bytes,
    )
    self._init_copy_stream_pools(onload_device=onload_device, async_transfer=async_transfer)
    self._init_runtime_bookkeeping()
    _register_layerwise_offload_handle(root_module, self)

  def _init_persistent_metadata(self, targets: list[_LayerwiseTarget]) -> None:
    """Compute derived persistent-target metadata (counts, spans, names) from ``targets``."""
    self.effective_persistent_buckets = sum(1 for target in targets if target.persistent)
    self.persistent_target_spans = _collect_persistent_target_spans(targets)
    self.effective_persistent_bins = len(self.persistent_target_spans)
    self.persistent_module_names = [target.name for target in targets if target.persistent]

  def _init_copy_stream_config(
    self,
    *,
    async_transfer: bool,
    max_copy_streams: int | None,
    transfer_buckets: int,
    prefetch_limit: bool,
    max_inflight_prefetch_bytes: int | None,
  ) -> None:
    """Resolve effective copy-stream / prefetch-budget knobs and emit clamp warnings."""
    resolved_max_copy_streams = (_MAX_EFFECTIVE_ASYNC_TRANSFER_BUCKETS
                                 if max_copy_streams is None else max_copy_streams)
    self.effective_max_copy_streams = (min(resolved_max_copy_streams,
                                           _MAX_EFFECTIVE_ASYNC_TRANSFER_BUCKETS, transfer_buckets)
                                       if async_transfer else transfer_buckets)
    if (async_transfer and max_copy_streams is not None
        and self.effective_max_copy_streams < resolved_max_copy_streams):
      logger.warning(
        "Clamping layerwise async copy streams from %d to %d to avoid excessive copy-lane "
        "concurrency.",
        resolved_max_copy_streams,
        self.effective_max_copy_streams,
      )
    self.effective_transfer_buckets = (min(4 * transfer_buckets, _MAX_FUTURE_PREFETCH_WINDOW)
                                       if async_transfer and prefetch_limit else None)
    self.effective_max_inflight_prefetch_bytes = max_inflight_prefetch_bytes

  def _init_copy_stream_pools(self, *, onload_device: torch.device, async_transfer: bool) -> None:
    """Allocate the onload and offload :class:`_CopyStreamPool` instances."""
    pool_size = self.effective_max_copy_streams if async_transfer else 0
    self._onload_pool = _CopyStreamPool(
      streams=[torch.cuda.Stream(device=onload_device) for _ in range(pool_size)],
      kind="onload",
    )
    self._offload_pool = _CopyStreamPool(
      streams=[torch.cuda.Stream(device=onload_device) for _ in range(pool_size)],
      kind="offload",
    )

  def _init_runtime_bookkeeping(self) -> None:
    """Initialize per-step bookkeeping (pending/ready sets, byte counters, return-device stack)."""
    self._targets_by_index = {target.index: target for target in self.targets}
    self._pending_onload_targets: set[int] = set()
    self._ready_onload_targets: set[int] = set()
    self._pending_offload_targets: set[int] = set()
    self._pending_onload_residency_bytes = 0
    self._ready_onload_residency_bytes = 0
    self._root_return_devices: list[torch.device] = []
    self._removed = False

  def _bind_cpu_state(self, target: _LayerwiseTarget) -> None:
    """Replace target's live tensors with the pinned CPU mirrors and clear ready-prefetch state."""
    for tensor_state in target.tensor_states:
      _assign_direct_state_tensor(
        target.module,
        kind=tensor_state.kind,
        name=tensor_state.name,
        tensor=tensor_state.cpu_tensor,
        requires_grad=tensor_state.requires_grad,
      )
    if target.index in self._ready_onload_targets:
      self._ready_onload_targets.discard(target.index)
      self._ready_onload_residency_bytes = max(
        0,
        self._ready_onload_residency_bytes - target.prefetch_residency_bytes,
      )
    target.resident_device = self.offload_device

  def _tracked_prefetch_target_count(self) -> int:
    """Return the number of targets currently counted against the prefetch target-count budget."""
    return len(self._pending_onload_targets) + len(self._ready_onload_targets)

  def _tracked_prefetch_residency_bytes(self) -> int:
    """Return total bytes currently counted against the prefetch byte budget."""
    return self._pending_onload_residency_bytes + self._ready_onload_residency_bytes

  def _mark_prefetched_target_ready(self, target: _LayerwiseTarget) -> None:
    """Move ``target`` from pending to ready in the prefetch bookkeeping."""
    if target.index in self._ready_onload_targets:
      return
    self._ready_onload_targets.add(target.index)
    self._ready_onload_residency_bytes += target.prefetch_residency_bytes

  def _consume_prefetched_target(self, target: _LayerwiseTarget) -> None:
    """Remove ``target`` from both pending and ready prefetch bookkeeping when it is being used."""
    if target.index in self._pending_onload_targets:
      self._pending_onload_targets.discard(target.index)
      self._pending_onload_residency_bytes = max(
        0,
        self._pending_onload_residency_bytes - target.prefetch_residency_bytes,
      )
    if target.index in self._ready_onload_targets:
      self._ready_onload_targets.discard(target.index)
      self._ready_onload_residency_bytes = max(
        0,
        self._ready_onload_residency_bytes - target.prefetch_residency_bytes,
      )

  @property
  def _onload_copy_streams(self) -> list[torch.cuda.Stream]:
    """Backward-compat alias for ``self._onload_pool.streams`` (read-only)."""
    return self._onload_pool.streams

  @property
  def _offload_copy_streams(self) -> list[torch.cuda.Stream]:
    """Backward-compat alias for ``self._offload_pool.streams`` (read-only)."""
    return self._offload_pool.streams

  def _select_onload_copy_stream(self) -> tuple[int, torch.cuda.Stream]:
    """Pick a stream from the onload pool.

    Public name; tests monkeypatch this method.
    """
    return self._onload_pool.select()

  def _select_offload_copy_stream(self) -> tuple[int, torch.cuda.Stream]:
    """Pick a stream from the offload pool.

    Public name; tests monkeypatch this method.
    """
    return self._offload_pool.select()

  def _release_onload_copy_stream(self, stream_index: int | None) -> None:
    """Release a slot from the onload copy-stream load counter."""
    self._onload_pool.release(stream_index)

  def _release_offload_copy_stream(self, stream_index: int | None) -> None:
    """Release a slot from the offload copy-stream load counter."""
    self._offload_pool.release(stream_index)

  def _clear_pending_onload(self, target: _LayerwiseTarget) -> None:
    """Clear pending-onload bookkeeping for ``target`` and promote it to ready when applicable."""
    target.pending_onload_event = None
    was_tracked_pending = target.index in self._pending_onload_targets
    if was_tracked_pending:
      self._pending_onload_targets.discard(target.index)
      self._pending_onload_residency_bytes = max(
        0,
        self._pending_onload_residency_bytes - target.prefetch_residency_bytes,
      )
      if target.resident_device == self.onload_device and not target.return_devices:
        self._mark_prefetched_target_ready(target)
    self._release_onload_copy_stream(target.pending_onload_stream_index)
    target.pending_onload_stream_index = None

  def _clear_pending_offload(self, target: _LayerwiseTarget) -> None:
    """Clear pending-offload bookkeeping for ``target`` and release its copy-stream slot."""
    target.pending_offload_event = None
    self._pending_offload_targets.discard(target.index)
    self._release_offload_copy_stream(target.pending_offload_stream_index)
    target.pending_offload_stream_index = None

  def _drain_pending_onload(self, target: _LayerwiseTarget) -> None:
    """Block on ``target``'s pending onload event (if any) and clear pending bookkeeping."""
    if target.pending_onload_event is None:
      return
    target.pending_onload_event.synchronize()
    self._clear_pending_onload(target)

  def _drain_pending_offload(self, target: _LayerwiseTarget) -> None:
    """Block on ``target``'s pending offload event (if any) and clear pending bookkeeping."""
    if target.pending_offload_event is None:
      return
    target.pending_offload_event.synchronize()
    self._clear_pending_offload(target)

  def _reap_completed_onload(self, target: _LayerwiseTarget) -> None:
    """Non-blocking variant of :meth:`_drain_pending_onload`: clear only when event has
    completed."""
    if target.pending_onload_event is None:
      return
    if not target.pending_onload_event.query():
      return
    self._clear_pending_onload(target)

  def _reap_completed_offload(self, target: _LayerwiseTarget) -> None:
    """Non-blocking variant of :meth:`_drain_pending_offload`: clear only when event has
    completed."""
    if target.pending_offload_event is None:
      return
    if not target.pending_offload_event.query():
      return
    self._clear_pending_offload(target)

  def _reap_completed_transfers(self) -> None:
    """Reap completed transfers for targets that currently have a pending event."""
    for index in tuple(self._pending_onload_targets):
      target = self._targets_by_index.get(index)
      if target is not None:
        self._reap_completed_onload(target)
    for index in tuple(self._pending_offload_targets):
      target = self._targets_by_index.get(index)
      if target is not None:
        self._reap_completed_offload(target)

  def _drain_target_transfers(self, target: _LayerwiseTarget) -> None:
    """Block until both the pending onload and pending offload of ``target`` are complete."""
    self._drain_pending_onload(target)
    self._drain_pending_offload(target)

  def _tensor_state_requires_sync_back(
    self,
    target: _LayerwiseTarget,
    tensor_state: _LayerwiseTensorState,
  ) -> bool:
    """Decide whether the live GPU tensor for ``tensor_state`` needs a D2H copy on offload."""
    # Cache-DiT only serves inference/eval workloads, so parameter tensors are treated as
    # immutable after forward in eval mode and can keep using the pinned CPU mirror that was
    # prepared ahead of time. Quantized packed weights may declare themselves immutable even
    # though they are registered as buffers; other buffers still sync back because custom
    # inference modules may update them even when training is disabled.
    if tensor_state.immutable:
      return False
    if tensor_state.kind != "parameter":
      return True
    return target.module.training

  def _materialize_onload_sync(self, target: _LayerwiseTarget) -> None:
    """Materialize ``target`` on the onload device, draining pending transfers first."""
    self._drain_target_transfers(target)
    for tensor_state in target.tensor_states:
      onload_tensor = tensor_state.cpu_tensor.to(device=self.onload_device, non_blocking=True)
      _assign_direct_state_tensor(
        target.module,
        kind=tensor_state.kind,
        name=tensor_state.name,
        tensor=onload_tensor,
        requires_grad=tensor_state.requires_grad,
      )
    if (target.tensor_states and torch.device(self.onload_device).type == "cuda"
        and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())):
      torch.cuda.current_stream(device=self.onload_device).synchronize()
    target.resident_device = self.onload_device

  def _materialize_offload_sync(self, target: _LayerwiseTarget) -> None:
    """Synchronously sync target weights back to the pinned CPU mirror and rebind to it."""
    self._drain_target_transfers(target)
    for tensor_state in target.tensor_states:
      current_tensor = _get_direct_state_tensor(
        target.module,
        kind=tensor_state.kind,
        name=tensor_state.name,
      )
      if (current_tensor.device.type != "cpu"
          and self._tensor_state_requires_sync_back(target, tensor_state)):
        tensor_state.cpu_tensor.copy_(current_tensor, non_blocking=False)
    self._bind_cpu_state(target)

  def _target_requires_sync_back(self, target: _LayerwiseTarget) -> bool:
    """Return ``True`` if any of ``target``'s tensor states need a D2H copy on offload."""
    return any(
      self._tensor_state_requires_sync_back(target, tensor_state)
      for tensor_state in target.tensor_states)

  def _schedule_target_onload(self, target: _LayerwiseTarget, *, allow_wait: bool) -> None:
    """Async H2D copy of ``target`` onto an onload copy stream when possible.

    :param target: Target whose pinned CPU mirror should be staged onto the onload device.
    :param allow_wait: If ``True``, drain any pending offload of the same target before issuing
      the onload; if ``False``, skip when there is a conflicting pending offload.
    """
    if not self.async_transfer:
      return
    if not target.tensor_states:
      # Tie-deduped target: its shared states are owned (and kept resident) elsewhere.
      return
    self._reap_completed_transfers()
    if target.pending_onload_event is not None or target.resident_device == self.onload_device:
      return
    if target.pending_offload_event is not None:
      if not allow_wait:
        return
      self._drain_pending_offload(target)

    stream_index, copy_stream = self._select_onload_copy_stream()

    with torch.cuda.stream(copy_stream):
      # Onload prefetch does not wait on the current compute stream. The consumer stream
      # establishes the real readiness dependency in _await_target_onload() via wait_event(),
      # so issuing the H2D copy immediately gives future targets a wider overlap window.
      for tensor_state in target.tensor_states:
        onload_tensor = tensor_state.cpu_tensor.to(device=self.onload_device, non_blocking=True)
        _assign_direct_state_tensor(
          target.module,
          kind=tensor_state.kind,
          name=tensor_state.name,
          tensor=onload_tensor,
          requires_grad=tensor_state.requires_grad,
        )
      event = torch.cuda.Event()
      event.record(copy_stream)

    logger.debug(
      "Layerwise async onload scheduled for %s on onload copy stream[%d].",
      target.name or _ROOT_TARGET_NAME,
      stream_index,
    )
    target.pending_onload_event = event
    target.pending_onload_stream_index = stream_index
    target.resident_device = self.onload_device
    self._pending_onload_targets.add(target.index)
    self._pending_onload_residency_bytes += target.prefetch_residency_bytes

  def _await_target_onload(self, target: _LayerwiseTarget) -> None:
    """Make the current compute stream wait on a pending async onload event for ``target``."""
    self._reap_completed_onload(target)
    if target.pending_onload_event is None:
      return
    event = target.pending_onload_event
    current_stream = torch.cuda.current_stream(device=self.onload_device)
    current_stream.wait_event(event)
    for tensor_state in target.tensor_states:
      onload_tensor = _get_direct_state_tensor(
        target.module,
        kind=tensor_state.kind,
        name=tensor_state.name,
      )
      onload_tensor.record_stream(current_stream)
    self._clear_pending_onload(target)

  def _schedule_target_offload(self, target: _LayerwiseTarget) -> None:
    """Async D2H sync-back of ``target`` on an offload copy stream (no-op for persistent ones).

    When the target requires no sync-back (eval-mode parameters), the GPU storage is kept alive on
    the current stream and module state is rebound directly to the pinned CPU mirror; an event
    records the lifetime fence so the CUDA caching allocator does not reclaim the storage.
    """
    if not self.async_transfer:
      return
    if target.persistent:
      return
    if not target.tensor_states:
      # Tie-deduped target: nothing of its own to sync back or rebind.
      return
    self._reap_completed_transfers()
    if target.pending_offload_event is not None or target.resident_device == self.offload_device:
      return
    if target.pending_onload_event is not None:
      self._await_target_onload(target)

    target_requires_sync_back = self._target_requires_sync_back(target)
    inflight_gpu_tensors = [
      _get_direct_state_tensor(
        target.module,
        kind=tensor_state.kind,
        name=tensor_state.name,
      ) for tensor_state in target.tensor_states
    ]

    if not target_requires_sync_back:
      current_stream = torch.cuda.current_stream(device=self.onload_device)
      for current_tensor in inflight_gpu_tensors:
        # The module state is rebound to the CPU mirror right after this branch, so keep the
        # current GPU storage alive on the execution stream until all queued kernels finish.
        current_tensor.record_stream(current_stream)
      event = torch.cuda.Event()
      event.record(current_stream)
      logger.debug(
        "Layerwise async offload skipped D2H sync-back for %s; tracking lifetime on current "
        "stream.",
        target.name or _ROOT_TARGET_NAME,
      )
      self._bind_cpu_state(target)
      target.pending_offload_event = event
      target.pending_offload_stream_index = None
      self._pending_offload_targets.add(target.index)
      return

    current_stream = torch.cuda.current_stream(device=self.onload_device)
    sync_pairs = []
    async_only_tensors = []
    for tensor_state, current_tensor in zip(target.tensor_states, inflight_gpu_tensors):
      if self._tensor_state_requires_sync_back(target, tensor_state):
        sync_pairs.append((tensor_state, current_tensor))
      else:
        async_only_tensors.append(current_tensor)
    for current_tensor in async_only_tensors:
      current_tensor.record_stream(current_stream)
    stream_index, copy_stream = self._select_offload_copy_stream()

    copy_stream.wait_stream(current_stream)
    with torch.cuda.stream(copy_stream):
      for tensor_state, current_tensor in sync_pairs:
        current_tensor.record_stream(copy_stream)
        tensor_state.cpu_tensor.copy_(current_tensor, non_blocking=True)
      event = torch.cuda.Event()
      event.record(copy_stream)

    logger.debug(
      "Layerwise async offload scheduled for %s on offload copy stream[%d].",
      target.name or _ROOT_TARGET_NAME,
      stream_index,
    )
    self._bind_cpu_state(target)
    target.pending_offload_event = event
    target.pending_offload_stream_index = stream_index
    self._pending_offload_targets.add(target.index)

  def _prefetch_bucket_targets(self, target: _LayerwiseTarget) -> None:
    """Refill the future-target async prefetch window starting after ``target``.

    Walks the target list forward from ``target.index + 1`` and issues async onload H2D for
    eligible non-persistent successors. Eligibility honors both the target-count budget
    (``effective_transfer_buckets`` when ``prefetch_limit`` is on) and the byte budget
    (``effective_max_inflight_prefetch_bytes`` when configured).
    """
    if not self.async_transfer:
      return
    self._reap_completed_transfers()
    available_target_budget = None
    if self.effective_transfer_buckets is not None:
      available_target_budget = (self.effective_transfer_buckets -
                                 self._tracked_prefetch_target_count())
      if available_target_budget <= 0:
        return
    scheduled = 0
    start_index = target.index + 1
    for next_target in self.targets[start_index:]:
      if available_target_budget is not None and scheduled >= available_target_budget:
        break
      if next_target.persistent:
        continue
      if next_target.return_devices:
        continue
      if next_target.pending_onload_event is not None:
        continue
      if next_target.index in self._ready_onload_targets:
        continue
      if next_target.pending_offload_event is not None:
        continue
      if next_target.resident_device == self.onload_device:
        continue
      if (self.effective_max_inflight_prefetch_bytes is not None
          and self._tracked_prefetch_residency_bytes() + next_target.prefetch_residency_bytes
          > self.effective_max_inflight_prefetch_bytes):
        continue
      self._schedule_target_onload(next_target, allow_wait=False)
      if next_target.pending_onload_event is not None:
        scheduled += 1

  # Section: synchronous on/offload helpers shared by hook bodies and lifecycle methods.

  def _ensure_target_on_onload_device(self, target: _LayerwiseTarget) -> None:
    """Synchronously make ``target`` resident on the onload device.

    Uses the pinned CPU mirror when available, falling back to a direct ``module.to(device)`` for
    targets without a tensor-state mirror (e.g. when offload device is not CPU).
    """

    if target.resident_device == self.onload_device:
      return
    if target.tensor_states:
      self._materialize_onload_sync(target)
    elif target.tie_deduped:
      # Shared states are owned (and kept resident) by another target.
      target.resident_device = self.onload_device
    else:
      _move_module_state(target.module, self.onload_device, non_blocking=self.non_blocking)
      target.resident_device = self.onload_device

  def _release_target_to_offload_device(self, target: _LayerwiseTarget) -> None:
    """Synchronously move ``target`` back to the offload device after a forward.

    Uses the pinned CPU mirror when available, falling back to ``module.to(device)`` otherwise.
    """

    if target.tensor_states:
      self._materialize_offload_sync(target)
    elif not target.tie_deduped:
      _move_module_state(target.module, self.offload_device, non_blocking=self.non_blocking)
    target.resident_device = self.offload_device

  def _resolve_target_return_device(
    self,
    target: _LayerwiseTarget,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
  ) -> torch.device:
    """Decide where this target's output tensors should be returned.

    When ``keep_activations_onload_device`` is on, intermediate outputs stay on the onload device.
    Otherwise prefer ``output_device`` if configured, else infer from the first tensor in the
    input tree, else fall back to the offload device.
    """

    if self.keep_activations_onload_device:
      return self.onload_device
    if self.output_device is not None:
      return self.output_device
    return (_find_first_tensor_device(args) or _find_first_tensor_device(kwargs)
            or self.offload_device)

  @torch.compiler.disable
  def _target_pre_forward(
    self,
    target: _LayerwiseTarget,
    module: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
  ) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Pre-forward hook body for a selected target submodule.

    Ensures the target is resident on the onload device (consuming a prefetch slot when async),
    refills the future-target prefetch window, records the return device for the matching
    post-hook, and migrates the input tree onto the onload device.

    :param target: The :class:`_LayerwiseTarget` whose forward is about to run.
    :param module: The ``nn.Module`` PyTorch passes to forward pre-hooks (unused).
    :param args: Positional arguments to the target's forward.
    :param kwargs: Keyword arguments to the target's forward.
    :returns: ``(args, kwargs)`` migrated to the onload device.
    """

    if self.async_transfer:
      if not target.return_devices and not target.tensor_states:
        # Targets without a pinned mirror (torchao quantized weights, or a leaf that only owns
        # submodules) cannot be staged entry by entry: move the module whole instead, otherwise the
        # async path would leave its weights on the offload device and forward would fail.
        self._ensure_target_on_onload_device(target)
        self._prefetch_bucket_targets(target)
      elif not target.return_devices:
        is_prefetched = (target.pending_onload_event is not None
                         or target.index in self._ready_onload_targets)
        if is_prefetched:
          # The current target was already counted inside the future-prefetch window. Consume
          # that slot before refilling lookahead so the widened window keeps counting ready-but-
          # not-yet-used targets until execution actually reaches them.
          self._consume_prefetched_target(target)
          self._prefetch_bucket_targets(target)
          if target.pending_onload_event is not None:
            self._await_target_onload(target)
        else:
          # Materialize the active target on the compute stream so allocator reuse stays local;
          # async copy streams are reserved for future-target prefetch where overlap is possible.
          if target.resident_device != self.onload_device:
            self._materialize_onload_sync(target)
          self._prefetch_bucket_targets(target)
    elif not target.return_devices and target.resident_device != self.onload_device:
      self._ensure_target_on_onload_device(target)

    return_device = self._resolve_target_return_device(target, args, kwargs)
    target.return_devices.append(return_device)
    args = _move_tree_to_device(args, self.onload_device, non_blocking=self.non_blocking)
    kwargs = _move_tree_to_device(kwargs, self.onload_device, non_blocking=self.non_blocking)
    return args, kwargs

  @torch.compiler.disable
  def _target_post_forward(
    self,
    target: _LayerwiseTarget,
    module: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    output: Any,
  ) -> Any:
    """Post-forward hook body for a selected target submodule.

    Restores outputs to the caller-visible device and schedules an offload of the target when its
    final return frame is unwinding (and the target is not persistent).

    :param target: The :class:`_LayerwiseTarget` whose forward just finished.
    :param module: The ``nn.Module`` PyTorch passes to forward hooks (unused).
    :param args: Positional arguments that were passed to the forward (unused).
    :param kwargs: Keyword arguments that were passed to the forward (unused).
    :param output: The forward's return value.
    :returns: ``output`` migrated back to the caller-visible device.
    """

    return_device = (target.return_devices.pop() if target.return_devices else self.offload_device)
    output = _move_tree_to_device(output, return_device, non_blocking=self.non_blocking)
    if not target.return_devices and not target.persistent:
      if self.async_transfer and target.tensor_states:
        self._schedule_target_offload(target)
      else:
        # Mirror-less targets (quantized wrapper tensors / leaves without direct state) have to be
        # moved whole; `_schedule_target_offload` only knows how to sync mirror entries back.
        self._release_target_to_offload_device(target)
    return output

  @torch.compiler.disable
  def _root_pre_forward(
    self,
    module: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
  ) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Pre-forward hook body for the root module when full leaf coverage is detected.

    Records the caller-visible device and migrates the input tree onto the onload device once,
    so per-leaf hooks can keep activations resident on the onload device in between.

    :param module: The root ``nn.Module`` (unused).
    :param args: Positional arguments to the root forward.
    :param kwargs: Keyword arguments to the root forward.
    :returns: ``(args, kwargs)`` migrated to the onload device.
    """

    return_device = self.output_device
    if return_device is None:
      return_device = (_find_first_tensor_device(args) or _find_first_tensor_device(kwargs)
                       or self.offload_device)
    self._root_return_devices.append(return_device)
    args = _move_tree_to_device(args, self.onload_device, non_blocking=self.non_blocking)
    kwargs = _move_tree_to_device(kwargs, self.onload_device, non_blocking=self.non_blocking)
    return args, kwargs

  @torch.compiler.disable
  def _root_post_forward(
    self,
    module: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    output: Any,
  ) -> Any:
    """Post-forward hook body for the root module when full leaf coverage is detected.

    Migrates the final output back to the device captured by :meth:`_root_pre_forward`.

    :param module: The root ``nn.Module`` (unused).
    :param args: Positional arguments that were passed to the forward (unused).
    :param kwargs: Keyword arguments that were passed to the forward (unused).
    :param output: The forward's return value.
    :returns: ``output`` migrated back to the caller-visible device.
    """

    return_device = (self._root_return_devices.pop()
                     if self._root_return_devices else self.offload_device)
    return _move_tree_to_device(output, return_device, non_blocking=self.non_blocking)

  def remove(self, *, offload: bool = True) -> None:
    """Remove all hooks and optionally offload registered targets immediately.

    :param offload: Whether to move registered targets back to the offload device after the hooks
        are removed.
    """

    if self._removed:
      return

    for handle in self._handles:
      handle.remove()
    self._handles.clear()

    if offload:
      for target in self.targets:
        # The pinned mirror only covers *direct* state, so a subtree target has no tensor states to
        # sync back and must be released through the module move instead.
        if target.tensor_states:
          self._materialize_offload_sync(target)
        else:
          if self.async_transfer:
            self._drain_target_transfers(target)
          self._release_target_to_offload_device(target)
        target.return_devices.clear()
    elif self.async_transfer:
      for target in self.targets:
        self._drain_target_transfers(target)

    self._pending_onload_targets.clear()
    self._ready_onload_targets.clear()
    self._pending_offload_targets.clear()
    self._pending_onload_residency_bytes = 0
    self._ready_onload_residency_bytes = 0

    self._removed = True
    _detach_layerwise_offload_handle(self.root_module, self)
    # Dropping the execution-device marker is part of removal: leaving it behind would keep telling
    # a pipeline that this root still runs on the onload device.
    if (not _get_registered_layerwise_offload_handles(self.root_module)
        and isinstance(getattr(self.root_module, "_hf_hook", None), _LayerwiseExecutionDeviceHook)):
      delattr(self.root_module, "_hf_hook")


_pin_fallback_warned = False


def _warn_pin_fallback(module_name: str, tensor_name: str, tensor: torch.Tensor,
                       exc: BaseException) -> None:
  """Report one pageable-memory fallback, then keep the remaining ones at debug level.

  :param module_name: Owning submodule name.
  :param tensor_name: Parameter or buffer name inside ``module_name``.
  :param tensor: Tensor whose host copy could not be pinned.
  :param exc: Error raised by the pinned allocator.
  """
  global _pin_fallback_warned  # pylint: disable=global-statement
  if _pin_fallback_warned:
    logger.debug(
      "Pinned host memory is still unavailable, keeping pageable memory for %s.%s.",
      module_name,
      tensor_name,
    )
    return
  _pin_fallback_warned = True
  logger.warning(
    "Pinned host memory is unavailable for %s.%s (%s, %.1f MiB): %s. Continuing with pageable "
    "memory: layerwise transfers stay correct, but host staging and the prefetch overlap mostly "
    "degrade to synchronous copies. This is usually a transient host/driver condition, rerunning "
    "the job normally clears it.",
    module_name,
    tensor_name,
    tensor.dtype,
    tensor.numel() * tensor.element_size() / 2 ** 20,
    exc,
  )


def _raise_if_host_oom(exc: RuntimeError) -> None:
  """Re-raise when the pinned allocation failed for lack of host memory.

  A refused host registration is recoverable (pageable memory still works), but an exhausted host
  allocator or host RAM is a real capacity problem: swallowing it would turn a clear OOM into a
  mysterious slowdown.

  :param exc: Error raised by the pinned allocator.
  :raises torch.OutOfMemoryError: When ``exc`` reports an out-of-memory condition.
  """
  if isinstance(exc, torch.OutOfMemoryError):
    raise exc


def _pinned_cpu_mirror(tensor: torch.Tensor, *, module_name: str, tensor_name: str) -> torch.Tensor:
  """Return the canonical CPU mirror of ``tensor``, pinned when the allocator allows it.

  Pinning only stages the host copy for overlapped device transfers: the transfer path stays
  correct from pageable memory. Host registration can fail for reasons unrelated to the tensor (a
  transient driver-side ``cudaErrorInvalidValue`` out of the pinned allocator has been observed),
  so a failure degrades to pageable memory instead of aborting the offload setup.

  :param tensor: Parameter or buffer to mirror on the host.
  :param module_name: Owning submodule name, used for the fallback warning.
  :param tensor_name: Parameter or buffer name inside ``module_name``.
  :returns: CPU tensor with the same values, pinned if pinning succeeded.
  """
  if tensor.device.type == "cpu":
    cpu_tensor = tensor.detach()
    try:
      if cpu_tensor.is_pinned():
        return cpu_tensor
      return cpu_tensor.pin_memory()
    except RuntimeError as exc:
      _raise_if_host_oom(exc)
      _warn_pin_fallback(module_name, tensor_name, tensor, exc)
      return cpu_tensor

  try:
    cpu_tensor = torch.empty_like(tensor, device="cpu", pin_memory=True)
  except RuntimeError as exc:
    _raise_if_host_oom(exc)
    _warn_pin_fallback(module_name, tensor_name, tensor, exc)
    cpu_tensor = torch.empty_like(tensor, device="cpu")
  cpu_tensor.copy_(tensor, non_blocking=False)
  return cpu_tensor


def _prepare_async_target(module: nn.Module, *, index: int, name: str) -> _LayerwiseTarget:
  """Create a :class:`_LayerwiseTarget` for ``module`` and build its CPU mirror.

  Each direct parameter and buffer is detached into pinned CPU memory (allocating new pinned
  storage when the original is not already pinned), falling back to pageable memory when the
  host allocator refuses to pin. Module attributes are then rebound to point at those tensors,
  establishing the canonical CPU mirror used by every subsequent transfer.

  :param module: Submodule selected for layerwise offload.
  :param index: Position in the target list (used for prefetch bookkeeping).
  :param name: Submodule name relative to the root module.
  :returns: Initialized :class:`_LayerwiseTarget` with ``tensor_states`` and residency populated.
  :raises ValueError: When ``module`` contains meta tensors.
  """
  if _module_uses_meta_tensors(module):
    raise ValueError(
      "Layerwise offload does not support modules with meta tensors. Remove external meta-based "
      "offload hooks or materialize the module before applying cache_dit.offload.")

  tensor_states: list[_LayerwiseTensorState] = []
  for kind, tensor_name, tensor, requires_grad in _iter_direct_state_entries(module):
    cpu_tensor = _pinned_cpu_mirror(tensor, module_name=name, tensor_name=tensor_name)
    tensor_states.append(
      _LayerwiseTensorState(
        kind=kind,
        name=tensor_name,
        requires_grad=requires_grad,
        cpu_tensor=cpu_tensor,
        immutable=_state_is_immutable(module, kind, tensor_name),
      ))
    if tensor.device.type == "cpu" and cpu_tensor.data_ptr() != tensor.data_ptr():
      _assign_direct_state_tensor(
        module,
        kind=kind,
        name=tensor_name,
        tensor=cpu_tensor,
        requires_grad=requires_grad,
      )

  target = _LayerwiseTarget(
    name=name,
    module=module,
    index=index,
    tensor_states=tensor_states,
    resident_device=_infer_module_state_device(module),
  )
  target.prefetch_residency_bytes = _target_prefetch_residency_bytes(target)
  return target


def _dedupe_shared_target_states(targets: list[_LayerwiseTarget]) -> None:
  """Deduplicate tensor states shared across targets (tied weights).

  Weight tying (e.g. ``lm_head.weight is embed_tokens.weight``) makes two targets
  reference the same live parameter object. Per-target mirrors and per-forward
  onload/offload would then fight over the shared ``.data``: one target's CPU
  rebind poisons the other's GPU residency bookkeeping, and an async prefetch of
  either target can expose a half-copied tensor to the other's forward. Shared
  states are therefore owned by their first target, dropped from later ones, and
  the owners are forced persistent so each shared tensor stays resident on the
  onload device for the whole handle lifetime.

  :param targets: Target list in target-list order (mutated in place).
  """
  owner_by_tensor_id: dict[int, _LayerwiseTarget] = {}
  owners_to_force: set[int] = set()
  shared: list[tuple[str, str, str]] = []
  for target in targets:
    # Identity must come from the stable parameter/buffer objects themselves
    # (never from ``tensor.data`` views, whose ids are recycled temporaries).
    live_states = {
      (kind, name): tensor
      for kind, name, tensor, _requires_grad in _iter_direct_state_entries(target.module)
    }
    seen_here: set[int] = set()
    kept: list[_LayerwiseTensorState] = []
    for state in target.tensor_states:
      live = live_states.get((state.kind, state.name))
      if live is None:
        kept.append(state)
        continue
      tensor_id = id(live)
      if tensor_id in seen_here:
        # Same object listed twice within one target (degenerate module); keep it.
        kept.append(state)
        continue
      seen_here.add(tensor_id)
      owner = owner_by_tensor_id.get(tensor_id)
      if owner is None:
        owner_by_tensor_id[tensor_id] = target
        kept.append(state)
      else:
        owners_to_force.add(owner.index)
        shared.append((owner.name or _ROOT_TARGET_NAME, target.name
                       or _ROOT_TARGET_NAME, state.name))
    if len(kept) != len(target.tensor_states):
      target.tensor_states = kept
      target.tie_deduped = True
      target.prefetch_residency_bytes = _target_prefetch_residency_bytes(target)
  if not shared:
    return
  for target in targets:
    if target.index in owners_to_force:
      target.persistent = True
  logger.warning(
    "Layerwise offload detected %d tensor(s) shared across targets (tied "
    "weights, e.g. %s); \nOwning targets are forced persistent and duplicate "
    "states are excluded from onload/offload.",
    len(shared),
    "; ".join(f"{owner}.{name} also used by {dup}" for owner, dup, name in shared[:3]),
  )


def _get_registered_layerwise_offload_handles(
  root_module: nn.Module, ) -> list[LayerwiseOffloadHandle]:
  """Return the list of layerwise offload handles attached to ``root_module`` (empty if none)."""
  handles = getattr(root_module, _LAYERWISE_OFFLOAD_HANDLES_ATTR, None)
  if handles is None:
    return []
  if isinstance(handles, list):
    return [handle for handle in handles if isinstance(handle, LayerwiseOffloadHandle)]
  if isinstance(handles, LayerwiseOffloadHandle):
    return [handles]
  return []


def _register_layerwise_offload_handle(
  root_module: nn.Module,
  handle: LayerwiseOffloadHandle,
) -> None:
  """Attach ``handle`` to ``root_module`` so callers can manage lifecycle without owning it."""
  handles = _get_registered_layerwise_offload_handles(root_module)
  if any(existing_handle is handle for existing_handle in handles):
    return
  handles.append(handle)
  setattr(root_module, _LAYERWISE_OFFLOAD_HANDLES_ATTR, handles)


def _detach_layerwise_offload_handle(
  root_module: nn.Module,
  handle: LayerwiseOffloadHandle,
) -> None:
  """Remove ``handle`` from ``root_module``'s registry, dropping the attribute when none remain."""
  handles = [
    existing_handle for existing_handle in _get_registered_layerwise_offload_handles(root_module)
    if existing_handle is not handle and not existing_handle._removed
  ]
  if handles:
    setattr(root_module, _LAYERWISE_OFFLOAD_HANDLES_ATTR, handles)
  elif hasattr(root_module, _LAYERWISE_OFFLOAD_HANDLES_ATTR):
    delattr(root_module, _LAYERWISE_OFFLOAD_HANDLES_ATTR)


def get_layerwise_offload_handles(root_module: Any, ) -> tuple[LayerwiseOffloadHandle, ...]:
  """Return cache-dit layerwise offload handles attached to a module or pipeline-like object.

  :param root_module: Root module, DiffusionPipeline, or BlockAdapter that may own layerwise offload
    hooks.
  :returns: Attached layerwise offload handles in registration order.
  """

  resolved_root_specs = _resolve_public_offload_root_specs(
    root_module,
    module_names=None,
    module_filter=None,
  )
  handles: list[LayerwiseOffloadHandle] = []
  seen_handle_ids: set[int] = set()
  for _name, resolved_root_module, _module_names, _module_filter in resolved_root_specs:
    for handle in _get_registered_layerwise_offload_handles(resolved_root_module):
      if id(handle) in seen_handle_ids:
        continue
      seen_handle_ids.add(id(handle))
      handles.append(handle)
  return tuple(handles)


def remove_layerwise_offload(
  root_module: Any,
  *,
  offload: bool = True,
) -> int:
  """Remove all cache-dit layerwise offload hooks attached to a module or pipeline-like object.

  :param root_module: Root module, DiffusionPipeline, or BlockAdapter that owns the layerwise
    offload hooks.
  :param offload: Whether to move registered targets back to the offload device.
  :returns: Number of attached handles that were removed.
  """

  handles = list(get_layerwise_offload_handles(root_module))
  for handle in handles:
    # `remove()` also retires the execution-device marker once the root has no handle left, which
    # is why a root carrying several handles (the AdaLN split) needs nothing extra here.
    handle.remove(offload=offload)
  return len(handles)


def _apply_public_layerwise_offload(
  root_module: Any,
  *,
  module_names: Iterable[str] | None = None,
  module_filter: Callable[..., bool] | None = None,
  onload_device: torch.device | str,
  offload_device: torch.device | str = "cpu",
  output_device: torch.device | str | None = None,
  non_blocking: bool = False,
  eager_offload: bool = True,
  async_transfer: bool = False,
  transfer_buckets: int = 1,
  prefetch_limit: bool = False,
  max_copy_streams: int | None = None,
  max_inflight_prefetch_bytes: int | str | None = None,
  persistent_buckets: int = 0,
  persistent_bins: int = 1,
) -> LayerwiseOffloadHandle | LayerwiseOffloadHandleGroup:
  """Public dispatcher: resolve roots from ``root_module`` and attach a handle to each.

  See :func:`layerwise_offload` for the full parameter semantics. Returns a single
  :class:`LayerwiseOffloadHandle` when only one root is resolved, otherwise a
  :class:`LayerwiseOffloadHandleGroup` aggregating one handle per root.
  """
  resolved_root_specs = _resolve_public_offload_root_specs(
    root_module,
    module_names=module_names,
    module_filter=module_filter,
  )
  if not resolved_root_specs:
    raise ValueError("Layerwise offload did not match any root modules.")

  handles: list[LayerwiseOffloadHandle] = []
  root_names: list[str] = []
  for root_name, resolved_root_module, resolved_module_names, resolved_module_filter in resolved_root_specs:
    handles.append(
      _apply_layerwise_offload(
        resolved_root_module,
        module_names=resolved_module_names,
        module_filter=resolved_module_filter,
        onload_device=onload_device,
        offload_device=offload_device,
        output_device=output_device,
        non_blocking=non_blocking,
        eager_offload=eager_offload,
        async_transfer=async_transfer,
        transfer_buckets=transfer_buckets,
        prefetch_limit=prefetch_limit,
        max_copy_streams=max_copy_streams,
        max_inflight_prefetch_bytes=max_inflight_prefetch_bytes,
        persistent_buckets=persistent_buckets,
        persistent_bins=persistent_bins,
        root_display_name=root_name if root_name else None,
      ))
    _mark_execution_device(resolved_root_module, torch.device(onload_device))
    root_names.append(root_name)

  if len(handles) == 1:
    return handles[0]
  return LayerwiseOffloadHandleGroup(
    source=root_module,
    handles=handles,
    root_names=root_names,
  )


def module_tp_offload_flags(module: nn.Module) -> tuple[bool, bool]:
  """Return ``(tp_overlap, tp_sequence_parallel)`` flags active on ``module``."""
  has_overlap = bool(getattr(module, "_cache_dit_tp_overlap_sessions", None))
  has_sp = bool(getattr(module, _TP_SP_HOOKS_ATTR, None))
  if getattr(module, "_parallelized_component", None) == "text_encoder":
    return has_overlap, has_sp
  parallelism_config = getattr(module, "_parallelism_config", None)
  return (
    has_overlap or bool(getattr(parallelism_config, "tp_overlap", False)),
    has_sp or bool(getattr(parallelism_config, "tp_sequence_parallel", False)),
  )


def _apply_layerwise_offload(
  root_module: nn.Module,
  *,
  module_names: Iterable[str] | None = None,
  module_filter: Callable[..., bool] | None = None,
  onload_device: torch.device | str,
  offload_device: torch.device | str = "cpu",
  output_device: torch.device | str | None = None,
  non_blocking: bool = False,
  eager_offload: bool = True,
  async_transfer: bool = False,
  transfer_buckets: int = 1,
  prefetch_limit: bool = False,
  max_copy_streams: int | None = None,
  max_inflight_prefetch_bytes: int | str | None = None,
  persistent_buckets: int = 0,
  persistent_bins: int = 1,
  root_display_name: str | None = None,
) -> LayerwiseOffloadHandle:
  """Attach layerwise onload/offload hooks to selected submodules.

  :param root_module: Root module that owns the selected submodules.
  :param root_display_name: Optional display name for this offload root, shown in log messages.
  :param module_names: Optional explicit submodule names. When omitted, ``module_filter`` or the
    default leaf-module selection is used.
  :param module_filter: Optional predicate used to select submodules when ``module_names`` is not
    provided.
  :param onload_device: Device used during the selected submodule forward.
  :param offload_device: Residency device after the selected submodule forward.
  :param output_device: Optional fixed output device. When omitted, each submodule returns outputs
    to the first tensor device seen in that call's input tree.
  :param non_blocking: Whether visible tensor transfers should request non-blocking copies.
  :param eager_offload: Whether to move selected submodules to the offload device immediately.
  :param async_transfer: Whether module state onload/offload should use dedicated CUDA-like onload
    and offload copy stream pools. The async path supports CUDA or MUSA onload plus CPU offload
    only.
  :param transfer_buckets: Base future-prefetch depth when ``async_transfer`` is enabled.
    Runtime uses this to size the async copy-stream pools and as the base depth for optional
    future-prefetch target limiting.
  :param prefetch_limit: Whether async transfer should enable the conservative future-
    prefetch target-count limit. When enabled, runtime caps pending/ready future targets to
    ``min(4 * transfer_buckets, 8)``. When disabled, target-count limiting is off and only other
    explicit constraints such as ``max_inflight_prefetch_bytes`` can stop additional future
    prefetch.
  :param max_copy_streams: Maximum number of async onload/offload copy streams. When omitted,
    runtime uses the requested transfer_buckets but still applies a hard safety cap.
  :param max_inflight_prefetch_bytes: Maximum total future-target CUDA residency allowed for
    async prefetch at once across both pending transfers and ready-but-not-yet-consumed
    prefetched targets. Accepts either an integer byte count or a string such as ``512MiB`` or
    ``4GiB``. When omitted, runtime does not apply an implicit byte-budget cap.
  :param persistent_buckets: How many selected targets should stay resident on the onload device
    for the full handle lifetime instead of participating in per-forward onload/offload.
  :param persistent_bins: How many evenly distributed bins should be used when selecting the
    persistent targets. A value of 1 keeps the original prefix behavior, while larger values split
    the persistent budget across multiple uniformly spaced target ranges.
  :returns: A handle that can remove the registered hooks. The same handle is also attached to
    ``root_module`` and can be removed later with ``remove_layerwise_offload(root_module)``.
  """

  tp_overlap, tp_sequence_parallel = module_tp_offload_flags(root_module)
  validate_tp_compatibility(
    tp_overlap=tp_overlap,
    tp_sequence_parallel=tp_sequence_parallel,
    offload_type="layerwise",
  )

  resolved_onload_device = torch.device(onload_device)
  resolved_offload_device = torch.device(offload_device)
  resolved_output_device = None if output_device is None else torch.device(output_device)
  if isinstance(transfer_buckets, bool) or not isinstance(transfer_buckets, int):
    raise TypeError(f"transfer_buckets must be an int, got {type(transfer_buckets)}.")
  if transfer_buckets < 1:
    raise ValueError(f"transfer_buckets must be >= 1, got {transfer_buckets}.")
  if not isinstance(prefetch_limit, bool):
    raise TypeError(f"prefetch_limit must be a bool, got {type(prefetch_limit)}.")
  if max_copy_streams is not None:
    if isinstance(max_copy_streams, bool) or not isinstance(max_copy_streams, int):
      raise TypeError(f"max_copy_streams must be an int or None, got {type(max_copy_streams)}.")
    if max_copy_streams < 1:
      raise ValueError(f"max_copy_streams must be >= 1, got {max_copy_streams}.")
  max_inflight_prefetch_bytes = _normalize_max_inflight_prefetch_bytes_arg(
    max_inflight_prefetch_bytes)
  if isinstance(persistent_buckets, bool) or not isinstance(persistent_buckets, int):
    raise TypeError(f"persistent_buckets must be an int, got {type(persistent_buckets)}.")
  if persistent_buckets < 0:
    raise ValueError(f"persistent_buckets must be >= 0, got {persistent_buckets}.")
  if isinstance(persistent_bins, bool) or not isinstance(persistent_bins, int):
    raise TypeError(f"persistent_bins must be an int, got {type(persistent_bins)}.")
  if persistent_bins < 1:
    raise ValueError(f"persistent_bins must be >= 1, got {persistent_bins}.")
  if async_transfer:
    if not is_cuda_alike_device(resolved_onload_device):
      raise ValueError("async_transfer requires a CUDA or MUSA onload device.")
    if resolved_offload_device.type != "cpu":
      raise ValueError("async_transfer currently supports CPU offload only.")
    if not current_platform.is_cuda_alike() or not current_platform.is_accelerator_available():
      raise RuntimeError("async_transfer requires an available CUDA or MUSA device.")

  resolved_targets = _resolve_target_modules(
    root_module,
    module_names=module_names,
    module_filter=module_filter,
  )
  # Auto-discovery must not leave a forward-less state holder behind on the offload device; with an
  # explicit `module_names` selection the caller owns that choice (see `_move_unmanaged_direct_state`),
  # so only warn there.
  if module_names is None:
    _keep_unstreamable_state_resident(
      root_module,
      resolved_targets=resolved_targets,
      device=resolved_onload_device,
    )
  else:
    _warn_unselected_unstreamable_state(
      root_module,
      resolved_targets=resolved_targets,
    )
  if (not resolved_targets and module_names is None and module_filter is None
      and _module_has_direct_state(root_module)):
    resolved_targets = [("", root_module)]
  if not resolved_targets:
    raise ValueError("Layerwise offload did not match any target submodules.")
  has_full_parameterized_leaf_coverage = _targets_cover_all_parameterized_leaf_modules(
    root_module,
    resolved_targets=resolved_targets,
  )
  persistent_target_spans = _resolve_persistent_target_spans(
    target_count=len(resolved_targets),
    persistent_buckets=persistent_buckets,
    persistent_bins=persistent_bins,
  )
  persistent_target_indices = {
    target_index
    for span_start, span_end in persistent_target_spans
    for target_index in range(span_start, span_end)
  }
  use_cpu_tensor_state_mirror = resolved_offload_device.type == "cpu"

  targets = []
  for index, (name, submodule) in enumerate(resolved_targets):
    is_persistent = index in persistent_target_indices
    if use_cpu_tensor_state_mirror and _supports_tensor_state_mirror(submodule):
      target = _prepare_async_target(submodule, index=index, name=name)
      target.persistent = is_persistent
    else:
      target = _LayerwiseTarget(
        name=name,
        module=submodule,
        index=index,
        persistent=is_persistent,
        resident_device=_infer_module_state_device(submodule),
      )
    targets.append(target)

  # Tied weights (shared parameter objects across targets) break per-target
  # residency bookkeeping; dedupe them before the handle snapshots metadata.
  _dedupe_shared_target_states(targets)
  # Whatever no target owns never comes back from a later `pipe.to()`, because installing
  # layerwise offload makes the caller skip it.
  _move_unmanaged_direct_state(root_module, targets=targets, device=resolved_onload_device)

  handles: list[Any] = []
  handle = LayerwiseOffloadHandle(
    root_module=root_module,
    targets=targets,
    handles=handles,
    onload_device=resolved_onload_device,
    offload_device=resolved_offload_device,
    output_device=resolved_output_device,
    non_blocking=non_blocking,
    async_transfer=async_transfer,
    keep_activations_onload_device=has_full_parameterized_leaf_coverage,
    transfer_buckets=transfer_buckets,
    prefetch_limit=prefetch_limit,
    max_copy_streams=max_copy_streams,
    max_inflight_prefetch_bytes=max_inflight_prefetch_bytes,
    persistent_buckets=persistent_buckets,
    persistent_bins=persistent_bins,
  )

  # Full parameterized-leaf coverage is the precondition; the actual enabled behavior is keeping
  # intermediate activations on the onload device across the whole root forward.
  pre_kwargs: dict[str, Any] = {"with_kwargs": True}
  if _FORWARD_PRE_HOOK_SUPPORTS_PREPEND:
    pre_kwargs["prepend"] = True
  post_kwargs: dict[str, Any] = {"with_kwargs": True}
  if _FORWARD_HOOK_SUPPORTS_ALWAYS_CALL:
    post_kwargs["always_call"] = True
  if _FORWARD_HOOK_SUPPORTS_PREPEND:
    post_kwargs["prepend"] = False

  if has_full_parameterized_leaf_coverage:
    handles.append(root_module.register_forward_pre_hook(handle._root_pre_forward, **pre_kwargs))
    handles.append(root_module.register_forward_hook(handle._root_post_forward, **post_kwargs))

  for target in targets:
    handles.append(
      target.module.register_forward_pre_hook(functools.partial(handle._target_pre_forward, target),
                                              **pre_kwargs))
    handles.append(
      target.module.register_forward_hook(functools.partial(handle._target_post_forward, target),
                                          **post_kwargs))

  # Materialize persistent targets immediately so the first inference already benefits from
  # their CUDA residency instead of paying the first-use onload cost inside the forward path.
  for target in targets:
    if not target.persistent:
      continue
    if async_transfer:
      handle._materialize_onload_sync(target)
    else:
      handle._ensure_target_on_onload_device(target)

  if eager_offload:
    for target in targets:
      if target.persistent:
        continue
      if target.tensor_states:
        handle._materialize_offload_sync(target)
      elif not target.tie_deduped:
        # No pinned mirror (quantized wrapper tensors / leaf without direct state): move it whole,
        # otherwise the eager pass would leave this target resident on the onload device.
        _move_module_state(
          target.module,
          resolved_offload_device,
          non_blocking=non_blocking,
        )
        target.resident_device = resolved_offload_device
      else:
        # Tie-deduped: shared states are owned by a persistent target.
        target.resident_device = resolved_offload_device

  logger.info(
    "Enabled layerwise offload for %d submodules in %s from %s to %s%s%s%s.",
    len(targets),
    root_display_name or root_module.__class__.__name__,
    resolved_offload_device,
    resolved_onload_device,
    " with async transfer" if async_transfer else "",
    (f" with {handle.effective_persistent_buckets} persistent targets"
     if handle.effective_persistent_buckets else ""),
    (f" across {handle.effective_persistent_bins} bins"
     if handle.effective_persistent_bins > 1 else ""),
  )
  return handle


def layerwise_offload(
  root_module: Any,
  *,
  module_names: Iterable[str] | None = None,
  module_filter: Callable[..., bool] | None = None,
  onload_device: torch.device | str = "cuda",
  offload_device: torch.device | str = "cpu",
  output_device: torch.device | str | None = None,
  non_blocking: bool = False,
  eager_offload: bool = True,
  async_transfer: bool = False,
  transfer_buckets: int = 1,
  prefetch_limit: bool = False,
  max_copy_streams: int | None = None,
  max_inflight_prefetch_bytes: int | str | None = None,
  persistent_buckets: int = 0,
  persistent_bins: int = 1,
) -> LayerwiseOffloadHandle | LayerwiseOffloadHandleGroup:
  """Public wrapper for generic submodule-level onload/offload hooks.

  :param root_module: Root module, DiffusionPipeline, or BlockAdapter that owns the selected
    submodules.
  :param module_names: Optional explicit submodule names. For module inputs, these names are
    resolved inside the module as before. For pipeline-like inputs, they are resolved as explicit
    component/module paths and each resolved module becomes an offload root.
  :param module_filter: Optional predicate used to select submodules when ``module_names`` is not
    provided. For pipeline-like inputs, this filter is applied to discovered root components.
  :param onload_device: Device used during the selected submodule forward.
  :param offload_device: Residency device after the selected submodule forward.
  :param output_device: Optional fixed output device for all selected submodules.
  :param non_blocking: Whether visible tensor transfers should request non-blocking copies.
  :param eager_offload: Whether to move selected submodules to the offload device immediately.
  :param async_transfer: Whether module state onload/offload should use dedicated CUDA-like onload
    and offload copy stream pools. The async path supports CUDA or MUSA onload plus CPU offload
    only.
  :param transfer_buckets: How many future targets should be prefetched when ``async_transfer``
    is enabled.
  :param prefetch_limit: Whether to enable the conservative future-prefetch target-count
    limit of ``min(4 * transfer_buckets, 8)``.
  :param max_copy_streams: Maximum number of async onload/offload copy streams.
  :param max_inflight_prefetch_bytes: Maximum total future-target CUDA residency allowed for
    async prefetch at once. Accepts either an integer byte count or a string such as ``512MiB``
    or ``4GiB``.
  :param persistent_buckets: How many selected targets should stay resident on the onload device
    for the full handle lifetime.
  :param persistent_bins: How many evenly distributed bins should be used when selecting the
    persistent targets. A value of 1 keeps the original prefix behavior.
  :returns: A single handle for module inputs or a grouped handle for pipeline-like inputs. The
    underlying per-root handles are also attached to their resolved root modules and can be
    removed later with ``remove_layerwise_offload(root_module)``.
  """

  return _apply_public_layerwise_offload(
    root_module,
    module_names=module_names,
    module_filter=module_filter,
    onload_device=onload_device,
    offload_device=offload_device,
    output_device=output_device,
    non_blocking=non_blocking,
    eager_offload=eager_offload,
    async_transfer=async_transfer,
    transfer_buckets=transfer_buckets,
    prefetch_limit=prefetch_limit,
    max_copy_streams=max_copy_streams,
    max_inflight_prefetch_bytes=max_inflight_prefetch_bytes,
    persistent_buckets=persistent_buckets,
    persistent_bins=persistent_bins,
  )


def layerwise_cpu_offload(
  root_module: Any,
  *,
  module_names: Iterable[str] | None = None,
  module_filter: Callable[..., bool] | None = None,
  onload_device: torch.device | str = "cuda",
  output_device: torch.device | str | None = None,
  non_blocking: bool = False,
  eager_offload: bool = True,
  async_transfer: bool = False,
  transfer_buckets: int = 1,
  prefetch_limit: bool = False,
  max_copy_streams: int | None = None,
  max_inflight_prefetch_bytes: int | str | None = None,
  persistent_buckets: int = 0,
  persistent_bins: int = 1,
) -> LayerwiseOffloadHandle | LayerwiseOffloadHandleGroup:
  """Convenience wrapper for cache-dit layerwise CPU offload.

  :param root_module: Root module, DiffusionPipeline, or BlockAdapter that owns the selected
    submodules.
  :param module_names: Optional explicit submodule names. For pipeline-like inputs, these names
    are resolved as explicit component/module paths and each resolved module becomes an offload
    root.
  :param module_filter: Optional predicate used to select submodules when ``module_names`` is not
    provided. For pipeline-like inputs, this filter is applied to discovered root components.
  :param onload_device: Device used during the selected submodule forward.
  :param output_device: Optional fixed output device for all selected submodules.
  :param non_blocking: Whether visible tensor transfers should request non-blocking copies.
  :param eager_offload: Whether to move selected submodules to CPU immediately.
  :param async_transfer: Whether module state onload/offload should use dedicated CUDA-like onload
    and offload copy stream pools.
  :param transfer_buckets: How many future targets should be prefetched when ``async_transfer``
    is enabled.
  :param prefetch_limit: Whether to enable the conservative future-prefetch target-count
    limit of ``min(4 * transfer_buckets, 8)``.
  :param max_copy_streams: Maximum number of async onload/offload copy streams.
  :param max_inflight_prefetch_bytes: Maximum total future-target CUDA residency allowed for
    async prefetch at once. Accepts either an integer byte count or a string such as ``512MiB``
    or ``4GiB``.
  :param persistent_buckets: How many selected targets should stay resident on the onload device
    for the full handle lifetime.
  :param persistent_bins: How many evenly distributed bins should be used when selecting the
    persistent targets. A value of 1 keeps the original prefix behavior.
  :returns: A single handle for module inputs or a grouped handle for pipeline-like inputs. The
    underlying per-root handles are also attached to their resolved root modules and can be
    removed later with ``remove_layerwise_offload(root_module)``.
  """

  return _apply_public_layerwise_offload(
    root_module,
    module_names=module_names,
    module_filter=module_filter,
    onload_device=onload_device,
    offload_device=torch.device("cpu"),
    output_device=output_device,
    non_blocking=non_blocking,
    eager_offload=eager_offload,
    async_transfer=async_transfer,
    transfer_buckets=transfer_buckets,
    prefetch_limit=prefetch_limit,
    max_copy_streams=max_copy_streams,
    max_inflight_prefetch_bytes=max_inflight_prefetch_bytes,
    persistent_buckets=persistent_buckets,
    persistent_bins=persistent_bins,
  )


__all__ = [
  "LayerwiseOffloadHandle",
  "LayerwiseOffloadHandleGroup",
  "_parse_byte_size_arg",
  "_apply_layerwise_offload",
  "_find_offload_related_hf_hook",
  "get_layerwise_offload_handles",
  "layerwise_offload",
  "layerwise_cpu_offload",
  "remove_layerwise_offload",
]
