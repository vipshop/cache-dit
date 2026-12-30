"""Provenance and surface-integrity guards for normalized models."""

import functools
import hashlib
import inspect
import json
import types
from typing import Any, Optional, Sequence

import torch

from .contracts import ModelTargetSpec, NormalizedModelContract

_SVDQ_FUSED_MLP_MODULE = "cache_dit.quantization.svdquant.fused_w8a8"
# forward name -> (expected block class name, expected pass name, saved original forward attribute)
_SANCTIONED_SVDQ_FUSED_MLP_FORWARDS = {
  "fused_w8a8_flux_block_forward": (
    "FluxTransformerBlock",
    "fused_gelu_mlp",
    "_svdq_fused_mlp_original_forward",
  ),
  "fused_w8a8_flux_single_block_forward": (
    "FluxSingleTransformerBlock",
    "fused_gelu_proj",
    "_svdq_fused_mlp_original_forward",
  ),
  "fused_w8a8_qwen_block_forward": (
    "QwenImage21TransformerBlock",
    "fused_swiglu_mlp",
    "_svdq_fused_mlp_block_original_forward",
  ),
}


class NormalizationGuardError(ValueError):
  """Raised when a model is not an eligible normalization target."""


class SurfaceFingerprintMismatch(NormalizationGuardError):
  """Raised when an upstream model ABI differs from the registered expectation."""


def _signature_fingerprint(callable_obj: Any) -> list[tuple[str, str]]:
  try:
    signature = inspect.signature(callable_obj)
  except (TypeError, ValueError):
    return []
  return [(name, parameter.kind.name) for name, parameter in signature.parameters.items()]


def _block_classes(model) -> tuple[type, ...]:
  modules = getattr(model, "_modules", {})
  seen = []
  for name in sorted(modules):
    value = modules[name]
    if isinstance(value, torch.nn.ModuleList):
      for block in value:
        if isinstance(block, torch.nn.Module):
          seen.append(type(block))
  return tuple(dict.fromkeys(seen))


def surface_fingerprint(model, extra_block_classes: Sequence[type] = ()) -> str:
  """Compute a deterministic ABI fingerprint for a transformer instance.

  :param model: Transformer instance to fingerprint (a class requires extra_block_classes).
  :param extra_block_classes: Optional explicit block classes instead of discovered stacks.
  :returns: Hex SHA-256 ABI fingerprint.
  """

  cls = model if isinstance(model, type) else type(model)
  block_classes = tuple(extra_block_classes) if extra_block_classes else _block_classes(model)
  payload = {
    "target": [cls.__module__, cls.__qualname__],
    "forward":
    _signature_fingerprint(cls.forward),
    "blocks": [[block.__module__, block.__qualname__,
                _signature_fingerprint(block.forward)] for block in block_classes],
  }
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
  return hashlib.sha256(encoded).hexdigest()


def _effective_forward_owner(module):
  """Return the module owning the effective forward and that callable.

  accelerate offload captures the wrapped forward in ``_old_forward``; compile may expose
  ``_orig_mod``. Markers and saved forwards are read from the same owner to avoid mixing
  attributes across wrapper layers.

  :param module: Module to inspect.
  :returns: Tuple of the owner module and its effective forward callable.
  """

  if getattr(module, "_hf_hook", None) is not None and getattr(module, "_old_forward",
                                                               None) is not None:
    return module, module._old_forward
  origin = getattr(module, "_orig_mod", None)
  if origin is not None and origin is not module:
    return origin, origin.forward
  return module, module.forward


def _effective_forward(module):
  return _effective_forward_owner(module)[1]


def _sanctioned_fused_mlp_original_forward(module) -> Optional[Any]:
  """Resolve a sanctioned SVDQ fused-MLP top-level block patch back to its saved forward.

  Cache v2 wraps an installed top-level forward in a ``functools.partial`` dispatcher whose
  ``__wrapped__`` is the underlying bound forward; unwrap that single dispatcher layer so a
  sanctioned fused patch installed through the v2 installer still resolves.

  :param module: Top-level block module to inspect.
  :returns: The saved bound original forward when every sanctioned marker matches, else None.
  """

  owner, forward = _effective_forward_owner(module)
  if isinstance(forward, functools.partial) and getattr(forward, "__wrapped__", None) is not None:
    forward = forward.__wrapped__
  if not isinstance(forward, types.MethodType) or forward.__self__ is not owner:
    return None
  func = forward.__func__
  if getattr(func, "__module__", None) != _SVDQ_FUSED_MLP_MODULE:
    return None
  spec = _SANCTIONED_SVDQ_FUSED_MLP_FORWARDS.get(getattr(func, "__name__", ""))
  if spec is None:
    return None
  block_class_name, pass_name, original_attr = spec
  if type(owner).__name__ != block_class_name:
    return None
  if getattr(owner, "_svdq_fused_w8a8_patch", False) is not True:
    return None
  if getattr(owner, "_svdq_fused_mlp_pass", None) != pass_name:
    return None
  original = getattr(owner, original_attr, None)
  if not isinstance(original, types.MethodType) or original.__self__ is not owner:
    return None
  return original


def _surface_signature_digest(model, *, resolve_sanctioned_fused_mlp: bool) -> str:
  modules = getattr(model, "_modules", {})
  block_payload = []
  for name in sorted(modules):
    value = modules[name]
    if isinstance(value, torch.nn.ModuleList):
      for block in value:
        if isinstance(block, torch.nn.Module):
          forward = None
          if resolve_sanctioned_fused_mlp:
            forward = _sanctioned_fused_mlp_original_forward(block)
          if forward is None:
            forward = _effective_forward(block)
          block_payload.append([
            type(block).__module__,
            type(block).__qualname__,
            _signature_fingerprint(forward),
          ])
  payload = {
    "target": [type(model).__module__, type(model).__qualname__],
    "forward": _signature_fingerprint(_effective_forward(model)),
    "blocks": block_payload,
  }
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
  return hashlib.sha256(encoded).hexdigest()


def surface_signature_digest(model) -> str:
  """Digest the effective transformer/block signatures after normalization.

  :param model: Transformer module to inspect.
  :returns: Hex SHA-256 signature digest.
  """

  return _surface_signature_digest(model, resolve_sanctioned_fused_mlp=False)


def surface_signature_baseline_digest(model) -> str:
  """Digest transformer/block signatures with sanctioned SVDQ fused-MLP patches resolved.

  Only top-level blocks carrying a complete, class-matching sanctioned SVDQ fused-MLP patch are
  resolved back to their saved original forward; every other effective forward is hashed as-is.

  :param model: Transformer module to inspect.
  :returns: Hex SHA-256 baseline signature digest.
  """

  return _surface_signature_digest(model, resolve_sanctioned_fused_mlp=True)


def block_topology_digest(model) -> str:
  """Digest block stack structure, order and classes (excluding forward signatures).

  :param model: Transformer module to inspect.
  :returns: Hex SHA-256 topology digest.
  """

  modules = getattr(model, "_modules", {})
  payload = []
  for name in sorted(modules):
    value = modules[name]
    if isinstance(value, torch.nn.ModuleList):
      payload.append([
        name,
        [[type(block).__module__, type(block).__qualname__] for block in value
         if isinstance(block, torch.nn.Module)],
      ])
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
  return hashlib.sha256(encoded).hexdigest()


def state_dict_key_digest(model) -> str:
  """Digest the model's state_dict key list.

  :param model: Transformer module to inspect.
  :returns: Hex SHA-256 digest of the ordered keys.
  """
  keys = list(model.state_dict().keys())
  encoded = json.dumps(keys, separators=(",", ":")).encode("utf-8")
  return hashlib.sha256(encoded).hexdigest()


def model_target_key(model) -> tuple[str, str, str]:
  """Return the exact registry key ``(source_package, module_path, qualified_class)``.

  :param model: Transformer instance to identify.
  :returns: Exact model target key.
  """
  cls = type(model)
  return (cls.__module__.split(".", 1)[0], cls.__module__, cls.__qualname__)


def target_from_model(model) -> ModelTargetSpec:
  """Build a ModelTargetSpec from an existing model instance.

  :param model: Transformer instance to describe.
  :returns: Target specification without a pinned fingerprint.
  """
  cls = type(model)
  return ModelTargetSpec(
    source_package=cls.__module__.split(".", 1)[0],
    module_path=cls.__module__,
    qualified_class=cls.__qualname__,
  )


def validate_target(model, target: ModelTargetSpec) -> None:
  """Validate exact model provenance and optional ABI fingerprint.

  :param model: Transformer instance to validate.
  :param target: Registered target specification.
  :raises NormalizationGuardError: If target identity or fingerprint mismatches.
  """
  key = model_target_key(model)
  expected = target.key
  if key != expected:
    raise NormalizationGuardError(f"normalization target mismatch: expected {expected}, got {key}.")
  if target.surface_fingerprint is not None:
    observed = surface_fingerprint(model)
    if observed != target.surface_fingerprint:
      raise SurfaceFingerprintMismatch(
        "normalization target surface fingerprint changed: "
        f"expected {target.surface_fingerprint}, observed {observed}.")


def validate_stock_surface(model) -> None:
  """Reject models already instrumented, legacy-patched or externally forward-wrapped.

  :param model: Transformer instance to validate before normalization.
  :raises NormalizationGuardError: If the model surface is not a fresh stock target.
  """

  if getattr(model, "_cache_dit_instrumentation", None) is not None:
    raise NormalizationGuardError(
      "cannot normalize a model after cache instrumentation is installed.")
  if (getattr(model, "_cache_dit_v2_installer", None) is not None
      or getattr(model, "_is_cached", False)):
    raise NormalizationGuardError(
      "cannot normalize an actively cached or instrumented model; disable cache and use a "
      "fresh model.")
  if getattr(model, "_is_patched", False):
    raise NormalizationGuardError(
      "cannot normalize a model already rewritten by a legacy PatchFunctor; use a fresh model.")
  if "forward" in getattr(model, "__dict__", {}) and callable(model.__dict__["forward"]):
    raise NormalizationGuardError(
      "cannot normalize a transformer with an instance-level forward override; enable cache "
      "before offload/compile or use a fresh model.")


def validate_surface_compatibility(contract) -> None:
  """Reject a normalized surface that silently masks non-default V2Contract surface fields.

  :param contract: V2Contract containing an optional normalized_surface.
  :raises NormalizationGuardError: On conflicting duplicated surface fields.
  """

  surface = resolve_normalized_contract(contract)
  if surface is None:
    return
  defaults = {
    "hidden_name": "hidden_states",
    "encoder_name": "encoder_hidden_states",
    "hidden_output_index": None,
    "readonly_names": frozenset(),
    "allow_conditional_skips": False,
    "allowed_kv_modes": None,
    "kv_mode_input": None,
    "kv_mode_attribute": "mode",
    "force_compute_all": False,
    "force_compute_inputs": frozenset(),
    "auxiliary_inputs": frozenset(),
    "geometry_inputs": frozenset(),
    "auxiliary_geometry_inputs": frozenset(),
    "force_compute_kv_modes": frozenset(),
    "auxiliary_kv_modes": frozenset(),
    "refresh_on_mode_transition": False,
    "refresh_kv_modes": None,
  }
  axes = [axis for axis, _ in surface.required_passes_by_axis]
  if len(axes) != len(set(axes)):
    raise NormalizationGuardError(
      f"duplicate required parallel axis entries: {surface.required_passes_by_axis!r}.")
  for name, default in defaults.items():
    legacy_value = getattr(contract, name, default)
    surface_value = getattr(surface, name)
    if legacy_value != default and surface_value != legacy_value:
      raise NormalizationGuardError(
        f"normalized surface field '{name}'={surface_value!r} conflicts with "
        f"V2Contract.{name}={legacy_value!r}.")


def resolve_normalized_contract(contract):
  """Return the active normalized surface contract, or None for legacy stock surfaces.

  :param contract: V2Contract to inspect.
  :returns: Active NormalizedModelContract or None for stock.
  """

  normalized = getattr(contract, "normalized_surface", None)
  if normalized is not None and normalized.surface_id != "stock":
    return normalized
  return None


def validate_normalization_record(model, contract) -> None:
  """Validate the model's NormalizationRecord against the active contract.

  :param model: Transformer carrying an optional ``_cache_dit_normalization`` record.
  :param contract: V2Contract whose normalized surface is being validated.
  :raises NormalizationGuardError: If the model surface is stale or does not satisfy contract.
  """

  surface: Optional[NormalizedModelContract] = resolve_normalized_contract(contract)
  record = getattr(model, "_cache_dit_normalization", None)
  if surface is None:
    if record is not None and record.surface_id != "stock":
      raise NormalizationGuardError(
        f"model was normalized for surface '{record.surface_id}', but the active contract "
        "does not declare a matching normalized_surface.")
    return
  if record is None:
    raise NormalizationGuardError(
      f"contract requires normalized surface '{surface.surface_id}', but model has no "
      "NormalizationRecord.")
  if record.surface_id != surface.surface_id:
    raise NormalizationGuardError(
      f"surface mismatch: contract expects '{surface.surface_id}', record is '{record.surface_id}'."
    )
  if tuple(record.target_key) != model_target_key(model):
    raise NormalizationGuardError(
      f"normalization record target {record.target_key} does not match model {model_target_key(model)}."
    )
  applied = set(record.applied_passes)
  for ref in surface.required_passes:
    if ref not in applied:
      raise NormalizationGuardError(
        f"required normalization pass {ref.name}@{ref.version} is missing from model record.")
  if record.block_topology_digest and record.block_topology_digest != block_topology_digest(model):
    raise NormalizationGuardError("block topology changed after model normalization.")
  if (record.state_dict_key_digest_after
      and record.state_dict_key_digest_after != state_dict_key_digest(model)):
    raise NormalizationGuardError("state_dict keys changed after model normalization.")
  if record.post_surface_signature_digest:
    observed = surface_signature_digest(model)
    if observed != record.post_surface_signature_digest:
      if (not record.surface_signature_baseline_digest
          or surface_signature_baseline_digest(model) != record.surface_signature_baseline_digest):
        raise NormalizationGuardError(
          "model surface changed after normalization; recreate the model.")
  return None
