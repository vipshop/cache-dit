"""Explicit registry for model normalization passes."""

from typing import Dict, Optional, Tuple, Type

from .base import NormalizationPass
from .contracts import ModelTargetSpec, PassRef
from .guards import NormalizationGuardError


class NormalizationRegistry:
  """Map exact model targets and pass refs to normalization pass classes."""

  def __init__(self):
    self._by_target: Dict[Tuple[str, str, str], list[Tuple[ModelTargetSpec,
                                                           Type[NormalizationPass]]]] = {}
    self._by_ref: Dict[PassRef, Type[NormalizationPass]] = {}

  def register(self, pass_cls: Type[NormalizationPass]) -> Type[NormalizationPass]:
    """Register a pass class under its exact target and versioned reference.

    Multiple distinct passes may target the same model class (for example cache and CP passes), but
    a versioned pass reference may only be registered once.

    :param pass_cls: NormalizationPass subclass to register.
    :returns: The registered pass class.
    :raises ValueError: If the pass reference is already registered.
    """
    target = pass_cls.target
    if target is None:
      raise ValueError(f"normalization pass {pass_cls.name}@{pass_cls.version} has no "
                       "ModelTargetSpec and cannot be registered.")
    key = target.key
    ref = PassRef(pass_cls.name, pass_cls.version)
    if ref in self._by_ref:
      existing = self._by_ref[ref]
      raise ValueError(f"normalization pass {ref.name}@{ref.version} already registered to "
                       f"{existing.__module__}.{existing.__qualname__}.")
    self._by_target.setdefault(key, []).append((target, pass_cls))
    self._by_ref[ref] = pass_cls
    return pass_cls

  def register_pass(self, pass_cls: Type[NormalizationPass]) -> Type[NormalizationPass]:
    """Alias for :meth:`register`."""
    return self.register(pass_cls)

  def resolve(self, ref: PassRef) -> NormalizationPass:
    """Instantiate the pass registered for ``ref``.

    :param ref: Versioned pass reference to resolve.
    :returns: A new NormalizationPass instance.
    :raises NormalizationGuardError: If no pass is registered.
    """
    pass_cls = self._by_ref.get(ref)
    if pass_cls is None:
      raise NormalizationGuardError(
        f"normalization pass {ref.name}@{ref.version} is not registered.")
    return pass_cls()

  def get_pass_class(self, ref: PassRef) -> Type[NormalizationPass]:
    """Return the pass class registered for ``ref``.

    :param ref: Versioned pass reference to look up.
    :returns: Registered NormalizationPass subclass.
    :raises NormalizationGuardError: If no class is registered.
    """
    pass_cls = self._by_ref.get(ref)
    if pass_cls is None:
      raise NormalizationGuardError(
        f"normalization pass {ref.name}@{ref.version} is not registered.")
    return pass_cls

  def lookup_target(self, key: Tuple[str, str, str]) -> Optional[Type[NormalizationPass]]:
    """Return the first pass class registered for a target key.

    :param key: Exact ``(source_package, module_path, qualified_class)`` key.
    :returns: Registered pass class or None.
    """
    entries = self._by_target.get(key)
    return entries[0][1] if entries else None

  def passes_for_model(self, model) -> tuple[NormalizationPass, ...]:
    """Instantiate every pass registered for a model's exact target.

    :param model: Model instance to query.
    :returns: Tuple of new pass instances.
    """
    from .guards import model_target_key

    entries = self._by_target.get(model_target_key(model), ())
    return tuple(pass_cls() for _, pass_cls in entries)

  def __contains__(self, ref: PassRef) -> bool:
    """Return whether a versioned pass reference is registered."""
    return ref in self._by_ref

  def clear(self) -> None:
    """Clear every registered target and pass reference."""
    self._by_target.clear()
    self._by_ref.clear()


_DEFAULT_REGISTRY = NormalizationRegistry()


def get_default_registry() -> NormalizationRegistry:
  """Return the process-wide normalization pass registry."""
  return _DEFAULT_REGISTRY


def register_normalization_pass(pass_cls: Type[NormalizationPass]) -> Type[NormalizationPass]:
  """Register a pass class in the process-wide registry.

  :param pass_cls: NormalizationPass subclass to register.
  :returns: The registered pass class.
  """
  return _DEFAULT_REGISTRY.register(pass_cls)
