"""Base abstractions for model normalization passes."""

from abc import ABC, abstractmethod
import dataclasses
from typing import Any, Callable, ClassVar, Literal, Sequence

from .contracts import ModelTargetSpec, PassRef


@dataclasses.dataclass(frozen=True)
class PassCapabilities:
  """Execution capabilities and composition constraints of a normalization pass.

  :param modes: NormalizationContext modes supported by the pass.
  :param uses: Usage tags, for example ``{"cache"}``, ``{"cp"}`` or both.
  :param scope: Whether side effects apply to model instances or classes.
  :param topology: Whether the pass preserves block topology or runs before context creation.
  :param reversible: Whether the pass returns undo entries that can roll back its changes.
  :param requires: Passes that must already be applied before this pass.
  :param conflicts: Pass names that cannot be combined with this pass.
  :param state_dict_policy: Whether state_dict keys must remain unchanged.
  """

  modes: frozenset[str]
  uses: frozenset[str] = frozenset({"cache"})
  scope: Literal["instance", "class"] = "instance"
  topology: Literal["preserve", "before_context"] = "preserve"
  reversible: bool = True
  requires: tuple[PassRef, ...] = ()
  conflicts: tuple[str, ...] = ()
  state_dict_policy: Literal["unchanged", "declared_delta"] = "unchanged"


@dataclasses.dataclass
class NormalizationContext:
  """Caller context for one normalization request.

  :param mode: Requested mode (for example ``v2-normalized`` or ``parallel``).
  :param surface_id: Identifier of the normalized model surface.
  :param reason: Human-readable reason for applying normalization.
  :param metadata: Mutable context metadata shared with passes.
  """

  mode: str = "v2-normalized"
  surface_id: str = "stock"
  reason: str = ""
  metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


class NormalizationToken:
  """Undo handle returned by one pass application.

  :param ref: Versioned pass identity that produced this token.
  :param undo_entries: Callables invoked in reverse order on rollback.
  :param class_side_effects: Identifiers of class-level side effects that cannot be undone.
  """

  def __init__(
      self,
      ref: PassRef,
      undo_entries: Sequence[Callable[[], None]] = (),
      class_side_effects: Sequence[str] = (),
  ):
    self.ref = ref
    self.undo_entries = tuple(undo_entries)
    self.class_side_effects = tuple(class_side_effects)

  def undo(self) -> None:
    """Invoke every recorded undo entry in reverse order."""
    for entry in reversed(self.undo_entries):
      entry()


class NormalizationPass(ABC):
  """One model-specific normalization pass."""

  name: ClassVar[str]
  version: ClassVar[int]
  target: ClassVar[ModelTargetSpec]
  capabilities: ClassVar[PassCapabilities]

  @property
  def ref(self) -> PassRef:
    """Return the versioned pass reference."""
    return PassRef(self.name, self.version)

  @property
  def uses(self) -> frozenset[str]:
    """Return the pass usage tags (``cache`` and/or ``cp``)."""
    return self.capabilities.uses

  @abstractmethod
  def preflight(self, model, ctx: NormalizationContext) -> None:
    """Validate that the model is an eligible stock target.

    :param model: Candidate transformer module.
    :param ctx: Normalization invocation context.
    """

  @abstractmethod
  def apply(self, model, ctx: NormalizationContext) -> NormalizationToken:
    """Apply the normalization and return an undo token.

    :param model: Transformer module to normalize in place.
    :param ctx: Normalization invocation context.
    :returns: Undo token for the applied transformation.
    """

  @abstractmethod
  def postflight(self, model, ctx: NormalizationContext, token: NormalizationToken) -> None:
    """Validate the post-pass normalized surface.

    :param model: Normalized transformer module.
    :param ctx: Normalization invocation context.
    :param token: Undo token returned by :meth:`apply`.
    """

  def rollback(self, model, ctx: NormalizationContext, token: NormalizationToken) -> None:
    """Undo one applied pass when possible.

    :param model: Transformer module to restore.
    :param ctx: Normalization invocation context.
    :param token: Undo token returned by :meth:`apply`.
    """
    token.undo()
