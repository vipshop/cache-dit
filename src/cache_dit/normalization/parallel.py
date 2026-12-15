"""Minimal bridge used by parallel planners to ensure a normalization pass."""

from typing import Callable, Optional

from .base import NormalizationContext
from .contracts import PassRef
from .guards import NormalizationGuardError
from .pipeline import ModelNormalizer
from .records import NormalizationRecord
from .registry import get_default_registry


def ensure_parallel_normalization(
  model,
  pass_ref: PassRef,
  *,
  legacy_fallback: Optional[Callable[[], None]] = None,
  surface_id: Optional[str] = None,
  context: Optional[NormalizationContext] = None,
) -> Optional[NormalizationRecord]:
  """Ensure a required normalization pass exists for a parallel planner.

  Existing normalized models must already contain the requested pass; mixing a legacy
  PatchFunctor into a normalized model is rejected instead of producing a contradictory surface.
  An unnormalized model requires either ``legacy_fallback`` or an explicit ``surface_id`` so a
  parallel-only pass is not silently recorded on the implicit ``stock`` surface.

  :param model: Transformer whose parallel surface is being prepared.
  :param pass_ref: Normalization pass required by the active parallel axis.
  :param legacy_fallback: Callback used only when the model has no normalization record.
  :param surface_id: Optional expected normalized surface identifier.
  :param context: Optional prebuilt normalization context.
  :returns: The model's normalization record when present, otherwise ``None``.
  :raises NormalizationGuardError: If an already-normalized model is missing the pass.
  """

  record = getattr(model, "_cache_dit_normalization", None)
  if record is not None:
    if surface_id is not None and record.surface_id != surface_id:
      raise NormalizationGuardError(
        f"model normalized for surface '{record.surface_id}', expected parallel surface "
        f"'{surface_id}'.")
    if pass_ref in record.applied_passes:
      return record
    try:
      get_default_registry().get_pass_class(pass_ref)
    except NormalizationGuardError as exc:
      raise NormalizationGuardError(
        f"normalized model surface '{record.surface_id}' is missing required pass "
        f"{pass_ref.name}@{pass_ref.version}; refusing to fall back to a legacy PatchFunctor."
      ) from exc
    ctx = context or NormalizationContext(
      mode="parallel",
      surface_id=record.surface_id,
      reason="parallel normalization pass requested by planner",
    )
    return ModelNormalizer(get_default_registry()).normalize(
      model,
      (pass_ref, ),
      surface_id=record.surface_id,
      context=ctx,
    )
  if legacy_fallback is not None:
    legacy_fallback()
    return getattr(model, "_cache_dit_normalization", None)
  if not surface_id:
    raise NormalizationGuardError(
      "cannot ensure a normalization pass for an unnormalized model without a "
      "`legacy_fallback` or an explicit `surface_id`; normalize the model with "
      "`ModelNormalizer` first.")
  resolved_surface = surface_id
  ctx = context or NormalizationContext(mode="parallel", surface_id=resolved_surface)
  return ModelNormalizer(get_default_registry()).normalize(
    model,
    (pass_ref, ),
    surface_id=resolved_surface,
    context=ctx,
  )
