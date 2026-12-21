"""Orchestration for model normalization passes."""

import dataclasses
from typing import Optional, Sequence, Union

from ..logger import init_logger
from .base import NormalizationContext, NormalizationPass
from .contracts import PassRef
from .guards import (
  NormalizationGuardError,
  block_topology_digest,
  model_target_key,
  resolve_normalized_contract,
  state_dict_key_digest,
  surface_signature_baseline_digest,
  surface_signature_digest,
  validate_stock_surface,
  validate_surface_compatibility,
  validate_target,
)
from .records import NormalizationRecord
from .registry import NormalizationRegistry, get_default_registry

logger = init_logger(__name__)


class ModelNormalizer:
  """Apply registered normalization passes before cache instrumentation."""

  def __init__(self, registry: Optional[NormalizationRegistry] = None):
    self.registry = registry or get_default_registry()

  def normalize(
    self,
    model,
    passes: Sequence[Union[PassRef, NormalizationPass]],
    *,
    surface_id: str = "stock",
    context: Optional[NormalizationContext] = None,
  ) -> NormalizationRecord:
    """Apply normalization passes in order and record the resulting model surface.

    Passes already present in an existing record are skipped. A validation or application failure
    rolls back reversible passes in reverse order.

    :param model: Transformer module to normalize in place.
    :param passes: Registered pass references or explicit pass instances.
    :param surface_id: Identifier of the target normalized surface.
    :param context: Optional prebuilt normalization context.
    :returns: The model's persisted NormalizationRecord.
    :raises NormalizationGuardError: If guards, capabilities or transactional checks fail.
    """
    ctx = context or NormalizationContext(surface_id=surface_id)
    if context is not None and context.surface_id != surface_id:
      raise NormalizationGuardError(
        f"context surface_id '{context.surface_id}' does not match requested surface "
        f"'{surface_id}'.")
    if getattr(model, "_cache_dit_instrumentation", None) is not None:
      raise NormalizationGuardError(
        "cannot normalize a model after cache instrumentation is installed.")
    existing = getattr(model, "_cache_dit_normalization", None)
    target_key = model_target_key(model)
    if existing is not None:
      if tuple(existing.target_key) != target_key:
        raise NormalizationGuardError("existing normalization record belongs to another target.")
      if existing.surface_id != surface_id:
        raise NormalizationGuardError(
          f"model already normalized for surface '{existing.surface_id}', requested '{surface_id}'."
        )

    resolved: list[NormalizationPass] = []
    seen_refs: set[PassRef] = set()
    for item in passes:
      pass_obj = item if isinstance(item, NormalizationPass) else self.registry.resolve(item)
      if pass_obj.ref in seen_refs:
        continue
      seen_refs.add(pass_obj.ref)
      resolved.append(pass_obj)

    applied = set(existing.applied_passes) if existing is not None else set()
    pending = [item for item in resolved if item.ref not in applied]
    if not pending:
      if existing is not None:
        return existing
      validate_stock_surface(model)
      # A normalized surface without passes still gets a record so validation is explicit.
      record = NormalizationRecord(
        target_key=target_key,
        surface_id=surface_id,
        applied_passes=(),
        post_surface_signature_digest=surface_signature_digest(model),
        block_topology_digest=block_topology_digest(model),
        state_dict_key_digest_before=state_dict_key_digest(model),
        state_dict_key_digest_after=state_dict_key_digest(model),
        surface_signature_baseline_digest=surface_signature_baseline_digest(model),
      )
      model._cache_dit_normalization = record
      return record

    if existing is None:
      validate_stock_surface(model)
    state_before = (existing.state_dict_key_digest_before if existing is not None
                    and existing.state_dict_key_digest_before else state_dict_key_digest(model))
    applied_tokens = []
    new_refs: list[PassRef] = []
    try:
      for pass_obj in pending:
        if pass_obj.target is not None:
          validate_target(model, pass_obj.target)
        if pass_obj.capabilities.modes and ctx.mode not in pass_obj.capabilities.modes:
          raise NormalizationGuardError(
            f"pass {pass_obj.ref.name}@{pass_obj.ref.version} does not support mode '{ctx.mode}'.")
        if ctx.mode in ("v2-normalized", "parallel"):
          if pass_obj.capabilities.topology != "preserve":
            raise NormalizationGuardError(
              f"{ctx.mode} pass {pass_obj.ref.name}@{pass_obj.ref.version} must preserve block "
              f"topology, got topology='{pass_obj.capabilities.topology}'.")
          if pass_obj.capabilities.state_dict_policy != "unchanged":
            raise NormalizationGuardError(
              f"{ctx.mode} pass {pass_obj.ref.name}@{pass_obj.ref.version} must keep state_dict "
              f"keys unchanged, got policy='{pass_obj.capabilities.state_dict_policy}'.")
        applied_names = {ref.name for ref in applied} | {ref.name for ref in new_refs}
        for conflict in pass_obj.capabilities.conflicts:
          if conflict in applied_names:
            raise NormalizationGuardError(
              f"pass {pass_obj.ref.name}@{pass_obj.ref.version} conflicts with '{conflict}'.")
        for requirement in pass_obj.capabilities.requires:
          if requirement not in applied and all(applied_pass.ref != requirement
                                                for applied_pass, _ in applied_tokens):
            raise NormalizationGuardError(
              f"pass {pass_obj.ref.name}@{pass_obj.ref.version} requires {requirement.name}@"
              f"{requirement.version}.")
        pass_obj.preflight(model, ctx)
        pass_state_before = state_dict_key_digest(model)
        topology_before = block_topology_digest(model)
        logger.info(f"Applying model normalization pass {pass_obj.ref.name}@{pass_obj.ref.version} "
                    f"on {model.__class__.__name__} for surface '{surface_id}'.")
        token = pass_obj.apply(model, ctx)
        if ctx.mode in ("v2-normalized", "parallel") and getattr(model, "_is_patched", False):
          raise NormalizationGuardError(
            f"{ctx.mode} pass {pass_obj.ref.name}@{pass_obj.ref.version} set `_is_patched`; "
            "only legacy v1 lowering may mark a model patched.")
        applied_tokens.append((pass_obj, token))
        try:
          pass_obj.postflight(model, ctx, token)
        except BaseException as exc:
          applied_tokens.pop()
          if not pass_obj.capabilities.reversible:
            raise NormalizationGuardError(
              f"normalization failed in irreversible pass {pass_obj.ref.name}@"
              f"{pass_obj.ref.version}; the model is partially normalized and must be recreated."
            ) from exc
          pass_obj.rollback(model, ctx, token)
          raise
        if pass_obj.capabilities.state_dict_policy == "unchanged":
          if state_dict_key_digest(model) != pass_state_before:
            raise NormalizationGuardError(
              f"pass {pass_obj.ref.name}@{pass_obj.ref.version} changed state_dict keys.")
        if pass_obj.capabilities.topology == "preserve":
          if block_topology_digest(model) != topology_before:
            raise NormalizationGuardError(
              f"pass {pass_obj.ref.name}@{pass_obj.ref.version} changed block topology.")
        applied.add(pass_obj.ref)
        new_refs.append(pass_obj.ref)
    except BaseException as exc:
      irreversible = False
      for pass_obj, token in reversed(applied_tokens):
        if pass_obj.capabilities.reversible:
          pass_obj.rollback(model, ctx, token)
        else:
          irreversible = True
          logger.error(f"Cannot roll back irreversible normalization pass "
                       f"{pass_obj.ref.name}@{pass_obj.ref.version}; recreate the model.")
      if irreversible:
        raise NormalizationGuardError(
          "normalization failed after an irreversible pass; the model is partially normalized "
          "and must be recreated.") from exc
      raise

    previous_passes = existing.applied_passes if existing is not None else ()
    ordered_passes = previous_passes + tuple(ref for ref in new_refs if ref not in previous_passes)
    previous_patches = existing.class_patches if existing is not None else ()
    record = NormalizationRecord(
      target_key=target_key,
      surface_id=surface_id,
      applied_passes=ordered_passes,
      post_surface_signature_digest=surface_signature_digest(model),
      block_topology_digest=block_topology_digest(model),
      state_dict_key_digest_before=state_before,
      state_dict_key_digest_after=state_dict_key_digest(model),
      class_patches=previous_patches + tuple(patch for _, token in applied_tokens
                                             for patch in token.class_side_effects),
      surface_signature_baseline_digest=surface_signature_baseline_digest(model),
    )
    model._cache_dit_normalization = record
    logger.info(
      f"Model normalization complete for {model.__class__.__name__}: "
      f"surface='{surface_id}', passes={[str(ref.name) + '@' + str(ref.version) for ref in ordered_passes]}."
    )
    return record


def sync_normalization_record(
  model,
  *,
  reason: str,
) -> Optional[NormalizationRecord]:
  """Re-anchor a normalized model's recorded state_dict key digest after a structural transform.

  TP sharding, quantization, SVDQ few-shot materialization and quantized checkpoint loading replace
  submodules or add buffers, which legitimately changes state_dict keys after normalization. This
  seam refreshes ``state_dict_key_digest_after`` so later drift detection stays active while the
  transformed surface validates. The post-normalization and baseline surface signature digests are
  never refreshed here: sanctioned SVDQ fused-MLP top-level block rewrites are attributed through
  the baseline digest, and any other signature change remains fail-closed.

  :param model: Module carrying an optional ``NormalizationRecord``.
  :param reason: Human-readable structural transform reason used for debug logging.
  :returns: The updated record, or None when the module is not normalized.
  """

  record = getattr(model, "_cache_dit_normalization", None)
  if record is None:
    return None
  digest = state_dict_key_digest(model)
  if record.state_dict_key_digest_after == digest:
    return record
  updated = dataclasses.replace(record, state_dict_key_digest_after=digest)
  model._cache_dit_normalization = updated
  logger.debug("Refreshed normalization state_dict digest on %s after %s.",
               model.__class__.__name__, reason)
  return updated


def validate_v2_normalization_recipe(contract, recipe) -> None:
  """Check that a `v2_normalization` recipe matches the contract's normalized surface.

  :param contract: `V2Contract` whose normalized surface the recipe must match.
  :param recipe: `NormalizationRecipe`, or None when no normalization is declared.
  :raises ValueError: When the contract and recipe disagree.
  """

  normalized = resolve_normalized_contract(contract)
  if normalized is not None and recipe is None:
    raise ValueError(
      f"normalized v2 contract '{normalized.surface_id}' requires a v2_normalization recipe.")
  if recipe is None:
    return
  if normalized is None or recipe.surface != normalized:
    raise ValueError("v2_normalization recipe must match v2_contract.normalized_surface exactly; "
                     f"recipe='{recipe.surface.surface_id}', contract="
                     f"'{normalized.surface_id if normalized is not None else 'stock'}'.")
  validate_surface_compatibility(contract)


def apply_v2_normalization_recipe(transformer, contract, recipe):
  """Apply a `v2_normalization` recipe to one transformer after contract checks.

  The contract/recipe checks are shared by cache assembly and by the deferred auto path, which has
  to normalize the transformer before a parallel planner inspects it.

  :param transformer: Transformer module to normalize in place.
  :param contract: `V2Contract` whose normalized surface the recipe must match.
  :param recipe: `NormalizationRecipe`, or None when no normalization is declared.
  :returns: The resulting `NormalizationRecord`, or None when no recipe is present.
  """

  validate_v2_normalization_recipe(contract, recipe)
  if recipe is None:
    return None
  context = NormalizationContext(
    mode="v2-normalized",
    surface_id=recipe.surface.surface_id,
    reason="cache-v2 normalized surface",
    metadata={},
  )
  return ModelNormalizer().normalize(
    transformer,
    recipe.passes,
    surface_id=recipe.surface.surface_id,
    context=context,
  )
