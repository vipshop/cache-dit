"""Shared adapter for model-specific cache/cp normalization passes."""

from typing import Any

from ..base import (
  NormalizationContext,
  NormalizationPass,
  NormalizationToken,
  PassCapabilities,
)

# Models whose single legacy pass is shared by cache and CP in v1: when one of these
# subclasses omits ``capabilities``, ``LegacyCacheNormalizer.__init_subclass__`` infers
# ``uses={"cache", "cp"}`` from this set. V2 parallel-only CP passes (for example
# ``motif_video.cp`` / ``wan_animate_2.cp``) live separately with explicit capabilities.
#
# Models with separately registered v1 cache and CP passes (for example ``qwen_image21``, with
# ``QwenImage21CacheNormalizer`` declaring ``uses={"cache"}`` and ``QwenImage21CPNormalizer``
# declaring ``uses={"cp"}``) declare capabilities explicitly and are wired per axis, so they
# must not be listed here.
_MODELS_SHARED_PASSES_FOR_PARALLEL = frozenset({
  "bria_fibo2",
  "motif_video",
  "wan_animate_2",
  "zimage_controlnet",
})


class LegacyCacheNormalizer(NormalizationPass):
  """Pass-semantics base for hand-written model normalization implementations.

  Subclasses implement ``_apply(transformer, *args, **kwargs)`` using the model-specific
  transformation logic. ``legacy_apply`` is the forwarding hook used by the
  ``caching.v1.lowering`` compatibility layer.
  """

  name = "legacy.cache"
  version = 1
  target = None
  capabilities = PassCapabilities(
    modes=frozenset({"v1-lowering"}),
    uses=frozenset({"cache"}),
    topology="before_context",
    reversible=False,
    state_dict_policy="declared_delta",
  )

  def __init_subclass__(cls, **kwargs):
    super().__init_subclass__(**kwargs)
    model_name = cls.__module__.rsplit(".", 1)[-1]
    if "name" not in cls.__dict__:
      cls.name = f"{model_name}.cache"
    if "version" not in cls.__dict__:
      cls.version = 1
    if "capabilities" not in cls.__dict__:
      uses = frozenset({
        "cache", "cp"
      }) if model_name in _MODELS_SHARED_PASSES_FOR_PARALLEL else frozenset({"cache"})
      cls.capabilities = PassCapabilities(
        modes=frozenset({"v1-lowering"}),
        uses=uses,
        topology="before_context",
        reversible=False,
        state_dict_policy="declared_delta",
      )

  def preflight(self, model, ctx: NormalizationContext) -> None:
    """Validate the pass invocation without repeating model-specific checks."""
    return None

  def apply(self, model, ctx: NormalizationContext) -> NormalizationToken:
    """Apply the model-specific normalization transform.

    :param model: Transformer module to normalize in place.
    :param ctx: Normalization invocation context.
    :returns: Token with no rollback entries (legacy lowering is irreversible).
    """
    self._legacy_context = ctx.mode == "v1-lowering"
    model._cache_dit_normalization_pass = self.ref
    self._apply(model, **ctx.metadata)
    return NormalizationToken(self.ref)

  def postflight(self, model, ctx: NormalizationContext, token: NormalizationToken) -> None:
    """Validate the normalized marker and legacy patch marker when applicable.

    :param model: Normalized transformer module.
    :param ctx: Normalization invocation context.
    :param token: Token returned by :meth:`apply`.
    """
    if getattr(model, "_cache_dit_normalization_pass", None) != self.ref:
      raise RuntimeError(f"normalizer {self.ref.name}@{self.ref.version} marker is missing.")
    if getattr(self, "_legacy_context", False) and not getattr(model, "_is_patched", False):
      raise RuntimeError(
        f"normalizer {self.ref.name}@{self.ref.version} did not install its patch.")

  def legacy_apply(self, model, *args: Any, **kwargs: Any):
    """Forward the legacy ``PatchFunctor.apply`` call to model-specific logic.

    :param model: Transformer module to patch in place.
    :param args: Additional positional arguments forwarded to ``_apply``.
    :param kwargs: Additional keyword arguments forwarded to ``_apply``.
    :returns: The patched transformer.
    """
    self._legacy_context = True
    return self._apply(model, *args, **kwargs)

  def _apply(self, model, *args: Any, **kwargs: Any):
    raise NotImplementedError("Subclasses must implement _apply.")
