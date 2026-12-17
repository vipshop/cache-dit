"""Shared contracts for model normalization passes."""

import dataclasses
from typing import Optional


@dataclasses.dataclass(frozen=True)
class PassRef:
  """Identify one versioned normalization pass.

  :param name: Stable pass name.
  :param version: Pass implementation version.
  """

  name: str
  version: int


@dataclasses.dataclass(frozen=True)
class ModelTargetSpec:
  """Exact model class target a normalization pass is registered for.

  :param source_package: Top-level source package that owns the target.
  :param module_path: Full module path of the target class.
  :param qualified_class: Qualified class name within the module.
  :param surface_fingerprint: Optional expected ABI fingerprint for upstream drift detection.
  """

  source_package: str
  module_path: str
  qualified_class: str
  surface_fingerprint: Optional[str] = None

  @property
  def key(self) -> tuple[str, str, str]:
    """Return the exact lookup key for the target."""
    return (self.source_package, self.module_path, self.qualified_class)


@dataclasses.dataclass(frozen=True)
class NormalizedModelContract:
  """Declare the model surface consumed by caches and other model transformations.

  :param surface_id: Identifier of the normalized model surface.
  :param required_passes: Passes that must appear in the model's NormalizationRecord.
  :param hidden_name: Name of the evolving denoising input stream.
  :param encoder_name: Name of the second cached stream, or None for hidden-only stacks.
  :param hidden_output_index: Optional stock-output position of the hidden stream.
  :param readonly_names: Additional block inputs whose identity must stay unchanged.
  :param allow_conditional_skips: Whether stable CFG-local skips may cross Fn/Bn.
  :param allowed_kv_modes: Optional KV-mode allow-list.
  :param kv_mode_input: Optional container input that owns the KV mode.
  :param kv_mode_attribute: Mode attribute read from the KV container.
  :param force_compute_all: Whether every pass must compute in full.
  :param force_compute_inputs: Inputs that require an ordinary full-compute pass.
  :param auxiliary_inputs: Inputs that force full compute without advancing cache history.
  :param geometry_inputs: Tensor inputs whose geometry changes require full compute.
  :param auxiliary_geometry_inputs: Geometry inputs whose changes mark an auxiliary pass.
  :param force_compute_kv_modes: KV modes that must compute every block.
  :param auxiliary_kv_modes: Forced KV modes that must not advance cache history.
  :param refresh_on_mode_transition: Refresh residual buffers on a KV mode transition.
  :param refresh_kv_modes: Read KV modes that trigger the transition refresh.
  :param allowed_parallel_axes: Parallel axes allowed for this normalized surface; None allows no
    parallel axes (fail closed), while an explicit empty set documents the same restriction.
  :param required_passes_by_axis: Required pass per active parallel axis. An axis the surface allows
    but does not list here needs no normalization pass of its own.
  """

  surface_id: str = "stock"
  required_passes: tuple[PassRef, ...] = ()
  hidden_name: str = "hidden_states"
  encoder_name: Optional[str] = "encoder_hidden_states"
  hidden_output_index: Optional[int] = None
  readonly_names: frozenset[str] = frozenset()
  allow_conditional_skips: bool = False
  allowed_kv_modes: Optional[frozenset[Optional[str]]] = None
  kv_mode_input: Optional[str] = None
  kv_mode_attribute: str = "mode"
  force_compute_all: bool = False
  force_compute_inputs: frozenset[str] = frozenset()
  auxiliary_inputs: frozenset[str] = frozenset()
  geometry_inputs: frozenset[str] = frozenset()
  auxiliary_geometry_inputs: frozenset[str] = frozenset()
  force_compute_kv_modes: frozenset[str] = frozenset()
  auxiliary_kv_modes: frozenset[str] = frozenset()
  refresh_on_mode_transition: bool = False
  refresh_kv_modes: Optional[frozenset[str]] = None
  allowed_parallel_axes: Optional[frozenset[str]] = None
  required_passes_by_axis: tuple[tuple[str, PassRef], ...] = ()

  def __post_init__(self) -> None:
    axes = [axis for axis, _ in self.required_passes_by_axis]
    if len(axes) != len(set(axes)):
      raise ValueError(f"duplicate parallel axis entries: {self.required_passes_by_axis!r}.")
    allowed = self.allowed_parallel_axes or frozenset()
    outside = [axis for axis in axes if axis not in allowed]
    if outside:
      raise ValueError(f"required_passes_by_axis names axes the surface does not allow: "
                       f"{outside!r} not in {sorted(allowed)!r}.")


@dataclasses.dataclass(frozen=True)
class NormalizationRecipe:
  """Declare the passes and contract for an opt-in normalized v2 surface.

  :param surface: Contract describing the normalized model surface.
  :param passes: Ordered normalization passes to apply before instrumentation.
  """

  surface: NormalizedModelContract = dataclasses.field(default_factory=NormalizedModelContract)
  passes: tuple[PassRef, ...] = ()


QWEN_IMAGE21_CACHE_PASS = PassRef("qwen_image21.cache", 1)
QWEN_IMAGE21_CP_PASS = PassRef("qwen_image21.cp", 1)
MOTIF_VIDEO_CP_PASS = PassRef("motif_video.cp", 1)
WAN_ANIMATE_2_CP_PASS = PassRef("wan_animate_2.cp", 1)
