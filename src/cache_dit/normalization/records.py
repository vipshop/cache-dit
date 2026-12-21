"""Serializable records written by normalization and instrumentation."""

import dataclasses
from typing import Optional

from .contracts import PassRef


@dataclasses.dataclass(frozen=True)
class NormalizationRecord:
  """Provenance of the normalized surface applied to one transformer.

  :param target_key: Exact ``(source_package, module_path, qualified_class)`` target key.
  :param surface_id: Identifier of the normalized model surface.
  :param applied_passes: Versioned passes applied in order.
  :param post_surface_signature_digest: Digest of post-normalization forward signatures.
  :param block_topology_digest: Digest of block stack structure and classes.
  :param state_dict_key_digest_before: state_dict key digest before normalization.
  :param state_dict_key_digest_after: state_dict key digest after normalization, re-anchored
    when a legitimate structural transform such as quantization replaces submodules.
  :param class_patches: Identifiers of class-level side effects recorded by passes.
  :param surface_signature_baseline_digest: Digest of post-normalization forward signatures with
    sanctioned SVDQ fused-MLP top-level block forward patches resolved back to their saved original
    forwards. Recorded at normalization and never refreshed by structural transforms; equals
    ``post_surface_signature_digest`` when normalization runs on an unpatched model.
  """

  target_key: tuple[str, str, str]
  surface_id: str = "stock"
  applied_passes: tuple[PassRef, ...] = ()
  post_surface_signature_digest: str = ""
  block_topology_digest: str = ""
  state_dict_key_digest_before: str = ""
  state_dict_key_digest_after: str = ""
  class_patches: tuple[str, ...] = ()
  surface_signature_baseline_digest: str = ""


@dataclasses.dataclass(frozen=True)
class InstrumentationRecord:
  """Runtime instrumentation marker owned by one cache-v2 installer.

  :param mode: Cache mode that installed instrumentation.
  :param surface_id: Model surface consumed by the installer.
  :param installer_generation: Generation of the one-shot installer.
  """

  mode: str = "v2"
  surface_id: str = "stock"
  installer_generation: Optional[int] = None
