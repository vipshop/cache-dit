"""Report registered adapter v2 contracts and normalized-v2 surfaces.

Cache v2 binds streams through `V2Contract` and, for migrated families, attaches a registered
`NormalizedModelContract` / `NormalizationRecipe` by exact model target. This lists, per registered
prefix, which fields the adapter actually declares, then reports every registered v2 surface (its
stream names, required passes, explicit parallel axes and any remaining forced-compute policy).
Adapters that declare neither surface nor recipe run on the default contract, so a default-contract
adapter that needs one can be found without reading every model file.

No weights are downloaded and no model is built: adapter fields are read from the factory source,
and surface contracts are read from the registered lazy pass classes.

Usage::

  python tools/v2_adapter_audit.py
  python tools/v2_adapter_audit.py --json .tmp/v2_guards/audit.json
"""

import argparse
import ast
import dataclasses
import inspect
import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List

from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.v2.contracts import V2Contract

_DEFAULT = V2Contract()
_FIELD_NAMES = [field.name for field in dataclasses.fields(V2Contract)]


def _declared_fields(factory: Any) -> Dict[str, str]:
  """Field values a factory passes to `V2Contract`, read from its source.

  :param factory: Registered adapter factory.
  :returns: Mapping of field name to the literal written in the source, empty when none.
  """

  try:
    source = textwrap.dedent(inspect.getsource(factory))
  except (OSError, TypeError):
    return {}
  try:
    tree = ast.parse(source)
  except SyntaxError:
    return {}

  declared: Dict[str, str] = {}
  for node in ast.walk(tree):
    if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "V2Contract"):
      continue
    for keyword in node.keywords:
      if keyword.arg in _FIELD_NAMES:
        declared[keyword.arg] = ast.unparse(keyword.value)
    # A contract built from a variable is opaque to this reading; report the fact rather than
    # pretending the adapter declares nothing.
    if not node.keywords and node.args:
      declared["<positional>"] = ast.unparse(node)
  return declared


def _normalization(factory: Any) -> bool:
  """Whether the factory mentions `v2_normalization` at all.

  :param factory: Registered adapter factory.
  :returns: Whether the source references a v2 normalization recipe.
  """

  try:
    source = inspect.getsource(factory)
    return "v2_normalization" in source or "normalized_surface" in source
  except (OSError, TypeError):
    return False


def _registered_v2_surfaces() -> List[Dict[str, Any]]:
  """Describe every v2-normalized surface registered for automatic adapter attachment."""

  from cache_dit.normalization.passes.v2 import _PASS_BY_TARGET

  rows: List[Dict[str, Any]] = []
  for target_key, pass_cls in sorted(_PASS_BY_TARGET.items()):
    pass_obj = pass_cls()
    surface = pass_obj.surface_contract()
    rows.append({
      "surface_id":
      surface.surface_id,
      "target":
      list(target_key),
      "pass":
      f"{pass_obj.ref.name}@{pass_obj.ref.version}",
      "hidden_name":
      surface.hidden_name,
      "encoder_name":
      surface.encoder_name,
      "hidden_output_index":
      surface.hidden_output_index,
      "readonly_names":
      sorted(surface.readonly_names),
      "allow_conditional_skips":
      surface.allow_conditional_skips,
      "force_compute_all":
      surface.force_compute_all,
      "force_compute_inputs":
      sorted(surface.force_compute_inputs),
      "auxiliary_inputs":
      sorted(surface.auxiliary_inputs),
      "geometry_inputs":
      sorted(surface.geometry_inputs),
      "auxiliary_geometry_inputs":
      sorted(surface.auxiliary_geometry_inputs),
      "allowed_kv_modes": (None if surface.allowed_kv_modes is None else sorted(
        (value for value in surface.allowed_kv_modes if value is not None))),
      "force_compute_kv_modes":
      sorted(surface.force_compute_kv_modes),
      "auxiliary_kv_modes":
      sorted(surface.auxiliary_kv_modes),
      "kv_mode_input":
      surface.kv_mode_input,
      "kv_mode_attribute":
      surface.kv_mode_attribute,
      "refresh_on_mode_transition":
      surface.refresh_on_mode_transition,
      "refresh_kv_modes":
      (None if surface.refresh_kv_modes is None else sorted(surface.refresh_kv_modes)),
      "required_passes": [f"{ref.name}@{ref.version}" for ref in surface.required_passes],
      "allowed_parallel_axes":
      sorted(surface.allowed_parallel_axes or ()),
      "required_passes_by_axis":
      [[axis, f"{ref.name}@{ref.version}"] for axis, ref in surface.required_passes_by_axis],
    })
  return rows


def _forcing_labels(item: Dict[str, Any]) -> List[str]:
  """List the force-compute fields set on one surface row.

  :param item: One entry of `v2_surfaces` produced by `_registered_v2_surfaces()`.
  :returns: Human-readable labels for every non-empty force-compute policy field.
  """
  force = []
  if item["force_compute_all"]:
    force.append("force_compute_all")
  if item["force_compute_inputs"]:
    force.append(f"force_compute_inputs={item['force_compute_inputs']}")
  if item["auxiliary_inputs"]:
    force.append(f"auxiliary_inputs={item['auxiliary_inputs']}")
  if item["geometry_inputs"]:
    force.append(f"geometry_inputs={item['geometry_inputs']}")
  if item["auxiliary_geometry_inputs"]:
    force.append(f"auxiliary_geometry_inputs={item['auxiliary_geometry_inputs']}")
  if item["force_compute_kv_modes"]:
    force.append(f"force_compute_kv_modes={item['force_compute_kv_modes']}")
  if item["auxiliary_kv_modes"]:
    force.append(f"auxiliary_kv_modes={item['auxiliary_kv_modes']}")
  return force


def build_report() -> Dict[str, Any]:
  """Build the adapter/surface audit report as a plain JSON-serializable dict.

  :returns: Report dict with keys `explicit`, `default_only`, `v2_surfaces`, `forcing_surfaces`.
  """
  rows: List[Dict[str, Any]] = []
  for prefix, factory in sorted(BlockAdapterRegister._adapters.items()):
    declared = _declared_fields(factory)
    rows.append({
      "prefix":
      prefix,
      "module":
      getattr(factory, "__module__", ""),
      "declared":
      declared,
      "non_default":
      sorted(
        name for name, value in declared.items()
        if name in _FIELD_NAMES and getattr(_DEFAULT, name, None) is not None and value not in (
          "None", "False", "frozenset()", '""')),
      "has_v2_normalization":
      _normalization(factory),
    })

  explicit = [row for row in rows if row["declared"] or row["has_v2_normalization"]]
  implicit = [row for row in rows if not (row["declared"] or row["has_v2_normalization"])]
  surfaces = _registered_v2_surfaces()
  forcing = [item["surface_id"] for item in surfaces if _forcing_labels(item)]
  return {
    "explicit": explicit,
    "default_only": implicit,
    "v2_surfaces": surfaces,
    "forcing_surfaces": forcing,
  }


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--json", default=None, help="Write the full report to this path.")
  args = parser.parse_args()

  report = build_report()
  explicit = report["explicit"]
  implicit = report["default_only"]
  surfaces = report["v2_surfaces"]
  forcing = report["forcing_surfaces"]

  print(f"registered prefixes: {len(explicit) + len(implicit)}")
  print(f"explicit v2 contract: {len(explicit)}")
  for row in explicit:
    fields = ", ".join(f"{name}={value}" for name, value in sorted(row["declared"].items()))
    recipe = " (+v2_normalization)" if row["has_v2_normalization"] else ""
    print(f"  {row['prefix']:<24} {fields}{recipe}")

  print(f"\ndefault contract only: {len(implicit)}")
  print("  " + ", ".join(row["prefix"] for row in implicit))

  print(f"\nv2 normalization surfaces auto-attached by model target: {len(surfaces)}")
  for item in surfaces:
    force = _forcing_labels(item)
    print(f"  {item['surface_id']:<22} {item['pass']:<18} target={item['target'][2]} "
          f"hidden={item['hidden_name']} encoder={item['encoder_name']} "
          f"axes={','.join(item['allowed_parallel_axes']) or '-'} "
          f"force={', '.join(force) or '-'}")
  print(f"\nsurfaces still forcing full compute: {', '.join(sorted(forcing)) or 'none'}")

  if args.json:
    output_path = Path(args.json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
      json.dump(report, handle, indent=2)
    print(f"\nwrote {output_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
