"""Report which registered adapters carry an explicit cache v2 contract.

Cache v2 binds streams through `V2Contract`; an adapter that declares none runs on the default
two-stream contract, which is right for the ordinary `hidden_states` / `encoder_hidden_states`
block and silently wrong for anything else. This lists, per registered prefix, which fields the
adapter actually declares, so a default-contract adapter that needs one can be found without
reading 53 files.

No weights are downloaded and no model is built: the fields are read from the adapter factory's
source, which is what the registration itself encodes.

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
    return "v2_normalization" in inspect.getsource(factory)
  except (OSError, TypeError):
    return False


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--json", default=None, help="Write the full report to this path.")
  args = parser.parse_args()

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

  print(f"registered prefixes: {len(rows)}")
  print(f"explicit v2 contract: {len(explicit)}")
  for row in explicit:
    fields = ", ".join(f"{name}={value}" for name, value in sorted(row["declared"].items()))
    recipe = " (+v2_normalization)" if row["has_v2_normalization"] else ""
    print(f"  {row['prefix']:<24} {fields}{recipe}")

  print(f"\ndefault contract only: {len(implicit)}")
  print("  " + ", ".join(row["prefix"] for row in implicit))

  if args.json:
    output_path = Path(args.json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
      json.dump({"explicit": explicit, "default_only": implicit}, handle, indent=2)
    print(f"\nwrote {output_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
