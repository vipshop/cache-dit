#!/usr/bin/env python
"""Compare `BlockAdapterRegister` between two revisions and match downstream class names.

Why this exists: dispatch is by **class-name prefix**, and downstreams keep upstream class names on
vendored copies. A new registration can therefore (a) silently start accepting a model that used to be
rejected, and (b) hand it an adapter written for cache-dit's own pipeline.

  python diff_registry.py --repo <cache-dit> --base v1.5.1 [--target HEAD]
  python diff_registry.py --repo <cache-dit> --target HEAD --classes <downstream>/models

Exit code: 0 always unless the revision cannot be read (the report itself is informational).
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

LEGACY_ADAPTERS = "src/cache_dit/caching/block_adapters/adapters.py"
MODEL_ADAPTERS_DIR = "src/cache_dit/caching/block_adapters/model_adapters"
REGISTERS = "src/cache_dit/caching/block_adapters/block_registers.py"
TOP_LEVEL = re.compile(r"(Transformer3DModel|Transformer2DModel|DiTModel|DiT|Pipeline)$")


def read(repo: Path, revision: str, path: str) -> str:
  return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"], text=True)


def read_opt(repo: Path, revision: str, path: str):
  """`read` that returns `None` when the path does not exist at the revision (stderr suppressed:

  a missing legacy path on a split-layout revision is normal).
  """
  proc = subprocess.run(["git", "-C", str(repo), "show", f"{revision}:{path}"],
                        capture_output=True,
                        text=True,
                        check=False)
  if proc.returncode != 0:
    return None
  return proc.stdout


def adapter_registrations(repo: Path, revision: str):
  """Name -> owned flag for a revision under either layout: the legacy single `adapters.py`, the
  split `model_adapters/*.py` modules, or both during a transition."""
  # Fail loud on an unreadable revision (typo'd name, missing object): an empty registry here
  # would masquerade as "everything added/removed".
  subprocess.run(
    ["git", "-C", str(repo), "rev-parse", "--verify", f"{revision}^{{commit}}"],
    check=True,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL)
  found = {}
  sources = []
  legacy = read_opt(repo, revision, LEGACY_ADAPTERS)
  if legacy is not None:
    sources.append(legacy)
  listing = subprocess.run(
    ["git", "-C",
     str(repo), "ls-tree", "-r", "--name-only", revision, MODEL_ADAPTERS_DIR],
    capture_output=True,
    text=True,
    check=False).stdout
  for path in listing.splitlines():
    if path.endswith(".py"):
      sources.append(read(repo, revision, path))
  for source in sources:
    for name, owned in registrations(source).items():
      found[name] = found.get(name, False) or owned
  return found


def registrations(source: str):
  """Name -> owned flag, parsed from the decorators (a name can be registered twice, keep any-
  true)."""
  found = {}
  for match in re.finditer(r"@BlockAdapterRegister\.register\(\s*\"([^\"]+)\"\s*(,)?([^)]*)\)",
                           source):
    name, _, rest = match.groups()
    found[name] = found.get(name, False) or bool(re.search(r"owned\s*=\s*True", rest))
  return found


def class_names(directory: Path):
  out = subprocess.run(["grep", "-rhoE", r"^class [A-Za-z0-9_]+",
                        str(directory)],
                       capture_output=True,
                       text=True,
                       check=False).stdout
  names = {line.split()[1] for line in out.splitlines() if line.startswith("class ")}
  return sorted(name for name in names if TOP_LEVEL.search(name))


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--repo", type=Path, required=True, help="cache-dit checkout")
  ap.add_argument("--base", default="v1.5.1")
  ap.add_argument("--target", default="HEAD")
  ap.add_argument("--classes", type=Path, help="downstream models directory to match against")
  args = ap.parse_args()

  if not (args.repo / ".git").exists():
    print(f"not a git checkout: {args.repo}", file=sys.stderr)
    return 2

  try:
    base = adapter_registrations(args.repo, args.base)
    target = adapter_registrations(args.repo, args.target)
  except subprocess.CalledProcessError as exc:
    print(f"cannot read revisions: {exc}", file=sys.stderr)
    return 2

  added, removed = sorted(set(target) - set(base)), sorted(set(base) - set(target))
  newly_owned = sorted(name for name in target if target[name] and not base.get(name, False))
  owned = sorted(name for name in target if target[name])

  print(f"{args.base}: {len(base)} prefixes   {args.target}: {len(target)} prefixes")
  print(f"added   ({len(added)}): {added}")
  print(f"removed ({len(removed)}): {removed}")
  print(f"owned   ({len(owned)}): {owned}")
  print(f"newly owned: {newly_owned}")

  # The prefixed-gate semantics depend on these helpers; flag their presence/shape.
  try:
    regs = read(args.repo, args.target, REGISTERS)
    print()
    print("_owned_adapters table:", "_owned_adapters" in regs)
    print("ownership probe     :", "MRO walk" if "__mro__" in regs else
          ("module check" if "__module__" in regs else "none"))
  except subprocess.CalledProcessError:
    print("\nblock_registers.py not found at the target revision")

  if args.classes:
    if not args.classes.exists():
      print(f"\nno such classes directory: {args.classes}", file=sys.stderr)
      return 2
    names = class_names(args.classes)

    def match(namespace):
      return {cls: pref for cls in names for pref in namespace if cls.startswith(pref)}

    base_hits, target_hits = match(base), match(target)
    print(f"\ndownstream classes: {len(names)}")
    print("newly matched (was 'unsupported'):")
    for cls in sorted(set(target_hits) - set(base_hits)):
      print(f"  {cls:46s} -> {target_hits[cls]}{'  [owned]' if target[target_hits[cls]] else ''}")
    print("no longer matched:")
    for cls in sorted(set(base_hits) - set(target_hits)):
      print(f"  {cls:46s} -> {base_hits[cls]}")
    print("matched in both (check has_separate_cfg accounting):")
    for cls in sorted(set(base_hits) & set(target_hits)):
      print(f"  {cls:46s} -> {target_hits[cls]}{'  [owned]' if target[target_hits[cls]] else ''}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
