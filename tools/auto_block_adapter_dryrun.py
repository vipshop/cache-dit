"""Compare AutoBlockAdapter against the handwritten adapters on locally instantiable families.

Each registered adapter prefix is resolved against a tiny transformer built from diffusers. Auto
probes use their default v2 mode, while handwritten adapters retain the non-auto v1 default; the
report includes both modes and compares only stack/pattern metadata. A family that can not be
instantiated locally is reported as NOT_COVERED rather than guessed: no weights are downloaded, so
a static reading of the handwritten adapter is never presented as a verified match.

Usage::

  python tools/auto_block_adapter_dryrun.py
  python tools/auto_block_adapter_dryrun.py --json .tmp/auto-block-adapter/dryrun.json
"""

import argparse
import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch

from cache_dit import AutoBlockAdapter, BlockAdapterRegister


@dataclass
class Case:
  """One family to reconcile, built from a tiny locally-constructed transformer.

  :param name: Registered adapter prefix this case stands for.
  :param build: Zero-argument callable returning a tiny transformer.
  :param kwargs: Extra `AutoBlockAdapter` keyword arguments, e.g. stack filters.
  :param note: Why this case is shaped the way it is.
  """

  name: str
  build: Callable[[], torch.nn.Module]
  kwargs: Dict[str, Any] = field(default_factory=dict)
  note: str = ""


def _flux1() -> torch.nn.Module:
  from diffusers import FluxTransformer2DModel

  return FluxTransformer2DModel(
    patch_size=1,
    in_channels=16,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=32,
    pooled_projection_dim=16,
    axes_dims_rope=[2, 2, 4],
    guidance_embeds=True,
  ).eval()


def _flux2() -> torch.nn.Module:
  from diffusers import Flux2Transformer2DModel

  return Flux2Transformer2DModel(
    patch_size=1,
    in_channels=4,
    out_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=16,
    num_attention_heads=2,
    joint_attention_dim=16,
    mlp_ratio=2.0,
    axes_dims_rope=(4, 4, 4, 4),
  ).eval()


def _flux3() -> torch.nn.Module:
  from diffusers import Flux3Transformer2DModel

  return Flux3Transformer2DModel(
    in_channels=8,
    cond_in_channels=8,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=16,
    num_attention_heads=1,
    joint_attention_dim=8,
    timestep_channels=8,
    flow_map=True,
    axes_dims_rope=(4, 4, 4, 4),
  ).eval()


CASES: List[Case] = [
  Case("Flux", _flux1, note="handwritten merges both stacks into one list + legacy v1 Flux pass"),
  Case("_Flux2Klein", _flux2, note="single block annotates a tuple but returns one tensor"),
  Case(
    "Flux3",
    _flux3,
    kwargs={
      "exclude_blocks_names": ["mode_blocks.image", "mode_blocks.image_cond", "txt_mode_blocks"]
    },
    note="handwritten caches only the joint stack",
  ),
]


def _handwritten(prefix: str, transformer: torch.nn.Module):
  """Build the registered adapter for a transformer-only module.

  The registered factories read `pipe.transformer`, so the transformer is wrapped the same way
  `BlockAdapterRegister.get_adapter` does for the transformer-only path.
  """
  from cache_dit.caching.block_adapters import FakeDiffusionPipeline

  factory = BlockAdapterRegister._adapters.get(prefix)
  if factory is None:
    return None
  return factory(FakeDiffusionPipeline(transformer))


def _describe(adapter) -> Dict[str, Any]:
  blocks = adapter.blocks if isinstance(adapter.blocks, list) else [adapter.blocks]
  names = adapter.blocks_name if isinstance(adapter.blocks_name, list) else [adapter.blocks_name]
  patterns = (adapter.forward_pattern
              if isinstance(adapter.forward_pattern, list) else [adapter.forward_pattern])
  return {
    "stacks": [str(name) for name in names],
    "patterns": [pattern.name for pattern in patterns],
    "num_stacks":
    len(blocks),
    "has_separate_cfg":
    bool(adapter.has_separate_cfg),
    "cache_mode": (getattr(adapter, "cache_mode", None)
                   or ("v2" if isinstance(adapter, AutoBlockAdapter) else "v1")),
  }


def _compare(prefix: str, case: Case) -> Dict[str, Any]:
  # Each side gets its own transformer: a registered adapter may install a legacy v1 lowering
  # pass that rewrites block forwards in place, and probing that rewritten model would compare
  # against a contract the auto path never sees.
  manual = _handwritten(prefix, case.build())
  auto = AutoBlockAdapter(transformer=case.build(), **case.kwargs)

  manual_desc = _describe(manual) if manual is not None else None
  auto_desc = _describe(auto)

  same_stacks = manual_desc is not None and manual_desc["stacks"] == auto_desc["stacks"]
  same_patterns = manual_desc is not None and manual_desc["patterns"] == auto_desc["patterns"]

  return {
    "prefix": prefix,
    "status": "MATCH" if (same_stacks and same_patterns) else "DIFF",
    "manual": manual_desc,
    "auto": auto_desc,
    "note": case.note,
  }


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--json", default=None, help="Write the full report to this path.")
  args = parser.parse_args()

  registered = list(BlockAdapterRegister._adapters)
  covered = {case.name for case in CASES}
  report: List[Dict[str, Any]] = []
  errors: List[Dict[str, str]] = []

  for case in CASES:
    try:
      report.append(_compare(case.name, case))
    except Exception as e:  # report, never mask: a failing family is a finding, not a skip
      errors.append({
        "prefix": case.name,
        "error": f"{type(e).__name__}: {e}",
        "traceback": traceback.format_exc(),
      })

  not_covered = [name for name in registered if name not in covered]

  print(f"registered adapter prefixes: {len(registered)}")
  print(f"locally reconciled: {len(CASES)}")
  print(f"NOT_COVERED (no local tiny instance, no weights downloaded): {len(not_covered)}")
  print()

  for row in report:
    print(f"[{row['status']}] {row['prefix']}")
    print(f"  manual: {row['manual']}")
    print(f"  auto  : {row['auto']}")
    if row["note"]:
      print(f"  note  : {row['note']}")
    print()

  for row in errors:
    print(f"[ERROR] {row['prefix']}: {row['error']}")

  matched = sum(1 for row in report if row["status"] == "MATCH")
  diffed = sum(1 for row in report if row["status"] == "DIFF")
  print(f"summary: MATCH={matched} DIFF={diffed} ERROR={len(errors)} "
        f"NOT_COVERED={len(not_covered)}")

  if args.json:
    output_path = Path(args.json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
      json.dump(
        {
          "registered": registered,
          "reconciled": report,
          "errors": errors,
          "not_covered": not_covered,
        },
        handle,
        indent=2,
      )
    print(f"wrote {output_path}")
  # An ERROR means a family could not be reconciled at all, which must not read as a clean run.
  return 1 if errors else 0


if __name__ == "__main__":
  raise SystemExit(main())
