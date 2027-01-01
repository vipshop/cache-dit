"""Two-rank Gloo coverage for wrapping a streaming SVDQ TP checkpoint with ``apply_tp_plan``.

A streaming SVDQ checkpoint converted with ``--parallel-config tp=N`` holds per-rank local shards.
Loading one rank into the compact float shell and replaying ``apply_tp_plan`` has to wrap exactly
the sharded layers, leave replicate layers untouched and stay idempotent, including the mixed case
where ``exclude_layers`` leaves a sharded layer as a BF16 local shard. Every case runs through
``torchrun --standalone --nproc_per_node=2`` on CPU Gloo with a finite process-group timeout and a
subprocess timeout. ``CACHE_DIT_REQUIRE_2RANK=1`` turns every skip path into a failure so a CPU
lane without Gloo cannot silently drop coverage.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
REQUIRE_ENV = "CACHE_DIT_REQUIRE_2RANK"
QUANT_TYPE = "svdq_int4_r32_dq"
DIM = 128
HIDDEN = 256
EXCLUDE_CASE = "bf16_exclude"
EXCLUDED_LAYERS = ("blocks.0.mlp.fc1", "blocks.0.attn.to_out")


def _skip_or_fail(reason: str) -> None:
  """Skip only when two-rank coverage is not mandatory."""

  if os.environ.get(REQUIRE_ENV) == "1":
    raise AssertionError(f"{REQUIRE_ENV}=1 requires this coverage: {reason}")
  pytest.skip(reason)


def _torchrun_path() -> str:
  candidate = Path(sys.executable).with_name("torchrun")
  if not candidate.exists():
    _skip_or_fail(f"torchrun is missing next to {sys.executable}")
  import torch.distributed as dist

  if not (dist.is_available() and dist.is_gloo_available()):
    _skip_or_fail("torch.distributed Gloo is unavailable")
  return str(candidate)


def _write_pipeline_manifest(root: Path, component_relative: str) -> None:
  """Record the per-rank TP2 SVDQ pipeline manifest both ranks load from."""

  from cache_dit.quantization.serialization import _class_ref
  from tests.quantization._streaming_toy import StreamingToyTransformer

  (root / "quant_manifest.json").write_text(
    json.dumps({
      "format": "cache_dit_quantized_pipeline",
      "version": 1,
      "source_model": str(root),
      "tp_size": 2,
      "components": {
        "transformer": {
          "class": _class_ref(StreamingToyTransformer),
          "config": f"{component_relative}/config.json",
          "manifest": f"{component_relative}/component_manifest.json",
          "serialization": "svdq",
          "tp_sharded": True,
        },
      },
    }),
    encoding="utf-8",
  )


def _module_snapshot(loaded: Any, plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
  """Describe the class of every planned, replicate and module-typed layer."""

  from cache_dit.distributed.tensor_parallel.layers import TensorParallelLinear

  snapshot: dict[str, dict[str, Any]] = {}
  for path in [*plan["layers"], "proj_in", "proj_out"]:
    module = loaded.get_submodule(path)
    entry: dict[str, Any] = {"type": type(module).__name__}
    if isinstance(module, TensorParallelLinear):
      inner = module.linear
      entry["inner_type"] = type(inner).__name__
      entry["inner_wrapped"] = isinstance(inner, TensorParallelLinear)
      entry["mode"] = module.shard_spec.mode
    else:
      entry["inner_type"] = type(module).__name__
      entry["inner_wrapped"] = False
    snapshot[path] = entry
  return snapshot


def _run_case(tmp_path: Path, case: str, *, timeout: int = 180) -> dict[int, dict]:
  """Launch one two-rank Gloo case and return its per-rank JSON results."""

  from tests.quantization.test_streaming_svdq import _toy_tp_plan, _write_tp_source_model

  torchrun = _torchrun_path()
  root = tmp_path / f"model_{case}"
  model = _write_tp_source_model(root, dim=DIM, hidden=HIDDEN)
  (root / "tp_plan.json").write_text(json.dumps(_toy_tp_plan(model, 2)), encoding="utf-8")
  out_dir = tmp_path / f"out_{case}"
  out_dir.mkdir(parents=True, exist_ok=True)
  env = os.environ.copy()
  for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    env.pop(key, None)
  env["PYTHONPATH"] = f"{SRC}:{REPO}"
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ""
  env["SOURCE_ROOT"] = str(root)
  log_path = out_dir / "torchrun.log"
  with log_path.open("w", encoding="utf-8") as log:
    completed = subprocess.run(
      [
        torchrun,
        "--standalone",
        "--nproc_per_node=2",
        str(Path(__file__).resolve()),
        "--case",
        case,
        "--out-dir",
        str(out_dir),
      ],
      cwd=REPO,
      env=env,
      stdout=log,
      stderr=subprocess.STDOUT,
      timeout=timeout,
    )
  output = log_path.read_text(encoding="utf-8")
  assert completed.returncode == 0, f"case {case} failed:\n{output[-8000:]}"
  results = {}
  for rank in range(2):
    rank_path = out_dir / f"rank{rank}.json"
    assert rank_path.is_file(), f"case {case} lost rank{rank}:\n{output[-8000:]}"
    results[rank] = json.loads(rank_path.read_text(encoding="utf-8"))
  return results


def _worker_main(argv: list[str]) -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--case", required=True)
  parser.add_argument("--out-dir", required=True)
  args = parser.parse_args(argv)
  import torch
  import torch.distributed as dist
  from torch.distributed.device_mesh import init_device_mesh

  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.presharded import apply_tp_plan
  from cache_dit.quantization.serialization import load_quantized_pipeline_components
  from tests.quantization.test_streaming_svdq import _convert_tp_rank

  rank = int(os.environ.get("RANK", "0"))
  result: dict[str, Any] = {"rank": rank, "case": args.case}
  dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=60))
  try:
    root = Path(os.environ["SOURCE_ROOT"])
    plan = json.loads((root / "tp_plan.json").read_text(encoding="utf-8"))
    excluded = list(EXCLUDED_LAYERS) if args.case == EXCLUDE_CASE else None
    config = QuantizeConfig(backend="cache_dit",
                            quant_type=QUANT_TYPE,
                            regional_quantize=False,
                            exclude_layers=excluded)
    component_dir = _convert_tp_rank(root=root,
                                     config=config,
                                     plan=plan,
                                     dim=DIM,
                                     hidden=HIDDEN,
                                     tp_size=2,
                                     tp_rank=rank)
    dist.barrier()
    if rank == 0:
      _write_pipeline_manifest(root, component_dir.relative_to(root).as_posix())
    dist.barrier()
    loaded = load_quantized_pipeline_components(root,
                                                tp_size=2,
                                                tp_rank=rank,
                                                device=torch.device("cpu"))["transformer"]
    manifest = json.loads((component_dir / "component_manifest.json").read_text(encoding="utf-8"))
    result["svdq_layers"] = sorted(loaded._svdq_quantized_layers)
    result["applied_before"] = bool(getattr(loaded, "_cache_dit_tp_plan_applied", False))
    result["before"] = _module_snapshot(loaded, plan)
    mesh = init_device_mesh("cpu", (2, ))
    result["wrapped"] = apply_tp_plan(loaded, manifest["tp_plan"], mesh)
    result["after"] = _module_snapshot(loaded, plan)
    result["applied_after"] = bool(getattr(loaded, "_cache_dit_tp_plan_applied", False))
    result["second_apply"] = apply_tp_plan(loaded, manifest["tp_plan"], mesh)
    result["after_second"] = _module_snapshot(loaded, plan)
    result["ok"] = True
  except Exception as exc:
    result["ok"] = False
    result["error"] = f"{type(exc).__name__}: {exc}"
  finally:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"rank{rank}.json").write_text(json.dumps(result, sort_keys=True, indent=2),
                                              encoding="utf-8")
    if dist.is_initialized():
      dist.destroy_process_group()
  return 0


def _assert_svdq_tp_wrap(results: dict[int, dict], *, excluded: tuple[str, ...]) -> None:
  """Check wrapper classes, inner classes, replicate layers and idempotence on both ranks."""

  for rank in (0, 1):
    assert results[rank]["ok"] is True, results[rank]
    assert results[rank]["applied_before"] is False
    assert results[rank]["applied_after"] is True
    assert results[rank]["second_apply"] == 0
    assert results[rank]["after_second"] == results[rank]["after"]
  assert results[0]["after"] == results[1]["after"]
  assert results[0]["before"] == results[1]["before"]
  before = results[0]["before"]
  after = results[0]["after"]
  svdq_type = before["proj_in"]["type"]
  assert svdq_type.startswith("SVDQ")
  for path, entry in before.items():
    expected = "Linear" if path in excluded else svdq_type
    assert entry["type"] == expected, path
  assert results[0]["wrapped"] == 6
  plan_modes = {
    "blocks.0.attn.to_q": "colwise",
    "blocks.0.attn.to_k": "colwise",
    "blocks.0.attn.to_v": "colwise",
    "blocks.0.attn.to_out": "rowwise",
    "blocks.0.mlp.fc1": "colwise",
    "blocks.0.mlp.fc2": "rowwise",
  }
  for path, mode in plan_modes.items():
    wrapper = "ColumnParallelLinear" if mode == "colwise" else "RowParallelLinear"
    assert after[path]["type"] == wrapper, (path, after[path])
    assert after[path]["mode"] == mode, (path, after[path])
    assert after[path]["inner_wrapped"] is False, (path, after[path])
    if path in excluded:
      assert after[path]["inner_type"] == "Linear", (path, after[path])
    else:
      assert after[path]["inner_type"] == svdq_type, (path, after[path])
  for path in ("proj_in", "proj_out"):
    assert after[path]["type"] == svdq_type, (path, after[path])
    assert after[path]["inner_type"] == svdq_type, (path, after[path])
    assert after[path]["inner_wrapped"] is False, (path, after[path])
  if excluded:
    for path in excluded:
      assert path not in results[0]["svdq_layers"], path


def test_apply_tp_plan_wraps_streaming_svdq_tp2_local_shards(tmp_path: Path) -> None:
  """A TP2 streaming SVDQ checkpoint loads its local shards and replays the recorded plan."""

  results = _run_case(tmp_path, "svdq_tp")
  _assert_svdq_tp_wrap(results, excluded=())
  assert len(results[0]["svdq_layers"]) == 8


def test_apply_tp_plan_wraps_mixed_bf16_and_svdq_local_shards(tmp_path: Path) -> None:
  """``exclude_layers`` leaves BF16 local shards that the same replay wraps beside SVDQ ones."""

  results = _run_case(tmp_path, EXCLUDE_CASE)
  _assert_svdq_tp_wrap(results, excluded=EXCLUDED_LAYERS)
  assert len(results[0]["svdq_layers"]) == 6


if __name__ == "__main__":
  sys.exit(_worker_main(sys.argv[1:]))
