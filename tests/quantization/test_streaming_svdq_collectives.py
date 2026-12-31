"""Two-rank Gloo coverage for the streaming SVDQ colwise weight-span phase.

The span phase must never leave one rank inside a collective while a peer died in its local
source read. Every case here runs through ``torchrun --standalone --nproc_per_node=2`` with a
finite process-group timeout, per-rank JSON results and a captured log.
``CACHE_DIT_REQUIRE_2RANK=1`` turns every skip path into a failure so a CPU lane without Gloo
cannot silently drop coverage.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
REQUIRE_ENV = "CACHE_DIT_REQUIRE_2RANK"
QUANT_TYPE = "svdq_int4_r32_dq"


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


def _svdq_config():
  from cache_dit.quantization import QuantizeConfig

  return QuantizeConfig(backend="cache_dit",
                        quant_type=QUANT_TYPE,
                        regional_quantize=False,
                        svdq_kwargs={"smooth_strategy": "weight"})


def _colwise_binding(root: Path) -> tuple[Any, Any]:
  """Bind the toy component and promote two SVDQ jobs to column-sharded layers."""

  from cache_dit.quantization.serialization import _build_component_shell
  from cache_dit.quantization.serialization import _load_component_config
  from cache_dit.quantization.streaming.binding import LinearJob
  from cache_dit.quantization.streaming.binding import SourceWeightIndex
  from cache_dit.quantization.streaming.binding import build_binding
  from tests.quantization._streaming_toy import StreamingToyTransformer

  component_config = _load_component_config(StreamingToyTransformer,
                                            root / "transformer" / "config.json")
  shell = _build_component_shell(StreamingToyTransformer, component_config).to(dtype=torch.bfloat16)
  index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=_svdq_config(),
                          source_index=index,
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  jobs = []
  promoted = 0
  for job in binding.jobs:
    if isinstance(job, LinearJob) and job.svdq_entry is not None and promoted < 2:
      jobs.append(dataclasses.replace(job, shard_mode="col"))
      promoted += 1
    else:
      jobs.append(job)
  assert promoted == 2
  return dataclasses.replace(binding, jobs=tuple(jobs)), index


def _run_case(tmp_path: Path, case: str, *, timeout: int = 180) -> dict[int, dict]:
  """Launch one two-rank Gloo case and return its per-rank JSON results."""

  from tests.quantization.test_streaming_svdq import _write_source_model

  torchrun = _torchrun_path()
  root = tmp_path / f"model_{case}"
  _write_source_model(root)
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
  import torch.distributed as dist

  from cache_dit.quantization.streaming import runner as runner_mod

  rank = int(os.environ.get("RANK", "0"))
  result: dict[str, Any] = {"rank": rank, "case": args.case}
  calls: list[int] = []
  dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=60))
  real_all_reduce = dist.all_reduce

  def _spy(tensor, *rest, **kwargs):
    calls.append(int(tensor.numel()))
    return real_all_reduce(tensor, *rest, **kwargs)

  dist.all_reduce = _spy
  try:
    root = Path(os.environ["SOURCE_ROOT"])
    binding, index = _colwise_binding(root)
    if args.case == "rank_fault" and rank == 1:

      def _failing_read(self, key, slices):
        raise RuntimeError("simulated local read failure")

      runner_mod.SourceReader.read = _failing_read
    try:
      spans, digests, stats = runner_mod._reduce_svdq_colwise_spans(
        bindings={"transformer": binding},
        component_names=["transformer"],
        source_indexes={"transformer": index},
        device=torch.device("cpu"),
        colwise_tp_group=dist.group.WORLD,
        dist=dist,
      )
      result["digest"] = digests["transformer"]
      result["layer_count"] = stats["transformer"]["layer_count"]
      result["span_sums"] = {
        layer: float(span.float().sum())
        for (_component, layer), span in spans.items()
      }
    except Exception as exc:
      result["error_type"] = type(exc).__name__
      result["error"] = str(exc)
  finally:
    result["all_reduce_calls"] = len(calls)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"rank{rank}.json").write_text(json.dumps(result, sort_keys=True, indent=2),
                                              encoding="utf-8")
    if dist.is_initialized():
      dist.destroy_process_group()
  return 0


def test_colwise_span_phase_matches_single_rank_digest(tmp_path: Path) -> None:
  """Both ranks agree on the reduced span digest, and it equals the single-rank digest."""

  from cache_dit.quantization.streaming.runner import _reduce_svdq_colwise_spans

  results = _run_case(tmp_path, "span_success")
  for rank in (0, 1):
    assert "error" not in results[rank], results[rank]
  assert results[0]["digest"] == results[1]["digest"]
  assert results[0]["span_sums"] == results[1]["span_sums"]
  assert results[0]["layer_count"] == 2
  # Every rank issued exactly one MAX all_reduce per colwise layer.
  assert results[0]["all_reduce_calls"] == 2
  assert results[1]["all_reduce_calls"] == 2
  root = tmp_path / "model_span_success"
  binding, index = _colwise_binding(root)
  spans, digests, _stats = _reduce_svdq_colwise_spans(
    bindings={"transformer": binding},
    component_names=["transformer"],
    source_indexes={"transformer": index},
    device=torch.device("cpu"),
    colwise_tp_group=None,
  )
  assert digests["transformer"] == results[0]["digest"]
  assert {
    layer: float(span.float().sum())
    for (_component, layer), span in spans.items()
  } == results[0]["span_sums"]


def test_colwise_span_phase_fails_symmetrically_on_rank_local_failure(tmp_path: Path) -> None:
  """A rank-local read failure raises on every rank without entering a span collective."""

  results = _run_case(tmp_path, "rank_fault")
  for rank in (0, 1):
    assert results[rank].get("error_type") == "RuntimeError", results[rank]
    assert results[rank]["all_reduce_calls"] == 0, results[rank]
  assert results[0]["error"] == results[1]["error"]
  message = results[0]["error"]
  assert "rank1" in message, message
  assert "simulated local read failure" in message, message


if __name__ == "__main__":
  sys.exit(_worker_main(sys.argv[1:]))
