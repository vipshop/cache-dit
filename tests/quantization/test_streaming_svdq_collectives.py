"""Two-rank Gloo coverage for the streaming SVDQ colwise weight-span phase.

The span phase must never leave one rank inside a collective while a peer died in its local
source read, and every rank must reduce to the same MAX span. Every case here runs through
``torchrun --standalone --nproc_per_node=2`` with a finite process-group timeout, per-rank JSON
results and a captured log. ``CACHE_DIT_REQUIRE_2RANK=1`` turns every skip path into a failure so
a CPU lane without Gloo cannot silently drop coverage.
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


def _colwise_binding(root: Path, *, demote_all: bool = False) -> tuple[Any, Any]:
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
    if isinstance(job, LinearJob) and job.svdq_entry is not None:
      if demote_all:
        jobs.append(dataclasses.replace(job, shard_mode="row"))
      elif promoted < 2:
        jobs.append(dataclasses.replace(job, shard_mode="col"))
        promoted += 1
      else:
        jobs.append(job)
    else:
      jobs.append(job)
  if not demote_all:
    assert promoted == 2
  return dataclasses.replace(binding, jobs=tuple(jobs)), index


def _colwise_layer_names(binding: Any) -> list[str]:
  """Return the promoted colwise layer paths in binding job order."""

  from cache_dit.quantization.streaming.binding import LinearJob

  return [
    job.path for job in binding.jobs
    if isinstance(job, LinearJob) and job.svdq_entry is not None and job.shard_mode == "col"
  ]


def _local_colwise_spans(binding: Any, index: Any) -> dict[str, torch.Tensor]:
  """Return each rank's own unreduced span of every colwise SVDQ job, in job order."""

  from cache_dit.quantization.streaming import runner as runner_mod
  from cache_dit.quantization.streaming.svdq import local_svdq_colwise_weight_span

  spans: dict[str, torch.Tensor] = {}
  reader = runner_mod.SourceReader(index)
  try:
    for job in binding.jobs:
      if not hasattr(job, "svdq_entry") or job.svdq_entry is None:
        continue
      spec = runner_mod.svdq_colwise_span_spec(job.svdq_entry, job.shard_mode)
      if spec is None:
        continue
      weight = reader.read(job.weight_source_key, job.weight_slices).to(device="cpu",
                                                                        dtype=torch.bfloat16)
      spans[job.path] = local_svdq_colwise_weight_span(weight,
                                                       precision=spec[0],
                                                       math_dtype=spec[1],
                                                       device=torch.device("cpu"))
  finally:
    reader.close()
  return spans


def _write_rank_models(root: Path, layers: tuple[str, str]) -> tuple[Path, Path]:
  """Write two source models whose colwise layer weights differ per rank.

  The first promoted layer is scaled down on rank 0 and up on rank 1, the second the other way
  round, so each rank owns the larger span of exactly one layer.
  """

  from safetensors.torch import load_file, save_file

  from tests.quantization.test_streaming_svdq import _write_source_model

  scales = {
    0: {
      f"{layers[0]}.weight": 0.5,
      f"{layers[1]}.weight": 8.0
    },
    1: {
      f"{layers[0]}.weight": 8.0,
      f"{layers[1]}.weight": 0.5
    },
  }
  roots = []
  for rank in (0, 1):
    rank_root = root / f"model_rank{rank}"
    _write_source_model(rank_root)
    path = rank_root / "transformer" / "diffusion_pytorch_model.safetensors"
    state = load_file(str(path))
    for key, scale in scales[rank].items():
      state[key] = (state[key].float() * scale).to(torch.bfloat16)
    save_file(state, str(path), metadata={"format": "pt"})
    roots.append(rank_root)
  return roots[0], roots[1]


def _run_case(tmp_path: Path,
              case: str,
              *,
              timeout: int = 180,
              rank_root: Path | None = None) -> dict[int, dict]:
  """Launch one two-rank Gloo case and return its per-rank JSON results."""

  torchrun = _torchrun_path()
  root = tmp_path / f"model_{case}"
  if rank_root is None:
    from tests.quantization.test_streaming_svdq import _write_source_model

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
  if rank_root is not None:
    env["RANK_ROOT"] = str(rank_root)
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


def _reduce(bindings: dict[str, Any], index: Any) -> Any:
  """Call the production span phase over a TP group of the initialized process group."""

  import torch.distributed as dist

  from cache_dit.quantization.streaming import runner as runner_mod

  return runner_mod._reduce_svdq_colwise_spans(
    bindings=bindings,
    component_names=list(bindings),
    source_indexes={name: index
                    for name in bindings},
    device=torch.device("cpu"),
    colwise_tp_group=dist.group.WORLD,
    dist=dist,
  )


def _run_shared_case(rank: int, case: str, result: dict[str, Any]) -> None:
  """Existing success and single-rank-fault cases over the shared source model."""

  from cache_dit.quantization.streaming import runner as runner_mod

  binding, index = _colwise_binding(Path(os.environ["SOURCE_ROOT"]))
  original = runner_mod.SourceReader.read
  if case == "rank_fault" and rank == 1:

    def _failing_read(self, key, slices):
      raise RuntimeError("simulated local read failure")

    runner_mod.SourceReader.read = _failing_read
  try:
    spans, digests, stats = _reduce({"transformer": binding}, index)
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
    runner_mod.SourceReader.read = original


def _run_noniuniform_case(rank: int, out_dir: Path, result: dict[str, Any]) -> None:
  """Reduce spans of per-rank source weights that differ, saving local and reduced tensors."""

  binding, index = _colwise_binding(Path(os.environ["RANK_ROOT"]) / f"model_rank{rank}")
  local = _local_colwise_spans(binding, index)
  torch.save(local, out_dir / f"local{rank}.pt")
  spans, digests, stats = _reduce({"transformer": binding}, index)
  torch.save({
    layer: span
    for (_component, layer), span in spans.items()
  }, out_dir / f"reduced{rank}.pt")
  result["digest"] = digests["transformer"]
  result["layer_count"] = stats["transformer"]["layer_count"]
  result["span_layers"] = [layer for (_component, layer) in spans]


def _run_fault_matrix_case(rank: int, calls: list[int], result: dict[str, Any]) -> None:
  """Run the late, different-layer and prepare faults sequentially in one process group."""

  from cache_dit.quantization.streaming import runner as runner_mod

  binding, index = _colwise_binding(Path(os.environ["SOURCE_ROOT"]))
  subcases: dict[str, Any] = {}
  result["subcases"] = subcases
  for case, fail_at in (("late_fault", {1: 1}), ("diff_layer_fault", {0: 1, 1: 0})):
    calls.clear()
    original = runner_mod.SourceReader.read
    state = {"n": 0}
    target = fail_at.get(rank)

    def _failing_read(self, key, slices, _original=original, _state=state, _target=target):
      position = _state["n"]
      _state["n"] += 1
      if _target is not None and position == _target:
        raise RuntimeError(f"simulated read failure at layer index {position}")
      return _original(self, key, slices)

    runner_mod.SourceReader.read = _failing_read
    try:
      _reduce({"transformer": binding}, index)
      subcases[case] = {"ok": True, "all_reduce_calls": len(calls)}
    except Exception as exc:
      subcases[case] = {
        "error_type": type(exc).__name__,
        "error": str(exc),
        "all_reduce_calls": len(calls),
      }
    finally:
      runner_mod.SourceReader.read = original
  calls.clear()
  original_spec = runner_mod.svdq_colwise_span_spec
  if rank == 1:

    def _failing_spec(*args, **kwargs):
      raise ValueError("simulated prepare failure")

    runner_mod.svdq_colwise_span_spec = _failing_spec
  try:
    _reduce({"transformer": binding}, index)
    subcases["prepare_fault"] = {"ok": True, "all_reduce_calls": len(calls)}
  except Exception as exc:
    subcases["prepare_fault"] = {
      "error_type": type(exc).__name__,
      "error": str(exc),
      "all_reduce_calls": len(calls),
    }
  finally:
    runner_mod.svdq_colwise_span_spec = original_spec


def _run_sync_phase_case(rank: int, result: dict[str, Any]) -> None:
  """Run the span phase inside ``_sync_phase`` while rank 1 fails its local read."""

  import torch.distributed as dist

  from cache_dit.quantization.streaming import runner as runner_mod

  binding, index = _colwise_binding(Path(os.environ["SOURCE_ROOT"]))
  original = runner_mod.SourceReader.read
  if rank == 1:

    def _failing_read(self, key, slices):
      raise RuntimeError("simulated local read failure in phase e0")

    runner_mod.SourceReader.read = _failing_read

  def _phase_e0() -> dict[str, Any]:
    _spans, digests, _stats = _reduce({"transformer": binding}, index)
    return {"components": {"transformer": {"colwise_spans_sha256": digests["transformer"]}}}

  try:
    value, _gathered = runner_mod._sync_phase(dist, 2, "svdq-weight-span", _phase_e0)
    result["ok"] = True
    result["value"] = value
  except Exception as exc:
    result["error_type"] = type(exc).__name__
    result["error"] = str(exc)
  finally:
    runner_mod.SourceReader.read = original


def _run_empty_component_case(rank: int, result: dict[str, Any]) -> None:
  """Reduce a component with colwise jobs beside one whose jobs need no shared span."""

  root = Path(os.environ["SOURCE_ROOT"])
  binding, index = _colwise_binding(root)
  empty, _empty_index = _colwise_binding(root, demote_all=True)
  assert not _colwise_layer_names(empty)
  spans, digests, stats = _reduce(
    {
      "transformer": binding,
      "alt": dataclasses.replace(empty, component="alt"),
    },
    index,
  )
  result["digests"] = digests
  result["layer_counts"] = {name: stats[name]["layer_count"] for name in stats}
  result["span_layers"] = sorted(f"{component}:{layer}" for component, layer in spans)


def _worker_main(argv: list[str]) -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--case", required=True)
  parser.add_argument("--out-dir", required=True)
  args = parser.parse_args(argv)
  import torch.distributed as dist

  rank = int(os.environ.get("RANK", "0"))
  result: dict[str, Any] = {"rank": rank, "case": args.case}
  calls: list[int] = []
  dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=60))
  real_all_reduce = dist.all_reduce

  def _spy(tensor, *rest, **kwargs):
    calls.append(int(tensor.numel()))
    return real_all_reduce(tensor, *rest, **kwargs)

  dist.all_reduce = _spy
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  try:
    if args.case == "noniuniform":
      _run_noniuniform_case(rank, out_dir, result)
    elif args.case == "fault_matrix":
      _run_fault_matrix_case(rank, calls, result)
    elif args.case == "sync_phase_fault":
      _run_sync_phase_case(rank, result)
    elif args.case == "empty_component":
      _run_empty_component_case(rank, result)
    else:
      _run_shared_case(rank, args.case, result)
  finally:
    result["all_reduce_calls"] = len(calls)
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


def test_colwise_span_phase_max_reduces_nonuniform_local_weights(tmp_path: Path) -> None:
  """Different rank-local weights reduce to the element-wise MAX span on both ranks."""

  from cache_dit.quantization.streaming.svdq import colwise_spans_digest

  models = tmp_path / "models"
  probe_root = models / "model_probe"
  from tests.quantization.test_streaming_svdq import _write_source_model

  _write_source_model(probe_root)
  probe_binding, _probe_index = _colwise_binding(probe_root)
  promoted = _colwise_layer_names(probe_binding)
  assert len(promoted) == 2
  rank_root, _rank1_root = _write_rank_models(models, (promoted[0], promoted[1]))
  assert rank_root.is_dir()
  results = _run_case(tmp_path, "noniuniform", rank_root=models)
  for rank in (0, 1):
    assert "error" not in results[rank], results[rank]
    assert results[rank]["layer_count"] == 2
    assert results[rank]["all_reduce_calls"] == 2
  assert results[0]["digest"] == results[1]["digest"]
  layers = results[0]["span_layers"]
  assert layers == results[1]["span_layers"] == promoted
  out_dir = tmp_path / "out_noniuniform"
  local = [
    torch.load(out_dir / f"local{rank}.pt", map_location="cpu", weights_only=True)
    for rank in (0, 1)
  ]
  reduced = [
    torch.load(out_dir / f"reduced{rank}.pt", map_location="cpu", weights_only=True)
    for rank in (0, 1)
  ]
  differs_from_local = {0: False, 1: False}
  for layer in layers:
    expected = torch.maximum(local[0][layer], local[1][layer])
    assert torch.equal(reduced[0][layer], expected), layer
    assert torch.equal(reduced[1][layer], expected), layer
    assert torch.equal(reduced[0][layer], reduced[1][layer]), layer
    for rank in (0, 1):
      if not torch.equal(reduced[0][layer], local[rank][layer]):
        differs_from_local[rank] = True
  # Each rank owns the larger span of one layer, so MAX is not either rank's local span.
  assert differs_from_local == {0: True, 1: True}
  # The digest hashes the reduced spans in job order; the single-rank path hashes the unreduced
  # rank-local spans, which differ here.
  reduced_digest = colwise_spans_digest("transformer",
                                        [(layer, reduced[0][layer]) for layer in layers])
  assert reduced_digest == results[0]["digest"] == results[1]["digest"]
  for rank in (0, 1):
    local_digest = colwise_spans_digest("transformer",
                                        [(layer, local[rank][layer]) for layer in layers])
    assert local_digest != reduced_digest


def test_colwise_span_phase_reports_every_rank_fault_symmetrically(tmp_path: Path) -> None:
  """Late, different-layer and prepare faults raise identically on both ranks."""

  results = _run_case(tmp_path, "fault_matrix")
  for rank in (0, 1):
    assert "error" not in results[rank], results[rank]
  late = [results[rank]["subcases"]["late_fault"] for rank in (0, 1)]
  assert late[0] == late[1], late
  assert late[0]["error_type"] == "RuntimeError"
  # Rank 0 finished one layer before rank 1 failed the second, so both ranks reduced once.
  assert late[0]["all_reduce_calls"] == 1
  assert "rank1" in late[0]["error"] and "layer index 1" in late[0]["error"]
  different = [results[rank]["subcases"]["diff_layer_fault"] for rank in (0, 1)]
  assert different[0] == different[1], different
  assert different[0]["error_type"] == "RuntimeError"
  assert different[0]["all_reduce_calls"] == 0
  assert "rank1" in different[0]["error"] and "layer index 0" in different[0]["error"]
  prepare = [results[rank]["subcases"]["prepare_fault"] for rank in (0, 1)]
  assert prepare[0] == prepare[1], prepare
  assert prepare[0]["error_type"] == "RuntimeError"
  assert prepare[0]["all_reduce_calls"] == 0
  assert "simulated prepare failure" in prepare[0]["error"]


def test_colwise_span_phase_sync_wrapper_failure_is_symmetric(tmp_path: Path) -> None:
  """A rank-local span failure inside ``_sync_phase`` raises on both ranks, naming the phase."""

  results = _run_case(tmp_path, "sync_phase_fault")
  for rank in (0, 1):
    assert results[rank].get("error_type") == "RuntimeError", results[rank]
    assert results[rank]["all_reduce_calls"] == 0, results[rank]
  assert results[0]["error"] == results[1]["error"]
  message = results[0]["error"]
  assert "svdq-weight-span" in message, message
  assert "simulated local read failure in phase e0" in message, message


def test_colwise_span_phase_handles_component_without_colwise_jobs(tmp_path: Path) -> None:
  """A component whose layers all need a local span hashes an empty span list on every rank."""

  from cache_dit.quantization.streaming.svdq import colwise_spans_digest

  results = _run_case(tmp_path, "empty_component")
  for rank in (0, 1):
    assert "error" not in results[rank], results[rank]
    assert results[rank]["all_reduce_calls"] == 2
  assert results[0]["digests"] == results[1]["digests"]
  assert results[0]["layer_counts"] == {"transformer": 2, "alt": 0}
  assert results[1]["layer_counts"] == {"transformer": 2, "alt": 0}
  assert results[0]["span_layers"] == results[1]["span_layers"]
  assert all(layer.startswith("transformer:") for layer in results[0]["span_layers"])
  assert results[0]["digests"]["alt"] == colwise_spans_digest("alt", [])


if __name__ == "__main__":
  sys.exit(_worker_main(sys.argv[1:]))
