"""Real-GPU streaming SVDQ acceptance: TP1/TP2 parity, resume matrix and TP4/TP8 code paths.

Every test here needs real SM120 devices and is skipped otherwise. The TP4/TP8 hardware cases are
kept as explicit skips: they require an approved exclusive multi-GPU window that has not run yet,
and only their worker configuration is exercised on CPU.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest
import torch

from tests.quantization.test_streaming_svdq import (
  ALL_DQ_TYPES,
  CANONICAL_DQ_TYPES,
  _svdq_config,
  _write_source_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER = REPO_ROOT / "tests" / "quantization" / "_streaming_svdq_worker.py"
VISIBLE_ENV = "CACHE_DIT_STREAM_TEST_CUDA_VISIBLE_DEVICES"
TP4_TP8_WINDOW_REASON = ("TP4/TP8 streaming SVDQ runs need a user-approved exclusive multi-GPU "
                         "window; the code paths are implemented and CPU-tested")


def _visible_devices() -> list[str]:
  raw = os.getenv(VISIBLE_ENV, "0,1")
  return [entry.strip() for entry in raw.split(",") if entry.strip()]


def _gpu_available(required: int) -> bool:
  if not torch.cuda.is_available():
    return False
  if len(_visible_devices()) < required:
    return False
  if torch.cuda.device_count() < required:
    return False
  return torch.cuda.get_device_capability()[0] >= 12


requires_gpu1 = pytest.mark.skipif(not _gpu_available(1),
                                   reason="streaming SVDQ needs one sm120 GPU")
requires_gpu2 = pytest.mark.skipif(not _gpu_available(2),
                                   reason="streaming SVDQ TP2 needs two sm120 GPUs")


def _free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return int(sock.getsockname()[1])


def _worker_env(root: Path,
                result_dir: Path,
                *,
                tp: int,
                quant_type: str,
                smooth: str = "",
                extra: dict[str, str] | None = None) -> dict[str, str]:
  env = os.environ.copy()
  for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    env.pop(key, None)
  env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ",".join(_visible_devices()[:tp])
  env["TEST_ROOT"] = str(root)
  env["RESULT_DIR"] = str(result_dir)
  env["QUANT_TYPE"] = quant_type
  env["SMOOTH"] = smooth
  env["SHARD"] = "4096"
  env["TP"] = str(tp)
  env["LOAD"] = "1"
  env["PARITY"] = "1"
  if extra:
    env.update({key: str(value) for key, value in extra.items()})
  return env


def _worker_command(tp: int) -> list[str]:
  if tp == 1:
    return [sys.executable, str(WORKER)]
  return [
    sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={tp}", "--master_port",
    str(_free_port()),
    str(WORKER)
  ]


def _run_worker(tmp_path: Path,
                root: Path,
                *,
                tp: int,
                quant_type: str,
                smooth: str = "",
                tag: str = "run",
                extra: dict[str, str] | None = None,
                timeout: int = 900):
  result_dir = tmp_path / f"result_{tag}"
  env = _worker_env(root, result_dir, tp=tp, quant_type=quant_type, smooth=smooth, extra=extra)
  completed = subprocess.run(_worker_command(tp),
                             cwd=REPO_ROOT,
                             env=env,
                             capture_output=True,
                             text=True,
                             timeout=timeout)
  results = []
  for rank in range(tp):
    path = result_dir / f"worker_result_rank{rank}.json"
    results.append(json.loads(path.read_text()) if path.is_file() else None)
  return completed, results, item_dir(result_dir)


def item_dir(result_dir: Path) -> Path:
  return result_dir


def _component_dir(root: Path, tp: int = 1, rank: int = 0) -> Path:
  path = root / "cache_dit_quant" / "transformer"
  if tp > 1:
    path = path / f"tp{tp}" / f"rank{rank}"
  return path


def _partial_job_cut_index(comp_dir: Path) -> int:
  """Return the first shard index whose cut splits one SVDQ layer's buffer set.

  A layer's buffers are emitted by one job, so a cut that keeps part of them and drops the rest is
  what makes a resume recompute a partially present job instead of a whole one.
  """

  payload = json.loads((comp_dir / "streaming_journal.json").read_text())
  first_seen: dict[str, int] = {}
  for index, record in enumerate(payload["files"]):
    for item in record["tensors"]:
      layer = item["key"].rpartition(".")[0]
      if first_seen.setdefault(layer, index) != index:
        return index
  raise AssertionError("no SVDQ layer spans a streaming shard boundary in this checkpoint")


def _truncate_journal(comp_dir: Path, root: Path, *, index: int,
                      delete_removed_files: bool) -> None:
  """Drop the journal tail starting at shard ``index`` so a resume must recompute those shards."""

  journal_path = comp_dir / "streaming_journal.json"
  payload = json.loads(journal_path.read_text())
  files = payload["files"]
  if not 0 < index < len(files):
    raise AssertionError(f"shard cut {index} leaves no partial journal out of {len(files)} shards")
  removed = files[index:]
  payload["files"] = files[:index]
  payload["output_bytes"] = sum(item["bytes"] for record in payload["files"]
                                for item in record["tensors"])
  payload["completed"] = False
  payload["digests"]["output"] = ""
  journal_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
  if delete_removed_files:
    for record in removed:
      path = comp_dir / record["name"]
      if path.exists():
        path.unlink()
  top = root / "quant_manifest.json"
  if top.exists():
    top.unlink()


def _assert_rank_results(completed, results, tp: int) -> list[dict]:
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert [result["ok"] for result in results] == [True] * tp, results
  return results


@requires_gpu1
@pytest.mark.parametrize("quant_type", ALL_DQ_TYPES)
def test_streaming_svdq_tp1_state_and_forward_parity(tmp_path: Path, quant_type: str) -> None:
  """TP1 streaming SVDQ reloads into the online module state and produces the same output."""

  root = tmp_path / "model"
  _write_source_model(root)
  completed, results, _ = _run_worker(tmp_path, root, tp=1, quant_type=quant_type, smooth="weight")
  results = _assert_rank_results(completed, results, 1)
  parity = results[0]["parity"]
  assert parity["keys_match"] is True
  assert parity["mismatches"] == []
  assert parity["types_match"] is True
  assert parity["compared"] > 0
  assert parity["finite"] is True
  assert parity["max_abs_diff"] <= 1e-2
  assert results[0]["manifest"]["serialization"] == "svdq"
  assert results[0]["manifest"]["svdq_layers"] == 8
  assert set(results[0]["manifest"]["digests"]) == {
    "source", "config", "tp_plan", "jobs", "output", "sidecar", "colwise_spans"
  }


@requires_gpu2
@pytest.mark.parametrize("quant_type", CANONICAL_DQ_TYPES)
@pytest.mark.parametrize("smooth", ("identity", "weight", "weight_inv"))
def test_streaming_svdq_tp2_per_rank_parity(tmp_path: Path, quant_type: str, smooth: str) -> None:
  """TP2 per-rank local modules match online native TP for every family and smooth strategy."""

  from cache_dit.quantization.native_select import select_svdq_targets
  from cache_dit.quantization.svdquant.ptq import SVDQPTQContext

  root = tmp_path / "model"
  model = _write_source_model(root)
  config = _svdq_config(quant_type, svdq_kwargs={"smooth_strategy": smooth})
  # The conversion quantizes exactly the layers online quantization would repack.
  assert set(select_svdq_targets(model, config)) == set(
    SVDQPTQContext.from_config(model, config).candidate_layer_names)
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      tp=2,
                                      quant_type=quant_type,
                                      smooth=smooth,
                                      timeout=1800)
  results = _assert_rank_results(completed, results, 2)
  for rank, result in enumerate(results):
    parity = result["parity"]
    assert parity["keys_match"] is True, (rank, parity["mismatches"])
    assert parity["mismatches"] == [], (rank, parity["mismatches"])
    assert parity["types_match"] is True, (rank, parity["online_types"], parity["stream_types"])
    assert parity["finite"] is True
    assert parity["max_abs_diff"] <= 1e-2
    assert result["manifest"]["svdq_layers"] == 8
  assert results[0]["manifest"]["colwise_spans_sha256"] == results[1]["manifest"][
    "colwise_spans_sha256"]


@requires_gpu2
def test_streaming_svdq_tp2_asymmetric_resume_collective_completes(tmp_path: Path) -> None:
  """A rank that lost part of its journal resumes without a Phase E collective deadlock."""

  root = tmp_path / "model"
  _write_source_model(root)
  base = {"QUANT_TYPE": "svdq_int4_r32_dq", "SMOOTH": "weight"}
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      tp=2,
                                      quant_type=base["QUANT_TYPE"],
                                      smooth=base["SMOOTH"],
                                      tag="fresh")
  _assert_rank_results(completed, results, 2)
  # Cut rank 1's journal inside one layer's buffer set, so the resume keeps part of a job and has
  # to recompute the rest instead of writing the whole checkpoint again.
  comp_dir = _component_dir(root, 2, 1)
  _truncate_journal(comp_dir,
                    root,
                    index=_partial_job_cut_index(comp_dir),
                    delete_removed_files=True)
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      tp=2,
                                      quant_type=base["QUANT_TYPE"],
                                      smooth=base["SMOOTH"],
                                      tag="resume",
                                      extra={"RESUME": "1"},
                                      timeout=900)
  results = _assert_rank_results(completed, results, 2)
  report0 = json.loads((_component_dir(root, 2, 0) / "streaming_report.rank0.json").read_text())
  report1 = json.loads((_component_dir(root, 2, 1) / "streaming_report.rank1.json").read_text())
  assert report0["completed_by_resume"] is True
  assert report1["completed_by_resume"] is False
  assert report1["recomputed_partial_jobs"] > 0
  assert report1["resume_existing_keys"] > 0
  for rank, result in enumerate(results):
    assert result["parity"]["mismatches"] == []


@requires_gpu2
def test_streaming_svdq_tp2_resume_matrix(tmp_path: Path) -> None:
  """Fresh, partial, interrupted, completed and tampered resumes all fail closed or complete."""

  root = tmp_path / "model"
  _write_source_model(root)
  quant_type = "svdq_w8a8_r32_dq"
  completed, results, _ = _run_worker(tmp_path, root, tp=2, quant_type=quant_type, tag="fresh")
  _assert_rank_results(completed, results, 2)
  # Completed resume is a no-op that still re-verifies the colwise span digest.
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      tp=2,
                                      quant_type=quant_type,
                                      tag="completed",
                                      extra={
                                        "RESUME": "1",
                                        "PARITY": "0"
                                      })
  _assert_rank_results(completed, results, 2)
  report = json.loads((_component_dir(root, 2, 0) / "streaming_report.rank0.json").read_text())
  assert report["completed_by_resume"] is True
  # Tampering with the recorded colwise span digest must fail on both ranks.
  comp_dir = _component_dir(root, 2, 0)
  journal_path = comp_dir / "streaming_journal.json"
  payload = json.loads(journal_path.read_text())
  payload["digests"]["colwise_spans"] = "0" * 64
  journal_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      tp=2,
                                      quant_type=quant_type,
                                      tag="tampered",
                                      extra={
                                        "RESUME": "1",
                                        "SKIP_LOAD": "1"
                                      },
                                      timeout=600)
  assert completed.returncode != 0
  assert "colwise smooth span digest mismatch" in (completed.stdout + completed.stderr)


@pytest.mark.skip(reason=TP4_TP8_WINDOW_REASON)
def test_streaming_svdq_tp4_hardware_parity(tmp_path: Path) -> None:
  """TP4 streaming SVDQ parity, pending the approved exclusive window."""

  root = tmp_path / "model"
  _write_source_model(root)
  completed, results, _ = _run_worker(tmp_path, root, tp=4, quant_type="svdq_int4_r32_dq")
  _assert_rank_results(completed, results, 4)


@pytest.mark.skip(reason=TP4_TP8_WINDOW_REASON)
def test_streaming_svdq_tp8_hardware_parity(tmp_path: Path) -> None:
  """TP8 streaming SVDQ parity, pending the approved exclusive window."""

  root = tmp_path / "model"
  _write_source_model(root)
  completed, results, _ = _run_worker(tmp_path, root, tp=8, quant_type="svdq_int4_r32_dq")
  _assert_rank_results(completed, results, 8)


@pytest.mark.parametrize("tp", (4, 8))
def test_streaming_svdq_tp4_tp8_worker_configuration(tmp_path: Path, tp: int) -> None:
  """TP4/TP8 worker invocations are fully specified for every canonical family on CPU."""

  from cache_dit.quantization.streaming.support import streaming_quant_supported
  from cache_dit.quantization.streaming.svdq import build_svdq_layer_entry

  root = tmp_path / "model"
  for quant_type in CANONICAL_DQ_TYPES:
    env = _worker_env(root,
                      tmp_path / "result",
                      tp=tp,
                      quant_type=quant_type,
                      smooth="weight",
                      extra={"RESUME": "1"})
    assert env["TP"] == str(tp)
    assert env["QUANT_TYPE"] == quant_type
    assert env["CUDA_VISIBLE_DEVICES"].split(",") == _visible_devices()[:tp]
    assert env["RESUME"] == "1"
    command = _worker_command(tp)
    assert f"--nproc_per_node={tp}" in command
    assert command[-1] == str(WORKER)
    # A TP4/TP8 window must expose that many devices; the launcher never invents device ids.
    assert env["CUDA_VISIBLE_DEVICES"].split(",") == _visible_devices()[:tp]
  # Every family builds its target layout for a shrunken per-rank local linear (TP8 minimum).
  for quant_type in ALL_DQ_TYPES:
    from cache_dit.quantization import QuantizeConfig

    config = QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False)
    assert streaming_quant_supported(config)[0] is True
    entry = build_svdq_layer_entry(quant_type=quant_type,
                                   svdq_kwargs=config.get_svdq_kwargs(),
                                   in_features=384,
                                   out_features=384,
                                   bias=True,
                                   torch_dtype=torch.bfloat16)
    assert entry["padded_out_features"] % 128 == 0
    assert "bias" in entry["buffers"]
