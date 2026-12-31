"""Real-GPU streaming SVDQ post-training acceptance: TP1/TP2 parity and TP4/TP8 code paths.

Every case here needs real SM120 devices and skips otherwise. The TP4/TP8 cases additionally need
an explicit exclusive-window opt-in, so a default run never claims four or eight GPUs.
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

from tests.quantization.test_streaming_svdq import _write_source_model

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER = REPO_ROOT / "tests" / "quantization" / "_streaming_svdq_ptq_worker.py"
VISIBLE_ENV = "CACHE_DIT_SVDQ_PTQ_CUDA_VISIBLE_DEVICES"
HARDWARE_WINDOW_ENV = "CACHE_DIT_SVDQ_TP_HARDWARE_WINDOW"
TP4_TP8_WINDOW_REASON = ("TP4/TP8 streaming SVDQ runs need an explicit user-approved exclusive "
                         f"multi-GPU window; set {HARDWARE_WINDOW_ENV}=1 in that window")

PTQ_FAMILIES = (
  "svdq_int4_r32",
  "svdq_nvfp4_r32",
  "svdq_fp8_r32",
  "svdq_w4a8_r32",
  "svdq_w6a6_r32",
  "svdq_w1a4_r32",
  "svdq_w2a4_r32",
  "svdq_w3a4_r32",
)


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
                                   reason="streaming SVDQ PTQ needs one sm120 GPU")
requires_gpu2 = pytest.mark.skipif(not _gpu_available(2),
                                   reason="streaming SVDQ PTQ TP2 needs two sm120 GPUs")
requires_hardware_window = pytest.mark.skipif(os.environ.get(HARDWARE_WINDOW_ENV) != "1",
                                              reason=TP4_TP8_WINDOW_REASON)


def _free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return int(sock.getsockname()[1])


def _worker_command(tp: int) -> list[str]:
  if tp == 1:
    return [sys.executable, str(WORKER)]
  return [
    sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={tp}", "--master_port",
    str(_free_port()),
    str(WORKER)
  ]


def _worker_env(root: Path,
                result_dir: Path,
                sidecar_dir: Path,
                *,
                tp: int,
                quant_type: str,
                extra: dict[str, str] | None = None) -> dict[str, str]:
  env = os.environ.copy()
  for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    env.pop(key, None)
  env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ",".join(_visible_devices()[:tp])
  env["TEST_ROOT"] = str(root)
  env["RESULT_DIR"] = str(result_dir)
  env["SIDECAR_DIR"] = str(sidecar_dir)
  env["QUANT_TYPE"] = quant_type
  env["PRODUCE"] = "1"
  env["SHARD"] = "4096"
  env["TP"] = str(tp)
  if extra:
    env.update({key: str(value) for key, value in extra.items()})
  return env


def _run_worker(tmp_path: Path,
                root: Path,
                sidecar_dir: Path,
                *,
                tp: int,
                quant_type: str,
                tag: str = "run",
                extra: dict[str, str] | None = None,
                timeout: int = 1800):
  result_dir = tmp_path / f"result_{tag}"
  env = _worker_env(root, result_dir, sidecar_dir, tp=tp, quant_type=quant_type, extra=extra)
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
  return completed, results


def _assert_rank_results(completed, results, tp: int) -> list[dict]:
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert all(result is not None for result in results), results
  assert [result["ok"] for result in results] == [True] * tp, results
  return results


@requires_gpu1
@pytest.mark.parametrize("quant_type", PTQ_FAMILIES)
def test_streaming_ptq_tp1_parity_with_online_sidecar_quantization(tmp_path: Path,
                                                                   quant_type: str) -> None:
  """A TP1 streamed PTQ checkpoint matches the online quantization from the same sidecar."""

  root = tmp_path / "model"
  _write_source_model(root)
  completed, results = _run_worker(tmp_path,
                                   root,
                                   tmp_path / "sidecar",
                                   tp=1,
                                   quant_type=quant_type)
  results = _assert_rank_results(completed, results, 1)
  parity = results[0]["parity"]
  assert parity["keys_match"] is True
  assert parity["mismatches"] == []
  assert parity["types_match"] is True
  assert parity["compared"] > 0
  assert parity["finite"] is True
  assert parity["max_abs_diff"] <= 1e-2
  manifest = results[0]["manifest"]
  assert manifest["serialization"] == "svdq"
  assert manifest["svdq_layers"] == 8
  assert manifest["sidecar_sha256"] == results[0]["sidecar_digest"]
  assert "calibration_spans_path" not in manifest["resolved_svdq_kwargs"]
  assert manifest["digests"] == [
    "colwise_spans", "config", "jobs", "output", "sidecar", "source", "tp_plan"
  ]


@requires_gpu2
@pytest.mark.parametrize("quant_type", PTQ_FAMILIES)
def test_streaming_ptq_tp2_per_rank_parity(tmp_path: Path, quant_type: str) -> None:
  """Two-rank streamed PTQ matches online native TP quantization rank by rank."""

  root = tmp_path / "model"
  _write_source_model(root)
  completed, results = _run_worker(tmp_path,
                                   root,
                                   tmp_path / "sidecar",
                                   tp=2,
                                   quant_type=quant_type)
  results = _assert_rank_results(completed, results, 2)
  for rank, result in enumerate(results):
    parity = result["parity"]
    assert parity["keys_match"] is True, (rank, parity["mismatches"])
    assert parity["mismatches"] == [], (rank, parity["mismatches"])
    assert parity["types_match"] is True, (rank, parity["online_types"], parity["stream_types"])
    assert parity["finite"] is True
    assert parity["max_abs_diff"] <= 1e-2
    assert result["manifest"]["svdq_layers"] == 8
    assert result["manifest"]["sidecar_sha256"] == result["sidecar_digest"]
  assert results[0]["manifest"]["colwise_spans_sha256"] == results[1]["manifest"][
    "colwise_spans_sha256"]


@requires_gpu2
def test_streaming_ptq_tp2_resume_rejects_a_swapped_sidecar(tmp_path: Path) -> None:
  """Resuming against another calibration sidecar fails before per-tensor recomputation."""

  root = tmp_path / "model"
  _write_source_model(root)
  sidecar_dir = tmp_path / "sidecar"
  completed, results = _run_worker(tmp_path,
                                   root,
                                   sidecar_dir,
                                   tp=2,
                                   quant_type="svdq_w2a4_r32",
                                   extra={"PRODUCE": "1"})
  _assert_rank_results(completed, results, 2)

  # A sidecar built from other calibration work has another content digest.
  other_sidecar = tmp_path / "other-sidecar"
  completed, results = _run_worker(tmp_path,
                                   root,
                                   other_sidecar,
                                   tp=2,
                                   quant_type="svdq_w2a4_r32",
                                   tag="other",
                                   extra={
                                     "PRODUCE": "1",
                                     "SKIP_CONVERT": "1"
                                   })
  _assert_rank_results(completed, results, 2)
  assert results[0]["sidecar_digest"] != json.loads(
    (tmp_path / "result_run" / "worker_result_rank0.json").read_text())["sidecar_digest"]

  # Swapping the sidecar on resume is rejected with the journal digest message.
  from cache_dit.quantization.streaming.journal import StreamingJournal
  from cache_dit.quantization.serialization import component_checkpoint_dir

  for rank in range(2):
    component_dir = component_checkpoint_dir(root, "transformer", 2, rank)
    journal = StreamingJournal.load(component_dir)
    assert journal is not None
    assert journal.digests["sidecar"]
    assert journal.digests["sidecar"] != results[rank]["sidecar_digest"]
    with pytest.raises(ValueError, match="Resume sidecar mismatch"):
      journal.validate_resume(
        component_dir,
        component="transformer",
        tp_size=2,
        tp_rank=rank,
        shard_size_bytes=int(os.environ.get("SHARD", "4096")),
        digests=journal.digests,
        target_specs=_target_specs(component_dir),
        expected_sidecar_digest=results[rank]["sidecar_digest"],
        expected_colwise_spans_digest=journal.digests["colwise_spans"],
      )


def _target_specs(component_dir: Path) -> dict:
  from cache_dit.quantization.streaming.journal import read_json_strict

  index = read_json_strict(component_dir / "streaming_index.json", "streaming index")
  return {
    record["key"]: record
    for file_entry in index["files"]
    for record in file_entry.get("tensors", [])
  }


@requires_hardware_window
@pytest.mark.parametrize("tp", (4, 8))
def test_streaming_ptq_high_degree_tp_code_path(tmp_path: Path, tp: int) -> None:
  """TP4/TP8 streamed PTQ runs, in an approved exclusive window only."""

  if len(_visible_devices()) < tp:
    pytest.skip(f"needs {tp} visible devices for the TP{tp} window")

  root = tmp_path / "model"
  _write_source_model(root)
  completed, results = _run_worker(tmp_path,
                                   root,
                                   tmp_path / "sidecar",
                                   tp=tp,
                                   quant_type="svdq_w2a4_r32",
                                   timeout=3600)
  results = _assert_rank_results(completed, results, tp)
  for rank, result in enumerate(results):
    parity = result["parity"]
    assert parity["mismatches"] == [], (rank, parity["mismatches"])
    assert parity["types_match"] is True
    assert parity["finite"] is True
