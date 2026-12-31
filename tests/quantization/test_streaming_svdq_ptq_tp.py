"""Real-GPU streaming SVDQ post-training acceptance: TP1/TP2 parity and TP4/TP8 code paths.

Every case here needs real SM120 devices and skips otherwise. The TP4/TP8 cases additionally need
an explicit exclusive-window opt-in, so a default run never claims four or eight GPUs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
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


def test_streaming_ptq_worker_converter_argv_and_env_helpers(tmp_path: Path) -> None:
  """The worker's argv/seed/sidecar helpers are pure and consistent on CPU."""

  from tests.quantization import _streaming_svdq_ptq_worker as worker

  root = tmp_path / "model"
  sidecar = tmp_path / "sidecar a"
  argv = worker._converter_argv(root,
                                sidecar,
                                "svdq_w2a4_r32",
                                "cuda:0",
                                2,
                                resume=True,
                                shard="2048")
  assert "--resume" in argv
  assert "--streaming" in argv
  assert argv[argv.index("--parallel-config") + 1] == "tp=2"
  assert f"calibration_spans_path={sidecar}" in argv
  assert argv[argv.index("--quantize-config") +
              1] == ("svdq_w2a4_r32,backend=cache_dit,regional_quantize=false")

  single = worker._converter_argv(root,
                                  sidecar,
                                  "svdq_w2a4_r32",
                                  "cuda:0",
                                  1,
                                  resume=False,
                                  shard="4096")
  assert "--resume" not in single and "--parallel-config" not in single
  assert worker._online_svdq_kwargs(sidecar)["calibration_spans_path"] == str(sidecar)
  assert f"calibration_spans_path={sidecar}" in argv

  assert worker._input_seed_from_env({}) == worker.INPUT_SEED
  assert worker._input_seed_from_env({"CALIBRATION_INPUT_SEED": ""}) == worker.INPUT_SEED
  assert worker._input_seed_from_env({"CALIBRATION_INPUT_SEED": "424242"}) == 424242


def _cut_partial_journals(root: Path, tp: int = 2) -> None:
  from cache_dit.quantization.streaming.journal import StreamingJournal
  from tests.quantization.test_streaming_svdq_tp import (
    _partial_job_cut_index,
    _truncate_journal,
  )

  for rank in range(tp):
    comp_dir = root / "cache_dit_quant" / "transformer" / f"tp{tp}" / f"rank{rank}"
    _truncate_journal(comp_dir,
                      root,
                      index=_partial_job_cut_index(comp_dir),
                      delete_removed_files=True)
    journal = StreamingJournal.load(comp_dir)
    assert journal is not None and not journal.completed
    assert len(journal.existing_keys()) > 0


@requires_gpu2
def test_streaming_ptq_tp2_resume_with_same_sidecar_matches_fresh(tmp_path: Path) -> None:
  """Partial TP2 conversion resumed with sidecar A matches uninterrupted sidecar A tensor for
  tensor."""

  from safetensors.torch import load_file

  root = tmp_path / "model"
  _write_source_model(root)
  sidecar_a = tmp_path / "sidecar_a"
  completed, results = _run_worker(tmp_path,
                                   root,
                                   sidecar_a,
                                   tp=2,
                                   quant_type="svdq_w2a4_r32",
                                   tag="fresh_a",
                                   extra={
                                     "PRODUCE": "1",
                                     "RESUME": "0",
                                     "SHARD": "2048",
                                     "SAVE_STATE": "1",
                                   })
  results = _assert_rank_results(completed, results, 2)
  digest_a = results[0]["sidecar_digest"]
  reference_states = []
  for rank in range(2):
    assert results[rank]["manifest"]["sidecar_sha256"] == digest_a
    assert results[rank]["parity"]["mismatches"] == []
    reference_states.append(
      load_file(str(tmp_path / "result_fresh_a" / f"loaded_state_rank{rank}.safetensors")))

  resumed_root = tmp_path / "model_resumed_a"
  shutil.copytree(root, resumed_root)
  _cut_partial_journals(resumed_root, tp=2)
  completed, results = _run_worker(tmp_path,
                                   resumed_root,
                                   sidecar_a,
                                   tp=2,
                                   quant_type="svdq_w2a4_r32",
                                   tag="resume_a",
                                   extra={
                                     "PRODUCE": "0",
                                     "RESUME": "1",
                                     "SHARD": "2048",
                                     "SAVE_STATE": "1",
                                   },
                                   timeout=900)
  results = _assert_rank_results(completed, results, 2)
  for rank in range(2):
    assert results[rank]["sidecar_digest"] == digest_a
    assert results[rank]["manifest"]["sidecar_sha256"] == digest_a
    assert results[rank]["parity"]["mismatches"] == []
    assert results[rank]["parity"]["max_abs_diff"] <= 1e-2
    resumed_state = load_file(
      str(tmp_path / "result_resume_a" / f"loaded_state_rank{rank}.safetensors"))
    assert set(resumed_state) == set(reference_states[rank])
    for key, tensor in reference_states[rank].items():
      assert torch.equal(tensor, resumed_state[key]), (rank, key)


@requires_gpu2
def test_streaming_ptq_tp2_resume_rejects_a_swapped_sidecar(tmp_path: Path) -> None:
  """`cache-dit-convert --resume` with a different-content sidecar fails closed without hanging."""

  from cache_dit.quantization.svdquant.calibration_spans import (
    load_svdq_calibration_spans_manifest,
    load_svdq_sidecar_spans,
  )

  root = tmp_path / "model"
  _write_source_model(root)
  sidecar_a = tmp_path / "sidecar_a"
  completed, results = _run_worker(tmp_path,
                                   root,
                                   sidecar_a,
                                   tp=2,
                                   quant_type="svdq_w2a4_r32",
                                   tag="base_a",
                                   extra={
                                     "PRODUCE": "1",
                                     "RESUME": "0",
                                     "SHARD": "2048",
                                   })
  results = _assert_rank_results(completed, results, 2)
  digest_a = results[0]["sidecar_digest"]

  # Sidecar B is calibrated on genuinely different activation batches, so its span values,
  # rank-file hashes and manifest content digest all differ while provenance stays compatible.
  other_sidecar = tmp_path / "sidecar_b"
  completed, results_b = _run_worker(tmp_path,
                                     root,
                                     other_sidecar,
                                     tp=2,
                                     quant_type="svdq_w2a4_r32",
                                     tag="produce_b",
                                     extra={
                                       "PRODUCE": "1",
                                       "SKIP_CONVERT": "1",
                                       "VERIFY": "0",
                                       "CALIBRATION_INPUT_SEED": "424242",
                                     })
  results_b = _assert_rank_results(completed, results_b, 2)
  digest_b = results_b[0]["sidecar_digest"]
  assert digest_b != digest_a
  assert results_b[1]["sidecar_digest"] == digest_b

  # Sidecar B is self-consistently valid on disk for every rank.
  manifest_b = load_svdq_calibration_spans_manifest(other_sidecar)
  assert manifest_b["tp_path"] == "native" and manifest_b["tp_size"] == 2
  for rank in range(2):
    spans_b = load_svdq_sidecar_spans(other_sidecar, tp_rank=rank)
    assert spans_b and manifest_b["rank_files"][str(rank)]

  swapped_root = tmp_path / "model_swapped"
  shutil.copytree(root, swapped_root)
  _cut_partial_journals(swapped_root, tp=2)
  completed, results = _run_worker(tmp_path,
                                   swapped_root,
                                   other_sidecar,
                                   tp=2,
                                   quant_type="svdq_w2a4_r32",
                                   tag="swapped_resume",
                                   extra={
                                     "PRODUCE": "0",
                                     "RESUME": "1",
                                     "SHARD": "2048",
                                   },
                                   timeout=300)
  assert completed.returncode != 0, "swapped-sidecar --resume unexpectedly succeeded"
  error_text = completed.stdout + "\n" + completed.stderr
  for result in results:
    if result is not None:
      assert result.get("ok") is not True
      error_text += "\n" + str(result.get("error", ""))
  lowered = error_text.lower()
  assert "sidecar" in lowered
  assert "mismatch" in lowered or "digest" in lowered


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
