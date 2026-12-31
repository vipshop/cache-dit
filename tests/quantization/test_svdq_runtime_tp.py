"""Full-family SVDQ runtime TP matrix: native zero-DTensor TP and legacy DTensor TP.

Every case runs through the public `cache_dit.quantize` / `cache_dit.load` / `load_svdq`
entry points on a real GPU process group, and the worker records the quantized-vs-BF16
rel-L2, cosine, save/load forward equality and the cross-rank `smooth_factor` invariant.
Cases are batched into one worker invocation per scenario group because process-group
start-up dominates the runtime.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKER = _REPO_ROOT / "tests" / "quantization" / "_svdq_runtime_tp_worker.py"

CANONICAL_FAMILIES = ("int4", "nvfp4", "fp8", "w4a8", "w6a6", "w1a4", "w2a4", "w3a4")

needs_svdq_gpu = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.device_count() < 1,
  reason="SVDQ runtime TP tests require a visible CUDA device",
)
needs_two_svdq_gpus = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.device_count() < 2
  or torch.cuda.get_device_capability()[0] < 12,
  reason="SVDQ runtime TP tests require two sm120 GPUs",
)


def _free_port() -> int:
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    return int(sock.getsockname()[1])


def _clear_results(out_dir: Path, world: int) -> None:
  """Drop stale per-rank result files so a retried launch never reads an old payload."""

  for rank in range(world):
    result_file = out_dir / f"rank{rank}.jsonl"
    if result_file.exists():
      result_file.unlink()


def _run_guarded(command: list[str],
                 env: dict[str, str],
                 timeout: int = 1200) -> subprocess.CompletedProcess:
  """Run one worker command in its own session, killing the whole group on timeout.

  :param command: Worker command line.
  :param env: Full environment for the worker.
  :param timeout: Seconds to wait before the worker counts as hung.
  :returns: The completed process, including captured stdout/stderr.
  :raises AssertionError: If the worker outlives `timeout`.
  """

  proc = subprocess.Popen(command,
                          cwd=_REPO_ROOT,
                          env=env,
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,
                          text=True,
                          start_new_session=True)
  try:
    stdout, stderr = proc.communicate(timeout=timeout)
  except subprocess.TimeoutExpired:
    try:
      os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
      pass
    stdout, stderr = proc.communicate()
    raise AssertionError(f"Worker timed out after {timeout}s: {' '.join(command)}\n"
                         f"stdout tail:\n{stdout[-2000:]}\nstderr tail:\n{stderr[-2000:]}")
  return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def _launch_worker(tmp_path: Path, cases: list[dict], world: int, tag: str) -> dict:
  out_dir = tmp_path / f"{tag}_results"
  out_dir.mkdir(parents=True, exist_ok=True)
  save_root = tmp_path / f"{tag}_checkpoints"
  save_root.mkdir(parents=True, exist_ok=True)
  prepared = []
  for index, case in enumerate(cases):
    payload = dict(case)
    payload["save_dir"] = str(save_root / f"case{index}")
    prepared.append(payload)
  spec_path = tmp_path / f"{tag}_spec.json"
  spec_path.write_text(json.dumps({"cases": prepared, "out_dir": str(out_dir)}), encoding="utf-8")
  env = os.environ.copy()
  env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
  env["CACHE_DIT_SVDQ_TP_SPEC"] = str(spec_path)
  env["RANK"] = "0"
  env["WORLD_SIZE"] = str(world)
  torchrun = None
  if world > 1:
    visible = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES", "0,1")
    if len([device for device in visible.split(",") if device.strip()]) < world:
      pytest.skip(f"SVDQ TP matrix requires {world} visible devices.")
    torchrun = Path(sys.executable).with_name("torchrun")
    if not torchrun.is_file():
      pytest.skip("The current interpreter's torchrun binary is unavailable.")
    env["CUDA_VISIBLE_DEVICES"] = visible
  else:
    env["CUDA_VISIBLE_DEVICES"] = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES_SINGLE",
                                            "0")
  attempts = 4 if world > 1 else 1
  for attempt in range(attempts):
    _clear_results(out_dir, world)
    if world > 1:
      # A fresh port per attempt keeps a busy rendezvous port from failing the whole batch.
      command = [
        str(torchrun), f"--nproc_per_node={world}", f"--master_port={_free_port()}",
        str(_WORKER)
      ]
    else:
      command = [sys.executable, str(_WORKER)]
    completed = _run_guarded(command, env)
    if completed.returncode == 0 or attempt == attempts - 1:
      break
    if "EADDRINUSE" not in completed.stderr + completed.stdout:
      break
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  results: dict[str, dict[int, dict]] = {}
  for rank in range(world):
    result_file = out_dir / f"rank{rank}.jsonl"
    assert result_file.is_file(), f"rank {rank} wrote no results: {completed.stderr[-2000:]}"
    for line in result_file.read_text(encoding="utf-8").splitlines():
      payload = json.loads(line)
      results.setdefault(payload["name"], {})[rank] = payload
  failures = [
    f"{name} rank {rank}: {payload.get('error')}\n{payload.get('traceback', '')}"
    for name, per_rank in results.items() for rank, payload in per_rank.items()
    if not payload.get("ok")
  ]
  assert not failures, "\n\n".join(failures)
  return results


def _single_layer_case(name: str,
                       impl: str,
                       family: str,
                       *,
                       rank: int = 32,
                       mode: str = "dq",
                       smooth: str = "identity",
                       shard: str = "col",
                       in_features: int = 384,
                       out_features: int = 768,
                       bias: bool = True,
                       save: bool = False,
                       **extra) -> dict:
  case = {
    "name":
    name,
    "impl":
    impl,
    "family":
    family,
    "rank":
    rank,
    "mode":
    mode,
    "smooth":
    smooth,
    "layers": [{
      "name": "proj",
      "in": in_features,
      "out": out_features,
      "bias": bias,
      "shard": shard,
    }],
    "save":
    save,
  }
  case.update(extra)
  return case


def _assert_case(results: dict, case: dict, world: int, max_rel_l2: float,
                 min_cosine: float) -> None:
  name = case["name"]
  assert set(results[name]) == set(range(world)), (f"{name} rank set {sorted(results[name])} "
                                                   f"!= {list(range(world))}")
  for rank, payload in results[name].items():
    assert payload["finite"], f"{name} rank {rank} produced non-finite output"
    metrics = payload["metrics"]
    assert metrics["rel_l2"] <= max_rel_l2, (f"{name} rank {rank} rel_l2="
                                             f"{metrics['rel_l2']:.4f} > {max_rel_l2}")
    assert metrics["cosine"] >= min_cosine, (f"{name} rank {rank} cosine="
                                             f"{metrics['cosine']:.4f} < {min_cosine}")
    if case.get("save"):
      assert payload["load_forward_equal"], f"{name} rank {rank} save/load forward drifted"
      assert payload["load_state_specs"] == payload["quant_state_specs"], name


def _family_ranks() -> dict[str, int]:
  """Rotate legal ranks across families so rank 0 and boundary ranks stay covered."""

  return {
    "int4": 64,
    "nvfp4": 32,
    "fp8": 128,
    "w4a8": 0,
    "w6a6": 128,
    "w1a4": 128,
    "w2a4": 64,
    "w3a4": 64,
  }


@needs_svdq_gpu
def test_svdq_runtime_tp1_all_families(tmp_path: Path) -> None:
  """TP1: every canonical family plus the alias spellings quantize, save and reload exactly."""

  cases = []
  ranks = _family_ranks()
  for family in CANONICAL_FAMILIES + ("w8a8", "fp6"):
    rank = ranks.get(family, 32)
    for smooth, mode in (("identity", "dq"), ("weight", "dq"), ("weight_inv", "dq"), ("activation",
                                                                                      "ptq")):
      cases.append(
        _single_layer_case(f"tp1-{family}-{smooth}",
                           "plain",
                           family,
                           rank=rank,
                           mode=mode,
                           smooth=smooth,
                           shard="rep",
                           save=True))
  cases.append(
    _single_layer_case("tp1-w3a4-stages3",
                       "plain",
                       "w3a4",
                       smooth="weight",
                       shard="rep",
                       save=True,
                       svdq_kwargs={"packed_a4_stages": 3}))
  # Boundary ranks 256 (w2a4) and 512 (w1a4) need a square 768x768 layer so the rank fits both
  # dimensions; they are covered here rather than inside the TP2 matrix whose shards halve K.
  for family, rank in (("w1a4", 512), ("w2a4", 256)):
    cases.append(
      _single_layer_case(f"tp1-{family}-r{rank}",
                         "plain",
                         family,
                         rank=rank,
                         smooth="weight",
                         shard="rep",
                         in_features=768,
                         out_features=768,
                         save=True))
  results = _launch_worker(tmp_path, cases, world=1, tag="tp1")
  for case in cases:
    _assert_case(results, case, 1, max_rel_l2=0.55, min_cosine=0.85)


@needs_svdq_gpu
def test_svdq_runtime_tp1_alias_cross_load(tmp_path: Path) -> None:
  """Checkpoints saved under one spelling load under the other spelling of the same family."""

  cases = []
  for save_family, load_family in (("w8a8", "fp8"), ("fp8", "w8a8"), ("fp6", "w6a6"), ("w6a6",
                                                                                       "fp6")):
    save_type = f"svdq_{save_family}_r32_dq"
    cases.append(
      _single_layer_case(f"alias-{save_family}-to-{load_family}",
                         "plain",
                         save_family,
                         quant_type=save_type,
                         load_quant_type=f"svdq_{load_family}_r32_dq",
                         smooth="weight",
                         shard="rep",
                         save=True))
  results = _launch_worker(tmp_path, cases, world=1, tag="alias")
  for case in cases:
    _assert_case(results, case, 1, max_rel_l2=0.55, min_cosine=0.85)


@needs_svdq_gpu
def test_svdq_runtime_tp1_root_linear_and_exclude_layers(tmp_path: Path) -> None:
  cases = [
    _single_layer_case("tp1-root-w3a4",
                       "plain",
                       "w3a4",
                       smooth="weight",
                       shard="rep",
                       in_features=384,
                       out_features=384,
                       save=True,
                       root=True),
    _single_layer_case("tp1-root-w1a4-r64",
                       "plain",
                       "w1a4",
                       rank=64,
                       smooth="weight",
                       shard="rep",
                       in_features=384,
                       out_features=384,
                       save=True,
                       root=True),
  ]
  results = _launch_worker(tmp_path, cases, world=1, tag="root")
  root_gates = {"tp1-root-w3a4": (0.25, 0.97), "tp1-root-w1a4-r64": (0.45, 0.88)}
  for case in cases:
    max_rel_l2, min_cosine = root_gates[case["name"]]
    _assert_case(results, case, 1, max_rel_l2=max_rel_l2, min_cosine=min_cosine)

  failure = _launch_worker_failure(
    tmp_path,
    [
      _single_layer_case("tp1-all-excluded",
                         "plain",
                         "w1a4",
                         rank=64,
                         smooth="weight",
                         shard="rep",
                         in_features=384,
                         out_features=384,
                         exclude_layers=["proj"])
    ],
    world=1,
    tag="exclude",
  )
  assert "quantizable Linear layers" in failure or "no observed layers" in failure


def _launch_worker_failure(tmp_path: Path, cases: list[dict], world: int, tag: str) -> str:
  """Run one worker batch whose cases are expected to fail and return the per-rank errors."""

  out_dir = tmp_path / f"{tag}_results"
  out_dir.mkdir(parents=True, exist_ok=True)
  prepared = []
  for index, case in enumerate(cases):
    payload = dict(case)
    payload["save_dir"] = str(tmp_path / f"{tag}_checkpoints" / f"case{index}")
    prepared.append(payload)
  spec_path = tmp_path / f"{tag}_spec.json"
  spec_path.write_text(json.dumps({"cases": prepared, "out_dir": str(out_dir)}), encoding="utf-8")
  env = os.environ.copy()
  env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
  env["CACHE_DIT_SVDQ_TP_SPEC"] = str(spec_path)
  env["RANK"] = "0"
  env["WORLD_SIZE"] = str(world)
  if world > 1:
    visible = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES", "0,1")
    if len([device for device in visible.split(",") if device.strip()]) < world:
      pytest.skip(f"SVDQ TP matrix requires {world} visible devices.")
    torchrun = Path(sys.executable).with_name("torchrun")
    if not torchrun.is_file():
      pytest.skip("The current interpreter's torchrun binary is unavailable.")
    env["CUDA_VISIBLE_DEVICES"] = visible
  else:
    env["CUDA_VISIBLE_DEVICES"] = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES_SINGLE",
                                            "0")
  attempts = 4 if world > 1 else 1
  for attempt in range(attempts):
    _clear_results(out_dir, world)
    if world > 1:
      command = [
        str(torchrun), f"--nproc_per_node={world}", f"--master_port={_free_port()}",
        str(_WORKER)
      ]
    else:
      command = [sys.executable, str(_WORKER)]
    completed = _run_guarded(command, env)
    if completed.returncode == 0 or attempt == attempts - 1:
      break
    if "EADDRINUSE" not in completed.stderr + completed.stdout:
      break
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  errors = []
  for rank in range(world):
    for line in (out_dir / f"rank{rank}.jsonl").read_text(encoding="utf-8").splitlines():
      payload = json.loads(line)
      if not payload.get("ok"):
        errors.append(str(payload.get("error", "")))
  return "\n".join(errors)


@needs_two_svdq_gpus
@pytest.mark.parametrize("impl", ["native", "legacy"])
@pytest.mark.parametrize("shard", ["col", "row"])
def test_svdq_runtime_tp2_all_families(tmp_path: Path, impl: str, shard: str) -> None:
  """TP2: all 8 canonical families under both TP implementations, colwise and rowwise."""

  cases = []
  ranks = _family_ranks()
  for family in CANONICAL_FAMILIES:
    for smooth, mode in (("identity", "dq"), ("weight", "dq"), ("weight_inv", "dq"), ("activation",
                                                                                      "ptq")):
      bias = not (family in ("w4a8", "w3a4") and smooth == "weight_inv")
      cases.append(
        _single_layer_case(f"{impl}-{family}-{shard}-{smooth}",
                           impl,
                           family,
                           rank=ranks[family],
                           mode=mode,
                           smooth=smooth,
                           shard=shard,
                           bias=bias,
                           save=True))
  results = _launch_worker(tmp_path, cases, world=2, tag=f"{impl}-{shard}")
  for case in cases:
    _assert_case(results, case, 2, max_rel_l2=0.55, min_cosine=0.85)
    if shard == "col" and case["smooth"] != "identity":
      for rank in (0, 1):
        entry = results[case["name"]][rank]["smooth"]["proj"]
        assert entry["smooth_equal"], f"{case['name']} rank {rank} smooth factor differs"
        assert entry["local_spans_differ"], f"{case['name']} rank {rank} spans are identical"
        assert not entry["smooth_is_identity"], f"{case['name']} rank {rank} smooth is identity"
        # Only the W4A4 runtime carries `smooth_factor_orig`; where it exists it must replicate.
        if case["family"] in ("int4", "nvfp4"):
          assert entry["smooth_orig_equal"], (
            f"{case['name']} rank {rank} smooth_factor_orig differs across ranks")
        else:
          assert entry.get("smooth_orig_equal", True)


@needs_two_svdq_gpus
@pytest.mark.parametrize("impl", ["native", "legacy"])
def test_svdq_runtime_tp2_chain_padding_and_filters(tmp_path: Path, impl: str) -> None:
  """Two-layer col→row chains, padding dims, replicated colwise output, exclude_layers and
  filter_fn."""

  chain_layers = [{
    "name": "col",
    "in": 320,
    "out": 704,
    "bias": False,
    "shard": "col",
  }, {
    "name": "row",
    "in": 704,
    "out": 400,
    "bias": True,
    "shard": "row",
  }]
  cases = [
    {
      "name": f"{impl}-chain-nvfp4-r32",
      "impl": impl,
      "family": "nvfp4",
      "rank": 32,
      "mode": "dq",
      "smooth": "weight",
      "layers": chain_layers,
      "save": True,
    },
    {
      "name": f"{impl}-chain-ptq-w3a4-r128",
      "impl": impl,
      "family": "w3a4",
      "rank": 128,
      "mode": "ptq",
      "smooth": "activation",
      "layers": chain_layers,
      "save": True,
    },
    {
      "name":
      f"{impl}-col-outrep-w2a4-r0",
      "impl":
      impl,
      "family":
      "w2a4",
      "rank":
      0,
      "mode":
      "dq",
      "smooth":
      "weight",
      "layers": [{
        "name": "proj",
        "in": 320,
        "out": 512,
        "bias": True,
        "shard": "col",
        "output_replicate": True,
      }],
      "save":
      True,
    },
    {
      "name": f"{impl}-excluded-col-w4a8-r128",
      "impl": impl,
      "family": "w4a8",
      "rank": 128,
      "mode": "dq",
      "smooth": "weight",
      "layers": chain_layers,
      "exclude_layers": ["col"],
    },
    {
      "name": f"{impl}-filtered-col-w6a6-r32",
      "impl": impl,
      "family": "w6a6",
      "rank": 32,
      "mode": "dq",
      "smooth": "weight",
      "layers": chain_layers,
      "filter_keep": ["row"],
    },
  ]
  results = _launch_worker(tmp_path, cases, world=2, tag=f"{impl}-chain")
  for case in cases:
    _assert_case(results, case, 2, max_rel_l2=0.95, min_cosine=0.4)


@needs_two_svdq_gpus
@pytest.mark.parametrize("family", CANONICAL_FAMILIES)
def test_svdq_runtime_tp2_native_baked_local_checkpoints(tmp_path: Path, family: str) -> None:
  """Every family roundtrips its per-rank baked local checkpoint plus TP plan replay."""

  cases = []
  for smooth, mode in (("weight", "dq"), ("activation", "ptq")):
    cases.append(
      _single_layer_case(f"baked-{family}-{smooth}",
                         "native",
                         family,
                         mode=mode,
                         smooth=smooth,
                         shard="row",
                         in_features=384,
                         out_features=704,
                         baked=True))
  results = _launch_worker(tmp_path, cases, world=2, tag=f"baked-{family}")
  for case in cases:
    _assert_case(results, case, 2, max_rel_l2=0.95, min_cosine=0.4)
    for rank in (0, 1):
      payload = results[case["name"]][rank]
      assert payload["load_forward_equal"], f"{case['name']} rank {rank} baked load drifted"
      assert payload["load_state_specs"] == payload["quant_state_specs"]


@needs_two_svdq_gpus
def test_svdq_runtime_tp2_baked_colwise_local_checkpoints(tmp_path: Path) -> None:
  """Baked colwise per-rank checkpoints keep local padded shards without any gather."""

  cases = [
    _single_layer_case(f"baked-col-{family}",
                       "native",
                       family,
                       smooth="weight",
                       shard="col",
                       in_features=320,
                       out_features=704,
                       baked=True) for family in ("fp8", "fp6")
  ]
  results = _launch_worker(tmp_path, cases, world=2, tag="baked-col")
  for case in cases:
    _assert_case(results, case, 2, max_rel_l2=0.95, min_cosine=0.4)
    for rank in (0, 1):
      payload = results[case["name"]][rank]
      assert payload["load_forward_equal"], f"{case['name']} rank {rank} baked load drifted"


@needs_two_svdq_gpus
def test_svdq_runtime_tp2_keeps_tp1_accuracy(tmp_path: Path) -> None:
  """TP2 accuracy must not degrade against the TP1 reference for any family.

  The gate is the plan's §7.3 formula and is measured per run: every TP2 colwise and rowwise
  rank is compared against the TP1 (`shard="rep"`) reference quantized in the same session, and
  must satisfy `rel_l2 <= 1.05 * tp1_rel_l2`, `rel_l2 <= max(0.35, 1.1 * tp1_rel_l2)` and
  `cosine >= tp1_cosine - 0.005`. The numbers quoted in the PR description are the measured
  values of one real run, not constants of this test; the per-run table is printed as
  `SVDQ_TP_PARITY_JSON=` so it can be copied verbatim. Run with `-s` to capture it.
  """

  ranks = _family_ranks()
  tp1_cases = [
    _single_layer_case(f"parity-tp1-{family}",
                       "plain",
                       family,
                       rank=ranks[family],
                       smooth="weight",
                       shard="rep") for family in CANONICAL_FAMILIES
  ]
  tp1 = _launch_worker(tmp_path, tp1_cases, world=1, tag="parity-tp1")
  summary: dict[str, dict[str, float | int | str]] = {}
  for impl in ("native", "legacy"):
    for shard in ("col", "row"):
      tp2_cases = [
        _single_layer_case(f"parity-{impl}-{shard}-{family}",
                           impl,
                           family,
                           rank=ranks[family],
                           smooth="weight",
                           shard=shard) for family in CANONICAL_FAMILIES
      ]
      tp2 = _launch_worker(tmp_path, tp2_cases, world=2, tag=f"parity-{impl}-{shard}")
      for family in CANONICAL_FAMILIES:
        reference = tp1[f"parity-tp1-{family}"][0]["metrics"]
        rel_l2_by_rank: dict[int, float] = {}
        cosine_by_rank: dict[int, float] = {}
        for rank in (0, 1):
          payload = tp2[f"parity-{impl}-{shard}-{family}"][rank]
          assert payload["finite"], f"{impl} {shard} {family} rank {rank} is non-finite"
          metrics = payload["metrics"]
          rel_l2_by_rank[rank] = metrics["rel_l2"]
          cosine_by_rank[rank] = metrics["cosine"]
          assert metrics["rel_l2"] <= 1.05 * reference["rel_l2"], (
            f"{impl} {shard} {family} rank {rank} rel_l2 {metrics['rel_l2']:.4f} degraded from TP1 "
            f"{reference['rel_l2']:.4f}")
          assert metrics["rel_l2"] <= max(0.35, 1.1 * reference["rel_l2"]), (
            f"{impl} {shard} {family} rank {rank} rel_l2 {metrics['rel_l2']:.4f} exceeded "
            f"max(0.35, 1.1 * {reference['rel_l2']:.4f})")
          assert metrics["cosine"] >= reference["cosine"] - 0.005, (
            f"{impl} {shard} {family} rank {rank} cosine {metrics['cosine']:.4f} degraded from TP1 "
            f"{reference['cosine']:.4f}")
        summary[f"{impl}-{shard}-{family}"] = {
          "family": family,
          "impl": impl,
          "shard": shard,
          "rank": int(ranks[family]),
          "tp1_rel_l2": reference["rel_l2"],
          "tp1_cosine": reference["cosine"],
          "tp2_rel_l2_rank0": rel_l2_by_rank[0],
          "tp2_rel_l2_rank1": rel_l2_by_rank[1],
          "tp2_rel_l2": max(rel_l2_by_rank.values()),
          "tp2_cosine": min(cosine_by_rank.values()),
        }
  print("SVDQ_TP_PARITY_JSON=" + json.dumps(summary, sort_keys=True))


def _require_exclusive_tp_window(world: int) -> None:
  """Skip the TP4/TP8 matrix unless the caller granted an exclusive GPU window.

  :param world: TP degree the test would launch.
  :raises pytest.skip.Exception: When the opt-in window flag or the visible devices are missing.
  """

  if os.environ.get("CACHE_DIT_SVDQ_TP_EXCLUSIVE_WINDOW") != "1":
    pytest.skip("TP4/TP8 hardware runs require an explicit user-approved exclusive GPU window "
                "(CACHE_DIT_SVDQ_TP_EXCLUSIVE_WINDOW=1).")
  visible = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES", "0,1")
  if len([device for device in visible.split(",") if device.strip()]) < world:
    pytest.skip(f"SVDQ TP matrix requires {world} visible devices.")


@needs_svdq_gpu
@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("impl", ["native", "legacy"])
def test_svdq_runtime_tp_multi_degree_all_families(tmp_path: Path, world: int, impl: str) -> None:
  """TP4/TP8: every family under both TP implementations, colwise and rowwise.

  Both degrees only run inside a user-approved exclusive GPU window
  (`CACHE_DIT_SVDQ_TP_EXCLUSIVE_WINDOW=1`); the geometry keeps every family legal at rank 32 (`512 /
  8 = 64` and `768 / 8 = 96` local dimensions).
  """

  _require_exclusive_tp_window(world)
  cases = []
  for family in CANONICAL_FAMILIES:
    for shard in ("col", "row"):
      cases.append(
        _single_layer_case(f"tp{world}-{impl}-{family}-{shard}",
                           impl,
                           family,
                           rank=32,
                           smooth="weight",
                           shard=shard,
                           in_features=512,
                           out_features=768,
                           save=True))
  results = _launch_worker(tmp_path, cases, world=world, tag=f"tp{world}-{impl}")
  for case in cases:
    _assert_case(results, case, world, max_rel_l2=0.55, min_cosine=0.85)


@needs_two_svdq_gpus
@pytest.mark.parametrize("impl", ["native", "legacy"])
def test_svdq_runtime_tp2_alias_cross_load_and_edges(tmp_path: Path, impl: str) -> None:
  """TP2 alias cross-loads, W3A4 three-stage scales and bias-free layers stay byte-exact."""

  cases: list[dict] = []
  alias_cases: list[dict] = []
  for save_family, load_family in (("w8a8", "fp8"), ("fp8", "w8a8"), ("w6a6", "fp6"), ("fp6",
                                                                                       "w6a6")):
    for shard in ("col", "row"):
      alias_cases.append(
        _single_layer_case(f"{impl}-alias-{save_family}-to-{load_family}-{shard}",
                           impl,
                           save_family,
                           quant_type=f"svdq_{save_family}_r32_dq",
                           load_quant_type=f"svdq_{load_family}_r32_dq",
                           smooth="weight",
                           shard=shard,
                           save=True))
  cases += alias_cases

  stage3_cases = [
    _single_layer_case(f"{impl}-w3a4-s3-{shard}",
                       impl,
                       "w3a4",
                       smooth="weight",
                       shard=shard,
                       save=True,
                       svdq_kwargs={"packed_a4_stages": 3}) for shard in ("col", "row")
  ]
  cases += stage3_cases

  no_bias_cases = [
    _single_layer_case(f"{impl}-nobias-{family}-{shard}",
                       impl,
                       family,
                       smooth="weight",
                       shard=shard,
                       bias=False,
                       save=True) for family in ("int4", "fp8", "w1a4", "w2a4")
    for shard in ("col", "row")
  ]
  cases += no_bias_cases

  results = _launch_worker(tmp_path, cases, world=2, tag=f"{impl}-edges")
  for case in alias_cases:
    _assert_case(results, case, 2, max_rel_l2=0.55, min_cosine=0.85)
  for case in stage3_cases:
    _assert_case(results, case, 2, max_rel_l2=0.55, min_cosine=0.85)
    for rank in (0, 1):
      payload = results[case["name"]][rank]
      assert payload["load_forward_equal"], f"{case['name']} rank {rank} save/load drifted"
      for specs_key in ("quant_state_specs", "load_state_specs"):
        assert any(key.endswith("wmicroscales") for key in payload[specs_key]), (
          f"{case['name']} rank {rank} {specs_key} lost the three-stage scales")
  for case in no_bias_cases:
    _assert_case(results, case, 2, max_rel_l2=0.55, min_cosine=0.85)
    for rank in (0, 1):
      payload = results[case["name"]][rank]
      for specs_key in ("quant_state_specs", "load_state_specs"):
        assert not any(key == "bias" or key.endswith(".bias") for key in payload[specs_key]), (
          f"{case['name']} rank {rank} {specs_key} materialized a bias")


@needs_two_svdq_gpus
def test_svdq_runtime_tp2_root_linear_paths(tmp_path: Path) -> None:
  """Legacy TP2 keeps a bare root linear working while native TP2 rejects it fail-closed."""

  legacy_cases = [
    _single_layer_case(f"legacy-root-fp8-{shard}",
                       "legacy",
                       "fp8",
                       quant_type="svdq_fp8_r32_dq",
                       smooth="weight",
                       shard=shard,
                       in_features=384,
                       out_features=768,
                       root=True) for shard in ("col", "row")
  ]
  results = _launch_worker(tmp_path, legacy_cases, world=2, tag="legacy-root")
  for case in legacy_cases:
    _assert_case(results, case, 2, max_rel_l2=0.15, min_cosine=0.98)
  for rank_payload in results["legacy-root-fp8-col"].values():
    assert rank_payload["smooth"]["proj"]["smooth_equal"] is True

  failure = _launch_worker_failure(
    tmp_path,
    [
      _single_layer_case("native-root-fp8",
                         "native",
                         "fp8",
                         quant_type="svdq_fp8_r32_dq",
                         smooth="weight",
                         shard="col",
                         in_features=384,
                         out_features=768,
                         root=True)
    ],
    world=2,
    tag="native-root",
  )
  assert "apply_tensor_parallel_plan" in failure or "bare root" in failure


@needs_two_svdq_gpus
def test_svdq_runtime_tp2_w4a8_nonzero_rank(tmp_path: Path) -> None:
  """Online TP2 W4A8 at non-zero rank 32 works for native/legacy, col/row and all smooth modes."""
  combos = [("dq", "identity"), ("dq", "weight"), ("dq", "weight_inv"), ("ptq", "activation")]
  cases = []
  for impl in ("native", "legacy"):
    for shard in ("col", "row"):
      for mode, smooth in combos:
        cases.append(
          _single_layer_case(
            f"w4a8-{impl}-{shard}-{mode}-{smooth}-r32",
            impl,
            "w4a8",
            rank=32,
            mode=mode,
            smooth=smooth,
            shard=shard,
            in_features=384,
            out_features=768,
            bias=not (smooth == "weight_inv"),
            save=True,
          ))
  results = _launch_worker(tmp_path, cases, world=2, tag="w4a8-r32")
  for case in cases:
    _assert_case(results, case, 2, max_rel_l2=0.25, min_cosine=0.95)
