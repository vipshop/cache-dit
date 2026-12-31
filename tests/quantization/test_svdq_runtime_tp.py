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
  if world > 1:
    visible = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES", "0,1")
    if len([device for device in visible.split(",") if device.strip()]) < world:
      pytest.skip(f"SVDQ TP matrix requires {world} visible devices.")
    torchrun = Path(sys.executable).with_name("torchrun")
    if not torchrun.is_file():
      pytest.skip("The current interpreter's torchrun binary is unavailable.")
    env["CUDA_VISIBLE_DEVICES"] = visible
    command = [
      str(torchrun), f"--nproc_per_node={world}", f"--master_port={_free_port()}",
      str(_WORKER)
    ]
  else:
    env["CUDA_VISIBLE_DEVICES"] = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES_SINGLE",
                                            "0")
    command = [sys.executable, str(_WORKER)]
  completed = subprocess.run(command, cwd=_REPO_ROOT, env=env, capture_output=True, text=True)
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
  for case in cases:
    _assert_case(results, case, 1, max_rel_l2=0.9, min_cosine=0.45)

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
  env["CUDA_VISIBLE_DEVICES"] = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES_SINGLE", "0")
  completed = subprocess.run([sys.executable, str(_WORKER)],
                             cwd=_REPO_ROOT,
                             env=env,
                             capture_output=True,
                             text=True)
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  errors = []
  for line in (out_dir / "rank0.jsonl").read_text(encoding="utf-8").splitlines():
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

  The gate compares each TP2 colwise rank against the TP1 reference measured in the same run
  (`tp1_rel_l2`/`tp1_cosine`) and allows 5% extra rel-L2 plus a 0.005 cosine drop for
  rank-local quantization noise. Rank-32 reference measurements for the 384->768 layer at
  sm120 are TP1 fp8 0.0334/0.9994, w4a8 0.0989/0.9951, w6a6 0.0354/0.9994, w1a4
  0.4608/0.8877, w2a4 0.2626/0.9653, w3a4 0.1860/0.9827, and TP2 col/row stays within ~2%
  rel-L2 of those (for example TP2 col w1a4 0.4418/0.8973); the per-family TP1 references at
  the rotated matrix ranks are recorded in the PR evidence table.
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
  for impl in ("native", "legacy"):
    tp2_cases = [
      _single_layer_case(f"parity-{impl}-{family}",
                         impl,
                         family,
                         rank=ranks[family],
                         smooth="weight",
                         shard="col") for family in CANONICAL_FAMILIES
    ]
    tp2 = _launch_worker(tmp_path, tp2_cases, world=2, tag=f"parity-{impl}")
    for family in CANONICAL_FAMILIES:
      reference = tp1[f"parity-tp1-{family}"][0]["metrics"]
      for rank in (0, 1):
        metrics = tp2[f"parity-{impl}-{family}"][rank]["metrics"]
        assert metrics["rel_l2"] <= 1.05 * reference["rel_l2"] + 1e-3, (
          f"{impl} {family} rank {rank} rel_l2 {metrics['rel_l2']:.4f} degraded from TP1 "
          f"{reference['rel_l2']:.4f}")
        assert metrics["cosine"] >= reference["cosine"] - 0.005, (
          f"{impl} {family} rank {rank} cosine {metrics['cosine']:.4f} degraded from TP1 "
          f"{reference['cosine']:.4f}")
