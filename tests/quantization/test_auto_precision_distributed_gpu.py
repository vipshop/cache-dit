"""Real two-rank NCCL coverage for distributed ``auto_precision`` (AP-5).

Unlike the CPU/Gloo suite these cases quantize with the real native FP8/NVFP4 kernels and execute
every forward on the GPU. Each case pins the two physical GPUs named by ``CACHE_DIT_AP5_GPUS``
(default ``0,1``), launches ``torchrun --standalone --nproc_per_node=2`` with a hard timeout and
asserts on the per-rank JSON results. ``CACHE_DIT_REQUIRE_2RANK=1`` turns every skip into a
failure so a lane without GPUs cannot silently drop the coverage.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_auto_precision_distributed import _fixed_config  # noqa: E402
from test_auto_precision_distributed import _observer_config  # noqa: E402
from test_auto_precision_distributed import _plan_bytes  # noqa: E402
from test_auto_precision_distributed import _TpModel  # noqa: E402
from test_auto_precision_distributed import _tp_weights  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
_REQUIRE_ENV = "CACHE_DIT_REQUIRE_2RANK"
_GPU_ENV = "CACHE_DIT_AP5_GPUS"
_DIM = 64


def _skip_or_fail(reason: str) -> None:
  """Skip only when real two-rank NCCL coverage is not mandatory."""

  if os.environ.get(_REQUIRE_ENV) == "1":
    raise AssertionError(f"{_REQUIRE_ENV}=1 requires this coverage: {reason}")
  pytest.skip(reason)


def _require_nccl_lane() -> None:
  """Skip (or fail) when this lane cannot run real two-rank NCCL quantization."""

  import torch.distributed as dist

  if not torch.cuda.is_available():
    _skip_or_fail("the NCCL lane needs CUDA")
  if torch.cuda.device_count() < 2:
    _skip_or_fail("the NCCL lane needs two visible GPUs")
  if tuple(torch.cuda.get_device_capability()) != (12, 0):
    _skip_or_fail("this lane quantizes with cache-dit native NVFP4, which needs an sm120 device")
  from cache_dit.kernels import cuda_ext_is_available

  if not cuda_ext_is_available():
    _skip_or_fail("cache-dit native quantization needs the compiled CUDA extension")
  if not (dist.is_available() and dist.is_nccl_available()):
    _skip_or_fail("torch.distributed NCCL is unavailable")


def _torchrun_path() -> str:
  candidate = Path(sys.executable).with_name("torchrun")
  if not candidate.exists():
    _skip_or_fail(f"torchrun is missing next to {sys.executable}")
  return str(candidate)


def _run_case(tmp_path: Path, case: str, *, timeout: int = 900) -> dict[int, dict]:
  """Launch one two-rank NCCL worker case and return its per-rank JSON results."""

  torchrun = _torchrun_path()
  out_dir = tmp_path / case
  out_dir.mkdir(parents=True, exist_ok=True)
  env = os.environ.copy()
  inherited = env.get("PYTHONPATH", "")
  env["PYTHONPATH"] = os.pathsep.join(item for item in (str(SRC), inherited) if item)
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = os.environ.get(_GPU_ENV, "0,1")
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
  results: dict[int, dict] = {}
  for rank in range(2):
    rank_path = out_dir / f"rank{rank}.json"
    if rank_path.exists():
      results[rank] = json.loads(rank_path.read_text(encoding="utf-8"))
  assert completed.returncode == 0, f"case {case} failed:\n{output[-12000:]}"
  assert set(results) == {0, 1}, f"case {case} did not report both ranks:\n{output[-6000:]}"
  return results


def _device() -> torch.device:
  return torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))


class _NcclGroup:
  """Initialize NCCL for one worker case and always destroy the process group."""

  def __enter__(self) -> "_NcclGroup":
    import torch.distributed as dist

    torch.cuda.set_device(_device())
    dist.init_process_group("nccl")
    self.dist = dist
    self.rank = int(dist.get_rank())
    self.world_size = int(dist.get_world_size())
    return self

  def __exit__(self, *_exc) -> bool:
    if self.dist.is_initialized():
      self.dist.destroy_process_group()
    return False


def _input(seed: int, dim: int = _DIM) -> torch.Tensor:
  return torch.randn(4, dim, dtype=torch.bfloat16,
                     generator=torch.Generator().manual_seed(seed)).to(_device())


def _calibrator(inputs: torch.Tensor):

  def _calibrate(module):
    with torch.no_grad():
      module(inputs)

  return _calibrate


def _tp1_bf16_reference(weights: dict[str, torch.Tensor], inputs: torch.Tensor) -> torch.Tensor:
  """Unsharded BF16 reference: the same four bf16 GEMMs the TP2 model performs."""

  hidden = torch.nn.functional.linear(inputs, weights["to_q"])
  hidden = torch.nn.functional.linear(hidden, weights["up_proj"])
  hidden = torch.nn.functional.gelu(hidden, approximate="tanh")
  hidden = torch.nn.functional.linear(hidden, weights["down_proj"])
  return torch.nn.functional.linear(hidden, weights["to_out"])


def _local_stats(model: nn.Module, names: list[str], references: dict,
                 inputs: torch.Tensor) -> dict[str, dict[str, float]]:
  """Measure per-rank raw observer statistics on the real quantized inner linears."""

  from cache_dit.distributed.tensor_parallel.layers import TensorParallelLinear

  handles = []
  stats: dict[str, dict[str, float]] = {}

  def _hook(name: str, ref_weight: torch.Tensor):

    def _inner(_module, args, output):
      value = args[0] if args else None
      if not isinstance(value, torch.Tensor) or not isinstance(output, torch.Tensor):
        return None
      with torch.no_grad():
        y_ref = torch.nn.functional.linear(value.detach().to(torch.bfloat16), ref_weight, None)
        diff = output.detach().float() - y_ref.float()
        row = stats.setdefault(name, {"sse": 0.0, "sref": 0.0})
        row["sse"] += float((diff * diff).sum())
        row["sref"] += float((y_ref.float() ** 2).sum())
      return None

    return _inner

  for name in names:
    layer = model.get_submodule(name)
    target = layer.linear if isinstance(layer, TensorParallelLinear) else layer
    handles.append(target.register_forward_hook(_hook(name, references[name])))
  try:
    with torch.no_grad():
      model(inputs)
  finally:
    for handle in handles:
      handle.remove()
  return stats


def _dtensor_layout(module: nn.Module, names: list[str]) -> dict:
  import torch.distributed as dist
  from torch.distributed.tensor import DTensor

  snapshot = {}
  for name in names:
    weight = module.get_submodule(name).weight
    assert isinstance(weight, DTensor), f"{name} lost its DTensor layout"
    snapshot[name] = {
      "placements": [str(placement) for placement in weight.placements],
      "shard_dims":
      [int(placement.dim) if placement.is_shard() else None for placement in weight.placements],
      "shape":
      list(weight.shape),
      "mesh_size":
      weight.device_mesh.size(),
      "mesh_ranks":
      list(dist.get_process_group_ranks(weight.device_mesh.get_group())),
      "device":
      str(weight.device),
      "dtype":
      str(weight.dtype),
      "local_dtype":
      str(weight.to_local().dtype),
      "local_bytes":
      weight.to_local().detach().cpu().contiguous().float().numpy().tobytes().hex(),
    }
  return snapshot


class _Mix(nn.Module):
  """Three sibling linears on one input, so every role group is a singleton."""

  def __init__(self, dim: int = _DIM) -> None:
    super().__init__()
    self.mix = nn.Module()
    for name in ("to_a", "to_b", "to_c"):
      setattr(self.mix, name, nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16))

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.mix.to_a(hidden) + self.mix.to_b(hidden) + self.mix.to_c(hidden)


def _mix_model(seed: int = 1234) -> _Mix:
  torch.manual_seed(seed)
  model = _Mix().to(_device()).eval()
  source = model.mix.to_a.weight.detach()
  for name in ("to_b", "to_c"):
    with torch.no_grad():
      getattr(model.mix, name).weight.copy_(source)
  return model


class _LegacyModel(nn.Module):
  """Legacy DTensor model whose candidates are all column-wise shards on CUDA."""

  def __init__(self, mesh, weights: dict[str, torch.Tensor]) -> None:
    from torch.distributed.tensor import Shard, distribute_tensor

    super().__init__()
    self.qkv = nn.Module()
    for name in ("to_q", "to_k"):
      layer = nn.Linear(weights[name].shape[1],
                        weights[name].shape[0],
                        bias=False,
                        dtype=torch.bfloat16,
                        device=_device())
      layer.weight = nn.Parameter(distribute_tensor(weights[name], mesh, [Shard(0)]))
      setattr(self.qkv, name, layer)
    self.out = nn.Linear(weights["out"].shape[1],
                         weights["out"].shape[0],
                         bias=False,
                         dtype=torch.bfloat16,
                         device=_device())
    self.out.weight = nn.Parameter(distribute_tensor(weights["out"], mesh, [Shard(0)]))

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.out(self.qkv.to_q(hidden) + self.qkv.to_k(hidden))


def _legacy_weights(seed: int = 4046) -> dict[str, torch.Tensor]:
  torch.manual_seed(seed)
  return {name: torch.randn(_DIM, _DIM, dtype=torch.bfloat16) for name in ("to_q", "to_k", "out")}


def _worker_native_tp(rank: int, out_dir: Path) -> dict:
  """Real two-rank native TP: fixed and observer col+row with native FP8/NVFP4 kernels."""

  from cache_dit.distributed.tensor_parallel import TPGroupRuntime
  from cache_dit.quantization import quantize

  del out_dir
  result: dict = {}
  weights = {
    name: tensor * (1.0 / math.sqrt(_DIM))
    for name, tensor in _tp_weights(dim=_DIM).items()
  }
  inputs = torch.randn(3, _DIM, dtype=torch.bfloat16,
                       generator=torch.Generator().manual_seed(55)).to(_device())
  with _NcclGroup() as group:
    assert group.world_size == 2
    runtime = TPGroupRuntime(group.dist.group.WORLD)
    assert runtime.tp_size == 2 and runtime.tp_rank == rank

    model = _TpModel(runtime, weights).to(torch.bfloat16).to(_device()).eval()
    with torch.no_grad():
      tp2_out = model(inputs)
    reference = _tp1_bf16_reference({
      name: tensor.to(_device())
      for name, tensor in weights.items()
    }, inputs)
    difference = (tp2_out.float() - reference.float()).abs()
    result["tp1_max_abs_diff"] = float(difference.max())
    result["tp1_scale"] = float(reference.float().abs().max())
    torch.testing.assert_close(tp2_out.float(), reference.float(), rtol=5e-3, atol=5e-2)
    result["tp2_matches_tp1"] = True

    fixed = _TpModel(runtime, weights).to(torch.bfloat16).to(_device()).eval()
    quantize(fixed, _fixed_config(high="float8_per_row", budget=0.6))
    report = fixed._auto_precision_result
    assert report["distributed"]["tp_mode"] == "native"
    assert report["distributed"]["parallel_mode"] == "tp"
    assert report["distributed"]["group_size"] == 2
    assert report["distributed"]["reduction"] == "rank_order_fsum"
    plan = fixed._auto_precision_plan
    assert plan["topology"] == {"world_size": 2}
    assert {
      name: entry["shard_mode"]
      for name, entry in plan["layer_metadata"].items()
    } == {
      "to_q": "colwise",
      "mlp.up_proj": "colwise",
      "mlp.down_proj": "rowwise",
      "attn.to_out": "rowwise",
    }
    assert {entry["tp_size"] for entry in plan["layer_metadata"].values()} == {2}
    fixed_types = {
      name: type(fixed.get_submodule(name).linear).__name__
      for name in plan["layer_metadata"]
    }
    assert set(fixed_types.values()) == {"QW8A8Linear", "NVFP4Linear"}, fixed_types
    with torch.no_grad():
      fixed_out = fixed(inputs)
    assert torch.isfinite(fixed_out).all()
    result["fixed_types"] = fixed_types
    result["fixed_plan_bytes"] = _plan_bytes(plan)
    result["fixed_high"] = sorted(plan["high_layers"])

    references = {}
    observer = _TpModel(runtime, weights).to(torch.bfloat16).to(_device()).eval()
    for name in ("to_q", "mlp.up_proj", "mlp.down_proj", "attn.to_out"):
      references[name] = observer.get_submodule(name).linear.weight.detach().clone()
    quantize(observer, _observer_config(_calibrator(inputs), budget=0.6))
    observer_report = observer._auto_precision_result
    observer_plan = observer._auto_precision_plan
    statistics = {row["name"]: row["statistics"] for row in observer_report["groups"]}
    assert statistics == {
      "<root>:qkv": "additive",
      "mlp:mlp": "mixed_additive_row_partial",
      "attn.to_out": "row_partial_heuristic",
    }, statistics
    notes = " ".join(observer_report["statistics_notes"])
    assert "local-row-partial sensitivity heuristic" in notes
    assert "not post-collective global error" in notes
    observer_types = {
      name: type(observer.get_submodule(name).linear).__name__
      for name in observer_plan["layer_metadata"]
    }
    assert set(observer_types.values()) == {"QW8A8Linear", "NVFP4Linear"}, observer_types
    with torch.no_grad():
      observer_out = observer(inputs)
    assert torch.isfinite(observer_out).all()
    local = _local_stats(observer, sorted(observer_plan["low_layers"]), references, inputs)
    assert local, "the quantized observer model produced no measurements"
    result["observer_plan_bytes"] = _plan_bytes(observer_plan)
    result["observer_semantics"] = statistics
    result["observer_types"] = observer_types
    result["local_stats"] = local
  return result


def _worker_legacy_dtensor(rank: int, out_dir: Path) -> dict:
  """Real two-rank legacy DTensor on CUDA: fixed, column observer, replay and rollback."""

  import torch.distributed as dist
  from torch.distributed.device_mesh import init_device_mesh

  from cache_dit.quantization import QuantizeConfig, quantize
  from cache_dit.quantization import native_shard
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  weights = _legacy_weights()
  names = ["qkv.to_q", "qkv.to_k", "out"]
  result: dict = {}
  with _NcclGroup() as group:
    assert group.world_size == 2
    mesh = init_device_mesh("cuda", (group.world_size, ))
    inputs = torch.randn(3, _DIM, dtype=torch.bfloat16,
                         generator=torch.Generator().manual_seed(71)).to(_device())

    model = _LegacyModel(mesh, weights).eval()
    before_layout = _dtensor_layout(model, names)
    quantize(model, _fixed_config(high="float8_per_row", budget=0.5))
    report = model._auto_precision_result
    plan = model._auto_precision_plan
    assert report["distributed"]["tp_mode"] == "legacy_dtensor"
    assert report["distributed"]["parallel_mode"] == "tp"
    assert report["distributed"]["group_size"] == 2
    assert plan["topology"] == {"world_size": 2}
    assert {entry["shard_mode"] for entry in plan["layer_metadata"].values()} == {"colwise"}
    assert {entry["tp_size"] for entry in plan["layer_metadata"].values()} == {2}
    fixed_types = {name: type(model.get_submodule(name)).__name__ for name in names}
    assert set(fixed_types.values()) == {"QW8A8ShardLinear", "NVFP4ShardLinear"}, fixed_types
    for name in names:
      layer = model.get_submodule(name)
      spec = layer._cache_dit_tp_spec
      assert spec.tp_size == 2 and spec.tp_rank == rank
    with torch.no_grad():
      output = model(inputs)
    assert torch.isfinite(output).all()
    result["fixed_types"] = fixed_types
    result["fixed_plan_bytes"] = _plan_bytes(plan)
    result["fixed_high"] = sorted(plan["high_layers"])

    observer = _LegacyModel(mesh, weights).eval()
    quantize(observer, _observer_config(_calibrator(inputs), budget=0.5))
    observer_report = observer._auto_precision_result
    observer_plan = observer._auto_precision_plan
    assert observer_report["distributed"]["tp_mode"] == "legacy_dtensor"
    assert {row["statistics"] for row in observer_report["groups"]} == {"additive"}
    observer_types = {name: type(observer.get_submodule(name)).__name__ for name in names}
    assert set(observer_types.values()) == {"QW8A8ShardLinear", "NVFP4ShardLinear"}, observer_types
    with torch.no_grad():
      observer_out = observer(inputs)
    assert torch.isfinite(observer_out).all()
    result["observer_types"] = observer_types
    result["observer_plan_bytes"] = _plan_bytes(observer_plan)
    result["observer_scores"] = {row["name"]: row["score"] for row in observer_report["groups"]}

    plan_path = out_dir / "legacy_plan.json"
    if rank == 0:
      plan_path.parent.mkdir(parents=True, exist_ok=True)
      dump_auto_precision_plan(plan_path, plan)
    dist.barrier()
    replay = _LegacyModel(mesh, weights).eval()
    quantize(
      replay,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     auto_precision={
                       "policy": "replay",
                       "plan_path": str(plan_path),
                     }))
    assert replay._auto_precision_result["policy"] == "replay"
    assert replay._auto_precision_plan == plan
    with torch.no_grad():
      replay_out = replay(inputs)
    assert torch.isfinite(replay_out).all()
    result["replay_plan_bytes"] = _plan_bytes(replay._auto_precision_plan)

    rollback = _LegacyModel(mesh, weights).eval()
    before_rollback = _dtensor_layout(rollback, names)
    original = native_shard.quantize_fp4_linear

    def _boom(*args, **kwargs):
      del args, kwargs
      raise RuntimeError("legacy cuda fp4 boom")

    native_shard.quantize_fp4_linear = _boom
    failure = None
    try:
      quantize(rollback, _fixed_config(high="float8_per_row", budget=0.5))
    except BaseException as exc:
      failure = exc
    native_shard.quantize_fp4_linear = original
    assert isinstance(failure, RuntimeError), failure
    assert "legacy cuda fp4 boom" in str(failure), str(failure)
    assert _dtensor_layout(rollback, names) == before_rollback
    for name in names:
      assert type(rollback.get_submodule(name)) is nn.Linear
    result["rollback_layout"] = before_rollback
    result["rollback_layout_before"] = before_layout
  return result


def _worker_context_parallel(rank: int, out_dir: Path) -> dict:
  """Real two-rank CUDA context parallelism: token-disjoint reduction and gather fail-closed."""

  import torch.distributed as dist
  from torch.distributed.device_mesh import init_device_mesh

  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.quantization import quantize

  del out_dir
  result: dict = {}
  with _NcclGroup() as group:
    assert group.world_size == 2
    mesh = init_device_mesh("cuda", (group.world_size, ))
    inputs = _input(19 + rank)
    config = _observer_config(_calibrator(inputs), budget=0.4)
    model = _mix_model(seed=5150)
    model._cp_config = _cp_config(mesh)
    quantize(model, config)
    report = model._auto_precision_result
    plan = model._auto_precision_plan
    scores = {row["name"]: row["score"] for row in report["groups"]}
    assert report["distributed"]["cp_size"] == 2
    assert report["distributed"]["parallel_mode"] == "context_parallel"
    assert report["distributed"]["statistics"] == "global_rank_order_fsum"
    assert {row["token_domain"] for row in report["groups"]} == {"token_disjoint"}

    # Rebuild the calibration-time low surface and recompute every reported global score.
    from cache_dit.quantization.precision_plan import run_group

    oracle_model = _mix_model(seed=5150)
    oracle_model._cp_config = _cp_config(mesh)
    supported = list(plan["supported_low_layers"])
    references = {
      name: oracle_model.get_submodule(name).weight.detach().clone()
      for name in supported
    }
    low_q, _skip = run_group(oracle_model, config, config.quant_type, supported)
    assert sorted(low_q) == sorted(supported)
    local = _local_stats(oracle_model, low_q, references, inputs)
    gathered = [None] * group.world_size
    dist.all_gather_object(gathered, local)
    oracle = {}
    for row in report["groups"]:
      members = [name for name in row["layer_names"] if any(name in entry for entry in gathered)]
      if not members:
        continue
      sse = math.fsum(
        math.fsum(entry[name]["sse"] for entry in gathered if name in entry) for name in members)
      sref = math.fsum(
        math.fsum(entry[name]["sref"] for entry in gathered if name in entry) for name in members)
      oracle[row["name"]] = math.sqrt(sse / sref) if sref > 0.0 else 0.0
    assert oracle.keys() == scores.keys()
    for name, value in oracle.items():
      assert math.isclose(scores[name], value, rel_tol=1e-9, abs_tol=1e-12), (name, scores, value)
    local_scores = {}
    for row in report["groups"]:
      members = [name for name in row["layer_names"] if name in local]
      if not members:
        continue
      sse = math.fsum(local[name]["sse"] for name in members)
      sref = math.fsum(local[name]["sref"] for name in members)
      local_scores[row["name"]] = math.sqrt(sse / sref) if sref > 0.0 else 0.0
    assert any(not math.isclose(scores[name], local_scores[name], rel_tol=1e-6)
               for name in scores), (scores, local_scores)
    with torch.no_grad():
      output = model(inputs)
    assert torch.isfinite(output).all()
    result["cp_scores"] = scores
    result["cp_oracle_scores"] = oracle
    result["cp_local_scores"] = local_scores
    result["cp_plan_bytes"] = _plan_bytes(plan)

    gathered_model = _mix_model(seed=5150)
    gathered_model._cp_config = _cp_config(mesh)
    HookRegistry.check_if_exists_or_initialize(gathered_model.mix.to_b).register_hook(
      ModelHook(), "cp_output---mix.to_b")
    failure = None
    try:
      quantize(gathered_model, _observer_config(_calibrator(inputs), budget=0.4))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "output-gather hook" in str(failure), str(failure)
    result["gather_error"] = str(failure)
  return result


def _cp_config(mesh):
  from types import SimpleNamespace

  return SimpleNamespace(_flattened_mesh=mesh, ulysses_anything=False)


def _worker_save_load_replay(rank: int, out_dir: Path) -> dict:
  """Two-rank manifest roundtrip: identical manifests, rank-0-only plan reads, topology failures."""

  import torch.distributed as dist

  from cache_dit.quantization import QuantizeConfig, quantize
  from cache_dit.quantization import auto_precision as auto_precision_mod
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan
  from cache_dit.quantization.serialization import (load_quantized_component,
                                                    save_quantized_component)

  result: dict = {}
  with _NcclGroup() as group:
    assert group.world_size == 2
    inputs = _input(606)
    config = _fixed_config(high="float8_per_row", budget=0.4)
    model = _mix_model(seed=6060)
    quantize(model, config)
    plan = model._auto_precision_plan
    report = model._auto_precision_result
    assert report["distributed"]["group_size"] == 2
    assert plan["topology"] == {"world_size": 2}
    with torch.no_grad():
      expected = model(inputs).clone()

    component_dir = out_dir / f"component_rank{rank}"
    manifest_path = save_quantized_component(model, component_dir, "transformer", config)
    manifest_text = manifest_path.read_text(encoding="utf-8")
    result["manifest_bytes"] = manifest_text
    dist.barrier()

    shell = _mix_model(seed=6060)
    restored = load_quantized_component(shell, component_dir)
    with torch.no_grad():
      actual = restored(inputs)
    assert torch.equal(expected, actual)
    assert restored._auto_precision_result["policy"] == report["policy"]
    result["restored_plan_bytes"] = _plan_bytes(restored._auto_precision_plan)
    result["plan_bytes"] = _plan_bytes(plan)

    plan_path = out_dir / f"plan_rank{rank}.json"
    dump_auto_precision_plan(plan_path, plan)
    dist.barrier()
    if rank == 1:
      broken = out_dir / "plan_rank1_broken.json"
      broken.write_text("{not a plan", encoding="utf-8")
      plan_path = broken
    reads: list[int] = []
    original_load = auto_precision_mod.load_auto_precision_plan

    def _spy(path):
      reads.append(int(rank))
      return original_load(path)

    auto_precision_mod.load_auto_precision_plan = _spy
    replay_model = _mix_model(seed=6060)
    replay_config = QuantizeConfig(backend="cache_dit",
                                   quant_type="nvfp4",
                                   regional_quantize=False,
                                   auto_precision={
                                     "policy": "replay",
                                     "plan_path": str(plan_path),
                                   })
    quantize(replay_model, replay_config)
    auto_precision_mod.load_auto_precision_plan = original_load
    assert replay_model._auto_precision_result["policy"] == "replay"
    assert replay_model._auto_precision_plan == plan
    assert reads == ([0] if rank == 0 else []), reads
    with torch.no_grad():
      replay_out = replay_model(inputs)
    assert torch.isfinite(replay_out).all()
    result["plan_reads"] = reads
    result["replay_plan_bytes"] = _plan_bytes(replay_model._auto_precision_plan)

    # A plan recorded for another topology must stay fail-closed.
    foreign = json.loads(json.dumps(plan))
    foreign["topology"] = {"world_size": 4}
    foreign_path = out_dir / f"plan_foreign_rank{rank}.json"
    if rank == 0:
      foreign_path.write_text(json.dumps(foreign, sort_keys=True), encoding="utf-8")
    dist.barrier()
    foreign_model = _mix_model(seed=6060)
    failure = None
    try:
      quantize(
        foreign_model,
        QuantizeConfig(backend="cache_dit",
                       quant_type="nvfp4",
                       regional_quantize=False,
                       auto_precision={
                         "policy": "replay",
                         "plan_path": str(foreign_path),
                       }))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "topology" in str(failure), str(failure)
    result["topology_error"] = str(failure)
  return result


_CASES = {
  "native_tp": _worker_native_tp,
  "legacy_dtensor": _worker_legacy_dtensor,
  "context_parallel": _worker_context_parallel,
  "save_load_replay": _worker_save_load_replay,
}


def _worker_main(argv: list[str]) -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--case", required=True)
  parser.add_argument("--out-dir", required=True)
  args = parser.parse_args(argv)
  out_dir = Path(args.out_dir)
  worker = _CASES[args.case]
  rank = int(os.environ.get("RANK", "0"))
  result = worker(rank, out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / f"rank{rank}.json").write_text(json.dumps(result, sort_keys=True, indent=2),
                                            encoding="utf-8")
  print(f"[rank{rank}] case {args.case} ok", flush=True)
  return 0


def test_auto_precision_nccl_native_tp_two_rank(tmp_path: Path) -> None:
  """Real NCCL native TP: fixed and observer col+row use real FP8/NVFP4 kernels."""

  _require_nccl_lane()
  results = _run_case(tmp_path, "native_tp")
  assert results[0]["fixed_plan_bytes"] == results[1]["fixed_plan_bytes"]
  assert results[0]["observer_plan_bytes"] == results[1]["observer_plan_bytes"]
  assert results[0]["fixed_types"] == results[1]["fixed_types"]
  assert results[0]["observer_types"] == results[1]["observer_types"]
  assert results[0]["observer_semantics"] == results[1]["observer_semantics"]
  assert results[0]["fixed_high"] == results[1]["fixed_high"]
  assert results[0]["tp2_matches_tp1"] and results[1]["tp2_matches_tp1"]
  stats0 = results[0]["local_stats"]
  stats1 = results[1]["local_stats"]
  assert set(stats0) == set(stats1) and stats0
  differences = [
    name for name in stats0
    if not math.isclose(stats0[name]["sse"], stats1[name]["sse"], rel_tol=1e-6)
  ]
  assert differences, "expected different pre-reduction rank statistics"


def test_auto_precision_nccl_legacy_dtensor_two_rank(tmp_path: Path) -> None:
  """Real NCCL legacy DTensor: fixed, column observer, replay and rollback keep CUDA layouts."""

  _require_nccl_lane()
  results = _run_case(tmp_path, "legacy_dtensor")
  assert results[0]["fixed_plan_bytes"] == results[1]["fixed_plan_bytes"]
  assert results[0]["observer_plan_bytes"] == results[1]["observer_plan_bytes"]
  assert results[0]["replay_plan_bytes"] == results[0]["fixed_plan_bytes"]
  assert results[1]["replay_plan_bytes"] == results[0]["fixed_plan_bytes"]
  assert results[0]["fixed_types"] == results[1]["fixed_types"]
  assert set(results[0]["fixed_types"].values()) == {"QW8A8ShardLinear", "NVFP4ShardLinear"}
  assert results[0]["fixed_high"] == results[1]["fixed_high"]
  for rank in (0, 1):
    layout = results[rank]["rollback_layout"]
    assert all(entry["mesh_size"] == 2 for entry in layout.values())
    assert all(entry["shard_dims"] == [0] for entry in layout.values())
    assert all(entry["mesh_ranks"] == [0, 1] for entry in layout.values())
    assert all(entry["shape"] == [_DIM, _DIM] for entry in layout.values())
    assert all(entry["device"].startswith("cuda") for entry in layout.values())
    assert all(entry["dtype"] == "torch.bfloat16" for entry in layout.values())
    assert all(entry["local_dtype"] == "torch.bfloat16" for entry in layout.values())
    # A rank-local [dim/2, dim] float32 shard serializes to 8 hex characters per element.
    assert all(len(entry["local_bytes"]) == (_DIM // 2) * _DIM * 8 for entry in layout.values())
    # The rollback restored the same local shard values, byte for byte.
    assert results[rank]["rollback_layout"] == results[rank]["rollback_layout_before"]
  # Each rank keeps its own local shard, never a replicated copy of the full weight.
  for name in results[0]["rollback_layout"]:
    assert (results[0]["rollback_layout"][name]["local_bytes"]
            != results[1]["rollback_layout"][name]["local_bytes"]), name


def test_auto_precision_nccl_context_parallel_two_rank(tmp_path: Path) -> None:
  """Real NCCL CP: token-disjoint statistics reduce and a gather surface fails closed."""

  _require_nccl_lane()
  results = _run_case(tmp_path, "context_parallel")
  assert results[0]["cp_plan_bytes"] == results[1]["cp_plan_bytes"]
  assert results[0]["cp_scores"] == results[1]["cp_scores"]
  assert results[0]["gather_error"] == results[1]["gather_error"]
  assert "output-gather hook" in results[0]["gather_error"]


def test_auto_precision_nccl_save_load_replay_two_rank(tmp_path: Path) -> None:
  """Two-rank manifests match, only rank 0 reads the plan and foreign topologies stay refused."""

  _require_nccl_lane()
  results = _run_case(tmp_path, "save_load_replay")
  assert results[0]["manifest_bytes"] == results[1]["manifest_bytes"]
  assert results[0]["plan_bytes"] == results[1]["plan_bytes"]
  assert results[0]["restored_plan_bytes"] == results[0]["plan_bytes"]
  assert results[1]["restored_plan_bytes"] == results[0]["plan_bytes"]
  assert results[0]["replay_plan_bytes"] == results[0]["plan_bytes"]
  assert results[1]["replay_plan_bytes"] == results[0]["plan_bytes"]
  assert results[0]["plan_reads"] == [0]
  assert results[1]["plan_reads"] == []
  assert results[0]["topology_error"] == results[1]["topology_error"]
  assert "topology" in results[0]["topology_error"]


if __name__ == "__main__":
  sys.exit(_worker_main(sys.argv[1:]))
