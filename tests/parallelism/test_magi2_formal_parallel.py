"""CPU tests for formal MAGI-2 planner registry, topology gates and TP8 shard parity.

The actual 8-GPU TP8 parity test is written here but skipped unless eight CUDA devices are
available; the CPU tests cover registry double-hit, no short-prefix registration, explicit CP
rejection, generic ``_cache_dit_tp_plan`` rejection and in-place TP8 sharding.
"""

import os

import pytest
import torch
import torch.multiprocessing as mp

from cache_dit.distributed.transformers.planners import (
  _activate_cp_planners,
  _activate_tp_planners,
)
from cache_dit.distributed.transformers.register import (
  ContextParallelismPlannerRegister,
  TensorParallelismPlannerRegister,
)
from cache_dit.models.pipelines.magi2 import parallel as parallel_module
from cache_dit.models.pipelines.magi2.formal_transformer import Magi2FormalTransformerBlock
from cache_dit.models.pipelines.magi2.parallel import (
  Magi2ParallelGroup,
  reset_magi2_groups,
)
from tests.utils.test_magi2_formal_model import tiny_config, tiny_transformer

_PORT = 29637


@pytest.fixture(autouse=True)
def _reset_groups():
  reset_magi2_groups()
  yield
  reset_magi2_groups()


class _FakeMesh:
  """Minimal device-mesh surface returned by a preconfigured ``_tp_mesh``."""

  def __init__(self, group):
    self._group = group

  def get_group(self):
    return self._group


class _FakeParallelismConfig:
  """Minimal ``ParallelismConfig`` surface consumed by the formal planners."""

  def __init__(self, **overrides):
    self.tp_size = overrides.pop("tp_size", 8)
    self.ulysses_size = overrides.pop("ulysses_size", 1)
    self.ring_size = overrides.pop("ring_size", 1)
    self.tp_sequence_parallel = overrides.pop("tp_sequence_parallel", False)
    self.tp_overlap = overrides.pop("tp_overlap", False)
    self.sequence_layout = overrides.pop("sequence_layout", "replicated")
    self.ulysses_async = overrides.pop("ulysses_async", False)
    self.ray_offload_type = overrides.pop("ray_offload_type", None)
    self._tp_mesh = overrides.pop("_tp_mesh", _FakeMesh(object()))
    for key, value in overrides.items():
      setattr(self, key, value)

  def tp_enabled(self):
    return self.tp_size is not None and self.tp_size > 1


def _planners():
  _activate_cp_planners()
  _activate_tp_planners()
  return (
    ContextParallelismPlannerRegister.get_planner("Magi2FormalTransformerBlock")(),
    TensorParallelismPlannerRegister.get_planner("Magi2FormalTransformerBlock")(),
  )


def test_registry_double_hit_and_no_short_prefix():
  """Formal and Preview class names resolve to their own planners; no ``Magi2`` prefix exists."""

  _activate_cp_planners()
  _activate_tp_planners()
  assert (ContextParallelismPlannerRegister.get_planner("Magi2FormalTransformerBlock").__name__
          == "Magi2FormalContextParallelismPlanner")
  assert (TensorParallelismPlannerRegister.get_planner("Magi2FormalTransformerBlock").__name__
          == "Magi2FormalTensorParallelismPlanner")
  assert (ContextParallelismPlannerRegister.get_planner("Magi2TransformerBlock").__name__
          == "Magi2PreviewContextParallelismPlanner")
  assert (TensorParallelismPlannerRegister.get_planner("Magi2TransformerBlock").__name__
          == "Magi2PreviewTensorParallelismPlanner")
  assert "Magi2" not in ContextParallelismPlannerRegister._cp_planner_registry
  assert "Magi2" not in TensorParallelismPlannerRegister._tp_planner_registry
  with pytest.raises(ValueError, match="No planner registered"):
    TensorParallelismPlannerRegister.get_planner("Magi2")
  with pytest.raises(ValueError, match="No planner registered"):
    ContextParallelismPlannerRegister.get_planner("Magi2")


def test_cp_planner_explicitly_refuses_before_mutation():
  """Formal MAGI-2 CP is refused with NotImplementedError without touching the model."""

  cp_planner, _ = _planners()
  block = Magi2FormalTransformerBlock(tiny_config())
  with pytest.raises(NotImplementedError, match="Context parallelism"):
    cp_planner.apply(transformer=block, parallelism_config=_FakeParallelismConfig(tp_size=1))
  assert block._is_tp_sharded is False
  with pytest.raises(NotImplementedError, match="Context parallelism"):
    cp_planner._apply(transformer=block, parallelism_config=_FakeParallelismConfig(ring_size=2))
  assert block._is_tp_sharded is False


@pytest.mark.parametrize(
  "override,error,match",
  [
    (dict(tp_size=2), NotImplementedError, "requires tp=8"),
    (dict(tp_size=4), NotImplementedError, "requires tp=8"),
    (dict(ulysses_size=2), NotImplementedError, "SP=1"),
    (dict(ring_size=2), NotImplementedError, "SP=1"),
    (dict(tp_sequence_parallel=True), (ValueError, NotImplementedError), "tp_sequence_parallel"),
    (dict(tp_overlap=True), NotImplementedError, "tp_overlap"),
    (dict(sequence_layout="token_sharded"), NotImplementedError, "sequence_layout"),
  ],
)
def test_tp_planner_rejects_unsupported_topologies(override, error, match):
  """Only formal TP8 with SP1/replicated sequence layout is accepted."""

  _, tp_planner = _planners()
  block = Magi2FormalTransformerBlock(tiny_config())
  with pytest.raises(error, match=match):
    tp_planner.apply(transformer=block, parallelism_config=_FakeParallelismConfig(**override))
  assert block._is_tp_sharded is False
  if override.get("tp_sequence_parallel"):
    # Direct planner entry also refuses the mode before any model mutation.
    with pytest.raises(NotImplementedError, match="tp_sequence_parallel"):
      tp_planner._apply(transformer=block,
                        parallelism_config=_FakeParallelismConfig(**override))


def test_tp_planner_rejects_wrong_transformer_class():
  """Formal planner must not accept Preview or foreign transformer classes."""

  _, tp_planner = _planners()
  with pytest.raises(NotImplementedError, match="Magi2FormalTransformerBlock"):
    tp_planner.apply(transformer=torch.nn.Linear(2, 2),
                     parallelism_config=_FakeParallelismConfig())


def test_tp_planner_rejects_generic_tp_plan():
  """A generic ``_cache_dit_tp_plan`` is rejected on assignment and before planning."""

  _, tp_planner = _planners()
  block = Magi2FormalTransformerBlock(tiny_config())
  with pytest.raises(ValueError, match="_cache_dit_tp_plan"):
    block._cache_dit_tp_plan = {"tp_size": 8, "layers": {}}
  assert getattr(block, "_cache_dit_tp_plan", None) is None
  object.__setattr__(block, "_cache_dit_tp_plan", {"tp_size": 8, "layers": {}})
  with pytest.raises(ValueError, match="_cache_dit_tp_plan"):
    tp_planner._apply(transformer=block, parallelism_config=_FakeParallelismConfig())
  object.__delattr__(block, "_cache_dit_tp_plan")


def test_tp_planner_shards_block_in_place(monkeypatch):
  """Planner validates TP8, installs the group and shards local heads/experts in place."""

  _, tp_planner = _planners()
  config = tiny_config()
  block = Magi2FormalTransformerBlock(config)
  rank = 5
  group = Magi2ParallelGroup(None, 8, rank, replicated_sequence=True)
  installed = {}

  def _set_group(tp_group=None, ulysses_group=None):
    installed["tp_group"] = tp_group

  monkeypatch.setattr(parallel_module, "set_magi2_groups", _set_group)
  monkeypatch.setattr(parallel_module, "get_magi2_tp_group", lambda: group)
  result, layer_plans = tp_planner._apply(
    transformer=block, parallelism_config=_FakeParallelismConfig())
  assert result is block
  assert layer_plans == []
  assert "tp_group" in installed
  assert block._is_tp_sharded is True
  assert getattr(block, "_cache_dit_tp_plan", None) is None
  attention = block.layers[0].attention
  assert attention.num_heads_q == 2
  assert attention.num_heads_kv == 1
  assert attention.sinks.shape == (config.num_heads_q, )
  assert attention.linear_qkv.weight.shape == (3 * (16 + 2 * 8), config.hidden_size)
  moe = block.layers[1].mlp.moe_mlp
  assert moe.local_heads == 2
  assert moe.head_start == rank * 2
  assert moe.W_gate_up.shape[0] == 2 * config.moe.num_experts
  assert moe.router.weight.shape == (2 * config.moe.num_experts, config.moe_width //
                                     config.moe.num_heads)


def test_shard_for_tp_refuses_non_formal_tp_degree():
  """The block only accepts the formal TP8 degree for in-place sharding."""

  block = Magi2FormalTransformerBlock(tiny_config())
  with pytest.raises(NotImplementedError, match="tp=8"):
    block.shard_for_tp(Magi2ParallelGroup(None, 2, 0, replicated_sequence=True))
  assert block._is_tp_sharded is False


def test_validate_formal_tp_geometry_checks_heads_and_local_moe_heads():
  """TP geometry validation checks head divisibility and exactly two local MoE heads."""

  import dataclasses

  from cache_dit.models.pipelines.magi2.formal_binding import validate_formal_tp_geometry

  config = tiny_config()
  validate_formal_tp_geometry(config, 8, require_formal_tp=True)
  with pytest.raises(NotImplementedError, match="tp=8"):
    validate_formal_tp_geometry(config, 4, require_formal_tp=True)
  with pytest.raises(NotImplementedError, match="SP=1"):
    validate_formal_tp_geometry(config, 8, require_formal_tp=True, sp_size=2)
  bad_kv = dataclasses.replace(config, num_heads_kv=4)
  bad_kv.validate()
  with pytest.raises(ValueError, match="num_heads_kv"):
    validate_formal_tp_geometry(bad_kv, 8)
  bad_moe = dataclasses.replace(
    config, moe=dataclasses.replace(config.moe, num_heads=8))
  bad_moe.validate()
  with pytest.raises(ValueError, match="2 local MoE heads"):
    validate_formal_tp_geometry(bad_moe, 8)
  bad_width = dataclasses.replace(config, intermediate_size=12)
  bad_width.validate()
  with pytest.raises(ValueError, match="intermediate_size"):
    validate_formal_tp_geometry(bad_width, 8)


def _tp8_run_rank(rank: int, world: int, tolerance: float) -> None:
  import torch.distributed as dist

  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=f"tcp://localhost:{_PORT}",
                          rank=rank,
                          world_size=world)
  try:
    model = tiny_transformer(seed=11).to(device=f"cuda:{rank}")
    x, text, coords, modality, time_features = _tiny_inputs(device=f"cuda:{rank}")
    reset_magi2_groups()
    with torch.no_grad():
      reference = model(x, text, coords, modality, time_features, modality.shape[0])
    group = dist.new_group(list(range(world)))
    parallel_module.set_magi2_groups(tp_group=group)
    model.shard_for_tp(parallel_module.get_magi2_tp_group())
    with torch.no_grad():
      actual = model(x, text, coords, modality, time_features, modality.shape[0])
    assert actual.shape == reference.shape
    rel = float((actual - reference).abs().max() /
                reference.abs().max().clamp_min(1e-6))
    error_tensor = torch.tensor([rel], device=f"cuda:{rank}")
    dist.all_reduce(error_tensor, op=dist.ReduceOp.MAX)
    worst = float(error_tensor.item())
    assert worst <= tolerance, f"formal TP8 rel error {worst:.3e} exceeds {tolerance:.3e}"
    if rank == 0:
      print(f"[magi2 formal tiny tp8] rel_error={worst:.3e} tol={tolerance:.3e}")
  finally:
    dist.destroy_process_group()


def _tiny_inputs(device="cpu"):
  generator = torch.Generator().manual_seed(9)
  modality = torch.tensor([2, 0, 1, 0, 2, 1], device=device)
  x = torch.randn(6, 4, generator=generator).to(device)
  text = torch.randn(2, 8, generator=generator).to(device)
  coords = torch.zeros(6, 10, device=device)
  coords[:, 1:4] = torch.rand(6, 3, generator=generator).to(device) * 4
  coords[:, 4:7] = 4.0
  coords[:, 7:10] = 4.0
  time_features = torch.randn(6, 64, generator=generator).to(device)
  return x, text, coords, modality, time_features


def test_formal_tp8_tiny_parity_gpu():
  """Eight-rank TP8 formal tiny parity (opt-in GPU test; run by Lead on GPU 0-7)."""

  if os.environ.get("CACHE_DIT_MAGI2_GPU_TESTS") != "1":
    pytest.skip("MAGI-2 GPU tests are opt-in; set CACHE_DIT_MAGI2_GPU_TESTS=1 to run")
  if torch.cuda.device_count() < 8:
    pytest.skip("formal MAGI-2 TP8 tiny parity needs eight CUDA devices")
  mp.spawn(_tp8_run_rank, args=(8, 3e-2), nprocs=8, join=True)
