"""CPU/Gloo functional parity for the default FLUX.1-dev parallel paths.

Builds a tiny random-weight ``FluxTransformer2DModel`` (the FLUX.1-dev transformer definition) and
runs one forward for each default path: TP2, Ulysses2 and hybrid TP2+Ulysses2. Every rank compares
its output with the same tiny model's single-rank baseline, and each mode asserts the default
backend / DTensor / context-parallel contracts so a deleted or silently rerouted default path fails.
"""

import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import FluxTransformer2DModel
from torch.distributed.tensor import DTensor

from cache_dit import DBCacheConfig, ParallelismConfig, enable_cache
from cache_dit.distributed.backend import ParallelismBackend

_HEADS = 4
_HEAD_DIM = 8
_IN_CHANNELS = 4
_JOINT_ATTENTION_DIM = 8
_POOLED_PROJECTION_DIM = 8
_SEQ = 8
_TEXT = 8
_TP_SIZE = 2
_ULYSSES_SIZE = 2
_RTOL = 1e-4
_ATOL = 1e-4
_TIMEOUT = timedelta(seconds=90)

# mode -> (world_size, ParallelismConfig kwargs, expected default backend)
_MODES = {
  "tp": (2, {
    "tp_size": _TP_SIZE
  }, ParallelismBackend.NATIVE_PYTORCH),
  "ulysses": (2, {
    "ulysses_size": _ULYSSES_SIZE
  }, ParallelismBackend.CACHE_DIT),
  "tp_ulysses": (4, {
    "tp_size": _TP_SIZE,
    "ulysses_size": _ULYSSES_SIZE,
  }, ParallelismBackend.NATIVE_HYBRID),
}


def _build_tiny_flux() -> FluxTransformer2DModel:
  torch.manual_seed(0)
  return FluxTransformer2DModel(
    patch_size=1,
    in_channels=_IN_CHANNELS,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=_HEAD_DIM,
    num_attention_heads=_HEADS,
    joint_attention_dim=_JOINT_ATTENTION_DIM,
    pooled_projection_dim=_POOLED_PROJECTION_DIM,
    axes_dims_rope=[2, 2, 4],
  ).eval()


def _inputs() -> dict:
  generator = torch.Generator().manual_seed(3)
  return {
    "hidden_states": torch.randn(1, _SEQ, _IN_CHANNELS, generator=generator),
    "encoder_hidden_states": torch.randn(1, _TEXT, _JOINT_ATTENTION_DIM, generator=generator),
    "pooled_projections": torch.randn(1, _POOLED_PROJECTION_DIM, generator=generator),
    "timestep": torch.tensor([1.0]),
    "img_ids": torch.zeros(_SEQ, 3),
    "txt_ids": torch.zeros(_TEXT, 3),
    "return_dict": False,
  }


def _assert_dtensor_sharded(name: str, module: torch.nn.Module, tp_size: int,
                            rowwise: bool) -> None:
  weight = module.weight
  assert isinstance(weight, DTensor), f"{name}.weight must stay a DTensor on the default TP path"
  local = weight.to_local()
  if rowwise:
    assert local.shape[1] * tp_size == weight.shape[1], (name, local.shape, weight.shape)
  else:
    assert local.shape[0] * tp_size == weight.shape[0], (name, local.shape, weight.shape)


def _assert_default_path_contract(transformer: FluxTransformer2DModel, mode: str,
                                  expected_backend: ParallelismBackend) -> None:
  assert getattr(transformer, "_is_parallelized", False) is True
  assert transformer._parallelism_config.backend is expected_backend

  block = transformer.transformer_blocks[0]
  single_block = transformer.single_transformer_blocks[0]
  expected_heads = _HEADS // _TP_SIZE if mode in ("tp", "tp_ulysses") else _HEADS

  if mode in ("tp", "tp_ulysses"):
    for name, module, rowwise in (
      ("attn.to_q", block.attn.to_q, False),
      ("attn.to_out.0", block.attn.to_out[0], True),
      ("ff.net.0.proj", block.ff.net[0].proj, False),
      ("ff.net.2", block.ff.net[2], True),
      ("proj_mlp", single_block.proj_mlp, False),
      ("proj_out", single_block.proj_out, True),
    ):
      _assert_dtensor_sharded(name, module, _TP_SIZE, rowwise)
  else:
    assert not isinstance(block.attn.to_q.weight, DTensor)
    assert not isinstance(single_block.proj_mlp.weight, DTensor)

  if mode == "tp":
    assert getattr(transformer, "_cp_config", None) is None
  else:
    cp_config = getattr(transformer, "_cp_config", None)
    assert cp_config is not None, "context-parallel config was not installed"
    assert cp_config.ring_degree == 1
    assert cp_config.ulysses_degree == _ULYSSES_SIZE
    assert cp_config.convert_to_fp32 is True
    assert cp_config.rotate_method == "p2p"
    assert cp_config.ulysses_anything is False
    assert cp_config.ulysses_async is False
    assert cp_config.ulysses_head_chunk is False
    assert cp_config.ulysses_head_chunk_groups == 0

  assert block.attn.heads == expected_heads
  assert single_block.attn.heads == expected_heads


def _exit_rank_cleanly() -> None:
  """Skip Python interpreter teardown after a successful Gloo rank.

  ``destroy_process_group()`` does not stop Gloo ``runLoop`` threads on torch 2.x
  (reproduced on 2.16.0+cpu; upstream fix pytorch/pytorch#205282 unmerged), so they
  can release Python objects while the interpreter finalizes and abort the worker with
  ``SIGABRT``. Flushing and exiting directly keeps the completed test result from
  racing interpreter teardown.
  """
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(0)


def _run_rank(rank: int, world_size: int, rendezvous: str, mode: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    _, kwargs, expected_backend = _MODES[mode]
    transformer = _build_tiny_flux()
    inputs = _inputs()
    with torch.no_grad():
      reference = transformer(**inputs)[0].clone()

    cpu = torch.device("cpu")
    with (
        patch.object(torch.accelerator, "current_accelerator", return_value=cpu),
        patch.object(torch._C, "_get_accelerator", return_value=cpu),
    ):
      enable_cache(transformer, parallelism_config=ParallelismConfig(**kwargs))
      _assert_default_path_contract(transformer, mode, expected_backend)
      with torch.no_grad():
        output = transformer(**inputs)[0]

    assert output.shape == reference.shape, (mode, output.shape, reference.shape)
    torch.testing.assert_close(output, reference, rtol=_RTOL, atol=_ATOL)
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
@pytest.mark.parametrize("mode", list(_MODES))
def test_flux1_default_parallel_paths_cpu(tmp_path: Path, mode: str) -> None:
  """Tiny FLUX.1-dev parity for the default TP2 / Ulysses2 / TP2+Ulysses2 paths on Gloo."""

  world_size = _MODES[mode][0]
  mp.spawn(
    _run_rank,
    args=(world_size, str(tmp_path / f"{mode}-rendezvous"), mode),
    nprocs=world_size,
    join=True,
  )


class _MeshView:

  def __init__(self, size, group):
    self._size = size
    self._group = group

  def size(self):
    return self._size

  def get_group(self):
    return self._group


def _v2_cfg_dbcache_config(rdt: float = 0.2) -> DBCacheConfig:
  return DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=0,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=rdt,
    enable_seacache=False,
  )


def _perturbed_step_input(factor: float) -> dict:
  inputs = _inputs()
  inputs["hidden_states"] = inputs["hidden_states"] * factor
  inputs["encoder_hidden_states"] = inputs["encoder_hidden_states"] * factor
  return inputs


def _global_diff_ratio(pairs) -> float:
  numerator = sum((t1 - t2).abs().double().sum().item() for t1, t2 in pairs)
  denominator = sum(t1.abs().double().sum().item() for t1, _ in pairs)
  return numerator / denominator if denominator > 0 else 0.0


def _run_v2_cfg_branch_similarity_rank(rank: int, world_size: int, rendezvous: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    # All ranks create both branch groups in the same order; each rank keeps only its branch group.
    grp01 = dist.new_group([0, 1])
    grp23 = dist.new_group([2, 3])
    my_group = grp01 if rank < 2 else grp23
    factor = 1.02 if rank < 2 else 1.50

    transformer = _build_tiny_flux()
    enable_cache(transformer, cache_config=_v2_cfg_dbcache_config())
    transformer._parallelism_config = SimpleNamespace(cfg_size=2, _flat_mesh=_MeshView(2, my_group))

    manager = transformer._context_manager
    orig_similarity = manager.similarity
    orig_cfg_similarity = manager.cfg_parallel_similarity
    probes = []
    reduce_groups = []

    def wrapped_similarity(t1, t2, *, threshold, parallelized=False, prefix="Fn"):
      probes.append((t1.detach().clone(), t2.detach().clone()))
      return orig_similarity(t1, t2, threshold=threshold, parallelized=parallelized, prefix=prefix)

    def wrapped_cfg_similarity(t1, t2, *, threshold, process_group, prefix="Fn"):
      probes.append((t1.detach().clone(), t2.detach().clone()))
      return orig_cfg_similarity(t1,
                                 t2,
                                 threshold=threshold,
                                 process_group=process_group,
                                 prefix=prefix)

    orig_all_reduce = dist.all_reduce

    def recording_all_reduce(tensor, *args, **kwargs):
      group = kwargs.get("group", args[1] if len(args) > 1 else None)
      reduce_groups.append(group)
      return orig_all_reduce(tensor, *args, **kwargs)

    with (
        patch.object(manager, "similarity", wrapped_similarity),
        patch.object(manager, "cfg_parallel_similarity", wrapped_cfg_similarity),
        patch.object(dist, "all_reduce", recording_all_reduce),
        torch.no_grad(),
    ):
      transformer(**_inputs())
      assert manager.get_important_condition_threshold() == 0.0
      transformer(**_perturbed_step_input(factor))

    assert len(probes) == 1, (rank, len(probes))
    branch_probes = [None, None]
    dist.all_gather_object(branch_probes, probes[0], group=my_group)
    world_probes = [None] * world_size
    dist.all_gather_object(world_probes, probes[0], group=None)
    branch_expected = _global_diff_ratio(branch_probes)
    world_expected = _global_diff_ratio(world_probes)
    assert abs(branch_expected - world_expected) > 1e-3, (branch_expected, world_expected)

    diffs = [v for v in manager.get_residual_diffs().values() if v >= 0.0]
    assert diffs, (rank, manager.get_residual_diffs())
    assert diffs[-1] == pytest.approx(branch_expected, rel=1e-5), (rank, diffs[-1], branch_expected)
    assert reduce_groups and all(g is my_group for g in reduce_groups), (rank, reduce_groups)
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_v2_cfg_hybrid_similarity_scopes_to_branch_group(tmp_path: Path) -> None:
  """Cache v2 reduces similarity only inside each conditioning branch under cfg2 x MP2."""
  mp.spawn(
    _run_v2_cfg_branch_similarity_rank,
    args=(4, str(tmp_path / "v2cfg-hybrid-rendezvous")),
    nprocs=4,
    join=True,
  )


def _run_v2_pure_cfg_divergent_rank(rank: int, world_size: int, rendezvous: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    transformer = _build_tiny_flux()
    enable_cache(transformer, cache_config=_v2_cfg_dbcache_config())
    # Pure CFG: each conditioning branch lives on a single rank (no intra-branch MP peers).
    transformer._parallelism_config = SimpleNamespace(cfg_size=2, _flat_mesh=_MeshView(1, None))

    all_reduce_calls = []

    def forbidden_all_reduce(tensor, *args, **kwargs):
      group = kwargs.get("group", args[1] if len(args) > 1 else None)
      all_reduce_calls.append(group)
      raise AssertionError(f"unexpected all_reduce on pure CFG branch {rank}")

    with patch.object(dist, "all_reduce", forbidden_all_reduce), torch.no_grad():
      transformer(**_inputs())
      for k in range(1, 4):
        # Branch 0 holds a steady input (keeps hitting); branch 1 oscillates strongly
        # against each freshly computed anchor so it never hits.
        scale = 1.0 if rank == 0 else (0.2 if k % 2 == 1 else 2.0)
        transformer(**_perturbed_step_input(scale))

    assert all_reduce_calls == []
    manager = transformer._context_manager
    cached = list(manager.get_cached_steps())
    if rank == 0:
      assert len(cached) >= 1, cached
    else:
      assert len(cached) == 0, cached
    # Teardown fence only: runs after the no-world-collective assertions above.
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_v2_pure_cfg_no_world_collective_under_divergent_branches(tmp_path: Path) -> None:
  """Two independent CFG ranks with divergent cache trajectories must never collective."""
  mp.spawn(
    _run_v2_pure_cfg_divergent_rank,
    args=(2, str(tmp_path / "v2cfg-pure-rendezvous")),
    nprocs=2,
    join=True,
  )


def _run_v2_real_cfg_mesh_rank(rank: int, world_size: int, rendezvous: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    pc = ParallelismConfig(cfg_size=2, ulysses_size=2)
    pc._maybe_init_cfg_meshes()
    transformer = _build_tiny_flux()
    enable_cache(transformer, cache_config=_v2_cfg_dbcache_config())
    transformer._parallelism_config = pc

    reduce_groups = []
    orig_all_reduce = dist.all_reduce

    def recording_all_reduce(tensor, *args, **kwargs):
      group = kwargs.get("group", args[1] if len(args) > 1 else None)
      reduce_groups.append(group)
      return orig_all_reduce(tensor, *args, **kwargs)

    factor = 1.02 if rank < 2 else 1.50
    with patch.object(dist, "all_reduce", recording_all_reduce), torch.no_grad():
      transformer(**_inputs())
      transformer(**_perturbed_step_input(factor))

    expected_ranks = {0, 1} if rank < 2 else {2, 3}
    assert reduce_groups, rank
    for g in reduce_groups:
      assert g is not None and g is not dist.group.WORLD, (rank, g)
      assert set(dist.get_process_group_ranks(g)) == expected_ranks

    coordinators = transformer._cache_dit_v2_installer.coordinators
    assert coordinators and all(c._cache_process_group() is pc._flat_mesh.get_group()
                                for c in coordinators)
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_v2_cfg_real_parallelism_config_mesh_group(tmp_path: Path) -> None:
  """Cache v2 resolves the branch group from a real ParallelismConfig DeviceMesh."""
  mp.spawn(
    _run_v2_real_cfg_mesh_rank,
    args=(4, str(tmp_path / "v2cfg-realmesh-rendezvous")),
    nprocs=4,
    join=True,
  )


def _v2_cfg_seacache_config(rdt: float) -> DBCacheConfig:
  return DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=0,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=rdt,
    enable_seacache=True,
    seacache_mode="flow",
    # prod(feature_shape) == _SEQ (8): local tokens match global geometry, no CP gather needed.
    seacache_feature_shape=(2, 4),
    seacache_ab_schedule=tuple((0.9 - i * 0.05, 0.1 + i * 0.05) for i in range(8)),
  )


def _run_v2_seacache_cfg_hybrid_rank(rank: int, world_size: int, rendezvous: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    pc = ParallelismConfig(cfg_size=2, ulysses_size=2)
    pc._maybe_init_cfg_meshes()
    transformer = _build_tiny_flux()
    enable_cache(transformer, cache_config=_v2_cfg_seacache_config(rdt=0.05))
    transformer._parallelism_config = pc

    manager = transformer._context_manager
    my_branch_group = pc._flat_mesh.get_group()
    orig_all_reduce = dist.all_reduce
    orig_cfg_similarity = manager.cfg_parallel_similarity
    orig_sea_similarity = manager.seacache_similarity
    orig_similarity = manager.similarity
    reduce_groups = []
    cfg_pairs = []
    sea_calls = []
    sim_calls = []

    def recording_all_reduce(tensor, *args, **kwargs):
      group = kwargs.get("group", args[1] if len(args) > 1 else None)
      reduce_groups.append(group)
      return orig_all_reduce(tensor, *args, **kwargs)

    def wrapped_cfg_similarity(t1, t2, *, threshold, process_group, prefix="Fn"):
      cfg_pairs.append((t1.detach().clone(), t2.detach().clone(), process_group))
      return orig_cfg_similarity(t1,
                                 t2,
                                 threshold=threshold,
                                 process_group=process_group,
                                 prefix=prefix)

    def spy_sea(*args, **kwargs):
      sea_calls.append(1)
      return orig_sea_similarity(*args, **kwargs)

    def spy_sim(*args, **kwargs):
      sim_calls.append(1)
      return orig_similarity(*args, **kwargs)

    factor = 1.02 if rank < 2 else 1.50
    with (
        patch.object(dist, "all_reduce", recording_all_reduce),
        patch.object(manager, "cfg_parallel_similarity", wrapped_cfg_similarity),
        patch.object(manager, "seacache_similarity", spy_sea),
        patch.object(manager, "similarity", spy_sim),
        torch.no_grad(),
    ):
      transformer(**_inputs())
      assert manager.get_important_condition_threshold() == 0.0
      transformer(**_perturbed_step_input(factor))

    expected_ranks = {0, 1} if rank < 2 else {2, 3}
    assert reduce_groups, (rank, reduce_groups)
    for g in reduce_groups:
      assert g is not None and g is not dist.group.WORLD, (rank, g)
      assert set(dist.get_process_group_ranks(g)) == expected_ranks, (rank, g)
    assert cfg_pairs, (rank, len(cfg_pairs))
    for _, _, pg in cfg_pairs:
      assert pg is my_branch_group, (rank, pg)
    assert sea_calls == [], (rank, sea_calls)
    assert sim_calls == [], (rank, sim_calls)

    # Outside the all_reduce patch: verify branch-scoped SEA diff ratio and decisions.
    branch_cfg_pairs = [None, None]
    dist.all_gather_object(branch_cfg_pairs, [(t1, t2) for t1, t2, _ in cfg_pairs],
                           group=my_branch_group)
    flat_branch_pairs = [pair for sublist in branch_cfg_pairs for pair in sublist]
    branch_expected = _global_diff_ratio(flat_branch_pairs)

    diffs = [v for v in manager.get_residual_diffs().values() if v >= 0.0]
    assert diffs, (rank, manager.get_residual_diffs())
    assert diffs[-1] == pytest.approx(branch_expected, rel=1e-5), (rank, diffs[-1], branch_expected)

    cached = list(manager.get_cached_steps())
    if rank < 2:
      assert len(cached) >= 1, (rank, cached, branch_expected)
    else:
      assert cached == [], (rank, cached, branch_expected)
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_v2_seacache_cfg_hybrid_scopes_to_branch_group(tmp_path: Path) -> None:
  """Cache v2 SeaCache reduces over each branch MP group; branch ranks hold identical inputs."""
  mp.spawn(
    _run_v2_seacache_cfg_hybrid_rank,
    args=(4, str(tmp_path / "v2cfg-sea-hybrid-rendezvous")),
    nprocs=4,
    join=True,
  )


def _run_v2_seacache_pure_cfg_divergent_rank(rank: int, world_size: int, rendezvous: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    transformer = _build_tiny_flux()
    enable_cache(transformer, cache_config=_v2_cfg_seacache_config(rdt=0.5))
    transformer._parallelism_config = SimpleNamespace(cfg_size=2, _flat_mesh=_MeshView(1, None))

    all_reduce_calls = []
    sea_parallelized = []
    orig_sea = transformer._context_manager.seacache_similarity

    def spy_sea(t1, t2, *, threshold, parallelized=False, prefix="Fn"):
      sea_parallelized.append(parallelized)
      return orig_sea(t1, t2, threshold=threshold, parallelized=parallelized, prefix=prefix)

    def forbidden_all_reduce(tensor, *args, **kwargs):
      all_reduce_calls.append(1)
      raise AssertionError(f"unexpected all_reduce on pure CFG SeaCache branch {rank}")

    with (
        patch.object(transformer._context_manager, "seacache_similarity", spy_sea),
        patch.object(dist, "all_reduce", forbidden_all_reduce),
        torch.no_grad(),
    ):
      transformer(**_inputs())
      for k in range(1, 5):
        scale = 1.0 if rank == 0 else (0.2 if k % 2 == 1 else 2.0)
        transformer(**_perturbed_step_input(scale))

    assert all_reduce_calls == []
    assert sea_parallelized and all(p is False for p in sea_parallelized), (rank, sea_parallelized)
    cached = list(transformer._context_manager.get_cached_steps())
    if rank == 0:
      assert len(cached) >= 1, (rank, cached)
    else:
      assert cached == [], (rank, cached)
    # Teardown fence only: runs after the no-world-collective assertions above.
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_v2_seacache_pure_cfg_no_world_collective_under_divergent_branches(tmp_path: Path) -> None:
  """Pure CFG branches with SeaCache never all-reduce and keep independent decisions."""
  mp.spawn(
    _run_v2_seacache_pure_cfg_divergent_rank,
    args=(2, str(tmp_path / "v2cfg-sea-pure-rendezvous")),
    nprocs=2,
    join=True,
  )


def _tiny_flux2():
  """Build a tiny ``Flux2Transformer2DModel`` that also matches PyPI diffusers 0.44."""
  from diffusers import Flux2Transformer2DModel

  torch.manual_seed(0)
  return Flux2Transformer2DModel(
    patch_size=1,
    in_channels=_IN_CHANNELS,
    out_channels=_IN_CHANNELS,
    num_layers=1,
    num_single_layers=1,
    attention_head_dim=_HEAD_DIM,
    num_attention_heads=_HEADS,
    joint_attention_dim=_JOINT_ATTENTION_DIM,
    axes_dims_rope=(2, 2, 2, 2),
  ).eval()


def _flux2_inputs() -> dict:
  generator = torch.Generator().manual_seed(3)
  return {
    "hidden_states": torch.randn(1, _SEQ, _IN_CHANNELS, generator=generator),
    "encoder_hidden_states": torch.randn(1, _TEXT, _JOINT_ATTENTION_DIM, generator=generator),
    "timestep": torch.tensor([1.0]),
    "img_ids": torch.zeros(_SEQ, 4),
    "txt_ids": torch.zeros(_TEXT, 4),
    "guidance": torch.tensor([1.0]),
    "return_dict": False,
  }


def _seeded_linear(linear: torch.nn.Linear) -> None:
  with torch.no_grad():
    linear.weight.copy_(torch.randn_like(linear.weight))
    if linear.bias is not None:
      linear.bias.copy_(torch.randn_like(linear.bias))


def _snapshot(module: torch.nn.Module) -> dict:
  return {name: param.detach().clone() for name, param in module.named_parameters()}


def _assert_weights_equal(module: torch.nn.Module, expected: dict) -> None:
  for name, param in module.named_parameters():
    assert torch.equal(param, expected[name]), name


def _assert_layout_records_cleared(module: torch.nn.Module) -> None:
  for submodule in module.modules():
    assert "_cache_dit_tp_weight_layout" not in submodule.__dict__, type(submodule).__name__


def _with_parallel_session(owner: torch.nn.Module, rearrange) -> None:
  """Run planner work inside cache-dit's own session scope, like ``_apply_legacy`` does."""
  from cache_dit.distributed.teardown import record_parallel_teardown

  with record_parallel_teardown(owner):
    rearrange()


class _Flux2ToyFeedForward(torch.nn.Module):

  def __init__(self, dim: int, hidden_dim: int):
    super().__init__()
    self.linear_in = torch.nn.Linear(dim, 2 * hidden_dim, bias=False)
    self.linear_out = torch.nn.Linear(hidden_dim, dim, bias=False)


class _Flux2ToyBlock(torch.nn.Module):

  def __init__(self, dim: int = 16, hidden_dim: int = 32):
    super().__init__()
    self.ff = _Flux2ToyFeedForward(dim, hidden_dim)
    self.ff_context = _Flux2ToyFeedForward(dim, hidden_dim)


class _Flux2ToyAttn(torch.nn.Module):

  def __init__(self, inner_dim: int, mlp_hidden_dim: int, mlp_mult_factor: int, out_dim: int):
    super().__init__()
    self.inner_dim = inner_dim
    self.mlp_hidden_dim = mlp_hidden_dim
    self.mlp_mult_factor = mlp_mult_factor
    self.to_qkv_mlp_proj = torch.nn.Linear(inner_dim,
                                           3 * inner_dim + mlp_hidden_dim * mlp_mult_factor,
                                           bias=False)
    self.to_out = torch.nn.Linear(inner_dim + mlp_hidden_dim, out_dim, bias=False)


class _Flux2ToySingleBlock(torch.nn.Module):

  def __init__(self, inner_dim: int = 16, mlp_hidden_dim: int = 48, out_dim: int = 8):
    super().__init__()
    self.attn = _Flux2ToyAttn(inner_dim, mlp_hidden_dim, 2, out_dim)


class _Flux3ToyBlock(torch.nn.Module):

  def __init__(self, dim: int = 16, inner_dim: int = 32):
    super().__init__()
    self.ff = torch.nn.Module()
    self.ff.linear_in = torch.nn.Linear(dim, 2 * inner_dim, bias=True)


class _ProjectionHolder(torch.nn.Module):

  def __init__(self, dim: int = 32, out_dim: int = 64):
    super().__init__()
    self.proj = torch.nn.Linear(dim, out_dim, bias=False)


class _MochiToyBlock(torch.nn.Module):

  def __init__(self, dim: int = 32, out_dim: int = 64):
    super().__init__()
    self.ff = torch.nn.Module()
    self.ff.net = torch.nn.ModuleList([_ProjectionHolder(dim, out_dim), torch.nn.Identity()])
    self.ff_context = torch.nn.Module()
    self.ff_context.net = torch.nn.ModuleList(
      [_ProjectionHolder(dim, out_dim), torch.nn.Identity()])


class _ProjOutToyBlock(torch.nn.Module):

  def __init__(self, hidden_dim: int = 32, mlp_dim: int = 96, out_dim: int = 8):
    super().__init__()
    self.attn = torch.nn.Module()
    self.attn.to_q = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
    self.proj_out = torch.nn.Linear(hidden_dim + mlp_dim, out_dim, bias=False)


class _OvisToySingleBlock(torch.nn.Module):

  def __init__(self, hidden_dim: int = 32, mlp_dim: int = 96, out_dim: int = 8):
    super().__init__()
    self.attn = torch.nn.Module()
    self.attn.to_q = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
    self.proj_out = torch.nn.Linear(hidden_dim + mlp_dim, out_dim, bias=False)
    self.proj_mlp = torch.nn.Linear(hidden_dim, 2 * mlp_dim, bias=False)


def test_flux2_weight_layout_restore_is_bit_exact_and_idempotent() -> None:
  """FLUX.2 in-place layouts reject a second pass and restore the exact weights on teardown."""
  from cache_dit.distributed.dispatch import remove_parallelism_stats
  from cache_dit.distributed.transformers.flux2 import Flux2TensorParallelismPlanner

  model = _tiny_flux2()
  inputs = _flux2_inputs()
  original = _snapshot(model)
  with torch.no_grad():
    baseline = model(**inputs)[0].clone()
  block = model.transformer_blocks[0]
  single = model.single_transformer_blocks[0]

  def _rearrange() -> None:
    Flux2TensorParallelismPlanner.rearrange_feedforward_weight(block, _TP_SIZE)
    Flux2TensorParallelismPlanner.rearrange_singleblock_weight(single, _TP_SIZE)

  _with_parallel_session(model, _rearrange)
  assert not torch.equal(block.ff.linear_in.weight,
                         original["transformer_blocks.0.ff.linear_in.weight"])
  assert not torch.equal(single.attn.to_qkv_mlp_proj.weight,
                         original["single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"])
  assert not torch.equal(single.attn.to_out.weight,
                         original["single_transformer_blocks.0.attn.to_out.weight"])
  with torch.no_grad():
    rearranged = model(**inputs)[0].clone()
  assert not torch.equal(rearranged, baseline)

  # A second rearrangement before remove_parallelism_stats must fail before mutating weights.
  mutated = _snapshot(model)
  with pytest.raises(RuntimeError, match="remove_parallelism_stats"):
    Flux2TensorParallelismPlanner.rearrange_feedforward_weight(block, _TP_SIZE)
  with pytest.raises(RuntimeError, match="remove_parallelism_stats"):
    Flux2TensorParallelismPlanner.rearrange_singleblock_weight(single, _TP_SIZE)
  _assert_weights_equal(model, mutated)

  model._is_parallelized = True
  remove_parallelism_stats(model)
  _assert_weights_equal(model, original)
  _assert_layout_records_cleared(model)
  assert not hasattr(model, "_cache_dit_parallel_session")
  with torch.no_grad():
    assert torch.equal(model(**inputs)[0], baseline)

  # Once restored, the layouts can be applied and removed again bit-exactly.
  _with_parallel_session(model, _rearrange)
  with torch.no_grad():
    assert torch.equal(model(**inputs)[0], rearranged)
  model._is_parallelized = True
  remove_parallelism_stats(model)
  _assert_weights_equal(model, original)
  assert not hasattr(model, "_cache_dit_parallel_session")
  with torch.no_grad():
    assert torch.equal(model(**inputs)[0], baseline)


def test_planner_weight_rearrangements_roundtrip_and_guard() -> None:
  """Every FLUX-family in-place layout is idempotent-guarded and restores bit-exactly."""
  from cache_dit.distributed.dispatch import remove_parallelism_stats
  from cache_dit.distributed.transformers.flux import FluxTensorParallelismPlanner
  from cache_dit.distributed.transformers.flux3 import Flux3TensorParallelismPlanner
  from cache_dit.distributed.transformers.longcat_image import (LongCatImageTensorParallelismPlanner
                                                                )
  from cache_dit.distributed.transformers.mochi import MochiTensorParallelismPlanner
  from cache_dit.distributed.transformers.ovis_image import (rearrange_ffn_0_swiglu_proj_weight,
                                                             rearrange_proj_mlp_weight,
                                                             rearrange_proj_out_weight)

  # FLUX.1 on the real tiny model: rearrange -> guard -> teardown -> bit-exact forward.
  torch.manual_seed(5)
  transformer = _build_tiny_flux()
  inputs = _inputs()
  original = _snapshot(transformer)
  with torch.no_grad():
    baseline = transformer(**inputs)[0].clone()
  single = transformer.single_transformer_blocks[0]
  _with_parallel_session(
    transformer, lambda: FluxTensorParallelismPlanner.rearrange_proj_out_weight(single, _TP_SIZE))
  assert not torch.equal(single.proj_out.weight,
                         original["single_transformer_blocks.0.proj_out.weight"])
  with pytest.raises(RuntimeError, match="remove_parallelism_stats"):
    FluxTensorParallelismPlanner.rearrange_proj_out_weight(single, _TP_SIZE)
  transformer._is_parallelized = True
  remove_parallelism_stats(transformer)
  _assert_weights_equal(transformer, original)
  _assert_layout_records_cleared(transformer)
  with torch.no_grad():
    assert torch.equal(transformer(**inputs)[0], baseline)

  def _roundtrip(owner: torch.nn.Module, rearrange) -> None:
    snapshot = _snapshot(owner)
    _with_parallel_session(owner, rearrange)
    assert any(not torch.equal(param, snapshot[name])
               for name, param in owner.named_parameters()), type(owner).__name__
    mutated = _snapshot(owner)
    with pytest.raises(RuntimeError, match="remove_parallelism_stats"):
      rearrange()
    _assert_weights_equal(owner, mutated)
    owner._is_parallelized = True
    remove_parallelism_stats(owner)
    _assert_weights_equal(owner, snapshot)
    _assert_layout_records_cleared(owner)
    assert not hasattr(owner, "_cache_dit_parallel_session")
    _with_parallel_session(owner, rearrange)
    owner._is_parallelized = True
    remove_parallelism_stats(owner)
    _assert_weights_equal(owner, snapshot)
    assert not hasattr(owner, "_cache_dit_parallel_session")

  flux_block = _ProjOutToyBlock()
  for linear in (flux_block.attn.to_q, flux_block.proj_out):
    _seeded_linear(linear)
  _roundtrip(flux_block,
             lambda: FluxTensorParallelismPlanner.rearrange_proj_out_weight(flux_block, _TP_SIZE))

  flux3_block = _Flux3ToyBlock()
  _seeded_linear(flux3_block.ff.linear_in)
  _roundtrip(flux3_block,
             lambda: Flux3TensorParallelismPlanner().rearrange_ffn_weight(flux3_block, _TP_SIZE))

  mochi_block = _MochiToyBlock()
  for linear in (mochi_block.ff.net[0].proj, mochi_block.ff_context.net[0].proj):
    _seeded_linear(linear)
  _roundtrip(
    mochi_block,
    lambda: MochiTensorParallelismPlanner.rearrange_feedforward_weight(mochi_block, _TP_SIZE))

  longcat_block = _ProjOutToyBlock()
  for linear in (longcat_block.attn.to_q, longcat_block.proj_out):
    _seeded_linear(linear)
  _roundtrip(
    longcat_block,
    lambda: LongCatImageTensorParallelismPlanner.rearrange_proj_out_weight(longcat_block, _TP_SIZE))

  ovis_out_block = _OvisToySingleBlock()
  for linear in (ovis_out_block.attn.to_q, ovis_out_block.proj_out):
    _seeded_linear(linear)
  _roundtrip(ovis_out_block, lambda: rearrange_proj_out_weight(ovis_out_block, _TP_SIZE))

  ovis_mlp_block = _OvisToySingleBlock()
  _seeded_linear(ovis_mlp_block.proj_mlp)
  _roundtrip(ovis_mlp_block, lambda: rearrange_proj_mlp_weight(ovis_mlp_block, _TP_SIZE))

  ovis_ffn_proj = torch.nn.Linear(32, 128, bias=False)
  _seeded_linear(ovis_ffn_proj)
  _roundtrip(ovis_ffn_proj, lambda: rearrange_ffn_0_swiglu_proj_weight(ovis_ffn_proj, _TP_SIZE))

  flux2_block = _Flux2ToyBlock(dim=8, hidden_dim=8)
  for linear in (flux2_block.ff.linear_in, flux2_block.ff_context.linear_in):
    _seeded_linear(linear)
  from cache_dit.distributed.transformers.flux2 import Flux2TensorParallelismPlanner
  _roundtrip(
    flux2_block,
    lambda: Flux2TensorParallelismPlanner.rearrange_feedforward_weight(flux2_block, _TP_SIZE))

  flux2_single = _Flux2ToySingleBlock()
  _seeded_linear(flux2_single.attn.to_qkv_mlp_proj)
  _seeded_linear(flux2_single.attn.to_out)
  _roundtrip(
    flux2_single,
    lambda: Flux2TensorParallelismPlanner.rearrange_singleblock_weight(flux2_single, _TP_SIZE))


def test_remove_parallelism_stats_state_cleanup_and_preserve_semantics() -> None:
  """Teardown clears the parallel state whitelist while honouring the CFG preserve flag."""
  from cache_dit.distributed.dispatch import remove_parallelism_stats
  from cache_dit.distributed.transformers.flux2 import Flux2TensorParallelismPlanner

  state_attrs = (
    "_is_parallelized",
    "_parallelism_config",
    "_rowwise_layers",
    "_colwise_layers",
    "_tp_layer_style_flags",
    "_extra_parallel_modules",
  )
  toy = torch.nn.Linear(4, 4)
  toy._is_parallelized = True
  toy._parallelism_config = SimpleNamespace(tp_size=2)
  toy._rowwise_layers = ["fc"]
  toy._colwise_layers = ["q"]
  toy._tp_layer_style_flags = {"fc": (False, True)}
  toy._cp_requires_min_bn_blocks = 1
  toy._extra_parallel_modules = []
  runtime = object()
  sp_hooks = {"sentinel": object()}
  toy._cache_dit_tp_runtime = runtime
  toy._cache_dit_tp_sp_hooks = sp_hooks

  remove_parallelism_stats(toy)
  for attr in state_attrs:
    assert not hasattr(toy, attr), attr
  # CP arm state stays attached while its hooks survive; a later CP enable re-runs the planner.
  assert toy._cp_requires_min_bn_blocks == 1
  assert toy._cache_dit_tp_runtime is runtime
  assert toy._cache_dit_tp_sp_hooks is sp_hooks

  class _TeardownSpy:

    def __init__(self):
      self.calls = 0

    def run(self):
      self.calls += 1

  preserved = _Flux2ToyBlock(dim=8, hidden_dim=8)
  for linear in (preserved.ff.linear_in, preserved.ff_context.linear_in):
    _seeded_linear(linear)
  preserved._is_parallelized = True
  preserved._parallelism_config = SimpleNamespace(tp_size=2)
  preserved._rowwise_layers = ["ff.linear_out"]
  preserved._cache_dit_preserve_model_parallel = True
  _with_parallel_session(
    preserved,
    lambda: Flux2TensorParallelismPlanner.rearrange_feedforward_weight(preserved, _TP_SIZE))
  session = preserved._cache_dit_parallel_session
  spy = _TeardownSpy()
  session.teardown = spy
  rearranged = _snapshot(preserved)

  remove_parallelism_stats(preserved)
  assert spy.calls == 0
  assert preserved._is_parallelized is True
  assert preserved._rowwise_layers == ["ff.linear_out"]
  assert preserved._cache_dit_parallel_session is session
  _assert_weights_equal(preserved, rearranged)
  assert "_cache_dit_tp_weight_layout" in preserved.ff.linear_in.__dict__


def test_remove_parallelism_stats_guards_external_and_disable_cache_paths() -> None:
  """Only cache-dit sessions are torn down; duck-typed and light releases stay untouched."""
  from cache_dit.distributed.dispatch import remove_parallelism_stats
  from cache_dit.distributed.teardown import ParallelSession
  from cache_dit.distributed.transformers.flux2 import Flux2TensorParallelismPlanner

  # A downstream framework that mirrors _is_parallelized/_parallelism_config without cache-dit
  # owning the weights must keep its hooks and weights intact.
  external = torch.nn.Linear(4, 4)
  marker_param = external.weight.detach().clone()
  handle = external.register_forward_pre_hook(lambda module, args: args)
  external._is_parallelized = True
  external._parallelism_config = SimpleNamespace(tp_size=2)
  external._parallelized_component = "transformer"
  remove_parallelism_stats(external)
  assert torch.equal(external.weight, marker_param)
  assert handle.id in external._forward_pre_hooks
  assert not hasattr(external, "_is_parallelized")
  assert not hasattr(external, "_parallelism_config")
  handle.remove()

  # `disable_cache` keeps the legacy bookkeeping-only cleanup: layouts and row/col markers stay,
  # and a later explicit `remove_parallelism_stats` still restores the sessioned installation.
  class _TeardownSpy:

    def __init__(self):
      self.calls = 0

    def run(self):
      self.calls += 1

  light = _Flux2ToyBlock(dim=8, hidden_dim=8)
  for linear in (light.ff.linear_in, light.ff_context.linear_in):
    _seeded_linear(linear)
  original = _snapshot(light)
  light._is_parallelized = True
  light._parallelism_config = SimpleNamespace(tp_size=2)
  light._parallelized_component = "transformer"
  light._rowwise_layers = ["ff.linear_out"]
  _with_parallel_session(
    light, lambda: Flux2TensorParallelismPlanner.rearrange_feedforward_weight(light, _TP_SIZE))
  session = light._cache_dit_parallel_session
  spy = _TeardownSpy()
  session.teardown = spy
  rearranged = _snapshot(light)

  remove_parallelism_stats(light, restore_parallelism=False)
  assert spy.calls == 0
  assert light._cache_dit_parallel_session is session
  assert light._rowwise_layers == ["ff.linear_out"]
  _assert_weights_equal(light, rearranged)
  assert "_cache_dit_tp_weight_layout" in light.ff.linear_in.__dict__
  for attr in ("_is_parallelized", "_parallelism_config", "_parallelized_component"):
    assert not hasattr(light, attr), attr

  # Even though the light release dropped `_is_parallelized`, the session alone triggers restore.
  remove_parallelism_stats(light)
  assert spy.calls == 1
  assert not hasattr(light, "_cache_dit_parallel_session")
  assert not hasattr(light, "_rowwise_layers")
  _assert_layout_records_cleared(light)
  _assert_weights_equal(light, original)

  # A cache-dit session without the preserve flag runs its teardown exactly once.
  owned = _Flux2ToyBlock(dim=8, hidden_dim=8)
  for linear in (owned.ff.linear_in, owned.ff_context.linear_in):
    _seeded_linear(linear)
  owned._is_parallelized = True
  owned_spy = _TeardownSpy()
  owned_session = ParallelSession()
  owned_session.teardown = owned_spy
  owned._cache_dit_parallel_session = owned_session
  remove_parallelism_stats(owned)
  assert owned_spy.calls == 1
  assert not hasattr(owned, "_cache_dit_parallel_session")

  # Quantized TP modules keep their quantized weights; dequantizing lets a later call restore.
  quantized = _Flux2ToyBlock(dim=8, hidden_dim=8)
  for linear in (quantized.ff.linear_in, quantized.ff_context.linear_in):
    _seeded_linear(linear)
  quantized_original = _snapshot(quantized)
  quantized._is_parallelized = True
  quantized._is_quantized = True
  _with_parallel_session(
    quantized,
    lambda: Flux2TensorParallelismPlanner.rearrange_feedforward_weight(quantized, _TP_SIZE))
  quantized_session = quantized._cache_dit_parallel_session
  quantized_spy = _TeardownSpy()
  quantized_session.teardown = quantized_spy
  quantized_rearranged = _snapshot(quantized)

  remove_parallelism_stats(quantized)
  assert quantized_spy.calls == 0
  assert quantized._cache_dit_parallel_session is quantized_session
  assert "_cache_dit_tp_weight_layout" in quantized.ff.linear_in.__dict__
  _assert_weights_equal(quantized, quantized_rearranged)
  assert not hasattr(quantized, "_is_parallelized")

  quantized._is_quantized = False
  remove_parallelism_stats(quantized)
  assert quantized_spy.calls == 1
  assert not hasattr(quantized, "_cache_dit_parallel_session")
  _assert_layout_records_cleared(quantized)
  _assert_weights_equal(quantized, quantized_original)


def _run_tp_teardown_rank(rank: int, world_size: int, rendezvous: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    from cache_dit.distributed.dispatch import remove_parallelism_stats
    from cache_dit.distributed.transformers.flux import FluxTensorParallelismPlanner

    transformer = _build_tiny_flux()
    inputs = _inputs()
    original = _snapshot(transformer)
    with torch.no_grad():
      baseline = transformer(**inputs)[0].clone()

    cpu = torch.device("cpu")
    with (
        patch.object(torch.accelerator, "current_accelerator", return_value=cpu),
        patch.object(torch._C, "_get_accelerator", return_value=cpu),
    ):
      enable_cache(transformer, parallelism_config=ParallelismConfig(tp_size=_TP_SIZE))
      for attr in ("_rowwise_layers", "_colwise_layers", "_tp_layer_style_flags"):
        assert hasattr(transformer, attr), attr
      with torch.no_grad():
        first = transformer(**inputs)[0].clone()
      torch.testing.assert_close(first, baseline, rtol=_RTOL, atol=_ATOL)

      runtime = object()
      sp_hooks = {"sentinel": object()}
      transformer._cache_dit_tp_runtime = runtime
      transformer._cache_dit_tp_sp_hooks = sp_hooks
      remove_parallelism_stats(transformer)
      for attr in (
          "_is_parallelized",
          "_parallelism_config",
          "_rowwise_layers",
          "_colwise_layers",
          "_tp_layer_style_flags",
      ):
        assert not hasattr(transformer, attr), attr
      assert transformer._cache_dit_tp_runtime is runtime
      assert transformer._cache_dit_tp_sp_hooks is sp_hooks
      del transformer._cache_dit_tp_runtime
      del transformer._cache_dit_tp_sp_hooks
      for name, param in transformer.named_parameters():
        assert not isinstance(param, DTensor), name
        assert torch.equal(param, original[name]), name
      assert transformer.transformer_blocks[0].attn.heads == _HEADS
      assert transformer.single_transformer_blocks[0].attn.heads == _HEADS
      _assert_layout_records_cleared(transformer)
      with torch.no_grad():
        restored = transformer(**inputs)[0].clone()
      assert torch.equal(restored, baseline)

      enable_cache(transformer, parallelism_config=ParallelismConfig(tp_size=_TP_SIZE))
      single = transformer.single_transformer_blocks[0]
      with pytest.raises(RuntimeError, match="remove_parallelism_stats"):
        FluxTensorParallelismPlanner.rearrange_proj_out_weight(single, _TP_SIZE)
      with torch.no_grad():
        second = transformer(**inputs)[0].clone()
      torch.testing.assert_close(second, first, rtol=_RTOL, atol=_ATOL)
      remove_parallelism_stats(transformer)
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_tp2_enable_remove_restores_baseline_and_reenable(tmp_path: Path) -> None:
  """TP2 teardown unshards legacy DTensor weights, restores heads and allows re-enabling."""
  mp.spawn(
    _run_tp_teardown_rank,
    args=(2, str(tmp_path / "tp-teardown-rendezvous")),
    nprocs=2,
    join=True,
  )


def _run_cp_teardown_rank(rank: int, world_size: int, rendezvous: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    from cache_dit.distributed.dispatch import remove_parallelism_stats

    transformer = _build_tiny_flux()
    inputs = _inputs()
    with torch.no_grad():
      baseline = transformer(**inputs)[0].clone()

    cpu = torch.device("cpu")
    with (
        patch.object(torch.accelerator, "current_accelerator", return_value=cpu),
        patch.object(torch._C, "_get_accelerator", return_value=cpu),
    ):
      enable_cache(transformer, parallelism_config=ParallelismConfig(ulysses_size=2))
      with torch.no_grad():
        first = transformer(**inputs)[0].clone()
      torch.testing.assert_close(first, baseline, rtol=_RTOL, atol=_ATOL)
      remove_parallelism_stats(transformer)
      with torch.no_grad():
        after_remove = transformer(**inputs)[0].clone()
      torch.testing.assert_close(after_remove, baseline, rtol=_RTOL, atol=_ATOL)
      enable_cache(transformer, parallelism_config=ParallelismConfig(ulysses_size=2))
      with torch.no_grad():
        second = transformer(**inputs)[0].clone()
      torch.testing.assert_close(second, baseline, rtol=_RTOL, atol=_ATOL)
      remove_parallelism_stats(transformer)
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_cp2_enable_remove_reenable_no_hook_collision(tmp_path: Path) -> None:
  """CP2 can be disabled and re-enabled in one process without duplicate CP hook names."""
  mp.spawn(
    _run_cp_teardown_rank,
    args=(2, str(tmp_path / "cp-teardown-rendezvous")),
    nprocs=2,
    join=True,
  )


def _run_flux2_tp_teardown_rank(rank: int, world_size: int, rendezvous: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    from cache_dit.distributed.dispatch import remove_parallelism_stats
    from cache_dit.distributed.transformers.flux2 import Flux2TensorParallelismPlanner

    transformer = _tiny_flux2()
    inputs = _flux2_inputs()
    original = _snapshot(transformer)
    with torch.no_grad():
      baseline = transformer(**inputs)[0].clone()

    cpu = torch.device("cpu")
    with (
        patch.object(torch.accelerator, "current_accelerator", return_value=cpu),
        patch.object(torch._C, "_get_accelerator", return_value=cpu),
    ):
      enable_cache(transformer, parallelism_config=ParallelismConfig(tp_size=_TP_SIZE))
      block = transformer.transformer_blocks[0]
      single = transformer.single_transformer_blocks[0]
      # Both Colwise (shard dim 0) and Rowwise (shard dim 1) layouts are active and recorded.
      assert isinstance(block.ff.linear_in.weight, DTensor)
      assert isinstance(single.attn.to_qkv_mlp_proj.weight, DTensor)
      assert isinstance(single.attn.to_out.weight, DTensor)
      for module in (block.ff.linear_in, block.ff_context.linear_in, single.attn.to_qkv_mlp_proj,
                     single.attn.to_out):
        assert "_cache_dit_tp_weight_layout" in module.__dict__
      with torch.no_grad():
        first = transformer(**inputs)[0].clone()
      torch.testing.assert_close(first, baseline, rtol=_RTOL, atol=_ATOL)

      with pytest.raises(RuntimeError, match="remove_parallelism_stats"):
        Flux2TensorParallelismPlanner.rearrange_singleblock_weight(single, _TP_SIZE)
      remove_parallelism_stats(transformer)
      for attr in ("_is_parallelized", "_rowwise_layers", "_colwise_layers",
                   "_tp_layer_style_flags"):
        assert not hasattr(transformer, attr), attr
      for name, param in transformer.named_parameters():
        assert not isinstance(param, DTensor), name
        assert torch.equal(param, original[name]), name
      _assert_layout_records_cleared(transformer)
      with torch.no_grad():
        restored = transformer(**inputs)[0].clone()
      assert torch.equal(restored, baseline)

      enable_cache(transformer, parallelism_config=ParallelismConfig(tp_size=_TP_SIZE))
      with torch.no_grad():
        second = transformer(**inputs)[0].clone()
      torch.testing.assert_close(second, first, rtol=_RTOL, atol=_ATOL)
      remove_parallelism_stats(transformer)
    dist.barrier()
  finally:
    dist.destroy_process_group()
  _exit_rank_cleanly()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_flux2_tp2_enable_remove_restores_mixed_shard_layouts(tmp_path: Path) -> None:
  """TP2 teardown restores mixed dim0/dim1 FLUX.2 sharded layouts bit-exactly."""
  mp.spawn(
    _run_flux2_tp_teardown_rank,
    args=(2, str(tmp_path / "flux2-tp-teardown-rendezvous")),
    nprocs=2,
    join=True,
  )


def _ap_tp_allow_native_backend(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


def _ap_tp_quantized_transformer(*, with_plan: bool = True, with_result: bool = True):
  from cache_dit.quantization import QuantizeConfig

  transformer = torch.nn.Module()
  transformer.proj = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
  transformer._is_quantized = True
  transformer._quantize_config = QuantizeConfig(backend="cache_dit",
                                                quant_type="nvfp4",
                                                regional_quantize=False,
                                                exclude_layers=[])
  transformer._fp8_quantized_layers = ("proj", )
  if with_plan:
    transformer._auto_precision_plan = {"format_version": 1, "topology": {"world_size": 1}}
  if with_result:
    transformer._auto_precision_result = {"policy": "fixed_role"}
  return transformer


def _ap_tp_identity_planner():
  from cache_dit.distributed.transformers.register import TensorParallelismPlanner

  class _IdentityPlanner(TensorParallelismPlanner):

    def _apply(self, transformer, parallelism_config, **kwargs):
      del parallelism_config, kwargs
      return transformer, []

  return _IdentityPlanner()


def _ap_tp_spy_register_info(monkeypatch: pytest.MonkeyPatch) -> list[str]:
  import cache_dit.distributed.transformers.register as register_mod

  messages: list[str] = []

  def _spy(msg, *args, **kwargs):
    del kwargs
    messages.append(msg % args if args else str(msg))

  monkeypatch.setattr(register_mod.logger, "info", _spy)
  return messages


def test_tp_reshard_drops_stale_auto_precision_plan_native_runtime(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Native runtime TP re-sharding invalidates auto-precision provenance and logs once."""
  import cache_dit.quantization.shard as shard_mod
  from cache_dit.distributed.config import force_native_tp_runtime

  calls: list[str] = []
  replayed = 1

  def _dequantize(module):
    del module
    calls.append("dequantize")
    return replayed

  def _requantize(module):
    calls.append("requantize")
    module._is_quantized = True
    return 1

  monkeypatch.setattr(shard_mod, "dequantize_native_weights", _dequantize)
  monkeypatch.setattr(shard_mod, "requantize_native_shards", _requantize)
  _ap_tp_allow_native_backend(monkeypatch)
  messages = _ap_tp_spy_register_info(monkeypatch)
  transformer = _ap_tp_quantized_transformer()
  config = transformer._quantize_config
  with force_native_tp_runtime():
    _ap_tp_identity_planner().apply(transformer, ParallelismConfig(tp_size=_TP_SIZE))
  assert calls == ["dequantize", "requantize"]
  assert not hasattr(transformer, "_auto_precision_plan")
  assert not hasattr(transformer, "_auto_precision_result")
  assert transformer._is_quantized is True
  assert transformer._quantize_config is config
  assert transformer._fp8_quantized_layers == ("proj", )
  assert len(messages) == 1
  assert "_auto_precision_plan" in messages[0]
  assert "_auto_precision_result" in messages[0]

  calls.clear()
  messages.clear()
  plain = _ap_tp_quantized_transformer(with_plan=False, with_result=False)
  with force_native_tp_runtime():
    _ap_tp_identity_planner().apply(plain, ParallelismConfig(tp_size=_TP_SIZE))
  assert calls == ["dequantize", "requantize"]
  assert not hasattr(plain, "_auto_precision_plan")
  assert not hasattr(plain, "_auto_precision_result")
  assert messages == []

  result_only = _ap_tp_quantized_transformer(with_plan=False, with_result=True)
  with force_native_tp_runtime():
    _ap_tp_identity_planner().apply(result_only, ParallelismConfig(tp_size=_TP_SIZE))
  assert not hasattr(result_only, "_auto_precision_result")
  assert len(messages) == 1
  assert "_auto_precision_result" in messages[0]

  messages.clear()
  calls.clear()
  replayed = 0
  unsharded = _ap_tp_quantized_transformer()
  with force_native_tp_runtime():
    _ap_tp_identity_planner().apply(unsharded, ParallelismConfig(tp_size=_TP_SIZE))
  assert calls == ["dequantize"]
  assert unsharded._auto_precision_plan is not None
  assert unsharded._auto_precision_result is not None
  assert messages == []


def test_tp_reshard_drops_stale_auto_precision_plan_legacy_runtime(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Legacy DTensor runtime TP re-sharding drops stale auto-precision provenance."""
  import cache_dit.quantization.native_shard as native_shard_mod

  calls: list[str] = []

  def _dequantize(module):
    del module
    calls.append("dequantize")
    return 1

  def _requantize(module):
    calls.append("requantize")
    module._is_quantized = True
    return 1

  monkeypatch.setattr(native_shard_mod, "dequantize_native_weights", _dequantize)
  monkeypatch.setattr(native_shard_mod, "requantize_native_shards", _requantize)
  _ap_tp_allow_native_backend(monkeypatch)
  messages = _ap_tp_spy_register_info(monkeypatch)
  transformer = _ap_tp_quantized_transformer()
  _ap_tp_identity_planner().apply(transformer, ParallelismConfig(tp_size=_TP_SIZE))
  assert calls == ["dequantize", "requantize"]
  assert not hasattr(transformer, "_auto_precision_plan")
  assert not hasattr(transformer, "_auto_precision_result")
  assert transformer._is_quantized is True
  assert len(messages) == 1
  assert "_auto_precision_plan" in messages[0]


class _FakeUlyssesMesh:
  """Minimal Ulysses mesh stand-in for CPU unit tests (no process group)."""

  def __init__(self, world_size: int):
    self.world_size = world_size
    self._group = object()
    self.get_group_calls = 0

  def get_group(self):
    self.get_group_calls += 1
    return self._group


def _quantized_cp_config(quant_kwargs: dict, **overrides):
  from cache_dit.distributed.context_parallel.config import _ContextParallelConfig

  options = {"ring_degree": 1, "ulysses_degree": 2}
  options.update(overrides)
  cfg = _ContextParallelConfig(quant_communicate_kwargs=quant_kwargs, **options)
  cfg._ulysses_mesh = _FakeUlyssesMesh(options["ulysses_degree"])
  return cfg


def _recording_forward_op(calls: list[str]):

  def _forward_op(ctx, query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa,
                  return_lse, **kwargs):
    del ctx, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, return_lse, kwargs
    calls.append("forward_op")
    return query

  return _forward_op


def _noop_backward_op():
  return lambda ctx, grad_out, *args: None


_QUANT_COMM_GQA_STRATEGIES = ("group_aligned_flash_varlen", "replicate_kv_sequence")


def _patch_gqa_path_spies(monkeypatch: pytest.MonkeyPatch, calls: list[str]):

  import cache_dit.distributed.communicate.primitives as primitives

  def _record(name, transform=None):

    def _spy(x, *args, **kwargs):
      del args, kwargs
      calls.append(name)
      return transform(x) if transform is not None else x

    return _spy

  for name in (
      "ulysses_fN_qkv_permute_quant",
      "ulysses_fN_qkv_permute_dequant",
      "ulysses_fN_o_permute_quant",
      "ulysses_fN_o_permute_dequant",
      "ulysses_fN_fused_qkv_quant",
      "ulysses_fN_fused_qkv_dequant",
      "ulysses_fN_per_token_quant",
      "ulysses_fN_per_token_dequant",
  ):
    monkeypatch.setattr(primitives, name, _record(name))
  monkeypatch.setattr(primitives, "_all_to_all_single_qkv_custom_heads",
                      _record("custom_heads_qkv"))
  monkeypatch.setattr(primitives, "_all_to_all_single_o_custom_heads", _record("custom_heads_o"))
  monkeypatch.setattr(primitives, "_get_rank_world_size", lambda group: (0, 2))
  monkeypatch.setattr(primitives, "_gather_size", lambda size, group: [size, size])

  def _all_gather_tensor_dim(self, x, dim, dim_sizes=None):
    del dim_sizes
    calls.append("all_gather_tensor_dim")
    return x

  monkeypatch.setattr(primitives._All2AllComm, "all_gather_tensor_dim", _all_gather_tensor_dim)

  def _half_heads_impl(x, group, **kwargs):
    del group, kwargs
    calls.append("qkv_impl")
    return lambda: x[:, :, :x.shape[2] // 2].contiguous()

  def _identity_impl(x, group, **kwargs):
    del group, kwargs
    calls.append("o_impl")
    return lambda: x

  monkeypatch.setattr(primitives, "_select_all_to_all_qkv_async_impl",
                      lambda *args, **kwargs: _half_heads_impl)
  monkeypatch.setattr(primitives, "_select_all_to_all_o_async_impl",
                      lambda *args, **kwargs: _identity_impl)


@pytest.mark.parametrize("strategy", _QUANT_COMM_GQA_STRATEGIES)
@pytest.mark.parametrize("quant_kwargs", [
  {
    "bits": 8,
    "quant_type": "per_token",
    "quantize_k": False
  },
  {
    "bits": 6,
    "quant_type": "per_group_32",
    "quantize_k": True
  },
  {
    "bits": 4,
    "quant_type": "per_group_16",
    "quantize_k": True
  },
])
def test_quant_communicate_gqa_strategies_fail_before_any_communication(
    monkeypatch: pytest.MonkeyPatch, strategy: str, quant_kwargs: dict) -> None:
  """Quantized communication rejects CP GQA strategies before any collective is issued."""
  from cache_dit.distributed.context_parallel.ulysses import UlyssesAttention

  calls: list[str] = []
  _patch_gqa_path_spies(monkeypatch, calls)
  cfg = _quantized_cp_config(quant_kwargs)
  mesh = cfg._ulysses_mesh
  query = torch.randn(1, 4, 8, 16, dtype=torch.bfloat16)
  key = torch.randn(1, 4, 4, 16, dtype=torch.bfloat16)
  value = torch.randn(1, 4, 4, 16, dtype=torch.bfloat16)

  with pytest.raises(ValueError) as exc_info, torch.no_grad():
    UlyssesAttention.apply(query, key, value, None, 0.0, False, None, True, False, strategy,
                           _recording_forward_op(calls), _noop_backward_op(), cfg)

  message = str(exc_info.value)
  assert "quant_communicate_kwargs" in message
  assert f"bits={quant_kwargs['bits']}" in message
  assert strategy in message
  assert "--quant-communicate-config" in message
  assert mesh.get_group_calls == 0, "the communicator must not be constructed before the guard"
  assert calls == [], f"no communication or quantization may run before the guard: {calls}"


@pytest.mark.parametrize("strategy", _QUANT_COMM_GQA_STRATEGIES)
def test_quant_communicate_gqa_guard_keeps_default_bf16_paths(monkeypatch: pytest.MonkeyPatch,
                                                              strategy: str) -> None:
  """Without quantization the CP GQA strategies keep their original BF16 communication path."""
  from cache_dit.distributed.context_parallel.ulysses import UlyssesAttention

  calls: list[str] = []
  _patch_gqa_path_spies(monkeypatch, calls)
  cfg = _quantized_cp_config({})
  mesh = cfg._ulysses_mesh
  query = torch.randn(1, 4, 8, 16, dtype=torch.bfloat16)
  key = torch.randn(1, 4, 4, 16, dtype=torch.bfloat16)
  value = torch.randn(1, 4, 4, 16, dtype=torch.bfloat16)

  with torch.no_grad():
    out = UlyssesAttention.apply(query, key, value, None, 0.0, False, None, True, False, strategy,
                                 _recording_forward_op(calls), _noop_backward_op(), cfg)

  assert out.shape[0] == 1
  assert mesh.get_group_calls == 1
  assert "forward_op" in calls
  assert not [name for name in calls if name.startswith("ulysses_fN_")]
  if strategy == "group_aligned_flash_varlen":
    assert calls.count("custom_heads_qkv") == 3
    assert calls.count("custom_heads_o") == 1
    assert "qkv_impl" not in calls
  else:
    assert "qkv_impl" in calls
    assert "o_impl" in calls
    assert calls.count("all_gather_tensor_dim") == 2
    assert "custom_heads_qkv" not in calls


def test_standard_ulysses_quantized_comm_selects_quantized_impls() -> None:
  """The guard leaves the supported Ulysses, UAA-fused, and head-chunk quantized paths intact."""
  from cache_dit.distributed.communicate.primitives import (
    _All2AllComm,
    _FusedAll2AllComm,
    _select_all_to_all_o_async_impl,
    _select_all_to_all_qkv_async_impl,
  )

  cfg = _quantized_cp_config({"bits": 8, "quant_type": "per_group_16", "quantize_k": True})
  comm = _All2AllComm(cfg)
  assert comm._q_impl is _select_all_to_all_qkv_async_impl(cfg)
  assert comm._q_impl.__name__ == "_all_to_all_single_qkv_fN_async"
  assert comm._k_impl is comm._q_impl
  assert comm._v_impl is comm._q_impl
  assert comm._o_impl is _select_all_to_all_o_async_impl(cfg)
  assert comm._o_impl.__name__ == "_all_to_all_single_o_fN_async"
  assert comm._lse_impl.__name__ == "_all_to_all_single_o_async"

  cfg_no_k = _quantized_cp_config({"bits": 8, "quant_type": "per_group_16", "quantize_k": False})
  comm_no_k = _All2AllComm(cfg_no_k)
  assert comm_no_k._q_impl.__name__ == "_all_to_all_single_qkv_fN_async"
  assert comm_no_k._k_impl.__name__ == "_all_to_all_single_qkv_async"

  cfg_uaa = _quantized_cp_config({
    "bits": 8,
    "quant_type": "per_group_16",
    "quantize_k": True
  },
                                 ulysses_anything=True)
  assert _FusedAll2AllComm(cfg_uaa).fused_enabled is True


def test_head_chunk_g1_delegation_rejects_quantized_gqa_strategy(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """The head-chunk G1 delegation reaches the same quantized GQA guard."""
  from cache_dit.distributed.context_parallel.ulysses import UlyssesAttentionHeadChunk

  calls: list[str] = []
  _patch_gqa_path_spies(monkeypatch, calls)
  cfg = _quantized_cp_config(
    {
      "bits": 8,
      "quant_type": "per_group_16",
      "quantize_k": True
    },
    ulysses_anything=True,
    ulysses_head_chunk=True,
    ulysses_head_chunk_groups=1,
  )
  mesh = cfg._ulysses_mesh
  query = torch.randn(1, 4, 7, 16, dtype=torch.bfloat16)

  with pytest.raises(ValueError, match="quant_communicate_kwargs") as exc_info, torch.no_grad():
    UlyssesAttentionHeadChunk.apply(query, query, query, None, 0.0, False, None, True, False,
                                    "group_aligned_flash_varlen", _recording_forward_op(calls),
                                    _noop_backward_op(), cfg)

  assert "group_aligned_flash_varlen" in str(exc_info.value)
  assert mesh.get_group_calls == 0
  assert calls == []
