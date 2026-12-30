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
