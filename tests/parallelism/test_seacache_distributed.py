import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _run_distributed_indicator(mode: str):
  """Worker entry for CP/TP/hybrid SEA equivalence against a single full tensor."""

  import torch.distributed as dist
  from types import SimpleNamespace
  from diffusers import FlowMatchEulerDiscreteScheduler

  from cache_dit.caching.cache_contexts import CachedContextManager, DBCacheConfig
  from cache_dit.caching.cache_contexts.seacache_uitls import apply_sea_filter
  from cache_dit.caching.cache_contexts.softcache_utils import softcache_decide, softcache_rel_l1

  dist.init_process_group("gloo")
  rank = dist.get_rank()
  world = dist.get_world_size()
  mode_specs = {
    "cp_even": (world, 1, False, False, (2, 3), 6),
    "cp_uneven": (world, 1, True, False, (1, 5), 5),
    "tp": (1, world, False, False, (2, 3), 6),
    "cp_tp": (2, 2, False, False, (2, 3), 6),
    "tp_sp_even": (1, world, False, True, (2, 3), 6),
    "tp_sp_odd": (1, world, True, True, (1, 5), 5),
    "cp_tp_sp_odd": (2, 2, True, True, (3, 5), 15),
  }
  cp_size, tp_size, uneven, tp_sp, feature_shape, tokens = mode_specs[mode]

  mesh = dist.device_mesh.init_device_mesh("cpu", (cp_size, tp_size), mesh_dim_names=("cp", "tp"))
  cp_mesh = mesh["cp"]
  tp_mesh = mesh["tp"]
  cp_rank = cp_mesh.get_local_rank() if cp_size > 1 else 0
  tp_rank = tp_mesh.get_local_rank() if tp_size > 1 else 0
  channels = 4

  transformer = torch.nn.Module()
  if tp_sp:
    transformer._parallelism_config = SimpleNamespace(
      _flat_mesh=mesh._flatten() if cp_size > 1 else None,
      _flat_cp_mesh=cp_mesh if cp_size > 1 else None,
      _flat_tp_mesh=tp_mesh if cp_size > 1 else None,
      _tp_mesh=None,
      ulysses_anything=uneven,
      tp_sequence_parallel=True,
    )
    transformer._cache_dit_tp_runtime = SimpleNamespace(tp_group=tp_mesh.get_group())
  elif cp_size > 1:
    transformer._cp_config = (SimpleNamespace(_flattened_mesh=cp_mesh, ulysses_anything=True)
                              if uneven else SimpleNamespace(_flat_cp_mesh=cp_mesh,
                                                             ulysses_anything=False))
    if tp_size > 1:
      transformer._parallelism_config = SimpleNamespace(
        _flat_mesh=mesh._flatten(),
        _flat_cp_mesh=cp_mesh,
        _flat_tp_mesh=tp_mesh,
        ulysses_anything=uneven,
        tp_sequence_parallel=False,
      )
      transformer._cache_dit_tp_runtime = SimpleNamespace(tp_group=tp_mesh.get_group())
  elif tp_size > 1:
    transformer._cache_dit_tp_runtime = SimpleNamespace(tp_group=tp_mesh.get_group())
  if tp_sp and cp_size > 1:
    transformer._cp_config = SimpleNamespace(_flattened_mesh=cp_mesh, ulysses_anything=uneven)

  generator = torch.Generator().manual_seed(123)
  previous = torch.randn(1, tokens, channels, generator=generator)
  current = torch.randn(1, tokens, channels, generator=generator)
  token_indices = torch.arange(tokens).tensor_split(cp_size)[cp_rank]
  if tp_sp:
    token_indices = token_indices.tensor_split(tp_size)[tp_rank]
    previous_local = previous[:, token_indices].contiguous()
    current_local = current[:, token_indices].contiguous()
  else:
    channel_indices = torch.arange(channels).tensor_split(tp_size)[tp_rank]
    previous_local = previous[:, token_indices][:, :, channel_indices].contiguous()
    current_local = current[:, token_indices][:, :, channel_indices].contiguous()

  config = DBCacheConfig(
    max_warmup_steps=0,
    enable_seacache=True,
    seacache_feature_shape=feature_shape,
    seacache_ab_schedule=((0.9, 0.1), (0.8, 0.2)),
  )
  manager = CachedContextManager(persistent_context=True)
  manager.set_context(manager.new_context(name="default", cache_config=config))
  manager.configure_seacache(transformers=(transformer, ))
  manager.mark_step_begin()
  manager.set_Fn_buffer(previous_local)
  manager.mark_step_begin()
  decision = manager.can_cache(current_local, parallelized=True, threshold=0.05)

  filtered_previous = apply_sea_filter(previous, 0.9, 0.1, feature_shape=feature_shape)
  filtered_current = apply_sea_filter(current, 0.8, 0.2, feature_shape=feature_shape)
  expected_diff = ((filtered_previous - filtered_current).abs().mean() /
                   filtered_previous.abs().mean()).item()
  expected_decision = expected_diff < 0.05
  actual_diff = manager.current_context.residual_diffs["1"]
  assert actual_diff == pytest.approx(expected_diff, rel=2e-5, abs=2e-7)
  assert decision == expected_decision
  assert manager.get_seacache_Fn_buffer().shape[1] == tokens
  assert manager.get_Fn_buffer().shape == previous_local.shape

  decisions = [torch.zeros(1, dtype=torch.int64) for _ in range(world)]
  dist.all_gather(decisions, torch.tensor([int(decision)]))
  assert all(int(value) == int(decision) for value in decisions)

  # Distributed zero-reference similarity matches single-device 3-state semantics.
  zeros = torch.zeros_like(current_local)
  manager.mark_step_begin()
  assert manager.similarity(zeros, zeros, threshold=0.1, parallelized=True) is True
  manager.mark_step_begin()
  assert manager.similarity(zeros, current_local + 1.0, threshold=0.1, parallelized=True) is False

  if mode in ("cp_even", "tp_sp_odd", "cp_tp_sp_odd"):
    cfg_config = DBCacheConfig(
      max_warmup_steps=0,
      enable_seacache=True,
      enable_separate_cfg=True,
      cfg_diff_compute_separate=False,
      seacache_feature_shape=feature_shape,
      seacache_ab_schedule=((0.9, 0.1), (0.8, 0.2)),
    )
    cfg_manager = CachedContextManager(persistent_context=True)
    cfg_manager.set_context(cfg_manager.new_context(name="cfg", cache_config=cfg_config))
    cfg_manager.configure_seacache(transformers=(transformer, ))
    cfg_manager.mark_step_begin()
    cfg_manager.set_Fn_buffer(previous_local)
    cfg_manager.mark_step_begin()
    cfg_manager.set_Fn_buffer(previous_local)
    cfg_manager.mark_step_begin()
    non_cfg_decision = cfg_manager.can_cache(current_local, parallelized=True, threshold=0.05)
    if not non_cfg_decision:
      cfg_manager.set_Fn_buffer(current_local)
    cfg_manager.mark_step_begin()
    cfg_decision = cfg_manager.can_cache(current_local, parallelized=True, threshold=0.05)
    assert cfg_decision == non_cfg_decision
    assert cfg_manager.current_context.cfg_residual_diffs["1"] != -2.0

  scheduler = FlowMatchEulerDiscreteScheduler()
  scheduler.set_timesteps(6)
  soft_cfg = DBCacheConfig(
    max_warmup_steps=1,
    enable_seacache=True,
    seacache_feature_shape=feature_shape,
    enable_softcache=True,
    softcache_tau=10.0,
    softcache_sigma_hi=1.0,
    softcache_raw_rel_l1_max=10.0,
  )
  soft_mgr = CachedContextManager(persistent_context=True)
  soft_mgr.set_context(soft_mgr.new_context(name="soft", cache_config=soft_cfg))
  pipe_stub = type("_P", (), {"scheduler": scheduler})()
  soft_mgr.configure_seacache(transformers=(transformer, ))
  soft_mgr.configure_softcache(pipe_stub)

  scheduler._step_index = 0
  soft_mgr._softcache_probe = previous_local
  soft_mgr._softcache_observe()
  assert soft_mgr._softcache_prev.shape == (previous.shape[0], tokens, previous_local.shape[2])
  assert soft_mgr._softcache_can_cache() is False

  scheduler._step_index = 1
  sigma1 = float(scheduler.sigmas[1])
  soft_mgr._softcache_probe = current_local
  soft_mgr._softcache_observe()
  expected_raw = softcache_rel_l1(
    apply_sea_filter(current, 1.0 - sigma1, sigma1, feature_shape=feature_shape), previous)
  expected_dec = softcache_decide(
    1,
    sigma1,
    expected_raw,
    expected_raw,
    tau=soft_cfg.softcache_tau,
    jf_max=soft_cfg.softcache_jf_max,
    sigma_hi=soft_cfg.softcache_sigma_hi,
    raw_rel_l1_max=soft_cfg.softcache_raw_rel_l1_max,
  )
  assert soft_mgr._softcache_accumulated == pytest.approx(expected_raw, rel=2e-5, abs=2e-7)
  assert soft_mgr._softcache_decision[0] == expected_dec[0] == "jump"
  assert soft_mgr._softcache_can_cache() is True and soft_mgr.softcache_stats["jumps"] == 1
  rank_jumps = [torch.zeros(1, dtype=torch.int64) for _ in range(world)]
  dist.all_gather(rank_jumps, torch.tensor([soft_mgr.softcache_stats["jumps"]]))
  assert all(int(value) == 1 for value in rank_jumps)

  # Unparallelized SoftCache inside an initialized dist world must NOT touch global WORLD
  # (only rank 0 runs SoftCache while peers stay idle; a WORLD all_reduce would deadlock).
  if mode == "tp" and rank == 0:
    solo_scheduler = FlowMatchEulerDiscreteScheduler()
    solo_scheduler.set_timesteps(6)
    solo_mgr = CachedContextManager(persistent_context=True)
    solo_mgr.set_context(solo_mgr.new_context(name="solo", cache_config=soft_cfg))
    solo_pipe = type("_P", (), {"scheduler": solo_scheduler})()
    solo_mgr.configure_seacache(transformers=(torch.nn.Module(), ))
    solo_mgr.configure_softcache(solo_pipe)
    solo_scheduler._step_index = 0
    solo_mgr._softcache_probe = previous
    solo_mgr._softcache_observe()
    solo_scheduler._step_index = 1
    solo_mgr._softcache_probe = current
    solo_mgr._softcache_observe()
    assert solo_mgr._softcache_accumulated == pytest.approx(expected_raw, rel=2e-5, abs=2e-7)

  if rank == 0:
    print(f"SeaCache {mode}: diff={actual_diff:.8f}, decision={decision}, world={world}")
  dist.destroy_process_group()


@pytest.mark.parametrize(
  "world,mode",
  [
    (2, "cp_even"),
    (2, "cp_uneven"),
    (2, "tp"),
    (4, "cp_tp"),
    (2, "tp_sp_even"),
    (2, "tp_sp_odd"),
    (4, "cp_tp_sp_odd"),
  ],
)
def test_seacache_distributed_matches_full_tensor(world, mode):
  """Torchrun/Gloo verifies global SEA distance and rank-consistent cache decisions."""

  repo = Path(__file__).resolve().parents[2]
  torchrun = Path(sys.executable).with_name("torchrun")
  env = os.environ.copy()
  env["PYTHONPATH"] = str(repo / "src")
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  result = subprocess.run(
    [
      str(torchrun),
      "--standalone",
      f"--nproc_per_node={world}",
      str(Path(__file__).resolve()),
      "--worker",
      mode,
    ],
    cwd=repo,
    env=env,
    capture_output=True,
    text=True,
    timeout=180,
  )
  assert result.returncode == 0, result.stdout + result.stderr


def test_softcache_and_dbcache_avoid_reduce_op_avg(monkeypatch: pytest.MonkeyPatch) -> None:
  """HCCL (Ascend NPU) rejects ReduceOp.AVG; verify SoftCache and DBCache use one SUM + div."""
  import torch.distributed as dist

  from cache_dit.caching.cache_contexts import CachedContextManager, DBCacheConfig
  from cache_dit.caching.cache_contexts.softcache_utils import softcache_rel_l1

  ops: list[object] = []

  def _hccl_all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM, group=None):
    assert op == dist.ReduceOp.SUM
    ops.append(op)
    tensor.mul_(2.0)

  monkeypatch.setattr(dist, "is_initialized", lambda: True)
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "all_reduce", _hccl_all_reduce)

  prev, curr = torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([1.5, 2.0, 2.5, 4.5])
  expected = float((curr - prev).abs().mean() / (prev.abs().mean() + 1e-16))
  assert softcache_rel_l1(curr, prev, group=object()) == pytest.approx(expected, rel=1e-6)

  mgr = CachedContextManager(persistent_context=True)
  mgr.set_context(mgr.new_context(name="hccl", cache_config=DBCacheConfig(max_warmup_steps=0)))
  mgr.mark_step_begin()
  assert mgr.similarity(prev, curr, threshold=0.5, parallelized=True) is True
  assert mgr.current_context.residual_diffs["0"] == pytest.approx(expected, rel=1e-6)
  assert len(ops) == 2


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--worker", action="store_true")
  parser.add_argument("mode")
  args = parser.parse_args()
  if args.worker:
    _run_distributed_indicator(args.mode)
