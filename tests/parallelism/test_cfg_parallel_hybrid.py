"""Orthogonal CFG/model-parallel groups and actual tiny Qwen hybrid execution.

The four-rank Gloo topology/cache-statistics test needs no GPU. Set CACHE_DIT_TEST_HYBRID_CUDA=1 for
CFG2 x TP2/Ulysses2 on four distinct CUDA devices. The optional eight-rank CPU topology case
requires CACHE_DIT_TEST_CFG_TOPOLOGY8=1.
"""

import json
import os
from contextlib import contextmanager
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_cfg_parallel import ZImagePipeline
from test_cfg_parallel_models import _exercise_uncached, _exercise_cached


def _members(group):
  return tuple(dist.get_process_group_ranks(group))


def _assert_mesh_layout(config, rank, world):
  config._maybe_init_cfg_meshes()
  model_size = world // 2
  branch = rank // model_size
  coordinate = rank % model_size
  assert config._get_world_size() == world
  assert config._cfg_rank == branch
  assert _members(config._cfg_mesh.get_group()) == (coordinate, coordinate + model_size)
  assert _members(config._flat_mesh.get_group()) == tuple(
    range(branch * model_size, (branch + 1) * model_size))
  if world == 8:
    assert _members(config._tp_mesh.get_group()) == (rank // 2 * 2, rank // 2 * 2 + 1)
    assert _members(config._flat_cp_mesh.get_group()) == (branch * 4 + rank % 2,
                                                          branch * 4 + rank % 2 + 2)


def _exercise_weighted_cache_decisions(config, rank, world):
  from cache_dit import DBCacheConfig
  from cache_dit.caching.cache_contexts import CachedContextManager

  model_size = world // 2
  branch = rank // model_size
  local_rank = rank % model_size
  group = config._flat_mesh.get_group()
  expected_members = _members(group)
  reductions = []
  original_all_reduce = dist.all_reduce

  def checked_all_reduce(tensor, *args, **kwargs):
    actual_group = kwargs.get("group")
    assert actual_group is not None, "cache residual statistics must never reduce over WORLD"
    assert _members(actual_group) == expected_members, "positive and negative caches were mixed"
    reductions.append((tuple(tensor.shape), kwargs.get("op")))
    return original_all_reduce(tensor, *args, **kwargs)

  manager = CachedContextManager(persistent_context=True)
  context = manager.new_context(name="branch",
                                cache_config=DBCacheConfig(enable_separate_cfg=False,
                                                           num_inference_steps=4))
  # Unequal shard lengths make AVG(local means) wrong: branch 0's ratio is 0.4
  # for model_size=2, whereas averaging its two local ratios gives 0.3.
  size = 1 if local_rank == 0 else 3
  difference = (0.1 if local_rank == 0 else 0.5) if branch == 0 else 0.05
  previous = torch.ones(1, size, 2)
  current = previous * (1.0 - difference)
  with manager.enter_context(context), patch("torch.distributed.all_reduce", checked_all_reduce):
    manager.mark_step_begin()
    hit = manager.similarity(previous,
                             current,
                             threshold=0.35,
                             parallelized=True,
                             process_group=group)
    assert hit is (branch == 1)
    if hit:
      manager.add_cached_step()
    results = [None] * world
    dist.all_gather_object(results, (branch, hit, tuple(manager.get_cached_steps())))
    for other_branch, other_hit, other_steps in results:
      assert other_hit is (other_branch == 1)
      assert other_steps == ((0, ) if other_branch == 1 else ())

    # Selected-token counts also differ between MP shards. Branch 1 selects no
    # tokens and must fall back to full-shard sufficient statistics globally.
    context.extra_cache_config.important_condition_threshold = 0.2
    manager.mark_step_begin()
    assert manager.similarity(previous,
                              current,
                              threshold=0.35,
                              parallelized=True,
                              process_group=group) is (branch == 1)

    # A shape change on one shard must send its entire MP group to recompute.
    context.extra_cache_config.important_condition_threshold = 0.0
    manager.mark_step_begin()
    changed = torch.ones(1, size + 1, 2) if branch == 0 and local_rank == 0 else current
    assert manager.similarity(previous,
                              changed,
                              threshold=0.35,
                              parallelized=True,
                              process_group=group) is (branch == 1)
    # The new upstream guard runs before a patchable similarity callback. A
    # mismatch on one shard must bypass even an always-true patched callback
    # on every rank in that branch, including threshold >= 1.
    context.cache_config.max_warmup_steps = 0
    prefix = "subgroup_Fn_probe"
    manager.set_Fn_buffer(previous, prefix=prefix)
    for threshold in (0.35, 1.0):
      manager.mark_step_begin()
      with patch.object(manager, "similarity", return_value=True) as callback:
        hit = manager.can_cache(changed,
                                threshold=threshold,
                                prefix=prefix,
                                parallelized=True,
                                process_group=group)
      assert hit is (branch == 1)
      assert callback.call_count == int(branch == 1)

    # Keep the upstream zero-reference rule for important-token selection:
    # identical zeros are cacheable, a changed zero reference is not.
    context.extra_cache_config.important_condition_threshold = 0.2
    for changed_zero in (False, True):
      manager.mark_step_begin()
      zero = torch.zeros_like(previous)
      probe = zero.clone()
      if changed_zero and local_rank == 0:
        probe.fill_(1)
      assert manager.similarity(zero, probe, threshold=0.35, parallelized=True,
                                process_group=group) is (not changed_zero)
  assert reductions, "test must execute real subgroup collectives"


def _exercise_simulated_mp_pipeline(config, rank):
  import functools
  from cache_dit.distributed.cfg_parallel import enable_cfg_parallel, disable_cfg_parallel

  pipe = ZImagePipeline(torch.device("cpu"))
  latents = torch.arange(8).reshape(2, 1, 2, 2).float()
  args = dict(prompt=["positive-a", "positive-b"], latents=latents, num_inference_steps=4)
  expected = pipe(**args)
  pipe.transformer.batches.clear()
  native_forward = pipe.transformer.forward

  @functools.wraps(native_forward)
  def with_model_parallel_collective(*forward_args, **forward_kwargs):
    # A malformed field on just one MP sibling must be rejected BEFORE any
    # sibling enters this collective, rather than hanging on a split path.
    marker = torch.zeros(1)
    dist.all_reduce(marker, group=config._flat_mesh.get_group())
    return native_forward(*forward_args, **forward_kwargs)

  pipe.transformer.forward = with_model_parallel_collective
  # No attention/TP is installed on this contract fixture. It isolates CFG/root
  # topology and initial-state broadcasts from actual CUDA model-parallel tests.
  enable_cfg_parallel(pipe, config)
  try:
    actual = pipe(**dict(args, latents=latents + rank))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert pipe.transformer.batches == [2] * 4
    cfg_forward = pipe.transformer.forward

    @functools.wraps(cfg_forward)
    def malformed_field(x, t, cap_feats, return_dict=False):
      if rank == 0:
        cap_feats = cap_feats[:-1]
      return cfg_forward(x, t, cap_feats, return_dict=return_dict)

    pipe.transformer.forward = malformed_field
    with pytest.raises(RuntimeError, match="batch field cap_feats"):
      pipe(**args)
    assert pipe.transformer.batches == [2] * 4, "invalid MP inputs reached native forward"
    pipe.transformer.forward = cfg_forward
    torch.testing.assert_close(pipe(**args), expected, rtol=0, atol=0)
  finally:
    disable_cfg_parallel(pipe)
  assert dist.is_initialized()


def _exercise_pattern_3(config):
  from cache_dit import DBCacheConfig, ForwardPattern
  from cache_dit.caching.cache_blocks.pattern_3_4_5 import CachedBlocks_Pattern_3_4_5
  from cache_dit.caching.cache_contexts import CachedContextManager
  from cache_dit.summary import CacheStats
  from examples.parallelism.bench_cfg_parallel import _cache_stats_payload

  class AddBlock(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.calls = 0

    def forward(self, hidden_states, increment):
      self.calls += 1
      return hidden_states + increment

  manager = CachedContextManager(persistent_context=True)
  context = manager.new_context(name="pattern_3",
                                cache_config=DBCacheConfig(Fn_compute_blocks=1,
                                                           Bn_compute_blocks=0,
                                                           max_warmup_steps=1,
                                                           residual_diff_threshold=0.2,
                                                           enable_separate_cfg=False,
                                                           num_inference_steps=2))
  transformer = torch.nn.Module()
  transformer._parallelism_config = config
  tail = AddBlock()
  cached = CachedBlocks_Pattern_3_4_5(transformer_blocks=torch.nn.ModuleList([AddBlock(), tail]),
                                      transformer=transformer,
                                      forward_pattern=ForwardPattern.Pattern_3,
                                      cache_prefix="pattern_3",
                                      cache_context=context,
                                      context_manager=manager)
  original_reduce = dist.all_reduce
  branch_group = config._flat_mesh.get_group()
  groups = []

  def check_reduce(tensor, *args, **kwargs):
    group = kwargs.get("group")
    assert group is branch_group, "Pattern 3 must reduce within the CFG branch"
    groups.append(group)
    return original_reduce(tensor, *args, **kwargs)

  x = torch.ones(1, 2, 3)
  cache_hit = config._cfg_rank == 1
  with patch("torch.distributed.all_reduce", check_reduce):
    cached(x, 1.0)
    result = cached(x, 1.05 if cache_hit else 2.0)
  torch.testing.assert_close(result, torch.full_like(x, 3.05 if cache_hit else 5.0))
  assert tail.calls == (1 if cache_hit else 2)
  assert groups
  stats = CacheStats(cached_steps=manager.get_cached_steps(),
                     parallelism_config=config,
                     cache_options={"process_group": branch_group})
  payload = json.loads(json.dumps(_cache_stats_payload(stats)))
  assert payload["cached_steps"] == ([1] if cache_hit else [])


def _run_cpu_rank(rank, world, init_file):
  torch.set_num_threads(1)
  dist.init_process_group("gloo",
                          init_method="file://" + init_file,
                          rank=rank,
                          world_size=world,
                          timeout=timedelta(seconds=120))
  try:
    from cache_dit import ParallelismConfig

    modes = ([dict(ulysses_size=2, tp_size=2)] if world == 8 else
             [dict(tp_size=2), dict(
               ulysses_size=2), dict(ring_size=2)])
    for model_parallel in modes:
      config = ParallelismConfig(cfg_size=2, **model_parallel)
      _assert_mesh_layout(config, rank, world)
      _exercise_weighted_cache_decisions(config, rank, world)
      _exercise_pattern_3(config)
      _exercise_simulated_mp_pipeline(config, rank)
  finally:
    dist.destroy_process_group()


def test_cfg_model_parallel_cpu_topology_and_weighted_cache(tmp_path):
  mp.spawn(_run_cpu_rank, args=(4, str(tmp_path / "init")), nprocs=4, join=True)


def test_cfg_cp_tp_eight_rank_cpu_topology(tmp_path):
  if os.environ.get("CACHE_DIT_TEST_CFG_TOPOLOGY8") != "1":
    pytest.skip("set CACHE_DIT_TEST_CFG_TOPOLOGY8=1 for eight CPU processes")
  mp.spawn(_run_cpu_rank, args=(8, str(tmp_path / "init")), nprocs=8, join=True)


def _run_cuda_rank(rank, init_file, mode):
  torch.set_num_threads(1)
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method="file://" + init_file,
                          rank=rank,
                          world_size=4,
                          timeout=timedelta(seconds=180))
  device = torch.device("cuda", rank)
  model_parallel = (dict(
    tp_size=2) if mode == "tp" else dict(ulysses_size=2, ulysses_anything=True))
  try:
    _exercise_uncached("qwen", device, rank, batch=2, parallel_kwargs=model_parallel)

    @contextmanager
    def reduce_guard(config):
      expected_members = _members(config._flat_mesh.get_group())
      observed = []
      original_all_reduce = dist.all_reduce

      def checked_all_reduce(tensor, *args, **kwargs):
        group = kwargs.get("group")
        assert group is not None, "hybrid cache path reduced over WORLD"
        assert _members(group) == expected_members, "hybrid cache path mixed CFG branches"
        observed.append(tuple(tensor.shape))
        return original_all_reduce(tensor, *args, **kwargs)

      with patch("torch.distributed.all_reduce", checked_all_reduce):
        yield
      assert observed, "actual cache forward must use its model-parallel reduction group"

    _exercise_cached("qwen", device, parallel_kwargs=model_parallel, reduce_guard=reduce_guard)
  finally:
    dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["tp", "ulysses"])
def test_cfg_real_qwen_hybrid_cuda(tmp_path, mode):
  if (os.environ.get("CACHE_DIT_TEST_HYBRID_CUDA") != "1" or torch.cuda.device_count() < 4):
    pytest.skip("set CACHE_DIT_TEST_HYBRID_CUDA=1 with four distinct CUDA devices")
  mp.spawn(_run_cuda_rank, args=(str(tmp_path / "init"), mode), nprocs=4, join=True)
