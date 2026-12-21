"""CFG batch sharding, real SD3 integration, cache isolation and lifecycle.

CPU/Gloo tests require no weights. Set CACHE_DIT_TEST_CUDA=1 to repeat them with two CUDA devices
and NCCL. All spawned workers have a bounded collective timeout.
"""

import inspect
import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


class _Transformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.tensor(0.25))
    self.batches = []

  def forward(self, x, t, cap_feats, return_dict=False):
    if getattr(self, "fail", False):
      raise ValueError("injected branch error")
    self.batches.append(len(x))
    samples = [sample * self.weight + cond.mean() + ti for sample, cond, ti in zip(x, cap_feats, t)]
    return (tuple(samples) if getattr(self, "tuple_output", False) else samples, )


class _Scheduler:

  def step(self, prediction, timestep, sample, generator=None, return_dict=False):
    if generator is not None:
      noise = torch.randn(sample.shape, device=sample.device, generator=generator) * 0.01
    else:
      noise = 0.0
    return (sample - 0.1 * prediction + noise, )


class ZImagePipeline:
  """Executable contract fixture; the integration below also uses real Diffusers."""

  def __init__(self, device):
    self.transformer = _Transformer().to(device).eval()
    self.scheduler = _Scheduler()
    self.device = device

  def prepare_latents(self, batch, generator=None, latents=None):
    if latents is not None:
      return latents.clone()
    return torch.randn(batch, 1, 2, 2, device=self.device, generator=generator)

  def __call__(self,
               prompt=None,
               prompt_embeds=None,
               negative_prompt_embeds=None,
               num_images_per_prompt=1,
               guidance_scale=4.0,
               num_inference_steps=4,
               generator=None,
               latents=None,
               cfg_truncation=1.0,
               height=16,
               width=16):
    batch = (1 if isinstance(prompt, str) else len(prompt or prompt_embeds)) * num_images_per_prompt
    sample = self.prepare_latents(batch, generator=generator, latents=latents)
    for step in range(num_inference_steps):
      use_cfg = guidance_scale > 0 and step < cfg_truncation * num_inference_steps
      x = list(sample.unbind(0))
      caps = ([x for x in prompt_embeds
               for _ in range(num_images_per_prompt)] if prompt_embeds is not None else
              [torch.tensor([float(i + 1)], device=self.device) for i in range(batch)])
      if use_cfg:
        x = x + x
        caps += ([x for x in negative_prompt_embeds for _ in range(num_images_per_prompt)]
                 if negative_prompt_embeds is not None else [torch.zeros_like(t) for t in caps])
      predictions = self.transformer(x,
                                     torch.full((len(x), ), float(step), device=self.device),
                                     caps,
                                     return_dict=False)[0]
      assert isinstance(predictions,
                        tuple if getattr(self.transformer, "tuple_output", False) else list)
      if use_cfg:
        predictions = [
          pos + guidance_scale * (pos - neg)
          for pos, neg in zip(predictions[:batch], predictions[batch:])
        ]
      prediction = torch.stack(predictions)
      sample = self.scheduler.step(prediction, step, sample, generator=generator)[0]
    return sample


def _assert_ranks_equal(value, group=None):
  outputs = [torch.empty_like(value), torch.empty_like(value)]
  dist.all_gather(outputs, value, group=group)
  torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


def _exercise_contract(device, rank):
  from cache_dit import ParallelismConfig
  from cache_dit.distributed.cfg_parallel import enable_cfg_parallel, disable_cfg_parallel

  pipe = ZImagePipeline(device)
  untouched = ZImagePipeline(device)
  original_class = type(pipe)
  signature = inspect.signature(pipe.transformer.forward)
  latents = torch.arange(8, device=device).reshape(2, 1, 2, 2).float()
  args = dict(prompt=["one", "two"], latents=latents, num_inference_steps=4)
  reference = pipe(**args)
  pipe.transformer.batches.clear()
  enable_cfg_parallel(pipe, ParallelismConfig(cfg_size=2))
  assert type(untouched) is original_class
  assert type(pipe) is not original_class
  assert inspect.signature(pipe.transformer.forward) == signature
  result = pipe(**args)
  torch.testing.assert_close(result, reference)
  assert pipe.transformer.batches == [2] * 4
  _assert_ranks_equal(result)

  precomputed = dict(
    prompt_embeds=[torch.ones(3, 4, device=device),
                   torch.ones(5, 4, device=device) * 2],
    negative_prompt_embeds=[torch.zeros(2, 4, device=device),
                            torch.ones(7, 4, device=device) * -1],
    num_images_per_prompt=2,
    latents=latents.repeat(2, 1, 1, 1))
  pipe.transformer.tuple_output = True
  torch.testing.assert_close(pipe(**precomputed), untouched(**precomputed))
  pipe.transformer.tuple_output = False
  with pytest.raises(ValueError, match="negative_prompt_embeds must match"):
    pipe(**dict(precomputed, negative_prompt_embeds=precomputed["negative_prompt_embeds"][:1]))

  # Requests cannot accidentally pair different guidance scales on two ranks.
  with pytest.raises(ValueError, match="identical request"):
    pipe(**dict(args, guidance_scale=rank + 2.0))
  assert pipe._cache_dit_cfg_parallel_handle.request is None
  pipe.transformer.fail = rank == 1
  with pytest.raises(RuntimeError, match="injected branch error"):
    pipe(**args)
  pipe.transformer.fail = False
  torch.testing.assert_close(pipe(**args), reference)
  with pytest.raises(RuntimeError, match="not its transformer"):
    pipe.transformer([], torch.empty(0, device=device), [])

  # Odd batches without CFG are not mistaken for a CFG batch.
  off_args = dict(prompt=["a", "b", "c"],
                  guidance_scale=0.0,
                  latents=torch.zeros(3, 1, 2, 2, device=device))
  torch.testing.assert_close(pipe(**off_args), untouched(**off_args))

  # RNG draws deliberately differ between ranks. Initial noise and stochastic
  # scheduler results must still agree; a repeated request must not retain state.
  for _ in range(2):
    stochastic = dict(prompt="same",
                      generator=torch.Generator(device=device).manual_seed(42 + rank))
    _assert_ranks_equal(pipe(**stochastic))

  # A real, non-persistent cache context must be recreated on CFG truncation.
  # The public refresh_context() deliberately skips this type of manager.
  from cache_dit.caching.cache_contexts import CachedContextManager
  from cache_dit import DBCacheConfig

  manager = CachedContextManager(persistent_context=False)
  cache_config = DBCacheConfig(steps_computation_mask=[1, 0, 0, 0],
                               steps_computation_policy="static",
                               warmup_interval=2)
  context = manager.new_context(name="branch", cache_config=cache_config)
  context.executed_steps = context.transformer_executed_steps = 2
  context.cached_steps = [1]
  context.continuous_cached_steps = 2
  context.cfg_continuous_cached_steps = 1
  context.accumulated_residual_diff = 0.75
  context.cfg_accumulated_residual_diff = 0.5
  context.set_buffer("negative_branch_residual", torch.ones(1))
  pipe.transformer._context_manager = manager
  pipe.transformer._context_names = ["branch"]
  pipe(**dict(args, cfg_truncation=0.5))
  assert manager.get_context("branch") is not context
  assert manager.get_context("branch").get_buffer("negative_branch_residual") is None
  assert manager.get_context("branch").executed_steps == 2
  assert manager.get_context("branch").cached_steps == [1]
  # Cache-budget counters must survive the split flip, not restart at zero.
  assert manager.get_context("branch").continuous_cached_steps == 2
  assert manager.get_context("branch").cfg_continuous_cached_steps == 1
  assert manager.get_context("branch").accumulated_residual_diff == 0.75
  assert manager.get_context("branch").cfg_accumulated_residual_diff == 0.5
  assert not manager.get_context("branch").has_stored_Bn_value()
  assert cache_config.steps_computation_mask == [1, 0, 0, 0]
  with manager.enter_context("branch"):
    manager.get_context().mark_step_begin()  # absolute boundary step 2
    assert manager.get_current_step() == 2
    assert not manager.can_cache(torch.zeros(
      1, device=device)), "a new branch has no residual to reuse"
  del pipe.transformer._context_manager
  del pipe.transformer._context_names

  # Behavior-level guard: an exhausted continuous-step budget must still
  # block caching after the split flip (without the preserved counters the
  # budget silently restarts and can_cache falls through to the
  # residual-diff judgement instead).
  budget_manager = CachedContextManager(persistent_context=False)
  budget_config = DBCacheConfig(max_warmup_steps=1,
                                warmup_interval=4,
                                max_continuous_cached_steps=2,
                                residual_diff_threshold=100.0)
  budget_context = budget_manager.new_context(name="budget", cache_config=budget_config)
  budget_context.executed_steps = budget_context.transformer_executed_steps = 2
  budget_context.cached_steps = [1]  # keep the streak alive across mark_step_begin
  budget_context.continuous_cached_steps = 2
  budget_context.accumulated_residual_diff = 0.75
  pipe.transformer._context_manager = budget_manager
  pipe.transformer._context_names = ["budget"]
  pipe(**dict(args, cfg_truncation=0.5))
  assert budget_manager.get_context("budget").continuous_cached_steps == 2
  # Seed the Fn buffer so can_cache reaches the continuous-budget check
  # instead of short-circuiting on warmup or a missing previous value.
  budget_manager.get_context("budget").set_buffer("Fn_buffer", torch.zeros(1, device=device))
  with budget_manager.enter_context("budget"):
    budget_manager.get_context().mark_step_begin()
    assert budget_manager.get_current_step() == 2
    assert not budget_manager.can_cache(torch.zeros(1, device=device))
  del pipe.transformer._context_manager
  del pipe.transformer._context_names

  # Detach must tolerate parallelism stats already released by other paths.
  from cache_dit.distributed.dispatch import remove_parallelism_stats

  remove_parallelism_stats(pipe.transformer)
  disable_cfg_parallel(pipe)
  assert type(pipe) is original_class
  assert "forward" not in pipe.transformer.__dict__
  assert "prepare_latents" not in pipe.__dict__
  assert "step" not in pipe.scheduler.__dict__
  assert dist.is_initialized()
  disable_cfg_parallel(pipe)  # idempotent
  torch.testing.assert_close(pipe(**args), reference)


def _tiny_sd3(device):
  from diffusers import StableDiffusion3Pipeline, SD3Transformer2DModel, FlowMatchEulerDiscreteScheduler

  torch.manual_seed(7)
  transformer = SD3Transformer2DModel(
    sample_size=4,
    patch_size=2,
    in_channels=4,
    out_channels=4,
    num_layers=3,
    attention_head_dim=8,
    num_attention_heads=4,
    joint_attention_dim=32,
    caption_projection_dim=32,
    pooled_projection_dim=16,
    pos_embed_max_size=8,
  ).to(device).eval()
  pipe = StableDiffusion3Pipeline(
    transformer=transformer,
    scheduler=FlowMatchEulerDiscreteScheduler(),
    vae=None,
    text_encoder=None,
    text_encoder_2=None,
    text_encoder_3=None,
    tokenizer=None,
    tokenizer_2=None,
    tokenizer_3=None,
  )
  pipe.set_progress_bar_config(disable=True)
  return pipe


def _exercise_real_sd3(device, rank):
  import cache_dit
  from cache_dit import DBCacheConfig, ParallelismConfig

  pipe = _tiny_sd3(device)
  torch.manual_seed(11)
  args = dict(
    prompt_embeds=torch.randn(1, 3, 32, device=device),
    negative_prompt_embeds=torch.randn(1, 3, 32, device=device),
    pooled_prompt_embeds=torch.randn(1, 16, device=device),
    negative_pooled_prompt_embeds=torch.randn(1, 16, device=device),
    latents=torch.randn(1, 4, 4, 4, device=device),
    height=32,
    width=32,
    num_inference_steps=4,
    guidance_scale=4.0,
    output_type="latent",
  )
  with torch.no_grad():
    reference = pipe(**args).images
    cache_dit.enable_cache(pipe,
                           parallelism_config=ParallelismConfig(cfg_size=2),
                           attention_backend="native")
    result = pipe(**args).images
    torch.testing.assert_close(result, reference, rtol=2e-5, atol=2e-5)
    _assert_ranks_equal(result)
    cache_dit.disable_cache(pipe)

    # Exercise real Cache-DiT blocks. Any Python WORLD all_reduce here is a bug:
    # independent CFG branches are not shards of the same residual tensor.
    user_config = DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=1,
      max_continuous_cached_steps=3,
      residual_diff_threshold=100.0,
      num_inference_steps=4,
      enable_separate_cfg=True,
    )
    cache_dit.enable_cache(pipe,
                           cache_config=user_config,
                           parallelism_config=ParallelismConfig(cfg_size=2),
                           attention_backend="native")
    assert user_config.enable_separate_cfg is True  # caller-owned config unchanged
    with patch("torch.distributed.all_reduce", side_effect=AssertionError("WORLD residual reduce")):
      first = pipe(**args).images.clone()
      second = pipe(**args).images.clone()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert torch.isfinite(first).all()
    _assert_ranks_equal(first)
    manager = pipe.transformer._context_manager
    with manager.enter_context(pipe.transformer._context_names[-1]):
      assert manager.enable_separate_cfg() is False
      assert manager.get_current_step() == 3
      assert manager.get_cached_steps(), "test must exercise actual cache hits"
    # Transformer-level disable must be rejected while CFG owns the forward;
    # the handle must survive so the pipeline-level disable below still works.
    with pytest.raises(ValueError, match="not its transformer"):
      cache_dit.disable_cache(pipe.transformer)
    # A bare-transformer BlockAdapter wraps a FakeDiffusionPipeline, which
    # must not bypass the same guard on either the enable or disable path.
    from cache_dit import BlockAdapter

    bare_adapter = BlockAdapter(transformer=pipe.transformer)
    with pytest.raises(ValueError, match="not its transformer"):
      cache_dit.disable_cache(bare_adapter)
    with pytest.raises(ValueError, match="not its transformer"):
      cache_dit.enable_cache(bare_adapter, cache_config=DBCacheConfig())
    assert hasattr(pipe, "_cache_dit_cfg_parallel_handle")
    cache_dit.disable_cache(pipe)
    assert not hasattr(pipe, "_cache_dit_cfg_parallel_handle")
    torch.testing.assert_close(pipe(**args).images, reference, rtol=2e-5, atol=2e-5)


def _run_rank(rank, init_file, cuda):
  torch.set_num_threads(1)
  if cuda:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
  else:
    device = torch.device("cpu")
  dist.init_process_group("nccl" if cuda else "gloo",
                          init_method="file://" + init_file,
                          rank=rank,
                          world_size=2,
                          timeout=timedelta(seconds=120))
  try:
    _exercise_contract(device, rank)
    _exercise_real_sd3(device, rank)
  finally:
    dist.destroy_process_group()


@pytest.mark.parametrize("cuda", [False, True])
def test_cfg_parallel_multirank(tmp_path, cuda):
  if cuda and (os.environ.get("CACHE_DIT_TEST_CUDA") != "1" or torch.cuda.device_count() < 2):
    pytest.skip("set CACHE_DIT_TEST_CUDA=1 to run two-device NCCL integration")
  mp.spawn(_run_rank, args=(str(tmp_path / "init"), cuda), nprocs=2, join=True)


def test_cfg_configuration_and_preflight():
  from cache_dit import ParallelismConfig
  from cache_dit.distributed.cfg_parallel import validate_cfg_parallel_pipeline

  config = ParallelismConfig(cfg_size=2)
  assert config.cfg_enabled() and config.enabled()
  assert config._get_world_size() == 2
  assert "CFG2" in config.strify()
  assert "cfg_size=2" in config.strify(details=True)
  for kwargs in (dict(cfg_size=3), dict(cfg_size=True), dict(cfg_size=2, use_ray=True),
                 dict(cfg_size=2, extra_parallel_modules=["vae"])):
    with pytest.raises((ValueError, AssertionError)):
      ParallelismConfig(**kwargs)
  with pytest.raises(RuntimeError, match="initialized process group"):
    validate_cfg_parallel_pipeline(SimpleNamespace())
  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=2):
    with pytest.raises(ValueError, match="supports|Unsupported CFG pipeline"):
      validate_cfg_parallel_pipeline(SimpleNamespace())


def test_cfg_cli_and_yaml(tmp_path, monkeypatch):
  from cache_dit.cli.entrypoint import get_args, maybe_postprocess_args
  from cache_dit.cli.parallel import _validate_cfg_parallel_args, maybe_init_distributed
  from cache_dit.caching import load_parallelism_config

  monkeypatch.setenv("WORLD_SIZE", "2")
  args = maybe_postprocess_args(get_args(parse=False).parse_args(["--parallel-config", "cfg=2"]))
  assert args.cfg_parallel_size == 2
  assert _validate_cfg_parallel_args(args) == 2
  monkeypatch.setenv("WORLD_SIZE", "1")
  with pytest.raises(ValueError, match="process|WORLD_SIZE|world"):
    maybe_init_distributed(args)
  args.compile = True
  with pytest.raises(ValueError, match="--compile"):
    _validate_cfg_parallel_args(args)
  config = tmp_path / "cfg.yaml"
  config.write_text("parallelism_config:\n  cfg_size: 2\n")
  loaded = load_parallelism_config(str(config))
  assert loaded.cfg_enabled()
  assert _validate_cfg_parallel_args(SimpleNamespace(), loaded) == 2


@pytest.mark.parametrize(
  "model_parallel",
  [dict(tp_size=2), dict(ulysses_size=2), dict(ring_size=2)])
def test_cfg_combined_configuration_without_distributed(model_parallel):
  from cache_dit import ParallelismConfig

  config = ParallelismConfig(cfg_size=2, **model_parallel)
  assert config.cfg_enabled()
  assert config._get_world_size() == 4


@pytest.mark.parametrize("mode", ["tp", "ulysses", "ring"])
def test_cfg_combined_cli_and_yaml(tmp_path, monkeypatch, mode):
  from cache_dit.cli.entrypoint import get_args, maybe_postprocess_args
  from cache_dit.cli.parallel import _validate_cfg_parallel_args
  from cache_dit.caching import load_parallelism_config

  monkeypatch.setenv("WORLD_SIZE", "4")
  args = get_args(parse=False).parse_args(["--parallel-config", f"cfg=2,{mode}=2"])
  args = maybe_postprocess_args(args)
  assert _validate_cfg_parallel_args(args) == 2
  assert args.parallel_degrees[mode] == 2
  monkeypatch.setenv("WORLD_SIZE", "2")
  with pytest.raises(ValueError, match="world size"):
    maybe_postprocess_args(args)
  key = {"tp": "tp_size", "ulysses": "ulysses_size", "ring": "ring_size"}[mode]
  config = tmp_path / "cfg_model_parallel.yaml"
  config.write_text("parallelism_config:\n  cfg_size: 2\n  " + key + ": 2\n")
  loaded = load_parallelism_config(str(config))
  assert loaded.cfg_enabled() and loaded._get_world_size() == 4
  assert _validate_cfg_parallel_args(SimpleNamespace(), loaded) == 2
