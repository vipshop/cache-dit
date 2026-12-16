"""Real tiny Diffusers pipelines: branch work, pre-broadcast parity and cache hits.

No pretrained weights or text encoders are downloaded. CPU/Gloo always runs; two-device NCCL
requires CACHE_DIT_TEST_CUDA=1. The schedulers are deterministic so their pre-broadcast outputs
can be checked independently of CFG's latent synchronization.
"""

import copy
import functools
import inspect
import os
from datetime import timedelta
from types import MethodType

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_STEPS = 4
_KINDS = ("qwen", "wan", "wan_dual", "cogvideox", "zimage")


def _clone(value):
  if isinstance(value, torch.Tensor):
    return value.detach().clone()
  if isinstance(value, dict):
    return {key: _clone(item) for key, item in value.items()}
  return copy.deepcopy(value)


def _cpu(value):
  return value.detach().float().cpu().clone()


def _image(output):
  return output.images if hasattr(output, "images") else output.frames


def _identity_callback(pipe, index, timestep, callback_kwargs):
  return callback_kwargs


def _build_pipeline(kind, device):
  from diffusers import FlowMatchEulerDiscreteScheduler

  torch.manual_seed(7)
  if kind == "qwen":
    from diffusers import QwenImagePipeline, QwenImageTransformer2DModel

    transformer = QwenImageTransformer2DModel(
      in_channels=16,
      out_channels=4,
      num_layers=2,
      num_attention_heads=4,
      attention_head_dim=8,
      joint_attention_dim=32,
      axes_dims_rope=(2, 2, 4),
    ).to(device).eval()
    pipe = QwenImagePipeline(transformer=transformer,
                             scheduler=FlowMatchEulerDiscreteScheduler(),
                             vae=None,
                             text_encoder=None,
                             tokenizer=None)
  elif kind in ("wan", "wan_dual"):
    from diffusers import WanPipeline, WanTransformer3DModel

    def build_transformer():
      return WanTransformer3DModel(
        in_channels=4,
        out_channels=4,
        num_layers=2,
        num_attention_heads=4,
        attention_head_dim=8,
        text_dim=32,
        freq_dim=32,
        ffn_dim=64,
      ).to(device).eval()

    transformer = build_transformer()
    second = build_transformer() if kind == "wan_dual" else None
    pipe = WanPipeline(transformer=transformer,
                       transformer_2=second,
                       boundary_ratio=0.5 if second is not None else None,
                       scheduler=FlowMatchEulerDiscreteScheduler(),
                       vae=None,
                       text_encoder=None,
                       tokenizer=None)
  else:
    from diffusers import CogVideoXPipeline, CogVideoXTransformer3DModel, CogVideoXDDIMScheduler

    transformer = CogVideoXTransformer3DModel(
      in_channels=4,
      out_channels=4,
      num_layers=2,
      num_attention_heads=4,
      attention_head_dim=8,
      text_embed_dim=32,
      time_embed_dim=32,
      sample_height=4,
      sample_width=4,
      sample_frames=5,
      max_text_seq_length=6,
      use_rotary_positional_embeddings=False,
    ).to(device).eval()
    pipe = CogVideoXPipeline(transformer=transformer,
                             scheduler=CogVideoXDDIMScheduler(),
                             vae=None,
                             text_encoder=None,
                             tokenizer=None)
  pipe.set_progress_bar_config(disable=True)
  return pipe


def _inputs(kind, device, batch=1, masked=True):
  generator = torch.Generator(device="cpu").manual_seed(19)

  def randn(*shape):
    return torch.randn(*shape, generator=generator).to(device)

  args = dict(prompt_embeds=randn(batch, 5 if kind != "cogvideox" else 6, 32),
              negative_prompt_embeds=randn(batch, 3 if kind != "cogvideox" else 6, 32),
              height=32,
              width=32,
              num_inference_steps=_STEPS,
              output_type="latent")
  if kind == "qwen":
    args.update(true_cfg_scale=3.0,
                latents=randn(batch, 4, 16),
                prompt_embeds_mask=torch.ones(batch, 5, device=device, dtype=torch.bool),
                negative_prompt_embeds_mask=torch.ones(batch, 3, device=device, dtype=torch.bool))
    if masked:
      args["prompt_embeds_mask"][:, -1] = False
      args["negative_prompt_embeds_mask"][:, 0] = False
  elif kind in ("wan", "wan_dual"):
    args.update(guidance_scale=3.0, num_frames=5, latents=randn(batch, 4, 2, 4, 4))
  else:
    args.update(guidance_scale=3.0,
                num_frames=5,
                latents=randn(batch, 2, 4, 4, 4),
                max_sequence_length=6,
                use_dynamic_cfg=True,
                callback_on_step_end=_identity_callback)
  return args


class _Trace:
  """Record native forward and scheduler work before CFG's result broadcasts."""

  def __init__(self, pipe):
    self.forward = []
    self.scheduler = []
    self.fail_next = False
    self.models = [(name, getattr(pipe, name)) for name in ("transformer", "transformer_2")
                   if getattr(pipe, name, None) is not None]
    for name, model in self.models:
      self._wrap_forward(name, model)
    self._wrap_scheduler(pipe.scheduler)

  def clear(self):
    self.forward.clear()
    self.scheduler.clear()

  def snapshot(self):
    return copy.deepcopy((self.forward, self.scheduler))

  def _wrap_forward(self, name, model):
    original = model.forward
    signature = inspect.signature(original)
    trace = self

    @functools.wraps(type(model).forward)
    def traced(this, *args, **kwargs):
      if trace.fail_next:
        trace.fail_next = False
        raise ValueError("injected native branch failure")
      bound = signature.bind(*args, **kwargs)
      output = original(*args, **kwargs)
      trace.forward.append({
        "model": name,
        "branch": getattr(this, "_cfg_parallel_branch", None),
        "condition": _cpu(bound.arguments["encoder_hidden_states"]),
        "prediction": _cpu(output[0]),
      })
      return output

    model.forward = MethodType(traced, model)

  def _wrap_scheduler(self, scheduler):
    original = scheduler.step
    trace = self

    @functools.wraps(type(scheduler).step)
    def traced(this, *args, **kwargs):
      prediction = _cpu(args[0] if args else kwargs["model_output"])
      output = original(*args, **kwargs)
      sample = output[0] if isinstance(output, tuple) else output.prev_sample
      trace.scheduler.append((prediction, _cpu(sample)))
      return output

    scheduler.step = MethodType(traced, scheduler)


def _assert_native_parity(kind, actual, reference, cfg_rank, batch, atol=3e-4):
  forwards, schedulers = actual
  ref_forwards, ref_schedulers = reference
  assert len(forwards) == _STEPS, "each rank must execute exactly one native forward per step"
  assert len(schedulers) == len(ref_schedulers) == _STEPS
  for index, row in enumerate(forwards):
    if kind == "cogvideox":
      source = ref_forwards[index]
      expected_prediction = source["prediction"].chunk(2)[cfg_rank]
      expected_condition = source["condition"].chunk(2)[cfg_rank]
      expected_branch = "uncond" if cfg_rank == 0 else "cond"
    else:
      source = ref_forwards[2 * index + cfg_rank]
      expected_prediction = source["prediction"]
      expected_condition = source["condition"]
      expected_branch = "cond" if cfg_rank == 0 else "uncond"
    assert row["model"] == source["model"]
    assert row["branch"] == expected_branch
    assert row["condition"].shape[0] == batch
    torch.testing.assert_close(row["condition"], expected_condition, rtol=0, atol=0)
    torch.testing.assert_close(row["prediction"], expected_prediction, rtol=atol, atol=atol)
  for (prediction, sample), (ref_prediction, ref_sample) in zip(schedulers, ref_schedulers):
    # Both checks happen before the production wrapper broadcasts rank 0's sample.
    torch.testing.assert_close(prediction, ref_prediction, rtol=atol, atol=atol)
    torch.testing.assert_close(sample, ref_sample, rtol=atol, atol=atol)


def _exercise_uncached(kind, device, rank, batch=1, parallel_kwargs=None):
  import cache_dit

  pipe = _build_pipeline(kind, device)
  trace = _Trace(pipe)
  args = _inputs(kind, device, batch=batch, masked=True)
  if kind == "qwen" and not parallel_kwargs:
    # Native Qwen accepts independent mask dtypes in either direction.
    key = "negative_prompt_embeds_mask" if batch == 1 else "prompt_embeds_mask"
    args[key] = args[key].long()
  with torch.inference_mode():
    expected = _image(pipe(**_clone(args))).clone()
    reference = trace.snapshot()
    trace.clear()
    config = cache_dit.ParallelismConfig(cfg_size=2, **(parallel_kwargs or {}))
    cache_dit.enable_cache(pipe, parallelism_config=config, attention_backend="native")
    if kind == "qwen" and batch == 1:
      # A failed re-enable must leave the original CFG-only pipeline usable
      # and must not leave a stale CFG forward after disable_cache below.
      handle, cls, forward = pipe._cache_dit_cfg_parallel_handle, type(
        pipe), pipe.transformer.forward
      with pytest.raises(ValueError, match="already enabled"):
        cache_dit.enable_cache(pipe,
                               cache_config=cache_dit.DBCacheConfig(),
                               parallelism_config=config)
      for incompatible in (dict(enable_seacache=True), dict(enable_softcache=True),
                           dict(mode="v2")):
        with pytest.raises(ValueError, match="SeaCache or SoftCache|mode=v1"):
          cache_dit.enable_cache(pipe, cache_config=cache_dit.DBCacheConfig(**incompatible))
      assert pipe._cache_dit_cfg_parallel_handle is handle
      assert type(pipe) is cls and pipe.transformer.forward is forward
      assert not hasattr(pipe, "_cache_dit_call_wrapper")
    # MP siblings deliberately start with different latents as well as opposite CFG branches.
    actual_args = _clone(args)
    actual_args["latents"] += rank * 0.125
    actual = _image(pipe(**actual_args))
    cfg_rank = pipe._cache_dit_cfg_parallel_handle.rank
    _assert_native_parity(kind, trace.snapshot(), reference, cfg_rank, batch)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
    if kind == "wan_dual":
      assert {row["model"] for row in trace.forward} == {"transformer", "transformer_2"}

    if not parallel_kwargs:
      if batch == 1 and kind in ("qwen", "wan"):
        trace.fail_next = rank == 1
        with pytest.raises(RuntimeError, match="injected native branch failure"):
          pipe(**_clone(args))
        assert pipe._cache_dit_cfg_parallel_handle.request is None
        trace.clear()
        torch.testing.assert_close(_image(pipe(**_clone(args))), expected, rtol=3e-4, atol=3e-4)
        _assert_native_parity(kind, trace.snapshot(), reference, cfg_rank, batch)
      # Guidance-disabled requests must not invent or cache a second branch.
      trace.clear()
      off = _clone(args)
      off["true_cfg_scale" if kind == "qwen" else "guidance_scale"] = 1.0
      off_output = _image(pipe(**off)).clone()
      assert len(trace.forward) == _STEPS
      assert {row["branch"] for row in trace.forward} == {"cond"}
      if kind != "cogvideox":
        with pytest.raises((ValueError, RuntimeError), match="callback"):
          pipe(**dict(args, callback_on_step_end=_identity_callback))
        assert pipe._cache_dit_cfg_parallel_handle.request is None
      cache_dit.disable_cache(pipe)
      assert not hasattr(pipe, "_cache_dit_cfg_parallel_handle")
      torch.testing.assert_close(_image(pipe(**_clone(off))), off_output, rtol=3e-4, atol=3e-4)
      torch.testing.assert_close(_image(pipe(**_clone(args))), expected, rtol=3e-4, atol=3e-4)
    else:
      # TP mutates the weights and is retained; do not pretend disabling CFG undoes TP.
      cache_dit.disable_cache(pipe)


def _exercise_text_prompt_capture(device):
  import cache_dit

  pipe = _build_pipeline("qwen", device)
  args = _inputs("qwen", device)
  trace = _Trace(pipe)
  payloads = {
    "positive": (args.pop("prompt_embeds"), args.pop("prompt_embeds_mask")),
    "negative": (args.pop("negative_prompt_embeds"), args.pop("negative_prompt_embeds_mask")),
  }

  def text_features(this, prompts, device=None, dtype=None):
    embeds, mask = payloads[prompts[0]]
    return embeds.to(device=device, dtype=dtype or embeds.dtype).clone(), mask.to(device).clone()

  # Keep real encode_prompt and its positive/negative call sequence, while
  # replacing only the heavyweight VL text encoder with deterministic features.
  pipe._get_qwen_prompt_embeds = MethodType(text_features, pipe)
  args.update(prompt="positive", negative_prompt="negative")
  with torch.inference_mode():
    expected = _image(pipe(**_clone(args)))
    reference = trace.snapshot()
    trace.clear()
    cache_dit.enable_cache(pipe,
                           parallelism_config=cache_dit.ParallelismConfig(cfg_size=2),
                           attention_backend="native")
    try:
      actual = _image(pipe(**_clone(args)))
      _assert_native_parity("qwen", trace.snapshot(), reference,
                            pipe._cache_dit_cfg_parallel_handle.rank, 1)
      torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
    finally:
      cache_dit.disable_cache(pipe)


def _cache_stats(pipe):
  stats = []
  for name in ("transformer", "transformer_2"):
    model = getattr(pipe, name, None)
    if model is None:
      continue
    manager = model._context_manager
    for context_name in model._context_names:
      with manager.enter_context(context_name):
        stats.append((name, manager.get_current_step(), tuple(manager.get_cached_steps()),
                      manager.enable_separate_cfg()))
  return stats


def _parallel_layout(pipe):
  result = []
  for name in ("transformer", "transformer_2"):
    model = getattr(pipe, name, None)
    if model is None:
      continue
    parameters = tuple(
      (key, tuple(value.to_local().shape if hasattr(value, "to_local") else value.shape))
      for key, value in model.named_parameters())
    heads = tuple((key, module.heads) for key, module in model.named_modules()
                  if isinstance(getattr(module, "heads", None), int))
    hooks = tuple((key, tuple(module._cache_dit_hook._hook_order))
                  for key, module in model.named_modules() if hasattr(module, "_cache_dit_hook"))
    result.append((name, parameters, heads, hooks))
  return result


def _exercise_cached(kind, device, parallel_kwargs=None, reduce_guard=None):
  reference, stats = _run_cached(kind, device, parallel_kwargs, reduce_guard, "together")
  if kind == "qwen":
    for order in ("cache_first", "cfg_first"):
      result, staged_stats = _run_cached(kind, device, parallel_kwargs, reduce_guard, order)
      assert staged_stats == stats
      torch.testing.assert_close(result, reference, rtol=3e-4, atol=3e-4)


def _run_cached(kind, device, parallel_kwargs, reduce_guard, order):
  import cache_dit

  pipe = _build_pipeline(kind, device)
  trace = _Trace(pipe)
  args = _inputs(kind, device, masked=True)
  config = cache_dit.ParallelismConfig(cfg_size=2, **(parallel_kwargs or {}))
  user_cache = cache_dit.DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_continuous_cached_steps=3,
    residual_diff_threshold=0.99,
    num_inference_steps=_STEPS,
    enable_separate_cfg=True,
  )
  if order == "cache_first":
    cache_dit.enable_cache(pipe, cache_config=user_cache, attention_backend="native")
    cache_dit.enable_cache(pipe, parallelism_config=config, attention_backend="native")
  elif order == "cfg_first":
    cache_dit.enable_cache(pipe, parallelism_config=config, attention_backend="native")
    handle = pipe._cache_dit_cfg_parallel_handle
    group = handle.control_group
    cache_dit.enable_cache(pipe, cache_config=user_cache)
    assert pipe._cache_dit_cfg_parallel_handle is handle and handle.control_group is group
  else:
    cache_dit.enable_cache(pipe,
                           cache_config=user_cache,
                           parallelism_config=config,
                           attention_backend="native")
  assert user_cache.enable_separate_cfg is True
  context = reduce_guard(config) if reduce_guard is not None else None
  try:
    if context is not None:
      context.__enter__()
    with torch.inference_mode():
      first = _image(pipe(**_clone(args))).clone()
      first_stats = _cache_stats(pipe)
      assert len(trace.forward) == _STEPS
      cfg_rank = pipe._cache_dit_cfg_parallel_handle.rank
      branch = ("uncond" if cfg_rank == 0 else "cond") if kind == "cogvideox" else (
        "cond" if cfg_rank == 0 else "uncond")
      assert {row["branch"] for row in trace.forward} == {branch}
      assert any(row[2] for row in first_stats), "test must exercise real cache hits"
      assert all(not row[3] for row in first_stats)
      if kind != "wan_dual":
        assert all(row[1] == _STEPS - 1 for row in first_stats)
      trace.clear()
      second = _image(pipe(**_clone(args))).clone()
      assert _cache_stats(pipe) == first_stats
      torch.testing.assert_close(first, second, rtol=0, atol=0)
      assert torch.isfinite(second).all()
      assert len(trace.forward) == _STEPS
      stats = [None] * dist.get_world_size()
      dist.all_gather_object(stats, (cfg_rank, first_stats))
      if parallel_kwargs:
        siblings = [value for branch_rank, value in stats if branch_rank == cfg_rank]
        assert all(value == siblings[0] for value in siblings)
        for _, model in trace.models:
          assert model._parallelism_config is config
        layout = _parallel_layout(pipe)
        cache_dit.disable_cache(pipe)
        different = cache_dit.ParallelismConfig(cfg_size=2, **parallel_kwargs)
        with pytest.raises(ValueError, match="config|Config|reuse|Reuse"):
          cache_dit.enable_cache(pipe,
                                 cache_config=user_cache,
                                 parallelism_config=different,
                                 attention_backend="native")
        trace.clear()
        cache_dit.enable_cache(pipe,
                               cache_config=user_cache,
                               parallelism_config=config,
                               attention_backend="native")
        assert _parallel_layout(pipe) == layout, "CP hooks or TP shards changed on re-enable"
        third = _image(pipe(**_clone(args)))
        assert len(trace.forward) == _STEPS
        assert _cache_stats(pipe) == first_stats
        torch.testing.assert_close(third, first, rtol=3e-4, atol=3e-4)
      return first, stats
  finally:
    if context is not None:
      context.__exit__(None, None, None)
    cache_dit.disable_cache(pipe)


def _exercise_incompatible_cache(device):
  import cache_dit

  pipe = _build_pipeline("qwen", device)
  cache = cache_dit.DBCacheConfig(enable_seacache=True,
                                  seacache_feature_shape=(2, 2),
                                  enable_separate_cfg=False)
  config = cache_dit.ParallelismConfig(cfg_size=2)
  cache_dit.enable_cache(pipe, cache_config=cache, attention_backend="native")
  try:
    forward = pipe.transformer.forward
    with pytest.raises(ValueError, match="SeaCache or SoftCache"):
      cache_dit.enable_cache(pipe, parallelism_config=config)
    assert config._mesh is None
    assert pipe.transformer.forward is forward
    assert not hasattr(pipe, "_cache_dit_cfg_parallel_handle")
  finally:
    cache_dit.disable_cache(pipe)


def _exercise_zimage_embeddings(device):
  from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline, ZImageTransformer2DModel
  from cache_dit import DBCacheConfig, ParallelismConfig, ParamsModifier, disable_cache, enable_cache

  torch.manual_seed(7)
  transformer = ZImageTransformer2DModel(in_channels=4,
                                         dim=128,
                                         n_layers=2,
                                         n_refiner_layers=1,
                                         n_heads=1,
                                         n_kv_heads=1,
                                         cap_feat_dim=16).to(device).eval()
  pipe = ZImagePipeline(scheduler=FlowMatchEulerDiscreteScheduler(),
                        vae=None,
                        text_encoder=None,
                        tokenizer=None,
                        transformer=transformer)
  pipe.set_progress_bar_config(disable=True)
  args = dict(
    prompt_embeds=[torch.randn(tokens, 16, device=device) for tokens in (41, 17)],
    negative_prompt_embeds=[torch.randn(tokens, 16, device=device) for tokens in (16, 35)],
    latents=torch.randn(4, 4, 4, 4, device=device),
    num_images_per_prompt=2,
    num_inference_steps=_STEPS,
    guidance_scale=3.0,
    height=32,
    width=32,
    output_type="latent",
  )
  with torch.inference_mode():
    reference = pipe(**_clone(args)).images
    # Use one actual ParamsModifier and keep all steps in warmup to compare the
    # exact forward path while the cache adapters are installed.
    cache = DBCacheConfig(Fn_compute_blocks=1,
                          Bn_compute_blocks=0,
                          max_warmup_steps=_STEPS,
                          enable_separate_cfg=False)
    enable_cache(pipe,
                 cache_config=cache,
                 params_modifiers=ParamsModifier(cache_config=cache),
                 parallelism_config=ParallelismConfig(cfg_size=2),
                 attention_backend="native")
    try:
      actual = pipe(**_clone(args)).images
      torch.testing.assert_close(actual, reference, rtol=3e-4, atol=3e-4)
    finally:
      disable_cache(pipe)


def _run_model_rank(rank, init_file, cuda, kind):
  torch.set_num_threads(1)
  device = torch.device("cuda", rank) if cuda else torch.device("cpu")
  if cuda:
    torch.cuda.set_device(rank)
  dist.init_process_group("nccl" if cuda else "gloo",
                          init_method="file://" + init_file,
                          rank=rank,
                          world_size=2,
                          timeout=timedelta(seconds=120))
  try:
    if kind == "zimage":
      _exercise_zimage_embeddings(device)
      return
    _exercise_uncached(kind, device, rank, batch=1)
    _exercise_uncached(kind, device, rank, batch=2)
    if kind == "qwen":
      _exercise_text_prompt_capture(device)
      _exercise_incompatible_cache(device)
    _exercise_cached(kind, device)
  finally:
    dist.destroy_process_group()


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("cuda", [False, True])
def test_real_cfg_pipeline_models(tmp_path, kind, cuda):
  if cuda and (os.environ.get("CACHE_DIT_TEST_CUDA") != "1" or torch.cuda.device_count() < 2):
    pytest.skip("set CACHE_DIT_TEST_CUDA=1 with two CUDA devices")
  mp.spawn(_run_model_rank, args=(str(tmp_path / "init"), cuda, kind), nprocs=2, join=True)
