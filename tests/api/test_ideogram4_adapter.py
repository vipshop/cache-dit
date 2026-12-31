"""Regression tests for the Ideogram 4 cache integration.

`Ideogram4Pipeline` denoises with an asymmetric-CFG transformer pair: the conditional `transformer`
runs the packed [text, image] sequence, the optional `unconditional_transformer` runs image-only
positions with zeroed text features, and the two velocities are blended after the fact. Both
partitions own a `layers` stack with the `Pattern_3` block contract, so the adapter caches them as
two sibling entries (the Wan 2.2 `transformer` / `transformer_2` layout). Each partition is called
exactly once per denoising step, hence `has_separate_cfg=False` and one cache context per branch.

`Ideogram46` shares the family name prefix with `Ideogram4` and must be registered before it:
the single-stream `Ideogram46Transformer2DModel` has no sibling `unconditional_transformer`, packs
reference latents between text and image tokens, and defaults to guidance-free sampling
(`guidance_scale=1.0`, one transformer forward per step).

These CPU tests lock the adapter wiring (registration, registration order, `layers` / `Pattern_3`,
`has_separate_cfg` inference from the pipeline's default `guidance_scale`, missing-unconditional
fallback), the per-branch cache bookkeeping plus bit-exactness on tiny transformers, and the
CP/TP planner registration order.
"""
import copy
import inspect
import os
import sys
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapter, BlockAdapterRegister
from cache_dit.caching.forward_pattern import ForwardPattern

diffusers = pytest.importorskip("diffusers")

if not hasattr(diffusers, "Ideogram4Transformer2DModel"):
  pytest.skip("Ideogram 4 requires a newer diffusers", allow_module_level=True)

from diffusers.models.transformers.transformer_ideogram4 import (  # noqa: E402
  LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR,
)

IN_CHANNELS = 8
LLM_FEATURES_DIM = 32
TEXT_TOKENS = 2
IMAGE_TOKENS = 4
TOTAL_TOKENS = TEXT_TOKENS + IMAGE_TOKENS


def _tiny_transformer(seed: int = 0):
  from diffusers import Ideogram4Transformer2DModel

  torch.manual_seed(seed)
  return Ideogram4Transformer2DModel(
    in_channels=IN_CHANNELS,
    num_layers=2,
    attention_head_dim=16,
    num_attention_heads=2,
    intermediate_size=32,
    adaln_dim=8,
    llm_features_dim=LLM_FEATURES_DIM,
    mrope_section=(6, 1, 1),
  ).eval()


def _step_inputs(generator, image_only: bool = False):
  """Build one denoise-step input set, mirroring the pipeline's cond / uncond passes.

  The conditional pass feeds the packed [text, image] sequence, the unconditional one the
  image-only slice (`neg_position_ids` / `neg_segment_ids` / `neg_indicator` upstream).
  """
  seq_len = IMAGE_TOKENS if image_only else TOTAL_TOKENS
  indicator = torch.full((1, seq_len), OUTPUT_IMAGE_INDICATOR, dtype=torch.long)
  segment_ids = torch.zeros(1, seq_len, dtype=torch.long)
  position_ids = torch.zeros(1, seq_len, 3, dtype=torch.long)
  if not image_only:
    indicator[:, :TEXT_TOKENS] = LLM_TOKEN_INDICATOR
  position_ids[..., 1] = torch.arange(seq_len)  # h axis
  position_ids[..., 2] = torch.arange(seq_len)  # w axis
  return dict(
    hidden_states=torch.randn(1, seq_len, IN_CHANNELS, generator=generator),
    timestep=torch.tensor([0.5]),
    encoder_hidden_states=torch.randn(1, seq_len, LLM_FEATURES_DIM, generator=generator),
    position_ids=position_ids,
    segment_ids=segment_ids,
    indicator=indicator,
    return_dict=False,
  )


class _Ideogram4LikePipe:
  """Minimal stand-in for `Ideogram4Pipeline`: one call = one denoise step.

  `__call__` runs the conditional pass and then the unconditional one, the way the upstream
  denoising loop does. The cache adapter wraps this `__call__` to enter one cache context per
  partition, so the tests must go through it instead of calling the partitions directly.
  """

  def __init__(self, transformer, unconditional_transformer=None):
    self.transformer = transformer
    self.unconditional_transformer = unconditional_transformer

  def __call__(self, cond_inputs, uncond_inputs, num_steps: int = 1):
    cond_outs, uncond_outs = [], []
    for _ in range(num_steps):
      cond_outs.append(self.transformer(**cond_inputs)[0])
      if self.unconditional_transformer is not None:
        uncond_outs.append(self.unconditional_transformer(**uncond_inputs)[0])
    return cond_outs, uncond_outs


class Ideogram4TestPipeline(diffusers.DiffusionPipeline):
  """Tiny real DiffusionPipeline used to verify pipeline-level lifecycle handling."""

  def __init__(self, transformer, unconditional_transformer):
    super().__init__()
    self.register_modules(
      transformer=transformer,
      unconditional_transformer=unconditional_transformer,
    )

  def __call__(self, cond_inputs, uncond_inputs, num_steps: int = 1):
    for _ in range(num_steps):
      self.transformer(**cond_inputs)
      self.unconditional_transformer(**uncond_inputs)


def test_ideogram4_prefix_is_the_unique_match():
  prefixes = BlockAdapterRegister.supported_pipelines()[1]
  assert "Ideogram4" in prefixes
  matches = [name for name in prefixes if "Ideogram4Pipeline".startswith(name)]
  assert matches == ["Ideogram4"], f"ambiguous adapter prefixes for Ideogram 4: {matches}"


def test_dual_partition_adapter_wiring():
  from cache_dit.caching.block_adapters import ideogram4_adapter

  transformer, unconditional_transformer = _tiny_transformer(), _tiny_transformer(seed=1)
  pipe = _Ideogram4LikePipe(transformer, unconditional_transformer)
  adapter = ideogram4_adapter(pipe)

  assert adapter.transformer == [transformer, unconditional_transformer]
  assert adapter.blocks == [transformer.layers, unconditional_transformer.layers]
  assert adapter.blocks_name == ["layers", "layers"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3, ForwardPattern.Pattern_3]
  assert adapter.check_forward_pattern is True
  assert adapter.has_separate_cfg is False
  assert adapter.patch_functor is None
  # two distinct stacks -> two cache contexts
  assert adapter.blocks[0] is not adapter.blocks[1]


def test_missing_unconditional_transformer_degrades_to_single_partition():
  from cache_dit.caching.block_adapters import ideogram4_adapter

  transformer = _tiny_transformer()
  adapter = ideogram4_adapter(_Ideogram4LikePipe(transformer))

  assert adapter.transformer == [transformer]
  assert adapter.blocks == [transformer.layers]
  assert adapter.blocks_name == ["layers"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]
  assert adapter.has_separate_cfg is False


def test_registered_adapter_supports_transformer_only_usage():
  transformer = _tiny_transformer()
  adapter = BlockAdapterRegister.get_adapter(transformer)

  assert adapter is not None
  assert adapter.transformer == [transformer]
  assert adapter.blocks == [transformer.layers]
  assert adapter.has_separate_cfg is False


def test_transformer_only_cache_run_uses_one_context():
  transformer = _tiny_transformer()
  cache_dit.enable_cache(
    transformer,
    cache_config=DBCacheConfig(
      num_inference_steps=3,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=3,
      residual_diff_threshold=0.05,
    ),
  )

  context_names = transformer._context_names
  assert len(context_names) == 1, "the transformer-only fallback must cache one `layers` stack"

  generator = torch.Generator().manual_seed(3)
  inputs = _step_inputs(generator)
  try:
    with torch.no_grad():
      for _ in range(3):
        out = transformer(**inputs)[0]
    assert out.shape == (1, TOTAL_TOKENS, IN_CHANNELS)
    assert torch.isfinite(out).all()
    context = transformer._context_manager.get_context(context_names[0])
    assert context.transformer_executed_steps == 3
  finally:
    cache_dit.disable_cache(transformer)


def test_dual_branch_cache_lifecycle_counts_each_partition_per_step():
  from cache_dit.caching.block_adapters import ideogram4_adapter

  transformer, unconditional_transformer = _tiny_transformer(), _tiny_transformer(seed=1)
  pipe = _Ideogram4LikePipe(transformer, unconditional_transformer)
  adapter = ideogram4_adapter(pipe)

  cache_config = DBCacheConfig(
    num_inference_steps=4,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=4,
    residual_diff_threshold=0.05,
  )
  cache_dit.enable_cache(adapter, cache_config=cache_config)

  # The adapter's has_separate_cfg=False is what keeps the step counters 1:1 with the
  # denoising steps: separate-CFG bookkeeping would pair the two partitions' forwards.
  assert cache_config.enable_separate_cfg is False

  context_manager = pipe._context_manager
  assert len(adapter.unique_blocks_name) == 2
  cond_context = adapter.unique_blocks_name[0][0]
  uncond_context = adapter.unique_blocks_name[1][0]
  assert cond_context != uncond_context

  generator = torch.Generator().manual_seed(42)
  cond_inputs = _step_inputs(generator)
  uncond_inputs = _step_inputs(generator, image_only=True)
  try:
    with torch.no_grad():
      cond_outs, uncond_outs = pipe(cond_inputs, uncond_inputs, num_steps=4)
    for cond_out, uncond_out in zip(cond_outs, uncond_outs):
      assert cond_out.shape == (1, TOTAL_TOKENS, IN_CHANNELS)
      assert uncond_out.shape == (1, IMAGE_TOKENS, IN_CHANNELS)
      assert torch.isfinite(cond_out).all() and torch.isfinite(uncond_out).all()

    # One forward per partition per step: 4 steps -> 4 transformer forwards on each branch, and
    # (because `enable_separate_cfg` is False) 4 counted steps on each, not 8 on one / 2 on each.
    assert context_manager.get_context(cond_context).transformer_executed_steps == 4
    assert context_manager.get_context(uncond_context).transformer_executed_steps == 4
    assert context_manager.get_context(cond_context).executed_steps == 4
    assert context_manager.get_context(uncond_context).executed_steps == 4
  finally:
    cache_dit.disable_cache(adapter)

  # disable_cache hands the original block stacks back
  assert len(transformer.layers) == 2
  assert len(unconditional_transformer.layers) == 2


def test_cached_run_is_bit_exact_when_no_step_is_cached():
  from cache_dit.caching.block_adapters import ideogram4_adapter

  reference_transformer, reference_unconditional = _tiny_transformer(), _tiny_transformer(seed=1)
  transformer = copy.deepcopy(reference_transformer)
  unconditional_transformer = copy.deepcopy(reference_unconditional)

  pipe = _Ideogram4LikePipe(transformer, unconditional_transformer)
  adapter = ideogram4_adapter(pipe)
  cache_dit.enable_cache(
    adapter,
    cache_config=DBCacheConfig(
      num_inference_steps=3,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      max_cached_steps=0,  # caching disabled: the run must stay bit-exact
      residual_diff_threshold=0.0,
    ),
  )

  # The cached wrapper must keep both partitions' forward signatures discoverable.
  signatures = (str(inspect.signature(transformer.forward)),
                str(inspect.signature(unconditional_transformer.forward)))
  reference_signatures = (str(inspect.signature(reference_transformer.forward)),
                          str(inspect.signature(reference_unconditional.forward)))
  assert signatures == reference_signatures

  context_manager = pipe._context_manager
  generator = torch.Generator().manual_seed(7)
  cond_inputs = _step_inputs(generator)
  uncond_inputs = _step_inputs(generator, image_only=True)
  try:
    with torch.no_grad():
      cond_outs, uncond_outs = pipe(cond_inputs, uncond_inputs, num_steps=3)
      for step, (cond_out, uncond_out) in enumerate(zip(cond_outs, uncond_outs)):
        cond_ref = reference_transformer(**cond_inputs)[0]
        uncond_ref = reference_unconditional(**uncond_inputs)[0]
        torch.testing.assert_close(cond_out,
                                   cond_ref,
                                   atol=0,
                                   rtol=0,
                                   msg=f"conditional branch diverged at step {step}")
        torch.testing.assert_close(uncond_out,
                                   uncond_ref,
                                   atol=0,
                                   rtol=0,
                                   msg=f"unconditional branch diverged at step {step}")

    # The cached wrapper really ran (a missing context would silently bypass it and make the
    # bit-exactness above vacuous).
    for unique_names in adapter.unique_blocks_name:
      assert context_manager.get_context(unique_names[0]).transformer_executed_steps == 3
  finally:
    cache_dit.disable_cache(adapter)


def test_pipeline_disable_and_summary_cover_both_partitions():
  pipe = Ideogram4TestPipeline(_tiny_transformer(), _tiny_transformer(seed=1))
  cache_dit.enable_cache(
    pipe,
    cache_config=DBCacheConfig(
      num_inference_steps=2,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=2,
      residual_diff_threshold=0.05,
    ),
  )
  generator = torch.Generator().manual_seed(11)
  cond_inputs = _step_inputs(generator)
  uncond_inputs = _step_inputs(generator, image_only=True)
  with torch.no_grad():
    pipe(cond_inputs, uncond_inputs, num_steps=2)

  stats = cache_dit.summary(pipe, logging=False)
  assert len(stats) == 4
  assert all(stat.cache_options for stat in stats)

  cache_dit.disable_cache(pipe)
  assert not BlockAdapter.is_cached(pipe.transformer)
  assert not BlockAdapter.is_cached(pipe.unconditional_transformer)
  assert not hasattr(pipe.transformer, "_context_manager")
  assert not hasattr(pipe.unconditional_transformer, "_context_manager")


def test_dual_branch_cache_actually_hits_after_warmup():
  pipe = Ideogram4TestPipeline(_tiny_transformer(), _tiny_transformer(seed=1))
  cache_dit.enable_cache(
    pipe,
    cache_config=DBCacheConfig(
      num_inference_steps=6,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=1,
      max_cached_steps=6,
      residual_diff_threshold=0.05,
    ),
  )
  generator = torch.Generator().manual_seed(13)
  cond_inputs = _step_inputs(generator)
  uncond_inputs = _step_inputs(generator, image_only=True)
  try:
    with torch.no_grad():
      pipe(cond_inputs, uncond_inputs, num_steps=6)
    contexts = [
      module._context_manager.get_context(module._context_names[0])
      for module in (pipe.transformer, pipe.unconditional_transformer)
    ]
    assert all(context.get_cached_steps() for context in contexts)
    assert all(context.transformer_executed_steps == 6 for context in contexts)
  finally:
    cache_dit.disable_cache(pipe)


def test_qwen3_vl_model_text_parallel_planner_is_registered():
  from cache_dit.distributed.text_encoders.planners import _activate_text_encoder_tp_planners
  from cache_dit.distributed.text_encoders.qwen3 import Qwen3VLModelTensorParallelismPlanner
  from cache_dit.distributed.text_encoders.register import (
    TextEncoderTensorParallelismPlannerRegister, )

  _activate_text_encoder_tp_planners()
  planner = TextEncoderTensorParallelismPlannerRegister.get_planner("Qwen3VLModel")
  assert planner is Qwen3VLModelTensorParallelismPlanner


HAS_IDEOGRAM46 = hasattr(diffusers, "Ideogram46Transformer2DModel")
REF_IN_CHANNELS = 16


def _tiny_ideogram46_transformer(seed: int = 0):
  from diffusers import Ideogram46Transformer2DModel

  torch.manual_seed(seed)
  return Ideogram46Transformer2DModel(
    in_channels=IN_CHANNELS,
    ref_in_channels=REF_IN_CHANNELS,
    num_layers=2,
    attention_head_dim=16,
    num_attention_heads=2,
    intermediate_size=32,
    adaln_dim=8,
    llm_features_dim=LLM_FEATURES_DIM,
    mrope_section=(2, 1, 1),
  ).eval()


def _ideogram46_step_inputs(
  generator,
  *,
  text_tokens: int = TEXT_TOKENS,
  ref_tokens: int = 2,
  image_tokens: int = IMAGE_TOKENS,
  timestep: float = 0.5,
  with_reference: bool = True,
):
  """Build one tiny packed `[text][reference latents][image]` input set."""
  from diffusers.models.transformers.transformer_ideogram4_6 import (
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR as LLM46_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR as OUTPUT46_IMAGE_INDICATOR,
  )

  cond_tokens = text_tokens + (ref_tokens if with_reference else 0)
  seq_len = cond_tokens + image_tokens
  indicator = torch.full((1, seq_len), OUTPUT46_IMAGE_INDICATOR, dtype=torch.long)
  indicator[:, :text_tokens] = LLM46_TOKEN_INDICATOR
  if with_reference:
    indicator[:, text_tokens:cond_tokens] = INPUT_IMAGE_LATENT_INDICATOR
  position_ids = torch.zeros(1, seq_len, 3, dtype=torch.long)
  position_ids[..., 1] = torch.arange(seq_len)
  position_ids[..., 2] = torch.arange(seq_len)
  return dict(
    hidden_states=torch.randn(1, seq_len, IN_CHANNELS, generator=generator),
    timestep=torch.tensor([timestep]),
    encoder_hidden_states=torch.randn(1, text_tokens, LLM_FEATURES_DIM, generator=generator),
    position_ids=position_ids,
    segment_ids=None,
    indicator=indicator,
    reference_hidden_states=(torch.randn(1, cond_tokens, REF_IN_CHANNELS, generator=generator)
                             if with_reference else None),
    return_dict=False,
  )


def test_ideogram46_prefix_is_registered_before_ideogram4():
  prefixes = BlockAdapterRegister.supported_pipelines()[1]
  assert "Ideogram46" in prefixes
  assert "Ideogram4" in prefixes
  assert prefixes.index("Ideogram46") < prefixes.index("Ideogram4")

  def _first_match(class_name):
    return next(name for name in prefixes if class_name.startswith(name))

  assert _first_match("Ideogram46Pipeline") == "Ideogram46"
  assert _first_match("Ideogram46Transformer2DModel") == "Ideogram46"
  assert _first_match("Ideogram4Pipeline") == "Ideogram4"
  assert _first_match("Ideogram4Transformer2DModel") == "Ideogram4"


@pytest.mark.skipif(not HAS_IDEOGRAM46, reason="Ideogram 4.6 requires a newer diffusers")
def test_ideogram46_adapter_wiring_and_cfg_inference():
  from cache_dit.caching.block_adapters import ideogram46_adapter

  class _GuidanceFreePipe:

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self, prompt, guidance_scale=1.0):
      return None

  class _GuidancePipe:

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self, prompt, guidance_scale=4.0):
      return None

  transformer = _tiny_ideogram46_transformer()
  pipe = _GuidanceFreePipe(transformer)
  adapter = ideogram46_adapter(pipe)

  assert adapter.pipe is pipe
  assert adapter.transformer is transformer
  assert adapter.blocks is transformer.layers
  assert adapter.blocks_name == "layers"
  assert adapter.forward_pattern == ForwardPattern.Pattern_3
  assert adapter.check_forward_pattern is True
  assert adapter.patch_functor is None
  assert adapter.has_separate_cfg is False
  assert adapter.v2_contract.hidden_name == "hidden_states"
  assert adapter.v2_contract.encoder_name is None
  assert BlockAdapterRegister.has_separate_cfg(pipe) is False
  assert BlockAdapterRegister.get_adapter(transformer).blocks is transformer.layers
  assert BlockAdapterRegister.get_adapter(transformer).has_separate_cfg is False

  # A guidance-enabled default runs a second sequential transformer pass per step.
  guidance_adapter = ideogram46_adapter(_GuidancePipe(transformer))
  assert guidance_adapter.transformer is transformer
  assert guidance_adapter.has_separate_cfg is True
  assert BlockAdapterRegister.has_separate_cfg(guidance_adapter) is True

  class Ideogram46GuidancePipeline(diffusers.DiffusionPipeline):

    def __init__(self, transformer):
      super().__init__()
      self.register_modules(transformer=transformer)

    def __call__(self, prompt, guidance_scale=4.0):
      return None

  assert BlockAdapterRegister.has_separate_cfg(Ideogram46GuidancePipeline(transformer)) is True


@pytest.mark.skipif(not HAS_IDEOGRAM46, reason="Ideogram 4.6 requires a newer diffusers")
def test_ideogram46_cache_mc0_is_bit_exact_and_real_hits_register():
  reference = _tiny_ideogram46_transformer()
  transformer_mc0 = copy.deepcopy(reference)
  transformer_hit = copy.deepcopy(reference)

  generator = torch.Generator().manual_seed(21)
  steps = 4
  step_inputs = [
    _ideogram46_step_inputs(generator, timestep=1.0 - 0.2 * step) for step in range(steps)
  ]

  cache_dit.enable_cache(
    transformer_mc0,
    cache_config=DBCacheConfig(
      num_inference_steps=steps,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      max_cached_steps=0,
      max_continuous_cached_steps=3,
      residual_diff_threshold=0.5,
    ),
    mode="v2",
  )
  try:
    with torch.no_grad():
      for step, inputs in enumerate(step_inputs):
        cached_out = transformer_mc0(**inputs)[0]
        reference_out = reference(**inputs)[0]
        torch.testing.assert_close(cached_out,
                                   reference_out,
                                   atol=0,
                                   rtol=0,
                                   msg=f"Ideogram 4.6 mc=0 diverged at step {step}")
    context = transformer_mc0._context_manager.get_context(transformer_mc0._context_names[0])
    assert context.transformer_executed_steps == steps
    assert context.get_cached_steps() == []
  finally:
    cache_dit.disable_cache(transformer_mc0)

  cache_dit.enable_cache(
    transformer_hit,
    cache_config=DBCacheConfig(
      num_inference_steps=6,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=1,
      max_cached_steps=-1,
      max_continuous_cached_steps=-1,
      residual_diff_threshold=0.5,
    ),
    mode="v2",
  )
  hit_inputs = _ideogram46_step_inputs(generator, timestep=0.8)
  try:
    with torch.no_grad():
      for step in range(6):
        step_kwargs = dict(hit_inputs, timestep=torch.tensor([1.0 - 0.1 * step]))
        out = transformer_hit(**step_kwargs)[0]
        assert torch.isfinite(out).all()
    context = transformer_hit._context_manager.get_context(transformer_hit._context_names[0])
    assert context.transformer_executed_steps == 6
    assert context.get_cached_steps(), "constant inputs must hit the cache after warmup"
  finally:
    cache_dit.disable_cache(transformer_hit)


def _ideogram46_test_pipeline_cls():

  class Ideogram46TestPipeline(diffusers.DiffusionPipeline):

    def __init__(self, transformer):
      super().__init__()
      self.register_modules(transformer=transformer)

    def __call__(self, cond_inputs, neg_inputs, num_steps=1, guidance_scale=1.0):
      cond_outs, neg_outs = [], []
      for step in range(num_steps):
        cond = dict(cond_inputs, timestep=torch.tensor([1.0 - 0.1 * step]))
        neg = dict(neg_inputs, timestep=torch.tensor([1.0 - 0.1 * step]))
        cond_outs.append(self.transformer(**cond)[0])
        if guidance_scale != 1.0:
          neg_outs.append(self.transformer(**neg)[0])
      return cond_outs, neg_outs

  return Ideogram46TestPipeline


@pytest.mark.skipif(not HAS_IDEOGRAM46, reason="Ideogram 4.6 requires a newer diffusers")
def test_ideogram46_sequential_cfg_fails_closed_without_explicit_flag():
  Ideogram46TestPipeline = _ideogram46_test_pipeline_cls()
  pipe = Ideogram46TestPipeline(_tiny_ideogram46_transformer())
  generator = torch.Generator().manual_seed(31)
  cond_inputs = _ideogram46_step_inputs(generator, text_tokens=2, ref_tokens=2, image_tokens=4)
  neg_inputs = _ideogram46_step_inputs(generator,
                                       text_tokens=1,
                                       image_tokens=4,
                                       with_reference=False)

  cache_dit.enable_cache(
    pipe,
    cache_config=DBCacheConfig(
      num_inference_steps=3,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=1,
      max_cached_steps=-1,
      residual_diff_threshold=0.5,
    ),
    mode="v2",
  )
  try:
    assert pipe._context_manager is not None
    with pytest.raises(RuntimeError, match="enable_separate_cfg"):
      with torch.no_grad():
        pipe(cond_inputs, neg_inputs, num_steps=2, guidance_scale=4.0)
  finally:
    cache_dit.disable_cache(pipe)


@pytest.mark.skipif(not HAS_IDEOGRAM46, reason="Ideogram 4.6 requires a newer diffusers")
def test_ideogram46_sequential_cfg_branches_cache_independently():
  Ideogram46TestPipeline = _ideogram46_test_pipeline_cls()
  pipe = Ideogram46TestPipeline(_tiny_ideogram46_transformer())
  generator = torch.Generator().manual_seed(41)
  cond_inputs = _ideogram46_step_inputs(generator, text_tokens=2, ref_tokens=2, image_tokens=4)
  neg_inputs = _ideogram46_step_inputs(generator,
                                       text_tokens=1,
                                       image_tokens=4,
                                       with_reference=False)
  assert cond_inputs["hidden_states"].shape[1] != neg_inputs["hidden_states"].shape[1]

  cache_dit.enable_cache(
    pipe,
    cache_config=DBCacheConfig(
      num_inference_steps=4,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=1,
      max_cached_steps=-1,
      max_continuous_cached_steps=-1,
      residual_diff_threshold=0.5,
      enable_separate_cfg=True,
    ),
    mode="v2",
  )
  try:
    with torch.no_grad():
      cond_outs, neg_outs = pipe(cond_inputs, neg_inputs, num_steps=4, guidance_scale=4.0)
    assert len(cond_outs) == 4 and len(neg_outs) == 4
    assert all(torch.isfinite(out).all() for out in cond_outs + neg_outs)
    context = pipe._context_manager.get_context(pipe.transformer._context_names[0])
    assert context.transformer_executed_steps == 8
    assert context.get_cached_steps(), "conditional branch must record real cache hits"
    assert context.get_cfg_cached_steps(), "unconditional branch must record real cache hits"
  finally:
    cache_dit.disable_cache(pipe)


def test_ideogram46_planners_registered_before_ideogram4():
  from cache_dit.distributed.transformers.planners import (
    _activate_cp_planners,
    _activate_tp_planners,
  )
  from cache_dit.distributed.transformers.register import (
    ContextParallelismPlannerRegister,
    TensorParallelismPlannerRegister,
  )

  _activate_cp_planners()
  _activate_tp_planners()
  cp_keys = list(ContextParallelismPlannerRegister._cp_planner_registry)
  tp_keys = list(TensorParallelismPlannerRegister._tp_planner_registry)
  assert "Ideogram46Transformer2DModel" in cp_keys
  assert cp_keys.index("Ideogram46Transformer2DModel") < cp_keys.index(
    "Ideogram4Transformer2DModel")
  assert "Ideogram46Transformer2DModel" in tp_keys
  assert tp_keys.index("Ideogram46Transformer2DModel") < tp_keys.index(
    "Ideogram4Transformer2DModel")
  assert ContextParallelismPlannerRegister.get_planner(
    "Ideogram46Transformer2DModel").__name__ == "Ideogram46ContextParallelismPlanner"
  assert TensorParallelismPlannerRegister.get_planner(
    "Ideogram46Transformer2DModel").__name__ == "Ideogram46TensorParallelismPlanner"


@pytest.mark.skipif(not HAS_IDEOGRAM46, reason="Ideogram 4.6 requires a newer diffusers")
def test_ideogram46_cp_plan_contract_and_rejections():
  from cache_dit.distributed import ParallelismConfig
  from cache_dit.distributed.transformers.planners import _activate_cp_planners
  from cache_dit.distributed.transformers.register import ContextParallelismPlannerRegister
  from diffusers.models.transformers.transformer_ideogram4_6 import Ideogram46AttnProcessor

  _activate_cp_planners()
  planner = ContextParallelismPlannerRegister.get_planner("Ideogram46Transformer2DModel")()
  transformer = _tiny_ideogram46_transformer()
  plan = planner._apply(transformer=transformer,
                        parallelism_config=ParallelismConfig(ulysses_size=2))
  root = plan[""]
  assert set(root) == {"hidden_states", "position_ids", "indicator"}
  assert "encoder_hidden_states" not in root
  assert "reference_hidden_states" not in root
  assert "segment_ids" not in root
  assert plan["final_layer"].gather_dim == 1
  assert plan["final_layer"].expected_dims == 3
  assert getattr(Ideogram46AttnProcessor, "_cp_patched", False) is True
  # Re-applying the planner must not wrap the forward twice.
  wrapped = transformer.forward
  planner._apply(transformer=transformer, parallelism_config=ParallelismConfig(ulysses_size=2))
  assert transformer.forward is wrapped
  with pytest.raises(NotImplementedError, match="Ring"):
    planner._apply(transformer=transformer, parallelism_config=ParallelismConfig(ring_size=2))
  with pytest.raises(NotImplementedError, match="ulysses_anything"):
    planner._apply(transformer=transformer,
                   parallelism_config=ParallelismConfig(ulysses_size=2, ulysses_anything=True))


@pytest.mark.skipif(not HAS_IDEOGRAM46, reason="Ideogram 4.6 requires a newer diffusers")
def test_ideogram46_tp_shard_attrs_exist_and_divide():
  from cache_dit.distributed.utils import shard_div_attr

  transformer = _tiny_ideogram46_transformer()
  for block in transformer.layers:
    attention = block.attention
    assert hasattr(attention, "num_heads")
    assert attention.num_heads == 2
    assert attention.head_dim == 16
    assert all(hasattr(attention, name) for name in ("to_q", "to_k", "to_v", "to_out"))
    assert all(hasattr(block.feed_forward, name) for name in ("w1", "w2", "w3"))
    assert hasattr(block, "adaln_modulation")
  shard_div_attr(transformer.layers[0].attention, "num_heads", 2)
  assert transformer.layers[0].attention.num_heads == 1


def _ideogram46_padded_batch_inputs():
  """Build a packed two-prompt batch whose CP2 chunk boundary falls inside cond tokens.

  Layout per row: `[left pad][text][reference latents][image]`. Row 0 has 2 text + 2
  reference tokens (left-padded to `cond_len=6`), row 1 has 6 text tokens and no reference.
  With 4 image tokens the packed length is 10, so CP2 splits it into `[0, 5)` / `[5, 10)`:
  rank 1's window starts at global position 5, where row 0 holds its last reference token
  and row 1 holds its last text token. A mis-aligned conditioning slice (chunking
  `encoder_hidden_states`/`reference_hidden_states` by their own length, or slicing from 0)
  therefore injects the wrong tokens and fails the parity check.
  """
  from diffusers.models.transformers.transformer_ideogram4_6 import (
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR as LLM46_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR as OUTPUT46_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR as PAD46_INDICATOR,
  )

  text_lengths = (2, 6)
  ref_lengths = (2, 0)
  cond_len = 6
  grid_h, grid_w = 2, 2
  image_tokens = grid_h * grid_w
  seq_len = cond_len + image_tokens
  batch_size = 2

  h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
  w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
  image_pos = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + 65536

  position_ids = torch.zeros(batch_size, seq_len, 3, dtype=torch.long)
  segment_ids = torch.full((batch_size, seq_len), PAD46_INDICATOR, dtype=torch.long)
  indicator = torch.full((batch_size, seq_len), PAD46_INDICATOR, dtype=torch.long)
  for b, (num_text, num_ref) in enumerate(zip(text_lengths, ref_lengths)):
    text_start = cond_len - num_text - num_ref
    ref_start = text_start + num_text
    text_pos = torch.arange(num_text)
    position_ids[b, text_start:ref_start] = torch.stack([text_pos, text_pos, text_pos], dim=1)
    indicator[b, text_start:ref_start] = LLM46_TOKEN_INDICATOR
    if num_ref:
      ref_pos = torch.arange(num_text, num_text + num_ref)
      position_ids[b, ref_start:cond_len] = torch.stack([ref_pos, ref_pos, ref_pos], dim=1)
      indicator[b, ref_start:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
    position_ids[b, cond_len:] = image_pos
    indicator[b, cond_len:] = OUTPUT46_IMAGE_INDICATOR
    segment_ids[b, text_start:] = 1

  generator = torch.Generator().manual_seed(5)
  return dict(
    hidden_states=torch.randn(batch_size, seq_len, IN_CHANNELS, generator=generator),
    timestep=torch.tensor([0.4, 0.6]),
    encoder_hidden_states=torch.randn(batch_size, 6, LLM_FEATURES_DIM, generator=generator),
    position_ids=position_ids,
    segment_ids=segment_ids,
    indicator=indicator,
    reference_hidden_states=torch.randn(batch_size, cond_len, REF_IN_CHANNELS, generator=generator),
    return_dict=False,
  )


def _ideogram46_cp_rank(rank: int, world_size: int, rendezvous: str) -> None:
  from cache_dit import ParallelismConfig

  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=timedelta(seconds=90),
  )
  try:
    transformer = _tiny_ideogram46_transformer().float()
    inputs = _ideogram46_padded_batch_inputs()
    with torch.no_grad():
      reference = transformer(**inputs)[0].clone()

    cpu = torch.device("cpu")
    with (
        patch.object(torch.accelerator, "current_accelerator", return_value=cpu),
        patch.object(torch._C, "_get_accelerator", return_value=cpu),
    ):
      cache_dit.enable_cache(transformer, parallelism_config=ParallelismConfig(ulysses_size=2))
      cp_config = getattr(transformer, "_cp_config", None)
      assert cp_config is not None and cp_config.ulysses_degree == 2
      assert cp_config._flattened_mesh.size() == world_size
      plan = transformer._cp_plan
      assert "encoder_hidden_states" not in plan[""]
      assert "reference_hidden_states" not in plan[""]
      assert "segment_ids" not in plan[""]
      with torch.no_grad():
        output = transformer(**inputs)[0]

    assert output.shape == reference.shape
    torch.testing.assert_close(output, reference, rtol=2e-4, atol=2e-4)
    dist.barrier()
  finally:
    dist.destroy_process_group()
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(0)


@pytest.mark.skipif(not HAS_IDEOGRAM46, reason="Ideogram 4.6 requires a newer diffusers")
@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_ideogram46_cp2_prefix_window_parity_tiny(tmp_path):
  """Two-rank Gloo CP parity with the chunk boundary inside the cond (text/ref) region."""
  mp.spawn(
    _ideogram46_cp_rank,
    args=(2, str(tmp_path / "ideogram46-cp-rendezvous")),
    nprocs=2,
    join=True,
  )
