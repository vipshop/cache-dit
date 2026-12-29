"""Regression tests for the MAGI-2 Preview cache integration.

MAGI-2 Preview ships its own pipeline (`cache_dit.models.pipelines.magi2`) because diffusers has no
equivalent 114B audio-video MoE. These tests lock the adapter wiring (`block.layers` +
`Pattern_3` + non-separate CFG), the explicit stack assertions that replace the lenient
`_relaxed_assert` path, and the cached-run bookkeeping on a tiny configuration (no weights, CPU only).
"""
import copy

import pytest
import torch
from diffusers import DiffusionPipeline

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.forward_pattern import ForwardPattern
from cache_dit.models.pipelines.magi2.configuration import (
  Magi2MHCConfig,
  Magi2MoEConfig,
  Magi2PreviewConfig,
)
from cache_dit.models.pipelines.magi2.data_proxy import Magi2DataProxy, ModelInput
from cache_dit.models.pipelines.magi2.transformer import (
  Magi2PreviewTransformer,
  Magi2TransformerLayer,
)

NUM_LAYERS = 3
NUM_STEPS = 3
VIDEO_CHANNELS = 4
AUDIO_CHANNELS = 4
TEXT_CHANNELS = 8
LATENT_T = 2
LATENT_H = 4
LATENT_W = 4
AUDIO_TOKENS = 6
TEXT_TOKENS = 5
TIME_CHANNEL_DIM = 8


def tiny_config(**overrides) -> Magi2PreviewConfig:
  """Build a two-layer-scale config that exercises the dense, multimodal and MoE paths.

  :param overrides: Field overrides applied on top of the tiny defaults.
  :returns: A validated tiny config.
  """

  config = dict(
    num_layers=NUM_LAYERS,
    hidden_size=32,
    head_dim=8,
    num_query_groups=4,
    video_in_channels=VIDEO_CHANNELS,
    audio_in_channels=AUDIO_CHANNELS,
    text_in_channels=TEXT_CHANNELS,
    multimodal_layers=(0, ),
    params_dtype=torch.float32,
    mhc=Magi2MHCConfig(num_streams=2, sinkhorn_iterations=2),
    moe=Magi2MoEConfig(
      num_heads=2,
      num_experts=4,
      top_k=2,
      expert_intermediate_size=8,
      shared_expert_intermediate_size=8,
      modality_shared_expert_intermediate_size=8,
      layers=(1, ),
    ),
  )
  config.update(overrides)
  instance = Magi2PreviewConfig(**config)
  instance.validate()
  return instance


def tiny_transformer(seed: int = 0, **overrides) -> Magi2PreviewTransformer:
  """Build a tiny transformer with seeded weights.

  :param seed: Torch seed.
  :param overrides: Config overrides.
  :returns: The transformer in eval mode.
  """

  torch.manual_seed(seed)
  model = Magi2PreviewTransformer(tiny_config(**overrides)).eval()
  # The vendored modules allocate with `torch.empty` (the released weights are loaded on top), so a
  # test must fill every parameter itself: uninitialized memory makes runs order dependent.
  generator = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for parameter in model.parameters():
      parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.02)
  return model


def step_inputs(seed: int = 1):
  """Build one packed denoising-step input.

  :param seed: Torch seed.
  :returns: ``(packed_model_args, output_layout)``.
  """

  generator = torch.Generator().manual_seed(seed)
  batch = 2  # conditional + unconditional packed into one varlen sequence
  data = ModelInput(
    x_t=torch.randn(batch, VIDEO_CHANNELS, LATENT_T, LATENT_H, LATENT_W, generator=generator),
    audio_x_t=torch.randn(batch, AUDIO_TOKENS, AUDIO_CHANNELS, generator=generator),
    audio_feat_len=[AUDIO_TOKENS] * batch,
    txt_feat=torch.randn(batch, TEXT_TOKENS, TEXT_CHANNELS, generator=generator),
    txt_feat_len=[TEXT_TOKENS] * batch,
    t=torch.tensor([0.5] * batch),
    per_token_video_t=torch.full((batch, 1, LATENT_T, LATENT_H, LATENT_W), 0.5),
    per_token_audio_t=torch.full((batch, AUDIO_TOKENS, 1), 0.5),
  )
  packed = Magi2DataProxy(Magi2DataProxyConfigForTest()).process_input(data)
  return packed.model_args, packed.output_layout


def Magi2DataProxyConfigForTest():
  """Return the packing config used by the tests (small time channel).

  :returns: A data-proxy config.
  """

  from cache_dit.models.pipelines.magi2.data_proxy import Magi2PreviewDataProxyConfig

  return Magi2PreviewDataProxyConfig(time_channel_dim=TIME_CHANNEL_DIM)


class Magi2PreviewTestPipelineBase(DiffusionPipeline):
  """Minimal stand-in for `Magi2PreviewPipeline`: registers `transformer` and drives the sampler
  loop."""

  def __init__(self, transformer: Magi2PreviewTransformer) -> None:
    super().__init__()
    self.register_modules(transformer=transformer)

  def __call__(self, model_args, num_steps: int = NUM_STEPS):
    """Run ``num_steps`` transformer calls and return the per-step outputs.

    :param model_args: Packed positional arguments of the transformer.
    :param num_steps: Number of denoising steps.
    :returns: One output tensor per step.
    """

    outputs = []
    with torch.no_grad():
      for _ in range(num_steps):
        outputs.append(self.transformer(*model_args))
    return outputs


def Magi2PreviewTestPipeline(transformer: Magi2PreviewTransformer):
  """Build a test pipeline bound to a fresh class.

  cache-dit patches `pipe.__class__.__call__` to open one cache context per inference, so two
  pipelines sharing a class would share the first test's context manager. A per-call subclass keeps
  the tests independent.

  :param transformer: Transformer to register.
  :returns: The test pipeline instance.
  """

  class _Pipeline(Magi2PreviewTestPipelineBase):
    pass

  return _Pipeline(transformer)


def test_prefix_is_the_unique_match():
  """`Magi2Preview` must be the only adapter prefix matching the transformer class."""

  prefixes = BlockAdapterRegister.supported_pipelines()[1]
  assert "Magi2Preview" in prefixes
  matches = [name for name in prefixes if "Magi2PreviewTransformer".startswith(name)]
  assert matches == ["Magi2Preview"], f"ambiguous adapter prefixes for MAGI-2: {matches}"


def test_adapter_wiring():
  """The adapter must point at the inner block stack with the documented contract."""

  from cache_dit.caching.block_adapters import magi2_preview_adapter

  transformer = tiny_transformer()
  pipe = Magi2PreviewTestPipeline(transformer)
  adapter = magi2_preview_adapter(pipe)

  assert adapter.transformer is transformer.block
  assert adapter.blocks is transformer.block.layers
  assert adapter.blocks_name == "layers"
  assert adapter.forward_pattern == ForwardPattern.Pattern_3
  assert adapter.check_forward_pattern is True
  # One forward per step already carries both CFG branches.
  assert adapter.has_separate_cfg is False
  # No loop-body state to keep alive, so no structural patch is installed.
  assert adapter.patch_functor is None


def test_registered_adapter_supports_transformer_only_usage():
  """The registry must resolve the adapter from a bare transformer as well."""

  transformer = tiny_transformer()
  adapter = BlockAdapterRegister.get_adapter(transformer)

  assert adapter is not None
  assert adapter.transformer is transformer.block
  assert adapter.blocks is transformer.block.layers


def test_forward_pattern_is_validated():
  """`check_forward_pattern=True` must accept the built-in layer signature."""

  transformer = tiny_transformer()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.check_forward_pattern is True
  # A plain `torch.nn.Module` block would fail the check; ours declares the released signature.
  import inspect

  parameters = list(inspect.signature(Magi2TransformerLayer.forward).parameters)
  assert parameters[1] == "hidden_states"


def test_adapter_rejects_a_wrong_stack():
  """A transformer whose `block` is not the released container must fail fast."""

  from cache_dit.caching.block_adapters import magi2_preview_adapter

  class _WrongStack(torch.nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.layers = torch.nn.ModuleList([torch.nn.Identity()])

  transformer = tiny_transformer()
  transformer.block = _WrongStack()
  with pytest.raises(AssertionError, match="Magi2TransformerBlock"):
    magi2_preview_adapter(Magi2PreviewTestPipeline(transformer))


def test_repeated_blocks_are_declared():
  """Regional quantization and `compile_repeated_blocks` discover the stack from
  `_repeated_blocks`."""

  transformer = tiny_transformer()
  assert transformer._repeated_blocks == ["Magi2TransformerLayer"]
  assert isinstance(transformer.block.layers, torch.nn.ModuleList)
  assert len(transformer.block.layers) == NUM_LAYERS
  assert all(isinstance(layer, Magi2TransformerLayer) for layer in transformer.block.layers)


def test_cached_run_is_bit_exact_when_no_step_is_cached():
  """With caching disabled the block wrapper must be numerically transparent."""

  from cache_dit.caching.block_adapters import magi2_preview_adapter

  reference = tiny_transformer(seed=0)
  transformer = copy.deepcopy(reference)
  model_args, _ = step_inputs()

  pipe = Magi2PreviewTestPipeline(transformer)
  adapter = magi2_preview_adapter(pipe)
  cache_dit.enable_cache(
    adapter,
    cache_config=DBCacheConfig(
      num_inference_steps=NUM_STEPS,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      max_cached_steps=0,  # caching disabled: the run must stay bit-exact
      residual_diff_threshold=0.0,
    ),
  )

  outputs = pipe(model_args)
  expected = Magi2PreviewTestPipeline(reference)(model_args)
  for step, (actual, reference_output) in enumerate(zip(outputs, expected)):
    torch.testing.assert_close(actual,
                               reference_output,
                               atol=0,
                               rtol=0,
                               msg=f"diverged at step {step}")


def test_cache_is_applied_and_skips_steps():
  """Enabling the cache must rewrite the stack and skip non-Fn layers on cached steps."""

  from cache_dit.caching.block_adapters import magi2_preview_adapter

  reference = tiny_transformer(seed=0)
  transformer = copy.deepcopy(reference)
  model_args, _ = step_inputs()

  pipe = Magi2PreviewTestPipeline(transformer)
  adapter = magi2_preview_adapter(pipe)
  cache_dit.enable_cache(
    adapter,
    cache_config=DBCacheConfig(
      num_inference_steps=NUM_STEPS,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      max_cached_steps=1,
      residual_diff_threshold=10.0,  # everything after the first step is a cache hit
    ),
  )

  # cache-dit patches `block.forward` with a version that swaps `layers` for the cached stack during
  # the call, so the module list itself keeps its real layers; `_is_cached` marks the patched module.
  assert getattr(transformer.block, "_is_cached", False) is True

  # Count real layer executions instead of comparing outputs for inequality: the fixture replays
  # identical inputs every step, so a cache hit reuses a residual computed from the same hidden
  # states and `fn_out + (ref - fn_out)` can round to a bit-identical output on some CPU kernels.
  cached_calls = [0] * len(transformer.block.layers)
  reference_calls = [0] * len(reference.block.layers)
  hooks = []
  for index, layer in enumerate(transformer.block.layers):
    hooks.append(
      layer.register_forward_pre_hook(
        lambda module, args, i=index: cached_calls.__setitem__(i, cached_calls[i] + 1)))
  for index, layer in enumerate(reference.block.layers):
    hooks.append(
      layer.register_forward_pre_hook(
        lambda module, args, i=index: reference_calls.__setitem__(i, reference_calls[i] + 1)))

  outputs = pipe(model_args)
  expected = Magi2PreviewTestPipeline(reference)(model_args)
  for hook in hooks:
    hook.remove()

  assert torch.equal(outputs[0], expected[0]), "the first step must run the real stack"
  assert reference_calls == [NUM_STEPS] * NUM_LAYERS, reference_calls
  assert cached_calls[0] == NUM_STEPS, f"Fn block must run every step, got {cached_calls}"
  # `max_cached_steps=1` allows exactly one cached step; every remaining step must run all Mn layers.
  assert cached_calls[1:] == [NUM_STEPS - 1] * (NUM_LAYERS - 1), cached_calls


def test_magi2_cli_cache_preset_bounds_consecutive_skips():
  """MAGI-2 CLI preset guards short schedules, bounds skips, and honors explicit overrides."""
  import argparse
  from cache_dit.cli.cache import _resolve_cli_cache_params
  from cache_dit.cli.models.magi2 import _magi2_cache_config
  from cache_dit.cli.optimize import _build_dbcache_config

  def _make_args(cache_params):
    ns = argparse.Namespace(cache_params=cache_params, num_inference_steps=None)
    _resolve_cli_cache_params(ns)
    return ns

  # Cache disabled -> None.
  assert _magi2_cache_config(_make_args(None), 100) is None
  # Short smoke schedules (including CLI 4-step default and <= 8) stay on generic CLI config.
  assert _magi2_cache_config(_make_args({"type": "DBCache"}), 4) is None
  assert _magi2_cache_config(_make_args({"type": "DBCache"}), 8) is None

  # 100-step default preset: W=20, MC=3, RDT=0.24.
  args_default = _make_args({"type": "DBCache"})
  cfg = _magi2_cache_config(args_default, 100)
  assert cfg is not None
  assert cfg.Fn_compute_blocks == 1
  assert cfg.Bn_compute_blocks == 0
  assert cfg.max_warmup_steps == 20
  assert cfg.max_continuous_cached_steps == 3
  assert cfg.max_cached_steps == -1
  assert cfg.residual_diff_threshold == pytest.approx(0.24)
  assert cfg.enable_separate_cfg is False

  # Explicit overrides (including values equal to the CLI default rdt=0.12) must win.
  args_ov = _make_args({"type": "DBCache", "ws": "30", "mcc": "2", "rdt": "0.12"})
  cfg_ov = _magi2_cache_config(args_ov, 100)
  assert cfg_ov.max_warmup_steps == 30
  assert cfg_ov.max_continuous_cached_steps == 2
  assert cfg_ov.residual_diff_threshold == pytest.approx(0.12)

  # Explicit scm / steps_mask must attach the exact requested mask through _build_dbcache_config.
  args_scm = _make_args({"type": "DBCache", "scm": "fast"})
  preset_scm = _magi2_cache_config(args_scm, 100)
  built_scm = _build_dbcache_config(args_scm, preset_scm, default_num_inference_steps=100)
  expected_fast = cache_dit.steps_mask(total_steps=100, mask_policy="fast")
  assert built_scm.steps_computation_mask == expected_fast
  assert built_scm.steps_computation_policy == "dynamic"

  # Policy-less steps_mask=true on an unsupported short schedule (e.g. 5 steps) must not raise.
  args_no_policy = _make_args({"type": "DBCache", "steps_mask": "true"})
  built_short = _build_dbcache_config(args_no_policy, None, default_num_inference_steps=5)
  assert built_short.steps_computation_mask is None


def test_comm_group_deepcopy_enable_cache_and_refresh_context():
  """Non-deepcopyable ProcessGroup handles must survive deepcopy, enable_cache, and refresh."""

  class _NonCopyableGroup:

    def __deepcopy__(self, _memo):
      raise TypeError("ProcessGroup cannot be deepcopied")

  grp1 = _NonCopyableGroup()
  grp2 = _NonCopyableGroup()
  mask = [1, 0, 1]
  cfg = DBCacheConfig(
    num_inference_steps=NUM_STEPS,
    Fn_compute_blocks=1,
    steps_computation_mask=mask,
    comm_group=grp1,
  )
  # as_dict() excludes comm_group without mutating self.
  d = cfg.as_dict()
  assert "comm_group" not in d
  assert cfg.comm_group is grp1

  # copy.deepcopy preserves comm_group by identity while deep-copying mutable fields.
  copied = copy.deepcopy(cfg)
  assert copied.comm_group is grp1
  assert copied.steps_computation_mask is not cfg.steps_computation_mask

  # Full enable_cache + refresh_context path on persistent MAGI-2 transformer (both v1 and v2).
  model_args, _ = step_inputs()
  for mode in ("v1", "v2"):
    transformer = tiny_transformer(seed=0)
    pipe = Magi2PreviewTestPipeline(transformer)
    adapter = cache_dit.BlockAdapter(
      transformer=transformer.block,
      blocks=transformer.block.layers,
      forward_pattern=ForwardPattern.Pattern_3,
      has_separate_cfg=False,
    )
    cache_dit.enable_cache(
      adapter,
      cache_config=DBCacheConfig(
        num_inference_steps=NUM_STEPS,
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        mode=mode,
        comm_group=grp1,
      ),
    )
    mgr = transformer.block._context_manager
    pipe(model_args)
    ctx_name = next(iter(mgr._cached_context_manager))
    with mgr.enter_context(ctx_name):
      assert mgr.get_comm_group() is grp1

    # Explicit refresh_context updates comm_group.
    cache_dit.refresh_context(
      transformer.block,
      cache_config=DBCacheConfig().reset(comm_group=grp2),
    )
    pipe(model_args)
    with mgr.enter_context(ctx_name):
      assert mgr.get_comm_group() is grp2

    # Refresh with comm_group=None retains the active comm_group while updating other fields.
    cache_dit.refresh_context(
      transformer.block,
      cache_config=DBCacheConfig().reset(residual_diff_threshold=0.2),
    )
    pipe(model_args)
    with mgr.enter_context(ctx_name):
      assert mgr.get_comm_group() is grp2
      assert mgr.get_residual_diff_threshold() == pytest.approx(0.2)

    # Shorthand dict refresh_context(comm_group=...) via load_configs also preserves identity.
    cache_dit.refresh_context(transformer.block, comm_group=grp1)
    pipe(model_args)
    with mgr.enter_context(ctx_name):
      assert mgr.get_comm_group() is grp1

    # At the request boundary set_context refreshes the context and preserves comm_group identity
    # through cache_config deepcopy (extra kwargs would be forwarded to CachedContext).
    prev_ctx = mgr.get_context(ctx_name)
    mgr.set_context(ctx_name)
    assert mgr.get_context(ctx_name) is not prev_ctx
    assert mgr.get_context(ctx_name).cache_config.comm_group is grp1

  # ParamsModifier channel with a non-deepcopyable comm_group.
  transformer_pm = tiny_transformer(seed=0)
  pipe_pm = Magi2PreviewTestPipeline(transformer_pm)
  pm = cache_dit.ParamsModifier(cache_config=DBCacheConfig().reset(comm_group=grp2))
  adapter_pm = cache_dit.BlockAdapter(
    transformer=transformer_pm.block,
    blocks=transformer_pm.block.layers,
    forward_pattern=ForwardPattern.Pattern_3,
    has_separate_cfg=False,
    params_modifiers=pm,
  )
  cache_dit.enable_cache(
    adapter_pm,
    cache_config=DBCacheConfig(
      num_inference_steps=NUM_STEPS,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      comm_group=grp1,
    ),
  )
  pipe_pm(model_args)
  mgr_pm = transformer_pm.block._context_manager
  ctx_pm = next(iter(mgr_pm._cached_context_manager))
  with mgr_pm.enter_context(ctx_pm):
    assert mgr_pm.get_comm_group() is grp2


def test_similarity_scopes_all_reduce_to_comm_group():
  """`similarity()` respects `comm_group`, default `WORLD`, and `world_size == 1`."""
  from unittest.mock import patch
  import torch.distributed as dist
  from cache_dit.caching.cache_contexts.cache_manager import CachedContextManager

  t1 = torch.ones(4, 8)
  t2 = torch.ones(4, 8) * 1.05

  # Case 1: explicit comm_group with world_size=4 -> passes group to both calls.
  mgr = CachedContextManager(name="comm_group_test")
  fake_group = object()
  cfg = DBCacheConfig(Fn_compute_blocks=1, residual_diff_threshold=0.24, comm_group=fake_group)
  mgr.set_context(mgr.new_context(name="ctx", cache_config=cfg))
  with (
      patch.object(dist, "get_world_size", return_value=4) as mock_ws,
      patch.object(dist, "all_reduce") as mock_ar,
  ):
    assert mgr.similarity(t1, t2, threshold=0.24, parallelized=True) is True
    mock_ws.assert_called_once_with(fake_group)
    mock_ar.assert_called_once()
    assert mock_ar.call_args.kwargs["group"] is fake_group
    assert mock_ar.call_args.kwargs["op"] == dist.ReduceOp.SUM

  # Case 2: comm_group=None -> default WORLD behavior preserved.
  mgr_world = CachedContextManager(name="world_group_test")
  cfg_world = DBCacheConfig(Fn_compute_blocks=1, residual_diff_threshold=0.24, comm_group=None)
  mgr_world.set_context(mgr_world.new_context(name="ctx", cache_config=cfg_world))
  with (
      patch.object(dist, "get_world_size", return_value=2) as mock_ws,
      patch.object(dist, "all_reduce") as mock_ar,
  ):
    assert mgr_world.similarity(t1, t2, threshold=0.24, parallelized=True) is True
    mock_ws.assert_called_once_with(None)
    mock_ar.assert_called_once()
    assert mock_ar.call_args.kwargs["group"] is None

  # Case 3: world_size=1 -> skips all_reduce completely.
  with (
      patch.object(dist, "get_world_size", return_value=1),
      patch.object(dist, "all_reduce") as mock_ar,
  ):
    assert mgr.similarity(t1, t2, threshold=0.24, parallelized=True) is True
    mock_ar.assert_not_called()
