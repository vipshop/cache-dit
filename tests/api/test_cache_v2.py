import logging
import re
import threading
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern
from cache_dit.caching.v2.contracts import V2Contract

PATTERNS = list(ForwardPattern.supported_patterns())


class _ToyBlock(torch.nn.Module):

  def __init__(self, pattern, index):
    super().__init__()
    self.pattern = pattern
    self.scale = 0.8 + index * 0.025
    self.offset = 0.01 * (index + 1)
    self.compute_calls = 0

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    self.compute_calls += 1
    hidden = hidden_states * self.scale + self.offset
    if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                        ForwardPattern.Pattern_2):
      hidden = hidden + encoder_hidden_states * 0.01
      encoder = encoder_hidden_states * self.scale
      if self.pattern == ForwardPattern.Pattern_0:
        return hidden, encoder
      if self.pattern == ForwardPattern.Pattern_1:
        return encoder, hidden
      return hidden
    if self.pattern == ForwardPattern.Pattern_3:
      return hidden
    encoder = hidden * 0.5
    if self.pattern == ForwardPattern.Pattern_4:
      return hidden, encoder
    return encoder, hidden


class _ToyTransformer(torch.nn.Module):

  def __init__(self, pattern, num_blocks=4):
    super().__init__()
    self.pattern = pattern
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(pattern, index) for index in range(num_blocks)])

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                          ForwardPattern.Pattern_2):
        output = block(hidden_states=hidden, encoder_hidden_states=encoder)
      else:
        output = block(hidden_states=hidden)
      if isinstance(output, torch.Tensor):
        hidden = output
      elif self.pattern.Return_H_First:
        hidden, encoder = output
      else:
        encoder, hidden = output
    return hidden if encoder is None else hidden + encoder


class _SpyFunctor:

  def __init__(self):
    self.calls = 0

  def apply(self, transformer, *args, **kwargs):
    self.calls += 1
    transformer._is_patched = True


def _adapter(transformer, pattern, functor=None, **kwargs):
  return BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=pattern,
    patch_functor=functor,
    **kwargs,
  )


def _config(mode, bn=0, max_cached_steps=-1):
  return DBCacheConfig(
    mode=mode,
    Fn_compute_blocks=1,
    Bn_compute_blocks=bn,
    max_warmup_steps=1,
    max_cached_steps=max_cached_steps,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )


def _inputs(pattern, scale=1.0):
  hidden = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32).reshape(1, 6, 4) * scale
  encoder = torch.linspace(0.5, 1.5, 24, dtype=torch.float32).reshape(1, 6, 4) * scale
  if pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1, ForwardPattern.Pattern_2):
    return {"hidden_states": hidden, "encoder_hidden_states": encoder}
  return {"hidden_states": hidden}


def _coordinator(transformer):
  return transformer._cache_dit_v2_installer.coordinators[0]


def _cached_steps(transformer):
  context = transformer._context_manager.get_context(transformer._context_names[0])
  return list(context.get_cached_steps())


_COMPILE_FACTOR = 10.0


def _compile_probe_output(pattern, hidden_states, encoder_hidden_states, factor):
  hidden = (hidden_states * 0.9 + 0.01) * factor
  if pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1, ForwardPattern.Pattern_2):
    hidden = hidden + encoder_hidden_states * 0.01
    encoder = (encoder_hidden_states * 0.8 + 0.02) * factor
    if pattern == ForwardPattern.Pattern_0:
      return hidden, encoder
    if pattern == ForwardPattern.Pattern_1:
      return encoder, hidden
    return hidden
  if pattern == ForwardPattern.Pattern_3:
    return hidden
  encoder = hidden * 0.5
  if pattern == ForwardPattern.Pattern_4:
    return hidden, encoder
  return encoder, hidden


class _CompileProbeBlock(torch.nn.Module):
  """Block whose output encodes whether forward ran inside a Dynamo-traced compiled graph."""

  def __init__(self, pattern):
    super().__init__()
    self.pattern = pattern

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    factor = _COMPILE_FACTOR if torch.compiler.is_compiling() else 1.0
    return _compile_probe_output(self.pattern, hidden_states, encoder_hidden_states, factor)


class _CompileProbeListBlock(_CompileProbeBlock):
  """Tuple-output probe block that returns its output template as a list."""

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    output = super().forward(hidden_states, encoder_hidden_states, **kwargs)
    return list(output) if isinstance(output, tuple) else output


class _CompiledReferenceBlock(torch.nn.Module):
  """Same block math as if every block forward ran compiled, executed eagerly."""

  def __init__(self, pattern):
    super().__init__()
    self.pattern = pattern

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    return _compile_probe_output(self.pattern, hidden_states, encoder_hidden_states,
                                 _COMPILE_FACTOR)


class _CompileProbeTransformer(torch.nn.Module):

  def __init__(self, pattern, num_blocks=4, block_cls=_CompileProbeBlock):
    super().__init__()
    self.pattern = pattern
    self.transformer_blocks = torch.nn.ModuleList([block_cls(pattern) for _ in range(num_blocks)])

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                          ForwardPattern.Pattern_2):
        output = block(hidden_states=hidden, encoder_hidden_states=encoder)
      else:
        output = block(hidden_states=hidden)
      if isinstance(output, torch.Tensor):
        hidden = output
      elif self.pattern.Return_H_First:
        hidden, encoder = output
      else:
        encoder, hidden = output
    return hidden if encoder is None else hidden + encoder


def _compile_probe_blocks(transformer):
  for block in transformer.transformer_blocks:
    block.compile(backend="eager", fullgraph=False)


def _compile_probe_config(max_continuous_cached_steps=-1, max_cached_steps=-1):
  return DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=1,
    max_cached_steps=max_cached_steps,
    max_continuous_cached_steps=max_continuous_cached_steps,
    residual_diff_threshold=1e9,
  )


@pytest.fixture
def _clean_dynamo():
  torch._dynamo.reset()
  try:
    yield
  finally:
    torch._dynamo.reset()


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("bn", [0, 1, 2])
@pytest.mark.parametrize("inference", [False, True])
def test_v2_matches_v1_and_counts_real_block_compute(pattern, bn, inference):
  v1 = _ToyTransformer(pattern)
  v2 = _ToyTransformer(pattern)
  v1_adapter = _adapter(v1, pattern)
  v2_adapter = _adapter(v2, pattern)
  cache_dit.enable_cache(v1_adapter, cache_config=_config("v1", bn))
  cache_dit.enable_cache(v2_adapter, cache_config=_config("v2", bn))

  with torch.inference_mode(inference):
    for _ in range(3):
      expected = v1(**_inputs(pattern))
      actual = v2(**_inputs(pattern))
      assert torch.equal(actual, expected)

  coordinator = _coordinator(v2)
  assert _cached_steps(v2) == [1, 2]
  assert coordinator.total_dispatch_calls == 12
  assert coordinator.total_compute_calls == 4 + 2 * (1 + bn)
  assert coordinator.total_decision_calls == 3
  assert coordinator.total_apply_cache_calls == 2
  assert sum(block.compute_calls
             for block in v2.transformer_blocks) == coordinator.total_compute_calls
  assert v2.transformer_blocks is v2_adapter.blocks[0][0]
  assert not hasattr(v2, "_original_forward")

  cache_dit.disable_cache(v1_adapter)
  cache_dit.disable_cache(v2_adapter)


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("inference", [False, True])
def test_v2_zero_cached_steps_is_bit_exact_with_uncached(pattern, inference):
  cached = _ToyTransformer(pattern)
  uncached = _ToyTransformer(pattern)
  adapter = _adapter(cached, pattern)
  cache_dit.enable_cache(adapter, cache_config=_config("block", bn=1, max_cached_steps=0))

  with torch.inference_mode(inference):
    for _ in range(3):
      assert torch.equal(cached(**_inputs(pattern)), uncached(**_inputs(pattern)))

  coordinator = _coordinator(cached)
  assert _cached_steps(cached) == []
  assert coordinator.total_compute_calls == 12
  assert coordinator.total_apply_cache_calls == 0
  cache_dit.disable_cache(adapter)


def test_v2_pending_release_and_reenable_restore_ownership():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  original_transformer_forward = transformer.forward
  original_blocks = transformer.transformer_blocks
  original_block_forwards = [block.forward for block in original_blocks]

  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  assert transformer.forward == original_transformer_forward
  assert transformer.transformer_blocks is original_blocks
  assert not hasattr(transformer, "_cache_dit_v2_installed")

  cache_dit.disable_cache(adapter)
  assert not hasattr(transformer, "_cache_dit_v2_installer")
  assert [block.forward for block in original_blocks] == original_block_forwards

  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  assert transformer._cache_dit_v2_installed
  assert [block.compute_calls for block in original_blocks] == [1, 1, 1, 1]
  transformer(**_inputs(ForwardPattern.Pattern_3))
  assert [block.compute_calls for block in original_blocks] == [2, 1, 1, 1]

  cache_dit.disable_cache(adapter)
  assert [block.forward for block in original_blocks] == original_block_forwards
  assert transformer.forward == original_transformer_forward
  transformer(**_inputs(ForwardPattern.Pattern_3))
  assert [block.compute_calls for block in original_blocks] == [3, 2, 2, 2]


def test_v2_never_applies_functor_while_v1_applies_during_enable():
  v2 = _ToyTransformer(ForwardPattern.Pattern_3)
  v2_functor = _SpyFunctor()
  v2_adapter = _adapter(v2, ForwardPattern.Pattern_3, v2_functor)
  assert v2_functor.calls == 0
  cache_dit.enable_cache(v2_adapter, cache_config=_config("v2"))
  v2(**_inputs(ForwardPattern.Pattern_3))
  assert v2_functor.calls == 0
  assert not hasattr(v2, "_is_patched")
  cache_dit.disable_cache(v2_adapter)

  v1 = _ToyTransformer(ForwardPattern.Pattern_3)
  v1_functor = _SpyFunctor()
  v1_adapter = _adapter(v1, ForwardPattern.Pattern_3, v1_functor)
  assert v1_functor.calls == 0
  cache_dit.enable_cache(v1_adapter, cache_config=_config("v1"))
  assert v1_functor.calls == 1
  cache_dit.disable_cache(v1_adapter)


def test_generate_optimization_forwards_v2_mode_to_the_real_installer():
  from cache_dit.cli import optimize
  from cache_dit.cli import utils as cli_utils

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(
    parser.parse_args(["--cache-config", "DBCache,rdt=1e9,ws=1,Fn=1,Bn=1,mode=v2"]))
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  functor = _SpyFunctor()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, functor)
  adapter.pipe.to = lambda *args, **kwargs: adapter.pipe

  optimize.maybe_apply_optimization(args, adapter)

  assert adapter.pipe._context_kwargs["cache_config"].mode == "v2"
  assert transformer._cache_dit_cache_mode == "v2"
  assert functor.calls == 0
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  assert _cached_steps(transformer) == [1]
  assert _coordinator(transformer).total_compute_calls == 6
  cache_dit.disable_cache(adapter)


def test_flux3_preset_respects_explicit_cache_controls():
  from cache_dit.cli import utils as cli_utils
  from cache_dit.cli.models.flux3 import _flux3_cache_config

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(
    parser.parse_args([
      "--cache-config",
      "DBCache,Fn=2,Bn=1,rdt=1e9,ws=1,wi=2,mc=0,mcc=1,mode=v2",
    ]))
  config = _flux3_cache_config(args)

  assert config.Fn_compute_blocks == 2
  assert config.Bn_compute_blocks == 1
  assert config.residual_diff_threshold == 1e9
  assert config.max_warmup_steps == 1
  assert config.warmup_interval == 2
  assert config.max_cached_steps == 0
  assert config.max_continuous_cached_steps == 1


class _DualStackTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_0, index) for index in range(4)])
    self.single_transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_3, index) for index in range(3)])

  def forward(self, hidden_states, encoder_hidden_states, **kwargs):
    hidden = hidden_states
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      hidden, encoder = block(hidden_states=hidden, encoder_hidden_states=encoder)
    for block in self.single_transformer_blocks:
      hidden = block(hidden_states=hidden)
    return hidden + encoder


class _PerIndexTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_3, index) for index in range(4)])

  def forward(self, hidden_states, **kwargs):
    for index, block in enumerate(self.transformer_blocks):
      hidden_states = block(hidden_states=hidden_states, layer_index=index)
    return hidden_states


def test_v2_dual_stacks_keep_independent_contexts_and_counts():
  transformer = _DualStackTransformer()
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=[transformer.transformer_blocks, transformer.single_transformer_blocks],
    blocks_name=["transformer_blocks", "single_transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_3],
  )
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  inputs = _inputs(ForwardPattern.Pattern_0)
  transformer(**inputs)
  transformer(**inputs)

  first, second = transformer._cache_dit_v2_installer.coordinators
  assert first.stats() == {
    "dispatch_blocks": 8,
    "compute_blocks": 5,
    "decisions": 2,
    "cached_steps": 1,
    "forced_compute_passes": 0,
  }
  assert second.stats() == {
    "dispatch_blocks": 6,
    "compute_blocks": 4,
    "decisions": 2,
    "cached_steps": 1,
    "forced_compute_passes": 0,
  }
  contexts = transformer._context_manager._cached_context_manager
  assert [contexts[name].get_cached_steps() for name in transformer._context_names] == [[1], [1]]
  cache_dit.disable_cache(adapter)


def test_v2_separate_cfg_uses_both_cache_sequences():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  config = _config("v2")
  config.enable_separate_cfg = True
  cache_dit.enable_cache(adapter, cache_config=config)
  inputs = _inputs(ForwardPattern.Pattern_3)
  for scale in (1.0, 2.0, 1.0, 2.0):
    transformer(hidden_states=inputs["hidden_states"] * scale)

  context = transformer._context_manager.get_context(transformer._context_names[0])
  assert context.get_cached_steps() == [1]
  assert context.get_cfg_cached_steps() == [1]
  assert _coordinator(transformer).total_compute_calls == 10
  assert _coordinator(transformer).total_apply_cache_calls == 2
  cache_dit.disable_cache(adapter)


def test_v2_separate_cfg_branch_label_matches_the_pass():
  """`cursor.cfg_branch` must name the branch this pass actually runs in."""
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  config = _config("v2")
  config.enable_separate_cfg = True
  cache_dit.enable_cache(adapter, cache_config=config)
  coordinator = _coordinator(transformer)
  branches = []
  inputs = _inputs(ForwardPattern.Pattern_3)
  for scale in (1.0, 2.0, 1.0, 2.0):
    transformer(hidden_states=inputs["hidden_states"] * scale)
    branches.append(coordinator.cursor.cfg_branch)
  assert branches == [False, True, False, True]
  assert set(coordinator._skip_signatures) == {False, True}
  cache_dit.disable_cache(adapter)


def test_v2_static_steps_mask_reuses_the_existing_policy():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  config = _config("v2")
  config.steps_computation_mask = [1, 0, 0, 1]
  config.steps_computation_policy = "static"
  cache_dit.enable_cache(adapter, cache_config=config)
  for _ in range(4):
    transformer(**_inputs(ForwardPattern.Pattern_3))

  assert _cached_steps(transformer) == [1, 2]
  assert _coordinator(transformer).total_compute_calls == 10
  cache_dit.disable_cache(adapter)


def test_v2_refresh_reads_new_fn_bn_and_still_rejects_mode_changes():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  transformer(**_inputs(ForwardPattern.Pattern_3))

  cache_dit.refresh_context(
    transformer,
    cache_config=DBCacheConfig().reset(Fn_compute_blocks=2, Bn_compute_blocks=1),
  )
  with pytest.raises(ValueError, match="Cannot change cache mode"):
    cache_dit.refresh_context(transformer, cache_config=DBCacheConfig().reset(mode="v1"))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))

  coordinator = _coordinator(transformer)
  assert (coordinator.fn, coordinator.bn) == (2, 1)
  assert coordinator.total_compute_calls == 11
  assert coordinator.total_apply_cache_calls == 1
  cache_dit.disable_cache(adapter)


def test_v2_controlnet_inputs_fail_before_block_compute():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))

  with pytest.raises(RuntimeError, match="controlnet_block_samples"):
    transformer(**_inputs(ForwardPattern.Pattern_3), controlnet_block_samples=[torch.ones(1)])

  assert sum(block.compute_calls for block in transformer.transformer_blocks) == 0
  cache_dit.disable_cache(adapter)


def test_v2_prefix_kv_extract_and_first_cached_pass_force_compute():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  inputs = _inputs(ForwardPattern.Pattern_3)
  kv_cache = torch.nn.Module()

  with pytest.raises(RuntimeError, match="requires a successful extract"):
    transformer(**inputs, kv_cache=kv_cache, kv_cache_mode="cached")
  transformer(**inputs, kv_cache_mode="extract")
  transformer(**inputs, kv_cache=kv_cache, kv_cache_mode="cached")
  transformer(**inputs, kv_cache=kv_cache, kv_cache_mode="cached")

  coordinator = _coordinator(transformer)
  assert coordinator.total_dispatch_calls == 12
  assert coordinator.total_compute_calls == 9
  assert coordinator.total_apply_cache_calls == 1
  assert coordinator.total_forced_compute_passes == 2
  with pytest.raises(RuntimeError, match="object changed without a new extract"):
    transformer(**inputs, kv_cache=torch.nn.Module(), kv_cache_mode="cached")
  with pytest.raises(RuntimeError, match="unknown kv_cache_mode"):
    transformer(**inputs, kv_cache_mode="bogus")
  cache_dit.disable_cache(adapter)


def test_auto_v2_keeps_per_index_arguments_without_a_functor():
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter

  transformer = _PerIndexTransformer()
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=_inputs(ForwardPattern.Pattern_3),
    cache_mode="v2",
  )
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))

  assert transformer._cache_dit_cache_mode == "v2"
  assert _cached_steps(transformer) == [1]
  assert _coordinator(transformer).total_compute_calls == 5
  assert not hasattr(transformer, "_is_patched")
  cache_dit.disable_cache(adapter)


def test_v2_calibrator_matches_v1_and_applies_once_per_hit():
  from cache_dit import TaylorSeerCalibratorConfig

  v1 = _ToyTransformer(ForwardPattern.Pattern_3)
  v2 = _ToyTransformer(ForwardPattern.Pattern_3)
  a1 = _adapter(v1, ForwardPattern.Pattern_3)
  a2 = _adapter(v2, ForwardPattern.Pattern_3)
  calibrator = TaylorSeerCalibratorConfig(enable_calibrator=True, taylorseer_order=1)
  cache_dit.enable_cache(a1, cache_config=_config("v1"), calibrator_config=calibrator)
  cache_dit.enable_cache(a2, cache_config=_config("v2"), calibrator_config=calibrator)

  for _ in range(3):
    assert torch.equal(v2(**_inputs(ForwardPattern.Pattern_3)),
                       v1(**_inputs(ForwardPattern.Pattern_3)))

  assert _cached_steps(v2) == [1, 2]
  assert _coordinator(v2).total_apply_cache_calls == 2
  assert _coordinator(v2).total_compute_calls == 6
  cache_dit.disable_cache(a1)
  cache_dit.disable_cache(a2)


def test_v2_uses_the_v1_cp_residual_split_contract(monkeypatch):
  from types import SimpleNamespace
  from cache_dit.caching.cache_blocks import cp_residual
  from cache_dit.caching.cache_blocks.pattern_base import CachedBlocks_Pattern_Base

  class _SplitHook:

    def __init__(self):
      self.metadata = {"hidden_states": SimpleNamespace(split_dim=1, split_output=False)}

    def _prepare_cp_input(self, hidden_states, cpm):
      return hidden_states[:, ::2]

  monkeypatch.setattr(cp_residual, "_CacheDiTContextParallelSplitHook", _SplitHook)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  transformer.transformer_blocks[0]._cache_dit_hook = SimpleNamespace(hooks={"cp": _SplitHook()})
  original = _inputs(ForwardPattern.Pattern_3)["hidden_states"]
  current = original[:, ::2] + 0.25

  expected = CachedBlocks_Pattern_Base._get_Fn_residual(
    SimpleNamespace(transformer_blocks=transformer.transformer_blocks), original, current)
  actual = _coordinator(transformer)._fn_residual(original, current)

  assert torch.equal(actual, expected)
  torch.testing.assert_close(actual, torch.full_like(current, 0.25))
  cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("option", ["full_graph=true", "cuda_graph=true"])
@pytest.mark.parametrize("cache_options", ["DBCache,mode=v2", "auto=true"],
                         ids=["explicit-v2", "auto-default-v2"])
def test_v2_rejects_full_graph_and_cuda_graph_before_install(option, cache_options):
  from cache_dit.cli import optimize
  from cache_dit.cli import utils as cli_utils

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(
    parser.parse_args([
      "--cache-config",
      cache_options,
      "--compile-config",
      f"transformer,{option}",
    ]))
  with pytest.raises(ValueError, match="does not support CUDA Graph or"):
    optimize.maybe_apply_optimization(args, None)


def test_v2_lazy_install_failure_rolls_back_and_can_be_retried():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  original_transformer_forward = transformer.forward
  original_block_forwards = [block.forward for block in transformer.transformer_blocks]
  transformer.transformer_blocks[1].forward = None
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))

  with pytest.raises((TypeError, ValueError)):
    transformer(**_inputs(ForwardPattern.Pattern_3))

  assert transformer.forward == original_transformer_forward
  assert not hasattr(transformer, "_cache_dit_v2_installer")
  assert not hasattr(transformer, "_is_cached")
  assert not hasattr(transformer, "_context_manager")
  assert transformer.transformer_blocks[0].forward == original_block_forwards[0]

  transformer.transformer_blocks[1].forward = original_block_forwards[1]
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  assert _cached_steps(transformer) == [1]
  cache_dit.disable_cache(adapter)


def test_qwen21_preset_respects_explicit_cache_controls():
  from cache_dit.cli import utils as cli_utils
  from cache_dit.cli.models.qwen_image_21 import _qwen_image_21_cache_config

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(
    parser.parse_args([
      "--cache-config",
      "DBCache,Fn=2,Bn=1,rdt=1e9,ws=1,wi=2,mc=0,mcc=1,mode=v2",
    ]))
  config = _qwen_image_21_cache_config(args, 8, separate_cfg=False, distilled=True)

  assert config.Fn_compute_blocks == 2
  assert config.Bn_compute_blocks == 1
  assert config.residual_diff_threshold == 1e9
  assert config.max_warmup_steps == 1
  assert config.warmup_interval == 2
  assert config.max_cached_steps == 0
  assert config.max_continuous_cached_steps == 1


def test_ray_worker_cache_stats_reports_cumulative_totals_and_per_request_indices():
  """The worker serializes `BlockCoordinator.stats()` under `<name>_total`.

  Those counters accumulate over the actor's lifetime, while `cached_step_indices` is the step
  list of the request the context currently holds: two pipeline calls of two steps each cache
  step 1 twice, so the totals read 2 and the index list stays `[1]`.
  """

  from types import SimpleNamespace
  from diffusers import DiffusionPipeline
  from cache_dit.ray.worker import DiTPipelineWorker

  class _Pipeline(DiffusionPipeline):

    def __init__(self):
      self.transformer = _ToyTransformer(ForwardPattern.Pattern_3)

    def __call__(self, hidden_states, steps=2, **kwargs):
      for _ in range(steps):
        output = self.transformer(hidden_states=hidden_states)
      return output

  pipe = _Pipeline()
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
  )
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))

  for expected_dispatch, expected_cached in ((8, 1), (16, 2)):
    pipe(**_inputs(ForwardPattern.Pattern_3))
    stats = DiTPipelineWorker.cache_stats(SimpleNamespace(pipe=pipe))
    context = stats["v2_contexts"][0]
    # The per-request list restarts with every pipeline call ...
    assert context["cached_step_indices"] == [1]
    assert context["cfg_cached_step_indices"] == []
    # ... while the renamed counters keep accumulating over the actor's passes.
    assert context["dispatch_blocks_total"] == expected_dispatch
    assert context["cached_steps_total"] == expected_cached

  assert context["compute_blocks_total"] == 10
  assert context["decisions_total"] == 4
  assert context["forced_compute_passes_total"] == 0
  assert "cached_steps" not in context
  assert (context["transformer"], context["blocks_name"]) == ("_ToyTransformer",
                                                              "transformer_blocks")
  assert context["context"] == pipe.transformer._context_names[0]
  cache_dit.disable_cache(adapter)


def test_v2_real_residual_diff_path_matches_v1():
  v1_config = _config("v1")
  v1_config.residual_diff_threshold = 0.05
  v1 = _ToyTransformer(ForwardPattern.Pattern_3)
  a1 = _adapter(v1, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(a1, cache_config=v1_config)
  v2 = _ToyTransformer(ForwardPattern.Pattern_3)
  v2_config = _config("v2")
  v2_config.residual_diff_threshold = 0.05
  a2 = _adapter(v2, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(a2, cache_config=v2_config)

  for _ in range(3):
    assert torch.equal(v2(**_inputs(ForwardPattern.Pattern_3)),
                       v1(**_inputs(ForwardPattern.Pattern_3)))

  c1 = v1._context_manager.get_context(v1._context_names[0])
  c2 = v2._context_manager.get_context(v2._context_names[0])
  assert c1.get_cached_steps() == c2.get_cached_steps() == [1, 2]
  assert c1.get_residual_diffs() == c2.get_residual_diffs()
  assert set(c2.get_residual_diffs()) == {"1", "2"}
  assert all(value >= 0 for value in c2.get_residual_diffs().values())
  cache_dit.disable_cache(a1)
  cache_dit.disable_cache(a2)


def test_v2_num_inference_steps_refresh_happens_only_at_pass_boundary():
  config = _config("v2")
  config.num_inference_steps = 2
  config.max_warmup_steps = 0
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=config)

  context_name = transformer._context_names[0]
  manager = transformer._context_manager
  pass_contexts = []
  for _ in range(5):
    transformer(**_inputs(ForwardPattern.Pattern_3))
    pass_contexts.append(manager.get_context(context_name))

  # Requests of `num_inference_steps=2`: passes 0-1 run on c1, 2-3 on c2 (refreshed before pass 2),
  # pass 4 on c3 (refreshed before pass 4, i.e. before the next request rather than one step late).
  assert [pass_contexts[0]] * 2 == pass_contexts[:2]
  assert pass_contexts[2] is pass_contexts[3] and pass_contexts[2] is not pass_contexts[0]
  assert pass_contexts[4] is manager.get_context(context_name)
  assert pass_contexts[4] is not pass_contexts[2]
  assert pass_contexts[2].get_cached_steps() == [1]
  assert pass_contexts[4].get_cached_steps() == []
  assert transformer._cached_steps == [1]
  assert _coordinator(transformer).total_apply_cache_calls == 2
  stats = cache_dit.summary(transformer, logging=False)
  assert any(item.accumulated_cached_steps > 0 for item in stats)
  cache_dit.disable_cache(adapter)


def test_v2_force_refresh_matches_v1():
  v1_config = _config("v1")
  v1_config.max_warmup_steps = 0
  v1_config.force_refresh_step_hint = 2
  v1 = _ToyTransformer(ForwardPattern.Pattern_3)
  a1 = _adapter(v1, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(a1, cache_config=v1_config)
  v2_config = _config("v2")
  v2_config.max_warmup_steps = 0
  v2_config.force_refresh_step_hint = 2
  v2 = _ToyTransformer(ForwardPattern.Pattern_3)
  a2 = _adapter(v2, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(a2, cache_config=v2_config)

  for _ in range(5):
    assert torch.equal(v2(**_inputs(ForwardPattern.Pattern_3)),
                       v1(**_inputs(ForwardPattern.Pattern_3)))

  c1 = v1._context_manager.get_context(v1._context_names[0])
  c2 = v2._context_manager.get_context(v2._context_names[0])
  assert c1.get_cached_steps() == c2.get_cached_steps()
  cache_dit.disable_cache(a1)
  cache_dit.disable_cache(a2)


def test_v2_rejects_fn_plus_bn_covering_the_whole_stack():
  v1 = _ToyTransformer(ForwardPattern.Pattern_3)
  v2 = _ToyTransformer(ForwardPattern.Pattern_3)
  a1 = _adapter(v1, ForwardPattern.Pattern_3)
  a2 = _adapter(v2, ForwardPattern.Pattern_3)
  c1 = _config("v1")
  c2 = _config("v2")
  c1.Fn_compute_blocks = c2.Fn_compute_blocks = 2
  c1.Bn_compute_blocks = c2.Bn_compute_blocks = 2
  cache_dit.enable_cache(a1, cache_config=c1)
  with pytest.raises(ValueError, match="at least one block can be skipped"):
    cache_dit.enable_cache(a2, cache_config=c2)

  for _ in range(2):
    v1(**_inputs(ForwardPattern.Pattern_3))

  assert not hasattr(v2, "_cache_dit_v2_installer")
  cache_dit.disable_cache(a1)
  cache_dit.disable_cache(a2)


def test_v2_full_module_compile_uses_the_same_scheduler():
  eager = _ToyTransformer(ForwardPattern.Pattern_3)
  compiled = _ToyTransformer(ForwardPattern.Pattern_3)
  eager_adapter = _adapter(eager, ForwardPattern.Pattern_3)
  compiled_adapter = _adapter(compiled, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(eager_adapter, cache_config=_config("v2"))
  cache_dit.enable_cache(compiled_adapter, cache_config=_config("v2"))
  compiled_call = torch.compile(compiled, backend="eager", fullgraph=False)

  for _ in range(3):
    expected = eager(**_inputs(ForwardPattern.Pattern_3))
    actual = compiled_call(**_inputs(ForwardPattern.Pattern_3))
    assert torch.equal(actual, expected)

  assert _coordinator(compiled).total_apply_cache_calls == 2
  cache_dit.disable_cache(eager_adapter)
  cache_dit.disable_cache(compiled_adapter)


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("compile_kind", ["regional", "whole"])
def test_v2_compile_traces_block_bodies(pattern, compile_kind, _clean_dynamo):
  reference = _CompileProbeTransformer(pattern, block_cls=_CompiledReferenceBlock)
  compiled = _CompileProbeTransformer(pattern)
  eager = _CompileProbeTransformer(pattern)
  reference_adapter = _adapter(reference, pattern)
  compiled_adapter = _adapter(compiled, pattern)
  eager_adapter = _adapter(eager, pattern)
  cache_dit.enable_cache(reference_adapter, cache_config=_compile_probe_config())
  cache_dit.enable_cache(compiled_adapter, cache_config=_compile_probe_config())
  cache_dit.enable_cache(eager_adapter, cache_config=_compile_probe_config())
  if compile_kind == "regional":
    _compile_probe_blocks(compiled)
    compiled_call = compiled
  else:
    compiled_call = torch.compile(compiled, backend="eager", fullgraph=False)
  try:
    for step in range(2):
      scale = 1.0 + 0.1 * step
      expected = reference(**_inputs(pattern, scale))
      actual = compiled_call(**_inputs(pattern, scale))
      eager_output = eager(**_inputs(pattern, scale))
      assert torch.equal(actual, expected)
      if step == 0:
        assert not torch.equal(expected, eager_output)
    # Counters are identical for eager and traced block bodies; the is_compiling probe is the
    # regression guard, while these counters also assert hit/skip bookkeeping stays intact.
    coordinator = _coordinator(compiled)
    assert coordinator.total_dispatch_calls == 8
    assert coordinator.total_compute_calls == 6
    assert coordinator.total_apply_cache_calls == 1
  finally:
    cache_dit.disable_cache(reference_adapter)
    cache_dit.disable_cache(compiled_adapter)
    cache_dit.disable_cache(eager_adapter)


def test_v2_compile_handles_list_block_outputs(_clean_dynamo):
  pattern = ForwardPattern.Pattern_1
  reference = _CompileProbeTransformer(pattern, block_cls=_CompiledReferenceBlock)
  compiled = _CompileProbeTransformer(pattern, block_cls=_CompileProbeListBlock)
  reference_adapter = _adapter(reference, pattern)
  compiled_adapter = _adapter(compiled, pattern)
  cache_dit.enable_cache(reference_adapter, cache_config=_compile_probe_config())
  cache_dit.enable_cache(compiled_adapter, cache_config=_compile_probe_config())
  _compile_probe_blocks(compiled)
  try:
    for step in range(2):
      scale = 1.0 + 0.1 * step
      assert torch.equal(compiled(**_inputs(pattern, scale)), reference(**_inputs(pattern, scale)))
    coordinator = _coordinator(compiled)
    assert coordinator.total_compute_calls == 6
    assert coordinator.total_apply_cache_calls == 1
  finally:
    cache_dit.disable_cache(reference_adapter)
    cache_dit.disable_cache(compiled_adapter)


def test_v2_compile_after_install_keeps_block_bodies_compiled(_clean_dynamo):
  reference = _CompileProbeTransformer(ForwardPattern.Pattern_3, block_cls=_CompiledReferenceBlock)
  compiled = _CompileProbeTransformer(ForwardPattern.Pattern_3)
  reference_adapter = _adapter(reference, ForwardPattern.Pattern_3)
  compiled_adapter = _adapter(compiled, ForwardPattern.Pattern_3)
  config = _compile_probe_config(max_cached_steps=0)
  cache_dit.enable_cache(reference_adapter, cache_config=_compile_probe_config(max_cached_steps=0))
  cache_dit.enable_cache(compiled_adapter, cache_config=config)
  try:
    compiled(**_inputs(ForwardPattern.Pattern_3, 1.0))
    _compile_probe_blocks(compiled)
    scale = 1.2
    assert torch.equal(compiled(**_inputs(ForwardPattern.Pattern_3, scale)),
                       reference(**_inputs(ForwardPattern.Pattern_3, scale)))
    coordinator = _coordinator(compiled)
    assert coordinator.total_dispatch_calls == 8
    assert coordinator.total_compute_calls == 8
    assert coordinator.total_apply_cache_calls == 0
  finally:
    cache_dit.disable_cache(reference_adapter)
    cache_dit.disable_cache(compiled_adapter)


def test_v2_compile_does_not_recompile_across_blocks_and_hit_cycles(_clean_dynamo):
  num_blocks = 12
  reference = _CompileProbeTransformer(ForwardPattern.Pattern_3,
                                       num_blocks=num_blocks,
                                       block_cls=_CompiledReferenceBlock)
  compiled = _CompileProbeTransformer(ForwardPattern.Pattern_3, num_blocks=num_blocks)
  reference_adapter = _adapter(reference, ForwardPattern.Pattern_3)
  compiled_adapter = _adapter(compiled, ForwardPattern.Pattern_3)
  config = _compile_probe_config(max_continuous_cached_steps=1)
  cache_dit.enable_cache(reference_adapter,
                         cache_config=_compile_probe_config(max_continuous_cached_steps=1))
  cache_dit.enable_cache(compiled_adapter, cache_config=config)
  _compile_probe_blocks(compiled)
  try:
    with torch._dynamo.config.patch(recompile_limit=8):
      for step in range(6):
        scale = 1.0 + 0.1 * step
        assert torch.equal(compiled(**_inputs(ForwardPattern.Pattern_3, scale)),
                           reference(**_inputs(ForwardPattern.Pattern_3, scale)))
    coordinator = _coordinator(compiled)
    assert coordinator.total_apply_cache_calls >= 2
    assert coordinator.total_compute_calls < coordinator.total_dispatch_calls
  finally:
    cache_dit.disable_cache(reference_adapter)
    cache_dit.disable_cache(compiled_adapter)


@pytest.mark.parametrize("compile_kind", ["regional", "whole"])
def test_v2_compile_zero_cached_steps_is_bit_exact_with_uncached(compile_kind, _clean_dynamo):
  stock = _CompileProbeTransformer(ForwardPattern.Pattern_3, block_cls=_CompiledReferenceBlock)
  compiled = _CompileProbeTransformer(ForwardPattern.Pattern_3)
  compiled_adapter = _adapter(compiled, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(compiled_adapter, cache_config=_compile_probe_config(max_cached_steps=0))
  if compile_kind == "regional":
    _compile_probe_blocks(compiled)
    compiled_call = compiled
  else:
    compiled_call = torch.compile(compiled, backend="eager", fullgraph=False)
  try:
    for step in range(2):
      scale = 1.0 + 0.1 * step
      assert torch.equal(compiled_call(**_inputs(ForwardPattern.Pattern_3, scale)),
                         stock(**_inputs(ForwardPattern.Pattern_3, scale)))
    assert _cached_steps(compiled) == []
  finally:
    cache_dit.disable_cache(compiled_adapter)


def test_v2_rejects_zero_savings_fn_bn_at_enable():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=2)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  with pytest.raises(ValueError, match="at least one block can be skipped"):
    cache_dit.enable_cache(adapter, cache_config=_config("v2", bn=1))
  assert not hasattr(transformer, "_cache_dit_v2_installer")
  cache_dit.disable_cache(adapter)


def test_v2_old_forward_wrapper_is_owned_and_restored():
  from types import SimpleNamespace

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  block = transformer.transformer_blocks[1]
  original = block.forward
  block._old_forward = original
  block._hf_hook = SimpleNamespace(pre_forward=object())

  def hooked_forward(*args, **kwargs):
    return block._old_forward(*args, **kwargs)

  block.forward = hooked_forward
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))

  assert _cached_steps(transformer) == [1]
  assert _coordinator(transformer).total_compute_calls == 5
  cache_dit.disable_cache(adapter)
  assert block._old_forward == original


def test_model_presets_keep_original_continuous_cache_default():
  from cache_dit.cli import utils as cli_utils
  from cache_dit.cli.models.flux3 import _flux3_cache_config
  from cache_dit.cli.models.qwen_image_21 import _qwen_image_21_cache_config

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(parser.parse_args(["--cache-config", "DBCache"]))
  for config in (
      _flux3_cache_config(args),
      _qwen_image_21_cache_config(args, 8, separate_cfg=False, distilled=True),
  ):
    assert config.max_continuous_cached_steps == -1
    assert config.max_cached_steps == -1
    assert config.warmup_interval == 1


def test_enable_cache_mode_alone_creates_the_default_cache_config():
  """`mode='v2'` is the switch: it builds a DBCacheConfig even next to parallelism.

  Without a mode, a call that only carries another optimization config installs no cache at all.
  The toy stack carries `_is_parallelized` because it has no registered CP planner, and that flag
  makes `_apply_parallelism` take its "already parallelized" path instead of the planner lookup.
  """

  from cache_dit.distributed import ParallelismConfig

  parallelism_config = ParallelismConfig(ulysses_size=2)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=9)
  transformer._is_parallelized = True
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, mode="v2", parallelism_config=parallelism_config)

  cache_config = adapter.pipe._context_kwargs["cache_config"]
  assert isinstance(cache_config, DBCacheConfig)
  assert cache_config.mode == "v2"
  assert cache_config.strify().endswith("_V2")
  assert transformer._cache_dit_cache_mode == "v2"
  assert transformer._cache_dit_v2_installer.installed is False
  cache_dit.disable_cache(adapter)

  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=8)
  transformer._is_parallelized = True
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, parallelism_config=ParallelismConfig(ulysses_size=2))
  assert not hasattr(transformer, "_is_cached")
  assert not hasattr(transformer, "_cache_dit_v2_installer")
  assert not hasattr(transformer, "_context_kwargs")


def test_registered_functor_pipeline_v2_parallelism_never_applies_the_functor():
  from diffusers import DiffusionPipeline, DiTTransformer2DModel
  from cache_dit.distributed import ParallelismConfig

  class DiTV2ParallelPipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self, steps=2, **kwargs):
      output = None
      for _ in range(steps):
        output = self.transformer(**kwargs)
      return output

  torch.manual_seed(0)
  transformer = DiTTransformer2DModel(
    num_attention_heads=2,
    attention_head_dim=4,
    in_channels=4,
    out_channels=4,
    num_layers=2,
    num_embeds_ada_norm=8,
    norm_type="ada_norm_zero",
    norm_elementwise_affine=False,
  ).eval()
  transformer._is_parallelized = True
  pipe = DiTV2ParallelPipeline(transformer)
  inputs = {
    "hidden_states": torch.randn(1, 4, 8, 8),
    "timestep": torch.tensor([1]),
    "class_labels": torch.tensor([3]),
  }

  cache_dit.enable_cache(
    pipe,
    cache_config=_config("v2"),
    parallelism_config=ParallelismConfig(ulysses_size=2),
  )

  assert not getattr(transformer, "_is_patched", False)
  pipe(steps=2, **inputs)
  assert _coordinator(transformer).total_apply_cache_calls == 1
  cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("installed, requested", [("v1", "v2"), ("v2", "v1")])
def test_active_installation_refuses_a_mode_switch_in_either_direction(installed, requested):
  """A live installation keeps its contract; the refused switch must not degrade it silently."""

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config(installed))
  installed_state = (getattr(transformer, "_cache_dit_cache_mode",
                             None), hasattr(transformer, "_cache_dit_v2_installer"))

  with pytest.raises(ValueError, match=f"from {installed} to {requested}"):
    cache_dit.enable_cache(adapter, cache_config=_config(requested))

  assert (getattr(transformer, "_cache_dit_cache_mode",
                  None), hasattr(transformer, "_cache_dit_v2_installer")) == installed_state
  assert transformer._is_cached
  for _ in range(2):
    transformer(**_inputs(ForwardPattern.Pattern_3))
  assert _cached_steps(transformer) == [1]
  cache_dit.disable_cache(adapter)


def test_reenable_without_a_mode_preserves_the_installed_v2_contract():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  manager = transformer._context_manager
  installer = transformer._cache_dit_v2_installer

  cache_dit.enable_cache(adapter, cache_config=DBCacheConfig(max_warmup_steps=4))
  assert transformer._context_manager is manager
  assert transformer._cache_dit_v2_installer is installer

  for _ in range(2):
    transformer(**_inputs(ForwardPattern.Pattern_3))
  assert _cached_steps(transformer) == [1]
  cache_dit.disable_cache(adapter)


def test_fresh_adapter_without_a_mode_inherits_v2_without_applying_a_functor():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  functor = _SpyFunctor()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, functor=functor)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  installer = transformer._cache_dit_v2_installer

  fresh = _adapter(transformer, ForwardPattern.Pattern_3, functor=functor)
  cache_dit.enable_cache(fresh, cache_config=DBCacheConfig(max_warmup_steps=4))
  assert transformer._cache_dit_v2_installer is installer
  assert functor.calls == 0
  assert not getattr(transformer, "_is_patched", False)

  rejected = _adapter(transformer, ForwardPattern.Pattern_3, functor=functor)
  with pytest.raises(ValueError, match="from v2 to v1"):
    cache_dit.enable_cache(rejected, cache_config=_config("v1"))
  assert functor.calls == 0
  assert not getattr(transformer, "_is_patched", False)
  cache_dit.disable_cache(adapter)


def test_partial_release_rewire_without_a_mode_reinstalls_v2():
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  cache_dit.disable_cache(transformer)

  config = _config("v2")
  config.mode = None
  config.max_warmup_steps = 1
  cache_dit.enable_cache(adapter, cache_config=config)

  assert transformer._cache_dit_cache_mode == "v2"
  assert transformer._cache_dit_v2_installer is not None
  for _ in range(2):
    transformer(**_inputs(ForwardPattern.Pattern_3))
  assert transformer._cache_dit_v2_installed
  assert _cached_steps(transformer) == [1]
  cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("base, modifier", [("v2", "v1"), ("v1", "v2")])
def test_mixed_params_modifier_modes_fail_before_any_patch_functor(base, modifier):
  """Per-context `ParamsModifier` modes are checked before a model loop is rewritten."""

  from cache_dit import ParamsModifier

  transformer = _DualStackTransformer()
  functor = _SpyFunctor()
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=[transformer.transformer_blocks, transformer.single_transformer_blocks],
    blocks_name=["transformer_blocks", "single_transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_3],
    patch_functor=functor,
  )
  modifiers = [
    ParamsModifier(cache_config=_config(base)),
    ParamsModifier(cache_config=_config(modifier)),
  ]

  with pytest.raises(ValueError, match=f"Cannot change cache mode from {base} to {modifier}"):
    cache_dit.enable_cache(adapter, cache_config=_config(base), params_modifiers=modifiers)

  assert functor.calls == 0
  assert not hasattr(transformer, "_is_patched")
  assert not hasattr(transformer, "_cache_dit_v2_installer")
  assert not hasattr(transformer, "_is_cached")


def test_v1_normalize_patches_before_pattern_checks_and_direct_mock_reuses_it(monkeypatch):
  from cache_dit.caching.cache_adapters import CachedAdapter

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  functor = _SpyFunctor()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, functor=functor)
  checked = []
  original = BlockAdapter.match_blocks_pattern

  def match(blocks, *args, **kwargs):
    checked.append(getattr(transformer, "_is_patched", False))
    return original(blocks, *args, **kwargs)

  monkeypatch.setattr(BlockAdapter, "match_blocks_pattern", match)
  adapter = BlockAdapter.normalize(adapter)
  assert checked == [True]
  assert functor.calls == 1

  _, contexts_kwargs = CachedAdapter.create_context(adapter, cache_config=_config("v1"))
  CachedAdapter.mock_blocks(adapter, contexts_kwargs)
  assert functor.calls == 1
  transformer(**_inputs(ForwardPattern.Pattern_3))
  cache_dit.disable_cache(adapter)


def test_delegating_cached_adapter_subclass_can_install_v2():
  from cache_dit.caching.cache_adapters import CachedAdapter

  class DelegatingAdapter(CachedAdapter):
    pass

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  DelegatingAdapter.cachify(adapter, cache_config=_config("v2"))
  for _ in range(2):
    transformer(**_inputs(ForwardPattern.Pattern_3))
  assert _coordinator(transformer).total_apply_cache_calls == 1
  cache_dit.disable_cache(adapter)


def test_pending_v2_install_accepts_a_transformer_patched_by_a_parallel_planner():
  """A parallel planner's PatchFunctor rewrite is expected; v2 wraps the callables it finds.

  The planner marks the transformer parallelized, so the install-time refusal distinguishes this
  rewrite from a plain v1 lowering pass.
  """

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  installer = transformer._cache_dit_v2_installer
  assert installer.installed is False

  transformer._is_parallelized = True
  transformer._is_patched = True
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))

  assert installer.installed is True
  assert _cached_steps(transformer) == [1]
  cache_dit.disable_cache(adapter)


def test_pending_v2_install_accepts_a_transformer_patched_with_parallel_config_only():
  """A transformer parallelized before cache enable may carry only `_parallelism_config`."""

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  installer = transformer._cache_dit_v2_installer
  assert installer.installed is False

  class _TpConfig:

    ulysses_degree = 1
    ring_degree = 1
    tp_size = 2

  transformer._parallelism_config = _TpConfig()
  transformer._is_patched = True
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))

  assert installer.installed is True
  assert _cached_steps(transformer) == [1]
  cache_dit.disable_cache(adapter)


def test_enable_cache_v2_rejects_an_unparallelized_patched_transformer_at_assembly():
  """A v1 lowering rewrite without a parallel plan is refused before hooks are assembled."""

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  transformer._is_patched = True
  with pytest.raises(ValueError, match="PatchFunctor has already rewritten"):
    cache_dit.enable_cache(adapter, cache_config=_config("v2"))


def test_pending_v2_install_rejects_an_unparallelized_patched_transformer_without_leftovers():
  """A v1 lowering pass without a parallel plan must not leave dispatchers behind."""

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  original_forward = transformer.forward
  original_block_forwards = [block.forward for block in transformer.transformer_blocks]
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  installer = transformer._cache_dit_v2_installer
  assert installer.installed is False
  assert installer.records == []

  transformer._is_patched = True
  with pytest.raises(ValueError, match="PatchFunctor"):
    transformer(**_inputs(ForwardPattern.Pattern_3))

  assert installer.records == []
  assert installer.released
  assert not hasattr(transformer, "_cache_dit_v2_installer")
  assert not hasattr(transformer, "_cache_dit_v2_installed")
  assert not hasattr(transformer, "_is_cached")
  assert not hasattr(transformer, "_context_manager")
  assert transformer.forward == original_forward
  assert [block.forward for block in transformer.transformer_blocks] == original_block_forwards
  assert [block.compute_calls for block in transformer.transformer_blocks] == [0, 0, 0, 0]


def test_v2_accepts_a_parallelized_transformer():
  """A parallelized transformer still caches: v2 wraps the block callables the planner leaves.

  A planner that rewrites the block forward does not change the block I/O contract v2 reads, so
  nothing has to be refused. The toy only marks itself parallelized; the v2 install must still run
  and the cache must hit.
  """

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  installer = transformer._cache_dit_v2_installer
  transformer._is_parallelized = True

  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))

  assert installer.installed
  assert _cached_steps(transformer) == [1]
  cache_dit.disable_cache(adapter)


def test_v2_stock_surface_keeps_a_ring_only_config_running():
  """A stock surface keeps a ring-only config running and caching."""

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))

  class _RingOnlyConfig:

    ulysses_degree = 1
    ring_degree = 2

  transformer._cp_config = _RingOnlyConfig()

  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  assert _cached_steps(transformer) == [1]
  cache_dit.disable_cache(adapter)


class _MutatingLoopTransformer(torch.nn.Module):

  def __init__(self, update, mutate_at=0):
    super().__init__()
    self.update = update
    self.mutate_at = mutate_at
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_3, index) for index in range(4)])

  def forward(self, hidden_states, **kwargs):
    hidden = hidden_states
    for index, block in enumerate(self.transformer_blocks):
      hidden = block(hidden_states=hidden)
      if index != self.mutate_at:
        continue
      if self.update == "inplace":
        hidden.add_(0.5)
      else:
        hidden = hidden + 0.5
    return hidden


@pytest.mark.parametrize("update, match", [
  ("inplace", "mutated a cached stream in place"),
  ("rebind", "transformed hidden_states"),
])
@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("mutate_at", [0, 1], ids=["after-fn", "after-replay"])
def test_v2_rejects_a_loop_that_moves_the_cached_stream(update, match, inference, mutate_at):
  """The first cache hit replays residuals by identity, so a loop update has to fail loudly."""

  transformer = _MutatingLoopTransformer(update, mutate_at)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  with torch.inference_mode(inference):
    transformer(**_inputs(ForwardPattern.Pattern_3))
    coordinator = _coordinator(transformer)
    assert coordinator.stats()["compute_blocks"] == 4

    with pytest.raises(RuntimeError, match=match):
      transformer(**_inputs(ForwardPattern.Pattern_3))

  # A mutation after the first skipped block is detected after one cache application.
  assert coordinator.stats()["cached_steps"] == int(mutate_at == 1)
  assert coordinator.stats()["compute_blocks"] == 5
  cache_dit.disable_cache(adapter)


class _MutatingEncoderLoopTransformer(torch.nn.Module):

  def __init__(self, update, mutate_at=0):
    super().__init__()
    self.update = update
    self.mutate_at = mutate_at
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_0, index) for index in range(4)])

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden, encoder = hidden_states, encoder_hidden_states
    for index, block in enumerate(self.transformer_blocks):
      hidden, encoder = block(hidden_states=hidden, encoder_hidden_states=encoder)
      if index != self.mutate_at:
        continue
      if self.update == "inplace":
        encoder.add_(0.5)
      else:
        encoder = encoder + 0.5
    return hidden, encoder


@pytest.mark.parametrize("update, match", [
  ("inplace", "mutated a cached stream in place"),
  ("rebind", "transformed encoder_hidden_states"),
])
@pytest.mark.parametrize("inference", [False, True])
def test_v2_rejects_a_loop_that_moves_the_cached_encoder_stream(update, match, inference):
  """The transported encoder stream keeps its replay guards under inference mode."""

  transformer = _MutatingEncoderLoopTransformer(update)
  adapter = _adapter(transformer, ForwardPattern.Pattern_0)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  with torch.inference_mode(inference):
    transformer(**_inputs(ForwardPattern.Pattern_0))
    coordinator = _coordinator(transformer)
    assert coordinator.stats()["compute_blocks"] == 4

    with pytest.raises(RuntimeError, match=match):
      transformer(**_inputs(ForwardPattern.Pattern_0))

  assert coordinator.stats()["cached_steps"] == 0
  assert coordinator.stats()["compute_blocks"] == 5
  cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("inference", [False, True])
def test_v2_two_block_stack_replays_its_final_block_under_inference_mode(inference):
  """The last block skips version tracking because no replay boundary follows it."""

  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=2)
  reference = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=2)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  with torch.inference_mode(inference):
    transformer(**_inputs(ForwardPattern.Pattern_3))
    expected = reference(**_inputs(ForwardPattern.Pattern_3))
    actual = transformer(**_inputs(ForwardPattern.Pattern_3))

  torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
  coordinator = _coordinator(transformer)
  assert coordinator.stats()["compute_blocks"] == 3
  assert coordinator.stats()["cached_steps"] == 1
  cache_dit.disable_cache(adapter)


def test_v2_refresh_rebuilds_the_skip_signature_after_fn_bn_change():
  """A new Fn moves the decision block, so the recorded skip signature has to be rebuilt."""

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))
  coordinator = _coordinator(transformer)
  assert coordinator._skip_decision_index == 0
  assert coordinator._skip_signatures == {None: ((0, 1, 2, 3), 0)}

  cache_dit.refresh_context(
    transformer,
    cache_config=DBCacheConfig().reset(Fn_compute_blocks=2, Bn_compute_blocks=1),
  )
  transformer(**_inputs(ForwardPattern.Pattern_3))
  transformer(**_inputs(ForwardPattern.Pattern_3))

  assert coordinator._skip_decision_index == 1
  assert coordinator._skip_signatures == {None: ((0, 1, 2, 3), 1)}
  assert coordinator.stats() == {
    "dispatch_blocks": 16,
    "compute_blocks": 12,
    "decisions": 4,
    "cached_steps": 2,
    "forced_compute_passes": 0,
  }
  cache_dit.disable_cache(adapter)


class _KvModeTransformer(torch.nn.Module):

  def __init__(self, num_blocks=4):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_3, index) for index in range(num_blocks)])

  def forward(self, hidden_states, kv_cache_mode=None, **kwargs):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden_states=hidden, kv_cache_mode=kv_cache_mode)
    return hidden


def _kv_transition_contract():
  from cache_dit.caching.v2.contracts import V2Contract

  return V2Contract(
    allowed_kv_modes=frozenset({None, "extract", "inject"}),
    force_compute_kv_modes=frozenset({"extract"}),
    auxiliary_kv_modes=frozenset({"extract"}),
    refresh_on_mode_transition=True,
    refresh_kv_modes=frozenset({"inject"}),
  )


def _stats_delta(coordinator, before):
  after = coordinator.stats()
  return {name: value - before[name] for name, value in after.items()}


@pytest.mark.parametrize("policy, hint_after", [("repeat", 7), ("once", 7)])
def test_v2_mode_transition_refresh_keeps_the_user_force_refresh_hint(policy, hint_after):
  """The chunk refresh after a forced pass is one pass, and never rewrites the user's hint."""

  transformer = _KvModeTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, v2_contract=_kv_transition_contract())
  config = _config("v2")
  config.max_warmup_steps = 0
  config.force_refresh_step_hint = 7
  config.force_refresh_step_policy = policy
  cache_dit.enable_cache(adapter, cache_config=config)
  coordinator = _coordinator(transformer)

  def step(mode):
    before = coordinator.stats()
    transformer(**_inputs(ForwardPattern.Pattern_3), kv_cache_mode=mode)
    return _stats_delta(coordinator, before)

  assert step(None)["compute_blocks"] == 4
  extracted = step("extract")
  assert extracted["forced_compute_passes"] == 1
  assert extracted["compute_blocks"] == 4
  assert extracted["cached_steps"] == 0
  # The first `inject` of the chunk refreshes: it recomputes every block and caches nothing.
  refreshed = step("inject")
  assert refreshed["compute_blocks"] == 4
  assert refreshed["cached_steps"] == 0
  # The next passes are not refreshed again, whatever the hint policy is.
  for _ in range(2):
    assert step("inject") == {
      "dispatch_blocks": 4,
      "compute_blocks": 1,
      "decisions": 1,
      "cached_steps": 1,
      "forced_compute_passes": 0,
    }
  context = transformer._context_manager.get_context(transformer._context_names[0])
  assert context.get_cached_steps() == [1, 2]
  assert context.cache_config is not config
  assert context.cache_config.force_refresh_step_hint == hint_after
  assert context.cache_config.force_refresh_step_policy == policy
  assert (config.force_refresh_step_hint, config.force_refresh_step_policy) == (7, policy)
  cache_dit.disable_cache(adapter)


def test_ray_bare_transformer_worker_cache_stats():
  from cache_dit.ray.worker import DiTTransformerWorker

  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  try:
    transformer(**_inputs(ForwardPattern.Pattern_3))
    transformer(**_inputs(ForwardPattern.Pattern_3))

    worker = DiTTransformerWorker.__new__(DiTTransformerWorker)
    worker.transformer = None
    assert worker.cache_stats() == {}
    worker.transformer = transformer
    stats = worker.cache_stats(logging=False)
    assert "accumulated_cached_steps" in stats
    assert "v2_contexts" in stats and stats["v2_contexts"][0]["cached_steps_total"] == 1
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_cuda_graph_capture_guard_raises_and_keeps_install_clean(monkeypatch):
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  try:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
      transformer(**_inputs(ForwardPattern.Pattern_3))
    assert transformer._cache_dit_v2_installer.installed is False
  finally:
    cache_dit.disable_cache(adapter)


class _FakeBranchMesh:

  def __init__(self, size, group):
    self._size = size
    self._group = group

  def size(self):
    return self._size

  def get_group(self):
    return self._group


def _cfg_branch_similarity_config(comm_group=None, enable_seacache=False):
  return DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=0,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=0.2,
    enable_seacache=enable_seacache,
    comm_group=comm_group,
  )


def _spy_v2_similarity_collectives(monkeypatch, transformer, get_world_size=2):
  manager = transformer._context_manager
  orig_similarity = manager.similarity
  orig_cfg_similarity = manager.cfg_parallel_similarity
  observed = {"all_reduce_groups": [], "similarity_parallelized": [], "cfg_process_groups": []}

  def fake_all_reduce(tensor, *args, **kwargs):
    group = kwargs.get("group", args[1] if len(args) > 1 else None)
    observed["all_reduce_groups"].append(group)
    return None

  def wrapped_similarity(t1, t2, *, threshold, parallelized=False, prefix="Fn"):
    observed["similarity_parallelized"].append(parallelized)
    return orig_similarity(t1, t2, threshold=threshold, parallelized=parallelized, prefix=prefix)

  def wrapped_cfg_similarity(t1, t2, *, threshold, process_group, prefix="Fn"):
    observed["cfg_process_groups"].append(process_group)
    return orig_cfg_similarity(t1,
                               t2,
                               threshold=threshold,
                               process_group=process_group,
                               prefix=prefix)

  monkeypatch.setattr(dist, "is_initialized", lambda: True)
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: get_world_size)
  monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
  monkeypatch.setattr(manager, "similarity", wrapped_similarity)
  monkeypatch.setattr(manager, "cfg_parallel_similarity", wrapped_cfg_similarity)
  return observed


def test_v2_cfg_parallel_can_cache_uses_branch_process_group(monkeypatch):
  branch_group = object()
  explicit_comm_group = object()
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter,
                         cache_config=_cfg_branch_similarity_config(comm_group=explicit_comm_group))
  # Install v2 before attaching CFG parallel metadata, matching cache-before-parallel dispatch.
  transformer._parallelism_config = SimpleNamespace(cfg_size=2,
                                                    _flat_mesh=_FakeBranchMesh(2, branch_group))
  observed = _spy_v2_similarity_collectives(monkeypatch, transformer)
  try:
    for _ in range(2):
      transformer(**_inputs(ForwardPattern.Pattern_3))
    assert observed["cfg_process_groups"]
    assert all(g is branch_group for g in observed["cfg_process_groups"])
    assert observed["similarity_parallelized"] == []
    assert observed["all_reduce_groups"]
    assert all(g is branch_group for g in observed["all_reduce_groups"])
    assert _coordinator(transformer)._cache_process_group() is branch_group
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_pure_cfg_branch_never_reduces_over_world(monkeypatch):
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_cfg_branch_similarity_config())
  transformer._parallelism_config = SimpleNamespace(cfg_size=2,
                                                    _flat_mesh=_FakeBranchMesh(1, object()))
  observed = _spy_v2_similarity_collectives(monkeypatch, transformer)
  try:
    for _ in range(2):
      transformer(**_inputs(ForwardPattern.Pattern_3))
    assert observed["all_reduce_groups"] == []
    assert observed["cfg_process_groups"] == []
    assert observed["similarity_parallelized"] == [False]
    coordinator = _coordinator(transformer)
    assert coordinator._is_parallelized() is False
    process_group_resolver = getattr(coordinator, "_cache_process_group", None)
    assert process_group_resolver is not None and process_group_resolver() is None
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_foreign_cfg_metadata_keeps_parallelized_similarity(monkeypatch):
  # External frameworks may attach duck-typed metadata with cfg_size but without `_flat_mesh`
  # (and own/patch `similarity` themselves). They must keep the pre-existing parallelized path.
  external_group = object()
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  transformer._is_parallelized = True
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter,
                         cache_config=_cfg_branch_similarity_config(comm_group=external_group))
  transformer._parallelism_config = SimpleNamespace(cfg_size=2)
  observed = _spy_v2_similarity_collectives(monkeypatch, transformer)
  try:
    for _ in range(2):
      transformer(**_inputs(ForwardPattern.Pattern_3))
    assert observed["cfg_process_groups"] == []
    assert observed["similarity_parallelized"] == [True]
    assert observed["all_reduce_groups"]
    assert all(g is external_group for g in observed["all_reduce_groups"])
    assert _coordinator(transformer)._is_parallelized() is True
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_non_cfg_parallel_does_not_use_flat_mesh_for_branch_group(monkeypatch):
  # Non-CFG configs may flatten the whole WORLD into `_flat_mesh`, which is not a branch group.
  explicit_comm_group = object()
  world_flat_mesh_group = object()
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter,
                         cache_config=_cfg_branch_similarity_config(comm_group=explicit_comm_group))
  transformer._parallelism_config = SimpleNamespace(cfg_size=None,
                                                    tp_size=2,
                                                    _flat_mesh=_FakeBranchMesh(
                                                      4, world_flat_mesh_group))
  observed = _spy_v2_similarity_collectives(monkeypatch, transformer, get_world_size=4)
  try:
    for _ in range(2):
      transformer(**_inputs(ForwardPattern.Pattern_3))
    assert observed["cfg_process_groups"] == []
    assert observed["similarity_parallelized"] == [True]
    assert observed["all_reduce_groups"]
    assert all(g is explicit_comm_group for g in observed["all_reduce_groups"])
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("uninitialized_config", [
  SimpleNamespace(cfg_size=2, _flat_mesh=None),
  "real_parallelism_config",
])
def test_v2_cfg_uninitialized_flat_mesh_keeps_legacy_parallelized_path(
    monkeypatch, uninitialized_config):
  # ParallelismConfig carries `_flat_mesh` as a dataclass field defaulting to None; until
  # mesh init runs we must not treat it as a one-rank-per-branch pure CFG topology.
  if uninitialized_config == "real_parallelism_config":
    config_obj = cache_dit.ParallelismConfig(cfg_size=2, ulysses_size=2)
  else:
    config_obj = uninitialized_config
  explicit_comm_group = object()
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  transformer._is_parallelized = True
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter,
                         cache_config=_cfg_branch_similarity_config(comm_group=explicit_comm_group))
  transformer._parallelism_config = config_obj
  observed = _spy_v2_similarity_collectives(monkeypatch, transformer)
  try:
    for _ in range(2):
      transformer(**_inputs(ForwardPattern.Pattern_3))
    assert observed["cfg_process_groups"] == []
    assert observed["similarity_parallelized"] == [True]
    assert observed["all_reduce_groups"]
    assert all(g is explicit_comm_group for g in observed["all_reduce_groups"])
    coordinator = _coordinator(transformer)
    assert coordinator._is_parallelized() is True
    assert coordinator._cache_process_group() is None
  finally:
    cache_dit.disable_cache(adapter)


def _seacache_branch_config(rdt=0.5, max_continuous_cached_steps=-1):
  return DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=0,
    max_cached_steps=-1,
    max_continuous_cached_steps=max_continuous_cached_steps,
    residual_diff_threshold=rdt,
    enable_seacache=True,
    seacache_feature_shape=(2, 3),
    seacache_ab_schedule=tuple((0.9 - i * 0.05, 0.1 + i * 0.05) for i in range(8)),
  )


def test_v2_cfg_seacache_hybrid_uses_branch_process_group(monkeypatch):
  # Hybrid cfg x MP with an initialized `_flat_mesh` must reduce SeaCache indicators over
  # the branch MP group, never through `similarity` (WORLD when `comm_group` is unset).
  branch_group = object()
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cfg = _seacache_branch_config(rdt=0.5, max_continuous_cached_steps=1)
  cache_dit.enable_cache(adapter, cache_config=cfg)
  transformer._parallelism_config = SimpleNamespace(cfg_size=2,
                                                    _flat_mesh=_FakeBranchMesh(2, branch_group))
  observed = _spy_v2_similarity_collectives(monkeypatch, transformer)
  manager = transformer._context_manager
  seacache_calls = []
  orig_seacache_similarity = manager.seacache_similarity

  def spy_seacache_similarity(*args, **kwargs):
    seacache_calls.append(kwargs)
    return orig_seacache_similarity(*args, **kwargs)

  monkeypatch.setattr(manager, "seacache_similarity", spy_seacache_similarity)
  coordinator = _coordinator(transformer)
  prefix = f"{coordinator.blocks_name}_Fn_residual"
  try:
    for _ in range(4):
      transformer(**_inputs(ForwardPattern.Pattern_3))
    assert observed["cfg_process_groups"]
    assert all(g is branch_group for g in observed["cfg_process_groups"])
    assert observed["similarity_parallelized"] == []
    assert observed["all_reduce_groups"]
    assert all(g is branch_group for g in observed["all_reduce_groups"])
    assert seacache_calls == []
    assert coordinator.total_apply_cache_calls >= 1
    assert manager.get_seacache_Fn_buffer(prefix) is not None
    assert manager.get_buffer(manager._seacache_current_key(prefix)) is None
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_seacache_pure_cfg_branch_never_reduces_over_world(monkeypatch):
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_seacache_branch_config(rdt=0.5))
  transformer._parallelism_config = SimpleNamespace(cfg_size=2, _flat_mesh=_FakeBranchMesh(1, None))
  manager = transformer._context_manager
  sea_parallelized = []
  cfg_calls = []
  orig_sea = manager.seacache_similarity
  orig_cfg = manager.cfg_parallel_similarity

  def spy_sea(t1, t2, *, threshold, parallelized=False, prefix="Fn"):
    sea_parallelized.append(parallelized)
    return orig_sea(t1, t2, threshold=threshold, parallelized=parallelized, prefix=prefix)

  def spy_cfg(*args, **kwargs):
    cfg_calls.append(1)
    return orig_cfg(*args, **kwargs)

  forbidden = []

  def no_all_reduce(*args, **kwargs):
    forbidden.append(1)
    raise AssertionError("pure CFG SeaCache must not all_reduce")

  monkeypatch.setattr(manager, "seacache_similarity", spy_sea)
  monkeypatch.setattr(manager, "cfg_parallel_similarity", spy_cfg)
  monkeypatch.setattr(dist, "all_reduce", no_all_reduce)
  try:
    for _ in range(3):
      with torch.no_grad():
        transformer(**_inputs(ForwardPattern.Pattern_3))
    assert sea_parallelized and all(p is False for p in sea_parallelized)
    assert cfg_calls == []
    assert forbidden == []
    assert _coordinator(transformer)._is_parallelized() is False
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode_name", ["default", "foreign_metadata", "uninitialized_mesh"])
def test_v2_seacache_non_subgroup_keeps_patchable_similarity_path(monkeypatch, mode_name):
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  transformer._is_parallelized = mode_name != "default"
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_seacache_branch_config(rdt=0.5))
  expected_parallelized = False
  if mode_name == "foreign_metadata":
    transformer._parallelism_config = SimpleNamespace(cfg_size=2)
    expected_parallelized = True
  elif mode_name == "uninitialized_mesh":
    transformer._parallelism_config = SimpleNamespace(cfg_size=2, _flat_mesh=None)
    expected_parallelized = True
  manager = transformer._context_manager
  sea_calls = []
  sim_parallelized = []
  orig_sea = manager.seacache_similarity
  orig_sim = manager.similarity

  def spy_sea(t1, t2, *, threshold, parallelized=False, prefix="Fn"):
    sea_calls.append(parallelized)
    return orig_sea(t1, t2, threshold=threshold, parallelized=parallelized, prefix=prefix)

  def spy_sim(t1, t2, *, threshold, parallelized=False, prefix="Fn"):
    sim_parallelized.append(parallelized)
    return orig_sim(t1, t2, threshold=threshold, parallelized=parallelized, prefix=prefix)

  def fail_subgroup(*args, **kwargs):
    raise AssertionError("seacache_cfg_parallel_similarity must not run without process_group")

  monkeypatch.setattr(manager, "seacache_similarity", spy_sea)
  monkeypatch.setattr(manager, "similarity", spy_sim)
  monkeypatch.setattr(manager, "seacache_cfg_parallel_similarity", fail_subgroup, raising=False)
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
  try:
    for _ in range(2):
      with torch.no_grad():
        transformer(**_inputs(ForwardPattern.Pattern_3))
    assert sea_calls and all(p is expected_parallelized for p in sea_calls)
    assert sim_parallelized and all(p is expected_parallelized for p in sim_parallelized)
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_seacache_cfg_parallel_similarity_sentinels_and_reuse(monkeypatch):
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_seacache_branch_config(rdt=0.5))
  try:
    with torch.no_grad():
      transformer(**_inputs(ForwardPattern.Pattern_3))
    manager = transformer._context_manager
    prefix = f"{_coordinator(transformer).blocks_name}_Fn_residual"
    current_key = manager._seacache_current_key(prefix)
    branch_group = object()

    recorded = []
    orig_add = manager.add_residual_diff

    def spy_add(value):
      recorded.append(value)
      return orig_add(value)

    ar_calls = []

    def record_all_reduce(tensor, *args, **kwargs):
      group = kwargs.get("group", args[1] if len(args) > 1 else None)
      ar_calls.append(group)
      if tensor.dtype == torch.int32:
        tensor.fill_(0)
      return None

    monkeypatch.setattr(manager, "add_residual_diff", spy_add)
    monkeypatch.setattr(dist, "all_reduce", record_all_reduce)

    # threshold >= 1.0 and <= 0.0 sentinels return before building any indicator.
    assert manager.seacache_cfg_parallel_similarity(torch.ones(1, 6, 4),
                                                    torch.ones(1, 8, 4),
                                                    threshold=1.0,
                                                    process_group=branch_group,
                                                    prefix=prefix) is True
    assert recorded == [-1.0] and ar_calls == []
    assert manager.seacache_cfg_parallel_similarity(torch.ones(1, 6, 4),
                                                    torch.ones(1, 8, 4),
                                                    threshold=0.0,
                                                    process_group=branch_group,
                                                    prefix=prefix) is False
    assert recorded == [-1.0, -0.0] and ar_calls == []
    assert manager.get_buffer(current_key) is None

    # Comparability MIN reduced to 0 over the branch group returns -2.0 with no SUM pass.
    manager.remove_buffer(current_key)
    assert manager.seacache_cfg_parallel_similarity(torch.ones(1, 6, 4),
                                                    torch.ones(1, 6, 4),
                                                    threshold=0.5,
                                                    process_group=branch_group,
                                                    prefix=prefix) is False
    assert recorded[-1] == -2.0
    assert ar_calls == [branch_group]
    assert manager.get_buffer(current_key) is not None
    manager.remove_buffer(current_key)

    # Separate-CFG reuse branch reuses the computed diff without diff reduction.
    recorded.clear()
    ar_calls.clear()
    build_calls = []
    orig_build = manager._build_seacache_indicator

    def spy_build(*args, **kwargs):
      build_calls.append(1)
      return orig_build(*args, **kwargs)

    monkeypatch.setattr(manager, "enable_separate_cfg", lambda: True)
    monkeypatch.setattr(manager, "is_separate_cfg_step", lambda: True)
    monkeypatch.setattr(manager, "cfg_diff_compute_separate", lambda: False)
    monkeypatch.setattr(manager, "get_current_step_residual_diff", lambda: 0.12)
    monkeypatch.setattr(manager, "_build_seacache_indicator", spy_build)
    sentinel_key = manager._seacache_current_key(prefix)
    manager.set_buffer(sentinel_key, torch.ones(2))
    assert manager.seacache_cfg_parallel_similarity(torch.ones(1, 6, 4),
                                                    torch.ones(1, 6, 4),
                                                    threshold=0.2,
                                                    process_group=branch_group,
                                                    prefix=prefix) is True
    assert manager.seacache_cfg_parallel_similarity(torch.ones(1, 6, 4),
                                                    torch.ones(1, 6, 4),
                                                    threshold=0.05,
                                                    process_group=branch_group,
                                                    prefix=prefix) is False
    assert recorded == [0.12, 0.12]
    assert ar_calls == [] and build_calls == []
    # Reuse must neither build indicators nor overwrite the current-probe key.
    assert torch.equal(manager.get_buffer(sentinel_key), torch.ones(2))
    manager.remove_buffer(sentinel_key)
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_cfg_seacache_hybrid_miss_updates_anchor_and_clears_current(monkeypatch):
  """A subgroup SeaCache miss must consume its cached current indicator into the anchor."""
  branch_group = object()
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_seacache_branch_config(rdt=1e-4))
  transformer._parallelism_config = SimpleNamespace(cfg_size=2,
                                                    _flat_mesh=_FakeBranchMesh(2, branch_group))
  _spy_v2_similarity_collectives(monkeypatch, transformer)
  manager = transformer._context_manager
  prefix = f"{_coordinator(transformer).blocks_name}_Fn_residual"
  built = []
  orig_build = manager._build_seacache_indicator
  subgroup_calls = []
  orig_subgroup = getattr(manager, "seacache_cfg_parallel_similarity", None)

  def spy_build(tensor):
    out = orig_build(tensor)
    built.append(out)
    return out

  def spy_subgroup(*args, **kwargs):
    subgroup_calls.append(1)
    return orig_subgroup(*args, **kwargs)

  monkeypatch.setattr(manager, "_build_seacache_indicator", spy_build)
  monkeypatch.setattr(manager, "seacache_cfg_parallel_similarity", spy_subgroup, raising=False)
  try:
    with torch.no_grad():
      transformer(**_inputs(ForwardPattern.Pattern_3))
      current_key = manager._seacache_current_key(prefix)
      anchor0 = manager.get_seacache_Fn_buffer(prefix).clone()
      assert anchor0 is not None
      built.clear()
      # Perturbed input with tiny rdt enters the subgroup branch, stores `current` under
      # `current_key` and then misses; `set_Fn_buffer` must reuse that cached indicator.
      transformer(**_inputs(ForwardPattern.Pattern_3, scale=1.4))
    assert subgroup_calls == [1], subgroup_calls
    assert _coordinator(transformer).total_apply_cache_calls == 0
    assert len(built) == 1, len(built)
    anchor1 = manager.get_seacache_Fn_buffer(prefix)
    assert anchor1 is not None and torch.equal(anchor1, built[-1])
    assert not torch.equal(anchor1, anchor0)
    assert manager.get_buffer(current_key) is None
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_inner_cfg_parallel_entry_still_rejects_mode_v2():
  from cache_dit.distributed.cfg_parallel import validate_cfg_cache_config

  with pytest.raises(ValueError, match="CFG parallelism requires DBCache mode=v1"):
    validate_cfg_cache_config(DBCacheConfig(mode="v2"))
  validate_cfg_cache_config(DBCacheConfig(mode="v1"))


class _InplaceProbeBlock(torch.nn.Module):
  """Toy block that optionally mutates one input stream in place during its compute."""

  def __init__(self, pattern, index, spec):
    super().__init__()
    self.pattern = pattern
    self.index = index
    # Shared mutable spec: [enabled, kind, target_index, return_same, delta].
    self.spec = spec
    self.scale = 0.8 + index * 0.025
    self.offset = 0.01 * (index + 1)

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    h_in = hidden_states
    e_in = encoder_hidden_states
    enabled, kind, target_index, return_same, delta = self.spec
    fired = enabled and self.index == target_index
    if fired and kind == "hidden" and h_in is not None:
      h_in.add_(delta)
    if fired and kind == "encoder" and e_in is not None:
      e_in.add_(delta)

    hidden = h_in * self.scale + self.offset
    if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                        ForwardPattern.Pattern_2):
      hidden = hidden + e_in * 0.01
      encoder = e_in * self.scale
      if self.pattern == ForwardPattern.Pattern_0:
        result = (hidden, encoder)
      elif self.pattern == ForwardPattern.Pattern_1:
        result = (encoder, hidden)
      else:
        result = hidden
    elif self.pattern == ForwardPattern.Pattern_3:
      result = hidden
    else:
      extra = hidden * 0.5
      result = (hidden, extra) if self.pattern == ForwardPattern.Pattern_4 else (extra, hidden)

    if fired and return_same and kind == "hidden":
      if self.pattern == ForwardPattern.Pattern_3:
        result = h_in
      elif self.pattern == ForwardPattern.Pattern_0:
        result = (h_in, result[1])
      elif self.pattern == ForwardPattern.Pattern_1:
        result = (result[0], h_in)
    if fired and return_same and kind == "encoder" and isinstance(result, tuple):
      result = (result[0], e_in) if self.pattern == ForwardPattern.Pattern_0 else (e_in, result[1])
    return result


class _InplaceProbeTransformer(torch.nn.Module):

  def __init__(self, pattern, spec, num_blocks=4):
    super().__init__()
    self.pattern = pattern
    self.transformer_blocks = torch.nn.ModuleList(
      [_InplaceProbeBlock(pattern, index, spec) for index in range(num_blocks)])

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                          ForwardPattern.Pattern_2):
        output = block(hidden_states=hidden, encoder_hidden_states=encoder)
      else:
        output = block(hidden_states=hidden)
      if isinstance(output, torch.Tensor):
        hidden = output
      elif self.pattern.Return_H_First:
        hidden, encoder = output
      else:
        encoder, hidden = output
    return hidden if encoder is None else hidden + encoder


def _inplace_guard_config(bn=1, fn=1, separate_cfg=False, rdt=0.5):
  config = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=fn,
    Bn_compute_blocks=bn,
    max_warmup_steps=0,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=rdt,
  )
  if separate_cfg:
    config.enable_separate_cfg = True
  return config


@pytest.mark.parametrize("fn, target_index", [(1, 0), (2, 0)])
@pytest.mark.parametrize("separate_cfg", [False, True])
@pytest.mark.parametrize("pattern, return_same", [
  (ForwardPattern.Pattern_3, False),
  (ForwardPattern.Pattern_3, True),
  (ForwardPattern.Pattern_0, False),
  (ForwardPattern.Pattern_0, True),
  (ForwardPattern.Pattern_1, False),
])
def test_v2_rejects_block_internal_inplace_fn_baseline(pattern, return_same, separate_cfg, fn,
                                                       target_index):
  """Mutating block 0's hidden input inside Fn corrupts the saved Fn baseline in place."""
  spec = [True, "hidden", target_index, return_same, 0.7]
  transformer = _InplaceProbeTransformer(pattern, spec)
  adapter = _adapter(transformer, pattern)
  cache_dit.enable_cache(adapter,
                         cache_config=_inplace_guard_config(bn=1, fn=fn, separate_cfg=separate_cfg))
  try:
    with torch.no_grad(), pytest.raises(RuntimeError, match="residual baseline"):
      transformer(**_inputs(pattern))
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("bn", [0, 1])
@pytest.mark.parametrize("pattern, kind, return_same", [
  (ForwardPattern.Pattern_3, "hidden", False),
  (ForwardPattern.Pattern_3, "hidden", True),
  (ForwardPattern.Pattern_0, "hidden", False),
  (ForwardPattern.Pattern_0, "encoder", False),
  (ForwardPattern.Pattern_0, "encoder", True),
  (ForwardPattern.Pattern_4, "hidden", False),
  (ForwardPattern.Pattern_5, "hidden", False),
  (ForwardPattern.Pattern_2, "encoder", False),
])
def test_v2_rejects_block_internal_inplace_mn_baseline(pattern, kind, return_same, bn):
  """Mutating the Fn output stream inside an Mn block corrupts the Mn residual baseline."""
  spec = [True, kind, 1, return_same, 0.7]
  transformer = _InplaceProbeTransformer(pattern, spec)
  adapter = _adapter(transformer, pattern)
  cache_dit.enable_cache(adapter, cache_config=_inplace_guard_config(bn=bn, fn=1))
  try:
    with torch.no_grad(), pytest.raises(RuntimeError, match="residual baseline"):
      transformer(**_inputs(pattern))
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_inplace_guard_allows_out_of_place_and_unrelated_mutation():
  """Out-of-place blocks and mutations of non-baseline tensors must not be rejected."""
  # Pure out-of-place blocks still cache and reconstruct identically.
  clean = _ToyTransformer(ForwardPattern.Pattern_3)
  cached = _InplaceProbeTransformer(ForwardPattern.Pattern_3, [False, "hidden", 0, False, 0.7])
  clean_adapter = _adapter(clean, ForwardPattern.Pattern_3)
  cached_adapter = _adapter(cached, ForwardPattern.Pattern_3)
  cfg = _inplace_guard_config(bn=1, fn=1, rdt=0.5)
  cache_dit.enable_cache(clean_adapter, cache_config=cfg)
  cache_dit.enable_cache(cached_adapter, cache_config=_inplace_guard_config(bn=1, fn=1, rdt=0.5))
  try:
    for _ in range(3):
      with torch.no_grad():
        expected = clean(**_inputs(ForwardPattern.Pattern_3))
        actual = cached(**_inputs(ForwardPattern.Pattern_3))
      torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert _coordinator(cached).total_apply_cache_calls >= 1
  finally:
    cache_dit.disable_cache(clean_adapter)
    cache_dit.disable_cache(cached_adapter)

  # Block 1 (last Fn block when Fn=2) mutates its own input from block 0, not `original_hidden`,
  # and returns a fresh tensor, so neither the Fn nor the Mn residual baseline is touched.
  mid_spec = [True, "hidden", 1, False, 0.3]
  mid_transformer = _InplaceProbeTransformer(ForwardPattern.Pattern_3, mid_spec)
  mid_adapter = _adapter(mid_transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(mid_adapter, cache_config=_inplace_guard_config(bn=1, fn=2))
  try:
    for _ in range(2):
      with torch.no_grad():
        out = mid_transformer(**_inputs(ForwardPattern.Pattern_3))
      assert torch.isfinite(out).all()
    assert _coordinator(mid_transformer).total_decision_calls == 2
  finally:
    cache_dit.disable_cache(mid_adapter)

  # With Bn=1 (`store_index=2`), the tailing block 3 runs after `_store_bn` has completed;
  # mutating its input stream is outside both saved residual baselines.
  tail_spec = [True, "hidden", 3, True, 0.4]
  tail_transformer = _InplaceProbeTransformer(ForwardPattern.Pattern_3, tail_spec)
  tail_adapter = _adapter(tail_transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(tail_adapter, cache_config=_inplace_guard_config(bn=1, fn=1))
  try:
    with torch.no_grad():
      tail_transformer(**_inputs(ForwardPattern.Pattern_3))
    coordinator = _coordinator(tail_transformer)
    assert coordinator.cursor.bn_stored
  finally:
    cache_dit.disable_cache(tail_adapter)


@pytest.mark.parametrize("stage, backend", [
  ("fn", None),
  ("mn", None),
  ("fn", "eager"),
  ("mn", "eager"),
  ("fn", "aot_eager"),
  ("mn", "aot_eager"),
  ("fn", "inductor"),
  ("mn", "inductor"),
])
def test_v2_inplace_guard_rolls_back_and_recovers(stage, backend, monkeypatch, _clean_dynamo):
  """A rejected pass rolls back context state immediately and the next pass recovers."""
  target_index = 0 if stage == "fn" else 1
  spec = [False, "hidden", target_index, True, 0.8]
  transformer = _InplaceProbeTransformer(ForwardPattern.Pattern_3, spec)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter, cache_config=_inplace_guard_config(bn=1, fn=1, rdt=0.05))
  try:
    with torch.no_grad():
      transformer(**_inputs(ForwardPattern.Pattern_3))

    coordinator = _coordinator(transformer)
    manager = transformer._context_manager
    context = manager.get_context(coordinator.context_name)
    base_t_steps = context.transformer_executed_steps
    base_cached = list(context.get_cached_steps())
    base_apply = coordinator.stats()["cached_steps"]
    fn_prefix = f"{coordinator.blocks_name}_Fn_residual"
    bn_prefix = f"{coordinator.blocks_name}_Bn_residual"
    fn_snap = manager.get_Fn_buffer(prefix=fn_prefix).clone()
    bn_snap = manager.get_Bn_buffer(prefix=bn_prefix).clone()

    can_cache_calls = []
    orig_can_cache = manager.can_cache

    def spy_can_cache(*args, **kwargs):
      can_cache_calls.append(1)
      return orig_can_cache(*args, **kwargs)

    monkeypatch.setattr(manager, "can_cache", spy_can_cache)
    call_fn = transformer if backend is None else torch.compile(
      transformer, backend=backend, fullgraph=False)
    # An Mn-baseline mutation happens inside Mn blocks, which only execute on a miss pass;
    # perturb the pass-1 input so `can_cache` does not skip Mn before block 1 runs.
    fail_scale = 1.0 if stage == "fn" else 1.5
    spec[0] = True
    with torch.no_grad(), pytest.raises(RuntimeError, match="residual baseline"):
      call_fn(**_inputs(ForwardPattern.Pattern_3, scale=fail_scale))

    assert coordinator.cursor.active is False
    assert context.transformer_executed_steps == base_t_steps
    assert list(context.get_cached_steps()) == base_cached
    assert coordinator.stats()["cached_steps"] == base_apply
    assert torch.equal(manager.get_Fn_buffer(prefix=fn_prefix), fn_snap)
    assert torch.equal(manager.get_Bn_buffer(prefix=bn_prefix), bn_snap)
    if stage == "fn":
      assert can_cache_calls == []
    else:
      assert coordinator.cursor.compute_calls >= 2

    spec[0] = False
    compute_before = coordinator.stats()["compute_blocks"]
    with torch.no_grad():
      out = call_fn(**_inputs(ForwardPattern.Pattern_3, scale=fail_scale))
    assert torch.isfinite(out).all()
    assert coordinator.stats()["compute_blocks"] > compute_before
    assert context.transformer_executed_steps > base_t_steps
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_inplace_guard_inference_mode_no_version_crash():
  """Inference-mode tensors have no `_version` and must never raise on version lookup."""
  clean = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter_clean = _adapter(clean, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter_clean, cache_config=_inplace_guard_config())
  mutating = _InplaceProbeTransformer(ForwardPattern.Pattern_3, [True, "hidden", 0, True, 0.5])
  adapter_mut = _adapter(mutating, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(adapter_mut, cache_config=_inplace_guard_config())
  try:
    with torch.inference_mode():
      for _ in range(2):
        clean(**_inputs(ForwardPattern.Pattern_3))
      assert _coordinator(clean).total_apply_cache_calls >= 1
      # The in-place mutation inside an inference-mode block is not version-checked, but
      # the guard must never crash on missing `_version`; the whole pass must complete.
      mutating(**_inputs(ForwardPattern.Pattern_3))
      assert _coordinator(mutating).stats()["compute_blocks"] == 4
  finally:
    cache_dit.disable_cache(adapter_clean)
    cache_dit.disable_cache(adapter_mut)


class _ToyTimestepTransformer(torch.nn.Module):

  def __init__(self, num_blocks=4):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_3, index) for index in range(num_blocks)])

  def forward(self,
              hidden_states,
              timestep=None,
              encoder_hidden_states=None,
              aux_hint=None,
              force_hint=None,
              kv_cache_mode=None,
              return_dict=False):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden_states=hidden)
    return hidden


class _ToyTParamTransformer(torch.nn.Module):

  def __init__(self, num_blocks=4):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_3, index) for index in range(num_blocks)])

  def forward(self, hidden_states, t=None):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden_states=hidden)
    return hidden


class _ToyDualTimestepTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_3, index) for index in range(3)])
    self.single_transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(ForwardPattern.Pattern_3, index + 3) for index in range(3)])

  def forward(self, hidden_states, timestep=None):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden_states=hidden)
    for block in self.single_transformer_blocks:
      hidden = block(hidden_states=hidden)
    return hidden


def _cfg_cadence_config(**overrides):
  kwargs = dict(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )
  kwargs.update(overrides)
  return DBCacheConfig(**kwargs)


def _cfg_context(transformer):
  return transformer._context_manager.get_context(transformer._context_names[0])


def _cfg_inferred_context(transformer):
  context = _cfg_context(transformer)
  assert getattr(context.cache_config, "_separate_cfg_explicit", None) is False
  return context


def _run_cfg_pass(transformer, t_value, mode="kw_tensor", scale=1.0, **extra):
  hidden = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32).reshape(1, 6, 4) * scale
  if isinstance(t_value, torch.Tensor) or t_value is None:
    ts = t_value
  else:
    ts = float(t_value)
  if mode == "pos_tensor":
    tensor_ts = ts if isinstance(ts, torch.Tensor) else torch.tensor([ts], dtype=torch.float32)
    return transformer(hidden, tensor_ts, **extra)
  if mode == "kw_float":
    float_ts = float(ts.item()) if isinstance(ts, torch.Tensor) else ts
    return transformer(hidden_states=hidden, timestep=float_ts, **extra)
  tensor_ts = ts if isinstance(ts, torch.Tensor) or ts is None else torch.tensor(
    [ts], dtype=torch.float32)
  return transformer(hidden_states=hidden, timestep=tensor_ts, **extra)


def _assert_v2_all_passes_closed(transformer):
  installer = transformer._cache_dit_v2_installer
  assert all(c.cursor.active is False and c._pass_snapshot is None for c in installer.coordinators)


def test_v2_inferred_separate_cfg_rejects_single_call_per_timestep():
  """Inferred enable_separate_cfg=True rejects a verified single-call-per-timestep stream."""
  stock = _ToyTimestepTransformer()
  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=True)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    context = _cfg_inferred_context(transformer)
    coordinator = _coordinator(transformer)
    assert context.cache_config.enable_separate_cfg is True

    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0)
    assert context.transformer_executed_steps == 1
    with pytest.raises(RuntimeError) as excinfo, torch.no_grad():
      _run_cfg_pass(transformer, 0.9)
    message = str(excinfo.value)
    assert "inferred" in message
    assert "Set enable_separate_cfg=False" in message
    assert context.transformer_executed_steps == 1
    _assert_v2_all_passes_closed(transformer)
    assert coordinator.cache_config.enable_separate_cfg is True
  finally:
    cache_dit.disable_cache(adapter)

  fixed_config = _cfg_cadence_config(enable_separate_cfg=False, max_cached_steps=0)
  fixed_adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  try:
    cache_dit.enable_cache(fixed_adapter, cache_config=fixed_config)
    stock_outputs = []
    cached_outputs = []
    with torch.no_grad():
      for step, t_value in enumerate((1.0, 0.9, 0.8)):
        hidden = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32).reshape(1, 6,
                                                                            4) * (1.0 + 0.25 * step)
        stock_outputs.append(stock(hidden_states=hidden))
        cached_outputs.append(transformer(hidden_states=hidden, timestep=torch.tensor([t_value])))
    for got, want in zip(cached_outputs, stock_outputs):
      assert torch.allclose(got, want)
  finally:
    cache_dit.disable_cache(fixed_adapter)


def test_v2_inferred_separate_cfg_rejects_sequential_cfg_when_disabled():
  """Inferred enable_separate_cfg=False rejects sequential CFG pairs sharing one timestep."""
  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    context = _cfg_inferred_context(transformer)
    assert context.cache_config.enable_separate_cfg is False

    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0)
      _run_cfg_pass(transformer, 1.0, scale=1.5)
    assert context.transformer_executed_steps == 2
    with pytest.raises(RuntimeError) as excinfo, torch.no_grad():
      _run_cfg_pass(transformer, 0.9)
    message = str(excinfo.value)
    assert "inferred" in message
    assert "Set enable_separate_cfg=True" in message
    assert context.transformer_executed_steps == 2
    assert context.executed_steps == 2
    _assert_v2_all_passes_closed(transformer)
  finally:
    cache_dit.disable_cache(adapter)

  fixed_config = _cfg_cadence_config(enable_separate_cfg=True)
  fixed_adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  try:
    cache_dit.enable_cache(fixed_adapter, cache_config=fixed_config)
    with torch.no_grad():
      for index, t_value in enumerate((1.0, 1.0, 0.9, 0.9)):
        _run_cfg_pass(transformer, t_value, scale=1.0 + 0.1 * (index // 2))
    assert _cfg_context(transformer).transformer_executed_steps == 4
  finally:
    cache_dit.disable_cache(fixed_adapter)


@pytest.mark.parametrize("mode", ["kw_tensor", "kw_float", "pos_tensor"])
def test_v2_inferred_separate_cfg_accepts_single_call_when_disabled(mode):
  """Inferred False accepts one call per advancing timestep (keyword/positional/float)."""
  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    context = _cfg_inferred_context(transformer)
    assert context.cache_config.enable_separate_cfg is False
    with torch.no_grad():
      for t_value in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        _run_cfg_pass(transformer, t_value, mode=mode)
    assert context.transformer_executed_steps == 6
    assert context.executed_steps == 6
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_inferred_separate_cfg_accepts_pairs_when_enabled():
  """Inferred True accepts matched pairs, including consecutive steps sharing a value."""
  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=True)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    context = _cfg_inferred_context(transformer)
    assert context.cache_config.enable_separate_cfg is True
    with torch.no_grad():
      for index, t_value in enumerate((1.0, 1.0, 0.9, 0.9, 0.5, 0.5, 0.5, 0.5)):
        _run_cfg_pass(transformer, t_value, scale=1.0 + 0.05 * (index // 2))
    assert context.transformer_executed_steps == 8
    assert context.executed_steps == 4
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize(
  "has_separate_cfg,sequence",
  [
    (False, [0.5, 0.5, 0.5, 0.9]),
    (True, [0.5, 0.5, 0.5, 0.9]),
    (True, [0.5, 0.5, 0.5, 0.4, 0.4, 0.3, 0.3]),
    (False, [0.5, 0.5, 0.5, 0.4, 0.3]),
  ],
)
def test_v2_inferred_separate_cfg_marks_non_step_timestep_runs_untrusted(
  has_separate_cfg,
  sequence,
):
  """Runs repeating a timestep three or more times never trigger a cadence error on close."""
  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=has_separate_cfg)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    with torch.no_grad():
      for t_value in sequence:
        _run_cfg_pass(transformer, t_value)
    assert _cfg_context(transformer).transformer_executed_steps == len(sequence)
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("bad_timestep", [None, "empty", "nan", "large"])
def test_v2_inferred_separate_cfg_skips_unobservable_timesteps(bad_timestep):
  """Untrackable timestep values reset tracking instead of producing false positives."""
  if bad_timestep is None:
    ts = None
  elif bad_timestep == "empty":
    ts = torch.tensor([])
  elif bad_timestep == "nan":
    ts = torch.tensor([float("nan")])
  else:
    ts = torch.zeros(300)

  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    with torch.no_grad():
      for _ in range(3):
        _run_cfg_pass(transformer, ts)
    assert _cfg_context(transformer).transformer_executed_steps == 3
    # The first run right after an untracked gap is untrusted; the next clean run is checked.
    with torch.no_grad():
      _run_cfg_pass(transformer, 0.95)
      _run_cfg_pass(transformer, 1.0)
      _run_cfg_pass(transformer, 1.0, scale=1.3)
    with pytest.raises(RuntimeError, match=re.escape("Set enable_separate_cfg=True")):
      with torch.no_grad():
        _run_cfg_pass(transformer, 0.9)
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_inferred_separate_cfg_ignores_non_timestep_parameter_name():
  """A timestep passed as `t` is not tracked and never causes false positives."""
  transformer = _ToyTParamTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    with torch.no_grad():
      for t_value in (1.0, 1.0, 0.9):
        transformer(torch.ones(1, 6, 4), t=torch.tensor([t_value]))
    assert _cfg_context(transformer).transformer_executed_steps == 3
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_explicit_separate_cfg_is_never_second_guessed():
  """Explicit True/False via direct, refresh or ParamsModifier is untouched; unchanged reuse stays
  inferred."""
  transformer = _ToyTimestepTransformer()
  explicit_true_cfg = _cfg_cadence_config(enable_separate_cfg=True)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(adapter, cache_config=explicit_true_cfg)
    context = _cfg_context(transformer)
    assert context.cache_config.enable_separate_cfg is True
    assert getattr(context.cache_config, "_separate_cfg_explicit", None) is True
    with torch.no_grad():
      for t_value in (1.0, 0.9, 0.8):
        _run_cfg_pass(transformer, t_value)
  finally:
    cache_dit.disable_cache(adapter)

  explicit_false_cfg = _cfg_cadence_config(enable_separate_cfg=False)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=True)
  try:
    cache_dit.enable_cache(adapter, cache_config=explicit_false_cfg)
    context = _cfg_context(transformer)
    assert context.cache_config.enable_separate_cfg is False
    assert getattr(context.cache_config, "_separate_cfg_explicit", None) is True
    with torch.no_grad():
      for t_value in (1.0, 1.0, 0.9, 0.9, 2.0, 2.0, 2.0, 2.0):
        _run_cfg_pass(transformer, t_value)
  finally:
    cache_dit.disable_cache(adapter)

  inferred_adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(inferred_adapter, cache_config=_cfg_cadence_config())
    with torch.no_grad():
      _run_cfg_pass(transformer, 0.8)
    cache_dit.refresh_context(transformer, enable_separate_cfg=True)
    refreshed = _cfg_context(transformer)
    assert refreshed.cache_config.enable_separate_cfg is True
    assert getattr(refreshed.cache_config, "_separate_cfg_explicit", None) is True
    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0)
      _run_cfg_pass(transformer, 0.9)
  finally:
    cache_dit.disable_cache(inferred_adapter)

  inferred_true = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=True)
  try:
    cache_dit.enable_cache(inferred_true, cache_config=_cfg_cadence_config())
    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0)
      _run_cfg_pass(transformer, 1.0, scale=1.3)
    cache_dit.refresh_context(
      transformer,
      cache_config=DBCacheConfig().reset(enable_separate_cfg=False),
    )
    refreshed = _cfg_context(transformer)
    assert refreshed.cache_config.enable_separate_cfg is False
    assert getattr(refreshed.cache_config, "_separate_cfg_explicit", None) is True
    with torch.no_grad():
      _run_cfg_pass(transformer, 0.9)
      _run_cfg_pass(transformer, 0.9, scale=1.2)
  finally:
    cache_dit.disable_cache(inferred_true)

  from cache_dit import ParamsModifier

  modifier_adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=True)
  try:
    cache_dit.enable_cache(
      modifier_adapter,
      cache_config=_cfg_cadence_config(enable_separate_cfg=True),
      params_modifiers=[
        ParamsModifier(cache_config=DBCacheConfig().reset(enable_separate_cfg=False))
      ],
    )
    modified = _cfg_context(transformer)
    assert modified.cache_config.enable_separate_cfg is False
    assert getattr(modified.cache_config, "_separate_cfg_explicit", None) is True
    with torch.no_grad():
      for t_value in (1.0, 1.0, 0.9, 0.9, 2.0, 2.0, 2.0, 2.0):
        _run_cfg_pass(transformer, t_value)
  finally:
    cache_dit.disable_cache(modifier_adapter)

  shared_config = _cfg_cadence_config()
  first = _ToyTimestepTransformer()
  first_adapter = _adapter(first, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(first_adapter, cache_config=shared_config)
  finally:
    cache_dit.disable_cache(first_adapter)

  second = _ToyTimestepTransformer()
  second_adapter = _adapter(second, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(second_adapter, cache_config=shared_config)
    with torch.no_grad():
      _run_cfg_pass(second, 1.0)
      _run_cfg_pass(second, 1.0, scale=1.4)
    with pytest.raises(RuntimeError,
                       match=re.escape("Set enable_separate_cfg=True")), torch.no_grad():
      _run_cfg_pass(second, 0.8)
  finally:
    cache_dit.disable_cache(second_adapter)


def test_v2_inferred_separate_cfg_aux_interruptions_do_not_false_positive():
  """Auxiliary passes mark open/adjacent runs untrusted without blinding later runs."""
  contract = V2Contract(auxiliary_inputs=frozenset({"aux_hint"}))
  cases = [
    ([(1.0, False), (1.0, True), (1.0, False), (0.9, False)], [1, 1, 2, 3]),
    ([(1.2, False), (1.2, True), (1.0, False), (0.9, False)], [1, 1, 2, 3]),
  ]
  for passes, expected_steps in cases:
    transformer = _ToyTimestepTransformer()
    adapter = _adapter(transformer,
                       ForwardPattern.Pattern_3,
                       has_separate_cfg=True,
                       v2_contract=contract)
    try:
      cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
      context = _cfg_inferred_context(transformer)
      for (t_value, is_aux), expected_t_steps in zip(passes, expected_steps):
        with torch.no_grad():
          _run_cfg_pass(transformer, t_value, aux_hint=True if is_aux else None)
        assert context.transformer_executed_steps == expected_t_steps
    finally:
      cache_dit.disable_cache(adapter)


def test_v2_inferred_separate_cfg_recovers_detection_after_aux_gap():
  """Persistent single-call cadence after one aux gap still raises one step later."""
  contract = V2Contract(auxiliary_inputs=frozenset({"aux_hint"}))
  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer,
                     ForwardPattern.Pattern_3,
                     has_separate_cfg=True,
                     v2_contract=contract)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    context = _cfg_inferred_context(transformer)
    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0, aux_hint=True)
      _run_cfg_pass(transformer, 1.0)
      _run_cfg_pass(transformer, 0.9)
    assert context.transformer_executed_steps == 2
    with pytest.raises(RuntimeError,
                       match=re.escape("Set enable_separate_cfg=False")), torch.no_grad():
      _run_cfg_pass(transformer, 0.8)
    assert context.transformer_executed_steps == 2
    _assert_v2_all_passes_closed(transformer)
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_inferred_separate_cfg_kv_interruption_does_not_false_positive():
  """KV-mode passes sit outside nominal cadence tracking and never split-trigger Case A."""
  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=True)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0)
      _run_cfg_pass(transformer, 1.0, kv_cache_mode="extract")
      _run_cfg_pass(transformer, 0.9)
      _run_cfg_pass(transformer, 0.8)
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_inferred_separate_cfg_still_checks_force_compute_passes():
  """Non-auxiliary force_compute passes still advance steps and participate in tracking."""
  contract = V2Contract(force_compute_inputs=frozenset({"force_hint"}))
  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer,
                     ForwardPattern.Pattern_3,
                     has_separate_cfg=False,
                     v2_contract=contract)
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0, force_hint=True)
      _run_cfg_pass(transformer, 1.0, force_hint=True, scale=1.3)
    with pytest.raises(RuntimeError,
                       match=re.escape("Set enable_separate_cfg=True")), torch.no_grad():
      _run_cfg_pass(transformer, 0.9, force_hint=True)
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_auto_inferred_separate_cfg_guard_applies_to_auto_v2():
  """`enable_cache(..., auto=True)` (default v2) applies the inferred CFG cadence guard."""

  class Block(nn.Module):

    def forward(self, hidden_states, *args, **kwargs):
      return hidden_states * 0.9 + 0.01

  class TinyTransformer(nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = nn.ModuleList([Block() for _ in range(4)])

    def forward(self, hidden_states, timestep=None, encoder_hidden_states=None, return_dict=False):
      hidden = hidden_states
      for block in self.transformer_blocks:
        hidden = block(hidden_states=hidden)
      return hidden

  class CustomSeqCfgTinyPipeline:

    def __init__(self):
      self.transformer = TinyTransformer()

    def __call__(self, steps=3):
      out = None
      for i in range(steps):
        t = torch.tensor([1.0 - 0.1 * i], dtype=torch.float32)
        h = torch.full((1, 8, 16), 0.5 + 0.1 * i, dtype=torch.float32)
        self.transformer(
          hidden_states=h,
          timestep=t,
          encoder_hidden_states=torch.zeros(1, 4, 8),
        )
        out = self.transformer(
          hidden_states=h,
          timestep=t,
          encoder_hidden_states=torch.ones(1, 4, 8),
        )
      return out

  pipe = CustomSeqCfgTinyPipeline()
  try:
    cache_dit.enable_cache(
      pipe,
      cache_config=DBCacheConfig(
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        max_warmup_steps=1,
        max_cached_steps=-1,
        residual_diff_threshold=1e9,
      ),
      auto=True,
    )
    with pytest.raises(RuntimeError, match=re.escape("Set enable_separate_cfg=True")):
      with torch.no_grad():
        pipe(steps=3)
  finally:
    cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("fragment_kind", ["refresh", "params_modifier"])
def test_v2_reused_inferred_config_fragment_keeps_guard_enabled(fragment_kind):
  """Passing an unchanged inferred config as a fragment must not mark it explicit.

  :param fragment_kind: Fragment delivery path, either `refresh` or `params_modifier`.
  """
  inferred_cfg = _cfg_cadence_config()
  first = _ToyTimestepTransformer()
  first_adapter = _adapter(first, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(first_adapter, cache_config=inferred_cfg)
    assert inferred_cfg.enable_separate_cfg is False
  finally:
    cache_dit.disable_cache(first_adapter)
  assert getattr(inferred_cfg, "_separate_cfg_explicit", None) is False
  assert getattr(inferred_cfg, "_separate_cfg_inferred", None) is False

  transformer = _ToyTimestepTransformer()
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    if fragment_kind == "refresh":
      cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config(enable_separate_cfg=True))
      cache_dit.refresh_context(transformer, cache_config=inferred_cfg)
    else:
      from cache_dit import ParamsModifier

      cache_dit.enable_cache(
        adapter,
        cache_config=_cfg_cadence_config(enable_separate_cfg=True),
        params_modifiers=[ParamsModifier(cache_config=inferred_cfg)],
      )
    context = _cfg_inferred_context(transformer)
    assert context.cache_config.enable_separate_cfg is False
    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0)
      _run_cfg_pass(transformer, 1.0, scale=1.3)
    with pytest.raises(RuntimeError,
                       match=re.escape("Set enable_separate_cfg=True")), torch.no_grad():
      _run_cfg_pass(transformer, 0.9)
    _assert_v2_all_passes_closed(transformer)
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_reused_inferred_config_explicit_change_is_respected():
  """Explicitly changing a reused config after inference disables guard; resetting to None restores
  it."""
  config = _cfg_cadence_config()
  first = _ToyTimestepTransformer()
  first_adapter = _adapter(first, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(first_adapter, cache_config=config)
    assert config.enable_separate_cfg is False
  finally:
    cache_dit.disable_cache(first_adapter)
  assert getattr(config, "_separate_cfg_explicit", None) is False
  assert getattr(config, "_separate_cfg_inferred", None) is False

  config.update(enable_separate_cfg=True)
  transformer = _ToyTimestepTransformer()
  explicit_adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(explicit_adapter, cache_config=config)
    context = _cfg_context(transformer)
    assert context.cache_config.enable_separate_cfg is True
    assert getattr(context.cache_config, "_separate_cfg_explicit", None) is True
    with torch.no_grad():
      for t_value in (1.0, 0.9, 0.8):
        _run_cfg_pass(transformer, t_value)
  finally:
    cache_dit.disable_cache(explicit_adapter)

  # `BasicCacheConfig.update` ignores None fields, so clear back to inference via attribute set.
  config.enable_separate_cfg = None
  assert config.enable_separate_cfg is None
  inferred_adapter = _adapter(transformer, ForwardPattern.Pattern_3, has_separate_cfg=False)
  try:
    cache_dit.enable_cache(inferred_adapter, cache_config=config)
    context = _cfg_inferred_context(transformer)
    assert context.cache_config.enable_separate_cfg is False
    with torch.no_grad():
      _run_cfg_pass(transformer, 1.0)
      _run_cfg_pass(transformer, 1.0, scale=1.3)
    with pytest.raises(RuntimeError,
                       match=re.escape("Set enable_separate_cfg=True")), torch.no_grad():
      _run_cfg_pass(transformer, 0.9)
  finally:
    cache_dit.disable_cache(inferred_adapter)


def test_v2_multi_coordinator_finish_error_aborts_all_coordinators():
  """A cadence error in one stack's finish() closes and rolls back all sibling coordinators."""
  transformer = _ToyDualTimestepTransformer()
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=[transformer.transformer_blocks, transformer.single_transformer_blocks],
    blocks_name=["transformer_blocks", "single_transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_3, ForwardPattern.Pattern_3],
    has_separate_cfg=True,
  )
  try:
    cache_dit.enable_cache(adapter, cache_config=_cfg_cadence_config())
    installer = transformer._cache_dit_v2_installer
    assert len(installer.coordinators) == 2
    assert len(transformer._context_names) == 2
    hidden = torch.ones(1, 6, 4, dtype=torch.float32)
    with torch.no_grad():
      transformer(hidden_states=hidden, timestep=torch.tensor([1.0]))
    with pytest.raises(RuntimeError, match=re.escape("Set enable_separate_cfg=False")):
      with torch.no_grad():
        transformer(hidden_states=hidden, timestep=torch.tensor([0.9]))
    assert all(c.cursor.active is False and c._pass_snapshot is None
               for c in installer.coordinators)
    _assert_v2_all_passes_closed(transformer)
    for name in transformer._context_names:
      assert transformer._context_manager.get_context(name).transformer_executed_steps == 1
    with torch.no_grad():
      out = transformer(hidden_states=hidden, timestep=torch.tensor([0.8]))
    assert torch.isfinite(out).all()
    _assert_v2_all_passes_closed(transformer)
  finally:
    cache_dit.disable_cache(adapter)


def _pending_v2_transformer(pattern=ForwardPattern.Pattern_3):
  transformer = _ToyTransformer(pattern)
  adapter = _adapter(transformer, pattern)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  return transformer, adapter, transformer._cache_dit_v2_installer


def _record_method_calls(target, name, calls):
  """Spy on ``target.<name>`` so every call appends ``name`` to ``calls``; returns its restorer."""
  original = getattr(target, name)

  def spy(*args, **kwargs):
    calls.append(name)
    return original(*args, **kwargs)

  setattr(target, name, spy)

  def restore():
    delattr(target, name)

  return restore


def _hook_identities(transformer):
  pre_hooks = {key: id(hook) for key, hook in transformer._forward_pre_hooks.items()}
  post_hooks = {key: id(hook) for key, hook in transformer._forward_hooks.items()}
  return pre_hooks, post_hooks, set(transformer._forward_hooks_always_called)


def _raising_block_forward(transformer, error):
  """Make ``transformer`` blocks[1] raise ``error`` until the returned restorer runs."""
  block = transformer.transformer_blocks[1]
  original_forward = block.forward

  def raising_forward(*args, **kwargs):
    raise error("cache v2 suspension probe interrupted")

  block.forward = raising_forward

  def restore():
    block.forward = original_forward

  return restore


def test_v2_suspended_calibration_forwards_stay_pending_until_the_first_real_pass():
  pattern = ForwardPattern.Pattern_3
  transformer = _ToyTransformer(pattern)
  control = _ToyTransformer(pattern)
  adapter = _adapter(transformer, pattern)
  control_adapter = _adapter(control, pattern)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  cache_dit.enable_cache(control_adapter, cache_config=_config("v2"))
  try:
    installer = transformer._cache_dit_v2_installer
    coordinator = installer.coordinators[0]
    pre_hooks, post_hooks, always_called = _hook_identities(transformer)
    pre_handle_id = installer._pre_handle.id
    post_handle_id = installer._post_handle.id
    assert pre_handle_id in pre_hooks and post_handle_id in post_hooks

    calls: list[str] = []
    restorers = [
      _record_method_calls(installer, "install", calls),
      _record_method_calls(coordinator, "begin", calls),
      _record_method_calls(coordinator, "finish", calls),
      _record_method_calls(coordinator, "abort_pass", calls),
    ]
    try:
      with installer.suspend_calibration() as suspended:
        assert suspended is installer
        assert installer._calibration_local.depth == 1
        for _ in range(3):
          output = transformer(**_inputs(pattern))
          assert torch.isfinite(output).all()
          assert installer.installed is False
          assert installer.records == []
          assert not hasattr(transformer, "_cache_dit_v2_installed")
          assert installer._calibration_local.depth == 1
          assert installer._calibration_local.forward_suspended == []
          assert coordinator.cursor.active is False
          assert coordinator._pass_snapshot is None
          assert _cached_steps(transformer) == []
      assert calls == []
    finally:
      for restore in restorers:
        restore()

    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert _hook_identities(transformer) == (pre_hooks, post_hooks, always_called)
    assert installer._pre_handle.id == pre_handle_id
    assert installer._post_handle.id == post_handle_id
    assert installer.installed is False

    install_calls: list[str] = []
    restore = _record_method_calls(installer, "install", install_calls)
    try:
      outputs = [transformer(**_inputs(pattern)) for _ in range(5)]
    finally:
      restore()
    assert install_calls == ["install"]
    assert installer.installed is True
    assert transformer._cache_dit_v2_installed is True
    assert len(installer.records) == 4
    assert _hook_identities(transformer) == (pre_hooks, post_hooks, always_called)

    reference = [control(**_inputs(pattern)) for _ in range(5)]
    for actual, expected in zip(outputs, reference):
      assert torch.equal(actual, expected)
    calibrated = transformer._context_manager.get_context(transformer._context_names[0])
    reference_context = control._context_manager.get_context(control._context_names[0])
    assert _cached_steps(transformer) == _cached_steps(control) == [1, 2, 3, 4]
    assert calibrated.transformer_executed_steps == reference_context.transformer_executed_steps
    assert calibrated.accumulated_cached_steps == reference_context.accumulated_cached_steps
    control_installer = control._cache_dit_v2_installer
    assert len(installer.records) == len(control_installer.records)
    assert (installer._instrumentation_record.installer_generation ==
            control_installer._instrumentation_record.installer_generation == 1)
    assert coordinator.cursor.active is False
    assert control_installer.coordinators[0].cursor.active is False
  finally:
    cache_dit.disable_cache(adapter)
    cache_dit.disable_cache(control_adapter)


def test_v2_nested_suspension_contexts_restore_depth_and_allow_nested_roots():
  pattern = ForwardPattern.Pattern_3
  transformer, adapter, installer = _pending_v2_transformer(pattern)
  try:
    assert getattr(installer._calibration_local, "depth", 0) == 0
    with installer.suspend_calibration():
      with installer.suspend_calibration():
        assert installer._calibration_local.depth == 2
        assert torch.isfinite(transformer(**_inputs(pattern))).all()
        assert installer._calibration_local.depth == 2
        assert installer._calibration_local.forward_suspended == []
        assert installer.installed is False
      assert installer._calibration_local.depth == 1
      assert installer._calibration_local.forward_suspended == []
    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False

    observed: list[list[bool]] = []

    def nested_root(module, args, kwargs):
      observed.append(list(installer._calibration_local.forward_suspended))
      if len(observed) == 1:
        module(**_inputs(pattern))
      return None

    handle = transformer.register_forward_pre_hook(nested_root, with_kwargs=True)
    try:
      with installer.suspend_calibration():
        assert torch.isfinite(transformer(**_inputs(pattern))).all()
    finally:
      handle.remove()
    assert observed == [[True], [True, True]]
    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False
    assert torch.isfinite(transformer(**_inputs(pattern))).all()
    assert installer.installed is True
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_post_forward_without_pre_forward_at_depth_zero_keeps_the_abort_path(caplog):
  transformer, adapter, installer = _pending_v2_transformer()
  try:
    coordinator = installer.coordinators[0]
    assert not hasattr(installer._calibration_local, "forward_suspended")
    calls: list[str] = []
    restorers = [
      _record_method_calls(coordinator, "begin", calls),
      _record_method_calls(coordinator, "finish", calls),
      _record_method_calls(coordinator, "abort_pass", calls),
    ]
    try:
      caplog.clear()
      with caplog.at_level(logging.WARNING):
        installer._post_forward(transformer, (), None)
    finally:
      for restore in restorers:
        restore()
    assert calls == ["abort_pass"]
    assert not hasattr(installer._calibration_local, "forward_suspended")
    assert coordinator.cursor.active is False
    assert coordinator._pass_snapshot is None
    assert installer.installed is False
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []
  finally:
    cache_dit.disable_cache(adapter)


def _register_arming_root_pre_hook(transformer):
  """Register before ``enable_cache`` a root pre-hook that raises only while ``state['on']``."""
  state = {"on": False, "raised": 0}

  def earlier_root_pre_hook(module, args, kwargs):
    if state["on"]:
      state["raised"] += 1
      raise RuntimeError("earlier root pre-hook failed")
    return None

  handle = transformer.register_forward_pre_hook(earlier_root_pre_hook, with_kwargs=True)
  return handle, state


def test_v2_suspended_empty_stack_post_after_an_earlier_pre_hook_failure_skips_abort():
  pattern = ForwardPattern.Pattern_3
  transformer = _ToyTransformer(pattern)
  adapter = _adapter(transformer, pattern)
  earlier_handle, armed = _register_arming_root_pre_hook(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  try:
    installer = transformer._cache_dit_v2_installer
    coordinator = installer.coordinators[0]
    calls: list[str] = []
    restorers = [
      _record_method_calls(installer, "install", calls),
      _record_method_calls(coordinator, "begin", calls),
      _record_method_calls(coordinator, "finish", calls),
      _record_method_calls(coordinator, "abort_pass", calls),
    ]
    try:
      with installer.suspend_calibration():
        assert torch.isfinite(transformer(**_inputs(pattern))).all()
        armed["on"] = True
        with pytest.raises(RuntimeError, match="earlier root pre-hook failed"):
          transformer(**_inputs(pattern))
        armed["on"] = False
        assert calls == []
        assert installer._calibration_local.depth == 1
        assert installer._calibration_local.forward_suspended == []
        assert coordinator.cursor.active is False
        assert coordinator._pass_snapshot is None
      assert calls == []
    finally:
      for restore in restorers:
        restore()
    assert armed["raised"] == 1
    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False
    assert _cached_steps(transformer) == []
    earlier_handle.remove()
    assert torch.isfinite(transformer(**_inputs(pattern))).all()
    assert installer.installed is True
  finally:
    earlier_handle.remove()
    cache_dit.disable_cache(adapter)


def test_v2_suspended_nested_pre_hook_failure_still_skips_finish_and_stats(monkeypatch, caplog):
  pattern = ForwardPattern.Pattern_3
  transformer = _ToyTransformer(pattern)
  adapter = _adapter(transformer, pattern)
  earlier_handle, armed = _register_arming_root_pre_hook(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  try:
    from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter

    installer = transformer._cache_dit_v2_installer
    coordinator = installer.coordinators[0]
    calls: list[str] = []

    def record_stats_hooks(cls, block_adapter):
      calls.append("apply_stats_hooks")

    def record_zero_cache(cls, block_adapter, context_manager, only_when_run_finished=False):
      calls.append("warn_zero_cache")

    monkeypatch.setattr(CachedAdapter, "apply_stats_hooks", classmethod(record_stats_hooks))
    monkeypatch.setattr(CachedAdapter, "_warn_zero_cache", classmethod(record_zero_cache))
    restorers = [
      _record_method_calls(installer, "install", calls),
      _record_method_calls(coordinator, "begin", calls),
      _record_method_calls(coordinator, "finish", calls),
      _record_method_calls(coordinator, "abort_pass", calls),
    ]
    nested = {"done": False, "error": None}

    def nested_root_call(module, args, kwargs):
      if nested["done"]:
        return None
      nested["done"] = True
      armed["on"] = True
      try:
        transformer(**_inputs(pattern))
      except RuntimeError as error:
        nested["error"] = str(error)
      finally:
        armed["on"] = False
      return None

    block = transformer.transformer_blocks[0]
    block_handle = block.register_forward_pre_hook(nested_root_call, with_kwargs=True)
    try:
      caplog.clear()
      with installer.suspend_calibration():
        with caplog.at_level(logging.WARNING):
          assert torch.isfinite(transformer(**_inputs(pattern))).all()
        assert calls == []
        assert installer._calibration_local.depth == 1
        assert installer._calibration_local.forward_suspended == []
      assert calls == []
    finally:
      block_handle.remove()
      for restore in restorers:
        restore()
    assert nested == {"done": True, "error": "earlier root pre-hook failed"}
    assert armed["raised"] == 1
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []
    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False
    earlier_handle.remove()
    assert torch.isfinite(transformer(**_inputs(pattern))).all()
    assert installer.installed is True
    assert torch.isfinite(transformer(**_inputs(pattern))).all()
    assert _cached_steps(transformer) == [1]
  finally:
    earlier_handle.remove()
    cache_dit.disable_cache(adapter)


def test_v2_swallowed_suspended_forward_error_leaves_the_installer_clean():
  pattern = ForwardPattern.Pattern_3
  transformer, adapter, installer = _pending_v2_transformer(pattern)
  try:
    coordinator = installer.coordinators[0]
    restore_block = _raising_block_forward(transformer, RuntimeError)
    calls: list[str] = []
    restorers = [
      _record_method_calls(coordinator, "begin", calls),
      _record_method_calls(coordinator, "finish", calls),
      _record_method_calls(coordinator, "abort_pass", calls),
    ]
    try:
      with installer.suspend_calibration():
        with pytest.raises(RuntimeError, match="cache v2 suspension probe interrupted"):
          transformer(**_inputs(pattern))
        assert calls == []
        assert installer._calibration_local.depth == 1
        assert installer._calibration_local.forward_suspended == []
        assert coordinator.cursor.active is False
    finally:
      for restore in restorers:
        restore()
      restore_block()
    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False
    assert _cached_steps(transformer) == []
    assert torch.isfinite(transformer(**_inputs(pattern))).all()
    assert installer.installed is True
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_v2_propagated_suspended_base_exception_keeps_the_next_real_pass_valid(error):
  pattern = ForwardPattern.Pattern_3
  transformer, adapter, installer = _pending_v2_transformer(pattern)
  try:
    restore_block = _raising_block_forward(transformer, error)
    try:
      with pytest.raises(error, match="cache v2 suspension probe interrupted"):
        with installer.suspend_calibration():
          transformer(**_inputs(pattern))
    finally:
      restore_block()
    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False
    install_calls: list[str] = []
    restore = _record_method_calls(installer, "install", install_calls)
    try:
      assert torch.isfinite(transformer(**_inputs(pattern))).all()
      assert torch.isfinite(transformer(**_inputs(pattern))).all()
    finally:
      restore()
    assert install_calls == ["install"]
    assert installer.installed is True
    assert _cached_steps(transformer) == [1]
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_v2_swallowed_suspended_base_exception_raises_the_unclosed_error(error):
  pattern = ForwardPattern.Pattern_3
  transformer, adapter, installer = _pending_v2_transformer(pattern)
  try:
    restore_block = _raising_block_forward(transformer, error)
    try:
      with pytest.raises(RuntimeError, match="unclosed suspended forward") as excinfo:
        with installer.suspend_calibration():
          try:
            transformer(**_inputs(pattern))
          except error:
            pass
    finally:
      restore_block()
    assert "unclosed root-forward step" not in str(excinfo.value)
    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False
    assert torch.isfinite(transformer(**_inputs(pattern))).all()
    assert installer.installed is True
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_real_forward_rejects_a_leaked_suspended_marker():
  pattern = ForwardPattern.Pattern_3
  transformer, adapter, installer = _pending_v2_transformer(pattern)
  try:
    installer._suspended_markers().append(True)
    with pytest.raises(RuntimeError, match="suspended calibration forward"):
      installer.install()
    assert installer.installed is False
    assert installer._calibration_local.forward_suspended == [True]
    with pytest.raises(RuntimeError, match="suspended calibration forward"):
      transformer(**_inputs(pattern))
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False
    assert _cached_steps(transformer) == []
    assert torch.isfinite(transformer(**_inputs(pattern))).all()
    assert installer.installed is True
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_suspension_is_isolated_between_installers():
  pattern = ForwardPattern.Pattern_3
  first = _ToyTransformer(pattern)
  second = _ToyTransformer(pattern)
  first_adapter = _adapter(first, pattern)
  second_adapter = _adapter(second, pattern)
  cache_dit.enable_cache(first_adapter, cache_config=_config("v2"))
  cache_dit.enable_cache(second_adapter, cache_config=_config("v2"))
  try:
    first_installer = first._cache_dit_v2_installer
    second_installer = second._cache_dit_v2_installer
    with first_installer.suspend_calibration():
      first(**_inputs(pattern))
      assert first_installer.installed is False
      assert first_installer._calibration_local.depth == 1
      second(**_inputs(pattern))
      assert second_installer.installed is True
      second(**_inputs(pattern))
      assert _cached_steps(second) == [1]
      assert getattr(second_installer._calibration_local, "depth", 0) == 0
      assert second_installer._calibration_local.forward_suspended == []
      assert first_installer._calibration_local.depth == 1
      assert _cached_steps(first) == []
    assert first_installer._calibration_local.depth == 0
    assert first_installer.installed is False
    first(**_inputs(pattern))
    assert first_installer.installed is True
  finally:
    cache_dit.disable_cache(first_adapter)
    cache_dit.disable_cache(second_adapter)


def test_v2_suspension_depth_and_markers_are_thread_local():
  pattern = ForwardPattern.Pattern_3
  transformer, adapter, installer = _pending_v2_transformer(pattern)
  try:
    block = transformer.transformer_blocks[1]
    original_forward = block.forward
    blocking_thread = threading.get_ident()
    reached = threading.Event()
    release = threading.Event()
    worker_state: dict[str, object] = {}
    main_stacks: list[list[bool]] = []

    def blocking_forward(*args, **kwargs):
      if threading.get_ident() == blocking_thread:
        reached.set()
        assert release.wait(30.0)
        main_stacks.append(list(installer._calibration_local.forward_suspended))
      return original_forward(*args, **kwargs)

    def worker():
      try:
        assert reached.wait(30.0)
        worker_state["depth_before"] = getattr(installer._calibration_local, "depth", 0)
        worker_state["stack_before"] = getattr(installer._calibration_local, "forward_suspended",
                                               None)
        with installer.suspend_calibration():
          worker_state["depth_inside"] = installer._calibration_local.depth
          output = transformer(**_inputs(pattern))
          worker_state["finite"] = bool(torch.isfinite(output).all())
          worker_state["stack_inside"] = list(installer._calibration_local.forward_suspended)
        worker_state["depth_after"] = installer._calibration_local.depth
        worker_state["stack_after"] = list(installer._calibration_local.forward_suspended)
      except BaseException as error:
        worker_state["error"] = repr(error)
      finally:
        release.set()

    block.forward = blocking_forward
    thread = threading.Thread(target=worker, name="cache-v2-suspension-worker")
    thread.start()
    try:
      with installer.suspend_calibration():
        assert torch.isfinite(transformer(**_inputs(pattern))).all()
        assert installer._calibration_local.depth == 1
        assert installer._calibration_local.forward_suspended == []
    finally:
      thread.join(timeout=30.0)
      block.forward = original_forward

    assert not thread.is_alive()
    assert "error" not in worker_state, worker_state.get("error")
    assert main_stacks == [[True]]
    assert worker_state["depth_before"] == 0
    assert worker_state["stack_before"] is None
    assert worker_state["depth_inside"] == 1
    assert worker_state["finite"] is True
    assert worker_state["stack_inside"] == []
    assert worker_state["depth_after"] == 0
    assert worker_state["stack_after"] == []
    assert installer._calibration_local.depth == 0
    assert installer._calibration_local.forward_suspended == []
    assert installer.installed is False
    assert _cached_steps(transformer) == []
    assert torch.isfinite(transformer(**_inputs(pattern))).all()
    assert installer.installed is True
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_suspension_depth_underflow_raises_runtime_error():
  """A negative suspension depth is an explicit runtime error, not an assert."""

  pattern = ForwardPattern.Pattern_3
  transformer, adapter, installer = _pending_v2_transformer(pattern)
  try:
    local = installer._calibration_local
    local.depth = 0
    with pytest.raises(RuntimeError, match="suspension depth went negative") as exc:
      installer._end_suspension(local, -1, True)
    assert "previous depth -1" in str(exc.value)
    assert local.depth == -1
  finally:
    cache_dit.disable_cache(adapter)


def _install_no_fn_blocks_override(manager, spy=None):
  """Replicate xDiT PipeFusion's instance-level `manager.Fn_compute_blocks` override."""

  @torch.compiler.disable
  def no_fn_blocks(self):
    if spy is not None:
      spy["calls"] += 1
    return 0

  manager.Fn_compute_blocks = MethodType(no_fn_blocks, manager)
  return manager


def test_v2_rejects_downstream_instance_fn_compute_blocks_override():
  """XDiT PipeFusion overrides `manager.Fn_compute_blocks` after `enable_cache`; v2 fails closed."""

  pattern = ForwardPattern.Pattern_3
  transformer = _ToyTransformer(pattern)
  adapter = _adapter(transformer, pattern)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  manager = transformer._context_manager
  assert "Fn_compute_blocks" not in vars(manager)
  _install_no_fn_blocks_override(manager)
  assert "Fn_compute_blocks" in vars(manager)
  try:
    try:
      transformer(**_inputs(pattern))
    except ValueError as error:
      message = str(error)
      assert "Fn_compute_blocks" in message
      assert "v2" in message
      assert "v1" in message
      assert "mode='v1'" in message
    else:
      # The old behavior is the silent mismatch: the override returns 0 (xDiT logs F0) but v2
      # keeps dispatching the Fn block from `cache_config.Fn_compute_blocks`.
      transformer(**_inputs(pattern))
      raise AssertionError(
        "cache v2 silently accepted the Fn_compute_blocks override: "
        f"block compute calls={[b.compute_calls for b in transformer.transformer_blocks]}, "
        f"cached steps={_cached_steps(transformer)}")
    with pytest.raises(ValueError, match="Fn_compute_blocks"):
      transformer(**_inputs(pattern))
    assert [block.compute_calls for block in transformer.transformer_blocks] == [0, 0, 0, 0]
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_fn_override_guard_fires_before_any_block_dispatch():
  """The guard raises before any block executes and keeps failing closed on retry."""

  pattern = ForwardPattern.Pattern_3
  transformer = _ToyTransformer(pattern)
  adapter = _adapter(transformer, pattern)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  _install_no_fn_blocks_override(transformer._context_manager)
  try:
    for _ in range(2):
      with pytest.raises(ValueError, match="mode='v1'"):
        transformer(**_inputs(pattern))
    assert [block.compute_calls for block in transformer.transformer_blocks] == [0, 0, 0, 0]
    assert _cached_steps(transformer) == []
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("static_mask", [False, True])
def test_v1_instance_fn_compute_blocks_override_still_works(static_mask):
  """The v1 private `Fn_compute_blocks()` contract keeps honoring downstream overrides."""

  pattern = ForwardPattern.Pattern_3
  transformer = _ToyTransformer(pattern)
  adapter = _adapter(transformer, pattern)
  config = _config("v1")
  if static_mask:
    config.steps_computation_policy = "static"
    config.steps_computation_mask = [1, 1, 0, 1]
  cache_dit.enable_cache(adapter, cache_config=config)
  manager = transformer._context_manager
  spy = {"calls": 0}
  _install_no_fn_blocks_override(manager, spy)
  try:
    outputs = [transformer(**_inputs(pattern)) for _ in range(4)]
    assert spy["calls"] > 0
    assert all(bool(torch.isfinite(output).all()) for output in outputs)
    assert tuple(outputs[-1].shape) == (1, 6, 4)
    calls = [block.compute_calls for block in transformer.transformer_blocks]
    if static_mask:
      # Mask steps 0, 1 and 3 compute every block; cached step 2 skips every block because the
      # override makes Fn=0 (xDiT PipeFusion static stage reuse).
      assert calls == [3, 3, 3, 3]
      assert _cached_steps(transformer) == [2]
    else:
      # Only the warmup step computes; cached steps skip the Fn prefix thanks to the override.
      assert calls == [1, 1, 1, 1]
      assert _cached_steps(transformer) == [1, 2, 3]
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_normal_without_override_keeps_hits_and_block_counts():
  """A normal v2 install never trips the guard and keeps its block schedule and cache hits."""

  pattern = ForwardPattern.Pattern_3
  transformer = _ToyTransformer(pattern)
  adapter = _adapter(transformer, pattern)
  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  assert "Fn_compute_blocks" not in vars(transformer._context_manager)
  try:
    for _ in range(4):
      assert bool(torch.isfinite(transformer(**_inputs(pattern))).all())
    assert [block.compute_calls for block in transformer.transformer_blocks] == [4, 1, 1, 1]
    assert _cached_steps(transformer) == [1, 2, 3]
    coordinator = _coordinator(transformer)
    assert coordinator.total_apply_cache_calls == 3
    assert coordinator.total_compute_calls < coordinator.total_dispatch_calls
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_normal_without_override_zero_cache_is_bit_exact():
  pattern = ForwardPattern.Pattern_3
  stock = _ToyTransformer(pattern)
  cached = _ToyTransformer(pattern)
  cached_adapter = _adapter(cached, pattern)
  cache_dit.enable_cache(cached_adapter, cache_config=_config("v2", max_cached_steps=0))
  try:
    for step in range(3):
      inputs = _inputs(pattern, scale=1.0 + 0.1 * step)
      assert torch.equal(cached(**inputs), stock(**inputs))
    assert _cached_steps(cached) == []
    assert [block.compute_calls for block in cached.transformer_blocks] == [3, 3, 3, 3]
  finally:
    cache_dit.disable_cache(cached_adapter)


def test_v2_fn_override_guard_keeps_compile_paths_working(_clean_dynamo):
  """The per-pass guard stays outside compiled block graphs and still fires after compile."""

  pattern = ForwardPattern.Pattern_3
  reference = _CompileProbeTransformer(pattern, block_cls=_CompiledReferenceBlock)
  compiled = _CompileProbeTransformer(pattern)
  reference_adapter = _adapter(reference, pattern)
  compiled_adapter = _adapter(compiled, pattern)
  config = _compile_probe_config(max_continuous_cached_steps=1)
  cache_dit.enable_cache(reference_adapter,
                         cache_config=_compile_probe_config(max_continuous_cached_steps=1))
  cache_dit.enable_cache(compiled_adapter, cache_config=config)
  _compile_probe_blocks(compiled)
  try:
    with torch._dynamo.config.patch(recompile_limit=8):
      for step in range(4):
        scale = 1.0 + 0.1 * step
        assert torch.equal(compiled(**_inputs(pattern, scale)),
                           reference(**_inputs(pattern, scale)))
    coordinator = _coordinator(compiled)
    assert coordinator.total_apply_cache_calls >= 1
    assert coordinator.total_compute_calls < coordinator.total_dispatch_calls
    _install_no_fn_blocks_override(compiled._context_manager)
    with pytest.raises(ValueError, match="mode='v1'"):
      compiled(**_inputs(pattern))
  finally:
    cache_dit.disable_cache(reference_adapter)
    cache_dit.disable_cache(compiled_adapter)


def test_v2_fn_override_guard_whole_module_compile(_clean_dynamo):
  """Whole-module compile keeps caching and the guard still runs in the Python pre-forward hook."""

  pattern = ForwardPattern.Pattern_3
  eager = _ToyTransformer(pattern)
  compiled = _ToyTransformer(pattern)
  eager_adapter = _adapter(eager, pattern)
  compiled_adapter = _adapter(compiled, pattern)
  cache_dit.enable_cache(eager_adapter, cache_config=_config("v2"))
  cache_dit.enable_cache(compiled_adapter, cache_config=_config("v2"))
  compiled_call = torch.compile(compiled, backend="eager", fullgraph=False)
  try:
    for _ in range(3):
      expected = eager(**_inputs(pattern))
      assert torch.equal(compiled_call(**_inputs(pattern)), expected)
    assert _coordinator(compiled).total_apply_cache_calls == 2
    _install_no_fn_blocks_override(compiled._context_manager)
    with pytest.raises(ValueError, match="mode='v1'"):
      compiled_call(**_inputs(pattern))
  finally:
    cache_dit.disable_cache(eager_adapter)
    cache_dit.disable_cache(compiled_adapter)


def test_v2_late_stack2_finish_error_rolls_back_stack1_atomically():
  """When stack 2 fails inside finish() after stack 1 already finished, stack 1 must roll back
  too."""
  from cache_dit.caching.cache_contexts.calibrators import TaylorSeerCalibratorConfig

  class _DualStackBlock(nn.Module):

    def __init__(self, idx, stack):
      super().__init__()
      self.idx = idx
      g = torch.Generator().manual_seed(100 * stack + idx)
      self.w = nn.Parameter(torch.randn(16, generator=g) * 0.2)
      self.b = nn.Parameter(torch.randn(16, generator=g) * 0.2)

    def forward(self, hidden_states, encoder_hidden_states=None, timestep=None):
      t = float(timestep.mean()) if torch.is_tensor(timestep) else 0.0
      cond = encoder_hidden_states.mean(dim=1, keepdim=True)
      h = hidden_states + 0.35 * torch.tanh(hidden_states * 0.7 + self.w +
                                            cond) + self.b * 0.1 + 0.02 * t
      return h, encoder_hidden_states * 0.99

  class _DualStackModel(nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = nn.ModuleList([_DualStackBlock(i, 0) for i in range(10)])
      self.single_transformer_blocks = nn.ModuleList([_DualStackBlock(i, 1) for i in range(10)])

    def forward(self,
                hidden_states,
                encoder_hidden_states=None,
                timestep=None,
                early_exit_stack2=False):
      h, e = hidden_states, encoder_hidden_states
      for b in self.transformer_blocks:
        h, e = b(hidden_states=h, encoder_hidden_states=e, timestep=timestep)
      for i, b in enumerate(self.single_transformer_blocks):
        h, e = b(hidden_states=h, encoder_hidden_states=e, timestep=timestep)
        if i == 1 and early_exit_stack2:
          break
      return h

  def _enable(m):
    cfg = DBCacheConfig(mode="v2",
                        Fn_compute_blocks=2,
                        Bn_compute_blocks=1,
                        max_warmup_steps=1,
                        residual_diff_threshold=0.4,
                        max_cached_steps=-1,
                        max_continuous_cached_steps=-1,
                        enable_separate_cfg=True,
                        num_inference_steps=None)
    adapter = BlockAdapter(
      transformer=m,
      blocks=[m.transformer_blocks, m.single_transformer_blocks],
      blocks_name=["transformer_blocks", "single_transformer_blocks"],
      forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
    )
    cache_dit.enable_cache(adapter,
                           cache_config=cfg,
                           calibrator_config=TaylorSeerCalibratorConfig(taylorseer_order=1))
    return adapter

  def _make():
    torch.manual_seed(0)
    m = _DualStackModel()
    return m, _enable(m)

  base_h = torch.randn(2, 12, 16, generator=torch.Generator().manual_seed(42)) * 0.5
  ec = torch.randn(2, 12, 16, generator=torch.Generator().manual_seed(43)) * 0.3 + 3.0
  eu = torch.randn(2, 12, 16, generator=torch.Generator().manual_seed(44)) * 0.3 - 3.0

  def _pair(k):
    h = base_h * (1.0 - 0.03 * k)
    t = torch.tensor([10.0 - 0.5 * k])
    return [(h, ec, t), (h, eu, t)]

  m_bug, ad_bug = _make()
  m_ref, ad_ref = _make()
  try:
    # Warm up so uncond branch becomes cacheable.
    for k in range(4):
      for h, e, t in _pair(k):
        with torch.no_grad():
          m_bug(h, e, t)
          m_ref(h, e, t)

    # On the failing pass: stack 1 completes finish(); stack 2 breaks right after Fn (index 1)
    # on a cache hit so no tail block runs and finish() raises after stack 1 committed.
    h_fail = base_h * 0.87
    t_fail = torch.tensor([8.0])
    with torch.no_grad():
      m_bug(h_fail, ec, t_fail)
      m_ref(h_fail, ec, t_fail)
      with pytest.raises(RuntimeError) as exc_info:
        m_bug(h_fail, eu, t_fail, early_exit_stack2=True)
    assert "cache hit" in str(exc_info.value) or "reconstructed Mn output" in str(
      exc_info.value), (f"unexpected error: {exc_info.value}")

    assert all(c.cursor.active is False and c._pass_snapshot is None
               for c in m_bug._cache_dit_v2_installer.coordinators)
    ctxs_bug = [m_bug._context_manager.get_context(n) for n in m_bug._context_names]
    assert ctxs_bug[0].transformer_executed_steps == ctxs_bug[1].transformer_executed_steps

    # Subsequent clean passes must stay bit-identical to a reference that never saw the failed pass.
    for k in range(5, 11):
      for h, e, t in _pair(k):
        with torch.no_grad():
          out_bug = m_bug(h, e, t)
          out_ref = m_ref(h, e, t)
        assert ctxs_bug[0].is_separate_cfg_step() == ctxs_bug[1].is_separate_cfg_step()
        assert torch.equal(
          out_bug, out_ref), (f"divergence {(out_bug - out_ref).abs().max().item()} on pass {k}")
  finally:
    cache_dit.disable_cache(ad_bug)
    cache_dit.disable_cache(ad_ref)


def test_v2_late_stack2_finish_error_restores_geometry_markers():
  """Rolling back after a sibling finish() error must also restore geometry markers."""
  from cache_dit.caching.cache_contexts.calibrators import TaylorSeerCalibratorConfig
  from cache_dit.caching.v2.contracts import V2Contract

  class _GeoBlock(nn.Module):

    def __init__(self, idx, stack):
      super().__init__()
      g = torch.Generator().manual_seed(100 * stack + idx)
      self.w = nn.Parameter(torch.randn(16, generator=g) * 0.2)
      self.b = nn.Parameter(torch.randn(16, generator=g) * 0.2)

    def forward(self, hidden_states, encoder_hidden_states=None, timestep=None):
      t = float(timestep.mean()) if torch.is_tensor(timestep) else 0.0
      cond = encoder_hidden_states.mean(dim=1, keepdim=True)
      h = hidden_states + 0.35 * torch.tanh(hidden_states * 0.7 + self.w +
                                            cond) + self.b * 0.1 + 0.02 * t
      return h, encoder_hidden_states * 0.99

  class _GeoModel(nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = nn.ModuleList([_GeoBlock(i, 0) for i in range(10)])
      self.single_transformer_blocks = nn.ModuleList([_GeoBlock(i, 1) for i in range(10)])

    def forward(self,
                hidden_states,
                encoder_hidden_states=None,
                timestep=None,
                coords=None,
                early_exit_stack2=False):
      h, e = hidden_states, encoder_hidden_states
      for b in self.transformer_blocks:
        h, e = b(hidden_states=h, encoder_hidden_states=e, timestep=timestep)
      for i, b in enumerate(self.single_transformer_blocks):
        h, e = b(hidden_states=h, encoder_hidden_states=e, timestep=timestep)
        if i == 1 and early_exit_stack2:
          break
      return h

  def _enable(m):
    cfg = DBCacheConfig(mode="v2",
                        Fn_compute_blocks=2,
                        Bn_compute_blocks=1,
                        max_warmup_steps=1,
                        residual_diff_threshold=1e6,
                        max_cached_steps=-1,
                        max_continuous_cached_steps=-1,
                        enable_separate_cfg=False,
                        num_inference_steps=None)
    adapter = BlockAdapter(
      transformer=m,
      blocks=[m.transformer_blocks, m.single_transformer_blocks],
      blocks_name=["transformer_blocks", "single_transformer_blocks"],
      forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_0],
      v2_contract=V2Contract(geometry_inputs=frozenset({"coords"})),
    )
    cache_dit.enable_cache(adapter,
                           cache_config=cfg,
                           calibrator_config=TaylorSeerCalibratorConfig(taylorseer_order=1))
    return adapter

  def _make():
    m = _GeoModel()
    return m, _enable(m)

  coords0 = torch.tensor([[10.0, 20.0]])
  coords_bad = torch.tensor([[999.0, 20.0]])
  base_h = torch.randn(2, 12, 16, generator=torch.Generator().manual_seed(42)) * 0.5
  ec = torch.randn(2, 12, 16, generator=torch.Generator().manual_seed(43)) * 0.3

  m_bug, ad_bug = _make()
  m_ref, ad_ref = _make()
  try:
    for k in range(5):
      h = base_h * (1.0 - 0.01 * k)
      t = torch.tensor([10.0 - 0.5 * k])
      with torch.no_grad():
        m_bug(h, ec, t, coords=coords0)
        m_ref(h, ec, t, coords=coords0)

    with torch.no_grad():
      with pytest.raises(RuntimeError):
        m_bug(base_h * 0.87, ec, torch.tensor([7.5]), coords=coords_bad, early_exit_stack2=True)

    installers_bug = m_bug._cache_dit_v2_installer.coordinators
    assert all(
      c.cursor.active is False and c._pass_snapshot is None and c._pass_coordinator_state is None
      for c in installers_bug)
    ctxs_bug = [m_bug._context_manager.get_context(n) for n in m_bug._context_names]
    ctxs_ref = [m_ref._context_manager.get_context(n) for n in m_ref._context_names]
    assert [c.cached_steps for c in ctxs_bug] == [c.cached_steps for c in ctxs_ref]

    # `total_forced_compute_passes` is a physical counter (never rolled back), so compare deltas
    # from the post-rollback baseline instead of absolute values against the never-failed reference.
    forced_base_bug = [c.total_forced_compute_passes for c in installers_bug]
    forced_base_ref = [
      c.total_forced_compute_passes for c in m_ref._cache_dit_v2_installer.coordinators
    ]
    for k in range(5, 12):
      h = base_h * (1.0 - 0.01 * k)
      t = torch.tensor([10.0 - 0.5 * k])
      with torch.no_grad():
        out_bug = m_bug(h, ec, t, coords=coords0)
        out_ref = m_ref(h, ec, t, coords=coords0)
      delta_bug = [
        c.total_forced_compute_passes - b for c, b in zip(installers_bug, forced_base_bug)
      ]
      delta_ref = [
        c.total_forced_compute_passes - b
        for c, b in zip(m_ref._cache_dit_v2_installer.coordinators, forced_base_ref)
      ]
      assert delta_bug == delta_ref, f"forced compute delta mismatch on pass {k}: {delta_bug} vs {delta_ref}"
      assert torch.equal(
        out_bug, out_ref), (f"divergence {(out_bug - out_ref).abs().max().item()} on pass {k}")
  finally:
    cache_dit.disable_cache(ad_bug)
    cache_dit.disable_cache(ad_ref)
