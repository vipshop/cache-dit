from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from diffusers import DiffusionPipeline

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern
from cache_dit.caching.cache_contexts.seacache_uitls import build_seacache_indicator
from cache_dit.caching.v2.contracts import V2Contract

_ANCHOR_PREFIX = "__seacache_anchor_"
_CURRENT_PREFIX = "__seacache_current_"


class _ToyBlock(torch.nn.Module):
  """Deterministic block whose scale depends on its stack position."""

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
    return hidden


class _ToyTransformer(torch.nn.Module):
  """Single-stack transformer that restarts its loop from the pass inputs."""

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


def _step_pipeline(transformer):
  """Build a tiny pipeline that runs one transformer pass per request step.

  The pipeline class is created per call so the per-call cache wrapper `enable_cache` installs on
  `__call__` never outlives the installation that owns it.
  """

  class _Pipeline(DiffusionPipeline):

    def __init__(self):
      self.transformer = transformer

    def __call__(self, hidden_states, num_inference_steps=8, **kwargs):
      output = None
      for _ in range(num_inference_steps):
        output = self.transformer(hidden_states=hidden_states, **kwargs)
      return output

  return _Pipeline()


def _adapter(transformer, pattern, contract=None, pipe=None):
  """Wire one stack of a tiny transformer into a normalized block adapter."""

  kwargs = {}
  if contract is not None:
    kwargs["v2_contract"] = contract
  return BlockAdapter(
    pipe=pipe,
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=pattern,
    **kwargs,
  )


def _inputs(pattern, tokens=6):
  hidden = torch.linspace(-1.0, 1.0, tokens * 4, dtype=torch.float32).reshape(1, tokens, 4)
  encoder = torch.linspace(0.5, 1.5, tokens * 4, dtype=torch.float32).reshape(1, tokens, 4)
  if pattern == ForwardPattern.Pattern_3:
    return {"hidden_states": hidden}
  return {"hidden_states": hidden, "encoder_hidden_states": encoder}


def _sea_config(**kwargs):
  values = dict(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=0,
    max_continuous_cached_steps=1,
    residual_diff_threshold=0.99,
    enable_seacache=True,
    seacache_feature_shape=(2, 3),
    seacache_ab_schedule=((0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4)),
  )
  values.update(kwargs)
  return DBCacheConfig(**values)


def _pipeline_sea_config(**kwargs):
  """SeaCache hit-tier configuration used by the DBCache pipeline tests.

  The values mirror `tests/api/test_seacache.py::_pipeline_sea_config`, only `mode` is switched to
  the v2 scheduler; nothing else about the hit tier is changed.
  """

  values = dict(
    mode="v2",
    Fn_compute_blocks=8,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_continuous_cached_steps=1,
    residual_diff_threshold=0.99,
    num_inference_steps=8,
    enable_seacache=True,
    seacache_feature_shape=(8, 8),
    seacache_ab_schedule=tuple((0.9 - i * 0.01, 0.1 + i * 0.01) for i in range(8)),
  )
  values.update(kwargs)
  return DBCacheConfig(**values)


def _coordinator(transformer, index=0):
  return transformer._cache_dit_v2_installer.coordinators[index]


def _context(transformer, index=0):
  return transformer._context_manager.get_context(transformer._context_names[index])


def _hit_pipeline(num_blocks=16):
  """Build a pipeline whose SEA probe hits alternate steps on the configured hit tier.

  `Fn_compute_blocks=8` leaves blocks after the decision, so a hit pass really skips block compute
  and `compute_blocks < dispatch_blocks` holds.

  :param num_blocks: Size of the single block stack under test.
  :returns: The transformer, its pipeline and the adapter that enabled the cache on them.
  """

  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=num_blocks)
  pipe = _step_pipeline(transformer)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, pipe=pipe)
  cache_dit.enable_cache(adapter, cache_config=_pipeline_sea_config())
  return transformer, pipe, adapter


def test_v2_seacache_zero_cached_steps_is_bit_exact_with_stock():
  """Disabling cache steps keeps the v2 SeaCache path bit-exact without calling the SEA metric.

  `max_cached_steps=0` stops `can_cache` before `seacache_similarity`, yet `set_Fn_buffer` still
  writes the SEA anchor, so the FFT probe runs while no decision is taken.
  """

  torch.manual_seed(0)
  cached = _ToyTransformer(ForwardPattern.Pattern_3)
  stock = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(cached, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(
    adapter,
    cache_config=DBCacheConfig(
      mode="v2",
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      max_cached_steps=0,
      residual_diff_threshold=0.0,
      enable_seacache=True,
      seacache_feature_shape=(2, 3),
      seacache_ab_schedule=((0.9, 0.1), (0.8, 0.2), (0.7, 0.3)),
    ),
  )
  manager = cached._context_manager
  manager.seacache_similarity = mock.Mock(wraps=manager.seacache_similarity)
  inputs = _inputs(ForwardPattern.Pattern_3)

  for _ in range(3):
    assert torch.equal(cached(**inputs), stock(**inputs))

  coordinator = _coordinator(cached)
  context = _context(cached)
  assert cached._cache_dit_v2_installed is True
  assert coordinator.stats() == {
    "dispatch_blocks": 12,
    "compute_blocks": 12,
    "decisions": 3,
    "cached_steps": 0,
    "forced_compute_passes": 0,
  }
  assert context.get_cached_steps() == []
  assert dict(context.get_residual_diffs()) == {}
  assert manager.seacache_similarity.call_count == 0
  assert "__seacache_anchor_transformer_blocks_Fn_residual_default" in context.buffers
  cache_dit.disable_cache(adapter)


def test_v2_seacache_hits_gate_through_the_sea_metric_and_drop_the_current_probe():
  """A hit tier caches alternate steps through `seacache_similarity` and leaves no current probe."""

  transformer, pipe, adapter = _hit_pipeline()
  manager = pipe._context_manager
  manager.seacache_similarity = mock.Mock(wraps=manager.seacache_similarity)
  hidden = torch.randn(1, 64, 16)

  pipe(hidden, num_inference_steps=8)
  coordinator = _coordinator(transformer)
  context = _context(transformer)
  assert context.get_cached_steps() == [1, 3, 5, 7]
  assert sorted(context.get_residual_diffs()) == ["1", "3", "5", "7"]
  assert all(diff > 0.0 for diff in context.get_residual_diffs().values())
  assert coordinator.stats() == {
    "dispatch_blocks": 128,
    "compute_blocks": 96,
    "decisions": 8,
    "cached_steps": 4,
    "forced_compute_passes": 0,
  }
  assert coordinator.stats()["compute_blocks"] < coordinator.stats()["dispatch_blocks"]
  # Four full passes compute all 16 blocks; four hit passes compute only the 8 Fn-anchor blocks.
  assert sum(block.compute_calls for block in transformer.transformer_blocks) == 96
  # Steps 0, 2, 4 and 6 stop at the warmup or continuous-step guards, so only the four hit
  # candidates reach the SEA metric.
  assert manager.seacache_similarity.call_count == 4

  pipe(hidden, num_inference_steps=8)
  context = _context(transformer)
  assert context.get_cached_steps() == [1, 3, 5, 7]
  assert coordinator.stats()["cached_steps"] == 8
  assert manager.seacache_similarity.call_count == 8
  assert not any(
    key.startswith(_CURRENT_PREFIX) for cached_context in manager._cached_context_manager.values()
    for key in cached_context.buffers)
  cache_dit.disable_cache(adapter)


def test_v2_seacache_rejects_dissimilar_probes_above_the_threshold():
  """Large SEA distances must force full computation instead of being hidden by other gates."""
  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(
    adapter,
    cache_config=_sea_config(residual_diff_threshold=0.5, max_continuous_cached_steps=3),
  )
  manager = transformer._context_manager
  manager.seacache_similarity = mock.Mock(wraps=manager.seacache_similarity)
  near = _inputs(ForwardPattern.Pattern_3)
  far = dict(near)
  far["hidden_states"] = -100.0 * near["hidden_states"]

  for step in range(4):
    transformer(**(near if step % 2 == 0 else far))

  context = _context(transformer)
  assert context.get_cached_steps() == []
  assert sorted(context.get_residual_diffs()) == ["1", "2", "3"]
  assert all(diff > 0.5 for diff in context.get_residual_diffs().values())
  assert _coordinator(transformer).stats() == {
    "dispatch_blocks": 16,
    "compute_blocks": 16,
    "decisions": 4,
    "cached_steps": 0,
    "forced_compute_passes": 0,
  }
  assert manager.seacache_similarity.call_count == 3
  cache_dit.disable_cache(adapter)


def test_v2_seacache_ab_pair_follows_the_accumulated_step_index():
  """Every SEA indicator uses the AB pair of the context's `accumulated_executed_steps - 1`."""

  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  schedule = ((0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4))
  cache_dit.enable_cache(adapter, cache_config=_sea_config(seacache_ab_schedule=schedule))
  manager = transformer._context_manager
  inputs = _inputs(ForwardPattern.Pattern_3)
  observed = []

  def record(tensor, a, b, **kwargs):
    observed.append((a, b, manager.get_accumulated_executed_steps()))
    return build_seacache_indicator(tensor, a, b, **kwargs)

  with mock.patch(
      "cache_dit.caching.cache_contexts.cache_manager.build_seacache_indicator",
      side_effect=record,
  ):
    for step in range(4):
      observed.clear()
      transformer(**inputs)
      assert _context(transformer).get_accumulated_executed_steps() == step + 1
      assert observed
      assert {(a, b) for a, b, _ in observed} == {schedule[step]}
      assert {accumulated for _, _, accumulated in observed} == {step + 1}
  assert _context(transformer).get_cached_steps() == [1, 3]
  cache_dit.disable_cache(adapter)


def test_v2_seacache_lifecycle_releases_providers_and_hits_again():
  """Release drops the SeaCache providers on both full and transformer-only release paths."""

  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  pipe = _step_pipeline(transformer)
  hidden = torch.randn(1, 64, 16)

  first = _adapter(transformer, ForwardPattern.Pattern_3, pipe=pipe)
  cache_dit.enable_cache(first, cache_config=_pipeline_sea_config())
  manager = pipe._context_manager
  assert [ref() for ref in manager._seacache_transformers] == [transformer]
  pipe(hidden, num_inference_steps=8)
  assert _context(transformer).get_cached_steps() == [1, 3, 5, 7]

  cache_dit.disable_cache(first)
  assert manager._seacache_transformers == []
  assert manager._cached_context_manager == {}
  assert not hasattr(pipe, "_context_manager")
  assert not hasattr(transformer, "_cache_dit_v2_installer")

  second = _adapter(transformer, ForwardPattern.Pattern_3, pipe=pipe)
  cache_dit.enable_cache(second, cache_config=_pipeline_sea_config())
  manager = pipe._context_manager
  assert [ref() for ref in manager._seacache_transformers] == [transformer]
  pipe(hidden, num_inference_steps=8)
  assert _context(transformer).get_cached_steps() == [1, 3, 5, 7]

  cache_dit.disable_cache(pipe.transformer)
  assert manager._seacache_transformers == []
  assert pipe._context_manager is manager
  assert not hasattr(transformer, "_cache_dit_v2_installer")

  third = _adapter(transformer, ForwardPattern.Pattern_3, pipe=pipe)
  cache_dit.enable_cache(third, cache_config=_pipeline_sea_config())
  assert pipe._context_manager is manager
  assert [ref() for ref in manager._seacache_transformers] == [transformer]
  pipe(hidden, num_inference_steps=8)
  assert _context(transformer).get_cached_steps() == [1, 3, 5, 7]
  assert _coordinator(transformer).stats()["cached_steps"] == 4
  cache_dit.disable_cache(third)


def test_v2_seacache_transformer_only_infers_the_request_length_from_ab_schedule():
  """A persistent transformer-only SeaCache rewrites `num_inference_steps` and installs lazily.

  Nine blocks leave one block beyond the eight-block Fn prefix so v2 has a skippable block.
  """

  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=9)
  config = _pipeline_sea_config(num_inference_steps=None)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  assert config.num_inference_steps is None

  cache_dit.enable_cache(adapter, cache_config=config)
  manager = transformer._context_manager
  assert manager.persistent_context is True
  assert config.num_inference_steps == 8
  assert _context(transformer).cache_config.num_inference_steps == 8

  installer = transformer._cache_dit_v2_installer
  assert installer.installed is False
  assert not hasattr(transformer, "_cache_dit_v2_installed")

  hidden = torch.randn(1, 64, 16)
  transformer(hidden_states=hidden)
  assert installer.installed is True
  assert transformer._cache_dit_v2_installed is True
  transformer(hidden_states=hidden)
  assert _context(transformer).get_cached_steps() == [1]
  assert _coordinator(transformer).stats()["cached_steps"] == 1
  cache_dit.disable_cache(adapter)


def test_v2_seacache_forced_pass_computes_without_a_sea_decision():
  """A forced pass records no residual diff, clears the SEA anchor and costs one extra miss."""

  torch.manual_seed(0)
  contract = V2Contract(force_compute_inputs=frozenset({"cache_hint"}))
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, contract=contract)
  cache_dit.enable_cache(adapter, cache_config=_sea_config())
  inputs = _inputs(ForwardPattern.Pattern_3)
  coordinator = _coordinator(transformer)
  context = _context(transformer)

  transformer(**inputs)
  anchor_key = "__seacache_anchor_transformer_blocks_Fn_residual_default"
  assert anchor_key in context.buffers
  assert coordinator.stats()["decisions"] == 1

  transformer(**inputs, cache_hint=torch.ones(1))
  assert coordinator.stats() == {
    "dispatch_blocks": 8,
    "compute_blocks": 8,
    "decisions": 2,
    "cached_steps": 0,
    "forced_compute_passes": 1,
  }
  assert dict(context.get_residual_diffs()) == {}
  assert context.buffers == {}

  transformer(**inputs)
  assert context.get_cached_steps() == []
  assert coordinator.stats()["compute_blocks"] == 12
  assert anchor_key in context.buffers
  transformer(**inputs)
  assert context.get_cached_steps() == [3]
  cache_dit.disable_cache(adapter)

  control = _ToyTransformer(ForwardPattern.Pattern_3)
  control_adapter = _adapter(control, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(control_adapter, cache_config=_sea_config())
  for _ in range(2):
    control(**inputs)
  assert _context(control).get_cached_steps() == [1]
  cache_dit.disable_cache(control_adapter)


def test_v2_seacache_disabled_keeps_the_patchable_similarity_path():
  """Without `enable_seacache` the v2 engine never reaches the SEA metric or its anchor."""

  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(
    adapter,
    cache_config=_sea_config(
      enable_seacache=False,
      seacache_feature_shape=None,
      seacache_ab_schedule=None,
      max_continuous_cached_steps=-1,
    ),
  )
  manager = transformer._context_manager
  manager.seacache_similarity = mock.Mock(wraps=manager.seacache_similarity)
  manager.similarity = mock.Mock(wraps=manager.similarity)
  inputs = _inputs(ForwardPattern.Pattern_3)

  for _ in range(3):
    transformer(**inputs)

  context = _context(transformer)
  assert context.get_cached_steps() == [1, 2]
  assert manager.seacache_similarity.call_count == 0
  assert manager.similarity.call_count == 2
  assert not any(key.startswith("__seacache_") for key in context.buffers)
  assert _coordinator(transformer).stats()["cached_steps"] == 2
  cache_dit.disable_cache(adapter)


def test_v2_seacache_dual_stacks_keep_independent_anchors_and_step_index():
  """Each v2 stack owns its own SEA anchor and advances its own AB index once per pass.

  The v2 engine keeps one cache context per block stack, so both stacks read `schedule[step]` on the
  same pass instead of sharing one counter that would advance by the number of stacks.
  """

  torch.manual_seed(0)
  transformer = _DualStackTransformer()
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=[transformer.transformer_blocks, transformer.single_transformer_blocks],
    blocks_name=["transformer_blocks", "single_transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_3],
  )
  schedule = ((0.9, 0.1), (0.8, 0.2), (0.7, 0.3))
  cache_dit.enable_cache(
    adapter,
    cache_config=_sea_config(seacache_ab_schedule=schedule, max_continuous_cached_steps=-1),
  )
  inputs = _inputs(ForwardPattern.Pattern_0)
  observed = []

  def record(tensor, a, b, **kwargs):
    observed.append((a, b))
    return build_seacache_indicator(tensor, a, b, **kwargs)

  with mock.patch(
      "cache_dit.caching.cache_contexts.cache_manager.build_seacache_indicator",
      side_effect=record,
  ):
    for step in range(3):
      observed.clear()
      transformer(**inputs)
      assert observed == [schedule[step], schedule[step]]
      assert [_context(transformer, index).get_accumulated_executed_steps()
              for index in (0, 1)] == [step + 1, step + 1]

  first, second = [_context(transformer, index) for index in (0, 1)]
  assert [first.get_cached_steps(), second.get_cached_steps()] == [[1, 2], [1, 2]]
  assert {key
          for key in first.buffers if key.startswith(_ANCHOR_PREFIX)
          } == {"__seacache_anchor_transformer_blocks_Fn_residual_default"}
  assert {key
          for key in second.buffers if key.startswith(_ANCHOR_PREFIX)
          } == {"__seacache_anchor_single_transformer_blocks_Fn_residual_default"}
  first_anchor = first.get_buffer("__seacache_anchor_transformer_blocks_Fn_residual_default")
  second_anchor = second.get_buffer(
    "__seacache_anchor_single_transformer_blocks_Fn_residual_default")
  assert not torch.equal(first_anchor, second_anchor)
  assert [_coordinator(transformer, index).stats() for index in (0, 1)] == [
    {
      "dispatch_blocks": 12,
      "compute_blocks": 6,
      "decisions": 3,
      "cached_steps": 2,
      "forced_compute_passes": 0,
    },
    {
      "dispatch_blocks": 9,
      "compute_blocks": 5,
      "decisions": 3,
      "cached_steps": 2,
      "forced_compute_passes": 0,
    },
  ]
  cache_dit.disable_cache(adapter)


def test_v2_seacache_scheduler_derived_ab_follows_scheduler_step_index_across_requests():
  """Persistent transformer-only requests read AB from the scheduler's own step index."""
  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  scheduler = SimpleNamespace(sigmas=torch.linspace(0.99, 0.01, 5), step_index=None, begin_index=0)
  config = _pipeline_sea_config(seacache_ab_schedule=None,
                                num_inference_steps=4,
                                seacache_feature_shape=(2, 3))
  adapter.pipe.scheduler = scheduler
  cache_dit.enable_cache(adapter, cache_config=config)
  inputs = _inputs(ForwardPattern.Pattern_3)
  expected = [(round(1.0 - float(sigma), 6), round(float(sigma), 6))
              for sigma in scheduler.sigmas[:4]]
  observed = []

  def record(tensor, a, b, **kwargs):
    observed.append((round(a, 6), round(b, 6)))
    return build_seacache_indicator(tensor, a, b, **kwargs)

  try:
    with mock.patch(
        "cache_dit.caching.cache_contexts.cache_manager.build_seacache_indicator",
        side_effect=record,
    ):
      for request in range(2):
        for step in range(4):
          scheduler.step_index = None if step == 0 else step
          observed.clear()
          transformer(**inputs)
          assert set(observed) == {
            expected[step]
          }, (f"request {request} step {step} used {observed}, expected {expected[step]}")
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode", ["flow", "vp"])
def test_v2_seacache_scheduler_derived_modes_resolve_expected_ab(mode):
  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  if mode == "flow":
    scheduler = SimpleNamespace(sigmas=torch.tensor([0.99, 0.8, 0.5, 0.2, 0.0]),
                                step_index=None,
                                begin_index=0)
    expected = [(round(1.0 - float(sigma), 6), round(float(sigma), 6))
                for sigma in scheduler.sigmas[:4]]
  else:
    alphas = torch.tensor([0.9, 0.6, 0.3, 0.1])
    scheduler = SimpleNamespace(alphas_cumprod=alphas,
                                timesteps=torch.tensor([0, 1, 2, 3]),
                                step_index=None,
                                begin_index=0)
    expected = [(round(float(alpha.sqrt()), 6), round(float((1 - alpha).sqrt()), 6))
                for alpha in alphas]
  config = _sea_config(seacache_mode=mode,
                       seacache_ab_schedule=None,
                       num_inference_steps=4,
                       max_continuous_cached_steps=-1)
  adapter.pipe.scheduler = scheduler
  cache_dit.enable_cache(adapter, cache_config=config)
  inputs = _inputs(ForwardPattern.Pattern_3)
  observed = []

  def record(tensor, a, b, **kwargs):
    observed.append((round(a, 6), round(b, 6)))
    return build_seacache_indicator(tensor, a, b, **kwargs)

  try:
    with mock.patch(
        "cache_dit.caching.cache_contexts.cache_manager.build_seacache_indicator",
        side_effect=record,
    ):
      for step in range(4):
        scheduler.step_index = None if step == 0 else step
        observed.clear()
        transformer(**inputs)
        assert set(observed) == {expected[step]}
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_seacache_forced_pass_advances_ab_index_but_auxiliary_does_not():
  torch.manual_seed(0)
  contract = V2Contract(force_compute_inputs=frozenset({"cache_hint"}),
                        auxiliary_inputs=frozenset({"aux_hint"}))
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=8)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, contract=contract)
  schedule = ((0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4), (0.5, 0.5))
  cache_dit.enable_cache(adapter, cache_config=_sea_config(seacache_ab_schedule=schedule))
  inputs = _inputs(ForwardPattern.Pattern_3)
  observed = []

  def record(tensor, a, b, **kwargs):
    observed.append((a, b))
    return build_seacache_indicator(tensor, a, b, **kwargs)

  def run(**extra):
    observed.clear()
    transformer(**inputs, **extra)
    return set(observed)

  try:
    with mock.patch(
        "cache_dit.caching.cache_contexts.cache_manager.build_seacache_indicator",
        side_effect=record,
    ):
      assert run() == {schedule[0]}
      assert run(aux_hint=torch.ones(1)) == set()
      assert run() == {schedule[1]}
      assert run(cache_hint=torch.ones(1)) == set()
      assert run() == {schedule[3]}
      assert run() == {schedule[4]}
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_seacache_separate_cfg_keeps_branch_anchors_apart():
  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  config = _sea_config(enable_separate_cfg=True, max_continuous_cached_steps=-1)
  cache_dit.enable_cache(adapter, cache_config=config)
  inputs = _inputs(ForwardPattern.Pattern_3)
  try:
    for scale in (1.0, 2.0, 1.0, 2.0):
      transformer(hidden_states=inputs["hidden_states"] * scale)
    keys = set(_context(transformer).buffers)
    assert "__seacache_anchor_transformer_blocks_Fn_residual_default" in keys
    assert "__seacache_anchor_transformer_blocks_Fn_residual_cfg" in keys
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("calibrator", ["taylorseer", "residual_motion"])
def test_v2_seacache_composes_with_calibrators(calibrator):
  from cache_dit.caching.cache_contexts.calibrators import (
    ResidualMotionCalibratorConfig,
    TaylorSeerCalibratorConfig,
  )

  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)

  class _VaryingPipeline(DiffusionPipeline):

    def __init__(self, transformer, scheduler):
      self.transformer = transformer
      self.scheduler = scheduler

    def __call__(self, hidden_states, num_inference_steps=8):
      output = None
      for step in range(num_inference_steps):
        output = self.transformer(hidden_states=hidden_states * (1.0 + 0.1 * step))
      return output

  pipe = _VaryingPipeline(transformer, SimpleNamespace(sigmas=torch.linspace(0.99, 0.01, 9)))
  adapter = _adapter(transformer, ForwardPattern.Pattern_3, pipe=pipe)
  calibrator = (TaylorSeerCalibratorConfig()
                if calibrator == "taylorseer" else ResidualMotionCalibratorConfig())
  config = _pipeline_sea_config(max_warmup_steps=4,
                                max_continuous_cached_steps=-1,
                                Bn_compute_blocks=1)
  cache_dit.enable_cache(adapter, cache_config=config, calibrator_config=calibrator)

  plain_transformer = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  plain_pipe = _VaryingPipeline(plain_transformer,
                                SimpleNamespace(sigmas=torch.linspace(0.99, 0.01, 9)))
  plain_adapter = _adapter(plain_transformer, ForwardPattern.Pattern_3, pipe=plain_pipe)
  cache_dit.enable_cache(plain_adapter,
                         cache_config=_pipeline_sea_config(max_warmup_steps=4,
                                                           max_continuous_cached_steps=-1,
                                                           Bn_compute_blocks=1))
  try:
    hidden = torch.randn(1, 64, 16)
    output = pipe(hidden, num_inference_steps=8)
    plain_output = plain_pipe(hidden, num_inference_steps=8)
    assert torch.isfinite(output).all()
    assert sum(_context(transformer).get_cached_steps()) > 0
    assert not torch.equal(output,
                           plain_output), (f"{calibrator} did not change the SeaCache output")
  finally:
    cache_dit.disable_cache(adapter)
    cache_dit.disable_cache(plain_adapter)


def test_v2_seacache_with_whole_module_compile():
  torch.manual_seed(0)
  eager = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  compiled = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  eager_adapter = _adapter(eager, ForwardPattern.Pattern_3)
  compiled_adapter = _adapter(compiled, ForwardPattern.Pattern_3)
  cache_dit.enable_cache(eager_adapter, cache_config=_sea_config(max_continuous_cached_steps=-1))
  cache_dit.enable_cache(compiled_adapter, cache_config=_sea_config(max_continuous_cached_steps=-1))
  compiled_call = torch.compile(compiled, backend="eager", fullgraph=False)
  inputs = _inputs(ForwardPattern.Pattern_3)
  try:
    for _ in range(4):
      expected = eager(**inputs)
      actual = compiled_call(**inputs)
      assert torch.equal(actual, expected)
    assert _context(compiled).get_cached_steps() == _context(eager).get_cached_steps()
    assert sum(_context(compiled).get_cached_steps()) > 0
  finally:
    cache_dit.disable_cache(eager_adapter)
    cache_dit.disable_cache(compiled_adapter)


@pytest.mark.parametrize("step_index", [True, 1.5, torch.tensor([0, 1]), torch.tensor(True)])
def test_v2_seacache_step_index_rejects_non_integer_values(step_index):
  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  scheduler = SimpleNamespace(sigmas=torch.linspace(0.99, 0.01, 5),
                              step_index=step_index,
                              begin_index=0)
  config = _sea_config(seacache_ab_schedule=None, num_inference_steps=4)
  adapter.pipe.scheduler = scheduler
  cache_dit.enable_cache(adapter, cache_config=config)
  try:
    with pytest.raises(ValueError, match="step index must be an integer"):
      transformer(**_inputs(ForwardPattern.Pattern_3))
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_seacache_step_index_accepts_integer_tensor():
  torch.manual_seed(0)
  transformer = _ToyTransformer(ForwardPattern.Pattern_3)
  adapter = _adapter(transformer, ForwardPattern.Pattern_3)
  scheduler = SimpleNamespace(sigmas=torch.linspace(0.99, 0.01, 5),
                              step_index=torch.tensor(0),
                              begin_index=0)
  config = _sea_config(seacache_ab_schedule=None, num_inference_steps=4)
  adapter.pipe.scheduler = scheduler
  cache_dit.enable_cache(adapter, cache_config=config)
  try:
    transformer(**_inputs(ForwardPattern.Pattern_3))
  finally:
    cache_dit.disable_cache(adapter)


def test_seacache_dual_stack_v1_and_v2_use_the_same_per_step_ab_pairs():
  schedule = ((0.9, 0.1), (0.8, 0.2), (0.7, 0.3))
  inputs = _inputs(ForwardPattern.Pattern_0)

  def run(mode):
    torch.manual_seed(0)
    transformer = _DualStackTransformer()
    adapter = BlockAdapter(
      transformer=transformer,
      blocks=[transformer.transformer_blocks, transformer.single_transformer_blocks],
      blocks_name=["transformer_blocks", "single_transformer_blocks"],
      forward_pattern=[ForwardPattern.Pattern_0, ForwardPattern.Pattern_3],
    )
    cache_dit.enable_cache(
      adapter,
      cache_config=_sea_config(mode=mode,
                               seacache_ab_schedule=schedule,
                               max_continuous_cached_steps=-1),
    )
    observed = []

    def record(tensor, a, b, **kwargs):
      observed.append((a, b))
      return build_seacache_indicator(tensor, a, b, **kwargs)

    per_step = []
    try:
      with mock.patch(
          "cache_dit.caching.cache_contexts.cache_manager.build_seacache_indicator",
          side_effect=record,
      ):
        for _ in range(3):
          observed.clear()
          transformer(**inputs)
          per_step.append(list(observed))
    finally:
      cache_dit.disable_cache(adapter)
    return per_step

  v1 = run("v1")
  v2 = run("v2")
  assert v1 == v2
  assert v2 == [[schedule[step], schedule[step]] for step in range(3)]


_SEACACHE_AB16 = tuple((0.95 - i * 0.02, 0.05 + i * 0.02) for i in range(16))


def _compile_sea_config(mode="v2", **kwargs):
  values = dict(
    mode=mode,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=0.05,
    enable_seacache=True,
    seacache_feature_shape=(2, 3),
    seacache_ab_schedule=_SEACACHE_AB16,
  )
  values.update(kwargs)
  return DBCacheConfig(**values)


def _varying_sea_inputs(count):
  # Deterministic inputs (`_ToyBlock` has constant weights): even steps perturb strongly enough to
  # miss (`residual_diff` ~0.045-0.058 at threshold 0.02), odd steps perturb slightly to hit (~0.0017).
  base = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32).reshape(1, 6, 4)
  scale = 1.0
  inputs = []
  for index in range(count):
    scale += 0.002 if index % 2 == 1 else 0.06
    inputs.append({"hidden_states": (base * scale).clone()})
  return inputs


def _wrap_disabled_can_cache(manager, trace):
  original = manager.can_cache

  @torch.compiler.disable
  def spy(*args, **kwargs):
    result = original(*args, **kwargs)
    trace.append(bool(result))
    return result

  # Keep `can_cache` opaque to Dynamo just like the production `@torch.compiler.disable` method so
  # the spy records decisions without changing graph breaks.
  manager.can_cache = spy


@pytest.mark.parametrize("mode", ["v1", "v2"])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_seacache_mc0_compile_is_bit_exact_with_uncached_compile(mode, backend):
  """Zero-cache-step SeaCache under `torch.compile` matches uncached `torch.compile` bit for bit.

  `max_cached_steps=0` still lets `set_Fn_buffer` write the SEA anchor (the FFT probe runs), but
  `can_cache` never calls `seacache_similarity` and never skips block compute, so attaching the cache
  wrappers must introduce zero numerical drift relative to compiling the same un-cached transformer.
  """
  torch._dynamo.reset()
  plain = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  mc0 = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  adapter = _adapter(mc0, ForwardPattern.Pattern_3)
  config = _compile_sea_config(mode=mode, max_cached_steps=0)
  cache_dit.enable_cache(adapter, cache_config=config)
  manager = mc0._context_manager
  manager.seacache_similarity = mock.Mock(wraps=manager.seacache_similarity)
  spy = manager.seacache_similarity
  compiled_plain = torch.compile(plain, backend=backend, fullgraph=False)
  compiled_mc0 = torch.compile(mc0, backend=backend, fullgraph=False)
  frames_before = torch._dynamo.utils.counters["frames"]["ok"]
  try:
    for inputs in _varying_sea_inputs(8):
      expected = compiled_plain(**inputs)
      actual = compiled_mc0(**inputs)
      assert torch.equal(actual, expected), (mode, backend, (expected - actual).abs().max().item())
    assert spy.call_count == 0
    anchor_keys = [k for k in _context(mc0).buffers if k.startswith(_ANCHOR_PREFIX)]
    assert anchor_keys, (mode, backend)
    assert torch._dynamo.utils.counters["frames"]["ok"] - frames_before >= 1
    if mode == "v2":
      stats = _coordinator(mc0).stats()
      assert stats["compute_blocks"] == stats["dispatch_blocks"], stats
      assert stats["cached_steps"] == 0, stats
  finally:
    cache_dit.disable_cache(adapter)
    torch._dynamo.reset()


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_v2_seacache_compile_matches_eager_decisions_and_anchors(backend):
  """Compiled v2 SeaCache reproduces eager per-pass decisions, outputs and SEA anchors.

  Runs 12 passes with alternating miss/hit perturbations and compares the full decision trace and
  every `__seacache_anchor_` buffer after each pass, rather than only summary `cached_steps` counts.
  """
  torch._dynamo.reset()
  eager = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  compiled = _ToyTransformer(ForwardPattern.Pattern_3, num_blocks=16)
  eager_adapter = _adapter(eager, ForwardPattern.Pattern_3)
  compiled_adapter = _adapter(compiled, ForwardPattern.Pattern_3)
  config = _compile_sea_config(mode="v2", residual_diff_threshold=0.02)
  cache_dit.enable_cache(eager_adapter, cache_config=config)
  cache_dit.enable_cache(compiled_adapter, cache_config=config)
  eager_trace, compiled_trace = [], []
  _wrap_disabled_can_cache(eager._context_manager, eager_trace)
  _wrap_disabled_can_cache(compiled._context_manager, compiled_trace)
  compiled_call = torch.compile(compiled, backend=backend, fullgraph=False)
  frames_before = torch._dynamo.utils.counters["frames"]["ok"]
  try:
    for step, inputs in enumerate(_varying_sea_inputs(12)):
      expected = eager(**inputs)
      actual = compiled_call(**inputs)
      assert torch.equal(actual, expected), (backend, step, (expected - actual).abs().max().item())
      assert compiled_trace == eager_trace, (backend, step, eager_trace, compiled_trace)
      eager_context = _context(eager)
      compiled_context = _context(compiled)
      eager_keys = sorted(k for k in eager_context.buffers if k.startswith(_ANCHOR_PREFIX))
      compiled_keys = sorted(k for k in compiled_context.buffers if k.startswith(_ANCHOR_PREFIX))
      assert eager_keys and eager_keys == compiled_keys, (backend, step, eager_keys, compiled_keys)
      for key in eager_keys:
        assert torch.equal(eager_context.buffers[key],
                           compiled_context.buffers[key]), (backend, step, key)
    assert torch._dynamo.utils.counters["frames"]["ok"] - frames_before >= 1
    hits = sum(eager_trace)
    assert hits >= 2 and len(eager_trace) - hits >= 2, eager_trace
  finally:
    cache_dit.disable_cache(eager_adapter)
    cache_dit.disable_cache(compiled_adapter)
    torch._dynamo.reset()
