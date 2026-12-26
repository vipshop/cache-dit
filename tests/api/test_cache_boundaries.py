"""Boundary tests for the DBCache decision path.

Three groups of edges are covered here:

- a static `steps_computation_mask` must not reuse a Bn buffer that was never stored, and must
  not keep caching once the step index runs past the end of the mask;
- `similarity` must survive a zero reference (0/0 and 0/nonzero) and must reject a shape/device
  mismatch before the `threshold >= 1.0` bypass can answer;
- the Pattern 4 / 5 encoder branch must store the encoder hidden states, not their residual.
"""

import math
from typing import Tuple
from unittest import mock

import pytest
import torch

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern
from cache_dit.caching.cache_blocks.pattern_3_4_5 import CachedBlocks_Pattern_3_4_5
from cache_dit.caching.cache_contexts import CalibratorConfig, CachedContextManager
from cache_dit.caching.cache_contexts.cache_config import ExtraCacheConfig
from utils import RandPipeline

FN_PREFIX = "probe_Fn_residual"
BN_PREFIX = "probe_Bn_residual"


def _manager(cache_config, extra_cache_config=None):
  manager = CachedContextManager(persistent_context=True)
  manager.set_context(
    manager.new_context(
      name="default",
      cache_config=cache_config,
      extra_cache_config=extra_cache_config or ExtraCacheConfig(),
    ))
  return manager


def _static_mask_manager(mask, **kwargs):
  values = dict(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    warmup_interval=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=0.1,
    steps_computation_mask=mask,
    steps_computation_policy="static",
  )
  values.update(kwargs)
  return _manager(DBCacheConfig(**values))


@pytest.mark.parametrize("max_warmup_steps", [0, 8])
def test_static_mask_with_a_zero_first_step_computes_before_reusing(max_warmup_steps):
  """A mask whose first entry is 0 truncates warmup to nothing.

  Step 0 then has no reusable Bn buffer at all, so it must run a full compute instead of reusing
  one (which used to assert inside `apply_cache`).
  """

  manager = _static_mask_manager([0, 1], max_warmup_steps=max_warmup_steps)
  first = torch.full((1, 4, 8), 1.0)

  manager.mark_step_begin()  # step 0: mask[0] == 0
  assert manager.can_cache(first, prefix=FN_PREFIX) is False
  manager.set_Fn_buffer(first, prefix=FN_PREFIX)
  manager.set_Bn_buffer(first, prefix=BN_PREFIX)
  assert manager.get_cached_steps() == []

  manager.mark_step_begin()  # step 1: mask[1] == 1, a full compute step
  second = torch.full((1, 4, 8), 2.0)
  assert manager.can_cache(second, prefix=FN_PREFIX) is False
  manager.set_Fn_buffer(second, prefix=FN_PREFIX)
  manager.set_Bn_buffer(second, prefix=BN_PREFIX)

  manager.mark_step_begin()  # step 2: past the mask, dynamic judgement reuses the stored value
  assert manager.can_cache(second, prefix=FN_PREFIX) is True
  manager.add_cached_step()
  hidden_states, _ = manager.apply_cache(torch.zeros(1, 4, 8), prefix=BN_PREFIX)
  assert torch.equal(hidden_states, second)


def test_static_mask_stops_caching_past_the_end_of_the_mask(caplog):
  """Past the end of the mask the static branch must fall back to the dynamic judgement."""

  manager = _static_mask_manager([1, 0, 1], max_warmup_steps=8)
  decisions = []
  with caplog.at_level("WARNING"):
    for step in range(7):
      manager.mark_step_begin()
      value = torch.full((1, 4, 8), 10.0 * (step + 1))
      if manager.can_cache(value, prefix=FN_PREFIX):
        decisions.append(True)
        manager.add_cached_step()
      else:
        decisions.append(False)
        manager.set_Fn_buffer(value, prefix=FN_PREFIX)
        manager.set_Bn_buffer(value, prefix=BN_PREFIX)

  assert decisions == [False, True, False, False, False, False, False]
  past_end = [record for record in caplog.records if "past the end of" in record.message]
  cold_start = [record for record in caplog.records if "no stored Bn value" in record.message]
  assert len(past_end) == 1, past_end
  assert not cold_start, cold_start


def test_static_mask_keeps_the_stored_bn_value_per_cfg_branch():
  """Each CFG branch may only reuse a Bn value that its own full compute step stored."""

  # One mask entry per executed step; a CFG pass shares the step index of its non-CFG pass.
  manager = _static_mask_manager([0, 0, 0, 0], max_warmup_steps=0, enable_separate_cfg=True)
  probe = torch.ones(1, 4, 8)

  def call(store):
    manager.mark_step_begin()
    assert manager.is_step_covered_by_mask(), "the sequence ran past the mask"
    decision = manager.can_cache(probe, prefix=FN_PREFIX)
    if store:
      manager.set_Fn_buffer(probe, prefix=FN_PREFIX)
      manager.set_Bn_buffer(probe, prefix=BN_PREFIX)
    return decision

  assert call(store=False) is False  # non-CFG: nothing stored
  assert call(store=False) is False  # CFG: nothing stored
  assert call(store=True) is False  # non-CFG: no hit before its own store
  assert call(store=False) is False  # CFG: the other branch's value is not this one's
  assert call(store=False) is True  # non-CFG
  assert call(store=True) is False  # CFG: stores its own value now
  assert call(store=False) is True  # non-CFG
  assert call(store=False) is True  # CFG


def test_static_mask_does_not_reuse_a_bn_value_after_the_buffers_are_cleared():
  """`clear_buffers` leaves nothing to reuse, so the flag has to go with the buffers."""

  manager = _static_mask_manager([0, 0, 0], max_warmup_steps=0)
  probe = torch.ones(1, 4, 8)

  def store_then_clear(clear):
    manager.mark_step_begin()
    assert manager.can_cache(probe, prefix=FN_PREFIX) is False
    manager.set_Fn_buffer(probe, prefix=FN_PREFIX)
    manager.set_Bn_buffer(probe, prefix=BN_PREFIX)
    assert manager.has_stored_Bn_value() is True
    clear()
    assert manager.has_stored_Bn_value() is False
    manager.mark_step_begin()
    assert manager.can_cache(probe, prefix=FN_PREFIX) is False

  # What `reset_context` does to the context it replaces, and what a downstream framework
  # does to a live one it keeps.
  store_then_clear(manager.current_context.clear_buffers)
  store_then_clear(lambda: manager.set_context(
    manager.reset_context(manager.current_context, **manager.current_context._init_kwargs)))


def test_static_mask_on_a_real_pipeline_skips_the_blocks_at_hit_steps():
  """End to end: the first step computes, and a mask hit runs only the Fn blocks."""

  pipe = RandPipeline(pattern=ForwardPattern.Pattern_3)
  transformer = pipe.transformer
  num_blocks = len(transformer.transformer_blocks)
  block_calls = []
  for block in transformer.transformer_blocks:
    block.register_forward_hook(lambda module, inputs, output: block_calls.append(1))

  adapter = cache_dit.enable_cache(
    BlockAdapter(
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_3,
    ),
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      max_cached_steps=-1,
      max_continuous_cached_steps=-1,
      residual_diff_threshold=0.1,
      steps_computation_mask=[0, 1, 0],
      steps_computation_policy="static",
    ),
  )
  try:
    output = pipe(torch.randn(1, 8, 16), num_inference_steps=3)
    assert torch.isfinite(output.sample).all()
    assert list(transformer._cached_steps) == [2]
    # Every block on each compute step and only the single Fn block on the cached step.
    assert len(block_calls) == num_blocks + num_blocks + 1, block_calls
  finally:
    cache_dit.disable_cache(adapter)


def test_steps_mask_policy_hit_sequence_is_unchanged():
  """A legal mask keeps deciding exactly the same hit sequence under the dynamic policy."""

  mask = cache_dit.steps_mask(mask_policy="fast", total_steps=12)
  manager = _manager(
    DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      residual_diff_threshold=0.5,
      steps_computation_mask=mask,
      steps_computation_policy="dynamic",
    ))
  probe = torch.ones(1, 4, 8)
  decisions = []
  for _ in range(len(mask)):
    manager.mark_step_begin()
    if manager.can_cache(probe, prefix=FN_PREFIX):
      decisions.append(True)
      manager.add_cached_step()
    else:
      decisions.append(False)
      manager.set_Fn_buffer(probe, prefix=FN_PREFIX)
      manager.set_Bn_buffer(probe, prefix=BN_PREFIX)
  assert decisions == [entry == 0 for entry in mask]


@pytest.mark.parametrize("mask", [[], [0, 0, 0]])
def test_empty_and_all_zero_masks_do_not_crash(mask):
  """A degenerate mask is legal input: it must decide something instead of raising."""

  manager = _static_mask_manager(mask, max_warmup_steps=0)
  probe = torch.ones(1, 4, 8)
  decisions = []
  for _ in range(4):
    manager.mark_step_begin()
    if manager.can_cache(probe, prefix=FN_PREFIX):
      decisions.append(True)
      manager.add_cached_step()
      hidden_states, _ = manager.apply_cache(probe, prefix=BN_PREFIX)
      assert torch.equal(hidden_states, probe * 2.0)
    else:
      decisions.append(False)
      manager.set_Fn_buffer(probe, prefix=FN_PREFIX)
      manager.set_Bn_buffer(probe, prefix=BN_PREFIX)
  assert decisions[0] is False
  assert True in decisions


def test_similarity_rejects_mismatched_shapes_before_the_threshold_bypass():
  """`threshold >= 1.0` must not answer before the shape/device comparison."""

  manager = _manager(DBCacheConfig(max_warmup_steps=0))
  manager.mark_step_begin()
  assert manager.similarity(
    torch.zeros(1, 4, 8),
    torch.zeros(1, 5, 8),
    threshold=1.0,
  ) is False
  assert manager.get_residual_diffs()["0"] == -2.0


def test_similarity_treats_two_identical_zero_tensors_as_similar():
  """0/0 has no relative diff; two bit-identical all-zero tensors are similar, diff 0.0."""

  manager = _manager(DBCacheConfig(max_warmup_steps=0))
  manager.mark_step_begin()
  assert manager.similarity(torch.zeros(1, 4, 8), torch.zeros(1, 4, 8), threshold=0.5) is True
  diffs = manager.get_residual_diffs()
  assert diffs["0"] == 0.0
  assert not math.isnan(diffs["0"])
  assert manager.get_accumulated_residual_diff() == 0.0


def test_similarity_refuses_a_zero_reference_with_a_nonzero_probe():
  """A zero reference against a nonzero probe has no relative diff: refuse, record nothing."""

  manager = _manager(DBCacheConfig(max_warmup_steps=0))
  manager.mark_step_begin()
  assert manager.similarity(torch.zeros(1, 4, 8), torch.ones(1, 4, 8), threshold=0.5) is False
  assert "0" not in manager.get_residual_diffs()
  assert manager.get_accumulated_residual_diff() == 0.0


@pytest.mark.parametrize(
  "reference,probe,similar,recorded",
  [
    # One zero reference token changed: nothing is recorded, and the step is not cacheable.
    pytest.param([0.0, 1.0, 1.0, 1.0], [0.6, 1.0, 1.0, 1.0],
                 False,
                 None,
                 id="one-changed-zero-reference-token"),
    pytest.param(
      [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 3.0, 3.0], False, None, id="changed-zero-reference-tokens"),
    # Unchanged zero reference tokens (0/0) are simply not selected.
    pytest.param(
      [1.0, 1.0, 0.0, 0.0], [1.6, 1.6, 0.0, 0.0], False, 0.6, id="unchanged-zero-reference-tokens"),
    # Changed zero reference tokens stay important: they weigh on the reference mean.
    pytest.param([1.0, 1.0, 0.0, 0.0], [1.6, 1.6, 3.0, 3.0], False, 3.6, id="mixed"),
  ],
)
def test_token_level_diff_with_zero_reference_tokens(reference, probe, similar, recorded):
  """Zero reference tokens neither leak nan or inf into the statistics nor get ignored.

  Every token carries one value in all of its features, so the per-token means are those values.
  """

  def tokens(values):
    return torch.tensor(values).reshape(1, 4, 1).expand(1, 4, 8).contiguous()

  manager = _manager(
    DBCacheConfig(max_warmup_steps=0),
    extra_cache_config=ExtraCacheConfig(important_condition_threshold=0.5),
  )
  manager.mark_step_begin()
  assert manager.similarity(tokens(reference), tokens(probe), threshold=0.5) is similar
  diffs = manager.get_residual_diffs()
  assert all(math.isfinite(value) for value in diffs.values()), diffs
  assert math.isfinite(manager.get_accumulated_residual_diff())
  if recorded is None:
    assert diffs == {}
    assert manager.get_accumulated_residual_diff() == 0.0
  else:
    assert diffs == {"0": pytest.approx(recorded)}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("condition", [0.125, 0.5, 0.9])
def test_important_token_diff_matches_selected_features(dtype, condition):
  """Compare dense, partial and empty selections with explicit feature indexing."""
  reference = torch.arange(1, 49, dtype=dtype).reshape(2, 8, 3).transpose(1, 2)
  scales = torch.tensor([0.25, 0.5, 0.75], dtype=dtype).reshape(1, 3, 1)
  probe = reference * (1 - scales)
  delta = (reference - probe).abs()
  selected = delta.mean(-1) / reference.abs().mean(-1) > condition
  if selected.any():
    expected = delta[selected].mean().item() / reference[selected].abs().mean().item()
  else:
    expected = delta.mean().item() / reference.abs().mean().item()

  manager = _manager(DBCacheConfig(max_warmup_steps=0),
                     ExtraCacheConfig(important_condition_threshold=condition))
  manager.mark_step_begin()
  assert manager.similarity(reference, probe, threshold=0.6) is (expected < 0.6)
  assert manager.get_residual_diffs()["0"] == pytest.approx(expected)


def test_important_token_diff_avoids_rounding_twice_in_bfloat16():
  """Rounding each token before averaging would turn a hit into a miss."""
  reference = torch.full((1, 2, 3), 64.0, dtype=torch.bfloat16)
  delta = torch.tensor([[[25, 59, 24], [8, 43, 13]]], dtype=torch.bfloat16)
  manager = _manager(DBCacheConfig(max_warmup_steps=0),
                     ExtraCacheConfig(important_condition_threshold=0.1))
  manager.mark_step_begin()
  # The feature mean is 28.625 in bf16. Averaging rounded token means gives 28.75.
  assert manager.similarity(reference, reference - delta, threshold=0.448) is True
  assert manager.get_residual_diffs()["0"] == 28.625 / 64


def test_important_token_diff_ignores_unselected_non_finite_values():
  """Multiplying by a zero mask would let an unselected NaN poison the reduction."""
  manager = _manager(DBCacheConfig(max_warmup_steps=0),
                     ExtraCacheConfig(important_condition_threshold=0.25))
  manager.mark_step_begin()
  reference = torch.ones(1, 2, 3)
  probe = torch.tensor([[[float("nan")] * 3, [1.5] * 3]])
  assert manager.similarity(reference, probe, threshold=0.6) is True
  assert manager.get_residual_diffs() == {"0": 0.5}


@pytest.mark.parametrize("peer_selected,expected", [(True, 0.5), (False, 0.125)])
def test_cfg_important_token_fallback_uses_the_whole_branch(peer_selected, expected):
  """A local shard without matches must still defer to selected tokens on a peer."""
  manager = _manager(DBCacheConfig(max_warmup_steps=0),
                     ExtraCacheConfig(important_condition_threshold=0.25))
  manager.mark_step_begin()
  branch = object()

  def reduce(stats, op, group):
    assert group is branch
    if stats.numel() == 5:
      # The local shard contributes two unchanged features. The peer has six.
      peer = [3, 6, 6, 3, 6] if peer_selected else [0, 0, 0, 1, 6]
      stats.add_(stats.new_tensor(peer))

  local = torch.ones(1, 1, 2)
  with mock.patch("torch.distributed.all_reduce", side_effect=reduce):
    hit = manager.cfg_parallel_similarity(local, local, threshold=0.3, process_group=branch)
  assert hit is (expected < 0.3)
  assert manager.get_residual_diffs()["0"] == pytest.approx(expected)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_add_residual_diff_drops_non_finite_values(value):
  """A non-finite diff would poison the per-step statistics and the accumulated threshold."""

  manager = _manager(DBCacheConfig(max_warmup_steps=0))
  manager.mark_step_begin()
  manager.add_residual_diff(value)
  assert manager.get_residual_diffs() == {}
  assert manager.get_accumulated_residual_diff() == 0.0

  # A finite diff on a later step is recorded as usual.
  manager.mark_step_begin()
  manager.add_residual_diff(0.25)
  assert manager.get_residual_diffs() == {"1": 0.25}
  assert manager.get_accumulated_residual_diff() == 0.25


@pytest.mark.parametrize("threshold", [0.5, 1.0])
def test_can_cache_skips_similarity_when_the_shapes_differ(threshold):
  """The shape guard in `can_cache` is the only protection for class-level patches.

  `threshold >= 1.0` included: a patched `similarity` may answer "always similar" before it ever
  compares the shapes.
  """

  manager = _manager(DBCacheConfig(max_warmup_steps=0))
  manager.mark_step_begin()
  manager.set_Fn_buffer(torch.ones(1, 4, 8), prefix=FN_PREFIX)
  manager.mark_step_begin()
  manager.similarity = mock.Mock(side_effect=AssertionError("similarity must not run"))

  assert manager.can_cache(torch.ones(1, 5, 8), prefix=FN_PREFIX, threshold=threshold) is False
  assert manager.similarity.call_count == 0
  assert manager.get_residual_diffs()["1"] == -2.0


def test_zero_reference_step_does_not_block_later_hits():
  """A zero-reference step records nothing, so the accumulated guard stays clean afterwards."""

  manager = _manager(DBCacheConfig(max_warmup_steps=0))
  manager.mark_step_begin()
  manager.set_Fn_buffer(torch.zeros(1, 4, 8), prefix=FN_PREFIX)
  manager.mark_step_begin()
  assert manager.can_cache(torch.ones(1, 4, 8), prefix=FN_PREFIX, threshold=0.5) is False
  assert all(math.isfinite(value) for value in manager.get_residual_diffs().values())

  manager.current_context.cache_config.max_accumulated_residual_diff_threshold = 0.01
  manager.mark_step_begin()
  manager.set_Fn_buffer(torch.ones(1, 4, 8), prefix=FN_PREFIX)
  manager.mark_step_begin()
  assert manager.can_cache(torch.ones(1, 4, 8), prefix=FN_PREFIX, threshold=0.5) is True


def test_zero_threshold_keeps_its_sentinel_on_a_mismatched_shape():
  """The `threshold <= 0` short circuit still wins over the shape comparison."""

  manager = _manager(DBCacheConfig(max_warmup_steps=0))
  manager.mark_step_begin()
  assert manager.similarity(torch.zeros(1, 4, 8), torch.zeros(1, 5, 8), threshold=0.0) is False
  recorded = manager.get_residual_diffs()["0"]
  # `-0.0 == 0.0` holds in Python, so the sign is what tells the sentinel apart.
  assert math.copysign(1.0, recorded) < 0


@pytest.mark.parametrize(
  "threshold,similar,sentinel",
  [(1.0, True, -1.0), (2.0, True, -1.0), (0.0, False, -0.0)],
)
def test_seacache_threshold_bypass_answers_before_any_shape_comparison(
    threshold, similar, sentinel):
  """SeaCache keeps the two threshold sentinels although its probes legitimately differ in shape.

  The anchor covers the whole sequence while a context-parallel probe is a local shard, so a
  `threshold >= 1.0` call must not be handed to a shape comparison.
  """

  manager = _manager(
    DBCacheConfig(
      max_warmup_steps=0,
      enable_seacache=True,
      seacache_feature_shape=(2, 2),
      seacache_ab_schedule=((0.9, 0.1), (0.8, 0.2)),
    ))
  manager.mark_step_begin()
  anchor, shard = torch.ones(1, 4, 8), torch.ones(1, 2, 8)

  assert manager.seacache_similarity(anchor, shard, threshold=threshold) is similar

  recorded = manager.get_residual_diffs()["0"]
  assert recorded == sentinel
  assert math.copysign(1.0, recorded) == math.copysign(1.0, sentinel)


class _DeterministicEncoderBlock(torch.nn.Module):
  """A Pattern 4 / 5 block whose outputs are a fixed scale of its single input."""

  def __init__(self, hidden_scale: float = 2.0, encoder_scale: float = 3.0, h_first: bool = True):
    super().__init__()
    self.hidden_scale = hidden_scale
    self.encoder_scale = encoder_scale
    self.h_first = h_first

  def forward(
    self,
    hidden_states: torch.Tensor,
    *args,
    **kwargs,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    hidden_out = hidden_states * self.hidden_scale
    encoder_out = hidden_states * self.encoder_scale
    if self.h_first:
      return hidden_out, encoder_out
    return encoder_out, hidden_out


def _encoder_block_manager(cache_type: str, **cache_config):
  values = dict(Fn_compute_blocks=1, Bn_compute_blocks=0)
  values.update(cache_config)
  manager = CachedContextManager()
  context = manager.new_context(
    name="encoder_probe",
    cache_config=DBCacheConfig(**values),
    calibrator_config=CalibratorConfig(
      enable_calibrator=False,
      enable_encoder_calibrator=True,
      calibrator_cache_type=cache_type,
    ),
  )
  manager.set_context(context)
  return manager, context


def _encoder_module(pattern, manager, context):
  return CachedBlocks_Pattern_3_4_5(
    transformer_blocks=torch.nn.ModuleList(
      [_DeterministicEncoderBlock(h_first=pattern == ForwardPattern.Pattern_4) for _ in range(2)]),
    forward_pattern=pattern,
    cache_prefix="encoder_probe",
    cache_context=context,
    context_manager=manager,
  )


def _run_encoder_probe(pattern):
  h_first = pattern == ForwardPattern.Pattern_4
  manager, context = _encoder_block_manager("hidden_states")
  written = []
  original = manager.set_Bn_encoder_buffer

  def spy(buffer, prefix="Bn"):
    written.append(buffer.clone())
    return original(buffer, prefix=prefix)

  manager.set_Bn_encoder_buffer = spy
  module = CachedBlocks_Pattern_3_4_5(
    transformer_blocks=torch.nn.ModuleList(
      [_DeterministicEncoderBlock(h_first=h_first) for _ in range(2)]),
    forward_pattern=pattern,
    cache_prefix="encoder_probe",
    cache_context=context,
    context_manager=manager,
  )
  hidden_states = torch.randn(1, 4, 8)
  module(hidden_states=hidden_states)
  assert len(written) == 1, written
  return hidden_states, written[0]


@pytest.mark.parametrize("pattern", [ForwardPattern.Pattern_4, ForwardPattern.Pattern_5])
def test_encoder_non_residual_branch_stores_the_encoder_hidden_states(pattern):
  """With `calibrator_cache_type="hidden_states"` the buffer must hold the states themselves."""

  hidden_states, written = _run_encoder_probe(pattern)
  # One Fn block then one middle block, both scaling by the encoder scale.
  expected = hidden_states * 2.0 * 3.0
  assert torch.equal(written, expected)
  # The residual (`encoder_after - encoder_before`) is a different tensor on purpose.
  assert not torch.equal(written, hidden_states * 3.0 * (2.0 - 1.0))


@pytest.mark.parametrize("pattern", [ForwardPattern.Pattern_4, ForwardPattern.Pattern_5])
def test_encoder_residual_branch_keeps_writing_the_residual(pattern):
  """The residual branch is unchanged: it still stores the encoder residual."""

  h_first = pattern == ForwardPattern.Pattern_4
  manager, context = _encoder_block_manager("residual")
  written = []
  original = manager.set_Bn_encoder_buffer

  def spy(buffer, prefix="Bn"):
    written.append(buffer.clone())
    return original(buffer, prefix=prefix)

  manager.set_Bn_encoder_buffer = spy
  module = CachedBlocks_Pattern_3_4_5(
    transformer_blocks=torch.nn.ModuleList(
      [_DeterministicEncoderBlock(h_first=h_first) for _ in range(2)]),
    forward_pattern=pattern,
    cache_prefix="encoder_probe",
    cache_context=context,
    context_manager=manager,
  )
  hidden_states = torch.randn(1, 4, 8)
  module(hidden_states=hidden_states)
  assert len(written) == 1, written
  assert torch.equal(written[0], hidden_states * 3.0 * (2.0 - 1.0))


@pytest.mark.parametrize("pattern", [ForwardPattern.Pattern_4, ForwardPattern.Pattern_5])
def test_cached_step_returns_the_encoder_hidden_states_it_stored(pattern):
  """Write side and read side agree: a cached step hands back what the compute step stored."""

  manager, context = _encoder_block_manager("hidden_states", max_warmup_steps=0)
  module = _encoder_module(pattern, manager, context)
  hidden_states = torch.randn(1, 4, 8)

  computed = module(hidden_states=hidden_states)
  cached = module(hidden_states=hidden_states)

  assert context.get_cached_steps() == [1]
  for expected, actual in zip(computed, cached):
    assert torch.equal(actual, expected)
  # The second block scales its input, the first block's hidden output, by the encoder scale.
  assert any(torch.equal(output, hidden_states * 2.0 * 3.0) for output in computed)
