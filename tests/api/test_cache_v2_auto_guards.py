"""Guards that keep `auto=True` from silently caching a wrong surface under cache v2.

`AutoBlockAdapter` bypasses the adapter registry, so the registered `v2_contract` /
`v2_normalization` never reach it, and cache v2 wraps every block in place instead of collapsing
the block list. v2 therefore runs no loop-body check at all, which let a loop that accumulates
per-layer values and consumes them after the loop cache silently: the skipped blocks hand back the
same reconstructed tensor, so every accumulated slot collapses onto one value.

v2 keeps the upstream loop, so the loop-body operations that v1 rejects are still fine here. Only
the accumulation whose result is read after the loop is unsafe, and that is what these cases pin.

Usage:
  python -m pytest tests/api/test_cache_v2_auto_guards.py -q
"""

import logging

import pytest
import torch

import cache_dit
from cache_dit import AutoBlockAdapter, DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.block_adapters.block_adapters import BlockAdapter
from cache_dit.caching.v2.contracts import V2Contract


class _Block(torch.nn.Module):
  """A single-output block, so pattern inference never runs the hidden identity chain check."""

  def __init__(self, scale=1.0):
    super().__init__()
    self.linear = torch.nn.Linear(8, 8)
    self.scale = scale

  def forward(self, hidden_states, temb=None):
    self.last_scale = self.scale
    return self.linear(hidden_states) * self.scale


def _inputs():
  return {"hidden_states": torch.randn(1, 8)}


class _ConsumedAccumulationTransformer(torch.nn.Module):
  """Collects each layer's output and folds the collection into the result after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      collected.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _UnusedAccumulationTransformer(torch.nn.Module):
  """Collects each layer's output but never reads the collection afterwards."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      collected.append(hidden_states)
    return hidden_states


class _IndexAssignedAccumulationTransformer(torch.nn.Module):
  """Fills a pre-sized list by index and reads it after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = [None] * len(self.transformer_blocks)
    for index, block in enumerate(self.transformer_blocks):
      hidden_states = block(hidden_states)
      collected[index] = hidden_states
    return hidden_states + sum(collected) / len(collected)


class _StreamRewriteTransformer(torch.nn.Module):
  """Rebuilds the hidden stream between blocks, which v2 already refuses on the first hit."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(4)])
    self.residuals = torch.nn.Parameter(torch.ones(4, 1, 8))

  def forward(self, hidden_states, return_dict=False):
    for index, block in enumerate(self.transformer_blocks):
      hidden_states = block(hidden_states)
      hidden_states = hidden_states + self.residuals[index]
    return hidden_states


class _NestedAccumulationTransformer(torch.nn.Module):
  """Fills a collection inside an `if` and consumes it once that block has finished."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    if collected is not None:
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
        collected.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _AttributeAccumulationTransformer(torch.nn.Module):
  """Accumulates on `self` and reads the attribute back after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])
    self.collected = []

  def forward(self, hidden_states, return_dict=False):
    self.collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      self.collected.append(hidden_states)
    return hidden_states + sum(self.collected) / len(self.collected)


class _AugmentedAccumulationTransformer(torch.nn.Module):
  """Rebinds the collection with `+=` per layer and consumes it afterwards."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      collected += [hidden_states]
    return hidden_states + sum(collected) / len(collected)


class _GuardedAccumulationTransformer(torch.nn.Module):
  """Accumulates only inside a branch, which v2 still runs for every block."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      if hidden_states is not None:
        collected.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _NestedLoopAccumulationTransformer(torch.nn.Module):
  """Accumulates inside a second loop nested in the block loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      for _ in range(1):
        collected.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _EncoderBlock(torch.nn.Module):
  """A two-stream block, so an `encoder_name` conflict is observable."""

  def __init__(self):
    super().__init__()
    self.linear = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, encoder_hidden_states=None):
    encoder = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
    return self.linear(hidden_states) * 0.9, encoder * 0.9


class _EncoderStreamTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_EncoderBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states=None, return_dict=False):
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      hidden_states, encoder = block(hidden_states, encoder)
    return hidden_states


@pytest.fixture(autouse=True)
def _isolate_registry():
  """Restore the registry tables so a registered test adapter cannot leak."""

  adapters = dict(BlockAdapterRegister._adapters)
  owned = set(BlockAdapterRegister._owned_adapters)
  warned = set(BlockAdapterRegister._warned_owned_mismatch)
  try:
    yield
  finally:
    BlockAdapterRegister._adapters.clear()
    BlockAdapterRegister._adapters.update(adapters)
    BlockAdapterRegister._owned_adapters.clear()
    BlockAdapterRegister._owned_adapters.update(owned)
    BlockAdapterRegister._warned_owned_mismatch.clear()
    BlockAdapterRegister._warned_owned_mismatch.update(warned)


def test_v2_auto_rejects_accumulated_state_consumed_after_the_loop():
  """The skipped blocks replay one reconstructed value, so every slot collapses onto it."""

  with pytest.raises(ValueError, match=r"cannot be cached in v2.*fills .collected"):
    AutoBlockAdapter(transformer=_ConsumedAccumulationTransformer(),
                     probe_inputs=_inputs(),
                     probe_now=True,
                     cache_mode="v2")


def test_v2_auto_rejects_index_assigned_state_consumed_after_the_loop():
  """`values[i] = x` accumulates per layer exactly as `values.append(x)` does."""

  with pytest.raises(ValueError, match=r"cannot be cached in v2.*fills .collected"):
    AutoBlockAdapter(transformer=_IndexAssignedAccumulationTransformer(),
                     probe_inputs=_inputs(),
                     probe_now=True,
                     cache_mode="v2")


@pytest.mark.parametrize("factory", [
  _NestedAccumulationTransformer,
  _AttributeAccumulationTransformer,
  _AugmentedAccumulationTransformer,
  _GuardedAccumulationTransformer,
  _NestedLoopAccumulationTransformer,
])
def test_v2_auto_rejects_every_shape_of_consumed_accumulation(factory):
  """The consumer may sit outside the loop's own body, on `self`, behind `+=` or inside a branch.

  v2 runs the loop body for every block, so a guarded accumulation fills its slots with the same
  reconstructed value on a hit just as an unguarded one does -- the v1 reason for skipping branches
  (its collapsed loop may never take them) does not hold here.
  """

  with pytest.raises(ValueError, match=r"cannot be cached in v2"):
    AutoBlockAdapter(transformer=factory(), probe_inputs=_inputs(), probe_now=True, cache_mode="v2")
  # The v1 message also names `collected`, so the v2 wording is what tells the two guards apart.
  try:
    AutoBlockAdapter(transformer=factory(), probe_inputs=_inputs(), probe_now=True, cache_mode="v2")
  except ValueError as exc:
    assert "per layer, and" in str(exc), f"the v2 accumulation guard did not fire: {exc}"


def test_v2_auto_keeps_accumulated_state_that_is_never_read():
  """V2 runs the loop body per block, so an unused accumulation stays correct and cacheable."""

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(mode="v2",
                                                              Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  inputs = _inputs()
  with torch.no_grad():
    for _ in range(3):
      transformer(**inputs)

  stats = cache_dit.summary(adapter, details=True, logging=False)
  assert any(getattr(entry, "accumulated_cached_steps", 0) > 0 for entry in stats), (
    "v2 auto never cached, so the unused-accumulation case did not exercise cache dispatch")
  cache_dit.disable_cache(adapter)


def test_v2_auto_still_fails_on_the_first_hit_when_the_stream_is_rewritten():
  """The new accumulation guard must not swallow the existing transport guard."""

  import cache_dit

  transformer = _StreamRewriteTransformer()
  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(mode="v2",
                                                              Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  inputs = _inputs()
  with torch.no_grad():
    transformer(**inputs)
    with pytest.raises(RuntimeError, match="transformed hidden_states"):
      transformer(**inputs)
  cache_dit.disable_cache(adapter)


def test_v1_auto_still_rejects_accumulated_state_read_after_the_loop():
  """V1 keeps the full loop-body rejection; the narrow v2 criterion must not weaken it."""

  with pytest.raises(ValueError, match=r"mutates a container per layer"):
    AutoBlockAdapter(transformer=_UnusedAccumulationTransformer(),
                     probe_inputs=_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_v2_auto_inherits_a_consistent_registry_contract():
  """A registered contract whose stream names match the probe is adopted."""

  transformer = _UnusedAccumulationTransformer()

  @BlockAdapterRegister.register("_GuardProbe")
  def _factory(pipe, **kwargs):
    return BlockAdapter(
      transformer=pipe.transformer if hasattr(pipe, "transformer") else pipe,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=__import__("cache_dit").ForwardPattern.Pattern_3,
      v2_contract=V2Contract(hidden_name="hidden_states", encoder_name=None),
      **kwargs,
    )

  class _GuardProbe(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      collected = []
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
        collected.append(hidden_states)
      return hidden_states

  probed = _GuardProbe(transformer)
  adapter = AutoBlockAdapter(transformer=probed,
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.v2_contract.encoder_name is None, (
    "the registered encoder_name=None was not inherited, so the probe kept the default two-stream "
    "contract")


def test_v2_auto_rejects_a_registry_contract_that_contradicts_the_probe():
  """A registered contract naming a stream the probe never saw must not be adopted silently."""

  transformer = _UnusedAccumulationTransformer()

  @BlockAdapterRegister.register("_GuardConflict")
  def _factory(pipe, **kwargs):
    return BlockAdapter(
      transformer=pipe.transformer if hasattr(pipe, "transformer") else pipe,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=__import__("cache_dit").ForwardPattern.Pattern_3,
      v2_contract=V2Contract(hidden_name="x", encoder_name=None),
      **kwargs,
    )

  class _GuardConflict(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  probed = _GuardConflict(transformer)
  with pytest.raises(ValueError, match=r"hidden_name=.x. is not a block input"):
    AutoBlockAdapter(transformer=probed, probe_inputs=_inputs(), probe_now=True, cache_mode="v2")


def test_v2_auto_rejects_a_registry_contract_naming_an_absent_encoder():
  """The hidden name may match while the encoder name does not; that is a conflict too."""

  transformer = _EncoderStreamTransformer()

  @BlockAdapterRegister.register("_GuardEncoder")
  def _factory(pipe, **kwargs):
    return BlockAdapter(
      transformer=pipe.transformer if hasattr(pipe, "transformer") else pipe,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=__import__("cache_dit").ForwardPattern.Pattern_0,
      v2_contract=V2Contract(hidden_name="hidden_states", encoder_name="audio_hidden_states"),
      **kwargs,
    )

  class _GuardEncoder(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, encoder_hidden_states=None, return_dict=False):
      encoder = encoder_hidden_states
      for block in self.transformer_blocks:
        hidden_states, encoder = block(hidden_states, encoder)
      return hidden_states

  probed = _GuardEncoder(transformer)
  with pytest.raises(ValueError, match=r"encoder_name=.audio_hidden_states. is not a block input"):
    AutoBlockAdapter(transformer=probed,
                     probe_inputs={
                       "hidden_states": torch.randn(1, 8),
                       "encoder_hidden_states": torch.randn(1, 8)
                     },
                     probe_now=True,
                     cache_mode="v2")


def test_v2_auto_keeps_the_probe_contract_when_a_factory_asserts():
  """A factory that can not build its adapter is not a contract conflict."""

  transformer = _UnusedAccumulationTransformer()

  @BlockAdapterRegister.register("_GuardBroken")
  def _factory(pipe, **kwargs):
    raise AssertionError("this factory only accepts its own pipeline")

  class _GuardBroken(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(transformer=_GuardBroken(transformer),
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.v2_contract == V2Contract()


def test_v2_auto_does_not_overwrite_a_contract_the_caller_passed():
  """An explicit contract outranks the registry: overwriting it would drop `force_compute_all`.

  The registered contract carries a non-default field on purpose: inheriting it would replace the
  caller's, so the assertion only bites when the registry really has something to offer.
  """

  transformer = _UnusedAccumulationTransformer()

  @BlockAdapterRegister.register("_GuardExplicit")
  def _factory(pipe, **kwargs):
    return BlockAdapter(
      transformer=pipe.transformer if hasattr(pipe, "transformer") else pipe,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=__import__("cache_dit").ForwardPattern.Pattern_3,
      v2_contract=V2Contract(encoder_name=None),
      **kwargs,
    )

  class _GuardExplicit(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(transformer=_GuardExplicit(transformer),
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2",
                             v2_contract=V2Contract(force_compute_all=True))
  assert adapter.v2_contract.force_compute_all is True, (
    "the registered contract overwrote the one the caller passed, so a surface that must compute "
    "in full would be cached")
  assert adapter.v2_contract.encoder_name == "encoder_hidden_states", (
    "the registered contract was adopted over the caller's")


def _plain_adapter(transformer):
  import cache_dit

  return BlockAdapter(transformer=transformer,
                      blocks=transformer.transformer_blocks,
                      blocks_name="transformer_blocks",
                      forward_pattern=cache_dit.ForwardPattern.Pattern_3)


def _v2_config():
  import cache_dit

  return cache_dit.DBCacheConfig(mode="v2",
                                 Fn_compute_blocks=1,
                                 Bn_compute_blocks=1,
                                 residual_diff_threshold=1e9,
                                 max_warmup_steps=1)


def test_v2_refuses_a_transformer_compiled_with_fullgraph():
  """A full graph can not represent the per-block Python schedule, so enable has to say so.

  Left to Dynamo the failure surfaces while tracing, as `Unsupported: Skip calling
  torch.compiler.disable()d function` -- after the dispatchers were installed, and naming neither
  v2 nor the compile flag. `torch.compile(module)` returns a new `OptimizedModule` and only marks
  the original, so the guard reads the wrapper the caller keeps -- here the adapter's own pipeline
  holds it, as a real pipeline does.
  """

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  compiled = torch.compile(transformer, fullgraph=True)

  class _HolderPipe:

    def __init__(self, inner):
      self.transformer = inner

  adapter = _plain_adapter(transformer)
  adapter.pipe = _HolderPipe(compiled)
  with pytest.raises(ValueError, match="already compiled with fullgraph=True"):
    cache_dit.enable_cache(adapter, cache_config=_v2_config())


def test_v2_refuses_an_in_place_fullgraph_compilation():
  """`module.compile(fullgraph=True)` binds the flag to the module itself."""

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  transformer.compile(fullgraph=True)
  with pytest.raises(ValueError, match="already compiled with fullgraph=True"):
    cache_dit.enable_cache(_plain_adapter(transformer), cache_config=_v2_config())


def test_v2_refuses_a_fullgraph_marker_that_appears_before_the_first_forward():
  """A compile marker placed after assembly is refused at install time without installation."""

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  adapter = _plain_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_v2_config())
  installer = transformer._cache_dit_v2_installer

  class _Context:

    fullgraph = True

  transformer.dynamo_ctx = _Context()
  with pytest.raises(ValueError, match="already compiled with fullgraph=True"):
    transformer(**_inputs())
  assert installer.installed is False
  assert installer.released is True
  cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("style", ["returned", "in_place"])
def test_v2_keeps_a_non_fullgraph_compilation(style):
  """A graph break is all v2 needs, so `fullgraph=False` has to stay usable and actually cache.

  The returned wrapper is kept on the pipeline and the compiled module is run, so this fails both
  when the guard refuses a graph it should accept and when a non-fullgraph compile leaves v2 unable
  to dispatch.
  """

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  adapter = _plain_adapter(transformer)
  if style == "returned":
    # Keep the wrapper on the pipeline the adapter already carries, so `disable_cache` still finds
    # the context it installed; replacing `pipe` outright would strand it.
    adapter.pipe.compiled_transformer = torch.compile(transformer, fullgraph=False)
  else:
    transformer.compile(fullgraph=False)

  cache_dit.enable_cache(adapter, cache_config=_v2_config())
  inputs = _inputs()
  with torch.no_grad():
    for _ in range(3):
      transformer(**inputs)

  assert transformer._cache_dit_v2_installer.installed is True
  stats = cache_dit.summary(adapter, details=True, logging=False)
  assert any(getattr(entry, "accumulated_cached_steps", 0) > 0
             for entry in stats), ("a non-fullgraph compile left v2 unable to cache")
  cache_dit.disable_cache(adapter)


def test_v2_auto_probes_and_caches_a_parallel_model():
  """A deferred probe on an already-parallel transformer installs and caches like any other.

  The probe inherits the contract first; with the parallel refusal gone, a planner that rewrote the
  block forward does not stop the per-block dispatch.
  """

  import cache_dit

  transformer = _UnusedAccumulationTransformer()

  class _DeferredPipe:

    def __init__(self, inner):
      self.transformer = inner

    def __call__(self, **kwargs):
      return self.transformer(**kwargs)

  pipe = _DeferredPipe(transformer)
  transformer._is_parallelized = True

  adapter = AutoBlockAdapter(pipe=pipe, cache_mode="v2")
  cache_dit.enable_cache(adapter, cache_config=_v2_config())

  pipe(hidden_states=torch.randn(1, 8))
  pipe(hidden_states=torch.randn(1, 8))

  assert getattr(transformer, "_cache_dit_v2_installer", None) is not None
  assert getattr(transformer, "_is_cached", False)


def test_requested_parallel_axes_are_published_and_restored():
  """The axes are published for the duration of one `enable_cache` call and restored after it.

  Reading an environment variable instead would make the natural command line depend on a process-
  level switch, so a registered adapter asks what this call requested.
  """

  from cache_dit.caching.parallel_request import (requested_parallel_axes,
                                                  reset_requested_parallel_axes,
                                                  set_requested_parallel_axes)

  assert requested_parallel_axes() is None
  token = set_requested_parallel_axes(frozenset({"cp_ulysses"}))
  try:
    assert requested_parallel_axes() == frozenset({"cp_ulysses"})
  finally:
    reset_requested_parallel_axes(token)
  assert requested_parallel_axes() is None, "the axes leaked past the scope"


def test_requested_parallel_axes_name_every_axis():
  """The published axes are the ones the coordinator later reads, not a subset."""

  from cache_dit.caching.parallel_request import axes_of

  class _Config:

    def __init__(self, **degrees):
      self.ulysses_size = degrees.get("ulysses_size", 1)
      self.ring_size = degrees.get("ring_size", 1)
      self.tp_size = degrees.get("tp_size", 1)

  assert axes_of(None) == frozenset()
  assert axes_of(_Config()) == frozenset()
  assert axes_of(_Config(ulysses_size=2)) == frozenset({"cp_ulysses"})
  assert axes_of(_Config(ulysses_size=2, ring_size=2)) == frozenset({"cp_ulysses", "cp_ring"})
  assert axes_of(_Config(tp_size=4)) == frozenset({"tp"})
  assert axes_of(_Config(ulysses_size=2, tp_size=2)) == frozenset({"cp_ulysses", "tp"})


def test_v2_surface_allows_an_axis_that_needs_no_pass():
  """An axis a normalized surface allows but names no pass for must not be refused.

  A planner that only shards submodules inside a block leaves the contract alone, so requiring a
  normalization pass for it would refuse a combination the surface explicitly allows.
  """

  from cache_dit.caching.v2.contracts import V2Contract
  from cache_dit.caching.v2.coordinator import BlockCoordinator
  from cache_dit.normalization import NormalizedModelContract
  from cache_dit import ForwardPattern

  surface = NormalizedModelContract(surface_id="axis.probe",
                                    allowed_parallel_axes=frozenset({"tp"}),
                                    required_passes_by_axis=())
  contract = V2Contract(normalized_surface=surface)

  transformer = _UnusedAccumulationTransformer()

  class _TpOnlyConfig:

    ulysses_degree = 1
    ring_degree = 1
    tp_size = 2

  transformer._parallelism_config = _TpOnlyConfig()
  coordinator = BlockCoordinator(transformer=transformer,
                                 blocks=transformer.transformer_blocks,
                                 blocks_name="transformer_blocks",
                                 context_name="probe",
                                 context_manager=None,
                                 cache_config=_v2_config(),
                                 forward_pattern=ForwardPattern.Pattern_3,
                                 contract=contract)
  coordinator.validate_parallel()


def test_v2_surface_still_requires_a_named_pass():
  """Naming a pass for an axis keeps requiring it."""

  from cache_dit.caching.v2.contracts import V2Contract
  from cache_dit.caching.v2.coordinator import BlockCoordinator
  from cache_dit.normalization import NormalizedModelContract, PassRef
  from cache_dit import ForwardPattern

  surface = NormalizedModelContract(
    surface_id="axis.probe",
    allowed_parallel_axes=frozenset({"tp"}),
    required_passes_by_axis=(("tp", PassRef(name="axis.probe", version=1)), ),
  )
  contract = V2Contract(normalized_surface=surface)

  transformer = _UnusedAccumulationTransformer()

  class _TpOnlyConfig:

    ulysses_degree = 1
    ring_degree = 1
    tp_size = 2

  transformer._parallelism_config = _TpOnlyConfig()
  coordinator = BlockCoordinator(transformer=transformer,
                                 blocks=transformer.transformer_blocks,
                                 blocks_name="transformer_blocks",
                                 context_name="probe",
                                 context_manager=None,
                                 cache_config=_v2_config(),
                                 forward_pattern=ForwardPattern.Pattern_3,
                                 contract=contract)
  with pytest.raises(RuntimeError, match="requires normalization pass axis.probe@1"):
    coordinator.validate_parallel()


def test_enable_cache_publishes_parallel_axes_to_a_registered_adapter_factory():
  """The factory runs inside `enable_cache`, so it can read what this call asked to parallelize."""

  import cache_dit
  from cache_dit.distributed import ParallelismConfig

  seen = []

  @BlockAdapterRegister.register("_AxisProbe")
  def _factory(pipe, **kwargs):
    from cache_dit.caching.parallel_request import requested_parallel_axes

    seen.append(requested_parallel_axes())
    transformer = pipe.transformer
    return BlockAdapter(transformer=transformer,
                        blocks=transformer.transformer_blocks,
                        blocks_name="transformer_blocks",
                        forward_pattern=cache_dit.ForwardPattern.Pattern_3)

  class _AxisProbeTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(4)])

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  transformer = _AxisProbeTransformer()
  # No registered CP planner applies to this toy, so parallelism takes the already-parallelized
  # path and never needs a process group.
  transformer._is_parallelized = True
  cache_dit.enable_cache(transformer,
                         cache_config=_v2_config(),
                         parallelism_config=ParallelismConfig(ulysses_size=2))

  expected = [frozenset({"cp_ulysses"})]
  assert seen == expected, f"the adapter factory did not see the requested axes: {seen}"

  from cache_dit.caching.parallel_request import requested_parallel_axes

  assert requested_parallel_axes() is None, "the axes leaked past enable_cache"


def test_v2_auto_accepts_a_default_registered_contract_on_a_hidden_only_stack():
  """A hidden-only loop never reads `encoder_name`, so the default contract must not conflict.

  Qwen-Image 2.1's blocks take only `hidden_states` (encoder tokens are merged before the block
  loop), while its registered adapter keeps the default `V2Contract(encoder_name=...)`.
  """

  import cache_dit

  transformer = _UnusedAccumulationTransformer()

  @BlockAdapterRegister.register("_GuardHiddenOnly")
  def _factory(pipe, **kwargs):
    return BlockAdapter(
      transformer=pipe.transformer if hasattr(pipe, "transformer") else pipe,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=cache_dit.ForwardPattern.Pattern_3,
      v2_contract=V2Contract(),
      **kwargs,
    )

  class _GuardHiddenOnly(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(transformer=_GuardHiddenOnly(transformer),
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.forward_pattern == [cache_dit.ForwardPattern.Pattern_3]
  assert adapter.v2_contract == V2Contract()


class _RebindAccumulationTransformer(torch.nn.Module):
  """Rebinds a collection with a list-plus expression per layer and consumes it afterwards."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      collected = collected + [hidden_states]
    return hidden_states + sum(collected) / len(collected)


class _StarredRebindAccumulationTransformer(torch.nn.Module):
  """Rebinds a collection by unpacking its previous value into a fresh list."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      collected = [*collected, hidden_states]
    return hidden_states + sum(collected) / len(collected)


class _AttributeRebindAccumulationTransformer(torch.nn.Module):
  """Rebinds an instance attribute with a per-layer value and reads it after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])
    self.collected = []

  def forward(self, hidden_states, return_dict=False):
    self.collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      self.collected = self.collected + [hidden_states]
    return hidden_states + sum(self.collected) / len(self.collected)


class _CounterLoopTransformer(torch.nn.Module):
  """Increments a loop-local counter and reads it after the loop; the loop still runs per block."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(4)])

  def forward(self, hidden_states, return_dict=False):
    block_id = 0
    for block in self.transformer_blocks:
      block_id += 1
      hidden_states = block(hidden_states)
    return hidden_states + block_id


class _DictKeyBlock(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.linear = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, temb=None, attn_kwargs=None):
    return self.linear(hidden_states)


class _DictKeyWriteTransformer(torch.nn.Module):
  """Writes an index-derived value into an argument dict; not stream-dependent."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_DictKeyBlock() for _ in range(4)])

  def forward(self, hidden_states, return_dict=False):
    attn_kwargs = {}
    for index_block, block in enumerate(self.transformer_blocks):
      attn_kwargs["kv_cache"] = index_block
      hidden_states = block(hidden_states, attn_kwargs=attn_kwargs)
    return hidden_states + attn_kwargs["kv_cache"]


class _InPlaceWriteTransformer(torch.nn.Module):
  """Writes into the evolving stream tensor in place; the transport guard owns this case."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(4)])

  def forward(self, hidden_states, return_dict=False):
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      hidden_states[:, :4] = hidden_states[:, :4] * 0.5
    return hidden_states


class _AugmentedStreamTransformer(torch.nn.Module):
  """Adds a block result into the stream with `+=`; the stream itself is not a collection."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(4)])

  def forward(self, hidden_states, return_dict=False):
    for block in self.transformer_blocks:
      hidden_states += block(hidden_states)
    return hidden_states


@pytest.mark.parametrize("factory", [
  _RebindAccumulationTransformer,
  _StarredRebindAccumulationTransformer,
  _AttributeRebindAccumulationTransformer,
])
def test_v2_auto_rejects_rebinding_accumulation_consumed_after_the_loop(factory):
  """`collected = collected + [x]` and starred/attribute variants accumulate just like `append`."""

  with pytest.raises(ValueError, match=r"cannot be cached in v2.*fills .*collected"):
    AutoBlockAdapter(transformer=factory(), probe_inputs=_inputs(), probe_now=True, cache_mode="v2")


@pytest.mark.parametrize("factory", [
  _CounterLoopTransformer,
  _DictKeyWriteTransformer,
  _InPlaceWriteTransformer,
  _AugmentedStreamTransformer,
])
def test_v2_auto_keeps_loop_local_values_and_stream_writes(factory):
  """Counters, index-keyed dict writes and in-place stream edits are not collection accumulation."""

  adapter = AutoBlockAdapter(transformer=factory(),
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]


def test_v2_auto_rejects_an_encoderless_registry_contract_on_a_two_stream_loop():
  """`encoder_name=None` on a loop the probe saw as two-stream would bind only the hidden stream."""

  import cache_dit

  transformer = _EncoderStreamTransformer()

  @BlockAdapterRegister.register("_GuardEncoderless")
  def _factory(pipe, **kwargs):
    return BlockAdapter(
      transformer=pipe.transformer if hasattr(pipe, "transformer") else pipe,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=cache_dit.ForwardPattern.Pattern_0,
      v2_contract=V2Contract(hidden_name="hidden_states", encoder_name=None),
      **kwargs,
    )

  class _GuardEncoderless(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, encoder_hidden_states=None, return_dict=False):
      encoder = encoder_hidden_states
      for block in self.transformer_blocks:
        hidden_states, encoder = block(hidden_states, encoder)
      return hidden_states

  with pytest.raises(ValueError,
                     match=r"encoder_name=None contradicts the observed two-stream loop"):
    AutoBlockAdapter(transformer=_GuardEncoderless(transformer),
                     probe_inputs={
                       "hidden_states": torch.randn(1, 8),
                       "encoder_hidden_states": torch.randn(1, 8),
                     },
                     probe_now=True,
                     cache_mode="v2")


def test_deferred_auto_keeps_requested_axes_for_the_probe(monkeypatch):
  """A deferred probe resolves the registered contract with the axes its `enable_cache` asked
  for."""

  import cache_dit
  from cache_dit.caching import cache_interface
  from cache_dit.distributed import ParallelismConfig
  from diffusers import DiffusionPipeline

  seen = []

  class _AxisDeferredTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(4)])

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  @BlockAdapterRegister.register("_AxisDeferredPipe")
  def _factory(pipe, **kwargs):
    from cache_dit.caching.parallel_request import requested_parallel_axes

    axes = requested_parallel_axes() or frozenset()
    seen.append(axes)
    contract = (V2Contract(
      force_compute_inputs=frozenset({"marker"})) if "tp" in axes else V2Contract())
    return BlockAdapter(
      transformer=pipe.transformer,
      blocks=pipe.transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=cache_dit.ForwardPattern.Pattern_3,
      v2_contract=contract,
      **kwargs,
    )

  class _AxisDeferredPipe(DiffusionPipeline):

    def __init__(self):
      self.transformer = _AxisDeferredTransformer()

    def __call__(self, hidden_states, steps=3):
      output = hidden_states
      for _ in range(steps):
        output = self.transformer(hidden_states=output)
      return output

  def _fake_enable(transformers, parallelism_config, extra):
    for transformer in transformers:
      transformer._is_parallelized = True
      transformer._parallelism_config = parallelism_config
    return transformers

  monkeypatch.setattr(cache_interface, "_enable_parallelism", _fake_enable)
  pipe = _AxisDeferredPipe()
  config = cache_dit.DBCacheConfig(mode="v2",
                                   Fn_compute_blocks=1,
                                   Bn_compute_blocks=1,
                                   residual_diff_threshold=1e9,
                                   max_warmup_steps=1,
                                   num_inference_steps=3,
                                   enable_separate_cfg=False)
  cache_dit.enable_cache(pipe,
                         cache_config=config,
                         auto=True,
                         parallelism_config=ParallelismConfig(tp_size=2))
  try:
    output = pipe(hidden_states=torch.randn(1, 8), steps=3)
    assert output.shape == (1, 8)
    installer = pipe.transformer._cache_dit_v2_installer
    assert installer.block_adapter.v2_contract.force_compute_inputs == frozenset({"marker"})
    assert frozenset({"tp"}) in seen, f"the factory never saw the requested axes: {seen}"
  finally:
    cache_dit.disable_cache(pipe)
  from cache_dit.caching.parallel_request import requested_parallel_axes

  assert requested_parallel_axes() is None, "the deferred probe leaked the requested axes"


class _RenamedStreamTransformer(torch.nn.Module):
  """Rebinds a positional renamed stream per layer; this is not a collection accumulation."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    stream = hidden_states
    for block in self.transformer_blocks:
      stream = block(stream)
    return stream


class _RenamedKeywordStreamTransformer(torch.nn.Module):
  """Rebinds a renamed stream through the block's `hidden_states` keyword."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    stream = hidden_states
    for block in self.transformer_blocks:
      stream = block(hidden_states=stream)
    return stream


class _RenamedStreamAccumulationTransformer(torch.nn.Module):
  """Accumulates a renamed stream per layer and reads the collection afterwards."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    stream = hidden_states
    collected = []
    for block in self.transformer_blocks:
      stream = block(stream)
      collected.append(stream)
    return hidden_states + sum(collected) / len(collected)


class _NestedSubscriptAccumulationTransformer(torch.nn.Module):
  """Fills a nested container by index and consumes it after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = [[None] * len(self.transformer_blocks)]
    for index, block in enumerate(self.transformer_blocks):
      hidden_states = block(hidden_states)
      collected[0][index] = hidden_states
    return hidden_states + sum(collected[0]) / len(collected[0])


@pytest.mark.parametrize("factory", [
  _RenamedStreamTransformer,
  _RenamedKeywordStreamTransformer,
])
def test_v2_auto_accepts_a_renamed_stream_rebinding(factory):
  """`stream = block(stream)` is a stream alias, not a per-layer accumulation container."""

  adapter = AutoBlockAdapter(transformer=factory(),
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]


def test_v2_auto_rejects_accumulated_renamed_stream_consumed_after_the_loop():
  """The stream guard must follow a renamed stream into a per-layer collection."""

  with pytest.raises(ValueError, match=r"cannot be cached in v2.*fills .collected"):
    AutoBlockAdapter(transformer=_RenamedStreamAccumulationTransformer(),
                     probe_inputs=_inputs(),
                     probe_now=True,
                     cache_mode="v2")


def test_v2_auto_rejects_nested_subscript_accumulation_consumed_after_the_loop():
  """`collected[0][index] = value` mutates a nested container just like `collected[index] =`."""

  with pytest.raises(ValueError, match=r"cannot be cached in v2.*fills .collected"):
    AutoBlockAdapter(transformer=_NestedSubscriptAccumulationTransformer(),
                     probe_inputs=_inputs(),
                     probe_now=True,
                     cache_mode="v2")


class _AliasAccumulationTransformer(torch.nn.Module):
  """Mutates an alias of the collection and reads the original after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    folder = collected
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      folder.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _SubscriptContainerAccumulationTransformer(torch.nn.Module):
  """Mutates a container stored under a dict key and reads it after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    buffers = {"out": []}
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      buffers["out"].append(hidden_states)
    return hidden_states + sum(buffers["out"]) / len(buffers["out"])


class _DerivedConsumptionAccumulationTransformer(torch.nn.Module):
  """Consumes the collection only through a loop-local total returned after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    total = None
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      collected.append(hidden_states)
      total = sum(collected) / len(collected)
    return hidden_states + total


class _IndexMethodCallTransformer(torch.nn.Module):
  """Calls a method on the loop index; only the block callable is the block call."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block() for _ in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for index, block in enumerate(self.transformer_blocks):
      hidden_states = block(hidden_states)
      collected.append(index.bit_length())
    return hidden_states + sum(collected)


@pytest.mark.parametrize("factory", [
  _AliasAccumulationTransformer,
  _SubscriptContainerAccumulationTransformer,
  _DerivedConsumptionAccumulationTransformer,
])
def test_v2_auto_rejects_alias_subscript_and_derived_accumulation_consumption(factory):
  """Aliases, subscripted containers and loop-local derived consumers must not hide accumulation."""

  with pytest.raises(ValueError, match=r"cannot be cached in v2.*fills ."):
    AutoBlockAdapter(transformer=factory(), probe_inputs=_inputs(), probe_now=True, cache_mode="v2")


def test_v2_auto_does_not_treat_an_index_method_call_as_the_block_call():
  """`index.bit_length()` in the loop body is index-derived, not stream-derived."""

  adapter = AutoBlockAdapter(transformer=_IndexMethodCallTransformer(),
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]


def test_v2_auto_propagates_unexpected_factory_errors():
  """A programming error from a registered factory is not silently downgraded to stock."""

  transformer = _UnusedAccumulationTransformer()

  @BlockAdapterRegister.register("_GuardRuntimeError")
  def _factory(pipe, **kwargs):
    raise RuntimeError("factory exploded")

  class _GuardRuntimeError(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  with pytest.raises(RuntimeError, match="factory exploded"):
    AutoBlockAdapter(transformer=_GuardRuntimeError(transformer),
                     probe_inputs=_inputs(),
                     probe_now=True,
                     cache_mode="v2")


def test_v2_auto_probe_reads_explicit_contract_stream_names():
  """Without a surface, the probe reads the explicit contract's hidden/encoder names."""

  class _XBlock(torch.nn.Module):

    def forward(self, x):
      return x + 1

  class _XTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_XBlock() for _ in range(2)])

    def forward(self, hidden_states, return_dict=False):
      x = hidden_states
      for block in self.transformer_blocks:
        x = block(x)
      return x

  adapter = AutoBlockAdapter(
    transformer=_XTransformer(),
    probe_inputs=_inputs(),
    probe_now=True,
    cache_mode="v2",
    v2_contract=V2Contract(hidden_name="x", encoder_name=None),
  )
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.v2_contract.hidden_name == "x"


class _ClosureConsumerTransformer(torch.nn.Module):
  """Consumes the per-layer collection through a closure defined before the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []

    def fold():
      return sum(collected) / len(collected)

    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      collected.append(hidden_states)
    return hidden_states + fold()


class _SubscriptAliasTransformer(torch.nn.Module):
  """Aliases a container out of a dict key and accumulates through the alias."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    buffers = {"out": []}
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      slot = buffers["out"]
      slot.append(hidden_states)
    return hidden_states + sum(buffers["out"]) / len(buffers["out"])


class _StackAliasAccumulationTransformer(torch.nn.Module):
  """Binds the block stack to a local alias before looping over it."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    blocks = self.transformer_blocks
    collected = []
    for block in blocks:
      hidden_states = block(hidden_states)
      collected.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _StackAliasPureTransformer(torch.nn.Module):
  """A stack alias without accumulated state stays cacheable."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    blocks = self.transformer_blocks
    for block in blocks:
      hidden_states = block(hidden_states)
    return hidden_states


class _IndexRangeAccumulationTransformer(torch.nn.Module):
  """Walks the stack by index and accumulates each layer's output."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for index in range(len(self.transformer_blocks)):
      hidden_states = self.transformer_blocks[index](hidden_states)
      collected.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _IndexRangePureTransformer(torch.nn.Module):
  """An indexed loop with no accumulated state stays cacheable."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    for index in range(len(self.transformer_blocks)):
      hidden_states = self.transformer_blocks[index](hidden_states)
    return hidden_states


class _WhileAccumulationTransformer(torch.nn.Module):
  """Walks the stack with `while` and accumulates each layer's output."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    index = 0
    collected = []
    while index < len(self.transformer_blocks):
      hidden_states = self.transformer_blocks[index](hidden_states)
      collected.append(hidden_states)
      index += 1
    return hidden_states + sum(collected) / len(collected)


class _WhilePureTransformer(torch.nn.Module):
  """A while loop with no accumulated state stays cacheable."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    index = 0
    while index < len(self.transformer_blocks):
      hidden_states = self.transformer_blocks[index](hidden_states)
      index += 1
    return hidden_states


class _BlockAttributeAccumulationTransformer(torch.nn.Module):
  """Accumulates state a block exposes as an attribute (frozen when the block is skipped)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    scales = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      scales.append(block.last_scale)
    return hidden_states + sum(scales)


class _BlockAttributeTwoHopTransformer(torch.nn.Module):
  """A block-state read through a local variable is still an accumulation."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    scales = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      scale = block.last_scale
      scales.append(scale)
    return hidden_states + sum(scales)


class _BlockAttributeRewriteTransformer(torch.nn.Module):
  """Reading a block attribute without accumulating it stays cacheable."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states) * block.last_scale
    return hidden_states


class _BufferMutatingBlock(torch.nn.Module):
  """Updates a container attribute in forward; skipped blocks freeze it on a cache hit."""

  def __init__(self, scale=1.0):
    super().__init__()
    self.linear = torch.nn.Linear(8, 8)
    self.scale = scale
    self.buffer = []

  def forward(self, hidden_states):
    self.buffer.append(self.scale)
    return self.linear(hidden_states) * self.scale


class _MappingMutatingBlock(torch.nn.Module):
  """Updates a mapping attribute by subscript in forward."""

  def __init__(self, scale=1.0):
    super().__init__()
    self.linear = torch.nn.Linear(8, 8)
    self.scale = scale
    self.state = {}

  def forward(self, hidden_states):
    self.state["scale"] = self.scale
    return self.linear(hidden_states) * self.scale


class _AliasMutatingBlock(torch.nn.Module):
  """Mutates a container attribute through a local alias in forward."""

  def __init__(self, scale=1.0):
    super().__init__()
    self.linear = torch.nn.Linear(8, 8)
    self.scale = scale
    self.buffer = []

  def forward(self, hidden_states):
    buffer = self.buffer
    buffer.append(self.scale)
    return self.linear(hidden_states) * self.scale


class _StaticAttributeBlock(torch.nn.Module):
  """Only sets `scale` in __init__; reading it is static metadata, not per-forward state."""

  def __init__(self, scale=1.0):
    super().__init__()
    self.linear = torch.nn.Linear(8, 8)
    self.scale = scale

  def forward(self, hidden_states):
    return self.linear(hidden_states) * self.scale


class _BlockBufferAccumulationTransformer(torch.nn.Module):
  """Accumulates a container attribute a block mutates in forward."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_BufferMutatingBlock(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    scales = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      scales.append(block.buffer[-1])
    return hidden_states + sum(scales)


class _BlockMappingAccumulationTransformer(torch.nn.Module):
  """Accumulates a mapping attribute a block mutates by subscript."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_MappingMutatingBlock(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    scales = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      scales.append(block.state["scale"])
    return hidden_states + sum(scales)


class _BlockAliasBufferAccumulationTransformer(torch.nn.Module):
  """Accumulates a container attribute mutated through a local alias in forward."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_AliasMutatingBlock(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    scales = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      scales.append(block.buffer[-1])
    return hidden_states + sum(scales)


class _StaticAttributeReadTransformer(torch.nn.Module):
  """Reads an attribute set only in __init__; skipping a block leaves it unchanged."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_StaticAttributeBlock(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    scales = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      scales.append(block.scale)
    return hidden_states + sum(scales)


class _SetAddAccumulationTransformer(torch.nn.Module):
  """Accumulates into a set through `.add()`."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    seen = set()
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      seen.add(hidden_states.shape)
    return hidden_states + len(seen)


class _OtherMethodSelfAccumulationTransformer(torch.nn.Module):
  """Accumulates on `self` and consumes the attribute from another method."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])
    self.collected = []

  def forward(self, hidden_states, return_dict=False):
    self.collected = []
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
      self.collected.append(hidden_states)
    return hidden_states

  def fold(self):
    return sum(self.collected) / len(self.collected)


class _TupleBlockFirstTransformer(torch.nn.Module):
  """`for block, gate in zip(...)`: the block is the first tuple element."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])
    self.gates = [1.0, 1.0, 1.0, 1.0]

  def forward(self, hidden_states, return_dict=False):
    collected = []
    for block, gate in zip(self.transformer_blocks, self.gates):
      stream = block(hidden_states) * gate
      hidden_states = stream
      collected.append(stream)
    return hidden_states + sum(collected) / len(collected)


class _TupleBlockFirstAttributeTransformer(torch.nn.Module):
  """`zip` position mapping is the only way to know `block` is the block callable here."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])
    self.gates = [1.0, 1.0, 1.0, 1.0]

  def forward(self, hidden_states, return_dict=False):
    scales = []
    for block, gate in zip(self.transformer_blocks, self.gates):
      hidden_states = block(hidden_states) * gate
      scales.append(block.last_scale)
    return hidden_states + sum(scales)


class _RangeNIterationTransformer(torch.nn.Module):
  """`n = len(stack); for i in range(n)` with accumulation consumed after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    n = len(self.transformer_blocks)
    collected = []
    for index in range(n):
      hidden_states = self.transformer_blocks[index](hidden_states)
      collected.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _WhileNIterationTransformer(torch.nn.Module):
  """`while i < n` with accumulation consumed after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    n = len(self.transformer_blocks)
    index = 0
    collected = []
    while index < n:
      hidden_states = self.transformer_blocks[index](hidden_states)
      collected.append(hidden_states)
      index += 1
    return hidden_states + sum(collected) / len(collected)


class _ListAliasAccumulationTransformer(torch.nn.Module):
  """`blocks = list(self.transformer_blocks)` with accumulation consumed after the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    blocks = list(self.transformer_blocks)
    collected = []
    for block in blocks:
      hidden_states = block(hidden_states)
      collected.append(hidden_states)
    return hidden_states + sum(collected) / len(collected)


class _RangeIndexMethodTransformer(torch.nn.Module):
  """`index.bit_length()` inside a `range(len(stack))` loop is index-derived, not stream-derived."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block(1.0 + index) for index in range(4)])

  def forward(self, hidden_states, return_dict=False):
    mask = [0] * len(self.transformer_blocks)
    for index in range(len(self.transformer_blocks)):
      hidden_states = self.transformer_blocks[index](hidden_states)
      mask[index] = index.bit_length()
    return hidden_states + sum(mask)


@pytest.mark.parametrize("factory", [
  _ClosureConsumerTransformer,
  _SubscriptAliasTransformer,
  _StackAliasAccumulationTransformer,
  _IndexRangeAccumulationTransformer,
  _WhileAccumulationTransformer,
  _BlockAttributeAccumulationTransformer,
  _BlockAttributeTwoHopTransformer,
  _BlockBufferAccumulationTransformer,
  _BlockMappingAccumulationTransformer,
  _BlockAliasBufferAccumulationTransformer,
  _SetAddAccumulationTransformer,
  _OtherMethodSelfAccumulationTransformer,
  _TupleBlockFirstTransformer,
  _TupleBlockFirstAttributeTransformer,
  _RangeNIterationTransformer,
  _WhileNIterationTransformer,
  _ListAliasAccumulationTransformer,
])
def test_v2_auto_rejects_remaining_consumed_accumulation_shapes(factory):
  """Every previously-missed accumulation shape is rejected before caching."""

  with pytest.raises(ValueError, match=r"cannot be cached in v2"):
    AutoBlockAdapter(transformer=factory(), probe_inputs=_inputs(), probe_now=True, cache_mode="v2")


@pytest.mark.parametrize("factory", [
  _StackAliasPureTransformer,
  _IndexRangePureTransformer,
  _WhilePureTransformer,
  _BlockAttributeRewriteTransformer,
  _StaticAttributeReadTransformer,
])
def test_v2_auto_keeps_safe_loop_rewrites_cacheable(factory):
  """Aliases, indexed/while loops and block reads without accumulation stay cacheable."""

  adapter = AutoBlockAdapter(transformer=factory(),
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]


def test_v2_auto_keeps_range_index_method_call_cacheable():
  """The range branch excludes the loop index from block-callable candidates."""

  adapter = AutoBlockAdapter(transformer=_RangeIndexMethodTransformer(),
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]


class _KwargsEncoderBlock(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.linear = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, **kwargs):
    return self.linear(hidden_states) * 0.9, kwargs["encoder_hidden_states"] * 0.9


class _KwargsEncoderTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_KwargsEncoderBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states=None, return_dict=False):
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      hidden_states, encoder = block(hidden_states=hidden_states, encoder_hidden_states=encoder)
    return hidden_states


def test_v2_auto_accepts_encoder_passed_through_kwargs():
  """A `**kwargs` block receives `encoder_hidden_states` at the call site; that is its name."""

  transformer = _KwargsEncoderTransformer()

  @BlockAdapterRegister.register("_KwargsProbe")
  def _factory(pipe, **kwargs):
    return BlockAdapter(
      transformer=pipe.transformer if hasattr(pipe, "transformer") else pipe,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=__import__("cache_dit").ForwardPattern.Pattern_0,
      **kwargs,
    )

  class _KwargsProbe(_KwargsEncoderTransformer):
    pass

  adapter = AutoBlockAdapter(
    transformer=_KwargsProbe(),
    probe_inputs={
      "hidden_states": torch.randn(1, 8),
      "encoder_hidden_states": torch.randn(1, 8),
    },
    probe_now=True,
    cache_mode="v2",
  )
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.v2_contract == V2Contract()
  assert adapter.forward_pattern


def test_v2_auto_unreadable_signature_with_renamed_contract_fails_closed(monkeypatch, caplog):
  """An unreadable signature can not verify a renamed contract, while default names warn."""

  from cache_dit.caching.block_adapters import auto_block_adapters as auto_mod

  transformer = _UnusedAccumulationTransformer()
  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  adapter._probe_observed_names = []
  monkeypatch.setattr(auto_mod, "_block_input_names", lambda block: set())
  with pytest.raises(ValueError, match="could not be read to verify"):
    adapter._validate_contract_streams(V2Contract(hidden_name="x", encoder_name=None),
                                       [transformer])
  adapter._validate_contract_streams(V2Contract(), [transformer])
  assert "skipping the v2 contract stream checks" in caplog.text


def test_v2_auto_keeps_explicit_recipe_and_surface():
  """A caller-provided recipe/surface is kept and applied before the probe; registry never wins."""

  from cache_dit.normalization.contracts import NormalizationRecipe, NormalizedModelContract

  registered_surface = NormalizedModelContract(surface_id="guard.v2")
  registered_recipe = NormalizationRecipe(surface=registered_surface, passes=())
  caller_surface = NormalizedModelContract(surface_id="caller.v2")
  caller_recipe = NormalizationRecipe(surface=caller_surface, passes=())

  @BlockAdapterRegister.register("_RecipeProbe")
  def _factory(pipe, **kwargs):
    transformer = pipe.transformer if hasattr(pipe, "transformer") else pipe
    return BlockAdapter(
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=__import__("cache_dit").ForwardPattern.Pattern_3,
      v2_contract=V2Contract(normalized_surface=registered_surface),
      v2_normalization=registered_recipe,
      **kwargs,
    )

  class _RecipeProbe(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  transformer = _RecipeProbe(_UnusedAccumulationTransformer())
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=_inputs(),
    probe_now=True,
    cache_mode="v2",
    v2_contract=V2Contract(normalized_surface=caller_surface),
    v2_normalization=caller_recipe,
  )
  assert adapter.v2_normalization is caller_recipe
  assert adapter.v2_contract.normalized_surface.surface_id == "caller.v2"
  assert transformer._cache_dit_normalization.surface_id == "caller.v2"

  transformer2 = _RecipeProbe(_UnusedAccumulationTransformer())
  adapter2 = AutoBlockAdapter(
    transformer=transformer2,
    probe_inputs=_inputs(),
    probe_now=True,
    cache_mode="v2",
    v2_contract=V2Contract(normalized_surface=caller_surface),
  )
  assert adapter2.v2_contract.normalized_surface.surface_id == "caller.v2"
  assert adapter2.v2_normalization is None


def test_v2_auto_skips_registered_surface_without_recipe():
  """A registered surface without a recipe is skipped instead of resurrected at inheritance."""

  import cache_dit
  from cache_dit.normalization.contracts import NormalizedModelContract

  surface = NormalizedModelContract(surface_id="probe.v2")

  @BlockAdapterRegister.register("_NoRecipeProbe")
  def _factory(pipe, **kwargs):
    transformer = pipe.transformer if hasattr(pipe, "transformer") else pipe
    return BlockAdapter(
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=__import__("cache_dit").ForwardPattern.Pattern_3,
      v2_contract=V2Contract(normalized_surface=surface),
      **kwargs,
    )

  class _NoRecipeProbe(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  transformer = _NoRecipeProbe(_UnusedAccumulationTransformer())
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=_inputs(),
    probe_now=True,
    cache_mode="v2",
  )
  assert adapter.v2_contract.normalized_surface.surface_id == "stock"
  assert adapter.v2_normalization is None
  assert adapter.v2_unsupported_reason is None
  cache_dit.enable_cache(adapter, cache_config=_v2_config())
  assert getattr(transformer, "_is_cached", False)
  cache_dit.disable_cache(adapter)


def test_v2_auto_fails_closed_when_required_registered_surface_has_no_recipe():
  """A required surface without a recipe keeps the required-surface failure, not a stream
  conflict."""

  import cache_dit
  from cache_dit.normalization.contracts import NormalizedModelContract

  surface = NormalizedModelContract(surface_id="probe.v2")

  @BlockAdapterRegister.register("_NoRecipeRequiredProbe")
  def _factory(pipe, **kwargs):
    transformer = pipe.transformer if hasattr(pipe, "transformer") else pipe
    return BlockAdapter(
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=__import__("cache_dit").ForwardPattern.Pattern_3,
      v2_contract=V2Contract(normalized_surface=surface),
      v2_normalization_required=True,
      **kwargs,
    )

  class _NoRecipeRequiredProbe(torch.nn.Module):

    def __init__(self, inner):
      super().__init__()
      self.transformer_blocks = inner.transformer_blocks

    def forward(self, hidden_states, return_dict=False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(
    transformer=_NoRecipeRequiredProbe(_UnusedAccumulationTransformer()),
    probe_inputs=_inputs(),
    probe_now=True,
    cache_mode="v2",
  )
  assert adapter.v2_contract.normalized_surface.surface_id == "stock"
  assert adapter.v2_normalization is None
  assert "requires a registered normalized surface" in adapter.v2_unsupported_reason
  with pytest.raises(NotImplementedError, match="requires a registered normalized surface"):
    cache_dit.enable_cache(adapter, cache_config=_v2_config())


def test_v2_refuses_a_forward_wrapped_fullgraph_compilation():
  """`transformer.forward = torch.compile(..., fullgraph=True)` is caught at enable time."""

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  transformer.forward = torch.compile(transformer.forward, fullgraph=True)
  with pytest.raises(ValueError, match="already compiled with fullgraph=True"):
    cache_dit.enable_cache(_plain_adapter(transformer), cache_config=_v2_config())


def test_v2_refuses_a_block_level_fullgraph_compilation():
  """A block compiled in place with fullgraph=True is caught at enable time."""

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  transformer.transformer_blocks[0].compile(fullgraph=True)
  with pytest.raises(ValueError, match=r"transformer_blocks\.0.*fullgraph=True"):
    cache_dit.enable_cache(_plain_adapter(transformer), cache_config=_v2_config())


def test_v2_refuses_a_fullgraph_wrapper_held_in_a_pipeline_container():
  """A wrapper stored in a pipeline list is found as well."""

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  adapter = _plain_adapter(transformer)
  adapter.pipe.compiled_transformers = [torch.compile(transformer, fullgraph=True)]
  with pytest.raises(ValueError, match="already compiled with fullgraph=True"):
    cache_dit.enable_cache(adapter, cache_config=_v2_config())

  transformer2 = _UnusedAccumulationTransformer()
  adapter2 = _plain_adapter(transformer2)
  adapter2.pipe.holder = {"compiled": [torch.compile(transformer2, fullgraph=True)]}
  with pytest.raises(ValueError, match="already compiled with fullgraph=True"):
    cache_dit.enable_cache(adapter2, cache_config=_v2_config())


@pytest.mark.parametrize("style", ["forward", "block"])
def test_v2_keeps_non_fullgraph_forward_and_block_compilations(style):
  """`fullgraph=False` on an instance forward or a block must stay usable."""

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  if style == "forward":
    transformer.forward = torch.compile(transformer.forward, fullgraph=False)
  else:
    transformer.transformer_blocks[0].compile(fullgraph=False)
  adapter = _plain_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_v2_config())
  assert getattr(transformer, "_cache_dit_v2_installer", None) is not None
  cache_dit.disable_cache(adapter)


def test_v2_refuses_a_block_fullgraph_marker_before_the_first_forward():
  """A block compiled after assembly is refused at install time without installing."""

  import cache_dit

  transformer = _UnusedAccumulationTransformer()
  adapter = _plain_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_v2_config())
  installer = transformer._cache_dit_v2_installer
  transformer.transformer_blocks[0].compile(fullgraph=True)
  with pytest.raises(ValueError, match=r"transformer_blocks\.0.*fullgraph=True"):
    transformer(**_inputs())
  assert installer.installed is False
  assert installer.released is True
  cache_dit.disable_cache(adapter)


class _BudgetScaleBlock(torch.nn.Module):

  def __init__(self, scale):
    super().__init__()
    self.scale = torch.nn.Parameter(torch.tensor(scale))

  def forward(self, hidden_states):
    return hidden_states * self.scale


class _BudgetTwoStack(torch.nn.Module):

  def __init__(self, n1=5, n2=20):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_BudgetScaleBlock(1.0 + 0.01 * i) for i in range(n1)])
    self.single_transformer_blocks = torch.nn.ModuleList(
      [_BudgetScaleBlock(1.0 + 0.02 * i) for i in range(n2)])

  def forward(self, hidden_states):
    h = hidden_states
    for b in self.transformer_blocks:
      h = b(hidden_states=h)
    for b in self.single_transformer_blocks:
      h = b(hidden_states=h)
    return h


class _BudgetOneStack(torch.nn.Module):

  def __init__(self, n):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_BudgetScaleBlock(1.0 + 0.01 * i) for i in range(n)])

  def forward(self, hidden_states):
    h = hidden_states
    for b in self.transformer_blocks:
      h = b(hidden_states=h)
    return h


def test_b6_auto_default_fn8_two_stacks_skips_infeasible_without_modifying_fn(caplog):
  t = _BudgetTwoStack(n1=5, n2=20)
  x = torch.ones(2, 4)
  cfg = DBCacheConfig(max_warmup_steps=0, residual_diff_threshold=1e9)
  try:
    with caplog.at_level(logging.WARNING):
      cache_dit.enable_cache(t, cfg, auto=True)
      with torch.no_grad():
        t(hidden_states=x.clone())
        t(hidden_states=x.clone())
    assert cfg.Fn_compute_blocks == 8
    inst = t._cache_dit_v2_installer
    assert [c.blocks_name for c in inst.coordinators] == ["single_transformer_blocks"]
    assert inst.coordinators[0].num_blocks == 20
    assert "forward" not in t.transformer_blocks[0].__dict__
    assert any("Fn=8" in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)
    st = inst.coordinators[0].stats()
    assert st["cached_steps"] > 0 and st["compute_blocks"] < st["dispatch_blocks"]
  finally:
    cache_dit.disable_cache(t)


def test_b6_single_infeasible_stack_fails_closed_and_leaves_clean_model():
  torch.manual_seed(0)
  t = _BudgetOneStack(n=5)
  twin = _BudgetOneStack(n=5)
  twin.load_state_dict(t.state_dict())
  x = torch.randn(2, 4, generator=torch.Generator().manual_seed(3))
  try:
    with pytest.raises(ValueError) as exc_info:
      cache_dit.enable_cache(t, DBCacheConfig(max_warmup_steps=0), auto=True)
      with torch.no_grad():
        t(hidden_states=x.clone())
  finally:
    cache_dit.disable_cache(t)
  msg = str(exc_info.value)
  assert "Fn=8" in msg and "N=5" in msg and "max Fn for Fn + Bn < N is 4" in msg
  with torch.no_grad():
    assert torch.equal(t(hidden_states=x.clone()), twin(hidden_states=x.clone()))


def test_b6_explicit_include_infeasible_stack_hard_fails_and_leaves_clean_model():
  torch.manual_seed(0)
  t = _BudgetTwoStack(n1=5, n2=20)
  twin = _BudgetTwoStack(n1=5, n2=20)
  twin.load_state_dict(t.state_dict())
  x = torch.randn(2, 4, generator=torch.Generator().manual_seed(3))
  try:
    with pytest.raises(ValueError) as exc_info:
      cache_dit.enable_cache(t,
                             DBCacheConfig(max_warmup_steps=0),
                             auto=True,
                             include_blocks_names=["transformer_blocks"])
      with torch.no_grad():
        t(hidden_states=x.clone())
  finally:
    cache_dit.disable_cache(t)
  assert "transformer_blocks" in str(exc_info.value) and "Fn=8" in str(exc_info.value)
  with torch.no_grad():
    assert torch.equal(t(hidden_states=x.clone()), twin(hidden_states=x.clone()))


def test_b6_legal_low_skip_budget_warns_but_caches(caplog):
  t = _BudgetOneStack(n=9)
  cfg = DBCacheConfig(max_warmup_steps=0, residual_diff_threshold=1e9)
  try:
    with caplog.at_level(logging.WARNING):
      cache_dit.enable_cache(t, cfg, auto=True)
      with torch.no_grad():
        for _ in range(3):
          t(hidden_states=torch.ones(2, 4))
    inst = getattr(t, "_cache_dit_v2_installer", None)
    assert inst is not None
    st = inst.coordinators[0].stats()
    assert st["cached_steps"] > 0 and st["compute_blocks"] < st["dispatch_blocks"]
    assert (st["dispatch_blocks"] - st["compute_blocks"]) <= st["cached_steps"] * 1
    assert any("at most 1 block can be skipped" in r.getMessage() for r in caplog.records
               if r.levelno >= logging.WARNING)
  finally:
    cache_dit.disable_cache(t)


def test_b6_unknown_budget_direct_adapter_construction_does_not_filter():
  t = _BudgetOneStack(n=5)
  adapter = AutoBlockAdapter(transformer=t,
                             probe_inputs={"hidden_states": torch.ones(2, 4)},
                             cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]


def test_b6_prebuilt_adapter_large_fn_rejected_before_install():
  t = _BudgetOneStack(n=5)
  adapter = AutoBlockAdapter(transformer=t,
                             probe_inputs={"hidden_states": torch.ones(2, 4)},
                             cache_mode="v2")
  with pytest.raises(ValueError, match="at least one block can be skipped"):
    cache_dit.enable_cache(adapter, DBCacheConfig(mode="v2", Fn_compute_blocks=8))
  assert not hasattr(t, "_cache_dit_v2_installer")
  assert not getattr(t, "_is_cached", False)
  cache_dit.disable_cache(adapter)


def test_b6_legacy_auto_adapter_eager_path_records_skipped_reason_in_summary():
  legacy = BlockAdapter(transformer=_BudgetTwoStack(n1=5, n2=20), auto=True)
  t = legacy.transformer
  cfg = DBCacheConfig(max_warmup_steps=0, residual_diff_threshold=1e9)
  try:
    main = cache_dit.enable_cache(legacy, cfg, auto=True)
    assert BlockAdapter.flatten(main.blocks_name) == ["single_transformer_blocks"]
    assert cfg.Fn_compute_blocks == 8
    rep = cache_dit.summary(main, logging=False)[0].auto_stack_report
    assert [i["name"] for i in rep["skipped"] if "Fn=" in i["reason"]] == ["transformer_blocks"]
  finally:
    cache_dit.disable_cache(t)


def test_b6_v1_auto_does_not_apply_v2_budget_filter():
  t = _BudgetOneStack(n=5)
  cfg = DBCacheConfig(mode="v1", Fn_compute_blocks=4, Bn_compute_blocks=1, max_warmup_steps=0)
  try:
    cache_dit.enable_cache(t, cfg, auto=True)
    with torch.no_grad():
      t(hidden_states=torch.ones(2, 4))
    assert getattr(t, "_is_cached", False)
  finally:
    cache_dit.disable_cache(t)


class _SwitchBlock(torch.nn.Module):

  def __init__(self, scale):
    super().__init__()
    self.scale = scale

  def forward(self, hidden_states, extra=None, flag=False):
    out = hidden_states * self.scale
    if extra is not None:
      out = out + extra
    if flag:
      out = out * 2.0
    return out


class _SwitchTransformer(torch.nn.Module):

  def __init__(self, n=8):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_SwitchBlock(1.0 + 0.02 * i) for i in range(n)])

  def forward(self, hidden_states, gate=None, use_kv=False, step_tag=0):
    h = hidden_states
    for i, b in enumerate(self.transformer_blocks):
      extra = gate[i] if gate is not None else None
      h = b(h, extra=extra, flag=use_kv)
      bias = step_tag * i
      if bias:
        h = h + bias
    return h


def _switch_cfg(**extra):
  base = dict(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )
  base.update(extra)
  return DBCacheConfig(**base)


def test_auto_v2_optional_switch_forces_full_pass_and_matches_stock():
  t = _SwitchTransformer()
  stock = _SwitchTransformer()
  stock.load_state_dict(t.state_dict())
  cache_dit.enable_cache(t, _switch_cfg(), auto=True)
  try:
    coord = t._cache_dit_v2_installer.coordinators[0]
    assert "gate" in coord.auto_switch_inputs
    assert "step_tag" in coord.auto_switch_inputs
    # A plain block argument is forwarded to every block and not watched per layer.
    assert "use_kv" not in coord.auto_switch_inputs

    x = torch.randn(1, 6, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
      t(hidden_states=x)
      t(hidden_states=x)
      assert coord.stats()["cached_steps"] > 0

      cached_before = coord.stats()["cached_steps"]
      t(hidden_states=x, step_tag=0)
      assert coord.stats()["cached_steps"] == cached_before + 1

      g = [torch.full_like(x, 3.0 + 0.1 * i) for i in range(8)]
      forced_before = coord.stats()["forced_compute_passes"]
      cached_before = coord.stats()["cached_steps"]
      got = t(hidden_states=x, gate=g)
      exp = stock(hidden_states=x, gate=g)
      assert torch.equal(got, exp)
      assert coord.stats()["forced_compute_passes"] == forced_before + 1
      assert coord.stats()["cached_steps"] == cached_before

      for _ in range(4):
        t(hidden_states=x)
      assert coord.stats()["cached_steps"] > cached_before
  finally:
    cache_dit.disable_cache(t)


def test_auto_v2_optional_switch_deferred_pipe_probe():

  class _Pipe:

    def __init__(self, t):
      self.transformer = t

    def __call__(self, steps=2, gate=None):
      out = None
      x = torch.ones(1, 6)
      for s in range(steps):
        out = self.transformer(hidden_states=x * (1.0 + 0.1 * s), gate=gate)
      return out

  t = _SwitchTransformer()
  stock = _SwitchTransformer()
  stock.load_state_dict(t.state_dict())
  pipe = _Pipe(t)
  cache_dit.enable_cache(pipe, _switch_cfg(), auto=True)
  try:
    with torch.no_grad():
      pipe(steps=3, gate=None)
    inst = t._cache_dit_v2_installer
    coord = inst.coordinators[0]
    assert "gate" in coord.auto_switch_inputs

    g = [torch.full_like(torch.ones(1, 6), 2.0 + 0.1 * i) for i in range(8)]
    forced_before = coord.stats()["forced_compute_passes"]
    with torch.no_grad():
      got = pipe(steps=1, gate=g)
      x = torch.ones(1, 6)
      exp = stock(hidden_states=x, gate=g)
    assert coord.stats()["forced_compute_passes"] == forced_before + 1
    # steps=1 uses `s=0`, i.e. `hidden_states = ones(1, 6)`; forced pass computes every block.
    assert torch.equal(got, exp)
  finally:
    cache_dit.disable_cache(pipe)


def test_auto_v2_optional_switch_warn_once_and_clears_history(caplog):

  class _SepSwitchTransformer(torch.nn.Module):

    def __init__(self, n=6):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList(
        [_SwitchBlock(1.0 + 0.02 * i) for i in range(n)])

    def forward(self, hidden_states, gate=None):
      h = hidden_states
      for i, b in enumerate(self.transformer_blocks):
        extra = gate[i] if gate is not None else None
        h = b(h, extra=extra)
      return h

  t = _SepSwitchTransformer()
  adapter = BlockAdapter(transformer=t,
                         blocks=t.transformer_blocks,
                         blocks_name="transformer_blocks",
                         forward_pattern=cache_dit.ForwardPattern.Pattern_3)
  # Handwritten BlockAdapter gets no auto switch guard.
  cache_dit.enable_cache(adapter, _switch_cfg())
  try:
    coord = t._cache_dit_v2_installer.coordinators[0]
    assert coord.auto_switch_inputs == ()
  finally:
    cache_dit.disable_cache(adapter)

  t2 = _SepSwitchTransformer()
  cache_dit.enable_cache(t2, _switch_cfg(), auto=True)
  try:
    with caplog.at_level(logging.WARNING):
      x = torch.ones(1, 6)
      with torch.no_grad():
        t2(hidden_states=x)
        t2(hidden_states=x)
      coord = t2._cache_dit_v2_installer.coordinators[0]
      ctx = t2._context_manager.get_context(coord.context_name)
      assert ctx.buffers
      g = [torch.ones(1, 6) * 5.0 for _ in range(6)]
      with torch.no_grad():
        t2(hidden_states=x, gate=g)
      assert not ctx.buffers
      matched = [
        r.getMessage() for r in caplog.records
        if "switched on after the auto probe" in r.getMessage()
      ]
      assert len(matched) == 1
      with torch.no_grad():
        t2(hidden_states=x, gate=g)
        t2(hidden_states=x, gate=g)
      matched2 = [
        r.getMessage() for r in caplog.records
        if "switched on after the auto probe" in r.getMessage()
      ]
      assert len(matched2) == 1
  finally:
    cache_dit.disable_cache(t2)


class _ComprehensionOnlyTransformer(torch.nn.Module):

  def __init__(self, n=4):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_SwitchBlock(1.0 + 0.05 * i) for i in range(n)])

  def forward(self, hidden_states):
    outs = [b(hidden_states) for b in self.transformer_blocks]
    out = outs[0]
    for item in outs[1:]:
      out = out + item
    return out / len(outs)


def test_v2_comprehension_loop_body_is_warned_and_not_rejected(caplog):
  t = _ComprehensionOnlyTransformer()
  with caplog.at_level(logging.WARNING):
    adapter = AutoBlockAdapter(transformer=t,
                               probe_inputs={"hidden_states": torch.randn(1, 8)},
                               cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]
  assert any("not checked statically" in r.getMessage() and r.levelno >= logging.WARNING
             for r in caplog.records)


class _DualDenoiserPipe:

  def __init__(self):
    self.calls = []
    self.transformer = _SwitchTransformer(n=6)
    self.transformer_2 = _SwitchTransformer(n=6)

  def __call__(self, steps=4):
    out = None
    for step in range(steps):
      model = self.transformer if step < 2 else self.transformer_2
      out = model(hidden_states=torch.ones(1, 6))
    return out


def test_multi_denoiser_report_distinguishes_transformer_path_without_changing_class_key():
  pipe = _DualDenoiserPipe()
  adapter = AutoBlockAdapter(pipe=pipe)
  cache_dit.enable_cache(adapter, cache_config=_switch_cfg(Bn_compute_blocks=1))
  try:
    pipe(steps=4)
    report = adapter._auto_stack_report
    paths = {item.get("transformer_path") for item in report["cached"]}
    assert paths == {"transformer", "transformer_2"}, report
    assert {item["transformer"] for item in report["cached"]} == {"_SwitchTransformer"}
  finally:
    cache_dit.disable_cache(adapter)


def test_single_denoiser_report_has_no_transformer_path_key():
  t = _SwitchTransformer(n=6)
  adapter = AutoBlockAdapter(transformer=t,
                             probe_inputs={"hidden_states": torch.ones(1, 6)},
                             cache_mode="v2")
  for item in adapter._auto_stack_report["cached"]:
    assert "transformer_path" not in item


def test_auto_v2_params_modifier_fn_override_skips_pre_filter_and_installs():
  from cache_dit import ParamsModifier

  t = _BudgetTwoStack(n1=5, n2=20)
  x = torch.ones(2, 4)
  cfg = DBCacheConfig(max_warmup_steps=0, residual_diff_threshold=1e9)  # base Fn=8 (default)
  mod = ParamsModifier(cache_config=DBCacheConfig().reset(Fn_compute_blocks=1))
  try:
    cache_dit.enable_cache(t, cfg, auto=True, params_modifiers=[mod, mod])
    with torch.no_grad():
      t(hidden_states=x.clone())
      t(hidden_states=x.clone())
    # Modifier overrides Fn per context -> selection-time budget filter is skipped and both
    # stacks install with merged Fn=1; base cfg.Fn_compute_blocks stays 8.
    inst = t._cache_dit_v2_installer
    assert {c.blocks_name
            for c in inst.coordinators} == {"transformer_blocks", "single_transformer_blocks"}
    for c in inst.coordinators:
      ctx = c.context_manager.get_context(c.context_name)
      assert ctx.cache_config.Fn_compute_blocks == 1
    assert cfg.Fn_compute_blocks == 8
  finally:
    cache_dit.disable_cache(t)


def test_auto_v2_switch_probe_on_not_watched_and_falsy_runtime_not_forced():
  from cache_dit.caching.v2.contracts import switched_on

  for off in (None, False, 0, 0.0, "", [], {}, set()):
    assert switched_on(off) is False
  for on in (True, 1, "x", [0], torch.zeros(1)):
    assert switched_on(on) is True

  # `step_tag` is ON during probing -> must not be watched at runtime.
  t = _SwitchTransformer(n=8)
  adapter = AutoBlockAdapter(transformer=t,
                             probe_inputs={
                               "hidden_states": torch.ones(1, 6),
                               "step_tag": 2
                             },
                             cache_mode="v2")
  cache_dit.enable_cache(adapter, cache_config=_switch_cfg())
  try:
    coord = t._cache_dit_v2_installer.coordinators[0]
    assert "gate" in coord.auto_switch_inputs
    assert "step_tag" not in coord.auto_switch_inputs
  finally:
    cache_dit.disable_cache(adapter)

  # `step_tag` OFF during probing (`0`) is watched, but falsy runtime values do not force compute.
  t2 = _SwitchTransformer(n=8)
  cache_dit.enable_cache(t2, _switch_cfg(), auto=True)
  try:
    coord2 = t2._cache_dit_v2_installer.coordinators[0]
    assert "step_tag" in coord2.auto_switch_inputs
    x = torch.ones(1, 6)
    with torch.no_grad():
      t2(hidden_states=x)
      t2(hidden_states=x)
    cached_before = coord2.stats()["cached_steps"]
    forced_before = coord2.stats()["forced_compute_passes"]
    with torch.no_grad():
      t2(hidden_states=x, step_tag=False)
    assert coord2.stats()["cached_steps"] == cached_before + 1
    assert coord2.stats()["forced_compute_passes"] == forced_before
  finally:
    cache_dit.disable_cache(t2)


def test_enable_auto_on_prebuilt_auto_adapter_preserves_include_and_checks_mode():
  # M1: re-probing a prebuilt `AutoBlockAdapter` via `enable_cache(..., auto=True)` must keep its
  # selection options (so include+budget hard rejection applies) and reject mode conflicts.
  t = _BudgetTwoStack(n1=5, n2=20)
  adapter = AutoBlockAdapter(
    pipe=None,
    transformer=t,
    include_blocks_names=["transformer_blocks"],
    cache_mode="v2",
  )
  try:
    # Include names a 5-block stack that cannot fit Fn=8 -> must raise rather than silently drop.
    with pytest.raises(ValueError, match="include_blocks_names"):
      cache_dit.enable_cache(adapter, DBCacheConfig(mode="v2", Fn_compute_blocks=8), auto=True)
  finally:
    cache_dit.disable_cache(t)

  # Mode conflict between a pre-probed v1 AutoBlockAdapter and explicit v2 config raises like cachify.
  t_v1 = _BudgetTwoStack(n1=6, n2=10)
  adapter_v1 = AutoBlockAdapter(pipe=None, transformer=t_v1, cache_mode="v1", skip_post_init=False)
  try:
    with pytest.raises(ValueError, match="probed for cache mode 'v1'"):
      cache_dit.enable_cache(adapter_v1, DBCacheConfig(mode="v2", Fn_compute_blocks=1), auto=True)
  finally:
    cache_dit.disable_cache(t_v1)


class _ApFusedToy(torch.nn.Module):

  def __init__(self, dim=8):
    super().__init__()
    self.blocks = torch.nn.ModuleList([
      torch.nn.Linear(dim, dim, bias=False),
      torch.nn.Linear(dim, dim, bias=False),
    ])


def _ap_fused_install(monkeypatch):
  import cache_dit.quantization.precision_plan as precision_plan
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def _ap_fused_plan(low_type):
  from cache_dit.quantization import auto_precision_plan as plan_mod
  from cache_dit.quantization import precision_plan
  from cache_dit.quantization.config import QuantizeConfig

  torch.manual_seed(31)
  model = _ApFusedToy().to(torch.bfloat16).eval()
  base_config = QuantizeConfig(backend="cache_dit",
                               quant_type=low_type,
                               regional_quantize=False,
                               exclude_layers=[])
  metas = precision_plan.collect_auto_meta(model, base_config, low_type, "bf16")
  eligible = sorted(name for name, meta in metas.items() if meta.low_reason is None)
  high = {eligible[-1]: "bf16"}
  low = {name: low_type for name in eligible[:-1]}
  report = {
    "policy": "fixed_role",
    "high_layers": high,
    "low_layers": low,
    "low_quant_type": low_type,
    "high_quant_type": "bf16",
    "exclude_layers": [],
    "execution": {
      "fp8_fused_mlp": False,
      "fp4_fused_mlp": False
    },
  }
  plan = plan_mod.build_auto_precision_plan(model, metas, low_type, high, low, report=report)
  return plan


def _ap_fused_replay_config(low_type, flag, enabled, plan_path="unused.json"):
  from cache_dit.quantization.config import QuantizeConfig

  return QuantizeConfig(backend="cache_dit",
                        quant_type=low_type,
                        regional_quantize=False,
                        exclude_layers=[],
                        **{flag: enabled},
                        auto_precision={
                          "policy": "replay",
                          "plan_path": plan_path,
                        })


def _ap_fused_patches(monkeypatch):
  import cache_dit.quantization.auto_precision_replay as replay_mod

  calls = {"run_group": [], "fused": []}

  def _fake_run_group(module, config, quant_type, names):
    del module, config
    calls["run_group"].append((quant_type, list(names)))
    return list(names), {}

  def _fake_fused(module, config):
    del module
    fused = (bool(config.fp8_fused_mlp), bool(config.fp4_fused_mlp))
    calls["fused"].append(fused)

  monkeypatch.setattr(replay_mod, "run_group", _fake_run_group)
  monkeypatch.setattr(replay_mod, "apply_fused_passes", _fake_fused)
  return calls


@pytest.mark.parametrize("low_type,flag", [
  ("nvfp4", "fp4_fused_mlp"),
  ("float8_per_row", "fp8_fused_mlp"),
])
def test_ap_fused_execution_binds_replay_flags(monkeypatch, low_type, flag, tmp_path):
  """A recorded execution flag mismatch is refused before any layer replacement."""

  import copy
  import cache_dit
  from cache_dit.quantization.auto_precision_plan import (
    dump_auto_precision_plan,
    validate_auto_precision_plan,
    validate_auto_precision_plan_snapshot,
  )
  from cache_dit.quantization.auto_precision_replay import (
    execute_auto_precision_plan,
    prepare_auto_precision_replay,
    replay_auto_precision,
  )

  _ap_fused_install(monkeypatch)
  plan = _ap_fused_plan(low_type)
  assert plan["report"]["execution"] == {"fp8_fused_mlp": False, "fp4_fused_mlp": False}
  plan_path = tmp_path / f"ap-fused-{low_type}.json"
  dump_auto_precision_plan(plan_path, plan)

  # matching flags replay through the public entry and keep the execution record
  calls = _ap_fused_patches(monkeypatch)
  matching = _ap_fused_replay_config(low_type, flag, False, plan_path=str(plan_path))
  fresh = _ApFusedToy().to(torch.bfloat16).eval()
  replayed = cache_dit.quantize(fresh, matching)
  assert calls["run_group"], "matching replay must quantize the planned layers"
  assert calls["fused"] == [(False, False)]
  assert replayed._auto_precision_plan == plan
  assert replayed._auto_precision_result["execution"] == {
    "fp8_fused_mlp": False,
    "fp4_fused_mlp": False
  }

  # mismatching flags reject on every entry before any layer is touched
  mismatch = _ap_fused_replay_config(low_type, flag, True, plan_path=str(plan_path))
  calls = _ap_fused_patches(monkeypatch)
  fresh = _ApFusedToy().to(torch.bfloat16).eval()
  before = {name: value.detach().clone() for name, value in fresh.state_dict().items()}
  types_before = {name: type(module).__name__ for name, module in fresh.named_modules()}
  with pytest.raises(ValueError, match=flag):
    prepare_auto_precision_replay(fresh, mismatch, plan=plan)
  with pytest.raises(ValueError, match=flag):
    execute_auto_precision_plan(fresh, mismatch, plan)
  with pytest.raises(ValueError, match=flag):
    replay_auto_precision(fresh, mismatch, plan=plan)
  with pytest.raises(ValueError, match=flag):
    cache_dit.quantize(fresh, mismatch)
  with pytest.raises(ValueError, match=flag):
    validate_auto_precision_plan(fresh, mismatch, plan)
  with pytest.raises(ValueError, match=flag):
    validate_auto_precision_plan_snapshot(fresh, mismatch, plan)
  assert calls == {"run_group": [], "fused": []}
  assert {name: type(module).__name__ for name, module in fresh.named_modules()} == types_before
  assert all(torch.equal(value, before[name]) for name, value in fresh.state_dict().items())
  assert not hasattr(fresh, "_auto_precision_plan")
  assert not getattr(fresh, "_is_quantized", False)
  assert copy.deepcopy(plan) == plan


def test_ap_fused_execution_validator_and_legacy_plans(monkeypatch):
  """The execution validator rejects malformed records and skips legacy reports."""

  import copy
  from types import SimpleNamespace

  from cache_dit.quantization.auto_precision_plan import _validate_plan_execution
  from cache_dit.quantization.auto_precision_replay import replay_auto_precision

  config = SimpleNamespace(fp8_fused_mlp=True, fp4_fused_mlp=False)
  plan = {"report": {"execution": {"fp8_fused_mlp": True, "fp4_fused_mlp": False}}}
  _validate_plan_execution(config, plan)
  for execution in (False, "true", [], 1, {}, {
      "fp8_fused_mlp": True
  }, {
      "fp8_fused_mlp": True,
      "fp4_fused_mlp": False,
      "extra": False
  }, {
      "fp8_fused_mlp": 1,
      "fp4_fused_mlp": False
  }, {
      "fp8_fused_mlp": "true",
      "fp4_fused_mlp": False
  }):
    with pytest.raises(ValueError, match="execution"):
      _validate_plan_execution(config, {"report": {"execution": execution}})
  with pytest.raises(ValueError, match="fp8_fused_mlp"):
    _validate_plan_execution(SimpleNamespace(fp8_fused_mlp=False, fp4_fused_mlp=False), plan)
  for legacy in ({}, {"report": None}, {"report": {}}, {"report": {"policy": "fixed_role"}}):
    _validate_plan_execution(config, legacy)

  _ap_fused_install(monkeypatch)
  built = _ap_fused_plan("nvfp4")
  legacy = copy.deepcopy(built)
  legacy["report"].pop("execution")
  calls = _ap_fused_patches(monkeypatch)
  fresh = _ApFusedToy().to(torch.bfloat16).eval()
  replayed = replay_auto_precision(fresh,
                                   _ap_fused_replay_config("nvfp4", "fp4_fused_mlp", True),
                                   plan=legacy)
  assert replayed._auto_precision_plan == legacy
  assert calls["run_group"]
  assert calls["fused"] == [(False, True)]
