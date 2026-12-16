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

import pytest
import torch

from cache_dit import AutoBlockAdapter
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
