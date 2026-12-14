import threading
import time

import pytest
import torch

from cache_dit import AutoBlockAdapter, BlockAdapter, ForwardPattern
from utils import RandPipeline


class _DeterministicBlock(torch.nn.Module):
  """A block whose contract is fixed, so pattern inference never depends on a random branch.

  The shared `RandTransformerBlock_Pattern_*` fixtures branch on `torch.rand`, and one branch
  rebuilds both streams with `randn_like`, which severs the tensor identity chain the ordering
  inference relies on. Inference tests need a contract that is always observable.
  """

  def __init__(self, pattern: ForwardPattern):
    super().__init__()
    self.pattern = pattern

  def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
    encoder = kwargs.get("encoder_hidden_states", args[0] if args else None)
    p = self.pattern
    if p == ForwardPattern.Pattern_0:
      return hidden_states * 0.5, (encoder if encoder is not None else hidden_states) * 0.7
    if p == ForwardPattern.Pattern_1:
      return (encoder if encoder is not None else hidden_states) * 0.7, hidden_states * 0.5
    if p == ForwardPattern.Pattern_2:
      return hidden_states * 0.5
    if p == ForwardPattern.Pattern_3:
      return hidden_states * 0.5
    if p == ForwardPattern.Pattern_4:
      return hidden_states * 0.5, hidden_states * 0.7 + 0.1
    return hidden_states * 0.7 + 0.1, hidden_states * 0.5


class _DeterministicTransformer(torch.nn.Module):

  def __init__(self, pattern: ForwardPattern, num_blocks: int = 4):
    super().__init__()
    self.pattern = pattern
    self.transformer_blocks = torch.nn.ModuleList(
      [_DeterministicBlock(pattern) for _ in range(num_blocks)])

  def forward(self,
              hidden_states: torch.Tensor,
              encoder_hidden_states: torch.Tensor = None,
              return_dict: bool = False):
    for block in self.transformer_blocks:
      if encoder_hidden_states is None:
        out = block(hidden_states)
        if isinstance(out, tuple):
          # Mirror what a real transformer does: feed the hidden stream of each output back in,
          # so the probe can follow the identity chain the ordering inference relies on.
          hidden_states = out[0] if self.pattern.Return_H_First else out[1]
        else:
          hidden_states = out
      else:
        out = block(hidden_states, encoder_hidden_states=encoder_hidden_states)
        if isinstance(out, tuple):
          if self.pattern.Return_H_First:
            hidden_states, encoder_hidden_states = out
          else:
            encoder_hidden_states, hidden_states = out
        else:
          hidden_states = out
    return hidden_states


def _probe_inputs(pattern: ForwardPattern):
  """Minimal transformer kwargs for the deterministic transformer."""
  hidden = torch.randn(1, 8, 16)
  if pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1, ForwardPattern.Pattern_2):
    # The transformer adds the two streams at the end, so they must share a sequence length.
    return dict(hidden_states=hidden,
                encoder_hidden_states=torch.randn(1, 8, 16),
                return_dict=False)
  return dict(hidden_states=hidden, return_dict=False)


@pytest.mark.parametrize("pattern", ForwardPattern.supported_patterns())
def test_infers_every_supported_pattern(pattern: ForwardPattern):
  """Each declared block contract must be recovered from the observed calls alone."""
  transformer = _DeterministicTransformer(pattern)
  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=_probe_inputs(pattern),
                             probe_fake=False)

  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern == [pattern]
  # The probe observed the real contract, so the annotation-based check must stay off.
  assert adapter.check_num_outputs is False


def test_probe_fn_captures_transformer_inputs_and_stops_the_run():
  """`probe_fn` lets the pipeline build the inputs; the run aborts after the first forward."""
  transformer = _DeterministicTransformer(ForwardPattern.Pattern_3, num_blocks=3)
  calls = []

  def driver():
    calls.append(1)
    return transformer(hidden_states=torch.randn(1, 8, 16), return_dict=False)

  adapter = AutoBlockAdapter(transformer=transformer, probe_fn=driver, probe_fake=False)

  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]
  # Captured on the first forward, then aborted: the driver must not run a second time.
  assert len(calls) == 1


def test_probe_fn_never_reaches_the_transformer_raises():
  transformer = _DeterministicTransformer(ForwardPattern.Pattern_3, num_blocks=2)

  with pytest.raises(ValueError, match="never called"):
    AutoBlockAdapter(transformer=transformer, probe_fn=lambda: None)


def test_probe_fn_and_probe_inputs_are_mutually_exclusive():
  transformer = _DeterministicTransformer(ForwardPattern.Pattern_3, num_blocks=2)
  with pytest.raises(ValueError, match="not both"):
    AutoBlockAdapter(
      transformer=transformer,
      probe_fn=lambda: transformer(hidden_states=torch.randn(1, 8, 16), return_dict=False),
      probe_inputs=dict(hidden_states=torch.randn(1, 8, 16), return_dict=False),
    )


def test_probe_does_not_advance_the_global_rng():
  """A probe must not shift the caller's random stream, or same-seed A/B comparisons break.

  A real-tensor probe samples tensors, and `probe_fn` runs the pipeline front half, both of which
  draw from the global RNG. The block here samples on every call, so a probe that leaked the
  stream would be caught. The inputs are built before the state is captured, so only the probe
  itself is measured.
  """

  class SamplingBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      return hidden_states + torch.randn_like(hidden_states) * 0.01

  class SamplingTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([SamplingBlock() for _ in range(2)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  transformer = SamplingTransformer()
  inputs = dict(hidden_states=torch.randn(1, 8, 16))

  torch.manual_seed(1234)
  before = torch.get_rng_state()
  AutoBlockAdapter(transformer=transformer, probe_inputs=inputs, probe_fake=False)
  assert torch.equal(before, torch.get_rng_state())

  torch.manual_seed(1234)
  before = torch.get_rng_state()
  AutoBlockAdapter(transformer=transformer, probe_inputs=inputs, probe_fake=False)
  assert torch.equal(before, torch.get_rng_state())

  # The capture hook aborts before the block loop, so the driver has to draw from the RNG itself
  # for this to exercise `_capture_transformer_inputs`' fork.
  def driver():
    torch.randn(8)
    return transformer(hidden_states=inputs["hidden_states"])

  torch.manual_seed(1234)
  before = torch.get_rng_state()
  AutoBlockAdapter(transformer=transformer, probe_fn=driver, probe_fake=False)
  assert torch.equal(before, torch.get_rng_state())

  torch.manual_seed(1234)
  before = torch.get_rng_state()
  AutoBlockAdapter(transformer=transformer,
                   probe_inputs=lambda: dict(hidden_states=torch.randn(1, 8, 16)),
                   probe_fake=False)
  assert torch.equal(before, torch.get_rng_state())


def test_annotation_lying_about_the_return_type_is_ignored():
  """A block may annotate a tuple while its forward returns one tensor.

  Signature inspection would classify this stack into the two-output family; the probe sees the
  single tensor the forward actually returns.
  """

  class LyingBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args,
                **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
      return hidden_states * 0.5

  class LyingTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([LyingBlock() for _ in range(3)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(transformer=LyingTransformer(),
                             probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))

  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]


def test_positional_block_calls_are_bound_to_parameter_names():
  """A stack called positionally still reports which argument is the hidden states."""

  class PositionalBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
      return hidden_states + temb

  class PositionalTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([PositionalBlock() for _ in range(3)])

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states, temb)
      return hidden_states

  adapter = AutoBlockAdapter(
    transformer=PositionalTransformer(),
    probe_inputs=dict(hidden_states=torch.randn(1, 8, 16), temb=torch.randn(1, 8, 16)),
  )

  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]


class _SimpleBlock(torch.nn.Module):

  def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    return hidden_states * 0.9


def test_unreached_stack_must_be_excluded_explicitly():
  """A stack the probe never entered has no observable contract.

  Silently caching only the stacks that happened to run would leave part of the model uncached
  without saying so, so the adapter reports it and asks for an explicit decision. That only bites
  with `stacks_policy="all"`: the default longest-stack policy would not have selected it anyway.
  """

  class TwoStack(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])
      self.extra_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])

    def forward(self,
                hidden_states: torch.Tensor,
                use_extra: bool = False,
                return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      if use_extra:
        for block in self.extra_blocks:
          hidden_states = block(hidden_states)
      return hidden_states

  probe = dict(hidden_states=torch.randn(1, 8, 16))

  with pytest.raises(ValueError, match="extra_blocks"):
    AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe, stacks_policy="all")

  adapter = AutoBlockAdapter(transformer=TwoStack(),
                             probe_inputs=probe,
                             exclude_blocks_names=["extra_blocks"])
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]


def test_default_policy_caches_only_the_longest_stack():
  """The default caches the longest homogeneous stack, not every discovered stack.

  MiniMax-H3's two-block `token_refiner` carries no AdaLN parameters, so caching it would only add
  noise to the residual statistics; the 50-block main stack is the one worth caching.
  """

  class TwoStack(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(4)])
      self.extra_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      for block in self.extra_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  probe = dict(hidden_states=torch.randn(1, 8, 16))

  adapter = AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe)
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]

  every = AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe, stacks_policy="all")
  assert every.blocks_name == ["transformer_blocks", "extra_blocks"]

  with pytest.raises(ValueError, match="stacks_policy"):
    AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe, stacks_policy="bogus")


def test_include_and_exclude_blocks_names():

  class TwoStack(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])
      self.extra_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      for block in self.extra_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  probe = dict(hidden_states=torch.randn(1, 8, 16))

  both = AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe, stacks_policy="all")
  assert both.blocks_name == ["transformer_blocks", "extra_blocks"]

  only = AutoBlockAdapter(transformer=TwoStack(),
                          probe_inputs=probe,
                          include_blocks_names=["extra_blocks"])
  assert only.blocks_name == ["extra_blocks"]

  without = AutoBlockAdapter(transformer=TwoStack(),
                             probe_inputs=probe,
                             exclude_blocks_names=["extra_blocks"])
  assert without.blocks_name == ["transformer_blocks"]

  with pytest.raises(ValueError, match="unknown stack"):
    AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe, include_blocks_names=["nope"])


def test_module_dict_stacks_are_addressed_by_dotted_path():
  """FLUX.3-style per-modality stacks live in an `nn.ModuleDict`."""

  class DictStackTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.mode_blocks = torch.nn.ModuleDict({
        "image":
        torch.nn.ModuleList([_SimpleBlock() for _ in range(2)]),
      })

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.mode_blocks["image"]:
        hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(transformer=DictStackTransformer(),
                             probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))

  assert adapter.blocks_name == ["mode_blocks.image"]


def test_ambiguous_hidden_output_order_raises():
  """Two same-shaped outputs with no in-stack identity chain must not be guessed."""

  class AmbiguousBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args,
                **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
      return hidden_states * 0.5, hidden_states * 0.7

  class AmbiguousTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([AmbiguousBlock()])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states, _ = block(hidden_states)
      return hidden_states

  with pytest.raises(ValueError, match="hidden states"):
    AutoBlockAdapter(transformer=AmbiguousTransformer(),
                     probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))


def test_no_block_stack_raises():

  class NoStack(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      return hidden_states

  with pytest.raises(ValueError, match="No repeated block stack"):
    AutoBlockAdapter(transformer=NoStack(), probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))


def test_unknown_required_forward_argument_raises():
  """A forward argument with no synthesis rule and no default must be reported, not guessed."""

  class NeedsUnknown(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])

    def forward(self, hidden_states: torch.Tensor, mystery: torch.Tensor):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  with pytest.raises(ValueError, match="mystery"):
    AutoBlockAdapter(transformer=NeedsUnknown(), probe_now=True)


def test_auto_adapter_is_not_registered_in_the_adapter_registry():
  """Opt-in only: the registry gate that downstream frameworks rely on must not widen."""
  from cache_dit import BlockAdapterRegister

  assert not any(name.startswith("Auto") for name in BlockAdapterRegister._adapters)
  assert isinstance(AutoBlockAdapter(transformer=_SimpleTransformer()), BlockAdapter)


class _SimpleTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])

  def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
    return hidden_states


def test_cache_runs_end_to_end_with_the_inferred_adapter():
  """The inferred adapter must install cache and run the pipeline end to end."""
  import cache_dit

  pipe = RandPipeline(pattern=ForwardPattern.Pattern_1)
  hidden = torch.randn(1, 8, 16)
  encoder = torch.randn(1, 8, 16)
  adapter = AutoBlockAdapter(
    pipe=pipe,
    probe_fn=lambda: pipe(
      hidden_states=hidden, encoder_hidden_states=encoder, num_inference_steps=2),
    probe_fake=False,
  )

  assert adapter.forward_pattern == [ForwardPattern.Pattern_1]

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=2,
                                                              Bn_compute_blocks=2,
                                                              residual_diff_threshold=0.0))
  pipe(hidden_states=hidden, encoder_hidden_states=encoder, num_inference_steps=4)
  cache_dit.disable_cache(pipe)


def test_tiny_flux1_matches_the_handwritten_adapter():
  """The auto result must equal what `flux_adapter` declares for FLUX.1.

  The handwritten adapter caches both the double and the single stacks, so the comparison needs
  `stacks_policy="all"`; the default longest policy caches only the single stack.
  """
  from diffusers import FluxTransformer2DModel

  transformer = FluxTransformer2DModel(patch_size=1,
                                       in_channels=16,
                                       num_layers=2,
                                       num_single_layers=2,
                                       attention_head_dim=8,
                                       num_attention_heads=2,
                                       joint_attention_dim=32,
                                       pooled_projection_dim=16,
                                       axes_dims_rope=[2, 2, 4],
                                       guidance_embeds=True).eval()

  adapter = AutoBlockAdapter(transformer=transformer, probe_now=True, stacks_policy="all")

  assert adapter.blocks_name == ["transformer_blocks", "single_transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_1, ForwardPattern.Pattern_1]

  longest = AutoBlockAdapter(transformer=transformer, probe_now=True)
  # Both stacks hold two blocks here, so `max` keeps the first one in discovery order.
  assert longest.blocks_name == ["transformer_blocks"]


def test_tiny_flux2_matches_the_handwritten_adapter():
  """FLUX.2's single block annotates a tuple but returns one tensor: only a probe sees that."""
  diffusers = pytest.importorskip("diffusers")
  if not hasattr(diffusers, "Flux2Transformer2DModel"):
    pytest.skip("Flux2Transformer2DModel needs a diffusers build with FLUX.2")

  transformer = diffusers.Flux2Transformer2DModel(patch_size=1,
                                                  in_channels=4,
                                                  out_channels=4,
                                                  num_layers=2,
                                                  num_single_layers=2,
                                                  attention_head_dim=16,
                                                  num_attention_heads=2,
                                                  joint_attention_dim=16,
                                                  mlp_ratio=2.0,
                                                  axes_dims_rope=(4, 4, 4, 4)).eval()

  adapter = AutoBlockAdapter(transformer=transformer, probe_now=True, stacks_policy="all")

  assert adapter.blocks_name == ["transformer_blocks", "single_transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_1, ForwardPattern.Pattern_3]


def test_tiny_flux3_per_mode_stacks_can_be_excluded():
  """Excluding the per-mode stacks must reproduce the handwritten FLUX.3 adapter."""
  diffusers = pytest.importorskip("diffusers")
  if not hasattr(diffusers, "Flux3Transformer2DModel"):
    pytest.skip("Flux3Transformer2DModel needs a diffusers build with FLUX.3")

  transformer = diffusers.Flux3Transformer2DModel(in_channels=8,
                                                  cond_in_channels=8,
                                                  num_layers=2,
                                                  num_single_layers=2,
                                                  attention_head_dim=16,
                                                  num_attention_heads=1,
                                                  joint_attention_dim=8,
                                                  timestep_channels=8,
                                                  flow_map=True,
                                                  axes_dims_rope=(4, 4, 4, 4)).eval()

  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_now=True,
    exclude_blocks_names=["mode_blocks.image", "mode_blocks.image_cond", "txt_mode_blocks"],
  )

  assert adapter.blocks_name == ["single_transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_1]


def test_block_adapter_auto_no_longer_requires_a_forward_pattern():
  """`BlockAdapter(auto=True)` infers the pattern instead of asserting it.

  The legacy mode asserted `forward_pattern is not None` and selected one stack by name prefix.
  `auto=True` now routes to the probe, which discovers the stacks and infers the pattern, so
  supplying `forward_pattern` is neither required nor used.

  A transformer-only adapter has no pipeline call to defer the probe to, so it probes now; the
  cache must actually engage, not merely avoid raising.
  """
  import cache_dit

  calls = []

  class CountingBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      calls.append(1)
      return hidden_states * 0.9

  transformer = _SimpleTransformer()
  transformer.transformer_blocks = torch.nn.ModuleList([CountingBlock() for _ in range(4)])

  adapter = BlockAdapter(transformer=transformer, auto=True)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))

  # The probe ran on the adapter `enable_cache` built, so the legacy one keeps its empty fields.
  assert adapter.forward_pattern is None
  for _ in range(4):
    transformer(hidden_states=torch.randn(1, 8, 16))
  # Four steps of four blocks would be 16 calls; a cache hit on the later steps means fewer.
  assert len(calls) < 16, f"cache never engaged: {len(calls)} block calls"


def test_module_dict_stack_installs_and_runs():
  """A dotted stack name must survive cache installation, not just discovery.

  `patch.object` rejects a dotted attribute name, so discovering `mode_blocks.image` is only half
  the contract: installing cache on it has to work too. The forward must run on the very
  transformer that was patched, otherwise a broken patch would never be exercised.
  """
  import cache_dit

  class DictStackTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.mode_blocks = torch.nn.ModuleDict({
        "image":
        torch.nn.ModuleList([_SimpleBlock() for _ in range(4)]),
      })

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.mode_blocks["image"]:
        hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(transformer=DictStackTransformer(),
                             probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))
  assert adapter.blocks_name == ["mode_blocks.image"]

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))

  transformer = adapter.transformer[0]
  original = transformer.mode_blocks["image"]

  # Two forwards so the second one is past the warmup and can be served from cache. A broken
  # dotted patch raises here; a silently skipped patch leaves the original blocks in place, which
  # shows up as no cached steps at all.
  transformer(hidden_states=torch.randn(1, 8, 16))
  transformer(hidden_states=torch.randn(1, 8, 16))

  assert transformer.mode_blocks["image"] is original
  stats = cache_dit.summary(adapter, details=True, logging=False)
  assert any(getattr(entry, "cached_steps", None)
             for entry in stats), ("cache never hit, so the dotted stack was not wrapped")
  cache_dit.disable_cache(adapter)


def test_single_element_tuple_return_is_rejected():
  """A one-element tuple would break the wrapper's two-value unpack at run time."""

  class TupleBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
      return (hidden_states * 0.5, )

  class TupleTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([TupleBlock() for _ in range(2)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)[0]
      return hidden_states

  with pytest.raises(ValueError, match="one tensor output"):
    AutoBlockAdapter(transformer=TupleTransformer(),
                     probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))


def test_out_of_order_stack_is_rejected():
  """The wrapper iterates the ModuleList in container order, so a reversed run must be refused."""

  class SimpleBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      return hidden_states * 0.9

  class ReversedTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([SimpleBlock() for _ in range(3)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in reversed(self.transformer_blocks):
        hidden_states = block(hidden_states)
      return hidden_states

  with pytest.raises(ValueError, match="container order"):
    AutoBlockAdapter(transformer=ReversedTransformer(),
                     probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_synthesized_inputs_follow_the_transformer_device():
  """A GPU transformer-only probe must not fail on a device mismatch."""
  transformer = _SimpleTransformer().to("cuda")

  adapter = AutoBlockAdapter(transformer=transformer, probe_now=True)

  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]


def test_non_block_module_lists_are_not_candidate_stacks():
  """An attention module's `to_out` list is not a block stack and must not fail the probe.

  Real DiTs hold `ModuleList([Linear, Dropout])` or a list of output projections inside a block;
  none of those take `hidden_states`, so they are filtered out during discovery.
  """

  class BlockWithInnerLists(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.to_out = torch.nn.ModuleList([torch.nn.Linear(16, 16), torch.nn.Dropout(0.0)])
      self.proj_out = torch.nn.ModuleList([torch.nn.Linear(16, 16)])

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      hidden_states = self.to_out[0](hidden_states)
      return self.proj_out[0](hidden_states)

  class Transformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([BlockWithInnerLists() for _ in range(3)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(transformer=Transformer(),
                             probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))

  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]


def test_module_dict_key_order_survives_a_cached_forward():
  """Patching a ModuleDict child must not rotate the dict's key order.

  A transformer that iterates `mode_blocks.items()` would otherwise run its modes in a different
  order after the first cached forward.
  """
  import cache_dit

  class TwoModeTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.mode_blocks = torch.nn.ModuleDict({
        "image":
        torch.nn.ModuleList([_SimpleBlock() for _ in range(2)]),
        "image_cond":
        torch.nn.ModuleList([_SimpleBlock() for _ in range(2)]),
      })

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for key in ("image", "image_cond"):
        for block in self.mode_blocks[key]:
          hidden_states = block(hidden_states)
      return hidden_states

  adapter = AutoBlockAdapter(transformer=TwoModeTransformer(),
                             probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)),
                             stacks_policy="all")
  assert adapter.blocks_name == ["mode_blocks.image", "mode_blocks.image_cond"]

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))

  transformer = adapter.transformer[0]
  transformer(hidden_states=torch.randn(1, 8, 16))
  assert list(transformer.mode_blocks._modules) == ["image", "image_cond"]
  cache_dit.disable_cache(adapter)


def test_rejected_module_lists_can_be_named_in_exclude():
  """A list discovery rejected may still be named, so a caller can acknowledge it."""

  class BlockWithInnerLists(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.to_out = torch.nn.ModuleList([torch.nn.Linear(16, 16), torch.nn.Dropout(0.0)])

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      return self.to_out[0](hidden_states)

  class Transformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([BlockWithInnerLists() for _ in range(2)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  probe = dict(hidden_states=torch.randn(1, 8, 16))
  adapter = AutoBlockAdapter(transformer=Transformer(),
                             probe_inputs=probe,
                             exclude_blocks_names=["transformer_blocks.0.to_out"])
  assert adapter.blocks_name == ["transformer_blocks"]

  # A genuinely unknown name must still be rejected.
  with pytest.raises(ValueError, match="unknown stack"):
    AutoBlockAdapter(transformer=Transformer(),
                     probe_inputs=probe,
                     exclude_blocks_names=["not_a_stack"])


def test_explicit_pattern_checks_are_reported_as_overridden(caplog, monkeypatch):
  """Forcing the checks off must be visible, not silent."""
  from cache_dit.caching.block_adapters import auto_block_adapters

  # The logger does not propagate, so the handler is attached directly. This matches how the
  # other tests in this suite capture cache-dit logs and works across pytest versions.
  monkeypatch.setattr(auto_block_adapters.logger, "handlers", [caplog.handler])
  transformer = _DeterministicTransformer(ForwardPattern.Pattern_3, num_blocks=2)

  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)),
                             check_forward_pattern=True,
                             check_num_outputs=True)

  assert adapter.check_forward_pattern is False
  assert adapter.check_num_outputs is False
  assert "check_forward_pattern" in caplog.text
  assert "check_num_outputs" in caplog.text


def test_positional_probe_keeps_only_the_hidden_states_reference():
  """A positionally called stack must not retain every positional tensor."""

  class PositionalBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor,
                rotary: torch.Tensor) -> torch.Tensor:
      return hidden_states + temb + rotary

  class PositionalTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([PositionalBlock() for _ in range(3)])

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, rotary: torch.Tensor):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states, temb, rotary)
      return hidden_states

  from cache_dit.caching.block_adapters.auto_probe import probe_transformer

  transformer = PositionalTransformer()
  result = probe_transformer(
    transformer,
    dict(hidden_states=torch.randn(1, 8, 16),
         temb=torch.randn(1, 8, 16),
         rotary=torch.randn(1, 8, 16)),
    [f"transformer_blocks.{i}" for i in range(3)],
    fake=False,
  )

  # 3 blocks x (1 hidden input + 1 output); `temb` and `rotary` must not be retained.
  assert len(result.refs) == 6


def test_deferred_probe_wires_the_cache_on_the_first_inference():
  """Without `probe_fn` the probe is deferred, and the cache must actually engage.

  The adapter has no blocks at `enable_cache` time; `AutoCacheAdapter` probes inside the first
  inference and applies the cache before the inference body runs.
  """
  import cache_dit

  calls = []

  class CountingBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      calls.append(1)
      return hidden_states * 0.9

  class Pipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()
      self.transformer.transformer_blocks = torch.nn.ModuleList([CountingBlock() for _ in range(4)])
      self.per_step = []

    def __call__(self, steps: int = 1):
      for _ in range(steps):
        before = len(calls)
        self.transformer(hidden_states=torch.randn(1, 8, 16))
        self.per_step.append(len(calls) - before)

  pipe = Pipe()
  adapter = AutoBlockAdapter(pipe=pipe)
  assert adapter._deferred_transformer is not None

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  # Still nothing to cache until the first inference runs.
  assert adapter.blocks_name is None

  pipe(steps=4)

  assert adapter._deferred_transformer is None
  assert adapter.blocks_name == [["transformer_blocks"]]
  assert pipe.per_step == [4, 2, 2, 2], f"unexpected per-step trace: {pipe.per_step}"


def _deferred_pipe():
  """A tiny pipeline whose blocks count their calls, so a cache hit is observable.

  `per_step` holds the block calls of each denoising step, which is what a cache hit changes: a
  counting assertion on the total alone would still pass if only half the stack were wrapped.
  """
  calls = []

  class CountingBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      calls.append(1)
      return hidden_states * 0.9

  class Pipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()
      self.transformer.transformer_blocks = torch.nn.ModuleList([CountingBlock() for _ in range(4)])
      self.per_step = []

    def __call__(self, steps: int = 1):
      for _ in range(steps):
        before = len(calls)
        self.transformer(hidden_states=torch.randn(1, 8, 16))
        self.per_step.append(len(calls) - before)

  return Pipe(), calls


# The probe itself runs the stack once under fake tensors, so a four-block stack adds four calls
# before the first real step.
_PROBE_CALLS = 4


def test_enable_cache_auto_probes_on_the_first_inference():
  """`enable_cache(pipe, auto=True)` bypasses the registry and probes on the first inference."""
  import cache_dit

  pipe, calls = _deferred_pipe()
  cache_dit.enable_cache(pipe,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1),
                         auto=True)

  pipe(steps=4)

  # Step 0 computes all four blocks; every later step reuses the cache and only runs the Fn and Bn
  # heads, i.e. two blocks.
  assert pipe.per_step == [4, 2, 2, 2], f"unexpected per-step trace: {pipe.per_step}"
  assert len(calls) == _PROBE_CALLS + sum(pipe.per_step)


def test_block_adapter_auto_routes_to_the_probe():
  """`BlockAdapter(auto=True)` no longer uses the legacy prefix search."""
  import cache_dit

  pipe, calls = _deferred_pipe()
  adapter = BlockAdapter(pipe=pipe, auto=True)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))

  pipe(steps=4)

  assert pipe.per_step == [4, 2, 2, 2], f"unexpected per-step trace: {pipe.per_step}"
  assert len(calls) == _PROBE_CALLS + sum(pipe.per_step)


def test_legacy_auto_helpers_are_kept_but_unused():
  """The legacy prefix-based helpers stay for reference but must not run for `auto=True`."""
  import cache_dit

  assert hasattr(BlockAdapter, "auto_block_adapter")
  assert hasattr(BlockAdapter, "find_match_blocks")

  pipe, _ = _deferred_pipe()
  # A legacy adapter without forward_pattern would hit its own assertion; routing through the
  # probe means it works instead.
  adapter = BlockAdapter(pipe=pipe, auto=True)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  pipe(steps=2)


def test_deferred_probe_survives_an_early_normalize():
  """`enable_cache` may normalize the adapter for parallelism before the probe has run.

  That normalize happens while `blocks` is still empty, so the deferred hook must drop the
  normalized state before handing the adapter to `cachify`; otherwise `cachify` sees an adapter
  marked normalized with no blocks and raises `IndexError`.
  """
  import cache_dit

  pipe, calls = _deferred_pipe()
  adapter = AutoBlockAdapter(pipe=pipe)

  # Stand in for the parallelism/quantization branch of `enable_cache`, which normalizes first.
  adapter = BlockAdapter.normalize(adapter, unique=False)
  assert adapter._deferred_transformer is not None
  assert adapter.blocks is None

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  pipe(steps=4)

  assert pipe.per_step == [4, 2, 2, 2], f"unexpected per-step trace: {pipe.per_step}"
  assert len(calls) == _PROBE_CALLS + sum(pipe.per_step)


def test_auto_block_adapter_routes_to_the_probe():
  """`BlockAdapter.auto_block_adapter` probes instead of matching names by prefix.

  `CachedAdapter.cachify` is its only production caller and keeps installing the cache from the
  returned adapter, so it must come back already probed.
  """
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter

  pipe, _ = _deferred_pipe()
  legacy = BlockAdapter(pipe=pipe, auto=True)

  adapter = BlockAdapter.auto_block_adapter(legacy)

  assert isinstance(adapter, AutoBlockAdapter)
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]
  # The legacy implementation is retained, just no longer the default.
  assert hasattr(BlockAdapter, "_legacy_auto_block_adapter")


def test_after_probe_callbacks_run_on_the_first_inference():
  """A callback registered after `enable_cache` must still run.

  `enable_cache` returns before its caller registers deferred work (compilation does exactly
  that), so reading the callback list when `apply` runs would see an empty list and the work
  would never happen.
  """
  import cache_dit

  pipe, _ = _deferred_pipe()
  adapter = AutoBlockAdapter(pipe=pipe)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))

  ran = []
  adapter._after_probe_callbacks = [lambda: ran.append("compiled")]

  pipe(steps=2)

  assert ran == ["compiled"]


def test_enable_cache_auto_returns_the_pipeline_it_was_given():
  """`enable_cache(pipe, auto=True)` must hand back a callable pipeline, not the adapter.

  Callers do `pipe = cache_dit.enable_cache(pipe, ...)` and then call it, and the adapter is a
  plain dataclass with no `__call__`.
  """
  import cache_dit

  pipe, _ = _deferred_pipe()
  returned = cache_dit.enable_cache(pipe,
                                    cache_config=cache_dit.DBCacheConfig(
                                      Fn_compute_blocks=1,
                                      Bn_compute_blocks=1,
                                      residual_diff_threshold=1e9,
                                      max_warmup_steps=1),
                                    auto=True)

  assert returned is pipe
  returned(steps=1)


def test_deferred_probe_does_not_advance_the_global_rng():
  """The deferred probe runs the pipeline front half, which samples latents.

  A probe that consumed the caller's random stream would make every later same-seed generation
  differ from a run without auto. The comparison is against a plain run of the same pipeline under
  the same seed, so only the probe's own consumption shows up.
  """
  import cache_dit

  class SamplingPipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()

    def __call__(self):
      # Stand in for `prepare_latents`: this is what the probe would otherwise consume for real.
      sampled = torch.randn(4)
      self.transformer(hidden_states=torch.zeros(1, 8, 16))
      return sampled

  # Baseline: no adapter, so nothing probes.
  plain = SamplingPipe()
  torch.manual_seed(1234)
  expected = plain()

  probed = SamplingPipe()
  adapter = AutoBlockAdapter(pipe=probed)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  torch.manual_seed(1234)
  actual = probed()

  assert torch.equal(expected, actual), "the probe consumed the caller's random stream"


def test_deferred_probe_does_not_advance_an_explicit_generator():
  """`fork_rng` does not cover an explicit `torch.Generator`, which the CLI always passes.

  The capture run reaches `prepare_latents` before the hook aborts it, so a generator left advanced
  would silently change every later same-seed generation. The baseline is a plain run driven by a
  generator seeded identically.
  """
  import cache_dit

  class GeneratorPipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()

    def __call__(self, generator):
      sampled = torch.randn(4, generator=generator)
      self.transformer(hidden_states=torch.zeros(1, 8, 16))
      return sampled

  plain = GeneratorPipe()
  expected = plain(torch.Generator().manual_seed(1234))

  probed = GeneratorPipe()
  adapter = AutoBlockAdapter(pipe=probed)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  actual = probed(torch.Generator().manual_seed(1234))

  assert torch.equal(expected, actual), "the probe advanced the caller's explicit generator"


def test_deferred_probe_restores_a_generator_passed_in_a_list():
  """Diffusers accepts one generator per batch item, so a list must be restored too."""
  import cache_dit

  class ListGeneratorPipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()

    def __call__(self, generators):
      sampled = torch.stack([torch.randn(2, generator=gen) for gen in generators])
      self.transformer(hidden_states=torch.zeros(1, 8, 16))
      return sampled

  plain = ListGeneratorPipe()
  expected = plain([torch.Generator().manual_seed(7), torch.Generator().manual_seed(8)])

  probed = ListGeneratorPipe()
  adapter = AutoBlockAdapter(pipe=probed)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  actual = probed([torch.Generator().manual_seed(7), torch.Generator().manual_seed(8)])

  assert torch.equal(expected, actual), "the probe advanced a generator inside a list"


def test_disable_cache_in_the_deferred_window_never_installs_the_cache():
  """`disable_cache` before the first inference must cancel the deferred probe.

  The deferred wrapper owns `pipe.__class__.__call__` without recording an `_original_call`, so the
  regular release path cannot see it; without an explicit release the next inference would still
  probe and install the cache.
  """
  import cache_dit

  pipe, calls = _deferred_pipe()
  cache_dit.enable_cache(pipe,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1),
                         auto=True)
  cache_dit.disable_cache(pipe)

  pipe(steps=4)

  # Every step runs all four blocks: nothing was cached and nothing probed.
  assert len(calls) == 16, f"the cache was installed after disable_cache: {len(calls)} block calls"
  assert not hasattr(pipe, "_cache_dit_auto_adapter")
  assert not hasattr(pipe, "_cache_dit_auto_release")


def test_disable_cache_after_the_probe_restores_the_original_call():
  """Releasing after the probe must put the real `__call__` back, not the deferred wrapper.

  `cachify` stores the deferred wrapper as `_original_call`, so the regular release hands the
  wrapper back; only the explicit release can unwrap it. The fixture has to be a real
  `DiffusionPipeline`, because `CachedAdapter.release_hooks` dispatches on `is_pipeline()` and
  would be a no-op on a plain object, leaving `_original_call` in place and hiding the bug.
  """
  import cache_dit

  config = dict(Fn_compute_blocks=1,
                Bn_compute_blocks=1,
                residual_diff_threshold=1e9,
                max_warmup_steps=1)

  pipe = RandPipeline(pattern=ForwardPattern.Pattern_3)
  original_call = type(pipe).__call__
  adapter = AutoBlockAdapter(pipe=pipe, probe_fake=False)
  cache_dit.enable_cache(adapter, cache_config=cache_dit.DBCacheConfig(**config))

  pipe(hidden_states=torch.randn(1, 8, 16),
       encoder_hidden_states=torch.randn(1, 8, 16),
       num_inference_steps=2)
  assert adapter.blocks_name == [["transformer_blocks"]]
  assert type(pipe).__call__ is not original_call, "the deferred wrapper was never installed"

  cache_dit.disable_cache(pipe)

  assert type(pipe).__call__ is original_call, "the deferred wrapper is still installed"
  assert not hasattr(type(pipe), "_original_call")
  assert not hasattr(pipe, "_cache_dit_auto_adapter")
  assert not hasattr(pipe, "_cache_dit_auto_release")


def test_a_self_calling_pipeline_does_not_wedge_the_probe():
  """A pipeline that calls itself during its own probe must run uncached, not raise or deadlock.

  The lock is not reentrant, so the nested call cannot wait on it, and reporting "the probe did not
  install the cache" would be a false failure that also leaves the pipe permanently unusable. The
  recursion has to live on the class: `pipe(...)` resolves `__call__` on the type, so an instance
  attribute would never run and the test would prove nothing.
  """
  import cache_dit

  calls = []

  class Pipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()
      self.transformer.transformer_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(4)])
      self.nested_calls = 0
      self.per_step = []

    def __call__(self, steps: int = 1):
      if self.nested_calls == 0:
        # Same-thread re-entry while the probe holds the lock.
        self.nested_calls += 1
        self(steps=1)
      for _ in range(steps):
        before = len(calls)
        self.transformer(hidden_states=torch.randn(1, 8, 16))
        self.per_step.append(len(calls) - before)

  pipe = Pipe()
  for block in pipe.transformer.transformer_blocks:
    block.register_forward_hook(lambda *_: calls.append(1))
  cache_dit.enable_cache(pipe,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1),
                         auto=True)

  pipe(steps=2)

  assert pipe.nested_calls == 1, "the pipeline never re-entered itself"
  assert pipe.per_step[-2:] == [4, 2], f"unexpected per-step trace: {pipe.per_step}"


def test_a_second_enable_cache_on_a_deferred_pipeline_is_rejected():
  """Two deferred wrappers on one pipeline would probe twice and leave a dead wrapper chain."""
  import cache_dit

  pipe, _ = _deferred_pipe()
  config = cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                   Bn_compute_blocks=1,
                                   residual_diff_threshold=1e9,
                                   max_warmup_steps=1)
  cache_dit.enable_cache(pipe, cache_config=config, auto=True)

  with pytest.raises(RuntimeError, match="already carries a deferred AutoBlockAdapter"):
    cache_dit.enable_cache(pipe, cache_config=config, auto=True)


def test_auto_rejects_a_pipeline_without_a_denoising_transformer():
  """A pipeline with no `transformer` would make `cachify` warn and install nothing at all."""
  import cache_dit

  class UnetPipe:

    def __init__(self):
      self.unet = torch.nn.Linear(2, 2)

    def __call__(self, steps: int = 1):
      return self.unet(torch.zeros(1, 2))

  with pytest.raises(ValueError, match="no denoising transformer"):
    cache_dit.enable_cache(UnetPipe(),
                           cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                                Bn_compute_blocks=1),
                           auto=True)


def test_enable_cache_returns_the_probed_adapter_for_a_block_adapter():
  """The legacy `BlockAdapter(auto=True)` shape must hand back the populated adapter.

  `main` returned the probed, normalized adapter; returning the caller's un-probed one would break
  `disable_cache(returned)` and `summary(returned)`.
  """
  import cache_dit

  pipe, _ = _deferred_pipe()
  legacy = BlockAdapter(pipe=pipe, auto=True)
  returned = cache_dit.enable_cache(legacy,
                                    cache_config=cache_dit.DBCacheConfig(
                                      Fn_compute_blocks=1,
                                      Bn_compute_blocks=1,
                                      residual_diff_threshold=1e9,
                                      max_warmup_steps=1))

  assert isinstance(returned, AutoBlockAdapter)
  # `enable_cache` normalizes the adapter, so the names and patterns come back nested per
  # transformer / per stack.
  assert returned.blocks_name == [["transformer_blocks"]]
  assert returned.forward_pattern == [[ForwardPattern.Pattern_3]]
  # The caller-supplied adapter stays untouched, so the returned one is the only usable handle.
  assert legacy.blocks is None
  cache_dit.disable_cache(returned)


def test_the_attention_backend_selector_receives_the_pipeline():
  """An adapter has no `.device` / `.parameters()`, so device detection must see the pipeline."""
  import cache_dit
  from cache_dit.attention import AttnBackendSelector

  seen = []
  original = AttnBackendSelector.auto_select
  AttnBackendSelector.auto_select = classmethod(lambda cls, target: seen.append(target))
  try:
    pipe, _ = _deferred_pipe()
    cache_dit.enable_cache(pipe,
                           cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                                Bn_compute_blocks=1,
                                                                residual_diff_threshold=1e9,
                                                                max_warmup_steps=1),
                           auto=True)
    assert seen and seen[-1] is pipe, f"auto_select got {seen[-1]!r} instead of the pipeline"

    seen.clear()
    pipe2, _ = _deferred_pipe()
    adapter = AutoBlockAdapter(pipe=pipe2)
    cache_dit.enable_cache(adapter,
                           cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                                Bn_compute_blocks=1,
                                                                residual_diff_threshold=1e9,
                                                                max_warmup_steps=1))
    assert seen and seen[-1] is pipe2, f"auto_select got {seen[-1]!r} instead of the pipeline"
  finally:
    AttnBackendSelector.auto_select = original


def test_auto_without_a_cache_config_is_rejected():
  """`auto=True` needs a cache config; silently doing nothing would be worse than failing.

  The auto branch sits inside the `cache_config is not None` path, so a call that passes only
  `parallelism_config` / `attention_backend` would never read `auto` at all.
  """
  import cache_dit

  pipe, _ = _deferred_pipe()

  with pytest.raises(ValueError, match="auto=True discovers the block stacks"):
    cache_dit.enable_cache(pipe, attention_backend="native", auto=True)

  with pytest.raises(ValueError, match="auto=True discovers the block stacks"):
    cache_dit.enable_cache(BlockAdapter(pipe=pipe, auto=True), attention_backend="native")


def test_enable_cache_without_a_cache_config_still_returns():
  """`auto_return` must be bound on every path, not only inside the cache branch.

  `enable_cache(pipe, parallelism_config=...)` leaves `cache_config` None, which is a supported
  call; reading an unbound name there would raise `UnboundLocalError`.
  """
  import cache_dit

  pipe, _ = _deferred_pipe()
  returned = cache_dit.enable_cache(pipe, attention_backend="native")

  assert returned is pipe


def test_a_failing_probe_does_not_recurse_or_wedge_the_pipeline():
  """A probe that raises must leave the pipeline usable, not recursing or silently uncached.

  The wrapper re-reads `self.__class__.__call__` after probing, so a probe that failed without
  installing a context wrapper would land back in itself forever.
  """
  pipe, _ = _deferred_pipe()

  class BoomPipe:

    def __init__(self):
      self.transformer = pipe.transformer
      self.fail = True

    def __call__(self):
      if self.fail:
        raise RuntimeError("front half blew up")
      self.transformer(hidden_states=torch.randn(1, 8, 16))

  boom = BoomPipe()
  adapter = AutoBlockAdapter(pipe=boom)
  import cache_dit

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))

  with pytest.raises(RuntimeError, match="front half blew up"):
    boom()

  # Retrying must reach the probe again and raise the same way, never recurse and never run
  # uncached.
  boom.fail = False
  boom()
  assert adapter.blocks_name == [["transformer_blocks"]]


class _WeightedBlock(torch.nn.Module):
  """A parameterized block, so a wrong pattern changes the numbers instead of the shapes."""

  def __init__(self):
    super().__init__()
    self.proj = torch.nn.Linear(8, 8)

  def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    return torch.tanh(self.proj(hidden_states))


class _WeightedTransformer(torch.nn.Module):

  def __init__(self, num_blocks: int = 4):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_WeightedBlock() for _ in range(num_blocks)])

  def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
    return hidden_states


def _ab_pipe():
  """A deterministic pipeline with real weights, so two runs are comparable bit for bit.

  Block calls are counted with forward hooks rather than by wrapping `forward`, which would hide
  the `hidden_states` parameter the probe looks for.
  """

  class Pipe:

    def __init__(self):
      torch.manual_seed(0)
      self.transformer = _WeightedTransformer()
      self.calls = []
      self.per_step = []
      for block in self.transformer.transformer_blocks:
        block.register_forward_hook(lambda *_: self.calls.append(1))

    def __call__(self, hidden_states: torch.Tensor, steps: int = 4):
      out = None
      for _ in range(steps):
        before = len(self.calls)
        out = self.transformer(hidden_states=hidden_states)
        self.per_step.append(len(self.calls) - before)
      return out

  return Pipe()


def test_auto_matches_a_handwritten_adapter_bit_exact():
  """The probed adapter must produce exactly what the equivalent handwritten adapter produces.

  `_finish_post_init` forces `check_forward_pattern=False`, and the pattern matcher returns True
  unconditionally in that mode, so a mis-inferred pattern installs a wrong block wrapper without
  any error. Only a bit-exact A/B against a handwritten adapter with the same blocks, pattern and
  config can catch that.
  """
  import cache_dit

  config = dict(Fn_compute_blocks=1,
                Bn_compute_blocks=1,
                residual_diff_threshold=1e9,
                max_warmup_steps=1)
  hidden = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)

  manual = _ab_pipe()
  manual_adapter = BlockAdapter(pipe=manual,
                                transformer=manual.transformer,
                                blocks=[manual.transformer.transformer_blocks],
                                forward_pattern=[ForwardPattern.Pattern_3])
  cache_dit.enable_cache(manual_adapter, cache_config=cache_dit.DBCacheConfig(**config))
  expected = manual(hidden, steps=4)

  auto = _ab_pipe()
  cache_dit.enable_cache(auto, cache_config=cache_dit.DBCacheConfig(**config), auto=True)
  actual = auto(hidden, steps=4)

  assert auto.per_step == manual.per_step, "the two adapters executed different block traces"
  assert auto.per_step == [4, 2, 2, 2], f"the cache never engaged: {auto.per_step}"
  assert torch.equal(expected, actual), "the probed adapter does not match the handwritten one"


class _MixingBlock(torch.nn.Module):
  """A two-output block whose streams interact, so execution order changes the result.

  `_DeterministicBlock` scales each stream independently, which makes its four blocks commute: a
  wrapper that ran them in the wrong order would still produce identical tensors and the A/B would
  silently pass. Both streams keep their own width, so no concatenation is involved.
  """

  def __init__(self, seed: int):
    super().__init__()
    torch.manual_seed(seed)
    self.hid = torch.nn.Linear(8, 8)
    self.enc = torch.nn.Linear(8, 8)

  def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, *args,
              **kwargs):
    hidden = self.hid(hidden_states) + self.enc(encoder_hidden_states)
    encoder = self.enc(encoder_hidden_states) - self.hid(hidden_states)
    return encoder, hidden


class _MixingTransformer(torch.nn.Module):
  """Runs the mixing blocks as a real transformer, so the deferred capture hook fires."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_MixingBlock(seed) for seed in range(4)])

  def forward(self,
              hidden_states: torch.Tensor,
              encoder_hidden_states: torch.Tensor = None,
              return_dict: bool = False):
    for block in self.transformer_blocks:
      encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states)
    return hidden_states


def _two_output_pipe(hidden, encoder):
  """A two-output (Pattern_1) pipeline whose block calls are counted by forward hooks."""

  class Pipe:

    def __init__(self):
      self.transformer = _MixingTransformer()
      self.calls = []
      self.per_step = []
      for block in self.transformer.transformer_blocks:
        block.register_forward_hook(lambda *_: self.calls.append(1))

    def __call__(self, steps: int = 4):
      out = None
      for _ in range(steps):
        before = len(self.calls)
        out = self.transformer(hidden_states=hidden, encoder_hidden_states=encoder)
        self.per_step.append(len(self.calls) - before)
      return out

  return Pipe()


def test_auto_matches_a_handwritten_adapter_for_a_two_output_pattern():
  """The deferred path must infer a two-output pattern as exactly as the eager one does."""
  import cache_dit

  config = dict(Fn_compute_blocks=1,
                Bn_compute_blocks=1,
                residual_diff_threshold=1e9,
                max_warmup_steps=1)
  hidden = torch.arange(64, dtype=torch.float32).reshape(1, 8, 8)
  encoder = torch.full((1, 8, 8), 0.25)

  manual = _two_output_pipe(hidden, encoder)
  manual_adapter = BlockAdapter(pipe=manual,
                                transformer=manual.transformer,
                                blocks=[manual.transformer.transformer_blocks],
                                forward_pattern=[ForwardPattern.Pattern_1])
  cache_dit.enable_cache(manual_adapter, cache_config=cache_dit.DBCacheConfig(**config))
  expected = manual(steps=4)

  auto = _two_output_pipe(hidden, encoder)
  auto_adapter = AutoBlockAdapter(pipe=auto)
  cache_dit.enable_cache(auto_adapter, cache_config=cache_dit.DBCacheConfig(**config))
  actual = auto(steps=4)

  assert auto_adapter.forward_pattern == [[ForwardPattern.Pattern_1]]
  assert auto.per_step == manual.per_step, "the two adapters executed different block traces"
  assert auto.per_step == [4, 2, 2, 2], f"the cache never engaged: {auto.per_step}"
  assert torch.equal(expected, actual), "the probed two-output pattern does not match"


def test_after_probe_callbacks_run_in_order_after_the_cache_is_installed():
  """Callbacks must run in registration order, and only once the cache is really wired."""
  import cache_dit

  pipe, _ = _deferred_pipe()
  adapter = AutoBlockAdapter(pipe=pipe)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))

  ran = []
  adapter._after_probe_callbacks = [
    lambda: ran.append(("first", adapter.blocks_name is not None)),
    lambda: ran.append(("second", pipe.per_step == [])),
  ]

  pipe(steps=2)

  assert ran == [("first", True), ("second", True)]


def test_cli_cache_config_parses_auto():
  """`--cache-config 'auto=true'` must reach `args.auto`.

  Parsing only: `optimize.py` forwarding `args.auto` into `enable_cache` is not covered here.
  """
  from cache_dit.cli import utils as cli_utils

  parser = cli_utils.get_args(parse=False)

  args = cli_utils.maybe_postprocess_args(parser.parse_args(["--cache-config",
                                                             "DBCache,auto=true"]))
  assert args.auto is True
  assert args.cache is True

  args = cli_utils.maybe_postprocess_args(parser.parse_args(["--cache-config", "DBCache"]))
  assert args.auto is False

  args = cli_utils.maybe_postprocess_args(parser.parse_args(["--cache-config", "auto=True"]))
  assert args.auto is True


def test_cli_cache_config_parses_probe_knobs():
  """`probe_fake` and `stacks_policy` must be accepted and reach the parsed args."""
  from cache_dit.cli import utils as cli_utils

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(
    parser.parse_args(["--cache-config", "DBCache,auto=true,probe_fake=false,stacks_policy=all"]))

  assert (args.auto, args.probe_fake, args.stacks_policy) == (True, False, "all")

  args = cli_utils.maybe_postprocess_args(parser.parse_args(["--cache-config",
                                                             "DBCache,auto=true"]))
  assert (args.probe_fake, args.stacks_policy) == (True, "longest")

  with pytest.raises(Exception):
    cli_utils.maybe_postprocess_args(
      parser.parse_args(["--cache-config", "DBCache,stacks_policy=bogus"]))


def test_optimize_forwards_auto_and_defers_transformer_compile(monkeypatch):
  """`maybe_apply_optimization` must forward `args.auto` and defer compilation past the probe.

  Compiling before the probe would compile a transformer whose repeated blocks have not been
  discovered yet, and the result would then be thrown away by `mock_blocks`.
  """
  from cache_dit.cli import optimize
  from cache_dit.cli import utils as cli_utils

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(
    parser.parse_args([
      "--cache-config",
      "DBCache,Fn=1,Bn=1,rdt=1e9,ws=1,auto=true",
      "--compile-config",
      "transformer",
    ]))

  compiled = []
  monkeypatch.setattr(optimize, "maybe_compile_transformer",
                      lambda _args, target: compiled.append(target))

  pipe, calls = _deferred_pipe()
  # `maybe_apply_optimization` ends with a pipeline move, which the bare fixture does not have.
  pipe.to = lambda *args, **kwargs: pipe
  optimize.maybe_apply_optimization(args, pipe)

  adapter = pipe._cache_dit_auto_adapter
  assert adapter._deferred_transformer is not None
  assert compiled == [], "the transformer was compiled before the probe ran"
  assert len(adapter._after_probe_callbacks) == 1

  pipe(steps=2)

  assert adapter._deferred_transformer is None
  assert pipe.per_step == [4, 2], f"the cache never engaged: {pipe.per_step}"
  assert len(compiled) == 1, f"compilation did not run after the probe: {compiled}"
  assert len(calls) == _PROBE_CALLS + sum(pipe.per_step)


def test_optimize_reports_a_missing_deferred_adapter():
  """`auto=true` without a deferred adapter must fail loudly, not silently skip compilation."""
  from cache_dit.cli import optimize

  pipe, _ = _deferred_pipe()
  with pytest.raises(ValueError, match="did not install a deferred adapter"):
    optimize._auto_adapter_of(pipe)


def test_meta_device_parameters_force_a_real_tensor_probe(monkeypatch):
  """Layerwise offload parks weights on meta, where fake activations cannot mix.

  The fallback has to be automatic so the default `probe_fake=True` also works under layerwise
  offload; callers can independently force a real probe through `enable_cache` or `--cache-config`.
  Without the fallback, the probe fails with `FakeTensorDeviceMismatchError` on MiniMax-H3 with
  `--offload-config layerwise`.
  """
  from cache_dit.caching.block_adapters import auto_block_adapters as aba

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  transformer = _WeightedTransformer()
  transformer.to("meta")
  with pytest.raises(RuntimeError, match="probe-stub"):
    AutoBlockAdapter(transformer=transformer, probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))

  assert seen["fake"] is False, "meta-device weights did not force a real-tensor probe"


def test_offloaded_parameters_on_real_devices_keep_the_fake_probe(monkeypatch):
  """Weights on CPU or CUDA are fine for a fake probe; only the meta device is not."""
  from cache_dit.caching.block_adapters import auto_block_adapters as aba

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  with pytest.raises(RuntimeError, match="probe-stub"):
    AutoBlockAdapter(transformer=_WeightedTransformer(),
                     probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))

  assert seen["fake"] is True


def test_two_threads_share_a_single_probe():
  """A second thread must wait for the probe instead of racing it.

  Returning early would make the second caller report a bogus "probe did not install the cache"
  error, and probing twice would install two cache contexts. The waiter uses `steps=0` because
  concurrent inference on one pipeline is not safe for reasons unrelated to this change.
  """
  import cache_dit

  entered = threading.Event()
  release = threading.Event()
  calls = []

  class SlowBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      calls.append(1)
      return hidden_states * 0.9

  class Pipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()
      self.transformer.transformer_blocks = torch.nn.ModuleList([SlowBlock() for _ in range(4)])
      self.block_first = True

    def __call__(self, steps: int = 1):
      if self.block_first:
        # Hold the capture run open so the second thread is guaranteed to hit the probe.
        self.block_first = False
        entered.set()
        release.wait(timeout=30)
      for _ in range(steps):
        self.transformer(hidden_states=torch.randn(1, 8, 16))

  pipe = Pipe()
  cache_dit.enable_cache(pipe,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1),
                         auto=True)

  errors = []

  def run(steps: int) -> None:
    try:
      pipe(steps=steps)
    except BaseException as exc:  # noqa: BLE001 - any exception is a failure
      errors.append(exc)

  first = threading.Thread(target=run, args=(2, ))
  first.start()
  assert entered.wait(timeout=30), "the probe never started"
  second = threading.Thread(target=run, args=(0, ))
  second.start()
  time.sleep(0.5)
  waited = second.is_alive()
  release.set()
  first.join(timeout=60)
  second.join(timeout=60)

  assert waited, "the second thread did not wait for the probe"
  assert not errors, f"a thread failed: {errors!r}"
  # One fake probe over four blocks, then the first thread's warmup step (4) and cached step (2).
  assert len(calls) == _PROBE_CALLS + 6, f"the probe ran more than once: {len(calls)} block calls"


def test_auto_block_adapter_parallel_probe_and_sp_split_output_index():
  from cache_dit.caching.block_adapters.auto_block_adapters import (
    ProbeCall,
    _infer_hidden_output_index,
  )

  par_mod = torch.nn.Module()
  par_mod._cache_dit_tp_runtime = object()
  assert AutoBlockAdapter()._probe_fake_for(par_mod, {}) is False

  mk = lambda rows: [
    ProbeCall(fqn=f"blocks.{i}",
              cls_name="Block",
              tensor_args=(),
              bound_tensor_args={"hidden_states": h},
              tensor_kwargs={},
              non_tensor_kwargs=(),
              outputs=outs,
              shapes=shapes,
              output_is_sequence=True,
              output_kinds=("tensor", "tensor")) for i, h, outs, shapes in rows
  ]
  case_1 = (
    (0, 1, (2, 3), {
      1: (1, 16, 8),
      2: (1, 8, 8),
      3: (1, 5, 8)
    }),
    (1, 4, (5, 6), {
      4: (1, 8, 8),
      5: (1, 5, 8),
      6: (1, 8, 8)
    }),
  )
  case_2 = (
    (0, 1, (2, 3), {
      1: (1, 16, 8),
      2: (1, 5, 8),
      3: (1, 8, 8)
    }),
    (1, 4, (5, 6), {
      4: (1, 8, 8),
      5: (1, 5, 8),
      6: (1, 16, 8)
    }),
  )
  for rows in (case_1, case_2):
    assert _infer_hidden_output_index(mk(rows), "blocks") == 1

  with pytest.raises(ValueError, match=r"\(1, 7, 8\)"):
    _infer_hidden_output_index(
      mk(((0, 1, (2, 3), {
        1: (1, 16, 8),
        2: (1, 4, 8),
        3: (1, 4, 8)
      }), (1, 4, (5, 6), {
        4: (1, 8, 8),
        5: (1, 7, 8),
        6: (1, 7, 8)
      }))), "blocks")


def test_probe_forks_the_rng_of_the_devices_the_probe_runs_on(monkeypatch):
  """The probe must fork the generators of the devices it actually draws on."""
  from cache_dit.caching.block_adapters import auto_probe

  if not torch.accelerator.is_available():
    pytest.skip("no accelerator available")
  accelerator = torch.accelerator.current_accelerator()

  forked = {}
  real_fork = torch.random.fork_rng

  def _record_fork(devices=None, device_type="cuda", enabled=True):
    forked["devices"] = list(devices) if devices is not None else None
    return real_fork(devices=devices, device_type=device_type, enabled=enabled)

  monkeypatch.setattr(torch.random, "fork_rng", _record_fork)

  transformer = _WeightedTransformer()
  transformer.to("meta")
  # Layerwise offload parks weights on meta while activations stay on the accelerator.
  inputs = dict(hidden_states=torch.randn(1, 8, 8, device=accelerator))
  expected = auto_probe._probe_devices(transformer, inputs)
  assert expected, "the probe inputs carry no accelerator device, so this test proves nothing"
  forked.clear()

  with pytest.raises(RuntimeError):
    auto_probe.probe_transformer(transformer, inputs, ["transformer_blocks.0"], fake=False)

  assert forked["devices"] == expected, "the probe did not fork the devices it runs on"


def test_probe_devices_cover_parameters_and_inputs():
  """`_probe_devices` is the union of where the weights and the probe inputs live."""
  from cache_dit.caching.block_adapters import auto_probe

  if not torch.accelerator.is_available():
    pytest.skip("no accelerator available")
  accelerator = torch.accelerator.current_accelerator()

  on_cpu_inputs = dict(hidden_states=torch.randn(1, 8, 8))
  device = torch.device(accelerator.type, 0)

  on_device = _WeightedTransformer().to(device)
  assert auto_probe._probe_devices(on_device, on_cpu_inputs) == sorted(
    {param.device.index
     for param in on_device.parameters()})

  offloaded = _WeightedTransformer().to("meta")
  on_device_inputs = dict(hidden_states=torch.randn(1, 8, 8, device=device))
  assert auto_probe._probe_devices(offloaded, on_device_inputs) == [0]

  nested = dict(latents=[torch.randn(1, 8, 8, device=device)])
  assert auto_probe._probe_devices(offloaded, nested) == [0]


def test_probe_devices_is_empty_without_an_accelerator(monkeypatch):
  """No accelerator means nothing to fork, and the probe must not fail on that."""
  from cache_dit.caching.block_adapters import auto_probe

  monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
  assert auto_probe._probe_devices(_WeightedTransformer(),
                                   dict(hidden_states=torch.randn(1, 8, 8))) == []
