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
  without saying so, so the adapter reports it and asks for an explicit decision.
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
    AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe)

  adapter = AutoBlockAdapter(transformer=TwoStack(),
                             probe_inputs=probe,
                             exclude_blocks_names=["extra_blocks"])
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]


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

  both = AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe)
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
    AutoBlockAdapter(transformer=NeedsUnknown())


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
  """The auto result must equal what `flux_adapter` declares for FLUX.1."""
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

  adapter = AutoBlockAdapter(transformer=transformer)

  assert adapter.blocks_name == ["transformer_blocks", "single_transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_1, ForwardPattern.Pattern_1]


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

  adapter = AutoBlockAdapter(transformer=transformer)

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
    exclude_blocks_names=["mode_blocks.image", "mode_blocks.image_cond", "txt_mode_blocks"],
  )

  assert adapter.blocks_name == ["single_transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_1]


def test_legacy_auto_mode_still_requires_a_forward_pattern():
  """`BlockAdapter(auto=True)` keeps its old contract: the pattern is never inferred there."""
  import cache_dit

  transformer = _SimpleTransformer()

  # The assertion lives in `auto_block_adapter`, which `enable_cache` reaches through `cachify`.
  with pytest.raises(AssertionError, match="forward_pattern"):
    cache_dit.enable_cache(
      BlockAdapter(transformer=transformer, auto=True),
      cache_config=cache_dit.DBCacheConfig(),
    )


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

  adapter = AutoBlockAdapter(transformer=transformer)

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
                             probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)))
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
