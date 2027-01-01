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

  def forward(self, hidden_states: torch.Tensor, encoder_hidden_states=None, **kwargs):
    encoder = encoder_hidden_states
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
        out = block(hidden_states, encoder_hidden_states)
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
  without saying so, so the default `all` policy reports it and asks for an explicit decision.
  The legacy `longest` policy remains available as an explicit escape hatch.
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


def _make_stack_transformer(sizes: dict) -> torch.nn.Module:
  """Build a transformer whose forward runs every stack in order, e.g. {"a": 8, "b": 2}."""

  class StackTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      for name, count in sizes.items():
        setattr(self, name, torch.nn.ModuleList([_SimpleBlock() for _ in range(count)]))

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for name in sizes:
        for block in getattr(self, name):
          hidden_states = block(hidden_states)
      return hidden_states

  return StackTransformer()


def test_default_policy_caches_all_stacks_when_every_stack_is_small():
  """All-short models skip the size guard entirely, so the default caches every stack."""
  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer({"transformer_blocks": 3, "extra_blocks": 2})

  adapter = AutoBlockAdapter(transformer=transformer, probe_inputs=probe)
  assert adapter.blocks_name == ["transformer_blocks", "extra_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3, ForwardPattern.Pattern_3]

  longest = AutoBlockAdapter(transformer=transformer, probe_inputs=probe, stacks_policy="longest")
  assert longest.blocks_name == ["transformer_blocks"]

  with pytest.raises(ValueError, match="stacks_policy"):
    AutoBlockAdapter(transformer=transformer, probe_inputs=probe, stacks_policy="bogus")


@pytest.mark.parametrize(
  "sizes,expected",
  [
    ({
      "transformer_blocks": 8,
      "extra_blocks": 2
    }, ["transformer_blocks"]),
    # FLUX.2-klein-4B's shape: the default four-block threshold retains both stacks.
    ({
      "transformer_blocks": 5,
      "extra_blocks": 20
    }, ["transformer_blocks", "extra_blocks"]),
  ])
def test_default_policy_skips_short_stacks_above_the_size_guard(sizes, expected):
  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer(sizes)

  adapter = AutoBlockAdapter(transformer=transformer, probe_inputs=probe)
  assert adapter.blocks_name == expected

  unguarded = AutoBlockAdapter(transformer=transformer, probe_inputs=probe, min_stack_blocks=0)
  assert unguarded.blocks_name == list(sizes)

  longest = AutoBlockAdapter(transformer=transformer, probe_inputs=probe, stacks_policy="longest")
  assert longest.blocks_name == [max(sizes, key=sizes.get)]


def test_min_stack_blocks_discriminates_candidates():
  """The threshold, not `longest`, decides: 8+2+2 with min=3 keeps only the 8-block stack."""
  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer({
    "transformer_blocks": 8,
    "extra_blocks": 2,
    "tail_blocks": 2
  })

  adapter = AutoBlockAdapter(transformer=transformer, probe_inputs=probe, min_stack_blocks=3)
  assert adapter.blocks_name == ["transformer_blocks"]

  everything = AutoBlockAdapter(transformer=transformer, probe_inputs=probe, min_stack_blocks=2)
  assert everything.blocks_name == ["transformer_blocks", "extra_blocks", "tail_blocks"]


def test_explicit_stack_filters_override_the_size_guard():
  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer({"transformer_blocks": 8, "extra_blocks": 2})

  included = AutoBlockAdapter(transformer=transformer,
                              probe_inputs=probe,
                              include_blocks_names=["extra_blocks"])
  assert included.blocks_name == ["extra_blocks"]

  excluded = AutoBlockAdapter(transformer=transformer,
                              probe_inputs=probe,
                              exclude_blocks_names=["transformer_blocks"])
  assert excluded.blocks_name == ["extra_blocks"]


def test_auto_rejects_only_one_block_stacks_as_zero_savings():
  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer({"transformer_blocks": 1})
  with pytest.raises(ValueError, match="zero-savings one-block"):
    AutoBlockAdapter(transformer=transformer, probe_inputs=probe)


def test_auto_stack_report_is_structured_in_summary():
  import cache_dit

  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer({"transformer_blocks": 5, "extra_blocks": 2})
  adapter = AutoBlockAdapter(transformer=transformer, probe_inputs=probe)

  report = adapter._auto_stack_report
  assert [item["name"] for item in report["cached"]] == ["transformer_blocks"]
  assert report["skipped"] == [{
    "name": "extra_blocks",
    "blocks": 2,
    "reason": "fewer than min_stack_blocks=4",
    "transformer": "StackTransformer",
  }]
  assert cache_dit.summary(adapter, logging=False)[0].auto_stack_report == report

  pipe, _ = _deferred_pipe()
  cache_dit.enable_cache(pipe,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1),
                         auto=True)
  pipe(steps=2)
  pipeline_report = cache_dit.summary(pipe, logging=False)[-1].auto_stack_report
  assert [item["name"] for item in pipeline_report["cached"]] == ["transformer_blocks"]
  cache_dit.disable_cache(pipe)


def test_min_stack_blocks_rejects_negative_values():
  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer({"transformer_blocks": 8, "extra_blocks": 2})
  with pytest.raises(ValueError, match="min_stack_blocks"):
    AutoBlockAdapter(transformer=transformer, probe_inputs=probe, min_stack_blocks=-1)


def test_min_stack_blocks_negative_is_rejected_even_with_explicit_filters():
  """Validation happens at construction, so include/exclude cannot bypass it."""
  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer({"transformer_blocks": 8, "extra_blocks": 2})
  with pytest.raises(ValueError, match="min_stack_blocks"):
    AutoBlockAdapter(transformer=transformer,
                     probe_inputs=probe,
                     include_blocks_names=["extra_blocks"],
                     min_stack_blocks=-1)


def test_size_guard_logs_skipped_stacks_with_block_counts(caplog, monkeypatch):
  """The guard must name the skipped stacks and their sizes, not drop them silently."""
  import logging

  from cache_dit.caching.block_adapters import auto_block_adapters

  # The logger does not propagate, so the handler is attached directly.
  monkeypatch.setattr(auto_block_adapters.logger, "handlers", [caplog.handler])
  monkeypatch.setattr(auto_block_adapters.logger, "level", logging.INFO)
  probe = dict(hidden_states=torch.randn(1, 8, 16))
  transformer = _make_stack_transformer({"transformer_blocks": 8, "extra_blocks": 2})

  adapter = AutoBlockAdapter(transformer=transformer, probe_inputs=probe)

  assert adapter.blocks_name == ["transformer_blocks"]
  assert "Skipping short block stack" in caplog.text
  assert "extra_blocks (2 blocks)" in caplog.text
  assert "min_stack_blocks=4" in caplog.text


def test_longest_policy_escapes_an_unreached_stack():
  """Default `all` refuses a stack the probe never reached; `longest` is the escape hatch."""

  class TwoStack(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])
      self.extra_blocks = torch.nn.ModuleList([_SimpleBlock() for _ in range(2)])

    def forward(self, hidden_states: torch.Tensor, use_extra: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      if use_extra:
        for block in self.extra_blocks:
          hidden_states = block(hidden_states)
      return hidden_states

  probe = dict(hidden_states=torch.randn(1, 8, 16), use_extra=False)
  with pytest.raises(ValueError, match="could not describe.*extra_blocks") as excinfo:
    AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe)
  assert '`stacks_policy="longest"`' in str(excinfo.value)
  assert "exclude_blocks_names=stack.a+stack.b" in str(excinfo.value)

  adapter = AutoBlockAdapter(transformer=TwoStack(), probe_inputs=probe, stacks_policy="longest")
  assert adapter.blocks_name == ["transformer_blocks"]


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
                     probe_inputs=dict(hidden_states=torch.randn(1, 8, 16)),
                     include_blocks_names=["transformer_blocks"])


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

  The handwritten adapter caches both the double and the single stacks; the default `all` policy
  matches it, while the explicit `longest` policy caches only one stack.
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

  adapter = AutoBlockAdapter(transformer=transformer, probe_now=True)

  assert adapter.blocks_name == ["transformer_blocks", "single_transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_1, ForwardPattern.Pattern_1]

  longest = AutoBlockAdapter(transformer=transformer, probe_now=True, stacks_policy="longest")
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


def _make_tiny_wan(patch_size=(1, 2, 2)):
  diffusers = pytest.importorskip("diffusers")
  if not hasattr(diffusers, "WanTransformer3DModel"):
    pytest.skip("WanTransformer3DModel needs a diffusers build with Wan support")
  torch.manual_seed(0)
  return diffusers.WanTransformer3DModel(patch_size=patch_size,
                                         num_attention_heads=2,
                                         attention_head_dim=8,
                                         in_channels=4,
                                         out_channels=4,
                                         text_dim=8,
                                         freq_dim=8,
                                         ffn_dim=32,
                                         num_layers=2,
                                         cross_attn_norm=True,
                                         qk_norm="rms_norm_across_heads",
                                         eps=1e-6,
                                         rope_max_seq_len=1024).eval()


def _tiny_wan_inputs():
  generator = torch.Generator(device="cpu").manual_seed(1)
  return dict(hidden_states=torch.randn(1, 4, 1, 4, 4, generator=generator),
              timestep=torch.tensor([1.0]),
              encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
              return_dict=False)


@pytest.mark.parametrize(("value", "expected"), [
  (None, (1, 1, 1)),
  (2, (1, 2, 2)),
  ((1, 2, 2), (1, 2, 2)),
  ([1, 2, 2], (1, 2, 2)),
  ((1, 1), (1, 1, 1)),
  ([2, 3], (1, 2, 3)),
])
def test_patch_size_axes_accepts_int_sequence_and_loaded_list(value, expected):
  """Loaded Wan configs carry a list while tiny fixtures use a tuple."""

  from cache_dit.caching.block_adapters.auto_block_adapters import _patch_size_axes

  assert _patch_size_axes(value) == expected


@pytest.mark.parametrize("value", [(1, 2, 3, 4), (), (0, 2, 2), True, 2.5, {"h": 2}])
def test_patch_size_axes_rejects_invalid_values(value):
  """Invalid patch sizes report a readable ValueError instead of a bare TypeError."""

  from cache_dit.caching.block_adapters.auto_block_adapters import _patch_size_axes

  with pytest.raises(ValueError, match="patch_size"):
    _patch_size_axes(value)


def test_synthesize_probe_inputs_for_wan_is_5d_and_uses_text_dim():
  """Wan needs a `(B, C, T, H, W)` latent and `encoder_hidden_states` width `text_dim`."""

  from cache_dit.caching.block_adapters.auto_block_adapters import _synthesize_probe_inputs

  inputs = _synthesize_probe_inputs(_make_tiny_wan(patch_size=[1, 2, 2]))

  assert inputs["hidden_states"].shape == (1, 4, 1, 4, 4)
  assert inputs["encoder_hidden_states"].shape == (1, 4, 8)


def test_takes_5d_hidden_states_uses_ast_unpack_contract():
  """Exactly five names unpacked from `hidden_states.shape` identify a 5D latent."""

  from cache_dit.caching.block_adapters.auto_block_adapters import (
    _synthesize_probe_inputs,
    _takes_4d_hidden_states,
    _takes_5d_hidden_states,
  )

  class _SixNameUnpack(torch.nn.Module):

    def forward(self, hidden_states):
      batch, patches, channels, frames, height, width = hidden_states.shape
      return hidden_states

  class _PoseShapeUnpack(torch.nn.Module):

    def forward(self, hidden_states, pose_hidden_states):
      if pose_hidden_states.shape[2] != hidden_states.shape[2]:
        batch, channels, frames, height, width = pose_hidden_states.shape
        return hidden_states
      return hidden_states

  class _MultilineUnpack(torch.nn.Module):

    def forward(self, hidden_states):
      (
        batch,
        channels,
        frames,
        height,
        width,
      ) = hidden_states.shape
      return hidden_states

  class _MixedRankTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.config = type("Config", (), {
        "patch_size": 2,
        "in_channels": 4,
        "joint_attention_dim": 16,
      })()

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
      if hidden_states.shape[2] != 4:
        raise ValueError(hidden_states.shape)
      (batch, channels, frames, height, width) = hidden_states.shape
      return hidden_states

  assert _takes_5d_hidden_states(_SixNameUnpack()) is False
  assert _takes_5d_hidden_states(_PoseShapeUnpack()) is False
  assert _takes_5d_hidden_states(_MultilineUnpack()) is True
  mixed = _MixedRankTransformer()
  assert _takes_4d_hidden_states(mixed) is True
  assert _takes_5d_hidden_states(mixed) is True
  assert _synthesize_probe_inputs(mixed)["hidden_states"].shape == (1, 4, 1, 4, 4)


def test_takes_5d_hidden_states_returns_false_on_unparseable_source(monkeypatch):
  """Broken forward source must fall back to the default latent rank."""

  import inspect

  from cache_dit.caching.block_adapters.auto_block_adapters import _takes_5d_hidden_states

  class _UnusedTransformer(torch.nn.Module):

    def forward(self, hidden_states):
      return hidden_states

  monkeypatch.setattr(inspect, "getsource", lambda fn: "def forward(:\n")
  assert _takes_5d_hidden_states(_UnusedTransformer()) is False


def test_synthesize_probe_inputs_keeps_4d_and_3d_shapes():
  """The 5D rule must not change existing Qwen 4D or FLUX 3D synthesized inputs."""

  from cache_dit.caching.block_adapters.auto_block_adapters import _synthesize_probe_inputs

  class _SpatialTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.config = type("Config", (), {
        "patch_size": 2,
        "in_channels": 4,
        "joint_attention_dim": 16,
      })()
      self.proj = torch.nn.Linear(4, 4)

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
      if hidden_states.shape[2] != 4:
        raise ValueError(hidden_states.shape)
      return self.proj(hidden_states)

  class _TokenTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.config = type("Config", (), {
        "patch_size": 2,
        "in_channels": 4,
        "joint_attention_dim": 16,
      })()
      self.proj = torch.nn.Linear(4, 4)

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
      return self.proj(hidden_states)

  spatial = _synthesize_probe_inputs(_SpatialTransformer())
  tokens = _synthesize_probe_inputs(_TokenTransformer())

  assert spatial["hidden_states"].shape == (1, 4, 8, 8)
  assert tokens["hidden_states"].shape == (1, 8, 4)


def test_tiny_wan_probe_now_detects_video_stack():
  """Eager probing must find Wan's `blocks` stack and infer Pattern_2."""

  adapter = AutoBlockAdapter(transformer=_make_tiny_wan(), probe_now=True)

  assert adapter.blocks_name == ["blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_2]
  assert len(adapter.blocks[0]) == 2


def test_tiny_wan_transformer_only_constructs_and_probes():
  """Transformer-only construction probes eagerly and reaches the same stack."""

  adapter = AutoBlockAdapter(transformer=_make_tiny_wan())

  assert adapter.blocks_name == ["blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_2]


def test_invalid_patch_size_reports_value_error():
  """A malformed patch_size fails with a readable ValueError instead of a raw TypeError."""

  class _Block(torch.nn.Module):

    def forward(self, hidden_states):
      return hidden_states * 0.5

  class _BadPatchTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.config = type("Config", (), {"patch_size": (1, 2, 3, 4), "in_channels": 4})()
      self.blocks = torch.nn.ModuleList([_Block(), _Block()])

    def forward(self, hidden_states):
      for block in self.blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  with pytest.raises(ValueError, match="patch_size"):
    AutoBlockAdapter(transformer=_BadPatchTransformer(), probe_now=True)


def test_tiny_wan_mc0_is_bit_exact_and_cache_hits():
  """Wan v2 must reproduce stock bit for bit at `mc=0` and hit with cache enabled."""

  import copy
  import cache_dit

  wan = _make_tiny_wan()
  stock = copy.deepcopy(wan)
  inputs = _tiny_wan_inputs()
  with torch.no_grad():
    expected = stock(**inputs)

  adapter = AutoBlockAdapter(transformer=wan, probe_now=True)
  config = cache_dit.DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=0,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    num_inference_steps=4,
    enable_separate_cfg=False,
  )
  cache_dit.enable_cache(adapter, cache_config=config)
  try:
    with torch.no_grad():
      actual = wan(**inputs)
    assert isinstance(actual, tuple) and len(actual) == 1
    assert torch.equal(actual[0], expected[0])
    stats = [c.stats() for c in wan._cache_dit_v2_installer.coordinators]
    assert stats
    for item in stats:
      assert item["cached_steps"] == 0
      assert item["compute_blocks"] == item["dispatch_blocks"]
  finally:
    cache_dit.disable_cache(adapter)

  wan = _make_tiny_wan()
  adapter = AutoBlockAdapter(transformer=wan, probe_now=True)
  config.max_cached_steps = -1
  cache_dit.enable_cache(adapter, cache_config=config)
  try:
    with torch.no_grad():
      for _ in range(4):
        wan(**inputs)
    stats = [c.stats() for c in wan._cache_dit_v2_installer.coordinators]
    assert stats
    for item in stats:
      assert item["cached_steps"] > 0, item
      assert item["compute_blocks"] < item["dispatch_blocks"], item
  finally:
    cache_dit.disable_cache(adapter)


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
                                                              Bn_compute_blocks=0,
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


def test_positional_probe_tokens_preserve_identity_without_holding_outputs():
  """Identity tokens keep per-call tensor identity without pinning every block output alive."""
  import weakref

  from cache_dit.caching.block_adapters.auto_probe import _ProbeIdentities, probe_transformer

  class PositionalBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor,
                rotary: torch.Tensor) -> torch.Tensor:
      return hidden_states + temb + rotary

  class PositionalTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([PositionalBlock() for _ in range(3)])
      self.output_refs = []

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, rotary: torch.Tensor):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states, temb, rotary)
        self.output_refs.append(weakref.ref(hidden_states))
      return hidden_states

  transformer = PositionalTransformer()
  result = probe_transformer(
    transformer,
    dict(hidden_states=torch.randn(1, 8, 16),
         temb=torch.randn(1, 8, 16),
         rotary=torch.randn(1, 8, 16)),
    [f"transformer_blocks.{i}" for i in range(3)],
    fake=False,
  )

  calls = result.calls
  assert len(calls) == 3
  # Shared positional arguments keep one token across calls; each block output chains into the
  # next block's hidden input under the same token, and distinct temporaries get distinct tokens.
  assert len({call.bound_tensor_args["temb"] for call in calls}) == 1
  assert len({call.bound_tensor_args["rotary"] for call in calls}) == 1
  assert len({call.outputs[0] for call in calls}) == 3
  assert calls[0].outputs[0] == calls[1].bound_tensor_args["hidden_states"]
  assert calls[1].outputs[0] == calls[2].bound_tensor_args["hidden_states"]
  assert calls[0].bound_tensor_args["hidden_states"] != calls[1].bound_tensor_args["hidden_states"]
  assert result.refs == [], "weak-referencable tensors must not be held alive"
  assert all(ref() is None for ref in transformer.output_refs), "block outputs stayed referenced"

  class _Obj:
    pass

  registry = _ProbeIdentities()
  dead = _Obj()
  dead_ref = weakref.ref(dead)
  dead_token = registry.token(dead)
  del dead
  candidate = _Obj()
  registry._entries[id(candidate)] = (dead_ref, dead_token)
  assert registry.token(candidate) != dead_token, "a stale entry reused the old token"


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
                                                              Bn_compute_blocks=0,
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
                                                              Bn_compute_blocks=0,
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
                                                              Bn_compute_blocks=0,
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
                         cache_config=cache_dit.DBCacheConfig(mode="v1",
                                                              Fn_compute_blocks=1,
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


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_auto_matches_a_handwritten_adapter_bit_exact(mode):
  """The probed adapter must produce exactly what the equivalent handwritten adapter produces.

  `_finish_post_init` forces `check_forward_pattern=False`, and the pattern matcher returns True
  unconditionally in that mode, so a mis-inferred pattern installs a wrong block wrapper without
  any error. Only a bit-exact A/B against a handwritten adapter with the same blocks, pattern and
  config can catch that.
  """
  import cache_dit

  config = dict(mode=mode,
                Fn_compute_blocks=1,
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
  expected_trace = [4, 2, 2, 2] if mode == "v1" else [4, 4, 4, 4]
  assert auto.per_step == expected_trace, f"unexpected block dispatch trace: {auto.per_step}"
  if mode == "v2":
    stats = [item.stats() for item in auto.transformer._cache_dit_v2_installer.coordinators]
    assert sum(item["compute_blocks"] for item in stats) < sum(item["dispatch_blocks"]
                                                               for item in stats)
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


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_auto_matches_a_handwritten_adapter_for_a_two_output_pattern(mode):
  """The deferred path must infer a two-output pattern as exactly as the eager one does."""
  import cache_dit

  config = dict(mode=mode,
                Fn_compute_blocks=1,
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
  expected_trace = [4, 2, 2, 2] if mode == "v1" else [4, 4, 4, 4]
  assert auto.per_step == expected_trace, f"unexpected block dispatch trace: {auto.per_step}"
  if mode == "v2":
    stats = [item.stats() for item in auto.transformer._cache_dit_v2_installer.coordinators]
    assert sum(item["compute_blocks"] for item in stats) < sum(item["dispatch_blocks"]
                                                               for item in stats)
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


def test_after_probe_callback_failure_is_sticky_until_disable():
  import cache_dit

  pipe, _ = _deferred_pipe()
  adapter = AutoBlockAdapter(pipe=pipe)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  ran = []

  def fail_compile():
    raise ValueError("compile boom")

  adapter._after_probe_callbacks = [
    lambda: ran.append("first"),
    fail_compile,
    lambda: ran.append("second"),
  ]

  with pytest.raises(ValueError, match="compile boom"):
    pipe(steps=1)
  assert ran == ["first"]
  with pytest.raises(RuntimeError, match="after-probe initialization failed.*1 callback"):
    pipe(steps=1)
  assert ran == ["first"]

  cache_dit.disable_cache(pipe)
  assert adapter._after_probe_callbacks == []
  pipe(steps=1)
  assert pipe.per_step == [4]


def test_after_probe_callback_failure_reaches_waiting_threads():
  import threading
  import cache_dit

  pipe, _ = _deferred_pipe()
  adapter = AutoBlockAdapter(pipe=pipe)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  entered = threading.Event()
  finish = threading.Event()

  def fail_compile():
    entered.set()
    assert finish.wait(timeout=5)
    raise ValueError("compile boom")

  adapter._after_probe_callbacks = [fail_compile]
  errors = []

  def invoke():
    try:
      pipe(steps=1)
    except BaseException as exc:
      errors.append(exc)

  first = threading.Thread(target=invoke)
  first.start()
  assert entered.wait(timeout=5)
  second = threading.Thread(target=invoke)
  second.start()
  finish.set()
  first.join(timeout=5)
  second.join(timeout=5)

  assert not first.is_alive() and not second.is_alive()
  assert sum(isinstance(exc, ValueError) for exc in errors) == 1
  assert sum(isinstance(exc, RuntimeError) for exc in errors) == 1
  cache_dit.disable_cache(pipe)
  pipe(steps=1)
  assert pipe.per_step == [4]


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
  """Auto probe and stack-selection options must reach the parsed args."""
  from cache_dit.cli import utils as cli_utils

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(
    parser.parse_args([
      "--cache-config",
      "DBCache,auto=true,probe_fake=false,stacks_policy=all,min_stack_blocks=4,"
      "include_blocks_names=transformer_blocks+extra_blocks,"
      "exclude_blocks_names=mode_blocks.image+txt_mode_blocks",
    ]))

  assert (args.auto, args.probe_fake, args.stacks_policy) == (True, False, "all")
  assert args.min_stack_blocks == 4
  assert args.include_blocks_names == ["transformer_blocks", "extra_blocks"]
  assert args.exclude_blocks_names == ["mode_blocks.image", "txt_mode_blocks"]

  args = cli_utils.maybe_postprocess_args(parser.parse_args(["--cache-config",
                                                             "DBCache,auto=true"]))
  assert (args.probe_fake, args.stacks_policy) == (True, "all")
  assert args.min_stack_blocks == 4

  with pytest.raises(Exception):
    cli_utils.maybe_postprocess_args(
      parser.parse_args(["--cache-config", "DBCache,stacks_policy=bogus"]))
  with pytest.raises(Exception):
    cli_utils.maybe_postprocess_args(
      parser.parse_args(["--cache-config", "DBCache,min_stack_blocks=-1"]))
  with pytest.raises(ValueError, match="non-empty names"):
    cli_utils.maybe_postprocess_args(
      parser.parse_args(["--cache-config", "DBCache,include_blocks_names="]))
  with pytest.raises(ValueError, match="non-empty names"):
    cli_utils.maybe_postprocess_args(
      parser.parse_args(["--cache-config", "DBCache,exclude_blocks_names=a++b"]))


def test_enable_cache_forwards_python_auto_probe_options():
  """The direct Python API must preserve probe options on its deferred auto adapter."""
  import cache_dit

  pipe, _ = _deferred_pipe()
  cache_dit.enable_cache(pipe,
                         cache_config=cache_dit.DBCacheConfig(),
                         auto=True,
                         stacks_policy="longest",
                         min_stack_blocks=4,
                         include_blocks_names=["transformer_blocks"])
  try:
    adapter = pipe._cache_dit_auto_adapter
    assert (adapter.stacks_policy, adapter.min_stack_blocks) == ("longest", 4)
    assert adapter.include_blocks_names == ["transformer_blocks"]
  finally:
    cache_dit.disable_cache(pipe)


@pytest.mark.parametrize("probe_options,expected_probe_fields", [
  ("", ("all", 4)),
  (",stacks_policy=longest,min_stack_blocks=4", ("longest", 4)),
])
def test_optimize_forwards_auto_and_defers_transformer_compile(monkeypatch, probe_options,
                                                               expected_probe_fields):
  """`maybe_apply_optimization` must forward auto probe options and defer compilation.

  Compiling before the probe would compile a transformer whose repeated blocks have not been
  discovered yet, and the result would then be thrown away by `mock_blocks`.
  """
  from cache_dit.cli import optimize
  from cache_dit.cli import utils as cli_utils

  parser = cli_utils.get_args(parse=False)
  args = cli_utils.maybe_postprocess_args(
    parser.parse_args([
      "--cache-config",
      f"DBCache,Fn=1,Bn=1,rdt=1e9,ws=1,auto=true{probe_options}",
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
  assert (adapter.stacks_policy, adapter.min_stack_blocks) == expected_probe_fields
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
  """Meta-device weights cannot mix with fake activations, so the probe uses real tensors.

  The fallback is automatic so the default `probe_fake=True` also works under meta offload; callers
  can independently force a real probe through `enable_cache` or `--cache-config`.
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
  """Weights on CPU or CUDA with no offload hooks keep the fake probe."""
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


def test_layerwise_offload_handle_forces_a_real_tensor_probe(monkeypatch):
  """CPU-parked weights behind layerwise hooks also cannot mix with fake activations."""
  from cache_dit.caching.block_adapters import auto_block_adapters as aba
  from cache_dit.offload import layerwise_cpu_offload, remove_layerwise_offload

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  transformer = _WeightedTransformer()
  layerwise_cpu_offload(transformer, onload_device="cpu", async_transfer=False)
  try:
    with pytest.raises(RuntimeError, match="probe-stub"):
      AutoBlockAdapter(transformer=transformer,
                       probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))
    assert seen["fake"] is False, "layerwise offload did not force a real-tensor probe"
  finally:
    remove_layerwise_offload(transformer)


def test_accelerator_offload_hook_forces_a_real_tensor_probe(monkeypatch):
  pytest.importorskip("accelerate")
  from accelerate.hooks import AlignDevicesHook

  from cache_dit.caching.block_adapters import auto_block_adapters as aba

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  transformer = _WeightedTransformer()
  transformer.transformer_blocks[0]._hf_hook = AlignDevicesHook(execution_device="cpu",
                                                                offload=True)
  with pytest.raises(RuntimeError, match="probe-stub"):
    AutoBlockAdapter(transformer=transformer, probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))

  assert seen["fake"] is False, "accelerator offload hooks did not force a real-tensor probe"


def test_accelerator_placement_hook_keeps_the_fake_probe(monkeypatch):
  pytest.importorskip("accelerate")
  from accelerate.hooks import AlignDevicesHook

  from cache_dit.caching.block_adapters import auto_block_adapters as aba

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  transformer = _WeightedTransformer()
  transformer.transformer_blocks[0]._hf_hook = AlignDevicesHook(execution_device="cpu",
                                                                offload=False)
  with pytest.raises(RuntimeError, match="probe-stub"):
    AutoBlockAdapter(transformer=transformer, probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))

  assert seen["fake"] is True, "a placement-only hook must not force a real-tensor probe"


def test_fake_probe_failure_hint_names_python_and_cli_switches():
  from cache_dit.caching.block_adapters.auto_probe import probe_transformer

  class Boom(torch.nn.Module):

    def forward(self, hidden_states):
      raise RuntimeError("data-dependent shape: Could not extract specialized integer")

  with pytest.raises(RuntimeError) as excinfo:
    probe_transformer(Boom(), dict(hidden_states=torch.randn(1, 8)), [], fake=True)
  message = str(excinfo.value)
  assert "derives a tensor shape from input tensor values" in message
  assert "enable_cache(..., probe_fake=False)" in message
  assert "--cache-config 'auto=true,probe_fake=false'" in message


def test_adaln_plan_cache_forces_a_real_tensor_probe(monkeypatch):
  from cache_dit.caching.block_adapters import auto_block_adapters as aba

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  transformer = _WeightedTransformer()
  transformer.transformer_blocks[0]._adaln_plan_ctx = object()
  with pytest.raises(RuntimeError, match="probe-stub"):
    AutoBlockAdapter(transformer=transformer, probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))

  assert seen["fake"] is False, "AdaLN plan caching did not force a real-tensor probe"


def test_adapter_declared_requires_real_probe_forces_the_real_probe(monkeypatch):
  from cache_dit.caching.block_adapters import auto_block_adapters as aba

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  transformer = _WeightedTransformer()
  with pytest.raises(RuntimeError, match="probe-stub"):
    AutoBlockAdapter(transformer=transformer,
                     probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)),
                     requires_real_probe=True)

  assert seen["fake"] is False, "an adapter-level requires_real_probe did not force a real probe"


def test_registry_declares_which_adapters_need_a_real_probe():
  from cache_dit.caching.block_adapters.block_registers import BlockAdapterRegister

  assert BlockAdapterRegister.requires_real_probe_for("QwenImage21Transformer2DModel")
  assert BlockAdapterRegister.requires_real_probe_for("_QwenImage21Transformer2DModel")
  assert not BlockAdapterRegister.requires_real_probe_for("QwenImageTransformer2DModel")
  assert not BlockAdapterRegister.requires_real_probe_for("FLUX")


def test_registry_requires_real_probe_flag_can_be_cleared(monkeypatch):
  from cache_dit.caching.block_adapters.block_registers import BlockAdapterRegister

  monkeypatch.setitem(BlockAdapterRegister._adapters, "_TmpProbe", lambda *a, **k: None)
  monkeypatch.setattr(BlockAdapterRegister, "_requires_real_probe",
                      set(BlockAdapterRegister._requires_real_probe))
  BlockAdapterRegister.register("_TmpProbe", requires_real_probe=True)(lambda *a, **k: None)
  assert BlockAdapterRegister.requires_real_probe_for("_TmpProbeThing")
  BlockAdapterRegister.register("_TmpProbe")(lambda *a, **k: None)
  assert not BlockAdapterRegister.requires_real_probe_for("_TmpProbeThing")


def test_offload_hook_helper_only_flags_real_offload_hooks():
  pytest.importorskip("accelerate")
  from accelerate.hooks import AlignDevicesHook

  from cache_dit.offload.layerwise import _find_offload_related_hf_hook

  block = torch.nn.Linear(8, 8)
  block._hf_hook = AlignDevicesHook(execution_device="cpu", offload=False)
  assert _find_offload_related_hf_hook(block) is None
  block._hf_hook = AlignDevicesHook(execution_device="cpu", offload=True)
  found = _find_offload_related_hf_hook(block)
  assert found is not None and found[0] == ""


def test_probe_restores_cpu_offload_after_a_real_forward():
  pytest.importorskip("accelerate")
  from accelerate import cpu_offload_with_hook

  from cache_dit.caching.block_adapters.auto_probe import probe_transformer

  transformer = _WeightedTransformer()
  cpu_offload_with_hook(transformer, execution_device="cpu")
  hook = transformer._hf_hook
  calls = []
  original = hook.init_hook

  def init_hook(module):
    calls.append(module)
    return original(module)

  hook.init_hook = init_hook
  result = probe_transformer(
    transformer,
    dict(hidden_states=torch.randn(1, 8, 8)),
    [f"transformer_blocks.{index}" for index in range(4)],
    fake=False,
  )
  assert len(result.calls) == 4
  assert calls == [transformer], "CpuOffload was not restored after the probe"


def test_probe_restores_cpu_offload_on_a_submodule():
  pytest.importorskip("accelerate")
  from accelerate import cpu_offload_with_hook

  from cache_dit.caching.block_adapters.auto_probe import probe_transformer

  transformer = _WeightedTransformer()
  block = transformer.transformer_blocks[0]
  cpu_offload_with_hook(block, execution_device="cpu")
  hook = block._hf_hook
  calls = []
  original = hook.init_hook

  def init_hook(module):
    calls.append(module)
    return original(module)

  hook.init_hook = init_hook
  result = probe_transformer(
    transformer,
    dict(hidden_states=torch.randn(1, 8, 8)),
    [f"transformer_blocks.{index}" for index in range(4)],
    fake=False,
  )
  assert len(result.calls) == 4
  assert calls == [block], "a submodule CpuOffload hook was not restored after the probe"


def test_probe_restores_cpu_offload_behind_another_offload_hook():
  pytest.importorskip("accelerate")
  from accelerate import cpu_offload_with_hook

  from cache_dit.caching.block_adapters.auto_probe import probe_transformer

  transformer = _WeightedTransformer()
  # A fake AlignDevicesHook-like offload hook earlier in named_modules() order must not hide the
  # CpuOffload hook parked on the next block.
  transformer.transformer_blocks[0]._hf_hook = type("AlignDevicesHook", (), {
    "offload": True,
    "hooks": [],
  })()
  block = transformer.transformer_blocks[1]
  cpu_offload_with_hook(block, execution_device="cpu")
  hook = block._hf_hook
  calls = []
  original = hook.init_hook

  def init_hook(module):
    calls.append(module)
    return original(module)

  hook.init_hook = init_hook
  result = probe_transformer(
    transformer,
    dict(hidden_states=torch.randn(1, 8, 8)),
    [f"transformer_blocks.{index}" for index in range(4)],
    fake=False,
  )
  assert len(result.calls) == 4
  assert calls == [block], "CpuOffload behind another offload hook was not restored"


class _DispatchBlock(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.proj = torch.nn.Linear(8, 8)
    self.register_buffer("scale", torch.ones(1))

  def forward(self, hidden_states):
    return torch.tanh(self.proj(hidden_states)) * self.scale


class _DispatchTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_DispatchBlock(), _DispatchBlock()])

  def forward(self, hidden_states):
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
    return hidden_states


def test_accelerator_dispatch_model_cpu_device_map_keeps_the_fake_probe(monkeypatch):
  pytest.importorskip("accelerate")
  from accelerate import dispatch_model

  from cache_dit.caching.block_adapters import auto_block_adapters as aba
  from cache_dit.offload.layerwise import _find_offload_related_hf_hook

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  model = dispatch_model(_DispatchTransformer(), device_map={"": "cpu"}, force_hooks=True)
  assert getattr(model, "_hf_hook", None) is not None
  assert _find_offload_related_hf_hook(model) is None
  with pytest.raises(RuntimeError, match="probe-stub"):
    AutoBlockAdapter(transformer=model, probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))
  assert seen["fake"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_accelerator_dispatch_model_mixed_cpu_cuda_forces_the_real_probe(monkeypatch):
  pytest.importorskip("accelerate")
  from accelerate import dispatch_model

  from cache_dit.caching.block_adapters import auto_block_adapters as aba
  from cache_dit.offload.layerwise import _find_offload_related_hf_hook

  seen = {}

  def _record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    raise RuntimeError("probe-stub")

  monkeypatch.setattr(aba, "probe_transformer", _record)

  model = dispatch_model(
    _DispatchTransformer(),
    device_map={
      "transformer_blocks.0": "cuda:0",
      "transformer_blocks.1": "cpu",
    },
  )
  assert _find_offload_related_hf_hook(model) is not None
  with pytest.raises(RuntimeError, match="probe-stub"):
    AutoBlockAdapter(transformer=model, probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))
  assert seen["fake"] is False


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="needs two CUDA devices")
def test_accelerator_dispatch_model_multi_gpu_placement_keeps_the_fake_probe(monkeypatch):
  pytest.importorskip("accelerate")
  from accelerate import dispatch_model

  from cache_dit.caching.block_adapters import auto_block_adapters as aba
  from cache_dit.offload.layerwise import _find_offload_related_hf_hook

  model = dispatch_model(
    _DispatchTransformer(),
    device_map={
      "transformer_blocks.0": "cuda:0",
      "transformer_blocks.1": "cuda:1",
    },
  )
  assert _find_offload_related_hf_hook(model) is None
  seen = {}
  original = aba.probe_transformer

  def record(transformer, inputs, block_fqns, fake=True):
    seen["fake"] = fake
    return original(transformer, inputs, block_fqns, fake=fake)

  monkeypatch.setattr(aba, "probe_transformer", record)
  adapter = AutoBlockAdapter(transformer=model,
                             probe_inputs=dict(hidden_states=torch.randn(1, 8, 8)))
  assert seen["fake"] is True
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern is not None


def test_two_threads_share_a_single_probe():
  """A second thread must wait for the probe instead of racing it.

  Returning early would make the second caller report a bogus "probe did not install the cache"
  error, and probing twice would install two cache contexts. Both threads ask for zero steps -- the
  first triggers the probe, the second waits for it -- because a zero-step call still enters the
  cache wrapper, which resets the shared cache context (`CachedAdapter.cachify`), making concurrent
  steps timing-dependent. Once both calls have returned, a sequential call checks the cache.
  """
  import cache_dit

  entered = threading.Event()
  release = threading.Event()
  calls = []
  per_step = []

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
        # Hold the capture run open so the second thread is guaranteed to hit the probe. The
        # capture finishes via the transformer pre-hook, so this call has to reach the transformer.
        self.block_first = False
        entered.set()
        release.wait(timeout=30)
        self.transformer(hidden_states=torch.randn(1, 8, 16))
        return
      for _ in range(steps):
        before = len(calls)
        self.transformer(hidden_states=torch.randn(1, 8, 16))
        per_step.append(len(calls) - before)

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

  first = threading.Thread(target=run, args=(0, ), daemon=True)
  first.start()
  assert entered.wait(timeout=30), "the probe never started"
  second = threading.Thread(target=run, args=(0, ), daemon=True)
  second.start()
  time.sleep(0.5)
  waited = second.is_alive()
  release.set()
  first.join(timeout=60)
  second.join(timeout=60)

  assert waited, f"the second thread did not wait for the probe: {errors!r}"
  assert not first.is_alive() and not second.is_alive(), "a thread did not finish"
  assert not errors, f"a thread failed: {errors!r}"
  # No real step ran yet; the only block calls come from the fake probe over four blocks.
  assert len(calls) == _PROBE_CALLS, (
    f"expected one probe of {_PROBE_CALLS} blocks, got {len(calls)}")
  # A sequential call computes all four blocks on step 0, then only the Fn and Bn heads on step 1.
  pipe(steps=2)
  assert per_step == [4, 2], f"unexpected per-step trace: {per_step}"
  assert len(calls) == _PROBE_CALLS + sum(per_step), (
    f"expected one probe ({_PROBE_CALLS}) plus {sum(per_step)} step calls, "
    f"got {len(calls)} block calls")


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
    with pytest.raises(ValueError, match="loop body transforms 'hidden_states' between blocks"):
      _infer_hidden_output_index(mk(rows), "blocks")

  # A single-block stack keeps shape-based ordering because it has no next block to carry identity.
  single_block_classes = (
    0,
    1,
    (2, 3),
    {
      1: (1, 16, 8),
      2: (1, 16, 8),
      3: (1, 5, 8)
    },
  )
  assert _infer_hidden_output_index(mk((single_block_classes, )), "blocks") == 0
  single_block_swapped = (
    0,
    1,
    (2, 3),
    {
      1: (1, 16, 8),
      2: (1, 5, 8),
      3: (1, 16, 8)
    },
  )
  assert _infer_hidden_output_index(mk((single_block_swapped, )), "blocks") == 1

  with pytest.raises(ValueError, match="loop body transforms 'hidden_states' between blocks"):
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


class _LoopBodyBlock(torch.nn.Module):
  """A Pattern_0 block that also takes a scalar and an object, so the loop-body cases can pass
  one."""

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, encoder_hidden_states, temb=None, scale=1.0, kv_cache=None):
    return hidden_states * 0.9 + self.lin(hidden_states) * 0.1 * scale, encoder_hidden_states * 0.9


class _SecondStreamBlock(torch.nn.Module):
  """A block whose second output is a second evolving stream, not an encoder (the LTX-2 shape)."""

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, audio_hidden_states, temb=None):
    return hidden_states * 0.9 + self.lin(hidden_states) * 0.1, audio_hidden_states * 0.9


class _SecondStreamTransformer(torch.nn.Module):
  """A loop carrying two evolving streams, neither of which is named `encoder_hidden_states`."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_SecondStreamBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    audio_hidden_states = encoder_hidden_states
    for block in self.transformer_blocks:
      hidden_states, audio_hidden_states = block(hidden_states, audio_hidden_states)
    return hidden_states


class _KeywordStreamTransformer(torch.nn.Module):
  """A loop that evolves two streams and passes both by keyword (unpatched LTX-2)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_ConstantEncoderBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    audio_hidden_states = encoder_hidden_states.clone()
    for block in self.transformer_blocks:
      hidden_states, audio_hidden_states = block(hidden_states=hidden_states,
                                                 audio_hidden_states=audio_hidden_states,
                                                 encoder_hidden_states=encoder_hidden_states)
    return hidden_states


class _TempInLoopTransformer(torch.nn.Module):
  """A loop that binds a name it then passes to the block (the Ernie-Image shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      scale = 2.0
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   scale=scale)
    return hidden_states


class _StateAccumulatingTransformer(torch.nn.Module):
  """A loop that accumulates state between blocks (the skip-stack shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    skips = []
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb=temb)
      skips.append(hidden_states)
    return hidden_states


class _CleanLoopTransformer(torch.nn.Module):
  """A loop that only calls the block and unpacks its outputs."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb=temb)
    return hidden_states


class _PerLayerObjectTransformer(torch.nn.Module):
  """A loop that hands each block a different KV-cache object (the Qwen-Image-2.1 shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for index, block in enumerate(self.transformer_blocks):
      layer_cache = {"layer": index}
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=layer_cache)
    return hidden_states


class _PerLayerTensorTransformer(torch.nn.Module):
  """A loop that hands each block a different tensor (the per-layer KV cache shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])
    self.tables = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(1, 8)) for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    for index, block in enumerate(self.transformer_blocks):
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=self.tables[index])
    return hidden_states


class _PerLayerScalarTransformer(torch.nn.Module):
  """A loop that hands each block a different flag (the Wan-Animate-2 / LTX-2 shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for index, block in enumerate(self.transformer_blocks):
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   scale=float(index))
    return hidden_states


class _BetweenBlocksTransformer(torch.nn.Module):
  """A loop that rewrites the hidden stream between two blocks (the controlnet residual shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for index, block in enumerate(self.transformer_blocks):
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb=temb)
      hidden_states = hidden_states + float(index) * 0.0
    return hidden_states


class _SecondModuleTransformer(torch.nn.Module):
  """A loop that calls a module besides the block (the temporal-block shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])
    self.mixer = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb=temb)
      # Called for its side effect only, so the hidden stream stays intact and the stream check
      # does not fire first.
      self.mixer(hidden_states)
    return hidden_states


class _CheckpointBranchTransformer(torch.nn.Module):
  """A loop whose gradient-checkpointing branch wraps the block call."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])
    self.gradient_checkpointing = False

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      if torch.is_grad_enabled() and self.gradient_checkpointing:
        hidden_states, encoder_hidden_states = self._gradient_checkpointing_func(
          block, hidden_states, encoder_hidden_states, temb)
      else:
        hidden_states, encoder_hidden_states = block(hidden_states,
                                                     encoder_hidden_states,
                                                     temb=temb)
    return hidden_states

  def _gradient_checkpointing_func(self, block, hidden_states, encoder_hidden_states, temb):
    return block(hidden_states, encoder_hidden_states, temb=temb)


class _ConditionalWriteTransformer(torch.nn.Module):
  """A loop whose per-layer write is guarded by a branch the default path never takes."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False, kv_cache=None):
    temb = torch.zeros(1, 8)
    for index, block in enumerate(self.transformer_blocks):
      if kv_cache is not None:
        temb = kv_cache[index]
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb=temb)
    return hidden_states


def _loop_body_inputs():
  return dict(hidden_states=torch.randn(1, 4, 8), encoder_hidden_states=torch.randn(1, 4, 8))


class _ConstantEncoderBlock(torch.nn.Module):
  """A two-output block that never returns the constant encoder stream it receives (LTX-2)."""

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, audio_hidden_states, encoder_hidden_states, temb=None):
    return hidden_states * 0.9 + self.lin(hidden_states) * 0.1, audio_hidden_states * 0.9


class _ConstantEncoderTransformer(torch.nn.Module):
  """A loop evolving two streams while handing every block the same encoder (patched LTX-2).

  `encoder_hidden_states` is read-only here, so the collapsed loop loses nothing by not threading
  it: block i and block i+1 receive the very same object. The audio stream sits on the block's
  second positional parameter, which is the slot the wrapper threads as its encoder stream --
  the call form `LTX2PatchFunctor` rewrites upstream LTX-2 into.
  """

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_ConstantEncoderBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    audio_hidden_states = encoder_hidden_states.clone()
    for block in self.transformer_blocks:
      hidden_states, audio_hidden_states = block(hidden_states, audio_hidden_states,
                                                 encoder_hidden_states)
    return hidden_states


class _SingleOutputBlock(torch.nn.Module):
  """A block returning the hidden states alone (the Bria-Fibo2 shape)."""

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, encoder_hidden_states=None, temb=None):
    return hidden_states * 0.9 + self.lin(hidden_states) * 0.1


class _PerLayerEncoderSliceTransformer(torch.nn.Module):
  """A loop that re-slices the encoder stream per layer, with `None` in between (Bria-Fibo2).

  Only the injection layers read a bundle, so most blocks receive `None` -- both the slice and the
  `None` are per-layer values the collapsed loop would freeze at layer 0's.
  """

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_SingleOutputBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    bundle_index = {1: 1, 3: 2}
    for layer_id, block in enumerate(self.transformer_blocks):
      text = encoder_hidden_states[:, bundle_index[layer_id]] if layer_id in bundle_index else None
      hidden_states = block(hidden_states, encoder_hidden_states=text)
    return hidden_states


class _MutatedDictTransformer(torch.nn.Module):
  """A loop that rewrites one entry of a dict it built outside the loop (FLUX.2).

  The write sits behind a flag so the source check leaves it alone, and the replacement object is
  freshly allocated while the previous one is dropped, which is what makes holding every observed
  leaf necessary: a freed object can hand its id to the next one.
  """

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False, use_kv_cache=False):
    temb = torch.zeros(1, 8)
    kv_attn_kwargs = {"kv_cache": None, "kv_cache_mode": "cached"}
    for block in self.transformer_blocks:
      if use_kv_cache:
        kv_attn_kwargs["kv_cache"] = object()
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=kv_attn_kwargs)
    return hidden_states


class _RebuiltTupleTransformer(torch.nn.Module):
  """A loop that rebuilds an equal tuple per layer out of tensors built outside it (Joy-Image)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    vis_freqs = torch.zeros(1, 4, 8)
    txt_freqs = torch.zeros(1, 4, 8)
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=(vis_freqs, txt_freqs))
    return hidden_states


class _KindSwitchBlock(torch.nn.Module):
  """A block whose optional argument is a tensor on some layers and `None` on others."""

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, encoder_hidden_states, temb=None, perturbation_mask=None):
    return hidden_states * 0.9 + self.lin(hidden_states) * 0.1, encoder_hidden_states * 0.9


class _KindSwitchTransformer(torch.nn.Module):
  """A loop that hands half the blocks a tensor and the other half `None` (LTX-2 STG)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_KindSwitchBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    mask = torch.zeros(1, 4, 8)
    for index, block in enumerate(self.transformer_blocks):
      perturbation_mask = mask if index % 2 == 0 else None
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   perturbation_mask=perturbation_mask)
    return hidden_states


class _SelfReferencingTransformer(torch.nn.Module):
  """A loop handing every block the same self-referencing container."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    cyclic = []
    cyclic.append(cyclic)
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=cyclic)
    return hidden_states


class _PositionalPerLayerTransformer(torch.nn.Module):
  """A loop passing a per-layer scalar and a per-layer object positionally."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for index, block in enumerate(self.transformer_blocks):
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb,
                                                   float(index), {"layer": index})
    return hidden_states


class _PartiallyBoundStreamTransformer(torch.nn.Module):
  """A loop that hands the stream to half the blocks and leaves it to the default on the others."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_SingleOutputBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    for index, block in enumerate(self.transformer_blocks):
      if index % 2 == 0:
        hidden_states = block(hidden_states, encoder_hidden_states=encoder_hidden_states)
      else:
        hidden_states = block(hidden_states)
    return hidden_states


class _DeepRewrittenTransformer(torch.nn.Module):
  """A loop that rewrites one entry of a deeply nested container it built outside the loop."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    nested = {"a": {"b": {"c": {"d": {"e": torch.zeros(1, 8)}}}}}
    for index, block in enumerate(self.transformer_blocks):
      if index:
        nested["a"]["b"]["c"]["d"]["e"] = object()
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=nested)
    return hidden_states


class _DeepRebuiltTransformer(torch.nn.Module):
  """A loop that rebuilds a deeply nested container per layer out of the same leaves."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    shared = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      nested = {"a": {"b": {"c": {"d": {"e": shared}}}}}
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=nested)
    return hidden_states


class _ReorderedKeysTransformer(torch.nn.Module):
  """A loop that rebuilds a tensor-keyed dict per layer, in a different insertion order each
  time."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    first_key = torch.zeros(1, 2)
    second_key = torch.zeros(1, 2)
    value = torch.zeros(1, 8)
    for index, block in enumerate(self.transformer_blocks):
      if index % 2 == 0:
        kv_cache = {first_key: value, second_key: value}
      else:
        kv_cache = {second_key: value, first_key: value}
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=kv_cache)
    return hidden_states


class _AuxiliaryLoopTransformer(torch.nn.Module):
  """A transformer that also runs a loop over the stack's length to build a per-layer table."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    masks = {}
    for index in range(len(self.transformer_blocks)):
      masks[index] = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb=temb)
    return hidden_states


class _ShiftedSignatureBlock(torch.nn.Module):
  """A block whose hidden states are not its first positional parameter."""

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  def forward(self, temb, hidden_states, encoder_hidden_states):
    return hidden_states * 0.9 + self.lin(hidden_states) * 0.1 + temb * 0.0, \
        encoder_hidden_states * 0.9


class _ShiftedSignatureTransformer(torch.nn.Module):
  """A loop that hands the hidden stream over at the second positional index."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_ShiftedSignatureBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = block(temb, hidden_states, encoder_hidden_states)
    return hidden_states


class _SingleOutputKeywordEncoderBlock(torch.nn.Module):
  """A single-output block whose encoder sits behind a keyword-only call."""

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, temb=None, encoder_hidden_states=None):
    return hidden_states * 0.9 + self.lin(hidden_states) * 0.1


class _SingleOutputKeywordEncoderTransformer(torch.nn.Module):
  """A loop that passes the encoder by keyword to a single-output block (the Pattern_2 shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_SingleOutputKeywordEncoderBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states, encoder_hidden_states=encoder_hidden_states)
    return hidden_states


class _PerIndexFlagTransformer(torch.nn.Module):
  """A loop that derives a per-layer flag from a forward argument (the SD3 shape)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False, skip_layers=None):
    for index_block, block in enumerate(self.transformer_blocks):
      is_skip = True if skip_layers is not None and index_block in skip_layers else False
      if not is_skip:
        hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states)
    return hidden_states


class _SharedSubtreeTransformer(torch.nn.Module):
  """A loop that rebuilds a container per layer with the same sub-container under two keys."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    shared = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      sub = {"e": shared}
      kv_cache = {"a": sub, "b": sub}
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=kv_cache)
    return hidden_states


class _FalsyArgumentTransformer(torch.nn.Module):
  """A loop that reads an optional argument inside a branch, which the probe leaves off."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False, kv_cache=None):
    temb = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      if kv_cache:
        temb = kv_cache[0]
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb=temb)
    return hidden_states


class _InjectionBlock(torch.nn.Module):
  """A block that adds an injection to its output when one is given."""

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  def forward(self, hidden_states, encoder_hidden_states, injection=None):
    out = hidden_states * 0.9 + self.lin(hidden_states) * 0.1
    return (out + injection if injection is not None else out), encoder_hidden_states * 0.9


class _PartialInjectionTransformer(torch.nn.Module):
  """A loop that hands an extra argument to half the blocks only."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_InjectionBlock() for _ in range(4)])

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    text = encoder_hidden_states[:, :4]
    for index, block in enumerate(self.transformer_blocks):
      if index % 2:
        hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, text)
      else:
        hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states)
    return hidden_states


class _MutatedAliasTransformer(torch.nn.Module):
  """A loop that copies a parameter into a local and writes per layer into that local (FLUX.2)."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])

  def forward(self,
              hidden_states,
              encoder_hidden_states,
              return_dict=False,
              joint_attention_kwargs=None,
              kv_cache=None):
    temb = torch.zeros(1, 8)
    kv_attn_kwargs = joint_attention_kwargs
    for index_block, block in enumerate(self.transformer_blocks):
      if kv_cache is not None:
        kv_attn_kwargs["kv_cache"] = kv_cache[index_block]
      hidden_states, encoder_hidden_states = block(hidden_states,
                                                   encoder_hidden_states,
                                                   temb=temb,
                                                   kv_cache=kv_attn_kwargs)
    return hidden_states


class _TernaryCheckpointTransformer(torch.nn.Module):
  """A loop whose block call sits in the other arm of a conditional expression."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])
    self.gradient_checkpointing = False

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False, attention_mask=None):
    temb = torch.zeros(1, 8)
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = (self._gradient_checkpointing_func(
        block, hidden_states, encoder_hidden_states,
        temb) if self.gradient_checkpointing else block(
          hidden_states, encoder_hidden_states, temb=temb, kv_cache=attention_mask))
    return hidden_states

  def _gradient_checkpointing_func(self, block, hidden_states, encoder_hidden_states, temb):
    return block(hidden_states, encoder_hidden_states, temb=temb)


def test_a_temporary_bound_inside_the_loop_is_accepted():
  """A name the loop binds is still bound after the collapse, so binding it is not a problem.

  The wrapper replaces the block list with a single element, so the loop body runs exactly once --
  not zero times. A temporary the body binds is therefore defined; what it loses is its per-layer
  value, which the probe's own argument check sees. Cosmos binds `controlnet_residual` per layer
  and Qwen-Image-2.1 binds `layer_cache` per layer, both of which are `None` on the default path,
  so rejecting the binding itself would break two models that cache correctly.
  """

  adapter = AutoBlockAdapter(transformer=_TempInLoopTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_a_per_layer_object_argument_is_rejected():
  """A per-layer KV cache is neither a tensor nor a scalar, so only its identity can be compared.

  Every block would otherwise read and write layer 0's cache, which is what
  `QwenImage21PatchFunctor` exists to prevent.
  """

  with pytest.raises(ValueError, match="is a different object in each of the 4 block calls"):
    AutoBlockAdapter(transformer=_PerLayerObjectTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_second_evolving_stream_is_rejected():
  """A second evolving stream outside the wrapper's two slots is frozen at layer 0's value.

  `CachedBlocks_Pattern_3_4_5.call_blocks` hands the block the same `*args` every layer and drops
  the second output, so a block that evolves a stream the wrapper does not thread would be cached
  into a silently wrong result. LTX-2 is this shape, which is what `LTX2PatchFunctor` exists for:
  it calls the blocks positionally so the audio stream lands on the wrapper's encoder slot.
  """

  with pytest.raises(ValueError, match="evolves from block to block but the wrapper only threads"):
    AutoBlockAdapter(transformer=_SecondStreamTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_keyword_stream_outside_the_positional_slot_is_rejected():
  """A keyword call can not satisfy the wrapper's positional contract.

  Upstream LTX-2 passes every block argument by keyword, so the wrapper's positional re-call would
  hand the audio stream to `encoder_hidden_states` and hand it a second time by keyword.
  """

  with pytest.raises(ValueError,
                     match="is passed by keyword while the wrapper calls the block "
                     "positionally"):
    AutoBlockAdapter(transformer=_KeywordStreamTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_per_layer_tensor_argument_is_rejected():
  """A tensor argument that differs per layer would reach every block as layer 0's value."""

  with pytest.raises(ValueError, match="is a different tensor in each of the 4 block calls"):
    AutoBlockAdapter(transformer=_PerLayerTensorTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_per_layer_scalar_argument_is_rejected():
  """A flag that differs per layer is invisible to the tensor check, so its value is compared."""

  with pytest.raises(ValueError, match="has a different value in each of the 4 block calls"):
    AutoBlockAdapter(transformer=_PerLayerScalarTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_stream_rebuilt_between_blocks_is_rejected():
  """A per-layer rewrite of the hidden stream between two blocks happens once after the collapse."""

  with pytest.raises(ValueError, match=r"'hidden_states' is rebuilt between block 0 and block 1"):
    AutoBlockAdapter(transformer=_BetweenBlocksTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_state_accumulated_between_blocks_is_rejected():
  """`skips.append(...)` runs once instead of once per block, and leaves no runtime trace."""

  with pytest.raises(ValueError, match=r"mutates a container per layer through `\.append\(\)`"):
    AutoBlockAdapter(transformer=_StateAccumulatingTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_second_module_call_inside_the_loop_is_rejected():
  """A module the loop calls besides the block never runs for the skipped layers."""

  with pytest.raises(ValueError, match="calls a second module inside the loop"):
    AutoBlockAdapter(transformer=_SecondModuleTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_gradient_checkpointing_branch_is_accepted():
  """The checkpointing helper is not a second module, and its branch is not unconditional."""

  adapter = AutoBlockAdapter(transformer=_CheckpointBranchTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_a_conditional_per_layer_write_is_accepted():
  """A per-layer effect guarded by a branch the probe never takes must not reject the stack.

  FLUX.2 writes `kv_attn_kwargs['kv_cache']` only when a KV cache is passed, and Wan-Animate-2 skips
  a layer only on the unconditional CFG branch.
  """

  adapter = AutoBlockAdapter(transformer=_ConditionalWriteTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_a_loop_that_only_calls_the_block_is_accepted():
  """The loop-body check must not reject a stack whose body is just the call and its unpack."""

  adapter = AutoBlockAdapter(transformer=_CleanLoopTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_an_unreadable_forward_falls_back_to_the_probe_checks():
  """A dynamically built forward has no source to read, so only the probe checks apply."""

  namespace = {}
  exec(
    "import torch\n"
    "class Generated(torch.nn.Module):\n"
    "  def __init__(self):\n"
    "    super().__init__()\n"
    "    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])\n"
    "  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):\n"
    "    temb = torch.zeros(1, 8)\n"
    "    for block in self.transformer_blocks:\n"
    "      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states,\n"
    "                                                   temb=temb)\n"
    "    return hidden_states\n",
    {
      "torch": torch,
      "_LoopBodyBlock": _LoopBodyBlock
    },
    namespace,
  )
  adapter = AutoBlockAdapter(transformer=namespace["Generated"](),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_a_constant_encoder_on_a_two_output_stack_is_accepted():
  """A stream the block never returns reaches the next block unchanged, so nothing is lost.

  LTX-2 evolves `hidden_states` and `audio_hidden_states` and keeps handing every block the same
  `encoder_hidden_states`. Judging the stream by the number of outputs read that as a broken chain.
  """

  adapter = AutoBlockAdapter(transformer=_ConstantEncoderTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_a_per_layer_encoder_slice_is_rejected():
  """A stream re-sliced per layer reaches every block as layer 0's slice after the collapse.

  Bria-Fibo2 reads `encoder_hidden_states[:, bundle_index[layer_id]]`, or `None` on the layers that
  inject nothing, so the value changes even though the block returns the hidden states alone.
  """

  with pytest.raises(ValueError,
                     match=r"'encoder_hidden_states' is rebuilt between block 0 and block 1"):
    AutoBlockAdapter(transformer=_PerLayerEncoderSliceTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_dict_rewritten_inside_the_loop_is_rejected():
  """The same dict object with a different entry per layer is per-layer state all the same.

  FLUX.2 builds `kv_attn_kwargs` outside the loop and writes `kv_cache` into it per layer, behind a
  flag. Comparing the container's identity alone sees one object in every call and lets it through.
  """

  inputs = dict(_loop_body_inputs(), use_kv_cache=True)
  with pytest.raises(ValueError, match="is a different object in each of the 4 block calls"):
    AutoBlockAdapter(transformer=_MutatedDictTransformer(),
                     probe_inputs=inputs,
                     probe_now=True,
                     cache_mode="v1")


def test_a_tuple_rebuilt_from_the_same_tensors_is_accepted():
  """A container rebuilt per layer out of the same elements carries no per-layer state.

  Joy-Image passes `image_rotary_emb=(vis_freqs, txt_freqs)` with both tensors computed once before
  the loop, and its adapter needs no PatchFunctor.
  """

  adapter = AutoBlockAdapter(transformer=_RebuiltTupleTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_an_argument_alternating_between_a_tensor_and_none_is_rejected():
  """A tensor on some layers and `None` on others is per-layer state, even though each bucket alone
  looks constant.

  LTX-2 passes `perturbation_mask` only to the STG layers.
  """

  with pytest.raises(ValueError, match="changes kind across the 4 block calls"):
    AutoBlockAdapter(transformer=_KindSwitchTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_self_referencing_container_does_not_break_the_probe():
  """Walking a container's contents must terminate, so the fingerprint depth is bounded."""

  adapter = AutoBlockAdapter(transformer=_SelfReferencingTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_per_layer_positional_arguments_are_rejected():
  """A stack called positionally hides a per-layer scalar and object behind the block signature."""

  with pytest.raises(ValueError, match="has a different value in each of the 4 block calls"):
    AutoBlockAdapter(transformer=_PositionalPerLayerTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_stream_some_layers_leave_unbound_is_rejected():
  """An argument the wrapper keeps passing would reach the layers that never asked for it."""

  with pytest.raises(ValueError,
                     match=r"'encoder_hidden_states' is rebuilt between block 0 and "
                     "block 1"):
    AutoBlockAdapter(transformer=_PartiallyBoundStreamTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_deeply_nested_rewrite_is_rejected():
  """A rewrite nested deeper than any fixed depth is still per-layer state."""

  with pytest.raises(ValueError, match="is a different object in each of the 4 block calls"):
    AutoBlockAdapter(transformer=_DeepRewrittenTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_deeply_nested_rebuild_of_the_same_leaves_is_accepted():
  """A container rebuilt per layer out of the same leaves carries no per-layer state."""

  adapter = AutoBlockAdapter(transformer=_DeepRebuiltTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_a_dict_rebuilt_in_another_key_order_is_accepted():
  """Insertion order does not make two equal dicts different."""

  adapter = AutoBlockAdapter(transformer=_ReorderedKeysTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_a_loop_that_only_reads_the_stack_length_is_not_the_block_loop():
  """A per-layer table built from `len(blocks)` belongs to no block loop, so it is not judged."""

  adapter = AutoBlockAdapter(transformer=_AuxiliaryLoopTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_a_stream_handed_over_at_another_positional_index_is_rejected():
  """The wrapper binds its hidden slot to the block's first positional parameter.

  A block whose hidden states sit at the second index would receive the threaded hidden output in
  its first parameter, so the collapsed loop hands every layer a different value than the original.
  """

  with pytest.raises(ValueError, match="is not the block's first positional parameter"):
    AutoBlockAdapter(transformer=_ShiftedSignatureTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_forward_that_turns_on_an_unprobed_argument_is_refused():
  """The probe runs once, so a branch it never took would otherwise freeze a per-layer value.

  `kv_cache` is read inside `if kv_cache is not None`, which the probe's inputs leave off; passing
  it later would hand every block the first block's entry.
  """

  transformer = _ConditionalWriteTransformer()
  AutoBlockAdapter(transformer=transformer,
                   probe_inputs=_loop_body_inputs(),
                   probe_now=True,
                   cache_mode="v1")

  with pytest.raises(RuntimeError, match="without 'kv_cache'"):
    transformer(hidden_states=torch.randn(1, 4, 8),
                encoder_hidden_states=torch.randn(1, 4, 8),
                kv_cache=[torch.zeros(1, 8) for _ in range(4)])


def test_a_per_index_flag_derived_from_a_forward_argument_is_refused():
  """A flag the loop derives from the layer index is per-layer state, branch or no branch.

  SD3 computes `is_skip = index_block in skip_layers` unconditionally and calls the block only when
  it is false, so the probe's default call exercises every layer while an SLG run would skip some.
  """

  transformer = _PerIndexFlagTransformer()
  AutoBlockAdapter(transformer=transformer,
                   probe_inputs=_loop_body_inputs(),
                   probe_now=True,
                   cache_mode="v1")

  with pytest.raises(RuntimeError, match="without 'skip_layers'"):
    transformer(hidden_states=torch.randn(1, 4, 8),
                encoder_hidden_states=torch.randn(1, 4, 8),
                skip_layers=[0])


def test_an_empty_argument_does_not_turn_a_branch_on():
  """An empty container leaves the branch off, exactly as not passing it would.

  Pipelines hand `joint_attention_kwargs={}` to every forward, which must not read as switching a
  per-layer path on.
  """

  transformer = _FalsyArgumentTransformer()
  AutoBlockAdapter(transformer=transformer,
                   probe_inputs=_loop_body_inputs(),
                   probe_now=True,
                   cache_mode="v1")

  transformer(hidden_states=torch.randn(1, 4, 8),
              encoder_hidden_states=torch.randn(1, 4, 8),
              kv_cache=[])


def test_a_keyword_encoder_on_a_single_output_stack_is_a_pattern_3():
  """A single-output block feeds nothing back, so the wrapper only has to thread the hidden states.

  `StableAudioDiTBlock` takes `attention_mask` second and passes its encoder by keyword: binding an
  encoder slot would hand the encoder to `attention_mask`, so the stack is inferred as `Pattern_3`.
  """

  adapter = AutoBlockAdapter(transformer=_SingleOutputKeywordEncoderTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.forward_pattern == [ForwardPattern.Pattern_3]


def test_a_container_sharing_one_sub_container_under_two_keys_is_accepted():
  """Two keys holding the same sub-container is structure, not a cycle."""

  adapter = AutoBlockAdapter(transformer=_SharedSubtreeTransformer(),
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.blocks_name == ["transformer_blocks"]


def test_an_argument_handed_to_half_the_blocks_is_rejected():
  """The wrapper passes what the one collapsed iteration built, so blocks that never asked for the
  argument would receive it."""

  with pytest.raises(ValueError, match="is not passed to every block call"):
    AutoBlockAdapter(transformer=_PartialInjectionTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")


def test_a_parameter_copied_into_a_local_the_loop_writes_is_not_watched():
  """FLUX.2 copies `joint_attention_kwargs` into a local it writes per layer.

  The local is mutated inside the loop, so aliasing it back onto the parameter would refuse a LoRA
  run that only changes a scale; the per-layer switch is `kv_cache`, which stays watched.
  """

  transformer = _MutatedAliasTransformer()
  AutoBlockAdapter(transformer=transformer,
                   probe_inputs=_loop_body_inputs(),
                   probe_now=True,
                   cache_mode="v1")

  transformer(hidden_states=torch.randn(1, 4, 8),
              encoder_hidden_states=torch.randn(1, 4, 8),
              joint_attention_kwargs={"scale": 0.8})
  with pytest.raises(RuntimeError, match="without 'kv_cache'"):
    transformer(hidden_states=torch.randn(1, 4, 8),
                encoder_hidden_states=torch.randn(1, 4, 8),
                kv_cache=[torch.zeros(1, 8) for _ in range(4)])


def test_a_block_call_inside_a_conditional_expression_keeps_its_plain_arguments_unwatched():
  """`checkpoint(...) if ckpt else block(...)` must not put the block's plain arguments under the
  guard: a conditional around the call says nothing about the arguments inside it."""

  transformer = _TernaryCheckpointTransformer()
  AutoBlockAdapter(transformer=transformer,
                   probe_inputs=_loop_body_inputs(),
                   probe_now=True,
                   cache_mode="v1")

  transformer(hidden_states=torch.randn(1, 4, 8),
              encoder_hidden_states=torch.randn(1, 4, 8),
              attention_mask={"a": 1})


def test_a_patched_transformer_gets_no_probe_guard():
  """A PatchFunctor already moved the per-layer work into the block, so the loop the guard would
  watch no longer runs as written; refusing a forward on its behalf would undo the functor."""

  transformer = _ConditionalWriteTransformer()
  transformer._is_patched = True
  AutoBlockAdapter(transformer=transformer,
                   probe_inputs=_loop_body_inputs(),
                   probe_now=True,
                   cache_mode="v1")

  assert not hasattr(transformer, "_cache_dit_probe_guards")
  transformer(hidden_states=torch.randn(1, 4, 8),
              encoder_hidden_states=torch.randn(1, 4, 8),
              kv_cache=[torch.zeros(1, 8) for _ in range(4)])


def test_a_released_guard_is_installed_again():
  """Releasing the cache takes the guard with it; wiring the cache again has to bring it back."""

  transformer = _ConditionalWriteTransformer()
  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True,
                             cache_mode="v1")
  assert hasattr(transformer, "_cache_dit_probe_guards")

  for handle in transformer._cache_dit_probe_guards:
    handle.remove()
  del transformer._cache_dit_probe_guards
  adapter.reinstall_probe_guards()

  with pytest.raises(RuntimeError, match="without 'kv_cache'"):
    transformer(hidden_states=torch.randn(1, 4, 8),
                encoder_hidden_states=torch.randn(1, 4, 8),
                kv_cache=[torch.zeros(1, 8) for _ in range(4)])


class _SideEffectLoopTransformer(torch.nn.Module):
  """A transformer whose block loop accumulates state and records every iteration."""

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LoopBodyBlock() for _ in range(4)])
    self.loop_body_runs = []

  def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
    temb = torch.zeros(1, 8)
    skips = []
    for index, block in enumerate(self.transformer_blocks):
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, temb=temb)
      skips.append(hidden_states)
      self.loop_body_runs.append(index)
    return hidden_states


def test_eager_auto_probe_defaults_to_v2_for_loop_control_flow():
  """An eager auto probe needs no mode flag: auto cache defaults to the v2 loop-preserving path."""

  import cache_dit

  transformer = _SideEffectLoopTransformer()
  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True)
  assert adapter.cache_mode == "v2"
  assert not hasattr(transformer, "_cache_dit_probe_guards")

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  transformer.loop_body_runs.clear()
  inputs = _loop_body_inputs()
  for _ in range(3):
    transformer(**inputs)

  assert transformer.loop_body_runs == [0, 1, 2, 3] * 3
  assert getattr(transformer, "_cache_dit_v2_installer", None) is not None
  stats = cache_dit.summary(adapter, details=True, logging=False)
  assert any(getattr(entry, "accumulated_cached_steps", 0) > 0 for entry in stats)
  cache_dit.disable_cache(adapter)


def test_v2_auto_keeps_loop_body_operations_and_caches():
  """V2 wraps each block in place, so loop-body state and side effects still run per block."""

  import cache_dit

  transformer = _SideEffectLoopTransformer()
  config = cache_dit.DBCacheConfig(mode="v2",
                                   Fn_compute_blocks=1,
                                   Bn_compute_blocks=1,
                                   residual_diff_threshold=1e9,
                                   max_warmup_steps=1)
  with pytest.raises(ValueError, match=r"mutates a container per layer through `\.append\(\)`"):
    AutoBlockAdapter(transformer=transformer,
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v1")

  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  assert adapter.blocks_name == ["transformer_blocks"]
  assert not hasattr(transformer, "_cache_dit_probe_guards")

  cache_dit.enable_cache(adapter, cache_config=config)
  transformer.loop_body_runs.clear()
  inputs = _loop_body_inputs()
  for _ in range(3):
    transformer(**inputs)

  assert transformer.loop_body_runs == [0, 1, 2, 3] * 3
  stats = cache_dit.summary(adapter, details=True, logging=False)
  assert any(getattr(entry, "accumulated_cached_steps", 0) > 0 for entry in stats), (
    "v2 auto never cached, so the loop-body test did not exercise cache dispatch")
  cache_dit.disable_cache(adapter)


def test_v2_deferred_auto_probe_receives_the_mode_from_enable_cache():
  """The deferred probe and installation both use the v2 mode resolved by `enable_cache`."""

  import cache_dit

  class Pipe:

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self, hidden_states, encoder_hidden_states, steps=3):
      out = None
      for _ in range(steps):
        out = self.transformer(hidden_states=hidden_states,
                               encoder_hidden_states=encoder_hidden_states)
      return out

  transformer = _SideEffectLoopTransformer()
  pipe = Pipe(transformer)
  adapter = AutoBlockAdapter(pipe=pipe)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(mode="v2",
                                                              Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  inputs = _loop_body_inputs()
  pipe(**inputs, steps=1)
  transformer.loop_body_runs.clear()
  pipe(**inputs, steps=3)

  assert adapter.cache_mode == "v2"
  assert adapter.blocks_name == [["transformer_blocks"]]
  assert transformer.loop_body_runs == [0, 1, 2, 3] * 3
  stats = cache_dit.summary(adapter, details=True, logging=False)
  assert any(getattr(entry, "accumulated_cached_steps", 0) > 0 for entry in stats)
  cache_dit.disable_cache(adapter)


def test_v2_auto_still_rejects_a_hidden_stream_rewritten_between_blocks():
  """V2 dispatches per block, but the per-block I/O contract still has to be inferable."""

  with pytest.raises(ValueError, match=r"loop body transforms 'hidden_states' between blocks"):
    AutoBlockAdapter(transformer=_BetweenBlocksTransformer(),
                     probe_inputs=_loop_body_inputs(),
                     probe_now=True,
                     cache_mode="v2")


def test_auto_adapter_rejects_a_cache_mode_conflict():
  import cache_dit

  pipe, _ = _deferred_pipe()
  adapter = AutoBlockAdapter(pipe=pipe, cache_mode="v1")
  with pytest.raises(ValueError, match="probed for cache mode 'v1'.*requested 'v2'"):
    cache_dit.enable_cache(adapter,
                           cache_config=cache_dit.DBCacheConfig(mode="v2",
                                                                Fn_compute_blocks=1,
                                                                Bn_compute_blocks=1,
                                                                residual_diff_threshold=1e9,
                                                                max_warmup_steps=1))


def test_eager_auto_adapter_rejects_a_cache_mode_conflict():
  import cache_dit

  transformer = _SideEffectLoopTransformer()
  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=_loop_body_inputs(),
                             probe_now=True,
                             cache_mode="v2")
  with pytest.raises(ValueError, match="probed for cache mode 'v2'.*requested 'v1'"):
    cache_dit.enable_cache(adapter,
                           cache_config=cache_dit.DBCacheConfig(mode="v1",
                                                                Fn_compute_blocks=1,
                                                                Bn_compute_blocks=1,
                                                                residual_diff_threshold=1e9,
                                                                max_warmup_steps=1))


@pytest.mark.parametrize("with_parallelism", [False, True], ids=["no-parallelism", "parallelism"])
def test_deferred_auto_default_v2_does_not_apply_a_legacy_patch_functor(
    monkeypatch, with_parallelism):
  """Auto defaults to v2, including when parallelism normalizes before the deferred probe."""

  import cache_dit

  class _Patch:

    def apply(self, transformer):
      transformer._is_patched = True
      return transformer

  class Pipe:

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self, hidden_states, encoder_hidden_states, steps=3):
      out = None
      for _ in range(steps):
        out = self.transformer(hidden_states=hidden_states,
                               encoder_hidden_states=encoder_hidden_states)
      return out

  transformer = _SideEffectLoopTransformer()
  pipe = Pipe(transformer)
  adapter = AutoBlockAdapter(pipe=pipe, patch_functor=_Patch())
  parallelism_config = None
  if with_parallelism:
    from cache_dit.caching import cache_interface
    from cache_dit.distributed import ParallelismConfig

    def _fake_enable_parallelism(transformers, parallelism_config, extra):
      for candidate in transformers:
        candidate._is_parallelized = True
        candidate._parallelism_config = parallelism_config
      return transformers

    monkeypatch.setattr(cache_interface, "_enable_parallelism", _fake_enable_parallelism)
    parallelism_config = ParallelismConfig(tp_size=2)

  config = cache_dit.DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    residual_diff_threshold=1e9,
    max_warmup_steps=1,
  )
  cache_dit.enable_cache(
    adapter,
    cache_config=config,
    parallelism_config=parallelism_config,
  )
  assert config.mode == "v2"
  assert not getattr(transformer, "_is_patched", False)
  pipe(**_loop_body_inputs(), steps=2)

  assert adapter.cache_mode == "v2"
  assert not getattr(transformer, "_is_patched", False)
  assert getattr(transformer, "_cache_dit_v2_installer", None) is not None
  cache_dit.disable_cache(adapter)


def test_deferred_auto_explicit_v1_applies_legacy_patch_before_probe():
  """An explicit v1 at enable_cache overrides the auto default before any probe call."""

  import cache_dit

  pipe, calls = _deferred_pipe()
  events = []

  class _Patch:

    def apply(self, transformer):
      events.append(("patch", len(calls)))
      transformer._is_patched = True
      return transformer

  adapter = AutoBlockAdapter(pipe=pipe, patch_functor=_Patch())
  assert events == []
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(mode="v1",
                                                              Fn_compute_blocks=1,
                                                              Bn_compute_blocks=1,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  assert adapter.cache_mode == "v1"
  assert events == []

  pipe(steps=2)

  assert events == [("patch", 0)]
  assert pipe.transformer._is_patched
  assert getattr(pipe.transformer, "_cache_dit_v2_installer", None) is None
  stats = cache_dit.summary(adapter, details=True, logging=False)
  assert any(getattr(entry, "accumulated_cached_steps", 0) > 0 for entry in stats)
  cache_dit.disable_cache(adapter)


def test_auto_probe_real_tensors_when_inner_layers_quantized():
  from types import SimpleNamespace
  from cache_dit.caching.block_adapters.auto_block_adapters import _synthesize_probe_inputs
  from cache_dit.utils import has_quantized_modules

  class _TinyModel(torch.nn.Module):

    def __init__(self, dtype=torch.float32, inner_quantized=False):
      super().__init__()
      self.config = SimpleNamespace(in_channels=16, patch_size=1)
      self.norm = torch.nn.LayerNorm(16, dtype=dtype)
      self.lin = torch.nn.Linear(16, 16, dtype=dtype)
      self.lin._is_inner_quantized = inner_quantized

    def forward(self, hidden_states):
      return self.lin(self.norm(hidden_states))

  plain = _TinyModel()
  assert AutoBlockAdapter()._probe_fake_for(plain, {}) is True
  assert has_quantized_modules(plain) is False

  partial_q = _TinyModel(dtype=torch.bfloat16, inner_quantized=True)
  partial_q.norm = torch.nn.LayerNorm(16, dtype=torch.float32)
  assert not getattr(partial_q, "_is_quantized", False)
  assert has_quantized_modules(partial_q) is True
  assert AutoBlockAdapter()._probe_fake_for(partial_q, {}) is False

  dtype_inputs = _synthesize_probe_inputs(partial_q)
  tensor_inputs = [
    v for v in dtype_inputs.values() if isinstance(v, torch.Tensor) and v.is_floating_point()
  ]
  assert tensor_inputs and all(t.dtype == torch.bfloat16 for t in tensor_inputs)
  assert torch.isfinite(partial_q(**dtype_inputs)).all()

  all_fp32 = _TinyModel()
  fp32_inputs = _synthesize_probe_inputs(all_fp32)
  assert next(v for v in fp32_inputs.values() if isinstance(v, torch.Tensor)).dtype == torch.float32


@pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
  reason="native FP8 probe input check requires sm120",
)
def test_synthesized_probe_inputs_feed_real_fp8_linear():
  from types import SimpleNamespace
  from cache_dit.caching.block_adapters.auto_block_adapters import _synthesize_probe_inputs
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  class _Fp32FirstFp8Model(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.config = SimpleNamespace(in_channels=16, patch_size=1)
      self.fp32_param = torch.nn.Parameter(torch.ones(16, dtype=torch.float32, device="cuda"))
      lin = torch.nn.Linear(16, 16, bias=True, dtype=torch.bfloat16, device="cuda")
      self.proj = QW8A8Linear.from_linear(lin, "per_row", quantize_device="cuda")

    def forward(self, hidden_states):
      return self.proj(hidden_states)

  model = _Fp32FirstFp8Model().eval()
  assert model.fp32_param.dtype == torch.float32
  assert AutoBlockAdapter()._probe_fake_for(model, {}) is False
  inputs = _synthesize_probe_inputs(model)
  assert inputs["hidden_states"].dtype == torch.bfloat16
  assert inputs["hidden_states"].device.type == "cuda"
  out = model(**inputs)
  assert torch.isfinite(out).all()


def test_eager_probe_fn_restores_an_explicit_generator():
  """`probe_fn` runs the pipeline front half, which advances an explicit caller generator.

  `fork_rng` only covers the global RNG, so an eager probe left the caller's generator advanced
  and every later same-seed generation differed from a run without auto. `probe_generators`
  restores the state before the real inference, and a `max_cached_steps=0` cache then reproduces
  the stock output bit for bit. The baseline is a plain run driven by an identically seeded
  generator.
  """
  import cache_dit

  class GeneratorPipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()

    def __call__(self, generator, steps: int = 3):
      latent = torch.randn(4, generator=generator)
      outputs = []
      for _ in range(steps):
        outputs.append(self.transformer(hidden_states=torch.randn(1, 8, 16, generator=generator)))
      return latent, outputs

  plain = GeneratorPipe()
  expected = plain(torch.Generator().manual_seed(1234))

  probed = GeneratorPipe()
  gen = torch.Generator().manual_seed(1234)
  saved = gen.get_state()
  adapter = AutoBlockAdapter(
    pipe=probed,
    probe_fn=lambda: probed(generator=gen),
    probe_generators=[gen],
    probe_fake=False,
  )
  assert torch.equal(gen.get_state(), saved), "the probe advanced the caller's explicit generator"

  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=0,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1,
                                                              max_cached_steps=0))
  try:
    actual = probed(torch.Generator().manual_seed(1234))
    assert torch.equal(expected[0], actual[0]), "the probe advanced the caller's generator"
    for expected_out, actual_out in zip(expected[1], actual[1]):
      assert torch.equal(expected_out, actual_out), "mc=0 output differs from the stock run"
  finally:
    cache_dit.disable_cache(adapter)


def test_eager_callable_probe_inputs_restore_an_explicit_generator():
  """A callable `probe_inputs` may sample tensors from a caller generator; restore it too.

  The callable runs outside `fork_rng`'s reach for explicit generators, so the same snapshot
  applies to the callable branch as to `probe_fn`.
  """
  gen = torch.Generator().manual_seed(1234)
  saved = gen.get_state()
  transformer = _DeterministicTransformer(ForwardPattern.Pattern_3, num_blocks=3)
  AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=lambda: dict(hidden_states=torch.randn(1, 8, 16, generator=gen), return_dict=False
                              ),
    probe_generators=[gen],
  )
  assert torch.equal(gen.get_state(), saved), "the probe advanced the caller's explicit generator"


def test_eager_probe_without_probe_generators_keeps_the_legacy_behavior():
  """Without `probe_generators` an eager probe still advances a caller generator.

  The parameter is opt-in: the default must keep the pre-`probe_generators` behavior instead of
  silently restoring generators the caller never handed over.
  """
  gen = torch.Generator().manual_seed(1234)
  saved = gen.get_state()
  transformer = _DeterministicTransformer(ForwardPattern.Pattern_3, num_blocks=2)
  AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=lambda: dict(hidden_states=torch.randn(1, 8, 16, generator=gen), return_dict=False
                              ),
  )
  assert not torch.equal(gen.get_state(), saved), "the default behavior silently changed"


def test_eager_probe_generators_do_not_block_cache_hits():
  """Passing `probe_generators` must not disable the cache: a cached step skips blocks."""
  import cache_dit

  calls = []

  class CountingBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
      calls.append(1)
      return hidden_states * 0.9

  class GeneratorStepPipe:

    def __init__(self):
      self.transformer = _SimpleTransformer()
      self.transformer.transformer_blocks = torch.nn.ModuleList([CountingBlock() for _ in range(4)])
      self.per_step = []

    def __call__(self, generator, steps: int = 3):
      torch.randn(4, generator=generator)
      for _ in range(steps):
        before = len(calls)
        self.transformer(hidden_states=torch.zeros(1, 8, 16))
        self.per_step.append(len(calls) - before)

  gen = torch.Generator().manual_seed(1234)
  pipe = GeneratorStepPipe()
  adapter = AutoBlockAdapter(
    pipe=pipe,
    probe_fn=lambda: pipe(generator=gen),
    probe_generators=[gen],
    probe_fake=False,
  )
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1,
                                                              Bn_compute_blocks=0,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1))
  try:
    pipe(generator=torch.Generator().manual_seed(1234))
  finally:
    cache_dit.disable_cache(adapter)
  # Warmup computes the whole stack; a cached step computes Fn + Bn blocks only.
  assert pipe.per_step == [4, 1, 1], f"unexpected per-step trace: {pipe.per_step}"


def test_probe_inputs_generator_is_only_restored_when_opted_in():
  """A generator passed inside `probe_inputs` follows the same opt-in rule.

  With the default `probe_generators=None` the probe keeps the pre-`probe_generators` behavior:
  a generator a block draws from stays advanced. Only an explicit `probe_generators` restores it,
  and the snapshot then also covers generators found in the probe inputs themselves; a
  `max_cached_steps=0` cache still reproduces the stock output bit for bit.
  """

  class GeneratorDrawingBlock(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, generator=None, **kwargs) -> torch.Tensor:
      if generator is not None:
        torch.randn(2, generator=generator)
      return hidden_states * 0.9

  class GeneratorDrawingTransformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([GeneratorDrawingBlock() for _ in range(2)])

    def forward(self, hidden_states: torch.Tensor, generator=None, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states, generator=generator)
      return hidden_states

  # Default: no `probe_generators`, so the probe leaves a generator the transformer draws from
  # advanced, exactly as before the parameter existed.
  gen = torch.Generator().manual_seed(1234)
  saved = gen.get_state()
  AutoBlockAdapter(
    transformer=GeneratorDrawingTransformer(),
    probe_inputs=dict(hidden_states=torch.randn(1, 8, 16), generator=gen, return_dict=False),
    probe_fake=False,
  )
  assert not torch.equal(gen.get_state(), saved), "the default behavior silently changed"

  # Opted in: the generator handed over through `probe_inputs` is restored...
  gen = torch.Generator().manual_seed(1234)
  inputs = dict(hidden_states=torch.randn(1, 8, 16, generator=gen),
                generator=gen,
                return_dict=False)
  saved = gen.get_state()
  transformer = GeneratorDrawingTransformer()
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=inputs,
    probe_generators=[gen],
    probe_fake=False,
  )
  assert torch.equal(gen.get_state(), saved), "the probe advanced the caller's explicit generator"

  # ...and a `max_cached_steps=0` cache reproduces the stock output bit for bit.
  import cache_dit

  stock = GeneratorDrawingTransformer()
  stock_gen = torch.Generator().manual_seed(1234)
  with torch.no_grad():
    expected = stock(hidden_states=torch.randn(1, 8, 16, generator=stock_gen),
                     generator=stock_gen,
                     return_dict=False)
  cache_dit.enable_cache(adapter,
                         cache_config=cache_dit.DBCacheConfig(mode="v2",
                                                              Fn_compute_blocks=1,
                                                              Bn_compute_blocks=0,
                                                              residual_diff_threshold=1e9,
                                                              max_warmup_steps=1,
                                                              max_cached_steps=0))
  try:
    with torch.no_grad():
      # The output depends on the input tensor only, so the real run samples its input from a
      # fresh identically seeded generator to match the stock run's input.
      actual = transformer(hidden_states=torch.randn(1,
                                                     8,
                                                     16,
                                                     generator=torch.Generator().manual_seed(1234)),
                           generator=gen,
                           return_dict=False)
    assert torch.equal(expected, actual), "mc=0 output differs from the stock run"
  finally:
    cache_dit.disable_cache(adapter)
