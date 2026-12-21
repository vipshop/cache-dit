"""`AutoBlockAdapter` on a pipeline that owns more than one denoising transformer.

Wan 2.2 splits its schedule across `transformer` (high noise) and `transformer_2` (low noise), and
never runs both in the same step. The adapter therefore has to describe every denoiser from one
capture run, and the wiring has to give each of them its own cache context.
"""
import pytest
import torch

import cache_dit
from cache_dit import AutoBlockAdapter, ForwardPattern

NUM_BLOCKS = 4
PROBE_CALLS = NUM_BLOCKS


class _CountingBlock(torch.nn.Module):

  def __init__(self, calls):
    super().__init__()
    self.calls = calls

  def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    self.calls.append(1)
    return hidden_states * 0.9


class _Transformer(torch.nn.Module):

  def __init__(self, calls):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_CountingBlock(calls) for _ in range(NUM_BLOCKS)])

  def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
    return hidden_states


class _StagedPipe:
  """Two denoisers that split the schedule, as Wan 2.2 does across its boundary."""

  def __init__(self, boundary: int = 2):
    self.calls = []
    self.transformer = _Transformer(self.calls)
    self.transformer_2 = _Transformer(self.calls)
    self.boundary = boundary
    self.per_step = []

  def __call__(self, steps: int = 4):
    for step in range(steps):
      before = len(self.calls)
      model = self.transformer if step < self.boundary else self.transformer_2
      model(hidden_states=torch.randn(1, 8, 16))
      self.per_step.append(len(self.calls) - before)


def _enable(pipe, **config_kwargs):
  cache_dit.enable_cache(
    AutoBlockAdapter(pipe=pipe),
    cache_config=cache_dit.DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
      residual_diff_threshold=1e9,
      max_warmup_steps=1,
      **config_kwargs,
    ),
  )


def test_both_denoisers_are_probed_and_wired():
  """Every denoiser gets its own block stack, pattern and cache context."""

  pipe = _StagedPipe()
  adapter = AutoBlockAdapter(pipe=pipe)
  assert adapter._deferred_transformer is pipe.transformer
  assert adapter._deferred_transformers == [pipe.transformer, pipe.transformer_2]

  cache_dit.enable_cache(
    adapter,
    cache_config=cache_dit.DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
      residual_diff_threshold=1e9,
      max_warmup_steps=1,
    ),
  )
  pipe(steps=4)

  assert adapter._deferred_transformer is None
  assert adapter.transformer == [pipe.transformer, pipe.transformer_2]
  assert adapter.blocks == [
    [pipe.transformer.transformer_blocks],
    [pipe.transformer_2.transformer_blocks],
  ]
  assert adapter.blocks_name == [["transformer_blocks"], ["transformer_blocks"]]
  assert adapter.forward_pattern == [[ForwardPattern.Pattern_3], [ForwardPattern.Pattern_3]]

  names = [name for group in adapter.unique_blocks_name for name in group]
  assert len(set(names)) == 2, f"the two denoisers share a context name: {names}"


def test_both_denoisers_cache_their_own_steps():
  """A staged run caches in both halves: the boundary must not leave one denoiser uncached."""

  pipe = _StagedPipe(boundary=2)
  _enable(pipe)
  pipe(steps=4)

  assert pipe.per_step == [NUM_BLOCKS, 2, NUM_BLOCKS, 2], f"unexpected trace: {pipe.per_step}"
  assert len(pipe.calls) == 2 * PROBE_CALLS + sum(pipe.per_step)
  report = cache_dit.summary(pipe, logging=False)[-1].auto_stack_report
  assert len(report["cached"]) == 2
  assert {item["transformer"] for item in report["cached"]} == {"_Transformer"}


def test_disable_through_the_second_denoiser_releases_the_deferred_wrapper():
  """`disable_cache(pipe.transformer_2)` must find the wrapper too, not only the first denoiser."""

  pipe = _StagedPipe()
  _enable(pipe)
  pipe(steps=2)

  cache_dit.disable_cache(pipe.transformer_2)
  assert not hasattr(pipe, "_cache_dit_auto_release")
  assert not hasattr(pipe.transformer_2, "_cache_dit_auto_release")


def test_several_stacks_per_denoiser_keep_the_grouped_layout():
  """A flat list of every stack would be read as one transformer's stacks and trip the assert."""

  class _TwoStackTransformer(torch.nn.Module):

    def __init__(self, calls):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList(
        [_CountingBlock(calls) for _ in range(NUM_BLOCKS)])
      self.single_transformer_blocks = torch.nn.ModuleList(
        [_CountingBlock(calls) for _ in range(NUM_BLOCKS)])

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      for block in self.single_transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  class _Pipe:

    def __init__(self):
      self.calls = []
      self.transformer = _TwoStackTransformer(self.calls)
      self.transformer_2 = _TwoStackTransformer(self.calls)

    def __call__(self, steps: int = 2):
      for step in range(steps):
        model = self.transformer if step == 0 else self.transformer_2
        model(hidden_states=torch.randn(1, 8, 16))

  pipe = _Pipe()
  cache_dit.enable_cache(
    AutoBlockAdapter(pipe=pipe, stacks_policy="all"),
    cache_config=cache_dit.DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
      residual_diff_threshold=1e9,
      max_warmup_steps=1,
    ),
  )
  pipe(steps=2)

  adapter_groups = pipe._cache_dit_auto_adapter.blocks
  assert len(adapter_groups) == 2
  assert all(len(group) == 2 for group in adapter_groups), adapter_groups


def test_probe_fn_captures_once_for_every_denoiser():
  """An eager `probe_fn` must run the pipeline once and reuse captured inputs across denoisers."""

  pipe = _StagedPipe(boundary=2)
  runs = []

  def probe_fn():
    runs.append(1)
    pipe(steps=1)

  adapter = AutoBlockAdapter(pipe=pipe, probe_fn=probe_fn)

  assert len(runs) == 1, f"probe_fn ran {len(runs)} times"
  assert adapter.blocks_name == [["transformer_blocks"], ["transformer_blocks"]]
  assert adapter.forward_pattern == [[ForwardPattern.Pattern_3], [ForwardPattern.Pattern_3]]


def test_a_denoiser_the_probe_cannot_describe_raises():
  """A second denoiser that cannot be described must fail loudly, naming which denoiser failed."""

  class _NoStackTransformer(torch.nn.Module):

    def forward(self, hidden_states: torch.Tensor, return_dict: bool = False):
      return hidden_states

  class _Pipe:

    def __init__(self):
      self.transformer = _Transformer([])
      self.transformer_2 = _NoStackTransformer()

    def __call__(self, steps: int = 1):
      self.transformer(hidden_states=torch.randn(1, 8, 16))

  pipe = _Pipe()
  cache_dit.enable_cache(
    AutoBlockAdapter(pipe=pipe),
    cache_config=cache_dit.DBCacheConfig(Fn_compute_blocks=1, Bn_compute_blocks=1),
  )

  with pytest.raises(ValueError, match="denoiser 2 of 2.*No repeated block stack found"):
    pipe(steps=1)


def test_an_already_cached_second_denoiser_is_rejected():
  """A probe must never read a wrapper's contract, whichever denoiser carries it."""

  pipe = _StagedPipe()
  pipe.transformer_2._is_cached = True

  with pytest.raises(ValueError, match="already has cache wrappers installed"):
    AutoBlockAdapter(pipe=pipe)


def test_multi_denoiser_tp_runtime_forces_real_probe(monkeypatch):
  """Zero-DTensor TP runtime on both denoisers must force real-tensor probing and wire cleanly."""
  from cache_dit.caching.block_adapters import auto_block_adapters as aba

  pipe = _StagedPipe(boundary=2)
  pipe.transformer._cache_dit_tp_runtime = object()
  pipe.transformer_2._cache_dit_tp_runtime = object()

  observed_fakes = []
  real_probe = aba.probe_transformer

  def _spy_probe(transformer, probe_inputs, block_fqns, fake=True):
    observed_fakes.append(fake)
    return real_probe(transformer, probe_inputs, block_fqns, fake=fake)

  monkeypatch.setattr(aba, "probe_transformer", _spy_probe)
  _enable(pipe)
  pipe(steps=4)

  assert observed_fakes == [False, False]
  assert pipe.per_step == [NUM_BLOCKS, 2, NUM_BLOCKS, 2]
  cache_dit.disable_cache(pipe.transformer_2)
  assert not hasattr(pipe, "_cache_dit_auto_release")
