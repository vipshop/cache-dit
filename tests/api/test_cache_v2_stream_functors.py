"""Stream-level regression tests for cache-dit's v2 scheduler on four "functor" families.

Every family here has a registered ``BlockAdapter`` whose v1 path applies a ``PatchFunctor`` to
rewrite the stock forward. Cache v2 never applies the functor: it installs per-block dispatchers on
the registered normalized surface (some metadata-only, some canonicalizing the loop in explicit
block forwards), must keep the ``state_dict`` key set untouched, and must reproduce the stock
output when caching is switched off (``max_cached_steps=0``).

The four families exercise distinct v2 stream contracts:

* ``BriaFibo`` (Fibo 1.0, two Pattern_1 stacks) — the normalized surface folds the per-layer text
  projections into explicit block forwarding, so v2 caches both stacks normally.
* ``BriaFibo2`` — ``hidden_name="x"``, ``encoder_name=None``: the stock loop already hands every
  injection layer its own ``encoder_hidden_states`` slice, so v2 caches the hidden stream only and
  must not cross the per-layer text bundles across steps or layers.
* ``MotifVideo`` — three stacks (dual blocks + the two sliced single streams): the adapter slices
  local ``ModuleList``s that share block objects with ``single_transformer_blocks`` without changing
  ``state_dict``; all three stacks must really cache.
* ``ZImage`` / ``ZImage-ControlNet`` — ``hidden_name="x"``, Pattern_3: without a ControlNet the
  stack caches normally; with one, ``controlnet_block_samples`` force a full-compute pass whose
  stock-loop control addition runs exactly once per layer per pass.

A skipped block is not free: the hit rebuilds the boundary as ``Fn + (Mn - Fn)`` instead of
reusing ``Mn``. That re-association is numerically — never bit-wise — exact, so every family
that really caches (Motif, Fibo 2.0, ControlNet-free ZImage) is compared against an independent
stock copy with ``rtol=0, atol=1e-5``; a plain finiteness/counter check would accept a silently
wrong stream. The stock copy is always taken *before* the cache is enabled, and on its own copy
of the step inputs, so neither dispatchers nor loop-side consumption can leak into the reference.

Everything runs on tiny, freshly seeded CPU models — no ``from_pretrained``, no network.
"""

import copy
from types import SimpleNamespace

import pytest
import torch
from diffusers import (
  BriaFibo2Transformer2DModel,
  BriaFiboTransformer2DModel,
  DiffusionPipeline,
  MotifVideoTransformer3DModel,
  ZImageTransformer2DModel,
)

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.v1.lowering import (
  BriaFibo2PatchFunctor,
  BriaFiboPatchFunctor,
  MotifVideoPatchFunctor,
  ZImageControlNetPatchFunctor,
)

_NUM_STEPS = 4
_MOTIF_STEPS = 5


class _SpyFunctor:
  """Delegate to a real patch functor while counting ``apply`` calls."""

  def __init__(self, inner):
    self.inner = inner
    self.calls = 0

  def apply(self, transformer, *args, **kwargs):
    self.calls += 1
    return self.inner.apply(transformer, *args, **kwargs)


def _loop(pipe, steps):
  """Run ``steps`` (a list of transformer-call kwargs dicts) through the pipeline loop.

  Returns the per-step sample (a tensor, or a list of tensors for models that emit one per prompt).
  """
  with torch.no_grad():
    return [output[0] for output in pipe(steps)]


def _stock_outputs(transformer, steps):
  """Stock reference: a weight-identical copy run with caching entirely absent.

  Both the model and the step inputs are copied. Call this *before*
  ``cache_dit.enable_cache``, so the reference can neither inherit a dispatcher, a cache context
  or a residual buffer from the run under test, nor consume an input object (``pop``/rebind) that
  the cached run still needs.
  """
  reference = copy.deepcopy(transformer).eval()
  with torch.no_grad():
    return [reference(**step, return_dict=False)[0] for step in copy.deepcopy(steps)]


def _coordinator(transformer):
  return transformer._cache_dit_v2_installer.coordinators[0]


def _finite(sample):
  """Whether a step sample (a tensor, or a list of tensors) is fully finite."""
  items = sample if isinstance(sample, (list, tuple)) else [sample]
  return all(torch.isfinite(item).all() for item in items)


_CACHE_HIT_ATOL = 1e-5


def _assert_close(outputs, expected, message):
  """Compare step samples with the stock reference under a strict absolute tolerance.

  ``rtol=0`` keeps the check absolute (no relative slack on small values) and
  ``atol=1e-5`` is only wide enough for the float re-association a cache hit performs.
  """
  assert len(outputs) == len(expected), message
  for output, reference in zip(outputs, expected):
    samples = output if isinstance(output, (list, tuple)) else [output]
    targets = reference if isinstance(reference, (list, tuple)) else [reference]
    assert len(samples) == len(targets), message
    for sample, target in zip(samples, targets):
      torch.testing.assert_close(sample, target, rtol=0, atol=_CACHE_HIT_ATOL, msg=message)


def _config(num_steps, max_cached_steps=-1, max_continuous_cached_steps=-1, threshold=1e9):
  return DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=0,
    max_cached_steps=max_cached_steps,
    max_continuous_cached_steps=max_continuous_cached_steps,
    residual_diff_threshold=threshold,
    # These tiny models run one transformer forward per step; never split it into two CFG branches.
    enable_separate_cfg=False,
    num_inference_steps=num_steps,
  )


class BriaFiboCachePipeline(DiffusionPipeline):
  """Minimal ``BriaFibo*`` pipeline: one transformer, one forward per step."""

  def __init__(self, transformer):
    self.transformer = transformer

  def __call__(self, steps):
    return [self.transformer(**step, return_dict=False) for step in steps]

  def to(self, *args, **kwargs):
    self.transformer.to(*args, **kwargs)
    return self


class BriaFibo2CachePipeline(BriaFiboCachePipeline):
  """``BriaFibo2*`` pipeline that also publishes the current step index to recorders."""

  def __init__(self, transformer):
    super().__init__(transformer)
    self.step = {"value": 0}

  def __call__(self, steps):
    outputs = []
    for index, step in enumerate(steps):
      self.step["value"] = index
      outputs.append(self.transformer(**step, return_dict=False))
    return outputs


class MotifVideoCachePipeline(BriaFiboCachePipeline):
  pass


class ZImageCachePipeline(BriaFiboCachePipeline):
  pass


class ZImageControlNetCachePipeline(BriaFiboCachePipeline):
  """ZImage pipeline that owns a (dummy) ControlNet, so the adapter takes its ControlNet branch."""

  def __init__(self, transformer):
    super().__init__(transformer)
    self.controlnet = torch.nn.Module()


def _build_bria_fibo():
  torch.manual_seed(0)
  return BriaFiboTransformer2DModel(
    patch_size=1,
    in_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=8,
    axes_dims_rope=[2, 2, 4],
    text_encoder_dim=6,
  ).eval()


def _bria_fibo_steps(seed=100):
  steps = []
  for offset in range(_NUM_STEPS):
    generator = torch.Generator().manual_seed(seed + offset)
    steps.append(
      dict(
        hidden_states=torch.randn(1, 4, 4, generator=generator),
        encoder_hidden_states=torch.randn(1, 2, 8, generator=generator),
        text_encoder_layers=[torch.randn(1, 2, 6, generator=generator) for _ in range(4)],
        timestep=torch.tensor([0.5]),
        img_ids=torch.zeros(1, 4, 3),
        txt_ids=torch.ones(1, 2, 3),
      ))
  return steps


_TEXT_LEN = 6
_GRID = 8
_BRIA_FIBO2_INJECTION_LAYERS = (0, 2)


def _build_bria_fibo2():
  torch.manual_seed(0)
  return BriaFibo2Transformer2DModel(
    in_channels=8,
    patch_size=2,
    dim=32,
    n_layers=3,
    n_refiner_layers=1,
    n_heads=2,
    cap_feat_dim=48,
    injection_layer_ids=_BRIA_FIBO2_INJECTION_LAYERS,
    perceiver_num_layers=1,
    min_num_gist_tokens=8,
    max_num_gist_tokens=8,
    gist_step=8,
    gist_min_text_len=2,
    gist_max_text_len=4,
    axes_dims=(4, 6, 6),
    axes_lens=(64, 32, 32),
  ).eval()


def _bria_fibo2_steps(seed=200):
  steps = []
  for offset in range(_NUM_STEPS):
    generator = torch.Generator().manual_seed(seed + offset)
    steps.append(
      dict(
        hidden_states=torch.randn(1, 8, 2 * _GRID, 2 * _GRID, generator=generator),
        timestep=torch.tensor([0.5]),
        encoder_hidden_states=torch.randn(1,
                                          1 + len(_BRIA_FIBO2_INJECTION_LAYERS),
                                          _TEXT_LEN,
                                          48,
                                          generator=generator),
      ))
  return steps


def _bria_fibo2_bundle(step, layer_id):
  """Bundle `layer_id` must read: `encoder_hidden_states[:, 1 + injection_index]`."""
  return step["encoder_hidden_states"][:, 1 + _BRIA_FIBO2_INJECTION_LAYERS.index(layer_id)]


def _build_motif_video(num_decoder_layers=2):
  torch.manual_seed(0)
  return MotifVideoTransformer3DModel(
    in_channels=33,
    out_channels=16,
    num_attention_heads=2,
    attention_head_dim=12,
    num_layers=2,
    num_single_layers=4,
    num_decoder_layers=num_decoder_layers,
    mlp_ratio=2.0,
    patch_size=1,
    patch_size_t=1,
    qk_norm="rms_norm",
    text_embed_dim=8,
    image_embed_dim=4,
    rope_axes_dim=(4, 4, 4),
    enable_text_cross_attention_dual=False,
    enable_text_cross_attention_single=True,
  ).eval()


def _motif_video_steps(seed=300):
  steps = []
  for offset in range(_MOTIF_STEPS):
    generator = torch.Generator().manual_seed(seed + offset)
    steps.append(
      dict(
        hidden_states=torch.randn(1, 33, 4, 8, 8, generator=generator),
        timestep=torch.tensor([500]),
        encoder_hidden_states=torch.randn(1, 6, 8, generator=generator),
        encoder_attention_mask=torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.long),
      ))
  return steps


_ZIMAGE_DIM = 64
_ZIMAGE_LAYERS = 3


def _build_zimage():
  torch.manual_seed(0)
  return ZImageTransformer2DModel(
    all_patch_size=(2, ),
    all_f_patch_size=(1, ),
    in_channels=4,
    dim=_ZIMAGE_DIM,
    n_layers=_ZIMAGE_LAYERS,
    n_refiner_layers=1,
    n_heads=2,
    n_kv_heads=2,
    cap_feat_dim=8,
    axes_dims=(8, 12, 12),
    axes_lens=(256, 64, 64),
  ).eval()


def _zimage_control_samples():
  """One exact integer residual per block, so a single (or double) addition is bit-visible."""
  return {
    layer: torch.full((1, 1, _ZIMAGE_DIM), float(layer + 1))
    for layer in range(_ZIMAGE_LAYERS)
  }


def _zimage_steps(seed=400, controlnet=False):
  steps = []
  for offset in range(_NUM_STEPS):
    generator = torch.Generator().manual_seed(seed + offset)
    step = dict(
      x=[torch.randn(4, 1, 8, 8, generator=generator) for _ in range(2)],
      t=torch.linspace(0.2, 0.8, 2),
      cap_feats=[torch.randn(5, 8, generator=generator) for _ in range(2)],
    )
    if controlnet:
      step["controlnet_block_samples"] = _zimage_control_samples()
    steps.append(step)
  return steps


class _CountingSamples(dict):
  """A ``controlnet_block_samples`` mapping that records how often each layer reads its sample."""

  def __init__(self, data):
    super().__init__(data)
    self.getitem: dict[int, int] = {}

  def __getitem__(self, key):
    self.getitem[key] = self.getitem.get(key, 0) + 1
    return super().__getitem__(key)


def test_bria_fibo_v2_normalized_surface_caches():
  transformer = _build_bria_fibo()
  step = _bria_fibo_steps()[0]
  steps = [copy.deepcopy(step) for _ in range(_NUM_STEPS)]
  expected = _stock_outputs(transformer, steps)

  pipe = BriaFiboCachePipeline(transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert isinstance(adapter.patch_functor, BriaFiboPatchFunctor)
  assert adapter.v2_contract.force_compute_all is False
  assert adapter.v2_contract.normalized_surface.surface_id == "bria_fibo.v2"
  assert adapter.v2_normalization is not None
  keys_before = set(transformer.state_dict().keys())

  cache_dit.enable_cache(adapter, cache_config=_config(_NUM_STEPS))
  try:
    assert getattr(transformer, "_is_patched", False) is False
    assert set(transformer.state_dict().keys()) == keys_before
    outputs = _loop(pipe, steps)
    coordinators = transformer._cache_dit_v2_installer.coordinators
    assert len(coordinators) == 2
    for coordinator in coordinators:
      stats = coordinator.stats()
      assert stats["cached_steps"] > 0
      assert stats["compute_blocks"] < stats["dispatch_blocks"]
      assert stats["forced_compute_passes"] == 0
    _assert_close(outputs, expected, "BriaFibo normalized cache hit diverged from stock")
  finally:
    cache_dit.disable_cache(adapter)


def test_bria_fibo2_v2_real_cache_keeps_per_layer_bundle():
  transformer = _build_bria_fibo2()
  steps = _bria_fibo2_steps()
  bundles = [{
    layer: _bria_fibo2_bundle(step, layer)
    for layer in _BRIA_FIBO2_INJECTION_LAYERS
  } for step in steps]

  pipe = BriaFibo2CachePipeline(transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert isinstance(adapter.patch_functor, BriaFibo2PatchFunctor)
  assert adapter.v2_contract.hidden_name == "x"
  assert adapter.v2_contract.encoder_name is None

  cache_dit.enable_cache(
    adapter,
    cache_config=_config(_NUM_STEPS, max_continuous_cached_steps=1),
  )
  try:
    assert getattr(transformer, "_is_patched", False) is False
    # v2 never applies the functor, so no block carries a stashed bundle.
    for layer in _BRIA_FIBO2_INJECTION_LAYERS:
      assert not hasattr(transformer.layers[layer], "_text_bundle")

    seen, handles = _record_cross_attention(transformer, pipe.step)
    try:
      _loop(pipe, steps)
    finally:
      for handle in handles:
        handle.remove()

    stats = _coordinator(transformer).stats()
    assert stats["cached_steps"] > 0, "the hidden ('x') stream never hit the cache"
    assert stats["compute_blocks"] < stats["dispatch_blocks"]

    # Each injection block must cross-attend to *its own* bundle of *its own* step: a stale bundle
    # (another layer or another step) is exactly the cross-layer contamination v2 must avoid.
    for layer in _BRIA_FIBO2_INJECTION_LAYERS:
      assert seen[layer], f"layer {layer} never ran its cross-attention"
      for step_id, text in seen[layer]:
        assert torch.equal(text, bundles[step_id][layer]), (
          f"step {step_id}: layer {layer} cross-attended to a stale text bundle")

    # Fn=1 always computes layer 0; the skippable injection layer must skip and then resume.
    assert [step_id for step_id, _ in seen[0]] == list(range(_NUM_STEPS))
    skippable = [layer for layer in _BRIA_FIBO2_INJECTION_LAYERS if layer != 0]
    assert skippable
    for layer in skippable:
      executed = [step_id for step_id, _ in seen[layer]]
      assert 1 < len(executed) < _NUM_STEPS, f"layer {layer} never resumed after a cache hit"
  finally:
    cache_dit.disable_cache(adapter)


class _CrossAttentionRecorder(torch.nn.Module):

  def __init__(self, attention, sink, layer_id, step):
    super().__init__()
    self.attention = attention
    self.sink = sink
    self.layer_id = layer_id
    self.step = step

  def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
    self.sink.setdefault(self.layer_id, []).append((self.step["value"], encoder_hidden_states))
    return self.attention(
      hidden_states,
      encoder_hidden_states=encoder_hidden_states,
      attention_mask=attention_mask,
      freqs_cis=freqs_cis,
    )


def _record_cross_attention(transformer, step):
  """Log, per injection layer, the ``(step, text)`` of every executed cross-attention call.

  Forward hooks are used instead of replacing `block.cross_attention`: a module replacement would
  change the registered module tree and legitimately trip the normalized-surface state_dict guard.

  :param transformer: Transformer whose injection layers are observed.
  :param step: Mutable mapping carrying the current step index under ``value``.
  :returns: ``(seen, hooks)`` so the caller can remove the hooks after the loop.
  """
  seen = {}
  handles = []
  for layer_id, block in enumerate(transformer.layers):
    if block.cross_attention is None:
      continue

    def pre_hook(module, args, kwargs, _layer_id=layer_id):
      text = kwargs.get("encoder_hidden_states", None)
      if text is None and len(args) > 1:
        text = args[1]
      seen.setdefault(_layer_id, []).append((step["value"], text))

    handles.append(block.cross_attention.register_forward_pre_hook(pre_hook, with_kwargs=True))
  return seen, handles


def test_motif_v2_three_local_stacks_cache_and_restore():
  transformer = _build_motif_video()
  steps = _motif_video_steps()
  forward_before = transformer.forward
  keys_before = set(transformer.state_dict().keys())

  pipe = MotifVideoCachePipeline(transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert isinstance(adapter.patch_functor, MotifVideoPatchFunctor)

  single = transformer.single_transformer_blocks
  num_decoder = transformer.config.num_decoder_layers
  split = len(single) - num_decoder

  # The adapter slices three local ModuleLists that share block objects with the stock lists.
  assert [len(blocks) for blocks in adapter.blocks
          ] == [len(transformer.transformer_blocks), split, num_decoder]
  assert adapter.blocks[0] is transformer.transformer_blocks
  assert adapter.blocks[1] is not single
  assert adapter.blocks[1][0] is single[0]
  assert adapter.blocks[2][0] is single[split]
  # v2 keeps the functor off, so the transformer carries none of its private block attributes.
  assert not hasattr(transformer, "_motif_single_encoder_blocks")
  assert not hasattr(transformer, "_motif_single_decoder_blocks")

  cache_dit.enable_cache(adapter, cache_config=_config(_MOTIF_STEPS))
  try:
    assert getattr(transformer, "_is_patched", False) is False
    assert set(transformer.state_dict().keys()) == keys_before
    assert transformer.forward == forward_before

    coordinators = transformer._cache_dit_v2_installer.coordinators
    assert [coordinator.blocks_name for coordinator in coordinators] == [
      "transformer_blocks", "_motif_single_encoder_blocks", "_motif_single_decoder_blocks"
    ]
    outputs = _loop(pipe, steps)
    assert all(_finite(output) for output in outputs)

    for coordinator in coordinators:
      stats = coordinator.stats()
      assert stats["cached_steps"] > 0, f"stack {coordinator.blocks_name} never hit the cache"
      assert stats["compute_blocks"] < stats["dispatch_blocks"]
  finally:
    cache_dit.disable_cache(adapter)

  # The three local stacks and every block forward are released with the cache.
  assert not hasattr(transformer, "_cache_dit_v2_installer")
  assert transformer.forward == forward_before
  assert all("forward" not in block.__dict__ for block in single)
  _loop(pipe, steps)


def test_motif_v2_without_decoder_stacks_keeps_only_non_empty_stacks():
  """``num_decoder_layers=0`` is the model default: the sliced decoder stream is empty.

  The adapter must publish only stacks that actually hold blocks (an empty ``ModuleList`` is not a
  cache stack), and v2 must still reproduce the stock model when caching is switched off.
  """
  transformer = _build_motif_video(num_decoder_layers=0)
  steps = _motif_video_steps()
  single = transformer.single_transformer_blocks
  forward_before = transformer.forward
  keys_before = set(transformer.state_dict().keys())
  expected = _stock_outputs(transformer, steps)

  pipe = MotifVideoCachePipeline(transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert isinstance(adapter.patch_functor, MotifVideoPatchFunctor)

  # Every single-stream block belongs to the encoder slice, so there is no decoder stack at all,
  # and v2 keeps the functor off (`_motif_single_encoder_blocks` is only v1's split).
  assert not hasattr(transformer, "_motif_single_decoder_blocks")
  assert not hasattr(transformer, "_motif_single_encoder_blocks")
  assert [len(blocks)
          for blocks in adapter.blocks] == [len(transformer.transformer_blocks),
                                            len(single)]
  assert adapter.blocks_name == ["transformer_blocks", "_motif_single_encoder_blocks"]
  assert adapter.blocks[1] is not single
  assert adapter.blocks[1][0] is single[0]

  cache_dit.enable_cache(adapter, cache_config=_config(_MOTIF_STEPS, max_cached_steps=0))
  try:
    assert getattr(transformer, "_is_patched", False) is False
    assert set(transformer.state_dict().keys()) == keys_before
    assert transformer.forward == forward_before

    outputs = _loop(pipe, steps)
    installer = transformer._cache_dit_v2_installer
    assert transformer._cache_dit_v2_installed is True
    coordinators = installer.coordinators
    assert [coordinator.blocks_name for coordinator in coordinators
            ] == ["transformer_blocks", "_motif_single_encoder_blocks"]
    assert all(coordinator.num_blocks > 0 for coordinator in coordinators)
    assert len(installer.records) == len(transformer.transformer_blocks) + len(single)

    # Absolute counts only: `compute_blocks == dispatch_blocks` would also hold for 0 == 0, and the
    # two-block dual stack must not silently absorb the single-stream dispatches.
    assert [coordinator.stats() for coordinator in coordinators] == [
      dict(
        dispatch_blocks=len(transformer.transformer_blocks) * _MOTIF_STEPS,
        compute_blocks=len(transformer.transformer_blocks) * _MOTIF_STEPS,
        decisions=_MOTIF_STEPS,
        cached_steps=0,
        forced_compute_passes=0,
      ),
      dict(
        dispatch_blocks=len(single) * _MOTIF_STEPS,
        compute_blocks=len(single) * _MOTIF_STEPS,
        decisions=_MOTIF_STEPS,
        cached_steps=0,
        forced_compute_passes=0,
      ),
    ]

    # `max_cached_steps=0` opts the cache out, so this must be the stock model, bit for bit.
    for output, reference in zip(outputs, expected):
      assert torch.equal(output, reference)
  finally:
    cache_dit.disable_cache(adapter)

  assert not hasattr(transformer, "_cache_dit_v2_installer")
  assert not hasattr(transformer, "_cache_dit_v2_installed")
  assert transformer.forward == forward_before
  assert all("forward" not in block.__dict__ for block in single)
  _loop(pipe, steps)


def test_motif_v1_without_decoder_enables_runs_and_hits():
  """V1 must enable, run, hit and release when the decoder slice is empty.

  ``BlockAdapter.find_blocks`` ignores the empty ``_motif_single_decoder_blocks`` produced by the
  functor instead of indexing its missing first element.
  """
  transformer = _build_motif_video(num_decoder_layers=0)
  # One identical step repeated: this v1 run reaches real hits, so it is compared numerically.
  steps = [copy.deepcopy(_motif_video_steps()[0]) for _ in range(_MOTIF_STEPS)]
  expected = _stock_outputs(transformer, steps)[0]
  # A pre-hook fires whether or not cache-dit wrapped the block, so the counts below measure real
  # block bodies: `0 < hits < steps` proves the repeated steps were served from the cache.
  executed = []
  for index, block in enumerate(transformer.single_transformer_blocks):
    block.register_forward_pre_hook(lambda module, args, index=index: executed.append(index))

  pipe = MotifVideoCachePipeline(transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  cache_dit.enable_cache(
    adapter,
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=0,
      max_cached_steps=-1,
      max_continuous_cached_steps=1,
      residual_diff_threshold=1e9,
      enable_separate_cfg=False,
      num_inference_steps=_MOTIF_STEPS,
    ),
  )

  assert transformer._is_patched is True
  assert len(transformer._motif_single_decoder_blocks) == 0
  outputs = _loop(pipe, steps)
  _assert_close(outputs, [expected] * _MOTIF_STEPS,
                "v1 without a decoder stack diverged from the stock model")

  # Fn=1 always computes the first single-stream block; the skippable ones must skip and resume.
  assert executed.count(0) == _MOTIF_STEPS
  for index in sorted(set(executed) - {0}):
    assert 0 < executed.count(index) < _MOTIF_STEPS, (
      f"single-stream block {index} ran {executed.count(index)} times over {_MOTIF_STEPS} "
      "identical steps; v1 did not cache the encoder slice")

  cache_dit.disable_cache(adapter)
  assert not getattr(transformer, "_is_cached", False)


def test_zimage_v2_without_controlnet_real_hits():
  transformer = _build_zimage()
  steps = _zimage_steps()

  pipe = ZImageCachePipeline(transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert adapter.patch_functor is None, "a ControlNet-free ZImage must not get the CN functor"
  assert adapter.v2_contract.hidden_name == "x"

  cache_dit.enable_cache(adapter, cache_config=_config(_NUM_STEPS))
  try:
    assert getattr(transformer, "_is_patched", False) is False
    outputs = _loop(pipe, steps)
    assert all(_finite(output) for output in outputs)

    stats = _coordinator(transformer).stats()
    assert stats["cached_steps"] > 0, "the hidden ('x') stream never hit the cache"
    assert stats["compute_blocks"] < stats["dispatch_blocks"]
  finally:
    cache_dit.disable_cache(adapter)


def test_zimage_controlnet_v2_forces_compute_and_adds_once():
  transformer = _build_zimage()
  # The stock reference applies the same (`torch.full`) residuals through its own mapping, and
  # `_stock_outputs` copies both the model and the step inputs, so the loop-side control read of
  # the reference can neither be counted by nor consume what the cached run is given below.
  expected = _stock_outputs(transformer, [
    dict(step, controlnet_block_samples=_zimage_control_samples())
    for step in _zimage_steps(controlnet=False)
  ])

  pipe = ZImageControlNetCachePipeline(transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert isinstance(adapter.patch_functor, ZImageControlNetPatchFunctor)
  assert "controlnet_block_samples" in adapter.v2_contract.force_compute_inputs

  cache_dit.enable_cache(adapter, cache_config=_config(_NUM_STEPS))
  try:
    assert getattr(transformer, "_is_patched", False) is False
    # Only the cached run gets the counting mapping, so the reads below are its reads alone.
    samples = _CountingSamples(_zimage_control_samples())
    steps = [
      dict(copy.deepcopy(step), controlnet_block_samples=samples)
      for step in _zimage_steps(controlnet=False)
    ]
    outputs = _loop(pipe, steps)

    stats = _coordinator(transformer).stats()
    # A ControlNet residual is a loop-side stream update: every pass fully computes, never caches.
    assert stats["forced_compute_passes"] == _NUM_STEPS
    assert stats["cached_steps"] == 0
    # Absolute counts, so `compute_blocks == dispatch_blocks` cannot pass as 0 == 0.
    assert stats["dispatch_blocks"] == _ZIMAGE_LAYERS * _NUM_STEPS
    assert stats["compute_blocks"] == _ZIMAGE_LAYERS * _NUM_STEPS

    # Each layer reads its control sample exactly once per pass, so the addition runs once.
    expected_reads = {layer: _NUM_STEPS for layer in range(_ZIMAGE_LAYERS)}
    assert samples.getitem == expected_reads, samples.getitem

    # Applying the residual once (not twice) reproduces the stock transformer bit-exactly.
    for output, reference in zip(outputs, expected):
      for sample, target in zip(output, reference):
        assert torch.equal(sample, target)
  finally:
    cache_dit.disable_cache(adapter)


def test_zimage_controlnet_v2_accepts_a_parallel_config():
  """A parallel config no longer refuses the model: v2 wraps the blocks the planner leaves.

  The CP plan only inserts a gather after every layer; it does not change the block contract, so
  the per-block dispatch runs on top of it. The ControlNet residual still forces every pass to
  compute.
  """
  transformer = _build_zimage()
  pipe = ZImageControlNetCachePipeline(transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)

  cache_dit.enable_cache(adapter, cache_config=_config(_NUM_STEPS))
  transformer._cp_config = SimpleNamespace(ulysses_degree=2)
  try:
    outputs = _loop(pipe, _zimage_steps(controlnet=True))
    assert all(_finite(output) for output in outputs)
    coordinator = _coordinator(transformer)
    stats = coordinator.stats()
    assert stats["forced_compute_passes"] == _NUM_STEPS
    assert stats["cached_steps"] == 0
  finally:
    del transformer._cp_config
    cache_dit.disable_cache(adapter)


_FAMILIES = {
  "BriaFibo":
  dict(
    build_pipe=lambda: BriaFiboCachePipeline(_build_bria_fibo()),
    steps=lambda: _bria_fibo_steps(),
    functor=BriaFiboPatchFunctor,
    forced=False,
    rewrites_forward=True,
  ),
  "BriaFibo2":
  dict(
    build_pipe=lambda: BriaFibo2CachePipeline(_build_bria_fibo2()),
    steps=lambda: _bria_fibo2_steps(),
    functor=BriaFibo2PatchFunctor,
    forced=False,
  ),
  "MotifVideo":
  dict(
    build_pipe=lambda: MotifVideoCachePipeline(_build_motif_video()),
    steps=lambda: _motif_video_steps(),
    functor=MotifVideoPatchFunctor,
    forced=False,
  ),
  # The ControlNet branch is the only one that ships a patch functor, so the ZImage family is
  # exercised through it here. Its residuals live outside the block call, hence the forced pass.
  "ZImage":
  dict(
    build_pipe=lambda: ZImageControlNetCachePipeline(_build_zimage()),
    steps=lambda: _zimage_steps(controlnet=True),
    functor=ZImageControlNetPatchFunctor,
    forced=True,
  ),
}

# Families whose stock loop is fully reconstructible from the block streams, so a cache hit has to
# land on the stock output: Motif's three sliced stacks, Fibo 2.0's hidden-only `x` stack, and the
# ControlNet-free ZImage stack.
_CACHE_HIT_FAMILIES = {
  "MotifVideo": dict(build=_build_motif_video,
                     steps=_motif_video_steps,
                     pipe=MotifVideoCachePipeline),
  "BriaFibo2": dict(build=_build_bria_fibo2, steps=_bria_fibo2_steps, pipe=BriaFibo2CachePipeline),
  "ZImage": dict(build=_build_zimage, steps=_zimage_steps, pipe=ZImageCachePipeline),
}


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_family_v2_contract_skips_functor_and_keeps_stock(family):
  spec = _FAMILIES[family]
  pipe = spec["build_pipe"]()
  transformer = pipe.transformer
  steps = spec["steps"]()
  forward_before = transformer.forward
  keys_before = set(transformer.state_dict().keys())
  # `_stock_outputs` deepcopies the model, so it must run before the cache is enabled: the copy
  # then cannot inherit a dispatcher, a cache context or a residual buffer from the run below.
  expected = _stock_outputs(transformer, steps)

  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert isinstance(adapter.patch_functor, spec["functor"])
  spy = _SpyFunctor(adapter.patch_functor)
  adapter.patch_functor = spy

  cache_dit.enable_cache(adapter, cache_config=_config(len(steps), max_cached_steps=0))
  try:
    # v2 never touches the functor or the module tree; the normalized surface may rewrite `forward`
    # to make the loop canonical.
    assert spy.calls == 0, "cache v2 applied a patch functor"
    assert getattr(transformer, "_is_patched", False) is False
    if not spec.get("rewrites_forward"):
      assert transformer.forward == forward_before
    assert set(transformer.state_dict().keys()) == keys_before

    outputs = _loop(pipe, steps)
    installer = transformer._cache_dit_v2_installer
    assert transformer._cache_dit_v2_installed is True
    assert len(installer.records) == sum(len(blocks) for blocks in adapter.blocks[0])

    # Absolute per-stack counters: with `max_cached_steps=0` every physical block of every stack
    # must still be dispatched and computed once per step. A relative `compute == dispatch` check
    # alone would also pass for 0 == 0, i.e. for a forward that never reached the dispatchers.
    expected_stats = [
      dict(
        dispatch_blocks=len(blocks) * len(steps),
        compute_blocks=len(blocks) * len(steps),
        decisions=len(steps),
        cached_steps=0,
        forced_compute_passes=len(steps) if spec["forced"] else 0,
      ) for blocks in adapter.blocks[0]
    ]
    assert [coordinator.stats() for coordinator in installer.coordinators] == expected_stats

    # `max_cached_steps=0` opts the cache out, so a stock-equivalent run must be bit-exact.
    for output, reference in zip(outputs, expected):
      if isinstance(output, (list, tuple)):
        for sample, target in zip(output, reference):
          assert torch.equal(sample, target)
      else:
        assert torch.equal(output, reference)
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("family", list(_CACHE_HIT_FAMILIES))
def test_family_v2_cache_hits_match_the_stock_model(family):
  """A real cache hit must land on the stock output, not merely on finite numbers.

  The hit rebuilds the boundary as ``Fn + (Mn - Fn)`` instead of reusing ``Mn``, so the equality
  is a float re-association: exact math, `rtol=0`, and only float noise of a few ULP allowed.
  Repeating one identical step is what makes the comparison meaningful — a hit replays the
  residual stored for that same stream, so any larger deviation is a broken reconstruction.
  """
  spec = _CACHE_HIT_FAMILIES[family]
  transformer = spec["build"]()
  steps = [copy.deepcopy(spec["steps"]()[0]) for _ in range(_NUM_STEPS)]
  expected = _stock_outputs(transformer, steps)

  pipe = spec["pipe"](transformer)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  cache_dit.enable_cache(
    adapter,
    cache_config=_config(_NUM_STEPS, max_continuous_cached_steps=1),
  )
  try:
    outputs = _loop(pipe, steps)
    coordinators = transformer._cache_dit_v2_installer.coordinators
    assert coordinators
    assert sum(coordinator.stats()["cached_steps"] for coordinator in coordinators) > 0, (
      f"{family} never hit the cache, so nothing was compared against the stock model")
    for coordinator in coordinators:
      stats = coordinator.stats()
      assert stats["dispatch_blocks"] == coordinator.num_blocks * _NUM_STEPS
      assert stats["compute_blocks"] < stats["dispatch_blocks"]
      assert 0 < stats["cached_steps"] < _NUM_STEPS

    _assert_close(outputs, expected, f"{family}: a cache hit diverged from the stock model")
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_family_v1_still_applies_the_functor(family):
  spec = _FAMILIES[family]
  pipe = spec["build_pipe"]()
  transformer = pipe.transformer

  adapter = BlockAdapterRegister.get_adapter(pipe)
  spy = _SpyFunctor(adapter.patch_functor)
  adapter.patch_functor = spy

  cache_dit.enable_cache(
    adapter,
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      residual_diff_threshold=1e9,
      enable_separate_cfg=False,
      num_inference_steps=_NUM_STEPS,
    ),
  )
  try:
    # v1 keeps rewriting the stock forward during assembly; v2 is the only path that skips it.
    assert spy.calls == 1, "v1 no longer applies its patch functor"
    assert getattr(transformer, "_is_patched", False) is True
  finally:
    cache_dit.disable_cache(adapter)
