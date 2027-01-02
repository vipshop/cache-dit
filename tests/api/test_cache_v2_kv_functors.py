"""Cache v2 keeps each model's registered normalized surface, so a family functor must stay unused.

Every family adapter ships a `PatchFunctor` that rewrites a model's block loop into the shape the
v1 cached-blocks wrapper needs. Cache v2 never applies that functor: it uses the registered
normalized surface (metadata-only for stock-compatible loops, or an explicit canonicalized block
forward where per-layer KV/hint state moved outside block calls). What the functor used to move
into the block (VACE control hints, the Qwen-Image 2.1 prefix-KV extract/cached passes, the
Wan-Animate-2 reference pass and the layer-9 unconditional skip, the LTX-2 audio stream and its
auxiliary switches) is declared on `NormalizedModelContract` / `V2Contract` and enforced by the
coordinator, which is what the per-family tests below pin down.

All models are built from tiny random weights on CPU; nothing is downloaded, no checkpoint is
loaded and no test is skipped.
"""

import copy
import types

import pytest
import torch
from diffusers import (
  DiffusionPipeline,
  Flux2Transformer2DModel,
  LTX2VideoTransformer3DModel,
  QwenImage21Transformer2DModel,
  QwenImageTransformer2DModel,
  WanAnimate2Transformer3DModel,
  WanVACETransformer3DModel,
)
from diffusers.models.transformers.transformer_flux2 import (
  Flux2KVCache,
  Flux2KVAttnProcessor,
  Flux2KVParallelSelfAttnProcessor,
)
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
from diffusers.models.transformers.transformer_wan_animate_2 import WanAnimate2KVCache

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.forward_pattern import ForwardPattern
from cache_dit.caching.v1.lowering import (
  LTX2PatchFunctor,
  QwenImage21PatchFunctor,
  QwenImageControlNetPatchFunctor,
  WanAnimate2PatchFunctor,
  WanVACEPatchFunctor,
)

_WEIGHT_SEED = 0
_INPUT_SEED = 1234
# A cache hit replays a cached Mn residual instead of recomputing it, so it differs from the
# compute pass by a few float32 ulp only; a dropped stream or a wrong decision is O(1e-1).
_HIT_ATOL = 1e-5


def _config(**overrides) -> DBCacheConfig:
  """Build the v2 cache policy shared by every family.

  :param overrides: Policy fields a test needs to change.
  :returns: A `DBCacheConfig` that caches nothing unless a test lowers `max_cached_steps`.
  """

  config = DBCacheConfig(
    mode="v2",
    num_inference_steps=8,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=0,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
  )
  for name, value in overrides.items():
    setattr(config, name, value)
  return config


def _generator() -> torch.Generator:
  """Return the deterministic input generator, so two builds see identical tensors.

  :returns: A CPU generator seeded with `_INPUT_SEED`.
  """

  return torch.Generator(device="cpu").manual_seed(_INPUT_SEED)


def _coordinator(transformer):
  """Return the coordinator of the first (and only) block stack.

  :param transformer: Cached transformer.
  :returns: The `BlockCoordinator` installed on it.
  """

  return transformer._cache_dit_v2_installer.coordinators[0]


def _context(transformer):
  """Return the cache context the installed stack reports into.

  :param transformer: Cached transformer.
  :returns: The `CachedContext` of its single block stack.
  """

  return transformer._context_manager.get_context(transformer._context_names[0])


def _count_functor_apply(monkeypatch, functor_cls) -> list:
  """Count real `PatchFunctor.apply` calls of one functor class.

  The wrapper delegates to the original method, so a call still patches the model; only the count
  is new. Patching the class keeps the count honest for every adapter instance.

  :param monkeypatch: Pytest monkeypatch fixture.
  :param functor_cls: `PatchFunctor` subclass owned by the family.
  :returns: The list of transformers the functor was applied to.
  """

  applied = []
  original = functor_cls.apply

  def counted(self, transformer, *args, **kwargs):
    applied.append(transformer)
    return original(self, transformer, *args, **kwargs)

  monkeypatch.setattr(functor_cls, "apply", counted)
  return applied


def _assert_same_output(actual, expected, label: str) -> None:
  """Assert bit equality between a cached forward and the stock forward.

  :param actual: Output returned by the cached transformer.
  :param expected: Output returned by the stock transformer.
  :param label: Message prefix naming the pass that produced the outputs.
  """

  if isinstance(expected, torch.Tensor):
    assert torch.equal(actual, expected), f"{label}: tensor differs from the stock forward"
    return
  if isinstance(expected, (list, tuple)):
    assert len(actual) == len(expected), f"{label}: output arity differs from the stock forward"
    for index, (got, want) in enumerate(zip(actual, expected)):
      _assert_same_output(got, want, f"{label} [{index}]")
    return
  for key, want in expected.items():
    _assert_same_output(actual[key], want, f"{label}.{key}")


def _state_snapshot(transformer) -> dict:
  """Return a detached copy of the transformer's `state_dict`.

  :param transformer: Model to snapshot.
  :returns: Mapping of parameter name to a cloned tensor.
  """

  return {name: value.clone() for name, value in transformer.state_dict().items()}


def _assert_state_unchanged(transformer, snapshot: dict) -> None:
  """Assert that enabling the cache neither added, dropped nor rewrote any parameter.

  :param transformer: Cached transformer.
  :param snapshot: Copy taken before the cache was enabled.
  """

  state = transformer.state_dict()
  assert set(state) == set(snapshot), "cache v2 changed the state_dict keys"
  for name, value in snapshot.items():
    assert torch.equal(state[name], value), f"cache v2 rewrote the parameter '{name}'"


class _StepPipeline(DiffusionPipeline):
  """Minimal pipeline stub: the class name picks the registry adapter, `__call__` is the loop.

  A real pipeline owns the cache context and drives one transformer forward per denoising pass, so
  the stub does exactly that and records the scheduler counters between passes. The prefix of the
  class name is what `BlockAdapterRegister` matches, hence one subclass per family.
  """

  def __init__(self, transformer):
    self.transformer = transformer
    self.pass_stats = []

  def __call__(self, steps, true_cfg_scale: float = 1.0):
    """Run one transformer forward per recorded pass.

    :param steps: Forward kwargs of each pass, in denoising order.
    :param true_cfg_scale: Sampling default the Qwen-Image 2.1 adapter reads from this signature to
        decide whether a step runs one or two forwards; unused by the stub itself.
    :returns: The output of every pass.
    """

    self.pass_stats.clear()
    outputs = []
    for step in steps:
      outputs.append(self.transformer(**step))
      self.pass_stats.append(_scheduling(self.transformer))
    return outputs


def _scheduling(transformer) -> dict:
  """Snapshot the coordinator counters and the step counters of one pass.

  :param transformer: Cached transformer driven by the pass that just finished.
  :returns: Scheduling counters, or an empty mapping while the cache is not installed.
  """

  installer = getattr(transformer, "_cache_dit_v2_installer", None)
  if installer is None:
    return {}
  context = _context(transformer)
  return {
    **installer.coordinators[0].stats(),
    "transformer_steps": context.transformer_executed_steps,
    "steps": context.get_current_step(),
    "cached": list(context.get_cached_steps()),
    "cfg_cached": list(context.get_cfg_cached_steps()),
  }


def _delta(pipe, index: int, name: str) -> int:
  """Return how much an integer counter advanced during pass `index`.

  :param pipe: Stub pipeline that recorded the passes.
  :param index: Zero-based pass index.
  :param name: Counter name reported by `BlockCoordinator.stats`.
  :returns: The difference against the previous pass, or the absolute value for pass 0.
  """

  current = pipe.pass_stats[index][name]
  return current if index == 0 else current - pipe.pass_stats[index - 1][name]


class QwenImageControlNetCachePipeline(_StepPipeline):
  pass


class QwenImage21CachePipeline(_StepPipeline):
  pass


class WanVACECachePipeline(_StepPipeline):
  pass


class WanAnimate2CachePipeline(_StepPipeline):
  """Wan-Animate-2 stub: the base checkpoint guides with two conditions per step."""

  def __init__(self, transformer):
    super().__init__(transformer)
    self.guider = types.SimpleNamespace(num_conditions=2)


class LTX2CachePipeline(_StepPipeline):
  pass


class EchoCachePipeline(_StepPipeline):
  pass


def _qwen_controlnet() -> QwenImageTransformer2DModel:
  """Build a 2-layer Qwen-Image transformer, the backbone of the ControlNet pipeline.

  :returns: A tiny transformer in eval mode.
  """

  return QwenImageTransformer2DModel(
    patch_size=2,
    in_channels=4,
    out_channels=4,
    num_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=16,
    axes_dims_rope=(2, 2, 4),
  ).eval()


def _qwen_controlnet_steps() -> list:
  """Build the two-control-sample passes of the ControlNet family.

  :returns: Two forward kwargs dictionaries, one denoising pass each.
  """

  generator = _generator()
  base = dict(
    hidden_states=torch.randn(1, 16, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, 5, 16, generator=generator),
    img_shapes=[[(1, 4, 4)]],
  )
  # ControlNet residuals are added to the block output stream, i.e. in the inner-dim space.
  samples = [torch.randn(1, 16, 16, generator=generator) * 0.1 for _ in range(2)]
  return [
    dict(base,
         timestep=torch.tensor([1.0 - 0.1 * step]),
         controlnet_block_samples=samples,
         return_dict=False) for step in range(2)
  ]


def _qwen_image21() -> QwenImage21Transformer2DModel:
  """Build a 2-layer Qwen-Image 2.1 transformer with its prefix-KV support enabled.

  :returns: A tiny transformer in eval mode.
  """

  return QwenImage21Transformer2DModel(
    in_channels=4,
    context_in_dim=16,
    num_layers=2,
    num_attention_heads=2,
    attention_head_dim=8,
    axes_dims_rope=(2, 2, 4),
    mlp_ratio=2,
  ).eval()


def _qwen_image21_batch() -> dict:
  """Build the Qwen-Image 2.1 forward inputs shared by every pass.

  Mirrors the fixture of `test_qwenimage21_adapter.py`: 5 text slots, a 2x2 VLM image block and a
  packed 8x8 latent target.

  :returns: Forward kwargs without `timestep` and the KV-cache arguments.
  """

  generator = _generator()
  text_len, grid = 5, 8
  img_mask = torch.zeros(1, text_len + grid * grid // 4, dtype=torch.bool)
  img_mask[:, text_len:] = True
  return dict(
    hidden_states=torch.randn(1, grid * grid, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, text_len, 16, generator=generator),
    img_shapes=[[(1, grid, grid)]],
    img_mask=img_mask,
    return_dict=False,
  )


def _qwen_image21_steps() -> list:
  """Build the prefix-KV extract pass followed by the pass that consumes it.

  Both passes share one cache object, because cache v2 refuses to reuse residuals across two
  different prefix-KV states.

  :returns: Two forward kwargs dictionaries with a shared `QwenImage21KVCache`.
  """

  base = _qwen_image21_batch()
  # One cache slot per transformer block.
  kv_cache = QwenImage21KVCache(2)
  return [
    dict(base, timestep=torch.tensor([1.0]), kv_cache=kv_cache, kv_cache_mode="extract"),
    dict(base, timestep=torch.tensor([0.9]), kv_cache=kv_cache, kv_cache_mode="cached"),
  ]


def _wan_vace() -> WanVACETransformer3DModel:
  """Build a 3-layer Wan-VACE transformer with two VACE layers.

  :returns: A tiny transformer in eval mode.
  """

  return WanVACETransformer3DModel(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=8,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=8,
    ffn_dim=16,
    num_layers=3,
    vace_layers=[0, 2],
    vace_in_channels=8,
  ).eval()


def _wan_vace_steps() -> list:
  """Build two Wan-VACE passes that both carry a control hint.

  :returns: Two forward kwargs dictionaries, one denoising pass each.
  """

  generator = _generator()
  base = dict(
    hidden_states=torch.randn(1, 4, 1, 4, 4, generator=generator),
    control_hidden_states=torch.randn(1, 8, 1, 4, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, 4, 16, generator=generator),
    return_dict=False,
  )
  return [dict(base, timestep=torch.tensor([1.0 - 0.1 * step])) for step in range(2)]


def _wan_animate_2() -> WanAnimate2Transformer3DModel:
  """Build a 12-layer Wan-Animate-2 transformer, i.e. past the unconditional skip layer.

  :returns: A tiny transformer in eval mode.
  """

  return WanAnimate2Transformer3DModel(
    patch_size=(1, 2, 2),
    in_dim=16 + 20,
    out_dim=16,
    dim=64,
    ffn_dim=128,
    freq_dim=32,
    text_dim=16,
    text_len=8,
    num_heads=4,
    num_layers=12,
    use_img_emb=False,
  ).eval()


_ANIMATE2_NUM_BLOCKS = 12
_ANIMATE2_GRID = 4


def _wan_animate_2_kv_cache() -> WanAnimate2KVCache:
  """Build the per-layer reference K/V cache the Wan-Animate-2 loop fills and reads.

  :returns: An empty cache with one slot per block.
  """

  return WanAnimate2KVCache(_ANIMATE2_NUM_BLOCKS)


def _wan_animate_2_latents(generator) -> dict:
  """Build the driving-clip and generation latents of one Wan-Animate-2 pass.

  :param generator: Deterministic input generator.
  :returns: Forward kwargs without `timestep` and the KV-cache arguments.
  """

  grid = _ANIMATE2_GRID
  return dict(
    hidden_states=[torch.randn(16, 1, 2 * grid, 2 * grid, generator=generator)],
    condition_latents=[torch.randn(20, 1, 2 * grid, 2 * grid, generator=generator)],
    encoder_hidden_states=[torch.randn(4, 16, generator=generator)],
  )


def _wan_animate_2_extract(kv_cache, latents, grid_sizes) -> dict:
  """Build the reference pass that populates the per-layer K/V cache.

  :param kv_cache: Cache the pass writes into.
  :param latents: Reference latents of the segment.
  :param grid_sizes: Patch grid of the reference latents.
  :returns: Forward kwargs of a `kv_cache_mode="extract"` pass.
  """

  return dict(
    latents,
    timestep=torch.tensor([1.0]),
    kv_cache=kv_cache,
    kv_cache_mode="extract",
    seq_len=_ANIMATE2_GRID * _ANIMATE2_GRID,
    offset_grid_sizes=grid_sizes,
    return_dict=False,
  )


def _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion: bool) -> dict:
  """Build a sampled pass that decodes against the reference K/V cache.

  :param kv_cache: Cache the reference pass filled.
  :param latents: Latents of the sampled segment.
  :param grid_sizes: Patch grid of the reference latents.
  :param is_uncondtion: Whether this is the unconditional branch of classifier-free guidance.
  :returns: Forward kwargs of a `kv_cache_mode="cached"` pass.
  """

  grid = _ANIMATE2_GRID
  return dict(
    latents,
    timestep=torch.tensor([0.5]),
    kv_cache=kv_cache,
    kv_cache_mode="cached",
    seq_len=grid * grid,
    reference_grid_sizes=grid_sizes,
    origin_len=1,
    origin_area=[8 * 2 * grid, 8 * 2 * grid],
    is_uncondtion=is_uncondtion,
    return_dict=False,
  )


def _wan_animate_2_steps() -> list:
  """Build a reference pass followed by one sampled pass.

  :returns: Two forward kwargs dictionaries with their own K/V cache.
  """

  generator = _generator()
  kv_cache = _wan_animate_2_kv_cache()
  latents = _wan_animate_2_latents(generator)
  grid_sizes = torch.tensor([[1, _ANIMATE2_GRID, _ANIMATE2_GRID]], dtype=torch.long)
  return [
    _wan_animate_2_extract(kv_cache, latents, grid_sizes),
    _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=False),
  ]


def _ltx2() -> LTX2VideoTransformer3DModel:
  """Build a 2-layer LTX-2 audiovisual transformer.

  `cross_attention_dim` equals the video inner dim and `audio_cross_attention_dim` the audio inner
  dim, which is what the a2v/v2a cross-attention heads and their rotary embeddings expect.

  :returns: A tiny transformer in eval mode.
  """

  return LTX2VideoTransformer3DModel(
    in_channels=4,
    out_channels=4,
    num_attention_heads=2,
    attention_head_dim=8,
    cross_attention_dim=16,
    caption_channels=8,
    audio_in_channels=4,
    audio_out_channels=4,
    audio_num_attention_heads=2,
    audio_attention_head_dim=4,
    audio_cross_attention_dim=8,
    num_layers=2,
  ).eval()


def _ltx2_batch() -> dict:
  """Build the audiovisual forward inputs shared by every LTX-2 pass.

  The token counts follow from `num_frames=2, height=2, width=2` and `audio_num_frames=2` with a
  patch size of one.

  :returns: Forward kwargs without `timestep` and the auxiliary switches.
  """

  generator = _generator()
  batch, text_len = 1, 5
  return dict(
    hidden_states=torch.randn(batch, 8, 4, generator=generator),
    audio_hidden_states=torch.randn(batch, 2, 4, generator=generator),
    encoder_hidden_states=torch.randn(batch, text_len, 8, generator=generator),
    audio_encoder_hidden_states=torch.randn(batch, text_len, 8, generator=generator),
    num_frames=2,
    height=2,
    width=2,
    audio_num_frames=2,
    return_dict=False,
  )


def _ltx2_steps() -> list:
  """Build two plain LTX-2 passes with a falling timestep.

  :returns: Two forward kwargs dictionaries, one denoising pass each.
  """

  base = _ltx2_batch()
  return [
    dict(base,
         timestep=torch.full((1, 8), 1.0 - 0.1 * step),
         audio_timestep=torch.tensor([1.0 - 0.1 * step])) for step in range(2)
  ]


class _Family:
  """Describe one registry family: how to build it, drive it and what its adapter must declare."""

  def __init__(self,
               build,
               pipeline,
               steps,
               functor,
               pattern,
               blocks_attr,
               num_blocks,
               contract,
               overrides=None,
               rewrites_forward=False):
    self.build = build
    self.pipeline = pipeline
    self.steps = steps
    self.functor = functor
    self.pattern = pattern
    self.blocks_attr = blocks_attr
    self.num_blocks = num_blocks
    self.contract = contract
    self.overrides = overrides or {}
    self.rewrites_forward = rewrites_forward


_FAMILIES = {
  "qwen_image_controlnet":
  _Family(
    build=_qwen_controlnet,
    pipeline=QwenImageControlNetCachePipeline,
    steps=_qwen_controlnet_steps,
    functor=QwenImageControlNetPatchFunctor,
    pattern=ForwardPattern.Pattern_1,
    blocks_attr="transformer_blocks",
    num_blocks=2,
    contract={
      "force_compute_inputs": {"controlnet_block_samples", "controlnet_single_block_samples"},
    },
  ),
  "qwen_image21":
  _Family(
    build=_qwen_image21,
    pipeline=QwenImage21CachePipeline,
    steps=_qwen_image21_steps,
    functor=QwenImage21PatchFunctor,
    pattern=ForwardPattern.Pattern_3,
    blocks_attr="transformer_blocks",
    num_blocks=2,
    contract={"hidden_name": "hidden_states"},
  ),
  "wan_vace":
  _Family(
    build=_wan_vace,
    pipeline=WanVACECachePipeline,
    steps=_wan_vace_steps,
    functor=WanVACEPatchFunctor,
    pattern=ForwardPattern.Pattern_2,
    blocks_attr="blocks",
    num_blocks=3,
    contract={
      "hidden_name": "hidden_states",
      "force_compute_inputs": frozenset(),
    },
    overrides={"enable_separate_cfg": True},
    rewrites_forward=True,
  ),
  "wan_animate2":
  _Family(
    build=_wan_animate_2,
    pipeline=WanAnimate2CachePipeline,
    steps=_wan_animate_2_steps,
    functor=WanAnimate2PatchFunctor,
    pattern=ForwardPattern.Pattern_3,
    blocks_attr="blocks",
    num_blocks=_ANIMATE2_NUM_BLOCKS,
    contract={
      "encoder_name": None,
      "allow_conditional_skips": True,
      "allowed_kv_modes": {"extract", "cached"},
      "force_compute_kv_modes": {"extract"},
      "auxiliary_kv_modes": {"extract"},
    },
    overrides={"enable_separate_cfg": True},
    rewrites_forward=True,
  ),
  "ltx2":
  _Family(
    build=_ltx2,
    pipeline=LTX2CachePipeline,
    steps=_ltx2_steps,
    functor=LTX2PatchFunctor,
    pattern=ForwardPattern.Pattern_0,
    blocks_attr="transformer_blocks",
    num_blocks=2,
    contract={
      "encoder_name": "audio_hidden_states",
      # Both conditioning tensors are bound once per forward by the stock loop, so their object
      # identity has to survive every block call.
      "readonly_names": frozenset({"encoder_hidden_states", "audio_encoder_hidden_states"}),
      "auxiliary_inputs":
      {"isolate_modalities", "spatio_temporal_guidance_blocks", "perturbation_mask"},
      "auxiliary_geometry_inputs": {"video_coords"},
    },
  ),
  "echo":
  _Family(
    build=_ltx2,
    pipeline=EchoCachePipeline,
    steps=_ltx2_steps,
    functor=LTX2PatchFunctor,
    pattern=ForwardPattern.Pattern_0,
    blocks_attr="transformer_blocks",
    num_blocks=2,
    contract={
      "encoder_name": "audio_hidden_states",
      "readonly_names": frozenset({"encoder_hidden_states", "audio_encoder_hidden_states"}),
    },
  ),
}


def _build(family: _Family):
  """Build one family member from the weights every comparison starts from.

  :param family: Family description.
  :returns: A freshly initialised transformer in eval mode.
  """

  torch.manual_seed(_WEIGHT_SEED)
  return family.build()


def _install(family: _Family, cache_config: DBCacheConfig):
  """Build one family member, resolve its registry adapter and enable the cache on it.

  :param family: Family description.
  :param cache_config: Policy handed to `enable_cache`.
  :returns: The cached transformer and the registry adapter installed on it.
  """

  transformer = _build(family)
  adapter = BlockAdapterRegister.get_adapter(family.pipeline(transformer))
  assert adapter is not None, f"{family.pipeline.__name__} has no registry adapter"
  cache_dit.enable_cache(adapter, cache_config=cache_config)
  return transformer, adapter


@pytest.mark.parametrize("family_name", list(_FAMILIES))
def test_v2_keeps_the_stock_contract_and_matches_stock_with_mc_0(family_name, monkeypatch):
  """With `mc=0` nothing may be skipped, and the functor must never run in v2."""
  family = _FAMILIES[family_name]
  stock = _build(family)
  transformer = _build(family)
  forward_before = transformer.forward
  state_before = _state_snapshot(transformer)

  adapter = BlockAdapterRegister.get_adapter(family.pipeline(transformer))
  assert adapter is not None, f"{family.pipeline.__name__} has no registry adapter"
  assert adapter.forward_pattern == family.pattern
  assert adapter.blocks is getattr(transformer, family.blocks_attr)
  assert len(adapter.blocks) == family.num_blocks
  assert isinstance(adapter.patch_functor, family.functor)
  for attribute, expected in family.contract.items():
    declared = getattr(adapter.v2_contract, attribute)
    assert declared == expected, (
      f"{family_name} declares an unexpected v2_contract.{attribute}: {declared!r}")

  applied = _count_functor_apply(monkeypatch, family.functor)
  cache_dit.enable_cache(adapter, cache_config=_config(max_cached_steps=0, **family.overrides))
  try:
    assert applied == [], "cache v2 applied the family PatchFunctor"
    assert not hasattr(transformer, "_is_patched"), "cache v2 marked the transformer as patched"
    if not family.rewrites_forward:
      assert transformer.forward == forward_before, "cache v2 rewrote transformer.forward"
    surface = adapter.v2_contract.normalized_surface
    if surface.surface_id != "stock":
      assert transformer._cache_dit_normalization.surface_id == surface.surface_id
    _assert_state_unchanged(transformer, state_before)

    pipe = adapter.pipe
    stock_steps = family.steps()
    cached_steps = family.steps()
    with torch.no_grad():
      expected = [stock(**step) for step in stock_steps]
      actual = pipe(cached_steps)
    for index, (got, want) in enumerate(zip(actual, expected)):
      _assert_same_output(got, want, f"{family_name} pass {index}")

    coordinator = _coordinator(transformer)
    assert coordinator.total_dispatch_calls == len(cached_steps) * family.num_blocks
    assert coordinator.total_compute_calls == len(cached_steps) * family.num_blocks
    assert coordinator.total_apply_cache_calls == 0
    assert _context(transformer).get_cached_steps() == []
  finally:
    cache_dit.disable_cache(adapter)
  assert applied == [], "releasing the cache applied the family PatchFunctor"


@pytest.mark.parametrize("family_name", list(_FAMILIES))
def test_v1_still_applies_the_patch_functor(family_name, monkeypatch):
  """Mode v1 keeps its forward rewrite, so the functor gate must be v2-only."""
  family = _FAMILIES[family_name]
  transformer = _build(family)
  forward_before = transformer.forward
  state_keys = set(transformer.state_dict())
  adapter = BlockAdapterRegister.get_adapter(family.pipeline(transformer))
  applied = _count_functor_apply(monkeypatch, family.functor)

  cache_dit.enable_cache(adapter, cache_config=_config(mode="v1", **family.overrides))
  try:
    assert applied == [transformer], "mode v1 stopped applying the family PatchFunctor"
    assert getattr(transformer, "_is_patched", False), "mode v1 no longer marks the transformer"
    assert transformer.forward != forward_before, "mode v1 no longer rewrites transformer.forward"
    assert set(transformer.state_dict()) == state_keys, "the functor re-registered the blocks"
  finally:
    cache_dit.disable_cache(adapter)


def test_qwen_controlnet_control_samples_force_only_and_plain_passes_hit():
  """ControlNet residuals live outside the block call, so every hinted pass must compute.

  A hinted pass has to reproduce the stock ControlNet output, which only proves something because
  the same latents and weights without the residuals produce a different sample.
  """
  family = _FAMILIES["qwen_image_controlnet"]
  stock = _build(family)
  transformer, adapter = _install(family, _config(max_cached_steps=-1))
  try:
    generator = _generator()
    base = dict(
      hidden_states=torch.randn(1, 16, 4, generator=generator),
      encoder_hidden_states=torch.randn(1, 5, 16, generator=generator),
      img_shapes=[[(1, 4, 4)]],
    )
    samples = [torch.randn(1, 16, 16, generator=generator) * 0.1 for _ in range(2)]
    forced = [
      dict(base, timestep=torch.tensor([t]), controlnet_block_samples=samples, return_dict=False)
      for t in (1.0, 0.9)
    ]
    plain = [dict(base, timestep=torch.tensor([t]), return_dict=False) for t in (0.8, 0.7, 0.6)]
    steps = forced + plain
    # The stub pipeline and the stock forward consume the same kwargs, so each side gets its own
    # copy: the residual list is a plain Python list and must not be shared across the two runs.
    pipe = adapter.pipe
    with torch.no_grad():
      outputs = pipe(copy.deepcopy(steps))
      expected = [stock(**copy.deepcopy(step)) for step in steps]
      without_hint = stock(
        **copy.deepcopy(dict(base, timestep=torch.tensor([1.0]), return_dict=False)))

    # The residuals actually reach the output, so matching the stock forward means something.
    assert not torch.allclose(outputs[0][0], without_hint[0],
                              atol=1e-2), ("the ControlNet residuals do not reach the output")

    # Every hinted pass runs the whole stack and reproduces the stock ControlNet output.
    for index in range(2):
      _assert_same_output(outputs[index], expected[index], f"hinted pass {index}")
      assert _delta(pipe, index, "compute_blocks") == family.num_blocks
      assert _delta(pipe, index, "dispatch_blocks") == family.num_blocks
      assert _delta(pipe, index, "forced_compute_passes") == 1
      assert pipe.pass_stats[index]["cached"] == []

    # Dropping the samples makes the pass cacheable again: the first plain pass recomputes because
    # the hinted passes cleared the residual history, the next two reuse it.
    assert _delta(pipe, 2, "compute_blocks") == family.num_blocks
    assert _delta(pipe, 2, "forced_compute_passes") == 0
    assert pipe.pass_stats[2]["cached"] == []
    _assert_same_output(outputs[2], expected[2], "first plain pass")
    assert _delta(pipe, 3, "compute_blocks") == 1
    assert _delta(pipe, 3, "dispatch_blocks") == family.num_blocks
    assert pipe.pass_stats[3]["cached"] == [3]
    assert _delta(pipe, 4, "compute_blocks") == 1
    assert pipe.pass_stats[4]["cached"] == [3, 4]
    assert _coordinator(transformer).total_apply_cache_calls == 2
    assert _coordinator(transformer).total_forced_compute_passes == 2
  finally:
    cache_dit.disable_cache(adapter)


def test_qwen_image21_prefix_kv_extract_and_first_cached_pass_compute_fully():
  """The prefix-KV extract and the pass that consumes it must both run every block."""
  family = _FAMILIES["qwen_image21"]
  transformer, adapter = _install(family, _config(max_cached_steps=-1))
  try:
    base = _qwen_image21_batch()
    kv_cache = QwenImage21KVCache(family.num_blocks)
    steps = [dict(base, timestep=torch.tensor([1.0]), kv_cache=kv_cache, kv_cache_mode="extract")]
    steps += [
      dict(base,
           timestep=torch.tensor([0.9 - 0.1 * index]),
           kv_cache=kv_cache,
           kv_cache_mode="cached") for index in range(3)
    ]
    pipe = adapter.pipe
    with torch.no_grad():
      pipe(steps)

    assert _delta(pipe, 0, "compute_blocks") == family.num_blocks
    assert _delta(pipe, 0, "forced_compute_passes") == 1
    assert _delta(pipe, 1, "compute_blocks") == family.num_blocks
    assert _delta(pipe, 1, "forced_compute_passes") == 1
    assert pipe.pass_stats[1]["cached"] == []
    assert _delta(pipe, 2, "compute_blocks") == 1
    assert pipe.pass_stats[2]["cached"] == [2]
    assert _delta(pipe, 3, "compute_blocks") == 1
    assert pipe.pass_stats[3]["cached"] == [2, 3]

    coordinator = _coordinator(transformer)
    assert coordinator.total_compute_calls == 2 * family.num_blocks + 2
    assert coordinator.total_apply_cache_calls == 2
    assert coordinator.total_forced_compute_passes == 2
  finally:
    cache_dit.disable_cache(adapter)


def test_qwen_image21_extract_fills_every_layer_and_cached_passes_keep_the_prefix():
  """The extract pass must write one prefix entry per block, and decoding must only read it.

  Cache v2 never rewrites the block loop, so each block receives its own `index_block` and fills
  its own slot of `QwenImage21KVCache`; a single-element wrapper would make every layer store
  layer 0's text prefix. The `kv_cache_mode="cached"` passes run attention against that prefix, so
  they must neither reseed nor reallocate it.
  """
  family = _FAMILIES["qwen_image21"]
  stock = _build(family)
  transformer, adapter = _install(family, _config(max_cached_steps=-1))
  try:
    base = _qwen_image21_batch()
    text_len = base["encoder_hidden_states"].shape[1]
    kv_cache = QwenImage21KVCache(family.num_blocks)
    extract = dict(base, timestep=torch.tensor([1.0]), kv_cache=kv_cache, kv_cache_mode="extract")
    decode = [
      dict(base,
           timestep=torch.tensor([0.9 - 0.1 * index]),
           kv_cache=kv_cache,
           kv_cache_mode="cached") for index in range(2)
    ]

    # Same weights and inputs through the stock loop: what every layer is supposed to hold.
    reference = QwenImage21KVCache(family.num_blocks)
    with torch.no_grad():
      stock(**dict(extract, kv_cache=reference))
      adapter.pipe([extract])

    prefixes = []
    for index in range(family.num_blocks):
      layer, want = kv_cache.get_layer(index), reference.get_layer(index)
      assert layer.k is not None and layer.v is not None, f"block {index} left its prefix KV empty"
      assert tuple(layer.k.shape) == tuple(
        want.k.shape), f"block {index} stored a mis-shaped prefix K"
      assert tuple(layer.v.shape) == tuple(
        want.v.shape), f"block {index} stored a mis-shaped prefix V"
      # The extracted prefix is the text part of the joint sequence, one entry per block.
      assert layer.k.shape[1] == text_len
      assert layer.k.abs().sum() > 0 and layer.v.abs().sum(
      ) > 0, f"block {index} stored a zero prefix"
      assert torch.equal(layer.k,
                         want.k), f"block {index} stored a prefix K that differs from stock"
      assert torch.equal(layer.v,
                         want.v), f"block {index} stored a prefix V that differs from stock"
      prefixes.append((layer.k, layer.k.clone(), layer.v, layer.v.clone()))
    assert not torch.equal(prefixes[0][1],
                           prefixes[-1][1]), ("every block stored layer 0's text prefix")

    with torch.no_grad():
      adapter.pipe(decode)
    for index in range(family.num_blocks):
      layer = kv_cache.get_layer(index)
      assert layer.k is prefixes[index][0], f"cached pass reallocated the prefix K of block {index}"
      assert layer.v is prefixes[index][2], f"cached pass reallocated the prefix V of block {index}"
      assert torch.equal(layer.k,
                         prefixes[index][1]), f"cached pass rewrote the prefix K of block {index}"
      assert torch.equal(layer.v,
                         prefixes[index][3]), f"cached pass rewrote the prefix V of block {index}"
  finally:
    cache_dit.disable_cache(adapter)


def test_qwen_image21_rejects_a_kv_cache_swap_without_a_new_extract():
  """A different `kv_cache` object denotes another prefix-KV state, so it must be refused."""
  family = _FAMILIES["qwen_image21"]
  transformer, adapter = _install(family, _config(max_cached_steps=-1))
  try:
    base = _qwen_image21_batch()
    kv_cache = QwenImage21KVCache(family.num_blocks)
    extract = dict(base, timestep=torch.tensor([1.0]), kv_cache=kv_cache, kv_cache_mode="extract")
    cached = dict(base, timestep=torch.tensor([0.9]), kv_cache=kv_cache, kv_cache_mode="cached")
    swapped = dict(cached, kv_cache=QwenImage21KVCache(family.num_blocks))
    with pytest.raises(RuntimeError, match="kv_cache object changed without a new extract pass"):
      with torch.no_grad():
        adapter.pipe([extract, cached, swapped])
  finally:
    cache_dit.disable_cache(adapter)


def _assert_close_output(actual, expected, label: str, atol: float = _HIT_ATOL) -> None:
  if isinstance(expected, torch.Tensor):
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=atol, msg=label)
    return
  if isinstance(expected, (list, tuple)):
    assert len(actual) == len(expected), f"{label}: output arity differs"
    for index, (got, want) in enumerate(zip(actual, expected)):
      _assert_close_output(got, want, f"{label} [{index}]", atol)
    return
  for key, want in expected.items():
    _assert_close_output(actual[key], want, f"{label}.{key}", atol)


def test_wan_vace_control_hints_hit_with_indexed_injection():
  """Indexed VACE hints keep cache hits safe and never leave the force-compute contract."""
  family = _FAMILIES["wan_vace"]
  stock = _build(family)
  transformer, adapter = _install(family, _config(max_cached_steps=-1, **family.overrides))
  try:
    assert adapter.v2_contract.normalized_surface.surface_id == "wan_vace.v2"
    assert adapter.v2_contract.force_compute_inputs == frozenset()
    base_step = _wan_vace_steps()[0]
    steps = [copy.deepcopy(base_step) for _ in range(4)]
    pipe = adapter.pipe
    with torch.no_grad():
      outputs = pipe(copy.deepcopy(steps))
      expected = [stock(**copy.deepcopy(step)) for step in steps]
      zero_hint = stock(**copy.deepcopy(
        dict(base_step, control_hidden_states=torch.zeros_like(
          base_step["control_hidden_states"]))))

    assert not torch.allclose(outputs[0][0], zero_hint[0],
                              atol=1e-2), ("the VACE control hints do not reach the output")
    _assert_same_output(outputs[0], expected[0], "compute pass")
    for index in range(1, len(steps)):
      _assert_close_output(outputs[index], expected[index], f"cached pass {index}")

    stats = _coordinator(transformer).stats()
    assert stats["cached_steps"] > 0
    assert stats["compute_blocks"] < stats["dispatch_blocks"]
    assert stats["forced_compute_passes"] == 0
    assert pipe.pass_stats[0]["cached"] == []
    assert any(stat["cached"] for stat in pipe.pass_stats[1:])
  finally:
    cache_dit.disable_cache(adapter)


def test_wan_animate2_extract_is_auxiliary_and_cached_passes_hit():
  """The reference pass fills every layer without advancing the step, the sampled passes hit."""
  family = _FAMILIES["wan_animate2"]
  transformer, adapter = _install(family, _config(max_cached_steps=-1, **family.overrides))
  assert adapter.has_separate_cfg is True, "the two-condition guider must drive separate CFG"
  try:
    generator = _generator()
    kv_cache = _wan_animate_2_kv_cache()
    grid_sizes = torch.tensor([[1, _ANIMATE2_GRID, _ANIMATE2_GRID]], dtype=torch.long)
    latents = _wan_animate_2_latents(generator)
    extract = _wan_animate_2_extract(kv_cache, latents, grid_sizes)
    cond = _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=False)
    uncond = _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=True)
    second_latents = _wan_animate_2_latents(generator)
    second_extract = _wan_animate_2_extract(kv_cache, second_latents, grid_sizes)
    steps = [extract, cond, uncond, cond, uncond, second_extract, cond]
    pipe = adapter.pipe
    with torch.no_grad():
      pipe(steps)

    blocks = family.num_blocks
    # The reference pass computes every layer and leaves the sampled step counter untouched.
    assert _delta(pipe, 0, "compute_blocks") == blocks
    assert _delta(pipe, 0, "dispatch_blocks") == blocks
    assert _delta(pipe, 0, "forced_compute_passes") == 1
    assert pipe.pass_stats[0]["transformer_steps"] == 0
    assert pipe.pass_stats[0]["cached"] == []

    # The first sampled pass has to consume the fresh cache, so it computes as well.
    assert _delta(pipe, 1, "compute_blocks") == blocks
    assert _delta(pipe, 1, "forced_compute_passes") == 1
    assert pipe.pass_stats[1]["transformer_steps"] == 1
    assert pipe.pass_stats[1]["cached"] == []

    # The unconditional branch skips layer 9, and that skip keeps its own stable probe signature.
    assert _delta(pipe, 2, "dispatch_blocks") == blocks - 1
    assert _delta(pipe, 2, "compute_blocks") == blocks - 1
    assert _delta(pipe, 2, "forced_compute_passes") == 0
    assert pipe.pass_stats[2]["transformer_steps"] == 2

    # Both branches now hit, each one against the residual history of its own CFG branch.
    assert _delta(pipe, 3, "compute_blocks") == 1
    assert pipe.pass_stats[3]["cached"] == [1]
    assert _delta(pipe, 4, "compute_blocks") == 1
    assert _delta(pipe, 4, "dispatch_blocks") == blocks - 1
    assert pipe.pass_stats[4]["cached"] == [1]
    assert pipe.pass_stats[4]["cfg_cached"] == [1]

    # A second reference segment must not reuse the previous segment's residuals: the extract pass
    # clears them, keeps the step counter and makes the following sampled pass compute again.
    assert _delta(pipe, 5, "compute_blocks") == blocks
    assert _delta(pipe, 5, "forced_compute_passes") == 1
    assert pipe.pass_stats[5]["transformer_steps"] == pipe.pass_stats[4]["transformer_steps"]
    assert pipe.pass_stats[5]["steps"] == pipe.pass_stats[4]["steps"]
    assert _delta(pipe, 6, "compute_blocks") == blocks
    assert _delta(pipe, 6, "forced_compute_passes") == 1
    assert pipe.pass_stats[6]["cached"] == pipe.pass_stats[5]["cached"]

    coordinator = _coordinator(transformer)
    assert coordinator.total_apply_cache_calls == 2
    assert coordinator.total_forced_compute_passes == 4
  finally:
    cache_dit.disable_cache(adapter)


def test_wan_animate2_extract_fills_every_layer_and_cached_passes_keep_the_prefix():
  """Every block must store its own reference K/V, and only a new reference pass may replace it.

  The reference pass is dense self-attention over the reference tokens, so a block that never runs
  (or runs with another block's slot) leaves the generation pass reading a stale or foreign prefix.
  Decoding reads the pre-RoPE projections, hence it must keep the very same tensors the reference
  pass stored; a second reference segment owns a new prefix, which is what makes the following
  residual history stale.
  """
  family = _FAMILIES["wan_animate2"]
  stock = _build(family)
  transformer, adapter = _install(family, _config(max_cached_steps=-1, **family.overrides))
  try:
    generator = _generator()
    grid_sizes = torch.tensor([[1, _ANIMATE2_GRID, _ANIMATE2_GRID]], dtype=torch.long)
    latents = _wan_animate_2_latents(generator)
    tokens = _ANIMATE2_GRID * _ANIMATE2_GRID

    # Same weights and inputs through the stock loop: what every layer is supposed to hold.
    reference = _wan_animate_2_kv_cache()
    kv_cache = _wan_animate_2_kv_cache()
    with torch.no_grad():
      stock(**_wan_animate_2_extract(reference, latents, grid_sizes))
      adapter.pipe([_wan_animate_2_extract(kv_cache, latents, grid_sizes)])

    prefixes = []
    for index in range(family.num_blocks):
      layer, want = kv_cache.get(index), reference.get(index)
      assert layer.key is not None and layer.value is not None, (
        f"block {index} left the reference KV empty")
      assert tuple(layer.key.shape) == tuple(want.key.shape), f"block {index} stored a mis-shaped K"
      assert tuple(layer.value.shape) == tuple(
        want.value.shape), f"block {index} stored a mis-shaped V"
      assert layer.key.shape[1] == tokens
      assert layer.key.abs().sum() > 0 and layer.value.abs().sum() > 0, (
        f"block {index} stored a zero reference KV")
      assert torch.equal(layer.key,
                         want.key), f"block {index} stored a reference K that differs from stock"
      assert torch.equal(
        layer.value, want.value), (f"block {index} stored a reference V that differs from stock")
      prefixes.append((layer.key, layer.key.clone(), layer.value, layer.value.clone()))
    # The unconditional branch skips layer 9 while decoding, but the reference pass fills it anyway.
    assert not torch.equal(prefixes[0][1],
                           prefixes[9][1]), "every block stored one block's reference K"

    cond = _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=False)
    uncond = _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=True)
    with torch.no_grad():
      adapter.pipe([cond, uncond])
    for index in range(family.num_blocks):
      layer = kv_cache.get(index)
      assert layer.key is prefixes[index][
        0], f"cached pass reallocated the reference K of block {index}"
      assert layer.value is prefixes[index][
        2], f"cached pass reallocated the reference V of block {index}"
      assert torch.equal(
        layer.key, prefixes[index][1]), f"cached pass rewrote the reference K of block {index}"
      assert torch.equal(
        layer.value, prefixes[index][3]), (f"cached pass rewrote the reference V of block {index}")

    # A second reference segment owns a new prefix, and it must land in every layer.
    second_latents = _wan_animate_2_latents(generator)
    second_reference = _wan_animate_2_kv_cache()
    with torch.no_grad():
      stock(**_wan_animate_2_extract(second_reference, second_latents, grid_sizes))
      adapter.pipe([_wan_animate_2_extract(kv_cache, second_latents, grid_sizes)])
    for index in range(family.num_blocks):
      layer, want = kv_cache.get(index), second_reference.get(index)
      assert layer.key is not prefixes[index][
        0], f"block {index} kept the first segment's reference K"
      assert not torch.equal(layer.key, prefixes[index][1]), (
        f"block {index} still holds the first segment's reference K")
      assert torch.equal(layer.key, want.key), f"block {index} stored a stale second-segment K"
      assert torch.equal(layer.value, want.value), f"block {index} stored a stale second-segment V"
  finally:
    cache_dit.disable_cache(adapter)


def test_wan_animate2_rejects_an_fn_probe_that_moves_across_the_skip():
  """`Fn=10` probes layer 9 on the conditional branch and layer 10 on the unconditional one."""
  family = _FAMILIES["wan_animate2"]
  transformer, adapter = _install(
    family, _config(max_cached_steps=-1, Fn_compute_blocks=10, **family.overrides))
  try:
    generator = _generator()
    kv_cache = _wan_animate_2_kv_cache()
    grid_sizes = torch.tensor([[1, _ANIMATE2_GRID, _ANIMATE2_GRID]], dtype=torch.long)
    latents = _wan_animate_2_latents(generator)
    steps = [
      _wan_animate_2_extract(kv_cache, latents, grid_sizes),
      _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=False),
      _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=True),
    ]
    with pytest.raises(RuntimeError, match="the Fn decision moved from block 9 to 10"):
      with torch.no_grad():
        adapter.pipe(steps)
  finally:
    cache_dit.disable_cache(adapter)


def test_ltx2_caches_the_audio_stream_and_treats_auxiliary_switches_as_outside_history():
  """`audio_hidden_states` is the second cached stream; STG, modality isolation and a new token
  geometry are auxiliary passes that must recompute without advancing the sampled step."""
  family = _FAMILIES["ltx2"]
  transformer, adapter = _install(family, _config(max_cached_steps=-1))
  assert adapter.v2_contract.encoder_name == "audio_hidden_states"
  # Both conditioning tensors are bound once per forward, so no block may rebuild them.
  assert adapter.v2_contract.readonly_names == frozenset(
    {"encoder_hidden_states", "audio_encoder_hidden_states"})
  try:
    base = _ltx2_batch()
    plain = [
      dict(base, timestep=torch.full((1, 8), 1.0), audio_timestep=torch.tensor([1.0]))
      for _ in range(2)
    ]
    video_coords = transformer.rope.prepare_video_coords(1, 2, 2, 2, torch.device("cpu"))
    shifted_coords = video_coords.clone()
    shifted_coords[:, 0] = shifted_coords[:, 0] + 8
    auxiliary = [
      dict(base,
           timestep=torch.full((1, 8), 0.9),
           audio_timestep=torch.tensor([0.9]),
           spatio_temporal_guidance_blocks=[0]),
      dict(base,
           timestep=torch.full((1, 8), 0.9),
           audio_timestep=torch.tensor([0.9]),
           isolate_modalities=True),
      dict(base,
           timestep=torch.full((1, 8), 0.8),
           audio_timestep=torch.tensor([0.8]),
           isolate_modalities=False,
           spatio_temporal_guidance_blocks=[]),
      dict(base,
           timestep=torch.full((1, 8), 0.7),
           audio_timestep=torch.tensor([0.7]),
           video_coords=video_coords),
      dict(base,
           timestep=torch.full((1, 8), 0.6),
           audio_timestep=torch.tensor([0.6]),
           video_coords=shifted_coords),
    ]
    pipe = adapter.pipe
    with torch.no_grad():
      outputs = pipe(plain + auxiliary)

    blocks = family.num_blocks
    # A hit with unchanged inputs replays both streams, i.e. the audio stream is cached too.
    assert _delta(pipe, 0, "compute_blocks") == blocks
    assert pipe.pass_stats[0]["cached"] == []
    assert _delta(pipe, 1, "compute_blocks") == 1
    assert pipe.pass_stats[1]["cached"] == [1]
    # Both streams are replayed from the cached residuals: the video stream differs only by float
    # rounding, and `audio_hidden_states` is the second cached stream the contract declares.
    for stream, label in ((0, "video"), (1, "audio")):
      torch.testing.assert_close(
        outputs[1][stream],
        outputs[0][stream],
        atol=_HIT_ATOL,
        rtol=0.0,
        msg=f"the LTX-2 {label} stream was not replayed from the cached residuals")

    # The two guidance switches sit outside the nominal cache history.
    assert _delta(pipe, 2, "compute_blocks") == blocks
    assert _delta(pipe, 2, "forced_compute_passes") == 1
    assert pipe.pass_stats[2]["transformer_steps"] == pipe.pass_stats[1]["transformer_steps"]
    assert _delta(pipe, 3, "compute_blocks") == blocks
    assert _delta(pipe, 3, "forced_compute_passes") == 1
    assert pipe.pass_stats[3]["transformer_steps"] == pipe.pass_stats[1]["transformer_steps"]

    # Turning both switches off is not an auxiliary pass: the ordinary cache path applies again.
    assert _delta(pipe, 4, "compute_blocks") == 1
    assert _delta(pipe, 4, "forced_compute_passes") == 0
    assert pipe.pass_stats[4]["cached"] == [1, 2]
    assert pipe.pass_stats[4]["transformer_steps"] == pipe.pass_stats[3]["transformer_steps"] + 1

    # A new video-coordinate origin denotes another token geometry: auxiliary, not a step.
    before_geometry = pipe.pass_stats[5]["transformer_steps"]
    assert _delta(pipe, 6, "compute_blocks") == blocks
    assert _delta(pipe, 6, "forced_compute_passes") == 1
    assert pipe.pass_stats[6]["transformer_steps"] == before_geometry
    assert pipe.pass_stats[6]["steps"] == pipe.pass_stats[5]["steps"]
  finally:
    cache_dit.disable_cache(adapter)


def test_echo_reuses_the_ltx2_functor_and_hits():
  """Echo decodes with the LTX-2 backbone, so it shares the adapter contract and caches the same.

  Both passes carry identical inputs, so the second one is an ordinary cache hit whose replayed
  residual has to reproduce the stock forward of exactly those inputs on both streams.
  """
  family = _FAMILIES["echo"]
  stock = _build(family)
  # `enable_cache` normalizes the adapter fields, so the declarations are read before it runs.
  transformer = _build(family)
  adapter = BlockAdapterRegister.get_adapter(family.pipeline(transformer))
  assert isinstance(adapter.patch_functor, LTX2PatchFunctor)
  assert adapter.forward_pattern == ForwardPattern.Pattern_0
  assert adapter.v2_contract.encoder_name == "audio_hidden_states"
  assert adapter.v2_contract.readonly_names == frozenset(
    {"encoder_hidden_states", "audio_encoder_hidden_states"})
  assert adapter.has_separate_cfg is False, "Echo samples without classifier-free guidance"
  cache_dit.enable_cache(adapter, cache_config=_config(max_cached_steps=-1))
  try:
    base = _ltx2_batch()
    steps = [
      dict(base, timestep=torch.full((1, 8), 1.0), audio_timestep=torch.tensor([1.0]))
      for _ in range(2)
    ]
    pipe = adapter.pipe
    with torch.no_grad():
      outputs = pipe(copy.deepcopy(steps))
      expected = [stock(**copy.deepcopy(step)) for step in steps]

    _assert_same_output(outputs[0], expected[0], "Echo compute pass")
    for stream, label in ((0, "video"), (1, "audio")):
      torch.testing.assert_close(
        outputs[1][stream],
        expected[1][stream],
        atol=_HIT_ATOL,
        rtol=0.0,
        msg=f"the Echo cache hit did not reproduce the stock {label} stream")
    assert _delta(pipe, 0, "compute_blocks") == family.num_blocks
    assert _delta(pipe, 1, "compute_blocks") == 1
    assert pipe.pass_stats[1]["cached"] == [1]
    assert _coordinator(transformer).total_apply_cache_calls == 1
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("family_name", ["qwen_image21", "wan_animate2"])
def test_v2_wraps_a_transformer_a_real_patch_functor_rewrote(family_name):
  """V2 wraps whatever block callable a parallel planner's PatchFunctor left in place.

  The planner marks the transformer parallelized when it applies its model's legacy functor, so
  this runs a real functor over the model and sets the marker a planner would set: the install has
  to succeed and the stack has to cache on the rewritten forward.
  """

  family = _FAMILIES[family_name]
  transformer = _build(family)
  family.functor().apply(transformer)
  transformer._is_parallelized = True
  assert getattr(transformer, "_is_patched", False), "the functor did not mark the transformer"

  adapter = BlockAdapterRegister.get_adapter(family.pipeline(transformer))
  cache_dit.enable_cache(adapter, cache_config=_config(max_cached_steps=-1, **family.overrides))
  try:
    pipe = adapter.pipe
    if family_name == "qwen_image21":
      base = _qwen_image21_batch()
      kv_cache = QwenImage21KVCache(family.num_blocks)
      steps = [dict(base, timestep=torch.tensor([1.0]), kv_cache=kv_cache, kv_cache_mode="extract")]
      steps += [
        dict(base,
             timestep=torch.tensor([0.9 - 0.1 * index]),
             kv_cache=kv_cache,
             kv_cache_mode="cached") for index in range(3)
      ]
    else:
      generator = _generator()
      kv_cache = _wan_animate_2_kv_cache()
      latents = _wan_animate_2_latents(generator)
      grid_sizes = torch.tensor([[1, _ANIMATE2_GRID, _ANIMATE2_GRID]], dtype=torch.long)
      steps = [_wan_animate_2_extract(kv_cache, latents, grid_sizes)]
      steps += [
        _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=False),
        _wan_animate_2_cached(kv_cache, latents, grid_sizes, is_uncondtion=True)
      ] * 2
    with torch.no_grad():
      outputs = pipe(steps)
    assert len(outputs) == len(steps)
    coordinator = _coordinator(transformer)
    assert coordinator.total_dispatch_calls == len(steps) * family.num_blocks
    assert any(stat["cached"]
               for stat in pipe.pass_stats), ("a functor-rewritten stack never hit the cache")
  finally:
    cache_dit.disable_cache(adapter)


_FLUX2_KV_TEXT_LEN = 3
_FLUX2_KV_REF_LEN = 2
_FLUX2_KV_IMG_LEN = 4
_FLUX2_KV_NUM_LAYERS = 2
_FLUX2_KV_STACKS = ("transformer_blocks", "single_transformer_blocks")


class Flux2KleinKVCachePipeline(_StepPipeline):
  """FLUX.2-Klein-KV stub: the first pass extracts the reference KV state, later passes reuse it."""

  def __call__(self, steps, true_cfg_scale: float = 1.0):
    """Run the extract pass first and hand its `Flux2KVCache` to every later pass.

    :param steps: Forward kwargs of each pass; the first pass must use `kv_cache_mode="extract"`.
    :param true_cfg_scale: Sampling default the adapters read; unused here.
    :returns: The raw output of every pass.
    """

    self.pass_stats.clear()
    outputs = []
    kv_cache = None
    for step in steps:
      kwargs = dict(step)
      if kwargs.get("kv_cache_mode") == "cached" and "kv_cache" not in kwargs:
        kwargs["kv_cache"] = kv_cache
      result = self.transformer(**kwargs)
      outputs.append(result)
      if kwargs.get("kv_cache_mode") == "extract":
        kv_cache = result[1]
      self.pass_stats.append(_scheduling(self.transformer))
    return outputs


class _Flux2KleinKVCachePipeline(Flux2KleinKVCachePipeline):
  """Renamed FLUX.2-Klein-KV stub routed to the `_Flux2Klein` registry adapter."""


def _flux2_transformer(with_kv_processors: bool) -> Flux2Transformer2DModel:
  """Build a tiny 2+2 layer FLUX.2 transformer, optionally with the KV-cache processors.

  :param with_kv_processors: Whether to install the `Flux2KV*` attention processors.
  :returns: A tiny transformer in eval mode.
  """

  torch.manual_seed(_WEIGHT_SEED)
  transformer = Flux2Transformer2DModel(
    patch_size=1,
    in_channels=4,
    out_channels=4,
    num_layers=_FLUX2_KV_NUM_LAYERS,
    num_single_layers=_FLUX2_KV_NUM_LAYERS,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=8,
    mlp_ratio=2.0,
    axes_dims_rope=(2, 2, 2, 2),
    guidance_embeds=False,
  ).eval()
  if with_kv_processors:
    for block in transformer.transformer_blocks:
      block.attn.set_processor(Flux2KVAttnProcessor())
    for block in transformer.single_transformer_blocks:
      block.attn.set_processor(Flux2KVParallelSelfAttnProcessor())
  return transformer


def _flux2_klein_kv_steps(passes: int = 4) -> list:
  """Build the extract pass followed by `passes - 1` cached passes over one input batch.

  :param passes: Total number of passes, including the extract pass.
  :returns: Forward kwargs dictionaries without `kv_cache`; the stub injects the extracted cache.
  """

  generator = _generator()
  text = torch.randn(1, _FLUX2_KV_TEXT_LEN, 8, generator=generator)
  ref = torch.randn(1, _FLUX2_KV_REF_LEN, 4, generator=generator)
  img = torch.randn(1, _FLUX2_KV_IMG_LEN, 4, generator=generator)
  img_ids = torch.zeros(_FLUX2_KV_IMG_LEN, 4)
  extract_ids = torch.cat([torch.ones(_FLUX2_KV_REF_LEN, 4), img_ids], dim=0)
  common = dict(
    encoder_hidden_states=text,
    guidance=None,
    txt_ids=torch.zeros(_FLUX2_KV_TEXT_LEN, 4),
    return_dict=False,
  )
  steps = [
    dict(common,
         hidden_states=torch.cat([ref, img], dim=1),
         img_ids=extract_ids,
         timestep=torch.tensor([1.0]),
         kv_cache_mode="extract",
         num_ref_tokens=_FLUX2_KV_REF_LEN)
  ]
  for index in range(passes - 1):
    steps.append(
      dict(common,
           hidden_states=img,
           img_ids=img_ids,
           timestep=torch.tensor([0.9 - 0.1 * index]),
           kv_cache_mode="cached"))
  return steps


def _run_flux2_klein_kv_stock(transformer, steps) -> list:
  """Drive the stock transformer through the extract→cached loop, feeding its cache forward.

  :param transformer: Uncached FLUX.2 transformer with the KV processors.
  :param steps: Forward kwargs dictionaries from `_flux2_klein_kv_steps`.
  :returns: The raw output of every pass.
  """

  outputs = []
  kv_cache = None
  for step in steps:
    kwargs = dict(step)
    if kwargs.get("kv_cache_mode") == "cached":
      kwargs["kv_cache"] = kv_cache
    result = transformer(**kwargs)
    outputs.append(result)
    if kwargs.get("kv_cache_mode") == "extract":
      kv_cache = result[1]
  return outputs


def _flux2_klein_kv_adapter(with_kv_processors: bool = True, renamed: bool = False):
  """Build a FLUX.2-Klein-KV transformer and resolve its registered block adapter.

  :param with_kv_processors: Whether the transformer carries the KV-cache processors.
  :param renamed: Whether to use the renamed pipeline stub routed to `_Flux2Klein`.
  :returns: `(transformer, adapter)`.
  """

  transformer = _flux2_transformer(with_kv_processors)
  pipeline_cls = _Flux2KleinKVCachePipeline if renamed else Flux2KleinKVCachePipeline
  adapter = BlockAdapterRegister.get_adapter(pipeline_cls(transformer))
  assert adapter is not None, f"{pipeline_cls.__name__} has no registry adapter"
  return transformer, adapter


def test_flux2_klein_kv_adapter_declares_kv_contract_and_required_v2():
  """The KV transformer declares explicit KV modes and requires cache v2; plain FLUX.2 is
  untouched."""
  _, adapter = _flux2_klein_kv_adapter()
  assert adapter.forward_pattern == [ForwardPattern.Pattern_1, ForwardPattern.Pattern_3]
  assert adapter.blocks_name == ["transformer_blocks", "single_transformer_blocks"]
  assert adapter.patch_functor is None
  assert adapter.required_cache_mode == "v2"
  contract = adapter.v2_contract
  assert contract.allowed_kv_modes == frozenset({None, "extract", "cached"})
  assert contract.force_compute_kv_modes == frozenset({"extract"})
  assert contract.auxiliary_kv_modes == frozenset()
  assert contract.force_compute_inputs == frozenset(
    {"controlnet_block_samples", "controlnet_single_block_samples"})

  _, renamed_adapter = _flux2_klein_kv_adapter(renamed=True)
  assert renamed_adapter.required_cache_mode == "v2"
  assert renamed_adapter.v2_contract.allowed_kv_modes == frozenset({None, "extract", "cached"})

  # The non-KV FLUX.2-Klein transformer shares the same adapter factory and must keep its old
  # contract: no KV modes declared and no required cache mode.
  _, plain_adapter = _flux2_klein_kv_adapter(with_kv_processors=False)
  assert plain_adapter.required_cache_mode is None
  assert plain_adapter.v2_contract.allowed_kv_modes is None
  assert plain_adapter.v2_contract.force_compute_kv_modes == frozenset()


def test_flux2_klein_kv_rejects_v1_and_defaults_to_v2():
  """Explicit v1 fails closed, an unspecified mode resolves to v2, and installed v1 conflicts."""
  transformer, adapter = _flux2_klein_kv_adapter()
  with pytest.raises(ValueError, match="requires cache mode 'v2'"):
    cache_dit.enable_cache(adapter, cache_config=_config(mode="v1"))
  assert not getattr(transformer, "_is_cached", False), "the rejected v1 install mutated the model"
  assert not hasattr(transformer, "_cache_dit_v2_installer"), "the rejected install leaked hooks"

  transformer, adapter = _flux2_klein_kv_adapter()
  config = _config(mode=None)
  cache_dit.enable_cache(adapter, cache_config=config)
  try:
    assert config.mode == "v2", "an unspecified mode must resolve to v2 for the KV model"
    assert getattr(transformer, "_cache_dit_cache_mode", None) == "v2"
    assert hasattr(transformer, "_cache_dit_v2_installer"), "v2 was not installed"
  finally:
    cache_dit.disable_cache(adapter)

  # A model already carrying a v1 installation must not let the KV adapter pick v1 either.
  transformer, adapter = _flux2_klein_kv_adapter()
  transformer._is_cached = True
  transformer._cache_dit_cache_mode = "v1"
  with pytest.raises(ValueError, match="requires cache mode 'v2'"):
    cache_dit.enable_cache(adapter, cache_config=_config(mode=None))

  # The plain FLUX.2-Klein model still defaults to the historical v1 path.
  plain, plain_adapter = _flux2_klein_kv_adapter(with_kv_processors=False)
  plain_config = _config(mode=None)
  cache_dit.enable_cache(plain_adapter, cache_config=plain_config)
  try:
    assert plain_config.mode == "v1", "non-KV FLUX.2-Klein must keep its default v1 mode"
    assert not hasattr(plain, "_cache_dit_v2_installer")
  finally:
    cache_dit.disable_cache(plain_adapter)


@pytest.mark.parametrize("target", ["pipeline", "deferred", "transformer"])
def test_flux2_klein_kv_auto_rejects_v1_before_probing(target, monkeypatch):
  """Auto discovery must reject v1 before it wraps the pipeline or probes the transformer."""
  transformer = _flux2_transformer(with_kv_processors=True)
  pipe = Flux2KleinKVCachePipeline(transformer)
  original_call = type(pipe).__call__

  def unexpected_probe(*args, **kwargs):
    pytest.fail("v1 attempted to probe a KV transformer")

  monkeypatch.setattr(cache_dit.AutoBlockAdapter, "_auto_populate", unexpected_probe)
  if target == "deferred":
    model = cache_dit.AutoBlockAdapter(pipe=pipe)
  else:
    model = transformer if target == "transformer" else pipe

  with pytest.raises(ValueError, match="requires cache mode 'v2'"):
    cache_dit.enable_cache(model, cache_config=_config(mode="v1"), auto=target != "deferred")
  assert type(pipe).__call__ is original_call
  assert not hasattr(pipe, "_cache_dit_auto_release")
  assert not getattr(transformer, "_is_cached", False)


def test_plain_flux2_auto_v1_skips_adapter_factory(monkeypatch):
  """Auto v1 must not run registered factories that may install model hooks."""
  pipe = Flux2KleinKVCachePipeline(_flux2_transformer(with_kv_processors=False))

  def unexpected_lookup(*args, **kwargs):
    pytest.fail("auto v1 invoked a registered adapter factory")

  monkeypatch.setattr(BlockAdapterRegister, "get_adapter", unexpected_lookup)
  cache_dit.enable_cache(pipe, cache_config=_config(mode="v1"), auto=True)
  cache_dit.disable_cache(pipe)


def test_flux2_klein_kv_mc_0_matches_stock_bit_exact():
  """With mc=0 the KV loop matches the stock forward bit for bit, including the extract pass."""
  stock = _flux2_transformer(with_kv_processors=True)
  transformer, adapter = _flux2_klein_kv_adapter()
  cache_dit.enable_cache(adapter, cache_config=_config(max_cached_steps=0))
  try:
    pipe = adapter.pipe
    with torch.no_grad():
      actual = pipe(_flux2_klein_kv_steps())
      expected = _run_flux2_klein_kv_stock(stock, _flux2_klein_kv_steps())

    kv_cache = actual[0][1]
    assert isinstance(kv_cache, Flux2KVCache)
    assert kv_cache.num_ref_tokens == _FLUX2_KV_REF_LEN
    for index in range(_FLUX2_KV_NUM_LAYERS):
      double_key, double_value = kv_cache.get_double(index).get()
      single_key, single_value = kv_cache.get_single(index).get()
      assert double_key.shape[1] == _FLUX2_KV_REF_LEN
      assert single_key.shape[1] == _FLUX2_KV_REF_LEN
      assert double_key.shape == double_value.shape
      assert single_key.shape == single_value.shape

    assert torch.equal(actual[0][0], expected[0][0]), "extract pass differs from the stock forward"
    for index in range(1, len(actual)):
      _assert_same_output(actual[index], expected[index], f"cached pass {index}")

    coordinator = _coordinator(transformer)
    assert coordinator.total_compute_calls == len(actual) * _FLUX2_KV_NUM_LAYERS
    assert coordinator.total_dispatch_calls == len(actual) * _FLUX2_KV_NUM_LAYERS
    assert coordinator.total_apply_cache_calls == 0
    assert _context(transformer).get_cached_steps() == []
    for index in range(len(actual)):
      assert _delta(pipe, index, "compute_blocks") == _FLUX2_KV_NUM_LAYERS
      assert pipe.pass_stats[index]["cached"] == []
  finally:
    cache_dit.disable_cache(adapter)


def test_flux2_klein_kv_extract_clears_residual_history():
  """The extract pass computes every block, advances the step, and stores no cache history."""
  transformer, adapter = _flux2_klein_kv_adapter()
  cache_dit.enable_cache(adapter, cache_config=_config(max_cached_steps=-1))
  try:
    pipe = adapter.pipe
    with torch.no_grad():
      outputs = pipe(_flux2_klein_kv_steps(passes=1))
    # The extract pass is step 0 of the sampled schedule: it advances the step counter and runs
    # every block, but its ref-token residuals must not become cache history for cached passes.
    assert _delta(pipe, 0, "compute_blocks") == _FLUX2_KV_NUM_LAYERS
    assert _delta(pipe, 0, "forced_compute_passes") == 1
    assert pipe.pass_stats[0]["cached"] == []
    assert pipe.pass_stats[0]["transformer_steps"] == 1
    manager = transformer._context_manager
    for stack, context_name in zip(_FLUX2_KV_STACKS, transformer._context_names):
      context = manager.get_context(context_name)
      assert context.get_buffer(f"{stack}_Fn_residual_buffer") is None, (
        "the extract pass stored its ref-token residual as cache history")
    assert isinstance(outputs[0][1], Flux2KVCache)
  finally:
    cache_dit.disable_cache(adapter)


def test_flux2_klein_kv_prefix_kv_schedule_and_cached_passes_hit():
  """Extract and the first cached pass compute fully; later cached passes reuse the prefix state."""
  transformer, adapter = _flux2_klein_kv_adapter()
  cache_dit.enable_cache(adapter, cache_config=_config(max_cached_steps=-1))
  try:
    pipe = adapter.pipe
    with torch.no_grad():
      pipe(_flux2_klein_kv_steps())
    assert _delta(pipe, 0, "compute_blocks") == _FLUX2_KV_NUM_LAYERS
    assert _delta(pipe, 0, "forced_compute_passes") == 1
    assert pipe.pass_stats[0]["cached"] == []
    assert _delta(pipe, 1, "compute_blocks") == _FLUX2_KV_NUM_LAYERS
    assert _delta(pipe, 1, "forced_compute_passes") == 1
    assert pipe.pass_stats[1]["cached"] == []
    assert _delta(pipe, 2, "compute_blocks") == 1
    assert pipe.pass_stats[2]["cached"] == [2]
    assert _delta(pipe, 3, "compute_blocks") == 1
    assert pipe.pass_stats[3]["cached"] == [2, 3]

    # The residual buffers kept for replay come from the img-only cached passes, never from the
    # longer extract pass (which prepends the reference tokens).
    manager = transformer._context_manager
    for stack, context_name in zip(_FLUX2_KV_STACKS, transformer._context_names):
      buffer = manager.get_context(context_name).get_buffer(f"{stack}_Fn_residual_buffer")
      expected_len = (_FLUX2_KV_IMG_LEN if stack == "transformer_blocks" else _FLUX2_KV_TEXT_LEN +
                      _FLUX2_KV_IMG_LEN)
      assert buffer is not None, f"the cached passes stored no residual history for {stack}"
      assert buffer.shape[1] == expected_len

    coordinator = _coordinator(transformer)
    assert coordinator.total_compute_calls == 2 * _FLUX2_KV_NUM_LAYERS + 2
    assert coordinator.total_apply_cache_calls == 2
    assert coordinator.total_forced_compute_passes == 2
  finally:
    cache_dit.disable_cache(adapter)


def test_flux2_klein_kv_fails_closed_on_unknown_mode_and_prefix_state_errors():
  """The KV contract rejects unknown modes and a cached pass without its matching extract."""
  transformer, adapter = _flux2_klein_kv_adapter()
  cache_dit.enable_cache(adapter, cache_config=_config(max_cached_steps=-1))
  try:
    pipe = adapter.pipe
    steps = _flux2_klein_kv_steps()
    extract = steps[0]
    unpopulated = Flux2KVCache(_FLUX2_KV_NUM_LAYERS, _FLUX2_KV_NUM_LAYERS)
    with torch.no_grad():
      with pytest.raises(RuntimeError, match="unknown kv_cache_mode"):
        pipe([dict(extract, kv_cache_mode="bogus")])
      with pytest.raises(RuntimeError, match="requires a successful extract pass"):
        pipe([dict(steps[1], kv_cache=unpopulated)])
      extract_outputs = pipe([extract])
      assert isinstance(extract_outputs[0], tuple) and len(extract_outputs[0]) == 2
      populated = extract_outputs[0][1]
      assert isinstance(populated, Flux2KVCache)
      # The stub hands the extracted cache to the first cached pass; swapping in another cache
      # object for the next cached pass must fail closed instead of reusing residuals.
      with pytest.raises(RuntimeError, match="changed without a new extract"):
        pipe([extract, steps[1], dict(steps[1], kv_cache=unpopulated)])
  finally:
    cache_dit.disable_cache(adapter)


def test_flux2_klein_kv_cli_default_images_prefer_local_checkout(monkeypatch, tmp_path):
  """The CLI entry loads the checkout's example images before falling back to the network."""
  import cache_dit.cli.models.flux3 as flux3_mod

  data_dir = tmp_path / "examples" / "data"
  (data_dir / "visualcloze").mkdir(parents=True)
  (data_dir / "edit2509_2.jpg").write_bytes(b"bear")
  (data_dir / "visualcloze" / "12265_00.jpg").write_bytes(b"cloth")
  loaded = []

  class FakeImage:

    def __init__(self, source):
      self.source = source
      self.size = None

    def resize(self, size):
      self.size = size
      return self

  def fake_load_image(source, **kwargs):
    loaded.append(source)
    return FakeImage(source)

  args = types.SimpleNamespace(
    height=64,
    width=64,
    residual_diff_threshold=0.12,
    cache_params={},
    init_distributed=False,
  )
  monkeypatch.setattr(flux3_mod, "load_image", fake_load_image)
  monkeypatch.setattr(flux3_mod, "_repo_root", lambda: str(tmp_path))
  monkeypatch.setattr(flux3_mod, "_force_use_local_data", lambda: False)
  local_adapter = flux3_mod.flux2_klein_kv_edit_model(args)
  local_paths = [str(data_dir / "edit2509_2.jpg"), str(data_dir / "visualcloze" / "12265_00.jpg")]
  assert loaded == local_paths
  assert [image.source for image in local_adapter.input_data.image] == local_paths
  assert all(image.size == (64, 64) for image in local_adapter.input_data.image)

  empty_root = tmp_path / "empty"
  empty_root.mkdir()
  loaded.clear()
  monkeypatch.setattr(flux3_mod, "_repo_root", lambda: str(empty_root))
  remote_adapter = flux3_mod.flux2_klein_kv_edit_model(args)
  assert len(loaded) == 2
  assert all(
    source.startswith("https://github.com/vipshop/cache-dit/raw/main/examples/")
    for source in loaded)
  assert [image.source for image in remote_adapter.input_data.image] == loaded


def test_flux2_klein_kv_rejects_context_parallelism():
  """The KV attention path bypasses the CP parallel config, so CP must fail closed."""
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers.flux2 import (
    Flux2ContextParallelismPlanner,
    Flux2TensorParallelismPlanner,
  )
  from cache_dit.distributed.transformers.register import TensorParallelismPlannerRegister

  transformer = _flux2_transformer(with_kv_processors=True)
  with pytest.raises(ValueError, match="context parallelism is not supported"):
    Flux2ContextParallelismPlanner().apply(
      transformer=transformer,
      parallelism_config=ParallelismConfig(ulysses_size=2),
    )
  assert "_cp_plan" not in vars(transformer), "the rejected CP plan must not be attached"
  # Tensor parallelism stays available for the KV transformer.
  assert TensorParallelismPlannerRegister.get_planner(transformer) is Flux2TensorParallelismPlanner

  plain = _flux2_transformer(with_kv_processors=False)
  plan = Flux2ContextParallelismPlanner().apply(
    transformer=plain,
    parallelism_config=ParallelismConfig(ulysses_size=2),
  )
  assert isinstance(plan, dict) and "" in plan and "proj_out" in plan


@pytest.mark.parametrize(
  "stack,processor",
  [
    ("single_transformer_blocks", Flux2KVParallelSelfAttnProcessor),
    ("transformer_blocks", type("Flux2KVAttnProcessor", (), {})),  # vendored processor
  ])
@pytest.mark.parametrize("ulysses_async", [False, True])
def test_flux2_klein_kv_rejects_context_parallelism_before_patching(monkeypatch, stack, processor,
                                                                    ulysses_async):
  """Reject single-stream-only and vendored KV processors before patching attention."""
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers.async_ulysses import AsyncUlyssesRegistry
  from cache_dit.distributed.transformers.flux2 import Flux2ContextParallelismPlanner

  transformer = _flux2_transformer(with_kv_processors=False)
  for block in getattr(transformer, stack):
    block.attn.set_processor(processor())
  monkeypatch.setattr(AsyncUlyssesRegistry, "apply", lambda _: pytest.fail("patched KV attention"))
  with pytest.raises(ValueError, match="context parallelism is not supported"):
    Flux2ContextParallelismPlanner().apply(
      transformer=transformer,
      parallelism_config=ParallelismConfig(ulysses_size=2, ulysses_async=ulysses_async),
    )
  assert "_cp_plan" not in vars(transformer)


def test_set_mixed_metadata_zero_native_layers_clears_quantized_state(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Zero native layers means `_is_quantized=False` and no stale quantize metadata."""
  from cache_dit.caching.block_adapters import BlockAdapter
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.precision_plan import set_mixed_metadata
  from cache_dit.utils import check_quantized, has_quantized_modules

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **kw: True))
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  module = torch.nn.Module()
  module.fc = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
  set_mixed_metadata(module, config, [], {}, [], {})
  assert module._is_quantized is False
  for attr in ("_quantize_config", "_quantize_type", "_exclude_layers", "_fp8_quantized_layers",
               "_fp8_skipped_layers", "_fp4_quantized_layers", "_fp4_skipped_layers"):
    assert not hasattr(module, attr), attr
  assert BlockAdapter.is_quantized(module) is False
  assert check_quantized(module) is False
  assert has_quantized_modules(module) is False

  module._quantize_config = object()
  module._quantize_type = "nvfp4"
  module._exclude_layers = ["stale"]
  module._fp8_quantized_layers = ("stale", )
  module._fp8_skipped_layers = {"stale": "reason"}
  module._fp4_quantized_layers = ("stale", )
  module._fp4_skipped_layers = {"stale": "reason"}
  module._is_quantized = True
  set_mixed_metadata(module, config, [], {}, [], {})
  assert type(module._is_quantized) is bool and module._is_quantized is False
  for attr in ("_quantize_config", "_quantize_type", "_exclude_layers", "_fp8_quantized_layers",
               "_fp8_skipped_layers", "_fp4_quantized_layers", "_fp4_skipped_layers"):
    assert not hasattr(module, attr), attr

  fp8 = torch.nn.Module()
  fp8.fc = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
  set_mixed_metadata(fp8, config, ["fc"], {}, [], {})
  assert fp8._is_quantized is True
  assert fp8._quantize_config is config
  assert fp8._quantize_type == "nvfp4"
  assert fp8._exclude_layers == list(config.exclude_layers or [])
  assert fp8._fp8_quantized_layers == ("fc", )

  fp4 = torch.nn.Module()
  fp4.fc = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
  set_mixed_metadata(fp4, config, [], {}, ["fc"], {})
  assert fp4._is_quantized is True
  assert fp4._fp4_quantized_layers == ("fc", )
  assert BlockAdapter.is_quantized(fp4) is True
  assert check_quantized(fp4) is True


def test_execute_all_bf16_plan_keeps_module_unquantized(monkeypatch: pytest.MonkeyPatch) -> None:
  """Executing a 0-native-layer exact plan preserves provenance without quantized flags."""
  from cache_dit.caching.block_adapters import BlockAdapter
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.auto_precision_replay import execute_auto_precision_plan
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.utils import check_quantized, has_quantized_modules

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **kw: True))
  model = torch.nn.Module()
  model.fc = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
  original_weight = model.fc.weight.detach().clone()
  plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": "tests.toy:_Linear",
      "candidate_fingerprint": "0" * 64,
    },
    "low_quant_type": "nvfp4",
    "high_layers": {
      "fc": "bf16"
    },
    "low_layers": {},
    "candidate_layers": ["fc"],
    "supported_low_layers": ["fc"],
    "layer_metadata": {
      "fc": {
        "candidate_names": ["fc"],
        "num_params": 16,
        "weight_shape": [4, 4],
        "low_reason": None,
        "high_reason": None,
        "shard_mode": None,
        "tp_size": 1,
        "has_bias": False,
      }
    },
    "fp4_kwargs": {
      "weight_scale_search": "rtn"
    },
    "topology": {
      "world_size": 1
    },
    "report": {
      "policy": "fixed_role",
      "budget_ratio": 1.0,
      "budget_params": 16,
      "eligible_params": 16,
      "high_quant_type": "bf16",
    },
  }
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  execute_auto_precision_plan(model, config, plan)
  assert type(model.fc) is torch.nn.Linear
  assert torch.equal(model.fc.weight, original_weight)
  assert model._is_quantized is False
  for attr in ("_quantize_config", "_quantize_type", "_exclude_layers", "_fp8_quantized_layers",
               "_fp4_quantized_layers"):
    assert not hasattr(model, attr), attr
  assert BlockAdapter.is_quantized(model) is False
  assert check_quantized(model) is False
  assert has_quantized_modules(model) is False
  assert model._auto_precision_plan == plan
  assert model._auto_precision_result["low_layers"] == {}
  assert model._auto_precision_result["high_layers"] == {"fc": "bf16"}


def test_nvfp4_linear_meta_geometry_and_nonpersistent_buffers() -> None:
  """NVFP4 meta construction pins padding geometry and non-persistent buffers."""

  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear
  from cache_dit.quantization.fp4.linear import _scale_shape

  assert _scale_shape(1, 64) == (32, 16)
  assert _scale_shape(128, 64) == (32, 16)
  assert _scale_shape(129, 64) == (64, 16)
  assert _scale_shape(128, 15360) == (32, 3840)
  assert _scale_shape(129, 3072) == (64, 768)

  for cls in (NVFP4Linear, NVFP4WeightOnlyLinear):
    module = cls.from_linear_meta(torch.nn.Linear(100, 130, bias=True))
    assert isinstance(module, cls)
    assert (module.in_features, module.out_features) == (100, 130)
    assert (module.quantized_in_features, module.quantized_out_features) == (256, 256)
    assert tuple(module.qweight.shape) == (256, 128)
    assert module.qweight.dtype == torch.float4_e2m1fn_x2
    assert tuple(module.wscales.shape) == (64, 64)
    assert module.wscales.dtype == torch.float8_e4m3fn
    assert tuple(module.wglobal_scales.shape) == (256, )
    assert module.wglobal_scales.dtype == torch.float32
    assert module.bias is not None and module.bias.shape == (256, )
    assert module.bias.dtype == torch.bfloat16 and module.bias.requires_grad is False
    assert module._is_inner_quantized is True
    assert getattr(module, "weight_only", False) is (cls is NVFP4WeightOnlyLinear)
    assert module.extra_repr() == "in_features=100, out_features=130, bias=True"
    state = module.state_dict()
    for name in ("qweight", "wscales", "wglobal_scales"):
      assert name not in state

  no_bias = NVFP4Linear.from_linear_meta(torch.nn.Linear(256, 128, bias=False))
  assert (no_bias.quantized_in_features, no_bias.quantized_out_features) == (256, 128)
  assert tuple(no_bias.qweight.shape) == (128, 128)
  assert tuple(no_bias.wscales.shape) == (32, 64)
  assert no_bias.bias is None
  with pytest.raises(TypeError, match="expects nn.Linear"):
    NVFP4Linear.from_linear_meta(torch.nn.Module())


def test_fp4_kwargs_validation_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
  """Native NVFP4 fp4_kwargs merge defaults, normalize values and fail closed."""

  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **kw: True))

  cfg = QuantizeConfig(backend="cache_dit",
                       quant_type="nvfp4",
                       fp4_kwargs={"weight_scale_search": "4O6"})
  assert cfg.get_fp4_kwargs() == {"weight_scale_search": "4o6"}
  returned = cfg.get_fp4_kwargs()
  returned["weight_scale_search"] = "mutated"
  assert cfg.get_fp4_kwargs() == {"weight_scale_search": "4o6"}

  default_cfg = QuantizeConfig(backend="cache_dit", quant_type="nvfp4_weight_only")
  assert default_cfg.get_fp4_kwargs() == {"weight_scale_search": "rtn"}

  planned = QuantizeConfig(backend="cache_dit",
                           quant_type="nvfp4",
                           precision_plan={"fc": "nvfp4"},
                           fp4_kwargs={"weight_scale_search": "rtn"})
  assert planned.get_fp4_kwargs() == {"weight_scale_search": "rtn"}

  with pytest.raises(ValueError, match="Unsupported native NVFP4 kwargs"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4", fp4_kwargs={"unknown": 1})
  with pytest.raises(TypeError, match="must be a str"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4", fp4_kwargs={"weight_scale_search": 4})
  with pytest.raises(ValueError, match="must be one of"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   fp4_kwargs={"weight_scale_search": "greedy"})
  with pytest.raises(TypeError, match="must be a dict"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4", fp4_kwargs=["rtn"])
  with pytest.raises(ValueError, match="only valid for native NVFP4"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   fp4_kwargs={"weight_scale_search": "rtn"})
  with pytest.raises(ValueError, match="only valid for native NVFP4"):
    QuantizeConfig(backend="torchao", quant_type="nvfp4", fp4_kwargs={"weight_scale_search": "rtn"})
