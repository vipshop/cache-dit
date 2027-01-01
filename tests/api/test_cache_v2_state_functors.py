"""Cache v2 keeps each model's stock contract, so no family functor may be installed.

The per-block scheduler (``mode="v2"``) wraps the stock blocks and lets the stock loop run;
``CachedAdapter.cachify`` therefore skips ``PatchFunctor`` entirely. These CPU tests pin that
down on the three families whose v1 path rewrites the transformer forward or the block KV
plumbing, each driven through its formal registry adapter:

* GLM-Image: ``GlmImagePatchFunctor`` plus the ``kv_caches[layer].mode`` write/read/skip
  protocol used by the reference/generation loop. A ``write`` pass fills the caller-owned
  cache, so it has to run every block and must never be served from (or leave behind) a
  reusable residual; the first ``read`` after it refreshes and recomputes.
* Ernie-Image: ``ErnieImagePatchFunctor`` over a hidden-only stack whose evolving stream is
  named ``x``.
* SANA-WM stage-2 refiner: ``SanaWMRefinerPatchFunctor`` plus a per-layer sliding-window KV
  cache. Only ``inject`` passes may be skipped, the two KV-writing passes must compute every
  block, and every chunk's first ``inject`` refreshes.

For each family the same three invariants are checked: a ``v2`` run that caches nothing is
bit-exact against the stock model, the functor is never applied (``transformer.forward`` and
``state_dict()`` stay untouched), and a *fresh* model enabled in ``v1`` still applies it. Every
cache-hit assertion also compares the returned velocity against an independent stock reference,
because the counters and the caller-owned KV slots alone cannot tell a replayed residual from a
recomputed block.

SANA-WM *stage 1* (``SanaWMTransformer3DModel``) is checked here as the counter-example: it has
no functor at all, its evolving stream is named ``x``, and the eleven positional extras stay
outside the cached stream, so ``v2`` is expected to cache the middle block of a stock loop.
"""

import functools
import inspect

import pytest
import torch

import cache_dit
from cache_dit import DBCacheConfig, ForwardPattern
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.v1.lowering import PatchFunctor
from diffusers import (
  ErnieImageTransformer2DModel,
  GlmImageTransformer2DModel,
  SanaWMTransformer3DModel,
)
from diffusers.models.transformers.transformer_glm_image import GlmImageKVCache
from diffusers.models.transformers.transformer_sana_wm_refiner import (
  SanaWMRefinerKVCache,
  SanaWMLTX2RefinerTransformer3DModel,
)

ERNIE_IN_CHANNELS = 4
ERNIE_HIDDEN = 16
ERNIE_TEXT = 8
ERNIE_TEXT_LEN = 3

GLM_IN_CHANNELS = 4
GLM_INNER = 8
GLM_TEXT = 8
GLM_TOKENS = 4

REFINER_IN_CHANNELS = 4
REFINER_HEADS = 2
REFINER_HEAD_DIM = 8
REFINER_CROSS_DIM = REFINER_HEADS * REFINER_HEAD_DIM
REFINER_CAPTION = 8
REFINER_FRAMES = 2
REFINER_LATENT_H = 2
REFINER_LATENT_W = 2
REFINER_TEXT_LEN = 3
REFINER_FPS = 16.0

SANA_WM_IN_CHANNELS = 4
SANA_WM_HIDDEN = 32
SANA_WM_HEADS = 2
SANA_WM_HEAD_DIM = 16
SANA_WM_FRAMES = 2
SANA_WM_LATENT_H = 4
SANA_WM_LATENT_W = 4
SANA_WM_TEXT_LEN = 5
SANA_WM_CAPTION = 8


def _count_functor_apply(monkeypatch):
  """Record every ``PatchFunctor.apply`` of one test through the shared base class."""
  calls = []
  original = PatchFunctor.apply

  def apply(self, transformer, *args, **kwargs):
    calls.append(type(self).__name__)
    return original(self, transformer, *args, **kwargs)

  monkeypatch.setattr(PatchFunctor, "apply", apply)
  return calls


def _count_block_body(block, request):
  """Count real executions of one block body; dispatches still reach the install wrapper."""
  body = []
  original = block.forward
  had_instance_forward = "forward" in block.__dict__

  @functools.wraps(original)
  def counted(*args, **kwargs):
    body.append(1)
    return original(*args, **kwargs)

  block.forward = counted

  def restore():
    if had_instance_forward:
      block.forward = original
    else:
      del block.forward

  # The install wrapper is released by `disable_cache`; the instance attribute is ours to undo.
  request.addfinalizer(restore)
  return body


def _record_kv_slots(transformer, request):
  """Map each block index to the KV objects the stock loop hands it."""
  slots = {index: [] for index in range(len(transformer.transformer_blocks))}
  handles = []

  def record(module, args, kwargs, index):
    slots[index].append(id(kwargs["kv_cache"]))
    return None

  for index, block in enumerate(transformer.transformer_blocks):
    handles.append(
      block.register_forward_pre_hook(
        lambda module, args, kwargs, index=index: record(module, args, kwargs, index),
        with_kwargs=True,
      ))

  def remove_hooks():
    for handle in handles:
      handle.remove()

  request.addfinalizer(remove_hooks)
  return slots


def _snapshot(transformer):
  """Capture the callables and parameters v2 must leave alone."""
  forward = transformer.forward
  state = {name: value.clone() for name, value in transformer.state_dict().items()}
  return forward, state


def _assert_stock_untouched(transformer, snapshot):
  forward, state = snapshot
  assert transformer.forward == forward, "v2 must not replace transformer.forward"
  assert getattr(transformer, "_is_patched", False) is False
  current = transformer.state_dict()
  assert tuple(current) == tuple(state), "v2 must not change the parameter table"
  for name, value in state.items():
    assert torch.equal(current[name], value), f"v2 changed the parameter {name}"


def _config(mode,
            *,
            bn=1,
            max_cached_steps=0,
            residual_diff_threshold=1e9,
            force_refresh_step_hint=None,
            force_refresh_step_policy="once"):
  return DBCacheConfig(
    mode=mode,
    Fn_compute_blocks=1,
    Bn_compute_blocks=bn,
    max_warmup_steps=0,
    max_cached_steps=max_cached_steps,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=residual_diff_threshold,
    force_refresh_step_hint=force_refresh_step_hint,
    force_refresh_step_policy=force_refresh_step_policy,
  )


def _stats(transformer):
  return transformer._cache_dit_v2_installer.coordinators[0].stats()


def _delta(before, after):
  return {key: after[key] - before[key] for key in after}


def _live_context(transformer):
  # A refresh replaces the context instance, so always resolve the live one.
  return transformer._context_manager.get_context(transformer._context_names[0])


def _run(transformer, inputs, **kwargs):
  with torch.no_grad():
    return transformer(**inputs, **kwargs)


def _tiny_ernie_image(num_layers=3):
  torch.manual_seed(0)
  return ErnieImageTransformer2DModel(
    hidden_size=ERNIE_HIDDEN,
    num_attention_heads=2,
    num_layers=num_layers,
    ffn_hidden_size=2 * ERNIE_HIDDEN,
    in_channels=ERNIE_IN_CHANNELS,
    out_channels=ERNIE_IN_CHANNELS,
    patch_size=1,
    text_in_dim=ERNIE_TEXT,
    rope_theta=256,
    # Every axis is even and the three sum to the head dim (16 // 2).
    rope_axes_dim=(2, 4, 2),
  ).eval()


def _ernie_inputs(seed=1):
  generator = torch.Generator().manual_seed(seed)
  return {
    "hidden_states": torch.randn(1, ERNIE_IN_CHANNELS, 2, 2, generator=generator),
    "timestep": torch.full((1, ), 0.5),
    "text_bth": torch.randn(1, ERNIE_TEXT_LEN, ERNIE_TEXT, generator=generator),
    "text_lens": torch.tensor([ERNIE_TEXT_LEN]),
    "return_dict": False,
  }


def _tiny_glm_image(num_layers=3):
  torch.manual_seed(0)
  return GlmImageTransformer2DModel(
    patch_size=1,
    in_channels=GLM_IN_CHANNELS,
    out_channels=GLM_IN_CHANNELS,
    num_layers=num_layers,
    attention_head_dim=GLM_INNER // 2,
    num_attention_heads=2,
    text_embed_dim=GLM_TEXT,
    time_embed_dim=GLM_INNER,
    condition_dim=GLM_IN_CHANNELS,
    prior_vq_quantizer_codebook_size=16,
  ).eval()


def _glm_inputs(seed=1):
  generator = torch.Generator().manual_seed(seed)
  return {
    "hidden_states": torch.randn(1, GLM_IN_CHANNELS, 2, 2, generator=generator),
    "encoder_hidden_states": torch.randn(1, 2, GLM_TEXT, generator=generator),
    # One prior token per patchified latent token, so the two streams broadcast.
    "prior_token_id": torch.randint(0, 16, (1, GLM_TOKENS), generator=generator),
    "prior_token_drop": torch.zeros(1, GLM_TOKENS, dtype=torch.bool),
    "timestep": torch.full((1, ), 5, dtype=torch.long),
    "target_size": torch.tensor([[2.0, 2.0]]),
    "crop_coords": torch.zeros(1, 2),
    "return_dict": False,
  }


def _tiny_refiner(num_layers=3):
  torch.manual_seed(0)
  return SanaWMLTX2RefinerTransformer3DModel(
    in_channels=REFINER_IN_CHANNELS,
    out_channels=REFINER_IN_CHANNELS,
    patch_size=1,
    patch_size_t=1,
    num_attention_heads=REFINER_HEADS,
    attention_head_dim=REFINER_HEAD_DIM,
    cross_attention_dim=REFINER_CROSS_DIM,
    caption_channels=REFINER_CAPTION,
    num_layers=num_layers,
    audio_in_channels=REFINER_IN_CHANNELS,
    audio_out_channels=REFINER_IN_CHANNELS,
    audio_num_attention_heads=REFINER_HEADS,
    audio_attention_head_dim=REFINER_HEAD_DIM,
    audio_cross_attention_dim=REFINER_CROSS_DIM,
  ).eval()


def _refiner_inputs(model, seed=1):
  generator = torch.Generator().manual_seed(seed)
  num_tokens = REFINER_FRAMES * REFINER_LATENT_H * REFINER_LATENT_W
  return {
    "hidden_states":
    torch.randn(1, num_tokens, REFINER_IN_CHANNELS, generator=generator),
    "encoder_hidden_states":
    torch.randn(1, REFINER_TEXT_LEN, REFINER_CAPTION, generator=generator),
    "timestep":
    torch.full((1, num_tokens), 0.5),
    "video_rotary_emb":
    model.build_rotary_emb_for_absolute_positions(
      batch_size=1,
      frame_positions=list(range(REFINER_FRAMES)),
      height=REFINER_LATENT_H,
      width=REFINER_LATENT_W,
      device=torch.device("cpu"),
      fps=REFINER_FPS,
    ),
    "return_dict":
    False,
  }


def _tiny_sana_wm(num_layers=3):
  torch.manual_seed(0)
  return SanaWMTransformer3DModel(
    in_channels=SANA_WM_IN_CHANNELS,
    num_layers=num_layers,
    hidden_size=SANA_WM_HIDDEN,
    num_attention_heads=SANA_WM_HEADS,
    patch_size=(1, 1, 1),
    # Every second layer uses softmax attention instead of the GDN recurrence.
    softmax_every_n=2,
    linear_head_dim=SANA_WM_HEAD_DIM,
    caption_channels=SANA_WM_CAPTION,
  ).eval()


def _sana_wm_inputs(seed=1):
  generator = torch.Generator().manual_seed(seed)
  return {
    "hidden_states":
    torch.randn(1,
                SANA_WM_IN_CHANNELS,
                SANA_WM_FRAMES,
                SANA_WM_LATENT_H,
                SANA_WM_LATENT_W,
                generator=generator),
    "timestep":
    torch.zeros(1, 1, SANA_WM_FRAMES),
    "encoder_hidden_states":
    torch.randn(1, 1, SANA_WM_TEXT_LEN, SANA_WM_CAPTION, generator=generator),
    "mask":
    torch.ones(1, SANA_WM_TEXT_LEN, dtype=torch.int16),
    "data_info": {
      "img_hw": torch.tensor([[64.0, 64.0]])
    },
    "camera_conditions":
    torch.zeros(1, SANA_WM_FRAMES, 20),
    "return_dict":
    False,
  }


def test_ernie_image_v2_matches_stock_and_never_patches(monkeypatch):
  functor_calls = _count_functor_apply(monkeypatch)
  reference = _tiny_ernie_image()
  inputs = _ernie_inputs()
  expected = _run(reference, inputs)[0]

  transformer = _tiny_ernie_image()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.blocks_name == "layers"
  assert adapter.forward_pattern == ForwardPattern.Pattern_3
  assert adapter.v2_contract.hidden_name == "x"
  assert adapter.v2_contract.encoder_name is None
  snapshot = _snapshot(transformer)

  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  assert functor_calls == [], "v2 must keep the stock transformer contract"
  assert transformer._cache_dit_cache_mode == "v2"
  _assert_stock_untouched(transformer, snapshot)

  for _ in range(2):
    assert torch.equal(_run(transformer, inputs)[0], expected)

  assert _stats(transformer) == {
    "dispatch_blocks": 6,
    "compute_blocks": 6,
    "decisions": 2,
    "cached_steps": 0,
    "forced_compute_passes": 0,
  }
  assert _live_context(transformer).get_cached_steps() == []
  _assert_stock_untouched(transformer, snapshot)

  cache_dit.disable_cache(adapter)
  assert transformer.forward == snapshot[0]


def test_ernie_image_fresh_v1_still_applies_the_functor(monkeypatch):
  functor_calls = _count_functor_apply(monkeypatch)
  reference = _tiny_ernie_image()
  inputs = _ernie_inputs()
  expected = _run(reference, inputs)[0]

  transformer = _tiny_ernie_image()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  stock_forward = transformer.forward

  cache_dit.enable_cache(adapter, cache_config=_config("v1"))
  assert functor_calls == ["ErnieImagePatchFunctor"]
  assert transformer._is_patched is True
  assert transformer.forward != stock_forward
  assert torch.equal(_run(transformer, inputs)[0], expected)
  cache_dit.disable_cache(adapter)


def test_ernie_image_hidden_stream_x_serves_repeated_steps_from_cache(request):
  reference = _tiny_ernie_image()
  inputs = _ernie_inputs()
  expected = _run(reference, inputs)[0]

  transformer = _tiny_ernie_image()
  transformer.load_state_dict(reference.state_dict())
  # Three layers with Fn=1/Bn=1 leave the middle layer as the only skippable one.
  body = _count_block_body(transformer.layers[1], request)
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))

  for _ in range(4):
    _run(transformer, inputs)

  assert len(body) == 1, (
    f"the middle block body ran {len(body)} times over four identical forwards; the ordinary "
    "`x` stream must be served from the cache after the first full compute")
  assert _stats(transformer) == {
    "dispatch_blocks": 12,
    "compute_blocks": 3 + 3 * 2,
    "decisions": 4,
    "cached_steps": 3,
    "forced_compute_passes": 0,
  }
  assert _live_context(transformer).get_cached_steps() == [1, 2, 3]
  # A cache hit replays the stored Bn residual, so identical inputs stay within float noise.
  torch.testing.assert_close(_run(transformer, inputs)[0], expected, atol=1e-6, rtol=0)
  cache_dit.disable_cache(adapter)


def test_glm_image_v2_matches_stock_and_never_patches(monkeypatch):
  functor_calls = _count_functor_apply(monkeypatch)
  reference = _tiny_glm_image()
  inputs = _glm_inputs()
  expected = _run(reference, inputs)[0]

  transformer = _tiny_glm_image()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.blocks_name == "transformer_blocks"
  assert adapter.forward_pattern == ForwardPattern.Pattern_0
  assert adapter.has_separate_cfg is True
  snapshot = _snapshot(transformer)

  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  assert functor_calls == [], "v2 must keep the stock transformer contract"
  assert _live_context(transformer).cache_config.enable_separate_cfg is True
  _assert_stock_untouched(transformer, snapshot)

  for _ in range(2):
    assert torch.equal(_run(transformer, inputs)[0], expected)

  assert _stats(transformer) == {
    "dispatch_blocks": 6,
    "compute_blocks": 6,
    "decisions": 2,
    "cached_steps": 0,
    "forced_compute_passes": 0,
  }
  _assert_stock_untouched(transformer, snapshot)

  cache_dit.disable_cache(adapter)
  assert transformer.forward == snapshot[0]


def test_glm_image_fresh_v1_still_applies_the_functor(monkeypatch):
  functor_calls = _count_functor_apply(monkeypatch)
  reference = _tiny_glm_image()
  inputs = _glm_inputs()
  expected = _run(reference, inputs)[0]

  transformer = _tiny_glm_image()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  stock_forward = transformer.forward

  cache_dit.enable_cache(adapter, cache_config=_config("v1"))
  assert functor_calls == ["GlmImagePatchFunctor"]
  assert transformer._is_patched is True
  assert transformer.forward != stock_forward
  assert torch.equal(_run(transformer, inputs)[0], expected)
  cache_dit.disable_cache(adapter)


def test_glm_image_write_pass_computes_every_block_and_fills_each_layer():
  transformer = _tiny_glm_image()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.v2_contract.kv_mode_input == "kv_caches"
  assert adapter.v2_contract.force_compute_kv_modes == frozenset({"write"})
  assert adapter.v2_contract.refresh_kv_modes == frozenset({"read"})
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))

  kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))
  kv_caches.set_mode("write")
  before = _stats(transformer)
  _run(transformer, _glm_inputs(), kv_caches=kv_caches)

  assert _delta(before, _stats(transformer)) == {
    "dispatch_blocks": 3,
    "compute_blocks": 3,
    "decisions": 1,
    "cached_steps": 0,
    "forced_compute_passes": 1,
  }
  for index, layer in enumerate(kv_caches.caches):
    assert layer.mode == "write"
    assert layer.k_caches, f"layer {index} stored no key"
    assert layer.v_caches, f"layer {index} stored no value"
    assert layer.k_caches[0].shape == layer.v_caches[0].shape
  context = _live_context(transformer)
  assert context.get_cached_steps() == []
  assert context.get_accumulated_cached_steps() == 0
  cache_dit.disable_cache(adapter)


def test_glm_image_first_read_after_write_refreshes_then_hits():
  transformer = _tiny_glm_image()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  inputs = _glm_inputs()
  kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))

  def step(mode):
    kv_caches.set_mode(mode)
    before = _stats(transformer)
    _run(transformer, inputs, kv_caches=kv_caches)
    return _delta(before, _stats(transformer))

  step("write")
  assert _live_context(transformer).get_current_transformer_step() == 0

  # Entering `read` refreshes the context (the write pass left nothing reusable), and the
  # refresh also rewinds the executed-step counter, so the pass runs at step 0 again.
  first_read = step("read")
  assert first_read["compute_blocks"] == 3
  assert first_read["cached_steps"] == 0
  assert first_read["forced_compute_passes"] == 0
  assert _live_context(transformer).get_current_transformer_step() == 0

  # Separate CFG is on for GLM-Image, so the second read is the other branch's cold pass.
  second_read = step("read")
  assert second_read["compute_blocks"] == 3
  assert second_read["cached_steps"] == 0
  assert _live_context(transformer).get_current_transformer_step() == 1

  for _ in range(2):
    repeated = step("read")
    assert repeated["compute_blocks"] == 2
    assert repeated["cached_steps"] == 1
  assert _live_context(transformer).get_cached_steps() == [1]
  cache_dit.disable_cache(adapter)


def test_glm_image_skip_pass_never_reuses_the_write_residual():
  transformer = _tiny_glm_image()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  inputs = _glm_inputs()
  kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))
  kv_caches.set_mode("write")
  _run(transformer, inputs, kv_caches=kv_caches)
  stored = [len(layer.k_caches[0]) for layer in kv_caches.caches]

  def step(mode):
    kv_caches.set_mode(mode)
    before = _stats(transformer)
    _run(transformer, inputs, kv_caches=kv_caches)
    return _delta(before, _stats(transformer))

  # `skip` is cacheable, but the write pass cleared the residual history: the two cold
  # CFG branches must recompute instead of replaying the write residual.
  skipped = [step("skip") for _ in range(3)]
  assert [item["compute_blocks"] for item in skipped] == [3, 3, 2]
  assert [item["cached_steps"] for item in skipped] == [0, 0, 1]
  assert [item["forced_compute_passes"] for item in skipped] == [0, 0, 0]
  # `skip` neither reads nor writes the caller-owned cache.
  for index, layer in enumerate(kv_caches.caches):
    assert layer.mode == "skip"
    assert len(layer.k_caches[0]) == stored[index]
  cache_dit.disable_cache(adapter)


def test_glm_image_read_hit_reproduces_the_stock_velocity():
  reference = _tiny_glm_image()
  inputs = _glm_inputs()
  # `read` only consumes the caller-owned cache, so one stock `write` pass pins the KV state and
  # every stock `read` pass from then on returns the same reference velocity.
  reference_caches = GlmImageKVCache(len(reference.transformer_blocks))
  reference_caches.set_mode("write")
  _run(reference, inputs, kv_caches=reference_caches)
  reference_caches.set_mode("read")
  expected = _run(reference, inputs, kv_caches=reference_caches)[0]

  transformer = _tiny_glm_image()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))
  kv_caches.set_mode("write")
  _run(transformer, inputs, kv_caches=kv_caches)
  # The comparison only means something while both runs read the same stored prefix.
  for layer, reference_layer in zip(kv_caches.caches, reference_caches.caches):
    assert torch.equal(layer.k_caches[0], reference_layer.k_caches[0])
    assert torch.equal(layer.v_caches[0], reference_layer.v_caches[0])

  kv_caches.set_mode("read")
  hits = []
  for _ in range(4):
    before = _stats(transformer)
    output = _run(transformer, inputs, kv_caches=kv_caches)[0]
    hits.append(_delta(before, _stats(transformer))["cached_steps"])
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0)

  # Separate CFG: both cold branches compute, then the two hits must still replay the velocity.
  assert hits == [0, 0, 1, 1], f"the compared passes cached {hits} steps; no hit was measured"
  cache_dit.disable_cache(adapter)


def test_glm_image_skip_hit_reproduces_the_stock_velocity():
  reference = _tiny_glm_image()
  inputs = _glm_inputs()
  # `skip` neither reads nor writes the KV cache, so a stock forward without one is the reference.
  expected = _run(reference, inputs)[0]

  transformer = _tiny_glm_image()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))
  kv_caches.set_mode("write")
  _run(transformer, inputs, kv_caches=kv_caches)

  kv_caches.set_mode("skip")
  hits = []
  for _ in range(3):
    before = _stats(transformer)
    output = _run(transformer, inputs, kv_caches=kv_caches)[0]
    hits.append(_delta(before, _stats(transformer))["cached_steps"])
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0)

  assert hits == [0, 0, 1], f"the compared passes cached {hits} steps; no hit was measured"
  cache_dit.disable_cache(adapter)


def test_glm_image_rejects_unknown_kv_cache_mode_before_any_block():
  transformer = _tiny_glm_image()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))
  # `GlmImageKVCache.set_mode` rejects unknown modes itself, so write what the loop reads.
  for layer in kv_caches.caches:
    layer.mode = "bogus"

  before = _stats(transformer)
  with pytest.raises(RuntimeError, match="unknown kv_cache_mode"):
    _run(transformer, _glm_inputs(), kv_caches=kv_caches)

  assert _delta(before, _stats(transformer))["compute_blocks"] == 0
  cache_dit.disable_cache(adapter)


def test_glm_image_mode_transition_refresh_is_one_shot_under_the_repeat_policy():
  transformer = _tiny_glm_image()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(
    adapter,
    cache_config=_config("v2",
                         max_cached_steps=-1,
                         force_refresh_step_hint=8,
                         force_refresh_step_policy="repeat"),
  )
  inputs = _glm_inputs()
  kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))

  def step(mode):
    kv_caches.set_mode(mode)
    before = _stats(transformer)
    _run(transformer, inputs, kv_caches=kv_caches)
    return _delta(before, _stats(transformer))

  step("write")
  entering = _live_context(transformer)
  # Entering `read` is the mode transition, so the first read refreshes and recomputes.
  assert step("read")["compute_blocks"] == 3
  refreshed = _live_context(transformer)
  assert refreshed is not entering, "the transition must refresh the residual history"
  assert not getattr(refreshed, "_cache_dit_v2_refresh", False)

  passes = [step("read") for _ in range(3)]
  assert [item["cached_steps"] for item in passes] == [0, 1, 1]
  assert [item["forced_compute_passes"] for item in passes] == [0, 0, 0]
  live = _live_context(transformer)
  # The flag lives on the context it replaced, so later same-mode passes reuse one context.
  assert live is refreshed, "the transition refresh fired again instead of staying one-shot"
  # A transition refresh is not the caller's hint: `repeat` must leave both fields untouched.
  assert live.cache_config.force_refresh_step_hint == 8
  assert live.cache_config.force_refresh_step_policy == "repeat"
  cache_dit.disable_cache(adapter)


def test_glm_image_each_layer_owns_its_kv_slot(request):
  transformer = _tiny_glm_image()
  kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))
  slots = _record_kv_slots(transformer, request)
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))

  inputs = _glm_inputs()
  for mode in ("write", "read", "read"):
    kv_caches.set_mode(mode)
    _run(transformer, inputs, kv_caches=kv_caches)

  for index, slot_ids in slots.items():
    assert set(slot_ids) == {
      id(kv_caches[index])
    }, (f"block {index} saw KV slots {slot_ids}; the stock loop must index its own layer")
  assert len({id(kv_caches[index]) for index in slots}) == len(slots)
  # Distinct weights per layer, so a mixed-up slot would also change the stored keys.
  assert len({float(layer.k_caches[0].flatten()[0]) for layer in kv_caches.caches}) == len(slots)
  cache_dit.disable_cache(adapter)


def test_sana_wm_stage1_v2_dispatches_at_the_stock_block_positions():
  reference = _tiny_sana_wm()
  inputs = _sana_wm_inputs()
  expected = _run(reference, inputs)[0]

  transformer = _tiny_sana_wm()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.blocks_name == "blocks"
  # Stage 1 rewrites nothing in v1 either, so this branch carries no functor at all.
  assert adapter.patch_functor is None
  contract = adapter.v2_contract
  assert contract.hidden_name == "x"
  assert contract.encoder_name is None
  assert contract.force_compute_all is False
  # The eleven positional extras live outside `x`, which is what makes the stock loop cacheable.
  parameters = list(inspect.signature(transformer.blocks[0].forward).parameters)
  assert parameters[0] == "x"
  assert "y" in parameters and "camera_conditions" in parameters
  signature = str(inspect.signature(transformer.forward))

  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=0))
  for _ in range(2):
    before = _stats(transformer)
    output = _run(transformer, inputs)[0]
    assert _delta(before, _stats(transformer)) == {
      "dispatch_blocks": 3,
      "compute_blocks": 3,
      "decisions": 1,
      "cached_steps": 0,
      "forced_compute_passes": 0,
    }
    assert torch.equal(
      output,
      expected), ("with mc=0 every block must run at its stock position and reproduce the velocity")
  assert str(inspect.signature(transformer.forward)) == signature
  cache_dit.disable_cache(adapter)


def test_sana_wm_stage1_caches_only_the_middle_block(request):
  reference = _tiny_sana_wm()
  inputs = _sana_wm_inputs()
  expected = _run(reference, inputs)[0]

  transformer = _tiny_sana_wm()
  transformer.load_state_dict(reference.state_dict())
  # Three layers with Fn=1/Bn=1 leave the middle layer as the only skippable one.
  body = _count_block_body(transformer.blocks[1], request)
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))

  passes = []
  for _ in range(3):
    before = _stats(transformer)
    output = _run(transformer, inputs)[0]
    passes.append(_delta(before, _stats(transformer)))
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0)

  assert [item["cached_steps"] for item in passes] == [0, 1, 1]
  for item in passes[1:]:
    assert item["compute_blocks"] == 2 and item["dispatch_blocks"] == 3
  assert len(body) == 1, (
    f"the middle block ran {len(body)} times over three identical forwards; the cached `x` "
    "stream must be replayed from the Fn boundary after the first full compute")
  cache_dit.disable_cache(adapter)


def test_sana_wm_refiner_v2_matches_stock_and_never_patches(monkeypatch):
  functor_calls = _count_functor_apply(monkeypatch)
  reference = _tiny_refiner()
  inputs = _refiner_inputs(reference)
  expected = _run(reference, inputs)[0]

  transformer = _tiny_refiner()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.blocks_name == "transformer_blocks"
  assert adapter.forward_pattern == ForwardPattern.Pattern_3
  snapshot = _snapshot(transformer)

  cache_dit.enable_cache(adapter, cache_config=_config("v2"))
  assert functor_calls == [], "v2 must keep the stock transformer contract"
  assert not hasattr(transformer, "_sana_wm_raw_blocks")
  for block in transformer.transformer_blocks:
    assert not hasattr(block, "_sana_wm_layer_idx")
  _assert_stock_untouched(transformer, snapshot)

  for _ in range(2):
    assert torch.equal(_run(transformer, inputs)[0], expected)

  assert _stats(transformer) == {
    "dispatch_blocks": 6,
    "compute_blocks": 6,
    "decisions": 2,
    "cached_steps": 0,
    "forced_compute_passes": 0,
  }
  _assert_stock_untouched(transformer, snapshot)

  cache_dit.disable_cache(adapter)
  assert transformer.forward == snapshot[0]


def test_sana_wm_refiner_fresh_v1_still_applies_the_functor(monkeypatch):
  functor_calls = _count_functor_apply(monkeypatch)
  reference = _tiny_refiner()
  inputs = _refiner_inputs(reference)
  expected = _run(reference, inputs)[0]

  transformer = _tiny_refiner()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  stock_forward = transformer.forward

  cache_dit.enable_cache(adapter, cache_config=_config("v1"))
  assert functor_calls == ["SanaWMRefinerPatchFunctor"]
  assert transformer._is_patched is True
  assert transformer.forward != stock_forward
  # A plain list on purpose: a second module container would register every block twice.
  assert isinstance(transformer._sana_wm_raw_blocks, list)
  assert torch.equal(_run(transformer, inputs)[0], expected)
  cache_dit.disable_cache(adapter)


def _refiner_cache(transformer, inputs):
  kv_cache = SanaWMRefinerKVCache(len(transformer.transformer_blocks))
  kv_cache.sink_pe = inputs["video_rotary_emb"]
  return kv_cache


def test_sana_wm_refiner_capture_pre_rope_computes_every_block_without_a_step():
  transformer = _tiny_refiner()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  inputs = _refiner_inputs(transformer)
  kv_cache = _refiner_cache(transformer, inputs)
  context = _live_context(transformer)
  step = context.get_current_transformer_step()
  accumulated = context.get_accumulated_transformer_executed_steps()

  before = _stats(transformer)
  _run(transformer, inputs, kv_cache=kv_cache, kv_cache_mode="capture_pre_rope")

  assert _delta(before, _stats(transformer)) == {
    "dispatch_blocks": 3,
    "compute_blocks": 3,
    "decisions": 1,
    "cached_steps": 0,
    "forced_compute_passes": 1,
  }
  for index, layer in enumerate(kv_cache.layer_caches):
    assert layer.captured_k_pre is not None, f"layer {index} was skipped during a KV capture"
    assert layer.captured_v_pre is not None, f"layer {index} captured no pre-RoPE value"
    assert layer.captured_k_post is None
  # The sink capture is auxiliary: it seeds the cache outside the sampled history.
  context = _live_context(transformer)
  assert context.get_current_transformer_step() == step
  assert context.get_accumulated_transformer_executed_steps() == accumulated
  assert context.get_cached_steps() == []
  cache_dit.disable_cache(adapter)


def test_sana_wm_refiner_repeated_inject_hits_the_cache(request):
  transformer = _tiny_refiner()
  body = _count_block_body(transformer.transformer_blocks[1], request)
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  inputs = _refiner_inputs(transformer)
  kv_cache = _refiner_cache(transformer, inputs)

  def step(mode):
    before = _stats(transformer)
    _run(transformer, inputs, kv_cache=kv_cache, kv_cache_mode=mode)
    return _delta(before, _stats(transformer))

  step("capture_pre_rope")
  captured = len(body)
  first = step("inject")
  assert first["compute_blocks"] == 3
  assert first["cached_steps"] == 0

  hits = [step("inject") for _ in range(2)]
  for hit in hits:
    assert hit["compute_blocks"] == 2
    assert hit["cached_steps"] == 1
  injected = len(body) - captured
  assert injected == 1, (
    f"the middle block body ran {injected} times over three `inject` forwards; only the first "
    "one of a chunk must compute it")
  assert _live_context(transformer).get_cached_steps() == [1, 2]
  cache_dit.disable_cache(adapter)


def test_sana_wm_refiner_inject_hit_reproduces_the_stock_velocity():
  reference = _tiny_refiner()
  inputs = _refiner_inputs(reference)
  reference_cache = _refiner_cache(reference, inputs)
  # `inject` is read-only on the KV cache, so one stock capture pass pins the reference velocity.
  _run(reference, inputs, kv_cache=reference_cache, kv_cache_mode="capture_pre_rope")
  expected = _run(reference, inputs, kv_cache=reference_cache, kv_cache_mode="inject")[0]

  transformer = _tiny_refiner()
  transformer.load_state_dict(reference.state_dict())
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  kv_cache = _refiner_cache(transformer, inputs)

  _run(transformer, inputs, kv_cache=kv_cache, kv_cache_mode="capture_pre_rope")
  hits = []
  for _ in range(3):
    before = _stats(transformer)
    output = _run(transformer, inputs, kv_cache=kv_cache, kv_cache_mode="inject")[0]
    hits.append(_delta(before, _stats(transformer))["cached_steps"])
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=0)

  assert hits == [0, 1, 1], f"the compared passes cached {hits} steps; no hit was measured"
  cache_dit.disable_cache(adapter)


def test_sana_wm_refiner_post_rope_capture_forces_refresh_on_the_next_inject():
  transformer = _tiny_refiner()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  inputs = _refiner_inputs(transformer)
  kv_cache = _refiner_cache(transformer, inputs)

  def step(mode):
    before = _stats(transformer)
    _run(transformer, inputs, kv_cache=kv_cache, kv_cache_mode=mode)
    return _delta(before, _stats(transformer))

  step("capture_pre_rope")
  step("inject")
  step("inject")

  captured = step("inject_and_capture_post_rope")
  assert captured == {
    "dispatch_blocks": 3,
    "compute_blocks": 3,
    "decisions": 1,
    "cached_steps": 0,
    "forced_compute_passes": 1,
  }
  for index, layer in enumerate(kv_cache.layer_caches):
    assert layer.captured_k_post is not None, f"layer {index} captured no post-RoPE key"
    assert layer.captured_v_post is not None, f"layer {index} captured no post-RoPE value"

  # The capture wrote new history, so the next chunk's first `inject` refreshes and recomputes.
  refreshed = step("inject")
  assert refreshed["compute_blocks"] == 3
  assert refreshed["cached_steps"] == 0
  assert _live_context(transformer).get_current_transformer_step() == 0
  cache_dit.disable_cache(adapter)


def test_sana_wm_refiner_rejects_unknown_kv_cache_mode_before_any_block():
  transformer = _tiny_refiner()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))
  inputs = _refiner_inputs(transformer)
  kv_cache = _refiner_cache(transformer, inputs)

  before = _stats(transformer)
  # The coordinator validates the mode in `begin`, i.e. before the transformer's own argument
  # check can turn it into a ValueError.
  with pytest.raises(RuntimeError, match="unknown kv_cache_mode"):
    _run(transformer, inputs, kv_cache=kv_cache, kv_cache_mode="bogus")

  assert _delta(before, _stats(transformer))["compute_blocks"] == 0
  assert all(layer.captured_k_pre is None for layer in kv_cache.layer_caches)
  cache_dit.disable_cache(adapter)


def test_sana_wm_refiner_each_layer_owns_its_kv_slot(request):
  transformer = _tiny_refiner()
  kv_cache = SanaWMRefinerKVCache(len(transformer.transformer_blocks))
  inputs = _refiner_inputs(transformer)
  kv_cache.sink_pe = inputs["video_rotary_emb"]
  slots = _record_kv_slots(transformer, request)
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config("v2", max_cached_steps=-1))

  for mode in ("capture_pre_rope", "inject", "inject"):
    _run(transformer, inputs, kv_cache=kv_cache, kv_cache_mode=mode)

  for index, slot_ids in slots.items():
    assert set(slot_ids) == {
      id(kv_cache.get(index))
    }, (f"block {index} saw KV slots {slot_ids}; the stock loop must index its own layer")
  assert len({id(kv_cache.get(index)) for index in slots}) == len(slots)
  for index, layer in enumerate(kv_cache.layer_caches):
    assert layer.captured_k_pre is not None, f"layer {index} never captured the sink"
  # Distinct weights per layer, so a mixed-up slot would also change the captured keys.
  captured = [float(layer.captured_k_pre.flatten()[0]) for layer in kv_cache.layer_caches]
  assert len(set(captured)) == len(captured)
  cache_dit.disable_cache(adapter)


def _observer_dump_block():
  import torch

  class _ObserverDumpBlock(torch.nn.Module):

    def __init__(self, dim: int = 8):
      super().__init__()
      self.proj_in = torch.nn.Linear(dim, dim, bias=True)
      self.proj_out = torch.nn.Linear(dim, dim, bias=True)

    def forward(self, x):
      return self.proj_out(torch.relu(self.proj_in(x)))

  return _ObserverDumpBlock().to(torch.bfloat16)


def _observer_dump_isolate(monkeypatch):
  import torch

  import cache_dit.quantization.observers as observers
  from cache_dit.quantization.observers import (
    QuantizationObserverConfig,
    QuantizeObserver,
  )

  monkeypatch.setattr(observers, "_is_quantized_linear",
                      lambda module: isinstance(module, torch.nn.Linear))
  monkeypatch.setattr(observers, "_INSTANCES", [])

  def make(max_steps: int, json_path):
    model = _observer_dump_block()
    torch.manual_seed(0)
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    observer = QuantizeObserver(
      QuantizationObserverConfig(enabled=True, max_steps=max_steps, json_path=str(json_path)))
    refs = observer.capture_references(model)
    assert observer.attach(model, refs) == 2
    return model, x, observer

  return observers, make


def test_observer_dump_throttles_and_flushes_tail_at_exit(tmp_path, monkeypatch):
  import json

  observers, make = _observer_dump_isolate(monkeypatch)
  model, x, observer = make(4, tmp_path / "obs.json")
  steps = []
  original_dump = observer.dump

  def spy(path=None):
    steps.append(observer._steps)
    return original_dump(path)

  observer.dump = spy
  try:
    for _ in range(10):
      model(x)
    assert steps == [4, 8]
    with open(tmp_path / "obs.json", encoding="utf-8") as handle:
      rows = json.load(handle)
    assert all(row["n"] == 3 * 8 * 8 for row in rows)
    observers._atexit_dump()
    assert steps == [4, 8, 10]
    with open(tmp_path / "obs.json", encoding="utf-8") as handle:
      rows = json.load(handle)
    assert all(row["n"] == 3 * 8 * 10 for row in rows)
    observers._atexit_dump()
    assert steps == [4, 8, 10]
  finally:
    observer.detach()

  exact_dir = tmp_path / "exact"
  exact_dir.mkdir()
  exact_model, exact_x, exact = make(4, exact_dir / "obs.json")
  exact_steps = []
  exact_dump = exact.dump

  def spy_exact(path=None):
    exact_steps.append(exact._steps)
    return exact_dump(path)

  exact.dump = spy_exact
  try:
    for _ in range(8):
      exact_model(exact_x)
    assert exact_steps == [4, 8]
    observers._atexit_dump()
    assert exact_steps == [4, 8]
  finally:
    exact.detach()


def test_observer_dump_handles_missing_parent_dirs_and_exit_errors(tmp_path, monkeypatch):
  import json

  observers, make = _observer_dump_isolate(monkeypatch)
  model, x, observer = make(0, tmp_path / "nested" / "deep" / "obs.json")
  try:
    for _ in range(4):
      model(x)
    written = observer.dump()
    target = tmp_path / "nested" / "deep" / "obs.json"
    assert written == str(target.resolve())
    with open(target, encoding="utf-8") as handle:
      rows = json.load(handle)
    assert all(row["n"] == 3 * 8 * 4 for row in rows)
    assert [p.name for p in target.parent.iterdir()] == ["obs.json"]
  finally:
    observer.detach()

  bad_model, bad_x, bad = make(0, tmp_path / "bad.json")
  good_model, good_x, good = make(0, tmp_path / "good.json")
  errors = []
  monkeypatch.setattr(
    observers.logger,
    "error",
    lambda message, *args, **kwargs: errors.append(message % args if args else message),
  )
  try:
    bad_model(bad_x)
    good_model(good_x)

    def failing_dump(path=None):
      raise RuntimeError("disk full")

    bad.dump = failing_dump
    observers._atexit_dump()
    assert len(errors) == 1 and "disk full" in errors[0]
    assert not (tmp_path / "bad.json").exists()
    with open(tmp_path / "good.json", encoding="utf-8") as handle:
      rows = json.load(handle)
    assert all(row["n"] == 3 * 8 for row in rows)
  finally:
    bad.detach()
    good.detach()


def test_observer_dump_schedule_in_fresh_interpreter(tmp_path):
  import os
  import subprocess
  import sys
  from pathlib import Path

  json_path = tmp_path / "sub_obs.json"
  script = """\
import torch

import cache_dit.quantization.observers as observers
from cache_dit.quantization.observers import QuantizationObserverConfig, QuantizeObserver

observers._is_quantized_linear = lambda module: isinstance(module, torch.nn.Linear)
observers._INSTANCES = []


class Block(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.proj_in = torch.nn.Linear(8, 8, bias=True)
    self.proj_out = torch.nn.Linear(8, 8, bias=True)

  def forward(self, x):
    return self.proj_out(torch.relu(self.proj_in(x)))


torch.manual_seed(0)
model = Block().to(torch.bfloat16)
x = torch.randn(3, 8, dtype=torch.bfloat16)
observer = QuantizeObserver(
  QuantizationObserverConfig(enabled=True, max_steps=4, json_path=__JSON_PATH__))
refs = observer.capture_references(model)
assert observer.attach(model, refs) == 2

steps = []
original_dump = observer.dump


def spy(path=None):
  steps.append(observer._steps)
  return original_dump(path)


observer.dump = spy
for _ in range(10):
  model(x)
assert steps == [4, 8], steps
print("SUB_OK", steps)
"""
  src_root = Path(cache_dit.__file__).resolve().parents[1]
  repo_root = src_root.parent
  env = os.environ.copy()
  entries = [str(src_root), str(repo_root)]
  existing = env.get("PYTHONPATH")
  if existing:
    entries.append(existing)
  env["PYTHONPATH"] = os.pathsep.join(entries)
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ""
  result = subprocess.run(
    [sys.executable, "-B", "-c",
     script.replace("__JSON_PATH__", repr(str(json_path)))],
    cwd=str(tmp_path),
    env=env,
    capture_output=True,
    text=True,
    timeout=180,
  )
  assert result.returncode == 0, (result.stdout, result.stderr)
  assert "SUB_OK [4, 8]" in result.stdout
  import json
  with open(json_path, encoding="utf-8") as handle:
    rows = json.load(handle)
  assert {row["name"] for row in rows} == {"proj_in", "proj_out"}
  assert all(row["n"] == 3 * 8 * 10 for row in rows)


def test_layerwise_reap_completed_transfers_scans_pending_only() -> None:
  from cache_dit.offload.layerwise import LayerwiseOffloadHandle
  from cache_dit.offload.layerwise import _LayerwiseTarget

  handle = object.__new__(LayerwiseOffloadHandle)
  handle.targets = [
    _LayerwiseTarget(name=f"t{index}", module=torch.nn.Identity(), index=index)
    for index in range(8)
  ]
  handle._init_runtime_bookkeeping()
  assert set(handle._targets_by_index) == set(range(8))
  for index, target in enumerate(handle.targets):
    assert handle._targets_by_index[index] is target
  onload_seen: list[int] = []
  offload_seen: list[int] = []
  handle._reap_completed_onload = lambda target: onload_seen.append(target.index)
  handle._reap_completed_offload = lambda target: offload_seen.append(target.index)
  handle._pending_onload_targets.update({2, 5})
  handle._pending_offload_targets.add(7)
  handle._reap_completed_transfers()
  assert sorted(onload_seen) == [2, 5]
  assert offload_seen == [7]


def test_layerwise_reap_skips_consumed_pending_target_events() -> None:
  from cache_dit.offload.layerwise import LayerwiseOffloadHandle
  from cache_dit.offload.layerwise import _LayerwiseTarget

  class _Event:

    def __init__(self) -> None:
      self.queries = 0

    def query(self) -> bool:
      self.queries += 1
      return True

  handle = object.__new__(LayerwiseOffloadHandle)
  target = _LayerwiseTarget(name="t", module=torch.nn.Identity(), index=0)
  handle.targets = [target]
  handle._init_runtime_bookkeeping()
  event = _Event()
  target.pending_onload_event = event
  calls: list[int] = []
  handle._reap_completed_onload = lambda item: calls.append(item.index)
  handle._reap_completed_offload = lambda item: calls.append(item.index)
  handle._reap_completed_transfers()
  assert calls == []
  assert event.queries == 0
