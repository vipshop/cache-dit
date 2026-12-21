"""CPU coverage for every legacy PatchFunctor pass migrated to a v2 normalized surface.

Each family builds a tiny random-weight diffusers/cache-dit transformer on CPU (no weights are
downloaded), resolves its registry adapter, and checks the normalized-v2 contract end to end:

* every legacy pass file has a registered v2-normalized surface and pass recipe;
* enabling v2 applies the pass without `_is_patched`, preserves `state_dict` keys and records the
  normalized surface in `NormalizationRecord`;
* disable -> enable is reentrant and keeps the same normalized surface;
* `max_cached_steps=0` is bit-exact with an independent stock copy and real cache hits really
  skip blocks (checked for the families with simple single-forward inputs here; the dedicated
  basic/kv/stream/state suites cover the model-specific KV/auxiliary paths as well);
* `auto=True` (deferred pipeline probe and eager transformer-only probe) lands on the same
  normalized surface as the registered adapter.
"""

import copy
import dataclasses
import sys
from pathlib import Path

import pytest
import torch
from diffusers import DiffusionPipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_cache_v2_basic_functors as basic  # noqa: E402
import test_cache_v2_kv_functors as kv  # noqa: E402
import test_cache_v2_state_functors as state  # noqa: E402
import test_cache_v2_stream_functors as stream  # noqa: E402

import cache_dit  # noqa: E402
from cache_dit import DBCacheConfig  # noqa: E402
from cache_dit.caching.block_adapters import BlockAdapter, BlockAdapterRegister  # noqa: E402
from cache_dit.normalization import (  # noqa: E402
  MOTIF_VIDEO_CP_PASS, QWEN_IMAGE21_CACHE_PASS, WAN_ANIMATE_2_CP_PASS, NormalizationGuardError,
  PassRef, get_default_registry, validate_normalization_record, validate_surface_compatibility,
)


def _config(**overrides):
  config = DBCacheConfig(
    mode="v2",
    num_inference_steps=4,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=0,
    max_cached_steps=0,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )
  for name, value in overrides.items():
    setattr(config, name, value)
  return config


def _basic_case(family):
  transformer, _ = basic._build(family)
  return transformer, BlockAdapterRegister.get_adapter(transformer), {}


def _kv_case(name, pipeline_cls, **overrides):
  transformer = kv._FAMILIES[name].build()
  adapter = BlockAdapterRegister.get_adapter(pipeline_cls(transformer))
  return transformer, adapter, overrides


def _stream_case(build, pipeline_cls):
  transformer = build()
  return transformer, BlockAdapterRegister.get_adapter(pipeline_cls(transformer)), {}


def _state_case(build):
  transformer = build()
  return transformer, BlockAdapterRegister.get_adapter(transformer), {}


def _qwen21_case():
  from cache_dit.caching.parallel_request import (reset_requested_parallel_axes,
                                                  set_requested_parallel_axes)

  transformer = kv._qwen_image21()
  pipe = kv.QwenImage21CachePipeline(transformer)
  token = set_requested_parallel_axes(frozenset({"cp_ulysses"}))
  try:
    adapter = BlockAdapterRegister.get_adapter(pipe)
  finally:
    reset_requested_parallel_axes(token)
  return transformer, adapter, {}


_CASES = {
  "dit.v2":
  lambda: _basic_case("dit"),
  "flux.v2":
  lambda: _basic_case("flux"),
  "chroma.v2":
  lambda: _basic_case("chroma"),
  "cosmos3.v2":
  lambda: _basic_case("cosmos"),
  "hidream.v2":
  lambda: _basic_case("hidream"),
  "hunyuan_dit.v2":
  lambda: _basic_case("hunyuan"),
  "qwen_image_controlnet.v2":
  lambda: _kv_case("qwen_image_controlnet", kv.QwenImageControlNetCachePipeline),
  "qwen_image21":
  _qwen21_case,
  "wan_vace.v2":
  lambda: _kv_case("wan_vace", kv.WanVACECachePipeline, enable_separate_cfg=True),
  "wan_animate_2.v2":
  lambda: _kv_case("wan_animate2", kv.WanAnimate2CachePipeline, enable_separate_cfg=True),
  "ltx2.v2":
  lambda: _kv_case("ltx2", kv.LTX2CachePipeline),
  "bria_fibo.v2":
  lambda: _stream_case(stream._build_bria_fibo, stream.BriaFiboCachePipeline),
  "bria_fibo2.v2":
  lambda: _stream_case(stream._build_bria_fibo2, stream.BriaFibo2CachePipeline),
  "motif_video.v2":
  lambda: _stream_case(stream._build_motif_video, stream.MotifVideoCachePipeline),
  "zimage_controlnet.v2":
  lambda: _stream_case(stream._build_zimage, stream.ZImageControlNetCachePipeline),
  "glm_image.v2":
  lambda: _state_case(state._tiny_glm_image),
  "ernie_image.v2":
  lambda: _state_case(state._tiny_ernie_image),
  "sana_wm_refiner.v2":
  lambda: _state_case(state._tiny_refiner),
}

_EXPECTED_PASS = {
  "qwen_image21": QWEN_IMAGE21_CACHE_PASS,
  **{
    name: PassRef(name, 1)
    for name in _CASES if name != "qwen_image21"
  },
}

_EXPECTED_FIELDS = {
  "flux.v2": {
    "force_compute_inputs":
    frozenset({"controlnet_block_samples", "controlnet_single_block_samples"}),
  },
  "chroma.v2": {
    "force_compute_inputs":
    frozenset({"controlnet_block_samples", "controlnet_single_block_samples"}),
  },
  "cosmos3.v2": {
    "hidden_name": "gen_seq",
    "encoder_name": "und_seq",
    "hidden_output_index": 1,
  },
  "hidream.v2": {
    "readonly_names": frozenset({"llama31_encoder_hidden_states"}),
  },
  "hunyuan_dit.v2": {
    "force_compute_inputs": frozenset({"controlnet_block_samples"}),
  },
  "qwen_image_controlnet.v2": {
    "force_compute_inputs":
    frozenset({"controlnet_block_samples", "controlnet_single_block_samples"}),
  },
  "wan_vace.v2": {
    "force_compute_inputs": frozenset(),
  },
  "wan_animate_2.v2": {
    "encoder_name": None,
    "allow_conditional_skips": True,
    "allowed_kv_modes": frozenset({"extract", "cached"}),
    "force_compute_kv_modes": frozenset({"extract"}),
    "auxiliary_kv_modes": frozenset({"extract"}),
    "allowed_parallel_axes": frozenset({"cp_ulysses", "tp"}),
    "required_passes_by_axis": (("cp_ulysses", WAN_ANIMATE_2_CP_PASS), ),
  },
  "ltx2.v2": {
    "encoder_name":
    "audio_hidden_states",
    "readonly_names":
    frozenset({"encoder_hidden_states", "audio_encoder_hidden_states"}),
    "auxiliary_inputs":
    frozenset({"isolate_modalities", "spatio_temporal_guidance_blocks", "perturbation_mask"}),
    "auxiliary_geometry_inputs":
    frozenset({"video_coords"}),
  },
  "bria_fibo2.v2": {
    "hidden_name": "x",
    "encoder_name": None,
  },
  "motif_video.v2": {
    "allowed_parallel_axes": frozenset({"cp_ulysses", "tp"}),
    "required_passes_by_axis": (("cp_ulysses", MOTIF_VIDEO_CP_PASS), ),
  },
  "zimage_controlnet.v2": {
    "hidden_name": "x",
    "encoder_name": None,
    "force_compute_inputs": frozenset({"controlnet_block_samples"}),
  },
  "glm_image.v2": {
    "allowed_kv_modes": frozenset({None, "write", "read", "skip"}),
    "force_compute_kv_modes": frozenset({"write"}),
    "kv_mode_input": "kv_caches",
    "kv_mode_attribute": "mode",
    "refresh_on_mode_transition": True,
    "refresh_kv_modes": frozenset({"read"}),
  },
  "ernie_image.v2": {
    "hidden_name": "x",
    "encoder_name": None,
  },
  "sana_wm_refiner.v2": {
    "allowed_kv_modes":
    frozenset({None, "inject", "capture_pre_rope", "inject_and_capture_post_rope"}),
    "force_compute_kv_modes":
    frozenset({"capture_pre_rope", "inject_and_capture_post_rope"}),
    "auxiliary_kv_modes":
    frozenset({"capture_pre_rope"}),
    "refresh_on_mode_transition":
    True,
  },
}

_EXPECTED_SURFACE_ID = {
  **{
    name: name
    for name in _CASES
  },
  "qwen_image21": "qwen_image21.cp",
}

_CP_AXES = frozenset({"cp_ulysses", "cp_ring"})
_ALL_AXES = frozenset({"cp_ulysses", "cp_ring", "tp"})
_CP_ULYSSES_TP = frozenset({"cp_ulysses", "tp"})
_EXPECTED_AXES = {
  "dit.v2": _CP_AXES,
  "flux.v2": _ALL_AXES,
  "chroma.v2": _ALL_AXES,
  "cosmos3.v2": frozenset(),
  "hidream.v2": frozenset(),
  "hunyuan_dit.v2": frozenset({"tp"}),
  "qwen_image_controlnet.v2": _CP_ULYSSES_TP,
  "qwen_image21.cp": _CP_ULYSSES_TP,
  "wan_vace.v2": _ALL_AXES,
  "wan_animate_2.v2": _CP_ULYSSES_TP,
  "ltx2.v2": _ALL_AXES,
  "bria_fibo.v2": _CP_ULYSSES_TP,
  "bria_fibo2.v2": _CP_ULYSSES_TP,
  "motif_video.v2": _CP_ULYSSES_TP,
  "zimage_controlnet.v2": _ALL_AXES,
  "glm_image.v2": frozenset({"tp"}),
  "ernie_image.v2": _CP_ULYSSES_TP,
  "sana_wm_refiner.v2": frozenset(),
}


@pytest.mark.parametrize("family", list(_CASES))
def test_normalized_v2_surface_contract_lifecycle(family):
  transformer, adapter, overrides = _CASES[family]()
  recipe = adapter.v2_normalization
  surface = adapter.v2_contract.normalized_surface
  assert recipe is not None, f"{family} adapter has no v2_normalization recipe"
  assert recipe.surface == surface
  assert surface.surface_id == _EXPECTED_SURFACE_ID[family]
  assert surface.allowed_parallel_axes == _EXPECTED_AXES[surface.surface_id]
  assert surface.required_passes == (_EXPECTED_PASS[family], )
  validate_surface_compatibility(adapter.v2_contract)

  pass_ref = _EXPECTED_PASS[family]
  assert pass_ref in recipe.passes
  pass_cls = get_default_registry().get_pass_class(pass_ref)
  assert pass_cls().ref == pass_ref
  capabilities = pass_cls.capabilities
  assert "v2-normalized" in capabilities.modes
  assert "cache" in capabilities.uses
  assert capabilities.topology == "preserve"
  assert capabilities.state_dict_policy == "unchanged"

  for name, expected in _EXPECTED_FIELDS.get(_EXPECTED_SURFACE_ID[family], {}).items():
    assert getattr(surface, name) == expected, f"{family} surface.{name}"

  keys_before = set(transformer.state_dict().keys())
  config = _config(**overrides)
  cache_dit.enable_cache(adapter, cache_config=config)
  record = transformer._cache_dit_normalization
  assert record.surface_id == surface.surface_id
  assert set(recipe.passes) <= set(record.applied_passes)
  assert not getattr(transformer, "_is_patched", False)
  assert set(transformer.state_dict().keys()) == keys_before
  validate_normalization_record(transformer, adapter.v2_contract)

  cache_dit.disable_cache(adapter)
  assert not hasattr(transformer, "_cache_dit_instrumentation")
  cache_dit.enable_cache(adapter, cache_config=config)
  assert transformer._cache_dit_normalization.surface_id == surface.surface_id
  cache_dit.disable_cache(adapter)


def test_echo_uses_the_ltx2_normalized_surface():
  transformer = kv._ltx2()
  adapter = BlockAdapterRegister.get_adapter(kv.EchoCachePipeline(transformer))
  assert adapter.v2_contract.normalized_surface.surface_id == "ltx2.v2"
  assert adapter.v2_normalization is not None


def _assert_equal_output(actual, expected):
  if isinstance(expected, torch.Tensor):
    assert torch.equal(actual, expected)
  elif isinstance(expected, (list, tuple)):
    assert isinstance(actual, (list, tuple)) and len(actual) == len(expected)
    for left, right in zip(actual, expected):
      _assert_equal_output(left, right)
  elif isinstance(expected, dict):
    for key, value in expected.items():
      _assert_equal_output(actual[key], value)


def _assert_close_output(actual, expected, atol=1e-5):
  if isinstance(expected, torch.Tensor):
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=atol)
  elif isinstance(expected, (list, tuple)):
    assert isinstance(actual, (list, tuple)) and len(actual) == len(expected)
    for left, right in zip(actual, expected):
      _assert_close_output(left, right, atol)
  elif isinstance(expected, dict):
    for key, value in expected.items():
      _assert_close_output(actual[key], value, atol)


@pytest.mark.parametrize("family", ["dit", "flux", "chroma", "cosmos", "hidream", "hunyuan"])
def test_basic_family_normalized_mc0_and_cache_hits(family):
  stock, inputs = basic._build(family)
  with torch.no_grad():
    expected = basic._flat(stock(**inputs))

  cached, cached_inputs = basic._build(family)
  adapter = basic._enable(cached, "v2", max_cached_steps=0)
  try:
    assert cached._cache_dit_normalization.surface_id.endswith(".v2")
    for _ in range(2):
      _assert_equal_output(basic._run(cached, cached_inputs), expected)
    assert basic._total(cached, "cached_steps") == 0
    assert basic._total(cached, "compute_blocks") == basic._total(cached, "dispatch_blocks")
  finally:
    cache_dit.disable_cache(adapter)

  hit, hit_inputs = basic._build(family)
  adapter = basic._enable(hit, "v2")
  try:
    passes = 4
    for _ in range(passes):
      _assert_close_output(basic._run(hit, hit_inputs), expected)
    assert basic._total(hit, "forced_compute_passes") == 0
    assert basic._total(hit, "cached_steps") > 0
    assert basic._total(hit, "compute_blocks") < basic._total(hit, "dispatch_blocks")
    assert basic._total(hit, "decisions") == passes * len(basic._stats(hit))
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("family", ["BriaFibo", "BriaFibo2", "MotifVideo", "ZImage"])
def test_stream_family_normalized_mc0_and_cache_hits(family):
  specs = {
    "BriaFibo": (stream._build_bria_fibo, stream._bria_fibo_steps, stream.BriaFiboCachePipeline),
    "BriaFibo2":
    (stream._build_bria_fibo2, stream._bria_fibo2_steps, stream.BriaFibo2CachePipeline),
    "MotifVideo":
    (stream._build_motif_video, stream._motif_video_steps, stream.MotifVideoCachePipeline),
    "ZImage": (stream._build_zimage, stream._zimage_steps, stream.ZImageCachePipeline),
  }
  build, steps_fn, pipe_cls = specs[family]
  transformer = build()
  steps = steps_fn()
  expected = stream._stock_outputs(transformer, steps)
  cached = build()
  pipe = pipe_cls(cached)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  cache_dit.enable_cache(adapter, cache_config=stream._config(len(steps), max_cached_steps=0))
  try:
    actual = stream._loop(pipe, steps)
    for got, want in zip(actual, expected):
      _assert_equal_output(got, want)
    for coordinator in cached._cache_dit_v2_installer.coordinators:
      stats = coordinator.stats()
      assert stats["cached_steps"] == 0
      assert stats["compute_blocks"] == stats["dispatch_blocks"]
  finally:
    cache_dit.disable_cache(adapter)

  base = steps_fn()[0]
  repeat = 5 if family == "MotifVideo" else stream._NUM_STEPS
  hit_steps = [copy.deepcopy(base) for _ in range(repeat)]
  hit = build()
  expected_hit = stream._stock_outputs(hit, hit_steps)
  pipe = pipe_cls(hit)
  adapter = BlockAdapterRegister.get_adapter(pipe)
  cache_dit.enable_cache(
    adapter,
    cache_config=stream._config(repeat, max_continuous_cached_steps=1),
  )
  try:
    actual = stream._loop(pipe, hit_steps)
    stream._assert_close(actual, expected_hit, f"{family} normalized hit diverged from stock")
    coordinators = hit._cache_dit_v2_installer.coordinators
    assert any(coordinator.stats()["cached_steps"] > 0 for coordinator in coordinators)
    for coordinator in coordinators:
      stats = coordinator.stats()
      assert stats["compute_blocks"] < stats["dispatch_blocks"]
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("family", ["ernie", "glm", "sana_refiner"])
def test_state_family_normalized_mc0_and_cache_hits(family):
  if family == "ernie":
    build, inputs_fn = state._tiny_ernie_image, state._ernie_inputs
  elif family == "glm":
    build, inputs_fn = state._tiny_glm_image, state._glm_inputs
  else:
    build, inputs_fn = state._tiny_refiner, None

  reference = build()
  inputs = state._refiner_inputs(reference) if inputs_fn is None else inputs_fn()
  expected = state._run(reference, inputs)[0]

  cached = build()
  adapter = BlockAdapterRegister.get_adapter(cached)
  cache_dit.enable_cache(adapter, cache_config=state._config("v2"))
  try:
    for _ in range(2):
      assert torch.equal(state._run(cached, inputs)[0], expected)
  finally:
    cache_dit.disable_cache(adapter)

  hit = build()
  adapter = BlockAdapterRegister.get_adapter(hit)
  cache_dit.enable_cache(adapter, cache_config=state._config("v2", max_cached_steps=-1))
  try:
    for _ in range(4):
      torch.testing.assert_close(state._run(hit, inputs)[0], expected, rtol=0.0, atol=1e-5)
    stats = hit._cache_dit_v2_installer.coordinators[0].stats()
    assert stats["cached_steps"] > 0
    assert stats["compute_blocks"] < stats["dispatch_blocks"]
  finally:
    cache_dit.disable_cache(adapter)


def test_normalized_v2_auto_deferred_probe_keeps_surface():
  transformer = stream._build_bria_fibo2()
  pipe = stream.BriaFibo2CachePipeline(transformer)
  steps = [copy.deepcopy(stream._bria_fibo2_steps()[0]) for _ in range(3)]
  config = DBCacheConfig(
    mode="v2",
    num_inference_steps=3,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=1,
    max_continuous_cached_steps=1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
  )
  cache_dit.enable_cache(pipe, cache_config=config, auto=True, probe_fake=False)
  try:
    outputs = stream._loop(pipe, steps)
    assert all(torch.isfinite(output).all() for output in outputs)
    assert transformer._cache_dit_normalization.surface_id == "bria_fibo2.v2"
    assert not getattr(transformer, "_is_patched", False)
  finally:
    cache_dit.disable_cache(pipe)


def test_normalized_v2_auto_eager_transformer_probe_keeps_surface():
  transformer, _ = basic._build("flux")
  config = DBCacheConfig(
    mode="v2",
    num_inference_steps=2,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=0,
    max_cached_steps=0,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
  )
  cache_dit.enable_cache(transformer, cache_config=config, auto=True, probe_fake=False)
  try:
    assert transformer._cache_dit_normalization.surface_id == "flux.v2"
    assert not getattr(transformer, "_is_patched", False)
  finally:
    cache_dit.disable_cache(transformer)


def test_surface_scheduling_fields_drive_v2_contract_and_reject_conflicts():
  from cache_dit import ForwardPattern
  from cache_dit.caching.v2.contracts import BlockContract, V2Contract
  from cache_dit.normalization import NormalizedModelContract

  fields = {
    "force_compute_all": True,
    "force_compute_inputs": frozenset({"control_hidden_states"}),
    "auxiliary_inputs": frozenset({"spatio_temporal_guidance_blocks"}),
    "geometry_inputs": frozenset({"img_shapes"}),
    "auxiliary_geometry_inputs": frozenset({"video_coords"}),
    "force_compute_kv_modes": frozenset({"extract"}),
    "auxiliary_kv_modes": frozenset({"capture_pre_rope"}),
    "refresh_on_mode_transition": True,
    "refresh_kv_modes": frozenset({"inject"}),
  }
  surface = NormalizedModelContract(surface_id="probe.v2", **fields)
  contract = BlockContract(ForwardPattern.Pattern_3, V2Contract(normalized_surface=surface))
  for name, expected in fields.items():
    assert getattr(contract, name) == expected, name
  validate_surface_compatibility(V2Contract(normalized_surface=surface))
  validate_surface_compatibility(V2Contract(normalized_surface=surface, **fields))

  for name, value in fields.items():
    conflicting_value = (False if isinstance(value, bool) else frozenset({"other"}))
    conflicting_surface = dataclasses.replace(surface, **{name: conflicting_value})
    conflict = V2Contract(normalized_surface=conflicting_surface, **{name: value})
    with pytest.raises(NormalizationGuardError, match=name):
      validate_surface_compatibility(conflict)


def test_glm_image_surface_kv_policy_drives_coordinator_not_the_stock_contract():
  import dataclasses

  from diffusers.models.transformers.transformer_glm_image import GlmImageKVCache

  transformer = state._tiny_glm_image()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.v2_contract.normalized_surface.surface_id == "glm_image.v2"
  adapter.v2_contract = dataclasses.replace(
    adapter.v2_contract,
    allowed_kv_modes=None,
    force_compute_kv_modes=frozenset(),
    auxiliary_kv_modes=frozenset(),
    kv_mode_input=None,
    kv_mode_attribute="mode",
    refresh_on_mode_transition=False,
    refresh_kv_modes=None,
  )
  validate_surface_compatibility(adapter.v2_contract)
  cache_dit.enable_cache(adapter, cache_config=state._config("v2", max_cached_steps=-1))
  try:
    kv_caches = GlmImageKVCache(len(transformer.transformer_blocks))
    inputs = state._glm_inputs()

    def step(mode):
      kv_caches.set_mode(mode)
      before = state._stats(transformer)
      state._run(transformer, inputs, kv_caches=kv_caches)
      return state._delta(before, state._stats(transformer))

    write = step("write")
    assert write["forced_compute_passes"] == 1
    assert write["cached_steps"] == 0
    assert write["compute_blocks"] == 3
    first_read = step("read")
    assert first_read["compute_blocks"] == 3
    assert first_read["cached_steps"] == 0
    second_read = step("read")
    assert second_read["compute_blocks"] == 3
    assert second_read["cached_steps"] == 0
    repeated = step("read")
    assert repeated["cached_steps"] == 1
    assert repeated["compute_blocks"] < 3
  finally:
    cache_dit.disable_cache(adapter)


def test_attach_v2_normalization_is_idempotent_and_skips_explicit_or_patched():
  from cache_dit.caching.block_adapters.block_adapters import attach_v2_normalization
  from cache_dit.normalization import NormalizationRecipe

  transformer, _ = basic._build("dit")
  adapter = BlockAdapterRegister.get_adapter(transformer)
  surface = adapter.v2_contract.normalized_surface
  recipe = adapter.v2_normalization
  assert surface is not None and recipe is not None
  assert attach_v2_normalization(adapter) is adapter
  assert adapter.v2_contract.normalized_surface == surface
  assert adapter.v2_normalization == recipe

  explicit_transformer, _ = basic._build("dit")
  explicit = BlockAdapterRegister.get_adapter(explicit_transformer)
  custom_recipe = NormalizationRecipe(surface=surface, passes=recipe.passes)
  explicit.v2_contract = dataclasses.replace(explicit.v2_contract, normalized_surface=surface)
  explicit.v2_normalization = custom_recipe
  assert attach_v2_normalization(explicit) is explicit
  assert explicit.v2_normalization is custom_recipe

  patched_transformer, _ = basic._build("dit")
  patched_transformer._is_patched = True
  patched = BlockAdapterRegister.get_adapter(patched_transformer)
  assert patched.v2_normalization is None
  assert patched.v2_contract.normalized_surface.surface_id == "stock"

  from cache_dit import ForwardPattern
  from cache_dit.caching.block_adapters import BlockAdapter
  from cache_dit.caching.v2.contracts import V2Contract

  conflict_transformer, _ = basic._build("dit")
  conflict = BlockAdapter(
    transformer=conflict_transformer,
    blocks=conflict_transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    v2_contract=V2Contract(force_compute_all=True),
  )
  assert conflict.v2_normalization is None
  assert conflict.v2_contract.force_compute_all is True
  assert conflict.v2_contract.normalized_surface.surface_id == "stock"


def test_every_legacy_lowering_pass_module_has_a_v2_surface_or_explicit_recipe():
  from cache_dit.caching.v1 import lowering
  from cache_dit.normalization.passes.v2 import _PASS_BY_TARGET

  legacy_modules = {
    getattr(lowering, name).normalizer_cls.__module__.rsplit(".", 1)[-1]
    for name in lowering.__all__ if name not in {"PatchFunctor", "ImportErrorPatchFunctor"}
  }
  surfaces = {pass_cls().surface_contract().surface_id for pass_cls in _PASS_BY_TARGET.values()}
  assert len(legacy_modules) == 18
  assert legacy_modules == {
    *{surface_id.removesuffix(".v2")
      for surface_id in surfaces},
    "qwen_image21",
  }
  assert surfaces == {f"{module}.v2" for module in legacy_modules if module != "qwen_image21"}
  assert kv._FAMILIES["qwen_image21"] is not None


def test_parallel_normalization_passes_require_their_surface_pass():
  from cache_dit.normalization import MOTIF_VIDEO_CP_PASS, WAN_ANIMATE_2_CP_PASS

  motif_caps = get_default_registry().get_pass_class(MOTIF_VIDEO_CP_PASS).capabilities
  wan_caps = get_default_registry().get_pass_class(WAN_ANIMATE_2_CP_PASS).capabilities
  assert motif_caps.requires == (PassRef("motif_video.v2", 1), )
  assert wan_caps.requires == (PassRef("wan_animate_2.v2", 1), )
  assert motif_caps.modes == frozenset({"v2-normalized", "parallel"})
  assert wan_caps.modes == frozenset({"v2-normalized", "parallel"})


def test_normalized_v2_unknown_parallel_axis_rejected_when_surface_allows_none():
  from cache_dit import ForwardPattern
  from cache_dit.caching.v2.contracts import V2Contract
  from cache_dit.caching.v2.coordinator import BlockCoordinator
  from cache_dit.normalization import NormalizedModelContract

  transformer, _ = basic._build("flux")
  transformer._is_parallelized = True
  surface = NormalizedModelContract(surface_id="probe.v2", allowed_parallel_axes=frozenset())
  coordinator = BlockCoordinator(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    context_name="ctx",
    context_manager=None,
    cache_config=_config(),
    forward_pattern=ForwardPattern.Pattern_3,
    contract=V2Contract(normalized_surface=surface),
  )
  with pytest.raises(RuntimeError, match="allows no parallel axes"):
    coordinator.validate_parallel()


def test_required_surface_adapters_fail_closed_when_target_does_not_match():
  from diffusers import HiDreamImageTransformer2DModel

  transformer, _ = basic._build("hidream")

  class HiDreamImageTransformer2DModelSub(HiDreamImageTransformer2DModel):
    pass

  transformer.__class__ = HiDreamImageTransformer2DModelSub
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.v2_normalization is None
  assert "requires a registered normalized surface" in adapter.v2_unsupported_reason
  with pytest.raises(NotImplementedError, match="requires a registered normalized surface"):
    cache_dit.enable_cache(adapter, cache_config=_config())


def test_auto_on_custom_pipeline_propagates_required_surface_failure():
  from diffusers import HiDreamImageTransformer2DModel

  transformer, inputs = basic._build("hidream")

  class HiDreamImageTransformer2DModelSub(HiDreamImageTransformer2DModel):
    pass

  transformer.__class__ = HiDreamImageTransformer2DModelSub

  class CustomPipeline:

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self, steps=1, **kwargs):
      output = None
      for _ in range(steps):
        output = self.transformer(**kwargs)
      return output

  pipe = CustomPipeline(transformer)
  cache_dit.enable_cache(
    pipe,
    cache_config=_config(mode=None, num_inference_steps=1, max_cached_steps=-1),
    auto=True,
    probe_fake=False,
  )
  with pytest.raises(NotImplementedError, match="requires a registered normalized surface"):
    pipe(steps=1, **inputs)
  assert not getattr(transformer, "_is_cached", False)
  assert not hasattr(transformer, "_cache_dit_v2_installer")
  assert not hasattr(transformer, "_context_manager")
  with pytest.raises(NotImplementedError, match="requires a registered normalized surface"):
    pipe(steps=1, **inputs)


def test_auto_on_heterogeneous_denoisers_does_not_borrow_a_family_contract(caplog):
  import logging

  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter

  hidream, _ = basic._build("hidream")
  flux, _ = basic._build("flux")

  class CustomPipeline:

    def __init__(self):
      self.transformer = hidream
      self.transformer_2 = flux

    def __call__(self):
      raise NotImplementedError

  # This case only guards recipe resolution; pin legacy single-stack selection independently of it.
  adapter = AutoBlockAdapter(pipe=CustomPipeline(), stacks_policy="longest")
  with caplog.at_level(logging.WARNING):
    assert adapter._resolve_registered_adapter([hidream, flux]) is None
  assert adapter.v2_contract.normalized_surface.surface_id == "stock"
  assert adapter.v2_normalization is None
  assert "heterogeneous multi-denoiser" in caplog.text


def test_required_wan_vace_adapter_fails_closed_on_legacy_patched_parallel_transformer():
  from cache_dit.caching.v1.lowering import WanVACEPatchFunctor

  transformer = kv._wan_vace()
  WanVACEPatchFunctor().apply(transformer)
  transformer._is_parallelized = True
  assert getattr(transformer, "_is_patched", False)
  adapter = BlockAdapterRegister.get_adapter(kv.WanVACECachePipeline(transformer))
  assert adapter.v2_normalization is None
  assert "requires a registered normalized surface" in adapter.v2_unsupported_reason
  with pytest.raises(NotImplementedError, match="requires a registered normalized surface"):
    cache_dit.enable_cache(adapter, cache_config=_config())


def test_required_adapter_fails_closed_when_only_some_transformers_are_patched():
  from cache_dit import ForwardPattern
  from cache_dit.caching.block_adapters.block_adapters import BlockAdapter
  from cache_dit.caching.v1.lowering import WanVACEPatchFunctor

  patched = kv._wan_vace()
  WanVACEPatchFunctor().apply(patched)
  fresh = kv._wan_vace()
  assert getattr(patched, "_is_patched", False)
  assert not getattr(fresh, "_is_patched", False)
  adapter = BlockAdapter(
    transformer=[patched, fresh],
    blocks=[patched.blocks, fresh.blocks],
    forward_pattern=[ForwardPattern.Pattern_2, ForwardPattern.Pattern_2],
    v2_normalization_required=True,
  )
  assert adapter.v2_normalization is None
  assert "only some transformers" in adapter.v2_unsupported_reason


def test_wan_animate_2_cli_hook_skips_legacy_patch_only_for_v2():
  from types import SimpleNamespace

  from cache_dit.cli.models.wan import _wan_animate_2_post_init_hook

  v2_transformer = kv._wan_animate_2()
  _wan_animate_2_post_init_hook(SimpleNamespace(transformer=v2_transformer), cache_mode="v2")
  assert not getattr(v2_transformer, "_is_patched", False)

  auto_transformer = kv._wan_animate_2()
  _wan_animate_2_post_init_hook(SimpleNamespace(transformer=auto_transformer), auto=True)
  assert not getattr(auto_transformer, "_is_patched", False)

  v1_transformer = kv._wan_animate_2()
  _wan_animate_2_post_init_hook(
    SimpleNamespace(transformer=v1_transformer),
    cache_mode="v1",
    auto=True,
  )
  assert getattr(v1_transformer, "_is_patched", False) is True


def test_wan_animate_2_cli_model_forwards_auto_to_post_init_hook(monkeypatch):
  from types import SimpleNamespace

  from cache_dit.cli.models import wan

  args = SimpleNamespace(
    cache_mode=None,
    auto=True,
    init_distributed=False,
    num_inference_steps=None,
    height=None,
    width=None,
  )
  monkeypatch.setattr(wan, "_path", lambda hf_model_id, args: "unused")
  monkeypatch.setattr(wan, "_wan_animate_2_reference_image", lambda args, path: None)
  monkeypatch.setattr(wan, "_wan_animate_2_driving_video", lambda args, image: ([], None))
  seen = []

  def _hook(pipe, *, cache_mode=None, auto=False):
    seen.append((cache_mode, auto))

  monkeypatch.setattr(wan, "_wan_animate_2_post_init_hook", _hook)
  adapter = wan._wan_animate_2_model(args, "unused", object, steps=40)
  adapter.init_config.post_init_hook(object())
  assert seen == [(None, True)]


def test_minimax_h3_drop_lm_head_keeps_top_level_forward_callable():
  from types import SimpleNamespace

  from cache_dit.cli.models.minimax_h3 import _minimax_h3_drop_lm_head

  class _Conditioner(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.embed = torch.nn.Embedding(4, 8)
      self.lm_head = torch.nn.Linear(8, 16, bias=False)

    def forward(self, input_ids, logits_to_keep=1):
      hidden = self.embed(input_ids)
      return self.lm_head(hidden[:, -logits_to_keep:])

  text_encoder = _Conditioner()
  _minimax_h3_drop_lm_head(SimpleNamespace(text_encoder=text_encoder))
  assert isinstance(text_encoder.lm_head, torch.nn.Identity)
  assert list(text_encoder.lm_head.parameters()) == []
  assert text_encoder(torch.tensor([[1, 2]]), logits_to_keep=1).shape == (1, 1, 8)

  _minimax_h3_drop_lm_head(SimpleNamespace(text_encoder=text_encoder))
  assert isinstance(text_encoder.lm_head, torch.nn.Identity)
  _minimax_h3_drop_lm_head(SimpleNamespace(text_encoder=SimpleNamespace(lm_head=None)))
  _minimax_h3_drop_lm_head(SimpleNamespace(text_encoder=None))
  sentinel = object()
  non_module = SimpleNamespace(lm_head=sentinel)
  _minimax_h3_drop_lm_head(SimpleNamespace(text_encoder=non_module))
  assert non_module.lm_head is sentinel


def test_normalized_v2_model_rejects_in_place_v1_reenable():
  transformer, _ = basic._build("flux")
  adapter = BlockAdapterRegister.get_adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())
  cache_dit.disable_cache(adapter)
  with pytest.raises(ValueError, match="cannot apply a legacy v1 PatchFunctor"):
    cache_dit.enable_cache(
      adapter,
      cache_config=DBCacheConfig(
        mode="v1",
        num_inference_steps=4,
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        max_warmup_steps=0,
        max_cached_steps=0,
      ),
    )


def test_v1_auto_probe_ignores_the_normalized_surface_stream_names():
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter

  transformer, inputs = basic._build("cosmos")
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.v2_contract.normalized_surface.surface_id == "cosmos3.v2"
  auto = AutoBlockAdapter.from_legacy(
    adapter,
    probe_now=True,
    probe_fake=False,
    cache_mode="v1",
    probe_inputs=inputs,
  )
  assert auto._normalized_surface_for_probe() is None
  assert auto.blocks_name == ["layers"]
  assert auto.forward_pattern is not None


def test_normalized_v2_auto_eager_probe_applies_a_canonicalizing_recipe():
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter

  transformer, inputs = basic._build("hidream")
  # Keep this recipe test on its historical main stack; all-of-them selection is covered elsewhere.
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=inputs,
    probe_now=True,
    cache_mode="v2",
    probe_fake=False,
    stacks_policy="longest",
  )
  assert transformer._cache_dit_normalization.surface_id == "hidream.v2"
  assert adapter.v2_contract.normalized_surface.surface_id == "hidream.v2"
  assert adapter.v2_normalization is not None
  assert adapter.blocks_name == ["double_stream_blocks"]
  assert not getattr(transformer, "_is_patched", False)


def test_normalized_v2_auto_deferred_probe_applies_canonicalizing_recipes():

  class CustomDeferredPipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.register_modules(transformer=transformer)

    def __call__(self, steps=2, **kwargs):
      output = None
      for _ in range(steps):
        output = self.transformer(**kwargs)
      return output

  transformer, inputs = basic._build("hidream")
  pipe = CustomDeferredPipeline(transformer)
  config = DBCacheConfig(
    mode="v2",
    num_inference_steps=3,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
  )
  cache_dit.enable_cache(pipe, cache_config=config, auto=True, probe_fake=False)
  try:
    with torch.no_grad():
      output = pipe(steps=3, **inputs)
    assert torch.isfinite(output.sample).all()
    assert transformer._cache_dit_normalization.surface_id == "hidream.v2"
    assert not getattr(transformer, "_is_patched", False)
    stats = [
      coordinator.stats() for coordinator in transformer._cache_dit_v2_installer.coordinators
    ]
    assert sum(item["cached_steps"] for item in stats) > 0
    assert sum(item["compute_blocks"] for item in stats) < sum(item["dispatch_blocks"]
                                                               for item in stats)
    assert sum(item["forced_compute_passes"] for item in stats) == 0
  finally:
    cache_dit.disable_cache(pipe)

  wan_transformer = kv._wan_animate_2()
  wan_pipe = kv.WanAnimate2CachePipeline(wan_transformer)
  base_steps = kv._wan_animate_2_steps()
  kv_cache = base_steps[0]["kv_cache"]
  run_steps = [copy.deepcopy(base_steps[0]), copy.deepcopy(base_steps[1])]
  for step in run_steps:
    step["kv_cache"] = kv_cache
  for _ in range(3):
    step = copy.deepcopy(base_steps[1])
    step["kv_cache"] = kv_cache
    run_steps.append(step)
  wan_config = dataclasses.replace(config, num_inference_steps=len(run_steps))
  cache_dit.enable_cache(wan_pipe, cache_config=wan_config, auto=True, probe_fake=False)
  try:
    with torch.no_grad():
      outputs = wan_pipe(run_steps)

    def finite(value):
      if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
      if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
      return True

    assert len(outputs) == len(run_steps)
    assert all(finite(output) for output in outputs)
    assert wan_transformer._cache_dit_normalization.surface_id == "wan_animate_2.v2"
    assert not getattr(wan_transformer, "_is_patched", False)
    stats = [
      coordinator.stats() for coordinator in wan_transformer._cache_dit_v2_installer.coordinators
    ]
    assert sum(item["cached_steps"] for item in stats) > 0
    assert sum(item["compute_blocks"] for item in stats) < sum(item["dispatch_blocks"]
                                                               for item in stats)
  finally:
    cache_dit.disable_cache(wan_pipe)


class _AutoStepPipeline(DiffusionPipeline):
  """Minimal deferred-auto pipeline: one transformer forward per recorded pass."""

  def __init__(self, transformer):
    self.transformer = transformer

  def __call__(self, steps, **kwargs):
    return [self.transformer(**step) for step in steps]


class _GlmAutoPipeline(DiffusionPipeline):
  """Deferred-auto pipeline for GLM-Image that drives the shared KV cache modes."""

  def __init__(self, transformer):
    self.transformer = transformer

  def __call__(self, steps):
    from diffusers.models.transformers.transformer_glm_image import GlmImageKVCache

    kv_caches = GlmImageKVCache(len(self.transformer.transformer_blocks))
    outputs = []
    for mode in steps:
      kv_caches.set_mode(mode)
      outputs.append(self.transformer(**state._glm_inputs(), kv_caches=kv_caches))
    return outputs


class _RefinerAutoPipeline(DiffusionPipeline):
  """Deferred-auto pipeline for the SANA-WM refiner that drives the KV modes."""

  def __init__(self, transformer):
    self.transformer = transformer

  def __call__(self, steps):
    inputs = state._refiner_inputs(self.transformer)
    kv_cache = state._refiner_cache(self.transformer, inputs)
    outputs = []
    for mode in steps:
      outputs.append(self.transformer(**inputs, kv_cache=kv_cache, kv_cache_mode=mode))
    return outputs


def _auto_config(n_steps, **overrides):
  config = DBCacheConfig(
    mode="v2",
    num_inference_steps=n_steps,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
  )
  for name, value in overrides.items():
    setattr(config, name, value)
  return config


def _auto_basic_case(family, surface, blocks_name):
  transformer, inputs = basic._build(family)
  steps = [copy.deepcopy(inputs) for _ in range(4)]
  return _AutoStepPipeline(transformer), steps, surface, blocks_name, {}, {}


def _auto_kv_case(family,
                  pipeline_cls,
                  steps_fn,
                  surface,
                  blocks_name,
                  config=None,
                  auto_kwargs=None):
  transformer = kv._FAMILIES[family].build()
  return (pipeline_cls(transformer), steps_fn(), surface, blocks_name, config or {}, auto_kwargs
          or {})


def _auto_stream_case(build,
                      pipeline_cls,
                      steps_fn,
                      surface,
                      blocks_name,
                      config=None,
                      auto_kwargs=None):
  transformer = build()
  return (pipeline_cls(transformer), steps_fn(), surface, blocks_name, config or {}, auto_kwargs
          or {})


def _auto_state_case(name):
  if name == "ernie_image":
    transformer = state._tiny_ernie_image()
    return (_AutoStepPipeline(transformer), [state._ernie_inputs() for _ in range(4)],
            "ernie_image.v2", ["layers"], {}, {})
  if name == "glm_image":
    transformer = state._tiny_glm_image()
    return (_GlmAutoPipeline(transformer), ["write", "read", "read",
                                            "read"], "glm_image.v2", ["transformer_blocks"], {}, {})
  if name == "sana_wm_refiner":
    transformer = state._tiny_refiner()
    return (_RefinerAutoPipeline(transformer), ["capture_pre_rope", "inject", "inject", "inject"],
            "sana_wm_refiner.v2", ["transformer_blocks"], {}, {})
  raise KeyError(name)


def _auto_cases():
  return {
    "dit.v2":
    lambda: _auto_basic_case("dit", "dit.v2", ["transformer_blocks"]),
    "chroma.v2":
    lambda: _auto_basic_case("chroma", "chroma.v2",
                             ["transformer_blocks", "single_transformer_blocks"]),
    "cosmos3.v2":
    lambda: _auto_basic_case("cosmos", "cosmos3.v2", ["layers"]),
    "wan_vace.v2":
    lambda: _auto_kv_case("wan_vace",
                          kv.WanVACECachePipeline,
                          lambda: [copy.deepcopy(step) for step in kv._wan_vace_steps() * 2],
                          "wan_vace.v2", ["blocks"],
                          config={"enable_separate_cfg": True},
                          auto_kwargs={"stacks_policy": "longest"}),
    "ltx2.v2":
    lambda: _auto_kv_case("ltx2", kv.LTX2CachePipeline, kv._ltx2_steps, "ltx2.v2",
                          ["transformer_blocks"]),
    "echo.ltx2.v2":
    lambda:
    (kv.EchoCachePipeline(kv._ltx2()), kv._ltx2_steps(), "ltx2.v2", ["transformer_blocks"], {}, {}),
    "bria_fibo.v2":
    lambda: _auto_stream_case(stream._build_bria_fibo, stream.BriaFiboCachePipeline, stream.
                              _bria_fibo_steps, "bria_fibo.v2",
                              ["transformer_blocks", "single_transformer_blocks"]),
    "bria_fibo2.v2":
    lambda: _auto_stream_case(stream._build_bria_fibo2, stream.BriaFibo2CachePipeline, stream.
                              _bria_fibo2_steps, "bria_fibo2.v2", ["noise_refiner", "layers"]),
    "zimage_controlnet.v2":
    lambda: _auto_stream_case(
      stream._build_zimage, stream.ZImageControlNetCachePipeline, lambda: stream._zimage_steps(
        controlnet=False), "zimage_controlnet.v2", ["noise_refiner", "context_refiner", "layers"]),
    "ernie_image.v2":
    lambda: _auto_state_case("ernie_image"),
    "glm_image.v2":
    lambda: _auto_state_case("glm_image"),
    "sana_wm_refiner.v2":
    lambda: _auto_state_case("sana_wm_refiner"),
  }


def _spy_patch_functor(monkeypatch):
  from cache_dit.caching.v1.lowering import PatchFunctor

  applied = []
  original = PatchFunctor.apply

  def counted(self, transformer, *args, **kwargs):
    applied.append(type(self).__name__)
    return original(self, transformer, *args, **kwargs)

  monkeypatch.setattr(PatchFunctor, "apply", counted)
  return applied


def _flat_blocks_name(adapter):
  names = adapter.blocks_name
  if names and isinstance(names[0], (list, tuple)):
    names = names[0]
  return list(names)


@pytest.mark.parametrize("case_name", list(_auto_cases()))
def test_normalized_v2_auto_deferred_probe_covers_registered_families(case_name, monkeypatch):
  pipe, steps, surface, blocks_name, config_overrides, auto_kwargs = _auto_cases()[case_name]()
  applied = _spy_patch_functor(monkeypatch)
  cache_dit.enable_cache(pipe,
                         cache_config=_auto_config(len(steps), **config_overrides),
                         auto=True,
                         probe_fake=False,
                         **auto_kwargs)
  try:
    with torch.no_grad():
      outputs = pipe(steps)
    assert len(outputs) == len(steps)
    transformer = pipe.transformer
    adapter = getattr(pipe, "_cache_dit_auto_adapter", None)
    assert adapter is not None
    assert applied == []
    assert adapter.cache_mode == "v2"
    assert _flat_blocks_name(adapter) == blocks_name
    assert getattr(transformer, "_cache_dit_normalization", None) is not None
    assert transformer._cache_dit_normalization.surface_id == surface
    assert not getattr(transformer, "_is_patched", False)
    stats = [
      coordinator.stats() for coordinator in transformer._cache_dit_v2_installer.coordinators
    ]
    sizes = [len(stack) for stack in BlockAdapter.flatten(adapter.blocks)]
    assert len(stats) == len(sizes)
    for item, size in zip(stats, sizes):
      assert item["cached_steps"] > 0, f"{case_name}: {item}"
      if size == 1:
        assert item["compute_blocks"] == item["dispatch_blocks"], f"{case_name}: {item}"
      else:
        assert item["compute_blocks"] < item["dispatch_blocks"], f"{case_name}: {item}"
  finally:
    cache_dit.disable_cache(pipe)


def test_auto_v2_wan_vace_default_policy_refuses_the_vace_blocks_accumulation():
  transformer = kv._wan_vace()
  pipe = kv.WanVACECachePipeline(transformer)
  steps = kv._wan_vace_steps()
  with pytest.raises(ValueError, match=r"accumulates per-layer state"):
    cache_dit.enable_cache(pipe,
                           cache_config=_auto_config(len(steps), enable_separate_cfg=True),
                           auto=True,
                           probe_fake=False)
    try:
      with torch.no_grad():
        pipe(steps)
    finally:
      cache_dit.disable_cache(pipe)


def test_auto_v2_motif_video_shared_sliced_stack_fails_closed():
  transformer = stream._build_motif_video()
  pipe = stream.MotifVideoCachePipeline(transformer)
  steps = stream._motif_video_steps()
  with pytest.raises(ValueError, match=r"transforms 'hidden_states' between blocks"):
    cache_dit.enable_cache(pipe, cache_config=_auto_config(len(steps)), auto=True, probe_fake=False)
    try:
      with torch.no_grad():
        pipe(steps)
    finally:
      cache_dit.disable_cache(pipe)


def test_auto_v2_qwen_image_controlnet_residual_chain_fails_closed():
  transformer = kv._qwen_controlnet()
  pipe = kv.QwenImageControlNetCachePipeline(transformer)
  steps = kv._qwen_controlnet_steps()
  with pytest.raises(ValueError, match=r"transforms 'hidden_states' between blocks"):
    cache_dit.enable_cache(pipe, cache_config=_auto_config(len(steps)), auto=True, probe_fake=False)
    try:
      with torch.no_grad():
        pipe(steps)
    finally:
      cache_dit.disable_cache(pipe)


def test_auto_v2_sana_wm_stage1_requires_the_explicit_x_contract():
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter
  from cache_dit.caching.v2.contracts import V2Contract

  inputs = state._sana_wm_inputs()
  with pytest.raises(ValueError, match=r"No repeated block stack found"):
    AutoBlockAdapter(transformer=state._tiny_sana_wm(),
                     probe_inputs=inputs,
                     probe_now=True,
                     cache_mode="v2",
                     probe_fake=False)
  transformer = state._tiny_sana_wm()
  adapter = AutoBlockAdapter(transformer=transformer,
                             probe_inputs=inputs,
                             probe_now=True,
                             cache_mode="v2",
                             probe_fake=False,
                             v2_contract=V2Contract(hidden_name="x", encoder_name=None))
  assert adapter.blocks_name == ["blocks"]
  assert getattr(transformer, "_cache_dit_normalization", None) is None
  cache_dit.enable_cache(adapter, cache_config=_auto_config(3))
  try:
    with torch.no_grad():
      for _ in range(3):
        transformer(**inputs)
    stats = [
      coordinator.stats() for coordinator in transformer._cache_dit_v2_installer.coordinators
    ]
    assert len(stats) == 1
    assert stats[0]["cached_steps"] > 0
    assert stats[0]["compute_blocks"] < stats[0]["dispatch_blocks"]
  finally:
    cache_dit.disable_cache(adapter)


def test_auto_v2_zimage_controlnet_hinted_passes_force_compute():
  transformer = stream._build_zimage()
  pipe = stream.ZImageControlNetCachePipeline(transformer)
  steps = stream._zimage_steps(controlnet=True)
  cache_dit.enable_cache(pipe, cache_config=_auto_config(len(steps)), auto=True, probe_fake=False)
  try:
    with torch.no_grad():
      pipe(steps)
    stats = [
      coordinator.stats() for coordinator in transformer._cache_dit_v2_installer.coordinators
    ]
    assert stats
    assert all(item["dispatch_blocks"] > 0 for item in stats)
    assert all(item["forced_compute_passes"] > 0 for item in stats)
    assert all(item["cached_steps"] == 0 for item in stats)
    assert all(item["compute_blocks"] == item["dispatch_blocks"] for item in stats)
  finally:
    cache_dit.disable_cache(pipe)


def test_wan_vace_v1_gradient_checkpointing_recomputes_without_consuming_hints():
  family = kv._FAMILIES["wan_vace"]
  step = kv._wan_vace_steps()[0]

  def run(checkpointing: bool):
    torch.manual_seed(kv._WEIGHT_SEED)
    transformer = kv._wan_vace()
    if checkpointing:
      transformer.enable_gradient_checkpointing()
    transformer.gradient_checkpointing = checkpointing
    family.functor().apply(transformer)
    with torch.enable_grad():
      output = transformer(**copy.deepcopy(step))[0]
    return transformer, output

  reference_transformer, reference = run(False)
  checkpointed_transformer, checkpointed = run(True)
  torch.testing.assert_close(checkpointed, reference, rtol=0.0, atol=1e-5)
  checkpointed.sum().backward()
  assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
             for parameter in checkpointed_transformer.parameters())
  assert getattr(reference_transformer, "_is_patched", False)


def test_normalized_parallel_planners_install_required_passes_without_legacy_patch():
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers.bria_fibo2 import (
    BriaFibo2ContextParallelismPlanner, )
  from cache_dit.distributed.transformers.motif_video import (
    MotifVideoContextParallelismPlanner, )
  from cache_dit.distributed.transformers.wan_animate_2 import (
    WanAnimate2ContextParallelismPlanner, )
  from cache_dit.normalization import (ModelNormalizer, NormalizationContext)

  parallel = ParallelismConfig(ulysses_size=2)

  motif = stream._build_motif_video()
  ModelNormalizer().normalize(
    motif,
    (PassRef("motif_video.v2", 1), ),
    surface_id="motif_video.v2",
    context=NormalizationContext(mode="v2-normalized", surface_id="motif_video.v2"),
  )
  motif_plan = MotifVideoContextParallelismPlanner()._apply(motif, parallelism_config=parallel)
  assert MOTIF_VIDEO_CP_PASS in motif._cache_dit_normalization.applied_passes
  assert not getattr(motif, "_is_patched", False)
  assert "transformer_blocks.0" in motif_plan and "proj_out" in motif_plan

  wan = kv._FAMILIES["wan_animate2"].build()
  ModelNormalizer().normalize(
    wan,
    (PassRef("wan_animate_2.v2", 1), ),
    surface_id="wan_animate_2.v2",
    context=NormalizationContext(mode="v2-normalized", surface_id="wan_animate_2.v2"),
  )
  WanAnimate2ContextParallelismPlanner()._apply(wan, parallelism_config=parallel)
  assert WAN_ANIMATE_2_CP_PASS in wan._cache_dit_normalization.applied_passes
  assert not getattr(wan, "_is_patched", False)

  bria2 = stream._build_bria_fibo2()
  ModelNormalizer().normalize(
    bria2,
    (PassRef("bria_fibo2.v2", 1), ),
    surface_id="bria_fibo2.v2",
    context=NormalizationContext(mode="v2-normalized", surface_id="bria_fibo2.v2"),
  )
  bria2_plan = BriaFibo2ContextParallelismPlanner()._apply(bria2, parallelism_config=parallel)
  assert not getattr(bria2, "_is_patched", False)
  assert not hasattr(bria2, "_orig_layers")
  assert "layers.*" in bria2_plan and "layers.0" in bria2_plan


def test_v2_auto_explicit_compatible_contract_keeps_registered_surface():
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter
  from cache_dit.caching.v2.contracts import V2Contract

  transformer, inputs = basic._build("hidream")
  surface = BlockAdapterRegister.get_adapter(transformer).v2_contract.normalized_surface
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=inputs,
    probe_now=True,
    cache_mode="v2",
    probe_fake=False,
    stacks_policy="longest",
    v2_contract=V2Contract(readonly_names=surface.readonly_names),
  )
  assert adapter.v2_contract.normalized_surface.surface_id == "hidream.v2"
  assert adapter.v2_contract.readonly_names == surface.readonly_names
  assert adapter.v2_normalization is not None
  assert transformer._cache_dit_normalization.surface_id == "hidream.v2"
  assert adapter.v2_unsupported_reason is None


def test_v2_auto_explicit_conflicting_contract_fails_closed_for_required_surface():
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter
  from cache_dit.caching.v2.contracts import V2Contract

  transformer, inputs = basic._build("hidream")
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=inputs,
    probe_now=True,
    cache_mode="v2",
    probe_fake=False,
    stacks_policy="longest",
    v2_contract=V2Contract(force_compute_all=True),
  )
  assert adapter.v2_contract.normalized_surface.surface_id == "stock"
  assert adapter.v2_normalization is None
  assert "requires a registered normalized surface" in adapter.v2_unsupported_reason
  assert getattr(transformer, "_cache_dit_normalization", None) is None
  with pytest.raises(NotImplementedError, match="requires a registered normalized surface"):
    cache_dit.enable_cache(adapter, cache_config=_config())


def test_v2_auto_explicit_recipe_is_applied_before_probe():
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter

  transformer, inputs = basic._build("hidream")
  registered = BlockAdapterRegister.get_adapter(transformer)
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=inputs,
    probe_now=True,
    cache_mode="v2",
    probe_fake=False,
    stacks_policy="longest",
    v2_contract=registered.v2_contract,
    v2_normalization=registered.v2_normalization,
  )
  assert transformer._cache_dit_normalization.surface_id == "hidream.v2"
  assert adapter.v2_contract.normalized_surface.surface_id == "hidream.v2"
  assert adapter.v2_normalization is registered.v2_normalization


def test_v2_auto_optional_surface_conflict_keeps_explicit_contract():
  from cache_dit.caching.block_adapters.auto_block_adapters import AutoBlockAdapter
  from cache_dit.caching.v2.contracts import V2Contract

  transformer, inputs = basic._build("flux")
  adapter = AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=inputs,
    probe_now=True,
    cache_mode="v2",
    probe_fake=False,
    stacks_policy="longest",
    v2_contract=V2Contract(force_compute_all=True),
  )
  assert adapter.v2_contract.normalized_surface.surface_id == "stock"
  assert adapter.v2_contract.force_compute_all is True
  assert adapter.v2_normalization is None
  assert adapter.v2_unsupported_reason is None
  assert getattr(transformer, "_cache_dit_normalization", None) is None
