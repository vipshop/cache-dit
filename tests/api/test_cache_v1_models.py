"""CPU-only cache v1 model coverage for the current hot models.

Each model is simulated with a tiny real diffusers transformer (random weights, no checkpoint
downloads) and a minimal pipeline stub whose class name resolves through the registered
`BlockAdapterRegister` prefix. The current hot set is FLUX.1-dev, FLUX.2-klein-base-9B,
MiniMax-H3, Qwen-Image-2.1, flux-3-image-klein, Wan2.2-T2V-A14B-Diffusers and MiniMax-H3-Image.

Every case enables the legacy cache v1 through the public adapter path and checks:

* the model resolves to its intended registered adapter prefix;
* only the families with a registered v1 `PatchFunctor` (FLUX.1-dev and Qwen-Image 2.1) apply one
  and mark the transformer `_is_patched`; the others stay unpatched and never install a v2
  installer;
* real v1 cache hits happen (`_cached_steps` is non-empty on every denoiser, including both Wan2.2
  transformers) and cached outputs stay within float-reassociation tolerance of the stock forward.

A second parameterized test runs every model through `enable_cache(..., auto=True)`. Six models
probe and cache normally; Qwen-Image 2.1 must fail closed because its per-layer prefix KV cannot
survive the v1 cached-blocks wrapper without the registered `QwenImage21PatchFunctor`.
"""

import copy

import pytest
import torch
from diffusers import (
  DiffusionPipeline,
  Flux2Transformer2DModel,
  Flux3Transformer2DModel,
  FluxTransformer2DModel,
  MiniMaxH3ImageTransformer2DModel,
  MiniMaxH3Transformer3DModel,
  QwenImage21Transformer2DModel,
  WanTransformer3DModel,
)

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.v1.lowering import PatchFunctor
from cache_dit.envs import ENV

_PASSES = 4
_PDD_STEPS = 6
_HIT_ATOL = 1e-5


class _StepPipeline(DiffusionPipeline):
  """Minimal pipeline stub: the class name selects the registry adapter, `__call__` is the loop."""

  def __init__(self, transformer):
    self.transformer = transformer

  def __call__(self, steps, true_cfg_scale: float = 1.0):
    """Run one transformer forward per step.

    :param steps: Forward kwargs for each denoising pass, in execution order.
    :param true_cfg_scale: Sampling default read by the Qwen-Image 2.1 adapter; unused here.
    :returns: The output of every pass.
    """

    return [self.transformer(**step) for step in steps]


class FluxPipeline(_StepPipeline):
  """Pipeline stub routed to the `Flux` adapter (FLUX.1-dev)."""


class Flux2KleinPipeline(_StepPipeline):
  """Pipeline stub routed to the `Flux` adapter for FLUX.2-Klein (transformer class is Flux2)."""


class Flux3DistilledModularPipeline(_StepPipeline):
  """Pipeline stub routed to the `Flux3` adapter (flux-3-image-klein)."""


class QwenImage21Pipeline(_StepPipeline):
  """Pipeline stub routed to the `QwenImage21` adapter (Qwen-Image-2.1)."""


class MiniMaxH3ModularPipeline(_StepPipeline):
  """Pipeline stub routed to the `MiniMaxH3` adapter."""


class MiniMaxH3ImageModularPipeline(_StepPipeline):
  """Pipeline stub routed to the `MiniMaxH3Image` adapter."""


class WanPipeline(_StepPipeline):
  """Wan 2.2 pipeline stub with its high-noise and low-noise transformers."""

  def __init__(self, transformer, transformer_2):
    self.transformer = transformer
    self.transformer_2 = transformer_2

  def __call__(self, steps, true_cfg_scale: float = 1.0):
    """Run the staged high-noise then low-noise denoising schedule.

    :param steps: `(denoiser, kwargs)` pairs, where `denoiser` is `"high"` or `"low"`.
    :param true_cfg_scale: Unused sampling default kept for adapter signature probing.
    :returns: The output of every pass.
    """

    outputs = []
    for denoiser, step in steps:
      model = self.transformer if denoiser == "high" else self.transformer_2
      outputs.append(model(**step))
    return outputs


def _config():
  """Return the shared v1 cache policy: warmup one step, then cache identical passes.

  :returns: A `DBCacheConfig` in `mode="v1"`.
  """

  return DBCacheConfig(
    mode="v1",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    num_inference_steps=_PDD_STEPS,
    enable_separate_cfg=False,
  )


def _build_flux1_dev():
  """Build a tiny FLUX.1-dev transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  torch.manual_seed(0)
  transformer = FluxTransformer2DModel(
    patch_size=1,
    in_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=8,
    pooled_projection_dim=8,
    axes_dims_rope=[2, 2, 4],
  ).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    pooled_projections=torch.randn(1, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    img_ids=torch.zeros(4, 3),
    txt_ids=torch.zeros(3, 3),
    return_dict=False,
  )
  return FluxPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_flux2_klein_base_9b():
  """Build a tiny FLUX.2-Klein transformer on the stock `Flux2KleinPipeline` path.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  torch.manual_seed(0)
  transformer = Flux2Transformer2DModel(
    patch_size=1,
    in_channels=4,
    out_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=8,
    mlp_ratio=2.0,
    axes_dims_rope=(2, 2, 2, 2),
    guidance_embeds=True,
  ).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    img_ids=torch.zeros(4, 4),
    txt_ids=torch.zeros(3, 4),
    guidance=torch.tensor([1.0]),
    return_dict=False,
  )
  return Flux2KleinPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_flux3_image_klein():
  """Build a tiny FLUX.3 transformer and its joint-stack passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  torch.manual_seed(0)
  transformer = Flux3Transformer2DModel(
    in_channels=8,
    cond_in_channels=8,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=16,
    timestep_channels=8,
    mlp_ratio=2.0,
    axes_dims_rope=(2, 2, 2, 2),
  ).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 2, 16, generator=generator),
    timestep=torch.tensor([1.0]),
    img_ids=torch.zeros(4, 4),
    txt_ids=torch.zeros(2, 4),
    return_dict=False,
  )
  return Flux3DistilledModularPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_qwen_image_21():
  """Build a tiny Qwen-Image 2.1 transformer with its prefix-KV extract/cached schedule.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

  torch.manual_seed(0)
  transformer = QwenImage21Transformer2DModel(
    in_channels=4,
    context_in_dim=16,
    num_layers=2,
    num_attention_heads=2,
    attention_head_dim=8,
    axes_dims_rope=(2, 2, 4),
    mlp_ratio=2,
  ).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  text_len, grid = 5, 8
  img_mask = torch.zeros(1, text_len + grid * grid // 4, dtype=torch.bool)
  img_mask[:, text_len:] = True
  base = dict(
    hidden_states=torch.randn(1, grid * grid, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, text_len, 16, generator=generator),
    img_shapes=[[(1, grid, grid)]],
    img_mask=img_mask,
    return_dict=False,
  )
  kv_cache = QwenImage21KVCache(len(transformer.transformer_blocks))
  steps = [dict(base, timestep=torch.tensor([1.0]), kv_cache=kv_cache, kv_cache_mode="extract")]
  steps += [
    dict(base, timestep=torch.tensor([0.9]), kv_cache=kv_cache, kv_cache_mode="cached")
    for _ in range(_PASSES - 1)
  ]
  return QwenImage21Pipeline(transformer), steps


def _build_minimax_h3():
  """Build a tiny MiniMax-H3 packed video/audio transformer and its passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  torch.manual_seed(0)
  transformer = MiniMaxH3Transformer3DModel(
    num_attention_heads=4,
    attention_head_dim=8,
    hidden_size=32,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=64,
    in_channels=4,
    audio_in_channels=4,
    patch_size=(1, 2, 2),
    text_dim=8,
    freq_dim=8,
    time_embed_hidden_dim=32,
    time_embed_dim=16,
    rope_freq_dim=1,
  ).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  num_text, num_audio, num_video = 2, 2, 4
  length = num_text + num_audio + num_video
  text_indices = torch.arange(num_text)
  audio_indices = torch.arange(num_text, num_text + num_audio)
  video_indices = torch.arange(num_text + num_audio, length)
  token_tags = torch.empty(length, dtype=torch.long)
  token_tags[text_indices] = 1
  token_tags[audio_indices] = 2
  token_tags[video_indices] = 0
  timestep_indices = torch.zeros(length, dtype=torch.long)
  timestep_indices[video_indices[:2]] = 1
  step = dict(
    hidden_states=torch.randn(1, num_video, 16, generator=generator),
    audio_hidden_states=torch.randn(1, num_audio, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, num_text, 8, generator=generator),
    timestep=torch.tensor([0.5, 0.999]),
    timestep_indices=timestep_indices,
    token_tags=token_tags,
    position_ids=torch.zeros(length, 3),
    video_indices=video_indices,
    audio_indices=audio_indices,
    text_indices=text_indices,
    return_dict=False,
  )
  return MiniMaxH3ModularPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_minimax_h3_image():
  """Build a tiny MiniMax-H3-Image transformer and its per-step PDD head passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  torch.manual_seed(0)
  transformer = MiniMaxH3ImageTransformer2DModel(
    num_attention_heads=4,
    attention_head_dim=8,
    hidden_size=32,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=64,
    in_channels=4,
    patch_size=(1, 2, 2),
    text_dim=8,
    freq_dim=8,
    time_embed_hidden_dim=32,
    time_embed_dim=16,
    rope_freq_dim=1,
    num_pdd_heads=_PDD_STEPS,
  ).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  num_text, num_image = 2, 4
  length = num_text + num_image
  text_indices = torch.arange(num_text)
  image_indices = torch.arange(num_text, length)
  token_tags = torch.empty(length, dtype=torch.long)
  token_tags[text_indices] = 1
  token_tags[image_indices] = 0
  hidden_states = torch.randn(1, num_image, 16, generator=generator)
  encoder_hidden_states = torch.randn(1, num_text, 8, generator=generator)
  steps = [
    dict(
      hidden_states=hidden_states,
      encoder_hidden_states=encoder_hidden_states,
      timestep=torch.tensor([0.5]),
      timestep_indices=torch.zeros(length, dtype=torch.long),
      token_tags=token_tags,
      position_ids=torch.zeros(length, 3),
      image_indices=image_indices,
      text_indices=text_indices,
      pdd_step_index=index,
      return_dict=False,
    ) for index in range(_PDD_STEPS)
  ]
  return MiniMaxH3ImageModularPipeline(transformer), steps


def _build_wan22_t2v_a14b():
  """Build tiny Wan 2.2 high/low-noise transformers and a staged denoising schedule.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  torch.manual_seed(0)
  kwargs = dict(
    patch_size=(1, 2, 2),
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
    rope_max_seq_len=1024,
  )
  high_noise = WanTransformer3DModel(**kwargs).eval()
  low_noise = WanTransformer3DModel(**kwargs).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 1, 4, 4, generator=generator),
    timestep=torch.tensor([1.0]),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    return_dict=False,
  )
  steps = [("high", copy.deepcopy(step)) for _ in range(3)]
  steps += [("low", copy.deepcopy(step)) for _ in range(3)]
  return WanPipeline(high_noise, low_noise), steps


_CASES = {
  "FLUX.1-dev": ("Flux", _build_flux1_dev),
  "FLUX.2-klein-base-9B": ("Flux", _build_flux2_klein_base_9b),
  "MiniMax-H3": ("MiniMaxH3", _build_minimax_h3),
  "Qwen-Image-2.1": ("QwenImage21", _build_qwen_image_21),
  "flux-3-image-klein": ("Flux3", _build_flux3_image_klein),
  "Wan2.2-T2V-A14B-Diffusers": ("Wan", _build_wan22_t2v_a14b),
  "MiniMax-H3-Image": ("MiniMaxH3Image", _build_minimax_h3_image),
}

_EXPECTED_FUNCTORS = {
  "FLUX.1-dev": ["FluxPatchFunctor"],
  "FLUX.2-klein-base-9B": [],
  "MiniMax-H3": [],
  "Qwen-Image-2.1": ["QwenImage21PatchFunctor"],
  "flux-3-image-klein": [],
  "Wan2.2-T2V-A14B-Diffusers": [],
  "MiniMax-H3-Image": [],
}


def _pipeline_transformers(pipe):
  """Return every denoising transformer owned by a stub pipeline.

  :param pipe: Pipeline stub.
  :returns: List with `transformer`, plus `transformer_2` when present.
  """

  transformers = [pipe.transformer]
  secondary = getattr(pipe, "transformer_2", None)
  if secondary is not None:
    transformers.append(secondary)
  return transformers


def _spy_patch_functor(monkeypatch):
  """Record every `PatchFunctor.apply` call while keeping the real patching in place.

  :param monkeypatch: Pytest monkeypatch fixture.
  :returns: List of applied functor class names.
  """

  applied = []
  original = PatchFunctor.apply

  def counted(self, transformer, *args, **kwargs):
    applied.append(type(self).__name__)
    return original(self, transformer, *args, **kwargs)

  monkeypatch.setattr(PatchFunctor, "apply", counted)
  return applied


def _assert_close(actual, expected, label: str, atol: float = _HIT_ATOL):
  """Compare nested outputs against a stock reference with an absolute tolerance.

  :param actual: Cached output.
  :param expected: Stock reference output.
  :param label: Prefix for failure messages.
  :param atol: Absolute tolerance; cache hits only differ by float reassociation.
  """

  if isinstance(expected, torch.Tensor):
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=atol, msg=label)
    return
  if isinstance(expected, dict):
    assert set(actual) == set(expected), f"{label}: output keys differ"
    for key in expected:
      _assert_close(actual[key], expected[key], f"{label}.{key}", atol)
    return
  if isinstance(expected, (list, tuple)):
    assert isinstance(actual, (list, tuple)), f"{label}: output container type differs"
    assert len(actual) == len(expected), f"{label}: output arity differs"
    for index, (got, want) in enumerate(zip(actual, expected)):
      _assert_close(got, want, f"{label}[{index}]", atol)
    return
  assert actual == expected, f"{label}: non-tensor output differs"


@pytest.mark.parametrize("model", list(_CASES))
def test_cache_v1_hot_model_cpu_simulation(model, monkeypatch):
  """Run one hot model through the CPU cache v1 simulation and verify hits and numerics.

  :param model: Model key from `_CASES`.
  :param monkeypatch: Pytest monkeypatch fixture.
  """

  prefix, build = _CASES[model]
  monkeypatch.setattr(ENV, "CACHE_DIT_FLUX_ENABLE_DUMMY_BLOCKS", True)
  expected_functors = _EXPECTED_FUNCTORS[model]
  stock_pipe, stock_steps = build()
  with torch.no_grad():
    expected = stock_pipe(stock_steps)

  pipe, steps = build()
  matched, _ = BlockAdapterRegister._match_adapter(pipe)
  assert matched == prefix, f"{model} resolved to {matched}, expected {prefix}"
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert adapter is not None, f"{model} has no registered adapter"
  transformers = _pipeline_transformers(pipe)
  applied = _spy_patch_functor(monkeypatch)

  cache_dit.enable_cache(adapter, cache_config=_config())
  try:
    assert applied == expected_functors, f"{model} applied functors {applied}"
    expects_patch = bool(expected_functors)
    for transformer in transformers:
      assert bool(getattr(transformer, "_is_patched",
                          False)) == expects_patch, (f"{model} _is_patched mismatch")
      assert getattr(transformer, "_cache_dit_v2_installer", None) is None, f"{model} in v2"

    with torch.no_grad():
      actual = pipe(steps)
    _assert_close(actual, expected, model)

    for transformer in transformers:
      cached_steps = list(getattr(transformer, "_cached_steps", []))
      assert cached_steps, f"{model} v1 never hit the cache"
  finally:
    cache_dit.disable_cache(adapter)


_AUTO_PROBE_KWARGS = {
  # Keep this T2I-shaped smoke test on the main flow, matching the handwritten adapter's
  # deliberate exclusion of the image-conditioning stack.
  "flux-3-image-klein": {
    "exclude_blocks_names": ["mode_blocks.image_cond"]
  },
}


@pytest.mark.parametrize("model", list(_CASES))
def test_cache_v1_hot_model_auto_cpu_simulation(model, monkeypatch):
  """Run one hot model through `enable_cache(..., auto=True)` under cache v1.

  Qwen-Image 2.1 is refused because its per-layer prefix KV cannot survive the v1
  cached-blocks wrapper; the remaining six models probe and cache normally.

  :param model: Model key from `_CASES`.
  :param monkeypatch: Pytest monkeypatch fixture.
  """

  _, build = _CASES[model]
  monkeypatch.setattr(ENV, "CACHE_DIT_FLUX_ENABLE_DUMMY_BLOCKS", True)
  stock_pipe, stock_steps = build()
  with torch.no_grad():
    expected = stock_pipe(stock_steps)

  pipe, steps = build()
  transformers = _pipeline_transformers(pipe)
  applied = _spy_patch_functor(monkeypatch)
  if model == "Qwen-Image-2.1":
    try:
      with pytest.raises(ValueError, match="per-layer state"):
        cache_dit.enable_cache(pipe, cache_config=_config(), auto=True, probe_fake=False)
        with torch.no_grad():
          pipe(steps)
      assert applied == []
    finally:
      cache_dit.disable_cache(pipe)
    return

  returned = cache_dit.enable_cache(pipe,
                                    cache_config=_config(),
                                    auto=True,
                                    probe_fake=False,
                                    **_AUTO_PROBE_KWARGS.get(model, {}))
  assert returned is pipe
  try:
    with torch.no_grad():
      actual = pipe(steps)
    assert applied == [], f"{model} auto v1 applied PatchFunctor(s): {applied}"
    _assert_close(actual, expected, model)
    adapter = getattr(pipe, "_cache_dit_auto_adapter", None)
    assert adapter is not None, f"{model} auto=True did not install an AutoBlockAdapter"
    assert adapter.cache_mode == "v1", f"{model} explicit v1 auto cache was overridden"
    for transformer in transformers:
      assert not hasattr(transformer,
                         "_is_patched"), (f"{model} auto v1 marked the transformer patched")
      assert getattr(transformer, "_cache_dit_v2_installer",
                     None) is None, (f"{model} auto v1 installed v2")
      cached_steps = list(getattr(transformer, "_cached_steps", []))
      assert cached_steps, f"{model} auto v1 never hit the cache"
  finally:
    cache_dit.disable_cache(pipe)
