"""CPU-only cache v2 model coverage for hot models and the Wave 1 default-contract set.

Each model is simulated with a tiny real diffusers transformer (random weights, no checkpoint
downloads) and a minimal pipeline stub whose class name resolves through the registered
`BlockAdapterRegister` prefix. The hot set is FLUX.1-dev, FLUX.2-klein-base-9B, MiniMax-H3,
Qwen-Image-2.1, flux-3-image-klein, Wan2.2-T2V-A14B-Diffusers and MiniMax-H3-Image. The Wave 1
set (`_WAVE1_CASES`) covers default-only adapters: SD3, PixArt, Sana, Lumina, CogVideoX, Mochi,
AuraFlow, HunyuanDiT, CogView3Plus, CogView4, EasyAnimate, Allegro and OmniGen.

Every case enables cache v2 through the public adapter path and checks the same invariants:

* the model resolves to its intended registered adapter prefix;
* v2 never applies the family's legacy v1 `PatchFunctor`, keeps `state_dict` unchanged and never
  marks the transformer as `_is_patched`;
* real cache hits happen (`cached_steps > 0` and `compute_blocks < dispatch_blocks` on every
  selected stack; auto excludes one-block stacks because they have no skippable block);
* the cached outputs stay within float-reassociation tolerance of the stock forward;
* the model-specific v2 contract still holds: FLUX.1-dev runs on the `flux.v2` normalized surface,
  HunyuanDiT on `hunyuan_dit.v2`, Qwen-Image 2.1 forces its prefix-KV `extract` and first `cached`
  passes, and Wan2.2 gives each denoiser (`transformer` / `transformer_2`) its own v2 coordinator.

A second parameterized test runs every model through `enable_cache(..., auto=True)` (deferred
probe on the first inference, real probe tensors) and verifies the probed adapter still hits the
cache and matches the stock outputs. A third runs the Wave 1 set with `max_cached_steps=0` and
requires bit-exact stock outputs on the registered-adapter path.

Coverage ledger: the remaining default-only prefixes are intentionally not constructed yet
(long-tail Wave 2/3 models); the 14 `owned=True` prefixes can only be built from cache-dit's own
transformers, not diffusers classes, and `HunyuanDiTPAG` is unreachable because `HunyuanDiT`
shadows it in first-hit prefix matching. Do not mark them as covered without a real case here.
"""

import copy
import inspect
from types import SimpleNamespace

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
from cache_dit.caching.block_adapters import BlockAdapter, BlockAdapterRegister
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
  """Return the shared v2 cache policy: warmup one step, then cache identical passes.

  :returns: A `DBCacheConfig` in `mode="v2"`.
  """

  return DBCacheConfig(
    mode="v2",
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


class StableDiffusion3Pipeline(_StepPipeline):
  """Pipeline stub routed to the `StableDiffusion3` adapter (SD3)."""


class PixArtAlphaPipeline(_StepPipeline):
  """Pipeline stub routed to the `PixArt` adapter."""


class SanaPipeline(_StepPipeline):
  """Pipeline stub routed to the `Sana` adapter (non-WM variants)."""


class Lumina2Pipeline(_StepPipeline):
  """Pipeline stub routed to the `Lumina` adapter."""


class CogVideoXPipeline(_StepPipeline):
  """Pipeline stub routed to the `CogVideoX` adapter."""


class MochiPipeline(_StepPipeline):
  """Pipeline stub routed to the `Mochi` adapter."""


class AuraFlowPipeline(_StepPipeline):
  """Pipeline stub routed to the `AuraFlow` adapter."""


class HunyuanDiTPipeline(_StepPipeline):
  """Pipeline stub routed to the `HunyuanDiT` adapter (`hunyuan_dit.v2` surface)."""


class CogView3PlusPipeline(_StepPipeline):
  """Pipeline stub routed to the `CogView3Plus` adapter."""


class CogView4Pipeline(_StepPipeline):
  """Pipeline stub routed to the `CogView4` adapter."""


class EasyAnimatePipeline(_StepPipeline):
  """Pipeline stub routed to the `EasyAnimate` adapter."""


class AllegroPipeline(_StepPipeline):
  """Pipeline stub routed to the `Allegro` adapter."""


class OmniGenPipeline(_StepPipeline):
  """Pipeline stub routed to the `OmniGen` adapter."""


def _wave1_transformer(cls_name: str):
  """Import a Wave 1 diffusers transformer lazily so released diffusers can skip.

  :param cls_name: Transformer class name looked up on the `diffusers` module.
  :returns: The transformer class, or the whole case skips when it is unavailable.
  """

  diffusers = pytest.importorskip("diffusers")
  cls = getattr(diffusers, cls_name, None)
  if cls is None:
    pytest.skip(f"{cls_name} needs a diffusers build that provides it")
  return cls


def _build_sd3():
  """Build a tiny SD3 transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("SD3Transformer2DModel")
  torch.manual_seed(0)
  transformer = cls(sample_size=8,
                    patch_size=2,
                    in_channels=4,
                    num_layers=2,
                    attention_head_dim=8,
                    num_attention_heads=2,
                    joint_attention_dim=8,
                    caption_projection_dim=16,
                    pooled_projection_dim=8,
                    out_channels=4,
                    pos_embed_max_size=8).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    pooled_projections=torch.randn(1, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    return_dict=False,
  )
  return StableDiffusion3Pipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_pixart():
  """Build a tiny PixArt transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("PixArtTransformer2DModel")
  torch.manual_seed(0)
  transformer = cls(num_attention_heads=2,
                    attention_head_dim=8,
                    in_channels=4,
                    out_channels=4,
                    num_layers=2,
                    cross_attention_dim=8,
                    sample_size=8,
                    patch_size=2,
                    num_embeds_ada_norm=8,
                    norm_type="ada_norm_single").eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    encoder_attention_mask=torch.ones(1, 3),
    timestep=torch.tensor([1.0]),
    return_dict=False,
  )
  return PixArtAlphaPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_sana():
  """Build a tiny Sana transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("SanaTransformer2DModel")
  torch.manual_seed(0)
  transformer = cls(in_channels=4,
                    out_channels=4,
                    num_attention_heads=2,
                    attention_head_dim=8,
                    num_layers=2,
                    num_cross_attention_heads=2,
                    cross_attention_head_dim=8,
                    cross_attention_dim=16,
                    caption_channels=8,
                    sample_size=8,
                    patch_size=2).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    return_dict=False,
  )
  return SanaPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_lumina():
  """Build a tiny Lumina2 transformer (refiner stacks included) and its passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("Lumina2Transformer2DModel")
  torch.manual_seed(0)
  transformer = cls(sample_size=8,
                    patch_size=2,
                    in_channels=4,
                    out_channels=4,
                    hidden_size=32,
                    num_layers=2,
                    num_refiner_layers=1,
                    num_attention_heads=2,
                    num_kv_heads=2,
                    axes_dim_rope=[4, 4, 8],
                    axes_lens=[8, 8, 8],
                    cap_feat_dim=8).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    encoder_attention_mask=torch.ones(1, 3, dtype=torch.bool),
    return_dict=False,
  )
  return Lumina2Pipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_cogvideox():
  """Build a tiny CogVideoX transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("CogVideoXTransformer3DModel")
  torch.manual_seed(0)
  transformer = cls(num_attention_heads=2,
                    attention_head_dim=8,
                    in_channels=4,
                    out_channels=4,
                    num_layers=2,
                    text_embed_dim=8,
                    sample_width=8,
                    sample_height=8,
                    sample_frames=2,
                    patch_size=2,
                    patch_size_t=1,
                    max_text_seq_length=3).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 2, 4, 8, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    return_dict=False,
  )
  return CogVideoXPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_mochi():
  """Build a tiny Mochi transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("MochiTransformer3DModel")
  torch.manual_seed(0)
  transformer = cls(patch_size=2,
                    num_attention_heads=2,
                    attention_head_dim=8,
                    num_layers=2,
                    pooled_projection_dim=8,
                    in_channels=4,
                    out_channels=4,
                    text_embed_dim=8,
                    time_embed_dim=8,
                    max_sequence_length=3).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 1, 4, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    encoder_attention_mask=torch.ones(1, 3),
    timestep=torch.tensor([1.0]),
    return_dict=False,
  )
  return MochiPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_auraflow():
  """Build a tiny AuraFlow transformer (joint + single stacks) and its passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("AuraFlowTransformer2DModel")
  torch.manual_seed(0)
  transformer = cls(sample_size=8,
                    patch_size=2,
                    in_channels=4,
                    num_mmdit_layers=1,
                    num_single_dit_layers=2,
                    attention_head_dim=8,
                    num_attention_heads=2,
                    joint_attention_dim=8,
                    caption_projection_dim=16,
                    out_channels=4,
                    pos_embed_max_size=8).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    return_dict=False,
  )
  return AuraFlowPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_hunyuan_dit():
  """Build a tiny HunyuanDiT transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("HunyuanDiT2DModel")
  torch.manual_seed(0)
  transformer = cls(num_attention_heads=2,
                    attention_head_dim=4,
                    in_channels=4,
                    patch_size=2,
                    sample_size=8,
                    hidden_size=8,
                    num_layers=2,
                    learn_sigma=False,
                    cross_attention_dim=8,
                    cross_attention_dim_t5=8,
                    pooled_projection_dim=8,
                    text_len=3,
                    text_len_t5=2,
                    use_style_cond_and_image_meta_size=False).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    text_embedding_mask=torch.ones(1, 3, dtype=torch.bool),
    encoder_hidden_states_t5=torch.randn(1, 2, 8, generator=generator),
    text_embedding_mask_t5=torch.ones(1, 2, dtype=torch.bool),
    return_dict=False,
  )
  return HunyuanDiTPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_cogview3_plus():
  """Build a tiny CogView3Plus transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("CogView3PlusTransformer2DModel")
  torch.manual_seed(0)
  transformer = cls(patch_size=2,
                    in_channels=4,
                    num_layers=2,
                    attention_head_dim=8,
                    num_attention_heads=2,
                    out_channels=4,
                    text_embed_dim=8,
                    time_embed_dim=8,
                    condition_dim=8,
                    pos_embed_max_size=8,
                    sample_size=8).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    original_size=torch.tensor([[8, 8]]),
    target_size=torch.tensor([[8, 8]]),
    crop_coords=torch.tensor([[0, 0]]),
    return_dict=False,
  )
  return CogView3PlusPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_cogview4():
  """Build a tiny CogView4 transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("CogView4Transformer2DModel")
  torch.manual_seed(0)
  transformer = cls(patch_size=2,
                    in_channels=4,
                    num_layers=2,
                    attention_head_dim=8,
                    num_attention_heads=2,
                    out_channels=4,
                    text_embed_dim=8,
                    time_embed_dim=8,
                    condition_dim=8,
                    pos_embed_max_size=8,
                    sample_size=8,
                    rope_axes_dim=[2, 2, 4]).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    original_size=torch.tensor([[8, 8]]),
    target_size=torch.tensor([[8, 8]]),
    crop_coords=torch.tensor([[0, 0]]),
    return_dict=False,
  )
  return CogView4Pipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_easyanimate():
  """Build a tiny EasyAnimate transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("EasyAnimateTransformer3DModel")
  torch.manual_seed(0)
  transformer = cls(num_attention_heads=2,
                    attention_head_dim=16,
                    in_channels=4,
                    out_channels=4,
                    patch_size=2,
                    sample_width=8,
                    sample_height=8,
                    num_layers=2,
                    mmdit_layers=1,
                    text_embed_dim=8,
                    text_embed_dim_t5=8).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 1, 8, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    encoder_hidden_states_t5=torch.randn(1, 2, 8, generator=generator),
    return_dict=False,
  )
  return EasyAnimatePipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_allegro():
  """Build a tiny Allegro transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("AllegroTransformer3DModel")
  torch.manual_seed(0)
  transformer = cls(patch_size=2,
                    patch_size_t=1,
                    num_attention_heads=2,
                    attention_head_dim=8,
                    in_channels=4,
                    out_channels=4,
                    num_layers=2,
                    cross_attention_dim=16,
                    sample_height=8,
                    sample_width=8,
                    sample_frames=1,
                    caption_channels=8).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 1, 8, 8, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    return_dict=False,
  )
  return AllegroPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


def _build_omnigen():
  """Build a tiny OmniGen transformer and its repeated passes.

  :returns:`(pipeline, steps)` ready to run on CPU.
  """

  cls = _wave1_transformer("OmniGenTransformer2DModel")
  torch.manual_seed(0)
  transformer = cls(in_channels=4,
                    patch_size=2,
                    hidden_size=32,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    intermediate_size=64,
                    num_layers=2,
                    vocab_size=32,
                    pad_token_id=0,
                    max_position_embeddings=64,
                    original_max_position_embeddings=64,
                    rope_scaling={
                      "short_factor": [1.0] * 8,
                      "long_factor": [1.0] * 8
                    },
                    pos_embed_max_size=8,
                    time_step_dim=8).eval()
  generator = torch.Generator(device="cpu").manual_seed(1)
  step = dict(
    hidden_states=torch.randn(1, 4, 8, 8, generator=generator),
    timestep=torch.tensor([1.0]),
    input_ids=None,
    input_img_latents=[],
    input_image_sizes={},
    attention_mask=torch.ones(1, 17),
    position_ids=torch.arange(17).unsqueeze(0),
    return_dict=False,
  )
  return OmniGenPipeline(transformer), [copy.deepcopy(step) for _ in range(_PASSES)]


_WAVE1_CASES = {
  "SD3": ("StableDiffusion3", _build_sd3),
  "PixArt": ("PixArt", _build_pixart),
  "Sana": ("Sana", _build_sana),
  "Lumina": ("Lumina", _build_lumina),
  "CogVideoX": ("CogVideoX", _build_cogvideox),
  "Mochi": ("Mochi", _build_mochi),
  "AuraFlow": ("AuraFlow", _build_auraflow),
  "HunyuanDiT": ("HunyuanDiT", _build_hunyuan_dit),
  "CogView3Plus": ("CogView3Plus", _build_cogview3_plus),
  "CogView4": ("CogView4", _build_cogview4),
  "EasyAnimate": ("EasyAnimate", _build_easyanimate),
  "Allegro": ("Allegro", _build_allegro),
  "OmniGen": ("OmniGen", _build_omnigen),
}

_CASES = {
  "FLUX.1-dev": ("Flux", _build_flux1_dev),
  "FLUX.2-klein-base-9B": ("Flux", _build_flux2_klein_base_9b),
  "MiniMax-H3": ("MiniMaxH3", _build_minimax_h3),
  "Qwen-Image-2.1": ("QwenImage21", _build_qwen_image_21),
  "flux-3-image-klein": ("Flux3", _build_flux3_image_klein),
  "Wan2.2-T2V-A14B-Diffusers": ("Wan", _build_wan22_t2v_a14b),
  "MiniMax-H3-Image": ("MiniMaxH3Image", _build_minimax_h3_image),
  **_WAVE1_CASES,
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
  """Record every v1 `PatchFunctor.apply` call while keeping the real behavior.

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
def test_cache_v2_hot_model_cpu_simulation(model, monkeypatch):
  """Run one hot model through the CPU cache v2 simulation and verify hits and numerics.

  :param model: Model key from `_CASES`.
  :param monkeypatch: Pytest monkeypatch fixture.
  """

  prefix, build = _CASES[model]
  monkeypatch.setattr(ENV, "CACHE_DIT_FLUX_ENABLE_DUMMY_BLOCKS", True)
  stock_pipe, stock_steps = build()
  with torch.no_grad():
    expected = stock_pipe(stock_steps)

  pipe, steps = build()
  matched, _ = BlockAdapterRegister._match_adapter(pipe)
  assert matched == prefix, f"{model} resolved to {matched}, expected {prefix}"
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert adapter is not None, f"{model} has no registered adapter"
  transformers = _pipeline_transformers(pipe)
  state_before = [{
    key: value.clone()
    for key, value in t.state_dict().items()
  } for t in transformers]
  applied = _spy_patch_functor(monkeypatch)

  cache_dit.enable_cache(adapter, cache_config=_config())
  try:
    for transformer, snapshot in zip(transformers, state_before):
      assert not hasattr(transformer, "_is_patched"), f"{model} v2 marked the transformer patched"
      state = transformer.state_dict()
      assert set(state) == set(snapshot), f"{model} v2 changed state_dict keys"
      for key, value in snapshot.items():
        assert torch.equal(state[key], value), f"{model} v2 rewrote parameter '{key}'"

    with torch.no_grad():
      actual = pipe(steps)
    assert applied == [], f"{model} v2 applied legacy PatchFunctor(s): {applied}"
    _assert_close(actual, expected, model)

    stats = [
      coordinator.stats() for transformer in transformers
      for coordinator in transformer._cache_dit_v2_installer.coordinators
    ]
    assert len(stats) >= 1, f"{model} installed no v2 coordinators"
    for item in stats:
      assert item["cached_steps"] > 0, f"{model} never hit the cache: {item}"
      compute, dispatch = item["compute_blocks"], item["dispatch_blocks"]
      assert compute < dispatch, f"{model} recomputed every block: {item}"

    if model != "Qwen-Image-2.1":
      assert all(item["forced_compute_passes"] == 0 for item in stats)
    if model == "FLUX.1-dev":
      assert adapter.v2_contract.normalized_surface.surface_id == "flux.v2"
    elif model == "HunyuanDiT":
      assert adapter.v2_contract.normalized_surface.surface_id == "hunyuan_dit.v2"
    elif model == "Qwen-Image-2.1":
      assert sum(item["forced_compute_passes"] for item in stats) == 2
    elif model == "Wan2.2-T2V-A14B-Diffusers":
      assert len(stats) == 2
      assert len(transformers) == 2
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
def test_cache_v2_hot_model_auto_cpu_simulation(model, monkeypatch):
  """Run one hot model through `enable_cache(..., auto=True)` under cache v2.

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
  state_before = [{
    key: value.clone()
    for key, value in t.state_dict().items()
  } for t in transformers]
  applied = _spy_patch_functor(monkeypatch)
  config = _config()
  config.mode = None  # auto=True must default to v2 without an explicit mode.
  returned = cache_dit.enable_cache(pipe,
                                    cache_config=config,
                                    auto=True,
                                    probe_fake=False,
                                    **_AUTO_PROBE_KWARGS.get(model, {}))
  assert returned is pipe
  if model == "HunyuanDiT":
    # The stock loop appends `skips` per layer and reads them after the loop, so the v2 loop-body
    # accumulation guard refuses the auto probe by design; the registered adapter (which carries
    # the explicit `hunyuan_dit.v2` contract) is the supported path for this family.
    try:
      with pytest.raises(ValueError, match="accumulates per-layer state"):
        with torch.no_grad():
          pipe(steps)
    finally:
      cache_dit.disable_cache(pipe)
    return
  try:
    with torch.no_grad():
      actual = pipe(steps)
    assert applied == [], f"{model} auto v2 applied legacy PatchFunctor(s): {applied}"
    _assert_close(actual, expected, model)
    adapter = getattr(pipe, "_cache_dit_auto_adapter", None)
    assert adapter is not None, f"{model} auto=True did not install an AutoBlockAdapter"
    assert adapter.cache_mode == "v2", f"{model} auto cache did not default to v2"
    for transformer, snapshot in zip(transformers, state_before):
      assert not hasattr(transformer,
                         "_is_patched"), (f"{model} auto v2 marked the transformer patched")
      state = transformer.state_dict()
      assert set(state) == set(snapshot), f"{model} auto v2 changed state_dict keys"
      for key, value in snapshot.items():
        assert torch.equal(state[key], value), f"{model} auto v2 rewrote parameter '{key}'"

    stats = [
      coordinator.stats() for transformer in transformers
      for coordinator in transformer._cache_dit_v2_installer.coordinators
    ]
    assert stats, f"{model} auto v2 installed no v2 coordinators"
    stack_sizes = [len(stack) for stack in BlockAdapter.flatten(adapter.blocks)]
    assert len(stack_sizes) == len(stats)
    for size, item in zip(stack_sizes, stats):
      # Cross-check stack/coordinator pairing instead of relying on their relative order alone.
      assert size > 1, f"{model} auto selected a zero-savings one-block stack"
      assert item["decisions"] > 0, f"{model}: no v2 decisions"
      assert item["dispatch_blocks"] == size * item["decisions"], f"{model}: {item}"
      assert item["cached_steps"] > 0, f"{model} auto v2 never hit the cache: {item}"
      assert item["compute_blocks"] < item["dispatch_blocks"], (
        f"{model} auto v2 recomputed every block: {item}")

    if model != "Qwen-Image-2.1":
      assert all(item["forced_compute_passes"] == 0 for item in stats)
    if model == "FLUX.1-dev":
      assert transformers[0]._cache_dit_normalization.surface_id == "flux.v2"
    elif model == "Qwen-Image-2.1":
      assert sum(item["forced_compute_passes"] for item in stats) == 2
    elif model == "Wan2.2-T2V-A14B-Diffusers":
      assert len(stats) == 2
      assert len(transformers) == 2
  finally:
    cache_dit.disable_cache(pipe)


def _assert_bit_exact(actual, expected, label: str):
  """Compare nested outputs for bitwise equality with a stock reference.

  :param actual: Cached output.
  :param expected: Stock reference output.
  :param label: Prefix for failure messages.
  """

  if isinstance(expected, torch.Tensor):
    assert torch.equal(actual, expected), f"{label}: output is not bit exact"
    return
  if isinstance(expected, dict):
    assert set(actual) == set(expected), f"{label}: output keys differ"
    for key in expected:
      _assert_bit_exact(actual[key], expected[key], f"{label}.{key}")
    return
  if isinstance(expected, (list, tuple)):
    assert isinstance(actual, (list, tuple)), f"{label}: output container type differs"
    assert len(actual) == len(expected), f"{label}: output arity differs"
    for index, (got, want) in enumerate(zip(actual, expected)):
      _assert_bit_exact(got, want, f"{label}[{index}]")
    return
  assert actual == expected, f"{label}: non-tensor output differs"


@pytest.mark.parametrize("model", list(_WAVE1_CASES))
def test_cache_v2_wave1_zero_cached_steps_is_bit_exact(model):
  """`max_cached_steps=0` must reproduce the stock forward bit for bit (Wave 1).

  Registered-adapter path only: auto would discover extra stacks (AuraFlow's joint stack,
  Lumina2's refiner stacks) whose sizes differ from the handwritten selection.

  :param model: Wave 1 model key from `_WAVE1_CASES`.
  """

  _, build = _WAVE1_CASES[model]
  stock_pipe, stock_steps = build()
  with torch.no_grad():
    expected = stock_pipe(stock_steps)

  pipe, steps = build()
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert adapter is not None, f"{model} has no registered adapter"
  config = _config()
  config.max_cached_steps = 0
  cache_dit.enable_cache(adapter, cache_config=config)
  try:
    with torch.no_grad():
      actual = pipe(steps)
    _assert_bit_exact(actual, expected, model)
    for transformer in _pipeline_transformers(pipe):
      assert transformer._cache_dit_v2_installed is True
      assert transformer._cache_dit_v2_installer.coordinators, f"{model}: no v2 coordinators"
      for coordinator in transformer._cache_dit_v2_installer.coordinators:
        stats = coordinator.stats()
        assert stats["dispatch_blocks"] > 0, f"{model}: no dispatch at all (0 == 0 guard)"
        assert stats["compute_blocks"] == stats["dispatch_blocks"], f"{model}: {stats}"
        assert stats["cached_steps"] == 0, f"{model}: {stats}"
  finally:
    cache_dit.disable_cache(adapter)


def _tiny_glm_image():
  """Build a tiny random-weight `GlmImageTransformer2DModel` on CPU.

  :returns: A two-layer GLM-Image transformer in eval mode.
  """

  from diffusers import GlmImageTransformer2DModel

  torch.manual_seed(0)
  return GlmImageTransformer2DModel(
    patch_size=2,
    in_channels=4,
    out_channels=4,
    num_layers=2,
    attention_head_dim=8,
    num_attention_heads=4,
    text_embed_dim=16,
    time_embed_dim=16,
    condition_dim=8,
    prior_vq_quantizer_codebook_size=32,
  ).eval()


def _glm_image_inputs(n_txt: int, height: int = 24, width: int = 24) -> dict:
  """Build deterministic forward inputs for a tiny GLM-Image transformer.

  :param n_txt: Glyph text token count (`encoder_hidden_states.size(1)`).
  :param height: Latent height (multiple of the patch size).
  :param width: Latent width (multiple of the patch size).
  :returns: Keyword arguments for `GlmImageTransformer2DModel.forward`.
  """

  generator = torch.Generator().manual_seed(3)
  n_img = (height // 2) * (width // 2)
  return {
    "hidden_states": torch.randn(1, 4, height, width, generator=generator),
    "encoder_hidden_states": torch.randn(1, n_txt, 16, generator=generator),
    "prior_token_id": torch.randint(0, 32, (1, n_img), generator=generator),
    "prior_token_drop": torch.zeros(1, n_img, dtype=torch.bool),
    "timestep": torch.tensor([0], dtype=torch.long),
    "target_size": torch.tensor([[float(height), float(width)]]),
    "crop_coords": torch.zeros(1, 2),
    "return_dict": False,
  }


def test_glm_image_cp_plan_registry_resolves_the_new_planner():
  """CP/TP planner lookup for GLM-Image must resolve to the GLM-Image planners."""

  from cache_dit.distributed.transformers.glm_image import (
    GlmImageContextParallelismPlanner,
    GlmImageTensorParallelismPlanner,
  )
  from cache_dit.distributed.transformers.planners import (
    _activate_cp_planners,
    _activate_tp_planners,
  )
  from cache_dit.distributed.transformers.register import (
    ContextParallelismPlannerRegister,
    TensorParallelismPlannerRegister,
  )

  if ContextParallelismPlannerRegister.supported_planners()[0] == 0:
    _activate_cp_planners()
  if TensorParallelismPlannerRegister.supported_planners()[0] == 0:
    _activate_tp_planners()

  assert ContextParallelismPlannerRegister.get_planner(
    "GlmImageTransformer2DModel") is GlmImageContextParallelismPlanner
  assert TensorParallelismPlannerRegister.get_planner(
    "GlmImageTransformer2DModel") is GlmImageTensorParallelismPlanner
  tiny = _tiny_glm_image()
  assert ContextParallelismPlannerRegister.get_planner(tiny) is GlmImageContextParallelismPlanner


def test_glm_image_cp_plan_contract():
  """The CP plan splits image tokens at block 0, output-splits RoPE and gathers only at proj_out."""

  from cache_dit.distributed.transformers.glm_image import GlmImageContextParallelismPlanner

  tiny = _tiny_glm_image()
  planner = GlmImageContextParallelismPlanner()
  plan = planner._apply(
    transformer=tiny,
    parallelism_config=cache_dit.ParallelismConfig(ulysses_size=2, ulysses_anything=True),
  )

  assert set(plan) == {"transformer_blocks.0", "rope", "proj_out"}
  assert [name for name, sub in plan.items() if hasattr(sub, "gather_dim")] == ["proj_out"]
  hidden_plan = plan["transformer_blocks.0"]["hidden_states"]
  assert (hidden_plan.split_dim, hidden_plan.expected_dims, hidden_plan.split_output) == (1, 3,
                                                                                          False)
  for slot in (0, 1):
    rope_plan = plan["rope"][slot]
    assert (rope_plan.split_dim, rope_plan.expected_dims, rope_plan.split_output) == (0, 2, True)
  gather = plan["proj_out"]
  assert (gather.gather_dim, gather.expected_dims) == (1, 3)

  # The planned parameter/module names must exist on the real transformer with matching shapes.
  latent = torch.zeros(1, 4, 24, 24)
  with torch.no_grad():
    tokens = tiny.image_projector(latent)
    cos, sin = tiny.rope(latent)
  assert tokens.dim() == 3 and tokens.size(1) == 144
  assert cos.dim() == 2 and cos.size(0) == 144
  assert sin.shape == cos.shape
  assert "hidden_states" in inspect.signature(tiny.transformer_blocks[0].forward).parameters
  assert tiny.proj_out(tokens).shape == (1, 144, 16)

  with pytest.raises(NotImplementedError, match="Ring"):
    planner._apply(
      transformer=_tiny_glm_image(),
      parallelism_config=cache_dit.ParallelismConfig(ring_size=2),
    )
  assert "transformer_blocks.0" in planner._apply(
    transformer=_tiny_glm_image(),
    parallelism_config=cache_dit.ParallelismConfig(ulysses_size=2),
  )


def test_glm_image_cp_glyph_slice_and_kv_mode_predicate():
  """Glyph token slicing mirrors tensor_split and the KV guard keys on layer modes only."""

  from diffusers.models.transformers.transformer_glm_image import GlmImageKVCache

  from cache_dit.distributed.transformers.glm_image import (
    _glyph_token_slice,
    _kv_cache_unsupported_modes,
  )

  assert [_glyph_token_slice(1, 2, rank, True) for rank in range(2)] == [(0, 1), (1, 1)]
  assert [_glyph_token_slice(5, 2, rank, True) for rank in range(2)] == [(0, 3), (3, 5)]
  assert [_glyph_token_slice(0, 2, rank, True) for rank in range(2)] == [(0, 0), (0, 0)]
  assert [_glyph_token_slice(2, 2, rank, False) for rank in range(2)] == [(0, 1), (1, 2)]
  assert [_glyph_token_slice(0, 2, rank, False) for rank in range(2)] == [(0, 0), (0, 0)]
  with pytest.raises(ValueError, match="ulysses_anything=true"):
    _glyph_token_slice(3, 2, 0, False)

  assert _kv_cache_unsupported_modes(None) == set()
  cache = GlmImageKVCache(num_layers=2)
  assert _kv_cache_unsupported_modes(cache) == set()
  for mode in ("write", "read", "skip"):
    cache.set_mode(mode)
    assert _kv_cache_unsupported_modes(cache) == {mode}
  assert _kv_cache_unsupported_modes(SimpleNamespace(mode="read")) == {"read"}
  assert _kv_cache_unsupported_modes(SimpleNamespace(caches=[])) == set()


def test_glm_image_cp_glyph_patch_is_unarmed_safe_and_slices_per_rank(monkeypatch):
  """The glyph patch leaves non-CP calls bit-exact and slices per-rank under CP."""

  from diffusers.models.attention import FeedForward

  from cache_dit.distributed.transformers import glm_image as glm_planner_module
  from cache_dit.distributed.transformers.glm_image import GlmImageContextParallelismPlanner

  tiny = _tiny_glm_image()
  class_forward = FeedForward.forward
  text = torch.randn(1, 3, 16)
  with torch.no_grad():
    original = tiny.glyph_projector(text).clone()

  plan = GlmImageContextParallelismPlanner()._apply(
    transformer=tiny,
    parallelism_config=cache_dit.ParallelismConfig(ulysses_size=2, ulysses_anything=True),
  )
  assert plan
  assert getattr(tiny.glyph_projector, "_cp_glyph_patch", False) is True
  # Only the glyph instance is patched; the shared FeedForward class, the image FFN and the
  # prior projector stay untouched.
  assert FeedForward.forward is class_forward
  assert not hasattr(tiny.prior_projector, "_cp_glyph_patch")
  assert not hasattr(tiny.transformer_blocks[0].ff, "_cp_glyph_patch")
  with torch.no_grad():
    assert torch.equal(tiny.glyph_projector(text), original)

  patched_forward = tiny.glyph_projector.forward
  GlmImageContextParallelismPlanner()._apply(
    transformer=tiny,
    parallelism_config=cache_dit.ParallelismConfig(ulysses_size=2, ulysses_anything=True),
  )
  assert tiny.glyph_projector.forward is patched_forward

  class _FakeMesh:

    def size(self) -> int:
      return 2

    def get_group(self):
      return None

  with torch.no_grad():
    full = tiny.glyph_projector(text)
  assert full.shape == (1, 3, 32)
  tiny._cp_config = SimpleNamespace(_world_size=2,
                                    _flattened_mesh=_FakeMesh(),
                                    ulysses_anything=True)
  for rank, expected in ((0, 2), (1, 1)):
    monkeypatch.setattr(glm_planner_module.dist, "get_rank", lambda group=None, r=rank: r)
    with torch.no_grad():
      part = tiny.glyph_projector(text)
    assert part.shape == (1, expected, 32)
    start = 0 if rank == 0 else 2
    assert torch.equal(part, full[:, start:start + expected])
  one_token = torch.randn(1, 1, 16)
  for rank, expected in ((0, 1), (1, 0)):
    monkeypatch.setattr(glm_planner_module.dist, "get_rank", lambda group=None, r=rank: r)
    with torch.no_grad():
      part = tiny.glyph_projector(one_token)
    assert part.shape == (1, expected, 32)

  # Empty text stays empty on every rank (IE2I write pass sends zero text tokens).
  with torch.no_grad():
    empty = tiny.glyph_projector(torch.randn(1, 0, 16))
  assert empty.shape == (1, 0, 32)

  tiny._cp_config = SimpleNamespace(_world_size=2,
                                    _flattened_mesh=_FakeMesh(),
                                    ulysses_anything=False)
  monkeypatch.setattr(glm_planner_module.dist, "get_rank", lambda group=None: 0)
  with pytest.raises(ValueError, match="ulysses_anything=true"):
    tiny.glyph_projector(text)


def test_glm_image_cp_kv_mode_guard_is_fail_closed_for_cp_only():
  """The CP KV guard rejects write/read/skip under CP and leaves non-CP IE2I and T2I untouched."""

  from diffusers.models.transformers.transformer_glm_image import GlmImageKVCache

  from cache_dit.distributed.transformers.glm_image import _install_kv_mode_guard

  tiny = _tiny_glm_image()
  _install_kv_mode_guard(tiny)
  assert getattr(tiny, "_cp_kv_mode_guard", False) is True
  inputs = _glm_image_inputs(3)

  # Non-CP call: the guard must not fire for single-card IE2I.
  cache = GlmImageKVCache(num_layers=len(tiny.transformer_blocks))
  cache.set_mode("write")
  with torch.no_grad():
    tiny(**inputs, kv_caches=cache)

  tiny._cp_config = SimpleNamespace(_world_size=2)
  for mode in ("write", "read", "skip"):
    cache.set_mode(mode)
    with pytest.raises(ValueError, match="text-to-image only"):
      with torch.no_grad():
        tiny(**inputs, kv_caches=cache)

  # T2I passes a non-None container whose layer modes stay None: it must pass the guard.
  t2i_cache = GlmImageKVCache(num_layers=len(tiny.transformer_blocks))
  with torch.no_grad():
    out = tiny(**inputs, kv_caches=t2i_cache)[0]
  assert out.shape == (1, 4, 24, 24)
