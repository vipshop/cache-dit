import argparse
from typing import Optional

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..params import resolve_cache_params
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ..utils import DEFAULT_RESIDUAL_DIFF_THRESHOLD
from ._paths import _path

logger = init_logger(__name__)

_MAGI2_PROMPT = (
  'context: A red fox trots through fresh snow at dusk\n'
  'The animal moves with short, careful steps; powder lifts around its paws. The camera tracks '
  'alongside at eye level while cold blue light fades to warm lamplight.\n'
  'aesthetics: style=cinematic realism; mood=quiet, crisp; color=cold blue with warm highlights\n'
  'audio: language=en; ambience=soft wind, muffled snow crunch, distant birds')

_MAGI2_I2VA_PROMPT = (
  'context: The first frame refers to <Figure 1>\n'
  'The subject in the reference frame turns slightly toward the camera and breathes visibly, '
  'while the background stays still. Natural daylight, shallow depth of field.\n'
  'aesthetics: style=photographic; mood=calm; color=neutral\n'
  'audio: language=en; ambience=quiet room tone')


def _magi2_cache_config(
  args: argparse.Namespace,
  steps: int,
) -> Optional[DBCacheConfig]:
  """DBCache preset for MAGI-2 Preview on multi-step schedules (`steps > 8`).

  Because MAGI-2 packs 4-stream mHC hidden states and writes diffusion time into the leading token
  channels before the layer stack, its Fn=1 relative-L1 residual diffs stay <= 0.08 across nearly
  the entire 100-step trajectory. Under `BasicCacheConfig` dataclass defaults
  (`max_warmup_steps=8, max_continuous_cached_steps=-1, residual_diff_threshold=0.08`), caching
  skips unboundedly after warmup; under the generic CLI defaults (`ws=8, mcc=3, rdt=0.12`), warmup
  remains too short for 100-step clips. For schedules with `steps > 8`, this preset sets a 20%
  warmup window (capped at 20), `max_continuous_cached_steps=3`, and `residual_diff_threshold=0.24`
  while letting explicit `--cache-config` keys win. Short smoke schedules (`steps <= 8`, including
  the 4-step CLI default) return `None` to keep the generic CLI configuration unchanged.

  :param args: CLI arguments.
  :param steps: Resolved number of inference steps.
  :returns: The DBCacheConfig, or None when caching is disabled or `steps <= 8`.
  """
  if not getattr(args, "cache", False) or steps <= 8:
    return None
  raw = getattr(args, "cache_params", None) or {}
  _, explicit = resolve_cache_params(raw)

  def _value(name: str, cli_default, preset):
    if name in explicit:
      return explicit[name]
    value = getattr(args, name, cli_default)
    return preset if value == cli_default else value

  return DBCacheConfig(
    Fn_compute_blocks=_value("Fn_compute_blocks", 1, 1),
    Bn_compute_blocks=_value("Bn_compute_blocks", 0, 0),
    max_warmup_steps=_value("max_warmup_steps", 8, min(20, max(1, steps // 5))),
    warmup_interval=_value("warmup_interval", 1, 1),
    num_inference_steps=steps,
    enable_separate_cfg=False,
    residual_diff_threshold=_value("residual_diff_threshold", DEFAULT_RESIDUAL_DIFF_THRESHOLD,
                                   0.24),
    max_cached_steps=_value("max_cached_steps", -1, -1),
    max_continuous_cached_steps=_value("max_continuous_cached_steps", 3, 3),
  )


def _magi2_model(args: argparse.Namespace, *, with_image: bool) -> ModelAdapter:
  """Build the MAGI-2 Preview model shared by the t2va and i2va entry points.

  The CLI defaults to a small latent geometry because the official clip is 32 latent video frames
  (10 s at 25 fps) by 448x256, i.e. ~14k packed tokens per CFG branch: that is a multi-GPU, hundred
  step run. `--extra-input-kwargs '{"latent_frames": 32, "audio_frames": 250}'` restores the
  released timeline, and `--steps 100` the released step count.

  :param args: CLI arguments.
  :param with_image: Build the image-to-video-and-audio variant.
  :returns: The MAGI-2 Preview model.
  """

  from ...models.pipelines.magi2.pipeline import Magi2PreviewPipeline

  height = 256 if args.height is None else args.height
  width = 448 if args.width is None else args.width
  num_inference_steps = 4 if args.num_inference_steps is None else args.num_inference_steps

  extra_input_kwargs = {"latent_frames": 4, "audio_frames": 32}
  input_data = ModelInput(
    prompt=_MAGI2_I2VA_PROMPT if with_image else _MAGI2_PROMPT,
    height=height,
    width=width,
    num_inference_steps=num_inference_steps,
    # MAGI-2 names its geometry `latent_frames` / `audio_frames`, not `num_frames`.
    use_num_frames=False,
    extra_input_kwargs=extra_input_kwargs,
  )
  if with_image:
    if args.image_path is None:
      raise ValueError("magi2_i2va needs a reference still: pass `--image-path <file>`.")
    from diffusers.utils import load_image

    input_data.image = load_image(args.image_path).convert("RGB")

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2VA,
      model_name_or_path=_path("sand-ai/MAGI-2-preview", args),
      pipeline_class=Magi2PreviewPipeline,
      extra_optimize_kwargs={"cache_config": _magi2_cache_config(args, num_inference_steps)},
    ),
    input_data=input_data,
  )


@ModelRegistry.register("magi2_t2va", default="sand-ai/MAGI-2-preview", task=TaskType.T2VA)
def magi2_t2va_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """MAGI-2 Preview text-to-video-with-audio model.

  `MAGI2_DIR` points at the checkpoint root (the directory holding `preview/`, `text_encoder/`,
  `vae/`, `stable-audio-open-1.0/` and `turbo_vae/`).

  :param args: CLI arguments.
  :returns: The MAGI-2 Preview t2va model.
  """

  return _magi2_model(args, with_image=False)


@ModelRegistry.register("magi2_i2va", default="sand-ai/MAGI-2-preview", task=TaskType.T2VA)
def magi2_i2va_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """MAGI-2 Preview image-to-video-with-audio model.

  `MAGI2_DIR` points at the checkpoint root. The reference still is encoded with the released Wan2.2
  VAE, so this entry point needs the vendored image VAE (see the pipeline's `image_vae` argument).

  :param args: CLI arguments.
  :returns: The MAGI-2 Preview i2va model.
  """

  return _magi2_model(args, with_image=True)


def _magi2_formal_model(args: argparse.Namespace, *, with_image: bool) -> ModelAdapter:
  """Build the released 482B formal pipeline without sharing Preview defaults."""
  from ...models.pipelines.magi2.formal_pipeline import Magi2FormalPipeline

  if getattr(args, "model_path", None) is None:
    raise ValueError("formal MAGI-2 requires explicit --model magi2_formal_* --model-path <dir>")
  steps = getattr(args, "num_inference_steps", None)
  if steps is not None and steps != 16:
    raise ValueError("formal MAGI-2 uses exactly 16 inference steps")
  unsupported = {
    "cache": getattr(args, "cache", False),
    "compile": getattr(args, "compile", False),
    "compile_text_encoder": getattr(args, "compile_text_encoder", False),
    "compile_controlnet": getattr(args, "compile_controlnet", False),
    "compile_vae": getattr(args, "compile_vae", False),
    "cuda_graph": getattr(args, "cuda_graph", False),
    "auto": getattr(args, "auto", False),
    "quantize": getattr(args, "quantize", False),
    "compile_full_graph": getattr(args, "compile_full_graph", False),
    "tp_overlap": getattr(args, "tp_overlap", False),
    "tp_sequence_parallel": getattr(args, "tp_sequence_parallel", False),
    "local_weight_shards": getattr(args, "local_weight_shards", False),
    "vae_tiling": getattr(args, "vae_tiling", False),
    "vae_slicing": getattr(args, "vae_slicing", False),
    "cpu_offload": getattr(args, "cpu_offload", False),
    "sequential_cpu_offload": getattr(args, "sequential_cpu_offload", False),
    "module_layerwise_cpu_offload": getattr(args, "module_layerwise_cpu_offload", False),
    "device_map_balance": getattr(args, "device_map_balance", False),
    "adaln_host_residency": getattr(args, "adaln_host_residency", False),
    "adaln_online": getattr(args, "adaln_online", False),
    "parallel_text_encoder": getattr(args, "parallel_text_encoder", False),
    "parallel_vae": getattr(args, "parallel_vae", False),
  }
  enabled = [f"--{name.replace('_', '-')}" for name, active in unsupported.items() if active]
  if enabled:
    raise ValueError("formal MAGI-2 packed TP8 is eager-only; unsupported flags: " +
                     ", ".join(enabled))
  if getattr(args, "parallel_params", None) is not None:
    degrees = getattr(args, "parallel_degrees", None) or {}
    if (degrees.get("tp", 1) != 8 or degrees.get("ulysses", 1) != 1 or degrees.get("ring", 1) != 1):
      raise ValueError("formal MAGI-2 requires --parallel-config tp=8 with SP=1")
  if with_image and getattr(args, "image_path", None) is None:
    raise ValueError("magi2_formal_i2va needs --image-path <file>")
  input_data = ModelInput(
    prompt="A cinematic shot with natural synchronized sound.",
    height=getattr(args, "height", None),
    width=getattr(args, "width", None),
    num_inference_steps=16,
    skip_image_resize=True,
    use_num_frames=False,
    extra_input_kwargs={"fps": 25.0},
  )
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2VA,
      model_name_or_path=_path("sand-ai/MAGI-2", args),
      pipeline_class=Magi2FormalPipeline,
      extra_optimize_kwargs={},
    ),
    input_data=input_data,
  )


@ModelRegistry.register("magi2_formal_t2va", default="sand-ai/MAGI-2", task=TaskType.T2VA)
def magi2_formal_t2va_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Released 482B MAGI-2 text-to-video-and-audio, packed NVFP4 TP8 only."""
  return _magi2_formal_model(args, with_image=False)


@ModelRegistry.register("magi2_formal_i2va", default="sand-ai/MAGI-2", task=TaskType.T2VA)
def magi2_formal_i2va_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Released 482B MAGI-2 first-frame-to-video-and-audio, packed NVFP4 TP8 only."""
  return _magi2_formal_model(args, with_image=True)
