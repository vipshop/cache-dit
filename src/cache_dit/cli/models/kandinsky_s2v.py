import argparse
from typing import Any, Optional

from diffusers.utils import load_image

from ...caching import DBCacheConfig, steps_mask
from ...logger import init_logger
from ..params import resolve_cache_params
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path
from .longcat_avatar import _longcat_video_avatar_reference_image
from .wan_s2v import _wan_s2v_read_audio, _wan_s2v_synthetic_audio

logger = init_logger(__name__)

# Kandinsky S2V renders 25 fps; one chunk is 32 latent frames = 125 frames = 5 s.
_KANDINSKY_S2V_FPS = 25
_KANDINSKY_S2V_CHUNK_FRAMES = 125
# Use a tighter reuse threshold for the short distilled schedule. Quality varies by input.
_KANDINSKY_S2V_DISTILL_THRESHOLD = 0.08


def _kandinsky_s2v_cache_config(
  args: argparse.Namespace,
  steps_per_chunk: int,
  distilled: bool,
) -> Optional[DBCacheConfig]:
  """DBCache config for Kandinsky S2V.

  The video is generated chunk by chunk and every chunk restarts from noise, so
  `num_inference_steps` is the number of steps of **one chunk**; the adapter refreshes the context
  (and its warmup) at every chunk start. The distilled checkpoints run 16 guidance-free segments per
  chunk, which leaves little room, hence the short warmup and the tighter default threshold. The
  base checkpoints run classifier-free guidance; the adapter turns on the separate CFG bookkeeping
  from the pipeline's guider.

  :param args: CLI arguments.
  :param steps_per_chunk: Transformer steps of one chunk.
  :param distilled: Whether the checkpoint is a distilled one.
  :returns: The DBCache config, or None when caching is disabled.
  """
  if not args.cache:
    return None
  _, explicit = resolve_cache_params(getattr(args, "cache_params", None))
  threshold = args.residual_diff_threshold
  warmup = args.max_warmup_steps
  if distilled:
    threshold = explicit.get("residual_diff_threshold", _KANDINSKY_S2V_DISTILL_THRESHOLD)
    warmup = explicit.get("max_warmup_steps", min(warmup, 4))
  mask = None
  if args.steps_mask and args.mask_policy is not None:
    mask = steps_mask(total_steps=steps_per_chunk, mask_policy=args.mask_policy)
  # The CP planner gathers the video stream on the last block's output, so a CP run needs at
  # least one tail block; default to it (an explicit `Bn` still wins, and CP rejects `Bn=0`
  # through `check_min_bn_blocks`).
  bn_compute_blocks = args.Bn_compute_blocks
  if "Bn_compute_blocks" not in explicit:
    bn_compute_blocks = max(bn_compute_blocks, 1)
  return DBCacheConfig(
    Fn_compute_blocks=args.Fn_compute_blocks,
    Bn_compute_blocks=bn_compute_blocks,
    max_warmup_steps=warmup,
    warmup_interval=args.warmup_interval,
    steps_computation_mask=mask,
    num_inference_steps=steps_per_chunk,
    residual_diff_threshold=threshold,
    max_cached_steps=args.max_cached_steps,
    max_continuous_cached_steps=args.max_continuous_cached_steps,
  )


def _kandinsky_s2v_reference_image(args: argparse.Namespace) -> Any:
  """Resolve the reference frame: `--image-path`, else the shared portrait of the avatar examples.

  :param args: CLI arguments.
  :returns: The reference image in RGB.
  """
  if args.image_path is not None:
    return load_image(args.image_path).convert("RGB")
  # The pipeline picks the closest 512 bucket and center-crops the reference itself.
  try:
    return _longcat_video_avatar_reference_image(args, model_name_or_path="")
  except ValueError:
    raise ValueError("No Kandinsky S2V reference image found: pass `--image-path`.") from None


def _kandinsky_s2v_audio(args: argparse.Namespace) -> Any:
  """Resolve the driving speech: `--audio-path`, else a synthetic placeholder of one chunk.

  The placeholder carries no speech: it only satisfies the audio-conditioning shape, and lip-sync
  or PSNR comparisons need a real recording.

  :param args: CLI arguments.
  :returns: A mono waveform at 16 kHz.
  """
  if args.audio_path is not None:
    audio, _ = _wan_s2v_read_audio(args.audio_path)
    return audio
  logger.warning("No Kandinsky S2V speech track given: using a synthetic placeholder of one chunk. "
                 "Pass `--audio-path` with a real recording for a faithful sample.")
  return _wan_s2v_synthetic_audio(_KANDINSKY_S2V_CHUNK_FRAMES, _KANDINSKY_S2V_FPS)


def _kandinsky_s2v_model(args: argparse.Namespace, default: str, distilled: bool) -> ModelAdapter:
  """Build one Kandinsky S2V 1.0 model (reference image + speech -> talking video).

  The pipeline takes a mono 16 kHz waveform and generates as many 5 s chunks as the track needs,
  each conditioned on the FramePack memory of the previous ones. The resolution bucket (512x512,
  768x512 or 512x768) follows the reference aspect unless `--height/--width` are given.

  :param args: CLI arguments.
  :param default: Hugging Face repository of the checkpoint.
  :param distilled: Whether the checkpoint is a distilled one (16 pi-Flow segments, no guidance).
  :returns: The configured model.
  """
  from diffusers import KandinskyS2VDistilledModularPipeline, KandinskyS2VModularPipeline

  if distilled:
    steps = 16 if args.num_inference_steps is None else args.num_inference_steps
    steps_per_chunk = steps
  else:
    steps = 50 if args.num_inference_steps is None else args.num_inference_steps
    # The flow-match schedule of the base checkpoints runs `num_inference_steps - 1` Euler updates.
    steps_per_chunk = steps - 1
  # Speech-driven video is a video-only task for the writer, which otherwise falls back to
  # `--saved-fps` (8) and plays the clip at a third of its rate. The frames are generated at 25 fps
  # against the speech track, so any other rate would also break the lip sync.
  if getattr(args, "saved_fps", None) not in (None, 8, _KANDINSKY_S2V_FPS):
    logger.warning(f"Kandinsky S2V renders at {_KANDINSKY_S2V_FPS} fps to match the speech track: "
                   f"ignoring `--saved-fps {args.saved_fps}`.")
  args.saved_fps = _KANDINSKY_S2V_FPS

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.S2V,
      model_name_or_path=_path(default, args=args),
      pipeline_class=(KandinskyS2VDistilledModularPipeline
                      if distilled else KandinskyS2VModularPipeline),
      bnb_4bit_components=[],  # modular pipelines do not take a quantization_config
      extra_optimize_kwargs={
        "cache_config": _kandinsky_s2v_cache_config(args, steps_per_chunk, distilled),
      },
    ),
    input_data=ModelInput(
      num_inference_steps=steps,
      image=_kandinsky_s2v_reference_image(args),
      # The pipeline crops the reference to its bucket itself.
      skip_image_resize=True,
      use_num_frames=False,
      extra_input_kwargs={
        "audio": _kandinsky_s2v_audio(args),
        # The video writer feeds imageio, which needs ndarray frames.
        "output_type": "np",
      },
    ),
  )


@ModelRegistry.register(
  "kandinsky_s2v_lite_distill",
  default="kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers",
  task=TaskType.S2V,
)
def kandinsky_s2v_lite_distill_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Kandinsky S2V 1.0 Lite (2B), pi-Flow distilled: 16 segments per chunk, no guidance."""
  return _kandinsky_s2v_model(args, "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers", True)


@ModelRegistry.register(
  "kandinsky_s2v_pro_distill",
  default="kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers",
  task=TaskType.S2V,
)
def kandinsky_s2v_pro_distill_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Kandinsky S2V 1.0 Pro (21B), pi-Flow distilled: 16 segments per chunk, no guidance."""
  return _kandinsky_s2v_model(args, "kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers", True)


@ModelRegistry.register(
  "kandinsky_s2v_lite",
  default="kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers",
  task=TaskType.S2V,
)
def kandinsky_s2v_lite_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Kandinsky S2V 1.0 Lite (2B) base: 50 steps per chunk, guidance 3.0 from the guider."""
  return _kandinsky_s2v_model(args, "kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers", False)


@ModelRegistry.register(
  "kandinsky_s2v_pro",
  default="kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers",
  task=TaskType.S2V,
)
def kandinsky_s2v_pro_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Kandinsky S2V 1.0 Pro (21B) base: 50 steps per chunk, guidance 3.0 from the guider."""
  return _kandinsky_s2v_model(args, "kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers", False)
