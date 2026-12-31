import argparse
import os
from typing import List, Optional, Tuple

import numpy as np
import PIL.Image
import torch
from diffusers.utils import load_image

from ...caching import DBCacheConfig, ParamsModifier
from ...caching.cache_contexts.cache_config import normalize_cache_mode
from ...logger import init_logger
from ..params import resolve_cache_params
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


def _wan_2_2_params_modifiers(args: argparse.Namespace) -> Optional[List[ParamsModifier]]:
  """Build Wan2.2 high/low-noise DBCache presets without overriding explicit `ws`/`mc`.

  :param args: CLI arguments with `cache` and optional `cache_params`.
  :returns: Two per-denoiser `ParamsModifier` presets, or `None` when cache is off or both
    `max_warmup_steps` and `max_cached_steps` were explicitly set by the caller.
  """
  if not args.cache:
    return None
  _, explicit = resolve_cache_params(getattr(args, "cache_params", None) or {})
  ws_high = None if "max_warmup_steps" in explicit else 4
  mc_high = None if "max_cached_steps" in explicit else 8
  ws_low = None if "max_warmup_steps" in explicit else 2
  mc_low = None if "max_cached_steps" in explicit else 20
  if ws_high is None and mc_high is None:
    return None
  return [
    ParamsModifier(
      # high-noise transformer only have 30% steps
      cache_config=DBCacheConfig().reset(
        max_warmup_steps=ws_high,
        max_cached_steps=mc_high,
      ), ),
    ParamsModifier(cache_config=DBCacheConfig().reset(
      max_warmup_steps=ws_low,
      max_cached_steps=mc_low,
    ), ),
  ]


@ModelRegistry.register("wan2.1_t2v", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", task=TaskType.T2V)
@ModelRegistry.register("wan2.2_t2v", default="Wan-AI/Wan2.2-T2V-A14B-Diffusers", task=TaskType.T2V)
def wan_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import WanPipeline

  if "wan2.2" in args.model.lower():
    model_name_or_path = _path(
      "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
      args=args,
    )
  else:
    model_name_or_path = _path(
      "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
      args=args,
    )

  if "wan2.2" in args.model.lower():
    params_modifiers = _wan_2_2_params_modifiers(args)
  else:
    params_modifiers = None

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,  # Text to Video
      model_name_or_path=model_name_or_path,
      pipeline_class=WanPipeline,
      bnb_4bit_components=(["text_encoder", "transformer", "transformer_2"]
                           if "wan2.2" in args.model.lower() else ["text_encoder", "transformer"]),
      extra_optimize_kwargs={
        "params_modifiers": params_modifiers,
      },
    ),
    input_data=ModelInput(
      prompt="A cat walks on the grass, realistic",
      negative_prompt=("Bright tones, overexposed, static, blurred details, subtitles, "
                       "style, works, paintings, images, static, overall gray, worst quality, "
                       "low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
                       "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen "
                       "limbs, fused fingers, still picture, messy background, three legs, many "
                       "people in the background, walking backwards"),
      height=480,
      width=832,
      num_frames=49,
      guidance_scale=5.0,
      num_inference_steps=30,
    ),
  )


@ModelRegistry.register("wan2.1_i2v",
                        default="Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
                        task=TaskType.I2V)
@ModelRegistry.register("wan2.2_i2v", default="Wan-AI/Wan2.2-I2V-A14B-Diffusers", task=TaskType.I2V)
def wan_i2v_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import WanImageToVideoPipeline

  if "wan2.2" in args.model.lower():
    model_name_or_path = _path(
      "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
      args=args,
    )
  else:
    model_name_or_path = _path(
      "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
      args=args,
    )

  if "wan2.2" in args.model.lower():
    params_modifiers = _wan_2_2_params_modifiers(args)
  else:
    params_modifiers = None

  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  else:
    image = load_image(
      "https://huggingface.co/datasets/YiYiXu/testing-images/resolve/main/wan_i2v_input.JPG")

  max_area = 480 * 832
  aspect_ratio = image.height / image.width
  vae_scale_factor_spatial = 8  # for Wan VAE
  patch_size = 2  # for Wan transformer, [1, 2, 2]
  mod_value = vae_scale_factor_spatial * patch_size
  height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
  width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value
  image = image.resize((width, height))

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.I2V,  # Image to Video
      model_name_or_path=model_name_or_path,
      pipeline_class=WanImageToVideoPipeline,
      bnb_4bit_components=(["text_encoder", "transformer", "transformer_2"]
                           if "wan2.2" in args.model.lower() else ["text_encoder", "transformer"]),
      extra_optimize_kwargs={
        "params_modifiers": params_modifiers,
      },
    ),
    input_data=ModelInput(
      prompt=("Summer beach vacation style, a white cat wearing sunglasses sits on a "
              "surfboard. The fluffy-furred feline gazes directly at the camera with "
              "a relaxed expression. Blurred beach scenery forms the background featuring "
              "crystal-clear waters, distant green hills, and a blue sky dotted with white "
              "clouds. The cat assumes a naturally relaxed posture, as if savoring the sea "
              "breeze and warm sunlight. A close-up shot highlights the feline's intricate "
              "details and the refreshing atmosphere of the seaside."),
      negative_prompt=("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
                       "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
                       "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"),
      image=image,
      height=height,
      width=width,
      num_frames=49,
      guidance_scale=3.5,
      num_inference_steps=50,
    ),
  )


_WAN_TI2V_PROMPT = ("Two anthropomorphic cats in comfy boxing gear and bright gloves fight "
                    "intensely on a spotlighted stage.")
_WAN_TI2V_I2V_PROMPT = (
  "Summer beach vacation style, a white cat wearing sunglasses sits on a "
  "surfboard. The fluffy-furred feline gazes directly at the camera with "
  "a relaxed expression. Blurred beach scenery forms the background featuring "
  "crystal-clear waters, distant green hills, and a blue sky dotted with white "
  "clouds. The cat assumes a naturally relaxed posture, as if savoring the sea "
  "breeze and warm sunlight. A close-up shot highlights the feline's intricate "
  "details and the refreshing atmosphere of the seaside.")
_WAN_TI2V_NEGATIVE_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
                             "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
                             "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def _wan_ti2v_post_init_hook(pipe, **kwargs) -> None:
  """Report the Wan2.2-TI2V-5B native frame rate to the video writer.

  :param pipe: The loaded `WanPipeline` or `WanImageToVideoPipeline`.
  """
  pipe.fps = 24.0


def _wan_ti2v_vae(model_name_or_path: str):
  """Return a lazy float32 `AutoencoderKLWan` loader for the TI2V-5B checkpoint.

  The checkpoint card loads the VAE in float32 and the transformer/text encoder in bfloat16; loading
  it through a callable keeps the model factory free of checkpoint weights.

  :param model_name_or_path: Local checkpoint directory or repo id.
  :returns: A zero-argument callable that loads the VAE.
  """
  from diffusers import AutoencoderKLWan

  return lambda: AutoencoderKLWan.from_pretrained(
    model_name_or_path, subfolder="vae", torch_dtype=torch.float32)


@ModelRegistry.register("wan2_2_ti2v_5b",
                        default="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                        task=TaskType.T2V)
def wan_ti2v_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Wan2.2 TI2V-5B text-to-video model with `expand_timesteps=True`.

  :param args: CLI arguments.
  :returns: The Wan2.2 TI2V-5B t2v model adapter.
  """
  from diffusers import WanPipeline

  model_name_or_path = _path("Wan-AI/Wan2.2-TI2V-5B-Diffusers", args=args)
  # T2V is a video-only task, so the writer otherwise falls back to `--saved-fps` (8); TI2V-5B
  # renders at 24 fps.
  if getattr(args, "saved_fps", None) in (None, 8):
    args.saved_fps = 24.0
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,
      model_name_or_path=model_name_or_path,
      pipeline_class=WanPipeline,
      vae=_wan_ti2v_vae(model_name_or_path),
      post_init_hook=_wan_ti2v_post_init_hook,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=_WAN_TI2V_PROMPT,
      negative_prompt=_WAN_TI2V_NEGATIVE_PROMPT,
      height=704,
      width=1280,
      num_frames=121,
      guidance_scale=5.0,
      num_inference_steps=50,
    ),
  )


@ModelRegistry.register("wan2_2_ti2v_5b_i2v",
                        default="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                        task=TaskType.I2V)
def wan_ti2v_i2v_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Wan2.2 TI2V-5B image-to-video model on the same single-transformer checkpoint.

  :param args: CLI arguments.
  :returns: The Wan2.2 TI2V-5B i2v model adapter.
  """
  from diffusers import WanImageToVideoPipeline

  model_name_or_path = _path("Wan-AI/Wan2.2-TI2V-5B-Diffusers", args=args)
  if getattr(args, "saved_fps", None) in (None, 8):
    args.saved_fps = 24.0
  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  elif _force_use_local_data():
    image = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/snow_cat.png")).convert("RGB")
  else:
    image = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/snow_cat.png").convert("RGB")
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.I2V,
      model_name_or_path=model_name_or_path,
      pipeline_class=WanImageToVideoPipeline,
      vae=_wan_ti2v_vae(model_name_or_path),
      post_init_hook=_wan_ti2v_post_init_hook,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=_WAN_TI2V_I2V_PROMPT,
      negative_prompt=_WAN_TI2V_NEGATIVE_PROMPT,
      image=image,
      height=704,
      width=1280,
      num_frames=121,
      guidance_scale=5.0,
      num_inference_steps=50,
    ),
  )


@ModelRegistry.register("wan2.1_vace",
                        default="Wan-AI/Wan2.1-VACE-1.3B-diffusers",
                        task=TaskType.VACE)
@ModelRegistry.register("wan2.2_vace",
                        default="linoyts/Wan2.2-VACE-Fun-14B-diffusers",
                        task=TaskType.VACE)
def wan_vace_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import WanVACEPipeline, AutoencoderKLWan, UniPCMultistepScheduler

  if "wan2.2" in args.model.lower():
    model_name_or_path = _path(
      "linoyts/Wan2.2-VACE-Fun-14B-diffusers",
      args=args,
    )
  else:
    model_name_or_path = _path(
      "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
      args=args,
    )

  vae = AutoencoderKLWan.from_pretrained(
    model_name_or_path,
    subfolder="vae",
    torch_dtype=torch.float32,
  )

  def post_init_hook(pipe: WanVACEPipeline, **kwargs):
    flow_shift = 5.0  # 5.0 for 720P, 3.0 for 480P
    pipe.scheduler = UniPCMultistepScheduler.from_config(
      pipe.scheduler.config,
      flow_shift=flow_shift,
    )
    logger.info(f"Set UniPCMultistepScheduler with flow_shift={flow_shift} "
                f"for {pipe.__class__.__name__}.")

  if "wan2.2" in args.model.lower():
    params_modifiers = _wan_2_2_params_modifiers(args)
  else:
    params_modifiers = None

  def _video_and_mask(
    first_img: PIL.Image.Image,
    last_img: PIL.Image.Image,
    height: int,
    width: int,
    num_frames: int,
  ) -> Tuple[List[PIL.Image.Image], List[PIL.Image.Image]]:
    first_img = first_img.resize((width, height))
    last_img = last_img.resize((width, height))
    frames = []
    frames.append(first_img)
    # Ideally, this should be 127.5 to match original code, but they perform
    # computation on numpy arrays whereas we are passing PIL images. If you
    # choose to pass numpy arrays, you can set it to 127.5 to match the original code.
    frames.extend([PIL.Image.new("RGB", (width, height), (128, 128, 128))] * (num_frames - 2))
    frames.append(last_img)
    mask_black = PIL.Image.new("L", (width, height), 0)
    mask_white = PIL.Image.new("L", (width, height), 255)
    mask = [mask_black, *[mask_white] * (num_frames - 2), mask_black]
    return frames, mask

  if _force_use_local_data():
    first_frame = load_image(
      os.path.join(CACHE_DIT_DIR, "examples/data/flf2v_input_first_frame.png"))
    last_frame = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/flf2v_input_last_frame.png"))
  else:
    first_frame = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/flf2v_input_first_frame.png")
    last_frame = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/flf2v_input_last_frame.png")

  height = 512 if args.height is None else args.height
  width = 512 if args.width is None else args.width
  num_frames = 81 if args.num_frames is None else args.num_frames
  video, mask = _video_and_mask(first_frame, last_frame, height, width, num_frames)

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.VACE,  # Video All-in-one Creation and Editing
      model_name_or_path=model_name_or_path,
      pipeline_class=WanVACEPipeline,
      vae=vae,
      post_init_hook=post_init_hook,
      bnb_4bit_components=(["text_encoder", "transformer", "transformer_2"]
                           if "wan2.2" in args.model.lower() else ["text_encoder", "transformer"]),
      extra_optimize_kwargs={
        "params_modifiers": params_modifiers,
      },
    ),
    input_data=ModelInput(
      prompt=("CG animation style, a small blue bird takes off from the ground, "
              "flapping its wings. The bird's feathers are delicate, with a unique "
              "pattern on its chest. The background shows a blue sky with white "
              "clouds under bright sunshine. The camera follows the bird upward, "
              "capturing its flight and the vastness of the sky from a close-up, "
              "low-angle perspective."),
      negative_prompt=("Bright tones, overexposed, static, blurred details, subtitles, "
                       "style, works, paintings, images, static, overall gray, worst "
                       "quality, low quality, JPEG compression residue, ugly, incomplete, "
                       "extra fingers, poorly drawn hands, poorly drawn faces, deformed, "
                       "disfigured, misshapen limbs, fused fingers, still picture, messy "
                       "background, three legs, many people in the background, walking "
                       "backwards"),
      video=video,
      mask=mask,
      height=height,
      width=width,
      num_frames=num_frames,
      guidance_scale=5.0,
      num_inference_steps=30,
    ),
  )


_WAN_ANIMATE_2_PROMPT = ("人物外观描述：一只银灰色虎斑纹的小猫，拥有圆润的脸庞、竖立的耳朵和巨大的圆形眼睛。"
                         "它身穿一套深蓝色的制服套装，包括一件带有金色纽扣的西装外套和一条百褶裙。"
                         "外套里面搭配着白色衬衫，领口处系着一个红色的蝴蝶结，袖口露出白色的衬衫边缘。"
                         "背景描述：背景为纯白色，光线均匀明亮，无其他杂物或装饰。")

# 4k+1 keeps the per-segment token count small enough for the verification matrix; the model default
# is 81 (a full Wan VAE period). The driving video is resampled to the model fps and zigzag-padded up
# to a whole segment by the pipeline, so any length is accepted.
_WAN_ANIMATE_2_SEGMENT_FRAMES = 25
_WAN_ANIMATE_2_DRIVING_FRAMES = 25


def _wan_animate_2_asset_dir() -> Optional[str]:
  """Return the directory holding the official demo assets, if registered.

  :returns: `$WAN_ANIMATE_2_DEMO_DIR` when set and present, else `None`.
  """

  demo_dir = os.environ.get("WAN_ANIMATE_2_DEMO_DIR", None)
  if demo_dir is not None and os.path.isdir(demo_dir):
    return demo_dir
  return None


def _wan_animate_2_reference_image(args: argparse.Namespace,
                                   model_name_or_path: str) -> PIL.Image.Image:
  """Resolve the reference character image.

  :param args: CLI arguments, honoring `--image-path`.
  :param model_name_or_path: Model directory, used as a fallback asset location.
  :returns: The reference image in RGB.
  """

  if args.image_path is not None:
    return load_image(args.image_path).convert("RGB")
  asset_dir = _wan_animate_2_asset_dir()
  if asset_dir is not None and os.path.isfile(os.path.join(asset_dir, "reference.png")):
    return load_image(os.path.join(asset_dir, "reference.png")).convert("RGB")
  local_asset = os.path.join(model_name_or_path, "assets", "reference.png")
  if os.path.isfile(local_asset):
    return load_image(local_asset).convert("RGB")
  logger.warning("No Wan-Animate-2 reference image found: falling back to the bundled cat image. "
                 "Pass `--image-path` or set `WAN_ANIMATE_2_DEMO_DIR` for a meaningful sample.")
  if CACHE_DIT_DIR is not None and os.path.isfile(
      os.path.join(CACHE_DIT_DIR, "examples/data/cat.png")):
    return load_image(os.path.join(CACHE_DIT_DIR, "examples/data/cat.png")).convert("RGB")
  return load_image("https://github.com/vipshop/cache-dit/raw/main/examples/data/cat.png").convert(
    "RGB")


def _wan_animate_2_driving_video(
  args: argparse.Namespace,
  reference_image: PIL.Image.Image,
) -> Tuple[List[PIL.Image.Image], Optional[float]]:
  """Resolve the driving video as a list of frames.

  Order of preference: `--driving-video-path`, the official demo clip in
  `$WAN_ANIMATE_2_DEMO_DIR/template.mp4`, a clip next to the model, then frames synthesized from the
  reference image so that the pipeline still runs offline.

  :param args: CLI arguments.
  :param reference_image: Reference image used for the synthesized fallback.
  :returns: `(frames, fps)` where `fps` is `None` when it cannot be determined.
  """

  from diffusers.utils import load_video

  # `--num-frames` also selects how many driving frames to keep, which is how a request asks for more
  # than one denoising segment: a clip longer than `segment_frame_length` makes the pipeline loop.
  num_frames = args.num_frames if args.num_frames is not None else _WAN_ANIMATE_2_DRIVING_FRAMES
  candidates = []
  if args.driving_video_path is not None:
    candidates.append(args.driving_video_path)
  asset_dir = _wan_animate_2_asset_dir()
  if asset_dir is not None:
    candidates.append(os.path.join(asset_dir, "template.mp4"))
  if len(candidates) > 0:
    frames, fps = load_video(candidates[0], return_fps=True)
    # Only the requested frame count is used, so a long demo clip does not blow up the runtime.
    frames = frames[:num_frames]
    fps = args.driving_video_fps if args.driving_video_fps is not None else fps
    return frames, fps
  logger.warning("No Wan-Animate-2 driving video found: replaying the reference image. Pass "
                 "`--driving-video-path` or set `WAN_ANIMATE_2_DEMO_DIR` for a real motion source.")
  fps = args.driving_video_fps if args.driving_video_fps is not None else 24.0
  return [reference_image] * num_frames, fps


def _wan_animate_2_post_init_hook(pipe, *, cache_mode=None, auto=False) -> None:
  """Prepare the Wan-Animate-2 transformer before optimization.

  Cache v2 normalizes the transformer through its registered normalization recipe during
  `enable_cache`, so the legacy v1 PatchFunctor must not run first (it would mark the model
  `_is_patched` and stale or block the normalized-v2 surface). Offload-only/v1 runs keep the
  legacy patch because no v2 normalization record will be installed.

  :param pipe: The freshly constructed modular pipeline.
  :param cache_mode: Effective cache mode requested by the CLI, if known.
  :param auto: Whether automatic adaptation selects its default v2 mode when cache_mode is None.
  """

  if normalize_cache_mode(cache_mode) == "v2" or (cache_mode is None and auto):
    return
  from ...caching.v1.lowering import WanAnimate2PatchFunctor

  transformer = getattr(pipe, "transformer", None)
  if transformer is not None and not getattr(transformer, "_is_patched", False):
    WanAnimate2PatchFunctor().apply(transformer)


def _wan_animate_2_model(
  args: argparse.Namespace,
  hf_model_id: str,
  pipeline_class: type,
  steps: int,
) -> ModelAdapter:
  """Build the Wan-Animate-2 model shared by the base and distilled checkpoints.

  :param args: CLI arguments.
  :param hf_model_id: Hub id (or env-mapped local directory) of the checkpoint.
  :param pipeline_class: Modular pipeline class to instantiate.
  :param steps: Default number of inference steps.
  :returns: The configured model.
  """

  model_name_or_path = _path(hf_model_id, args=args)
  num_inference_steps = steps if args.num_inference_steps is None else args.num_inference_steps
  height = 320 if args.height is None else args.height
  width = 256 if args.width is None else args.width
  reference_image = _wan_animate_2_reference_image(args, model_name_or_path)
  driving_video, driving_video_fps = _wan_animate_2_driving_video(args, reference_image)

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.ANIMATE,
      model_name_or_path=model_name_or_path,
      pipeline_class=pipeline_class,
      bnb_4bit_components=[],  # ignored: modular pipelines take no quantization_config
      post_init_hook=lambda pipe, **kwargs: _wan_animate_2_post_init_hook(
        pipe,
        cache_mode=getattr(args, "cache_mode", None),
        auto=getattr(args, "auto", False),
      ),
      # The released checkpoint has no `guider/` component: the denoise blocks construct the
      # `ClassifierFreeGuidance` guider from their own spec (3.0 for base, 1.0 for distilled).
      modular_component_dtypes={
        "default": torch.bfloat16,
        "vae": torch.float32,
      },
    ),
    input_data=ModelInput(
      prompt=_WAN_ANIMATE_2_PROMPT,
      height=height,
      width=width,
      num_inference_steps=num_inference_steps,
      # The canvas is derived from the reference aspect ratio inside the pipeline, so resizing here
      # would resample twice and shift the crop the model computes.
      skip_image_resize=True,
      image=reference_image,
      extra_input_kwargs={
        "driving_video": driving_video,
        "driving_video_fps": driving_video_fps,
        "segment_frame_length": _WAN_ANIMATE_2_SEGMENT_FRAMES,
        # The writer and the metrics CLI both take PIL frames; the pipeline default returns one
        # `[T, H, W, C]` array per sample instead.
        "output_type": "pil",
      },
    ),
  )


@ModelRegistry.register("wan_animate_2",
                        default="Wan-AI/Wan2.2-Animate-2-14B-Diffusers",
                        task=TaskType.ANIMATE)
def wan_animate_2_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Wan-Animate-2 character animation model (base checkpoint, 40 steps + CFG 3.0).

  A reference character image plus a driving video produce a video of that character following the
  motion. The pipeline is a diffusers `ModularPipeline` that keeps a reference K/V cache per
  transformer layer and denoises in segments of `segment_frame_length` frames, so the verification
  runs shrink the segment length, the canvas and the step count.

  :param args: CLI arguments.
  :returns: The Wan-Animate-2 base model.
  """

  from diffusers import WanAnimate2ModularPipeline

  return _wan_animate_2_model(
    args=args,
    hf_model_id="Wan-AI/Wan2.2-Animate-2-14B-Diffusers",
    pipeline_class=WanAnimate2ModularPipeline,
    steps=40,
  )


@ModelRegistry.register("wan_animate_2_distilled",
                        default="Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers",
                        task=TaskType.ANIMATE)
def wan_animate_2_distilled_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Wan-Animate-2 character animation model (distilled checkpoint, 10 steps, no CFG).

  The distilled guider runs at `guidance_scale=1.0`, i.e. one transformer forward per step, so the
  adapter disables separate-CFG cache bookkeeping for it.

  :param args: CLI arguments.
  :returns: The Wan-Animate-2 distilled model.
  """

  from diffusers import WanAnimate2DistilledModularPipeline

  return _wan_animate_2_model(
    args=args,
    hf_model_id="Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers",
    pipeline_class=WanAnimate2DistilledModularPipeline,
    steps=10,
  )
