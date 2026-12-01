import argparse
import os

from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

_MOTIF_VIDEO_HF_ID = "Motif-Technologies/Motif-Video-2B"


def _motif_video_i2v_image(model_name_or_path: str, args: argparse.Namespace):
  """Pick the i2v conditioning image: the caller's path, the local snapshot's
  `assets/i2v_sample.jpg`, or the Hub URL as the last resort (the local network
  cannot reach huggingface.co directly).
  """

  if args.image_path is not None:
    return load_image(args.image_path).convert("RGB")
  local_asset = os.path.join(model_name_or_path, "assets", "i2v_sample.jpg")
  if os.path.isfile(local_asset):
    return load_image(local_asset).convert("RGB")
  return load_image(
    f"https://huggingface.co/{_MOTIF_VIDEO_HF_ID}/resolve/main/assets/i2v_sample.jpg").convert(
      "RGB")


@ModelRegistry.register("motif_video_t2v", default=_MOTIF_VIDEO_HF_ID, task=TaskType.T2V)
def motif_video_t2v_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Motif-Video-2B text-to-video model.

  The pipeline guides via `AdaptiveProjectedGuidance` (two sequential transformer passes per
  step), so `enable_separate_cfg` is derived from `guider.num_conditions` by the adapter and
  the guidance scale is configured on the guider, not on `__call__`.
  """

  from diffusers import MotifVideoPipeline

  model_name_or_path = _path(_MOTIF_VIDEO_HF_ID, args=args)
  num_inference_steps = 50 if args.num_inference_steps is None else args.num_inference_steps

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,
      model_name_or_path=model_name_or_path,
      pipeline_class=MotifVideoPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=("A cinematic drone shot gliding over a misty mountain lake at sunrise. "
              "Golden light pierces the fog, water ripples gently, distant peaks emerge "
              "slowly. Smooth camera motion, natural parallax, ultra-realistic, cinematic."),
      negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted",
      height=736,
      width=1280,
      num_frames=121,
      num_inference_steps=num_inference_steps,
    ),
  )


@ModelRegistry.register("motif_video_i2v", default=_MOTIF_VIDEO_HF_ID, task=TaskType.I2V)
def motif_video_i2v_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Motif-Video-2B image-to-video model.

  The i2v pipeline requires the `feature_extractor` (SigLIP) component and animates the
  provided first frame; the conditioning image is resized to the target resolution.
  """

  from diffusers import MotifVideoImage2VideoPipeline

  model_name_or_path = _path(_MOTIF_VIDEO_HF_ID, args=args)
  num_inference_steps = 50 if args.num_inference_steps is None else args.num_inference_steps

  height = 736 if args.height is None else args.height
  width = 1280 if args.width is None else args.width
  image = _motif_video_i2v_image(model_name_or_path, args)
  image = image.resize((width, height))

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.I2V,
      model_name_or_path=model_name_or_path,
      pipeline_class=MotifVideoImage2VideoPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
    ),
    input_data=ModelInput(
      prompt=("The scene comes to life with gentle natural motion: soft wind, subtle light "
              "changes, smooth cinematic camera drift."),
      negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted",
      image=image,
      height=height,
      width=width,
      num_frames=121,
      num_inference_steps=num_inference_steps,
    ),
  )
