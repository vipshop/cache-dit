import argparse
from typing import Any, Dict, List

import PIL.Image
from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

_SANA_WM_PROMPT = ("A young girl holding a white sign stands on a busy city street at dusk, "
                   "pedestrians walking behind her.")


def _sana_wm_intrinsics(image: PIL.Image.Image) -> List[float]:
  """Estimate `[fx, fy, cx, cy]` for a first frame when the caller has no calibration.

  The pipeline treats them as pixels of the *source* image and rescales them onto its own resize +
  center-crop, so a plain pinhole estimate with a ~45° vertical FOV keeps the camera conditioning
  consistent with the frame it actually reads.

  :param image: First-frame image.
  :returns:`[fx, fy, cx, cy]` in source-image pixels.
  """
  width, height = image.size
  focal = 1.2 * max(width, height)
  return [float(focal), float(focal), width / 2.0, height / 2.0]


class _SanaWMModelAdapter(ModelAdapter):
  """SANA-WM model that normalizes the pipeline's un-batched video output.

  `SanaWMPipeline` returns `frames` already un-batched: a `list[PIL.Image]` of length `T` for
  `output_type="pil"` (an `(T, H, W, 3)` array for `"np"`), while `ModelAdapter.run` reads the batched
  `output.frames[0]` layout that every other video pipeline uses. Wrapping the frame list here
  keeps `run`/`save` unchanged.
  """

  def call_pipe(self, pipe, kwargs: Dict[str, Any]):
    from types import SimpleNamespace

    output = super().call_pipe(pipe, kwargs)
    return SimpleNamespace(frames=[output.frames], c2w=output.c2w)


@ModelRegistry.register(
  "sana_wm",
  default="Efficient-Large-Model/SANA-WM_bidirectional-diffusers",
  task=TaskType.I2V,
)
def sana_wm_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """SANA-WM camera-controlled image-to-video model.

  Stage 1 only: the optional LTX-2 refiner is a separate pipeline
  (`Efficient-Large-Model/SANA-WM_bidirectional-diffusers-refiner`) and is not part of this
  model.

  The released recipe is 704×1280 at 161 frames / 60 steps, which is far too heavy for a
  functional check, so the defaults keep the official canvas but shorten the clip to 25 frames
  (`8k + 1` is a hard LTX-2 VAE constraint; the pipeline snaps silently, so a wrong count would
  only show up as a different length) and 8 steps. `--height/--width/--num-frames` override both.

  `action` and `intrinsics` are passed through `extra_input_kwargs` because the CLI has no flags
  for camera trajectories: `action` is the WASD/IJKL DSL (`w-25` = walk forward for 25 frames) and
  `intrinsics` is `[fx, fy, cx, cy]` of the input image. `skip_image_resize` keeps the first frame
  at its native geometry — the pipeline resizes and center-crops it itself and rescales the
  intrinsics to match, so resizing here would resample twice and desync the camera conditioning.

  :param args: CLI arguments.
  :returns: The SANA-WM image-to-video model.
  """
  from diffusers import SanaWMPipeline

  height = 704 if args.height is None else args.height
  width = 1280 if args.width is None else args.width
  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  else:
    image = load_image(
      "https://huggingface.co/datasets/a-r-r-o-w/tiny-meme-dataset-captioned/resolve/main/"
      "images/8.png").convert("RGB")
  # The camera trajectory, not `num_frames`, decides the clip length: `prepare_camera_trajectory`
  # trims `num_frames` to the number of poses an action string produces. Deriving the action from
  # the requested length keeps the two in sync instead of silently shortening the clip.
  num_frames = 25 if args.num_frames is None else args.num_frames

  return _SanaWMModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.I2V,
      model_name_or_path=_path("Efficient-Large-Model/SANA-WM_bidirectional-diffusers", args),
      pipeline_class=SanaWMPipeline,
    ),
    input_data=ModelInput(
      prompt=_SANA_WM_PROMPT,
      image=image,
      height=height,
      width=width,
      num_frames=num_frames,
      num_inference_steps=8,
      guidance_scale=5.0,
      skip_image_resize=True,
      extra_input_kwargs={
        "action": f"w-{num_frames}",
        "intrinsics": _sana_wm_intrinsics(image),
        "output_type": "pil",
      },
    ),
  )
