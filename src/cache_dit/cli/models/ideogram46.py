import argparse
import os
from typing import Any, Dict

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path, _repo_root

logger = init_logger(__name__)

_IDEOGRAM46_PROMPT = (
  "A studio photograph of an orange cat holding a white sign that reads hello world, "
  "soft diffused studio lighting, sharp focus")
_IDEOGRAM46_EDIT_PROMPT = "Change the hat to a red wizard hat, keep everything else the same."
_IDEOGRAM46_STEPS = 12


class _Ideogram46ModelAdapter(ModelAdapter):
  """Ideogram 4.6 adapter mapping edit images to `reference_images` and selecting CFG mode.

  `Ideogram46Pipeline` takes reference images as one list per prompt (`reference_images`),
  while the generic edit CLI input is a single `image`; `call_pipe` performs that mapping.
  The pipeline runs one transformer forward per step at `guidance_scale=1.0` and a second
  sequential negative pass above 1.0, so `enable_separate_cfg` is injected into a copy of
  the optimize kwargs only when the resolved guidance scale is not 1.0. Leaving it unset at
  1.0 keeps cache-dit's inferred-cadence guard armed.
  """

  def prepare_input_data(self):
    input_kwargs, extra_optimize_kwargs = super().prepare_input_data()
    optimize_kwargs = dict(extra_optimize_kwargs)
    guidance_scale = input_kwargs.get("guidance_scale", 1.0)
    if guidance_scale is not None and float(guidance_scale) != 1.0:
      optimize_kwargs["enable_separate_cfg"] = True
    return input_kwargs, optimize_kwargs

  def call_pipe(self, pipe, kwargs: Dict[str, Any]):
    kwargs = dict(kwargs)
    image = kwargs.pop("image", None)
    if image is not None and "reference_images" not in kwargs:
      images = image if isinstance(image, list) else [image]
      kwargs["reference_images"] = [images]
    return super().call_pipe(pipe, kwargs)


def _ideogram46_edit_image():
  from diffusers.utils import load_image

  local = os.path.join(_repo_root(), "examples/data/yarn-art-pikachu.png")
  if os.path.isfile(local):
    return load_image(local).convert("RGB")
  return load_image(
    "https://github.com/vipshop/cache-dit/raw/main/examples/data/yarn-art-pikachu.png").convert(
      "RGB")


@ModelRegistry.register("ideogram46", default="ideogram-ai/Ideogram-4.6-dev", task=TaskType.T2I)
@ModelRegistry.register("ideogram46_edit",
                        default="ideogram-ai/Ideogram-4.6-dev",
                        task=TaskType.IE2I)
def ideogram46_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Ideogram 4.6 dev text-to-image and reference-image edit model.

  `Ideogram46Pipeline` packs `[pad][text][reference latents][image]` into one sequence for
  a single 34-block `Ideogram46Transformer2DModel`, and samples in 12 steps without
  classifier-free guidance by default (`guidance_scale=1.0`, one transformer pass per
  step). Passing `guidance_scale > 1.0` adds a sequential negative pass per step.

  :param args: CLI arguments.
  :returns: The Ideogram 4.6 text-to-image or edit adapter.
  """
  from diffusers import Ideogram46Pipeline

  steps = _IDEOGRAM46_STEPS if args.num_inference_steps is None else args.num_inference_steps
  model_path = _path("ideogram-ai/Ideogram-4.6-dev", args=args)
  if args.model == "ideogram46_edit":
    return _Ideogram46ModelAdapter(
      args=args,
      init_config=ModelConfig(
        task_type=TaskType.IE2I,
        model_name_or_path=model_path,
        pipeline_class=Ideogram46Pipeline,
      ),
      input_data=ModelInput(
        prompt=_IDEOGRAM46_EDIT_PROMPT,
        num_inference_steps=steps,
        guidance_scale=1.0,
        image=_ideogram46_edit_image(),
      ),
    )
  return _Ideogram46ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,
      model_name_or_path=model_path,
      pipeline_class=Ideogram46Pipeline,
    ),
    input_data=ModelInput(
      prompt=_IDEOGRAM46_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
      guidance_scale=1.0,
    ),
  )
