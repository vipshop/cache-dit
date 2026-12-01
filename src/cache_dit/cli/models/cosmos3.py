import argparse
import os

from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


def _boogu_post_init_hook(pipe):
  """Wrap pipe.__call__ to translate standard cache-dit param names to BooguImagePipeline names.

  BooguImagePipeline uses ``instruction`` instead of ``prompt`` and ``input_images``
  instead of ``image``. This hook makes the pipeline compatible with cache-dit's
  standard ModelInput interface.
  """
  _original_call = pipe.__class__.__call__

  def _wrapped_call(self, **kwargs):
    if "prompt" in kwargs:
      kwargs["instruction"] = kwargs.pop("prompt")
    if "negative_prompt" in kwargs:
      kwargs["negative_instruction"] = kwargs.pop("negative_prompt")
    if "image" in kwargs:
      kwargs["input_images"] = kwargs.pop("image")
    return _original_call(self, **kwargs)

  pipe.__class__.__call__ = _wrapped_call


@ModelRegistry.register("cosmos3_omni_t2v", default="nvidia/Cosmos3-Nano", task=TaskType.T2V)
@ModelRegistry.register("cosmos3_omni_t2i", default="nvidia/Cosmos3-Nano", task=TaskType.T2I)
def cosmos3_omni_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Cosmos3OmniPipeline

  model_name_or_path = _path("nvidia/Cosmos3-Nano", args=args)

  class _Cosmos3OmniPipelineLoader:
    """Load Cosmos3OmniPipeline with the optional guardrail disabled.

    The Cosmos guardrail requires the optional `cosmos_guardrail` package
    (plus extra model downloads). Disable it so the benchmark model runs
    out of the box (the returned object is a genuine Cosmos3OmniPipeline,
    so cache-dit adapter matching works). Install `cosmos_guardrail` and
    pass `enable_safety_checker=True` to generate real content under the
    NVIDIA Open Model License terms.
    """

    @staticmethod
    def from_pretrained(*fp_args, **fp_kwargs):
      fp_kwargs.setdefault("enable_safety_checker", False)
      return Cosmos3OmniPipeline.from_pretrained(*fp_args, **fp_kwargs)

  # Cosmos3 Omni selects the task from `num_frames`: 1 -> T2I, >1 -> T2V.
  is_t2i = "t2i" in args.model.lower()
  num_frames = 1 if is_t2i else 93

  # The pipeline output field is `video` (list of PIL frames), not `frames`;
  # rename so the generic T2V/T2I output handling can pick it up.
  def _patch_output_alias(pipe, **kwargs):
    _original_call = pipe.__class__.__call__

    def _wrapped_call(self, **call_kwargs):
      output = _original_call(self, **call_kwargs)
      if hasattr(output, "video") and not hasattr(output, "frames"):
        if is_t2i:
          output.images = output.video  # list of PIL frames; T2I -> 1 frame
        else:
          output.frames = [output.video]
      return output

    pipe.__class__.__call__ = _wrapped_call

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I if is_t2i else TaskType.T2V,
      model_name_or_path=model_name_or_path,
      pipeline_class=_Cosmos3OmniPipelineLoader,
      bnb_4bit_components=["transformer"],
      post_init_hook=_patch_output_alias,
    ),
    input_data=ModelInput(
      prompt=("A high-tech warehouse robot arm carefully picks up a glass vial "
              "from a metal tray and places it into a padded container, smooth "
              "and precise motion, photorealistic, cinematic lighting"),
      height=480,
      width=832,
      num_frames=num_frames,
      num_inference_steps=35,
      guidance_scale=6.0,
    ),
  )


@ModelRegistry.register("boogu_image_edit",
                        default="BOOGU-IMAGE/Boogu-Image-0.1-Edit",
                        task=TaskType.IE2I)
def boogu_image_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from ...models.pipelines.boogu_image import BooguImagePipeline

  if args.image_path is not None:
    image = load_image(args.image_path).convert("RGB")
  elif _force_use_local_data():
    image = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/boogu_01.png")).convert("RGB")
  else:
    image = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/boogu_01.png").convert("RGB")

  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  image = image.resize((width, height))

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,
      model_name_or_path=_path("BOOGU-IMAGE/Boogu-Image-0.1-Edit"),
      pipeline_class=BooguImagePipeline,
      post_init_hook=_boogu_post_init_hook,
    ),
    input_data=ModelInput(
      prompt="Turn the cat into a golden statue",
      height=height,
      width=width,
      num_inference_steps=50,
      image=image,
      extra_input_kwargs={
        "text_guidance_scale": 4.0,
      },
    ),
  )
