import argparse
import os
from typing import List

from diffusers.utils import load_image

from ...caching import DBCacheConfig, ParamsModifier
from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, FLUX2_SKIP_INPUT_IMAGE2, _force_use_local_data, _path

logger = init_logger(__name__)


def _flux2_params_modifiers(args: argparse.Namespace) -> List[ParamsModifier]:
  return [
    ParamsModifier(
      # Modified config only for transformer_blocks
      # Must call the `reset` method of DBCacheConfig.
      cache_config=DBCacheConfig().reset(residual_diff_threshold=args.residual_diff_threshold, ), ),
    ParamsModifier(
      # Modified config only for single_transformer_blocks
      # NOTE: FLUX.2, single_transformer_blocks should have `higher`
      # residual_diff_threshold because of the precision error
      # accumulation from previous transformer_blocks
      cache_config=DBCacheConfig().reset(residual_diff_threshold=args.residual_diff_threshold *
                                         3, ), ),
  ]


@ModelRegistry.register("flux2", default="black-forest-labs/FLUX.2-dev", task=TaskType.T2I)
def flux2_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Flux2Pipeline

  params_modifiers = _flux2_params_modifiers(args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("black-forest-labs/FLUX.2-dev"),
      pipeline_class=Flux2Pipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      # Extra init args for DBCacheConfig, ParamsModifier, etc.
      extra_optimize_kwargs={
        "params_modifiers": params_modifiers,
      },
    ),
    input_data=ModelInput(
      prompt=(
        "Realistic macro photograph of a hermit crab using a soda can as its shell, "
        "partially emerging from the can, captured with sharp detail and natural colors, "
        "on a sunlit beach with soft shadows and a shallow depth of field, with blurred ocean "
        "waves in the background. The can has the text `BFL Diffusers` on it and it has a color "
        "gradient that start with #FF5733 at the top and transitions to #33FF57 at the bottom."),
      height=1024,
      width=1024,
      num_inference_steps=28,
      guidance_scale=4,
    ),
  )


@ModelRegistry.register("flux2_klein_4b",
                        default="black-forest-labs/FLUX.2-klein-4B",
                        task=TaskType.T2I)
@ModelRegistry.register("flux2_klein_9b",
                        default="black-forest-labs/FLUX.2-klein-9B",
                        task=TaskType.T2I)
@ModelRegistry.register("flux2_klein_base_4b",
                        default="black-forest-labs/FLUX.2-klein-base-4B",
                        task=TaskType.T2I)
@ModelRegistry.register("flux2_klein_base_9b",
                        default="black-forest-labs/FLUX.2-klein-base-9B",
                        task=TaskType.T2I)
def flux2_klein_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Flux2KleinPipeline

  # cfg: guidance_scale > 1 and not is_distilled
  if "base" in args.model.lower():
    num_inference_steps = 50
    guidance_scale = 4.0  # typical cfg for base model
    enable_separate_cfg = True
    if "4b" in args.model.lower():
      model_path = _path("black-forest-labs/FLUX.2-klein-base-4B")
    else:
      model_path = _path("black-forest-labs/FLUX.2-klein-base-9B")
  else:
    num_inference_steps = 4
    guidance_scale = 1.0  # no cfg for klein
    enable_separate_cfg = False
    if "4b" in args.model.lower():
      model_path = _path("black-forest-labs/FLUX.2-klein-4B")
    else:
      model_path = _path("black-forest-labs/FLUX.2-klein-9B")

  params_modifiers = _flux2_params_modifiers(args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=model_path,
      pipeline_class=Flux2KleinPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      # Extra init args for DBCacheConfig, ParamsModifier, etc.
      extra_optimize_kwargs={
        "params_modifiers": params_modifiers,
        "enable_separate_cfg": enable_separate_cfg,
      },
    ),
    input_data=ModelInput(
      prompt="A cute cat sitting on the beach, watching the sunset.",
      height=1024,
      width=1024,
      num_inference_steps=num_inference_steps,
      guidance_scale=guidance_scale,
    ),
  )


@ModelRegistry.register("flux2_klein_4b_edit",
                        default="black-forest-labs/FLUX.2-klein-4B",
                        task=TaskType.IE2I)
@ModelRegistry.register("flux2_klein_9b_edit",
                        default="black-forest-labs/FLUX.2-klein-9B",
                        task=TaskType.IE2I)
@ModelRegistry.register("flux2_klein_base_4b_edit",
                        default="black-forest-labs/FLUX.2-klein-base-4B",
                        task=TaskType.IE2I)
@ModelRegistry.register("flux2_klein_base_9b_edit",
                        default="black-forest-labs/FLUX.2-klein-base-9B",
                        task=TaskType.IE2I)
def flux2_klein_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Flux2KleinPipeline

  # cfg: guidance_scale > 1 and not is_distilled
  if "base" in args.model.lower():
    num_inference_steps = 50
    guidance_scale = 4.0  # typical cfg for base model
    enable_separate_cfg = True
    if "4b" in args.model.lower():
      model_path = _path("black-forest-labs/FLUX.2-klein-base-4B")
    else:
      model_path = _path("black-forest-labs/FLUX.2-klein-base-9B")
  else:
    num_inference_steps = 4
    guidance_scale = 1.0  # no cfg for klein
    enable_separate_cfg = False
    if "4b" in args.model.lower():
      model_path = _path("black-forest-labs/FLUX.2-klein-4B")
    else:
      model_path = _path("black-forest-labs/FLUX.2-klein-9B")

  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  if _force_use_local_data():
    image1 = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/edit2509_2.jpg"))
    image2 = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/visualcloze/12265_00.jpg"))
  else:
    image1 = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/edit2509_2.jpg")  # bear
    image2 = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/visualcloze/12265_00.jpg"
    )  # cloth
  # resize images to desired size
  image1 = image1.resize((width, height))
  image2 = image2.resize((width, height))

  params_modifiers = _flux2_params_modifiers(args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=model_path,
      pipeline_class=Flux2KleinPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      # Extra init args for DBCacheConfig, ParamsModifier, etc.
      extra_optimize_kwargs={
        "params_modifiers": params_modifiers,
        "enable_separate_cfg": enable_separate_cfg,
      },
    ),
    input_data=ModelInput(
      prompt="A cute bear wearing this clothing, sitting on the beach, watching the sunset.",
      height=height,
      width=width,
      num_inference_steps=num_inference_steps,
      guidance_scale=guidance_scale,
      image=[image1] if FLUX2_SKIP_INPUT_IMAGE2 else [image1, image2],
    ),
  )


@ModelRegistry.register("flux2_klein_fused",
                        default="black-forest-labs/FLUX.2-klein-4B",
                        task=TaskType.T2I)
def flux2_klein_fused_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """FLUX.2-Klein-4B through cache-dit's fused-op pipeline (`_Flux2KleinPipeline`).

  Same input as `flux2_klein_4b` (4 steps, no CFG), so the two models differ only in which
  transformer classes run: this one binds the fused normalisation, residual and q/k operators.
  """
  from cache_dit.models.pipelines.flux2_klein import _Flux2KleinPipeline

  params_modifiers = _flux2_params_modifiers(args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("black-forest-labs/FLUX.2-klein-4B"),
      pipeline_class=_Flux2KleinPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      # Extra init args for DBCacheConfig, ParamsModifier, etc.
      extra_optimize_kwargs={
        "params_modifiers": params_modifiers,
        "enable_separate_cfg": False,
      },
    ),
    input_data=ModelInput(
      prompt="A cute cat sitting on the beach, watching the sunset.",
      height=1024,
      width=1024,
      num_inference_steps=4,
      guidance_scale=1.0,
    ),
  )
