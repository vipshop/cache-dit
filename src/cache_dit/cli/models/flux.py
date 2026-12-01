import argparse
import os

from diffusers.utils import load_image

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


@ModelRegistry.register("flux", default="black-forest-labs/FLUX.1-dev", task=TaskType.T2I)
@ModelRegistry.register("flux_nunchaku",
                        default="nunchaku-tech/nunchaku-flux.1-dev",
                        task=TaskType.T2I,
                        path_slot="transformer_path",
                        base_default="black-forest-labs/FLUX.1-dev")
def flux_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import FluxPipeline

  if "nunchaku" in args.model.lower():
    from nunchaku.models.transformers.transformer_flux_v2 import (
      NunchakuFluxTransformer2DModelV2, )

    nunchaku_flux_dir = _path(
      "nunchaku-tech/nunchaku-flux.1-dev",
      args=args,
      transformer=True,
    )
    transformer = NunchakuFluxTransformer2DModelV2.from_pretrained(
      f"{nunchaku_flux_dir}/svdq-int4_r32-flux.1-dev.safetensors", )
  else:
    transformer = None

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("black-forest-labs/FLUX.1-dev"),
      pipeline_class=FluxPipeline,
      transformer=transformer,  # maybe use Nunchaku Flux transformer
      # `text_encoder_2` will be quantized when `--quantize-params text_encoder=bnb_4bit`
      # is set. Only hints for quantization.
      bnb_4bit_components=["text_encoder_2"],
    ),
    input_data=ModelInput(
      prompt="A cat holding a sign that says hello world",
      height=1024,
      width=1024,
      num_inference_steps=28,
    ),
  )


@ModelRegistry.register("flux_fill",
                        default="black-forest-labs/FLUX.1-Fill-dev",
                        task=TaskType.IE2I)
def flux_fill_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import FluxFillPipeline

  if _force_use_local_data():
    image = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/cup.png"))
    mask_image = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/cup_mask.png"))
  else:
    image = load_image("https://github.com/vipshop/cache-dit/raw/main/examples/data/cup.png")
    mask_image = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/cup_mask.png")

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=_path("black-forest-labs/FLUX.1-Fill-dev"),
      pipeline_class=FluxFillPipeline,
      # `text_encoder_2` will be quantized when `--quantize-params text_encoder=bnb_4bit`
      # is set. Only hints for quantization.
      bnb_4bit_components=["text_encoder_2"],
    ),
    input_data=ModelInput(
      prompt="a white paper cup",
      image=image,
      mask_image=mask_image,
      guidance_scale=30,
      height=1024,
      width=1024,
      num_inference_steps=28,
    ),
  )
