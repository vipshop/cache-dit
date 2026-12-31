import argparse
import os
from typing import Optional

from diffusers.utils import load_image

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..params import resolve_cache_params
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, FLUX2_SKIP_INPUT_IMAGE2, _force_use_local_data, _path, _repo_root

logger = init_logger(__name__)

from .flux2 import _flux2_params_modifiers


def _flux3_drop_prompt_upsampler(pipe) -> None:
  """Drop the (separate) prompt upsampler step so `prompt` is encoded as given.

  The upsampler is a different checkpoint (`black-forest-labs/flux-3-image-klein-pup`, a ~9B VLM),
  not part of the FLUX.3 model itself, so it is unloaded as well instead of taking device memory.
  `pipe.blocks` returns a deepcopy, so pop from the live `_blocks` tree.

  :param pipe: FLUX.3 modular pipeline.
  """
  pipe._blocks.sub_blocks.pop("prompt_upsampler", None)
  pipe.unload_components(["prompt_upsampler", "prompt_upsampler_processor"])


def _flux3_cache_config(
  args: argparse.Namespace,
  max_warmup_steps: int = 4,
) -> Optional[DBCacheConfig]:
  """DBCache config tuned for the 16-step distilled FLUX.3 transformer.

  Only `single_transformer_blocks` (the joint stack) is cached, so `Fn_compute_blocks` is small and
  the residual threshold is higher than the generic default: consecutive steps of a 16-step
  flow-map model move further apart than those of a 50-step model. Image editing reuses the
  reference tokens and moves less per step, so it caches earlier steps and needs a longer warmup to
  keep the high-frequency detail (SSIM) intact.

  :param args: CLI arguments.
  :param max_warmup_steps: Steps always computed before caching is allowed.
  :returns: The DBCache config, or None when caching is disabled.
  """
  if not args.cache:
    return None
  steps = 16 if args.num_inference_steps is None else args.num_inference_steps
  _, explicit = resolve_cache_params(getattr(args, "cache_params", None) or {})
  return DBCacheConfig(
    Fn_compute_blocks=explicit.get("Fn_compute_blocks", 4),
    Bn_compute_blocks=explicit.get("Bn_compute_blocks", 0),
    max_warmup_steps=explicit.get("max_warmup_steps", min(max_warmup_steps, max(1, steps // 2))),
    warmup_interval=explicit.get("warmup_interval", 1),
    max_cached_steps=explicit.get("max_cached_steps", -1),
    max_continuous_cached_steps=explicit.get("max_continuous_cached_steps", -1),
    num_inference_steps=steps,
    # no classifier-free guidance for the step-distilled (flow-map) checkpoint
    enable_separate_cfg=False,
    residual_diff_threshold=explicit.get("residual_diff_threshold", 0.30),
  )


@ModelRegistry.register("flux3", default="black-forest-labs/flux-3-image-klein", task=TaskType.T2I)
def flux3_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Flux3DistilledModularPipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("black-forest-labs/flux-3-image-klein"),
      pipeline_class=Flux3DistilledModularPipeline,
      bnb_4bit_components=[],  # ignored: modular pipelines take no quantization_config
      post_init_hook=_flux3_drop_prompt_upsampler,
      extra_optimize_kwargs={
        "cache_config": _flux3_cache_config(args),
      },
    ),
    input_data=ModelInput(
      prompt=(
        'A chunky knitted diorama: three white cable-knit icebergs with tiny pale blue houses, '
        'a cream banner embroidered "KNITTED ICEBERG VILLAGE", a giant magenta knitted whale tail '
        "bursting from a yarn sea"),
      height=1024,
      width=1024,
      num_inference_steps=16,
    ),
  )


def _flux3_klein_fused_post_init_hook(pipe) -> None:
  """Drop the prompt upsampler and install cache-dit's fused ops on the transformer.

  FLUX.3 is a `ModularPipeline`, so there is no cache-dit pipeline subclass: the transformer's
  `__class__` is swapped in place right after the weights are loaded, i.e. before
  `enable_cache`, `maybe_compile_transformer` and any offload hook.

  :param pipe: FLUX.3 modular pipeline.
  """

  from cache_dit.models.pipelines.flux3_klein.transformer_flux3_klein import upgrade_transformer

  _flux3_drop_prompt_upsampler(pipe)
  upgrade_transformer(pipe.transformer)


@ModelRegistry.register("flux3_fused",
                        default="black-forest-labs/flux-3-image-klein",
                        task=TaskType.T2I)
def flux3_fused_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Flux3DistilledModularPipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("black-forest-labs/flux-3-image-klein"),
      pipeline_class=Flux3DistilledModularPipeline,
      bnb_4bit_components=[],  # ignored: modular pipelines take no quantization_config
      post_init_hook=_flux3_klein_fused_post_init_hook,
      extra_optimize_kwargs={
        "cache_config": _flux3_cache_config(args),
      },
    ),
    input_data=ModelInput(
      prompt=(
        'A chunky knitted diorama: three white cable-knit icebergs with tiny pale blue houses, '
        'a cream banner embroidered "KNITTED ICEBERG VILLAGE", a giant magenta knitted whale tail '
        "bursting from a yarn sea"),
      height=1024,
      width=1024,
      num_inference_steps=16,
    ),
  )


@ModelRegistry.register("flux3_edit",
                        default="black-forest-labs/flux-3-image-klein",
                        task=TaskType.IE2I)
def flux3_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Flux3DistilledModularPipeline

  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  if _force_use_local_data():
    image = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/edit2509_2.jpg"))
  else:
    image = load_image("https://github.com/vipshop/cache-dit/raw/main/examples/data/edit2509_2.jpg")
  image = image.resize((width, height))

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=_path("black-forest-labs/flux-3-image-klein"),
      pipeline_class=Flux3DistilledModularPipeline,
      bnb_4bit_components=[],  # ignored: modular pipelines take no quantization_config
      post_init_hook=_flux3_drop_prompt_upsampler,
      extra_optimize_kwargs={
        "cache_config": _flux3_cache_config(args, max_warmup_steps=8),
      },
    ),
    input_data=ModelInput(
      prompt=("The same bear, now sitting in a chunky knitted diorama of a snowy village at night, "
              "tiny pale blue houses behind it and embroidered stars above the peaks"),
      height=height,
      width=width,
      num_inference_steps=16,
      image=[image],
    ),
  )


@ModelRegistry.register("flux2_klein_9b_kv_edit",
                        default="black-forest-labs/FLUX.2-klein-9b-kv",
                        task=TaskType.IE2I)
def flux2_klein_kv_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import Flux2KleinKVPipeline

  model_path = _path("black-forest-labs/FLUX.2-klein-9b-kv")
  height = 1024 if args.height is None else args.height
  width = 1024 if args.width is None else args.width
  # The examples ship with the checkout, so prefer them over a GitHub raw download that stalls on
  # unstable networks. The CACHE_DIT_DIR override and the URL fallback stay for stripped installs.
  local_data_dir = os.path.join(_repo_root(), "examples", "data")
  local_image1 = os.path.join(local_data_dir, "edit2509_2.jpg")
  local_image2 = os.path.join(local_data_dir, "visualcloze", "12265_00.jpg")
  if os.path.exists(local_image1) and os.path.exists(local_image2):
    image1 = load_image(local_image1)
    image2 = load_image(local_image2)
  elif _force_use_local_data():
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
      pipeline_class=Flux2KleinKVPipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      # Extra init args for DBCacheConfig, ParamsModifier, etc.
      extra_optimize_kwargs={
        "params_modifiers": params_modifiers,
        "enable_separate_cfg": False,  # no separate cfg for klein kv model
      },
    ),
    input_data=ModelInput(
      prompt="A cute bear wearing this clothing, sitting on the beach, watching the sunset.",
      height=height,
      width=width,
      num_inference_steps=4,
      image=[image1] if FLUX2_SKIP_INPUT_IMAGE2 else [image1, image2],
    ),
  )
