import argparse
import os
from typing import Optional

from diffusers.utils import load_image

from ...caching import DBCacheConfig
from ...logger import init_logger
from ..params import resolve_cache_params
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


def _qwen_image_21_cache_config(
  args: argparse.Namespace,
  steps: int,
  *,
  separate_cfg: bool,
  distilled: bool,
) -> Optional[DBCacheConfig]:
  """DBCache config tuned for the Qwen-Image 2.1 family.

  The transformer runs a single forward per step unless classifier-free guidance is enabled with
  `true_cfg_scale > 1`, so `enable_separate_cfg` has to follow the actual number of forwards or
  cache-dit counts every step as half a step. `Fn_compute_blocks=1` keeps the cached prefix short
  and both checkpoints are flow-matching, where consecutive steps of the 8-step distilled one move
  further apart than those of the 40-step base model.

  :param args: CLI arguments.
  :param steps: Denoising steps the pipeline will actually run.
  :param separate_cfg: Whether the pipeline runs a negative branch as a second forward.
  :param distilled: Whether the checkpoint is the few-step Turbo variant.
  :returns: The DBCache config, or None when caching is disabled.
  """

  if not args.cache:
    return None
  # A model-provided cache config normally overrides the CLI knobs, so the `ws`/`rdt` keys of
  # --cache-config would be silently ignored. Honour an explicit value and fall back to the tuned
  # default otherwise.
  _, explicit = resolve_cache_params(getattr(args, "cache_params", None) or {})
  warmup = explicit.get("max_warmup_steps", min(4, max(1, steps // 4)))
  threshold = explicit.get("residual_diff_threshold", 0.24 if distilled else 0.12)
  return DBCacheConfig(
    Fn_compute_blocks=explicit.get("Fn_compute_blocks", 1),
    Bn_compute_blocks=explicit.get("Bn_compute_blocks", 0),
    max_warmup_steps=warmup,
    warmup_interval=explicit.get("warmup_interval", 1),
    max_cached_steps=explicit.get("max_cached_steps", -1),
    max_continuous_cached_steps=explicit.get("max_continuous_cached_steps", -1),
    num_inference_steps=steps,
    enable_separate_cfg=separate_cfg,
    residual_diff_threshold=threshold,
  )


def _qwen_image_21_edit_image(
  args: argparse.Namespace,
  model_path_or_name: str,
) -> "PIL.Image.Image":
  """Load the yacht sketch shipped with the Qwen-Image 2.1 Turbo assets.

  :param args: CLI arguments.
  :param model_path_or_name: Model id or local directory of the current model.
  :returns: The condition image used by the edit models.
  """

  # "Qwen/Qwen-Image-2.1-Turbo" resolves to QWEN_IMAGE_21_TURBO_DIR when it is set
  candidates = [model_path_or_name, _path("Qwen/Qwen-Image-2.1-Turbo")]
  for base in candidates:
    if not os.path.isdir(base):
      continue
    path = os.path.join(base, "assets", "turbo-boat-input.png")
    if os.path.exists(path):
      return load_image(path)
  return load_image(
    "https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/raw/main/assets/turbo-boat-input.png")


def _qwen_image_21_modular_cfg_guider(pipe) -> None:
  """Replace the modular pipeline's guider with a CFG one.

  `ModularPipeline.__call__` does not route `guidance_scale` into a component config, so the
  default guider of the modular pipeline always samples without guidance. The image-conditioned
  workflow needs the replacement to actually run the negative branch.

  :param pipe: The freshly constructed modular pipeline.
  """

  from diffusers import ClassifierFreeGuidance

  pipe.update_components(guider=ClassifierFreeGuidance(guidance_scale=4.0))


_QWEN_IMAGE_21_PROMPT = (
  "A capybara wearing a wizard hat, reading a book by candlelight, oil painting")
_QWEN_IMAGE_21_EDIT_PROMPT = (
  "Turn this yacht design sketch into a painted side view of the finished yacht, broadside on a calm "
  "deep-blue sea, black hull, white superstructures and mast, yellow funnel, sunlight from the front "
  "left with a bright reflection path on the water.")


@ModelRegistry.register("qwen_image_21", default="Qwen/Qwen-Image-2.1", task=TaskType.T2I)
def qwen_image_21_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImage21Pipeline

  steps = 40 if args.num_inference_steps is None else args.num_inference_steps
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Qwen/Qwen-Image-2.1", args),
      pipeline_class=QwenImage21Pipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args,
                                                    steps,
                                                    separate_cfg=False,
                                                    distilled=False),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=1.0,  # sampled without guidance by default
    ),
  )


@ModelRegistry.register("qwen_image_21_fused", default="Qwen/Qwen-Image-2.1", task=TaskType.T2I)
def qwen_image_21_fused_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from cache_dit.models.pipelines.qwen_image21 import _QwenImage21Pipeline

  steps = 40 if args.num_inference_steps is None else args.num_inference_steps
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Qwen/Qwen-Image-2.1", args),
      pipeline_class=_QwenImage21Pipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args,
                                                    steps,
                                                    separate_cfg=False,
                                                    distilled=False),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=1.0,
    ),
  )


@ModelRegistry.register("qwen_image_21_turbo_fused",
                        default="Qwen/Qwen-Image-2.1-Turbo",
                        task=TaskType.T2I)
def qwen_image_21_turbo_fused_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from cache_dit.models.pipelines.qwen_image21 import _QwenImage21Pipeline

  # The checkpoint ships its own 8-point sigma grid; `num_inference_steps` does not override it.
  steps = 8
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Qwen/Qwen-Image-2.1-Turbo", args),
      pipeline_class=_QwenImage21Pipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args, steps, separate_cfg=False,
                                                    distilled=True),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=1.0,
    ),
  )


@ModelRegistry.register("qwen_image_21_turbo",
                        default="Qwen/Qwen-Image-2.1-Turbo",
                        task=TaskType.T2I)
def qwen_image_21_turbo_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImage21Pipeline

  # The checkpoint ships its own 8-point sigma grid; `num_inference_steps` does not override it.
  steps = 8
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Qwen/Qwen-Image-2.1-Turbo", args),
      pipeline_class=QwenImage21Pipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args, steps, separate_cfg=False,
                                                    distilled=True),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=1.0,
    ),
  )


@ModelRegistry.register("qwen_image_21_edit", default="Qwen/Qwen-Image-2.1", task=TaskType.IE2I)
def qwen_image_21_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImage21Pipeline

  steps = 40 if args.num_inference_steps is None else args.num_inference_steps
  model_path_or_name = _path("Qwen/Qwen-Image-2.1", args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=model_path_or_name,
      pipeline_class=QwenImage21Pipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args, steps, separate_cfg=True,
                                                    distilled=False),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_EDIT_PROMPT,
      negative_prompt="blurry, low quality",
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=4.0,  # separate cfg: one negative branch per step
      image=[_qwen_image_21_edit_image(args, model_path_or_name)],
    ),
  )


@ModelRegistry.register("qwen_image_21_turbo_edit",
                        default="Qwen/Qwen-Image-2.1-Turbo",
                        task=TaskType.IE2I)
def qwen_image_21_turbo_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImage21Pipeline

  steps = 8
  model_path_or_name = _path("Qwen/Qwen-Image-2.1-Turbo", args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=model_path_or_name,
      pipeline_class=QwenImage21Pipeline,
      bnb_4bit_components=["text_encoder", "transformer"],
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args, steps, separate_cfg=False,
                                                    distilled=True),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_EDIT_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=1.0,
      image=[_qwen_image_21_edit_image(args, model_path_or_name)],
    ),
  )


@ModelRegistry.register("qwen_image_21_modular", default="Qwen/Qwen-Image-2.1", task=TaskType.T2I)
def qwen_image_21_modular_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImage21AutoBlocks, QwenImage21ModularPipeline

  steps = 40 if args.num_inference_steps is None else args.num_inference_steps
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Qwen/Qwen-Image-2.1", args),
      pipeline_class=QwenImage21ModularPipeline,
      bnb_4bit_components=[],  # ignored: modular pipelines take no quantization_config
      # the Qwen-Image 2.1 repo has no `modular_model_index.json`, so the blocks are explicit
      modular_blocks_factory=QwenImage21AutoBlocks,
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args,
                                                    steps,
                                                    separate_cfg=False,
                                                    distilled=False),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
    ),
  )


@ModelRegistry.register("qwen_image_21_turbo_modular",
                        default="Qwen/Qwen-Image-2.1-Turbo",
                        task=TaskType.T2I)
def qwen_image_21_turbo_modular_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImage21TurboAutoBlocks, QwenImage21TurboModularPipeline

  steps = 8
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Qwen/Qwen-Image-2.1-Turbo", args),
      pipeline_class=QwenImage21TurboModularPipeline,
      bnb_4bit_components=[],  # ignored: modular pipelines take no quantization_config
      # the Qwen-Image 2.1 repo has no `modular_model_index.json`, so the blocks are explicit
      modular_blocks_factory=QwenImage21TurboAutoBlocks,
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args, steps, separate_cfg=False,
                                                    distilled=True),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
    ),
  )


@ModelRegistry.register("qwen_image_21_modular_edit",
                        default="Qwen/Qwen-Image-2.1",
                        task=TaskType.IE2I)
def qwen_image_21_modular_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImage21AutoBlocks, QwenImage21ModularPipeline

  steps = 40 if args.num_inference_steps is None else args.num_inference_steps
  model_path_or_name = _path("Qwen/Qwen-Image-2.1", args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=model_path_or_name,
      pipeline_class=QwenImage21ModularPipeline,
      bnb_4bit_components=[],
      modular_blocks_factory=QwenImage21AutoBlocks,
      # the modular guider defaults to guidance_scale=1.0, i.e. no negative branch
      post_init_hook=_qwen_image_21_modular_cfg_guider,
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args, steps, separate_cfg=True,
                                                    distilled=False),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_EDIT_PROMPT,
      negative_prompt="blurry, low quality",
      height=1024,
      width=1024,
      num_inference_steps=steps,
      image=[_qwen_image_21_edit_image(args, model_path_or_name)],
    ),
  )


@ModelRegistry.register("qwen_image_21_turbo_modular_edit",
                        default="Qwen/Qwen-Image-2.1-Turbo",
                        task=TaskType.IE2I)
def qwen_image_21_turbo_modular_edit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import QwenImage21TurboAutoBlocks, QwenImage21TurboModularPipeline

  steps = 8
  model_path_or_name = _path("Qwen/Qwen-Image-2.1-Turbo", args)
  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.IE2I,  # Image Editing to Image
      model_name_or_path=model_path_or_name,
      pipeline_class=QwenImage21TurboModularPipeline,
      bnb_4bit_components=[],
      modular_blocks_factory=QwenImage21TurboAutoBlocks,
      extra_optimize_kwargs={
        "cache_config": _qwen_image_21_cache_config(args, steps, separate_cfg=False,
                                                    distilled=True),
      },
    ),
    input_data=ModelInput(
      prompt=_QWEN_IMAGE_21_EDIT_PROMPT,
      height=1024,
      width=1024,
      num_inference_steps=steps,
      true_cfg_scale=1.0,
      image=[_qwen_image_21_edit_image(args, model_path_or_name)],
    ),
  )
