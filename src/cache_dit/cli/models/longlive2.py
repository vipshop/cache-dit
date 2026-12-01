import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

_LONGLIVE2_PROMPT = (
  "A compact silver robot with one blue optic walks through a clean robotics lab, "
  "smooth tracking camera, soft studio light, highly detailed.")

_LONGLIVE2_DEFAULT = "Efficient-Large-Model/LongLive-2.0-5B"


@ModelRegistry.register("longlive2", default=_LONGLIVE2_DEFAULT, task=TaskType.T2V)
def longlive2_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """LongLive 2.0 (chunk-causal Wan2.2-TI2V-5B generator) text-to-video model.

  `LONGLIVE2_DIR` points at an assembled checkpoint directory: `transformer/` (converted from the
  released native `model_bf16.pt`, see `cache_dit.models.pipelines.longlive2.convert`), plus the
  `text_encoder/`, `tokenizer/`, `vae/` and `scheduler/` of `Wan-AI/Wan2.2-TI2V-5B-Diffusers`. The
  generator is chunk-causal and distilled to 4 steps without CFG, and the latent frame count must be
  a multiple of the 8-frame chunk, so 61 frames is the shortest two-chunk clip.

  :param args: CLI arguments.
  :returns: The LongLive 2.0 model.
  """
  from ...models.pipelines.longlive2 import LongLive2Pipeline

  height = 480 if args.height is None else args.height
  width = 832 if args.width is None else args.width
  num_frames = 61 if args.num_frames is None else args.num_frames

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,
      model_name_or_path=_path(_LONGLIVE2_DEFAULT, args),
      pipeline_class=LongLive2Pipeline,
    ),
    input_data=ModelInput(
      prompt=_LONGLIVE2_PROMPT,
      height=height,
      width=width,
      num_frames=num_frames,
      num_inference_steps=4,
      guidance_scale=1.0,
      # The writer takes PIL frames; the pipeline default returns one `(T, H, W, C)` array instead.
      extra_input_kwargs={"output_type": "pil"},
    ),
  )
