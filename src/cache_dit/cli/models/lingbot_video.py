import argparse
from typing import Any, Dict

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

# LingBot-Video is trained on the structured JSON caption form produced by its prompt rewriter, so
# the bundled prompt keeps that shape: a plain sentence leaves most of the conditioning empty.
_LINGBOT_VIDEO_PROMPT = (
  '{"comprehensive_description": {"scene_content_description": "A red vintage motorcycle is '
  'parked on a quiet cobblestone street at sunset. The camera slowly pushes in toward the fuel '
  'tank while warm light glints off the chrome exhaust pipes and the background buildings blur '
  'into a soft golden bokeh.", "camera_movement_description": "The camera moves forward slowly at '
  'eye level, keeping the motorcycle centered."}, "camera_info": {"color": "Warm", "frame_size": '
  '"Medium", "shot_type_angle": "Eye level", "lens_size": "Medium", "composition": "Center", '
  '"lighting": "Soft light", "lighting_type": "Sunset"}, "world_knowledge": []}')


class _LingBotVideoModelAdapter(ModelAdapter):
  """LingBot-Video model that exposes `frames` through a plain namespace.

  `LingBotVideoPipelineOutput` subclasses diffusers' `BaseOutput`, i.e. it *is* an `OrderedDict`, so
  `LingBotVideoPipeline`'s `frames` field would be dropped by the video-output parse (it reads the
  `videos` key of a dict-shaped output). Wrapping the frame list in a `SimpleNamespace` keeps the
  `frames[0]` layout that the other video models use.
  """

  def call_pipe(self, pipe, kwargs: Dict[str, Any]):
    from types import SimpleNamespace

    output = super().call_pipe(pipe, kwargs)
    return SimpleNamespace(frames=output.frames)


@ModelRegistry.register(
  "lingbot_video",
  default="robbyant/lingbot-video-dense-1.3b",
  task=TaskType.T2V,
)
def lingbot_video_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """LingBot-Video Dense 1.3B text-to-video model.

  The checkpoint ships its own pipeline (`LingBotVideoPipeline`), so cache-dit loads the built-in
  copy from `cache_dit.models.pipelines.lingbot_video`. Defaults follow the official recipe:
  480x832, 81 frames (24 fps), 40 steps, CFG 3.0 and flow-matching shift 3.0. `--num-frames 1`
  renders a single image instead of a clip; `--num-frames/--height/--width/--steps` override the
  rest.

  :param args: CLI arguments.
  :returns: The LingBot-Video Dense model.
  """
  from ...models.pipelines.lingbot_video import LingBotVideoPipeline

  height = 480 if args.height is None else args.height
  width = 832 if args.width is None else args.width
  num_frames = 81 if args.num_frames is None else args.num_frames
  num_inference_steps = 40 if args.num_inference_steps is None else args.num_inference_steps

  return _LingBotVideoModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2V,
      model_name_or_path=_path("robbyant/lingbot-video-dense-1.3b", args),
      pipeline_class=LingBotVideoPipeline,
    ),
    input_data=ModelInput(
      prompt=_LINGBOT_VIDEO_PROMPT,
      height=height,
      width=width,
      num_frames=num_frames,
      num_inference_steps=num_inference_steps,
      guidance_scale=3.0,
      # The writer takes PIL frames; the pipeline default returns one `(T, H, W, C)` array instead.
      extra_input_kwargs={"output_type": "pil"},
    ),
  )
