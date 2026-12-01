import argparse

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)


@ModelRegistry.register("longcat_audio_dit",
                        default="ruixiangma/LongCat-AudioDiT-1B-Diffusers",
                        task=TaskType.T2A)
def longcat_audio_dit_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """LongCat-AudioDiT text-to-speech model (1B diffusers conversion).

  The latent length follows the requested duration (24000 / 2048 = 11.72 frames per second), so
  `audio_duration_s` goes through `extra_input_kwargs`: there is no dedicated input field for it.
  10 s is the reference load used for the acceptance numbers (117 latent frames, well under the
  30 s cap the pipeline hardcodes). Note that 117 is odd: context parallelism over two ranks needs
  `--parallel-params 'ulysses=2,ulysses_anything=true'`, or a duration whose frame count is even
  (5 s = 58, 6 s = 70).

  :param args: CLI arguments.
  :returns: The LongCat-AudioDiT text-to-speech model.
  """
  from diffusers import LongCatAudioDiTPipeline

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2A,  # Text to Audio
      model_name_or_path=_path("ruixiangma/LongCat-AudioDiT-1B-Diffusers", args),
      pipeline_class=LongCatAudioDiTPipeline,
    ),
    input_data=ModelInput(
      prompt=("The sun is setting over the calm ocean, with gentle waves breaking on the shore."),
      num_inference_steps=16,
      guidance_scale=4.0,
      extra_input_kwargs={
        "audio_duration_s": 10.0,
      },
    ),
  )
