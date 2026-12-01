import argparse
import os

from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import _path

logger = init_logger(__name__)

_STABLE_AUDIO_3_CONVERT_HINT = (
  "The official `stabilityai/stable-audio-3-*` repositories ship the stable-audio-tools format "
  "(`model_config.json` + a single `model.safetensors`), not a diffusers layout. Convert it once "
  "with the script shipped by diffusers and point the CLI at the output directory:\n"
  "  python scripts/convert_stable_audio_3_to_diffusers.py \\\n"
  "    --checkpoint_path <sa3-native>/model.safetensors \\\n"
  "    --model_config_path <sa3-native>/model_config.json \\\n"
  "    --output_dir <sa3-diffusers> \\\n"
  "    --text_encoder_repo <sa3-native>/t5gemma-b-b-ul2 --dtype bfloat16")


def _assert_stable_audio_3_layout(model_name_or_path: str) -> None:
  """Fail early when the resolved model path is the native SA3 checkpoint instead of a conversion.

  :param model_name_or_path: Resolved model id or local directory.
  :raises ValueError: When the directory is a native SA3 checkpoint (no `model_index.json`).
  """

  if not os.path.isdir(model_name_or_path):
    return  # a Hub id: `from_pretrained` reports its own error
  if os.path.exists(os.path.join(model_name_or_path, "model_index.json")):
    return
  if os.path.exists(os.path.join(model_name_or_path, "model_config.json")):
    raise ValueError(f"{model_name_or_path} is a native Stable Audio 3 checkpoint. "
                     f"{_STABLE_AUDIO_3_CONVERT_HINT}")


@ModelRegistry.register("stable_audio_3",
                        default="stabilityai/stable-audio-3-medium",
                        task=TaskType.T2A)
def stable_audio_3_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  """Stable Audio 3 text-to-audio model (distilled `medium` checkpoint).

  The latent length follows the requested duration (`ceil(duration * 44100 / 4096)` frames), so
  `duration` goes through `extra_input_kwargs`: there is no dedicated input field for it. 10 s is
  the reference load used for the acceptance numbers (108 latent frames, i.e. `64 + 108 = 172`
  transformer tokens after the 64 memory tokens, divisible by 2 and 4 — context parallelism needs that
  divisibility, or `--parallel-params 'ulysses=2,ulysses_anything=true'`). Unlike Stable Audio 1/2
  the distilled checkpoint default is `guidance_scale=1.0` — CFG is baked into the weights, so every
  step runs a single velocity forward and 8 steps is the shipped schedule. The non-distilled
  `-base` checkpoint needs ~100 steps and
  `guidance_scale > 1`; point `STABLE_AUDIO_3_DIR` at it and override `--steps` / `--guidance-scale`.

  :param args: CLI arguments.
  :returns: The Stable Audio 3 text-to-audio model.
  """

  from diffusers import StableAudio3Pipeline

  if getattr(args, "parallel_vae", False):
    raise NotImplementedError(
      "Stable Audio 3 has an audio VAE (`AutoencoderSAME`, a 1-D convolutional decoder) and no "
      "registered VAE parallel planner; its decode is only ~8% of the run, so `vae=true` in "
      "`--parallel-params` is not applicable.")

  model_name_or_path = _path("stabilityai/stable-audio-3-medium", args)
  _assert_stable_audio_3_layout(model_name_or_path)

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2A,  # Text to Audio
      model_name_or_path=model_name_or_path,
      pipeline_class=StableAudio3Pipeline,
    ),
    input_data=ModelInput(
      prompt=("A gentle piano melody with soft strings in a concert hall, "
              "warm and intimate, with a slow build."),
      num_inference_steps=8,
      guidance_scale=1.0,
      extra_input_kwargs={
        "duration": 10.0,
      },
    ),
  )
