import os
from pathlib import Path
from typing import Optional

import argparse

from ..registers import ModelRegistry

_env_path_mapping = {
  "FLUX_DIR": "black-forest-labs/FLUX.1-dev",
  "FLUX_FILL_DIR": "black-forest-labs/FLUX.1-Fill-dev",
  "NUNCHAKU_FLUX_DIR": "nunchaku-tech/nunchaku-flux.1-dev",
  "FLUX_2_DIR": "black-forest-labs/FLUX.2-dev",
  "FLUX_2_KLEIN_4B_DIR": "black-forest-labs/FLUX.2-klein-4B",
  "FLUX_2_KLEIN_BASE_4B_DIR": "black-forest-labs/FLUX.2-klein-base-4B",
  "FLUX_2_KLEIN_9B_DIR": "black-forest-labs/FLUX.2-klein-9B",
  "FLUX_2_KLEIN_BASE_9B_DIR": "black-forest-labs/FLUX.2-klein-base-9B",
  "FLUX_2_KLEIN_9B_KV_DIR": "black-forest-labs/FLUX.2-klein-9b-kv",
  "FLUX_3_DIR": "black-forest-labs/flux-3-image-klein",
  "OVIS_IMAGE_DIR": "AIDC-AI/Ovis-Image-7B",
  "LTX2_DIR": "Lightricks/LTX-2",
  "LTX25_DIR": "Lightricks/LTX-2.5-Diffusers",
  "QWEN_IMAGE_DIR": "Qwen/Qwen-Image",
  "QWEN_IMAGE_2512_DIR": "Qwen/Qwen-Image-2512",
  "QWEN_IMAGE_21_DIR": "Qwen/Qwen-Image-2.1",
  "QWEN_IMAGE_21_TURBO_DIR": "Qwen/Qwen-Image-2.1-Turbo",
  "QWEN_IMAGE_LIGHT_DIR": "lightx2v/Qwen-Image-Lightning",
  "QWEN_IMAGE_EDIT_2509_DIR": "Qwen/Qwen-Image-Edit-2509",
  "QWEN_IMAGE_EDIT_2511_DIR": "Qwen/Qwen-Image-Edit-2511",
  "QWEN_IMAGE_EDIT_2511_LIGHT_DIR": "lightx2v/Qwen-Image-Edit-2511-Lightning",
  "QWEN_IMAGE_CONTROLNET_DIR": "InstantX/Qwen-Image-ControlNet-Inpainting",
  "QWEN_IMAGE_LAYERED_DIR": "Qwen/Qwen-Image-Layered",
  "SKYREELS_V2_DIR": "Skywork/SkyReels-V2-T2V-14B-720P-Diffusers",
  "WAN_DIR": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "WAN_2_2_DIR": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
  "WAN_I2V_DIR": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
  "WAN_2_2_I2V_DIR": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
  "WAN_2_2_S2V_DIR": "Wan-AI/Wan2.2-S2V-14B-Diffusers",
  "WAN_2_2_TI2V_DIR": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
  "WAN_VACE_DIR": "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
  "WAN_2_2_VACE_DIR": "linoyts/Wan2.2-VACE-Fun-14B-diffusers",
  "ZIMAGE_DIR": "Tongyi-MAI/Z-Image",
  "ZIMAGE_TURBO_DIR": "Tongyi-MAI/Z-Image-Turbo",
  "NUNCHAKU_ZIMAGE_TURBO_DIR": "nunchaku-tech/nunchaku-z-image-turbo",
  "Z_IMAGE_TURBO_CONTROLNET_2_1_DIR": "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1",
  "Z_IMAGE_TURBO_CONTROLNET_2_0_DIR": "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.0",
  "LONGCAT_IMAGE_DIR": "meituan-longcat/LongCat-Image",
  "LONGCAT_IMAGE_EDIT_DIR": "meituan-longcat/LongCat-Image-Edit",
  "LONGCAT_AUDIO_DIT_1B_DIR": "ruixiangma/LongCat-AudioDiT-1B-Diffusers",
  "LONGCAT_AUDIO_DIT_35B_DIR": "saddam213/LongCat-AudioDiT-3.5B-diffusers",
  "STABLE_AUDIO_3_DIR": "stabilityai/stable-audio-3-medium",
  "GLM_IMAGE_DIR": "zai-org/GLM-Image",
  "FIRERED_IMAGE_EDIT_1_DIR": "FireRedTeam/FireRed-Image-Edit-1.0",
  "FIRERED_IMAGE_EDIT_1_1_DIR": "FireRedTeam/FireRed-Image-Edit-1.1",
  "HELIOS_BASE_DIR": "BestWishYsh/Helios-Base",
  "HELIOS_DISTILLED_DIR": "BestWishYsh/Helios-Distilled",
  "COSMOS3_OMNI_DIR": "nvidia/Cosmos3-Nano",
  "BOOGU_IMAGE_EDIT_DIR": "BOOGU-IMAGE/Boogu-Image-0.1-Edit",
  "ERNIE_IMAGE_DIR": "baidu/ERNIE-Image",
  "ERNIE_IMAGE_TURBO_DIR": "baidu/ERNIE-Image-Turbo",
  "KREA2_DIR": "krea/Krea-2-Turbo",
  "FIBO_DIR": "briaai/FIBO",
  "JOY_EDIT_IMAGE_DIR": "jdopensource/JoyAI-Image-Edit-Diffusers",
  "ANY_FLOW_DIR": "nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers",
  "ANY_FLOW_FAR_DIR": "nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers",
  "MINIMAX_H3_DIR": "MiniMaxAI/MiniMax-H3",
  "MINIMAX_H3_IMAGE_DIR": "MiniMaxAI/MiniMax-H3-Image",
  # Kept under the pre-rename env var name; the default repo is the canonical P-Image-OSS one.
  "PH3_IMAGE_DIR": "PrunaAI/P-Image-OSS",
  "FASTH3_DIR": "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree",
  "FASTH3_V2_DIR": "FastVideo/FastVideo-FastH3-8-Step-V2",
  "PRX_PIXEL_DIR": "Photoroom/prxpixel-t2i",
  "ANIMA_DIR": "circlestone-labs/Anima-Base-v1.0-Diffusers",
  "FIBO_2_DIR": "briaai/Fibo-2.0-dev",
  "FIBO_2_TURBO_DIR": "briaai/Fibo-2.0-edit-turbo",
  "ECHO_DIR": "jdopensource/JoyAI-Echo",
  "GEMMA_3_12B_DIR": "google/gemma-3-12b-it",
  "MOTIF_VIDEO_DIR": "Motif-Technologies/Motif-Video-2B",
  "IDEOGRAM4_DIR": "ideogram-ai/ideogram-4-fp8",
  "IDEOGRAM_4_6_DIR": "ideogram-ai/Ideogram-4.6-dev",
  "MOSS_IMAGE_SFT_DIR": "OpenMOSS-Team/MOSS-Image-SFT",
  "MOSS_IMAGE_BASE_DIR": "OpenMOSS-Team/MOSS-Image-Base",
  "HIDREAM_O1_IMAGE_DIR": "HiDream-ai/HiDream-O1-Image",
  "MING_IMAGE_DESIGN_DIR": "inclusionAI/Ming-Image-0.1-Design",
  "MING_IMAGE_DESIGN_LAYER_DIR": "inclusionAI/Ming-Image-0.1-Design-Layer",
  "NUCLEUS_IMAGE_DIR": "NucleusAI/Nucleus-Image",
  "KANDINSKY_6_TI2VA_DIR": "kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers",
  "KANDINSKY_S2V_LITE_DIR": "kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers",
  "KANDINSKY_S2V_PRO_DIR": "kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers",
  "KANDINSKY_S2V_LITE_DISTILL_DIR": "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers",
  "KANDINSKY_S2V_PRO_DISTILL_DIR": "kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers",
  "SANA_VIDEO_DIR": "Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
  "SANA_VIDEO2_DIR": "Efficient-Large-Model/SANA-Video_2.0_5B_720p",
  "SANA_WM_DIR": "Efficient-Large-Model/SANA-WM_bidirectional-diffusers",
  "SANA_WM_REFINER_DIR": "Efficient-Large-Model/SANA-WM_bidirectional-diffusers-refiner",
  "WAN_ANIMATE_2_DIR": "Wan-AI/Wan2.2-Animate-2-14B-Diffusers",
  "WAN_ANIMATE_2_DISTILLED_DIR": "Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers",
  "LINGBOT_VIDEO_DIR": "robbyant/lingbot-video-dense-1.3b",
  "CAUSVID_DIR": "tianweiy/CausVid",
  "LONGLIVE2_DIR": "Efficient-Large-Model/LongLive-2.0-5B",
  "LONGCAT_VIDEO_AVATAR_DIR": "meituan-longcat/LongCat-Video-Avatar-1.5",
  "LONGCAT_VIDEO_DIR": "meituan-longcat/LongCat-Video",
  "MAGI2_DIR": "sand-ai/MAGI-2-preview",
  "MOVA_DIR": "OpenMOSS-Team/MOVA-360p",
  "PIKA_H3_FLEX_DIR": "Pika-Labs/Pika-H3-Flex",
}
_path_env_mapping = {v: k for k, v in _env_path_mapping.items()}
CACHE_DIT_DIR = os.environ.get("CACHE_DIT_DIR", None)
CACHE_DIT_FORCE_USE_LOCAL_DATA = os.environ.get("CACHE_DIT_FORCE_USE_LOCAL_DATA",
                                                "0").lower() == "1"
FLUX2_SKIP_INPUT_IMAGE2 = os.environ.get("FLUX2_SKIP_INPUT_IMAGE2", "0").lower() == "1"


def _repo_root() -> str:
  """Return the checkout root for in-tree assets.

  :returns: Absolute repository root.
  """
  return str(Path(__file__).resolve().parents[4])


def _path(
  default: str,
  args: Optional[argparse.Namespace] = None,
  ENV: Optional[str] = None,
  lora: bool = False,
  controlnet: bool = False,
  transformer: bool = False,
) -> str:
  active = ModelRegistry.active_model()
  if args is None and active is not None:
    active_args, active_name = active
    if default == ModelRegistry.get_default(active_name) or \
        default == ModelRegistry.get_base_default(active_name):
      args = active_args
  if args is not None:
    model_path_arg = getattr(args, "model_path", None)
    if lora:
      model_path_arg = getattr(args, "lora_path", None)
    if controlnet:
      model_path_arg = getattr(args, "controlnet_path", None)
    if transformer:
      model_path_arg = getattr(args, "transformer_path", None)
    if model_path_arg is not None:
      return model_path_arg
  if ENV is None:
    ENV = _path_env_mapping.get(default, None)
    if ENV is None:
      return default
  return os.environ.get(ENV, default)


def _force_use_local_data() -> bool:
  return CACHE_DIT_FORCE_USE_LOCAL_DATA and CACHE_DIT_DIR is not None and os.path.exists(
    CACHE_DIT_DIR)
