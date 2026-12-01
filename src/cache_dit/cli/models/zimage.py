import argparse
import os
from typing import List, Optional

import torch
from diffusers.utils import load_image

from ...caching import steps_mask
from ...logger import init_logger
from ..registers import ModelAdapter, ModelConfig, ModelInput, ModelRegistry, TaskType
from ._paths import CACHE_DIT_DIR, _force_use_local_data, _path

logger = init_logger(__name__)


def _zimage_turbo_steps_mask(args: argparse.Namespace, ) -> Optional[List[int]]:
  if not args.cache:
    return None
  return (steps_mask(
    # slow, medium, fast, ultra.
    mask_policy=args.mask_policy,
    total_steps=9 if args.num_inference_steps is None else args.num_inference_steps,
  ) if args.mask_policy is not None else (steps_mask(
    compute_bins=[5, 1, 1],  # = 7 (compute steps)
    cache_bins=[1, 1],  # = 2 (dynamic cache steps)
  ) if args.steps_mask else None))


@ModelRegistry.register("zimage", default="Tongyi-MAI/Z-Image", task=TaskType.T2I)
@ModelRegistry.register("zimage_turbo", default="Tongyi-MAI/Z-Image-Turbo", task=TaskType.T2I)
@ModelRegistry.register("zimage_turbo_nunchaku",
                        default="nunchaku-tech/nunchaku-z-image-turbo",
                        task=TaskType.T2I,
                        path_slot="transformer_path")
def zimage_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import ZImagePipeline

  if args.cache:
    # Only warmup 4 steps (total 9 steps) for distilled models
    args.max_warmup_steps = min(4, args.max_warmup_steps)

  if "nunchaku" in args.model.lower():
    from nunchaku import NunchakuZImageTransformer2DModel

    nunchaku_zimage_dir = _path(
      "nunchaku-tech/nunchaku-z-image-turbo",
      args=args,
      transformer=True,
    )
    transformer = NunchakuZImageTransformer2DModel.from_pretrained(
      f"{nunchaku_zimage_dir}/svdq-int4_r128-z-image-turbo.safetensors")
  else:
    transformer = None

  if "turbo" in args.model.lower():
    model_name_or_path = _path("Tongyi-MAI/Z-Image-Turbo", args=args)
    prompt = ("Young Chinese woman in red Hanfu, intricate embroidery. Impeccable makeup, "
              "red floral forehead pattern. Elaborate high bun, golden phoenix headdress, "
              "red flowers, beads. Holds round folding fan with lady, trees, bird. Neon "
              "lightning-bolt lamp (⚡️), bright yellow glow, above extended left palm. "
              "Soft-lit outdoor night background, silhouetted tiered pagoda (西安大雁塔), "
              "blurred colorful distant lights.")
    negative_prompt = None
    height = 1024
    width = 1024
    guidance_scale = 0.0  # Guidance should be 0 for the Turbo models
    num_inference_steps = 9
    steps_computation_mask = _zimage_turbo_steps_mask(args)
  else:
    model_name_or_path = _path("Tongyi-MAI/Z-Image", args=args)
    prompt = ("两名年轻亚裔女性紧密站在一起，背景为朴素的灰色纹理墙面，可能是室内地毯地面。"
              "左侧女性留着长卷发，身穿藏青色毛衣，左袖有奶油色褶皱装饰，内搭白色立领衬衫，"
              "下身白色裤子；佩戴小巧金色耳钉，双臂交叉于背后。右侧女性留直肩长发，身穿奶油色卫衣，"
              "胸前印有“Tun the tables”字样，下方为“New ideas”，搭配白色裤子；佩戴银色小环耳环，"
              "双臂交叉于胸前。两人均面带微笑直视镜头。照片，自然光照明，柔和阴影，以藏青、"
              "奶油白为主的中性色调，休闲时尚摄影，中等景深，面部和上半身对焦清晰，姿态放松，"
              "表情友好，室内环境，地毯地面，纯色背景。")
    negative_prompt = ""
    height = 1280
    width = 720
    num_inference_steps = 50
    guidance_scale = 4.0
    steps_computation_mask = None

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=model_name_or_path,
      pipeline_class=ZImagePipeline,
      transformer=transformer,  # maybe use Nunchaku zimage transformer
      bnb_4bit_components=["text_encoder"],
      extra_optimize_kwargs={
        "steps_computation_mask": steps_computation_mask,
      },
    ),
    input_data=ModelInput(
      prompt=prompt,
      negative_prompt=negative_prompt,
      height=height,
      width=width,
      guidance_scale=guidance_scale,  # Guidance should be 0 for the Turbo models
      num_inference_steps=num_inference_steps,
      extra_input_kwargs={
        "cfg_normalization": False,
      },
    ),
  )


@ModelRegistry.register("zimage_turbo_controlnet_2.1",
                        default="alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1",
                        task=TaskType.T2I,
                        path_slot="controlnet_path",
                        base_default="Tongyi-MAI/Z-Image-Turbo")
@ModelRegistry.register("zimage_turbo_controlnet_2.0",
                        default="alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.0",
                        task=TaskType.T2I,
                        path_slot="controlnet_path",
                        base_default="Tongyi-MAI/Z-Image-Turbo")
def zimage_controlnet_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
  from diffusers import ZImageControlNetPipeline, ZImageControlNetModel

  if args.cache:
    # Only warmup 4 steps (total 9 steps) for distilled models
    args.max_warmup_steps = min(4, args.max_warmup_steps)

  if "2.0" in args.model.lower():
    controlnet_dir = _path(
      "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.0",
      args=args,
      controlnet=True,
    )
    controlnet_path = os.path.join(controlnet_dir,
                                   "Z-Image-Turbo-Fun-Controlnet-Union-2.0.safetensors")
    controlnet = ZImageControlNetModel.from_single_file(
      controlnet_path,
      torch_dtype=torch.bfloat16,
      config="hlky/Z-Image-Turbo-Fun-Controlnet-Union-2.0",
    )
  else:
    controlnet_dir = _path(
      "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1",
      args=args,
      controlnet=True,
    )
    controlnet_path = os.path.join(controlnet_dir,
                                   "Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors")
    controlnet = ZImageControlNetModel.from_single_file(
      controlnet_path,
      torch_dtype=torch.bfloat16,
    )

  if _force_use_local_data():
    control_image = load_image(os.path.join(CACHE_DIT_DIR, "examples/data/pose.jpg"))
  else:
    control_image = load_image(
      "https://github.com/vipshop/cache-dit/raw/main/examples/data/pose.jpg")
  steps_computation_mask = _zimage_turbo_steps_mask(args)

  return ModelAdapter(
    args=args,
    init_config=ModelConfig(
      task_type=TaskType.T2I,  # Text to Image
      model_name_or_path=_path("Tongyi-MAI/Z-Image-Turbo"),
      pipeline_class=ZImageControlNetPipeline,
      controlnet=controlnet,
      bnb_4bit_components=["text_encoder"],
      extra_optimize_kwargs={
        "steps_computation_mask": steps_computation_mask,
      },
    ),
    input_data=ModelInput(
      prompt=("一位年轻女子站在阳光明媚的海岸线上，白裙在轻拂的海风中微微飘动。她拥有一头鲜艳的紫色长发，在风中轻盈舞动，"
              "发间系着一个精致的黑色蝴蝶结，与身后柔和的蔚蓝天空形成鲜明对比。她面容清秀，眉目精致，透着一股甜美的青春气息；"
              "神情柔和，略带羞涩，目光静静地凝望着远方的地平线，双手自然交叠于身前，仿佛沉浸在思绪之中。在她身后，"
              "是辽阔无垠、波光粼粼的大海，阳光洒在海面上，映出温暖的金色光晕。"),
      control_image=control_image,
      controlnet_conditioning_scale=0.75,
      height=1728,
      width=992,
      num_inference_steps=9,
      guidance_scale=0.0,
    ),
  )
