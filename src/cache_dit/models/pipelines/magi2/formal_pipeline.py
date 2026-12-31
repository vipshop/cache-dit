# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from vLLM-Omni: https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/magi2/pipeline.py
"""Minimal public pipeline for the released 482B MAGI-2 NVFP4 TP8 checkpoint.

This is deliberately separate from :class:`Magi2PreviewPipeline`. The complete
formal release runs only as an already converted, packed TP8/SP1 shell. Prompt
and reference conditioning is produced on output rank zero and broadcast with
explicit tensor shape/dtype headers; every rank executes all sixteen Euler steps.
Only the output rank owns codecs and returns decoded media.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers import DiffusionPipeline

from .formal_data import Magi2References, Magi2Sequence
from .formal_sampler import (
  MAGI2_FORMAL_GENERATION_CONFIG,
  denoise,
  resolve_base_fps,
  resolve_base_size,
  sample_noise,
)
from .formal_transformer import Magi2FormalTransformer, assert_formal_fp32_whitelist

__all__ = ["Magi2FormalPipeline"]

_REQUIRED_AUXILIARY = (
  "transformer/audio_latent_stats.safetensors",
  "text_encoder/config.json",
  "vae/Wan2.2_VAE.pth",
  "ear_vae/pretrained_weight/ear_vae_44k.pyt",
  "turbo_vae/config.json",
  "turbo_vae/model.safetensors",
)
_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
_DTYPE_IDS = {dtype: index for index, dtype in enumerate(_DTYPES)}
_DECODE_CHUNK = 16


def _video_to_host(video: torch.Tensor, *, tail: int) -> np.ndarray:
  """Convert decoded RGB to uint8 in bounded chunks and copy the formal tail frame."""
  if video.ndim != 4 or video.shape[0] != 3 or not video.shape[1]:
    raise RuntimeError(f"the MAGI-2 video decoder returned unexpected shape {tuple(video.shape)}")
  _, frames, height, width = video.shape
  host = torch.empty((frames + tail, height, width, 3), dtype=torch.uint8, device="cpu")
  for start in range(0, frames, _DECODE_CHUNK):
    chunk = video[:, start:start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
    rgb = chunk.permute(1, 2, 3, 0).to(torch.uint8).contiguous()
    host[start:start + rgb.shape[0]].copy_(rgb)
  if tail:
    host[frames:].copy_(host[frames - 1])
  return host.numpy()


def _distributed_rank() -> tuple[int, int]:
  if dist.is_available() and dist.is_initialized():
    return dist.get_rank(), dist.get_world_size()
  return 0, 1


def _validate_packed_transformer(transformer: Magi2FormalTransformer) -> None:
  """Reject Preview, full-BF16 and incorrectly sharded formal shells."""
  if not isinstance(transformer, Magi2FormalTransformer):
    raise TypeError("Magi2FormalPipeline requires an already loaded Magi2FormalTransformer")
  config = transformer.config
  if config.num_layers != 40 or config.hidden_size != 6144 or not transformer.packed_experts:
    raise ValueError("the complete formal MAGI-2 release requires its 40-layer packed NVFP4 shell")
  rank, world_size = _distributed_rank()
  if world_size != 8:
    raise ValueError(
      f"the complete formal MAGI-2 release requires TP8/SP1, got world_size={world_size}")
  if rank < 0 or rank >= world_size or not transformer.block._is_tp_sharded:
    raise ValueError("the formal transformer must be direct-loaded with its baked TP8 topology")
  if any(not layer.mlp.moe_mlp.packed for layer in transformer.layers[2:38]):
    raise ValueError("every formal MoE layer must contain direct-loaded packed experts")
  assert_formal_fp32_whitelist(transformer)


class Magi2FormalPipeline(DiffusionPipeline):
  """Formal MAGI-2 text/image/reference-to-video-and-audio pipeline.

  Auxiliary component roots are ``text_encoder/``, ``vae/``, ``ear_vae/`` and
  ``turbo_vae/`` beneath the assembled checkpoint. The transformer and its audio
  statistics live under ``transformer/``. Precomputed ``text_features`` may
  replace Qwen; precomputed latent noise supports latent-only validation.
  """

  layerwise_offload_skip_components = ("text_encoder", "image_vae", "video_decoder", "audio_vae")
  audio_sample_rate = 44_100

  def __init__(
    self,
    transformer: Magi2FormalTransformer,
    text_encoder: nn.Module | None = None,
    video_decoder: nn.Module | None = None,
    image_vae: nn.Module | None = None,
    audio_vae: nn.Module | None = None,
  ) -> None:
    super().__init__()
    self.register_modules(
      transformer=transformer,
      text_encoder=text_encoder,
      video_decoder=video_decoder,
      image_vae=image_vae,
      audio_vae=audio_vae,
    )
    self._rank, self._world_size = _distributed_rank()
    self._device = self._transformer_device()
    self.checkpoint_root = None
    self.fps = None

  def _transformer_device(self) -> torch.device:
    for tensor in self.transformer.parameters():
      if not tensor.is_meta:
        return tensor.device
    for tensor in self.transformer.buffers():
      if not tensor.is_meta:
        return tensor.device
    return torch.device("cpu")

  @classmethod
  def from_pretrained(
    cls,
    pretrained_model_name_or_path,
    *,
    transformer=None,
    text_encoder=None,
    video_decoder=None,
    image_vae=None,
    audio_vae=None,
    torch_dtype=None,
    dtype=None,
    quantization_config=None,
    device_map=None,
    trust_remote_code=False,
    load_auxiliary: bool = True,
    local_files_only: bool = True,
    **kwargs,
  ) -> "Magi2FormalPipeline":
    """Build around a direct-loaded formal transformer; never densify or load Preview."""
    del trust_remote_code, local_files_only
    if kwargs:
      raise TypeError(f"unexpected MAGI-2 pipeline argument(s): {', '.join(sorted(kwargs))}")
    if transformer is None:
      raise ValueError("pass the transformer returned by load_quantized_pipeline_components")
    if quantization_config is not None:
      raise ValueError(
        "formal MAGI-2 is loaded from its baked NVFP4 manifest, not online quantization")
    if device_map is not None:
      raise ValueError("formal MAGI-2 supports only its baked TP8/SP1 topology, not device_map")
    resolved_dtype = torch_dtype if torch_dtype is not None else (dtype or torch.bfloat16)
    if isinstance(resolved_dtype, str):
      resolved_dtype = getattr(torch, resolved_dtype)
    if resolved_dtype != torch.bfloat16:
      raise ValueError(
        "formal MAGI-2 packed inference requires BF16 activations and FP32 whitelists")
    _validate_packed_transformer(transformer)
    transformer.eval().requires_grad_(False)

    root = Path(pretrained_model_name_or_path).expanduser()
    if not root.is_dir():
      raise ValueError(f"MAGI-2 needs an assembled local checkpoint directory: {root}")
    rank, _ = _distributed_rank()
    if load_auxiliary and rank == 0:
      missing = [name for name in _REQUIRED_AUXILIARY if not (root / name).is_file()]
      if missing:
        raise ValueError(
          f"incomplete formal MAGI-2 checkpoint at {root}: missing {', '.join(missing)}")
      if text_encoder is None:
        from .formal_text import Magi2TextEncoder

        text_encoder = Magi2TextEncoder(str(root / "text_encoder"), dtype=torch.bfloat16)
      if image_vae is None:
        from .wan_vae import WAN22_LATENT_STD, load_wan22_vae

        image_vae = load_wan22_vae(root / "vae" / "Wan2.2_VAE.pth", dtype=torch.float32)
        # The released reference takes an FP32 reciprocal, not a float64-rounded one.
        image_vae._magi2_formal_inv_std = 1.0 / torch.tensor(WAN22_LATENT_STD, dtype=torch.float32)
      if audio_vae is None:
        from .ear_vae import Magi2EarVAE

        audio_vae = Magi2EarVAE(root / "ear_vae",
                                root / "transformer" / "audio_latent_stats.safetensors")
      if video_decoder is None:
        from .turbo_vae import Magi2TurboVAEDecoder

        video_decoder = Magi2TurboVAEDecoder(
          root / "turbo_vae" / "config.json",
          root / "turbo_vae" / "model.safetensors",
          dtype=torch.bfloat16,
        )
    if rank != 0 and any(value is not None
                         for value in (text_encoder, video_decoder, image_vae, audio_vae)):
      raise ValueError("only MAGI-2 output rank 0 may own the text encoder or codecs")
    pipe = cls(
      transformer=transformer,
      text_encoder=text_encoder,
      video_decoder=video_decoder,
      image_vae=image_vae,
      audio_vae=audio_vae,
    )
    pipe.checkpoint_root = str(root)
    return pipe

  def to(self, *args, **kwargs):
    """Move the resident transformer only; text and codecs remain explicitly staged."""
    if kwargs.get("dtype") is not None or any(isinstance(value, torch.dtype) for value in args):
      raise ValueError("formal MAGI-2 forbids a uniform pipeline dtype cast")
    device = kwargs.get("device")
    if device is None:
      device = next((value for value in args if isinstance(value, (str, torch.device))), None)
    if device is not None:
      self._device = torch.device(device)
      self.transformer.to(device=self._device)
    return self

  @contextmanager
  def _staged(self, module: nn.Module | None, name: str):
    if module is None:
      raise ValueError(f"formal MAGI-2 requires the {name} component for this request")
    try:
      yield module.to(device=self._device)
    finally:
      module.to(device="cpu")

  def _broadcast_tensor(self, value: torch.Tensor | None) -> torch.Tensor:
    """Broadcast one condition with an explicit rank-invariant shape/dtype header."""
    if self._world_size == 1:
      if value is None:
        raise RuntimeError("the MAGI-2 output rank did not produce a condition tensor")
      return value
    if self._rank == 0:
      if value is None or value.dtype not in _DTYPE_IDS:
        header = [-1, -1]
      else:
        header = [value.ndim, _DTYPE_IDS[value.dtype], *value.shape]
    else:
      header = []
    header_size = torch.tensor([len(header)], dtype=torch.int64, device=self._device)
    dist.broadcast(header_size, src=0)
    if self._rank != 0:
      header = [0] * int(header_size.item())
    header_tensor = torch.tensor(header, dtype=torch.int64, device=self._device)
    dist.broadcast(header_tensor, src=0)
    ndim, dtype_id = int(header_tensor[0]), int(header_tensor[1])
    shape = tuple(int(item) for item in header_tensor[2:].tolist())
    if ndim < 0 or not 0 <= dtype_id < len(_DTYPES):
      raise ValueError("MAGI-2 conditions must be real FP32/BF16/FP16/FP64 tensors")
    if ndim != len(shape) or math.prod(shape) > 2 ** 31:
      raise RuntimeError("invalid MAGI-2 condition broadcast header")
    if self._rank == 0:
      shared = value.to(device=self._device).contiguous()
    else:
      shared = torch.empty(shape, dtype=_DTYPES[dtype_id], device=self._device)
    if shared.ndim != ndim or shared.dtype != _DTYPES[dtype_id]:
      raise RuntimeError("MAGI-2 condition shape/dtype header does not match its payload")
    dist.broadcast(shared, src=0)
    return shared

  def _shared_conditions(self, prompt, image, images, videos, audios, reference_groups,
                         text_features, width, height) -> dict[str, Any]:
    payload = None
    failure = None
    if self._rank == 0:
      try:
        payload = self._encode_conditions(prompt, image, images, videos, audios, reference_groups,
                                          text_features, width, height)
      except Exception as exc:  # propagate before peers enter tensor broadcasts
        failure = exc
    if self._world_size > 1:
      holder = [None if failure is None else str(failure)]
      dist.broadcast_object_list(holder, src=0)
      if holder[0] is not None:
        if failure is not None:
          raise failure
        raise RuntimeError(f"MAGI-2 condition encoding failed on rank 0: {holder[0]}")
      metadata = [payload["audio_parents"] if self._rank == 0 else None]
      dist.broadcast_object_list(metadata, src=0)
      parents = metadata[0]
    elif failure is not None:
      raise failure
    else:
      parents = payload["audio_parents"]
    result = {
      "audio_parents": parents,
      "first_frame": None,
      "ref_audios": [],
      "ref_images": [],
      "ref_videos": []
    }
    result["text"] = self._broadcast_tensor(None if payload is None else payload["text"])
    for key in ("first_frame", "ref_audios", "ref_images", "ref_videos"):
      if key == "first_frame":
        present = payload is not None and payload[key] is not None
        if self._world_size > 1:
          holder = [present]
          dist.broadcast_object_list(holder, src=0)
          present = holder[0]
        if present:
          result[key] = self._broadcast_tensor(None if payload is None else payload[key])
      else:
        count = len(payload[key]) if payload is not None else 0
        if self._world_size > 1:
          holder = [count]
          dist.broadcast_object_list(holder, src=0)
          count = holder[0]
        result[key] = [
          self._broadcast_tensor(None if payload is None else payload[key][index])
          for index in range(count)
        ]
    return result

  def _encode_conditions(self, prompt, image, images, videos, audios, reference_groups,
                         text_features, width, height) -> dict[str, Any]:
    from .formal_references import (
      build_reference_groups,
      load_reference_audio,
      prepare_first_frame,
      prepare_reference_image,
      prepare_reference_video,
      split_groups,
    )

    images = list(images or [])
    first_frame = None
    if image is not None:
      images.append(image)
      first_frame = len(images) - 1
    groups = build_reference_groups(images,
                                    list(videos or []),
                                    list(audios or []),
                                    reference_groups,
                                    first_frame=first_frame)
    ref_images, ref_videos, ref_audios, parents, own_track = split_groups(groups)
    if text_features is None:
      if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("MAGI-2 needs a nonempty prompt or precomputed text_features")
      with self._staged(self.text_encoder, "text_encoder") as encoder:
        text = encoder.encode(prompt, groups).cpu()
    else:
      text = torch.as_tensor(text_features).detach().cpu()
    if (text.ndim != 2 or text.shape[1] != 5120 or text.shape[0] < 1 or text.shape[0] > 16384
        or text.dtype not in _DTYPE_IDS):
      raise ValueError("MAGI-2 text_features must be floating-point [1..16384, 5120]")
    conditions = {
      "text": text,
      "audio_parents": parents,
      "first_frame": None,
      "ref_audios": [],
      "ref_images": [],
      "ref_videos": [],
    }

    def visual_pixels(frames: np.ndarray, *, first: bool = False) -> torch.Tensor:
      pixels = torch.as_tensor(frames)
      if first:
        pixels = pixels.float().div(255).permute(2, 0, 1)[None, :, None]
        return (2 * pixels - 1).to(self._device, torch.bfloat16).float()
      return pixels.to(self._device).permute(3, 0, 1, 2).unsqueeze(0).float().div(127.5).sub(1)

    if first_frame is not None or ref_images or ref_videos:
      with self._staged(self.image_vae, "image_vae") as vae:
        from .wan_vae import WAN22_LATENT_MEAN, WAN22_LATENT_STD

        mean = torch.tensor(WAN22_LATENT_MEAN, dtype=torch.float32,
                            device=self._device).view(1, 48, 1, 1, 1)
        inv_std = getattr(vae, "_magi2_formal_inv_std", None)
        if inv_std is None:
          inv_std = 1.0 / torch.tensor(WAN22_LATENT_STD, dtype=torch.float32)
        inv_std = inv_std.to(self._device).view(1, 48, 1, 1, 1)

        def encode(frames: np.ndarray, *, first: bool = False) -> torch.Tensor:
          if hasattr(vae, "encode_video"):
            return vae.encode_video(visual_pixels(frames, first=first),
                                    use_sample=False)[0].float().cpu()
          raw = vae.encode(visual_pixels(frames, first=first)).latent_dist.mean.float()
          return ((raw - mean) * inv_std)[0].cpu()

        if first_frame is not None:
          conditions["first_frame"] = encode(prepare_first_frame(images[first_frame], width,
                                                                 height),
                                             first=True)
        conditions["ref_images"] = [encode(prepare_reference_image(value)) for value in ref_images]
        conditions["ref_videos"] = [encode(prepare_reference_video(value)) for value in ref_videos]
    if ref_audios:
      with self._staged(self.audio_vae, "audio_vae") as vae:
        conditions["ref_audios"] = [
          vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).float().cpu()
          for path, own in zip(ref_audios, own_track)
        ]
    return conditions

  @contextmanager
  def _collective_stage(self, name: str):
    """Separate collective denoising from output-rank codecs and propagate failures."""
    error = None
    try:
      yield
    except Exception as exc:
      error = exc
    if self._world_size > 1:
      errors = [None] * self._world_size
      dist.all_gather_object(errors, None if error is None else str(error))
      if any(errors):
        if error is not None:
          raise error
        raise RuntimeError(f"MAGI-2 {name} failed on another rank: {errors}")
    elif error is not None:
      raise error

  @torch.inference_mode()
  def __call__(
    self,
    prompt: str | None = None,
    *,
    image=None,
    images=None,
    videos=None,
    audios=None,
    reference_groups=None,
    text_features: torch.Tensor | None = None,
    resolution=None,
    aspect_ratio=None,
    width=None,
    height=None,
    seconds: float | None = None,
    duration: float | None = None,
    fps=None,
    num_inference_steps: int = 16,
    seed: int | None = None,
    generator: torch.Generator | None = None,
    video_latent: torch.Tensor | None = None,
    audio_latent: torch.Tensor | None = None,
    decode: bool = True,
    negative_prompt=None,
    guidance_scale=None,
    cache_config=None,
    compile_config=None,
    offload_config=None,
    timesteps=None,
    sigmas=None,
    **kwargs,
  ):
    """Generate one formal clip, or return its final video/audio latents.

    Non-output ranks return ``None``. ``decode=False`` performs no codec work and
    returns ``video_latent`` / ``audio_latent`` on every rank for acceptance.
    """
    if kwargs:
      raise TypeError(f"unsupported MAGI-2 request argument(s): {', '.join(sorted(kwargs))}")
    if any(value is not None for value in (negative_prompt, guidance_scale, cache_config,
                                           compile_config, offload_config, timesteps, sigmas)):
      raise NotImplementedError(
        "formal MAGI-2 supports only fixed sixteen-step, no-CFG eager inference")
    if num_inference_steps != 16:
      raise ValueError("formal MAGI-2 requires exactly 16 inference steps")
    fps = resolve_base_fps(fps)
    self.fps = fps
    _, width, height = resolve_base_size(resolution=resolution,
                                         aspect_ratio=aspect_ratio,
                                         width=width,
                                         height=height)
    if seconds is not None and duration is not None and float(seconds) != float(duration):
      raise ValueError("MAGI-2 seconds and duration must agree")
    seconds = seconds if seconds is not None else duration
    cfg = replace(MAGI2_FORMAL_GENERATION_CONFIG, fps=fps)
    video_len, audio_len = cfg.latent_lengths(cfg.default_seconds if seconds is None else seconds)
    if seconds is not None and (not math.isfinite(float(seconds)) or not 0 < float(seconds) <= 30):
      raise ValueError("formal MAGI-2 duration must be in (0, 30] seconds")
    if generator is not None:
      if seed is not None and seed != generator.initial_seed():
        raise ValueError("MAGI-2 seed and generator.initial_seed() must agree")
      seed = generator.initial_seed()
    seed = cfg.default_seed if seed is None else int(seed)
    if (video_latent is None) != (audio_latent is None):
      raise ValueError("precomputed video_latent and audio_latent must be supplied together")
    if video_latent is not None:
      if video_latent.ndim != 4 or video_latent.shape[
          0] != 48 or audio_latent.ndim != 2 or audio_latent.shape[1] != 64:
        raise ValueError("precomputed latents must be video [48,T,H,W] and audio [A,64]")
      video_len, latent_h, latent_w = video_latent.shape[1:]
      audio_len = audio_latent.shape[0]
      grid = (video_len, latent_h, latent_w)
    else:
      grid = (video_len, height // cfg.video_vae_stride[1], width // cfg.video_vae_stride[2])
    conditions = self._shared_conditions(prompt, image, images, videos, audios, reference_groups,
                                         text_features, width, height)
    references = Magi2References(
      audios=[value.to(self._device) for value in conditions["ref_audios"]],
      images=[value.to(self._device) for value in conditions["ref_images"]],
      videos=[value.to(self._device) for value in conditions["ref_videos"]],
      audio_parents=list(conditions["audio_parents"]),
    )
    sequence = Magi2Sequence(cfg,
                             grid=grid,
                             audio_len=audio_len,
                             text=conditions["text"].to(self._device),
                             refs=references,
                             device=self._device,
                             world_size=1)
    if video_latent is None:
      video = sample_noise((1, 48, *grid), seed=seed, stream="base_video")[0].to(self._device)
      audio = sample_noise((1, audio_len, 64), seed=seed, stream="base_audio")[0].to(self._device)
    else:
      video = video_latent.to(self._device, torch.float32)
      audio = audio_latent.to(self._device, torch.float32)
    first_frame = conditions["first_frame"]
    first_frame = None if first_frame is None else first_frame.to(self._device)
    video, audio = denoise(
      lambda *args: sequence.forward(self.transformer, *args),
      video=video,
      audio=audio,
      first_frame=first_frame,
      steps=16,
      video_shift=cfg.shift,
      audio_shift=cfg.audio_shift,
    )
    if not decode:
      return {"video_latent": video, "audio_latent": audio, "fps": fps, "sampling_rate": 44_100}
    with self._collective_stage("video decode"):
      frames = None
      if self._rank == 0:
        with self._staged(self.video_decoder, "video_decoder") as decoder:
          decoded = decoder.decode(video[None].to(self._device, torch.bfloat16),
                                   output_offload=True)
        frames = _video_to_host(decoded[0], tail=cfg.tail_frames)
    with self._collective_stage("audio decode"):
      waveform = None
      if self._rank == 0:
        with self._staged(self.audio_vae, "audio_vae") as decoder:
          waveform = decoder.decode(audio.to(self._device)).float().cpu()
    if self._rank != 0:
      return None
    return {
      "frames": frames,
      "audio": waveform[None],
      "fps": fps,
      "sampling_rate": 44_100,
      "video_latent": video,
      "audio_latent": audio,
    }
