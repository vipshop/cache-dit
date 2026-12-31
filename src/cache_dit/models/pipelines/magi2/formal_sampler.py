# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""Released MAGI-2 clip geometry, noise and sixteen-step shifted Euler sampler.

The formal model is distilled and uses no classifier-free guidance. Video and audio share the step
count but have different shifted time tables. An I2V first frame is clean at time zero and is
restored before and after every velocity call.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass(frozen=True)
class Magi2FormalGenerationConfig:
  """Generation constants of the released ``sand-ai/MAGI-2`` model."""

  fps: float = 25.0
  default_seconds: float = 10.0
  num_inference_steps: int = 16
  shift: float = 7.0
  audio_shift: float = 3.0
  video_vae_stride: tuple[int, int, int] = (4, 16, 16)
  video_latent_channels: int = 48
  audio_latent_channels: int = 64
  text_in_channels: int = 5120
  audio_sample_rate: int = 44_100
  audio_hop_length: int = 1024
  time_channel_dim: int = 64
  audio_latent_fps: float = 43.066
  time_pos_fps: float = 5.0
  default_seed: int = 42

  def __post_init__(self) -> None:
    if self.fps not in (25.0, 12.5):
      raise ValueError(f"MAGI-2 fps must be 25 or 12.5, got {self.fps!r}")
    if self.num_inference_steps != 16:
      raise ValueError("the formal MAGI-2 release requires exactly 16 inference steps")

  @property
  def tail_frames(self) -> int:
    return 1 if self.fps == 25.0 else 0

  def decoded_frames(self, video_latents: int) -> int:
    return 1 + self.video_vae_stride[0] * (video_latents - 1)

  def output_frames(self, video_latents: int) -> int:
    return self.decoded_frames(video_latents) + self.tail_frames

  def latent_lengths(self, seconds: float) -> tuple[int, int]:
    """Return the smallest causal video grid and enough audio for the returned clip."""
    if not math.isfinite(seconds) or seconds <= 0:
      raise ValueError("the MAGI-2 duration must be positive and finite")
    frames = seconds * self.fps
    if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6):
      frames = round(frames)
    video = max(1, math.ceil((frames - 1 - self.tail_frames) / self.video_vae_stride[0]) + 1)
    clip = self.output_frames(video) / self.fps
    return video, max(1, math.ceil(clip * self.audio_sample_rate / self.audio_hop_length))


MAGI2_FORMAL_GENERATION_CONFIG = Magi2FormalGenerationConfig()
MAGI2_FORMAL_SIZES = {
  "16:9": (1280, 720),
  "9:16": (720, 1280),
  "4:3": (1120, 832),
  "3:4": (832, 1120),
  "1:1": (960, 960),
  "21:9": (1472, 640),
}
MAGI2_FORMAL_SIZES_BY_RESOLUTION = {
  "540p": {
    "16:9": (896, 512),
    "9:16": (512, 896),
    "4:3": (832, 624),
    "3:4": (624, 832),
    "1:1": (720, 720),
    "21:9": (1120, 480),
  },
  "720p": MAGI2_FORMAL_SIZES,
}
MAGI2_FORMAL_ASPECT_BY_SIZE = {
  size: name
  for sizes in MAGI2_FORMAL_SIZES_BY_RESOLUTION.values()
  for name, size in sizes.items()
}
MAGI2_FORMAL_RESOLUTION_BY_SIZE = {
  size: resolution
  for resolution, sizes in MAGI2_FORMAL_SIZES_BY_RESOLUTION.items()
  for size in sizes.values()
}
MAGI2_FORMAL_FRAME_RATES = (25.0, 12.5)


def resolve_base_fps(fps: object = None) -> float:
  if fps is None:
    return MAGI2_FORMAL_GENERATION_CONFIG.fps
  error = f"MAGI-2 fps must be 25 or 12.5, got {fps!r}."
  try:
    value = float(fps)
  except (TypeError, ValueError, OverflowError) as exc:
    raise ValueError(error) from exc
  if value not in MAGI2_FORMAL_FRAME_RATES:
    raise ValueError(error)
  return value


def resolve_base_size(
  *,
  resolution: object = None,
  aspect_ratio: object = None,
  width: int | str | None = None,
  height: int | str | None = None,
) -> tuple[str, int, int]:
  """Resolve ``(aspect_ratio, width, height)`` using only released size buckets."""
  if (width is None) != (height is None):
    raise ValueError("MAGI-2 width and height must be supplied together")
  size = None
  if width is not None and height is not None:
    try:
      size = (int(str(width)), int(str(height)))
    except (TypeError, ValueError) as exc:
      raise ValueError("MAGI-2 dimensions must be positive integers") from exc
    if size not in MAGI2_FORMAL_ASPECT_BY_SIZE:
      choices = ", ".join(f"{w}x{h}" for w, h in MAGI2_FORMAL_ASPECT_BY_SIZE)
      raise ValueError(f"Unsupported MAGI-2 size {width}x{height}, choose from {choices}.")
  if resolution is None:
    resolution = MAGI2_FORMAL_RESOLUTION_BY_SIZE[size] if size else "720p"
  bucket = str(resolution).strip().lower()
  if bucket not in MAGI2_FORMAL_SIZES_BY_RESOLUTION:
    raise ValueError(f"Unsupported MAGI-2 resolution {bucket!r}, choose from 540p or 720p.")
  sizes = MAGI2_FORMAL_SIZES_BY_RESOLUTION[bucket]
  if aspect_ratio is None:
    aspect_ratio = MAGI2_FORMAL_ASPECT_BY_SIZE[size] if size else "16:9"
  aspect = str(aspect_ratio).strip().lower().replace("x", ":").replace("/", ":")
  if aspect not in sizes:
    raise ValueError(f"Unsupported MAGI-2 aspect ratio {aspect!r}; choose from {', '.join(sizes)}.")
  w, h = sizes[aspect]
  if size is not None and size != (w, h):
    raise ValueError(f"MAGI-2 {bucket} {aspect} generates {w}x{h}, got {width}x{height}.")
  return aspect, w, h


def latent_lengths(
  seconds: float,
  cfg: Magi2FormalGenerationConfig = MAGI2_FORMAL_GENERATION_CONFIG,
) -> tuple[int, int]:
  return cfg.latent_lengths(seconds)


def output_frames(
  video_latents: int,
  cfg: Magi2FormalGenerationConfig = MAGI2_FORMAL_GENERATION_CONFIG,
) -> int:
  return cfg.output_frames(video_latents)


def sample_noise(shape: tuple[int, ...], *, seed: int, stream: str) -> torch.Tensor:
  """Draw independent, rank-invariant FP32 noise on the host."""
  if stream not in ("base_video", "base_audio"):
    raise ValueError(f"unknown MAGI-2 noise stream {stream!r}")
  digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
  generator = torch.Generator("cpu").manual_seed(
    int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
  return torch.randn(shape, generator=generator)


def shifted_schedule(steps: int, shift: float) -> torch.Tensor:
  if steps != 16:
    raise ValueError("the formal MAGI-2 release requires exactly 16 inference steps")
  if not math.isfinite(shift) or shift <= 0:
    raise ValueError("MAGI-2 schedule shift must be positive and finite")
  schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
  return shift * schedule / (1 + (shift - 1) * schedule)


class _Velocity(Protocol):

  def __call__(
    self,
    video: torch.Tensor,
    video_t: torch.Tensor,
    audio: torch.Tensor,
    audio_t: float | torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    ...


@dataclass(frozen=True)
class Magi2EulerSchedule:
  """Request-local video and audio clocks for the fixed formal sampler."""

  video_ts: torch.Tensor
  audio_ts: torch.Tensor
  video_delta: torch.Tensor
  audio_delta: torch.Tensor

  @classmethod
  def create(
    cls,
    steps: int = 16,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    device: torch.device | str = "cpu",
  ) -> "Magi2EulerSchedule":
    video = shifted_schedule(steps, video_shift)
    audio = shifted_schedule(steps, audio_shift)
    return cls(video, audio, (video[:-1] - video[1:]).to(device),
               (audio[:-1] - audio[1:]).to(device))

  def advance(
    self,
    velocity: _Velocity,
    index: int,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: torch.Tensor | None,
    edit=None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if edit is not None:
      raise NotImplementedError("formal MAGI-2 region editing is not implemented")

    def hold(value: torch.Tensor) -> torch.Tensor:
      return value if first_frame is None else torch.cat([first_frame.to(value), value[:, 1:]],
                                                         dim=1)

    video = hold(video)
    video_t = self.video_ts[index].repeat(video.shape[1])
    if first_frame is not None:
      video_t[0] = 0
    v_video, v_audio = velocity(video, video_t, audio, float(self.audio_ts[index]))
    return hold(video -
                v_video * self.video_delta[index]), audio - v_audio * self.audio_delta[index]


@torch.no_grad()
def denoise(
  velocity: _Velocity,
  *,
  video: torch.Tensor,
  audio: torch.Tensor,
  first_frame: torch.Tensor | None,
  steps: int = 16,
  video_shift: float = 7.0,
  audio_shift: float = 3.0,
  on_step: Callable[[int], None] | None = None,
  edit=None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Run sixteen Euler steps without CFG, cache, refiner or timestep injection."""
  if edit is not None:
    raise NotImplementedError("formal MAGI-2 region editing is not implemented")
  schedule = Magi2EulerSchedule.create(steps, video_shift, audio_shift, video.device)
  for index in range(steps):
    video, audio = schedule.advance(velocity, index, video, audio, first_frame)
    if on_step is not None:
      on_step(index)
  return video, audio


__all__ = [
  "MAGI2_FORMAL_GENERATION_CONFIG",
  "Magi2EulerSchedule",
  "Magi2FormalGenerationConfig",
  "denoise",
  "latent_lengths",
  "output_frames",
  "resolve_base_fps",
  "resolve_base_size",
  "sample_noise",
  "shifted_schedule",
]
