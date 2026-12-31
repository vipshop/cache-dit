"""Tokenizer/media tests and real-weight codec coverage for formal MAGI-2."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cache_dit.models.pipelines.magi2 import formal_references as refs
from cache_dit.models.pipelines.magi2.ear_vae import Magi2EarVAE
from cache_dit.models.pipelines.magi2.formal_text import (
  AUDIO_PLACEHOLDER,
  MAX_PROMPT_TOKENS,
  Magi2TextEncoder,
)
from cache_dit.models.pipelines.magi2.turbo_vae import Magi2TurboVAEDecoder

_ASSETS = Path(os.environ.get("MAGI2_FORMAL_ASSETS", "/workspace/dev/vipshop/hf_models"))
_QWEN = _ASSETS / "Qwen/Qwen3.5-27B"
_EAR = _ASSETS / "EAR_VAE"
_STATS = _ASSETS / "MAGI-2/audio_latent_stats.safetensors"
_TURBO = _ASSETS / "MAGI-2-TurboVAED"


def test_reference_group_order_parents_and_limits(tmp_path, monkeypatch):
  paths = []
  for name in ("v0.mp4", "v1.mp4", "a0.wav"):
    path = tmp_path / name
    path.write_bytes(b"media")
    paths.append(path)
  monkeypatch.setattr(refs, "video_has_audio", lambda path: True)
  monkeypatch.setattr(refs, "media_seconds", lambda path: 2.0)
  image = Image.new("RGB", (20, 10))
  groups = refs.build_reference_groups([image], paths[:2], paths[2:], [{
    "video": 1,
    "audio": "track"
  }, {
    "image": 0
  }, {
    "audio": 0
  }, {
    "video": 0,
    "audio": "track"
  }])
  images, videos, audios, parents, own = refs.split_groups(groups)
  assert images == [image]
  assert videos == [str(paths[1]), str(paths[0])]
  assert audios == [str(paths[1]), str(paths[2]), str(paths[0])]
  assert parents == [0, -1, 1] and own == [True, False, True]
  with pytest.raises(ValueError, match="more than once|unused"):
    refs.build_reference_groups([image], [], [], [{"image": 0}, {"image": 0}])
  monkeypatch.setattr(refs, "media_seconds", lambda path: 31.0)
  with pytest.raises(ValueError, match="30"):
    refs.build_reference_groups([], paths[:1], [], [{"video": 0}])


def test_reference_image_buckets_cell_pad_and_first_frame():
  image = Image.new("RGB", (100, 50), (20, 40, 60))
  prepared = refs.prepare_reference_image(image)
  assert prepared.shape == (1, 720, 1440, 3) and prepared.dtype == np.uint8
  padded = refs.prepare_reference_image(Image.new("RGB", (100, 60), (20, 40, 60)))
  assert padded.shape == (1, 768, 1360, 3) and padded[0, 0, 0].tolist() == [0, 0, 0]
  first = refs.prepare_first_frame(image, 64, 32)
  assert first.shape == (32, 64, 3) and first.dtype == np.uint8
  assert refs.area_resize(896, 512, refs.REFERENCE_VIDEO_PIXELS) == (896, 512)
  with pytest.raises(ValueError, match="cell"):
    refs.area_resize(1, 1, refs.REFERENCE_VIDEO_PIXELS)


def test_ffmpeg_missing_fails_closed(monkeypatch):
  monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
  refs.ffmpeg_exe.cache_clear()
  with pytest.raises(ValueError, match="imageio_ffmpeg"):
    refs.ffmpeg_exe()
  refs.ffmpeg_exe.cache_clear()


def _make_media(path: Path) -> bool:
  try:
    executable = refs.ffmpeg_exe()
  except ValueError as exc:
    pytest.skip(str(exc))
  command = [
    executable,
    "-hide_banner",
    "-loglevel",
    "error",
    "-f",
    "lavfi",
    "-i",
    "testsrc2=size=64x48:rate=12.5:duration=2.08",
    "-f",
    "lavfi",
    "-i",
    "sine=frequency=440:sample_rate=44100:duration=2.08",
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-c:a",
    "aac",
    "-shortest",
    str(path),
  ]
  result = subprocess.run(command, capture_output=True)
  if result.returncode:
    pytest.skip("local ffmpeg cannot create the H264/AAC fixture: " +
                result.stderr.decode(errors="replace"))
  return True


def test_real_media_probe_video_audio_preprocessing(tmp_path):
  path = tmp_path / "reference.mp4"
  _make_media(path)
  assert refs.video_size(str(path)) == (64, 48)
  assert refs.video_has_audio(str(path))
  assert 2.0 <= refs.media_seconds(str(path)) <= 2.2
  frames = refs.prepare_reference_video(str(path))
  assert frames.ndim == 4 and frames.shape[-1] == 3 and len(frames) % 4 == 1
  audio = refs.load_reference_audio(str(path), own_track=True)
  assert audio.shape[0] == 2 and audio.dtype == np.float32 and audio.shape[1] > 0
  assert np.isfinite(audio).all()


def _tokenizer_only_encoder():
  if not (_QWEN / "config.json").is_file():
    pytest.skip(f"formal tokenizer asset not found: {_QWEN}")
  pytest.importorskip("transformers")
  from transformers import AutoProcessor

  processor = AutoProcessor.from_pretrained(str(_QWEN), local_files_only=True)
  if not processor.chat_template:
    processor.chat_template = processor.tokenizer.chat_template
  if not processor.chat_template:
    pytest.skip("Qwen processor/tokenizer has no chat template")
  encoder = Magi2TextEncoder.__new__(Magi2TextEncoder)
  torch.nn.Module.__init__(encoder)
  encoder.processor = processor
  return encoder


def test_joint_tokenizer_prompt_suffix_and_audio_placeholder():
  encoder = _tokenizer_only_encoder()
  prompt = "Describe the reference and add natural sound."
  inputs, start = encoder.build_inputs(prompt, [{"audio": "unused.wav"}])
  ids = inputs["input_ids"][0].tolist()
  prompt_ids = encoder.processor.tokenizer.encode(prompt, add_special_tokens=False)
  assert ids[start:start + len(prompt_ids)] == prompt_ids
  assert len(prompt_ids) <= MAX_PROMPT_TOKENS
  decoded = encoder.processor.tokenizer.decode(ids)
  assert AUDIO_PLACEHOLDER in decoded and "User Prompt:" in decoded
  with pytest.raises(ValueError, match=str(MAX_PROMPT_TOKENS)):
    too_long = " ".join(["word"] * (MAX_PROMPT_TOKENS + 1))
    encoder.build_inputs(too_long, [])


@pytest.mark.skipif(os.environ.get("CACHE_DIT_FORMAL_TEXT") != "1",
                    reason="real Qwen3.5-27B feature extraction is opt-in")
def test_real_formal_text_features():
  encoder = Magi2TextEncoder(str(_QWEN), local_files_only=True)
  feature = encoder.encode("A red fox walks through snow.")
  assert feature.ndim == 2 and feature.shape[1] == 5120
  assert feature.dtype == torch.bfloat16 and torch.isfinite(feature).all()
  assert len(encoder.model.language_model.layers) == 62


def test_real_ear_weight_coverage_and_audio_smoke():
  if not (_EAR / "pretrained_weight/ear_vae_44k.pyt").is_file() or not _STATS.is_file():
    pytest.skip("formal EAR weights or MAGI-2 audio statistics are unavailable")
  model = Magi2EarVAE(_EAR, _STATS)
  assert model.sample_rate == 44100 and model.hop_length == 1024
  assert model.latent_mean.shape == model.latent_std.shape == (1, 64, 1)
  assert model.latent_mean.dtype == model.latent_std.dtype == torch.float32
  assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
  if os.environ.get("CACHE_DIT_FORMAL_CODECS") != "1":
    pytest.skip("EAR numerical smoke is opt-in; full strict weight coverage already passed")
  waveform = torch.randn(2, 2048) * 0.01
  latent = model.encode(waveform)
  decoded = model.decode(latent)
  assert latent.shape == (2, 64) and decoded.shape == (2, 2048)
  assert torch.isfinite(latent).all() and torch.isfinite(decoded).all()


def test_real_turbo_weight_coverage_and_bounded_decode_smoke():
  if not (_TURBO / "config.json").is_file() or not (_TURBO / "model.safetensors").is_file():
    pytest.skip("formal TurboVAED weights are unavailable")
  model = Magi2TurboVAEDecoder(_TURBO / "config.json", _TURBO / "model.safetensors")
  assert model.z_dim == 48 and model.temporal_compression_ratio == 4
  assert model.spatial_compression_ratio == 16 and model.first_chunk_size == model.step_size == 7
  if os.environ.get("CACHE_DIT_FORMAL_CODECS") != "1":
    pytest.skip("Turbo numerical smoke is opt-in; full strict weight coverage already passed")
  output = model.decode(torch.randn(1, 48, 1, 1, 1), output_offload=True)
  assert output.shape == (1, 3, 1, 16, 16) and output.device.type == "cpu"
  assert torch.isfinite(output).all()
