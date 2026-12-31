"""CPU contract tests for the released MAGI-2 formal pipeline and sampler."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cache_dit.models.pipelines.magi2.formal_data import Magi2References, Magi2Sequence
from cache_dit.models.pipelines.magi2.formal_layers import AUDIO, TEXT, VIDEO
from cache_dit.models.pipelines.magi2.formal_pipeline import Magi2FormalPipeline, _video_to_host
from cache_dit.models.pipelines.magi2.formal_sampler import (
  Magi2FormalGenerationConfig,
  denoise,
  resolve_base_fps,
  resolve_base_size,
  sample_noise,
  shifted_schedule,
)
from cache_dit.models.pipelines.magi2.formal_transformer import Magi2FormalTransformer


def test_formal_export_is_pep562_lazy():
  root = Path(__file__).resolve().parents[2]
  code = ("import sys; from cache_dit.models.pipelines import magi2; "
          "assert 'cache_dit.models.pipelines.magi2.formal_pipeline' not in sys.modules; "
          "assert magi2.__all__ == ['Magi2FormalPipeline']; "
          "assert magi2.Magi2FormalPipeline.__name__ == 'Magi2FormalPipeline'")
  subprocess.run([sys.executable, "-c", code],
                 check=True,
                 env={
                   "PYTHONPATH": str(root / "src"),
                   "PATH": "/usr/bin:/bin",
                 })


def test_formal_geometry_and_schedule_match_release():
  cfg = Magi2FormalGenerationConfig()
  assert cfg.num_inference_steps == 16 and cfg.tail_frames == 1
  assert cfg.latent_lengths(10.0) == (63, 431)
  assert cfg.output_frames(63) == 250
  assert Magi2FormalGenerationConfig(fps=12.5).tail_frames == 0
  assert resolve_base_size(resolution="540p") == ("16:9", 896, 512)
  assert resolve_base_size(width=1280, height=720) == ("16:9", 1280, 720)
  assert resolve_base_fps("12.5") == 12.5
  assert resolve_base_fps(None) == 25.0
  for value in (24, 0, float("nan")):
    with pytest.raises(ValueError):
      resolve_base_fps(value)
  with pytest.raises(ValueError):
    resolve_base_size(width=640, height=480)
  with pytest.raises(ValueError):
    cfg.latent_lengths(0)
  with pytest.raises(ValueError):
    shifted_schedule(15, 7.0)
  video = shifted_schedule(16, 7.0)
  audio = shifted_schedule(16, 3.0)
  assert video.shape == audio.shape == (17, )
  assert video[0] == audio[0] == 1 and video[-1] == audio[-1] == 0
  assert not torch.equal(video, audio)


def test_formal_noise_streams_are_independent_and_reproducible():
  video = sample_noise((2, 3), seed=9, stream="base_video")
  audio = sample_noise((2, 3), seed=9, stream="base_audio")
  assert torch.equal(video, sample_noise((2, 3), seed=9, stream="base_video"))
  assert not torch.equal(video, audio)
  assert video.dtype == audio.dtype == torch.float32
  with pytest.raises(ValueError, match="noise stream"):
    sample_noise((1, ), seed=9, stream="preview")


def test_formal_denoise_holds_clean_first_frame_every_step():
  video = torch.randn(48, 2, 1, 1)
  audio = torch.randn(2, 64)
  first = torch.randn(48, 1, 1, 1)
  observed = []

  def velocity(value, video_t, audio_value, audio_t):
    assert torch.equal(value[:, 0], first[:, 0])
    assert video_t[0] == 0
    observed.append((float(video_t[1]), float(audio_t)))
    return torch.zeros_like(value), torch.zeros_like(audio_value)

  out_video, out_audio = denoise(velocity, video=video, audio=audio, first_frame=first)
  assert len(observed) == 16
  assert [round(item[0], 6) for item in observed] != [round(item[1], 6) for item in observed]
  assert torch.equal(out_video[:, 0], first[:, 0])
  assert torch.equal(out_video[:, 1:], video[:, 1:])
  assert torch.equal(out_audio, audio)


class _RecordingTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.anchor = torch.nn.Parameter(torch.zeros(1))
    self.prepare_calls = 0
    self.forward_calls = 0
    self.packed_metadata = None

  def prepare_metadata(self, coords, modality, valid, video_rows=0):
    self.prepare_calls += 1
    return (coords, modality, valid, video_rows)

  def forward(self,
              x,
              text,
              coords,
              modality,
              time_features,
              valid,
              *,
              video_rows=0,
              packed_metadata=None):
    self.forward_calls += 1
    assert packed_metadata is not None
    if self.packed_metadata is None:
      self.packed_metadata = packed_metadata
    else:
      assert packed_metadata is self.packed_metadata
    assert valid <= x.shape[0]
    assert torch.all(time_features[valid:] == 0)
    return torch.zeros_like(x)


def test_formal_sequence_rows_coords_references_and_single_metadata_prepare():
  cfg = Magi2FormalGenerationConfig()
  refs = Magi2References(
    audios=[torch.randn(2, 64)],
    images=[torch.randn(48, 1, 1, 1)],
    videos=[torch.randn(48, 2, 1, 1)],
    audio_parents=[0],
  )
  text = torch.randn(2, 5120)
  sequence = Magi2Sequence(cfg, grid=(2, 1, 2), audio_len=2, text=text, refs=refs, device="cpu")
  assert sequence.world_size == 1
  assert sequence.valid == sequence.total == 13
  assert sequence.coords.shape == (13, 10)
  assert sequence.modality.tolist() == ([VIDEO] * 4 + [AUDIO] * 2 + [TEXT] * 2 + [AUDIO] * 2 +
                                        [VIDEO] * 3)
  assert torch.equal(sequence.static_x[8:10], refs.audios[0])
  assert torch.equal(sequence.static_x[10:11, :48], refs.images[0].flatten(1).T)
  model = _RecordingTransformer()
  video = torch.randn(48, 2, 1, 2)
  audio = torch.randn(2, 64)
  for index in range(2):
    video_v, audio_v = sequence.forward(model, video, torch.tensor([0.5, 0.4]), audio, 0.3)
  assert model.prepare_calls == 1
  assert video_v.shape == video.shape and audio_v.shape == audio.shape
  assert torch.count_nonzero(video_v) == 0 and torch.count_nonzero(audio_v) == 0
  with pytest.raises(NotImplementedError, match="SP1"):
    Magi2Sequence(cfg,
                  grid=(1, 1, 1),
                  audio_len=1,
                  text=text,
                  refs=Magi2References(),
                  device="cpu",
                  world_size=2)
  with pytest.raises(ValueError, match="5120"):
    Magi2Sequence(cfg,
                  grid=(1, 1, 1),
                  audio_len=1,
                  text=torch.randn(2, 8),
                  refs=Magi2References(),
                  device="cpu")


def test_public_formal_pipeline_runs_sixteen_steps_with_precomputed_conditions():
  transformer = _RecordingTransformer()
  pipe = Magi2FormalPipeline(transformer)
  result = pipe(
    prompt="precomputed prompt features",
    text_features=torch.randn(2, 5120),
    video_latent=torch.randn(48, 1, 1, 1),
    audio_latent=torch.randn(1, 64),
    num_inference_steps=16,
    decode=False,
  )
  assert transformer.forward_calls == 16
  assert transformer.prepare_calls == 1
  assert result["video_latent"].shape == (48, 1, 1, 1)
  assert result["audio_latent"].shape == (1, 64)
  assert torch.isfinite(result["video_latent"]).all()
  assert pipe.fps == result["fps"] == 25.0
  with pytest.raises(ValueError, match="16"):
    pipe(text_features=torch.randn(1, 5120),
         video_latent=torch.randn(48, 1, 1, 1),
         audio_latent=torch.randn(1, 64),
         num_inference_steps=15,
         decode=False)
  with pytest.raises(NotImplementedError, match="no-CFG"):
    pipe(text_features=torch.randn(1, 5120),
         video_latent=torch.randn(48, 1, 1, 1),
         audio_latent=torch.randn(1, 64),
         guidance_scale=2.0,
         decode=False)


def test_formal_pipeline_fail_closed_loading_and_host_tail(tmp_path):
  with pytest.raises(ValueError, match="load_quantized_pipeline_components"):
    Magi2FormalPipeline.from_pretrained(tmp_path, transformer=None)
  with torch.device("meta"):
    nonpacked = Magi2FormalTransformer()
  with pytest.raises(ValueError, match="packed NVFP4"):
    Magi2FormalPipeline.from_pretrained(tmp_path, transformer=nonpacked)
  with torch.device("meta"):
    packed = Magi2FormalTransformer(packed_experts=True)
  with pytest.raises(ValueError, match="TP8/SP1"):
    Magi2FormalPipeline.from_pretrained(tmp_path, transformer=packed)
  decoded = torch.linspace(-1, 1, 3 * 2 * 2 * 2).reshape(3, 2, 2, 2)
  frames = _video_to_host(decoded, tail=1)
  assert frames.shape == (3, 2, 2, 3)
  assert frames.dtype == np.uint8
  assert (frames[-1] == frames[-2]).all()


def test_formal_cli_registration_and_fail_closed_flags(tmp_path):
  from cache_dit.cli.models.magi2 import magi2_formal_i2va_model, magi2_formal_t2va_model
  from cache_dit.cli.registers import ModelRegistry

  names = ModelRegistry.list_models()
  assert names.index("magi2_formal_t2va") < names.index("magi2_formal_i2va")
  assert len("magi2_formal_t2va") == len("magi2_formal_i2va")
  assert ModelRegistry.get_default("magi2_formal_t2va") == ModelRegistry.get_default(
    "magi2_formal_i2va") == "sand-ai/MAGI-2"
  args = SimpleNamespace(model_path=str(tmp_path),
                         num_inference_steps=None,
                         height=None,
                         width=None,
                         image_path=None,
                         init_distributed=False)
  adapter = magi2_formal_t2va_model(args)
  assert adapter.init_config.pipeline_class is Magi2FormalPipeline
  assert adapter.init_config.extra_optimize_kwargs == {}
  assert adapter.input_data.num_inference_steps == 16
  with pytest.raises(ValueError, match="image-path"):
    magi2_formal_i2va_model(args)
  args.cache = True
  with pytest.raises(ValueError, match="eager-only"):
    magi2_formal_t2va_model(args)


def test_formal_cli_inputs_are_not_preview_kwargs_and_parallel_is_explicit():
  import inspect

  from cache_dit.cli.models.magi2 import magi2_formal_t2va_model
  from cache_dit.cli.utils import get_base_args, maybe_postprocess_args

  parsed = maybe_postprocess_args(
    get_base_args(parse=False).parse_args([
      "--model",
      "magi2_formal_t2va",
      "--model-path",
      "/tmp/formal-staging",
      "--parallel-config",
      "tp=8",
    ]))
  parsed.init_distributed = False
  adapter = magi2_formal_t2va_model(parsed)
  assert adapter.input_data.skip_image_resize is True
  kwargs = adapter.input_data.data(parsed)
  signature = inspect.signature(Magi2FormalPipeline.__call__)
  accepted = set(signature.parameters) - {"self"}
  assert set(kwargs) <= accepted
  for preview_only in ("negative_prompt", "guidance_scale", "num_frames", "latent_frames",
                       "audio_frames", "txt_feat", "null_txt_feat"):
    assert preview_only not in kwargs
  assert kwargs["num_inference_steps"] == 16 and kwargs["fps"] == 25.0

  bad = maybe_postprocess_args(
    get_base_args(parse=False).parse_args([
      "--model",
      "magi2_formal_t2va",
      "--model-path",
      "/tmp/formal-staging",
      "--parallel-config",
      "tp=4",
    ]))
  with pytest.raises(ValueError, match="tp=8"):
    magi2_formal_t2va_model(bad)


def test_formal_pipeline_import_does_not_require_vllm():
  root = Path(__file__).resolve().parents[2]
  code = ("import sys; "
          "from cache_dit.models.pipelines.magi2.formal_pipeline import Magi2FormalPipeline; "
          "assert not any(name == 'vllm' or name.startswith('vllm.') for name in sys.modules)")
  subprocess.run([sys.executable, "-c", code],
                 check=True,
                 env={
                   "PYTHONPATH": str(root / "src"),
                   "PATH": "/usr/bin:/bin"
                 })
