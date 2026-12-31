"""CLI registration tests for the MAGI-2 Preview model.

`python -m cache_dit.generate magi2_t2va` must resolve without importing the 114B model code, and the
model must expose the released task type (video **with** audio) plus the `MAGI2_DIR` override.
"""
import argparse

from cache_dit.cli.models._paths import _env_path_mapping
from cache_dit.cli.models.magi2 import magi2_i2va_model, magi2_t2va_model
from cache_dit.cli.registers import ModelRegistry, TaskType


def _args(**overrides) -> argparse.Namespace:
  args = argparse.Namespace(
    height=None,
    width=None,
    num_inference_steps=None,
    image_path=None,
    model_path=None,
    num_frames=None,
    parallel_type=None,
    config_path=None,
  )
  for key, value in overrides.items():
    setattr(args, key, value)
  return args


def test_examples_are_registered():
  """Both entry points must be discoverable by name."""

  names = ModelRegistry.list_models()
  assert "magi2_t2va" in names
  assert "magi2_i2va" in names


def test_env_path_mapping_uses_the_checkpoint_root_variable():
  """`MAGI2_DIR` is the documented override for the checkpoint root."""

  assert _env_path_mapping["MAGI2_DIR"] == "sand-ai/MAGI-2-preview"


def test_t2va_example_defaults():
  """The task type must carry audio, and the defaults must stay in development geometry."""

  model = magi2_t2va_model(_args())
  assert model.init_config.task_type == TaskType.T2VA
  assert model.input_data.height % 16 == 0
  assert model.input_data.width % 16 == 0
  assert model.input_data.num_inference_steps == 4
  # MAGI-2 names its geometry `latent_frames` / `audio_frames`; `--num-frames` must not be forwarded.
  assert model.input_data.use_num_frames is False
  assert model.input_data.extra_input_kwargs["latent_frames"] == 4
  assert model.input_data.extra_input_kwargs["audio_frames"] == 32


def test_t2va_example_honours_cli_overrides():
  """`--height/--width/--steps` must reach the model."""

  model = magi2_t2va_model(_args(height=320, width=576, num_inference_steps=8))
  assert model.input_data.height == 320
  assert model.input_data.width == 576
  assert model.input_data.num_inference_steps == 8


def test_i2va_example_requires_a_reference_still():
  """The image variant must fail fast without `--image-path` instead of rendering a t2va clip."""

  import pytest

  with pytest.raises(ValueError, match="--image-path"):
    magi2_i2va_model(_args())


def test_magi2_formal_runtime_is_present():
  """Baseline absence guard: formal MAGI-2 runtime and packed modules must exist."""

  import importlib.util
  import torch

  for module_name in (
      "cache_dit.models.pipelines.magi2.formal_configuration",
      "cache_dit.models.pipelines.magi2.formal_layers",
      "cache_dit.models.pipelines.magi2.formal_transformer",
      "cache_dit.models.pipelines.magi2.formal_binding",
      "cache_dit.distributed.transformers.magi2_formal",
      "cache_dit.quantization.magi2_packed",
  ):
    assert importlib.util.find_spec(module_name) is not None, module_name

  from cache_dit.models.pipelines.magi2.formal_configuration import Magi2FormalConfig
  from cache_dit.models.pipelines.magi2.formal_transformer import Magi2FormalTransformerBlock

  config = Magi2FormalConfig()
  assert config.hidden_size == 6144 and config.num_layers == 40
  assert issubclass(Magi2FormalTransformerBlock, torch.nn.Module)


def test_preview_semantics_are_distinct_from_formal_semantics():
  """Preview negative cases: offset RMSNorm, interleaved SwiGLU, 2-D sinks, EMA router bias."""

  import torch

  from cache_dit.models.pipelines.magi2 import attention as preview_attention
  from cache_dit.models.pipelines.magi2 import layers as preview_layers
  from cache_dit.models.pipelines.magi2 import transformer as preview_transformer
  from cache_dit.models.pipelines.magi2.configuration import (
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2PreviewConfig,
  )

  assert not hasattr(preview_transformer, "Magi2FormalTransformerBlock")
  assert not hasattr(preview_layers, "Magi2FormalMultiHeadMoE")

  norm = preview_layers.MultiModalityRMSNorm(4)
  assert torch.equal(norm.weight, torch.zeros(4))
  x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
  normalized = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
  torch.testing.assert_close(norm(x), normalized, atol=1e-6, rtol=1e-6)

  packed = torch.tensor([[0.5, 0.25, -1.0, 3.0]])
  gate, up = packed[..., ::2], packed[..., 1::2]
  expected = gate.clamp(max=7.0) * torch.sigmoid(
    1.702 * gate.clamp(max=7.0)) * (up.clamp(-7.0, 7.0) + 1.0)
  torch.testing.assert_close(preview_layers.swiglu7(packed), expected, atol=0, rtol=0)

  config = Magi2PreviewConfig(
    num_layers=1,
    hidden_size=32,
    head_dim=8,
    num_query_groups=4,
    video_in_channels=4,
    audio_in_channels=4,
    text_in_channels=8,
    multimodal_layers=(),
    mhc=Magi2MHCConfig(num_streams=2, sinkhorn_iterations=2),
    moe=Magi2MoEConfig(
      num_heads=2,
      num_experts=4,
      top_k=2,
      expert_intermediate_size=8,
      shared_expert_intermediate_size=8,
      modality_shared_expert_intermediate_size=8,
      layers=(),
    ),
  )
  attention = preview_attention.Magi2Attention(config, num_modality=1)
  assert attention.sinks.ndim == 2
  assert attention.sinks.shape == (config.attention_sink_tokens, config.num_heads_q)
  assert hasattr(attention, "_shard_sinks")

  moe = preview_layers.Magi2MultiHeadMoE(
    preview_layers.Magi2MultiHeadMoEConfig(
      hidden_size=32,
      num_heads=2,
      num_experts=4,
      top_k=2,
      expert_intermediate_size=8,
      params_dtype=torch.float32,
    ))
  assert hasattr(moe.router, "expert_bias_ema")
  assert hasattr(moe, "W_gate") and hasattr(moe, "W_up") and hasattr(moe, "W_down")
  assert not hasattr(moe, "W_gate_up")
