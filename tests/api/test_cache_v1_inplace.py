"""CPU regression coverage for V1 cache residuals with in-place blocks."""

import math

import pytest
import torch

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern

PATTERNS = list(ForwardPattern.supported_patterns())
RESIDUAL_DIFF_THRESHOLD = 0.2


class _ToyBlock(torch.nn.Module):

  def __init__(self, pattern, index, in_place):
    super().__init__()
    self.pattern = pattern
    self.in_place = in_place
    self.scale = 0.8 + index * 0.025
    self.offset = 0.01 * (index + 1)

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    if self.in_place:
      hidden = hidden_states.add_(self.offset).mul_(self.scale)
    else:
      hidden = hidden_states.add(self.offset).mul(self.scale)
    if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                        ForwardPattern.Pattern_2):
      if self.in_place:
        encoder = encoder_hidden_states.add_(self.offset).mul_(self.scale)
      else:
        encoder = encoder_hidden_states.add(self.offset).mul(self.scale)
      if self.pattern == ForwardPattern.Pattern_0:
        return hidden, encoder
      if self.pattern == ForwardPattern.Pattern_1:
        return encoder, hidden
      return hidden
    if self.pattern == ForwardPattern.Pattern_3:
      return hidden
    # A view exposes the Pattern 4/5 pre-Mn encoder alias as well as the
    # hidden/encoder residual snapshots covered by every other pattern.
    encoder = hidden[..., :2]
    if self.pattern == ForwardPattern.Pattern_4:
      return hidden, encoder
    return encoder, hidden


class _ToyTransformer(torch.nn.Module):

  def __init__(self, pattern, in_place):
    super().__init__()
    self.pattern = pattern
    self.transformer_blocks = torch.nn.ModuleList(
      [_ToyBlock(pattern, index, in_place) for index in range(4)])

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                          ForwardPattern.Pattern_2):
        output = block(hidden_states=hidden, encoder_hidden_states=encoder)
      else:
        output = block(hidden_states=hidden)
      if isinstance(output, torch.Tensor):
        hidden = output
      elif self.pattern.Return_H_First:
        hidden, encoder = output
      else:
        encoder, hidden = output
    return hidden


def _inputs(pattern, step):
  scale = 1.0 + 0.002 * step
  hidden = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32).reshape(1, 6, 4) * scale
  if pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1, ForwardPattern.Pattern_2):
    encoder = torch.linspace(0.5, 1.5, 24, dtype=torch.float32).reshape(1, 6, 4) * scale
    return {"hidden_states": hidden, "encoder_hidden_states": encoder}
  return {"hidden_states": hidden}


def _run_cached(pattern, in_place):
  transformer = _ToyTransformer(pattern, in_place)
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=pattern,
  )
  config = DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=RESIDUAL_DIFF_THRESHOLD,
  )

  cache_dit.enable_cache(adapter, cache_config=config)
  try:
    with torch.inference_mode():
      outputs = [transformer(**_inputs(pattern, step)) for step in range(3)]
    context = transformer._context_manager.get_context()
    cached_steps = list(context.get_cached_steps())
    residual_diffs = dict(context.get_residual_diffs())
    residual = context.get_buffer("transformer_blocks_Bn_residual_buffer").clone()
  finally:
    cache_dit.disable_cache(adapter)
  return outputs, cached_steps, residual_diffs, residual


@pytest.mark.parametrize("pattern", PATTERNS)
def test_v1_in_place_blocks_preserve_fn_and_mn_residuals(pattern):
  expected, expected_steps, _, _ = _run_cached(pattern, in_place=False)
  actual, cached_steps, residual_diffs, residual = _run_cached(pattern, in_place=True)

  for got, want in zip(actual, expected):
    torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)
  assert expected_steps == [1, 2]
  assert cached_steps == [1, 2]

  hit_diffs = [residual_diffs[str(step)] for step in cached_steps]
  assert all(math.isfinite(diff) and 0.0 < diff < RESIDUAL_DIFF_THRESHOLD for diff in hit_diffs)
  assert torch.isfinite(residual).all()
  assert residual.abs().max() > 0.0


def test_auto_precision_budget_ratio_zero_is_accepted_with_validation_boundaries(monkeypatch):
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))

  def build(value):
    return QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": value,
                          })

  for value in (0, 0.0, 1e-6, 0.25, 1.0):
    assert build(value).get_auto_precision()["budget_ratio"] == float(value)
  for value in (-0.1, -1e-9, 1.0001, 2, float("nan"), float("inf")):
    with pytest.raises(ValueError, match="budget_ratio"):
      build(value)
  for value in (True, False):
    with pytest.raises(TypeError, match="budget_ratio"):
      build(value)


def test_auto_precision_budget_ratio_zero_cli_and_yaml(monkeypatch):
  from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.launch_config import load_launch_config
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  parser = get_base_args(parse=False)
  args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config",
      "nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=float8_per_row+"
      "budget_ratio=0",
    ]))
  assert build_quantize_config(args).get_auto_precision()["budget_ratio"] == 0.0

  launch = load_launch_config({
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "fixed_role",
        "high_quant_type": "float8_per_row",
        "budget_ratio": 0,
      },
    }
  })
  assert launch.cache_kwargs()["quantize_config"].get_auto_precision()["budget_ratio"] == 0.0
