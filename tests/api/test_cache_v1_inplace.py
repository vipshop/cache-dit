"""CPU regression coverage for V1 cache residuals with in-place blocks."""

import copy

import pytest
import torch

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern

PATTERNS = list(ForwardPattern.supported_patterns())


class _InPlaceBlock(torch.nn.Module):

  def __init__(self, pattern, index):
    super().__init__()
    self.pattern = pattern
    self.scale = 0.8 + index * 0.025
    self.offset = 0.01 * (index + 1)

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states.add_(self.offset).mul_(self.scale)
    if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                        ForwardPattern.Pattern_2):
      encoder = encoder_hidden_states.add_(self.offset).mul_(self.scale)
      if self.pattern == ForwardPattern.Pattern_0:
        return hidden, encoder
      if self.pattern == ForwardPattern.Pattern_1:
        return encoder, hidden
      return hidden
    if self.pattern == ForwardPattern.Pattern_3:
      return hidden
    encoder = hidden * 0.5
    if self.pattern == ForwardPattern.Pattern_4:
      return hidden, encoder
    return encoder, hidden


class _InPlaceTransformer(torch.nn.Module):

  def __init__(self, pattern):
    super().__init__()
    self.pattern = pattern
    self.transformer_blocks = torch.nn.ModuleList(
      [_InPlaceBlock(pattern, index) for index in range(4)])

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


def _inputs(pattern):
  hidden = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32).reshape(1, 6, 4)
  if pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1, ForwardPattern.Pattern_2):
    encoder = torch.linspace(0.5, 1.5, 24, dtype=torch.float32).reshape(1, 6, 4)
    return {"hidden_states": hidden, "encoder_hidden_states": encoder}
  return {"hidden_states": hidden}


@pytest.mark.parametrize("pattern", PATTERNS)
def test_v1_in_place_blocks_preserve_fn_and_mn_residuals(pattern):
  reference = _InPlaceTransformer(pattern)
  cached = copy.deepcopy(reference)
  adapter = BlockAdapter(
    transformer=cached,
    blocks=cached.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=pattern,
  )
  config = DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )

  cache_dit.enable_cache(adapter, cache_config=config)
  try:
    with torch.no_grad():
      expected = [reference(**_inputs(pattern)) for _ in range(3)]
      actual = [cached(**_inputs(pattern)) for _ in range(3)]
      cached_steps = list(getattr(cached, "_cached_steps", []))
  finally:
    cache_dit.disable_cache(adapter)

  for got, want in zip(actual, expected):
    torch.testing.assert_close(got, want, rtol=0.0, atol=1e-6)
  assert cached_steps == [1, 2]
