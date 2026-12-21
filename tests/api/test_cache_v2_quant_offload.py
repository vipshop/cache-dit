"""CPU-only cache v2 contract tests for quantization wrappers and offload hooks.

v2 installs lazily on the first forward and wraps whatever callable each block exposes at that
moment. Quantization replaces `block.forward` with a wrapper, and accelerate's layerwise offload
keeps `_old_forward` behind an `_hf_hook.pre_forward`. Both hand v2 a callable it did not create,
and both have to keep the same contract: the dispatcher wraps the callable the block actually
exposes, only real compute runs the wrapper, `mc=0` stays bit-exact with stock execution, and
releasing the cache restores the callable it found.

The quantization and offload fakes are local, so no torchao and no accelerate is imported here.
"""

from types import SimpleNamespace

import torch

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern


class _ToyBlock(torch.nn.Module):

  def __init__(self, index):
    super().__init__()
    self.scale = 0.8 + index * 0.025
    self.offset = 0.01 * (index + 1)
    self.compute_calls = 0

  def forward(self, hidden_states, **kwargs):
    self.compute_calls += 1
    return hidden_states * self.scale + self.offset


class _ToyTransformer(torch.nn.Module):

  def __init__(self, num_blocks=4):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_ToyBlock(index) for index in range(num_blocks)])

  def forward(self, hidden_states, **kwargs):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden_states=hidden)
    return hidden


class _FakeQuantWrapper:
  """Stand-in for a quantization wrapper that owns one block's forward callable."""

  def __init__(self, block, levels=127.0):
    self.block = block
    self.levels = levels
    self.calls = 0
    self.forward = block.forward

  def _quantize(self, value):
    return torch.round(value * self.levels) / self.levels

  def __call__(self, hidden_states, **kwargs):
    self.calls += 1
    hidden = self.forward(hidden_states=self._quantize(hidden_states), **kwargs)
    return self._quantize(hidden)


def _install_fake_quant(transformer):
  """Replace every block's forward with a fake quantization wrapper, as torchao would."""
  wrappers = []
  for block in transformer.transformer_blocks:
    wrapper = _FakeQuantWrapper(block)
    block.forward = wrapper
    wrappers.append(wrapper)
  return wrappers


def _quantized_transformer():
  transformer = _ToyTransformer()
  return transformer, _install_fake_quant(transformer)


def _install_fake_offload(transformer):
  """Emulate accelerate's offload hook: `_old_forward` dispatched behind `_hf_hook`."""
  hooked = []
  for block in transformer.transformer_blocks:
    block._old_forward = block.forward
    block._hf_hook = SimpleNamespace(pre_forward=lambda module, args, kwargs: (args, kwargs))

    def hooked_forward(*args, _block=block, **kwargs):
      _block._hf_hook.pre_forward(_block, args, kwargs)
      return _block._old_forward(*args, **kwargs)

    block.forward = hooked_forward
    hooked.append(hooked_forward)
  return hooked


def _adapter(transformer, **kwargs):
  return BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
    **kwargs,
  )


def _config(max_cached_steps=-1):
  return DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=max_cached_steps,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )


def _inputs():
  return {"hidden_states": torch.linspace(-1.0, 1.0, 24, dtype=torch.float32).reshape(1, 6, 4)}


def _coordinator(transformer):
  return transformer._cache_dit_v2_installer.coordinators[0]


def _cached_steps(transformer):
  context = transformer._context_manager.get_context(transformer._context_names[0])
  return list(context.get_cached_steps())


def test_v2_wraps_a_quantization_wrapper_installed_before_the_first_forward():
  stock, _ = _quantized_transformer()
  transformer = _ToyTransformer()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())

  wrappers = _install_fake_quant(transformer)
  for step in range(3):
    actual = transformer(**_inputs())
    expected = stock(**_inputs())
    if step == 0:
      assert torch.equal(actual, expected)
    else:
      # The cached passes replay the quantized residual, so they match up to float rounding.
      torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)

  coordinator = _coordinator(transformer)
  assert _cached_steps(transformer) == [1, 2]
  assert coordinator.total_dispatch_calls == 12
  assert coordinator.total_compute_calls == 6
  assert coordinator.total_compute_calls < coordinator.total_dispatch_calls
  assert [wrapper.calls for wrapper in wrappers] == [3, 1, 1, 1]
  assert sum(wrapper.calls for wrapper in wrappers) == coordinator.total_compute_calls
  blocks = transformer.transformer_blocks
  assert [block.forward.__wrapped__ for block in blocks] == wrappers

  cache_dit.disable_cache(adapter)
  assert [block.forward for block in blocks] == wrappers
  transformer(**_inputs())
  assert [wrapper.calls for wrapper in wrappers] == [4, 2, 2, 2]


def test_v2_quantized_zero_cached_steps_is_bit_exact_with_stock():
  stock, stock_wrappers = _quantized_transformer()
  transformer = _ToyTransformer()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config(max_cached_steps=0))
  wrappers = _install_fake_quant(transformer)

  for _ in range(3):
    assert torch.equal(transformer(**_inputs()), stock(**_inputs()))

  coordinator = _coordinator(transformer)
  assert _cached_steps(transformer) == []
  assert coordinator.total_dispatch_calls == 12
  assert coordinator.total_compute_calls == coordinator.total_dispatch_calls
  assert coordinator.total_apply_cache_calls == 0
  assert sum(wrapper.calls for wrapper in wrappers) == coordinator.total_compute_calls
  assert sum(wrapper.calls for wrapper in stock_wrappers) == coordinator.total_compute_calls
  cache_dit.disable_cache(adapter)


def test_v2_wraps_the_offload_old_forward_and_restores_it_on_release():
  transformer = _ToyTransformer()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())
  blocks = transformer.transformer_blocks
  originals = [block.forward for block in blocks]
  hooked = _install_fake_offload(transformer)

  for _ in range(2):
    transformer(**_inputs())

  coordinator = _coordinator(transformer)
  assert _cached_steps(transformer) == [1]
  assert coordinator.total_dispatch_calls == 8
  assert coordinator.total_compute_calls == 5
  assert coordinator.total_apply_cache_calls == 1
  assert [block.compute_calls for block in blocks] == [2, 1, 1, 1]
  # v2 keeps the visible `forward` (accelerate's hook) and wraps the inner callable instead.
  assert [block.forward for block in blocks] == hooked
  assert all(block._old_forward is not original for block, original in zip(blocks, originals))

  cache_dit.disable_cache(adapter)
  assert [block._old_forward for block in blocks] == originals
  assert [block.forward for block in blocks] == hooked
  transformer(**_inputs())
  assert [block.compute_calls for block in blocks] == [3, 2, 2, 2]

  fresh = _adapter(transformer)
  cache_dit.enable_cache(fresh, cache_config=_config())
  for _ in range(2):
    transformer(**_inputs())

  assert _cached_steps(transformer) == [1]
  assert _coordinator(transformer).total_compute_calls == 5
  assert [block.compute_calls for block in blocks] == [5, 3, 3, 3]
  cache_dit.disable_cache(fresh)
  assert [block._old_forward for block in blocks] == originals
