"""CPU-only cache v2 contract tests for quantization wrappers and offload hooks.

v2 installs lazily on the first forward and wraps whatever callable each block exposes at that
moment. Quantization replaces `block.forward` with a wrapper, and accelerate's layerwise offload
keeps `_old_forward` behind an `_hf_hook.pre_forward`. Both hand v2 a callable it did not create,
and both have to keep the same contract: the dispatcher wraps the callable the block actually
exposes, only real compute runs the wrapper, `mc=0` stays bit-exact with stock execution, and
releasing the cache restores the callable it found.

The quantization and offload fakes are local and need neither torchao nor accelerate; the two
real-`accelerate.cpu_offload` tests use `pytest.importorskip("accelerate")` and run only where
accelerate is installed.
"""

from types import SimpleNamespace

import pytest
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


class _LeafBlock(torch.nn.Module):
  """Block wrapping inner leaf modules so hooks attach inside the block body."""

  def __init__(self, index):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
      self.lin.weight.copy_(torch.eye(8) * (0.8 + 0.05 * index))

  def forward(self, hidden_states):
    return self.lin(hidden_states) + 0.01


class _LeafTransformer(torch.nn.Module):

  def __init__(self, num_blocks=10):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_LeafBlock(i) for i in range(num_blocks)])

  def forward(self, hidden_states):
    h = hidden_states
    for block in self.transformer_blocks:
      h = block(hidden_states=h)
    return h


def test_v2_cache_hit_skips_offloaded_leaf_submodule_hooks():
  """Simulates layerwise/accelerate submodule onload hooks on leaf modules inside blocks."""
  torch.manual_seed(0)
  t = _LeafTransformer(10)
  leaf_calls = [0]
  handles = [
    block.lin.register_forward_pre_hook(lambda *args: leaf_calls.__setitem__(0, leaf_calls[0] + 1))
    for block in t.transformer_blocks
  ]
  adapter = BlockAdapter(
    transformer=t,
    blocks=t.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
  )
  cfg = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=1,
    max_cached_steps=0,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )
  cache_dit.enable_cache(adapter, cache_config=cfg)
  x = torch.ones(1, 8)
  try:
    with torch.no_grad():
      t(x)
      leaf_calls[0] = 0
      t(x)
    full_calls = leaf_calls[0]
    assert full_calls == 10

    # Switch to high-hit mode and verify cache really hits and skips Mn leaf execution.
    ctx = t._context_manager.get_context(t._context_names[0])
    ctx.cache_config.max_cached_steps = -1
    ctx.clear_buffers()
    with torch.no_grad():
      t(x)
    leaf_calls[0] = 0
    with torch.no_grad():
      out_hit = t(x)
    hit_calls = leaf_calls[0]
    coord = _coordinator(t)
    assert coord.stats()["cached_steps"] >= 1
    assert hit_calls == 2  # only Fn=1 and Bn=1 blocks run their leaf modules on a hit pass
    assert hit_calls < full_calls

    assert torch.isfinite(out_hit).all()
  finally:
    for h in handles:
      h.remove()
    cache_dit.disable_cache(adapter)


def test_v2_offload_leaf_weight_bytes_and_mc0_bit_exact_without_accelerate():
  """CI-runnable (no accelerate): hit passes touch only Fn+Bn leaf weights and `mc=0` is bit-
  exact."""
  torch.manual_seed(0)
  t = _LeafTransformer(10)
  stock = _LeafTransformer(10)
  stock.load_state_dict(t.state_dict())
  adapter = BlockAdapter(
    transformer=t,
    blocks=t.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
  )
  cfg = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=0,
    max_cached_steps=0,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )
  onloaded_bytes = [0]
  total_leaf_bytes = sum(b.lin.weight.numel() * b.lin.weight.element_size()
                         for b in t.transformer_blocks)

  def count_onload(mod, args):
    onloaded_bytes[0] += mod.weight.numel() * mod.weight.element_size()

  handles = [b.lin.register_forward_pre_hook(count_onload) for b in t.transformer_blocks]
  cache_dit.enable_cache(adapter, cache_config=cfg)
  x = torch.linspace(-1.0, 1.0, 8).reshape(1, 8)
  try:
    with torch.no_grad():
      # `mc=0` is bit-exact with stock while every block's leaf onload runs on every pass.
      for _ in range(3):
        onloaded_bytes[0] = 0
        assert torch.equal(t(x), stock(x))
        assert onloaded_bytes[0] == total_leaf_bytes
      full_bytes = total_leaf_bytes

      ctx = t._context_manager.get_context(t._context_names[0])
      ctx.cache_config.max_cached_steps = -1
      ctx.clear_buffers()
      with torch.no_grad():
        t(x)  # seed fresh residual buffers after clearing
      calls_before = _coordinator(t).total_apply_cache_calls
      onloaded_bytes[0] = 0
      with torch.no_grad():
        out_hit = t(x)
      hit_bytes = onloaded_bytes[0]
    assert _coordinator(t).total_apply_cache_calls == calls_before + 1
    assert hit_bytes == full_bytes * (1 + 1) // 10  # (Fn + Bn) / 10 blocks
    assert hit_bytes < full_bytes
    assert torch.isfinite(out_hit).all()
  finally:
    for h in handles:
      h.remove()
    cache_dit.disable_cache(adapter)


def test_v2_accelerate_cpu_offload_moves_only_computed_block_weights(monkeypatch):
  """Real accelerate `cpu_offload` moves weights to meta; a cache hit moves only Fn+Bn weights."""
  pytest.importorskip("accelerate")
  from accelerate.big_modeling import cpu_offload
  import accelerate.hooks as accel_hooks

  torch.manual_seed(0)
  t = _LeafTransformer(10)
  adapter = BlockAdapter(
    transformer=t,
    blocks=t.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
  )
  cfg = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=0,
    max_cached_steps=0,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )
  cache_dit.enable_cache(adapter, cache_config=cfg)
  # Offload must attach after enable_cache because v2 rejects instance-level forward overrides.
  cpu_offload(t, execution_device=torch.device("cpu"))

  moved_bytes = [0]
  orig_move = accel_hooks.set_module_tensor_to_device

  def counting_move(module, tensor_name, device, value=None, **kwargs):
    param = module._parameters.get(tensor_name) if hasattr(module, "_parameters") else None
    if param is not None and param.is_meta and value is not None and torch.is_tensor(value):
      moved_bytes[0] += value.numel() * value.element_size()
    return orig_move(module, tensor_name, device, value=value, **kwargs)

  monkeypatch.setattr(accel_hooks, "set_module_tensor_to_device", counting_move)
  x = torch.ones(1, 8)
  try:
    with torch.no_grad():
      t(x)
      moved_bytes[0] = 0
      full_out = t(x)
    full_bytes = moved_bytes[0]
    assert full_bytes > 0

    ctx = t._context_manager.get_context(t._context_names[0])
    ctx.cache_config.max_cached_steps = -1
    ctx.clear_buffers()
    with torch.no_grad():
      t(x)
    calls_before = _coordinator(t).total_apply_cache_calls
    moved_bytes[0] = 0
    with torch.no_grad():
      t(x)
    hit_bytes = moved_bytes[0]
    assert _coordinator(t).total_apply_cache_calls == calls_before + 1
    assert hit_bytes == full_bytes * 2 // 10
    assert hit_bytes < full_bytes
    assert torch.isfinite(full_out).all()
  finally:
    cache_dit.disable_cache(adapter)


def test_v2_offload_mc0_is_bit_exact_with_stock_under_accelerate_offload():
  """`mc=0` under real `cpu_offload` matches stock uncached execution bit-for-bit."""
  pytest.importorskip("accelerate")
  from accelerate.big_modeling import cpu_offload

  torch.manual_seed(0)
  t = _LeafTransformer(10)
  stock = _LeafTransformer(10)
  stock.load_state_dict(t.state_dict())
  adapter = BlockAdapter(
    transformer=t,
    blocks=t.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
  )
  cfg = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=0,
    max_cached_steps=0,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
  )
  cache_dit.enable_cache(adapter, cache_config=cfg)
  cpu_offload(t, execution_device=torch.device("cpu"))
  x = torch.linspace(-1.0, 1.0, 8).reshape(1, 8)
  try:
    with torch.no_grad():
      for _ in range(3):
        assert torch.equal(t(x), stock(x))
  finally:
    cache_dit.disable_cache(adapter)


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
