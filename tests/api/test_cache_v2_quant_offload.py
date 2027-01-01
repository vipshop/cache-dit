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


class GELU(torch.nn.Module):

  def __init__(self, proj, approximate):
    super().__init__()
    self.proj = proj
    self.approximate = approximate

  def forward(self, x):
    return torch.nn.functional.gelu(self.proj(x), approximate=self.approximate)


class FeedForward(torch.nn.Module):

  def __init__(self, in_features, hidden):
    super().__init__()
    from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear

    def _w8a8(a, b):
      layer = SVDQW8A8Linear(a, b, rank=32, bias=True)
      layer._identity_smooth = True
      return layer

    self.net = torch.nn.ModuleList(
      [GELU(_w8a8(in_features, hidden), "tanh"),
       torch.nn.Dropout(0.0),
       _w8a8(hidden, in_features)])

  def forward(self, hidden_states):
    return self.net[2](self.net[0](hidden_states))


class FluxTransformerBlock(torch.nn.Module):
  """Minimal FLUX dual-stream block surface matching ``fused_gelu_mlp``'s block guard."""

  def __init__(self, scale):
    super().__init__()
    self.scale = scale
    self.compute_calls = 0
    self.norm1 = torch.nn.Identity()
    self.norm1_context = torch.nn.Identity()
    self.attn = torch.nn.Identity()
    self.norm2 = torch.nn.Identity()
    self.norm2_context = torch.nn.Identity()
    self.ff = FeedForward(256, 512)
    self.ff_context = FeedForward(256, 512)

  def forward(self,
              hidden_states,
              encoder_hidden_states=None,
              temb=None,
              image_rotary_emb=None,
              joint_attention_kwargs=None):
    self.compute_calls += 1
    hidden = hidden_states * self.scale + 0.01
    enc = encoder_hidden_states if encoder_hidden_states is not None else hidden_states * 0.5
    return enc * self.scale, hidden


class _FluxStackTransformer(torch.nn.Module):

  def __init__(self, num_blocks=2):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [FluxTransformerBlock(0.85 + 0.05 * i) for i in range(num_blocks)])

  def forward(self, hidden_states, **kwargs):
    enc = hidden_states * 0.5
    for block in self.transformer_blocks:
      enc, hidden_states = block(hidden_states=hidden_states,
                                 encoder_hidden_states=enc,
                                 temb=None,
                                 image_rotary_emb=None,
                                 joint_attention_kwargs=None)
    return hidden_states


def _few_shot_context(transformer, qcfg):
  return SimpleNamespace(
    root_module=transformer,
    quantize_config=qcfg,
    svdq_kwargs=dict(qcfg.get_svdq_kwargs(), fused_mlp=True),
    candidate_layer_names=[],
    exclude_layers=[],
    skipped_reasons={},
    rank=32,
    precision="fp8",
    regional_quantize=True,
    repeated_blocks=None,
    verbose=False,
  )


def _run_real_few_shot_materialize(monkeypatch, transformer):
  from cache_dit import kernels
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.svdquant import ptq

  # Pass execution is mocked below, so allow QuantizeConfig on hosts without _C_ops.
  monkeypatch.setattr(kernels, "cuda_ext_is_available", lambda: True)
  qcfg = QuantizeConfig(
    backend="cache_dit",
    quant_type="svdq_fp8_r32_dq",
    svdq_kwargs={
      "smooth_strategy": "few_shot",
      "fused_mlp": True
    },
  )
  monkeypatch.setattr(ptq, "_resolve_few_shot_smooth_scales", lambda *args, **kwargs: {})
  monkeypatch.setattr(ptq, "_maybe_collect_svdq_garbage", lambda device: None)
  monkeypatch.setattr(ptq, "_log_quantize_summary", lambda *args, **kwargs: None)

  def _fake_layers(module, context, **kwargs):
    return module, ["transformer_blocks.0.ff.net.0.proj"]

  monkeypatch.setattr(ptq, "_quantize_context_layers", _fake_layers)
  controller = ptq.SVDQFewShotRuntimeController(context=_few_shot_context(transformer, qcfg),
                                                quantize_device=torch.device("cpu"))
  controller._finalize_runtime_quantization(transformer)


def test_v2_few_shot_materialization_after_install_keeps_dispatch_and_clean_release(monkeypatch):
  from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_flux_block_forward

  transformer = _FluxStackTransformer().eval()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())
  installer = transformer._cache_dit_v2_installer
  transformer(**_inputs())
  assert installer.installed is True
  original_pre_dispatch = [r.original_forward for r in installer.records]

  _run_real_few_shot_materialize(monkeypatch, transformer)

  for record, original in zip(installer.records, original_pre_dispatch):
    assert record.block.__dict__["forward"] is record.wrapper
    assert record.original_forward.__func__ is fused_w8a8_flux_block_forward
    assert record.block._svdq_fused_mlp_original_forward == original

  coordinator = _coordinator(transformer)
  for _ in range(4):
    transformer(**_inputs())
  assert len(_cached_steps(transformer)) >= 2
  assert coordinator.total_apply_cache_calls > 0
  assert [block.compute_calls for block in transformer.transformer_blocks][-1] == 1

  cache_dit.disable_cache(adapter)
  for block in transformer.transformer_blocks:
    # disable_cache also runs remove_quantization_stats, restoring the clean stock forward.
    assert block.forward.__name__ == "forward"
    assert not hasattr(block, "_svdq_fused_w8a8_patch")
    assert "_cache_dit_v2_installer_ref" not in block.__dict__
    assert "_cache_dit_v2_installer" not in transformer.__dict__
  transformer(**_inputs())
  cache_dit.disable_cache(adapter)


def test_v2_post_install_apply_passes_and_remove_stats_keep_dispatcher():
  from cache_dit.quantization.dispatch import remove_quantization_stats
  from cache_dit.quantization.svdquant.passes import apply_passes

  transformer = _FluxStackTransformer().eval()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())
  installer = transformer._cache_dit_v2_installer
  transformer(**_inputs())
  pre_quant = [r.original_forward for r in installer.records]

  counts = apply_passes(transformer, ["fused_gelu_mlp"])
  assert sum(counts.values()) > 0
  for record in installer.records:
    assert record.block.__dict__["forward"] is record.wrapper

  coordinator = _coordinator(transformer)
  for _ in range(3):
    transformer(**_inputs())
  assert len(_cached_steps(transformer)) >= 2
  assert coordinator.total_apply_cache_calls > 0

  remove_quantization_stats(transformer)
  for record, original in zip(installer.records, pre_quant):
    assert not hasattr(record.block, "_svdq_fused_w8a8_patch")
    assert record.block.__dict__["forward"] is record.wrapper
    assert record.original_forward == original

  before_compute = coordinator.total_compute_calls
  for _ in range(3):
    transformer(**_inputs())
  assert coordinator.total_compute_calls - before_compute < coordinator.total_dispatch_calls
  cache_dit.disable_cache(adapter)
  for block, original in zip(transformer.transformer_blocks, pre_quant):
    assert block.forward == original


def test_v2_nonsanctioned_block_forward_overwrite_in_quantize_fails_fast(monkeypatch):
  import cache_dit.quantization.fp8 as fp8_mod
  from cache_dit import kernels
  from cache_dit.quantization.dispatch import quantize
  from cache_dit.quantization import QuantizeConfig

  # quantize_fp8 is mocked below, so bypass the host _C_ops support probe only.
  monkeypatch.setattr(kernels, "cuda_ext_is_available", lambda: True)
  transformer = _ToyTransformer()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())
  transformer(**_inputs())
  assert transformer._cache_dit_v2_installer.installed is True

  def _bad_backend(module, config, **kwargs):
    module.transformer_blocks[0].forward = lambda hidden_states: hidden_states
    return module

  monkeypatch.setattr(fp8_mod, "quantize_fp8", _bad_backend)
  with pytest.raises(RuntimeError, match="outside cache v2"):
    quantize(transformer, QuantizeConfig(backend="cache_dit", quant_type="float8_per_row"))


def test_v2_quantize_config_before_first_forward_still_allows_top_level_pass():
  from cache_dit.quantization.svdquant.passes import apply_passes

  transformer = _FluxStackTransformer().eval()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())
  installer = transformer._cache_dit_v2_installer
  assert installer.installed is False

  counts = apply_passes(transformer, ["fused_gelu_mlp"])
  assert sum(counts.values()) > 0
  for _ in range(3):
    transformer(**_inputs())
  assert installer.installed is True
  assert len(_cached_steps(transformer)) >= 2
  cache_dit.disable_cache(adapter)
  assert transformer.transformer_blocks[0].forward.__name__ == "forward"


def test_v2_offload_forward_slots_survive_fused_rewrap_and_fail_on_outer_overwrite():
  import types
  from cache_dit.caching.v2.installer import verify_dispatch_wrappers
  from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_flux_block_forward
  from cache_dit.quantization.svdquant.passes import apply_passes

  transformer = _FluxStackTransformer().eval()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())
  installer = transformer._cache_dit_v2_installer
  assert installer.installed is False

  hooked = _install_fake_offload(transformer)
  offload_calls = {"n": 0}
  for block in transformer.transformer_blocks:
    orig_pre = block._hf_hook.pre_forward

    def _counting_pre(module, args, kwargs, _orig=orig_pre):
      offload_calls["n"] += 1
      return _orig(module, args, kwargs)

    block._hf_hook.pre_forward = _counting_pre

  counts = apply_passes(transformer, ["fused_gelu_mlp"])
  assert sum(counts.values()) > 0
  blocks = transformer.transformer_blocks
  assert all(blocks[i].forward is hooked[i] for i in range(len(blocks)))
  assert all("fused" in block._old_forward.__name__ for block in blocks)

  for _ in range(4):
    transformer(**_inputs())
  assert installer.installed is True
  assert all(blocks[i].forward is hooked[i] for i in range(len(blocks)))
  for record in installer.records:
    assert record.attribute == "_old_forward"
    assert record.original_forward.__func__ is fused_w8a8_flux_block_forward
    assert record.block.__dict__["_old_forward"] is record.wrapper
  verify_dispatch_wrappers(transformer)
  assert len(_cached_steps(transformer)) >= 2
  assert offload_calls["n"] > 0

  installer.release()
  assert all(blocks[i].forward is hooked[i] for i in range(len(blocks)))
  cache_dit.disable_cache(adapter)

  second = _FluxStackTransformer().eval()
  adapter2 = _adapter(second)
  cache_dit.enable_cache(adapter2, cache_config=_config())
  _install_fake_offload(second)
  for _ in range(2):
    second(**_inputs())
  inst2 = second._cache_dit_v2_installer
  assert inst2.installed is True
  verify_dispatch_wrappers(second)

  block0 = second.transformer_blocks[0]
  saved_forward = block0.__dict__["forward"]
  block0.forward = lambda *a, **kw: None
  assert block0.__dict__["_old_forward"] is inst2.records[0].wrapper
  with pytest.raises(RuntimeError, match="outside cache v2"):
    verify_dispatch_wrappers(second)
  with pytest.raises(RuntimeError, match="outside cache v2"):
    inst2.replace_block_forward(block0, types.MethodType(block0.__class__.forward, block0))

  block0.forward = saved_forward
  verify_dispatch_wrappers(second)
  block0._old_forward = lambda *a, **kw: None
  with pytest.raises(RuntimeError, match="outside cache v2"):
    verify_dispatch_wrappers(second)
  cache_dit.disable_cache(adapter2)


def test_v2_offload_active_installer_clear_and_disable_restore_old_forward():
  from cache_dit.caching.v2.installer import verify_dispatch_wrappers
  from cache_dit.quantization.dispatch import remove_quantization_stats
  from cache_dit.quantization.svdquant.passes import apply_passes

  transformer = _FluxStackTransformer().eval()
  adapter = _adapter(transformer)
  cache_dit.enable_cache(adapter, cache_config=_config())
  blocks = transformer.transformer_blocks
  originals = [block.forward for block in blocks]
  hooked = _install_fake_offload(transformer)

  transformer(**_inputs())
  installer = transformer._cache_dit_v2_installer
  assert installer.installed is True
  assert all(r.attribute == "_old_forward" for r in installer.records)

  counts = apply_passes(transformer, ["fused_gelu_mlp"])
  assert sum(counts.values()) > 0
  assert all(blocks[i].forward is hooked[i] for i in range(len(blocks)))
  verify_dispatch_wrappers(transformer)

  remove_quantization_stats(transformer)
  for i, record in enumerate(installer.records):
    assert blocks[i].forward is hooked[i]
    assert record.original_forward == originals[i]
    assert record.block.__dict__["_old_forward"] is record.wrapper
    assert not hasattr(blocks[i], "_svdq_fused_w8a8_patch")
  verify_dispatch_wrappers(transformer)

  for _ in range(3):
    transformer(**_inputs())
  assert len(_cached_steps(transformer)) >= 2

  cache_dit.disable_cache(adapter)
  for i, block in enumerate(blocks):
    assert block._old_forward == originals[i]
    assert block.forward is hooked[i]
    assert not hasattr(block, "_svdq_fused_mlp_original_forward")


class _CPLeafLinear(torch.nn.Module):

  def __init__(self, dim=4):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.eye(dim) * 0.5)
    self.bias = torch.nn.Parameter(torch.full((dim, ), 0.01))

  def forward(self, x):
    return x @ self.weight + self.bias


class _CPTinyBlock(torch.nn.Module):

  def __init__(self, dim=4):
    super().__init__()
    self.attn = torch.nn.Module()
    self.attn.to_q = _CPLeafLinear(dim)
    self.attn.to_out = _CPLeafLinear(dim)
    self.ff = _CPLeafLinear(dim)

  def forward(self, hidden_states):
    return self.ff(self.attn.to_out(self.attn.to_q(hidden_states)))


class _CPTinyFlux(torch.nn.Module):

  def __init__(self, num_blocks=2, dim=4):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_CPTinyBlock(dim) for _ in range(num_blocks)])
    self.proj_out = _CPLeafLinear(dim)

  def forward(self, hidden_states, img_ids=None):
    hidden = hidden_states
    for block in self.transformer_blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


class _CPLeafRoot(torch.nn.Module):

  def __init__(self, dim=4):
    super().__init__()
    self.leaf = _CPLeafLinear(dim)

  def forward(self, x):
    return self.leaf(x)


def _cp_config_for_mesh(mesh):
  from cache_dit.distributed.context_parallel.config import _ContextParallelConfig
  config = _ContextParallelConfig(ulysses_degree=2)
  config._mesh = mesh
  config._flattened_mesh = mesh["ring", "ulysses"]._flatten()
  config._uaa_cache = None
  return config


def _flux_cp_plan():
  from cache_dit.distributed.context_parallel.config import (
    _ContextParallelInput,
    _ContextParallelOutput,
  )
  return {
    "": {
      "hidden_states": _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
      "img_ids": _ContextParallelInput(split_dim=0, expected_dims=2, split_output=False),
    },
    "proj_out": _ContextParallelOutput(gather_dim=1, expected_dims=3),
  }


class _SingleRankCPMesh:

  def __enter__(self):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    self._created = not dist.is_initialized()
    if self._created:
      dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    self._mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("ring", "ulysses"))
    return self._mesh

  def __exit__(self, exc_type, exc, tb):
    import torch.distributed as dist
    if self._created and dist.is_initialized():
      dist.destroy_process_group()
    return False


def _spy_cp_sharding(monkeypatch, events, counts):
  from cache_dit.distributed.context_parallel.sharding import _EquipartitionSharder

  orig_shard = _EquipartitionSharder.shard
  orig_unshard = _EquipartitionSharder.unshard

  def shard(cls, tensor, dim, mesh):
    counts["split"] += 1
    events.append("cp_split:d%d" % dim)
    return orig_shard(tensor, dim, mesh)

  def unshard(cls, tensor, dim, mesh):
    counts["gather"] += 1
    events.append("cp_gather:d%d" % dim)
    return orig_unshard(tensor, dim, mesh)

  monkeypatch.setattr(_EquipartitionSharder, "shard", classmethod(shard))
  monkeypatch.setattr(_EquipartitionSharder, "unshard", classmethod(unshard))


def _spy_layerwise_hooks(monkeypatch, events, counts):
  from cache_dit.offload.layerwise import LayerwiseOffloadHandle

  orig_target_pre = LayerwiseOffloadHandle._target_pre_forward
  orig_target_post = LayerwiseOffloadHandle._target_post_forward
  orig_root_pre = LayerwiseOffloadHandle._root_pre_forward
  orig_root_post = LayerwiseOffloadHandle._root_post_forward

  def target_pre(self, target, *args, **kwargs):
    counts["lw_target_pre"] += 1
    events.append("lw_pre:%s" % target.name)
    return orig_target_pre(self, target, *args, **kwargs)

  def target_post(self, target, *args, **kwargs):
    counts["lw_target_post"] += 1
    events.append("lw_post:%s" % target.name)
    return orig_target_post(self, target, *args, **kwargs)

  def root_pre(self, *args, **kwargs):
    counts["lw_root_pre"] += 1
    events.append("lw_root_pre")
    return orig_root_pre(self, *args, **kwargs)

  def root_post(self, *args, **kwargs):
    counts["lw_root_post"] += 1
    events.append("lw_root_post")
    return orig_root_post(self, *args, **kwargs)

  monkeypatch.setattr(LayerwiseOffloadHandle, "_target_pre_forward", target_pre)
  monkeypatch.setattr(LayerwiseOffloadHandle, "_target_post_forward", target_post)
  monkeypatch.setattr(LayerwiseOffloadHandle, "_root_pre_forward", root_pre)
  monkeypatch.setattr(LayerwiseOffloadHandle, "_root_post_forward", root_post)


def _new_cp_counts():
  return {
    "split": 0,
    "gather": 0,
    "lw_target_pre": 0,
    "lw_target_post": 0,
    "lw_root_pre": 0,
    "lw_root_post": 0,
  }


def test_cp_hooks_compose_with_layerwise_offload_hooks(monkeypatch):
  """Production CP HookRegistry and layerwise offload hooks coexist and clean up on CPU."""
  from cache_dit.offload.layerwise import layerwise_offload, remove_layerwise_offload
  from cache_dit.distributed.context_parallel.sharding import (
    _apply_context_parallel,
    _remove_context_parallel,
  )

  x = torch.linspace(-1.0, 1.0, 2 * 3 * 4).reshape(2, 3, 4)
  img_ids = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
  with _SingleRankCPMesh() as mesh:
    config = _cp_config_for_mesh(mesh)
    for reverse_order in (False, True):
      with monkeypatch.context() as mp:
        events = []
        counts = _new_cp_counts()
        torch.manual_seed(0)
        model = _CPTinyFlux().eval()
        with torch.no_grad():
          reference = model(x, img_ids=img_ids).clone()
        _spy_cp_sharding(mp, events, counts)
        _spy_layerwise_hooks(mp, events, counts)
        plan = _flux_cp_plan()
        if reverse_order:
          handle = layerwise_offload(model,
                                     onload_device="cpu",
                                     offload_device="cpu",
                                     eager_offload=False)
          _apply_context_parallel(model, config, plan)
        else:
          _apply_context_parallel(model, config, plan)
          handle = layerwise_offload(model,
                                     onload_device="cpu",
                                     offload_device="cpu",
                                     eager_offload=False)
        num_targets = len(handle.targets)
        assert num_targets == 7
        with torch.no_grad():
          output = model(x, img_ids=img_ids)
        assert torch.equal(output, reference)
        assert counts["split"] == 2
        assert counts["gather"] == 1
        assert counts["lw_target_pre"] == num_targets
        assert counts["lw_target_post"] == num_targets
        assert counts["lw_root_pre"] == 1
        assert counts["lw_root_post"] == 1
        assert events[0] == "lw_root_pre"
        assert events[1:3] == ["cp_split:d1", "cp_split:d0"]
        gather_index = events.index("cp_gather:d1")
        assert gather_index < events.index("lw_post:proj_out")
        assert events.index("lw_post:proj_out") < events.index("lw_root_post")
        remove_layerwise_offload(model)
        assert not hasattr(model, "_cache_dit_layerwise_offload_handles")
        assert not hasattr(model, "_hf_hook")
        remaining_torch_hooks = sum(
          len(module._forward_pre_hooks) + len(module._forward_hooks) for module in model.modules())
        assert remaining_torch_hooks == 0
        _remove_context_parallel(model, plan)
        assert model.forward.__func__ is type(model).forward
        assert model.proj_out.forward.__func__ is type(model.proj_out).forward
        with torch.no_grad():
          assert torch.equal(model(x, img_ids=img_ids), reference)


def test_cp_and_layerwise_hooks_stack_on_same_leaf_module(monkeypatch):
  """CP split/gather hooks on a leaf keep layerwise pre/post order and single split/gather."""
  from cache_dit.offload.layerwise import layerwise_offload, remove_layerwise_offload
  from cache_dit.distributed.context_parallel.config import (
    _ContextParallelInput,
    _ContextParallelOutput,
  )
  from cache_dit.distributed.context_parallel.sharding import (
    _apply_context_parallel,
    _remove_context_parallel,
  )

  events = []
  counts = _new_cp_counts()
  torch.manual_seed(0)
  model = _CPLeafRoot().eval()
  x = torch.linspace(-1.0, 1.0, 2 * 3 * 4).reshape(2, 3, 4)
  with torch.no_grad():
    reference = model(x).clone()
  with _SingleRankCPMesh() as mesh:
    plan = {
      "leaf": [
        {
          "x": _ContextParallelInput(split_dim=1, expected_dims=3)
        },
        _ContextParallelOutput(gather_dim=1, expected_dims=3),
      ],
    }
    _spy_cp_sharding(monkeypatch, events, counts)
    _spy_layerwise_hooks(monkeypatch, events, counts)
    _apply_context_parallel(model, _cp_config_for_mesh(mesh), plan)
    handle = layerwise_offload(model,
                               onload_device="cpu",
                               offload_device="cpu",
                               eager_offload=False)
    assert [target.name for target in handle.targets] == ["leaf"]
    with torch.no_grad():
      output = model(x)
    assert torch.equal(output, reference)
    assert counts["split"] == 1
    assert counts["gather"] == 1
    assert counts["lw_target_pre"] == 1
    assert counts["lw_target_post"] == 1
    assert counts["lw_root_pre"] == 1
    assert counts["lw_root_post"] == 1
    assert events == [
      "lw_root_pre",
      "lw_pre:leaf",
      "cp_split:d1",
      "cp_gather:d1",
      "lw_post:leaf",
      "lw_root_post",
    ]
    remove_layerwise_offload(model)
    _remove_context_parallel(model, plan)
    with torch.no_grad():
      assert torch.equal(model(x), reference)


def test_cp_hooks_compose_with_accelerate_cpu_offload(monkeypatch):
  """CP HookRegistry chains with accelerate CpuOffload in both install orders and cleans LIFO."""
  pytest.importorskip("accelerate")
  import accelerate.hooks as accel_hooks
  from accelerate.big_modeling import cpu_offload_with_hook
  from cache_dit.distributed.context_parallel.sharding import (
    _apply_context_parallel,
    _remove_context_parallel,
  )

  x = torch.linspace(-1.0, 1.0, 2 * 3 * 4).reshape(2, 3, 4)
  img_ids = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
  with _SingleRankCPMesh() as mesh:
    config = _cp_config_for_mesh(mesh)
    for cp_first in (True, False):
      with monkeypatch.context() as mp:
        events = []
        counts = {"split": 0, "gather": 0}
        torch.manual_seed(0)
        model = _CPTinyFlux().eval()
        with torch.no_grad():
          reference = model(x, img_ids=img_ids).clone()
        plan = _flux_cp_plan()
        _spy_cp_sharding(mp, events, counts)
        if cp_first:
          _apply_context_parallel(model, config, plan)
          cp_forward = model.forward
          model, _ = cpu_offload_with_hook(model, execution_device=torch.device("cpu"))
          accel_forward = model.forward
        else:
          model, _ = cpu_offload_with_hook(model, execution_device=torch.device("cpu"))
          accel_forward = model.forward
          _apply_context_parallel(model, config, plan)
          cp_forward = model.forward
        hook = model._hf_hook
        pre_calls = {"n": 0}
        orig_pre = hook.pre_forward

        def pre(module, *args, **kwargs):
          pre_calls["n"] += 1
          events.append("accel_pre")
          return orig_pre(module, *args, **kwargs)

        hook.pre_forward = pre
        with torch.no_grad():
          output = model(x, img_ids=img_ids)
        assert torch.equal(output, reference)
        assert pre_calls["n"] == 1
        assert counts["split"] == 2
        assert counts["gather"] == 1
        if cp_first:
          assert model._old_forward is cp_forward
          assert events[0] == "accel_pre"
          assert events.index("accel_pre") < events.index("cp_split:d1")
          assert events.index("cp_split:d1") < events.index("cp_gather:d1")
        else:
          assert events[0] == "cp_split:d1"
          assert events.index("cp_split:d0") < events.index("accel_pre")
          assert events.index("accel_pre") < events.index("cp_gather:d1")
        if cp_first:
          accel_hooks.remove_hook_from_module(model)
          assert model.forward is cp_forward
          _remove_context_parallel(model, plan)
        else:
          _remove_context_parallel(model, plan)
          assert model.forward is accel_forward
          accel_hooks.remove_hook_from_module(model)
        assert model.forward.__func__ is type(model).forward
        with torch.no_grad():
          assert torch.equal(model(x, img_ids=img_ids), reference)


def test_cp_config_is_not_treated_as_tensor_parallel_by_diffusers():
  """Diffusers ParallelConfig duck-typing and TP guard stay correct for CP and hybrid CP+TP."""
  from diffusers import DiffusionPipeline
  from diffusers.hooks.tensor_parallel import _is_tensor_parallel, _raise_if_tensor_parallel
  from cache_dit.distributed.context_parallel.config import _ContextParallelConfig
  from cache_dit.distributed.config import ParallelismConfig

  class _PipeView:

    def __init__(self, *components):
      self.components = {"component_%d" % index: module for index, module in enumerate(components)}

  cp_module = torch.nn.Linear(2, 2)
  cp_config = _ContextParallelConfig(ulysses_degree=2)
  cp_module._parallel_config = cp_config
  assert cp_config.context_parallel_config is cp_config
  assert cp_config.tensor_parallel_config is None
  assert _is_tensor_parallel(cp_module) is False
  _raise_if_tensor_parallel(cp_module, "be CPU-offloaded (model or sequential)", "reason")
  DiffusionPipeline._maybe_raise_error_if_tensor_parallel_active(_PipeView(cp_module))

  hybrid_config = _ContextParallelConfig(ulysses_degree=2)
  hybrid_config.mark_tensor_parallel_active(ParallelismConfig(tp_size=2))
  hybrid_module = torch.nn.Linear(2, 2)
  hybrid_module._parallel_config = hybrid_config
  assert hybrid_config.tensor_parallel_config is not None
  assert hybrid_config.context_parallel_config is hybrid_config
  assert _is_tensor_parallel(hybrid_module) is True
  with pytest.raises(ValueError, match="sharded with tensor parallelism"):
    _raise_if_tensor_parallel(hybrid_module, "be CPU-offloaded (model or sequential)", "reason")
  with pytest.raises(ValueError, match="sharded with tensor parallelism"):
    DiffusionPipeline._maybe_raise_error_if_tensor_parallel_active(
      _PipeView(cp_module, hybrid_module))


def test_parallelize_transformer_marks_hybrid_tp_on_cp_config(monkeypatch):
  """Real parallelize_transformer records TP on CP config only for hybrid CP + TP."""
  from diffusers.hooks.tensor_parallel import _is_tensor_parallel, _raise_if_tensor_parallel
  from cache_dit.distributed.backend import ParallelismBackend
  from cache_dit.distributed.context_parallel.config import _ContextParallelConfig
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers import dispatch as transformer_dispatch

  def _fake_cp_parallelize(transformer, parallelism_config):
    transformer._parallel_config = _ContextParallelConfig(
      ulysses_degree=parallelism_config.ulysses_size)
    return transformer

  monkeypatch.setattr(transformer_dispatch, "_parallelize_transformer_cp", _fake_cp_parallelize)
  monkeypatch.setattr(
    transformer_dispatch,
    "_parallelize_transformer_tp",
    lambda transformer, parallelism_config, *, tp_apply=None: transformer,
  )

  hybrid_config = ParallelismConfig(tp_size=2)
  hybrid_config.ulysses_size = 2
  hybrid_config.backend = ParallelismBackend.NATIVE_HYBRID
  assert hybrid_config.tp_enabled() and hybrid_config.cp_enabled()
  hybrid_module = torch.nn.Linear(2, 2)
  result = transformer_dispatch.parallelize_transformer(hybrid_module, hybrid_config)
  assert result is hybrid_module
  assert isinstance(hybrid_module._parallel_config, _ContextParallelConfig)
  assert hybrid_module._parallel_config.tensor_parallel_config is hybrid_config
  assert _is_tensor_parallel(hybrid_module) is True
  with pytest.raises(ValueError, match="sharded with tensor parallelism"):
    _raise_if_tensor_parallel(hybrid_module, "be CPU-offloaded (model or sequential)", "reason")

  pure_cp_config = ParallelismConfig(ulysses_size=2)
  assert pure_cp_config.cp_enabled() and not pure_cp_config.tp_enabled()
  pure_module = torch.nn.Linear(2, 2)
  transformer_dispatch.parallelize_transformer(pure_module, pure_cp_config)
  assert isinstance(pure_module._parallel_config, _ContextParallelConfig)
  assert pure_module._parallel_config.tensor_parallel_config is None
  assert _is_tensor_parallel(pure_module) is False


class _ApReportBlock(torch.nn.Module):

  def __init__(self, dim=8):
    super().__init__()
    self.attn = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
      setattr(self.attn, name, torch.nn.Linear(dim, dim, bias=(name == "to_q")))
    self.ff = torch.nn.Module()
    self.ff.net = torch.nn.ModuleList([
      torch.nn.GELU(approximate="tanh"),
      torch.nn.Identity(),
      torch.nn.Linear(dim * 2, dim),
    ])
    self.ff.net[0].proj = torch.nn.Linear(dim, dim * 2)

  def forward(self, hidden):
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    attn = self.attn.to_out(attn)
    ff = self.ff.net[2](self.ff.net[0](self.ff.net[0].proj(hidden)))
    return hidden + attn + ff


class _ApReportModel(torch.nn.Module):

  def __init__(self, dim=8):
    super().__init__()
    self.blocks = torch.nn.ModuleList([_ApReportBlock(dim), _ApReportBlock(dim)])
    self.proj_out = torch.nn.Linear(dim, dim, bias=False)

  def forward(self, hidden):
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


class _ApReportFakeLinear(torch.nn.Module):

  def __init__(self, linear, tag):
    super().__init__()
    self.tag = tag
    self.weight = torch.nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
    self.bias = (None if linear.bias is None else torch.nn.Parameter(linear.bias.detach().clone(),
                                                                     requires_grad=False))

  def forward(self, hidden, activation=None):
    del activation
    return torch.nn.functional.linear(hidden, self.weight, self.bias)


def _ap_report_toy(seed=31):
  torch.manual_seed(seed)
  model = _ApReportModel().to(torch.bfloat16).eval()
  return model, torch.randn(4, 8, dtype=torch.bfloat16)


def _ap_report_install(monkeypatch):
  import cache_dit.quantization.precision_plan as precision_plan
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp8 import linear as fp8_linear

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    return _ApReportFakeLinear(linear, "fp4")

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    return _ApReportFakeLinear(linear, "fp8:" + mode)

  monkeypatch.setattr(NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(fp8_linear.QW8A8Linear, "from_linear", _fp8)


def _ap_report_generate(monkeypatch):
  import json
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.dispatch import quantize

  _ap_report_install(monkeypatch)
  model, inputs = _ap_report_toy()
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "float8_per_row",
                            "budget_ratio": 0.5,
                          })
  quantize(model, config)
  with torch.no_grad():
    output = model(inputs).clone()
  plan = json.loads(json.dumps(model._auto_precision_plan))
  return plan, output


def _ap_report_replay_config(path):
  from cache_dit.quantization import QuantizeConfig

  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        auto_precision={
                          "policy": "replay",
                          "plan_path": "unused.json" if path is None else str(path),
                        })


def _ap_report_validation_config(plan):
  from cache_dit.quantization import QuantizeConfig

  report = plan.get("report")
  excludes = None
  if isinstance(report, dict) and isinstance(report.get("exclude_layers"), list):
    excludes = list(report["exclude_layers"])
  return QuantizeConfig(backend="cache_dit",
                        quant_type=plan["low_quant_type"],
                        regional_quantize=False,
                        exclude_layers=excludes)


def _ap_report_snapshot(model):
  return {
    "state": {
      name: value.detach().clone()
      for name, value in model.state_dict().items()
    },
    "types": {
      name: type(module).__name__
      for name, module in model.named_modules()
    },
    "flags": (hasattr(model, "_auto_precision_plan"), hasattr(model, "_auto_precision_result"),
              hasattr(model, "_is_quantized")),
  }


def _ap_report_assert_unchanged(model, snapshot):
  assert {
    name: type(module).__name__
    for name, module in model.named_modules()
  } == snapshot["types"]
  assert (hasattr(model, "_auto_precision_plan"), hasattr(model, "_auto_precision_result"),
          hasattr(model, "_is_quantized")) == snapshot["flags"]
  assert all(
    torch.equal(value, snapshot["state"][name]) for name, value in model.state_dict().items())


def test_auto_precision_plan_report_roundtrip_and_minimal_reports(monkeypatch, tmp_path):
  """A generated fixed_role plan replays with its report, and minimal reports stay valid."""

  import copy
  import cache_dit
  from cache_dit.quantization.auto_precision_plan import (
    dump_auto_precision_plan,
    load_auto_precision_plan,
    validate_auto_precision_plan,
    validate_auto_precision_plan_snapshot,
  )
  from cache_dit.quantization.auto_precision_replay import prepare_auto_precision_replay

  plan, expected = _ap_report_generate(monkeypatch)
  assert plan["report"]["high_layers"] == plan["high_layers"]
  assert plan["report"]["groups"]

  for form, variant in (
    ("embedded", plan),
    ("empty", {
      **copy.deepcopy(plan), "report": {}
    }),
    ("absent", {
      k: v
      for k, v in copy.deepcopy(plan).items() if k != "report"
    }),
    ("partial-policy", {
      **copy.deepcopy(plan), "report": {
        "policy": "observer"
      }
    }),
    ("partial-ratio", {
      **copy.deepcopy(plan), "report": {
        "budget_ratio": 0.2
      }
    }),
  ):
    target, inputs = _ap_report_toy()
    config = _ap_report_validation_config(variant)
    assert validate_auto_precision_plan(target, config, variant) == variant
    validate_auto_precision_plan_snapshot(target, config, variant)
    assert prepare_auto_precision_replay(target, _ap_report_replay_config(None),
                                         plan=variant) == variant
    path = tmp_path / ("plan_%s.json" % form)
    dump_auto_precision_plan(path, variant)
    assert load_auto_precision_plan(path) == variant
    replay, _ = _ap_report_toy()
    cache_dit.quantize(replay, _ap_report_replay_config(path))
    assert set(replay._auto_precision_result["high_layers"]) == set(plan["high_layers"])
    assert set(replay._auto_precision_result["low_layers"]) == set(plan["low_layers"])
    with torch.no_grad():
      assert torch.equal(replay(inputs), expected)


@pytest.mark.parametrize(
  "case",
  [
    pytest.param(
      ("high_quant_type", lambda r: r.__setitem__("high_quant_type", "nvfp4_weight_only"),
       "does not match the high precision type"),
      id="high_quant_type"),
    pytest.param(("low_quant_type", lambda r: r.__setitem__("low_quant_type", "float8_per_block"),
                  "report low_quant_type"),
                 id="low_quant_type"),
    pytest.param(("high_layers", lambda r: r["high_layers"].__setitem__("ghost", "float8_per_row"),
                  "high/low layer maps"),
                 id="high_layers"),
    pytest.param(("low_layers", lambda r: r["low_layers"].__setitem__("ghost", "nvfp4"),
                  "high/low layer maps"),
                 id="low_layers"),
    pytest.param(("budget_params", lambda r: r.__setitem__("budget_params", r["budget_params"] + 1),
                  "budget_params does not match"),
                 id="budget_params"),
    pytest.param(
      ("selected_params", lambda r: r.__setitem__("selected_params", r["selected_params"] + 1),
       "selected_params does not match"),
      id="selected_params"),
    pytest.param(("total_params", lambda r: r.__setitem__("total_params", r["total_params"] + 1),
                  "total_params does not match"),
                 id="total_params"),
    pytest.param(
      ("eligible_params", lambda r: r.__setitem__("eligible_params", r["eligible_params"] + 1),
       "eligible_params does not match"),
      id="eligible_params"),
    pytest.param(("selected_flip",
                  lambda r: r["groups"][0].__setitem__("selected", not r["groups"][0]["selected"]),
                  "selected does not match the exact plan"),
                 id="selected_flip"),
    pytest.param(("ghost_group", lambda r: r["groups"][0]["layer_names"].append("ghost.layer"),
                  "non-plan layers"),
                 id="ghost_group"),
    pytest.param(("duplicate_group",
                  lambda r: r["groups"][1]["layer_names"].append(r["groups"][0]["layer_names"][0]),
                  "repeats layers"),
                 id="duplicate_group"),
    pytest.param(("exclude_text", lambda r: r.__setitem__("exclude_layers", "bogus"),
                  "exclude_layers must be a list of"),
                 id="exclude_text"),
    pytest.param(("policy_unknown", lambda r: r.__setitem__("policy", "bogus"),
                  "report policy must be one of"),
                 id="policy_unknown"),
    pytest.param(
      ("group_num_params",
       lambda r: r["groups"][0].__setitem__("num_params", r["groups"][0]["num_params"] + 1),
       "does not match its plan layers"),
      id="group_num_params"),
    pytest.param(
      ("allocator", lambda r: r.__setitem__("allocator", "density"), "report allocator for a"),
      id="allocator"),
    pytest.param(
      ("gradient_policy", lambda r: r.__setitem__("policy", "gradient"), "bounded gradient schema"),
      id="gradient_policy"),
    pytest.param(
      ("gradient_key", lambda r: r.__setitem__("gradient", {}), "bounded gradient schema"),
      id="gradient_key"),
  ],
)
def test_auto_precision_tampered_report_rejected_on_every_replay_path(monkeypatch, tmp_path, case):
  """A tampered embedded report never reaches replay, binding, snapshot or module mutation."""

  import copy
  import cache_dit
  from cache_dit.quantization.auto_precision import _validate_plan_report_for_replay
  from cache_dit.quantization.auto_precision_plan import (
    dump_auto_precision_plan,
    validate_auto_precision_plan,
    validate_auto_precision_plan_snapshot,
  )
  from cache_dit.quantization.auto_precision_replay import (
    execute_auto_precision_plan,
    prepare_auto_precision_replay,
    replay_auto_precision,
  )

  name, mutate, match = case
  plan, _ = _ap_report_generate(monkeypatch)
  tampered = copy.deepcopy(plan)
  mutate(tampered["report"])
  assert tampered != plan

  with pytest.raises(ValueError, match=match):
    _validate_plan_report_for_replay(tampered)
  target, _ = _ap_report_toy()
  snapshot = _ap_report_snapshot(target)
  config = _ap_report_validation_config(tampered)
  with pytest.raises(ValueError, match=match):
    validate_auto_precision_plan(target, config, tampered)
  with pytest.raises(ValueError, match=match):
    validate_auto_precision_plan_snapshot(target, config, tampered)
  with pytest.raises(ValueError, match=match):
    prepare_auto_precision_replay(target, _ap_report_replay_config(None), plan=tampered)
  with pytest.raises(ValueError, match=match):
    execute_auto_precision_plan(target, _ap_report_replay_config(None), tampered)
  _ap_report_assert_unchanged(target, snapshot)

  path = tmp_path / ("tampered_%s.json" % name)
  dump_auto_precision_plan(path, tampered)
  target, _ = _ap_report_toy()
  snapshot = _ap_report_snapshot(target)
  with pytest.raises(ValueError, match=match):
    replay_auto_precision(target, _ap_report_replay_config(path))
  with pytest.raises(ValueError, match=match):
    cache_dit.quantize(target, _ap_report_replay_config(path))
  _ap_report_assert_unchanged(target, snapshot)


def _qk04_round_up(size, multiple):
  return ((size + multiple - 1) // multiple) * multiple


def _qk04_nvfp4_layer(weight):
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.packing import _pack_four_over_six

  out_features, in_features = weight.shape
  module = NVFP4Linear(in_features, out_features, bias=False, device=weight.device)
  padded = torch.nn.functional.pad(weight.to(torch.bfloat16),
                                   (0, module.quantized_in_features - in_features, 0,
                                    module.quantized_out_features - out_features))
  qweight, wscales, wglobal = _pack_four_over_six(padded)
  with torch.no_grad():
    module.qweight.copy_(qweight)
    module.wscales.copy_(wscales)
    module.wglobal_scales.copy_(wglobal)
  module._is_inner_quantized = True
  module.mark_native_buffers_ready()
  return module


def _qk04_fp8_layer(weight, *, mode="per_row"):
  from cache_dit.kernels.fp8 import fp8_quantize_torch
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  out_features, in_features = weight.shape
  module = QW8A8Linear(in_features, out_features, mode=mode, bias=False, device=weight.device)
  padded = torch.nn.functional.pad(weight.to(torch.bfloat16),
                                   (0, module.quantized_in_features - in_features, 0,
                                    module.quantized_out_features - out_features))
  qweight, wscales = fp8_quantize_torch(padded, mode=mode, is_weight=True)
  with torch.no_grad():
    module.qweight.copy_(qweight)
    module.wscales.copy_(wscales)
  module._is_inner_quantized = True
  module.mark_native_buffers_ready()
  return module


def _qk04_wrap_native(root, path, mode, rank):
  from cache_dit.distributed.tensor_parallel import (ActivationLayout, ColumnParallelLinear,
                                                     LinearShardSpec, RowParallelLinear)
  from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds

  dense = getattr(root, path)
  weight = dense.weight.detach()
  runtime = SimpleNamespace(tp_size=2, tp_rank=rank, tp_group=None)
  if mode == "colwise":
    start, length = local_chunk_bounds(weight.shape[0], 2, rank)
    local_w = weight[start:start + length].contiguous()
    inner = torch.nn.Linear(local_w.shape[1], local_w.shape[0], bias=False, dtype=torch.bfloat16)
    inner.weight = torch.nn.Parameter(local_w, requires_grad=False)
    wrapper = ColumnParallelLinear(
      inner, runtime,
      LinearShardSpec(mode="colwise",
                      full_in_features=weight.shape[1],
                      full_out_features=weight.shape[0]),
      ActivationLayout("replicate", "shard_last"))
  else:
    start, length = local_chunk_bounds(weight.shape[1], 2, rank)
    local_w = weight[:, start:start + length].contiguous()
    inner = torch.nn.Linear(local_w.shape[1], local_w.shape[0], bias=False, dtype=torch.bfloat16)
    inner.weight = torch.nn.Parameter(local_w, requires_grad=False)
    wrapper = RowParallelLinear(
      inner, runtime,
      LinearShardSpec(mode="rowwise",
                      full_in_features=weight.shape[1],
                      full_out_features=weight.shape[0]),
      ActivationLayout("shard_last", "replicate"))
  wrapper._cache_dit_native_kind = dense._cache_dit_native_kind
  wrapper._cache_dit_native_mode = dense._cache_dit_native_mode
  setattr(root, path, wrapper)
  return root


def _qk04_ref_nvfp4(global_layer, mode, rank):
  from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds
  from cache_dit.quantization.fp4.linear import _scale_shape
  from cache_dit.quantization.svdquant.packing import swizzle_fp4_scales
  from cache_dit.quantization.svdquant.packing import unswizzle_fp4_scales

  out_features = global_layer.out_features
  in_features = global_layer.in_features
  n_pad = global_layer.quantized_out_features
  k_pad = global_layer.quantized_in_features
  groups = k_pad // 16
  row_major = unswizzle_fp4_scales(global_layer.wscales.contiguous().view(torch.uint8).reshape(-1),
                                   n_pad, groups).view(torch.uint8)
  q_bytes = global_layer.qweight.contiguous().view(torch.uint8)
  if mode == "colwise":
    out_start, out_len = local_chunk_bounds(out_features, 2, rank)
    in_start, in_len = 0, in_features
  else:
    out_start, out_len = 0, out_features
    in_start, in_len = local_chunk_bounds(in_features, 2, rank)
  local_out = _qk04_round_up(out_len, 128)
  local_in = _qk04_round_up(in_len, 256)
  groups_local = local_in // 16
  scales = torch.zeros((local_out, groups_local), dtype=torch.uint8)
  copy_groups = min(groups_local, groups - in_start // 16)
  scales[:out_len, :copy_groups] = row_major[out_start:out_start + out_len,
                                             in_start // 16:in_start // 16 + copy_groups]
  local_wscales = swizzle_fp4_scales(scales.view(torch.float8_e4m3fn)).view(
    torch.float8_e4m3fn).reshape(_scale_shape(local_out, local_in))
  local_q = torch.zeros((local_out, local_in // 2), dtype=torch.uint8)
  copy_bytes = min((in_len + 1) // 2, local_in // 2, q_bytes.shape[1] - in_start // 2)
  local_q[:out_len, :copy_bytes] = q_bytes[out_start:out_start + out_len,
                                           in_start // 2:in_start // 2 + copy_bytes]
  local_global = torch.zeros((local_out, ), dtype=torch.float32)
  local_global[:out_len] = global_layer.wglobal_scales[out_start:out_start + out_len]
  return local_q.view(torch.float4_e2m1fn_x2), local_wscales, local_global


def _qk04_ref_fp8(global_layer, mode, rank):
  from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds

  out_features = global_layer.out_features
  in_features = global_layer.in_features
  if mode == "colwise":
    out_start, out_len = local_chunk_bounds(out_features, 2, rank)
    in_start, in_len = 0, in_features
  else:
    out_start, out_len = 0, out_features
    in_start, in_len = local_chunk_bounds(in_features, 2, rank)
  if global_layer.mode == "per_block":
    n_multiple = k_multiple = 128
  else:
    n_multiple, k_multiple = 8, 16
  local_out = _qk04_round_up(out_len, n_multiple)
  local_in = _qk04_round_up(in_len, k_multiple)
  local_q = torch.zeros((local_out, local_in), dtype=torch.float8_e4m3fn)
  local_q[:out_len, :in_len] = global_layer.qweight[out_start:out_start + out_len,
                                                    in_start:in_start + in_len]
  if global_layer.mode == "per_tensor":
    local_scales = global_layer.wscales.reshape(1).clone()
  else:
    local_scales = torch.zeros((local_out, ), dtype=torch.float32)
    local_scales[:out_len] = global_layer.wscales[out_start:out_start + out_len]
  return local_q, local_scales


def test_qk04_nvfp4_packed_tp_shard_matches_global_slice() -> None:
  import cache_dit.quantization.shard as shard_mod
  from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds
  from cache_dit.quantization.fp4.packing import _pack_four_over_six

  weight = torch.randn((128, 512),
                       generator=torch.Generator().manual_seed(101),
                       dtype=torch.bfloat16)
  weight[:, :256] *= 10.0
  weight[:, 256:] *= 0.1
  layer = _qk04_nvfp4_layer(weight)
  global_dense = layer.dequantize_weight()
  for mode in ("colwise", "rowwise"):
    for rank in (0, 1):
      root = torch.nn.Module()
      root.proj = layer
      assert shard_mod.dequantize_native_weights(root) == 1
      root = _qk04_wrap_native(root, "proj", mode, rank)
      assert shard_mod.requantize_native_shards(root) == 1
      local = root.proj.linear
      ref_q, ref_ws, ref_gw = _qk04_ref_nvfp4(layer, mode, rank)
      assert torch.equal(local.qweight.view(torch.uint8), ref_q.view(torch.uint8))
      assert torch.equal(local.wscales.view(torch.uint8), ref_ws.view(torch.uint8))
      assert torch.equal(local.wglobal_scales, ref_gw)
      if mode == "colwise":
        start, length = local_chunk_bounds(weight.shape[0], 2, rank)
        assert torch.equal(local.dequantize_weight(), global_dense[start:start + length])
      else:
        start, length = local_chunk_bounds(weight.shape[1], 2, rank)
        assert torch.equal(local.dequantize_weight(), global_dense[:, start:start + length])
  start, length = local_chunk_bounds(weight.shape[1], 2, 1)
  old_q, old_ws, old_gw = _pack_four_over_six(global_dense[:, start:start + length].contiguous())
  _ref_q, _ref_ws, ref_gw = _qk04_ref_nvfp4(layer, "rowwise", 1)
  assert not torch.equal(old_gw[:length], ref_gw[:length])


def test_qk04_fp8_packed_tp_shard_matches_global_slice() -> None:
  import cache_dit.quantization.shard as shard_mod
  from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds
  from cache_dit.kernels.fp8 import fp8_quantize_torch

  weight = torch.randn((128, 512),
                       generator=torch.Generator().manual_seed(103),
                       dtype=torch.bfloat16)
  weight[:, :256] *= 10.0
  weight[:, 256:] *= 0.1
  layer = _qk04_fp8_layer(weight, mode="per_row")
  global_dense = layer.dequantize_weight()
  for rank in (0, 1):
    root = torch.nn.Module()
    root.proj = layer
    assert shard_mod.dequantize_native_weights(root) == 1
    root = _qk04_wrap_native(root, "proj", "rowwise", rank)
    assert shard_mod.requantize_native_shards(root) == 1
    local = root.proj.linear
    ref_q, ref_ws = _qk04_ref_fp8(layer, "rowwise", rank)
    assert torch.equal(local.qweight, ref_q)
    assert torch.equal(local.wscales, ref_ws)
    start, length = local_chunk_bounds(weight.shape[1], 2, rank)
    assert torch.equal(local.dequantize_weight(), global_dense[:, start:start + length])
  start, length = local_chunk_bounds(weight.shape[1], 2, 1)
  old_q, old_s = fp8_quantize_torch(global_dense[:, start:start + length].to(torch.bfloat16),
                                    mode="per_row",
                                    is_weight=True)
  _ref_q, ref_ws = _qk04_ref_fp8(layer, "rowwise", 1)
  assert not torch.equal(old_s[:weight.shape[0]], ref_ws[:weight.shape[0]])

  rows = torch.randn((128, 512), generator=torch.Generator().manual_seed(107), dtype=torch.bfloat16)
  rows[:64] *= 10.0
  rows[64:] *= 0.1
  per_tensor = _qk04_fp8_layer(rows, mode="per_tensor")
  root = torch.nn.Module()
  root.proj = per_tensor
  assert shard_mod.dequantize_native_weights(root) == 1
  root = _qk04_wrap_native(root, "proj", "colwise", 1)
  assert shard_mod.requantize_native_shards(root) == 1
  local = root.proj.linear
  assert torch.equal(local.wscales, per_tensor.wscales.reshape(1))
  start, length = local_chunk_bounds(rows.shape[0], 2, 1)
  old_q, old_s = fp8_quantize_torch(per_tensor.dequantize_weight()[start:start + length].to(
    torch.bfloat16),
                                    mode="per_tensor",
                                    is_weight=True)
  assert not torch.equal(old_s, per_tensor.wscales.reshape(1))


def test_qk04_packed_slice_fallback_warns_and_keeps_old_path(monkeypatch) -> None:
  import cache_dit.quantization.fp4.linear as fp4_linear_mod
  import cache_dit.quantization.fp8.linear as fp8_linear_mod
  import cache_dit.quantization.native_shard as native_shard_mod
  import cache_dit.quantization.shard as shard_mod
  from cache_dit.kernels.fp8 import fp8_quantize_torch
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.packing import _pack_four_over_six
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  monkeypatch.setattr(fp4_linear_mod,
                      "pack_nvfp4_weight",
                      lambda weight, weight_scale_search="rtn": _pack_four_over_six(weight))
  monkeypatch.setattr(fp8_linear_mod, "fp8_quantize", fp8_quantize_torch)
  fp4_orig = NVFP4Linear.from_linear.__func__

  def _fp4_cpu(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    if quantize_device is None:
      quantize_device = linear.weight.device
    return fp4_orig(cls,
                    linear,
                    quantize_device=quantize_device,
                    weight_scale_search=weight_scale_search)

  fp8_orig = QW8A8Linear.from_linear.__func__

  def _fp8_cpu(cls, linear, mode, *, quantize_device=None):
    if quantize_device is None:
      quantize_device = linear.weight.device
    return fp8_orig(cls, linear, mode, quantize_device=quantize_device)

  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fp4_cpu))
  monkeypatch.setattr(QW8A8Linear, "from_linear", classmethod(_fp8_cpu))
  warnings = []
  monkeypatch.setattr(native_shard_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  root = torch.nn.Module()
  root.nvfp4 = _qk04_nvfp4_layer(
    torch.randn((128, 393), generator=torch.Generator().manual_seed(109), dtype=torch.bfloat16))
  root.fp8 = _qk04_fp8_layer(torch.randn((384, 256),
                                         generator=torch.Generator().manual_seed(113),
                                         dtype=torch.bfloat16),
                             mode="per_block")
  assert shard_mod.dequantize_native_weights(root) == 2
  root = _qk04_wrap_native(root, "nvfp4", "rowwise", 0)
  root = _qk04_wrap_native(root, "fp8", "colwise", 0)
  assert shard_mod.requantize_native_shards(root) == 2
  assert len(warnings) == 1
  message = warnings[0]
  assert "split_alignment=2" in message
  assert "nvfp4 (split_alignment)" in message
  assert "fp8 (split_alignment)" in message
  assert "dequantize + local re-quantize" in message
  assert isinstance(root.nvfp4.linear, NVFP4Linear)
  assert root.nvfp4.linear.in_features == 197
  assert isinstance(root.fp8.linear, QW8A8Linear)
  assert root.fp8.linear.mode == "per_block"
  assert torch.isfinite(root.nvfp4.linear.dequantize_weight().float()).all()
  assert torch.isfinite(root.fp8.linear.dequantize_weight().float()).all()


def test_qk04_legacy_full_copy_uses_packed_clone() -> None:
  import cache_dit.quantization.native_shard as native_shard_mod

  layer = _qk04_nvfp4_layer(
    torch.randn((128, 512), generator=torch.Generator().manual_seed(127), dtype=torch.bfloat16))
  root = torch.nn.Module()
  root.proj = layer
  assert native_shard_mod.dequantize_native_weights(root) == 1
  assert hasattr(root, "_cache_dit_native_packed_sources")
  assert native_shard_mod.requantize_native_shards(root) == 1
  assert not hasattr(root, "_cache_dit_native_packed_sources")
  local = root.proj
  assert isinstance(local, native_shard_mod.NVFP4Linear)
  assert torch.equal(local.qweight.view(torch.uint8), layer.qweight.view(torch.uint8))
  assert torch.equal(local.wscales.view(torch.uint8), layer.wscales.view(torch.uint8))
  assert torch.equal(local.wglobal_scales, layer.wglobal_scales)
