"""Regression tests for the Qwen-Image 2.1 cache integration.

Qwen-Image 2.1 keeps a prefix KV cache indexed by the transformer block, and cache-dit replaces
`transformer.transformer_blocks` with a single-element wrapper while the cache is active. Without
the `QwenImage21PatchFunctor` the block loop therefore runs once with `index_block == 0` and every
layer reuses layer 0's K/V: no crash, but the image collapses to color noise. These CPU tests lock
the patch (per-layer cache, preserved forward signature, unchanged numerics) as well as the
`Pattern_3` adapter wiring.
"""
import copy
import inspect

import pytest
import torch

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.forward_pattern import ForwardPattern
from cache_dit.caching.v1.lowering import QwenImage21PatchFunctor

diffusers = pytest.importorskip("diffusers")

if not hasattr(diffusers, "QwenImage21Transformer2DModel"):
  pytest.skip("Qwen-Image 2.1 requires a newer diffusers", allow_module_level=True)

TEXT_LEN = 5
GRID_H = GRID_W = 8
TARGET_TOKENS = GRID_H * GRID_W
IMAGE_SLOTS = TARGET_TOKENS // 4

REQUIRED_INPUTS = (
  "hidden_states",
  "encoder_hidden_states",
  "timestep",
  "img_shapes",
  "img_mask",
  "encoder_hidden_states_mask",
  "attention_kwargs",
  "kv_cache",
  "kv_cache_mode",
)


def _tiny_transformer():
  from diffusers import QwenImage21Transformer2DModel

  return QwenImage21Transformer2DModel(
    in_channels=4,
    context_in_dim=16,
    num_layers=2,
    num_attention_heads=2,
    attention_head_dim=8,
    axes_dims_rope=(2, 2, 4),
    mlp_ratio=2,
  ).eval()


def _inputs():
  generator = torch.Generator(device="cpu").manual_seed(42)
  img_mask = torch.zeros(1, TEXT_LEN + IMAGE_SLOTS, dtype=torch.bool)
  img_mask[:, TEXT_LEN:] = True
  return dict(
    hidden_states=torch.randn(1, TARGET_TOKENS, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, TEXT_LEN, 16, generator=generator),
    img_shapes=[[(1, GRID_H, GRID_W)]],
    img_mask=img_mask,
  )


def _run_steps(model, inputs, num_steps=4, use_kv_cache=True):
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

  kv_cache = QwenImage21KVCache(len(model.transformer_blocks)) if use_kv_cache else None
  outputs = []
  for step in range(num_steps):
    mode = None
    if kv_cache is not None:
      mode = "extract" if step == 0 else "cached"
    outputs.append(
      model(
        **inputs,
        timestep=torch.tensor([1.0 - step / num_steps]),
        kv_cache=kv_cache,
        kv_cache_mode=mode,
        return_dict=False,
      )[0])
  return outputs


def test_qwenimage21_adapter_is_registered_before_qwenimage():
  # QwenImage21* also matches the "QwenImage" prefix; the registry keeps insertion order.
  names = list(BlockAdapterRegister._adapters)
  assert names.index("QwenImage21") < names.index("QwenImage")

  transformer = _tiny_transformer()
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter.forward_pattern == ForwardPattern.Pattern_3
  assert adapter.patch_functor is not None
  assert adapter.blocks is transformer.transformer_blocks


def test_per_layer_prefix_cache_survives_the_cached_wrapper():
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

  transformer = _tiny_transformer()
  cache_dit.enable_cache(
    transformer,
    cache_config=DBCacheConfig(
      num_inference_steps=4,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=4,
      residual_diff_threshold=0.0,
      enable_separate_cfg=False,
    ),
  )

  kv_cache = QwenImage21KVCache(2)
  transformer(**_inputs(),
              timestep=torch.tensor([1.0]),
              kv_cache=kv_cache,
              kv_cache_mode="extract",
              return_dict=False)

  layer0, layer1 = kv_cache.get_layer(0), kv_cache.get_layer(1)
  assert layer0.k is not None and layer1.k is not None
  assert layer0.k.shape[1] == TEXT_LEN
  assert not torch.equal(layer0.k, layer1.k), "every block shares layer 0's prefix KV cache"


def test_patched_forward_matches_reference():
  reference = _tiny_transformer()
  patched = copy.deepcopy(reference)
  adapter = BlockAdapterRegister.get_adapter(patched)
  assert adapter is not None

  signature = inspect.signature(patched.forward)
  for name in REQUIRED_INPUTS:
    assert name in signature.parameters, f"'{name}' disappeared from the patched forward signature"

  for use_kv_cache in (False, True):
    inputs = _inputs()
    ref = _run_steps(reference, inputs, use_kv_cache=use_kv_cache)
    got = _run_steps(patched, inputs, use_kv_cache=use_kv_cache)
    for step, (expected, actual) in enumerate(zip(ref, got)):
      torch.testing.assert_close(
        actual,
        expected,
        atol=0,
        rtol=0,
        msg=(f"patched forward diverged at step {step} (use_kv_cache={use_kv_cache})"))


def _cp_planner():
  from cache_dit.distributed.transformers.qwen_image21 import QwenImage21ContextParallelismPlanner

  return QwenImage21ContextParallelismPlanner()


def test_cp_planner_rejects_ring_and_ulysses_anything():
  from cache_dit import ParallelismConfig

  transformer = _tiny_transformer()

  with pytest.raises(NotImplementedError, match="Ring"):
    _cp_planner()._apply(transformer, ParallelismConfig(ring_size=2))

  with pytest.raises(NotImplementedError, match="ulysses_anything"):
    _cp_planner()._apply(transformer, ParallelismConfig(ulysses_size=2, ulysses_anything=True))


def test_cp_planner_rejects_flex_attention_processor():
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21FlexAttnProcessor

  from cache_dit import ParallelismConfig

  transformer = _tiny_transformer()
  for block in transformer.transformer_blocks:
    block.attn.set_processor(QwenImage21FlexAttnProcessor())

  with pytest.raises(ValueError, match="FlexAttnProcessor|flex"):
    _cp_planner()._apply(transformer, ParallelismConfig(ulysses_size=2))


def test_cp_planner_accepts_ulysses_and_patches_forward(monkeypatch):
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

  import cache_dit.distributed.transformers.qwen_image21 as cp_module
  from cache_dit import ParallelismConfig

  # the processor patch is process wide, undo it for the rest of the suite
  original_call = QwenImage21AttnProcessor.__call__
  monkeypatch.setattr(QwenImage21AttnProcessor, "__call__", original_call)
  monkeypatch.setattr(cp_module, "_ATTN_PROCESSOR_PATCHED", False)

  transformer = _tiny_transformer()
  plan = _cp_planner()._apply(transformer, ParallelismConfig(ulysses_size=2))

  # the split lives in the patch functor, the hook plan stays empty
  assert plan == {}
  assert getattr(transformer, "_is_patched", False)
  assert [block._idx for block in transformer.transformer_blocks] == [0, 1]
  assert cp_module._ATTN_PROCESSOR_PATCHED
  assert QwenImage21AttnProcessor.__call__.__name__ == "cp_call"


def test_functor_keeps_state_dict_keys_unchanged():
  transformer = _tiny_transformer()
  before = set(transformer.state_dict())

  QwenImage21PatchFunctor().apply(transformer)

  assert set(transformer.state_dict()) == before, "patched blocks were registered a second time"


def test_cp_processor_matches_stock_processor_when_not_sharded(monkeypatch):
  """With a single rank the CP path must be numerically identical to the stock processor."""
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

  import cache_dit.distributed.transformers.qwen_image21 as cp_module

  original_call = QwenImage21AttnProcessor.__call__
  monkeypatch.setattr(QwenImage21AttnProcessor, "__call__", original_call)
  monkeypatch.setattr(cp_module, "_ATTN_PROCESSOR_PATCHED", False)
  dispatch_calls = []
  original_dispatch = cp_module._dispatch_attention_fn

  def tracked_dispatch(*args, **kwargs):
    dispatch_calls.append(kwargs)
    return original_dispatch(*args, **kwargs)

  monkeypatch.setattr(cp_module, "_dispatch_attention_fn", tracked_dispatch)

  class _IdentityHandle:

    def __init__(self, x):
      self.x = x

    def wait(self):
      return self.x

  class _IdentityComm:

    def init_meta(self, x):
      return self

    def send_q(self, x):
      return _IdentityHandle(x)

    def send_k(self, x):
      return _IdentityHandle(x)

    def send_v(self, x):
      return _IdentityHandle(x)

    def send_o(self, x):
      return _IdentityHandle(x)

    def all_gather_tensor_dim(self, x, dim):
      return x

  transformer = _tiny_transformer()
  QwenImage21PatchFunctor().apply(transformer)
  cp_module._patch_attn_processor_for_cp()

  attn = transformer.transformer_blocks[0].attn
  hidden_states = torch.randn(1, TEXT_LEN + TARGET_TOKENS, attn.inner_dim)
  segments = [(0, TEXT_LEN, True)]

  processor = QwenImage21AttnProcessor()
  expected = original_call(processor, attn, hidden_states, segments=segments)
  actual = QwenImage21AttnProcessor()(
    attn,
    hidden_states,
    segments=segments,
    cp_meta=(_IdentityComm(), 0, 1),
  )

  torch.testing.assert_close(actual, expected, atol=0, rtol=0)
  assert len(dispatch_calls) == 2
  assert all(call["parallel_config"] is None for call in dispatch_calls)
  with pytest.raises(NotImplementedError, match="local attention head count"):
    QwenImage21AttnProcessor()(
      attn,
      hidden_states,
      segments=segments,
      cp_meta=(_IdentityComm(), 0, 3),
    )


def test_cached_warmup_is_bit_exact():
  reference = _tiny_transformer()
  cached = copy.deepcopy(reference)
  cache_dit.enable_cache(
    cached,
    cache_config=DBCacheConfig(
      num_inference_steps=4,
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=4,
      residual_diff_threshold=0.0,
      enable_separate_cfg=False,
    ),
  )

  inputs = _inputs()
  ref = _run_steps(reference, inputs)
  got = _run_steps(cached, inputs)
  for step, (expected, actual) in enumerate(zip(ref, got)):
    torch.testing.assert_close(actual,
                               expected,
                               atol=0,
                               rtol=0,
                               msg=f"warmup diverged at step {step}")

  stats = cache_dit.summary(cached)
  assert stats[0].accumulated_executed_steps == 4


def _stream_nonpersist_toy():
  import math

  import torch
  from torch import nn

  class _Toy(nn.Module):

    def __init__(self, dim: int = 16) -> None:
      super().__init__()
      self.proj = nn.Linear(dim, dim, bias=True)
      freqs = torch.exp(-math.log(10000.0) * torch.arange(0, 8, dtype=torch.float32) / 8)
      self.register_buffer("freqs", freqs, persistent=False)
      self.register_buffer("extra_rope", torch.arange(1, 5, dtype=torch.float32), persistent=False)

    @classmethod
    def from_config(cls, config=None):
      del config
      return cls()

    @classmethod
    def load_config(cls, path):
      del path
      return {}

    def save_config(self, path):
      from pathlib import Path

      Path(path).mkdir(parents=True, exist_ok=True)
      (Path(path) / "config.json").write_text("{}", encoding="utf-8")

  return _Toy


def test_streaming_allow_nonpersistent_flag_parsing(tmp_path, monkeypatch, capsys):
  from cache_dit.quantization import converter
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))
  root = tmp_path / "model"
  root.mkdir()
  base = [
    str(root),
    "--save-dir",
    str(root),
    "--quantize-config",
    "float8_per_row,backend=cache_dit",
  ]
  assert converter._get_args(base).allow_non_persistent_buffers is None
  args = converter._get_args(
    base + ["--streaming", "--allow-non-persistent-buffers", "time_text_embed.time_proj.freqs"])
  assert args.allow_non_persistent_buffers == ("time_text_embed.time_proj.freqs", )
  args = converter._get_args(base + ["--streaming", "--allow-non-persistent-buffers", "a, b ,a"])
  assert args.allow_non_persistent_buffers == ("a", "b")

  with pytest.raises(SystemExit) as excinfo:
    converter._get_args(base + ["--allow-non-persistent-buffers", "freqs"])
  assert excinfo.value.code == 2
  assert "--allow-non-persistent-buffers requires --streaming" in capsys.readouterr().err
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args(base + ["--streaming", "--allow-non-persistent-buffers", "freqs,"])
  assert excinfo.value.code == 2
  assert "allow-non-persistent-buffers" in capsys.readouterr().err
  with pytest.raises(SystemExit):
    converter._get_args(["--help"])
  assert "--allow-non-persistent-buffers" in capsys.readouterr().out


def test_streaming_nonpersistent_allowlist_exact_and_default_fail_closed(
  tmp_path,
  monkeypatch,
):
  import torch
  from safetensors.torch import save_file

  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.streaming.binding import SourceWeightIndex, build_binding

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))
  toy_cls = _stream_nonpersist_toy()
  component_dir = tmp_path / "component"
  component_dir.mkdir()
  save_file(
    {
      "proj.weight": torch.ones(16, 16, dtype=torch.bfloat16),
      "proj.bias": torch.ones(16, dtype=torch.bfloat16),
    },
    str(component_dir / "model.safetensors"),
  )
  with torch.device("meta"):
    shell = toy_cls()
  shell = shell.to(torch.bfloat16)
  index = SourceWeightIndex.load(component_dir)
  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)

  with pytest.raises(ValueError) as excinfo:
    build_binding(component="transformer", shell=shell, config=config, source_index=index)
  message = str(excinfo.value)
  assert "non-persistent buffer" in message
  assert "freqs" in message and "extra_rope" in message
  assert "--allow-non-persistent-buffers" in message

  with pytest.raises(ValueError) as excinfo:
    build_binding(component="transformer",
                  shell=shell,
                  config=config,
                  source_index=index,
                  allow_non_persistent_buffers=("freqs", ))
  assert "extra_rope" in str(excinfo.value)

  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=index,
                          allow_non_persistent_buffers=("freqs", "extra_rope"))
  assert binding.allowed_non_persistent_buffers == ("freqs", "extra_rope")
  assert not any("freqs" in key or "extra_rope" in key for key in binding.target_specs)

  for bad_allow in (("time_text_embed.time_proj.freqs", ), ("freq", )):
    with pytest.raises(ValueError) as excinfo:
      build_binding(component="transformer",
                    shell=shell,
                    config=config,
                    source_index=index,
                    allow_non_persistent_buffers=bad_allow)
    message = str(excinfo.value)
    assert bad_allow[0] in message
    assert "freqs" in message and "extra_rope" in message


def test_streaming_constructor_buffer_manifest_roundtrip(tmp_path, monkeypatch):
  from types import SimpleNamespace

  import torch
  from safetensors import safe_open
  from safetensors.torch import save_file

  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization import serialization
  from cache_dit.quantization.streaming import runner as runner_module

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))
  toy_cls = _stream_nonpersist_toy()
  component_dir = tmp_path / "component"
  component_dir.mkdir()
  save_file(
    {
      "proj.weight": torch.ones(16, 16, dtype=torch.bfloat16),
      "proj.bias": torch.ones(16, dtype=torch.bfloat16),
    },
    str(component_dir / "model.safetensors"),
  )
  (component_dir / "config.json").write_text("{}", encoding="utf-8")
  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)
  info = runner_module._prepare_component(name="transformer",
                                          cls=toy_cls,
                                          component_dir=component_dir,
                                          config=config,
                                          allow_non_persistent_buffers=("freqs", "extra_rope"))
  buffers = info["nonpersistent_buffers"]
  assert set(buffers) == {"freqs", "extra_rope"}
  reference = toy_cls()
  for name in ("freqs", "extra_rope"):
    assert buffers[name].device.type == "cpu"
    assert torch.equal(buffers[name], getattr(reference, name))
    assert bool(torch.isfinite(buffers[name]).all())

  spec = runner_module._save_nonpersistent_buffers(component_dir, buffers)
  assert spec == {
    "weights": "buffers.safetensors",
    "tensors": ["extra_rope", "freqs"],
  }
  with safe_open(str(component_dir / "buffers.safetensors"), framework="pt", device="cpu") as f:
    assert set(f.keys()) == {"freqs", "extra_rope"}

  binding = SimpleNamespace(jobs=(),
                            native_layers={},
                            storage_dtypes={},
                            tp_plan=None,
                            auto_precision=None)
  journal = SimpleNamespace(files=[], output_bytes=0, digests={})
  default_manifest = runner_module._component_manifest(component="transformer",
                                                       class_ref="tests:Toy",
                                                       config=config,
                                                       binding=binding,
                                                       journal=journal,
                                                       shard_size_bytes=1024)
  assert "nonpersistent_buffers" not in default_manifest
  manifest = runner_module._component_manifest(component="transformer",
                                               class_ref="tests:Toy",
                                               config=config,
                                               binding=binding,
                                               journal=journal,
                                               shard_size_bytes=1024,
                                               nonpersistent_buffers=spec)
  assert manifest["nonpersistent_buffers"] == spec
  assert set(manifest) - set(default_manifest) == {"nonpersistent_buffers"}

  with torch.device("meta"):
    meta_module = toy_cls()
  assert meta_module.freqs.is_meta and meta_module.extra_rope.is_meta
  serialization._load_nonpersistent_buffers(meta_module, component_dir, manifest)
  for name in ("freqs", "extra_rope"):
    restored = getattr(meta_module, name)
    assert not restored.is_meta
    assert restored.dtype == getattr(reference, name).dtype
    assert torch.equal(restored, getattr(reference, name))


def test_streaming_constructor_tensor_attribute_manifest_roundtrip(tmp_path, monkeypatch):
  from types import SimpleNamespace

  import torch
  from torch import nn
  from safetensors import safe_open
  from safetensors.torch import save_file

  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization import serialization
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.streaming import runner as runner_module
  from cache_dit.quantization.streaming.binding import SourceWeightIndex, build_binding

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))

  class _AttrToy(nn.Module):

    def __init__(self, dim: int = 16) -> None:
      super().__init__()
      self.proj = nn.Linear(dim, dim, bias=True)
      angles = torch.arange(1, 9, dtype=torch.float32).reshape(2, 2, 2)
      self.rope = [torch.polar(torch.ones_like(angles), angles * (index + 1)) for index in range(2)]

    @classmethod
    def from_config(cls, config=None):
      del config
      return cls()

    @classmethod
    def load_config(cls, path):
      del path
      return {}

    def save_config(self, path):
      from pathlib import Path

      Path(path).mkdir(parents=True, exist_ok=True)
      (Path(path) / "config.json").write_text("{}", encoding="utf-8")

  component_dir = tmp_path / "component"
  component_dir.mkdir()
  save_file(
    {
      "proj.weight": torch.ones(16, 16, dtype=torch.bfloat16),
      "proj.bias": torch.ones(16, dtype=torch.bfloat16),
    },
    str(component_dir / "model.safetensors"),
  )
  (component_dir / "config.json").write_text("{}", encoding="utf-8")
  with torch.device("meta"):
    shell = _AttrToy()
  shell = shell.to(torch.bfloat16)
  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)
  index = SourceWeightIndex.load(component_dir)
  with pytest.raises(ValueError) as excinfo:
    build_binding(component="transformer", shell=shell, config=config, source_index=index)
  message = str(excinfo.value)
  assert "Streaming conversion cannot materialize tensor attribute(s)" in message
  assert "(meta shells hold no values); convert with the existing pipeline converter or remove " \
         "those attributes." in message
  assert "rope" in message and "--allow-non-persistent-buffers" in message
  with pytest.raises(ValueError) as excinfo:
    build_binding(component="transformer",
                  shell=shell,
                  config=config,
                  source_index=index,
                  allow_non_persistent_buffers=("missing.attr", ))
  message = str(excinfo.value)
  assert "missing.attr" in message
  assert "Non-persistent buffers" in message and "tensor attributes" in message
  assert "rope" in message
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=index,
                          allow_non_persistent_buffers=("rope", ))
  assert binding.allowed_tensor_attributes == ("rope", )
  assert binding.allowed_non_persistent_buffers == ()

  info = runner_module._prepare_component(name="transformer",
                                          cls=_AttrToy,
                                          component_dir=component_dir,
                                          config=config,
                                          allow_non_persistent_buffers=("rope", ))
  attributes = info["tensor_attributes"]
  assert set(attributes) == {"rope"}
  reference = _AttrToy()
  spec = runner_module._save_tensor_attributes(component_dir, attributes)
  assert spec["entries"] == [{"path": "rope", "kind": "list", "length": 2}]
  assert set(spec["complex"]) == {"rope.0", "rope.1"}
  with safe_open(str(component_dir / "attributes.safetensors"), framework="pt", device="cpu") as f:
    assert set(f.keys()) == {"rope.0", "rope.1"}

  binding_stub = SimpleNamespace(jobs=(),
                                 native_layers={},
                                 storage_dtypes={},
                                 tp_plan=None,
                                 auto_precision=None)
  journal = SimpleNamespace(files=[], output_bytes=0, digests={})
  default_manifest = runner_module._component_manifest(component="transformer",
                                                       class_ref="tests:AttrToy",
                                                       config=config,
                                                       binding=binding_stub,
                                                       journal=journal,
                                                       shard_size_bytes=1024)
  assert "tensor_attributes" not in default_manifest
  manifest = runner_module._component_manifest(component="transformer",
                                               class_ref="tests:AttrToy",
                                               config=config,
                                               binding=binding_stub,
                                               journal=journal,
                                               shard_size_bytes=1024,
                                               tensor_attributes=spec)
  assert manifest["tensor_attributes"] == spec
  assert set(manifest) - set(default_manifest) == {"tensor_attributes"}

  with torch.device("meta"):
    meta_module = _AttrToy()
  meta_module.proj.weight = nn.Parameter(torch.zeros(meta_module.proj.weight.shape,
                                                     dtype=meta_module.proj.weight.dtype),
                                         requires_grad=False)
  meta_module.proj.bias = nn.Parameter(torch.zeros(meta_module.proj.bias.shape,
                                                   dtype=meta_module.proj.bias.dtype),
                                       requires_grad=False)
  serialization._load_tensor_attributes(meta_module, component_dir, manifest, torch.device("cpu"))
  serialization._assert_materialized(meta_module)
  for restored, expected in zip(meta_module.rope, reference.rope):
    assert restored.dtype == expected.dtype
    assert torch.equal(restored, expected)


def test_streaming_concrete_cpu_state_needs_no_allowlist(tmp_path, monkeypatch):
  from safetensors.torch import save_file

  import torch
  from torch import nn

  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.streaming import runner as runner_module

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))

  class _ConcreteToy(nn.Module):

    def __init__(self, dim: int = 16) -> None:
      super().__init__()
      self.proj = nn.Linear(dim, dim, bias=True)
      self.rope_bands = torch.arange(8, dtype=torch.float32, device="cpu")
      self.register_buffer("freqs", torch.arange(4, dtype=torch.float32), persistent=False)
      self.register_buffer("cpu_bands",
                           torch.arange(4, dtype=torch.float32, device="cpu"),
                           persistent=False)

    @classmethod
    def from_config(cls, config=None):
      del config
      return cls()

    @classmethod
    def load_config(cls, path):
      del path
      return {}

    def save_config(self, path):
      from pathlib import Path

      Path(path).mkdir(parents=True, exist_ok=True)
      (Path(path) / "config.json").write_text("{}", encoding="utf-8")

  component_dir = tmp_path / "component"
  component_dir.mkdir()
  save_file(
    {
      "proj.weight": torch.ones(16, 16, dtype=torch.bfloat16),
      "proj.bias": torch.ones(16, dtype=torch.bfloat16),
    },
    str(component_dir / "model.safetensors"),
  )
  (component_dir / "config.json").write_text("{}", encoding="utf-8")
  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)

  with pytest.raises(ValueError) as excinfo:
    runner_module._prepare_component(name="transformer",
                                     cls=_ConcreteToy,
                                     component_dir=component_dir,
                                     config=config)
  message = str(excinfo.value)
  assert "freqs" in message
  assert "rope_bands" not in message and "cpu_bands" not in message

  for concrete in ("rope_bands", "cpu_bands"):
    with pytest.raises(ValueError, match="do not match any meta"):
      runner_module._prepare_component(name="transformer",
                                       cls=_ConcreteToy,
                                       component_dir=component_dir,
                                       config=config,
                                       allow_non_persistent_buffers=(concrete, ))

  info = runner_module._prepare_component(name="transformer",
                                          cls=_ConcreteToy,
                                          component_dir=component_dir,
                                          config=config,
                                          allow_non_persistent_buffers=("freqs", ))
  assert set(info["nonpersistent_buffers"]) == {"freqs"}
  assert info["tensor_attributes"] == {}
  assert runner_module._save_tensor_attributes(component_dir, info["tensor_attributes"]
                                               or None) is None
  assert not (component_dir / "attributes.safetensors").exists()


def test_streaming_magi2_base_concrete_bands_default_preflight(tmp_path, monkeypatch):
  import dataclasses
  import json

  import torch
  from safetensors.torch import save_file

  from cache_dit.models.pipelines.magi2.base_configuration import Magi2BaseConfig, \
      Magi2BaseMoEConfig
  from cache_dit.models.pipelines.magi2.base_transformer import Magi2BaseTransformer
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.streaming import runner as runner_module

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))
  moe = dataclasses.replace(Magi2BaseMoEConfig(), layers=(0, ))
  component_config = dataclasses.replace(Magi2BaseConfig(),
                                         num_layers=1,
                                         multimodal_layers=(),
                                         moe=moe,
                                         packed_experts=True)
  component_dir = tmp_path / "transformer"
  component_dir.mkdir()
  (component_dir / "config.json").write_text(json.dumps(component_config.to_dict()),
                                             encoding="utf-8")
  save_file({"dummy": torch.zeros(1, dtype=torch.bfloat16)},
            str(component_dir / "model.safetensors"))
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)

  info = runner_module._prepare_component(name="transformer",
                                          cls=Magi2BaseTransformer,
                                          component_dir=component_dir,
                                          config=config)
  bands = info["shell"].pre_adapter.rope.bands
  assert not bands.is_meta and bands.device.type == "cpu"
  assert info["nonpersistent_buffers"] == {}
  assert info["tensor_attributes"] == {}
  with pytest.raises(ValueError) as excinfo:
    runner_module._prepare_component(name="transformer",
                                     cls=Magi2BaseTransformer,
                                     component_dir=component_dir,
                                     config=config,
                                     allow_non_persistent_buffers=("pre_adapter.rope.bands", ))
  assert "do not match any meta non-persistent buffer or tensor attribute" in str(excinfo.value)
  assert not (component_dir / "attributes.safetensors").exists()
