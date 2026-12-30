"""Packed NVFP4 protocol tests for the formal 482B MAGI-2 MoE.

Covers the whole-directory FlashInfer provenance (manifest == code constants == installed
actual), packed schema tampering, tensor validation (missing/extra/meta/non-contiguous/misaligned),
``from_packed`` with zero ``prepare_weights`` calls and zero BF16 bank staging, ready guards,
geometry adoption, device-only ``_apply`` semantics, component block without ``tp_plan``, real
artifact direct load (when assets exist), and the SM120 D512 round-trip GPU test.
"""

import copy
import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
import types
from pathlib import Path

import pytest
import torch

from cache_dit.models.pipelines.magi2.formal_configuration import Magi2FormalMoEConfig
from cache_dit.models.pipelines.magi2.formal_layers import Magi2FormalMultiHeadMoE
from cache_dit.models.pipelines.magi2.parallel import Magi2ParallelGroup, reset_magi2_groups
from cache_dit.quantization import magi2_packed as mp
from cache_dit.quantization.shard import iter_quantizable_linears

_ARTIFACT_DIR = Path("/workspace/dev/vipshop/cdit-team/cache-dit/.tmp/auto_precision_v11")
_ARTIFACT_MANIFEST = _ARTIFACT_DIR / "magi-layer2-rank0-nvfp4.json"
_ARTIFACT_WEIGHTS = _ARTIFACT_DIR / "magi-layer2-rank0-nvfp4.safetensors"
_ARTIFACT_OUTPUTS = _ARTIFACT_DIR / "magi-layer2-rank0-outputs.safetensors"
_SMALL_BATCH = 8
_EXPERT_BANK_SHAPES = {(512, 4096, 512), (512, 512, 2048)}


@dataclasses.dataclass(frozen=True)
class _StubWeights:
  backend: str
  router3: torch.Tensor
  experts: tuple
  inter: int
  paired: bool = False
  quantization: str = "bf16"
  localized_experts: object = None


class _PinnedStubWeights(_StubWeights):
  pass


_PinnedStubWeights.__module__ = "flashinfer.fused_moe.multi_head_latent_moe.api"
_PinnedStubWeights.__qualname__ = "MultiHeadLatentMoEWeights"


class _AllocSpy(torch.overrides.TorchFunctionMode):
  """Count BF16 expert-bank shaped tensor allocations inside a context."""

  def __init__(self) -> None:
    super().__init__()
    self.bank_allocs = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    result = func(*args, **(kwargs or {}))
    if isinstance(result, torch.Tensor) and result.dtype == torch.bfloat16 and tuple(
        result.shape) in _EXPERT_BANK_SHAPES:
      self.bank_allocs.append(tuple(result.shape))
    return result


def _bitwise_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
  """Compare two tensors bit-for-bit (uninitialized payloads may contain NaN)."""

  return (tuple(left.shape) == tuple(right.shape) and left.dtype == right.dtype
          and torch.equal(left.contiguous().view(torch.uint8),
                          right.contiguous().view(torch.uint8)))


def _empty_payload():
  payload = {
    "router3": torch.empty(3, 2, 256, 512, dtype=torch.bfloat16),
    "bias": torch.empty(2, 256, dtype=torch.float32),
  }
  for index, (_, shape, dtype) in enumerate(mp.magi2_packed_expert_layout()):
    payload[f"expert_{index}"] = torch.empty(shape, dtype=dtype)
  return payload


def _packed_shell(tp_group=None):
  config = Magi2FormalMoEConfig()
  group = tp_group or Magi2ParallelGroup(None, 8, 0, replicated_sequence=True)
  return Magi2FormalMultiHeadMoE(config, 8192, tp_group=group, packed=True)


def _tamper(entry, path, value):
  target = entry
  for key in path[:-1]:
    target = target[key]
  target[path[-1]] = value


def test_packed_entry_schema_and_tamper():
  """Every manifest field must match the pinned schema; tampering fails validation."""

  entry = mp.build_magi2_packed_entry(layer_path="block.layers.2.mlp.moe_mlp",
                                      layer_index=2,
                                      tp_rank=3)
  geometry = mp.validate_magi2_packed_entry(entry)
  assert geometry["local_heads"] == 2
  assert geometry["head_start"] == 6 and geometry["head_stop"] == 8
  assert geometry["tp_size"] == 8 and geometry["tp_rank"] == 3 and geometry["sp_size"] == 1
  assert geometry["num_experts"] == 256 and geometry["d_head"] == 512
  assert geometry["d_expert"] == 2048 and geometry["top_k"] == 8
  assert entry["packed"]["bias"] == {"shape": [2, 256], "dtype": "torch.float32"}
  assert entry["flashinfer"]["directory_digest"] == mp.MAGI2_FLASHINFER_DIR_DIGEST
  assert len(entry["flashinfer"]["directory_files"]) == 27

  mutations = [
    (("format_version", ), 2),
    (("serialization", ), "magi2_other"),
    (("packed", "class"), "other:Weights"),
    (("packed", "backend"), "sm90"),
    (("packed", "inter"), 1024),
    (("packed", "paired"), True),
    (("packed", "quantization"), "fp8"),
    (("packed", "localized_experts"), [[None, None], [None, None]]),
    (("packed", "router3", "shape"), [3, 2, 128, 512]),
    (("packed", "router3", "dtype"), "torch.float32"),
    (("packed", "bias", "shape"), [512]),
    (("packed", "bias", "dtype"), "torch.bfloat16"),
    (("packed", "experts"), entry["packed"]["experts"][:4]),
    (("packed", "experts", 0, "shape"), [2097151, 256]),
    (("packed", "experts", 1, "dtype"), "torch.uint8"),
    (("packed", "experts", 0, "bytes"), 1),
    (("geometry", "heads"), 1),
    (("geometry", "experts"), 128),
    (("geometry", "dim"), 256),
    (("geometry", "inter"), 1024),
    (("geometry", "top_k"), 4),
    (("geometry", "num_heads"), 8),
    (("geometry", "head_start"), 7),
    (("geometry", "head_stop"), 9),
    (("geometry", "local_experts"), 511),
    (("geometry", "tp_size"), 4),
    (("geometry", "sp_size"), 2),
    (("geometry", "tp_rank"), 4),
    (("source", "rows"), [0, 512]),
    (("source", "rank"), 1),
    (("arch", ), "sm90"),
    (("route_scale", ), 5.0),
    (("norm_eps", ), 1e-6),
    (("swiglu_alpha", ), 1.0),
    (("swiglu_limit", ), 8.0),
    (("flashinfer", "flashinfer_version"), "0.7.7"),
    (("flashinfer", "source_commit"), "deadbeef"),
    (("flashinfer", "directory_digest"), "0" * 64),
    (("flashinfer", "directory_files", "api.py"), "0" * 64),
    (("flashinfer", "directory_files"), {}),
  ]
  for path, value in mutations:
    tampered = copy.deepcopy(entry)
    _tamper(tampered, path, value)
    with pytest.raises(ValueError):
      mp.validate_magi2_packed_entry(tampered)

  missing_bias = copy.deepcopy(entry)
  del missing_bias["packed"]["bias"]
  with pytest.raises(ValueError):
    mp.validate_magi2_packed_entry(missing_bias)
  missing_files = copy.deepcopy(entry)
  del missing_files["flashinfer"]["directory_files"]
  with pytest.raises(ValueError, match="directory_files"):
    mp.validate_magi2_packed_entry(missing_files)
  with_plan = copy.deepcopy(entry)
  with_plan["tp_plan"] = {"tp_size": 8, "layers": {}}
  with pytest.raises(ValueError, match="tp_plan"):
    mp.validate_magi2_packed_entry(with_plan)

  # Geometry derivation from the legacy artifact shape (no extended geometry keys).
  legacy = copy.deepcopy(entry)
  legacy["geometry"] = {"heads": 2, "experts": 256, "dim": 512, "top_k": 8}
  legacy.pop("arch")
  legacy["source"] = {"layer": 2, "rank": 3, "rows": [1536, 2048]}
  mp.validate_magi2_packed_entry(legacy)


def test_packed_payload_validation_rejects_bad_tensors():
  """Payload validation rejects missing/extra/meta/non-contiguous/misaligned tensors."""

  entry = mp.build_magi2_packed_entry(layer_index=2, tp_rank=0)
  payload = _empty_payload()
  validated = mp.validate_magi2_packed_tensors(entry, payload)
  assert set(validated) == set(mp.MAGI2_PACKED_PAYLOAD_KEYS)

  missing = dict(payload)
  missing.pop("expert_3")
  with pytest.raises(ValueError, match="missing"):
    mp.validate_magi2_packed_tensors(entry, missing)
  extra = dict(payload)
  extra["unexpected"] = torch.zeros(1)
  with pytest.raises(ValueError, match="extra"):
    mp.validate_magi2_packed_tensors(entry, extra)
  meta = dict(payload)
  meta["router3"] = torch.empty(3, 2, 256, 512, dtype=torch.bfloat16, device="meta")
  with pytest.raises(ValueError, match="meta"):
    mp.validate_magi2_packed_tensors(entry, meta)
  wrong_shape = dict(payload)
  wrong_shape["bias"] = torch.empty(512, dtype=torch.float32)
  with pytest.raises(ValueError, match="shape"):
    mp.validate_magi2_packed_tensors(entry, wrong_shape)
  wrong_dtype = dict(payload)
  wrong_dtype["bias"] = torch.empty(2, 256, dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="dtype"):
    mp.validate_magi2_packed_tensors(entry, wrong_dtype)
  noncontiguous = dict(payload)
  noncontiguous["router3"] = torch.empty(3, 2, 256, 1024, dtype=torch.bfloat16)[:, :, :, ::2]
  with pytest.raises(ValueError, match="contiguous"):
    mp.validate_magi2_packed_tensors(entry, noncontiguous)
  buffer = torch.empty(2, dtype=torch.float32)
  misaligned_expert = buffer[1:]
  assert misaligned_expert.data_ptr() % 16 != 0
  misaligned = dict(payload)
  misaligned["expert_4"] = misaligned_expert
  with pytest.raises(ValueError, match="16-byte aligned"):
    mp.validate_magi2_packed_tensors(entry, misaligned)


def test_pack_sm120_d512_geometry_with_meta_tensors():
  """Default CPU collection covers every local D512 geometry use before the opt-in GPU test."""

  local_experts = mp.MAGI2_PACKED_LOCAL_HEADS * mp.MAGI2_PACKED_NUM_EXPERTS
  w_gate_up = torch.empty(local_experts,
                          2 * mp.MAGI2_PACKED_D_EXPERT,
                          mp.MAGI2_PACKED_D_HEAD,
                          dtype=torch.bfloat16,
                          device="meta")
  w_down = torch.empty(local_experts,
                       mp.MAGI2_PACKED_D_HEAD,
                       mp.MAGI2_PACKED_D_EXPERT,
                       dtype=torch.bfloat16,
                       device="meta")
  router = torch.empty(local_experts, mp.MAGI2_PACKED_D_HEAD, dtype=torch.float32, device="meta")
  bias = torch.empty(local_experts, dtype=torch.float32, device="meta")
  calls = []

  def _prepare(gate, up, down, prepared_router, *, backend, quantization):
    calls.append((gate, up, down, prepared_router, backend, quantization))
    experts = tuple(
      torch.empty(shape, dtype=dtype, device="meta")
      for _, shape, dtype in mp.magi2_packed_expert_layout())
    router3 = torch.empty(3,
                          mp.MAGI2_PACKED_LOCAL_HEADS,
                          mp.MAGI2_PACKED_NUM_EXPERTS,
                          mp.MAGI2_PACKED_D_HEAD,
                          dtype=torch.bfloat16,
                          device="meta")
    return _StubWeights(
      backend=mp.MAGI2_PACKED_BACKEND,
      router3=router3,
      experts=experts,
      inter=mp.MAGI2_PACKED_INTER,
      quantization=mp.MAGI2_PACKED_QUANTIZATION,
    )

  payload = mp.pack_sm120_nvfp4_experts(w_gate_up, w_down, router, bias, prepare_fn=_prepare)
  assert len(calls) == 1
  gate, up, down, prepared_router, backend, quantization = calls[0]
  assert gate.shape == up.shape == (local_experts, mp.MAGI2_PACKED_D_HEAD, mp.MAGI2_PACKED_D_EXPERT)
  assert down.shape == (local_experts, mp.MAGI2_PACKED_D_EXPERT, mp.MAGI2_PACKED_D_HEAD)
  assert prepared_router.shape == (mp.MAGI2_PACKED_LOCAL_HEADS, mp.MAGI2_PACKED_NUM_EXPERTS,
                                   mp.MAGI2_PACKED_D_HEAD)
  assert backend == "auto" and quantization == mp.MAGI2_PACKED_QUANTIZATION
  assert payload["bias"].shape == (mp.MAGI2_PACKED_LOCAL_HEADS, mp.MAGI2_PACKED_NUM_EXPERTS)
  assert set(payload) == set(mp.MAGI2_PACKED_PAYLOAD_KEYS)
  assert all(tensor.device.type == "meta" for tensor in payload.values())


def test_from_packed_registers_buffers_without_prepare_or_bf16_staging(monkeypatch, tmp_path):
  """from_packed loads non-persistent buffers, rebuilds packed weights, prepare count 0."""

  reset_magi2_groups()
  entry = mp.build_magi2_packed_entry(layer_index=2, tp_rank=0)
  payload = _empty_payload()
  calls = []

  def _stub_cls(**kwargs):
    calls.append(kwargs)
    return _StubWeights(**kwargs)

  prepare_calls = []

  def _forbidden_prepare(*args, **kwargs):
    prepare_calls.append(1)
    raise AssertionError("prepare_weights must not be called by from_packed")

  monkeypatch.setattr(mp, "_load_prepare_fn", _forbidden_prepare)
  upstream_api = types.ModuleType("flashinfer.fused_moe.multi_head_latent_moe.api")
  upstream_api.prepare_weights = _forbidden_prepare
  monkeypatch.setitem(sys.modules, upstream_api.__name__, upstream_api)
  shell = _packed_shell()
  assert shell.state_dict() == {}
  assert list(shell.parameters()) == []
  with pytest.raises(RuntimeError, match="not ready"):
    mp.assert_packed_ready(shell)
  with pytest.raises(RuntimeError, match="not ready"):
    shell(torch.zeros(4, 1024, dtype=torch.bfloat16))

  spy = _AllocSpy()
  with spy:
    loaded = shell.load_from_packed(entry, payload, weights_cls=_stub_cls, allow_unverified=True)
  assert loaded is shell
  assert spy.bank_allocs == []
  assert prepare_calls == []
  assert len(calls) == 1
  kwargs = calls[0]
  assert kwargs["backend"] == "sm120"
  assert kwargs["inter"] == 2048
  assert kwargs["paired"] is False
  assert kwargs["quantization"] == "nvfp4"
  assert kwargs["localized_experts"] is None
  assert len(kwargs["experts"]) == 5
  assert kwargs["router3"] is shell.router3
  assert kwargs["experts"][0] is shell.expert_0
  assert shell.state_dict() == {}
  assert list(shell.parameters()) == []
  assert not hasattr(shell, "W_gate_up") and not hasattr(shell, "W_down")
  assert not hasattr(shell, "router")
  for name in mp.MAGI2_PACKED_PAYLOAD_KEYS:
    assert name not in shell.state_dict()
    assert name in dict(shell.named_buffers())
  mp.assert_packed_ready(shell)
  # Direct buffer rebinding bypasses _apply and must not leave stale packed-object aliases.
  for key in ("router3", "expert_0", "expert_1", "expert_2", "expert_3", "expert_4"):
    original = shell._buffers[key]
    shell._buffers[key] = original.view_as(original)
    with pytest.raises(ValueError, match=rf"{key} identity/device"):
      mp.assert_packed_ready(shell)
    shell._buffers[key] = original
  mp.assert_packed_ready(shell)
  assert not any(isinstance(module, torch.nn.Linear) for module in shell.modules())
  assert list(iter_quantizable_linears(shell, "", set())) == []
  for attr in ("_quantize_config", "_is_quantized", "_regional_quantize"):
    assert not getattr(shell, attr, None)

  # ``_apply`` device migration rebuilds the packed references; dtype casts are rejected.
  old = shell._magi2_packed_weights
  shell._apply(lambda tensor: tensor.clone())
  assert shell._magi2_packed_weights is not old
  assert shell._magi2_packed_weights.router3 is shell.router3
  assert shell._magi2_packed_weights.experts[0] is shell.expert_0
  dtypes_before = {key: getattr(shell, key).dtype for key in mp.MAGI2_PACKED_PAYLOAD_KEYS}
  with pytest.raises(ValueError, match="cast"):
    shell._apply(lambda tensor: tensor.float())
  assert {key: getattr(shell, key).dtype for key in mp.MAGI2_PACKED_PAYLOAD_KEYS} == dtypes_before
  with pytest.raises(ValueError, match="cast"):
    shell.to(torch.float32)

  # Save/load round trip of the payload keeps the canonical keys.
  out_path = tmp_path / "payload.safetensors"
  mp.save_magi2_packed_tensors(out_path, payload)
  reloaded = mp.load_magi2_packed_tensors(out_path)
  assert set(reloaded) == set(mp.MAGI2_PACKED_PAYLOAD_KEYS)
  assert all(_bitwise_equal(reloaded[key], payload[key]) for key in reloaded)


def test_from_packed_geometry_adoption_and_error_paths(monkeypatch):
  """from_packed adopts entry geometry on a world1 shell and rejects invalid shells/payloads."""

  reset_magi2_groups()
  entry = mp.build_magi2_packed_entry(layer_index=2, tp_rank=3)
  payload = _empty_payload()

  def _stub_cls(**kwargs):
    return _StubWeights(**kwargs)

  world1 = _packed_shell(tp_group=Magi2ParallelGroup(None, 1, 0, replicated_sequence=True))
  assert world1.local_heads == 16 and world1.tp_size == 1
  mp.from_packed(world1, entry, payload, weights_cls=_stub_cls, allow_unverified=True)
  assert world1.local_heads == 2
  assert world1.head_start == 6 and world1.head_stop == 8
  assert world1.tp_size == 8 and world1.tp_rank == 3
  assert world1.tp_group.world_size == 8 and world1.tp_group.rank == 3
  assert world1._is_tp_sharded is True

  # An already TP-sharded shell with matching geometry loads directly.
  pre_sharded = _packed_shell(tp_group=Magi2ParallelGroup(None, 8, 3, replicated_sequence=True))
  mp.from_packed(pre_sharded, entry, payload, weights_cls=_stub_cls, allow_unverified=True)
  assert pre_sharded.head_start == 6 and pre_sharded.tp_rank == 3
  assert pre_sharded._is_tp_sharded is True

  # Geometry mismatch on an already TP-sharded shell is rejected.
  other = _packed_shell(tp_group=Magi2ParallelGroup(None, 8, 0, replicated_sequence=True))
  with pytest.raises(ValueError, match="geometry"):
    mp.from_packed(other, entry, payload, weights_cls=_stub_cls, allow_unverified=True)

  # Shell mutations that indicate generic quantization or wrong mode are rejected.
  reference = Magi2FormalMultiHeadMoE(Magi2FormalMoEConfig(),
                                      8192,
                                      tp_group=Magi2ParallelGroup(None, 8, 0, True),
                                      packed=False)
  with pytest.raises(ValueError, match="packed=True"):
    mp.from_packed(reference, entry, payload, weights_cls=_stub_cls, allow_unverified=True)
  with pytest.raises(ValueError, match="Magi2FormalMultiHeadMoE"):
    mp.from_packed(torch.nn.Linear(2, 2),
                   entry,
                   payload,
                   weights_cls=_stub_cls,
                   allow_unverified=True)
  tainted = _packed_shell(tp_group=Magi2ParallelGroup(None, 8, 0, replicated_sequence=True))
  tainted._quantize_config = object()
  with pytest.raises(ValueError, match="quantization state"):
    mp.from_packed(tainted, entry, payload, weights_cls=_stub_cls, allow_unverified=True)

  bad_recipe = _packed_shell(tp_group=Magi2ParallelGroup(None, 8, 3, replicated_sequence=True))
  bad_recipe.route_scale = 5.0
  with pytest.raises(ValueError, match="recipe"):
    mp.from_packed(bad_recipe, entry, payload, weights_cls=_stub_cls, allow_unverified=True)

  # Missing/meta payload tensors fail load-time validation.
  missing = dict(payload)
  missing.pop("bias")
  with pytest.raises(ValueError, match="missing"):
    mp.from_packed(_packed_shell(), entry, missing, weights_cls=_stub_cls, allow_unverified=True)
  meta = dict(payload)
  meta["expert_0"] = torch.empty(mp.magi2_packed_expert_layout()[0][1],
                                 dtype=torch.uint8,
                                 device="meta")
  with pytest.raises(ValueError, match="meta"):
    mp.from_packed(_packed_shell(), entry, meta, weights_cls=_stub_cls, allow_unverified=True)


def test_component_block_has_no_tp_plan_and_validates_layers():
  """Component block embeds full provenance per layer and rejects generic tp_plan/recipe mix."""

  entries = {}
  for rank in (0, 1):
    layer = 2 + rank
    entries[f"block.layers.{layer}.mlp.moe_mlp"] = mp.build_magi2_packed_entry(
      layer_path=f"block.layers.{layer}.mlp.moe_mlp", layer_index=layer, tp_rank=rank)
  block = mp.build_magi2_packed_component_block(entries)
  assert "tp_plan" not in json.dumps(block)
  mp.validate_magi2_packed_component_block(block, allow_unverified=True)

  tampered = copy.deepcopy(block)
  tampered["tp_plan"] = {"tp_size": 8}
  with pytest.raises(ValueError, match="tp_plan"):
    mp.validate_magi2_packed_component_block(tampered, allow_unverified=True)
  tampered = copy.deepcopy(block)
  tampered["recipe"]["route_scale"] = 5.0
  with pytest.raises(ValueError):
    mp.validate_magi2_packed_component_block(tampered, allow_unverified=True)
  tampered = copy.deepcopy(block)
  tampered["layers"]["block.layers.2.mlp.moe_mlp"]["route_scale"] = 5.0
  with pytest.raises(ValueError):
    mp.validate_magi2_packed_component_block(tampered, allow_unverified=True)
  tampered = copy.deepcopy(block)
  tampered["layers"]["block.layers.2.mlp.moe_mlp"]["flashinfer"]["directory_digest"] = "0" * 64
  with pytest.raises(ValueError):
    mp.validate_magi2_packed_component_block(tampered, allow_unverified=True)
  tampered = copy.deepcopy(block)
  tampered["layers"]["block.layers.2.mlp.moe_mlp"]["layer_path"] = "wrong"
  with pytest.raises(ValueError, match="layer_path"):
    mp.validate_magi2_packed_component_block(tampered, allow_unverified=True)


def test_component_default_reads_installed_and_weights_injection_cannot_bypass(monkeypatch):
  """Production defaults inspect installed provenance, class identity and one CUDA device."""

  path = "block.layers.2.mlp.moe_mlp"
  entry = mp.build_magi2_packed_entry(layer_path=path, layer_index=2, tp_rank=0)
  block = mp.build_magi2_packed_component_block({path: entry})
  observed = copy.deepcopy(entry["flashinfer"])
  calls = []

  def _installed():
    calls.append(1)
    return copy.deepcopy(observed)

  monkeypatch.setattr(mp, "installed_flashinfer_provenance", _installed)
  mp.validate_magi2_packed_component_block(block)
  assert calls == [1]

  payload = _empty_payload()
  with pytest.raises(ValueError, match="class identity"):
    mp.build_packed_weights(entry, payload, weights_cls=lambda **kwargs: _StubWeights(**kwargs))
  assert len(calls) == 2

  real_import = mp.importlib.import_module

  def _wrong_default_class(name):
    if name == "flashinfer.fused_moe.multi_head_latent_moe.api":
      return types.SimpleNamespace(MultiHeadLatentMoEWeights=lambda **kwargs: None)
    return real_import(name)

  monkeypatch.setattr(mp.importlib, "import_module", _wrong_default_class)
  with pytest.raises(ValueError, match="class identity"):
    mp.build_packed_weights(entry, payload)
  assert len(calls) == 3
  monkeypatch.setattr(mp.importlib, "import_module", real_import)

  with pytest.raises(ValueError, match="CUDA"):
    mp.build_packed_weights(entry, payload, weights_cls=_PinnedStubWeights)
  assert len(calls) == 4

  with pytest.raises(ValueError, match="CUDA"):
    mp.from_packed(_packed_shell(), entry, payload, weights_cls=_PinnedStubWeights)
  assert len(calls) == 5


def test_default_class_prepare_zero_and_cpu_device_migration(monkeypatch):
  """Default-class load verifies provenance, never prepares, and permits packed CPU migration."""

  entry = mp.build_magi2_packed_entry(layer_index=2, tp_rank=0)
  payload = _empty_payload()
  observed = copy.deepcopy(entry["flashinfer"])
  installed_calls = []
  prepare_calls = []

  def _installed():
    installed_calls.append(1)
    return copy.deepcopy(observed)

  def _forbidden_prepare(*args, **kwargs):
    prepare_calls.append(1)
    raise AssertionError("prepare_weights must not be called by packed reconstruction")

  api_name = "flashinfer.fused_moe.multi_head_latent_moe.api"
  fake_api = types.ModuleType(api_name)
  fake_api.MultiHeadLatentMoEWeights = _PinnedStubWeights
  fake_api.prepare_weights = _forbidden_prepare
  real_import = mp.importlib.import_module

  def _import(name):
    if name == api_name:
      return fake_api
    return real_import(name)

  monkeypatch.setattr(mp, "installed_flashinfer_provenance", _installed)
  monkeypatch.setattr(mp, "_load_prepare_fn", _forbidden_prepare)
  monkeypatch.setattr(mp.importlib, "import_module", _import)
  shell = _packed_shell()
  mp.from_packed(shell, entry, payload, allow_unverified=True)
  assert installed_calls == [1]
  assert prepare_calls == []
  assert isinstance(shell._magi2_packed_weights, _PinnedStubWeights)

  assert shell.to("cpu") is shell
  assert len(installed_calls) == 2
  assert prepare_calls == []
  assert all(getattr(shell, key).device.type == "cpu" for key in mp.MAGI2_PACKED_PAYLOAD_KEYS)
  assert shell._magi2_packed_weights.router3 is shell.router3
  assert shell._magi2_packed_weights.experts[0] is shell.expert_0
  with pytest.raises(RuntimeError, match="CUDA"):
    shell(torch.zeros(4, 1024, dtype=torch.bfloat16))

  rebuilt = mp.build_packed_weights(entry,
                                    payload,
                                    weights_cls=_PinnedStubWeights,
                                    require_cuda=False)
  assert isinstance(rebuilt, _PinnedStubWeights)
  assert len(installed_calls) == 3

  def _stub_cls(**kwargs):
    return _StubWeights(**kwargs)

  bad_shape = dict(payload)
  bad_shape["bias"] = torch.empty(512, dtype=torch.float32)
  with pytest.raises(ValueError, match="shape"):
    mp.build_packed_weights(entry, bad_shape, weights_cls=_stub_cls, allow_unverified=True)
  bad_dtype = dict(payload)
  bad_dtype["bias"] = torch.empty(2, 256, dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="dtype"):
    mp.build_packed_weights(entry, bad_dtype, weights_cls=_stub_cls, allow_unverified=True)
  assert prepare_calls == []


def test_installed_provenance_cache_returns_isolated_copies(monkeypatch):
  """Callers cannot mutate the cached directory file map shared with later validations."""

  fake = types.ModuleType("flashinfer")
  fake.__file__ = "/tmp/flashinfer/__init__.py"
  fake.__version__ = mp.MAGI2_FLASHINFER_VERSION
  monkeypatch.setitem(sys.modules, "flashinfer", fake)
  monkeypatch.setattr(mp, "_locate_installed_multi_head_latent_moe_dir",
                      lambda: Path("/tmp/flashinfer/fused_moe/multi_head_latent_moe"))
  monkeypatch.setattr(mp, "_compute_directory_provenance", lambda _:
                      (mp.MAGI2_FLASHINFER_DIR_DIGEST, dict(mp.MAGI2_FLASHINFER_FILES)))
  mp.installed_flashinfer_provenance.cache_clear()
  try:
    first = mp.installed_flashinfer_provenance()
    first["directory_files"]["api.py"] = "poisoned"
    first["flashinfer_version"] = "poisoned"
    second = mp.installed_flashinfer_provenance()
    assert second["directory_files"] == mp.MAGI2_FLASHINFER_FILES
    assert second["flashinfer_version"] == mp.MAGI2_FLASHINFER_VERSION
    assert first is not second and first["directory_files"] is not second["directory_files"]
  finally:
    mp.installed_flashinfer_provenance.cache_clear()


def test_flashinfer_provenance_directory_and_constants_tamper(monkeypatch):
  """Whole-directory provenance detects changed/added/removed files and manifest mismatches."""

  with tempfile.TemporaryDirectory() as tmp:
    pkg = Path(tmp) / "pkg"
    pkg.mkdir()
    (pkg / "a.py").write_text("x = 1\n")
    (pkg / "b.py").write_text("y = 2\n")
    digest, files = mp._compute_directory_provenance(pkg)
    assert set(files) == {"a.py", "b.py"}
    aggregate = hashlib.sha256()
    for name in ("a.py", "b.py"):
      aggregate.update(name.encode() + b"\0" + files[name].encode() + b"\n")
    assert digest == aggregate.hexdigest()
    (pkg / "a.py").write_text("x = 9\n")
    changed_digest, changed_files = mp._compute_directory_provenance(pkg)
    assert changed_digest != digest and changed_files != files
    (pkg / "c.py").write_text("z = 3\n")
    added_digest, added_files = mp._compute_directory_provenance(pkg)
    assert added_digest != changed_digest and set(added_files) == {"a.py", "b.py", "c.py"}
    (pkg / "c.py").unlink()
    removed_digest, _ = mp._compute_directory_provenance(pkg)
    assert removed_digest == changed_digest
    (pkg / "a.py").unlink()
    missing = Path(tmp) / "missing"
    with pytest.raises(ValueError, match="not found"):
      mp._compute_directory_provenance(missing)
    empty = Path(tmp) / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no .*py files"):
      mp._compute_directory_provenance(empty)

  valid = {
    "flashinfer_version": mp.MAGI2_FLASHINFER_VERSION,
    "source_commit": mp.MAGI2_FLASHINFER_SOURCE_COMMIT,
    "directory_digest": mp.MAGI2_FLASHINFER_DIR_DIGEST,
    "directory_files": dict(mp.MAGI2_FLASHINFER_FILES),
  }
  mp.validate_flashinfer_provenance(valid)
  for key, value in (("flashinfer_version", "0.7.3"), ("source_commit", "0" * 40),
                     ("directory_digest", "0" * 64)):
    tampered = dict(valid)
    tampered[key] = value
    with pytest.raises(ValueError):
      mp.validate_flashinfer_provenance(tampered)
  changed = copy.deepcopy(valid)
  changed["directory_files"]["api.py"] = "0" * 64
  with pytest.raises(ValueError, match="files mismatch"):
    mp.validate_flashinfer_provenance(changed)
  removed = copy.deepcopy(valid)
  del removed["directory_files"]["api.py"]
  with pytest.raises(ValueError, match="files mismatch"):
    mp.validate_flashinfer_provenance(removed)

  # This environment's flashinfer (0.7.3 release) lacks the multi_head_latent_moe API.
  mp.installed_flashinfer_provenance.cache_clear()
  try:
    mp.installed_flashinfer_provenance()
  except ValueError as error:
    assert "multi_head_latent_moe" in str(error)
  else:
    pytest.skip("environment ships the fixed FlashInfer build; missing-build path skipped")


def test_real_artifact_manifest_matches_code_constants():
  """The real layer2/rank0 packed manifest validates against our pinned constants."""

  if not _ARTIFACT_MANIFEST.is_file():
    pytest.skip(f"packed artifact manifest not found: {_ARTIFACT_MANIFEST}")
  manifest = json.loads(_ARTIFACT_MANIFEST.read_text())
  geometry = mp.validate_magi2_packed_entry(manifest)
  assert geometry["head_start"] == 0 and geometry["head_stop"] == 2
  assert geometry["tp_rank"] == 0 and geometry["tp_size"] == 8
  assert manifest["flashinfer"]["directory_digest"] == mp.MAGI2_FLASHINFER_DIR_DIGEST
  assert manifest["flashinfer"]["directory_files"] == mp.MAGI2_FLASHINFER_FILES
  assert manifest["packed"]["bias"]["shape"] == [2, 256]
  assert manifest["packed"]["bias"]["dtype"] == "torch.float32"


def test_real_nvfp4_artifact_from_packed_without_prepare(monkeypatch):
  """Load the real layer2/rank0 packed artifact through from_packed with prepare count 0."""

  if not _ARTIFACT_MANIFEST.is_file() or not _ARTIFACT_WEIGHTS.is_file():
    pytest.skip(f"packed artifact not found: {_ARTIFACT_MANIFEST}")
  manifest, payload = mp.load_magi2_packed_artifact(_ARTIFACT_MANIFEST)
  assert sum(tensor.numel() * tensor.element_size() for tensor in payload.values()) == 907544580
  aligned_payload = {}
  for key, tensor in payload.items():
    if key.startswith("expert_") and tensor.data_ptr() % 16:
      aligned = torch.empty(tensor.shape, dtype=tensor.dtype)
      aligned.copy_(tensor)
      assert aligned.data_ptr() % 16 == 0
      aligned_payload[key] = aligned
    else:
      aligned_payload[key] = tensor
  payload = aligned_payload

  prepare_calls = []

  def _forbidden_prepare(*args, **kwargs):
    prepare_calls.append(1)
    raise AssertionError("prepare_weights must not be called during packed direct load")

  monkeypatch.setattr(mp, "_load_prepare_fn", _forbidden_prepare)
  calls = []

  def _stub_cls(**kwargs):
    calls.append(kwargs)
    return _StubWeights(**kwargs)

  reset_magi2_groups()
  shell = _packed_shell()
  spy = _AllocSpy()
  with spy:
    mp.from_packed(shell, manifest, payload, weights_cls=_stub_cls, allow_unverified=True)
  assert prepare_calls == []
  assert spy.bank_allocs == []
  assert len(calls) == 1
  assert calls[0]["router3"] is shell.router3
  mp.assert_packed_ready(shell)
  assert shell.state_dict() == {}
  assert list(shell.parameters()) == []
  assert all(
    getattr(shell, key).data_ptr() % 16 == 0
    for key in ("expert_0", "expert_1", "expert_2", "expert_3", "expert_4"))


def _fixed_flashinfer_available():
  if not torch.cuda.is_available():
    return False, "CUDA is unavailable"
  capability = torch.cuda.get_device_capability(0)
  if capability[0] != 12:
    return False, f"CUDA device 0 is not SM120: {capability}"
  mp.installed_flashinfer_provenance.cache_clear()
  try:
    observed = mp.installed_flashinfer_provenance()
    mp.validate_flashinfer_provenance(observed)
  except ValueError as error:
    return False, f"fixed FlashInfer multi_head_latent_moe build unavailable: {error}"
  return True, ""


def test_sm120_d512_packed_round_trip():
  """SM120 D512 pack -> save -> from_packed reload -> bitwise-equal forward (Lead-run)."""

  if os.environ.get("CACHE_DIT_MAGI2_GPU_TESTS") != "1":
    pytest.skip("MAGI-2 GPU tests are opt-in; set CACHE_DIT_MAGI2_GPU_TESTS=1 to run")
  available, reason = _fixed_flashinfer_available()
  if not available:
    pytest.skip(reason)
  device = torch.device("cuda:0")
  torch.cuda.set_device(device)
  prepare_calls = []
  real_prepare = mp._load_prepare_fn()

  def _counted_prepare(*args, **kwargs):
    prepare_calls.append(1)
    return real_prepare(*args, **kwargs)

  # Pack one synthetic local BF16 bank through ``pack_sm120_nvfp4_experts`` (prepare count 1).
  generator = torch.Generator(device=device).manual_seed(20261231)
  w_gate_up = torch.randn(512, 4096, 512, generator=generator, device=device,
                          dtype=torch.bfloat16) * 0.02
  w_down = torch.randn(512, 512, 2048, generator=generator, device=device,
                       dtype=torch.bfloat16) * 0.02
  router = torch.randn(2, 256, 512, generator=generator, device=device, dtype=torch.float32) * 0.02
  bias = torch.randn(2, 256, generator=generator, device=device, dtype=torch.float32) * 0.02
  packed_payload = mp.pack_sm120_nvfp4_experts(w_gate_up,
                                               w_down,
                                               router,
                                               bias,
                                               prepare_fn=_counted_prepare)
  assert len(prepare_calls) == 1
  del w_gate_up, w_down, router, bias
  torch.cuda.empty_cache()

  monkeypatch_prepare = []

  def _forbid_prepare(*args, **kwargs):
    monkeypatch_prepare.append(1)
    raise AssertionError("prepare_weights must not be called during packed load/forward")

  import cache_dit.quantization.magi2_packed as packed_module

  original_loader = packed_module._load_prepare_fn
  packed_module._load_prepare_fn = _forbid_prepare
  try:
    entry = mp.build_magi2_packed_entry(layer_index=2, tp_rank=0)
    reset_magi2_groups()
    shell = _packed_shell()
    mp.from_packed(shell, entry, packed_payload, device=device)
    torch.cuda.synchronize(device)
    x = torch.randn(8, 2, 512, generator=generator, device=device, dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
      first = mp.run_packed_experts(shell, x)
    torch.cuda.synchronize(device)

    with tempfile.TemporaryDirectory() as tmp:
      payload_path = Path(tmp) / "packed.safetensors"
      mp.save_magi2_packed_tensors(payload_path, packed_payload)
      synthetic_manifest = mp.build_magi2_packed_entry(
        layer_index=2,
        tp_rank=0,
        weight_file=payload_path.name,
        weight_sha256=hashlib.sha256(payload_path.read_bytes()).hexdigest(),
        weight_bytes=payload_path.stat().st_size,
      )
      reloaded_payload = mp.load_magi2_packed_tensors(payload_path)
      shell2 = _packed_shell()
      spy = _AllocSpy()
      with spy:
        mp.from_packed(shell2, synthetic_manifest, reloaded_payload, device=device)
      assert spy.bank_allocs == []
      assert shell2.state_dict() == {}
      with torch.no_grad():
        second = mp.run_packed_experts(shell2, x)
      torch.cuda.synchronize(device)
      assert torch.equal(first, second)
      assert monkeypatch_prepare == []
      assert "W_gate_up" not in vars(shell2) and "W_down" not in vars(shell2)

      # A materialized packed shell supports CUDA -> CPU offload -> CUDA without reprepare/casts.
      shell2.to("cpu")
      assert all(getattr(shell2, key).device.type == "cpu" for key in mp.MAGI2_PACKED_PAYLOAD_KEYS)
      original_bias = shell2._buffers["bias"]
      shell2._buffers["bias"] = original_bias.to(device)
      with pytest.raises(ValueError, match="including bias.*device"):
        mp.assert_packed_ready(shell2)
      shell2._buffers["bias"] = original_bias
      with pytest.raises(RuntimeError, match="same CUDA device"):
        mp.run_packed_experts(shell2, x)
      with pytest.raises(RuntimeError, match="CUDA"):
        mp.run_packed_experts(shell2, x.cpu())
      shell2.to(device)
      with torch.no_grad():
        remigrated = mp.run_packed_experts(shell2, x)
      torch.cuda.synchronize(device)
      assert torch.equal(first, remigrated)
      assert monkeypatch_prepare == []

    # The synthetic path above is self-contained. Only the optional real-artifact comparison
    # depends on external files; its absence must not skip pack/from_packed/round-trip coverage.
    if _ARTIFACT_MANIFEST.is_file() and _ARTIFACT_WEIGHTS.is_file():
      artifact_manifest, artifact_payload = mp.load_magi2_packed_artifact(_ARTIFACT_MANIFEST)
      artifact_shell = _packed_shell()
      mp.from_packed(artifact_shell, artifact_manifest, artifact_payload, device=device)
      if _ARTIFACT_OUTPUTS.is_file():
        from safetensors.torch import load_file

        expected_output = load_file(str(_ARTIFACT_OUTPUTS))["actual"]
        real_x = torch.randn(8,
                             2,
                             512,
                             generator=torch.Generator(device=device).manual_seed(20261231),
                             device=device,
                             dtype=torch.bfloat16) * 0.1
        with torch.no_grad():
          actual = mp.run_packed_experts(artifact_shell, real_x)
        torch.cuda.synchronize(device)
        assert torch.equal(actual.cpu(), expected_output), "conversion output mismatch"
  finally:
    packed_module._load_prepare_fn = original_loader

  peak_user = torch.cuda.max_memory_allocated(device) / 2 ** 30
  print(f"[magi2 packed round trip] prepare_calls={len(prepare_calls)} "
        f"cuda_peak_allocated_gib={peak_user:.2f}")
  assert peak_user < 12.0


def _formal_streaming_binding(tp_rank=0, tp_size=8):
  """Build a metadata-only one-MoE-layer fixture with the full formal D512 geometry."""

  from cache_dit.models.pipelines.magi2.formal_configuration import Magi2FormalConfig
  from cache_dit.models.pipelines.magi2.formal_transformer import Magi2FormalTransformer
  from cache_dit.quantization.config import QuantizeConfig
  from cache_dit.quantization.streaming.binding import SourceTensor, SourceWeightIndex
  from cache_dit.quantization.streaming.magi2 import build_magi2_binding

  moe = dataclasses.replace(Magi2FormalMoEConfig(), layers=(0, ))
  config = dataclasses.replace(
    Magi2FormalConfig(),
    num_layers=1,
    multimodal_layers=(),
    moe=moe,
    packed_experts=True,
  )
  with torch.device("meta"):
    shell = Magi2FormalTransformer(config)
  from cache_dit.models.pipelines.magi2.formal_binding import expected_formal_source_shapes

  tensors = {
    key: SourceTensor(key, "model.safetensors", shape, str(dtype))
    for key, (shape, dtype) in expected_formal_source_shapes(config).items()
  }
  index = SourceWeightIndex(
    Path("/formal-source-metadata"),
    tensors,
    ("model.safetensors", ),
    {"model.safetensors": (1, 0)},
    None,
  )
  quantize_config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4")
  binding = build_magi2_binding(
    component="transformer",
    shell=shell,
    config=quantize_config,
    source_index=index,
    tp_size=tp_size,
    tp_rank=tp_rank,
    component_config_digest="formal-config",
  )
  return config, shell, quantize_config, binding


def test_formal_streaming_binding_has_rank_invariant_digest_and_local_geometry():
  """Formal jobs share digests but expose rank/head/source rows to cross-rank geometry checks."""

  _config, _shell, _quantize_config, rank0 = _formal_streaming_binding(0)
  _config, _shell, _quantize_config, rank3 = _formal_streaming_binding(3)
  assert rank0.structural_digests() == rank3.structural_digests()
  assert rank0.geometry_summary() != rank3.geometry_summary()
  assert rank0.expected_geometry(3) == rank3.geometry_summary()
  path = "block.layers.0.mlp.moe_mlp"
  geometry0 = rank0.geometry_summary()[f"packed:{path}"]
  geometry3 = rank3.geometry_summary()[f"packed:{path}"]
  assert geometry0["source_rows"] == [0, 512]
  assert geometry3["source_rows"] == [1536, 2048]
  assert geometry3["head_start"] == 6 and geometry3["tp_rank"] == 3
  assert 2 * 1024 ** 3 < rank0.max_source_read_bytes() < 4 * 1024 ** 3
  assert set(rank0.packed_layers) == {path}
  assert "tp_plan" not in rank0.packed_layers[path]
  assert "weight_file" not in rank0.packed_layers[path]
  assert len(rank0.target_specs) == len(rank0.geometry_summary()) + 6
  with pytest.raises(ValueError, match="tp=8"):
    _formal_streaming_binding(0, tp_size=4)


def test_formal_streaming_resource_report_counts_router_as_fp32():
  """Packed expert weights, BF16 weights and the FP32 router use disjoint exact counts."""

  from cache_dit.models.pipelines.magi2.formal_binding import expected_formal_source_shapes
  from cache_dit.models.pipelines.magi2.formal_configuration import Magi2FormalConfig
  from cache_dit.quantization.streaming.binding import CopyJob, SourceTensor, SourceWeightIndex
  from cache_dit.quantization.streaming.magi2 import Magi2PackedJob
  from cache_dit.quantization.streaming.runner import _conversion_resource_report

  config, _shell, quantize_config, binding = _formal_streaming_binding(0)
  assert isinstance(config, Magi2FormalConfig)
  tensors = {
    key: SourceTensor(key, "model.safetensors", shape, str(dtype))
    for key, (shape, dtype) in expected_formal_source_shapes(config).items()
  }
  index = SourceWeightIndex(
    Path("/formal-source-metadata"),
    tensors,
    ("model.safetensors", ),
    {"model.safetensors": (1, 0)},
    None,
  )
  report = _conversion_resource_report(
    binding,
    index,
    quantize_config,
    torch.device("cpu"),
    types.SimpleNamespace(output_bytes=0),
    source_io_seconds=0.0,
    output_io_seconds=0.0,
    resume_verify_io_seconds=0.0,
    quantization_seconds=0.0,
    resume_check_seconds=0.0,
  )
  quantized = 0
  bf16 = 0
  fp32 = 0
  router = 0
  for job in binding.jobs:
    if isinstance(job, Magi2PackedJob):
      for record in job.sources:
        count = math.prod(record.target_shape)
        if record.target_key.endswith(("W_gate_up", "W_down")):
          quantized += count
        elif record.target_key.endswith("router.weight"):
          router += count
    elif isinstance(job, CopyJob) and job.record.target_key.endswith(".weight"):
      count = math.prod(job.record.target_shape)
      if job.record.target_dtype == "torch.bfloat16":
        bf16 += count
      elif job.record.target_dtype == "torch.float32":
        fp32 += count
  fp32 += router
  assert router > 0
  assert report["quantized_weight_params"] == quantized
  assert report["bf16_weight_params"] == bf16
  assert report["fp32_weight_params"] == fp32
  assert report["provenance"]["packed_quantization"] == "nvfp4"


def test_formal_streaming_direct_load_crosses_shards_without_prepare_or_bf16_banks(
    monkeypatch, tmp_path):
  """Read/hash the real formal packed layout once and assemble only its seven local tensors."""

  from cache_dit.quantization import dispatch
  from cache_dit.quantization.streaming.journal import StreamingJournal, write_index
  from cache_dit.quantization.streaming.magi2 import (
    load_magi2_packed_component, )
  from cache_dit.quantization.streaming.runner import _write_component_artifacts
  from cache_dit.quantization.streaming.writer import ShardedSafetensorsWriter
  from cache_dit.quantization.serialization import _class_ref
  from cache_dit.models.pipelines.magi2.formal_transformer import Magi2FormalTransformer

  config, shell, quantize_config, binding = _formal_streaming_binding(0)
  shell.shard_for_tp(Magi2ParallelGroup(None, 8, 0, replicated_sequence=True))
  component_dir = tmp_path / "rank0"
  component_dir.mkdir()
  journal = StreamingJournal.create(
    component_dir,
    component="transformer",
    tp_size=8,
    tp_rank=0,
    shard_size_bytes=128 * 1024 ** 2,
    digests=binding.digests(),
  )
  writer = ShardedSafetensorsWriter(
    component_dir,
    128 * 1024 ** 2,
    on_file_written=journal.record_file,
  )
  payload = _empty_payload()
  packed_path = "block.layers.0.mlp.moe_mlp"
  for key, (shape, dtype_name) in binding.target_specs.items():
    if key.startswith(f"{packed_path}."):
      tensor = payload[key.removeprefix(f"{packed_path}.")]
    else:
      dtype = getattr(torch, dtype_name.removeprefix("torch."))
      tensor = torch.empty(shape, dtype=dtype)
    writer.add(key, tensor)
  writer.close()
  packed_files = [
    record for record in journal.files if any(
      item.key.startswith(f"{packed_path}.") for item in record.tensors)
  ]
  assert len(packed_files) > 1
  journal.mark_completed()
  write_index(component_dir, journal.files)
  _write_component_artifacts(
    component="transformer",
    component_dir=component_dir,
    shell=shell,
    class_ref=_class_ref(Magi2FormalTransformer),
    component_config=config.to_dict(),
    config=quantize_config,
    binding=binding,
    journal=journal,
    shard_size_bytes=128 * 1024 ** 2,
  )

  calls = []

  def _forbidden(*args, **kwargs):
    calls.append(1)
    raise AssertionError("direct packed loading must not quantize, densify or call prepare_weights")

  monkeypatch.setattr(mp, "_load_prepare_fn", _forbidden)
  monkeypatch.setattr(mp, "pack_sm120_nvfp4_experts", _forbidden)
  monkeypatch.setattr(dispatch, "quantize", _forbidden)
  with torch.device("meta"):
    packed_shell = Magi2FormalTransformer.from_config(config.to_dict())
  spy = _AllocSpy()
  with spy:
    loaded = load_magi2_packed_component(
      packed_shell,
      component_dir,
      json.loads((component_dir / "component_manifest.json").read_text()),
      torch.device("cpu"),
      0,
      weights_cls=_StubWeights,
      allow_unverified=True,
    )
  assert calls == []
  assert spy.bank_allocs == []
  moe = loaded.layers[0].mlp.moe_mlp
  mp.assert_packed_ready(moe)
  assert moe._magi2_packed_weights.router3 is moe.router3
  for key in mp.MAGI2_PACKED_PAYLOAD_KEYS:
    assert _bitwise_equal(getattr(moe, key), payload[key])
  for tensor in loaded.state_dict().values():
    assert tensor.device.type == "cpu"
  assert loaded.layers[0].attention.q_norm.weight.dtype == torch.float32
  assert loaded.layers[0].attention.linear_g.weight.dtype == torch.float32

  # Invalid FP32 metadata must be rejected before the fresh shell is irreversibly sharded.
  index_path = component_dir / "streaming_index.json"
  index = json.loads(index_path.read_text(encoding="utf-8"))
  index["tensors"]["block.layers.0.attention.linear_g.weight"]["dtype"] = "torch.bfloat16"
  index_path.write_text(json.dumps(index), encoding="utf-8")
  with torch.device("meta"):
    invalid_shell = Magi2FormalTransformer.from_config(config.to_dict())
  with pytest.raises(ValueError, match="inconsistent byte size"):
    load_magi2_packed_component(
      invalid_shell,
      component_dir,
      json.loads((component_dir / "component_manifest.json").read_text()),
      torch.device("cpu"),
      0,
      weights_cls=_StubWeights,
      allow_unverified=True,
    )
  assert invalid_shell.block._is_tp_sharded is False


def test_formal_streaming_metadata_requires_exact_fp32_dtype():
  """Formal loader metadata never applies the generic native float-to-BF16 compatibility rule."""

  from cache_dit.quantization.streaming.magi2 import _validate_loaded_metadata

  with pytest.raises(ValueError, match="expected"):
    _validate_loaded_metadata(
      "block.layers.0.attention.q_norm.weight",
      {
        "shape": [8],
        "dtype": "torch.bfloat16"
      },
      {"block.layers.0.attention.q_norm.weight": ((8, ), "torch.float32")},
    )


def _write_formal_tp8_source(root):
  """Write a one-layer formal source with full D512 banks, filled with finite constants."""

  from safetensors.torch import save_file

  from cache_dit.models.pipelines.magi2.formal_binding import expected_formal_source_shapes
  from cache_dit.models.pipelines.magi2.formal_configuration import Magi2FormalConfig

  moe = dataclasses.replace(Magi2FormalMoEConfig(), layers=(0, ))
  config = dataclasses.replace(
    Magi2FormalConfig(),
    num_layers=1,
    multimodal_layers=(),
    moe=moe,
  )
  transformer = root / "transformer"
  transformer.mkdir(parents=True)
  state = {}
  for key, (shape, dtype) in expected_formal_source_shapes(config).items():
    tensor = torch.empty(shape, dtype=dtype)
    tensor.fill_(0.01)
    state[key] = tensor
  save_file(state, str(transformer / "model.safetensors"))
  (transformer / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
  (root / "model_index.json").write_text(json.dumps({
    "_class_name":
    "Magi2FormalPipeline",
    "transformer": [
      "cache_dit.models.pipelines.magi2.formal_transformer",
      "Magi2FormalTransformer",
    ],
  }),
                                         encoding="utf-8")
  return config


def _formal_tp8_streaming_worker(rank, world_size, root):
  """Convert and reload one formal rank, then compare against an independent packed reference."""

  import traceback
  from types import SimpleNamespace

  import torch.distributed as dist

  from cache_dit.models.pipelines.magi2.formal_transformer import Magi2FormalTransformer
  from cache_dit.quantization import dispatch
  from cache_dit.quantization.config import QuantizeConfig
  from cache_dit.quantization.serialization import load_quantized_pipeline_components
  from cache_dit.quantization.streaming.binding import CopyJob, SourceWeightIndex
  from cache_dit.quantization.streaming.magi2 import build_magi2_binding
  from cache_dit.quantization.streaming.runner import ResourceMonitor, SourceReader, run_streaming_conversion

  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  os.environ["WORLD_SIZE"] = str(world_size)
  try:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    quantize_config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4")
    real_pack = mp.pack_sm120_nvfp4_experts
    retained = []

    def _capture_pack(*args, **kwargs):
      payload = real_pack(*args, **kwargs)
      retained.append(payload)
      return payload

    mp.pack_sm120_nvfp4_experts = _capture_pack
    args = SimpleNamespace(
      streaming=True,
      model_path=str(root),
      save_dir=str(root),
      torch_dtype="bfloat16",
      streaming_output_shard_size=128 * 1024 ** 2,
      resume=False,
      tp_size=8,
      device=device,
    )
    summary = run_streaming_conversion(
      args,
      config=quantize_config,
      dist=dist,
      rank=rank,
      device=device,
    )
    assert len(retained) == 1
    assert summary["components"]["transformer"]["packed_layers"] == 1
    initial_output_digest = summary["components"]["transformer"]["output_digest"]
    dist.barrier()

    # Remove the expert_2 shard and every later file. The resume must retain and compare the
    # already-written FP8 expert_1 scales, recompute the partial packed job, and reproduce bytes.
    from cache_dit.quantization.streaming.journal import StreamingJournal

    top_manifest = root / "quant_manifest.json"
    top_backup = root / "quant_manifest.before_resume.json"
    if rank == 0:
      top_manifest.rename(top_backup)
    dist.barrier()
    component_dir = root / "cache_dit_quant" / "transformer" / "tp8" / f"rank{rank}"
    journal = StreamingJournal.load(component_dir)
    files = journal.files
    cut = next(index for index, record in enumerate(files) if any(
      item.key.endswith(".expert_2") for item in record.tensors))
    removed = files[cut:]
    journal.payload["files"] = [record.to_dict() for record in files[:cut]]
    journal.payload["completed"] = False
    journal.payload["output_bytes"] = sum(item.bytes for record in files[:cut]
                                          for item in record.tensors)
    journal.payload["digests"]["output"] = ""
    journal.save()
    for record in removed:
      (component_dir / record.name).unlink()
    dist.barrier()
    args.resume = True
    summary = run_streaming_conversion(
      args,
      config=quantize_config,
      dist=dist,
      rank=rank,
      device=device,
    )
    resumed = summary["components"]["transformer"]
    assert resumed["recomputed_partial_jobs"] == 1
    assert resumed["resume_existing_keys"] > 0
    assert resumed["output_digest"] == initial_output_digest
    assert len(retained) == 2
    for key in mp.MAGI2_PACKED_PAYLOAD_KEYS:
      assert _bitwise_equal(retained[0][key], retained[1][key])
    if rank == 0:
      top_backup.unlink()
    dist.barrier()

    load_calls = []

    def _forbidden(*args, **kwargs):
      load_calls.append(1)
      raise AssertionError("packed reload/forward called prepare, quantize or densify")

    mp.pack_sm120_nvfp4_experts = _forbidden
    mp._load_prepare_fn = _forbidden
    dispatch.quantize = _forbidden
    monitor = ResourceMonitor(device)
    spy = _AllocSpy()
    with spy:
      loaded = load_quantized_pipeline_components(
        root,
        tp_size=8,
        tp_rank=rank,
        device=device,
      )["transformer"]
      assert loaded.packed_experts is True
      assert list(loaded.layers[0].mlp.moe_mlp.parameters()) == []

      source_config = Magi2FormalTransformer.load_config(root / "transformer")
      source_config["packed_experts"] = True
      with torch.device("meta"):
        reference = Magi2FormalTransformer.from_config(source_config)
      source_index = SourceWeightIndex.load(root / "transformer")
      binding = build_magi2_binding(
        component="transformer",
        shell=reference,
        config=quantize_config,
        source_index=source_index,
        tp_size=8,
        tp_rank=rank,
        component_config_digest="reference",
      )
      reference.shard_for_tp(Magi2ParallelGroup(None, 8, rank, replicated_sequence=True))
      reader = SourceReader(source_index)
      for job in binding.jobs:
        if not isinstance(job, CopyJob):
          continue
        record = job.record
        tensor = reader.read(record.source_key, record.slices).to(device)
        parent_name, _, child_name = record.target_key.rpartition(".")
        parent = reference.get_submodule(parent_name) if parent_name else reference
        if child_name in parent._parameters:
          parent._parameters[child_name] = torch.nn.Parameter(tensor, requires_grad=False)
        else:
          parent._buffers[child_name] = tensor
      reader.close()
      path = "block.layers.0.mlp.moe_mlp"
      mp.from_packed(
        reference.get_submodule(path),
        binding.packed_layers[path],
        retained[0],
        device=device,
      )
      reference.eval()

      generator = torch.Generator(device=device).manual_seed(3400 + rank)
      x = torch.randn(3, 64, generator=generator, device=device) * 0.02
      text = torch.randn(1, 5120, generator=generator, device=device) * 0.02
      coords = torch.zeros(3, 10, device=device)
      coords[:, 0] = torch.arange(3, device=device)
      coords[:, 4:7] = 1.0
      coords[:, 7:10] = 1.0
      modality = torch.tensor([0, 1, 2], device=device)
      time_features = torch.randn(3, 64, generator=generator, device=device) * 0.02
      with torch.no_grad():
        expected = reference(x, text, coords, modality, time_features, 3)
        actual = loaded(x, text, coords, modality, time_features, 3)
      assert _bitwise_equal(actual, expected)
      assert torch.isfinite(actual).all()
      monitor.sample()
    assert load_calls == []
    assert spy.bank_allocs == []
    resources = monitor.finish()
    resources["prepare_quantize_densify_calls"] = len(load_calls)
    resources["bf16_expert_bank_allocations"] = len(spy.bank_allocs)
    resources["bitwise_forward_parity"] = True
    result_dir = root / ".tmp-stream-tp8-results"
    result_dir.mkdir(exist_ok=True)
    (result_dir / f"rank{rank}.json").write_text(json.dumps({
      "rank":
      rank,
      "conversion":
      summary["components"]["transformer"]["resources"],
      "load_and_forward":
      resources,
    }),
                                                 encoding="utf-8")
    dist.barrier()
    if rank == 0:
      try:
        load_quantized_pipeline_components(root, tp_size=4, tp_rank=0, device=device)
      except ValueError as error:
        assert "converted for tp=8" in str(error)
      else:
        raise AssertionError("wrong TP topology was not rejected")
      missing = root / "cache_dit_quant" / "transformer" / "tp8" / "rank7" / \
          "component_manifest.json"
      hidden = missing.with_suffix(".hidden")
      missing.rename(hidden)
      try:
        try:
          load_quantized_pipeline_components(root, tp_size=8, tp_rank=0, device=device)
        except FileNotFoundError as error:
          assert "rank7" in str(error)
        else:
          raise AssertionError("missing rank7 was not rejected")
      finally:
        hidden.rename(missing)
    dist.barrier()
  except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()


def test_formal_tp8_streaming_conversion_direct_load_and_forward(tmp_path):
  """Eight SM120 ranks convert, directly reload, and bitwise-match a packed formal reference."""

  if os.environ.get("CACHE_DIT_MAGI2_GPU_TESTS") != "1":
    pytest.skip("MAGI-2 GPU tests are opt-in; set CACHE_DIT_MAGI2_GPU_TESTS=1 to run")
  if torch.cuda.device_count() < 8:
    pytest.skip("formal packed streaming TP8 requires eight CUDA devices")
  available, reason = _fixed_flashinfer_available()
  if not available:
    pytest.skip(reason)
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = "29734"
  _write_formal_tp8_source(tmp_path)
  torch.multiprocessing.spawn(
    _formal_tp8_streaming_worker,
    args=(8, tmp_path),
    nprocs=8,
    join=True,
  )
  results = [
    json.loads((tmp_path / ".tmp-stream-tp8-results" / f"rank{rank}.json").read_text())
    for rank in range(8)
  ]
  assert all(item["load_and_forward"]["bitwise_forward_parity"] for item in results)
  assert all(item["load_and_forward"]["prepare_quantize_densify_calls"] == 0 for item in results)
  print(
    "[formal TP8 streaming] ranks=8 bitwise_parity=true "
    f"load_rss_peak_gib={max(item['load_and_forward']['cpu_peak_rss_bytes'] for item in results) / 2 ** 30:.2f} "
    f"load_cuda_peak_gib={max(item['load_and_forward']['cuda_peak_allocated_bytes'] for item in results) / 2 ** 30:.2f}"
  )
