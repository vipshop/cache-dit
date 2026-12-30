import ast
import dataclasses
import importlib
import importlib.util
import json
import pathlib
import types
import warnings
from types import SimpleNamespace

import pytest
import torch

import cache_dit
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern
from cache_dit.caching.v2.contracts import BlockContract, V2Contract
from cache_dit.caching.v2.coordinator import BlockCoordinator
from cache_dit.normalization import (
  InstrumentationRecord,
  ModelNormalizer,
  ModelTargetSpec,
  NormalizationContext,
  NormalizationGuardError,
  NormalizationPass,
  NormalizationRecipe,
  NormalizationRegistry,
  NormalizedModelContract,
  PassCapabilities,
  PassRef,
  SurfaceFingerprintMismatch,
  register_normalization_pass,
  surface_signature_baseline_digest,
  surface_signature_digest,
  sync_normalization_record,
  validate_normalization_record,
  validate_surface_compatibility,
)


class _NormBlock(torch.nn.Module):

  def __init__(self, index=0):
    super().__init__()
    self.index = index
    self.calls = 0

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    self.calls += 1
    hidden = hidden_states * 0.9 + 0.01 * (self.index + 1)
    if encoder_hidden_states is not None:
      encoder_hidden_states = encoder_hidden_states * 0.95
    return hidden, encoder_hidden_states


class _NormTransformer(torch.nn.Module):

  def __init__(self, blocks=3):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_NormBlock(i) for i in range(blocks)])

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      hidden, encoder = block(hidden_states=hidden, encoder_hidden_states=encoder, **kwargs)
    return hidden, encoder


class _BlockStackTransformer(torch.nn.Module):

  def __init__(self, blocks):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(blocks)

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    hidden = hidden_states
    encoder = encoder_hidden_states
    for block in self.transformer_blocks:
      hidden, encoder = block(hidden_states=hidden, encoder_hidden_states=encoder, **kwargs)
    return hidden, encoder


class _LinearBlock(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.linear = torch.nn.Linear(32, 32)

  def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
    return self.linear(hidden_states), encoder_hidden_states


class FluxTransformerBlock(torch.nn.Module):

  def forward(self,
              hidden_states,
              encoder_hidden_states,
              temb,
              image_rotary_emb=None,
              joint_attention_kwargs=None):
    return hidden_states, encoder_hidden_states


class FluxSingleTransformerBlock(torch.nn.Module):

  def forward(self,
              hidden_states,
              encoder_hidden_states,
              temb,
              image_rotary_emb=None,
              joint_attention_kwargs=None):
    return hidden_states, encoder_hidden_states


class QwenImage21TransformerBlock(torch.nn.Module):

  def forward(self,
              hidden_states,
              modulation,
              rotary_emb=None,
              attention_mask=None,
              target_token_mask=None,
              layer_cache=None,
              kv_cache_mode=None,
              cache_write_slice=None,
              segments=None,
              key_valid=None):
    return hidden_states


def _plain_contract(surface_id="test.surface"):
  return V2Contract(normalized_surface=NormalizedModelContract(surface_id=surface_id))


def _normalize_without_passes(model, surface_id="test.surface"):
  return ModelNormalizer().normalize(model, (), surface_id=surface_id)


def _install_sanctioned_fused_patch(block, *, forward_func, pass_name, original_attr):
  original = block.forward
  setattr(block, original_attr, original)
  block._svdq_fused_mlp_pass = pass_name
  block._svdq_fused_w8a8_patch = True
  block.forward = types.MethodType(forward_func, block)
  return original


_TORCH_TARGET = ModelTargetSpec(
  source_package=_NormTransformer.__module__.split(".", 1)[0],
  module_path=_NormTransformer.__module__,
  qualified_class="_NormTransformer",
)


@register_normalization_pass
class _SignatureNormalizer(NormalizationPass):
  name = "test.signature"
  version = 1
  target = _TORCH_TARGET
  capabilities = PassCapabilities(
    modes=frozenset({"v2-normalized"}),
    scope="instance",
    topology="preserve",
    reversible=True,
    state_dict_policy="unchanged",
  )

  def preflight(self, model, ctx: NormalizationContext):
    pass

  def apply(self, model, ctx: NormalizationContext):
    original = model.forward
    had_forward = "forward" in model.__dict__
    old_forward = model.__dict__.get("forward")

    def normalized_forward(self, hidden_states, encoder_hidden_states=None, marker=None, **kwargs):
      return original(hidden_states=hidden_states,
                      encoder_hidden_states=encoder_hidden_states,
                      **kwargs)

    normalized_forward._cache_dit_normalization_pass = self.ref
    model.forward = normalized_forward.__get__(model, type(model))

    def undo():
      if had_forward:
        setattr(model, "forward", old_forward)
      elif "forward" in model.__dict__:
        delattr(model, "forward")

    return cache_dit.normalization.NormalizationToken(self.ref, (undo, ))

  def postflight(self, model, ctx, token):
    assert getattr(model.forward, "_cache_dit_normalization_pass", None) == self.ref


@dataclasses.dataclass(frozen=True)
class _BadStateNormalizer(_SignatureNormalizer):
  name = "test.bad_state"
  version = 1
  target = dataclasses.replace(_TORCH_TARGET, qualified_class="_NormTransformer")
  capabilities = dataclasses.replace(_SignatureNormalizer.capabilities,
                                     modes=frozenset({"v2-normalized"}))

  def apply(self, model, ctx):
    model.register_buffer("unexpected_buffer", torch.zeros(1))

    def undo():
      model._buffers.pop("unexpected_buffer", None)
      if "unexpected_buffer" in model.__dict__:
        delattr(model, "unexpected_buffer")

    return cache_dit.normalization.NormalizationToken(self.ref, (undo, ))

  def postflight(self, model, ctx, token):
    pass


@dataclasses.dataclass(frozen=True)
class _TopologyChangingNormalizer(_SignatureNormalizer):
  name = "test.topology_change"
  version = 1
  target = _TORCH_TARGET
  capabilities = dataclasses.replace(_SignatureNormalizer.capabilities,
                                     modes=frozenset({"v2-normalized"}))

  def apply(self, model, ctx):
    old_blocks = model.transformer_blocks
    model.transformer_blocks = torch.nn.ModuleList(list(old_blocks) + [_NormBlock(99)])
    return cache_dit.normalization.NormalizationToken(self.ref, ())

  def postflight(self, model, ctx, token):
    pass


class _SecondPass(_SignatureNormalizer):
  name = "test.second"
  version = 1


class _FailingPass(_SignatureNormalizer):
  name = "test.fail"
  version = 1

  def apply(self, model, ctx):
    raise RuntimeError("intentional second-pass failure")


def _norm_inputs(seed=0):
  generator = torch.Generator().manual_seed(seed)
  return dict(hidden_states=torch.randn(1, 3, 4, generator=generator),
              encoder_hidden_states=torch.randn(1, 3, 4, generator=generator))


def _normalized_contract(surface_id="test.surface", pass_ref=None):
  ref = pass_ref or PassRef("test.signature", 1)
  return NormalizedModelContract(surface_id=surface_id, required_passes=(ref, ))


def test_normalizer_is_idempotent_and_records_provenance():
  transformer = _NormTransformer()
  ctx = NormalizationContext(mode="v2-normalized", surface_id="test.surface")
  normalizer = ModelNormalizer()
  record = normalizer.normalize(transformer, (PassRef("test.signature", 1), ),
                                surface_id="test.surface",
                                context=ctx)
  assert record.surface_id == "test.surface"
  assert record.applied_passes == (PassRef("test.signature", 1), )
  assert transformer._cache_dit_normalization is record
  first_forward = transformer.forward
  record2 = normalizer.normalize(transformer, (PassRef("test.signature", 1), ),
                                 surface_id="test.surface",
                                 context=ctx)
  assert record2 is record
  assert transformer.forward == first_forward
  contract = V2Contract(normalized_surface=_normalized_contract("test.surface"))
  validate_normalization_record(transformer, contract)
  assert BlockContract(ForwardPattern.Pattern_0, contract).surface.surface_id == "test.surface"


def test_normalizer_guards_reject_instrumented_already_patched_and_bad_state():
  transformer = _NormTransformer()
  transformer._cache_dit_instrumentation = InstrumentationRecord(surface_id="test.surface")
  with pytest.raises(NormalizationGuardError, match="instrumentation"):
    ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                                surface_id="test.surface")
  del transformer._cache_dit_instrumentation

  transformer._is_cached = True
  transformer._cache_dit_v2_installer = object()
  with pytest.raises(NormalizationGuardError, match="actively cached"):
    ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                                surface_id="test.surface")
  del transformer._is_cached
  del transformer._cache_dit_v2_installer

  transformer._is_patched = True
  with pytest.raises(NormalizationGuardError, match="legacy PatchFunctor"):
    ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                                surface_id="test.surface")
  del transformer._is_patched

  transformer.forward = lambda *args, **kwargs: None
  with pytest.raises(NormalizationGuardError, match="instance-level forward"):
    ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                                surface_id="test.surface")
  del transformer.forward

  registry = NormalizationRegistry()
  registry.register(_BadStateNormalizer)
  bad_model = _NormTransformer()
  with pytest.raises(NormalizationGuardError, match="state_dict"):
    ModelNormalizer(registry).normalize(bad_model, (_BadStateNormalizer(), ),
                                        surface_id="test.surface")
  assert "unexpected_buffer" not in dict(bad_model.named_buffers())


def test_normalizer_guards_reject_target_mismatch_duplicate_and_topology_change():
  registry = NormalizationRegistry()
  registry.register(_SignatureNormalizer)
  with pytest.raises(ValueError, match="already registered"):
    registry.register(_SignatureNormalizer)

  class _OtherTransformer(_NormTransformer):
    pass

  # Same registered class qualname cannot be matched by a subclass from another class key.
  with pytest.raises(NormalizationGuardError, match="target mismatch"):
    ModelNormalizer(registry).normalize(_OtherTransformer(), (PassRef("test.signature", 1), ),
                                        surface_id="test.surface")

  transformer = _NormTransformer()
  with pytest.raises(NormalizationGuardError, match="block topology"):
    ModelNormalizer(registry).normalize(transformer, (_TopologyChangingNormalizer(), ),
                                        surface_id="test.surface")


def test_normalizer_fingerprint_mismatch_fails_closed():
  target = dataclasses.replace(_TORCH_TARGET, surface_fingerprint="not-the-current-fingerprint")
  pass_obj = _SignatureNormalizer()
  pass_obj.target = target
  with pytest.raises(SurfaceFingerprintMismatch, match="fingerprint changed"):
    ModelNormalizer().normalize(_NormTransformer(), (pass_obj, ), surface_id="test.surface")


def test_normalized_contract_validation_rejects_missing_or_stale_record():
  transformer = _NormTransformer()
  contract = V2Contract(normalized_surface=_normalized_contract("test.surface"))
  with pytest.raises(NormalizationGuardError, match="no NormalizationRecord"):
    validate_normalization_record(transformer, contract)

  ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                              surface_id="test.surface")
  validate_normalization_record(transformer, contract)
  wrong = V2Contract(normalized_surface=_normalized_contract("other.surface"))
  with pytest.raises(NormalizationGuardError, match="surface mismatch"):
    validate_normalization_record(transformer, wrong)

  stale = _NormTransformer()
  ModelNormalizer().normalize(stale, (PassRef("test.signature", 1), ), surface_id="test.surface")
  stale.register_buffer("extra_buffer", torch.zeros(1))
  with pytest.raises(NormalizationGuardError, match="state_dict keys changed"):
    validate_normalization_record(stale, contract)

  sync_normalization_record(stale, reason="test")
  validate_normalization_record(stale, contract)
  stale.register_buffer("another_buffer", torch.zeros(1))
  with pytest.raises(NormalizationGuardError, match="state_dict keys changed"):
    validate_normalization_record(stale, contract)


def test_quantize_refreshes_normalization_digest_for_structural_backend(monkeypatch):
  """`quantize()` must re-anchor the normalization record after replacing layers."""

  import sys
  from types import SimpleNamespace

  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.dispatch import quantize

  transformer = _NormTransformer()
  contract = V2Contract(normalized_surface=_normalized_contract("test.surface"))
  ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                              surface_id="test.surface")

  def fake_quantize_ao(module, config, **kwargs):
    module.register_buffer("packed_scale", torch.zeros(1))
    return module

  fake_backend = SimpleNamespace(quantize_ao=fake_quantize_ao)
  monkeypatch.setitem(sys.modules, "cache_dit.quantization.torchao", fake_backend)
  quantize(transformer, SimpleNamespace(backend=QuantizeBackend.TORCHAO))
  validate_normalization_record(transformer, contract)


def test_quantize_digest_refresh_keeps_surface_signature_guard(monkeypatch):
  """Digest refresh must not bypass a rewritten normalized block forward signature."""

  import sys
  from types import SimpleNamespace

  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.dispatch import quantize

  transformer = _NormTransformer()
  contract = V2Contract(normalized_surface=_normalized_contract("test.surface"))
  ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                              surface_id="test.surface")

  def fused_block_forward(*args, **kwargs):
    return args[1], None

  def fake_quantize_ao(module, config, **kwargs):
    module.transformer_blocks[0].forward = fused_block_forward
    return module

  monkeypatch.setitem(sys.modules, "cache_dit.quantization.torchao",
                      SimpleNamespace(quantize_ao=fake_quantize_ao))
  quantize(transformer, SimpleNamespace(backend=QuantizeBackend.TORCHAO))
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(transformer, contract)


def test_quantize_digest_refresh_allows_inner_block_fusion(monkeypatch):
  """Inner-module fusion outside top-level block forwards stays valid after refresh."""

  import sys
  from types import SimpleNamespace

  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.dispatch import quantize

  transformer = _NormTransformer()
  contract = V2Contract(normalized_surface=_normalized_contract("test.surface"))
  ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                              surface_id="test.surface")

  def fake_quantize_ao(module, config, **kwargs):
    block = module.transformer_blocks[0]
    block.ff = torch.nn.Linear(4, 4)
    block.ff.forward = lambda hidden: hidden
    return module

  monkeypatch.setitem(sys.modules, "cache_dit.quantization.torchao",
                      SimpleNamespace(quantize_ao=fake_quantize_ao))
  quantize(transformer, SimpleNamespace(backend=QuantizeBackend.TORCHAO))
  validate_normalization_record(transformer, contract)


def test_quantize_digest_refresh_is_skipped_without_normalization(monkeypatch):
  """Quantizing an unnormalized transformer must not create a normalization record."""

  import sys
  from types import SimpleNamespace

  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.dispatch import quantize

  transformer = _NormTransformer()

  def fake_quantize_ao(module, config, **kwargs):
    module.register_buffer("packed_scale", torch.zeros(1))
    return module

  monkeypatch.setitem(sys.modules, "cache_dit.quantization.torchao",
                      SimpleNamespace(quantize_ao=fake_quantize_ao))
  quantize(transformer, SimpleNamespace(backend=QuantizeBackend.TORCHAO))
  assert not hasattr(transformer, "_cache_dit_normalization")


def test_normalization_record_tracks_surface_signature_baseline():
  transformer = _NormTransformer()
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  assert record.post_surface_signature_digest
  assert record.surface_signature_baseline_digest == record.post_surface_signature_digest
  assert record.surface_signature_baseline_digest == surface_signature_baseline_digest(transformer)
  validate_normalization_record(transformer, contract)
  validate_normalization_record(transformer, contract)
  assert transformer._cache_dit_normalization is record


def test_sanctioned_fused_mlp_patches_use_baseline_attribution():
  from cache_dit.quantization.svdquant import fused_w8a8

  cases = (
    (FluxTransformerBlock, "fused_w8a8_flux_block_forward", "fused_gelu_mlp",
     "_svdq_fused_mlp_original_forward"),
    (FluxSingleTransformerBlock, "fused_w8a8_flux_single_block_forward", "fused_gelu_proj",
     "_svdq_fused_mlp_original_forward"),
    (QwenImage21TransformerBlock, "fused_w8a8_qwen_block_forward", "fused_swiglu_mlp",
     "_svdq_fused_mlp_block_original_forward"),
  )
  for block_cls, forward_name, pass_name, original_attr in cases:
    block = block_cls()
    transformer = _BlockStackTransformer([block])
    record = _normalize_without_passes(transformer)
    contract = _plain_contract()
    forward_func = getattr(fused_w8a8, forward_name)
    original = _install_sanctioned_fused_patch(block,
                                               forward_func=forward_func,
                                               pass_name=pass_name,
                                               original_attr=original_attr)
    assert surface_signature_digest(transformer) != record.post_surface_signature_digest
    assert surface_signature_baseline_digest(
      transformer) == record.surface_signature_baseline_digest
    validate_normalization_record(transformer, contract)
    block.forward = original
    for attr in ("_svdq_fused_mlp_pass", "_svdq_fused_w8a8_patch", original_attr):
      delattr(block, attr)
    validate_normalization_record(transformer, contract)


def test_sanctioned_fused_mlp_attribution_rejects_unauthorized_changes():
  from cache_dit.quantization.svdquant import fused_w8a8

  def unauthorized_forward(self, *args, **kwargs):
    return args[0], None

  def make_ready():
    block = FluxTransformerBlock()
    transformer = _BlockStackTransformer([block])
    record = _normalize_without_passes(transformer)
    contract = _plain_contract()
    _install_sanctioned_fused_patch(
      block,
      forward_func=fused_w8a8.fused_w8a8_flux_block_forward,
      pass_name="fused_gelu_mlp",
      original_attr="_svdq_fused_mlp_original_forward",
    )
    validate_normalization_record(transformer, contract)
    return transformer, block, contract, record

  transformer, block, contract, _ = make_ready()
  del block._svdq_fused_w8a8_patch
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(transformer, contract)

  transformer, block, contract, _ = make_ready()
  del block._svdq_fused_mlp_original_forward
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(transformer, contract)

  transformer, block, contract, _ = make_ready()
  block._svdq_fused_mlp_original_forward = FluxTransformerBlock().forward
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(transformer, contract)

  transformer, block, contract, _ = make_ready()
  block.forward = types.MethodType(unauthorized_forward, block)
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(transformer, contract)

  transformer, block, contract, _ = make_ready()

  def changed_original(self, hidden_states, extra=None):
    return hidden_states, None

  block._svdq_fused_mlp_original_forward = types.MethodType(changed_original, block)
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(transformer, contract)

  wrong_class_transformer = _BlockStackTransformer([_NormBlock()])
  wrong_block = wrong_class_transformer.transformer_blocks[0]
  _normalize_without_passes(wrong_class_transformer)
  _install_sanctioned_fused_patch(
    wrong_block,
    forward_func=fused_w8a8.fused_w8a8_flux_block_forward,
    pass_name="fused_gelu_mlp",
    original_attr="_svdq_fused_mlp_original_forward",
  )
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(wrong_class_transformer, _plain_contract())

  patched = FluxTransformerBlock()
  tampered = FluxTransformerBlock()
  transformer = _BlockStackTransformer([patched, tampered])
  _normalize_without_passes(transformer)
  contract = _plain_contract()
  _install_sanctioned_fused_patch(
    patched,
    forward_func=fused_w8a8.fused_w8a8_flux_block_forward,
    pass_name="fused_gelu_mlp",
    original_attr="_svdq_fused_mlp_original_forward",
  )
  validate_normalization_record(transformer, contract)
  tampered.forward = types.MethodType(unauthorized_forward, tampered)
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(transformer, contract)

  legacy = _NormTransformer()
  legacy_record = _normalize_without_passes(legacy)
  legacy._cache_dit_normalization = dataclasses.replace(legacy_record,
                                                        surface_signature_baseline_digest="")
  legacy.transformer_blocks[0].forward = types.MethodType(unauthorized_forward,
                                                          legacy.transformer_blocks[0])
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(legacy, _plain_contract())


def test_normalization_after_sanctioned_patch_and_clear_stays_valid():
  from cache_dit.quantization.svdquant import fused_w8a8
  from cache_dit.quantization.svdquant.fused_w8a8 import clear_fused_mlp_patches

  block = FluxTransformerBlock()
  original = _install_sanctioned_fused_patch(
    block,
    forward_func=fused_w8a8.fused_w8a8_flux_block_forward,
    pass_name="fused_gelu_mlp",
    original_attr="_svdq_fused_mlp_original_forward",
  )
  block._old_forward = block.forward
  block._hf_hook = object()
  block.forward = types.MethodType(lambda self, *args, **kwargs: self._old_forward(*args, **kwargs),
                                   block)
  transformer = _BlockStackTransformer([block])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  assert record.post_surface_signature_digest != record.surface_signature_baseline_digest
  validate_normalization_record(transformer, contract)
  clear_fused_mlp_patches(transformer)
  assert block.forward == original
  assert block._old_forward == original
  assert surface_signature_digest(transformer) == record.surface_signature_baseline_digest
  validate_normalization_record(transformer, contract)


def test_sync_normalization_record_is_idempotent_and_preserves_surface():
  transformer = _NormTransformer()
  record = _normalize_without_passes(transformer)
  assert sync_normalization_record(_NormTransformer(), reason="unnormalized") is None
  assert sync_normalization_record(transformer, reason="unchanged") is record
  transformer.register_buffer("packed_scale", torch.zeros(1))
  updated = sync_normalization_record(transformer, reason="keys_changed")
  assert updated is transformer._cache_dit_normalization
  assert updated is not record
  assert updated.state_dict_key_digest_after != record.state_dict_key_digest_after
  assert updated.post_surface_signature_digest == record.post_surface_signature_digest
  assert updated.surface_signature_baseline_digest == record.surface_signature_baseline_digest
  assert sync_normalization_record(transformer, reason="again") is updated
  validate_normalization_record(transformer, _plain_contract())
  with torch.inference_mode():
    assert sync_normalization_record(transformer, reason="inference") is updated
  transformer.transformer_blocks[0].forward = lambda *args, **kwargs: (args[0], None)
  sync_normalization_record(transformer, reason="after_tamper")
  with pytest.raises(NormalizationGuardError, match="model surface changed"):
    validate_normalization_record(transformer, _plain_contract())


def test_sanctioned_fused_mlp_attribution_table_matches_passes():
  from cache_dit.normalization import guards
  from cache_dit.quantization.svdquant import fused_w8a8, passes

  expected = {
    "fused_w8a8_flux_block_forward":
    ("FluxTransformerBlock", "fused_gelu_mlp", "_svdq_fused_mlp_original_forward"),
    "fused_w8a8_flux_single_block_forward":
    ("FluxSingleTransformerBlock", "fused_gelu_proj", "_svdq_fused_mlp_original_forward"),
    "fused_w8a8_qwen_block_forward":
    ("QwenImage21TransformerBlock", "fused_swiglu_mlp", "_svdq_fused_mlp_block_original_forward"),
  }
  assert guards._SANCTIONED_SVDQ_FUSED_MLP_FORWARDS == expected
  assert passes._PASS_MARKER == "_svdq_fused_mlp_pass"
  assert passes._W8A8_PATCH_MARKER == "_svdq_fused_w8a8_patch"
  for forward_name, (_, pass_name, original_attr) in expected.items():
    func = getattr(fused_w8a8, forward_name)
    assert func.__module__ == guards._SVDQ_FUSED_MLP_MODULE
    assert passes.get_pass(pass_name).name == pass_name
    assert original_attr.startswith("_svdq_fused_mlp_")


def test_quantize_digest_refresh_attributes_sanctioned_fused_mlp_patch(monkeypatch):
  import sys

  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.dispatch import quantize
  from cache_dit.quantization.svdquant import fused_w8a8

  block = FluxTransformerBlock()
  transformer = _BlockStackTransformer([block])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()

  def fake_quantize_ao(module, config, **kwargs):
    module.register_buffer("packed_scale", torch.zeros(1))
    _install_sanctioned_fused_patch(
      block,
      forward_func=fused_w8a8.fused_w8a8_flux_block_forward,
      pass_name="fused_gelu_mlp",
      original_attr="_svdq_fused_mlp_original_forward",
    )
    return module

  monkeypatch.setitem(sys.modules, "cache_dit.quantization.torchao",
                      SimpleNamespace(quantize_ao=fake_quantize_ao))
  quantize(transformer, SimpleNamespace(backend=QuantizeBackend.TORCHAO))
  updated = transformer._cache_dit_normalization
  assert updated is not record
  assert updated.state_dict_key_digest_after != record.state_dict_key_digest_after
  assert updated.surface_signature_baseline_digest == record.surface_signature_baseline_digest
  validate_normalization_record(transformer, contract)


def test_remove_quantization_stats_restores_surface_and_keeps_record_valid():
  from cache_dit.quantization.dispatch import remove_quantization_stats
  from cache_dit.quantization.svdquant import fused_w8a8

  block = FluxTransformerBlock()
  transformer = _BlockStackTransformer([block])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  original = _install_sanctioned_fused_patch(
    block,
    forward_func=fused_w8a8.fused_w8a8_flux_block_forward,
    pass_name="fused_gelu_mlp",
    original_attr="_svdq_fused_mlp_original_forward",
  )
  block._old_forward = block.forward
  block._hf_hook = object()
  block.forward = types.MethodType(lambda self, *args, **kwargs: self._old_forward(*args, **kwargs),
                                   block)
  validate_normalization_record(transformer, contract)
  remove_quantization_stats(transformer)
  assert block.forward == original
  assert block._old_forward == original
  assert transformer._cache_dit_normalization is record
  validate_normalization_record(transformer, contract)


def test_tensor_parallel_planner_refreshes_normalization_record(monkeypatch):
  import torch.distributed as dist
  from cache_dit.distributed.config import ParallelismConfig, force_native_tp_runtime
  from cache_dit.distributed.tensor_parallel import (
    LinearShardSpec,
    TPGroupRuntime,
    TPPlan,
    TPWeightPlan,
    apply_tensor_parallel_plan,
  )
  from cache_dit.distributed.transformers.register import TensorParallelismPlanner

  class _StubGroup:
    group_name = "stub_tp_group"

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)

  class _ShardPlanner(TensorParallelismPlanner):

    def _apply(self, transformer, parallelism_config, **kwargs):
      group = _StubGroup()
      apply_tensor_parallel_plan(
        transformer,
        TPPlan(
          TPWeightPlan(linear_specs={"transformer_blocks.0.linear": LinearShardSpec("colwise")})),
        group,
        runtime=TPGroupRuntime(group),
      )
      return transformer, []

  transformer = _BlockStackTransformer([_LinearBlock()])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  validate_normalization_record(transformer, contract)
  with force_native_tp_runtime():
    _ShardPlanner().apply(transformer, ParallelismConfig(tp_size=2))
  assert "transformer_blocks.0.linear.linear.weight" in transformer.state_dict()
  updated = transformer._cache_dit_normalization
  assert updated is not record
  assert updated.state_dict_key_digest_after != record.state_dict_key_digest_after
  validate_normalization_record(transformer, contract)
  transformer.register_buffer("unexpected", torch.zeros(1))
  with pytest.raises(NormalizationGuardError, match="state_dict keys changed"):
    validate_normalization_record(transformer, contract)


def test_legacy_tp_planner_refreshes_normalization_record():
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers.register import TensorParallelismPlanner

  class _LegacyPlanner(TensorParallelismPlanner):

    def _apply(self, transformer, parallelism_config, **kwargs):
      block = transformer.transformer_blocks[0]
      wrapper = torch.nn.Module()
      wrapper.linear = block.linear
      block.linear = wrapper
      return transformer, []

  transformer = _BlockStackTransformer([_LinearBlock()])
  record = _normalize_without_passes(transformer)
  _LegacyPlanner().apply(transformer, ParallelismConfig(tp_size=2))
  assert "transformer_blocks.0.linear.linear.weight" in transformer.state_dict()
  assert transformer._cache_dit_normalization is not record
  validate_normalization_record(transformer, _plain_contract())


def test_parallelize_transformer_choke_point_refreshes_normalization_record(monkeypatch):
  from diffusers.models.modeling_utils import ModelMixin
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers.dispatch import parallelize_transformer
  from cache_dit.distributed.transformers.register import (
    TensorParallelismPlanner,
    TensorParallelismPlannerRegister,
  )

  class _ParallelModel(ModelMixin):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_LinearBlock()])

    def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
      hidden = hidden_states
      encoder = encoder_hidden_states
      for block in self.transformer_blocks:
        hidden, encoder = block(hidden_states=hidden, encoder_hidden_states=encoder, **kwargs)
      return hidden, encoder

  class _Planner(TensorParallelismPlanner):

    def _apply(self, transformer, parallelism_config, **kwargs):
      block = transformer.transformer_blocks[0]
      wrapper = torch.nn.Module()
      wrapper.linear = block.linear
      block.linear = wrapper
      return transformer, []

  model = _ParallelModel()
  record = _normalize_without_passes(model)
  import cache_dit.distributed.transformers.dispatch as transformer_dispatch

  monkeypatch.setattr(transformer_dispatch, "_ensure_tp_planners_activated", lambda: None)
  monkeypatch.setattr(TensorParallelismPlannerRegister, "get_planner",
                      classmethod(lambda cls, transformer: _Planner))
  parallelize_transformer(model, ParallelismConfig(tp_size=2))
  assert model._cache_dit_normalization is not record
  validate_normalization_record(model, _plain_contract())


def test_tp_plan_exit_refreshes_normalization_record(monkeypatch):
  from cache_dit.distributed.config import ParallelismConfig, force_native_tp_runtime
  from cache_dit.distributed.transformers.register import TensorParallelismPlanner
  from cache_dit.quantization import presharded

  class _Planner(TensorParallelismPlanner):

    def _apply(self, transformer, parallelism_config, **kwargs):
      raise AssertionError("tp_plan path must not call _apply")

    def mesh(self, parallelism_config, **kwargs):
      return object()

  def fake_apply_tp_plan(transformer, tp_plan, mesh, tp_plan_override=None):
    transformer.register_buffer("tp_plan_applied", torch.zeros(1))
    return 1

  monkeypatch.setattr(presharded, "apply_tp_plan", fake_apply_tp_plan)
  transformer = _BlockStackTransformer([_LinearBlock()])
  transformer._cache_dit_tp_plan = {
    "tp_size": 2,
    "sequence_layout": "replicated",
    "layers": {},
  }
  record = _normalize_without_passes(transformer)
  with force_native_tp_runtime():
    _Planner().apply(transformer, ParallelismConfig(tp_size=2))
  assert "tp_plan_applied" in transformer.state_dict()
  assert transformer._cache_dit_normalization is not record
  validate_normalization_record(transformer, _plain_contract())


def test_svdq_wNaN_quantize_refreshes_normalization_record(monkeypatch):
  from cache_dit.quantization.svdquant import ptq, wNaN

  transformer = _BlockStackTransformer([_LinearBlock()])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  config = SimpleNamespace(
    quant_type="svdq_fp8_r4_dq",
    serialize_to=None,
    calibrate_fn=None,
    is_svdq=lambda: True,
    get_svdq_precision=lambda: "fp8",
    is_svdq_dq=lambda: True,
    is_svdq_dq_few_shot=lambda: False,
    get_svdq_kwargs=lambda: {
      "smooth_strategy": "identity",
      "fused_mlp": False,
    },
  )
  context = SimpleNamespace(
    root_module=transformer,
    quantize_config=config,
    candidate_layer_names=["transformer_blocks.0.linear"],
    linear_layer_names=["transformer_blocks.0.linear"],
    skipped_reasons=[],
    svdq_kwargs={
      "smooth_strategy": "identity",
      "fused_mlp": False,
    },
    rank=4,
    precision="fp8",
    exclude_layers=[],
    verbose=False,
    regional_quantize=False,
    repeated_blocks=None,
  )
  monkeypatch.setattr(ptq.SVDQPTQContext, "from_config",
                      classmethod(lambda cls, module, quantize_config: context))
  monkeypatch.setattr(ptq, "_resolve_svdq_quantize_device",
                      lambda module, kwargs: torch.device("cpu"))
  monkeypatch.setattr(ptq, "_maybe_collect_svdq_garbage", lambda device: None)
  monkeypatch.setattr(ptq, "_log_quantize_summary", lambda *args, **kwargs: None)

  def fake_quantize_linear(linear, captured, **kwargs):
    packed = torch.nn.Module()
    packed.register_buffer("qweight", torch.zeros(1))
    return packed

  result = wNaN._quantize_svdq_wNaN(transformer, config, fake_quantize_linear, "fp8")
  assert result is transformer
  assert "transformer_blocks.0.linear.qweight" in transformer.state_dict()
  updated = transformer._cache_dit_normalization
  assert updated is not record
  assert updated.state_dict_key_digest_after != record.state_dict_key_digest_after
  validate_normalization_record(transformer, contract)


def test_svdq_w4a4_quantize_refreshes_normalization_record(monkeypatch):
  from cache_dit.quantization.svdquant import ptq, wNa4

  transformer = _BlockStackTransformer([_LinearBlock()])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  config = SimpleNamespace(
    quant_type="svdq_int4_r32_dq",
    serialize_to=None,
    calibrate_fn=None,
    is_svdq=lambda: True,
    is_svdq_dq=lambda: True,
    is_svdq_dq_few_shot=lambda: False,
    get_svdq_kwargs=lambda: {
      "smooth_strategy": "identity",
      "fused_mlp": False,
    },
    observer=None,
    backend="cache_dit",
  )
  context = SimpleNamespace(
    root_module=transformer,
    quantize_config=config,
    svdq_kwargs={
      "smooth_strategy": "identity",
      "fused_mlp": False,
    },
    rank=32,
    precision="int4",
    exclude_layers=[],
    regional_quantize=False,
    repeated_blocks=None,
    verbose=False,
    skipped_reasons=[],
  )
  monkeypatch.setattr(ptq.SVDQPTQContext, "from_config",
                      classmethod(lambda cls, module, quantize_config: context))
  monkeypatch.setattr(ptq, "_resolve_svdq_quantize_device",
                      lambda module, kwargs: torch.device("cpu"))
  monkeypatch.setattr(ptq, "_maybe_collect_svdq_garbage", lambda device: None)
  monkeypatch.setattr(ptq, "_log_quantize_summary", lambda *args, **kwargs: None)

  def fake_quantize_context_layers(module,
                                   context,
                                   *,
                                   quantize_device,
                                   activation_spans=None,
                                   resolved_smooth_scales=None):
    module.register_buffer("w4a4_packed", torch.zeros(1))
    return module, ["transformer_blocks.0.linear"]

  monkeypatch.setattr(ptq, "_quantize_context_layers", fake_quantize_context_layers)
  result = wNa4._quantize_svdq_w4a4(transformer, config)
  assert result is transformer
  assert "w4a4_packed" in transformer.state_dict()
  updated = transformer._cache_dit_normalization
  assert updated is not record
  validate_normalization_record(transformer, contract)


def test_svdq_few_shot_materialization_refreshes_normalization_record(monkeypatch):
  from cache_dit.quantization.svdquant import ptq

  transformer = _BlockStackTransformer([_LinearBlock()])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  config = SimpleNamespace(quant_type="svdq_int4_r4_dq", backend="cache_dit")
  context = SimpleNamespace(
    root_module=transformer,
    quantize_config=config,
    svdq_kwargs={
      "fused_mlp": False,
      "few_shot_auto_compile": False,
    },
    exclude_layers=[],
    skipped_reasons=[],
  )
  controller = ptq.SVDQFewShotRuntimeController(context=context,
                                                quantize_device=torch.device("cpu"))
  monkeypatch.setattr(ptq, "_resolve_few_shot_smooth_scales", lambda *args, **kwargs: {})
  monkeypatch.setattr(ptq, "_maybe_collect_svdq_garbage", lambda device: None)
  monkeypatch.setattr(ptq, "_log_quantize_summary", lambda *args, **kwargs: None)

  def fake_quantize_context_layers(module, context, *, quantize_device, activation_spans,
                                   resolved_smooth_scales):
    module.register_buffer("svdq_packed", torch.zeros(1))
    return module, ["transformer_blocks.0.linear"]

  monkeypatch.setattr(ptq, "_quantize_context_layers", fake_quantize_context_layers)
  controller._finalize_runtime_quantization(transformer)
  updated = transformer._cache_dit_normalization
  assert updated is not record
  validate_normalization_record(transformer, contract)


def test_svdq_load_refreshes_normalization_record(monkeypatch):
  from cache_dit.quantization.svdquant import ptq
  from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear

  transformer = _BlockStackTransformer([_LinearBlock()])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  layer = SVDQW8A8Linear(32, 32, rank=32, bias=True)
  tensors = {
    f"transformer_blocks.0.linear.{key}": value
    for key, value in layer.state_dict().items()
  }
  payload = {
    "format": "cache_dit_svdq_ptq",
    "version": ptq._SVDQ_FORMAT_VERSION,
    "quant_type": "svdq_fp8_r32_dq",
    "rank": 32,
    "precision": "fp8",
    "quantized_layer_names": ["transformer_blocks.0.linear"],
    "svdq_kwargs": {
      "smooth_strategy": "identity",
      "fused_mlp": False,
    },
  }
  monkeypatch.setattr(
    ptq,
    "_resolve_load_path",
    lambda path: SimpleNamespace(checkpoint_path="fake.safetensors", quant_config_snapshot=None),
  )
  monkeypatch.setattr(ptq, "_load_serialized_checkpoint", lambda path: (tensors, payload))
  monkeypatch.setattr(ptq, "_log_load_summary", lambda *args, **kwargs: None)
  result = ptq.load_svdq(transformer, "fake.safetensors")
  assert result is transformer
  assert "transformer_blocks.0.linear.qweight" in transformer.state_dict()
  updated = transformer._cache_dit_normalization
  assert updated is not record
  assert updated.state_dict_key_digest_after != record.state_dict_key_digest_after
  validate_normalization_record(transformer, contract)


def test_load_quantized_component_refreshes_normalization_record(tmp_path, monkeypatch):
  from cache_dit.quantization import serialization

  transformer = _BlockStackTransformer([_LinearBlock()])
  record = _normalize_without_passes(transformer)
  contract = _plain_contract()
  component_dir = tmp_path / "component"
  component_dir.mkdir()
  manifest = {
    "format": serialization._COMPONENT_FORMAT,
    "version": serialization._MANIFEST_VERSION,
    "serialization": "native_fp8",
  }
  (component_dir / "component_manifest.json").write_text(json.dumps(manifest))

  def fake_load_native(module, component_dir, manifest, device, **kwargs):
    module.register_buffer("native_packed", torch.zeros(1))
    return module

  monkeypatch.setattr(serialization, "_load_native_component", fake_load_native)
  result = serialization.load_quantized_component(transformer, component_dir)
  assert result is transformer
  assert "native_packed" in transformer.state_dict()
  updated = transformer._cache_dit_normalization
  assert updated is not record
  assert updated.state_dict_key_digest_after != record.state_dict_key_digest_after
  validate_normalization_record(transformer, contract)


def test_normalization_passes_package_does_not_eagerly_import_qwen21(monkeypatch):
  import sys

  from cache_dit.normalization import passes as passes_package

  monkeypatch.setitem(sys.modules, "cache_dit.normalization.passes.qwen_image21", None)
  assert importlib.reload(passes_package) is passes_package


def test_normalization_package_has_no_dependency_on_caching_or_distributed():
  package_root = pathlib.Path(cache_dit.normalization.__file__).resolve().parent
  forbidden = (
    "cache_dit.caching",
    "cache_dit.distributed",
    "cache_dit.quantization",
    "cache_dit.cli",
    "cache_dit.ray",
    "cache_dit.models",
  )
  violations = []
  for path in sorted(package_root.rglob("*.py")):
    relative = path.relative_to(package_root.parent).with_suffix("")
    package = "cache_dit." + ".".join(relative.parts[:-1])
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
      target = None
      if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level:
          target = importlib.util.resolve_name("." * node.level + module, package)
        else:
          target = module
      elif isinstance(node, ast.Import):
        for alias in node.names:
          target = alias.name
          if any(target == item or target.startswith(item + ".") for item in forbidden):
            violations.append((str(path), target))
      if target and any(target == item or target.startswith(item + ".") for item in forbidden):
        violations.append((str(path), target))
  assert violations == []
  assert importlib.util.resolve_name("...caching",
                                     "cache_dit.normalization.passes") == "cache_dit.caching"


def test_normalizer_uses_tags_stale_record_and_missing_parallel_pass():
  from cache_dit.normalization import ensure_parallel_normalization, QWEN_IMAGE21_CACHE_PASS
  from cache_dit.normalization.passes.qwen_image21 import (
    QwenImage21CPNormalizer,
    QwenImage21CacheNormalizer,
  )

  assert QwenImage21CacheNormalizer().uses == frozenset({"cache"})
  assert QwenImage21CacheNormalizer().ref == QWEN_IMAGE21_CACHE_PASS
  assert QwenImage21CPNormalizer().uses == frozenset({"cp"})

  ref = PassRef("test.signature", 1)
  model = _NormTransformer()
  ModelNormalizer().normalize(model, (ref, ), surface_id="test.surface")
  contract = V2Contract(normalized_surface=_normalized_contract("test.surface", ref))
  model.forward = lambda *args, **kwargs: None
  with pytest.raises(NormalizationGuardError, match="surface changed"):
    validate_normalization_record(model, contract)

  topology_model = _NormTransformer()
  ModelNormalizer().normalize(topology_model, (ref, ), surface_id="test.surface")
  topology_model.transformer_blocks.append(_NormBlock(9))
  with pytest.raises(NormalizationGuardError, match="block topology changed"):
    validate_normalization_record(topology_model, contract)

  fallback_calls = []
  with pytest.raises(NormalizationGuardError, match="refusing to fall back"):
    ensure_parallel_normalization(
      model,
      PassRef("test.missing_parallel", 1),
      legacy_fallback=lambda: fallback_calls.append("legacy"),
    )
  assert fallback_calls == []

  with pytest.raises(NormalizationGuardError, match="legacy_fallback.*surface_id"):
    ensure_parallel_normalization(_NormTransformer(), ref)


def test_legacy_patch_functors_module_removed_and_v1_lowering_is_silent():
  for module_name in (
      "cache_dit.caching.patch_functors",
      "cache_dit.caching.patch_functors._shim",
      "cache_dit.caching.patch_functors.functor_flux",
  ):
    with pytest.raises(ModuleNotFoundError, match="cache_dit.caching.patch_functors"):
      importlib.import_module(module_name)
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    from cache_dit.caching.v1.lowering import FluxPatchFunctor
  assert not any("patch_functors" in str(item.message) for item in caught)
  assert FluxPatchFunctor.__name__ == "FluxPatchFunctor"
  from cache_dit.normalization.passes.flux import FluxCacheNormalizer

  assert FluxPatchFunctor.normalizer_cls is FluxCacheNormalizer


def test_v1_lowering_falls_back_when_a_pass_module_import_fails(monkeypatch):
  from cache_dit.caching.v1 import lowering

  monkeypatch.delitem(lowering.__dict__, "FluxPatchFunctor", raising=False)

  def fail_build(*args, **kwargs):
    raise ImportError("requires latest diffusers")

  monkeypatch.setattr(lowering, "_build_legacy_functor", fail_build)
  functor_cls = lowering.FluxPatchFunctor
  assert functor_cls is lowering.ImportErrorPatchFunctor

  class _DiffusersNormTransformer(_NormTransformer):
    pass

  _DiffusersNormTransformer.__module__ = "diffusers.models.transformers.transformer_test"
  with pytest.raises(ImportError, match="requires latest diffusers"):
    functor_cls().apply(_DiffusersNormTransformer())


def test_v1_lowering_unknown_attribute_raises_attribute_error():
  from cache_dit.caching.v1 import lowering

  with pytest.raises(AttributeError, match="has no attribute 'MissingPatchFunctor'"):
    getattr(lowering, "MissingPatchFunctor")


def test_v1_lowering_exports_every_legacy_class_forwarding_to_normalization_passes():
  from cache_dit.caching.v1 import lowering

  assert cache_dit.PatchFunctor is lowering.PatchFunctor
  legacy_names = {
    name
    for name in lowering.__all__ if name not in {"PatchFunctor", "ImportErrorPatchFunctor"}
  }
  assert legacy_names == {
    "BriaFiboPatchFunctor",
    "BriaFibo2PatchFunctor",
    "ChromaPatchFunctor",
    "Cosmos3OmniPatchFunctor",
    "DiTPatchFunctor",
    "ErnieImagePatchFunctor",
    "FluxPatchFunctor",
    "GlmImagePatchFunctor",
    "HiDreamPatchFunctor",
    "HunyuanDiTPatchFunctor",
    "LTX2PatchFunctor",
    "MotifVideoPatchFunctor",
    "QwenImage21PatchFunctor",
    "QwenImageControlNetPatchFunctor",
    "SanaWMRefinerPatchFunctor",
    "WanAnimate2PatchFunctor",
    "WanVACEPatchFunctor",
    "ZImageControlNetPatchFunctor",
  }
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for name in sorted(legacy_names):
      legacy_cls = getattr(lowering, name)
      assert legacy_cls.__name__ == name
      assert legacy_cls.__module__ == lowering.__name__
      assert issubclass(legacy_cls, lowering.PatchFunctor)
      pass_cls = legacy_cls.normalizer_cls
      assert issubclass(pass_cls, NormalizationPass)
      assert pass_cls.__module__.startswith("cache_dit.normalization.passes.")
      assert "v1-lowering" in pass_cls.capabilities.modes
      assert pass_cls.capabilities.uses
  assert not caught
  assert issubclass(lowering.ImportErrorPatchFunctor, lowering.PatchFunctor)


def test_legacy_cache_normalizer_infers_shared_parallel_uses_and_explicit_axes():
  from cache_dit.normalization import QWEN_IMAGE21_CACHE_PASS
  from cache_dit.normalization.passes.bria_fibo2 import BriaFibo2CacheNormalizer
  from cache_dit.normalization.passes.flux import FluxCacheNormalizer
  from cache_dit.normalization.passes.motif_video import MotifVideoCacheNormalizer
  from cache_dit.normalization.passes.qwen_image21 import (
    QwenImage21CPNormalizer,
    QwenImage21CacheNormalizer,
  )
  from cache_dit.normalization.passes.wan_animate_2 import WanAnimate2CacheNormalizer
  from cache_dit.normalization.passes.zimage_controlnet import ZImageControlNetCacheNormalizer

  for pass_cls in (
      BriaFibo2CacheNormalizer,
      MotifVideoCacheNormalizer,
      WanAnimate2CacheNormalizer,
      ZImageControlNetCacheNormalizer,
  ):
    assert pass_cls.capabilities.modes == frozenset({"v1-lowering"})
    assert pass_cls.capabilities.uses == frozenset({"cache", "cp"})

  assert FluxCacheNormalizer.capabilities.modes == frozenset({"v1-lowering"})
  assert FluxCacheNormalizer.capabilities.uses == frozenset({"cache"})
  assert QwenImage21CacheNormalizer.capabilities.modes == frozenset(
    {"v1-lowering", "v2-normalized"})
  assert QwenImage21CacheNormalizer.capabilities.uses == frozenset({"cache"})
  assert QwenImage21CPNormalizer.capabilities.modes == frozenset({"v2-normalized", "parallel"})
  assert QwenImage21CPNormalizer.capabilities.uses == frozenset({"cp"})
  assert QwenImage21CPNormalizer.capabilities.requires == (QWEN_IMAGE21_CACHE_PASS, )


def test_block_adapter_patch_functor_field_warns_on_legacy_use():

  class _LegacyFunctor:

    def apply(self, transformer, *args, **kwargs):
      transformer._is_patched = True
      return transformer

  model = _NormTransformer()
  adapter = BlockAdapter(
    transformer=model,
    blocks=model.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
    patch_functor=_LegacyFunctor(),
    check_forward_pattern=False,
  )
  with pytest.warns(DeprecationWarning, match="after cache-dit v2.0.0"):
    adapter.apply_patch_functor("v1")
  assert model._is_patched


def test_normalized_v2_adapter_captures_final_forward_signature_and_preserves_record():
  transformer = _NormTransformer()
  ref = PassRef("test.signature", 1)
  surface = _normalized_contract("test.surface", ref)
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
    v2_contract=V2Contract(normalized_surface=surface),
    v2_normalization=NormalizationRecipe(surface=surface, passes=(ref, )),
  )
  config = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
  )
  cache_dit.enable_cache(adapter, cache_config=config)
  record = transformer._cache_dit_normalization
  assert record.surface_id == "test.surface"
  assert not hasattr(transformer, "_is_patched")

  inputs = _norm_inputs()
  transformer(**inputs, marker=7)
  installer = transformer._cache_dit_v2_installer
  assert installer._positional_names == ["hidden_states", "encoder_hidden_states", "marker"]
  transformer(**inputs, marker=7)
  assert installer.coordinators[0].stats()["cached_steps"] == 1
  assert transformer._cache_dit_instrumentation is not None
  with pytest.raises(NormalizationGuardError, match="instrumentation"):
    ModelNormalizer().normalize(transformer, (PassRef("test.signature", 1), ),
                                surface_id="test.surface")

  cache_dit.disable_cache(adapter)
  assert not hasattr(transformer, "_cache_dit_instrumentation")
  assert transformer._cache_dit_normalization is record
  assert "forward" in transformer.__dict__

  cache_dit.enable_cache(adapter, cache_config=config)
  reinstaller = transformer._cache_dit_v2_installer
  assert reinstaller is not installer
  transformer(**inputs, marker=7)
  assert reinstaller.coordinators[0].stats()["dispatch_blocks"] > 0
  cache_dit.disable_cache(adapter)


def test_normalizer_supports_multiple_passes_incremental_and_rolls_back():
  transformer = _NormTransformer()
  ctx = NormalizationContext(mode="v2-normalized", surface_id="test.surface")
  normalizer = ModelNormalizer()
  record = normalizer.normalize(
    transformer,
    (_SignatureNormalizer(), _SecondPass()),
    surface_id="test.surface",
    context=ctx,
  )
  assert record.applied_passes == (PassRef("test.signature", 1), PassRef("test.second", 1))
  assert transformer.forward._cache_dit_normalization_pass == PassRef("test.second", 1)

  incremental = _NormTransformer()
  first = normalizer.normalize(
    incremental,
    (PassRef("test.signature", 1), ),
    surface_id="test.surface",
    context=ctx,
  )
  second = normalizer.normalize(
    incremental,
    (_SecondPass(), ),
    surface_id="test.surface",
    context=ctx,
  )
  assert first.applied_passes == (PassRef("test.signature", 1), )
  assert second.applied_passes == (PassRef("test.signature", 1), PassRef("test.second", 1))

  failing = _NormTransformer()
  with pytest.raises(RuntimeError, match="intentional second-pass failure"):
    normalizer.normalize(
      failing,
      (_SignatureNormalizer(), _FailingPass()),
      surface_id="test.rollback",
      context=NormalizationContext(mode="v2-normalized", surface_id="test.rollback"),
    )
  assert "forward" not in failing.__dict__
  assert not hasattr(failing, "_cache_dit_normalization")


def test_normalized_contract_surface_compatibility_and_recipe_equality():
  conflict = V2Contract(
    hidden_name="x",
    normalized_surface=NormalizedModelContract(surface_id="test.surface"),
  )
  with pytest.raises(NormalizationGuardError, match="hidden_name"):
    validate_surface_compatibility(conflict)
  # A parallel refusal is no longer part of the contract, so declaring a surface alongside it is
  # simply accepted.
  validate_surface_compatibility(
    V2Contract(normalized_surface=NormalizedModelContract(surface_id="test.surface")))

  ref = PassRef("test.signature", 1)
  contract_surface = NormalizedModelContract(surface_id="test.surface", required_passes=(ref, ))
  recipe_surface = NormalizedModelContract(surface_id="test.surface")
  model = _NormTransformer()
  adapter = BlockAdapter(
    transformer=model,
    blocks=model.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
    v2_contract=V2Contract(normalized_surface=contract_surface),
    v2_normalization=NormalizationRecipe(surface=recipe_surface, passes=(ref, )),
  )
  with pytest.raises(ValueError, match="match v2_contract.normalized_surface exactly"):
    cache_dit.enable_cache(adapter, cache_config=DBCacheConfig(mode="v2"))


def test_normalized_contract_parallel_axes_validation():
  ref = PassRef("test.signature", 1)
  model = _NormTransformer()
  ModelNormalizer().normalize(
    model,
    (ref, ),
    surface_id="test.parallel",
    context=NormalizationContext(mode="v2-normalized", surface_id="test.parallel"),
  )
  surface = NormalizedModelContract(
    surface_id="test.parallel",
    required_passes=(ref, ),
    allowed_parallel_axes=frozenset({"cp_ulysses"}),
    required_passes_by_axis=(("cp_ulysses", ref), ),
  )
  coordinator = BlockCoordinator(
    transformer=model,
    blocks=model.transformer_blocks,
    blocks_name="transformer_blocks",
    context_name="ctx",
    context_manager=None,
    cache_config=DBCacheConfig(mode="v2", Fn_compute_blocks=1, Bn_compute_blocks=0),
    forward_pattern=ForwardPattern.Pattern_0,
    contract=V2Contract(normalized_surface=surface),
  )
  coordinator.validate_parallel()

  model._cp_config = SimpleNamespace(ulysses_degree=2, ring_degree=1)
  model._is_parallelized = True
  coordinator.validate_parallel()

  model._parallelism_config = SimpleNamespace(tp_size=2)
  with pytest.raises(RuntimeError, match="parallel axes.*not allowed"):
    coordinator.validate_parallel()
  del model._parallelism_config

  record = model._cache_dit_normalization
  model._cache_dit_normalization = dataclasses.replace(record, applied_passes=())
  with pytest.raises(RuntimeError, match="requires normalization pass"):
    coordinator.validate_parallel()
