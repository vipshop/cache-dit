import copy

import pytest
import torch

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.v2.contracts import V2Contract
from cache_dit.normalization import (
  ModelNormalizer,
  NormalizationContext,
  NormalizedModelContract,
  PassRef,
  validate_normalization_record,
)

diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "QwenImage21Transformer2DModel"):
  pytest.skip("Qwen-Image 2.1 requires a recent diffusers build", allow_module_level=True)

TEXT_LEN = 5
GRID_H = GRID_W = 8
TARGET_TOKENS = GRID_H * GRID_W
IMAGE_SLOTS = TARGET_TOKENS // 4
_CACHE_PASS = PassRef("qwen_image21.cache", 1)
_PASS = PassRef("qwen_image21.cp", 1)


def _tiny_transformer():
  from diffusers import QwenImage21Transformer2DModel

  torch.manual_seed(0)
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


def _run_steps(model, inputs, num_steps=3, use_kv_cache=True):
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


def test_qwen21_cp_normalizer_matches_stock_single_rank_and_preserves_state_keys():
  stock = _tiny_transformer()
  normalized = copy.deepcopy(stock)
  keys_before = sorted(normalized.state_dict().keys())
  inputs = _inputs()

  stock_outputs = _run_steps(stock, inputs)
  from cache_dit.normalization import QWEN_IMAGE21_CACHE_PASS
  record = ModelNormalizer().normalize(
    normalized,
    (QWEN_IMAGE21_CACHE_PASS, _PASS),
    surface_id="qwen_image21.cp",
    context=NormalizationContext(mode="v2-normalized", surface_id="qwen_image21.cp"),
  )
  assert record.applied_passes == (QWEN_IMAGE21_CACHE_PASS, _PASS)
  assert not hasattr(normalized, "_is_patched")
  assert sorted(normalized.state_dict().keys()) == keys_before

  contract = V2Contract(normalized_surface=NormalizedModelContract(
    surface_id="qwen_image21.cp",
    required_passes=(QWEN_IMAGE21_CACHE_PASS, _PASS),
  ))
  validate_normalization_record(normalized, contract)
  normalized_outputs = _run_steps(normalized, inputs)
  for expected, actual in zip(stock_outputs, normalized_outputs):
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0.0)
  from cache_dit.caching.v1.lowering import QwenImage21PatchFunctor

  with pytest.raises(ValueError, match="legacy v1 PatchFunctor"):
    QwenImage21PatchFunctor().apply(normalized)


def test_qwen21_normalized_v2_pipeline_caches_and_restores():
  from diffusers import DiffusionPipeline

  class QwenImage21TinyNormPipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(
      self,
      hidden_states,
      encoder_hidden_states,
      timestep,
      img_shapes,
      img_mask,
      steps=3,
      true_cfg_scale=1.0,
    ):
      output = None
      for _ in range(steps):
        output = self.transformer(
          hidden_states=hidden_states,
          encoder_hidden_states=encoder_hidden_states,
          timestep=timestep,
          img_shapes=img_shapes,
          img_mask=img_mask,
          kv_cache=None,
          kv_cache_mode=None,
          return_dict=False,
        )[0]
      return output

  from cache_dit.caching.parallel_request import (reset_requested_parallel_axes,
                                                  set_requested_parallel_axes)

  transformer = _tiny_transformer()
  keys_before = sorted(transformer.state_dict().keys())
  pipe = QwenImage21TinyNormPipeline(transformer)
  # The normalized surface is selected when the caller asks for parallelism; publish the axes the
  # way `enable_cache(..., parallelism_config=...)` does.
  token = set_requested_parallel_axes(frozenset({"cp_ulysses"}))
  try:
    adapter = BlockAdapterRegister.get_adapter(pipe)
  finally:
    reset_requested_parallel_axes(token)
  assert adapter.v2_normalization is not None
  assert adapter.v2_contract.normalized_surface.surface_id == "qwen_image21.cp"

  config = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
    num_inference_steps=3,
  )
  cache_dit.enable_cache(adapter, cache_config=config)
  record = transformer._cache_dit_normalization
  assert record.surface_id == "qwen_image21.cp"
  assert record.applied_passes == (_CACHE_PASS, )
  assert not hasattr(transformer, "_is_patched")

  inputs = _inputs()
  output = pipe(
    hidden_states=inputs["hidden_states"],
    encoder_hidden_states=inputs["encoder_hidden_states"],
    timestep=torch.tensor([1.0]),
    img_shapes=inputs["img_shapes"],
    img_mask=inputs["img_mask"],
    steps=3,
  )
  assert torch.isfinite(output).all()
  coordinator = transformer._cache_dit_v2_installer.coordinators[0]
  stats = coordinator.stats()
  assert stats["cached_steps"] > 0
  assert stats["compute_blocks"] < stats["dispatch_blocks"]
  assert transformer._cache_dit_instrumentation is not None
  assert sorted(transformer.state_dict().keys()) == keys_before

  cache_dit.disable_cache(pipe)
  assert not hasattr(transformer, "_cache_dit_instrumentation")
  assert transformer._cache_dit_normalization is record


def test_fused_qwen21_pipeline_rejects_v2_explicitly():
  from diffusers import DiffusionPipeline
  from cache_dit.models.pipelines.qwen_image21.transformer_qwen_image21 import (
    _QwenImage21Transformer2DModel, )

  class _QwenImage21TinyFusedPipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self):
      return None

  pipe = _QwenImage21TinyFusedPipeline(_tiny_transformer())
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert "fused Qwen-Image 2.1 pipeline" in adapter.v2_unsupported_reason
  with pytest.raises(NotImplementedError, match="fused Qwen-Image 2.1 pipeline"):
    cache_dit.enable_cache(pipe, cache_config=DBCacheConfig(mode="v2"))

  fused_transformer = _tiny_transformer()
  fused_transformer.__class__ = _QwenImage21Transformer2DModel
  bare_adapter = BlockAdapterRegister.get_adapter(fused_transformer)
  assert "fused Qwen-Image 2.1" in bare_adapter.v2_unsupported_reason
  with pytest.raises(NotImplementedError, match="fused Qwen-Image 2.1"):
    cache_dit.enable_cache(bare_adapter, cache_config=DBCacheConfig(mode="v2"))


def test_qwen21_cache_and_cp_passes_compose_single_rank():
  from cache_dit.normalization import QWEN_IMAGE21_CACHE_PASS, QWEN_IMAGE21_CP_PASS

  model = _tiny_transformer()
  keys_before = sorted(model.state_dict().keys())
  record = ModelNormalizer().normalize(
    model,
    (QWEN_IMAGE21_CACHE_PASS, QWEN_IMAGE21_CP_PASS),
    surface_id="qwen_image21.cp",
    context=NormalizationContext(mode="v2-normalized", surface_id="qwen_image21.cp"),
  )
  assert record.applied_passes == (QWEN_IMAGE21_CACHE_PASS, QWEN_IMAGE21_CP_PASS)
  assert not hasattr(model, "_is_patched")
  assert sorted(model.state_dict().keys()) == keys_before


def test_qwen21_normalized_v2_is_opt_in():
  from diffusers import DiffusionPipeline

  class QwenImage21TinyStockPipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self):
      return None

  pipe = QwenImage21TinyStockPipeline(_tiny_transformer())
  adapter = BlockAdapterRegister.get_adapter(pipe)
  assert adapter.v2_normalization is None
  assert adapter.v2_contract.normalized_surface.surface_id == "stock"


def test_qwen21_normalization_rejects_pre_quantized_fused_mlp_blocks():
  from cache_dit.normalization import (
    NormalizationGuardError,
    QWEN_IMAGE21_CACHE_PASS,
  )

  model = _tiny_transformer()
  model.transformer_blocks[1]._svdq_fused_mlp_pass = "fused_swiglu_mlp"
  with pytest.raises(NormalizationGuardError, match="must run before SVDQ fused-MLP"):
    ModelNormalizer().normalize(
      model,
      (QWEN_IMAGE21_CACHE_PASS, ),
      surface_id="qwen_image21.cp",
      context=NormalizationContext(mode="v2-normalized", surface_id="qwen_image21.cp"),
    )
  assert not hasattr(model.transformer_blocks[0], "_idx")
  assert "forward" not in model.transformer_blocks[0].__dict__
  assert not hasattr(model, "_cache_dit_normalization_pass")


def test_qwen21_incremental_cp_rejects_fused_mlp_patched_blocks():
  from cache_dit.normalization import (
    NormalizationGuardError,
    QWEN_IMAGE21_CACHE_PASS,
    QWEN_IMAGE21_CP_PASS,
    ensure_parallel_normalization,
  )

  model = _tiny_transformer()
  ModelNormalizer().normalize(
    model,
    (QWEN_IMAGE21_CACHE_PASS, ),
    surface_id="qwen_image21.cp",
    context=NormalizationContext(mode="v2-normalized", surface_id="qwen_image21.cp"),
  )
  model.transformer_blocks[0]._svdq_fused_mlp_pass = "fused_swiglu_mlp"
  with pytest.raises(NormalizationGuardError, match="must run before SVDQ fused-MLP"):
    ensure_parallel_normalization(
      model,
      QWEN_IMAGE21_CP_PASS,
      legacy_fallback=lambda: pytest.fail("legacy fallback must not run"),
    )


def test_qwen21_incremental_parallel_normalization_preserves_record_and_keys():
  from cache_dit.normalization import (
    QWEN_IMAGE21_CACHE_PASS,
    QWEN_IMAGE21_CP_PASS,
    ensure_parallel_normalization,
  )

  model = _tiny_transformer()
  keys_before = sorted(model.state_dict().keys())
  record = ModelNormalizer().normalize(
    model,
    (QWEN_IMAGE21_CACHE_PASS, ),
    surface_id="qwen_image21.cp",
    context=NormalizationContext(mode="v2-normalized", surface_id="qwen_image21.cp"),
  )
  assert record.applied_passes == (QWEN_IMAGE21_CACHE_PASS, )

  updated = ensure_parallel_normalization(
    model,
    QWEN_IMAGE21_CP_PASS,
    legacy_fallback=lambda: pytest.fail("legacy fallback must not run for a normalized model"),
  )
  assert updated is model._cache_dit_normalization
  assert updated is not record
  assert updated.surface_id == "qwen_image21.cp"
  assert updated.applied_passes == (QWEN_IMAGE21_CACHE_PASS, QWEN_IMAGE21_CP_PASS)
  assert updated.target_key == record.target_key
  assert updated.state_dict_key_digest_before == record.state_dict_key_digest_before
  assert sorted(model.state_dict().keys()) == keys_before
  assert not hasattr(model, "_is_patched")


def test_qwen21_disable_then_enable_keeps_the_normalized_surface():
  """A CP run leaves its normalization record on the model, so re-enabling must not contradict it.

  The second `enable_cache` asks for no parallelism; the adapter factory reads the record the model
  already carries and keeps the surface instead of falling back to stock and failing validation.
  """

  from diffusers import DiffusionPipeline

  from cache_dit.caching.parallel_request import (reset_requested_parallel_axes,
                                                  set_requested_parallel_axes)

  class QwenImage21TinyReenablePipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self,
                 hidden_states,
                 encoder_hidden_states,
                 timestep,
                 img_shapes,
                 img_mask,
                 steps=3):
      output = None
      for _ in range(steps):
        output = self.transformer(
          hidden_states=hidden_states,
          encoder_hidden_states=encoder_hidden_states,
          timestep=timestep,
          img_shapes=img_shapes,
          img_mask=img_mask,
          kv_cache=None,
          kv_cache_mode=None,
          return_dict=False,
        )[0]
      return output

  transformer = _tiny_transformer()
  pipe = QwenImage21TinyReenablePipeline(transformer)
  token = set_requested_parallel_axes(frozenset({"cp_ulysses"}))
  try:
    adapter = BlockAdapterRegister.get_adapter(pipe)
  finally:
    reset_requested_parallel_axes(token)
  assert adapter.v2_contract.normalized_surface.surface_id == "qwen_image21.cp"

  config = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
    num_inference_steps=3,
  )
  cache_dit.enable_cache(adapter, cache_config=config)
  inputs = _inputs()
  pipe(
    hidden_states=inputs["hidden_states"],
    encoder_hidden_states=inputs["encoder_hidden_states"],
    timestep=torch.tensor([1.0]),
    img_shapes=inputs["img_shapes"],
    img_mask=inputs["img_mask"],
    steps=3,
  )
  assert transformer._cache_dit_normalization.surface_id == "qwen_image21.cp"
  cache_dit.disable_cache(pipe)

  # Re-enable with no parallel request: the surface the model is already on must survive.
  cache_dit.enable_cache(pipe, cache_config=config)
  try:
    assert transformer._cache_dit_normalization.surface_id == "qwen_image21.cp"
    output = pipe(
      hidden_states=inputs["hidden_states"],
      encoder_hidden_states=inputs["encoder_hidden_states"],
      timestep=torch.tensor([1.0]),
      img_shapes=inputs["img_shapes"],
      img_mask=inputs["img_mask"],
      steps=3,
    )
    assert torch.isfinite(output).all()
    stats = transformer._cache_dit_v2_installer.coordinators[0].stats()
    assert stats["cached_steps"] > 0
  finally:
    cache_dit.disable_cache(pipe)


def test_qwen21_single_gpu_eager_auto_probes_with_real_tensors():
  """The registered Qwen-Image 2.1 adapter marks the model as requiring a real-tensor probe."""
  transformer = _tiny_transformer()
  assert cache_dit.AutoBlockAdapter(transformer=transformer,
                                    skip_post_init=True)._probe_fake_for(transformer, {}) is False
  probe_inputs = dict(
    _inputs(),
    timestep=torch.tensor([1.0]),
    kv_cache=None,
    kv_cache_mode=None,
    return_dict=False,
  )
  adapter = cache_dit.AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=probe_inputs,
    probe_now=True,
  )
  assert adapter.blocks_name == ["transformer_blocks"]
  assert adapter.v2_contract.normalized_surface.surface_id == "stock"


def test_qwen21_single_gpu_deferred_auto_probes_with_real_tensors():
  from diffusers import DiffusionPipeline

  class QwenImage21TinyAutoPipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self,
                 hidden_states,
                 encoder_hidden_states,
                 timestep,
                 img_shapes,
                 img_mask,
                 steps=3,
                 true_cfg_scale=1.0):
      output = None
      for _ in range(steps):
        output = self.transformer(
          hidden_states=hidden_states,
          encoder_hidden_states=encoder_hidden_states,
          timestep=timestep,
          img_shapes=img_shapes,
          img_mask=img_mask,
          kv_cache=None,
          kv_cache_mode=None,
          return_dict=False,
        )[0]
      return output

  transformer = _tiny_transformer()
  pipe = QwenImage21TinyAutoPipeline(transformer)
  assert cache_dit.AutoBlockAdapter(transformer=transformer,
                                    skip_post_init=True)._probe_fake_for(transformer, {}) is False
  config = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
    num_inference_steps=3,
  )
  cache_dit.enable_cache(pipe, cache_config=config, auto=True)
  try:
    inputs = _inputs()
    output = pipe(
      hidden_states=inputs["hidden_states"],
      encoder_hidden_states=inputs["encoder_hidden_states"],
      timestep=torch.tensor([1.0]),
      img_shapes=inputs["img_shapes"],
      img_mask=inputs["img_mask"],
      steps=3,
    )
    assert torch.isfinite(output).all()
    stats = transformer._cache_dit_v2_installer.coordinators[0].stats()
    assert stats["cached_steps"] > 0
  finally:
    cache_dit.disable_cache(pipe)


def test_qwen21_eager_auto_default_v2_reinherits_the_parallel_surface(monkeypatch):
  """An eager auto probe must re-read the Qwen contract when parallel axes become known."""

  from cache_dit.caching import cache_interface
  from cache_dit.distributed import ParallelismConfig

  transformer = _tiny_transformer()
  probe_inputs = dict(
    _inputs(),
    timestep=torch.tensor([1.0]),
    kv_cache=None,
    kv_cache_mode=None,
    return_dict=False,
  )
  adapter = cache_dit.AutoBlockAdapter(
    transformer=transformer,
    probe_inputs=probe_inputs,
    probe_now=True,
    probe_fake=False,
  )
  assert adapter.cache_mode == "v2"
  assert adapter.v2_contract.normalized_surface.surface_id == "stock"

  seen = []

  def _fake_enable_parallelism(transformers, parallelism_config, extra):
    for candidate in transformers:
      record = getattr(candidate, "_cache_dit_normalization", None)
      seen.append(None if record is None else record.surface_id)
      candidate._is_parallelized = True
      candidate._parallelism_config = parallelism_config
    return transformers

  monkeypatch.setattr(cache_interface, "_enable_parallelism", _fake_enable_parallelism)
  config = DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
    num_inference_steps=3,
  )
  cache_dit.enable_cache(
    adapter,
    cache_config=config,
    parallelism_config=ParallelismConfig(tp_size=2),
  )
  try:
    assert config.mode == "v2"
    assert seen == ["qwen_image21.cp"]
    assert transformer._cache_dit_normalization.surface_id == "qwen_image21.cp"
    assert not getattr(transformer, "_is_patched", False)
  finally:
    cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("mode", [None, "v2"], ids=["default-v2", "explicit-v2"])
def test_qwen21_deferred_auto_normalizes_before_parallelism_and_keeps_the_surface(
    monkeypatch, mode):
  """Deferred auto must normalize before parallelism with explicit or default v2.

  `enable_cache(..., auto=True, parallelism_config=...)` defers the probe to the first inference,
  which runs after parallelism. The registered normalization recipe has to be applied before the
  parallel planner runs, otherwise Qwen-Image 2.1's CP planner falls back to the legacy
  PatchFunctor and the model lands on the stock surface.
  """

  from diffusers import DiffusionPipeline

  from cache_dit.caching import cache_interface
  from cache_dit.distributed import ParallelismConfig

  class QwenImage21TinyDeferredPipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self,
                 hidden_states,
                 encoder_hidden_states,
                 timestep,
                 img_shapes,
                 img_mask,
                 steps=3,
                 true_cfg_scale=1.0):
      output = None
      for _ in range(steps):
        output = self.transformer(
          hidden_states=hidden_states,
          encoder_hidden_states=encoder_hidden_states,
          timestep=timestep,
          img_shapes=img_shapes,
          img_mask=img_mask,
          kv_cache=None,
          kv_cache_mode=None,
          return_dict=False,
        )[0]
      return output

  transformer = _tiny_transformer()
  pipe = QwenImage21TinyDeferredPipeline(transformer)
  seen = []

  def _fake_enable_parallelism(transformers, parallelism_config, extra):
    for candidate in transformers:
      record = getattr(candidate, "_cache_dit_normalization", None)
      seen.append(
        (None if record is None else record.surface_id,
         () if record is None else record.applied_passes, getattr(candidate, "_is_patched", False)))
      candidate._is_parallelized = True
      candidate._parallelism_config = parallelism_config
    return transformers

  monkeypatch.setattr(cache_interface, "_enable_parallelism", _fake_enable_parallelism)
  config = DBCacheConfig(
    mode=mode,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
    num_inference_steps=3,
  )
  cache_dit.enable_cache(pipe,
                         cache_config=config,
                         auto=True,
                         probe_fake=False,
                         parallelism_config=ParallelismConfig(tp_size=2))
  try:
    assert seen == [("qwen_image21.cp", (_CACHE_PASS, ), False)]
    assert config.mode == "v2"
    inputs = _inputs()
    output = pipe(
      hidden_states=inputs["hidden_states"],
      encoder_hidden_states=inputs["encoder_hidden_states"],
      timestep=torch.tensor([1.0]),
      img_shapes=inputs["img_shapes"],
      img_mask=inputs["img_mask"],
      steps=3,
    )
    assert torch.isfinite(output).all()
    assert transformer._cache_dit_normalization.surface_id == "qwen_image21.cp"
    assert transformer._cache_dit_instrumentation.surface_id == "qwen_image21.cp"
    assert not getattr(transformer, "_is_patched", False)
    stats = transformer._cache_dit_v2_installer.coordinators[0].stats()
    assert stats["cached_steps"] > 0
  finally:
    cache_dit.disable_cache(pipe)


def _sm120_cuda_ext_available() -> bool:
  if not torch.cuda.is_available():
    return False
  from cache_dit.kernels import cuda_ext_is_available
  return bool(cuda_ext_is_available()) and torch.cuda.get_device_capability() == (12, 0)


@pytest.mark.skipif(not _sm120_cuda_ext_available(),
                    reason="Qwen SVDQ fused path requires SM120 CUDA extension")
def test_qwen21_v2_fused_rewrap_survives_disable_and_reenable():
  from diffusers import DiffusionPipeline
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock  # noqa: F401

  from cache_dit.caching.parallel_request import (reset_requested_parallel_axes,
                                                  set_requested_parallel_axes)
  from cache_dit.quantization.svdquant.fused_w8a8 import fused_w8a8_qwen_block_forward
  from cache_dit.quantization.svdquant.passes import apply_passes
  from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear

  def _pack(linear):
    return SVDQW8A8Linear.from_linear(linear.to(device="cuda", dtype=torch.bfloat16),
                                      rank=32,
                                      torch_dtype=torch.bfloat16,
                                      device="cuda")

  class QwenImage21V2FusedTinyPipeline(DiffusionPipeline):

    def __init__(self, transformer):
      self.transformer = transformer

    def __call__(self,
                 hidden_states,
                 encoder_hidden_states,
                 timestep,
                 img_shapes,
                 img_mask,
                 steps=3):
      output = None
      for _ in range(steps):
        output = self.transformer(
          hidden_states=hidden_states,
          encoder_hidden_states=encoder_hidden_states,
          timestep=timestep,
          img_shapes=img_shapes,
          img_mask=img_mask,
          kv_cache=None,
          kv_cache_mode=None,
          return_dict=False,
        )[0]
      return output

  from diffusers import QwenImage21Transformer2DModel

  torch.manual_seed(0)
  transformer = QwenImage21Transformer2DModel(
    in_channels=4,
    context_in_dim=16,
    num_layers=2,
    num_attention_heads=2,
    attention_head_dim=64,
    axes_dims_rope=(16, 16, 32),
    mlp_ratio=2,
  )
  # Convert the dense model BEFORE packing SVDQ layers so .to(dtype) never touches float8 qweight.
  transformer = transformer.to(device="cuda", dtype=torch.bfloat16).eval()
  for block in transformer.transformer_blocks:
    assert type(block).__name__ == "QwenImage21TransformerBlock"
    a = block.img_mlp.proj.in_features
    h = block.img_mlp.proj.out_features
    block.img_mlp.proj = _pack(torch.nn.Linear(a, h, bias=False))
    block.img_mlp.gate_layer = _pack(torch.nn.Linear(a, h, bias=False))
    block.img_mlp.out = _pack(torch.nn.Linear(h, a, bias=False))
  pipe = QwenImage21V2FusedTinyPipeline(transformer)

  token = set_requested_parallel_axes(frozenset({"cp_ulysses"}))
  try:
    adapter = BlockAdapterRegister.get_adapter(pipe)
  finally:
    reset_requested_parallel_axes(token)
  config = DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=1e9,
    enable_separate_cfg=False,
    num_inference_steps=3,
  )
  inputs = _inputs()

  cuda_inputs = {
    k: (v.to(device="cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda"))
    if isinstance(v, torch.Tensor) else v
    for k, v in inputs.items()
  }

  def _run(steps):
    return pipe(
      hidden_states=cuda_inputs["hidden_states"],
      encoder_hidden_states=cuda_inputs["encoder_hidden_states"],
      timestep=torch.tensor([1.0], device="cuda", dtype=torch.bfloat16),
      img_shapes=inputs["img_shapes"],
      img_mask=cuda_inputs["img_mask"],
      steps=steps,
    )

  cache_dit.enable_cache(adapter, cache_config=config)
  _run(1)
  installer = transformer._cache_dit_v2_installer
  assert installer.installed is True

  apply_passes(transformer, ["fused_swiglu_mlp"])
  from cache_dit.normalization.pipeline import sync_normalization_record
  sync_normalization_record(transformer, reason="test_fused_apply")

  for record in installer.records:
    assert record.block.__dict__["forward"] is record.wrapper
    assert record.original_forward.__func__ is fused_w8a8_qwen_block_forward

  _run(4)
  stats = transformer._cache_dit_v2_installer.coordinators[0].stats()
  assert stats["cached_steps"] > 0 and stats["compute_blocks"] < stats["dispatch_blocks"]

  cache_dit.disable_cache(adapter)
  for block in transformer.transformer_blocks:
    assert block.forward.__name__ == "__patch_block_forward__"
    assert not hasattr(block, "_svdq_fused_w8a8_patch")
  validate_normalization_record(transformer, adapter.v2_contract)
  assert torch.isfinite(_run(2)).all()

  # Re-enabling v2 on the retained fused surface must pass normalization guards and cache.
  token = set_requested_parallel_axes(frozenset({"cp_ulysses"}))
  try:
    fresh_adapter = BlockAdapterRegister.get_adapter(pipe)
  finally:
    reset_requested_parallel_axes(token)
  cache_dit.enable_cache(fresh_adapter, cache_config=config)
  _run(3)
  assert transformer._cache_dit_v2_installer.coordinators[0].stats()["cached_steps"] > 0
  cache_dit.disable_cache(fresh_adapter)
