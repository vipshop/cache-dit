"""Cache v2 must schedule the stock block loops without any v1 `PatchFunctor`.

The six families below are the ones whose v1 integration rewrites `transformer.forward` through a
`PatchFunctor` (DiT, FLUX, Chroma, Cosmos3-Omni, HiDream, HunyuanDiT). Cache v2 never applies the
functor: it schedules the registered normalized surface, which may canonicalize the loop into
explicit block forwards (HiDream) while leaving the `state_dict` key set untouched.

Every test builds a real but tiny diffusers transformer with random weights on CPU: no
`from_pretrained`, no network, and the assertions are exact (`torch.equal`) where the v2 path runs
every block. Cache hits replay a cached `Mn` residual on top of the recomputed `Fn` blocks, so a
hit pass is `fn + (mn - fn)` instead of `mn`; float32 reassociation makes that bit-inexact by a few
ulp, which is why the hit comparisons allow a 1e-5 absolute tolerance (observed maximum here is
3.6e-7, while a dropped stream or a wrong decision is O(1e-1)).
"""

import copy

import diffusers
import pytest
import torch

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.v1.lowering import PatchFunctor
from cache_dit.envs import ENV

# Absolute tolerance for a cache-hit pass: a few float32 ulp of reassociation only.
_HIT_ATOL = 1e-5

_FUNCTORS = {
  "dit": "DiTPatchFunctor",
  "flux": "FluxPatchFunctor",
  "chroma": "ChromaPatchFunctor",
  "cosmos": "Cosmos3OmniPatchFunctor",
  "hidream": "HiDreamPatchFunctor",
  "hunyuan": "HunyuanDiTPatchFunctor",
}

# HiDream is now normalized to a canonical block surface, so it caches too.
_CACHEABLE = ("dit", "flux", "chroma", "cosmos", "hidream", "hunyuan")


def _dit():
  torch.manual_seed(0)
  transformer = diffusers.DiTTransformer2DModel(
    num_attention_heads=2,
    attention_head_dim=4,
    in_channels=4,
    out_channels=4,
    num_layers=3,
    num_embeds_ada_norm=8,
    norm_type="ada_norm_zero",
    norm_elementwise_affine=False,
  ).eval()
  inputs = {
    "hidden_states": torch.randn(1, 4, 8, 8),
    "timestep": torch.tensor([1]),
    "class_labels": torch.tensor([3]),
  }
  return transformer, inputs


def _flux():
  torch.manual_seed(0)
  transformer = diffusers.FluxTransformer2DModel(
    patch_size=1,
    in_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=8,
    pooled_projection_dim=8,
    axes_dims_rope=[2, 2, 4],
  ).eval()
  inputs = {
    "hidden_states": torch.randn(1, 4, 4),
    "encoder_hidden_states": torch.randn(1, 3, 8),
    "pooled_projections": torch.randn(1, 8),
    "timestep": torch.tensor([1.0]),
    "img_ids": torch.zeros(4, 3),
    "txt_ids": torch.zeros(3, 3),
  }
  return transformer, inputs


def _chroma():
  torch.manual_seed(0)
  transformer = diffusers.ChromaTransformer2DModel(
    patch_size=1,
    in_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    joint_attention_dim=8,
    axes_dims_rope=[2, 2, 4],
    approximator_hidden_dim=16,
    approximator_num_channels=16,
    approximator_layers=1,
  ).eval()
  inputs = {
    "hidden_states": torch.randn(1, 4, 4),
    "encoder_hidden_states": torch.randn(1, 3, 8),
    "timestep": torch.tensor([1.0]),
    "img_ids": torch.zeros(4, 3),
    "txt_ids": torch.zeros(3, 3),
  }
  return transformer, inputs


def _hunyuan():
  torch.manual_seed(0)
  transformer = diffusers.HunyuanDiT2DModel(
    num_attention_heads=2,
    attention_head_dim=4,
    in_channels=4,
    patch_size=2,
    sample_size=8,
    hidden_size=8,
    num_layers=4,
    learn_sigma=False,
    cross_attention_dim=8,
    cross_attention_dim_t5=8,
    pooled_projection_dim=8,
    text_len=3,
    text_len_t5=2,
    use_style_cond_and_image_meta_size=False,
  ).eval()
  inputs = {
    "hidden_states": torch.randn(1, 4, 8, 8),
    "timestep": torch.tensor([1.0]),
    "encoder_hidden_states": torch.randn(1, 3, 8),
    "text_embedding_mask": torch.ones(1, 3, dtype=torch.bool),
    "encoder_hidden_states_t5": torch.randn(1, 2, 8),
    "text_embedding_mask_t5": torch.ones(1, 2, dtype=torch.bool),
  }
  return transformer, inputs


def _hidream():
  torch.manual_seed(0)
  transformer = diffusers.HiDreamImageTransformer2DModel(
    patch_size=1,
    in_channels=8,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=2,
    # `caption_channels` is (t5, llama); every block reuses the llama width.
    caption_channels=[8, 8],
    text_emb_dim=16,
    num_routed_experts=2,
    num_activated_experts=1,
    # `sum(axes_dims_rope)` must equal `attention_head_dim`, and `ids` carries three axes.
    axes_dims_rope=(2, 2, 4),
    max_resolution=(8, 8),
    # One llama embedding per block: the stock loop indexes them by the running block id.
    llama_layers=[0, 1, 2, 3],
  ).eval()
  inputs = {
    "hidden_states": torch.randn(1, 8, 4, 4),
    "timesteps": torch.tensor([1.0]),
    "encoder_hidden_states_t5": torch.randn(1, 2, 8),
    "encoder_hidden_states_llama3": [torch.randn(1, 2, 8) for _ in range(4)],
    "pooled_embeds": torch.randn(1, 16),
  }
  return transformer, inputs


def _cosmos():
  torch.manual_seed(0)
  transformer = diffusers.Cosmos3OmniTransformer(
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=2,
    num_key_value_heads=2,
    num_hidden_layers=2,
    head_dim=16,
    latent_channel=4,
    latent_patch_size=1,
    # `latent_patch_size ** 2 * latent_channel`, i.e. the packed vision token width.
    patch_latent_dim=4,
    vocab_size=32,
    dtype="float32",
    rope_axes_dim=[4, 4, 8],
  ).eval()
  text_len, gen_len = 3, 4
  inputs = {
    "input_ids": torch.randint(0, 32, (text_len, )),
    "text_indexes": torch.arange(text_len),
    "position_ids": torch.zeros(3, text_len + gen_len, dtype=torch.long),
    "und_len": text_len,
    "sequence_length": text_len + gen_len,
    "vision_tokens": [torch.randn(1, 4, 1, 2, 2)],
    "vision_token_shapes": [(1, 2, 2)],
    "vision_sequence_indexes": torch.arange(text_len, text_len + gen_len),
    "vision_mse_loss_indexes": torch.arange(text_len, text_len + gen_len),
    "vision_timesteps": torch.ones(gen_len),
    "vision_noisy_frame_indexes": [torch.arange(1)],
  }
  return transformer, inputs


_BUILDERS = {
  "dit": _dit,
  "flux": _flux,
  "chroma": _chroma,
  "hunyuan": _hunyuan,
  "hidream": _hidream,
  "cosmos": _cosmos,
}


def _build(family):
  """Return a freshly seeded tiny transformer plus its input payload."""
  return _BUILDERS[family]()


def _config(mode, max_cached_steps=-1, residual_diff_threshold=1e9):
  return DBCacheConfig(
    mode=mode,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=0,
    max_cached_steps=max_cached_steps,
    max_continuous_cached_steps=-1,
    residual_diff_threshold=residual_diff_threshold,
  )


def _enable(transformer, mode, max_cached_steps=-1, residual_diff_threshold=1e9):
  adapter = BlockAdapterRegister.get_adapter(transformer)
  assert adapter is not None, f"no registered adapter for {type(transformer).__name__}"
  cache_dit.enable_cache(
    adapter,
    cache_config=_config(mode, max_cached_steps, residual_diff_threshold),
    mode=mode,
  )
  return adapter


def _stats(transformer):
  return [coordinator.stats() for coordinator in transformer._cache_dit_v2_installer.coordinators]


def _total(transformer, key):
  return sum(item[key] for item in _stats(transformer))


def _context(transformer):
  return transformer._context_manager.get_context(transformer._context_names[0])


def _flat(output):
  value = output.sample if hasattr(output, "sample") else output
  if isinstance(value, (list, tuple)):
    return tuple(item for item in value if torch.is_tensor(item))
  return (value, )


def _run(transformer, inputs):
  with torch.no_grad():
    return _flat(transformer(**inputs))


def _assert_outputs_close(actual, expected, atol=_HIT_ATOL):
  assert len(actual) == len(expected)
  for current, reference in zip(actual, expected):
    torch.testing.assert_close(current, reference, rtol=0.0, atol=atol)


def _spy_functor(monkeypatch):
  """Record every `PatchFunctor.apply` call, keeping the real patching in place."""
  applied = []
  original = PatchFunctor.apply

  def apply(functor, transformer, *args, **kwargs):
    applied.append(type(functor).__name__)
    return original(functor, transformer, *args, **kwargs)

  monkeypatch.setattr(PatchFunctor, "apply", apply)
  return applied


@pytest.mark.parametrize("family", list(_FUNCTORS))
def test_v2_never_applies_the_v1_patch_functor(family, monkeypatch):
  # The FLUX adapter only carries its functor while this developer-only flag is on.
  monkeypatch.setattr(ENV, "CACHE_DIT_FLUX_ENABLE_DUMMY_BLOCKS", True)
  transformer, inputs = _build(family)
  stock_forward = transformer.forward
  stock_keys = sorted(transformer.state_dict())
  spy = _spy_functor(monkeypatch)

  adapter = _enable(transformer, "v2")
  assert type(adapter.patch_functor).__name__ == _FUNCTORS[family]
  _run(transformer, inputs)
  _run(transformer, inputs)

  assert spy == []
  assert getattr(transformer, "_is_patched", False) is False
  normalized = adapter.v2_contract.normalized_surface
  assert normalized.surface_id != "stock"
  if family == "hidream":
    from cache_dit.normalization import PassRef

    assert "forward" in transformer.__dict__
    assert PassRef("hidream.v2", 1) in transformer._cache_dit_normalization.applied_passes
  else:
    assert "forward" not in transformer.__dict__
    assert transformer.forward == stock_forward
  assert sorted(transformer.state_dict()) == stock_keys
  assert transformer._cache_dit_v2_installed
  cache_dit.disable_cache(adapter)

  fresh, _ = _build(family)
  fresh_forward = fresh.forward
  adapter = _enable(fresh, "v1")
  assert spy == [_FUNCTORS[family]]
  assert fresh._is_patched is True
  assert fresh.forward != fresh_forward
  assert "forward" in fresh.__dict__
  cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("family", list(_FUNCTORS))
def test_v2_zero_cached_steps_is_bit_exact_with_a_fresh_stock_model(family):
  stock, stock_inputs = _build(family)
  cached, cached_inputs = _build(family)
  with torch.no_grad():
    expected = [_flat(stock(**stock_inputs)) for _ in range(2)]

  adapter = _enable(cached, "v2", max_cached_steps=0)
  actual = [_run(cached, cached_inputs) for _ in range(2)]
  for current, reference in zip(actual, expected):
    for left, right in zip(current, reference):
      assert torch.equal(left, right)

  assert _total(cached, "cached_steps") == 0
  assert _total(cached, "compute_blocks") == _total(cached, "dispatch_blocks")
  cache_dit.disable_cache(adapter)


@pytest.mark.parametrize("family", _CACHEABLE)
def test_v2_real_cache_hits_reproduce_the_stock_outputs(family):
  stock, stock_inputs = _build(family)
  cached, cached_inputs = _build(family)
  with torch.no_grad():
    expected = _flat(stock(**stock_inputs))

  adapter = _enable(cached, "v2")
  passes = 4
  outputs = [_run(cached, cached_inputs) for _ in range(passes)]

  for output in outputs:
    _assert_outputs_close(output, expected)
  assert _total(cached, "forced_compute_passes") == 0
  assert _total(cached, "cached_steps") > 0
  assert _total(cached, "compute_blocks") < _total(cached, "dispatch_blocks")
  # One Fn decision per pass on every cached stack (Chroma and FLUX-style models keep two).
  assert _total(cached, "decisions") == passes * len(_stats(cached))
  assert list(_context(cached).get_cached_steps()) != []
  cache_dit.disable_cache(adapter)


def test_hidream_v2_normalized_surface_caches():
  stock, stock_inputs = _build("hidream")
  cached, cached_inputs = _build("hidream")
  with torch.no_grad():
    expected = _flat(stock(**stock_inputs))

  adapter = _enable(cached, "v2")
  assert adapter.v2_contract.force_compute_all is False
  assert adapter.v2_contract.normalized_surface.surface_id == "hidream.v2"
  assert adapter.v2_normalization is not None
  passes = 4
  outputs = [_run(cached, cached_inputs) for _ in range(passes)]

  for output in outputs:
    # Unlike the old force-compute-all path, cached passes need the standard cache-hit tolerance.
    _assert_outputs_close(output, expected)
  assert _total(cached, "forced_compute_passes") == 0
  assert _total(cached, "cached_steps") > 0
  assert _total(cached, "compute_blocks") < _total(cached, "dispatch_blocks")
  for item in _stats(cached):
    assert item["cached_steps"] > 0
    assert item["compute_blocks"] < item["dispatch_blocks"]
    assert item["forced_compute_passes"] == 0
    assert item["decisions"] == passes
  cache_dit.disable_cache(adapter)


def _controlnet_inputs(family, inputs):
  """Per-family control residuals, copied per pass because HunyuanDiT pops from the list."""
  if family == "hunyuan":
    return {"controlnet_block_samples": [torch.full((1, 16, 8), 0.1)]}
  seq, inner = inputs["hidden_states"].shape[1], 16
  return {
    "controlnet_block_samples": [torch.full((1, seq, inner), 0.1)],
    "controlnet_single_block_samples": [torch.full((1, seq, inner), 0.2)],
  }


@pytest.mark.parametrize("family", ["flux", "chroma", "hunyuan"])
def test_controlnet_inputs_force_a_full_compute_pass(family):
  stock, stock_inputs = _build(family)
  cached, cached_inputs = _build(family)
  control = _controlnet_inputs(family, stock_inputs)

  def call(transformer, inputs):
    with torch.no_grad():
      return _flat(transformer(**inputs, **copy.deepcopy(control)))

  expected = call(stock, stock_inputs)
  adapter = _enable(cached, "v2")
  assert set(control) <= adapter.v2_contract.force_compute_inputs

  passes = 3
  for _ in range(passes):
    _assert_outputs_close(call(cached, cached_inputs), expected, atol=0.0)

  for item in _stats(cached):
    assert item["forced_compute_passes"] == passes
    assert item["cached_steps"] == 0
    assert item["compute_blocks"] == item["dispatch_blocks"]
  cache_dit.disable_cache(adapter)


def _layer0_residuals(transformer, payloads):
  """Capture `(gen, und)` residuals of the first decoder layer of a stock Cosmos3-Omni model."""
  records = []

  def pre_hook(module, args):
    records.append([args[0].clone(), args[1].clone()])

  def post_hook(module, args, output):
    records[-1] += [output[0].clone(), output[1].clone()]

  handles = [
    transformer.layers[0].register_forward_pre_hook(pre_hook),
    transformer.layers[0].register_forward_hook(post_hook),
  ]
  try:
    with torch.no_grad():
      for payload in payloads:
        transformer(**payload)
  finally:
    for handle in handles:
      handle.remove()
  return [(record[3] - record[1], record[2] - record[0]) for record in records]


def test_cosmos3_v2_decision_follows_the_generation_stream():
  stock, first = _build("cosmos")
  second = copy.deepcopy(first)
  # Only the denoised gen stream changes; the causal text (und) prefix stays identical.
  second["vision_tokens"] = [first["vision_tokens"][0] * 3.0]
  (gen_first, und_first), (gen_second, und_second) = _layer0_residuals(stock, [first, second])
  assert (gen_second - gen_first).abs().mean() > 10 * (und_second - und_first).abs().mean()

  cached, _ = _build("cosmos")
  adapter = _enable(cached, "v2", residual_diff_threshold=0.05)
  coordinator = cached._cache_dit_v2_installer.coordinators[0]
  spec = coordinator.contract.spec
  assert (spec.hidden_name, spec.encoder_name, spec.hidden_output_index) == (
    "gen_seq",
    "und_seq",
    1,
  )
  assert adapter.v2_contract.hidden_name == "gen_seq"

  reference = _run(cached, first)
  stock_reference = _run(stock, first)
  for current, expected in zip(reference, stock_reference):
    assert torch.equal(current, expected)
  stored = _context(cached).get_buffer(f"{coordinator.blocks_name}_Fn_residual_buffer")
  assert stored.shape == gen_first.shape
  torch.testing.assert_close(stored, gen_first, rtol=0.0, atol=_HIT_ATOL)
  assert stored.shape != und_first.shape

  # Cosmos3-Omni runs cond/uncond as separate calls, so the two branches alternate: pass 1 is the
  # CFG branch, and only pass 2 compares against the residual stored by pass 0.
  _run(cached, second)
  computed = _run(cached, second)
  diffs = _context(cached).get_residual_diffs()
  assert diffs
  # A gen-stream change of this size is far above the threshold, so the pass had to compute.
  assert max(diffs.values()) > 0.05
  assert _total(cached, "cached_steps") == 0

  cached_pass = _run(cached, second)
  assert _total(cached, "cached_steps") == 1
  assert _total(cached, "compute_blocks") < _total(cached, "dispatch_blocks")
  _assert_outputs_close(cached_pass, computed)
  cache_dit.disable_cache(adapter)


def test_evaluate_auto_precision_plans_oracle_baselines_and_rng(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """The plan evaluator matches an independent hand oracle and leaves state untouched."""
  import json

  import cache_dit.quantization.auto_precision_eval as evaluation
  from cache_dit.quantization import evaluate_auto_precision_plans
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.config import QuantizeConfig

  class _Linear(torch.nn.Module):

    def __init__(self) -> None:
      super().__init__()
      values = torch.arange(16, dtype=torch.float32).reshape(4, 4) * 0.05 + 0.1
      self.weight = torch.nn.Parameter(values)

    def forward(self, hidden_states: torch.Tensor, scale: float = 1.0):
      return torch.nn.functional.linear(hidden_states, self.weight) * float(scale)

  factors = {"exact_plan": 0.8, "fixed_role": 0.7, "all_low": 0.6}

  def _fake_execute(module, spec, context):
    del context
    factor = factors[spec["kind"]]
    with torch.no_grad():
      module.weight.mul_(factor)
    module._eval_meta = {
      "selected_params": {
        "exact_plan": 16,
        "fixed_role": 8,
        "all_low": 0
      }[spec["kind"]],
      "budget_params": {
        "exact_plan": 8,
        "fixed_role": 4,
        "all_low": 0
      }[spec["kind"]],
      "selected_layer_count": 1 if spec["kind"] != "all_low" else 0,
      "estimated_weight_bytes": 16,
      "budget_ratio": spec.get("budget_ratio"),
      "low_quant_type": spec.get("low_quant_type"),
      "high_quant_type": spec.get("high_quant_type"),
      "plan_policy": spec["kind"],
      "plan_hash": None,
    }
    return module

  monkeypatch.setattr(evaluation, "_execute_candidate", _fake_execute)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **kw: True))
  torch.manual_seed(11)
  model = _Linear()
  original_weight = model.weight.detach().clone()
  inputs = [
    {
      "hidden_states": torch.randn(2, 4),
      "scale": 0.5
    },
    {
      "hidden_states": torch.randn(2, 4),
      "scale": 1.5
    },
  ]
  input_copies = copy.deepcopy(inputs)
  plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": "tests.toy:_Linear",
      "candidate_fingerprint": "0" * 64
    },
    "low_quant_type": "nvfp4",
    "high_layers": {
      "weight": "float8_per_row"
    },
    "low_layers": {},
    "candidate_layers": ["weight"],
    "supported_low_layers": ["weight"],
    "layer_metadata": {
      "weight": {
        "candidate_names": ["weight"],
        "num_params": 16,
        "weight_shape": [4, 4],
        "low_reason": None,
        "high_reason": None,
        "shard_mode": None,
        "tp_size": 1,
        "has_bias": False
      }
    },
    "fp4_kwargs": {
      "weight_scale_search": "rtn"
    },
    "topology": {
      "world_size": 1
    },
    "report": {
      "policy": "observer",
      "budget_ratio": 0.5,
      "budget_params": 8,
      "eligible_params": 16,
      "high_quant_type": "float8_per_row"
    },
  }
  cpu_rng = torch.get_rng_state().clone()
  report = evaluate_auto_precision_plans(
    model,
    candidates=[
      {
        "name": "exact_c",
        "kind": "exact_plan",
        "plan": plan
      },
      {
        "name": "fixed_c",
        "kind": "fixed_role",
        "budget_ratio": 0.25,
        "high_quant_type": "float8_per_row"
      },
      {
        "name": "low_c",
        "kind": "all_low"
      },
    ],
    inputs=inputs,
    quant_type="nvfp4",
    include_baselines=True,
  )
  assert torch.equal(torch.get_rng_state(), cpu_rng)
  assert [row["name"] for row in report["rows"]
          ] == ["exact_c", "fixed_c", "low_c", "all_low", "fixed_role_baseline"]
  assert [row["kind"] for row in report["rows"]
          ] == ["exact_plan", "fixed_role", "all_low", "all_low", "fixed_role"]
  assert report["rows"][4]["budget_ratio"] == 0.5
  assert report["rows"][4]["high_quant_type"] == "float8_per_row"
  assert report["metric"] == "velocity_rel_l2"
  assert report["num_inputs"] == 2
  assert report["velocity_shapes"] == [[2, 4], [2, 4]]
  json.dumps(report, allow_nan=False)
  assert torch.equal(model.weight, original_weight)
  for original, snapshot in zip(inputs, input_copies):
    assert torch.equal(original["hidden_states"], snapshot["hidden_states"])
  with torch.no_grad():
    reference = [
      torch.nn.functional.linear(item["hidden_states"], original_weight) * item["scale"]
      for item in inputs
    ]
  for row in report["rows"]:
    factor = factors[row["kind"]]
    expected = [
      float(
        torch.linalg.vector_norm(
          (factor - 1.0) * ref.double(), ord=2) / torch.linalg.vector_norm(ref.double(), ord=2))
      for ref in reference
    ]
    for got, want in zip(row["rel_l2"]["per_sample"], expected):
      assert abs(got - want) <= 1e-6
    assert abs(row["rel_l2"]["mean"] - sum(expected) / len(expected)) <= 1e-6
    assert row["is_finite"] is True

  repeat = evaluate_auto_precision_plans(
    model,
    candidates=[
      {
        "name": "exact_c",
        "kind": "exact_plan",
        "plan": plan
      },
      {
        "name": "fixed_c",
        "kind": "fixed_role",
        "budget_ratio": 0.25,
        "high_quant_type": "float8_per_row"
      },
      {
        "name": "low_c",
        "kind": "all_low"
      },
    ],
    inputs=inputs,
    quant_type="nvfp4",
    include_baselines=True,
  )
  assert repeat == report

  fixed_config = QuantizeConfig(backend="cache_dit",
                                quant_type="nvfp4",
                                regional_quantize=False,
                                auto_precision={
                                  "policy": "fixed_role",
                                  "high_quant_type": "float8_per_row",
                                  "budget_ratio": 0.25,
                                })
  configured = evaluate_auto_precision_plans(
    model,
    candidates=[{
      "name": "configured_fixed",
      "kind": "fixed_role"
    }],
    inputs=inputs,
    fixed_role_config=fixed_config,
    include_baselines=False,
  )
  assert [row["name"] for row in configured["rows"]] == ["configured_fixed"]
  assert configured["rows"][0]["budget_ratio"] == 0.25


def test_evaluate_auto_precision_plans_baselines_nonfinite_and_errors(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Multiple derived baselines, non-finite JSON safety and fail-closed validation."""
  import json

  import cache_dit.quantization.auto_precision_eval as evaluation
  from cache_dit.quantization import evaluate_auto_precision_plans

  class _Linear(torch.nn.Module):

    def __init__(self, weight: torch.Tensor) -> None:
      super().__init__()
      self.weight = torch.nn.Parameter(weight.clone())

    def forward(self, hidden_states: torch.Tensor):
      return torch.nn.functional.linear(hidden_states, self.weight)

  def _plan(ratio: float, name: str) -> dict:
    return {
      "format_version": 1,
      "match": "exact",
      "model": {
        "class": name,
        "candidate_fingerprint": "1" * 64
      },
      "low_quant_type": "nvfp4",
      "high_layers": {
        "weight": "float8_per_row"
      },
      "low_layers": {},
      "candidate_layers": ["weight"],
      "supported_low_layers": ["weight"],
      "layer_metadata": {
        "weight": {
          "candidate_names": ["weight"],
          "num_params": 16,
          "weight_shape": [4, 4],
          "low_reason": None,
          "high_reason": None,
          "shard_mode": None,
          "tp_size": 1,
          "has_bias": False
        }
      },
      "fp4_kwargs": {
        "weight_scale_search": "rtn"
      },
      "topology": {
        "world_size": 1
      },
      "report": {
        "policy": "observer",
        "budget_ratio": ratio,
        "high_quant_type": "float8_per_row"
      },
    }

  def _fake_execute(module, spec, context):
    del context
    if spec["name"] == "ones_candidate":
      return _Linear(torch.ones_like(module.weight))
    module._eval_meta = {
      "selected_params": 16,
      "budget_params": 8,
      "selected_layer_count": 1,
      "estimated_weight_bytes": 16,
      "budget_ratio": spec.get("budget_ratio"),
      "low_quant_type": spec.get("low_quant_type"),
      "high_quant_type": spec.get("high_quant_type"),
      "plan_policy": spec["kind"],
      "plan_hash": None,
    }
    return module

  monkeypatch.setattr(evaluation, "_execute_candidate", _fake_execute)
  model = _Linear(torch.zeros(4, 4))
  inputs = [{"hidden_states": torch.ones(2, 4)}]
  report = evaluate_auto_precision_plans(
    model,
    candidates=[
      {
        "name": "plan_a",
        "kind": "exact_plan",
        "plan": _plan(0.2, "a")
      },
      {
        "name": "plan_b",
        "kind": "exact_plan",
        "plan": _plan(0.5, "b")
      },
    ],
    inputs=inputs,
    quant_type="nvfp4",
    include_baselines=True,
  )
  names = [row["name"] for row in report["rows"]]
  assert names == [
    "plan_a", "plan_b", "all_low", "fixed_role_baseline_for:plan_a",
    "fixed_role_baseline_for:plan_b"
  ]
  assert report["rows"][3]["budget_ratio"] == 0.2
  assert report["rows"][4]["budget_ratio"] == 0.5
  json.dumps(report, allow_nan=False)

  without_baselines = evaluate_auto_precision_plans(
    model,
    candidates=[{
      "name": "plan_a",
      "kind": "exact_plan",
      "plan": _plan(0.2, "a")
    }],
    inputs=inputs,
    quant_type="nvfp4",
    include_baselines=False,
  )
  assert [row["name"] for row in without_baselines["rows"]] == ["plan_a"]

  non_finite = evaluate_auto_precision_plans(
    model,
    candidates=[{
      "name": "ones_candidate",
      "kind": "all_low"
    }],
    inputs=inputs,
    quant_type="nvfp4",
    include_baselines=False,
  )
  row = non_finite["rows"][0]
  assert row["is_finite"] is False
  assert row["rel_l2"]["per_sample"] == [None]
  assert row["rel_l2"]["mean"] is None
  json.dumps(non_finite, allow_nan=False)

  with pytest.raises(ValueError, match="at least one candidate"):
    evaluate_auto_precision_plans(model, [], inputs, quant_type="nvfp4")
  with pytest.raises(ValueError, match="at least one keyword"):
    evaluate_auto_precision_plans(model, [{
      "name": "low",
      "kind": "all_low"
    }], [],
                                  quant_type="nvfp4")
  with pytest.raises(ValueError, match="unsupported kind"):
    evaluate_auto_precision_plans(model, [{
      "name": "bad",
      "kind": "custom"
    }],
                                  inputs,
                                  quant_type="nvfp4")
  with pytest.raises(ValueError, match="invalid exact plan"):
    evaluate_auto_precision_plans(model, [{
      "name": "bad_plan",
      "kind": "exact_plan",
      "plan": {
        "format_version": 1
      }
    }],
                                  inputs,
                                  quant_type="nvfp4")
  with pytest.raises(TypeError, match="builder must return an nn.Module"):
    evaluate_auto_precision_plans(lambda: 1, [{
      "name": "low",
      "kind": "all_low"
    }],
                                  inputs,
                                  quant_type="nvfp4")
  quantized = _Linear(torch.zeros(4, 4))
  quantized._is_quantized = True
  with pytest.raises(ValueError, match="unquantized module"):
    evaluate_auto_precision_plans(quantized, [{
      "name": "low",
      "kind": "all_low"
    }],
                                  inputs,
                                  quant_type="nvfp4")


def test_fp4_fused_producer_source_contract():
  """The fused NVFP4 producer dispatch and padding ownership stay pinned."""

  from pathlib import Path

  import cache_dit

  source_path = Path(cache_dit.__file__).resolve().parents[2] / "csrc" / "kernels" / "fp4"
  source = (source_path / "quantize.cu").read_text(encoding="utf-8")
  whitelist = (3072, 4096, 6144, 8192, 9216, 12288, 15360)
  for cols in whitelist:
    assert source.count(f"case {cols}:") >= 2, f"missing fused dispatch for K={cols}"
  assert "cudaMemsetAsync(" not in source
  assert source.count("zero_padding_row_scales(") >= 3


def test_fp4_quantize_metadata_covers_fused_columns():
  """Python metadata for every fused column matches the native contract."""

  from torch._subclasses.fake_tensor import FakeTensorMode

  from cache_dit.kernels.fp4 import fp4_quantize
  from cache_dit.kernels.fp4 import fp4_quantize_swiglu

  with FakeTensorMode():
    for cols in (3072, 4096, 6144, 8192, 9216, 12288, 15360, 1024):
      rows = 129
      activation = torch.empty((rows, cols), dtype=torch.bfloat16, device="cuda")
      qdata, scales, global_scales = fp4_quantize(activation, level1=True)
      assert qdata.shape == (rows, cols // 2)
      assert qdata.dtype == torch.float4_e2m1fn_x2
      assert scales.shape == ((rows + 127) // 128 * 32, cols // 64 * 16)
      assert scales.dtype == torch.float8_e4m3fn
      assert global_scales.shape == (rows, )
      assert global_scales.dtype == torch.float32
    value = torch.empty((11, 3072), dtype=torch.bfloat16, device="cuda")
    gate = torch.empty((11, 3072), dtype=torch.bfloat16, device="cuda")
    for result in (fp4_quantize_swiglu(value,
                                       gate), fp4_quantize_swiglu(torch.cat((value, gate), dim=1))):
      assert result[0].shape == (11, 1536)
      assert result[1].shape == (32, 768)
      assert result[2].shape == (11, )
