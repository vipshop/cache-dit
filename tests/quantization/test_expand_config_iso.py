"""Isolation and override-validation tests for `QuantizeConfig.expand_configs`."""

import dataclasses
import threading

import pytest

import cache_dit.quantization.config as quant_config
from cache_dit import QuantizationObserverConfig, QuantizeConfig
from cache_dit.quantization.backend import QuantizeBackend

_EXPECTED_OVERRIDE_KEYS = frozenset({
  "auto_precision",
  "backend",
  "calibrate_fn",
  "exclude_layers",
  "filter_fn",
  "fp4_fused_mlp",
  "fp4_kwargs",
  "fp8_fused_mlp",
  "mxfp4_block_size",
  "mxfp4_quantize_device",
  "observer",
  "per_tensor_fallback",
  "precision_plan",
  "quant_type",
  "regional_quantize",
  "repeated_blocks",
  "serialize_to",
  "svdq_kwargs",
  "verbose",
})


def _reference_expand(config: QuantizeConfig):
  """Mirror the pre-fix expansion to pin value equivalence for legal configs."""
  if config.components_to_quantize is None:
    return [config]
  if isinstance(config.components_to_quantize, list):
    return [
      dataclasses.replace(config, components_to_quantize=[component])
      for component in config.components_to_quantize
    ]
  expanded = []
  for component, cfg in config.components_to_quantize.items():
    component_quant_type = cfg.get("quant_type", config.quant_type)
    component_backend = cfg.get("backend", config.backend)
    normalized_backend = (component_backend.value
                          if hasattr(component_backend, "value") else str(component_backend))
    component_fp4_kwargs = cfg.get(
      "fp4_kwargs",
      config.fp4_kwargs if component_quant_type in ("nvfp4", "nvfp4_weight_only")
      and str(normalized_backend).upper() == "CACHE_DIT" else None,
    )
    expanded.append(
      dataclasses.replace(
        config,
        backend=component_backend,
        components_to_quantize=[component],
        quant_type=component_quant_type,
        exclude_layers=cfg.get("exclude_layers", config.exclude_layers),
        regional_quantize=cfg.get("regional_quantize", config.regional_quantize),
        repeated_blocks=cfg.get("repeated_blocks", config.repeated_blocks),
        filter_fn=cfg.get("filter_fn", config.filter_fn),
        per_tensor_fallback=cfg.get("per_tensor_fallback", config.per_tensor_fallback),
        precision_plan=cfg.get("precision_plan", config.precision_plan),
        calibrate_fn=cfg.get("calibrate_fn", config.calibrate_fn),
        serialize_to=cfg.get("serialize_to", config.serialize_to),
        svdq_kwargs=cfg.get("svdq_kwargs", config.svdq_kwargs),
        fp8_fused_mlp=cfg.get("fp8_fused_mlp", config.fp8_fused_mlp),
        fp4_fused_mlp=cfg.get("fp4_fused_mlp", config.fp4_fused_mlp),
        mxfp4_block_size=cfg.get("mxfp4_block_size", config.mxfp4_block_size),
        mxfp4_quantize_device=cfg.get("mxfp4_quantize_device", config.mxfp4_quantize_device),
        verbose=cfg.get("verbose", config.verbose),
        observer=cfg.get("observer", config.observer),
        fp4_kwargs=component_fp4_kwargs,
        auto_precision=cfg.get("auto_precision", config.auto_precision),
      ))
  return expanded


def _assert_field_equivalence(actual: QuantizeConfig, expected: QuantizeConfig) -> None:
  assert type(actual) is QuantizeConfig
  for field in dataclasses.fields(QuantizeConfig):
    actual_value = getattr(actual, field.name)
    expected_value = getattr(expected, field.name)
    if callable(actual_value) or callable(expected_value):
      assert actual_value is expected_value, field.name
    else:
      assert actual_value == expected_value, field.name


def test_expand_configs_list_input_isolates_mutable_fields() -> None:
  config = QuantizeConfig(
    quant_type="float8_per_row",
    exclude_layers=["a"],
    repeated_blocks=["b"],
    precision_plan={"to_q": "float8_per_row"},
    observer={
      "enabled": False,
      "json_path": "obs.json",
      "layer_name_patterns": ["attn"]
    },
    components_to_quantize=["transformer", "text_encoder"],
  )
  expanded = QuantizeConfig.expand_configs(config)
  assert len(expanded) == 2
  first, second = expanded
  assert first.components_to_quantize == ["transformer"]
  assert second.components_to_quantize == ["text_encoder"]
  assert first.components_to_quantize is not second.components_to_quantize
  assert first.exclude_layers is not second.exclude_layers
  assert first.exclude_layers is not config.exclude_layers
  assert first.repeated_blocks is not second.repeated_blocks
  assert first.repeated_blocks is not config.repeated_blocks
  assert first.precision_plan is not second.precision_plan
  assert first.precision_plan is not config.precision_plan
  assert isinstance(first.observer, QuantizationObserverConfig)
  assert first.observer is not second.observer
  assert first.observer is not config.observer
  assert first.observer.layer_name_patterns is not config.observer.layer_name_patterns

  first.exclude_layers.append("mutated")
  first.repeated_blocks.append("mutated")
  first.precision_plan["to_k"] = "float8_per_block"
  first.observer.max_steps = 9
  first.observer.layer_name_patterns.append("mlp")
  assert second.exclude_layers == ["a"]
  assert config.exclude_layers == ["a"]
  assert second.repeated_blocks == ["b"]
  assert config.repeated_blocks == ["b"]
  assert second.precision_plan == {"to_q": "float8_per_row"}
  assert config.precision_plan == {"to_q": "float8_per_row"}
  assert second.observer.max_steps == 1
  assert config.observer.max_steps == 1
  assert second.observer.layer_name_patterns == ["attn"]
  assert config.observer.layer_name_patterns == ["attn"]

  config.exclude_layers.append("source_later")
  assert first.exclude_layers == ["a", "mutated"]
  assert second.exclude_layers == ["a"]


def test_expand_configs_dict_input_isolates_siblings_and_source() -> None:
  config = QuantizeConfig(
    quant_type="float8_per_row",
    exclude_layers=["a"],
    repeated_blocks=["b"],
    precision_plan={"to_q": "float8_per_row"},
    observer={
      "enabled": False,
      "json_path": "obs.json",
      "layer_name_patterns": ["attn"]
    },
    components_to_quantize={
      "transformer": {
        "quant_type": "float8_per_block"
      },
      "transformer_2": {},
    },
  )
  expanded = QuantizeConfig.expand_configs(config)
  assert len(expanded) == 2
  first, second = expanded
  assert first.quant_type == "float8_per_block"
  assert second.quant_type == "float8_per_row"
  assert first.exclude_layers is not second.exclude_layers
  assert first.exclude_layers is not config.exclude_layers
  assert first.repeated_blocks is not second.repeated_blocks
  assert first.repeated_blocks is not config.repeated_blocks
  assert first.precision_plan is not second.precision_plan
  assert first.precision_plan is not config.precision_plan
  assert first.observer is not second.observer
  assert first.observer is not config.observer
  assert first.observer.layer_name_patterns is not config.observer.layer_name_patterns

  first.exclude_layers.append("mutated")
  first.repeated_blocks.append("mutated")
  first.precision_plan["to_k"] = "float8_per_block"
  first.observer.max_steps = 9
  assert second.exclude_layers == ["a"]
  assert config.exclude_layers == ["a"]
  assert second.repeated_blocks == ["b"]
  assert config.repeated_blocks == ["b"]
  assert second.precision_plan == {"to_q": "float8_per_row"}
  assert config.precision_plan == {"to_q": "float8_per_row"}
  assert second.observer.max_steps == 1
  assert config.observer.max_steps == 1


def test_expand_configs_dict_overrides_do_not_share_caller_containers() -> None:
  shared_exclude = ["shared"]
  repeated = ["rb"]
  precision = {"to_q": "float8_per_row"}
  caller_components = {
    "transformer": {
      "quant_type": "float8_per_block",
      "exclude_layers": shared_exclude,
      "repeated_blocks": repeated,
      "precision_plan": precision,
    },
    "text_encoder": {
      "exclude_layers": shared_exclude,
    },
  }
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize=caller_components,
  )
  first, second = QuantizeConfig.expand_configs(config)
  assert first.exclude_layers is not shared_exclude
  assert second.exclude_layers is not shared_exclude
  assert first.exclude_layers is not second.exclude_layers
  assert first.repeated_blocks is not repeated
  assert first.precision_plan is not precision

  first.exclude_layers.append("mutated")
  first.repeated_blocks.append("mutated")
  first.precision_plan["to_k"] = "float8_weight_only"
  assert shared_exclude == ["shared"]
  assert repeated == ["rb"]
  assert precision == {"to_q": "float8_per_row"}
  assert second.exclude_layers == ["shared"]
  assert caller_components["transformer"]["exclude_layers"] == ["shared"]
  assert caller_components["text_encoder"]["exclude_layers"] == ["shared"]


def test_expand_configs_isolates_fp4_kwargs_and_auto_precision() -> None:
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    fp4_kwargs={"weight_scale_search": "4o6"},
    auto_precision={
      "policy": "fixed_role",
      "high_quant_type": "float8_per_row"
    },
    components_to_quantize={
      "transformer": {},
      "transformer_2": {},
    },
  )
  first, second = QuantizeConfig.expand_configs(config)
  assert first.fp4_kwargs == {"weight_scale_search": "4o6"}
  assert first.fp4_kwargs is not second.fp4_kwargs
  assert first.fp4_kwargs is not config.fp4_kwargs
  assert first.auto_precision == second.auto_precision
  assert first.auto_precision is not second.auto_precision
  assert first.auto_precision is not config.auto_precision

  first.fp4_kwargs["weight_scale_search"] = "rtn"
  first.auto_precision["budget_ratio"] = 0.5
  assert second.fp4_kwargs == {"weight_scale_search": "4o6"}
  assert config.fp4_kwargs == {"weight_scale_search": "4o6"}
  assert second.auto_precision["budget_ratio"] == 0.2
  assert config.auto_precision["budget_ratio"] == 0.2


def test_expand_configs_preserves_callable_references_without_deepcopy() -> None:

  class CallableWithLock:

    def __init__(self):
      self.lock = threading.Lock()

    def __call__(self, *args, **kwargs):
      return True

  filter_fn = CallableWithLock()
  calibrate_fn = lambda model: None
  config = QuantizeConfig(
    quant_type="float8_per_row",
    filter_fn=filter_fn,
    calibrate_fn=calibrate_fn,
    components_to_quantize={
      "transformer": {
        "filter_fn": lambda module, name: False,
      },
      "text_encoder": {},
    },
  )
  first, second = QuantizeConfig.expand_configs(config)
  assert first.filter_fn is not filter_fn
  assert first.filter_fn(None, "") is False
  assert second.filter_fn is filter_fn
  assert config.filter_fn is filter_fn
  assert first.calibrate_fn is calibrate_fn
  assert second.calibrate_fn is calibrate_fn

  calibration_fn = CallableWithLock()
  auto_config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    auto_precision={
      "policy": "observer",
      "calibration_fn": calibration_fn,
    },
    components_to_quantize={
      "transformer": {},
      "transformer_2": {},
    },
  )
  auto_first, auto_second = QuantizeConfig.expand_configs(auto_config)
  assert auto_first.auto_precision["calibration_fn"] is calibration_fn
  assert auto_second.auto_precision["calibration_fn"] is calibration_fn


def test_expand_configs_none_components_returns_same_config() -> None:
  config = QuantizeConfig(quant_type="float8_per_row", exclude_layers=["a"])
  expanded = QuantizeConfig.expand_configs(config)
  assert len(expanded) == 1
  assert expanded[0] is config


def test_component_override_keys_match_expand_configs_reads() -> None:
  assert quant_config._COMPONENT_OVERRIDE_KEYS == _EXPECTED_OVERRIDE_KEYS


def test_expand_configs_rejects_unknown_override_key() -> None:
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "transformer": {
        "quant_type": "float8_per_block",
        "unknown_subkey_xyz": 123,
      }
    },
  )
  with pytest.raises(ValueError) as excinfo:
    QuantizeConfig.expand_configs(config)
  message = str(excinfo.value)
  assert "transformer" in message
  assert "unknown_subkey_xyz" in message
  assert "allowed keys" in message
  assert "exclude_layers" in message


def test_expand_configs_rejects_unknown_key_on_later_component(monkeypatch) -> None:
  calls = []
  original_replace = dataclasses.replace

  def spy_replace(*args, **kwargs):
    calls.append(1)
    return original_replace(*args, **kwargs)

  monkeypatch.setattr(quant_config.dataclasses, "replace", spy_replace)
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "transformer": {
        "exclude_layers": ["a"]
      },
      "text_encoder": {
        "unknown_subkey_xyz": 1
      },
    },
  )
  with pytest.raises(ValueError, match="text_encoder") as excinfo:
    QuantizeConfig.expand_configs(config)
  assert "unknown_subkey_xyz" in str(excinfo.value)
  assert calls == []


@pytest.mark.parametrize("bad_override", ["float8_per_block", ["float8_per_block"], 3])
def test_expand_configs_rejects_non_mapping_component_override(bad_override) -> None:
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={"transformer": bad_override},
  )
  with pytest.raises(TypeError) as excinfo:
    QuantizeConfig.expand_configs(config)
  message = str(excinfo.value)
  assert "transformer" in message
  assert type(bad_override).__name__ in message


def test_svdq_configs_cannot_combine_with_components_to_quantize() -> None:
  # `__post_init__` rejects SVDQ + components_to_quantize, so svdq_kwargs overrides stay
  # unreachable through public construction; expand_configs still isolates them defensively.
  with pytest.raises(ValueError, match="components_to_quantize is not supported"):
    QuantizeConfig(quant_type="svdq_int4_r32_dq", components_to_quantize=["transformer"])


def test_expand_configs_list_input_matches_reference_values() -> None:
  config = QuantizeConfig(
    quant_type="float8_per_row",
    exclude_layers=["a"],
    regional_quantize=False,
    repeated_blocks=["b"],
    filter_fn=lambda module, name: True,
    per_tensor_fallback=False,
    precision_plan={"to_q": "float8_per_row"},
    calibrate_fn=lambda model: None,
    verbose=True,
    observer={
      "enabled": False,
      "json_path": "obs.json"
    },
    components_to_quantize=["transformer", "text_encoder"],
  )
  actual = QuantizeConfig.expand_configs(config)
  expected = _reference_expand(config)
  assert len(actual) == len(expected) == 2
  for actual_cfg, expected_cfg in zip(actual, expected):
    _assert_field_equivalence(actual_cfg, expected_cfg)


def test_expand_configs_dict_input_matches_reference_values(tmp_path) -> None:
  filter_fn = lambda module, name: True
  calibrate_fn = lambda model: None
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    exclude_layers=["base"],
    regional_quantize=True,
    repeated_blocks=["base_block"],
    per_tensor_fallback=True,
    verbose=False,
    fp4_kwargs={"weight_scale_search": "4o6"},
    components_to_quantize={
      "transformer": {
        "quant_type": "nvfp4",
        "backend": "cache_dit",
        "exclude_layers": ["t"],
        "regional_quantize": False,
        "repeated_blocks": ["tb"],
        "filter_fn": filter_fn,
        "per_tensor_fallback": False,
        "precision_plan": {
          "to_q": "nvfp4"
        },
        "fp4_kwargs": {
          "weight_scale_search": "rtn"
        },
        "fp4_fused_mlp": True,
        "mxfp4_block_size": 32,
        "mxfp4_quantize_device": "cpu",
        "verbose": True,
        "observer": {
          "enabled": False,
          "json_path": "obs.json"
        },
      },
      "text_encoder": {
        "quant_type": "float8_per_row",
        "backend": "torchao",
        "exclude_layers": ["te"],
        "calibrate_fn": calibrate_fn,
        "serialize_to": str(tmp_path / "ta_out"),
        "precision_plan": {
          "to_k": "float8_per_row"
        },
        "fp4_kwargs": None,
        "fp8_fused_mlp": False,
      },
      "aux": {
        "quant_type": "float8_per_row",
        "backend": "cache_dit",
        "fp8_fused_mlp": True,
      },
      "controlnet": {},
    },
  )
  actual = QuantizeConfig.expand_configs(config)
  expected = _reference_expand(config)
  assert len(actual) == len(expected) == 4
  for actual_cfg, expected_cfg in zip(actual, expected):
    _assert_field_equivalence(actual_cfg, expected_cfg)
  by_component = {cfg.components_to_quantize[0]: cfg for cfg in actual}
  assert by_component["transformer"].fp4_kwargs == {"weight_scale_search": "rtn"}
  assert by_component["transformer"].fp4_fused_mlp is True
  assert by_component["transformer"].filter_fn is filter_fn
  assert by_component["text_encoder"].calibrate_fn is calibrate_fn
  assert by_component["text_encoder"].fp4_kwargs is None
  assert by_component["aux"].fp8_fused_mlp is True
  assert by_component["aux"].fp4_kwargs is None
  assert by_component["controlnet"].quant_type == "nvfp4"
  assert by_component["controlnet"].fp4_kwargs == {"weight_scale_search": "4o6"}
  assert not (tmp_path / "ta_out").exists()


def test_expand_configs_auto_precision_override_matches_reference_values() -> None:
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    fp4_kwargs={"weight_scale_search": "4o6"},
    auto_precision={
      "policy": "fixed_role",
      "high_quant_type": "float8_per_row"
    },
    components_to_quantize={
      "transformer": {
        "auto_precision": {
          "policy": "fixed_role",
          "high_quant_type": "float8_per_row",
          "budget_ratio": 0.5,
        },
      },
      "text_encoder": {},
    },
  )
  actual = QuantizeConfig.expand_configs(config)
  expected = _reference_expand(config)
  assert len(actual) == len(expected) == 2
  for actual_cfg, expected_cfg in zip(actual, expected):
    _assert_field_equivalence(actual_cfg, expected_cfg)
  assert actual[0].auto_precision["budget_ratio"] == 0.5
  assert actual[1].auto_precision["budget_ratio"] == 0.2


def test_expanded_configs_report_single_component_quant_types() -> None:
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "transformer": {
        "quant_type": "float8_per_block"
      },
      "text_encoder": {
        "quant_type": "float8_weight_only"
      },
    },
  )
  expanded = QuantizeConfig.expand_configs(config)
  assert [cfg.component_quant_types() for cfg in expanded] == [
    {
      "transformer": "float8_per_block"
    },
    {
      "text_encoder": "float8_weight_only"
    },
  ]
  assert expanded[0].backend == QuantizeBackend.TORCHAO
  assert expanded[1].backend == QuantizeBackend.TORCHAO


# On CPU-only runners the compiled extension / torchao are unavailable, so QuantizeConfig's
# construction-time platform gate rejects config-only test fixtures. Treat those backends as
# supported on CPU only; real GPU runs always take the passthrough branch.
def _mock_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch

  if torch.cuda.is_available():
    return
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


@pytest.fixture(autouse=True)
def _mock_quant_backend_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  _mock_platform_support(monkeypatch)


# Shared-input activation quantization contracts. Prescreen measurements on diffusers attention
# projections (separate quantized to_q/to_k/to_v reading one hidden_states tensor, with QK-norm
# applied after projection) show the removable duplicate QKV activation quantization is far below
# the 3% denoise-step GPU budget, so no cross-linear activation-quantization reuse is enabled.
# These CPU contracts pin the properties any such reuse would depend on: quantize_input is a
# deterministic, non-mutating function of the input tensor, forward_quant consumes the quantized
# pair without mutating it, and two quantized linears sharing one input tensor remain stateless.
def test_qw8a8_quantize_input_deterministic_and_alias_free(monkeypatch) -> None:
  import torch

  import cache_dit.quantization.fp8.linear as fp8_linear
  from cache_dit.kernels.fp8 import fp8_quantize_torch

  monkeypatch.setattr(fp8_linear, "fp8_quantize", fp8_quantize_torch)
  torch.manual_seed(0)
  cases = {
    "per_row": 24,
    "per_tensor": 24,
    "per_block": 128,
  }
  for mode, k in cases.items():
    layer = fp8_linear.QW8A8Linear(in_features=k, out_features=16, mode=mode, bias=True)
    for leading in ((4, ), (2, 3)):
      x = torch.randn(*leading, k, dtype=torch.bfloat16)
      x_ref = x.clone()
      q1, s1 = layer.quantize_input(x)
      q2, s2 = layer.quantize_input(x)
      assert torch.equal(q1, q2)
      assert torch.equal(s1, s2)
      assert torch.equal(x, x_ref)
      rows = x.numel() // k
      assert q1.shape == (rows, layer.quantized_in_features)
      assert q1.dtype == torch.float8_e4m3fn
      assert s1.dtype == torch.float32
      expected_scale_shape = {
        "per_row": (rows, ),
        "per_tensor": (1, ),
        "per_block": (rows, layer.quantized_in_features // 128),
      }[mode]
      assert tuple(s1.shape) == expected_scale_shape
      x.add_(1.0)
      q3, s3 = layer.quantize_input(x)
      assert not torch.equal(q1, q3)
      assert not torch.equal(s1, s3)
    empty = torch.empty(0, k, dtype=torch.bfloat16)
    qe, se = layer.quantize_input(empty)
    assert qe.shape == (0, layer.quantized_in_features)
    assert qe.dtype == torch.float8_e4m3fn
    expected_empty_scale_shape = {
      "per_row": (0, ),
      "per_tensor": (1, ),
      "per_block": (0, layer.quantized_in_features // 128),
    }[mode]
    assert tuple(se.shape) == expected_empty_scale_shape


def test_qw8a8_forward_matches_quantize_input_and_forward_quant(monkeypatch) -> None:
  import torch

  import cache_dit.quantization.fp8.linear as fp8_linear
  from cache_dit.kernels.fp8 import fp8_quantize_torch

  monkeypatch.setattr(fp8_linear, "fp8_quantize", fp8_quantize_torch)

  def fake_fp8_gemm(qx, wq, sx, sw, bias=None, mode="per_row", activation=None):
    assert mode == "per_row"
    assert activation is None
    act = qx.float() * sx.reshape(-1, 1)
    weight = wq.float() * sw.reshape(-1, 1)
    out = act @ weight.t()
    if bias is not None:
      out = out + bias.float()
    return out.to(torch.bfloat16)

  monkeypatch.setattr(fp8_linear, "fp8_gemm", fake_fp8_gemm)
  torch.manual_seed(1)
  weight = torch.randn(16, 32, dtype=torch.bfloat16)
  bias = torch.randn(16, dtype=torch.bfloat16)
  layer = fp8_linear.QW8A8Linear(in_features=32, out_features=16, mode="per_row", bias=True)
  qweight, wscales = fp8_quantize_torch(weight, mode="per_row", is_weight=True)
  layer.qweight.copy_(qweight)
  layer.wscales.copy_(wscales)
  layer.bias.data.copy_(bias)
  layer.mark_native_buffers_ready()

  x = torch.randn(2, 3, 32, dtype=torch.bfloat16)
  x_ref = x.clone()
  qx, sx = layer.quantize_input(x)
  qx_ref, sx_ref = qx.clone(), sx.clone()
  y_forward = layer(x)
  y_quant = layer.forward_quant(qx, sx, x.shape[:-1])
  y_quant_repeat = layer.forward_quant(qx, sx, x.shape[:-1])
  assert torch.equal(qx, qx_ref)
  assert torch.equal(sx, sx_ref)
  assert torch.equal(x, x_ref)
  assert torch.equal(y_forward, y_quant)
  assert torch.equal(y_quant, y_quant_repeat)
  assert y_forward.shape == (2, 3, 16)
  assert y_forward.dtype == torch.bfloat16


def test_nvfp4_quantize_input_and_forward_contract_cpu(monkeypatch) -> None:
  import torch

  import cache_dit.quantization.fp4.linear as fp4_linear

  seen_shapes = []

  def fake_fp4_quantize(flat):
    seen_shapes.append(tuple(flat.shape))
    gx = flat.float().abs().amax(dim=1) / 6.0 + 1.0
    qx = flat.float().div(gx.reshape(-1, 1)).to(torch.bfloat16)
    sx = torch.ones((flat.shape[0], flat.shape[1] // 16), dtype=torch.float32)
    return qx, sx, gx

  def fake_fp4_gemm(qx, wq, sx, ws, gx, wgs, bias=None, activation=None):
    assert activation is None
    out = qx.float().narrow(1, 0, wq.shape[1]) * gx.reshape(-1, 1)
    if bias is not None:
      out = out + bias.float()
    return out.reshape(qx.shape[0], wq.shape[0]).to(torch.bfloat16)

  monkeypatch.setattr(fp4_linear, "fp4_quantize", fake_fp4_quantize)
  monkeypatch.setattr(fp4_linear, "fp4_gemm", fake_fp4_gemm)
  torch.manual_seed(2)
  layer = fp4_linear.NVFP4Linear(in_features=24, out_features=16, bias=True)
  assert layer.bias.shape == (layer.quantized_out_features, )
  layer.bias.data.normal_()
  x = torch.randn(2, 3, 24, dtype=torch.bfloat16)
  x_ref = x.clone()
  q1, s1, g1 = layer.quantize_input(x)
  q2, s2, g2 = layer.quantize_input(x)
  assert seen_shapes == [(6, layer.quantized_in_features), (6, layer.quantized_in_features)]
  assert layer.quantized_in_features == 256
  assert torch.equal(q1, q2)
  assert torch.equal(s1, s2)
  assert torch.equal(g1, g2)
  assert torch.equal(x, x_ref)
  q_ref, s_ref, g_ref = q1.clone(), s1.clone(), g1.clone()
  y_forward = layer(x)
  y_quant = layer.forward_quant(q1, s1, g1, x.shape[:-1])
  assert torch.equal(q1, q_ref)
  assert torch.equal(s1, s_ref)
  assert torch.equal(g1, g_ref)
  assert torch.equal(y_forward, y_quant)
  assert y_forward.shape == (2, 3, 16)
  assert y_forward.dtype == torch.bfloat16
  x.add_(1.0)
  q3, _, _ = layer.quantize_input(x)
  assert not torch.equal(q1, q3)


def test_shared_input_quantized_linear_pair_is_stateless(monkeypatch) -> None:
  import torch

  import cache_dit.quantization.fp8.linear as fp8_linear
  from cache_dit.kernels.fp8 import fp8_quantize_torch

  monkeypatch.setattr(fp8_linear, "fp8_quantize", fp8_quantize_torch)
  torch.manual_seed(3)
  dim_in = 32
  x = torch.randn(1, 5, dim_in, dtype=torch.bfloat16)
  x_ref = x.clone()
  version_before = x._version
  q_layer = fp8_linear.QW8A8Linear(dim_in, 16, mode="per_row", bias=False)
  k_layer = fp8_linear.QW8A8Linear(dim_in, 16, mode="per_row", bias=False)
  t_layer = fp8_linear.QW8A8Linear(dim_in, 16, mode="per_tensor", bias=False)
  q_qx, q_sx = q_layer.quantize_input(x)
  k_qx, k_sx = k_layer.quantize_input(x)
  t_qx, t_sx = t_layer.quantize_input(x)
  assert torch.equal(q_qx, k_qx)
  assert torch.equal(q_sx, k_sx)
  assert not torch.equal(q_qx, t_qx)
  assert torch.equal(x, x_ref)
  assert x._version == version_before
  ref_qx, ref_sx = fp8_quantize_torch(x.reshape(-1, dim_in), mode="per_row")
  assert torch.equal(q_qx, ref_qx)
  assert torch.equal(q_sx, ref_sx)
