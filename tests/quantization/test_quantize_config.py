import warnings

import pytest

from cache_dit.quantization import QuantizeConfig


@pytest.mark.parametrize("quant_type", ["svdq_int4_r128_dq", "svdq_nvfp4_r128_dq"])
def test_quantize_config_strify_keeps_identity_svdq_dq_name(quant_type: str) -> None:
  config = QuantizeConfig(quant_type=quant_type)

  assert config.strify() == quant_type
  assert config.get_svdq_rank() == 128


def test_quantize_config_accepts_svdq_nvfp4_ptq() -> None:
  config = QuantizeConfig(
    quant_type="svdq_nvfp4_r64",
    calibrate_fn=lambda **_: None,
    serialize_to=".tmp/tests/test_quantize_config_nvfp4_ptq",
  )

  assert config.is_svdq_ptq()
  assert config.get_svdq_precision() == "nvfp4"
  assert config.serialize_to.endswith("svdq_nvfp4_r64.safetensors")


def test_quantize_config_rejects_deprecated_runtime_kernel() -> None:
  with pytest.raises(ValueError, match="deprecated"):
    QuantizeConfig(
      quant_type="svdq_nvfp4_r128_dq",
      svdq_kwargs={"runtime_kernel": "v2"},
    )


def test_quantize_config_maps_bare_flashinfer_to_the_cutlass_chain() -> None:
  config = QuantizeConfig(
    quant_type="svdq_nvfp4_r32_dq",
    svdq_kwargs={"runtime_kernel": "flashinfer"},
  )

  assert config.svdq_kwargs["runtime_kernel"] == "flashinfer+cutlass-sm120"
  assert QuantizeConfig(
    quant_type="svdq_nvfp4_r32_dq",
    svdq_kwargs={
      "runtime_kernel": "flashinfer+cute-dsl"
    },
  ).svdq_kwargs["runtime_kernel"] == "flashinfer+cute-dsl"
  # The default runtime stays native.
  assert QuantizeConfig(quant_type="svdq_nvfp4_r32_dq").svdq_kwargs["runtime_kernel"] is None


@pytest.mark.parametrize("quant_type,match", [
  ("svdq_int4_r32_dq", "only supported for NVFP4"),
  ("svdq_nvfp4_r48_dq", "requires rank > 0 and a multiple of 32"),
  ("svdq_nvfp4_r0_dq", "requires rank > 0 and a multiple of 32"),
])
def test_quantize_config_rejects_unsupported_flashinfer_shapes(quant_type: str, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    QuantizeConfig(
      quant_type=quant_type,
      svdq_kwargs={"runtime_kernel": "flashinfer+cute-dsl"},
    )


@pytest.mark.parametrize("quant_type", ["svdq_nvfp4_r96_dq", "svdq_nvfp4_r128_dq"])
def test_quantize_config_requires_the_cute_chain_off_rank(quant_type: str) -> None:
  with pytest.raises(ValueError, match="only supports ranks"):
    QuantizeConfig(quant_type=quant_type, svdq_kwargs={"runtime_kernel": "flashinfer"})
  config = QuantizeConfig(
    quant_type=quant_type,
    svdq_kwargs={"runtime_kernel": "flashinfer+cute-dsl"},
  )
  assert config.svdq_kwargs["runtime_kernel"] == "flashinfer+cute-dsl"


@pytest.mark.parametrize("option", [{"fused_mlp": True}, {"layerwise_offload": True}])
def test_quantize_config_rejects_flashinfer_with_native_only_options(option: dict) -> None:
  with pytest.raises(ValueError, match="runtime_kernel.*flashinfer"):
    QuantizeConfig(
      quant_type="svdq_nvfp4_r32_dq",
      svdq_kwargs={
        "runtime_kernel": "flashinfer",
        **option
      },
    )


def test_quantize_config_resolves_default_lora_layout() -> None:
  config = QuantizeConfig(
    quant_type="svdq_nvfp4_r128_dq",
    svdq_kwargs={"runtime_kernel": "cute"},
  )

  assert config.svdq_kwargs["lora_layout"] is None


def test_quantize_config_accepts_row_major_with_cute() -> None:
  config = QuantizeConfig(
    quant_type="svdq_nvfp4_r128_dq",
    svdq_kwargs={
      "runtime_kernel": "cute",
      "lora_layout": "row_major"
    },
  )

  assert config.svdq_kwargs["lora_layout"] == "row_major"


def test_quantize_config_rejects_row_major_without_cute() -> None:
  with pytest.raises(ValueError, match="requires.*runtime_kernel.*cute"):
    QuantizeConfig(
      quant_type="svdq_nvfp4_r128_dq",
      svdq_kwargs={"lora_layout": "row_major"},
    )


def test_quantize_config_rejects_unknown_lora_layout() -> None:
  with pytest.raises(ValueError, match="lora_layout"):
    QuantizeConfig(
      quant_type="svdq_nvfp4_r128_dq",
      svdq_kwargs={
        "runtime_kernel": "cute",
        "lora_layout": "v1"
      },
    )


def test_quantize_config_accepts_explicit_native_lora_layout() -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={"lora_layout": "native"},
  )

  assert config.svdq_kwargs["lora_layout"] == "native"


def test_quantize_config_fused_mlp_keeps_the_cute_row_major_default() -> None:
  # The fused epilogue writes either D layout, so enabling it must not change the runtime default.
  config = QuantizeConfig(
    quant_type="svdq_nvfp4_r128_dq",
    svdq_kwargs={
      "runtime_kernel": "cute",
      "fused_mlp": True
    },
  )

  assert config.svdq_kwargs["lora_layout"] is None


def test_quantize_config_accepts_row_major_with_fused_mlp() -> None:
  config = QuantizeConfig(
    quant_type="svdq_nvfp4_r128_dq",
    svdq_kwargs={
      "runtime_kernel": "cute",
      "lora_layout": "row_major",
      "fused_mlp": True
    },
  )

  assert config.svdq_kwargs["lora_layout"] == "row_major"


def test_quantize_config_strify_appends_weight_svdq_dq_name() -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={"smooth_strategy": "weight"},
  )

  assert config.strify() == "svdq_int4_r128_dq_weight"


def test_quantize_config_strify_appends_weight_inv_svdq_dq_name() -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={"smooth_strategy": "weight_inv"},
  )

  assert config.strify() == "svdq_int4_r128_dq_weight_inv"


def test_quantize_config_strify_appends_few_shot_svdq_dq_name() -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={"smooth_strategy": "few_shot"},
  )

  assert config.strify() == "svdq_int4_r128_dq_few_shot_auto"


def test_quantize_config_strify_appends_few_shot_relax_strategy_name() -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={
      "smooth_strategy": "few_shot",
      "few_shot_relax_strategy": "auto",
    },
  )

  assert config.strify() == "svdq_int4_r128_dq_few_shot_auto"


def test_quantize_config_strify_appends_few_shot_stable_auto_relax_strategy_name() -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={
      "smooth_strategy": "few_shot",
      "few_shot_relax_strategy": "stable_auto",
    },
  )

  assert config.strify() == "svdq_int4_r128_dq_few_shot_stable_auto"


def test_quantize_config_svdq_dq_few_shot_defaults_are_resolved() -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={"smooth_strategy": "few_shot"},
  )

  assert config.is_svdq_dq_few_shot()
  assert config.get_svdq_kwargs()["few_shot_steps"] == 1
  assert config.get_svdq_kwargs()["few_shot_relax_factor"] == 1.5
  assert config.get_svdq_kwargs()["few_shot_relax_top_ratio"] == 0.25
  assert config.get_svdq_kwargs()["few_shot_relax_strategy"] == "auto"
  assert config.get_svdq_kwargs()["few_shot_auto_compile"] is False


def test_quantize_config_svdq_dq_few_shot_warns_for_large_relax_factor() -> None:
  with pytest.warns(RuntimeWarning, match="oversmooth or blur outputs"):
    QuantizeConfig(
      quant_type="svdq_int4_r128_dq",
      svdq_kwargs={
        "smooth_strategy": "few_shot",
        "few_shot_relax_factor": 4.0,
      },
    )


def test_quantize_config_svdq_dq_few_shot_fixed_skips_large_relax_warning() -> None:
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    config = QuantizeConfig(
      quant_type="svdq_int4_r128_dq",
      svdq_kwargs={
        "smooth_strategy": "few_shot",
        "few_shot_relax_factor": 4.0,
        "few_shot_relax_strategy": "fixed",
      },
    )

  assert config.get_svdq_kwargs()["few_shot_relax_strategy"] == "fixed"
  assert caught == []


def test_quantize_config_svdq_dq_few_shot_rejects_invalid_relax_values() -> None:
  try:
    QuantizeConfig(
      quant_type="svdq_int4_r128_dq",
      svdq_kwargs={
        "smooth_strategy": "few_shot",
        "few_shot_relax_factor": 0.0,
      },
    )
  except ValueError as exc:
    assert "few_shot_relax_factor" in str(exc)
  else:
    raise AssertionError("Expected invalid few_shot_relax_factor to raise ValueError.")

  try:
    QuantizeConfig(
      quant_type="svdq_int4_r128_dq",
      svdq_kwargs={
        "smooth_strategy": "few_shot",
        "few_shot_relax_factor": 0.5,
      },
    )
  except ValueError as exc:
    assert "few_shot_relax_factor" in str(exc)
    assert ">= 1.0" in str(exc)
  else:
    raise AssertionError("Expected few_shot_relax_factor < 1.0 to raise ValueError.")

  try:
    QuantizeConfig(
      quant_type="svdq_int4_r128_dq",
      svdq_kwargs={
        "smooth_strategy": "few_shot",
        "few_shot_relax_top_ratio": 1.5,
      },
    )
  except ValueError as exc:
    assert "few_shot_relax_top_ratio" in str(exc)
  else:
    raise AssertionError("Expected invalid few_shot_relax_top_ratio to raise ValueError.")

  try:
    QuantizeConfig(
      quant_type="svdq_int4_r128_dq",
      svdq_kwargs={
        "smooth_strategy": "few_shot",
        "few_shot_relax_strategy": "unknown",
      },
    )
  except ValueError as exc:
    assert "few_shot_relax_strategy" in str(exc)
  else:
    raise AssertionError("Expected invalid few_shot_relax_strategy to raise ValueError.")


def test_quantize_config_svdq_dq_few_shot_normalizes_top_q4_alias() -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={
      "smooth_strategy": "few_shot",
      "few_shot_relax_strategy": "top_q4",
    },
  )

  assert config.get_svdq_kwargs()["few_shot_relax_strategy"] == "top"


@pytest.mark.parametrize("strategy", ["fixed", "auto", "stable_auto", "power", "log", "rank"])
def test_quantize_config_svdq_dq_few_shot_accepts_relax_strategies(strategy: str) -> None:
  config = QuantizeConfig(
    quant_type="svdq_int4_r128_dq",
    svdq_kwargs={
      "smooth_strategy": "few_shot",
      "few_shot_relax_strategy": strategy,
    },
  )

  assert config.get_svdq_kwargs()["few_shot_relax_strategy"] == strategy


def test_quantize_config_fp8_fused_mlp_strify_and_component_expansion() -> None:
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="float8_per_row",
    fp8_fused_mlp=True,
    components_to_quantize={
      "transformer": {
        "fp8_fused_mlp": True,
      },
    },
  )
  assert config.strify() == "<transformer:float8_per_row_cache_dit_fused_mlp>"
  expanded = QuantizeConfig.expand_configs(config)
  assert len(expanded) == 1
  assert expanded[0].fp8_fused_mlp is True


@pytest.mark.parametrize("backend,quant_type", [
  ("torchao", "float8_per_row"),
  ("cache_dit", "nvfp4"),
  ("cache_dit", "svdq_nvfp4_r32_dq"),
])
def test_quantize_config_rejects_fp8_fused_mlp_on_other_paths(backend: str,
                                                              quant_type: str) -> None:
  with pytest.raises(ValueError, match="fp8_fused_mlp=True requires"):
    QuantizeConfig(backend=backend, quant_type=quant_type, fp8_fused_mlp=True)


def test_auto_precision_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  calibration = lambda module=None, model=None: None
  cfg = QuantizeConfig(backend="cache_dit",
                       quant_type="nvfp4",
                       auto_precision={"calibration_fn": calibration})
  assert cfg.get_auto_precision() == {
    "enabled": True,
    "high_quant_type": "float8_per_row",
    "budget_ratio": 0.2,
    "policy": "observer",
    "calibration_fn": calibration,
  }
  disabled = QuantizeConfig(backend="cache_dit",
                            quant_type="nvfp4",
                            auto_precision={"enabled": False})
  assert disabled.auto_precision is None
  assert disabled.get_auto_precision() == {}
  fixed = QuantizeConfig(backend="cache_dit",
                         quant_type="nvfp4",
                         auto_precision={
                           "policy": "fixed_role",
                           "high_quant_type": "BF16",
                           "budget_ratio": 0.5,
                         })
  assert fixed.get_auto_precision()["high_quant_type"] == "bf16"
  assert fixed.get_auto_precision()["policy"] == "fixed_role"
  scoped = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "bf16",
                            "budget_scope": "total",
                          })
  assert scoped.get_auto_precision()["budget_scope"] == "total"
  with pytest.raises(ValueError, match="budget_scope"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   auto_precision={
                     "policy": "fixed_role",
                     "budget_scope": "invalid",
                   })

  replay = QuantizeConfig(backend="cache_dit",
                          quant_type="float8_per_row",
                          auto_precision={"plan_path": "/tmp/auto-plan.json"})
  assert replay.get_auto_precision() == {
    "enabled": True,
    "policy": "replay",
    "plan_path": "/tmp/auto-plan.json",
  }
  explicit_replay = QuantizeConfig(backend="cache_dit",
                                   quant_type="float8_per_row",
                                   auto_precision={
                                     "policy": "replay",
                                     "plan_path": "/tmp/auto-plan.json",
                                   })
  assert explicit_replay.get_auto_precision() == replay.get_auto_precision()
  import torch
  from cache_dit.quantization.auto_precision import run_auto_precision

  with pytest.raises(FileNotFoundError):
    run_auto_precision(torch.nn.Linear(4, 4), replay)
  for conflict in ({
      "budget_ratio": 0.2
  }, {
      "high_quant_type": "bf16"
  }, {
      "calibration_fn": calibration
  }, {
      "budget_scope": "total"
  }):
    with pytest.raises(ValueError, match="plan-generation"):
      QuantizeConfig(backend="cache_dit",
                     quant_type="float8_per_row",
                     auto_precision={
                       "plan_path": "/tmp/auto-plan.json",
                       **conflict
                     })
  with pytest.raises(ValueError, match="requires plan_path"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   auto_precision={"policy": "replay"})

  cases = [
    ({
      "auto_precision": "observer"
    }, TypeError, "must be a dict"),
    ({
      "auto_precision": {
        "bogus": 1
      }
    }, ValueError, "Unsupported auto_precision keys"),
    ({
      "auto_precision": {
        "policy": "other"
      }
    }, ValueError, "policy"),
    ({
      "auto_precision": {
        "high_quant_type": "int8_per_row"
      }
    }, ValueError, "high_quant_type"),
    ({
      "auto_precision": {
        "high_quant_type": "nvfp4",
        "policy": "fixed_role"
      }
    }, ValueError, "must differ"),
    ({
      "auto_precision": {
        "budget_ratio": -0.1
      }
    }, ValueError, "budget_ratio"),
    ({
      "auto_precision": {
        "budget_ratio": 1.5
      }
    }, ValueError, "budget_ratio"),
    ({
      "auto_precision": {
        "budget_ratio": True
      }
    }, TypeError, "budget_ratio"),
    ({
      "auto_precision": {
        "max_steps": 1
      }
    }, ValueError, "Unsupported auto_precision keys"),
    ({
      "auto_precision": {
        "calibration_fn": 1
      }
    }, TypeError, "calibration_fn"),
    ({
      "auto_precision": {
        "enabled": True
      }
    }, ValueError, "requires a callable calibration_fn"),
    ({
      "auto_precision": {
        "policy": "fixed_role"
      },
      "observer": {
        "enabled": True
      }
    }, ValueError, "manages its own calibration observer"),
    ({
      "auto_precision": {
        "policy": "fixed_role"
      },
      "precision_plan": {
        "to_q": "float8_per_row"
      }
    }, ValueError, "mutually exclusive"),
  ]
  for kwargs, exc_type, match in cases:
    with pytest.raises(exc_type, match=match):
      QuantizeConfig(backend="cache_dit", quant_type="nvfp4", **kwargs)
  with pytest.raises(ValueError, match="requires backend='cache_dit'"):
    QuantizeConfig(backend="torchao",
                   quant_type="float8_per_row",
                   auto_precision={"policy": "fixed_role"})
  with pytest.raises(ValueError, match="must differ"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   auto_precision={"policy": "fixed_role"})


def test_auto_precision_plan_path_preflight_without_ray(tmp_path, monkeypatch) -> None:
  from cache_dit.caching.cache_interface import _validate_auto_precision_plan_path
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  plan_path = tmp_path / "plan.json"
  plan_path.write_text("{}", encoding="utf-8")
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="float8_per_row",
                          auto_precision={"plan_path": str(plan_path)})
  _validate_auto_precision_plan_path(config)
  missing = QuantizeConfig(backend="cache_dit",
                           quant_type="float8_per_row",
                           auto_precision={"plan_path": str(tmp_path / "missing.json")})
  with pytest.raises(ValueError, match="not readable on the Ray driver"):
    _validate_auto_precision_plan_path(missing)


def test_auto_precision_native_tp_budget_uses_global_weight(monkeypatch) -> None:
  from types import SimpleNamespace
  import torch
  from torch import nn
  from cache_dit.distributed.tensor_parallel.layers import TensorParallelLinear
  from cache_dit.distributed.tensor_parallel.plans import ActivationLayout
  from cache_dit.distributed.tensor_parallel.plans import LinearShardSpec
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.precision_plan import collect_auto_meta

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr("cache_dit.quantization.precision_plan._check_cuda_gate", lambda *_a: None)
  inner = nn.Linear(8, 6, bias=False, dtype=torch.bfloat16)
  spec = LinearShardSpec(mode="colwise", full_in_features=8, full_out_features=12)
  wrapper = TensorParallelLinear(inner, SimpleNamespace(tp_size=2), spec, ActivationLayout())
  model = nn.Module()
  model.proj = wrapper
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  metas = collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  assert metas["proj"].num_params == 96
  assert metas["proj"].weight_shape == (12, 8)

  wrapper.shard_spec = LinearShardSpec(mode="colwise", full_in_features=8, full_out_features=0)
  with pytest.raises(ValueError, match="declares full_in_features=8 and full_out_features=0"):
    collect_auto_meta(model, config, "nvfp4", "float8_per_row")


@pytest.mark.parametrize("high_type", ["bf16", "float8_per_row"])
def test_auto_precision_exact_plan_roundtrip(tmp_path, monkeypatch, high_type) -> None:
  import copy
  import importlib.util
  import json
  import torch
  from torch import nn
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.precision_plan import collect_auto_meta

  spec = importlib.util.find_spec("cache_dit.quantization.auto_precision_plan")
  assert spec is not None, "exact auto-precision plan module is missing"
  from cache_dit.quantization.auto_precision_plan import build_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import load_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import validate_auto_precision_plan

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr("cache_dit.quantization.precision_plan._check_cuda_gate", lambda *_a: None)

  class ExactToy(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.transformer_blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16)])
      self.single_transformer_blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16)])

  model = ExactToy()
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  metas = collect_auto_meta(model, config, "nvfp4", "bf16")
  plan = build_auto_precision_plan(model,
                                   metas,
                                   "nvfp4", {"transformer_blocks.0": high_type},
                                   {"single_transformer_blocks.0": "nvfp4"},
                                   report={"budget_ratio": 0.2})
  path = tmp_path / "plan.json"
  dump_auto_precision_plan(path, plan)
  loaded = load_auto_precision_plan(path)
  assert loaded == plan
  assert set(loaded["high_layers"]) == {"transformer_blocks.0"}
  assert set(loaded["low_layers"]) == {"single_transformer_blocks.0"}
  assert validate_auto_precision_plan(model, config, loaded) == loaded
  assert path.stat().st_mode & 0o777 == 0o644
  with pytest.raises(ValueError, match="topology"):
    validate_auto_precision_plan(model, config, loaded, topology={"world_size": 2})
  with pytest.raises(ValueError, match="was built for"):
    validate_auto_precision_plan(nn.Sequential(), config, loaded)

  changed = copy.deepcopy(loaded)
  source_name = loaded["candidate_layers"][0]
  changed["candidate_layers"] = sorted(set(changed["candidate_layers"]) | {"new.layer"})
  changed["layer_metadata"]["new.layer"] = copy.deepcopy(loaded["layer_metadata"][source_name])
  changed["layer_metadata"]["new.layer"]["candidate_names"] = ["new.layer"]
  with pytest.raises(ValueError, match="candidate set changed"):
    validate_auto_precision_plan(model, config, changed)

  duplicate = tmp_path / "duplicate.json"
  duplicate.write_text('{"format_version": 1, "format_version": 1}', encoding="utf-8")
  with pytest.raises(ValueError, match="Duplicate JSON key"):
    load_auto_precision_plan(duplicate)
  unsafe = copy.deepcopy(plan)
  unsafe["report"]["calibration_fn"] = lambda: None
  with pytest.raises(ValueError, match="JSON-safe"):
    dump_auto_precision_plan(tmp_path / "unsafe.json", unsafe)
  assert json.loads(path.read_text())["match"] == "exact"


def test_auto_precision_exact_plan_fail_closed(tmp_path, monkeypatch) -> None:
  import copy
  import importlib.util
  import json
  import torch
  from torch import nn
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.precision_plan import collect_auto_meta
  from cache_dit.quantization.precision_plan import layer_support_reason

  assert importlib.util.find_spec("cache_dit.quantization.auto_precision_plan") is not None
  from cache_dit.quantization.auto_precision_plan import build_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import load_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import validate_auto_precision_plan

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr("cache_dit.quantization.precision_plan._check_cuda_gate", lambda *_a: None)

  class PlanToy(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.transformer_blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16)])
      self.single_transformer_blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16)])

  model = PlanToy()
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  metas = collect_auto_meta(model, config, "nvfp4", "bf16")
  plan = build_auto_precision_plan(model, metas, "nvfp4",
                                   {"transformer_blocks.0": "float8_per_row"},
                                   {"single_transformer_blocks.0": "nvfp4"})
  with pytest.raises(ValueError, match="empty precision_plan"):
    validate_auto_precision_plan(
      model,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     precision_plan={"any": "float8_per_row"}), plan)
  with pytest.raises(ValueError, match="base type"):
    validate_auto_precision_plan(
      model,
      QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False),
      plan)

  model.transformer_blocks[0].weight.data = torch.randn(8, 4, dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="fingerprint mismatch"):
    validate_auto_precision_plan(model, config, plan)
  model.transformer_blocks[0].weight.data = torch.randn(4, 4, dtype=torch.bfloat16)

  original_support = layer_support_reason

  def reject_high(child, inner, quant_type):
    if quant_type == "float8_per_row":
      return "forced high-precision rejection"
    return original_support(child, inner, quant_type)

  monkeypatch.setattr("cache_dit.quantization.precision_plan.layer_support_reason", reject_high)
  with pytest.raises(ValueError, match="cannot restore"):
    validate_auto_precision_plan(model, config, plan)
  monkeypatch.setattr("cache_dit.quantization.precision_plan.layer_support_reason",
                      original_support)

  for field, value in (("format_version", 2), ("format_version", True), ("match", "fuzzy"),
                       ("unknown", True)):
    changed = copy.deepcopy(plan)
    changed[field] = value
    with pytest.raises(ValueError):
      dump_auto_precision_plan(tmp_path / f"bad-{field}.json", changed)
  changed = copy.deepcopy(plan)
  changed["topology"]["world_size"] = True
  with pytest.raises(ValueError, match="world_size"):
    dump_auto_precision_plan(tmp_path / "bad-world.json", changed)
  changed = copy.deepcopy(plan)
  changed["report"] = []
  with pytest.raises(ValueError, match="report must be a JSON object"):
    dump_auto_precision_plan(tmp_path / "bad-report.json", changed)
  changed = copy.deepcopy(plan)
  changed["report"]["score"] = float("nan")
  with pytest.raises(ValueError, match="JSON-safe"):
    dump_auto_precision_plan(tmp_path / "bad-finite.json", changed)
  changed = copy.deepcopy(plan)
  changed["topology"]["extra"] = 1
  with pytest.raises(ValueError, match="exactly world_size"):
    dump_auto_precision_plan(tmp_path / "bad-topology.json", changed)
  with pytest.raises(ValueError, match="JSON object"):
    validate_auto_precision_plan(model, config, None)
  with pytest.raises(ValueError, match="JSON object"):
    dump_auto_precision_plan(tmp_path / "none.json", None)

  bom_path = tmp_path / "bom.json"
  bom_path.write_bytes(b"\xef\xbb\xbf" + json.dumps(plan).encode())
  assert load_auto_precision_plan(bom_path) == plan


@pytest.mark.parametrize("high_type", ["bf16", "float8_per_row"])
def test_auto_precision_replay_executes_exact_plan(tmp_path, monkeypatch, high_type) -> None:
  import importlib.util
  import torch
  from torch import nn
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.precision_plan import collect_auto_meta

  assert importlib.util.find_spec("cache_dit.quantization.auto_precision_plan") is not None
  assert importlib.util.find_spec("cache_dit.quantization.auto_precision_replay") is not None
  from cache_dit.quantization.auto_precision_plan import build_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan
  from cache_dit.quantization.auto_precision_replay import replay_auto_precision

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr("cache_dit.quantization.precision_plan._check_cuda_gate", lambda *_a: None)

  class ReplayToy(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.transformer_blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16)])
      self.single_transformer_blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16)])

    def forward(self, x):
      return self.transformer_blocks[0](x) + self.single_transformer_blocks[0](x)

  class FakeQuant(nn.Module):

    def __init__(self, linear) -> None:
      super().__init__()
      self.linear = linear

    def forward(self, x):
      return self.linear(x)

  model = ReplayToy()
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  metas = collect_auto_meta(model, config, "nvfp4", "bf16")
  plan = build_auto_precision_plan(model, metas, "nvfp4", {"transformer_blocks.0": high_type},
                                   {"single_transformer_blocks.0": "nvfp4"})
  path = tmp_path / "replay.json"
  dump_auto_precision_plan(path, plan)
  replay_config = QuantizeConfig(backend="cache_dit",
                                 quant_type="nvfp4",
                                 regional_quantize=False,
                                 auto_precision={"plan_path": str(path)})
  calls = []

  def fake_run_group(module, _config, quant_type, names):
    calls.append((quant_type, list(names)))
    for name in names:
      parent_name, _, child_name = name.rpartition(".")
      parent = module.get_submodule(parent_name) if parent_name else module
      child = getattr(parent, child_name)
      if child_name.isdigit():
        parent[int(child_name)] = FakeQuant(child)
      else:
        setattr(parent, child_name, FakeQuant(child))
    return list(names), {}

  monkeypatch.setattr("cache_dit.quantization.auto_precision_replay.run_group", fake_run_group)
  inputs = torch.randn(2, 4, dtype=torch.bfloat16)
  expected = model(inputs)
  result = replay_auto_precision(model, replay_config)
  assert torch.equal(result(inputs), expected)
  assert calls == [(quant_type, [name]) for quant_type, name in (
    [("nvfp4", "single_transformer_blocks.0")] +
    ([("float8_per_row", "transformer_blocks.0")] if high_type == "float8_per_row" else []))]
  assert result._auto_precision_result["precision_plan"] == {}
  assert result._auto_precision_result["high_layers"] == {"transformer_blocks.0": high_type}
  assert result._auto_precision_plan["match"] == "exact"
  assert getattr(result, "_fp8_quantized_layers",
                 ()) == (("transformer_blocks.0", ) if high_type == "float8_per_row" else ())
  assert result._fp4_quantized_layers == ("single_transformer_blocks.0", )


def test_auto_precision_replay_fp4_kwargs_requires_nvfp4(tmp_path, monkeypatch) -> None:
  import torch
  from torch import nn
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.precision_plan import collect_auto_meta
  from cache_dit.quantization.auto_precision_plan import build_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import validate_auto_precision_plan
  from cache_dit.quantization.auto_precision_replay import replay_auto_precision

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr("cache_dit.quantization.precision_plan._check_cuda_gate", lambda *_a: None)

  class ReplayToy(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.transformer_blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16)])
      self.single_transformer_blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16)])

  model = ReplayToy()
  config = QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)
  metas = collect_auto_meta(model, config, "float8_per_row", "bf16")
  for high_type in ("nvfp4", "bf16"):
    plan = build_auto_precision_plan(model,
                                     metas,
                                     "float8_per_row", {"transformer_blocks.0": high_type},
                                     {"single_transformer_blocks.0": "float8_per_row"},
                                     fp4_kwargs=({
                                       "weight_scale_search": "4o6"
                                     } if high_type == "nvfp4" else None))
    path = tmp_path / f"{high_type}.json"
    dump_auto_precision_plan(path, plan)
    replay_config = QuantizeConfig(backend="cache_dit",
                                   quant_type="float8_per_row",
                                   regional_quantize=False,
                                   auto_precision={"plan_path": str(path)},
                                   fp4_kwargs={"weight_scale_search": "4o6"})
    assert replay_config.get_fp4_kwargs() == {"weight_scale_search": "4o6"}
    if high_type == "nvfp4":
      assert validate_auto_precision_plan(model, replay_config, plan) == plan
    else:
      with pytest.raises(ValueError, match="requires at least one NVFP4"):
        replay_auto_precision(model, replay_config)

  rtn_plan = build_auto_precision_plan(model, metas, "float8_per_row",
                                       {"transformer_blocks.0": "nvfp4"},
                                       {"single_transformer_blocks.0": "float8_per_row"})
  with pytest.raises(ValueError, match="FP4 recipe mismatch"):
    validate_auto_precision_plan(model, replay_config, rtn_plan)


def test_needs_unified_router_family_selection(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.precision_plan import needs_unified_router

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  same_nv = QuantizeConfig(backend="cache_dit",
                           quant_type="nvfp4",
                           precision_plan={"to_q": "NVFP4_WEIGHT_ONLY"})
  assert same_nv.precision_plan == {"to_q": "nvfp4_weight_only"}
  same_fp8 = QuantizeConfig(backend="cache_dit",
                            quant_type="float8_per_row",
                            precision_plan={"to_q": "float8_per_block"})
  mixed = QuantizeConfig(backend="cache_dit",
                         quant_type="nvfp4",
                         precision_plan={"to_q": "float8_per_row"})
  auto = QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        auto_precision={"policy": "fixed_role"})
  torchao = QuantizeConfig(backend="torchao",
                           quant_type="float8_per_row",
                           precision_plan={"to_q": "float8_weight_only"})
  assert needs_unified_router(same_nv) is False
  assert needs_unified_router(same_fp8) is False
  assert needs_unified_router(mixed) is True
  assert needs_unified_router(auto) is True
  assert needs_unified_router(torchao) is False


def test_auto_precision_role_grouping_and_selection() -> None:
  import torch
  from torch import nn

  from cache_dit.quantization.auto_precision import RoleGroup
  from cache_dit.quantization.auto_precision import build_role_groups
  from cache_dit.quantization.auto_precision import select_groups
  from cache_dit.quantization.precision_plan import LayerMeta

  def _records(module: nn.Module) -> dict[str, LayerMeta]:
    records = {}
    for name, submodule in module.named_modules():
      if isinstance(submodule, nn.Linear):
        parent, _, leaf = name.rpartition(".")
        records[name] = LayerMeta(full_name=name,
                                  candidate_names=(name, ),
                                  num_params=submodule.weight.numel(),
                                  leaf_name=leaf,
                                  parent_path=parent)
    return records

  class FeedForward(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.net = nn.ModuleList([
        nn.GELU(approximate="tanh"),
        nn.Identity(),
        nn.Linear(128, 128, bias=False),
      ])
      self.net[0].proj = nn.Linear(128, 128, bias=False)

  class _Block(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.ff = FeedForward()
      self.attn = nn.Module()
      for name in ("to_q", "to_k", "to_v", "to_out"):
        setattr(self.attn, name, nn.Linear(128, 128, bias=False))

  model = nn.Module()
  model.blocks = nn.ModuleList([_Block(), _Block()])
  records = _records(model)
  groups = build_role_groups(model, records, set(records))
  mlp_groups = [group for group in groups if group.role == "mlp"]
  qkv_groups = [group for group in groups if group.role == "qkv"]
  assert len(mlp_groups) == 2
  assert len(qkv_groups) == 2
  assert set(mlp_groups[0].layer_names) == {
    "blocks.0.ff.net.0.proj",
    "blocks.0.ff.net.2",
  }
  assert set(qkv_groups[0].layer_names) == {
    "blocks.0.attn.to_q",
    "blocks.0.attn.to_k",
    "blocks.0.attn.to_v",
  }

  # First-fit skip: "a" exceeds the budget and is skipped, "b" and "c" then fit.
  synthetic = [
    RoleGroup("a", "qkv", ("x", ), 60),
    RoleGroup("b", "mlp", ("y", ), 30),
    RoleGroup("c", "other", ("z", ), 25),
  ]
  selected, budget, used = select_groups(synthetic, 0.5, {"a": 0.9, "b": 0.8, "c": 0.1}, "observer")
  assert [group.name for group in selected] == ["b", "c"]
  assert budget == 57
  assert used == 55

  eligible = synthetic[1:]
  selected, budget, used = select_groups(synthetic,
                                         0.5, {
                                           "a": 0.9,
                                           "b": 0.8,
                                           "c": 0.1
                                         },
                                         "observer",
                                         eligible_groups=eligible,
                                         budget_scope="eligible")
  assert [group.name for group in selected] == ["c"]
  assert budget == 27
  assert used == 25
  selected, budget, used = select_groups(synthetic,
                                         0.5, {
                                           "a": 0.9,
                                           "b": 0.8,
                                           "c": 0.1
                                         },
                                         "observer",
                                         eligible_groups=eligible,
                                         budget_scope="total")
  assert [group.name for group in selected] == ["b", "c"]
  assert budget == 57
  assert used == 55
  with pytest.raises(ValueError, match="budget_scope"):
    select_groups(synthetic, 0.5, budget_scope="unknown")

  # fixed_role favors later blocks; a 50% budget selects exactly all block-1 groups.
  selected, _, used = select_groups(groups, 0.5, None, "fixed_role")
  total_params = sum(group.num_params for group in groups)
  assert used <= total_params * 0.5 + 1e-9
  assert selected
  assert all(all(name.startswith("blocks.1.") for name in group.layer_names) for group in selected)

  class FluxBlock(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.attn = nn.Module()
      for name in ("to_q", "to_k", "to_v"):
        setattr(self.attn, name, nn.Linear(64, 64, bias=False))
      self.proj_mlp = nn.Linear(64, 128, bias=False)
      self.act_mlp = nn.GELU(approximate="tanh")
      self.proj_out = nn.Linear(192, 64, bias=False)

  flux = FluxBlock()
  flux_records = _records(flux)
  flux_groups = build_role_groups(flux, flux_records, set(flux_records))
  flux_mlp = [group for group in flux_groups if group.role == "mlp"]
  assert len(flux_mlp) == 1
  assert set(flux_mlp[0].layer_names) == {"proj_mlp", "proj_out"}

  class Flux2FeedForward(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.linear_in = nn.Linear(64, 128, bias=False)
      self.linear_out = nn.Linear(64, 64, bias=False)

  class Flux2ParallelSelfAttention(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.to_qkv_mlp_proj = nn.Linear(64, 192, bias=False)
      self.to_out = nn.Linear(128, 64, bias=False)

  flux2 = nn.Module()
  flux2.ff = Flux2FeedForward()
  flux2.attn = Flux2ParallelSelfAttention()
  flux2_records = _records(flux2)
  flux2_groups = build_role_groups(flux2, flux2_records, set(flux2_records))
  assert {frozenset(group.layer_names)
          for group in flux2_groups} == {
            frozenset({"ff.linear_in", "ff.linear_out"}),
            frozenset({"attn.to_qkv_mlp_proj", "attn.to_out"}),
          }
  del torch


def test_auto_precision_internal_nvfp4_provenance_is_not_public_input() -> None:
  from cache_dit.caching.load_configs import load_quantize_config

  common = {
    "backend": "cache_dit",
    "quant_type": "float8_per_row",
    "fp4_kwargs": {
      "weight_scale_search": "4o6"
    },
    "_auto_precision_has_nvfp4": True,
  }
  with pytest.raises(ValueError, match="fp4_kwargs is only valid"):
    QuantizeConfig.from_kwargs(**common)
  with pytest.raises(ValueError, match=r"Unknown quantize_config key.*_auto_precision_has_nvfp4"):
    load_quantize_config({"quantize_config": common})
  plain = QuantizeConfig.from_kwargs(backend="cache_dit",
                                     quant_type="float8_per_row",
                                     _auto_precision_has_nvfp4=True)
  assert plain._auto_precision_has_nvfp4 is False
  with pytest.raises(TypeError, match="must be a bool"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   _auto_precision_has_nvfp4="false")


def test_auto_precision_meta_support_reasons(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch
  from torch import nn

  from cache_dit.quantization import precision_plan

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(
    precision_plan, "layer_support_reason", lambda _child, inner, _quant_type:
    (None if getattr(inner, "weight", None) is not None and inner.weight.dtype == torch.bfloat16
     else "weight dtype float32 != bfloat16"))
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          auto_precision={"policy": "fixed_role"})
  model = nn.Module()
  model.good = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
  model.bad = nn.Linear(8, 8, bias=False)
  metas = precision_plan.collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  assert metas["good"].low_reason is None and metas["good"].high_reason is None
  assert metas["bad"].low_reason == "weight dtype float32 != bfloat16"
  assert metas["bad"].high_reason == "weight dtype float32 != bfloat16"


def test_auto_precision_score_aggregation_modes_and_missing_steps() -> None:
  import math

  from cache_dit.quantization.auto_precision import RoleGroup
  from cache_dit.quantization.auto_precision import aggregate_group_scores
  from cache_dit.quantization.auto_precision import group_benefits

  groups = [RoleGroup("x", "other", ("x", ), 10), RoleGroup("y", "other", ("y", ), 10)]
  steps = [
    {
      "x": {
        "sse": 1.0,
        "sref": 100.0
      },
      "y": {
        "sse": 9.0,
        "sref": 100.0
      },
    },
    {
      "x": {
        "sse": 100.0,
        "sref": 100.0
      },
      "y": {
        "sse": 0.0,
        "sref": 100.0
      },
    },
    {
      "x": {
        "sse": 25.0,
        "sref": 100.0
      },
    },
  ]
  weighted = aggregate_group_scores(groups, steps, "weighted")
  assert weighted["x"] == pytest.approx(math.sqrt(126.0 / 300.0))
  assert weighted["y"] == pytest.approx(math.sqrt(9.0 / 200.0))
  from cache_dit.quantization.auto_precision import group_scores
  cumulative = {
    "x": {
      "sse": 126.0,
      "sref": 300.0
    },
    "y": {
      "sse": 9.0,
      "sref": 200.0
    },
  }
  assert aggregate_group_scores(groups, [cumulative],
                                "weighted") == group_scores(groups, cumulative)
  mean = aggregate_group_scores(groups, steps, "mean")
  assert mean["x"] == pytest.approx((0.1 + 1.0 + 0.5) / 3.0)
  assert mean["y"] == pytest.approx(0.15)
  median = aggregate_group_scores(groups, steps, "median")
  assert median["x"] == pytest.approx(0.5)
  assert median["y"] == pytest.approx(0.15)
  maximum = aggregate_group_scores(groups, steps, "max")
  assert maximum == {"x": 1.0, "y": 0.3}
  assert group_benefits(groups, steps) == pytest.approx(mean)
  with pytest.raises(ValueError, match="score_aggregation"):
    aggregate_group_scores(groups, steps, "unknown")


def test_auto_precision_density_allocator_compares_best_single_and_ties() -> None:
  from cache_dit.quantization.auto_precision import RoleGroup
  from cache_dit.quantization.auto_precision import select_groups

  groups = [
    RoleGroup("a", "other", ("a", ), 60),
    RoleGroup("b", "other", ("b", ), 30),
    RoleGroup("c", "other", ("c", ), 25),
    RoleGroup("d", "other", ("d", ), 5),
  ]
  benefits = {"a": 100.0, "b": 60.0, "c": 20.0, "d": 5.0}
  selected, budget, used = select_groups(groups,
                                         0.5,
                                         allocator="density",
                                         benefit_by_group=benefits)
  assert [group.name for group in selected] == ["a"]
  assert budget == 60 and used == 60
  tied = [RoleGroup("a", "other", ("a", ), 30), RoleGroup("b", "other", ("b", ), 30)]
  selected, _, used = select_groups(tied,
                                    0.5,
                                    allocator="density",
                                    benefit_by_group={
                                      "a": 50.0,
                                      "b": 50.0
                                    })
  assert [group.name for group in selected] == ["a"] and used == 30
  with pytest.raises(ValueError, match="benefit_by_group"):
    select_groups(groups, 0.5, allocator="density")


def test_auto_precision_aggregation_and_allocator_config_validation() -> None:
  calibration = lambda module: module()
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          auto_precision={
                            "calibration_fn": calibration,
                            "score_aggregation": "mean",
                            "allocator": "density",
                          })
  resolved = config.get_auto_precision()
  assert resolved["score_aggregation"] == "mean" and resolved["allocator"] == "density"
  defaults = QuantizeConfig(backend="cache_dit",
                            quant_type="nvfp4",
                            auto_precision={
                              "calibration_fn": calibration
                            }).get_auto_precision()
  assert "score_aggregation" not in defaults and "allocator" not in defaults
  with pytest.raises(ValueError, match="requires policy='observer'"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   auto_precision={
                     "policy": "fixed_role",
                     "allocator": "density",
                   })
  with pytest.raises(ValueError, match="score_aggregation"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   auto_precision={
                     "calibration_fn": calibration,
                     "score_aggregation": "unknown",
                   })
  with pytest.raises(ValueError, match="plan-generation"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   auto_precision={
                     "plan_path": "plan.json",
                     "allocator": "density",
                   })
  from cache_dit.config_specs import _auto_precision
  parsed = _auto_precision("policy=fixed_role+allocator=density")
  assert parsed["allocator"] == "density"
  with pytest.raises(ValueError, match="requires policy='observer'"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4", auto_precision=parsed)


def test_auto_precision_gradient_config_contract(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  calibration = lambda module=None, phase=None: None
  resolved = QuantizeConfig(backend="cache_dit",
                            quant_type="nvfp4",
                            auto_precision={
                              "policy": "gradient",
                              "calibration_fn": calibration,
                            }).get_auto_precision()
  assert resolved == {
    "enabled": True,
    "high_quant_type": "float8_per_row",
    "budget_ratio": 0.2,
    "policy": "gradient",
    "calibration_fn": calibration,
    "gradient_steps": 1,
    "gradient_consistency": "warn",
    "gradient_max_host_bytes": None,
    "gradient_max_device_bytes": None,
  }
  tuned = QuantizeConfig(backend="cache_dit",
                         quant_type="nvfp4",
                         auto_precision={
                           "policy": "gradient",
                           "calibration_fn": calibration,
                           "gradient_steps": 3,
                           "gradient_consistency": "ERROR",
                           "gradient_max_host_bytes": 4096,
                           "gradient_max_device_bytes": 8192,
                           "allocator": "density",
                         }).get_auto_precision()
  assert tuned["gradient_steps"] == 3
  assert tuned["gradient_consistency"] == "error"
  assert tuned["gradient_max_host_bytes"] == 4096
  assert tuned["gradient_max_device_bytes"] == 8192
  assert tuned["allocator"] == "density"

  with pytest.raises(ValueError, match="requires a callable calibration_fn"):
    QuantizeConfig(backend="cache_dit", quant_type="nvfp4", auto_precision={"policy": "gradient"})
  with pytest.raises(ValueError, match="score_aggregation"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   auto_precision={
                     "policy": "gradient",
                     "calibration_fn": calibration,
                     "score_aggregation": "mean",
                   })
  for bad_key, value, exc_type, match in (
    ("gradient_steps", 0, ValueError, "gradient_steps"),
    ("gradient_steps", -2, ValueError, "gradient_steps"),
    ("gradient_steps", True, ValueError, "gradient_steps"),
    ("gradient_steps", 1.5, ValueError, "gradient_steps"),
    ("gradient_consistency", "ignore", ValueError, "gradient_consistency"),
    ("gradient_consistency", 1, TypeError, "gradient_consistency"),
    ("gradient_max_host_bytes", 0, ValueError, "gradient_max_host_bytes"),
    ("gradient_max_host_bytes", -1, ValueError, "gradient_max_host_bytes"),
    ("gradient_max_host_bytes", True, TypeError, "gradient_max_host_bytes"),
    ("gradient_max_device_bytes", 0, ValueError, "gradient_max_device_bytes"),
    ("gradient_max_device_bytes", 1.5, TypeError, "gradient_max_device_bytes"),
  ):
    with pytest.raises(exc_type, match=match):
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     auto_precision={
                       "policy": "gradient",
                       "calibration_fn": calibration,
                       bad_key: value,
                     })
  for policy in ("observer", "fixed_role"):
    with pytest.raises(ValueError, match="require policy='gradient'"):
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     auto_precision={
                       "policy": policy,
                       "calibration_fn": calibration,
                       "gradient_steps": 2,
                     })
  with pytest.raises(ValueError, match="plan-generation"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   auto_precision={
                     "plan_path": "plan.json",
                     "gradient_steps": 2,
                   })
  for conflict in ({
      "gradient_consistency": "error"
  }, {
      "gradient_max_host_bytes": 1024
  }, {
      "gradient_max_device_bytes": 1024
  }, {
      "gradient_steps": 2
  }):
    with pytest.raises(ValueError, match="plan-generation"):
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     auto_precision={
                       "plan_path": "plan.json",
                       **conflict
                     })
  observer = QuantizeConfig(backend="cache_dit",
                            quant_type="nvfp4",
                            auto_precision={
                              "calibration_fn": calibration
                            }).get_auto_precision()
  assert observer == {
    "enabled": True,
    "high_quant_type": "float8_per_row",
    "budget_ratio": 0.2,
    "policy": "observer",
    "calibration_fn": calibration,
  }
  fixed = QuantizeConfig(backend="cache_dit",
                         quant_type="nvfp4",
                         auto_precision={
                           "policy": "fixed_role",
                           "high_quant_type": "bf16",
                         }).get_auto_precision()
  assert fixed == {
    "enabled": True,
    "high_quant_type": "bf16",
    "budget_ratio": 0.2,
    "policy": "fixed_role",
    "calibration_fn": None,
  }
  replay = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          auto_precision={
                            "plan_path": "plan.json"
                          }).get_auto_precision()
  assert replay == {"enabled": True, "policy": "replay", "plan_path": "plan.json"}
  from cache_dit.config_specs import _auto_precision

  for value, match in (
    ("policy=gradient", "policy='gradient'"),
    ("gradient_steps=2", "Python-only"),
    ("gradient_consistency=error", "Python-only"),
    ("gradient_max_host_bytes=1024", "Python-only"),
    ("gradient_max_device_bytes=1024", "Python-only"),
    ({
      "policy": "gradient"
    }, "policy='gradient'"),
    ({
      "gradient_steps": 2
    }, "Python-only"),
  ):
    with pytest.raises(ValueError, match=match):
      _auto_precision(value)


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


def test_platform_support_mock_skips_backend_override_when_cuda_is_available(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import torch

  class _Recorder:

    def __init__(self) -> None:
      self.calls: list[tuple[object, str]] = []

    def setattr(self, target, name, value=None) -> None:
      self.calls.append((target, name))

  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  available = _Recorder()
  _mock_platform_support(available)
  assert available.calls == []

  monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
  unavailable = _Recorder()
  _mock_platform_support(unavailable)
  assert [name for _, name in unavailable.calls] == ["is_supported"]
