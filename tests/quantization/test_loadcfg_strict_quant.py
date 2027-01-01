"""Strict quantize_config loading tests for ``cache-dit`` YAML/dict configs.

Covers the ``load_quantize_config`` contract: unknown keys fail closed, string ``precision_plan``
and ``auto_precision`` values reuse the CLI/YAML casters, ``null`` values keep their defaults, and
``load_configs`` keeps its fixed five-key return shape for cache-only and mixed YAML files.
"""

from __future__ import annotations

import pytest
import torch
import yaml

import cache_dit
from cache_dit import BlockAdapter, ForwardPattern
from cache_dit.caching.load_configs import load_quantize_config
from cache_dit.quantization import QuantizeConfig

_PUBLIC_FIELDS = frozenset(field for field in QuantizeConfig.__dataclass_fields__
                           if not field.startswith("_"))
_ALL_PUBLIC_FIELDS = frozenset({
  "auto_precision",
  "backend",
  "calibrate_fn",
  "components_to_quantize",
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
_LOAD_CONFIGS_KEYS = frozenset({
  "attention_backend",
  "cache_config",
  "calibrator_config",
  "parallelism_config",
  "quantize_config",
})


@pytest.fixture(autouse=True)
def _native_backend_supported(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


def _write_yaml(tmp_path, name: str, payload: dict) -> str:
  path = tmp_path / name
  path.write_text(yaml.safe_dump(payload), encoding="utf-8")
  return str(path)


@pytest.mark.parametrize("extra,needle", [
  ({
    "quant_typo_unknown_key": 123
  }, "quant_typo_unknown_key"),
  ({
    "precision_plans": {
      "attn.to_q": "float8_per_row"
    }
  }, "precision_plans"),
  ({
    "exclude_layer": ["embed"]
  }, "exclude_layer"),
  ({
    "quant_typee": "float8_per_row"
  }, "quant_typee"),
  ({
    "alpha_unknown": 1,
    "beta_unknown": 2
  }, "beta_unknown"),
  ({
    "_auto_precision_has_nvfp4": True
  }, "_auto_precision_has_nvfp4"),
  ({
    "_svdq_inference_load": True
  }, "_svdq_inference_load"),
  ({
    "unknown_typo": None
  }, "unknown_typo"),
  ({
    1: "value"
  }, "[1]"),
])
def test_unknown_quantize_config_keys_raise_value_error(extra: dict, needle: str) -> None:
  qc = {"quant_type": "float8_per_row", **extra}
  with pytest.raises(ValueError) as exc_info:
    load_quantize_config({"quantize_config": qc})
  message = str(exc_info.value)
  assert "Unknown quantize_config key(s)" in message
  assert needle in message
  assert "Valid keys:" in message
  for field in ("quant_type", "backend", "precision_plan", "auto_precision"):
    assert field in message


def test_unknown_keys_reported_before_string_casting() -> None:
  with pytest.raises(ValueError) as exc_info:
    load_quantize_config(
      {"quantize_config": {
        "precision_plan": "not-a-valid-pair",
        "unky_unknown_key": 1,
      }})
  message = str(exc_info.value)
  assert "Unknown quantize_config key(s)" in message
  assert "unky_unknown_key" in message
  assert "pattern:quant_type" not in message


def test_every_public_dataclass_field_is_accepted_by_key_validation() -> None:
  assert _PUBLIC_FIELDS == _ALL_PUBLIC_FIELDS
  for field in sorted(_PUBLIC_FIELDS):
    qc = {"quant_type": "float8_per_row", field: None}
    config = load_quantize_config({"quantize_config": qc})
    assert isinstance(config, QuantizeConfig)


def test_common_fields_construct_via_loader(tmp_path) -> None:
  serialize_dir = str(tmp_path / "serialize-out")
  yielded = set()

  native = {
    "backend": "cache_dit",
    "quant_type": "float8_per_row",
    "exclude_layers": ["embedder", "embed"],
    "regional_quantize": False,
    "repeated_blocks": ["transformer_blocks"],
    "filter_fn": lambda module, name: True,
    "per_tensor_fallback": False,
    "precision_plan": {
      "attn.to_q": "float8_per_block"
    },
    "fp8_fused_mlp": False,
    "fp4_fused_mlp": False,
    "mxfp4_block_size": 32,
    "mxfp4_quantize_device": "cpu",
    "verbose": True,
    "observer": {
      "enabled": False
    },
  }
  yielded.update(native)
  native_cfg = load_quantize_config({"quantize_config": native})
  assert native_cfg.precision_plan == {"attn.to_q": "float8_per_block"}
  assert native_cfg.exclude_layers == ["embedder", "embed"]
  assert native_cfg.verbose is True
  assert native_cfg.observer is not None

  auto = {
    "backend": "cache_dit",
    "quant_type": "nvfp4",
    "exclude_layers": ["embedder"],
    "regional_quantize": True,
    "repeated_blocks": ["single_transformer_blocks"],
    "filter_fn": lambda module, name: True,
    "per_tensor_fallback": False,
    "auto_precision": "policy=fixed_role+high_quant_type=float8_per_row+budget_ratio=0.2",
    "fp8_fused_mlp": False,
    "fp4_fused_mlp": False,
    "mxfp4_block_size": 32,
    "mxfp4_quantize_device": "cpu",
    "verbose": True,
    "fp4_kwargs": {
      "weight_scale_search": "4o6"
    },
  }
  yielded.update(auto)
  auto_cfg = load_quantize_config({"quantize_config": auto})
  assert auto_cfg.auto_precision["policy"] == "fixed_role"
  assert auto_cfg.fp4_kwargs == {"weight_scale_search": "4o6"}

  torchao = {
    "backend": "torchao",
    "quant_type": "float8_per_row",
    "exclude_layers": ["embedder"],
    "regional_quantize": False,
    "repeated_blocks": ["transformer_blocks"],
    "filter_fn": lambda module, name: True,
    "per_tensor_fallback": True,
    "precision_plan": {
      "attn.to_q": "float8_per_row"
    },
    "calibrate_fn": lambda module: None,
    "serialize_to": serialize_dir,
    "verbose": False,
  }
  yielded.update(torchao)
  torchao_cfg = load_quantize_config({"quantize_config": torchao})
  assert callable(torchao_cfg.calibrate_fn)
  assert torchao_cfg.serialize_to == serialize_dir
  assert torchao_cfg.precision_plan == {"attn.to_q": "float8_per_row"}

  svdq = {
    "backend": "cache_dit",
    "quant_type": "svdq_int4_r128_dq",
    "svdq_kwargs": {
      "smooth_strategy": "identity"
    },
  }
  yielded.update(svdq)
  svdq_cfg = load_quantize_config({"quantize_config": svdq})
  assert svdq_cfg.is_svdq()
  assert svdq_cfg.svdq_kwargs["smooth_strategy"] == "identity"

  components = {
    "backend": "torchao",
    "components_to_quantize": {
      "transformer": {
        "quant_type": "float8_per_row"
      },
      "text_encoder": {
        "quant_type": "float8_weight_only"
      },
    },
  }
  yielded.update(components)
  components_cfg = load_quantize_config({"quantize_config": components})
  assert components_cfg.components_to_quantize == components["components_to_quantize"]

  assert yielded == _ALL_PUBLIC_FIELDS


def test_null_optional_values_fall_back_to_defaults() -> None:
  config = load_quantize_config({
    "quantize_config": {
      "quant_type": "float8_per_row",
      "exclude_layers": None,
      "verbose": None,
      "precision_plan": None,
      "auto_precision": None,
      "observer": None,
      "backend": None,
    }
  })
  default = QuantizeConfig(quant_type="float8_per_row")
  assert config.exclude_layers == default.exclude_layers == [
    "embedder", "embed", "modulation", "mod"
  ]
  assert config.verbose is False
  assert config.precision_plan is None
  assert config.auto_precision is None
  assert config.observer is None
  assert config.backend == default.backend


def test_quantize_config_none_and_missing_return_none() -> None:
  assert load_quantize_config({"cache_config": {"max_warmup_steps": 8}}) is None
  assert load_quantize_config({"quantize_config": None}) is None
  assert load_quantize_config({"quantize_config": None, "cache_config": {}}) is None


@pytest.mark.parametrize("value,type_name", [
  (["float8_per_row"], "list"),
  ("float8_per_row", "str"),
  (123, "int"),
  (True, "bool"),
])
def test_non_mapping_quantize_config_raises_clear_value_error(value, type_name: str) -> None:
  with pytest.raises(ValueError) as exc_info:
    load_quantize_config({"quantize_config": value})
  message = str(exc_info.value)
  assert "quantize_config must be a mapping" in message
  assert type_name in message


def test_precision_plan_string_matches_mapping(tmp_path) -> None:
  from cache_dit.config_specs import _precision_plan

  plan = {"attn.to_q": "float8_per_block", "attn.to_v": "float8_per_row"}
  mapping_cfg = load_quantize_config({
    "quantize_config": {
      "quant_type": "float8_per_row",
      "backend": "cache_dit",
      "precision_plan": plan
    }
  })
  string_cfg = load_quantize_config({
    "quantize_config": {
      "quant_type": "float8_per_row",
      "backend": "cache_dit",
      "precision_plan": "attn.to_q:float8_per_block+attn.to_v:float8_per_row"
    }
  })
  assert mapping_cfg.precision_plan == plan
  assert string_cfg.precision_plan == plan
  assert string_cfg.precision_plan == _precision_plan(
    "attn.to_q:float8_per_block+attn.to_v:float8_per_row")

  compound = "attn.to_k:float8_per_block+attn.to_out:float8_weight_only"
  compound_cfg = load_quantize_config({"quantize_config": {"precision_plan": compound}})
  assert compound_cfg.precision_plan == _precision_plan(compound)
  assert compound_cfg.precision_plan == {
    "attn.to_k": "float8_per_block",
    "attn.to_out": "float8_weight_only",
  }

  yaml_path = _write_yaml(
    tmp_path, "plan.yaml", {
      "quantize_config": {
        "quant_type": "float8_per_row",
        "backend": "cache_dit",
        "precision_plan": "attn.to_q:float8_per_block+attn.to_v:float8_per_row",
      }
    })
  assert load_quantize_config(yaml_path).precision_plan == plan


def test_precision_plan_mapping_is_not_rewritten_by_caster(monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.config_specs as config_specs

  calls = []
  original = config_specs._precision_plan

  def _spy(value):
    calls.append(value)
    return original(value)

  monkeypatch.setattr(config_specs, "_precision_plan", _spy)
  mapping = {"attn.to_q": "float8_per_block"}
  mapping_cfg = load_quantize_config({"quantize_config": {"precision_plan": mapping}})
  assert mapping_cfg.precision_plan == mapping
  assert calls == []

  string_cfg = load_quantize_config(
    {"quantize_config": {
      "precision_plan": "attn.to_q:float8_per_block"
    }})
  assert string_cfg.precision_plan == mapping
  assert calls == ["attn.to_q:float8_per_block"]


@pytest.mark.parametrize("value,needle", [
  ("attn.to_q:bf16", "precision_plan"),
  ("no_colon", "expected 'pattern:quant_type'"),
  ("", "non-empty"),
  ("a:float8_per_row,b:float8_per_row", "precision_plan"),
])
def test_invalid_precision_plan_strings_raise_value_error(value: str, needle: str) -> None:
  with pytest.raises(ValueError) as exc_info:
    load_quantize_config({"quantize_config": {"precision_plan": value}})
  assert needle in str(exc_info.value)


def test_auto_precision_string_matches_mapping() -> None:
  from cache_dit.config_specs import _auto_precision

  mapping = {
    "policy": "fixed_role",
    "high_quant_type": "float8_per_row",
    "budget_ratio": 0.2,
  }
  mapping_cfg = load_quantize_config({
    "quantize_config": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": mapping,
    }
  })
  text = "policy=fixed_role+high_quant_type=float8_per_row+budget_ratio=0.2"
  string_cfg = load_quantize_config(
    {"quantize_config": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": text,
    }})
  assert string_cfg.auto_precision == mapping_cfg.auto_precision
  assert string_cfg.auto_precision == {
    "enabled": True,
    "high_quant_type": "float8_per_row",
    "budget_ratio": 0.2,
    "policy": "fixed_role",
    "calibration_fn": None,
  }
  assert _auto_precision(text)["policy"] == "fixed_role"

  replay_cfg = load_quantize_config({
    "quantize_config": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": "policy=replay+plan_path=./plan.json",
    }
  })
  assert replay_cfg.auto_precision["policy"] == "replay"
  assert replay_cfg.auto_precision["plan_path"] == "./plan.json"


def test_auto_precision_mapping_is_not_rewritten_by_caster(monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.config_specs as config_specs

  calls = []
  original = config_specs._auto_precision

  def _spy(value):
    calls.append(value)
    return original(value)

  monkeypatch.setattr(config_specs, "_auto_precision", _spy)
  mapping = {"policy": "fixed_role", "high_quant_type": "float8_per_row", "budget_ratio": 0.2}
  mapping_cfg = load_quantize_config(
    {"quantize_config": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": mapping
    }})
  assert mapping_cfg.auto_precision["policy"] == "fixed_role"
  assert calls == []

  text = "policy=fixed_role+high_quant_type=float8_per_row+budget_ratio=0.2"
  string_cfg = load_quantize_config(
    {"quantize_config": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": text
    }})
  assert string_cfg.auto_precision == mapping_cfg.auto_precision
  assert calls == [text]


@pytest.mark.parametrize("value,needle", [
  ("policy=observer+budget_ratio=0.2", "live observer"),
  ("policy=fixed_role+bogus=1", "unknown auto_precision option 'bogus'"),
  ("policy=fixed_role+calibration=abc", "unknown auto_precision option 'calibration'"),
  ("not_a_pair", "expected 'key=value'"),
  ("policy=fixed_role+budget_ratio=abc", "budget_ratio expects a float"),
])
def test_invalid_auto_precision_strings_raise_value_error(value: str, needle: str) -> None:
  with pytest.raises(ValueError) as exc_info:
    load_quantize_config({
      "quantize_config": {
        "quant_type": "nvfp4",
        "backend": "cache_dit",
        "auto_precision": value,
      }
    })
  assert needle in str(exc_info.value)


def test_load_configs_return_contract_cache_only_and_mixed(tmp_path) -> None:
  cache_only = {
    "cache_config": {
      "cache_type": "DBCache",
      "max_warmup_steps": 8,
      "residual_diff_threshold": 0.12,
    }
  }
  assert load_quantize_config(cache_only) is None
  cache_cfg = cache_dit.load_configs(cache_only)
  assert frozenset(cache_cfg.keys()) == _LOAD_CONFIGS_KEYS
  assert type(cache_cfg["cache_config"]).__name__ == "DBCacheConfig"
  assert cache_cfg["cache_config"].residual_diff_threshold == 0.12
  assert cache_cfg["quantize_config"] is None
  for key in ("calibrator_config", "parallelism_config", "attention_backend", "quantize_config"):
    assert cache_cfg[key] is None

  cache_yaml = _write_yaml(tmp_path, "cache_only.yaml", cache_only)
  yaml_cfg = cache_dit.load_configs(cache_yaml)
  assert frozenset(yaml_cfg.keys()) == _LOAD_CONFIGS_KEYS
  assert yaml_cfg["quantize_config"] is None
  assert yaml_cfg["cache_config"].residual_diff_threshold == 0.12

  mixed = {
    "cache_config": {
      "cache_type": "DBCache",
      "max_warmup_steps": 4,
    },
    "quantize_config": {
      "quant_type": "float8_per_row",
      "backend": "cache_dit",
      "precision_plan": "attn.to_q:float8_per_block+attn.to_v:float8_per_row",
    },
  }
  mixed_yaml = _write_yaml(tmp_path, "mixed.yaml", mixed)
  mixed_cfg = cache_dit.load_configs(mixed_yaml)
  assert frozenset(mixed_cfg.keys()) == _LOAD_CONFIGS_KEYS
  assert isinstance(mixed_cfg["quantize_config"], QuantizeConfig)
  assert mixed_cfg["quantize_config"].precision_plan == {
    "attn.to_q": "float8_per_block",
    "attn.to_v": "float8_per_row",
  }
  tuple_cfg = cache_dit.load_configs(mixed_yaml, return_dict=False)
  assert isinstance(tuple_cfg, tuple) and len(tuple_cfg) == 5
  assert tuple_cfg[0].max_warmup_steps == 4
  assert isinstance(tuple_cfg[4], QuantizeConfig)

  config = load_quantize_config({"quantize_config": {
    "quant_type": "float8_per_row"
  }},
                                unused_kwarg=True)
  assert isinstance(config, QuantizeConfig)


def test_load_configs_unknown_quantize_key_fails_before_enable_cache(tmp_path) -> None:
  path = _write_yaml(
    tmp_path, "bad_quantize.yaml", {
      "cache_config": {
        "cache_type": "DBCache",
        "max_warmup_steps": 2
      },
      "quantize_config": {
        "quant_type": "float8_per_row",
        "precision_plans": {
          "attn.to_q": "float8_per_row"
        },
      },
    })
  with pytest.raises(ValueError) as exc_info:
    cache_dit.load_configs(path)
  message = str(exc_info.value)
  assert "Unknown quantize_config key(s)" in message
  assert "precision_plans" in message


class _ToyBlock(torch.nn.Module):

  def forward(self, hidden_states, encoder_hidden_states, *args, **kwargs):
    return hidden_states, encoder_hidden_states


class _ToyTransformer(torch.nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_ToyBlock() for _ in range(4)])
    self.proj = torch.nn.Linear(4, 4)

  def forward(self, hidden_states, encoder_hidden_states, **kwargs):
    for block in self.transformer_blocks:
      hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states)
    return (hidden_states, )


class _ToyPipeline:

  def __init__(self) -> None:
    self.transformer = _ToyTransformer()

  def __call__(self, hidden_states, encoder_hidden_states, num_inference_steps: int = 4):
    for _ in range(num_inference_steps):
      hidden_states = self.transformer(hidden_states=hidden_states,
                                       encoder_hidden_states=encoder_hidden_states)[0]
    return hidden_states


def test_yaml_load_configs_to_enable_cache_receives_parsed_quantize_config(
    tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.caching.cache_interface as cache_interface

  path = _write_yaml(
    tmp_path, "e2e.yaml", {
      "cache_config": {
        "cache_type": "DBCache",
        "Fn_compute_blocks": 1,
        "Bn_compute_blocks": 0,
        "max_warmup_steps": 1,
        "residual_diff_threshold": 0.05,
      },
      "quantize_config": {
        "quant_type": "float8_per_row",
        "backend": "cache_dit",
        "precision_plan": "attn.to_q:float8_per_block+attn.to_v:float8_per_row",
      },
    })
  configs = cache_dit.load_configs(path)
  calls = []

  def _quantize_spy(module, quantize_config=None):
    calls.append((module, quantize_config))
    return module

  monkeypatch.setattr(cache_interface, "quantize", _quantize_spy)
  pipe = _ToyPipeline()
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )
  cache_dit.enable_cache(adapter, **configs)
  assert len(calls) == 1
  quantized_module, quantize_config = calls[0]
  assert quantized_module is pipe.transformer
  assert isinstance(quantize_config, QuantizeConfig)
  assert quantize_config.precision_plan == {
    "attn.to_q": "float8_per_block",
    "attn.to_v": "float8_per_row",
  }
  with torch.no_grad():
    output = pipe(hidden_states=torch.ones(1, 4, 4),
                  encoder_hidden_states=torch.ones(1, 4, 4),
                  num_inference_steps=4)
  assert tuple(output.shape) == (1, 4, 4)
  assert torch.isfinite(output).all()
  assert list(pipe.transformer._cached_steps)
  assert cache_dit.strify(pipe.transformer).startswith("DBCache_")
  cache_dit.disable_cache(adapter)
