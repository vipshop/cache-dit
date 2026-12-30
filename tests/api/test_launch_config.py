"""Public LaunchConfig API and CLI/YAML normalization tests."""

import pytest
import yaml

import cache_dit
from cache_dit.caching import DBCacheConfig, TaylorSeerCalibratorConfig
from cache_dit.cli.entrypoint import get_args, maybe_postprocess_args
from cache_dit.cli.optimize import _build_dbcache_config
from cache_dit.distributed import ParallelismConfig
from cache_dit.launch_config import LaunchConfig, load_launch_config
from cache_dit.quantization import QuantizeConfig

FULL_CONFIG = {
  "parallel": {
    "ulysses": 2,
    "text": True,
  },
  "quant_communicate": {
    "bits": 6,
  },
  "cache": {
    "type": "DBCache",
    "rdt": 0.15,
  },
  "calibrator": {
    "type": "taylorseer",
    "order": 1,
  },
  "quantize": {
    "quant_type": "float8_per_row",
    "text": "float8_wo",
  },
  "attn": {
    "type": "ffpa",
    "bits": 8,
  },
  "compile": {
    "components": ["transformer", "vae"],
  },
  "sampling": {
    "H": 1024,
    "W": 768,
    "steps": 28,
    "fps": 24,
    "guidance_scale": 3.5,
  },
  "offload": {
    "type": "layerwise",
    "text": True,
  },
  "extra": {
    "vae_tiling": True,
  },
}


def test_public_api_loads_complete_typed_config(tmp_path):
  path = tmp_path / "launch.yaml"
  path.write_text(yaml.safe_dump(FULL_CONFIG), encoding="utf-8")
  launch = load_launch_config(path)
  assert isinstance(launch, LaunchConfig)
  assert cache_dit.load_launch_config is load_launch_config
  assert launch.parallel == {"ulysses": 2, "text": True}
  assert launch.quantize["text_encoder"] == "float8_weight_only"
  assert launch.attn["type"] == "ffpa_fp8"
  assert launch.sampling["values"]["saved_fps"] == 24
  assert launch.sampling["extra_input_kwargs"] == {"guidance_scale": 3.5}
  kwargs = launch.cache_kwargs()
  assert isinstance(kwargs["cache_config"], DBCacheConfig)
  assert isinstance(kwargs["calibrator_config"], TaylorSeerCalibratorConfig)
  assert isinstance(kwargs["parallelism_config"], ParallelismConfig)
  assert isinstance(kwargs["quantize_config"], QuantizeConfig)
  assert kwargs["cache_config"].residual_diff_threshold == 0.15
  assert kwargs["parallelism_config"].extra_parallel_modules == ["text_encoder"]
  assert kwargs["attention_backend"] is None


def test_launch_cli_normalization_and_whole_section_override(tmp_path):
  path = tmp_path / "launch.yaml"
  path.write_text(yaml.safe_dump(FULL_CONFIG), encoding="utf-8")
  parser = get_args(parse=False)
  args = maybe_postprocess_args(
    parser.parse_args([
      "--launch-config",
      str(path),
      "--sampling-config",
      "height=512,width=512,steps=2",
    ]))
  assert (args.height, args.width, args.num_inference_steps) == (512, 512, 2)
  assert args.saved_fps == 8
  assert args.compile is True
  assert args.compile_vae is True
  assert args.quantize_fields["text_encoder"] == "float8_weight_only"
  assert args.offload_type == "layerwise"
  assert args.layerwise_async_transfer is True
  assert args.layerwise_transfer_buckets == 4
  assert args.vae_tiling is True
  assert args.parallel_degrees == {"ulysses": 2, "ring": 1, "tp": 1}


@pytest.mark.parametrize("plan_as_mapping", [False, True])
def test_launch_config_precision_plan_and_observer_roundtrip(tmp_path, plan_as_mapping):
  from cache_dit.cli.quantize import build_quantize_config

  plan_value = ({
    "attn.to_q": "float8_weight_only"
  } if plan_as_mapping else "attn.to_q:float8_weight_only")
  cfg = {
    "quantize": {
      "quant_type": "float8_per_row",
      "regional_quantize": False,
      "precision_plan": plan_value,
      "observer": {
        "enabled": True,
        "json_path": str(tmp_path / "obs.json"),
        "max_steps": 3
      },
    }
  }
  path = tmp_path / "launch.yaml"
  path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
  launch = load_launch_config(path)
  expected_plan = {"attn.to_q": "float8_weight_only"}
  assert launch.quantize["precision_plan"] == expected_plan
  qcfg_direct = launch.cache_kwargs()["quantize_config"]
  assert qcfg_direct.precision_plan == expected_plan
  assert qcfg_direct.observer.enabled is True and qcfg_direct.observer.max_steps == 3

  parser = get_args(parse=False)
  args = maybe_postprocess_args(parser.parse_args(["--launch-config", str(path)]))
  assert args.quantize_fields["precision_plan"] == expected_plan
  assert args.quantize_fields["observer"]["json_path"] == str(tmp_path / "obs.json")
  qcfg_cli = build_quantize_config(args)
  assert qcfg_cli.precision_plan == expected_plan
  assert qcfg_cli.observer.json_path == str(tmp_path / "obs.json")
  assert qcfg_cli.observer.max_steps == 3


@pytest.mark.parametrize("policy", ["fixed_role", "replay"])
def test_launch_config_auto_precision_roundtrip(tmp_path, monkeypatch, policy):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  auto_precision = ({
    "policy": "fixed_role",
    "high_quant_type": "bf16",
    "budget_ratio": 0.3
  } if policy == "fixed_role" else {
    "plan_path": str(tmp_path / "plan.json")
  })
  cfg = {
    "quantize": {
      "quant_type": "nvfp4" if policy == "fixed_role" else "float8_per_row",
      "backend": "cache_dit",
      "auto_precision": auto_precision,
    }
  }
  path = tmp_path / f"auto-{policy}.yaml"
  path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
  launch = load_launch_config(path)
  qcfg_direct = launch.cache_kwargs()["quantize_config"]
  expected = qcfg_direct.get_auto_precision()
  assert expected["policy"] == policy

  parser = get_args(parse=False)
  args = maybe_postprocess_args(parser.parse_args(["--launch-config", str(path)]))
  assert args.quantize_fields["auto_precision"] == launch.quantize["auto_precision"]
  assert build_quantize_config(args).get_auto_precision() == expected


def test_launch_config_disabled_auto_precision_is_noop():
  launch = load_launch_config({"quantize": {"auto_precision": {"enabled": False}}})
  assert launch.cache_kwargs()["quantize_config"] is None
  all_low = load_launch_config({
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "enabled": False
      },
    }
  }).cache_kwargs()["quantize_config"]
  assert all_low.quant_type == "nvfp4"
  assert all_low.get_auto_precision() == {}
  with pytest.raises(ValueError, match="plan_path"):
    load_launch_config(
      {"quantize": {
        "quant_type": "float8_per_row",
        "auto_precision": {
          "plan_path": None
        },
      }})


def test_launch_config_fp4_kwargs_roundtrip(tmp_path, monkeypatch):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  cfg = {
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "fp4_kwargs": {
        "weight_scale_search": "4o6"
      },
    }
  }
  path = tmp_path / "launch.yaml"
  path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
  launch = load_launch_config(path)
  assert launch.quantize["fp4_kwargs"] == {"weight_scale_search": "4o6"}
  assert launch.cache_kwargs()["quantize_config"].get_fp4_kwargs() == {"weight_scale_search": "4o6"}

  parser = get_args(parse=False)
  args = maybe_postprocess_args(parser.parse_args(["--launch-config", str(path)]))
  assert args.quantize_fields["fp4_kwargs"] == {"weight_scale_search": "4o6"}
  assert build_quantize_config(args).get_fp4_kwargs() == {"weight_scale_search": "4o6"}


def test_legacy_compile_unions_with_launch_components(tmp_path):
  path = tmp_path / "launch.yaml"
  path.write_text(yaml.safe_dump({"compile": {"components": ["vae"]}}), encoding="utf-8")
  parser = get_args(parse=False)
  args = maybe_postprocess_args(parser.parse_args(["--launch-config", str(path), "--compile"]))
  assert args.compile is True
  assert args.compile_vae is True


@pytest.mark.parametrize("steps", [12, 20, 28])
def test_launch_steps_mask_uses_sampling_steps(steps):
  launch = load_launch_config({
    "cache": {
      "type": "DBCache",
      "steps_mask": True,
      "scm": "fast",
    },
    "sampling": {
      "steps": steps,
    },
  })
  mask = launch.cache_kwargs()["cache_config"].steps_computation_mask
  assert len(mask) == steps
  assert mask == cache_dit.steps_mask(mask_policy="fast", total_steps=steps)
  assert mask != cache_dit.steps_mask(mask_policy="medium", total_steps=steps)


@pytest.mark.parametrize("key", ["scm", "mask_policy"])
@pytest.mark.parametrize("short,long", [
  ("s", "slow"),
  ("m", "medium"),
  ("f", "fast"),
  ("u", "ultra"),
])
def test_launch_steps_mask_expands_short_mask_policy(key, short, long):
  launch = load_launch_config({
    "cache": {
      "type": "DBCache",
      key: short,
    },
    "sampling": {
      "steps": 28,
    },
  })
  assert launch.cache["mask_policy"] == long
  mask = launch.cache_kwargs()["cache_config"].steps_computation_mask
  assert mask == cache_dit.steps_mask(mask_policy=long, total_steps=28)


@pytest.mark.parametrize("policy", ["bogus", None])
def test_launch_rejects_invalid_mask_policy_at_load(policy):
  with pytest.raises(ValueError, match="is not valid"):
    load_launch_config({
      "cache": {
        "type": "DBCache",
        "mask_policy": policy,
      },
      "sampling": {
        "steps": 28,
      },
    })


def test_manual_launch_config_expands_short_mask_policy():
  launch = LaunchConfig(
    cache={"mask_policy": "s"},
    sampling={"values": {
      "num_inference_steps": 28
    }},
  )
  mask = launch.cache_kwargs()["cache_config"].steps_computation_mask
  assert mask == cache_dit.steps_mask(mask_policy="slow", total_steps=28)


def test_launch_config_cli_short_mask_policy_end_to_end(tmp_path):
  path = tmp_path / "launch.yaml"
  path.write_text(
    yaml.safe_dump({
      "cache": {
        "type": "DBCache",
        "scm": "f",
      },
      "sampling": {
        "steps": 28,
      },
    }),
    encoding="utf-8",
  )
  parser = get_args(parse=False)
  args = maybe_postprocess_args(parser.parse_args(["--launch-config", str(path)]))
  assert (args.mask_policy, args.steps_mask) == ("fast", True)
  config = _build_dbcache_config(args, None, None)
  launch = load_launch_config(path)
  assert config.steps_computation_mask == launch.cache_kwargs(
  )["cache_config"].steps_computation_mask


def test_launch_svdq_offload_and_validation(monkeypatch):
  # Config-only CPU test: no kernel launches; inject native capability only for the positive path.
  monkeypatch.setattr("cache_dit.kernels.cuda_ext_is_available", lambda: True)
  launch = load_launch_config({
    "quantize": {
      "quant_type": "svdq_int4_r32_dq",
    },
    "offload": {
      "type": "svdq",
      "transfer_buckets": 2,
    },
    "svdq": {
      "smooth_strategy": "few_shot",
    },
    "compile": {
      "components": ["transformer"],
    },
  })
  kwargs = launch.cache_kwargs()["quantize_config"].get_svdq_kwargs()
  assert kwargs["layerwise_offload"] is True
  assert kwargs["offload_quantized_layers_to_cpu"] is True
  assert kwargs["transfer_buckets"] == 2
  assert kwargs["defer_move_to_execution_device"] is True
  with pytest.raises(ValueError, match="requires quantize.quant_type"):
    load_launch_config({"offload": {"type": "svdq"}})
  with pytest.raises(ValueError, match="launch.svdq requires"):
    load_launch_config({"svdq": {"smooth_strategy": "few_shot"}})

  monkeypatch.setattr("cache_dit.kernels.cuda_ext_is_available", lambda: False)
  with pytest.raises(AssertionError, match="not supported for quant_type"):
    QuantizeConfig(quant_type="svdq_int4_r32_dq", backend="cache_dit")


def test_launch_rejects_legacy_sections_and_calibrator_without_cache():
  with pytest.raises(ValueError, match="cache_config -> cache"):
    load_launch_config({"cache_config": {}})
  with pytest.raises(ValueError, match="requires a non-empty launch.cache"):
    load_launch_config({"calibrator": {"type": "taylorseer"}})


def test_serve_parser_removes_ray_use_compile(monkeypatch):
  from cache_dit.cli.serve.cli import get_serve_args

  monkeypatch.setattr("sys.argv", ["cache_dit.serve", "flux", "--ray-use-compile"])
  with pytest.raises(SystemExit):
    get_serve_args()
