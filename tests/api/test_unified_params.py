"""Coverage for sampling, compile, offload, extra and component quantization params."""

from types import SimpleNamespace

import pytest
import torch

from cache_dit.caching import BlockAdapter
from cache_dit.cli.entrypoint import get_args, maybe_postprocess_args
from cache_dit.cli.offload import _resolve_generic_offload_targets
from cache_dit.config_specs import parse_quantize_params

parser = get_args(parse=False)


def resolve(argv):
  return maybe_postprocess_args(parser.parse_args(argv))


def test_sampling_aliases_defaults_and_pipeline_extras():
  args = resolve([
    "--sampling-config",
    "H=768,W=1024,steps=20,frames=124,fps=24,seed=42,negative_prompt=blur,"
    "skip_negative_prompt=true,generator_device=cpu,guidance_scale=3.5,cfg_normalization=false",
  ])
  assert (args.height, args.width, args.num_inference_steps) == (768, 1024, 20)
  assert (args.num_frames, args.saved_fps, args.seed) == (124, 24, 42)
  assert args.negative_prompt == "blur"
  assert args.skip_negative_prompt is True
  assert args.generator_device == "cpu"
  assert args.extra_input_kwargs == {
    "guidance_scale": 3.5,
    "cfg_normalization": False,
  }
  assert resolve([]).saved_fps == 8


def test_compile_components_options_and_legacy_union():
  args = resolve([
    "--compile-config",
    "vae,text,repeated_blocks=false,dynamic=false,cuda_graph=true,full_graph=true,max_autotune=true",
  ])
  assert args.compile is False
  assert args.compile_vae is True
  assert args.compile_text_encoder is True
  assert args.disable_compile_repeated_blocks is True
  assert args.compile_dynamic is False
  assert args.cuda_graph is True
  assert args.compile_full_graph is True
  assert args.max_autotune is True

  args = resolve(["--compile", "--compile-config", "vae"])
  assert args.compile is True
  assert args.compile_vae is True
  assert args.compile_dynamic is None


def test_offload_modes_defaults_overrides_and_validation():
  args = resolve(["--offload-config", "layerwise,text=true,text_transfer_buckets=2"])
  assert args.offload_type == "layerwise"
  assert args.module_layerwise_cpu_offload is True
  assert args.layerwise_async_transfer is True
  assert args.layerwise_transfer_buckets == 4
  assert args.layerwise_text_transfer_buckets == 2

  args = resolve(["--offload-config", "sequential_cpu_offload"])
  assert args.sequential_cpu_offload is True
  assert args.cpu_offload is False
  with pytest.raises(ValueError, match="does not accept keys"):
    resolve(["--offload-config", "cpu_offload,async_transfer=true"])
  with pytest.raises(ValueError, match="requires an svdq"):
    resolve(["--offload-config", "svdq"])


def test_svdq_offload_contains_all_migrated_options():
  args = resolve([
    "--quantize-config",
    "svdq_int4_r32_dq",
    "--offload-config",
    "svdq,async_transfer=false,transfer_buckets=2,persistent_buckets=1,persistent_bins=1,"
    "offload_quantized_layers_to_cpu=true,defer_move_to_execution_device=true",
  ])
  assert args.offload_type == "svdq"
  assert args.module_layerwise_cpu_offload is False
  assert args.svdq_kwargs["layerwise_offload"] is True
  assert args.svdq_kwargs["async_transfer"] is False
  assert args.svdq_kwargs["transfer_buckets"] == 2
  assert args.svdq_kwargs["offload_quantized_layers_to_cpu"] is True
  assert args.svdq_kwargs["defer_move_to_execution_device"] is True
  with pytest.raises(ValueError, match="Unknown --svdq-config keys"):
    resolve(["--quantize-config", "svdq_int4_r32_dq", "--svdq-config", "layerwise_offload=true"])


def test_component_quantize_aliases_and_vae_rejection():
  args = resolve(["--quantize-config", "float8_per_row,text:float8_wo"])
  assert args.quantize_type == "float8_per_row"
  assert args.quantize_fields["text_encoder"] == "float8_weight_only"
  args = resolve(["--quantize-config", "int8_per_row,text:int8_wo"])
  assert args.quantize_fields["text_encoder"] == "int8_weight_only"
  with pytest.raises(Exception, match="VAE quantization is not available"):
    parse_quantize_params("float8_per_row,vae:float8_wo")


def test_extra_vae_flags():
  args = resolve(["--extra-config", "vae_tiling=true,vae_slicing=true"])
  assert args.vae_tiling is True
  assert args.vae_slicing is True
  with pytest.raises(ValueError, match="Unknown --extra-config keys"):
    resolve(["--extra-config", "unknown=true"])


def test_layerwise_targets_include_all_components_behind_block_adapter():
  pipe = SimpleNamespace(
    components={
      "transformer": torch.nn.Linear(2, 2),
      "text_encoder": torch.nn.Linear(2, 2),
      "vae": torch.nn.Linear(2, 2),
    })
  adapter = BlockAdapter(pipe=pipe, transformer=pipe.components["transformer"])
  targets = _resolve_generic_offload_targets(adapter)
  assert [name for name, _ in targets] == ["transformer", "text_encoder", "vae"]


@pytest.mark.parametrize("flag", [
  "--steps",
  "--height",
  "--width",
  "--seed",
  "--num-frames",
  "--fps",
  "--extra-input-kwargs",
  "--generator-device",
  "--cpu-offload",
  "--sequential-cpu-offload",
  "--layerwise-offload",
  "--module-layerwise-cpu-offload",
  "--layerwise-async-transfer",
  "--layerwise-transfer-buckets",
  "--adaln-host-residency",
  "--adaln-online",
  "--device-map-balance",
  "--vae-tiling",
  "--vae-slicing",
  "--compile-vae",
  "--compile-text-encoder",
  "--compile-controlnet",
  "--compile-full-graph",
  "--force-compile-dynamic",
  "--cuda-graph",
  "--max-autotune",
  "--disable-compile-repeated-blocks",
  "--config",
  "--config-path",
  "--ray-use-compile",
  "--disable-per-row",
])
def test_removed_flags_are_rejected(flag):
  with pytest.raises(SystemExit):
    parser.parse_args([flag])


def test_quantize_config_precision_plan_parses_via_unified_parser():
  from cache_dit.config_specs import parse_quantize_params, resolve_param_pairs, QUANTIZE_PARAM_SPECS

  raw = parse_quantize_params(
    "float8_per_row,precision_plan=attn.to_q:float8_wo+attn.to_k:float8_per_row")
  assert raw["precision_plan"] == "attn.to_q:float8_wo+attn.to_k:float8_per_row"
  fields = resolve_param_pairs(raw, QUANTIZE_PARAM_SPECS, "--quantize-config")
  assert fields["precision_plan"] == {
    "attn.to_q": "float8_weight_only",
    "attn.to_k": "float8_per_row",
  }


# Guard gates for the in-repo downstream-compat skill assets (compat-vllm-omni-probe lane).
# The scripts are git-tracked at .agents/skills/cache-dit-downstream-compat/scripts and are
# exercised as subprocesses so the gates run in every CI venv (stdlib only, no einops).
import json
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_COMPAT_SCRIPTS = _REPO_ROOT / ".agents" / "skills" / "cache-dit-downstream-compat" / "scripts"
_SCAN_REFS = _COMPAT_SCRIPTS / "scan_refs.py"
_PROBE_VLLM_OMNI = _COMPAT_SCRIPTS / "probe_vllm_omni.py"

_DOWNSTREAM_IMPORT = "from cache_dit import enable_cache\n"


def _run_scan_refs(root):
  proc = subprocess.run(
    [sys.executable, "-B", str(_SCAN_REFS),
     str(root), "--json"],
    capture_output=True,
    text=True,
    timeout=120,
    check=True,
  )
  return json.loads(proc.stdout)


def _probe_command(label, expect_root, json_out):
  return [
    sys.executable,
    "-B",
    str(_PROBE_VLLM_OMNI),
    "--label",
    label,
    "--expect-root",
    str(expect_root),
    "--json-out",
    str(json_out),
  ]


def _probe_env(prepend_pythonpath=None):
  parts = [str(_REPO_ROOT / "src")]
  if prepend_pythonpath is not None:
    parts.insert(0, str(prepend_pythonpath))
  env = dict(os.environ)
  env["PYTHONPATH"] = os.pathsep.join(parts)
  env["CUDA_VISIBLE_DEVICES"] = ""
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  return env


def test_scan_refs_skips_only_subdirs_relative_to_the_scan_root(tmp_path):
  assert _SCAN_REFS.exists(), "scan_refs.py missing from the tracked skill copy"
  plain = tmp_path / "plain_repo"
  plain.mkdir()
  (plain / "mod.py").write_text(_DOWNSTREAM_IMPORT, encoding="utf-8")
  nested_root = tmp_path / ".tmp" / "nested_repo"
  nested_root.mkdir(parents=True)
  (nested_root / "mod.py").write_text(_DOWNSTREAM_IMPORT, encoding="utf-8")
  (plain / ".tmp").mkdir()
  (plain / ".tmp" / "ignored.py").write_text(_DOWNSTREAM_IMPORT, encoding="utf-8")

  plain_scan = _run_scan_refs(plain)
  nested_scan = _run_scan_refs(nested_root)
  assert len(plain_scan["imports"]) == 1
  assert all("ignored" not in entry[0] for entry in plain_scan["imports"])
  assert len(nested_scan["imports"]) == len(plain_scan["imports"])
  assert len(nested_scan["imports"]) > 0
  for entry in nested_scan["imports"]:
    assert entry[2] == "cache_dit" and entry[3] == "enable_cache"


def test_probe_vllm_omni_passes_on_target_tree(tmp_path):
  assert _PROBE_VLLM_OMNI.exists(), "probe_vllm_omni.py missing from the tracked skill copy"
  json_out = tmp_path / "probe_base.json"
  proc = subprocess.run(
    _probe_command("ci-gate-base", _REPO_ROOT / "src" / "cache_dit", json_out),
    capture_output=True,
    text=True,
    env=_probe_env(),
    timeout=600,
  )
  assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
  report = json.loads(json_out.read_text(encoding="utf-8"))
  assert report["counts"]["FAIL"] == 0


def test_probe_vllm_omni_fails_on_broken_cache_dit(tmp_path):
  assert _PROBE_VLLM_OMNI.exists(), "probe_vllm_omni.py missing from the tracked skill copy"
  fake_src = tmp_path / "fake_src"
  fake_pkg = fake_src / "cache_dit"
  fake_pkg.mkdir(parents=True)
  (fake_pkg / "__init__.py").write_text('__version__ = "0.0-fake"\n', encoding="utf-8")
  json_out = tmp_path / "probe_fake.json"
  proc = subprocess.run(
    _probe_command("ci-gate-fault-injection", fake_pkg, json_out),
    capture_output=True,
    text=True,
    env=_probe_env(prepend_pythonpath=fake_src),
    timeout=600,
  )
  assert proc.returncode != 0, f"probe passed against a stub package:\n{proc.stdout}"


# Regression guards for CLI/YAML `exclude_layers` empty-set semantics and auto-precision replay
# inheritance. These run in the CPU-only cache-stability lane: no CUDA, torchao, ray or cv2.


def _ap_allow_native(monkeypatch):
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


def _ap_plan_payload(exclude_layers="__omit__", with_report=True):
  layers = {
    "blocks.0.attn.to_k": {
      "candidate_names": ["blocks.0.attn.to_k"],
      "low_reason": None,
      "high_reason": "toy"
    },
    "blocks.0.attn.to_q": {
      "candidate_names": ["blocks.0.attn.to_q"],
      "low_reason": None,
      "high_reason": None
    },
  }
  plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": "tests.toy:Model",
      "candidate_fingerprint": "a" * 64
    },
    "low_quant_type": "nvfp4",
    "high_layers": {
      "blocks.0.attn.to_k": "float8_per_row"
    },
    "low_layers": {
      "blocks.0.attn.to_q": "nvfp4"
    },
    "candidate_layers": sorted(layers),
    "supported_low_layers": sorted(layers),
    "layer_metadata": {
      name: {
        "candidate_names": entry["candidate_names"],
        "num_params": 64,
        "weight_shape": [8, 8],
        "low_reason": entry["low_reason"],
        "high_reason": entry["high_reason"],
        "shard_mode": None,
        "tp_size": 1,
        "has_bias": False,
      }
      for name, entry in layers.items()
    },
    "fp4_kwargs": {},
    "topology": {
      "world_size": 1
    },
  }
  if with_report:
    plan["report"] = {} if exclude_layers == "__omit__" else {"exclude_layers": exclude_layers}
  return plan


def _ap_write_plan(tmp_path, exclude_layers="__omit__", with_report=True):
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  plan = _ap_plan_payload(exclude_layers, with_report=with_report)
  path = tmp_path / "plan.json"
  dump_auto_precision_plan(path, plan)
  return path, plan


def test_quantize_exclude_layers_empty_string_is_explicit_empty_set(monkeypatch):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.quantization.config import DEFAULT_EXCLUDE_LAYERS

  _ap_allow_native(monkeypatch)
  default = list(DEFAULT_EXCLUDE_LAYERS)
  args = maybe_postprocess_args(parser.parse_args(["--quantize-config", "float8_per_row"]))
  assert build_quantize_config(args).exclude_layers == default
  args = maybe_postprocess_args(
    parser.parse_args(["--quantize-config", "float8_per_row,exclude_layers="]))
  assert args.quantize_exclude_layers == []
  assert build_quantize_config(args).exclude_layers == []
  args = maybe_postprocess_args(
    parser.parse_args(["--quantize-config", "float8_per_row,exclude_layers=proj_out"]))
  assert build_quantize_config(args).exclude_layers == default + ["proj_out"]


@pytest.mark.parametrize("exclude_layers", ["__omit__", [], ["proj_out"], ["mod", "proj_out"]])
def test_launch_yaml_and_cli_exclude_layers_share_one_normalization(monkeypatch, exclude_layers):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.launch_config import load_launch_config
  from cache_dit.quantization.config import DEFAULT_EXCLUDE_LAYERS

  _ap_allow_native(monkeypatch)
  default = list(DEFAULT_EXCLUDE_LAYERS)
  if exclude_layers == "__omit__" or exclude_layers == []:
    resolved = default if exclude_layers == "__omit__" else []
  else:
    resolved = default + [x for x in exclude_layers if x not in default]
  section = {"quant_type": "nvfp4", "backend": "cache_dit"}
  if exclude_layers != "__omit__":
    section["exclude_layers"] = exclude_layers
  launch = load_launch_config({"quantize": section})
  direct = launch.cache_kwargs()["quantize_config"].exclude_layers
  args = parser.parse_args([])
  args.launch_config = launch
  args = maybe_postprocess_args(args)
  from_cli = build_quantize_config(args).exclude_layers
  assert direct == resolved
  assert from_cli == resolved


def test_replay_inherits_exact_plan_exclude_layers_and_stays_fail_closed(monkeypatch, tmp_path):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.launch_config import load_launch_config
  from cache_dit.quantization.auto_precision_plan import (
    _validate_plan_exclusions,
    validate_auto_precision_plan_data,
  )
  from cache_dit.quantization.config import DEFAULT_EXCLUDE_LAYERS

  _ap_allow_native(monkeypatch)
  default = list(DEFAULT_EXCLUDE_LAYERS)
  custom_plan, custom_payload = _ap_write_plan(tmp_path, ["proj_out"])
  args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config", f"nvfp4,cache_dit,auto_precision=policy=replay+plan_path={custom_plan}"
    ]))
  assert args.quantize_exclude_layers == ["proj_out"]
  assert args._quantize_exclude_layers_inherited == ["proj_out"]
  config = build_quantize_config(args)
  assert config.exclude_layers == ["proj_out"]
  _validate_plan_exclusions(validate_auto_precision_plan_data(custom_payload), config)

  launch = load_launch_config({
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "replay",
        "plan_path": str(custom_plan)
      },
    }
  })
  assert launch.cache_kwargs()["quantize_config"].exclude_layers == ["proj_out"]

  empty_plan, empty_payload = _ap_write_plan(tmp_path, [])
  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config",
       f"nvfp4,cache_dit,auto_precision=policy=replay+plan_path={empty_plan}"]))
  assert build_quantize_config(args).exclude_layers == []
  ok_args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config",
      f"nvfp4,cache_dit,exclude_layers=,auto_precision=policy=replay+plan_path={empty_plan}"
    ]))
  _validate_plan_exclusions(
    validate_auto_precision_plan_data(empty_payload),
    build_quantize_config(ok_args),
  )
  bad_args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config", f"nvfp4,cache_dit,exclude_layers={'+'.join(default)},"
      f"auto_precision=policy=replay+plan_path={empty_plan}"
    ]))
  assert bad_args._quantize_exclude_layers_inherited is None
  with pytest.raises(ValueError, match="exclude_layers mismatch"):
    _validate_plan_exclusions(
      validate_auto_precision_plan_data(empty_payload),
      build_quantize_config(bad_args),
    )


def test_replay_without_report_keeps_default_exclude_layers(monkeypatch, tmp_path):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.quantization.auto_precision_plan import (
    _validate_plan_exclusions,
    validate_auto_precision_plan_data,
  )
  from cache_dit.quantization.config import DEFAULT_EXCLUDE_LAYERS

  _ap_allow_native(monkeypatch)
  default = list(DEFAULT_EXCLUDE_LAYERS)
  plan_path, payload = _ap_write_plan(tmp_path, with_report=False)
  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config", f"nvfp4,cache_dit,auto_precision=policy=replay+plan_path={plan_path}"]))
  assert args._quantize_exclude_layers_inherited is None
  config = build_quantize_config(args)
  assert config.exclude_layers == default
  _validate_plan_exclusions(validate_auto_precision_plan_data(payload), config)


def test_missing_plan_path_keeps_config_build_working(monkeypatch, tmp_path):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.launch_config import load_launch_config
  from cache_dit.quantization.config import DEFAULT_EXCLUDE_LAYERS

  _ap_allow_native(monkeypatch)
  missing = tmp_path / "absent.json"
  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config", f"nvfp4,cache_dit,auto_precision=policy=replay+plan_path={missing}"]))
  assert args._quantize_exclude_layers_inherited is None
  assert build_quantize_config(args).exclude_layers == list(DEFAULT_EXCLUDE_LAYERS)
  launch = load_launch_config({
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "replay",
        "plan_path": str(missing)
      }
    }
  })
  assert launch.cache_kwargs()["quantize_config"].exclude_layers == list(DEFAULT_EXCLUDE_LAYERS)


def test_h3_family_exclude_hooks_keep_model_protections():
  import argparse as _argparse

  from cache_dit.cli.models.fasth3 import _fasth3_quantize_exclusions
  from cache_dit.cli.models.minimax_h3 import _minimax_h3_quantize_exclusions
  from cache_dit.cli.models.minimax_h3_image import _minimax_h3_image_quantize_exclusions
  from cache_dit.cli.models.ph3_image import _ph3_image_quantize_exclusions

  h3_layers = [
    "proj_in", "audio_proj_in", "proj_out", "audio_proj_out", "time_embedder", "rope", "adaln_proj",
    "norm_out"
  ]
  h3_image_layers = ["proj_in", "pdd_proj_out", "time_embedder", "rope", "adaln_proj", "norm_out"]
  for hook, expected in ((_minimax_h3_quantize_exclusions,
                          h3_layers), (_minimax_h3_image_quantize_exclusions, h3_image_layers),
                         (_ph3_image_quantize_exclusions, h3_layers)):
    args = _argparse.Namespace(quantize=True, quantize_exclude_layers=None)
    hook(args)
    assert args.quantize_exclude_layers == expected
    args = _argparse.Namespace(quantize=True, quantize_exclude_layers=[])
    hook(args)
    assert args.quantize_exclude_layers == expected
    args = _argparse.Namespace(quantize=True, quantize_exclude_layers=["user_layer"])
    hook(args)
    assert args.quantize_exclude_layers == ["user_layer"]
    args = _argparse.Namespace(quantize=False, quantize_exclude_layers=None)
    hook(args)
    assert args.quantize_exclude_layers is None

  args = _argparse.Namespace(quantize=True, quantize_exclude_layers=None)
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == h3_layers + ["to_gate_compress"]
  args = _argparse.Namespace(quantize=True, quantize_exclude_layers=[])
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == h3_layers + ["to_gate_compress"]
  args = _argparse.Namespace(quantize=True, quantize_exclude_layers=["user_layer"])
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == ["user_layer", "to_gate_compress"]
  args = _argparse.Namespace(quantize=False, quantize_exclude_layers=None)
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers is None


def test_float8_per_block_quantize_config_parses_and_validates():
  """float8_per_block CLI/param contract stays aligned with the unified parser."""

  from cache_dit.config_specs import QUANTIZE_PARAM_SPECS, parse_quantize_params, resolve_param_pairs

  raw = parse_quantize_params(
    "float8_per_block,cache_dit,fp8_fused_mlp=true,regional_quantize=false,"
    "per_tensor_fallback=false,verbose=true,text:float8_per_row,"
    "precision_plan=attn.to_q:float8_per_block")
  fields = resolve_param_pairs(raw, QUANTIZE_PARAM_SPECS, "--quantize-config")
  assert fields["quant_type"] == "float8_per_block"
  assert fields["backend"] == "cache_dit"
  assert fields["fp8_fused_mlp"] is True
  assert fields["regional_quantize"] is False
  assert fields["per_tensor_fallback"] is False
  assert fields["verbose"] is True
  assert fields["text_encoder"] == "float8_per_row"
  assert fields["precision_plan"] == {"attn.to_q": "float8_per_block"}

  args = resolve([
    "--quantize-config", "float8_per_block,cache_dit,fp8_fused_mlp=true,text:float8_per_row,"
    "precision_plan=attn.to_k:float8_per_block"
  ])
  assert args.quantize_type == "float8_per_block"
  assert args.quantize_fields["backend"] == "cache_dit"
  assert args.quantize_fields["fp8_fused_mlp"] is True
  assert args.quantize_fields["text_encoder"] == "float8_per_row"
  assert args.quantize_fields["precision_plan"] == {"attn.to_k": "float8_per_block"}
  assert resolve(["--quantize-config",
                  "float8_per_block"]).quantize_fields["quant_type"] == ("float8_per_block")

  invalid_configs = (
    ("float8_per_block,bogus=1", "Unknown --quantize-config keys"),
    ("float8_per_block,backend=bogus", "expects one of"),
    ("float8_per_block,fp8_fused_mlp=maybe", "expects a boolean"),
  )
  for config, match in invalid_configs:
    with pytest.raises(ValueError, match=match):
      resolve_param_pairs(parse_quantize_params(config), QUANTIZE_PARAM_SPECS, "--quantize-config")
