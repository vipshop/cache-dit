"""Launch YAML ``plan_path`` relative resolution and awkward-path error hints."""

import argparse
import json
import os

import pytest

from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
from cache_dit.cli.quantize import build_quantize_config
from cache_dit.config_specs import (
  QUANTIZE_PARAM_SPECS,
  parse_param_pairs,
  parse_quantize_params,
  resolve_param_pairs,
)
from cache_dit.launch_config import load_launch_config
from cache_dit.quantization.auto_precision_plan import load_auto_precision_plan
from cache_dit.quantization.backend import QuantizeBackend

HINT_MARKERS = ("launch YAML mapping", "quantize.auto_precision.plan_path")


@pytest.fixture
def allow_native(monkeypatch):
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


def _plan_payload(exclude_layers=()):
  return {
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
    "candidate_layers": ["blocks.0.attn.to_k", "blocks.0.attn.to_q"],
    "supported_low_layers": ["blocks.0.attn.to_k", "blocks.0.attn.to_q"],
    "layer_metadata": {
      "blocks.0.attn.to_k": {
        "candidate_names": ["blocks.0.attn.to_k"],
        "num_params": 64,
        "weight_shape": [8, 8],
        "low_reason": None,
        "high_reason": "toy",
        "shard_mode": None,
        "tp_size": 1,
        "has_bias": False,
      },
      "blocks.0.attn.to_q": {
        "candidate_names": ["blocks.0.attn.to_q"],
        "num_params": 64,
        "weight_shape": [8, 8],
        "low_reason": None,
        "high_reason": None,
        "shard_mode": None,
        "tp_size": 1,
        "has_bias": False,
      },
    },
    "fp4_kwargs": {},
    "topology": {
      "world_size": 1
    },
    "report": {
      "exclude_layers": list(exclude_layers)
    },
  }


def _write_plan(path, excludes=()):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(_plan_payload(excludes)), encoding="utf-8")
  return path


def _yaml_text(form, plan_path_text):
  if form == "mapping":
    return ("quantize:\n  quant_type: nvfp4\n  backend: cache_dit\n  regional_quantize: false\n"
            f"  auto_precision:\n    policy: replay\n    plan_path: {plan_path_text}\n")
  return ("quantize:\n  quant_type: nvfp4\n  backend: cache_dit\n  regional_quantize: false\n"
          f"  auto_precision: 'policy=replay+plan_path={plan_path_text}'\n")


def _cli_args(yaml_path):
  parser = get_base_args(parse=False)
  return maybe_postprocess_args(parser.parse_args(["--launch-config", str(yaml_path)]))


class _PathLike(os.PathLike):

  def __init__(self, path):
    self._path = str(path)

  def __fspath__(self):
    return self._path


@pytest.mark.parametrize("form", ["mapping", "string"])
def test_yaml_relative_plan_path_resolves_from_other_cwd(tmp_path, monkeypatch, allow_native, form):
  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  expected = str(_write_plan(cfg_dir / "plan.json").resolve())
  yaml_path = cfg_dir / f"launch_{form}.yaml"
  yaml_path.write_text(_yaml_text(form, "./plan.json"), encoding="utf-8")
  monkeypatch.chdir(other)

  launch = load_launch_config(str(yaml_path))
  assert launch.quantize["auto_precision"]["plan_path"] == expected
  assert load_auto_precision_plan(expected)["low_quant_type"] == "nvfp4"

  quantize_config = launch.cache_kwargs()["quantize_config"]
  assert quantize_config.get_auto_precision()["plan_path"] == expected
  assert quantize_config.get_auto_precision()["policy"] == "replay"

  args = _cli_args(yaml_path)
  cli_config = build_quantize_config(args)
  assert cli_config.get_auto_precision()["plan_path"] == expected


def test_yaml_plan_path_rebases_before_replay_exclude_inheritance(tmp_path, monkeypatch,
                                                                  allow_native):
  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  _write_plan(cfg_dir / "plan.json", excludes=["proj_out"])
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_yaml_text("mapping", "./plan.json"), encoding="utf-8")
  monkeypatch.chdir(other)

  launch = load_launch_config(str(yaml_path))
  config = launch.cache_kwargs()["quantize_config"]
  assert config.exclude_layers == ["proj_out"]
  cli_config = build_quantize_config(_cli_args(yaml_path))
  assert cli_config.exclude_layers == ["proj_out"]


def test_cwd_resolvable_plan_path_wins_over_yaml_dir(tmp_path, monkeypatch, allow_native):
  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  _write_plan(cfg_dir / "plan.json", excludes=["yaml_dir_marker"])
  _write_plan(other / "plan.json", excludes=["cwd_marker"])
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_yaml_text("mapping", "./plan.json"), encoding="utf-8")
  monkeypatch.chdir(other)

  launch = load_launch_config(str(yaml_path))
  stored = launch.quantize["auto_precision"]["plan_path"]
  assert stored == "./plan.json"
  assert os.path.abspath(stored) == str((other / "plan.json").resolve())
  assert load_auto_precision_plan(stored)["report"]["exclude_layers"] == ["cwd_marker"]
  assert launch.cache_kwargs()["quantize_config"].get_auto_precision()["plan_path"] == "./plan.json"


def test_absolute_plan_path_is_never_rewritten(tmp_path, monkeypatch, allow_native):
  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  absolute = str(_write_plan(tmp_path / "abs" / "plan.json").resolve())
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_yaml_text("mapping", absolute), encoding="utf-8")
  monkeypatch.chdir(other)

  launch = load_launch_config(str(yaml_path))
  assert launch.quantize["auto_precision"]["plan_path"] == absolute
  assert load_auto_precision_plan(absolute)["low_quant_type"] == "nvfp4"


def test_missing_plan_path_keeps_original_string(tmp_path, monkeypatch):
  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_yaml_text("mapping", "./gone.json"), encoding="utf-8")
  monkeypatch.chdir(other)

  launch = load_launch_config(str(yaml_path))
  stored = launch.quantize["auto_precision"]["plan_path"]
  assert stored == "./gone.json"
  with pytest.raises(FileNotFoundError):
    load_auto_precision_plan(stored)


def test_mapping_input_never_redirects_relative_plan_path(tmp_path, monkeypatch):
  other = tmp_path / "other"
  other.mkdir()
  _write_plan(other / "plan.json")
  monkeypatch.chdir(other)
  payload = {
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "replay",
        "plan_path": "./plan.json"
      },
    }
  }
  assert load_launch_config(payload).quantize["auto_precision"]["plan_path"] == "./plan.json"
  missing = {
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "replay",
        "plan_path": "../elsewhere/plan.json"
      },
    }
  }
  assert load_launch_config(
    missing).quantize["auto_precision"]["plan_path"] == "../elsewhere/plan.json"


def test_pathlike_yaml_input_supports_sibling_resolution(tmp_path, monkeypatch):
  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  expected = str(_write_plan(cfg_dir / "plan.json").resolve())
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_yaml_text("mapping", "./plan.json"), encoding="utf-8")
  monkeypatch.chdir(other)

  launch = load_launch_config(_PathLike(yaml_path))
  assert launch.quantize["auto_precision"]["plan_path"] == expected
  path_launch = load_launch_config(yaml_path)
  assert path_launch.quantize["auto_precision"]["plan_path"] == expected


def test_expanduser_plan_path_is_not_rebased(tmp_path, monkeypatch):
  home = tmp_path / "home"
  _write_plan(home / "plan.json")
  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_yaml_text("mapping", "~/plan.json"), encoding="utf-8")
  monkeypatch.setenv("HOME", str(home))
  monkeypatch.chdir(other)

  launch = load_launch_config(str(yaml_path))
  assert launch.quantize["auto_precision"]["plan_path"] == "~/plan.json"
  assert load_auto_precision_plan("~/plan.json")["low_quant_type"] == "nvfp4"


def test_cli_quantize_config_comma_and_plus_plan_paths_report_hint(capsys):
  comma_text = ("nvfp4,cache_dit,auto_precision=policy=replay+"
                "plan_path=/tmp/a,b/plan.json")
  with pytest.raises(argparse.ArgumentTypeError) as exc:
    parse_quantize_params(comma_text)
  message = str(exc.value)
  assert "Invalid --quantize-config entry" in message
  assert "Expected 'key=value' pairs" in message
  for marker in HINT_MARKERS:
    assert marker in message

  with pytest.raises(SystemExit):
    get_base_args(parse=False).parse_args(["--quantize-config", comma_text])
  assert "launch YAML mapping" in capsys.readouterr().err

  plus_text = ("nvfp4,cache_dit,auto_precision=policy=replay+"
               "plan_path=/tmp/a+b/plan.json")
  raw = parse_quantize_params(plus_text)
  with pytest.raises(ValueError) as exc2:
    resolve_param_pairs(raw, QUANTIZE_PARAM_SPECS, "--quantize-config")
  message2 = str(exc2.value)
  assert "expected 'key=value' in auto_precision" in message2
  assert "Invalid --quantize-config" in message2
  for marker in HINT_MARKERS:
    assert marker in message2

  with pytest.raises(argparse.ArgumentTypeError) as generic:
    parse_param_pairs("DBCache,oops", "--cache-config", "e.g.")
  assert "Expected 'key=value' pairs" in str(generic.value)
  assert "launch YAML mapping" not in str(generic.value)


def test_mapping_plan_path_with_comma_plus_equals_stays_intact(tmp_path, monkeypatch, allow_native):
  special_dir = tmp_path / "a+b, 1=2"
  _write_plan(special_dir / "plan.json")
  cfg_dir = tmp_path / "cfg"
  deep = tmp_path / "x" / "y"
  cfg_dir.mkdir()
  deep.mkdir(parents=True)
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_yaml_text("mapping", "../a+b, 1=2/plan.json"), encoding="utf-8")
  monkeypatch.chdir(deep)

  expected = str((special_dir / "plan.json").resolve())
  launch = load_launch_config(str(yaml_path))
  assert launch.quantize["auto_precision"]["plan_path"] == expected
  assert load_auto_precision_plan(expected)["low_quant_type"] == "nvfp4"
  assert launch.cache_kwargs()["quantize_config"].get_auto_precision()["plan_path"] == expected
  args = _cli_args(yaml_path)
  assert build_quantize_config(args).get_auto_precision()["plan_path"] == expected
