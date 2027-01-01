"""Regression tests for auto_precision CLI help, docs and streaming error messages."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from cache_dit.cli.entrypoint import get_base_args
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.streaming.runner import _validate_streaming_config

REPO_ROOT = Path(__file__).resolve().parents[2]
HELP_QUANTIZE_KEYS = (
  "quant_type",
  "backend",
  "exclude_layers",
  "regional_quantize",
  "per_tensor_fallback",
  "fp8_fused_mlp",
  "fp4_fused_mlp",
  "precision_plan",
  "observer",
  "fp4_kwargs",
  "auto_precision",
)
HELP_AUTO_PRECISION_PHRASES = (
  "fixed_role",
  "replay",
  "plan_path",
  "budget_ratio",
  "high_quant_type",
  "budget_scope",
  "Python-only",
  "--launch-config",
)


@pytest.fixture
def allow_native(monkeypatch):
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


def _module_help(module, *flags):
  env = dict(os.environ)
  env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ""
  return subprocess.run([sys.executable, "-m", module, *flags],
                        cwd=REPO_ROOT,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=180)


def _config(auto_precision):
  return QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=[],
    auto_precision=auto_precision,
  )


def test_generate_parser_help_documents_auto_precision_and_core_keys():
  help_text = get_base_args(parse=False).format_help()
  for key in HELP_QUANTIZE_KEYS:
    assert key in help_text, key
  for phrase in HELP_AUTO_PRECISION_PHRASES:
    assert phrase in help_text, phrase


def test_generate_help_subprocess_mentions_auto_precision():
  proc = _module_help("cache_dit.generate", "--help")
  assert proc.returncode == 0, proc.stderr
  assert "auto_precision" in proc.stdout
  for key in HELP_QUANTIZE_KEYS:
    assert key in proc.stdout, key
  for phrase in HELP_AUTO_PRECISION_PHRASES:
    assert phrase in proc.stdout, phrase


def test_convert_help_mentions_auto_precision_plan_and_quantize_config():
  proc = _module_help("cache_dit.convert", "--help")
  assert proc.returncode == 0, proc.stderr
  assert "--auto-precision-plan" in proc.stdout
  assert "--quantize-config" in proc.stdout


def test_streaming_replay_error_points_to_auto_precision_plan(allow_native):
  with pytest.raises(ValueError) as exc:
    _validate_streaming_config(_config({"policy": "replay", "plan_path": "plan.json"}))
  message = str(exc.value)
  assert "does not replay a plan from --quantize-config" in message
  assert "--auto-precision-plan" in message
  assert "--quantize-config" in message
  assert "does not run live auto_precision calibration" in message


@pytest.mark.parametrize("auto_precision", [
  {
    "policy": "fixed_role",
    "high_quant_type": "bf16",
    "budget_ratio": 0.25
  },
  {
    "high_quant_type": "bf16",
    "calibration_fn": lambda *_a, **_k: None
  },
])
def test_streaming_non_replay_error_guides_online_paths(allow_native, auto_precision):
  with pytest.raises(ValueError) as exc:
    _validate_streaming_config(_config(auto_precision))
  message = str(exc.value)
  assert "does not run live auto_precision calibration" in message
  assert "--auto-precision-plan" in message
  assert "non-streaming" in message


def test_converter_auto_precision_plan_requires_streaming(tmp_path, allow_native):
  from cache_dit.quantization import converter

  root = tmp_path / "model"
  root.mkdir()
  base = [str(root), "--save-dir", str(root), "--quantize-config", "nvfp4,cache_dit"]
  args = converter._get_args(base + ["--streaming", "--auto-precision-plan", "plan.json"])
  assert args.streaming is True
  assert args.auto_precision_plan == "plan.json"
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--auto-precision-plan", "plan.json"])


def test_streaming_auto_precision_plan_requires_quantize_config(tmp_path, capsys):
  from cache_dit.quantization import converter

  root = tmp_path / "model"
  root.mkdir()
  with pytest.raises(SystemExit):
    converter._get_args(
      [str(root), "--save-dir",
       str(root), "--streaming", "--auto-precision-plan", "plan.json"])
  assert "--quantize-config is required" in capsys.readouterr().err


def test_non_streaming_convert_accepts_auto_precision_fixed_role_and_replay(tmp_path, allow_native):
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.quantization import converter

  root = tmp_path / "model"
  out = tmp_path / "out"
  root.mkdir()
  out.mkdir()
  args = converter._get_args([
    str(root), "--save-dir",
    str(out), "--quantize-config",
    "nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=bf16+budget_ratio=0.25"
  ])
  config = build_quantize_config(args)
  assert config.get_auto_precision()["policy"] == "fixed_role"
  assert config.get_auto_precision()["high_quant_type"] == "bf16"
  assert config.get_auto_precision()["budget_ratio"] == 0.25

  plan_path = str(tmp_path / "plan.json")
  args = converter._get_args([
    str(root), "--save-dir",
    str(out), "--quantize-config",
    f"nvfp4,cache_dit,auto_precision=policy=replay+plan_path={plan_path}"
  ])
  replay = build_quantize_config(args).get_auto_precision()
  assert replay["policy"] == "replay"
  assert replay["plan_path"] == plan_path


def test_cli_md_documents_auto_precision_table_and_examples():
  cli_md = (REPO_ROOT / "docs/user_guide/CLI.md").read_text(encoding="utf-8")
  assert "| `auto_precision` |" in cli_md
  assert "auto_precision=policy=fixed_role" in cli_md
  assert "auto_precision=policy=replay+plan_path=" in cli_md
  assert "Python-only" in cli_md


def test_quantization_md_documents_overview_and_streaming_contract():
  quant_md = (REPO_ROOT / "docs/user_guide/QUANTIZATION.md").read_text(encoding="utf-8")
  overview = quant_md.splitlines()[42]
  assert "auto_precision" in overview
  normalized = " ".join(quant_md.split())
  assert "--auto-precision-plan" in quant_md
  assert "still requires `--quantize-config`" in normalized
  assert "not a streaming replay" in normalized
  assert "Non-streaming conversion" in normalized
  assert "structural `model.class`" in normalized


def test_worktree_skill_docs_list_auto_precision_and_keep_valid_frontmatter():
  options = (REPO_ROOT / ".agents/skills/cache-dit-generate-cli/references/options.md").read_text(
    encoding="utf-8")
  assert "| `auto_precision` |" in options
  skill_path = REPO_ROOT / ".agents/skills/cache-dit-generate-cli/SKILL.md"
  skill = skill_path.read_text(encoding="utf-8")
  assert "auto_precision" in skill
  assert skill.startswith("---\n")
  frontmatter = skill.split("---\n", 2)[1]
  metadata = yaml.safe_load(frontmatter)
  assert isinstance(metadata, dict) and metadata.get("name")


def test_auto_precision_docs_and_help_do_not_claim_single_gpu_only():
  cli_md = (REPO_ROOT / "docs/user_guide/CLI.md").read_text(encoding="utf-8")
  cli_row = next(line for line in cli_md.splitlines() if line.startswith("| `auto_precision` |"))
  assert "single gpu" not in cli_row.lower()
  assert "单卡" not in cli_row
  help_text = get_base_args(parse=False).format_help()
  assert "single gpu" not in help_text.lower()
  options = (REPO_ROOT / ".agents/skills/cache-dit-generate-cli/references/options.md").read_text(
    encoding="utf-8")
  options_row = next(line for line in options.splitlines()
                     if line.startswith("| `auto_precision` |"))
  assert "single gpu" not in options_row.lower()
  assert "单卡" not in options_row
