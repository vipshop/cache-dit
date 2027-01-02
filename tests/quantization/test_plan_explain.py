"""Tests for read-only native quantization plan explanations."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cache_dit.cli import quantize as cli_quantize
from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.plan_report import (
  REPORT_VERSION,
  SMALL_GEMM_THRESHOLD,
  explain_quantize_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFLICT_PATTERNS = {"attn": "float8_per_row", "ttn.": "float8_per_block"}


@pytest.fixture
def allow_native(monkeypatch):
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


class _Attn(nn.Module):

  def __init__(self, dim=16):
    super().__init__()
    self.to_q = nn.Linear(dim, dim, bias=True)
    self.to_k = nn.Linear(dim, dim, bias=False)
    self.to_v = nn.Linear(dim, dim, bias=False)
    self.to_out = nn.Linear(dim, dim, bias=False)
    self.to_q_extra = nn.Linear(dim, dim, bias=False)


class _MLP(nn.Module):

  def __init__(self, dim=16):
    super().__init__()
    self.gate = nn.Linear(dim, dim * 2, bias=False)
    self.up = nn.Linear(dim, dim * 2, bias=False)
    self.down = nn.Linear(dim * 2, dim, bias=False)


class _Block(nn.Module):

  def __init__(self, dim=16):
    super().__init__()
    self.attn = _Attn(dim)
    self.mlp = _MLP(dim)


class _ToyModel(nn.Module):

  def __init__(self, dim=16):
    super().__init__()
    self.modulation = nn.Linear(dim, dim)
    self.blocks = nn.ModuleList([_Block(dim), _Block(dim)])
    self.proj_in = nn.Linear(dim, dim)
    self.proj_out = nn.Linear(dim, dim)
    self.small = nn.Linear(32, 32)
    self.big = nn.Linear(1024, 1024, bias=False)
    self.fp32_layer = nn.Linear(dim, dim)

  def forward(self, hidden):
    hidden = self.proj_in(hidden)
    for block in self.blocks:
      hidden = block.attn.to_out(
        block.attn.to_q(hidden) + block.attn.to_k(hidden) + block.attn.to_v(hidden))
      hidden = block.mlp.down(block.mlp.up(block.mlp.gate(hidden)))
    return self.proj_out(hidden)


def _toy(dtype=torch.bfloat16):
  torch.manual_seed(0)
  model = _ToyModel().to(dtype)
  model.fp32_layer = model.fp32_layer.float()
  return model


def _snapshot_modules(module):
  return [(name, type(sub).__name__, id(sub)) for name, sub in module.named_modules()]


def _assert_read_only(before, module):
  assert _snapshot_modules(module) == before
  assert not hasattr(module, "_is_quantized")
  assert not hasattr(module, "_quantize_config")


def _check_bucket_invariant(report):
  for pattern, entry in report["patterns"].items():
    parts = (entry["matched_effective"] + entry["matched_but_excluded"] +
             entry["matched_but_filtered"] + entry["matched_but_overridden"] +
             entry["matched_but_unsupported"])
    assert entry["matched_total"] == parts, pattern
    assert entry["zero_match"] == (entry["matched_total"] == 0), pattern


def test_single_family_report_matches_production_selection_and_is_read_only(allow_native):
  from cache_dit.quantization.native_select import NATIVE_FP8_TYPES, select_native_targets

  model = _toy()
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="float8_per_row",
    regional_quantize=False,
    exclude_layers=["mod"],
    precision_plan={
      "attn.to_q": "float8_weight_only",
      "attn.to_q_extra": "float8_per_tensor",
      "@*.mlp.gate": "float8_per_block",
      "=.*proj_in": "float8_weight_only",
      "modulation": "float8_per_row",
      "no_such_layer": "float8_per_row",
    },
  )
  before = _snapshot_modules(model)
  weights_before = {name: param.detach().clone() for name, param in model.named_parameters()}
  report = explain_quantize_plan(model, config)
  json.dumps(report)
  _assert_read_only(before, model)
  for name, param in model.named_parameters():
    assert torch.equal(param, weights_before[name])

  assert report["report_version"] == REPORT_VERSION
  assert report["scope"] == "native"
  assert report["backend"] == "cache_dit"
  assert report["base_quant_type"] == "float8_per_row"
  _check_bucket_invariant(report)

  selection = select_native_targets(
    model,
    config,
    allowed_types=NATIVE_FP8_TYPES,
    label="cache-dit FP8",
    log_tag="FP8",
    resolve_conflicts=True,
  )
  actual_types = {}
  for target in selection.targets:
    actual_types.setdefault(target.quant_type, []).append(target.full_name)
  for qtype, entry in report["quantized_by_type"].items():
    assert entry["layers"] == actual_types.get(qtype, []), qtype
    assert entry["count"] == len(entry["layers"])
  assert report["total_linears"] == selection.num_linear
  assert report["quantized_layers_count"] == len(selection.targets)
  assert report["skipped_layers_count"] == len(selection.skipped_layers)
  assert report["skipped_layers"]["weight dtype torch.float32 != bfloat16"]["examples"] == [
    "fp32_layer"
  ]

  patterns = report["patterns"]
  assert patterns["attn.to_q"]["matched_total"] == 4
  assert patterns["attn.to_q"]["matched_effective"] == 2
  assert patterns["attn.to_q"]["matched_but_overridden"] == 2
  assert patterns["attn.to_q_extra"]["matched_effective"] == 2
  assert patterns["@*.mlp.gate"]["matched_effective"] == 2
  assert patterns["=.*proj_in"]["matched_effective"] == 1
  assert patterns["modulation"]["matched_total"] == 1
  assert patterns["modulation"]["matched_but_excluded"] == 1
  assert patterns["modulation"]["matched_effective"] == 0
  assert patterns["no_such_layer"]["matched_total"] == 0
  assert patterns["no_such_layer"]["zero_match"] is True
  assert report["zero_match_patterns"] == ["no_such_layer"]
  assert report["patterns_with_no_effect"] == ["modulation"]
  assert report["excluded_layers_count"] == 1

  compact = explain_quantize_plan(model, config, include_layers=False)
  assert all("layers" not in entry for entry in compact["quantized_by_type"].values())
  assert compact["quantized_layers_count"] == report["quantized_layers_count"]
  assert report["small_gemm_advisory"]["threshold"] == SMALL_GEMM_THRESHOLD
  assert report["small_gemm_advisory"]["advisory_only"] is True
  small_count = report["small_gemm_advisory"]["quantized_layers_below_threshold"]
  assert 0 < small_count <= report["quantized_layers_count"]
  assert report["quantized_by_type"]["float8_per_row"]["estimated_weight_bytes"] == (
    report["quantized_by_type"]["float8_per_row"]["weight_param_count"])


def test_pattern_buckets_with_filter_and_unsupported_reasons(allow_native):
  model = _toy()
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="float8_per_row",
    regional_quantize=False,
    exclude_layers=["mod"],
    filter_fn=lambda inner, name: "mlp.up" not in name,
    precision_plan={
      "mlp.up": "float8_weight_only",
      "attn.to_v": "float8_per_tensor",
      "fp32_layer": "float8_per_row",
      "attn.to_out": "float8_weight_only",
    },
  )
  report = explain_quantize_plan(model, config)
  _check_bucket_invariant(report)
  patterns = report["patterns"]
  assert patterns["mlp.up"]["matched_total"] == 2
  assert patterns["mlp.up"]["matched_but_filtered"] == 2
  assert patterns["mlp.up"]["matched_effective"] == 0
  assert patterns["fp32_layer"]["matched_but_unsupported"] == 1
  assert patterns["attn.to_v"]["matched_effective"] == 2
  assert report["filter_rejected_count"] == 2
  assert report["skipped_layers"]["weight dtype torch.float32 != bfloat16"]["count"] == 1
  assert "mlp.up" in report["patterns_with_no_effect"]
  assert report["patterns_with_no_effect"].count("fp32_layer") == 1


def test_mixed_scope_explain_on_cpu_reports_types_and_errors(allow_native):
  model = _toy()
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=["mod"],
    precision_plan={
      "attn.to_q": "float8_per_row",
      "nonexistent_pat": "float8_per_block",
    },
  )
  report = explain_quantize_plan(model, config)
  json.dumps(report)
  assert report["scope"] == "mixed"
  _check_bucket_invariant(report)
  assert report["zero_match_patterns"] == ["nonexistent_pat"]
  assert report["patterns"]["attn.to_q"]["matched_effective"] == 4
  assert report["quantized_by_type"]["float8_per_row"]["layers"] == [
    "blocks.0.attn.to_q", "blocks.0.attn.to_q_extra", "blocks.1.attn.to_q",
    "blocks.1.attn.to_q_extra"
  ]
  assert report["hardware_notes"]["native_families"] == ["fp8", "nvfp4"]
  assert report["hardware_notes"]["requirement"].startswith("native FP8 requires")
  assert report["quantize_errors"] == []
  assert report["small_gemm_advisory"]["quantized_layers_below_threshold"] < (
    report["quantized_layers_count"])


def test_mixed_scope_quantize_errors_without_raising(allow_native):
  excluded_model = _ToyModel().to(torch.bfloat16)
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=[""],
    precision_plan={"attn.to_q": "float8_per_row"},
  )
  report = explain_quantize_plan(excluded_model, config)
  assert report["quantized_layers_count"] == 0
  assert report["excluded_layers_count"] == report["total_linears"]
  assert any("did not select any quantizable layer" in error for error in report["quantize_errors"])

  unsupported = nn.Module()
  unsupported.q = nn.Linear(16, 16).float()
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=[],
    precision_plan={"q": "float8_per_row"},
  )
  report = explain_quantize_plan(unsupported, config)
  assert report["quantized_layers_count"] == 0
  assert any("no supported layer for quant_type 'float8_per_row'" in error
             for error in report["quantize_errors"])


def test_single_family_zero_selection_reports_quantize_error(allow_native):
  model = nn.Module()
  model.q = nn.Linear(16, 16).float()
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=[],
    precision_plan={"q": "nvfp4_weight_only"},
  )
  report = explain_quantize_plan(model, config)
  assert report["scope"] == "native"
  assert report["quantized_layers_count"] == 0
  assert report["skipped_layers_count"] == 1
  assert any("cache-dit NVFP4 did not quantize any linear layer" in error
             for error in report["quantize_errors"])


def test_invalid_and_conflicting_plans_fail_closed(allow_native):
  model = _toy()
  conflict = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    precision_plan=CONFLICT_PATTERNS,
  )
  with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
    explain_quantize_plan(model, conflict)

  unsupported_value = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    precision_plan={"attn.to_q": "int8_per_row"},
  )
  with pytest.raises(ValueError, match="precision_plan contains 'int8_per_row'"):
    explain_quantize_plan(model, unsupported_value)

  invalid_regex = QuantizeConfig(
    backend="cache_dit",
    quant_type="float8_per_row",
    regional_quantize=False,
    precision_plan={"=([": "float8_per_row"},
  )
  with pytest.raises(ValueError, match="Invalid precision_plan regex pattern"):
    explain_quantize_plan(model, invalid_regex)

  with_observer = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    observer={"enabled": True},
    precision_plan={"attn.to_q": "float8_per_row"},
  )
  with pytest.raises(ValueError, match="QuantizeObserver is not supported"):
    explain_quantize_plan(model, with_observer)


def test_unsupported_scopes_raise_not_implemented(allow_native):
  model = _toy()
  auto = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    auto_precision={
      "policy": "fixed_role",
      "high_quant_type": "bf16",
      "budget_ratio": 0.25
    },
  )
  with pytest.raises(NotImplementedError, match="auto_precision"):
    explain_quantize_plan(model, auto)

  torchao = QuantizeConfig(quant_type="float8_per_row", backend="torchao", regional_quantize=False)
  with pytest.raises(NotImplementedError, match="native cache_dit"):
    explain_quantize_plan(model, torchao)

  svdq = QuantizeConfig(
    quant_type="svdq_int4_r32_dq",
    backend="cache_dit",
    regional_quantize=False,
  )
  with pytest.raises(NotImplementedError, match="native FP8/NVFP4"):
    explain_quantize_plan(model, svdq)


def test_hardware_notes_on_cpu_do_not_fail(allow_native, monkeypatch):
  monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
  report = explain_quantize_plan(
    _toy(),
    QuantizeConfig(
      backend="cache_dit",
      quant_type="nvfp4",
      regional_quantize=False,
      precision_plan={"attn.to_q": "float8_per_row"},
    ),
  )
  notes = report["hardware_notes"]
  assert notes["cuda_available"] is False
  assert notes["device_capability"] is None
  assert notes["meets_device_gate"] is False
  assert "never enforces the device gate" in notes["note"]


def test_cli_flag_defaults_and_requires_quantize_config(allow_native):
  parser = get_base_args(parse=False)
  assert parser.parse_args([]).explain_quant_plan is False
  assert parser.parse_args(["--explain-quant-plan"]).explain_quant_plan is True
  with pytest.raises(ValueError, match="--explain-quant-plan requires --quantize-config"):
    maybe_postprocess_args(parser.parse_args(["--explain-quant-plan"]))

  args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config",
      "nvfp4,cache_dit,regional_quantize=false,precision_plan=attn.to_q:float8_per_row",
      "--explain-quant-plan",
    ]))
  assert args.explain_quant_plan is True
  assert args.quantize is True
  config = cli_quantize.build_quantize_config(args)
  assert config.precision_plan == {"attn.to_q": "float8_per_row"}

  with pytest.raises(ValueError, match="requires --quantize-config"):
    maybe_postprocess_args(
      parser.parse_args(
        ["--quantize-config", "text_encoder=float8_weight_only", "--explain-quant-plan"]))
  with pytest.raises(ValueError, match="native cache_dit FP8/NVFP4"):
    maybe_postprocess_args(
      parser.parse_args(["--quantize-config", "bitsandbytes_4bit", "--explain-quant-plan"]))


def test_cli_helper_writes_report_next_to_save_path(allow_native, tmp_path, monkeypatch):
  model = _toy()
  before = _snapshot_modules(model)
  pipe = SimpleNamespace(transformer=model)
  parser = get_base_args(parse=False)
  save_path = tmp_path / "run" / "out.png"
  args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config", "nvfp4,cache_dit,regional_quantize=false,"
      "precision_plan=attn.to_q:float8_per_row+missing_pattern:float8_per_block",
      "--explain-quant-plan", "--save-path",
      str(save_path)
    ]))
  cli_quantize._maybe_explain_quant_plan(args, pipe)
  report_path = tmp_path / "run" / "quant_plan_report.json"
  assert report_path.is_file()
  report = json.loads(report_path.read_text(encoding="utf-8"))
  assert report["scope"] == "mixed"
  assert report["zero_match_patterns"] == ["missing_pattern"]
  assert report["quantized_by_type"]["float8_per_row"]["count"] == 4
  assert "blocks.0.attn.to_q_extra" in report["quantized_by_type"]["float8_per_row"]["layers"]
  _assert_read_only(before, model)

  off_args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config", "nvfp4,cache_dit,regional_quantize=false", "--save-path",
      str(tmp_path / "off" / "out.png")
    ]))
  cli_quantize._maybe_explain_quant_plan(off_args, pipe)
  assert not (tmp_path / "off").exists()

  with pytest.raises(ValueError, match="could not find a transformer"):
    cli_quantize._maybe_explain_quant_plan(args, SimpleNamespace())


def test_docs_and_help_document_explain_quant_plan():
  cli_md = (REPO_ROOT / "docs/user_guide/CLI.md").read_text(encoding="utf-8")
  assert "--explain-quant-plan" in cli_md
  assert "quant_plan_report.json" in cli_md
  quant_md = (REPO_ROOT / "docs/user_guide/QUANTIZATION.md").read_text(encoding="utf-8")
  assert "explain_quantize_plan" in quant_md
  assert "quant_plan_report.json" in quant_md
  options = (REPO_ROOT / ".agents/skills/cache-dit-generate-cli/references/options.md").read_text(
    encoding="utf-8")
  assert "--explain-quant-plan" in options
  assert "--explain-quant-plan" in get_base_args(parse=False).format_help()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native CUDA kernels")
def test_gpu_toy_prediction_matches_real_quantize_mixed_and_single():
  import cache_dit

  def build_module():
    torch.manual_seed(0)
    model = _ToyModel().to(device="cuda", dtype=torch.bfloat16)
    model.fp32_layer = nn.Linear(16, 16, device="cuda", dtype=torch.float32)
    model.big = nn.Linear(1024, 1024, bias=False, device="cuda", dtype=torch.bfloat16)
    return model

  mixed_config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=["mod"],
    filter_fn=lambda inner, name: "mlp.up" not in name,
    precision_plan={
      "attn.to_q": "float8_per_row",
      "attn.to_k": "float8_weight_only",
      "mlp.gate": "float8_per_block",
      "mlp.up": "float8_weight_only",
      "nonexistent_pat": "float8_per_block",
    },
  )
  model = build_module()
  predicted = explain_quantize_plan(model, mixed_config)
  assert predicted["patterns"]["mlp.up"]["matched_but_filtered"] == 2
  cache_dit.quantize(model, mixed_config)
  actual_fp8 = set(getattr(model, "_fp8_quantized_layers", ()))
  actual_fp4 = set(getattr(model, "_fp4_quantized_layers", ()))
  predicted_types = {
    name: qtype
    for qtype, entry in predicted["quantized_by_type"].items()
    for name in entry.get("layers", [])
  }
  predicted_fp8 = {n for n, t in predicted_types.items() if t.startswith("float8_")}
  predicted_fp4 = {n for n, t in predicted_types.items() if t.startswith("nvfp4")}
  assert actual_fp8 == predicted_fp8
  assert actual_fp4 == predicted_fp4
  expected_classes = {
    "float8_per_row": "QW8A8Linear",
    "float8_per_tensor": "QW8A8Linear",
    "float8_per_block": "QW8A8Linear",
    "float8_weight_only": "QW8A16Linear",
    "nvfp4": "NVFP4Linear",
    "nvfp4_weight_only": "NVFP4WeightOnlyLinear",
  }
  for name, qtype in predicted_types.items():
    assert type(model.get_submodule(name)).__name__ == expected_classes[qtype], name
  for unchanged in ("modulation", "fp32_layer", "blocks.0.mlp.up", "blocks.1.mlp.up"):
    assert type(model.get_submodule(unchanged)) is nn.Linear, unchanged

  single_fp8 = QuantizeConfig(
    backend="cache_dit",
    quant_type="float8_per_row",
    regional_quantize=False,
    exclude_layers=["mod"],
    precision_plan={"attn.to_k": "float8_weight_only"},
  )
  model = build_module()
  predicted = explain_quantize_plan(model, single_fp8)
  assert predicted["scope"] == "native"
  cache_dit.quantize(model, single_fp8)
  predicted_types = {
    name: qtype
    for qtype, entry in predicted["quantized_by_type"].items()
    for name in entry.get("layers", [])
  }
  assert set(getattr(model, "_fp8_quantized_layers", ())) == set(predicted_types)
  for name, qtype in predicted_types.items():
    assert type(model.get_submodule(name)).__name__ == expected_classes[qtype], name

  single_fp4 = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=["mod"],
    precision_plan={"attn.to_v": "nvfp4_weight_only"},
  )
  model = build_module()
  predicted = explain_quantize_plan(model, single_fp4)
  assert predicted["scope"] == "native"
  cache_dit.quantize(model, single_fp4)
  predicted_types = {
    name: qtype
    for qtype, entry in predicted["quantized_by_type"].items()
    for name in entry.get("layers", [])
  }
  assert set(getattr(model, "_fp4_quantized_layers", ())) == set(predicted_types)
  for name, qtype in predicted_types.items():
    assert type(model.get_submodule(name)).__name__ == expected_classes[qtype], name
  assert predicted["hardware_notes"]["meets_device_gate"] is True


def test_cli_helper_writes_report_only_on_rank_zero_atomically(allow_native, tmp_path, monkeypatch):
  model = _toy()
  pipe = SimpleNamespace(transformer=model)
  parser = get_base_args(parse=False)
  config_text = ("nvfp4,cache_dit,regional_quantize=false,"
                 "precision_plan=attn.to_q:float8_per_row")

  def args_for(path):
    return maybe_postprocess_args(
      parser.parse_args(
        ["--quantize-config", config_text, "--explain-quant-plan", "--save-path",
         str(path)]))

  monkeypatch.setenv("RANK", "1")
  monkeypatch.delenv("LOCAL_RANK", raising=False)
  non_zero = tmp_path / "rank1"
  cli_quantize._maybe_explain_quant_plan(args_for(non_zero / "out.png"), pipe)
  assert not non_zero.exists()

  monkeypatch.delenv("RANK", raising=False)
  monkeypatch.setenv("LOCAL_RANK", "1")
  local_non_zero = tmp_path / "local1"
  cli_quantize._maybe_explain_quant_plan(args_for(local_non_zero / "out.png"), pipe)
  assert not local_non_zero.exists()

  monkeypatch.setenv("RANK", "0")
  monkeypatch.delenv("LOCAL_RANK", raising=False)
  zero = tmp_path / "rank0"
  args = args_for(zero / "out.png")
  cli_quantize._maybe_explain_quant_plan(args, pipe)
  report_path = zero / "quant_plan_report.json"
  assert report_path.is_file()
  assert list(zero.iterdir()) == [report_path]
  assert json.loads(report_path.read_text(encoding="utf-8")) == explain_quantize_plan(
    model, cli_quantize.build_quantize_config(args))


def test_single_family_explain_uses_backend_label_for_missing_blocks_warning(
    allow_native, monkeypatch):
  import cache_dit.quantization.native_select as native_select

  warnings = []
  monkeypatch.setattr(
    native_select, "logger",
    SimpleNamespace(
      warning=lambda message, *args: warnings.append(message % args if args else message)))
  model = _toy()
  assert not getattr(model, "_repeated_blocks", None)
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="float8_per_row",
    regional_quantize=True,
    precision_plan={"attn.to_q": "float8_weight_only"},
  )
  report = explain_quantize_plan(model, config)
  assert report["scope"] == "native"
  assert report["quantized_by_type"]["float8_per_row"]["count"] > 0
  assert warnings
  assert all("mixed precision" not in warning for warning in warnings), warnings
  assert any("cache-dit FP8" in warning for warning in warnings), warnings


def test_cli_explain_rejects_auto_precision_and_non_native_early(allow_native):
  parser = get_base_args(parse=False)

  def resolve(config):
    return maybe_postprocess_args(
      parser.parse_args(["--quantize-config", config, "--explain-quant-plan"]))

  cases = (
    ("nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=bf16+budget_ratio=0.25",
     "does not support auto_precision"),
    ("float8_per_row,backend=torchao", "native cache_dit FP8/NVFP4"),
    ("svdq_int4_r32_dq", "native cache_dit FP8/NVFP4"),
    ("fp6_weight_only", "native cache_dit FP8/NVFP4"),
    ("mxfp4_weight_only", "native cache_dit FP8/NVFP4"),
    ("w8a8_npu,backend=mindiesd", "native cache_dit FP8/NVFP4"),
  )
  for config, match in cases:
    with pytest.raises(ValueError, match=match):
      resolve(config)

  for config in (
      "nvfp4,cache_dit",
      "float8_per_row,backend=cache_dit",
      "nvfp4",
      "float8_per_row,cache_dit,precision_plan=attn.to_q:float8_weight_only",
  ):
    args = resolve(config)
    assert args.explain_quant_plan is True
    assert args.quantize is True


def _coverage_config(quant_type="float8_per_row", backend="cache_dit", **kwargs):
  from cache_dit.quantization import QuantizeConfig
  return QuantizeConfig(backend=backend, quant_type=quant_type, regional_quantize=False, **kwargs)


def _coverage_parser_args(cli_args, allow_native):
  from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
  parser = get_base_args(parse=False)
  return maybe_postprocess_args(parser.parse_args(cli_args))


def _coverage_native_toy(dim=16, quantized=4, skipped=0):
  from cache_dit.quantization.fp8.linear import QW8A8Linear
  model = nn.Module()
  model.big = nn.Linear(128, 128, bias=False)
  for i in range(quantized):
    model.add_module(f"q{i}", QW8A8Linear(dim, dim, mode="per_row", bias=False))
  for i in range(skipped):
    model.add_module(f"skip{i}", nn.Linear(dim, dim, bias=False))
  quantized_names = tuple(f"q{i}" for i in range(quantized))
  skipped_map = {f"skip{i}": "unsupported dtype" for i in range(skipped)}
  model._fp8_quantized_layers = quantized_names
  model._fp8_skipped_layers = skipped_map
  model._is_quantized = bool(quantized_names)
  config = _coverage_config()
  model._quantize_config = config
  return model, config


def _coverage_scan_manual(model):
  from cache_dit.quantization.fp8.linear import QW8A8Linear, QW8A16Linear
  from cache_dit.quantization.fp4.linear import NVFP4Linear, NVFP4WeightOnlyLinear
  linear_types = (nn.Linear, QW8A8Linear, QW8A16Linear, NVFP4Linear, NVFP4WeightOnlyLinear)
  names = [name for name, mod in model.named_modules() if isinstance(mod, linear_types)]
  quantized = [
    name for name, mod in model.named_modules()
    if isinstance(mod, linear_types) and not isinstance(mod, nn.Linear)
  ]
  total = sum(mod.in_features * mod.out_features for _, mod in model.named_modules()
              if isinstance(mod, linear_types))
  q_total = sum(mod.in_features * mod.out_features for _, mod in model.named_modules()
                if isinstance(mod, linear_types) and not isinstance(mod, nn.Linear))
  return names, quantized, total, q_total


def test_coverage_report_metrics_and_gate_use_param_coverage(allow_native, tmp_path):
  from cache_dit.quantization.coverage_report import build_transformer_coverage_report

  model, config = _coverage_native_toy(dim=16, quantized=4, skipped=0)
  report = build_transformer_coverage_report(model, config)
  assert report["scope"] == "transformer"
  assert report["component"] == "transformer"
  assert report["scanned_linears"] == 5
  assert report["quantized_linears"] == 4
  assert report["layer_coverage"] == pytest.approx(4 / 5)
  assert report["total_linear_weight_numel"] == 128 * 128 + 4 * 16 * 16
  assert report["quantized_linear_weight_numel"] == 4 * 16 * 16
  assert report["param_coverage"] == pytest.approx(1024 / 17408)
  assert report["by_quant_type"] == {"float8_per_row": 4}
  assert report["skipped"] == {}
  assert report["skipped_layers"] == 0
  assert report["excluded_layers"] == 1
  assert report["fallback"] is None
  assert report["coverage_details_complete"] is True
  assert report["gate"]["metric"] == "param_coverage"

  report_path = tmp_path / "diverging.json"
  args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--quant-coverage-report",
    str(report_path), "--quant-min-coverage", "0.5"
  ], allow_native)
  pipe = SimpleNamespace(transformer=model)
  from cache_dit.quantization.coverage_report import maybe_report_transformer_quant_coverage
  with pytest.raises(ValueError, match="min_param_coverage") as excinfo:
    maybe_report_transformer_quant_coverage(args, pipe)
  message = str(excinfo.value)
  assert "param_coverage=0.058824" in message
  assert "min_param_coverage=0.500000" in message
  assert "--quant-min-coverage gate failed" in message
  written = json.loads(report_path.read_text(encoding="utf-8"))
  gate = written["gate"]
  assert gate["metric"] == "param_coverage"
  assert gate["min_param_coverage"] == 0.5
  assert gate["enforced"] is True
  assert gate["passed"] is False
  assert gate["actual_param_coverage"] == pytest.approx(1024 / 17408)
  assert "param_coverage=" in gate["failure_reason"]
  # Layer coverage is high while the parameter-weighted coverage fails the gate.
  assert written["layer_coverage"] == pytest.approx(0.8)
  assert written["layer_coverage"] > 0.5


def test_coverage_report_counts_match_named_modules_for_single_families(allow_native):
  from cache_dit.quantization.coverage_report import build_transformer_coverage_report
  from cache_dit.quantization.fp4.linear import NVFP4Linear, NVFP4WeightOnlyLinear
  from cache_dit.quantization.fp8.linear import QW8A8Linear, QW8A16Linear

  fp8_model = nn.Module()
  fp8_model.big = nn.Linear(64, 64, bias=False)
  fp8_model.qrow = QW8A8Linear(16, 16, mode="per_row", bias=False)
  fp8_model.qblock = QW8A8Linear(16, 16, mode="per_block", bias=False)
  fp8_model.qwo = QW8A16Linear(16, 16, bias=False)
  fp8_model.skip1 = nn.Linear(16, 16, bias=False)
  fp8_model.excl = nn.Linear(16, 16, bias=False)
  fp8_model._is_quantized = True
  fp8_model._fp8_quantized_layers = ("qrow", "qblock", "qwo")
  fp8_model._fp8_skipped_layers = {"skip1": "unsupported dtype"}
  config = _coverage_config("float8_per_row")
  report = build_transformer_coverage_report(fp8_model, config)
  assert report["scanned_linears"] == 6
  assert report["quantized_linears"] == 3
  assert report["by_quant_type"] == {
    "float8_per_block": 1,
    "float8_per_row": 1,
    "float8_weight_only": 1,
  }
  assert report["skipped"] == {"unsupported dtype": 1}
  assert report["skipped_layers"] == 1
  assert report["excluded_layers"] == 2
  assert report["total_linear_weight_numel"] == 64 * 64 + 5 * 16 * 16
  assert report["quantized_linear_weight_numel"] == 3 * 16 * 16
  assert report["layer_coverage"] == pytest.approx(3 / 6)
  assert report["param_coverage"] == pytest.approx(768 / 5376)
  assert report["coverage_details_complete"] is True
  names, quantized, total, q_total = _coverage_scan_manual(fp8_model)
  assert len(names) == report["scanned_linears"] == 6
  assert total == report["total_linear_weight_numel"]
  assert q_total == report["quantized_linear_weight_numel"]
  assert set(quantized) == {"qrow", "qblock", "qwo"}

  fp4_model = nn.Module()
  fp4_model.big = nn.Linear(64, 64, bias=False)
  fp4_model.q4 = NVFP4Linear(16, 16, bias=False)
  fp4_model.q4wo = NVFP4WeightOnlyLinear(16, 16, bias=False)
  fp4_model.skip = nn.Linear(16, 16, bias=False)
  fp4_model._is_quantized = True
  fp4_model._fp4_quantized_layers = ("q4", "q4wo")
  fp4_model._fp4_skipped_layers = {"skip": "requires sm120"}
  config4 = _coverage_config("nvfp4")
  report4 = build_transformer_coverage_report(fp4_model, config4)
  assert report4["scanned_linears"] == 4
  assert report4["quantized_linears"] == 2
  assert report4["by_quant_type"] == {"nvfp4": 1, "nvfp4_weight_only": 1}
  assert report4["skipped"] == {"requires sm120": 1}
  assert report4["excluded_layers"] == 1
  assert report4["coverage_details_complete"] is True
  names4, quantized4, total4, q_total4 = _coverage_scan_manual(fp4_model)
  assert len(names4) == 4
  assert total4 == report4["total_linear_weight_numel"]
  assert q_total4 == report4["quantized_linear_weight_numel"]

  empty_model = nn.Module()
  empty_model.a = nn.Linear(16, 16, bias=False)
  empty_model.b = nn.Linear(16, 16, bias=False)
  empty_model._is_quantized = False
  empty_report = build_transformer_coverage_report(empty_model, _coverage_config())
  assert empty_report["scanned_linears"] == 2
  assert empty_report["quantized_linears"] == 0
  assert empty_report["layer_coverage"] == 0.0
  assert empty_report["param_coverage"] == 0.0
  assert empty_report["by_quant_type"] == {}
  assert empty_report["skipped"] == {}
  assert empty_report["excluded_layers"] == 2
  assert empty_report["coverage_details_complete"] is True


def test_coverage_report_mixed_precision_plan_metadata_survives_cleanup(allow_native):
  from cache_dit.quantization.coverage_report import build_transformer_coverage_report
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp8.linear import QW8A8Linear, QW8A16Linear
  from cache_dit.quantization.precision_plan import set_mixed_metadata

  model = nn.Module()
  model.qrow = QW8A8Linear(16, 16, mode="per_row", bias=False)
  model.qwo = QW8A16Linear(16, 16, bias=False)
  model.q4 = NVFP4Linear(16, 16, bias=False)
  model.plain = nn.Linear(16, 16, bias=False)
  model.skip8 = nn.Linear(16, 16, bias=False)
  model.skip4 = nn.Linear(16, 16, bias=False)
  config = _coverage_config("nvfp4", precision_plan={"qrow": "float8_per_row"})
  set_mixed_metadata(model, config, ["qrow", "qwo"], {"skip8": "unsupported dtype"}, ["q4"],
                     {"skip4": "weight dtype"})
  assert getattr(model, "_is_quantized") is True
  report = build_transformer_coverage_report(model, config)
  assert report["scanned_linears"] == 6
  assert report["quantized_linears"] == 3
  assert report["by_quant_type"] == {
    "float8_per_row": 1,
    "float8_weight_only": 1,
    "nvfp4": 1,
  }
  assert report["skipped"] == {"unsupported dtype": 1, "weight dtype": 1}
  assert report["skipped_layers"] == 2
  assert report["excluded_layers"] == 1
  assert report["total_linear_weight_numel"] == 6 * 16 * 16
  assert report["quantized_linear_weight_numel"] == 3 * 16 * 16
  assert report["layer_coverage"] == pytest.approx(0.5)
  assert report["param_coverage"] == pytest.approx(0.5)
  assert report["coverage_details_complete"] is True
  names, quantized, total, q_total = _coverage_scan_manual(model)
  assert len(names) == 6 and total == 6 * 16 * 16 and q_total == 3 * 16 * 16
  assert set(quantized) == {"qrow", "qwo", "q4"}

  # When one family has no layers its stale list attribute is removed; the fp4 list and module
  # classes must still report the quantized layers instead of zero.
  model2 = nn.Module()
  model2.q4 = NVFP4Linear(16, 16, bias=False)
  model2.plain = nn.Linear(16, 16, bias=False)
  config2 = _coverage_config("nvfp4")
  set_mixed_metadata(model2, config2, [], {}, ["q4"], {})
  assert not hasattr(model2, "_fp8_quantized_layers")
  report2 = build_transformer_coverage_report(model2, config2)
  assert report2["quantized_linears"] == 1
  assert report2["by_quant_type"] == {"nvfp4": 1}
  assert report2["layer_coverage"] == pytest.approx(0.5)
  assert report2["coverage_details_complete"] is True


def test_coverage_report_incomplete_backend_marks_null(allow_native):
  from cache_dit.quantization.coverage_report import build_transformer_coverage_report

  class _FakeTorchAOWeight:
    __module__ = "torchao.quantization"

    def dequantize(self):
      return self

  class _FakeTorchAOLinear(nn.Module):

    def __init__(self, in_features=16, out_features=16):
      super().__init__()
      self.in_features = in_features
      self.out_features = out_features
      self.weight = _FakeTorchAOWeight()

  model = nn.Module()
  model.ao = _FakeTorchAOLinear()
  model.ao_fb = _FakeTorchAOLinear()
  model.u = nn.Linear(16, 16, bias=False)
  model._torchao_tp_rowwise_fallback_layers = ("ao_fb", )
  config = _coverage_config("float8_per_row", backend="torchao")
  report = build_transformer_coverage_report(model, config)
  assert report["backend"] == "torchao"
  assert report["scanned_linears"] == 3
  assert report["quantized_linears"] == 2
  assert report["by_quant_type"] == {"float8_per_row": 1, "float8_per_tensor": 1}
  assert report["fallback"] == {
    "count": 1,
    "layers": ["ao_fb"],
    "quant_type": "float8_per_tensor",
  }
  assert report["skipped"] is None
  assert report["skipped_layers"] is None
  assert report["excluded_layers"] is None
  assert report["coverage_details_complete"] is False
  assert report["param_coverage"] == pytest.approx(2 / 3)

  config_plan = _coverage_config("float8_per_row",
                                 backend="torchao",
                                 precision_plan={"ao": "float8_per_tensor"})
  report_plan = build_transformer_coverage_report(model, config_plan)
  assert report_plan["by_quant_type"] is None
  assert report_plan["fallback"] is None
  assert report_plan["coverage_details_complete"] is False

  class SVDQMockLinear(nn.Module):

    def __init__(self):
      super().__init__()
      self.in_features = 16
      self.out_features = 16
      self.qweight = torch.empty(1)

  svdq_model = nn.Module()
  svdq_model.q = SVDQMockLinear()
  svdq_model.u = nn.Linear(16, 16, bias=False)
  svdq_report = build_transformer_coverage_report(svdq_model, _coverage_config())
  assert svdq_report["quantized_linears"] == 1
  assert svdq_report["by_quant_type"] is None
  assert svdq_report["skipped"] is None
  assert svdq_report["excluded_layers"] is None
  assert svdq_report["fallback"] is None
  assert svdq_report["coverage_details_complete"] is False


def test_coverage_report_cli_flags_validation_and_defaults(allow_native, monkeypatch):
  from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
  parser = get_base_args(parse=False)
  defaults = parser.parse_args([])
  assert defaults.quant_coverage_report is None
  assert defaults.quant_min_coverage is None
  help_text = parser.format_help()
  assert "--quant-coverage-report" in help_text
  assert "--quant-min-coverage" in help_text
  assert "param_coverage" in help_text
  assert "quant_coverage_report.json" in help_text

  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config", "float8_per_row,backend=cache_dit", "--quant-coverage-report"]))
  assert args.quant_coverage_report is True
  args = maybe_postprocess_args(
    parser.parse_args([
      "--quantize-config", "float8_per_row,backend=cache_dit", "--quant-coverage-report", "cov.json"
    ]))
  assert args.quant_coverage_report == "cov.json"
  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config", "float8_per_row,backend=cache_dit", "--quant-min-coverage", "0.5"]))
  assert args.quant_min_coverage == 0.5
  assert args.quant_coverage_report is True

  for flag_args, pattern in (
    (["--quant-coverage-report"], "--quant-coverage-report requires --quantize-config"),
    (["--quant-min-coverage", "0.5"], "--quant-min-coverage requires --quantize-config"),
    (["--quantize-config", "text_encoder=float8_weight_only",
      "--quant-coverage-report"], "--quant-coverage-report requires --quantize-config"),
  ):
    with pytest.raises(ValueError, match=pattern):
      maybe_postprocess_args(parser.parse_args(flag_args))

  quant_args = ["--quantize-config", "float8_per_row,backend=cache_dit"]
  for bad in ("-0.1", "1.1", "nan", "inf", "-inf"):
    with pytest.raises(ValueError, match=r"must be a finite float in \[0, 1\]"):
      maybe_postprocess_args(parser.parse_args(quant_args + [f"--quant-min-coverage={bad}"]))
  for good in ("0", "0.5", "1"):
    good_args = maybe_postprocess_args(
      parser.parse_args(quant_args + ["--quant-min-coverage", good]))
    assert good_args.quant_min_coverage == float(good)

  with pytest.raises(ValueError, match="local single-process"):
    maybe_postprocess_args(
      parser.parse_args(quant_args + ["--quant-coverage-report", "--parallel-config", "ulysses=2"]))
  with pytest.raises(ValueError, match="Ray executor is not supported"):
    maybe_postprocess_args(
      parser.parse_args(quant_args + ["--quant-coverage-report", "--ray-device", "npu"]))
  monkeypatch.setenv("WORLD_SIZE", "2")
  with pytest.raises(ValueError, match="local single-process"):
    maybe_postprocess_args(parser.parse_args(quant_args + ["--quant-coverage-report"]))


def test_coverage_report_default_off_and_report_paths(allow_native, tmp_path, monkeypatch):
  from cache_dit.quantization.coverage_report import (
    build_transformer_coverage_report,
    maybe_report_transformer_quant_coverage,
  )
  model, config = _coverage_native_toy(dim=16, quantized=2, skipped=1)
  pipe = SimpleNamespace(transformer=model)

  off_args = SimpleNamespace(quant_coverage_report=None,
                             quant_min_coverage=None,
                             save_path=str(tmp_path / "off" / "out.png"))
  maybe_report_transformer_quant_coverage(off_args, pipe)
  assert list(tmp_path.iterdir()) == []

  default_args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--quant-coverage-report", "--save-path",
    str(tmp_path / "run" / "out.png")
  ], allow_native)
  maybe_report_transformer_quant_coverage(default_args, pipe)
  report_path = tmp_path / "run" / "quant_coverage_report.json"
  assert report_path.is_file()
  assert sorted(path.name
                for path in (tmp_path / "run").iterdir()) == ["quant_coverage_report.json"]
  assert not (tmp_path / "run" / "quant_plan_report.json").exists()
  written = json.loads(report_path.read_text(encoding="utf-8"))
  expected = build_transformer_coverage_report(model, config)
  assert {
    key: value
    for key, value in written.items() if key != "gate"
  } == {
    key: value
    for key, value in expected.items() if key != "gate"
  }
  assert written["gate"]["enforced"] is False
  assert written["gate"]["passed"] is None
  assert written["gate"]["metric"] == "param_coverage"

  explicit_args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--quant-coverage-report",
    str(tmp_path / "custom" / "nested" / "cov.json"), "--save-path",
    str(tmp_path / "custom2" / "out.png")
  ], allow_native)
  maybe_report_transformer_quant_coverage(explicit_args, pipe)
  custom_path = tmp_path / "custom" / "nested" / "cov.json"
  assert custom_path.is_file()
  assert not (tmp_path / "custom2").exists()

  cwd = tmp_path / "cwd"
  cwd.mkdir()
  monkeypatch.chdir(cwd)
  cwd_args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--quant-coverage-report"
  ], allow_native)
  maybe_report_transformer_quant_coverage(cwd_args, pipe)
  assert (cwd / "quant_coverage_report.json").is_file()


def test_coverage_report_gate_failure_writes_report_and_raises(allow_native, tmp_path):
  from cache_dit.quantization.coverage_report import maybe_report_transformer_quant_coverage
  model, config = _coverage_native_toy(dim=16, quantized=4, skipped=1)
  pipe = SimpleNamespace(transformer=model)

  save_path = tmp_path / "arm" / "out.png"
  args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--quant-min-coverage", "0.5", "--save-path",
    str(save_path)
  ], allow_native)
  with pytest.raises(ValueError, match="--quant-min-coverage gate failed") as excinfo:
    maybe_report_transformer_quant_coverage(args, pipe)
  message = str(excinfo.value)
  assert "min_param_coverage=0.500000" in message
  assert "unsupported dtype=1" in message
  assert "excluded_layers=" in message
  report_path = tmp_path / "arm" / "quant_coverage_report.json"
  assert report_path.is_file()
  assert not save_path.exists()
  assert sorted(path.name
                for path in (tmp_path / "arm").iterdir()) == ["quant_coverage_report.json"]
  written = json.loads(report_path.read_text(encoding="utf-8"))
  assert written["gate"]["enforced"] is True
  assert written["gate"]["passed"] is False
  assert written["gate"]["min_param_coverage"] == 0.5
  assert written["gate"]["failure_reason"].count("unsupported dtype=1") == 1

  pass_args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--quant-min-coverage", "0.01", "--quant-coverage-report",
    str(tmp_path / "pass" / "cov.json")
  ], allow_native)
  maybe_report_transformer_quant_coverage(pass_args, pipe)
  passing = json.loads((tmp_path / "pass" / "cov.json").read_text(encoding="utf-8"))
  assert passing["gate"]["passed"] is True
  assert passing["gate"]["failure_reason"] is None
  assert passing["param_coverage"] >= 0.01

  empty = nn.Module()
  empty._quantize_config = config
  undefined_args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--quant-min-coverage", "0.1", "--quant-coverage-report",
    str(tmp_path / "undefined" / "cov.json")
  ], allow_native)
  with pytest.raises(ValueError, match="param_coverage is undefined") as excinfo:
    maybe_report_transformer_quant_coverage(undefined_args, SimpleNamespace(transformer=empty))
  assert "min_param_coverage=0.100000" in str(excinfo.value)
  undefined = json.loads((tmp_path / "undefined" / "cov.json").read_text(encoding="utf-8"))
  assert undefined["layer_coverage"] is None
  assert undefined["param_coverage"] is None
  assert undefined["gate"]["passed"] is False


def test_coverage_report_hook_runs_from_maybe_quantize_text_encoder(allow_native, tmp_path,
                                                                    monkeypatch):
  model, config = _coverage_native_toy(dim=16, quantized=2, skipped=1)
  pipe = SimpleNamespace(transformer=model)

  def _must_not_run(*_args, **_kwargs):
    raise AssertionError("maybe_quantize_transformer must not be called in the cache path")

  monkeypatch.setattr(cli_quantize, "maybe_quantize_transformer", _must_not_run)
  cache_args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--cache-config", "DBCache", "--quant-coverage-report",
    str(tmp_path / "cache" / "cov.json")
  ], allow_native)
  result = cli_quantize.maybe_quantize_text_encoder(cache_args, pipe)
  assert result is pipe
  assert (tmp_path / "cache" / "cov.json").is_file()

  off_args = _coverage_parser_args([
    "--quantize-config", "float8_per_row,backend=cache_dit,regional_quantize=false",
    "--cache-config", "DBCache"
  ], allow_native)
  cli_quantize.maybe_quantize_text_encoder(off_args, pipe)
  assert list(tmp_path.iterdir()) == [tmp_path / "cache"]

  def _must_not_quantize_te(*_args, **_kwargs):
    raise AssertionError("text encoder quantization must not run after a gate failure")

  monkeypatch.setattr(cli_quantize, "quantize_text_encoder", _must_not_quantize_te)
  fail_args = _coverage_parser_args([
    "--quantize-config",
    "float8_per_row,backend=cache_dit,regional_quantize=false,text_encoder=float8_weight_only",
    "--quant-min-coverage", "0.9", "--save-path",
    str(tmp_path / "fail" / "out.png")
  ], allow_native)
  with pytest.raises(ValueError, match="--quant-min-coverage gate failed"):
    cli_quantize.maybe_quantize_text_encoder(fail_args, pipe)
  assert not (tmp_path / "fail" / "out.png").exists()
  assert (tmp_path / "fail" / "quant_coverage_report.json").is_file()


def test_docs_and_help_document_quant_coverage_flags():
  cli_md = (REPO_ROOT / "docs/user_guide/CLI.md").read_text(encoding="utf-8")
  assert "--quant-coverage-report" in cli_md
  assert "--quant-min-coverage" in cli_md
  assert "param_coverage" in cli_md
  assert "quant_coverage_report.json" in cli_md
  quant_md = (REPO_ROOT / "docs/user_guide/QUANTIZATION.md").read_text(encoding="utf-8")
  assert "--quant-coverage-report" in quant_md
  assert "--quant-min-coverage" in quant_md
  assert "param_coverage" in quant_md
  assert "quant_coverage_report.json" in quant_md
  help_text = get_base_args(parse=False).format_help()
  assert "--quant-coverage-report" in help_text
  assert "--quant-min-coverage" in help_text
  assert "param_coverage" in help_text
