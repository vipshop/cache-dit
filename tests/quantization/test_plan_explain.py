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
