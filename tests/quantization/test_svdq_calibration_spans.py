"""Calibration-span sidecars: config contract, span math, producer and online consumption."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from torch import nn

import cache_dit
from cache_dit.config_specs import SVDQ_PARAM_SPECS, resolve_param_pairs
from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.config import _SVDQ_KWARGS_DEFAULTS
from cache_dit.quantization.svdquant.calibration_spans import (
  SVDQ_CALIBRATION_SPANS_MANIFEST,
  SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION,
  build_svdq_calibration_spans,
  calibration_spans_sha256,
  layer_span_geometry,
  load_svdq_calibration_span,
  load_svdq_calibration_spans_manifest,
  load_svdq_sidecar_spans,
  resolve_svdq_sidecar_spans,
  resolve_svdq_span_topology,
  sidecar_rank_file_name,
)
from cache_dit.quantization.svdquant.quantizer import (
  _compute_batch_activation_span,
  compute_svdq_activation_span,
)
from cache_dit.quantization.svdquant.wNaN import collect_svdq_activation_spans

PTQ_FAMILIES = (
  "svdq_int4_r32",
  "svdq_nvfp4_r32",
  "svdq_fp8_r32",
  "svdq_w4a8_r32",
  "svdq_w6a6_r32",
  "svdq_w1a4_r32",
  "svdq_w2a4_r32",
  "svdq_w3a4_r32",
)
# Families whose legacy contract already allowed `serialize_to=None` with `calibrate_fn`.
NO_PERSISTENCE_FAMILIES = ("svdq_fp8_r32", "svdq_w1a4_r32", "svdq_w2a4_r32", "svdq_w3a4_r32")
PERSISTENCE_FAMILIES = ("svdq_int4_r32", "svdq_nvfp4_r32", "svdq_w4a8_r32", "svdq_w6a6_r32")
WIDTH = 256


class _Block(nn.Module):

  def __init__(self):
    super().__init__()
    self.to_q = nn.Linear(WIDTH, WIDTH, bias=True)
    self.to_k = nn.Linear(WIDTH, WIDTH, bias=False)

  def forward(self, x):
    return self.to_k(torch.relu(self.to_q(x)))


class _Model(nn.Module):

  def __init__(self):
    super().__init__()
    self.blocks = nn.ModuleList([_Block(), _Block()])

  def forward(self, x):
    for block in self.blocks:
      x = block(x)
    return x


def _model(seed: int = 0) -> _Model:
  torch.manual_seed(seed)
  return _Model().to(torch.bfloat16).eval()


def _calibration_batches():
  generator = torch.Generator().manual_seed(17)
  return [torch.randn(2, 6, WIDTH, generator=generator, dtype=torch.bfloat16) for _ in range(2)]


def _calibrate(model=None, **kwargs):
  with torch.no_grad():
    for batch in _calibration_batches():
      model(batch)


def _producer_config(quant_type: str, tmp_path: Path) -> QuantizeConfig:
  return QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=_calibrate,
    serialize_to=str(tmp_path / f"{quant_type}-producer"),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )


def _sidecar(tmp_path: Path, quant_type: str = "svdq_w2a4_r32") -> tuple[Path, dict]:
  model = _model()
  config = _producer_config(quant_type, tmp_path)
  sidecar_dir = tmp_path / f"{quant_type}-sidecar"
  summary = build_svdq_calibration_spans(model, config, _calibrate, str(sidecar_dir))
  return sidecar_dir, summary


def _hook_config(quant_type: str, tmp_path: Path, name: str) -> QuantizeConfig:
  return QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=_calibrate,
    serialize_to=str(tmp_path / f"{name}-hook"),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )


def _sidecar_config(quant_type: str,
                    tmp_path: Path,
                    sidecar_dir: Path,
                    name: str,
                    *,
                    serialize_to: bool = True) -> QuantizeConfig:
  return QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=None,
    serialize_to=str(tmp_path / f"{name}-sidecar-ckpt") if serialize_to else None,
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={
      "quantize_device": "cpu",
      "calibration_spans_path": str(sidecar_dir),
    },
  )


# Config contract


def test_calibration_spans_path_is_one_svdq_kwarg_key() -> None:
  """The sidecar path is an `svdq_kwargs` key exposed on `--svdq-config`."""

  assert _SVDQ_KWARGS_DEFAULTS["calibration_spans_path"] is None
  assert "calibration_spans_path" in SVDQ_PARAM_SPECS
  parsed = resolve_param_pairs({"calibration_spans_path": "/a b/sidecar"}, SVDQ_PARAM_SPECS,
                               "--svdq-config")
  assert parsed == {"calibration_spans_path": "/a b/sidecar"}
  assert "calibration_spans_path" not in (
    "offload_quantized_layers_to_cpu, layerwise_offload, async_transfer, transfer_buckets, "
    "prefetch_limit, max_copy_streams, max_inflight_prefetch_bytes, persistent_buckets, "
    "persistent_bins, defer_move_to_execution_device")


@pytest.mark.parametrize("quant_type", PTQ_FAMILIES + ("svdq_w8a8_r32", "svdq_fp6_r32"))
def test_sidecar_supplies_the_calibration_source_for_every_family(quant_type: str,
                                                                  tmp_path: Path) -> None:
  """A sidecar lets every SVDQ PTQ family construct without `calibrate_fn` or `serialize_to`."""

  sidecar_dir, _summary = _sidecar(tmp_path)
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
  )
  assert config.calibrate_fn is None
  assert config.serialize_to is None
  assert config.get_svdq_kwargs()["calibration_spans_path"] == str(sidecar_dir)


@pytest.mark.parametrize("quant_type", PERSISTENCE_FAMILIES)
def test_persistence_families_keep_their_legacy_serialize_to_error(quant_type: str,
                                                                   tmp_path: Path) -> None:
  """Without a sidecar, the legacy `serialize_to` contract and its error string are unchanged."""

  with pytest.raises(ValueError, match="^serialize_to must be set for SVDQuant PTQ workflow.$"):
    QuantizeConfig(backend="cache_dit",
                   quant_type=quant_type,
                   calibrate_fn=_calibrate,
                   regional_quantize=False)
  config = QuantizeConfig(backend="cache_dit",
                          quant_type=quant_type,
                          calibrate_fn=_calibrate,
                          serialize_to=str(tmp_path / quant_type),
                          regional_quantize=False)
  assert config.serialize_to is not None


@pytest.mark.parametrize("quant_type", NO_PERSISTENCE_FAMILIES)
def test_hook_calibration_still_needs_no_serialize_to(quant_type: str) -> None:
  config = QuantizeConfig(backend="cache_dit",
                          quant_type=quant_type,
                          calibrate_fn=_calibrate,
                          regional_quantize=False)
  assert config.serialize_to is None


def test_calibration_source_is_mutually_exclusive(tmp_path: Path) -> None:
  """`calibrate_fn` and the sidecar path are two sources of the same data."""

  sidecar_dir, _summary = _sidecar(tmp_path)
  with pytest.raises(ValueError, match="mutually exclusive for SVDQuant PTQ"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="svdq_int4_r32",
                   calibrate_fn=_calibrate,
                   serialize_to=str(tmp_path / "out"),
                   svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
                   regional_quantize=False)


@pytest.mark.parametrize("quant_type", PTQ_FAMILIES)
def test_ptq_requires_one_calibration_source(quant_type: str) -> None:
  with pytest.raises(ValueError, match="build_svdq_calibration_spans"):
    QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False)


def test_dynamic_quantization_rejects_a_sidecar(tmp_path: Path) -> None:
  sidecar_dir, _summary = _sidecar(tmp_path)
  with pytest.raises(ValueError, match="only supported for SVDQuant PTQ"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="svdq_int4_r32_dq",
                   svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
                   regional_quantize=False)


def test_whitespace_only_sidecar_path_is_rejected() -> None:
  with pytest.raises(ValueError, match="non-empty sidecar directory path"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="svdq_fp8_r32",
                   svdq_kwargs={"calibration_spans_path": "   "},
                   regional_quantize=False)
  with pytest.raises(TypeError, match="must be a str or None"):
    QuantizeConfig(backend="cache_dit",
                   quant_type="svdq_fp8_r32",
                   svdq_kwargs={"calibration_spans_path": 3},
                   regional_quantize=False)


@pytest.mark.parametrize(
  "case, match",
  [("missing_dir", "is not an existing directory"), ("missing_manifest", "has no manifest.json"),
   ("bad_schema", "records schema_version")],
)
def test_bad_sidecar_fails_before_creating_any_directory(tmp_path: Path, monkeypatch, case: str,
                                                         match: str) -> None:
  """A rejected sidecar never reaches the `serialize_to` `os.makedirs` call."""

  sidecar_dir = tmp_path / "sidecar"
  if case != "missing_dir":
    sidecar_dir.mkdir()
  if case == "missing_manifest":
    pass
  elif case != "missing_dir":
    (sidecar_dir / SVDQ_CALIBRATION_SPANS_MANIFEST).write_text(
      json.dumps({"schema_version": SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION + 1}),
      encoding="utf-8",
    )
  created: list[str] = []
  real_makedirs = os.makedirs

  def spy(path, *args, **kwargs):
    created.append(str(path))
    return real_makedirs(path, *args, **kwargs)

  monkeypatch.setattr(os, "makedirs", spy)
  with pytest.raises(ValueError, match=match):
    QuantizeConfig(backend="cache_dit",
                   quant_type="svdq_int4_r32",
                   serialize_to=str(tmp_path / "checkpoint" / "svdq_int4_r32.safetensors"),
                   svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
                   regional_quantize=False)
  assert created == []


# Span arithmetic


def test_activation_span_helper_is_upcast_only() -> None:
  activations = torch.randn(4, 8, WIDTH, dtype=torch.bfloat16)
  span = compute_svdq_activation_span(activations)
  assert span.dtype == torch.float32
  assert span.shape == (WIDTH, )
  for dtype in (torch.bfloat16, torch.float16):
    with pytest.raises(ValueError, match="never rounds the observation"):
      compute_svdq_activation_span(activations, math_dtype=dtype)
  double = compute_svdq_activation_span(activations, math_dtype=torch.float64)
  assert double.dtype == torch.float64
  assert torch.equal(double.to(torch.float32), span)


@pytest.mark.parametrize("activation_dtype", (torch.bfloat16, torch.float16, torch.float32))
def test_span_helpers_and_the_hook_span_agree_bitwise(activation_dtype: torch.dtype) -> None:
  """The shared helper, the W4A4 accumulator and the hook collector agree exactly."""

  batches = [torch.randn(2, 5, WIDTH, dtype=activation_dtype) for _ in range(3)]
  helper_span = None
  accumulator_span = None
  for batch in batches:
    current = compute_svdq_activation_span(batch)
    helper_span = current if helper_span is None else torch.maximum(helper_span, current)
    row_span = _compute_batch_activation_span(batch.reshape(-1, WIDTH),
                                              device=torch.device("cpu"),
                                              torch_dtype=activation_dtype,
                                              math_dtype=torch.float32)
    accumulator_span = row_span if accumulator_span is None else torch.maximum(
      accumulator_span, row_span)
  assert torch.equal(helper_span, accumulator_span)

  class _Root(nn.Module):

    def __init__(self):
      super().__init__()
      self.proj = nn.Linear(WIDTH, WIDTH, bias=False, dtype=activation_dtype)

  root = _Root()

  def calibrate(module=None, **kwargs):
    with torch.no_grad():
      for batch in batches:
        module.proj(batch)

  hook_spans = collect_svdq_activation_spans(root, ["proj"], calibrate)
  # The hook reduces the raw activation in its own dtype, which the quantizers read as float32.
  assert torch.equal(hook_spans["proj"].to(torch.float32), helper_span)
  assert hook_spans["proj"].dtype == activation_dtype


# Producer, loader and corruption matrix


def test_sidecar_layout_and_manifest_schema(tmp_path: Path) -> None:
  sidecar_dir, summary = _sidecar(tmp_path, "svdq_nvfp4_r32")
  manifest = json.loads((sidecar_dir / SVDQ_CALIBRATION_SPANS_MANIFEST).read_text("utf-8"))
  assert manifest["schema_version"] == SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION
  assert manifest["quant_type"] == "svdq_nvfp4_r32"
  assert manifest["canonical_quant_type"] == "svdq_nvfp4_r32"
  assert manifest["canonical_precision"] == "nvfp4"
  assert manifest["rank"] == 32
  assert manifest["smooth_strategy"] == "activation"
  assert manifest["calibrate_precision"] == "low"
  assert manifest["alpha"] == 0.5
  assert manifest["tp_path"] == "none"
  assert manifest["tp_size"] == 1
  assert manifest["tp_group_ranks"] == [0]
  assert manifest["unobserved_layers"] == []
  # The calibration dtypes the online CPU accumulator resolves for the W4A4 family.
  assert manifest["math_dtype"] == "torch.float16"
  assert manifest["torch_dtype"] == "torch.float16"
  assert sorted(
    manifest["layers"]) == ["blocks.0.to_k", "blocks.0.to_q", "blocks.1.to_k", "blocks.1.to_q"]
  entry = manifest["layers"]["blocks.0.to_q"]
  assert entry["serialize_prefix"] == "blocks.0.to_q"
  assert entry["span_width_kind"] == "local"
  assert entry["full_in_features"] == WIDTH
  assert set(entry["ranks"]) == {"0"}
  rank_entry = entry["ranks"]["0"]
  assert rank_entry["span_numel"] == WIDTH
  assert rank_entry["local_in_features"] == WIDTH
  assert rank_entry["span_dtype"] == "torch.float16"
  assert len(rank_entry["sha256"]) == 64
  assert set(manifest["rank_files"]) == {"0"}
  assert (sidecar_dir / sidecar_rank_file_name(0)).is_file()
  assert manifest["rank_files"]["0"] == __import__("hashlib").sha256(
    (sidecar_dir / sidecar_rank_file_name(0)).read_bytes()).hexdigest()
  assert summary["sidecar_digest"] == calibration_spans_sha256(str(sidecar_dir))
  assert summary["tp_path"] == "none"
  assert summary["producer_peak_rss_bytes"] is not None


def test_root_layer_is_serialized_under_the_root_prefix(tmp_path: Path) -> None:
  """A root `nn.Linear` candidate keeps its `__root__` checkpoint key in the sidecar."""

  root = nn.Linear(WIDTH, WIDTH, bias=False, dtype=torch.bfloat16)

  def root_calibrate(model=None, **kwargs):
    model(torch.randn(1, 4, WIDTH, dtype=torch.bfloat16))

  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="svdq_w2a4_r32",
    calibrate_fn=root_calibrate,
    serialize_to=str(tmp_path / "root-producer"),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )
  summary = build_svdq_calibration_spans(
    root,
    config,
    None,
    str(tmp_path / "root-sidecar"),
  )
  manifest = load_svdq_calibration_spans_manifest(tmp_path / "root-sidecar")
  assert list(manifest["layers"]) == [""]
  assert manifest["layers"][""]["serialize_prefix"] == "__root__"
  assert sidecar_rank_file_name(0) in os.listdir(tmp_path / "root-sidecar")
  assert summary["layer_count"] == 1


def test_producer_records_unobserved_candidates(tmp_path: Path) -> None:
  model = _model()

  def only_first_block(model=None, **kwargs):
    with torch.no_grad():
      model.blocks[0](torch.randn(1, 4, WIDTH, dtype=torch.bfloat16))

  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="svdq_w2a4_r32",
    calibrate_fn=only_first_block,
    serialize_to=str(tmp_path / "partial-producer"),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )
  sidecar_dir = tmp_path / "partial"
  summary = build_svdq_calibration_spans(model, config, only_first_block, str(sidecar_dir))
  assert sorted(summary["unobserved_layers"]) == ["blocks.1.to_k", "blocks.1.to_q"]
  manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
  assert sorted(manifest["unobserved_layers"]) == ["blocks.1.to_k", "blocks.1.to_q"]
  assert "blocks.1.to_q" not in manifest["layers"]
  with pytest.raises(ValueError, match="lists layer 'blocks.1.to_q' as unobserved"):
    load_svdq_calibration_span(sidecar_dir, "blocks.1.to_q", expected_local_in_features=WIDTH)
  # The online consumer fails closed for the whole model instead of skipping an unobserved layer.
  runtime_model = _model()
  sidecar_config = _sidecar_config("svdq_w2a4_r32", tmp_path, sidecar_dir, "partial")
  with pytest.raises(ValueError, match="blocks.1.to_q"):
    resolve_svdq_sidecar_spans(runtime_model, sidecar_config, ["blocks.0.to_q", "blocks.1.to_q"])


def test_producer_rejects_a_config_that_already_consumes_a_sidecar(tmp_path: Path) -> None:
  sidecar_dir, _summary = _sidecar(tmp_path)
  config = _sidecar_config("svdq_w2a4_r32", tmp_path, sidecar_dir, "consumer")
  with pytest.raises(ValueError, match="must leave svdq_kwargs"):
    build_svdq_calibration_spans(_model(), config, _calibrate, str(tmp_path / "again"))
  with pytest.raises(ValueError, match="supports SVDQ PTQ"):
    build_svdq_calibration_spans(
      _model(),
      QuantizeConfig(backend="cache_dit", quant_type="svdq_w2a4_r32_dq", regional_quantize=False),
      _calibrate, str(tmp_path / "dq"))


def test_sidecar_roundtrip_then_corruption_fails_closed(tmp_path: Path) -> None:
  sidecar_dir, _summary = _sidecar(tmp_path)
  manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
  span = load_svdq_calibration_span(sidecar_dir,
                                    "blocks.0.to_q",
                                    tp_rank=0,
                                    expected_local_in_features=WIDTH,
                                    expected_full_in_features=WIDTH,
                                    expected_tp_size=1,
                                    expected_tp_group_ranks=[0])
  assert span.shape == (WIDTH, )
  assert span.dtype == torch.bfloat16
  loaded = load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)
  assert torch.equal(loaded["blocks.0.to_q"], span)

  with pytest.raises(ValueError, match="expects a local width"):
    load_svdq_calibration_span(sidecar_dir, "blocks.0.to_q", expected_local_in_features=WIDTH * 2)
  with pytest.raises(ValueError, match="tp_size"):
    load_svdq_calibration_span(sidecar_dir,
                               "blocks.0.to_q",
                               expected_local_in_features=WIDTH,
                               expected_tp_size=2)
  with pytest.raises(ValueError, match="tp_group_ranks"):
    load_svdq_calibration_span(sidecar_dir,
                               "blocks.0.to_q",
                               expected_local_in_features=WIDTH,
                               expected_tp_group_ranks=[1])
  with pytest.raises(ValueError, match="has no activation span for layer 'blocks.9.to_q'"):
    load_svdq_calibration_span(sidecar_dir, "blocks.9.to_q", expected_local_in_features=WIDTH)

  def rewrite(manifest_payload: dict) -> None:
    (sidecar_dir / SVDQ_CALIBRATION_SPANS_MANIFEST).write_text(
      json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

  # Rank file bytes tampered.
  rank_path = sidecar_dir / sidecar_rank_file_name(0)
  original_bytes = rank_path.read_bytes()
  tampered = dict(manifest)
  tampered["rank_files"] = {"0": "0" * 64}
  rewrite(tampered)
  with pytest.raises(ValueError, match="rank file"):
    load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)
  rank_path.write_bytes(original_bytes + b"\x00")
  rewrite(manifest)
  with pytest.raises(ValueError, match="has sha256"):
    load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)
  rank_path.write_bytes(original_bytes)

  # Stored span bytes tampered: the rank file digest rejects it first, and a tampered span whose
  # manifest file digest was updated too is rejected by the per-layer span digest.
  from safetensors.torch import save_file

  tensors = {key: value.clone() for key, value in loaded.items()}
  tensors["blocks.0.to_q"][0] = tensors["blocks.0.to_q"][0] + 1
  save_file({key: value.contiguous() for key, value in tensors.items()}, str(rank_path))
  with pytest.raises(ValueError, match="rank file"):
    load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)
  tampered = json.loads(json.dumps(manifest))
  tampered["rank_files"]["0"] = __import__("hashlib").sha256(rank_path.read_bytes()).hexdigest()
  rewrite(tampered)
  with pytest.raises(ValueError, match="blocks.0.to_q"):
    load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)
  rank_path.write_bytes(original_bytes)

  # Per-layer digest tampered in the manifest.
  tampered = json.loads(json.dumps(manifest))
  tampered["layers"]["blocks.0.to_q"]["ranks"]["0"]["sha256"] = "1" * 64
  rewrite(tampered)
  with pytest.raises(ValueError, match="sha256"):
    load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)

  # Recorded width no longer matches the stored span.
  tampered = json.loads(json.dumps(manifest))
  tampered["layers"]["blocks.0.to_q"]["ranks"]["0"]["span_numel"] = WIDTH // 2
  rewrite(tampered)
  with pytest.raises(ValueError, match="entries, but the manifest records"):
    load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)

  # Recorded dtype no longer matches.
  tampered = json.loads(json.dumps(manifest))
  tampered["layers"]["blocks.0.to_q"]["ranks"]["0"]["span_dtype"] = "torch.float32"
  rewrite(tampered)
  with pytest.raises(ValueError, match="dtype"):
    load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)

  # Topology fields tampered.
  tampered = json.loads(json.dumps(manifest))
  tampered["tp_path"] = "native"
  rewrite(tampered)
  with pytest.raises(ValueError, match="tp_path"):
    resolve_svdq_sidecar_spans(_model(),
                               _sidecar_config("svdq_w2a4_r32", tmp_path, sidecar_dir, "tp-path"),
                               ["blocks.0.to_q"])
  tampered = json.loads(json.dumps(manifest))
  tampered["tp_path"] = "mesh"
  rewrite(tampered)
  with pytest.raises(ValueError, match="tp_path"):
    load_svdq_calibration_spans_manifest(sidecar_dir)
  tampered = json.loads(json.dumps(manifest))
  tampered["tp_size"] = 2
  rewrite(tampered)
  with pytest.raises(ValueError, match="tp_size"):
    load_svdq_calibration_spans_manifest(sidecar_dir)
  tampered = json.loads(json.dumps(manifest))
  tampered["tp_group_ranks"] = [0, 1]
  rewrite(tampered)
  with pytest.raises(ValueError, match="tp_group_ranks"):
    load_svdq_calibration_spans_manifest(sidecar_dir)
  tampered = json.loads(json.dumps(manifest))
  tampered["rank_files"] = {"0": manifest["rank_files"]["0"], "1": "2" * 64}
  rewrite(tampered)
  with pytest.raises(ValueError, match="rank_files"):
    load_svdq_calibration_spans_manifest(sidecar_dir)
  tampered = json.loads(json.dumps(manifest))
  tampered["schema_version"] = 2
  rewrite(tampered)
  with pytest.raises(ValueError, match="schema_version"):
    load_svdq_calibration_spans_manifest(sidecar_dir)

  # A global-width span cannot serve a topology-free run.
  tampered = json.loads(json.dumps(manifest))
  tampered["layers"]["blocks.0.to_q"]["span_width_kind"] = "global"
  rewrite(tampered)
  config = _sidecar_config("svdq_w2a4_r32", tmp_path, sidecar_dir, "global-span")
  with pytest.raises(ValueError, match="global span"):
    resolve_svdq_sidecar_spans(_model(), config, ["blocks.0.to_q"])


# Online consumption


@pytest.mark.parametrize("quant_type", PTQ_FAMILIES)
def test_online_sidecar_ptq_matches_hook_calibration_bitwise(quant_type: str,
                                                             tmp_path: Path) -> None:
  """A sidecar run reproduces the `calibrate_fn` run tensor for tensor."""

  sidecar_dir, _summary = _sidecar(tmp_path, quant_type)
  hook_model = _model()
  sidecar_model = _model()
  hook_quantized = quantize(hook_model, _hook_config(quant_type, tmp_path, quant_type))
  sidecar_quantized = quantize(sidecar_model,
                               _sidecar_config(quant_type, tmp_path, sidecar_dir, quant_type))
  hook_state = hook_quantized.state_dict()
  sidecar_state = sidecar_quantized.state_dict()
  assert set(hook_state) == set(sidecar_state)
  for key, tensor in hook_state.items():
    assert torch.equal(tensor, sidecar_state[key]), key


@pytest.mark.parametrize("quant_type", PTQ_FAMILIES)
def test_online_sidecar_ptq_runs_no_forward_pass(quant_type: str, tmp_path: Path) -> None:
  """The sidecar path registers no hook and never touches the model forward."""

  sidecar_dir, _summary = _sidecar(tmp_path, quant_type)
  model = _model()
  forward_calls = []
  hook = model.register_forward_pre_hook(lambda *_args: forward_calls.append(1))
  try:
    quantize(model, _sidecar_config(quant_type, tmp_path, sidecar_dir, quant_type))
  finally:
    hook.remove()
  assert forward_calls == []


@pytest.mark.parametrize("quant_type", PTQ_FAMILIES)
def test_online_sidecar_ptq_can_stay_in_memory(quant_type: str, tmp_path: Path) -> None:
  """`serialize_to=None` writes nothing and still returns the quantized module for every family."""

  sidecar_dir, _summary = _sidecar(tmp_path, quant_type)
  model = _model()
  quantized = quantize(
    model, _sidecar_config(quant_type, tmp_path, sidecar_dir, quant_type, serialize_to=False))
  produced = [path for path in tmp_path.rglob(f"{quant_type}.safetensors")]
  assert produced == []
  assert quantized.blocks[0].to_q.__class__.__name__.startswith("SVDQ")


@pytest.mark.parametrize("quant_type", PERSISTENCE_FAMILIES)
def test_sidecar_checkpoint_loads_after_the_sidecar_is_gone(quant_type: str,
                                                            tmp_path: Path) -> None:
  """The checkpoint keeps the sidecar digest, never the sidecar path."""

  sidecar_dir, _summary = _sidecar(tmp_path, quant_type)
  model = _model()
  quantized = quantize(model, _sidecar_config(quant_type, tmp_path, sidecar_dir, quant_type))
  checkpoint_dir = tmp_path / f"{quant_type}-sidecar-ckpt"
  raw = (checkpoint_dir / "quant_config.json").read_bytes()
  assert str(sidecar_dir).encode() not in raw
  assert str(tmp_path).encode() not in raw
  snapshot = json.loads(raw.decode("utf-8"))
  assert "calibration_spans_path" not in snapshot["svdq_kwargs"]
  assert snapshot["calibration_spans_sha256"] == calibration_spans_sha256(str(sidecar_dir))

  from safetensors import safe_open

  with safe_open(str(checkpoint_dir / f"{quant_type}.safetensors"), framework="pt") as handle:
    metadata = json.loads(handle.metadata()["cache_dit_svdq_ptq"])
  assert "calibration_spans_path" not in metadata["svdq_kwargs"]
  assert metadata["calibration_spans_sha256"] == calibration_spans_sha256(str(sidecar_dir))

  import shutil

  shutil.rmtree(sidecar_dir)
  fresh = _model()
  restored = cache_dit.load(fresh, str(checkpoint_dir))
  restored_state = restored.state_dict()
  for key, tensor in quantized.state_dict().items():
    assert torch.equal(tensor, restored_state[key]), key


def test_w4a4_ptq_without_a_serialization_target_stays_in_memory(tmp_path: Path) -> None:
  """The W4A4 save branch is skipped when the run has no serialization target."""

  model = _model()
  config = _hook_config("svdq_int4_r32", tmp_path, "guard")
  # Config validation still asks for a serialization target without a sidecar, so clear it after
  # construction to exercise the save branch itself.
  config.serialize_to = None
  quantized = quantize(model, config)
  assert quantized.blocks[0].to_q.__class__.__name__ == "SVDQW4A4Linear"
  assert list(tmp_path.glob("**/*.safetensors")) == []


def test_sidecar_alias_spellings_are_interchangeable(tmp_path: Path) -> None:
  """A sidecar built with `w8a8` feeds a `fp8` run at the same rank and the other way round."""

  sidecar_dir, _summary = _sidecar(tmp_path, "svdq_w8a8_r32")
  manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
  assert manifest["canonical_quant_type"] == "svdq_fp8_r32"
  assert manifest["canonical_precision"] == "fp8"
  fp8_model = _model()
  fp8_hook = quantize(fp8_model, _hook_config("svdq_fp8_r32", tmp_path, "fp8-hook"))
  fp8_sidecar = quantize(_model(),
                         _sidecar_config("svdq_fp8_r32", tmp_path, sidecar_dir, "fp8-sidecar"))
  for key, tensor in fp8_hook.state_dict().items():
    assert torch.equal(tensor, fp8_sidecar.state_dict()[key]), key
  with pytest.raises(ValueError, match="svdq_fp8_r64"):
    resolve_svdq_sidecar_spans(
      _model(),
      QuantizeConfig(backend="cache_dit",
                     quant_type="svdq_fp8_r64",
                     svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
                     regional_quantize=False), ["blocks.0.to_q"])
  with pytest.raises(ValueError, match="canonical_precision|canonical_quant_type"):
    resolve_svdq_sidecar_spans(
      _model(),
      QuantizeConfig(backend="cache_dit",
                     quant_type="svdq_w2a4_r32",
                     svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
                     regional_quantize=False), ["blocks.0.to_q"])


def test_sidecar_provenance_must_match_the_consuming_run(tmp_path: Path) -> None:
  sidecar_dir, _summary = _sidecar(tmp_path, "svdq_w2a4_r32")
  model = _model()
  base = dict(backend="cache_dit",
              quant_type="svdq_w2a4_r32",
              svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
              regional_quantize=False)
  with pytest.raises(ValueError, match="calibrate_precision"):
    resolve_svdq_sidecar_spans(
      model,
      QuantizeConfig(**{
        **base, "svdq_kwargs": {
          **base["svdq_kwargs"], "calibrate_precision": "high"
        }
      }), ["blocks.0.to_q"])
  manifest_path = sidecar_dir / SVDQ_CALIBRATION_SPANS_MANIFEST
  manifest = json.loads(manifest_path.read_text("utf-8"))
  tampered = json.loads(json.dumps(manifest))
  tampered["math_dtype"] = "torch.bfloat16"
  manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
  with pytest.raises(ValueError, match="math_dtype"):
    resolve_svdq_sidecar_spans(model, QuantizeConfig(**base), ["blocks.0.to_q"])
  tampered = json.loads(json.dumps(manifest))
  tampered["alpha"] = 0.25
  manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
  with pytest.raises(ValueError, match="alpha"):
    resolve_svdq_sidecar_spans(model, QuantizeConfig(**base), ["blocks.0.to_q"])
  tampered = json.loads(json.dumps(manifest))
  tampered["smooth_strategy"] = "identity"
  manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
  with pytest.raises(ValueError, match="smooth_strategy"):
    resolve_svdq_sidecar_spans(model, QuantizeConfig(**base), ["blocks.0.to_q"])
  tampered = json.loads(json.dumps(manifest))
  tampered["tp_group_ranks"] = [1]
  manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
  with pytest.raises(ValueError, match="tp_group_ranks"):
    resolve_svdq_sidecar_spans(model, QuantizeConfig(**base), ["blocks.0.to_q"])
  manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
  assert len(resolve_svdq_sidecar_spans(model, QuantizeConfig(**base), ["blocks.0.to_q"])) == 1


def test_topology_detection_of_a_plain_module(tmp_path: Path) -> None:
  model = _model()
  assert resolve_svdq_span_topology(model, ["blocks.0.to_q"]) == ("none", 1, [0])
  assert layer_span_geometry(model, "blocks.0.to_q") == (WIDTH, WIDTH)
  with pytest.raises(TypeError, match="neither a tensor-parallel wrapper nor an nn.Linear"):
    layer_span_geometry(nn.Module(), "")


# Fix-round dtype, per-rank geometry and callback contracts


@pytest.mark.parametrize("calibrate_precision", ("low", "medium", "high"))
def test_w4a4_sidecar_precision_stores_math_dtype_and_matches_hook_bitwise(
  calibrate_precision: str,
  tmp_path: Path,
) -> None:
  """W4A4 sidecars store spans in `math_dtype` (fp32 for medium/high) and load bitwise."""

  quant_type = "svdq_int4_r32"
  producer_kwargs = {"quantize_device": "cpu", "calibrate_precision": calibrate_precision}
  producer_config = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=_calibrate,
    serialize_to=str(tmp_path / f"producer-{calibrate_precision}"),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs=producer_kwargs,
  )
  sidecar_dir = tmp_path / f"sidecar-{calibrate_precision}"
  build_svdq_calibration_spans(_model(), producer_config, _calibrate, str(sidecar_dir))

  manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
  expected_span_dtype = "torch.float16" if calibrate_precision == "low" else "torch.float32"
  assert manifest["calibrate_precision"] == calibrate_precision
  assert manifest["math_dtype"] == expected_span_dtype
  for entry in manifest["layers"].values():
    assert entry["ranks"]["0"]["span_dtype"] == expected_span_dtype
  loaded = load_svdq_sidecar_spans(sidecar_dir, tp_rank=0)
  assert all(str(span.dtype) == expected_span_dtype for span in loaded.values())

  hook_config = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=_calibrate,
    serialize_to=str(tmp_path / f"hook-{calibrate_precision}"),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs=dict(producer_kwargs),
  )
  sidecar_config = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=None,
    serialize_to=None,
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={
      **producer_kwargs, "calibration_spans_path": str(sidecar_dir)
    },
  )
  hook_quantized = quantize(_model(), hook_config)
  sidecar_quantized = quantize(_model(), sidecar_config)
  assert set(hook_quantized.state_dict()) == set(sidecar_quantized.state_dict())
  for key, tensor in hook_quantized.state_dict().items():
    assert torch.equal(tensor, sidecar_quantized.state_dict()[key]), (calibrate_precision, key)


@pytest.mark.parametrize("activation_dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_non_w4a4_sidecar_records_and_validates_native_activation_dtype(
  activation_dtype: torch.dtype,
  tmp_path: Path,
) -> None:
  """Non-W4A4 sidecars record native activation dtype and validate consumer span resolution.

  Non-W4A4 SVDQ packers require BF16 source weights (they reject fp32/fp16 weights before
  quantizing), so full packed parity lives in the BF16 online test above; here we verify producer
  dtype provenance plus full consumer span resolution/verification on fp32/fp16/bf16 models.
  """

  quant_type = "svdq_fp8_r32"
  model = _model().to(activation_dtype)
  batches = [batch.to(activation_dtype) for batch in _calibration_batches()]

  def calibrate(module=None, **kwargs):
    with torch.no_grad():
      for batch in batches:
        module(batch)

  producer_config = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=calibrate,
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )
  sidecar_dir = tmp_path / f"sidecar-{activation_dtype}"
  build_svdq_calibration_spans(model, producer_config, calibrate, str(sidecar_dir))

  manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
  assert manifest["torch_dtype"] == str(activation_dtype)
  assert manifest["math_dtype"] == "torch.float32"
  for entry in manifest["layers"].values():
    assert entry["ranks"]["0"]["span_dtype"] == str(activation_dtype)

  candidate_names = list(model_candidate_names())
  consumer_config = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    svdq_kwargs={
      "quantize_device": "cpu",
      "calibration_spans_path": str(sidecar_dir)
    },
    regional_quantize=False,
    exclude_layers=[],
  )
  resolved = resolve_svdq_sidecar_spans(model, consumer_config, candidate_names)
  hook_spans = collect_svdq_activation_spans(model, candidate_names, calibrate)
  assert set(resolved) == set(hook_spans)
  for name in candidate_names:
    assert resolved[name].dtype == activation_dtype
    assert torch.equal(resolved[name], hook_spans[name])


def model_candidate_names() -> list[str]:
  return [f"blocks.{i}.{proj}" for i in range(2) for proj in ("to_q", "to_k")]


def test_bf16_sidecar_is_rejected_for_an_fp32_model_consumer(tmp_path: Path) -> None:
  """A bf16 sidecar must not be consumed by an fp32 model whose hook spans would be fp32."""

  from cache_dit.quantization.svdquant.calibration_spans import validate_svdq_sidecar_manifest

  sidecar_dir, _summary = _sidecar(tmp_path, "svdq_fp8_r32")
  sidecar_cfg = _sidecar_config("svdq_fp8_r32", tmp_path, sidecar_dir, "dtype-mismatch")
  fp32_model = _model().to(torch.float32)
  with pytest.raises(ValueError, match="dtype"):
    resolve_svdq_sidecar_spans(fp32_model, sidecar_cfg, model_candidate_names())

  manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
  consumer_cfg = QuantizeConfig(backend="cache_dit",
                                quant_type="svdq_fp8_r32",
                                svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
                                regional_quantize=False,
                                exclude_layers=[])
  with pytest.raises(ValueError, match="dtype"):
    validate_svdq_sidecar_manifest(manifest,
                                   consumer_cfg,
                                   tp_path="none",
                                   tp_size=1,
                                   tp_group_ranks=[0],
                                   module=fp32_model)
  # The same bf16 sidecar remains valid for its native bf16 model.
  assert len(resolve_svdq_sidecar_spans(_model(), sidecar_cfg, model_candidate_names())) == 4


def test_uneven_per_rank_sidecar_widths_come_from_each_rank_payload(tmp_path: Path) -> None:
  """`layers[layer]['ranks'][r]` uses rank r's widths/dtypes and passes per-rank preflight."""

  from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds
  from cache_dit.quantization.svdquant.calibration_spans import (
    _build_sidecar_layers,
    _write_rank_file,
    sidecar_manifest_digest,
    span_tensor_sha256,
  )
  import hashlib

  full_width = 100
  tp_size = 3
  widths = [int(local_chunk_bounds(full_width, tp_size, rank)[1]) for rank in range(tp_size)]
  assert widths == [34, 34, 32]
  layer_name = "blocks.0.to_out"
  sidecar_dir = tmp_path / "uneven-sidecar"
  sidecar_dir.mkdir()
  gathered = []
  rank_files = {}
  for rank in range(tp_size):
    span = (torch.arange(widths[rank], dtype=torch.float32) + float(rank)).to(torch.bfloat16)
    spans = {layer_name: span}
    _write_rank_file(sidecar_dir / sidecar_rank_file_name(rank), spans, rank, "native")
    rank_file = sidecar_dir / sidecar_rank_file_name(rank)
    file_digest = hashlib.sha256(rank_file.read_bytes()).hexdigest()
    rank_files[str(rank)] = file_digest
    gathered.append({
      "rank": rank,
      "rank_file": sidecar_rank_file_name(rank),
      "rank_file_sha256": file_digest,
      "layer_names": [layer_name],
      "layer_shapes": {
        layer_name: {
          "local_in_features": widths[rank],
          "span_numel": int(span.numel()),
          "span_dtype": str(span.dtype),
          "full_in_features": full_width,
        }
      },
      "layer_digests": {
        layer_name: span_tensor_sha256(span)
      },
    })

  layers = _build_sidecar_layers(gathered, {layer_name: "local"})
  for rank in range(tp_size):
    rank_entry = layers[layer_name]["ranks"][str(rank)]
    assert rank_entry["local_in_features"] == widths[rank]
    assert rank_entry["span_numel"] == widths[rank]

  manifest = {
    "schema_version": SVDQ_CALIBRATION_SPANS_SCHEMA_VERSION,
    "quant_type": "svdq_w2a4_r32",
    "canonical_quant_type": "svdq_w2a4_r32",
    "canonical_precision": "w2a4",
    "rank": 32,
    "smooth_strategy": "activation",
    "calibrate_precision": "low",
    "math_dtype": "torch.float32",
    "torch_dtype": "torch.bfloat16",
    "alpha": 0.5,
    "tp_path": "native",
    "tp_size": tp_size,
    "tp_group_ranks": [0, 1, 2],
    "source_fingerprint": "uneven-test",
    "layers": layers,
    "unobserved_layers": [],
    "producer_cache_dit_version": "test",
    "rank_files": rank_files,
  }
  (sidecar_dir / SVDQ_CALIBRATION_SPANS_MANIFEST).write_text(json.dumps(manifest, indent=2),
                                                             encoding="utf-8")
  consumer_cfg = QuantizeConfig(
    backend="cache_dit",
    quant_type="svdq_w2a4_r32",
    svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
    regional_quantize=False,
    exclude_layers=[],
  )
  from cache_dit.quantization.svdquant.calibration_spans import preflight_streaming_svdq_sidecar

  digests = set()
  for rank in range(tp_size):
    digests.add(
      preflight_streaming_svdq_sidecar(str(sidecar_dir),
                                       consumer_cfg,
                                       layers=[(layer_name, widths[rank], full_width)],
                                       tp_path="native",
                                       tp_size=tp_size,
                                       tp_group_ranks=[0, 1, 2],
                                       tp_rank=rank,
                                       device=torch.device("cpu")))
    with pytest.raises(ValueError, match="local_in_features"):
      preflight_streaming_svdq_sidecar(str(sidecar_dir),
                                       consumer_cfg,
                                       layers=[(layer_name, widths[rank] + 1, full_width)],
                                       tp_path="native",
                                       tp_size=tp_size,
                                       tp_group_ranks=[0, 1, 2],
                                       tp_rank=rank,
                                       device=torch.device("cpu"))
  assert digests == {sidecar_manifest_digest(manifest)}


def test_sidecar_producer_rejects_dp_tp_world_before_any_collective(monkeypatch,
                                                                    tmp_path: Path) -> None:
  """A world_size=4 / tp_size=2 mismatch fails locally before `_all_gather_object` or forward."""

  import torch.distributed as real_dist
  from cache_dit.quantization.svdquant import calibration_spans as cs

  gather_calls = []
  monkeypatch.setattr(real_dist, "is_initialized", lambda: True)
  monkeypatch.setattr(real_dist, "get_world_size", lambda group=None: 4)
  monkeypatch.setattr(real_dist, "get_rank", lambda group=None: 0)
  monkeypatch.setattr(cs, "_all_gather_object",
                      lambda *args, **kwargs: gather_calls.append(args) or [])

  with pytest.raises(ValueError, match="tp_group_ranks|world_size"):
    cs._tp_rank_and_world(real_dist, [0, 1])
  # Non-contiguous group ranks over a 2-rank world are equally invalid.
  monkeypatch.setattr(real_dist, "get_world_size", lambda group=None: 2)
  with pytest.raises(ValueError, match="tp_group_ranks"):
    cs._tp_rank_and_world(real_dist, [2, 3])

  monkeypatch.setattr(real_dist, "get_world_size", lambda group=None: 4)
  with pytest.raises(ValueError, match="DP x TP|tp_group_ranks"):
    build_svdq_calibration_spans(_model(), _producer_config("svdq_w2a4_r32", tmp_path), _calibrate,
                                 str(tmp_path / "dp-tp-sidecar"))
  assert gather_calls == []


def test_sidecar_producer_callback_source_is_unambiguous(tmp_path: Path) -> None:
  """Conflicting callbacks raise; `calibrate_fn=None` falls back to config.calibrate_fn."""

  model = _model()
  producer_cfg = _producer_config("svdq_w2a4_r32", tmp_path)

  def other_calibrate(model=None, **kwargs):
    with torch.no_grad():
      for batch in _calibration_batches():
        model(batch * 2)

  with pytest.raises(ValueError, match="conflicting calibration callbacks"):
    build_svdq_calibration_spans(model, producer_cfg, other_calibrate, str(tmp_path / "conflict"))

  fallback_dir = tmp_path / "fallback"
  summary = build_svdq_calibration_spans(model, producer_cfg, None, str(fallback_dir))
  assert summary["layer_count"] == 4
  explicit_summary = build_svdq_calibration_spans(
    _model(), _producer_config("svdq_w2a4_r32", tmp_path / "explicit"), _calibrate,
    str(tmp_path / "explicit-sidecar"))
  assert summary["sidecar_digest"] == explicit_summary["sidecar_digest"]


def test_w4a4_sidecar_quantization_eval_guard_and_training_restore(monkeypatch,
                                                                   tmp_path: Path) -> None:
  """Sidecar W4A4 quantization runs in eval mode (so `_inference_guard` passes) and restores
  train."""

  from cache_dit.quantization.svdquant import passes as passes_mod
  from cache_dit.quantization.svdquant import ptq as ptq_mod

  sidecar_dir, _summary = _sidecar(tmp_path, "svdq_int4_r32")
  cfg = QuantizeConfig(
    backend="cache_dit",
    quant_type="svdq_int4_r32",
    serialize_to=None,
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={
      "quantize_device": "cpu",
      "calibration_spans_path": str(sidecar_dir),
      "fused_mlp": True,
    },
  )
  seen: dict[str, list] = {"quantize": [], "passes": [], "guard": []}
  real_quantize_layers = ptq_mod._quantize_context_layers

  def spy_quantize_layers(module, *args, **kwargs):
    seen["quantize"].append(module.training)
    return real_quantize_layers(module, *args, **kwargs)

  def spy_apply_passes(module, *args, **kwargs):
    seen["passes"].append(module.training)
    seen["guard"].append(passes_mod._inference_guard(module))

  monkeypatch.setattr(ptq_mod, "_quantize_context_layers", spy_quantize_layers)
  monkeypatch.setattr(passes_mod, "apply_passes", spy_apply_passes)

  parent = _model()
  parent.train()
  assert parent.training and all(m.training for m in parent.modules())
  quantize(parent, cfg)
  assert seen["quantize"] == [False]
  assert seen["passes"] == [False]
  assert seen["guard"] == [None]
  assert parent.training and all(m.training for m in parent.modules())

  # A non-training parent also stays non-training afterwards.
  eval_parent = _model()
  quantize(eval_parent, cfg)
  assert not eval_parent.training


def test_w4a4_missing_calibration_source_raises_value_error(tmp_path: Path) -> None:
  """Missing `calibrate_fn` and sidecar raises a clear `ValueError`, never a `TypeError`."""

  cfg = QuantizeConfig(
    backend="cache_dit",
    quant_type="svdq_int4_r32",
    calibrate_fn=None,
    _svdq_inference_load=True,
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )
  with pytest.raises(ValueError, match="calibrate_fn|calibration_spans_path"):
    quantize(_model(), cfg)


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
