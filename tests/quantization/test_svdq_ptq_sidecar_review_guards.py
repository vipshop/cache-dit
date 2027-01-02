"""CPU regression guards for SVDQ sidecar manifest binding and quant_config.json snapshots."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

import cache_dit
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.config import _SVDQ_KWARGS_DEFAULTS
from cache_dit.quantization.svdquant import calibration_spans
from cache_dit.quantization.svdquant import ptq as svdq_ptq
from tests.quantization import test_svdq_calibration_spans as tcs


def test_load_svdq_sidecar_spans_manifest_kwarg_validated(tmp_path: Path) -> None:
  """load_svdq_sidecar_spans validates a caller-supplied manifest before reading spans."""

  sidecar_dir, _summary = tcs._sidecar(tmp_path / "sidecar")
  manifest = calibration_spans.load_svdq_calibration_spans_manifest(sidecar_dir)
  bound = calibration_spans.load_svdq_sidecar_spans(str(sidecar_dir), tp_rank=0, manifest=manifest)
  disk = calibration_spans.load_svdq_sidecar_spans(str(sidecar_dir), tp_rank=0)
  assert set(bound) == set(disk)
  for key in disk:
    assert torch.equal(bound[key], disk[key])

  bad_schema = deepcopy(manifest)
  bad_schema["schema_version"] = 2
  with pytest.raises(ValueError, match="schema_version"):
    calibration_spans.load_svdq_sidecar_spans(str(sidecar_dir), manifest=bad_schema)

  missing_key = deepcopy(manifest)
  missing_key.pop("quant_type")
  with pytest.raises(ValueError, match="quant_type"):
    calibration_spans.load_svdq_sidecar_spans(str(sidecar_dir), manifest=missing_key)

  bad_prefix = deepcopy(manifest)
  first_layer = next(iter(bad_prefix["layers"]))
  bad_prefix["layers"][first_layer]["serialize_prefix"] = ""
  with pytest.raises(ValueError, match="serialize_prefix"):
    calibration_spans.load_svdq_sidecar_spans(str(sidecar_dir), manifest=bad_prefix)


@pytest.mark.parametrize(
  "quant_type",
  ("svdq_int4_r32", "svdq_nvfp4_r32", "svdq_w4a8_r32", "svdq_w6a6_r32"),
)
def test_non_sidecar_quant_config_snapshot_cpu_roundtrip(
  tmp_path: Path,
  quant_type: str,
) -> None:
  """Non-sidecar quant_config.json omits the sidecar key and reloads through strict loaders."""

  ckpt_dir = tmp_path / f"ckpt_{quant_type}"
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=tcs._calibrate,
    serialize_to=str(ckpt_dir),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )
  quantized = cache_dit.quantize(tcs._model(), config)
  assert getattr(quantized, "_is_quantized", False)

  raw = json.loads((ckpt_dir / "quant_config.json").read_text(encoding="utf-8"))
  snapshot_kwargs = raw["svdq_kwargs"]
  assert "calibration_spans_path" not in snapshot_kwargs
  assert set(snapshot_kwargs) == (set(_SVDQ_KWARGS_DEFAULTS) - {"calibration_spans_path"})
  resolved = config.get_svdq_kwargs()
  expected_kwargs = {
    key: value
    for key, value in resolved.items() if key != "calibration_spans_path"
  }
  assert snapshot_kwargs == expected_kwargs
  assert snapshot_kwargs["packed_a4_stages"] == resolved["packed_a4_stages"]
  assert raw["calibration_spans_sha256"] is None
  svdq_ptq._resolve_svdq_kwargs(snapshot_kwargs)

  restored_load = cache_dit.load(tcs._model(), str(ckpt_dir))
  restored_svdq = svdq_ptq.load_svdq(tcs._model(), str(ckpt_dir))
  quantized_state = quantized.state_dict()
  for restored in (restored_load, restored_svdq):
    restored_state = restored.state_dict()
    assert set(restored_state) == set(quantized_state)
    for key in quantized_state:
      assert torch.equal(quantized_state[key], restored_state[key]), key


def test_streaming_svdq_quantized_layers_set_and_sorted_writer(tmp_path: Path) -> None:
  """Streaming SVDQ loader accepts list order != dict key order and rejects set/count mismatch."""

  import importlib

  from cache_dit.quantization.serialization import load_quantized_pipeline_components
  from cache_dit.quantization.streaming.journal import write_json_atomic

  m = importlib.import_module("tests.quantization.test_svdq_streaming_ptq")
  component_dir, _stats, extra = m._stream_component(tmp_path, "svdq_w4a8_r32")
  root = extra["root"]
  m._write_top_manifest_for_component(root, component_dir, m._class_ref(m.StreamingToyTransformer))
  cls = m.StreamingToyTransformer

  def make_shell():
    cfg = m._load_component_config(cls, root / "transformer" / "config.json")
    return m._build_component_shell(cls, cfg).to(dtype=torch.bfloat16)

  reference = m.load_quantized_component(make_shell(), component_dir, device=torch.device("cpu"))
  mpath = component_dir / "component_manifest.json"
  original = json.loads(mpath.read_text(encoding="utf-8"))
  layer_names = list(original["svdq"]["layers"])
  ql = list(original["quantized_layers"])
  assert ql == sorted(ql)
  assert ql == layer_names
  assert len(ql) >= 2

  permuted = list(reversed(ql))
  assert permuted != layer_names
  payload = json.loads(json.dumps(original))
  payload["quantized_layers"] = permuted
  write_json_atomic(mpath, payload)

  on_disk = json.loads(mpath.read_text(encoding="utf-8"))
  assert on_disk["quantized_layers"] == permuted
  assert list(on_disk["svdq"]["layers"]) == layer_names

  direct = m.load_quantized_component(make_shell(), component_dir, device=torch.device("cpu"))
  comps = load_quantized_pipeline_components(root, device=torch.device("cpu"))
  piped = comps["transformer"]
  x = torch.randn(2, 5, m.TOY_DIM, dtype=torch.bfloat16)
  expected_out = m._run_cpu_dequant_forward(reference, x)
  for loaded in (direct, piped):
    for key, tensor in reference.state_dict().items():
      assert torch.equal(tensor, loaded.state_dict()[key]), key
    assert torch.equal(m._run_cpu_dequant_forward(loaded, x), expected_out)

  bad_lists = [ql[:-1], ql + [ql[0]], ql[:-1] + ["nonexistent.layer"], "not-a-list"]
  try:
    for bad in bad_lists:
      payload = json.loads(json.dumps(original))
      payload["quantized_layers"] = bad
      write_json_atomic(mpath, payload)
      with pytest.raises(ValueError):
        m.load_quantized_component(make_shell(), component_dir, device=torch.device("cpu"))
  finally:
    write_json_atomic(mpath, original)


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
