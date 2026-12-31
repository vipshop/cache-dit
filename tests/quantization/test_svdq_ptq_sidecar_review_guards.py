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
