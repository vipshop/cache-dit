"""Fail-closed component routing for `enable_cache(..., quantize_config=...)`.

The old `assert len(components) == len(components_to_quantize)` guard was stripped under
`python -O`, so a missing component was silently skipped (or already-quantized components stayed
mutated in normal mode before the error surfaced). These tests pin the explicit `ValueError` /
`TypeError` guards and the name-explicit component pairing.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import cache_dit

import cache_dit.caching.cache_interface as ci_module
from cache_dit import QuantizeConfig
from cache_dit.quantization.backend import QuantizeBackend


def _allow_quant_backends(monkeypatch) -> None:
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))


class _ToyModule(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.linear = torch.nn.Linear(2, 2)

  def forward(self, x):
    return self.linear(x)


def _make_pipe(components=None):
  from diffusers import DiffusionPipeline

  class _QuantRoutePipe(DiffusionPipeline):

    def __init__(self):
      super().__init__()
      self.register_modules(**components)

  return _QuantRoutePipe()


def _recording_quantize(monkeypatch):
  calls = []

  def fake_quantize(module, quantize_config=None):
    calls.append((module, quantize_config))
    return module

  monkeypatch.setattr(ci_module, "quantize", fake_quantize)
  return calls


def _subprocess_env() -> dict:
  src_root = Path(cache_dit.__file__).resolve().parents[1]
  repo_root = src_root.parent
  env = os.environ.copy()
  entries = [str(src_root), str(repo_root)]
  existing = env.get("PYTHONPATH")
  if existing:
    entries.append(existing)
  env["PYTHONPATH"] = os.pathsep.join(entries)
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ""
  return env


def test_list_components_route_to_matching_modules(monkeypatch) -> None:
  _allow_quant_backends(monkeypatch)
  calls = _recording_quantize(monkeypatch)
  transformer = _ToyModule()
  text_encoder = _ToyModule()
  vae = _ToyModule()
  pipe = _make_pipe({"transformer": transformer, "text_encoder": text_encoder, "vae": vae})
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize=["transformer", "text_encoder"],
  )
  cache_dit.enable_cache(pipe, quantize_config=config)
  assert len(calls) == 2
  assert calls[0][0] is transformer
  assert calls[1][0] is text_encoder
  assert calls[0][1].components_to_quantize == ["transformer"]
  assert calls[1][1].components_to_quantize == ["text_encoder"]
  assert calls[0][1].quant_type == "float8_per_row"
  assert calls[1][1].quant_type == "float8_per_row"
  assert pipe.vae is vae


def test_dict_components_route_by_name_regardless_of_order(monkeypatch) -> None:
  _allow_quant_backends(monkeypatch)
  calls = _recording_quantize(monkeypatch)
  transformer = _ToyModule()
  text_encoder = _ToyModule()
  pipe = _make_pipe({"transformer": transformer, "text_encoder": text_encoder})
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "text_encoder": {
        "quant_type": "float8_weight_only"
      },
      "transformer": {
        "quant_type": "float8_per_block"
      },
    },
  )
  cache_dit.enable_cache(pipe, quantize_config=config)
  by_module = {id(module): cfg for module, cfg in calls}
  assert len(calls) == 2
  assert by_module[id(transformer)].components_to_quantize == ["transformer"]
  assert by_module[id(transformer)].quant_type == "float8_per_block"
  assert by_module[id(text_encoder)].components_to_quantize == ["text_encoder"]
  assert by_module[id(text_encoder)].quant_type == "float8_weight_only"


def test_text_encoder_heuristic_keeps_actual_module_name(monkeypatch) -> None:
  _allow_quant_backends(monkeypatch)
  calls = _recording_quantize(monkeypatch)
  text_encoder = _ToyModule()
  text_encoder_2 = _ToyModule()
  pipe = _make_pipe({
    "transformer": _ToyModule(),
    "text_encoder": text_encoder,
    "text_encoder_2": text_encoder_2,
  })
  config = QuantizeConfig(quant_type="float8_per_row", components_to_quantize=["text_encoder"])
  cache_dit.enable_cache(pipe, quantize_config=config)
  assert len(calls) == 1
  assert calls[0][0] is text_encoder_2
  assert calls[0][1].components_to_quantize == ["text_encoder"]
  assert getattr(text_encoder_2, "_actual_module_name", None) == "text_encoder_2"
  assert pipe.text_encoder is text_encoder
  assert pipe.text_encoder_2 is text_encoder_2


def test_none_components_keeps_default_transformer_quantization(monkeypatch) -> None:
  _allow_quant_backends(monkeypatch)
  calls = _recording_quantize(monkeypatch)
  transformer = _ToyModule()
  text_encoder = _ToyModule()
  pipe = _make_pipe({"transformer": transformer, "text_encoder": text_encoder})
  config = QuantizeConfig(quant_type="float8_per_row")
  cache_dit.enable_cache(pipe, quantize_config=config)
  assert len(calls) == 1
  assert calls[0][0] is transformer
  assert calls[0][1].components_to_quantize is None
  assert pipe.text_encoder is text_encoder


def test_missing_list_component_raises_value_error_before_any_quantize(monkeypatch) -> None:
  _allow_quant_backends(monkeypatch)
  calls = _recording_quantize(monkeypatch)
  transformer = _ToyModule()
  text_encoder = _ToyModule()
  pipe = _make_pipe({"transformer": transformer, "text_encoder": text_encoder})
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize=["transformer", "nonexistent_component_xyz"],
  )
  with pytest.raises(ValueError) as excinfo:
    cache_dit.enable_cache(pipe, quantize_config=config)
  message = str(excinfo.value)
  assert "nonexistent_component_xyz" in message
  assert "transformer" in message
  assert "Available components" in message
  assert "are not found in the pipeline" in message
  assert calls == []
  assert pipe.transformer is transformer


def test_missing_dict_component_raises_before_any_quantize(monkeypatch) -> None:
  _allow_quant_backends(monkeypatch)
  calls = _recording_quantize(monkeypatch)
  transformer = _ToyModule()
  pipe = _make_pipe({"transformer": transformer})
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "transformer": {},
      "missing_dict_component": {},
    },
  )
  with pytest.raises(ValueError) as excinfo:
    cache_dit.enable_cache(pipe, quantize_config=config)
  message = str(excinfo.value)
  assert "missing_dict_component" in message
  assert "Available components" in message
  assert calls == []
  assert pipe.transformer is transformer


def test_multiple_missing_components_are_all_listed(monkeypatch) -> None:
  _allow_quant_backends(monkeypatch)
  calls = _recording_quantize(monkeypatch)
  pipe = _make_pipe({"transformer": _ToyModule()})
  config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize=["missing_one_xyz", "missing_two_xyz"],
  )
  with pytest.raises(ValueError) as excinfo:
    cache_dit.enable_cache(pipe, quantize_config=config)
  message = str(excinfo.value)
  assert "missing_one_xyz" in message
  assert "missing_two_xyz" in message
  assert calls == []


@pytest.mark.parametrize("bad_config", ["not-a-config", 42, object()])
def test_non_quantize_config_raises_type_error(monkeypatch, bad_config) -> None:
  _allow_quant_backends(monkeypatch)
  calls = _recording_quantize(monkeypatch)
  pipe = _make_pipe({"transformer": _ToyModule()})
  with pytest.raises(TypeError, match="quantize_config should be of type QuantizeConfig"):
    cache_dit.enable_cache(pipe, quantize_config=bad_config)
  assert calls == []


def test_component_quantize_guard_in_fresh_process(tmp_path) -> None:
  script = """\
import sys

import torch
from diffusers import DiffusionPipeline

import cache_dit
import cache_dit.caching.cache_interface as ci_module
from cache_dit import QuantizeConfig
from cache_dit.quantization.backend import QuantizeBackend

expected_optimize = __EXPECTED_OPTIMIZE__
if sys.flags.optimize != expected_optimize:
  raise SystemExit(f"optimize flag mismatch: {sys.flags.optimize} != {expected_optimize}")
QuantizeBackend.is_supported = classmethod(lambda cls, *args, **kwargs: True)

calls = []
ci_module.quantize = (
  lambda module, quantize_config=None: calls.append((module, quantize_config)) or module)


class ToyModule(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.linear = torch.nn.Linear(2, 2)

  def forward(self, x):
    return self.linear(x)


class ToyPipe(DiffusionPipeline):

  def __init__(self):
    super().__init__()
    self.register_modules(transformer=ToyModule(), text_encoder=ToyModule())


pipe = ToyPipe()
config = QuantizeConfig(quant_type="float8_per_row",
                        components_to_quantize=["transformer", "nonexistent_component_xyz"])
try:
  cache_dit.enable_cache(pipe, quantize_config=config)
except ValueError as error:
  message = str(error)
  if ("nonexistent_component_xyz" not in message or "Available components" not in message
      or calls):
    raise SystemExit(f"unexpected ValueError state: {message!r} / {calls!r}")
else:
  raise SystemExit("missing component was silently accepted")

try:
  cache_dit.enable_cache(ToyPipe(), quantize_config="not-a-config")
except TypeError as error:
  if "should be of type QuantizeConfig" not in str(error):
    raise SystemExit(f"unexpected TypeError: {error!r}")
else:
  raise SystemExit("non-QuantizeConfig was silently accepted")

print("OPTIMIZE_OK", sys.flags.optimize, len(calls))
"""
  for optimized in (False, True):
    args = [sys.executable]
    if optimized:
      args.append("-O")
    args += ["-B", "-c", script.replace("__EXPECTED_OPTIMIZE__", str(int(optimized)))]
    result = subprocess.run(
      args,
      cwd=str(tmp_path),
      env=_subprocess_env(),
      capture_output=True,
      text=True,
      timeout=180,
    )
    assert result.returncode == 0, (optimized, result.stdout, result.stderr)
    assert f"OPTIMIZE_OK {int(optimized)} 0" in result.stdout
