"""CPU regression tests for the MindIE-SD W8A8 integration boundary."""

import json
import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from cache_dit import QuantizationObserverConfig, QuantizeConfig, quantize
from cache_dit.cli import generate
from cache_dit.cli.quantize import _resolve_cli_quantization, build_quantize_config
from cache_dit.config_specs import parse_quantize_params
from cache_dit.quantization import mindiesd
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.converter import _get_args as get_convert_args


def _config(**kwargs):
  return QuantizeConfig(backend="mindiesd", quant_type="w8a8_npu", **kwargs)


def _args(text="w8a8_npu", **kwargs):
  return Namespace(quantize_params=parse_quantize_params(text), svdq_params=None, **kwargs)


def test_explicit_backend_and_type():
  args = _args("quant_type=w8a8_npu,backend=mindiesd,exclude_layers=keep")
  _resolve_cli_quantization(args)
  config = build_quantize_config(args)
  assert config.backend == QuantizeBackend.MINDIESD
  assert config.quant_type == "w8a8_npu"
  assert {"modulation", "keep"} <= set(config.exclude_layers)

  for backend in ("torchao", "cache_dit"):
    with pytest.raises(ValueError, match="requires backend='auto' or backend='mindiesd'"):
      QuantizeConfig(quant_type="w8a8_npu", backend=backend)
  with pytest.raises(ValueError, match="requires quant_type='w8a8_npu'"):
    QuantizeConfig(backend="mindiesd")
  with pytest.raises(ValueError, match="serialization"):
    _config(serialize_to="unused")


@pytest.mark.parametrize(("options", "error"), [
  ({
    "executor": "ray"
  }, "requires native Ascend generate or --ray-device npu"),
  ({
    "executor": "local"
  }, "requires native Ascend generate or --ray-device npu"),
  ({
    "parallel_type": "tp"
  }, "single-device"),
  ({
    "compile": True
  }, "eager"),
  ({
    "offload_type": "cpu_offload"
  }, "offload"),
  ({
    "text": "w8a8_npu,text:float8_wo"
  }, "Transformer quantization only"),
])
def test_cli_rejects_unsupported_combinations(options, error):
  with pytest.raises(ValueError, match=error):
    _resolve_cli_quantization(_args(**options))


def test_runtime_checks_optional_dependency(monkeypatch):
  from cache_dit import platforms

  platform = SimpleNamespace(device_type="cpu", is_accelerator_available=lambda: False)
  monkeypatch.setattr(platforms, "current_platform", platform)
  with pytest.raises(RuntimeError, match="requires an available Ascend NPU"):
    mindiesd.require_mindiesd_runtime()
  platform.device_type = "npu"
  platform.is_accelerator_available = lambda: True
  monkeypatch.setitem(sys.modules, "mindiesd", None)
  with pytest.raises(ImportError, match="compatible mindiesd installation"):
    mindiesd.require_mindiesd_runtime()


def test_backend_probe_handles_unavailable_adapter(monkeypatch):
  """Treat a missing optional adapter as unsupported."""
  monkeypatch.setitem(sys.modules, mindiesd.__name__, None)
  assert not QuantizeBackend.is_supported(QuantizeBackend.MINDIESD, "w8a8_npu")


@pytest.mark.parametrize("config", [
  "w8a8_npu",
  "quant_type=w8a8_npu,backend=auto",
  "quant_type=w8a8_npu,backend=mindie_sd",
  "quant_type=w8a8_npu,backend=mindie-sd",
])
def test_cli_backend_resolution_keeps_runtime_and_conversion_guards(monkeypatch, capsys, config):
  """Resolve the default and explicit backends before either CLI's backend check."""
  args = _args(config)
  _resolve_cli_quantization(args)
  assert build_quantize_config(args).backend == QuantizeBackend.MINDIESD

  check_runtime = Mock(side_effect=RuntimeError("runtime unavailable"))
  get_model = Mock()
  monkeypatch.setattr(mindiesd, "require_mindiesd_runtime", check_runtime)
  monkeypatch.setattr(generate.ModelRegistry, "get_model", get_model)
  monkeypatch.setattr(sys, "argv", ["cache-dit-generate", "flux", "--quantize-config", config])

  with pytest.raises(RuntimeError, match="runtime unavailable"):
    generate.entrypoint()
  check_runtime.assert_called_once_with()
  get_model.assert_not_called()

  with pytest.raises(SystemExit) as error:
    get_convert_args(["flux", "--save-dir", "test-output", "--quantize-config", config])
  assert error.value.code == 2
  assert "MindIE-SD W8A8 is online-only" in capsys.readouterr().err


class Block(nn.Module):

  def __init__(self):
    super().__init__()
    self.proj = nn.Linear(8, 8, dtype=torch.bfloat16)
    self.modulation = nn.Linear(8, 8, dtype=torch.bfloat16)
    self.extra = nn.Linear(8, 8, dtype=torch.bfloat16)
    self.float_proj = nn.Linear(8, 8, dtype=torch.float32)
    self.shared = nn.Linear(8, 8, dtype=torch.bfloat16)
    self.alias = self.shared


class Transformer(nn.Module):
  _repeated_blocks = ["Block"]

  def __init__(self):
    super().__init__()
    self.block = Block()
    self.head = nn.Linear(8, 8, dtype=torch.bfloat16)


class FakeQuantLinear(nn.Module):

  def __init__(self, linear):
    super().__init__()
    self.register_buffer("weight", linear.weight.detach().to(torch.int8))

  def forward(self, x):
    return nn.functional.linear(x, self.weight.to(x.dtype))


def test_dispatch_preserves_regional_and_exclusion_semantics(monkeypatch):
  model = Transformer().eval()
  before = dict(model.named_modules())

  def fake_quantize(module, *, online_config, dtype):
    assert dtype == torch.bfloat16
    assert online_config.quant_type == "W8A8_DYNAMIC"
    assert online_config.fallback_layers == dict.fromkeys([
      "block.modulation", "block.extra", "block.float_proj", "block.shared", "block.alias", "head"
    ], "W16A16")
    module.block.proj = FakeQuantLinear(module.block.proj)
    return module

  monkeypatch.setattr(
    mindiesd, "require_mindiesd_runtime", lambda:
    (torch.device("cpu"), fake_quantize, SimpleNamespace, "W8A8_DYNAMIC", "W16A16"))
  config = QuantizeConfig(quant_type="w8a8_npu", exclude_layers=["mod", "extra"])
  assert config.backend == QuantizeBackend.MINDIESD
  assert quantize(model, config) is model
  assert model._is_quantized
  assert model.block.proj.weight.dtype == torch.int8
  assert not model.block.proj.training
  for name in ("block.modulation", "block.extra", "block.float_proj", "block.shared", "head"):
    assert model.get_submodule(name) is before[name]
  assert model.block.alias is model.block.shared


@pytest.mark.parametrize("keyword_call", [False, True])
def test_dispatch_observes_only_selected_int8_replacements(monkeypatch, tmp_path, keyword_call):
  model = Transformer().eval()
  original = model.block.proj
  with torch.no_grad():
    original.weight.fill_(0.25)
    original.bias.fill_(0.5)
  x = torch.ones(2, 3, 8, dtype=torch.bfloat16)
  expected = original(x)

  def convert(module, **kwargs):
    module.block.proj = FakeQuantLinear(module.block.proj)
    module.block.extra = FakeQuantLinear(module.block.extra)
    return module

  monkeypatch.setattr(
    mindiesd, "require_mindiesd_runtime", lambda:
    (torch.device("cpu"), convert, SimpleNamespace, "W8A8_DYNAMIC", "W16A16"))
  capture = mindiesd.QuantizeObserver.capture_references
  captured_names = []

  def capture_names(observer, *args, **kwargs):
    references = capture(observer, *args, **kwargs)
    captured_names.extend(references)
    return references

  monkeypatch.setattr(mindiesd.QuantizeObserver, "capture_references", capture_names)
  output = tmp_path / "observer.json"
  config = _config(
    exclude_layers=["modulation"],
    observer=QuantizationObserverConfig(enabled=True,
                                        layer_name_patterns=[r"proj$", r"modulation"],
                                        json_path=str(output)),
  )
  quantize(model, config)

  assert captured_names == ["block.proj"]
  model.block.modulation(x)
  model.block.extra(x)
  assert not output.exists()
  actual = model.block.proj(x=x) if keyword_call else model.block.proj(x)
  rows = json.loads(output.read_text())
  assert [row["name"] for row in rows] == ["block.proj"]
  assert rows[0]["n"] == expected.numel()
  assert rows[0]["rel_err"] == pytest.approx(
    ((actual - expected).float().norm() / expected.float().norm()).item())
  assert rows[0]["w_rel_err"] is None


@pytest.mark.parametrize("observer", [None, QuantizationObserverConfig()])
def test_disabled_observer_does_not_capture_references(monkeypatch, observer):
  model = Transformer()
  build_observer = Mock(side_effect=AssertionError("disabled observer was created"))
  monkeypatch.setattr(mindiesd, "QuantizeObserver", build_observer)

  def convert(module, **kwargs):
    module.block.proj = FakeQuantLinear(module.block.proj)
    return module

  monkeypatch.setattr(
    mindiesd, "require_mindiesd_runtime", lambda:
    (torch.device("cpu"), convert, SimpleNamespace, "W8A8_DYNAMIC", "W16A16"))
  quantize(model, _config(exclude_layers=["modulation", "extra"], observer=observer))
  build_observer.assert_not_called()


@pytest.mark.parametrize(("failure", "error"), [
  ("partial", "conversion failed"),
  ("missing", "did not install an INT8 Linear"),
  ("retained", "replaced a retained Linear"),
])
def test_failed_conversion_requires_reloading_weights(monkeypatch, failure, error):
  model = Transformer()

  def convert(module, **kwargs):
    if failure != "missing":
      module.block.proj = FakeQuantLinear(module.block.proj)
    if failure == "retained":
      module.head = FakeQuantLinear(module.head)
    if failure == "partial":
      raise RuntimeError("conversion failed")
    return module

  fake_quantize = Mock(side_effect=convert)
  monkeypatch.setattr(
    mindiesd, "require_mindiesd_runtime", lambda:
    (torch.device("cpu"), fake_quantize, SimpleNamespace, "W8A8_DYNAMIC", "W16A16"))
  config = _config(exclude_layers=["mod", "extra"])

  with pytest.raises(RuntimeError, match=error):
    quantize(model, config)
  assert not getattr(model, "_is_quantized", False)
  with pytest.raises(ValueError, match="Reload the original weights"):
    quantize(model, config)
  fake_quantize.assert_called_once()


def test_no_eligible_layers_keeps_transformer_unmodified(monkeypatch):

  def unexpected_quantize(*args, **kwargs):
    pytest.fail("No eligible layers should be passed to MindIE-SD.")

  monkeypatch.setattr(
    mindiesd, "require_mindiesd_runtime", lambda:
    (torch.device("cpu"), unexpected_quantize, SimpleNamespace, "W8A8_DYNAMIC", "W16A16"))
  model = Transformer()
  with pytest.raises(ValueError, match="no eligible BF16 Linear"):
    quantize(model, _config(exclude_layers=["block"]))
  assert not hasattr(model, "_is_quantized")
  assert isinstance(model.block.proj, nn.Linear)


def test_regional_quantization_without_declared_blocks(monkeypatch):
  model = Transformer()
  model._repeated_blocks = []
  warning = Mock(wraps=mindiesd.logger.warning)
  monkeypatch.setattr(mindiesd.logger, "warning", warning)

  def convert(module, *, online_config, dtype):
    assert "head" not in online_config.fallback_layers
    module.block.proj = FakeQuantLinear(module.block.proj)
    module.head = FakeQuantLinear(module.head)
    return module

  monkeypatch.setattr(
    mindiesd, "require_mindiesd_runtime", lambda:
    (torch.device("cpu"), convert, SimpleNamespace, "W8A8_DYNAMIC", "W16A16"))
  assert quantize(model, _config(exclude_layers=["mod", "extra"])) is model
  assert model.head.weight.dtype == torch.int8
  warning.assert_called_once()
  assert "will consider the whole Transformer" in warning.call_args.args[0]


def test_regional_quantization_rejects_unknown_block(monkeypatch):
  model = Transformer()
  model._repeated_blocks = ["MissingBlock"]
  convert = Mock()
  monkeypatch.setattr(
    mindiesd, "require_mindiesd_runtime", lambda:
    (torch.device("cpu"), convert, SimpleNamespace, "W8A8_DYNAMIC", "W16A16"))
  with pytest.raises(ValueError, match="found no blocks matching"):
    quantize(model, _config())
  convert.assert_not_called()
  assert not getattr(model, "_is_quantized", False)
