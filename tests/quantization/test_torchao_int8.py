import subprocess
import sys

import pytest
import torch

from cache_dit.quantization import QuantizeConfig, quantize

pytest.importorskip("torchao")

# The torchao backend used to build an FP8 QuantizeAOContext as a default argument, so
# importing it raised the FP8 capability assertion on pre-Ada GPUs, whatever quant_type
# was requested.
_IMPORT_ON_SM80 = """
from cache_dit.platforms import current_platform
current_platform.get_device_capability = lambda *args, **kwargs: (8, 0)

from cache_dit.quantization.torchao.quantize_ao import QuantizeAOContext

QuantizeAOContext(quant_type="int8_per_row")
try:
  QuantizeAOContext(quant_type="float8_per_row")
except AssertionError:
  pass
else:
  raise SystemExit("float8_per_row was accepted on sm80")
"""


def test_torchao_backend_imports_on_pre_ada_gpu() -> None:
  # A fresh interpreter, since the failure happened at import time.
  result = subprocess.run([sys.executable, "-c", _IMPORT_ON_SM80], capture_output=True, text=True)
  assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
  reason="TorchAO dynamic INT8 tests require SM80 or newer.",
)
@pytest.mark.parametrize("quant_type", ["int8_per_row", "int8_per_tensor"])
def test_int8_dynamic_quantization_matches_bf16(quant_type: str) -> None:
  torch.manual_seed(0)
  model = torch.nn.Sequential(
    torch.nn.Linear(256, 512),
    torch.nn.GELU(),
    torch.nn.Linear(512, 256),
  ).to("cuda", torch.bfloat16)
  x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
  ref = model(x)

  model = quantize(model, QuantizeConfig(quant_type=quant_type, regional_quantize=False))
  out = model(x)

  rel_err = (out.float() - ref.float()).norm() / ref.float().norm()
  assert rel_err < 5e-2


class _PlanTiny(torch.nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.to_q = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    self.to_k = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)

  def forward(self, x):
    return self.to_k(self.to_q(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="quantize_ao requires CUDA available")
def test_torchao_precision_plan_applies_without_regional_quantize(monkeypatch) -> None:
  import importlib
  ao_mod = importlib.import_module("cache_dit.quantization.torchao.quantize_ao")

  warnings: list[str] = []
  orig_warning = ao_mod.logger.warning

  def _record_warning(msg, *args, **kwargs):
    warnings.append(msg % args if args else str(msg))
    return orig_warning(msg, *args, **kwargs)

  monkeypatch.setattr(ao_mod.logger, "warning", _record_warning)

  model = _PlanTiny()
  quantize(
    model,
    QuantizeConfig(backend="torchao",
                   quant_type="float8_weight_only",
                   regional_quantize=False,
                   precision_plan={"to_q": "int8_weight_only"}),
  )
  assert type(model.to_q.weight).__name__ == "Int8Tensor"
  assert type(model.to_k.weight).__name__ == "Float8Tensor"

  # Models without repeated_blocks silently drop regional_quantize, but must NOT drop plan.
  warnings.clear()
  no_region_model = _PlanTiny()
  quantize(
    no_region_model,
    QuantizeConfig(backend="torchao",
                   quant_type="float8_weight_only",
                   regional_quantize=True,
                   precision_plan={"to_q": "int8_weight_only"}),
  )
  assert type(no_region_model.to_q.weight).__name__ == "Int8Tensor"
  assert type(no_region_model.to_k.weight).__name__ == "Float8Tensor"
  assert any("precision_plan still applies" in m for m in warnings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="quantize_ao requires CUDA available")
def test_torchao_precision_plan_regional_true_with_repeated_blocks_keeps_behavior() -> None:

  class _TinyBlock(torch.nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.to_q = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
      self.to_k = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
      return self.to_k(self.to_q(x))

  class _Root(torch.nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self._repeated_blocks = ["_TinyBlock"]
      self.blocks = torch.nn.ModuleList([_TinyBlock(), _TinyBlock()])

    def forward(self, x):
      return self.blocks[1](self.blocks[0](x))

  model = _Root()
  quantize(
    model,
    QuantizeConfig(backend="torchao",
                   quant_type="float8_weight_only",
                   regional_quantize=True,
                   precision_plan={"to_q": "int8_weight_only"}),
  )
  for block in model.blocks:
    assert type(block.to_q.weight).__name__ == "Int8Tensor"
    assert type(block.to_k.weight).__name__ == "Float8Tensor"
