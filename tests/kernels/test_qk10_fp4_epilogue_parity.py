"""NVFP4 GEMM and activation-epilogue parity coverage, with residual-add prescreen note.

Prescreen measured on SM120 with FLUX.1-dev (1024x1024, 28 steps, seed 0,
native NVFP4) under torch.profiler: in eager mode the three residual add
kernels in the FLUX blocks total about 0.79% of step GPU kernel time; in
torch.compile mode residual adds are fused into inductor Triton kernels, so
there is no standalone residual add kernel to eliminate. Both are well below
the 5% gate for enabling an opt-in fused residual epilogue, so residual-add
epilogue fusion is intentionally not enabled by default. These tests pin the
existing ``fp4_gemm`` and ``fp4_gemm_activation`` numerical contract across
shapes, both scaling paths, bias boundaries and both activation epilogues.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from cache_dit.kernels import fp4_gemm
from cache_dit.kernels import fp4_quantize
from cache_dit.kernels.fp4 import _fp4_ops_module

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
  reason="cache-dit native FP4 requires sm120",
)

_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
               -6.0)


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
  """Return relative L2 error.

  :param actual: Test tensor.
  :param expected: Reference tensor.
  :returns: Relative L2 error.
  """

  diff = (actual.float() - expected.float()).norm()
  return float(diff / expected.float().norm().clamp_min(1e-12))


def _unswizzle_scales(scales: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
  """Restore canonical blocked scales to row-major form for the FP32 reference.

  :param scales: Canonical blocked scale tensor.
  :param rows: Logical row count.
  :param cols: Logical reduction width.
  :returns: Row-major scales ``[rows, cols / 16]``.
  """

  groups = cols // 16
  row_blocks = (rows + 127) // 128
  col_blocks = groups // 4
  rearranged = scales.reshape(row_blocks * col_blocks, 32, 16)
  temp = rearranged.reshape(row_blocks * col_blocks, 32, 4, 4).transpose(1, 2)
  blocks = temp.reshape(row_blocks, col_blocks, 128, 4)
  padded = blocks.permute(0, 2, 1, 3).reshape(row_blocks * 128, col_blocks * 4)
  return padded[:rows, :groups]


def _dequantize(qdata: torch.Tensor, scales: torch.Tensor,
                global_scales: torch.Tensor) -> torch.Tensor:
  """Decode packed FP4 data for the FP32 epilogue reference.

  :param qdata: Packed ``[R, K / 2]`` tensor.
  :param scales: Canonical blocked scale tensor.
  :param global_scales: Empty or per-row FP32 global scales.
  :returns: Dequantized FP32 tensor.
  """

  rows, packed_cols = qdata.shape
  cols = packed_cols * 2
  table = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=qdata.device)
  packed = qdata.view(torch.uint8)
  values = torch.stack((table[(packed & 0x0F).long()], table[(packed >> 4).long()]), dim=-1)
  values = values.reshape(rows, cols)
  unswizzled = _unswizzle_scales(scales, rows, cols).float()
  dequantized = values * unswizzled.repeat_interleave(16, dim=1)
  if global_scales.numel() != 0:
    dequantized = dequantized * global_scales[:, None]
  return dequantized


def _epilogue_reference(base: torch.Tensor, activation: str | None) -> torch.Tensor:
  """Apply the exact FP32 epilogue formula to a linear layer output.

  :param base: FP32 reference logits.
  :param activation: ``None``, ``"gelu"`` or ``"gelu_tanh"``.
  :returns: Reference tensor in FP32.
  """

  if activation is None:
    return base
  if activation == "gelu":
    return 0.5 * base * (1.0 + torch.special.erf(base / math.sqrt(2.0)))
  if activation == "gelu_tanh":
    coeff = math.sqrt(2.0 / math.pi)
    return 0.5 * base * (1.0 + torch.tanh(coeff * (base + 0.044715 * base * base * base)))
  raise ValueError(f"Unsupported activation {activation!r}.")


def _quantized_operands(m: int, n: int, k: int, level1: bool, seed: int):
  """Quantize random BF16 operands and build the FP32 linear reference.

  :param m: Row count.
  :param n: Output channel count.
  :param k: Logical reduction width.
  :param level1: Whether two-level global scales are produced.
  :param seed: CUDA RNG seed.
  :returns: ``(qa, sa, ga, qw, sw, gw, bias, base, base_with_bias)``.
  """

  torch.manual_seed(seed)
  a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
  w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
  bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
  qa, sa, ga = fp4_quantize(a, level1=level1)
  qw, sw, gw = fp4_quantize(w, level1=level1)
  base = F.linear(_dequantize(qa, sa, ga), _dequantize(qw, sw, gw))
  base_with_bias = base + bias.float()
  return qa, sa, ga, qw, sw, gw, bias, base, base_with_bias


@pytest.mark.parametrize("shape", [(1, 128, 256), (17, 384, 320), (127, 128, 256), (129, 256, 512),
                                   (257, 136, 192), (64, 300, 256)])
@pytest.mark.parametrize("level1", [True, False])
@pytest.mark.parametrize("with_bias", [False, True])
def test_gemm_matches_fp32_reference(shape, level1: bool, with_bias: bool) -> None:
  m, n, k = shape
  qa, sa, ga, qw, sw, gw, bias, base, base_bias = _quantized_operands(m, n, k, level1, m + n + k)
  actual = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=bias if with_bias else None)
  assert actual.shape == (m, n) and actual.dtype == torch.bfloat16 and actual.stride(1) == 1
  expected = base_bias if with_bias else base
  assert _relative_l2(actual, expected) < 3.0e-3


@pytest.mark.parametrize("shape", [(17, 256, 256), (1, 128, 256), (129, 384, 320), (257, 136, 192),
                                   (64, 300, 512)])
@pytest.mark.parametrize("level1", [True, False])
@pytest.mark.parametrize("activation", ["gelu", "gelu_tanh"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_activation_epilogue_matches_fp32_reference(shape, level1: bool, activation: str,
                                                    with_bias: bool) -> None:
  m, n, k = shape
  qa, sa, ga, qw, sw, gw, bias, base, base_bias = _quantized_operands(m, n, k, level1,
                                                                      m + n + k + 1)
  actual = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=bias if with_bias else None, activation=activation)
  assert actual.shape == (m, n) and actual.dtype == torch.bfloat16 and actual.stride(1) == 1
  expected = _epilogue_reference(base_bias if with_bias else base, activation)
  assert _relative_l2(actual, expected) < 3.0e-3


@pytest.mark.parametrize("activation,approximate", [("gelu", "none"), ("gelu_tanh", "tanh")])
@pytest.mark.parametrize("shape", [(17, 256, 256), (129, 384, 320)])
def test_activation_epilogue_matches_unfused_bf16_path(shape, activation: str,
                                                       approximate: str) -> None:
  m, n, k = shape
  qa, sa, ga, qw, sw, gw, bias, _, _ = _quantized_operands(m, n, k, True, m + n + k + 2)
  unfused = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=bias)
  expected = F.gelu(unfused, approximate=approximate)
  actual = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=bias, activation=activation)
  assert _relative_l2(actual, expected) < 5.0e-5


def test_bias_none_and_bias_shift_are_sensitive() -> None:
  m, n, k = 65, 256, 512
  qa, sa, ga, qw, sw, gw, bias, base, base_bias = _quantized_operands(m, n, k, True, 31)
  out_none = fp4_gemm(qa, qw, sa, sw, ga, gw)
  out_bias = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=bias)
  expected_shift = out_none.float() + bias.float()[None, :]
  assert _relative_l2(out_bias, expected_shift) < 3.0e-3
  flipped = -bias
  out_flipped = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=flipped)
  flipped_expected = _epilogue_reference(base - bias.float(), None)
  assert _relative_l2(out_flipped, flipped_expected) < 3.0e-3
  assert _relative_l2(out_bias, flipped_expected) > 1.0e-2
  activation = "gelu_tanh"
  act_bias = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=bias, activation=activation)
  act_none = fp4_gemm(qa, qw, sa, sw, ga, gw, activation=activation)
  assert _relative_l2(act_bias, _epilogue_reference(base + bias.float(), activation)) < 3.0e-3
  assert _relative_l2(act_none, _epilogue_reference(base, activation)) < 3.0e-3


def test_epilogue_handles_zero_rows_outliers_and_saturation() -> None:
  m, n, k = 9, 256, 512
  torch.manual_seed(41)
  a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
  w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
  a[0].zero_()
  a[1].fill_(1.0e4)
  a[1, 0] = -1.0e4
  a[2].fill_(2.0 ** -12)
  bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
  bias[0] = 1.0e3
  bias[1] = -1.0e3
  qa, sa, ga = fp4_quantize(a, level1=True)
  qw, sw, gw = fp4_quantize(w, level1=True)
  base = F.linear(_dequantize(qa, sa, ga), _dequantize(qw, sw, gw))
  for activation in (None, "gelu", "gelu_tanh"):
    out = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=bias, activation=activation)
    assert torch.isfinite(out).all()
    expected = _epilogue_reference(base + bias.float(), activation)
    assert _relative_l2(out, expected) < 3.0e-3
  zero_no_bias = fp4_gemm(qa, qw, sa, sw, ga, gw, activation="gelu")
  assert torch.count_nonzero(zero_no_bias[0]) == 0


def test_direct_activation_op_matches_wrapper_and_rejects_bad_id() -> None:
  m, n, k = 17, 256, 256
  qa, sa, ga, qw, sw, gw, bias, _, _ = _quantized_operands(m, n, k, True, 51)
  wrapped = fp4_gemm(qa, qw, sa, sw, ga, gw, bias=bias, activation="gelu_tanh")
  out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
  _fp4_ops_module().fp4_gemm_activation(qa, qw, sa, sw, ga, gw, bias, out, 2)
  torch.cuda.synchronize()
  assert torch.equal(out, wrapped)
  with pytest.raises(RuntimeError, match="GELU or GELU tanh"):
    _fp4_ops_module().fp4_gemm_activation(qa, qw, sa, sw, ga, gw, bias, out, 99)


@pytest.mark.parametrize("shape,input_scale", [
  ((32, 256, 512), 0.05),
  ((129, 256, 512), 0.10),
])
def test_activation_epilogue_discriminates_gelu_from_gelu_tanh(shape, input_scale: float) -> None:
  """Small-amplitude logits must separate the exact and tanh GELU epilogues.

  At unit activation scale the pre-activation magnitudes saturate both GELU
  variants so swapping their activation ids is invisible (<1e-5 difference).
  Scaling the activation input keeps logits in the transition region where the
  two formulas diverge: measured on SM120, rel-L2(ref_erf, ref_tanh) is about
  9.65e-4 / 7.21e-4 for the two cases, fused gelu matches the unfused exact
  GELU bit-for-bit (0.0), fused gelu_tanh matches the unfused tanh GELU at
  about 6.9e-5 / 3.1e-5, and each variant stays >5e-4 away from the other
  formula. A swapped gelu/gelu_tanh id mapping therefore fails the self bound
  (>5e-4 instead of <5e-5) while the healthy path passes.
  """

  m, n, k = shape
  torch.manual_seed(m + k)
  a = (torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * input_scale).to(torch.bfloat16)
  w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
  qa, sa, ga = fp4_quantize(a, level1=True)
  qw, sw, gw = fp4_quantize(w, level1=True)
  logits = fp4_gemm(qa, qw, sa, sw, ga, gw)
  ref_erf = F.gelu(logits, approximate="none")
  ref_tanh = F.gelu(logits, approximate="tanh")
  out_erf = fp4_gemm(qa, qw, sa, sw, ga, gw, activation="gelu")
  out_tanh = fp4_gemm(qa, qw, sa, sw, ga, gw, activation="gelu_tanh")
  gap = _relative_l2(ref_erf, ref_tanh)
  assert gap > 5.0e-4
  erf_self = _relative_l2(out_erf, ref_erf)
  erf_cross = _relative_l2(out_erf, ref_tanh)
  assert erf_self < 5.0e-5
  assert erf_cross > max(5.0e-4, 10.0 * erf_self)
  tanh_self = _relative_l2(out_tanh, ref_tanh)
  tanh_cross = _relative_l2(out_tanh, ref_erf)
  assert tanh_self < 1.5e-4
  assert tanh_cross > max(5.0e-4, 5.0 * tanh_self)
  assert _relative_l2(out_erf, out_tanh) > 5.0e-4
