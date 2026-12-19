"""Operators, reference parity, tails and compile coverage for native MXFP6 kernels."""

import pytest
import torch
import torch.nn.functional as F

from cache_dit.kernels import cuda_ext_is_available
from cache_dit.kernels import fp6_dequantize
from cache_dit.kernels import fp6_gemm
from cache_dit.kernels import fp6_quantize
from cache_dit.quantization.svdquant.w6a6 import _e2m3_magnitudes
from cache_dit.quantization.svdquant.w6a6 import block_sf
from cache_dit.quantization.svdquant.w6a6 import deblock_sf
from cache_dit.quantization.svdquant.w6a6 import dequantize_e2m3
from cache_dit.quantization.svdquant.w6a6 import pack_e2m3
from cache_dit.quantization.svdquant.w6a6 import quantize_e2m3
from cache_dit.quantization.svdquant.w6a6 import ue8m0_codes
from cache_dit.quantization.svdquant.w6a6 import ue8m0_scales
from cache_dit.quantization.svdquant.w6a6 import unpack_e2m3

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available()
  or torch.cuda.get_device_capability(0)[0] != 12,
  reason="cache-dit native FP6 requires the CUDA extension on sm120",
)


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
  return float(
    (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


def _reference_quantize(x: torch.Tensor):
  rows, cols = x.shape
  blocks = x.float().reshape(rows, cols // 32, 32)
  codes = ue8m0_codes(blocks.abs().amax(dim=-1))
  qdata = pack_e2m3(quantize_e2m3(blocks / ue8m0_scales(codes).unsqueeze(-1)).flatten(1))
  padded = (rows + 127) // 128 * 128
  padded_codes = torch.zeros((padded, cols // 32), dtype=torch.uint8, device=x.device)
  padded_codes[:rows] = codes
  return qdata, block_sf(padded_codes)


def _canonical_scale_view(scales: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
  return scales.reshape(((rows + 127) // 128 * 32, (cols + 127) // 128 * 16))


def _dequantize_packed(qdata: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
  rows = qdata.shape[0]
  cols = qdata.shape[1] // 3 * 4
  logical = deblock_sf(
    _canonical_scale_view(scales, rows, cols).reshape(((rows + 127) // 128) * 128,
                                                       cols // 32))
  codes = unpack_e2m3(qdata).long()
  table = _e2m3_magnitudes(qdata.device)
  values = table[codes & 0x1F] * torch.where(codes >= 0x20, -1.0, 1.0)
  scale = ue8m0_scales(logical[:rows]).repeat_interleave(32, dim=-1)
  return values.float() * scale[:, :cols]


@pytest.mark.parametrize("rows,cols", [(17, 128), (128, 256), (129, 512)])
def test_fp6_quantize_matches_reference_and_pads_scales(rows: int, cols: int) -> None:
  torch.manual_seed(0)
  x = torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")
  x[0].zero_()
  x[1, :32] = 0.0
  qdata, scales = fp6_quantize(x)
  assert qdata.shape == (rows, cols * 3 // 4) and qdata.dtype == torch.uint8
  assert scales.dtype == torch.uint8
  assert scales.numel() == ((rows + 127) // 128) * (cols // 128) * 512

  ref_qdata, ref_scales = _reference_quantize(x)
  got_codes = unpack_e2m3(qdata).to(torch.int32)
  ref_codes = unpack_e2m3(ref_qdata).to(torch.int32)
  delta = (got_codes - ref_codes).abs()
  assert delta.max().item() <= 1
  assert (delta != 0).sum().item() <= ref_codes.numel() // 1000

  got_scales = _canonical_scale_view(scales, rows, cols).reshape(-1)
  expected_scales = ref_scales.reshape(-1)
  assert torch.equal(got_scales, expected_scales)

  padded = (rows + 127) // 128 * 128
  if padded != rows:
    unswizzled = deblock_sf(
      _canonical_scale_view(scales, rows, cols).reshape(padded, cols // 32))
    assert torch.count_nonzero(unswizzled[rows:]) == 0


@pytest.mark.parametrize("rows,cols", [(128, 128), (17, 256), (129, 512)])
def test_fp6_dequantize_matches_reference(rows: int, cols: int) -> None:
  generator = torch.Generator(device="cuda").manual_seed(3)
  codes = torch.randint(0, 64, (rows, cols), device="cuda", dtype=torch.uint8,
                        generator=generator)
  qdata = pack_e2m3(codes)
  rows_pad = (rows + 127) // 128 * 128
  scales = block_sf(
    torch.randint(118, 130, (rows_pad, cols // 32), device="cuda", dtype=torch.uint8,
                  generator=generator))
  scales_canonical = scales.reshape(((rows + 127) // 128 * 32,
                                     (cols + 127) // 128 * 16))
  actual = fp6_dequantize(qdata, scales_canonical)
  padded_qdata = torch.zeros((rows_pad, cols * 3 // 4), dtype=torch.uint8, device="cuda")
  padded_qdata[:rows] = qdata
  expected = dequantize_e2m3(padded_qdata, scales)[:rows, :cols].to(torch.bfloat16)
  assert actual.shape == (rows, cols) and actual.dtype == torch.bfloat16
  assert torch.equal(actual, expected)


@pytest.mark.parametrize("m,n,k", [(128, 128, 128), (129, 256, 256), (256, 384, 512)])
def test_fp6_gemm_matches_dequantized_reference(m: int, n: int, k: int) -> None:
  torch.manual_seed(4)
  a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
  w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
  bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
  qa, sa = fp6_quantize(a)
  qw, sw = fp6_quantize(w)
  out = fp6_gemm(qa, qw, sa, sw, bias=bias)
  assert out.shape == (m, n) and out.dtype == torch.bfloat16
  ref = F.linear(_dequantize_packed(qa, sa), _dequantize_packed(qw, sw), bias.float())
  assert _relative_l2(out, ref) < 3e-3


def test_fp6_gemm_all_ones_and_zero_rows() -> None:
  m = n = k = 128
  qa = pack_e2m3(torch.full((m, k), 0x08, dtype=torch.uint8, device="cuda"))
  qw = pack_e2m3(torch.full((n, k), 0x08, dtype=torch.uint8, device="cuda"))
  sa = block_sf(torch.full((m, k // 32), 127, dtype=torch.uint8, device="cuda"))
  sw = block_sf(torch.full((n, k // 32), 127, dtype=torch.uint8, device="cuda"))
  out = fp6_gemm(qa, qw, sa, sw)
  assert torch.allclose(out.float(), torch.full((m, n), float(k), device="cuda"), atol=1e-2)

  zero = torch.zeros(8, 256, dtype=torch.bfloat16, device="cuda")
  wz = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
  qa, sa = fp6_quantize(zero)
  qw, sw = fp6_quantize(wz)
  out = fp6_gemm(qa, qw, sa, sw)
  assert torch.isfinite(out).all() and torch.count_nonzero(out) == 0


def test_fp6_fake_fullgraph_and_cuda_graph() -> None:
  from torch._subclasses.fake_tensor import FakeTensorMode

  with FakeTensorMode():
    x = torch.empty(17, 256, dtype=torch.bfloat16, device="cuda")
    q, s = fp6_quantize(x)
    assert q.shape == (17, 192) and q.dtype == torch.uint8
    assert s.dtype == torch.uint8
    d = fp6_dequantize(q, s)
    assert d.shape == (17, 256) and d.dtype == torch.bfloat16
    w = torch.empty(128, 256, dtype=torch.bfloat16, device="cuda")
    qw, sw = fp6_quantize(w)
    out = fp6_gemm(q, qw, s, sw, bias=torch.empty(128, dtype=torch.bfloat16, device="cuda"))
    assert out.shape == (17, 128) and out.dtype == torch.bfloat16

  torch.manual_seed(5)
  x = torch.randn(129, 256, dtype=torch.bfloat16, device="cuda")
  w = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")

  def run(x, w):
    q, s = fp6_quantize(x)
    qw, sw = fp6_quantize(w)
    return fp6_gemm(q, qw, s, sw)

  expected = run(x, w)
  actual = torch.compile(run, fullgraph=True)(x, w)
  assert _relative_l2(actual, expected) < 1e-4

  q, s = fp6_quantize(x)
  qw, sw = fp6_quantize(w)
  stream = torch.cuda.Stream()
  stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
    for _ in range(2):
      fp6_gemm(q, qw, s, sw)
  torch.cuda.current_stream().wait_stream(stream)
  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
    captured = fp6_gemm(q, qw, s, sw)
  graph.replay()
  assert torch.equal(captured, expected)


def test_fp6_metadata_validation_errors() -> None:
  x = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
  with pytest.raises(ValueError, match="K % 128"):
    fp6_quantize(x)
  with pytest.raises(ValueError, match="bfloat16"):
    fp6_quantize(x.float())
  q, s = fp6_quantize(torch.randn(4, 128, dtype=torch.bfloat16, device="cuda"))
  wq, ws = fp6_quantize(torch.randn(128, 128, dtype=torch.bfloat16, device="cuda"))
  with pytest.raises(ValueError, match="scale buffer"):
    fp6_gemm(q, wq, s[:-1].contiguous(), ws)
  with pytest.raises(ValueError, match="N % 128"):
    fp6_gemm(q, q[:64].contiguous(), s, s[:64].contiguous())
