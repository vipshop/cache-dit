"""Per-block FP8 activation quantization parity, ownership and boundary coverage.

The eager per-block producer in ``csrc/kernels/fp8/quantize.cu`` uses one CTA
per row whose warps walk independent 1x128 blocks, keep each lane's four BF16
values in registers across the warp reduction, and write one packed uint32
qdata word plus one FP32 scale per block. These tests pin the numerical recipe,
the byte-complete output ownership, and the per-block locality of the scale and
qdata layout on sm120.
"""

import pytest
import torch

from cache_dit.kernels import fp8_quantize
from cache_dit.kernels.fp8 import _fp8_ops_module

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
  reason="cache-dit FP8 GEMM requires sm100 or newer",
)

_SCALE_BLOCK = 128
_PER_BLOCK_MODE = 2
_SENTINELS = (0xAB, 0x5C)


def _mixed_input(rows: int, cols: int, seed: int) -> torch.Tensor:
  """Build deterministic input rows with zero, tiny, outlier and saturation rows.

  :param rows: Row count.
  :param cols: Column count (multiple of 128).
  :param seed: CPU RNG seed.
  :returns: BF16 tensor on CUDA.
  """

  generator = torch.Generator(device="cpu").manual_seed(seed)
  x = torch.randn(rows, cols, generator=generator, dtype=torch.float32).to(torch.bfloat16)
  if rows >= 2:
    x[0].zero_()
  if rows >= 3:
    x[1].fill_(2.0 ** -30)
  if rows >= 4:
    x[2].fill_(0.25)
    x[2, 0] = 1.0e4
  if rows >= 5:
    x[3].fill_(1.0e30)
  if rows >= 6:
    sign = torch.arange(cols) % 2 == 0
    x[4] = torch.where(sign, torch.tensor(1.0, dtype=torch.bfloat16),
                       torch.tensor(-1.0, dtype=torch.bfloat16))
  if rows >= 7:
    x[5, :_SCALE_BLOCK].zero_()
    x[5, _SCALE_BLOCK:] = 0.75
  return x.cuda()


def _reference_per_block(x: torch.Tensor):
  """Compute the 1x128 activation recipe with plain PyTorch operations.

  :param x: BF16 input ``[M, K]`` with ``K % 128 == 0``.
  :returns: ``(dequantized, reference_q, scale)``.
  """

  rows, cols = x.shape
  blocks = x.float().reshape(rows, cols // _SCALE_BLOCK, _SCALE_BLOCK)
  amax = blocks.abs().amax(dim=-1)
  scale = amax / 448.0
  safe_scale = torch.where(amax == 0.0, torch.ones_like(scale), scale)
  q_ref = (blocks / safe_scale[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
  dequantized = (q_ref.float() * scale[:, :, None]).reshape(rows, cols)
  return dequantized, q_ref.reshape(rows, cols), scale


def _dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
  """Dequantize per-block activation qdata with row-major block scales.

  :param q: Quantized E4M3 activation ``[M, K]``.
  :param scale: Row-major block scale ``[M, K/128]``.
  :returns: FP32 dequantized tensor.
  """

  return (q.float().reshape(q.shape[0], q.shape[1] // _SCALE_BLOCK, _SCALE_BLOCK) *
          scale[:, :, None]).reshape(q.shape)


def _raw_per_block(x: torch.Tensor, fill: int):
  """Call the out-param per-block quantizer with sentinel-prefilled outputs.

  :param x: BF16 input ``[M, K]``.
  :param fill: Non-zero byte written into every output byte before the op.
  :returns: ``(qdata, scale)`` tensors on CUDA.
  """

  rows, cols = x.shape
  q = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device="cuda")
  scale = torch.empty((rows, cols // _SCALE_BLOCK), dtype=torch.float32, device="cuda")
  q.view(torch.uint8).fill_(fill)
  scale.view(torch.uint8).fill_(fill)
  _fp8_ops_module().fp8_quantize(x, q, scale, _PER_BLOCK_MODE, False)
  torch.cuda.synchronize()
  return q, scale


@pytest.mark.parametrize("rows,cols", [(1, 128), (1, 3072), (7, 256), (17, 3072), (127, 1024),
                                       (128, 128), (129, 3072), (257, 15360)])
def test_per_block_activation_matches_reference(rows: int, cols: int) -> None:
  x = _mixed_input(rows, cols, seed=rows * 131 + cols)
  q, scale = fp8_quantize(x, mode="per_block")
  assert q.shape == (rows, cols) and q.dtype == torch.float8_e4m3fn and q.is_contiguous()
  assert scale.shape == (rows, cols // _SCALE_BLOCK)
  assert scale.dtype == torch.float32 and scale.is_contiguous()
  ref_deq, _, ref_scale = _reference_per_block(x)
  assert torch.allclose(scale, ref_scale, rtol=2e-6, atol=0)
  actual = _dequantize(q, scale)
  diff = (actual - ref_deq).norm() / ref_deq.norm().clamp_min(1e-12)
  assert float(diff) < 2.0e-3


@pytest.mark.parametrize("rows,cols", [(1, 128), (17, 256), (129, 3072), (129, 15360)])
def test_per_block_activation_writes_every_output_byte(rows: int, cols: int) -> None:
  x = _mixed_input(rows, cols, seed=rows + cols)
  public_q, public_scale = fp8_quantize(x, mode="per_block")
  first_q, first_scale = _raw_per_block(x, _SENTINELS[0])
  second_q, second_scale = _raw_per_block(x, _SENTINELS[1])
  assert torch.equal(first_q.view(torch.uint8), public_q.view(torch.uint8))
  assert torch.equal(first_scale, public_scale)
  assert torch.equal(first_q.view(torch.uint8), second_q.view(torch.uint8))
  assert torch.equal(first_scale.view(torch.uint8), second_scale.view(torch.uint8))


def test_per_block_activation_block_independence() -> None:
  rows, cols = 8, 3072
  x = _mixed_input(rows, cols, seed=77)
  base_q, base_scale = fp8_quantize(x, mode="per_block")
  perturbed = x.clone()
  target_row, target_block = 3, 5
  begin = target_block * _SCALE_BLOCK
  perturbed[target_row, begin:begin + _SCALE_BLOCK] *= 3.0
  new_q, new_scale = fp8_quantize(perturbed, mode="per_block")
  q_mask = torch.ones_like(base_q, dtype=torch.bool)
  q_mask[target_row, begin:begin + _SCALE_BLOCK] = False
  assert torch.equal(base_q.view(torch.uint8)[q_mask], new_q.view(torch.uint8)[q_mask])
  scale_mask = torch.ones_like(base_scale, dtype=torch.bool)
  scale_mask[target_row, target_block] = False
  assert torch.equal(base_scale[scale_mask], new_scale[scale_mask])
  assert not torch.equal(base_scale[target_row, target_block], new_scale[target_row, target_block])


def test_per_block_activation_zero_rows_and_zero_blocks() -> None:
  rows, cols = 9, 3072
  x = _mixed_input(rows, cols, seed=88)
  x[0].zero_()
  x[1, _SCALE_BLOCK:_SCALE_BLOCK * 2].zero_()
  q, scale = fp8_quantize(x, mode="per_block")
  assert torch.count_nonzero(q.view(torch.uint8)[0]) == 0
  assert torch.count_nonzero(scale[0]) == 0
  zero_block = q.view(torch.uint8)[1, _SCALE_BLOCK:_SCALE_BLOCK * 2]
  assert torch.count_nonzero(zero_block) == 0
  assert float(scale[1, 1]) == 0.0
  assert torch.count_nonzero(scale[1]) > 0
  assert torch.count_nonzero(q.view(torch.uint8)[2:]) > 0


def test_per_block_activation_saturation_and_outlier_bounds() -> None:
  rows, cols = 4, 1024
  x = torch.zeros(rows, cols, dtype=torch.bfloat16, device="cuda")
  x[0].fill_(1.0e30)
  x[1].fill_(2.0 ** -30)
  x[2].fill_(1.0e-4)
  x[2, 0] = 1.0e4
  x[3].fill_(448.0)
  q, scale = fp8_quantize(x, mode="per_block")
  assert torch.isfinite(scale).all()
  assert float(scale[0, 0]) > 0.0 and float(scale[1, 0]) > 0.0
  scaled = q.float().reshape(rows, cols // _SCALE_BLOCK, _SCALE_BLOCK)
  assert float(scaled.abs().max()) <= 448.0
  ref_deq, _, ref_scale = _reference_per_block(x)
  assert torch.allclose(scale, ref_scale, rtol=2e-6, atol=0)
  actual = _dequantize(q, scale)
  per_row_diff = (actual - ref_deq).norm(dim=1) / ref_deq.norm(dim=1).clamp_min(1e-12)
  assert float(per_row_diff.max()) < 2.0e-3


def test_per_block_activation_requires_multiple_of_128() -> None:
  x = torch.randn(2, 192, dtype=torch.bfloat16, device="cuda")
  with pytest.raises(ValueError, match="multiple of 128"):
    fp8_quantize(x, mode="per_block")
