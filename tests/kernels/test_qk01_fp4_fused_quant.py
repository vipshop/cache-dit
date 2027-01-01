"""Parity, sentinel-overwrite and padding coverage for the fused NVFP4 producer."""

import pytest
import torch
import torch.nn.functional as F

from cache_dit.kernels import fp4_quantize
from cache_dit.kernels import fp4_quantize_swiglu
from cache_dit.kernels.cuda_ext import _get_required_ops_module

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
  reason="cache-dit native FP4 requires sm120",
)

_FUSED_COLS = (3072, 4096, 6144, 8192, 9216, 12288, 15360)
_NON_FUSED_COLS = (1024, 2048)
_SENTINELS = (0xAB, 0x5C)
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
               -6.0)


def _scale_shape(rows: int, cols: int) -> tuple[int, int]:
  """Return the canonical swizzled block-scale shape.

  :param rows: Logical row count before 128-row padding.
  :param cols: Logical reduction width.
  :returns: Two-dimensional blocked scale shape.
  """

  return ((rows + 127) // 128 * 32, (cols + 63) // 64 * 16)


def _alloc_outputs(rows: int, cols: int, fill: int, level1: bool = True):
  """Allocate out-param buffers prefilled with a non-zero sentinel byte.

  :param rows: Logical row count.
  :param cols: Logical reduction width.
  :param fill: Non-zero byte written into every output byte before the op.
  :param level1: Whether the global-scale buffer is allocated.
  :returns: ``(qdata, block_scales, global_scales)`` tensors on CUDA.
  """

  qdata = torch.empty((rows, cols // 2), dtype=torch.float4_e2m1fn_x2, device="cuda")
  scales = torch.empty(_scale_shape(rows, cols), dtype=torch.float8_e4m3fn, device="cuda")
  global_scales = torch.empty((rows if level1 else 0, ), dtype=torch.float32, device="cuda")
  qdata.view(torch.uint8).fill_(fill)
  scales.view(torch.uint8).fill_(fill)
  if level1:
    global_scales.view(torch.uint8).fill_(fill)
  return qdata, scales, global_scales


def _raw_plain(x: torch.Tensor, fill: int, level1: bool = True):
  """Invoke the out-param quantize entry with sentinel-prefilled outputs.

  :param x: BF16 input tensor ``[R, K]``.
  :param fill: Non-zero sentinel byte for all output bytes.
  :param level1: Whether per-row global scales are produced.
  :returns: ``(qdata, block_scales, global_scales)``.
  """

  rows, cols = x.shape
  qdata, scales, global_scales = _alloc_outputs(rows, cols, fill, level1=level1)
  _get_required_ops_module().fp4_quantize(x, qdata, scales, global_scales, level1)
  torch.cuda.synchronize()
  return qdata, scales, global_scales


def _raw_swiglu(value: torch.Tensor, gate: torch.Tensor | None, fill: int):
  """Invoke the out-param SwiGLU entry with sentinel-prefilled outputs.

  :param value: BF16 value tensor ``[R, H]`` or half-split ``[R, 2H]``.
  :param gate: Optional BF16 gate tensor ``[R, H]``.
  :param fill: Non-zero sentinel byte for all output bytes.
  :returns: ``(qdata, block_scales, global_scales)``.
  """

  rows = value.shape[0]
  cols = value.shape[1] // 2 if gate is None else value.shape[1]
  qdata, scales, global_scales = _alloc_outputs(rows, cols, fill)
  _get_required_ops_module().fp4_quantize_swiglu(value, gate, qdata, scales, global_scales, True)
  torch.cuda.synchronize()
  return qdata, scales, global_scales


def _padding_byte_count(scales: torch.Tensor, rows: int, cols: int) -> int:
  """Count non-zero scale bytes that belong to padded rows.

  :param scales: Canonical swizzled block-scale tensor.
  :param rows: Logical row count.
  :param cols: Logical reduction width.
  :returns: Number of non-zero bytes in the padded row region.
  """

  padded = (rows + 127) // 128 * 128
  if padded == rows:
    return 0
  row = torch.arange(rows, padded, dtype=torch.long, device=scales.device)[:, None]
  group = torch.arange(cols // 16, dtype=torch.long, device=scales.device)[None, :]
  nb_k = cols // 64
  offsets = ((row // 128) * nb_k * 512 + (group // 4) * 512 + (row % 32) * 16 +
             ((row // 32) % 4) * 4 + (group % 4))
  return int(torch.count_nonzero(scales.view(torch.uint8).flatten()[offsets.reshape(-1)]))


def _mixed_input(rows: int, cols: int, seed: int) -> torch.Tensor:
  """Build deterministic input rows with zero, tiny, outlier and sign patterns.

  :param rows: Row count.
  :param cols: Column count.
  :param seed: CPU RNG seed.
  :returns: BF16 tensor on CUDA.
  """

  generator = torch.Generator(device="cpu").manual_seed(seed)
  x = torch.randn(rows, cols, generator=generator, dtype=torch.float32).to(torch.bfloat16)
  if rows >= 2:
    x[0].zero_()
  if rows >= 3:
    x[1].fill_(2.0 ** -12)
  if rows >= 4:
    x[2].fill_(0.25)
    x[2, 0] = 1.0e4
  if rows >= 5:
    sign = torch.arange(cols) % 2 == 0
    x[3] = torch.where(sign, torch.tensor(0.75, dtype=torch.bfloat16),
                       torch.tensor(-0.75, dtype=torch.bfloat16))
  if rows >= 6:
    x[4] = (x[4].float() * 1024.0).to(torch.bfloat16)
  return x.cuda()


def _swizzle_scales(scales: torch.Tensor) -> torch.Tensor:
  """Rearrange logical scales into the canonical blocked layout.

  :param scales: Row-major scales ``[R, K/16]``.
  :returns: Flattened canonical scale bytes.
  """

  rows, groups = scales.shape
  row_blocks = (rows + 127) // 128
  col_blocks = groups // 4
  padded = scales.new_zeros((row_blocks * 128, col_blocks * 4))
  padded[:rows, :groups] = scales
  blocks = padded.view(row_blocks, 128, col_blocks, 4).permute(0, 2, 1, 3)
  return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def _reference_quantize(x: torch.Tensor):
  """Compute the two-level recipe with plain PyTorch operations.

  :param x: BF16 input ``[R, K]``.
  :returns: ``(normalized, block_scales, global_scales)``.
  """

  rows, cols = x.shape
  fp32 = x.float()
  global_scales = fp32.abs().amax(dim=1) / 2688.0
  inv_global = torch.where(global_scales > 0, 1.0 / global_scales, torch.zeros_like(global_scales))
  normalized = fp32 * inv_global[:, None]
  groups = normalized.reshape(rows, cols // 16, 16)
  block_scales = (groups.abs().amax(dim=2) / 6.0).to(torch.float8_e4m3fn)
  block_fp32 = block_scales.float()
  inv_block = torch.where(block_fp32 > 0, 1.0 / block_fp32, torch.zeros_like(block_fp32))
  return (groups * inv_block[:, :, None]).reshape(rows, cols), block_scales, global_scales


def _pack_e2m1(values: torch.Tensor) -> torch.Tensor:
  """Encode E2M1 values with round-to-nearest-even and satfinite semantics.

  :param values: FP32 tensor ``[R, K]`` already divided by its block scale.
  :returns: Packed ``[R, K/2]`` uint8 tensor with even K in the low nibble.
  """

  rows, cols = values.shape
  levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=values.device)
  magnitude = values.abs().clamp(max=6.0)
  distances = (magnitude.reshape(rows, cols // 16, 16, 1) - levels).abs()
  best = distances.min(dim=-1, keepdim=True).values
  tied = distances == best
  codes = torch.arange(8, device=values.device)
  even_tied = tied & ((codes % 2) == 0)
  chosen = torch.where(even_tied.any(dim=-1, keepdim=True), even_tied, tied)
  nibble = chosen.to(torch.uint8).argmax(dim=-1)
  nibble = nibble | ((values.reshape(rows, cols // 16, 16) < 0).to(torch.uint8) << 3)
  even = nibble[..., 0::2]
  odd = nibble[..., 1::2]
  return (even | (odd << 4)).reshape(rows, cols // 2)


def _dequantize_logical(packed: torch.Tensor, block_scales: torch.Tensor,
                        global_scales: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
  """Decode packed FP4 bytes with row-major per-group scales.

  :param packed: Packed ``[R, K/2]`` uint8 tensor.
  :param block_scales: Row-major ``[R, K/16]`` block scales.
  :param global_scales: Per-row global scales ``[R]``.
  :param rows: Logical row count.
  :param cols: Logical reduction width.
  :returns: Dequantized FP32 tensor.
  """

  table = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=packed.device)
  values = torch.stack((table[(packed & 0x0F).long()], table[(packed >> 4).long()]), dim=-1)
  values = values.reshape(rows, cols)
  scales = block_scales.float().repeat_interleave(16, dim=1)
  return values * scales * global_scales[:, None]


def _dequantize(qdata: torch.Tensor, scales: torch.Tensor, global_scales: torch.Tensor, rows: int,
                cols: int) -> torch.Tensor:
  """Decode packed FP4 bytes with the canonical scale layout.

  :param qdata: Packed ``[R, K/2]`` qdata tensor.
  :param scales: Canonical blocked scale tensor.
  :param global_scales: Per-row global scales ``[R]``.
  :param rows: Logical row count.
  :param cols: Logical reduction width.
  :returns: Dequantized FP32 tensor.
  """

  table = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=qdata.device)
  packed = qdata.view(torch.uint8)
  values = torch.stack((table[(packed & 0x0F).long()], table[(packed >> 4).long()]), dim=-1)
  values = values.reshape(rows, cols)
  groups = cols // 16
  row_blocks = (rows + 127) // 128
  col_blocks = groups // 4
  rearranged = scales.reshape(row_blocks * col_blocks, 32, 16)
  blocks = rearranged.reshape(row_blocks * col_blocks, 32, 4, 4).transpose(1, 2)
  unswizzled = blocks.reshape(row_blocks, col_blocks, 128, 4).permute(0, 2, 1, 3)
  unswizzled = unswizzled.reshape(row_blocks * 128, col_blocks * 4)[:rows, :groups].float()
  values = values * unswizzled.repeat_interleave(16, dim=1)
  return values * global_scales[:, None]


@pytest.mark.parametrize("cols", _FUSED_COLS)
def test_fused_whitelist_writes_every_output_byte(cols: int) -> None:
  rows = 129
  x = _mixed_input(rows, cols, seed=cols)
  public = fp4_quantize(x, level1=True)
  first = _raw_plain(x, _SENTINELS[0])
  second = _raw_plain(x, _SENTINELS[1])
  for sentinel_output, public_output in zip(first, public):
    assert torch.equal(sentinel_output, public_output)
  for left, right in zip(first, second):
    assert torch.equal(left, right)
  assert first[0].shape == (rows, cols // 2)
  assert first[0].dtype == torch.float4_e2m1fn_x2
  assert first[2].shape == (rows, )
  assert _padding_byte_count(first[1], rows, cols) == 0
  repeat = fp4_quantize(x, level1=True)
  for actual, expected in zip(repeat, public):
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("cols", _FUSED_COLS)
def test_fused_whitelist_matches_independent_reference(cols: int) -> None:
  rows = 17
  generator = torch.Generator(device="cpu").manual_seed(100 + cols)
  x = torch.randn(rows, cols, generator=generator, dtype=torch.float32).to(torch.bfloat16)
  x[0].zero_()
  x[1].fill_(2.0 ** -12)
  x[2, 0] = 1.0e4
  x = x.cuda()
  qdata, scales, global_scales = fp4_quantize(x, level1=True)
  normalized, block_ref, global_ref = _reference_quantize(x)
  assert torch.allclose(global_scales, global_ref, rtol=2e-7, atol=0)
  swizzled_ref = _swizzle_scales(block_ref)
  scale_ulp = (scales.view(torch.uint8).flatten().int() -
               swizzled_ref.view(torch.uint8).int()).abs().max()
  assert int(scale_ulp) <= 1
  dequantized = _dequantize(qdata, scales, global_scales, rows, cols)
  reference_dequantized = _dequantize_logical(_pack_e2m1(normalized), block_ref, global_ref, rows,
                                              cols)
  relative_l2 = float(
    (dequantized - reference_dequantized).norm() / reference_dequantized.norm().clamp_min(1e-12))
  assert relative_l2 < 1.0e-2
  assert _padding_byte_count(scales, rows, cols) == 0


@pytest.mark.parametrize("cols", _NON_FUSED_COLS)
def test_non_whitelist_columns_keep_two_pass_contract(cols: int) -> None:
  rows = 129
  x = _mixed_input(rows, cols, seed=cols + 2)
  public = fp4_quantize(x, level1=True)
  first = _raw_plain(x, _SENTINELS[0])
  second = _raw_plain(x, _SENTINELS[1])
  for sentinel_output, public_output in zip(first, public):
    assert torch.equal(sentinel_output, public_output)
  for left, right in zip(first, second):
    assert torch.equal(left, right)
  _, block_ref, global_ref = _reference_quantize(x)
  assert torch.allclose(first[2], global_ref, rtol=2e-7, atol=0)
  swizzled_ref = _swizzle_scales(block_ref)
  dewz = (first[1].view(torch.uint8).flatten().int() -
          swizzled_ref.view(torch.uint8).int()).abs().max()
  assert int(dewz) <= 1
  assert _padding_byte_count(first[1], rows, cols) == 0


@pytest.mark.parametrize("cols", _FUSED_COLS)
def test_swiglu_fused_matches_explicit_gating(cols: int) -> None:
  rows = 129
  value = _mixed_input(rows, cols, seed=cols + 3)
  gate = _mixed_input(rows, cols, seed=cols + 4)
  expected = fp4_quantize(value * F.silu(gate), level1=True)
  actual = fp4_quantize_swiglu(value, gate, level1=True)
  for actual_tensor, expected_tensor in zip(actual, expected):
    assert torch.equal(actual_tensor, expected_tensor)
  half_split = fp4_quantize_swiglu(torch.cat((value, gate), dim=1), level1=True)
  for actual_tensor, expected_tensor in zip(actual, half_split):
    assert torch.equal(actual_tensor, expected_tensor)
  first = _raw_swiglu(value, gate, _SENTINELS[0])
  second = _raw_swiglu(value, gate, _SENTINELS[1])
  for sentinel_output, public_output in zip(first, actual):
    assert torch.equal(sentinel_output, public_output)
  for left, right in zip(first, second):
    assert torch.equal(left, right)
  assert _padding_byte_count(first[1], rows, cols) == 0


@pytest.mark.parametrize("rows", [1, 17, 127, 128, 129, 255])
def test_fused_padding_rows_are_fully_owned(rows: int) -> None:
  cols = 3072
  x = _mixed_input(rows, cols, seed=rows + 5)
  public = fp4_quantize(x, level1=True)
  first = _raw_plain(x, _SENTINELS[0])
  second = _raw_plain(x, _SENTINELS[1])
  for sentinel_output, public_output in zip(first, public):
    assert torch.equal(sentinel_output, public_output)
  for left, right in zip(first, second):
    assert torch.equal(left, right)
  assert _padding_byte_count(first[1], rows, cols) == 0
  value = _mixed_input(rows, cols, seed=rows + 6)
  gate = _mixed_input(rows, cols, seed=rows + 7)
  swiglu_first = _raw_swiglu(value, gate, _SENTINELS[0])
  swiglu_second = _raw_swiglu(value, gate, _SENTINELS[1])
  for left, right in zip(swiglu_first, swiglu_second):
    assert torch.equal(left, right)
  assert _padding_byte_count(swiglu_first[1], rows, cols) == 0


@pytest.mark.parametrize("level1", [True, False])
@pytest.mark.parametrize("cols", [3072, 15360])
def test_level1_false_and_fused_columns_are_sentinel_free(cols: int, level1: bool) -> None:
  rows = 17
  x = _mixed_input(rows, cols, seed=cols + 8)
  public = fp4_quantize(x, level1=level1)
  first = _raw_plain(x, _SENTINELS[0], level1=level1)
  second = _raw_plain(x, _SENTINELS[1], level1=level1)
  for sentinel_output, public_output in zip(first, public):
    assert torch.equal(sentinel_output, public_output)
  for left, right in zip(first, second):
    assert torch.equal(left, right)
  assert first[2].numel() == (rows if level1 else 0)
  assert _padding_byte_count(first[1], rows, cols) == 0


def test_compiled_fused_producer_matches_eager() -> None:
  rows, cols = 17, 3072
  x = _mixed_input(rows, cols, seed=11)
  value = _mixed_input(rows, cols, seed=12)
  gate = _mixed_input(rows, cols, seed=13)
  expected_plain = fp4_quantize(x, level1=True)
  compiled_plain = torch.compile(lambda: fp4_quantize(x, level1=True), fullgraph=True)()
  for actual, expected in zip(compiled_plain, expected_plain):
    assert torch.equal(actual, expected)
  expected_swiglu = fp4_quantize_swiglu(value, gate, level1=True)
  compiled_swiglu = torch.compile(lambda: fp4_quantize_swiglu(value, gate, level1=True),
                                  fullgraph=True)()
  for actual, expected in zip(compiled_swiglu, expected_swiglu):
    assert torch.equal(actual, expected)
