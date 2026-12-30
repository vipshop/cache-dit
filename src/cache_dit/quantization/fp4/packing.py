"""Offline NVFP4 weight packing with an optional block-scale search."""

import torch

WEIGHT_SCALE_SEARCHES = ("rtn", "4o6")
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _div_rn(numerator: torch.Tensor, denominator: torch.Tensor | float) -> torch.Tensor:
  """Return the round-to-nearest-even float32 quotient matching CUDA ``__fdiv_rn``.

  :param numerator: Float32 dividend.
  :param denominator: Float32 divisor tensor or Python scalar.
  :returns: Float32 quotient.
  """

  divisor = denominator.double() if isinstance(denominator, torch.Tensor) else float(denominator)
  return (numerator.double() / divisor).float()


def _e2m1_codes(values: torch.Tensor) -> torch.Tensor:
  """Round float32 values to E2M1 nibble codes with round-to-nearest-even and saturation.

  :param values: Finite normalized float32 values.
  :returns: ``uint8`` E2M1 codes in ``[0, 15]``.
  """

  magnitude = values.abs()
  sign = torch.signbit(values).to(torch.uint8) << 3
  code = ((magnitude > 0.25).to(torch.uint8) + (magnitude >= 0.75).to(torch.uint8) +
          (magnitude > 1.25).to(torch.uint8) + (magnitude >= 1.75).to(torch.uint8) +
          (magnitude > 2.5).to(torch.uint8) + (magnitude >= 3.5).to(torch.uint8) +
          (magnitude > 5.0).to(torch.uint8))
  return code | sign


def _codes_to_table(codes: torch.Tensor) -> torch.Tensor:
  table = codes.new_tensor(_FP4_VALUES, dtype=torch.float32)
  return table[codes.long()]


def _pack_qdata(codes: torch.Tensor) -> torch.Tensor:
  packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
  return packed.contiguous().to(torch.uint8).view(torch.float4_e2m1fn_x2)


def _pack_wscales(scales_f8: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
  from ..svdquant.packing import swizzle_fp4_scales
  from .linear import _scale_shape

  flat = swizzle_fp4_scales(scales_f8)
  return flat.view(torch.float8_e4m3fn).reshape(_scale_shape(rows, cols))


def _validate_padded_weight(weight: torch.Tensor) -> tuple[int, int]:
  if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
    raise ValueError("NVFP4 offline packing requires a 2D weight tensor.")
  if weight.dtype != torch.bfloat16:
    raise ValueError(f"NVFP4 offline packing requires bfloat16 weights, got {weight.dtype}.")
  rows, cols = weight.shape
  if rows % 128 != 0 or cols % 256 != 0:
    raise ValueError("NVFP4 offline packing expects N % 128 == 0 and K % 256 == 0, "
                     f"got shape {(rows, cols)}.")
  return rows, cols


def _pack_four_over_six(
  weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Pack weights with the Four Over Six per-16 block scale selection.

  Each 16-value scale group chooses the block scale with the smaller quantized MSE
  between ``M=6`` (``block_amax / 6``) and ``M=4`` (``block_amax / 4``). The weight
  global scale uses the ``6 * 256`` denominator so that the ``M=4`` block scale code
  peaks at ``384 <= 448``, the largest finite UE4M3 value.
  """

  rows, cols = _validate_padded_weight(weight)
  groups = cols // 16
  weight_f32 = weight.float()
  row_amax = weight_f32.abs().amax(dim=1)
  global_scales = _div_rn(row_amax, 6.0 * 256.0)
  inv_global = torch.where(global_scales > 0,
                           _div_rn(torch.ones_like(global_scales), global_scales),
                           torch.zeros_like(global_scales))
  normalized = (weight_f32 * inv_global[:, None]).reshape(rows, groups, 16)
  block_amax = normalized.abs().amax(dim=-1)
  scale6_f8 = _div_rn(block_amax, 6.0).to(torch.float8_e4m3fn)
  scale4_f8 = _div_rn(block_amax, 4.0).to(torch.float8_e4m3fn)
  scale6 = scale6_f8.float()
  scale4 = scale4_f8.float()
  inv6 = torch.where(scale6 > 0, _div_rn(torch.ones_like(scale6), scale6),
                     torch.zeros_like(scale6))
  inv4 = torch.where(scale4 > 0, _div_rn(torch.ones_like(scale4), scale4),
                     torch.zeros_like(scale4))
  codes6 = _e2m1_codes(normalized * inv6[..., None])
  codes4 = _e2m1_codes(normalized * inv4[..., None])
  value6 = _codes_to_table(codes6) * scale6[..., None]
  value4 = _codes_to_table(codes4) * scale4[..., None]
  mse6 = (value6 - normalized).pow(2).mean(dim=-1)
  mse4 = (value4 - normalized).pow(2).mean(dim=-1)
  use4 = mse4 < mse6
  codes = torch.where(use4[..., None], codes4, codes6).reshape(rows, cols)
  scales_f8 = torch.where(use4, scale4_f8, scale6_f8)
  qweight = _pack_qdata(codes)
  wscales = _pack_wscales(scales_f8, rows, cols)
  return qweight, wscales, global_scales


def pack_nvfp4_weight(
  weight: torch.Tensor,
  weight_scale_search: str = "rtn",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Pack a padded BF16 weight into native NVFP4 buffers.

  :param weight: Weight padded to ``N % 128 == 0`` and ``K % 256 == 0``.
  :param weight_scale_search: ``"rtn"`` uses the CUDA kernel's round-to-nearest
    scale; ``"4o6"`` selects per-block ``M=6``/``M=4`` scales offline.
  :returns: ``(qweight, wscales, wglobal_scales)`` buffers for ``NVFP4Linear``.
  """

  if not isinstance(weight_scale_search, str):
    raise TypeError(
      f"weight_scale_search must be a str, got {type(weight_scale_search)}.")
  search = weight_scale_search.lower()
  if search not in WEIGHT_SCALE_SEARCHES:
    raise ValueError(f"Unsupported NVFP4 weight_scale_search {weight_scale_search!r}; "
                     f"expected one of {WEIGHT_SCALE_SEARCHES}.")
  if search == "rtn":
    from ...kernels import fp4_quantize

    return fp4_quantize(weight)
  return _pack_four_over_six(weight)


__all__ = ["WEIGHT_SCALE_SEARCHES", "pack_nvfp4_weight"]
