"""Cache-DiT native MXFP6 quantization, dequantization and block-scaled GEMM operators.

Numerical contract
==================
MXFP6 uses the OCP Microscaling E2M3 encoding: four 6-bit codes are packed into three bytes,
little-endian inside each 24-bit group, and every 32 consecutive K elements share one UE8M0
micro-scale ``2^(code-127)`` (code 127 for an all-zero block).

``fp6_quantize`` maps a BF16 ``[R, K]`` tensor to packed ``uint8 [R, K*3/4]`` qdata and a
canonical CUTLASS 128x128 scale buffer (512 bytes per atom, zero padded to complete row blocks).
``fp6_gemm`` consumes two packed operands plus their canonical scale buffers and runs the SM120
CUTLASS block-scaled MXFP6xMXFP6 collective, returning BF16 with an optional BF16 bias.
``fp6_dequantize`` expands a packed weight and its scales back to dense BF16 for the weight-only
path, where activations remain BF16 and the multiplication uses ``F.linear``.

All three are ordinary ``torch.library`` operators with CUDA and fake implementations, so eager,
``torch.compile(fullgraph=True)`` and CUDA Graph use the same metadata contract. K must be a
multiple of 128 and ``fp6_gemm`` requires N to be a multiple of 128.
"""

import torch

from .cuda_ext import _get_required_ops_module


def _fp6_ops_module():
  """Return the compiled ops module after checking the FP6 entry points.

  :returns: The pybind ``ops`` submodule.
  """

  ops = _get_required_ops_module()
  missing = [
    name for name in ("fp6_quantize", "fp6_dequantize", "fp6_gemm")
    if not hasattr(ops, name)
  ]
  if missing:
    raise RuntimeError(
      f"The loaded cache_dit._C_ops extension is missing {missing}. Rebuild it with "
      "`CACHE_DIT_BUILD_CUDA=1 CACHE_DIT_CUDA_ARCH_LIST=120a bash tools/build_fast.sh "
      "install -e . --no-build-isolation --no-deps`.")
  return ops


def _scale_shape(rows: int, cols: int) -> tuple[int, int]:
  """Return the canonical blocked micro-scale shape.

  :param rows: Logical row count before 128-row padding.
  :param cols: Logical reduction width.
  :returns: Two-dimensional blocked scale shape in bytes.
  """

  return ((rows + 127) // 128 * 32, (cols + 127) // 128 * 16)


def _scale_numel(rows: int, cols: int) -> int:
  """Return the canonical scale byte count for one operand.

  :param rows: Logical row count.
  :param cols: Logical reduction width.
  :returns: Number of scale code bytes.
  """

  return ((rows + 127) // 128) * (cols // 128) * 512


def _validate_quantize_metadata(x: torch.Tensor) -> None:
  """Validate metadata shared by eager and fake quantization.

  :param x: BF16 tensor to quantize.
  """

  if x.dtype != torch.bfloat16:
    raise ValueError(f"cache-dit FP6 quantization expects bfloat16, got {x.dtype}.")
  if x.dim() != 2:
    raise ValueError(f"cache-dit FP6 quantization expects a 2D tensor, got {tuple(x.shape)}.")
  if x.shape[0] == 0 or x.shape[1] == 0:
    raise ValueError("cache-dit FP6 quantization does not accept empty tensors.")
  if x.shape[1] % 128 != 0:
    raise ValueError("cache-dit FP6 quantization requires K % 128 == 0, "
                     f"got {x.shape[1]}.")


def _call_fp6_quantize(x: torch.Tensor, qdata: torch.Tensor, scales: torch.Tensor) -> None:
  """Bridge functional quantization to the out-param extension.

  :param x: Contiguous BF16 input.
  :param qdata: Packed E2M3 destination.
  :param scales: Canonical UE8M0 scale destination.
  """

  _fp6_ops_module().fp6_quantize(x, qdata, scales)


torch.library.define(
  "cache_dit_cuda_ops::fp6_quantize",
  "(Tensor x) -> (Tensor, Tensor)",
)


@torch.library.impl("cache_dit_cuda_ops::fp6_quantize", "CUDA")
def _fp6_quantize(x: torch.Tensor):
  _validate_quantize_metadata(x)
  x = x.contiguous()
  rows, cols = x.shape
  qdata = torch.empty((rows, cols * 3 // 4), dtype=torch.uint8, device=x.device)
  scales = torch.empty(_scale_shape(rows, cols), dtype=torch.uint8, device=x.device)
  _call_fp6_quantize(x, qdata, scales)
  return qdata, scales


@torch.library.register_fake("cache_dit_cuda_ops::fp6_quantize")
def _fake_fp6_quantize(x: torch.Tensor):
  _validate_quantize_metadata(x)
  rows, cols = x.shape
  return (
    x.new_empty((rows, cols * 3 // 4), dtype=torch.uint8),
    x.new_empty(_scale_shape(rows, cols), dtype=torch.uint8),
  )


def fp6_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantize a BF16 tensor to packed MXFP6 E2M3 codes and UE8M0 block scales.

  :param x: BF16 tensor ``[R, K]`` with ``K % 128 == 0``.
  :returns: ``(qdata, scales)``. ``qdata`` is ``uint8 [R, K*3/4]``; ``scales`` is the canonical
    CUTLASS blocked ``uint8`` buffer with one UE8M0 code per 32 K elements and zero padding to
    complete 128-row scale atoms.
  """

  return torch.ops.cache_dit_cuda_ops.fp6_quantize(x)


def _validate_dequantize_metadata(qdata: torch.Tensor, scales: torch.Tensor) -> tuple[int, int]:
  """Validate packed weight metadata and return logical ``(rows, cols)``."""

  if qdata.dtype != torch.uint8 or scales.dtype != torch.uint8:
    raise ValueError("cache-dit FP6 dequantization expects uint8 packed qdata and scales.")
  if qdata.dim() != 2:
    raise ValueError("cache-dit FP6 dequantization expects 2D packed qdata.")
  if qdata.shape[0] == 0 or qdata.shape[1] == 0:
    raise ValueError("cache-dit FP6 dequantization does not accept empty tensors.")
  if qdata.shape[1] % 3 != 0:
    raise ValueError("cache-dit FP6 dequantization expects packed width K*3/4.")
  rows = qdata.shape[0]
  cols = qdata.shape[1] // 3 * 4
  if cols % 128 != 0:
    raise ValueError("cache-dit FP6 dequantization requires K % 128 == 0.")
  if scales.numel() != _scale_numel(rows, cols):
    raise ValueError("cache-dit FP6 dequantization scale buffer does not match the packed "
                     "weight shape.")
  return rows, cols


def _call_fp6_dequantize(qdata: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
  """Bridge functional dequantization to the out-param extension."""

  _fp6_ops_module().fp6_dequantize(qdata, scales, out)


torch.library.define(
  "cache_dit_cuda_ops::fp6_dequantize",
  "(Tensor qdata, Tensor scales) -> Tensor",
)


@torch.library.impl("cache_dit_cuda_ops::fp6_dequantize", "CUDA")
def _fp6_dequantize(qdata: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
  rows, cols = _validate_dequantize_metadata(qdata, scales)
  qdata = qdata.contiguous()
  scales = scales.contiguous()
  out = torch.empty((rows, cols), dtype=torch.bfloat16, device=qdata.device)
  _call_fp6_dequantize(qdata, scales, out)
  return out


@torch.library.register_fake("cache_dit_cuda_ops::fp6_dequantize")
def _fake_fp6_dequantize(qdata: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
  rows, cols = _validate_dequantize_metadata(qdata, scales)
  return qdata.new_empty((rows, cols), dtype=torch.bfloat16)


def fp6_dequantize(qdata: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
  """Expand packed MXFP6 weights and micro-scales back to dense BF16.

  :param qdata: Packed E2M3 codes ``[R, K*3/4]`` uint8.
  :param scales: Canonical UE8M0 scale buffer for the same logical shape.
  :returns: BF16 tensor ``[R, K]`` with each code multiplied by its 32-wide block scale.
  """

  return torch.ops.cache_dit_cuda_ops.fp6_dequantize(qdata, scales)


def _validate_gemm_metadata(a: torch.Tensor, b: torch.Tensor, a_scales: torch.Tensor,
                            b_scales: torch.Tensor, bias: torch.Tensor | None) -> None:
  """Validate metadata shared by eager and fake FP6 GEMM."""

  if a.dtype != torch.uint8 or b.dtype != torch.uint8:
    raise ValueError("cache-dit FP6 GEMM expects uint8 packed A and B.")
  if a.dim() != 2 or b.dim() != 2:
    raise ValueError("cache-dit FP6 GEMM expects 2D A and B.")
  if a.shape[0] == 0 or b.shape[0] == 0 or a.shape[1] == 0:
    raise ValueError("cache-dit FP6 GEMM does not accept empty operands.")
  if a.shape[1] % 3 != 0:
    raise ValueError("cache-dit FP6 GEMM requires packed A width K*3/4.")
  rows = a.shape[0]
  out_channels = b.shape[0]
  cols = a.shape[1] // 3 * 4
  if b.shape[1] != a.shape[1]:
    raise ValueError("cache-dit FP6 GEMM inner dimensions do not match.")
  if cols % 128 != 0:
    raise ValueError("cache-dit FP6 GEMM requires K % 128 == 0.")
  if out_channels % 128 != 0:
    raise ValueError("cache-dit FP6 GEMM requires N % 128 == 0.")
  if a_scales.dtype != torch.uint8 or b_scales.dtype != torch.uint8:
    raise ValueError("cache-dit FP6 GEMM micro-scales must be uint8 UE8M0 codes.")
  if a_scales.numel() != _scale_numel(rows, cols):
    raise ValueError("cache-dit FP6 GEMM A scale buffer does not match the operand shape.")
  if b_scales.numel() != _scale_numel(out_channels, cols):
    raise ValueError("cache-dit FP6 GEMM B scale buffer does not match the operand shape.")
  if bias is not None and (bias.dtype != torch.bfloat16 or bias.shape != (out_channels, )):
    raise ValueError("cache-dit FP6 GEMM bias must be bfloat16 with shape [N].")


def _call_fp6_gemm(a: torch.Tensor, b: torch.Tensor, a_scales: torch.Tensor,
                   b_scales: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor) -> None:
  """Bridge functional block-scaled GEMM to the out-param extension."""

  _fp6_ops_module().fp6_gemm(a, b, a_scales, b_scales, bias, out)


torch.library.define(
  "cache_dit_cuda_ops::fp6_gemm",
  "(Tensor a, Tensor b, Tensor a_scales, Tensor b_scales, Tensor? bias) -> Tensor",
)


@torch.library.impl("cache_dit_cuda_ops::fp6_gemm", "CUDA")
def _fp6_gemm(a: torch.Tensor, b: torch.Tensor, a_scales: torch.Tensor, b_scales: torch.Tensor,
              bias: torch.Tensor | None) -> torch.Tensor:
  _validate_gemm_metadata(a, b, a_scales, b_scales, bias)
  if not a.is_contiguous() or not b.is_contiguous() or not a_scales.is_contiguous() or not (
      b_scales.is_contiguous()):
    a, b = a.contiguous(), b.contiguous()
    a_scales, b_scales = a_scales.contiguous(), b_scales.contiguous()
  if bias is not None and not bias.is_contiguous():
    bias = bias.contiguous()
  out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16, device=a.device)
  _call_fp6_gemm(a, b, a_scales, b_scales, bias, out)
  return out


@torch.library.register_fake("cache_dit_cuda_ops::fp6_gemm")
def _fake_fp6_gemm(a: torch.Tensor, b: torch.Tensor, a_scales: torch.Tensor,
                   b_scales: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
  _validate_gemm_metadata(a, b, a_scales, b_scales, bias)
  return a.new_empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16)


def fp6_gemm(a: torch.Tensor,
             b: torch.Tensor,
             a_scales: torch.Tensor,
             b_scales: torch.Tensor,
             bias: torch.Tensor | None = None) -> torch.Tensor:
  """Compute the block-scaled MXFP6xMXFP6 GEMM from packed operands and micro-scales.

  :param a: Packed E2M3 activation codes ``[M, K*3/4]`` uint8.
  :param b: Packed E2M3 weight codes ``[N, K*3/4]`` uint8; stored row-major like
    ``torch.nn.Linear.weight``.
  :param a_scales: Canonical activation UE8M0 scale buffer.
  :param b_scales: Canonical weight UE8M0 scale buffer.
  :param bias: Optional BF16 bias ``[N]``.
  :returns: BF16 output ``[M, N]``.
  """

  return torch.ops.cache_dit_cuda_ops.fp6_gemm(a, b, a_scales, b_scales, bias)


__all__ = ["fp6_gemm", "fp6_quantize", "fp6_dequantize"]
