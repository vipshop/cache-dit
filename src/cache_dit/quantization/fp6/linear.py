"""Native MXFP6 linear modules: weight-only and block-scaled W6A6."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ...kernels import fp6_dequantize
from ...kernels import fp6_gemm
from ...kernels import fp6_quantize
from ..native_guard import NativeQuantizedLinearMixin


def _pad_to(value: int, multiple: int) -> int:
  return (value + multiple - 1) // multiple * multiple


def _resolve_quantize_device(weight: torch.Tensor,
                             quantize_device: torch.device | str | None) -> torch.device:
  """Resolve the device used for the one-time FP6 weight quantization."""

  if quantize_device is not None:
    return torch.device(quantize_device)
  if weight.is_cuda:
    return weight.device
  if torch.cuda.is_available():
    return torch.device("cuda")
  return weight.device


def _quantize_padded_weight(weight: torch.Tensor, out_features: int, in_features: int,
                            quantize_device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
  """Pad a BF16 weight to the 128-aligned kernel geometry and pack it to MXFP6."""

  if quantize_device.type != "cuda":
    raise RuntimeError("cache-dit native FP6 quantization requires a CUDA device.")
  padded = weight.detach().to(device=quantize_device, dtype=torch.bfloat16).contiguous()
  padded_out = _pad_to(out_features, 128)
  padded_in = _pad_to(in_features, 128)
  padded = F.pad(padded, (0, padded_in - in_features, 0, padded_out - out_features))
  return fp6_quantize(padded)


class FP6Linear(NativeQuantizedLinearMixin, nn.Module):
  """Weight-only native MXFP6 replacement for ``torch.nn.Linear``.

  Weights are stored as packed E2M3 codes with canonical UE8M0 per-32 K block scales. Activations
  stay in BF16: each forward expands the packed weight with the native dequantization kernel and
  calls ``F.linear``. Inputs and outputs are padded to the 128-aligned kernel geometry and sliced
  back to the logical feature sizes.
  """

  _cache_dit_immutable_state = frozenset({"qweight", "wscales"})

  def __init__(
    self,
    in_features: int,
    out_features: int,
    bias: bool = True,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
  ) -> None:
    """Initialize an empty packed MXFP6 weight-only module.

    :param in_features: Logical input width.
    :param out_features: Logical output width.
    :param bias: Whether to keep a BF16 bias.
    :param torch_dtype: Bias dtype; only bfloat16 is supported.
    :param device: Buffer device; CPU when omitted.
    """

    super().__init__()
    if torch_dtype != torch.bfloat16:
      raise ValueError("FP6Linear currently requires torch_dtype=torch.bfloat16.")
    if device is None:
      device = torch.device("cpu")
    self.in_features = in_features
    self.out_features = out_features
    self.quantized_in_features = _pad_to(in_features, 128)
    self.quantized_out_features = _pad_to(out_features, 128)
    kp, np_ = self.quantized_in_features, self.quantized_out_features
    self.register_buffer(
      "qweight",
      torch.empty((np_, kp * 3 // 4), dtype=torch.uint8, device=device),
      persistent=False,
    )
    self.register_buffer(
      "wscales",
      torch.empty(((np_ + 127) // 128 * 32, (kp + 127) // 128 * 16),
                  dtype=torch.uint8,
                  device=device),
      persistent=False,
    )
    self.bias = nn.Parameter(torch.zeros(np_, dtype=torch_dtype, device=device),
                             requires_grad=False) if bias else None
    self._is_inner_quantized = True
    self._cache_dit_native_buffers_ready = False

  @classmethod
  def from_linear_meta(cls, linear: nn.Linear) -> "FP6Linear":
    """Build an empty FP6 weight-only module from a float linear without reading weights.

    :param linear: Float linear whose geometry is copied.
    :returns: An empty module on the source weight device.
    """

    if not isinstance(linear, nn.Linear):
      raise TypeError(f"FP6Linear.from_linear_meta expects nn.Linear, got {type(linear)}.")
    module = cls(linear.in_features,
                 linear.out_features,
                 bias=linear.bias is not None,
                 device=linear.weight.device)
    module._is_inner_quantized = True
    return module

  @classmethod
  def from_linear(
    cls,
    linear: nn.Linear,
    *,
    quantize_device: torch.device | str | None = None,
  ) -> "FP6Linear":
    """Quantize a BF16 linear weight once into MXFP6 weight-only storage.

    :param linear: Source linear layer.
    :param quantize_device: Device for the one-time weight quantization. Defaults to the weight
      device when it is CUDA, otherwise the current CUDA device when available.
    :returns: Packed ``FP6Linear`` on the source weight's device.
    """

    if not isinstance(linear, nn.Linear):
      raise TypeError(f"FP6Linear.from_linear expects nn.Linear, got {type(linear)}.")
    weight = linear.weight.detach()
    if weight.dim() != 2:
      raise ValueError("cache-dit FP6 weight-only quantization requires a 2D linear weight.")
    if weight.dtype != torch.bfloat16:
      raise ValueError("cache-dit FP6 weight-only quantization requires bfloat16 weights, "
                       f"got {weight.dtype}.")
    out_features, in_features = weight.shape
    compute_device = _resolve_quantize_device(weight, quantize_device)
    module = cls(in_features, out_features, bias=linear.bias is not None, device=weight.device)
    qweight, scales = _quantize_padded_weight(weight, out_features, in_features, compute_device)
    module.qweight.copy_(qweight.to(weight.device))
    module.wscales.copy_(scales.to(weight.device))
    if linear.bias is not None:
      module.bias.data.zero_()
      module.bias.data[:out_features].copy_(linear.bias.detach().to(device=weight.device,
                                                                    dtype=torch.bfloat16))
    module._is_inner_quantized = True
    module.mark_native_buffers_ready()
    return module

  def dequantize_weight(self) -> torch.Tensor:
    """Reconstruct the logical dense weight for diagnostics.

    :returns: BF16 weight ``[out_features, in_features]``.
    """

    dense = fp6_dequantize(self.qweight, self.wscales)
    return dense[:self.out_features, :self.in_features]

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Expand the packed weight to BF16 and run ``F.linear``.

    :param x: BF16 activation whose last dimension equals ``in_features``.
    :returns: BF16 output with ``out_features`` channels and the same leading shape as ``x``.
    """

    if x.dtype != torch.bfloat16:
      raise ValueError(f"FP6Linear expects bfloat16 activations, got {x.dtype}.")
    if self.qweight.dtype != torch.uint8 or self.wscales.dtype != torch.uint8:
      raise RuntimeError("FP6Linear packed buffers were cast after quantization; do not call "
                         "`.to(dtype)` on a quantized module.")
    shape = x.shape
    rows = x.numel() // shape[-1]
    if rows == 0:
      return x.new_empty((*shape[:-1], self.out_features))
    flat = x.reshape(rows, shape[-1])
    if self.quantized_in_features != self.in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - self.in_features))
    weight = fp6_dequantize(self.qweight, self.wscales)
    out = F.linear(flat, weight, self.bias)
    return out[:, :self.out_features].reshape(*shape[:-1], self.out_features)


class FP6W6A6Linear(NativeQuantizedLinearMixin, nn.Module):
  """Block-scaled MXFP6 W6A6 replacement for ``torch.nn.Linear``.

  Both the weight and dynamically quantized activation use packed E2M3 codes with one UE8M0 micro-
  scale per 32 K elements. The forward pass quantizes the smoothed activation rows with the native
  producer and runs the SM120 CUTLASS block-scaled collective; no standalone BF16 GEMM or blockwise
  promotion pass is used.
  """

  _cache_dit_immutable_state = frozenset({"qweight", "wscales"})

  def __init__(
    self,
    in_features: int,
    out_features: int,
    bias: bool = True,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
  ) -> None:
    """Initialize an empty packed MXFP6 W6A6 module.

    :param in_features: Logical input width.
    :param out_features: Logical output width.
    :param bias: Whether to keep a BF16 bias.
    :param torch_dtype: Bias dtype; only bfloat16 is supported.
    :param device: Buffer device; CPU when omitted.
    """

    super().__init__()
    if torch_dtype != torch.bfloat16:
      raise ValueError("FP6W6A6Linear currently requires torch_dtype=torch.bfloat16.")
    if device is None:
      device = torch.device("cpu")
    self.in_features = in_features
    self.out_features = out_features
    self.quantized_in_features = _pad_to(in_features, 128)
    self.quantized_out_features = _pad_to(out_features, 128)
    kp, np_ = self.quantized_in_features, self.quantized_out_features
    self.register_buffer(
      "qweight",
      torch.empty((np_, kp * 3 // 4), dtype=torch.uint8, device=device),
      persistent=False,
    )
    self.register_buffer(
      "wscales",
      torch.empty(((np_ + 127) // 128 * 32, (kp + 127) // 128 * 16),
                  dtype=torch.uint8,
                  device=device),
      persistent=False,
    )
    self.bias = nn.Parameter(torch.zeros(np_, dtype=torch_dtype, device=device),
                             requires_grad=False) if bias else None
    self._is_inner_quantized = True
    self._cache_dit_native_buffers_ready = False

  @classmethod
  def from_linear_meta(cls, linear: nn.Linear) -> "FP6W6A6Linear":
    """Build an empty FP6 W6A6 module from a float linear without reading weights.

    :param linear: Float linear whose geometry is copied.
    :returns: An empty module on the source weight device.
    """

    if not isinstance(linear, nn.Linear):
      raise TypeError(f"FP6W6A6Linear.from_linear_meta expects nn.Linear, got {type(linear)}.")
    module = cls(linear.in_features,
                 linear.out_features,
                 bias=linear.bias is not None,
                 device=linear.weight.device)
    module._is_inner_quantized = True
    return module

  @classmethod
  def from_linear(
    cls,
    linear: nn.Linear,
    *,
    quantize_device: torch.device | str | None = None,
  ) -> "FP6W6A6Linear":
    """Quantize a BF16 linear weight once into block-scaled MXFP6 storage.

    :param linear: Source linear layer.
    :param quantize_device: Device for the one-time weight quantization.
    :returns: Packed ``FP6W6A6Linear`` on the source weight's device.
    """

    if not isinstance(linear, nn.Linear):
      raise TypeError(f"FP6W6A6Linear.from_linear expects nn.Linear, got {type(linear)}.")
    weight = linear.weight.detach()
    if weight.dim() != 2:
      raise ValueError("cache-dit FP6 W6A6 quantization requires a 2D linear weight.")
    if weight.dtype != torch.bfloat16:
      raise ValueError("cache-dit FP6 W6A6 quantization requires bfloat16 weights, "
                       f"got {weight.dtype}.")
    out_features, in_features = weight.shape
    compute_device = _resolve_quantize_device(weight, quantize_device)
    module = cls(in_features, out_features, bias=linear.bias is not None, device=weight.device)
    qweight, scales = _quantize_padded_weight(weight, out_features, in_features, compute_device)
    module.qweight.copy_(qweight.to(weight.device))
    module.wscales.copy_(scales.to(weight.device))
    if linear.bias is not None:
      module.bias.data.zero_()
      module.bias.data[:out_features].copy_(linear.bias.detach().to(device=weight.device,
                                                                    dtype=torch.bfloat16))
    module._is_inner_quantized = True
    module.mark_native_buffers_ready()
    return module

  def quantize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an activation with this layer's padded K geometry.

    :param x: BF16 activation tensor ``[..., K]``.
    :returns: ``(qact, scales)`` packed E2M3 codes and canonical UE8M0 scales.
    """

    shape = x.shape
    rows = x.numel() // shape[-1]
    flat = x.reshape(rows, shape[-1])
    if self.quantized_in_features != self.in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - self.in_features))
    return fp6_quantize(flat)

  def dequantize_weight(self) -> torch.Tensor:
    """Reconstruct the logical dense weight for diagnostics.

    :returns: BF16 weight ``[out_features, in_features]``.
    """

    dense = fp6_dequantize(self.qweight, self.wscales)
    return dense[:self.out_features, :self.in_features]

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Quantize activations dynamically and run the block-scaled MXFP6 GEMM.

    :param x: BF16 activation whose last dimension equals ``in_features``.
    :returns: BF16 output with ``out_features`` channels and the same leading shape as ``x``.
    """

    if x.dtype != torch.bfloat16:
      raise ValueError(f"FP6W6A6Linear expects bfloat16 activations, got {x.dtype}.")
    if self.qweight.dtype != torch.uint8 or self.wscales.dtype != torch.uint8:
      raise RuntimeError("FP6W6A6Linear packed buffers were cast after quantization; do not call "
                         "`.to(dtype)` on a quantized module.")
    shape = x.shape
    rows = x.numel() // shape[-1]
    if rows == 0:
      return x.new_empty((*shape[:-1], self.out_features))
    qact, scales = self.quantize_input(x)
    out = fp6_gemm(qact, self.qweight, scales, self.wscales, bias=self.bias)
    return out[:rows, :self.out_features].reshape(*shape[:-1], self.out_features)


__all__ = ["FP6Linear", "FP6W6A6Linear"]
