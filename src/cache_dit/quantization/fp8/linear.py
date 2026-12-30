"""Online quantize + W8A8 linear layer backed by cache-dit's native operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ...kernels import fp8_gemm
from ...kernels import fp8_gemm_weight_only
from ...kernels import fp8_quantize
from ...kernels.fp8 import fp8_quantize_torch
from ...logger import init_logger
from ..native_guard import NativeQuantizedLinearMixin

logger = init_logger(__name__)


def fp8_weight_scale_shape(out_features: int, in_features: int, mode: str) -> tuple[int, ...]:
  """Return the weight-scale shape for one FP8 granularity.

  :param out_features: Linear output width.
  :param in_features: Linear input width.
  :param mode: FP8 granularity.
  :returns: Weight-scale shape.
  """

  if mode == "per_row":
    return (out_features, )
  if mode == "per_tensor":
    return (1, )
  if mode == "per_block":
    return ((out_features + 127) // 128, (in_features + 127) // 128)
  raise ValueError(f"Unsupported cache-dit FP8 granularity: {mode!r}.")


def _expand_block_scale(scale: torch.Tensor, rows: int, cols: int, is_weight: bool) -> torch.Tensor:
  """Expand a per-block scale table to a dense 2D tensor.

  :param scale: Block scale table.
  :param rows: Dense row count.
  :param cols: Dense column count.
  :param is_weight: Whether the scale uses the ``128 x 128`` weight layout.
  :returns: Dense FP32 scale tensor.
  """

  if is_weight:
    expanded = scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    return expanded[:rows, :cols]
  expanded = scale.repeat_interleave(128, dim=1)
  return expanded[:, :cols]


class QW8A8Linear(NativeQuantizedLinearMixin, nn.Module):
  """Online W8A8 E4M3 replacement for ``torch.nn.Linear``.

  Both weights and activations use the same quantization convention: each scale
  is ``amax / 448``, qdata is ``satfinite_e4m3(x / scale)``, and dequantization
  is ``qdata * scale``. Unlike NVFP4, there is only one FP32 scale level. The
  three modes share the math but differ in scale granularity: per-token/output-
  channel, per-tensor, or 1x128 activation and 128x128 weight blocks.

  Lifecycle and shape contract
  ----------------------------
  :meth:`from_linear` quantizes the weight once. Before quantization it zero-pads
  BF16 weight and bias to the mode's required dimensions, so arbitrary input and
  output widths are supported without a per-forward weight repack:

  * per-row/per-tensor: quantized K/N align to 16/8 for the CUTLASS collective;
  * per-block: quantized K/N align to 128/128 for blockwise scale layouts.

  :meth:`forward` flattens leading dimensions to ``[M,K]``, pads activation K if
  needed, dynamically quantizes it, calls :func:`cache_dit.kernels.fp8_gemm`, and
  slices output N back to ``out_features``. Padding qdata, padding scales and
  padding bias are zero, so this does not change the original output region.
  Eager uses the custom CUDA quantizer; compile uses the equivalent pure-PyTorch
  quantizer to keep reduction/pointwise operations visible to Inductor. GEMM uses
  the CUTLASS collective by default; ``fp8_gemm(use_native=False)`` is the
  per-row/per-tensor ``torch._scaled_mm`` reference path.

  ``qweight`` and ``wscales`` are non-persistent derived buffers: they are
  rebuilt from a BF16 checkpoint instead of being serialized as an unlabelled
  quantized state. ``bias`` remains BF16 and requires no gradient. Moving devices
  is supported, but calling ``.to(dtype=...)`` on the quantized module is not:
  casting qdata or FP32 scales would invalidate the layout and numerical recipe.
  :meth:`dequantize_weight` is only a diagnostic approximation and also depads
  the stored weight to the original shape.
  """

  _weight_only_layout = False
  _cache_dit_immutable_state = frozenset({"qweight", "wscales"})

  def __init__(
    self,
    in_features: int,
    out_features: int,
    mode: str = "per_row",
    bias: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
  ) -> None:
    """Initialize an empty native FP8 linear.

    :param in_features: Logical input width.
    :param out_features: Logical output width.
    :param mode: ``per_row``, ``per_tensor`` or ``per_block``.
    :param bias: Whether to allocate a BF16 bias.
    :param device: Buffer device.
    :param dtype: Bias dtype; only bfloat16 is supported by the kernels.
    """

    super().__init__()
    if dtype != torch.bfloat16:
      raise ValueError(f"QW8A8Linear requires bfloat16, got {dtype}.")
    self.in_features = in_features
    self.out_features = out_features
    self.mode = mode
    if mode == "per_block":
      k_multiple, n_multiple = 128, 128
    elif self._weight_only_layout:
      k_multiple, n_multiple = 64, 128
    else:
      k_multiple, n_multiple = 16, 8
    self.quantized_in_features = (in_features + k_multiple - 1) // k_multiple * k_multiple
    self.quantized_out_features = (out_features + n_multiple - 1) // n_multiple * n_multiple
    self.register_buffer(
      "qweight",
      torch.empty((self.quantized_out_features, self.quantized_in_features),
                  dtype=torch.float8_e4m3fn,
                  device=device),
      persistent=False,
    )
    self.register_buffer(
      "wscales",
      torch.empty(
        fp8_weight_scale_shape(self.quantized_out_features, self.quantized_in_features, mode),
        dtype=torch.float32,
        device=device,
      ),
      persistent=False,
    )
    self.bias = nn.Parameter(torch.empty(self.quantized_out_features, dtype=dtype, device=device),
                             requires_grad=False) if bias else None
    self._cache_dit_native_buffers_ready = False

  @classmethod
  def from_linear_meta(cls, linear: nn.Linear, mode: str) -> "QW8A8Linear":
    """Build an empty FP8 module from a float linear without reading its weights.

    :param linear: Float linear whose geometry is copied.
    :param mode: ``per_row``, ``per_tensor`` or ``per_block``.
    :returns: An empty module on the source weight device, suitable for checkpoint loading.
    """

    if not isinstance(linear, nn.Linear):
      raise TypeError(f"QW8A8Linear.from_linear_meta expects nn.Linear, got {type(linear)}.")
    module = cls(
      in_features=linear.in_features,
      out_features=linear.out_features,
      mode=mode,
      bias=linear.bias is not None,
      device=linear.weight.device,
      dtype=torch.bfloat16,
    )
    module._is_inner_quantized = True
    return module

  @classmethod
  def from_linear(
    cls,
    linear: nn.Linear,
    mode: str,
    *,
    quantize_device: torch.device | str | None = None,
  ) -> "QW8A8Linear":
    """Pad and quantize a BF16 Linear weight once, then build the runtime module.

    Padding is deliberately done in BF16 before ``fp8_quantize``. A padded row,
    column, or 128x128 block therefore has amax zero, scale zero and qdata zero;
    its bias is also explicitly initialized to zero. This is stronger and simpler
    than padding only at GEMM time: both weight quantization and every later
    activation/GEMM call see one consistent padded layout. The public logical
    ``in_features/out_features`` remain unchanged and are used to depad output
    and diagnostic dequantization.

    :param linear: Source layer with a 2D BF16 weight. Any positive K/N is
      accepted; alignment is handled by ``quantized_in/out_features``.
    :param mode: ``per_row``, ``per_tensor`` or ``per_block``. Per-row weight
      scales are per output channel; per-block uses 128x128 weight blocks.
    :param quantize_device: Device for the one-time reduction and E4M3 cast;
      defaults to the weight device, or current CUDA for a CPU source. Buffers
      are copied back to the original weight device afterward.
    :returns: An online W8A8 module whose qweight/scales are derived,
      non-persistent buffers. No calibrated or serialized FP8 checkpoint is
      produced.
    """

    if not isinstance(linear, nn.Linear):
      raise TypeError(f"QW8A8Linear.from_linear expects nn.Linear, got {type(linear)}.")
    weight = linear.weight.detach()
    if weight.dim() != 2:
      raise ValueError("FP8 quantization requires a 2D linear weight.")
    if weight.dtype != torch.bfloat16:
      raise ValueError(f"cache-dit FP8 requires bfloat16 weights, got {weight.dtype}.")
    out_features, in_features = weight.shape
    if quantize_device is None:
      quantize_device = weight.device if weight.is_cuda else torch.device("cuda")

    module = cls(
      in_features=in_features,
      out_features=out_features,
      mode=mode,
      bias=linear.bias is not None,
      device=weight.device,
      dtype=torch.bfloat16,
    )
    quant_weight = weight.to(device=quantize_device, dtype=torch.bfloat16).contiguous()
    pad_in = module.quantized_in_features - in_features
    pad_out = module.quantized_out_features - out_features
    if pad_in or pad_out:
      quant_weight = F.pad(quant_weight, (0, pad_in, 0, pad_out))
    qweight, wscales = fp8_quantize(quant_weight, mode=mode, is_weight=True)
    module.qweight.copy_(qweight.to(weight.device))
    module.wscales.copy_(wscales.to(weight.device))
    if linear.bias is not None:
      module.bias.data.zero_()
      module.bias.data[:out_features].copy_(linear.bias.detach().to(device=weight.device,
                                                                    dtype=torch.bfloat16))
    module._is_inner_quantized = True
    module.mark_native_buffers_ready()
    return module

  def forward_quant(
    self,
    qx: torch.Tensor,
    sx: torch.Tensor,
    leading_shape: tuple[int, ...],
    activation: str | None = None,
  ) -> torch.Tensor:
    """Evaluate a padded W8A8 GEMM from an already quantized activation.

    :param qx: E4M3 activation ``[M, quantized_in_features]``.
    :param sx: FP32 scales matching this layer's granularity.
    :param leading_shape: Original activation dimensions before flattening.
    :param activation: Optional exact/tanh GELU epilogue.
    :returns: BF16 output with its original leading dimensions and logical width.
    """

    out = fp8_gemm(qx,
                   self.qweight,
                   sx,
                   self.wscales,
                   bias=self.bias,
                   mode=self.mode,
                   activation=activation)
    out = out[:, :self.out_features]
    return out.reshape(*leading_shape, self.out_features)

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    """Dynamically quantize activation and evaluate padded W8A8 GEMM.

    The steps are ``[... ,K] -> flatten [M,K] -> zero-pad K -> FP8 quantize ->
    CUTLASS GEMM -> depad N -> restore leading dimensions``. Weight qdata and
    scales are reused from ``from_linear``; only activation amax/qdata are
    produced here. The scale granularity follows ``self.mode``, so per-block
    activation uses 1x128 scales while the cached weight uses 128x128 scales.

    :param x: BF16 activation ``[..., in_features]`` on CUDA. Arbitrary leading
      dimensions and unaligned K are accepted.
    :param activation: Optional ``gelu`` or ``gelu_tanh`` GEMM epilogue.
    :returns: BF16 output ``[..., out_features]``. Padding columns never leak
      into the public shape.
    """

    qx, sx = self.quantize_input(x)
    return self.forward_quant(qx, sx, x.shape[:-1], activation=activation)

  def quantize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the full local input with the layer's K alignment and scale granularity.

    :param x: BF16 activation ``[..., in_features]`` on CUDA.
    :returns: ``(qx, sx)`` quantized E4M3 activation and FP32 scale tensor.
    """
    if x.dtype != torch.bfloat16:
      raise ValueError(f"QW8A8Linear expects bfloat16 activations, got {x.dtype}.")
    if self.qweight.dtype != torch.float8_e4m3fn or self.wscales.dtype != torch.float32:
      raise RuntimeError("QW8A8Linear buffers were cast after quantization; do not call "
                         "`.to(dtype)` on a quantized module.")
    flat = x.reshape(-1, self.in_features)
    if flat.size(0) == 0:
      qx = flat.new_empty((0, self.quantized_in_features), dtype=torch.float8_e4m3fn)
      sx_shapes = {"per_block": (0, self.quantized_in_features // 128), "per_tensor": (1, )}
      sx = flat.new_zeros(sx_shapes.get(self.mode, (0, )), dtype=torch.float32)
      return qx, sx
    if self.quantized_in_features != self.in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - self.in_features))
    # Inductor can fuse the pure PyTorch quantizer with neighboring operations.
    if torch.compiler.is_compiling():
      return fp8_quantize_torch(flat, mode=self.mode)
    return fp8_quantize(flat, mode=self.mode)

  def build_fp8_gather_payload(self, x: torch.Tensor) -> Fp8GatherPayload:
    """Quantize a local sequence shard into an ``Fp8GatherPayload`` for FP8 AllGather.

    :param x: Local BF16 activation shard ``[..., in_features]``.
    :returns: ``Fp8GatherPayload`` containing E4M3 quantized activations, FP32 scales, and mode.
    """
    if self.mode not in ("per_row", "per_block"):
      raise ValueError(
        f"Pre-quantized FP8 AllGather requires per_row or per_block mode, got {self.mode!r}.")
    from ...distributed.tensor_parallel.collectives import Fp8GatherPayload

    qx, sx = self.quantize_input(x)
    return Fp8GatherPayload(qx=qx, sx=sx, mode=self.mode)

  def tp_overlap_spec(self, collective: str) -> TpOverlapLayerSpec | None:
    """Return the SM120 overlap spec for ``collective`` from geometry and mode alone."""

    from ...distributed.tensor_parallel.layers import TpOverlapLayerSpec

    return TpOverlapLayerSpec(
      n_pad=self.quantized_out_features,
      k_pad=self.quantized_in_features,
      mode=self.mode,
      collective=collective,
    )

  def forward_overlap_colwise(
    self,
    x_local: torch.Tensor,
    plan: int,
    global_m: int,
    batch_size: int,
  ) -> torch.Tensor:
    """Evaluate colwise FP8 AllGather + GEMM overlap and add local bias."""

    from ...kernels import gc_tp as gc_tp_ops

    qx, sx = self.quantize_input(x_local)
    padded = gc_tp_ops.gc_tp_fp8_allgather_gemm(qx, self.qweight, sx, self.wscales, plan, global_m,
                                                batch_size)
    out = padded[:, :self.out_features].reshape(batch_size, global_m, self.out_features)
    return out if self.bias is None else out + self.bias[:self.out_features]

  def forward_overlap_rowwise_quant(
    self,
    qx: torch.Tensor,
    sx: torch.Tensor,
    leading_shape: tuple[int, ...],
    plan: int,
    *,
    geom: SequenceShardGeometry | None = None,
  ) -> torch.Tensor:
    """Evaluate pre-quantized rowwise W8A8 GEMM + AR/RS overlap without adding bias."""

    from ...kernels import gc_tp as gc_tp_ops

    if geom is not None:
      padded = gc_tp_ops.gc_tp_fp8_scaled_gemm_reducescatter(qx, self.qweight, sx, self.wscales,
                                                             plan, geom.batch_size,
                                                             geom.local_seq_len)
      return padded[:, :self.out_features].reshape(geom.batch_size, geom.local_seq_len,
                                                   self.out_features)
    padded = gc_tp_ops.gc_tp_fp8_scaled_gemm_allreduce(qx, self.qweight, sx, self.wscales, plan)
    return padded[:, :self.out_features].reshape(*leading_shape, self.out_features)

  def forward_overlap_rowwise(
    self,
    local_x: torch.Tensor,
    plan: int,
    *,
    geom: SequenceShardGeometry | None = None,
  ) -> torch.Tensor:
    """Evaluate rowwise W8A8 GEMM + AR/RS overlap."""

    qx, sx = self.quantize_input(local_x)
    return self.forward_overlap_rowwise_quant(qx, sx, local_x.shape[:-1], plan, geom=geom)

  def dequantize_weight(self) -> torch.Tensor:
    """Reconstruct the dense FP32-equivalent weight for diagnostics.

    :returns: Dequantized BF16 weight ``[out_features, in_features]``.
    """

    weight = self.qweight.float()
    if self.mode == "per_row":
      weight = weight * self.wscales[:, None]
    elif self.mode == "per_tensor":
      weight = weight * self.wscales[0]
    else:
      weight = weight * _expand_block_scale(self.wscales, self.quantized_out_features,
                                            self.quantized_in_features, True)
    return weight[:self.out_features, :self.in_features].to(torch.bfloat16)

  def extra_repr(self) -> str:
    """:returns: Compact module description."""

    return (f"in_features={self.in_features}, out_features={self.out_features}, "
            f"mode={self.mode}, bias={self.bias is not None}")


class QW8A16Linear(QW8A8Linear):
  """Online FP8 weight-only replacement for ``torch.nn.Linear``.

  Weights are quantized once with the native per-row E4M3 recipe: one FP32
  scale per output channel and satfinite E4M3 values. Activations stay in
  BF16 and run through the SM120 weight-only CUTLASS collective, which decodes
  the E4M3 weight in-kernel and applies the scale in its FP32 epilogue without
  materializing a dense BF16 weight. Buffers are padded to ``K % 64 == 0`` and
  ``N % 128 == 0`` for the kernel tile, and the public output is depadded.
  """

  _weight_only_layout = True

  def __init__(
    self,
    in_features: int,
    out_features: int,
    mode: str = "per_row",
    bias: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
  ) -> None:
    """Initialize an empty native FP8 weight-only linear.

    :param in_features: Logical input width.
    :param out_features: Logical output width.
    :param mode: ``per_row`` or ``weight_only``; both select the per-row
      weight-only recipe.
    :param bias: Whether to allocate a BF16 bias.
    :param device: Buffer device.
    :param dtype: Bias dtype; only bfloat16 is supported by the kernels.
    """

    if mode not in ("per_row", "weight_only"):
      raise ValueError(f"QW8A16Linear only supports per-row weight-only FP8, got mode={mode!r}.")
    super().__init__(in_features,
                     out_features,
                     mode="per_row",
                     bias=bias,
                     device=device,
                     dtype=dtype)
    self.weight_only = True

  @classmethod
  def from_linear_meta(cls, linear: nn.Linear, mode: str = "per_row") -> "QW8A16Linear":
    """Build an empty FP8 weight-only module from a float linear.

    :param linear: Float linear whose geometry is copied.
    :param mode: ``per_row`` or ``weight_only``.
    :returns: An empty module on the source weight device.
    """

    if mode not in ("per_row", "weight_only"):
      raise ValueError(f"QW8A16Linear only supports per-row weight-only FP8, got mode={mode!r}.")
    return super().from_linear_meta(linear, "per_row")

  @classmethod
  def from_linear(
    cls,
    linear: nn.Linear,
    mode: str = "per_row",
    *,
    quantize_device: torch.device | str | None = None,
  ) -> "QW8A16Linear":
    """Quantize a BF16 linear weight once with the per-row E4M3 recipe.

    :param linear: Source linear layer.
    :param mode: ``per_row`` or ``weight_only``.
    :param quantize_device: Device used for the one-time weight quantization.
    :returns: Native FP8 weight-only linear on the source weight device.
    """

    if mode not in ("per_row", "weight_only"):
      raise ValueError(f"QW8A16Linear only supports per-row weight-only FP8, got mode={mode!r}.")
    return super().from_linear(linear, "per_row", quantize_device=quantize_device)

  def tp_overlap_spec(self, collective: str) -> TpOverlapLayerSpec | None:
    """Return the SM120 overlap spec for weight-only FP8 AllReduce, or None."""

    if collective != "all_reduce":
      return None
    from ...distributed.tensor_parallel.layers import TpOverlapLayerSpec

    return TpOverlapLayerSpec(
      n_pad=self.quantized_out_features,
      k_pad=self.quantized_in_features,
      mode="fp8_weight_only",
      collective=collective,
    )

  def forward_overlap_rowwise(
    self,
    local_x: torch.Tensor,
    plan: int,
    *,
    geom: SequenceShardGeometry | None = None,
  ) -> torch.Tensor:
    """Evaluate rowwise FP8 weight-only GEMM + AllReduce overlap without adding bias."""

    if geom is not None:
      raise ValueError("FP8 weight-only rowwise gc_tp overlap only supports AllReduce "
                       "(geom=None).")
    if local_x.dtype != torch.bfloat16:
      raise ValueError(f"QW8A16Linear expects bfloat16 activations, got {local_x.dtype}.")
    if self.qweight.dtype != torch.float8_e4m3fn or self.wscales.dtype != torch.float32:
      raise RuntimeError("QW8A16Linear buffers were cast after quantization; do not call "
                         "`.to(dtype)` on a quantized module.")
    rows = local_x.numel() // local_x.shape[-1]
    if rows == 0:
      return local_x.new_empty((*local_x.shape[:-1], self.out_features), dtype=torch.bfloat16)
    flat = local_x.reshape(-1, self.in_features)
    if self.quantized_in_features != self.in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - self.in_features))
    from ...kernels import gc_tp as gc_tp_ops

    padded = gc_tp_ops.gc_tp_fp8_weight_only_gemm_allreduce(flat.contiguous(), self.qweight,
                                                            self.wscales, plan)
    return padded[:, :self.out_features].reshape(*local_x.shape[:-1], self.out_features)

  def _forward_weight_only(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
      raise ValueError(f"QW8A16Linear expects bfloat16 activations, got {x.dtype}.")
    if self.qweight.dtype != torch.float8_e4m3fn or self.wscales.dtype != torch.float32:
      raise RuntimeError("QW8A16Linear buffers were cast after quantization; do not call "
                         "`.to(dtype)` on a quantized module.")
    flat = x.reshape(-1, self.in_features)
    if flat.size(0) == 0:
      return x.new_empty((*x.shape[:-1], self.out_features), dtype=torch.bfloat16)
    if self.quantized_in_features != self.in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - self.in_features))
    out = fp8_gemm_weight_only(flat.contiguous(), self.qweight, self.wscales, bias=bias)
    out = out[:, :self.out_features]
    return out.reshape(*x.shape[:-1], self.out_features)

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    """Run the native SM120 FP8 weight-only GEMM with BF16 activations.

    :param x: BF16 activation ``[..., in_features]`` on CUDA.
    :param activation: Must be ``None``; fused activation epilogues are not
      supported by the weight-only path.
    :returns: BF16 output ``[..., out_features]``.
    """

    if activation is not None:
      raise ValueError("FP8 weight-only linear does not support fused activations.")
    return self._forward_weight_only(x, self.bias)


QW8WeightOnlyLinear = QW8A16Linear
FP8WeightOnlyLinear = QW8A16Linear
