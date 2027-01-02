"""Online NVFP4 W4A4 linear backed by cache-dit's native operators."""

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from ...kernels import fp4_gemm
from ...kernels import fp4_gemm_weight_only
from ...kernels import fp4_quantize
from ..native_guard import NativeQuantizedLinearMixin
from .packing import pack_nvfp4_weight

if TYPE_CHECKING:
  from ...distributed.tensor_parallel.layers import TpOverlapLayerSpec
  from ...distributed.tensor_parallel.runtime import SequenceShardGeometry

_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
               -6.0)


def _scale_shape(rows: int, cols: int) -> tuple[int, int]:
  """Return the canonical blocked scale shape.

  :param rows: Logical row count.
  :param cols: Logical reduction width.
  :returns: Blocked scale shape.
  """

  return ((rows + 127) // 128 * 32, (cols + 63) // 64 * 16)


def _unswizzle_scales(scales: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
  """Restore canonical blocked scales to ``[rows, cols // 16]``.

  :param scales: Blocked UE4M3 scales.
  :param rows: Logical row count.
  :param cols: Logical reduction width.
  :returns: Row-major scales before 128-row padding.
  """

  groups = cols // 16
  row_blocks = (rows + 127) // 128
  col_blocks = groups // 4
  rearranged = scales.reshape(row_blocks * col_blocks, 32, 16)
  temp = rearranged.reshape(row_blocks * col_blocks, 32, 4, 4).transpose(1, 2)
  blocks = temp.reshape(row_blocks, col_blocks, 128, 4)
  padded = blocks.permute(0, 2, 1, 3).reshape(row_blocks * 128, col_blocks * 4)
  return padded[:rows, :groups]


def _dequantize_fp4(qdata: torch.Tensor, scales: torch.Tensor,
                    global_scales: torch.Tensor) -> torch.Tensor:
  """Decode packed FP4 data without a TorchAO runtime dependency.

  :param qdata: Packed FP4 tensor ``[R, K / 2]``.
  :param scales: Canonical blocked scales.
  :param global_scales: Per-row FP32 global scales.
  :returns: Dequantized FP32 tensor ``[R, K]``.
  """

  rows, packed_cols = qdata.shape
  packed = qdata.view(torch.uint8)
  table = qdata.new_tensor(_FP4_VALUES, dtype=torch.float32)
  values = table[(packed & 0x0f).long()]
  high = table[(packed >> 4).long()]
  values = torch.stack((values, high), dim=-1).reshape(rows, packed_cols * 2)
  scales = _unswizzle_scales(scales, rows, packed_cols * 2).float()
  return values * scales.repeat_interleave(16, dim=1) * global_scales[:, None]


class NVFP4Linear(NativeQuantizedLinearMixin, nn.Module):
  """Online two-level NVFP4 W4A4 replacement for ``torch.nn.Linear``.

  ``from_linear`` quantizes the BF16 weight once and stores three derived,
  non-persistent buffers: packed E2M1 ``qweight[N,K/2]``, canonical UE4M3
  ``wscales``, and per-output-channel FP32 ``wglobal_scales[N]``. Bias remains
  BF16. Calibration data and persistent FP4 state are not supported. This
  module itself consumes local tensors; TP layers adapt DTensor weights into
  local-shard wrappers (``native_shard``) or quantize their plain local linear
  shards directly (``TensorParallelLinear``).

  Every forward flattens arbitrary leading dimensions to ``[M,K]``, dynamically
  quantizes the activation into ``qx/sx/gx``, and evaluates::

    y[m,n] = BF16(wglobal_scales[n] *
                  (gx[m] * block_scaled_accumulator[m,n]) + bias[n])

  The output shape is then restored to ``[*leading_shape,N]``. Both activation
  and weight use a per-row FP32 global scale plus a UE4M3 scale per 16 values.
  The two global scales are folded in the GEMM epilogue, not in a separate
  pointwise pass. Eager and ``torch.compile(fullgraph=True)`` use the same
  ``torch.library`` operator and fake metadata.

  On SM120, weights and bias are zero-padded to ``K%256==0`` and ``N%128==0``
  during ``from_linear``. Activations are padded only when needed, and outputs
  are sliced back to the original N. Thus arbitrary Linear shapes preserve the
  original mathematical result while aligned shapes avoid all padding copies.
  """

  _cache_dit_immutable_state = frozenset({"qweight", "wscales", "wglobal_scales"})

  def __init__(self,
               in_features: int,
               out_features: int,
               bias: bool = True,
               device: torch.device | str | None = None) -> None:
    """Allocate derived NVFP4 weight buffers.

    :param in_features: Logical input width.
    :param out_features: Logical output width.
    :param bias: Whether to allocate a BF16 bias.
    :param device: Buffer device.
    """

    super().__init__()
    self.in_features = in_features
    self.out_features = out_features
    self.quantized_in_features = (in_features + 255) // 256 * 256
    self.quantized_out_features = (out_features + 127) // 128 * 128
    self.register_buffer(
      "qweight",
      torch.empty((self.quantized_out_features, self.quantized_in_features // 2),
                  dtype=torch.float4_e2m1fn_x2,
                  device=device),
      persistent=False,
    )
    self.register_buffer(
      "wscales",
      torch.empty(_scale_shape(self.quantized_out_features, self.quantized_in_features),
                  dtype=torch.float8_e4m3fn,
                  device=device),
      persistent=False,
    )
    self.register_buffer(
      "wglobal_scales",
      torch.empty((self.quantized_out_features, ), dtype=torch.float32, device=device),
      persistent=False,
    )
    self.bias = nn.Parameter(torch.empty(
      self.quantized_out_features, dtype=torch.bfloat16, device=device),
                             requires_grad=False) if bias else None
    self._cache_dit_native_buffers_ready = False

  @classmethod
  def from_linear_meta(cls, linear: nn.Linear) -> "NVFP4Linear":
    """Build an empty FP4 module from a float linear without reading its weights.

    :param linear: Float linear whose geometry is copied.
    :returns: An empty module on the source weight device, suitable for checkpoint loading.
    """

    if not isinstance(linear, nn.Linear):
      raise TypeError(f"NVFP4Linear.from_linear_meta expects nn.Linear, got {type(linear)}.")
    module = cls(
      in_features=linear.in_features,
      out_features=linear.out_features,
      bias=linear.bias is not None,
      device=linear.weight.device,
    )
    module._is_inner_quantized = True
    return module

  @classmethod
  def from_linear(
    cls,
    linear: nn.Linear,
    *,
    quantize_device: torch.device | str | None = None,
    weight_scale_search: str = "rtn",
  ) -> "NVFP4Linear":
    """Quantize a BF16 linear weight once.

    :param linear: Source linear layer.
    :param quantize_device: Device used for one-time weight quantization.
    :param weight_scale_search: Offline weight block-scale search (``"rtn"`` or ``"4o6"``).
    :returns: Native NVFP4 linear on the source weight device.
    """

    if not isinstance(linear, nn.Linear):
      raise TypeError(f"NVFP4Linear.from_linear expects nn.Linear, got {type(linear)}.")
    weight = linear.weight.detach()
    if weight.dim() != 2:
      raise ValueError("NVFP4 quantization requires a 2D linear weight.")
    if weight.dtype != torch.bfloat16:
      raise ValueError(f"cache-dit NVFP4 requires bfloat16 weights, got {weight.dtype}.")
    out_features, in_features = weight.shape
    if quantize_device is None:
      quantize_device = weight.device if weight.is_cuda else torch.device("cuda")

    module = cls(in_features, out_features, linear.bias is not None, device=weight.device)
    quant_weight = weight.to(device=quantize_device, dtype=torch.bfloat16).contiguous()
    quant_weight = F.pad(
      quant_weight,
      (0, module.quantized_in_features - in_features, 0,
       module.quantized_out_features - out_features),
    )
    qweight, wscales, wglobal_scales = pack_nvfp4_weight(quant_weight, weight_scale_search)
    module.qweight.copy_(qweight.to(weight.device))
    module.wscales.copy_(wscales.to(weight.device))
    module.wglobal_scales.copy_(wglobal_scales.to(weight.device))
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
    gx: torch.Tensor,
    leading_shape: tuple[int, ...],
    activation: str | None = None,
  ) -> torch.Tensor:
    """Evaluate the two-level NVFP4 GEMM from an already quantized activation.

    :param qx: Packed E2M1 activation with this layer's padded input width.
    :param sx: Canonical UE4M3 activation block scales.
    :param gx: Per-row FP32 activation global scales.
    :param leading_shape: Original activation dimensions before flattening.
    :param activation: Optional exact/tanh GELU epilogue.
    :returns: BF16 output with its original leading dimensions and logical width.
    """

    out = fp4_gemm(qx,
                   self.qweight,
                   sx,
                   self.wscales,
                   gx,
                   self.wglobal_scales,
                   bias=self.bias,
                   activation=activation)
    out = out[:, :self.out_features]
    return out.reshape(*leading_shape, self.out_features)

  def quantize_input(
    self,
    x: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize the local activation with the layer's K alignment.

    :param x: BF16 activation ``[..., in_features]`` on CUDA.
    :returns: ``(qx, sx, gx)`` quantized activation and two-level scales.
    """

    if x.dtype != torch.bfloat16:
      raise ValueError(f"NVFP4Linear expects bfloat16 activations, got {x.dtype}.")
    if (self.qweight.dtype != torch.float4_e2m1fn_x2 or self.wscales.dtype != torch.float8_e4m3fn
        or self.wglobal_scales.dtype != torch.float32):
      raise RuntimeError("NVFP4Linear buffers were cast after quantization; do not call "
                         "`.to(dtype)` on a quantized module.")
    flat = x.reshape(-1, self.in_features)
    if self.quantized_in_features != self.in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - self.in_features))
    return fp4_quantize(flat)

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    """Dynamically quantize activations and run the two-level NVFP4 GEMM.

    Leading dimensions are flattened only for quantization/GEMM and restored
    afterward. Activation quantization allocates new qdata/scale outputs per
    call; weight buffers are read-only and reused across calls.

    :param x: BF16 activation ``[..., in_features]`` on CUDA.
    :param activation: Optional ``gelu`` or ``gelu_tanh`` GEMM epilogue.
    :returns: BF16 output ``[..., out_features]``.
    """

    qx, sx, gx = self.quantize_input(x)
    return self.forward_quant(qx, sx, gx, x.shape[:-1], activation=activation)

  def tp_overlap_spec(self, collective: str) -> "TpOverlapLayerSpec | None":
    """Return the SM120 gc_tp spec for TP2 overlap collectives, or ``None``.

    :param collective: Collective name requested by ``tp_overlap``.
    :returns: ``TpOverlapLayerSpec`` for AllReduce, ReduceScatter or AllGather, else ``None``.
    """
    if collective not in ("all_reduce", "reduce_scatter", "all_gather"):
      return None
    from ...distributed.tensor_parallel.layers import TpOverlapLayerSpec

    return TpOverlapLayerSpec(
      n_pad=self.quantized_out_features,
      k_pad=self.quantized_in_features,
      mode="nvfp4",
      collective=collective,
    )

  def forward_overlap_rowwise(
    self,
    local_x: torch.Tensor,
    plan: int,
    *,
    geom: "SequenceShardGeometry | None" = None,
  ) -> torch.Tensor:
    """Evaluate rowwise NVFP4 W4A4 GEMM + AllReduce/ReduceScatter overlap without adding bias.

    :param local_x: Local BF16 input activation ``[..., in_features]``.
    :param plan: Active gc_tp plan id created by ``open_gc_tp_session`` or ``gc_tp_plans``.
    :param geom: Optional TP2 sequence-shard geometry for ReduceScatter; ``None`` selects
      AllReduce.
    :returns: BF16 output ``[batch_size, local_seq_len, out_features]`` for ReduceScatter or
      replicated ``[..., out_features]`` for AllReduce.
    """
    from ...kernels import gc_tp as gc_tp_ops

    if geom is not None:
      if local_x.dim() != 3:
        raise ValueError(
          f"NVFP4 ReduceScatter overlap expects 3D local input [batch, seq, in_features], got "
          f"shape={tuple(local_x.shape)}.")
      if geom.global_seq_len < 2:
        raise ValueError(
          f"NVFP4 ReduceScatter overlap requires global_seq_len >= 2, got {geom.global_seq_len}.")
      m0 = (geom.global_seq_len + 1) // 2
      peer_offset = m0 if geom.tp_rank == 0 else 0
      peer_len = geom.global_seq_len - geom.local_seq_len
      local_slice = local_x.narrow(1, geom.local_offset, geom.local_seq_len)
      peer_slice = local_x.narrow(1, peer_offset, peer_len)
      qx_local, sx_local, gx_local = self.quantize_input(local_slice)
      qx_peer, sx_peer, gx_peer = self.quantize_input(peer_slice)
      reduce_scatter = gc_tp_ops.gc_tp_nvfp4_gemm_reducescatter
      padded = reduce_scatter(
        qx_local,
        sx_local,
        gx_local,
        qx_peer,
        sx_peer,
        gx_peer,
        self.qweight,
        self.wscales,
        self.wglobal_scales,
        plan,
        geom.global_seq_len,
        geom.batch_size,
        geom.local_seq_len,
      )
      return padded[:, :self.out_features].reshape(geom.batch_size, geom.local_seq_len,
                                                   self.out_features)
    rows = local_x.numel() // local_x.shape[-1]
    if rows == 0:
      return local_x.new_empty((*local_x.shape[:-1], self.out_features), dtype=torch.bfloat16)
    qx, sx, gx = self.quantize_input(local_x)
    padded = gc_tp_ops.gc_tp_nvfp4_gemm_allreduce(qx, self.qweight, sx, self.wscales, gx,
                                                  self.wglobal_scales, plan)
    return padded[:, :self.out_features].reshape(*local_x.shape[:-1], self.out_features)

  def forward_overlap_colwise(
    self,
    x_local: torch.Tensor,
    plan: int,
    global_m: int,
    batch_size: int,
  ) -> torch.Tensor:
    """Evaluate colwise NVFP4 W4A4 AllGather + quantize/GEMM overlap with local bias.

    :param x_local: Local BF16 sequence-shard activation ``[batch, local_seq, in_features]``.
    :param plan: Active gc_tp plan id created by ``open_gc_tp_session`` or ``gc_tp_plans``.
    :param global_m: Global sequence length across TP ranks.
    :param batch_size: Batch size of ``x_local``.
    :returns: BF16 output ``[batch_size, global_m, out_features]`` including local bias.
    """
    from ...kernels import gc_tp as gc_tp_ops

    flat = x_local.reshape(-1, x_local.shape[-1])
    if flat.shape[1] != self.quantized_in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - flat.shape[1]))
    flat = flat.contiguous()
    padded = gc_tp_ops.gc_tp_nvfp4_allgather_gemm(flat, self.qweight, self.wscales,
                                                  self.wglobal_scales, self.bias, plan, global_m,
                                                  batch_size)
    return padded[:, :self.out_features].reshape(batch_size, global_m, self.out_features)

  def forward_overlap_rowwise_quant(
    self,
    qx: torch.Tensor,
    sx: torch.Tensor,
    gx: torch.Tensor,
    leading_shape: tuple[int, ...],
    plan: int,
    *,
    geom: "SequenceShardGeometry | None" = None,
  ) -> torch.Tensor:
    """Evaluate pre-quantized rowwise NVFP4 GEMM + AllReduce overlap without adding bias.

    :param qx: Packed E2M1 activation with this layer's padded input width.
    :param sx: Canonical UE4M3 activation block scales.
    :param gx: Per-row FP32 activation global scales.
    :param leading_shape: Original activation dimensions before flattening.
    :param plan: Active gc_tp plan id created by ``open_gc_tp_session`` or ``gc_tp_plans``.
    :param geom: Must be ``None``; pre-quantized ReduceScatter overlap is not supported.
    :returns: BF16 output ``[*leading_shape, out_features]``.
    """
    if geom is not None:
      raise ValueError(
        "NVFP4 pre-quantized rowwise gc_tp overlap supports AllReduce only (geom=None); "
        "sequence-parallel ReduceScatter overlap requires unquantized input.")
    from ...kernels import gc_tp as gc_tp_ops

    if qx.size(0) == 0:
      return qx.new_empty((*leading_shape, self.out_features), dtype=torch.bfloat16)
    padded = gc_tp_ops.gc_tp_nvfp4_gemm_allreduce(qx, self.qweight, sx, self.wscales, gx,
                                                  self.wglobal_scales, plan)
    return padded[:, :self.out_features].reshape(*leading_shape, self.out_features)

  def dequantize_weight(self) -> torch.Tensor:
    """Reconstruct the dense weight for diagnostics.

    :returns: Dequantized BF16 weight ``[out_features, in_features]``.
    """

    dense = _dequantize_fp4(self.qweight, self.wscales, self.wglobal_scales)
    return dense[:self.out_features, :self.in_features].to(torch.bfloat16)

  def extra_repr(self) -> str:
    """:returns: Compact module description."""

    return (f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}")


class NVFP4WeightOnlyLinear(NVFP4Linear):
  """Online NVFP4 weight-only replacement for ``torch.nn.Linear``.

  Weights keep the two-level NVFP4 storage of :class:`NVFP4Linear` (per-output-
  channel FP32 global scale plus per-16 UE4M3 block scales), while activations
  stay in BF16. The forward uses the native SM120 weight-only CUTLASS
  collective, which decodes packed E2M1 weights and block scales in-kernel and
  applies the global scale and bias in its FP32 epilogue without materializing
  a dense BF16 weight. Fused activation epilogues are not supported.
  """

  def __init__(self,
               in_features: int,
               out_features: int,
               bias: bool = True,
               device: torch.device | str | None = None) -> None:
    """Allocate derived NVFP4 weight-only buffers.

    :param in_features: Logical input width.
    :param out_features: Logical output width.
    :param bias: Whether to allocate a BF16 bias.
    :param device: Buffer device.
    """

    super().__init__(in_features, out_features, bias=bias, device=device)
    self.weight_only = True

  @classmethod
  def from_linear_meta(cls, linear: nn.Linear) -> "NVFP4WeightOnlyLinear":
    """Build an empty FP4 weight-only module from a float linear.

    :param linear: Float linear whose geometry is copied.
    :returns: An empty module on the source weight device.
    """

    return super().from_linear_meta(linear)

  @classmethod
  def from_linear(
    cls,
    linear: nn.Linear,
    *,
    quantize_device: torch.device | str | None = None,
    weight_scale_search: str = "rtn",
  ) -> "NVFP4WeightOnlyLinear":
    """Quantize a BF16 linear weight once with the NVFP4 recipe.

    :param linear: Source linear layer.
    :param quantize_device: Device used for one-time weight quantization.
    :param weight_scale_search: Offline weight block-scale search (``"rtn"`` or ``"4o6"``).
    :returns: Native NVFP4 weight-only linear on the source weight device.
    """

    return super().from_linear(linear,
                               quantize_device=quantize_device,
                               weight_scale_search=weight_scale_search)

  def _forward_weight_only(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
      raise ValueError(f"NVFP4WeightOnlyLinear expects bfloat16 activations, got {x.dtype}.")
    if (self.qweight.dtype != torch.float4_e2m1fn_x2 or self.wscales.dtype != torch.float8_e4m3fn
        or self.wglobal_scales.dtype != torch.float32):
      raise RuntimeError("NVFP4WeightOnlyLinear buffers were cast after quantization; do not call "
                         "`.to(dtype)` on a quantized module.")
    flat = x.reshape(-1, self.in_features)
    if flat.size(0) == 0:
      return x.new_empty((*x.shape[:-1], self.out_features), dtype=torch.bfloat16)
    if self.quantized_in_features != self.in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - self.in_features))
    out = fp4_gemm_weight_only(flat.contiguous(),
                               self.qweight,
                               self.wscales,
                               self.wglobal_scales,
                               bias=bias)
    out = out[:, :self.out_features]
    return out.reshape(*x.shape[:-1], self.out_features)

  def tp_overlap_spec(self, collective: str) -> "TpOverlapLayerSpec | None":
    """Return the SM120 gc_tp spec for weight-only NVFP4 AllReduce, or ``None``.

    :param collective: Collective name requested by ``tp_overlap``.
    :returns: ``TpOverlapLayerSpec`` for ``all_reduce``, else ``None``.
    """
    if collective != "all_reduce":
      return None
    from ...distributed.tensor_parallel.layers import TpOverlapLayerSpec

    return TpOverlapLayerSpec(
      n_pad=self.quantized_out_features,
      k_pad=self.quantized_in_features,
      mode="nvfp4_weight_only",
      collective=collective,
    )

  def forward_overlap_rowwise(
    self,
    local_x: torch.Tensor,
    plan: int,
    *,
    geom: "SequenceShardGeometry | None" = None,
  ) -> torch.Tensor:
    """Evaluate rowwise NVFP4 weight-only GEMM + AllReduce overlap without bias.

    :param local_x: Local BF16 input activation ``[..., in_features]``.
    :param plan: Active gc_tp plan id.
    :param geom: Must be ``None``; weight-only overlap only supports AllReduce.
    :returns: Replicated BF16 output ``[..., out_features]``.
    """
    if geom is not None:
      raise ValueError("NVFP4 weight-only rowwise gc_tp overlap only supports AllReduce "
                       "(geom=None).")
    if local_x.dtype != torch.bfloat16:
      raise ValueError(f"NVFP4WeightOnlyLinear expects bfloat16 activations, got {local_x.dtype}.")
    if (self.qweight.dtype != torch.float4_e2m1fn_x2 or self.wscales.dtype != torch.float8_e4m3fn
        or self.wglobal_scales.dtype != torch.float32):
      raise RuntimeError("NVFP4WeightOnlyLinear buffers were cast after quantization; do not call "
                         "`.to(dtype)` on a quantized module.")
    rows = local_x.numel() // local_x.shape[-1]
    if rows == 0:
      return local_x.new_empty((*local_x.shape[:-1], self.out_features), dtype=torch.bfloat16)
    flat = local_x.reshape(-1, self.in_features)
    if self.quantized_in_features != self.in_features:
      flat = F.pad(flat, (0, self.quantized_in_features - self.in_features))
    from ...kernels import gc_tp as gc_tp_ops

    padded = gc_tp_ops.gc_tp_nvfp4_weight_only_gemm_allreduce(flat.contiguous(), self.qweight,
                                                              self.wscales, self.wglobal_scales,
                                                              plan)
    return padded[:, :self.out_features].reshape(*local_x.shape[:-1], self.out_features)

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    """Run the native SM120 NVFP4 weight-only GEMM with BF16 activations.

    :param x: BF16 activation ``[..., in_features]`` on CUDA.
    :param activation: Must be ``None``; fused activation epilogues are not
      supported by the weight-only path.
    :returns: BF16 output ``[..., out_features]``.
    """

    if activation is not None:
      raise ValueError("NVFP4 weight-only linear does not support fused activations.")
    return self._forward_weight_only(x, self.bias)


NVFP4A16Linear = NVFP4WeightOnlyLinear
FP4WeightOnlyLinear = NVFP4WeightOnlyLinear
