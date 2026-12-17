"""DTensor/TP local-shard adapter for cache-dit's native FP8 linear layers."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from ...kernels import fp8_gemm
from ...kernels.fp8 import _resolve_activation
from ..shard import (
  TpShardLinearMixin,
  finalize_non_rowwise_output,
  localize_linear,
  prepare_non_rowwise_input,
  slice_rowwise_input,
)
from .linear import QW8A8Linear
from .linear import QW8A16Linear


class QW8A8ShardLinear(QW8A8Linear, TpShardLinearMixin):
  """TP local-shard ``QW8A8Linear`` with explicit collectives and optional SM120 overlap."""

  def tp_overlap_spec(self) -> tuple[int, int, str] | None:
    if not self._cache_dit_tp_spec.is_rowwise:
      return None
    return (self.quantized_out_features, self.quantized_in_features, self.mode)

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    spec = self._cache_dit_tp_spec
    if not spec.is_rowwise:
      local_x = prepare_non_rowwise_input(x, spec)
      out = super().forward(local_x, activation=activation)
      return finalize_non_rowwise_output(out, spec)

    local_x = slice_rowwise_input(x, spec)
    qx, sx = self.quantize_input(local_x)
    plan = self._active_overlap_plan(qx.size(0))
    if plan is None:
      padded = fp8_gemm(qx, self.qweight, sx, self.wscales, mode=self.mode)
      dist.all_reduce(padded, op=dist.ReduceOp.SUM, group=spec.group)
    else:
      from ...kernels import gc_tp as gc_tp_ops

      padded = gc_tp_ops.gc_tp_fp8_scaled_gemm_allreduce(qx, self.qweight, sx, self.wscales, plan)
    # Cropping before SUM would leave gaps between successive rows.
    out = padded[:, :self.out_features].view(*local_x.shape[:-1], self.out_features)
    out = out if self.bias is None else out + self.bias[:self.out_features]
    activation_id = _resolve_activation(activation)
    if activation_id == 1:
      return F.gelu(out, approximate="none")
    if activation_id == 2:
      return F.gelu(out, approximate="tanh")
    return out


def quantize_fp8_linear(
  linear: nn.Linear,
  mode: str,
  style_flags: dict[str, tuple[bool, bool]],
  full_name: str,
  *,
  weight_only: bool = False,
) -> QW8A8Linear | QW8A16Linear:
  """Quantize a plain or TP-sharded BF16 ``nn.Linear`` into a native FP8 layer."""
  source, spec = localize_linear(linear, style_flags, full_name)
  if weight_only:
    if spec is None:
      return QW8A16Linear.from_linear(source, mode)
    replacement = QW8A16ShardLinear.from_linear(source, mode)
    replacement._init_tp_shard(spec)
    return replacement
  if spec is None:
    return QW8A8Linear.from_linear(source, mode)
  replacement = QW8A8ShardLinear.from_linear(source, mode)
  replacement._init_tp_shard(spec)
  return replacement


class QW8A16ShardLinear(QW8A16Linear, TpShardLinearMixin):
  """TP local-shard ``QW8A16Linear`` with explicit collectives and BF16 activations."""

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    if activation is not None:
      raise ValueError("FP8 weight-only linear does not support fused activations.")
    spec = self._cache_dit_tp_spec
    if not spec.is_rowwise:
      local_x = prepare_non_rowwise_input(x, spec)
      out = super().forward(local_x)
      return finalize_non_rowwise_output(out, spec)

    local_x = slice_rowwise_input(x, spec)
    weight = self.dequantize_weight()
    out = F.linear(local_x, weight, None)
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    bias = None if self.bias is None else self.bias[:self.out_features]
    return out if bias is None else out + bias


__all__ = [
  "QW8A8ShardLinear",
  "QW8A16ShardLinear",
  "quantize_fp8_linear",
]
