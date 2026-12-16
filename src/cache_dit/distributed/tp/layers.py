"""Hook-free tensor-parallel linear layers composing a plain local ``self.linear``."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import collectives
from .plans import ActivationLayout, LinearShardSpec
from .runtime import SequenceShardGeometry, TPGroupRuntime


def apply_linear_activation(tensor: torch.Tensor, activation: str | None) -> torch.Tensor:
  if activation is None:
    return tensor
  if activation == "gelu":
    return F.gelu(tensor, approximate="none")
  if activation == "gelu_tanh":
    return F.gelu(tensor, approximate="tanh")
  raise ValueError(f"Unsupported activation {activation!r}; expected None, 'gelu', or 'gelu_tanh'.")


def _call_local_linear(
  linear: nn.Module,
  x: torch.Tensor,
  activation: str | None = None,
) -> torch.Tensor:
  # Always invoke ``linear.__call__`` so module forward hooks (for example offload) fire.
  if activation is None:
    return linear(x)
  if isinstance(linear, nn.Linear):
    return apply_linear_activation(linear(x), activation)
  return linear(x, activation=activation)


def _add_bias(out: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
  if bias is None:
    return out
  return out + (bias if bias.dtype == out.dtype else bias.to(dtype=out.dtype))


def _is_fp8_overlap_linear(linear: nn.Module) -> bool:
  # Duck-type QW8A8Linear without importing quantization.fp8; require an FP8 mode so NVFP4Linear
  # (which also exposes qweight/wscales/quantize_input) is never matched.
  return (getattr(linear, "mode", None) in ("per_row", "per_tensor", "per_block")
          and hasattr(linear, "qweight") and hasattr(linear, "wscales")
          and callable(getattr(linear, "quantize_input", None)))


def _require_3d_seq_dim_1(tensor: torch.Tensor, seq_dim: int, op_name: str) -> None:
  # TODO(tp-sp): Overlap RS/AG and pre-quantized FP8 AllGather currently require 3D [B, S, D]
  # activations with seq_dim=1.
  if tensor.ndim != 3 or seq_dim != 1:
    raise ValueError(f"{op_name} expects 3D input with seq_dim=1, got shape={tuple(tensor.shape)} "
                     f"and seq_dim={seq_dim}.")


def local_chunk_bounds(size: int, tp_size: int, tp_rank: int) -> tuple[int, int]:
  """Return ``(start, length)`` matching DTensor chunking for weight/feature shards."""

  chunk = (size + tp_size - 1) // tp_size
  start = min(chunk * tp_rank, size)
  return start, min(chunk, size - start)


class TensorParallelLinear(nn.Module):
  """Base module composing a plain local ``self.linear`` with explicit TP collectives."""

  def __init__(
      self,
      linear: nn.Module,
      runtime: TPGroupRuntime,
      shard_spec: LinearShardSpec,
      layout: ActivationLayout,
      *,
      source_layer_names: tuple[str, ...] = (),
  ) -> None:
    super().__init__()
    self.linear = linear
    self.runtime = runtime
    self.shard_spec = shard_spec
    self.layout = layout
    self._source_layer_names: tuple[str, ...] = tuple(source_layer_names)
    self._overlap_plan: int | dict[int, int] | None = None

  @property
  def weight(self) -> torch.Tensor | None:
    return getattr(self.linear, "weight", None)

  @property
  def in_features(self) -> int:
    return self.shard_spec.full_in_features or int(getattr(self.linear, "in_features", 0))

  @property
  def out_features(self) -> int:
    return self.shard_spec.full_out_features or int(getattr(self.linear, "out_features", 0))

  @property
  def is_sequence_parallel(self) -> bool:
    return self.layout.input_layout == "shard_seq" or self.layout.output_layout == "shard_seq"

  @property
  def local_out_features(self) -> int:
    return int(getattr(self.linear, "out_features", 0))

  def is_overlap_active(self) -> bool:
    return self._overlap_plan is not None

  def bind_overlap_comm(self, comm_plan: int | dict[int, int]) -> Callable[[], None]:
    """Attach an SM120 overlap plan id (or static row-to-plan map) and return its detach hook."""

    if self._overlap_plan is not None:
      raise RuntimeError("TP overlap is already active on this layer.")
    if isinstance(self.linear, nn.Linear) and not self.linear.weight.is_contiguous():
      self.linear.weight.data = self.linear.weight.detach().contiguous()
    self._overlap_plan = comm_plan
    return self.unbind_overlap_comm

  def unbind_overlap_comm(self) -> None:
    """Detach any active SM120 overlap plan."""

    self._overlap_plan = None

  def _active_overlap_plan(self, key: int, *, batch_size: int = 1) -> int | None:
    plan = self._overlap_plan
    # TODO(tp-sp): Static tp_overlap_context RS/AG plans assume batch_size=1; fall back to eager
    # collectives for batch_size > 1 until multi-batch static plans are supported.
    if isinstance(plan, dict):
      return None if batch_size != 1 else plan.get(key)
    return plan

  def replace_local_linear(self, new_linear: nn.Module) -> None:
    """Swap the inner local module (for example after quantization)."""

    if self._overlap_plan is not None:
      raise RuntimeError(
        "Cannot replace self.linear while TP overlap is active; call release_tp_overlap() first.")
    self.linear = new_linear

  def extra_repr(self) -> str:
    return (f"mode={self.shard_spec.mode}, input_layout={self.layout.input_layout}, "
            f"output_layout={self.layout.output_layout}, tp_size={self.runtime.tp_size}")


class ColumnParallelLinear(TensorParallelLinear):
  """Column-parallel linear layer keeping ``bias_local`` inside ``self.linear``."""

  def __init__(
      self,
      linear: nn.Module,
      runtime: TPGroupRuntime,
      shard_spec: LinearShardSpec,
      layout: ActivationLayout,
      *,
      source_layer_names: tuple[str, ...] = (),
  ) -> None:
    super().__init__(
      linear=linear,
      runtime=runtime,
      shard_spec=shard_spec,
      layout=layout,
      source_layer_names=source_layer_names,
    )
    if layout.input_layout == "shard_last":
      raise ValueError("ColumnParallelLinear does not support input_layout='shard_last'.")
    if layout.output_layout == "shard_seq":
      raise ValueError("ColumnParallelLinear does not support output_layout='shard_seq'.")
    if (layout.output_layout == "replicate" and runtime.tp_size > 1
        and shard_spec.full_out_features > 0
        and shard_spec.full_out_features % runtime.tp_size != 0):
      raise ValueError(
        f"ColumnParallelLinear(output_layout='replicate') requires full_out_features "
        f"({shard_spec.full_out_features}) to be divisible by tp_size ({runtime.tp_size}).")

  @property
  def bias(self) -> torch.Tensor | None:
    return getattr(self.linear, "bias", None)

  def _forward_allgather_overlap(
    self,
    x: torch.Tensor,
    geom: SequenceShardGeometry,
    active_plan: int,
    activation: str | None,
  ) -> torch.Tensor:
    _require_3d_seq_dim_1(x, self.layout.seq_dim, "Overlap AllGather")
    if geom.batch_size == 0 or geom.global_seq_len == 0:
      return x.new_empty((geom.batch_size, geom.global_seq_len, self.local_out_features))
    # Deferred: avoid importing CUDA overlap ops on CPU/non-overlap paths.
    from ...kernels import overlap as overlap_ops

    # TODO(tp-sp): Only native FP8 (QW8A8Linear) and BF16 nn.Linear support SM120 AG overlap.
    if _is_fp8_overlap_linear(self.linear):
      qx, sx = self.linear.quantize_input(x)
      padded = overlap_ops.overlap_fp8_allgather_gemm(
        qx,
        self.linear.qweight,
        sx,
        self.linear.wscales,
        active_plan,
        geom.global_seq_len,
        geom.batch_size,
      )
      out = padded[:, :self.linear.out_features].reshape(geom.batch_size, geom.global_seq_len,
                                                         self.linear.out_features)
      bias = self.linear.bias
      out = out if bias is None else out + bias[:self.linear.out_features]
    else:
      flat = x.reshape(geom.batch_size * geom.local_seq_len, x.shape[-1]).contiguous()
      out = overlap_ops.overlap_bf16_allgather_gemm(flat, self.linear.weight, active_plan,
                                                    geom.global_seq_len, geom.batch_size)
      out = _add_bias(
        out.reshape(geom.batch_size, geom.global_seq_len, self.local_out_features),
        self.linear.bias,
      )
    return apply_linear_activation(out, activation)

  def _forward_shard_seq(
    self,
    x: torch.Tensor,
    activation: str | None,
  ) -> torch.Tensor:
    geom = self.runtime.resolve_local_sequence_geometry(x.shape[0], x.shape[self.layout.seq_dim])
    active_plan = self._active_overlap_plan(geom.global_seq_len, batch_size=geom.batch_size)
    if active_plan is not None:
      return self._forward_allgather_overlap(x, geom, active_plan, activation)
    fp8_mode = getattr(self.linear, "mode", None)
    if (fp8_mode in ("per_row", "per_block")
        and callable(getattr(self.linear, "quantize_input", None))
        and callable(getattr(self.linear, "forward_quant", None))):
      _require_3d_seq_dim_1(x, self.layout.seq_dim, "Pre-quantized FP8 AllGather")
      qx, sx = self.linear.quantize_input(x)
      payload = collectives.Fp8GatherPayload(qx=qx, sx=sx, mode=fp8_mode)
      full = collectives.all_gather_fp8_sequence(payload, self.runtime.group_name, geom)
      return self.linear.forward_quant(
        full.qx,
        full.sx,
        leading_shape=(geom.batch_size, geom.global_seq_len),
        activation=activation,
      )
    x_full = collectives.all_gather_sequence(x, self.runtime.group_name, geom, self.layout.seq_dim)
    return _call_local_linear(self.linear, x_full, activation)

  def forward(
    self,
    input: torch.Tensor,
    activation: str | None = None,
  ) -> torch.Tensor:
    out = (self._forward_shard_seq(input, activation) if self.layout.input_layout == "shard_seq"
           else _call_local_linear(self.linear, input, activation))
    if self.layout.output_layout == "replicate" and self.runtime.tp_size > 1:
      return collectives.all_gather_features(out, self.runtime.group_name)
    return out


class RowParallelLinear(TensorParallelLinear):
  """Row-parallel linear layer adding full ``self.bias`` once after cross-rank reduction."""

  def __init__(
      self,
      linear: nn.Module,
      runtime: TPGroupRuntime,
      shard_spec: LinearShardSpec,
      layout: ActivationLayout,
      *,
      bias: nn.Parameter | torch.Tensor | None = None,
      source_layer_names: tuple[str, ...] = (),
  ) -> None:
    if layout.input_layout == "shard_seq":
      raise ValueError("RowParallelLinear does not support input_layout='shard_seq'.")
    if layout.output_layout == "shard_last":
      raise ValueError("RowParallelLinear does not support output_layout='shard_last'.")
    linear_bias = getattr(linear, "bias", None)
    if bias is None:
      bias = linear_bias
    if linear_bias is not None:
      linear.bias = None
    super().__init__(
      linear=linear,
      runtime=runtime,
      shard_spec=shard_spec,
      layout=layout,
      source_layer_names=source_layer_names,
    )
    if bias is None:
      self.register_parameter("bias", None)
    elif isinstance(bias, nn.Parameter):
      self.bias = bias
    else:
      self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

  def replace_local_linear(self, new_linear: nn.Module) -> None:
    # Validate overlap state before clearing bias so failed calls never mutate `new_linear`.
    super().replace_local_linear(new_linear)
    if getattr(new_linear, "bias", None) is not None:
      new_linear.bias = None

  def _resolve_output_geometry(self, leading_shape: tuple[int, ...]) -> SequenceShardGeometry:
    seq_dim = self.layout.seq_dim
    if seq_dim < 0:
      seq_dim += len(leading_shape) + 1
    return self.runtime.resolve_global_sequence_geometry(leading_shape[0], leading_shape[seq_dim])

  def _reduce_partial(
    self,
    partial_out: torch.Tensor,
    leading_shape: tuple[int, ...],
  ) -> torch.Tensor:
    if self.layout.output_layout == "shard_seq":
      geom = self._resolve_output_geometry(leading_shape)
      return collectives.reduce_scatter_sequence(partial_out, self.runtime.group_name, geom,
                                                 self.layout.seq_dim)
    if self.runtime.tp_size > 1:
      return collectives.all_reduce_sum(partial_out, self.runtime.group_name)
    return partial_out

  def _finalize_output(self, out: torch.Tensor, activation: str | None) -> torch.Tensor:
    return apply_linear_activation(_add_bias(out, self.bias), activation)

  def _forward_fp8_overlap_rowwise_quant(
    self,
    qx: torch.Tensor,
    sx: torch.Tensor,
    leading_shape: tuple[int, ...],
    active_plan: int,
    geom: SequenceShardGeometry | None,
  ) -> torch.Tensor:
    # Deferred: avoid importing CUDA overlap ops on CPU/non-overlap paths.
    from ...kernels import overlap as overlap_ops

    linear = self.linear
    out_features = linear.out_features
    out_shape = ((geom.batch_size, geom.local_seq_len, out_features)
                 if geom is not None else (*leading_shape, out_features))
    if qx.size(0) == 0:
      return qx.new_empty(out_shape, dtype=torch.bfloat16)
    padded = (overlap_ops.overlap_fp8_scaled_gemm_reducescatter(
      qx, linear.qweight, sx, linear.wscales, active_plan, geom.batch_size, geom.local_seq_len)
              if geom is not None else overlap_ops.overlap_fp8_scaled_gemm_allreduce(
                qx, linear.qweight, sx, linear.wscales, active_plan))
    return padded[:, :out_features].reshape(out_shape)

  def _forward_bf16_overlap(
    self,
    local_x: torch.Tensor,
    active_plan: int,
    geom: SequenceShardGeometry | None,
  ) -> torch.Tensor:
    # Deferred: avoid importing CUDA overlap ops on CPU/non-overlap paths.
    from ...kernels import overlap as overlap_ops

    weight = self.linear.weight
    rows = local_x.numel() // local_x.shape[-1]
    out_shape = ((geom.batch_size, geom.local_seq_len, weight.shape[0]) if geom is not None else
                 (*local_x.shape[:-1], weight.shape[0]))
    if rows == 0:
      return local_x.new_empty(out_shape)
    flat = local_x.reshape(rows, local_x.shape[-1]).contiguous()
    out = (overlap_ops.overlap_bf16_gemm_reducescatter(flat, weight, active_plan, geom.batch_size,
                                                       geom.local_seq_len)
           if geom is not None else overlap_ops.overlap_bf16_gemm_allreduce(
             flat, weight, active_plan))
    return out.reshape(out_shape)

  def _resolve_overlap_plan(
    self,
    leading_shape: tuple[int, ...],
    rows: int,
  ) -> tuple[int | None, SequenceShardGeometry | None]:
    if self._overlap_plan is None:
      return None, None
    geom = (self._resolve_output_geometry(leading_shape)
            if self.layout.output_layout == "shard_seq" else None)
    key = geom.global_seq_len if geom is not None else rows
    batch_size = geom.batch_size if geom is not None else 1
    return self._active_overlap_plan(key, batch_size=batch_size), geom

  def forward_quant(
    self,
    qx: torch.Tensor,
    sx: torch.Tensor,
    leading_shape: tuple[int, ...],
    activation: str | None = None,
  ) -> torch.Tensor:
    """Evaluate a pre-quantized row-parallel GEMM + collective (used by fused FP8 MLPs)."""

    active_plan, geom = self._resolve_overlap_plan(leading_shape, qx.size(0))
    if active_plan is not None:
      if geom is not None and (len(leading_shape) != 2 or self.layout.seq_dim != 1):
        raise ValueError(f"Overlap ReduceScatter expects 3D input with seq_dim=1, got "
                         f"leading_shape={leading_shape} and seq_dim={self.layout.seq_dim}.")
      out = self._forward_fp8_overlap_rowwise_quant(qx, sx, leading_shape, active_plan, geom)
      return self._finalize_output(out, activation)
    partial_out = self.linear.forward_quant(qx, sx, leading_shape)
    return self._finalize_output(self._reduce_partial(partial_out, leading_shape), activation)

  def forward(self, input: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    local_x = input
    if self.layout.input_layout == "replicate" and self.runtime.tp_size > 1:
      full_in = self.shard_spec.full_in_features or input.shape[-1]
      start, length = local_chunk_bounds(full_in, self.runtime.tp_size, self.runtime.tp_rank)
      local_x = input.narrow(-1, start, length)
    leading_shape = local_x.shape[:-1]
    active_plan, geom = self._resolve_overlap_plan(leading_shape,
                                                   local_x.numel() // local_x.shape[-1])
    if active_plan is None:
      return self._finalize_output(self._reduce_partial(self.linear(local_x), leading_shape),
                                   activation)
    if geom is not None:
      _require_3d_seq_dim_1(local_x, self.layout.seq_dim, "Overlap ReduceScatter")
    # TODO(tp-sp): Only native FP8 (QW8A8Linear) and BF16 nn.Linear support SM120 AR/RS overlap.
    if _is_fp8_overlap_linear(self.linear):
      qx, sx = self.linear.quantize_input(local_x)
      out = self._forward_fp8_overlap_rowwise_quant(qx, sx, leading_shape, active_plan, geom)
    else:
      out = self._forward_bf16_overlap(local_x, active_plan, geom)
    return self._finalize_output(out, activation)


__all__ = [
  "ColumnParallelLinear",
  "RowParallelLinear",
  "TensorParallelLinear",
  "apply_linear_activation",
  "local_chunk_bounds",
]
