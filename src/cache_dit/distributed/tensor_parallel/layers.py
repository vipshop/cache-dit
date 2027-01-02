"""Hook-free tensor-parallel linear layers composing a plain local ``self.linear``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import collectives
from .plans import ActivationLayout, LinearShardSpec
from .runtime import TPGroupRuntime


@dataclass(frozen=True)
class TpOverlapLayerSpec:
  """Physical dimensions, precision mode, and collective for one SM120 overlap layer."""

  n_pad: int
  k_pad: int
  mode: str
  collective: str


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
  # Always invoke ``linear.__call__`` so layerwise offload and SVDQ few-shot hooks fire.
  if activation is None:
    return linear(x)
  if isinstance(linear, nn.Linear):
    return apply_linear_activation(linear(x), activation)
  return linear(x, activation=activation)


def _add_bias(out: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
  if bias is None:
    return out
  return out + (bias if bias.dtype == out.dtype else bias.to(dtype=out.dtype))


def _require_3d_seq_dim_1(tensor: torch.Tensor, seq_dim: int, op_name: str) -> None:
  if tensor.ndim != 3 or seq_dim != 1:
    raise ValueError(f"{op_name} expects 3D input with seq_dim=1, got shape={tuple(tensor.shape)} "
                     f"and seq_dim={seq_dim}.")


def local_chunk_bounds(size: int, tp_size: int, tp_rank: int) -> tuple[int, int]:
  """Return ``(start, length)`` matching DTensor chunking for weight/feature shards."""

  chunk = (size + tp_size - 1) // tp_size
  start = min(chunk * tp_rank, size)
  return start, min(chunk, size - start)


def require_non_empty_local_chunk(size: int, tp_size: int, tp_rank: int) -> tuple[int, int]:
  """Return ``(start, end)`` for one rank and reject an empty local shard.

  Unlike ``local_chunk_bounds``, which returns ``(start, length)`` so callers can hand the
  length straight to a reshape or padding helper, this returns half-open bounds matching
  ``tensor[start:end]`` slicing and fails closed when the rank owns zero elements.

  :param size: Full logical extent of the dimension being sharded.
  :param tp_size: TP group size.
  :param tp_rank: Rank inside the TP group.
  :returns: ``(start, end)`` with ``end == start + length`` from `local_chunk_bounds`.
  :raises ValueError: If this rank's local shard is empty, which cannot be quantized or
    sliced safely.
  """

  if tp_size <= 0:
    raise ValueError(f"tp_size must be positive, got {tp_size}.")
  start, length = local_chunk_bounds(size, tp_size, tp_rank)
  if length == 0:
    raise ValueError(
      f"Rank {tp_rank} of a tp_size={tp_size} group owns an empty local shard of a "
      f"{size}-element dimension; reduce the TP degree or let the dimension divide evenly.")
  return start, start + length


def _has_lora_adapters(linear: nn.Module) -> bool:
  return bool(
    getattr(linear, "active_adapters", None) or getattr(linear, "lora_A", None) is not None)


def supports_prequantized_all_gather(linear: nn.Module) -> bool:
  """Return whether ``linear`` can pre-quantize a sequence shard into an FP8 gather payload."""

  if not callable(getattr(linear, "build_fp8_gather_payload", None)):
    return False
  if getattr(linear, "mode", None) not in ("per_row", "per_block"):
    return False
  # TODO(tp-sp): support PEFT LoRA adapters with pre-quantized AllGather.
  if _has_lora_adapters(linear):
    return False
  return True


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

  def _active_overlap_plan(self, key: int) -> int | None:
    plan = self._overlap_plan
    return plan.get(key) if isinstance(plan, dict) else plan

  def replace_local_linear(self, new_linear: nn.Module) -> None:
    """Swap the inner local module (for example after quantization)."""

    if self._overlap_plan is not None:
      raise RuntimeError(
        "Cannot replace self.linear while TP overlap is active; quantize() detaches and rebinds "
        "the session on its own, so call release_tp_overlap() only when overlap must stay off.")
    from ..context_parallel.hooks import HookRegistry

    old_linear = getattr(self, "linear", None)
    if isinstance(old_linear, nn.Module) and old_linear is not new_linear:
      HookRegistry.transfer_hooks(old_linear, new_linear)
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
    # TODO(tp-sp): support uneven full_out_features % tp_size != 0 for Colwise(output='replicate').
    if (layout.output_layout == "replicate" and runtime.tp_size > 1
        and shard_spec.full_out_features > 0
        and shard_spec.full_out_features % runtime.tp_size != 0):
      raise ValueError(
        f"ColumnParallelLinear(output_layout='replicate') requires full_out_features "
        f"({shard_spec.full_out_features}) to be divisible by tp_size ({runtime.tp_size}).")

  def _forward_shard_seq(
    self,
    x: torch.Tensor,
    activation: str | None,
    prequantize: bool,
  ) -> torch.Tensor:
    geom = self.runtime.resolve_local_sequence_geometry(x.shape[0], x.shape[self.layout.seq_dim])
    active_plan = self._active_overlap_plan(geom.global_seq_len)
    # TODO(tp-sp): support PEFT LoRA adapters on overlap AllGather column-parallel layers.
    overlap_fn = getattr(self.linear, "forward_overlap_colwise", None)
    if (active_plan is not None and prequantize and callable(overlap_fn)
        and not _has_lora_adapters(self.linear)):
      _require_3d_seq_dim_1(x, self.layout.seq_dim, "Overlap AllGather")
      out = overlap_fn(x, active_plan, geom.global_seq_len, geom.batch_size)
      return apply_linear_activation(out, activation)
    if active_plan is not None and isinstance(self.linear, nn.Linear):
      _require_3d_seq_dim_1(x, self.layout.seq_dim, "Overlap AllGather")
      from ...kernels import gc_tp as gc_tp_ops

      flat = x.reshape(geom.batch_size * geom.local_seq_len, x.shape[-1]).contiguous()
      out = gc_tp_ops.gc_tp_bf16_allgather_gemm(flat, self.linear.weight, active_plan,
                                                geom.global_seq_len, geom.batch_size)
      out = out.reshape(geom.batch_size, geom.global_seq_len, self.linear.weight.shape[0])
      out = _add_bias(out, self.linear.bias)
      return apply_linear_activation(out, activation)
    if prequantize and supports_prequantized_all_gather(self.linear):
      _require_3d_seq_dim_1(x, self.layout.seq_dim, "Pre-quantized FP8 AllGather")
      payload = self.linear.build_fp8_gather_payload(x)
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
    *,
    prequantize: bool = True,
  ) -> torch.Tensor:
    out = (self._forward_shard_seq(input, activation, prequantize) if self.layout.input_layout
           == "shard_seq" else _call_local_linear(self.linear, input, activation))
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
    if bias is None:
      bias = getattr(linear, "bias", None)
    if getattr(linear, "bias", None) is not None:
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
    if getattr(new_linear, "bias", None) is not None:
      new_linear.bias = None
    super().replace_local_linear(new_linear)

  def _reduce_partial(
    self,
    partial_out: torch.Tensor,
    leading_shape: tuple[int, ...],
  ) -> torch.Tensor:
    if self.layout.output_layout == "shard_seq":
      geom = self.runtime.resolve_global_sequence_geometry(leading_shape[0],
                                                           leading_shape[self.layout.seq_dim])
      return collectives.reduce_scatter_sequence(partial_out, self.runtime.group_name, geom,
                                                 self.layout.seq_dim)
    if self.runtime.tp_size > 1:
      return collectives.all_reduce_sum(partial_out, self.runtime.group_name)
    return partial_out

  def _finalize_output(self, out: torch.Tensor, activation: str | None) -> torch.Tensor:
    return apply_linear_activation(_add_bias(out, self.bias), activation)

  def _forward_bf16_overlap(
    self,
    local_x: torch.Tensor,
    active_plan: int,
    geom,
  ) -> torch.Tensor:
    from ...kernels import gc_tp as gc_tp_ops

    weight = self.linear.weight
    if geom is not None:
      _require_3d_seq_dim_1(local_x, self.layout.seq_dim, "Overlap ReduceScatter")
    rows = local_x.numel() // local_x.shape[-1]
    out_shape = ((geom.batch_size, geom.local_seq_len, weight.shape[0]) if geom is not None else
                 (*local_x.shape[:-1], weight.shape[0]))
    if rows == 0:
      return local_x.new_empty(out_shape)
    flat = local_x.reshape(rows, local_x.shape[-1]).contiguous()
    if geom is not None:
      out = gc_tp_ops.gc_tp_bf16_gemm_reducescatter(flat, weight, active_plan, geom.batch_size,
                                                    geom.local_seq_len)
      return out.reshape(out_shape)
    out = gc_tp_ops.gc_tp_bf16_gemm_allreduce(flat, weight, active_plan)
    return out.reshape(out_shape)

  def _resolve_rowwise_geom(self, leading_shape: tuple[int, ...]):
    if self.layout.output_layout != "shard_seq":
      return None
    return self.runtime.resolve_global_sequence_geometry(leading_shape[0],
                                                         leading_shape[self.layout.seq_dim])

  def forward_quant(
    self,
    qx: torch.Tensor,
    sx: torch.Tensor,
    leading_shape: tuple[int, ...],
    activation: str | None = None,
  ) -> torch.Tensor:
    """Evaluate a pre-quantized row-parallel GEMM + collective (used by fused FP8 MLPs)."""

    geom = self._resolve_rowwise_geom(leading_shape) if self._overlap_plan is not None else None
    plan_key = geom.global_seq_len if geom is not None else qx.size(0)
    active_plan = self._active_overlap_plan(plan_key)
    if active_plan is not None:
      out = self.linear.forward_overlap_rowwise_quant(qx, sx, leading_shape, active_plan, geom=geom)
      return self._finalize_output(out, activation)
    partial_out = self.linear.forward_quant(qx, sx, leading_shape)
    return self._finalize_output(self._reduce_partial(partial_out, leading_shape), activation)

  def forward_quant_nvfp4(
    self,
    qx: torch.Tensor,
    sx: torch.Tensor,
    gx: torch.Tensor,
    leading_shape: tuple[int, ...],
    activation: str | None = None,
  ) -> torch.Tensor:
    """Evaluate a pre-quantized NVFP4 row-parallel GEMM + collective (fused FP4 MLPs).

    :param qx: Packed E2M1 activation with this layer's padded input width.
    :param sx: Canonical UE4M3 activation block scales.
    :param gx: Per-row FP32 activation global scales.
    :param leading_shape: Original activation dimensions before flattening.
    :param activation: Optional post-collective activation name.
    :returns: BF16 output with its original leading dimensions and logical width.
    """

    geom = self._resolve_rowwise_geom(leading_shape) if self._overlap_plan is not None else None
    plan_key = geom.global_seq_len if geom is not None else qx.size(0)
    active_plan = self._active_overlap_plan(plan_key)
    if active_plan is not None:
      overlap_fn = getattr(self.linear, "forward_overlap_rowwise_quant", None)
      if not callable(overlap_fn):
        raise ValueError(
          "RowParallelLinear NVFP4 pre-quantized forward requires the inner linear to support "
          "forward_overlap_rowwise_quant; disable fp4_fused_mlp or use a non-overlap runtime.")
      out = overlap_fn(qx, sx, gx, leading_shape, active_plan, geom=geom)
      return self._finalize_output(out, activation)
    partial_out = self.linear.forward_quant(qx, sx, gx, leading_shape)
    return self._finalize_output(self._reduce_partial(partial_out, leading_shape), activation)

  def forward(self, input: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    local_x = input
    if self.layout.input_layout == "replicate" and self.runtime.tp_size > 1:
      full_in = self.shard_spec.full_in_features or input.shape[-1]
      start, length = local_chunk_bounds(full_in, self.runtime.tp_size, self.runtime.tp_rank)
      local_x = input.narrow(-1, start, length)
    if self._overlap_plan is None:
      return self._finalize_output(self._reduce_partial(self.linear(local_x), local_x.shape),
                                   activation)
    geom = self._resolve_rowwise_geom(local_x.shape)
    key = geom.global_seq_len if geom is not None else (local_x.numel() // local_x.shape[-1])
    active_plan = self._active_overlap_plan(key)
    if active_plan is None:
      return self._finalize_output(self._reduce_partial(self.linear(local_x), local_x.shape),
                                   activation)
    overlap_fn = getattr(self.linear, "forward_overlap_rowwise", None)
    out = (overlap_fn(local_x, active_plan, geom=geom)
           if callable(overlap_fn) else self._forward_bf16_overlap(local_x, active_plan, geom))
    return self._finalize_output(out, activation)


__all__ = [
  "ColumnParallelLinear",
  "RowParallelLinear",
  "TensorParallelLinear",
  "TpOverlapLayerSpec",
  "apply_linear_activation",
  "local_chunk_bounds",
  "supports_prequantized_all_gather",
]
