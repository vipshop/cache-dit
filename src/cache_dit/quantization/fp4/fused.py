"""Fused runtime helpers for cache-dit's native online FP4 backend."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ...kernels import fp4_quantize_swiglu
from .linear import NVFP4Linear


def _inner_fp4_linear(layer: nn.Module) -> NVFP4Linear:
  """Return the ``NVFP4Linear`` inside a plain or TP-wrapped FP4 layer.

  :param layer: Plain ``NVFP4Linear`` or a tensor-parallel wrapper around one.
  :returns: The underlying ``NVFP4Linear``.
  """
  inner = getattr(layer, "linear", layer)
  if not isinstance(inner, NVFP4Linear):
    raise TypeError(f"Expected NVFP4Linear or TP-wrapped NVFP4Linear, got {type(layer)}.")
  return inner


def _gelu_activation(approximate: str) -> str:
  """Map a diffusers GELU approximation selector to the native EVT name."""

  if approximate == "none":
    return "gelu"
  if approximate == "tanh":
    return "gelu_tanh"
  raise ValueError(f"Unsupported GELU approximation for native FP4: {approximate!r}.")


def fused_gelu_mlp(
  x: torch.Tensor,
  fc1: nn.Module,
  fc2: nn.Module,
  approximate: str = "tanh",
) -> torch.Tensor:
  """Run ``fc2(gelu(fc1(x)))`` with the first GEMM's GELU epilogue.

  FP4 still needs the second layer's row amax and per-16 block scales after
  activation, so its original quantization recipe remains in place.

  :param x: BF16 input activation.
  :param fc1: Quantized input-to-hidden projection (plain or column-parallel).
  :param fc2: Quantized hidden-to-output projection (plain or row-parallel).
  :param approximate: ``none`` for exact GELU or ``tanh`` for the approximation.
  :returns: BF16 MLP output.
  """

  return fc2(fc1(x, activation=_gelu_activation(approximate)))


def fused_gelu_proj(
  x: torch.Tensor,
  fc1: NVFP4Linear,
  approximate: str = "tanh",
) -> torch.Tensor:
  """Run a quantized projection with an exact or tanh GELU epilogue.

  :param x: BF16 input activation.
  :param fc1: Quantized projection.
  :param approximate: ``none`` for exact GELU or ``tanh`` for the approximation.
  :returns: BF16 activated projection output.
  """

  return NVFP4Linear.forward(fc1, x, activation=_gelu_activation(approximate))


def fused_swiglu_mlp(
  x: torch.Tensor,
  up: nn.Module,
  down: nn.Module,
  gate: nn.Module | None = None,
) -> torch.Tensor:
  """Run ``down(up(x) * silu(gate(x)))`` with gating inside the FP4 producer.

  :param x: BF16 input activation.
  :param up: Value projection (plain or column-parallel), producing H or a half-split 2H tensor.
  :param down: Quantized output projection (plain or row-parallel).
  :param gate: Optional separate gate projection (plain or column-parallel).
  :returns: BF16 gated MLP output.
  """

  from ...distributed.tensor_parallel.layers import TensorParallelLinear

  up_inner = _inner_fp4_linear(up)
  down_inner = _inner_fp4_linear(down)
  gate_inner = _inner_fp4_linear(gate) if gate is not None else None
  hidden = down_inner.in_features
  if gate_inner is None and up_inner.out_features != 2 * hidden:
    raise ValueError("Half-split FP4 SwiGLU expects up.out_features == 2 * down.in_features.")
  if gate_inner is not None and (up_inner.out_features != hidden
                                 or gate_inner.out_features != hidden):
    raise ValueError("Separate-gate FP4 SwiGLU expects up/gate output width == down.in_features.")

  up_out = up(x)
  # Under 2D SP, x is [B, m_local, D] while up(x) is all-gathered to [B, S_cp, 2*H_local].
  leading_shape = up_out.shape[:-1]
  value = up_out.reshape(-1, up_inner.out_features)
  gate_value = gate(x).reshape(-1, hidden) if gate is not None else None
  padded_hidden = down_inner.quantized_in_features
  if padded_hidden != hidden:
    if gate_value is None:
      value, gate_value = value.chunk(2, dim=-1)
    value = F.pad(value, (0, padded_hidden - hidden))
    gate_value = F.pad(gate_value, (0, padded_hidden - hidden))

  qx, sx, gx = fp4_quantize_swiglu(value, gate_value)
  if isinstance(down, TensorParallelLinear):
    quant_fn = getattr(down, "forward_quant_nvfp4", None)
    if not callable(quant_fn):
      raise TypeError("fused_swiglu_mlp requires a RowParallelLinear for TP-wrapped down.")
    return quant_fn(qx, sx, gx, leading_shape)
  return down_inner.forward_quant(qx, sx, gx, leading_shape)


__all__ = ["fused_gelu_mlp", "fused_gelu_proj", "fused_swiglu_mlp"]
