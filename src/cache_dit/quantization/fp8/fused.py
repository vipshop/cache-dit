"""Fused runtime helpers for cache-dit's native online FP8 backend."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ...kernels import fp8_quantize_swiglu
from ...kernels import fp8_quantize_swiglu_concat
from ...kernels import fp8_quantize_swiglu_gate_first
from .linear import QW8A8Linear


def _inner_fp8_linear(layer: nn.Module) -> QW8A8Linear:
  inner = getattr(layer, "linear", layer)
  if not isinstance(inner, QW8A8Linear):
    raise TypeError(f"Expected QW8A8Linear or TP-wrapped QW8A8Linear, got {type(layer)}.")
  return inner


def _gelu_activation(approximate: str) -> str:
  """Map a diffusers GELU approximation selector to the native EVT name."""

  if approximate == "none":
    return "gelu"
  if approximate == "tanh":
    return "gelu_tanh"
  raise ValueError(f"Unsupported GELU approximation for native FP8: {approximate!r}.")


def fused_gelu_mlp(
  x: torch.Tensor,
  fc1: nn.Module,
  fc2: nn.Module,
  approximate: str = "tanh",
) -> torch.Tensor:
  """Run ``fc2(gelu(fc1(x)))`` with the first GEMM's GELU epilogue.

  FP8 per-row and per-tensor activations need dynamic amax after GELU, so the
  second layer retains its original quantization producer and scale recipe.

  :param x: BF16 input activation.
  :param fc1: Quantized input-to-hidden projection (plain or column-parallel).
  :param fc2: Quantized hidden-to-output projection (plain or row-parallel).
  :param approximate: ``none`` for exact GELU or ``tanh`` for the approximation.
  :returns: BF16 MLP output.
  """

  return fc2(fc1(x, activation=_gelu_activation(approximate)))


def fused_gelu_proj(
  x: torch.Tensor,
  fc1: QW8A8Linear,
  approximate: str = "tanh",
) -> torch.Tensor:
  """Run a quantized projection with an exact or tanh GELU epilogue.

  :param x: BF16 input activation.
  :param fc1: Quantized projection.
  :param approximate: ``none`` for exact GELU or ``tanh`` for the approximation.
  :returns: BF16 activated projection output.
  """

  return QW8A8Linear.forward(fc1, x, activation=_gelu_activation(approximate))


def fused_swiglu_mlp(
  x: torch.Tensor,
  up: nn.Module,
  down: nn.Module,
  gate: nn.Module | None = None,
  *,
  gate_first: bool = False,
) -> torch.Tensor:
  """Run ``down(up(x) * silu(gate(x)))`` with gating inside the FP8 producer.

  :param x: BF16 input activation.
  :param up: Value projection (plain or column-parallel), producing H or a half-split 2H tensor.
  :param down: Quantized output projection (plain or row-parallel).
  :param gate: Optional separate gate projection (plain or column-parallel).
  :param gate_first: When ``gate`` is None, interpret packed ``up(x)`` as ``[gate | value]``
    (FLUX.2 ``Flux2SwiGLU``) instead of ``[value | gate]``.
  :returns: BF16 gated MLP output.
  """

  if gate_first and gate is not None:
    raise ValueError("gate_first=True is only valid when gate=None and up returns packed "
                     "[gate | value] columns.")

  up_inner = _inner_fp8_linear(up)
  down_inner = _inner_fp8_linear(down)
  gate_inner = _inner_fp8_linear(gate) if gate is not None else None
  hidden = down_inner.in_features
  if gate_inner is None and up_inner.out_features != 2 * hidden:
    raise ValueError("Half-split FP8 SwiGLU expects up.out_features == 2 * down.in_features.")
  if gate_inner is not None and (up_inner.out_features != hidden
                                 or gate_inner.out_features != hidden):
    raise ValueError("Separate-gate FP8 SwiGLU expects up/gate output width == down.in_features.")

  up_out = up(x)
  # Under 2D SP, x is [B, m_local, D] while up(x) is all-gathered to [B, S_cp, 2*H_local].
  leading_shape = up_out.shape[:-1]
  value = up_out.reshape(-1, up_inner.out_features)
  gate_value = gate(x).reshape(-1, hidden) if gate is not None else None
  padded_hidden = down_inner.quantized_in_features
  if gate_first and gate_value is None and padded_hidden == hidden:
    qx, sx = fp8_quantize_swiglu_gate_first(value, mode=down_inner.mode)
    return down.forward_quant(qx, sx, leading_shape)
  if padded_hidden != hidden:
    if gate_value is None:
      if gate_first:
        value, gate_value = value[:, hidden:], value[:, :hidden]
      else:
        value, gate_value = value.chunk(2, dim=-1)
    value = F.pad(value, (0, padded_hidden - hidden))
    gate_value = F.pad(gate_value, (0, padded_hidden - hidden))

  qx, sx = fp8_quantize_swiglu(value, gate_value, mode=down_inner.mode)
  return down.forward_quant(qx, sx, leading_shape)


def fused_swiglu_concat(
  attn_out: torch.Tensor,
  mlp_in: torch.Tensor,
  down: nn.Module,
) -> torch.Tensor:
  """Quantize ``cat([attn_out, silu(gate) * value])`` for ``down`` in one producer.

  Both ``attn_out`` and gate-first packed ``mlp_in`` (``[gate | value]`` of width ``2H``)
  are read in place without materializing the BF16 SwiGLU result or the concatenated
  tensor. ``down`` must be a plain ``QW8A8Linear`` whose logical and quantized input
  widths both equal ``attn_width + H``.

  :param attn_out: BF16 flattened attention output ``[..., A]``.
  :param mlp_in: BF16 packed gate-first projection ``[..., 2H]`` (strided slice allowed).
  :param down: Plain quantized output projection taking concatenated input.
  :returns: BF16 output from ``down.forward_quant``.
  """

  down_inner = _inner_fp8_linear(down)
  if attn_out.dtype != torch.bfloat16 or mlp_in.dtype != torch.bfloat16:
    raise ValueError("fused_swiglu_concat expects bfloat16 attn_out and mlp_in.")
  if attn_out.shape[:-1] != mlp_in.shape[:-1] or mlp_in.shape[-1] % 2 != 0:
    raise ValueError("fused_swiglu_concat expects matching leading dims and even mlp width.")
  attn_cols = attn_out.shape[-1]
  mlp_hidden = mlp_in.shape[-1] // 2
  if (attn_cols + mlp_hidden != down_inner.in_features
      or down_inner.quantized_in_features != down_inner.in_features):
    raise ValueError("fused_swiglu_concat expects aligned down.in_features == attn_width + H.")

  leading_shape = attn_out.shape[:-1]
  # Both reshape calls are views on the GEMM outputs from Flux2ParallelSelfAttnProcessor
  # (unit inner stride, foldable leading strides); do not insert contiguous() here.
  attn_flat = attn_out.reshape(-1, attn_cols)
  mlp_flat = mlp_in.reshape(-1, mlp_in.shape[-1])
  qx, sx = fp8_quantize_swiglu_concat(attn_flat, mlp_flat, mode=down_inner.mode)
  return down.forward_quant(qx, sx, leading_shape)


def flux2_parallel_swiglu_forward(
  attn: nn.Module,
  hidden_states: torch.Tensor,
  attention_mask: torch.Tensor | None = None,
  image_rotary_emb: torch.Tensor | None = None,
) -> torch.Tensor:
  """Run FLUX.2 parallel self-attention with the SwiGLU+concat FP8 producer.

  Mirrors ``Flux2ParallelSelfAttnProcessor.__call__`` in diffusers for FLUX.2 (verified at
  pass-install time by an upstream source fingerprint) for the stock processor, replacing
  only ``mlp_act_fn -> cat -> to_out`` with :func:`fused_swiglu_concat`. ``attn.to_out`` is
  called through ``forward_quant`` directly.

  :param attn: ``Flux2ParallelSelfAttention`` owning ``to_qkv_mlp_proj``, ``to_out``, norms.
  :param hidden_states: BF16 normalized input activation ``[..., query_dim]``.
  :param attention_mask: Optional attention mask forwarded to the attention backend.
  :param image_rotary_emb: Optional rotary embedding tuple forwarded to ``apply_rotary_emb``.
  :returns: BF16 attention-module output ``[..., out_dim]``.
  """

  from diffusers.models.transformers import transformer_flux2

  processor = attn.processor
  hidden_states_proj = attn.to_qkv_mlp_proj(hidden_states)

  qkv_dim = 3 * attn.inner_dim
  mlp_dim = attn.mlp_hidden_dim * attn.mlp_mult_factor
  local_qkv = hidden_states_proj.shape[-1] * qkv_dim // (qkv_dim + mlp_dim)
  qkv, mlp_hidden_states = torch.split(
    hidden_states_proj,
    [local_qkv, hidden_states_proj.shape[-1] - local_qkv],
    dim=-1,
  )

  query, key, value = qkv.chunk(3, dim=-1)
  query = query.unflatten(-1, (-1, attn.head_dim))
  key = key.unflatten(-1, (-1, attn.head_dim))
  value = value.unflatten(-1, (-1, attn.head_dim))

  query = attn.norm_q(query)
  key = attn.norm_k(key)

  if image_rotary_emb is not None:
    query = transformer_flux2.apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
    key = transformer_flux2.apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

  attn_out = transformer_flux2.dispatch_attention_fn(
    query,
    key,
    value,
    attn_mask=attention_mask,
    backend=processor._attention_backend,
    parallel_config=processor._parallel_config,
  )
  attn_out = attn_out.flatten(2, 3)
  attn_out = attn_out.to(query.dtype)

  return fused_swiglu_concat(attn_out, mlp_hidden_states, attn.to_out)


__all__ = [
  "fused_gelu_mlp",
  "fused_gelu_proj",
  "fused_swiglu_mlp",
  "fused_swiglu_concat",
  "flux2_parallel_swiglu_forward",
]
