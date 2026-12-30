"""Fused SVDQ-FP8 (W8A8) MLP runtime.

Shared forward functions bound onto quantized FLUX and Qwen-Image 2.1 modules. Every function is
module-level (a single code object per pattern) so cache-dit's repeated-block compilation can
reuse one compiled graph across all blocks. The merged Qwen gate+up weight is built lazily as
non-persistent buffers on the gate layer and refreshed after ``load_state_dict`` or device moves.
"""

from __future__ import annotations

import types
import weakref

import torch
from torch import nn

from ...kernels import svdq_gemm_w8a8
from ...kernels import svdq_gemm_w8a8_act
from ...kernels import svdq_gemm_w8a8_gate_up
from ...kernels import svdq_gemm_w8a8_residual
from ...kernels import svdq_lora_down_w8a8
from ...kernels import svdq_quantize_w8a8
from ...kernels import svdq_quantize_w8a8_concat
from ...logger import init_logger
from .wNa8 import SVDQW8A8Linear

logger = init_logger(__name__)

_MERGED_QWEIGHT = "_svdq_merged_qweight"
_MERGED_WSCALES = "_svdq_merged_wscales"
_MERGED_PROJ_UP = "_svdq_merged_proj_up"
_MERGED_BIAS = "_svdq_merged_bias"
_MERGED_BUFFERS = (_MERGED_QWEIGHT, _MERGED_WSCALES, _MERGED_PROJ_UP, _MERGED_BIAS)


def _is_w8a8_layer(layer: object) -> bool:
  # Exact type: the pass skips TP-sharded wrappers, and unknown subclasses fall back to their
  # original forward instead of entering the fused chain with an unsupported layout.
  return type(layer) is SVDQW8A8Linear


def _pad_columns(flat: torch.Tensor, layer: SVDQW8A8Linear) -> torch.Tensor:
  if flat.shape[1] != layer.quantized_in_features:
    flat = torch.nn.functional.pad(flat, (0, layer.quantized_in_features - flat.shape[1]))
  return flat


def _produce(layer: SVDQW8A8Linear, flat: torch.Tensor):
  flat = _pad_columns(flat, layer).contiguous()
  return svdq_quantize_w8a8(flat,
                            layer.smooth_factor,
                            layer.proj_down if layer.rank else None,
                            pad_rows=True,
                            identity_smooth=layer._identity_smooth)


def _gelu_linear_padded(layer: SVDQW8A8Linear, flat: torch.Tensor):
  rows = flat.shape[0]
  qact, ascales, lora_act = _produce(layer, flat)
  out, partial = svdq_gemm_w8a8_act(qact,
                                    layer.qweight,
                                    ascales,
                                    layer.wscales,
                                    lora_act_in=lora_act if layer.rank else None,
                                    lora_up=layer.proj_up if layer.rank else None,
                                    bias=layer.bias,
                                    mode=1,
                                    m_in=rows)
  return out, partial, rows


def _can_merge_layers(gate: object, up: object) -> bool:
  if not (_is_w8a8_layer(gate) and _is_w8a8_layer(up)):
    return False
  if not getattr(gate, "_identity_smooth", False) or not getattr(up, "_identity_smooth", False):
    return False
  if gate.rank != up.rank:
    return False
  if gate.quantized_in_features != up.quantized_in_features:
    return False
  if gate.quantized_out_features != up.quantized_out_features:
    return False
  if gate.quantized_out_features % 64 != 0 or gate.quantized_in_features % 128 != 0:
    return False
  if (gate.bias is None) != (up.bias is None):
    return False
  if gate.qweight.dtype != up.qweight.dtype:
    return False
  if gate.qweight.device != up.qweight.device:
    return False
  return True


def _fill_interleaved(dst: torch.Tensor, gate: torch.Tensor, up: torch.Tensor) -> None:
  """Fill ``dst`` with 128-row tiles of 16-row groups ``[8 gate, 8 up]``."""
  n = gate.shape[0]
  if n % 64 != 0 or up.shape[0] != n:
    raise ValueError(f"merged weight requires matching rows divisible by 64, got {n}.")
  rest = gate.shape[1:]
  if dst.shape != (2 * n, *rest) or up.shape != gate.shape:
    raise ValueError("merged weight buffer shape mismatch.")
  gate_view = gate.reshape(n // 64, 8, 8, *rest)
  up_view = up.reshape(n // 64, 8, 8, *rest)
  dst_view = dst.view(n // 64, 8, 2, 8, *rest)
  dst_view[:, :, 0] = gate_view
  dst_view[:, :, 1] = up_view


def _set_merged_buffer(module: nn.Module, name: str, tensor: torch.Tensor) -> None:
  if name in module._buffers:
    module._buffers[name] = tensor
  else:
    module.register_buffer(name, tensor, persistent=False)
  declared = set(getattr(module, "_cache_dit_immutable_state", ()))
  if name not in declared:
    declared.add(name)
    module._cache_dit_immutable_state = frozenset(declared)


def _build_merged_weights(gate: SVDQW8A8Linear, up: SVDQW8A8Linear) -> None:
  n = gate.quantized_out_features
  qweight = torch.empty((2 * n, gate.quantized_in_features),
                        dtype=gate.qweight.dtype,
                        device=gate.qweight.device)
  _fill_interleaved(qweight, gate.qweight, up.qweight)
  wscales = torch.empty((2 * n, ), dtype=gate.wscales.dtype, device=gate.wscales.device)
  _fill_interleaved(wscales, gate.wscales, up.wscales)
  _set_merged_buffer(gate, _MERGED_QWEIGHT, qweight)
  _set_merged_buffer(gate, _MERGED_WSCALES, wscales)
  if gate.rank > 0:
    proj_up = torch.empty((2 * n, gate.rank), dtype=gate.proj_up.dtype, device=gate.proj_up.device)
    _fill_interleaved(proj_up, gate.proj_up, up.proj_up)
    _set_merged_buffer(gate, _MERGED_PROJ_UP, proj_up)
  if gate.bias is not None:
    bias = torch.empty((2 * n, ), dtype=gate.bias.dtype, device=gate.bias.device)
    _fill_interleaved(bias, gate.bias.detach(), up.bias.detach())
    _set_merged_buffer(gate, _MERGED_BIAS, bias)
  gate._svdq_merged_ready = True


def _refresh_merged_buffers(gate: SVDQW8A8Linear, up: SVDQW8A8Linear) -> None:
  n = gate.quantized_out_features
  qweight = gate._buffers.get(_MERGED_QWEIGHT)
  wscales = gate._buffers.get(_MERGED_WSCALES)
  if (qweight is None or wscales is None or qweight.shape != (2 * n, gate.quantized_in_features)
      or wscales.shape != (2 * n, ) or qweight.device != gate.qweight.device
      or qweight.dtype != gate.qweight.dtype):
    _build_merged_weights(gate, up)
    return
  _fill_interleaved(qweight, gate.qweight, up.qweight)
  _fill_interleaved(wscales, gate.wscales, up.wscales)
  if gate.rank > 0:
    proj_up = gate._buffers.get(_MERGED_PROJ_UP)
    if proj_up is None or proj_up.shape != (2 * n, gate.rank):
      _build_merged_weights(gate, up)
      return
    _fill_interleaved(proj_up, gate.proj_up, up.proj_up)
  if gate.bias is not None:
    bias = gate._buffers.get(_MERGED_BIAS)
    if bias is None or bias.shape != (2 * n, ):
      _build_merged_weights(gate, up)
      return
    _fill_interleaved(bias, gate.bias.detach(), up.bias.detach())


def _ensure_merged_weights(gate: SVDQW8A8Linear, up: SVDQW8A8Linear) -> bool:
  if getattr(gate, "_svdq_merged_ready", False):
    return True
  if not _can_merge_layers(gate, up) or not gate.qweight.is_cuda:
    return False
  try:
    _build_merged_weights(gate, up)
    return True
  except RuntimeError as exc:
    logger.warning("SVDQ fused_mlp merged gate+up build failed; falling back to sequential: %s",
                   exc)
    gate._svdq_merged_ready = False
    return False


def _merged_post_load_hook(module: nn.Module, incompatible_keys) -> None:
  del incompatible_keys
  up_ref = getattr(module, "_svdq_merged_up_ref", None)
  up = up_ref() if up_ref is not None else None
  if up is None:
    return
  if getattr(module, "_svdq_merged_ready", False):
    try:
      _refresh_merged_buffers(module, up)
    except RuntimeError as exc:
      logger.warning("SVDQ fused_mlp merged weight refresh failed after load_state_dict: %s", exc)
      module._svdq_merged_ready = False
  elif module.qweight.is_cuda:
    _ensure_merged_weights(module, up)


def _merged_apply(self: nn.Module, fn, recurse: bool = True):
  result = nn.Module._apply(self, fn, recurse=recurse)
  up_ref = getattr(self, "_svdq_merged_up_ref", None)
  up = up_ref() if up_ref is not None else None
  if up is None:
    return result
  if not _can_merge_layers(self, up):
    self._svdq_merged_ready = False
    return result
  if getattr(self, "_svdq_merged_ready", False):
    qweight = self._buffers.get(_MERGED_QWEIGHT)
    if (qweight is not None and qweight.device == self.qweight.device
        and qweight.dtype == self.qweight.dtype):
      return result
  if self.qweight.is_cuda:
    _ensure_merged_weights(self, up)
  return result


def prepare_merged_weights(mlp: nn.Module) -> None:
  """Register the lazy merged-weight lifecycle for a Qwen-style gated MLP.

  The merged buffers are non-persistent so checkpoints and ``state_dict`` stay unchanged. They
  are built immediately when the layers already live on CUDA; on CPU they are deferred until
  ``.to("cuda")`` or the first eager forward.
  """
  gate = getattr(mlp, "gate_layer", None)
  up = getattr(mlp, "proj", None)
  if not _can_merge_layers(gate, up):
    return
  if not hasattr(gate, "_svdq_merged_up_ref"):
    gate._svdq_merged_up_ref = weakref.ref(up)
    gate._apply = types.MethodType(_merged_apply, gate)
    gate._svdq_merged_hook = gate.register_load_state_dict_post_hook(_merged_post_load_hook)
  if gate.qweight.is_cuda:
    _ensure_merged_weights(gate, up)


def _swiglu_product(gate: SVDQW8A8Linear, up: SVDQW8A8Linear, flat: torch.Tensor, rows: int):
  """Return ``(product [M_pad,N], partial [N/64 or 2*N/128,M_pad])`` or ``None`` to fall back."""
  if _can_merge_layers(gate, up):
    ready = bool(getattr(gate, "_svdq_merged_ready", False))
    if not ready and not torch.compiler.is_compiling():
      ready = _ensure_merged_weights(gate, up)
    if not ready:
      if torch.compiler.is_compiling():
        logger.warning("SVDQ fused_mlp merged gate+up buffers are not ready during compile; "
                       "using the sequential path.")
      return None
    flat = _pad_columns(flat, gate).contiguous()
    lora_up_act = svdq_lora_down_w8a8(flat, up.proj_down) if up.rank else None
    qact, ascales, lora_gate = svdq_quantize_w8a8(flat,
                                                  gate.smooth_factor,
                                                  gate.proj_down if gate.rank else None,
                                                  pad_rows=True,
                                                  identity_smooth=True)
    product, partial = svdq_gemm_w8a8_gate_up(
      qact,
      gate._svdq_merged_qweight,
      ascales,
      gate._svdq_merged_wscales,
      lora_act_gate=lora_gate if gate.rank else None,
      lora_up=gate._svdq_merged_proj_up if gate.rank else None,
      lora_act_up=lora_up_act,
      bias=gate._svdq_merged_bias if gate.bias is not None else None,
      m_in=rows)
    return product, partial
  if (gate.quantized_in_features != up.quantized_in_features
      or gate.quantized_out_features != up.quantized_out_features):
    return None
  flat = _pad_columns(flat, gate).contiguous()
  q_gate, s_gate, d_gate = svdq_quantize_w8a8(flat,
                                              gate.smooth_factor,
                                              gate.proj_down if gate.rank else None,
                                              pad_rows=True,
                                              identity_smooth=gate._identity_smooth)
  silu_out, _ = svdq_gemm_w8a8_act(q_gate,
                                   gate.qweight,
                                   s_gate,
                                   gate.wscales,
                                   lora_act_in=d_gate if gate.rank else None,
                                   lora_up=gate.proj_up if gate.rank else None,
                                   bias=gate.bias,
                                   mode=2,
                                   m_in=rows)
  q_up, s_up, d_up = svdq_quantize_w8a8(flat,
                                        up.smooth_factor,
                                        up.proj_down if up.rank else None,
                                        pad_rows=True,
                                        identity_smooth=up._identity_smooth)
  product, partial = svdq_gemm_w8a8_act(q_up,
                                        up.qweight,
                                        s_up,
                                        up.wscales,
                                        lora_act_in=d_up if up.rank else None,
                                        lora_up=up.proj_up if up.rank else None,
                                        bias=up.bias,
                                        mode=3,
                                        side=silu_out,
                                        m_in=rows)
  return product, partial


def _down_produce(down: SVDQW8A8Linear, product: torch.Tensor, partial: torch.Tensor | None,
                  rows: int):
  inp = product[:rows] if product.shape[0] != rows else product
  use_partial = partial if down._identity_smooth else None
  return svdq_quantize_w8a8(inp,
                            down.smooth_factor,
                            down.proj_down if down.rank else None,
                            pad_rows=True,
                            identity_smooth=down._identity_smooth,
                            partial_amax=use_partial)


def _swiglu_layers_ok(gate: object, up: object, down: object) -> bool:
  if not (_is_w8a8_layer(gate) and _is_w8a8_layer(up) and _is_w8a8_layer(down)):
    return False
  if gate.quantized_in_features != up.quantized_in_features:
    return False
  if gate.quantized_out_features != up.quantized_out_features:
    return False
  if down.quantized_in_features != up.quantized_out_features:
    return False
  return True


def fused_w8a8_gelu_mlp(x: torch.Tensor, fc1: SVDQW8A8Linear, fc2: SVDQW8A8Linear) -> torch.Tensor:
  """Fused GELU(tanh) MLP: fc1 GEMM epilogue + partial amax + fc2 producer/GEMM.

  :param x: BF16 activation matching ``fc1.in_features``; requires tanh-approximate GELU callers.
  :param fc1: First SVDQ-FP8 linear (output must be 128-aligned).
  :param fc2: Second SVDQ-FP8 linear consuming ``fc1`` output width.
  :returns: BF16 output with ``fc2.out_features`` trailing channels.
  """
  shape = x.shape
  rows = x.numel() // shape[-1]
  if rows == 0:
    return x.new_empty((*shape[:-1], fc2.out_features))
  flat = x.reshape(rows, shape[-1])
  out1, partial, _ = _gelu_linear_padded(fc1, flat)
  inp = out1[:rows] if out1.shape[0] != rows else out1
  qact2, ascales2, lora2 = svdq_quantize_w8a8(
    inp,
    fc2.smooth_factor,
    fc2.proj_down if fc2.rank else None,
    pad_rows=True,
    identity_smooth=fc2._identity_smooth,
    partial_amax=partial if fc2._identity_smooth else None)
  out2 = svdq_gemm_w8a8(qact2,
                        fc2.qweight,
                        ascales2,
                        fc2.wscales,
                        lora_act_in=lora2 if fc2.rank else None,
                        lora_up=fc2.proj_up if fc2.rank else None,
                        bias=fc2.bias)
  return out2[:rows, :fc2.out_features].reshape(*shape[:-1], fc2.out_features)


def fused_w8a8_gelu_mlp_forward(self: nn.Module, hidden_states: torch.Tensor, *args,
                                **kwargs) -> torch.Tensor:
  """Shared ``FeedForward`` forward for SVDQ-FP8 dual-stream GELU MLPs.

  :param self: Patched ``FeedForward`` owning quantized ``fc1``/``fc2`` layers.
  :param hidden_states: BF16 input activation.
  :returns: BF16 FFN output.
  """
  if self.training or args or kwargs:
    return self._svdq_fused_mlp_original_forward(hidden_states, *args, **kwargs)
  fc1 = self.net[0].proj
  fc2 = self.net[2]
  if (not _is_w8a8_layer(fc1) or not _is_w8a8_layer(fc2) or hidden_states.dtype != torch.bfloat16
      or not hidden_states.is_cuda):
    return self._svdq_fused_mlp_original_forward(hidden_states)
  return fused_w8a8_gelu_mlp(hidden_states, fc1, fc2)


def fused_w8a8_gelu_proj_forward(self: SVDQW8A8Linear, x: torch.Tensor, *args,
                                 **kwargs) -> torch.Tensor:
  """Shared ``proj_mlp`` forward returning the dense GELU(tanh) output.

  :param self: Quantized ``proj_mlp`` linear (pass verifies tanh-approximate GELU upstream).
  :param x: BF16 input activation.
  :returns: BF16 GELU(tanh) output with ``self.out_features`` trailing channels.
  """
  if args or kwargs:
    linear_out = self._svdq_fused_mlp_original_forward(x, *args, **kwargs)
    return torch.nn.functional.gelu(linear_out, approximate="tanh")
  if (not _is_w8a8_layer(self) or x.dtype != torch.bfloat16 or not x.is_cuda):
    linear_out = self._svdq_fused_mlp_original_forward(x)
    return torch.nn.functional.gelu(linear_out, approximate="tanh")
  shape = x.shape
  rows = x.numel() // shape[-1]
  if rows == 0:
    return x.new_empty((*shape[:-1], self.out_features))
  flat = x.reshape(rows, shape[-1])
  out, _, _ = _gelu_linear_padded(self, flat)
  return out[:rows, :self.out_features].reshape(*shape[:-1], self.out_features)


def fused_w8a8_identity_forward(self: nn.Module, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
  """Shared identity forward replacing the standalone GELU module."""
  return x


def _can_concat_fuse(proj_out: SVDQW8A8Linear, proj_mlp: SVDQW8A8Linear, attn_width: int) -> bool:
  if not proj_out._identity_smooth:
    return False
  if proj_out.in_features != proj_mlp.in_features + proj_mlp.out_features:
    return False
  if proj_out.quantized_in_features != (proj_mlp.quantized_in_features +
                                        proj_mlp.quantized_out_features):
    return False
  if attn_width != proj_mlp.in_features:
    return False
  # The fused producer lays the two operands out on padded 128-column boundaries, while the
  # proj_out weight columns are [attn, mlp, pad]. They coincide only when the attention branch is
  # already 128-aligned; otherwise the mlp operand would be shifted by the attention padding.
  if attn_width % 128 != 0:
    return False
  return True


def _flux_modulation_ready(scale: torch.Tensor, shift: torch.Tensor, x: torch.Tensor) -> bool:
  return (scale.dim() == 3 and shift.dim() == 3 and scale.shape == shift.shape and scale.is_cuda
          and shift.is_cuda and scale.dtype == x.dtype and shift.dtype == x.dtype
          and scale.stride(-1) == 1 and shift.stride(-1) == 1 and scale.shape[0] == 1
          and scale.shape[2] == x.shape[-1] and scale.shape[1] in (1, x.shape[1])
          and (scale.stride(0) * scale.element_size()) % 16 == 0
          and (shift.stride(0) * shift.element_size()) % 16 == 0)


def _flux_ln_modulate_ready(norm: nn.Module, x: torch.Tensor, temb: torch.Tensor) -> bool:
  return (torch.compiler.is_compiling() and getattr(norm, "emb", None) is None and x.dim() == 3
          and x.shape[0] == 1 and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
          and x.shape[-1] % 1024 == 0 and x.shape[-1] <= 8192 and temb.is_cuda
          and temb.dtype == x.dtype and hasattr(norm, "silu") and hasattr(norm, "linear")
          and isinstance(getattr(norm, "norm", None), nn.LayerNorm)
          and norm.norm.elementwise_affine is False and hasattr(norm.norm, "eps"))


def _flux_norm1(norm: nn.Module, x: torch.Tensor, temb: torch.Tensor):
  if _flux_ln_modulate_ready(norm, x, temb):
    emb = norm.linear(norm.silu(temb))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(6, dim=1)
    scale = scale_msa.unsqueeze(1)
    shift = shift_msa.unsqueeze(1)
    if _flux_modulation_ready(scale, shift, x):
      from ...kernels import flux3_klein_ln_modulate

      normed = flux3_klein_ln_modulate(x, scale, shift, norm.norm.eps)
      return normed, gate_msa, shift_mlp, scale_mlp, gate_mlp
    x = norm.norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
    return x, gate_msa, shift_mlp, scale_mlp, gate_mlp
  return norm(x, emb=temb)


def _flux_norm2(norm: nn.Module, x: torch.Tensor, scale_mlp: torch.Tensor,
                shift_mlp: torch.Tensor) -> torch.Tensor:
  scale = scale_mlp.unsqueeze(1)
  shift = shift_mlp.unsqueeze(1)
  if (torch.compiler.is_compiling() and x.dim() == 3 and x.shape[0] == 1
      and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous() and x.shape[-1] % 1024 == 0
      and x.shape[-1] <= 8192 and isinstance(norm, nn.LayerNorm)
      and norm.elementwise_affine is False and hasattr(norm, "eps")
      and _flux_modulation_ready(scale, shift, x)):
    from ...kernels import flux3_klein_ln_modulate

    return flux3_klein_ln_modulate(x, scale, shift, norm.eps)
  return norm(x) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]


def _flux_single_norm(norm: nn.Module, hidden_states: torch.Tensor,
                      encoder_hidden_states: torch.Tensor, joint: torch.Tensor, temb: torch.Tensor):
  if (torch.compiler.is_compiling() and getattr(norm, "emb", None) is None
      and hidden_states.dim() == 3 and encoder_hidden_states.dim() == 3
      and hidden_states.shape[0] == 1 and encoder_hidden_states.shape[0] == 1
      and hidden_states.dtype == torch.bfloat16 and encoder_hidden_states.dtype == torch.bfloat16
      and hidden_states.is_cuda and encoder_hidden_states.is_cuda and hidden_states.is_contiguous()
      and encoder_hidden_states.is_contiguous()
      and hidden_states.shape[-1] == encoder_hidden_states.shape[-1]
      and hidden_states.shape[-1] % 1024 == 0 and hidden_states.shape[-1] <= 8192 and temb.is_cuda
      and temb.dtype == hidden_states.dtype and hasattr(norm, "silu") and hasattr(norm, "linear")
      and isinstance(getattr(norm, "norm", None), nn.LayerNorm)
      and norm.norm.elementwise_affine is False and hasattr(norm.norm, "eps")):
    emb = norm.linear(norm.silu(temb))
    shift_msa, scale_msa, gate_msa = emb.chunk(3, dim=1)
    scale = scale_msa.unsqueeze(1)
    shift = shift_msa.unsqueeze(1)
    total = hidden_states.shape[1] + encoder_hidden_states.shape[1]
    if (scale.dim() == 3 and shift.dim() == 3 and scale.shape == shift.shape and scale.is_cuda
        and shift.is_cuda and scale.dtype == hidden_states.dtype
        and shift.dtype == hidden_states.dtype and scale.stride(-1) == 1 and shift.stride(-1) == 1
        and scale.shape[0] == 1 and scale.shape[2] == hidden_states.shape[-1]
        and scale.shape[1] in (1, total) and (scale.stride(0) * scale.element_size()) % 16 == 0
        and (shift.stride(0) * shift.element_size()) % 16 == 0):
      from ...kernels import flux3_klein_ln_modulate_cat

      normed = flux3_klein_ln_modulate_cat(hidden_states, encoder_hidden_states, scale, shift,
                                           scale, shift, norm.norm.eps)
      return normed, gate_msa
    x = norm.norm(joint) * (1 + scale_msa[:, None]) + shift_msa[:, None]
    return x, gate_msa
  return norm(joint, emb=temb)


def _flux_rope_ready(image_rotary_emb, total_tokens: int) -> bool:
  if not (isinstance(image_rotary_emb, (tuple, list)) and len(image_rotary_emb) == 2):
    return False
  cos, sin = image_rotary_emb
  return (cos.dtype == torch.float32 and sin.dtype == torch.float32 and cos.is_cuda and sin.is_cuda
          and cos.is_contiguous() and sin.is_contiguous() and cos.dim() == 2
          and sin.shape == cos.shape and cos.shape == (total_tokens, 128))


def _flux_rmsnorm_weight_ready(norm: nn.Module, weight: torch.Tensor) -> bool:
  return (isinstance(norm, nn.RMSNorm) and weight is not None and weight.is_cuda
          and weight.dtype == torch.bfloat16 and weight.is_contiguous() and weight.shape == (128, )
          and hasattr(norm, "eps"))


def _flux_attention(attn: nn.Module, hidden_states: torch.Tensor,
                    encoder_hidden_states: torch.Tensor | None, image_rotary_emb):
  """Run the stock ``FluxAttnProcessor`` path with fused q/k norm + RoPE."""
  processor = getattr(attn, "processor", None)
  if processor is None or processor.__class__.__name__ != "FluxAttnProcessor":
    return None
  if getattr(processor, "_attention_backend", None) is not None:
    return None
  if getattr(processor, "_parallel_config", None) is not None:
    return None
  if getattr(attn, "fused_projections", False):
    return None
  if not (hidden_states.dim() == 3 and hidden_states.shape[0] == 1
          and hidden_states.dtype == torch.bfloat16 and hidden_states.is_cuda
          and hidden_states.is_contiguous() and attn.head_dim == 128):
    return None
  if not (_is_w8a8_layer(attn.to_q) and _is_w8a8_layer(attn.to_k) and _is_w8a8_layer(attn.to_v)):
    return None
  if encoder_hidden_states is None:
    total = hidden_states.shape[1]
    if getattr(attn, "added_kv_proj_dim", None) is not None:
      return None
    if not _flux_rope_ready(image_rotary_emb, total):
      return None
    if not (_flux_rmsnorm_weight_ready(attn.norm_q, attn.norm_q.weight)
            and _flux_rmsnorm_weight_ready(attn.norm_k, attn.norm_k.weight)):
      return None
    cos, sin = image_rotary_emb
    from ...kernels import flux2_klein_qk_norm_rope

    query = attn.to_q(hidden_states).unflatten(-1, (-1, 128))
    key = attn.to_k(hidden_states).unflatten(-1, (-1, 128))
    value = attn.to_v(hidden_states).unflatten(-1, (-1, 128))
    query = flux2_klein_qk_norm_rope(query, attn.norm_q.weight, cos, sin, 0,
                                     attn.norm_q.eps).unsqueeze(0)
    key = flux2_klein_qk_norm_rope(key, attn.norm_k.weight, cos, sin, 0,
                                   attn.norm_k.eps).unsqueeze(0)
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    context = dispatch_attention_fn(query,
                                    key,
                                    value,
                                    attn_mask=None,
                                    dropout_p=0.0,
                                    backend=None,
                                    parallel_config=None)
    return context.flatten(2, 3).type_as(query)
  if not (encoder_hidden_states.dim() == 3 and encoder_hidden_states.shape[0] == 1
          and encoder_hidden_states.dtype == torch.bfloat16 and encoder_hidden_states.is_cuda
          and encoder_hidden_states.is_contiguous()
          and encoder_hidden_states.shape[-1] == hidden_states.shape[-1]):
    return None
  if (getattr(attn, "added_kv_proj_dim", None) is None or getattr(attn, "pre_only", False)
      or getattr(attn, "context_pre_only", False)):
    return None
  if not (_is_w8a8_layer(attn.add_q_proj) and _is_w8a8_layer(attn.add_k_proj) and _is_w8a8_layer(
      attn.add_v_proj) and _is_w8a8_layer(attn.to_out[0]) and _is_w8a8_layer(attn.to_add_out)):
    return None
  total = hidden_states.shape[1] + encoder_hidden_states.shape[1]
  if not _flux_rope_ready(image_rotary_emb, total):
    return None
  if not (_flux_rmsnorm_weight_ready(attn.norm_q, attn.norm_q.weight)
          and _flux_rmsnorm_weight_ready(attn.norm_k, attn.norm_k.weight)
          and _flux_rmsnorm_weight_ready(attn.norm_added_q, attn.norm_added_q.weight)
          and _flux_rmsnorm_weight_ready(attn.norm_added_k, attn.norm_added_k.weight)):
    return None
  if not (attn.norm_q.eps == attn.norm_added_q.eps and attn.norm_k.eps == attn.norm_added_k.eps):
    return None
  cos, sin = image_rotary_emb
  from ...kernels import flux2_klein_qk_norm_rope_join

  q_img = attn.to_q(hidden_states).unflatten(-1, (-1, 128))
  k_img = attn.to_k(hidden_states).unflatten(-1, (-1, 128))
  v_img = attn.to_v(hidden_states).unflatten(-1, (-1, 128))
  q_txt = attn.add_q_proj(encoder_hidden_states).unflatten(-1, (-1, 128))
  k_txt = attn.add_k_proj(encoder_hidden_states).unflatten(-1, (-1, 128))
  v_txt = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (-1, 128))
  query = flux2_klein_qk_norm_rope_join(q_img, attn.norm_q.weight, q_txt, attn.norm_added_q.weight,
                                        cos, sin, attn.norm_q.eps).unsqueeze(0)
  key = flux2_klein_qk_norm_rope_join(k_img, attn.norm_k.weight, k_txt, attn.norm_added_k.weight,
                                      cos, sin, attn.norm_k.eps).unsqueeze(0)
  value = torch.cat([v_txt, v_img], dim=1)
  from diffusers.models.attention_dispatch import dispatch_attention_fn

  context = dispatch_attention_fn(query,
                                  key,
                                  value,
                                  attn_mask=None,
                                  dropout_p=0.0,
                                  backend=None,
                                  parallel_config=None)
  context = context.flatten(2, 3).type_as(query)
  enc_out, hid_out = context.split_with_sizes(
    [encoder_hidden_states.shape[1], hidden_states.shape[1]], dim=1)
  hid_out = attn.to_out[1](attn.to_out[0](hid_out.contiguous()))
  enc_out = attn.to_add_out(enc_out.contiguous())
  return hid_out, enc_out


def fused_w8a8_flux_single_block_forward(
  self: nn.Module,
  hidden_states: torch.Tensor,
  encoder_hidden_states: torch.Tensor,
  temb: torch.Tensor,
  image_rotary_emb=None,
  joint_attention_kwargs=None,
  **kwargs,
):
  """Shared ``FluxSingleTransformerBlock`` forward with fused GELU/concat/proj_out.

  :param self: Patched single-stream FLUX block with quantized projections.
  :param hidden_states: BF16 image-token hidden states ``[1,S,D]``.
  :param encoder_hidden_states: BF16 text-token states ``[1,S_t,D]``.
  :param temb: BF16 time embedding ``[1,D]``.
  :param image_rotary_emb: Optional ``(cos, sin)`` RoPE tables.
  :param joint_attention_kwargs: Optional attention kwargs; forces the original path.
  :returns: ``(encoder_hidden_states, hidden_states)`` after the block.
  """
  if kwargs or self.training:
    return self._svdq_fused_mlp_original_forward(hidden_states, encoder_hidden_states, temb,
                                                 image_rotary_emb, joint_attention_kwargs, **kwargs)
  proj_mlp = self.proj_mlp
  proj_out = self.proj_out
  if (not _is_w8a8_layer(proj_mlp) or not _is_w8a8_layer(proj_out)
      or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda
      or not hidden_states.is_contiguous() or not encoder_hidden_states.is_contiguous()):
    return self._svdq_fused_mlp_original_forward(hidden_states, encoder_hidden_states, temb,
                                                 image_rotary_emb, joint_attention_kwargs)
  text_seq_len = encoder_hidden_states.shape[1]
  residual = torch.cat([encoder_hidden_states, hidden_states], dim=1)
  norm_hidden_states, gate = _flux_single_norm(self.norm, hidden_states, encoder_hidden_states,
                                               residual, temb)
  rows = norm_hidden_states.shape[0] * norm_hidden_states.shape[1]
  width = norm_hidden_states.shape[-1]
  x_flat = norm_hidden_states.reshape(rows, width)
  mlp_gelu_padded, partial, _ = _gelu_linear_padded(proj_mlp, x_flat)
  joint_attention_kwargs = joint_attention_kwargs or {}
  attn_output = None
  if not joint_attention_kwargs:
    attn_output = _flux_attention(self.attn, norm_hidden_states, None, image_rotary_emb)
  if attn_output is None:
    attn_output = self.attn(hidden_states=norm_hidden_states,
                            image_rotary_emb=image_rotary_emb,
                            **joint_attention_kwargs)
  attn_width = attn_output.shape[-1]
  can_residual = (residual.is_contiguous() and width == proj_out.quantized_out_features
                  and width == proj_out.out_features and gate.dim() == 2 and gate.shape[0] == 1
                  and gate.shape[1] == width and gate.is_contiguous())
  if _can_concat_fuse(proj_out, proj_mlp, attn_width):
    attn_flat = attn_output.reshape(rows, attn_width).contiguous()
    if attn_width != proj_mlp.quantized_in_features:
      attn_flat = torch.nn.functional.pad(attn_flat,
                                          (0, proj_mlp.quantized_in_features - attn_width))
    qact, ascales, lora_act = svdq_quantize_w8a8_concat(
      attn_flat,
      mlp_gelu_padded,
      proj_out.smooth_factor,
      proj_out.proj_down if proj_out.rank else None,
      partial,
      identity_smooth=True)
    if can_residual:
      out_padded = svdq_gemm_w8a8_residual(qact,
                                           proj_out.qweight,
                                           ascales,
                                           proj_out.wscales,
                                           lora_act_in=lora_act if proj_out.rank else None,
                                           lora_up=proj_out.proj_up if proj_out.rank else None,
                                           bias=proj_out.bias,
                                           residual=residual.reshape(rows, width),
                                           gate_rows=gate,
                                           gate_mask=None,
                                           gate_seq_len=rows,
                                           batch=1,
                                           m_in=rows)
      hidden_states = out_padded[:rows, :width].reshape(residual.shape)
    else:
      out_padded = svdq_gemm_w8a8(qact,
                                  proj_out.qweight,
                                  ascales,
                                  proj_out.wscales,
                                  lora_act_in=lora_act if proj_out.rank else None,
                                  lora_up=proj_out.proj_up if proj_out.rank else None,
                                  bias=proj_out.bias)
      out = out_padded[:rows, :proj_out.out_features].reshape(residual.shape)
      hidden_states = residual + gate.unsqueeze(1) * out
  else:
    mlp_dense = mlp_gelu_padded[:rows, :proj_mlp.out_features].reshape(
      norm_hidden_states.shape[0], norm_hidden_states.shape[1], proj_mlp.out_features)
    cat = torch.cat([attn_output, mlp_dense], dim=2)
    if can_residual:
      qact, ascales, lora_act = _produce(proj_out, cat.reshape(rows, proj_out.in_features))
      out_padded = svdq_gemm_w8a8_residual(qact,
                                           proj_out.qweight,
                                           ascales,
                                           proj_out.wscales,
                                           lora_act_in=lora_act if proj_out.rank else None,
                                           lora_up=proj_out.proj_up if proj_out.rank else None,
                                           bias=proj_out.bias,
                                           residual=residual.reshape(rows, width),
                                           gate_rows=gate,
                                           gate_mask=None,
                                           gate_seq_len=rows,
                                           batch=1,
                                           m_in=rows)
      hidden_states = out_padded[:rows, :width].reshape(residual.shape)
    else:
      out = proj_out(cat)
      hidden_states = residual + gate.unsqueeze(1) * out
  if hidden_states.dtype == torch.float16:
    hidden_states = hidden_states.clip(-65504, 65504)
  encoder_hidden_states, hidden_states = hidden_states[:, :
                                                       text_seq_len], hidden_states[:,
                                                                                    text_seq_len:]
  return encoder_hidden_states, hidden_states


def _flux_gelu_mlp_residual(ff: nn.Module, x: torch.Tensor, residual: torch.Tensor,
                            gate_rows: torch.Tensor) -> torch.Tensor:
  fc1 = ff.net[0].proj
  fc2 = ff.net[2]
  if (not _is_w8a8_layer(fc1) or not _is_w8a8_layer(fc2) or x.dtype != torch.bfloat16
      or not x.is_cuda or not x.is_contiguous() or residual.dtype != torch.bfloat16
      or not residual.is_contiguous() or x.dim() != 3 or residual.dim() != 3 or x.shape[0] != 1
      or residual.shape[0] != 1 or x.shape[1] != residual.shape[1]
      or residual.shape[2] != fc2.quantized_out_features
      or fc2.out_features != fc2.quantized_out_features or gate_rows.dim() != 2
      or gate_rows.shape[0] != 1 or gate_rows.shape[1] != fc2.quantized_out_features
      or not gate_rows.is_contiguous()):
    out = ff(x)
    return residual + gate_rows.unsqueeze(1) * out
  rows = x.shape[0] * x.shape[1]
  width = x.shape[-1]
  out1, partial, _ = _gelu_linear_padded(fc1, x.reshape(rows, width))
  inp = out1[:rows] if out1.shape[0] != rows else out1
  partial_amax = partial if fc2._identity_smooth else None
  packed = svdq_quantize_w8a8(inp,
                              fc2.smooth_factor,
                              fc2.proj_down if fc2.rank else None,
                              pad_rows=True,
                              identity_smooth=fc2._identity_smooth,
                              partial_amax=partial_amax)
  qact, ascales, lora_act = packed
  out_padded = svdq_gemm_w8a8_residual(qact,
                                       fc2.qweight,
                                       ascales,
                                       fc2.wscales,
                                       lora_act_in=lora_act if fc2.rank else None,
                                       lora_up=fc2.proj_up if fc2.rank else None,
                                       bias=fc2.bias,
                                       residual=residual.reshape(rows, fc2.quantized_out_features),
                                       gate_rows=gate_rows,
                                       gate_mask=None,
                                       gate_seq_len=rows,
                                       batch=1,
                                       m_in=rows)
  return out_padded[:rows, :fc2.out_features].reshape(residual.shape)


def fused_w8a8_flux_block_forward(
  self: nn.Module,
  hidden_states: torch.Tensor,
  encoder_hidden_states: torch.Tensor,
  temb: torch.Tensor,
  image_rotary_emb=None,
  joint_attention_kwargs=None,
  **kwargs,
):
  """Shared ``FluxTransformerBlock`` forward with fused GELU MLPs and residual gates.

  :param self: Patched dual-stream FLUX block with quantized projections.
  :param hidden_states: BF16 image-token hidden states ``[1,S,D]``.
  :param encoder_hidden_states: BF16 text-token states ``[1,S_t,D]``.
  :param temb: BF16 time embedding ``[1,D]``.
  :param image_rotary_emb: Optional ``(cos, sin)`` RoPE tables.
  :param joint_attention_kwargs: Optional attention kwargs; forces the original path.
  :returns: ``(encoder_hidden_states, hidden_states)`` after the block.
  """
  if kwargs or self.training:
    return self._svdq_fused_mlp_original_forward(hidden_states, encoder_hidden_states, temb,
                                                 image_rotary_emb, joint_attention_kwargs, **kwargs)
  if (hidden_states.dim() != 3 or hidden_states.shape[0] != 1 or encoder_hidden_states.shape[0] != 1
      or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda
      or not hidden_states.is_contiguous() or not encoder_hidden_states.is_contiguous()
      or encoder_hidden_states.dtype != torch.bfloat16):
    return self._svdq_fused_mlp_original_forward(hidden_states, encoder_hidden_states, temb,
                                                 image_rotary_emb, joint_attention_kwargs)
  if joint_attention_kwargs and any(
      key in joint_attention_kwargs
      for key in ("ip_adapter_image_embeds", "ip_hidden_states", "ip_adapter_masks")):
    return self._svdq_fused_mlp_original_forward(hidden_states, encoder_hidden_states, temb,
                                                 image_rotary_emb, joint_attention_kwargs)
  norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = _flux_norm1(
    self.norm1, hidden_states, temb)
  (norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp,
   c_gate_mlp) = _flux_norm1(self.norm1_context, encoder_hidden_states, temb)
  joint_attention_kwargs = joint_attention_kwargs or {}
  attention_outputs = None
  if not joint_attention_kwargs:
    attention_outputs = _flux_attention(self.attn, norm_hidden_states, norm_encoder_hidden_states,
                                        image_rotary_emb)
  if attention_outputs is None:
    attention_outputs = self.attn(hidden_states=norm_hidden_states,
                                  encoder_hidden_states=norm_encoder_hidden_states,
                                  image_rotary_emb=image_rotary_emb,
                                  **joint_attention_kwargs)
  ip_attn_output = None
  if len(attention_outputs) == 2:
    attn_output, context_attn_output = attention_outputs
  elif len(attention_outputs) == 3:
    attn_output, context_attn_output, ip_attn_output = attention_outputs
  else:
    return self._svdq_fused_mlp_original_forward(hidden_states, encoder_hidden_states, temb,
                                                 image_rotary_emb, joint_attention_kwargs)
  attn_output = gate_msa.unsqueeze(1) * attn_output
  hidden_states = hidden_states + attn_output
  norm_hidden_states = _flux_norm2(self.norm2, hidden_states, scale_mlp, shift_mlp)
  hidden_states = _flux_gelu_mlp_residual(self.ff, norm_hidden_states, hidden_states, gate_mlp)
  if ip_attn_output is not None:
    hidden_states = hidden_states + ip_attn_output
  context_attn_output = c_gate_msa.unsqueeze(1) * context_attn_output
  encoder_hidden_states = encoder_hidden_states + context_attn_output
  norm_encoder_hidden_states = _flux_norm2(self.norm2_context, encoder_hidden_states, c_scale_mlp,
                                           c_shift_mlp)
  encoder_hidden_states = _flux_gelu_mlp_residual(self.ff_context, norm_encoder_hidden_states,
                                                  encoder_hidden_states, c_gate_mlp)
  if encoder_hidden_states.dtype == torch.float16:
    encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
  return encoder_hidden_states, hidden_states


def fused_w8a8_swiglu_mlp_forward(self: nn.Module, hidden_states: torch.Tensor, *args,
                                  **kwargs) -> torch.Tensor:
  """Shared ``QwenImage21SwiGLUFeedForward`` forward (MLP only, no block state).

  :param self: Patched gated MLP owning quantized ``proj``/``gate_layer``/``out`` layers.
  :param hidden_states: BF16 input activation.
  :returns: BF16 MLP output.
  """
  if self.training or args or kwargs:
    return self._svdq_fused_mlp_original_forward(hidden_states, *args, **kwargs)
  gate = self.gate_layer
  up = self.proj
  down = self.out
  if (not _swiglu_layers_ok(gate, up, down) or hidden_states.dtype != torch.bfloat16
      or not hidden_states.is_cuda):
    return self._svdq_fused_mlp_original_forward(hidden_states)
  shape = hidden_states.shape
  rows = hidden_states.numel() // shape[-1]
  if rows == 0:
    return hidden_states.new_empty((*shape[:-1], down.out_features))
  x_flat = hidden_states.reshape(rows, shape[-1])
  result = _swiglu_product(gate, up, x_flat, rows)
  if result is None:
    return self._svdq_fused_mlp_original_forward(hidden_states)
  product, partial = result
  qact, ascales, lora_act = _down_produce(down, product, partial, rows)
  out = svdq_gemm_w8a8(qact,
                       down.qweight,
                       ascales,
                       down.wscales,
                       lora_act_in=lora_act if down.rank else None,
                       lora_up=down.proj_up if down.rank else None,
                       bias=down.bias)
  return out[:rows, :down.out_features].reshape(*shape[:-1], down.out_features)


def _swiglu_residual(mlp: nn.Module, x: torch.Tensor, hidden_states: torch.Tensor,
                     gate_rows: torch.Tensor, target_token_mask: torch.Tensor | None):
  gate = mlp.gate_layer
  up = mlp.proj
  down = mlp.out
  if not _swiglu_layers_ok(gate, up, down):
    return None
  if hidden_states.dim() != 3 or hidden_states.shape[0] != 1:
    return None
  if (hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda
      or not hidden_states.is_contiguous()):
    return None
  if x.dtype != torch.bfloat16 or not x.is_cuda or x.shape[0] != 1:
    return None
  rows = hidden_states.shape[1]
  width = hidden_states.shape[2]
  if x.shape[1] != rows:
    return None
  if width != down.quantized_out_features or width != down.out_features:
    return None
  if (gate_rows.dtype != torch.bfloat16 or not gate_rows.is_contiguous()
      or gate_rows.shape[1] != width or gate_rows.shape[0] not in (1, 2)):
    return None
  mask = target_token_mask
  if gate_rows.shape[0] == 1:
    mask = None
  elif mask is not None:
    if mask.numel() != rows:
      return None
    if (not mask.is_cuda or mask.dtype not in (torch.bool, torch.uint8)
        or not mask.is_contiguous()):
      return None
  else:
    return None
  x_flat = x.reshape(rows, x.shape[-1])
  result = _swiglu_product(gate, up, x_flat, rows)
  if result is None:
    return None
  product, partial = result
  qact, ascales, lora_act = _down_produce(down, product, partial, rows)
  residual = hidden_states.reshape(rows, width)
  out = svdq_gemm_w8a8_residual(qact,
                                down.qweight,
                                ascales,
                                down.wscales,
                                lora_act_in=lora_act if down.rank else None,
                                lora_up=down.proj_up if down.rank else None,
                                bias=down.bias,
                                residual=residual,
                                gate_rows=gate_rows,
                                gate_mask=mask,
                                gate_seq_len=rows,
                                batch=1,
                                m_in=rows)
  return out[:rows, :width].reshape(hidden_states.shape)


def _call_qwen_block_original(self: nn.Module, hidden_states: torch.Tensor,
                              modulation: torch.Tensor, rotary_emb, attention_mask,
                              target_token_mask, layer_cache, kv_cache_mode, cache_write_slice,
                              segments, key_valid, kv_caches, cp_meta):
  original = self._svdq_fused_mlp_block_original_forward
  kwargs = dict(hidden_states=hidden_states,
                modulation=modulation,
                rotary_emb=rotary_emb,
                attention_mask=attention_mask,
                target_token_mask=target_token_mask,
                layer_cache=layer_cache,
                kv_cache_mode=kv_cache_mode,
                cache_write_slice=cache_write_slice,
                segments=segments,
                key_valid=key_valid)
  if ((kv_caches is not None or cp_meta is not None)
      and getattr(self, "_svdq_qwen_block_accepts_kv_kwargs", False)):
    kwargs["kv_caches"] = kv_caches
    kwargs["cp_meta"] = cp_meta
  return original(**kwargs)


def _qwen_qkv_shared(attn: nn.Module, hidden_states: torch.Tensor):
  # The shared-producer path is disabled under compile: the measured compile graph regressed when
  # the three projections were replaced by one opaque op, so compile keeps the three per-layer
  # producers and only uses the fused kernels downstream.
  if torch.compiler.is_compiling():
    return None
  to_q, to_k, to_v = attn.to_q, attn.to_k, attn.to_v
  if not (_is_w8a8_layer(to_q) and _is_w8a8_layer(to_k) and _is_w8a8_layer(to_v)):
    return None
  if not (to_q._identity_smooth and to_k._identity_smooth and to_v._identity_smooth):
    return None
  in_features = to_q.quantized_in_features
  if to_k.quantized_in_features != in_features or to_v.quantized_in_features != in_features:
    return None
  same_out = (to_k.quantized_out_features == to_q.quantized_out_features
              and to_v.quantized_out_features == to_q.quantized_out_features
              and to_k.out_features == to_q.out_features and to_v.out_features == to_q.out_features)
  if hidden_states.shape[-1] > in_features:
    return None
  rows = hidden_states.numel() // hidden_states.shape[-1]
  flat = hidden_states.reshape(rows, hidden_states.shape[-1])
  if flat.shape[1] != in_features:
    flat = torch.nn.functional.pad(flat, (0, in_features - flat.shape[1]))
  flat = flat.contiguous()
  # Compute the two D-only operands first so the shared quantized activation is written last and
  # stays hot in L2 for all three GEMMs.
  d_k = svdq_lora_down_w8a8(flat, to_k.proj_down) if to_k.rank else None
  d_v = svdq_lora_down_w8a8(flat, to_v.proj_down) if to_v.rank else None
  qact, ascales, d_q = svdq_quantize_w8a8(flat,
                                          to_q.smooth_factor,
                                          to_q.proj_down if to_q.rank else None,
                                          pad_rows=True,
                                          identity_smooth=True)
  same_bias = ((to_q.bias is None) == (to_k.bias is None) == (to_v.bias is None))
  same_rank = to_q.rank == to_k.rank == to_v.rank
  if same_bias and same_rank and same_out:
    from ...kernels import svdq_gemm_w8a8_qkv

    q, k, v = svdq_gemm_w8a8_qkv(qact,
                                 to_q.qweight,
                                 to_k.qweight,
                                 to_v.qweight,
                                 ascales,
                                 to_q.wscales,
                                 to_k.wscales,
                                 to_v.wscales,
                                 lora_act_q=d_q if to_q.rank else None,
                                 lora_up_q=to_q.proj_up if to_q.rank else None,
                                 lora_act_k=d_k if to_k.rank else None,
                                 lora_up_k=to_k.proj_up if to_k.rank else None,
                                 lora_act_v=d_v if to_v.rank else None,
                                 lora_up_v=to_v.proj_up if to_v.rank else None,
                                 bias_q=to_q.bias,
                                 bias_k=to_k.bias,
                                 bias_v=to_v.bias)
    outputs = [
      q[:rows, :to_q.out_features].reshape(*hidden_states.shape[:-1], to_q.out_features),
      k[:rows, :to_k.out_features].reshape(*hidden_states.shape[:-1], to_k.out_features),
      v[:rows, :to_v.out_features].reshape(*hidden_states.shape[:-1], to_v.out_features),
    ]
    return outputs[0], outputs[1], outputs[2]
  outputs = []
  for layer, d_layer in ((to_q, d_q), (to_k, d_k), (to_v, d_v)):
    out = svdq_gemm_w8a8(qact,
                         layer.qweight,
                         ascales,
                         layer.wscales,
                         lora_act_in=d_layer if layer.rank else None,
                         lora_up=layer.proj_up if layer.rank else None,
                         bias=layer.bias)
    outputs.append(out[:rows, :layer.out_features].reshape(*hidden_states.shape[:-1],
                                                           layer.out_features))
  return outputs[0], outputs[1], outputs[2]


def _qwen_prepare_qk_rope(query: torch.Tensor, key: torch.Tensor, attn: nn.Module,
                          rotary_emb: torch.Tensor | None, value_dtype: torch.dtype):
  """Per-head RMSNorm plus interleaved RoPE, using the fused kernel when applicable."""
  if rotary_emb is not None:
    from ...models.pipelines.qwen_image21 import fused_ops

    weight_q = getattr(attn.norm_q, "weight", None)
    weight_k = getattr(attn.norm_k, "weight", None)
    if (fused_ops.FUSED_OPS_ENABLED and "qk_norm_rope" in fused_ops.ACTIVE_OPS
        and value_dtype == torch.bfloat16 and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16 and query.is_cuda and key.is_cuda and query.is_contiguous()
        and key.is_contiguous() and query.shape[-1] == 128 and key.shape[-1] == 128
        and weight_q is not None and weight_k is not None and weight_q.is_cuda and weight_k.is_cuda
        and weight_q.dtype == torch.bfloat16 and weight_k.dtype == torch.bfloat16
        and weight_q.is_contiguous() and weight_k.is_contiguous()
        and rotary_emb.dtype == torch.complex64 and rotary_emb.shape[0] == query.shape[1]
        and rotary_emb.shape[0] == key.shape[1]):
      from ...kernels import qwen_image21_qk_norm_rope

      cos, sin = fused_ops.rotary_cos_sin(rotary_emb)
      query = qwen_image21_qk_norm_rope(query, weight_q, cos, sin, attn.norm_q.eps,
                                        fused_ops.ROTATION_VARIANT)
      key = qwen_image21_qk_norm_rope(key, weight_k, cos, sin, attn.norm_k.eps,
                                      fused_ops.ROTATION_VARIANT)
      return query, key
  from diffusers.models.transformers.transformer_qwenimage21 import apply_rotary_emb_qwen

  query = attn.norm_q(query).to(value_dtype)
  key = attn.norm_k(key).to(value_dtype)
  if rotary_emb is not None:
    query = apply_rotary_emb_qwen(query, rotary_emb, use_real=False)
    key = apply_rotary_emb_qwen(key, rotary_emb, use_real=False)
  return query, key


def _qwen_attention_context(attn: nn.Module, hidden_states: torch.Tensor, attention_mask,
                            rotary_emb, layer_cache, kv_cache_mode, cache_write_slice, segments,
                            key_valid) -> torch.Tensor | None:
  processor = getattr(attn, "processor", None)
  if processor is None or processor.__class__.__name__ != "QwenImage21AttnProcessor":
    return None
  if getattr(processor, "_attention_backend", None) is not None:
    return None
  if getattr(processor, "_parallel_config", None) is not None:
    return None
  projections = _qwen_qkv_shared(attn, hidden_states)
  if projections is None:
    projections = (attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states))
  query, key, value = projections
  head_dim = attn.inner_dim // attn.heads
  query = query.unflatten(-1, (-1, head_dim))
  key = key.unflatten(-1, (-1, head_dim))
  value = value.unflatten(-1, (-1, head_dim))
  query, key = _qwen_prepare_qk_rope(query, key, attn, rotary_emb, value.dtype)
  if layer_cache is not None:
    if kv_cache_mode == "extract" and cache_write_slice is not None:
      layer_cache.store(key[:, cache_write_slice].clone(), value[:, cache_write_slice].clone())
    elif kv_cache_mode == "cached":
      cached_k, cached_v = layer_cache.get()
      key = torch.cat([cached_k, key], dim=1)
      value = torch.cat([cached_v, value], dim=1)
  from diffusers.models.attention_dispatch import dispatch_attention_fn

  seq_len_q = query.shape[1]
  if segments is None:
    context = dispatch_attention_fn(query,
                                    key,
                                    value,
                                    attn_mask=attention_mask,
                                    dropout_p=0.0,
                                    backend=None,
                                    parallel_config=None)
  else:
    prefix_len = segments[-1][1] if segments else 0
    outputs = []
    for start, end, is_text in segments:
      seg_mask = None
      if is_text:
        seg_len = end - start
        seg_mask = torch.cat([
          torch.ones(seg_len, start, dtype=torch.bool, device=query.device),
          torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
        ],
                             dim=1)[None, None]
      if key_valid is not None:
        seg_key_valid = key_valid[:, None, None, :end]
        seg_mask = seg_key_valid if seg_mask is None else (seg_mask & seg_key_valid)
      outputs.append(
        dispatch_attention_fn(query[:, start:end],
                              key[:, :end],
                              value[:, :end],
                              attn_mask=seg_mask,
                              dropout_p=0.0,
                              backend=None,
                              parallel_config=None))
    outputs.append(
      dispatch_attention_fn(query[:, prefix_len:],
                            key,
                            value,
                            attn_mask=None if key_valid is None else key_valid[:, None, None, :],
                            dropout_p=0.0,
                            backend=None,
                            parallel_config=None))
    context = torch.cat(outputs, dim=1)
  context = context[:, :seq_len_q]
  return context.flatten(2, 3).type_as(query)


def _qwen_fused_attention_residual(block: nn.Module, hidden_states: torch.Tensor,
                                   img_modulated: torch.Tensor, img_gate1: torch.Tensor,
                                   attention_mask, rotary_emb, layer_cache, kv_cache_mode,
                                   cache_write_slice, segments, key_valid,
                                   target_token_mask) -> torch.Tensor | None:
  if (img_modulated.dtype != torch.bfloat16 or not img_modulated.is_cuda
      or not img_modulated.is_contiguous()):
    return None
  context = _qwen_attention_context(block.attn, img_modulated, attention_mask, rotary_emb,
                                    layer_cache, kv_cache_mode, cache_write_slice, segments,
                                    key_valid)
  if context is None:
    return None
  out_layer = block.attn.to_out[0]
  out_drop = block.attn.to_out[1] if len(block.attn.to_out) > 1 else None
  width = hidden_states.shape[-1]
  rows = hidden_states.shape[1]
  residual_valid = (not block.training and isinstance(out_drop, nn.Dropout) and out_drop.p == 0.0
                    and hidden_states.shape[0] == 1 and hidden_states.is_contiguous()
                    and _is_w8a8_layer(out_layer) and out_layer.quantized_out_features == width
                    and out_layer.out_features == width and img_gate1.dtype == torch.bfloat16
                    and img_gate1.is_contiguous() and img_gate1.dim() == 2
                    and img_gate1.shape[0] in (1, 2) and img_gate1.shape[1] == width)
  mask = target_token_mask
  if img_gate1.shape[0] == 1:
    mask = None
  elif mask is None:
    residual_valid = False
  elif mask.numel() != rows:
    residual_valid = False
  elif (not mask.is_cuda or mask.dtype not in (torch.bool, torch.uint8)
        or not mask.is_contiguous()):
    residual_valid = False
  if residual_valid:
    qact, ascales, lora_act = _produce(out_layer, context.reshape(rows, context.shape[-1]))
    out_padded = svdq_gemm_w8a8_residual(qact,
                                         out_layer.qweight,
                                         ascales,
                                         out_layer.wscales,
                                         lora_act_in=lora_act if out_layer.rank else None,
                                         lora_up=out_layer.proj_up if out_layer.rank else None,
                                         bias=out_layer.bias,
                                         residual=hidden_states.reshape(rows, width),
                                         gate_rows=img_gate1,
                                         gate_mask=mask,
                                         gate_seq_len=rows,
                                         batch=1,
                                         m_in=rows)
    return out_padded[:rows, :width].reshape(hidden_states.shape)
  out = block.attn.to_out[0](context)
  out = block.attn.to_out[1](out)
  return _qwen_gated_residual(hidden_states, img_gate1, target_token_mask, out)


def _qwen_ln_modulate(x: torch.Tensor, params: torch.Tensor, target_token_mask: torch.Tensor | None,
                      eps: float) -> tuple[torch.Tensor, torch.Tensor]:
  from ...models.pipelines.qwen_image21 import fused_ops

  dim = x.shape[-1]
  mask = target_token_mask
  if mask is not None and mask.numel() != x.shape[1]:
    mask = None
  fusable = (fused_ops.FUSED_OPS_ENABLED and "ln_modulate" in fused_ops.ACTIVE_OPS
             and x.shape[0] == 1 and x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
             and x.numel() % 8 == 0 and dim % 128 == 0 and dim <= 4096 and params.is_cuda
             and params.dtype == x.dtype and params.dim() == 2 and params.stride(-1) == 1
             and params.shape[-1] == 2 * dim and params.shape[0] == (2 if mask is not None else 1)
             and (mask is None or
                  (mask.is_cuda and mask.dtype == torch.bool and mask.is_contiguous())))
  if fusable:
    from ...kernels import qwen_image21_ln_modulate

    scale, gate = params.chunk(2, dim=-1)
    one_plus = (1 + scale).contiguous()
    gate_rows = gate.tanh().contiguous()
    return qwen_image21_ln_modulate(x, one_plus, mask, eps), gate_rows
  return fused_ops._eager_ln_modulate(x, params, mask, eps)


def _qwen_eager_gated_residual(hidden_states: torch.Tensor, gate_rows: torch.Tensor,
                               mask: torch.Tensor | None, update: torch.Tensor) -> torch.Tensor:
  if mask is None:
    return hidden_states + gate_rows.unsqueeze(1) * update
  real, zero = gate_rows[:-1].unsqueeze(1), gate_rows[-1:].unsqueeze(0)
  return hidden_states + torch.where(mask.view(1, -1, 1), real, zero) * update


def _qwen_gated_residual(hidden_states: torch.Tensor, gate_rows: torch.Tensor,
                         target_token_mask: torch.Tensor | None,
                         update: torch.Tensor) -> torch.Tensor:
  mask = target_token_mask
  if mask is not None and mask.numel() != hidden_states.shape[1]:
    mask = None
  return _qwen_eager_gated_residual(hidden_states, gate_rows, mask, update)


def fused_w8a8_qwen_block_forward(
  self: nn.Module,
  hidden_states: torch.Tensor,
  modulation: torch.Tensor,
  rotary_emb: torch.Tensor | None = None,
  attention_mask=None,
  target_token_mask: torch.Tensor | None = None,
  layer_cache=None,
  kv_cache_mode: str | None = None,
  cache_write_slice: slice | None = None,
  segments=None,
  key_valid: torch.Tensor | None = None,
  kv_caches=None,
  cp_meta=None,
  **kwargs,
):
  """Shared ``QwenImage21TransformerBlock`` forward with fused LN/modulate, MLP and residual.

  :param self: Patched Qwen-Image 2.1 transformer block.
  :param hidden_states: BF16 residual stream ``[1,S,D]``.
  :param modulation: Shared modulation chunk ``[1 or 2, 4D]``.
  :param rotary_emb: Optional complex64 rotary table ``[S, D // 2]``.
  :param attention_mask: Optional attention mask forwarded to the processor.
  :param target_token_mask: Optional bool mask selecting target-image tokens.
  :param layer_cache: Per-layer KV cache or cache container.
  :param kv_cache_mode: ``"extract"``, ``"cached"`` or ``None``.
  :param cache_write_slice: Prefix slice stored on the extract step.
  :param segments: Optional prefix segment descriptors.
  :param key_valid: Optional padding mask over keys.
  :param kv_caches: Cache container forwarded by cache-dit's patched transformer.
  :param cp_meta: Optional context-parallel metadata.
  :returns: Updated BF16 residual stream.
  """
  if kwargs or self.training:
    return _call_qwen_block_original(self, hidden_states, modulation, rotary_emb, attention_mask,
                                     target_token_mask, layer_cache, kv_cache_mode,
                                     cache_write_slice, segments, key_valid, kv_caches, cp_meta)
  if (hidden_states.dim() != 3 or hidden_states.shape[0] != 1
      or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda
      or not hidden_states.is_contiguous()):
    return _call_qwen_block_original(self, hidden_states, modulation, rotary_emb, attention_mask,
                                     target_token_mask, layer_cache, kv_cache_mode,
                                     cache_write_slice, segments, key_valid, kv_caches, cp_meta)
  if kv_caches is not None:
    layer_cache = kv_caches
  if layer_cache is not None and hasattr(layer_cache, "get_layer"):
    from ...normalization.passes.qwen_image21 import _resolve_layer_cache

    layer_cache = _resolve_layer_cache(self, layer_cache)

  mod1, mod2 = modulation.chunk(2, dim=-1)
  img_modulated, img_gate1 = _qwen_ln_modulate(hidden_states, mod1, target_token_mask,
                                               self.img_norm1.eps)
  fused_attn = None
  if cp_meta is None:
    fused_attn = _qwen_fused_attention_residual(self, hidden_states, img_modulated, img_gate1,
                                                attention_mask, rotary_emb, layer_cache,
                                                kv_cache_mode, cache_write_slice, segments,
                                                key_valid, target_token_mask)
  if fused_attn is None:
    attn_kwargs = dict(
      attention_mask=attention_mask,
      rotary_emb=rotary_emb,
      layer_cache=layer_cache,
      kv_cache_mode=kv_cache_mode,
      cache_write_slice=cache_write_slice,
      segments=segments,
      key_valid=key_valid,
    )
    if cp_meta is not None:
      attn_kwargs["cp_meta"] = cp_meta
    attn_output = self.attn(hidden_states=img_modulated, **attn_kwargs)
    hidden_states = _qwen_gated_residual(hidden_states, img_gate1, target_token_mask, attn_output)
  else:
    hidden_states = fused_attn

  img_modulated2, img_gate2 = _qwen_ln_modulate(hidden_states, mod2, target_token_mask,
                                                self.img_norm2.eps)
  fused_out = _swiglu_residual(self.img_mlp, img_modulated2, hidden_states, img_gate2,
                               target_token_mask)
  if fused_out is None:
    mlp_out = self.img_mlp(img_modulated2)
    hidden_states = _qwen_gated_residual(hidden_states, img_gate2, target_token_mask, mlp_out)
  else:
    hidden_states = fused_out
  if hidden_states.dtype == torch.float16:
    hidden_states = hidden_states.clip(-65504, 65504)
  return hidden_states


def clear_fused_mlp_patches(module: nn.Module) -> None:
  """Restore SVDQ-FP8 fused-MLP forwards and release merged buffers and hooks."""
  if not isinstance(module, nn.Module):
    return
  from ...caching.v2.installer import _block_forward_attribute

  for submodule in module.modules():
    if getattr(submodule, "_svdq_fused_w8a8_patch", False):
      restored_forward = getattr(submodule, "_svdq_fused_mlp_block_original_forward", None)
      if hasattr(submodule, "_svdq_fused_mlp_original_forward"):
        restored_forward = submodule._svdq_fused_mlp_original_forward
      handled_by_installer = False
      ref = submodule.__dict__.get("_cache_dit_v2_installer_ref")
      installer = ref() if ref is not None else None
      if (installer is not None and getattr(installer, "installed", False)
          and not getattr(installer, "released", True) and restored_forward is not None):
        record = next((r for r in reversed(installer.records) if r.block is submodule), None)
        if record is not None and submodule.__dict__.get(record.attribute) is record.wrapper:
          installer.replace_block_forward(submodule, restored_forward)
          handled_by_installer = True
      if restored_forward is not None and not handled_by_installer:
        target_attr = _block_forward_attribute(submodule)
        if target_attr == "_old_forward":
          # Offload owns the outer block.forward wrapper; restore the inner slot it calls.
          submodule._old_forward = restored_forward
        else:
          submodule.forward = restored_forward
        # If a fused forward also sits behind _old_forward (patch applied before the offload
        # hook wrapped it), restore that inner slot too so no fused reference leaks.
        old_forward = getattr(submodule, "_old_forward", None)
        if old_forward is not None and old_forward != restored_forward:
          old_func = getattr(old_forward, "__func__", None)
          if (getattr(old_func, "__module__", None) == __name__
              and getattr(old_func, "__name__", "").startswith("fused_w8a8_")):
            submodule._old_forward = restored_forward
      if restored_forward is not None:
        for orig_attr in ("_svdq_fused_mlp_block_original_forward",
                          "_svdq_fused_mlp_original_forward"):
          if hasattr(submodule, orig_attr):
            delattr(submodule, orig_attr)
      for attr in ("_svdq_fused_mlp_pass", "_svdq_fused_w8a8_patch",
                   "_svdq_qwen_block_accepts_kv_kwargs"):
        if hasattr(submodule, attr):
          delattr(submodule, attr)
    for attr in ("_svdq_merged_up_ref", "_svdq_merged_ready", "_svdq_merged_hook"):
      if hasattr(submodule, attr):
        value = getattr(submodule, attr)
        if attr == "_svdq_merged_hook" and value is not None:
          value.remove()
        delattr(submodule, attr)
    if "_apply" in submodule.__dict__:
      del submodule.__dict__["_apply"]
    for name in _MERGED_BUFFERS:
      if name in submodule._buffers:
        del submodule._buffers[name]
      if name in submodule._non_persistent_buffers_set:
        submodule._non_persistent_buffers_set.discard(name)


__all__ = [
  "clear_fused_mlp_patches",
  "fused_w8a8_flux_block_forward",
  "fused_w8a8_flux_single_block_forward",
  "fused_w8a8_gelu_mlp",
  "fused_w8a8_gelu_mlp_forward",
  "fused_w8a8_gelu_proj_forward",
  "fused_w8a8_identity_forward",
  "fused_w8a8_qwen_block_forward",
  "fused_w8a8_swiglu_mlp_forward",
  "prepare_merged_weights",
]
