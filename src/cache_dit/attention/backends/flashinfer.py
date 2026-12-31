"""Explicit opt-in FlashInfer FA2 attention backend."""

from typing import Optional

import torch

from .register import (
  _AttnBackend,
  _AttnBackendRegistry,
  _context_parallel_attention,
  _ContextParallelConfig,
)


def _load_flashinfer():
  """Load the optional dependency only when the explicit backend is called.

  :returns: Imported ``flashinfer`` module.
  """
  try:
    import flashinfer
  except Exception as error:
    raise RuntimeError(
      "flashinfer attention is not available. Install a compatible flashinfer build to opt in."
    ) from error
  return flashinfer


def _validate_flashinfer_options(
  attn_mask: Optional[torch.Tensor],
  dropout_p: float,
  is_causal: bool,
  enable_gqa: bool,
  return_lse: bool,
) -> None:
  """Reject options outside the dense FlashInfer FA2 forward contract.

  :param attn_mask: Must be ``None``.
  :param dropout_p: Must be zero.
  :param is_causal: Must be ``False``.
  :param enable_gqa: Must be ``False``.
  :param return_lse: Must be ``False``.
  """
  if attn_mask is not None:
    raise ValueError("flashinfer attention does not support attn_mask.")
  if dropout_p != 0.0:
    raise ValueError("flashinfer attention does not support dropout.")
  if is_causal:
    raise ValueError("flashinfer attention currently supports dense non-causal attention only.")
  if enable_gqa:
    raise ValueError("flashinfer attention currently supports dense MHA only.")
  if return_lse:
    raise ValueError("flashinfer attention does not support return_lse on this path.")


def _validate_flashinfer_qkv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
  """Validate B1 dense-MHA tensors accepted by the FlashInfer FA2 wrapper.

  :param query: Query shaped ``(1,N,H,D)``.
  :param key: Key shaped like query.
  :param value: Value shaped like query.
  """
  if query.dim() != 4:
    raise ValueError(f"flashinfer attention expects (B,N,H,D) tensors, got {tuple(query.shape)}.")
  if query.shape[0] != 1:
    raise ValueError(f"flashinfer attention currently requires B=1, got B={query.shape[0]}.")
  if key.shape != query.shape or value.shape != query.shape:
    raise ValueError("flashinfer attention requires dense MHA with identical Q/K/V shapes.")
  if query.device != key.device or query.device != value.device:
    raise ValueError("flashinfer attention requires Q/K/V on one device.")
  if query.dtype != key.dtype or query.dtype != value.dtype:
    raise ValueError("flashinfer attention requires Q/K/V with one dtype.")
  if query.device.type != "cuda":
    raise ValueError("flashinfer attention requires CUDA tensors.")
  if query.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError(f"flashinfer FA2 requires fp16 or bf16 inputs, got {query.dtype}.")
  if any(tensor.stride(-1) != 1 for tensor in (query, key, value)):
    raise ValueError("flashinfer FA2 requires a contiguous last dimension for Q/K/V.")


def _flashinfer_prefill(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                        scale: Optional[float]) -> torch.Tensor:
  """Call FlashInfer's FA2 prefill kernel with three-dimensional NHD inputs.

  :param query: Query shaped ``(1,N,H,D)``.
  :param key: Key shaped like query.
  :param value: Value shaped like query.
  :param scale: Pre-softmax scaling; ``None`` selects the vendor default.
  :returns: Attention output shaped ``(1,N,H,D)``.
  """
  flashinfer = _load_flashinfer()
  out = flashinfer.single_prefill_with_kv_cache(
    query[0],
    key[0],
    value[0],
    causal=False,
    kv_layout="NHD",
    sm_scale=scale,
    backend="fa2",
    return_lse=False,
  )
  return out.unsqueeze(0)


def _flashinfer_attention_forward_op(
  ctx: torch.autograd.function.FunctionCtx,
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attn_mask: Optional[torch.Tensor] = None,
  dropout_p: float = 0.0,
  is_causal: bool = False,
  scale: Optional[float] = None,
  enable_gqa: bool = False,
  return_lse: bool = False,
  _save_ctx: bool = True,
  _cp_config: Optional["_ContextParallelConfig"] = None,
):
  """Adapt the standard CP forward-op signature to FlashInfer FA2."""
  _validate_flashinfer_options(attn_mask, dropout_p, is_causal, enable_gqa, return_lse)
  _validate_flashinfer_qkv(query, key, value)
  return _flashinfer_prefill(query, key, value, scale)


def _flashinfer_attention_backward_op(
  ctx: torch.autograd.function.FunctionCtx,
  grad_out: torch.Tensor,
  *args,
):
  raise NotImplementedError("Backward pass is not implemented for flashinfer attention.")


@_AttnBackendRegistry.register(
  _AttnBackend.FLASHINFER,
  constraints=[],
  supports_context_parallel=True,
  supports_return_lse=False,
)
def _flashinfer_attention(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attn_mask: Optional[torch.Tensor] = None,
  dropout_p: float = 0.0,
  is_causal: bool = False,
  scale: Optional[float] = None,
  enable_gqa: bool = False,
  return_lse: bool = False,
  cp_gqa_strategy: Optional[str] = None,
  _cp_config: Optional["_ContextParallelConfig"] = None,
) -> torch.Tensor:
  """Run explicit opt-in FlashInfer FA2 for B1 dense MHA inference.

  :param query: Query shaped ``(1,N,H,D)``, fp16 or bf16 on CUDA.
  :param key: Key shaped like query.
  :param value: Value shaped like query.
  :param attn_mask: Unsupported; must be ``None``.
  :param dropout_p: Unsupported; must be zero.
  :param is_causal: Unsupported; must be ``False``.
  :param scale: Pre-softmax scaling; ``None`` selects the vendor default.
  :param enable_gqa: Unsupported; must be ``False``.
  :param return_lse: Unsupported; must be ``False``.
  :param cp_gqa_strategy: Unsupported; must be ``None``.
  :param _cp_config: Optional pure-Ulysses context parallel config.
  :returns: Attention output shaped ``(1,N,H,D)``.
  """
  _validate_flashinfer_options(attn_mask, dropout_p, is_causal, enable_gqa, return_lse)
  if cp_gqa_strategy is not None:
    raise ValueError("flashinfer attention does not support CP GQA strategies.")
  if _cp_config is not None and _cp_config.ring_degree > 1:
    raise ValueError("flashinfer context parallelism currently requires pure Ulysses.")
  _validate_flashinfer_qkv(query, key, value)
  if _cp_config is None:
    return _flashinfer_prefill(query, key, value, scale)
  return _context_parallel_attention(
    query,
    key,
    value,
    None,
    0.0,
    False,
    scale,
    False,
    False,
    None,
    forward_op=_flashinfer_attention_forward_op,
    backward_op=_flashinfer_attention_backward_op,
    _cp_config=_cp_config,
  )
