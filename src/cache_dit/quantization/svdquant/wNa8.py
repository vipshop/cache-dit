"""SVDQ-FP8 (W8A8) quantization: packed runtime module and offline quantizer.

The format mirrors SVDQuant's W4A4 layout but keeps the residual in E4M3 with a single
per-output-channel FP32 scale, so no group scales or packed nibble layouts are involved::

    W * s = proj_up @ (proj_down * s) + residual
    qweight[n,k] = satfinite_e4m3(residual[n,k] / wscales[n])
    wscales[n]   = amax_k |residual[n,:]| / 448
    proj_down    = L2 / s

The forward pass is fully fused: `svdq_quantize_w8a8` produces the per-token E4M3 activation and the
BF16 LoRA-down term in one kernel, and `svdq_gemm_w8a8` adds the E4M3 product and the LoRA-up term
into the same FP32 accumulator. There is no standalone BF16 GEMM and no second pass over the dense
output.
"""

from __future__ import annotations

import functools

import torch
from torch import nn

from ...kernels import svdq_gemm_w4a8
from ...kernels import svdq_gemm_w8a8
from ...kernels import svdq_quantize_w4a8
from ...kernels import svdq_quantize_w8a8
from .lowrank import decompose_lowrank_residual
from .packing import fp_quantize
from .quantizer import _compute_weight_only_smooth_scale
from .quantizer import _normalize_dtype
from .quantizer import compute_local_weight_span
from .quantizer import compute_smooth_scale

FP8_EPS = 1e-12
SVDQ_FP8_RANKS = (0, 32, 64, 128)


def _pad_to(value: int, multiple: int) -> int:
  return (value + multiple - 1) // multiple * multiple


def quantize_residual_fp8_per_row(residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantize a residual weight matrix to E4M3 with one FP32 scale per output channel.

  :param residual: Floating-point residual ``[N,K]`` after the low-rank split.
  :returns: ``(qweight[N,K] e4m3, wscales[N] fp32)`` where ``wscales`` is the dequantization
    multiplier ``amax/448`` clamped away from zero so empty rows stay finite.
  """
  residual = residual.float()
  scale = residual.abs().amax(dim=1, keepdim=True).clamp_min(FP8_EPS) / 448.0
  qweight = (residual / scale).to(torch.float8_e4m3fn)
  return qweight, scale.squeeze(1).contiguous()


class SVDQW8A8Linear(nn.Module):
  """Runtime module for packed SVDQ-FP8 linear layers.

  Buffers are stored padded to the kernel's 128-wide geometry; the original feature sizes are kept
  so `forward` can slice the result back. `proj_down` already contains the inverse smoothing factor,
  which is what allows the fused producer to run the low-rank branch on the raw activation.
  """

  _cache_dit_immutable_state = frozenset({
    "qweight",
    "wscales",
    "smooth_factor",
    "proj_down",
    "proj_up",
  })

  def __init__(
    self,
    in_features: int,
    out_features: int,
    rank: int = 32,
    bias: bool = True,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
  ) -> None:
    """Initialize an empty packed W8A8 module.

    :param in_features: Logical input width of the source linear.
    :param out_features: Logical output width of the source linear.
    :param rank: Low-rank correction rank; one of 0, 32, 64 or 128.
    :param bias: Whether to keep a BF16 bias.
    :param torch_dtype: Dtype of the bias and low-rank factors. Only bfloat16 is implemented.
    :param device: Allocation device; CPU when omitted.
    """
    super().__init__()
    if rank not in SVDQ_FP8_RANKS:
      raise ValueError(f"SVDQ-FP8 supports rank 0/32/64/128, got {rank}.")
    if torch_dtype != torch.bfloat16:
      raise ValueError("SVDQW8A8Linear currently requires torch_dtype=torch.bfloat16.")
    if device is None:
      device = torch.device("cpu")
    self.in_features = in_features
    self.out_features = out_features
    self.rank = rank
    self._identity_smooth = False
    self.quantized_in_features = _pad_to(in_features, 128)
    self.quantized_out_features = _pad_to(out_features, 128)
    kp, np_ = self.quantized_in_features, self.quantized_out_features
    self.register_buffer("qweight", torch.zeros((np_, kp), dtype=torch.float8_e4m3fn,
                                                device=device))
    self.register_buffer("wscales", torch.zeros(np_, dtype=torch.float32, device=device))
    self.register_buffer("smooth_factor", torch.ones(kp, dtype=torch_dtype, device=device))
    self.register_buffer("proj_down", torch.zeros((rank, kp), dtype=torch_dtype, device=device))
    self.register_buffer("proj_up", torch.zeros((np_, rank), dtype=torch_dtype, device=device))
    self.bias = nn.Parameter(torch.zeros(np_, dtype=torch_dtype, device=device),
                             requires_grad=False) if bias else None

  @classmethod
  def from_linear(
    cls,
    linear: nn.Linear,
    *,
    rank: int = 32,
    smooth_factor: torch.Tensor | None = None,
    alpha: float = 0.5,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    calibrate_precision: str = "low",
  ) -> "SVDQW8A8Linear":
    """Quantize a float linear layer into the packed W8A8 format.

    :param linear: Source floating-point linear layer.
    :param rank: Low-rank correction rank.
    :param smooth_factor: Optional calibration-derived per-input-channel smoothing vector. When
      omitted, a weight-only SmoothQuant factor with exponent `alpha` is used (the DQ path).
    :param alpha: SmoothQuant interpolation factor for the weight-only fallback.
    :param torch_dtype: Dtype for the bias and low-rank factors.
    :param device: Device on which to materialize the packed module.
    :param calibrate_precision: Precision policy for the low-rank SVD (`low`/`medium`/`high`).
    :returns: The packed module.
    """
    device = torch.device(device or linear.weight.device)
    module = cls(linear.in_features,
                 linear.out_features,
                 rank=rank,
                 bias=linear.bias is not None,
                 torch_dtype=torch_dtype,
                 device=device)
    weight = linear.weight.detach().to(device=device, dtype=torch.float32)
    n, k = weight.shape
    if smooth_factor is None:
      weight_span = weight.abs().amax(dim=0)
      smooth = _compute_weight_only_smooth_scale(weight_span,
                                                 alpha=alpha,
                                                 math_dtype=torch.float32,
                                                 output_dtype=torch.float32)
    else:
      smooth = smooth_factor.to(device=device, dtype=torch.float32)
    if smooth.numel() != k:
      raise ValueError(f"smooth_factor must have {k} entries, got {smooth.numel()}.")
    smoothed = weight * smooth.unsqueeze(0)
    down, up, residual = decompose_lowrank_residual(smoothed,
                                                    rank,
                                                    output_dtype=torch.float32,
                                                    svd_precision=calibrate_precision)
    qweight, wscales = quantize_residual_fp8_per_row(residual)
    # The inverse smoothing is folded in float64 exactly like the W4A4 exporter: dropping this
    # division would leave the whole low-rank branch off by one factor of s.
    proj_down = (down.to(torch.float64) / smooth.to(torch.float64).unsqueeze(0)).to(torch_dtype)

    module.qweight.zero_()
    module.wscales.zero_()
    module.proj_up.zero_()
    module.proj_down.zero_()
    module.smooth_factor.fill_(1.0)
    module.qweight[:n, :k] = qweight
    module.wscales[:n] = wscales
    module.smooth_factor[:k] = smooth.to(torch_dtype)
    if rank:
      module.proj_down[:, :k] = proj_down
      module.proj_up[:n, :] = up.to(torch_dtype)
    if module.bias is not None:
      module.bias.zero_()
      module.bias[:n] = linear.bias.detach().to(device=device, dtype=torch_dtype)
    return module

  def dequantize_weight(self) -> torch.Tensor:
    """Return the effective full-precision weight, sliced back to the logical shape.

    :returns: Diagnostic reconstruction ``[out_features, in_features]``; not used by `forward`.
    """
    n, k = self.out_features, self.in_features
    residual = self.qweight[:n, :k].float() * self.wscales[:n, None]
    smooth = self.smooth_factor[:k].float()
    weight = residual / smooth.unsqueeze(0)
    if self.rank:
      weight = weight + self.proj_up[:n].float() @ self.proj_down[:, :k].float()
    return weight

  def _quantize_input(
    self,
    x: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    flat = x.reshape(-1, x.shape[-1])
    if flat.shape[1] != self.quantized_in_features:
      flat = torch.nn.functional.pad(flat, (0, self.quantized_in_features - flat.shape[1]))
    return svdq_quantize_w8a8(flat.contiguous(),
                              self.smooth_factor,
                              self.proj_down if self.rank else None,
                              pad_rows=True,
                              identity_smooth=self._identity_smooth)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Run the fused producer + GEMM chain.

    :param x: Activation whose last dimension equals `in_features`.
    :returns: BF16 output with `out_features` channels and the same leading dimensions as `x`.
    """
    shape = x.shape
    rows = x.numel() // shape[-1]
    if rows == 0:
      return x.new_empty((*shape[:-1], self.out_features))
    qact, ascales, lora_act = self._quantize_input(x)
    out = svdq_gemm_w8a8(qact,
                         self.qweight,
                         ascales,
                         self.wscales,
                         lora_act_in=lora_act if self.rank else None,
                         lora_up=self.proj_up if self.rank else None,
                         bias=self.bias)
    return out[:rows, :self.out_features].reshape(*shape[:-1], self.out_features)

  def forward_quant(self,
                    qact: torch.Tensor,
                    ascales: torch.Tensor,
                    lora_act: torch.Tensor | None,
                    rows: int | None = None) -> torch.Tensor:
    """Run only the fused GEMM from already-produced activation codes and LoRA-down term.

    :param qact: E4M3 activation codes ``[M_pad,K]``.
    :param ascales: FP32 per-token scales ``[M_pad]``.
    :param lora_act: Optional BF16 LoRA-down output ``[M_pad,R]``.
    :param rows: Logical row count to slice back; defaults to all padded rows.
    :returns: BF16 output ``[rows, out_features]``.
    """
    if type(self) is not SVDQW8A8Linear:
      raise TypeError("forward_quant is only supported on SVDQW8A8Linear instances.")
    out = svdq_gemm_w8a8(qact,
                         self.qweight,
                         ascales,
                         self.wscales,
                         lora_act_in=lora_act if self.rank else None,
                         lora_up=self.proj_up if self.rank else None,
                         bias=self.bias)
    if rows is None:
      rows = qact.shape[0]
    return out[:rows, :self.out_features]

  def tp_overlap_spec(self, collective: str) -> TpOverlapLayerSpec | None:
    """Return the SM120 overlap spec for ``collective`` from geometry and mode alone."""

    from ...distributed.tensor_parallel.layers import TpOverlapLayerSpec

    return TpOverlapLayerSpec(
      n_pad=self.quantized_out_features,
      k_pad=self.quantized_in_features,
      mode="svdq_w8a8",
      collective=collective,
    )

  def forward_overlap_colwise(
    self,
    x_local: torch.Tensor,
    plan: int,
    global_m: int,
    batch_size: int,
  ) -> torch.Tensor:
    """Evaluate colwise SVDQ W8A8 AllGather + fused quantize/GEMM overlap with local bias."""

    from ...kernels import gc_tp as gc_tp_ops

    flat = x_local.reshape(-1, x_local.shape[-1])
    if flat.shape[1] != self.quantized_in_features:
      flat = torch.nn.functional.pad(flat, (0, self.quantized_in_features - flat.shape[1]))
    lora_down = self.proj_down if self.rank else None
    lora_up = self.proj_up if self.rank else None
    padded = gc_tp_ops.gc_tp_svdq_w8a8_allgather_gemm(
      flat.contiguous(),
      self.qweight,
      self.wscales,
      self.smooth_factor,
      lora_down,
      lora_up,
      self.bias,
      plan,
      global_m,
      batch_size,
    )
    return padded[:, :self.out_features].reshape(batch_size, global_m, self.out_features)

  def forward_overlap_rowwise(
    self,
    local_x: torch.Tensor,
    plan: int,
    *,
    geom: object = None,
  ) -> torch.Tensor:
    """Evaluate rowwise SVDQ W8A8 GEMM + AllReduce/ReduceScatter overlap."""

    from ...kernels import gc_tp as gc_tp_ops

    lora_up = self.proj_up if self.rank else None
    if geom is not None:
      m0 = (geom.global_seq_len + 1) // 2
      peer_offset = m0 if geom.tp_rank == 0 else 0
      peer_len = geom.global_seq_len - geom.local_seq_len
      qact_local, ascales_local, lora_local = self._quantize_input(
        local_x.narrow(1, geom.local_offset, geom.local_seq_len))
      qact_peer, ascales_peer, lora_peer = self._quantize_input(
        local_x.narrow(1, peer_offset, peer_len))
      out = gc_tp_ops.gc_tp_svdq_w8a8_gemm_reducescatter(
        qact_local,
        ascales_local,
        lora_local,
        qact_peer,
        ascales_peer,
        lora_peer,
        self.qweight,
        self.wscales,
        lora_up,
        plan,
        geom.global_seq_len,
        geom.batch_size,
        geom.local_seq_len,
      )
      return out[:, :self.out_features].reshape(geom.batch_size, geom.local_seq_len,
                                                self.out_features)

    rows = local_x.numel() // local_x.shape[-1]
    if rows == 0:
      return local_x.new_empty((*local_x.shape[:-1], self.out_features))
    qact, ascales, lora_act = self._quantize_input(local_x)
    out = gc_tp_ops.gc_tp_svdq_w8a8_gemm_allreduce(qact, self.qweight, ascales, self.wscales,
                                                   lora_act, lora_up, plan, rows)
    return out[:rows, :self.out_features].reshape(*local_x.shape[:-1], self.out_features)


def _quantize_svdq_w8a8(
  linear: nn.Linear,
  representative_activations=None,
  *,
  rank: int = 32,
  alpha: float = 0.5,
  smooth_strategy: str = "identity",
  torch_dtype: torch.dtype | None = None,
  device: str | torch.device | None = None,
  calibrate_precision: str = "low",
  linear_cls: type[SVDQW8A8Linear] = SVDQW8A8Linear,
  colwise_tp_group=None,
  precomputed_weight_span: torch.Tensor | None = None,
) -> SVDQW8A8Linear:
  """Quantize a linear layer into SVDQ-FP8, with or without calibration data.

  :param linear: Source floating-point linear layer.
  :param representative_activations: Optional tensor or iterable of tensors used to derive the
    SmoothQuant factor when `smooth_strategy` is `activation`.
  :param rank: Low-rank correction rank (0, 32, 64 or 128).
  :param alpha: SmoothQuant interpolation factor.
  :param smooth_strategy: `activation`, `identity`, `weight` or `weight_inv`; `identity` disables
    smoothing, the two weight strategies derive it from the weight alone (DQ).
  :param torch_dtype: Dtype for the packed module's floating-point tensors.
  :param device: Target device for the packed module.
  :param calibrate_precision: Precision policy for the low-rank SVD.
  :param linear_cls: Target runtime module class (defaults to ``SVDQW8A8Linear``).
  :param colwise_tp_group: Optional colwise TP process group used to MAX-reduce the weight span
    so every rank derives the same smooth factor; row-wise and non-TP layers pass ``None``.
  :param precomputed_weight_span: Optional already-reduced weight span that replaces the local
    span computation and its collective.
  :returns: The packed `SVDQW8A8Linear`.
  """
  if not isinstance(linear, nn.Linear):
    raise TypeError(f"Expected nn.Linear, got {type(linear)}.")
  if type(linear.weight).__name__ == "DTensor":
    raise NotImplementedError("SVDQ-FP8 quantization does not support DTensor/TP weights.")
  if linear.weight.dtype == torch.int8:
    raise ValueError(
      "SVDQ-W8A8 does not support INT8; provide BF16 source weights for FP8 quantization.")
  if linear.weight.dtype != torch.bfloat16:
    raise ValueError(f"SVDQ-FP8 requires BF16 source weights, got {linear.weight.dtype}.")
  device = torch.device(device or linear.weight.device)
  torch_dtype = _normalize_dtype(torch_dtype, device)
  k = linear.in_features

  def resolve_weight_span() -> torch.Tensor:
    if precomputed_weight_span is not None:
      return precomputed_weight_span.to(device=device, dtype=torch.float32)
    return compute_local_weight_span(linear.weight,
                                     precision="fp8",
                                     math_dtype=torch.float32,
                                     colwise_tp_group=colwise_tp_group,
                                     device=device)

  smooth = None
  if smooth_strategy == "activation":
    if representative_activations is None:
      raise ValueError("smooth_strategy='activation' requires representative activations.")
    acts = representative_activations
    if isinstance(acts, torch.Tensor):
      acts = [acts]
    span = None
    for tensor in acts:
      flat = tensor.detach().reshape(-1, tensor.shape[-1]).to(device=device, dtype=torch.float32)
      current = flat.abs().amax(dim=0)
      span = current if span is None else torch.maximum(span, current)
    weight_span = resolve_weight_span()
    smooth = compute_smooth_scale(span,
                                  weight_span,
                                  alpha=alpha,
                                  math_dtype=torch.float32,
                                  output_dtype=torch.float32)
  elif smooth_strategy == "identity":
    smooth = torch.ones(k, dtype=torch.float32, device=device)
  elif smooth_strategy in ("weight", "weight_inv"):
    weight_span = resolve_weight_span()
    smooth = _compute_weight_only_smooth_scale(weight_span,
                                               alpha=alpha,
                                               inverse=smooth_strategy == "weight_inv",
                                               math_dtype=torch.float32,
                                               output_dtype=torch.float32)
  else:
    raise ValueError(f"Unsupported SVDQ-FP8 smooth strategy: {smooth_strategy!r}.")
  module = linear_cls.from_linear(linear,
                                  rank=rank,
                                  smooth_factor=smooth,
                                  alpha=alpha,
                                  torch_dtype=torch_dtype,
                                  device=device,
                                  calibrate_precision=calibrate_precision)
  module._identity_smooth = smooth_strategy == "identity"
  return module


FP4_EPS = 1e-12
SVDQ_W4A8_RANKS = (0, 32, 64, 128)
E2M1_CODEBOOK = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
                 -6.0)


def pack_e2m1(codes: torch.Tensor) -> torch.Tensor:
  """Pack E2M1 code indices, with even-k in the low and odd-k in the high nibble."""
  if codes.shape[-1] % 2:
    raise ValueError("E2M1 packing requires an even K extent.")
  return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8).contiguous()


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
  """Unpack uint8 nibbles into one E2M1 code index per logical element."""
  return torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).contiguous()


def dequantize_e2m1(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
  """Expand packed E2M1 codes to FP32 and apply the per-row dequantization scale."""
  codebook = torch.tensor(E2M1_CODEBOOK, dtype=torch.float32, device=packed.device)
  codes = unpack_e2m1(packed).long()
  return codebook[codes] * scale.float()[:, None]


def quantize_residual_fp4_per_row(residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantize and nibble-pack a residual using one FP32 scale per output channel."""
  residual = residual.float()
  rows, channels = residual.shape
  if channels % 2:
    raise ValueError("E2M1 residual quantization requires an even K extent.")
  qweight = torch.empty((rows, channels // 2), dtype=torch.uint8, device=residual.device)
  wscales = torch.empty(rows, dtype=torch.float32, device=residual.device)
  # Cap the [rows,K,16] LUT temporary instead of allocating several GiB for a large projection.
  for begin in range(0, rows, 1024):
    chunk = residual[begin:begin + 1024]
    scale = chunk.abs().amax(dim=1, keepdim=True).clamp_min(FP4_EPS) / 6.0
    qweight[begin:begin + 1024] = pack_e2m1(fp_quantize(chunk / scale))
    wscales[begin:begin + 1024] = scale.squeeze(1)
  return qweight, wscales


class SVDQW4A8Linear(nn.Module):
  """Runtime module for SVDQ-W4A8 with packed E2M1 residual weights."""

  _cache_dit_immutable_state = frozenset({
    "qweight",
    "wscales",
    "smooth_factor",
    "proj_down",
    "proj_up",
  })

  def __init__(
    self,
    in_features: int,
    out_features: int,
    rank: int = 32,
    bias: bool = True,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
  ) -> None:
    """Initialize an empty packed W4A8 module."""
    super().__init__()
    if rank not in SVDQ_W4A8_RANKS:
      raise ValueError(f"SVDQ-W4A8 supports rank 0/32/64/128, got {rank}.")
    if torch_dtype != torch.bfloat16:
      raise ValueError("SVDQW4A8Linear currently requires torch_dtype=torch.bfloat16.")
    if device is None:
      device = torch.device("cpu")
    self.in_features = in_features
    self.out_features = out_features
    self.rank = rank
    self.quantized_in_features = _pad_to(in_features, 128)
    self.quantized_out_features = _pad_to(out_features, 128)
    kp, np_ = self.quantized_in_features, self.quantized_out_features
    self.register_buffer("qweight", torch.zeros((np_, kp // 2), dtype=torch.uint8, device=device))
    self.register_buffer("wscales", torch.zeros(np_, dtype=torch.float32, device=device))
    self.register_buffer("smooth_factor", torch.ones(kp, dtype=torch_dtype, device=device))
    self.register_buffer("proj_down", torch.zeros((rank, kp), dtype=torch_dtype, device=device))
    self.register_buffer("proj_up", torch.zeros((np_, rank), dtype=torch_dtype, device=device))
    self.bias = nn.Parameter(torch.zeros(np_, dtype=torch_dtype, device=device),
                             requires_grad=False) if bias else None

  @classmethod
  def from_linear(
    cls,
    linear: nn.Linear,
    *,
    rank: int = 32,
    smooth_factor: torch.Tensor | None = None,
    alpha: float = 0.5,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    calibrate_precision: str = "low",
  ) -> "SVDQW4A8Linear":
    """Quantize a float linear layer into the packed W4A8 format."""
    device = torch.device(device or linear.weight.device)
    module = cls(linear.in_features,
                 linear.out_features,
                 rank=rank,
                 bias=linear.bias is not None,
                 torch_dtype=torch_dtype,
                 device=device)
    weight = linear.weight.detach().to(device=device, dtype=torch.float32)
    n, k = weight.shape
    if smooth_factor is None:
      weight_span = weight.abs().amax(dim=0)
      smooth = _compute_weight_only_smooth_scale(weight_span,
                                                 alpha=alpha,
                                                 math_dtype=torch.float32,
                                                 output_dtype=torch.float32)
    else:
      smooth = smooth_factor.to(device=device, dtype=torch.float32)
    if smooth.numel() != k:
      raise ValueError(f"smooth_factor must have {k} entries, got {smooth.numel()}.")
    smoothed = weight * smooth.unsqueeze(0)
    down, up, residual = decompose_lowrank_residual(smoothed,
                                                    rank,
                                                    output_dtype=torch.float32,
                                                    svd_precision=calibrate_precision)
    qweight, wscales = quantize_residual_fp4_per_row(residual)
    proj_down = (down.to(torch.float64) / smooth.to(torch.float64).unsqueeze(0)).to(torch_dtype)
    module.qweight.zero_()
    module.wscales.zero_()
    module.proj_up.zero_()
    module.proj_down.zero_()
    module.smooth_factor.fill_(1.0)
    module.qweight[:n, :k // 2] = qweight
    module.wscales[:n] = wscales
    module.smooth_factor[:k] = smooth.to(torch_dtype)
    if rank:
      module.proj_down[:, :k] = proj_down
      module.proj_up[:n, :] = up.to(torch_dtype)
    if module.bias is not None:
      module.bias.zero_()
      module.bias[:n] = linear.bias.detach().to(device=device, dtype=torch_dtype)
    return module

  def dequantize_weight(self) -> torch.Tensor:
    """Return the effective FP32 weight sliced to the logical shape, for diagnostics only."""
    n, k = self.out_features, self.in_features
    residual = dequantize_e2m1(self.qweight[:n, :(k + 1) // 2], self.wscales[:n])[:, :k]
    smooth = self.smooth_factor[:k].float()
    weight = residual / smooth.unsqueeze(0)
    if self.rank:
      weight = weight + self.proj_up[:n].float() @ self.proj_down[:, :k].float()
    return weight

  def forward(self, x: torch.Tensor, *, include_bias: bool = True) -> torch.Tensor:
    """Run the shared FP8 producer followed by the packed-W4A8 fused GEMM.

    :param x: Activation whose last dimension equals `in_features`.
    :param include_bias: Whether to fold `self.bias` into the GEMM epilogue; tensor-parallel
      rowwise shards disable it and add the replicated bias once after reduction.
    """
    shape = x.shape
    rows = x.numel() // shape[-1]
    if rows == 0:
      return x.new_empty((*shape[:-1], self.out_features))
    flat = x.reshape(rows, shape[-1])
    if flat.shape[1] != self.quantized_in_features:
      flat = torch.nn.functional.pad(flat, (0, self.quantized_in_features - flat.shape[1]))
    flat = flat.contiguous()
    qact, ascales, lora_act = svdq_quantize_w4a8(flat,
                                                 self.smooth_factor,
                                                 self.proj_down if self.rank else None,
                                                 pad_rows=True)
    out = svdq_gemm_w4a8(qact,
                         self.qweight,
                         ascales,
                         self.wscales,
                         lora_act_in=lora_act if self.rank else None,
                         lora_up=self.proj_up if self.rank else None,
                         bias=self.bias if include_bias else None)
    return out[:rows, :self.out_features].reshape(*shape[:-1], self.out_features)


def _quantize_svdq_w4a8(
  linear: nn.Linear,
  representative_activations=None,
  *,
  rank: int = 32,
  alpha: float = 0.5,
  smooth_strategy: str = "identity",
  torch_dtype: torch.dtype | None = None,
  device: str | torch.device | None = None,
  calibrate_precision: str = "low",
  linear_cls: type[SVDQW4A8Linear] | None = None,
  colwise_tp_group=None,
  precomputed_weight_span: torch.Tensor | None = None,
) -> SVDQW4A8Linear:
  """Quantize one BF16 linear into W4A8 using DQ or activation-calibrated PTQ.

  :param linear: Source floating-point linear layer.
  :param representative_activations: Optional calibration tensor(s) for `smooth_strategy`
    `"activation"`.
  :param rank: Low-rank correction rank (0, 32, 64 or 128).
  :param alpha: SmoothQuant interpolation factor.
  :param smooth_strategy: `"activation"`, `"identity"`, `"weight"` or `"weight_inv"`.
  :param torch_dtype: Dtype for the packed module's floating-point tensors.
  :param device: Target device for the packed module.
  :param calibrate_precision: Precision policy for the low-rank SVD.
  :param linear_cls: Target runtime module class; defaults to ``SVDQW4A8Linear``.
  :param colwise_tp_group: Optional colwise TP process group used to MAX-reduce the weight span
    so every rank derives the same smooth factor.
  :param precomputed_weight_span: Optional already-reduced weight span that replaces the local
    span computation and its collective.
  :returns: The packed `SVDQW4A8Linear`.
  """
  if not isinstance(linear, nn.Linear):
    raise TypeError(f"Expected nn.Linear, got {type(linear)}.")
  if type(linear.weight).__name__ == "DTensor":
    raise NotImplementedError("SVDQ-W4A8 quantization does not support DTensor/TP weights.")
  if linear.weight.dtype != torch.bfloat16:
    raise ValueError(f"SVDQ-W4A8 requires BF16 source weights, got {linear.weight.dtype}.")
  if linear.in_features % 2:
    raise ValueError("SVDQ-W4A8 requires an even in_features extent for E2M1 packing.")
  device = torch.device(device or linear.weight.device)
  torch_dtype = _normalize_dtype(torch_dtype, device)
  module_cls = SVDQW4A8Linear if linear_cls is None else linear_cls
  k = linear.in_features

  def resolve_weight_span() -> torch.Tensor:
    if precomputed_weight_span is not None:
      return precomputed_weight_span.to(device=device, dtype=torch.float32)
    return compute_local_weight_span(linear.weight,
                                     precision="w4a8",
                                     math_dtype=torch.float32,
                                     colwise_tp_group=colwise_tp_group,
                                     device=device)

  if smooth_strategy == "activation":
    if representative_activations is None:
      raise ValueError("smooth_strategy='activation' requires representative activations.")
    acts = representative_activations
    if isinstance(acts, torch.Tensor):
      acts = [acts]
    span = None
    for tensor in acts:
      flat = tensor.detach().reshape(-1, tensor.shape[-1]).to(device=device, dtype=torch.float32)
      current = flat.abs().amax(dim=0)
      span = current if span is None else torch.maximum(span, current)
    weight_span = resolve_weight_span()
    smooth = compute_smooth_scale(span,
                                  weight_span,
                                  alpha=alpha,
                                  math_dtype=torch.float32,
                                  output_dtype=torch.float32)
  elif smooth_strategy == "identity":
    smooth = torch.ones(k, dtype=torch.float32, device=device)
  elif smooth_strategy in ("weight", "weight_inv"):
    weight_span = resolve_weight_span()
    smooth = _compute_weight_only_smooth_scale(weight_span,
                                               alpha=alpha,
                                               inverse=smooth_strategy == "weight_inv",
                                               math_dtype=torch.float32,
                                               output_dtype=torch.float32)
  else:
    raise ValueError(f"Unsupported SVDQ-W4A8 smooth strategy: {smooth_strategy!r}.")
  return module_cls.from_linear(linear,
                                rank=rank,
                                smooth_factor=smooth,
                                alpha=alpha,
                                torch_dtype=torch_dtype,
                                device=device,
                                calibrate_precision=calibrate_precision)


def _get_svdq_wNa8_quantizer(precision: str):
  """Return the module-level quantizer for an A8 manifest precision or alias."""
  from .dtensor import quantize_svdq_w4a8_module
  from .dtensor import quantize_svdq_w8a8_module

  quantizers = {
    # FP8 is the encoding alias; W8A8 is the weight/activation semantic name. Both spellings
    # resolve to the canonical FP8 runtime precision.
    "fp8": functools.partial(quantize_svdq_w8a8_module, precision="fp8"),
    "w8a8": functools.partial(quantize_svdq_w8a8_module, precision="fp8"),
    "w4a8": functools.partial(quantize_svdq_w4a8_module, precision="w4a8"),
  }
  try:
    return quantizers[precision]
  except KeyError as exc:
    raise ValueError(f"Unsupported SVDQ A8 precision: {precision!r}.") from exc
