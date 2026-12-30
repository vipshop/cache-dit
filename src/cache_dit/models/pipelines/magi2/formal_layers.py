"""Formal MAGI-2 runtime layers: GQA attention, mHC, MoE and fp32 adapters.

Arithmetic and parameter naming follow ``vllm-omni/vllm_omni/diffusion/models/magi2/modeling.py``
(Apache-2.0, Copyright (c) 2026 SandAI). This is the released 482B formal network, not the
Preview network: direct gamma RMSNorm, halves SwiGLU7, 64Q/8KV grouped-query attention with a
full 1-D FP32 sink vector, formal mHC (one FP32 grouped projection plus bias per branch),
``W_gate_up`` / ``W_down`` multi-head MoE with local ``(head, expert)`` rows, and 10-axis Fourier
RoPE. No CUDA/MUSA/NPU fused kernels and no vLLM ``Attention`` layer: one portable PyTorch path
(plus the optional FlashInfer packed expert mode owned by :mod:`...quantization.magi2_packed`).
"""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .common_layers import Magi2GroupedLinear
from .parallel import Magi2ParallelGroup, get_magi2_tp_group

__all__ = [
  "AUDIO",
  "NUM_MODALITY",
  "TEXT",
  "VIDEO",
  "Magi2FormalAttention",
  "Magi2FormalFourierRope",
  "Magi2FormalGroupedLinear",
  "Magi2FormalHyperConnection",
  "Magi2FormalMLP",
  "Magi2FormalMoELayer",
  "Magi2FormalMultiHeadMoE",
  "Magi2FormalPostAdapter",
  "Magi2FormalPreAdapter",
  "Magi2FormalRMSNorm",
  "apply_formal_rope",
  "attention_with_sinks",
  "assert_formal_fp32_whitelist",
  "rms_norm",
  "swiglu7",
  "swiglu7_cast",
  "swiglu7_pair",
]

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3

# Rows per FP32 RMSNorm tile in the post adapter so the full residual width never materializes as
# one FP32 tensor on a low-headroom device (matches the formal reference).
_POST_ADAPTER_ROW_CHUNK = 16384

# Packed FlashInfer geometry constants of the released formal MoE bank.
_PACKED_D_HEAD = 512
_PACKED_D_EXPERT = 2048
_PACKED_NUM_HEADS = 16
_PACKED_NUM_EXPERTS = 256
_PACKED_TOP_K = 8
_PACKED_ROUTE_SCALE = 5.16
_PACKED_NORM_EPS = 1e-12
_PACKED_SWIGLU_ALPHA = 1.702
_PACKED_SWIGLU_LIMIT = 7.0


def rms_norm(x: torch.Tensor,
             weight: torch.Tensor = None,
             sizes=None,
             eps: float = 1e-6,
             out_dtype: torch.dtype = None) -> torch.Tensor:
  """RMSNorm over the last dimension in fp32, applying gamma directly.

  A multi-modality weight ``[E * dim]`` applies to the modality-sorted rows of ``x`` by ``sizes``.

  :param x: Input tensor whose last dimension is normalized.
  :param weight: Optional gamma vector (or per-modality stack); ``None`` disables scaling.
  :param sizes: Per-modality row counts when ``weight`` carries several modalities.
  :param eps: Numerical epsilon.
  :param out_dtype: Output dtype; ``None`` keeps the input dtype.
  :returns: The normalized tensor.
  """

  t = x.float()
  t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
  if weight is None:
    return t.to(out_dtype or x.dtype)
  w = weight.float().view(-1, x.shape[-1])
  if w.shape[0] > 1:
    if sizes is None:
      raise ValueError("per-modality RMSNorm needs the modality slice sizes")
    w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0, output_size=x.shape[0])
    w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
  return (t * w).to(out_dtype or x.dtype)


class _FormalFP32GuardMixin:
  """Reject formal FP32 casts before any child tensor is mutated."""

  def _apply(self, fn, recurse: bool = True):
    return _apply_formal_with_fp32_guard(self, fn, recurse, super()._apply)


class Magi2FormalRMSNorm(_FormalFP32GuardMixin, nn.Module):
  """Direct-gamma modality RMSNorm of the formal MAGI-2 network.

  Unlike Preview, the released formal checkpoint stores the multiplier itself (initialized to
  ones), not a ``+1`` offset.

  :param dim: Normalized feature width.
  :param num_modality: Number of per-modality weight groups.
  :param out_dtype: Forced output dtype; ``None`` keeps the input dtype.
  :param eps: Numerical epsilon.
  :param device: Parameter device.
  """

  def __init__(self,
               dim: int,
               num_modality: int = 1,
               out_dtype=None,
               eps: float = 1e-6,
               device=None) -> None:
    super().__init__()
    self.dim = dim
    self.num_modality = num_modality
    self.out_dtype = out_dtype
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32, device=device))

  def forward(self, x: torch.Tensor, sizes=None) -> torch.Tensor:
    """Normalize ``x`` over its trailing feature axis.

    :param x: ``[tokens, dim]`` or ``[tokens, heads, dim]`` tensor in modality order.
    :param sizes: Per-modality row counts when ``num_modality > 1``.
    :returns: The normalized tensor.
    """

    return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class Magi2FormalGroupedLinear(_FormalFP32GuardMixin, Magi2GroupedLinear):
  """Modality-grouped linear built on the Preview sharding geometry.

  Reuses :class:`~.common_layers.Magi2GroupedLinear` for ``_column_slices`` / ``shard_for_tp`` /
  ``shard_checkpoint_weight`` while reproducing the formal reference forward: per-modality
  ``torch.mm`` on the modality-sorted rows and an FP32 row-parallel reduction before the cast back
  to the input dtype.

  :param in_features: Input width.
  :param out_features: Output width of one modality group.
  :param num_modality: Number of modality groups.
  :param dtype: Parameter dtype.
  :param device: Parameter device.
  :param parallel_mode: ``column``, ``row``, or ``None`` for a replicated projection.
  :param splits: Output segment sizes when one projection packs several blocks (for example QKV or
    gate/up).
  :param tp_group: Parameter-parallel group; defaults to the installed group.
  """

  def __init__(self,
               in_features: int,
               out_features: int,
               *,
               num_modality: int = 1,
               dtype=None,
               device=None,
               parallel_mode=None,
               splits=None,
               tp_group: Magi2ParallelGroup = None) -> None:
    super().__init__(
      in_features,
      out_features,
      num_experts=num_modality,
      bias=False,
      dtype=dtype,
      device=device,
      parallel_mode=parallel_mode,
      qkv_splits=splits,
      tp_group=tp_group,
    )
    self.num_modality = num_modality
    # Remember construction-time precision so later direct tampering cannot remove the guard.
    self._formal_fp32_weight = self.weight.dtype == torch.float32

  def shard_checkpoint_weight(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
    """Convert the released grouped weight into this rank's shard.

    :param checkpoint_tensor: Full ``[num_modality * out_features, in_features]`` checkpoint weight.
    :returns: The local shard matching this module's sharding geometry.
    """

    expected = (self.num_experts * self.out_features, self.in_features)
    if tuple(checkpoint_tensor.shape) != expected:
      raise ValueError(f"grouped linear checkpoint has shape {tuple(checkpoint_tensor.shape)}, "
                       f"expected {expected}")
    return super().shard_checkpoint_weight(checkpoint_tensor)

  def forward(self, tensor: torch.Tensor, modality_dispatcher=None) -> torch.Tensor:
    """Apply the (optionally grouped and sharded) projection.

    :param tensor: ``[tokens, local_in_features]`` input in modality-sorted order.
    :param modality_dispatcher: Per-modality row counts (list/tuple) or an object exposing
      ``group_size_cpu``; required when ``num_modality > 1``.
    :returns: ``[tokens, local_out_features]`` output in modality-sorted order.
    """

    reduce = self.parallel_mode == "row" and self.tp_group.world_size > 1
    if self.num_experts == 1 and not reduce:
      return F.linear(tensor, self.weight)
    if self.num_experts == 1:
      sizes = [tensor.shape[0]]
    elif modality_dispatcher is None:
      raise ValueError("a per-modality linear needs the modality slice sizes")
    elif isinstance(modality_dispatcher, (list, tuple)):
      sizes = list(modality_dispatcher)
    else:
      sizes = modality_dispatcher.group_size_cpu
    weight = self.weight.view(self.num_experts, self.local_out_features, self.local_in_features)
    out = tensor.new_empty(
      (tensor.shape[0], self.local_out_features),
      dtype=torch.float32 if reduce else tensor.dtype,
    )
    for index, (rows, out_rows) in enumerate(zip(tensor.split(sizes), out.split(sizes))):
      if not rows.shape[0]:
        continue
      w = weight[index].t()
      if reduce and rows.dtype != out.dtype:
        if rows.is_cuda:
          torch.mm(rows, w, out_dtype=torch.float32, out=out_rows)
        else:
          torch.mm(rows.float(), w.float(), out=out_rows)
      else:
        torch.mm(rows, w, out=out_rows)
    if reduce:
      dist.all_reduce(out, group=self.tp_group.group)
    return out.to(tensor.dtype)


def swiglu7_pair(gate: torch.Tensor,
                 linear: torch.Tensor,
                 alpha: float = 1.702,
                 limit: float = 7.0) -> torch.Tensor:
  """Clamped SwiGLU7 from separately projected gate/linear halves, in fp32.

  :param gate: Gate projection output.
  :param linear: Linear (up) projection output.
  :param alpha: Sigmoid slope of the released activation.
  :param limit: Gate upper clamp and linear two-sided clamp.
  :returns: The activated fp32 tensor.
  """

  gate = gate.float().clamp(max=limit)
  linear = linear.float().clamp(min=-limit, max=limit)
  return gate * torch.sigmoid(alpha * gate) * (linear + 1.0)


def swiglu7(x: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
  """Clamped SwiGLU7 over ``[gate_half | linear_half]`` packed columns.

  The released formal checkpoint stores the gate columns **before** the linear columns
  (``chunk(2, dim=-1)``), unlike the Preview network which interleaves them.

  :param x: Tensor whose last dimension concatenates gate then linear channels.
  :param alpha: Sigmoid slope of the released activation.
  :param limit: Gate upper clamp and linear two-sided clamp.
  :returns: The activated fp32 tensor with half the last dimension.
  """

  return swiglu7_pair(*x.chunk(2, dim=-1), alpha=alpha, limit=limit)


def swiglu7_cast(x: torch.Tensor) -> torch.Tensor:
  """Apply :func:`swiglu7` and round the result back to ``x``'s dtype.

  :param x: Packed gate/linear projection output.
  :returns: The activated tensor in ``x.dtype``.
  """

  return swiglu7(x).to(x.dtype)


def apply_formal_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
  """Rotate the first ``rope.shape[-1]`` features of ``x`` by each row's ``[sin | cos]``.

  :param x: ``[tokens, heads, head_dim]`` query or key tensor.
  :param rope: ``[tokens, R]`` FP32 rotary table holding ``sin`` then ``cos`` halves.
  :returns: The rotated tensor in bfloat16 (reference attention boundary).
  """

  width = rope.shape[-1]
  if width % 2:
    raise ValueError(f"RoPE width {width} must be even")
  half = width // 2
  if width > x.shape[-1]:
    raise ValueError(f"RoPE width {width} exceeds head dim {x.shape[-1]}")
  sin, cos = rope.float()[:, None].tensor_split(2, -1)
  x1, x2, rest = x[..., :half], x[..., half:width], x[..., width:]
  return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


def _freq_bands(num_bands: int) -> torch.Tensor:
  """RoPE frequencies, always computed as explicit CPU FP32 truth.

  The reference builds bands on the host because accelerator ``pow`` rounds a few of them one ULP
  differently. Keeping the tensor on CPU (never ``get_default_device()``) also makes construction
  under ``torch.device("meta")`` shells deterministic.

  :param num_bands: Number of bands per axis.
  :returns: ``[num_bands]`` FP32 frequencies on CPU.
  """

  if num_bands <= 0:
    raise ValueError("num_bands must be positive")
  exponent = torch.arange(0, num_bands, dtype=torch.int64, device="cpu").to(torch.float32)
  exponent = exponent / num_bands
  return (1.0 / (10000.0 ** exponent)).to(dtype=torch.float32, device="cpu")


class Magi2FormalFourierRope(_FormalFP32GuardMixin, nn.Module):
  """``[sin | cos]`` RoPE features of every row's 10-axis (or 9-axis) coordinates.

  ``multimodal=True`` coords are ``[tokens, 10]``: ``(text_order, t, h, w, T, H, W, ref_T,
  ref_H, ref_W)``; ``multimodal=False`` coords are ``[tokens, 9]`` without the text-order axis.
  ``h`` and ``w`` are centred on the grid and every axis is rescaled from the grid size to the
  reference size; the text position is used raw.

  :param rope_dim: Rotary width (``config.rope_dim``); ``rope_dim // 8`` bands per axis.
  :param multimodal: Add the fourth (text-order) axis.
  """

  def __init__(self, rope_dim: int, multimodal: bool) -> None:
    super().__init__()
    self.rope_dim = rope_dim
    self.multimodal = multimodal
    # Plain CPU attribute: derived truth, excluded from state_dict and moved in forward.
    self.bands = _freq_bands(rope_dim // 8)

  def forward(self, coords: torch.Tensor) -> torch.Tensor:
    """Project coordinates into the rotary table.

    :param coords: ``[tokens, 10]`` or ``[tokens, 9]`` coordinate rows.
    :returns: ``[tokens, 2 * axes * bands]`` FP32 table holding ``sin`` then ``cos``.
    """

    first = 1 if self.multimodal else 0
    if coords.ndim != 2 or coords.shape[-1] != first + 9:
      raise ValueError(f"MAGI-2 coordinates must have shape [tokens, {first + 9}]")
    thw = coords[:, first:first + 3]
    sizes = coords[:, first + 3:first + 6]
    refs = coords[:, first + 6:first + 9]
    scales = (refs - 1) / (sizes - 1)
    scales = torch.where((refs == 1) & (sizes == 1), torch.ones_like(scales), scales)
    centers = (sizes - 1) / 2
    centers = centers.clone()
    centers[:, 0] = 0
    pos = (thw - centers) * scales
    if self.multimodal:
      pos = torch.cat([coords[:, :1], pos], dim=-1)
    bands = self.bands.to(device=coords.device)
    proj = pos.unsqueeze(-1) * bands
    return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class Magi2FormalHyperConnection(_FormalFP32GuardMixin, nn.Module):
  """Formal mHC around one branch (one FP32 grouped projection plus bias per layer).

  The ``n`` residual streams are mixed into the branch input (pre), and the branch output is
  spread back over them while the streams mix (post, res). One FP32 linear of the RMS-normalized
  streams produces the pre ``[n]``, post ``[n]`` and res ``[n * n]`` logits; res becomes a doubly
  stochastic mixing matrix by Sinkhorn.

  :param num_streams: Number of residual streams.
  :param hidden_size: Width of one residual stream.
  :param num_modality: Number of per-modality projection groups (1 or 3).
  :param sinkhorn_iterations: Sinkhorn-Knopp iterations of the residual matrix.
  :param sinkhorn_epsilon: Sinkhorn epsilon.
  """

  def __init__(self,
               num_streams: int,
               hidden_size: int,
               num_modality: int = 1,
               *,
               sinkhorn_iterations: int = 20,
               sinkhorn_epsilon: float = 1e-12) -> None:
    super().__init__()
    self.n = num_streams
    self.hidden_size = hidden_size
    self.sinkhorn_iterations = sinkhorn_iterations
    self.eps = sinkhorn_epsilon
    self.proj = Magi2FormalGroupedLinear(
      num_streams * hidden_size,
      2 * num_streams + num_streams * num_streams,
      num_modality=num_modality,
      dtype=torch.float32,
    )
    self.bias = nn.Parameter(
      torch.empty(2 * num_streams + num_streams * num_streams, dtype=torch.float32))

  def pre(self, s: torch.Tensor, ctx):
    """Streams ``s [T, n, c]`` -> (h_post ``[T, n]``, h_res ``[T, n, n]``, branch input ``[T, c]``).

    :param s: ``[tokens, n, hidden]`` residual stream stack in modality order.
    :param ctx: Forward context exposing ``sizes``.
    :returns: ``(h_post, h_res, mixed)`` matching the formal reference dtypes.
    """

    n = self.n
    streams = s.flatten(1)
    x = rms_norm(streams, None, [], 1e-6, torch.float32)
    h = self.proj(x, ctx.sizes) + self.bias
    pre, post, res = h.split([n, n, n * n], dim=-1)
    weights = torch.sigmoid(pre).to(s.dtype)
    m = self._sinkhorn(res, s.dtype)
    mixed = torch.einsum("tn,tnc->tc", weights.float(), s.float()).to(s.dtype)
    return (2 * torch.sigmoid(post)).to(s.dtype), m, mixed

  def _sinkhorn(self, res: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Normalize residual logits into a doubly stochastic mixing matrix.

    :param res: ``[tokens, n * n]`` residual logits in fp32.
    :param dtype: Output dtype.
    :returns: ``[tokens, n, n]`` mixing matrix.
    """

    m = torch.softmax(res.view(len(res), self.n, self.n), dim=-1) + self.eps
    for _ in range(self.sinkhorn_iterations):
      m = m / (m.sum(dim=-2, keepdim=True) + self.eps)
      m = m / (m.sum(dim=-1, keepdim=True) + self.eps)
    return m.to(dtype)

  @staticmethod
  def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor,
           h_res: torch.Tensor) -> torch.Tensor:
    """Mix the residual streams and add the gated branch output.

    :param s: ``[tokens, n, hidden]`` residual stream stack.
    :param out: ``[tokens, hidden]`` branch output in modality order.
    :param h_post: ``[tokens, n]`` per-stream branch gate.
    :param h_res: ``[tokens, n, n]`` stream mixing matrix.
    :returns: The updated ``[tokens, n, hidden]`` stream stack.
    """

    spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
    return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


def _torch_attention_with_lse(q: torch.Tensor,
                              k: torch.Tensor,
                              v: torch.Tensor,
                              query_chunk_size: int = 512):
  """Portable grouped-query attention returning ``(out [S, H, D], lse [H, S] fp32)``.

  Like FlashAttention, the output is rounded to the query dtype before the caller applies the
  sink correction.

  :param q: ``[rows, H, D]`` queries.
  :param k: ``[rows, G, D]`` keys (``G`` divides ``H``).
  :param v: ``[rows, G, D]`` values.
  :param query_chunk_size: Rows per FP32 score tile.
  :returns: ``(out, lse)`` with ``out`` in ``q.dtype`` and ``lse`` FP32.
  """

  rows, heads, dim = q.shape
  if k.shape[1] == 0 or heads % k.shape[1]:
    raise ValueError("attention heads must be a multiple of the KV head count")
  if k.shape[0] != rows or v.shape != k.shape:
    raise ValueError("attention Q/K/V row or value shapes do not match")
  repeat = heads // k.shape[1]
  k_full = k.float().repeat_interleave(repeat, dim=1)
  v_full = v.float().repeat_interleave(repeat, dim=1)
  out = torch.empty(rows, heads, dim, dtype=q.dtype, device=q.device)
  lse = torch.empty(heads, rows, dtype=torch.float32, device=q.device)
  scale = dim ** -0.5
  for start in range(0, rows, query_chunk_size):
    stop = min(rows, start + query_chunk_size)
    scores = torch.einsum("qhd,khd->hqk", q[start:stop].float(), k_full) * scale
    lse[:, start:stop] = torch.logsumexp(scores, dim=-1)
    out[start:stop] = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_full)
  return out, lse


def _scale_sink(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor,
                q: torch.Tensor) -> torch.Tensor:
  """Rescale attention output rows by their learned sink softmax mass.

  :param out: ``[valid, H, D]`` attention output (already rounded to ``q.dtype``).
  :param lse: ``[H, valid]`` FP32 log-sum-exp.
  :param sinks: ``[H]`` FP32 sink logits of this rank's local heads.
  :param q: ``[rows, H, D]`` full query tensor supplying dtype and padded row count.
  :returns: ``[rows, H, D]`` output with padding rows zeroed.
  """

  rows, heads, dim = q.shape
  valid = len(out)
  weight = torch.sigmoid(lse.float().T - sinks.float())
  out = (out.float() * weight[..., None]).to(q.dtype)
  if valid == rows:
    return out
  return torch.cat([out, out.new_zeros(rows - valid, heads, dim)])


def attention_with_sinks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor,
                         valid: int) -> torch.Tensor:
  """Dense non-causal GQA attention with learned sinks over the first ``valid`` rows.

  :param q: ``[rows, H, D]`` queries.
  :param k: ``[rows, G, D]`` keys.
  :param v: ``[rows, G, D]`` values.
  :param sinks: ``[H]`` FP32 learned sink logits for this rank's local query heads.
  :param valid: Number of leading token rows; the rest are padding rows outputting zeros.
  :returns: ``[rows, H, D]`` attention output.
  """

  if not 0 <= valid <= q.shape[0]:
    raise ValueError(f"valid rows {valid} outside [0, {q.shape[0]}]")
  if sinks.ndim != 1 or sinks.shape[0] != q.shape[1]:
    raise ValueError(f"attention sinks must be [H={q.shape[1]}], got {tuple(sinks.shape)}")
  rows, heads, dim = q.shape
  if valid == 0:
    return q.new_zeros(rows, heads, dim)
  out, lse = _torch_attention_with_lse(q[:valid], k[:valid], v[:valid])
  return _scale_sink(out, lse, sinks, q)


class Magi2FormalAttention(_FormalFP32GuardMixin, nn.Module):
  """Formal GQA attention: grouped Q/KV projections, per-head gating and learned sinks.

  The module owns the formal 64Q/8KV head split: ``linear_qkv`` is a column-parallel grouped
  linear over the fused QKV segments, ``linear_proj`` is row-parallel over the query width, and
  ``linear_g`` is an FP32 column-parallel gate. ``sinks`` keeps the full FP32 ``[num_heads_q]``
  vector on every rank; :meth:`forward` selects this rank's local head slice.

  :param config: Formal architecture config.
  :param num_modality: Number of per-modality weight groups (3 on multimodal layers, else 1).
  :param tp_group: Parameter-parallel group; defaults to the installed group.
  """

  def __init__(self, config, num_modality: int = 1, tp_group: Magi2ParallelGroup = None) -> None:
    super().__init__()
    self.config = config
    self.num_modality = num_modality
    self.tp_group = tp_group or get_magi2_tp_group()
    self.head_dim = config.head_dim
    global_q_size = config.num_heads_q * self.head_dim
    global_kv_size = config.num_heads_kv * self.head_dim
    self.pre_norm = Magi2FormalRMSNorm(config.hidden_size, num_modality=num_modality)
    self.linear_g = Magi2FormalGroupedLinear(
      config.hidden_size,
      config.num_heads_q,
      num_modality=num_modality,
      dtype=torch.float32,
      parallel_mode="column",
      tp_group=self.tp_group,
    )
    self.linear_qkv = Magi2FormalGroupedLinear(
      config.hidden_size,
      global_q_size + 2 * global_kv_size,
      num_modality=num_modality,
      dtype=torch.bfloat16,
      parallel_mode="column",
      splits=(global_q_size, global_kv_size, global_kv_size),
      tp_group=self.tp_group,
    )
    self.linear_proj = Magi2FormalGroupedLinear(
      global_q_size,
      config.hidden_size,
      num_modality=num_modality,
      dtype=torch.bfloat16,
      parallel_mode="row",
      tp_group=self.tp_group,
    )
    self.sinks = nn.Parameter(torch.empty(config.num_heads_q, dtype=torch.float32))
    self.q_norm = Magi2FormalRMSNorm(self.head_dim,
                                     num_modality=num_modality,
                                     out_dtype=torch.float32)
    self.k_norm = Magi2FormalRMSNorm(self.head_dim,
                                     num_modality=num_modality,
                                     out_dtype=torch.float32)
    self._refresh_head_geometry()

  def _refresh_head_geometry(self) -> None:
    """Recompute local head counts and projection widths from ``tp_group``."""

    world = self.tp_group.world_size
    if self.config.num_heads_q % world or self.config.num_heads_kv % world:
      raise ValueError(
        f"attention heads ({self.config.num_heads_q}Q/{self.config.num_heads_kv}KV) must divide "
        f"TP={world}")
    self.num_heads_q = self.config.num_heads_q // world
    self.num_heads_kv = self.config.num_heads_kv // world
    self.q_size = self.num_heads_q * self.head_dim
    self.kv_size = self.num_heads_kv * self.head_dim

  def shard_for_tp(self, tp_group: Magi2ParallelGroup) -> None:
    """Shard projections and head counts in place; ``sinks`` stays full FP32.

    :param tp_group: Parameter-parallel group.
    :raises RuntimeError: When the attention is already sharded.
    """

    if tp_group.world_size <= 1:
      return
    if self.tp_group.world_size > 1:
      raise RuntimeError("attention is already sharded; re-sharding needs a fresh module")
    self.tp_group = tp_group
    self.linear_g.shard_for_tp(tp_group)
    self.linear_qkv.shard_for_tp(tp_group)
    self.linear_proj.shard_for_tp(tp_group)
    self._refresh_head_geometry()
    if tuple(self.sinks.shape) != (self.config.num_heads_q, ):
      raise ValueError(f"formal attention sinks must stay full "
                       f"[{self.config.num_heads_q}], got {tuple(self.sinks.shape)}")

  def local_sinks(self) -> torch.Tensor:
    """Return this rank's contiguous slice of the full FP32 sink vector.

    :returns: ``[local_heads_q]`` FP32 sink logits.
    """

    if self.sinks.ndim != 1 or self.sinks.shape[0] != self.config.num_heads_q:
      raise ValueError(f"formal attention sinks must be full [{self.config.num_heads_q}], got "
                       f"{tuple(self.sinks.shape)}")
    if self.sinks.dtype != torch.float32:
      raise ValueError(f"formal attention sinks must stay FP32, got {self.sinks.dtype}")
    start = self.tp_group.rank * self.num_heads_q
    return self.sinks[start:start + self.num_heads_q]

  def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor, ctx) -> torch.Tensor:
    """Run formal GQA attention over modality-sorted hidden states.

    :param hidden_states: ``[tokens, hidden]`` layer input in modality order.
    :param rope: ``[tokens, rope_width]`` FP32 rotary table.
    :param ctx: Forward context exposing ``sizes``, ``perm``, ``inv_perm`` and ``valid``.
    :returns: ``[tokens, hidden]`` attention branch output in modality order.
    """

    normalized = self.pre_norm(hidden_states, ctx.sizes)
    gate = self.linear_g(normalized.float(), ctx.sizes)
    qkv = self.linear_qkv(normalized, ctx.sizes)
    rows = normalized.shape[0]
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
    q = q.reshape(rows, self.num_heads_q, self.head_dim)
    k = k.reshape(rows, self.num_heads_kv, self.head_dim)
    v = v.reshape(rows, self.num_heads_kv, self.head_dim)
    q = apply_formal_rope(self.q_norm(q, ctx.sizes)[ctx.inv_perm], rope)
    k = apply_formal_rope(self.k_norm(k, ctx.sizes)[ctx.inv_perm], rope)
    v = v[ctx.inv_perm]
    out = attention_with_sinks(q, k, v, self.local_sinks(), int(ctx.valid))
    gate = torch.sigmoid(gate).view(out.shape[0], self.num_heads_q).float()
    out = (out[ctx.perm].float() * gate[..., None]).flatten(1).bfloat16()
    return self.linear_proj(out, ctx.sizes)


class Magi2FormalMLP(_FormalFP32GuardMixin, nn.Module):
  """Dense SwiGLU7 MLP of the formal MAGI-2 transformer.

  :param config: Formal architecture config.
  :param num_modality: Number of per-modality weight groups.
  :param tp_group: Parameter-parallel group; defaults to the installed group.
  """

  def __init__(self, config, num_modality: int = 1, tp_group: Magi2ParallelGroup = None) -> None:
    super().__init__()
    intermediate = config.intermediate_size
    self.pre_norm = Magi2FormalRMSNorm(config.hidden_size, num_modality=num_modality)
    self.gate_up_proj = Magi2FormalGroupedLinear(
      config.hidden_size,
      2 * intermediate,
      num_modality=num_modality,
      dtype=torch.bfloat16,
      parallel_mode="column",
      splits=(intermediate, intermediate),
      tp_group=tp_group,
    )
    self.down_proj = Magi2FormalGroupedLinear(
      intermediate,
      config.hidden_size,
      num_modality=num_modality,
      dtype=torch.bfloat16,
      parallel_mode="row",
      tp_group=tp_group,
    )

  def forward(self, hidden_states: torch.Tensor, ctx) -> torch.Tensor:
    """Run the dense MLP.

    :param hidden_states: ``[tokens, hidden]`` input in modality order.
    :param ctx: Forward context exposing ``sizes``.
    :returns: ``[tokens, hidden]`` output in modality order.
    """

    x = self.pre_norm(hidden_states, ctx.sizes)
    gate_up = self.gate_up_proj(x, ctx.sizes)
    activated = swiglu7_cast(gate_up)
    return self.down_proj(activated, ctx.sizes)


class Magi2FormalMultiHeadMoE(nn.Module):
  """Routed experts of the formal MAGI-2 multi-head MoE.

  Two modes share the same module tree and geometry:

  * **reference mode** (default): holds local ``(head, expert)`` rows of ``W_gate_up``,
    ``W_down``, ``router.weight`` and ``router.expert_bias`` and runs the reference per-expert
    loop;
  * **packed mode** (``packed=True``): a parameter-free shell for the FlashInfer NVFP4 pack;
    :func:`cache_dit.quantization.magi2_packed.from_packed` fills non-persistent buffers and the
    packed object. ``state_dict()`` is empty by design and ``magi2_packed_ready`` guards forward.

  :param config: Formal MoE config.
  :param hidden_size: Global routed-expert input width (``config.moe_width``).
  :param tp_group: Parameter-parallel group ruling the local head slice.
  :param packed: Build the packed FlashInfer shell instead of BF16 expert banks.
  """

  def __init__(self,
               config,
               hidden_size: int,
               *,
               tp_group: Magi2ParallelGroup = None,
               packed: bool = False) -> None:
    super().__init__()
    if hidden_size % config.num_heads:
      raise ValueError(f"MoE hidden {hidden_size} does not split into {config.num_heads} heads")
    self.config = config
    self.hidden_size = hidden_size
    self.tp_group = tp_group or get_magi2_tp_group()
    self.packed = packed
    self.num_heads = config.num_heads
    self.num_experts = config.num_experts
    self.top_k = config.top_k
    self.route_scale = config.route_scale
    self.norm_eps = config.norm_eps
    self.swiglu_alpha = config.swiglu_alpha
    self.swiglu_limit = config.swiglu_limit
    self.d_head = hidden_size // config.num_heads
    self.d_expert = config.expert_intermediate_size
    self._is_tp_sharded = False
    self.magi2_packed_ready = False
    self._magi2_packed_weights = None
    self._magi2_packed_entry = None
    self._refresh_geometry()
    if packed:
      self._validate_packed_geometry()
      for name in self.packed_buffer_names():
        self.register_buffer(name, None, persistent=False)
      return
    self.router = nn.Module()
    self.router.weight = nn.Parameter(
      torch.empty(self.router_rows, self.d_head, dtype=torch.float32))
    self.router.register_buffer("expert_bias", torch.zeros(self.router_rows, dtype=torch.float32))
    self.W_gate_up = nn.Parameter(
      torch.empty(self.local_experts, 2 * self.d_expert, self.d_head, dtype=torch.bfloat16))
    self.W_down = nn.Parameter(
      torch.empty(self.local_experts, self.d_head, self.d_expert, dtype=torch.bfloat16))

  def load_from_packed(self,
                       entry,
                       payload,
                       *,
                       device=None,
                       weights_cls=None,
                       allow_unverified: bool = False):
    """Delegate to the verified packed loader without staging BF16 expert banks.

    :param entry: Packed layer manifest entry.
    :param payload: Canonical packed tensor mapping.
    :param device: Optional target device.
    :param weights_cls: Optional packed class; production identity checks still apply.
    :param allow_unverified: Explicit CPU-test-only exemption for fake classes and host payloads.
    :returns: ``self`` after the packed buffers and runtime object are ready.
    """

    from ....quantization.magi2_packed import from_packed

    return from_packed(
      self,
      entry,
      payload,
      device=device,
      weights_cls=weights_cls,
      allow_unverified=allow_unverified,
    )

  @staticmethod
  def packed_buffer_names() -> tuple:
    """Canonical names of the non-persistent packed buffers.

    :returns: Buffer names matching the packed payload keys (``router3``, ``bias`` and
      ``expert_0`` .. ``expert_4``).
    """

    return ("router3", "bias", "expert_0", "expert_1", "expert_2", "expert_3", "expert_4")

  def _validate_packed_geometry(self) -> None:
    """Reject configurations the fixed FlashInfer NVFP4 kernel cannot pack.

    :raises ValueError: When global geometry or recipe constants differ from ``(H=16, E=256,
      D=512, I=2048, top_k=8)`` and the pinned routing/SwiGLU constants.
    """

    if (self.num_heads, self.num_experts, self.d_head,
        self.d_expert) != (_PACKED_NUM_HEADS, _PACKED_NUM_EXPERTS, _PACKED_D_HEAD,
                           _PACKED_D_EXPERT):
      raise ValueError(
        "packed MAGI-2 MoE requires (num_heads, num_experts, d_head, d_expert) = "
        f"({_PACKED_NUM_HEADS}, {_PACKED_NUM_EXPERTS}, {_PACKED_D_HEAD}, {_PACKED_D_EXPERT}), "
        f"got ({self.num_heads}, {self.num_experts}, {self.d_head}, {self.d_expert})")
    if self.top_k != _PACKED_TOP_K:
      raise ValueError(f"packed MAGI-2 MoE requires top_k={_PACKED_TOP_K}, got {self.top_k}")
    if self.route_scale != _PACKED_ROUTE_SCALE:
      raise ValueError(f"packed MAGI-2 MoE requires route_scale={_PACKED_ROUTE_SCALE}, got "
                       f"{self.route_scale}")
    if self.norm_eps != _PACKED_NORM_EPS:
      raise ValueError(f"packed MAGI-2 MoE requires norm_eps={_PACKED_NORM_EPS}, got "
                       f"{self.norm_eps}")
    if self.swiglu_alpha != _PACKED_SWIGLU_ALPHA or self.swiglu_limit != _PACKED_SWIGLU_LIMIT:
      raise ValueError("packed MAGI-2 MoE requires swiglu_alpha=1.702 and swiglu_limit=7.0, got "
                       f"{self.swiglu_alpha}/{self.swiglu_limit}")

  def _refresh_geometry(self) -> None:
    """Recompute the local ``(head, expert)`` slice geometry from ``tp_group``."""

    world = self.tp_group.world_size
    if self.num_heads % world:
      raise ValueError(f"MoE heads {self.num_heads} must divide TP={world}")
    self.tp_size = world
    self.tp_rank = self.tp_group.rank
    self.tp_heads = self.num_heads // world
    self.local_heads = self.tp_heads
    self.head_start = self.tp_rank * self.local_heads
    self.head_stop = self.head_start + self.local_heads
    self.local_experts = self.local_heads * self.num_experts
    self.router_rows = self.local_experts

  def shard_for_tp(self, tp_group: Magi2ParallelGroup) -> None:
    """Slice the local ``(head, expert)`` rows in place for ``tp_group``.

    :param tp_group: Parameter-parallel group.
    :raises RuntimeError: When the MoE is already sharded or holds loaded packed weights.
    """

    if tp_group.world_size <= 1:
      return
    if self._is_tp_sharded or (not self.packed and self.tp_group.world_size > 1):
      raise RuntimeError("multi-head MoE is already sharded; re-sharding needs a fresh module")
    if self.num_heads % tp_group.world_size:
      raise ValueError(f"MoE heads {self.num_heads} must divide TP={tp_group.world_size}")
    if self.packed:
      if self.magi2_packed_ready:
        raise RuntimeError("cannot re-shard a loaded packed MoE; re-shard before from_packed")
      self.tp_group = tp_group
      self._refresh_geometry()
      self._is_tp_sharded = True
      return
    new_local_heads = self.num_heads // tp_group.world_size
    head_start = tp_group.rank * new_local_heads
    start = head_start * self.num_experts
    count = new_local_heads * self.num_experts
    if start + count > self.router.weight.shape[0]:
      raise ValueError(f"local expert rows [{start}:{start + count}] exceed the router rows "
                       f"{self.router.weight.shape[0]}")
    requires_grad = {
      "router.weight": self.router.weight.requires_grad,
      "W_gate_up": self.W_gate_up.requires_grad,
      "W_down": self.W_down.requires_grad,
    }
    self.router.weight = nn.Parameter(self.router.weight.data[start:start + count].contiguous(),
                                      requires_grad=requires_grad["router.weight"])
    self.router.expert_bias = self.router.expert_bias.data[start:start + count].contiguous()
    self.W_gate_up = nn.Parameter(self.W_gate_up.data[start:start + count].contiguous(),
                                  requires_grad=requires_grad["W_gate_up"])
    self.W_down = nn.Parameter(self.W_down.data[start:start + count].contiguous(),
                               requires_grad=requires_grad["W_down"])
    self.tp_group = tp_group
    self._refresh_geometry()
    self._is_tp_sharded = True

  def _route(self, x: torch.Tensor):
    """Route every ``(head, token)`` pair.

    :param x: ``[tokens, local_heads, d_head]`` MoE input in fp32-compatible dtype.
    :returns: ``(scaled_probs, ids)``, each ``[local_heads, tokens, top_k]``.
    """

    local_heads, experts = self.local_heads, self.num_experts
    gate = self.router.weight.view(local_heads, experts, self.d_head).float()
    bias = self.router.expert_bias.view(local_heads, experts)
    logits = torch.einsum("shd,hed->hse", x.float(), gate)
    scores = torch.sigmoid(logits)
    biased = scores + bias.view(local_heads, 1, experts)
    ids = biased.topk(self.top_k, dim=-1).indices
    probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=self.norm_eps) * self.route_scale
    return probs, ids

  def _expert_weights(self, index: int):
    """Return ``(gate [D, I], up [D, I], down [I, D])`` of a local expert.

    :param index: Local flattened ``head * E + expert`` index.
    :returns: The three transposed weight views used by ``x @ W``.
    """

    f = self.d_expert
    gate_up = self.W_gate_up[index]
    down = self.W_down[index]
    return gate_up[:f].t(), gate_up[f:].t(), down.t()

  def _experts_reference(self, x: torch.Tensor, probs: torch.Tensor,
                         ids: torch.Tensor) -> torch.Tensor:
    """Reference arithmetic: one GEMM chain per expert, routes summed in sorted order.

    :param x: ``[tokens, local_heads, d_head]`` MoE input.
    :param probs: ``[local_heads, tokens, top_k]`` routing probabilities.
    :param ids: ``[local_heads, tokens, top_k]`` head-local expert indices.
    :returns: ``[tokens, local_heads, d_head]`` expert output in ``x.dtype``.
    """

    rows, local_heads, d_head = x.shape
    out = torch.zeros(rows, local_heads, d_head, dtype=torch.float32, device=x.device)
    for head in range(local_heads):
      flat = ids[head].flatten()
      order = torch.argsort(flat, stable=True)
      tokens = order // self.top_k
      weights = probs[head].flatten()[order]
      inputs = x[:, head].index_select(0, tokens)
      outputs = torch.empty_like(inputs)
      start = 0
      for expert, count in enumerate(torch.bincount(flat, minlength=self.num_experts).tolist()):
        if count:
          w_gate, w_up, w_down = self._expert_weights(head * self.num_experts + expert)
          expert_rows = inputs[start:start + count]
          hidden = swiglu7_pair(
            expert_rows @ w_gate,
            expert_rows @ w_up,
            alpha=self.swiglu_alpha,
            limit=self.swiglu_limit,
          ).to(x.dtype)
          outputs[start:start + count] = hidden @ w_down
          start += count
      out[:, head].index_add_(0, tokens, outputs.float() * weights[:, None])
    return out.to(x.dtype)

  def forward(self, x: torch.Tensor, split_sizes=None) -> torch.Tensor:
    """Run the local routed experts.

    :param x: ``[tokens, local_heads * d_head]`` input in modality order.
    :param split_sizes: Sequence-parallel split sizes; only the SP1 identity ``[tokens]`` (or
      ``None``) is accepted.
    :returns: ``[tokens, local_heads * d_head]`` output.
    """

    rows = x.shape[0]
    if split_sizes is not None and list(split_sizes) != [rows]:
      raise NotImplementedError("formal MAGI-2 MoE supports SP=1 only; got split_sizes="
                                f"{list(split_sizes)}")
    heads = x.view(rows, self.local_heads, self.d_head)
    if self.packed:
      if not self.magi2_packed_ready:
        raise RuntimeError("packed MAGI-2 MoE is not ready; load it through "
                           "cache_dit.quantization.magi2_packed.from_packed")
      from ....quantization.magi2_packed import run_packed_experts

      out = run_packed_experts(self, heads)
      return out.reshape(rows, -1)
    out = self._experts_reference(heads, *self._route(heads))
    return out[:, :self.tp_heads].reshape(rows, -1)

  def _apply(self, fn, recurse: bool = True):
    if not self.packed or not self.magi2_packed_ready:
      return _apply_formal_with_fp32_guard(self, fn, recurse, super()._apply)
    from ....quantization.magi2_packed import apply_packed_to_module

    return apply_packed_to_module(self, fn, recurse=recurse, super_apply=super()._apply)


class Magi2FormalMoELayer(_FormalFP32GuardMixin, nn.Module):
  """Formal MoE layer: split/merge projected routed experts plus shared and modality experts.

  :param config: Formal architecture config.
  :param tp_group: Parameter-parallel group; defaults to the installed group.
  :param packed: Build the routed experts as a parameter-free packed FlashInfer shell.
  """

  def __init__(self, config, *, tp_group: Magi2ParallelGroup = None, packed: bool = False) -> None:
    super().__init__()
    hidden, moe, mid = config.hidden_size, config.moe, config.moe_width
    self.pre_norm = Magi2FormalRMSNorm(hidden, num_modality=NUM_MODALITY)
    self.split_linear = Magi2FormalGroupedLinear(hidden,
                                                 mid,
                                                 num_modality=1,
                                                 dtype=torch.bfloat16,
                                                 parallel_mode="column",
                                                 tp_group=tp_group)
    self.merge_linear = Magi2FormalGroupedLinear(mid,
                                                 hidden,
                                                 num_modality=1,
                                                 dtype=torch.bfloat16,
                                                 parallel_mode="row",
                                                 tp_group=tp_group)
    self.moe_mlp = Magi2FormalMultiHeadMoE(moe, mid, tp_group=tp_group, packed=packed)
    shared = moe.shared_expert_intermediate_size
    specific = moe.modality_specific_expert_intermediate_size
    self.shared_gate_up_proj = Magi2FormalGroupedLinear(
      hidden,
      2 * shared,
      num_modality=1,
      dtype=torch.bfloat16,
      parallel_mode="column",
      splits=(shared, shared),
      tp_group=tp_group,
    )
    self.shared_down_proj = Magi2FormalGroupedLinear(shared,
                                                     hidden,
                                                     num_modality=1,
                                                     dtype=torch.bfloat16,
                                                     parallel_mode="row",
                                                     tp_group=tp_group)
    self.modality_gate_up_proj = Magi2FormalGroupedLinear(
      hidden,
      2 * specific,
      num_modality=NUM_MODALITY,
      dtype=torch.bfloat16,
      parallel_mode="column",
      splits=(specific, specific),
      tp_group=tp_group,
    )
    self.modality_down_proj = Magi2FormalGroupedLinear(specific,
                                                       hidden,
                                                       num_modality=NUM_MODALITY,
                                                       dtype=torch.bfloat16,
                                                       parallel_mode="row",
                                                       tp_group=tp_group)

  def forward(self, hidden_states: torch.Tensor, ctx) -> torch.Tensor:
    """Run the formal MoE layer branch.

    :param hidden_states: ``[tokens, hidden]`` input in modality order.
    :param ctx: Forward context exposing ``sizes`` and ``split_sizes``.
    :returns: ``[tokens, hidden]`` output in modality order.
    """

    x = self.pre_norm(hidden_states, ctx.sizes)
    routed = self.merge_linear(self.moe_mlp(self.split_linear(x, ctx.sizes), ctx.split_sizes),
                               ctx.sizes)
    shared = self.shared_down_proj(swiglu7_cast(self.shared_gate_up_proj(x, ctx.sizes)), ctx.sizes)
    specific = swiglu7_cast(self.modality_gate_up_proj(x, ctx.sizes))
    return routed + (shared + self.modality_down_proj(specific, ctx.sizes))

  def shard_for_tp(self, tp_group: Magi2ParallelGroup) -> None:
    """Shard every grouped projection and the local expert rows in place.

    :param tp_group: Parameter-parallel group.
    """

    if tp_group.world_size <= 1:
      return
    self.split_linear.shard_for_tp(tp_group)
    self.merge_linear.shard_for_tp(tp_group)
    self.moe_mlp.shard_for_tp(tp_group)
    self.shared_gate_up_proj.shard_for_tp(tp_group)
    self.shared_down_proj.shard_for_tp(tp_group)
    self.modality_gate_up_proj.shard_for_tp(tp_group)
    self.modality_down_proj.shard_for_tp(tp_group)


class Magi2FormalPreAdapter(_FormalFP32GuardMixin, nn.Module):
  """Formal pre-adapter: FP32 per-modality embedders plus the 10-axis Fourier RoPE.

  :param config: Formal architecture config.
  """

  def __init__(self, config) -> None:
    super().__init__()
    self.config = config
    self.width = config.virtual_width
    self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
    self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
    self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
    self.rope = Magi2FormalFourierRope(config.rope_dim, config.use_multimodal_rope)

  def forward(self, x: torch.Tensor, text: torch.Tensor, ctx) -> torch.Tensor:
    """Project every token into the mHC stream stack in modality order.

    :param x: ``[tokens, max(video_channels, audio_channels)]`` latent rows.
    :param text: ``[n_text, text_in_channels]`` features of the ``TEXT`` rows in row order.
    :param ctx: Forward context exposing ``sizes`` and ``perm``.
    :returns: ``[tokens, virtual_width]`` bfloat16 stack in modality order.
    """

    out = torch.empty(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
    outputs = out.split(ctx.sizes)
    indices = ctx.perm.split(ctx.sizes)
    if ctx.sizes[TEXT]:
      outputs[TEXT].copy_(self.text_embedder(text.float()))
    for kind, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
      if ctx.sizes[kind]:
        outputs[kind].copy_(linear(x[indices[kind], :linear.in_features].float()))
    return out


class Magi2FormalPostAdapter(_FormalFP32GuardMixin, nn.Module):
  """Formal post-adapter: RMS-normalized video/audio rows through FP32 output linears.

  :param config: Formal architecture config.
  """

  def __init__(self, config) -> None:
    super().__init__()
    self.config = config
    self.out_dim = max(config.video_in_channels, config.audio_in_channels)
    self.final_linear_video = nn.Linear(config.virtual_width,
                                        config.video_in_channels,
                                        bias=False,
                                        dtype=torch.float32)
    self.final_linear_audio = nn.Linear(config.virtual_width,
                                        config.audio_in_channels,
                                        bias=False,
                                        dtype=torch.float32)

  def forward(self, x: torch.Tensor, ctx) -> torch.Tensor:
    """Project sorted residuals and restore sequence order on the narrow FP32 output.

    :param x: ``[tokens, virtual_width]`` stack output in modality order.
    :param ctx: Forward context exposing ``sizes`` and ``perm``.
    :returns: ``[tokens, max(video_channels, audio_channels)]`` FP32 output in sequence order.
    """

    out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
    inputs = x.split(ctx.sizes)
    indices = ctx.perm.split(ctx.sizes)
    for kind, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
      if not ctx.sizes[kind]:
        continue
      rows, target = inputs[kind], indices[kind]
      weight = linear.weight.float()
      chunk = rows.shape[0]
      if rows.is_cuda and torch.cuda.get_device_properties(rows.device).total_memory < (200 << 30):
        chunk = _POST_ADAPTER_ROW_CHUNK
      for start in range(0, rows.shape[0], chunk):
        stop = min(rows.shape[0], start + chunk)
        y = F.linear(rms_norm(rows[start:stop], None, [], 1e-6, torch.float32), weight)
        out[target[start:stop], :linear.out_features] = y
    return out


def _formal_fp32_paths(module: nn.Module) -> tuple:
  """Return every parameter/buffer path covered by the formal FP32 whitelist."""

  paths = set()

  def _add(prefix, name):
    paths.add(f"{prefix}.{name}" if prefix else name)

  for prefix, child in module.named_modules():
    if isinstance(child, (Magi2FormalRMSNorm, Magi2FormalPreAdapter, Magi2FormalPostAdapter)):
      for name, _ in child.named_parameters(recurse=True):
        _add(prefix, name)
    if isinstance(child, Magi2FormalGroupedLinear) and getattr(child, "_formal_fp32_weight", False):
      _add(prefix, "weight")
    if isinstance(child, Magi2FormalFourierRope):
      _add(prefix, "bands")
    if isinstance(child, Magi2FormalHyperConnection):
      _add(prefix, "bias")
      _add(prefix, "proj.weight")
    if isinstance(child, Magi2FormalAttention):
      _add(prefix, "linear_g.weight")
      _add(prefix, "sinks")
    if isinstance(child, Magi2FormalMultiHeadMoE):
      if child.packed:
        if child.magi2_packed_ready:
          _add(prefix, "bias")
      else:
        _add(prefix, "router.weight")
        _add(prefix, "router.expert_bias")
  return tuple(sorted(paths))


def _formal_fp32_tensors(module: nn.Module) -> dict:
  """Collect registered FP32 state plus RoPE's intentionally plain CPU tensor attribute."""

  tensors = dict(module.named_parameters())
  tensors.update(dict(module.named_buffers()))
  for prefix, child in module.named_modules():
    if isinstance(child, Magi2FormalFourierRope):
      path = f"{prefix}.bands" if prefix else "bands"
      tensors[path] = child.bands
  return tensors


def assert_formal_fp32_whitelist(module: nn.Module) -> None:
  """Assert that every formal FP32-only weight and buffer is present and still FP32.

  Loaders call this after materialization. It covers q/k and other RMSNorms, FP32 grouped
  projections, Fourier RoPE bands, mHC projections/biases, ``linear_g``, full attention sinks,
  reference router state, packed expert bias, and pre/post adapters without casting any tensor.

  :param module: Formal leaf, intermediate module, block or outer transformer.
  :raises ValueError: When a whitelisted tensor is missing or has silently changed dtype.
  """

  tensors = _formal_fp32_tensors(module)
  for path in _formal_fp32_paths(module):
    tensor = tensors.get(path)
    if not isinstance(tensor, torch.Tensor):
      raise ValueError(f"formal FP32 whitelist tensor {path!r} is missing")
    if tensor.dtype != torch.float32:
      raise ValueError(f"formal FP32 whitelist tensor {path!r} must stay torch.float32, got "
                       f"{tensor.dtype}")


def _apply_formal_with_fp32_guard(module: nn.Module, fn, recurse: bool, super_apply):
  """Preflight FP32 dtype preservation before recursing, then verify the result."""

  assert_formal_fp32_whitelist(module)
  tensors = _formal_fp32_tensors(module)
  devices = {tensors[path].device for path in _formal_fp32_paths(module)}
  for device in devices:
    probe = fn(torch.empty(0, dtype=torch.float32, device=device))
    if not isinstance(probe, torch.Tensor) or probe.dtype != torch.float32:
      raise ValueError("formal MAGI-2 FP32 whitelist tensors cannot be cast; use device-only "
                       "migration and leave q/k norms, mHC, linear_g, adapters and sinks in FP32")
  applied = super_apply(fn, recurse=recurse)
  assert_formal_fp32_whitelist(module)
  return applied
