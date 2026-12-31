"""SVDQ A4 runtimes, single-layer quantizers and module quantization flows.

This module owns both the standard W4A4 flow and the packed W1/W2/W3 runtime.
The packed formats change only how the residual weight is stored and decoded;
they all execute on the ordinary W4A4 block-scaled MMA.

Notation
--------
R[N,K] is the residual after the low-rank split. A scale group g contains 16
consecutive K elements. Q_b is the codebook for b stored bits, C_b is its
largest legal magnitude, and q[n,k] is the stored integer code:

  Q_1 = {-1.5, +1.5}
  Q_2 = {-1.5, -0.5, +0.5, +1.5}
  Q_3 = {-6, -3, -1.5, -0.5, +0.5, +1.5, +3, +6}
  C_1 = C_2 = 1.5
  C_3 = 6

Two-stage NVFP4 weight quantization
-----------------------------------
The standard W4A4 codec, also used by W3A4 and by W1/W2 when stages=2:

  A[n,g]     = max_{k in g} |R[n,k]|
  s_c[n]     = BF16(max_g A[n,g] / (448 * C_b))
  s_g[n,g]   = FP8_E4M3(A[n,g] / (s_c[n] * C_b))
  x[n,k]     = R[n,k] / (s_c[n] * s_g[n,g])
  q[n,k]     = argmin_{c in Q_b} |x[n,k] - c|
  R_hat[n,k] = s_c[n] * s_g[n,g] * Q_b[q[n,k]]

`448` is the largest finite E4M3 value. Dividing by `448 * C_b` guarantees
that both `s_g` and the normalized values fit the FP8/E2M1 ranges. `s_c` is
rounded to BF16 *before* `s_g` and the codes are derived, because the W4A4
epilogue applies that exact BF16 value; deriving `s_g` from the original FP32
number would make the encoder and decoder disagree. This two-level contract is
the compatibility boundary: the packed W1/W2/W3 kernels keep the same
`wscales` and `wcscales` tensors, the same per-16 grouping, and the same
`Y = ... + D @ L1^T` epilogue as NVFP4.

Why W1/W2 need a third stage
----------------------------
Two-stage W2 has only four reconstruction values in an entire 16-element group,
and two-stage W1 has only two. A group can contain both large and small
weights, while `s_c * s_g` is shared by all 16 elements. With one shared scale,
W2 cannot represent a large chunk near +/-6 and a small chunk near +/-0.5 at
the same time; many weights collapse to the same code and the generated image
becomes blurry. W1 is more extreme: every nonzero weight in a group has the
same magnitude. This is why W1/W2 default to stages=3: the third stage is
required for usable precision, not an optional optimization. W3's 3-bit
codebook already has eight signed levels and is accurate enough, so W3 keeps
stages=2 by default to save memory.

Three-stage refinement
----------------------
The third stage partitions every 16-element group into four consecutive
4-element chunks:

  K[0:4]   -> exponent e[..., 0] / one 2-bit field
  K[4:8]   -> exponent e[..., 1] / one 2-bit field
  K[8:12]  -> exponent e[..., 2] / one 2-bit field
  K[12:16] -> exponent e[..., 3] / one 2-bit field

Each exponent selects a table of *legal E2M1 magnitudes* for its chunk. The
code `q` is still chosen independently for every weight inside that chunk:

  +-------+--------------------------+------------------------------+
  | e     | W1 table                 | W2 table                     |
  +-------+--------------------------+------------------------------+
  | 0     | {-0.5, +0.5}             | {-1.5,-0.5,+0.5,+1.5}       |
  | 1     | {-1.5, +1.5}             | {-3,-1,+1,+3}               |
  | 2     | {-3, +3}                 | {-6,-2,+2,+6}               |
  | 3     | {-6, +6}                 | reserved, same as e=2       |
  +-------+--------------------------+------------------------------+

W1 stores one sign bit per weight, so its code has two entries per table. W2
stores sign plus one magnitude bit, so its code has four entries per table.
The table is shared by an `inner_group`-element chunk; the code is not. The
production default is `inner_group=4`; `inner_group=2` is available for W1/W2
when three stages are enabled. In other words, W2 still chooses one of four
values per weight, but the four-value grid can shift by a power of two for each
chunk. Halving the chunk size increases the exponent bytes but follows local
magnitude changes more closely.

Mathematical form
-----------------
Let `b` be the storage width (1 or 2), `s_b(q)` the sign bit and `a_b(q)` the
base-magnitude bit:

  s_1(q) = q,                    a_1(q) = 0
  s_2(q) = floor(q / 2),         a_2(q) = q mod 2

  m_1(a) = 1.5
  m_2(a) = 0.5 if a == 0 else 1.5

  f_1(e) = {1/3, 1, 2, 4} for e = {0, 1, 2, 3}
  f_2(e) = {1,   2, 4, 4} for e = {0, 1, 2, 3}

  T_b(e,q) = (-1)^s_b(q) * m_b(a_b(q)) * f_b(e)

  R_hat[n,k] = s_c[n] * s_g[n,g] * T_b(e[n,k/G], q[n,k]),  G = inner_group

`f_1` converts W1's base 1.5 into {0.5, 1.5, 3, 6}. `f_2` converts W2's base
{0.5, 1.5} into {0.5,1.5}, {1,3}, and {2,6}; factor 4 is duplicated for e=3
because no further power of two keeps the result inside E2M1. The encoder only
emits W2 exponents 0..2. A corrupted checkpoint that stores 3 is rejected by
``_validate_inner_scales`` instead of silently aliasing to e=2.

Encoder algorithm
-----------------
The two outer scales are derived first with the same equations as the
two-stage codec, but the three-stage path uses

  C_3stage = 6

instead of W2's two-stage `C_b = 1.5`. The reason is that the largest value in
any three-stage table is 6; using 1.5 would clip the e=2/e=3 chunks before the
inner table could represent them. Therefore:

  A[n,g]     = max_{k in g} |R[n,k]|
  s_c[n]     = BF16(max_g A[n,g] / (448 * 6))
  s_g[n,g]   = FP8_E4M3(A[n,g] / (s_c[n] * 6))
  x[n,k]     = R[n,k] / (s_c[n] * s_g[n,g])

Only after these two scales are fixed does the encoder select the inner table.
For every chunk of `G = inner_group` consecutive K elements, it tests every
allowed table, quantizes all G values to that table, and keeps the table/code
pair with the smallest sum of squared errors:

  for chunk j in 0 .. 16/G - 1:
    for e in allowed_exponents:
      q = nearest(T_b(e), x[j*G:(j+1)*G])
      err[e] = sum((x[j*G:(j+1)*G] - T_b(e)[q])^2)
    choose e with minimum err[e]

This is a joint table/code search, not a second scale fit. The outer two scales
stay untouched by that search, so the two-stage equations and the W4A4 epilogue
remain valid; only the cap changes from 1.5 to 6 because the decoded table now
contains values up to 6. A stages=2 checkpoint still uses `C_b = 1.5` for W1/W2
and therefore remains bit-exact with the old format. The quantizer lives in
``quantize_residual_3stage``.

Worked example
--------------
Suppose the normalized values (after `s_c * s_g`) are:

  chunk 0: [ 3.8, -5.5,  2.2, -6.0]
  chunk 1: [ 0.4, -0.5,  1.2, -1.1]
  chunk 2: [ 1.0, -2.9,  2.1, -0.9]

W2 can choose a different table per chunk:

  chunk 0 -> e=2, table {+/-2, +/-6}   -> [ 2, -6,  2, -6]
  chunk 1 -> e=0, table {+/-0.5,+/-1.5} -> [ 0.5, -0.5, 1.5, -1.5]
  chunk 2 -> e=1, table {+/-1, +/-3}   -> [ 1, -3,  3, -1]

A two-stage W2 group would have to use one of those tables for all 12 values.
That is exactly why the three-stage image no longer collapses into color bands.

Storage layout
--------------
`qweight` keeps the normal packed-code layout:
  W1: uint8[N, ceil(K/8)], eight sign bits per byte (two 4-wide chunks)
  W2: uint8[N, ceil(K/4)], four codes per byte (one 4-wide chunk)
  W3: low2 magnitude plane uint8[N, ceil(K/4)] plus sign plane uint8[N, ceil(K/8)]

`wmicroscales` stores four little-endian 2-bit exponents per byte, so one byte
covers `4 * G` consecutive K elements:

  G=4: uint8[N, ceil(K/16)], one byte per 16 values
  G=2: uint8[N, ceil(K/8)],  two bytes per 16 values

For the optional W3 stage 3, one byte stores eight one-bit table selectors,
i.e. uint8[N, ceil(K/64)]:

  W3 stage 3: uint8[N, ceil(K/64)], one selector per 8 K elements

Within a W1/W2 byte the fields are:

  bit [1:0] = first chunk, bit [3:2] = second chunk,
  bit [5:4] = third chunk, bit [7:6] = fourth chunk

For W2, one qweight byte covers four consecutive K elements: one G=4 chunk or
two G=2 chunks. For W1, one qweight byte covers eight consecutive K elements:
two G=4 chunks or four G=2 chunks. The exponent byte is the only layout change;
qweight packing is untouched.

The third stage costs 2/G bits per weight:

  format       G   code bits   exponent bits   per-16 scale bits   total
  W1 stage 3   4       1            0.5               0.5            2.0
  W1 stage 3   2       1            1.0               0.5            2.5
  W2 stage 3   4       2            0.5               0.5            3.0
  W2 stage 3   2       2            1.0               0.5            3.5
  W3 stage 2   4       3            0                 0.5            3.5
  W3 stage 3   8       3            0.125             0.5            3.625

The per-channel coarse scale is negligible. LoRA, smooth factors and padding
are accounted separately at module/model level.

Why this remains W4A4
---------------------
Every table entry above is already a legal E2M1 value. Consequently the
runtime does not multiply by a fourth floating-point scale. It decodes
`(e, q)` directly into an E2M1 nibble, then feeds the ordinary W4A4 GEMM:

  (e, q) -> E2M1 nibble
  Y = E2M1(A) @ E2M1(W)^T * s_g * s_c + D @ L1^T + bias

The exponent disappears before the tensor-core instruction. This is why the
feature needs no new MMA atom, no epilogue change, no extra accumulator scale,
and no change to the activation producer. `expand_wna4` applies the same table
in the production path; `packed_a4_nibble` in gemm_w4a4.cuh applies it in the
on-chip packed-B path used by tests and benchmarks.

W2 exponent 3 is reserved because `f_2(3) = 4` would duplicate e=2. W1 uses all
four exponents because its base magnitude is 1.5 and `{1/3, 1, 2, 4}` is the
smallest power-of-two family that reaches {0.5, 1.5, 3, 6}.

Relation to W3
--------------
W2+stage3 and W3 both spend roughly 3 bits per weight, but they are not the
same format. W3 has three code bits and eight fixed values shared by the whole
16-element group. W2+stage3 has two code bits plus one 2-bit table selector per
four weights, so it can adapt locally and can represent 1 and 2, which W3
cannot. W3 has more levels inside one table and fewer metadata bits. On FLUX,
W2 r512 stage3 approaches W3 r32 visual quality, but its larger rank makes the
persistent model larger; W3 r32 remains the better memory/quality trade-off.
Three-stage is therefore the rescue path for very low W1/W2 storage, not a
replacement for W3.

W3 can optionally use a lighter stage 3: one bit per eight K elements selects
one of two legal-E2M1 magnitude tables, adding only 0.125 bit/weight while
keeping the 3-bit W3 code. This is not required for usable precision: W3's
3-bit codebook already provides eight signed levels, so W3 keeps stage 2 as
its default to save memory. On FLUX the optional selector reduced residual
NMSE by about 34% in an offline ablation, but end-to-end PSNR/SSIM moved only
marginally (17.073/0.79439 vs 17.054/0.79424), so W3 stage 3 remains opt-in.

Memory accounting versus W4A4
-----------------------------
W1/W2 do not move the codebook to the activation side. Activations always use
the existing A4 path: packed E2M1 values, FP8 per-16 scales, and the BF16
LoRA-down activation. No per-token codebook index, exponent plane, or lookup
buffer is added to activations. The decode tables are tiny compile-time
constants; they do not consume model-sized HBM.

The packed codebook metadata is entirely weight-side: qweight, the per-16 FP8
group scale, the optional per-4/per-2 exponent, and the per-channel coarse
scale. For W2 stage 3 this is 2 + 0.5 + 0.5 = 3 bits/weight, versus 4 + 0.5 =
4.5 bits/weight for W4A4. On an 11.83B residual matrix that saves about
2.07 GiB of persistent weights at the same rank.

The only extra runtime buffer is the expansion of the *current layer's weight*
into standard E2M1 bytes. For a projection [N,K] it is N*K/2 bytes; the largest
FLUX projection is about 18 MiB. Peak memory is therefore:

  peak = persistent_weights + runtime_activations + one_layer_expansion

At the same rank, runtime_activations is identical between W4A4 and W1/W2/W3,
so it cancels when comparing formats. The transient weight workspace is small
relative to the GiB-scale saving. If activations dominate at very large batch
or resolution, the absolute weight saving remains; only its percentage of the
total becomes smaller.

LoRA rank is a separate variable and can erase the codec saving: rank 512 adds
about 5.1 GiB of BF16 LoRA on FLUX. That is why W2 r512 consumes more memory
than W4A4 r32 even though its residual code is narrower. Low-rank W2/W3
configurations are the memory-saving cases.

Checkpoint and default contract
-------------------------------
W1/W2 `QuantizeConfig` defaults `packed_a4_stages` to 3; passing 2 explicitly
selects the legacy NVFP4-compatible layout. `packed_a4_inner_group` defaults to
4; only per-2 W1/W2 three-stage checkpoints persist the value 2 in the manifest,
so old per-4 checkpoints remain readable without that key. A stages=3
checkpoint persists `qweight`, `wscales`, `wcscales` and `wmicroscales`, while
stages=2 omits the micro tensor entirely so old strict state_dict loads keep
working. The module constructor, single-layer quantizer, manifest loader and CLI
all resolve the same defaults; W3 defaults to stages=2 and inner_group=4, and
opts into stages=3 only when explicitly requested. `_validate_inner_scales`
runs during checkpoint loading for W1/W2 and rejects W2 exponent 3; the W3
1-bit selector has no reserved value.

Runtime storage
---------------
Packed runtimes keep only the packed qweight, scales, coarse scales and (for
stages=3) micro-scales in HBM. Forward expands the current projection into a
transient E2M1 workspace, overlaps that expansion with the activation producer
on a side stream, then invokes the unmodified W4A4 GEMM. No full-model W4A4
copy is created, and the expansion workspace is freed with the normal tensor
lifetime.
"""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
from torch import nn

from ...kernels import expand_wna4
from ...kernels import svdq_gemm_w4a4
from ...kernels import svdq_quantize_w4a4
from ...logger import init_logger
from ..config import QuantizeConfig
from ..config import _FLASHINFER_LORA_RANK_GRANULARITY
from ..config import _SVDQ_PACKED_A4_RANKS
from ..config import _SVDQ_RUNTIME_KERNELS
from .lowrank import decompose_lowrank_residual
from .packing import fp_quantize
from .packing import swizzle_fp4_scales
from .quantizer import compute_local_weight_span

_CODEBOOKS = {
  1: (1.5, -1.5),
  2: (0.5, 1.5, -0.5, -1.5),
  3: (0.5, 1.5, 3.0, 6.0, -0.5, -1.5, -3.0, -6.0),
}
_CODE_MAX = {1: 1.5, 2: 1.5, 3: 6.0}
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
                -6.0)
# Nibble mapping for the optional three-stage inner exponent. The table is shared by either 2 or 4
# consecutive K elements (`packed_a4_inner_group`). W1 stores only a sign, so the exponent selects
# one E2M1 magnitude; W2 stores sign + one magnitude bit, so pidx shifts both base magnitudes.
# Indexed by (pidx, code); W2's fourth table is reserved because it duplicates pidx=2.
_PACKED_A4_3STAGE_NIBBLES = {
  1: ((1, 9), (3, 11), (5, 13), (7, 15)),
  2: ((1, 3, 9, 11), (2, 5, 10, 13), (4, 7, 12, 15)),
}
_PACKED_A4_3STAGE_CODE_MAX = 6.0
# Optional W3 stage 3. One bit per eight K elements selects one of two legal-E2M1
# magnitude tables; the 3-bit W3 code still supplies sign + 2-bit magnitude index.
# The pair was selected by an offline NMSE ablation on FLUX residual weights.
_PACKED_A4_W3_STAGE3_NIBBLES = ((1, 4, 6, 7), (1, 3, 5, 7))
_PACKED_A4_W3_STAGE3_TABLES = ((0.5, 2.0, 4.0, 6.0), (0.5, 1.5, 3.0, 6.0))
_PACKED_A4_W3_STAGE3_GROUP = 8

logger = init_logger(__name__)


def _pad(value: int, multiple: int) -> int:
  return (value + multiple - 1) // multiple * multiple


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
  """Pack integer codes little-endian within each byte."""
  if bits == 1:
    if codes.shape[-1] % 8:
      raise ValueError("W1 packing requires a multiple-of-8 K extent.")
    out = torch.zeros(codes.shape[:-1] + (codes.shape[-1] // 8, ),
                      dtype=torch.uint8,
                      device=codes.device)
    for i in range(8):
      out |= (codes[..., i::8].to(torch.uint8) & 1) << i
    return out.contiguous()
  if bits == 2:
    if codes.shape[-1] % 4:
      raise ValueError("W2 packing requires a multiple-of-4 K extent.")
    out = torch.zeros(codes.shape[:-1] + (codes.shape[-1] // 4, ),
                      dtype=torch.uint8,
                      device=codes.device)
    for i in range(4):
      out |= (codes[..., i::4].to(torch.uint8) & 3) << (2 * i)
    return out.contiguous()
  if codes.shape[-1] % 4:
    raise ValueError("W3 magnitude packing requires a multiple-of-4 K extent.")
  low = torch.zeros(codes.shape[:-1] + (codes.shape[-1] // 4, ),
                    dtype=torch.uint8,
                    device=codes.device)
  for i in range(4):
    low |= (codes[..., i::4].to(torch.uint8) & 3) << (2 * i)
  high = torch.zeros(codes.shape[:-1] + (codes.shape[-1] // 8, ),
                     dtype=torch.uint8,
                     device=codes.device)
  for i in range(8):
    high |= ((codes[..., i::8] >> 2).to(torch.uint8) & 1) << i
  return low.contiguous(), high.contiguous()


def unpack_codes(packed: torch.Tensor, bits: int, high: torch.Tensor | None = None) -> torch.Tensor:
  """Diagnostic unpacker; returns one integer code per weight."""
  out = []
  if bits == 1:
    for i in range(8):
      out.append((packed >> i) & 1)
    return torch.stack(out, dim=-1).flatten(-2)
  groups = 4
  for i in range(groups):
    out.append((packed >> (2 * i)) & 3)
  low = torch.stack(out, dim=-1).flatten(-2)
  if bits == 2:
    return low
  if high is None:
    raise ValueError("W3 requires its sign plane.")
  signs = []
  for i in range(8):
    signs.append((high >> i) & 1)
  sign = torch.stack(signs, dim=-1).flatten(-2)
  return low + (sign << 2)


def _validate_inner_scales(inner: torch.Tensor, bits: int) -> None:
  """Reject reserved 2-bit exponents before they reach a table lookup.

  W1 defines all four exponent values. W2 currently defines three; the encoder never emits 3, and a
  corrupted checkpoint must fail loudly instead of silently aliasing to the last table.
  """
  allowed = 4 if bits == 1 else 3
  if inner.numel():
    for shift in (0, 2, 4, 6):
      if torch.any(((inner >> shift) & 3) >= allowed).item():
        raise ValueError(f"W{bits}A4 three-stage inner scale contains a reserved exponent "
                         f"(allowed 0..{allowed - 1}).")


def dequantize_packed(packed: torch.Tensor,
                      scale: torch.Tensor,
                      bits: int,
                      high: torch.Tensor | None = None,
                      code_max: float | None = None) -> torch.Tensor:
  """Return FP32 packed weights with a per-16 scale."""
  codes = unpack_codes(packed, bits, high).long()
  codebook = torch.tensor(_CODEBOOKS[bits], dtype=torch.float32, device=packed.device)
  values = codebook[codes]
  groups = values.shape[-1] // 16
  values = values.view(*values.shape[:-1], groups, 16)
  return (values * scale.float().unsqueeze(-1)).flatten(-2)


def quantize_residual(residual: torch.Tensor, bits: int) -> tuple[torch.Tensor, ...]:
  """Quantize ``[N,K]`` with the standard two-stage NVFP4 scale hierarchy.

  The encoder mirrors the arithmetic of the W4A4 kernel exactly:

  1. Split K into 16-wide groups and measure ``A_g = max(abs(group))``.
  2. Derive the BF16 coarse scale ``s_c = max_g(A_g) / (448 * C_b)`` and
     round it to BF16 *before* using it, because that is the value the kernel
     multiplies after the MMA.
  3. Derive the per-group FP8 E4M3 scale ``s_g = A_g / (s_c * C_b)``.
  4. Normalize by both scales and pick the nearest code in ``Q_b``.
  5. Store ``q`` and the 128x4-swizzled ``s_g``; ``s_c`` stays per channel.

  ``448`` is the largest finite E4M3 value, so the normalized group scale can
  always be represented. A zero or FP8-underflowed group is forced to zero
  before the argmin, avoiding ``0/0``; its scale already reconstructs zero.

  :param residual: FP32/FP16/BF16 residual ``[N,K]`` after the low-rank split.
  :param bits: Packed code width: 1 (W1), 2 (W2) or 3 (W3).
  :returns: ``(packed, group_scales, channel_scales)``. ``group_scales`` is the
    FP8 buffer in the kernel's 128x4 swizzle; ``channel_scales`` is BF16 ``[N]``.
  """
  residual = residual.float()
  rows, channels = residual.shape
  if channels % 16:
    raise ValueError("Packed W1/W2/W3 require K divisible by 16.")
  # A singleton axis keeps the reductions aligned with the kernel's per-channel x per-16 contract.
  grouped = residual.view(rows, 1, channels // 16, 16)
  group_absmax = grouped.abs().amax(dim=-1, keepdim=True)
  code_max = _CODE_MAX[bits]
  # Reserve the FP8 dynamic range for s_g and cap every normalized group at code_max.
  channel_scale = (group_absmax.amax(dim=2, keepdim=True) / (448.0 * code_max)).clamp_min(1e-12)
  # Match the coarse scale actually applied by the W4A4 kernel before deriving group scales/codes.
  channel_scale = channel_scale.to(torch.bfloat16).float()
  group_scale = (group_absmax / channel_scale / code_max).clamp_min(1e-12)
  group_scale_fp8 = group_scale.to(torch.float8_e4m3fn)
  codebook = torch.tensor(_CODEBOOKS[bits], dtype=torch.float32, device=residual.device)
  # The W4A4 epilogue computes s_c * s_g * q. Using those exact FP8/BF16 values here makes the
  # two-stage codebook a drop-in replacement for NVFP4 instead of an independent approximation.
  normalized = grouped / channel_scale / group_scale_fp8.float()
  # An all-zero or underflowed group has a zero FP8 scale. Its payload is exactly zero regardless
  # of the code; avoid feeding 0/0 = NaN into the codebook argmin.
  normalized = torch.where(group_scale_fp8.float() > 0, normalized, torch.zeros_like(normalized))
  codes = fp_quantize(normalized, codebook=codebook)
  packed = pack_codes(codes.view(rows, channels), bits)
  flat_scales = swizzle_fp4_scales(group_scale_fp8.squeeze(1).squeeze(-1)).view(torch.float8_e4m3fn)
  coarse = channel_scale.reshape(-1).to(torch.bfloat16)
  return packed, flat_scales, coarse


def quantize_residual_3stage(residual: torch.Tensor,
                             bits: int,
                             inner_group: int = 4) -> tuple[torch.Tensor, ...]:
  """Quantize a residual with a shared E2M1 exponent per ``inner_group`` weights.

  The first two stages are identical to :func:`quantize_residual`: BF16
  per-channel ``s_c`` and FP8_E4M3 per-16 ``s_g`` still normalize the residual,
  so old stages=2 checkpoints and the W4A4 kernel contract remain valid. The
  encoder then splits each 16-wide group into ``16 / inner_group`` chunks and
  chooses one exponent ``e`` per chunk:

  .. code-block:: text

    e=0: W1 {0.5}                  W2 {0.5,1.5}
    e=1: W1 {1.5}                  W2 {1,3}
    e=2: W1 {3}                    W2 {2,6}
    e=3: W1 {6}                    W2 {2,6} (reserved duplicate)

  For each chunk we test all tables, pick the table+code with the smallest
  squared error, and emit a 2-bit exponent. Exponents are packed four per uint8
  regardless of ``inner_group``. The byte therefore covers 16 K values when
  ``inner_group=4`` and 8 K values when ``inner_group=2``. Because every table
  value is already a legal E2M1 nibble, the runtime expansion can write the
  final nibble directly; no extra multiplication or fourth scale is needed by
  MMA.

  :param residual: Floating-point residual ``[N,K]`` after the low-rank split.
  :param bits: ``1`` for sign-only W1 or ``2`` for W2.
  :param inner_group: Consecutive K elements sharing one exponent, 2 or 4.
  :returns: ``(packed, group_scales, channel_scales, inner_scales)`` where
    ``inner_scales`` is ``uint8 [N, K / (4 * inner_group)]``.
  """
  if bits not in (1, 2):
    raise ValueError(f"Three-stage quantization supports W1/W2 only, got bits={bits}.")
  if inner_group not in (2, 4):
    raise ValueError(f"inner_group must be 2 or 4, got {inner_group}.")
  residual = residual.float()
  rows, channels = residual.shape
  if channels % 16:
    raise ValueError("Packed W1/W2 three-stage quantization requires K divisible by 16.")
  groups = channels // 16
  grouped = residual.view(rows, groups, 16)
  # Stage 1/2: use code_max=6 so the largest inner-table value (W1 e=3 -> 6,
  # W2 e=2/3 -> 6) fits inside the same FP8-normalized group as NVFP4.
  group_absmax = grouped.abs().amax(dim=-1, keepdim=True)
  channel_scale = (group_absmax.amax(dim=1, keepdim=True) /
                   (448.0 * _PACKED_A4_3STAGE_CODE_MAX)).clamp_min(1e-12)
  channel_scale = channel_scale.to(torch.bfloat16).float()
  group_scale = (group_absmax / channel_scale / _PACKED_A4_3STAGE_CODE_MAX).clamp_min(1e-12)
  group_scale_fp8 = group_scale.to(torch.float8_e4m3fn)
  normalized = grouped / channel_scale / group_scale_fp8.float()
  normalized = torch.where(group_scale_fp8.float() > 0, normalized, torch.zeros_like(normalized))
  # Stage 3: pick one power-of-two table per `inner_group` consecutive K elements. The
  # outer scales are fixed first, so the inner exponent only refines precision
  # and cannot perturb the already-validated NVFP4 scale path.
  chunks = 16 // inner_group
  sub = normalized.view(rows, groups, chunks, inner_group)
  best_error = None
  best_codes = None
  best_pidx = None
  for pidx, nibbles in enumerate(_PACKED_A4_3STAGE_NIBBLES[bits]):
    codebook = torch.tensor([_E2M1_VALUES[index] for index in nibbles],
                            dtype=sub.dtype,
                            device=sub.device)
    codes = fp_quantize(sub, codebook=codebook)
    error = (sub - codebook[codes]).square().sum(dim=-1)
    if best_error is None:
      best_error = error
      best_codes = codes
      best_pidx = torch.full_like(error, pidx, dtype=torch.uint8)
    else:
      better = error < best_error
      best_error = torch.where(better, error, best_error)
      best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
      best_pidx = torch.where(better, pidx, best_pidx)
  packed = pack_codes(best_codes.reshape(rows, channels), bits)
  # Four exponents share one byte. inner_group=4 => one byte per 16 K;
  # inner_group=2 => two bytes per 16 K. The C++/CUDA decoders use the same
  # little-endian field order.
  flat_pidx = best_pidx.reshape(rows, -1)
  if flat_pidx.shape[1] % 4:
    raise ValueError("Three-stage exponent count must be divisible by four.")
  micro = torch.zeros((rows, flat_pidx.shape[1] // 4), dtype=torch.uint8, device=residual.device)
  for index in range(4):
    micro |= flat_pidx[..., index::4].to(torch.uint8) << (2 * index)
  flat_scales = swizzle_fp4_scales(group_scale_fp8.squeeze(-1).view(torch.float8_e4m3fn))
  coarse = channel_scale.reshape(-1).to(torch.bfloat16)
  return packed, flat_scales, coarse, micro


def quantize_residual_w3_stage3(residual: torch.Tensor) -> tuple[torch.Tensor, ...]:
  """Quantize W3 with a shared per-8 one-bit table selector.

  The two magnitude tables are fixed to legal E2M1 values. One selector bit covers eight K elements
  (packed eight per uint8), adding 0.125 bit/weight. The 3-bit W3 code still carries sign plus a
  2-bit magnitude index.
  """
  residual = residual.float()
  rows, channels = residual.shape
  if channels % 16:
    raise ValueError("W3 stage 3 requires K divisible by 16.")
  grouped = residual.view(rows, channels // 16, 16)
  group_absmax = grouped.abs().amax(dim=-1, keepdim=True)
  channel_scale = (group_absmax.amax(dim=1, keepdim=True) /
                   (448.0 * _PACKED_A4_3STAGE_CODE_MAX)).clamp_min(1e-12)
  channel_scale = channel_scale.to(torch.bfloat16).float()
  group_scale = (group_absmax / channel_scale / _PACKED_A4_3STAGE_CODE_MAX).clamp_min(1e-12)
  group_scale_fp8 = group_scale.to(torch.float8_e4m3fn)
  normalized = grouped / channel_scale / group_scale_fp8.float()
  normalized = torch.where(group_scale_fp8.float() > 0, normalized, torch.zeros_like(normalized))
  sub = normalized.view(rows, channels // 16, 2, _PACKED_A4_W3_STAGE3_GROUP)
  best_error = None
  best_codes = None
  best_table = None
  for table_index, values in enumerate(_PACKED_A4_W3_STAGE3_TABLES):
    codebook = torch.tensor([*values, *[-value for value in values]],
                            dtype=sub.dtype,
                            device=sub.device)
    codes = fp_quantize(sub, codebook=codebook)
    error = (sub - codebook[codes]).square().sum(dim=-1)
    if best_error is None:
      best_error = error
      best_codes = codes
      best_table = torch.full_like(error, table_index, dtype=torch.uint8)
    else:
      better = error < best_error
      best_error = torch.where(better, error, best_error)
      best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
      best_table = torch.where(better, table_index, best_table)
  low, high = pack_codes(best_codes.reshape(rows, channels), 3)
  flat_table = best_table.reshape(rows, -1)
  if flat_table.shape[1] % 8:
    raise ValueError("W3 stage-3 selector count must be divisible by eight.")
  micro = torch.zeros((rows, flat_table.shape[1] // 8), dtype=torch.uint8, device=residual.device)
  for index in range(8):
    micro |= flat_table[..., index::8].to(torch.uint8) << index
  flat_scales = swizzle_fp4_scales(group_scale_fp8.squeeze(-1).view(torch.float8_e4m3fn))
  coarse = channel_scale.reshape(-1).to(torch.bfloat16)
  return low, high, flat_scales, coarse, micro


def dequantize_packed_3stage(packed: torch.Tensor,
                             scale: torch.Tensor,
                             bits: int,
                             inner: torch.Tensor,
                             high: torch.Tensor | None = None,
                             inner_group: int = 4) -> torch.Tensor:
  """Diagnostic FP32 reconstruction for a three-stage W1/W2/W3 residual."""
  if bits not in (1, 2, 3):
    raise ValueError(f"Three-stage dequantization supports W1/W2/W3, got bits={bits}.")
  if bits == 3:
    if inner_group != 4:
      raise ValueError("W3 stage 3 uses a fixed per-8 selector; inner_group must be 4.")
    codes = unpack_codes(packed, 3, high).long()
    table_bits = torch.stack([(inner >> index) & 1 for index in range(8)], dim=-1).flatten(-2)
    pidx = table_bits.repeat_interleave(_PACKED_A4_W3_STAGE3_GROUP, dim=-1)
    if pidx.shape != codes.shape:
      raise ValueError(
        f"W3 selector shape implies {pidx.shape[1]} weights, expected {codes.shape[1]}.")
    table = torch.tensor(
      [_E2M1_VALUES[nibble] for row in _PACKED_A4_W3_STAGE3_NIBBLES for nibble in row],
      dtype=torch.float32,
      device=packed.device)
    magnitude = table[pidx * 4 + (codes & 3)]
    sign = torch.where((codes >> 2) & 1, -1.0, 1.0)
    values = magnitude * sign
  else:
    if inner_group not in (2, 4):
      raise ValueError(f"inner_group must be 2 or 4, got {inner_group}.")
    _validate_inner_scales(inner, bits)
    codes = unpack_codes(packed, bits, high).long()
    pidx = torch.stack([(inner >> (2 * index)) & 3 for index in range(4)],
                       dim=-1).flatten(-2).long()
    if pidx.shape[-1] != codes.shape[-1] // inner_group:
      raise ValueError(f"inner scale shape implies {pidx.shape[-1] * inner_group} weights, "
                       f"expected {codes.shape[-1]}.")
    pidx = pidx.repeat_interleave(inner_group, dim=-1)
    if pidx.shape != codes.shape:
      raise ValueError(
        f"inner scale shape implies {pidx.shape[1]} weights, expected {codes.shape[1]}.")
    table = torch.tensor(_PACKED_A4_3STAGE_NIBBLES[bits], dtype=torch.long, device=packed.device)
    nibbles = table[pidx, codes]
    values = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)[nibbles]
  groups = values.shape[-1] // 16
  values = values.view(*values.shape[:-1], groups, 16)
  return (values * scale.float().unsqueeze(-1)).flatten(-2)


def _packed_expand_stream(device: torch.device) -> torch.cuda.Stream:
  """Return the per-device side stream used to overlap expansion with activation production."""
  return _packed_expand_stream_cached(device.type, device.index)


@functools.lru_cache(maxsize=16)
def _packed_expand_stream_cached(device_type: str, device_index: int | None) -> torch.cuda.Stream:
  return torch.cuda.Stream(device=torch.device(device_type, device_index))


# Standard SVDQ algorithm implementation. This is the most complete runtime path, including
# fused MLP and native/CuTe/FlashInfer backends.
class SVDQW4A4Linear(nn.Module):
  """Standard SVDQ W4A4 runtime with the most complete feature and backend support."""

  def __init__(
    self,
    in_features: int,
    out_features: int,
    rank: int = 32,
    bias: bool = True,
    precision: str = "int4",
    act_unsigned: bool = False,
    runtime_kernel: str | None = None,
    lora_layout: str | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
  ) -> None:
    """Initialize the packed W4A4 runtime module."""
    super().__init__()
    if device is None:
      device = torch.device("cpu")
    if rank < 0:
      raise ValueError(f"rank must be non-negative, got {rank}.")
    if runtime_kernel is not None and runtime_kernel not in _SVDQ_RUNTIME_KERNELS:
      raise ValueError(f"runtime_kernel must be one of {_SVDQ_RUNTIME_KERNELS} or None; "
                       f"got {runtime_kernel!r}.")
    resolved_runtime_kernel = runtime_kernel or "native"
    is_flashinfer = resolved_runtime_kernel.startswith("flashinfer")
    if is_flashinfer:
      from ...kernels.flashinfer import chain_for_runtime
      from ...kernels.flashinfer import check_chain_support
      from ...kernels.flashinfer import resolve_runtime
      resolved_runtime_kernel = resolve_runtime(resolved_runtime_kernel)
      check_chain_support(chain_for_runtime(resolved_runtime_kernel), rank)
    if (resolved_runtime_kernel == "cute" or is_flashinfer) and precision != "nvfp4":
      raise ValueError(f"runtime_kernel={resolved_runtime_kernel!r} is only supported for "
                       "precision='nvfp4'.")
    if (resolved_runtime_kernel == "cute" or is_flashinfer) and torch_dtype != torch.bfloat16:
      raise ValueError(f"runtime_kernel={resolved_runtime_kernel!r} currently requires "
                       "torch_dtype=torch.bfloat16.")
    if is_flashinfer and (rank == 0 or rank % _FLASHINFER_LORA_RANK_GRANULARITY != 0):
      raise ValueError(f"FlashInfer requires rank > 0 and a multiple of "
                       f"{_FLASHINFER_LORA_RANK_GRANULARITY}.")
    if lora_layout is not None and lora_layout not in {"native", "row_major"}:
      raise ValueError("lora_layout must be 'native', 'row_major', or None.")
    resolved_lora_layout = lora_layout
    if resolved_lora_layout is None:
      resolved_lora_layout = "row_major" if resolved_runtime_kernel == "cute" else "native"
    if resolved_lora_layout == "row_major" and resolved_runtime_kernel != "cute":
      raise ValueError("lora_layout='row_major' is only supported with runtime_kernel='cute'; "
                       "it selects the CuTe producer's row-major BF16 D.")
    if precision == "nvfp4":
      self.group_size = 16
    elif precision == "int4":
      self.group_size = 64
    else:
      raise ValueError(f"Invalid precision: {precision}")
    self.in_features = in_features
    self.out_features = out_features
    self.rank = rank
    self.precision = precision
    self.torch_dtype = torch_dtype
    self.runtime_kernel = resolved_runtime_kernel
    self.lora_layout = resolved_lora_layout
    self._cute_pack_ready = False
    self._cute_pack_version = 1
    self._cute_qweight = None
    self._cute_wscales = None
    self._cute_proj_up = None
    self._cute_proj_down = None
    self._cute_smooth = None
    self._cute_bias = None
    self._cute_wcscales = None
    self._flashinfer_pack_ready = False
    self._fi_qweight = None
    self._fi_w_sf = None
    self._fi_proj_up = None
    self._fi_proj_down = None
    self._fi_bias = None
    self._fi_pre_quant_scale = None
    padded_in = ((in_features + 127) // 128) * 128
    padded_out = ((out_features + 127) // 128) * 128
    self._padded_in_features = padded_in
    self._padded_out_features = padded_out
    self._needs_k_pad = padded_in != in_features
    self._needs_n_strip = padded_out != out_features
    if in_features % 2 != 0:
      raise ValueError(f"in_features must be divisible by 2, got {in_features}.")
    if padded_in % self.group_size != 0:
      raise ValueError(f"Padded in_features must be divisible by {self.group_size}.")
    self.qweight = nn.Parameter(torch.empty(padded_out,
                                            padded_in // 2,
                                            dtype=torch.int8,
                                            device=device),
                                requires_grad=False)
    self.bias = nn.Parameter(torch.empty(padded_out, dtype=torch_dtype, device=device),
                             requires_grad=True) if bias else None
    self.wscales = nn.Parameter(torch.empty(
      padded_in // self.group_size,
      padded_out,
      dtype=torch_dtype if precision == "int4" else torch.float8_e4m3fn,
      device=device),
                                requires_grad=False)
    self.smooth_factor = nn.Parameter(torch.empty(padded_in, dtype=torch_dtype, device=device),
                                      requires_grad=False)
    self.smooth_factor_orig = nn.Parameter(torch.empty(padded_in, dtype=torch_dtype, device=device),
                                           requires_grad=False)
    self.proj_down = nn.Parameter(torch.empty(padded_in, rank, dtype=torch_dtype, device=device))
    self.proj_up = nn.Parameter(torch.empty(padded_out, rank, dtype=torch_dtype, device=device))
    if precision == "nvfp4":
      self.wcscales = nn.Parameter(torch.ones(padded_out, dtype=torch_dtype, device=device),
                                   requires_grad=False)
      self.wtscale = 1.0
    else:
      self.wtscale = None
      self.wcscales = None
    self.act_unsigned = act_unsigned

  @classmethod
  def from_linear(cls, linear: nn.Linear, **kwargs) -> "SVDQW4A4Linear":
    """Allocate an uninitialized W4A4 shell matching a float Linear."""
    in_features = kwargs.pop("in_features", linear.in_features)
    torch_dtype = kwargs.pop("torch_dtype", linear.weight.dtype)
    device = kwargs.pop("device", linear.weight.device)
    return cls(in_features=in_features,
               out_features=linear.out_features,
               bias=linear.bias is not None,
               torch_dtype=torch_dtype,
               device=device,
               **kwargs)

  def forward(self, x: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
    """Quantize activations, run W4A4 GEMM, and restore the input rank."""
    return self._forward_plain(x, output)

  def _forward_plain(self,
                     x: torch.Tensor,
                     output: torch.Tensor | None = None,
                     *,
                     include_bias: bool = True) -> torch.Tensor:
    """Run forward on a plain local tensor."""
    if x.ndim < 2:
      raise ValueError(f"input must have shape [..., in_features], got {tuple(x.shape)}.")
    *leading_shape, channels = x.shape
    token_count = 1
    for extent in leading_shape:
      token_count *= extent
    x = x.reshape(token_count, channels)
    if self._needs_k_pad:
      x = F.pad(x, (0, self._padded_in_features - self.in_features))
    if self.runtime_kernel.startswith("flashinfer"):
      use_direct_output = False
      padded_output = self._flashinfer_gemm(x)
    else:
      quantized_x, ascales, lora_act_out = self.quantize(x)
      use_direct_output = output is not None and output.shape == (quantized_x.shape[0],
                                                                  self._padded_out_features)
      direct_output = output if use_direct_output else None
      if include_bias:
        padded_output = self.forward_quant(quantized_x, ascales, lora_act_out, direct_output)
      else:
        padded_output = self.forward_quant(quantized_x,
                                           ascales,
                                           lora_act_out,
                                           direct_output,
                                           include_bias=False)
    logical_output = padded_output[:token_count]
    if self._needs_n_strip:
      logical_output = logical_output[:, :self.out_features]
    if output is not None and not use_direct_output:
      expected_shape = (*leading_shape, self.out_features)
      if output.shape != expected_shape:
        raise ValueError(f"output must have shape {expected_shape}, got {tuple(output.shape)}.")
      reshaped_output = output.reshape(token_count, self.out_features)
      reshaped_output.copy_(logical_output)
      logical_output = reshaped_output
    return logical_output.reshape(*leading_shape, self.out_features)

  def quantize(self,
               x: torch.Tensor,
               pad_size: int = 256,
               fuse_glu: bool = False,
               gate: torch.Tensor | None = None,
               gate_act: str = "silu",
               gate_first: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize activations and compute the low-rank down projection."""
    if self.runtime_kernel.startswith("flashinfer"):
      raise RuntimeError("FlashInfer owns the full quantization/GEMM chain; call forward instead.")
    if self.lora_layout == "row_major":
      if not self._cute_pack_ready:
        self._prepare_cute_pack()
      return svdq_quantize_w4a4(input=x,
                                lora_down=self._cute_proj_down if self.rank > 0 else None,
                                smooth=self._cute_smooth,
                                gate=gate,
                                fuse_glu=fuse_glu,
                                lora_layout="row_major",
                                fp4=True,
                                pad_size=pad_size,
                                gate_act=gate_act,
                                gate_first=gate_first)
    return svdq_quantize_w4a4(input=x,
                              lora_down=self.proj_down,
                              smooth=self.smooth_factor,
                              fuse_glu=fuse_glu,
                              gate=gate,
                              lora_layout="native",
                              fp4=self.precision == "nvfp4",
                              pad_size=pad_size,
                              gate_act=gate_act,
                              gate_first=gate_first)

  def _load_from_state_dict(self, *args, **kwargs) -> None:
    super()._load_from_state_dict(*args, **kwargs)
    self._cute_pack_ready = False
    self._flashinfer_pack_ready = False
    if self.runtime_kernel == "cute":
      self._prepare_cute_pack()
    elif self.runtime_kernel.startswith("flashinfer"):
      self._prepare_flashinfer_pack()

  def _apply(self, fn, *args, **kwargs):
    """Rebuild cached packs after device or dtype conversion."""
    rebuild_cute = self._cute_pack_ready
    rebuild_flashinfer = self._flashinfer_pack_ready
    self._cute_pack_ready = False
    self._flashinfer_pack_ready = False
    module = super()._apply(fn, *args, **kwargs)
    if rebuild_cute and self.runtime_kernel == "cute":
      self._prepare_cute_pack()
    elif rebuild_flashinfer and self.runtime_kernel.startswith("flashinfer"):
      self._prepare_flashinfer_pack()
    return module

  def _prepare_cute_pack(self) -> None:
    """Build non-serialized CuTe tensors from the native checkpoint pack."""
    if self._cute_pack_ready:
      return
    from .packing import convert_svdq_nvfp4_pack_to_cute
    (self._cute_qweight, self._cute_wscales, self._cute_proj_up, self._cute_proj_down,
     self._cute_bias, self._cute_wcscales,
     self._cute_smooth) = convert_svdq_nvfp4_pack_to_cute(self.qweight, self.wscales, self.proj_up,
                                                          self.proj_down, self.bias, self.wcscales,
                                                          self.smooth_factor)
    self._cute_pack_ready = True

  def fused_gemm_args(self) -> dict[str, object]:
    """Return packed GEMM arguments matching this layer's runtime and D layout."""
    params: dict[str, object] = {
      "runtime": self.runtime_kernel,
      "lora_layout": self.lora_layout,
      "fp4": self.precision == "nvfp4",
      "alpha": 1.0 if self.wtscale is None else self.wtscale,
      "bias": self.bias,
      "lora_down": self.proj_down if self.rank > 0 else None,
      "smooth": self.smooth_factor,
      "wgt": self.qweight,
      "wscales": self.wscales,
      "lora_up": self.proj_up,
      "wcscales": self.wcscales,
    }
    if self.runtime_kernel == "cute":
      self._prepare_cute_pack()
      params.update({
        "wgt": self._cute_qweight,
        "wscales": self._cute_wscales,
        "lora_up": self._cute_proj_up,
        "bias": self._cute_bias,
        "wcscales": self._cute_wcscales,
        "lora_down": self._cute_proj_down if self.rank > 0 else None,
        "smooth": self._cute_smooth,
      })
    elif self.runtime_kernel != "native":
      raise RuntimeError("Fused MLP passes require native or cute runtime.")
    return params

  def _prepare_flashinfer_pack(self, force: bool = False) -> None:
    """Derive non-serialized FlashInfer tensors from the native checkpoint pack."""
    if self._flashinfer_pack_ready and not force:
      return
    from .packing import convert_svdq_nvfp4_pack_to_flashinfer
    (self._fi_qweight, self._fi_w_sf, self._fi_proj_up, self._fi_proj_down, self._fi_bias,
     self._fi_pre_quant_scale) = convert_svdq_nvfp4_pack_to_flashinfer(
       self.qweight, self.wscales, self.proj_up, self.proj_down, self.bias, self.wcscales,
       self.smooth_factor)
    self._flashinfer_pack_ready = True

  @torch.compiler.disable
  def _flashinfer_gemm(self, x: torch.Tensor) -> torch.Tensor:
    """Run FlashInfer's fused SVDQuant chain."""
    from ...kernels.flashinfer import flashinfer_svdquant_linear
    if not self._flashinfer_pack_ready or self._fi_qweight.device != x.device:
      self._prepare_flashinfer_pack(force=True)
    return flashinfer_svdquant_linear(x,
                                      weight_fp4=self._fi_qweight,
                                      weight_sf=self._fi_w_sf,
                                      l2t_smoothed=self._fi_proj_down,
                                      l1_weight=self._fi_proj_up,
                                      pre_quant_scale=self._fi_pre_quant_scale,
                                      bias=self._fi_bias,
                                      runtime_kernel=self.runtime_kernel)

  def forward_quant(
    self,
    quantized_x: torch.Tensor,
    ascales: torch.Tensor,
    lora_act: torch.Tensor,
    output: torch.Tensor | None = None,
    *,
    include_bias: bool = True,
  ) -> torch.Tensor:
    """Run packed GEMM from pre-quantized activation tensors."""
    if self.runtime_kernel.startswith("flashinfer"):
      raise RuntimeError("FlashInfer owns the full chain; call forward instead.")
    gemm_bias = self.bias if include_bias else None
    if self.runtime_kernel == "cute":
      if not self._cute_pack_ready:
        raise RuntimeError("The CuTe weight pack is not built.")
      use_large_k = (self.lora_layout == "row_major" and self.bias is not None
                     and self.wcscales is not None and quantized_x.shape[0] >= 4096
                     and self._padded_out_features <= 4096 and self._padded_in_features >= 8192)
      result = svdq_gemm_w4a4(
        act=quantized_x,
        wgt=self.qweight if use_large_k else self._cute_qweight,
        ascales=ascales,
        wscales=self.wscales if use_large_k else self._cute_wscales,
        lora_act_in=lora_act if self.rank > 0 else None,
        lora_up=(self.proj_up if use_large_k else self._cute_proj_up) if self.rank > 0 else None,
        bias=gemm_bias if use_large_k else (None if gemm_bias is None else self._cute_bias),
        wcscales=self.wcscales if use_large_k else self._cute_wcscales,
        runtime="cute",
        lora_layout=self.lora_layout,
        fp4=True,
        alpha=self.wtscale)
      if output is not None:
        output.copy_(result)
        return output
      return result
    if self.lora_layout != "native":
      raise RuntimeError("Native runtime requires native D layout.")
    result = svdq_gemm_w4a4(act=quantized_x,
                            wgt=self.qweight,
                            ascales=ascales,
                            wscales=self.wscales,
                            bias=gemm_bias,
                            runtime="native",
                            lora_layout="native",
                            fp4=self.precision == "nvfp4",
                            alpha=self.wtscale,
                            wcscales=self.wcscales,
                            act_unsigned=self.act_unsigned,
                            output_dtype=output.dtype if output is not None else self.proj_up.dtype,
                            lora_act_in=lora_act if self.rank > 0 else None,
                            lora_up=self.proj_up if self.rank > 0 else None)
    if output is not None:
      output.copy_(result)
      return output
    return result

  def __repr__(self) -> str:
    extra = ""
    if self._needs_k_pad or self._needs_n_strip:
      extra = (f", padded_in={self._padded_in_features}"
               f", padded_out={self._padded_out_features}")
    return (f"SVDQW4A4Linear(in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, precision={self.precision}, act_unsigned={self.act_unsigned}, "
            f"runtime_kernel={self.runtime_kernel}, lora_layout={self.lora_layout}{extra})")


# Specialized low-bit storage implementation. W1/W2/W3 codes are expanded to E2M1 on chip; the
# actual computation still uses the standard W4A4 FP4 block-scaled MMA, not an FP1/FP2/FP3 MMA.
class SVDQWNA4Linear(nn.Module):
  """Specialized W1/W2/W3 storage runtime whose computation remains W4A4 FP4 block-scaled MMA.

  W1/W2 default to three stages because their 2/4-level signed codebooks need the local exponent
  refinement for usable precision. W3's 3-bit codebook has eight signed levels and is accurate
  enough on its own, so W3 keeps the two-stage default to avoid the extra selector bits.
  """

  _cache_dit_immutable_state = frozenset({
    "qweight",
    "qweight_hi",
    "wmicroscales",
    "wscales",
    "wcscales",
    "smooth_factor",
    "proj_down",
    "proj_up",
  })

  def __init__(self,
               in_features: int,
               out_features: int,
               bits: int,
               rank: int = 32,
               bias: bool = True,
               torch_dtype: torch.dtype = torch.bfloat16,
               device: str | torch.device | None = None,
               stages: int | None = None,
               inner_group: int = 4) -> None:
    super().__init__()
    if bits not in (1, 2, 3):
      raise ValueError(f"bits must be 1, 2 or 3, got {bits}.")
    if stages is None:
      # W1/W2 need stage 3 for usable precision; W3's 3-bit codebook is already
      # accurate enough, so it keeps stage 2 to avoid the extra selector bits.
      stages = 3 if bits in (1, 2) else 2
    if stages not in (2, 3):
      raise ValueError(f"Packed A4 stages must be 2 or 3, got {stages}.")
    if inner_group not in (2, 4):
      raise ValueError(f"inner_group must be 2 or 4, got {inner_group}.")
    if inner_group == 2 and (bits == 3 or stages != 3):
      raise ValueError("inner_group=2 is only supported for three-stage W1A4/W2A4.")
    allowed_ranks = _SVDQ_PACKED_A4_RANKS[f"w{bits}a4"]
    if rank not in allowed_ranks:
      raise ValueError(f"W{bits}A4 rank must be one of {allowed_ranks}, got {rank}.")
    if torch_dtype != torch.bfloat16:
      raise ValueError("Packed SVDQ formats currently require BF16.")
    self.in_features = in_features
    self.out_features = out_features
    self.bits = bits
    self.stages = stages
    self.inner_group = inner_group
    self.rank = rank
    self.quantized_in_features = _pad(in_features, 128)
    self.quantized_out_features = _pad(out_features, 256)
    kp, np_ = self.quantized_in_features, self.quantized_out_features
    if bits == 1:
      shape = (np_, kp // 8)
    elif bits == 2:
      shape = (np_, kp // 4)
    else:
      shape = (np_, kp // 4)
    self.register_buffer("qweight", torch.zeros(shape, dtype=torch.uint8, device=device))
    if bits == 3:
      self.register_buffer("qweight_hi",
                           torch.zeros((np_, kp // 8), dtype=torch.uint8, device=device))
    else:
      self.register_buffer("qweight_hi", None)
    if stages == 3:
      micro_shape = (np_, kp // 64) if bits == 3 else (np_, kp // (4 * inner_group))
      self.register_buffer("wmicroscales", torch.zeros(micro_shape,
                                                       dtype=torch.uint8,
                                                       device=device))
    else:
      self.register_buffer("wmicroscales", None)
    # The flat 128x4 SF buffer pads each 4-group atom to 512 B per 128 rows.
    groups = kp // 16
    sf_bytes = (np_ // 128) * ((groups + 3) // 4) * 512
    self.register_buffer("wscales", torch.zeros(sf_bytes, dtype=torch.uint8, device=device))
    self.register_buffer("wcscales", torch.ones(np_, dtype=torch.bfloat16, device=device))
    self.register_buffer("smooth_factor", torch.ones(kp, dtype=torch.bfloat16, device=device))
    self.register_buffer("proj_down", torch.zeros((kp, rank), dtype=torch.bfloat16, device=device))
    self.register_buffer("proj_up", torch.zeros((np_, rank), dtype=torch.bfloat16, device=device))
    self.bias = nn.Parameter(torch.zeros(np_, dtype=torch.bfloat16, device=device),
                             requires_grad=False) if bias else None

  @classmethod
  def from_linear(cls, linear: nn.Linear, rank: int = 32, **kwargs) -> "SVDQWNA4Linear":
    bits = kwargs.pop("bits")
    return _quantize_linear(linear, bits, rank=rank, **kwargs)

  def dequantize_weight(self) -> torch.Tensor:
    """Diagnostic FP32 reconstruction of the logical weight."""
    n, k = self.out_features, self.in_features
    kp = self.quantized_in_features
    # Undo the 128x4 SF swizzle with the shared helper.
    from .packing import unswizzle_fp4_scales
    flat = self.wscales.view(torch.uint8).reshape(-1)
    scales = unswizzle_fp4_scales(flat, self.quantized_out_features,
                                  kp // 16).float().view(self.quantized_out_features, -1)
    high = self.qweight_hi
    if self.stages == 3:
      values = dequantize_packed_3stage(self.qweight,
                                        scales,
                                        self.bits,
                                        self.wmicroscales,
                                        high=high,
                                        inner_group=self.inner_group)
    else:
      values = dequantize_packed(self.qweight, scales, self.bits, high)
    values = values * self.wcscales.float().unsqueeze(1)
    values = values[:n, :k] / self.smooth_factor[:k].float().unsqueeze(0)
    if self.rank:
      values = values + self.proj_up[:n].float() @ self.proj_down[:k].float().t()
    return values

  def forward(self, x: torch.Tensor, *, include_bias: bool = True) -> torch.Tensor:
    shape = x.shape
    rows = x.numel() // shape[-1]
    if rows == 0:
      return x.new_empty((*shape[:-1], self.out_features))
    flat = x.reshape(rows, shape[-1])
    if flat.shape[1] != self.quantized_in_features:
      flat = torch.nn.functional.pad(flat, (0, self.quantized_in_features - flat.shape[1]))
    flat = flat.contiguous()
    if not flat.is_cuda:
      raise ValueError("Packed W1/W2/W3 forward requires CUDA input on sm120+; "
                       "quantize_device='cpu' only controls offline quantization.")
    # Expansion only depends on the persistent weight, not the activation. Run it on a side stream
    # so its HBM traffic overlaps the activation producer. This keeps a single transient workspace
    # while hiding its latency instead of adding it to the critical path.
    current = torch.cuda.current_stream(flat.device)
    expand_stream = _packed_expand_stream(flat.device)
    expand_stream.wait_stream(current)
    with torch.cuda.stream(expand_stream):
      expanded = expand_wna4(self.qweight,
                             self.qweight_hi,
                             self.bits,
                             wgt_micro=self.wmicroscales if self.stages == 3 else None,
                             inner_group=self.inner_group)
    qact, ascales, lora_act = svdq_quantize_w4a4(input=flat,
                                                 lora_down=self.proj_down if self.rank else None,
                                                 smooth=self.smooth_factor,
                                                 lora_layout="row_major",
                                                 fp4=True,
                                                 pad_size=256)
    current.wait_stream(expand_stream)
    expanded.record_stream(current)
    out = svdq_gemm_w4a4(qact,
                         expanded,
                         ascales,
                         self.wscales.view(torch.float8_e4m3fn),
                         lora_act_in=lora_act if self.rank else None,
                         lora_up=self.proj_up if self.rank else None,
                         bias=self.bias if include_bias else None,
                         wcscales=self.wcscales,
                         lora_layout="row_major",
                         runtime="cute")
    return out[:rows, :self.out_features].reshape(*shape[:-1], self.out_features)

  def _load_from_state_dict(self, *args, **kwargs) -> None:
    super()._load_from_state_dict(*args, **kwargs)
    if self.stages == 3 and self.bits in (1, 2):
      _validate_inner_scales(self.wmicroscales, self.bits)


def _quantize_linear(linear: nn.Linear,
                     bits: int,
                     rank: int = 32,
                     smooth_factor: torch.Tensor | None = None,
                     alpha: float = 0.5,
                     torch_dtype: torch.dtype = torch.bfloat16,
                     device: str | torch.device | None = None,
                     calibrate_precision: str = "low",
                     stages: int | None = None,
                     inner_group: int = 4,
                     linear_cls: type[SVDQWNA4Linear] | None = None) -> SVDQWNA4Linear:
  """Quantize one linear into packed W1/W2/W3 and instantiate `linear_cls` for it.

  :param linear: Source floating-point linear layer.
  :param bits: Stored bits per weight, 1, 2 or 3.
  :param rank: Low-rank residual rank from the family rank table.
  :param smooth_factor: Optional resolved per-input-channel smooth vector.
  :param alpha: Weight-only smooth exponent used when `smooth_factor` is ``None``.
  :param torch_dtype: Dtype of the packed module's floating-point tensors.
  :param device: Target device for the packed module.
  :param calibrate_precision: Precision policy for the low-rank decomposition.
  :param stages: Weight scale stages, 2 or 3.
  :param inner_group: K elements sharing one three-stage exponent, 2 or 4.
  :param linear_cls: Optional runtime module class that accepts `bits` (used by legacy
    tensor-parallel shard classes); defaults to the family class for `bits`.
  :returns: The packed `SVDQWNA4Linear` instance.
  """
  from .quantizer import _compute_weight_only_smooth_scale
  if stages is None:
    # W1/W2 require the third stage for usable precision; W3 is accurate enough at stage 2.
    stages = 3 if bits in (1, 2) else 2
  if inner_group not in (2, 4):
    raise ValueError(f"inner_group must be 2 or 4, got {inner_group}.")
  if inner_group == 2 and (bits == 3 or stages != 3):
    raise ValueError("inner_group=2 is only supported for three-stage W1A4/W2A4.")
  device = torch.device(device or linear.weight.device)
  if linear_cls is None:
    module_type = {1: SVDQW1A4Linear, 2: SVDQW2A4Linear, 3: SVDQW3A4Linear}[bits]
    module = module_type(linear.in_features,
                         linear.out_features,
                         rank=rank,
                         bias=linear.bias is not None,
                         torch_dtype=torch_dtype,
                         device=device,
                         stages=stages,
                         inner_group=inner_group)
  else:
    module = linear_cls(linear.in_features,
                        linear.out_features,
                        bits=bits,
                        rank=rank,
                        bias=linear.bias is not None,
                        torch_dtype=torch_dtype,
                        device=device,
                        stages=stages,
                        inner_group=inner_group)
  weight = linear.weight.detach().to(device=device, dtype=torch.float32)
  if smooth_factor is None:
    smooth = _compute_weight_only_smooth_scale(weight.abs().amax(dim=0),
                                               alpha=alpha,
                                               math_dtype=torch.float32,
                                               output_dtype=torch.float32)
  else:
    smooth = smooth_factor.to(device=device, dtype=torch.float32)
  down, up, residual = decompose_lowrank_residual(weight * smooth.unsqueeze(0),
                                                  rank,
                                                  output_dtype=torch.float32,
                                                  svd_precision=calibrate_precision)
  n, k = weight.shape
  kp, np_ = module.quantized_in_features, module.quantized_out_features
  # Pad before the 128x4 scale swizzle. The SF offset depends on the padded K group count, so a
  # logical-shape swizzle followed by a buffer assignment is incorrect for ragged N/K.
  residual = torch.nn.functional.pad(residual, (0, kp - k, 0, np_ - n))
  if stages == 3:
    if bits == 3:
      packed, packed_high, scales, coarse, micro = quantize_residual_w3_stage3(residual)
      module.qweight.copy_(packed)
      module.qweight_hi.copy_(packed_high)
    else:
      packed, scales, coarse, micro = quantize_residual_3stage(residual, bits, inner_group)
      module.qweight.copy_(packed)
    module.wmicroscales.copy_(micro)
  else:
    packed, scales, coarse = quantize_residual(residual, bits)
    if bits == 3:
      low, high = packed
      module.qweight.copy_(low)
      module.qweight_hi.copy_(high)
    else:
      module.qweight.copy_(packed)
  module.wscales.copy_(scales.view(torch.uint8))
  module.wcscales.copy_(coarse)
  module.smooth_factor[:k] = smooth.to(torch_dtype)
  if rank:
    # The W4A4 producer consumes D @ proj_down with [K,R]; `decompose_lowrank_residual` returns
    # the transpose [R,K].
    module.proj_down[:k] = (down.double() / smooth.double().unsqueeze(0)).t().to(torch_dtype)
    module.proj_up[:n] = up.to(torch_dtype)
  if module.bias is not None:
    module.bias.zero_()
    module.bias[:n] = linear.bias.detach().to(device=device, dtype=torch_dtype)
  return module


class SVDQW1A4Linear(SVDQWNA4Linear):
  """Experimental one-bit sign-only SVDQ format."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, bits=1, **kwargs)


class SVDQW2A4Linear(SVDQWNA4Linear):
  """Two-bit SVDQ format for minimum persistent weight memory."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, bits=2, **kwargs)


class SVDQW3A4Linear(SVDQWNA4Linear):
  """Three-bit SVDQ format with a magnitude and sign plane."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, bits=3, **kwargs)


def _quantize_svdq_wNa4(
  linear: nn.Linear,
  bits: int,
  representative_activations=None,
  *,
  rank: int = 32,
  alpha: float = 0.5,
  smooth_strategy: str = "identity",
  torch_dtype: torch.dtype | None = None,
  device: str | torch.device | None = None,
  calibrate_precision: str = "low",
  stages: int | None = None,
  inner_group: int = 4,
  linear_cls: type[SVDQWNA4Linear] | None = None,
  colwise_tp_group=None,
  precomputed_weight_span: torch.Tensor | None = None,
) -> SVDQWNA4Linear:
  """Quantize one Linear into packed W1/W2/W3, with DQ or activation-calibrated PTQ.

  :param linear: Source floating-point linear layer.
  :param bits: Stored bits per weight, 1, 2 or 3.
  :param representative_activations: Optional calibration tensor(s) for the activation strategy.
  :param rank: Low-rank correction rank from the family rank table.
  :param alpha: SmoothQuant interpolation factor.
  :param smooth_strategy: `"activation"`, `"identity"`, `"weight"` or `"weight_inv"`.
  :param torch_dtype: Dtype of the packed module's floating-point tensors.
  :param device: Target device for the packed module.
  :param calibrate_precision: Precision policy for the low-rank decomposition.
  :param stages: Weight scale stages. ``None`` selects the production default:
    three stages for W1/W2, because their 2/4-level codebooks need the extra
    local exponent for usable precision, and two stages for W3, whose 3-bit
    codebook already provides eight signed levels and is accurate enough. W3
    also accepts ``3`` to opt into the per-8 one-bit table selector.
  :param inner_group: W1/W2 K elements sharing one three-stage exponent, 2 or
    4. W3 ignores it and uses a fixed per-8 selector.
  :param linear_cls: Optional runtime module class that accepts `bits` (used by legacy
    tensor-parallel shard classes); defaults to the family class for `bits`.
  :param colwise_tp_group: Optional colwise TP process group used to MAX-reduce the weight span
    so every rank derives the same smooth factor.
  :param precomputed_weight_span: Optional already-reduced weight span that replaces the local
    span computation and its collective.
  :returns: The packed `SVDQWNA4Linear` instance.
  """
  from .quantizer import _compute_weight_only_smooth_scale
  from .quantizer import compute_smooth_scale
  if not isinstance(linear, nn.Linear):
    raise TypeError(f"Expected nn.Linear, got {type(linear)}.")
  if type(linear.weight).__name__ == "DTensor":
    raise NotImplementedError("Packed W1/W2/W3 quantization does not support DTensor/TP weights.")
  if linear.weight.dtype != torch.bfloat16:
    raise ValueError(f"Packed W1/W2/W3 requires BF16 source weights, got {linear.weight.dtype}.")
  device = torch.device(device or linear.weight.device)
  torch_dtype = torch.bfloat16 if torch_dtype is None else torch_dtype
  k = linear.in_features

  def resolve_weight_span() -> torch.Tensor:
    if precomputed_weight_span is not None:
      return precomputed_weight_span.to(device=device, dtype=torch.float32)
    return compute_local_weight_span(linear.weight,
                                     precision=f"w{bits}a4",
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
    raise ValueError(f"Unsupported packed SVDQ smooth strategy: {smooth_strategy!r}.")
  return _quantize_linear(linear,
                          bits,
                          rank=rank,
                          smooth_factor=smooth,
                          torch_dtype=torch_dtype,
                          device=device,
                          calibrate_precision=calibrate_precision,
                          stages=stages,
                          inner_group=inner_group,
                          linear_cls=linear_cls)


def _quantize_svdq_w1a4(linear, representative_activations=None, **kwargs):
  return _quantize_svdq_wNa4(linear, 1, representative_activations, **kwargs)


def _quantize_svdq_w2a4(linear, representative_activations=None, **kwargs):
  return _quantize_svdq_wNa4(linear, 2, representative_activations, **kwargs)


def _quantize_svdq_w3a4(linear, representative_activations=None, **kwargs):
  return _quantize_svdq_wNa4(linear, 3, representative_activations, **kwargs)


def _quantize_svdq_w4a4(module: nn.Module, quantize_config: QuantizeConfig) -> nn.Module:
  """Run the W4A4 module flow, selecting DQ or PTQ from ``quantize_config``.

  :param module: Root module containing the float `nn.Linear` layers to quantize.
  :param quantize_config: SVDQ `QuantizeConfig` describing mode, scope and serialization.
  :returns: The module with eligible layers replaced by `SVDQW4A4Linear` instances.
  """
  from ...utils import check_quantized
  from ..observers import QuantizeObserver
  from .ptq import SVDQFewShotRuntimeController
  from .ptq import SVDQPTQCalibrator
  from .ptq import SVDQPTQContext
  from .ptq import _attach_quantization_metadata
  from .ptq import _build_quant_config_snapshot
  from .ptq import _call_with_supported_kwargs
  from .ptq import _log_quantize_summary
  from .ptq import _maybe_collect_svdq_garbage
  from .ptq import _quantize_context_layers
  from .ptq import _resolve_svdq_quantize_device
  from .ptq import _save_quant_config_snapshot
  from .ptq import _save_quantized_module

  if not isinstance(module, nn.Module):
    raise TypeError(f"Expected nn.Module, got {type(module)}.")
  if not quantize_config.is_svdq():
    raise ValueError(f"_quantize_svdq_w4a4 only supports SVDQ types, got "
                     f"{quantize_config.quant_type}.")
  is_dq = quantize_config.is_svdq_dq()
  if check_quantized(module):
    logger.warning("Module %s is already quantized, skipping SVDQ W4A4 quantization.",
                   module.__class__.__name__)
    return module
  if is_dq and getattr(module, "_svdq_pending_quantization", False):
    logger.warning(
      "Module %s already has pending SVDQuant few-shot quantization, skipping re-arming.",
      module.__class__.__name__)
    return module

  context = SVDQPTQContext.from_config(module, quantize_config)
  quantize_device = _resolve_svdq_quantize_device(module, context.svdq_kwargs)
  if is_dq and quantize_config.is_svdq_dq_few_shot():
    from .ptq import _validate_few_shot_dtensor_tp
    _validate_few_shot_dtensor_tp(module, quantize_config, context.candidate_layer_names)
    controller = SVDQFewShotRuntimeController(
      context=context,
      quantize_device=quantize_device,
      serialize_to=quantize_config.serialize_to,
    )
    return controller.arm()

  observer = QuantizeObserver(getattr(quantize_config, "observer", None))
  observer_refs = observer.capture_references(module)
  was_training = module.training
  calibrator = None
  activation_spans = None
  observed_layer_names = None

  sidecar_ptq = False
  if not is_dq:
    spans_path = context.svdq_kwargs.get("calibration_spans_path")
    if spans_path is not None:
      from .calibration_spans import resolve_svdq_sidecar_spans
      # A sidecar replaces the calibration callback: the spans were observed in an earlier run, so
      # no forward pass runs here and no hooks are registered. Quantization still runs in eval mode
      # like the calibration branch's fused pass expectation, then restores the caller's mode.
      module.eval()
      sidecar_ptq = True
      try:
        activation_spans = resolve_svdq_sidecar_spans(module, quantize_config,
                                                      context.candidate_layer_names)
      except Exception:
        module.train(was_training)
        raise
      observed_layer_names = sorted(activation_spans)
    else:
      if quantize_config.calibrate_fn is None:
        raise ValueError("SVDQ W4A4 PTQ requires QuantizeConfig.calibrate_fn or a calibration "
                         "sidecar via svdq_kwargs['calibration_spans_path']; use the `_dq` variant "
                         "for data-free quantization.")
      calibrator = SVDQPTQCalibrator(context)
      calibrator.register(observation_device=quantize_device)
      module.eval()
      try:
        with torch.inference_mode():
          _call_with_supported_kwargs(
            quantize_config.calibrate_fn,
            model=module,
            quantize_config=quantize_config,
            calibrator=calibrator,
            component_name=getattr(module, "_actual_module_name", module.__class__.__name__),
            svdq_kwargs=context.svdq_kwargs,
          )
      finally:
        calibrator.remove()
        module.train(was_training)
      activation_spans = calibrator.activation_spans
      observed_layer_names = sorted(activation_spans)

  if is_dq or sidecar_ptq:
    module.eval()
  fused_applied = False
  try:
    module, quantized_layer_names = _quantize_context_layers(
      module,
      context,
      quantize_device=quantize_device,
      activation_spans=activation_spans,
    )
    if sidecar_ptq and context.svdq_kwargs.get("fused_mlp", False):
      from .passes import apply_passes
      apply_passes(module)
      fused_applied = True
  finally:
    if is_dq or sidecar_ptq:
      module.train(was_training)
  if observer_refs:
    observer.attach(module, observer_refs)

  if not quantized_layer_names:
    if is_dq:
      raise RuntimeError("SVDQ dynamic quantization found no layers to quantize. "
                         f"Skipped layers: {context.skipped_reasons}.")
    raise RuntimeError("SVDQ PTQ completed calibration but no layers were quantized. "
                       f"Skipped layers: {context.skipped_reasons}.")

  if context.svdq_kwargs.get("fused_mlp", False) and not fused_applied:
    from .passes import apply_passes
    apply_passes(module)

  _attach_quantization_metadata(
    module,
    quant_type=quantize_config.quant_type,
    quantized_layer_names=quantized_layer_names,
    exclude_layers=context.exclude_layers,
    svdq_kwargs=context.svdq_kwargs,
    checkpoint_path=quantize_config.serialize_to,
    quantize_config=quantize_config,
  )
  if getattr(module, "_cache_dit_normalization", None) is not None:
    from ...normalization.pipeline import sync_normalization_record

    sync_normalization_record(module, reason="svdq_quantize")
  if quantize_config.serialize_to is not None:
    local_shard = bool(getattr(quantize_config, "_tp_baked_local_shards", False))
    writer_rank = _save_quantized_module(
      module,
      serialize_to=quantize_config.serialize_to,
      quant_type=quantize_config.quant_type,
      rank=context.rank,
      precision=context.precision,
      quantized_layer_names=quantized_layer_names,
      svdq_kwargs=context.svdq_kwargs,
      local_shard=local_shard,
    )
    if writer_rank:
      _save_quant_config_snapshot(
        _build_quant_config_snapshot(
          checkpoint_path=quantize_config.serialize_to,
          quant_type=quantize_config.quant_type,
          rank=context.rank,
          exclude_layers=context.exclude_layers,
          regional_quantize=context.regional_quantize,
          repeated_blocks=context.repeated_blocks,
          verbose=context.verbose,
          svdq_kwargs=context.svdq_kwargs,
          backend=quantize_config.backend,
        ),
        checkpoint_path=quantize_config.serialize_to,
        all_ranks=local_shard,
      )
  module.train(was_training)
  _log_quantize_summary(
    context,
    quantized_layer_names=quantized_layer_names,
    serialize_to=quantize_config.serialize_to,
    observed_layer_names=observed_layer_names,
  )
  if calibrator is not None:
    calibrator.activation_spans.clear()
  _maybe_collect_svdq_garbage(quantize_device)
  return module


def _get_svdq_wNa4_quantizer(precision: str):
  """Return the module-level quantizer for any A4 manifest precision or alias."""
  from .dtensor import quantize_svdq_packed_a4_module

  quantizers = {
    # INT4/NVFP4 are encoding aliases; W4A4 is the weight/activation semantic name.
    "int4": _quantize_svdq_w4a4,
    "nvfp4": _quantize_svdq_w4a4,
    "w4a4": _quantize_svdq_w4a4,
    "w1a4": functools.partial(quantize_svdq_packed_a4_module, precision="w1a4"),
    "w2a4": functools.partial(quantize_svdq_packed_a4_module, precision="w2a4"),
    "w3a4": functools.partial(quantize_svdq_packed_a4_module, precision="w3a4"),
  }
  try:
    return quantizers[precision]
  except KeyError as exc:
    raise ValueError(f"Unsupported SVDQ A4 precision: {precision!r}.") from exc
