"""Numerical tests for the fused SVDQ-FP8 MLP kernels and epilogues."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from cache_dit.kernels import cuda_ext_is_available
from cache_dit.kernels import svdq_gemm_w8a8
from cache_dit.kernels import svdq_gemm_w8a8_act
from cache_dit.kernels import svdq_gemm_w8a8_gate_up
from cache_dit.kernels import svdq_gemm_w8a8_qkv
from cache_dit.kernels import svdq_gemm_w8a8_residual
from cache_dit.kernels import svdq_lora_down_w8a8
from cache_dit.kernels import svdq_quantize_w8a8
from cache_dit.kernels import svdq_quantize_w8a8_concat

EPS = 1e-12

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available()
  or torch.cuda.get_device_capability(0)[0] < 12,
  reason="SVDQ-FP8 fused kernels require the CUDA extension on an sm120+ device",
)


def _padded_rows(rows: int) -> int:
  return (rows + 127) // 128 * 128


def _make_gemm(m: int, n: int, k: int, rank: int, seed: int = 0, bias: bool = True):
  gen = torch.Generator(device="cuda").manual_seed(seed)
  qa = (torch.randn(m, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
  qb = (torch.randn(n, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
  sa = torch.rand(m, device="cuda", generator=gen) + 0.25
  sb = torch.rand(n, device="cuda", generator=gen) + 0.25
  b = torch.randn(n, device="cuda", dtype=torch.bfloat16, generator=gen) if bias else None
  d = (torch.randn(m, rank, device="cuda", dtype=torch.bfloat16, generator=gen) /
       rank ** 0.5 if rank else None)
  up = (torch.randn(n, rank, device="cuda", dtype=torch.bfloat16, generator=gen) /
        rank ** 0.5 if rank else None)
  return qa, qb, sa, sb, b, d, up


def _interleave_pair(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
  n = gate.shape[0]
  rest = gate.shape[1:]
  g = gate.reshape(n // 64, 8, 8, *rest)
  u = up.reshape(n // 64, 8, 8, *rest)
  return torch.stack([g, u], dim=2).reshape(2 * n, *rest).contiguous()


def _partial_from_act_out(out: torch.Tensor, m_pad: int) -> torch.Tensor:
  """Reference per-tile-half row maxima matching the epilogue partition."""
  m, n = out.shape
  tiles = n // 128
  result = torch.zeros((tiles * 2, m_pad), dtype=torch.float32, device=out.device)
  vals = out.float().abs()
  for tile in range(tiles):
    tile_cols = vals[:, tile * 128:(tile + 1) * 128]
    cols = torch.arange(128, device=out.device)
    for half in range(2):
      sel = (cols % 16 >= 8 * half) & (cols % 16 < 8 * half + 8)
      result[tile * 2 + half, :m] = tile_cols[:, sel].amax(dim=1)
  return result


def _partial_from_merged_out(prod: torch.Tensor) -> torch.Tensor:
  m, n = prod.shape
  tiles = n // 64
  vals = prod.float().abs().reshape(m, tiles, 64)
  return vals.amax(dim=2).t().contiguous()


@pytest.mark.parametrize("rank", (0, 32, 64, 128))
@pytest.mark.parametrize("bias", (False, True))
def test_gemm_w8a8_qkv_matches_three_gemms(rank, bias):
  m_in, n, k = 130, 256, 128
  m = _padded_rows(m_in)
  gen = torch.Generator(device="cuda").manual_seed(41 + rank + int(bias))
  qa = (torch.randn(m, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
  sa = torch.rand(m, device="cuda", generator=gen) + 0.25
  weights = []
  scales = []
  biases = []
  lora_acts = []
  lora_ups = []
  refs = []
  for _ in range(3):
    qb = (torch.randn(n, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
    sb = torch.rand(n, device="cuda", generator=gen) + 0.25
    b = torch.randn(n, device="cuda", dtype=torch.bfloat16, generator=gen) if bias else None
    d = (torch.randn(m, rank, device="cuda", dtype=torch.bfloat16, generator=gen) /
         rank ** 0.5 if rank else None)
    up = (torch.randn(n, rank, device="cuda", dtype=torch.bfloat16, generator=gen) /
          rank ** 0.5 if rank else None)
    refs.append(svdq_gemm_w8a8(qa, qb, sa, sb, lora_act_in=d, lora_up=up, bias=b))
    weights.append(qb)
    scales.append(sb)
    biases.append(b)
    lora_acts.append(d)
    lora_ups.append(up)
  outs = svdq_gemm_w8a8_qkv(qa,
                            weights[0],
                            weights[1],
                            weights[2],
                            sa,
                            scales[0],
                            scales[1],
                            scales[2],
                            lora_act_q=lora_acts[0],
                            lora_up_q=lora_ups[0],
                            lora_act_k=lora_acts[1],
                            lora_up_k=lora_ups[1],
                            lora_act_v=lora_acts[2],
                            lora_up_v=lora_ups[2],
                            bias_q=biases[0],
                            bias_k=biases[1],
                            bias_v=biases[2])
  for got, ref in zip(outs, refs):
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
  with pytest.raises(ValueError):
    svdq_gemm_w8a8_qkv(qa, weights[0], weights[1], weights[2][:128], sa, scales[0], scales[1],
                       scales[2])


@pytest.mark.parametrize("mode", (1, 2, 3))
@pytest.mark.parametrize("rank", (0, 32, 64, 128))
@pytest.mark.parametrize("m_in,bias", ((1, True), (130, True), (260, False)))
def test_gemm_w8a8_act_modes_match_eager(mode, rank, m_in, bias):
  m = _padded_rows(m_in)
  n, k = 256, 128
  qa, qb, sa, sb, b, d, up = _make_gemm(m, n, k, rank, seed=mode * 7 + m_in, bias=bias)
  base = svdq_gemm_w8a8(qa, qb, sa, sb, lora_act_in=d, lora_up=up, bias=b)
  side = torch.randn(m,
                     n,
                     device="cuda",
                     dtype=torch.bfloat16,
                     generator=torch.Generator(device="cuda").manual_seed(3)) if mode == 3 else None
  out, partial = svdq_gemm_w8a8_act(qa,
                                    qb,
                                    sa,
                                    sb,
                                    lora_act_in=d,
                                    lora_up=up,
                                    bias=b,
                                    mode=mode,
                                    side=side,
                                    m_in=m_in)
  if mode == 1:
    ref = F.gelu(base, approximate="tanh")
  elif mode == 2:
    ref = F.silu(base)
  else:
    ref = (base.float() * side.float()).bfloat16()
  assert out.shape == (m, n)
  assert partial.shape == (2 * n // 128, m)
  got = out[:m_in] if mode == 3 else out
  ref_cmp = ref[:m_in] if mode == 3 else ref
  diff = got.float() - ref_cmp.float()
  rel = (diff.norm() / ref_cmp.float().norm()).item()
  bitexact = (got.view(torch.int16) == ref_cmp.view(torch.int16)).float().mean().item()
  assert rel < 2e-3
  assert bitexact > 0.99
  expected_partial = _partial_from_act_out(out, m)
  assert torch.equal(partial, expected_partial)
  # Padded rows must be finite.
  assert torch.isfinite(out.float()).all()
  out2, partial2 = svdq_gemm_w8a8_act(qa,
                                      qb,
                                      sa,
                                      sb,
                                      lora_act_in=d,
                                      lora_up=up,
                                      bias=b,
                                      mode=mode,
                                      side=side,
                                      m_in=m_in)
  assert torch.equal(out.view(torch.int16), out2.view(torch.int16))
  assert torch.equal(partial, partial2)


def test_gemm_w8a8_act_two_rounding_discriminator():
  # acc = 1.0 + 2^-9 rounds to bf16 1.0; GELU(bf16(acc)) rounds to 0.83984375 while a single
  # rounding GELU(acc) would round to 0.84375.
  m, n, k = 128, 128, 128
  qa = torch.zeros(m, k, device="cuda").to(torch.float8_e4m3fn)
  qb = torch.zeros(n, k, device="cuda").to(torch.float8_e4m3fn)
  qa_f = qa.view(torch.uint8)
  qb_f = qb.view(torch.uint8)
  qa_f[:, 0] = 0x38
  qa_f[:, 1] = 0x01
  qb_f[:, 0] = 0x38
  qb_f[:, 1] = 0x38
  sa = torch.ones(m, device="cuda")
  sb = torch.ones(n, device="cuda")
  out, _ = svdq_gemm_w8a8_act(qa, qb, sa, sb, mode=1, m_in=m)
  expected = F.gelu(torch.full((m, n), 1.0, device="cuda", dtype=torch.bfloat16),
                    approximate="tanh")
  single = F.gelu(torch.full((m, n), 1.0 + 2.0 ** -9, device="cuda"), approximate="tanh").bfloat16()
  assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
  assert not torch.equal(out.view(torch.int16), single.view(torch.int16))


@pytest.mark.parametrize("rank", (32, 64, 128))
@pytest.mark.parametrize("m_in,k", ((1, 512), (130, 512), (260, 3072)))
def test_lora_down_matches_producer_d(rank, m_in, k):
  m = _padded_rows(m_in)
  gen = torch.Generator(device="cuda").manual_seed(rank + m_in)
  x = torch.randn(m_in, k, device="cuda", dtype=torch.bfloat16, generator=gen)
  smooth = torch.ones(k, device="cuda", dtype=torch.bfloat16)
  down = torch.randn(rank, k, device="cuda", dtype=torch.bfloat16, generator=gen) / 16
  _, _, d_ref = svdq_quantize_w8a8(x, smooth, down, pad_rows=True, identity_smooth=True)
  d = svdq_lora_down_w8a8(x, down)
  assert d.shape == (m, rank)
  assert torch.equal(d.view(torch.int16), d_ref.view(torch.int16))


@pytest.mark.parametrize("rank", (0, 32, 64, 128))
@pytest.mark.parametrize("m_in", (1, 130, 260))
def test_producer_partial_amax_matches_full_amax(rank, m_in):
  m = _padded_rows(m_in)
  n, k = 256, 512
  qa, qb, sa, sb, b, d, up = _make_gemm(m, n, k, rank, seed=m_in + 11)
  out_pad, partial = svdq_gemm_w8a8_act(qa,
                                        qb,
                                        sa,
                                        sb,
                                        lora_act_in=d,
                                        lora_up=up,
                                        bias=b,
                                        mode=1,
                                        m_in=m_in)
  down = torch.randn(rank,
                     n,
                     device="cuda",
                     dtype=torch.bfloat16,
                     generator=torch.Generator(device="cuda").manual_seed(5)) if rank else None
  smooth = torch.ones(n, device="cuda", dtype=torch.bfloat16)
  inp = out_pad[:m_in].contiguous()
  q_ref, s_ref, d_ref = svdq_quantize_w8a8(inp, smooth, down, pad_rows=True, identity_smooth=True)
  q_fast, s_fast, d_fast = svdq_quantize_w8a8(inp,
                                              smooth,
                                              down,
                                              pad_rows=True,
                                              identity_smooth=True,
                                              partial_amax=partial)
  assert torch.equal(q_fast.view(torch.uint8), q_ref.view(torch.uint8))
  assert torch.equal(s_fast, s_ref)
  if rank:
    assert torch.equal(d_fast.view(torch.int16), d_ref.view(torch.int16))
  else:
    assert d_fast is None
  assert torch.equal(s_fast[m_in:], torch.full((m - m_in, ), EPS / 448.0, device="cuda"))
  with pytest.raises(ValueError, match="identity_smooth"):
    svdq_quantize_w8a8(inp,
                       smooth,
                       down,
                       pad_rows=True,
                       identity_smooth=False,
                       partial_amax=partial)
  with pytest.raises(ValueError, match="partial_amax"):
    svdq_quantize_w8a8(inp,
                       smooth,
                       down,
                       pad_rows=True,
                       identity_smooth=True,
                       partial_amax=partial[:1])


@pytest.mark.parametrize("rank", (0, 32, 64, 128))
@pytest.mark.parametrize("m_in,k_a,k_b", ((1, 256, 512), (130, 256, 512), (260, 512, 1024)))
def test_concat_producer_matches_materialized_cat(rank, m_in, k_a, k_b):
  m = _padded_rows(m_in)
  gen = torch.Generator(device="cuda").manual_seed(rank + m_in + k_a)
  input_a = torch.randn(m_in, k_a, device="cuda", dtype=torch.bfloat16, generator=gen)
  input_b = torch.randn(m, k_b, device="cuda", dtype=torch.bfloat16, generator=gen)
  # Padded rows of input_b hold garbage; the concat producer must zero them like the producer.
  input_b[m_in:] = 1000.0
  smooth = torch.ones(k_a + k_b, device="cuda", dtype=torch.bfloat16)
  down = (torch.randn(rank, k_a + k_b, device="cuda", dtype=torch.bfloat16, generator=gen) /
          16 if rank else None)
  partial = torch.zeros((2 * k_b // 128, m), dtype=torch.float32, device="cuda")
  for tile in range(k_b // 128):
    cols = torch.arange(128, device="cuda")
    for half in range(2):
      sel = (cols % 16 >= 8 * half) & (cols % 16 < 8 * half + 8)
      block = input_b[:, tile * 128:(tile + 1) * 128].float().abs()[:, sel]
      partial[tile * 2 + half, :m_in] = block[:m_in].amax(dim=1)
  q, s, d = svdq_quantize_w8a8_concat(input_a, input_b, smooth, down, partial, identity_smooth=True)
  cat = torch.cat([input_a, input_b[:m_in]], dim=1).contiguous()
  q_ref, s_ref, d_ref = svdq_quantize_w8a8(cat, smooth, down, pad_rows=True, identity_smooth=True)
  assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
  assert torch.equal(s, s_ref)
  if rank:
    assert torch.equal(d.view(torch.int16), d_ref.view(torch.int16))
  else:
    assert d is None
  with pytest.raises(ValueError, match="identity_smooth"):
    svdq_quantize_w8a8_concat(input_a, input_b, smooth, down, partial, identity_smooth=False)


@pytest.mark.parametrize("rank", (0, 32, 64, 128))
@pytest.mark.parametrize("m_in", (1, 130, 260))
def test_gemm_w8a8_residual_gate_matches_eager(rank, m_in):
  m = _padded_rows(m_in)
  n, k = 256, 128
  qa, qb, sa, sb, b, d, up = _make_gemm(m, n, k, rank, seed=m_in + 17, bias=True)
  base = svdq_gemm_w8a8(qa, qb, sa, sb, lora_act_in=d, lora_up=up, bias=b)
  gen = torch.Generator(device="cuda").manual_seed(m_in + 23)
  hidden = torch.randn(m_in, n, device="cuda", dtype=torch.bfloat16, generator=gen)
  gate_rows = torch.randn(2, n, device="cuda", dtype=torch.bfloat16, generator=gen).tanh()
  mask = torch.rand(m_in, device="cuda", generator=gen) > 0.5
  for use_mask in (False, True):
    out = svdq_gemm_w8a8_residual(qa,
                                  qb,
                                  sa,
                                  sb,
                                  lora_act_in=d,
                                  lora_up=up,
                                  bias=b,
                                  residual=hidden,
                                  gate_rows=gate_rows,
                                  gate_mask=mask if use_mask else None,
                                  gate_seq_len=m_in,
                                  batch=1,
                                  m_in=m_in)
    grow = torch.where(mask, 0, 1) if use_mask else torch.zeros(
      m_in, dtype=torch.long, device="cuda")
    gate = gate_rows[grow]
    prod = (gate * base[:m_in]).bfloat16()
    ref = (hidden + prod).bfloat16()
    assert out.shape == (m, n)
    assert torch.isfinite(out.float()).all()
    got = out[:m_in]
    diff = got.float() - ref.float()
    rel = (diff.norm() / ref.float().norm()).item()
    bitexact = (got.view(torch.int16) == ref.view(torch.int16)).float().mean().item()
    assert rel < 2e-3
    assert bitexact > 0.999
  with pytest.raises(ValueError, match="batch"):
    svdq_gemm_w8a8_residual(qa,
                            qb,
                            sa,
                            sb,
                            lora_act_in=d,
                            lora_up=up,
                            bias=b,
                            residual=hidden,
                            gate_rows=gate_rows,
                            gate_seq_len=m_in,
                            batch=2,
                            m_in=m_in)


@pytest.mark.parametrize("rank", (0, 32, 64, 128))
@pytest.mark.parametrize("m_in,bias", ((1, True), (130, True), (260, False)))
def test_gemm_w8a8_gate_up_matches_two_gemms(rank, m_in, bias):
  m = _padded_rows(m_in)
  n, k = 512, 128
  gen = torch.Generator(device="cuda").manual_seed(m_in + rank + 31)
  qa = (torch.randn(m, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
  sa = torch.rand(m, device="cuda", generator=gen) + 0.25
  qb_g = (torch.randn(n, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
  qb_u = (torch.randn(n, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
  sb_g = torch.rand(n, device="cuda", generator=gen) + 0.25
  sb_u = torch.rand(n, device="cuda", generator=gen) + 0.25
  b_g = torch.randn(n, device="cuda", dtype=torch.bfloat16, generator=gen) if bias else None
  b_u = torch.randn(n, device="cuda", dtype=torch.bfloat16, generator=gen) if bias else None
  d_g = torch.randn(m, rank, device="cuda", dtype=torch.bfloat16, generator=gen) if rank else None
  d_u = torch.randn(m, rank, device="cuda", dtype=torch.bfloat16, generator=gen) if rank else None
  up_g = torch.randn(n, rank, device="cuda", dtype=torch.bfloat16, generator=gen) if rank else None
  up_u = torch.randn(n, rank, device="cuda", dtype=torch.bfloat16, generator=gen) if rank else None

  gate_bf = svdq_gemm_w8a8(qa, qb_g, sa, sb_g, lora_act_in=d_g, lora_up=up_g, bias=b_g)
  up_bf = svdq_gemm_w8a8(qa, qb_u, sa, sb_u, lora_act_in=d_u, lora_up=up_u, bias=b_u)
  ref = (F.silu(gate_bf).float() * up_bf.float()).bfloat16()

  wgt = _interleave_pair(qb_g, qb_u)
  wscales = _interleave_pair(sb_g, sb_u)
  lora_up = _interleave_pair(up_g, up_u) if rank else None
  bias_int = _interleave_pair(b_g, b_u) if bias else None
  product, partial = svdq_gemm_w8a8_gate_up(qa,
                                            wgt,
                                            sa,
                                            wscales,
                                            lora_act_gate=d_g,
                                            lora_up=lora_up,
                                            lora_act_up=d_u,
                                            bias=bias_int,
                                            m_in=m_in)
  assert product.shape == (m, n)
  assert partial.shape == (n // 64, m)
  diff = product.float() - ref.float()
  rel = (diff.norm() / ref.float().norm()).item()
  bitexact = (product.view(torch.int16) == ref.view(torch.int16)).float().mean().item()
  assert rel < 2e-3
  assert bitexact > 0.99
  assert torch.equal(partial, _partial_from_merged_out(product))
  product2, partial2 = svdq_gemm_w8a8_gate_up(qa,
                                              wgt,
                                              sa,
                                              wscales,
                                              lora_act_gate=d_g,
                                              lora_up=lora_up,
                                              lora_act_up=d_u,
                                              bias=bias_int,
                                              m_in=m_in)
  assert torch.equal(product.view(torch.int16), product2.view(torch.int16))
  assert torch.equal(partial, partial2)


def test_gemm_w8a8_gate_up_column_permutation_onehot():
  m, n, k = 128, 256, 128
  qa = torch.zeros(m, k, device="cuda").to(torch.float8_e4m3fn)
  qb = torch.zeros(2 * n, k, device="cuda").to(torch.float8_e4m3fn)
  sa = torch.ones(m, device="cuda")
  sb = torch.ones(2 * n, device="cuda")
  gate_bias = torch.arange(n, device="cuda", dtype=torch.float32).bfloat16()
  up_bias = torch.ones(n, device="cuda", dtype=torch.bfloat16)
  bias_int = _interleave_pair(gate_bias, up_bias)
  product, partial = svdq_gemm_w8a8_gate_up(qa, qb, sa, sb, bias=bias_int, m_in=m)
  expected_cols = (F.silu(gate_bias.float()).bfloat16().float() * up_bias.float()).bfloat16()
  expected = expected_cols.unsqueeze(0).expand(m, n)
  assert torch.equal(product.view(torch.int16), expected.view(torch.int16))
  assert torch.equal(partial, _partial_from_merged_out(product))


def test_gemm_w8a8_gate_up_qwen_padded_rows():
  m_in = 4122
  m = _padded_rows(m_in)
  n, k, rank = 512, 512, 128
  qa, _, sa, _, _, _, _ = _make_gemm(m, k, k, 0, seed=41, bias=False)
  gen = torch.Generator(device="cuda").manual_seed(43)
  qb_g = (torch.randn(n, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
  qb_u = (torch.randn(n, k, device="cuda", generator=gen) / 4).to(torch.float8_e4m3fn)
  sb_g = torch.rand(n, device="cuda", generator=gen) + 0.25
  sb_u = torch.rand(n, device="cuda", generator=gen) + 0.25
  d_g = torch.randn(m, rank, device="cuda", dtype=torch.bfloat16, generator=gen)
  d_u = torch.randn(m, rank, device="cuda", dtype=torch.bfloat16, generator=gen)
  up_g = torch.randn(n, rank, device="cuda", dtype=torch.bfloat16, generator=gen)
  up_u = torch.randn(n, rank, device="cuda", dtype=torch.bfloat16, generator=gen)
  gate_bf = svdq_gemm_w8a8(qa, qb_g, sa, sb_g, lora_act_in=d_g, lora_up=up_g)
  up_bf = svdq_gemm_w8a8(qa, qb_u, sa, sb_u, lora_act_in=d_u, lora_up=up_u)
  ref = (F.silu(gate_bf).float() * up_bf.float()).bfloat16()
  product, partial = svdq_gemm_w8a8_gate_up(qa,
                                            _interleave_pair(qb_g, qb_u),
                                            sa,
                                            _interleave_pair(sb_g, sb_u),
                                            lora_act_gate=d_g,
                                            lora_up=_interleave_pair(up_g, up_u),
                                            lora_act_up=d_u,
                                            m_in=m_in)
  rel = ((product.float() - ref.float()).norm() / ref.float().norm()).item()
  assert rel < 2e-3
  assert product.shape == (m, n)
  assert partial.shape == (n // 64, m)
