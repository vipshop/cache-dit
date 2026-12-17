#pragma once

#include <cuda_runtime_api.h>

#include "Tensor.h"

namespace svdq::cute_kernels {

// SM120 CuTe SVDQ W8A8 GEMM with a fused BF16 LoRA-up epilogue.
//
// Mathematical contract:
//   out = BF16((qA @ qB^T) * (ascale[m] * wscale[n]) + bias[n] + lora_act @ lora_up^T)
// Both scales are constant along K and are applied to the E4M3 product only; the LoRA term is
// accumulated afterwards into the same FP32 fragment and the result is rounded to BF16 once.
//
// Physical tensor contract (all tensors are contiguous CUDA tensors):
//   act         [M, K] E4M3 activation codes, row-major
//   wgt         [N, K] E4M3 residual codes, row-major
//   out         [M, N] BF16 row-major
//   ascales     [M] FP32 per-token activation scales
//   wscales     [N] FP32 per-output-channel residual scales
//   lora_act_in [M, R] BF16 LoRA-down output D (invalid when R == 0)
//   lora_up     [N, R] BF16 LoRA-up weight L1 (invalid when R == 0)
//   bias        [N] BF16, optional
// M/N/K must be multiples of 128 and R must be 0, 32, 64 or 128.
void gemm_w8a8(Tensor act, Tensor wgt, Tensor out, Tensor ascales, Tensor wscales,
               Tensor lora_act_in, Tensor lora_up, Tensor bias);

// Launches one 128-row-aligned segment on `stream` without per-segment host Tensor wrapping.
void launch_gemm_w8a8_rows(void const *act, void const *wgt, void *out, float const *ascales,
                           float const *wscales, void const *lora_act, void const *lora_up,
                           void const *bias, int M, int N, int K, int rank, cudaStream_t stream);

// Fused activation epilogue: mode 1 = GELU(tanh), 2 = SiLU, 3 = BF16 acc * side. Writes the
// BF16 output [M,N] and deterministic per-tile partial row maxima [2*N/128,M] FP32.
void gemm_w8a8_act(Tensor act, Tensor wgt, Tensor out, Tensor ascales, Tensor wscales,
                   Tensor lora_act_in, Tensor lora_up, Tensor bias, int mode, Tensor side,
                   Tensor partial_amax, int m_in);

// Residual-gate epilogue: out = BF16(hidden + BF16(gate_row * BF16(acc))) with batch == 1.
void gemm_w8a8_residual(Tensor act, Tensor wgt, Tensor out, Tensor ascales, Tensor wscales,
                        Tensor lora_act_in, Tensor lora_up, Tensor bias, Tensor residual,
                        Tensor gate_rows, Tensor gate_mask, int gate_seq_len, int batch, int m_in);

// Merged gate+up GEMM: interleaved weights emit BF16(silu(gate) * up) [M, N/2] plus partial
// row maxima [N/64, M].
void gemm_w8a8_gate_up(Tensor act, Tensor wgt, Tensor out, Tensor ascales, Tensor wscales,
                       Tensor lora_act_gate, Tensor lora_up, Tensor lora_act_up, Tensor bias,
                       Tensor partial_amax, int m_in);

// Fused QKV projection: three independent weight/LoRA/output segments share one activation tile.
void gemm_w8a8_qkv(Tensor act, Tensor wgt_q, Tensor wgt_k, Tensor wgt_v, Tensor out_q, Tensor out_k,
                   Tensor out_v, Tensor ascales, Tensor wscales_q, Tensor wscales_k,
                   Tensor wscales_v, Tensor lora_act_q, Tensor lora_up_q, Tensor lora_act_k,
                   Tensor lora_up_k, Tensor lora_act_v, Tensor lora_up_v, Tensor bias_q,
                   Tensor bias_k, Tensor bias_v);

}  // namespace svdq::cute_kernels
