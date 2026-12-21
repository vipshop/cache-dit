#pragma once

// SVDQ source map
// ----------------
// Public host surface:
//   svdq.h                 This file. Declares the public W4A4, W8A8, W4A8, W6A6 and packed
//                          W1/W2/W3 A4 dispatchers in `cache_dit::svdq` like the other operator
//                          families. The kernel namespaces (`svdq::native_kernels`,
//                          `svdq::cute_kernels`) stay global and are the implementation detail.
//   svdq.cpp                Their definitions plus the pybind registrar: it normalizes
//                          RuntimeParams/LoraLayout and selects native or CuTe, and routes
//                          expand_wna4/gemm_wna4 to `svdq::cute_kernels`.
//   runtime.h               Host-only RuntimeKernel/RuntimeParams (runtime/fp4/alpha/
//                          act_unsigned) plus the shared LoraLayout enum; no device kernel body
//                          depends on it.
//   torch.h / torch.cpp     Torch tensor adapters, TorchOpContext, CUDA stream and logging glue.
//   Tensor.h / common.h     Lightweight tensor descriptor, shape/stride helpers and common CUDA
//                          error/assert utilities shared by native and CuTe kernels.
//
// Native runtime:
//   Adapted from nunchaku/nunchaku/csrc/ops.h. This subtree has since diverged substantially: INT4
//   and NVFP4 now share one GEMM family, and the fused MLP, quantized-output and smooth-output
//   epilogues, the packed W1/W2/W3 decoders and the row-major LoRA layout are all cache-dit
//   extensions rather than upstream code.
//   native/zgemm.h          Native entry declarations: `gemm_w4a4` is the single W4A4 GEMM shared
//                          by INT4 and NVFP4, `quantize_w4a4` the activation + LoRA-down producer.
//   native/dispatch.h       Shared dtype/dispatch helpers for native template configuration.
//   native/gemm_w4a4.{cu,cuh}
//                          Native GEMM implementation, including FP4 and the fused MLP,
//                          quantized-output and smooth-output paths.
//   native/gemm_w4a4_impl.cuh / gemm_w4a4_launch.cuh
//                          Kernel body/launch wiring and explicit-instantiation helpers.
//   native/gemm_base.cuh, mma.cuh, lora.cuh, epilogues.cuh, gemm_utils.cuh, utils.cuh
//                          Shared native GEMM building blocks: tile/host config, MMA atoms, LoRA
//                          epilogue, fusion epilogues, quantization/vector utilities.
//   native/gemm_w4a4_int4.cu
//                          Explicit INT4 instantiations of the native GEMM.
//   native/gemm_w4a4_fp4.cu
//                          Explicit NVFP4 instantiations of the native GEMM.
//
// CuTe runtime:
//   cute/fp4/gemm/gemm_w4a4.{h,cuh,cu}
//                          SM120 CuTe NVFP4 TMA/MMA implementation for native and row-major D.
//                          `gemm_w4a4.cuh` also owns the shared `packed_a4_nibble` codec used by
//                          both packed-weight decoders.
//   cute/fp4/gemm/gemm_wNa4.{h,cu}
//                          Packed W1/W2/W3 A4 host surface. `expand_wna4` decodes compact
//                          sign/magnitude/sign-plane plus the optional per-4 micro-exponent into
//                          a transient E2M1 pack for the unchanged W4A4 GEMM. `gemm_wna4`
//                          exposes the direct on-chip packed-B decode used by tests/benchmarks.
//   cute/fp4/quantize/quantize_uni.cu
//                          Universal producer for rank 0 and all non-specialized rank values.
//   cute/fp4/quantize/quantize_impl.cuh
//                          Shared TiledMMA/TiledCopy implementation for rank-specialized TUs.
//   cute/fp4/quantize/quantize_r{32,64,128}.cu
//                          Independent rank-specific fused and split-K instantiations.
//   cute/fp8/gemm/gemm_w8a8.{h,cuh,cu}
//                          SM120 E4M3 GEMM with a fused BF16 LoRA-up epilogue.
//   cute/fp8/quantize/quantize_w8a8.{h,cuh,cu}
//                          Fused per-token E4M3 activation and BF16 LoRA-down producer.
//   cute/fp8/quantize/quantize_w8a8_r{32,64,128}.cu
//                          Rank-specialized producer instantiations.
//   cute/fp8/gemm/gemm_w4a8.{h,cuh,cu}
//                          Mixed E4M3 x packed-E2M1 GEMM with fused BF16 LoRA-up.
//   cute/fp8/quantize/quantize_w4a8.{h,cu}
//                          W4A8 ABI alias of the W8A8 activation/LoRA-down producer.
//   cute/fp6/gemm/gemm_w6a6.{h,cuh,cu}
//                          SM120 MXFP6 (W6A6) GEMM: packed E2M3 operands with one UE8M0 micro-scale
//                          per 32 K elements on both sides, consumed by the block-scaled
//                          `mxf8f6f4` MMA, with the fused BF16 LoRA-up and bias epilogue.
//                          `gemm_w6a6.cuh` also owns the `sf_partition` helpers and the
//                          tile-blocked scale-factor layout that the producer writes and Python
//                          packs.
//   cute/fp6/quantize/quantize_w6a6.{h,cuh,cu}
//                          Fused producer: packed E2M3 activation, its 32-wide UE8M0 scale row and
//                          the BF16 LoRA-down term from one activation read. The block amax is
//                          reduced in-register, so there is no separate scales pass or kernel.
//   cute/fp6/quantize/quantize_w6a6_r{32,64,128}.cu
//                          Rank-specialized producer instantiations.
//
// Selection summary:
//   native + native layout -> native gemm_w4a4 (INT4 and NVFP4 share one kernel family)
//   cute + FP4 -> cute gemm_w4a4 with LoraLayout kNative/kRowMajor
//   native producer -> native quantize_w4a4; row_major producer -> cute quantize_w4a4
//   W1/W2/W3A4 -> expand_wna4 (packed -> transient E2M1) then cute gemm_w4a4; gemm_wna4 is the
//                  direct packed-B decode path reserved for numerical tests and benchmarks
//   W6A6 -> cute gemm_w6a6 + quantize_w6a6 (block-scaled only, there is no native equivalent)

#include <optional>
#include <string>
#include <vector>

#include "torch.h"
#include "gate_activation.h"

namespace pybind11 {
class module_;
}  // namespace pybind11

namespace cache_dit::svdq {

// Single public W4A4 GEMM entry. Python/native callers provide the full optional ABI once; the
// definition normalizes the host parameters and selects the already-compiled kernel family. The
// fused arguments (qout/oscales/lora_down/lora_act_out/smooth_factor/fuse_silu) are supported by
// both families: the CuTe GEMM quantizes its activated tile into the same native pack and reduces
// the next layer's LoRA-down term, so a fused chain can stay entirely on either runtime. The
// row-major D layout needs an FP32 scratch for its cross-CTA reduction, which this layer allocates
// and hands to the CuTe entry as `lora_scratch`.
void gemm_w4a4(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
               std::optional<torch::Tensor> out, std::optional<torch::Tensor> qout,
               std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> wscales,
               std::optional<torch::Tensor> oscales, std::optional<torch::Tensor> lora_act_in,
               std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> lora_down,
               std::optional<torch::Tensor> lora_act_out, std::optional<torch::Tensor> bias,
               std::optional<torch::Tensor> smooth_factor, bool act_unsigned,
               std::vector<float> lora_scales, bool fuse_silu, bool fp4, float alpha,
               std::optional<torch::Tensor> wcscales, const std::string &runtime,
               const std::string &lora_layout);

// Single public W4A4 activation/LoRA-down producer. LoraLayout determines both the output contract
// and the implementation: native layout -> native producer, row_major -> CuTe producer.
void quantize_w4a4(std::optional<torch::Tensor> input, std::optional<torch::Tensor> output,
                   std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> lora_down,
                   std::optional<torch::Tensor> lora_act, std::optional<torch::Tensor> smooth,
                   std::optional<torch::Tensor> gate, bool fuse_glu, bool fp4,
                   std::vector<float> lora_scales, const std::string &lora_layout,
                   const std::string &gate_act, bool gate_first);

// Single public W8A8 GEMM with a fused BF16 LoRA-up epilogue. Unlike `gemm_w4a4` there is only one
// implementation (CuTe SM120) and one scale contract: per-token activation scale,
// per-output-channel residual scale, both FP32. The low-rank branch is never launched as a separate
// GEMM.
void gemm_w8a8(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
               std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
               std::optional<torch::Tensor> wscales, std::optional<torch::Tensor> lora_act_in,
               std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias);

// Single public W8A8 activation producer: per-token E4M3 quantization fused with the BF16
// LoRA-down projection, so the low-rank branch never launches a standalone GEMM either.
void quantize_w8a8(std::optional<torch::Tensor> input, std::optional<torch::Tensor> output,
                   std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> lora_down,
                   std::optional<torch::Tensor> lora_act, std::optional<torch::Tensor> smooth,
                   bool identity_smooth = false,
                   std::optional<torch::Tensor> partial_amax = std::nullopt);

// Fused MLP helpers: activation/residual epilogue GEMMs, merged gate+up GEMM, two-input concat
// producer and the D-only LoRA-down producer.
void gemm_w8a8_act(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
                   std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
                   std::optional<torch::Tensor> wscales, std::optional<torch::Tensor> lora_act_in,
                   std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias,
                   int64_t mode, std::optional<torch::Tensor> side,
                   std::optional<torch::Tensor> partial_amax, int64_t m_in);
void gemm_w8a8_residual(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
                        std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
                        std::optional<torch::Tensor> wscales,
                        std::optional<torch::Tensor> lora_act_in,
                        std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias,
                        std::optional<torch::Tensor> residual,
                        std::optional<torch::Tensor> gate_rows,
                        std::optional<torch::Tensor> gate_mask, int64_t gate_seq_len, int64_t batch,
                        int64_t m_in);
void gemm_w8a8_gate_up(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
                       std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
                       std::optional<torch::Tensor> wscales,
                       std::optional<torch::Tensor> lora_act_gate,
                       std::optional<torch::Tensor> lora_up,
                       std::optional<torch::Tensor> lora_act_up, std::optional<torch::Tensor> bias,
                       std::optional<torch::Tensor> partial_amax, int64_t m_in);
void gemm_w8a8_qkv(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt_q,
                   std::optional<torch::Tensor> wgt_k, std::optional<torch::Tensor> wgt_v,
                   std::optional<torch::Tensor> out_q, std::optional<torch::Tensor> out_k,
                   std::optional<torch::Tensor> out_v, std::optional<torch::Tensor> ascales,
                   std::optional<torch::Tensor> wscales_q, std::optional<torch::Tensor> wscales_k,
                   std::optional<torch::Tensor> wscales_v, std::optional<torch::Tensor> lora_act_q,
                   std::optional<torch::Tensor> lora_up_q, std::optional<torch::Tensor> lora_act_k,
                   std::optional<torch::Tensor> lora_up_k, std::optional<torch::Tensor> lora_act_v,
                   std::optional<torch::Tensor> lora_up_v, std::optional<torch::Tensor> bias_q,
                   std::optional<torch::Tensor> bias_k, std::optional<torch::Tensor> bias_v);
void quantize_w8a8_concat(std::optional<torch::Tensor> input_a,
                          std::optional<torch::Tensor> input_b, std::optional<torch::Tensor> smooth,
                          std::optional<torch::Tensor> lora_down,
                          std::optional<torch::Tensor> output, std::optional<torch::Tensor> ascales,
                          std::optional<torch::Tensor> lora_act,
                          std::optional<torch::Tensor> partial_amax, bool identity_smooth);
void lora_down_w8a8(std::optional<torch::Tensor> input, std::optional<torch::Tensor> lora_down,
                    std::optional<torch::Tensor> lora_act);

// W4A8 keeps the W8A8 activation/scratch contract and changes only the packed residual-weight GEMM.
void gemm_w4a8(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
               std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
               std::optional<torch::Tensor> wscales, std::optional<torch::Tensor> lora_act_in,
               std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias);
void quantize_w4a8(std::optional<torch::Tensor> input, std::optional<torch::Tensor> output,
                   std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> lora_down,
                   std::optional<torch::Tensor> lora_act, std::optional<torch::Tensor> smooth);

// W6A6: both operands are packed E2M3 with UE8M0 32-wide micro-scales consumed by the MX
// block-scaled MMA, so the producers emit a packed scale row instead of a per-token vector.
// `asf`/`wsf` are the UE8M0 rows; `ascales`/`wscales` remain optional FP32 second-level scales.
void gemm_w6a6(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
               std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
               std::optional<torch::Tensor> wscales, std::optional<torch::Tensor> asf,
               std::optional<torch::Tensor> wsf, std::optional<torch::Tensor> lora_act_in,
               std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias);
void quantize_w6a6(std::optional<torch::Tensor> input, std::optional<torch::Tensor> output,
                   std::optional<torch::Tensor> asf, std::optional<torch::Tensor> lora_down,
                   std::optional<torch::Tensor> lora_act, std::optional<torch::Tensor> smooth);

// Packed W1/W2/W3 A4 host surface. `expand_wna4` is the production path: it decodes compact
// weights into one transient E2M1 buffer that the unchanged W4A4 GEMM consumes. `wgt_micro` is the
// optional per-4 exponent plane for W1/W2 three-stage; W3 rejects it. `gemm_wna4` performs the
// equivalent decode directly into the B fragment and exists for kernel parity tests/benchmarks.
void expand_wna4(std::optional<torch::Tensor> wgt_lo, std::optional<torch::Tensor> wgt_hi,
                 std::optional<torch::Tensor> out, int64_t bits, int64_t K,
                 std::optional<torch::Tensor> wgt_micro, int64_t inner_group);

void gemm_wna4(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt_lo,
               std::optional<torch::Tensor> wgt_hi, std::optional<torch::Tensor> out,
               std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> wscales,
               std::optional<torch::Tensor> lora_act_in, std::optional<torch::Tensor> lora_up,
               std::optional<torch::Tensor> bias, std::optional<torch::Tensor> wcscales,
               double alpha, int64_t K, int64_t bits, std::optional<torch::Tensor> wgt_micro,
               int64_t inner_group);

void register_svdq_ops(pybind11::module_ &ops);

}  // namespace cache_dit::svdq
