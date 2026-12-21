#pragma once

#include <algorithm>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cute/tensor.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cutlass/numeric_types.h>

#include "common.h"

namespace svdq::cute_kernels {

using namespace cute;

// Fused SVDQ-FP8 activation producer: per-token E4M3 quantization plus the BF16 LoRA-down
// projection, from a single read of the activation tile.
//
//   sa[m]   = max(amax_k |X[m,k] / s[k]|, eps) / 448
//   qA[m,k] = satfinite_e4m3((X[m,k] / s[k]) / sa[m])
//   D[m,r]  = BF16(sum_k X[m,k] * lora_down[r,k])
//
// `lora_down` is L2/s, so D consumes the *raw* activation while qA consumes the smoothed one; both
// come from the same shared-memory tile. D accumulates in FP32 across the whole K loop and is
// rounded to BF16 exactly once. There is no standalone down-projection GEMM anywhere.
//
// Two kernels share one entry point. The first computes each row's amax with one CTA per row, the
// second lets one CTA own 128 rows and the whole K extent: it streams 64-wide K tiles, quantizes
// them, and accumulates the BF16 MMA for D. M must be a multiple of 128 and K a multiple of 64.
// The low-rank branch is never a standalone GEMM: D and the quantized activation come from the
// same tiled pass over the activation.

constexpr int kW8A8QuantThreads = 256;
constexpr int kW8A8QuantBM = 128;
constexpr int kW8A8QuantBK = 64;
constexpr float kW8A8QuantEps = 1e-12f;

using W8A8QuantSmemAtom = UMMA::Layout_K_SW128_Atom<cutlass::bfloat16_t>;
using W8A8QuantSmemLayoutX =
  decltype(tile_to_shape(W8A8QuantSmemAtom{}, Shape<Int<kW8A8QuantBM>, Int<kW8A8QuantBK>>{}));

union W8A8Vec8BF16 {
  uint4 raw;
  cutlass::bfloat16_t elem[8];
};

__device__ __forceinline__ float w8a8_warp_max(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
  }
  return value;
}

// Convert eight smoothed FP32 values with the same RTN/satfinite instruction the cache-dit FP8
// producer uses. Reciprocal multiplication and fast-math division may flip one E4M3 ULP.
__device__ __forceinline__ void w8a8_store_e4m3x8(uint8_t *output, float const *values,
                                                  float inv_scale) {
  uint2 packed;
  auto *halves = reinterpret_cast<unsigned short *>(&packed);
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    halves[i / 2] = __nv_cvt_float2_to_fp8x2(
      make_float2(values[i] * inv_scale, values[i + 1] * inv_scale), __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2 *>(output) = packed;
}

__device__ __forceinline__ void w8a8_st_shared_u128(uint32_t smem_addr, uint4 const &value) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(smem_addr), "r"(value.x),
               "r"(value.y), "r"(value.z), "r"(value.w)
               : "memory");
}

template <int kRank>
struct W8A8QuantTraits {
  static constexpr int kBM = kW8A8QuantBM;
  static constexpr int kBK = kW8A8QuantBK;
  static constexpr int kThreads = kW8A8QuantThreads;
  static constexpr int kXBytes = kBM * kBK * 2;
  static constexpr int kLBytes = kRank * kBK * 2;
  static constexpr int kSmemBytes = kRank > 0 ? kXBytes + kLBytes : 0;

  using Element = cutlass::bfloat16_t;
  using MmaAtom = MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>;
  using AtomLayoutMNK = Layout<Shape<_4, _2, _1>>;
  using PermutationMNK = Tile<Int<kBM>, Int<(kRank > 0 ? kRank : 16)>, Int<kBK>>;
  using TiledMma = decltype(make_tiled_mma(MmaAtom{}, AtomLayoutMNK{}, PermutationMNK{}));
  using SmemLayoutX = W8A8QuantSmemLayoutX;
  using SmemLayoutL =
    decltype(tile_to_shape(W8A8QuantSmemAtom{}, Shape<Int<(kRank > 0 ? kRank : 8)>, Int<kBK>>{}));
  using SmemCopyAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
};

// Per-token amax, one warp per row and eight rows per CTA. Each lane streams 8-element chunks
// along K and the warp reduces with shuffles only, so there is no CTA barrier and the tiny
// per-row blocks of the old one-CTA-per-row schedule are gone.
template <bool kIdentitySmooth>
static __global__ void __launch_bounds__(kW8A8QuantThreads, 1)
  quantize_w8a8_amax_kernel(cutlass::bfloat16_t const *__restrict__ input,
                            cutlass::bfloat16_t const *__restrict__ smooth,
                            float *__restrict__ ascales, int M_in, int M, int K) {
  constexpr int kWarps = kW8A8QuantThreads / 32;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int row = static_cast<int>(blockIdx.x) * kWarps + warp;
  if (row >= M) return;
  if (row >= M_in) {
    if (lane == 0) ascales[row] = kW8A8QuantEps / 448.0f;
    return;
  }
  const auto *row_ptr = input + static_cast<int64_t>(row) * K;
  float amax = 0.0f;
  for (int col = lane * 8; col < K; col += 32 * 8) {
    W8A8Vec8BF16 x, s;
    x.raw = *reinterpret_cast<uint4 const *>(row_ptr + col);
    if constexpr (!kIdentitySmooth) {
      s.raw = *reinterpret_cast<uint4 const *>(smooth + col);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float value = static_cast<float>(x.elem[i]);
      if constexpr (!kIdentitySmooth) {
        value /= static_cast<float>(s.elem[i]);
      }
      amax = fmaxf(amax, fabsf(value));
    }
  }
  amax = w8a8_warp_max(amax);
  if (lane == 0) ascales[row] = fmaxf(amax, kW8A8QuantEps) / 448.0f;
}

template <int kRank, bool kIdentitySmooth, bool kWriteAct = true>
__global__ void __launch_bounds__(kW8A8QuantThreads, 1)
  quantize_w8a8_kernel(cutlass::bfloat16_t const *__restrict__ input,
                       cutlass::bfloat16_t const *__restrict__ smooth,
                       cutlass::bfloat16_t const *__restrict__ lora_down,
                       uint8_t *__restrict__ output, float *__restrict__ ascales,
                       cutlass::bfloat16_t *__restrict__ lora_act, float *__restrict__ lora_scratch,
                       int M_in, int K, int tiles_per_split) {
  using Traits = W8A8QuantTraits<kRank>;
  constexpr int kBM = Traits::kBM;
  constexpr int kBK = Traits::kBK;
  const int tid = threadIdx.x;
  const int m0 = blockIdx.x * kBM;
  const int nKt_total = K / kBK;
  const int kt_begin = blockIdx.y * tiles_per_split;
  const int kt_end = min(nKt_total, kt_begin + tiles_per_split);

  extern __shared__ __align__(1024) uint8_t shm[];
  auto *x_bytes = reinterpret_cast<cutlass::bfloat16_t *>(shm);
  auto *l_bytes = reinterpret_cast<cutlass::bfloat16_t *>(shm + Traits::kXBytes);

  auto sX = make_tensor(make_smem_ptr(x_bytes), typename Traits::SmemLayoutX{});
  auto sL = make_tensor(make_smem_ptr(l_bytes), typename Traits::SmemLayoutL{});

  constexpr int kChunksPerRow = kBK / 8;
  constexpr int kXChunks = kBM * kChunksPerRow;
  constexpr int kLChunks = (kRank > 0 ? kRank : 1) * kChunksPerRow;
  constexpr int kXPerThread = (kXChunks + kW8A8QuantThreads - 1) / kW8A8QuantThreads;
  constexpr int kLPerThread = (kLChunks + kW8A8QuantThreads - 1) / kW8A8QuantThreads;

  // Hoist loop-invariant per-thread row inverse scales and 32-bit swizzled SMEM addresses so the
  // K-loop issues direct STS.128 stores with no generic-pointer overhead or repeated SMEM scale
  // loads.
  const int s_col = (tid % kChunksPerRow) * 8;
  float inv_scale[kXPerThread];
  uint32_t sx_addr[kXPerThread];
  uint32_t sl_addr[kLPerThread];
#pragma unroll
  for (int i = 0; i < kXPerThread; ++i) {
    const int row = (tid + i * kW8A8QuantThreads) / kChunksPerRow;
    if constexpr (kWriteAct) {
      inv_scale[i] = 1.0f / ascales[m0 + row];
    }
    if constexpr (kRank > 0) {
      sx_addr[i] = cast_smem_ptr_to_uint(&sX(row, s_col));
    }
  }
  if constexpr (kRank > 0) {
#pragma unroll
    for (int i = 0; i < kLPerThread; ++i) {
      sl_addr[i] = cast_smem_ptr_to_uint(&sL((tid + i * kW8A8QuantThreads) / kChunksPerRow, s_col));
    }
  }

  typename Traits::TiledMma mma;
  auto thr_mma = mma.get_thread_slice(tid);
  auto tCrD = partition_fragment_C(mma, Shape<Int<kBM>, Int<(kRank > 0 ? kRank : 16)>>{});
  clear(tCrD);
  auto tCrX = thr_mma.partition_fragment_A(sX);
  auto tCrL = thr_mma.partition_fragment_B(sL);
  auto s2r_copy_x = make_tiled_copy_A(typename Traits::SmemCopyAtom{}, mma);
  auto s2r_copy_l = make_tiled_copy_B(typename Traits::SmemCopyAtom{}, mma);
  auto s2r_thr_x = s2r_copy_x.get_thread_slice(tid);
  auto s2r_thr_l = s2r_copy_l.get_thread_slice(tid);
  auto tCsX = s2r_thr_x.partition_S(as_position_independent_swizzle_tensor(sX));
  auto tCsL = s2r_thr_l.partition_S(as_position_independent_swizzle_tensor(sL));
  auto tCrX_view = s2r_thr_x.retile_D(tCrX);
  auto tCrL_view = s2r_thr_l.retile_D(tCrL);

  // Software pipeline: tile kt+1 is loaded into a second register set right after tile kt reaches
  // shared memory, so its HBM latency overlaps the MMA and the quantization of tile kt. Without
  // this, 128-row CTAs expose the full memory latency on every one of the K/64 iterations.
  uint4 x_regs[2][kXPerThread];
  uint4 l_regs[2][kLPerThread];
  auto load_tile = [&](int kt, auto buf_tag) {
    constexpr int buf = decltype(buf_tag)::value;
    const int k0 = kt * kBK;
#pragma unroll
    for (int i = 0; i < kXPerThread; ++i) {
      const int chunk = tid + i * kW8A8QuantThreads;
      if constexpr (kXChunks % kW8A8QuantThreads != 0) {
        if (chunk >= kXChunks) break;
      }
      const int row = chunk / kChunksPerRow;
      const int g_row = m0 + row;
      x_regs[buf][i] =
        (g_row < M_in)
          ? *reinterpret_cast<uint4 const *>(input + static_cast<int64_t>(g_row) * K + k0 + s_col)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (kRank > 0) {
#pragma unroll
      for (int i = 0; i < kLPerThread; ++i) {
        const int chunk = tid + i * kW8A8QuantThreads;
        if constexpr (kLChunks % kW8A8QuantThreads != 0) {
          if (chunk >= kLChunks) break;
        }
        const int row = chunk / kChunksPerRow;
        l_regs[buf][i] =
          *reinterpret_cast<uint4 const *>(lora_down + static_cast<int64_t>(row) * K + k0 + s_col);
      }
    }
  };

  auto process_tile = [&](int kt, auto buf_tag) {
    constexpr int buf = decltype(buf_tag)::value;
    const int k0 = kt * kBK;
    if constexpr (kRank > 0) {
      // Stage raw BF16 tiles into SMEM via direct 32-bit STS.128 for the LoRA-down MMA.
#pragma unroll
      for (int i = 0; i < kXPerThread; ++i) {
        w8a8_st_shared_u128(sx_addr[i], x_regs[buf][i]);
      }
#pragma unroll
      for (int i = 0; i < kLPerThread; ++i) {
        w8a8_st_shared_u128(sl_addr[i], l_regs[buf][i]);
      }
    }
    if (kt + 1 < kt_end) load_tile(kt + 1, Int<buf ^ 1>{});
    if constexpr (kRank > 0) {
      __syncthreads();
      copy(s2r_copy_x, tCsX, tCrX_view);
      copy(s2r_copy_l, tCsL, tCrL_view);
      cute::gemm(mma, tCrX, tCrL, tCrD);
      // Release SMEM right after MMA so FP8 store jitter never stalls other warps at a barrier.
      if (kt + 1 < kt_end) __syncthreads();
    }
    if constexpr (kWriteAct) {
      W8A8Vec8BF16 s;
      if constexpr (!kIdentitySmooth) {
        s.raw = *reinterpret_cast<uint4 const *>(smooth + k0 + s_col);
      }
#pragma unroll
      for (int i = 0; i < kXPerThread; ++i) {
        const int row = (tid + i * kW8A8QuantThreads) / kChunksPerRow;
        const int64_t offset = static_cast<int64_t>(m0 + row) * K + k0 + s_col;
        W8A8Vec8BF16 x;
        x.raw = x_regs[buf][i];
        float values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          values[j] = static_cast<float>(x.elem[j]);
          if constexpr (!kIdentitySmooth) {
            values[j] /= static_cast<float>(s.elem[j]);
          }
        }
        w8a8_store_e4m3x8(output + offset, values, inv_scale[i]);
      }
    }
  };

  load_tile(kt_begin, Int<0>{});
  for (int kt = kt_begin; kt < kt_end; kt += 2) {
    process_tile(kt, Int<0>{});
    if (kt + 1 < kt_end) process_tile(kt + 1, Int<1>{});
  }

  if constexpr (kRank > 0) {
    auto cD = make_identity_tensor(Shape<Int<kBM>, Int<kRank>>{});
    auto tScD = thr_mma.partition_C(cD);
    const int64_t split_offset = static_cast<int64_t>(blockIdx.y) * gridDim.x * kBM * kRank;
    // SM80_16x8x16 C fragments store two adjacent columns per pair, so 64-bit float2 / 32-bit
    // bf16x2 stores double write coalescing (full 32 B L2 sectors per 4-lane row group) and halve
    // STGs.
#pragma unroll
    for (int i = 0; i < size(tCrD); i += 2) {
      const int row = m0 + get<0>(tScD(i));
      const int col = get<1>(tScD(i));
      const int64_t index = static_cast<int64_t>(row) * kRank + col;
      if (lora_scratch != nullptr) {
        // Split-K: each split writes to its own [M, rank] slice so finalize reduces in fixed
        // ascending split order without atomicAdd nondeterminism.
        *reinterpret_cast<float2 *>(lora_scratch + split_offset + index) =
          make_float2(tCrD(i), tCrD(i + 1));
      } else {
        *reinterpret_cast<__nv_bfloat162 *>(lora_act + index) =
          __float22bfloat162_rn(make_float2(tCrD(i), tCrD(i + 1)));
      }
    }
  }
}

// Two-input variant of the identity-smooth producer used by the FLUX single-stream concat
// fusion: [input_a | input_b] is quantized as one row without materializing the concatenated
// tensor. The tile loop selects the source by k0 so the E4M3 codes, scales and D match a
// producer run on the materialized concatenation bit for bit.
template <int kRank>
__global__ void __launch_bounds__(kW8A8QuantThreads, 1)
  quantize_w8a8_concat_kernel(cutlass::bfloat16_t const *__restrict__ input_a,
                              cutlass::bfloat16_t const *__restrict__ input_b,
                              cutlass::bfloat16_t const *__restrict__ lora_down,
                              uint8_t *__restrict__ output, float *__restrict__ ascales,
                              cutlass::bfloat16_t *__restrict__ lora_act,
                              float *__restrict__ lora_scratch, int M_in, int K_a, int K_b,
                              int tiles_per_split) {
  using Traits = W8A8QuantTraits<kRank>;
  constexpr int kBM = Traits::kBM;
  constexpr int kBK = Traits::kBK;
  const int tid = threadIdx.x;
  const int m0 = blockIdx.x * kBM;
  const int K = K_a + K_b;
  const int nKt_total = K / kBK;
  const int kt_begin = blockIdx.y * tiles_per_split;
  const int kt_end = min(nKt_total, kt_begin + tiles_per_split);

  extern __shared__ __align__(1024) uint8_t shm[];
  auto *x_bytes = reinterpret_cast<cutlass::bfloat16_t *>(shm);
  auto *l_bytes = reinterpret_cast<cutlass::bfloat16_t *>(shm + Traits::kXBytes);

  auto sX = make_tensor(make_smem_ptr(x_bytes), typename Traits::SmemLayoutX{});
  auto sL = make_tensor(make_smem_ptr(l_bytes), typename Traits::SmemLayoutL{});

  constexpr int kChunksPerRow = kBK / 8;
  constexpr int kXChunks = kBM * kChunksPerRow;
  constexpr int kLChunks = (kRank > 0 ? kRank : 1) * kChunksPerRow;
  constexpr int kXPerThread = (kXChunks + kW8A8QuantThreads - 1) / kW8A8QuantThreads;
  constexpr int kLPerThread = (kLChunks + kW8A8QuantThreads - 1) / kW8A8QuantThreads;

  const int s_col = (tid % kChunksPerRow) * 8;
  float inv_scale[kXPerThread];
  uint32_t sx_addr[kXPerThread];
  uint32_t sl_addr[kLPerThread];
#pragma unroll
  for (int i = 0; i < kXPerThread; ++i) {
    const int row = (tid + i * kW8A8QuantThreads) / kChunksPerRow;
    inv_scale[i] = 1.0f / ascales[m0 + row];
    if constexpr (kRank > 0) {
      sx_addr[i] = cast_smem_ptr_to_uint(&sX(row, s_col));
    }
  }
  if constexpr (kRank > 0) {
#pragma unroll
    for (int i = 0; i < kLPerThread; ++i) {
      sl_addr[i] = cast_smem_ptr_to_uint(&sL((tid + i * kW8A8QuantThreads) / kChunksPerRow, s_col));
    }
  }

  typename Traits::TiledMma mma;
  auto thr_mma = mma.get_thread_slice(tid);
  auto tCrD = partition_fragment_C(mma, Shape<Int<kBM>, Int<(kRank > 0 ? kRank : 16)>>{});
  clear(tCrD);
  auto tCrX = thr_mma.partition_fragment_A(sX);
  auto tCrL = thr_mma.partition_fragment_B(sL);
  auto s2r_copy_x = make_tiled_copy_A(typename Traits::SmemCopyAtom{}, mma);
  auto s2r_copy_l = make_tiled_copy_B(typename Traits::SmemCopyAtom{}, mma);
  auto s2r_thr_x = s2r_copy_x.get_thread_slice(tid);
  auto s2r_thr_l = s2r_copy_l.get_thread_slice(tid);
  auto tCsX = s2r_thr_x.partition_S(as_position_independent_swizzle_tensor(sX));
  auto tCsL = s2r_thr_l.partition_S(as_position_independent_swizzle_tensor(sL));
  auto tCrX_view = s2r_thr_x.retile_D(tCrX);
  auto tCrL_view = s2r_thr_l.retile_D(tCrL);

  uint4 x_regs[2][kXPerThread];
  uint4 l_regs[2][kLPerThread];
  auto load_tile = [&](int kt, auto buf_tag) {
    constexpr int buf = decltype(buf_tag)::value;
    const int k0 = kt * kBK;
    const bool from_a = k0 < K_a;
    const cutlass::bfloat16_t *src = from_a ? input_a : input_b;
    const int src_k = from_a ? K_a : K_b;
    const int src_col = from_a ? k0 : (k0 - K_a);
#pragma unroll
    for (int i = 0; i < kXPerThread; ++i) {
      const int chunk = tid + i * kW8A8QuantThreads;
      if constexpr (kXChunks % kW8A8QuantThreads != 0) {
        if (chunk >= kXChunks) break;
      }
      const int row = chunk / kChunksPerRow;
      const int g_row = m0 + row;
      x_regs[buf][i] = (g_row < M_in)
                         ? *reinterpret_cast<uint4 const *>(
                             src + static_cast<int64_t>(g_row) * src_k + src_col + s_col)
                         : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (kRank > 0) {
#pragma unroll
      for (int i = 0; i < kLPerThread; ++i) {
        const int chunk = tid + i * kW8A8QuantThreads;
        if constexpr (kLChunks % kW8A8QuantThreads != 0) {
          if (chunk >= kLChunks) break;
        }
        const int row = chunk / kChunksPerRow;
        l_regs[buf][i] =
          *reinterpret_cast<uint4 const *>(lora_down + static_cast<int64_t>(row) * K + k0 + s_col);
      }
    }
  };

  auto process_tile = [&](int kt, auto buf_tag) {
    constexpr int buf = decltype(buf_tag)::value;
    const int k0 = kt * kBK;
    if constexpr (kRank > 0) {
#pragma unroll
      for (int i = 0; i < kXPerThread; ++i) {
        w8a8_st_shared_u128(sx_addr[i], x_regs[buf][i]);
      }
#pragma unroll
      for (int i = 0; i < kLPerThread; ++i) {
        w8a8_st_shared_u128(sl_addr[i], l_regs[buf][i]);
      }
    }
    if (kt + 1 < kt_end) load_tile(kt + 1, Int<buf ^ 1>{});
    if constexpr (kRank > 0) {
      __syncthreads();
      copy(s2r_copy_x, tCsX, tCrX_view);
      copy(s2r_copy_l, tCsL, tCrL_view);
      cute::gemm(mma, tCrX, tCrL, tCrD);
      if (kt + 1 < kt_end) __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kXPerThread; ++i) {
      const int row = (tid + i * kW8A8QuantThreads) / kChunksPerRow;
      const int64_t offset = static_cast<int64_t>(m0 + row) * K + k0 + s_col;
      W8A8Vec8BF16 x;
      x.raw = x_regs[buf][i];
      float values[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) values[j] = static_cast<float>(x.elem[j]);
      w8a8_store_e4m3x8(output + offset, values, inv_scale[i]);
    }
  };

  load_tile(kt_begin, Int<0>{});
  for (int kt = kt_begin; kt < kt_end; kt += 2) {
    process_tile(kt, Int<0>{});
    if (kt + 1 < kt_end) process_tile(kt + 1, Int<1>{});
  }

  if constexpr (kRank > 0) {
    auto cD = make_identity_tensor(Shape<Int<kBM>, Int<kRank>>{});
    auto tScD = thr_mma.partition_C(cD);
    const int64_t split_offset = static_cast<int64_t>(blockIdx.y) * gridDim.x * kBM * kRank;
#pragma unroll
    for (int i = 0; i < size(tCrD); i += 2) {
      const int row = m0 + get<0>(tScD(i));
      const int col = get<1>(tScD(i));
      const int64_t index = static_cast<int64_t>(row) * kRank + col;
      if (lora_scratch != nullptr) {
        *reinterpret_cast<float2 *>(lora_scratch + split_offset + index) =
          make_float2(tCrD(i), tCrD(i + 1));
      } else {
        *reinterpret_cast<__nv_bfloat162 *>(lora_act + index) =
          __float22bfloat162_rn(make_float2(tCrD(i), tCrD(i + 1)));
      }
    }
  }
}

// Deterministically reduce [splits, M, rank] FP32 partial sums in ascending split order and round
// once to BF16. `count = M * kRank` is always a multiple of 4096, so float4/uint2 vectorization is
// exact and 16-byte aligned.
static __global__ void quantize_w8a8_finalize_kernel(float const *__restrict__ lora_scratch,
                                                     cutlass::bfloat16_t *__restrict__ lora_act,
                                                     int64_t count, int splits) {
  const int64_t vec_count = count >> 2;
  const int64_t vidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vidx < vec_count) {
    auto const *src = reinterpret_cast<float4 const *>(lora_scratch);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
      const float4 v = src[static_cast<int64_t>(s) * vec_count + vidx];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    uint2 packed;
    auto *halves = reinterpret_cast<__nv_bfloat162 *>(&packed);
    halves[0] = __float22bfloat162_rn(make_float2(acc.x, acc.y));
    halves[1] = __float22bfloat162_rn(make_float2(acc.z, acc.w));
    reinterpret_cast<uint2 *>(lora_act)[vidx] = packed;
  }
}

// Deterministic reduction of the per-tile partial row maxima emitted by the fused GEMM
// epilogues. Real rows use the exact same clamp + division as the amax kernel, so the scales
// match a producer run without the partial buffer bit for bit; padded rows get eps/448.
// Each block reduces 32 rows with eight partial-chunk workers so the 192 partials are read
// coalesced with 8x the parallelism of a single-thread-per-row loop.
template <bool kCombine>
__device__ __forceinline__ void partial_amax_reduce_body(float const *__restrict__ partial,
                                                         float *__restrict__ ascales,
                                                         int n_partials, int M_in, int M) {
  constexpr int kChunkWorkers = kW8A8QuantThreads / 32;
  const int lane = threadIdx.x % 32;
  const int y = threadIdx.x / 32;
  const int m = static_cast<int>(blockIdx.x) * 32 + lane;
  float local = 0.0f;
  if (m < M_in) {
    for (int i = y; i < n_partials; i += kChunkWorkers) {
      local = fmaxf(local, partial[static_cast<int64_t>(i) * M + m]);
    }
  }
  __shared__ float scratch[kChunkWorkers][32];
  scratch[y][lane] = local;
  __syncthreads();
  if (y == 0 && m < M) {
    if (m >= M_in) {
      ascales[m] = kW8A8QuantEps / 448.0f;
    } else {
      float max_t = 0.0f;
#pragma unroll
      for (int j = 0; j < kChunkWorkers; ++j) {
        max_t = fmaxf(max_t, scratch[j][lane]);
      }
      const float ascale = fmaxf(max_t, kW8A8QuantEps) / 448.0f;
      if constexpr (kCombine) {
        ascales[m] = fmaxf(ascales[m], ascale);
      } else {
        ascales[m] = ascale;
      }
    }
  }
}

static __global__ void __launch_bounds__(kW8A8QuantThreads, 1)
  reduce_partial_amax_kernel(float const *__restrict__ partial, float *__restrict__ ascales,
                             int n_partials, int M_in, int M) {
  partial_amax_reduce_body<false>(partial, ascales, n_partials, M_in, M);
}

static __global__ void __launch_bounds__(kW8A8QuantThreads, 1)
  combine_concat_amax_kernel(float *__restrict__ ascales, float const *__restrict__ partial,
                             int n_partials, int M_in, int M) {
  partial_amax_reduce_body<true>(partial, ascales, n_partials, M_in, M);
}

/// Number of active K splits for the fused producer: fills one full GPU wave (no tail wave at 1
/// CTA/SM), caps small-M split depth at 32 to bound finalize cost, and guarantees every launched
/// split covers at least one K tile.
inline int w8a8_quant_k_splits(int M, int K) {
  const int row_blocks = std::max(1, M / kW8A8QuantBM);
  const int nKt = std::max(1, K / kW8A8QuantBK);
  const int target = std::max(1, getCurrentDeviceProperties()->multiProcessorCount / row_blocks);
  const int splits = std::max(1, std::min({nKt, target, 32}));
  const int tiles_per_split = (nKt + splits - 1) / splits;
  return (nKt + tiles_per_split - 1) / tiles_per_split;
}

/**
 * Launch the fused activation producer for one rank.
 *
 * :param input: BF16 activation [M,K].
 * :param smooth: BF16 per-input-channel divisor [K].
 * :param lora_down: BF16 [rank,K] down projection already divided by smooth; null for rank 0.
 * :param output: E4M3 destination [M,K].
 * :param ascales: FP32 per-token scales [M].
 * :param lora_act: BF16 LoRA-down output [M,rank]; null for rank 0.
 * :param M: Row count, a multiple of 128.
 * :param K: Channel count, a multiple of 64.
 * :param stream: CUDA stream for the launch.
 */
template <int kRank, bool kIdentitySmooth>
void launch_quantize_w8a8(void const *input, void const *smooth, void const *lora_down,
                          void *output, float *ascales, void *lora_act, float *lora_scratch,
                          int M_in, int M, int K, cudaStream_t stream,
                          float const *partial_amax = nullptr, int n_partials = 0) {
  using Traits = W8A8QuantTraits<kRank>;
  // Rank 0 has no D to reduce, so it always splits K for the extra CTAs; ranked runs split exactly
  // when the dispatcher supplied the FP32 scratch that the finalize pass reduces.
  const int splits = kRank > 0 && lora_scratch == nullptr ? 1 : w8a8_quant_k_splits(M, K);
  float *scratch = splits > 1 ? lora_scratch : nullptr;
  const int nKt = K / kW8A8QuantBK;
  const int tiles_per_split = (nKt + splits - 1) / splits;
  if (partial_amax != nullptr) {
    const int blocks = (M + 31) / 32;
    reduce_partial_amax_kernel<<<blocks, kW8A8QuantThreads, 0, stream>>>(partial_amax, ascales,
                                                                         n_partials, M_in, M);
  } else {
    const int amax_blocks = (M + (kW8A8QuantThreads / 32) - 1) / (kW8A8QuantThreads / 32);
    quantize_w8a8_amax_kernel<kIdentitySmooth><<<amax_blocks, kW8A8QuantThreads, 0, stream>>>(
      static_cast<cutlass::bfloat16_t const *>(input),
      static_cast<cutlass::bfloat16_t const *>(smooth), ascales, M_in, M, K);
  }
  quantize_w8a8_kernel<kRank, kIdentitySmooth>
    <<<dim3(M / kW8A8QuantBM, splits), kW8A8QuantThreads, Traits::kSmemBytes, stream>>>(
      static_cast<cutlass::bfloat16_t const *>(input),
      static_cast<cutlass::bfloat16_t const *>(smooth),
      static_cast<cutlass::bfloat16_t const *>(lora_down), static_cast<uint8_t *>(output), ascales,
      static_cast<cutlass::bfloat16_t *>(lora_act), scratch, M_in, K, tiles_per_split);
  if (kRank > 0 && splits > 1) {
    const int64_t count = static_cast<int64_t>(M) * kRank;
    const int blocks = static_cast<int>(((count >> 2) + kW8A8QuantThreads - 1) / kW8A8QuantThreads);
    quantize_w8a8_finalize_kernel<<<blocks, kW8A8QuantThreads, 0, stream>>>(
      lora_scratch, static_cast<cutlass::bfloat16_t *>(lora_act), count, splits);
  }
}

/**
 * Launch the D-only producer: computes the BF16 LoRA-down term with the exact same tile loop,
 * split-K schedule and finalize order as the full producer, skipping quantization entirely.
 *
 * :param input: BF16 activation [M_in,K].
 * :param lora_down: BF16 [rank,K] down projection.
 * :param lora_act: BF16 destination [M,rank].
 * :param lora_scratch: Optional FP32 [splits,M,rank] scratch.
 * :param M_in: Logical rows; M: padded rows, a multiple of 128; K: a multiple of 64.
 * :param stream: CUDA stream for the launch.
 */
template <int kRank>
void launch_lora_down_w8a8(void const *input, void const *lora_down, void *lora_act,
                           float *lora_scratch, int M_in, int M, int K, cudaStream_t stream) {
  using Traits = W8A8QuantTraits<kRank>;
  const int splits = lora_scratch == nullptr ? 1 : w8a8_quant_k_splits(M, K);
  float *scratch = splits > 1 ? lora_scratch : nullptr;
  const int nKt = K / kW8A8QuantBK;
  const int tiles_per_split = (nKt + splits - 1) / splits;
  quantize_w8a8_kernel<kRank, true, false>
    <<<dim3(M / kW8A8QuantBM, splits), kW8A8QuantThreads, Traits::kSmemBytes, stream>>>(
      static_cast<cutlass::bfloat16_t const *>(input), nullptr,
      static_cast<cutlass::bfloat16_t const *>(lora_down), nullptr, nullptr,
      static_cast<cutlass::bfloat16_t *>(lora_act), scratch, M_in, K, tiles_per_split);
  if (splits > 1) {
    const int64_t count = static_cast<int64_t>(M) * kRank;
    const int blocks = static_cast<int>(((count >> 2) + kW8A8QuantThreads - 1) / kW8A8QuantThreads);
    quantize_w8a8_finalize_kernel<<<blocks, kW8A8QuantThreads, 0, stream>>>(
      lora_scratch, static_cast<cutlass::bfloat16_t *>(lora_act), count, splits);
  }
}

/**
 * Launch the two-input concat producer for [input_a | input_b].
 *
 * :param input_a: BF16 [M_in,K_a]; input_b: BF16 [M,K_b]; lora_down: BF16 [rank,K_a+K_b].
 * :param output: E4M3 destination [M,K_a+K_b]; ascales: FP32 [M]; lora_act: BF16 [M,rank].
 * :param partial_b: FP32 [n_partials,M] partial row maxima of input_b.
 * :param stream: CUDA stream for the launch.
 */
template <int kRank>
void launch_quantize_w8a8_concat(void const *input_a, void const *input_b, void const *lora_down,
                                 void *output, float *ascales, void *lora_act, float *lora_scratch,
                                 float const *partial_b, int n_partials, int M_in, int M, int K_a,
                                 int K_b, cudaStream_t stream) {
  using Traits = W8A8QuantTraits<kRank>;
  const int K = K_a + K_b;
  const int splits = kRank > 0 && lora_scratch == nullptr ? 1 : w8a8_quant_k_splits(M, K);
  float *scratch = splits > 1 ? lora_scratch : nullptr;
  const int nKt = K / kW8A8QuantBK;
  const int tiles_per_split = (nKt + splits - 1) / splits;
  const int amax_blocks = (M + (kW8A8QuantThreads / 32) - 1) / (kW8A8QuantThreads / 32);
  quantize_w8a8_amax_kernel<true><<<amax_blocks, kW8A8QuantThreads, 0, stream>>>(
    static_cast<cutlass::bfloat16_t const *>(input_a), nullptr, ascales, M_in, M, K_a);
  const int blocks = (M + 31) / 32;
  combine_concat_amax_kernel<<<blocks, kW8A8QuantThreads, 0, stream>>>(ascales, partial_b,
                                                                       n_partials, M_in, M);
  quantize_w8a8_concat_kernel<kRank>
    <<<dim3(M / kW8A8QuantBM, splits), kW8A8QuantThreads, Traits::kSmemBytes, stream>>>(
      static_cast<cutlass::bfloat16_t const *>(input_a),
      static_cast<cutlass::bfloat16_t const *>(input_b),
      static_cast<cutlass::bfloat16_t const *>(lora_down), static_cast<uint8_t *>(output), ascales,
      static_cast<cutlass::bfloat16_t *>(lora_act), scratch, M_in, K_a, K_b, tiles_per_split);
  if (kRank > 0 && splits > 1) {
    const int64_t count = static_cast<int64_t>(M) * kRank;
    const int fblocks =
      static_cast<int>(((count >> 2) + kW8A8QuantThreads - 1) / kW8A8QuantThreads);
    quantize_w8a8_finalize_kernel<<<fblocks, kW8A8QuantThreads, 0, stream>>>(
      lora_scratch, static_cast<cutlass::bfloat16_t *>(lora_act), count, splits);
  }
}

}  // namespace svdq::cute_kernels
