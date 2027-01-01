#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <cstdint>

#include "fp4.h"
#include "quantize.cuh"

/*
 * NVFP4 activation/weight quantization, bit-level recipe and kernel dispatch.
 * ==========================================================================
 *
 * Input x is a contiguous BF16 tensor [R,K]. Output qdata is [R,K/2] with two
 * E2M1 values per byte; the even-K value occupies the low nibble and the odd-K
 * value the high nibble. Every 16 input values form one scale group.
 *
 * Level 1 (production default)
 * ----------------------------
 * For each row r:
 *
 *   amax_r       = max_k |x[r,k]|
 *   global_r     = FP32(amax_r / 2688)             // 2688 = 448 * 6
 *   inv_global_r = global_r > 0 ? FP32(1/global_r) : 0
 *   xn[r,k]      = FP32(x[r,k] * inv_global_r)
 *
 * For each group g of 16 values:
 *
 *   block_raw    = max_{k in g} |xn[r,k]|
 *   block_byte   = UE4M3_satfinite(block_raw / 6)
 *   block_fp32   = FP32(UE4M3(block_byte))
 *   inv_block    = block_fp32 > 0 ? FP32(1/block_fp32) : 0
 *   q[r,k]       = E2M1_RNE_satfinite(xn[r,k] * inv_block)
 *
 * The reciprocal after UE4M3 rounding is essential. Using 1/block_raw instead
 * changes values near E2M1 rounding boundaries and breaks qdata bit equality.
 * All arithmetic above uses the explicitly rounded CUDA operations shown in the
 * kernels (__fmul_rn/__fdiv_rn); this is why --use_fast_math is not accepted as
 * a license to change the recipe. A zero row or zero group produces zero scale
 * and zero qdata, without a meaningful division by zero.
 *
 * With level1=false, global scales are empty and inv_global=1. Only the per-16
 * UE4M3 scale and E2M1 conversion remain. This mode is for isolated GEMM tests,
 * not for NVFP4Linear's two-level production recipe.
 *
 * Canonical scale storage
 * -----------------------
 * R is padded to a multiple of 128. For group index s=k/16 and nb_k=K/64:
 *
 *   offset = (r/128)*nb_k*512 + (s/4)*512
 *            + (r%32)*16 + ((r/32)%4)*4 + (s%4)
 *
 * A 128x4 scale atom therefore occupies 512 bytes. This is the layout expected
 * by CUTLASS's block-scaled collective, not a plain [R,K/16] row-major tensor.
 * Padding scales must be zero; qdata exists only for logical rows.
 *
 * Kernel variants
 * ---------------
 * row_amax_fp4_kernel: eight warps per CTA, each warp reduces one row with
 *   128-bit BF16 loads and shuffle reduction, then writes global_r.
 * quantize_fp4_kernel: one thread per 16-value group. It performs two Vec8BF16
 *   loads, the scale conversion, eight packed-byte stores via one uint2 write,
 *   and explicit zero writes for padded scale rows.
 * quantize_fp4_fused_kernel: one CTA owns a padded row for the aligned K
 *   whitelist (3072, 4096, 6144, 8192, 9216, 12288, 15360). Every thread owns
 *   one or two K16 groups: pass 1 loads the row once and keeps its BF16 groups
 *   in registers while recording the row maximum. After a CTA reduction
 *   computes global_r, pass 2 quantizes the register-cached groups and writes
 *   one 8-byte qdata vector plus one UE4M3 scale byte per group. It removes
 *   the row-amax launch and the second global read. The grid covers padded_rows
 *   so every scale byte, including padding rows, is written by the kernel and
 *   no cudaMemsetAsync is needed. Other K values retain the two kernels because
 *   their measured latency is better or equal.
 */

namespace cache_dit::fp4 {
namespace {

// Eight independent warps per CTA reduce eight rows. Each lane reads eight BF16
// values per iteration (16 bytes), so the loop is both coalesced and aligned.
// The final shuffle tree leaves max(|row|) in every lane; lane zero performs the
// single FP32 division by 2688. No qdata or block scales are touched here.
__global__ void row_amax_fp4_kernel(const __nv_bfloat16* __restrict__ input,
                                    float* __restrict__ global_scales, int rows, int cols) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const __nv_bfloat16* src = input + static_cast<size_t>(row) * cols;
  float amax = 0.0f;
  for (int col = lane * 8; col < cols; col += 32 * 8) {
    const Vec8BF16 value = *reinterpret_cast<const Vec8BF16*>(src + col);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      amax = fmaxf(amax, fabsf(__bfloat162float(value.elem[i])));
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
  }
  if (lane == 0) {
    global_scales[row] = __fdiv_rn(amax, kFp4ScaleMax);
  }
}

// Fused single-pass schedule (one kernel, not one global-memory pass):
//   [load K16 groups into registers + row max] -> [CTA global scale]
//   -> [register cache + UE4M3/E2M1 + packed stores].
// Each thread owns one or two K16 groups, so the BF16 values stay in
// registers and only a tiny static shared buffer carries the per-warp maxima
// and inv_global. The two __syncthreads calls are required: first publish all
// warp maxima before deriving the row scale, then publish inv_global before
// any thread quantizes. No global row-amax roundtrip exists.
// Padding rows of the padded grid own no qdata or global scale. They only
// write zero into their canonical scale bytes, which completes the buffer
// without a separate cudaMemsetAsync.
__device__ __forceinline__ void zero_padding_row_scales(uint8_t* scales_bytes, int row, int kChunks,
                                                        int tid, int kThreads) {
  for (int chunk = tid; chunk < kChunks; chunk += kThreads) {
    *reinterpret_cast<uint32_t*>(scales_bytes + sf_byte_offset(row, chunk * 4, kChunks)) = 0u;
  }
}

template <int kK, int kThreads>
__global__ void __launch_bounds__(kThreads, 1)
  quantize_fp4_fused_kernel(const __nv_bfloat16* __restrict__ input,
                            cutlass::float_e2m1_t* __restrict__ qdata,
                            cutlass::float_ue4m3_t* __restrict__ block_scales,
                            float* __restrict__ global_scales, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kChunks = kK / 64;
  constexpr int kGroups = kK / kSFVec;
  constexpr int kWarps = kThreads / 32;
  constexpr int kIters = (kGroups + kThreads - 1) / kThreads;
  __shared__ float warp_amax[kWarps];
  __shared__ float row_inv_global;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  auto* scales_bytes = reinterpret_cast<uint8_t*>(block_scales);
  if (row >= rows) {
    zero_padding_row_scales(scales_bytes, row, kChunks, tid, kThreads);
    return;
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const auto* input_row = input + static_cast<size_t>(row) * kK;

  Vec8BF16 cached[kIters][2];
  float thread_amax = 0.0f;
#pragma unroll
  for (int iter = 0; iter < kIters; ++iter) {
    const int group = tid + iter * kThreads;
    if (group < kGroups) {
      const int col = group * kSFVec;
      cached[iter][0] = *reinterpret_cast<const Vec8BF16*>(input_row + col);
      cached[iter][1] = *reinterpret_cast<const Vec8BF16*>(input_row + col + 8);
#pragma unroll
      for (int vec = 0; vec < 2; ++vec) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          thread_amax = fmaxf(thread_amax, fabsf(__bfloat162float(cached[iter][vec].elem[j])));
        }
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    thread_amax = fmaxf(thread_amax, __shfl_xor_sync(0xffffffff, thread_amax, offset));
  }
  if (lane == 0) {
    warp_amax[warp] = thread_amax;
  }
  __syncthreads();
  if (tid == 0) {
    float amax = warp_amax[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
      amax = fmaxf(amax, warp_amax[w]);
    }
    const float global_scale = __fdiv_rn(amax, kFp4ScaleMax);
    const float inv_global = global_scale > 0.0f ? __fdiv_rn(1.0f, global_scale) : 0.0f;
    global_scales[row] = global_scale;
    row_inv_global = inv_global;
  }
  __syncthreads();
  const float inv_global = row_inv_global;
  auto* qdata_row = reinterpret_cast<uint8_t*>(qdata) + static_cast<size_t>(row) * (kK / 2);

#pragma unroll
  for (int iter = 0; iter < kIters; ++iter) {
    const int group = tid + iter * kThreads;
    if (group < kGroups) {
      float values[kSFVec];
      float normalized_amax = 0.0f;
#pragma unroll
      for (int vec = 0; vec < 2; ++vec) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int index = vec * 8 + j;
          values[index] = __fmul_rn(__bfloat162float(cached[iter][vec].elem[j]), inv_global);
          normalized_amax = fmaxf(normalized_amax, fabsf(values[index]));
        }
      }
      const unsigned char scale_byte = cvt_f2_to_ue4m3(__fdiv_rn(normalized_amax, kE2M1Max));
      const float block_fp32 = cvt_ue4m3_to_f32(scale_byte);
      const float inv_block = block_fp32 > 0.0f ? __fdiv_rn(1.0f, block_fp32) : 0.0f;
      uint32_t words[2] = {0u, 0u};
#pragma unroll
      for (int index = 0; index < kSFVec; ++index) {
        float v = __fmul_rn(values[index], inv_block);
        v = fminf(fmaxf(v, -kE2M1Max), kE2M1Max);
        words[index / 8] |= static_cast<uint32_t>(cvt_f2_to_e2m1x2(v, v) & 0xF)
                            << ((index % 8) * 4);
      }
      *reinterpret_cast<uint2*>(qdata_row + group * 8) = make_uint2(words[0], words[1]);
      scales_bytes[sf_byte_offset(row, group, kChunks)] = scale_byte;
    }
  }
#endif
}

// Generic group kernel. The grid also covers scale-padding rows; those rows
// return immediately after writing zero, while logical rows read two Vec8BF16
// fragments and produce exactly 16 E2M1 values (8 packed bytes). Keeping the
// padding write in this kernel avoids a separate scale memset on either the
// generic or the fused K path.
template <bool kLevel1>
__global__ void quantize_fp4_kernel(const __nv_bfloat16* __restrict__ input,
                                    cutlass::float_e2m1_t* __restrict__ qdata,
                                    cutlass::float_ue4m3_t* __restrict__ block_scales,
                                    const float* __restrict__ global_scales, int rows, int cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const int groups_per_row = cols / kSFVec;
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  const int padded_rows = (rows + kRowBlock - 1) / kRowBlock * kRowBlock;
  if (group >= padded_rows * groups_per_row) {
    return;
  }
  const int row = group / groups_per_row;
  const int group_in_row = group % groups_per_row;
  const int col = group_in_row * kSFVec;
  const int nb_k = cols / 64;

  if (row >= rows) {
    block_scales[sf_byte_offset(row, group_in_row, nb_k)] = cutlass::float_ue4m3_t::bitcast(0);
    return;
  }

  float inv_global = 1.0f;
  if constexpr (kLevel1) {
    const float scale = global_scales[row];
    inv_global = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
  }

  const __nv_bfloat16* src = input + static_cast<size_t>(row) * cols + col;
  const Vec8BF16 v0 = *reinterpret_cast<const Vec8BF16*>(src);
  const Vec8BF16 v1 = *reinterpret_cast<const Vec8BF16*>(src + 8);
  float values[kSFVec];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a = __bfloat162float(v0.elem[i]) * inv_global;
    const float b = __bfloat162float(v1.elem[i]) * inv_global;
    values[i] = a;
    values[i + 8] = b;
    amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
  }

  const unsigned char scale_byte = cvt_f2_to_ue4m3(__fdiv_rn(amax, kE2M1Max));
  const float scale_value = cvt_ue4m3_to_f32(scale_byte);
  const float inv_block = scale_value > 0.0f ? __fdiv_rn(1.0f, scale_value) : 0.0f;
  block_scales[sf_byte_offset(row, group_in_row, nb_k)] =
    cutlass::float_ue4m3_t::bitcast(scale_byte);

  uint2 packed;
  auto* bytes = reinterpret_cast<unsigned char*>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    bytes[i] = cvt_f2_to_e2m1x2(values[2 * i + 1] * inv_block, values[2 * i] * inv_block);
  }
  *reinterpret_cast<uint2*>(reinterpret_cast<unsigned char*>(qdata) +
                            static_cast<size_t>(row) * (cols / 2) + group_in_row * 8) = packed;
#else
  asm volatile("trap;");
#endif
}

struct SwigluInput {
  const __nv_bfloat16* value;
  const __nv_bfloat16* gate;
  int input_cols;
  int cols;

  // Preserve the model's BF16 operation order: SiLU is rounded before the
  // multiplication, and the product is rounded again before FP4 amax/packing.
  __device__ __forceinline__ Vec8BF16 load8(int row, int col) const {
    const Vec8BF16 values =
      *reinterpret_cast<const Vec8BF16*>(value + static_cast<size_t>(row) * input_cols + col);
    const __nv_bfloat16* gate_row = gate == nullptr
                                      ? value + static_cast<size_t>(row) * input_cols + cols
                                      : gate + static_cast<size_t>(row) * cols;
    const Vec8BF16 gates = *reinterpret_cast<const Vec8BF16*>(gate_row + col);
    Vec8BF16 result;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float g = __bfloat162float(gates.elem[i]);
      const float silu = __fdiv_rn(g, 1.0f + expf(-g));
      const __nv_bfloat16 silu_bf16 = __float2bfloat16_rn(silu);
      const float product =
        __fmul_rn(__bfloat162float(values.elem[i]), __bfloat162float(silu_bf16));
      result.elem[i] = __float2bfloat16_rn(product);
    }
    return result;
  }
};

// SwiGLU counterpart of the fused one-CTA-per-row producer. Each thread owns
// one or more K16 groups and keeps the gated BF16 values in registers, then
// reduces and packs with the same rounding sequence as the plain fused kernel.
// Padding rows only zero their scale bytes.
template <int kK, int kThreads>
__global__ void __launch_bounds__(kThreads, 1)
  quantize_swiglu_fp4_fused_kernel(SwigluInput input, cutlass::float_e2m1_t* __restrict__ qdata,
                                   cutlass::float_ue4m3_t* __restrict__ block_scales,
                                   float* __restrict__ global_scales, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kChunks = kK / 64;
  constexpr int kGroups = kK / kSFVec;
  constexpr int kWarps = kThreads / 32;
  constexpr int kIters = (kGroups + kThreads - 1) / kThreads;
  __shared__ float warp_amax[kWarps];
  __shared__ float row_inv_global;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  auto* scales_bytes = reinterpret_cast<uint8_t*>(block_scales);
  if (row >= rows) {
    zero_padding_row_scales(scales_bytes, row, kChunks, tid, kThreads);
    return;
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;

  Vec8BF16 cached[kIters][2];
  float thread_amax = 0.0f;
#pragma unroll
  for (int iter = 0; iter < kIters; ++iter) {
    const int group = tid + iter * kThreads;
    if (group < kGroups) {
      const int col = group * kSFVec;
      cached[iter][0] = input.load8(row, col);
      cached[iter][1] = input.load8(row, col + 8);
#pragma unroll
      for (int vec = 0; vec < 2; ++vec) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          thread_amax = fmaxf(thread_amax, fabsf(__bfloat162float(cached[iter][vec].elem[j])));
        }
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    thread_amax = fmaxf(thread_amax, __shfl_xor_sync(0xffffffff, thread_amax, offset));
  }
  if (lane == 0) {
    warp_amax[warp] = thread_amax;
  }
  __syncthreads();
  if (tid == 0) {
    float amax = warp_amax[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
      amax = fmaxf(amax, warp_amax[w]);
    }
    const float global_scale = __fdiv_rn(amax, kFp4ScaleMax);
    const float inv_global = global_scale > 0.0f ? __fdiv_rn(1.0f, global_scale) : 0.0f;
    global_scales[row] = global_scale;
    row_inv_global = inv_global;
  }
  __syncthreads();
  const float inv_global = row_inv_global;
  auto* qdata_row = reinterpret_cast<uint8_t*>(qdata) + static_cast<size_t>(row) * (kK / 2);

#pragma unroll
  for (int iter = 0; iter < kIters; ++iter) {
    const int group = tid + iter * kThreads;
    if (group < kGroups) {
      float values[kSFVec];
      float normalized_amax = 0.0f;
#pragma unroll
      for (int vec = 0; vec < 2; ++vec) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int index = vec * 8 + j;
          values[index] = __fmul_rn(__bfloat162float(cached[iter][vec].elem[j]), inv_global);
          normalized_amax = fmaxf(normalized_amax, fabsf(values[index]));
        }
      }
      const unsigned char scale_byte = cvt_f2_to_ue4m3(__fdiv_rn(normalized_amax, kE2M1Max));
      const float block_fp32 = cvt_ue4m3_to_f32(scale_byte);
      const float inv_block = block_fp32 > 0.0f ? __fdiv_rn(1.0f, block_fp32) : 0.0f;
      uint32_t words[2] = {0u, 0u};
#pragma unroll
      for (int index = 0; index < kSFVec; ++index) {
        float v = __fmul_rn(values[index], inv_block);
        v = fminf(fmaxf(v, -kE2M1Max), kE2M1Max);
        words[index / 8] |= static_cast<uint32_t>(cvt_f2_to_e2m1x2(v, v) & 0xF)
                            << ((index % 8) * 4);
      }
      *reinterpret_cast<uint2*>(qdata_row + group * 8) = make_uint2(words[0], words[1]);
      scales_bytes[sf_byte_offset(row, group, kChunks)] = scale_byte;
    }
  }
#endif
}

__global__ void row_amax_swiglu_fp4_kernel(SwigluInput input, float* __restrict__ global_scales,
                                           int rows) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  float amax = 0.0f;
  for (int col = lane * 8; col < input.cols; col += 32 * 8) {
    const Vec8BF16 value = input.load8(row, col);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      amax = fmaxf(amax, fabsf(__bfloat162float(value.elem[i])));
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
  }
  if (lane == 0) {
    global_scales[row] = __fdiv_rn(amax, kFp4ScaleMax);
  }
}

template <bool kLevel1>
__global__ void quantize_swiglu_fp4_kernel(SwigluInput input,
                                           cutlass::float_e2m1_t* __restrict__ qdata,
                                           cutlass::float_ue4m3_t* __restrict__ block_scales,
                                           const float* __restrict__ global_scales, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const int cols = input.cols;
  const int groups_per_row = cols / kSFVec;
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  const int padded_rows = (rows + kRowBlock - 1) / kRowBlock * kRowBlock;
  if (group >= padded_rows * groups_per_row) {
    return;
  }
  const int row = group / groups_per_row;
  const int group_in_row = group % groups_per_row;
  const int col = group_in_row * kSFVec;
  const int nb_k = cols / 64;

  if (row >= rows) {
    block_scales[sf_byte_offset(row, group_in_row, nb_k)] = cutlass::float_ue4m3_t::bitcast(0);
    return;
  }

  float inv_global = 1.0f;
  if constexpr (kLevel1) {
    const float scale = global_scales[row];
    inv_global = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
  }

  const Vec8BF16 v0 = input.load8(row, col);
  const Vec8BF16 v1 = input.load8(row, col + 8);
  float values[kSFVec];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a = __fmul_rn(__bfloat162float(v0.elem[i]), inv_global);
    const float b = __fmul_rn(__bfloat162float(v1.elem[i]), inv_global);
    values[i] = a;
    values[i + 8] = b;
    amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
  }

  const unsigned char scale_byte = cvt_f2_to_ue4m3(__fdiv_rn(amax, kE2M1Max));
  const float scale_value = cvt_ue4m3_to_f32(scale_byte);
  const float inv_block = scale_value > 0.0f ? __fdiv_rn(1.0f, scale_value) : 0.0f;
  block_scales[sf_byte_offset(row, group_in_row, nb_k)] =
    cutlass::float_ue4m3_t::bitcast(scale_byte);

  uint2 packed;
  auto* bytes = reinterpret_cast<unsigned char*>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    bytes[i] = cvt_f2_to_e2m1x2(__fmul_rn(values[2 * i + 1], inv_block),
                                __fmul_rn(values[2 * i], inv_block));
  }
  *reinterpret_cast<uint2*>(reinterpret_cast<unsigned char*>(qdata) +
                            static_cast<size_t>(row) * (cols / 2) + group_in_row * 8) = packed;
#else
  asm volatile("trap;");
#endif
}

void check_runtime_device(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_cuda(), "FP4 operators require CUDA tensors.");
  TORCH_CHECK(tensor.get_device() >= 0, "FP4 operators require a concrete CUDA device.");
  const cudaDeviceProp* properties = at::cuda::getDeviceProperties(tensor.get_device());
  TORCH_CHECK(properties->major == 12,
              "cache-dit native NVFP4 kernels require sm120; this device is sm", properties->major,
              properties->minor, ". Use --quantize-backend torchao on this device.");
}

void check_quantize_inputs(const at::Tensor& input, const at::Tensor& qdata,
                           const at::Tensor& block_scales, const at::Tensor& global_scales,
                           bool level1) {
  check_runtime_device(input);
  TORCH_CHECK(input.scalar_type() == at::kBFloat16, "fp4_quantize expects bfloat16 input.");
  TORCH_CHECK(input.dim() == 2, "fp4_quantize expects a 2D input.");
  TORCH_CHECK(input.is_contiguous(), "fp4_quantize expects contiguous input.");
  TORCH_CHECK(qdata.is_cuda() && block_scales.is_cuda() && global_scales.is_cuda(),
              "fp4_quantize outputs must be CUDA tensors.");
  TORCH_CHECK(qdata.device() == input.device() && block_scales.device() == input.device() &&
                global_scales.device() == input.device(),
              "fp4_quantize expects every tensor on one device.");
  TORCH_CHECK(qdata.scalar_type() == at::kFloat4_e2m1fn_x2,
              "fp4_quantize qdata must be float4_e2m1fn_x2.");
  TORCH_CHECK(block_scales.scalar_type() == at::kFloat8_e4m3fn,
              "fp4_quantize block scales must be float8_e4m3fn.");
  TORCH_CHECK(global_scales.scalar_type() == at::kFloat,
              "fp4_quantize global scales must be float32.");
  TORCH_CHECK(
    qdata.is_contiguous() && block_scales.is_contiguous() && global_scales.is_contiguous(),
    "fp4_quantize expects contiguous outputs.");

  const int64_t rows = input.size(0);
  const int64_t cols = input.size(1);
  TORCH_CHECK(rows > 0 && cols > 0, "fp4_quantize does not accept empty input.");
  TORCH_CHECK(cols % 64 == 0, "fp4_quantize requires K to be a multiple of 64.");
  TORCH_CHECK(rows <= INT32_MAX && cols <= INT32_MAX, "fp4_quantize dimensions must fit in int32.");
  TORCH_CHECK(qdata.dim() == 2 && qdata.size(0) == rows && qdata.size(1) == cols / 2,
              "fp4_quantize qdata shape must be [R, K / 2].");
  TORCH_CHECK(block_scales.numel() == static_cast<int64_t>(sf_buffer_bytes(rows, cols)),
              "fp4_quantize block scale buffer has an invalid size.");
  TORCH_CHECK(global_scales.dim() == 1 && global_scales.numel() == (level1 ? rows : 0),
              "fp4_quantize global scales must be [R] with level1, or empty without it.");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(qdata.data_ptr()) % 16 == 0,
              "fp4_quantize requires 16-byte aligned input and qdata.");
}

template <int kK, int kThreads>
void launch_fused_fp4(const __nv_bfloat16* src, cutlass::float_e2m1_t* packed,
                      cutlass::float_ue4m3_t* scales, float* global, int rows, int padded_rows,
                      cudaStream_t stream) {
  quantize_fp4_fused_kernel<kK, kThreads>
    <<<padded_rows, kThreads, 0, stream>>>(src, packed, scales, global, rows);
}

// Column whitelist for the fused producer. Each case picks the thread count
// that assigns one or two K16 groups to every thread. The kernel owns the
// padded grid, so padding rows zero their own canonical scale bytes and every
// other K keeps the two-kernel path.
bool launch_fused_fp4_for_cols(int cols, const __nv_bfloat16* src, cutlass::float_e2m1_t* packed,
                               cutlass::float_ue4m3_t* scales, float* global, int rows,
                               int padded_rows, cudaStream_t stream) {
  switch (cols) {
    case 3072:
      launch_fused_fp4<3072, 192>(src, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 4096:
      launch_fused_fp4<4096, 256>(src, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 6144:
      launch_fused_fp4<6144, 384>(src, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 8192:
      launch_fused_fp4<8192, 256>(src, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 9216:
      launch_fused_fp4<9216, 288>(src, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 12288:
      launch_fused_fp4<12288, 384>(src, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 15360:
      launch_fused_fp4<15360, 512>(src, packed, scales, global, rows, padded_rows, stream);
      return true;
    default:
      return false;
  }
}

template <int kK, int kThreads>
void launch_fused_swiglu_fp4(SwigluInput input, cutlass::float_e2m1_t* packed,
                             cutlass::float_ue4m3_t* scales, float* global, int rows,
                             int padded_rows, cudaStream_t stream) {
  quantize_swiglu_fp4_fused_kernel<kK, kThreads>
    <<<padded_rows, kThreads, 0, stream>>>(input, packed, scales, global, rows);
}

bool launch_fused_swiglu_fp4_for_cols(SwigluInput input, cutlass::float_e2m1_t* packed,
                                      cutlass::float_ue4m3_t* scales, float* global, int rows,
                                      int padded_rows, cudaStream_t stream) {
  switch (input.cols) {
    case 3072:
      launch_fused_swiglu_fp4<3072, 192>(input, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 4096:
      launch_fused_swiglu_fp4<4096, 256>(input, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 6144:
      launch_fused_swiglu_fp4<6144, 384>(input, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 8192:
      launch_fused_swiglu_fp4<8192, 256>(input, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 9216:
      launch_fused_swiglu_fp4<9216, 288>(input, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 12288:
      launch_fused_swiglu_fp4<12288, 384>(input, packed, scales, global, rows, padded_rows, stream);
      return true;
    case 15360:
      launch_fused_swiglu_fp4<15360, 512>(input, packed, scales, global, rows, padded_rows, stream);
      return true;
    default:
      return false;
  }
}

}  // namespace

void fp4_quantize(const at::Tensor& input, at::Tensor& qdata, at::Tensor& block_scales,
                  at::Tensor& global_scales, bool level1) {
  const c10::cuda::CUDAGuard device_guard(input.device());
  check_quantize_inputs(input, qdata, block_scales, global_scales, level1);
  const int rows = static_cast<int>(input.size(0));
  const int cols = static_cast<int>(input.size(1));
  const int padded_rows = (rows + kRowBlock - 1) / kRowBlock * kRowBlock;
  const int64_t total_groups = static_cast<int64_t>(padded_rows) * (cols / kSFVec);
  TORCH_CHECK(total_groups <= INT32_MAX, "fp4_quantize padded group count exceeds int32.");

  const auto* src = reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>());
  auto* packed = reinterpret_cast<cutlass::float_e2m1_t*>(qdata.data_ptr());
  auto* scales =
    reinterpret_cast<cutlass::float_ue4m3_t*>(block_scales.data_ptr<at::Float8_e4m3fn>());
  float* global = level1 ? global_scales.data_ptr<float>() : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (level1) {
    if (!launch_fused_fp4_for_cols(cols, src, packed, scales, global, rows, padded_rows, stream)) {
      row_amax_fp4_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(src, global, rows, cols);
      quantize_fp4_kernel<true>
        <<<(total_groups + 255) / 256, 256, 0, stream>>>(src, packed, scales, global, rows, cols);
    }
  } else {
    quantize_fp4_kernel<false>
      <<<(total_groups + 255) / 256, 256, 0, stream>>>(src, packed, scales, global, rows, cols);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp4_quantize_swiglu(const at::Tensor& value, const std::optional<at::Tensor>& gate,
                         at::Tensor& qdata, at::Tensor& block_scales, at::Tensor& global_scales,
                         bool level1) {
  check_runtime_device(value);
  TORCH_CHECK(value.scalar_type() == at::kBFloat16 && value.dim() == 2 && value.is_contiguous(),
              "fp4_quantize_swiglu expects a contiguous 2D bfloat16 value tensor.");
  TORCH_CHECK(qdata.is_cuda() && block_scales.is_cuda() && global_scales.is_cuda(),
              "fp4_quantize_swiglu outputs must be CUDA tensors.");
  TORCH_CHECK(qdata.device() == value.device() && block_scales.device() == value.device() &&
                global_scales.device() == value.device(),
              "fp4_quantize_swiglu expects every tensor on one device.");
  TORCH_CHECK(
    qdata.scalar_type() == at::kFloat4_e2m1fn_x2 && qdata.dim() == 2 && qdata.is_contiguous(),
    "fp4_quantize_swiglu qdata must be contiguous float4_e2m1fn_x2 [R,H/2].");
  TORCH_CHECK(block_scales.scalar_type() == at::kFloat8_e4m3fn && block_scales.is_contiguous(),
              "fp4_quantize_swiglu block scales must be contiguous float8_e4m3fn.");
  TORCH_CHECK(global_scales.scalar_type() == at::kFloat && global_scales.is_contiguous() &&
                global_scales.dim() == 1,
              "fp4_quantize_swiglu global scales must be contiguous float32.");

  const int64_t rows = value.size(0);
  const int64_t input_cols = value.size(1);
  const int64_t cols = qdata.size(1) * 2;
  TORCH_CHECK(rows > 0 && cols > 0 && qdata.size(0) == rows,
              "fp4_quantize_swiglu does not accept empty or mismatched outputs.");
  TORCH_CHECK(cols % 64 == 0, "fp4_quantize_swiglu requires H % 64 == 0.");
  TORCH_CHECK(rows <= INT32_MAX && cols <= INT32_MAX,
              "fp4_quantize_swiglu dimensions must fit in int32.");
  TORCH_CHECK(block_scales.numel() == static_cast<int64_t>(sf_buffer_bytes(rows, cols)),
              "fp4_quantize_swiglu block scale buffer has an invalid size.");
  TORCH_CHECK(global_scales.numel() == (level1 ? rows : 0),
              "fp4_quantize_swiglu global scales must be [R] with level1, or empty without it.");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(value.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(qdata.data_ptr()) % 16 == 0,
              "fp4_quantize_swiglu requires 16-byte aligned value and qdata.");

  const __nv_bfloat16* gate_ptr = nullptr;
  if (gate.has_value()) {
    const at::Tensor& gate_tensor = gate.value();
    TORCH_CHECK(gate_tensor.is_cuda() && gate_tensor.device() == value.device() &&
                  gate_tensor.scalar_type() == at::kBFloat16 && gate_tensor.dim() == 2 &&
                  gate_tensor.is_contiguous() && gate_tensor.size(0) == rows &&
                  gate_tensor.size(1) == cols,
                "fp4_quantize_swiglu gate must be contiguous BF16 [R,H] on the value device.");
    TORCH_CHECK(input_cols == cols, "A separate FP4 SwiGLU gate expects value [R,H].");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(gate_tensor.data_ptr()) % 16 == 0,
                "fp4_quantize_swiglu gate must be 16-byte aligned.");
    gate_ptr = reinterpret_cast<const __nv_bfloat16*>(gate_tensor.data_ptr<at::BFloat16>());
  } else {
    TORCH_CHECK(input_cols == 2 * cols, "fp4_quantize_swiglu without gate expects value [R,2H].");
  }

  const c10::cuda::CUDAGuard device_guard(value.device());
  const int padded_rows = (rows + kRowBlock - 1) / kRowBlock * kRowBlock;
  const int64_t total_groups = static_cast<int64_t>(padded_rows) * (cols / kSFVec);
  TORCH_CHECK(total_groups <= INT32_MAX, "fp4_quantize_swiglu padded group count exceeds int32.");
  SwigluInput input{
    reinterpret_cast<const __nv_bfloat16*>(value.data_ptr<at::BFloat16>()),
    gate_ptr,
    static_cast<int>(input_cols),
    static_cast<int>(cols),
  };
  auto* packed = reinterpret_cast<cutlass::float_e2m1_t*>(qdata.data_ptr());
  auto* scales =
    reinterpret_cast<cutlass::float_ue4m3_t*>(block_scales.data_ptr<at::Float8_e4m3fn>());
  float* global = level1 ? global_scales.data_ptr<float>() : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (level1) {
    if (!launch_fused_swiglu_fp4_for_cols(input, packed, scales, global, rows, padded_rows,
                                          stream)) {
      row_amax_swiglu_fp4_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(input, global, rows);
      quantize_swiglu_fp4_kernel<true>
        <<<(total_groups + 255) / 256, 256, 0, stream>>>(input, packed, scales, global, rows);
    }
  } else {
    quantize_swiglu_fp4_kernel<false>
      <<<(total_groups + 255) / 256, 256, 0, stream>>>(input, packed, scales, global, rows);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cache_dit::fp4
