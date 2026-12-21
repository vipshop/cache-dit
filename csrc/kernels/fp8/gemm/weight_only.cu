#include <c10/cuda/CUDAException.h>

#include "../weight_only.cuh"
#include "gemm.h"

namespace cache_dit::fp8 {

void launch_fp8_gemm_weight_only(const void* a, const void* b, const float* b_scale,
                                 const void* bias, void* out, int M, int N, int K,
                                 cudaStream_t stream) {
  cache_dit::weight_only::launch_weight_only_gemm<static_cast<int>(
    cache_dit::weight_only::WeightKind::kFp8)>(a, b, nullptr, b_scale, bias, out, M, N, K, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cache_dit::fp8
