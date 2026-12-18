#include <c10/cuda/CUDAException.h>

#include "../weight_only.cuh"
#include "fp4.h"

namespace cache_dit::fp4 {

void launch_fp4_gemm_weight_only(const void* a, const void* b, const void* block_scales,
                                 const float* global_scales, const void* bias, void* out, int M,
                                 int N, int K, cudaStream_t stream) {
  cache_dit::weight_only::launch_weight_only_gemm<static_cast<int>(
    cache_dit::weight_only::WeightKind::kFp4)>(a, b, block_scales, global_scales, bias, out, M, N,
                                               K, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cache_dit::fp4
