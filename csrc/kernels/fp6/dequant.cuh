#pragma once

#include <cuda_bf16.h>

#include <cstdint>

#include "quantize.cuh"

namespace cache_dit::fp6 {

// Expand packed E2M3 codes and canonical UE8M0 scales back to BF16 ``[rows, cols]``.
__global__ void fp6_dequantize_kernel(const uint8_t* __restrict__ qdata,
                                      const uint8_t* __restrict__ scales,
                                      __nv_bfloat16* __restrict__ out, int rows, int cols);

}  // namespace cache_dit::fp6
