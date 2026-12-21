#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <cstdint>

#include "fp6.h"
#include "quantize.cuh"

namespace cache_dit::fp6 {
namespace {

union Vec8BF16 {
  uint4 raw;
  __nv_bfloat16 elem[8];
};

void check_runtime_device(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_cuda(), "FP6 operators require CUDA tensors.");
  TORCH_CHECK(tensor.get_device() >= 0, "FP6 operators require a concrete CUDA device.");
  const cudaDeviceProp* properties = at::cuda::getDeviceProperties(tensor.get_device());
  TORCH_CHECK(properties->major == 12 && properties->minor == 0,
              "cache-dit native FP6 kernels require sm120 (12.0); this device is sm",
              properties->major, properties->minor, ".");
}

void check_quantize_inputs(const at::Tensor& input, const at::Tensor& qdata,
                           const at::Tensor& scales) {
  check_runtime_device(input);
  TORCH_CHECK(input.scalar_type() == at::kBFloat16, "fp6_quantize expects bfloat16 input.");
  TORCH_CHECK(input.dim() == 2, "fp6_quantize expects a 2D input.");
  TORCH_CHECK(input.is_contiguous(), "fp6_quantize expects contiguous input.");
  TORCH_CHECK(qdata.is_cuda() && scales.is_cuda(), "fp6_quantize outputs must be CUDA tensors.");
  TORCH_CHECK(qdata.device() == input.device() && scales.device() == input.device(),
              "fp6_quantize expects every tensor on one device.");
  TORCH_CHECK(qdata.scalar_type() == at::kByte, "fp6_quantize qdata must be uint8.");
  TORCH_CHECK(scales.scalar_type() == at::kByte, "fp6_quantize scales must be uint8.");
  TORCH_CHECK(qdata.is_contiguous() && scales.is_contiguous(),
              "fp6_quantize expects contiguous outputs.");

  const int64_t rows = input.size(0);
  const int64_t cols = input.size(1);
  TORCH_CHECK(rows > 0 && cols > 0, "fp6_quantize does not accept empty input.");
  TORCH_CHECK(cols % 128 == 0, "fp6_quantize requires K to be a multiple of 128.");
  TORCH_CHECK(rows <= INT32_MAX && cols <= INT32_MAX, "fp6_quantize dimensions must fit in int32.");
  TORCH_CHECK(qdata.dim() == 2 && qdata.size(0) == rows && qdata.size(1) == cols * 3 / 4,
              "fp6_quantize qdata shape must be [R, K*3/4].");
  TORCH_CHECK(scales.numel() == static_cast<int64_t>(sf_buffer_bytes(rows, cols)),
              "fp6_quantize scale buffer has an invalid size.");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(qdata.data_ptr()) % 4 == 0,
              "fp6_quantize requires 16-byte aligned input and 4-byte aligned qdata.");
}

// Two consecutive lanes own one 32-element block: each loads sixteen BF16 values, reduces the
// block amax with one XOR shuffle, writes the shared UE8M0 scale from the even lane, and packs
// twelve bytes per lane (six bytes per eight values) into the shared 24-byte group.
__global__ void fp6_quantize_kernel(const __nv_bfloat16* __restrict__ input,
                                    uint8_t* __restrict__ qdata, uint8_t* __restrict__ scales,
                                    int rows, int cols) {
  const int tid = threadIdx.x;
  const int half = tid & 1;
  const int groups_per_row = cols / kSFVec;
  const int group_in_block = tid >> 1;
  const int groups_per_block = blockDim.x >> 1;
  const int64_t group_id = static_cast<int64_t>(blockIdx.x) * groups_per_block + group_in_block;
  const int64_t total_groups = static_cast<int64_t>(rows) * groups_per_row;
  if (group_id >= total_groups) {
    return;
  }
  const int row = static_cast<int>(group_id / groups_per_row);
  const int group = static_cast<int>(group_id % groups_per_row);
  const int col = group * kSFVec + half * 16;

  const auto* src = reinterpret_cast<const uint4*>(input + static_cast<int64_t>(row) * cols + col);
  Vec8BF16 x[2];
  x[0].raw = src[0];
  x[1].raw = src[1];

  float values[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    values[i] = static_cast<float>(x[i / 8].elem[i % 8]);
  }
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(values[i]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(__activemask(), amax, 1));
  const uint8_t sf = e2m3_sf_code(amax);
  if (half == 0) {
    scales[sf_byte_offset(row, group, cols / 128)] = sf;
  }
  const int64_t row_bytes = static_cast<int64_t>(cols) * 3 / 4;
  uint8_t* dst = qdata + static_cast<int64_t>(row) * row_bytes +
                 static_cast<int64_t>(group) * (kSFVec * 3 / 4) + half * 12;
  store_e2m3x16(dst, values, ue8m0_inverse(sf));
}

}  // namespace

void fp6_quantize(const at::Tensor& input, at::Tensor& qdata, at::Tensor& scales) {
  const c10::cuda::CUDAGuard device_guard(input.device());
  check_quantize_inputs(input, qdata, scales);
  const int rows = static_cast<int>(input.size(0));
  const int cols = static_cast<int>(input.size(1));
  const int64_t total_groups = static_cast<int64_t>(rows) * (cols / kSFVec);
  TORCH_CHECK(total_groups <= INT32_MAX, "fp6_quantize group count exceeds int32.");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cudaMemsetAsync(scales.data_ptr(), 0, scales.numel(), stream);
  constexpr int kThreads = 256;
  constexpr int kGroupsPerBlock = kThreads / 2;
  const int blocks = static_cast<int>((total_groups + kGroupsPerBlock - 1) / kGroupsPerBlock);
  fp6_quantize_kernel<<<blocks, kThreads, 0, stream>>>(
    reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
    static_cast<uint8_t*>(qdata.data_ptr()), static_cast<uint8_t*>(scales.data_ptr()), rows, cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cache_dit::fp6
