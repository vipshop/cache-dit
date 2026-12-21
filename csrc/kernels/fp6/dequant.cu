#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <cstdint>

#include "dequant.cuh"
#include "fp6.h"

namespace cache_dit::fp6 {
namespace {

void check_runtime_device(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_cuda(), "FP6 operators require CUDA tensors.");
  TORCH_CHECK(tensor.get_device() >= 0, "FP6 operators require a concrete CUDA device.");
  const cudaDeviceProp* properties = at::cuda::getDeviceProperties(tensor.get_device());
  TORCH_CHECK(properties->major == 12 && properties->minor == 0,
              "cache-dit native FP6 kernels require sm120 (12.0); this device is sm",
              properties->major, properties->minor, ".");
}

void check_dequantize_inputs(const at::Tensor& qdata, const at::Tensor& scales,
                             const at::Tensor& out) {
  check_runtime_device(qdata);
  TORCH_CHECK(qdata.scalar_type() == at::kByte, "fp6_dequantize expects uint8 packed qdata.");
  TORCH_CHECK(scales.scalar_type() == at::kByte, "fp6_dequantize expects uint8 scales.");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "fp6_dequantize output must be bfloat16.");
  TORCH_CHECK(qdata.dim() == 2 && out.dim() == 2, "fp6_dequantize expects 2D qdata and output.");
  TORCH_CHECK(qdata.is_contiguous() && scales.is_contiguous() && out.is_contiguous(),
              "fp6_dequantize expects contiguous tensors.");
  TORCH_CHECK(qdata.is_cuda() && scales.is_cuda() && out.is_cuda(),
              "fp6_dequantize expects CUDA tensors.");
  TORCH_CHECK(qdata.device() == scales.device() && qdata.device() == out.device(),
              "fp6_dequantize expects every tensor on one device.");

  const int64_t rows = qdata.size(0);
  TORCH_CHECK(rows > 0 && qdata.size(1) > 0, "fp6_dequantize does not accept empty tensors.");
  TORCH_CHECK(qdata.size(1) % 3 == 0, "fp6_dequantize requires packed width K*3/4.");
  const int64_t cols = qdata.size(1) / 3 * 4;
  TORCH_CHECK(cols % 128 == 0, "fp6_dequantize requires K to be a multiple of 128.");
  TORCH_CHECK(out.size(0) == rows && out.size(1) == cols,
              "fp6_dequantize output shape must be [R, K].");
  TORCH_CHECK(scales.numel() == static_cast<int64_t>(sf_buffer_bytes(rows, cols)),
              "fp6_dequantize scale buffer does not match the operands.");
  TORCH_CHECK(rows <= INT32_MAX && cols <= INT32_MAX,
              "fp6_dequantize dimensions must fit in int32.");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(qdata.data_ptr()) % 4 == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
              "fp6_dequantize requires aligned qdata and output.");
}

}  // namespace

__global__ void fp6_dequantize_kernel(const uint8_t* __restrict__ qdata,
                                      const uint8_t* __restrict__ scales,
                                      __nv_bfloat16* __restrict__ out, int rows, int cols) {
  const int cols4 = cols / 4;
  const int64_t total = static_cast<int64_t>(rows) * cols4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int row = static_cast<int>(idx / cols4);
  const int c4 = static_cast<int>(idx % cols4);
  const int col = c4 * 4;
  const int group = col / kSFVec;
  const int nktile = cols / 128;

  const uint8_t* src = qdata + static_cast<int64_t>(row) * (static_cast<int64_t>(cols) * 3 / 4) +
                       static_cast<int64_t>(c4) * 3;
  const uint32_t word = static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
                        (static_cast<uint32_t>(src[2]) << 16);
  const uint8_t sf = scales[sf_byte_offset(row, group, nktile)];
  const float scale = ue8m0_scale(sf);

  __nv_bfloat16 values[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint8_t code = static_cast<uint8_t>((word >> (6 * i)) & 0x3Fu);
    values[i] = __float2bfloat16_rn(decode_e2m3(code) * scale);
  }
  auto* dst = reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row) * cols + col);
  dst[0] = __halves2bfloat162(values[0], values[1]);
  dst[1] = __halves2bfloat162(values[2], values[3]);
}

void fp6_dequantize(const at::Tensor& qdata, const at::Tensor& scales, at::Tensor& out) {
  const c10::cuda::CUDAGuard device_guard(qdata.device());
  check_dequantize_inputs(qdata, scales, out);
  const int rows = static_cast<int>(qdata.size(0));
  const int cols = static_cast<int>(qdata.size(1) / 3 * 4);
  const int64_t total = static_cast<int64_t>(rows) * (cols / 4);
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fp6_dequantize_kernel<<<blocks, kThreads, 0, stream>>>(
    static_cast<const uint8_t*>(qdata.data_ptr()), static_cast<const uint8_t*>(scales.data_ptr()),
    reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), rows, cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cache_dit::fp6
