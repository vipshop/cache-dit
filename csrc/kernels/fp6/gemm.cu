#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

#include "fp6.h"
#include "gemm.cuh"
#include "quantize.cuh"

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

void check_gemm_inputs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scales,
                       const at::Tensor& b_scales, const std::optional<at::Tensor>& bias,
                       const at::Tensor& out) {
  check_runtime_device(a);
  TORCH_CHECK(a.scalar_type() == at::kByte && b.scalar_type() == at::kByte,
              "fp6_gemm expects uint8 packed E2M3 A and B.");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2,
              "fp6_gemm expects 2D A, B and output.");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && out.is_contiguous(),
              "fp6_gemm expects contiguous A, B and output.");
  TORCH_CHECK(a.device() == b.device() && a.device() == out.device() &&
                a.device() == a_scales.device() && a.device() == b_scales.device(),
              "fp6_gemm expects every tensor on one device.");
  TORCH_CHECK(a_scales.scalar_type() == at::kByte && b_scales.scalar_type() == at::kByte,
              "fp6_gemm micro-scales must be uint8 UE8M0 codes.");
  TORCH_CHECK(a_scales.is_contiguous() && b_scales.is_contiguous(),
              "fp6_gemm expects contiguous micro-scales.");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "fp6_gemm output must be bfloat16.");

  const int64_t M = a.size(0);
  const int64_t N = b.size(0);
  TORCH_CHECK(a.size(1) % 3 == 0, "fp6_gemm requires packed A width K*3/4.");
  const int64_t K = a.size(1) / 3 * 4;
  TORCH_CHECK(b.size(1) == a.size(1), "fp6_gemm inner dimensions do not match.");
  TORCH_CHECK(out.size(0) == M && out.size(1) == N, "fp6_gemm output shape must be [M, N].");
  TORCH_CHECK(M > 0 && N > 0 && K > 0, "fp6_gemm does not accept empty operands.");
  TORCH_CHECK(K % 128 == 0, "fp6_gemm requires K to be a multiple of 128.");
  TORCH_CHECK(N % 128 == 0, "fp6_gemm requires N to be a multiple of 128.");
  TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
              "fp6_gemm dimensions must fit in int32.");
  TORCH_CHECK(a_scales.numel() == static_cast<int64_t>(sf_buffer_bytes(M, K)),
              "fp6_gemm A scale buffer does not match the operand shape.");
  TORCH_CHECK(b_scales.numel() == static_cast<int64_t>(sf_buffer_bytes(N, K)),
              "fp6_gemm B scale buffer does not match the operand shape.");

  const auto require_aligned = [](const void* pointer, const char* name) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(pointer) % 16 == 0,
                "fp6_gemm requires 16-byte aligned ", name, ".");
  };
  require_aligned(a.data_ptr(), "A");
  require_aligned(b.data_ptr(), "B");
  require_aligned(a_scales.data_ptr(), "A scales");
  require_aligned(b_scales.data_ptr(), "B scales");
  require_aligned(out.data_ptr(), "output");
  if (bias.has_value()) {
    const at::Tensor& value = bias.value();
    TORCH_CHECK(value.is_cuda() && value.device() == a.device(),
                "fp6_gemm bias must be on the input device.");
    TORCH_CHECK(value.scalar_type() == at::kBFloat16, "fp6_gemm bias must be bfloat16.");
    TORCH_CHECK(value.is_contiguous() && value.dim() == 1 && value.size(0) == N,
                "fp6_gemm bias must be contiguous with shape [N].");
    require_aligned(value.data_ptr(), "bias");
  }
}

}  // namespace

void fp6_gemm(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scales,
              const at::Tensor& b_scales, const std::optional<at::Tensor>& bias, at::Tensor& out) {
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_gemm_inputs(a, b, a_scales, b_scales, bias, out);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fp6_gemm_cutlass(a, b, a_scales, b_scales, bias, out, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cache_dit::fp6
