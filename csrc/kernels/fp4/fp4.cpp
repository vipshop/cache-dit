#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

#include "fp4.h"

namespace cache_dit::fp4 {
namespace {

void check_weight_only_device(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_cuda(), "FP4 operators require CUDA tensors.");
  TORCH_CHECK(tensor.get_device() >= 0, "FP4 operators require a concrete CUDA device.");
  const cudaDeviceProp* properties = at::cuda::getDeviceProperties(tensor.get_device());
  TORCH_CHECK(properties->major == 12,
              "cache-dit native NVFP4 kernels require sm120; this device is sm", properties->major,
              properties->minor, ".");
}

}  // namespace

void fp4_gemm_weight_only(const at::Tensor& a, const at::Tensor& b, const at::Tensor& b_scales,
                          const at::Tensor& b_global_scales, const std::optional<at::Tensor>& bias,
                          at::Tensor& out) {
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_weight_only_device(a);
  TORCH_CHECK(a.scalar_type() == at::kBFloat16, "fp4_gemm_weight_only expects bfloat16 A.");
  TORCH_CHECK(b.scalar_type() == at::kFloat4_e2m1fn_x2,
              "fp4_gemm_weight_only expects packed E2M1 B.");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2,
              "fp4_gemm_weight_only expects 2D A, B and output.");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && out.is_contiguous() &&
                b_scales.is_contiguous() && b_global_scales.is_contiguous(),
              "fp4_gemm_weight_only expects contiguous inputs, scales and output.");
  TORCH_CHECK(a.device() == b.device() && a.device() == out.device() &&
                a.device() == b_scales.device() && a.device() == b_global_scales.device(),
              "fp4_gemm_weight_only expects every tensor on one device.");
  TORCH_CHECK(b_scales.scalar_type() == at::kFloat8_e4m3fn,
              "fp4_gemm_weight_only block scales must be float8_e4m3fn.");
  TORCH_CHECK(b_global_scales.scalar_type() == at::kFloat && b_global_scales.dim() == 1,
              "fp4_gemm_weight_only global scales must be one-dimensional float32.");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "fp4_gemm_weight_only output must be bfloat16.");
  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = b.size(0);
  TORCH_CHECK(b.size(1) * 2 == K, "fp4_gemm_weight_only inner dimensions do not match.");
  TORCH_CHECK(out.size(0) == M && out.size(1) == N,
              "fp4_gemm_weight_only output shape must be [M, N].");
  TORCH_CHECK(M > 0 && N > 0 && K > 0, "fp4_gemm_weight_only does not accept empty tensors.");
  TORCH_CHECK(K % 64 == 0, "fp4_gemm_weight_only requires K % 64 == 0.");
  TORCH_CHECK(N % 128 == 0, "fp4_gemm_weight_only requires N % 128 == 0.");
  TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
              "fp4_gemm_weight_only dimensions must fit in int32.");
  TORCH_CHECK(b_scales.numel() == (N / 128) * (K / 64) * 512,
              "fp4_gemm_weight_only block scales do not match the weight shape.");
  TORCH_CHECK(b_global_scales.numel() == 0 || b_global_scales.numel() == N,
              "fp4_gemm_weight_only global scales must be empty or [N].");
  const auto require_aligned = [](const void* pointer, const char* name) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(pointer) % 16 == 0,
                "fp4_gemm_weight_only requires 16-byte aligned ", name, ".");
  };
  require_aligned(a.data_ptr(), "A");
  require_aligned(b.data_ptr(), "B");
  require_aligned(b_scales.data_ptr(), "B block scales");
  require_aligned(out.data_ptr(), "out");
  const void* bias_ptr = nullptr;
  if (bias.has_value()) {
    const at::Tensor& value = bias.value();
    TORCH_CHECK(value.is_cuda() && value.device() == a.device(),
                "fp4_gemm_weight_only bias must be on the input device.");
    TORCH_CHECK(value.scalar_type() == at::kBFloat16,
                "fp4_gemm_weight_only bias must be bfloat16.");
    TORCH_CHECK(value.is_contiguous() && value.dim() == 1 && value.size(0) == N,
                "fp4_gemm_weight_only bias must be contiguous with shape [N].");
    require_aligned(value.data_ptr(), "bias");
    bias_ptr = value.data_ptr();
  }
  const float* global_ptr =
    b_global_scales.numel() == 0 ? nullptr : b_global_scales.data_ptr<float>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_fp4_gemm_weight_only(a.data_ptr(), b.data_ptr(), b_scales.data_ptr(), global_ptr, bias_ptr,
                              out.data_ptr(), static_cast<int>(M), static_cast<int>(N),
                              static_cast<int>(K), stream);
}

void register_fp4_ops(pybind11::module_& ops) {
  ops.def("fp4_quantize", &fp4_quantize);
  ops.def("fp4_quantize_swiglu", &fp4_quantize_swiglu);
  ops.def("fp4_gemm", &fp4_gemm);
  ops.def("fp4_gemm_activation", &fp4_gemm_activation);
  ops.def("fp4_gemm_weight_only", &fp4_gemm_weight_only);
}

}  // namespace cache_dit::fp4
