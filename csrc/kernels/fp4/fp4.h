#pragma once

#include <ATen/ATen.h>
#include <cuda_runtime_api.h>

#include <optional>

namespace pybind11 {
class module_;
}  // namespace pybind11

namespace cache_dit::fp4 {

constexpr int64_t kActivationGelu = 1;
constexpr int64_t kActivationGeluTanh = 2;

void fp4_quantize(const at::Tensor& input, at::Tensor& qdata, at::Tensor& block_scales,
                  at::Tensor& global_scales, bool level1);
void fp4_quantize_swiglu(const at::Tensor& value, const std::optional<at::Tensor>& gate,
                         at::Tensor& qdata, at::Tensor& block_scales, at::Tensor& global_scales,
                         bool level1);
void fp4_gemm(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scales,
              const at::Tensor& b_scales, const at::Tensor& a_global_scales,
              const at::Tensor& b_global_scales, const std::optional<at::Tensor>& bias,
              at::Tensor& out);
void fp4_gemm_activation(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scales,
                         const at::Tensor& b_scales, const at::Tensor& a_global_scales,
                         const at::Tensor& b_global_scales, const std::optional<at::Tensor>& bias,
                         at::Tensor& out, int64_t activation);
void launch_fp4_gemm_rows(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scales,
                          const at::Tensor& b_scales, const at::Tensor& a_global_scales,
                          const at::Tensor& b_global_scales, at::Tensor& out, int max_sm_count,
                          cudaStream_t stream);
void launch_fp4_gemm_weight_only(const void* a, const void* b, const void* block_scales,
                                 const float* global_scales, const void* bias, void* out, int M,
                                 int N, int K, cudaStream_t stream);
void register_fp4_ops(pybind11::module_& ops);

}  // namespace cache_dit::fp4
