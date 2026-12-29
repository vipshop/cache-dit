#pragma once

#include <ATen/ATen.h>

#include <optional>

namespace pybind11 {
class module_;
}  // namespace pybind11

namespace cache_dit::fp8 {

// Scale granularity shared by the quantizer and GEMM entry points.
constexpr int64_t kPerRow = 0;
constexpr int64_t kPerTensor = 1;
constexpr int64_t kPerBlock = 2;

void fp8_quantize(const at::Tensor& input, at::Tensor& output, at::Tensor& scale, int64_t mode,
                  bool is_weight);
void fp8_quantize_swiglu(const at::Tensor& value, const std::optional<at::Tensor>& gate,
                         at::Tensor& output, at::Tensor& scale, int64_t mode);
void fp8_quantize_swiglu_gate_first(const at::Tensor& value, at::Tensor& output, at::Tensor& scale,
                                    int64_t mode);
void fp8_quantize_swiglu_concat(const at::Tensor& attn, const at::Tensor& mlp, at::Tensor& output,
                                at::Tensor& scale, int64_t mode);
void fp8_gemm(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
              const at::Tensor& b_scale, const std::optional<at::Tensor>& bias, at::Tensor& out,
              int64_t mode);
void fp8_gemm_activation(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                         const at::Tensor& b_scale, const std::optional<at::Tensor>& bias,
                         at::Tensor& out, int64_t mode, int64_t activation);
void fp8_quantize_gemm(const at::Tensor& input, const at::Tensor& b, const at::Tensor& b_scale,
                       const std::optional<at::Tensor>& bias, at::Tensor& out);

// Hooks the FP8 quantize/GEMM operators onto the extension's `ops` submodule.
void register_fp8_ops(pybind11::module_& ops);

}  // namespace cache_dit::fp8
