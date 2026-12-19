#pragma once

#include <ATen/ATen.h>

#include <optional>

namespace pybind11 {
class module_;
}  // namespace pybind11

namespace cache_dit::fp6 {

// Native MXFP6 (E2M3 payload + UE8M0 per-32 K micro-scale) operators.
//
// A logical BF16 ``[R, K]`` tensor is quantized to:
//   qdata  uint8 ``[R, K*3/4]``  four 6-bit E2M3 codes per three bytes,
//                               little-endian inside each 24-bit group;
//   scales uint8 canonical CUTLASS 128x128 scale atoms, 512 bytes per atom,
//          one UE8M0 code per 32 K elements (code 127 = scale 1.0).
//
// K must be a multiple of 128. Row padding to 128 rows is represented by zero
// scale bytes; qdata has only logical rows. ``fp6_gemm`` consumes packed A/B
// and canonical scales and returns BF16; ``fp6_dequantize`` expands packed
// weights to BF16 for the weight-only path.
void fp6_quantize(const at::Tensor& input, at::Tensor& qdata, at::Tensor& scales);
void fp6_dequantize(const at::Tensor& qdata, const at::Tensor& scales, at::Tensor& out);
void fp6_gemm(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scales,
              const at::Tensor& b_scales, const std::optional<at::Tensor>& bias,
              at::Tensor& out);
void register_fp6_ops(pybind11::module_& ops);

}  // namespace cache_dit::fp6
