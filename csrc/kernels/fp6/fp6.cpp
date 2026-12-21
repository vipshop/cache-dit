#include <torch/extension.h>

#include "fp6.h"

namespace cache_dit::fp6 {

void register_fp6_ops(pybind11::module_& ops) {
  ops.def("fp6_quantize", &fp6_quantize);
  ops.def("fp6_dequantize", &fp6_dequantize);
  ops.def("fp6_gemm", &fp6_gemm);
}

}  // namespace cache_dit::fp6
