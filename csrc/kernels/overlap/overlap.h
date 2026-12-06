#pragma once

namespace pybind11 {
class module_;
}  // namespace pybind11

namespace cache_dit::overlap {

// Hooks the SM120 FP8 GEMM + PCIe AllReduce overlap classes onto the extension's `ops` submodule.
void register_overlap_ops(pybind11::module_& ops);

}  // namespace cache_dit::overlap
