#pragma once

#include <cublasLt.h>
#include <cuda_runtime_api.h>

namespace cache_dit::overlap {

// Cached splitK=1 (workspace=0) cuBLASLt matmul descriptor for BF16 overlap chunks.
// Computes row-major D[M, N] = X[M, K] @ W[N, K]^T via col-major D^T[N, M] = W[K, N]^T @ X[K, M].
// Forcing workspace=0 eliminates split-K heuristics that both contend with concurrent comm SMs
// and introduce 1-ULP accumulation-order drift relative to whole-matrix torch.mm.
class Bf16LtGemm {
 public:
  Bf16LtGemm() = default;
  Bf16LtGemm(const Bf16LtGemm&) = delete;
  Bf16LtGemm& operator=(const Bf16LtGemm&) = delete;

  Bf16LtGemm(Bf16LtGemm&& other) noexcept;
  Bf16LtGemm& operator=(Bf16LtGemm&& other) noexcept;
  ~Bf16LtGemm() noexcept { destroy(); }

  bool init(int device_id, int m, int n, int k);
  void run(cublasLtHandle_t lt_handle, const void* x, const void* w, void* out,
           cudaStream_t stream) const;
  void destroy() noexcept;

 private:
  cublasLtMatmulDesc_t op_desc_ = nullptr;
  cublasLtMatrixLayout_t weight_layout_ = nullptr;
  cublasLtMatrixLayout_t input_layout_ = nullptr;
  cublasLtMatrixLayout_t output_layout_ = nullptr;
  cublasLtMatmulAlgo_t algo_{};
};

}  // namespace cache_dit::overlap
