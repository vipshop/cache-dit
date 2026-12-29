#pragma once

#include <cublasLt.h>
#include <cuda_runtime_api.h>

namespace cache_dit::gc_tp {

// Cached splitK=1 (workspace=0) cuBLASLt matmul descriptor for BF16 overlap chunks.
// Computes row-major D[M, N] = X[M, K] @ W[N, K]^T via col-major D^T[N, M] = W[K, N]^T @ X[K, M].
// Forcing workspace=0 keeps split-K heuristics out, so chunks never contend with concurrent comm
// SMs. It does not make the result bit-identical to torch.mm: on shapes where torch itself picks a
// split-K kernel (e.g. M=1024 with K>=6144) the FP32 accumulation order differs, so about a third
// of the BF16 outputs land 1-2 ULP away from torch.mm while sitting closer to an FP32 reference.
class Bf16LtGemm {
 public:
  Bf16LtGemm() = default;
  Bf16LtGemm(const Bf16LtGemm&) = delete;
  Bf16LtGemm& operator=(const Bf16LtGemm&) = delete;

  Bf16LtGemm(Bf16LtGemm&& other) noexcept;
  Bf16LtGemm& operator=(Bf16LtGemm&& other) noexcept;
  ~Bf16LtGemm() noexcept { destroy(); }

  // When tune is false, skip stream-timing candidate benchmarking and use the top heuristic algo.
  // Callers that build Plans lazily inside forward passes can pass tune=false to avoid host-side
  // cudaEventSynchronize during cuBLASLt tuning.
  bool init(int device_id, int m, int n, int k, bool tune = true);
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

}  // namespace cache_dit::gc_tp
