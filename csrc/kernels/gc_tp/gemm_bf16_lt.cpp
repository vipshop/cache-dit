#include "gemm_bf16_lt.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <map>
#include <mutex>
#include <tuple>

namespace cache_dit::gc_tp {
namespace {

// Benchmarks candidate splitK=1 (workspace=0) cuBLASLt heuristics on a private non-blocking stream
// during Plan construction. Falls back to candidates[0].algo on allocation or timing failure.
cublasLtMatmulAlgo_t select_best_bf16_lt_algo(
  cublasLtHandle_t lt_handle, cublasLtMatmulDesc_t op_desc, cublasLtMatrixLayout_t weight_layout,
  cublasLtMatrixLayout_t input_layout, cublasLtMatrixLayout_t output_layout,
  const cublasLtMatmulHeuristicResult_t* candidates, int num_candidates, int device_id, int m,
  int n, int k) {
  cublasLtMatmulAlgo_t best_algo = candidates[0].algo;
  if (num_candidates <= 1) return best_algo;

  try {
    const auto opts = at::TensorOptions().device(at::kCUDA, device_id).dtype(at::kBFloat16);
    at::Tensor x_tmp = at::empty({m, k}, opts);
    at::Tensor w_tmp = at::empty({n, k}, opts);
    at::Tensor out_tmp = at::empty({m, n}, opts);

    cudaStream_t tune_stream = nullptr;
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    const bool ready =
      cudaStreamCreateWithFlags(&tune_stream, cudaStreamNonBlocking) == cudaSuccess &&
      cudaEventCreate(&start_event) == cudaSuccess && cudaEventCreate(&stop_event) == cudaSuccess;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    float best_ms = 1e30f;
    for (int i = 0; ready && i < num_candidates; ++i) {
      // One warmup call verifies runtime support before timing 4 iterations.
      if (cublasLtMatmul(lt_handle, op_desc, &alpha, w_tmp.data_ptr(), weight_layout,
                         x_tmp.data_ptr(), input_layout, &beta, out_tmp.data_ptr(), output_layout,
                         out_tmp.data_ptr(), output_layout, &candidates[i].algo, nullptr, 0,
                         tune_stream) != CUBLAS_STATUS_SUCCESS) {
        continue;
      }
      cudaEventRecord(start_event, tune_stream);
      for (int iter = 0; iter < 4; ++iter) {
        cublasLtMatmul(lt_handle, op_desc, &alpha, w_tmp.data_ptr(), weight_layout,
                       x_tmp.data_ptr(), input_layout, &beta, out_tmp.data_ptr(), output_layout,
                       out_tmp.data_ptr(), output_layout, &candidates[i].algo, nullptr, 0,
                       tune_stream);
      }
      cudaEventRecord(stop_event, tune_stream);
      float elapsed_ms = 0.0f;
      if (cudaEventSynchronize(stop_event) == cudaSuccess &&
          cudaEventElapsedTime(&elapsed_ms, start_event, stop_event) == cudaSuccess &&
          elapsed_ms < best_ms) {
        best_ms = elapsed_ms;
        best_algo = candidates[i].algo;
      }
    }
    if (start_event) cudaEventDestroy(start_event);
    if (stop_event) cudaEventDestroy(stop_event);
    if (tune_stream) cudaStreamDestroy(tune_stream);
  } catch (...) {
  }
  return best_algo;
}

}  // namespace

Bf16LtGemm::Bf16LtGemm(Bf16LtGemm&& other) noexcept
    : op_desc_(other.op_desc_),
      weight_layout_(other.weight_layout_),
      input_layout_(other.input_layout_),
      output_layout_(other.output_layout_),
      algo_(other.algo_) {
  other.op_desc_ = nullptr;
  other.weight_layout_ = nullptr;
  other.input_layout_ = nullptr;
  other.output_layout_ = nullptr;
}

Bf16LtGemm& Bf16LtGemm::operator=(Bf16LtGemm&& other) noexcept {
  if (this != &other) {
    destroy();
    op_desc_ = other.op_desc_;
    weight_layout_ = other.weight_layout_;
    input_layout_ = other.input_layout_;
    output_layout_ = other.output_layout_;
    algo_ = other.algo_;
    other.op_desc_ = nullptr;
    other.weight_layout_ = nullptr;
    other.input_layout_ = nullptr;
    other.output_layout_ = nullptr;
  }
  return *this;
}

void Bf16LtGemm::destroy() noexcept {
  if (op_desc_) cublasLtMatmulDescDestroy(op_desc_);
  if (weight_layout_) cublasLtMatrixLayoutDestroy(weight_layout_);
  if (input_layout_) cublasLtMatrixLayoutDestroy(input_layout_);
  if (output_layout_) cublasLtMatrixLayoutDestroy(output_layout_);
  op_desc_ = nullptr;
  weight_layout_ = nullptr;
  input_layout_ = nullptr;
  output_layout_ = nullptr;
}

bool Bf16LtGemm::init(int device_id, int m, int n, int k, bool tune) {
  destroy();
  cublasLtHandle_t lt_handle = at::cuda::getCurrentCUDABlasLtHandle();
  if (cublasLtMatmulDescCreate(&op_desc_, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
      CUBLAS_STATUS_SUCCESS) {
    destroy();
    return false;
  }
  cublasOperation_t trans_a = CUBLAS_OP_T;
  cublasOperation_t trans_b = CUBLAS_OP_N;
  if (cublasLtMatmulDescSetAttribute(op_desc_, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a,
                                     sizeof(trans_a)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc_, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b,
                                     sizeof(trans_b)) != CUBLAS_STATUS_SUCCESS ||
      // Row-major D[M, N] = X[M, K] @ W[N, K]^T  <=>  Col-major D^T[N, M] = W[K, N]^T @ X[K, M].
      cublasLtMatrixLayoutCreate(&weight_layout_, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&input_layout_, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&output_layout_, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS) {
    destroy();
    return false;
  }

  static std::mutex cache_mutex;
  static std::map<std::tuple<int, int, int, int, int>, cublasLtMatmulAlgo_t> algo_cache;
  const auto cache_key = std::make_tuple(device_id, m, n, k, tune ? 1 : 0);
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto it = algo_cache.find(cache_key);
    if (it != algo_cache.end()) {
      algo_ = it->second;
      return true;
    }
  }

  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
    destroy();
    return false;
  }
  size_t zero_workspace = 0;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                       &zero_workspace, sizeof(zero_workspace));
  constexpr int kMaxHeuristics = 16;
  cublasLtMatmulHeuristicResult_t candidates[kMaxHeuristics];
  int num_candidates = 0;
  const cublasStatus_t heuristic_status = cublasLtMatmulAlgoGetHeuristic(
    lt_handle, op_desc_, weight_layout_, input_layout_, output_layout_, output_layout_, pref,
    kMaxHeuristics, candidates, &num_candidates);
  cublasLtMatmulPreferenceDestroy(pref);
  if (heuristic_status != CUBLAS_STATUS_SUCCESS || num_candidates <= 0) {
    destroy();
    return false;
  }

  if (!tune) {
    int best = 0;
    for (int i = 0; i < num_candidates; ++i) {
      if (candidates[i].state == CUBLAS_STATUS_SUCCESS) {
        best = i;
        break;
      }
    }
    algo_ = candidates[best].algo;
    std::lock_guard<std::mutex> lock(cache_mutex);
    algo_cache.emplace(cache_key, algo_);
    return true;
  }

  algo_ = select_best_bf16_lt_algo(lt_handle, op_desc_, weight_layout_, input_layout_,
                                   output_layout_, candidates, num_candidates, device_id, m, n, k);
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    algo_cache.emplace(cache_key, algo_);
  }
  return true;
}

void Bf16LtGemm::run(cublasLtHandle_t lt_handle, const void* x, const void* w, void* out,
                     cudaStream_t stream) const {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t status =
    cublasLtMatmul(lt_handle, op_desc_, &alpha, w, weight_layout_, x, input_layout_, &beta, out,
                   output_layout_, out, output_layout_, &algo_, nullptr, 0, stream);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
              "cuBLASLt BF16 overlap GEMM failed: ", static_cast<int>(status));
}

}  // namespace cache_dit::gc_tp
