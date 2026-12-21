#include "quantize_w8a8.h"

#include <cstdint>
#include <stdexcept>

#include "common.h"
#include "quantize_w8a8.cuh"

namespace svdq::cute_kernels {

// Rank-specialized entry points, one per translation unit so ranks compile in parallel.
void quantize_w8a8_rank32(void const *input, void const *smooth, void const *lora_down,
                          void *output, float *ascales, void *lora_act, float *lora_scratch,
                          int M_in, int M, int K, bool identity_smooth, float const *partial_amax,
                          int n_partials, cudaStream_t stream);
void quantize_w8a8_rank64(void const *input, void const *smooth, void const *lora_down,
                          void *output, float *ascales, void *lora_act, float *lora_scratch,
                          int M_in, int M, int K, bool identity_smooth, float const *partial_amax,
                          int n_partials, cudaStream_t stream);
void quantize_w8a8_rank128(void const *input, void const *smooth, void const *lora_down,
                           void *output, float *ascales, void *lora_act, float *lora_scratch,
                           int M_in, int M, int K, bool identity_smooth, float const *partial_amax,
                           int n_partials, cudaStream_t stream);
void quantize_w8a8_concat_rank32(void const *input_a, void const *input_b, void const *lora_down,
                                 void *output, float *ascales, void *lora_act, float *lora_scratch,
                                 float const *partial_b, int n_partials, int M_in, int M, int K_a,
                                 int K_b, cudaStream_t stream);
void quantize_w8a8_concat_rank64(void const *input_a, void const *input_b, void const *lora_down,
                                 void *output, float *ascales, void *lora_act, float *lora_scratch,
                                 float const *partial_b, int n_partials, int M_in, int M, int K_a,
                                 int K_b, cudaStream_t stream);
void quantize_w8a8_concat_rank128(void const *input_a, void const *input_b, void const *lora_down,
                                  void *output, float *ascales, void *lora_act, float *lora_scratch,
                                  float const *partial_b, int n_partials, int M_in, int M, int K_a,
                                  int K_b, cudaStream_t stream);
void lora_down_w8a8_rank32(void const *input, void const *lora_down, void *lora_act,
                           float *lora_scratch, int M_in, int M, int K, cudaStream_t stream);
void lora_down_w8a8_rank64(void const *input, void const *lora_down, void *lora_act,
                           float *lora_scratch, int M_in, int M, int K, cudaStream_t stream);
void lora_down_w8a8_rank128(void const *input, void const *lora_down, void *lora_act,
                            float *lora_scratch, int M_in, int M, int K, cudaStream_t stream);

int quantize_w8a8_k_splits(int M, int K) { return w8a8_quant_k_splits(M, K); }

void quantize_w8a8(Tensor input, Tensor output, Tensor ascales, Tensor lora_down, Tensor lora_act,
                   Tensor smooth, Tensor lora_scratch, bool identity_smooth, Tensor partial_amax) {
  auto require = [](bool condition, const char *message) {
    if (!condition) {
      throw std::runtime_error(spdlog::fmt_lib::format("quantize_w8a8: {}", message));
    }
  };

  require(input.valid() && input.ndims() == 2, "input must be a valid 2D tensor");
  require(output.valid() && output.ndims() == 2, "output must be a valid 2D tensor");
  require(smooth.valid() && smooth.ndims() == 1, "smooth must be a valid 1D tensor");
  require(!lora_down.valid() || lora_down.ndims() == 2, "lora_down must be a 2D tensor");

  const int M_in = input.size(0);
  const int M = output.size(0);
  const int K = input.size(1);
  require(M_in > 0 && M > 0 && K > 0, "input/output must have non-empty M and K dimensions");
  require(M_in <= M, "input rows must not exceed padded output rows");
  const int rank = lora_down.valid() ? lora_down.size(0) : 0;

  require(input.dtype() == Tensor::BF16, "input must be BF16");
  require(smooth.dtype() == Tensor::BF16, "smooth must be BF16");
  require(output.dtype() == Tensor::FP8_E4M3, "output must be FP8_E4M3");
  require(ascales.dtype() == Tensor::FP32, "ascales must be FP32");
  require(input.is_cuda() && output.is_cuda() && ascales.is_cuda(),
          "input/output/ascales must be CUDA tensors");
  require(input.is_contiguous() && output.is_contiguous() && smooth.is_contiguous(),
          "input/output/smooth must be contiguous");
  require(output.size(1) == K, "output must have shape [M_pad, K]");
  require(ascales.numel() == M, "ascales must have one entry per row");
  require(smooth.numel() == K, "smooth must have one entry per input channel");
  require(M % 128 == 0, "M must be a multiple of 128");
  require(K % 64 == 0, "K must be a multiple of 64");
  require(rank == 0 || rank == 32 || rank == 64 || rank == 128, "rank must be 0, 32, 64 or 128");
  if (rank > 0) {
    require(lora_act.valid(), "lora_act must be valid when lora_down is supplied");
    require(lora_down.dtype() == Tensor::BF16 && lora_act.dtype() == Tensor::BF16,
            "lora tensors must be BF16");
    require(lora_down.size(1) == K, "lora_down must have shape [rank, K]");
    require(lora_act.valid() && lora_act.size(0) == M && lora_act.size(1) == rank,
            "lora_act must have shape [M, rank]");
    require(lora_down.is_contiguous() && lora_act.is_contiguous(),
            "lora tensors must be contiguous");
  }
  if (partial_amax.valid()) {
    require(identity_smooth, "partial_amax requires identity_smooth=True");
    require(partial_amax.ndims() == 2 && partial_amax.dtype() == Tensor::FP32 &&
              partial_amax.is_cuda() && partial_amax.is_contiguous() &&
              partial_amax.size(0) == 2 * K / 128 && partial_amax.size(1) == M,
            "partial_amax must be contiguous FP32 CUDA [2*K/128, M_pad]");
  }

  const auto aligned_input =
    reinterpret_cast<std::uintptr_t>(input.data_ptr()) % alignof(uint4) == 0
      ? input
      : input.copy(input.device());
  auto *input_ptr = static_cast<void const *>(aligned_input.data_ptr());
  auto *smooth_ptr = static_cast<void const *>(smooth.data_ptr());
  auto *down_ptr = rank > 0 ? static_cast<void const *>(lora_down.data_ptr()) : nullptr;
  auto *act_ptr = rank > 0 ? lora_act.data_ptr() : nullptr;
  auto *scratch_ptr =
    lora_scratch.valid() ? static_cast<float *>(lora_scratch.data_ptr()) : nullptr;
  auto const *partial_ptr =
    partial_amax.valid() ? static_cast<float const *>(partial_amax.data_ptr()) : nullptr;
  const int n_partials = partial_amax.valid() ? partial_amax.size(0) : 0;
  cudaStream_t stream = getCurrentCUDAStream();
  switch (rank) {
    case 0:
      if (identity_smooth) {
        launch_quantize_w8a8<0, true>(input_ptr, smooth_ptr, down_ptr, output.data_ptr(),
                                      static_cast<float *>(ascales.data_ptr()), act_ptr, nullptr,
                                      M_in, M, K, stream, partial_ptr, n_partials);
      } else {
        launch_quantize_w8a8<0, false>(input_ptr, smooth_ptr, down_ptr, output.data_ptr(),
                                       static_cast<float *>(ascales.data_ptr()), act_ptr, nullptr,
                                       M_in, M, K, stream);
      }
      break;
    case 32:
      quantize_w8a8_rank32(input_ptr, smooth_ptr, down_ptr, output.data_ptr(),
                           static_cast<float *>(ascales.data_ptr()), act_ptr, scratch_ptr, M_in, M,
                           K, identity_smooth, partial_ptr, n_partials, stream);
      break;
    case 64:
      quantize_w8a8_rank64(input_ptr, smooth_ptr, down_ptr, output.data_ptr(),
                           static_cast<float *>(ascales.data_ptr()), act_ptr, scratch_ptr, M_in, M,
                           K, identity_smooth, partial_ptr, n_partials, stream);
      break;
    case 128:
      quantize_w8a8_rank128(input_ptr, smooth_ptr, down_ptr, output.data_ptr(),
                            static_cast<float *>(ascales.data_ptr()), act_ptr, scratch_ptr, M_in, M,
                            K, identity_smooth, partial_ptr, n_partials, stream);
      break;
  }
  checkCUDA(cudaGetLastError());
}

void quantize_w8a8_concat(Tensor input_a, Tensor input_b, Tensor smooth, Tensor lora_down,
                          Tensor output, Tensor ascales, Tensor lora_act, Tensor lora_scratch,
                          Tensor partial_amax, bool identity_smooth) {
  auto require = [](bool condition, const char *message) {
    if (!condition) {
      throw std::runtime_error(spdlog::fmt_lib::format("quantize_w8a8_concat: {}", message));
    }
  };
  require(identity_smooth, "identity_smooth must be True");
  require(input_a.valid() && input_a.ndims() == 2, "input_a must be a valid 2D tensor");
  require(input_b.valid() && input_b.ndims() == 2, "input_b must be a valid 2D tensor");
  require(output.valid() && output.ndims() == 2, "output must be a valid 2D tensor");
  require(smooth.valid() && smooth.ndims() == 1, "smooth must be a valid 1D tensor");
  require(!lora_down.valid() || lora_down.ndims() == 2, "lora_down must be a 2D tensor");
  require(input_a.dtype() == Tensor::BF16 && input_b.dtype() == Tensor::BF16,
          "inputs must be BF16");
  require(smooth.dtype() == Tensor::BF16, "smooth must be BF16");
  require(output.dtype() == Tensor::FP8_E4M3, "output must be FP8_E4M3");
  require(ascales.dtype() == Tensor::FP32, "ascales must be FP32");
  require(input_a.is_cuda() && input_b.is_cuda() && output.is_cuda() && ascales.is_cuda(),
          "inputs/output/ascales must be CUDA tensors");
  require(input_a.is_contiguous() && input_b.is_contiguous() && output.is_contiguous() &&
            smooth.is_contiguous(),
          "inputs/output/smooth must be contiguous");
  const int M_in = input_a.size(0);
  const int K_a = input_a.size(1);
  const int K_b = input_b.size(1);
  const int M = output.size(0);
  const int K = K_a + K_b;
  require(M_in > 0 && M >= M_in && K_a > 0 && K_b > 0, "invalid extents");
  require(M % 128 == 0, "M must be a multiple of 128");
  require(K_a % 64 == 0 && K_b % 64 == 0, "K_a and K_b must be multiples of 64");
  require(output.size(1) == K, "output must have shape [M_pad, K_a + K_b]");
  require(input_b.size(0) == M, "input_b must have M_pad rows");
  require(smooth.numel() == K, "smooth must have one entry per input channel");
  require(ascales.numel() == M, "ascales must have one entry per row");
  require(reinterpret_cast<std::uintptr_t>(input_a.data_ptr()) % alignof(uint4) == 0 &&
            reinterpret_cast<std::uintptr_t>(input_b.data_ptr()) % alignof(uint4) == 0,
          "input_a/input_b must be 16-byte aligned");
  require(partial_amax.valid() && partial_amax.ndims() == 2 &&
            partial_amax.dtype() == Tensor::FP32 && partial_amax.is_cuda() &&
            partial_amax.is_contiguous() && partial_amax.size(0) == 2 * K_b / 128 &&
            partial_amax.size(1) == M,
          "partial_amax must be contiguous FP32 CUDA [2*K_b/128, M_pad]");
  const int rank = lora_down.valid() ? lora_down.size(0) : 0;
  require(rank == 0 || rank == 32 || rank == 64 || rank == 128, "rank must be 0, 32, 64 or 128");
  if (rank > 0) {
    require(
      lora_down.dtype() == Tensor::BF16 && lora_act.valid() && lora_act.dtype() == Tensor::BF16,
      "lora tensors must be BF16");
    require(lora_down.size(1) == K, "lora_down must have shape [rank, K_a + K_b]");
    require(lora_act.size(0) == M && lora_act.size(1) == rank,
            "lora_act must have shape [M_pad, rank]");
    require(lora_down.is_contiguous() && lora_act.is_contiguous(),
            "lora tensors must be contiguous");
  }
  auto *scratch_ptr =
    lora_scratch.valid() ? static_cast<float *>(lora_scratch.data_ptr()) : nullptr;
  auto *act_ptr = rank > 0 ? lora_act.data_ptr() : nullptr;
  auto *down_ptr = rank > 0 ? lora_down.data_ptr() : nullptr;
  auto const *partial_ptr = static_cast<float const *>(partial_amax.data_ptr());
  const int n_partials = partial_amax.size(0);
  cudaStream_t stream = getCurrentCUDAStream();
  switch (rank) {
    case 0:
      launch_quantize_w8a8_concat<0>(input_a.data_ptr(), input_b.data_ptr(), down_ptr,
                                     output.data_ptr(), static_cast<float *>(ascales.data_ptr()),
                                     act_ptr, nullptr, partial_ptr, n_partials, M_in, M, K_a, K_b,
                                     stream);
      break;
    case 32:
      quantize_w8a8_concat_rank32(input_a.data_ptr(), input_b.data_ptr(), down_ptr,
                                  output.data_ptr(), static_cast<float *>(ascales.data_ptr()),
                                  act_ptr, scratch_ptr, partial_ptr, n_partials, M_in, M, K_a, K_b,
                                  stream);
      break;
    case 64:
      quantize_w8a8_concat_rank64(input_a.data_ptr(), input_b.data_ptr(), down_ptr,
                                  output.data_ptr(), static_cast<float *>(ascales.data_ptr()),
                                  act_ptr, scratch_ptr, partial_ptr, n_partials, M_in, M, K_a, K_b,
                                  stream);
      break;
    case 128:
      quantize_w8a8_concat_rank128(input_a.data_ptr(), input_b.data_ptr(), down_ptr,
                                   output.data_ptr(), static_cast<float *>(ascales.data_ptr()),
                                   act_ptr, scratch_ptr, partial_ptr, n_partials, M_in, M, K_a, K_b,
                                   stream);
      break;
  }
  checkCUDA(cudaGetLastError());
}

void lora_down_w8a8(Tensor input, Tensor lora_down, Tensor lora_act, Tensor lora_scratch) {
  auto require = [](bool condition, const char *message) {
    if (!condition) {
      throw std::runtime_error(spdlog::fmt_lib::format("lora_down_w8a8: {}", message));
    }
  };
  require(input.valid() && input.ndims() == 2 && input.dtype() == Tensor::BF16 && input.is_cuda() &&
            input.is_contiguous(),
          "input must be a contiguous BF16 CUDA 2D tensor");
  require(lora_down.valid() && lora_down.ndims() == 2 && lora_down.dtype() == Tensor::BF16 &&
            lora_down.is_cuda() && lora_down.is_contiguous(),
          "lora_down must be a contiguous BF16 CUDA 2D tensor");
  require(lora_act.valid() && lora_act.ndims() == 2 && lora_act.dtype() == Tensor::BF16 &&
            lora_act.is_cuda() && lora_act.is_contiguous(),
          "lora_act must be a contiguous BF16 CUDA 2D tensor");
  const int M_in = input.size(0);
  const int K = input.size(1);
  const int rank = lora_down.size(0);
  const int M = lora_act.size(0);
  require(rank == 32 || rank == 64 || rank == 128, "rank must be 32, 64 or 128");
  require(K > 0 && K % 64 == 0, "K must be a positive multiple of 64");
  require(lora_down.size(1) == K, "lora_down must have shape [rank, K]");
  require(M_in > 0 && M >= M_in && M % 128 == 0, "M must be padded to a multiple of 128");
  require(lora_act.size(1) == rank, "lora_act must have shape [M_pad, rank]");
  require(reinterpret_cast<std::uintptr_t>(input.data_ptr()) % alignof(uint4) == 0,
          "input must be 16-byte aligned");
  auto *scratch_ptr =
    lora_scratch.valid() ? static_cast<float *>(lora_scratch.data_ptr()) : nullptr;
  cudaStream_t stream = getCurrentCUDAStream();
  switch (rank) {
    case 32:
      lora_down_w8a8_rank32(input.data_ptr(), lora_down.data_ptr(), lora_act.data_ptr(),
                            scratch_ptr, M_in, M, K, stream);
      break;
    case 64:
      lora_down_w8a8_rank64(input.data_ptr(), lora_down.data_ptr(), lora_act.data_ptr(),
                            scratch_ptr, M_in, M, K, stream);
      break;
    case 128:
      lora_down_w8a8_rank128(input.data_ptr(), lora_down.data_ptr(), lora_act.data_ptr(),
                             scratch_ptr, M_in, M, K, stream);
      break;
  }
  checkCUDA(cudaGetLastError());
}

}  // namespace svdq::cute_kernels
