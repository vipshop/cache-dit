#include "quantize_w8a8.cuh"

namespace svdq::cute_kernels {

// Rank-64 instantiation of the fused activation producer, compiled independently of the other
// ranks.
void quantize_w8a8_rank64(void const *input, void const *smooth, void const *lora_down,
                          void *output, float *ascales, void *lora_act, float *lora_scratch,
                          int M_in, int M, int K, bool identity_smooth, float const *partial_amax,
                          int n_partials, cudaStream_t stream) {
  if (identity_smooth) {
    launch_quantize_w8a8<64, true>(input, smooth, lora_down, output, ascales, lora_act,
                                   lora_scratch, M_in, M, K, stream, partial_amax, n_partials);
  } else {
    launch_quantize_w8a8<64, false>(input, smooth, lora_down, output, ascales, lora_act,
                                    lora_scratch, M_in, M, K, stream);
  }
}

void quantize_w8a8_concat_rank64(void const *input_a, void const *input_b, void const *lora_down,
                                 void *output, float *ascales, void *lora_act, float *lora_scratch,
                                 float const *partial_b, int n_partials, int M_in, int M, int K_a,
                                 int K_b, cudaStream_t stream) {
  launch_quantize_w8a8_concat<64>(input_a, input_b, lora_down, output, ascales, lora_act,
                                  lora_scratch, partial_b, n_partials, M_in, M, K_a, K_b, stream);
}

void lora_down_w8a8_rank64(void const *input, void const *lora_down, void *lora_act,
                           float *lora_scratch, int M_in, int M, int K, cudaStream_t stream) {
  launch_lora_down_w8a8<64>(input, lora_down, lora_act, lora_scratch, M_in, M, K, stream);
}

}  // namespace svdq::cute_kernels
