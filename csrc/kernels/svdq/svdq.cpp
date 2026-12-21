// Adapted from nunchaku/nunchaku/csrc/pybind.cpp
//
// Definitions of the two public SVDQ dispatchers plus their registrar. The extension itself is
// defined in `csrc/kernels/ops.cpp`, so this TU must not define a `PYBIND11_MODULE` of its own.
//
// Packed W1/W2/W3 quantization follows the standard two-stage NVFP4 contract:
//   s_c[n] = BF16(max_g A[n,g] / (448 * C_b))
//   s_g[n,g] = FP8_E4M3(A[n,g] / (s_c[n] * C_b))
//   q = nearest(Q_b, R / (s_c * s_g)),  R_hat = s_c * s_g * Q_b[q]
// C_b is 6 for W3 and 1.5 for W1/W2. W1/W2 stages=3 keeps s_c/s_g and adds
// four 2-bit per-4 exponents that select a table of legal E2M1 magnitudes. The
// tables are folded into the nibble, so this dispatcher still routes to the
// same W4A4 block-scaled MMA; see gemm_w4a4.cuh and gemm_wNa4.cu for the
// complete equations and bit layout.
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "svdq.h"
#include "runtime.h"
#include "native/zgemm.h"
#include "cute/fp4/gemm/gemm_w4a4.h"
#include "cute/fp4/quantize/quantize.h"
#include "cute/fp6/gemm/gemm_w6a6.h"
#include "cute/fp6/quantize/quantize_w6a6.h"
#include "cute/fp8/gemm/gemm_w8a8.h"
#include "cute/fp8/gemm/gemm_w4a8.h"
#include "cute/fp8/quantize/quantize_w8a8.h"
#include "cute/fp8/quantize/quantize_w4a8.h"
#include "cute/fp4/gemm/gemm_wNa4.h"

namespace py = pybind11;

namespace cache_dit::svdq {

// The host-side routing types still live in the global `svdq` namespace next to the kernel
// implementations; pull them in so this file reads like the other `cache_dit::<family>` layers.
using ::svdq::GateAct;
using ::svdq::LoraLayout;
using ::svdq::RuntimeKernel;
using ::svdq::RuntimeParams;

namespace {

Tensor get_tensor(std::optional<torch::Tensor> &tensor) {
  Tensor result = tensor.has_value() ? from_torch(tensor.value()) : Tensor{};
  if (result.valid()) {
    spdlog::trace("  {}", result.shape.str());
  } else {
    spdlog::trace("  <invalid>");
  }
  return result;
}

// CuTe-backed LoRA-down layout selector. Native runtime is always kNative.
LoraLayout parse_lora_layout(const std::string &lora_layout) {
  if (lora_layout == "native") {
    return LoraLayout::kNative;
  }
  if (lora_layout == "row_major") {
    return LoraLayout::kRowMajor;
  }
  throw std::runtime_error("lora_layout must be 'native' or 'row_major', got '" + lora_layout +
                           "'.");
}

GateAct parse_gate_act(const std::string &gate_act) {
  if (gate_act == "silu") {
    return GateAct::kSiLU;
  }
  if (gate_act == "gelu_tanh") {
    return GateAct::kGeluTanh;
  }
  if (gate_act == "gelu") {
    return GateAct::kGeluExact;
  }
  throw std::runtime_error("gate_act must be 'silu', 'gelu_tanh', or 'gelu', got '" + gate_act +
                           "'.");
}

RuntimeParams make_runtime_params(const std::string &runtime, bool fp4, float alpha,
                                  bool act_unsigned) {
  RuntimeParams params;
  if (runtime == "native") {
    params.kernel = RuntimeKernel::kNative;
  } else if (runtime == "cute") {
    params.kernel = RuntimeKernel::kCuTe;
  } else {
    throw std::runtime_error("runtime must be 'native' or 'cute', got '" + runtime + "'.");
  }
  params.fp4 = fp4;
  params.alpha = alpha;
  params.act_unsigned = act_unsigned;
  return params;
}

}  // namespace

void gemm_w4a4(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
               std::optional<torch::Tensor> out, std::optional<torch::Tensor> qout,
               std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> wscales,
               std::optional<torch::Tensor> oscales, std::optional<torch::Tensor> lora_act_in,
               std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> lora_down,
               std::optional<torch::Tensor> lora_act_out, std::optional<torch::Tensor> bias,
               std::optional<torch::Tensor> smooth_factor, bool act_unsigned,
               std::vector<float> lora_scales, bool fuse_silu, bool fp4, float alpha,
               std::optional<torch::Tensor> wcscales, const std::string &runtime,
               const std::string &lora_layout) {
  const RuntimeParams params = make_runtime_params(runtime, fp4, alpha, act_unsigned);
  const auto layout = parse_lora_layout(lora_layout);
  TorchOpContext ctx;

  if (params.kernel == RuntimeKernel::kCuTe) {
    if (!params.fp4) {
      throw std::runtime_error("runtime='cute' implements the NVFP4 path only; pass fp4=True.");
    }
    // The row-major D contract is BF16, which cannot take part in the cross-CTA reduction, so the
    // fused epilogue accumulates into an FP32 scratch that a finalize pass then rounds. The native
    // layout writes the FP32 fragment D in place and only needs its atomic target cleared.
    torch::Tensor lora_scratch;
    if (qout.has_value() && lora_act_out.has_value()) {
      if (layout == LoraLayout::kNative) {
        lora_act_out->zero_();
      } else {
        lora_scratch = at::zeros({lora_act_out->size(0), lora_act_out->size(1)},
                                 lora_act_out->options().dtype(at::kFloat));
      }
    }
    // `::Tensor` is the global lightweight descriptor; the unqualified name would resolve to
    // `cache_dit::svdq`, which has no such type.
    ::Tensor scratch;
    if (lora_scratch.defined()) {
      scratch = from_torch(lora_scratch);
    }
    // `::svdq::` is required: inside `cache_dit::svdq` the leftmost `svdq` would otherwise
    // resolve to this namespace, which does not contain the kernel namespaces.
    ::svdq::cute_kernels::gemm_w4a4(
      get_tensor(act), get_tensor(wgt), get_tensor(out), get_tensor(ascales), get_tensor(wscales),
      get_tensor(lora_act_in), get_tensor(lora_up), get_tensor(bias), get_tensor(wcscales),
      std::move(lora_scales), params.alpha, layout, get_tensor(qout), get_tensor(oscales),
      get_tensor(lora_down), get_tensor(lora_act_out), scratch, get_tensor(smooth_factor),
      fuse_silu);
    return;
  }

  if (layout != LoraLayout::kNative) {
    throw std::runtime_error("runtime='native' only supports lora_layout='native'.");
  }
  // Fully qualified on purpose: this function shares its name with the native entry point.
  ::svdq::native_kernels::gemm_w4a4(
    get_tensor(act), get_tensor(wgt), get_tensor(out), get_tensor(qout), get_tensor(ascales),
    get_tensor(wscales), get_tensor(oscales), get_tensor(lora_act_in), get_tensor(lora_up),
    get_tensor(lora_down), get_tensor(lora_act_out), get_tensor(bias), get_tensor(smooth_factor),
    params.act_unsigned, std::move(lora_scales), fuse_silu, params.fp4, params.alpha,
    get_tensor(wcscales));
}

void quantize_w4a4(std::optional<torch::Tensor> input, std::optional<torch::Tensor> output,
                   std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> lora_down,
                   std::optional<torch::Tensor> lora_act, std::optional<torch::Tensor> smooth,
                   std::optional<torch::Tensor> gate, bool fuse_glu, bool fp4,
                   std::vector<float> lora_scales, const std::string &lora_layout,
                   const std::string &gate_act_name, bool gate_first) {
  const auto layout = parse_lora_layout(lora_layout);
  const auto gate_act = parse_gate_act(gate_act_name);
  if (gate_first && (!fuse_glu || gate.has_value())) {
    throw std::runtime_error("gate_first=True is only valid with fuse_glu=True and gate=None.");
  }
  TorchOpContext ctx;
  if (layout == LoraLayout::kRowMajor) {
    if (!fp4) {
      throw std::runtime_error("lora_layout='row_major' implements the NVFP4 producer only.");
    }
    const int64_t rank = lora_down && lora_down->dim() > 0 ? lora_down->size(-1) : 0;
    const int64_t K = input && input->dim() > 0 ? input->size(-1) : 0;
    if (input && input->dim() > 0 && K <= 0) {
      throw std::runtime_error("quantize_w4a4 requires a non-empty input channel dimension.");
    }
    const int64_t M = K > 0 ? input->numel() / K : 0;
    torch::Tensor lora_scratch_t;
    if (input && lora_down && input->dim() > 0 && lora_down->dim() > 0) {
      // Small rank64 producers use the fused schedule to avoid scratch/finalize overhead and
      // launch more CTAs. Long-K keeps split-K for its additional K-dimension parallelism.
      const bool use_small_fused = rank == 64 && M <= 512 && K <= 3072;
      const bool use_split_k = ::svdq::cute_kernels::is_specialized_rank(rank) &&
                               (rank != 32 || M <= 8192) && !use_small_fused;
      if (use_split_k) {
        lora_scratch_t = at::empty({M, rank}, input->options().dtype(at::kFloat));
      }
    }
    ::Tensor lora_scratch;
    if (lora_scratch_t.defined()) {
      lora_scratch = from_torch(lora_scratch_t);
    }
    auto quantize = &::svdq::cute_kernels::quantize_uni;
    if (rank == 32 && K > 3072) {
      // Keep the universal producer for rank32/K3072, where it remains faster at 2K/4K/8K.
      quantize = &::svdq::cute_kernels::quantize_r32;
    } else if (rank == 64) {
      quantize = &::svdq::cute_kernels::quantize_r64;
    } else if (rank == 128) {
      quantize = &::svdq::cute_kernels::quantize_r128;
    }
    quantize(get_tensor(input), get_tensor(output), get_tensor(ascales), get_tensor(lora_down),
             get_tensor(lora_act), get_tensor(smooth), std::move(lora_scales), lora_scratch,
             get_tensor(gate), fuse_glu, gate_act, gate_first);
    return;
  }
  ::svdq::native_kernels::quantize_w4a4(get_tensor(input), get_tensor(output), get_tensor(ascales),
                                        get_tensor(lora_down), get_tensor(lora_act),
                                        get_tensor(smooth), get_tensor(gate), fuse_glu, fp4,
                                        gate_act, gate_first);
}

void gemm_w8a8(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
               std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
               std::optional<torch::Tensor> wscales, std::optional<torch::Tensor> lora_act_in,
               std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias) {
  TorchOpContext ctx;
  ::svdq::cute_kernels::gemm_w8a8(get_tensor(act), get_tensor(wgt), get_tensor(out),
                                  get_tensor(ascales), get_tensor(wscales), get_tensor(lora_act_in),
                                  get_tensor(lora_up), get_tensor(bias));
}

void gemm_w4a8(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
               std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
               std::optional<torch::Tensor> wscales, std::optional<torch::Tensor> lora_act_in,
               std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias) {
  TorchOpContext ctx;
  ::svdq::cute_kernels::gemm_w4a8(get_tensor(act), get_tensor(wgt), get_tensor(out),
                                  get_tensor(ascales), get_tensor(wscales), get_tensor(lora_act_in),
                                  get_tensor(lora_up), get_tensor(bias));
}

static torch::Tensor allocate_lora_scratch(std::optional<torch::Tensor> const &input,
                                           std::optional<torch::Tensor> const &lora_down,
                                           int (*k_splits)(int, int)) {
  const int64_t rank = lora_down && lora_down->dim() == 2 ? lora_down->size(0) : 0;
  if (rank > 0 && input && input->dim() == 2) {
    const int M = static_cast<int>(input->size(0));
    const int K = static_cast<int>(input->size(1));
    const int splits = k_splits(M, K);
    if (splits > 1) {
      return at::empty({splits, M, rank}, input->options().dtype(at::kFloat));
    }
  }
  return {};
}

static torch::Tensor allocate_lora_scratch_dims(torch::Tensor const &like, int64_t M, int64_t K,
                                                int64_t rank, int (*k_splits)(int, int)) {
  if (rank > 0) {
    const int splits = k_splits(static_cast<int>(M), static_cast<int>(K));
    if (splits > 1) {
      return at::empty({splits, M, rank}, like.options().dtype(at::kFloat));
    }
  }
  return {};
}

void quantize_w8a8(std::optional<torch::Tensor> input, std::optional<torch::Tensor> output,
                   std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> lora_down,
                   std::optional<torch::Tensor> lora_act, std::optional<torch::Tensor> smooth,
                   bool identity_smooth, std::optional<torch::Tensor> partial_amax) {
  TorchOpContext ctx;
  torch::Tensor scratch =
    allocate_lora_scratch(output, lora_down, &::svdq::cute_kernels::quantize_w8a8_k_splits);
  ::svdq::cute_kernels::quantize_w8a8(
    get_tensor(input), get_tensor(output), get_tensor(ascales), get_tensor(lora_down),
    get_tensor(lora_act), get_tensor(smooth), scratch.defined() ? from_torch(scratch) : ::Tensor{},
    identity_smooth, get_tensor(partial_amax));
}

void gemm_w8a8_act(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
                   std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
                   std::optional<torch::Tensor> wscales, std::optional<torch::Tensor> lora_act_in,
                   std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias,
                   int64_t mode, std::optional<torch::Tensor> side,
                   std::optional<torch::Tensor> partial_amax, int64_t m_in) {
  TorchOpContext ctx;
  ::svdq::cute_kernels::gemm_w8a8_act(
    get_tensor(act), get_tensor(wgt), get_tensor(out), get_tensor(ascales), get_tensor(wscales),
    get_tensor(lora_act_in), get_tensor(lora_up), get_tensor(bias), static_cast<int>(mode),
    get_tensor(side), get_tensor(partial_amax), static_cast<int>(m_in));
}

void gemm_w8a8_residual(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
                        std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
                        std::optional<torch::Tensor> wscales,
                        std::optional<torch::Tensor> lora_act_in,
                        std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias,
                        std::optional<torch::Tensor> residual,
                        std::optional<torch::Tensor> gate_rows,
                        std::optional<torch::Tensor> gate_mask, int64_t gate_seq_len, int64_t batch,
                        int64_t m_in) {
  TorchOpContext ctx;
  ::svdq::cute_kernels::gemm_w8a8_residual(
    get_tensor(act), get_tensor(wgt), get_tensor(out), get_tensor(ascales), get_tensor(wscales),
    get_tensor(lora_act_in), get_tensor(lora_up), get_tensor(bias), get_tensor(residual),
    get_tensor(gate_rows), get_tensor(gate_mask), static_cast<int>(gate_seq_len),
    static_cast<int>(batch), static_cast<int>(m_in));
}

void gemm_w8a8_gate_up(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
                       std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
                       std::optional<torch::Tensor> wscales,
                       std::optional<torch::Tensor> lora_act_gate,
                       std::optional<torch::Tensor> lora_up,
                       std::optional<torch::Tensor> lora_act_up, std::optional<torch::Tensor> bias,
                       std::optional<torch::Tensor> partial_amax, int64_t m_in) {
  TorchOpContext ctx;
  ::svdq::cute_kernels::gemm_w8a8_gate_up(
    get_tensor(act), get_tensor(wgt), get_tensor(out), get_tensor(ascales), get_tensor(wscales),
    get_tensor(lora_act_gate), get_tensor(lora_up), get_tensor(lora_act_up), get_tensor(bias),
    get_tensor(partial_amax), static_cast<int>(m_in));
}

void gemm_w8a8_qkv(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt_q,
                   std::optional<torch::Tensor> wgt_k, std::optional<torch::Tensor> wgt_v,
                   std::optional<torch::Tensor> out_q, std::optional<torch::Tensor> out_k,
                   std::optional<torch::Tensor> out_v, std::optional<torch::Tensor> ascales,
                   std::optional<torch::Tensor> wscales_q, std::optional<torch::Tensor> wscales_k,
                   std::optional<torch::Tensor> wscales_v, std::optional<torch::Tensor> lora_act_q,
                   std::optional<torch::Tensor> lora_up_q, std::optional<torch::Tensor> lora_act_k,
                   std::optional<torch::Tensor> lora_up_k, std::optional<torch::Tensor> lora_act_v,
                   std::optional<torch::Tensor> lora_up_v, std::optional<torch::Tensor> bias_q,
                   std::optional<torch::Tensor> bias_k, std::optional<torch::Tensor> bias_v) {
  TorchOpContext ctx;
  ::svdq::cute_kernels::gemm_w8a8_qkv(
    get_tensor(act), get_tensor(wgt_q), get_tensor(wgt_k), get_tensor(wgt_v), get_tensor(out_q),
    get_tensor(out_k), get_tensor(out_v), get_tensor(ascales), get_tensor(wscales_q),
    get_tensor(wscales_k), get_tensor(wscales_v), get_tensor(lora_act_q), get_tensor(lora_up_q),
    get_tensor(lora_act_k), get_tensor(lora_up_k), get_tensor(lora_act_v), get_tensor(lora_up_v),
    get_tensor(bias_q), get_tensor(bias_k), get_tensor(bias_v));
}

void quantize_w8a8_concat(std::optional<torch::Tensor> input_a,
                          std::optional<torch::Tensor> input_b, std::optional<torch::Tensor> smooth,
                          std::optional<torch::Tensor> lora_down,
                          std::optional<torch::Tensor> output, std::optional<torch::Tensor> ascales,
                          std::optional<torch::Tensor> lora_act,
                          std::optional<torch::Tensor> partial_amax, bool identity_smooth) {
  TorchOpContext ctx;
  torch::Tensor scratch;
  if (output && lora_down && output->dim() == 2 && lora_down->dim() == 2 &&
      lora_down->size(0) > 0) {
    scratch =
      allocate_lora_scratch_dims(*output, output->size(0), output->size(1), lora_down->size(0),
                                 &::svdq::cute_kernels::quantize_w8a8_k_splits);
  }
  ::svdq::cute_kernels::quantize_w8a8_concat(
    get_tensor(input_a), get_tensor(input_b), get_tensor(smooth), get_tensor(lora_down),
    get_tensor(output), get_tensor(ascales), get_tensor(lora_act),
    scratch.defined() ? from_torch(scratch) : ::Tensor{}, get_tensor(partial_amax),
    identity_smooth);
}

void lora_down_w8a8(std::optional<torch::Tensor> input, std::optional<torch::Tensor> lora_down,
                    std::optional<torch::Tensor> lora_act) {
  TorchOpContext ctx;
  torch::Tensor scratch;
  if (input && lora_down && lora_act && input->dim() == 2 && lora_down->dim() == 2 &&
      lora_act->dim() == 2 && lora_down->size(0) > 0) {
    scratch =
      allocate_lora_scratch_dims(*lora_act, lora_act->size(0), input->size(1), lora_down->size(0),
                                 &::svdq::cute_kernels::quantize_w8a8_k_splits);
  }
  ::svdq::cute_kernels::lora_down_w8a8(get_tensor(input), get_tensor(lora_down),
                                       get_tensor(lora_act),
                                       scratch.defined() ? from_torch(scratch) : ::Tensor{});
}

void quantize_w4a8(std::optional<torch::Tensor> input, std::optional<torch::Tensor> output,
                   std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> lora_down,
                   std::optional<torch::Tensor> lora_act, std::optional<torch::Tensor> smooth) {
  TorchOpContext ctx;
  torch::Tensor scratch =
    allocate_lora_scratch(output, lora_down, &::svdq::cute_kernels::quantize_w8a8_k_splits);
  ::svdq::cute_kernels::quantize_w4a8(
    get_tensor(input), get_tensor(output), get_tensor(ascales), get_tensor(lora_down),
    get_tensor(lora_act), get_tensor(smooth), scratch.defined() ? from_torch(scratch) : ::Tensor{});
}

void gemm_w6a6(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt,
               std::optional<torch::Tensor> out, std::optional<torch::Tensor> ascales,
               std::optional<torch::Tensor> wscales, std::optional<torch::Tensor> asf,
               std::optional<torch::Tensor> wsf, std::optional<torch::Tensor> lora_act_in,
               std::optional<torch::Tensor> lora_up, std::optional<torch::Tensor> bias) {
  TorchOpContext ctx;
  ::svdq::cute_kernels::gemm_w6a6(get_tensor(act), get_tensor(wgt), get_tensor(out),
                                  get_tensor(ascales), get_tensor(wscales), get_tensor(asf),
                                  get_tensor(wsf), get_tensor(lora_act_in), get_tensor(lora_up),
                                  get_tensor(bias));
}

void quantize_w6a6(std::optional<torch::Tensor> input, std::optional<torch::Tensor> output,
                   std::optional<torch::Tensor> asf, std::optional<torch::Tensor> lora_down,
                   std::optional<torch::Tensor> lora_act, std::optional<torch::Tensor> smooth) {
  TorchOpContext ctx;
  torch::Tensor scratch =
    allocate_lora_scratch(input, lora_down, &::svdq::cute_kernels::quantize_w6a6_k_splits);
  ::svdq::cute_kernels::quantize_w6a6(
    get_tensor(input), get_tensor(output), get_tensor(asf), get_tensor(lora_down),
    get_tensor(lora_act), get_tensor(smooth), scratch.defined() ? from_torch(scratch) : ::Tensor{});
}

void expand_wna4(std::optional<torch::Tensor> wgt_lo, std::optional<torch::Tensor> wgt_hi,
                 std::optional<torch::Tensor> out, int64_t bits, int64_t K,
                 std::optional<torch::Tensor> wgt_micro, int64_t inner_group) {
  TorchOpContext ctx;
  ::svdq::cute_kernels::expand_wna4(get_tensor(wgt_lo), get_tensor(wgt_hi), get_tensor(out),
                                    static_cast<int>(bits), static_cast<int>(K),
                                    get_tensor(wgt_micro), static_cast<int>(inner_group));
}

void gemm_wna4(std::optional<torch::Tensor> act, std::optional<torch::Tensor> wgt_lo,
               std::optional<torch::Tensor> wgt_hi, std::optional<torch::Tensor> out,
               std::optional<torch::Tensor> ascales, std::optional<torch::Tensor> wscales,
               std::optional<torch::Tensor> lora_act_in, std::optional<torch::Tensor> lora_up,
               std::optional<torch::Tensor> bias, std::optional<torch::Tensor> wcscales,
               double alpha, int64_t K, int64_t bits, std::optional<torch::Tensor> wgt_micro,
               int64_t inner_group) {
  TorchOpContext ctx;
  const float alpha_f = static_cast<float>(alpha);
  if (bits == 1) {
    ::svdq::cute_kernels::gemm_w1a4(
      get_tensor(act), get_tensor(wgt_lo), get_tensor(out), get_tensor(ascales),
      get_tensor(wscales), get_tensor(lora_act_in), get_tensor(lora_up), get_tensor(bias),
      get_tensor(wcscales), alpha_f, static_cast<int>(K), get_tensor(wgt_hi), get_tensor(wgt_micro),
      static_cast<int>(inner_group));
  } else if (bits == 2) {
    ::svdq::cute_kernels::gemm_w2a4(
      get_tensor(act), get_tensor(wgt_lo), get_tensor(out), get_tensor(ascales),
      get_tensor(wscales), get_tensor(lora_act_in), get_tensor(lora_up), get_tensor(bias),
      get_tensor(wcscales), alpha_f, static_cast<int>(K), get_tensor(wgt_hi), get_tensor(wgt_micro),
      static_cast<int>(inner_group));
  } else if (bits == 3) {
    ::svdq::cute_kernels::gemm_w3a4(
      get_tensor(act), get_tensor(wgt_lo), get_tensor(out), get_tensor(ascales),
      get_tensor(wscales), get_tensor(lora_act_in), get_tensor(lora_up), get_tensor(bias),
      get_tensor(wcscales), alpha_f, static_cast<int>(K), get_tensor(wgt_hi), get_tensor(wgt_micro),
      static_cast<int>(inner_group));
  } else {
    TORCH_CHECK(false, "svdq_gemm_wna4 supports bits 1, 2 or 3");
  }
}

void register_svdq_ops(py::module_ &ops) {
  ops
    .def("svdq_gemm_w4a4", &gemm_w4a4, py::arg("act"), py::arg("wgt"), py::arg("out"),
         py::arg("qout"), py::arg("ascales"), py::arg("wscales"), py::arg("oscales"),
         py::arg("lora_act_in"), py::arg("lora_up"), py::arg("lora_down"), py::arg("lora_act_out"),
         py::arg("bias"), py::arg("smooth_factor"), py::arg("act_unsigned"), py::arg("lora_scales"),
         py::arg("fuse_silu"), py::arg("fp4"), py::arg("alpha"), py::arg("wcscales"),
         py::arg("runtime"), py::arg("lora_layout") = "native")
    .def("svdq_quantize_w4a4", &quantize_w4a4, py::arg("input"), py::arg("output"),
         py::arg("ascales"), py::arg("lora_down"), py::arg("lora_act"), py::arg("smooth"),
         py::arg("gate"), py::arg("fuse_glu"), py::arg("fp4"), py::arg("lora_scales"),
         py::arg("lora_layout") = "native", py::arg("gate_act") = "silu",
         py::arg("gate_first") = false)
    .def("svdq_gemm_w8a8", &gemm_w8a8, py::arg("act"), py::arg("wgt"), py::arg("out"),
         py::arg("ascales"), py::arg("wscales"), py::arg("lora_act_in"), py::arg("lora_up"),
         py::arg("bias"))
    .def("svdq_quantize_w8a8", &quantize_w8a8, py::arg("input"), py::arg("output"),
         py::arg("ascales"), py::arg("lora_down"), py::arg("lora_act"), py::arg("smooth"),
         py::arg("identity_smooth") = false, py::arg("partial_amax") = py::none())
    .def("svdq_gemm_w8a8_act", &gemm_w8a8_act, py::arg("act"), py::arg("wgt"), py::arg("out"),
         py::arg("ascales"), py::arg("wscales"), py::arg("lora_act_in"), py::arg("lora_up"),
         py::arg("bias"), py::arg("mode"), py::arg("side"), py::arg("partial_amax"),
         py::arg("m_in"))
    .def("svdq_gemm_w8a8_residual", &gemm_w8a8_residual, py::arg("act"), py::arg("wgt"),
         py::arg("out"), py::arg("ascales"), py::arg("wscales"), py::arg("lora_act_in"),
         py::arg("lora_up"), py::arg("bias"), py::arg("residual"), py::arg("gate_rows"),
         py::arg("gate_mask"), py::arg("gate_seq_len"), py::arg("batch"), py::arg("m_in"))
    .def("svdq_gemm_w8a8_gate_up", &gemm_w8a8_gate_up, py::arg("act"), py::arg("wgt"),
         py::arg("out"), py::arg("ascales"), py::arg("wscales"), py::arg("lora_act_gate"),
         py::arg("lora_up"), py::arg("lora_act_up"), py::arg("bias"), py::arg("partial_amax"),
         py::arg("m_in"))
    .def("svdq_gemm_w8a8_qkv", &gemm_w8a8_qkv, py::arg("act"), py::arg("wgt_q"), py::arg("wgt_k"),
         py::arg("wgt_v"), py::arg("out_q"), py::arg("out_k"), py::arg("out_v"), py::arg("ascales"),
         py::arg("wscales_q"), py::arg("wscales_k"), py::arg("wscales_v"), py::arg("lora_act_q"),
         py::arg("lora_up_q"), py::arg("lora_act_k"), py::arg("lora_up_k"), py::arg("lora_act_v"),
         py::arg("lora_up_v"), py::arg("bias_q"), py::arg("bias_k"), py::arg("bias_v"))
    .def("svdq_quantize_w8a8_concat", &quantize_w8a8_concat, py::arg("input_a"), py::arg("input_b"),
         py::arg("smooth"), py::arg("lora_down"), py::arg("output"), py::arg("ascales"),
         py::arg("lora_act"), py::arg("partial_amax"), py::arg("identity_smooth"))
    .def("svdq_lora_down_w8a8", &lora_down_w8a8, py::arg("input"), py::arg("lora_down"),
         py::arg("lora_act"))
    .def("svdq_gemm_w4a8", &gemm_w4a8, py::arg("act"), py::arg("wgt"), py::arg("out"),
         py::arg("ascales"), py::arg("wscales"), py::arg("lora_act_in"), py::arg("lora_up"),
         py::arg("bias"))
    .def("svdq_expand_wna4", &expand_wna4, py::arg("wgt_lo"), py::arg("wgt_hi"), py::arg("out"),
         py::arg("bits"), py::arg("K"), py::arg("wgt_micro") = py::none(),
         py::arg("inner_group") = 4)
    .def("svdq_gemm_wna4", &gemm_wna4, py::arg("act"), py::arg("wgt_lo"), py::arg("wgt_hi"),
         py::arg("out"), py::arg("ascales"), py::arg("wscales"), py::arg("lora_act_in"),
         py::arg("lora_up"), py::arg("bias"), py::arg("wcscales"), py::arg("alpha"), py::arg("K"),
         py::arg("bits"), py::arg("wgt_micro") = py::none(), py::arg("inner_group") = 4)
    .def("svdq_quantize_w4a8", &quantize_w4a8, py::arg("input"), py::arg("output"),
         py::arg("ascales"), py::arg("lora_down"), py::arg("lora_act"), py::arg("smooth"))
    .def("svdq_gemm_w6a6", &gemm_w6a6, py::arg("act"), py::arg("wgt"), py::arg("out"),
         py::arg("ascales"), py::arg("wscales"), py::arg("asf"), py::arg("wsf"),
         py::arg("lora_act_in"), py::arg("lora_up"), py::arg("bias"))
    .def("svdq_quantize_w6a6", &quantize_w6a6, py::arg("input"), py::arg("output"), py::arg("asf"),
         py::arg("lora_down"), py::arg("lora_act"), py::arg("smooth"));
}

}  // namespace cache_dit::svdq
