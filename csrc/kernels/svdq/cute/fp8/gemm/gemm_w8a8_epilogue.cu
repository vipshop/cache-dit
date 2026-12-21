#include "gemm_w8a8.h"

#include <stdexcept>

#include "common.h"
#include "gemm_w8a8.cuh"

namespace svdq::cute_kernels {

namespace {

void check_gemm_operands(Tensor const &act, Tensor const &wgt, Tensor const &out,
                         Tensor const &ascales, Tensor const &wscales, Tensor const &lora_act_in,
                         Tensor const &lora_up, Tensor const &bias, int &M, int &N, int &K,
                         int &rank, const char *tag) {
  auto require = [tag](bool condition, const char *message) {
    if (!condition) {
      throw std::runtime_error(spdlog::fmt_lib::format("{}: {}", tag, message));
    }
  };
  int device = 0;
  int major = 0;
  checkCUDA(cudaGetDevice(&device));
  checkCUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  require(major >= 12, "the W8A8 GEMM requires an sm120 or newer device");
  require(act.valid() && act.ndims() == 2, "act must be a valid 2D tensor");
  require(wgt.valid() && wgt.ndims() == 2, "wgt must be a valid 2D tensor");
  require(out.valid() && out.ndims() == 2, "out must be a valid 2D tensor");
  require(ascales.valid() && wscales.valid(), "ascales/wscales must be valid tensors");
  require(lora_up.valid() == lora_act_in.valid(),
          "lora_act_in and lora_up must be supplied together");
  if (lora_up.valid()) {
    require(lora_up.ndims() == 2 && lora_act_in.ndims() == 2,
            "lora_act_in/lora_up must be 2D tensors");
  }
  M = act.size(0);
  K = act.size(1);
  N = wgt.size(0);
  rank = lora_up.valid() ? lora_up.size(1) : 0;
  require(act.dtype() == Tensor::FP8_E4M3 && wgt.dtype() == Tensor::FP8_E4M3,
          "act/wgt must be FP8_E4M3");
  require(out.dtype() == Tensor::BF16, "out must be BF16");
  require(ascales.dtype() == Tensor::FP32 && wscales.dtype() == Tensor::FP32,
          "ascales/wscales must be FP32");
  require(act.is_cuda() && wgt.is_cuda() && out.is_cuda(), "act/wgt/out must be CUDA tensors");
  require(act.is_contiguous() && wgt.is_contiguous() && out.is_contiguous(),
          "act/wgt/out must be contiguous");
  require(ascales.is_contiguous() && wscales.is_contiguous(), "ascales/wscales must be contiguous");
  require(ascales.is_cuda() && wscales.is_cuda(), "ascales/wscales must be CUDA tensors");
  require(wgt.size(1) == K, "wgt must have the same K extent as act");
  require(ascales.numel() == M && wscales.numel() == N,
          "ascales/wscales must have one entry per row/column");
  require(M % 128 == 0 && N % 128 == 0 && K % 128 == 0, "M, N and K must all be multiples of 128");
  require(rank == 0 || rank == 32 || rank == 64 || rank == 128, "rank must be 0, 32, 64 or 128");
  if (rank > 0) {
    require(lora_act_in.valid() && lora_act_in.ndims() == 2, "lora_act_in must be [M, R]");
    require(lora_act_in.size(0) == M && lora_act_in.size(1) == rank,
            "lora_act_in must have shape [M, R]");
    require(lora_up.size(0) == N, "lora_up must have shape [N, R]");
    require(lora_act_in.dtype() == Tensor::BF16 && lora_up.dtype() == Tensor::BF16,
            "lora tensors must be BF16");
    require(lora_act_in.is_contiguous() && lora_up.is_contiguous(),
            "lora tensors must be contiguous");
  }
  if (bias.valid()) {
    require(bias.dtype() == Tensor::BF16 && bias.numel() == N, "bias must be BF16 [N]");
    require(bias.is_contiguous(), "bias must be contiguous");
  }
}

void check_partial(Tensor const &partial, int n_partials, int M, const char *tag) {
  if (!partial.valid() || partial.ndims() != 2 || partial.dtype() != Tensor::FP32 ||
      !partial.is_cuda() || !partial.is_contiguous() || partial.size(0) != n_partials ||
      partial.size(1) != M) {
    throw std::runtime_error(spdlog::fmt_lib::format(
      "{}: partial_amax must be contiguous FP32 CUDA [{} , {}]", tag, n_partials, M));
  }
}

}  // namespace

void gemm_w8a8_act(Tensor act, Tensor wgt, Tensor out, Tensor ascales, Tensor wscales,
                   Tensor lora_act_in, Tensor lora_up, Tensor bias, int mode, Tensor side,
                   Tensor partial_amax, int m_in) {
  const char *tag = "gemm_w8a8_act";
  auto require = [tag](bool condition, const char *message) {
    if (!condition) {
      throw std::runtime_error(spdlog::fmt_lib::format("{}: {}", tag, message));
    }
  };
  int M = 0, N = 0, K = 0, rank = 0;
  check_gemm_operands(act, wgt, out, ascales, wscales, lora_act_in, lora_up, bias, M, N, K, rank,
                      tag);
  require(out.size(0) == M && out.size(1) == N, "out must have shape [M, N]");
  require(mode >= 1 && mode <= 3, "mode must be 1 (gelu_tanh), 2 (silu) or 3 (mul_side)");
  require(m_in >= 1 && m_in <= M, "m_in must be in [1, M]");
  check_partial(partial_amax, 2 * N / 128, M, tag);
  if (mode == 3) {
    require(side.valid() && side.ndims() == 2 && side.dtype() == Tensor::BF16 && side.is_cuda() &&
              side.is_contiguous() && side.size(0) == M && side.size(1) == N,
            "side must be contiguous BF16 CUDA [M, N]");
  }

  W8A8EpilogueParams epi;
  epi.mode = mode;
  epi.m_in = m_in;
  epi.partial_amax = static_cast<float *>(partial_amax.data_ptr());
  epi.side = mode == 3 ? static_cast<cutlass::bfloat16_t const *>(side.data_ptr()) : nullptr;

  auto const *lora_act =
    rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_act_in.data_ptr()) : nullptr;
  auto const *lora_up_ptr =
    rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_up.data_ptr()) : nullptr;
  auto const *bias_ptr =
    bias.valid() ? static_cast<cutlass::bfloat16_t const *>(bias.data_ptr()) : nullptr;
  auto *ascales_ptr = static_cast<float const *>(ascales.data_ptr());
  auto *wscales_ptr = static_cast<float const *>(wscales.data_ptr());
  cudaStream_t stream = getCurrentCUDAStream();
  switch (mode) {
    case 1:
      launch_gemm_w8a8_traits<W8A8CuteTraits<128, 2, 128, false, 1>>(
        act.data_ptr(), wgt.data_ptr(), out.data_ptr(), ascales_ptr, wscales_ptr, lora_act, nullptr,
        lora_up_ptr, bias_ptr, M, N, K, rank, epi, stream);
      break;
    case 2:
      launch_gemm_w8a8_traits<W8A8CuteTraits<128, 2, 128, false, 2>>(
        act.data_ptr(), wgt.data_ptr(), out.data_ptr(), ascales_ptr, wscales_ptr, lora_act, nullptr,
        lora_up_ptr, bias_ptr, M, N, K, rank, epi, stream);
      break;
    default:
      launch_gemm_w8a8_traits<W8A8CuteTraits<128, 2, 128, false, 3>>(
        act.data_ptr(), wgt.data_ptr(), out.data_ptr(), ascales_ptr, wscales_ptr, lora_act, nullptr,
        lora_up_ptr, bias_ptr, M, N, K, rank, epi, stream);
      break;
  }
  checkCUDA(cudaGetLastError());
}

void gemm_w8a8_residual(Tensor act, Tensor wgt, Tensor out, Tensor ascales, Tensor wscales,
                        Tensor lora_act_in, Tensor lora_up, Tensor bias, Tensor residual,
                        Tensor gate_rows, Tensor gate_mask, int gate_seq_len, int batch, int m_in) {
  const char *tag = "gemm_w8a8_residual";
  auto require = [tag](bool condition, const char *message) {
    if (!condition) {
      throw std::runtime_error(spdlog::fmt_lib::format("{}: {}", tag, message));
    }
  };
  int M = 0, N = 0, K = 0, rank = 0;
  check_gemm_operands(act, wgt, out, ascales, wscales, lora_act_in, lora_up, bias, M, N, K, rank,
                      tag);
  require(out.size(0) == M && out.size(1) == N, "out must have shape [M, N]");
  require(batch == 1, "residual epilogue supports batch == 1");
  require(m_in >= 1 && m_in <= M, "m_in must be in [1, M]");
  require(gate_seq_len == m_in, "gate_seq_len must equal m_in for batch == 1");
  require(residual.valid() && residual.ndims() == 2 && residual.dtype() == Tensor::BF16 &&
            residual.is_cuda() && residual.is_contiguous() && residual.size(0) == m_in &&
            residual.size(1) == N,
          "residual must be contiguous BF16 CUDA [m_in, N]");
  require(gate_rows.valid() && gate_rows.ndims() == 2 && gate_rows.dtype() == Tensor::BF16 &&
            gate_rows.is_cuda() && gate_rows.is_contiguous() && gate_rows.size(1) == N &&
            (gate_rows.size(0) == 1 || gate_rows.size(0) == 2),
          "gate_rows must be contiguous BF16 CUDA [1 or 2, N]");
  if (gate_mask.valid()) {
    require(gate_mask.dtype() == Tensor::INT8 && gate_mask.ndims() == 1 && gate_mask.is_cuda() &&
              gate_mask.is_contiguous() && gate_mask.numel() == gate_seq_len,
            "gate_mask must be a contiguous uint8 CUDA vector of length gate_seq_len");
    require(gate_rows.size(0) == 2, "gate_mask requires two gate_rows entries");
  }

  W8A8EpilogueParams epi;
  epi.mode = 4;
  epi.m_in = m_in;
  epi.gate_seq_len = gate_seq_len;
  epi.batch = batch;
  epi.residual = static_cast<cutlass::bfloat16_t const *>(residual.data_ptr());
  epi.gate_rows = static_cast<cutlass::bfloat16_t const *>(gate_rows.data_ptr());
  epi.gate_mask = gate_mask.valid() ? static_cast<uint8_t const *>(gate_mask.data_ptr()) : nullptr;

  auto const *lora_act =
    rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_act_in.data_ptr()) : nullptr;
  auto const *lora_up_ptr =
    rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_up.data_ptr()) : nullptr;
  auto const *bias_ptr =
    bias.valid() ? static_cast<cutlass::bfloat16_t const *>(bias.data_ptr()) : nullptr;
  launch_gemm_w8a8_traits<W8A8CuteTraits<128, 2, 128, false, 4>>(
    act.data_ptr(), wgt.data_ptr(), out.data_ptr(), static_cast<float const *>(ascales.data_ptr()),
    static_cast<float const *>(wscales.data_ptr()), lora_act, nullptr, lora_up_ptr, bias_ptr, M, N,
    K, rank, epi, getCurrentCUDAStream());
  checkCUDA(cudaGetLastError());
}

void gemm_w8a8_gate_up(Tensor act, Tensor wgt, Tensor out, Tensor ascales, Tensor wscales,
                       Tensor lora_act_gate, Tensor lora_up, Tensor lora_act_up, Tensor bias,
                       Tensor partial_amax, int m_in) {
  const char *tag = "gemm_w8a8_gate_up";
  auto require = [tag](bool condition, const char *message) {
    if (!condition) {
      throw std::runtime_error(spdlog::fmt_lib::format("{}: {}", tag, message));
    }
  };
  int M = 0, N = 0, K = 0, rank = 0;
  check_gemm_operands(act, wgt, out, ascales, wscales, lora_act_gate, lora_up, bias, M, N, K, rank,
                      tag);
  require(N % 128 == 0, "interleaved weight rows must be a multiple of 128");
  const int N_out = N / 2;
  require(N_out % 64 == 0, "product columns must be a multiple of 64");
  require(out.size(0) == M && out.size(1) == N_out, "out must have shape [M, N/2]");
  require(m_in >= 1 && m_in <= M, "m_in must be in [1, M]");
  check_partial(partial_amax, N_out / 64, M, tag);
  if (rank > 0) {
    require(lora_act_up.valid() && lora_act_up.ndims() == 2 &&
              lora_act_up.dtype() == Tensor::BF16 && lora_act_up.is_contiguous() &&
              lora_act_up.is_cuda() && lora_act_up.size(0) == M && lora_act_up.size(1) == rank,
            "lora_act_up must be contiguous BF16 CUDA [M, R]");
  } else {
    require(!lora_act_up.valid(), "lora_act_up must be omitted when rank is 0");
  }

  W8A8EpilogueParams epi;
  epi.mode = 5;
  epi.m_in = m_in;
  epi.partial_amax = static_cast<float *>(partial_amax.data_ptr());

  auto const *lora_act =
    rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_act_gate.data_ptr()) : nullptr;
  auto const *lora_act_up_ptr =
    rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_act_up.data_ptr()) : nullptr;
  auto const *lora_up_ptr =
    rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_up.data_ptr()) : nullptr;
  auto const *bias_ptr =
    bias.valid() ? static_cast<cutlass::bfloat16_t const *>(bias.data_ptr()) : nullptr;
  launch_gemm_w8a8_traits<W8A8CuteTraits<128, 2, 128, false, 5, 64, 1>>(
    act.data_ptr(), wgt.data_ptr(), out.data_ptr(), static_cast<float const *>(ascales.data_ptr()),
    static_cast<float const *>(wscales.data_ptr()), lora_act, lora_act_up_ptr, lora_up_ptr,
    bias_ptr, M, N, K, rank, epi, getCurrentCUDAStream());
  checkCUDA(cudaGetLastError());
}

namespace {

struct W8A8QkvCacheKey {
  std::array<uint64_t, 9> data;
  bool operator==(const W8A8QkvCacheKey &) const = default;
};

struct W8A8QkvCacheHash {
  size_t operator()(const W8A8QkvCacheKey &key) const {
    uint64_t hash = 0x9e3779b97f4a7c15ULL;
    for (const uint64_t value : key.data) {
      hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    }
    return static_cast<size_t>(hash);
  }
};

}  // namespace

void gemm_w8a8_qkv(Tensor act, Tensor wgt_q, Tensor wgt_k, Tensor wgt_v, Tensor out_q, Tensor out_k,
                   Tensor out_v, Tensor ascales, Tensor wscales_q, Tensor wscales_k,
                   Tensor wscales_v, Tensor lora_act_q, Tensor lora_up_q, Tensor lora_act_k,
                   Tensor lora_up_k, Tensor lora_act_v, Tensor lora_up_v, Tensor bias_q,
                   Tensor bias_k, Tensor bias_v) {
  const char *tag = "gemm_w8a8_qkv";
  auto require = [tag](bool condition, const char *message) {
    if (!condition) {
      throw std::runtime_error(spdlog::fmt_lib::format("{}: {}", tag, message));
    }
  };
  int device = 0;
  int major = 0;
  checkCUDA(cudaGetDevice(&device));
  checkCUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  require(major >= 12, "the W8A8 GEMM requires an sm120 or newer device");
  require(act.valid() && act.ndims() == 2 && act.dtype() == Tensor::FP8_E4M3 && act.is_cuda() &&
            act.is_contiguous(),
          "act must be contiguous FP8_E4M3 CUDA [M,K]");
  const int M = act.size(0);
  const int K = act.size(1);
  const int N = wgt_q.size(0);
  require(M % 128 == 0 && N % 128 == 0 && K % 128 == 0, "M, N and K must all be multiples of 128");
  Tensor const *wgts[3] = {&wgt_q, &wgt_k, &wgt_v};
  Tensor const *outs[3] = {&out_q, &out_k, &out_v};
  Tensor const *wscales[3] = {&wscales_q, &wscales_k, &wscales_v};
  Tensor const *lora_acts[3] = {&lora_act_q, &lora_act_k, &lora_act_v};
  Tensor const *lora_ups[3] = {&lora_up_q, &lora_up_k, &lora_up_v};
  Tensor const *biases[3] = {&bias_q, &bias_k, &bias_v};
  for (int i = 0; i < 3; ++i) {
    require(wgts[i]->valid() && wgts[i]->ndims() == 2 && wgts[i]->dtype() == Tensor::FP8_E4M3 &&
              wgts[i]->is_cuda() && wgts[i]->is_contiguous() && wgts[i]->size(0) == N &&
              wgts[i]->size(1) == K,
            "wgt_q/k/v must be contiguous FP8_E4M3 CUDA [N,K]");
    require(outs[i]->valid() && outs[i]->ndims() == 2 && outs[i]->dtype() == Tensor::BF16 &&
              outs[i]->is_cuda() && outs[i]->is_contiguous() && outs[i]->size(0) == M &&
              outs[i]->size(1) == N,
            "out_q/k/v must be contiguous BF16 CUDA [M,N]");
    require(wscales[i]->valid() && wscales[i]->dtype() == Tensor::FP32 && wscales[i]->is_cuda() &&
              wscales[i]->is_contiguous() && wscales[i]->numel() == N,
            "wscales_q/k/v must be contiguous FP32 CUDA [N]");
  }
  require(ascales.valid() && ascales.dtype() == Tensor::FP32 && ascales.is_cuda() &&
            ascales.is_contiguous() && ascales.numel() == M,
          "ascales must be contiguous FP32 CUDA [M]");
  const bool any_lora = lora_ups[0]->valid() || lora_ups[1]->valid() || lora_ups[2]->valid() ||
                        lora_acts[0]->valid() || lora_acts[1]->valid() || lora_acts[2]->valid();
  const int rank = any_lora ? lora_ups[0]->size(1) : 0;
  if (any_lora) {
    require(rank == 32 || rank == 64 || rank == 128, "rank must be 32, 64 or 128");
    for (int i = 0; i < 3; ++i) {
      require(lora_acts[i]->valid() && lora_acts[i]->ndims() == 2 &&
                lora_acts[i]->dtype() == Tensor::BF16 && lora_acts[i]->is_cuda() &&
                lora_acts[i]->is_contiguous() && lora_acts[i]->size(0) == M &&
                lora_acts[i]->size(1) == rank,
              "lora_act_q/k/v must be contiguous BF16 CUDA [M,R]");
      require(lora_ups[i]->valid() && lora_ups[i]->ndims() == 2 &&
                lora_ups[i]->dtype() == Tensor::BF16 && lora_ups[i]->is_cuda() &&
                lora_ups[i]->is_contiguous() && lora_ups[i]->size(0) == N &&
                lora_ups[i]->size(1) == rank,
              "lora_up_q/k/v must be contiguous BF16 CUDA [N,R]");
    }
  }
  const bool any_bias = biases[0]->valid() || biases[1]->valid() || biases[2]->valid();
  if (any_bias) {
    for (int i = 0; i < 3; ++i) {
      require(biases[i]->valid() && biases[i]->dtype() == Tensor::BF16 && biases[i]->is_cuda() &&
                biases[i]->is_contiguous() && biases[i]->numel() == N,
              "bias_q/k/v must be contiguous BF16 CUDA [N]");
    }
  }

  using Traits = W8A8CuteTraits<128, 2, 128, false, 6, 128, 2>;
  using ElementAB = typename Traits::ElementAB;
  using ElementO = typename Traits::ElementO;
  constexpr int kBM = Traits::kBM;
  constexpr int kBN = Traits::kBN;
  constexpr int kBK = Traits::kBK;
  constexpr int kOutCols = Traits::kOutCols;

  auto mA = make_tensor(make_gmem_ptr(static_cast<ElementAB const *>(act.data_ptr())),
                        make_shape(M, K), make_stride(K, _1{}));
  auto mBq = make_tensor(make_gmem_ptr(static_cast<ElementAB const *>(wgt_q.data_ptr())),
                         make_shape(N, K), make_stride(K, _1{}));
  auto mBk = make_tensor(make_gmem_ptr(static_cast<ElementAB const *>(wgt_k.data_ptr())),
                         make_shape(N, K), make_stride(K, _1{}));
  auto mBv = make_tensor(make_gmem_ptr(static_cast<ElementAB const *>(wgt_v.data_ptr())),
                         make_shape(N, K), make_stride(K, _1{}));
  auto mCq = make_tensor(make_gmem_ptr(static_cast<ElementO *>(out_q.data_ptr())), make_shape(M, N),
                         make_stride(N, _1{}));
  auto mCk = make_tensor(make_gmem_ptr(static_cast<ElementO *>(out_k.data_ptr())), make_shape(M, N),
                         make_stride(N, _1{}));
  auto mCv = make_tensor(make_gmem_ptr(static_cast<ElementO *>(out_v.data_ptr())), make_shape(M, N),
                         make_stride(N, _1{}));
  auto build_params = [&]() {
    auto tma_a = make_tma_copy(SM90_TMA_LOAD{}, mA, typename Traits::SmemLayoutA{}(_, _, Int<0>{}),
                               Shape<Int<kBM>, Int<kBK>>{}, _1{});
    auto make_b = [&](auto const &mB) {
      return make_tma_copy(SM90_TMA_LOAD{}, mB, typename Traits::SmemLayoutB{}(_, _, Int<0>{}),
                           Shape<Int<kBN>, Int<kBK>>{}, _1{});
    };
    auto make_c = [&](auto const &mC) {
      return make_tma_copy(SM90_TMA_STORE{}, mC, typename Traits::SmemLayoutO{},
                           Shape<Int<kBM>, Int<kOutCols>>{}, _1{});
    };
    auto b0 = make_b(mBq);
    auto b1 = make_b(mBk);
    auto b2 = make_b(mBv);
    auto c0 = make_c(mCq);
    auto c1 = make_c(mCk);
    auto c2 = make_c(mCv);
    using Tma = W8A8QkvTma<decltype(tma_a), decltype(b0), decltype(c0)>;
    Tma params;
    params.a = tma_a;
    params.b[0] = b0;
    params.b[1] = b1;
    params.b[2] = b2;
    params.c[0] = c0;
    params.c[1] = c1;
    params.c[2] = c2;
    return params;
  };
  using TmaParams = decltype(build_params());
  auto address = [](const void *ptr) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  };
  W8A8QkvCacheKey key{
    {address(act.data_ptr()), address(wgt_q.data_ptr()), address(wgt_k.data_ptr()),
     address(wgt_v.data_ptr()), address(out_q.data_ptr()), address(out_k.data_ptr()),
     address(out_v.data_ptr()), static_cast<uint64_t>(M) << 32 | static_cast<uint32_t>(N),
     static_cast<uint64_t>(K)}};
  thread_local std::unordered_map<W8A8QkvCacheKey, TmaParams, W8A8QkvCacheHash> cache;
  auto it = cache.find(key);
  if (it == cache.end()) {
    if (cache.size() >= kW8A8TmaCacheLimit) cache.clear();
    it = cache.emplace(key, build_params()).first;
  }

  W8A8EpilogueParams epi;
  epi.mode = 6;
  epi.m_in = M;
  W8A8QkvParams qkv;
  qkv.seg_tiles = N / kBN;
  for (int i = 0; i < 3; ++i) {
    qkv.wscales[i] = static_cast<float const *>(wscales[i]->data_ptr());
    qkv.lora_act[i] =
      rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_acts[i]->data_ptr()) : nullptr;
    qkv.lora_up[i] =
      rank > 0 ? static_cast<cutlass::bfloat16_t const *>(lora_ups[i]->data_ptr()) : nullptr;
    qkv.bias[i] =
      any_bias ? static_cast<cutlass::bfloat16_t const *>(biases[i]->data_ptr()) : nullptr;
  }

  auto kernel = gemm_w8a8_kernel<Traits, TmaParams>;
  static thread_local std::unordered_set<int> configured_devices;
  if (configured_devices.insert(device).second) {
    checkCUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   Traits::kSmemBytes));
  }
  dim3 grid(3 * (N / kBN), M / kBM);
  kernel<<<grid, Traits::kNumThreads + 128, Traits::kSmemBytes, getCurrentCUDAStream()>>>(
    it->second, static_cast<float const *>(ascales.data_ptr()), nullptr, nullptr, nullptr, nullptr,
    nullptr, M, N, K, rank, epi, qkv);
  checkCUDA(cudaGetLastError());
}

}  // namespace svdq::cute_kernels
