#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

#include <cuda_bf16.h>

#include <cute/tensor.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/copy_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/mma_sm120.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cute/atom/mma_traits_sm120.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/device_kernel.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include "common.h"
#include "runtime.h"

namespace svdq::cute_kernels {

using namespace cute;

// Reinterpret the per-thread accumulator fragment as (row, column) coordinates. The atom's C layout
// interleaves two rows per register pair; this regrouping exposes row and column as separate modes
// so the epilogue can load one activation scale per row and one weight scale per column.
template <typename Layout>
CUTE_DEVICE auto w8a8_acc_rowcol(Layout acc_layout) {
  auto divided = logical_divide(acc_layout, Shape<_2>{});
  return make_layout(make_layout(get<0, 1>(divided), get<1>(divided)),
                     make_layout(get<0, 0>(divided), get<2>(divided)));
}

// SVDQ W8A8 GEMM with a fused BF16 LoRA-up epilogue.
//
// Mathematical contract:
//   P   = qA[M,K] @ qB[N,K]^T                      (E4M3 codes, FP32 accumulation)
//   out = BF16(P * (ascale[m] * wscale[n]) + bias[n] + D[M,R] @ L1[N,R]^T)
// ascale is the per-token activation scale and wscale the per-output-channel residual scale.
// Both are constant along K, so they factor out of the reduction and no block-scaled mainloop is
// needed. The output scales are applied to the E4M3 product before the LoRA-up MMA accumulates
// into the same FP32 fragment, so neither scale can leak into D @ L1^T. The FP32 -> BF16
// conversion happens exactly once, after both products.
//
// Physical tensors (all contiguous CUDA):
//   act      [M, K] E4M3 activation codes, row-major (uint8 storage)
//   wgt      [N, K] E4M3 residual codes, row-major
//   ascales  [M] FP32, wscales [N] FP32
//   out      [M, N] BF16 row-major
//   lora_act [M, R] BF16 LoRA-down output D, row-major
//   lora_up  [N, R] BF16 L1, row-major
//   bias     [N] BF16, optional
// R is 0, 32, 64 or 128. M/N/K must be multiples of the tile extents enforced by the host wrapper.
// With Traits::kW4A8, wgt is instead packed E2M1 uint8 [N,K/2] in gmem; its TMA/SU4 path expands
// codes into the same smem/container fragment geometry while retaining the logical [N,K] contract.

template <int kBN_ = 128, int kStages_ = 3, int kBK_ = 128, bool kW4A8_ = false, int kEpilogue_ = 0,
          int kOutCols_ = kBN_, int kLoraStages_ = 2>
struct W8A8CuteTraits {
  static constexpr int kBM = 128;
  static constexpr int kBN = kBN_;
  static constexpr int kBK = kBK_;
  static constexpr int kStages = kStages_;
  static constexpr bool kW4A8 = kW4A8_;
  // 0 = plain BF16 epilogue, 1 = GELU(tanh), 2 = SiLU, 3 = BF16 acc * side, 4 = residual gate,
  // 5 = merged gate+up SwiGLU product. The non-zero epilogues write deterministic partial row
  // maxima into a separate FP32 tensor so the next producer can skip its amax kernel.
  static constexpr int kEpilogue = kEpilogue_;
  static constexpr int kOutCols = kOutCols_;
  static constexpr bool kMerged = kEpilogue_ == 5;
  // LoRA rank is streamed in 32-wide slices, the same granularity as the FP4 kernel: one D/L1 slice
  // is 8 KiB and therefore always fits inside one A/B stage even though FP8 stages are twice as
  // large as the packed E2M1 ones.
  static constexpr int kRankTile = 32;
  static constexpr int kNumThreads = kBM / 16 * 32;

  static_assert(kBK % 32 == 0, "BK must contain whole 32-element FP8 MMA atoms");
  static_assert(kStages >= 2, "kStages >= 2");

  using Element = cutlass::float_e4m3_t;
  using ElementB = conditional_t<kW4A8, cutlass::float_e2m1_t, Element>;
  using ElementAB = uint8_t;
  using ElementLora = cutlass::bfloat16_t;
  using ElementO = cutlass::bfloat16_t;
  using ElementAcc = float;

  // Dense SM120 F8F6F4 MMA. W4A8 selects E4M3 x E2M1; W8A8 keeps E4M3 x E4M3. The permutation
  // matches the dense SM120 builder and is unchanged by the operand formats.
  using MmaAtom = MMA_Atom<SM120_16x8x32_TN<Element, ElementB, ElementAcc>>;
  using AtomLayoutMNK = Layout<Shape<_4, _2, _1>>;
  using PermutationMNK = Tile<Int<kBM>, _32, _32>;
  using TiledMma = decltype(make_tiled_mma(MmaAtom{}, AtomLayoutMNK{}, PermutationMNK{}));

  // The LoRA-up MMA differs only in K; keeping M/N identical is what lets both products share one
  // accumulator without a retile or a cross-warpgroup reduction.
  using LoraAtom = MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>;
  using LoraPermutationMNK = Tile<Int<kBM>, _32, Int<kRankTile>>;
  using LoraMma = decltype(make_tiled_mma(LoraAtom{}, AtomLayoutMNK{}, LoraPermutationMNK{}));

  static_assert(size(LoraMma{}) == size(TiledMma{}),
                "the LoRA MMA must use the same thread count as the FP8 MMA");
  static_assert(
    is_same_v<decltype(partition_shape_C(TiledMma{}, make_shape(Int<kBM>{}, Int<kBN>{}))),
              decltype(partition_shape_C(LoraMma{}, make_shape(Int<kBM>{}, Int<kBN>{})))>,
    "the LoRA MMA accumulator partition must match the FP8 MMA one");

  using SmemLayoutAtomA = UMMA::Layout_K_SW128_Atom<ElementAB>;
  using SmemLayoutAtomB = UMMA::Layout_K_SW128_Atom<ElementAB>;
  using SmemLayoutA =
    decltype(tile_to_shape(SmemLayoutAtomA{}, Shape<Int<kBM>, Int<kBK>, Int<kStages>>{}));
  using SmemLayoutB =
    decltype(tile_to_shape(SmemLayoutAtomB{}, Shape<Int<kBN>, Int<kBK>, Int<kStages>>{}));

  // D/L1 live in their own two-stage smem ring, filled by the producer warp while the consumer
  // warps are still running the E4M3 mainloop, so the low-rank term adds no exposed tail. A 32-wide
  // BF16 rank slice is 64 B per row, exactly one SW64 atom, so LDSM reads it conflict-free.
  static constexpr int kLoraStages = kLoraStages_;
  using LoraSmemAtom = UMMA::Layout_K_SW64_Atom<ElementLora>;
  using SmemLayoutD = decltype(tile_to_shape(
    LoraSmemAtom{}, make_shape(Int<kBM>{}, Int<kRankTile>{}, Int<kLoraStages>{})));
  using SmemLayoutL1 = decltype(tile_to_shape(
    LoraSmemAtom{}, make_shape(Int<kBN>{}, Int<kRankTile>{}, Int<kLoraStages>{})));

  using SmemCopyAtomA = Copy_Atom<SM75_U32x4_LDSM_N, ElementAB>;
  // 16U4 TMA leaves one FP4 code in each 8-bit smem container; the SU4 LDSM variant expands the
  // packed source into the same B fragment layout used by the mixed-precision atom.
  using SmemCopyAtomB =
    Copy_Atom<conditional_t<kW4A8, SM100_SU4_DU8x16_x4_LDSM_N, SM75_U32x4_LDSM_N>, ElementAB>;
  using SmemCopyAtomLora = Copy_Atom<SM75_U32x4_LDSM_N, ElementLora>;

  using SmemAtomO = GMMA::Layout_K_SW128_Atom<ElementO>;
  using SmemLayoutO = decltype(tile_to_shape(SmemAtomO{}, Shape<Int<kBM>, Int<kOutCols>>{}));

  static constexpr int kAStageBytes = kBM * kBK;
  static constexpr int kBStageBytes = kBN * kBK;
  static constexpr int kDStageBytes = kBM * kRankTile * static_cast<int>(sizeof(ElementLora));
  static constexpr int kL1StageBytes = kBN * kRankTile * static_cast<int>(sizeof(ElementLora));
  static constexpr int kStageBytes = kAStageBytes + kBStageBytes;
  static constexpr int kMainSmemBytes = kStages * kStageBytes;
  // The merged gate+up variant streams both D_gate and D_up through the LoRA ring; every other
  // variant keeps the original single D ring.
  static constexpr int kLoraSmemBytes =
    kLoraStages * ((kMerged ? 2 : 1) * kDStageBytes + kL1StageBytes);
  static constexpr int kSmemBytes = kMainSmemBytes + kLoraSmemBytes;
  static constexpr int kOStageBytes = cosize_v<SmemLayoutO> * static_cast<int>(sizeof(ElementO));

  static_assert(kAStageBytes % 1024 == 0 && kBStageBytes % 1024 == 0,
                "the stage stride must preserve the 1024 B smem base alignment");
  static_assert(kOStageBytes <= kMainSmemBytes,
                "the BF16 output staging tile must fit into the pipeline storage");
  static_assert((kEpilogue != 3 && kEpilogue != 4) || 2 * kOStageBytes <= kMainSmemBytes,
                "side/residual epilogues stage both the output and the side tile in main smem");
  static_assert(!kMerged || (kBN == 128 && kOutCols == 64 && kLoraStages == 1 &&
                             2 * kOStageBytes <= kMainSmemBytes),
                "merged gate+up requires a 128-wide tile with 64 product columns and a one-stage "
                "LoRA ring");
  // The kernel runs one CTA per SM because of its register budget, so borrowing smem for the LoRA
  // ring costs no occupancy as long as it stays under the SM120 opt-in limit.
  static_assert(kSmemBytes <= 99 * 1024, "pipeline plus LoRA storage exceeds the SM120 budget");

  // TMA counts packed source bytes, while the 16U4 smem layout reserves expanded containers.
  static constexpr uint32_t kTxBytesMain = kAStageBytes + (kW4A8 ? kBStageBytes / 2 : kBStageBytes);
};

template <class TmaA_, class TmaB_, class TmaC_>
struct W8A8CuteTma {
  TmaA_ a;
  TmaB_ b;
  TmaC_ c;
};

// Split-output TMA bundle for the fused QKV projection: one activation descriptor, and three
// independent weight/output descriptors selected per CTA segment.
template <class TmaA_, class TmaB_, class TmaC_>
struct W8A8QkvTma {
  TmaA_ a;
  TmaB_ b[3];
  TmaC_ c[3];
};

// Per-segment operands for the fused QKV projection (all pointers selected by the CTA segment).
struct W8A8QkvParams {
  float const *wscales[3] = {nullptr, nullptr, nullptr};
  cutlass::bfloat16_t const *lora_act[3] = {nullptr, nullptr, nullptr};
  cutlass::bfloat16_t const *lora_up[3] = {nullptr, nullptr, nullptr};
  cutlass::bfloat16_t const *bias[3] = {nullptr, nullptr, nullptr};
  int seg_tiles = 0;
};

// Epilogue arguments for the fused variants. The plain W8A8/W4A8 instantiation passes a
// zero-initialized struct and never dereferences any of these pointers.
struct W8A8EpilogueParams {
  int mode = 0;
  int m_in = 0;
  int gate_seq_len = 0;
  int batch = 1;
  float *partial_amax = nullptr;
  cutlass::bfloat16_t const *side = nullptr;
  cutlass::bfloat16_t const *residual = nullptr;
  cutlass::bfloat16_t const *gate_rows = nullptr;
  uint8_t const *gate_mask = nullptr;
};

// Explicit fast-math-safe activation helpers. tanhf's fast approximation is off by ~1e-3 under
// --use_fast_math, while __expf with the fast division used by the rest of the kernel matches
// torch eager to 0.992 (GELU) / 0.992 (SiLU) bit-exact over all finite BF16 values and >0.9999
// on realistic distributions with rel-L2 < 2e-8.
__device__ __forceinline__ float w8a8_gelu_tanh(float x) {
  constexpr float kBeta = 0.7978845608028654f;
  constexpr float kKappa = 0.044715f;
  const float z = kBeta * (x + kKappa * x * x * x);
  const float e = __expf(-2.0f * fabsf(z));
  const float t = copysignf((1.0f - e) / (1.0f + e), z);
  return 0.5f * x * (1.0f + t);
}

__device__ __forceinline__ float w8a8_silu(float x) { return x / (1.0f + __expf(-x)); }

// Holds multi-layer/multi-segment descriptors (e.g. >1k per step in TP overlap) without thrashing.
inline constexpr size_t kW8A8TmaCacheLimit = 4096;

struct W8A8CuteCacheKey {
  std::array<uint64_t, 5> data;
  bool operator==(const W8A8CuteCacheKey &) const = default;
};

struct W8A8CuteCacheHash {
  size_t operator()(const W8A8CuteCacheKey &key) const {
    uint64_t hash = 0x9e3779b97f4a7c15ULL;
    for (const uint64_t value : key.data) {
      hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    }
    return static_cast<size_t>(hash);
  }
};

template <class Traits, class TmaParams>
class W8A8GemmKernel {
  using TmaBarrier = cutlass::arch::ClusterTransactionBarrier;
  using CtaBarrier = cutlass::arch::ClusterBarrier;
  static constexpr int kBM = Traits::kBM;
  static constexpr int kBN = Traits::kBN;
  static constexpr int kBK = Traits::kBK;
  static constexpr int kStages = Traits::kStages;
  static constexpr int kRankTile = Traits::kRankTile;

 public:
  // Asynchronous 16 B gmem -> smem copy; the destination address comes from the swizzled smem
  // layout, so the copy preserves the LDSM fragment pattern without any register roundtrip.
  __device__ __forceinline__ static void cp_async_16(void *dst, void const *src) {
    const uint32_t smem_addr = cute::cast_smem_ptr_to_uint(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(src));
  }

  // Predicated 16 B copy: src_bytes == 0 zero-fills the destination without touching global memory.
  __device__ __forceinline__ static void cp_async_16_pred(void *dst, void const *src,
                                                          int src_bytes) {
    const uint32_t smem_addr = cute::cast_smem_ptr_to_uint(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(src),
                 "r"(src_bytes));
  }

  // The merged variant's 100 MiB interleaved weight exceeds L2, so it walks M tiles fastest:
  // every CTA sharing a weight tile runs back to back and reuses that tile from L2. The other
  // variants keep the historical N-fastest order.
  __device__ __forceinline__ static int m_tile_index() {
    return Traits::kMerged ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
  }

  __device__ __forceinline__ static int n_tile_index() {
    return Traits::kMerged ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
  }

  /**
   * Issue one main-K tile's asynchronous A and B TMA copies.
   *
   * A is E4M3 and B is E4M3 or packed E2M1 in row-major gmem. The copies share one transaction
   * barrier whose budget counts packed source bytes. The caller must already own an empty stage.
   *
   * @param tma     Descriptor bundle; only tma.a and tma.b are used.
   * @param full    Transaction-barrier ring; full[stage] is armed by this call.
   * @param kt      Logical K-tile index in units of BK elements.
   * @param stage   Physical smem ring slot.
   * @param mA/mB   CuTe coordinate tensors for the complete activation/weight tensors.
   * @param sA/sB   Multi-stage smem views; this call writes only (..., stage).
   * @param a_slice/b_slice TMA thread slices connecting global source and smem destination.
   * @return        void; completion is asynchronous and observed through full[stage].
   */
  template <class TmaA, class TmaB, class GmemA, class GmemB, class SmemA, class SmemB,
            class ASlice, class BSlice>
  __device__ __forceinline__ static void tma_load_A_B(TmaA const &tma_a, TmaB const &tma_b,
                                                      uint64_t *full, int kt, int stage,
                                                      GmemA const &mA, GmemB const &mB, SmemA &sA,
                                                      SmemB &sB, ASlice const &a_slice,
                                                      BSlice const &b_slice, int m_tile,
                                                      int n_tile) {
    auto gA = local_tile(mA, Shape<Int<kBM>, Int<kBK>>{}, make_coord(m_tile, kt));
    auto gB = local_tile(mB, Shape<Int<kBN>, Int<kBK>>{}, make_coord(n_tile, kt));
    TmaBarrier::arrive_and_expect_tx(&full[stage], Traits::kTxBytesMain);
    copy(tma_a.with(full[stage]), a_slice.partition_S(gA), a_slice.partition_D(sA(_, _, stage)));
    copy(tma_b.with(full[stage]), b_slice.partition_S(gB), b_slice.partition_D(sB(_, _, stage)));
  }

  /**
   * Execute the E4M3 x (E4M3 or E2M1) main reduction into the shared FP32 accumulator.
   *
   * Each K tile is split into BK/32 sub-blocks so only one A/B atom pair is live at a time. This
   * helper applies no scales: ascale/wscale are handled by the caller after the reduction.
   *
   * @param full/empty Shared barrier rings; warp leaders release the stage after the last MMA.
   * @param tid        Consumer thread index.
   * @param nKt        Number of main K tiles.
   * @param tiled_mma  F8F6F4 tiled MMA descriptor.
   * @return           void; tCrC holds the raw mixed-precision product on return.
   */
  template <class TiledMma, class CopyA, class CopyB, class SrcA, class SrcB, class DstA,
            class DstB, class FragA, class FragB, class Acc>
  __device__ __forceinline__ static void gemm_fp8_main(
    uint64_t *full, uint64_t *empty, int tid, int nKt, TiledMma const &tiled_mma,
    CopyA const &s2r_copy_a, CopyB const &s2r_copy_b, SrcA const &tCsA, SrcB const &tCsB,
    DstA &tCrA_view, DstB &tCrB_view, FragA &tCrA, FragB &tCrB, Acc &tCrC) {
#pragma unroll 1
    for (int kt = 0; kt < nKt; ++kt) {
      const int stage = kt % kStages;
      const int phase = (kt / kStages) & 1;
      TmaBarrier::wait(&full[stage], phase);
#pragma unroll
      for (int k_block = 0; k_block < kBK / 32; ++k_block) {
        copy(s2r_copy_a, tCsA(_, _, k_block, stage), tCrA_view(_, _, k_block));
        copy(s2r_copy_b, tCsB(_, _, k_block, stage), tCrB_view(_, _, k_block));
        if constexpr (Traits::kW4A8) {
          using MMAOp = typename TiledMma::MMA_Op;
          cute::fp4_shift_B(MMAOp{}, tCrB(_, _, k_block));
        }
        cute::gemm(tiled_mma, tCrA(_, _, k_block), tCrB(_, _, k_block), tCrC);
      }
      __syncwarp();
      if (tid % 32 == 0) CtaBarrier::arrive(&empty[stage]);
    }
  }

  /**
   * Apply the per-token and per-output-channel scales plus bias to the FP32 accumulator.
   *
   * Math per element: acc = fmaf(acc * ascale[m], wscale[n], bias[n]). This runs before the LoRA
   * MMA, so the scales apply to the E4M3 product only and never to D @ L1^T. ascale depends on the
   * row and wscale on the column, so each thread loads its own small set of both.
   *
   * @param ascales/wscales FP32 scale vectors in gmem.
   * @param bias            Optional BF16 bias [N]; nullptr means zero.
   * @param m0/n0           Global row/column offsets of this CTA tile.
   * @param tScC_rc         Row/column coordinate view of the accumulator partition.
   * @return                void; tCrC is scaled and biased in place.
   */
  template <class CoordC, class Acc>
  __device__ __forceinline__ static void apply_scales(float const *ascales, float const *wscales,
                                                      cutlass::bfloat16_t const *bias, int m0,
                                                      int n0, CoordC const &tScC_rc, Acc &tCrC) {
    constexpr int kCRows = decltype(size<0>(tScC_rc))::value;
    constexpr int kCCols = decltype(size<1>(tScC_rc))::value;
    float row_scale[kCRows];
    float col_scale[kCCols];
    float col_bias[kCCols];
#pragma unroll
    for (int r = 0; r < kCRows; ++r) {
      row_scale[r] = __ldg(ascales + m0 + get<0>(tScC_rc(r, 0)));
    }
#pragma unroll
    for (int c = 0; c < kCCols; ++c) {
      const int n = n0 + get<1>(tScC_rc(0, c));
      col_scale[c] = __ldg(wscales + n);
      col_bias[c] = bias != nullptr ? static_cast<float>(bias[n]) : 0.0f;
    }
    auto acc = make_tensor(tCrC.data(), w8a8_acc_rowcol(tCrC.layout()));
#pragma unroll
    for (int r = 0; r < kCRows; ++r)
#pragma unroll
      for (int c = 0; c < kCCols; ++c)
        acc(r, c) = fmaf(acc(r, c) * row_scale[r], col_scale[c], col_bias[c]);
  }

  /**
   * Issue the asynchronous copies for one D/L1 rank slice.
   *
   * Each participating thread moves 16 B chunks whose destination addresses come from the swizzled
   * smem layout, so gmem reads stay contiguous while the destination matches the LDSM pattern.
   * The copies are only issued here; the caller commits and waits on them before the LoRA MMA.
   *
   * @param lora_act/lora_up Global BF16 D [M,rank] and L1 [N,rank].
   * @param rank             Total rank; 0, 32, 64 or 128.
   * @param rt               Rank-slice index; covered columns are [rt*32, rt*32+32).
   * @param m0/n0            Global row/column offsets of this CTA tile.
   * @param tid              Participating thread index within the filling group.
   * @param stage            Destination slot in the dedicated LoRA ring.
   * @param num_threads      Number of threads that take part in the fill.
   * @return                 void; completion is observed through cp.async waits, not a barrier.
   */
  template <class SmemD, class SmemL1>
  __device__ __forceinline__ static void fill_lora_stage(cutlass::bfloat16_t const *lora_act,
                                                         cutlass::bfloat16_t const *lora_up,
                                                         int rank, int rt, int m0, int n0, int tid,
                                                         int stage, SmemD &sD, SmemL1 &sL1,
                                                         int num_threads) {
    constexpr int kChunksPerRow = kRankTile * 2 / 16;
    constexpr int kDChunks = kBM * kChunksPerRow;
    constexpr int kL1Chunks = kBN * kChunksPerRow;
    const int col_base = rt * kRankTile;
    auto sD_stage = sD(_, _, stage);
    auto sL1_stage = sL1(_, _, stage);
    for (int chunk = tid; chunk < kDChunks; chunk += num_threads) {
      const int row = chunk / kChunksPerRow;
      const int col = (chunk % kChunksPerRow) * 8;
      cp_async_16(&sD_stage(row, col),
                  lora_act + static_cast<int64_t>(m0 + row) * rank + col_base + col);
    }
    for (int chunk = tid; chunk < kL1Chunks; chunk += num_threads) {
      const int row = chunk / kChunksPerRow;
      const int col = (chunk % kChunksPerRow) * 8;
      cp_async_16(&sL1_stage(row, col),
                  lora_up + static_cast<int64_t>(n0 + row) * rank + col_base + col);
    }
  }

  /**
   * Issue the asynchronous copies for one merged gate/up rank slice.
   *
   * Two D operands (gate and up) are staged alongside the interleaved L1 weight tile so each
   * warpgroup can select its own A operand for the LoRA MMA.
   *
   * @param lora_act_gate/lora_act_up Global BF16 D_gate/D_up [M,rank].
   * @param lora_up                  Interleaved BF16 L1 [N,rank].
   * @param rank                     Total rank; 32, 64 or 128.
   * @param rt                       Rank-slice index; covered columns are [rt*32, rt*32+32).
   * @param m0/n0                    Global row/column offsets of this CTA tile.
   * @param tid                      Participating thread index within the filling group.
   * @param stage                    Destination slot in the LoRA ring.
   * @param num_threads              Number of threads that take part in the fill.
   * @return                         void; completion is observed through cp.async waits.
   */
  template <class SmemD, class SmemL1>
  __device__ __forceinline__ static void fill_lora_stage_merged(
    cutlass::bfloat16_t const *lora_act_gate, cutlass::bfloat16_t const *lora_act_up,
    cutlass::bfloat16_t const *lora_up, int rank, int rt, int m0, int n0, int tid, int stage,
    SmemD &sD_gate, SmemD &sD_up, SmemL1 &sL1, int num_threads) {
    constexpr int kChunksPerRow = kRankTile * 2 / 16;
    constexpr int kDChunks = kBM * kChunksPerRow;
    constexpr int kL1Chunks = kBN * kChunksPerRow;
    const int col_base = rt * kRankTile;
    auto sDg_stage = sD_gate(_, _, stage);
    auto sDu_stage = sD_up(_, _, stage);
    auto sL1_stage = sL1(_, _, stage);
    for (int chunk = tid; chunk < kDChunks; chunk += num_threads) {
      const int row = chunk / kChunksPerRow;
      const int col = (chunk % kChunksPerRow) * 8;
      const int64_t offset = static_cast<int64_t>(m0 + row) * rank + col_base + col;
      cp_async_16(&sDg_stage(row, col), lora_act_gate + offset);
      cp_async_16(&sDu_stage(row, col), lora_act_up + offset);
    }
    for (int chunk = tid; chunk < kL1Chunks; chunk += num_threads) {
      const int row = chunk / kChunksPerRow;
      const int col = (chunk % kChunksPerRow) * 8;
      cp_async_16(&sL1_stage(row, col),
                  lora_up + static_cast<int64_t>(n0 + row) * rank + col_base + col);
    }
  }

  /**
   * Accumulate the BF16 LoRA-up correction into the same FP32 accumulator.
   *
   * Math per rank slice: tCrC += D_rt @ L1_rt^T. Both operands are BF16 and accumulation is FP32.
   * D/L1 are staged in the dedicated smem ring by asynchronous copies and consumed through LDSM.
   * This schedule runs after apply_scales, so the output scales never touch the low-rank term.
   *
   * @param lora_act/lora_up Global BF16 D [M,rank] and L1 [N,rank].
   * @param rank             Total rank; 0, 32, 64 or 128.
   * @param m0/n0            Global row/column offsets of this CTA tile.
   * @param nRt              Number of 32-wide rank slices.
   * @return                 void; all rank slices have been accumulated on return.
   */
  template <class SmemD, class SmemL1, class Acc>
  __device__ __forceinline__ static void gemm_bf16_lora(cutlass::bfloat16_t const *lora_act,
                                                        cutlass::bfloat16_t const *lora_act_up,
                                                        cutlass::bfloat16_t const *lora_up,
                                                        int rank, int m0, int n0, int tid, int nRt,
                                                        SmemD &sD, SmemD &sD_up, SmemL1 &sL1,
                                                        Acc &tCrC) {
    if (nRt == 0) return;
    auto sD_active = sD;
    if constexpr (Traits::kMerged) {
      // tid < 128 owns the interleaved columns whose weights are gate rows, tid >= 128 owns the
      // up rows, so each warpgroup consumes its own D operand.
      if (tid >= 128) sD_active = sD_up;
    }
    typename Traits::LoraMma lora_mma;
    auto thr_lora = lora_mma.get_thread_slice(tid);
    auto tCrD = thr_lora.partition_fragment_A(sD_active(_, _, Int<0>{}));
    auto tCrL1 = thr_lora.partition_fragment_B(sL1(_, _, Int<0>{}));
    auto s2r_copy_d = make_tiled_copy_A(typename Traits::SmemCopyAtomLora{}, lora_mma);
    auto s2r_copy_l1 = make_tiled_copy_B(typename Traits::SmemCopyAtomLora{}, lora_mma);
    auto s2r_thr_d = s2r_copy_d.get_thread_slice(tid);
    auto s2r_thr_l1 = s2r_copy_l1.get_thread_slice(tid);
    auto tCsD = s2r_thr_d.partition_S(as_position_independent_swizzle_tensor(sD_active));
    auto tCsL1 = s2r_thr_l1.partition_S(as_position_independent_swizzle_tensor(sL1));
    auto tCrD_view = s2r_thr_d.retile_D(tCrD);
    auto tCrL1_view = s2r_thr_l1.retile_D(tCrL1);
    constexpr int kLoraStages = Traits::kLoraStages;
    if constexpr (Traits::kMerged) {
      static_assert(kLoraStages == 1, "merged LoRA pipeline assumes a single stage");
      // Stage 0 was prefetched and waited on before this call. Load a slice into registers, then
      // refill the stage for the next slice while the MMA of the current slice runs.
#pragma unroll 1
      for (int rt = 0; rt < nRt; ++rt) {
        copy(s2r_copy_d, tCsD(_, _, _, Int<0>{}), tCrD_view);
        copy(s2r_copy_l1, tCsL1(_, _, _, Int<0>{}), tCrL1_view);
        const bool has_next = rt + 1 < nRt;
        if (has_next) {
          cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
          fill_lora_stage_merged(lora_act, lora_act_up, lora_up, rank, rt + 1, m0, n0, tid, 0, sD,
                                 sD_up, sL1, Traits::kNumThreads);
          cute::cp_async_fence();
        }
        cute::gemm(lora_mma, tCrD, tCrL1, tCrC);
        if (has_next) {
          cute::cp_async_wait<0>();
          cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
        }
      }
      return;
    }
#pragma unroll 1
    for (int rt = 0; rt < nRt; ++rt) {
      const int stage = rt % kLoraStages;
      if (rt >= kLoraStages) {
        // Ranks beyond the prefetched ring refill on demand; only rank 128 reaches this path.
        cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
        fill_lora_stage(lora_act, lora_up, rank, rt, m0, n0, tid, stage, sD, sL1,
                        Traits::kNumThreads);
        cute::cp_async_fence();
        cute::cp_async_wait<0>();
        cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
      }
      copy(s2r_copy_d, tCsD(_, _, _, stage), tCrD_view);
      copy(s2r_copy_l1, tCsL1(_, _, _, stage), tCrL1_view);
      cute::gemm(lora_mma, tCrD, tCrL1, tCrC);
    }
  }

  /**
   * Prefetch the side (mode 3) or residual (mode 4) tile into the upper half of main smem.
   *
   * The caller must have proved the pipeline storage is dead and committed the cp.async group.
   * Rows at or beyond m_in zero-fill instead of reading out of bounds.
   *
   * @return void; completion is observed through cp_async_wait before the epilogue reads sSide.
   */
  template <class ElementO>
  __device__ __forceinline__ static void prefetch_side(W8A8EpilogueParams const &epi, void *shm,
                                                       int tid, int m0, int n0_out, int N_out) {
    using SmemLayoutO = typename Traits::SmemLayoutO;
    auto sSide = make_tensor(make_smem_ptr(reinterpret_cast<ElementO *>(
                               reinterpret_cast<uint8_t *>(shm) + Traits::kOStageBytes)),
                             SmemLayoutO{});
    cutlass::bfloat16_t const *src = Traits::kEpilogue == 3 ? epi.side : epi.residual;
    constexpr int kChunksPerRow = Traits::kBN * 2 / 16;
    constexpr int kChunks = Traits::kBM * kChunksPerRow;
    for (int chunk = tid; chunk < kChunks; chunk += Traits::kNumThreads) {
      const int row = chunk / kChunksPerRow;
      const int col = (chunk % kChunksPerRow) * 8;
      const int g_row = m0 + row;
      const bool valid = g_row < epi.m_in;
      const int s_row = valid ? g_row : (epi.m_in - 1);
      cp_async_16_pred(&sSide(row, col), src + static_cast<int64_t>(s_row) * N_out + n0_out + col,
                       valid ? 16 : 0);
    }
  }

  /**
   * Convert the final FP32 accumulator once, apply the fused epilogue and stage the BF16 tile.
   *
   * The first barrier proves the pipeline storage is no longer live; the second one, after the
   * async-shared fence, proves every consumer's STSM is visible before the TMA store.
   *
   * @return void; the BF16 tile is visible in smem after the trailing barrier.
   */
  template <class TiledMma, class Acc, class CoordC>
  __device__ __forceinline__ static void stage_output_tile(void *shm, int tid,
                                                           TiledMma const &tiled_mma,
                                                           Acc const &tCrC, CoordC const &tScC_rc,
                                                           W8A8EpilogueParams const &epi, int m0,
                                                           int n0_out, int N_out, int M) {
    using ElementO = typename Traits::ElementO;
    using SmemLayoutO = typename Traits::SmemLayoutO;
    constexpr int kFrag = decltype(size(tCrC))::value;
    constexpr int kCRows = decltype(size<0>(tScC_rc))::value;
    constexpr int kCCols = decltype(size<1>(tScC_rc))::value;
    cutlass::Array<ElementO, kFrag> acc_bf16;
    cutlass::NumericArrayConverter<ElementO, float, kFrag> convert;
    acc_bf16 = convert(*reinterpret_cast<cutlass::Array<float, kFrag> const *>(tCrC.data()));
    auto acc_rc = make_tensor(make_rmem_ptr(acc_bf16.data()), w8a8_acc_rowcol(tCrC.layout()));
    auto sC = make_tensor(make_smem_ptr(reinterpret_cast<ElementO *>(shm)), SmemLayoutO{});

    if constexpr (Traits::kEpilogue == 5) {
      // Merged gate+up: tid >= 128 publishes the BF16 up tile, then tid < 128 combines it with
      // its own gate tile into the 128x64 product staging layout.
      ElementO *exchange =
        reinterpret_cast<ElementO *>(reinterpret_cast<uint8_t *>(shm) + Traits::kOStageBytes);
      cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
      if (tid >= 128) {
#pragma unroll
        for (int r = 0; r < kCRows; ++r) {
#pragma unroll
          for (int j = 0; j < kCCols / 2; ++j) {
            const int c0 = 2 * j;
            const int row = static_cast<int>(get<0>(tScC_rc(r, c0)));
            const int col = static_cast<int>(get<1>(tScC_rc(r, c0)));
            const int pcol = 8 * (col / 16) + (col % 16 - 8);
            const uint32_t lo = acc_rc(r, c0).raw();
            const uint32_t hi = acc_rc(r, c0 + 1).raw();
            *reinterpret_cast<uint32_t *>(exchange + row * Traits::kOutCols + pcol) =
              lo | (hi << 16);
          }
        }
      }
      cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
      if (tid < 128) {
        float row_max[kCRows];
#pragma unroll
        for (int r = 0; r < kCRows; ++r) row_max[r] = 0.0f;
#pragma unroll
        for (int r = 0; r < kCRows; ++r) {
#pragma unroll
          for (int j = 0; j < kCCols / 2; ++j) {
            const int c0 = 2 * j;
            const int row = static_cast<int>(get<0>(tScC_rc(r, c0)));
            const int col = static_cast<int>(get<1>(tScC_rc(r, c0)));
            const int pcol = 8 * (col / 16) + (col % 16);
            const uint32_t up =
              *reinterpret_cast<uint32_t const *>(exchange + row * Traits::kOutCols + pcol);
            const ElementO u0 = ElementO::bitcast(static_cast<uint16_t>(up & 0xffffu));
            const ElementO u1 = ElementO::bitcast(static_cast<uint16_t>(up >> 16));
            const float g0 = static_cast<float>(acc_rc(r, c0));
            const float g1 = static_cast<float>(acc_rc(r, c0 + 1));
            const ElementO s0 = static_cast<ElementO>(w8a8_silu(g0));
            const ElementO s1 = static_cast<ElementO>(w8a8_silu(g1));
            const ElementO p0 =
              static_cast<ElementO>(static_cast<float>(s0) * static_cast<float>(u0));
            const ElementO p1 =
              static_cast<ElementO>(static_cast<float>(s1) * static_cast<float>(u1));
            row_max[r] = fmaxf(row_max[r],
                               fmaxf(fabsf(static_cast<float>(p0)), fabsf(static_cast<float>(p1))));
            const uint32_t packed =
              static_cast<uint32_t>(p0.raw()) | (static_cast<uint32_t>(p1.raw()) << 16);
            *reinterpret_cast<uint32_t *>(&sC(row, pcol)) = packed;
          }
        }
#pragma unroll
        for (int r = 0; r < kCRows; ++r) {
          float v = row_max[r];
          v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
          v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
          if ((tid & 3) == 0) {
            const int row = static_cast<int>(get<0>(tScC_rc(r, 0)));
            epi.partial_amax[static_cast<int64_t>(n_tile_index()) * M + m0 + row] = v;
          }
        }
      }
      cutlass::arch::fence_view_async_shared();
      cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
    } else {
      float row_max[kCRows];
#pragma unroll
      for (int r = 0; r < kCRows; ++r) row_max[r] = 0.0f;
      if constexpr (Traits::kEpilogue == 1 || Traits::kEpilogue == 2) {
#pragma unroll
        for (int r = 0; r < kCRows; ++r) {
#pragma unroll
          for (int c = 0; c < kCCols; ++c) {
            const float x = static_cast<float>(acc_rc(r, c));
            const float y = Traits::kEpilogue == 1 ? w8a8_gelu_tanh(x) : w8a8_silu(x);
            const ElementO out = static_cast<ElementO>(y);
            acc_rc(r, c) = out;
            row_max[r] = fmaxf(row_max[r], fabsf(static_cast<float>(out)));
          }
        }
      } else if constexpr (Traits::kEpilogue == 3 || Traits::kEpilogue == 4) {
        auto sSide = make_tensor(make_smem_ptr(reinterpret_cast<ElementO *>(
                                   reinterpret_cast<uint8_t *>(shm) + Traits::kOStageBytes)),
                                 SmemLayoutO{});
#pragma unroll
        for (int r = 0; r < kCRows; ++r) {
          const int row = static_cast<int>(get<0>(tScC_rc(r, 0)));
          int grow = 0;
          if constexpr (Traits::kEpilogue == 4) {
            const int g_row = m0 + row;
            if (epi.gate_mask != nullptr && g_row < epi.gate_seq_len) {
              grow = epi.gate_mask[g_row] != 0 ? 0 : 1;
            }
          }
          auto const *gate_row_ptr =
            Traits::kEpilogue == 4 ? epi.gate_rows + static_cast<int64_t>(grow) * N_out : nullptr;
#pragma unroll
          for (int c = 0; c < kCCols; ++c) {
            const int col = static_cast<int>(get<1>(tScC_rc(r, c)));
            const ElementO sv = sSide(row, col);
            if constexpr (Traits::kEpilogue == 3) {
              const ElementO out =
                static_cast<ElementO>(static_cast<float>(acc_rc(r, c)) * static_cast<float>(sv));
              acc_rc(r, c) = out;
              row_max[r] = fmaxf(row_max[r], fabsf(static_cast<float>(out)));
            } else {
              const ElementO gv = gate_row_ptr[n0_out + col];
              const ElementO prod =
                static_cast<ElementO>(static_cast<float>(gv) * static_cast<float>(acc_rc(r, c)));
              const ElementO out =
                static_cast<ElementO>(static_cast<float>(sv) + static_cast<float>(prod));
              acc_rc(r, c) = out;
            }
          }
        }
      }
      if constexpr (Traits::kEpilogue == 1 || Traits::kEpilogue == 2 || Traits::kEpilogue == 3) {
        const int partial_row = n_tile_index() * 2 + (tid >= 128 ? 1 : 0);
#pragma unroll
        for (int r = 0; r < kCRows; ++r) {
          float v = row_max[r];
          v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
          v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
          if ((tid & 3) == 0) {
            const int row = static_cast<int>(get<0>(tScC_rc(r, 0)));
            epi.partial_amax[static_cast<int64_t>(partial_row) * M + m0 + row] = v;
          }
        }
      }
      auto tCrCh = make_tensor(make_rmem_ptr(acc_bf16.data()), tCrC.layout());
      cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
      auto r2s_copy = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, ElementO>{}, tiled_mma);
      auto r2s_thr = r2s_copy.get_thread_slice(tid);
      copy(r2s_copy, r2s_thr.retile_S(tCrCh), r2s_thr.partition_D(sC));
      cutlass::arch::fence_view_async_shared();
      cutlass::arch::NamedBarrier::sync(Traits::kNumThreads, 1);
    }
  }

  /**
   * Publish the staged smem tile through the output TMA descriptor and drain the store.
   *
   * @return void; the output tile is visible in global memory after the drain.
   */
  template <class GmemC, class CSlice>
  __device__ __forceinline__ static void tma_store_O(TmaParams const &tma, GmemC const &mC,
                                                     CSlice const &c_slice, void *shm, int tid,
                                                     int M, int N, int seg, int n_tile_local,
                                                     W8A8QkvParams const &qkv) {
    using ElementO = typename Traits::ElementO;
    using SmemLayoutO = typename Traits::SmemLayoutO;
    auto sC = make_tensor(make_smem_ptr(reinterpret_cast<ElementO *>(shm)), SmemLayoutO{});
    if constexpr (Traits::kEpilogue == 6) {
      auto const &tc = tma.c[seg];
      auto c_seg_slice = tc.get_slice(_0{});
      auto mC_seg = tc.get_tma_tensor(make_shape(M, N));
      auto gC = local_tile(mC_seg, Shape<Int<Traits::kBM>, Int<Traits::kOutCols>>{},
                           make_coord(m_tile_index(), n_tile_local));
      if (tid == 0) copy(tc, c_seg_slice.partition_S(sC), c_seg_slice.partition_D(gC));
    } else {
      (void)M;
      (void)N;
      (void)seg;
      (void)n_tile_local;
      (void)qkv;
      auto gC = local_tile(mC, Shape<Int<Traits::kBM>, Int<Traits::kOutCols>>{},
                           make_coord(m_tile_index(), n_tile_index()));
      if (tid == 0) copy(tma.c, c_slice.partition_S(sC), c_slice.partition_D(gC));
    }
    cute::tma_store_arrive();
    cute::tma_store_wait<0>();
  }
};

template <class Traits, class TmaParams>
__global__ void __launch_bounds__(Traits::kNumThreads + 128, 1)
  gemm_w8a8_kernel(CUTLASS_GRID_CONSTANT TmaParams const tma, float const *__restrict__ ascales,
                   float const *__restrict__ wscales,
                   cutlass::bfloat16_t const *__restrict__ lora_act,
                   cutlass::bfloat16_t const *__restrict__ lora_act_up,
                   cutlass::bfloat16_t const *__restrict__ lora_up,
                   cutlass::bfloat16_t const *__restrict__ bias, int M, int N, int K, int rank,
                   W8A8EpilogueParams epi, W8A8QkvParams qkv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  using TmaBarrier = cutlass::arch::ClusterTransactionBarrier;
  using CtaBarrier = cutlass::arch::ClusterBarrier;
  using ElementAB = typename Traits::ElementAB;
  using ElementLora = typename Traits::ElementLora;
  using TiledMma = typename Traits::TiledMma;
  using Gemm = W8A8GemmKernel<Traits, TmaParams>;
  constexpr int kBM = Traits::kBM;
  constexpr int kBN = Traits::kBN;
  constexpr int kBK = Traits::kBK;
  constexpr int kStages = Traits::kStages;
  constexpr int kLoraStages = Traits::kLoraStages;
  constexpr int kNumThreads = Traits::kNumThreads;

  const int raw_tid = threadIdx.x;
  const bool is_producer = raw_tid < 128;
  const int tid = is_producer ? 0 : raw_tid - 128;
  int seg = 0;
  int n_tile_local = Traits::kMerged ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
  if constexpr (Traits::kEpilogue == 6) {
    const int global_n_tile = static_cast<int>(blockIdx.x);
    seg = global_n_tile / qkv.seg_tiles;
    n_tile_local = global_n_tile - seg * qkv.seg_tiles;
  }
  const int m_tile = Traits::kMerged ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
  const int m0 = m_tile * kBM;
  const int n0 = n_tile_local * kBN;
  const int n0_out = n_tile_local * Traits::kOutCols;
  const int N_out = Traits::kMerged ? N / 2 : N;
  const int nKt = K / kBK;
  const int nRt = rank / Traits::kRankTile;

  float const *wscales_sel = wscales;
  cutlass::bfloat16_t const *lora_act_sel = lora_act;
  cutlass::bfloat16_t const *lora_up_sel = lora_up;
  cutlass::bfloat16_t const *bias_sel = bias;
  if constexpr (Traits::kEpilogue == 6) {
    wscales_sel = qkv.wscales[seg];
    lora_act_sel = qkv.lora_act[seg];
    lora_up_sel = qkv.lora_up[seg];
    bias_sel = qkv.bias[seg];
  }

  auto mA = tma.a.get_tma_tensor(make_shape(M, K));
  auto mC = [&]() {
    if constexpr (Traits::kEpilogue == 6) {
      return tma.c[0].get_tma_tensor(make_shape(M, N_out));
    } else {
      return tma.c.get_tma_tensor(make_shape(M, N_out));
    }
  }();
  auto a_slice = tma.a.get_slice(_0{});
  auto c_slice = [&]() {
    if constexpr (Traits::kEpilogue == 6) {
      return tma.c[0].get_slice(_0{});
    } else {
      return tma.c.get_slice(_0{});
    }
  }();

  extern __shared__ __align__(1024) uint8_t shm[];
  uint8_t *a_bytes = shm;
  uint8_t *b_bytes = a_bytes + Traits::kAStageBytes * kStages;
  uint8_t *d_bytes = shm + Traits::kMainSmemBytes;
  uint8_t *dup_bytes = d_bytes + kLoraStages * Traits::kDStageBytes;
  uint8_t *l1_bytes = d_bytes + (Traits::kMerged ? 2 : 1) * kLoraStages * Traits::kDStageBytes;

  __shared__ uint64_t full[kStages];
  __shared__ uint64_t empty[kStages];
  if (raw_tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      TmaBarrier::init(&full[s], 1);
      CtaBarrier::init(&empty[s], kNumThreads / 32);
    }
  }
  cutlass::arch::fence_barrier_init();
  __syncthreads();

  auto sA_full = make_tensor(make_smem_ptr(reinterpret_cast<ElementAB *>(a_bytes)),
                             typename Traits::SmemLayoutA{});
  auto sB_full = make_tensor(make_smem_ptr(reinterpret_cast<ElementAB *>(b_bytes)),
                             typename Traits::SmemLayoutB{});
  auto sD_full = make_tensor(make_smem_ptr(reinterpret_cast<ElementLora *>(d_bytes)),
                             typename Traits::SmemLayoutD{});
  auto sD_up_full = make_tensor(make_smem_ptr(reinterpret_cast<ElementLora *>(dup_bytes)),
                                typename Traits::SmemLayoutD{});
  auto sL1_full = make_tensor(make_smem_ptr(reinterpret_cast<ElementLora *>(l1_bytes)),
                              typename Traits::SmemLayoutL1{});

  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tid);
  auto s2r_copy_a = make_tiled_copy_A(typename Traits::SmemCopyAtomA{}, tiled_mma);
  auto s2r_copy_b = make_tiled_copy_B(typename Traits::SmemCopyAtomB{}, tiled_mma);
  auto s2r_thr_a = s2r_copy_a.get_thread_slice(tid);
  auto s2r_thr_b = s2r_copy_b.get_thread_slice(tid);
  auto tCsA = s2r_thr_a.partition_S(as_position_independent_swizzle_tensor(sA_full));
  auto tCsB = s2r_thr_b.partition_S(as_position_independent_swizzle_tensor(sB_full));
  auto tCrA = thr_mma.partition_fragment_A(sA_full(_, _, Int<0>{}));
  auto tCrB = thr_mma.partition_fragment_B(sB_full(_, _, Int<0>{}));
  auto tCrA_view = s2r_thr_a.retile_D(tCrA);
  auto tCrB_view = s2r_thr_b.retile_D(tCrB);

  auto tCrC = partition_fragment_C(tiled_mma, Shape<Int<kBM>, Int<kBN>>{});
  clear(tCrC);
  auto cC = make_identity_tensor(Shape<Int<kBM>, Int<kBN>>{});
  auto tScC = thr_mma.partition_C(cC);
  auto tScC_rc = make_tensor(tScC.data(), w8a8_acc_rowcol(tScC.layout()));

  if (is_producer) {
    cutlass::arch::warpgroup_reg_dealloc<32>();
    if constexpr (Traits::kEpilogue == 6) {
      if (raw_tid == 0) {
        auto const &tma_b = tma.b[seg];
        auto mB = tma_b.get_tma_tensor(make_shape(N, K));
        auto b_slice = tma_b.get_slice(_0{});
        for (int g = 0; g < nKt; ++g) {
          const int stage = g % kStages;
          const int phase = (g / kStages) & 1;
          CtaBarrier::wait(&empty[stage], phase);
          Gemm::tma_load_A_B(tma.a, tma_b, full, g, stage, mA, mB, sA_full, sB_full, a_slice,
                             b_slice, m_tile, n_tile_local);
        }
      }
    } else {
      if (raw_tid == 0) {
        auto mB = tma.b.get_tma_tensor(make_shape(N, K));
        auto b_slice = tma.b.get_slice(_0{});
        for (int g = 0; g < nKt; ++g) {
          const int stage = g % kStages;
          const int phase = (g / kStages) & 1;
          CtaBarrier::wait(&empty[stage], phase);
          Gemm::tma_load_A_B(tma.a, tma.b, full, g, stage, mA, mB, sA_full, sB_full, a_slice,
                             b_slice, m_tile, n_tile_local);
        }
      }
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<224>();
  if (tid % 32 == 0) {
    for (int s = 0; s < kStages; ++s) CtaBarrier::arrive(&empty[s]);
  }

  // A single consumer warp asynchronously prefetches the first LoRA rank slices; the other warps
  // enter the mainloop immediately. The dedicated LoRA ring is disjoint from the main pipeline, so
  // the copies overlap the reduction and are waited on only before the low-rank epilogue.
  const int nPrefetch = nRt < kLoraStages ? nRt : kLoraStages;
  if (tid < 32) {
    for (int rt = 0; rt < nPrefetch; ++rt) {
      if constexpr (Traits::kMerged) {
        Gemm::fill_lora_stage_merged(lora_act, lora_act_up, lora_up, rank, rt, m0, n0, tid, rt,
                                     sD_full, sD_up_full, sL1_full, 32);
      } else {
        Gemm::fill_lora_stage(lora_act_sel, lora_up_sel, rank, rt, m0, n0, tid, rt, sD_full,
                              sL1_full, 32);
      }
    }
    if (nPrefetch > 0) cute::cp_async_fence();
  }

  Gemm::gemm_fp8_main(full, empty, tid, nKt, tiled_mma, s2r_copy_a, s2r_copy_b, tCsA, tCsB,
                      tCrA_view, tCrB_view, tCrA, tCrB, tCrC);
  Gemm::apply_scales(ascales, wscales_sel, bias_sel, m0, n0, tScC_rc, tCrC);
  if (nPrefetch > 0) {
    cute::cp_async_wait<0>();
    cutlass::arch::NamedBarrier::sync(kNumThreads, 1);
  }
  if constexpr (Traits::kEpilogue == 3 || Traits::kEpilogue == 4) {
    cutlass::arch::NamedBarrier::sync(kNumThreads, 1);
    Gemm::template prefetch_side<typename Traits::ElementO>(epi, shm, tid, m0, n0_out, N_out);
    cute::cp_async_fence();
  }
  Gemm::gemm_bf16_lora(lora_act_sel, lora_act_up, lora_up_sel, rank, m0, n0, tid, nRt, sD_full,
                       sD_up_full, sL1_full, tCrC);
  if constexpr (Traits::kEpilogue == 3 || Traits::kEpilogue == 4) {
    cute::cp_async_wait<0>();
    cutlass::arch::NamedBarrier::sync(kNumThreads, 1);
  }
  Gemm::stage_output_tile(shm, tid, tiled_mma, tCrC, tScC_rc, epi, m0, n0_out, N_out, M);
  Gemm::tma_store_O(tma, mC, c_slice, shm, tid, M, N, seg, n_tile_local, qkv);
#endif
}

/**
 * Launch one fused W8A8 + LoRA GEMM.
 *
 * Descriptors are cached per exact A/B/C pointer and M/N/K shape key because they are pure
 * copy recipes. D/L1 use direct asynchronous copies rather than TMA descriptors.
 *
 * :param act: E4M3 activation codes [M,K].
 * :param wgt: E4M3 residual codes [N,K].
 * :param out: BF16 output [M,N].
 * :param ascales: Per-token FP32 activation scales [M].
 * :param wscales: Per-output-channel FP32 residual scales [N].
 * :param lora_act: BF16 LoRA-down output [M,rank], may be null when rank is 0.
 * :param lora_up: BF16 LoRA-up weight [N,rank], may be null when rank is 0.
 * :param bias: Optional BF16 bias [N].
 * :param stream: CUDA stream for the launch.
 */
template <class Traits>
void launch_gemm_w8a8_traits(void const *act, void const *wgt, void *out, float const *ascales,
                             float const *wscales, cutlass::bfloat16_t const *lora_act,
                             cutlass::bfloat16_t const *lora_act_up,
                             cutlass::bfloat16_t const *lora_up, cutlass::bfloat16_t const *bias,
                             int M, int N, int K, int rank, W8A8EpilogueParams const &epi,
                             cudaStream_t stream) {
  using ElementAB = typename Traits::ElementAB;
  using ElementO = typename Traits::ElementO;
  constexpr int kBM = Traits::kBM;
  constexpr int kBN = Traits::kBN;
  constexpr int kBK = Traits::kBK;
  constexpr int kOutCols = Traits::kOutCols;
  const int N_out = Traits::kMerged ? N / 2 : N;

  auto mA = make_tensor(make_gmem_ptr(static_cast<ElementAB const *>(act)), make_shape(M, K),
                        make_stride(K, _1{}));
  auto mB = make_tensor(make_gmem_ptr(static_cast<ElementAB const *>(wgt)), make_shape(N, K),
                        make_stride(K, _1{}));
  auto mC = make_tensor(make_gmem_ptr(static_cast<ElementO *>(out)), make_shape(M, N_out),
                        make_stride(N_out, _1{}));
  auto build_params = [&]() {
    auto tma_a = make_tma_copy(SM90_TMA_LOAD{}, mA, typename Traits::SmemLayoutA{}(_, _, Int<0>{}),
                               Shape<Int<kBM>, Int<kBK>>{}, _1{});
    auto tma_b = make_tma_copy(SM90_TMA_LOAD{}, mB, typename Traits::SmemLayoutB{}(_, _, Int<0>{}),
                               Shape<Int<kBN>, Int<kBK>>{}, _1{});
    auto tma_c = make_tma_copy(SM90_TMA_STORE{}, mC, typename Traits::SmemLayoutO{},
                               Shape<Int<kBM>, Int<kOutCols>>{}, _1{});
    using Params = W8A8CuteTma<decltype(tma_a), decltype(tma_b), decltype(tma_c)>;
    return Params{tma_a, tma_b, tma_c};
  };
  using TmaParams = decltype(build_params());
  auto address = [](const void *ptr) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  };
  W8A8CuteCacheKey key{{address(act), address(wgt), address(out),
                        static_cast<uint64_t>(M) << 32 | static_cast<uint32_t>(N),
                        static_cast<uint64_t>(K)}};
  thread_local std::unordered_map<W8A8CuteCacheKey, TmaParams, W8A8CuteCacheHash> cache;
  auto it = cache.find(key);
  if (it == cache.end()) {
    if (cache.size() >= kW8A8TmaCacheLimit) cache.clear();
    it = cache.emplace(key, build_params()).first;
  }

  auto kernel = gemm_w8a8_kernel<Traits, TmaParams>;
  static thread_local std::unordered_set<int> configured_devices;
  int device = 0;
  checkCUDA(cudaGetDevice(&device));
  if (configured_devices.insert(device).second) {
    checkCUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   Traits::kSmemBytes));
  }
  dim3 grid = Traits::kMerged ? dim3(M / kBM, N_out / kOutCols) : dim3(N_out / kOutCols, M / kBM);
  kernel<<<grid, Traits::kNumThreads + 128, Traits::kSmemBytes, stream>>>(
    it->second, ascales, wscales, lora_act, lora_act_up, lora_up, bias, M, N, K, rank, epi,
    W8A8QkvParams{});
}

template <int kBN = 128, int kStages = 3, int kBK = 128>
void launch_gemm_w8a8(void const *act, void const *wgt, void *out, float const *ascales,
                      float const *wscales, cutlass::bfloat16_t const *lora_act,
                      cutlass::bfloat16_t const *lora_up, cutlass::bfloat16_t const *bias, int M,
                      int N, int K, int rank, cudaStream_t stream) {
  using Traits = W8A8CuteTraits<kBN, kStages, kBK>;
  W8A8EpilogueParams epi;
  launch_gemm_w8a8_traits<Traits>(act, wgt, out, ascales, wscales, lora_act, nullptr, lora_up, bias,
                                  M, N, K, rank, epi, stream);
}

}  // namespace svdq::cute_kernels
