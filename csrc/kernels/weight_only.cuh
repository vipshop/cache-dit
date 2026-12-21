#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <type_traits>

#include <cute/tensor.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/atom/mma_traits_sm80.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>

// Native SM120 FP8/NVFP4 weight-only GEMM.
//
// Unlike the W8A8/W4A4 collectives, these kernels keep the weight in its packed
// storage format and dequantize each weight fragment into BF16 registers inside
// the CUTLASS SM120 warp-specialized mainloop. Activations remain BF16 and are
// loaded with TMA. The epilogue applies the per-output-channel scale and bias:
//
//   FP8:  y[m,n] = bias[n] + scale[n] * sum_k A[m,k] * E4M3(B[n,k])
//   FP4:  y[m,n] = bias[n] + global[n] * sum_k A[m,k] *
//                     BF16(E2M1(B[n,k]) * UE4M3(block_scale[n,k/16]))
//
// The mainloop uses the SM120 cooperative TMA warp-specialized GemmUniversal
// kernel with the CUTLASS epilogue collective. Weight tiles are 128x128x64
// logical elements (32 raw bytes along K for FP4), so Python pads N to 128 and
// K to 64 (FP8) or 256 (FP4).

namespace cutlass::epilogue::fusion {

// EVT epilogue for weight-only GEMM: D = bias[n] + b_scale[n] * (a_scale * acc).
// The mainloop supplies no activation scale (nullptr -> 1.0f), so the leaf
// computes bias[n] + b_scale[n] * accumulator in FP32 before one BF16 store.
template <class ElementOutput_, class ElementCompute_, class ElementBias_>
struct WeightOnlyRowColScaleBias : FusionOperation {
  using ElementOutput = ElementOutput_;
  using ElementCompute = ElementCompute_;
  using ElementScalar = ElementCompute_;
  using ElementBias = ElementBias_;
  static constexpr int AlignmentScalar = 1;
  static constexpr int AlignmentBias = 128 / cute::sizeof_bits_v<ElementBias>;
  static constexpr bool IsPerRowScaleSupported = true;
  static constexpr bool IsPerColScaleSupported = true;
  static constexpr bool IsPerColBiasSupported = true;
};

template <class CtaTileShapeMNK, class ElementOutput, class ElementCompute, class ElementBias>
using Sm90WeightOnlyRowColScaleBias = Sm90EVT<
  Sm90Compute<homogeneous_multiply_add, ElementOutput, ElementCompute,
              FloatRoundStyle::round_to_nearest>,
  Sm90RowBroadcast<0, CtaTileShapeMNK, float, ElementCompute, Stride<_0, bool, int64_t>, 4>,
  Sm90EVT<
    Sm90Compute<multiplies, ElementCompute, ElementCompute, FloatRoundStyle::round_to_nearest>,
    Sm90ColBroadcast<0, CtaTileShapeMNK, float, ElementCompute, Stride<bool, _0, int64_t>, 1>,
    Sm90AccFetch>,
  Sm90RowBroadcast<0, CtaTileShapeMNK, ElementBias, ElementCompute, Stride<_0, _1, int64_t>,
                   128 / cute::sizeof_bits_v<ElementBias>>>;

template <int StagesC, int StagesD, int FragmentSize, bool ReuseSmemC, bool DelayTmaStore,
          class ElementOutput, class ElementCompute, class ElementBias, class CtaTileShapeMNK,
          class EpilogueTile>
struct FusionCallbacks<
  epilogue::Sm90TmaWarpSpecialized<StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore>,
  WeightOnlyRowColScaleBias<ElementOutput, ElementCompute, ElementBias>, CtaTileShapeMNK,
  EpilogueTile>
    : Sm90WeightOnlyRowColScaleBias<CtaTileShapeMNK, ElementOutput, ElementCompute, ElementBias> {
  using Impl =
    Sm90WeightOnlyRowColScaleBias<CtaTileShapeMNK, ElementOutput, ElementCompute, ElementBias>;
  using Operation = WeightOnlyRowColScaleBias<ElementOutput, ElementCompute, ElementBias>;

  struct Arguments {
    float const* a_scale_ptr = nullptr;
    float const* b_scale_ptr = nullptr;
    ElementBias const* bias_ptr = nullptr;
    Stride<bool, _0, int64_t> dAScale = {bool(1), _0{}, 0};
    Stride<_0, bool, int64_t> dBScale = {_0{}, bool(1), 0};
    Stride<_0, _1, int64_t> dBias = {};

    operator typename Impl::Arguments() const {
      return {
        {b_scale_ptr, 1.0f, dBScale},
        {{a_scale_ptr, 1.0f, dAScale}, {}, {}},
        {bias_ptr, ElementBias(0), dBias},
        {},
      };
    }
  };

  using Impl::Impl;
};

}  // namespace cutlass::epilogue::fusion

namespace cache_dit::weight_only {

using namespace cute;

enum class WeightKind : int { kFp8 = 0, kFp4 = 1 };

constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kTileK = 64;
constexpr int kStages = 3;
constexpr int kSchedulerStages = 2;
constexpr int kFp8BStageBytes = kTileN * 64;
constexpr int kFp4BStageBytes = kTileN * 32;

using ElementA = cutlass::bfloat16_t;
using ElementB = uint8_t;
using ElementD = cutlass::bfloat16_t;
using ElementAcc = float;
using TmaInternalElementA = uint16_t;

using TileShape = Shape<Int<kTileM>, Int<kTileN>, Int<kTileK>>;
using ClusterShape = Shape<_1, _1, _1>;
using StrideA = cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>;
using StrideB = cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>;

// SM80 BF16 MMA is available on SM120; keep the default (identity) TiledMMA
// permutation so A/B fragment K modes stay independent for the mainloop.
using TiledMma =
  decltype(make_tiled_mma(SM80_16x8x16_F32BF16BF16F32_TN{}, Layout<Shape<_4, _2, _1>>{}));

template <int Kind>
struct WeightOnlyDispatchPolicy {
  static constexpr int Stages = kStages;
  using ClusterShape = cache_dit::weight_only::ClusterShape;
  using Schedule = cutlass::gemm::KernelTmaWarpSpecializedCooperativeSm120<kSchedulerStages>;
  constexpr static int PipelineAsyncMmaStages = 0;
  using ArchTag = cutlass::arch::Sm120;
};

__device__ __forceinline__ uint32_t decode_fp4_byte_to_bf16x2(uint8_t byte, __half2 scale2) {
  uint32_t half2_bits;
  asm volatile(
    "{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %1; "
    "cvt.rn.f16x2.e2m1x2 %0, b0;}"
    : "=r"(half2_bits)
    : "r"(static_cast<uint32_t>(byte)));
  const __half2 values = *reinterpret_cast<__half2*>(&half2_bits);
  const float2 floats = __half22float2(__hmul2(values, scale2));
  const __nv_bfloat162 packed = __floats2bfloat162_rn(floats.x, floats.y);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

template <int KB, class FragU32>
__device__ __forceinline__ void decode_b_fp8_opt(uint8_t const* smem_b, int read_stage,
                                                 FragU32& tCrBu, int thread_idx) {
  constexpr int kBlock = KB;
  const int lane = thread_idx & 31;
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int wn = (thread_idx >> 5) >> 2;
  const int n_base = 8 * wn + t1;
  const uint8_t* stage_ptr = smem_b + read_stage * kFp8BStageBytes;
  const int k0 = kBlock * 16 + 2 * t0;
  for_each(make_int_sequence<8>{}, [&](auto mn_c) {
    constexpr int mn = decltype(mn_c)::value;
    const int n_local = 16 * mn + n_base;
    // SW64 K-major layout: 8 rows x 64 bytes, swizzle<2,4,3>.
    const int row_base = (n_local & 7) * 64 + (n_local >> 3) * 512;
    const int xor_bits = (((n_local & 7) >> 1) & 3) << 4;
    const uint8_t* row_ptr = stage_ptr + row_base;
    const uint16_t raw0 = *reinterpret_cast<const uint16_t*>(row_ptr + (k0 ^ xor_bits));
    const uint16_t raw1 = *reinterpret_cast<const uint16_t*>(row_ptr + ((k0 + 8) ^ xor_bits));
    uint32_t out0, out1;
    asm volatile("{cvt.rn.bf16x2.e4m3x2 %0, %1;}" : "=r"(out0) : "h"(raw0));
    asm volatile("{cvt.rn.bf16x2.e4m3x2 %0, %1;}" : "=r"(out1) : "h"(raw1));
    tCrBu(Int<0>{}, mn_c, Int<kBlock>{}) = out0;
    tCrBu(Int<1>{}, mn_c, Int<kBlock>{}) = out1;
  });
}

template <int KB, class FragU32>
__device__ __forceinline__ void decode_b_fp4_opt(uint8_t const* smem_b, int read_stage,
                                                 FragU32& tCrBu, int thread_idx, int n_coord,
                                                 int k_tile, uint8_t const* block_scales,
                                                 int nb_k) {
  constexpr int kBlock = KB;
  const int lane = thread_idx & 31;
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int wn = (thread_idx >> 5) >> 2;
  const int n_base = 8 * wn + t1;
  const uint8_t* stage_ptr = smem_b + read_stage * kFp4BStageBytes;
  const int sf_base = (n_coord * nb_k + k_tile) * 512 + kBlock;
  for_each(make_int_sequence<8>{}, [&](auto mn_c) {
    constexpr int mn = decltype(mn_c)::value;
    const int n_local = 16 * mn + n_base;
    // SW32 K-major layout: 8 rows x 32 bytes, swizzle<1,4,3>.
    const int row_base = (n_local & 7) * 32 + (n_local >> 3) * 256;
    const int xor_bits = (((n_local & 7) >> 2) & 1) << 4;
    const uint8_t* row_ptr = stage_ptr + row_base;
    const uint8_t byte0 = row_ptr[(kBlock * 8 + t0) ^ xor_bits];
    const uint8_t byte1 = row_ptr[(kBlock * 8 + t0 + 4) ^ xor_bits];
    const int sf_off = sf_base + ((n_local & 31) << 4) + (((n_local >> 5) & 3) << 2);
    const __half scale = __nv_cvt_fp8_to_halfraw(block_scales[sf_off], __NV_E4M3);
    const __half2 scale2 = __half2half2(scale);
    tCrBu(Int<0>{}, mn_c, Int<kBlock>{}) = decode_fp4_byte_to_bf16x2(byte0, scale2);
    tCrBu(Int<1>{}, mn_c, Int<kBlock>{}) = decode_fp4_byte_to_bf16x2(byte1, scale2);
  });
}

template <int Kind, class DispatchPolicy_, class TileShape_, class TiledMma_,
          class SmemLayoutAtomA_, class SmemCopyAtomA_, class SmemLayoutAtomB_>
struct WeightOnlyMainloop {
  using DispatchPolicy = DispatchPolicy_;
  using TileShape = TileShape_;
  using ElementA = cache_dit::weight_only::ElementA;
  using StrideA = cache_dit::weight_only::StrideA;
  using ElementB = cache_dit::weight_only::ElementB;
  using StrideB = cache_dit::weight_only::StrideB;
  using TiledMma = TiledMma_;
  using CtaShape_MNK = decltype(shape_div(TileShape{}, typename DispatchPolicy::ClusterShape{}));
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = SM90_TMA_LOAD;
  using GmemTiledCopyB = SM90_TMA_LOAD;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = void;
  using ArchTag = typename DispatchPolicy::ArchTag;

  static constexpr int kTileKBytes =
    Kind == int(WeightKind::kFp4) ? int(size<2>(TileShape{})) / 2 : int(size<2>(TileShape{}));
  static constexpr int ThreadCount = size(TiledMma{});
  static constexpr int NumProducerThreadEvents = 1;

  using MainloopPipeline = cutlass::PipelineTmaAsync<DispatchPolicy::Stages>;
  using PipelineState = typename cutlass::PipelineState<DispatchPolicy::Stages>;

  using SmemLayoutA = decltype(tile_to_shape(
    SmemLayoutAtomA{},
    make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{}),
    Step<_1, _2, _3>{}));
  using SmemLayoutB = decltype(tile_to_shape(
    SmemLayoutAtomB{},
    make_shape(shape<1>(TileShape{}), Int<kTileKBytes>{}, Int<DispatchPolicy::Stages>{}),
    Step<_1, _2, _3>{}));

  static constexpr uint32_t TmaTransactionBytesMK = static_cast<uint32_t>(
    cutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) * sizeof_bits<ElementA>::value));
  static constexpr uint32_t TmaTransactionBytesNK = static_cast<uint32_t>(
    cutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutB{})) * sizeof_bits<ElementB>::value));
  static constexpr uint32_t TmaTransactionBytes = TmaTransactionBytesMK + TmaTransactionBytesNK;

  struct SharedStorage {
    struct TensorStorage : cute::aligned_struct<128, _0> {
      alignas(1024) cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_A;
      alignas(1024) cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_B;
    } tensors;
    using PipelineStorage = typename MainloopPipeline::SharedStorage;
    alignas(16) PipelineStorage pipeline_storage;
  };
  using TensorStorage = typename SharedStorage::TensorStorage;
  using PipelineStorage = typename SharedStorage::PipelineStorage;

  struct Arguments {
    ElementA const* ptr_A{nullptr};
    StrideA dA{};
    ElementB const* ptr_B{nullptr};
    StrideB dB{};
    uint8_t const* ptr_SF{nullptr};
    int nb_k{0};
  };

  struct Params {
    using TMA_A = decltype(make_tma_copy(GmemTiledCopyA{},
                                         make_tensor(recast_ptr<TmaInternalElementA>(nullptr),
                                                     repeat_like(StrideA{}, int32_t(0)), StrideA{}),
                                         SmemLayoutA{}(_, _, 0),
                                         make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})),
                                         size<1>(typename DispatchPolicy::ClusterShape{})));
    using TMA_B = decltype(make_tma_copy(
      GmemTiledCopyB{},
      make_tensor(recast_ptr<ElementB>(nullptr), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
      SmemLayoutB{}(_, _, 0), make_shape(shape<1>(TileShape{}), Int<kTileKBytes>{}),
      size<0>(typename DispatchPolicy::ClusterShape{})));
    TMA_A tma_load_a;
    TMA_B tma_load_b;
    uint32_t tma_transaction_bytes = TmaTransactionBytes;
    uint8_t const* ptr_SF{nullptr};
    int nb_k{0};
  };

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const& problem_shape,
                                                  Arguments const& args, void* workspace) {
    (void)workspace;
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    auto [M, N, K, L] = problem_shape_MNKL;
    const int k_bytes = Kind == int(WeightKind::kFp4) ? K / 2 : K;
    auto ptr_a = recast_ptr<TmaInternalElementA>(args.ptr_A);
    Tensor tensor_a = make_tensor(ptr_a, make_layout(make_shape(M, K, L), args.dA));
    Tensor tensor_b = make_tensor(args.ptr_B, make_layout(make_shape(N, k_bytes, L), args.dB));
    typename Params::TMA_A tma_load_a =
      make_tma_copy(GmemTiledCopyA{}, tensor_a, SmemLayoutA{}(_, _, cute::Int<0>{}),
                    make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})),
                    size<1>(typename DispatchPolicy::ClusterShape{}));
    typename Params::TMA_B tma_load_b =
      make_tma_copy(GmemTiledCopyB{}, tensor_b, SmemLayoutB{}(_, _, cute::Int<0>{}),
                    make_shape(shape<1>(TileShape{}), Int<kTileKBytes>{}),
                    size<0>(typename DispatchPolicy::ClusterShape{}));
    return {tma_load_a, tma_load_b, TmaTransactionBytes, args.ptr_SF, args.nb_k};
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problem_shape, Arguments const& args) {
    (void)problem_shape;
    (void)args;
    return true;
  }

  CUTLASS_DEVICE
  static void prefetch_tma_descriptors(Params const& params) {
    cute::prefetch_tma_descriptor(params.tma_load_a.get_tma_descriptor());
    cute::prefetch_tma_descriptor(params.tma_load_b.get_tma_descriptor());
  }

  template <class ProblemShape_MNKL>
  CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const& problem_shape_MNKL,
                                Params const& params) const {
    using X = Underscore;
    auto [M, N, K, L] = problem_shape_MNKL;
    const int k_bytes = Kind == int(WeightKind::kFp4) ? K / 2 : K;
    Tensor mA_mkl = params.tma_load_a.get_tma_tensor(make_shape(M, K, L));
    Tensor mB_nkl = params.tma_load_b.get_tma_tensor(make_shape(N, k_bytes, L));
    Tensor gA_mkl = local_tile(mA_mkl, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});
    using TileShapeB = Shape<_1, Int<size<1>(TileShape{})>, Int<kTileKBytes>>;
    Tensor gB_nkl = local_tile(mB_nkl, TileShapeB{}, make_coord(_, _, _), Step<X, _1, _1>{});
    return cute::make_tuple(gA_mkl, gB_nkl);
  }

  template <class TensorA, class TensorB, class KTileIterator, class BlockCoord>
  CUTLASS_DEVICE void load(Params const& params, MainloopPipeline pipeline,
                           PipelineState smem_pipe_write,
                           cute::tuple<TensorA, TensorB> const& load_inputs,
                           BlockCoord const& blk_coord, KTileIterator k_tile_iter, int k_tile_count,
                           int thread_idx, uint32_t block_rank_in_cluster,
                           TensorStorage& shared_tensors) {
    (void)thread_idx;
    (void)block_rank_in_cluster;
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
      Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});
      Tensor gA_mkl = get<0>(load_inputs);
      Tensor gB_nkl = get<1>(load_inputs);
      auto block_tma_a = params.tma_load_a.get_slice(0);
      auto block_tma_b = params.tma_load_b.get_slice(0);
      auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
      Tensor gA = gA_mkl(_, _, m_coord, _, l_coord);
      Tensor gB = gB_nkl(_, _, n_coord, _, l_coord);
      Tensor tAgA = block_tma_a.partition_S(gA);
      Tensor tAsA = block_tma_a.partition_D(sA);
      Tensor tBgB = block_tma_b.partition_S(gB);
      Tensor tBsB = block_tma_b.partition_D(sB);
      CUTLASS_PRAGMA_NO_UNROLL
      for (; k_tile_count > 0; --k_tile_count) {
        pipeline.producer_acquire(smem_pipe_write);
        using BarrierType = typename MainloopPipeline::ProducerBarrierType;
        BarrierType* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
        int write_stage = smem_pipe_write.index();
        copy(params.tma_load_a.with(*tma_barrier, 0), tAgA(_, _, _, *k_tile_iter),
             tAsA(_, _, _, write_stage));
        copy(params.tma_load_b.with(*tma_barrier, 0), tBgB(_, _, _, *k_tile_iter),
             tBsB(_, _, _, write_stage));
        ++k_tile_iter;
        ++smem_pipe_write;
      }
    }
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline, PipelineState smem_pipe_write) {
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      pipeline.producer_tail(smem_pipe_write);
    }
  }

  template <class FrgTensorC, class BlockCoord>
  CUTLASS_DEVICE void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read,
                          FrgTensorC& accum, int k_tile_count, int thread_idx,
                          TensorStorage& shared_tensors, Params const& params,
                          BlockCoord& blk_coord) {
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    clear(accum);

    Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
    uint8_t const* smem_b = reinterpret_cast<uint8_t const*>(shared_tensors.smem_B.data());
    static_assert(kTileM == 128 && kTileN == 128 && kTileK == 64,
                  "Weight-only fragment decoding assumes the fixed 128x128x64 tile.");

    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thread_mma.partition_fragment_A(sA(_, _, Int<0>{}));
    Tensor dummy_b = make_tensor(
      (ElementA*)nullptr, make_layout(make_shape(shape<1>(TileShape{}), shape<2>(TileShape{})),
                                      make_stride(Int<size<2>(TileShape{})>{}, _1{})));
    Tensor tCrB = thread_mma.partition_fragment_B(dummy_b);
    auto tCrBu = recast<uint32_t>(tCrB);

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(thread_idx);
    Tensor tCsA = smem_thr_copy_A.partition_S(as_position_independent_swizzle_tensor(sA));
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);

    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(SmemLayoutB{}));
    CUTE_STATIC_ASSERT_V(Int<4>{} == size<2>(tCrA));

    int read_stage = smem_pipe_read.index();
    auto tCsA_stage = tCsA(_, _, _, read_stage);
    int const n_coord = int(get<1>(blk_coord));

    auto copy_a = [&](auto k_block) {
      copy(smem_tiled_copy_A, tCsA_stage(_, _, k_block), tCrA_copy_view(_, _, k_block));
    };
    auto copy_b = [&](auto k_block, int k_tile) {
      constexpr int kb = decltype(k_block)::value;
      if constexpr (Kind == int(WeightKind::kFp8)) {
        (void)k_tile;
        decode_b_fp8_opt<kb>(smem_b, read_stage, tCrBu, thread_idx);
      } else {
        decode_b_fp4_opt<kb>(smem_b, read_stage, tCrBu, thread_idx, n_coord, k_tile, params.ptr_SF,
                             params.nb_k);
      }
    };
    auto gemm_kblock = [&](auto k_block) {
      cute::gemm(tiled_mma, tCrA(_, _, k_block), tCrB(_, _, k_block), accum);
    };

    pipeline.consumer_wait(smem_pipe_read);
    copy_a(_0{});
    copy_b(_0{}, 0);

    int k_tile = 0;
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 1; --k_tile_count) {
      for_each(make_int_sequence<4>{}, [&](auto k_block) {
        constexpr int kb = decltype(k_block)::value;
        auto k_block_next = Int<(kb + 1) % 4>{};
        if constexpr (kb == 3) {
          cutlass::arch::NamedBarrier::sync(
            thr_size(tiled_mma), cutlass::arch::ReservedNamedBarriers::Sm120MainloopBarrier);
          pipeline.consumer_release(smem_pipe_read);
          ++smem_pipe_read;
          read_stage = smem_pipe_read.index();
          tCsA_stage = tCsA(_, _, _, read_stage);
          pipeline.consumer_wait(smem_pipe_read);
        }
        copy_a(k_block_next);
        copy_b(k_block_next, k_tile + (kb == 3 ? 1 : 0));
        gemm_kblock(k_block);
      });
      ++k_tile;
    }
    for_each(make_int_sequence<4>{}, [&](auto k_block) {
      constexpr int kb = decltype(k_block)::value;
      auto k_block_next = Int<(kb + 1) % 4>{};
      if constexpr (kb == 3) {
        cutlass::arch::NamedBarrier::sync(
          thr_size(tiled_mma), cutlass::arch::ReservedNamedBarriers::Sm120MainloopBarrier);
        pipeline.consumer_release(smem_pipe_read);
        ++smem_pipe_read;
      }
      if constexpr (kb != 3) {
        copy_a(k_block_next);
        copy_b(k_block_next, k_tile);
      }
      gemm_kblock(k_block);
    });
  }

  CUTLASS_DEVICE void mma_tail(MainloopPipeline, PipelineState, int) {}
};

template <int Kind>
struct WeightOnlyGemmConfig {
  static constexpr int kKind = Kind;
  using ElementA = cache_dit::weight_only::ElementA;
  using ElementB = cache_dit::weight_only::ElementB;
  using ElementD = cache_dit::weight_only::ElementD;
  using TileShape = cache_dit::weight_only::TileShape;
  using ClusterShape = cache_dit::weight_only::ClusterShape;
  using TiledMma = cache_dit::weight_only::TiledMma;
  using DispatchPolicy = WeightOnlyDispatchPolicy<Kind>;
  using SmemLayoutAtomA = UMMA::Layout_K_SW128_Atom<ElementA>;
  using SmemCopyAtomA = Copy_Atom<SM75_U32x4_LDSM_N, ElementA>;
  using SmemLayoutAtomB =
    std::conditional_t<Kind == int(WeightKind::kFp4), UMMA::Layout_K_SW32_Atom<ElementB>,
                       UMMA::Layout_K_SW64_Atom<ElementB>>;
  using Mainloop = WeightOnlyMainloop<Kind, DispatchPolicy, TileShape, TiledMma, SmemLayoutAtomA,
                                      SmemCopyAtomA, SmemLayoutAtomB>;
  using EpilogueFusion =
    cutlass::epilogue::fusion::WeightOnlyRowColScaleBias<ElementD, float, ElementD>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cute::Shape<cute::_64, cute::_64>, float, float, ElementD, cutlass::layout::RowMajor, 8,
    ElementD, cutlass::layout::RowMajor, 8, cutlass::epilogue::collective::EpilogueScheduleAuto,
    EpilogueFusion>::CollectiveOp;
  using GemmKernel =
    cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Mainloop, Epilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

inline cutlass::KernelHardwareInfo weight_only_hw_info() {
  const int device_id = c10::cuda::current_device();
  const int device_sms = at::cuda::getDeviceProperties(device_id)->multiProcessorCount;
  cutlass::KernelHardwareInfo hw_info{};
  hw_info.device_id = device_id;
  hw_info.sm_count = device_sms;
  return hw_info;
}

template <class GemmKernel>
inline void ensure_weight_only_smem_attr(int device_id) {
  constexpr int kSmemSize = GemmKernel::SharedStorageSize;
  if constexpr (kSmemSize >= (48 << 10)) {
    static std::atomic<uint64_t> configured_mask{0};
    const uint64_t bit = (device_id >= 0 && device_id < 64) ? (uint64_t{1} << device_id) : 0;
    if (bit != 0 && (configured_mask.load(std::memory_order_acquire) & bit) != 0) {
      return;
    }
    const cudaError_t err = cudaFuncSetAttribute(
      cutlass::device_kernel<GemmKernel>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemSize);
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed for SM120 weight-only GEMM: ",
                cudaGetErrorString(err));
    if (bit != 0) {
      configured_mask.fetch_or(bit, std::memory_order_release);
    }
  }
}

template <class Gemm>
inline void launch_weight_only_adapter(typename Gemm::Arguments const& arguments,
                                       cudaStream_t stream, const char* label) {
  const size_t workspace_size = Gemm::get_workspace_size(arguments);
  if (workspace_size == 0) {
    ensure_weight_only_smem_attr<typename Gemm::GemmKernel>(arguments.hw_info.device_id);
    auto params = Gemm::GemmKernel::to_underlying_arguments(arguments, nullptr);
    const auto status = Gemm::run(params, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess, label,
                " launch failed: ", static_cast<int>(status));
    return;
  }
  Gemm gemm;
  at::Tensor workspace = at::empty({static_cast<int64_t>(workspace_size)},
                                   at::TensorOptions().device(at::kCUDA).dtype(at::kByte));
  auto status = gemm.initialize(arguments, workspace.data_ptr(), stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess, label,
              " initialization failed: ", static_cast<int>(status));
  status = gemm.run(stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess, label,
              " launch failed: ", static_cast<int>(status));
}

template <int Kind>
inline void launch_weight_only_gemm(const void* a, const void* b, const void* b_scales,
                                    const float* b_global_scales, const void* bias, void* out,
                                    int M, int N, int K, cudaStream_t stream) {
  using Config = WeightOnlyGemmConfig<Kind>;
  using Gemm = typename Config::Gemm;
  using StrideA = cache_dit::weight_only::StrideA;
  using StrideB = cache_dit::weight_only::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  const int k_bytes = Kind == int(WeightKind::kFp4) ? K / 2 : K;
  auto stride_a = cutlass::make_internal_packed_stride(StrideA{}, {M, K, 1});
  auto stride_b = cutlass::make_internal_packed_stride(StrideB{}, {N, k_bytes, 1});
  auto stride_c = cutlass::make_internal_packed_stride(StrideC{}, {M, N, 1});
  auto stride_d = cutlass::make_internal_packed_stride(StrideD{}, {M, N, 1});
  using FusionArgs = typename Gemm::GemmKernel::CollectiveEpilogue::FusionCallbacks::Arguments;
  FusionArgs fusion_args{};
  fusion_args.a_scale_ptr = nullptr;
  fusion_args.b_scale_ptr = b_global_scales;
  fusion_args.bias_ptr = static_cast<const cutlass::bfloat16_t*>(bias);
  typename Config::Mainloop::Arguments mainloop_args{};
  mainloop_args.ptr_A = static_cast<const cutlass::bfloat16_t*>(a);
  mainloop_args.dA = stride_a;
  mainloop_args.ptr_B = static_cast<const uint8_t*>(b);
  mainloop_args.dB = stride_b;
  mainloop_args.ptr_SF = static_cast<const uint8_t*>(b_scales);
  mainloop_args.nb_k = Kind == int(WeightKind::kFp4) ? K / 64 : 0;
  typename Gemm::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {M, N, K, 1},
    mainloop_args,
    {fusion_args, static_cast<cutlass::bfloat16_t*>(out), stride_c,
     static_cast<cutlass::bfloat16_t*>(out), stride_d},
    weight_only_hw_info(),
  };
  const char* label = Kind == int(WeightKind::kFp4) ? "CUTLASS SM120 NVFP4 weight-only GEMM"
                                                    : "CUTLASS SM120 FP8 weight-only GEMM";
  launch_weight_only_adapter<Gemm>(arguments, stream, label);
}

}  // namespace cache_dit::weight_only
