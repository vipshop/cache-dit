#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>

#include <cute/tensor.hpp>
#include <cutlass/detail/collective/moe_stride_utils.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_types.h>

namespace cutlass::epilogue::fusion {

template <class ElementOutput_, class ElementCompute_, class ElementBias_>
struct Fp6BiasOnly : FusionOperation {
  using ElementOutput = ElementOutput_;
  using ElementCompute = ElementCompute_;
  using ElementBias = ElementBias_;
  static constexpr int AlignmentBias = 128 / cute::sizeof_bits_v<ElementBias>;
  static constexpr bool IsPerColBiasSupported = true;
};

template <class CtaTileShapeMNK, class ElementOutput, class ElementCompute, class ElementBias>
using Sm90Fp6BiasOnly = Sm90EVT<
  Sm90Compute<plus, ElementOutput, ElementCompute, FloatRoundStyle::round_to_nearest>,
  Sm90AccFetch,
  Sm90RowBroadcast<0, CtaTileShapeMNK, ElementBias, ElementCompute, Stride<_0, _1, int64_t>,
                   128 / cute::sizeof_bits_v<ElementBias>>>;

template <int StagesC, int StagesD, int FragmentSize, bool ReuseSmemC, bool DelayTmaStore,
          class ElementOutput, class ElementCompute, class ElementBias, class CtaTileShapeMNK,
          class EpilogueTile>
struct FusionCallbacks<
  epilogue::Sm90TmaWarpSpecialized<StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore>,
  Fp6BiasOnly<ElementOutput, ElementCompute, ElementBias>, CtaTileShapeMNK, EpilogueTile>
    : Sm90Fp6BiasOnly<CtaTileShapeMNK, ElementOutput, ElementCompute, ElementBias> {
  using Impl = Sm90Fp6BiasOnly<CtaTileShapeMNK, ElementOutput, ElementCompute, ElementBias>;
  using Operation = Fp6BiasOnly<ElementOutput, ElementCompute, ElementBias>;

  struct Arguments {
    ElementBias const* bias_ptr = nullptr;
    Stride<_0, _1, int64_t> dBias = {};

    operator typename Impl::Arguments() const {
      return {{}, {bias_ptr, ElementBias(0), dBias}, {}};
    }
  };

  using Impl::Impl;
};

}  // namespace cutlass::epilogue::fusion

namespace cache_dit::fp6 {

using Fp6CutlassElementPair = cutlass::mx_float6_t<cutlass::float_e2m3_t>;
using Fp6CutlassElementD = cutlass::bfloat16_t;
using Fp6CutlassFusion =
  cutlass::epilogue::fusion::Fp6BiasOnly<Fp6CutlassElementD, float, Fp6CutlassElementD>;
using Fp6CutlassThreadBlockShape = cute::Shape<cute::_128, cute::_128, cute::_128>;
using Fp6CutlassClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;

using Fp6CutlassEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
  cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Fp6CutlassThreadBlockShape,
  Fp6CutlassClusterShape, cute::Shape<cute::_64, cute::_64>, float, float, Fp6CutlassElementD,
  cutlass::layout::RowMajor, 8, Fp6CutlassElementD, cutlass::layout::RowMajor, 8,
  cutlass::epilogue::collective::EpilogueScheduleAuto, Fp6CutlassFusion>::CollectiveOp;

using Fp6CutlassMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
  cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Fp6CutlassElementPair,
  cutlass::layout::RowMajor, 128, Fp6CutlassElementPair, cutlass::layout::ColumnMajor, 128, float,
  Fp6CutlassThreadBlockShape, Fp6CutlassClusterShape,
  cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
    sizeof(typename Fp6CutlassEpilogue::SharedStorage))>,
  cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;

using Fp6CutlassGemmKernel =
  cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Fp6CutlassMainloop,
                                       Fp6CutlassEpilogue, void>;
using Fp6CutlassGemm = cutlass::gemm::device::GemmUniversalAdapter<Fp6CutlassGemmKernel>;

// Launch the CUTLASS SM120 block-scaled MXFP6xMXFP6 collective.
inline void fp6_gemm_cutlass(const at::Tensor& a, const at::Tensor& b,
                             const at::Tensor& a_scales, const at::Tensor& b_scales,
                             const std::optional<at::Tensor>& bias, at::Tensor& out,
                             cudaStream_t stream) {
  using StrideA = typename Fp6CutlassGemm::GemmKernel::StrideA;
  using StrideB = typename Fp6CutlassGemm::GemmKernel::StrideB;
  using StrideC = typename Fp6CutlassGemm::GemmKernel::StrideC;
  using StrideD = typename Fp6CutlassGemm::GemmKernel::StrideD;
  using ScaleConfig = typename Fp6CutlassGemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using FusionArguments =
    typename Fp6CutlassGemm::GemmKernel::CollectiveEpilogue::FusionCallbacks::Arguments;

  const int M = static_cast<int>(a.size(0));
  const int N = static_cast<int>(b.size(0));
  const int K = static_cast<int>(a.size(1) / 3 * 4);
  auto stride_a = cutlass::make_internal_packed_stride(StrideA{}, {M, K, 1});
  auto stride_b = cutlass::make_internal_packed_stride(StrideB{}, {N, K, 1});
  auto stride_c = cutlass::make_internal_packed_stride(StrideC{}, {M, N, 1});
  auto stride_d = cutlass::make_internal_packed_stride(StrideD{}, {M, N, 1});
  auto layout_sfa = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1));
  auto layout_sfb = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(M, N, K, 1));

  FusionArguments fusion_args{};
  fusion_args.bias_ptr =
    bias.has_value() ? reinterpret_cast<const Fp6CutlassElementD*>(bias->data_ptr()) : nullptr;
  auto* out_ptr = reinterpret_cast<Fp6CutlassElementD*>(out.data_ptr());
  typename Fp6CutlassGemm::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {M, N, K, 1},
    {
      reinterpret_cast<const cutlass::float_e2m3_t*>(a.data_ptr()),
      stride_a,
      reinterpret_cast<const cutlass::float_e2m3_t*>(b.data_ptr()),
      stride_b,
      reinterpret_cast<const cutlass::float_ue8m0_t*>(a_scales.data_ptr()),
      layout_sfa,
      reinterpret_cast<const cutlass::float_ue8m0_t*>(b_scales.data_ptr()),
      layout_sfb,
    },
    {fusion_args, out_ptr, stride_c, out_ptr, stride_d},
  };

  Fp6CutlassGemm gemm;
  cutlass::Status status = cutlass::Status::kSuccess;
  const size_t workspace_size = Fp6CutlassGemm::get_workspace_size(arguments);
  at::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_size != 0) {
    workspace = at::empty({static_cast<int64_t>(workspace_size)}, a.options().dtype(at::kByte));
    workspace_ptr = workspace.data_ptr();
  }
  status = gemm.initialize(arguments, workspace_ptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM120 FP6 GEMM initialization failed: ", static_cast<int>(status));
  status = gemm.run(stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM120 FP6 GEMM launch failed: ", static_cast<int>(status));
}

}  // namespace cache_dit::fp6
