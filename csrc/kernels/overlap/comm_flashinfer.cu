#include "comm_common.h"

#include <cuda_fp8.h>
#include <flashinfer/comm/pcie_ipc_all_reduce.cuh>

// =================================================================================================
// FlashInfer SM-Push PCIe AllReduce Backend (E4M3 & BF16 Fallback)
// =================================================================================================
//
// Sole translation unit including <flashinfer/comm/pcie_ipc_all_reduce.cuh>.
// Used for unit-scale E4M3 (where output is E4M3), TP8, and fallback environments where hardware
// Stream-MemOp Copy Engine is unavailable.
//
// FlashInfer's volatile 128-bit polling protocol reserves bit-pattern 0 to mean "slot not yet
// arrived" because PCIe writes can become visible one 32-bit word at a time:
//   - E4M3 (E4m3x4 / E4m3RsWord): escapes all-+0 words using reserved NaN bit patterns so real
//     -0.0 and mixed-sign zero reductions survive without stalling the receiver.
//   - BF16 (Bf16Pair / Bf16RsPair): offsets each 16-bit lane by +1 via saturating __vaddus2 on
//     send and decodes via __vsub2 on receive (only negative quiet NaNs 0xfffe/0xffff alias).

namespace cache_dit::overlap {

struct E4m3x4 {
  uint32_t bits;
};

struct E4m3RsWord {
  uint32_t bits;
};

struct Bf16Pair {
  uint32_t bits;
  static constexpr uint32_t kLaneOnes = 0x00010001u;
};

struct Bf16RsPair {
  uint32_t bits;
};

namespace {

namespace fi = flashinfer::comm::pcie_ipc;

constexpr uint32_t kZeroEscape = 0x7f7f7f7fu;
// Flat RS+AG publishes the reduced value a second time. Keep an in-register invalid tag while a
// 128-bit poll has only partly arrived.
constexpr uint32_t kMissingWord = 0xffffffffu;
constexpr uint32_t kCanonicalNaNs = 0x7f7f7f7fu;

__device__ __forceinline__ uint16_t sum_e4m3x2(uint16_t a, uint16_t b) {
  const __half2 x = __nv_cvt_fp8x2_to_halfraw2(a, __NV_E4M3);
  const __half2 y = __nv_cvt_fp8x2_to_halfraw2(b, __NV_E4M3);
  return __nv_cvt_halfraw2_to_fp8x2(__hadd2_rn(x, y), __NV_SATFINITE, __NV_E4M3);
}

template <int Size>
__device__ __forceinline__ fi::PackTraits<E4m3RsWord>::Pack sum_e4m3_ranks(
  const fi::PackTraits<E4m3RsWord>::Pack (&values)[Size]) {
  fi::PackTraits<E4m3RsWord>::Pack out{};
#pragma unroll
  for (int word = 0; word < 4; ++word) {
#pragma unroll
    for (int shift = 0; shift < 32; shift += 16) {
      // Starting with rank zero preserves an all-negative-zero reduction.
      float2 sum = __half22float2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<uint16_t>(values[0].data[word].bits >> shift), __NV_E4M3));
#pragma unroll
      for (int rank = 1; rank < Size; ++rank) {
        const uint16_t bytes = static_cast<uint16_t>(values[rank].data[word].bits >> shift);
        const float2 value = __half22float2(__nv_cvt_fp8x2_to_halfraw2(bytes, __NV_E4M3));
        sum.x += value.x;
        sum.y += value.y;
      }
      out.data[word].bits |= uint32_t(__nv_cvt_float2_to_fp8x2(sum, __NV_SATFINITE, __NV_E4M3))
                             << shift;
    }
    if (out.data[word].bits == kMissingWord) out.data[word].bits = kCanonicalNaNs;
  }
  return out;
}

template <class Params, class Word>
void bind_ipc_params(Params& params, Word* partial, int bytes, const IpcGroup& group) {
  constexpr int kEpochSlots = 64;
  static_assert(kCommCtas <= kEpochSlots && (kEpochSlots + 2) * sizeof(int32_t) <= kHeaderBytes);
  for (int i = 0; i < group.size; ++i) {
    params.tmp_ptrs[i] = reinterpret_cast<uintptr_t>(group.slabs[i]) + kHeaderBytes;
  }
  params.epoch_slots = static_cast<int32_t*>(group.slabs[group.rank]);
  params.scratch_state = params.epoch_slots + kEpochSlots;
  params.input = params.output = partial;
  params.num_packs = bytes / kPackBytes;
  params.rank_stride_packs = group.capacity / kPackBytes;
  params.rank = group.rank;
}

template <class Tp2Word, class RsWord>
cudaError_t reduce_pcie_chunk(void* partial, int bytes, const IpcGroup& group,
                              cudaStream_t stream) {
  if (group.size == 2) {
    fi::IpcTp2RemotePushData<Tp2Word> params{};
    bind_ipc_params(params, static_cast<Tp2Word*>(partial), bytes, group);
    return fi::launch(fi::ipc_tp2_remote_push_kernel<Tp2Word, true, false>, kCommCtas, kCommThreads,
                      stream, false, params);
  }
  // TP4 and TP8 use flat reduce-scatter + all-gather.
  fi::PushOneshotParamData<RsWord> params{};
  bind_ipc_params(params, static_cast<RsWord*>(partial), bytes, group);
  params.epoch_stride_packs = group.size * params.rank_stride_packs;
  auto kernel = group.size == 4 ? fi::ipc_rsag_push_param_kernel<RsWord, 4, false>
                                : fi::ipc_rsag_push_param_kernel<RsWord, 8, false>;
  return fi::launch(kernel, kCommCtas, kCommThreads, stream, false, params);
}

}  // namespace

}  // namespace cache_dit::overlap

// =================================================================================================
// FlashInfer PCIe IPC Word Specializations (E4M3 & BF16)
// =================================================================================================

namespace flashinfer::comm::pcie_ipc {

using cache_dit::overlap::Bf16Pair;
using cache_dit::overlap::Bf16RsPair;
using cache_dit::overlap::E4m3RsWord;
using cache_dit::overlap::E4m3x4;

// --- E4M3 TP2 (E4m3x4) ---

template <>
struct ZeroBits<E4m3x4> {
  using Raw = uint32_t;
  static constexpr Raw kPos = 0;
};

template <>
__device__ __forceinline__ void clear_pos_zero(E4m3x4& v) {
  using cache_dit::overlap::kZeroEscape;
  v.bits = v.bits == 0 ? kZeroEscape : (v.bits == kZeroEscape ? 0xffffffffu : v.bits);
}

template <>
__device__ __forceinline__ PackTraits<E4m3x4>::Pack add_pack<E4m3x4>(PackTraits<E4m3x4>::Pack a,
                                                                     PackTraits<E4m3x4>::Pack b) {
  using cache_dit::overlap::kZeroEscape;
  using cache_dit::overlap::sum_e4m3x2;
#pragma unroll
  for (int i = 0; i < PackTraits<E4m3x4>::kPackElems; ++i) {
    const uint32_t local = a.data[i].bits;
    const uint32_t remote = b.data[i].bits == kZeroEscape ? 0u : b.data[i].bits;
    a.data[i].bits =
      uint32_t(sum_e4m3x2(local, remote)) | (uint32_t(sum_e4m3x2(local >> 16, remote >> 16)) << 16);
  }
  return a;
}

// --- E4M3 TP4/TP8 RS+AG (E4m3RsWord) ---

template <>
struct ZeroBits<E4m3RsWord> {
  using Raw = uint32_t;
  static constexpr Raw kPos = 0;
};

template <>
__device__ __forceinline__ void clear_pos_zero(E4m3RsWord& v) {
  using cache_dit::overlap::kCanonicalNaNs;
  using cache_dit::overlap::kMissingWord;
  v.bits = v.bits == 0 ? kMissingWord : (v.bits == kMissingWord ? kCanonicalNaNs : v.bits);
}

template <>
__device__ __forceinline__ bool is_pos_zero(E4m3RsWord v) {
  return v.bits == cache_dit::overlap::kMissingWord;
}

template <>
__device__ __forceinline__ PackTraits<E4m3RsWord>::Pack load_pack_volatile<E4m3RsWord>(
  const PackTraits<E4m3RsWord>::Pack* base, int idx) {
  using cache_dit::overlap::kMissingWord;
  const uint4 raw = load_u4_volatile(reinterpret_cast<const uint4*>(base), idx);
  PackTraits<E4m3RsWord>::Pack v{{{raw.x}, {raw.y}, {raw.z}, {raw.w}}};
#pragma unroll
  for (auto& word : v.data) {
    if (word.bits == kMissingWord) {
      word.bits = 0;
    } else if (word.bits == 0) {
      word.bits = kMissingWord;
    }
  }
  return v;
}

template <>
__device__ __forceinline__ PackTraits<E4m3RsWord>::Pack reduce_loaded_packs<E4m3RsWord, 4>(
  const PackTraits<E4m3RsWord>::Pack (&v)[4]) {
  return cache_dit::overlap::sum_e4m3_ranks(v);
}

template <>
__device__ __forceinline__ PackTraits<E4m3RsWord>::Pack reduce_loaded_packs<E4m3RsWord, 8>(
  const PackTraits<E4m3RsWord>::Pack (&v)[8]) {
  return cache_dit::overlap::sum_e4m3_ranks(v);
}

// --- BF16 TP2 (Bf16Pair) ---

template <>
struct ZeroBits<Bf16Pair> {
  using Raw = uint32_t;
  static constexpr Raw kPos = 0;
};

template <>
__device__ __forceinline__ void clear_pos_zero(Bf16Pair& pair) {
  pair.bits = __vaddus2(pair.bits, Bf16Pair::kLaneOnes);
}

template <>
__device__ __forceinline__ bool is_pos_zero(Bf16Pair pair) {
  return has_pos_zero_u16x2(pair.bits);
}

template <>
__device__ __forceinline__ PackTraits<Bf16Pair>::Pack add_pack<Bf16Pair>(
  PackTraits<Bf16Pair>::Pack local, PackTraits<Bf16Pair>::Pack remote) {
#pragma unroll
  for (int i = 0; i < PackTraits<Bf16Pair>::kPackElems; ++i) {
    const uint32_t decoded = __vsub2(remote.data[i].bits, Bf16Pair::kLaneOnes);
    local.data[i].bits = add_bfloat162_u32(local.data[i].bits, decoded);
  }
  return local;
}

// --- BF16 TP4/TP8 RS+AG (Bf16RsPair) ---

template <>
struct ZeroBits<Bf16RsPair> {
  using Raw = uint32_t;
  static constexpr Raw kPos = 0;
};

template <>
__device__ __forceinline__ void clear_pos_zero(Bf16RsPair& pair) {
  pair.bits = __vaddus2(pair.bits, Bf16Pair::kLaneOnes);
}

using Bf16RsPack = PackTraits<Bf16RsPair>::Pack;

template <>
__device__ __forceinline__ Bf16RsPack load_pack_volatile<Bf16RsPair>(const Bf16RsPack* base,
                                                                     int idx) {
  const uint4 raw = load_u4_volatile(reinterpret_cast<const uint4*>(base), idx);
  return {{{__vsub2(raw.x, Bf16Pair::kLaneOnes)},
           {__vsub2(raw.y, Bf16Pair::kLaneOnes)},
           {__vsub2(raw.z, Bf16Pair::kLaneOnes)},
           {__vsub2(raw.w, Bf16Pair::kLaneOnes)}}};
}

template <>
__device__ __forceinline__ bool is_pos_zero(Bf16RsPair pair) {
  return has_pos_zero_u16x2(~pair.bits);
}

template <>
__device__ __forceinline__ Bf16RsPack add_pack<Bf16RsPair>(Bf16RsPack a, Bf16RsPack b) {
#pragma unroll
  for (int i = 0; i < PackTraits<Bf16RsPair>::kPackElems; ++i) {
    a.data[i].bits = add_bfloat162_u32(a.data[i].bits, b.data[i].bits);
  }
  return a;
}

}  // namespace flashinfer::comm::pcie_ipc

namespace cache_dit::overlap {

cudaError_t reduce_e4m3_chunk(void* partial, int bytes, const IpcGroup& group,
                              cudaStream_t stream) {
  return reduce_pcie_chunk<E4m3x4, E4m3RsWord>(partial, bytes, group, stream);
}

cudaError_t reduce_bf16_chunk(__nv_bfloat16* partial, int bytes, const IpcGroup& group,
                              cudaStream_t stream) {
  return reduce_pcie_chunk<Bf16Pair, Bf16RsPair>(partial, bytes, group, stream);
}

}  // namespace cache_dit::overlap
