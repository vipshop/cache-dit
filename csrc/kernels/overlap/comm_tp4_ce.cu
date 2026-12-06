#include "comm_common.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace cache_dit::overlap {
namespace {

// =================================================================================================
// TP4 Dual-Half Bijection Copy-Engine AllReduce Protocol
// =================================================================================================
//
// Splits every sub-chunk into two halves (H0, H1) and pipelines 4 ring slots (kTp4CeSlots = 4)
// across 3 staging channels per slot so every rank sends/receives on a contention-free bijection
// over a shared PCIe switch while preserving deterministic rank-order BF16 summation:
//   result = (((r0 + r1) + r2) + r3).
//
// Staging channels inside each ring slot (3 * channel_stride <= 2 * capacity):
//   - kPairRecv (0):      pairwise exchange 0 <-> 1 (r0/r1 partials) and 2 <-> 3 (r2/r3 partials).
//   - kCrossRecv (1):     4-cycle cross bijection 0->2, 1->3 (p01 = r0+r1), 2->1, 3->0 (final sum).
//   - kFinalPairRecv (2): pairwise broadcast 0 <-> 1 and 2 <-> 3 of the other completed half.
//
// Pipelined schedule across ticks `tick = 0 .. num_subs + 2` (2 barriers per tick):
//   - Phase 1 (pairwise bijection 0 <-> 1, 2 <-> 3):
//       CE:   push sub[tick] half into pair's kPairRecv; push sub[tick-3] completed half into
//             pair's kFinalPairRecv.
//       Comm: ranks 2 & 3 compute ((p01 + r2) + r3) for sub[tick-2] in strict rank order.
//   - Phase 2 (4-cycle cross bijection 0->2, 1->3, 2->1, 3->0):
//       CE:   ranks 0 & 1 send p01 for sub[tick-1] into cross peer's kCrossRecv;
//             ranks 2 & 3 send final sum for sub[tick-2] into cross peer's kCrossRecv.
//       Comm: ranks 0 & 1 compute p01 = (r0 + r1) for sub[tick];
//             all ranks copy completed halves for sub[tick-3] from staging channels into output.
//
// Synchronization uses a 1-CTA device-tracked sequence barrier (`tp4_barrier4_kernel`) on
// `barrier_stream`, requiring zero host state and remaining safe for CUDA Graph capture/replay.

enum Tp4Channel : int {
  kPairRecv = 0,
  kCrossRecv = 1,
  kFinalPairRecv = 2,
};

struct Tp4DualHalfHeader {
  uint32_t bar_seq;
  uint32_t bar[4];
};
static_assert(kCeHeaderOffset + sizeof(Tp4DualHalfHeader) <= kHeaderBytes);

struct Tp4HeaderTable {
  Tp4DualHalfHeader* ptr[4];
};

struct Tp4SubChunk {
  char* half0_ptr;
  char* half1_ptr;
  size_t half0_bytes;
  size_t half1_bytes;
  int slot;
  cudaEvent_t ready_event;
};

inline Tp4DualHalfHeader* tp4_header(void* slab) {
  return reinterpret_cast<Tp4DualHalfHeader*>(static_cast<char*>(slab) + kCeHeaderOffset);
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t add_bf16x2_bits(uint32_t a_bits, uint32_t b_bits) {
  __nv_bfloat162 va, vb;
  memcpy(&va, &a_bits, sizeof(va));
  memcpy(&vb, &b_bits, sizeof(vb));
  const __nv_bfloat162 sum = __hadd2(va, vb);
  uint32_t out_bits;
  memcpy(&out_bits, &sum, sizeof(out_bits));
  return out_bits;
}

__global__ void tp4_barrier4_kernel(Tp4HeaderTable headers, int rank) {
  if (threadIdx.x != 0) return;
  const uint32_t seq = headers.ptr[rank]->bar_seq + 1u;
  headers.ptr[rank]->bar_seq = seq;
#pragma unroll
  for (int step = 1; step < 4; ++step) {
    const int peer = (rank + step) & 3;
    st_release_sys_u32(&headers.ptr[peer]->bar[rank], seq);
  }
#pragma unroll
  for (int peer = 0; peer < 4; ++peer) {
    if (peer == rank) continue;
    while (ld_acquire_sys_u32(&headers.ptr[rank]->bar[peer]) < seq) {
    }
  }
}

// Deterministic rank-order 3-way BF16 sum `((p01 + r2) + r3)`:
//   Rank 2 (H1): p01 = cross_buf, r2 = dst,       r3 = pair_buf
//   Rank 3 (H0): p01 = cross_buf, r2 = pair_buf,  r3 = dst
__global__ void tp4_add3_rank_order_kernel(uint4* __restrict__ dst,
                                           const uint4* __restrict__ pair_buf,
                                           const uint4* __restrict__ cross_buf, int num_packs,
                                           bool is_rank3) {
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_packs; idx += stride) {
    const uint4 p01 = cross_buf[idx];
    const uint4 peer = pair_buf[idx];
    const uint4 local = dst[idx];
    const uint4 r2 = is_rank3 ? peer : local;
    const uint4 r3 = is_rank3 ? local : peer;
    uint4 out;
    out.x = add_bf16x2_bits(add_bf16x2_bits(p01.x, r2.x), r3.x);
    out.y = add_bf16x2_bits(add_bf16x2_bits(p01.y, r2.y), r3.y);
    out.z = add_bf16x2_bits(add_bf16x2_bits(p01.z, r2.z), r3.z);
    out.w = add_bf16x2_bits(add_bf16x2_bits(p01.w, r2.w), r3.w);
    dst[idx] = out;
  }
}

__global__ void tp4_copy_packs_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src,
                                      int num_packs) {
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_packs; idx += stride) {
    dst[idx] = src[idx];
  }
}

inline int clamped_reduce_ctas(int num_packs, int max_ctas) {
  return std::max(1, std::min(max_ctas, (num_packs + kReduceThreads - 1) / kReduceThreads));
}

}  // namespace

cudaError_t ce_tp4_reduce_spans(const Tp4SpanDesc* spans, int num_spans, const IpcGroup& group,
                                const CeCommStreams& streams, cudaStream_t compute_stream,
                                cudaEvent_t entry_event) {
  if (num_spans <= 0) return cudaSuccess;

  // Pack 3 half-buffers per 2*capacity slot (4 slots = 8*capacity total scratch).
  // Callers guarantee group.capacity >= 256 (sub_cap >= 288 >= 16).
  const int64_t channel_stride = ((int64_t(group.capacity) * 2) / 3) & ~int64_t(kPackBytes - 1);
  const int64_t sub_cap = (channel_stride - kPackBytes) * 2;

  std::vector<Tp4SubChunk> subs;
  subs.reserve(static_cast<size_t>(num_spans) * 2);
  for (int i = 0; i < num_spans; ++i) {
    int64_t remaining = spans[i].bytes;
    int64_t byte_offset = 0;
    while (remaining > 0) {
      const int64_t take = std::min(remaining, sub_cap);
      const int total_packs = static_cast<int>(take / kPackBytes);
      const int half0_packs = (total_packs + 1) / 2;
      const int half1_packs = total_packs - half0_packs;
      char* base = spans[i].data_ptr + byte_offset;
      const size_t half0_bytes = static_cast<size_t>(half0_packs) * kPackBytes;
      const size_t half1_bytes = static_cast<size_t>(half1_packs) * kPackBytes;
      subs.push_back({base, base + half0_bytes, half0_bytes, half1_bytes,
                      static_cast<int>(subs.size()) & (kTp4CeSlots - 1),
                      byte_offset == 0 ? spans[i].ready_event : nullptr});
      byte_offset += take;
      remaining -= take;
    }
  }

  const int num_subs = static_cast<int>(subs.size());
  const int rank = group.rank;
  const int pair_peer = rank ^ 1;
  static constexpr int kCrossDstPeer[4] = {2, 3, 1, 0};
  const int cross_dst_peer = kCrossDstPeer[rank];
  const bool is_low_pair = (rank == 0 || rank == 1);

  Tp4HeaderTable headers{};
  char* slab_data[4];
  for (int i = 0; i < 4; ++i) {
    headers.ptr[i] = tp4_header(group.slabs[i]);
    slab_data[i] = static_cast<char*>(group.slabs[i]) + kHeaderBytes;
  }
  const size_t slot_bytes = static_cast<size_t>(2) * group.capacity;
  auto channel_ptr = [&](int dst_rank, Tp4Channel channel, int slot) -> char* {
    return slab_data[dst_rank] + static_cast<size_t>(slot) * slot_bytes +
           static_cast<size_t>(channel) * static_cast<size_t>(channel_stride);
  };

  auto emit_barrier = [&]() -> cudaError_t {
    CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.barrier_ce_event, streams.ce_stream));
    CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.barrier_comm_event, streams.comm_stream));
    CACHE_DIT_CUDA_CHECK_RTN(
      cudaStreamWaitEvent(streams.barrier_stream, streams.barrier_ce_event, 0));
    CACHE_DIT_CUDA_CHECK_RTN(
      cudaStreamWaitEvent(streams.barrier_stream, streams.barrier_comm_event, 0));
    tp4_barrier4_kernel<<<1, 32, 0, streams.barrier_stream>>>(headers, rank);
    CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.barrier_done_event, streams.barrier_stream));
    CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(streams.ce_stream, streams.barrier_done_event, 0));
    return cudaStreamWaitEvent(streams.comm_stream, streams.barrier_done_event, 0);
  };

  cudaEvent_t fork_event = entry_event;
  if (fork_event == nullptr) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.entry_event, compute_stream));
    fork_event = streams.entry_event;
  }
  for (cudaStream_t st : {streams.ce_stream, streams.comm_stream, streams.barrier_stream}) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(st, fork_event, 0));
  }

  // Reserve 1 SM in Comm Green Context for tp4_barrier4_kernel while comm_stream runs reductions.
  const int comm_ctas_cap = std::max(1, streams.comm_reduce_ctas - 1);

  for (int tick = 0; tick < num_subs + 3; ++tick) {
    // ---------------------------------------------------------------------------------------------
    // Phase 1: Pairwise bijection 0 <-> 1, 2 <-> 3
    // ---------------------------------------------------------------------------------------------
    const bool phase1_active = (tick < num_subs) || (tick >= 2 && (tick - 2) < num_subs) ||
                               (tick >= 3 && (tick - 3) < num_subs);
    if (phase1_active) {
      if (tick < num_subs) {
        const auto& sub = subs[tick];
        if (sub.ready_event != nullptr) {
          CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(streams.ce_stream, sub.ready_event, 0));
        }
        const bool send_half0 = (rank == 0 || rank == 2);
        char* src = send_half0 ? sub.half0_ptr : sub.half1_ptr;
        const size_t bytes = send_half0 ? sub.half0_bytes : sub.half1_bytes;
        if (bytes > 0) {
          CACHE_DIT_CUDA_CHECK_RTN(cudaMemcpyAsync(channel_ptr(pair_peer, kPairRecv, sub.slot), src,
                                                   bytes, cudaMemcpyDeviceToDevice,
                                                   streams.ce_stream));
        }
      }
      if (tick >= 3 && (tick - 3) < num_subs) {
        const auto& sub = subs[tick - 3];
        char* src = nullptr;
        size_t bytes = 0;
        if (is_low_pair) {
          src = channel_ptr(rank, kCrossRecv, sub.slot);
          bytes = (rank == 0) ? sub.half0_bytes : sub.half1_bytes;
        } else {
          src = (rank == 2) ? sub.half1_ptr : sub.half0_ptr;
          bytes = (rank == 2) ? sub.half1_bytes : sub.half0_bytes;
        }
        if (bytes > 0) {
          CACHE_DIT_CUDA_CHECK_RTN(cudaMemcpyAsync(channel_ptr(pair_peer, kFinalPairRecv, sub.slot),
                                                   src, bytes, cudaMemcpyDeviceToDevice,
                                                   streams.ce_stream));
        }
      }
      if (!is_low_pair && tick >= 2 && (tick - 2) < num_subs) {
        const auto& sub = subs[tick - 2];
        char* dst = (rank == 2) ? sub.half1_ptr : sub.half0_ptr;
        const int num_packs =
          static_cast<int>(((rank == 2) ? sub.half1_bytes : sub.half0_bytes) / kPackBytes);
        if (num_packs > 0) {
          const int ctas = clamped_reduce_ctas(num_packs, comm_ctas_cap);
          tp4_add3_rank_order_kernel<<<ctas, kReduceThreads, 0, streams.comm_stream>>>(
            reinterpret_cast<uint4*>(dst),
            reinterpret_cast<const uint4*>(channel_ptr(rank, kPairRecv, sub.slot)),
            reinterpret_cast<const uint4*>(channel_ptr(rank, kCrossRecv, sub.slot)), num_packs,
            rank == 3);
        }
      }
      CACHE_DIT_CUDA_CHECK_RTN(emit_barrier());
    }

    // ---------------------------------------------------------------------------------------------
    // Phase 2: 4-cycle cross bijection 0 -> 2, 1 -> 3, 2 -> 1, 3 -> 0
    // ---------------------------------------------------------------------------------------------
    const int cross_sub_idx = is_low_pair ? (tick - 1) : (tick - 2);
    if (cross_sub_idx >= 0 && cross_sub_idx < num_subs) {
      const auto& sub = subs[cross_sub_idx];
      const bool send_half1 = (rank == 0 || rank == 2);
      char* src = send_half1 ? sub.half1_ptr : sub.half0_ptr;
      const size_t bytes = send_half1 ? sub.half1_bytes : sub.half0_bytes;
      if (bytes > 0) {
        CACHE_DIT_CUDA_CHECK_RTN(cudaMemcpyAsync(channel_ptr(cross_dst_peer, kCrossRecv, sub.slot),
                                                 src, bytes, cudaMemcpyDeviceToDevice,
                                                 streams.ce_stream));
      }
    }
    if (is_low_pair && tick < num_subs) {
      const auto& sub = subs[tick];
      char* dst = (rank == 0) ? sub.half1_ptr : sub.half0_ptr;
      const int num_packs =
        static_cast<int>(((rank == 0) ? sub.half1_bytes : sub.half0_bytes) / kPackBytes);
      CACHE_DIT_CUDA_CHECK_RTN(launch_bf16_add_inplace(dst, channel_ptr(rank, kPairRecv, sub.slot),
                                                       num_packs, comm_ctas_cap,
                                                       streams.comm_stream));
    }
    if (tick >= 3 && (tick - 3) < num_subs) {
      const auto& sub = subs[tick - 3];
      const bool is_final_tick = (tick == num_subs + 2);
      const int copy_cap = is_final_tick ? kTailReduceMaxCtas : comm_ctas_cap;
      cudaStream_t copy_stream = is_final_tick ? compute_stream : streams.comm_stream;
      if (is_final_tick) {
        CACHE_DIT_CUDA_CHECK_RTN(
          cudaStreamWaitEvent(compute_stream, streams.barrier_done_event, 0));
      }
      if (is_low_pair) {
        char* dst_ptr = (rank == 0) ? sub.half0_ptr : sub.half1_ptr;
        const int num_packs =
          static_cast<int>(((rank == 0) ? sub.half0_bytes : sub.half1_bytes) / kPackBytes);
        if (num_packs > 0) {
          const int ctas = clamped_reduce_ctas(num_packs, copy_cap);
          tp4_copy_packs_kernel<<<ctas, kReduceThreads, 0, copy_stream>>>(
            reinterpret_cast<uint4*>(dst_ptr),
            reinterpret_cast<const uint4*>(channel_ptr(rank, kCrossRecv, sub.slot)), num_packs);
        }
      }
      const bool write_half1 = (rank == 0 || rank == 3);
      char* dst_ptr = write_half1 ? sub.half1_ptr : sub.half0_ptr;
      const int num_packs =
        static_cast<int>((write_half1 ? sub.half1_bytes : sub.half0_bytes) / kPackBytes);
      if (num_packs > 0) {
        const int ctas = clamped_reduce_ctas(num_packs, copy_cap);
        tp4_copy_packs_kernel<<<ctas, kReduceThreads, 0, copy_stream>>>(
          reinterpret_cast<uint4*>(dst_ptr),
          reinterpret_cast<const uint4*>(channel_ptr(rank, kFinalPairRecv, sub.slot)), num_packs);
      }
      if (is_final_tick) {
        CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.comm_done_event, compute_stream));
        CACHE_DIT_CUDA_CHECK_RTN(
          cudaStreamWaitEvent(streams.comm_stream, streams.comm_done_event, 0));
      }
    }
    CACHE_DIT_CUDA_CHECK_RTN(emit_barrier());
  }

  CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.ce_done_event, streams.ce_stream));
  CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.comm_done_event, streams.comm_stream));
  for (cudaEvent_t ev :
       {streams.ce_done_event, streams.comm_done_event, streams.barrier_done_event}) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(compute_stream, ev, 0));
  }
  return cudaGetLastError();
}

}  // namespace cache_dit::overlap
