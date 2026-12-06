#include "comm_common.h"
#include "green_ctx.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstring>

namespace cache_dit::overlap {
namespace {

// =================================================================================================
// TP2 Copy-Engine + Hardware Stream-MemOp 3-Slot Ring Protocol
// =================================================================================================
//
// Each sub-chunk maps to ring slot `slot = sub_chunk_idx % kTp2CeSlots` (3 slots = 16 MiB total
// across the 4*capacity scratch region, 5.33 MiB per slot). Every flag is a 32-bit stateless 0/1
// word stored in [kCeHeaderOffset .. kHeaderBytes) that starts at 0 and returns to 0 after each
// sub-chunk, making CUDA Graph capture and unlimited replays exact without host epoch counters:
//
//   Copy Engine stream (`ce_stream`, 0 SMs, ~53.5 GB/s PCIe Gen5 x16):
//     1. WAIT  local.slot_busy[slot] == 0   (peer finished consuming our previous push into slot)
//     2. WAIT  local.dma_done[slot]  == 0   (local add finished consuming this slot)
//     3. WRITE local.slot_busy[slot]  = 1   (claim slot)
//     4. cuMemcpyDtoDAsync_v2(peer_slot, slice_dst, slice_bytes)
//     5. WRITE peer.recv_ready[slot]  = 1   (notify peer its incoming slot is ready)
//     6. WRITE local.dma_done[slot]   = 1   (guarantee our slice_dst read finished before in-place
//     +=)
//
//   Reduce stream (`comm_stream` on Comm GC for background chunks; `exec_compute` on final chunk):
//     7. WAIT  local.dma_done[slot]  == 1   (safe to overwrite slice_dst in place)
//     8. WAIT  local.recv_ready[slot]== 1   (peer DMA into local_slot is visible)
//     9. bf16_add_inplace_kernel(slice_dst, local_slot, num_packs)
//    10. WRITE local.dma_done[slot]   = 0   (reset local flags strictly before releasing peer)
//    11. WRITE local.recv_ready[slot] = 0
//    12. WRITE peer.slot_busy[slot]   = 0   (allow peer's next push into this ring slot)

struct Tp2CeHeader {
  uint32_t slot_busy[kTp2CeSlots];
  uint32_t recv_ready[kTp2CeSlots];
  uint32_t dma_done[kTp2CeSlots];
};
static_assert(kCeHeaderOffset + sizeof(Tp2CeHeader) <= kHeaderBytes);

inline Tp2CeHeader* tp2_header(void* slab) {
  return reinterpret_cast<Tp2CeHeader*>(static_cast<char*>(slab) + kCeHeaderOffset);
}

inline CUstreamBatchMemOpParams make_wait_eq_u32(const uint32_t* addr, uint32_t value) {
  CUstreamBatchMemOpParams op{};
  op.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
  op.waitValue.address = reinterpret_cast<CUdeviceptr>(addr);
  op.waitValue.value = value;
  op.waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
  return op;
}

inline CUstreamBatchMemOpParams make_write_u32(uint32_t* addr, uint32_t value) {
  CUstreamBatchMemOpParams op{};
  op.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
  op.writeValue.address = reinterpret_cast<CUdeviceptr>(addr);
  op.writeValue.value = value;
  op.writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
  return op;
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

// Pure bandwidth-bound BF16 vector addition (8 BF16 elements per 16-byte uint4 pack).
__global__ void bf16_add_inplace_kernel(uint4* __restrict__ dst, const uint4* __restrict__ incoming,
                                        int num_packs) {
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_packs; idx += stride) {
    uint4 acc = dst[idx];
    const uint4 peer = incoming[idx];
    acc.x = add_bf16x2_bits(acc.x, peer.x);
    acc.y = add_bf16x2_bits(acc.y, peer.y);
    acc.z = add_bf16x2_bits(acc.z, peer.z);
    acc.w = add_bf16x2_bits(acc.w, peer.w);
    dst[idx] = acc;
  }
}

}  // namespace

cudaError_t launch_bf16_add_inplace(void* dst, const void* incoming, int num_packs, int max_ctas,
                                    cudaStream_t stream) {
  if (num_packs <= 0) return cudaSuccess;
  const int num_ctas =
    std::max(1, std::min(max_ctas, (num_packs + kReduceThreads - 1) / kReduceThreads));
  bf16_add_inplace_kernel<<<num_ctas, kReduceThreads, 0, stream>>>(
    reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(incoming), num_packs);
  return cudaGetLastError();
}

cudaError_t ce_tp2_begin(const CeCommStreams& streams, cudaStream_t caller_stream,
                         bool has_bg_reduce, bool use_compute_gctx, cudaStream_t& exec_compute) {
  exec_compute = (use_compute_gctx && streams.compute_stream != nullptr) ? streams.compute_stream
                                                                         : caller_stream;
  CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.entry_event, caller_stream));
  CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(streams.ce_stream, streams.entry_event, 0));
  if (exec_compute != caller_stream) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(exec_compute, streams.entry_event, 0));
  }
  if (has_bg_reduce) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(streams.comm_stream, streams.entry_event, 0));
  }
  return cudaSuccess;
}

cudaError_t ce_tp2_submit_span(char* dst, int64_t bytes, int& sub_chunk_idx, int total_sub_chunks,
                               const IpcGroup& group, const CeCommStreams& streams,
                               cudaStream_t exec_compute, bool wait_gemm) {
  const auto& api = cuda_driver_api();
  if (wait_gemm) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.gemm_done_event, exec_compute));
    CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(streams.ce_stream, streams.gemm_done_event, 0));
  }

  const int peer_rank = 1 - group.rank;
  const int64_t slot_cap = tp2_ce_slot_cap(group.capacity);
  Tp2CeHeader* local_hdr = tp2_header(group.slabs[group.rank]);
  Tp2CeHeader* peer_hdr = tp2_header(group.slabs[peer_rank]);
  char* local_data_base = static_cast<char*>(group.slabs[group.rank]) + kHeaderBytes;
  char* peer_data_base = static_cast<char*>(group.slabs[peer_rank]) + kHeaderBytes;

  for (int64_t byte_offset = 0; byte_offset < bytes; byte_offset += slot_cap) {
    const int slice_bytes = static_cast<int>(std::min<int64_t>(bytes - byte_offset, slot_cap));
    const int num_packs = slice_bytes / kPackBytes;
    const int slot = sub_chunk_idx % kTp2CeSlots;
    const bool is_last_sub = (sub_chunk_idx + 1 == total_sub_chunks);
    char* slice_dst = dst + byte_offset;
    char* local_slot = local_data_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_cap);
    char* peer_slot = peer_data_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_cap);

    // 1. Copy Engine: acquire ring slot, push local partial to peer, publish ready flags.
    CUstreamBatchMemOpParams acquire_slot_ops[3] = {
      make_wait_eq_u32(&local_hdr->slot_busy[slot], 0u),
      make_wait_eq_u32(&local_hdr->dma_done[slot], 0u),
      make_write_u32(&local_hdr->slot_busy[slot], 1u),
    };
    CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(streams.ce_stream, 3, acquire_slot_ops, 0));

    CACHE_DIT_CU_CHECK_RTN(api.memcpy_d2d_async(
      reinterpret_cast<CUdeviceptr>(peer_slot), reinterpret_cast<CUdeviceptr>(slice_dst),
      static_cast<size_t>(slice_bytes), streams.ce_stream));

    CUstreamBatchMemOpParams publish_dma_ops[2] = {
      make_write_u32(&peer_hdr->recv_ready[slot], 1u),
      make_write_u32(&local_hdr->dma_done[slot], 1u),
    };
    CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(streams.ce_stream, 2, publish_dma_ops, 0));

    // 2. Reduction: background sub-chunks run on the isolated Comm Green Context; the final
    //    sub-chunk joins comm_stream into exec_compute (required by CUDA Graph fork/join rules)
    //    and runs at full compute width to minimize exposed tail latency.
    if (is_last_sub && sub_chunk_idx > 0) {
      CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.comm_done_event, streams.comm_stream));
      CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(exec_compute, streams.comm_done_event, 0));
    }
    cudaStream_t reduce_stream = is_last_sub ? exec_compute : streams.comm_stream;
    const int max_ctas = is_last_sub ? kTailReduceMaxCtas : streams.comm_reduce_ctas;

    CUstreamBatchMemOpParams wait_inputs_ops[2] = {
      make_wait_eq_u32(&local_hdr->dma_done[slot], 1u),
      make_wait_eq_u32(&local_hdr->recv_ready[slot], 1u),
    };
    CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(reduce_stream, 2, wait_inputs_ops, 0));

    CACHE_DIT_CUDA_CHECK_RTN(
      launch_bf16_add_inplace(slice_dst, local_slot, num_packs, max_ctas, reduce_stream));

    // Clear local flags strictly before releasing peer's slot_busy[slot].
    CUstreamBatchMemOpParams release_slot_ops[3] = {
      make_write_u32(&local_hdr->dma_done[slot], 0u),
      make_write_u32(&local_hdr->recv_ready[slot], 0u),
      make_write_u32(&peer_hdr->slot_busy[slot], 0u),
    };
    CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(reduce_stream, 3, release_slot_ops, 0));

    ++sub_chunk_idx;
  }
  return cudaSuccess;
}

cudaError_t ce_tp2_finish(const CeCommStreams& streams, cudaStream_t caller_stream,
                          cudaStream_t exec_compute) {
  CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.ce_done_event, streams.ce_stream));
  CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(caller_stream, streams.ce_done_event, 0));
  if (exec_compute != caller_stream) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.gemm_done_event, exec_compute));
    CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(caller_stream, streams.gemm_done_event, 0));
  }
  return cudaSuccess;
}

}  // namespace cache_dit::overlap
