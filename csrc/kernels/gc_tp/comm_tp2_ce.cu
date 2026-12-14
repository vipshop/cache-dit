#include "comm_common.h"
#include "green_ctx.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstring>

namespace cache_dit::gc_tp {
namespace {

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

// Shared TP2 MemOp slot acquire/release helpers (used by RS and AG).
// Release ALWAYS clears local recv_ready=0 strictly before releasing peer slot_busy=0
// so the 0 -> 1 -> 0 state machine remains CUDA Graph replay safe.
inline cudaError_t emit_tp2_slot_acquire(Tp2CeHeader* local_hdr, int slot, bool full_region,
                                         cudaStream_t stream) {
  const auto& api = cuda_driver_api();
  if (full_region) {
    CUstreamBatchMemOpParams ops[2 * kTp2CeSlots];
    for (int s = 0; s < kTp2CeSlots; ++s) {
      ops[s] = make_wait_eq_u32(&local_hdr->slot_busy[s], 0u);
      ops[kTp2CeSlots + s] = make_write_u32(&local_hdr->slot_busy[s], 1u);
    }
    CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(stream, 2 * kTp2CeSlots, ops, 0));
    return cudaSuccess;
  }
  CUstreamBatchMemOpParams ops[2] = {
    make_wait_eq_u32(&local_hdr->slot_busy[slot], 0u),
    make_write_u32(&local_hdr->slot_busy[slot], 1u),
  };
  CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(stream, 2, ops, 0));
  return cudaSuccess;
}

inline cudaError_t emit_tp2_slot_release(Tp2CeHeader* local_hdr, Tp2CeHeader* peer_hdr, int slot,
                                         bool full_region, cudaStream_t stream) {
  const auto& api = cuda_driver_api();
  if (full_region) {
    CUstreamBatchMemOpParams ops[1 + kTp2CeSlots];
    ops[0] = make_write_u32(&local_hdr->recv_ready[slot], 0u);
    for (int s = 0; s < kTp2CeSlots; ++s) {
      ops[1 + s] = make_write_u32(&peer_hdr->slot_busy[s], 0u);
    }
    CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(stream, 1 + kTp2CeSlots, ops, 0));
    return cudaSuccess;
  }
  CUstreamBatchMemOpParams ops[2] = {
    make_write_u32(&local_hdr->recv_ready[slot], 0u),
    make_write_u32(&peer_hdr->slot_busy[slot], 0u),
  };
  CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(stream, 2, ops, 0));
  return cudaSuccess;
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
  char* local_data_base = ce_data_base(group.slabs[group.rank], group);
  char* peer_data_base = ce_data_base(group.slabs[peer_rank], group);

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

cudaError_t ce_tp2_rs_send_span(const char* src_scratch, int64_t bytes, int send_slot, int buf_idx,
                                const IpcGroup& group, const CeCommStreams& streams,
                                cudaStream_t exec_compute) {
  const auto& api = cuda_driver_api();
  CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.gemm_done_event, exec_compute));
  CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(streams.ce_stream, streams.gemm_done_event, 0));

  const int peer_rank = 1 - group.rank;
  const int64_t slot_cap = tp2_ce_slot_cap(group.capacity);
  Tp2CeHeader* local_hdr = tp2_header(group.slabs[group.rank]);
  Tp2CeHeader* peer_hdr = tp2_header(group.slabs[peer_rank]);
  char* peer_slot = ce_data_base(group.slabs[peer_rank], group) +
                    static_cast<size_t>(send_slot) * static_cast<size_t>(slot_cap);

  // Send source (rs_send_scratch) and reduce destination (out_local) are physically disjoint,
  // eliminating AR's dma_done handshake.
  CACHE_DIT_CUDA_CHECK_RTN(
    emit_tp2_slot_acquire(local_hdr, send_slot, /*full_region=*/false, streams.ce_stream));

  CACHE_DIT_CU_CHECK_RTN(api.memcpy_d2d_async(reinterpret_cast<CUdeviceptr>(peer_slot),
                                              reinterpret_cast<CUdeviceptr>(src_scratch),
                                              static_cast<size_t>(bytes), streams.ce_stream));

  CACHE_DIT_CUDA_CHECK_RTN(
    cudaEventRecord(streams.send_buf_free_event[buf_idx], streams.ce_stream));

  CUstreamBatchMemOpParams publish_op = make_write_u32(&peer_hdr->recv_ready[send_slot], 1u);
  CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(streams.ce_stream, 1, &publish_op, 0));
  return cudaSuccess;
}

cudaError_t ce_tp2_rs_reduce_span(char* dst_local, int64_t bytes, int recv_slot, bool is_last_local,
                                  bool has_prev_bg, const IpcGroup& group,
                                  const CeCommStreams& streams, cudaStream_t exec_compute) {
  const auto& api = cuda_driver_api();
  const int peer_rank = 1 - group.rank;
  const int64_t slot_cap = tp2_ce_slot_cap(group.capacity);
  Tp2CeHeader* local_hdr = tp2_header(group.slabs[group.rank]);
  Tp2CeHeader* peer_hdr = tp2_header(group.slabs[peer_rank]);
  char* local_slot = ce_data_base(group.slabs[group.rank], group) +
                     static_cast<size_t>(recv_slot) * static_cast<size_t>(slot_cap);

  if (is_last_local && has_prev_bg) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.comm_done_event, streams.comm_stream));
    CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(exec_compute, streams.comm_done_event, 0));
  }
  if (!is_last_local) {
    CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.local_gemm_done_event, exec_compute));
    CACHE_DIT_CUDA_CHECK_RTN(
      cudaStreamWaitEvent(streams.comm_stream, streams.local_gemm_done_event, 0));
  }
  const cudaStream_t reduce_stream = is_last_local ? exec_compute : streams.comm_stream;
  const int max_ctas = is_last_local ? kTailReduceMaxCtas : streams.comm_reduce_ctas;

  CUstreamBatchMemOpParams wait_op = make_wait_eq_u32(&local_hdr->recv_ready[recv_slot], 1u);
  CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(reduce_stream, 1, &wait_op, 0));

  const int num_packs = static_cast<int>(bytes / kPackBytes);
  CACHE_DIT_CUDA_CHECK_RTN(
    launch_bf16_add_inplace(dst_local, local_slot, num_packs, max_ctas, reduce_stream));

  return emit_tp2_slot_release(local_hdr, peer_hdr, recv_slot, /*full_region=*/false,
                               reduce_stream);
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

// =================================================================================================
// TP2 0-SM Copy-Engine AllGather + Full-Width Direct-Read GEMM Protocol
// =================================================================================================
//
// Each ring slot holds [x_chunk | sx_chunk] (16-byte aligned). ce_stream pushes local chunks while
// caller_stream runs local GEMM at full SM width, then reads peer chunks directly from local_slot.

cudaError_t ce_tp2_ag_push_local(const char* x_local, int64_t x_row_bytes, const char* sx_local,
                                 int64_t sx_row_bytes, const int* local_chunks,
                                 int num_local_chunks, bool full_region, const IpcGroup& group,
                                 const CeCommStreams& streams, cudaStream_t caller_stream) {
  const auto& api = cuda_driver_api();
  CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.entry_event, caller_stream));
  CACHE_DIT_CUDA_CHECK_RTN(cudaStreamWaitEvent(streams.ce_stream, streams.entry_event, 0));

  const int peer_rank = 1 - group.rank;
  const int64_t slot_cap = tp2_ce_slot_cap(group.capacity);
  Tp2CeHeader* local_hdr = tp2_header(group.slabs[group.rank]);
  Tp2CeHeader* peer_hdr = tp2_header(group.slabs[peer_rank]);
  char* peer_data_base = ce_data_base(group.slabs[peer_rank], group);

  int64_t row_off = 0;
  for (int c = 0; c < num_local_chunks; ++c) {
    const int rows = local_chunks[c];
    const int slot = c % kTp2CeSlots;
    const size_t x_bytes = static_cast<size_t>(rows) * static_cast<size_t>(x_row_bytes);
    const size_t sx_bytes = static_cast<size_t>(rows) * static_cast<size_t>(sx_row_bytes);
    char* peer_slot = peer_data_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_cap);

    CACHE_DIT_CUDA_CHECK_RTN(
      emit_tp2_slot_acquire(local_hdr, slot, full_region, streams.ce_stream));

    CACHE_DIT_CU_CHECK_RTN(api.memcpy_d2d_async(
      reinterpret_cast<CUdeviceptr>(peer_slot),
      reinterpret_cast<CUdeviceptr>(x_local + row_off * x_row_bytes), x_bytes, streams.ce_stream));
    if (sx_bytes > 0) {
      CACHE_DIT_CU_CHECK_RTN(
        api.memcpy_d2d_async(reinterpret_cast<CUdeviceptr>(peer_slot + x_bytes),
                             reinterpret_cast<CUdeviceptr>(sx_local + row_off * sx_row_bytes),
                             sx_bytes, streams.ce_stream));
    }

    CUstreamBatchMemOpParams publish_op = make_write_u32(&peer_hdr->recv_ready[slot], 1u);
    CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(streams.ce_stream, 1, &publish_op, 0));
    row_off += rows;
  }

  CACHE_DIT_CUDA_CHECK_RTN(cudaEventRecord(streams.ce_done_event, streams.ce_stream));
  return cudaSuccess;
}

cudaError_t ce_tp2_ag_wait_slot(int slot, const IpcGroup& group, cudaStream_t caller_stream) {
  const auto& api = cuda_driver_api();
  Tp2CeHeader* local_hdr = tp2_header(group.slabs[group.rank]);
  CUstreamBatchMemOpParams wait_op = make_wait_eq_u32(&local_hdr->recv_ready[slot], 1u);
  CACHE_DIT_CU_CHECK_RTN(api.batch_mem_op(caller_stream, 1, &wait_op, 0));
  return cudaSuccess;
}

cudaError_t ce_tp2_ag_release_slot(int slot, bool full_region, const IpcGroup& group,
                                   cudaStream_t caller_stream) {
  const int peer_rank = 1 - group.rank;
  return emit_tp2_slot_release(tp2_header(group.slabs[group.rank]),
                               tp2_header(group.slabs[peer_rank]), slot, full_region,
                               caller_stream);
}

cudaError_t ce_tp2_ag_finish(const CeCommStreams& streams, cudaStream_t caller_stream) {
  return cudaStreamWaitEvent(caller_stream, streams.ce_done_event, 0);
}

}  // namespace cache_dit::gc_tp
