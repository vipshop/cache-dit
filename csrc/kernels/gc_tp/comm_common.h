#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>

struct __nv_bfloat16;

// Early-return CUDA / Driver status helpers (following Flux's CUTLASS_CHECK_RTN idiom).
#define CACHE_DIT_CUDA_CHECK_RTN(expr)  \
  do {                                  \
    const cudaError_t status_ = (expr); \
    if (status_ != cudaSuccess) {       \
      return status_;                   \
    }                                   \
  } while (0)

#define CACHE_DIT_CU_CHECK_RTN(expr) \
  do {                               \
    const CUresult status_ = (expr); \
    if (status_ != CUDA_SUCCESS) {   \
      return cudaErrorUnknown;       \
    }                                \
  } while (0)

namespace cache_dit::gc_tp {

// =================================================================================================
// Shared IPC Slab Layout & Protocol Constants
// =================================================================================================
//
// Each TP rank allocates one symmetric-memory IPC slab of
//   kHeaderBytes + 2 * arena_count * world_size * min(whole_bytes,
//   max_workspace_capacity_bytes(world_size))
// bytes and maps every peer's slab over PCIe P2P. Each payload arena contains
// arena_bytes = 2 * world_size * capacity bytes (arena_count is 2 when FlashInfer fallback is
// enabled, or 1 for Copy-Engine-only sessions):
//
//   [  0 .. 263]  FlashInfer SM-push header (64 epoch_slots + 2 scratch ints)
//   [264 .. 271]  Alignment padding
//   [272 .. 511]  Copy Engine protocol header (Tp2CeHeader 36 B, Tp4DualHalfHeader 20 B,
//                 or Tp8CeHeader 216 B)
//   [512 .. 512 + arena_bytes)                  FlashInfer staging (if has_flashinfer_arena)
//   [ce_data_base .. ce_data_base + arena_bytes) CE staging (3-slot TP2 ring or
//                                               4-slot x 3-channel TP4 ring)
//
// Headers and payload arenas are disjoint, so nonzero CE payloads can never satisfy FlashInfer's
// zero-word arrival sentinel when plans share one PcieWorkspace.

constexpr int kCommCtas = 4;
constexpr int kCommThreads = 1024;
constexpr int kHeaderBytes = 512;
constexpr int kCeHeaderOffset = 272;
constexpr int kPackBytes = 16;
constexpr int64_t kE4m3Bytes = 1;
constexpr int64_t kBf16Bytes = 2;
constexpr int kTp2CeSlots = 3;
constexpr int kTp4CeSlots = 4;
constexpr int kTp8CeSlots = 3;
constexpr int kTp8CeCrossSlots = 3;
// 12 intra inbox + 3 cross inbox + 12 AG inbox staging slots on each TP8 slab.
constexpr int kTp8StagingSlots = 27;
constexpr int kReduceThreads = 512;
constexpr int kTailReduceMaxCtas = 128;

// Single-source per-rank capacity ceiling by TP world size:
//   TP2: 12 MiB -> tp2_ce_slot_cap = 16 MiB (single-slot 2K FP8 AG, 48 MiB single-arena slab)
//   TP4:  8 MiB -> channel_stride = 5.33 MiB (avoids splitting 1024-row BF16 spans)
//   TP8:  8 MiB -> CE arena 128 MiB, tp8_ce_slot_cap ~4.97 MB per slot (27 slots)
//         (FlashInfer dual-arena fallback, when used, scales with the same capacity)
inline int64_t max_workspace_capacity_bytes(int world_size) {
  if (world_size == 2) return int64_t(12) << 20;
  if (world_size == 4 || world_size == 8) return int64_t(8) << 20;
  return int64_t(4) << 20;
}

// Per-slot staging capacity for TP2's 3-slot Copy Engine ring over the 4 * capacity data region.
inline int64_t tp2_ce_slot_cap(int capacity) {
  return ((int64_t(4) * capacity) / kTp2CeSlots) & ~int64_t(kPackBytes - 1);
}

// Per-slot staging capacity for TP8's 27 staging slots over the CE arena (2 * 8 * capacity bytes).
inline int64_t tp8_ce_slot_cap(int capacity) {
  return ((int64_t(2) * 8 * capacity) / kTp8StagingSlots) & ~int64_t(kPackBytes - 1);
}

struct Tp2CeHeader {
  uint32_t slot_busy[kTp2CeSlots];
  uint32_t recv_ready[kTp2CeSlots];
  uint32_t dma_done[kTp2CeSlots];
};
static_assert(kCeHeaderOffset + sizeof(Tp2CeHeader) <= kHeaderBytes);

struct Tp8CeHeader {
  uint32_t intra_busy[4][kTp8CeSlots];
  uint32_t intra_recv[kTp8CeSlots][4];
  uint32_t cross_busy[kTp8CeCrossSlots];
  uint32_t cross_recv[kTp8CeCrossSlots];
  uint32_t ag_busy[4][kTp8CeSlots];
  uint32_t ag_recv[kTp8CeSlots][4];
};
static_assert(kCeHeaderOffset + sizeof(Tp8CeHeader) <= kHeaderBytes);

inline Tp2CeHeader* tp2_header(void* slab) {
  return reinterpret_cast<Tp2CeHeader*>(static_cast<char*>(slab) + kCeHeaderOffset);
}

inline Tp8CeHeader* tp8_header(void* slab) {
  return reinterpret_cast<Tp8CeHeader*>(static_cast<char*>(slab) + kCeHeaderOffset);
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

struct IpcGroup {
  int rank;
  int size;
  int capacity;
  bool has_flashinfer_arena;
  void* slabs[8];
};

inline char* ce_data_base(void* slab, const IpcGroup& group) {
  const int64_t flashinfer_bytes =
    group.has_flashinfer_arena ? int64_t(2) * group.size * group.capacity : 0;
  return static_cast<char*>(slab) + kHeaderBytes + flashinfer_bytes;
}

// Pre-allocated streams and disable-timing events owned by PcieWorkspace.
// - TP2 AR/RS uses: ce_stream (Copy Engine), comm_stream (Comm GC), compute_stream (Compute GC),
//   entry/gemm_done/comm_done/ce_done events, plus RS send_buf_free_event[2] & local_gemm_done.
// - TP2 AG uses only caller_stream + ce_stream with entry_event & ce_done_event (0 Comm GC).
// - TP4 additionally uses: barrier_stream (2nd stream on Comm GC) and 3 barrier events.
struct CeCommStreams {
  cudaStream_t ce_stream = nullptr;
  cudaStream_t comm_stream = nullptr;
  cudaStream_t compute_stream = nullptr;
  cudaStream_t barrier_stream = nullptr;
  cudaStream_t ag_push_stream = nullptr;
  cudaStream_t ce2_stream = nullptr;
  cudaStream_t ag_copy_stream = nullptr;
  cudaEvent_t entry_event = nullptr;
  cudaEvent_t gemm_done_event = nullptr;
  cudaEvent_t comm_done_event = nullptr;
  cudaEvent_t ce_done_event = nullptr;
  cudaEvent_t send_buf_free_event[2] = {nullptr, nullptr};
  cudaEvent_t local_gemm_done_event = nullptr;
  cudaEvent_t barrier_ce_event = nullptr;
  cudaEvent_t barrier_comm_event = nullptr;
  cudaEvent_t barrier_done_event = nullptr;
  cudaEvent_t ag_push_done_event = nullptr;
  cudaEvent_t ce2_done_event = nullptr;
  cudaEvent_t ag_copy_done_event = nullptr;
  int comm_reduce_ctas = 8;
};

struct Tp4SpanDesc {
  char* data_ptr;
  int64_t bytes;
  cudaEvent_t ready_event;  // nullptr if data is already ready on entry
};

// =================================================================================================
// Shared Device Kernels & Backend Dispatch Declarations
// =================================================================================================

// Pure bandwidth-bound vectorized BF16 in-place addition: dst[i] += incoming[i] (16-byte packs).
// Defined in comm_tp2_ce.cu and shared by comm_tp4_ce.cu.
cudaError_t launch_bf16_add_inplace(void* dst, const void* incoming, int num_packs, int max_ctas,
                                    cudaStream_t stream);

// Unit-scale SM120 CUTLASS E4M3 row-segment GEMM (gemm_unit_e4m3.cu).
void launch_unit_e4m3_gemm_rows(int rows, int n, int k, const void* a, const void* b, void* out,
                                int device, int sm_count, cudaStream_t stream);

// FlashInfer SM-push PCIe AllReduce fallback (comm_flashinfer.cu).
cudaError_t reduce_e4m3_chunk(void* partial, int bytes, const IpcGroup& group, cudaStream_t stream);
cudaError_t reduce_bf16_chunk(__nv_bfloat16* partial, int bytes, const IpcGroup& group,
                              cudaStream_t stream);

// TP2 Hardware Stream-MemOp + Copy Engine BF16 AllReduce & ReduceScatter (comm_tp2_ce.cu):
// zero spin kernels, unlimited chunks, CUDA-Graph-capture-safe, bit-exact.
cudaError_t ce_tp2_begin(const CeCommStreams& streams, cudaStream_t caller_stream,
                         bool has_bg_reduce, bool use_compute_gctx, cudaStream_t& exec_compute);
cudaError_t ce_tp2_submit_span(char* dst, int64_t bytes, int& sub_chunk_idx, int total_sub_chunks,
                               const IpcGroup& group, const CeCommStreams& streams,
                               cudaStream_t exec_compute, bool wait_gemm);
cudaError_t ce_tp2_rs_send_span(const char* src_scratch, int64_t bytes, int send_slot, int buf_idx,
                                const IpcGroup& group, const CeCommStreams& streams,
                                cudaStream_t exec_compute);
cudaError_t ce_tp2_rs_reduce_span(char* dst_local, int64_t bytes, int recv_slot, bool is_last_local,
                                  bool has_prev_bg, const IpcGroup& group,
                                  const CeCommStreams& streams, cudaStream_t exec_compute);
cudaError_t ce_tp2_finish(const CeCommStreams& streams, cudaStream_t caller_stream,
                          cudaStream_t exec_compute);

// TP2 0-SM Copy Engine AllGather + full-width direct-read GEMM (comm_tp2_ce.cu):
// zero Comm GC usage, zero qx_full copy, CUDA-Graph-capture-safe, bit-exact.
cudaError_t ce_tp2_ag_push_local(const char* x_local, int64_t x_row_bytes, const char* sx_local,
                                 int64_t sx_row_bytes, const int* local_chunks,
                                 int num_local_chunks, bool full_region, const IpcGroup& group,
                                 const CeCommStreams& streams, cudaStream_t caller_stream);
cudaError_t ce_tp2_ag_wait_slot(int slot, const IpcGroup& group, cudaStream_t caller_stream);
cudaError_t ce_tp2_ag_release_slot(int slot, bool full_region, const IpcGroup& group,
                                   cudaStream_t caller_stream);
cudaError_t ce_tp2_ag_finish(const CeCommStreams& streams, cudaStream_t caller_stream);

// TP4 Dual-Half Bijection Copy Engine BF16 AllReduce (comm_tp4_ce.cu):
// device-tracked tick barrier, CUDA-Graph-safe, bit-exact rank order (((r0 + r1) + r2) + r3).
cudaError_t ce_tp4_reduce_spans(const Tp4SpanDesc* spans, int num_spans, const IpcGroup& group,
                                const CeCommStreams& streams, cudaStream_t compute_stream,
                                cudaEvent_t entry_event = nullptr);

// Deterministic island-order 4-way BF16 sum (((s0 + s1) + s2) + s3) written to dst
// (comm_tp4_ce.cu).
cudaError_t launch_bf16_sum4_ordered(const void* s0, const void* s1, const void* s2, const void* s3,
                                     void* dst, int num_packs, int max_ctas, cudaStream_t stream);

// TP8 two-island (4+4) Stream-MemOp + Copy Engine AllReduce helpers (comm_tp4_ce.cu).
// All worker streams are forked from entry_event on caller_stream and joined back before return.
cudaError_t ce_tp8_begin(const CeCommStreams& streams, cudaStream_t caller_stream,
                         cudaStream_t exec_compute);
cudaError_t ce_tp8_chunk(char* out_ptr, int64_t chunk_bytes, int chunk_idx, const IpcGroup& group,
                         const CeCommStreams& streams, cudaEvent_t* gemm_events,
                         cudaEvent_t* sum4_events, cudaEvent_t* cross_sent_events,
                         cudaEvent_t* ag_ready_events);
cudaError_t ce_tp8_finish(const CeCommStreams& streams, cudaStream_t caller_stream,
                          cudaStream_t exec_compute);

}  // namespace cache_dit::gc_tp
