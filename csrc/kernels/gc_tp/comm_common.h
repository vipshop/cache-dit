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
//   kHeaderBytes + 4 * world_size * min(whole_bytes, kMaxWorkspaceCapacityBytes)
// bytes and maps every peer's slab over PCIe P2P. The two payload arenas each contain
// arena_bytes = 2 * world_size * capacity bytes:
//
//   [  0 .. 263]  FlashInfer SM-push header (64 epoch_slots + 2 scratch ints)
//   [264 .. 271]  Alignment padding
//   [272 .. 511]  Copy Engine protocol header (Tp2CeHeader 36 B or Tp4DualHalfHeader 20 B)
//   [512 .. 512 + arena_bytes)                  FlashInfer double-buffered staging
//   [512 + arena_bytes .. 512 + 2 * arena_bytes) CE staging (3-slot TP2 ring or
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
constexpr int64_t kMaxWorkspaceCapacityBytes = 4 << 20;
constexpr int kTp2CeSlots = 3;
constexpr int kTp4CeSlots = 4;
constexpr int kReduceThreads = 512;
constexpr int kTailReduceMaxCtas = 128;

// Per-slot staging capacity for TP2's 3-slot Copy Engine ring over the 4 * capacity data region.
inline int64_t tp2_ce_slot_cap(int capacity) {
  return ((int64_t(4) * capacity) / kTp2CeSlots) & ~int64_t(kPackBytes - 1);
}

struct IpcGroup {
  int rank;
  int size;
  int capacity;
  void* slabs[8];
};

inline char* ce_data_base(void* slab, const IpcGroup& group) {
  const int64_t arena_bytes = int64_t(2) * group.size * group.capacity;
  return static_cast<char*>(slab) + kHeaderBytes + arena_bytes;
}

// Pre-allocated streams and disable-timing events owned by PcieWorkspace.
// - TP2 uses: ce_stream (Copy Engine), comm_stream (Comm GC), compute_stream (Compute GC),
//   and 4 events (entry_event, gemm_done_event, comm_done_event, ce_done_event).
// - TP4 additionally uses: barrier_stream (2nd stream on Comm GC) and 3 barrier events.
struct CeCommStreams {
  cudaStream_t ce_stream = nullptr;
  cudaStream_t comm_stream = nullptr;
  cudaStream_t compute_stream = nullptr;
  cudaStream_t barrier_stream = nullptr;
  cudaEvent_t entry_event = nullptr;
  cudaEvent_t gemm_done_event = nullptr;
  cudaEvent_t comm_done_event = nullptr;
  cudaEvent_t ce_done_event = nullptr;
  cudaEvent_t barrier_ce_event = nullptr;
  cudaEvent_t barrier_comm_event = nullptr;
  cudaEvent_t barrier_done_event = nullptr;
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

// TP2 Hardware Stream-MemOp + Copy Engine BF16 AllReduce (comm_tp2_ce.cu):
// zero spin kernels, unlimited chunks, CUDA-Graph-capture-safe, bit-exact.
cudaError_t ce_tp2_begin(const CeCommStreams& streams, cudaStream_t caller_stream,
                         bool has_bg_reduce, bool use_compute_gctx, cudaStream_t& exec_compute);
cudaError_t ce_tp2_submit_span(char* dst, int64_t bytes, int& sub_chunk_idx, int total_sub_chunks,
                               const IpcGroup& group, const CeCommStreams& streams,
                               cudaStream_t exec_compute, bool wait_gemm);
cudaError_t ce_tp2_finish(const CeCommStreams& streams, cudaStream_t caller_stream,
                          cudaStream_t exec_compute);

// TP4 Dual-Half Bijection Copy Engine BF16 AllReduce (comm_tp4_ce.cu):
// device-tracked tick barrier, CUDA-Graph-safe, bit-exact rank order (((r0 + r1) + r2) + r3).
cudaError_t ce_tp4_reduce_spans(const Tp4SpanDesc* spans, int num_spans, const IpcGroup& group,
                                const CeCommStreams& streams, cudaStream_t compute_stream,
                                cudaEvent_t entry_event = nullptr);

}  // namespace cache_dit::gc_tp
