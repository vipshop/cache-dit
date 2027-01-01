#include "comm_common.h"
#include "gemm_bf16_lt.h"
#include "green_ctx.h"
#include "gc_tp.h"

#include "fp8/fp8.h"
#include "fp8/gemm.h"
#include "fp4/fp4.h"
#include "svdq/svdq.h"
#include "svdq/cute/fp8/gemm/gemm_w8a8.h"

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <climits>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace cache_dit::gc_tp {
namespace {

namespace native_fp8 = ::cache_dit::fp8;

constexpr int kModeUnitE4m3 = -1;
constexpr int kModeBf16 = 3;
constexpr int kModeSvdqW8a8 = 4;
constexpr int kModeNvfp4 = 5;
constexpr int kModeFp8WeightOnly = 6;
constexpr int kModeNvfp4WeightOnly = 7;

constexpr int kCollectiveAllReduce = 0;
constexpr int kCollectiveReduceScatter = 1;
constexpr int kCollectiveAllGather = 2;

constexpr int kSvdqW8a8RowAlign = 128;

inline int ceil_div_align(int value, int align) { return ((value + align - 1) / align) * align; }

// =================================================================================================
// Validation Helpers & FlashInfer Fallback Stream Guard
// =================================================================================================

c10::Device checked_cuda_device(const std::vector<at::Tensor>& slabs, int rank) {
  const int world_size = static_cast<int>(slabs.size());
  TORCH_CHECK(
    (world_size == 2 || world_size == 4 || world_size == 8) && rank >= 0 && rank < world_size,
    "Expected TP2, TP4 or TP8 mappings and a valid rank");
  const auto device = slabs[rank].device();
  TORCH_CHECK(device.is_cuda(), "Expected CUDA mappings for TP2, TP4 or TP8");
  return device;
}

int64_t workspace_bytes(int64_t whole_bytes, int world_size, bool include_flashinfer = true) {
  TORCH_CHECK(whole_bytes > 0 && whole_bytes % kPackBytes == 0, "Expected complete 16-byte packs");
  TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8, "Expected a TP2/4/8 group");
  const int arena_count = include_flashinfer ? 2 : 1;
  const int64_t cap = std::min<int64_t>(whole_bytes, max_workspace_capacity_bytes(world_size));
  return kHeaderBytes + int64_t(2) * arena_count * world_size * cap;
}

std::vector<int> cap_rows_to_slot(const std::vector<int>& rows, int64_t row_bytes, int64_t slot_cap,
                                  int align = 1) {
  const int max_rows = (static_cast<int>(slot_cap / row_bytes) / align) * align;
  TORCH_CHECK(max_rows >= align, "Single row chunk exceeds TP2 RS IPC slot capacity");
  std::vector<int> out;
  out.reserve(rows.size());
  for (int chunk : rows) {
    while (chunk > max_rows) {
      out.push_back(max_rows);
      chunk -= max_rows;
    }
    if (chunk > 0) out.push_back(chunk);
  }
  return out;
}

std::vector<int> compute_ag_slot_rows(int m_half, int64_t slot_cap, int64_t row_pack_bytes,
                                      int align = 32, bool strict_align = false) {
  std::vector<int> chunks;
  if (m_half <= 0) return chunks;
  const int64_t max_rows_raw = slot_cap / row_pack_bytes;
  TORCH_CHECK(max_rows_raw >= 1, "Single row exceeds TP2 AG IPC slot capacity");
  const int max_rows =
    static_cast<int>(max_rows_raw >= align ? (max_rows_raw / align) * align : max_rows_raw);
  TORCH_CHECK(!strict_align || max_rows >= align,
              "Single aligned chunk exceeds TP2 AG IPC slot capacity");
  if (m_half <= max_rows) {
    chunks.push_back(m_half);
    return chunks;
  }
  const int num_slots = (m_half + max_rows - 1) / max_rows;
  int base = (m_half + num_slots - 1) / num_slots;
  if (max_rows >= align) {
    base = std::min(max_rows, ((base + align - 1) / align) * align);
  }
  int rem = m_half;
  while (rem > 0) {
    const int take = std::min(rem, base);
    chunks.push_back(take);
    rem -= take;
  }
  return chunks;
}

// Ensures FlashInfer fallback reductions on `comm_stream` rejoin `compute_stream` even on throw.
struct FallbackCommSyncGuard {
  at::cuda::CUDAEvent& ready_event;
  c10::cuda::CUDAStream compute_stream;
  c10::cuda::CUDAStream comm_stream;
  bool active = false;

  void finish() {
    if (!active) return;
    active = false;
    ready_event.record(comm_stream);
    ready_event.block(compute_stream);
  }

  ~FallbackCommSyncGuard() noexcept {
    if (!active) return;
    try {
      ready_event.record(comm_stream);
      ready_event.block(compute_stream);
    } catch (...) {
    }
  }
};

// =================================================================================================
// Group-Scoped PCIe Workspace (IPC Slabs + GreenContextPair + CE/Comm Streams & Events)
// =================================================================================================

// Plans for the same TP group share one set of mapped symmetric-memory slabs, one Compute/Comm
// GreenContextPair, and one pre-allocated set of Copy Engine streams and disable-timing events.
class PcieWorkspace {
 public:
  PcieWorkspace(std::vector<at::Tensor> mappings, int rank, bool include_flashinfer = true)
      : slabs(std::move(mappings)),
        device(checked_cuda_device(slabs, rank)),
        fallback_comm_stream(c10::cuda::getStreamFromPool(true, device.index())) {
    const int world_size = static_cast<int>(slabs.size());
    const auto* props = at::cuda::getDeviceProperties(device.index());
    // TODO(tp-sp): split BF16 (>=SM80) and SM120 FP8/SVDQ capability checks in PcieWorkspace.
    TORCH_CHECK(props->major == 12 && props->minor == 0, "PCIe overlap requires SM120");
    device_sm_count = props->multiProcessorCount;

    const int arena_count = include_flashinfer ? 2 : 1;
    const int64_t denom = int64_t(2) * arena_count * world_size;
    const int64_t scratch_bytes = slabs[rank].numel() - kHeaderBytes;
    TORCH_CHECK(scratch_bytes > 0 && scratch_bytes % (denom * kPackBytes) == 0 &&
                  scratch_bytes / denom <= INT_MAX,
                "Invalid IPC slab capacity");
    ipc = {rank, world_size, static_cast<int>(scratch_bytes / denom), include_flashinfer, {}};

    std::set<void*> seen_addresses;
    for (int i = 0; i < world_size; ++i) {
      const auto& slab = slabs[i];
      TORCH_CHECK(slab.device() == device && slab.scalar_type() == at::kByte && slab.dim() == 1 &&
                    slab.numel() == slabs[rank].numel() && slab.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(slab.data_ptr()) % kPackBytes == 0,
                  "Invalid mapped IPC slab");
      ipc.slabs[i] = slab.data_ptr();
      TORCH_CHECK(seen_addresses.insert(ipc.slabs[i]).second,
                  "Each rank needs a distinct IPC slab");
    }

    const c10::cuda::CUDAGuard guard(device);
    fallback_ready_event.record(fallback_comm_stream);
    init_ce_streams();
    if (!include_flashinfer) {
      TORCH_CHECK(use_ce_tp2() || use_ce_tp4() || use_ce_tp8(),
                  "Single-arena PCIe workspace requires TP2/TP4/TP8 Copy Engine and Stream MemOp "
                  "support");
    }
  }

  ~PcieWorkspace() noexcept {
    try {
      const c10::cuda::CUDAGuard guard(device);
      const bool gc_owned = gc_pair.active();
      // Retire Green Contexts before destroying any streams or events they used.
      gc_pair.destroy();
      for (auto* pool :
           {&tp4_gemm_events, &tp8_sum4_events, &tp8_cross_sent_events, &tp8_ag_ready_events}) {
        for (cudaEvent_t ev : *pool) {
          if (ev) cudaEventDestroy(ev);
        }
        pool->clear();
      }
      for (cudaEvent_t ev :
           {ce_streams.entry_event, ce_streams.gemm_done_event, ce_streams.comm_done_event,
            ce_streams.ce_done_event, ce_streams.send_buf_free_event[0],
            ce_streams.send_buf_free_event[1], ce_streams.local_gemm_done_event,
            ce_streams.barrier_ce_event, ce_streams.barrier_comm_event,
            ce_streams.barrier_done_event, ce_streams.ag_push_done_event, ce_streams.ce2_done_event,
            ce_streams.ag_copy_done_event}) {
        if (ev) cudaEventDestroy(ev);
      }
      for (cudaStream_t st : {ce_streams.ce_stream, ce_streams.ag_push_stream,
                              ce_streams.ce2_stream, ce_streams.ag_copy_stream}) {
        if (st) cudaStreamDestroy(st);
      }
      if (!gc_owned && ce_streams.comm_stream) cudaStreamDestroy(ce_streams.comm_stream);
      if (!gc_owned && ce_streams.barrier_stream) cudaStreamDestroy(ce_streams.barrier_stream);
    } catch (...) {
    }
  }

  int compute_sms() const {
    return gc_pair.active() ? gc_pair.compute_sms() : std::max(1, device_sm_count - kCommCtas);
  }

  bool use_ce_tp2() const { return ce_streams.ce_stream != nullptr && ipc.size == 2; }
  bool use_ce_tp4() const {
    return ce_streams.ce_stream != nullptr && ipc.size == 4 && ipc.capacity >= 256;
  }
  bool use_ce_tp8() const {
    return ce_streams.ce_stream != nullptr && ipc.size == 8 && cuda_driver_api().memop_available;
  }

  void ensure_rs_send_scratch() const {
    if (rs_send_scratch.defined()) return;
    const c10::cuda::CUDAGuard guard(device);
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &capture_status));
    TORCH_CHECK(capture_status == cudaStreamCaptureStatusNone,
                "Cannot lazily allocate rs_send_scratch during CUDA Graph capture; warm up "
                "ReduceScatter eagerly before capturing.");
    const int64_t slot_cap = tp2_ce_slot_cap(ipc.capacity);
    rs_send_scratch =
      at::empty({2 * slot_cap}, at::TensorOptions().device(device).dtype(at::kByte));
  }

  char* rs_send_scratch_ptr(int buf_idx) const {
    TORCH_CHECK(rs_send_scratch.defined(), "rs_send_scratch must be allocated before RS execution");
    const int64_t slot_cap = tp2_ce_slot_cap(ipc.capacity);
    return static_cast<char*>(rs_send_scratch.data_ptr()) +
           static_cast<size_t>(buf_idx) * static_cast<size_t>(slot_cap);
  }

  void ensure_tp4_events(size_t count) const {
    if (tp4_gemm_events.size() >= count) return;
    const c10::cuda::CUDAGuard guard(device);
    while (tp4_gemm_events.size() < count) {
      cudaEvent_t ev = nullptr;
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
      tp4_gemm_events.push_back(ev);
    }
  }

  void ensure_tp8_events(size_t count) const {
    if (tp8_sum4_events.size() >= count) return;
    const c10::cuda::CUDAGuard guard(device);
    for (auto* pool : {&tp8_sum4_events, &tp8_cross_sent_events, &tp8_ag_ready_events}) {
      while (pool->size() < count) {
        cudaEvent_t ev = nullptr;
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        pool->push_back(ev);
      }
    }
  }

  // Standalone in-place BF16 AllReduce of one aligned chunk (used by tests and standalone paths).
  void reduce_(const at::Tensor& partial) const {
    const auto bytes = partial.nbytes();
    TORCH_CHECK(partial.device() == device && partial.scalar_type() == at::kBFloat16 &&
                  partial.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(partial.data_ptr()) % kPackBytes == 0,
                "Expected aligned contiguous BF16 on the workspace device");
    TORCH_CHECK(bytes > 0 && bytes % kPackBytes == 0 && bytes <= static_cast<size_t>(ipc.capacity),
                "Expected complete 16-byte packs within the workspace capacity");
    for (const auto& slab : slabs) at::assert_no_overlap(partial, slab);

    const c10::cuda::CUDAGuard guard(device);
    const auto caller_stream = at::cuda::getCurrentCUDAStream();
    if (use_ce_tp2()) {
      cudaStream_t exec_compute = nullptr;
      int sub_chunk_idx = 0;
      C10_CUDA_CHECK(ce_tp2_begin(ce_streams, caller_stream, /*has_bg_reduce=*/false,
                                  /*use_compute_gctx=*/false, exec_compute));
      C10_CUDA_CHECK(ce_tp2_submit_span(static_cast<char*>(partial.data_ptr()),
                                        static_cast<int64_t>(bytes), sub_chunk_idx,
                                        /*total_sub_chunks=*/1, ipc, ce_streams, exec_compute,
                                        /*wait_gemm=*/false));
      C10_CUDA_CHECK(ce_tp2_finish(ce_streams, caller_stream, exec_compute));
      return;
    }
    if (use_ce_tp4()) {
      const Tp4SpanDesc span{static_cast<char*>(partial.data_ptr()), static_cast<int64_t>(bytes),
                             nullptr};
      C10_CUDA_CHECK(ce_tp4_reduce_spans(&span, 1, ipc, ce_streams, caller_stream, nullptr));
      return;
    }
    if (use_ce_tp8()) {
      TORCH_CHECK(bytes <= static_cast<size_t>(tp8_ce_slot_cap(ipc.capacity)),
                  "Expected BF16 payload within one TP8 CE staging slot");
      ensure_tp8_events(1);
      cudaStream_t exec_compute = caller_stream;
      cudaEvent_t gemm_ev = ce_streams.gemm_done_event;
      C10_CUDA_CHECK(ce_tp8_begin(ce_streams, caller_stream, exec_compute));
      C10_CUDA_CHECK(cudaEventRecord(gemm_ev, exec_compute));
      C10_CUDA_CHECK(ce_tp8_chunk(static_cast<char*>(partial.data_ptr()),
                                  static_cast<int64_t>(bytes), /*chunk_idx=*/0, ipc, ce_streams,
                                  &gemm_ev, tp8_sum4_events.data(), tp8_cross_sent_events.data(),
                                  tp8_ag_ready_events.data()));
      C10_CUDA_CHECK(ce_tp8_finish(ce_streams, caller_stream, exec_compute));
      return;
    }

    TORCH_CHECK(ipc.has_flashinfer_arena,
                "FlashInfer fallback requires a dual-arena PCIe workspace");
    fallback_ready_event.record(caller_stream);
    fallback_ready_event.block(fallback_comm_stream);
    C10_CUDA_CHECK(reduce_bf16_chunk(reinterpret_cast<__nv_bfloat16*>(partial.data_ptr()),
                                     static_cast<int>(bytes), ipc, fallback_comm_stream));
    fallback_ready_event.record(fallback_comm_stream);
    fallback_ready_event.block(caller_stream);
  }

  const std::vector<at::Tensor> slabs;
  const c10::Device device;
  const c10::cuda::CUDAStream fallback_comm_stream;
  mutable at::cuda::CUDAEvent fallback_ready_event;
  int device_sm_count = 0;
  IpcGroup ipc;
  GreenContextPair gc_pair;
  CeCommStreams ce_streams{};
  mutable std::vector<cudaEvent_t> tp4_gemm_events;
  mutable std::vector<cudaEvent_t> tp8_sum4_events;
  mutable std::vector<cudaEvent_t> tp8_cross_sent_events;
  mutable std::vector<cudaEvent_t> tp8_ag_ready_events;
  mutable at::Tensor rs_send_scratch;

 private:
  void init_ce_streams() {
    if (ipc.size != 2 && ipc.size != 4 && ipc.size != 8) return;
    const bool is_tp4 = (ipc.size == 4);
    const bool is_tp8 = (ipc.size == 8);
    if (!is_tp4 && !cuda_driver_api().memop_available) return;

    int low_priority = 0;
    int high_priority = 0;
    C10_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_priority, &high_priority));
    C10_CUDA_CHECK(
      cudaStreamCreateWithPriority(&ce_streams.ce_stream, cudaStreamNonBlocking, high_priority));

    if (gc_pair.init(device.index(), kCommCtas, high_priority, is_tp4 || is_tp8)) {
      ce_streams.comm_stream = gc_pair.comm_stream();
      ce_streams.compute_stream = gc_pair.compute_stream();
      ce_streams.barrier_stream = gc_pair.barrier_stream();
      ce_streams.comm_reduce_ctas = std::max(1, std::min(16, gc_pair.comm_sms() * 2));
    } else {
      C10_CUDA_CHECK(cudaStreamCreateWithPriority(&ce_streams.comm_stream, cudaStreamNonBlocking,
                                                  high_priority));
      if (is_tp4 || is_tp8) {
        C10_CUDA_CHECK(cudaStreamCreateWithPriority(&ce_streams.barrier_stream,
                                                    cudaStreamNonBlocking, high_priority));
      }
      ce_streams.comm_reduce_ctas = kCommCtas * 2;
    }

    for (cudaEvent_t* ev : {&ce_streams.entry_event, &ce_streams.gemm_done_event,
                            &ce_streams.comm_done_event, &ce_streams.ce_done_event}) {
      C10_CUDA_CHECK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
    }
    if (ipc.size == 2) {
      for (cudaEvent_t* ev :
           {&ce_streams.send_buf_free_event[0], &ce_streams.send_buf_free_event[1],
            &ce_streams.local_gemm_done_event}) {
        C10_CUDA_CHECK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
      }
    }
    if (is_tp4) {
      for (cudaEvent_t* ev : {&ce_streams.barrier_ce_event, &ce_streams.barrier_comm_event,
                              &ce_streams.barrier_done_event}) {
        C10_CUDA_CHECK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
      }
    }
    if (is_tp8) {
      C10_CUDA_CHECK(cudaStreamCreateWithPriority(&ce_streams.ag_push_stream, cudaStreamNonBlocking,
                                                  high_priority));
      C10_CUDA_CHECK(
        cudaStreamCreateWithPriority(&ce_streams.ce2_stream, cudaStreamNonBlocking, high_priority));
      C10_CUDA_CHECK(cudaStreamCreateWithPriority(&ce_streams.ag_copy_stream, cudaStreamNonBlocking,
                                                  low_priority));
      for (cudaEvent_t* ev : {&ce_streams.ag_push_done_event, &ce_streams.ce2_done_event,
                              &ce_streams.ag_copy_done_event, &ce_streams.barrier_done_event}) {
        C10_CUDA_CHECK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
      }
    }
  }
};

// =================================================================================================
// Row-Segmented GEMM + AllReduce / ReduceScatter / AllGather Overlap Plan
// =================================================================================================

class Plan {
 public:
  Plan(std::shared_ptr<PcieWorkspace> workspace, int m, int n, int k, std::vector<int> rows,
       int mode, int collective = kCollectiveAllReduce, int batch_size = 1,
       std::vector<int> peer_rows = {})
      : workspace_(std::move(workspace)),
        m_(m),
        n_(n),
        k_(k),
        rows_(std::move(rows)),
        peer_rows_(std::move(peer_rows)),
        mode_(mode),
        collective_(collective),
        batch_size_(batch_size) {
    TORCH_CHECK(workspace_ != nullptr, "Expected a valid PCIe workspace");
    TORCH_CHECK(mode >= kModeUnitE4m3 && mode <= kModeNvfp4WeightOnly, "Invalid overlap mode");
    TORCH_CHECK(collective_ >= kCollectiveAllReduce && collective_ <= kCollectiveAllGather,
                "Invalid overlap collective");
    TORCH_CHECK(batch_size_ >= 1, "Expected positive batch_size");
    const bool is_weight_only = (mode == kModeFp8WeightOnly || mode == kModeNvfp4WeightOnly);
    TORCH_CHECK(!is_weight_only || collective_ == kCollectiveAllReduce,
                "Weight-only overlap only supports AllReduce");
    const int k_align =
      mode == kModeNvfp4
        ? 256
        : (mode == kModeBf16 ? 1
                             : (mode == native_fp8::kPerBlock || mode == kModeSvdqW8a8
                                  ? 128
                                  : (is_weight_only ? 64 : 16)));
    const int n_align = (mode == kModeNvfp4 || mode == native_fp8::kPerBlock ||
                         mode == kModeSvdqW8a8 || is_weight_only)
                          ? 128
                          : (mode == kModeUnitE4m3 ? 16 : 8);
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && n % n_align == 0 && k % k_align == 0,
                "Invalid physical M/N/K for this overlap mode");

    const c10::cuda::CUDAGuard guard(workspace_->device);
    if (collective_ == kCollectiveAllReduce) {
      TORCH_CHECK(batch_size_ == 1, "AllReduce overlap plan expects batch_size == 1");
      TORCH_CHECK(mode != kModeSvdqW8a8 || m % 128 == 0,
                  "SVDQ W8A8 overlap requires M multiple of 128");
      validate_row_cover(rows_, m_, mode_ == kModeSvdqW8a8 ? 128 : 1);
      if (workspace_->use_ce_tp8()) {
        TORCH_CHECK(mode_ == kModeBf16 ||
                      (mode_ >= native_fp8::kPerRow && mode_ <= native_fp8::kPerBlock) ||
                      mode_ == kModeNvfp4,
                    "TP8 CE overlap supports bf16, per_row/per_tensor/per_block FP8, and nvfp4");
        const int64_t slot_cap = tp8_ce_slot_cap(workspace_->ipc.capacity);
        const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
        for (size_t i = 0; i < rows_.size(); ++i) {
          TORCH_CHECK(i + 1 == rows_.size() || rows_[i] % 128 == 0,
                      "TP8 row segments (except last) must be multiples of 128");
          TORCH_CHECK(int64_t(rows_[i]) * out_row_bytes <= slot_cap,
                      "TP8 row segment exceeds Copy Engine IPC staging slot capacity");
        }
        workspace_->ensure_tp4_events(rows_.size());
        workspace_->ensure_tp8_events(rows_.size());
      } else if (workspace_->use_ce_tp4()) {
        workspace_->ensure_tp4_events(rows_.size());
      }
      init_bf16_lt_cache(rows_);
      return;
    }

    // TODO(tp-sp): extend ReduceScatter/AllGather overlap beyond TP2 Copy Engine workspaces.
    TORCH_CHECK(workspace_->use_ce_tp2(),
                "ReduceScatter/AllGather overlap requires a TP2 Copy Engine workspace");
    TORCH_CHECK(mode_ == native_fp8::kPerRow || mode_ == native_fp8::kPerBlock ||
                  mode_ == kModeBf16 || mode_ == kModeSvdqW8a8 || mode_ == kModeNvfp4,
                "TP2 ReduceScatter/AllGather overlap supports per_row, per_block, bf16, "
                "svdq_w8a8, and nvfp4 only");

    const int m0 = (m_ + 1) / 2;
    const int m1 = m_ - m0;
    const int rank = workspace_->ipc.rank;
    m_local_ = (rank == 0) ? m0 : m1;
    m_peer_ = (rank == 0) ? m1 : m0;
    local_row_offset_ = (rank == 0) ? 0 : m0;
    peer_row_offset_ = (rank == 0) ? m0 : 0;
    const bool is_svdq = (mode_ == kModeSvdqW8a8);
    const bool is_nvfp4 = (mode_ == kModeNvfp4);
    // TP2 splits the global sequence into two non-empty halves; M=1 has an empty local shard.
    TORCH_CHECK(!is_nvfp4 || m_ >= 2, "NVFP4 ReduceScatter/AllGather overlap requires M >= 2");
    if (is_svdq) {
      svdq_local_pad_ = ceil_div_align(batch_size_ * m_local_, kSvdqW8a8RowAlign);
      svdq_peer_pad_ = ceil_div_align(batch_size_ * m_peer_, kSvdqW8a8RowAlign);
    }

    const int64_t slot_cap = tp2_ce_slot_cap(workspace_->ipc.capacity);
    if (collective_ == kCollectiveReduceScatter) {
      const int row_align = is_svdq ? kSvdqW8a8RowAlign : (is_nvfp4 ? 128 : 1);
      if (is_nvfp4) {
        validate_nvfp4_row_cover(rows_, batch_size_ * m_local_);
        validate_nvfp4_row_cover(peer_rows_, batch_size_ * m_peer_);
      } else {
        validate_row_cover(rows_, is_svdq ? svdq_local_pad_ : m_local_, row_align);
        validate_row_cover(peer_rows_, is_svdq ? svdq_peer_pad_ : m_peer_, row_align);
      }
      const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
      rows_ = cap_rows_to_slot(rows_, out_row_bytes, slot_cap, row_align);
      peer_rows_ = cap_rows_to_slot(peer_rows_, out_row_bytes, slot_cap, row_align);
      if (is_nvfp4) {
        validate_nvfp4_row_cover(rows_, batch_size_ * m_local_);
        validate_nvfp4_row_cover(peer_rows_, batch_size_ * m_peer_);
      }
      workspace_->ensure_rs_send_scratch();
      std::vector<int> heights;
      heights.reserve(rows_.size() + peer_rows_.size());
      heights.insert(heights.end(), rows_.begin(), rows_.end());
      heights.insert(heights.end(), peer_rows_.begin(), peer_rows_.end());
      init_bf16_lt_cache(heights);
      return;
    }

    // kCollectiveAllGather: 16B row alignment required for direct slot DMA and scale layout.
    if (mode_ == kModeBf16) {
      TORCH_CHECK((k_ % 8) == 0, "BF16 AllGather overlap requires K multiple of 8");
    }
    const int64_t row_pack_bytes = ag_row_pack_bytes(k_, mode_);
    const int max_half_rows = is_svdq ? batch_size_ * m0 : m0;
    const int ag_local_rows = is_svdq ? batch_size_ * m_local_ : m_local_;
    const int ag_peer_rows = is_svdq ? batch_size_ * m_peer_ : m_peer_;
    const int64_t max_half_bytes = int64_t(max_half_rows) * row_pack_bytes;
    // When a rank's entire half-sequence fits in the 3-slot contiguous CE region (e.g. 4K FP8
    // 42.5 MiB <= 48 MiB), transfer it in one super-slot so the peer runs 1 GEMM instead of 3.
    ag_full_region_ =
      (max_half_bytes > slot_cap && max_half_bytes <= int64_t(kTp2CeSlots) * slot_cap);
    if (ag_full_region_) {
      if (ag_local_rows > 0) ag_local_chunks_.push_back(ag_local_rows);
      if (ag_peer_rows > 0) ag_peer_chunks_.push_back(ag_peer_rows);
    } else {
      const int ag_align = is_svdq ? kSvdqW8a8RowAlign : 32;
      ag_local_chunks_ =
        compute_ag_slot_rows(ag_local_rows, slot_cap, row_pack_bytes, ag_align, is_svdq);
      ag_peer_chunks_ =
        compute_ag_slot_rows(ag_peer_rows, slot_cap, row_pack_bytes, ag_align, is_svdq);
    }
    std::vector<int> heights;
    heights.reserve(1 + ag_peer_chunks_.size());
    if (ag_local_rows > 0) heights.push_back(ag_local_rows);
    heights.insert(heights.end(), ag_peer_chunks_.begin(), ag_peer_chunks_.end());
    init_bf16_lt_cache(heights);
    if (is_nvfp4) {
      const int max_rows = std::max(m_local_, m_peer_);
      const int64_t k_scale_bytes = (int64_t(k_) / 64) * 512;
      const auto dev_opts = at::TensorOptions().device(workspace_->device);
      ag_qdata_scratch_ = at::empty({max_rows, k_ / 2}, dev_opts.dtype(at::kFloat4_e2m1fn_x2));
      ag_sx_scratch_ = at::empty({((int64_t(max_rows) + 127) / 128) * k_scale_bytes},
                                 dev_opts.dtype(at::kFloat8_e4m3fn));
      ag_gx_scratch_ = at::empty({max_rows}, dev_opts.dtype(at::kFloat));
    }
  }

  void run(const at::Tensor& a, const at::Tensor& b, const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllReduce && mode_ == kModeUnitE4m3,
                "Expected a unit-scale E4M3 AllReduce plan");
    run_fp8_rows(a, b, out, nullptr, nullptr);
  }

  void run_scaled(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                  const at::Tensor& w_scale, const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllReduce && mode_ >= native_fp8::kPerRow &&
                  mode_ <= native_fp8::kPerBlock,
                "Expected a scaled FP8 AllReduce plan");
    check_fp8_scales(a_scale, w_scale, m_);
    run_fp8_rows(a, b, out, a_scale.data_ptr<float>(), w_scale.data_ptr<float>());
  }

  static int64_t ag_row_pack_bytes(int k, int mode) {
    if (mode == kModeBf16 || mode == kModeSvdqW8a8 || mode == kModeNvfp4) {
      return int64_t(k) * kBf16Bytes;
    }
    const int64_t sx_row_bytes =
      (mode == native_fp8::kPerBlock) ? int64_t(k / 128) * sizeof(float) : sizeof(float);
    return int64_t(k) + sx_row_bytes;
  }

  void run_bf16(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllReduce && mode_ == kModeBf16,
                "Expected a BF16 AllReduce overlap plan");
    const c10::cuda::CUDAGuard guard(workspace_->device);
    const Bf16LaunchCtx ctx =
      prepare_bf16_launch(x, w, out, m_, m_, "Expected X[M,K], W[N,K], D[M,N]");

    run_overlapped(
      ctx.out_base, ctx.out_row_bytes, m_, /*is_unit=*/false, /*allow_compute_gctx=*/ctx.use_lt,
      [&](size_t /*chunk_idx*/, int64_t row_offset, int chunk_rows, cudaStream_t stream) {
        launch_bf16_chunk(ctx.x_base + row_offset * ctx.x_row_bytes, ctx.w_ptr,
                          ctx.out_base + row_offset * ctx.out_row_bytes, chunk_rows, ctx.use_lt,
                          ctx.lt_handle, ctx.w_transposed, ctx.bf16_opts, stream);
      });
  }

  void run_scaled_rs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                     const at::Tensor& w_scale, const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveReduceScatter &&
                  (mode_ == native_fp8::kPerRow || mode_ == native_fp8::kPerBlock),
                "Expected a scaled FP8 ReduceScatter plan");
    const int64_t total_in_rows = int64_t(batch_size_) * m_;
    const int64_t total_out_rows = int64_t(batch_size_) * m_local_;
    const at::Tensor aligned_a =
      prepare_fp8_operands(a, b, out, total_in_rows, total_out_rows, at::kBFloat16,
                           "Expected A[B*M,K], W[N,K], D[B*m_local,N]");
    check_fp8_scales(a_scale, w_scale, total_in_rows);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t a_scale_stride = (mode_ == native_fp8::kPerBlock) ? int64_t(k_ / 128) : 1;
    const auto* a_base = static_cast<const char*>(aligned_a.data_ptr());
    const float* a_scale_base = a_scale.data_ptr<float>();
    const float* w_scale_ptr = w_scale.data_ptr<float>();
    const void* b_ptr = b.data_ptr();
    auto* out_base = static_cast<char*>(out.data_ptr());
    const int compute_sm_limit = workspace_->compute_sms();

    run_reducescatter_overlapped(
      out_base, out_row_bytes, /*allow_compute_gctx=*/true, batch_size_, m_local_, m_peer_,
      [&](bool is_peer, int b, int64_t row_off, int chunk_rows, char* dst_ptr,
          cudaStream_t stream) {
        const int64_t global_in_row =
          int64_t(b) * m_ + (is_peer ? peer_row_offset_ : local_row_offset_) + row_off;
        launch_fp8_scaled_chunk(a_base + global_in_row * k_, b_ptr,
                                a_scale_base + global_in_row * a_scale_stride, w_scale_ptr, dst_ptr,
                                chunk_rows, stream, compute_sm_limit);
      });
  }

  void run_bf16_rs(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveReduceScatter && mode_ == kModeBf16,
                "Expected a BF16 ReduceScatter plan");
    const c10::cuda::CUDAGuard guard(workspace_->device);
    const Bf16LaunchCtx ctx =
      prepare_bf16_launch(x, w, out, int64_t(batch_size_) * m_, int64_t(batch_size_) * m_local_,
                          "Expected X[B*M,K], W[N,K], D[B*m_local,N]");

    run_reducescatter_overlapped(
      ctx.out_base, ctx.out_row_bytes, /*allow_compute_gctx=*/ctx.use_lt, batch_size_, m_local_,
      m_peer_,
      [&](bool is_peer, int b, int64_t row_off, int chunk_rows, char* dst_ptr,
          cudaStream_t stream) {
        const int64_t global_in_row =
          int64_t(b) * m_ + (is_peer ? peer_row_offset_ : local_row_offset_) + row_off;
        launch_bf16_chunk(ctx.x_base + global_in_row * ctx.x_row_bytes, ctx.w_ptr, dst_ptr,
                          chunk_rows, ctx.use_lt, ctx.lt_handle, ctx.w_transposed, ctx.bf16_opts,
                          stream);
      });
  }

  void run_scaled_ag(const at::Tensor& a_local, const at::Tensor& b,
                     const at::Tensor& a_scale_local, const at::Tensor& w_scale,
                     const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllGather &&
                  (mode_ == native_fp8::kPerRow || mode_ == native_fp8::kPerBlock),
                "Expected a scaled FP8 AllGather plan");
    const int64_t total_local_rows = int64_t(batch_size_) * m_local_;
    const int64_t total_out_rows = int64_t(batch_size_) * m_;
    const at::Tensor aligned_a =
      prepare_fp8_operands(a_local, b, out, total_local_rows, total_out_rows, at::kBFloat16,
                           "Expected A_local[B*m_local,K], W[N,K], D[B*M,N]");
    check_fp8_scales(a_scale_local, w_scale, total_local_rows);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t sx_row_bytes =
      (mode_ == native_fp8::kPerBlock) ? int64_t(k_ / 128) * sizeof(float) : sizeof(float);
    const auto* a_base = static_cast<const char*>(aligned_a.data_ptr());
    const auto* sx_base = reinterpret_cast<const char*>(a_scale_local.data_ptr<float>());
    const float* w_scale_ptr = w_scale.data_ptr<float>();
    const void* b_ptr = b.data_ptr();
    auto* out_base = static_cast<char*>(out.data_ptr());

    // AG uses zero Comm GC SMs, so pass max_sm_count=0 to run GEMM at full device SM width.
    run_allgather_overlapped(
      a_base, int64_t(k_), sx_base, sx_row_bytes, out_base + local_row_offset_ * out_row_bytes,
      out_base + peer_row_offset_ * out_row_bytes, out_row_bytes, batch_size_, m_local_, m_,
      [&](const char* x_ptr, const char* sx_ptr, char* dst_ptr, int rows, cudaStream_t stream) {
        launch_fp8_scaled_chunk(x_ptr, b_ptr, reinterpret_cast<const float*>(sx_ptr), w_scale_ptr,
                                dst_ptr, rows, stream, /*max_sm_count=*/0);
      });
  }

  void run_bf16_ag(const at::Tensor& x_local, const at::Tensor& w, const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllGather && mode_ == kModeBf16,
                "Expected a BF16 AllGather plan");
    const c10::cuda::CUDAGuard guard(workspace_->device);
    const Bf16LaunchCtx ctx = prepare_bf16_launch(
      x_local, w, out, int64_t(batch_size_) * m_local_, int64_t(batch_size_) * m_,
      "Expected X_local[B*m_local,K], W[N,K], D[B*M,N]");

    run_allgather_overlapped(
      ctx.x_base, ctx.x_row_bytes, nullptr, 0, ctx.out_base + local_row_offset_ * ctx.out_row_bytes,
      ctx.out_base + peer_row_offset_ * ctx.out_row_bytes, ctx.out_row_bytes, batch_size_, m_local_,
      m_,
      [&](const char* x_ptr, const char* /*sx_ptr*/, char* dst_ptr, int rows, cudaStream_t stream) {
        launch_bf16_chunk(x_ptr, ctx.w_ptr, dst_ptr, rows, ctx.use_lt, ctx.lt_handle,
                          ctx.w_transposed, ctx.bf16_opts, stream);
      });
  }

  void run_svdq_w8a8(const at::Tensor& act, const at::Tensor& wgt, const at::Tensor& ascales,
                     const at::Tensor& wscales, const std::optional<at::Tensor>& lora_act,
                     const std::optional<at::Tensor>& lora_up, const at::Tensor& out,
                     int logical_m) const {
    TORCH_CHECK(collective_ == kCollectiveAllReduce && mode_ == kModeSvdqW8a8,
                "Expected an SVDQ W8A8 AllReduce overlap plan");
    TORCH_CHECK(logical_m > 0 && logical_m <= m_, "Invalid logical_m for SVDQ W8A8 overlap");
    const int lora_rank = validate_svdq_wgt_and_lora_up(wgt, wscales, lora_up);
    const char* lora_act_ptr = validate_svdq_act_half(act, ascales, lora_act, m_, lora_rank);
    validate_svdq_output(out, m_);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t lora_row_bytes = int64_t(lora_rank) * kBf16Bytes;
    const auto* act_base = static_cast<const char*>(act.data_ptr());
    auto* out_base = static_cast<char*>(out.data_ptr());
    const float* a_scale_ptr = ascales.data_ptr<float>();
    const float* w_scale_ptr = wscales.data_ptr<float>();
    const void* lora_up_ptr = lora_rank > 0 ? lora_up->data_ptr() : nullptr;

    run_overlapped(
      out_base, out_row_bytes, logical_m, /*is_unit=*/false,
      /*allow_compute_gctx=*/true,
      [&](size_t /*chunk_idx*/, int64_t row_offset, int chunk_rows, cudaStream_t stream) {
        ::svdq::cute_kernels::launch_gemm_w8a8_rows(
          act_base + row_offset * k_, wgt.data_ptr(), out_base + row_offset * out_row_bytes,
          a_scale_ptr + row_offset, w_scale_ptr,
          lora_act_ptr ? lora_act_ptr + row_offset * lora_row_bytes : nullptr, lora_up_ptr, nullptr,
          chunk_rows, n_, k_, lora_rank, stream);
      });
  }

  static int64_t tp8_slot_bytes(int capacity) { return tp8_ce_slot_cap(capacity); }
  static bool memop_available() { return cuda_driver_api().memop_available; }

  void run_nvfp4(const at::Tensor& qx, const at::Tensor& w, const at::Tensor& sx,
                 const at::Tensor& wscales, const at::Tensor& gx, const at::Tensor& wglobal_scales,
                 const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllReduce && mode_ == kModeNvfp4,
                "Expected an NVFP4 AllReduce plan");
    TORCH_CHECK(workspace_->use_ce_tp2() || workspace_->use_ce_tp4() || workspace_->use_ce_tp8(),
                "NVFP4 overlap requires a TP2, TP4 or TP8 Copy Engine workspace");
    TORCH_CHECK(qx.sizes() == at::IntArrayRef({m_, k_ / 2}) &&
                  w.sizes() == at::IntArrayRef({n_, k_ / 2}) &&
                  out.sizes() == at::IntArrayRef({m_, n_}),
                "NVFP4 overlap expects qx[M,K/2], w[N,K/2], out[M,N]");
    TORCH_CHECK(
      qx.scalar_type() == at::kFloat4_e2m1fn_x2 && w.scalar_type() == at::kFloat4_e2m1fn_x2,
      "NVFP4 qx and weight must be float4_e2m1fn_x2");
    TORCH_CHECK(
      sx.scalar_type() == at::kFloat8_e4m3fn && wscales.scalar_type() == at::kFloat8_e4m3fn,
      "NVFP4 block scales must be float8_e4m3fn");
    const int64_t k_scale_bytes = (k_ / 64) * 512;
    TORCH_CHECK(sx.numel() == ((int64_t(m_) + 127) / 128) * k_scale_bytes &&
                  wscales.numel() == ((int64_t(n_) + 127) / 128) * k_scale_bytes,
                "NVFP4 block scale buffers do not match operand shapes");
    for (const at::Tensor* tensor : {&qx, &w, &sx, &wscales, &gx, &wglobal_scales, &out}) {
      check_tensor_device_contig_aligned(*tensor, true);
    }
    TORCH_CHECK(gx.scalar_type() == at::kFloat && gx.dim() == 1 && gx.numel() == m_ &&
                  wglobal_scales.scalar_type() == at::kFloat && wglobal_scales.dim() == 1 &&
                  wglobal_scales.numel() == n_,
                "NVFP4 global scales must be FP32 [M] and [N]");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16, "NVFP4 output must be bfloat16");
    for (size_t i = 0; i + 1 < rows_.size(); ++i) {
      TORCH_CHECK(rows_[i] % 128 == 0, "NVFP4 non-last row segments must be multiples of 128");
    }
    for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const auto dev_opts = at::TensorOptions().device(workspace_->device);
    const auto qx_opts = dev_opts.dtype(at::kFloat4_e2m1fn_x2);
    const auto sf_opts = dev_opts.dtype(at::kFloat8_e4m3fn);
    const auto f32_opts = dev_opts.dtype(at::kFloat);
    const auto bf16_opts = dev_opts.dtype(at::kBFloat16);
    const char* qx_base = static_cast<const char*>(qx.data_ptr());
    const char* sx_base = static_cast<const char*>(sx.data_ptr());
    const float* gx_base = gx.data_ptr<float>();
    auto* out_base = static_cast<char*>(out.data_ptr());
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t qx_row_bytes = k_ / 2;
    const int64_t sf_128row_bytes = int64_t(8) * k_;
    const int max_sm = workspace_->compute_sms();

    run_overlapped(
      out_base, out_row_bytes, m_, /*is_unit=*/false, /*allow_compute_gctx=*/true,
      [&](size_t /*chunk_idx*/, int64_t row_offset, int chunk_rows, cudaStream_t stream) {
        at::Tensor a_view = at::from_blob(const_cast<char*>(qx_base + row_offset * qx_row_bytes),
                                          {chunk_rows, k_ / 2}, qx_opts);
        at::Tensor sa_view =
          at::from_blob(const_cast<char*>(sx_base + (row_offset / 128) * sf_128row_bytes),
                        {((int64_t(chunk_rows) + 127) / 128) * k_scale_bytes}, sf_opts);
        at::Tensor ga_view =
          at::from_blob(const_cast<float*>(gx_base + row_offset), {chunk_rows}, f32_opts);
        at::Tensor d_view =
          at::from_blob(out_base + row_offset * out_row_bytes, {chunk_rows, n_}, bf16_opts);
        ::cache_dit::fp4::launch_fp4_gemm_rows(a_view, w, sa_view, wscales, ga_view, wglobal_scales,
                                               d_view, max_sm, stream);
      });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void run_nvfp4_rs(const at::Tensor& qx_local, const at::Tensor& sx_local,
                    const at::Tensor& gx_local, const at::Tensor& qx_peer,
                    const at::Tensor& sx_peer, const at::Tensor& gx_peer, const at::Tensor& w,
                    const at::Tensor& wscales, const at::Tensor& wglobal_scales,
                    const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveReduceScatter && mode_ == kModeNvfp4,
                "Expected an NVFP4 ReduceScatter plan");
    TORCH_CHECK(workspace_->use_ce_tp2(),
                "NVFP4 ReduceScatter requires a TP2 Copy Engine workspace");
    const int64_t local_rows = int64_t(batch_size_) * m_local_;
    const int64_t peer_rows = int64_t(batch_size_) * m_peer_;
    TORCH_CHECK(qx_local.sizes() == at::IntArrayRef({local_rows, k_ / 2}) &&
                  qx_peer.sizes() == at::IntArrayRef({peer_rows, k_ / 2}) &&
                  w.sizes() == at::IntArrayRef({n_, k_ / 2}),
                "NVFP4 ReduceScatter expects qx[B*m_local,K/2], qx_peer[B*m_peer,K/2], W[N,K/2]");
    TORCH_CHECK(qx_local.scalar_type() == at::kFloat4_e2m1fn_x2 &&
                  qx_peer.scalar_type() == at::kFloat4_e2m1fn_x2 &&
                  w.scalar_type() == at::kFloat4_e2m1fn_x2,
                "NVFP4 ReduceScatter qx and weight must be float4_e2m1fn_x2");
    TORCH_CHECK(sx_local.scalar_type() == at::kFloat8_e4m3fn &&
                  sx_peer.scalar_type() == at::kFloat8_e4m3fn &&
                  wscales.scalar_type() == at::kFloat8_e4m3fn,
                "NVFP4 ReduceScatter block scales must be float8_e4m3fn");
    const int64_t k_scale_bytes = (k_ / 64) * 512;
    TORCH_CHECK(sx_local.numel() == ((local_rows + 127) / 128) * k_scale_bytes &&
                  sx_peer.numel() == ((peer_rows + 127) / 128) * k_scale_bytes &&
                  wscales.numel() == ((int64_t(n_) + 127) / 128) * k_scale_bytes,
                "NVFP4 ReduceScatter block scale buffers do not match operand shapes");
    TORCH_CHECK(gx_local.scalar_type() == at::kFloat && gx_local.dim() == 1 &&
                  gx_local.numel() == local_rows && gx_peer.scalar_type() == at::kFloat &&
                  gx_peer.dim() == 1 && gx_peer.numel() == peer_rows &&
                  wglobal_scales.scalar_type() == at::kFloat && wglobal_scales.dim() == 1 &&
                  wglobal_scales.numel() == n_,
                "NVFP4 ReduceScatter global scales must be FP32 [B*m_local], [B*m_peer], [N]");
    TORCH_CHECK(
      out.sizes() == at::IntArrayRef({local_rows, n_}) && out.scalar_type() == at::kBFloat16,
      "NVFP4 ReduceScatter output must be bfloat16 [B*m_local, N]");
    for (const at::Tensor* tensor : {&qx_local, &sx_local, &gx_local, &qx_peer, &sx_peer, &gx_peer,
                                     &w, &wscales, &wglobal_scales, &out}) {
      check_tensor_device_contig_aligned(*tensor, true);
    }
    for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const auto dev_opts = at::TensorOptions().device(workspace_->device);
    const auto qx_opts = dev_opts.dtype(at::kFloat4_e2m1fn_x2);
    const auto sf_opts = dev_opts.dtype(at::kFloat8_e4m3fn);
    const auto f32_opts = dev_opts.dtype(at::kFloat);
    const auto bf16_opts = dev_opts.dtype(at::kBFloat16);
    const char* local_qx_base = static_cast<const char*>(qx_local.data_ptr());
    const char* local_sx_base = static_cast<const char*>(sx_local.data_ptr());
    const float* local_gx_base = gx_local.data_ptr<float>();
    const char* peer_qx_base = static_cast<const char*>(qx_peer.data_ptr());
    const char* peer_sx_base = static_cast<const char*>(sx_peer.data_ptr());
    const float* peer_gx_base = gx_peer.data_ptr<float>();
    auto* out_base = static_cast<char*>(out.data_ptr());
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t qx_row_bytes = k_ / 2;
    const int64_t sf_128row_bytes = int64_t(8) * k_;
    const int max_sm = workspace_->compute_sms();

    run_reducescatter_overlapped(
      out_base, out_row_bytes, /*allow_compute_gctx=*/true, /*num_batches=*/1, local_rows,
      peer_rows,
      [&](bool is_peer, int /*b*/, int64_t row_off, int chunk_rows, char* dst_ptr,
          cudaStream_t stream) {
        const char* qbase = is_peer ? peer_qx_base : local_qx_base;
        const char* sbase = is_peer ? peer_sx_base : local_sx_base;
        const float* gbase = is_peer ? peer_gx_base : local_gx_base;
        at::Tensor a_view = at::from_blob(const_cast<char*>(qbase + row_off * qx_row_bytes),
                                          {chunk_rows, k_ / 2}, qx_opts);
        at::Tensor sa_view =
          at::from_blob(const_cast<char*>(sbase + (row_off / 128) * sf_128row_bytes),
                        {((int64_t(chunk_rows) + 127) / 128) * k_scale_bytes}, sf_opts);
        at::Tensor ga_view =
          at::from_blob(const_cast<float*>(gbase + row_off), {chunk_rows}, f32_opts);
        at::Tensor d_view = at::from_blob(dst_ptr, {chunk_rows, n_}, bf16_opts);
        ::cache_dit::fp4::launch_fp4_gemm_rows(a_view, w, sa_view, wscales, ga_view, wglobal_scales,
                                               d_view, max_sm, stream);
      });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void run_nvfp4_ag(const at::Tensor& x_local, const at::Tensor& w, const at::Tensor& wscales,
                    const at::Tensor& wglobal_scales, const std::optional<at::Tensor>& bias,
                    const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllGather && mode_ == kModeNvfp4,
                "Expected an NVFP4 AllGather plan");
    TORCH_CHECK(workspace_->use_ce_tp2(), "NVFP4 AllGather requires a TP2 Copy Engine workspace");
    const int64_t local_rows = int64_t(batch_size_) * m_local_;
    const int64_t out_rows = int64_t(batch_size_) * m_;
    TORCH_CHECK(x_local.sizes() == at::IntArrayRef({local_rows, k_}) &&
                  x_local.scalar_type() == at::kBFloat16,
                "NVFP4 AllGather expects BF16 X_local[B*m_local,K]");
    TORCH_CHECK(
      w.sizes() == at::IntArrayRef({n_, k_ / 2}) && w.scalar_type() == at::kFloat4_e2m1fn_x2,
      "NVFP4 AllGather expects weight[N,K/2] float4_e2m1fn_x2");
    const int64_t k_scale_bytes = (k_ / 64) * 512;
    TORCH_CHECK(wscales.scalar_type() == at::kFloat8_e4m3fn &&
                  wscales.numel() == ((int64_t(n_) + 127) / 128) * k_scale_bytes,
                "NVFP4 AllGather weight block scales do not match the weight shape");
    TORCH_CHECK(wglobal_scales.scalar_type() == at::kFloat && wglobal_scales.dim() == 1 &&
                  wglobal_scales.numel() == n_,
                "NVFP4 AllGather global scales must be FP32 [N]");
    TORCH_CHECK(
      out.sizes() == at::IntArrayRef({out_rows, n_}) && out.scalar_type() == at::kBFloat16,
      "NVFP4 AllGather output must be bfloat16 [B*M, N]");
    const at::Tensor aligned_x = ensure_aligned_16(x_local);
    for (const at::Tensor* tensor : {&aligned_x, &w, &wscales, &wglobal_scales, &out}) {
      check_tensor_device_contig_aligned(*tensor, true);
    }
    if (bias.has_value()) {
      check_tensor_device_contig_aligned(*bias, true);
      TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->dim() == 1 && bias->numel() == n_,
                  "NVFP4 AllGather bias must be BF16 [N]");
    }
    for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    TORCH_CHECK(ag_qdata_scratch_.defined() && ag_qdata_scratch_.size(0) >= m_local_ &&
                  ag_qdata_scratch_.size(0) >= m_peer_,
                "NVFP4 AllGather plan quantization scratch is not initialized");
    const int max_chunk_rows = static_cast<int>(ag_qdata_scratch_.size(0));
    const auto dev_opts = at::TensorOptions().device(workspace_->device);
    const auto bf16_opts = dev_opts.dtype(at::kBFloat16);
    const auto* x_base = static_cast<const char*>(aligned_x.data_ptr());
    auto* out_base = static_cast<char*>(out.data_ptr());
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t x_row_bytes = int64_t(k_) * kBf16Bytes;

    run_allgather_overlapped(
      x_base, x_row_bytes, nullptr, 0, out_base + int64_t(local_row_offset_) * out_row_bytes,
      out_base + int64_t(peer_row_offset_) * out_row_bytes, out_row_bytes, batch_size_, m_local_,
      m_,
      [&](const char* x_ptr, const char* /*sx_ptr*/, char* dst_ptr, int rows, cudaStream_t stream) {
        TORCH_CHECK(rows > 0 && rows <= max_chunk_rows, "Invalid NVFP4 AllGather chunk rows");
        at::Tensor x_view = at::from_blob(const_cast<char*>(x_ptr), {rows, k_}, bf16_opts);
        const int64_t sx_numel = ((int64_t(rows) + 127) / 128) * k_scale_bytes;
        at::Tensor qdata_view = ag_qdata_scratch_.narrow(0, 0, rows);
        at::Tensor sx_view = ag_sx_scratch_.narrow(0, 0, sx_numel);
        at::Tensor gx_view = ag_gx_scratch_.narrow(0, 0, rows);
        at::Tensor d_view = at::from_blob(dst_ptr, {rows, n_}, bf16_opts);
        const c10::cuda::CUDAStreamGuard stream_guard(
          c10::cuda::getStreamFromExternal(stream, workspace_->device.index()));
        ::cache_dit::fp4::fp4_quantize(x_view, qdata_view, sx_view, gx_view, /*level1=*/true);
        ::cache_dit::fp4::fp4_gemm(qdata_view, w, sx_view, wscales, gx_view, wglobal_scales, bias,
                                   d_view);
      });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void run_fp8_weight_only(const at::Tensor& x, const at::Tensor& w, const at::Tensor& wscales,
                           const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllReduce && mode_ == kModeFp8WeightOnly,
                "Expected an FP8 weight-only AllReduce plan");
    TORCH_CHECK(x.sizes() == at::IntArrayRef({m_, k_}) && w.sizes() == at::IntArrayRef({n_, k_}) &&
                  out.sizes() == at::IntArrayRef({m_, n_}),
                "FP8 weight-only overlap expects X[M,K], W[N,K], D[M,N]");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kFloat8_e4m3fn &&
                  out.scalar_type() == at::kBFloat16 && wscales.scalar_type() == at::kFloat,
                "FP8 weight-only overlap expects BF16 X/out, E4M3 W and FP32 scales");
    TORCH_CHECK(wscales.dim() == 1 && wscales.numel() == n_,
                "FP8 weight-only overlap expects one FP32 scale per output channel");
    for (const at::Tensor* tensor : {&x, &w, &wscales, &out}) {
      check_tensor_device_contig_aligned(*tensor, true);
    }
    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t x_row_bytes = int64_t(k_) * kBf16Bytes;
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const auto* x_base = static_cast<const char*>(x.data_ptr());
    auto* out_base = static_cast<char*>(out.data_ptr());
    const void* w_ptr = w.data_ptr();
    const float* wscales_ptr = wscales.data_ptr<float>();
    run_overlapped(
      out_base, out_row_bytes, m_, /*is_unit=*/false, /*allow_compute_gctx=*/true,
      [&](size_t /*chunk_idx*/, int64_t row_offset, int chunk_rows, cudaStream_t stream) {
        native_fp8::launch_fp8_gemm_weight_only(
          x_base + row_offset * x_row_bytes, w_ptr, wscales_ptr, nullptr,
          out_base + row_offset * out_row_bytes, chunk_rows, n_, k_, stream);
      });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void run_nvfp4_weight_only(const at::Tensor& x, const at::Tensor& w, const at::Tensor& wscales,
                             const at::Tensor& wglobal_scales, const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveAllReduce && mode_ == kModeNvfp4WeightOnly,
                "Expected an NVFP4 weight-only AllReduce plan");
    TORCH_CHECK(x.sizes() == at::IntArrayRef({m_, k_}) &&
                  w.sizes() == at::IntArrayRef({n_, k_ / 2}) &&
                  out.sizes() == at::IntArrayRef({m_, n_}),
                "NVFP4 weight-only overlap expects X[M,K], W[N,K/2], D[M,N]");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kFloat4_e2m1fn_x2 &&
                  out.scalar_type() == at::kBFloat16 &&
                  wscales.scalar_type() == at::kFloat8_e4m3fn &&
                  wglobal_scales.scalar_type() == at::kFloat,
                "NVFP4 weight-only overlap expects BF16 X/out, E2M1 W, E4M3 block scales and FP32 "
                "global scales");
    const int64_t k_scale_bytes = (k_ / 64) * 512;
    TORCH_CHECK(wscales.numel() == ((int64_t(n_) + 127) / 128) * k_scale_bytes,
                "NVFP4 weight-only block scales do not match the weight shape");
    TORCH_CHECK(wglobal_scales.dim() == 1 && wglobal_scales.numel() == n_,
                "NVFP4 weight-only overlap expects FP32 global scales [N]");
    for (const at::Tensor* tensor : {&x, &w, &wscales, &wglobal_scales, &out}) {
      check_tensor_device_contig_aligned(*tensor, true);
    }
    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t x_row_bytes = int64_t(k_) * kBf16Bytes;
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const auto* x_base = static_cast<const char*>(x.data_ptr());
    auto* out_base = static_cast<char*>(out.data_ptr());
    const void* w_ptr = w.data_ptr();
    const void* wscales_ptr = wscales.data_ptr();
    const float* wglobal_ptr = wglobal_scales.data_ptr<float>();
    run_overlapped(
      out_base, out_row_bytes, m_, /*is_unit=*/false, /*allow_compute_gctx=*/true,
      [&](size_t /*chunk_idx*/, int64_t row_offset, int chunk_rows, cudaStream_t stream) {
        ::cache_dit::fp4::launch_fp4_gemm_weight_only(
          x_base + row_offset * x_row_bytes, w_ptr, wscales_ptr, wglobal_ptr, nullptr,
          out_base + row_offset * out_row_bytes, chunk_rows, n_, k_, stream);
      });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void run_svdq_w8a8_rs(const at::Tensor& act_local, const at::Tensor& ascales_local,
                        const std::optional<at::Tensor>& lora_local, const at::Tensor& act_peer,
                        const at::Tensor& ascales_peer, const std::optional<at::Tensor>& lora_peer,
                        const at::Tensor& wgt, const at::Tensor& wscales,
                        const std::optional<at::Tensor>& lora_up, const at::Tensor& out) const {
    TORCH_CHECK(collective_ == kCollectiveReduceScatter && mode_ == kModeSvdqW8a8,
                "Expected an SVDQ W8A8 ReduceScatter plan");
    const int lora_rank = validate_svdq_wgt_and_lora_up(wgt, wscales, lora_up);
    const char* local_lora_base =
      validate_svdq_act_half(act_local, ascales_local, lora_local, svdq_local_pad_, lora_rank);
    const char* peer_lora_base =
      validate_svdq_act_half(act_peer, ascales_peer, lora_peer, svdq_peer_pad_, lora_rank);
    validate_svdq_output(out, svdq_local_pad_);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t lora_row_bytes = int64_t(lora_rank) * kBf16Bytes;
    const auto* local_act_base = static_cast<const char*>(act_local.data_ptr());
    const auto* peer_act_base = static_cast<const char*>(act_peer.data_ptr());
    const float* local_ascales_base = ascales_local.data_ptr<float>();
    const float* peer_ascales_base = ascales_peer.data_ptr<float>();
    const void* wgt_ptr = wgt.data_ptr();
    const float* w_scale_ptr = wscales.data_ptr<float>();
    const void* lora_up_ptr = lora_rank > 0 ? lora_up->data_ptr() : nullptr;
    auto* out_base = static_cast<char*>(out.data_ptr());

    run_reducescatter_overlapped(
      out_base, out_row_bytes, /*allow_compute_gctx=*/true, /*num_batches=*/1,
      int64_t(batch_size_) * m_local_, int64_t(batch_size_) * m_peer_,
      [&](bool is_peer, int /*b*/, int64_t row_off, int chunk_rows, char* dst_ptr,
          cudaStream_t stream) {
        const char* act_base = is_peer ? peer_act_base : local_act_base;
        const float* ascales_base = is_peer ? peer_ascales_base : local_ascales_base;
        const char* lora_base = is_peer ? peer_lora_base : local_lora_base;
        ::svdq::cute_kernels::launch_gemm_w8a8_rows(
          act_base + row_off * k_, wgt_ptr, dst_ptr, ascales_base + row_off, w_scale_ptr,
          lora_base ? lora_base + row_off * lora_row_bytes : nullptr, lora_up_ptr, nullptr,
          chunk_rows, n_, k_, lora_rank, stream);
      });
  }

  void run_svdq_w8a8_ag(const at::Tensor& x_local, const at::Tensor& wgt, const at::Tensor& wscales,
                        const at::Tensor& smooth, const std::optional<at::Tensor>& lora_down,
                        const std::optional<at::Tensor>& lora_up,
                        const std::optional<at::Tensor>& bias, const at::Tensor& out_local,
                        const at::Tensor& out_peer) const {
    TORCH_CHECK(collective_ == kCollectiveAllGather && mode_ == kModeSvdqW8a8,
                "Expected an SVDQ W8A8 AllGather plan");
    const int total_local_rows = batch_size_ * m_local_;
    TORCH_CHECK(x_local.sizes() == at::IntArrayRef({total_local_rows, k_}) &&
                  x_local.scalar_type() == at::kBFloat16,
                "Expected BF16 X_local[B*m_local,K]");
    const at::Tensor aligned_x = ensure_aligned_16(x_local);
    check_tensor_device_contig_aligned(aligned_x, aligned_x.numel() > 0);
    TORCH_CHECK(smooth.device() == workspace_->device && smooth.scalar_type() == at::kBFloat16 &&
                  smooth.is_contiguous() && smooth.numel() == k_,
                "Invalid SVDQ W8A8 smooth vector");
    const int lora_rank = validate_svdq_wgt_and_lora_up(wgt, wscales, lora_up);
    TORCH_CHECK(lora_down.has_value() == (lora_rank > 0),
                "lora_down and lora_up must be supplied together");
    if (lora_rank > 0) {
      TORCH_CHECK(lora_down->device() == workspace_->device &&
                    lora_down->scalar_type() == at::kBFloat16 && lora_down->is_contiguous() &&
                    lora_down->sizes() == at::IntArrayRef({lora_rank, k_}),
                  "Invalid SVDQ W8A8 lora_down tensor");
    }
    const void* bias_ptr = nullptr;
    if (bias.has_value()) {
      TORCH_CHECK(bias->device() == workspace_->device && bias->scalar_type() == at::kBFloat16 &&
                    bias->is_contiguous() && bias->numel() == n_,
                  "Invalid SVDQ W8A8 bias tensor");
      bias_ptr = bias->data_ptr();
    }

    const int m0 = (m_ + 1) / 2;
    const bool direct_out = (batch_size_ == 1 && (m0 % kSvdqW8a8RowAlign) == 0 &&
                             out_local.data_ptr() == out_peer.data_ptr());
    if (direct_out) {
      const int direct_rows = m0 + ceil_div_align(m_ - m0, kSvdqW8a8RowAlign);
      validate_svdq_output(out_local, direct_rows);
      TORCH_CHECK(out_peer.sizes() == at::IntArrayRef({direct_rows, n_}),
                  "Expected shared direct output tensor [m0 + pad(m1), N]");
    } else {
      validate_svdq_output(out_local, svdq_local_pad_);
      validate_svdq_output(out_peer, svdq_peer_pad_);
    }

    const c10::cuda::CUDAGuard guard(workspace_->device);
    int max_chunk_rows = total_local_rows;
    for (int chunk : ag_peer_chunks_) max_chunk_rows = std::max(max_chunk_rows, chunk);
    const int max_chunk_pad = ceil_div_align(max_chunk_rows, kSvdqW8a8RowAlign);
    const auto dev_opts = at::TensorOptions().device(workspace_->device);
    const auto bf16_opts = dev_opts.dtype(at::kBFloat16);
    at::Tensor qact_tmp = at::empty({max_chunk_pad, k_}, dev_opts.dtype(at::kFloat8_e4m3fn));
    at::Tensor ascales_tmp = at::empty({max_chunk_pad}, dev_opts.dtype(at::kFloat));
    at::Tensor lora_tmp =
      lora_rank > 0 ? at::empty({max_chunk_pad, lora_rank}, bf16_opts) : at::Tensor();

    const int64_t x_row_bytes = int64_t(k_) * kBf16Bytes;
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const void* wgt_ptr = wgt.data_ptr();
    const float* w_scale_ptr = wscales.data_ptr<float>();
    const void* lora_up_ptr = lora_rank > 0 ? lora_up->data_ptr() : nullptr;
    auto* out_local_base = static_cast<char*>(out_local.data_ptr()) +
                           (direct_out ? int64_t(local_row_offset_) * out_row_bytes : 0);
    auto* out_peer_base = static_cast<char*>(out_peer.data_ptr()) +
                          (direct_out ? int64_t(peer_row_offset_) * out_row_bytes : 0);

    // Transfer raw BF16 so each rank runs its own local (smooth, proj_down) SVDQ producer, while
    // overlapping 0-SM CE DMA behind full-width local quantize + GEMM with zero x_full copy.
    run_allgather_overlapped(
      static_cast<const char*>(aligned_x.data_ptr()), x_row_bytes, nullptr, 0, out_local_base,
      out_peer_base, out_row_bytes, /*num_batches=*/1, total_local_rows,
      /*out_batch_stride_rows=*/0,
      [&](const char* x_ptr, const char* /*sx_ptr*/, char* dst_ptr, int rows, cudaStream_t stream) {
        const int rows_pad = ceil_div_align(rows, kSvdqW8a8RowAlign);
        at::Tensor x_view = at::from_blob(const_cast<char*>(x_ptr), {rows, k_}, bf16_opts);
        at::Tensor qact_view = qact_tmp.narrow(0, 0, rows_pad);
        at::Tensor ascales_view = ascales_tmp.narrow(0, 0, rows_pad);
        std::optional<at::Tensor> lora_view =
          lora_rank > 0 ? std::make_optional(lora_tmp.narrow(0, 0, rows_pad)) : std::nullopt;
        ::cache_dit::svdq::quantize_w8a8(x_view, qact_view, ascales_view, lora_down, lora_view,
                                         smooth);
        ::svdq::cute_kernels::launch_gemm_w8a8_rows(
          qact_view.data_ptr(), wgt_ptr, dst_ptr, ascales_view.data_ptr<float>(), w_scale_ptr,
          lora_rank > 0 ? lora_view->data_ptr() : nullptr, lora_up_ptr, bias_ptr, rows_pad, n_, k_,
          lora_rank, stream);
      });
  }

 private:
  static void validate_row_cover(const std::vector<int>& rows, int total, int align) {
    int remaining = total;
    for (const int chunk : rows) {
      TORCH_CHECK(chunk > 0 && chunk <= remaining, "Invalid row plan");
      TORCH_CHECK(chunk % align == 0, "Row segment alignment mismatch");
      remaining -= chunk;
    }
    TORCH_CHECK(remaining == 0, "Row plan must cover total rows");
  }

  static void validate_nvfp4_row_cover(const std::vector<int>& rows, int total) {
    int remaining = total;
    for (size_t i = 0; i < rows.size(); ++i) {
      const int chunk = rows[i];
      TORCH_CHECK(chunk > 0 && chunk <= remaining, "Invalid NVFP4 row plan");
      TORCH_CHECK(i + 1 == rows.size() || chunk % 128 == 0,
                  "NVFP4 non-last row segments must be multiples of 128");
      remaining -= chunk;
    }
    TORCH_CHECK(remaining == 0, "NVFP4 row plan must cover total rows");
  }

  static at::Tensor ensure_aligned_16(const at::Tensor& tensor) {
    if (tensor.numel() == 0) return tensor;
    return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % kPackBytes == 0 ? tensor
                                                                            : tensor.clone();
  }

  void check_tensor_device_contig_aligned(const at::Tensor& tensor, bool check_align) const {
    TORCH_CHECK(
      tensor.device() == workspace_->device && tensor.is_contiguous() &&
        (!check_align || reinterpret_cast<uintptr_t>(tensor.data_ptr()) % kPackBytes == 0),
      "Expected aligned contiguous tensor on the plan device");
  }

  int validate_svdq_wgt_and_lora_up(const at::Tensor& wgt, const at::Tensor& wscales,
                                    const std::optional<at::Tensor>& lora_up) const {
    TORCH_CHECK(wgt.sizes() == at::IntArrayRef({n_, k_}) && wgt.scalar_type() == at::kFloat8_e4m3fn,
                "Invalid SVDQ W8A8 weight tensor");
    check_tensor_device_contig_aligned(wgt, true);
    TORCH_CHECK(wscales.device() == workspace_->device && wscales.scalar_type() == at::kFloat &&
                  wscales.is_contiguous() && wscales.numel() == n_,
                "Invalid SVDQ W8A8 weight scales");
    if (!lora_up.has_value()) return 0;
    const int lora_rank = static_cast<int>(lora_up->size(1));
    TORCH_CHECK(lora_rank == 32 || lora_rank == 64 || lora_rank == 128,
                "Unsupported SVDQ W8A8 LoRA rank");
    TORCH_CHECK(lora_up->device() == workspace_->device &&
                  lora_up->scalar_type() == at::kBFloat16 && lora_up->is_contiguous() &&
                  reinterpret_cast<uintptr_t>(lora_up->data_ptr()) % kPackBytes == 0 &&
                  lora_up->sizes() == at::IntArrayRef({n_, lora_rank}),
                "Invalid SVDQ W8A8 LoRA tensors");
    return lora_rank;
  }

  const char* validate_svdq_act_half(const at::Tensor& act, const at::Tensor& ascales,
                                     const std::optional<at::Tensor>& lora_act, int expected_rows,
                                     int lora_rank) const {
    TORCH_CHECK(act.sizes() == at::IntArrayRef({expected_rows, k_}) &&
                  act.scalar_type() == at::kFloat8_e4m3fn,
                "Invalid SVDQ W8A8 activation tensor");
    check_tensor_device_contig_aligned(act, act.numel() > 0);
    TORCH_CHECK(ascales.device() == workspace_->device && ascales.scalar_type() == at::kFloat &&
                  ascales.is_contiguous() && ascales.numel() == expected_rows,
                "Invalid SVDQ W8A8 activation scales");
    TORCH_CHECK(lora_act.has_value() == (lora_rank > 0),
                "lora_act and lora_up must be supplied together");
    if (lora_rank == 0) return nullptr;
    TORCH_CHECK(lora_act->device() == workspace_->device &&
                  lora_act->scalar_type() == at::kBFloat16 && lora_act->is_contiguous() &&
                  (lora_act->numel() == 0 ||
                   reinterpret_cast<uintptr_t>(lora_act->data_ptr()) % kPackBytes == 0) &&
                  lora_act->sizes() == at::IntArrayRef({expected_rows, lora_rank}),
                "Invalid SVDQ W8A8 LoRA tensors");
    return static_cast<const char*>(lora_act->data_ptr());
  }

  void validate_svdq_output(const at::Tensor& out, int expected_rows) const {
    TORCH_CHECK(
      out.sizes() == at::IntArrayRef({expected_rows, n_}) && out.scalar_type() == at::kBFloat16,
      "Invalid SVDQ W8A8 output tensor");
    check_tensor_device_contig_aligned(out, out.numel() > 0);
    if (out.numel() > 0) {
      for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);
    }
  }

  struct Bf16LaunchCtx {
    at::Tensor aligned_x;
    at::Tensor w_transposed;
    at::TensorOptions bf16_opts;
    cublasLtHandle_t lt_handle;
    bool use_lt;
    const char* x_base;
    const void* w_ptr;
    char* out_base;
    int64_t x_row_bytes;
    int64_t out_row_bytes;
  };

  Bf16LaunchCtx prepare_bf16_launch(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out,
                                    int64_t expected_in_rows, int64_t expected_out_rows,
                                    const char* shape_err) const {
    TORCH_CHECK(x.sizes() == at::IntArrayRef({expected_in_rows, k_}) &&
                  w.sizes() == at::IntArrayRef({n_, k_}) &&
                  out.sizes() == at::IntArrayRef({expected_out_rows, n_}),
                shape_err);
    at::Tensor aligned_x = ensure_aligned_16(x);
    check_bf16_operands(aligned_x, w, out);
    const bool use_lt = !bf16_lt_by_m_.empty();
    return Bf16LaunchCtx{
      aligned_x,
      use_lt ? at::Tensor() : w.t(),
      at::TensorOptions().device(workspace_->device).dtype(at::kBFloat16),
      use_lt ? at::cuda::getCurrentCUDABlasLtHandle() : nullptr,
      use_lt,
      static_cast<const char*>(aligned_x.data_ptr()),
      w.data_ptr(),
      static_cast<char*>(out.data_ptr()),
      int64_t(k_) * kBf16Bytes,
      int64_t(n_) * kBf16Bytes,
    };
  }

  at::Tensor prepare_fp8_operands(const at::Tensor& a, const at::Tensor& b, const at::Tensor& out,
                                  int64_t expected_in_rows, int64_t expected_out_rows,
                                  at::ScalarType out_dtype, const char* shape_err) const {
    TORCH_CHECK(a.sizes() == at::IntArrayRef({expected_in_rows, k_}) &&
                  b.sizes() == at::IntArrayRef({n_, k_}) &&
                  out.sizes() == at::IntArrayRef({expected_out_rows, n_}),
                shape_err);
    TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn &&
                  out.scalar_type() == out_dtype,
                "Invalid FP8 operand dtypes");
    const at::Tensor aligned_a = ensure_aligned_16(a);
    check_tensor_device_contig_aligned(aligned_a, aligned_a.numel() > 0);
    check_tensor_device_contig_aligned(b, true);
    check_tensor_device_contig_aligned(out, out.numel() > 0);
    if (out.numel() > 0) {
      for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);
    }
    return aligned_a;
  }

  void check_bf16_operands(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) const {
    for (const at::Tensor* tensor : {&x, &w, &out}) {
      TORCH_CHECK(tensor->device() == workspace_->device &&
                    tensor->scalar_type() == at::kBFloat16 && tensor->is_contiguous() &&
                    (tensor->numel() == 0 ||
                     reinterpret_cast<uintptr_t>(tensor->data_ptr()) % kPackBytes == 0),
                  "Expected aligned contiguous BF16 tensors");
    }
    if (out.numel() > 0) {
      for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);
    }
  }

  void check_fp8_scales(const at::Tensor& a_scale, const at::Tensor& w_scale,
                        int64_t a_rows) const {
    for (const at::Tensor* scale : {&a_scale, &w_scale}) {
      TORCH_CHECK(scale->device() == workspace_->device && scale->scalar_type() == at::kFloat &&
                    scale->is_contiguous(),
                  "Expected contiguous FP32 scales on the plan device");
    }
    if (mode_ == native_fp8::kPerBlock) {
      TORCH_CHECK(a_scale.sizes() == at::IntArrayRef({a_rows, k_ / 128}) &&
                    w_scale.sizes() == at::IntArrayRef({n_ / 128, k_ / 128}),
                  "Invalid block scale tables");
    } else if (mode_ == native_fp8::kPerRow) {
      TORCH_CHECK(a_scale.sizes() == at::IntArrayRef({a_rows}) &&
                    w_scale.sizes() == at::IntArrayRef({n_}) &&
                    reinterpret_cast<uintptr_t>(w_scale.data_ptr()) % kPackBytes == 0,
                  "Invalid per-row scale vectors");
    } else {
      TORCH_CHECK(a_scale.numel() == 1 && w_scale.numel() == 1, "Expected one scale per tensor");
    }
  }

  void init_bf16_lt_cache(const std::vector<int>& heights) {
    // Use cached splitK=1 cuBLASLt on DiT projection shapes; small or odd-K shapes fall back to
    // at::mm_out. TP8 lowers the K floor so narrow shards like K_local=384 also use Compute GC.
    const int min_k = workspace_->use_ce_tp8() ? 128 : 512;
    if (mode_ != kModeBf16 || k_ < min_k || n_ < 128 || (k_ % 8) != 0) return;
    std::set<int> unique_heights;
    for (const int h : heights) {
      if (h > 0) unique_heights.insert(h);
    }
    bf16_lt_by_m_.reserve(unique_heights.size());
    for (const int h : unique_heights) {
      Bf16LtGemm gemm;
      // TP8 builds Plans lazily inside forward passes while earlier layers' CE/MemOp work may still
      // be in flight; heuristic-only selection avoids cudaEventSynchronize-based algo tuning there.
      if (!gemm.init(workspace_->device.index(), h, n_, k_, /*tune=*/!workspace_->use_ce_tp8())) {
        bf16_lt_by_m_.clear();
        return;
      }
      bf16_lt_by_m_.emplace_back(h, std::move(gemm));
    }
  }

  const Bf16LtGemm* find_bf16_lt(int rows) const {
    for (const auto& entry : bf16_lt_by_m_) {
      if (entry.first == rows) return &entry.second;
    }
    TORCH_CHECK(false, "Missing cached Bf16LtGemm for chunk height ", rows);
  }

  void launch_fp8_scaled_chunk(const char* a_ptr, const void* b_ptr, const float* a_scale_ptr,
                               const float* w_scale_ptr, char* out_ptr, int chunk_rows,
                               cudaStream_t stream, int max_sm_count) const {
    if (mode_ == native_fp8::kPerRow) {
      native_fp8::launch_fp8_gemm_per_row(a_ptr, b_ptr, a_scale_ptr, w_scale_ptr, nullptr, out_ptr,
                                          chunk_rows, n_, k_, stream, max_sm_count);
    } else if (mode_ == native_fp8::kPerTensor) {
      native_fp8::launch_fp8_gemm_per_tensor(a_ptr, b_ptr, a_scale_ptr, w_scale_ptr, nullptr,
                                             out_ptr, chunk_rows, n_, k_, stream, max_sm_count);
    } else {
      native_fp8::launch_fp8_gemm_per_block(a_ptr, b_ptr, a_scale_ptr, w_scale_ptr, nullptr,
                                            out_ptr, chunk_rows, n_, k_, k_ / 128, stream,
                                            max_sm_count);
    }
  }

  int count_tp2_sub_chunks(int64_t row_bytes, int limit_rows) const {
    const int64_t slot_cap = tp2_ce_slot_cap(workspace_->ipc.capacity);
    int total = 0;
    int64_t row_offset = 0;
    for (const int chunk_rows : rows_) {
      if (row_offset >= limit_rows) break;
      const int64_t valid_bytes =
        std::min<int64_t>(chunk_rows, limit_rows - row_offset) * row_bytes;
      total += static_cast<int>((valid_bytes + slot_cap - 1) / slot_cap);
      row_offset += chunk_rows;
    }
    return total;
  }

  static void reduce_span_flashinfer(char* dst, int64_t bytes, bool is_unit, const IpcGroup& ipc,
                                     cudaStream_t comm_stream, FallbackCommSyncGuard& sync) {
    TORCH_CHECK(ipc.has_flashinfer_arena,
                "FlashInfer fallback requires a dual-arena PCIe workspace");
    for (int64_t byte_offset = 0; byte_offset < bytes; byte_offset += ipc.capacity) {
      const int slice_bytes =
        static_cast<int>(std::min<int64_t>(bytes - byte_offset, ipc.capacity));
      const cudaError_t status =
        is_unit ? reduce_e4m3_chunk(dst + byte_offset, slice_bytes, ipc, comm_stream)
                : reduce_bf16_chunk(reinterpret_cast<__nv_bfloat16*>(dst + byte_offset),
                                    slice_bytes, ipc, comm_stream);
      C10_CUDA_CHECK(status);
      sync.active = true;
    }
  }

  // TP2 interleaved-ring GEMM + ReduceScatter overlap driver (deadlock-free for arbitrary K > 3).
  template <class LaunchChunk>
  void run_reducescatter_overlapped(char* out_base, int64_t row_bytes, bool allow_compute_gctx,
                                    int num_batches, int64_t valid_local_rows,
                                    int64_t valid_peer_rows, LaunchChunk&& launch_chunk) const {
    const auto& ipc = workspace_->ipc;
    const auto& streams = workspace_->ce_streams;
    const auto caller_stream = at::cuda::getCurrentCUDAStream();
    const size_t k_peer = peer_rows_.size();
    const size_t k_local = rows_.size();
    const size_t steps = std::max(k_peer, k_local);
    const bool has_bg_reduce = (k_local > 1);

    for (int b = 0; b < num_batches; ++b) {
      char* batch_out_base = out_base + int64_t(b) * valid_local_rows * row_bytes;
      cudaStream_t exec_compute = nullptr;
      C10_CUDA_CHECK(
        ce_tp2_begin(streams, caller_stream, has_bg_reduce, allow_compute_gctx, exec_compute));

      int64_t peer_row_off = 0;
      int64_t local_row_off = 0;
      if (k_peer > 0) {
        const int p0_rows = peer_rows_[0];
        const int64_t send_bytes =
          std::min<int64_t>(p0_rows, valid_peer_rows - peer_row_off) * row_bytes;
        char* scratch0 = workspace_->rs_send_scratch_ptr(0);
        launch_chunk(/*is_peer=*/true, b, peer_row_off, p0_rows, scratch0, exec_compute);
        C10_CUDA_CHECK(ce_tp2_rs_send_span(scratch0, send_bytes, /*send_slot=*/0, /*buf_idx=*/0,
                                           ipc, streams, exec_compute));
        peer_row_off += p0_rows;
      }

      for (size_t c = 0; c < steps; ++c) {
        const size_t p = c + 1;
        if (p < k_peer) {
          const int buf_idx = static_cast<int>(p & 1);
          const int send_slot = static_cast<int>(p % kTp2CeSlots);
          const int p_rows = peer_rows_[p];
          const int64_t send_bytes =
            std::min<int64_t>(p_rows, valid_peer_rows - peer_row_off) * row_bytes;
          char* scratch = workspace_->rs_send_scratch_ptr(buf_idx);
          if (p >= 2) {
            C10_CUDA_CHECK(
              cudaStreamWaitEvent(exec_compute, streams.send_buf_free_event[buf_idx], 0));
          }
          launch_chunk(/*is_peer=*/true, b, peer_row_off, p_rows, scratch, exec_compute);
          C10_CUDA_CHECK(ce_tp2_rs_send_span(scratch, send_bytes, send_slot, buf_idx, ipc, streams,
                                             exec_compute));
          peer_row_off += p_rows;
        }
        if (c < k_local) {
          const int recv_slot = static_cast<int>(c % kTp2CeSlots);
          const int l_rows = rows_[c];
          const int64_t reduce_bytes =
            std::min<int64_t>(l_rows, valid_local_rows - local_row_off) * row_bytes;
          char* dst_local = batch_out_base + local_row_off * row_bytes;
          launch_chunk(/*is_peer=*/false, b, local_row_off, l_rows, dst_local, exec_compute);
          C10_CUDA_CHECK(ce_tp2_rs_reduce_span(dst_local, reduce_bytes, recv_slot,
                                               /*is_last_local=*/c + 1 == k_local,
                                               /*has_prev_bg=*/c > 0, ipc, streams, exec_compute));
          local_row_off += l_rows;
        }
      }

      C10_CUDA_CHECK(ce_tp2_finish(streams, caller_stream, exec_compute));
    }
  }

  // TP2 0-SM CE-DMA AllGather + full-width direct-read GEMM overlap driver.
  template <class LaunchGemm>
  void run_allgather_overlapped(const char* x_local_base, int64_t x_row_bytes,
                                const char* sx_local_base, int64_t sx_row_bytes,
                                char* out_local_base, char* out_peer_base, int64_t out_row_bytes,
                                int num_batches, int local_rows, int64_t out_batch_stride_rows,
                                LaunchGemm&& launch_gemm) const {
    const auto& ipc = workspace_->ipc;
    const auto& streams = workspace_->ce_streams;
    const auto caller_stream = at::cuda::getCurrentCUDAStream();
    const int64_t slot_cap = tp2_ce_slot_cap(ipc.capacity);
    char* local_data_base = ce_data_base(ipc.slabs[ipc.rank], ipc);

    for (int b = 0; b < num_batches; ++b) {
      const char* x_batch = x_local_base + int64_t(b) * local_rows * x_row_bytes;
      const char* sx_batch =
        sx_local_base ? sx_local_base + int64_t(b) * local_rows * sx_row_bytes : nullptr;
      char* out_local_batch = out_local_base + int64_t(b) * out_batch_stride_rows * out_row_bytes;
      char* out_peer_batch = out_peer_base + int64_t(b) * out_batch_stride_rows * out_row_bytes;

      C10_CUDA_CHECK(ce_tp2_ag_push_local(
        x_batch, x_row_bytes, sx_batch, sx_row_bytes, ag_local_chunks_.data(),
        static_cast<int>(ag_local_chunks_.size()), ag_full_region_, ipc, streams, caller_stream));

      if (local_rows > 0) {
        launch_gemm(x_batch, sx_batch, out_local_batch, local_rows, caller_stream);
      }

      int64_t peer_off = 0;
      for (size_t c = 0; c < ag_peer_chunks_.size(); ++c) {
        const int rows = ag_peer_chunks_[c];
        const int slot = static_cast<int>(c % kTp2CeSlots);
        const int64_t x_bytes = int64_t(rows) * x_row_bytes;
        char* local_slot =
          local_data_base + static_cast<size_t>(slot) * static_cast<size_t>(slot_cap);
        const char* slot_sx = sx_row_bytes > 0 ? (local_slot + x_bytes) : nullptr;

        C10_CUDA_CHECK(ce_tp2_ag_wait_slot(slot, ipc, caller_stream));
        launch_gemm(local_slot, slot_sx, out_peer_batch + peer_off * out_row_bytes, rows,
                    caller_stream);
        C10_CUDA_CHECK(ce_tp2_ag_release_slot(slot, ag_full_region_, ipc, caller_stream));
        peer_off += rows;
      }

      C10_CUDA_CHECK(ce_tp2_ag_finish(streams, caller_stream));
    }
  }

  // Unified row-chunk GEMM + AllReduce overlap driver shared across FP8, BF16, and SVDQ W8A8.
  template <class LaunchChunk>
  void run_overlapped(char* out_base, int64_t row_bytes, int limit_rows, bool is_unit,
                      bool allow_compute_gctx, LaunchChunk&& launch_chunk) const {
    const auto& ipc = workspace_->ipc;
    const auto caller_stream = at::cuda::getCurrentCUDAStream();

    if (!is_unit && workspace_->use_ce_tp8()) {
      const auto& streams = workspace_->ce_streams;
      cudaStream_t exec_compute = (allow_compute_gctx && streams.compute_stream != nullptr)
                                    ? streams.compute_stream
                                    : caller_stream;
      C10_CUDA_CHECK(ce_tp8_begin(streams, caller_stream, exec_compute));
      int64_t row_offset = 0;
      for (size_t chunk_idx = 0; chunk_idx < rows_.size(); ++chunk_idx) {
        if (row_offset >= limit_rows) break;
        const int chunk_rows = rows_[chunk_idx];
        launch_chunk(chunk_idx, row_offset, chunk_rows, exec_compute);
        C10_CUDA_CHECK(cudaEventRecord(workspace_->tp4_gemm_events[chunk_idx], exec_compute));
        const int64_t valid_rows = std::min<int64_t>(chunk_rows, limit_rows - row_offset);
        C10_CUDA_CHECK(ce_tp8_chunk(
          out_base + row_offset * row_bytes, valid_rows * row_bytes, static_cast<int>(chunk_idx),
          ipc, streams, workspace_->tp4_gemm_events.data(), workspace_->tp8_sum4_events.data(),
          workspace_->tp8_cross_sent_events.data(), workspace_->tp8_ag_ready_events.data()));
        row_offset += chunk_rows;
      }
      C10_CUDA_CHECK(ce_tp8_finish(streams, caller_stream, exec_compute));
      return;
    }

    if (!is_unit && workspace_->use_ce_tp2()) {
      const auto& streams = workspace_->ce_streams;
      const int total_sub_chunks = count_tp2_sub_chunks(row_bytes, limit_rows);
      cudaStream_t exec_compute = nullptr;
      C10_CUDA_CHECK(ce_tp2_begin(streams, caller_stream, /*has_bg_reduce=*/total_sub_chunks > 1,
                                  allow_compute_gctx, exec_compute));
      int sub_chunk_idx = 0;
      int64_t row_offset = 0;
      for (size_t chunk_idx = 0; chunk_idx < rows_.size(); ++chunk_idx) {
        if (row_offset >= limit_rows) break;
        const int chunk_rows = rows_[chunk_idx];
        launch_chunk(chunk_idx, row_offset, chunk_rows, exec_compute);
        const int64_t valid_bytes =
          std::min<int64_t>(chunk_rows, limit_rows - row_offset) * row_bytes;
        C10_CUDA_CHECK(ce_tp2_submit_span(out_base + row_offset * row_bytes, valid_bytes,
                                          sub_chunk_idx, total_sub_chunks, ipc, streams,
                                          exec_compute, /*wait_gemm=*/true));
        row_offset += chunk_rows;
      }
      C10_CUDA_CHECK(ce_tp2_finish(streams, caller_stream, exec_compute));
      return;
    }

    if (!is_unit && workspace_->use_ce_tp4()) {
      const auto& streams = workspace_->ce_streams;
      C10_CUDA_CHECK(cudaEventRecord(streams.entry_event, caller_stream));
      std::vector<Tp4SpanDesc> spans;
      spans.reserve(rows_.size());
      int64_t row_offset = 0;
      for (size_t chunk_idx = 0; chunk_idx < rows_.size(); ++chunk_idx) {
        if (row_offset >= limit_rows) break;
        const int chunk_rows = rows_[chunk_idx];
        launch_chunk(chunk_idx, row_offset, chunk_rows, caller_stream);
        const int64_t valid_bytes =
          std::min<int64_t>(chunk_rows, limit_rows - row_offset) * row_bytes;
        cudaEvent_t ready_event = workspace_->tp4_gemm_events[chunk_idx];
        C10_CUDA_CHECK(cudaEventRecord(ready_event, caller_stream));
        spans.push_back({out_base + row_offset * row_bytes, valid_bytes, ready_event});
        row_offset += chunk_rows;
      }
      C10_CUDA_CHECK(ce_tp4_reduce_spans(spans.data(), static_cast<int>(spans.size()), ipc, streams,
                                         caller_stream, streams.entry_event));
      return;
    }

    // FlashInfer SM-push fallback (unit-scale E4M3, TP8, or environments without Stream-MemOp).
    const auto comm_stream = workspace_->fallback_comm_stream;
    auto& ready_event = workspace_->fallback_ready_event;
    FallbackCommSyncGuard sync{ready_event, caller_stream, comm_stream};
    int64_t row_offset = 0;
    for (size_t chunk_idx = 0; chunk_idx < rows_.size(); ++chunk_idx) {
      if (row_offset >= limit_rows) break;
      const int chunk_rows = rows_[chunk_idx];
      launch_chunk(chunk_idx, row_offset, chunk_rows, caller_stream);
      const int64_t valid_bytes =
        std::min<int64_t>(chunk_rows, limit_rows - row_offset) * row_bytes;
      ready_event.record(caller_stream);
      ready_event.block(comm_stream);
      reduce_span_flashinfer(out_base + row_offset * row_bytes, valid_bytes, is_unit, ipc,
                             comm_stream, sync);
      row_offset += chunk_rows;
    }
    sync.finish();
  }

  void run_fp8_rows(const at::Tensor& a, const at::Tensor& b, const at::Tensor& out,
                    const float* a_scale_ptr, const float* w_scale_ptr) const {
    const bool is_unit = mode_ == kModeUnitE4m3;
    const at::Tensor aligned_a =
      prepare_fp8_operands(a, b, out, m_, m_, is_unit ? at::kFloat8_e4m3fn : at::kBFloat16,
                           "Expected A[M,K], W[N,K], D[M,N]");

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t out_row_bytes = int64_t(n_) * (is_unit ? kE4m3Bytes : kBf16Bytes);
    const int num_k_blocks = k_ / 128;
    const auto* a_base = static_cast<const char*>(aligned_a.data_ptr());
    auto* out_base = static_cast<char*>(out.data_ptr());
    const void* b_ptr = b.data_ptr();
    const int compute_sm_limit = workspace_->compute_sms();

    run_overlapped(
      out_base, out_row_bytes, m_, is_unit, /*allow_compute_gctx=*/!is_unit,
      [&](size_t /*chunk_idx*/, int64_t row_offset, int chunk_rows, cudaStream_t stream) {
        const char* input = a_base + row_offset * k_;
        char* dst = out_base + row_offset * out_row_bytes;
        if (is_unit) {
          launch_unit_e4m3_gemm_rows(chunk_rows, n_, k_, input, b_ptr, dst,
                                     workspace_->device.index(), workspace_->device_sm_count,
                                     stream);
          return;
        }
        const float* seg_a_scale =
          mode_ == native_fp8::kPerRow
            ? (a_scale_ptr + row_offset)
            : (mode_ == native_fp8::kPerBlock ? (a_scale_ptr + row_offset * num_k_blocks)
                                              : a_scale_ptr);
        launch_fp8_scaled_chunk(input, b_ptr, seg_a_scale, w_scale_ptr, dst, chunk_rows, stream,
                                compute_sm_limit);
      });
  }

  void launch_bf16_chunk(const void* x_ptr, const void* w_ptr, void* dst_ptr, int rows, bool use_lt,
                         cublasLtHandle_t lt_handle, const at::Tensor& w_transposed,
                         const at::TensorOptions& bf16_opts, cudaStream_t stream) const {
    if (use_lt) {
      find_bf16_lt(rows)->run(lt_handle, x_ptr, w_ptr, dst_ptr, stream);
      return;
    }
    auto src_tensor = at::from_blob(const_cast<void*>(x_ptr), {rows, k_}, bf16_opts);
    auto dst_tensor = at::from_blob(dst_ptr, {rows, n_}, bf16_opts);
    const c10::cuda::CUDAStreamGuard stream_guard(
      c10::cuda::getStreamFromExternal(stream, workspace_->device.index()));
    at::mm_out(dst_tensor, src_tensor, w_transposed);
  }

  std::shared_ptr<PcieWorkspace> workspace_;
  int m_;
  int n_;
  int k_;
  std::vector<int> rows_;
  std::vector<int> peer_rows_;
  int mode_;
  int collective_;
  int batch_size_;
  int m_local_ = 0;
  int m_peer_ = 0;
  int svdq_local_pad_ = 0;
  int svdq_peer_pad_ = 0;
  int local_row_offset_ = 0;
  int peer_row_offset_ = 0;
  std::vector<int> ag_local_chunks_;
  std::vector<int> ag_peer_chunks_;
  bool ag_full_region_ = false;
  at::Tensor ag_qdata_scratch_;
  at::Tensor ag_sx_scratch_;
  at::Tensor ag_gx_scratch_;
  std::vector<std::pair<int, Bf16LtGemm>> bf16_lt_by_m_;
};

}  // namespace

// =================================================================================================
// Pybind11 Registration
// =================================================================================================

void register_gc_tp_ops(pybind11::module_& ops) {
  pybind11::class_<PcieWorkspace, std::shared_ptr<PcieWorkspace>>(ops, "gc_tp_pcie_workspace")
    .def(pybind11::init<std::vector<at::Tensor>, int, bool>(), pybind11::arg("mappings"),
         pybind11::arg("rank"), pybind11::arg("include_flashinfer") = true)
    .def("reduce_", &PcieWorkspace::reduce_)
    .def("ensure_rs_send_scratch", &PcieWorkspace::ensure_rs_send_scratch);
  pybind11::class_<Plan>(ops, "gc_tp_fp8_plan")
    .def(pybind11::init<std::shared_ptr<PcieWorkspace>, int, int, int, std::vector<int>, int, int,
                        int, std::vector<int>>(),
         pybind11::arg("workspace"), pybind11::arg("m"), pybind11::arg("n"), pybind11::arg("k"),
         pybind11::arg("rows"), pybind11::arg("mode"),
         pybind11::arg("collective") = kCollectiveAllReduce, pybind11::arg("batch_size") = 1,
         pybind11::arg("peer_rows") = std::vector<int>{})
    .def_static("workspace_bytes", &workspace_bytes, pybind11::arg("whole_bytes"),
                pybind11::arg("world_size"), pybind11::arg("include_flashinfer") = true)
    .def_static("max_workspace_capacity_bytes", &max_workspace_capacity_bytes)
    .def_static("tp8_slot_bytes", &Plan::tp8_slot_bytes, pybind11::arg("capacity"))
    .def_static("memop_available", &Plan::memop_available)
    .def_static("ag_row_pack_bytes", &Plan::ag_row_pack_bytes)
    .def("run", &Plan::run)
    .def("run_scaled", &Plan::run_scaled)
    .def("run_bf16", &Plan::run_bf16)
    .def("run_nvfp4", &Plan::run_nvfp4)
    .def("run_fp8_weight_only", &Plan::run_fp8_weight_only)
    .def("run_nvfp4_weight_only", &Plan::run_nvfp4_weight_only)
    .def(
      "run_nvfp4_rs",
      [](const Plan& self, const at::Tensor& qx_local, const at::Tensor& sx_local,
         const at::Tensor& gx_local, const at::Tensor& qx_peer, const at::Tensor& sx_peer,
         const at::Tensor& gx_peer, const at::Tensor& w, const at::Tensor& wscales,
         const at::Tensor& wglobal_scales, const at::Tensor& out, int /*global_m*/,
         int /*batch_size*/) {
        self.run_nvfp4_rs(qx_local, sx_local, gx_local, qx_peer, sx_peer, gx_peer, w, wscales,
                          wglobal_scales, out);
      },
      pybind11::arg("qx_local"), pybind11::arg("sx_local"), pybind11::arg("gx_local"),
      pybind11::arg("qx_peer"), pybind11::arg("sx_peer"), pybind11::arg("gx_peer"),
      pybind11::arg("w"), pybind11::arg("wscales"), pybind11::arg("wglobal_scales"),
      pybind11::arg("out"), pybind11::arg("global_m") = 0, pybind11::arg("batch_size") = 1)
    .def(
      "run_nvfp4_ag",
      [](const Plan& self, const at::Tensor& x_local, const at::Tensor& w,
         const at::Tensor& wscales, const at::Tensor& wglobal_scales,
         const std::optional<at::Tensor>& bias, const at::Tensor& out, int /*global_m*/,
         int /*batch_size*/) { self.run_nvfp4_ag(x_local, w, wscales, wglobal_scales, bias, out); },
      pybind11::arg("x_local"), pybind11::arg("w"), pybind11::arg("wscales"),
      pybind11::arg("wglobal_scales"), pybind11::arg("bias"), pybind11::arg("out"),
      pybind11::arg("global_m") = 0, pybind11::arg("batch_size") = 1)
    .def("run_svdq_w8a8", &Plan::run_svdq_w8a8)
    .def(
      "run_scaled_rs",
      [](const Plan& self, const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
         const at::Tensor& w_scale, const at::Tensor& out,
         int /*batch_size*/) { self.run_scaled_rs(a, b, a_scale, w_scale, out); },
      pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("a_scale"), pybind11::arg("w_scale"),
      pybind11::arg("out"), pybind11::arg("batch_size") = 1)
    .def(
      "run_bf16_rs",
      [](const Plan& self, const at::Tensor& x, const at::Tensor& w, const at::Tensor& out,
         int /*batch_size*/) { self.run_bf16_rs(x, w, out); },
      pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("out"), pybind11::arg("batch_size") = 1)
    .def(
      "run_scaled_ag",
      [](const Plan& self, const at::Tensor& a_local, const at::Tensor& b,
         const at::Tensor& a_scale_local, const at::Tensor& w_scale, const at::Tensor& out,
         int /*global_m*/,
         int /*batch_size*/) { self.run_scaled_ag(a_local, b, a_scale_local, w_scale, out); },
      pybind11::arg("a_local"), pybind11::arg("b"), pybind11::arg("a_scale_local"),
      pybind11::arg("w_scale"), pybind11::arg("out"), pybind11::arg("global_m") = 0,
      pybind11::arg("batch_size") = 1)
    .def(
      "run_bf16_ag",
      [](const Plan& self, const at::Tensor& x_local, const at::Tensor& w, const at::Tensor& out,
         int /*global_m*/, int /*batch_size*/) { self.run_bf16_ag(x_local, w, out); },
      pybind11::arg("x_local"), pybind11::arg("w"), pybind11::arg("out"),
      pybind11::arg("global_m") = 0, pybind11::arg("batch_size") = 1)
    .def(
      "run_svdq_w8a8_rs",
      [](const Plan& self, const at::Tensor& act_local, const at::Tensor& ascales_local,
         const std::optional<at::Tensor>& lora_local, const at::Tensor& act_peer,
         const at::Tensor& ascales_peer, const std::optional<at::Tensor>& lora_peer,
         const at::Tensor& wgt, const at::Tensor& wscales, const std::optional<at::Tensor>& lora_up,
         const at::Tensor& out, int /*global_m*/, int /*batch_size*/) {
        self.run_svdq_w8a8_rs(act_local, ascales_local, lora_local, act_peer, ascales_peer,
                              lora_peer, wgt, wscales, lora_up, out);
      },
      pybind11::arg("act_local"), pybind11::arg("ascales_local"), pybind11::arg("lora_local"),
      pybind11::arg("act_peer"), pybind11::arg("ascales_peer"), pybind11::arg("lora_peer"),
      pybind11::arg("wgt"), pybind11::arg("wscales"), pybind11::arg("lora_up"),
      pybind11::arg("out"), pybind11::arg("global_m") = 0, pybind11::arg("batch_size") = 1)
    .def(
      "run_svdq_w8a8_ag",
      [](const Plan& self, const at::Tensor& x_local, const at::Tensor& wgt,
         const at::Tensor& wscales, const at::Tensor& smooth,
         const std::optional<at::Tensor>& lora_down, const std::optional<at::Tensor>& lora_up,
         const std::optional<at::Tensor>& bias, const at::Tensor& out_local,
         const at::Tensor& out_peer, int /*global_m*/, int /*batch_size*/) {
        self.run_svdq_w8a8_ag(x_local, wgt, wscales, smooth, lora_down, lora_up, bias, out_local,
                              out_peer);
      },
      pybind11::arg("x_local"), pybind11::arg("wgt"), pybind11::arg("wscales"),
      pybind11::arg("smooth"), pybind11::arg("lora_down"), pybind11::arg("lora_up"),
      pybind11::arg("bias"), pybind11::arg("out_local"), pybind11::arg("out_peer"),
      pybind11::arg("global_m") = 0, pybind11::arg("batch_size") = 1);
}

}  // namespace cache_dit::gc_tp
