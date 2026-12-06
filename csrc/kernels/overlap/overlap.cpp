#include "comm_common.h"
#include "gemm_bf16_lt.h"
#include "green_ctx.h"
#include "overlap.h"

#include "fp8/fp8.h"
#include "fp8/gemm.h"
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

namespace cache_dit::overlap {
namespace {

namespace native_fp8 = ::cache_dit::fp8;

constexpr int kModeUnitE4m3 = -1;
constexpr int kModeBf16 = 3;
constexpr int kModeSvdqW8a8 = 4;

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

int64_t workspace_bytes(int64_t whole_bytes, int world_size) {
  TORCH_CHECK(whole_bytes > 0 && whole_bytes % kPackBytes == 0, "Expected complete 16-byte packs");
  TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8, "Expected a TP2/4/8 group");
  return kHeaderBytes + 2 * world_size * std::min<int64_t>(whole_bytes, kMaxWorkspaceCapacityBytes);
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
  PcieWorkspace(std::vector<at::Tensor> mappings, int rank)
      : slabs(std::move(mappings)),
        device(checked_cuda_device(slabs, rank)),
        fallback_comm_stream(c10::cuda::getStreamFromPool(true, device.index())) {
    const int world_size = static_cast<int>(slabs.size());
    const auto* props = at::cuda::getDeviceProperties(device.index());
    TORCH_CHECK(props->major == 12 && props->minor == 0, "PCIe overlap requires SM120");
    device_sm_count = props->multiProcessorCount;

    const int64_t scratch_bytes = slabs[rank].numel() - kHeaderBytes;
    TORCH_CHECK(scratch_bytes > 0 && scratch_bytes % (2 * world_size * kPackBytes) == 0 &&
                  scratch_bytes / (2 * world_size) <= INT_MAX,
                "Invalid IPC slab capacity");
    ipc = {rank, world_size, static_cast<int>(scratch_bytes / (2 * world_size)), {}};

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
  }

  ~PcieWorkspace() noexcept {
    try {
      const c10::cuda::CUDAGuard guard(device);
      const bool gc_owned = gc_pair.active();
      // Retire Green Contexts before destroying any streams or events they used.
      gc_pair.destroy();
      for (cudaEvent_t ev : tp4_gemm_events) {
        if (ev) cudaEventDestroy(ev);
      }
      tp4_gemm_events.clear();
      for (cudaEvent_t ev :
           {ce_streams.entry_event, ce_streams.gemm_done_event, ce_streams.comm_done_event,
            ce_streams.ce_done_event, ce_streams.barrier_ce_event, ce_streams.barrier_comm_event,
            ce_streams.barrier_done_event}) {
        if (ev) cudaEventDestroy(ev);
      }
      if (ce_streams.ce_stream) cudaStreamDestroy(ce_streams.ce_stream);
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

  void ensure_tp4_events(size_t count) const {
    if (tp4_gemm_events.size() >= count) return;
    const c10::cuda::CUDAGuard guard(device);
    while (tp4_gemm_events.size() < count) {
      cudaEvent_t ev = nullptr;
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
      tp4_gemm_events.push_back(ev);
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

 private:
  void init_ce_streams() {
    if (ipc.size != 2 && ipc.size != 4) return;
    const bool is_tp4 = (ipc.size == 4);
    if (!is_tp4 && !cuda_driver_api().memop_available) return;

    int low_priority = 0;
    int high_priority = 0;
    C10_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_priority, &high_priority));
    C10_CUDA_CHECK(
      cudaStreamCreateWithPriority(&ce_streams.ce_stream, cudaStreamNonBlocking, high_priority));

    if (gc_pair.init(device.index(), kCommCtas, high_priority, is_tp4)) {
      ce_streams.comm_stream = gc_pair.comm_stream();
      ce_streams.compute_stream = gc_pair.compute_stream();
      ce_streams.barrier_stream = gc_pair.barrier_stream();
      ce_streams.comm_reduce_ctas = std::max(1, std::min(16, gc_pair.comm_sms() * 2));
    } else {
      C10_CUDA_CHECK(cudaStreamCreateWithPriority(&ce_streams.comm_stream, cudaStreamNonBlocking,
                                                  high_priority));
      if (is_tp4) {
        C10_CUDA_CHECK(cudaStreamCreateWithPriority(&ce_streams.barrier_stream,
                                                    cudaStreamNonBlocking, high_priority));
      }
      ce_streams.comm_reduce_ctas = kCommCtas * 2;
    }

    for (cudaEvent_t* ev : {&ce_streams.entry_event, &ce_streams.gemm_done_event,
                            &ce_streams.comm_done_event, &ce_streams.ce_done_event}) {
      C10_CUDA_CHECK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
    }
    if (is_tp4) {
      for (cudaEvent_t* ev : {&ce_streams.barrier_ce_event, &ce_streams.barrier_comm_event,
                              &ce_streams.barrier_done_event}) {
        C10_CUDA_CHECK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
      }
    }
  }
};

// =================================================================================================
// Row-Segmented GEMM + AllReduce Overlap Plan
// =================================================================================================

class Plan {
 public:
  Plan(std::shared_ptr<PcieWorkspace> workspace, int m, int n, int k, std::vector<int> rows,
       int mode)
      : workspace_(std::move(workspace)), m_(m), n_(n), k_(k), rows_(std::move(rows)), mode_(mode) {
    TORCH_CHECK(workspace_ != nullptr, "Expected a valid PCIe workspace");
    TORCH_CHECK(mode >= kModeUnitE4m3 && mode <= kModeSvdqW8a8, "Invalid overlap mode");
    const int k_align =
      mode == kModeBf16 ? 1 : (mode == native_fp8::kPerBlock || mode == kModeSvdqW8a8 ? 128 : 16);
    const int n_align = mode == native_fp8::kPerBlock || mode == kModeSvdqW8a8
                          ? 128
                          : (mode == kModeUnitE4m3 ? 16 : 8);
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && n % n_align == 0 && k % k_align == 0,
                "Invalid physical M/N/K for this overlap mode");
    TORCH_CHECK(mode != kModeSvdqW8a8 || m % 128 == 0,
                "SVDQ W8A8 overlap requires M multiple of 128");

    int remaining_rows = m;
    for (const int chunk_rows : rows_) {
      TORCH_CHECK(chunk_rows > 0 && chunk_rows <= remaining_rows, "Invalid row plan");
      TORCH_CHECK(mode != kModeSvdqW8a8 || chunk_rows % 128 == 0,
                  "SVDQ W8A8 row segments must be multiples of 128");
      remaining_rows -= chunk_rows;
    }
    TORCH_CHECK(remaining_rows == 0, "Row plan must cover M");

    const c10::cuda::CUDAGuard guard(workspace_->device);
    if (workspace_->use_ce_tp4()) {
      workspace_->ensure_tp4_events(rows_.size());
    }
    // Use cached splitK=1 cuBLASLt on DiT projection shapes; small or odd-K shapes fall back to
    // at::mm_out on the caller stream.
    if (mode_ == kModeBf16 && k_ >= 512 && n_ >= 128 && (k_ % 8) == 0) {
      bf16_lt_gemms_.reserve(rows_.size());
      bool all_ok = true;
      for (const int chunk_rows : rows_) {
        Bf16LtGemm gemm;
        if (!gemm.init(workspace_->device.index(), chunk_rows, n_, k_)) {
          all_ok = false;
          break;
        }
        bf16_lt_gemms_.push_back(std::move(gemm));
      }
      if (!all_ok) bf16_lt_gemms_.clear();
    }
  }

  void run(const at::Tensor& a, const at::Tensor& b, const at::Tensor& out) const {
    TORCH_CHECK(mode_ == kModeUnitE4m3, "Expected a unit-scale E4M3 plan");
    run_fp8_rows(a, b, out, nullptr, nullptr);
  }

  void run_scaled(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                  const at::Tensor& w_scale, const at::Tensor& out) const {
    TORCH_CHECK(mode_ >= native_fp8::kPerRow && mode_ <= native_fp8::kPerBlock,
                "Expected a scaled FP8 plan");
    for (const at::Tensor* scale : {&a_scale, &w_scale}) {
      TORCH_CHECK(scale->device() == workspace_->device && scale->scalar_type() == at::kFloat &&
                    scale->is_contiguous(),
                  "Expected contiguous FP32 scales on the plan device");
    }
    if (mode_ == native_fp8::kPerBlock) {
      TORCH_CHECK(a_scale.sizes() == at::IntArrayRef({m_, k_ / 128}) &&
                    w_scale.sizes() == at::IntArrayRef({n_ / 128, k_ / 128}),
                  "Invalid block scale tables");
    } else if (mode_ == native_fp8::kPerRow) {
      TORCH_CHECK(a_scale.sizes() == at::IntArrayRef({m_}) &&
                    w_scale.sizes() == at::IntArrayRef({n_}) &&
                    reinterpret_cast<uintptr_t>(w_scale.data_ptr()) % kPackBytes == 0,
                  "Invalid per-row scale vectors");
    } else {
      TORCH_CHECK(a_scale.numel() == 1 && w_scale.numel() == 1, "Expected one scale per tensor");
    }
    run_fp8_rows(a, b, out, a_scale.data_ptr<float>(), w_scale.data_ptr<float>());
  }

  void run_bf16(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) const {
    TORCH_CHECK(mode_ == kModeBf16, "Expected a BF16 overlap plan");
    TORCH_CHECK(x.sizes() == at::IntArrayRef({m_, k_}) && w.sizes() == at::IntArrayRef({n_, k_}) &&
                  out.sizes() == at::IntArrayRef({m_, n_}),
                "Expected X[M,K], W[N,K], D[M,N]");
    for (const at::Tensor* tensor : {&x, &w, &out}) {
      TORCH_CHECK(tensor->device() == workspace_->device &&
                    tensor->scalar_type() == at::kBFloat16 && tensor->is_contiguous() &&
                    reinterpret_cast<uintptr_t>(tensor->data_ptr()) % kPackBytes == 0,
                  "Expected aligned contiguous BF16 tensors");
    }
    for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const bool use_lt = !bf16_lt_gemms_.empty();
    const cublasLtHandle_t lt_handle = use_lt ? at::cuda::getCurrentCUDABlasLtHandle() : nullptr;
    const at::Tensor w_transposed = use_lt ? at::Tensor() : w.t();
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t x_row_bytes = int64_t(k_) * kBf16Bytes;
    const auto* x_base = static_cast<const char*>(x.data_ptr());
    const void* w_ptr = w.data_ptr();
    auto* out_base = static_cast<char*>(out.data_ptr());

    run_overlapped(out_base, out_row_bytes, m_, /*is_unit=*/false, /*allow_compute_gctx=*/use_lt,
                   [&](size_t chunk_idx, int64_t row_offset, int chunk_rows, cudaStream_t stream) {
                     if (use_lt) {
                       bf16_lt_gemms_[chunk_idx].run(lt_handle, x_base + row_offset * x_row_bytes,
                                                     w_ptr, out_base + row_offset * out_row_bytes,
                                                     stream);
                     } else {
                       // allow_compute_gctx=false guarantees stream == caller_stream.
                       auto out_seg = out.narrow(0, row_offset, chunk_rows);
                       at::mm_out(out_seg, x.narrow(0, row_offset, chunk_rows), w_transposed);
                     }
                   });
  }

  void run_svdq_w8a8(const at::Tensor& act, const at::Tensor& wgt, const at::Tensor& ascales,
                     const at::Tensor& wscales, const std::optional<at::Tensor>& lora_act,
                     const std::optional<at::Tensor>& lora_up, const at::Tensor& out,
                     int logical_m) const {
    TORCH_CHECK(mode_ == kModeSvdqW8a8, "Expected an SVDQ W8A8 overlap plan");
    TORCH_CHECK(logical_m > 0 && logical_m <= m_, "Invalid logical_m for SVDQ W8A8 overlap");
    TORCH_CHECK(act.sizes() == at::IntArrayRef({m_, k_}) &&
                  wgt.sizes() == at::IntArrayRef({n_, k_}) &&
                  out.sizes() == at::IntArrayRef({m_, n_}),
                "Expected A[M,K], W[N,K], D[M,N]");
    TORCH_CHECK(act.scalar_type() == at::kFloat8_e4m3fn &&
                  wgt.scalar_type() == at::kFloat8_e4m3fn && out.scalar_type() == at::kBFloat16,
                "Invalid SVDQ W8A8 operand dtypes");
    for (const at::Tensor* tensor : {&act, &wgt, &out}) {
      TORCH_CHECK(tensor->device() == workspace_->device && tensor->is_contiguous() &&
                    reinterpret_cast<uintptr_t>(tensor->data_ptr()) % kPackBytes == 0,
                  "Expected aligned contiguous SVDQ W8A8 tensors");
    }
    for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);
    for (const at::Tensor* scale : {&ascales, &wscales}) {
      TORCH_CHECK(scale->device() == workspace_->device && scale->scalar_type() == at::kFloat &&
                    scale->is_contiguous(),
                  "Expected contiguous FP32 scales on the plan device");
    }
    TORCH_CHECK(ascales.numel() == m_ && wscales.numel() == n_, "Invalid SVDQ W8A8 scale shapes");
    TORCH_CHECK(lora_act.has_value() == lora_up.has_value(),
                "lora_act and lora_up must be supplied together");

    int lora_rank = 0;
    const char* lora_act_ptr = nullptr;
    const void* lora_up_ptr = nullptr;
    if (lora_act.has_value()) {
      lora_rank = static_cast<int>(lora_up->size(1));
      TORCH_CHECK(lora_rank == 32 || lora_rank == 64 || lora_rank == 128,
                  "Unsupported SVDQ W8A8 LoRA rank");
      TORCH_CHECK(
        lora_act->device() == workspace_->device && lora_up->device() == workspace_->device &&
          lora_act->scalar_type() == at::kBFloat16 && lora_up->scalar_type() == at::kBFloat16 &&
          lora_act->is_contiguous() && lora_up->is_contiguous() &&
          reinterpret_cast<uintptr_t>(lora_act->data_ptr()) % kPackBytes == 0 &&
          reinterpret_cast<uintptr_t>(lora_up->data_ptr()) % kPackBytes == 0 &&
          lora_act->sizes() == at::IntArrayRef({m_, lora_rank}) &&
          lora_up->sizes() == at::IntArrayRef({n_, lora_rank}),
        "Invalid SVDQ W8A8 LoRA tensors");
      lora_act_ptr = static_cast<const char*>(lora_act->data_ptr());
      lora_up_ptr = lora_up->data_ptr();
    }

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t out_row_bytes = int64_t(n_) * kBf16Bytes;
    const int64_t lora_row_bytes = int64_t(lora_rank) * kBf16Bytes;
    const auto* act_base = static_cast<const char*>(act.data_ptr());
    auto* out_base = static_cast<char*>(out.data_ptr());
    const float* a_scale_ptr = ascales.data_ptr<float>();
    const float* w_scale_ptr = wscales.data_ptr<float>();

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

 private:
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

  // Unified row-chunk GEMM + AllReduce overlap driver shared across FP8, BF16, and SVDQ W8A8.
  template <class LaunchChunk>
  void run_overlapped(char* out_base, int64_t row_bytes, int limit_rows, bool is_unit,
                      bool allow_compute_gctx, LaunchChunk&& launch_chunk) const {
    const auto& ipc = workspace_->ipc;
    const auto caller_stream = at::cuda::getCurrentCUDAStream();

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
    TORCH_CHECK(a.sizes() == at::IntArrayRef({m_, k_}) && b.sizes() == at::IntArrayRef({n_, k_}) &&
                  out.sizes() == at::IntArrayRef({m_, n_}),
                "Expected A[M,K], W[N,K], D[M,N]");
    const bool is_unit = mode_ == kModeUnitE4m3;
    TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn &&
                  out.scalar_type() == (is_unit ? at::kFloat8_e4m3fn : at::kBFloat16),
                "Invalid dtype");
    for (const at::Tensor* tensor : {&a, &b, &out}) {
      TORCH_CHECK(tensor->device() == workspace_->device && tensor->is_contiguous() &&
                    reinterpret_cast<uintptr_t>(tensor->data_ptr()) % kPackBytes == 0,
                  "Expected aligned contiguous tensors");
    }
    for (const auto& slab : workspace_->slabs) at::assert_no_overlap(out, slab);

    const c10::cuda::CUDAGuard guard(workspace_->device);
    const int64_t out_row_bytes = int64_t(n_) * (is_unit ? kE4m3Bytes : kBf16Bytes);
    const int num_k_blocks = k_ / 128;
    const auto* a_base = static_cast<const char*>(a.data_ptr());
    auto* out_base = static_cast<char*>(out.data_ptr());
    const void* b_ptr = b.data_ptr();
    const int compute_sm_limit = workspace_->compute_sms();

    run_overlapped(
      out_base, out_row_bytes, m_, is_unit, /*allow_compute_gctx=*/!is_unit,
      [&](size_t /*chunk_idx*/, int64_t row_offset, int chunk_rows, cudaStream_t stream) {
        const char* input = a_base + row_offset * k_;
        char* dst = out_base + row_offset * out_row_bytes;
        if (mode_ == native_fp8::kPerRow) {
          native_fp8::launch_fp8_gemm_per_row(input, b_ptr, a_scale_ptr + row_offset, w_scale_ptr,
                                              nullptr, dst, chunk_rows, n_, k_, stream,
                                              compute_sm_limit);
        } else if (mode_ == native_fp8::kPerTensor) {
          native_fp8::launch_fp8_gemm_per_tensor(input, b_ptr, a_scale_ptr, w_scale_ptr, nullptr,
                                                 dst, chunk_rows, n_, k_, stream, compute_sm_limit);
        } else if (mode_ == native_fp8::kPerBlock) {
          native_fp8::launch_fp8_gemm_per_block(
            input, b_ptr, a_scale_ptr + row_offset * num_k_blocks, w_scale_ptr, nullptr, dst,
            chunk_rows, n_, k_, num_k_blocks, stream, compute_sm_limit);
        } else {
          launch_unit_e4m3_gemm_rows(chunk_rows, n_, k_, input, b_ptr, dst,
                                     workspace_->device.index(), workspace_->device_sm_count,
                                     stream);
        }
      });
  }

  std::shared_ptr<PcieWorkspace> workspace_;
  int m_;
  int n_;
  int k_;
  std::vector<int> rows_;
  int mode_;
  std::vector<Bf16LtGemm> bf16_lt_gemms_;
};

}  // namespace

// =================================================================================================
// Pybind11 Registration
// =================================================================================================

void register_overlap_ops(pybind11::module_& ops) {
  pybind11::class_<PcieWorkspace, std::shared_ptr<PcieWorkspace>>(ops, "overlap_pcie_workspace")
    .def(pybind11::init<std::vector<at::Tensor>, int>())
    .def("reduce_", &PcieWorkspace::reduce_);
  pybind11::class_<Plan>(ops, "overlap_fp8_plan")
    .def(pybind11::init<std::shared_ptr<PcieWorkspace>, int, int, int, std::vector<int>, int>())
    .def_static("workspace_bytes", &workspace_bytes)
    .def("run", &Plan::run)
    .def("run_scaled", &Plan::run_scaled)
    .def("run_bf16", &Plan::run_bf16)
    .def("run_svdq_w8a8", &Plan::run_svdq_w8a8);
}

}  // namespace cache_dit::overlap
