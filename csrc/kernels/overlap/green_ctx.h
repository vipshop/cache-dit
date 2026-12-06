#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace cache_dit::overlap {

// =================================================================================================
// Dynamically resolved CUDA Driver APIs (no link-time dependency on libcuda.so)
// =================================================================================================
//
// CUDA Runtime API does not expose Green Context SM partitioning, balanced workqueue config, or
// v2 Stream Memory Ops. Explicit versioned symbol names ("cuStreamDestroy_v2",
// "cuStreamBatchMemOp_v2", "cuMemcpyDtoDAsync_v2") avoid <cuda.h> macro-expansion mismatches.

#define CACHE_DIT_CUDA_DRIVER_SYMS(F)                                                 \
  F(device_get, "cuDeviceGet", CUresult (*)(CUdevice*, int))                          \
  F(ctx_get_current, "cuCtxGetCurrent", CUresult (*)(CUcontext*))                     \
  F(device_get_resource, "cuDeviceGetDevResource",                                    \
    CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType))                        \
  F(ctx_get_resource, "cuCtxGetDevResource",                                          \
    CUresult (*)(CUcontext, CUdevResource*, CUdevResourceType))                       \
  F(sm_split, "cuDevSmResourceSplitByCount",                                          \
    CUresult (*)(CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, \
                 unsigned int, unsigned int))                                         \
  F(gen_desc, "cuDevResourceGenerateDesc",                                            \
    CUresult (*)(CUdevResourceDesc*, CUdevResource*, unsigned int))                   \
  F(green_create, "cuGreenCtxCreate",                                                 \
    CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int))             \
  F(green_get_resource, "cuGreenCtxGetDevResource",                                   \
    CUresult (*)(CUgreenCtx, CUdevResource*, CUdevResourceType))                      \
  F(green_stream_create, "cuGreenCtxStreamCreate",                                    \
    CUresult (*)(CUstream*, CUgreenCtx, unsigned int, int))                           \
  F(stream_get_green, "cuStreamGetGreenCtx", CUresult (*)(CUstream, CUgreenCtx*))     \
  F(green_record_event, "cuGreenCtxRecordEvent", CUresult (*)(CUgreenCtx, CUevent))   \
  F(green_destroy, "cuGreenCtxDestroy", CUresult (*)(CUgreenCtx))                     \
  F(stream_destroy, "cuStreamDestroy_v2", CUresult (*)(CUstream))                     \
  F(batch_mem_op, "cuStreamBatchMemOp_v2",                                            \
    CUresult (*)(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int))    \
  F(memcpy_d2d_async, "cuMemcpyDtoDAsync_v2",                                         \
    CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream))

struct CudaDriverApi {
#define DECLARE_FIELD(field, _sym, sig) \
  using field##_fn = sig;               \
  field##_fn field = nullptr;
  CACHE_DIT_CUDA_DRIVER_SYMS(DECLARE_FIELD)
#undef DECLARE_FIELD

  bool green_ctx_available = false;
  // v2 Stream Memory Ops (cuStreamBatchMemOp_v2) are unconditionally supported on SM120+
  // (CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 is deprecated and reports 0 on CUDA 13).
  bool memop_available = false;

  CudaDriverApi() {
    void* lib = dlopen("libcuda.so.1", RTLD_NOLOAD | RTLD_LAZY);
    if (lib == nullptr) {
      lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    }
    if (lib == nullptr) return;
    auto load = [&](auto& fn, const char* sym) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, sym));
    };
#define LOAD_SYM(field, sym, _sig) load(field, sym);
    CACHE_DIT_CUDA_DRIVER_SYMS(LOAD_SYM)
#undef LOAD_SYM

    green_ctx_available = device_get && ctx_get_current && device_get_resource && sm_split &&
                          gen_desc && green_create && green_stream_create && stream_get_green &&
                          green_record_event && green_destroy && stream_destroy;
    memop_available = batch_mem_op && memcpy_d2d_async;
  }
};

#undef CACHE_DIT_CUDA_DRIVER_SYMS

inline const CudaDriverApi& cuda_driver_api() {
  static const CudaDriverApi api;
  return api;
}

// =================================================================================================
// CUDA 13.1+ Balanced Workqueue Configuration ABI Compatibility
// =================================================================================================
//
// CUDA 13.1+ exposes CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG / wqConfig in <cuda.h>.
// Reading/writing the identical CUdevResource_v1 union payload via memcpy lets a binary built
// against CUDA 13.0 headers still activate GREEN_CTX_BALANCED on a CUDA 13.1+ runtime driver.
namespace detail {

constexpr auto kWorkqueueResourceType = static_cast<CUdevResourceType>(1000);
constexpr unsigned int kWorkqueueScopeBalanced = 1u;

struct WorkqueueConfigAbi {
  CUdevice device;
  unsigned int wq_concurrency_limit;
  unsigned int sharing_scope;
};

// Queries primary_ctx for balanced workqueue support (GC-MoE §2.2).
// Returns false only on unexpected driver errors; graceful degradation leaves has_wq=false.
inline bool prepare_balanced_wq(const CudaDriverApi& api, CUcontext primary_ctx,
                                CUdevResource& wq_res, bool& has_wq) {
  has_wq = false;
  if (api.ctx_get_resource == nullptr || api.green_get_resource == nullptr) return true;
  const CUresult status = api.ctx_get_resource(primary_ctx, &wq_res, kWorkqueueResourceType);
  if (status == CUDA_ERROR_INVALID_RESOURCE_TYPE || status == CUDA_ERROR_NOT_SUPPORTED) {
    return true;
  }
  if (status != CUDA_SUCCESS || wq_res.type != kWorkqueueResourceType) return false;
  WorkqueueConfigAbi cfg{};
  static_assert(sizeof(cfg) <= sizeof(wq_res._oversize));
  std::memcpy(&cfg, wq_res._oversize, sizeof(cfg));
  if (cfg.wq_concurrency_limit < 2u) return true;
  cfg.sharing_scope = kWorkqueueScopeBalanced;
  cfg.wq_concurrency_limit = 1u;
  std::memcpy(wq_res._oversize, &cfg, sizeof(cfg));
  has_wq = true;
  return true;
}

// Strict post-creation verification that the driver honored GREEN_CTX_BALANCED (GC-MoE §2.2).
inline bool verify_balanced_wq(const CudaDriverApi& api, CUgreenCtx gctx) {
  CUdevResource actual{};
  const CUresult status = api.green_get_resource(gctx, &actual, kWorkqueueResourceType);
  if (status != CUDA_SUCCESS || actual.type != kWorkqueueResourceType) return false;
  WorkqueueConfigAbi cfg{};
  std::memcpy(&cfg, actual._oversize, sizeof(cfg));
  return cfg.sharing_scope == kWorkqueueScopeBalanced && cfg.wq_concurrency_limit == 1u;
}

}  // namespace detail

// =================================================================================================
// Disjoint Compute + Comm CUDA Green Context Pair (SM120 GC-MoE Design)
// =================================================================================================
//
// 1. Reverse-aligned SM split: align the compute partition down to hardware
//    smCoscheduledAlignment (8 on SM120) and assign the remainder to communication.
//    - 188-SM RTX PRO 6000 (requested_comm_sms=4) -> 184 Compute + 4 Comm SMs
//      (avoids 176+12 which triggers a +22.6% BF16 wave regression).
//    - 110-SM RTX PRO 5000 (requested_comm_sms=4) -> 104 Compute + 6 Comm SMs.
// 2. Configure CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED (wqConcurrencyLimit=1) with strict
//    post-creation verification, gracefully degrading if the driver lacks WORKQUEUE_CONFIG.
// 3. Validate stream ownership via cuStreamGetGreenCtx and drain in-flight work via
//    cuGreenCtxRecordEvent + cudaEventSynchronize before destroying streams and Green Contexts.
class GreenContextPair {
 public:
  GreenContextPair() = default;
  GreenContextPair(const GreenContextPair&) = delete;
  GreenContextPair& operator=(const GreenContextPair&) = delete;

  ~GreenContextPair() noexcept { destroy(); }

  bool init(int device_index, int requested_comm_sms, int high_priority,
            bool enable_barrier_stream) {
    destroy();
    const auto& api = cuda_driver_api();
    if (!api.green_ctx_available) return false;

    CUdevice cu_dev = 0;
    CUcontext primary_ctx = nullptr;
    CUdevResource whole_sm_res{};
    if (api.device_get(&cu_dev, device_index) != CUDA_SUCCESS ||
        api.ctx_get_current(&primary_ctx) != CUDA_SUCCESS || primary_ctx == nullptr ||
        api.device_get_resource(cu_dev, &whole_sm_res, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS ||
        whole_sm_res.type != CU_DEV_RESOURCE_TYPE_SM) {
      return false;
    }

    const unsigned int total_sms = whole_sm_res.sm.smCount;
    const unsigned int sm_alignment = std::max(2u, whole_sm_res.sm.smCoscheduledAlignment);
    const unsigned int min_partition_sms = std::max(2u, whole_sm_res.sm.minSmPartitionSize);
    if (requested_comm_sms < 2 || static_cast<unsigned int>(requested_comm_sms) >= total_sms) {
      return false;
    }
    const unsigned int compute_sm_target =
      ((total_sms - static_cast<unsigned int>(requested_comm_sms)) / sm_alignment) * sm_alignment;
    if (compute_sm_target < min_partition_sms) return false;

    CUdevResource compute_sm_res{};
    CUdevResource comm_sm_res{};
    unsigned int num_groups = 1;
    if (api.sm_split(&compute_sm_res, &num_groups, &whole_sm_res, &comm_sm_res, 0,
                     compute_sm_target) != CUDA_SUCCESS ||
        num_groups != 1 || compute_sm_res.type != CU_DEV_RESOURCE_TYPE_SM ||
        comm_sm_res.type != CU_DEV_RESOURCE_TYPE_SM ||
        compute_sm_res.sm.smCount < min_partition_sms || comm_sm_res.sm.smCount < 2 ||
        compute_sm_res.sm.smCount + comm_sm_res.sm.smCount != total_sms) {
      return false;
    }

    CUdevResource wq_res{};
    bool has_wq = false;
    if (!detail::prepare_balanced_wq(api, primary_ctx, wq_res, has_wq)) return false;

    auto create_partition = [&](const CUdevResource& sm_res, int priority, CUgreenCtx& out_gctx,
                                CUstream& out_stream) -> bool {
      CUdevResource resources[2] = {sm_res, wq_res};
      CUdevResourceDesc desc = nullptr;
      if (api.gen_desc(&desc, resources, has_wq ? 2u : 1u) != CUDA_SUCCESS ||
          api.green_create(&out_gctx, desc, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
          out_gctx == nullptr) {
        return false;
      }
      if (has_wq && !detail::verify_balanced_wq(api, out_gctx)) return false;
      CUgreenCtx owner = nullptr;
      if (api.green_stream_create(&out_stream, out_gctx, CU_STREAM_NON_BLOCKING, priority) !=
            CUDA_SUCCESS ||
          api.stream_get_green(out_stream, &owner) != CUDA_SUCCESS || owner != out_gctx) {
        return false;
      }
      return true;
    };

    if (!create_partition(comm_sm_res, high_priority, comm_gctx_, comm_stream_) ||
        !create_partition(compute_sm_res, 0, compute_gctx_, compute_stream_)) {
      destroy();
      return false;
    }
    if (enable_barrier_stream) {
      CUgreenCtx owner = nullptr;
      if (api.green_stream_create(&barrier_stream_, comm_gctx_, CU_STREAM_NON_BLOCKING,
                                  high_priority) != CUDA_SUCCESS ||
          api.stream_get_green(barrier_stream_, &owner) != CUDA_SUCCESS || owner != comm_gctx_) {
        destroy();
        return false;
      }
    }

    compute_sms_ = static_cast<int>(compute_sm_res.sm.smCount);
    comm_sms_ = static_cast<int>(comm_sm_res.sm.smCount);
    return true;
  }

  void destroy() noexcept {
    if (comm_gctx_ == nullptr && compute_gctx_ == nullptr && comm_stream_ == nullptr &&
        compute_stream_ == nullptr && barrier_stream_ == nullptr) {
      return;
    }
    const auto& api = cuda_driver_api();
    if (api.green_ctx_available) {
      // Drain all in-flight work on both Green Contexts before destroying streams or contexts.
      cudaEvent_t drain_event = nullptr;
      const bool have_event =
        (comm_gctx_ != nullptr || compute_gctx_ != nullptr) &&
        cudaEventCreateWithFlags(&drain_event, cudaEventDisableTiming) == cudaSuccess;
      for (CUgreenCtx gc : {comm_gctx_, compute_gctx_}) {
        if (gc != nullptr && have_event &&
            api.green_record_event(gc, drain_event) == CUDA_SUCCESS) {
          cudaEventSynchronize(drain_event);
        }
      }
      if (have_event) cudaEventDestroy(drain_event);

      for (CUstream* stream : {&barrier_stream_, &compute_stream_, &comm_stream_}) {
        if (*stream != nullptr) {
          api.stream_destroy(*stream);
          *stream = nullptr;
        }
      }
      for (CUgreenCtx* gc : {&compute_gctx_, &comm_gctx_}) {
        if (*gc != nullptr) {
          api.green_destroy(*gc);
          *gc = nullptr;
        }
      }
    }
    compute_sms_ = 0;
    comm_sms_ = 0;
  }

  bool active() const { return compute_gctx_ != nullptr; }
  int compute_sms() const { return compute_sms_; }
  int comm_sms() const { return comm_sms_; }
  cudaStream_t compute_stream() const { return compute_stream_; }
  cudaStream_t comm_stream() const { return comm_stream_; }
  cudaStream_t barrier_stream() const { return barrier_stream_; }

 private:
  CUgreenCtx comm_gctx_ = nullptr;
  CUgreenCtx compute_gctx_ = nullptr;
  CUstream comm_stream_ = nullptr;
  CUstream compute_stream_ = nullptr;
  CUstream barrier_stream_ = nullptr;
  int compute_sms_ = 0;
  int comm_sms_ = 0;
};

}  // namespace cache_dit::overlap
