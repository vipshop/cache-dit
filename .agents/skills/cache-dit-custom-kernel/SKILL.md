---
name: cache-dit-custom-kernel
description: 'Use when adding, building, reviewing, profiling, or optimizing a Cache-DiT custom operator — SVDQ INT4/NVFP4 producers, fused LoRA, GEMM, CuTe rewrite, native/cute dispatch, SmoothQuant outlier migration and low-rank residual quantization — plus the full CUDA -> pybind -> Python -> torch.library -> internal-call chain, ports from nunchaku or deepcompressor, reproducible ccache builds, and layered validation. Every operator in the repo today is a CUDA/CuTe C++ kernel; CuTe DSL is a possible future backend, Triton is explicitly not supported.'
argument-hint: 'Describe the operator family or kernel, the target repo/extension, dtypes and architectures, and whether this is a new operator, a port, or a performance change.'
user-invocable: true
---

# Cache-DiT 自定义算子开发与优化

## 使用范围与路由

本 skill 处理 `csrc/kernels/` 下**所有**算子族（现有 `comm`、`attn`、`fp4`、`fp6`、`fp8`、`gc_tp`、`svdq`、`models`，目前全部是 CUDA/CuTe C++ kernel）的接入、移植、构建、profile 与优化。读完本节再动手：

| 任务 | 判据 | 读哪里 |
|---|---|---|
| 接入新算子 / 新算子族 | 要新建 `csrc/kernels/<族>/` 下的文件，或要动 `setup.py` 的源清单/扩展/schema 注册 | `references/kernel-integration-chain.md` |
| 接入**模型专属**算子族（`models`） | 算子只服务单个 vendored 模型，要动 `csrc/kernels/models/` 与 `kernels/models/`，或要在模型侧加 `fused_ops.py` 调用点 | 本文 §9 + `references/kernel-integration-chain.md` §2 |
| 从上游仓库移植算子 | 有 nunchaku / deepcompressor / flashinfer 参照实现 | `references/operator-migration.md` |
| 改现有算子实现 | 只改 `.cu/.cuh/.h`，schema、`setup.py`、Python 包装都不动 | 本文 §5 + 该族 Python 模块 + 对应测试 |
| 改 SVDQ 融合输出 / 门控 | 动 `qout/oscales/D`、`write_dense`、`fuse_silu/fuse_glu`、`gate` 或 `lora_layout` 的语义 | 本文 §8.3–8.4 + `references/svdq-nvfp4-cute.md` §32 |
| 规划/扩展 SVDQ fused MLP 覆盖 | 新增/泛化 fused pass、exact GELU、GEGLU、更多 FFN/MLP 结构或 activation | `references/svdq-fused-mlp-roadmap.md` + 本文 §8.5 |
| 改 SVDQ-FP8（W8A8）fused MLP / 对比 W4A4 | 动 `fused_w8a8.py`、W8A8 epilogue/producer 或 FLUX/Qwen block 级融合 | 本文 §8.5.1 + 对应 `test_svdquant_fp8_fused*.py` |
| 性能优化 | 数值契约与链路不变 | 本文 §6；SVDQ 另读下列专项 ref |
| SVDQuant 原理 | 推导、误差上界、scale 粒度、低秩残差 | `references/svdquant-mathematics.md` |

SVDQ 专项参考，修改 NVFP4 CuTe 路径前先读：

- `references/svdq-nvfp4-cute.md`：当前实现、有效/无效尝试和实测性能。
- `references/svdq-fused-mlp-roadmap.md`：fused MLP 的模型 FFN/MLP pattern 覆盖、正确性 P0、passes P1、kernel activation P2 和验收顺序。
- `references/rfc-cuda-optimizations.md`：优化门槛、待办、状态更新规则。
- `references/svdq-nvfp4-cute-tma-sync-analysis.md`：TMA/mbarrier、warp/block 同步、K-block 软件流水及 CUTLASS/FlashInfer SM120 对照；做 SVDQ CuTe GEMM 调度与性能优化前先读。
- `references/svdq-nvfp4-cute-cutlass-collective-analysis.md`：评估 SVDQ CuTe FP4 是否迁移 CUTLASS Collective 时先读；包含 stock/custom Collective 边界、pack 与 LoRA 契约、静态数量分析及既有对照证据。

Ulysses / Ring 通信参考：

- `references/ulysses.md`：`csrc/kernels/ulysses/` 的 `ulysses_fp8_*` 算子契约、BF16/FP8 对齐策略、K FP8、实测、已知限制，以及 packed QKV a2a 下一优化方向。
- `references/ring.md`：Ring p2p 现状、Ring2 buffer 复用实测，以及未来 Ring FP8 的数据流、精度和性能判断。

原理路由：先读 `references/svdquant-mathematics.md` 的 §1–4 建立记号并复核推导与成立条件，需要落到当前实现时读 §5，评估 TurboQuant / DVD-Quant 是否可借鉴时读 §6–8；性能结论与数值契约仍以 `references/svdq-nvfp4-cute.md` 为准。

配合 `cuda-auto-tune`（NCU 驱动迭代优化）、`cuda-cpp-kernel`（CUDA/PTX/架构细节）、`cutlass-cpp-kernel`（CUTLASS/CuTe C++ 模板）、`cute-dsl-kernel`（CuTe DSL Python kernel 编写）使用。本仓目前没有 CuTe DSL 算子；将来引入时，kernel 编写走 `cute-dsl-kernel`，接入、注册与构建仍走本 skill。NCU 优化必须先 profile 后修改，再复采验证。

**算子形态现状与后端边界**：仓库当前**只有纯 CUDA/CuTe C++ kernel**（`csrc/kernels/`），没有 Triton，也没有 CuTe DSL 算子。后续**可能**引入 CuTe DSL（`@cute.kernel`）算子，但必须先补齐 Python 侧注册、扩展构建与打包这条链再落地；**Triton 明确不支持**，不要新增，也不要恢复 `kernels/backend.py` 之类后端选择层。上游只有 Triton 实现时，读算法后用 CUDA 重写。细则与反模式见 `references/operator-migration.md` §1、§9。

## 1. 分层架构（所有算子族共用）

```text
内部调用点
  -> torch.ops.cache_dit_cuda_ops.<op>        Python 侧 torch.library：dispatch / fake / compile
  -> kernels/<族>.py  @torch.library.impl(..., "CUDA")   元数据校验 + 建输出
  -> _call_<op>()                            out-param 桥 + 签名归一化
  -> _C_ops.ops.<op>                         pybind 子模块（单扩展，四族共用）
  -> csrc/kernels/<族>/<族>.cpp -> <kernel>.cu            TORCH_CHECK + launch
```

两条最容易找错地方的机制：

- `cache_dit_cuda_ops` 命名空间**只存在于 Python**（`torch.library.define` 在模块 import 时创建）；`csrc/` 里没有任何 `TORCH_LIBRARY`，pybind 只暴露一个 `ops` 子模块，由唯一的 `csrc/kernels/ops.cpp` 建立，各族只提供 `register_<族>_ops(py::module_&)`。两套注册表靠 `_call_*` 桥接。
- 四族现状、extension 名、namespace、arch 门槛、内部调用点与文件名契约（`<族>/<族>.h` + `<族>/<族>.cpp`），只在 `references/kernel-integration-chain.md` §2 维护，不要在这里重抄。

C++ 入口一律 `void` + out-param；schema 默认函数式，所以 out-param 对 torch 不可见、不需要 `mutates_args`。校验以 C++ 的 `TORCH_CHECK` 为权威（`svdq` 是历史例外，两侧都几乎不校验，见 ref §3.3）。

## 2. 新算子接入 checklist

细节、模板代码与实测陷阱见 `references/kernel-integration-chain.md`；这里只给可逐项打勾的顺序：

1. `csrc/kernels/<族>/<kernel>.cu`：kernel + 入口 `TORCH_CHECK`。
2. 声明头：`void <op>(at::Tensor ...)`，`namespace cache_dit::<族>`。
3. registrar TU `<族>/<族>.cpp`：`void cache_dit::<族>::register_<族>_ops(pybind11::module_& ops)` 里 `ops.def("{MODULE_NAME}_{OPS_NAME}", ...)`，并在 `csrc/kernels/ops.cpp` 的 `PYBIND11_MODULE` 里加一行调用。**全仓只有一个 `PYBIND11_MODULE`**。pybind 导出名必须带模块/算子族前缀（例如 `svdq_gemm_w4a4`、`svdq_quantize_w8a8`），不要导出裸的 `gemm_*` / `quantize_*`，避免后续扩展与其他算子族冲突；公开 torch.library schema 和 Python 包装沿用同一个带前缀名字。C++ 内部 dispatcher/kernel 是否带前缀不影响这条导出约束。
4. `setup.py`：加 `_required_<族>_sources()`、并进 `_required_cuda_sources()`、族目录加进 `_get_cuda_extension()` 的 `include_dirs`。没有 per-family extension 了；arch 谓词只有 `_is_supported_cuda_sm_target`（ref §5.1/§5.3）。
5. `src/cache_dit/kernels/<族>.py` 五段：`from .cuda_ext import _get_required_ops_module` → `_call_<op>` → `torch.library.define` + `impl(CUDA)` + `register_fake` → 公开包装 → `__all__`。**不要再写 per-family loader / availability getter**。
6. `src/cache_dit/kernels/__init__.py`：re-export 公开包装；可用性只有 `cuda_ext_is_available()` / `cuda_ext_get_load_error()`（定义在 `kernels/cuda_ext.py`）；`__all__` 等于全部非下划线**算子**成员（子模块 `attn` / `comm` / `cuda_ext` / `fp8` / `models` / `svdquant` 是包属性但不进 `__all__`）。
7. 内部调用点：可用性门禁用 `cuda_ext_is_available()` 或捕获 `RuntimeError`；错误信息要带构建命令与 arch 门槛（sm89+、排除 sm90）。
8. 测试：`test_ops_dispatch.py` 参数表条目、fake 用例、参考实现对比、`fullgraph=True` compile smoke（模板 `tests/kernels/test_cuda_fp8_comm_ops.py`）。

三条硬规则：schema 形参顺序即调用顺序（写反不报错、静默算错）；fake 的 shape/dtype 必须与 impl 一致（否则 eager 绿、compile 炸）；`torch.library.define`/`impl` 不幂等，不要 reload 这些模块。

FP8 备注（2026-11-16 之后）：`fp8_gemm` **没有** `use_ws`——per-row/per-tensor/per-block 三种粒度都走 CUTLASS SM120 collective，mainloop 与 warp specialization 由 CUTLASS 选；`use_native=False` 仍是 per-row/per-tensor 的 `torch._scaled_mm` 参考路径，per-block 只有 collective。历史上手写 WS/non-WS 双路径的取舍（sm120a 上 384 线程把 ptxas 静态寄存器上限压到 168，而 per-row WS epilogue 需约 194，`cuobjdump -res-usage` 显示 `STACK:144`；per-block 的 WS 双累加器版本快约 8%）只作为迁移前记录，**不要再按它调参**。写新 collective 时仍要注意：`setmaxnreg` 只能在 `-arch=sm_*a` 下用，kernel 内用 `static_assert(CUDA_CTA_RECONFIG_ACTIVATED)` 挡住非 a 构建，否则重配置会静默变成空函数。

## 3. SVDQ 专项：架构与命名

SVDQ 调用链：

```text
SVDQW4A4Linear.quantize / forward_quant
  -> src/cache_dit/kernels/svdquant.py
  -> torch.library schema + fake/CUDA impl
  -> svdq.cpp -> svdq.h（registrar + dispatcher 实现）
  -> svdq::native_kernels 或 svdq::cute_kernels
```

目录与命名契约：

- `csrc/kernels/svdq/native/`：唯一 native 实现，使用 `svdq::native_kernels`。**已扁平化，没有 `core/`、`int4/`、`fp4/` 子目录**：
  - `gemm_w4a4.{cu,cuh}`：W4A4 主 GEMM。INT4 与 NVFP4 共用同一条 host 分派与 epilogue 链，device 侧按 `USE_FP4` 在 `gemm_w4a4_kernel`（INT4）与 `gemm_w4a4_fp4_kernel`（NVFP4）之间选择。
  - `gemm_w4a4_impl.cuh` / `gemm_w4a4_launch.cuh`：launch 接线（`GEMM_W4A4_Launch<Config, USE_FP4>`）与显式实例化助手。
  - `gemm_w4a4_int4.cu` / `gemm_w4a4_fp4.cu`：唯一两个负责把 kernel 实例化进 `.so` 的 TU。
  - `gemm_base.cuh`、`mma.cuh`、`lora.cuh`、`epilogues.cuh`、`gemm_utils.cuh`、`utils.cuh`、`dispatch.h`：共享构件；`epilogues.cuh` 现在只剩 `EpilogueGelu`（其余 `EpilogueQKVProj` / `RMSNormRope` / `PackQKV` / `LiteLA` 已随无调用者的 native 分支删除）。
  - `zgemm.h`：对外只声明 `gemm_w4a4` 与 `quantize_w4a4`。
- `csrc/kernels/svdq/cute/fp4/gemm/`：`gemm_w4a4.{cu,cuh,h}`，NVFP4 主 GEMM、BF16 LoRA-up 融合、TMA pipeline，以及**融合 epilogue**（`qout`/`oscales`/`lora_down`/`lora_act_out`/`smooth_factor`/`fuse_silu`；`kFuseOut` 是独立模板维度，非融合实例 SASS 与数值不变）。契约见 `references/svdq-nvfp4-cute.md` §32。
- `csrc/kernels/svdq/cute/fp4/quantize/`：`quantize_uni.cu` 是通用 producer；`quantize_impl.cuh` 是 rank 特化模板实现；`quantize_r32/64/128.cu` 只实例化各自 rank，便于并行编译；`quantize_glu.cuh` 是两族 producer 共用的 `value * silu(gate)` 成对数学（含 BF16 舍入顺序），改门控语义只改这一处。公共入口声明在 `quantize.h`。
- cute 侧文件与 C++ kernel/host/launch 名不重复携带 `_cute`。`svdq.h`/`svdq.cpp` 只保留 `gemm_w4a4`、`quantize_w4a4` 两个 dispatcher（**声明在头、定义在 `.cpp`**，头里的非 inline 定义会让 `ops.cpp` 与 `svdq.cpp` 链接期 `multiple definition`），由 `runtime.h` 的 `RuntimeParams`（runtime/fp4/alpha/act_unsigned）与 `LoraLayout` 分派到 native/cute namespace；dispatcher 命名空间是 `cache_dit::svdq`，而 kernel 命名空间仍是全局 `svdq::native_kernels` / `svdq::cute_kernels`（所以 `svdq.cpp` 里必须写 `::svdq::cute_kernels::...`，否则会解析到 `cache_dit::svdq` 自身）。namespace 叶子名也统一为 `gemm_w4a4` / `quantize_w4a4`，native 侧只有这一份 ABI（无 ext 变体）。Python 侧同样只有 `svdq_gemm_w4a4` / `svdq_quantize_w4a4` 与 W8A8 对应入口，没有私有宽 ABI 旁路。pybind 导出也必须使用 `svdq_gemm_*` / `svdq_quantize_*`；`gemm_w4a4` / `quantize_w4a4` 这类裸名只允许作为 C++ 内部 dispatcher/kernel 名。
- `csrc/kernels/svdq/runtime.h`：`RuntimeKernel` / `RuntimeParams` 与 `LoraLayout` 的**唯一**定义处。原 `runtime_params.h` 已删除；`LoraLayout` 原先定义在 cute 的 `gemm_w4a4.h`，现由 `runtime.h` 提供、cute 头 include 它。只有 host 侧依赖这个头，device kernel 体不依赖。
- 结构体名区分实现：`W4A4QuantizeUniversalKernel` 只在 `quantize_uni.cu`，`W4A4QuantizeRankKernel` 只在 `quantize_impl.cuh`。
- `common.h`、`Tensor.h`、`torch.h` 的共享类型仍在全局命名空间；host 侧用 `::Tensor` 避免与 `cute::Tensor` 歧义。

公开 `runtime_kernel` 只接受 `None/native/cute`。INT4 与 NVFP4 都走同一个 native `gemm_w4a4`，差别只在 packed 权重/scale 格式（`fp4` 开关）；显式 `cute` 时 Python 默认 `lora_layout="row_major"`。

`fused_mlp`（W4A4/NVFP4）已不再绑定 `lora_layout`：两个 runtime、两种 D 契约都能跑融合链（native 写 FP32 fragment 原地原子加；`row_major` 先累到 FP32 scratch 再由 `finalize_lora_rows_kernel` 转 BF16）。融合能力清单与硬约束（tile 只能是 BN=256/BK=128、`row_major` 融合 D 只允许 identity rank scale、独立 gate 张量必须 pad 到 256 对齐）见 `references/svdq-nvfp4-cute.md` §32。GEMM 本身尚未达到相对 native 的 5% 验收目标，见 §8.1。SVDQ-FP8（W8A8）的 fused MLP 是另一条实现路径，见 §8.5.1。

SVDQ 在通用模板之外的偏离（C++ 侧几乎无 `TORCH_CHECK`、形状/通道校验在 Python；`RuntimeParams`/`LoraLayout` 仍属全局 `svdq`）见 `references/kernel-integration-chain.md` §2 与 §4.2，照抄前先看。

## 4. SVDQ 专项：独立 NVFP4 CuTe 工作流

保持以下数据流，不得重新引入旧工作流适配层：

```text
quantize_r32/64/128（或 rank32/K<=3072 的 quantize_uni；可带 gate）
  -> native packed qact/ascales + row-major BF16 D[M,R]
  -> gemm_w4a4_kernel
  -> A/SFA G2R + B/SFB/D/L1 TMA + NVFP4 MMA + BF16 LoRA-up MMA
  -> [融合 epilogue] 就地激活 + 重新量化出下一层的 native pack + D（可跳过 dense store）
```

融合 epilogue 让 CuTe 侧可以自己终结一条 MLP 链：`bias/wcscales → LoRA-up → 激活 → ÷smooth → qout/oscales`，同时把下一层的 `lora_down` 项归约成 D。链路的**两个方向都合法**：cute 生产者产出的 pack 给 native GEMM 用，native 生产者产出的 FP32 fragment D 给 cute GEMM 用；不要为了"runtime 一致"再造一套 pack。

门控（SwiGLU）只存在于**两族 producer**，不在 GEMM epilogue：门控的操作数要么来自另一个 GEMM（Qwen-Image-2.1 的 `proj`/`gate_layer`），要么宽出单个 N tile（diffusers `SwiGLU` 的 2H 单层）。`quantize_w4a4` 的 `gate` 可选——给独立张量，或省略表示取同一张量的后半段；两种形状共用一条 kernel 路径。

CuTe producer 的两条合法 D 路径：

- fused：CTA 内完成 FP32 D 归约，无 global scratch/finalize；当前 rank32 M>8192 使用。
- split-K：CTA 内 rank streaming，D 写自己的 fragment-major FP32 scratch，kernel 后用向量化 finalize 转 BF16；rank64/128 和较小 M 的 rank32 使用。这里的 scratch 是 CuTe producer 内部实现，不是允许读取 native producer 的 FP32 fragment D。

禁止在 CuTe forward 中调用 native activation quantizer、读取 native FP32 LoRA scratch、执行旧布局反解或增加 `lora_act_to_bf16`。旧 checkpoint 只能在加载时一次性转换 `qweight/wscales/proj_up/proj_down/smooth_factor`；state dict 保持原 native pack 格式。

当前 producer 已迁移到 CuTe `TiledMMA/TiledCopy` + swizzled shared staging，并按 rank/K/M 选择 fused、K128 async split-K 或 K256 split-K。修改时必须保留 native qact/ascales 布局、D 的 FP32 累加/单次 BF16 rounding、K64 tail 和 rank 特化入口。

## 5. 可重复构建

先初始化依赖并激活目标 Python 环境：

```bash
git submodule update --init --recursive
CACHE_DIT_BUILD_CUDA=1 \
CACHE_DIT_CUDA_ARCH_LIST=120a \
bash tools/build_fast.sh install -e . --no-build-isolation --no-deps
```

`csrc/third_party/cutlass` 是 NVIDIA 官方 v4.6.1 submodule，默认构建直接使用它。`CACHE_DIT_CUTLASS_DIR` 只用于显式开发覆盖；不要假设机器上存在同级 CUTLASS checkout。

`tools/build_fast.sh` 默认 `MAX_JOBS=32`，通过 `tools/nvcc` 将 nvcc 交给 ccache。当前环境已有 ccache；用 `bash tools/build_fast.sh` 调用，因为脚本没有可执行位。需要强制缓存能力时设 `CACHE_DIT_REQUIRE_CCACHE=1`。仅在确有必要时设 `CACHE_DIT_CLEAN=1`，它会删除构建目录。

每次 kernel 迭代使用同一入口。不要因为源码改动触发全量重编就放弃缓存；记录构建是否 cold、是否换过 compiler/shim，避免把首次 ccache 填充时间误报为加速收益。

**头文件依赖**：SVDQ 扩展现在通过 `CUDAExtension(depends=[csrc/kernels/svdq/**/*.{h,cuh}])` 跟踪 SVDQ 头文件；修改 `quantize_impl.cuh` / `gemm_w4a4.cuh` 应触发扩展重建。改该目录之外的共享头，或用旧 wheel/缓存构建时，仍需显式 `CACHE_DIT_CLEAN=1`。新增算子族要同步的 `setup.py` 位置见 `references/kernel-integration-chain.md` §5.1。

## 6. 优化工作流

1. 明确验收对象：producer、GEMM、完整 layer 或 e2e，不能混用。
2. 固定 shape、dtype、GPU、warmup、迭代数和输入；profile 前检查 GPU 占用。
3. 先取 nsys kernel-only 和 NCU full 基线。nsys 用于性能判定，NCU 用于归因。
4. 从 roofline、occupancy、寄存器/local memory、global sectors、shared bank conflict、PC sampling 和 warp stall 中确定一个主瓶颈。
5. 一次只做一个有假设支撑的改动；保持数值契约不变。
6. 重建后先跑数值回归，再用同口径 nsys 复测；NCU 复采只解释指标变化。
7. 将有效和无效尝试都写入性能参考；无效方案给出证据，不要反复尝试。
8. 更新 RFC 状态，只有完成独立 kernel 与 e2e 验收才可标完成。

### 测量口径

- **nsys kernel-only median/mean**：kernel 性能主指标；报告实例数、min/max 和稳态 warmup。
- **CUDA Event op-level**：包含分配、清零和 launch 的 Python 算子调用成本，不能替代 kernel-only。
- **NCU duration**：受 replay、时钟和 profiler 影响，只用于优化前后归因，不作为交付性能。
- **FLUX e2e**：固定模型、prompt、seed、分辨率、steps 和 `--compile-config 'transformer'`，至少多次重复；同时做图像检查和 PSNR。

不要把冷启动首轮离群值当成稳定收益，也不要用单 GEMM 收益推断 e2e 收益。

## 7. 验证与回归

通用测试矩阵（含每个用例的真实强度与局限：dispatch 参数表是手工维护的、source manifest 只覆盖 svdq、`tests/kernels/` 不进 CI）见 `references/kernel-integration-chain.md` §7。

SVDQ 回归命令：

```bash
python -m pytest -q \
  tests/kernels/test_ops_dispatch.py \
  tests/kernels/test_svdquant_cute.py \
  tests/kernels/test_svdquant_runtime.py \
  tests/kernels/test_svdquant_source_manifest.py \
  tests/quantization/test_quantize_config.py
```

`test_svdquant_source_manifest.py` 是 CPU-only 护栏（不 import torch、扩展或 setup.py）：它用 `ast` 抽取并执行 `setup.py` 的源清单函数，双向比对 `csrc/kernels/svdq/` 下的 `.cu/.cpp`。改动该目录的文件名或源清单后必须跑；CI 不收集它（workflows 不许改），只能本地执行。

CUDA 数值改动还需运行 producer、独立 GEMM、高层 Linear 和 INT4 隔离回归。改名时同时检查 Python 私有 pybind 调用、公开 torch.library 名称、fake 实现、CLI、文档和临时 harness。运行 `pre-commit run --files ...`、`git diff --check` 和 `read_lints`。

动融合 epilogue 或 producer 门控时，这几条是必跑的最小集（都在 `tests/kernels/test_svdquant_cute.py`）：

- `test_fused_gelu_mlp_*` 三组合（native / cute+native / cute+row_major）× M=256/512/1024：M>256 才有 `row/256` 项，只测 M=256 时 qout `base` 与 D `block_stride` 的多块记账完全没有覆盖。
- `test_write_dense_*`：`write_dense` True/False 的 qout/oscales 必须 `torch.equal`（D 只到原子顺序）。
- `test_glu_producer_matches_an_explicit_gate`：两族 producer × 两种形状（独立 gate / 单张量后半段），对照"先算 `value*silu(gate)` 再量化"。
- `test_swiglu_pass_fuses_the_qwen21_shape`（两种 layout）+ `test_swiglu_pass_ignores_ada_layer_norm`。
- 负例：窄 tile（N=384）必须抛错而不是返回脏数据；`fuse_silu` 与 `qout` 互斥。

FLUX 验收使用同一 seed 对比默认 native、显式 cute 和 BF16 baseline，并且**必须再加一条同 runtime 的 unfused 臂**——否则无法把量化收益（约 2.1×）与融合收益（2–3%）分开。精度结论需说明量化差异；不能仅凭"正常出图"宣称无损。

## 8. SVDQ 当前性能结论与边界

### 8.1 最新状态（2026-11-17，RTX PRO 5000）

**融合能力已补齐（PR #1332，见 §8.4 与 `references/svdq-nvfp4-cute.md` §32）**：CuTe GEMM 有融合 epilogue（qout/oscales + 两种 D 契约 + `write_dense=False`），两族 producer 都有门控，`fused_mlp` 不再绑定 `lora_layout`。链级收益：native 1.25×、cute+row_major 1.17×（M=4096、R=32、n=12288）；e2e 上融合本身只有 +2–3%，其余大头是量化。

- `main` 已合入 PR #1284（mainloop 索引简化）；`dev` 在其上包含 P2 dispatch commit `3ad684c6`。P0 8M×1N、P1 S4/独立 LoRA ring 均已实测失败并回退，证据见 `references/svdq-nvfp4-cute.md` §30。
- 官方 `bench/kernels/bench_svdquant.py`，5 shape × rank32/64/128：本次会话复测 producer geomean **1.1344×**（15/15，1.0784×–1.2129×）；这些格均不进入小 M fused 新分支，属于无关回归检查，不能把相对历史会话的增量归因于本项改动。既有三轮中位的 row-major kernel-only GEMM **1.0248×**（12/15）、row-major e2e **1.0553×**（14/15）、cute+native-D e2e **1.0462×**（14/15）仍是独立历史口径，不与本次 producer 数字拼接收益。
- 当前 row-major dispatch：`M>=16384 || (M>=8192 && N>=6144)` 走 main-first，其余 LoRA-first；受控 7 轮交错 A/B 中 main-first 只在 6/15 格胜出。native fragment D 始终 main-first。
- GEMM NCU（15 格当前 dispatch）：Tensor **84.2%**、SM 80.2%、DRAM 12.9%、L2 hit 99.9%、occupancy 17.75%、regs 168、smem 85 KiB、local load/store=0。stall：math_pipe_throttle 36.2% + wait 30.8%，long_scoreboard 18.4%，sleeping 7.5%。
- GEMM 已接近当前架构局部最优。A/SFA 全 TMA+SMEM 是最初实现，已被 hybrid G2R 击败（同 shape nsys 约 137.4us vs 117.2us）；不要再把 A/SFA TMA 作为优化方向。8M×1N 慢 20.6%，S4/独立 LoRA ring 慢约 1%，均已证伪。
- producer 仅对 **rank64、M≤512、K≤3072** 使用 fused，对 **rank128、M≤256、K≤3072** 使用 K128 async split-K，其余保持原 dispatch。rank64 NCU 20.58→18.18us，真实 FLUX 形状加权 producer 52.92→51.01ms/step；rank128/M256 NCU 24.80→12.77us，官方 Event 36.74→29.98us，M512 保持 K256。M=1 仍慢于 native，不能宣称小 M 已全面追平。
- split-K bank-conflict 路线已证伪：B CACHEGLOBAL 将 LDGSTS 冲突 282.9K→0，但 NCU 57.25→57.66us；64-bit copy 将冲突升至 603.8K 且更慢。不要再以冲突计数下降作为保留改动的理由。`quantize_uni.cu` 保持现状；rank32/16K fused 已到 DRAM 90.2% 带宽墙。
- 结论适用 PRO 5000；未在 PRO 6000/H800 复测前不要外推绝对阈值。split-K D 使用 relaxed FP32 atomics，不保证逐位可复现，D 用误差门槛。
- 后续优先级、精确 NCU 数值和禁止重复清单见 `references/svdq-nvfp4-cute.md` §31 与 `references/rfc-cuda-optimizations.md` §6。

### 8.2 历史基线（截至 2026-11-05，M=4096/N=K=3072/rank=32）

以下内容保留用于追溯早期 hybrid/TMA 迭代，不代表 2026-11-10 的当前实现：

- 当前 CuTe GEMM 已恢复为 A/SFA G2R + B/SFB/D/L1 TMA，当前 CuTe producer 直接输出 native A/SFA 与 BF16 D，无 finalize。
- 当前统一 CUDA Event 基线见 `references/svdq-nvfp4-cute.md` §17（GPU4，Event50×3轮）。M4096 rank32 kernel-only 120.22us vs native120.24us；完整层 M1024/M4096 分别 62.99/164.62us vs native63.65/168.34us。
- **rank32 大 shape 仍落后 native**：`8192x3072`/`4096x6144`/`8192x6144`/`16Kx8Kx8K` 的 cute/native 为1.026/1.020/1.047/1.064。rank128 在所有大 shape 略优于 native（0.32%–1.43%）；rank64 在 `8192x6144`/16K 退化。下一条主矛盾是 rank32/64 大 shape。
- hybrid 的机制是拆掉 A/SFA smem 中转：相对全 TMA，shared 指令/wavefront/bank conflict 降22%/18%/29%，`math_pipe_throttle` 6.00→4.61，静态 FENCE 9→2；代价是 A 重复 G2R load，global 请求升4倍、L1 hit 94.5→55.1%，但 L2 命中87%，总量仍远低于 native。
- 当前 hybrid 重测逐 k-block `A load -> B/SFB copy -> MMA`：168 regs、零 spill；12格净变化约0，2K rank32 +0.61%，8K/16K 小优0.2%–0.5%，在1%门槛内，已保留。旧"0.12%不保留"是旧 hybrid/nsys 口径。
- stages 仍只有 S3：S2 被 output overlay 64KiB > pipeline 55.3KiB 拒绝，S4 110.6KiB > 99KiB；G2R 只释放未使用的 SFA 3KiB，A/B 区仍被 D/L1 overlay 占用。要加 stages 必须先解耦 overlay。
- 剩余 0.737M bank conflict 已定位为 **LoRA BF16 D/L1 的标量 LDS**，不是 SFB。canonical `tile_to_shape(SW64 atom,(BM,rankTile,stages))` + LDSM 已将它降到 **483**，零 spill；M4096 约快0.45%、16K 约快0.42%，已保留。BK64 fallback 必须用 SW32 atom；不要重做 conflict 消除。
- FlashInfer CuTeDSL 四 shape 比 native 慢9%–15%，不移植。A-only TMA 与 native pack 不兼容（rel_l2=1.30）；producer coalesced 写回无收益（46.81→47.01us）。
- 16K NCU 排除 wave 尾部和 L2（两边37.24 waves、cute L2 95.3%）；剩余差距在 shared 装载（16.4×指令）和 TMA/mbarrier sleeping/barrier。删除3条 load-side `fence_view_async_shared` 仅±0.2%，已保留为等价简化，但没有缩小大 shape 差距。
- 三条新主循环方案均失败并回退：A/SFA前移±0.4%噪声；A/SFA双缓冲SASS过闸（R221/224、零spill）但全矩阵慢2.4%–6.1%；BK64 S5/S6/S7在16K慢26%–27%。不要再重复这三条。
- G2R 的 native pack 映射已实证：identity smooth 下 producer 的 native qact 与 native 逐字节一致，ascales 值集合一致；不要让 producer 再写 standard row-major A/SFA。
- persistent 在当前 hybrid 上按 ffpa grid-stride + epilogue_done 重测：94 tests通过，但12格慢3.0%–6.7%；light producer 288T 与 warpgroup 协议不兼容（setmaxnreg死锁/去后STACK264、慢150%–198%）；Non-WS 256T 慢1.6%–4.3%。均已回退。
- LoRA-first + 首K tile A/SFA 预取已保留：≤4K rank32/64/128 受益1%–2.6%，8K rank128/64 受益，16K rank32/64 回退约1.4%；长序列建议 native。wait 内移和 BK64/S3 无收益，未保留。
- 16K 已增加 `kLoRAFirst=false` 的 main-first 专用实例：local load/store sectors 归零，16K 相对 LoRA-first 快1.5%，2/4/8K在±0.5%内。剩余差距仍是 long_scoreboard/sleeping；下一步全 G2R 专用 kernel 或更大 tile/more-warp 结构，统一数据见 §17/§19/§21/§22。
- FLUX e2e（GPU4、1024²、28 steps、`--compile-config 'transformer'`、单次）native 6.06s / cute 6.19s / BF16 base 16.99s，即 2.80x/2.74x 于 base，cute/native=1.021。**SVDQ 路径出图不可复现**：同配置两次运行仅 34–36dB，与 native↔cute 的 33.9dB 同量级，故 e2e PSNR 不能判别 native/cute 数值差异，只能判别量化与否；kernel 等价性看 parity 用例。见 §24。
- **PRO 6000（SM120）四方对比**（native / cute+native D / cute+row_major D / FlashInfer cute-dsl）：`cute`+`row_major` D 在 kernel-only 15 格里 14 格最快（相对 native −0.5%~−10.3%），e2e 在 rank≤64 的 8/8 格最优（−3.7%~−12.6%）；rank128 时 CuTe producer 退化 22%–45%，e2e 应回退 `cute`+native D 或 native；FlashInfer cute-dsl 在 ≤8K 慢 5%–33%，只在 16K rank32 快 1.9%。数据与 dispatch 规则见 §25，未经 PRO 5000/H800 复测前不要写成默认。
- **PRO 5000 rank128 专项（2026-11-09）**：统一 `W4A4QuantizeKernel` 后，rank32 多数快 2%–16%、rank64 16K快14%/8K持平但2K–4K慢5%–6%、rank128 16K持平但2K/4K/8K慢10%–14.5%、长K慢16%。保留：rank128 D双缓冲shared归约、小M rank split2、movmatrix B装载、按M的warp/buffer分派。已证伪：16-row CTA、16-warp分组、强制2CTA、B/A swizzle、rank64 split4。完整矩阵与阈值理由见 references/svdq-nvfp4-cute.md §26，未完成全格≤1.00。split-K chunk=1 对 rank64/128 的 ≤8K 序列再快 2%–4%，长K/16K 保留 chunk=2。固定 dispatch 已落地：rank32 M≤8192、rank64 M≤2048、rank128 M≤8192 走 split-K，其余 fused；当前 rank64 2K/4K 仍 1.057/1.042–1.049，4K 最优为 4w/4buf/split2，见 §27/§28。
- `quantize` 占 e2e 的 14%–31%，且随 rank 上升；只用 kernel-only 的数字会高估收益。两套 producer 只能吃各自的权重/平滑张量（`row_major` 用 `_cute_proj_down`/`_cute_smooth`，`native` 用 fragment-packed 的 `proj_down`/`smooth_factor`），混用是静默数值损坏。
- e2e 最终目标是完整 CuTe 工作流相对旧 native 稳定降低至少 5% 延迟。

详细数据和历史负结果见参考文档。修改性能结论时同步更新本节的摘要和 RFC 状态。

### 8.3 `write_dense` 开关：融合 MLP 路径不再写被丢弃的 dense 输出（2026-11-10 已修）

**问题**：`fused_gelu_mlp` 走融合 qout 路径时，kernel 仍会跑一遍 `EpilogueDefault`（shmem unpack + 全量 gmem store），把 `[M, N]` dense fp16 写到 HBM，而调用方从不读它。FLUX 类 FF 层（M=4096、N=12288、bf16）每次多写 **96 MiB**。

**契约**：`svdq_gemm_w4a4(..., write_dense=False)` 时 Python 传 `out=None`（pybind 形参是 `std::optional<torch::Tensor>`，`Tensor{}` 不参与 `gemm_w4a4.cu` 的 dtype 推断）。两个 runtime 都支持，但实现不同：native 走 `if (out.valid())` 决定是否加载 `EpilogueDefault`；CuTe 侧**只跳过最后的 TMA store**，FP32→BF16 转换、STSM 进 smem、两次 `__syncthreads` 都必须保留，因为融合量化与 LoRA-down 归约要回读那块 smem tile。三条硬约束：

1. 必须同时给 `qout`（`write_dense=False` 没有别的产物落点）；
2. 必须给 `smooth_factor`（融合量化无条件读它）；
3. native 侧还要至少给 `bias` / `lora_up` / `lora_down` / `wcscales` 之一——`out` 缺席后它们是 `gemm_w4a4.cu` 仅剩的 dtype 来源，全为空时 `Config` 推断不出来、kernel 根本不 launch。CuTe 入口不靠这个推断（输出 dtype 固定 BF16），但**空指针 TMA 描述符**是它的等价陷阱：`mC` / `tma_c` / `d_ptr` / `l1_ptr` 都从 `out` 派生，CUTLASS 那里只有一句 `assert(false)`，而 host TU 的 `-DNDEBUG` 会把它消掉 → 必须用 `out_or_act` 占位指针构造，再靠 `write_dense` 运行期标志跳过 store。

这几条在 Python 侧 `_svdq_gemm_w4a4` 与公开 `svdq_gemm_w4a4` 各校一次。**注意 C++ 侧的对应检查是启用的**：本仓的 `-DNDEBUG` 只进 host `cflags`，不进 `cuda_cflags`，所以 `assert` 在 nvcc TU 里是活的（现场见过 `Assertion 'lora_down.shape[0] == N' failed`），坏组合会 SIGABRT 而不是"静默跳过"——因此 Python 守卫的价值是**可读的报错**，不是"唯一的防线"。返回值是 `act.new_empty((0, wgt.shape[0]))` 占位张量：dtype 跟随 `act`（即 int8）、**禁止读取**，`numel()==0` 是唯一契约。

**为什么不改变数值**：`EpilogueDefault` 按值接收 `fpsum`，只在写出去的 pack 上做 fp16 clamp；`EpilogueGelu` 才原地改累加器，且在链上位于 Default 之前。所以 qout/oscales 与 `write_dense=True` **bitwise 相同**（`test_svdquant_write_dense_false_preserves_the_fused_outputs` 断言 `torch.equal`）；`lora_act_out` 走 `red.relaxed.gpu.global.add.f32` 跨 block 原子累加，只在单 tile grid 下 bitwise 稳定，测试用 `1e-6` 容差。

**实测**（RTX PRO 5000 72GB / sm120、torch 2.11、2026-11-11；`bench/kernels/bench_svdquant.py --fused-mlp`，**NVFP4**，M=4096 / n=12288 / k=3072 / R=32，warmup 10 / iters 50，median）：

| chain | median_us | vs unfused | rel_l2 vs unfused | peak MiB |
|---|---:|---:|---:|---:|
| `unfused-mlp` | 1163.7 | 1.00× | 5.3e-05（自噪声地板） | 192.0 |
| `fused-mlp` | 933.5 | **1.25×** | 1.19e-03 | 59.7 |
| `fused-mlp+dense` | 976.8 | 1.19× | 1.19e-03 | 131.7 |

即：fp16 GELU 回写加二次量化省掉后，整条 MLP 链快 **1.25×**；其中单是 dense store 一项值 **43.3 µs ≈ 4.4%** 与 **+72 MiB** peak（dense buffer 本身 96 MiB，但 `peak` 是 max-live、两链的峰值相位不同，差值不等于 buffer 尺寸，别拿它当 tensor 大小核对）。

`--fused-mlp` 现在带 `--runtime {native,cute}` 与 `--lora-layout {native,row_major}`（2026-11-17），并且用 `SVDQW4A4Linear.load_state_dict` 建层，所以被测的确实是目标 runtime 的 pack；同 shape 下 M=4096 的 fused 链：native **1.248×**、cute+row_major **1.168×**、cute+native-D **1.175×**，M=8192 时 1.319×/1.203×/1.211×，peak 分配 192→59 MiB。CuTe 侧比 native 慢 4–12%，差距在 D 归约回读 smem 与 `finalize` 那一次 launch，见 §8.4。

INT4 侧的同类 A/B 是 op 级脚本另测的（同一台机器，M=4096/n=12288/k=3072：`write_dense` 开/关 5742 / 5800 µs）：INT4 native 的 GEMM 比 NVFP4 慢约 25×，所以同样 43 µs 在那里只有 0.8%，落在噪声里 —— "去掉 dense 只省显存不省时间"这个说法**只对 INT4 成立**，NVFP4 上它是实测的 4.4%。`fused_gelu_proj` 不受影响（它必须返回 dense 激活，保持默认 `True`）。

**e2e 上别把量化收益算成融合收益**（2026-11-17 实测，FLUX 1024²/28 步）：base 17.08s → unfused SVDQ 8.07s（**2.1×，全部来自量化**）→ fused 7.84s（融合只再快 **3.1%**）；`--compile-config 'transformer'` 档 6.00s → 5.90s（**2.0%**，inductor 已经把 GELU/量化链融掉了）。Qwen21 8 步：3.56s → 2.03s → 1.94s（+4.4%）。任何"fused 带来 2× 提速"的说法都是把两件事混在一起。

**回归口径**：`test_fused_gelu_mlp_matches_the_unfused_two_step[int4|nvfp4]` 是 fused 路径的**首个执行覆盖**，同时验证 rel-L2 < 5e-3 / cosine > 0.999 与"flag 真的传下去了"（spy `fused.svdq_gemm_w4a4`）。注意 `fused_gelu_mlp` 的第二个 GEMM 走 `linear.py` 的 import，spy 只能拦到 2 次调用。

### 8.4 融合 epilogue 与 fused SwiGLU 现状（2026-11-17，PR #1332）

能力矩阵（全部已实测，不再是 native-only）：

| 能力 | native GEMM + native producer | cute GEMM + native producer | cute GEMM + row_major producer |
|---|---|---|---|
| fused GELU MLP（`fused_gelu_mlp` / `fused_gelu_proj`） | 支持 | 支持 | 支持 |
| fused SiLU（dense-only，`fuse_silu`） | 支持 | 支持 | 支持 |
| `write_dense=False` | 支持 | 支持 | 支持 |
| fused SwiGLU（门控在 producer） | 支持 | 支持 | 支持 |
| 每链 rel-L2 门槛 | 5e-3 | 5e-3 | 5e-3 |

四条最容易踩的坑（细节与公式见 `references/svdq-nvfp4-cute.md` §32）：

1. **`value_cols` 不能重推**。producer 里"独立 gate 张量"模式下 `actualN` 已经是量化宽度，kernel 再用 `fuse_glu ? actualN/2 : actualN` 推导就会把后半列全读成 0（表现为 qact 50% 字节不匹配，而不是报错）。宽度只能由 host 传进去。
2. **独立 gate 张量必须 pad 到 256 对齐**。CuTe producer 会走满 padded M（native 有 `maxRows` 谓词所以不需要），漏了就是 assert `gate.numel()/K == M` 失败。
3. **`silu(gate)` 先舍入到 BF16 再乘 value**。这是模型自身的算术（两个操作数都是 bf16）；在 FP32 里一次舍入会让 fused 链与 unfused 差 2.3%（FP4 码翻转），看起来像"融合改变了数值"。
4. **`row_major` 融合 D 只允许 identity rank scale**。finalize 折的是"下一层"的 scale，ABI 没有传入口；非 unit scale 必须在 `_require_fusable` 与 C++ 两侧硬拒，否则静默折错系数。

融合实例的边界：只有 BN=256/BK=128 且 main-first 的 tile 有融合实例（`kFuseOut` 独立模板维度，非融合实例 SASS 不动）；其它 tile 必须**显式抛错**，不能让 `if constexpr` 落空成"GEMM 跑了但 qout 是脏数据"。

**测量陷阱（两个都会误导结论）**：

- `cache_dit.metrics.calculate_psnr` 喂 `uint8` 数组时按 256 模减，**虚高约 10 dB**；比 PSNR 前先把图转 float。
- SVDQ 各档**跨进程不可复现**（producer 的 D 用 relaxed FP32 原子累加）：FLUX 同档重跑 23.7–28.5 dB、Qwen21 31.9–32.6 dB，而 `base` 是 bit 级可复现（重跑 99 dB）。所以 fused↔unfused、native↔cute 的图像差（23–28 dB）**都在噪声带内**，e2e PSNR 不能作为等价性判据；等价性看 kernel 的 qact 逐字节与链 rel-L2。

未做：CuTe 融合链在 chain 级比 native 慢 **9–13%**，但差距**只**来自融合 epilogue 的 D 归约（只出 qout 时 1.03×，加 D 变 1.14×；native 从累加器寄存器直接 MMA，cute 要回读 smem O tile + `row_major` 的 finalize/scratch）。producer 0.82–0.91×、非融合 GEMM 0.97–1.00×，两侧 cute 都不慢，别去动它们。分档数据见 `references/svdq-nvfp4-cute.md` §32.3，方向是把 D 归约改成读累加器寄存器/单 warp 全 K，而不是再拆 kernel。

### 8.5 Fused MLP 后续路线（2026-11-20）

结论：**主体 kernel 已具备，后续瓶颈在 pass 覆盖率和正确性护栏，不在继续优化 GEMM 微架构。** 完整 pattern 矩阵、目标模型、落点和验收见 `references/svdq-fused-mlp-roadmap.md`。

**SVDQ-FP8（W8A8）的 fused MLP 已支持（PR #1559，2026-12）**：`svdq_fp8_r{32|64|128}_dq` 可通过 `svdq_kwargs["fused_mlp"]=True` 启用，配置层仍只对 `precision="fp8"` 放开；实现与 W4A4 不同（模型专属 block pass + W8A8 epilogue/producer 融合，不走 `qout/oscales` 4-bit pack ABI），详见 §8.5.1。W4A4 的 pattern 路线仍适用，但不能直接套到 W8A8。

按三类优先级推进：

1. **P0 正确性（2026-11-20 代码与单测已落地；真实 exact-GELU 模型回归待验收）**
   - qout epilogue 固定 tanh GELU，而 pass 不读 `nn.GELU.approximate`；exact GELU 会被静默改数值。先读取 `approximate`，exact 显式跳过，tanh 才融合。
   - fused 实例要求 BN=256/BK=128 的 N/K 对齐；CuTe 的 `padded_out_features` 只按 128 取整，1920/2688 等宽度可能推理期 throw。pass 装配前必须预检并 skip。
   - 对齐 FP4 pass 护栏：training/Dropout、唯一 GELU、幂等、`*args/**kwargs`。
   - 记录 `_svdq_fused_mlp_targets` 和 skip reason；零命中不能只写 debug。
   - 补 GELU 两 pass 的 detect/apply、`fused_mlp` 端到端、serialize/load、padding、compile、TP skip 和负例。
2. **P1 passes 覆盖（2026-11-20 泛化 gate + nested GELU 代码/单测已落地；真实模型验收待补）**
   - 泛化独立 gate 检测：`proj/gate_layer/out`、`up_proj/gate_proj/down_proj`、`up/gate/down`、`w3/w1/w2`，支持函数式 `F.silu`。synthetic 已覆盖 Z-Image/HiDream、ACE-Step/Cosmos、Krea2；`proj_in/proj_out` 因 StableAudio3 的 value-first half-split 不做，Lumina2 的 `linear_1/2/3 + FP32SiLU` 仍未覆盖。
   - 检测 `Sequential(Linear, GELU, [Dropout], Linear)` 或 `fc1/act/fc2`；synthetic 已验证，Wan-Animate-2、LongCat-AudioDiT、SanaWM、Kandinsky5 的真实模型 acceptance 仍待补。
   - standalone 约束要求 parent 只拥有投影/activation/Dropout，含 attention/norm 的 block 不整 forward patch；未知三投影命名不猜 value/gate 方向。
   - 不猜未知 half-split 列序；FLUX.2/3 standalone FFN 已在 P2 显式接入 gate-first，packed QKV+MLP 仍排除。每个新 pattern 必须用一个真实模型做 qact/chain/e2e acceptance。

3. **P2 kernel activation 扩展（2026-11-20 producer variants + GEGLU/FLUX standalone 已落地）**
   - producer 的 gate activation 已扩为显式 `gate_act`：SiLU、tanh GELU、exact GELU；另有 `gate_first` 处理 FLUX.2/3 的 `[gate | value]`。
   - 新增 `fused_geglu_mlp`；native/CuTe、rank16/32/64/128、M tail、独立 gate 均有对拍；两套 Klein CLI e2e 已跑通。
   - 非门控 qout 的 exact GELU epilogue 仅在 exact 模型占比显著时再做；否则长期保持"exact 跳过"更划算。
   - FLUX.2/3 packed QKV+MLP、FLUX.1 concat 整链融合属于架构专项，不混进 activation enum。

禁止把量化收益算成融合收益：FLUX 上融合本身约 +3.1%、Qwen21 约 +4.4%；e2e PSNR 受 SVDQ 原子顺序噪声影响，不能作为等价性判据。不要重复已证伪的 CuTe D 归约微优化、INT4 fused store 或 MoE 强行融合。

### 8.5.1 SVDQ-FP8（W8A8）fused MLP 与 W4A4/NVFP4 的差异（PR #1559）

**入口与约束**：仅 `svdq_fp8_r{32|64|128}_dq` 接受 `svdq_kwargs["fused_mlp"]=True`（`w4a8`/`fp6`/`w6a6`/`w1a4~w3a4` 仍拒绝）；`runtime_kernel`/`lora_layout` 必须保持默认（CuTe W8A8 runtime），拒绝 `layerwise_offload`；TP-sharded 层（`TensorParallelLinear`/`SVDQW8A8ShardLinear`）按 `tp_sharded` 跳过；训练态、active dropout、非 BF16/CUDA 回退原 forward。`smooth_strategy="identity"` 才有完整链融合（merged gate+up、partial amax、concat producer、QKV 共享）；`weight`/PTQ `activation` 仅保留 epilogue 级融合。

**结构 pass 差异（W8A8 3 个 vs W4A4 4 个）**：

| pass | W8A8 | W4A4/NVFP4 |
|---|---|---|
| `fused_gelu_mlp` | 支持（仅 tanh GELU；FeedForward/Sequential/attribute 链；FLUX 双流 block 额外挂 block 级 patch） | 支持（tanh GELU，qout 路径 + `write_dense=False`） |
| `fused_gelu_proj` | 支持（仅 tanh GELU；single-stream concat；FLUX single block 额外挂 block 级 patch） | 支持（GELU epilogue dense/qout，concat 保持） |
| `fused_swiglu_mlp` | 仅独立 gate 的 `proj/gate_layer/out` + SiLU 布局；Qwen block 额外挂 block 级 patch | 支持更多别名/布局：`up_proj/gate_proj/down_proj`、`up/gate/down`、`w3/w1/w2`、half-split、FLUX2/3 gate-first packed；`gate_act` 支持 silu/gelu_tanh/exact gelu |
| `fused_geglu_mlp` | ❌ 不支持 | ✅ 支持（value-first packed GEGLU，exact/tanh GELU gate） |

**Kernel / epilogue / producer 模式差异（W8A8 更多）**：

- **W8A8 GEMM epilogue 7 种**：`0` plain、`1` GELU(tanh)（`svdq_gemm_w8a8_act(mode=1)`，带 partial_amax）、`2` SiLU（mode=2）、`3` `BF16(acc)*side`（mode=3）、`4` residual gate（`svdq_gemm_w8a8_residual`：`BF16(hidden + BF16(gate * BF16(acc)))`，支持 `gate_rows`/`gate_mask`）、`5` merged gate+up（`svdq_gemm_w8a8_gate_up`：交错权重 + `silu(gate)*up` epilogue + partial amax）、`6` fused QKV（`svdq_gemm_w8a8_qkv`，eager 生效，compile 关闭）。
- **W8A8 producer 3 类**：plain producer（`svdq_quantize_w8a8`，支持 `identity_smooth` 与消费上一层 `partial_amax`）、concat producer（`svdq_quantize_w8a8_concat`，不物化 `[attn | mlp]`）、D-only（`svdq_lora_down_w8a8`，共享 qact 时只算 LoRA-down）。
- **W4A4/NVFP4**：GELU dense/qout epilogue（`qout/oscales` 4-bit pack，`write_dense=False` 跳过 dense HBM store）、低层 `fuse_silu` dense-only epilogue、producer `fuse_glu`（`gate_act` 三选一 + `gate_first`），支持 native/CuTe 两 runtime 与 `lora_layout=native/row_major`；没有 residual gate、merged gate+up、fused QKV、concat producer、partial amax 或 block 级 attention/norm/residual 融合。
- **W8A8 block 级融合**：pass 重绑 FLUX 双流/单流与 Qwen-Image 2.1 的 `block.forward`，复用已有模型融合核（Qwen `qwen_image21_ln_modulate` / `qwen_image21_qk_norm_rope`；FLUX fused qk-norm+RoPE 与 compile 下 LN-modulate），把 attention 输出投影和 MLP 输出投影的 residual gate 折进 mode 4 epilogue，Qwen 还复用 QKV 共享 producer + mode 6；`install_fused_modules` 必须保留带 `_svdq_fused_mlp_pass` 的 block forward，`remove_quantization_stats` 只还原带 `_svdq_fused_w8a8_patch` 的 W8A8 patch；Qwen 复用算子遵守 `CACHE_DIT_FUSED_OPS`，FLUX norm 核仅在 `is_compiling()` 下启用。
- **显存与数值**：merged gate+up 是非持久 buffer，复制 gate+up 权重（Qwen-Image 2.1 32 层约 3.0 GiB；实测 compile 峰值 +3.25 GiB，预算 ≤4 GiB）；W8A8 的 chain 验收门槛 rel-L2 < 5e-3；Qwen gated residual 保留 eager 表达式（compile 由 inductor 融合），不要换成现有 `qwen_image21_gated_residual` 核（`__hadd2(__hmul2)` 被 nvcc 收缩成单舍入 FMA，与 eager 差 1 bf16 ulp，会累积超过 5e-3）。
- **落点与验收**：实现 `src/cache_dit/quantization/svdquant/fused_w8a8.py`、`passes.py`、`src/cache_dit/kernels/svdquant.py`、`csrc/kernels/svdq/cute/fp8/{gemm/gemm_w8a8_epilogue.cu,quantize/quantize_w8a8.cuh}`；测试 `tests/kernels/test_svdquant_fp8_fused.py`、`test_svdquant_fp8_fused_chain.py`、`tests/quantization/test_svdquant_fp8_fused_passes.py`。PR #1559 四模式 5 对 ABBA 配对验收：FLUX eager 20.46%、FLUX compile 7.38%、Qwen eager 20.60%、Qwen compile 7.66%。

### 8.6 SVDQ-FP8 per-block 预研方案（未实现，2026-11-23）

**结论：中高难度，主要难点在 GEMM 主循环，不在 quantizer。** 当前 W8A8 契约是 A `[M,K]` 每 token 一个 scale、B `[N,K]` 每输出通道一个 scale，二者都不随 K 变化，所以 `gemm_fp8_main` 先对全 K 做原始 FP32 累加，再由 `apply_scales` 乘一次。目标 blockwise 契约应对齐 plain FP8：

```text
G = K / 128
qA[M,K], ascales[M,G]          # 激活 1x128
qB[N,K], wscales[N/128,G]      # 残差权重 128x128
C = sum_g( (qA_g @ qB_g^T) * ascales[:,g] * wscales[nb,g] ) + D @ L1^T + bias
```

任意一侧的 scale 随 K 变化，都不能再提到归约外；必须每个 K128 block 做 FP32 promotion 并累加。不能在现有 epilogue 上改 shape 就宣称支持。LoRA-up 仍与主分支共享 FP32 accumulator，但不能被 A/B block scale 乘到。

现有可复用证据：`csrc/kernels/fp8/gemm/gemm.cuh` 的 `Fp8BlockScaleConfig = Sm120BlockwiseScaleConfig<1,128,128,K,K>`、`Fp8BlockMainloop` 和 `tile_atom_to_shape_SFA/SFB` 已实现相同 scale 布局；`csrc/kernels/fp8/quantize.cu` 已有 1x128 activation 和 128x128 weight 量化。不能直接复用整个 `GemmUniversal` 后补 LoRA：CUTLASS block scale 在 mainloop 内，LoRA-up 是另一段 MMA，普通 EVT 做不了；只允许复用 collective/layout，不允许退回独立 BF16 GEMM。

**推荐先做自有 CuTe kernel 的 BN64 原型**：保留当前 TMA/LDSM、LoRA ring 和输出路径，把 K128 tile 的原始 partial 放到 `tCrP`，tile 末执行 `tCrC += tCrP * sa[m,g] * sb[nb,g]`，最后再做 LoRA-up 和 bias。BN128 下两份 C accumulator 预计会把当前约 168 REG 推到 spill 区；BN64 将 C 从 64 减到 32 REG，再加 32 REG partial，理论上接近原预算。`BM128/BN64/BK128/S3` 主流水 72KiB，加 LoRA 两档 24KiB，总计 96KiB，仍低于 sm120 的 99KiB 上限。该数字是设计估算，必须编译后查 ptxas 并实测，不能当作已验证结果。代价是 N/64 CTA 数翻倍、A 的 L2/TMA 流量增加；若原型性能不达标，再评估把 `Fp8BlockMainloop` 接入自定义 kernel，在 collective 归约后运行现有 LoRA MMA。后者可保留 BN128，但 pipeline、SharedStorage、register reconfig 的集成复杂度更高，且不修改 vendored CUTLASS。

实施拆分：

1. **配置与格式（低）**：默认 `per_row` 不变；增加仅 FP8 可用的 `scale_granularity="per_block"`（或等价显式字段），不能靠 scale ndim 静默猜测。`SVDQW8A8Linear`、fake schema、state-dict 与 manifest 都记录该粒度；旧 per-row checkpoint 必须原样可加载，粒度不匹配先报错。
2. **量化器与 producer（中）**：离线 residual 按 `[N/128,128,G,128]` 求 amax；producer 输出 `ascales[M,G]`，在现有 split-K 量化+D kernel 内按全局 `k/128` 取 scale。D 的全 K BF16 归约和 finalize 不变，不能调用 plain FP8 producer 后再单独补 D。
3. **GEMM（高）**：先完成 BN64 双 accumulator 原型，再做 rank32/64/128 和 ragged-M 包装；优化时优先查 register/spill、scale 读放大的指令数和 A 流量，不先动 LoRA 微优化。
4. **精度预期**：收益预计主要来自 A 的 1x128 量化。既有 FLUX 探针显示 FP8 权重的相对重构误差不随 scale 粒度显著变化，因此不能承诺 128x128 B scale 本身带来明显收益；用同一份量化 checkpoint 比较 per-row/per-block，避免随机 SVD 和 split-K 原子噪声污染排序。

验收矩阵：量化/反量化对拍（含零 block 和 padding）、rank 0/32/64/128、LoRA 不被 scale 污染、fake + fullgraph compile、两种粒度 save/load 及旧 checkpoint 兼容、同 runtime unfused 对照、FLUX 精度。性能基线（RTX PRO 5000，M4096/N12288/K3072，2026-11-23）：plain FP8 GEMM per-row 0.698ms、per-block 0.714ms；producer 0.010ms/0.016ms。目标是保留现有 LoRA 融合开销模型，不出现第二遍 dense 输出或独立 BF16 GEMM；若 BN64 明显慢于 CUTLASS per-block，再转向 collective 集成，不接受仅功能正确的慢路径直接落地。

### 8.7 SVDQ-FP6 / W4A8 实现记录与 W6A6 预研（2026-11-23）

**硬件结论已经本地执行验证，不要照抄网络截图。** SM120 没有 tcgen05 这一点正确，但“只能 MX block-scale、只支持 scale_vec::1X/UE8M0”错误：`cute/arch/mma_sm120.hpp` 提供非 block-scaled `SM120_16x8x32_TN` 的 `kind::f8f6f4`，现有 NVFP4 还使用 `SM120_16x8x64_TN_VS<E2M1,E2M1,F32,UE4M3,16>`（scale_vec::4X、block16）。最小 all-ones 探针在 RTX PRO 5000 上实际执行通过：E2M3×E2M3、E3M2×E3M2、E4M3×E2M1 的每个输出均为 K=32。编译探针使用显式 `-gencode arch=compute_120a,code=sm_120a`；简写 `-arch=sm_120a` 曾在本机生成 sm_120 PTX 并被 ptxas 拒绝，不能把该工具链现象误判成硬件不支持。

**首选非 block-scaled atom + FP32 per-row scale，而不是 MX/UE8M0。** 这样可沿用 W8A8 的 `ascales[M]`、`wscales[N]` 和“全 K 归约后只乘一次”的结构，也不需要 blockwise promotion。MX-FP6（E2M3/E3M2、UE8M0/32 元素）可作为后续对照，但不是硬件强制路径。W4A8 更不能复用 NVFP4 的 K64/UE4M3/block16 契约；混合 E4M3×E2M1 使用 K32 atom。

关键数据路径约束：非 block-scaled F8F6F4 的 A fragment 固定 4 个 b32、B fragment 固定 2 个 b32，FP6/FP4 以 **8-bit container** 进入 MMA，并非直接消费紧密打包位流。FP4 还需按 `fp4_shift_A/B` 将低 4-bit code 左移 2 位；FP6 不做该 shift。若 qweight/qact 直接以每码一字节存储，W6A6/W4A8 相对 FP8 没有运行时容量或带宽收益，只有精度损失——这种实现只能做正确性原型，禁止作为交付路径。生产路径必须保留 packed gmem；16U4 TMA 会把 FP4 展开到 2B/code 的 smem container，不要求 packed smem。`fp4_shift_B` 必须以 `typename TiledMma::MMA_Op{}` 调用；误传 `TiledMma` 会命中通用空重载，数值静默错误。

**优先级 1：W4A8，可行且改造面最小。**

- A 仍是 E4M3 `[M,K]` + FP32 `ascales[M]`，完整复用 `svdq_quantize_w8a8` 的激活量化 + LoRA-down producer；不要另起 BF16 down GEMM。
- residual B 使用 E2M1 packed `[N,K/2]` + FP32 `wscales[N]`，scale 为 per-output-channel amax/6；离线量化复用 `packing.fp_quantize` 的 LUT-argmin 语义，nibble 序固定为 even-k 低、odd-k 高；不要把 Python LUT 的 tie 行为误写成设备 `cvt` 契约。
- GEMM 使用 `SM120_16x8x32_TN<E4M3,E2M1,float>`，A 维持 W8A8 的 TMA/LDSM；B 采用 `16U4_ALIGN16B` TMA + `SM100_SU4_DU8x16_x4_LDSM_N`，再对每个 K32 block 调一次 `fp4_shift_B(MMA_Op{})`。`expect_tx` 按 packed gmem 字节计 `A+B/2`，smem 仍按展开 container 计 `A+B`。LoRA-up 仍是 BF16 并共享 FP32 accumulator，A/B scale 不得乘到 LoRA 项。
- 建议新 quant type `svdq_w4a8_r{32,64,128}[_dq]`、新模块 `SVDQW4A8Linear` 和新 pybind 名 `svdq_gemm_w4a8`；checkpoint 用独立 precision 标记 packed 布局，不走 W4A4/W8A8 loader。W4A8 不需要新的 activation producer 符号，如为 API 对称增加 `svdq_quantize_w4a8`，也只能是现有 W8A8 producer 的薄包装。
- 不含 LoRA/scale 时权重存储相对 FP8 减半；MMA 仍是 m16n8k32，不能宣称有 FP8→FP4 的算力倍率。实测 M4096/N12288/K3072/r32：W4A8 TMA GEMM 0.662ms，W8A8 0.767ms；packed-B 直接 G2R 为 4.62ms，已拒绝该慢路径。离线 FLUX 层 W4A8 误差仍显著高于 W8A8，定位是权重容量/带宽而非精度升级。

W4A8 最终实现落在 `cute/fp8/gemm/gemm_w4a8.cu`（单 TU，无 `_sm120` 后缀）与 `quantize/quantize_w4a8.cu` 薄别名。FLUX r32/r64/r128 eager 为 9.47/9.56/10.13s，compile 为 7.60/7.75/8.36s；相对 BF16 的 eager PSNR/SSIM 为 17.60/0.808、18.38/0.842、19.79/0.878，视觉结构正常但不达到 W8A8 精度。真实 FLUX r32 checkpoint 5.852GiB、494 层，加载 2.33s，加载/内存推理 9.73/9.68s，往返图 PSNR/SSIM 39.40/0.9909。NCU：Tensor 85.7%、168 REG、0 spill、DRAM 10.76%，因此停止继续调主循环。

**优先级 2：W6A6，硬件可行但后置。** 建议 quant type `svdq_fp6_r{32,64,128}[_dq]`，先用 E2M3，E3M2 作为动态范围对照。A/B 都是 FP6 packed 6-bit（4 码 3 字节）+ FP32 per-row scales，主 MMA 分别使用 E2M3×E2M3 或 E3M2×E3M2。CUTLASS 已有 `cvt.rn.satfinite.e2m3x2/e3m2x2.f32`，producer 可沿用 split-K + LoRA-down 结构，但必须新增 FP6 量化、packed activation ABI 和 A/B 两侧的 6→8 fragment 解包。权重/激活理论存储流量相对 FP8 各减 25%（不含 scale/LoRA），没有自动的 1.5× tensor-core 算力提升。只有真实 FLUX 离线误差和原型性能证明其相对 W4A8/FP8 有优势时才继续。

共同验收：packed 随机位型与饱和/零值对拍、PyTorch 解包参考 GEMM、rank 0/32/64/128、LoRA scale 隔离、ragged-M/N/K、fake + fullgraph compile、PTQ/DQ 与 checkpoint 往返、旧格式不回归、无独立 BF16 分支；最后用同一份量化因子比较 FLUX 精度和性能。先用离线 codebook/真实激活探针筛选 W6A6 与 W4A8，避免在收益不成立时投入完整 kernel。

**W1A4/W2A4/W3A4 首版（2026-11-23，本地实现）**：代码在 `cute/fp4/gemm/gemm_wNa4.{h,cu}` 与 `src/cache_dit/quantization/svdquant/wNa4.py`，共享 `gemm_w4a4.cuh` 的 `W4A4CuteTraits`（新增 `kWeightBits=1/2/3`）。W1 为 sign-only `{±1.5}`，W2 为 `{±0.5,±1.5}`，W3 为 low2 magnitude `{0.5,1.5,3,6}` + 独立 sign plane；三者都沿用 per-16 UE4M3 + per-channel coarse scale。B 不再做 1/2/3-bit SW32 atom：消费者线程把 packed B 直接解码进既有 E2M1 B smem 布局，再用原 LDSM；`kTxBytesMain` 在 packed 模式只计 SFB，否则 `full` barrier 会死锁。W1/W2/W3 的 E2M1 展开与“load-time 展开后走未改 W4A4”的 oracle 已做到逐位相等；W3 low plane 是 2-bit，提取步长必须用 `kLoBits`，不能误用总位宽 3。**实测 on-chip 解码路径（消费者每 K tile 从 gmem 解码到 sB）在 M4096/N12288/K3072 约 2.52ms，而 W4A4 0.46ms，已证明不可交付**；生产 forward 改为 `expand_wna4` 轻量 CUDA kernel 生成**单层瞬时 E2M1 workspace**，再调用未改 W4A4，实测约 0.49ms（≈1.06×），持久权重仍是 1/2/3-bit，峰值只多一个投影。后续若要把 workspace 也消掉，需要 TMA staging + 向量化 S2R，当前未完成。后续已补 DQ/PTQ/checkpoint/CLI；fused MLP 仍拒绝。W1/W2 扩展 rank512/256，并新增可选三阶段 `wmicroscales`（每 byte 4 个 2-bit exponent）。`packed_a4_inner_group` 默认 4（`[N,K/16]`），可设 2（`[N,K/8]`，每 2 个 K 元素共享 exponent，仅 W1/W2 三阶段）；expand 与 on-chip 解码都用 `micro_index=(k)/(4*inner_group)` 与 `shift=(((k%(4*inner_group))/inner_group)+i/inner_group)*2`，由共享 `packed_a4_nibble(bits, code, inner)` 折叠成 E2M1。`inner=-1` 的两级数值逐位不变，但内核形参、常量块和 packed 解码分支均有变化，未做 SASS diff。FLUX 实测 W2r512s3 从 r32 两级的 PSNR 11.49/SSIM 0.536 提升到 17.39/0.780，接近 W3r32 的 17.20/0.794；但 rank512 的 LoRA 占 23.2%，三阶段总权重约 9.27GiB 高于 W4A4r32 的 6.53GiB，因此定位为质量救援而非省显存。

**WNa4 e2e 性能状态（2026-11-24，未追平 W4A4）**：`expand_wna4` 已改为 G=4 快路径：每线程 32 个 K 元素、W1 4B/W2 8B/W3 8B low+4B sign 向量 load、16B `uint4` store、4 权重 shared LUT；G=2 与非 32 对齐仍走 reference。NCU 最大层 expand 从 73.1us 降到 12.9us，指令 64.3M→6.2M，branch divergence 703,833→4,608；nsys 稳态仍约 19us/call，e2e 仍与 expand 总时间同量级。FLUX 同 rank：W2 r32 6.33、r64 6.60；W3 r32 6.36、r64 6.66；W4 r32 6.01、r64 6.19，即 packed 仍慢 5–8%。Qwen-Image-2.1-Turbo 2048²、8 steps、compile + VAE tiling：BF16 18.24s/13.00GiB；W2 r32 11.75s/2.60GiB、r64 11.84s/2.75GiB；W3 r32 11.76s/3.00GiB、r64 11.88s/3.16GiB；W4 r32 11.21s/3.82GiB，packed 慢 4.8–6.0%。**保留单层约 18MiB workspace，未启用跨层缓存/CUDA Graph；用户明确接受当前差距。** on-chip 负结果：consumer 直接 decode 4.9ms，32-bit smem store 只从 5.385ms 降到 4.703ms；NCU 1.8B instructions、18.4% occupancy、4.7M shared bank conflicts，不能替代 expand。后续三条路线：① 两个 18MiB workspace 的跨层预取（上一层 GEMM 期间 expand 下一层；需 block 级/顺序 trace 与 fallback，compiled repeated block 内不能捕获 next 指针）；② TMA/cp.async packed 权重进 SMEM + producer warp 向量解码，省 workspace 往返，但需额外 SMEM 与流水改造；③ `expand_wna4_into` + 固定 out buffer 的 workspace 复用/CUDA Graph（当前 side-stream+动态分配会挂起，单独预计只省 0.05–0.12s）。所有方案必须先跑 `test_svdquant_wNa4.py` 位对拍，再以同 rank FLUX compile e2e 验收。

**W3 可选 stage3（2026-11-24，默认仍 stage2）**：W3 保持 3-bit code（sign+2-bit magnitude），可选 per-8 1-bit selector 在两张某 E2M1 magnitude 表 `{0.5,2,4,6}`、`{0.5,1.5,3,6}` 间选择；`wmicroscales` 为 `[N,K/64]`，`+0.125 bit/weight`。FLUX r32/r64 显存 5.15/5.47→5.32/5.64GiB。离线真实 residual NMSE：baseline 0.0316、per-8 1-bit 0.0208、per-16 2-bit 0.0214、per-8 2-bit 0.0177；同码率下 per-8 1-bit 最优，per-8 2-bit 再降约15%但 selector 码率翻倍。FLUX W3r32 stage3 e2e 6.34s，PSNR/SSIM 17.073/0.79439，对比 stage2 17.054/0.79424；W4r32 19.301/0.82608，说明 residual codebook 不是主要误差源。结论：W3 stage3 只作 opt-in 精度实验，默认 stage2；不优先实现 per-8 2-bit。开关 `packed_a4_stages=3` / `--svdq-config packed_a4_stages=3`；编码器 `quantize_residual_w3_stage3`，expand `expand_wna4_w3_stage3_kernel`，on-chip `packed_a4_w3_table_nibble`。

**W1 packed few-shot（2026-11-24，实验性）**：原 `wNaN` 对 packed A4 硬拒绝 few-shot；现改为 packed 也 arm `SVDQFewShotRuntimeController`，finalize 时用 resolved smooth 直接走 `_quantize_linear`；W1 允许 `few_shot_auto_compile=True`，默认路径不变。FLUX 1024²、28 steps、compile、`few_shot_steps=2`、stage3+G2：W1 r32 7.21s/3.77GiB 仍是色块/结构噪声（PSNR 8.15/SSIM 0.310），W1 r64 7.49s/4.09GiB 生成可辨识的猫+牌子（文字不完美，PSNR 9.60/SSIM 0.434 主要受构图差异影响）；同 r64 无 few-shot 是模糊色块。结论：few-shot 把 W1 的有效门槛从 r256 降到 r64 左右，但 r32 仍不可用，W1 仍只作实验档。

## 9. 模型专属算子族（`csrc/kernels/models` + `src/cache_dit/kernels/models`）

`comm` / `attn` / `svdq` 是**框架级**能力，`models` 是**模型级**：算子只服务一个 vendored 模型，随模型进仓，不承诺通用性。多出来的一层是「模型侧调用点」，它承担框架级三族没有的义务——**未命中融合时必须数值不变**。

### 9.1 三段布局

```text
csrc/kernels/models/
  models.cpp                 # 族级 registrar：register_models_ops(ops) 逐个调 per-model registrar
  <model>.h                  # cache_dit::models 下的 void 入口声明（out-param）
  <model>.cpp                # register_<model>_ops(py::module_&)：只挂 pybind，不含计算
  <model>_<op>.cu            # 一个算子一个 TU

src/cache_dit/kernels/models/
  __init__.py                # re-export 公开包装（可用性统一走 kernels/cuda_ext.py）
  _<model>.py                # 六段模板（同 §2 第 5 步），公开名带模型前缀 <model>_<op>

src/cache_dit/models/pipelines/<model>/
  fused_ops.py               # 模型侧调用点：前置条件 + 逐位等价 eager 回退 + 开关
```

与框架级三族最大的结构差异：**本族内部再分层**。`models.cpp` 是族级 registrar（`register_models_ops`），各模型只提供 `void register_<model>_ops(py::module_& ops)`，在 `models.cpp` 里加一行调用即可；新增模型不加 extension，也不用改 `csrc/kernels/ops.cpp`，只要把新文件加进 `setup.py` 的 `_required_models_sources()`。

### 9.2 命名

| 对象 | 规范 | 例 |
|---|---|---|
| kernel TU | `{model}_{op}.cu` | `boogu_qk_norm_rope.cu` |
| 声明头 / pybind TU | `{model}.h` / `{model}.cpp` | `boogu.h` / `boogu.cpp` |
| C++ namespace | `cache_dit::models` | — |
| 公开 torch 算子 | `{model}_{op}` | `boogu_scaled_rms_norm` |
| Python 模块 | `kernels/models/<model>.py` | `boogu.py` |
| extension | `cache_dit._C_ops`（全部四族共用） | — |
| 融合开关 | `CACHE_DIT_FUSED_OPS`（三态，全部模型族共用） | — |

开关统一为 `CACHE_DIT_FUSED_OPS`，解析点只有 `models/pipelines/env.py`，四族（flux2_klein / flux3_klein /
qwen_image21 / boogu_image）共用，**不提供按模型的开关**。三态：未设置 = 关，由各自的安装点调
`activate_fused_ops()` 打开——三族走 `install_fused_modules()`（唯一安装漏斗，4 个调用点都走它），
`boogu_image` 没有独立安装步，激活点是构造 `BooguImageTransformer2DModel`；因此只有走 cache-dit 自有入口
（`_XxxPipeline`、`BooguImagePipeline`、`flux3_fused` CLI、`upgrade_transformer()`、qwen21 的 patch functor）
才会生效；`1` = 开；`0` = 关。**不要再新增 `CACHE_DIT_{MODEL}_*`**。逐算子白名单是代码常量
`ACTIVE_OPS`（一个模型的算子集合一个元组），A/B 时用赋值收窄，不要再给它配 env。

实测预期（torch 2.15，RTX PRO 5000）：eager 臂 −13~17%，compile 臂持平（inductor 已把同一条点式链融到
DRAM 墙，图内 opaque op 反而碎图）。给新模型写这一族时，不要承诺 compile 臂提速。

### 9.3 模型侧 `fused_ops.py` 是契约的一部分

1. 每个算子一个 `apply_<语义>()`，函数体就是 `if 前置条件: kernel else: 融合前的表达式`；**回退分支必须与融合前字面等价**（同 dtype、同运算顺序、同 `unsqueeze` 位置），否则 CPU / 非 bf16 / DTensor / offload 场景会静默改数。
2. 前置条件必须覆盖 C++ 侧全部 `TORCH_CHECK`：dtype、contiguous、`storage_offset()==0`、`is_cuda`、形状、8 元素/16B 对齐、通道上限；再叠加模型语义限制（`B==1`、norm 无 bias、只认自己的 RMSNorm 标记，不能顺手把 `nn.LayerNorm` 也当成 RMSNorm）。
3. 开关是统一的 `CACHE_DIT_FUSED_OPS`（三态）：模块级 `FUSED_OPS_ENABLED = fused_ops_default()`（未设置=False），由 `install_fused_modules()` 首行 `activate_fused_ops()` 打开，只有显式 falsey（`0/false/off/no`）能挡住这次激活；另留 `set_<model>_fused_ops_enabled()` 给 parity 测试。生效时机：必须在本进程第一个 fused pipeline 之前设置——激活只写 True，而 qwen21 的 qkv seam 是进程级模块替换。
4. `weight.is_cuda` 这类检查不是冗余：layerwise offload 期间 norm 权重可能还在 CPU，漏掉就从「优雅回退」变成 kernel 里硬报错。

### 9.4 构建与测试

- `_required_models_sources()` 用 `csrc/kernels/models/*.cu|cpp` 的 glob，新增模型**不需要**动 `setup.py`；只有新增「族」才需要 §5.1 的 6 处。
- 每模型一份 `tests/kernels/test_<model>_model_ops.py`：`FakeTensorMode` 注册、算子 vs 参考实现、`fullgraph=True` compile smoke、边界回退（非法通道 / 非连续 / 错 shape）、**模型级 fused-vs-eager forward 对照**、开关名字与解析断言。
- `tests/kernels/test_ops_dispatch.py` 的参数表要加本族条目——该表手工维护，漏了不会有任何报错。
- 想证明「默认真的生效」不要只读代码：给三个公开包装器加计数，或在 profiler 里查 `cache_dit_cuda_ops::<model>_*` 与具体 kernel 名；调用次数与 profiler `count` 必须逐一相等。

### 9.5 硬规则

- schema 形参顺序 = C++ 形参顺序 = bridge 调用顺序，三者任一写反都不报错、只静默算错。
- 不要因为「模型侧 batch 恒为 1」就在 kernel 里假定 `B==1`：`per-channel` 融合显式限制 `B==1` 并回退，docstring 写明边界。
- 模型级 CP/TP 分片（DTensor）会改变输入布局，融合前置条件要能识别并回退，不能让分片张量进 kernel。
