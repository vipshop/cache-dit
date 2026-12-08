# SM120 TP-Overlap 内核设计说明

本目录实现 SM120 单机 TP2/TP4 的**行分段 GEMM + PCIe AllReduce 通算重叠算子**，统一覆盖 **Native FP8**、**SVDQ W8A8** 与原生 **BF16** 行并行层。仅在构建目标包含 `120a` 时由 `setup.py` 编入单一扩展 `cache_dit._C_ops`（经 `gc_tp.h` 注册进 `../ops.cpp`）。

---

## 一、核心设计理念

1. **Green Context 隔离换确定性**：让 GEMM 与 AllReduce 独占各自的物理 SM 和独立硬件工作队列（`GREEN_CTX_BALANCED`），以资源隔离换取低干扰、可预期的计算与通信性能。
2. **少量专用 SM + 按负载权衡通信开销**：
   - **少量 SM 保通信**：按 8 SM 对齐保住计算区，余数给通信（PRO 6000 `184+4`、PRO 5000 `104+6`）——4 SM 归约即达 `418 GB/s`，远超 PCIe 5.0 传输速率，多切反而触发 GEMM wave 掉速（`176+12` 慢 `22.6%`）。
   - **主力走 Copy Engine**：SM-Push 在 PCIe 5.0 仅 `~40 GB/s` 且占 SM 自旋；换用零 SM 占用的 Copy Engine + 硬件 `cuStreamBatchMemOp_v2`，消灭自旋并打到 `~53.5 GB/s`（折合 97.6% PCIe 5.0 线速）。
   - **FlashInfer 仅复用两模板**：只在 Unit E4M3、TP8 或无 MemOp 时回退，绕过顶层分发，仅直调 `ipc_tp2_remote_push_kernel`（TP2）与 `ipc_rsag_push_param_kernel`（TP4/8）两个 SM-Push 模板。
3. **CUTLASS 模板解耦“硬件 × 负载 × PCIe 拓扑”调优**：C++ 侧通过 5 档 CUTLASS SM120 SOL 模板与 active SM wave 代价模型（`ceil(tiles / active_sms) × wave_cost`）自动选型，Python 侧按无量纲通算比 $R = T_{\text{gemm}} / T_{\text{comm}}$ 动态分块，将硬件规模、算子形状和 PCIe 拓扑彻底解耦，一套代码泛化 PRO 5000 / PRO 6000。
4. **协议解耦 + DTensor 薄适配收口**：Torch/pybind 编排与纯 CUDA 通信协议拆分（2,400 行 FlashInfer 头文件锁死在单一回退 TU），计算核直接复用既有 `../fp8/`、`../svdq/` 与 `cuBLASLt`；框架层经 DTensor 薄适配层统一接入，仅暴露布尔开关 `tp_overlap`。

---

## 二、整体架构与模块组织

![SM120 Green-Context TP-Overlap 端到端架构](assets/tp-overlap-architecture.svg)

> 可编辑矢量源：[tp-overlap-architecture.svg](assets/tp-overlap-architecture.svg)

| 文件 | 职责 |
| :--- | :--- |
| `gc_tp.h` / `gc_tp.cpp` | 薄 Torch/pybind 编排层：`PcieWorkspace`、`Plan::run_overlapped` 统一调度模板与算子注册；不含任何 `__global__` 核函数 |
| `green_ctx.h` | X-macro 动态解析 CUDA Driver API；RAII 管理 `GreenContextPair` 及均衡工作队列回检 |
| `comm_common.h` | 共享 IPC Slab 字节布局、`IpcGroup`、`CeCommStreams`、`Tp4SpanDesc`、状态检查宏与后端声明 |
| `comm_tp2_ce.cu` | **TP2 主力**：Copy Engine + `cuStreamBatchMemOp_v2` 3 槽无自旋环协议 + 共享 `bf16_add_inplace_kernel`（无 FlashInfer 依赖） |
| `comm_tp4_ce.cu` | **TP4 主力**：Dual-Half Bijection Copy Engine 协议 + `tp4_barrier4_kernel`（复用 `launch_bf16_add_inplace`，无 FlashInfer 依赖） |
| `comm_flashinfer.cu` | **回退与 E4M3**：唯一 `#include <flashinfer/comm/pcie_ipc_all_reduce.cuh>` 的 TU，封装 `reduce_e4m3_chunk` 与 `reduce_bf16_chunk` |
| `gemm_bf16_lt.{h,cpp}` | `Bf16LtGemm`：按 `(device, m, n, k)` 预基准选优并缓存 `splitK=1, workspace=0` cuBLASLt 执行器 |
| `gemm_unit_e4m3.cu` | Unit-scale SM120 CUTLASS E4M3 行分段 GEMM（配对 FlashInfer） |

> 既有内核仅做最小接线：`../fp8/gemm/gemm.cuh` 与 `per_*.cu` 增加 `max_sm_count` 透传和 bias-free SOL 波次分发；`../fp8/quantize.cu` 补单行非 16B 对齐安全克隆；`../svdq/cute/fp8/gemm/gemm_w8a8.{h,cu}` 新增 128 行分段直调入口 `launch_gemm_w8a8_rows`。

---

## 三、通信后端、执行流水线与正确性保证

| 后端 | 适用场景 | 核心做法 |
| :--- | :--- | :--- |
| **TP2 CE + MemOp** | TP2 BF16 / Scaled FP8 / SVDQ | 3 流 4 事件：Copy Engine 搬运 + 硬件 MemOp 维护 3 槽环形标志（零自旋，~53.5 GB/s），末块回计算流全宽收尾 |
| **TP4 Dual-Half CE** | TP4 BF16 / Scaled FP8 / SVDQ | 每片拆双半区在 4 槽间无冲突对传，靠 1-CTA 设备屏障同步，按固定 rank 顺序归约 |
| **FlashInfer SM-Push** | Unit E4M3、TP8 或无 MemOp | 4 CTA 由 SM 直接写对端并以全 0 哨兵轮询，模板特化零改动支持 E4M3 与位精确 BF16 |

### 1. TP2 三引擎执行流水线

![TP2 Green-Context 三引擎执行流水线](assets/tp2-greenctx-swimlane.svg)

> 可编辑矢量源：[tp2-greenctx-swimlane.svg](assets/tp2-greenctx-swimlane.svg)

### 2. 共享 IPC 内存、归约核与无状态 MemOp 时序

![共享 IPC 内存、归约核与无状态 MemOp 时序](assets/tp2-memop-protocol.svg)

> 可编辑矢量源：[tp2-memop-protocol.svg](assets/tp2-memop-protocol.svg)

### 3. 关键正确性保证

- **组内统一校验**：初始化时全组同步检查 SM120、P2P 连通和互斥配置，任一卡不满足即同步报错，不静默回退也不死锁。
- **BF16 累加序一致**：cuBLASLt 锁定 `workspace=0`（`splitK=1`），既不抢通信 SM，也保证分段结果与整块 `torch.mm` 逐位一致。
- **FP8 跨 tile 位精确**：正/转置 tile 统一按 `b_scale * (a_scale * acc)` 相乘，单行量化遇到非 16B 对齐的切片会先克隆再加载。
- **TP4 固定顺序归约**：严格按 `(((r0 + r1) + r2) + r3)` 累加，消除多卡浮点结合律差异。
- **FlashInfer 哨兵无损转义**：发送前通过模板特化把真实 `0` 临时转义（E4M3 用保留 NaN，BF16 按位偏置 `+1`），避开全 `0` 空槽哨兵并完整保留 `±0.0`。
- **SVDQ 与编译零漂移**：SVDQ 只对有效行通信，回退时改用整张量归约避免提前舍入；编译侧透传 `deterministic=True` 与有序副作用标记，防止重排或精度漂移。
- **CUDA Graph 安全重放**：TP2 标志每片自动 `0 → 1 → 0` 归零，TP4 由设备自增序号驱动屏障，配合单入口 Fork 与末块 Join，不依赖 host 状态即可任意重放。
- **排空后逆序退场**：释放时 Python 侧先同步并用双 barrier 确保解绑后再释显存，C++ 侧先排空两个 Green Context，再按“流 → 上下文 → 事件”逆序销毁。

---

## 四、设计

### 1. FlashInfer PCIe All-Reduce 接入

#### 1.1 直调 FlashInfer 最底层两个 SM-Push 模板

通信数据量足够的情况下 FlashInfer 的 SM-Push 带宽上限仅 `~40 GB/s`（Copy Engine 可达 `~53.5 GB/s`，端到端再省 `13.8–21.2 ms`），且常驻 SM 自旋既会与 GEMM 争抢算力和 L2，又会在 TP4 下引发 PCIe 写拥塞（退化 `+32.3%`），因此不作为默认通信内核。回退时仅在 `comm_flashinfer.cu` 中跳过顶层 `all_reduce()` 分发，以 `4 CTA × 1024 threads`（`PDL = false`）直调最底层的两个模板：TP2 用 `ipc_tp2_remote_push_kernel`，TP4/TP8 用 `ipc_rsag_push_param_kernel`。

#### 1.2 全 0 哨兵同步与零值无损模板特化

FlashInfer 不使用独立信号量，而是以全 `0` 作为空槽哨兵原地轮询、读完即清 `0`，并靠 IPC 头 `[0..263]` 的 epoch 状态在双缓冲间切换防覆盖。为避免真实 `0` 误触发空槽，`comm_flashinfer.cu` 在不改第三方头文件的前提下通过模板特化对 E4M3（`E4m3x4`/`E4m3RsWord`）做保留 NaN 转义、对 BF16（`Bf16Pair`/`Bf16RsPair`）做 lane 饱和 `+1/-1` 编解码，保住 `±0.0` 且逐位无损。

#### 1.3 回退触发边界与共享 IPC 头隔离

FlashInfer 仅在三类场景触发回退：调用无缩放的 Unit-scale E4M3（`mode=None`，输出为 FP8 E4M3 而 Copy Engine 归约核仅支持 BF16）、TP8（Copy Engine 仅覆盖 TP2/TP4，含 TP4 单槽 `< 256 B` 极小张量），或 TP2 运行时未能从 `libcuda.so.1` 加载 `cuStreamBatchMemOp_v2`/`cuMemcpyDtoDAsync_v2` 驱动符号时。两套后端共享一份 `PcieWorkspace`，但 IPC 头与 payload 都隔离：`[0..263]` 归 FlashInfer、`[272..511]` 归 Copy Engine，之后依次放置两个独立的 `2 * world_size * capacity` 字节数据 arena。CE 遗留的非零 payload 因此不会被 FlashInfer 的全零到达哨兵误判为新数据；代价是每 rank IPC slab 数据区相对单 arena 版本翻倍，chunk capacity 与协议分块不变。

### 2. Green Context 与多流同步

#### 2.1 搬运零 SM 与归约隔离的多流分工

AllReduce 包含跨卡搬运和本地归约两步：跨卡搬运交给不绑 Green Context 的高优先级 `ce_stream` 驱动硬件 Copy Engine，全程 **0 SM 占用**；数据落盘后的原地累加（`bf16_add_inplace_kernel`，TP4 另含 1-CTA 屏障）仍需 SM 计算，因此放进物理隔离的 **Comm GC**（`4`/`6` SM，`comm_stream`/`barrier_stream`）。后台归约既不抢占 **Compute GC**（`184`/`104` SM，`compute_stream`）上并发执行的下一段 GEMM，又各自享有独立的 `GREEN_CTX_BALANCED` 硬件队列，流间仅靠预分配的无计时事件（TP2 共 4 个）协同。

#### 2.2 硬件 MemOp 实现无自旋与无限次 CUDA Graph 重放

TP2 的锁槽、等数据与写标志全部由 GPU 前端命令处理器经 `cuStreamBatchMemOp_v2` 在流队列中完成，数据未到前不发射 SM kernel，彻底消除 SM 空转与跨上下文死锁。3 槽环标志每片均对称 `0 → 1 → 0` 原地归零（先清本地标志再释放对端 `slot_busy`），不依赖 host 递增状态，任意分片与无限次 Graph 重放行为完全一致。

#### 2.3 排空在途任务后的逆序资源释放

为避免 Green Context 上仍有在途异步任务时销毁流或上下文触发驱动报错，`~PcieWorkspace()` 先经 `GreenContextPair::destroy()` 用 `cuGreenCtxRecordEvent` 排空两个上下文，再严格按“流（`barrier` → `compute` → `comm`）→ Green Context → 事件与 `ce_stream`”的逆序释放资源。

---

## 五、端到端验收记录

以下 2K/4K 数字沿用 PR #1481 的原始验收，并非每次 focused unit 回归都会重跑。环境为 **4× RTX PRO 6000（SM120，PCIe）**，`MiniMaxAI/MiniMax-H3-Image`，TP2×Ulysses2、head-chunk G2、FFPA-FP8、FP8 通信、online AdaLN、`transformer,vae` compile，CPU seed=123。`hot5` 是 steady-state denoiser step 延迟；每个开启/关闭对的 denoised latents 均逐位相同，PNG 差异来自 compiled VAE 的既有漂移。

| 分辨率 | 精度 | `hot5` 关闭 → 开启 | step 加速 | E2E 关闭 → 开启 | PNG PSNR |
| --- | --- | ---: | ---: | ---: | ---: |
| 2048² | Native FP8 | 176.79 → 161.65 ms | 1.094× | 1.68 → 1.59 s | 70.83 dB |
| 2048² | BF16 | 223.89 → 184.93 ms | 1.211× | 1.97 → 1.73 s | 73.60 dB |
| 2048² | SVDQ W8A8 | 193.13 → 169.40 ms | 1.140× | 1.78 → 1.64 s | 69.31 dB |
| 4096² | Native FP8 | 772.11 → 657.28 ms | 1.175× | 5.71 → 5.02 s | 74.77 dB |
| 4096² | BF16 | 944.71 → 802.35 ms | 1.177× | 6.74 → 5.89 s | 74.98 dB |
| 4096² | SVDQ W8A8 | 832.60 → 711.45 ms | 1.170× | 6.07 → 5.34 s | 74.77 dB |

复现时用 `tp_overlap=false/true` 做 A/B，并将 `height/width` 设为 2048 或 4096；BF16 省略 `--quantize-config`，SVDQ W8A8 改传 `--quantize-config 'svdq_fp8_r128_dq'`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m cache_dit.generate \
  MiniMaxAI/MiniMax-H3-Image \
  --parallel-config 'tp=2,ulysses=2,ulysses_head_chunk=true,ulysses_head_chunk_groups=2,text=true,vae=true,tp_overlap=true' \
  --quantize-config 'float8_per_row,backend=cache_dit' \
  --attn-config 'ffpa,bits=8' \
  --quant-communicate-config 'bits=8' \
  --offload-config 'adaln_online' \
  --compile-config 'transformer,vae' \
  --sampling-config 'height=2048,width=2048,seed=123,generator_device=cpu' \
  --prompt "$PROMPT" --warmup 2 --repeat 8
```

原始大模型矩阵未覆盖 PRO 5000 或 live 4-GPU Ray Serve；这些边界不能用 focused unit 结果替代。日常修复回归使用 `tests/kernels/test_tp_overlap.py`、SVDQ producer/alias 测试与 `tests/ray/test_ray_wrapper.py`，不要求每次重跑上述 2K/4K 模型。
