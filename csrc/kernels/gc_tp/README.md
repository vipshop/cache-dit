# SM120 TP-Overlap 内核设计说明

本目录实现 SM120 单机 TP2/TP4 的**行分段 GEMM + PCIe AllReduce / TP2 2D SP ReduceScatter & AllGather 通算重叠算子**，统一覆盖 **Native FP8**、**SVDQ W8A8（AR）** 与原生 **BF16** 并行层。仅在构建目标包含 `120a` 时由 `setup.py` 编入单一扩展 `cache_dit._C_ops`（经 `gc_tp.h` 注册进 `../ops.cpp`）。

---

## 一、为什么做 TP-Overlap

在多卡张量并行（TP）里，每个 **按行切分（RowwiseParallel）** 的线性层（如 `attn.to_out`、`ffn.down_proj`）都要按顺序做两件事：**本地算完 GEMM → 跨卡做一次 AllReduce 求和**。

在 RTX PRO 5000 / 6000 这类 SM120 工作站上，这一步的开销会被明显放大：

1. **计算快、通信慢且串行执行**：SM120 的 FP8 算力高，但卡间走 PCIe 而非 NVLink。基线实测中，单次串行 NCCL `AllReduce` 耗时是本地 FP8 GEMM 的 **3.5–3.7 倍**；默认在同一 CUDA 上下文里串行执行，计算期间 PCIe 链路空闲，通信期间上百个 SM 又处于等待状态。
2. **多精度缺少统一的 DTensor 适配层**：Cache-DiT 中 Native FP8、SVDQ W8A8 和普通 BF16 的行并行层此前各自实现，无法在混合精度部署下复用同一套通算重叠机制。
3. **PyTorch 原生 Async TP 不适用**：PyTorch Async TP 要求把整个模型改成 Sequence Parallelism（改张量布局、拆 `ReduceScatter`/`AllGather`），且只支持 `torch.compile` 下的原生 `mm` / `_scaled_mm`，无法覆盖 Cache-DiT 的自定义 FP8 和 SVDQ 算子，在 FP8 下还容易因 Python 派发开销反而变慢。

因此，本实现采用**不改模型结构、按行分段流水**的方案：将整块 GEMM 沿行（token）维度切成多段，算完第一段就立即启动 PCIe 传输，同时继续算下一段并对已到达的数据做归约，把计算和归约隐藏进 PCIe 通信时间里。

---

## 二、核心设计理念

### 1. 架构选型：DMA 搬运 + 本地累加 + 硬件 MemOp 无自旋握手

在 PCIe 拓扑下，TP Row Parallel linear 层的 `GEMM + AllReduce` 瓶颈在于**通信大于计算**，overlap 的核心是先把通信做快，再用通信窗口去掩盖计算。围绕“压低通信耗时、最大程度复用既有量化内核”这一目标，本实现采用如下选型：

- **拆分 AllReduce，用 Copy Engine + 硬件 MemOp 替代 SM-Push**：数据量充足时，实测 TP2、PCIe 5.0 ×16 下 NCCL `RING_LL` 有效带宽约 `36.0–38.9 GB/s`，FlashInfer PCIe AllReduce 上限仅 `~40 GB/s`，而硬件 Copy Engine DMA 可达 `~53.5 GB/s`。为此将 AllReduce 拆成“Copy Engine 跨卡搬运”与“独立本地归约 kernel 累加”两步，并由硬件 `cuStreamBatchMemOp_v2` 完成无自旋握手，让高带宽 DMA 与分段 GEMM 严丝合缝地咬合。
- **双流并发用 Green Context 隔离资源，4 SM 归约即可不阻塞流水**：分段 GEMM 与本地归约走双流并发，通过 Green Context 做 SM 物理分区，即可将两者的 SMEM、寄存器与硬件工作队列等资源隔离开。SM120 要求按 8 SM 向下对齐划分算力分区；归约 kernel 只要本地吞吐高于 PCIe DMA 搬运带宽，流水线就不会阻塞——本地显存带宽远超 PCIe，加上前序 GEMM 刚写完 `dst`、CE DMA 刚写入 `local_slot`，单遍读写的累加算子可充分吃满大容量 L2 Cache（如 PRO 6000 的 `128 MiB` L2）的命中优势，因此归约区只需 4 个 SM，其余 SM 全部留给 GEMM。
- **非侵入复用既有计算核，靠“挪指针”驱动分段流水**：Cache-DiT 已集成大量 CUDA/CUTLASS 量化 kernel，为不破坏现有编译与生态、并解耦“硬件 × 负载 × PCIe 拓扑”的调优复杂度，不对既有算子做侵入式修改。类比 GEMM 内部在 SMEM/TMEM 上开缓冲做流水，这里直接在行维和 IPC 环槽上分段推进：底层所有 GEMM kernel 内部都不加 `for (chunk)` 循环，也无需感知分段重叠，只通过计算行偏移修改传入的裸指针。所有“按行推进与并发编排”统一收进 `Plan::run_overlapped()`，各 GEMM 侧仅靠“挪裸指针 + 限 SM / 锁 `split-K` + 考虑 wave quantization 的 tile 选取”即可无痛接入整套流水。
- **双轨协议解耦，“默认零侵入 + 原生快速路径可选”**：默认 `tp_backend="dtensor"` 保留原有 `TpShardLinearMixin`（Native FP8、SVDQ W8A8）与 BF16 `RowwiseParallel` 的 AR 通算重叠路径；显式配置 `tp_backend="native"` 后，在 `distributed/tp/` 纯本地 `TensorParallelLinear`（`ColumnParallelLinear` / `RowParallelLinear`）上经 `tp_overlap.py` 的零导入探测（`_OverlapEntry`）统一接入 Native FP8 与 BF16 的 AR 及 TP2 2D SP RS/AG 重叠，不改动任何模型代码。

### 2. 核心设计原则

1. **Green Context 隔离换确定性**：让 GEMM 与 AllReduce 独占各自的物理 SM 和独立硬件工作队列（`GREEN_CTX_BALANCED`），以资源隔离换取低干扰、可预期的计算与通信性能。
2. **少量专用 SM + 按负载权衡通信开销**：
   - **少量 SM 保通信**：按 8 SM 对齐保住计算区，余数给通信（PRO 6000 `184+4`、PRO 5000 `104+6`）——4 SM 归约即达 `418 GB/s`，远超 PCIe 5.0 传输速率，多切反而触发 GEMM wave 掉速（`176+12` 慢 `22.6%`）。
   - **特化实现走 Copy Engine**：TP2/TP4 特化路径采用零 SM 占用的 Copy Engine + 硬件 `cuStreamBatchMemOp_v2`（TP4 辅以 1-CTA 设备屏障），消灭 SM-Push 自旋并打到 `~53.5 GB/s`（折合 97.6% PCIe 5.0 线速）。
   - **FlashInfer 仅复用两模板**：只在 Unit E4M3、TP8 或无 MemOp 时回退，绕过顶层分发，仅直调 `ipc_tp2_remote_push_kernel`（TP2）与 `ipc_rsag_push_param_kernel`（TP4/8）两个 SM-Push 模板。
3. **CUTLASS 模板解耦“硬件 × 负载 × PCIe 拓扑”调优**：C++ 侧通过 5 档 CUTLASS SM120 SOL 模板与 active SM wave 代价模型（`ceil(tiles / active_sms) × wave_cost`）自动选型，Python 侧按无量纲通算比 $R = T_{\text{gemm}} / T_{\text{comm}}$ 动态分块，将硬件规模、算子形状和 PCIe 拓扑彻底解耦，一套代码泛化 PRO 5000 / PRO 6000。
4. **协议解耦 + 双轨收口**：Torch/pybind 编排与纯 CUDA 通信协议拆分（2,400 行 FlashInfer 头文件锁死在单一回退 TU），计算 kernel 直接复用既有 `../fp8/`、`../svdq/` 与 `cuBLASLt`；默认 `tp_backend="dtensor"` 保持既有 AR 通算重叠，显式配置 `tp_backend="native"` 叠加 `tp_sequence_parallel=True` 开启 TP2 RS/AG 重叠。

---

## 三、整体架构与模块组织

![SM120 Green-Context TP-Overlap 端到端架构](assets/tp-overlap-architecture.svg)

> 可编辑矢量源：[tp-overlap-architecture.svg](assets/tp-overlap-architecture.svg)

| 文件 | 职责 |
| :--- | :--- |
| `gc_tp.h` / `gc_tp.cpp` | 薄 Torch/pybind 编排层：`PcieWorkspace`、`Plan::run_overlapped` 统一调度模板与算子注册；不含任何 `__global__` 核函数 |
| `green_ctx.h` | X-macro 动态解析 CUDA Driver API；RAII 管理 `GreenContextPair` 及均衡工作队列回检 |
| `comm_common.h` | 共享 IPC Slab 字节布局、`IpcGroup`、`CeCommStreams`、`Tp4SpanDesc`、状态检查宏与后端声明 |
| `comm_tp2_ce.cu` | **TP2 AR / RS / 2D SP AG 特化实现**：Copy Engine + `cuStreamBatchMemOp_v2` 3 槽无自旋环协议（AR、无 `dma_done` 交错环 RS，以及 0-SM 推送 + 全宽（满 SM）单槽/满区直读 GEMM 的 AG）+ 共享 `bf16_add_inplace_kernel`（无 FlashInfer 依赖） |
| `comm_tp4_ce.cu` | **TP4 特化实现**：Dual-Half Bijection Copy Engine 协议 + `tp4_barrier4_kernel`（复用 `launch_bf16_add_inplace`，无 FlashInfer 依赖） |
| `comm_flashinfer.cu` | **回退与 E4M3**：唯一 `#include <flashinfer/comm/pcie_ipc_all_reduce.cuh>` 的 TU，封装 `reduce_e4m3_chunk` 与 `reduce_bf16_chunk` |
| `gemm_bf16_lt.{h,cpp}` | `Bf16LtGemm`：按 `(device, m, n, k)` 预基准选优并缓存 `splitK=1, workspace=0` cuBLASLt 执行器 |
| `gemm_unit_e4m3.cu` | Unit-scale SM120 CUTLASS E4M3 行分段 GEMM（配对 FlashInfer） |

> 既有内核仅做最小接线：`../fp8/gemm/gemm.cuh` 与 `per_*.cu` 增加 `max_sm_count` 透传和 bias-free SOL 波次分发；`../fp8/quantize.cu` 补单行非 16B 对齐安全克隆；`../svdq/cute/fp8/gemm/gemm_w8a8.{h,cu}` 新增 128 行分段直调入口 `launch_gemm_w8a8_rows`。

---

## 四、通信后端、执行流水线与正确性保证

| 后端 | 适用场景 | 核心做法 |
| :--- | :--- | :--- |
| **TP2 CE + MemOp** | TP2 BF16 / Scaled FP8 / SVDQ | 3 流 4 事件：Copy Engine 搬运 + 硬件 MemOp 维护 3 槽环形标志（零自旋，~53.5 GB/s），末块回计算流全宽收尾 |
| **TP4 Dual-Half CE** | TP4 BF16 / Scaled FP8 / SVDQ | 每片拆双半区在 4 槽间无冲突对传，靠 1-CTA 设备屏障同步，按固定 rank 顺序归约 |
| **FlashInfer SM-Push** | Unit E4M3、TP8 或无 MemOp | 4 CTA 由 SM 直接写对端并以全 0 哨兵轮询，模板特化零改动支持 E4M3 与位精确 BF16 |

### 1. TP2 三引擎执行流水线

![TP2 Green-Context 三引擎执行流水线](assets/tp2-greenctx-swimlane.svg)

> 可编辑矢量源：[tp2-greenctx-swimlane.svg](assets/tp2-greenctx-swimlane.svg)

### 2. 共享 IPC 内存、归约 kernel 与无状态 MemOp 时序

![共享 IPC 内存、归约 kernel 与无状态 MemOp 时序](assets/tp2-memop-protocol.svg)

> 可编辑矢量源：[tp2-memop-protocol.svg](assets/tp2-memop-protocol.svg)

### 3. 关键正确性保证

- **组内统一校验**：初始化时全组同步检查 SM120、P2P 连通和互斥配置，任一卡不满足即同步报错，不静默回退也不死锁。
- **BF16 累加序一致**：cuBLASLt 锁定 `workspace=0`（`splitK=1`），既不抢通信 SM，也保证分段结果与整块 `torch.mm` 逐位一致。
- **FP8 跨 tile 位精确**：正/转置 tile 统一按 `b_scale * (a_scale * acc)` 相乘，单行量化遇到非 16B 对齐的切片会先克隆再加载。
- **Bias 位精确边界**：Rowwise（AR / RS，含 bias）与无 bias 的 Colwise AG 逐位一致；带 `bias=True` 的 FP8 Colwise AG 在 BF16 输出后核外加 bias，与 FP32 epilogue 融合路径存在 ≤1 ULP BF16 差。
- **TP4 固定顺序归约**：严格按 `(((r0 + r1) + r2) + r3)` 累加，消除多卡浮点结合律差异。
- **FlashInfer 哨兵无损转义**：发送前通过模板特化把真实 `0` 临时转义（E4M3 用保留 NaN，BF16 按位偏置 `+1`），避开全 `0` 空槽哨兵并完整保留 `±0.0`。
- **SVDQ 与编译零漂移**：SVDQ 只对有效行通信，回退时改用整张量归约避免提前舍入；编译侧透传 `deterministic=True` 与有序副作用标记，防止重排或精度漂移。
- **CUDA Graph 安全重放**：TP2 标志每片自动 `0 → 1 → 0` 归零，TP4 由设备自增序号驱动屏障，配合单入口 Fork 与末块 Join，不依赖 host 状态即可任意重放。
- **排空后逆序退场**：释放时 Python 侧先同步并用双 barrier 确保解绑后再释显存，C++ 侧先排空两个 Green Context，再按“流 → 上下文 → 事件”逆序销毁。

---

## 五、设计

### 1. FlashInfer PCIe All-Reduce 接入

#### 1.1 直调 FlashInfer 最底层两个 SM-Push 模板

通信数据量足够的情况下 FlashInfer 的 SM-Push 带宽上限仅 `~40 GB/s`（Copy Engine 可达 `~53.5 GB/s`，端到端再省 `13.8–21.2 ms`），且常驻 SM 自旋既会与 GEMM 争抢算力和 L2，又会在 TP4 下引发 PCIe 写拥塞（退化 `+32.3%`），因此不作为默认通信内核。回退时仅在 `comm_flashinfer.cu` 中跳过顶层 `all_reduce()` 分发，以 `4 CTA × 1024 threads`（`PDL = false`）直调最底层的两个模板：TP2 用 `ipc_tp2_remote_push_kernel`，TP4/TP8 用 `ipc_rsag_push_param_kernel`。

#### 1.2 全 0 哨兵同步与零值无损模板特化

FlashInfer 不使用独立信号量，而是以全 `0` 作为空槽哨兵原地轮询、读完即清 `0`，并靠 IPC 头 `[0..263]` 的 epoch 状态在双缓冲间切换防覆盖。为避免真实 `0` 误触发空槽，`comm_flashinfer.cu` 在不改第三方头文件的前提下通过模板特化对 E4M3（`E4m3x4`/`E4m3RsWord`）做保留 NaN 转义、对 BF16（`Bf16Pair`/`Bf16RsPair`）做 lane 饱和 `+1/-1` 编解码，保住 `±0.0` 且逐位无损。

#### 1.3 回退触发边界与共享 IPC 头隔离

FlashInfer 仅在三类场景触发回退：调用无缩放的 Unit-scale E4M3（`mode=None`，输出为 FP8 E4M3 而 Copy Engine 归约 kernel 仅支持 BF16）、TP8（Copy Engine 仅覆盖 TP2/TP4，含 TP4 单槽 `< 256 B` 极小张量），或 TP2 运行时未能从 `libcuda.so.1` 加载 `cuStreamBatchMemOp_v2`/`cuMemcpyDtoDAsync_v2` 驱动符号时。动态 TP2/TP4 会话默认仅启用单 arena CE slab（`include_flashinfer=False`，TP2 下 12 MiB capacity 对应 48 MiB 单 arena）；仅在启用 FlashInfer 回退时按双 arena 分配（`[0..263]` 归 FlashInfer、`[272..511]` 归 Copy Engine，后接两个独立 `2 * world_size * capacity` 字节数据区），隔离 CE 非零 payload 与 FlashInfer 全零哨兵。

### 2. Green Context 与多流同步

#### 2.1 搬运零 SM 与归约隔离的多流分工

AllReduce 包含跨卡搬运和本地归约两步：跨卡搬运交给不绑 Green Context 的高优先级 `ce_stream` 驱动硬件 Copy Engine，全程 **0 SM 占用**；数据落盘后的原地累加（`bf16_add_inplace_kernel`，TP4 另含 1-CTA 屏障）仍需 SM 计算，因此放进物理隔离的 **Comm GC**（`4`/`6` SM，`comm_stream`/`barrier_stream`）。后台归约既不抢占 **Compute GC**（`184`/`104` SM，`compute_stream`）上并发执行的下一段 GEMM，又各自享有独立的 `GREEN_CTX_BALANCED` 硬件队列，流间仅靠预分配的无计时事件（TP2 共 4 个）协同。

#### 2.2 硬件 MemOp 实现无自旋与无限次 CUDA Graph 重放

TP2 的锁槽、等数据与写标志全部由 GPU 前端命令处理器经 `cuStreamBatchMemOp_v2` 在流队列中完成，数据未到前不发射 SM kernel，彻底消除 SM 空转与跨上下文死锁。3 槽环标志每片均对称 `0 → 1 → 0` 原地归零（先清本地标志再释放对端 `slot_busy`），不依赖 host 递增状态，任意分片与无限次 Graph 重放行为完全一致。

#### 2.3 排空在途任务后的逆序资源释放

为避免 Green Context 上仍有在途异步任务时销毁流或上下文触发驱动报错，`~PcieWorkspace()` 先经 `GreenContextPair::destroy()` 用 `cuGreenCtxRecordEvent` 排空两个上下文，再严格按“流（`barrier` → `compute` → `comm`）→ Green Context → 事件与 `ce_stream`”的逆序释放资源。

---

## 六、端到端验收记录

模型：`MiniMaxAI/MiniMax-H3-Image`，TP2×Ulysses2、head-chunk G2、FFPA-FP8、FP8 通信、online AdaLN、`transformer,vae` compile，CPU `seed=123`。

### 1. 4× RTX PRO 6000（SM120 PCIe，`184+4` SM）

`hot5` 为稳态单步延迟（`--warmup 2 --repeat 8/6`）；全部开启/关闭对的 denoised latents 逐位一致（eager VAE `PSNR=inf`），PNG 差异来自 compiled VAE 漂移（`max_diff<=1`）。

| 分辨率 | 精度 | `hot5` 关闭 → 开启 | step 加速 | E2E 关闭 → 开启 | PNG PSNR |
| --- | --- | ---: | ---: | ---: | ---: |
| 2048² | Native FP8 (`float8_per_row`) | `176.79 → 161.65 ms` | `1.094×` (`-8.6%`) | `1.68 → 1.59 s` (`1.057×`) | `70.83 dB` |
| 2048² | BF16 | `223.89 → 184.93 ms` | `1.211×` (`-17.4%`) | `1.97 → 1.73 s` (`1.136×`) | `73.60 dB` |
| 2048² | SVDQ W8A8 (`svdq_fp8_r128_dq`) | `193.13 → 169.40 ms` | `1.140×` (`-12.3%`) | `1.78 → 1.64 s` (`1.085×`) | `69.31 dB` |
| 4096² | Native FP8 (`float8_per_row`) | `772.11 → 657.28 ms` | `1.175×` (`-14.9%`) | `5.71 → 5.02 s` (`1.137×`) | `74.77 dB` |
| 4096² | BF16 | `944.71 → 802.35 ms` | `1.177×` (`-15.1%`) | `6.74 → 5.89 s` (`1.145×`) | `74.98 dB` |
| 4096² | SVDQ W8A8 (`svdq_fp8_r128_dq`) | `832.60 → 711.45 ms` | `1.170×` (`-14.6%`) | `6.07 → 5.34 s` (`1.136×`) | `74.77 dB` |

#### 4096² Native FP8 单层 Profiler 对比

| 层 | `tp_overlap=false`（串行） | `tp_overlap=true`（三流重叠） |
| --- | --- | --- |
| **`attn.to_out`**<br>`2.811 → 1.880 ms`<br>(`1.50×`, `-33.1%`) | <img src="assets/4k-tp-non-overlap-attn-out.png" width="420" alt="4K attn.to_out tp_overlap=false" /> | <img src="assets/4k-tp-overlap-attn-out.png" width="420" alt="4K attn.to_out tp_overlap=true" /> |
| **`ffn.down_proj`**<br>`3.196 → 1.831 ms`<br>(`1.75×`, `-42.7%`) | <img src="assets/4k-tp-non-overlap-down-proj.png" width="420" alt="4K ffn.down_proj tp_overlap=false" /> | <img src="assets/4k-tp-overlap-down-proj.png" width="420" alt="4K ffn.down_proj tp_overlap=true" /> |

### 2. 4× RTX PRO 5000（SM120 PCIe，`104+6` SM）

2048² BF16（`--warmup 1 --repeat 2`），验证 `local` A/B 与 `--launcher auto`（4× Ray `DiTWorker`）；三份原图 SHA-256 逐位一致（`PSNR=inf, SSIM=1.0, max_diff=0`）。

| Launcher | `tp_overlap` | 推理耗时 | 加速比 | 精度 |
| --- | --- | ---: | ---: | --- |
| `local` | `false` | `2.74 s` | `1.000×` | 基线 |
| `local` | `true` | `2.41 s` | `1.137×` (`-12.0%`) | 逐位一致 |
| `auto` → Ray | `true` | `2.40 s` | `1.142×` (`-12.4%`) | 逐位一致 |

### 3. 复现与回归

切换 `tp_overlap=false/true`（`height/width` 设为 `2048/4096`；BF16 省略 `--quantize-config`；SVDQ 改传 `svdq_fp8_r128_dq`；Ray 路径加 `--launcher auto`）：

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

日常回归跑 `tests/kernels/test_tp_overlap.py`、SVDQ 对齐测试与 `tests/ray/test_ray_wrapper.py`。
