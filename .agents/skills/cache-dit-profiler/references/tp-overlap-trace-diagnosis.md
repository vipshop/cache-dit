# SM120 Green-Context TP-Overlap Trace 排查与判读

本文说明开启 SM120 Green-Context TP-Overlap 与 Head-Chunk Async Ulysses 后，如何在 `torch.profiler` 时间线里认流、分辨真假空洞，并避开小分辨率单卡误判。文中路径均相对 `cache-dit` 仓库根目录。

## 1. 四条流、算子特征与同步链路

TP-Overlap 由 `src/cache_dit/distributed/tp_overlap.py` 编排，经 `src/cache_dit/kernels/gc_tp.py`（CPU 侧算子名 `gc_tp_*_gemm_allreduce`）进入 `csrc/kernels/gc_tp/gc_tp.cpp`。CUDA stream 号会随精度和初始化顺序变化，看 trace 应按算子名认流：

| 角色 / 流 | 常见算子名 | 说明 |
|---|---|---|
| **主计算流（`caller_stream`）** | `rms_norm`、注意力核（如 `persist_d_ws_fwd` / Flash / SDPA）、`o_permute`、`triton_*` | 执行前后算子及无法重叠的 `Tmid`（`RMSNorm → gate_up_proj → SiLU/量化`）；BF16 小/奇形状回退 `at::mm_out` |
| **Compute GC（`compute_stream`）** | FP8 `GemmUniversal` / SVDQ `gemm_w8a8_kernel` / BF16 `nvjet_sm120`；末尾 128-CTA `bf16_add_inplace_kernel`（`~2 us`） | 分块 GEMM + 末块全宽尾归约（`merge-compute` 修复后并入主计算轨） |
| **Copy Engine（`ce_stream`）** | `Memcpy PtoP` | 0 SM，通过 3-slot 环做 P2P DMA 与硬件 MemOp 握手 |
| **Comm GC（`comm_stream`）** | `bf16_add_inplace_kernel`（`≤16 CTA`，即 `min(16, comm_sms * 2)`，如 PRO 6000 为 8 CTA、PRO 5000 为 12 CTA） | 少量专用 SM 执行后台子块归约；TP4 见 `tp4_add3_rank_order_kernel` / `tp4_copy_packs_kernel` |
| **TP4 / FlashInfer 回退** | `tp4_barrier4_kernel` / `ipc_tp2_remote_push_kernel` / `ipc_rsag_push_param_kernel` | TP4 时 GEMM 留在主计算流并新增 `barrier_stream`；FlashInfer 走 SM-Push 回退 |
| **基线与 Ulysses 通信流** | `ncclDevKernel_AllReduce`（关闭 TP-Overlap）；`ncclDevKernel_SendRecv`（Ulysses A2A） | Head-Chunk Ulysses 每块常见 4 次 `SendRecv`（`QKV_c0/c1`、`O_c0/c1`）配 2 次注意力（`Attn_c0/c1`） |

TP2 每次调用都由 `csrc/kernels/gc_tp/comm_tp2_ce.cu` 严格 fork-join 包裹，**主计算流与三条侧流在时间上 100% 互斥**：

```text
caller_stream ─[entry_event fork]─► compute_stream : GEMM_0 ─► ... ─► GEMM_{n-1} ─[comm_done + W2]─► Tail128 ─┐
                                 ├─► ce_stream     :   └─[gemm_done + W3]─► DMA_0 ─[S2,W3]─► DMA_1 ─► ... ────┼─[join]─► caller_stream (Tmid)
                                 └─► comm_stream   :                         └─[W2]─► Red_0 ─[R3,W2]─► ... ───┘
```

- **硬件 MemOp 含义**：`[W3]` 等槽空闲并占位、`[S2]` 发布 DMA 完成与对端就绪、`[W2]` 等本端发完且对端到达、`[R3]` 清零标志并释放对端槽位。
- **读图前两项确认**：① 所有 GEMM、`Memcpy PtoP`、归约与 NCCL 核计数与 `nsys` 1:1 吻合，唯独 `cuStreamBatchMemOp_v2` 没有 CUPTI GPU 切片，在 GPU 轨上显示为空隙；② 开启 `ulysses_head_chunk` 时 `src/cache_dit/distributed/context_parallel/ulysses.py` 会拒绝 `triton.cudagraphs`，不存在 CUDA Graph 虚拟子流展开（其他启用 CUDA Graph 的组合需按 graph capture/replay 解读）。

## 2. 四类视觉空隙的真假拆解

原生 Perfetto 里看到的“三流分散、中间空大截”，实际是四种不同原因叠加：

| 看到的空隙 | 性质 | 原因与处理 |
|---|---|---|
| **`to_out` 与 `down_proj` 之间三条侧流大段空白** | **假空洞** | 主计算流正在满载跑 `Tmid`（活跃度 `98%–99.6%`），只是因流号靠前滚出视野，且侧流残留贯通整段的 `## Call CompiledFxGraph None ##` 紫条。跑离线脚本 `--mode merge-compute` 合轨即可看清。 |
| **`compute_stream` 末块 GEMM 到尾归约之间较长空白** | **正常通信受限** | SM120 GEMM 算得比 PCIe 5.0 传得快，属于最优 `max(T_gemm, T_comm)` 状态：Compute SM 在等 `comm_done` 与 `[W2]` 排空，同时 `ce_stream` 和 `comm_stream` 满负荷传输与归约。 |
| **相邻 `Memcpy PtoP` 或相邻后台归约间的短空隙** | **真实硬件握手** | `cuStreamBatchMemOp_v2`（`[W3]/[S2]/[W2]/[R3]`）轮询不被 CUPTI 画出；高分辨率下后台归约比单次 DMA 快约一倍，算完会自然等下一包对端 DMA。 |
| **小分辨率 `to_out` 前几块 GEMM 间有 `>10–20 us` 规律空白，而 `down_proj` 紧密** | **CPU 发射饿死** | `torch.profiler` 开销或主机降频使单次下发慢于首个小 GEMM；经 `to_out` 尾部排空和短 `Tmid` 后 CPU 追回队列，因此紧接着的 `down_proj` 恢复紧密衔接（间隔 `< 1 us`）。 |

非饿死状态下，主计算流与侧流间的 `fork` 约 `1–3 us`，`join` 约 `3–6 us`。

## 3. 小分辨率下 Ulysses 重叠为何会“反转”

在小分辨率（如 2K）对比 `tp_overlap=false/true` 时，单看一个 rank 常出现“关掉不重叠、打开反而重叠”（或相反）的错觉。这并非 TP-Overlap 影响了 Ulysses 调度：

- **图结构不变**：开关 TP-Overlap 时，`src/cache_dit/distributed/context_parallel/ulysses.py` 与 `src/cache_dit/distributed/communicate/head_chunk.py` 生成的算子顺序（如 `G=2` 量化通信中按 `QKV_c0/c1`、`Attn_c0/c1`、`O_c0/c1` 交替下发与等待）和流分配完全相同；高分辨率（GPU-bound）下所有 rank 表现一致。
- **单端饿死制造对端“假重叠”**：小分辨率叠加 `torch.profiler` 开销、TP-Overlap 更多主机驱动调用和 CPU 频率抖动后，容易让某一 rank 掉入 CPU 发射瓶颈：
  - **慢 rank（瓶颈端）**：对端已在等通信，本端 `QKV_c1` / `O_c0` 线速跑完，但 CPU 还没把 `Attn_c0` / `Attn_c1` 送进流，GPU 呈现真实串行（重叠率接近 `0%`）。
  - **快对端（等慢端）**：本端 GPU 卡在 `QKV_c0` / `O_c0` 里等慢对端数毫秒，CPU 借机把后续整块算子提前入队，返回后主计算流无缝启动 `Attn`，呈现出 `60%–80%` 的“假重叠”。
- **跨步互换**：相邻去噪步间慢 rank 可能互换，因此小分辨率验证必须看通信对端双 rank，并优先用高分辨率或 `nsys` 复核。

## 4. 双向验证判据

1. **验证 GC TP-Overlap（GEMM ∥ DMA ∥ Reduce）**：
   - 首块 GEMM 结束后数微秒内启动首个 `Memcpy PtoP`，后续 GEMM 与前序 DMA、后台 `bf16_add_inplace_kernel` 在同一竖直时间窗内三轨并行。
   - 首 GEMM 到尾归约的总跨度明显短于关闭态的 `GEMM + AllReduce`。
   - 相邻 GEMM 间隔正常 `< 1 us`；若 `to_out` 出现 `>10–20 us` 规律空白而 `down_proj` 紧密，说明进入 CPU 饿死态，应改用高分辨率或 `nsys`。
2. **验证 Head-Chunk Ulysses（防单卡假象）**：
   - 同时查看同一 Ulysses 对端的两个 rank（如 U2×T2 中的 `rank 0` 与 `rank 2`）。
   - **真重叠**：两端同时可见 `Attn_c0 ∥ QKV_c1`、`Attn_c1 ∥ O_c0`，且 `QKV_c0` 结束到 `qkv_dequant` 启动间隔 `< 5 us`。
   - **假重叠**：某 rank 的 `QKV_c0` / `O_c0` 明显拉长（慢 `2–5×`）且对端重叠接近 `0%`，说明被对端 CPU 发射瓶颈主导。
