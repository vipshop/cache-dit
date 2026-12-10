# SM120 TP-Overlap / PDL Trace 离线修复架构

本文说明 `bench/profile/tp_overlap/convert_tp_overlap_trace.py` 的处理流程、模式选择、识别规则与验收契约，供排障选型或适配新精度/后端时查阅；完整命令行参数见 `bench/profile/tp_overlap/README.md`。文中路径均相对 `cache-dit` 仓库根目录。

## 1. 修复前提与处理流程

`csrc/kernels/gc_tp/comm_tp2_ce.cu`（`ce_tp2_begin` / `ce_tp2_finish`）对每次调用做严格 fork-join，因此**主计算流与三条 TP-Overlap 侧流在时间上 100% 互斥**。脚本无需重跑 GPU、也不改写真实硬件统计，即可把 Compute GC 无缝拼入主计算轨，同时将 SM120 cuBLASLt 的同流 PDL 重叠（如 BF16 `nvjet_sm120`、Text Encoder/VAE 中的 `cublasLt::splitKreduce_kernel`）自动溢出到子轨。

转换器按 5 步执行：

1. **动态识别流角色**：按算子与 `Memcpy PtoP` 特征识别各流，不写死流号，也不依赖 `External id`（支持 `CUDA-only`）。
2. **清理跨 `Tmid` 干扰紫条**：移除侧流上跨 `Tmid` 的大段注解（如 `CompiledFxGraph` / `ProfilerStep` / `denoise_step` / `H3_STEP_*`），按调用边界生成紧贴的 `TP-Overlap [attn.to_out]` / `[ffn.down_proj]` 注解。
3. **重排与同流溢出**：统一覆盖 `kernel`、`gpu_memcpy`、`gpu_memset`；按模式映射目标轨后，以 `(ts, -dur, 原始序号)` 排序并用 `1e-4 us` 容差将同轨重叠贪心溢出到 `<tid>_ov1` / `_ov2`。
4. **维护关联与嵌套**：只改展示 `tid`，保留 `args["stream"]` 原硬件流号；发生移轨时写入 `args["orig_tid"]` 与 `args["tp_overlap_role"]`，按 `(pid, orig_tid, correlation)` 同步修正 `ac2g` `ph="f"` 终点，并用二分包络扩展确保注解与执行事件零部分重叠。
5. **可选同步还原与自检**：按需叠加 `[inferred]` 同步切片与跨流箭头，写入连续 `thread_sort_index` / `thread_name` 将核心轨道置顶，落盘前校验 4 项硬不变量。

## 2. 模式选择

| 模式 | 顶部轨道排布（`thread_sort_index`） | 适用场景 |
|---|---|---|
| **`merge-compute`（默认）** | `[10] 主计算 + Compute GC`（溢出 `[11]`）→ `[30] CE DMA` → `[40] Comm GC` → `[50] Ulysses` | **日常看重叠与排障首选**：`Tmid` 直接填满空洞，三引擎各自固定占行不跳轨，单屏无需滚动 |
| **`align`** | `[10] 主计算` → `[20] Compute GC`（溢出 `[21]`）→ `[30] CE DMA` → `[40] Comm GC` → `[50] Ulysses` | **保留原始物理 `tid`**：仅置顶排序、清紫条与溢出真实同流 PDL，适合按流号对齐外部工具或整理 `tp_overlap=false` 基线 |
| **`pack-all`** | `[10] Lane 0` → `[11] Lane 1` → `[12] Lane 2` → `[50] Ulysses` | **极简压缩视图**：纵向空间最省，但在末块 GEMM 结束后的 PCIe 排空期，DMA/Reduce 会跳回 Lane 0/1 |

## 3. 硬件同步还原契约（`--annotate-sync` / `--add-sync-flows`）

- **零污染隔离**：推断切片写入独立类别 `tp_overlap_inferred_sync`，名称带 `[inferred]` 前缀，`args` 记录 `inferred: true`、`protocol: "csrc/kernels/gc_tp/comm_tp2_ce.cu"`、`reason` 与 `raw_gap_us`，起止时间向内微缩并过滤冲突，与真实事件零重叠；跨流箭头走独立类别 `tp_overlap_sync_flow`（`id >= 900_000_000`），与原生 `ac2g` 隔离，不影响 `kernel` / `gpu_memcpy` 统计。
- **还原的 6 类事件**：
  1. **Fork / Join**：`entry_event fork`（主计算流 → 首 GEMM）与 `ce_done/gemm_done join`（尾归约 → 主计算流下一核）；标注 `0.3–500 us` 空隙，超过 `20 us` 追加 `+ CPU delay`。
  2. **CPU 发射饿死**：相邻分块 GEMM 间隔 `>= 10 us`（`--starvation-threshold-us` 可调）标为 `CPU launch starvation gap`。
  3. **PCIe 排空等待**：末块 GEMM 结束到 128-CTA 尾归约开始（`>= 1 us`），标为 `comm_done + MemOp[W2] PCIe drain`。
  4. **CE 握手**：首包 `gemm_done + MemOp[W3]` 与相邻 DMA 间 `MemOp[S2]+[W3]`（`>= 0.5 us`）。
  5. **Comm 握手**：首包 `MemOp[W2] peer DMA` 与相邻后台归约间 `MemOp[R3]+[W2] wait peer`（`>= 0.5 us`）。
  6. **跨流依赖箭头（`--add-sync-flows`）**：串联 `主计算流 → GEMM0 → DMA0`、`DMA_k → Red_k` 与 `末个后台 Red → Tail128 → 主计算流`。

## 4. 流角色与投影归属识别规则

新增精度或后端时，按以下规则核对 `detect_stream_roles()` 与 `_infer_projection_tag()`：

| 流角色 | 识别规则 | 覆盖路径 |
|---|---|---|
| `ce_dma` | `gpu_memcpy` 且 `Memcpy PtoP` 占比 `>= 80%` | TP2 / TP4 Copy Engine P2P DMA |
| `comm_gc` | `bf16_add_inplace_kernel`（`grid[0] <= 16`）或 `tp4_add3_rank_order_kernel` / `tp4_copy_packs_kernel` 占比 `>= 80%` | Comm GC 专用归约流 |
| `barrier_tp4` / `fallback_comm` | 含 `tp4_barrier4_kernel` / FlashInfer 关键字（`flashinfer::comm::pcie_ipc`、`reduce_pcie`、`ipc_tp2_remote_push_kernel`、`ipc_rsag_push_param_kernel`） | TP4 Dual-Half CE / FlashInfer 回退 |
| `ulysses_a2a` | 含 `ncclDevKernel_SendRecv` | Head-Chunk Ulysses A2A |
| `main_compute` | 非通信流中常规主干核（`rms_norm`、`persist_d_ws_fwd`、`o_permute`、`triton_` 等）最多者 | 主计算流 |
| `compute_gc` | 含 128-CTA 尾归约（`grid[0] > 16`）或与主计算流不同 CUDA context 的 GEMM 流 | FP8 / SVDQ / BF16 Compute GC |
| `nccl_tp` | 含 `ncclDevKernel_AllReduce`（否则取 `>= 80%` `ncclDevKernel_AllGather`） | `tp_overlap=false` 基线 NCCL 流 |

- **投影归属判定**：检查上一次 TP-Overlap 结束到本次开始之间的主计算流算子——含注意力或输出重排核（`o_permute` / `persist_d_ws_fwd` / `flash_fwd` / `fmha` / `sdpa` / `sageattn` / `ffpa` 等）判为 `attn.to_out`；含 `silu`/`gelu` 或短 GEMM 窗口判为 `ffn.down_proj`；仍未命中时回退到同一 `CompiledFxGraph` 窗口内的出现次序（`0 → attn.to_out`，`1 → ffn.down_proj`）。

## 5. 修改与回归验收

改动转换脚本或适配新后端时，须全部满足：

1. **单元测试**：`pytest tests/utils/test_convert_tp_overlap_trace.py` 通过（覆盖乱序事件、PDL 溢出、`ac2g` 改写、注解包络、紫条清理、TP4 与 FlashInfer 识别）。
2. **四项内置硬不变量**（退出码为 `0` 且 `invariants.all_ok == true`）：
   - `exec_conserved == true`（`kernel` / `gpu_memcpy` / `gpu_memset` 数量守恒）
   - `same_lane_exec_overlaps == 0`
   - `annotation_partial_overlaps == 0`
   - `ac2g_tid_mismatches == 0`
3. **统计无偏与场景覆盖**：转换前后（含 `--annotate-sync`）按 `(device, stream, name)` 统计的 `kernel`/`memcpy` 数量与总耗时偏差为 `0`，合并后的 Compute GC 核仍保留原 `args["stream"]` 与 CPU 关联；回归覆盖 Native FP8（高/低分辨率）、`CUDA-only`、`full_e2e`、SVDQ W8A8、BF16 与 `tp_overlap=false` 基线。
