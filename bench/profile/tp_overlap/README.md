# SM120 Green-Context TP-Overlap Trace 离线修复工具

`convert_tp_overlap_trace.py` 用于离线后处理开启 SM120 Green-Context TP-Overlap（`ParallelismConfig(tp_overlap=True)`）后导出的 `torch.profiler`（`.trace.json[.gz]` / `.pt.trace.json[.gz]`）文件，使 Perfetto 单屏清晰呈现三流并行、`Tmid` 衔接、硬件同步空隙以及 SM120 同流 PDL 重叠。

脚本只依赖 Python 标准库（环境存在 `orjson` 时自动加速），无需占用 GPU，也不改动任何真实 `kernel` / `gpu_memcpy` / `gpu_memset` 的数量、耗时与原始硬件流号。

---

## 为什么需要离线修复

在原生 `torch.profiler` trace 中，TP-Overlap 容易出现四类阅读障碍：

1. **主计算流滚出视野**：Kineto 默认按 `stream_id` 排序，主计算流（如 `stream 7`）与 TP-Overlap 三条侧流之间隔着多条空流，查看三流并行时，正在满载跑 `Tmid`（`RMSNorm → gate_up_proj → SiLU/量化`）的主计算流已滚出屏幕上方。
2. **侧流跨 `Tmid` 紫条放大空转假象**：Kineto 在三条侧流上各画了一条贯通整个 block 的 `## Call CompiledFxGraph None ##`（`gpu_user_annotation`），横跨 `Tmid`，让中间看起来像大段 GPU 空转。
3. **`cuStreamBatchMemOp_v2` 在 GPU 轨不可见**：CUPTI Activity API 不为 `cuStreamBatchMemOp_v2` 输出 GPU 切片，导致 `csrc/kernels/gc_tp/comm_tp2_ce.cu` 中的 `[W3]/[S2]/[W2]/[R3]` 3-slot ring 握手与 PCIe 排空等待全呈空白。
4. **BF16 与全链路存在真实同流 PDL 重叠**：SM120 上 BF16 的 cuBLASLt（`nvjet_sm120`）以及 Text Encoder/VAE 的 `cublasLt::splitKreduce_kernel` 会发生真实同流执行重叠（约 `0.9–1.3 us`），旧版 Perfetto 直接打开可能丢弃重叠核。

由于 `comm_tp2_ce.cu` 的 `ce_tp2_begin`（fork）与 `ce_tp2_finish`（join）使主计算流与三条侧流在时间上 **100% 互斥**，脚本可将 Compute GC 无缝拼入主计算轨，把其余物理引擎紧贴排在正下方，并对同流 PDL 重叠自动溢出到相邻子轨。

---

## 快速上手

在仓库根目录执行：

```bash
# 1. 默认模式（merge-compute）：消除 Tmid 空洞，保留三引擎固定行
python3 bench/profile/tp_overlap/convert_tp_overlap_trace.py /tmp/cache_dit_profiles/run.trace.json.gz

# 2. 排障模式：叠加 [inferred] 硬件同步切片与跨流依赖箭头
python3 bench/profile/tp_overlap/convert_tp_overlap_trace.py /tmp/cache_dit_profiles/run.trace.json.gz \
  --mode merge-compute --annotate-sync --add-sync-flows \
  -o /tmp/cache_dit_profiles/run.perfetto_sync.trace.json.gz

# 3. 保持原始物理流号不变（适合与按流号统计的工具 1:1 对应，或整理 tp_overlap=false 基线）
python3 bench/profile/tp_overlap/convert_tp_overlap_trace.py /tmp/cache_dit_profiles/baseline.trace.json.gz \
  --mode align
```

默认在同目录生成 `<stem>.perfetto_<mode>[_sync]<ext>`，并在终端打印 JSON 转换摘要与不变量校验结果。

---

## 布局模式与主要参数

| 模式 | GPU 顶部轨道顺序（按 `thread_sort_index` 紧贴排列） | 适用场景 |
| :--- | :--- | :--- |
| **`merge-compute`（默认）** | `[10] 主计算 + Compute GC`（PDL 溢出至 `[11]`）→ `[30] CE P2P DMA` → `[40] Comm GC Reduce` → `[50] Ulysses A2A` | **日常看重叠与排障首选**：`Tmid` 直接填满 `to_out` 与 `down_proj` 间的空白，三引擎各自固定行不跳轨 |
| **`align`** | `[10] 主计算` → `[20] Compute GC`（溢出至 `[21]`）→ `[30] CE P2P DMA` → `[40] Comm GC Reduce` → `[50] Ulysses A2A` | 保持所有事件的原始物理 `tid` 不变，仅做顶部紧贴排序、拆紫条与 PDL 同流溢出 |
| **`pack-all`** | `[10] Lane 0` → `[11] Lane 1` → `[12] Lane 2` → `[50] Ulysses A2A` | 借鉴 `convert_to_perfetto_compatible.py` 的极简三行压缩（注：PCIe 排空阶段 DMA/Reduce 会跳回 Lane 0/1） |

常用可选参数：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `-o, --output` | 同目录自动命名 | 指定输出 `.json` 或 `.json.gz` 路径 |
| `--mode` | `merge-compute` | 布局模式：`merge-compute` / `align` / `pack-all` |
| `--annotate-sync` | 关闭 | 按 `comm_tp2_ce.cu` 状态机在独立类别 `tp_overlap_inferred_sync` 中还原 6 类空隙（Fork/Join、CPU 发射饿死、PCIe 排空、CE/Comm 硬件 MemOp 握手） |
| `--add-sync-flows` | 关闭 | 添加跨流依赖箭头（独立类别 `tp_overlap_sync_flow`：`主计算 → GEMM0 → DMA0 → Red_k → Tail128 → 主计算`） |
| `--starvation-threshold-us` | `10.0` | `--annotate-sync` 标记 `CPU launch starvation gap` 的相邻 GEMM 间隔阈值（微秒） |
| `--no-per-op-annotations` | 关闭 | 不生成每次调用紧贴的 `TP-Overlap [attn.to_out]` / `[ffn.down_proj]` 注解 |
| `--no-verify` | 默认开启校验 | 跳过落盘前的四项硬不变量校验 |

---

## 自动识别能力与数据安全保证

- **不写死流号，自动兼容多精度与多后端**：按算子与 `gpu_memcpy` 特征动态识别流角色，覆盖 Native FP8（`GemmUniversal`）、SVDQ W8A8（`gemm_w8a8_kernel`）、BF16（`nvjet_sm120`）、TP4 Dual-Half CE（`tp4_barrier4_kernel` / `tp4_add3_rank_order_kernel`）、FlashInfer 回退（`ipc_tp2_remote_push_kernel` / `ipc_rsag_push_param_kernel`）、仅 GPU 采集（`CUDA-only`）以及 `tp_overlap=false` 基线。
- **零篡改真实硬件统计**：
  - 移动事件 `tid` 时保留 `args["stream"]` 原始硬件流号，记录 `args["orig_tid"]`，并同步更新 `ac2g` `ph="f"` 终点以保持 CPU→GPU 箭头完整连通。
  - 所有推断同步切片均带 `[inferred]` 前缀与 `args["inferred"]=true`，写入独立类别 `tp_overlap_inferred_sync`，不计入 `kernel` / `gpu_memcpy` 统计。
- **内置四项硬不变量检查**（`invariants.all_ok == true`）：
  1. `exec_conserved == true`：`kernel`、`gpu_memcpy`、`gpu_memset` 数量严格守恒；
  2. `same_lane_exec_overlaps == 0`：单条展示轨内零重叠；
  3. `annotation_partial_overlaps == 0`：注解与执行事件严格嵌套；
  4. `ac2g_tid_mismatches == 0`：全部 `ac2g` 发射箭头终点对齐。

---

## Perfetto 查看与测试

1. 打开 [Perfetto UI](https://ui.perfetto.dev/) 拖入转换后的 `.trace.json.gz`，展开目标 GPU 轨道组即可在顶部直接看到对齐后的轨道。
2. 搜索 **`TP-Overlap [attn.to_out]`** 与 **`TP-Overlap [ffn.down_proj]`**，在同一屏内确认三引擎并行、`Tmid` 连续满载衔接以及各空隙归因。
3. 运行配套单元测试：

```bash
pytest tests/utils/test_convert_tp_overlap_trace.py
```
