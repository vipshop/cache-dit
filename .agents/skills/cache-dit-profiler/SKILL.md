---
name: cache-dit-profiler
description: "Profile Cache-DiT pipelines with torch.profiler or Nsight Systems (cache_dit.generate --profile, bench/profile/run.py, ProfilerContext/profile_steps), diagnose common trace pitfalls, and repair SM120 TP-Overlap or PDL traces offline. 触发词：torch.profiler、性能采集、ProfilerContext、nsys、trace 修复、TP-Overlap 空洞、PDL 重叠。"
user-invocable: true
---

# Cache-DiT 性能采集与 Trace 诊断

一句话：**日常采集走 `ProfilerContext` 统一入口，读 trace 先排除 `torch.profiler` 自身的常见干扰，遇到 SM120 TP-Overlap 视觉断裂或同流重叠漏显再用离线脚本修复。**

文中路径均相对 `cache-dit` 仓库根目录。

## 任务路由

| 你在做什么 | 看哪里 |
|---|---|
| 用统一入口做 `torch.profiler` 采集与避坑 | 本文 §1、§2 |
| 查完整参数、Nsight 采集或 NVTX 钩子 | `docs/user_guide/PROFILER.md`、`bench/profile/README.md` |
| 排查 TP-Overlap 空洞或 Ulysses 重叠异常 | `references/tp-overlap-trace-diagnosis.md` |
| 离线修复 TP-Overlap / PDL trace | `references/tp-overlap-trace-fix.md`、`bench/profile/tp_overlap/README.md` |

## 1. 统一 `torch.profiler` 采集入口

Cache-DiT 将采集统一封装在 `src/cache_dit/profile/profiler.py` 的 `ProfilerContext` 与 `profile_steps()` 中。Torch 模式在 CUDA 下导出 `.trace.json.gz`（加 `MEM` 时另出内存快照与摘要），在 Ascend 下导出完整 CANN 目录；Nsight 模式只控制 CUDA 采集开关，报告由外层 `nsys` 生成。

| 入口 | 适用场景 | 常用写法 |
|---|---|---|
| **`cache_dit.generate --profile`** | 零改动抓整次 Torch 请求（全部正式 `--repeat` 合并为一份 trace；不支持步窗口或关栈开关） | `python3 -m cache_dit.generate <model> --profile --warmup 1 --repeat 1 --profile-dir /tmp/cache_dit_profiles` |
| **`bench/profile/run.py`** | 关栈降开销、切 `nsys`、挂 NVTX，或对已接入 `profile_steps()` 的模型按步窗口采集（每次 `--repeat` 独立落盘） | `PYTHONPATH=src python3 bench/profile/run.py <model> --warmup 1 --repeat 1 --profile --no-profile-with-stack` |
| **Python API** | 自定义脚本接入或给新模型补齐步边界（`profile_steps` 需从 `cache_dit.profile` 导入，不在顶层 `cache_dit`） | `from cache_dit.profile import ProfilerContext, profile_steps`；预热后外层包 `ProfilerContext(ranges="0-2", with_stack=False)`（多卡/balanced 需传齐 `devices`），循环内包 `with profile_steps(timesteps) as steps:` |

使用约定与边界：
- **生命周期与步窗口**：两个 CLI 入口都会先完成加载、优化与 warmup 再进入采集；Python API 需由调用方把 `ProfilerContext` 放在 warmup 之后。`--profile-ranges`（仅 `bench/profile/run.py`，Python 对应 `ranges=`）默认 `all`；传数字区间（如 `0-2,8-10`，闭区间、从 0 计）时，循环必须经过 `profile_steps()`（仓库内目前只有 MiniMax-H3 通过 `--model-factory model.minimax_h3:create_model` 接入，见 `bench/profile/model/minimax_h3.py`），否则正常跑完会直接报 `RuntimeError`。
- **多卡与 Ray**：Torch 模式下各 rank 独立落盘（文件名带主机、`PID`、`rank`、`loop`、`window`）。`cache_dit.generate` 支持 `--launcher auto|ray|local` 自动拉起多卡 worker（各 worker 独立采）；`bench/profile/run.py` 不自启动，多卡需用 `torchrun`（用 `nsys` 时把 `nsys profile` 放在 `torchrun` 外层）。Ray 推理执行器（`cache_dit.serve` 及 `--ray-device npu`）会拒绝 `--profile`；自定义 Ray 脚本需在执行推理的 worker actor 内开启 `ProfilerContext`。同进程同一时刻只允许一个活跃采集（含窗口间隔）。
- **测速与采集分开**：采集会增加额外耗时，真实吞吐看无 profiler 基线，trace 只用来定位耗时。

## 2. 通用 `torch.profiler` 注意事项

以下六条由 TP-Overlap 排查提炼而来，对所有 Cache-DiT `torch.profiler` 任务通用：

1. **看时间线默认关闭 Python stack**：`with_stack=True` 开销大（小负载下容易把 GPU 拖入 CPU 饿死），在部分集合通信场景还会导致栈框错位。平时优先用 `bench/profile/run.py --no-profile-with-stack`（`generate` 暂未提供该开关）或 Python `with_stack=False`；只看 GPU 排布时可用 `--profile-activities GPU`（Python 还可设 `record_shapes=False`）。
2. **SM120 同流重叠（PDL）在旧版 Perfetto 可能漏显**：SM120 的 cuBLASLt 允许同流相邻核短暂重叠（如 BF16 `nvjet_sm120`、Text Encoder/VAE 中的 `cublasLt::splitKreduce_kernel`）。遇到同轨重叠核消失时，需先按 `(ts, -dur)` 排序再溢出到子轨，并同时覆盖 `kernel`、`gpu_memcpy` 与 `gpu_memset`。
3. **多流视图先对齐主计算流，别被跨段紫条误导**：Kineto 默认按 `stream_id` 排轨，主计算流与高编号侧流常被多条空轨隔开，且侧流可能残留贯通整段的 `CompiledFxGraph` 注解紫条。看到侧流大段空白，先核对主计算流是否正在满载计算（如 TP-Overlap 间的 `Tmid`）。
4. **按算子名认流，同时留意 CUPTI 同步盲区**：CUDA stream 号会随精度和初始化顺序变化，应按 kernel / memcpy 名称识别流角色。此外，CUPTI 不为 `cuStreamBatchMemOp_v2` 等底层硬件同步画 GPU 切片，遇到规律的微秒级断层需结合同步协议判断，必要时用 `nsys` 看驱动轨。
5. **小负载易触发 CPU 饿死，多卡重叠要看双端**：profiler 开销可能让主机发射慢于 GPU 执行，导致异步重叠真实退化；多卡下慢 rank 还会拖住快对端等待集合通信，反而在快对端制造出“假重叠”。验证多卡重叠必须同时看通信对端的两个 rank，小负载建议用 `nsys` 复核。
6. **离线整理 trace 不改动硬件统计**：合轨或溢出时只改展示 `tid`，保留 `args["stream"]` 原硬件流号，按 `(pid, orig_tid, correlation)` 同步改写 `ac2g` 箭头终点并保持注解嵌套；补充的推断信息写入独立类别，确保 `kernel` / `memcpy` 数量和总耗时不变。

## 3. 常用流程

### 1. 采集稳态 Trace

- 常规排障或高分辨率：优先用 `bench/profile/run.py <model> --profile --no-profile-with-stack`。模型已接入 `profile_steps()` 时（如 MiniMax-H3 配 `--model-factory model.minimax_h3:create_model`）加 `--profile-ranges` 只采稳态步；普通模型默认整次采集（`all`）或先调小 `--sampling-config 'steps=...'`。
- 小负载验证异步重叠：同参数加 `--profile --profile-collector nsys` 补跑一次（外层包 `nsys profile --capture-range=cudaProfilerApi`，多卡放 `torchrun` 外层）；多卡保留通信对端两个 rank。
- 采集前保持 GPU 空闲并充分 warmup，固定单线程数值库（`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`）减少主机抖动。

**完成判据**：拿到目标稳态步的 `.trace.json.gz`（Ascend 为 CANN 目录，Nsight 为 `.nsys-rep`），且窗口内无算力争抢与重编译。

### 2. 按需离线修复 Trace（TP-Overlap / PDL 场景）

对开启 `tp_overlap=true` 的 trace（含对照基线）或存在 SM120 PDL 同流重叠的 BF16 / `full_e2e` trace，运行标准库脚本：

```bash
# 默认：合并互斥的 Compute GC 至主计算轨，消除 Tmid 假空洞并自动溢出 PDL 重叠
python3 bench/profile/tp_overlap/convert_tp_overlap_trace.py <INPUT.trace.json.gz>

# 排障：叠加独立类别的 [inferred] 硬件同步切片与跨流依赖箭头
python3 bench/profile/tp_overlap/convert_tp_overlap_trace.py <INPUT.trace.json.gz> \
  --mode merge-compute --annotate-sync --add-sync-flows

# 基线对照：保留物理流号 1:1 不变
python3 bench/profile/tp_overlap/convert_tp_overlap_trace.py <INPUT.trace.json.gz> --mode align
```

**完成判据**：退出码为 `0`，输出摘要中 `invariants.all_ok == true`。

## 4. 文件索引与常见现象速查

```text
src/cache_dit/profile/         ProfilerContext / profile_steps / NVTX 核心实现
bench/profile/run.py           独立采集入口（torch|nsys、步窗口、NVTX、--model-factory）
bench/profile/tp_overlap/      TP-Overlap / PDL 离线修复脚本与说明
csrc/kernels/gc_tp/            SM120 Green-Context TP-Overlap CUDA 实现
docs/user_guide/PROFILER.md    完整用户文档（CLI / Python / Nsight / NVTX）
```

| 范围 | 看到的现象 | 原因 | 做法 |
|---|---|---|---|
| **通用** | Python 栈框异常拉长或错位 | `with_stack=True` 在部分集合通信负载下的已知问题 | 改用 `bench/profile/run.py --no-profile-with-stack` 或 Python `with_stack=False` 重采 |
| **通用** | BF16 或全链路中部分 GEMM / `splitKreduce` 丢失 | SM120 cuBLASLt 同流 PDL 重叠，旧版 Perfetto 漏显 | 用 `convert_tp_overlap_trace.py` 自动溢出到子轨 |
| **通用** | 多卡异步重叠在单 rank 上忽好忽坏 | 小负载 CPU 饿死 + 快端等慢端造成“假重叠” | 同时核对对端双 rank，必要时用 `nsys` 复核 |
| **TP-Overlap** | `to_out` 与 `down_proj` 间三条侧流大段空白 | 主计算流正在满载跑 `Tmid`，因流号排序滚出视野且残留跨段紫条 | 跑 `--mode merge-compute` 合轨并清掉跨 `Tmid` 紫条 |
| **TP-Overlap** | 末块 GEMM 到尾归约长空白，DMA/归约间微秒级断层 | 正常 PCIe 排空等待 + CUPTI 不绘制 `cuStreamBatchMemOp_v2` | 加 `--annotate-sync --add-sync-flows` 区分等待来源 |
| **TP-Overlap** | 小分辨率 `to_out` 切片间隔几十微秒，`down_proj` 却紧密 | `to_out` 处主机发射慢于小 GEMM（CPU 饿死），经 `Tmid` 后追回 | 加 `--annotate-sync` 标出饿死间隙，改高分辨率或 `nsys` 评测 |
