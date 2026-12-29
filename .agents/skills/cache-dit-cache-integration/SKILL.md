---
name: cache-dit-cache-integration
description: "Decide whether a new feature-caching / cache-then-forecast paper is worth integrating into cache-dit, and if so which extension seam it lands on (DBCache / CalibratorBase / steps_computation_mask). Also use for caching-module robustness and stability maintenance: lifecycle, config/reset, block adapters, normalization passes, and calibrator finite-value failures. Use for paper evaluation (TaylorSeer, FoCa, DMD, HiCache, MagCache, SVD-Cache, DiCache, TeaCache, EasyCache, Delta-DiT class), paper triage, predictor/skip-policy additions, PR seam and acceptance review, robustness audits, and stability fixes. 触发词：cache 算法调研、缓存论文对比、要不要集成 cache 算法、新增 calibrator、新增 CacheType、跳过策略、cache 集成优先级、Awesome-DIT-Cache、caching 稳定性、鲁棒性审查、生命周期、enable/disable/refresh、静默失效。"
user-invocable: true
---

# Cache 算法集成与 caching 稳定性维护

本 skill 回答两类问题：

- **新 cache 算法集成**：这篇论文是否值得进 cache-dit；值得的话落在哪个槽位。
- **caching 稳定性维护**：如何在不改公共接口、不破坏社区兼容的前提下，识别并修复 `src/cache_dit/caching` 的生命周期、配置、数值和跨模型维护风险。

## 长期路线：V1 / V2 共存

- **Cache V1 与 Cache V2 不是替换关系，也不存在 V1 弃用计划。** 既有 V1 adapter、
  `caching.v1.lowering` 与依赖其语义的模型继续维护；auto 默认 V2 不等于非 auto 默认值或既有模型需要迁移。
- **新增模型的 cache 支持优先设计、实现并验证 V2 的 per-block dispatch。** 它保留 stock transformer loop，
  通常用 `V2Contract` 与必要的 Normalize Pass 表达模型语义，避免在 legacy lowering 中复制一份 loop。
  若已有 V1 集成或兼容约束更贴合，保留 V1 并记录原因；不得为了“升级”而重写正确的 V1 路径。

## ROUTE FIRST

| 你在做什么 | 读哪里 |
|---|---|
| 做 caching 生命周期、崩溃、静默失效、判定边界或 calibrator 数值问题 | 本文件“路线 B” → `references/caching-stability.md` |
| 查 issue #1595 复核、pass 事务回滚、请求边界刷新、auto v2 Fn/Bn 预算与 watched 输入、offload×v2 搬运实测（2026-12-28） | `references/v2-auto-stability.md` → `references/caching-stability.md` §12 |
| 判"要不要接" | 本文件 §0-§4（交付按 §6/§8） |
| 已知要接，找代码落点 | `references/extension-points.md` |
| 要现有算法 / 已评论文的完整对比与数字 | `references/landscape.md` |
| 查 2026 纯 calibrator / 探针调研 | `references/2026-cache-algorithms.md`（BRACE、BeziCast、SeaCache、RACER 等 30 项） |
| 查 2026 调研原始长报告归档 | `references/recent_dit_cache_algorithms_analysis.md` |
| 手上有新 paper，要逐条过 | `references/paper-triage.md` |
| 要做 caching 基础设施的 v2 重写（逐 block 调度；模型特定改写统一为 Normalize Pass，v2 多数不需要） | `references/cache_design_v2.md` |
| 要做 cache v2 的并行（CP/TP/USP/CP+TP）、量化、layerwise offload、更多模型 E2E 的覆盖规划或验收，或查 v2 相对 v1 的功能边界 | 本文件 §6.1 + `references/cache_v2_coverage_matrix.md` |
| 要找候选论文 | 本文件 §7 |
| 要做下游版本升级、接口断裂或发版 blast-radius 审计 | 路由到 `cache-dit-downstream-compat`；本 skill 只管 caching 内部不变量 |
| 要新增模型/adapter 或设计 CP/TP 通信 | 分别路由到 `cache-dit-model-integration`、`cache-dit-distributed`；仅 caching 兼容面留在这里 |

## 路线 B：caching 稳定性维护

先读 `references/caching-stability.md`：基线 `3e0e9abc`，110 个 Python 文件，32 项发现。它是**历史审查证据，不是当前 bug 清单**；使用前必须重新核对当前 HEAD。

1. **先复核，再分类。** 按“CPU 复现 / 静态可证 / 条件性风险”标注每条结论。只有前两类允许直接进入修复；条件性风险先产出最小复现方案，不得写成“不支持”或“已损坏”。P0/P1/P2 不混批。
2. **先跑基线，再动代码。** 执行 `caching-stability.md` §8.3 的两批 pytest，修改后再跑一次；同时保留 `cached_steps > 0` 的正对照和 `max_cached_steps=0` 的逐比特回归。只报“未抛异常”不算通过。报告 §8.1/§8.3 的绝对路径按本地环境替换。
3. **兼容约束引用报告 §3，不在本文件复制一套。** 重点是不移动文件/改类名、不改默认阈值、不放宽 `update()` 跳过 None 的语义、不破坏类级 patch 的可释放性；vllm-omni fork 的 wrapper 必须仍能 disable。
4. **注意 reset 的边界。** `reset()` 只能作为增量/替换片段（`refresh_context` 的增量入参，或 `ParamsModifier` 的 replacement config），靠 `update()` 跳过 None 与既有配置合并；其返回值含大量 None，**不是可直接交给 `enable_cache` 或 `ContextManager` 的完整 config**。
5. **算法验收与生命周期验收分开。** 本文件 §6 的 PSNR、seed 和跨配置比较用于算法集成；生命周期修复还要断言函数身份、真实 block 调用数、重新 enable 后真实命中和有限性。重新 enable 要覆盖**新 adapter**（`enable_cache(pipe)` 每次新建 adapter，context 名字随之改变），只测复用同一个 adapter 会漏掉整类静默失效；每步输入相同的 fixture 上 `torch.equal` 区分不了命中与未命中。
6. **不要重走已纠正的误判。** R05 限定为未文档化 kwarg；R14 常规 CFG 不误 patch；R16 并行跳过是刻意保护；R24 最长前缀默认不做；force-refresh 统计不会被清空。详见报告 §5。
7. **单测全绿不等于真实入口修好了。** 生命周期改动合入前，在默认尺寸的真实模型上跑一遍 lifecycle：`enable → disable → enable`、同类双实例、`disable_cache(pipe.transformer)` 后重入、`load_configs` 入口。`caching-stability.md` §11 记录了单测通过、真实模型上缓存却逐步静默跳过的先例；context 命名与下游 fork 的行为见 `extension-points.md` §9。

只做分析时不改实现。进入修复时按报告 §6 的 A→B→C→D 拆分：先红测试，再修已复现问题，再补公共不变量，最后才做结构性收敛；实现走仓库正常 review 流程。

## 0. 三条铁律

1. **先定位层次，再谈优劣。** cache-dit 的 cache 只有三层，任何算法必须先落到其中一层，否则讨论没有意义：

   | 层 | 问题 | 现有实现 | 可插拔 |
   |---|---|---|---|
   | ① when | 这一步要不要算 | `CachedContextManager.can_cache()`：warmup → 步掩码 → `max_cached_steps` → `max_continuous_cached_steps` → 累积 diff 上限 → 运行期相对 L1 阈值 | 否 |
   | ② how much | 一次跳过哪些计算 | **只能是块区间** `[Fn, N-Bn)`，且 `Fn >= 1`（`can_cache` 在 `call_Fn_blocks` 之后调用） | 否 |
   | ③ what | 被跳过的部分拿什么填 | 默认复用 `Bn_residual`；可选 `CalibratorBase`（TaylorSeer / DMD / FoCa），**只换左操作数** | 是 |

2. **跨论文数字不可比，必须同 harness 复现。** 硬证据：同一方法同一算力（TaylorSeer N=7,O=2 @ 670.44 TFLOPs）的 ImageReward，在 HiCache 论文是 **0.9572**、SVD-Cache 论文是 **0.9698**、cache-dit 自己的 bench 是 **0.9128**，极差 0.057——而三篇各自宣称的增益只有 +0.02~0.05。凡是"比 X 好 3 个点"的说法，先问是不是同 harness、同 prompt、同 seed、同 FLOPs。

3. **默认答案是"不接"。** cache-dit 单人维护，任何新增都要付线性维护面。只有当收益落在**真短板**（>5x 区间）或能**显著降低**维护面时才做；否则把结论写进记录、不要写代码。

## 1. 五道闸（顺序不可跳）

1. **它打的那一层 cache-dit 有没有？** 对照 §2。若已被覆盖（尤其"判定信号"层），到此为止。
2. **收益是否在 cache-dit 的短板区间？** ≤4x 区间 DBCache 已经是 SOTA（同 harness：2.66x/IR 1.0065、3.23x/1.0221、3.94x/1.0107）。真正弱的是 **>5x**（`DBCache(F)+TS` 5.72x 只有 IR 0.9526）。只在 2–3.5x 上做文章的论文，价值必然低。
3. **是否需要 per-model 离线产物？**（标定曲线、basis、拟合系数文件）→ 需要则降权：cache-dit 目前**零** per-model 产物，这是它相对论文方法的结构性优势。**豁免条件**（三条同时满足才豁免）：① 产物跨 prompt 不变（能在任意一次推理里现算，不必随模型发布）；② 体积小到 O(D·k) 级别；③ 收益确实在 >5x 档。SVD-Cache 的 basis 属可豁免类，MagCache 的 γ 曲线不属（跨模型必须重测）。
4. **能否落在 `CalibratorBase`？** 能 → 2~4 个文件；不能 → 至少 10 处改动 + 两份 pattern 实现（见 `references/extension-points.md`），先问值不值。
5. **验收证据链是否可给？** 必须能出 raw-float 逐比特、`cached_steps > 0`、实际执行 block 数三列。给不出就不可验收，等同不可集成（细则见 §6）。

## 2. 论文常打的东西 → cache-dit 对应物

判"有没有"就查这张表，不要凭印象：

| 论文里的主张 | cache-dit 对应物 | 判读 |
|---|---|---|
| 用前 `m` 层做探针 / 用前缀块算 diff | `Fn_compute_blocks`（默认 8，CLI 默认 1） | **已有**；`Fn >= 1` 是硬约束，`m=0` 不可能 |
| 相对 L1 / 余弦 / 幅度比 度量相似度 | `similarity()`：`mean\|t1−t2\| / mean\|t1\|` | **已有**；`important_condition_threshold` 可做 per-token |
| 累积误差 / 最大连续跳过步数 | `max_accumulated_residual_diff_threshold`、`max_continuous_cached_steps` | **已有**（前者默认关） |
| 固定/预定义跳过调度（LeMiCa / MagCache 曲线 / 前 20% 保护） | `steps_computation_mask` + `steps_computation_policy`（`steps_mask()` 支持显式 bins 与 slow/medium/fast/ultra） | **已有**，缺的只是"从曲线生成 mask" |
| 用历史多步做外推 | `CalibratorBase`：TaylorSeer / DMD / FoCa | **已有三个**，第 4 个要先证明增量 |
| 整步跳过、复用整步输出 | 无（`Fn >= 1`） | **真缺口**，但见 §3 红旗 |
| 缓存 attention states / KV | 无 | 真缺口，但属另一套系统，别混进 calibrator |
| 每层独立缓存特征 | 无（只缓存块组边界张量） | 结构性差异：cache-dit 更省显存，但表达不了逐层策略 |

## 3. 红旗：出现即倾向"不必集成"

- **判定信号是离线先验**（TeaCache 多项式、MagCache 的 γ 曲线）→ cache-dit 是**实测**，信息上严格占优，还要额外背 per-model 产物。
- **只在 ≤4x 档有收益**（DiCache 2.3~3.2x）→ 打的是 cache-dit 的舒适区。
- **整步跳过且丢掉前缀块输出**（DiCache 的 `y = x + R`）→ 相对 DBCache 的 `H(Fn)_t + R_Bn` 是**降级**：每步花同样的前缀算力，却丢掉了当前步信息。
- **要求 per-model 权重 / 曲线 / basis 文件**。
- **声称的增益 ≤0.03 ImageReward 或 ≤0.5 dB PSNR** → 落在跨论文噪声内，除非同 harness 复现。
- **"越加速指标越好"**（加速后 ImageReward 反超未加速基线）→ 通常是指标噪声或选样，不要当证据。
- **只在单一模型单一份额上验证**，且没有和 DBCache 同 harness 对照。

## 4. 已判例（不要重新评估；新增判例按 §8 追加）

| 论文 / 方案 | 裁定 | 一句话理由 |
|---|---|---|
| **SoftCache**（τ 预算刷新 + sampler 跳步，2026） | **已实现（2026-11-26，#1418，`softcache_utils.py` + `calibrators/residual_motion.py`）；FLUX 4 prompt 验收，>4x 档首选，但依赖就地改写活 scheduler** | 跳过仍是块区间 + `Bn_residual` 复用，跳步只放大 dt 并把被删节点变 dt=0 padding；同加速档 28.46dB 优于 plain DBCache 26.40dB。结构代价：只能 FlowMatch-Euler、拒绝 `steps_computation_mask`/separate CFG/transformer-only；探针必须用 `torch.compiler.disable` 包 `norm1.forward`，forward hook 在 compile 下只在 trace 期触发（静默退化为全算）。见 `landscape.md` §2.9/§4.10 |
| **BRACE**（barycentric rational forecast，2026） | **已实现（2026-11-19，`calibrators/brace.py`）；完成 FLUX 单点功能验收，仍需高加速/多骨干验证** | C≤3 真实锚点 FIFO、闭式权重、只换 `Bn_residual`；单点 compile 对照中 C2/C3 PSNR 29.57/30.75dB，reuse 29.03、TaylorSeer 31.52，不能据此宣称普遍优于现有预测器。见 `landscape.md` §4.7 |
| **BeziCast**（Tikhonov Bernstein/Bézier 等价权重 + guardrail，2026） | **已实现（2026-11-19，`calibrators/bezicast.py`）；纯预测器完成 FLUX 单点+重跑，guardrail 默认关闭** | 论文默认 K=6/n=4/λ=0.5；cache-dit 单点 guard off/on 相对 compile 为 30.56/30.46dB，重跑 noise floor 39.60/32.58dB，guardrail 尚无稳定收益。见 `landscape.md` §4.8 |
| **SeaCache**（SEA-filtered relative L1，2026） | **已实现（2026-11-19，`cache_contexts/seacache_uitls.py`）；通用 DBCache 可选探针，完成 FLUX 单卡+CP2 验收** | 不改 CacheType/缓存对象，原 similarity 不变；支持 flow/VP/AB、packed/dense、CP/TP/CP+TP。351 项回归与 SGLang 23 项通过；单点不构成普遍收益结论。见 `landscape.md` §4.9 |
| **RACER**（双预测分歧 + trust region，2026） | **探针接做高加速 guard PoC；shrink-only 观察** | 无当前真值，但需短 trace 标定 O(1) 标量与显式只读 probe；per-model 标定仍按闸 3 降权。整套收益不可归因给 shrink/refresh/repay 任一单件。见 `landscape.md` §2.8 |
| **2026 其余候选** | **按完整报告裁定，不重复调研** | GP-Refiner/Spectrum/HybridFF 观察；L2P/LESA/FADE 默认不走通用零产物路线；SoftCache/FeatFix/SpecKCast 属跨层。24 篇深读 + 6 篇初排见 `references/2026-cache-algorithms.md` |
| **HiCache**（Hermite 基） | **已实施（2026-11-18，`calibrators/hicache.py`，#1359）** | 与 `TaylorSeerCalibrator` 数学同构，只差基；落点定为 `taylorseer.py` 的 `_basis_term()` 钩子 + 独立文件（阶梯单份）。FLUX 1.7× 同 harness：HiCache 33.33dB > reuse 31.72 > TS-o2 30.91，σ=1 崩到 24.99（复现论文消融）。σ 仍 per-model 必调；1.7× 档一阶已够。数字见 `references/landscape.md` §4.5 |
| **SVD-Cache**（子空间拆分） | **v1 已实施（2026-11-17，负结果，不建议生产用）** | `SVDCalibrator` 已接入（`calibrators/svd.py`，两种 predictor：`ema` / `taylor`，在线 basis）。FLUX.1-dev 1024² 28 步同 harness 实测：1.9x 档 reuse 23.11dB / `ema` 20.62dB / `taylor` 23.38dB / TaylorSeer 24.21dB；4.9x 档 15.95 / 15.56（o1） / 15.63dB。结论：`ema` 是两锚点凸组合、只能后向平滑；`taylor` 才是论文 Fig 5(b) 那支，能追回大部分但**仍不如全张量 TaylorSeer**，且多 ~0.6s/图；损失来自**冻结残差**（τ 0.9→0.999、k 5→1100 只补回 +0.43dB），不是 predictor 本身。详见 `references/landscape.md` §4.4 |
| **MagCache**（幅度律 + 整步跳） | **不接**；只在"固定调度更好"被验证后考虑给 `steps_mask` 加一个 policy | 两个守卫 cache-dit 已有；同算力整步复用比块级复用差 ~10 dB；需 per-model γ 曲线，且运行期无法自测 |
| **DiCache**（探针 + 整步跳 + DCTA） | **不接**（2026-11-17 裁定） | "when" 与 DBCache 逐项同源；档位在舒适区；整步复用丢当前步信息属降级；DCTA 需改 `approximate()` 签名穿主路径，收益不抵成本 |
| **Z-Cache**（未来锚点重放 + 自反思，2026-11-01） | **不接（2026-12-03 复核）** | 整步特征库缓存 + 回滚采样循环，`CalibratorBase` 表达不了（需未来锚点）；重放便宜的前提是整步输出缓存，套 DBCache 要重跑 `Bn`。6.22x 是 FLOPs，墙钟 2.93x；同墙钟被 TS N=6 支配（3.17s/28.71dB vs 3.10s/28.84dB，SSIM/LPIPS/IR 全差）。见 `landscape.md` §2.10/§4.11 |
| **TaylorSeer / FoCa / DMD** | 已实现 | 三者互斥，`calibrator_type` 三选一 |
| **DBCache** | 已实现 | 主干 |

## 5. 落点速查（细节见 `references/extension-points.md`）

按改动面从小到大，**优先选上面的**：

1. **只换预测器** → 新 `calibrators/<name>.py` + 工厂注册 + CLI flag。`CalibratorConfig.calibrator_kwargs` 能透传参数，**不需要新 dataclass**。
2. **换基 / 换系数** → 扩展现有 calibrator（HiCache = Taylor 的 `basis` 开关；把 FoCa 的常数系数换成数据驱动系数，仍是同一类改动）。不新增 `calibrator_type`，维护面零增长。**例外**：用户明确要求独立文件/独立算法名时按方案 1 走，但基函数仍必须做成基类钩子（`_basis_term`）而不是复制累加循环，见 HiCache 先例。
3. **换调度** → 给 `steps_mask(mask_policy=...)` 加一个预设/生成分支（`cache_interface.py`）+ CLI flag（`cli/entrypoint.py`），运行时配合 `steps_computation_policy="static"`。2 个文件，不动跳过粒度。
4. **换跳过粒度** → 新增 `CacheType`：enum / config / load_configs / ContextManager / context / blocks `__new__` / **两份 pattern** / stats / summary / CLI，约 10 处。**最后手段**。

## 6. 验收纪律（不可协商）

- **PSNR 量纲**：`calculate_psnr` 的 peak 固定为 255（#1335 只修了 uint8 模减法回绕，**没有**改量纲假设），喂 float[0,1] 仍旧白送 +48.13 dB。要么自算（`data_range=1`），要么先把输入乘 255。
- **固定 seed**（默认 0），同配置重复跑必须先得到逐比特一致，才谈跨配置比较。
- **`cached_steps > 0` + executed steps** 两列必给，否则"零缓存"也能全绿。
- **`max_cached_steps=0` → 逐比特**回归用例，每个新预测器/策略都要有。
- **与 `--compile-config 'transformer'` 组合 run-to-run 不收敛**，只能报区间，不能与其他行共用同一 `rdt` 工作点。
- **不许跨模型搬参照物**：不同模型/分辨率/指标各是各的尺。
- **`--cache-config '...,auto=True'`（`AutoBlockAdapter`）**：auto 走延迟探针，cache 命中证据仍只认
  `Cache Steps`（`Executed Steps` 不减前向、`-1.0` 是 `rdt>=1` 短路标记）。必须配 `rdt=1e9` 接线正对照，
  否则 auto 装上但零命中时 PSNR=inf 是平凡相等，不构成证据。
  - **AutoBlockAdapter × cache v1/v2（2026-12-17 默认迁移）**：auto 未指定模式时默认 v2，非 auto
    路径仍默认 v1。显式 v1 把 block 列表塌缩成单元素 wrapper，上游 for-loop 只跑一次，所以 auto
    在 v1 下会直接拒绝循环体内有额外操作/状态累积/逐层参数/第二个 module 的栈（probe invariants +
    AST scan + probe guard），不能靠 auto 绕过 v1 lowering pass。默认 v2 逐 block 原地包装、保留上游
    for-loop，循环体操作照常执行，因此 auto 跳过上述 v1-only 检查与 guard，可以直接缓存这类栈
    （已验证 loop-body `append`/局部状态每层仍执行且 `cached_steps > 0`）。v2 仍要求 pattern inference
    证明逐 block I/O 契约，例如 block 之间改写 hidden stream 仍拒绝。未指定模式的 deferred adapter
    到 `enable_cache` 才解析模式并应用 normalization，因此显式 `mode="v1"` 可在 probe/并行前覆盖默认
    v2；eager 探针（`probe_now=True` / `probe_inputs` / `probe_fn`）同样默认 v2，只有目标是 v1 时才必须
    在构造时显式传 `cache_mode="v1"`。

## 6.1 cache v2 与 v1 的功能边界（2026-12-17 记录）

| 项 | 定位 / 处理 |
|---|---|
| 18 个 legacy functor 家族 | 已全部迁移为 v2 normalized-v2 surface/pass；模型语义覆盖不再是 v2-v1 缺口，v1 lowering 仅保留作 v1 兼容 |
| SoftCache | **不在 cache v2 支持范围**；v2 显式拒绝（transformer-level padded calls），后续不再讨论对 v2 的支持或改造方向；v1 路径保持现状，显示清晰报错 |
| SeaCache | 作为 DBCache 的 probe 指标复用 `can_cache` 路径；已完成 v2 CPU tiny 专项验证（`tests/api/test_seacache_v2.py`，20 函数 / 29 用例，含 `mc=0` 逐比特、SEA 门控、AB index、scheduler 派生 `flow`/`vp` AB、separate CFG 分支 anchor、calibrator 组合、whole-module `fullgraph=False` compile、双栈 v1/v2 AB 对齐、compile 下 `mc=0` 与无缓存 compile 逐比特一致及 compile/eager 逐拍 `can_cache` 决策与 SEA anchor 一致（`eager`/`aot_eager` backend），已进 CI），且 2026-12-21 有 FLUX.1-dev 真机（`hit` 对 eager `stock` 38.615 dB）与 Qwen-Image-2.1 Turbo 关 prefix KV 真机证据。2026-12-29 复核更正：早期表中的 `compile` 臂 28.289 dB 是对 eager `stock` 的跨基线 PSNR，纯 Inductor regional compile（不开缓存）自身对 eager `stock` 就有 28.316/30.947/35.013 dB（seeds 0/1/2）漂移，28.289 落在该地板上，并非 SeaCache 精度退化（`mc=0`+compile 与纯 compile 逐像素一致 PSNR=`inf`；同基线 `compile SeaCache` 对 `compile` 基线 3 seed 为 38.558–41.698 dB，与 eager `38.615–41.994 dB` 相当；运行时无 bug，详见 `docs/user_guide/CACHE_API_V2.md` 同基线对照表）。CP/TP/Ray 与 L1-diff 前缀仍未验证，不宣称支持；`seacache_feature_shape` 为常量几何，Qwen-Image-2.1 默认 prefix-KV（prefill 与 decode token 数不同）须关 KV cache（对照 `stock_nokv`）或用普通 DBCache |
| 量化 / offload 组合 | 已真机验证子集（2026-12-21 矩阵，见 `docs/user_guide/CACHE_API_V2.md`）：TorchAO `float8_per_row`、cache-dit native FP8/NVFP4（含/不含 fused MLP）、FP6 W6A6、MXFP4（FLUX 与 Qwen-Image 2.1 多数臂）、SVDQ W4A4（仅 FLUX.1-dev，且 SVDQ 本身 run-to-run 非确定）；offload 覆盖 `layerwise`、`cpu_offload`、`sequential_cpu_offload` 与 H3-Image `adaln_online`/`adaln_host`。SVDQ×Qwen-Image-2.1、其余 offload/TP×offload 组合未验证，按覆盖矩阵逐项核对 |
| 并行组合 | 仅验证子集（FLUX/Qwen-Image-2.1 的 CP/TP/USP/CP+TP 等）；其他模型/轴组合未验证，normalized surface 对不在 `allowed_parallel_axes` 的轴 fail-closed |
| v1→v2 原地切换 | 已 v1 lowering（尤其 v1+并行）的模型不能复用同一实例切 v2，需重建模型；已 normalized 模型再启 v1 也会拒绝 |
| `UnifiedBlocks` / `mock_transformer` / `collect_unified_blocks` 覆写 | 仅 v1 兼容路径；v2 不走塌缩路径，不需要也不应改写这些钩子，保留现有 v1 兼容语义与 guard，不要随意改写 |
| `fullgraph=True` / CUDA Graph | v1 下同样难支持，不是 v2 专属缺口；当前与未来均不作为支持目标，保持拒绝/明确报错 |
| `models/` fused pipeline（如 Fused Qwen-Image 2.1） | 当前 fused pipeline 在 v2 显式拒绝，stock `QwenImage21Pipeline` 可走 v2；这是 `models/` 下 fused pipeline 与 diffusers 重复组网的问题，超出 cache v2 范围，另议是否改为对标注 diffusers model 应用 pass 的范式而非重写模型组网 |

详细覆盖状态与未验证组合见 `references/cache_v2_coverage_matrix.md`；本条为边界记录，不改变既有 v1 兼容语义。

**路线决定（2026-12-17 更新）**：除上述已明确 out-of-scope 的项外，v2 剩余问题主要是**测试覆盖/验证矩阵缺口**，不是已知架构阻塞；非 auto 的 `mode` 默认值仍为 v1，至少等到 **cache-dit v2.0.0** 再评估全局切换。auto cache 已默认 v2，显式 `mode="v1"` 保留旧行为；deferred probe 必须等启用时解析模式，eager probe 目标 v1 时显式传 `cache_mode="v1"`。

**测试覆盖重点与权重缺失处理（2026-12-17）**：
- **18 个已迁移 normalized-v2 家族的真机 E2E**：优先按 `cache-dit-model-integration` skill 的 `references/model_download.md` 获取权重并补真机 E2E（ModelScope 优先：先核对精确 repo id，再 `modelscope-hub download --model <repo> --local_dir <dir>`；不存在时走 hf-mirror 的 `hf download` fallback；运行时不联网下载）；**确实无法下载时，至少保留 CPU tiny 模拟测试即可满足最低覆盖**，不要因缺权重阻塞或静默标为已覆盖。
- **所有模型（cache v1/v2）通用最低基线**：每个模型至少要有 CPU tiny 模拟 / contract 守门测试（循环 I/O、`mc=0`、命中/forced 统计、生命周期/错误路径）；其他模型家族 / default-contract adapter 数量多且多数非当前热点，只要求这个 CPU 基线即可，不要求为每个模型补真机权重 E2E；仅当前热点重点模型按需再补真机臂。
- **后续真正有意义的测试重点**：并行组合、量化、`AutoBlockAdapter` × Cache V2、生命周期/错误路径、集成入口（Ray / serve / CLI），逐步把覆盖矩阵中的这些 lane 从 ❓ 收口为 ✅ 或明确拒绝。

## 7. 找候选论文（外部索引）

[`leeguandong/Awesome-DIT-Cache`](https://github.com/leeguandong/Awesome-DIT-Cache)（2026-11-19 实测默认分支为 `main`；README 自述最近核验 2026-11-15）是中文索引，章节结构与本 skill 的三层模型可以对齐：

| 仓库章节 | 对应本 skill 的层 | 用法 |
|---|---|---|
| §2 按缓存/复用粒度（2.1 Step / 2.2 Block / 2.3 Attention / 2.5 Fine-Grained / 2.8 Residual） | ② how much | 判断一篇论文的粒度是不是 cache-dit 表达不了的 |
| §3 按调度策略（3.1 Static / 3.2 Timestep / 3.3 Layer / 3.4 Predictive / 3.6 Frequency / 3.9 Hybrid） | ① when、③ what | `3.4 Predictive` 是 calibrator 候选池；`3.1/3.2` 是 `steps_mask` 候选池 |
| §2.9 粒度 × 调度交叉矩阵 | — | 找"空白格"= 尚未被做过的组合 |
| §1.1 方法全景表 / §1.2 演化时间线 | — | 快速看某个名字是否已被收录、属于第几代 |
| §4 测评（指标/基线/benchmark） | — | 对齐评测口径，避免跨 harness 比较 |
| §5 工程、系统与硬件 | — | 服务级/跨请求复用，**不属于** cache-dit 的范围 |

注意该仓库的收录边界：不含纯量化、纯蒸馏、纯 attention kernel、纯并行推理——正好是 cache-dit 已有的那几块。筛完后剩下的才是 cache 候选。

## 8. 交付与落盘

**算法集成的结论模板只有一份**：`references/paper-triage.md` §5（A/B/C/D 判据 + 落点 + 裁定 + "若接的第一步证伪实验"）。填不满就说明没查完。稳定性维护则使用 `references/caching-stability.md` 的证据分级、分阶段方案和状态回写格式。

落盘按模式选择版本化目标，**草稿和版本化都要写**：

| 去向 | 路径 | 性质 |
|---|---|---|
| 草稿 | `cache-dit/.tmp/research/<topic>_analysis.md`（扁平 snake_case，不建日期子目录；`.tmp/` 被 gitignore） | 可丢弃 |
| **算法版本化** | 本 skill 的 `references/landscape.md`：§2 补算法骨架、§3 补候选裁定、§4 补来源内数字；完整算法长报告可另存 `references/<year-or-topic>.md` 并加入 ROUTE FIRST | 随 PR 提交，是下次评估的第一手依据 |
| **稳定性版本化** | 本 skill 的 `references/caching-stability.md`；探针保存为 `scripts/caching_robustness_probes.py`，日志不随 skill 分发 | 固定文件名，不按年份另开；`.tmp` 中的报告和日志只是当时证据 |

**稳定性报告的状态回写协议：**

- 不覆盖 `caching-stability.md` 的基线正文。后续在文末追加“复核与状态记录”，按 R ID 记录 `open / fixed <PR#> / wontfix / conditional`、复核 HEAD、日期和证据，避免已修项被当成现存 bug。
- 任何触碰 `src/cache_dit/caching/**` 的 PR，如果涉及报告中的 R 条目，必须同步更新对应状态；新主题另建 `references/<topic>-stability.md` 并加入 ROUTE FIRST，不覆盖历史基线。
- 报告中的 `.tmp` 探针和日志会被 gitignore。需要复核时运行 skill 内的 `scripts/caching_robustness_probes.py`，不要依赖临时日志仍存在。

在 cache-dit 仓库内、装有依赖的环境中复跑（动态定位仓库根，脚本自行校验）：

```bash
ROOT="$(git rev-parse --show-toplevel)"
mkdir -p "$ROOT/.tmp/research" && cd "$ROOT/.tmp/research"
env CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$ROOT/src" python \
  "$ROOT/.agents/skills/cache-dit-cache-integration/scripts/caching_robustness_probes.py"
```

只写 `.tmp` 而不回写对应的版本化文件，结论会跟临时目录一起消失——这是最容易漏的一步。
