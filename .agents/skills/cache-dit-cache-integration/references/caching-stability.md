# cache-dit `caching` 模块鲁棒性与稳定性 Review

> 基线：`cache-dit` `dev` 分支，HEAD `3e0e9abcc8b5adfed4efc643b005682c96975070`。
> 范围：`cache-dit/src/cache_dit/caching/` 全部 110 个 Python 文件，共 19,045 行；另有 1 个 2 行的 `.gitignore`。
> 方式：完整阅读、调用链复核、四路独立复审、下游兼容面核查、CPU 最小探针。未修改任何 tracked 源码，未运行大模型或 GPU 矩阵。
> 日期：2026-12-11。

## 1. 结论

DBCache 主干的 Fn 探针、`can_cache()`、Bn 残差复用和 calibrator 抽象基本清楚，适合单进程、单 context、按 forward 顺序推进的推理。当前风险主要集中在装配生命周期、配置进入路径、静态/数值边界和跨模型维护面：

1. **生命周期存在确定性崩溃和静默失效。** 同类双实例全部释放后，下一次调用抛 `AttributeError`；非规范 transformer 目标释放后重新 enable，`cached_steps` 从 `[1]` 变成 `[]`；复用同一 adapter 做 partial release 后重新 enable 抛 `TypeError`。三项均已 CPU 复现。
2. **公共配置与返回值契约有断点。** YAML `cache_type` 保持为字符串；未文档化的 `cache_type=` kwarg 被静默忽略；transformer-only 返回 `[transformer]`，且现有文档示例本身混用 pipeline 与 transformer。
3. **缓存判定有可复现的冷启动、越界和非数值问题。** static mask 首步为 0 时 warmup 自动被截断为空，`max_warmup_steps=8` 也崩；mask 长度不足时尾部无条件缓存；阈值短路绕过形状检查；0/0、0/非零和部分零 token 分别产生 NaN/inf；SVD 退化基及现有 fallback 都可能产生 NaN。
4. **维护面随模型数线性增长，缺少公共不变量测试。** 81 个注册前缀、78 个 adapter 工厂、18 个实际 PatchFunctor 依赖注册顺序和前缀遮蔽；默认 TaylorSeer 的数值预测路径没有断言，18 个实际 functor 中 12 个无直接类名测试引用。

建议顺序：**先修已复现的正确性与生命周期问题；再补配置、patch、判定、calibrator 的 tiny CPU 契约测试；最后做注册表、adapter 和 functor 的结构性收敛。** 第一阶段不移动文件、不改类名、不删除兼容层、不调整默认数值。

### 1.1 核心发现与优先级

| ID | 级别 | 发现 | 证据 | 主要影响 |
|---|---|---|---|---|
| R01 | P0 | YAML `cache_type` 被写成 `str`，`ContextManager` 拒绝 | CPU 复现 | `enable_cache(pipe, **load_configs(...))` 失败；sglang 使用该组合 |
| R02 | P0 | 同类多实例的类级 `__call__` 所有权不完整 | CPU 复现 | 活动实例互相重建 context；全部释放后下一次调用抛 `AttributeError` |
| R03 | P0 | `create_context` 早退返回 `(None, pipe)`，下游按列表下标 | CPU 复现 | 同一 adapter 做 `disable(transformer) -> enable` 时抛 `TypeError` |
| R04 | P0 | transformer-only 返回 `[transformer]`，不是入口承诺的原对象 | CPU 复现 | 返回值与入口注释冲突；文档示例还混用两种对象 |
| R05 | P2 | 未文档化 `cache_type=` kwarg 的 NONE 早退不可达 | CPU 复现 | 该 kwarg 被静默忽略；文档化的 `DBCacheConfig(cache_type=NONE)` 路径则明确报错 |
| R06 | P0 | static mask 可在无 buffer 时命中，越界尾部又无条件缓存 | CPU 复现 | 首步崩溃，或尾部无限复用旧状态；与 warmup 配置无关 |
| R07 | P0 | 阈值短路先于形状检查，相似度有多处除零 | CPU 复现 | 形状变化被掩盖；NaN 污染日志统计，inf 污染累计预算 |
| R08 | P0 | SVD-Cache 零首锚后接非零锚生成 NaN | CPU 复现 | 预测和现有 `_fallback()` 均可能非有限 |
| R09 | P0 | DMD 非法精度和数值失败被静默吞掉，reset 诊断不安全 | CPU 复现 | 配置错误、OOM 和普通退化不可区分；部分 reset 的 `strify()` 抛错 |
| R10 | P0 | Pattern 4/5 的 encoder hidden-states 分支写错对象 | 静态调用链可证 | `calibrator_cache_type="hidden_states"` 时缓存语义错误 |
| R11 | P0 | `refresh_context` 非事务式，成功后 current context 也可能陈旧 | 静态调用链可证 | persistent 路径失败后硬崩；成功后立即读取仍可能得到旧配置 |
| R13 | P0 | `disable_cache(pipe)` 未释放 adapter 的真实 transformer 目标 | CPU 复现 | 释放再 enable 后缓存静默永久失效，并行/量化标记也可能漏清 |

## 2. 覆盖、方法与证据口径

### 2.1 文件覆盖

| 目录 | Python 文件数 | 审查内容 |
|---|---:|---|
| `caching/` 根目录 | 6 | 入口、类型、mask、配置加载、ParamsModifier、导出 |
| `cache_blocks/` | 6 | 两套 forward pattern、统计、offload 辅助 |
| `cache_contexts/`（不含 calibrators） | 7 | context、manager、配置、SoftCache、SeaCache、导出 |
| `cache_contexts/calibrators/` | 10 | 8 类 calibrator、基类、配置与工厂 |
| `cache_adapters/` | 3 | 同步/自动装配、context 创建、forward/call patch、释放 |
| `block_adapters/`（含 model_adapters） | 58 | 注册、自动探针、53 个模型适配文件 |
| `normalization/passes/`（20）与 `caching/v1/lowering/`（2） | 22 | 统一 Normalize Pass 与 v1 兼容 wrapper；模型 forward 改写收敛到此 |
| **合计** | **112** | 无未说明跳过；核心与高风险文件逐行，thin adapter 做结构、pattern、block、probe 核对 |

三路并行通读后，主审另行复核核心状态机、公开入口、`cache_adapter.py`、两套 block pattern 和下游调用面。四位 Code Review agent 分别复审状态机与数值、生命周期与兼容、adapter/functor、证据与测试；所有主发现均回源到当前源码。旧 `.tmp/`、`build/`、`dist/` 副本未作为结论依据。

### 2.2 证据与优先级口径

- **CPU 复现**：本次实际执行得到结果；探针、日志见第 8 节。
- **静态可证**：有完整调用链、触发条件与相矛盾的实现；不等同于已在真实模型上观察到坏图。
- **条件性风险**：依赖特定上游 block、CP/TP、compile、offload 或真实权重；只给验证方案，不写成已发生故障。
- **P0**：已复现或有完整静态调用证的正确性问题，包括公共路径、确定性崩溃、非有限输出和静默失效。
- **P1**：已定位的静态缺陷、配置契约缺口或需要优先补测的公共不变量；R17 先做 tiny 复现，不把修复预先写成结论。
- **P2**：条件性风险、可观测性与维护债务，按第 6 节独立验证和收敛，不与 P0 修复混批。

正文源码引用相对工作区根；第 9 节清单为便于阅读，相对 `cache-dit/src/cache_dit/caching/`。

### 2.3 实际执行链

```text
enable_cache
  -> CachedAdapter.apply / cachify
    -> create_context（manager、请求级 reset、pipe.__class__.__call__）
    -> mock_blocks / mock_transformer（每步临时替换 block stack）
      -> CachedBlocks.forward
        -> set_context（可能 refresh）
        -> Fn blocks -> mark_step_begin -> can_cache
          -> warmup / step mask / cached-step caps / accumulated diff
          -> threshold / SoftCache / SeaCache / similarity
        -> 命中：add_cached_step -> apply_cache -> Bn
        -> 未命中：更新 Fn/Bn -> Mn -> Bn
  -> pipe 请求结束：apply_stats_hooks
disable_cache
  -> 恢复 transformer.forward / pipe.__class__.__call__
  -> 清理 context、参数和统计
```

## 3. “接口不变、社区兼容”的具体边界

1. **顶层导出与行为**：`enable_cache`、`disable_cache`、`refresh_context`、`steps_mask`、`summary`、`supported_pipelines`、`get_adapter`、`BlockAdapter`、`DBCacheConfig` 及 calibrator 配置。
2. **深路径也是兼容面**：vllm-omni 直接导入或继承 `CachedAdapter`、`CachedContextManager`、`CachedBlocks_Pattern_0_1_2/3_4_5`、`FakeDiffusionPipeline`；sglang 直接导入 `cache_manager` 并类级替换 `CachedContextManager.similarity`。第一阶段不移动文件或重命名类。
3. **私有属性已是事实 API，但 `_original_call` 是双向契约**：`_context_manager`、`_context_names`、实例与类上的 `_is_cached` 被下游读写；sglang 还往 `_context_manager` 写通信 group。vllm-omni fork 会写 `__class__._original_call`，cache-dit 释放路径必须继续恢复这些 wrapper，不能只读新槽位。
4. **`reset()` 的空字段语义必须保留**：sglang、vllm-omni 和官方示例都用 `DBCacheConfig().reset(少量字段)` 做增量 refresh。`update()` 跳过 None 是增量合并成立的关键；不能让 `reset()` 自动回填默认值，也不能为“清空字段”改成允许写 None。
5. **dataclass 反射与动态属性**：xDiT 用 `dataclasses.fields()` 校验字段，并调用 `dataclasses.replace()`；下游还会在 config 上挂私有属性。字段增删改名不是“内部重构”。
6. **注册与 dispatch 顺序**：`BlockAdapterRegister._adapters` 是插入有序的首匹配前缀表；`supported_pipelines()` 的数量和顺序应保持。最长前缀改造还涉及三个匹配器，不能只改一个。
7. **扩展点与已废弃入口**：`PatchFunctor`、`BlockAdapter`、`ParamsModifier` 的调用形态，`load_options`、deprecated kwargs、`refresh_context` 缺少 manager 时只 warning 的行为，均可能被下游依赖。
8. **YAML/CLI 键和默认值**：只修类型归一化和错误诊断，不改键名、阈值、Fn/Bn、warmup、calibrator 默认值。

**维护禁令**：不要求逐模型新增注册项；不删除 `reset()`、`load_options`、类级标记或旧私有属性；不以“清理”为名修改默认数值行为；不让用户为了获得修复而改调用代码；不放宽 `update()` 的 None 语义；不让 vllm-omni 的 fork 无法释放。

## 4. 主发现与兼容修复方案

### R01｜YAML `cache_type` 类型未归一化

- 位置：`cache-dit/src/cache_dit/caching/load_configs.py:184-195`、`cache-dit/src/cache_dit/caching/cache_contexts/context_manager.py:17`。
- 事实：`str(kwargs.get("cache_type"))` 只用于判断，随后 `update(**kwargs)` 把原始字符串写入 config；`ContextManager` 却与 `CacheType` 枚举比较。YAML 写 `cache_type: NONE` 也会在非 DBCache 分支被拒绝，显式关闭无法通过该键表达。
- 探针：加载 `examples/configs/cache_seacache.yaml` 得到 `type=str`，随后 `ValueError: Unsupported cache_type: DBCache.`。
- 漏检原因：`cache-dit/tests/api/test_load_configs.py:28` 与 `:41` 先把两边转成字符串再比较。
- 下游影响：`sglang/python/sglang/multimodal_gen/runtime/pipelines/diffusers_pipeline.py:605-614` 直接执行 `load_configs -> enable_cache`。
- **方案**：在 loader 内用已有 `CacheType.type()` 归一化，保留原 YAML 键和返回结构；测试改为 `isinstance(...) is CacheType.DBCache`，并增加真实 loader 到 `ContextManager` 的 round-trip。
- **兼容性**：签名、键、默认值、导入路径均不变；社区无需改 YAML。

### R02｜类级 call patch 缺少实例所有权和死 wrapper 直通

- 位置：`cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:238-261`、`:257`、`:674`、`:726-740`。
- 事实：每个实例保存自己的 context manager，但 wrapper 和 `_original_call` 槽位属于 pipeline 类。实例 B 会链到 A 的 wrapper；任一实例释放都会删除类槽位，剩余实例无法恢复，且活动 wrapper 会替其他实例重建 context。
- 探针：`restored_after_both_disabled=False`；全部释放后再次调用得到 `AttributeError: 'MultiInstancePipeline' object has no attribute '_context_manager'`。
- 范围限定：persistent `FakeDiffusionPipeline` 路径不安装类 `__call__`，本项主要影响同进程多个同类非 persistent pipeline；共享类标记的其他影响归入释放对称性。
- 对比：延迟 auto 路径在 `cache-dit/src/cache_dit/caching/cache_adapters/auto_cache_adapter.py:30-45`、`:247-252` 已实现实例归属和死 wrapper 直通。`cache-dit/tests/api/test_magi2_adapter.py:152-158` 还用“每次建子类”绕开同类共享问题。
- **方案**：把“按实例摘链 + 死 wrapper 直通 + 实例身份守卫”移植到同步路径；不要只做引用计数，因为已释放实例的 wrapper 仍可能留在链中执行。保留 `_original_call` 的 legacy 恢复兜底：新实现优先读自有链，同时继续兼容下游 fork 写入的旧槽位。
- **兼容性**：公开 API 不变；类级标记暂不改成纯实例标记，避免改变 cache-dit `test_multi_transformer_is_cached` 与下游对 `_is_cached` 的既有断言。验收必须包含“全部释放后再调用一次”。

### R03｜“已缓存”早退与后续装配契约不一致

- 位置：`cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:180-185`、`:113-120`、`:616-637`。
- 事实：早退返回 `(None, block_adapter.pipe)`，但 `mock_blocks` 把第二项当 `List[Dict]` 并下标访问。只释放 transformer 会留下 pipe 的 manager 和类标记，正好进入该分支。触发需要复用同一 `BlockAdapter`/pipe；新建 adapter 会新建 fake pipe，不进入该早退。
- 探针：`enable -> disable(transformer) -> enable` 得到 `TypeError: 'TransformerReleasePipeline' object is not subscriptable`。
- **方案**：在 `cachify` 统一判定“pipe 与全部 transformer 都已完整装配”；早退仅表示无需重复建 context，不应跳过 transformer 一致性检查。若保留早退，下游必须能处理其特殊返回形态，且多 transformer 检查 `all()`。
- **兼容性**：不改入口；修正失败路径，不改变成功装配结果。

### R04｜transformer-only 返回值与入口承诺相反

- 位置：`cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:58-77`、`cache-dit/src/cache_dit/caching/block_adapters/block_adapters.py:562-563`、`cache-dit/src/cache_dit/caching/cache_interface.py:357-360`。
- 事实：normalize 把单 transformer 变为列表，随后直接返回 `block_adapter.transformer`。入口注释明确要求返回调用方传入的对象。
- 探针：返回 `list`，元素类型为传入的 transformer。
- 文档冲突：`cache-dit/src/cache_dit/caching/cache_interface.py:652-681` 与 `cache-dit/docs/user_guide/CACHE_API.md:228-239` 同时把返回值当 pipeline 调用、又用它读取 `.transformer`；即使返回原 transformer，这些示例仍互相矛盾。
- **方案**：仅对“入口是单个 `nn.Module`”返回该原模块；多 transformer 和 BlockAdapter 保持现状。补充 raw transformer、adapter、pipeline、多 transformer 四类返回值测试，并把文档改成 `transformer = enable_cache(pipe.transformer, ...)` 与原 `pipe` 两个变量。
- **兼容性**：丢弃返回值的 sglang/vllm-omni/xDiT 不受影响；返回原对象符合既有接口承诺。

### R05｜未文档化 `cache_type=` kwarg 的 NONE 早退不可达

- 位置：`cache-dit/src/cache_dit/caching/cache_interface.py:355-367`、`cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:151-157`。
- 事实：先初始化空 `context_kwargs`，再从同一字典读取尚未写入的 `cache_type`；真正的 `kwargs["cache_type"]` 没有被检查，相关类型与相等性 assert 也未执行。
- 探针：传 `cache_type=CacheType.NONE` 仍调用 `CachedAdapter.apply` 一次。
- **级别说明**：这是未文档化 kwarg 的静默失效路径，故为 P2；文档化的 `DBCacheConfig(cache_type=NONE)` 会在 `ContextManager` 明确抛 `ValueError`，不能笼统写成“所有 NONE 都静默开缓存”。
- **方案**：第一步只恢复 NONE 早退并给未知字符串 warning，不立刻激活两条 assert，避免把历史静默行为突然变成硬错误。需注意修复后 `DBCacheConfig(cache_type=NONE)` 从 ValueError 变成 no-op 也是行为变更，应写入兼容表并单独评审。
- **兼容性**：不改函数签名或枚举值；类型收紧另行处理。

### R06｜static step mask 的冷启动与越界尾部

- 位置：`cache-dit/src/cache_dit/caching/cache_contexts/cache_manager.py:1258-1263`、`:1197-1211`；`cache-dit/src/cache_dit/caching/cache_contexts/cache_context.py:315-347`。
- 冷启动事实：`mask[0]==0` 时 `first_continuous_compute_steps=0`，warmup 被 mask 自动截断为空；首步 `can_cache` 直接返回 True，随后 `apply_cache` 断言。与 `max_warmup_steps` 取值无关。
- 探针：`mask=[0,1]` 时，warmup=0 和 warmup=8 都得到 `can_cache=True`、`AssertionError`。崩溃前 `add_cached_step()` 已先执行，计数也会被污染。
- 越界事实：`current_step >= len(mask)` 时 `is_in_full_compute_steps()` 返回 False，static 分支仍直接返回 True。`mask=[1,0,1]` 跑 7 步的判定为 `[False, True, False, True, True, True, True]`，尾部不崩、不告警，却无限复用旧状态。
- 生成路径区别：内置 `steps_mask()` 恒以 compute 开头并强制末位为 1，不会自然触发冷启动；风险来自手写 mask、用户改步数或复用 mask。
- **方案**：static 分支前检查 Bn/encoder buffer 是否就绪，未就绪则完整计算一次并 warning；同时校验 mask 长度与实际步数，越界时回落到动态判定或完整计算，不能静默无限缓存。
- **兼容性**：默认值、mask 格式和合法 schedule 不变；只将崩溃或无限缓存变成可诊断行为。

### R07｜阈值短路与相似度计算的边界顺序

- 位置：`cache-dit/src/cache_dit/caching/cache_contexts/cache_manager.py:875-939`、`cache-dit/src/cache_dit/caching/cache_contexts/cache_context.py:229-244`。
- 已复现一：形状 `[2]` 与 `[3]` 在 threshold=`1.0` 时被判相似，因为 `>=1.0` 分支早于 shape check。
- 已复现二：0/0 得到 `diff=nan`，但不进入 accumulated（`diff > 0.0` 为 False），主要污染 residual diff 和 summary 日志的百分位。
- 已复现三：0/非零得到 `diff=inf`，且 `accumulated=inf`，会让累计阈值在本次 context 内永久生效。
- 已复现四：`important_condition_threshold>0` 时，`token_diff = token_m_df/token_m_t1` 在部分 token 为零时也会产生 inf，并污染累计值。
- **方案**：先做 shape/device/dtype 合法性检查，再做阈值快捷分支；同时保护全局均值和 token 级除法。不可计算时明确不缓存，且不把 NaN/inf 写入统计。守卫应同时放在未被替换的 `can_cache` 前置检查和 `similarity` 内部。
- **兼容性**：不改变 `similarity()` 签名和既有哨兵值。sglang 会类级替换该方法，其 parallelized 分支不会自动获得 cache-dit 的修复，必须做 downstream 同步。

### R08｜SVD-Cache 零首锚导致冻结基退化

- 位置：`cache-dit/src/cache_dit/caching/cache_contexts/calibrators/svd.py:156-215`、`:294-339`。
- 事实：零张量使 `rank=1`、singular value 为 0；代码用 `tiny` 防止 `1/sigma` 为 NaN，但 `(coeff/sigma)*sigma` 仍可先溢出为 inf。EMA 分支假设输入有限，没有末端 finite 检查。
- 探针：`update(zeros) -> update(5s) -> approximate()` 得到含 NaN 的预测；同一状态下直接调用现有 `_fallback()` 也得到 NaN，因此不能只增加“回退到 anchor”的分支。
- **方案**：拟合时记录内部 `degenerate` 标志；退化时绕过 `coeff/sigma` 分裂，使用零 principal、完整锚作为 residual、零 coefficient，保证 EMA/Taylor 与现有 fallback 的中间量都有限。非退化路径不删除 `tiny`、不全局改写公式；两条 predictor 的最终输出再增加有限性保护。
- **兼容性**：配置键和预测器语义不变；只改变原本产生非有限结果的退化输入。

### R09｜DMD 静默回退、reset 与校验边界

- 位置：`cache-dit/src/cache_dit/caching/cache_contexts/calibrators/dmd.py:111`、`:154-171`、`:383-398`；配置还在 `cache-dit/src/cache_dit/caching/cache_contexts/calibrators/__init__.py:164-232`。
- 事实：非法 `svd_precision` 触发 assert，但被 `except Exception` 捕获；fit 返回 None 后直接复用最新快照，无 warning、计数或 stats。CLI 已做 choices 校验，未校验入口是 Python API 与 YAML；`python -O` 还会剥离 assert 并落入默认 `medium` 分支。
- 探针：`svd_precision="typo"` 得到 `fit=None`、`plain_reuse=True`。`DMDCalibratorConfig().reset(dmd_rank=8)` 的 `to_kwargs()` 含 `history/ridge/svd_precision=None`，`strify()` 抛 `TypeError`。
- **方案**：默认 config 构造时早校验 `dmd_history/dmd_rank/dmd_ridge/dmd_svd_precision`；enable/refresh 则在 `_modify_context_params` 合并完成之后或 calibrator 工厂入口校验，None 表示“未设置、沿用旧值”，不能在合并前拒绝。`strify()` 需容忍部分 reset 的 None。数值回退只捕获预期的线性代数异常，并显式传播 `torch.OutOfMemoryError`；内部记录 fit 失败和 fallback 次数，至少首次 warning。
- **兼容性**：不新增 YAML 键；合法配置的预测公式和部分 reset 语义不变。OOM 不再被误报为普通算法退化。

### R10｜Pattern 4/5 encoder hidden-states 分支写错缓存对象

- 位置：`cache-dit/src/cache_dit/caching/cache_blocks/pattern_3_4_5.py:173-186`；对照 `cache-dit/src/cache_dit/caching/cache_blocks/pattern_base.py:340-349`。
- 事实：非 residual 分支把 `new_encoder_hidden_states_residual` 写入 `_Bn_hidden_states`，而 base pattern 写的是实际 encoder hidden states。触发面是能产出 encoder states 的 Pattern 4/5、开启 encoder calibrator 且 `calibrator_cache_type="hidden_states"`；Pattern 3 没有该 encoder 产出。
- **方案**：与 base pattern 对齐，非 residual 分支保存 `new_encoder_hidden_states`；分别测试 residual 与 hidden_states 两种 calibrator cache type。
- **兼容性**：不改 ForwardPattern 或公开 buffer 名，只修正错误配置分支。

### R11｜`refresh_context` 非事务式且 current context 可能陈旧

- 位置：`cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:845-883`；`cache-dit/src/cache_dit/caching/cache_contexts/cache_manager.py:506-559`。
- 范围：`maybe_refresh_context` 只对 persistent manager 生效，非 persistent 路径直接 warning 并返回。
- 失败链：deepcopy 在删除前，本身安全；真正失败点是删除后的 `_modify_context_params` 类型 assert，以及 `reset_context -> new_context -> CachedContext.__post_init__/Calibrator` 构造。失败后旧 context 和 buffers 已消失，下一次 persistent `set_context` 可能因创建参数不足抛 `ValueError`，而 block 层只捕获 `ContextNotExistError`。
- 成功链：`remove_context` 和 `reset_context` 都不更新 `_current_context`。复审探针确认，成功 refresh 后立即 `get_context()` 仍可能是旧对象并返回旧阈值，直到下一次 `set_context` 才切换。
- **方案**：先完成 deepcopy、校验和新 kwargs 构造，成功后再原子替换，并显式把新 context 设为 current；失败时用 `old_init_kwargs` 回滚重建。保持 `DBCacheConfig().reset(部分字段)` 的增量合并语义，不能通过允许 `update()` 写 None 来“清空”字段。
- **兼容性**：`refresh_context` 的两种调用形态都不变；下游传入自定义 adapter 子类的行为也不应被类型收窄打断。

## 5. 次级发现与维护债务

| ID | 级别 | 证据 | 发现与位置 | 建议 |
|---|---|---|---|---|
| R12 | P1 | 静态可证 | 重复 enable 在 `cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:104-109` 静默返回；`BlockAdapter.is_cached` 的 BlockAdapter 分支 `cache-dit/src/cache_dit/caching/block_adapters/block_adapters.py:639-644` 与 list 分支 `:650-652` 都只看第 0 个 transformer | 两半分别修测：重复 enable 明确 warning 并指向 `refresh_context`；多 transformer 使用 `all()`，但 `all()` 不能替代配置更新提示 |
| R13 | P0 | CPU 复现 | `disable_cache(pipe)` 在 `cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:818-834` 只遍历规范命名 transformer；ShapE 用 `pipe.prior`（`cache-dit/src/cache_dit/caching/block_adapters/model_adapters/shape_e.py:12-18`），MAGI-2 缓存内层 stack（`cache-dit/src/cache_dit/caching/block_adapters/model_adapters/magi2.py:59-64`）。探针初次 `cached_steps=[1]`，释放再 enable 后 `[]`，内层仍保留 patched 状态 | enable 时记录 adapter 弱引用/私有锚点，disable 优先按它释放并去重；扫描 `_original_forward/_is_cached` 只作兜底。新锚点必须同时释放，`mock_blocks` 也不能因残留标记跳过重建；并行/量化标记一并清理 |
| R14 | P2 | 静态可证 | QwenImageControlNet 分支漏传 `**kwargs`：`cache-dit/src/cache_dit/caching/block_adapters/model_adapters/qwen_image.py:94-106`，使 `skip_post_init=True` 失效。常规 CFG 路径因 adapter 自身 `has_separate_cfg=True` 而不会调用 pipe 探测；直接 `get_adapter(..., skip_post_init=True)` 和 AutoBlockAdapter 的 CFG 兜底仍会执行 post_init/patch | 补齐透传；修复“探测有副作用”和“functor 未应用”的契约不一致。二次 apply 被 `check_patched` 挡住，不应写成必然错误结果 |
| R15 | P1 | CPU/静态可证 | 只校验 `Fn<=N`、`Bn<=N`，未校验 `Fn+Bn<=N`：`cache-dit/src/cache_dit/caching/cache_blocks/pattern_base.py:112-119`、`:386-407`。复审例：N=4/Fn=3/Bn=3 时调用 6 次，顺序 `[0,1,2,1,2,3]` | 先 warning 并记录实际区间，不直接拒绝历史配置；用 call-count 测试区分重叠、空 Mn、正常区间；与 R17 的重叠空栈相互引用 |
| R16 | P2 | 条件性风险 | `cache-dit/src/cache_dit/caching/v1/lowering/functor_base.py:47-50` 在并行化时跳过是刻意保护，避免 forward 重写覆盖 CP/TP planner；缺口是部分模型没有 planner 侧 arm。已有补偿在 `cache-dit/src/cache_dit/distributed/transformers/` 下的 `bria_fibo2.py`、`wan_animate_2.py`、`qwen_image21.py`、`motif_video.py`，其中 WanAnimate2 已会在未 patch 时抛错 | 不新增 `required` 字段，沿用 planner-side arm；触发限定为 cache-dit 自身 `_is_parallelized` 路径，第三方并行不触发。先并行再 enable 的模型按“必需语义/仅布局”分层验证 |
| R17 | P1 | 静态可证，退化幅度待测 | WanVACE 与 HunyuanDiT 的 patched block 仍以 `pop()` 消费跨 block 列表：`cache-dit/src/cache_dit/normalization/passes/wan_vace.py:83-89`、`cache-dit/src/cache_dit/normalization/passes/hunyuan_dit.py:47-57`。WanVACE 在 `Bn>=5` 时确定错配 hint/scale；HunyuanDiT 在 `1<=Bn<=Fn` 时静默错配，`Bn>Fn`（默认即 `Bn>=9`）必然空栈 `IndexError` | 静态触发条件已可定论，只需 tiny/真实模型测退化幅度。改为按层索引读取，参考 `normalization/passes/wan_animate_2.py`、`normalization/passes/qwen_image21.py` 的实现，同时避免修改调用方 list |
| R18 | P1 | 静态可证 | persistent/transformer-only 在 `num_inference_steps=None` 时不自动 refresh：`cache-dit/src/cache_dit/caching/cache_contexts/cache_manager.py:398-420`。第二请求会续接步数、跳过 warmup、累计统计，并复用上一请求 Fn/Bn buffer；设置 `max_cached_steps>=0` 后缓存还会永久失效。文档 `cache-dit/docs/user_guide/CACHE_API.md:205` 已声明必须设置 | 保留“契约提醒”而非无条件 bug，但不能只写 warning：首次 forward 前若仍无步数且未 refresh，给一次性强提示；跨请求 reset/refresh 策略需明确，不能直接报错破坏先 enable 后 refresh 的流程 |
| R19 | P1 | 静态可证 | `ParamsModifier(calibrator_config=...)` 和 deprecated `enable_taylorseer` 都只产出 calibrator 配置，被 `cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:397-425` 的外层 `if "cache_config"` 丢弃 | 将 cache 与 calibrator 合并解耦，两条路径都测试；保留完整 config 作为 replacement 的既有语义 |
| R20 | P2 | CPU 复现 | FoCa `approximate()` 推进内部状态：`cache-dit/src/cache_dit/caching/cache_contexts/calibrators/foca.py:187-205`。探针同一步两次得到 10.0、13.0 | 当前 manager 每步每 name 只调用一次，所以不是现有输出错误；增加内部 step 哨兵或明确 single-call 契约 |
| R21 | P2 | 未验证 | DMD 每窗口构造 float64 快照和 complex128 传播子：`cache-dit/src/cache_dit/caching/cache_contexts/calibrators/dmd.py:154-204` | 显存和耗时需真实模型实测；可按 `16*d*r` 估算常驻 `Phi`，但不能当 benchmark。先记录 `max_memory_allocated`，再决定是否降精度 |
| R22 | P2 | 静态可证 | SoftCache 原地改写 scheduler，`reset_softcache` 和 `clear_contexts` 都不恢复：`cache-dit/src/cache_dit/caching/cache_contexts/softcache_utils.py:118-140`、`cache-dit/src/cache_dit/caching/cache_contexts/cache_manager.py:159-170`、`:548-558` | 标准 pipeline 会重建 timesteps；自定义复用 schedule 仍需测试。若保存原始 schedule，只能快照未被 rewrite 的版本，不能被后续 jump 覆盖；请求结束/disable 恢复并保持 bit-exact |
| R23 | P2 | 静态可证 | `cache-dit/src/cache_dit/caching/cache_blocks/offload_utils.py:12-105` 无仓内和三个 downstream 引用、未导出，却有可变默认 list、meta 恢复、超时后后台任务继续等问题；还直接导入 diffusers 私有 `_is_group_offload_enabled` | 不直接删除；若 deprecated 保留，应避免导入期私有 API 副作用，或修复后补 mock 测试 |
| R24 | P2 | CPU/静态核对 | 注册表是插入序 first-match：`cache-dit/src/cache_dit/caching/block_adapters/block_registers.py:147-158`；顺序契约在 `cache-dit/src/cache_dit/caching/block_adapters/model_adapters/__init__.py:1-24`。最长前缀会改变 `HunyuanDiTPAGPipeline` 的 dispatch，而且还有 `_owned_prefix_for` 和 `has_separate_cfg` 两个匹配器 | 固定 9 组遮蔽链和 snapshot；最长前缀默认不做。若做，必须同步改三处匹配器，A/B 比较 adapter 内容而非工厂对象，并单列 `HunyuanDiTPAG` 的 dispatch 决策，不能删除注册来规避兼容讨论 |
| R25 | P2 | CPU 复现 | `maybe_refresh()` 无参调用在 `cache-dit/src/cache_dit/caching/cache_contexts/cache_manager.py:387-396` 先设 current，再按 `None` 查字典并抛错 | 改用已解析的 `_context`；仓内 `set_context` 显式传参所以主路径未触发，优先级低于公共入口 |
| R26 | P2 | 静态可证 | 多 stack transformer 的统计只取最后一个 stack context：`cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:676-681`；阈值哨兵 `-1/-2` 与 NaN/inf 会进入统计 | 明确“Cache Steps”口径；汇总时过滤不可计算值，不改变默认单 stack 数字 |
| R27 | P2 | 静态可证 | 模型 adapter 在包导入期集中加载：`cache-dit/src/cache_dit/caching/block_adapters/__init__.py:21-100`。非 ImportError/AttributeError 可阻断导入；更现实的是系列模块 ImportError 后注册未执行，前缀静默消失，用户只看到“not officially supported”而不是“requires latest diffusers” | 先记录失败前缀并在 `supported_pipelines()/is_supported` 侧可观测，再谈惰性工厂；保留逐模块 ImportError 粒度，不改变注册顺序和公开函数名 |
| R28 | P1 | 静态核对 | 默认 TaylorSeer 的数值预测路径没有 assert；18 个实际 functor 中 12 个无直接类名引用（另有 1 个 ImportError 占位），但不等于所有 adapter 路径无间接测试 | 默认 TaylorSeer/DMD 与公共生命周期测试优先补齐，不增加逐模型验收矩阵；其余 config 校验与 R09 同步 |
| R29 | P1 | 静态可证 | 公开 `cache_dit.get_adapter(pipe)` 在 `cache-dit/src/cache_dit/caching/cache_interface.py:745-752` 未传 `skip_post_init`，会经 `cache-dit/src/cache_dit/caching/block_adapters/block_adapters.py:114-121`、`:216-233` 执行 `maybe_patchify`，即查询时改写 transformer.forward；与 R14 同源但影响所有相关模型 | 第一阶段明确文档化副作用并补 `skip_post_init` 用法测试；若要改默认纯查询，必须作为行为变更单评，并迁移依赖副作用的仓内测试，不能借鲁棒性修复直接改变公共 API |
| R30 | P1 | 条件性风险 | Wan2.2 MoE 分支在 `cache-dit/src/cache_dit/caching/block_adapters/model_adapters/wan.py:140-167` 用 `pipe.transformer` 一个类名决定 `patch_functor`，却对双 transformer 一起应用；异构组合可能丢 control hint 或对非 VACE 分支套错 functor | 按 transformer 分别决定 functor，或拆两条装配路径；先确认真实 downstream 是否存在异构组合，再补 tiny 契约测试 |
| R31 | P1 | 条件性风险 | `cache-dit/src/cache_dit/caching/cache_blocks/pattern_base.py:367-375` 把任意已初始化分布式进程都视为 parallelized；`cache-dit/src/cache_dit/caching/cache_contexts/cache_manager.py:925-927` 又对默认 group 做 `ReduceOp.AVG`。无关 DDP/gloo 初始化也会进入集合通信，且与 sglang 自定义 group 语义不同 | 以实际参与 cache 的并行配置/专用 group 为准，不用全局进程状态替代；用 2-rank gloo/NCCL 验证后端支持和 group 正确性。SeaCache 复用 `similarity`，风险不只在 SeaCache 自身 |
| R32 | P2 | 静态可证 | 辅助边界：`cache-dit/src/cache_dit/caching/block_adapters/block_adapters.py:446-453` 对空 ModuleList 取 `blocks[0]`；`cache-dit/src/cache_dit/normalization/passes/wan_vace.py:49-90` 的 patched block 与 `:174-181` 的 gradient-checkpointing 四参调用不兼容 | 空栈给出可读错误；缓存+GC 明确拒绝或文档化，不等到运行期 TypeError。扫描式释放若复用 `find_blocks`，需先修这里 |

### 5.1 已排除或降级的初筛结论

| 初筛说法 | 主审结论 |
|---|---|
| `apply_stats` 在 force refresh 后把统计清空 | **不成立。** force-refresh 分支显式保存并恢复 cached steps 和累计计数；探针得到 `cached_steps=[0]`、累计为 1 |
| `ParamsModifier` 用默认值覆盖 pipeline 配置一定是 bug | **降级。** 其 docstring 定义为 replacement config，完整覆盖有既有语义；真正问题是 calibrator-only modifier 被丢弃 |
| persistent context 无步数只是缺一条 warning | **修正。** 文档虽要求设置步数，但实际后果包括跨请求陈旧 buffer、跳过 warmup 和 caps 累计；仍保留“契约提醒”而非无条件状态机 bug |
| `max_accumulated_residual_diff_threshold` 只禁当前步却永久禁用 | **降为文档澄清。** 累计预算单调递增本身合理，应把“当前及后续直到 refresh”写清楚；inf 污染另见 R07 |
| DMD 峰值显存可按公式直接定性 | **仅作风险。** 需要真实形状和设备测量，本次没有性能结论 |
| `offload_utils.py` 无调用可立即删除 | **不采纳。** 三个 downstream 已确认零引用，但仍应先消除私有导入和死代码风险，再决定删除或 deprecated 保留 |
| R14 会在常规 CFG 查询中必然误 patch | **不成立。** 该分支 adapter 自身返回 True，常规 pipe 探测不会执行；直接 get_adapter 和 AutoBlockAdapter 兜底才是可达路径 |
| R16 的并行跳过是遗漏 | **修正。** 跳过用于避免覆盖 planner forward；应补 planner 侧 arm，不新造 `required` 机制 |

### 5.2 复审修订记录

| 初稿断言 | 反证/补充 | 终稿表述 |
|---|---|---|
| R02 只是 wrapper 清理问题，引用计数即可 | 释放后调用抛 `AttributeError`；死 wrapper 仍可执行；vllm-omni 依赖旧槽恢复 | 升 P0；改为实例摘链、死 wrapper 直通和 legacy 兜底 |
| R13 只是 hooks 泄漏 | 同一配置初次 `[1]`，重启用 `[]`；并行/量化标记也漏清 | 升 P0，并要求重启用后真实命中 |
| R05 所有 NONE 都静默开 DBCache | 文档化 `DBCacheConfig(cache_type=NONE)` 明确报错 | 降 P2，限定未文档化 kwarg，并记录行为变更 |
| R06 仅在 warmup=0 时触发 | warmup 被 mask 截断，warmup=8 仍崩；mask 越界尾部无限缓存 | 扩展为冷启动与越界两类，均纳入 R06 |
| R07 主要是 NaN 统计污染 | NaN 不进累计；inf 会进累计；token 级除法也可产生 inf | 精确区分 0/0、0/非零、部分零 token，并补 `can_cache` 前置守卫 |
| R11 会覆盖普通 pipeline 的 refresh 失败 | 非 persistent 路径直接返回，进不到该函数；成功后 current 还可能陈旧 | 限定 persistent，并要求原子替换和切换 current |
| R14 应为 P1 且常规 CFG 必然误 patch | adapter 自身 `has_separate_cfg=True`，pipe 探测不执行 | 降 P2，保留直接 get_adapter 与 AutoBlockAdapter 可达路径 |
| R16 应新增 `required` 字段 | 并行跳过是刻意保护，仓内已有四处 planner-side arm | 改为补齐既有机制，不新增重复抽象 |
| R17 必须等真实模型才能定论 | 执行集与 append/pop 条件可静态推出确定阈值和 IndexError | 静态条件升为可证，只把退化幅度留给真实模型 |
| R24 只需 A/B 后改最长前缀 | 三个匹配器都要改，且已知一处 dispatch 变化 | 默认不做；若做须单列决策并比较 adapter 内容 |
| 行数 19,047、functor 缺口 11 个 | Python 为 19,045 行；实际 functor 缺口为 12 个 | 全文统一修正，并说明计数口径 |

## 6. 后续维护方案

### 阶段 A：已复现正确性与生命周期

目标：只修已复现或已有完整静态调用证的问题，不做结构移动。

1. 修 R01-R04、R06-R11、R13：YAML 类型、call patch 所有权、早退一致性、返回值、static mask、similarity、SVD、DMD、Pattern encoder buffer、refresh 原子性、真实目标释放。
2. 每项先加入能在旧实现上失败的 CPU tiny 测试；禁止只测“不抛异常”，还要断言实际 block 调用数、缓存命中、有限性和恢复后的函数身份。
3. 不改模型 adapter 文件，不改注册顺序，不改变任何默认阈值或 calibrator 公式。
4. `create_context`/释放逻辑改动必须把 vllm-omni fork wrapper 的可释放性作为前置 A/B，而不是留到长期重构。

**退出条件**：第 8 节观察值对应期望全部通过；同类双实例全部释放后 `__call__ is original_call` 且再次调用不抛；partial release 和非规范释放后重新 enable 都成功，且正对照 `cached_steps > 0`；现有相关 CPU 测试无回归。

### 阶段 B：公共不变量、诊断与优先测试

1. 配置校验放在 ParamsModifier 合并之后或 calibrator 工厂入口；保留 `DBCacheConfig.reset()` 空字段语义，不让 None 自动变成非法或默认值。
2. 修 R12、R15、R18、R19、R28、R29：重复 enable、Fn+Bn 诊断、persistent 前提、calibrator-only modifier、默认路径测试、get_adapter 副作用的文档与契约收敛。
3. R17 先做 tiny 复现再修；R30 先确认异构双 transformer 是否可达；R31 用 2-rank 验证 group 和后端，再决定实现。
4. 对非法配置采用“早失败、可定位”；对数值退化采用“安全完整计算 + 有限 warning/内部计数”；禁止把 OOM、拼写错误和普通数值退化混为同一静默路径。
5. 指标只增加内部计数或 debug 日志，不改变 `summary()` 返回类型和现有字段含义。

### 阶段 C：降低跨模型维护面

1. **先表驱动测试，再表驱动实现。** 对所有注册前缀统一断言 dispatch、pattern/block/probe、kwargs 透传、`skip_post_init` 无副作用、enable/disable 往返恢复；functor 二次 apply 幂等和注册顺序 snapshot 属于特征化测试，不要求旧实现失败。
2. **注册表：** 固定 9 组遮蔽链和 `supported_pipelines()` snapshot。若评估最长前缀，必须同步 `_match_adapter`、`_owned_prefix_for`、`has_separate_cfg` 三处匹配器，A/B 比较 adapter 内容而非工厂身份，并单列 `HunyuanDiTPAG` 的 dispatch 变更。
3. **adapter：** 内部声明表可降低重复，但必须保留现有模块级 `*_adapter` 名、调用形态、81 条前缀顺序和逐模块 ImportError 粒度。先迁同构 thin adapter，再处理复杂模型。
4. **functor：** 抽取 `_is_patched`、层索引注入等公共 mixin，但区分 cache 的 `_original_forward` 与 accelerate 的 `_old_forward`。`disable_cache` 后 `_is_patched` 有意保留，`unapply` 不能顺手清它，否则重新 enable 会二次 `_apply`。
5. **并行补偿：** R16 沿用既有 planner-side arm，不新增 `required`；若做 block 执行路径或 mixin 收敛，需对 vllm-omni fork 的 `create_context`、`apply_cache`、四个 `call_*_blocks`、`collect_unified_blocks` 做 A/B。
6. **R27：** 先让失败注册可观测，再考虑惰性工厂；不得改变公开函数名和注册顺序。

### 阶段 D：条件性风险与债务收口

- R05：恢复 NONE 早退，记录 `DBCacheConfig(cache_type=NONE)` 从报错变 no-op 的兼容影响；类型收紧另评。
- R14：补 kwargs 透传和 AutoBlockAdapter 探测契约。
- R20：FoCa 同步幂等；R21：实测 DMD 显存/延迟；R22：验证 SoftCache schedule 快照与恢复。
- R23：决定 offload_utils 修复或 deprecated 保留；R25：修 `maybe_refresh()` 无参路径；R26：明确统计口径。
- R32：修空 ModuleList 和缓存+GC 的显式诊断；扫描式释放若复用 `find_blocks`，先修空栈问题。

### 6.1 每项建议的兼容检查

| 建议 | 签名 | 配置键/默认值 | 导入路径/类名 | 用户代码 |
|---|---|---|---|---|
| YAML 类型归一化 | 不变 | 不变 | 不变 | 不需要修改 |
| patch 所有权与死 wrapper 直通 | 不变 | 不变 | 保留旧类属性和 legacy 恢复 | 不需要修改 |
| raw transformer 返回原对象 | 不变 | 不变 | 不变 | 按新文档示例使用 |
| NONE 早退与类型诊断 | 不变 | 行为从“忽略 kwarg”变 no-op，需单评 | 不变 | 不需要修改 |
| 配置与 mask 防御 | 不变 | 不变 | 不变 | 不需要修改 |
| SVD/DMD/FoCa 加固 | 不变 | 合法值、公式和部分 reset 语义不变 | 不变 | 不需要修改 |
| 真实目标释放 | 不变 | 不变 | 新私有锚点必须一并释放 | 不需要修改 |
| 注册表/adapter 收敛 | 旧函数薄包装保留 | 不变 | 第一阶段不移动 | 不需要修改 |
| planner-side arm / functor mixin | 不新增必填抽象 | 不变 | 不改公开类名 | 默认行为不变 |
| `unapply`（若引入） | 可选，默认 no-op | 不新增必填项 | 不变 | 默认行为不变，不能清 `_is_patched` |
| get_adapter 副作用收敛 | 默认行为变更需单评 | 不变 | 不变 | 文档化优先，不要求用户立即改代码 |

## 7. 测试与验收方案

### 7.1 红测试：旧实现必须失败

建议新建 `tests/api/test_cache_lifecycle.py`、`tests/api/test_cache_boundaries.py`，并扩充现有 `test_load_configs.py`、`test_taylorseers.py`、`test_dmd_svd_precision.py`。命令沿用第 8 节的 CPU/offline 环境，不依赖真实权重。

| 主题 | 关键断言 |
|---|---|
| loader round-trip | 用自定义 adapter 执行 `enable_cache(adapter, **load_configs(yaml))`；`cache_type` 为枚举，`ContextManager` 同形入参可接受 |
| 同类双实例生命周期 | A/B 任意顺序 disable；只释放一个时活动 wrapper 仍为 1；全部释放后 call 恢复且再次调用不抛；活动实例 context 不互相重建 |
| partial release 与重入 | 同一 adapter `enable -> disable(transformer) -> enable` 不抛；正对照 `cached_steps > 0` |
| 非规范目标释放 | 嵌套 inner/prior 在 disable 后无 `_is_cached/_original_forward`；重新 enable 后 `cached_steps > 0`；并行/量化标记也清理 |
| 返回值 | pipeline、单 transformer、BlockAdapter、多 transformer 四类类型稳定；raw transformer 返回对象 `is` 输入 |
| NONE 与未知类型 | `cache_type=NONE` 不调用装配；字符串/拼错值有 warning；`DBCacheConfig(cache_type=NONE)` 的行为变更被单测记录 |
| static mask | `mask[0]=0` 在 warmup=0/8 下都安全冷启动；`mask=[1,0,1]` 跑 7 步时，第 3 步以后不得无条件缓存 |
| similarity | 不同 shape 在所有阈值下安全；0/0 不产生 NaN；0/非零与部分零 token 不产生 inf；累计值不被污染 |
| SVD | 零首锚→非零锚输出有限；`_split` 的 principal、EMA/Taylor 和 `_fallback()` 全部有限 |
| DMD | 非法 precision 在 Python API/YAML 配置边界报错；部分 reset 可用或给出明确 ValueError；OOM 不被吞；`strify()` 容忍 None |
| Pattern 4/5 | residual 与 hidden_states 两条 encoder 路径均保存正确对象 |
| refresh 原子性与 current | 错误配置失败后旧 context 仍可用；成功后立即 `get_context()` 返回新对象和新阈值；部分字段 reset 仍保留旧阈值 |
| 重复 enable / modifier | 新配置不再静默丢弃；calibrator-only 和 deprecated calibrator kwargs 均生效 |
| get_adapter 副作用 | `skip_post_init=True` 的查询路径不改变 forward；若默认行为暂不改变，必须有文档和特征化测试；默认纯查询变更另评 |
| Fn/Bn 重叠 | N=4/Fn=3/Bn=3 时调用次数为 4，不是 6；R17 的 pop 条件另行验证 |
| persistent 无步数 | 第二请求不得续接旧步数/旧 buffer，或至少有强提示；caps 不跨请求意外累积 |
| FoCa / maybe_refresh | 同一步两次 `approximate()` 幂等；`maybe_refresh()` 使用 current context，不按 None 查表 |
| Wan2.2 / CP group | 异构双 transformer 各自获得正确 functor；cache 只使用指定并行 group，2-rank gloo/NCCL 均验证 |
| SoftCache / 辅助边界 | disable 或请求结束后 schedule 恢复；空 ModuleList 与缓存+GC 给出明确错误 |

### 7.2 特征化/回归锁：不要求旧实现失败

- 注册表 81 条前缀的顺序、9 组遮蔽链和 `supported_pipelines()` snapshot。
- functor 二次 apply 幂等、`_is_patched` 保留语义、cache `_original_forward` 与 accelerate `_old_forward` 的区分。
- force-refresh 统计保持、`DBCacheConfig.reset(部分字段)` 后旧阈值仍保留。
- 延迟 auto 路径已有的释放恢复测试继续保留，同步路径补齐同等覆盖。

### 7.3 需要真实模型或多卡的验证，不在本次下结论

1. WanVACE/HunyuanDiT 错配后的画面退化幅度，以及 R17 与 R15 重叠组合的现实入口。
2. “先 CP/TP 并行、后 enable”对依赖 functor 的模型是否存在静默错配。
3. DMD 在真实 FLUX 等形状下的峰值显存、拟合耗时和 OOM 行为。
4. SoftCache 在不调用 `set_timesteps()` 的自定义请求循环中的 schedule 复用。
5. SeaCache 在 CP token 不均分、Gloo 与半精度组合下的 collective 一致性；R31 的默认 group 问题需单独验证。
6. group/layerwise offload 与 functor `_old_forward`、SoftCache probe、compile 的交叉行为。
7. 同一 transformer 的并发 forward 或“推理中 disable”：`cache-dit/src/cache_dit/caching/cache_adapters/cache_adapter.py:549-564` 每步临时替换共享 ModuleList，manager 又只有单一 current context；应明确串行契约或验证 per-transformer 锁方案。
8. sglang 的 `patched_similarity` 是独立实现，cache-dit 的 R07 修复不会自动传播到其 parallelized 分支，需要 downstream 同步和 A/B。

这些项目应逐项建立最小复现，不将“静态可能”写成“不支持”或“已损坏”。

## 8. 本次验证记录

### 8.1 CPU 探针

```bash
env CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH=/workspace/dev/vipshop/cache-dit/src \
  /workspace/dev/miniconda3/envs/cdit/bin/python \
  /workspace/dev/vipshop/cache-dit/.tmp/research/caching_robustness_probes.py
```

环境：`/workspace/dev/miniconda3/envs/cdit/bin/python`，Python 3.12，`torch 2.15.0+cu132`；完整探针约 9 秒，退出码 0。关键观察值：

```text
yaml_cache_type: type=str, manager=ValueError: Unsupported cache_type: DBCache.
static_mask_bounds.warmup_0: can_cache=True, apply_cache=AssertionError
static_mask_bounds.warmup_8: can_cache=True, apply_cache=AssertionError
static_mask_bounds.mask_101_seven_steps: [False, True, False, True, True, True, True]
threshold_precedes_shape_check: different_shapes_similar_at_threshold_1=True
similarity_nonfinite.zero_zero: diff=nan, accumulated=0.0
similarity_nonfinite.zero_one: diff=inf, accumulated=inf
similarity_nonfinite.partial_zero_token: diff=inf, accumulated=inf
svd_zero_then_nonzero: has_nan=True
svd_current_fallback_has_nan: True
dmd_invalid_precision: fit=None, plain_reuse=True
foca_reentry: first=10.0, second_same_step=13.0
force_refresh_stats: cached_steps=[0], accumulated_cached_steps=1
multi_instance_release: restored_after_both_disabled=False
multi_instance_release.call_after_both_disabled: AttributeError
reenable_after_transformer_release: TypeError
transformer_only_return: return_type=list
cache_type_none: cached_adapter_apply_calls=1
noncanonical_release: initial_cached_steps=[1], reenable_cached_steps=[]
noncanonical_release.inner_still_cached=True, inner_forward_patched=True
maybe_refresh_default: ContextNotExistError
```

DMD reset 的独立诊断：

```bash
env CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH=/workspace/dev/vipshop/cache-dit/src \
  /workspace/dev/miniconda3/envs/cdit/bin/python -c \
  "import cache_dit; c=cache_dit.DMDCalibratorConfig().reset(dmd_rank=8); print(c.to_kwargs()); print(c.strify())"
```

观察：`to_kwargs()` 含 `history/ridge/svd_precision=None`，`strify()` 抛 `TypeError: 'NoneType' object is not subscriptable`。

资产：`cache-dit/.tmp/research/caching_robustness_probes.py` 与 `cache-dit/.tmp/research/caching_robustness_probes.log`。

### 8.2 探针的修复后期望

| 探针 | 修复后期望 |
|---|---|
| YAML `cache_type` | 为 `CacheType` 枚举，`ContextManager` 接受 |
| static 冷启动 | 首步完整计算一次，不抛异常；后续才允许缓存 |
| static 越界尾部 | 不得无条件缓存，需动态判定或完整计算并告警 |
| 不同 shape 的 threshold=1 | 不判相似，安全回退完整计算 |
| similarity 非有限输入 | 不产生 NaN/inf，累计值不被污染，不可计算原因可诊断 |
| SVD 零首锚→非零 | 预测、`_split` 和 `_fallback()` 全有限 |
| DMD 非法精度/reset | 非法值在配置边界明确报错；部分 reset 合法可用，OOM 不吞 |
| 双实例释放 | 只释放一个时活动 wrapper 数为 1；全部释放后 `__call__ is original_call` 且再次调用成功 |
| partial release 重启用 | 不抛 TypeError，正对照 `cached_steps > 0` |
| 非规范释放重启用 | 真实目标状态清干净，重新 enable 后 `cached_steps > 0` |
| transformer-only 返回值 | 返回对象 `is` 原输入 transformer |
| `cache_type=NONE` | `CachedAdapter.apply` 调用次数为 0，原对象返回 |
| FoCa 同一步重入 | 两次 `approximate()` 结果相同 |
| force refresh 统计 | 继续保持 `cached_steps=[0]`、累计为 1 |
| `maybe_refresh()` 无参 | 使用 current context，不再按 None 查表 |

### 8.3 现有相关回归

```bash
cd /workspace/dev/vipshop/cache-dit/.tmp/research
env CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH=/workspace/dev/vipshop/cache-dit/src \
  /workspace/dev/miniconda3/envs/cdit/bin/python -m pytest -q \
  /workspace/dev/vipshop/cache-dit/tests/api/test_load_configs.py \
  /workspace/dev/vipshop/cache-dit/tests/api/test_svd_calibrator.py \
  /workspace/dev/vipshop/cache-dit/tests/api/test_refresh_context.py

env CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH=/workspace/dev/vipshop/cache-dit/src \
  /workspace/dev/miniconda3/envs/cdit/bin/python -m pytest -q \
  /workspace/dev/vipshop/cache-dit/tests/api/test_auto_block_adapter.py \
  /workspace/dev/vipshop/cache-dit/tests/api/test_multi_transformer_is_cached.py
```

- 第一批：**53 passed，17 warnings，19.46 秒，退出码 0**；日志 `cache-dit/.tmp/research/caching_targeted_pytest.log`。
- 第二批：**65 passed，1 skipped，17 warnings，9.40 秒，退出码 0**；日志 `cache-dit/.tmp/research/caching_lifecycle_pytest.log`。
- 合计 **118 passed、1 skipped**。这些测试只覆盖其实际文件范围，不代表所有 caching 路径已验证；警告来自现有依赖弃用提示。
- 注册表与 functor 覆盖核对：`cache-dit/.tmp/research/caching_inventory_checks.log`，包含 81 前缀、19 个 functor 类名（含 1 个占位）及 13 个无直接引用类名（含占位），以及 `HunyuanDiTPAG` 的 dispatch 差异。

`git status --short` 与 `git diff --stat` 均为空；本次没有 commit、push，也没有修改 `src/`、`tests/`、`docs/` 或 `examples/`。

## 9. 文件清单（覆盖凭证）

以下路径均相对 `cache-dit/src/cache_dit/caching/`：

- 根目录（6）：`__init__.py`、`cache_interface.py`、`cache_types.py`、`forward_pattern.py`、`load_configs.py`、`params_modifier.py`。
- `cache_blocks/`（6）：`__init__.py`、`offload_utils.py`、`pattern_0_1_2.py`、`pattern_3_4_5.py`、`pattern_base.py`、`pattern_utils.py`。
- `cache_contexts/`（7）：`__init__.py`、`cache_config.py`、`cache_context.py`、`cache_manager.py`、`context_manager.py`、`seacache_uitls.py`、`softcache_utils.py`。
- `cache_contexts/calibrators/`（10）：`__init__.py`、`base.py`、`bezicast.py`、`brace.py`、`dmd.py`、`foca.py`、`hicache.py`、`residual_motion.py`、`svd.py`、`taylorseer.py`。
- `cache_adapters/`（3）：`__init__.py`、`auto_cache_adapter.py`、`cache_adapter.py`。
- `block_adapters/`（5）：`__init__.py`、`auto_block_adapters.py`、`auto_probe.py`、`block_adapters.py`、`block_registers.py`。
- `block_adapters/model_adapters/`（53）：`__init__.py`、`common.py`，以及 `allegro`、`amused`、`anyflow`、`auraflow`、`bria`、`chroma`、`chronoedit`、`cogvideox`、`cogview`、`consisid`、`cosmos`、`dit`、`easyanimate`、`echo`、`ernie_image`、`flux`、`glm_image`、`helios`、`hidream`、`hunyuan`、`ideogram4`、`joy_image`、`kandinsky`、`krea2`、`lingbot_video`、`longcat`、`ltx`、`lumina`、`magi2`、`ming_image`、`minimax_h3`、`mochi`、`moss_image`、`motif_video`、`mova`、`nomas`、`nucleus_moe`、`omnigen`、`ovis_image`、`pixart`、`prx`、`qwen_image`、`sana`、`sd3`、`shape_e`、`skyreelsv2`、`stable_audio`、`visualcloze`、`wan`、`zimage` 对应的 `.py`。
- `normalization/passes/`（20）：`__init__.py`、`_legacy.py`、`bria_fibo.py`、`bria_fibo2.py`、`chroma.py`、`cosmos3.py`、`dit.py`、`ernie_image.py`、`flux.py`、`glm_image.py`、`hidream.py`、`hunyuan_dit.py`、`ltx2.py`、`motif_video.py`、`qwen_image21.py`、`qwen_image_controlnet.py`、`sana_wm_refiner.py`、`wan_animate_2.py`、`wan_vace.py`、`zimage_controlnet.py`。
- `caching/v1/lowering/`（2）：`__init__.py`、`functor_base.py`（旧 v1 functor 兼容 wrapper）。

## 10. 未解决项

- 未执行真实模型、CP/TP、compile、offload 的交叉矩阵，因此相关条目保留为条件性风险；R17 的静态触发条件已可定论，但退化幅度未测。
- 未测 DMD 实际显存和延迟，未给性能结论；未测 Gloo `ReduceOp.AVG` 的具体报错和 R30 异构组合是否存在于真实 pipeline。
- 未修改实现，故本文所有“修复后应通过”的断言是后续验收标准，不是已完成的修复声明。
- 并发 forward、推理中 disable、sglang 独立 `patched_similarity` 的同步，需要单独设计验证，不能默认 cache-dit 单侧修复已经覆盖。
- 最长前缀 dispatch、声明式 adapter 表、惰性注册属于后续结构性方案，需先完成 downstream dispatch 与兼容 A/B，不应与第一阶段正确性修复混在同一批变更中。

## 11. 复核与状态记录

> 本节是阶段 A 修复后的回写。§1–§10 的基线正文保持 `3e0e9abc` 当时的审查结论原样不动；下表的“fixed”只表示在所列提交与证据下复核通过，使用前仍须对照当前 HEAD。
> §8 命令里的绝对路径与解释器路径是当时机器上的记录；复跑探针请用 `SKILL.md` §8 里从 `$ROOT` 推导的写法。
> 复核 HEAD：`d13e5c50`（分支 `fix/caching-phase-a-robustness`，基于 `3e0e9abc`）；日期：2026-12-11；PR #1508，关联 issue #1507。

### 11.1 提交

| 提交 | 标题 | 对应条目 |
|---|---|---|
| `d393a8e9` | fix(caching): make the enable/disable/refresh lifecycle instance-safe | R01、R02、R03、R04、R11、R13 |
| `0dadb2c6` | fix(caching): guard static-mask, similarity and calibrator numeric edges | R06、R07、R08、R09、R10 |
| `cc13d850` | fix(caching): keep re-wired blocks on the contexts the pipeline wrapper enters | R03、R13（新 adapter 重入） |
| `5110eaf4` | fix(caching): wire re-enabled transformers onto the contexts a cached pipeline keeps | R03、R13（下游 fork 重入、块组结构校验） |
| `416e3ab2` | docs(skills): add the caching stability baseline and probe script | 基线审查记录、探针脚本、本节 |
| `d13e5c50` | fix(caching): refuse a partially reset calibrator config for every calibrator | R09（部分 reset 扩到全部 calibrator） |

### 11.2 按 R ID 的状态

| ID | 状态 | 提交 | 复核结论 |
|---|---|---|---|
| R01 | fixed | `d393a8e9` | loader 用 `CacheType.type()` 归一化 `cache_type`，不支持的值带原始输入报错；`load_configs → enable_cache`（sglang 组合）正对照命中 `[1, 2, 3]`。 |
| R02 | fixed | `d393a8e9` | per-call wrapper 归安装它的实例所有：已释放的 wrapper 直通并从链上摘除，类级标记在最后一个 wrapper 释放后清除，延迟 auto wrapper 同样识别，legacy `_original_call` 兜底带门禁。同类双实例任意顺序释放后 `__call__ is original_call`。 |
| R03 | fixed | `d393a8e9` `cc13d850` `5110eaf4` | 就绪判定改为 `_is_fully_cached` / `_usable_context_manager`；partial 重入只重新接线已释放的 transformer，重绑 SeaCache / Residual Motion / SoftCache provider，沿用首次配置并让 summary 如实报告。单测通过、真实模型仍失效的缺口在 e2e 中补上：context 名字取自 block 列表的 `id()`，`enable_cache(pipe)` 每次新建 adapter，经新 adapter 重入必须沿用 pipeline 保留的名字（`_adopt_context_names`）；下游 `create_context` 重写在“已缓存”时返回 pipeline 的路径由 `cachify` 记录并复用安装时进入的 contexts。块组集合或顺序不同的 adapter 被拒绝。 |
| R04 | fixed | `d393a8e9` | `enable_cache(transformer)` 返回原对象；`CACHE_API.md` 示例改为 `transformer = enable_cache(pipe.transformer, ...)`。 |
| R05 | open | — | 阶段 A 范围外；探针 `cache_type_none` 观察值不变。 |
| R06 | fixed | `0dadb2c6` | static mask 在本 CFG 分支尚无 Bn 值时完整计算一次并一次性告警；步索引越过 mask 末尾回落动态判定并告警；`clear_buffers` 复位已存标记。static 分支仍绕过 `max_cached_steps` / `max_continuous_cached_steps` 两个上限，基线未把这一点收录为独立条目，本次未改。 |
| R07 | fixed | `0dadb2c6` | shape/device 比较先于“永远命中”短路；参考为零分三态；非有限 diff 不进统计；`can_cache` 在 shape/device 不一致时不调用被替换的 `similarity`，对 sglang 的真实类级补丁已验证。sglang 并行分支的独立实现不自动获得修复。 |
| R08 | fixed | `0dadb2c6` | 拟合时记录退化基，唯一的 `1 / sigma` 溢出点加守卫；退化时精确复用锚，EMA / Taylor / `_fallback()` 的中间量全部有限。 |
| R09 | fixed | `0dadb2c6` | `DMDState`、`DMDCalibrator`、`DMDCalibratorConfig`（YAML 同路）与 `enable_cache` 入口校验 DMD 参数；拟合中的 OOM 抛出；拟合失败与非有限预测各告警一次；部分 reset 的 calibrator 配置在 `enable_cache` 入口被拒，`d13e5c50` 起覆盖全部 8 个 calibrator（只看两个开关，文案带类名与未设置的开关）；`strify()` 把 None 打成 `?`。残留边界见 §11.4。 |
| R10 | fixed | `0dadb2c6` | Pattern 4/5 的非 residual 分支保存 encoder hidden states。 |
| R11 | fixed | `d393a8e9` | `refresh_context` 先构造成功再替换，失败时旧 context 原样保留；替换以原名登记并同步 current context；隐式 refresh 不回退。 |
| R12 | open | — | 重复 enable 现为 no-op 且不改变配置，但“明确提示并指向 `refresh_context`”与 `is_cached` 改用 `all()` 未做。 |
| R13 | fixed | `d393a8e9` `cc13d850` `5110eaf4` | `disable_cache(pipe)` 经 `_cache_dit_cached_transformers` 锚点到达规范枚举漏掉的 transformer，五趟释放结束后再删锚点；释放再 enable 后 `cached_steps == [1]`。 |
| R14–R32 | open | — | 阶段 A 范围外，未复核、未修。R18（persistent 无步数）与 R15（`Fn+Bn` 重叠）建议优先。 |

### 11.3 登记的行为变化

多为从“静默失效 / 深层崩溃”变为显式行为。公共接口、深路径导入、既有私有属性、默认阈值与 `reset()` 空字段语义未变，接口只有新增、没有删改；新增项列在表末。

| 条目 | 从 | 到 |
|---|---|---|
| R07 `-2.0` 哨兵 | 仅 shape 不匹配，由 `similarity` 记录 | shape 或 device 不匹配，且先于 `threshold >= 1.0` 判定；非 SeaCache 路径改由 `can_cache` 的前置守卫记录，被替换的 `similarity` 不再收到这类调用 |
| R07 零参考 | 0/0 记 NaN 并判不相似；0/非零记 inf 并污染累计 | 逐比特相同的全零判相似并记 `0.0`；参考为零但有变化则不缓存且不记统计 |
| R07 非有限 diff | 进入 `residual_diffs` 与累计 | 丢弃；summary 的残差百分位样本数随之变化 |
| R07 SeaCache | 经原 `similarity` 回答阈值哨兵 | SeaCache 入口自己回答 `-0.0` / `-1.0` |
| R06 static mask | 首步无 Bn 值时断言崩溃；越界尾部无条件缓存 | 完整计算一次并告警；回落动态判定并告警 |
| R08 SVD | 退化基产生 NaN 预测 | 精确复用锚；推理中途退化的从该步起复用锚 |
| R09 DMD 参数 | 非法 precision 被吞、静默复用快照 | `DMDState`、`DMDCalibrator`、`DMDCalibratorConfig`（YAML 同路）与 `enable_cache` 入口 `ValueError` |
| R09 DMD 拟合 | OOM 与普通异常同样静默降级 | OOM 抛出；其余失败首次告警 |
| R09 部分 reset | 只有 DMD 在 `enable_cache` 入口被拒；其余 calibrator 静默不建 calibrator、按纯 DBCache 跑却仍打 calibrator 标签，或在日志行抛 `TypeError` | 全部 calibrator 都在安装任何 hook 之前被拒，`ValueError` 带类名与未设置的开关；作为 `refresh_context` 增量与 `ParamsModifier` 片段（合并进已有的 calibrator 配置）仍合法 |
| R09 废弃 kwargs | `enable_cache(..., enable_taylorseer=True)` 缺省的开关留 `None` | 缺省或显式 `None` 都表示关闭；输出不变 |
| R09 配置文件显式 null | `enable_encoder_taylorseer:` 空值被静默当作关闭 | 在 `enable_cache` 被拒（DMD 自 `0dadb2c6` 起已如此） |
| R10 Pattern 4/5 | `calibrator_cache_type="hidden_states"` 时存的是残差 | 存实际 encoder hidden states |
| R04 返回值 | transformer-only 返回 `[transformer]` | 返回该 transformer；attention backend、NPU、parallelism 分支随之由崩溃变正常（NPU 未验证） |
| R02/R03 生命周期 | 同类多实例全部释放后调用抛 `AttributeError`；重复 enable 静默 | 正常调用；重复 enable 为 no-op；partial 重入沿用首次配置并告警 |
| R03/R13 重新 enable | `disable_cache(transformer)` 后经新 adapter 重入，缓存每步静默跳过 | 正常命中 |
| R03 块组不一致 | 静默失效或深层 `IndexError` | 带解释的 `ValueError`（提示先 `disable_cache(pipe)`） |
| R03 下游 fork 重入 | 用本次调用的配置接线、名字对不上 | 沿用安装时的 contexts 与首次配置，重绑 provider，persistent manager 重建 contexts，并告警 |
| R11 refresh | 失败后 context 丢失；成功后 current 仍是旧对象 | 失败保留旧 context；成功后 `get_context()` 立即返回新对象 |
| R01 YAML | `dbcache` 等别名在 loader 处被拒；合法的 `DBCache` 字符串通过 loader，到 `ContextManager` 才以 `Unsupported cache_type: DBCache.` 失败 | 别名归一化为 `CacheType.DBCache`；loader 对不支持的值报错并带原始输入 |
| R01 调用方 dict | `load_cache_options_from_dict` 只读传入的 dict | 归一化后把 `cache_type` 枚举写回传入的 dict，原地修改 |
| 新增接口 | — | `CachedAdapter.settle_call_chain`；`CachedAdapter.apply_params_hooks` 多一个 keyword-only 形参 `set_pipe_kwargs`（默认 `True`，重写该方法的下游子类要接受它）；`CachedContext` 及 manager 上的 `has_stored_Bn_value`、`is_step_covered_by_mask`、`mark_Bn_value_stored`；`calibrators.validate_calibrator_config` 与 `calibrators.base.PARTIAL_RESET_HINT_TEMPLATE`（带 `{config}` 占位，使用时必须 `.format(config=类名)`） |
| 新增私有状态 | — | `pipe._cache_dit_kept_contexts`（安装时进入的 contexts 与块组结构）、`pipe._cache_dit_cached_transformers`（被装配的 transformer 锚点），均随 pipeline 释放清除；enable 之后 `BlockAdapter.unique_blocks_name` 可能不再等于本 adapter 派生的名字 |

### 11.4 已知边界（未修，有意保留）

- 共享 manager 下 `disable_cache(transformer)` 清空全部 context：非 persistent 的由 wrapper 每次调用重建，persistent 的由重入路径重建。
- 第三方在 enable 之后把类 `__call__` 再包一层时，释放只摘 cache-dit 自己的 wrapper。
- legacy fork 与 cache-dit 的 sync wrapper 混用于同类兄弟实例不受支持；legacy fork 的早退读类级 `_is_cached`，同类的第二个实例装不上。
- 不经 `cachify`、直接 `create_context` + `mock_blocks` 安装的 fork 没有安装记录，重入必须复用安装时的 adapter。
- calibrator 片段有三个残留边界，`d13e5c50` 只管 `enable_cache` 入口：(1) `refresh_context` / `ParamsModifier` 带 `reset()` 片段而 context 里还没有 calibrator 配置时，`_modify_context_params` 整体替换、原样装入，结果仍是不建 calibrator 或在日志处抛 `TypeError`，`examples/api/run_cache_refresh_flux.py` 的 `--refresh-use-cache-config` 就是这个形状；(2) 两个开关都已设置、超参仍为 `None` 的片段能通过开关检查，之后只有 DMD 给出清晰报错，TaylorSeer 要到首次 forward 才失败；(3) 只带 `calibrator_config`、不带 `cache_config` 的 `ParamsModifier` 被整块忽略。另外 `params_modifier.py` 废弃 kwargs 产出的 `None` 开关是有意的（合并时表示“不覆盖”），不要改成 `False`。
- `mark_step_begin` 的 step-0 复位只在新 context 的第一次 block 调用可达，不能当作跨请求的复位，这是 R18 仍然成立的原因。
- vllm-omni 整包导入缺 `aenum`。`d13e5c50` 的 A/B 改为按命名空间包直接加载其真实的 `cachedit/config.py`、`backend.py`、`cache/base.py`（只替换 `vllm.logger`、`DiffusionCacheConfig`、`parallel_state` 三个依赖），`CacheDiTBackend` 的 enable / refresh / CFG 切换 / disable 生命周期已实跑；`model_specific.py` 仍只有静态核对。

### 11.5 证据

证据目录 `cache-dit/.tmp/caching-phase-a/`（gitignored，不随 skill 分发）。红测试、回归、探针与下游 A/B 的日志都带 `cache_dit.__file__`，变异检查的汇总日志只有逐项退出码，所测源码是同目录下导出的副本（`base_src/`、`head_src/`、`fix_src/`）。

| 类别 | 结果 |
|---|---|
| 红测试（旧实现必须失败） | Lane A（lifecycle + load_configs）在基线 `3e0e9abc` 上 `42 failed / 9 passed`；Lane B（boundaries + DMD + SVD，含既有用例）`44 failed / 49 passed`；生命周期文件共 62 条，在 `0dadb2c6`（C2b 之前）上 25 条失败，在 `cc13d850`（只有 C2b）上 20 条失败；失败原因均为断言失败或旧实现内部错误 |
| 回归（HEAD `5110eaf4`） | caching 相关 21 个文件 `508 passed, 1 skipped`；`tests/ray/test_ray_wrapper.py` `46 passed, 4 skipped` |
| 回归集之外 | `tests/api` 全目录与 `utils` / `metrics` / `data` / `loaders` 做 before/after 对扫：失败集合与跳过集合和基线相同（`tests/api` 两边各 3 条、其余目录两边各 3 条，均为基线即失败）；改动的 5 个测试文件连跑 3 次并倒序排列，均 `169 passed` |
| 变异检查 | C1 `12/12`、C2 `14/14`、C2b+C2c `15/15` 被抓。测试审查者为 C2b+C2c 另补 8 个变异，补强测试前 6 个存活；其中 5 个在 `5110eaf4` 上重跑被抓住，只有“去掉 fork 分支的 warning”仍存活，因为它只删一条日志 |
| Code Review | C1、C2、C2b+C2c 各四路并行（正确性 / 兼容与下游 / 测试强度 / 健壮性与风格），无 P0；C2b+C2c 的 3 个 P1（块组结构校验、fork 分支重绑 provider、新 adapter 测试缺口）已在 `5110eaf4` 处理；`d13e5c50` 四路并行，无 blocker，两路同时指出的“废弃 kwargs 显式传 `None` 仍被误拒”已修 |
| calibrator 配置校验（`d13e5c50`） | 新用例在未改源码上 `22 failed / 46 passed`（`red2_cal_reset_base.log`），修复后 caching 22 个文件 `573 passed, 1 skipped`，`tests/ray` `46 passed, 4 skipped`；下游 17 个真实配置路径 before/after 完全一致（`downstream_cal_ab.summary.log`），3 项预期变化；FLUX e2e 未在 `d13e5c50` 上重跑（该提交不触数值路径） |
| 更正 | 上一行“`tests/api` 两边各 3 条、均为基线即失败”不成立：那 3 条 `test_minimax_h3.py` profiler 用例是对扫时未把仓库根目录放进 `sys.path`（`from bench.profile import ...`）所致。带上根目录后最终树 `tests/api` 为 `1850 passed, 99 skipped, 0 failed`；`utils` / `metrics` / `loaders` 的 3 条失败与基线相同 |
| 探针 | R01/R02/R03/R04/R06/R07/R08/R09/R13 达到 §8.2 期望；`foca_reentry`、`force_refresh_stats`、`maybe_refresh_default`、`cache_type_none` 与基线相同（范围外） |
| 下游 A/B | 12 项 OK、1 项 N/A：sglang 真实 `similarity` 补丁下 shape 漂移记 `-2.0` 且不缓存；顶层导出 93 个、四个 dataclass 字段、`similarity` 签名均未变 |
| FLUX.1-dev e2e | 默认尺寸 `1024×1024`、28 步、seed 0；A/A 一致；见下表 |

| 运行 | 配置 | 命中步 | 耗时 | 相对未缓存 | PSNR / SSIM | before/after 输出 |
|---|---|---|---|---|---|---|
| E0_a / E0_b | 未缓存 ×2 | - | 16.88s / 16.88s | 1.00× | 逐比特相同 | `af36e62264db4a05` 两次一致 |
| E1 | `DBCache,rdt=0.12` | 12 | 9.83s | 1.72× | 31.72 dB / 0.9706 | 一致 |
| E2 | E1 + `taylorseer,order=1` | 12 | 9.82s | 1.72× | 33.17 dB / 0.9779 | 一致 |
| E3 | `DBCache,steps_mask=true,scm=fast` | 12 | 9.79s | 1.72× | 28.74 dB / 0.9654 | 一致 |
| E4 | E1 + `dmd` | 12 | 9.87s | 1.71× | 33.68 dB / 0.9781 | 一致 |
| E5 | E1 + `svd` | 12 | 10.45s | 1.62× | 27.56 dB / 0.9441 | 一致 |
| E6 | E1 + `--compile-config transformer --warmup 1` | 12 | 8.72s | 1.94× | 28.43 dB / 0.9611 | 一致 |
| E7 | E1 + `--parallel-config ulysses=2`（GPU 2、3） | 12 | 5.78s | 2.92× | 27.02 dB / 0.9537 | 一致 |
| E8 | E4 + `svd_precision=typo` | - | - | 启动即报错（预期） | - | - |

Python 侧 lifecycle（同一模型、默认尺寸）：L1 `enable → disable → enable`、L2 同类双实例、L3 `disable_cache(pipe.transformer)` 后重入、L4 `load_configs → enable_cache` 均恢复 12 步命中且输出 sha256 与首次 enable 相同；L5 static mask `[1,0]×14` 命中 14 步，无断言。全程无 `Cache context not exist` 告警。

### 11.6 对基线正文的纠正

| 位置 | 基线表述 | 复核结论 |
|---|---|---|
| §7.1“partial release 与重入” | “同一 adapter `enable → disable(transformer) → enable` 不抛” | 这条只覆盖同一个 adapter：它在基线上抛 `TypeError`（§4 R03 的 CPU 复现），修复后通过，但抓不到“context 名字对不上、每步静默跳过”这一类问题，因为同一个 adapter 重建时名字不变。后一类问题的触发条件是 `enable_cache(pipe) → disable_cache(pipe.transformer) → enable_cache(pipe)`，即每次新建的 adapter。 |
| §4 R03 | “复用同一 adapter 做 partial release 后重新 enable 抛 `TypeError`” | 这是当时的 CPU 复现；经新 adapter 的路径不抛错，而是每步静默跳过缓存，基线未覆盖，e2e 才发现。 |
| §8.2 DMD 行 | “部分 reset 合法可用” | 作为 `refresh_context` 增量与 `ParamsModifier` 片段合法可用；单独交给 `enable_cache` 被拒。 |
| §8.2 其余行 | `cache_type=NONE`、FoCa 同一步重入、`maybe_refresh()` 无参 | 范围外，观察值未变。 |
| §5 R13 建议 | “enable 时记录 adapter 弱引用” | 实际记录被装配 transformer 的强引用锚点，随 disable 清除；弱引用不采纳，因为 wrapper 闭包本就持有 adapter。 |
| §4 R02 方案 | “wrapper 身份用 code 对象识别” | 实现为自引用标记（`_cache_dit_call_self` / `_cache_dit_deferred_self`），`functools.wraps` 拷贝属性也不会误认。 |
| §10 第四条 | sglang 独立 `patched_similarity` 需单独同步 | 仍然成立。cache-dit 侧已覆盖的部分：`can_cache` 的前置守卫拦住其并行分支的 shape/device 漂移（记 `-2.0`），`add_residual_diff` 丢弃非有限值，统计不再被污染，不缓存的判定也一致。仍有差异：并行分支自己记录 diff 时不打 `-0.0` / `-1.0` 哨兵，零参考处直接除零，“逐比特相同的全零”被判为不相似。 |
