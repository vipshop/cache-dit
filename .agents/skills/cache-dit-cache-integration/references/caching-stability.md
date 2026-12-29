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

> 后续状态更新（2026-12-29 S1/S2 专项）：上方代码块为阶段 A 基线冻结记录，保持原文。本专项后最新实测值为
> `foca_reentry: {'first': 2.8, 'same_step_first': 2.8, 'same_step_second': 2.224, 'next_step_forecast': 2.02, 'same_step_warnings': 1}`
> 与 `cache_type_none: {'cached_adapter_apply_calls': 0}`（完整探针脚本在 CPU 上退出码 0、0 个 `UNEXPECTED`）。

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
| R05 | fixed（2026-12-29 S1/S2 专项） | 后续专项（见 issue #1595 收口评论） | `cache_type` kwarg 在 `_enable_cache_impl` 接通严格解析 `_resolve_cache_type`（`CacheType` 或严格字符串别名，未知值 `ValueError` 绝不静默落 NONE）：`cache_type=NONE` 以 `skip_cache` 守卫跳过缓存接线（不被默认 `DBCacheConfig()` 或 deprecated kwargs 回填），不阻塞非缓存优化（保留 `parallelism_config` 等应用），也不禁用已缓存目标或单独归一化 `BlockAdapter`；与显式 `mode`（外层 `enable_cache` 合成默认 config 前即报错）/`cache_config`/`calibrator_config`/`params_modifiers`/`auto=True`/deprecated cache 或 TaylorSeer kwargs/`residual_motion_scheduler` 冲突以及非法目标类型均 `ValueError`。`cache_type='dbcache'`/`'DBCache'` 正常开启（后者与 `parallelism_config` 同传且无 `cache_config` 时也会补默认 `DBCacheConfig`）。文档化 `DBCacheConfig(cache_type=NONE)` 仍抛 `Unsupported cache_type`（未变）。`probe_cache_type_none` 断言 `cached_adapter_apply_calls=0` 且 `apply.call_count == 0`；测试在已在 CI 的 `test_cache_lifecycle.py`（全文件 172 passed）。 |
| R06 | fixed | `0dadb2c6` | static mask 在本 CFG 分支尚无 Bn 值时完整计算一次并一次性告警；步索引越过 mask 末尾回落动态判定并告警；`clear_buffers` 复位已存标记。static 分支仍绕过 `max_cached_steps` / `max_continuous_cached_steps` 两个上限，基线未把这一点收录为独立条目，本次未改。 |
| R07 | fixed | `0dadb2c6` | shape/device 比较先于“永远命中”短路；参考为零分三态；非有限 diff 不进统计；`can_cache` 在 shape/device 不一致时不调用被替换的 `similarity`，对 sglang 的真实类级补丁已验证。sglang 并行分支的独立实现不自动获得修复。 |
| R08 | fixed | `0dadb2c6` | 拟合时记录退化基，唯一的 `1 / sigma` 溢出点加守卫；退化时精确复用锚，EMA / Taylor / `_fallback()` 的中间量全部有限。 |
| R09 | fixed | `0dadb2c6` | `DMDState`、`DMDCalibrator`、`DMDCalibratorConfig`（YAML 同路）与 `enable_cache` 入口校验 DMD 参数；拟合中的 OOM 抛出；拟合失败与非有限预测各告警一次；部分 reset 的 calibrator 配置在 `enable_cache` 入口被拒，`d13e5c50` 起覆盖全部 8 个 calibrator（只看两个开关，文案带类名与未设置的开关）；`strify()` 把 None 打成 `?`。残留边界见 §11.4。 |
| R10 | fixed | `0dadb2c6` | Pattern 4/5 的非 residual 分支保存 encoder hidden states。 |
| R11 | fixed | `d393a8e9` | `refresh_context` 先构造成功再替换，失败时旧 context 原样保留；替换以原名登记并同步 current context；隐式 refresh 不回退。 |
| R12 | fixed（2026-12-29 S1/S2 专项） | 后续专项（见 issue #1595 收口评论） | `BlockAdapter.is_cached` 的 `BlockAdapter` 分支改为检查全部 `transformer`（`all`）且 `list` 分支改为 `all`（空列表返回 `False`，非模块元素仍 `AssertionError`），补充 Sphinx docstring；`is_parallelized`/`is_quantized` 未改。重复 `enable_cache` 在 `_is_fully_cached` no-op 早退前打 `logger.warning`（含固定子串 `enable_cache is a no-op on an already-cached target`、`disable_cache` 与 `refresh_context`，并写明 `refresh_context` 仅适用于 persistent transformer-only context，非 persistent pipeline 请用 `disable_cache` + `enable_cache`）。测试在已在 CI 的 `test_multi_transformer_is_cached.py`（2 passed）与 `test_cache_lifecycle.py`。 |
| R13 | fixed | `d393a8e9` `cc13d850` `5110eaf4` | `disable_cache(pipe)` 经 `_cache_dit_cached_transformers` 锚点到达规范枚举漏掉的 transformer，五趟释放结束后再删锚点；释放再 enable 后 `cached_steps == [1]`。 |
| R14–R32（除下方单列的 R14/R20/R23/R26/R27/R28/R32 外） | 按各专项行最新状态（部分仍 open / 契约边界） | — | 阶段 A 当时合并标记；后续各 PR 已分别推进（R15/R17 v2 已解决而 v1 open、R19 已在 P1 修复、R18 为契约边界等，勿把本合并行当作全区间未动；逐项以 §12.4 与各专项记录为准）。 |
| R14 | fixed（2026-12-29 S1/S2 专项） | 后续专项（见 issue #1595 收口评论） | `qwenimage_adapter` 的 `QwenImageControlNet` 分支用 `kwargs.setdefault("v2_contract", ...)` 并透传 `**kwargs`：`skip_post_init` 与调用方自定义 `v2_contract` 均生效，默认 `force_compute_inputs` 不变，`get_adapter` 末尾默认 `attach_v2_normalization` 行为不变。测试在已在 CI 的 `test_qwenimage_controlnet_adapter.py`（本机含 accelerate 7 passed；裸核心依赖 5 passed, 2 skipped，2 skip 仅为既有 accelerate 分支）。 |
| R20 | fixed（2026-12-29 S1/S2 专项，哨兵守护口径） | 后续专项（见 issue #1595 收口评论） | 保留递归窗口推进算法不变，`FoCaState` 新增 `_last_approx_step`（`reset()`/`reset_cache()` 清除，早退分支同样记录）：同一逻辑步第二次 `approximate()` 打 warning（含 `same logical step`），一次/步主路径不告警（`rdt=1e9` 强制命中正对照实测命中且 0 误报）。`probe_foca_reentry` 改为阻尼非共线场景并 assert `same_step_warnings == 1`；`test_foca.py` 12 passed。 |
| R26 | fixed（分位数哨兵过滤与口径文档化；2026-12-29） | 后续专项（见 issue #1595 收口评论） | `summary.py` 新增 `_residual_diff_percentiles`，普通/CFG 分位数表统一剔除 `-1.0`/`-2.0` 负哨兵与非有限值（保留 `-0.0`/0.0），全为哨兵时仍打印表头与数据行（首列保留真实 `accumulated_cached_steps` 整数，7 个分位列填 `-` 占位，不打印 `-1`/负分位数也不破坏 GPU CI `run_matrix.py` 对首列整数的解析）；表头/列序、首列整数、`cache_stats.residual_diffs`、`details=True` 原文与 `strify` `_S` 标签均不变。多栈 transformer 本体行仍取最后安装 context 的计数，已在 docstring 写明口径（数值契约不改）。测试在 `test_cache_lifecycle.py`。 |
| R27 | fixed（导入隔离、回滚与失败可观测；2026-12-29，惰性工厂不做） | 后续专项（见 issue #1595 收口评论） | `model_adapters/__init__.py` 按原 51 个模块顺序逐模块导入，捕 `(ImportError, AttributeError)` 隔离：半注册前缀同步从 `_adapters`/`_owned_adapters`/`_requires_real_probe` 回滚并记入 `_failed_prefixes`（AST 字面量补齐整模块失败前缀），只打一条汇总 warning；其他异常仍上抛。`_safe_import` 对已知失败模块短路返回带原因与 `_cache_dit_import_error` 标记的闭包（不重试、不刷屏）。新增 `import_failures()`/`failed_prefixes()`；`is_supported` 对失败前缀 warning + False；公共 `get_adapter` 对失败前缀抛含原始原因的 `ImportError`，而 `has_separate_cfg` 与 `parallelism`/`quantize`-only 回退分支内部捕获该异常保持旧回退。测试在 `test_block_adapter_register_owned.py`（16 passed）。 |
| R23 | removed（直接删除零调用死代码；2026-12-29 Tier-1 专项，维护者明确裁定该文件不应使用） | `2026-12-29 Tier-1 专项` | 复核 `git grep` 全跟踪文件与下游 `sglang`/`vllm-omni`/`diffusers`/`xDiT`：`src/cache_dit/caching/cache_blocks/offload_utils.py` 在仓内代码、测试、示例、CLI 与下游均**零调用**，`cache_blocks/__init__.py` 与 `cache_dit/__init__.py` 均不导出它，`extension-points.md` 早已标注它是「死代码」，只有历史深路径可导入。它自行拼 asyncio 后台线程搬权重并顶层依赖 diffusers 私有 `_is_group_offload_enabled`，与正式 offload 路径（`src/cache_dit/offload/` 与 `cache_adapter.py` hook 路径）无关。按维护者明确决定**整个文件直接删除**（`git rm`），不再做私有 import 修补或保留废弃桩；`extension-points.md` offload 行已同步更新。**取代 §5/§5.1 历史「不采纳立即删除」旧裁定**（§5/§9 为冻结基线正文，按约定不改原文，特此注明）。 |
| R32 | fixed（2026-12-29：空 ModuleList 本专项修；WanVACE v2 GC 早由 #1551 `c3f69406` 修复，本专项核对并更正台账） | `2026-12-29 Tier-1 专项` | 两半分开：① `BlockAdapter.find_match_blocks`（现 `block_adapters.py`）在取 `blocks[0]` 与 `match_blocks_pattern`（空栈会 `all([])` 空真命中）之前跳过 `len == 0` 的空 `ModuleList` 并打 warning（避免字母序在前的可选空栈让正常栈也崩）；全部无有效候选时仍抛 `ValueError`（保留前缀 `Auto selected transformer blocks failed, please set it manually.`），若存在空栈则追加 `Empty ModuleList attributes were ignored: ...` 名单（同时打 `Ignoring empty ModuleList attributes...` WARNING）。② WanVACE 部分：#1551（`c3f69406`）已在 `normalization/passes/wan_vace.py`（**v2 pass**）给 GC 的 `_gradient_checkpointing_func` 补齐第 5 参 `control_hidden_states_list`，并在 GC 下改为按 `vace_layers` 建 dict 索引防 backward 重算重复 `pop()`；`WanVACECacheNormalizer`（即 v1 lowering 别名 `WanVACEPatchFunctor`）的 GC 路径已有 CI 用例 `test_cache_v2_normalized_passes.py::test_wan_vace_v1_gradient_checkpointing_recomputes_without_consuming_hints`（`cache-v2-tests.yml`）覆盖并通过。**注意 v1 路径 `wan_vace.py`/`hunyuan_dit.py` 的 `pop()` functor 仍 open，归 R17，不在本条关闭范围。** `find_match_blocks` 新用例 2 个在 `test_cache_lifecycle.py`（全文件 174 passed），回归 `test_auto_block_adapter.py` 等双环境全绿。 |
| R28 | fixed（2026-12-29：默认 TaylorSeer 与 DMD 数值断言均已进 CI；逐模型 functor 矩阵按主表建议不做） | 2026-12-29 CFG/R28 专项 | ① `tests/api/test_taylorseers.py`（在 `cpu-tests.yml`）原本 12 组参数零断言（只 `print` 误差），现改为 compute step 精确 `torch.equal`、近似步平均误差显著优于「复用上一 anchor」朴素外推且满足相对幅值上界、`s=1` 不跳步、`order=2` 在二次信号上优于 `order=1`，并新增 `reset_cache()` 状态清空与逐位一致、命名流交错独立、monkeypatch 坏预测必抛 `AssertionError` 的自证用例。② DMD 直接数值断言原已存在于 `test_dmd_svd_precision.py`（本地裸 CPU venv `29 passed, 5 skipped`），但该文件不在任何默认 workflow 中；R28 测试本身无需新增 CI 文件，在已在 `cache-stability-tests.yml` 的 `tests/api/test_dmd_config.py` 补入 rank-3 线性动力系统三档 `svd_precision` 外推断言（精确贴近目标轨迹且非复用上一帧）。按主表 R28 建议列「不增加逐模型验收矩阵」口径收口；`test_dmd_svd_precision.py` 接入 workflow 属未做的 CI 接线后续项（见 §11.6 说明），R28 主表 §4 冻结原文不改。（本 PR 另含用户明确追加的 `cache-stability-tests.yml` 3 分片并行改造与 `install_deps` 共享 composite action 复用，属独立 CI 专项，与 R28 测试内容无关。） |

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
| R12 多路 `is_cached` 与重复 enable（2026-12-29 专项） | `is_cached` 的 BlockAdapter/list 分支只看第 0 个 transformer；重复 enable 静默返回 | `BlockAdapter`/非空 list 均为 `all`（空 list 为 False）；重复 enable 仍 no-op 但打 warning 并给出 `disable_cache`+`enable_cache` / persistent 场景 `refresh_context` 指引 |
| R05 `cache_type` kwarg（2026-12-29 专项） | 因 `context_kwargs` 空字典恒 None 而被完全无视，静默开启默认 DBCache | `NONE` 跳过本次缓存接线（与显式 `mode`/冲突 `cache_config`/`calibrator_config`/`params_modifiers`/`auto=True`/deprecated cache 或 TaylorSeer kwargs/`residual_motion_scheduler` 同传抛 `ValueError`，未知字符串或非法目标类型抛 `ValueError`），不阻塞 `parallelism_config` 等非缓存配置且不单独归一化 `BlockAdapter`；`DBCache`（含字符串与并行配置同传无 config 时）正常开启；`DBCacheConfig(cache_type=NONE)` 拒绝不变 |
| R14 ControlNet `skip_post_init`/`v2_contract`（2026-12-29 专项） | ControlNet 分支丢弃 `kwargs`、硬编码 `v2_contract`；`skip_post_init=True` 被忽略导致非缓存 CFG 探测仍执行 `post_init`/`apply_patch_functor` | 透传 `kwargs` 且 `v2_contract` 可被显式覆盖（默认不变）；`skip_post_init=True` 真正跳过 `post_init` 与 v1 `patch_functor.apply`，故 `parallelism`/`quantize`-only 调用路径不再给 ControlNet 打 v1 patch（`has_separate_cfg` 返回值不变，仍为 True） |
| R20 FoCa 同拍重调（2026-12-29 专项） | `approximate()` 同拍连调两次静默推进窗口（探针 `10.0→10.0` 假绿） | 预测与窗口推进算法不变；同一逻辑步第二次调用打 warning，第一次及每步一次主路径不打 warning |
| R26 分位数表哨兵（2026-12-29 专项） | `-1.0`/`-2.0` 阈值哨兵混入 `Diffs` 分位数与 Min/Max，全哨兵时打负分位数表 | 分位数只统计有限且 ≥0 的数值；全为哨兵时保留 `Cache Steps` 表格与首列真实缓存步数整数，7 个分位列填 `-` 占位（GPU CI `run_matrix.py` 按首列整数读取缓存步数，`expect_cache` 不受影响）；表头格式、raw diff 输出与 `_S` 标签不变 |
| R27 适配器模块导入失败（2026-12-29 专项） | 一个系列模块 ImportError 中止整个 `model_adapters` 包导入，连锁丢失大量前缀（部分模块还可能半注册），仅 debug 日志；`_safe_import` 返回共享占位且重复重试失败导入 | 逐模块隔离 `(ImportError, AttributeError)` 并保持幸存前缀原相对顺序与数量，回滚半注册前缀；记录 `import_failures()`/`failed_prefixes()` 并打一条汇总 warning；`is_supported` 返回 False + warning，`get_adapter` 对失败前缀抛带原始原因的 `ImportError`；`has_separate_cfg` 与并行/量化回退分支内部捕获不中断 |
| R23 `offload_utils` 死代码删除（2026-12-29 专项） | 存在零调用、未导出、可被深路径 import 的旧 group-offload 模块，顶层依赖 diffusers 私有符号并自拼后台 asyncio 循环搬权重 | 整个 `src/cache_dit/caching/cache_blocks/offload_utils.py` 文件已删除（经维护者确认不应使用该实现，直接删死代码而不修补保留）。仓内/测试/下游零调用，主链路行为完全不变；唯一外部影响面是假设性直接 `import cache_dit.caching.cache_blocks.offload_utils` 的深路径代码会报 `ModuleNotFoundError`。正式 offload 仍走 `src/cache_dit/offload/` 与 `cache_adapter.py` hook 路径 |
| R32 空 `ModuleList` 自动选块（2026-12-29 专项） | `find_match_blocks` 遇任何空 `ModuleList`（哪怕前面字母序的可选空栈）直接 `blocks[0]` 抛裸 `IndexError` | 空 `ModuleList` 打 warning 并跳过（在 `blocks[0]` 与 `match_blocks_pattern` 空真命中之前 `continue`），正常非空栈照常选出；全无可选候选仍抛 `ValueError`（保留原前缀，追加被跳过空栈名单） |
| v2 推断型 `enable_separate_cfg` 节奏守卫与 `finish()` 异常即时全栈回滚（2026-12-29 CFG/R28 专项） | 用户未显式传 `enable_separate_cfg`（`None` 推断）而实际单步调用节奏与推断值不符时静默串 cond/uncond 残差桶、步数半速/倍速；`finish()` 抛错时 sibling coordinator 要等下次 `begin()` 才回滚 | `check_context_kwargs` 记录非字段 `_separate_cfg_explicit` 与 `_separate_cfg_inferred`（上次推断值，`deepcopy` 保留、不属 dataclass 字段故不参与 `as_dict`/`update`/`reset`）：首次或显式改值（含改回 `None`）时按当前 `enable_separate_cfg` 是否为非 `None` 重判显式性，值与上次推断相同则保持原标记；`_modify_context_params` 统一经 `_is_explicit_separate_cfg_fragment` 判定片段是否显式（片段覆盖 `enable_separate_cfg` 值时同步目标显式标记与推断值），因此「复用未改值的推断 config 作 `refresh_context`/`ParamsModifier` 片段」不会把 cache-dit 自己写的推断值误升为显式而关闭守卫，「复用时显式改值」则切为显式免守卫。`BlockCoordinator` 仅对 `_separate_cfg_explicit` 非 True 的 pass 跟踪 `record_step=True` 且 `kv_mode is None` 的可比较 `timestep`（`numel` 1–256、无 NaN），以 `transformer_executed_steps` 严格 `+1` 锁步连续判定：同值 run 在切换到新 `timestep` 关闭且 `trusted` 时，`enable_separate_cfg=True` 下 `count==1` 或 `False` 下 `count>=2` 抛 `RuntimeError`（提示应显式传入的 `enable_separate_cfg` 值），并在抛错前 `abort_pass()` 即时回滚本 pass（`abort_pass` 对实际开启中的 pass 同步清空未提交 cadence run 状态并置下一 run 为 gap 后免判，避免多栈下未跑 `finish()` 的兄弟栈带着旧 run 状态跨 pass 误判）；同值连续 ≥3 次或紧邻辅助/KV 中断的 run 标记 `trusted=False` 跳过判定但不致盲后续干净 run。显式传值不报错也不告警；`installer.py::_post_forward` 对任一 `finish()` 抛错立即对全部 coordinator `abort_pass()` 后重抛。`mode="v1"` 完全不变 |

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
| 探针 | R01/R02/R03/R04/R06/R07/R08/R09/R13 达到 §8.2 期望；`foca_reentry`、`force_refresh_stats`、`maybe_refresh_default`、`cache_type_none` 在阶段 A 当时与基线相同（范围外）。后续更新：`maybe_refresh_default` 已在 #1603 修复（`ContextNotExistError` → `accepted`，对应 R25）；`force_refresh_stats` 属 §8.2 有意保持不变的 pin（保持型探针，本来就没坏），实测仍为 `cached_steps=[0], accumulated_cached_steps=1`，未改动；`foca_reentry` 与 `cache_type_none` 于 2026-12-29 专项收口并改为断言式检查（最新值见 §8 代码块下方注记） |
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
| §2.1 / §9 文件清单与 §5 R23 裁定（2026-12-29 删除 R23 死代码后） | §2.1/§9 记 `cache_blocks/` 6 个文件（含 `offload_utils.py`）、合计 112；§5 记“R23 无调用也不立即删除” | R23 已按维护者明确裁定直接删除 `offload_utils.py`：`cache_blocks/` 现剩 **5 个**文件（合计 **111**），§2.1/§9 为冻结基线原文不改，以此行为准；§11.2 R23 行同步标 `removed`。另 `test_cache_lifecycle.py` 因 R32 新增 2 个用例由 **172 → 174 passed**（R05/R26 等历史行写的 172 是当时实测值，未随本 PR 改写）；R32 跳过空栈时会新打一条 WARNING（`Ignoring empty ModuleList attributes during block matching: ...`），全空 `ValueError` 追加段措辞为 `Empty ModuleList attributes were ignored: ...` |
| §4 R28 / 测试文件计数与 CI 覆盖口径（2026-12-29 R28 专项） | §4 R28 原文称默认 TaylorSeer 数值预测路径无 assert、建议 TaylorSeer/DMD 与生命周期测试补齐 | §4 为冻结原文不改。本专项后：`test_taylorseers.py` 保持原 12 参数用例但全部带真断言，并新增 5 个用例（共 **17** 用例，`cpu-tests.yml` 整文件运行）；`test_dmd_config.py` 新增 3 个参数化 DMD 数值用例（`cache-stability-tests.yml` 整文件运行），使默认 TaylorSeer 与 DMD 数值断言均真实进入默认 CI。另查明 `tests/api/test_dmd_svd_precision.py`（本地裸 CPU venv `29 passed, 5 skipped`，含 rank-3 动力系统直接外推与 SVD/RNG 断言）**早已写好但不在任何 `.github/workflows/` 中**——R28 未为接入该文件新增或改动 workflow（仅把核心 DMD 数值断言补进已挂 CI 的 `test_dmd_config.py`），是否将该文件整体接入 CI 留作后续维护者决定。新守卫测试全部追加在已在 `cache-v2-tests.yml` 的 `test_cache_v2.py` 末尾（新增 16 个测试函数 / 25 个用例，`test_cache_v2.py` 190 → **215** 用例，未改动任何现有测试或其 `timestep` 序列；覆盖 Case A/B、显式各入口与复用 config 显式改值、复用未改推断 config 片段仍守卫、aux/KV/不可观测/force-compute、双栈 `finish()` 抛错全栈即时回滚等），3 个文件合计由 **210 → 243** 用例（本地裸 venv 与含 `accelerate` 环境均合计 `215 + 17 + 11 = 243 passed`）。注：同一 PR 还包含用户明确追加授权的 `cache-stability-tests.yml` 3 个 matrix 并行分片（各 18 文件、分片内逐文件 `pytest` 循环、54 文件集合不变）与 `install_deps` 抽取为 `.github/actions/install-cpu-deps` 共享 composite action（含 `platlib` site-packages 缓存复用与 `einops`/`accelerate` 入参；按用户进一步确认，5 条 CPU 测试 workflow `cache-stability`/`cache-v2`/`model-cache`/`cpu-tests`/`distributed` 全部复用该 action，各自原有 `einops`/`accelerate` 安装策略由开关保持，仅 `cpu-tests.yml` 的裸 `pytest` 统一为 `pytest>=9.1`），该 CI 改动由 `tests/api/test_load_configs.py` 中的 workflow/composite 接线单测钉住，不改变上述测试覆盖文件归属（`test_load_configs.py` 在 `cpu-tests.yml`）。 |

## 12. 复核与状态记录（2026-12-28，issue #1595）

> 本节是增量状态记录，**不改动 §1–§10 冻结基线正文（§11 按增量状态表追加/更新记录）**。§1–§11 保持各轮历史快照；凡与本节冲突的 R 编号状态或统计口径，以本节与 `v2-auto-stability.md` 为准。复核基线为 `origin/main` = `43297751`（已含 #1508、#1510、#1551、#1583、#1587 等）。完整复核证据、数值仿真、未纳入项理由与验收数据见 `references/v2-auto-stability.md`。

### 12.1 本次修复的项（分支 `fix/cache-v2-auto-robustness-1595`）

| 编号 | 问题 | 本次修复口径（代码位置） | 关键边界 / 约束 |
|---|---|---|---|
| B1 / B2（R18 相关） | persistent context 下 `num_inference_steps` 跨请求刷新晚一拍（`current_step >= num_inference_steps` 在 pass 后才满足）、首拍误命中上一请求陈旧 Bn | `cache_manager.py::maybe_refresh` 改为 pre-pass 判据：`_context` 在 `cached_context=None` 时取 `_current_context`（`elif` 结构，顺带修 R25）；`num_inference_steps > 0` 时 `0 < num_inference_steps <= _context.executed_steps` 且 pair 起点刷新（非 sep 恒 pair 起点；`enable_separate_cfg=True` 时要求 `transformer_executed_steps % 2 == 0`） | 新 context `executed_steps=0`，同 pass 重复 `set_context` 天然幂等不重复刷；`num_inference_steps=None` 仍**不**跨请求自动刷新（R18 文档化契约，不改默认）；`v2_mode_transition` 刷新优先；`apply_stats`（`pattern_utils.py`）改为 `enter_context(target)` 内 `_patch_stats`，不再触发 `maybe_refresh` 或偷换 `_current_context` |
| `force_refresh_step_hint`（B1 连带） | 非 sep 无 off-by-one（未动逻辑）；sep 下原 `cts == hint-1` 在奇数 hint（如 `hint=3`）时落在 pair 中间刷新并翻转奇偶 | 仅 `hint > 0` 生效（`hint<=0` 忽略）；非 sep 保持 `get_current_transformer_step() == hint - 1`（`tes == hint`）；sep 改为 **`tes % 2 == 0 and tes >= hint`**（保持 hint 为 transformer 调用单位，吸到首个满足条件的 pair 起点） | **Code-Review 纠正**：初版写 `tes == 2*hint` 把 hint 误当 pair 数，打断了 KandinskyS2V/CausVid chunk hook（它们设 `hint = cts + 1` 即 transformer 调用单位），导致 `num_inference_steps=None` 下跨 chunk 陈旧命中；已改回调用单位并补 CI 红→绿测试 |
| B3 / B4 / pass 事务 | Mn 中段异常撕裂 Fn/Bn 状态导致下 pass 假命中；separate CFG 异常重试奇偶互换 | 新增 `cache_contexts/_pass_snapshot.py`（`snapshot_pass_state` / `restore_pass_state` / `rollback_token_quietly` / `run_v1_forward_with_snapshot`，标 `@torch.compiler.disable`）。v2：`BlockCoordinator` 在 `begin()` 的 `self.cursor.record_step or (reasons and not preserve_history)` 分支、`_clear_residual_history()` **之前**存 `_pass_snapshot=(context, snap)`（含 `record_step=False` 但会清残差历史的 auxiliary pass）；`begin()` 首行幂等 `abort_pass()`，`begin()` 主体 `try/except BaseException` 回滚；`installer.py` `_pre_forward`/`_post_forward(always_call=True)` 在 `output is None` 时调全部 coordinator `abort_pass()` 并 return（不跑 `finish()`/`apply_stats_hooks`），正常 `finish()` 清快照，`release()` 对各 coordinator 调 `abort_pass()`。v1：`CachedBlocks_Pattern_Base` 与 `CachedBlocks_Pattern_3_4_5` 各自 `forward` 原函数体改名 `_cached_forward_impl`（逻辑不动），薄 `forward` 保持**各自原签名**调 `run_v1_forward_with_snapshot` | **只回滚 context 语义状态**（`executed_steps`/`tes`/accumulated 计数/`cached_steps`/`cfg_cached_steps`/`residual_diffs`/`cfg_residual_diffs`/`buffers`/`_bn_value_stored*` + 4 个 calibrator 槽位的 wrapper `__dict__` 与 `states` 映射及各 `State.__dict__` 的嵌套容器浅拷贝）；**零 tensor clone**（依赖内建 calibrator/buffer 重绑定不原地改张量）；**`coordinator.total_*` 物理累计计数不回滚**（现有 `test_cache_v2.py` 断言）；**SoftCache 不建快照**（v1-only，原地改 scheduler sigmas 不可回滚）；PyTorch 在调 always hook 前已记录 `called_always_called_hooks`，`finish()` 自身抛错不会二次进 hook，靠下一次 `begin()` 懒回滚；v1 `disable_cache` 不包 `maybe_refresh`（`set_context` 先刷新逻辑不变） |
| B5 / R11 原子性 | `refresh_context` 对 v2 非法配置先提交 context、下次 forward 才报错；多 stack 逐个替换无跨 context 原子性 | `coordinator.py` 抽出模块级纯函数 `validate_cache_v2_config(cache_config, num_blocks, blocks_name)`（4 条报错文案逐字保留，`CacheType.type` 归一化）；`cache_adapter.py::cachify` 在 `modes == {"v2"}` 安装前按栈长先校验全部 `contexts_kwargs`（失败走原 `except BaseException` 释放 hook，不留 `_cache_dit_v2_installer`）；`maybe_refresh_context` 两阶段提交：Stage 1 为每个 context 合并 `_modify_context_params`、设 `name`、对 v2 栈调 `validate_cache_v2_config` 并**构造真 `CachedContext`** 存 `built`（设 `_init_args=()`、`_init_kwargs=dict(...)`），全部成功后才进 Stage 2 统一注册、清旧 buffer、`_repoint_current_context` | 只对 v2 校验 `Fn+Bn<N`，不给 v1 `refresh_context` 加新硬拒；`name` 不重复传参；bogus `set_context(name, **kwargs)` 触发刷新时现在会把 kwargs 传给 `CachedContext`（非法 kwargs 抛 `TypeError`，已在文档说明） |
| R19 | 单个 `ParamsModifier` 只带 `calibrator_config`（不带 `cache_config`）被 `_modify_context_params` 整块丢弃 | `_modify_context_params` 中 `new_calibrator_config` 块 dedent 到 `if "cache_config" in new_context_kwargs:` 外 | issue 附录把 deprecated `enable_taylorseer` kwarg 也算进 R19 **不成立**（顶层 `calibrator_config` 通道实测正常建 TaylorSeer）；Wan2.2 `mc=0` preset 碰撞另由 P1-C.1 修 |
| R25 | `maybe_refresh(cached_context=None)` 解析 `_context = _current_context` 后又查 `None not in dict` 抛 `ContextNotExistError` | 上述 `if cached_context is None: ... elif isinstance(...)` 一并修复 | 官方探针 `maybe_refresh_default` 修复后不再抛 `ContextNotExistError` |
| B6（P0-B） | Python `DBCacheConfig` 默认 `Fn=8` 与 `auto=True` 默认 `min_stack_blocks=4` 保留 `N∈[4,8]` 短栈冲突（`Fn+Bn>=N` 启动即抛） | 新增 `caching/_auto_budget.py`（`ContextVar` 预算发布 + scope）；`cache_interface.py` 在 `auto_requested` 构造期与预构造 `AutoBlockAdapter` 分支发布预算（modifier 覆盖 `Fn`/`Bn` 时预算为 None 不预过滤）；`AutoBlockAdapter.__post_init__` 快照 `_auto_stack_budget`（兼容 eager `__post_init__` 内即探针与 deferred 首拍探针）；`_select_stacks` 仅当预算非 None 且在 v2 时过滤 `Fn<1`/`Bn<0`/`Fn+Bn>=N`：显式 `include_blocks_names` 含非法栈硬抛；隐式分支在 one-block 过滤后、`min_stack_blocks` 前过滤，部分不可行写 `skipped[s.name]` 并 warning，全不可行抛详细 `ValueError`（说明 Python `Fn=8` vs CLI `Fn=1`、不改 `Fn`）并清理探针 hook；选中栈 `N-Fn-Bn<=1` 时打 `"at most 1 block can be skipped"` 低收益 warning | **不改 `Fn=8` 默认、不改 `min_stack_blocks=4` 默认、auto 绝不改写用户 `Fn`**；**未知预算（未发布预算的预构造 `AutoBlockAdapter`）绝不回退按 `(8,0)` 预过滤**（否则会打挂 142 个现有 auto 测试，Reviewer 实测）；未知预算与 modifier 覆盖场景由安装前逐栈 `validate_cache_v2_config` 兜底；v1 auto 完全不过滤；Code-Review 加固：把已构造的 `AutoBlockAdapter` 传给 `enable_cache(..., auto=True)` 时保留其 `include/exclude/stacks_policy/min_stack_blocks` 并对显式 `cache_mode` 冲突抛错（不再被 `from_legacy` 静默丢弃/覆盖）；`Fn<1` 时错误建议文案改为通用 `Fn >= 1, Bn >= 0 and Fn + Bn < N` 避免「调小 Fn」误导 |
| P1-A.1 | auto v2 探针时为 off 的可选 per-layer 参数在运行时被打开 → 静默错图（基线 toy 实测最大绝对误差 **34.5**） | `_check_v2_loop_body_accumulation` 返回 `Set[str]`（累计 `_loop_read_names(node)`）；抽出 `_resolve_watched_parameters`（`_resolve_probe_guard` 复用并保持 `_is_patched`→None、`not watched`→None 语义）；`_probe_one` v2 分支用 `_resolve_watched_parameters` 得每栈 `switch_inputs[stack.name]` 存 `_probe_switch_inputs` → `_auto_populate` 存 `_auto_v2_switch_inputs[index]`（`_probe_one` 返回签名仍 4 元组不变）；`coordinator.py` `begin()` 用共享谓词 `v2/contracts.py::switched_on` 检查 `self.auto_switch_inputs`，任一 on 则 `reasons.append(f"{name} switched on after the auto probe")`、`preserve_history=False`、warn-once `logger.warning`（含清另一 CFG 分支残差 buffer 提示）；`installer.py` 传 `auto_switch_inputs`（手写 adapter 为 `()`） | 复用 v2 既有 `force_compute`/`preserve_history=False` 路径，当拍全算、清两分支残差历史；后续拍按残差阈值自然恢复（需若干全算拍重建历史）；**不**把 v1 抛错 `_install_probe_guard` 搬到 v2 |
| P1-A.2 | 静态检查找不到循环时只 `logger.info`；多 denoiser 报告 `transformer` 字段只是类名无法区分同类型双流 | `_check_v2_loop_body_accumulation` `not found_loop` 升 **`logger.warning`**（说明 comprehension 与外部 helper 循环不在覆盖内）并返回 `set()`；`_select_stacks` 新增 keyword-only `transformer_label`，`auto_stack_report` 各项仅在 `transformer_label is not None`（即多 denoiser）时附 `"transformer_path"`（属性路径），`"transformer"` 仍为类名 | **不做** ListComp 循环硬拒（Reviewer 插桩评估误拒风险，只升 warning 并 pin 测试）；**不改**多 denoiser `include/exclude` 半缓存装配语义（按各 denoiser 相对名独立匹配，unknown 报错本就已附 discovered/rejected 名单）；单 denoiser 报告字典键集合完全不变（现有精确相等断言不破） |
| P1-C.1 | Wan2.2 CLI preset 无条件覆盖显式 `ws`/`mc`（`mc=0` 臂被迫绕过 `wan2.2_t2v` selector） | `cli/models/wan.py::_wan_2_2_params_modifiers`：用 `resolve_cache_params(args.cache_params or {})` 的 `explicit` 集合，`ws`/`mc` 显式给定时 preset 对应项置 None（`reset`/`update` 跳过 None，保留 base config 显式值），两者都显式给定（`ws_high is None and mc_high is None`）时返回 None | 未显式给的字段仍吃 preset（high `ws=4, mc=8`，low `ws=2, mc=20`）；`_maybe_apply_ray_optimization` 对 `mode=v2`/`auto`/`min_stack_blocks` 等透传本就已正确，补测试 pin 住 |
| P1-C.2 | 裸 transformer Ray 路径无 `cache_stats`；非 CFG 跨 rank 缓存分歧无提示 | `ray/worker.py` 抽 `_collect_v2_contexts(transformers)`；`DiTTransformerWorker.cache_stats(logging=False)` 新增（`transformer is None` 返回 `{}`，否则 `summary` 字段 + `v2_contexts`）；`ray/engine.py` `RayParallelEngine.cache_stats` 新增、两 engine 的 `cache_stats` 都调 `_warn_rank_mismatch_once`（比 `accumulated_cached_steps` 与按 `blocks_name` 排序的 `cached_steps_total`，`cfg_enabled()`/`cfg_size==2` 豁免，每 engine warn-once，不比 per-request `cached_steps`） | `RayPipelineEngine.cache_stats` 原本**已经** `ray.get` 聚合（issue 写「补聚合」过时）；`SERVING.md` 没有「exposed」字样且已写明无 per-request summaries，**不改 serve HTTP 协议、不改 `SERVING.md`**；ComfyUI 在仓根 `comfyui/runtime.py` 调 `engine.cache_stats(logging=False)`（issue 只搜 `src/` 漏掉） |
| CUDA Graph 手动捕获守卫 | CLI/serve 虽拒绝 v2 `cuda_graph`/`fullgraph`，但 Python 手动 `torch.cuda.graph(g)` 无守卫：capture 时 Python `begin/finish` 照常改计数，`replay()` 只重放固化 kernel 分支 | `installer.py::_pre_forward` 首段（`install()` 之前）检查 `torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()` → 抛 `RuntimeError("cache v2 does not support CUDA Graph capture/replay ...")` | 不改变 `fullgraph=False` regional / whole-module compile 路径（非 capture 时 `is_current_stream_capturing()` 为 False） |

### 12.2 本次复核推翻或修正的 issue 声明（防后人照旧结论返工）

1. **offload × v2「命中只省算不省搬运」被证伪**：4 种 offload 模式实测（数据见 §12.3 与 `v2-auto-stability.md`），命中拍 H2D 降到全算拍的约 1/16（`Fn=2` vs 57 块 + 非块模块），墙钟快 8.6×–11.8×。故 **P1-B.2（skip-aware offload 状态机改造）不做**，只补计数测试与文档。
2. **R20（FoCa 重入幂等）官方探针假绿**：`caching_robustness_probes.py` 的 `foca_reentry` 打印 `10.0 → 10.0`（issue 写的 `10→13` 已过时），但这是 #1587 span 归一化恰好抵消了斜率项；`FoCaState.approximate()` 末尾仍原地改写 `F_k/F_km1/k_step/km1_step`（`foca.py:234-237`），随机混合历史下同一步连调两次有 **41.5%（4152/10000）非幂等**。R20 **代码层仍 open**，本次未修（主路径每步单次调用暴露面低）。**（2026-12-29 后续更新）**：递归算法保持不改，已加 `_last_approx_step` 同拍重调 warning 哨兵并把官方探针改为阻尼非共线场景的断言式检查，R20 守护口径收口（见 §11.2/§12.4）。
3. **HunyuanDiT v2 槽位未错位**：先前「`skips` 回放污染」阶段性误判已纠正——`skips.append/pop` 在 stock 循环体外层照常执行，LIFO 槽位与层索引一一对应（真 `HunyuanDiT2DModel` 实测 layer 7 拿到 `cur_outputs[0]`）；回放张量替代被跳层隐状态属于正常 DBCache 近似。**auto v2 硬拒 HunyuanDiT 是现有 CI 预期行为**（`test_cache_v2_models.py` 断言 `accumulates per-layer state` 的 `ValueError`），不要硬拉进 auto；注册 adapter 走 `hunyuan_dit.v2` surface + `force_compute_inputs={'controlnet_block_samples'}` 正常缓存。
4. **P1-A.1 不能照搬 v1 抛错护栏，也不需要新造强制全算机制**：v2 `begin()` 本来就有 `reasons` + `preserve_history=False` + `_clear_residual_history()` + `forced_compute_passes` 通道；只需自动发现候选参数名（`_resolve_watched_parameters`）并接到 `auto_switch_inputs`，谓词用 `switched_on` 而非 `self._enabled`（后者会把 `0`/`""` 误判为 on 导致每拍强制全算）。注意 `_loop_read_names` 对 `ast.walk(loop)` 包含 `For` 根节点，循环体内非平铺转发的参数名（含 `if use_kv:` 常量开关）都会进 watch 集合——这是安全方向（多强制全算，不漏算），测试负例应验证「平铺传给 `block(...)` 的参数不被 watch」。
5. **B1 修复对现有统计/测试的影响**：修好 B1 后 `num_steps=N` 的 `Cache V2 Stats` 打点节奏恢复每 N 步一次（基线 B1 相位漂移导致 4 步 8 pass 只打 1 条而非 2 条）；2 个非 CI 测试钉了旧相位已同步修正（`test_magi2_adapter.py:449` 原测试用 bogus `force_refresh`/`reason` kwargs 空转未走到 refresh，改为真 `set_context` refresh 断言；`test_kandinsky_s2v_adapter.py` 原钉无 chunk hook 时的旧 lag，改为断言无 chunk hook 也逐 chunk 对齐 `patterns == [expected]*3`）。

### 12.3 本次验证证据摘要（详见 PR 与 `v2-auto-stability.md`）

- 红→绿纪律：P0 独立红测试 24 条在基线 `base_src`（`43297751`）24 failed、修复后 24 passed；4 个核心修改测试文件（`test_cache_lifecycle.py`/`test_refresh_context.py`/`test_cache_v2_auto_guards.py`/`test_cache_v2_quant_offload.py` 共 249 collected，含 Code-Review 后新增用例）在基线库代码上 **58 failed, 191 passed**、修复后 **249 passed**（58 条全转绿、原 191 条绿零回归；基线也绿的 pin/对照类已在 `v2-auto-stability.md` §7.1 明确标出）。Code-Review 前初版另有 53 条生命周期批基线 40 failed / 修复后 53 passed，以及深事务 17 条基线 16 failed、B6 8 条基线 4 failed。
- 全量回归（Code-Review 修复并 pre-commit exit 0 后的最终冻结 Python 代码树，2026-12-28 20:07:19→20:15:50 严格串行执行，期间零 `.py` 改动，日志均在 `.tmp/issue_1595_recheck/`）：`tests/api` 全量（仅 `--ignore=test_ffpa_backend.py`——本机未编译 `ffpa_attn` CUDA 扩展，与本 PR 无关）**`2741 passed, 54 skipped, 0 failed`**（`api_exit=0`，`final_all_api_frozen.log`）；模拟 CI 裸依赖（屏蔽 `ray`/`accelerate`/`peft`）跑 6 个改动 CI 文件 **`429 passed, 2 skipped, 0 failed`**（`sim_exit=0`，`sim_ci_no_extras_frozen.log`；2 skip 仅为真 accelerate 测试，其余新测试在 CI 裸依赖全跑）；`tests/ray/test_ray_wrapper.py`（`CUDA_VISIBLE_DEVICES=""` 真实本地 Ray）**`51 passed, 4 skipped`**（`ray_exit=0`，`final_ray_wrapper_frozen.log`；基线 47+4，+4 passed 中含从 `test_cache_v2.py` 迁入以免 CI 因缺 ray import 崩掉的 1 条）。6 个改动 CI 文件按 CI 方式逐文件独立进程跑（`test_refresh_context.py` 带 `-x`，`ci_per_file_frozen.log`）也全部通过：126 / 19 / 52 / 130 / 7（本机含 accelerate）/ 97 passed——单进程全量与逐文件独立进程口径互补，均 0 失败。3 个修改但未进 CI 的测试文件（`test_kandinsky_s2v_adapter.py`、`test_magi2_adapter.py`、`test_ray_wrapper.py`）均在本机验证通过，未改 workflow。所有改动源码 `pydocstyle`（含 D417）与 `flake8` exit 0。3 位 `Code-Review` 复审 agent 对各自原提出项复核后均确认**无残留 Blocker / Major**（详见 `v2-auto-stability.md` §8.5）。
- GPU 真机（卡 4 / 卡 5，RTX PRO 5000 72GB）：FLUX.1-dev 1024²×28 与 FLUX.2 4B 变体 1024²×28 验收全部通过，详细数字见 `v2-auto-stability.md` §7.3（FLUX.1-dev stock 14.57s → v2 hit 7.69s / 30.22 dB / 每请求命中 14 步，`mc=0` v1/v2 均逐比特等于 stock，持久裸 transformer 3 请求各 `es=28`、各命中 14 步，异常拍回滚后恢复输出与干净参考逐比特一致，手动 `torch.cuda.graph` 精确拒绝，layerwise sync offload `mc=0` 逐比特且 5 pass 命中 4 次；4B 变体默认 `Fn=8` auto 只缓存 20 块单流栈、保留 5 块双流栈不动、用户 `Fn` 不改，自然命中 2 步/请求达 47.60 dB，强命中正对照物理证明预算排除栈零跳过）。

### 12.4 仍未修 / 明确不在当时 PR 的 R 项与 P1/P2 项（含 2026-12-29 后续收口状态更新，勿误标未更新项）

| 项 | 状态（2026-12-28；其中 R05/R12/R14/R20/R26/R27 于 2026-12-29 更新） | 未做原因 / 后续方向 |
|---|---|---|
| —（表注） | 下表未在 2026-12-29 改写的历史行中，“本次 / 本 PR”均指 2026-12-28 的 P1 复核 PR（#1603），不是 2026-12-29 的 S1/S2 专项 | issue #1595 作为 umbrella 关闭后，未收口项仍由下表及上方 §4/主表跟踪 |
| R05 | **已于 2026-12-29 S1/S2 专项收口**（`cache_type` kwarg 严格解析：`NONE` 跳过本次缓存接线，冲突/未知值/非法目标类型 `ValueError`） | 行为变化见 §11.3；`DBCacheConfig(cache_type=NONE)` 显式抛 `Unsupported cache_type` 保持不变；测试在 CI 内 `test_cache_lifecycle.py`（172 passed） |
| R12 | **已于 2026-12-29 S1/S2 专项收口**（`is_cached` 多 transformer/list 改 `all`；重复 enable no-op 打含 `refresh_context`/`disable_cache` 指引的 warning） | 行为变化见 §11.3；测试在 CI 内 `test_multi_transformer_is_cached.py` 与 `test_cache_lifecycle.py` |
| R14 | **已于 2026-12-29 S1/S2 专项收口**（ControlNet 分支透传 `kwargs`、默认 `v2_contract` 走 `setdefault` 可被覆盖，`skip_post_init` 生效） | 默认 `force_compute_inputs` 不变；测试在 CI 内 `test_qwenimage_controlnet_adapter.py`（裸核心依赖环境 5 passed, 2 skipped，skip 仅既有 accelerate 用例） |
| R15 | **v2 已解决**（硬拒 `Fn+Bn>=N`），**v1 open**（`pattern_base.py:103-110` 只 assert `Fn<=N`/`Bn<=N`） | 不为 v1 新增 `Fn+Bn` 硬拒以免破坏 v1 兼容语义（v1 切片可为空） |
| R17 | **v2 机制已解决**（v2 跳过 `patch_functor` 跑 stock loop；注册 HunyuanDiT/WanVACE surface 走 stock 循环），**v1 open**（`wan_vace.py`/`hunyuan_dit.py` functor 仍 `pop()`） | auto v2 对累积消费栈按设计硬拒，属预期 |
| R18 | 契约边界（persistent + `num_inference_steps=None` 跨请求不自动刷新） | 文档已写明并本次再强化；要自动跨请求刷新须设固定正 `num_inference_steps` 或显式 `refresh_context` |
| R20 | **已于 2026-12-29 S1/S2 专项收口（哨兵守护口径，递归预测算法不改）**：加 `_last_approx_step` 同拍重调 warning（早退分支也记录，`reset` 清除） | 历史考证结论不变：同拍推进 `F_k/F_km1` 是递归预测器设计而非 #1587 bug；本专项只做守护不改算法——主路径每逻辑步恰调一次（新增 `rdt=1e9` 强制命中正对照测试确认 0 误报、实测有 `cached_steps`），同拍第二次告警；`probe_foca_reentry` 改阻尼非共线场景并 assert 恰好 1 次告警；测试在 CI 内 `test_foca.py`（12 passed） |
| R22 | open（SoftCache v1 原地改 `scheduler.sigmas` 不恢复；v2 已显式拒绝 SoftCache） | SoftCache 明确不纳入 pass 事务回滚与 v2 范围 |
| R26 | **部分改善 + 2026-12-29 专项收口分位数哨兵与口径文档**：`apply_stats` 非刷新读取已修；本专项在 `summary.py` 分位数计算过滤 `-1.0/-2.0` 与非有限值（全哨兵时保留表格与首列真实缓存步数整数、分位列填 `-` 占位，兼容 GPU CI `run_matrix.py` 首列解析），并文档注明多栈 transformer 本体行仍取最后安装 context | 多 stack 数值汇总保持最后 context 口径不改（避免改 `strify` `_S` 标签与 `summary()` 行数契约）；每 stack 明细看各 stack 行。测试在 CI 内 `test_cache_lifecycle.py`（172 passed） |
| R27 | **已于 2026-12-29 S1/S2 专项收口**（51 模块按原序逐模块导入，隔离 `(ImportError, AttributeError)`，三表回滚半注册前缀，AST 补全失败前缀，`_safe_import` 短路缓存失败闭包，`import_failures()`/`failed_prefixes()` 可观测，`is_supported` False+warning，`get_adapter` 抛原因 `ImportError`） | 不做惰性工厂（未动模块列表顺序和公开函数名）；非 `(ImportError, AttributeError)` 异常仍上抛；内部探测 `has_separate_cfg` 与 `parallelism`/`quantize`-only 回退路径不抛 `ImportError`。测试在 CI 内 `test_block_adapter_register_owned.py`（含 2 个子进程隔离用例与 `tools/v2_adapter_audit.py` 契约断言；16 passed） |
| R23 | **已于 2026-12-29 直接删除死代码收口（`removed`）**：经 `git grep` 复核仓内与下游零引用、包 `__init__.py` 不导出后，按维护者明确裁定直接删除 `src/cache_dit/caching/cache_blocks/offload_utils.py`，同步更新 `extension-points.md` | 不再保留私有 diffusers 导入、自拼 asyncio 搬权重逻辑或废弃兼容桩（取代 §5 历史“不采纳删除”旧裁定）；正式 offload 路径（`src/cache_dit/offload/`、`cache_adapter.py` hook）不受影响；主链路零行为变化 |
| R32 | **已于 2026-12-29 收口**：① 空 `ModuleList` `find_match_blocks` 跳过 + 全空可读 `ValueError` 由本专项落地（`test_cache_lifecycle.py` 2 新用例，174 passed，并回归 `test_auto_block_adapter.py` 等通过）；② **WanVACE patched block + GC 子项经核实早由 #1551（`c3f69406`）修复**（5 参调用 + GC 下 dict 索引防重复 pop），现有 CI 用例 `test_cache_v2_normalized_passes.py::test_wan_vace_v1_gradient_checkpointing_recomputes_without_consuming_hints` 已覆盖并通过，本专项更正旧台账归属不重复加测试 | ②仅指 **v2 pass / `WanVACECacheNormalizer`**（含 v1 lowering 同名别名调用该类时的该 normalizer 实现）路径；v1 侧 `wan_vace.py`/`hunyuan_dit.py` functor 的其他 `pop()` 兼容残留仍按 **R17 v1 open** 跟踪，不因本条关闭 |
| R28 | **已于 2026-12-29 收口（2026-12-29 CFG/R28 专项）**：默认 TaylorSeer 数值断言在 CI 内 `test_taylorseers.py` 补齐（含 reset、命名流独立与坏预测自证用例），DMD 直接数值断言补入 CI 内 `test_dmd_config.py`；另带 v2 推断型 `enable_separate_cfg` 节奏守卫（未显式传 `enable_separate_cfg` 时防静默串残差桶） | 按主表 R28「不增加逐模型验收矩阵」建议收口；`test_dmd_svd_precision.py` 未挂默认 workflow 属工程接线后续项（详见 §11.6 与 §11.2 R28 行），不据此虚报该文件已进 CI |
| R16 / R21 / R24 / R30 | **仍未收口，维持主表原状态**：R16（并行跳过 functor 为刻意保护，planner-side arm 待补）、R21（DMD float64/complex128 显存与耗时待真机实测）、R24（插入序 first-match 保留，不做最长前缀；已钉住关键前缀顺序对与注册快照，含 `HunyuanDiT`/`HunyuanDiTPAG` 现状序）、R30（Wan2.2 异构双 transformer 共用 functor 风险） | 按各自触发条件在上方主表与本表继续跟踪，按触发条件单独立项（原合并行中的 R23、R32、R28 已于 2026-12-29 上方各行收口） |
| R29 | 现状确认：`get_adapter` 非纯只读（实例化 adapter、可能设 `_v2_normalization_attempted`/打 warning/包 `FakeDiffusionPipeline`），但不改 `transformer.forward`、不设 `_is_patched` | 文档/认知口径已对齐，无需额外代码改动 |
| R31 | **v2 DBCache 与 SeaCache 分支子组透传已落地（条件触发，未放开内建门禁）**：`BlockCoordinator` 新增 `_cache_process_group()`，在 `cfg_size == 2` **且 `_flat_mesh` 已初始化（非 None）**且 `size() > 1` 时返回 `_flat_mesh.get_group()` 传给 `can_cache(process_group=...)` → 走 `cfg_parallel_similarity`（子组内 MIN+SUM，不调用 `similarity`）；纯 CFG（`_flat_mesh.size()==1`）时 `_is_parallelized()=False`、零集合通信。**内建 `enable_cfg_parallel` / `enable_cache` 仍拒绝 `mode=v2` + CFG（`cfg_parallel.py:32` 原样保留并有 pin 测试）**，故内建公开入口下当前仍不可达——生效面是自行在 transformer 上挂载已初始化 `ParallelismConfig`（带 `_flat_mesh`）的外部下游，或未来放开门禁时 | 边界、残留与预存在风险登记（勿误写成全场景已修）：① **缺 `_flat_mesh` 或 mesh 未初始化时有意回落 v2 旧公式**（`parallelized` 按旧逻辑，`process_group=None`）：若下游 patch 了 `similarity`（如 sglang `patched_similarity` 内部用 `_sglang_*` 组、从不落 WORLD）由下游自管；若下游未 patch `similarity` 也未设 `comm_group` 却仍开 `cfg_size=2` 外来 metadata，则仍落旧 `comm_group`（默认 WORLD，非本次回归，该类组合下 R31 未修）。注意与 v1 此处不同：v1 `_is_parallelized` 在 `cfg_size==2` 时不看 `_flat_mesh` 是否 None 直接取 `_cache_process_group() is not None`；② 非 CFG 下 `parallelized` 沿用 v2 旧公式，纯 DP/多副本隔离仍用 #1587 手动 `comm_group`；③ **行为变更**：`cfg_size==2` 且 `_flat_mesh` 已初始化时 `comm_group` 被忽略（与 v1 一致）；纯 CFG 下 `validate_parallel` 对 `allowed_parallel_axes` 为空的 surface 由 raise 放宽为通过（只减不增拦截）；④ **SeaCache hybrid 自 2026-12-29 起已修（限定 `_flat_mesh` 已初始化且 `size()>1`）**：`can_cache` 的 SeaCache 分支在非空 `process_group` 下改走独立子组入口 `seacache_cfg_parallel_similarity`（`seacache_similarity`/`similarity` 签名与 `process_group=None` 旧路径 100% 不变），常规分支照常写入 `_seacache_current_key`（命中由 `can_cache` 尾部清理、miss 由 `set_Fn_buffer` 消费更新 anchor 并清理）后调用 `cfg_parallel_similarity` 在分支 MP 子组内 MIN+SUM 归约、不调用 `similarity`；separate-CFG 复用步复用当前步已算 diff、不做相似度 `all_reduce`（若 `t2` 为 CP/TP-SP 本地分片，恢复几何的 token gather 仅在分支内 CP/TP 组）；纯 CFG（size 1）仍走 `seacache_similarity(..., parallelized=False)` 零通信。缺 `_flat_mesh`/未初始化 mesh 的外来 metadata 下 SeaCache 仍保留原路径（与①同边界，未修）；原 R31 WORLD 残留 pin 已翻转为 `test_v2_cfg_seacache_hybrid_uses_branch_process_group`，`test_cache_v2.py` 翻转 1 个并新增 4 个 SeaCache 子组测试函数（5 函数 / 7 用例；R31 单独分支本文件累计 144 用例 = 初版 138 净 +6，全文件 144 passed；rebase 叠加前序原地改守卫 PR 后全文件 190 passed）；该 `process_group` 路由位于 mode 无关的 `can_cache` 内（v1 若自挂 `ParallelismConfig` 并向 `can_cache` 传 `process_group` 亦走子组入口；内建 `validate_cfg_cache_config` 仍禁 CFG+SeaCache 故内建入口不可达），`test_tiny_cpu_parallel.py` 本次新增 2 条真实 gloo（4-rank SeaCache hybrid 子组 diff 比值与 hit/miss 分化隔离、2-rank 纯 CFG SeaCache 零 `all_reduce` 判决独立），均放入既有 CI 文件、未改 workflow；另 `cfg_parallel_similarity` 的 MIN 只保 shape/device 一致，同分支内 `prev is None` 或 v2 本地早退门（`force_compute_reason` 等）分叉的挂死面与 v1 同类前提一致（依赖同分支各 rank 同请求）；⑤ **v1 侧预存在 follow-up（本 PR 不改 v1）**：Code-Review 发现 v1 `pattern_base._is_parallelized` 对无 `_flat_mesh` 的 sglang metadata（`cfg_size=2`）返回 False（即使未归约），而 sglang `patched_similarity` 仅在 `parallelized=True` 时才走 `_sglang_*` 组归约 → sglang CFG2×SP/TP + v1 可能出现各分片本地判决分叉风险（v1 预存在，建议后续单评 v1 判据或抽共用 helper）。测试（R31 初版 PR 口径）：`test_cache_v2.py` 新增 8 个用例（初版 2 红→绿 + pin + M1 `_flat_mesh=None` 红→绿参数化 2 条 + SeaCache/门禁 pin，其中 SeaCache hybrid pin 1 条已在上方④翻转）+ `test_tiny_cpu_parallel.py` 初版新增 3 条真实 gloo（假 mesh 4-rank diff 隔离、2-rank 纯 CFG 零 collective、真实 `ParallelismConfig` mesh 4-rank 成员与组校验）均在 CI |
| P1-A.3 | deferred 探针改「首 pass 被动观测」（关联 RFC #1515） | 中期架构重写，需独立 PoC；「pass 0 必全算」前提只在 fresh context 成立（persistent `ws=0` 第 2 轮 pass 0 可命中），不在本 PR 混入 |
| P1-A.2 中的多 denoiser 定向 include / ListComp 硬拒 | 未做 | 多 denoiser 半缓存装配与 `disable_cache` 释放链路风险大；ListComp 硬拒误拒风险，本次仅升 warning |
| P2.2 CI workflow 改动 | 历史 PR 未改（2026-12-29 授权专项仅扩 `cache-stability-tests.yml`，见右） | 遵守「CI 改动需维护者同意」；所有新测试都放进了**已在 CI** 的现有测试文件（另在非 CI 的 `test_ray_wrapper.py` 补真实 Ray RPC 测试供本机/后续启用）；`test_normalization_qwen21.py` 已实测可安全进 CI（14 passed），`tests/ray` 进 CI 与 `push.branches` 加 `dev` 留维护者决定。补充（2026-12-29）：用户明确授权的专项单独扩了 `cache-stability-tests.yml`（main 已有 7 个 + 新 47 = 54 文件/54 step，仅加一行 `einops`，54 个文件在干净 CI 依赖 venv 各自实测全过），其余 workflow 仍未改 |
