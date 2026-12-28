# Cache V2：逐 block 调度的 caching 基础设施重写

> 状态：**已落地**（`src/cache_dit/caching/v2/`；模型特定改写已统一为 `src/cache_dit/normalization/passes/` 的 Normalize Pass，旧 v1 兼容入口为 `src/cache_dit/caching/v1/lowering/`；18 个旧 functor 族已全部迁移并注册 `v2-normalized` surface，其中 17 个由 adapter 按精确 target 自动挂载 recipe，Qwen-Image 2.1 保留显式 `qwen_image21.cp` surface）。
> 范围：**整个 `src/cache_dit/caching/` 基础设施的 v2 重写**，不是 `AutoBlockAdapter` 的补丁。
> 目标：在功能不回退的前提下，评分粒度从整组 blocks 变为逐 block，使 v2 多数模型不再需要 v1 归一化 pass。
> 硬约束：**公开 API 兼容**（`enable_cache` / `BlockAdapter` / `DBCacheConfig` / `summary` / CLI 全部不变）。
> 基线：`cache-dit` `dev`，HEAD `6cda58d1`（2026-12-14）。

## 1. 为什么需要 v2

### 1.1 v1 的结构代价

v1 的缓存单元是**整组 blocks**，装配时把 `transformer.<blocks_name>` 原地换成一个长度 1 的 `ModuleList`：

```
cache_adapter.py:1089-1114   collect_unified_blocks → ModuleList([UnifiedBlocks(...)])
cache_adapter.py:981-1017    mock_transformer 在每次 forward 期间替换 _modules[leaf]
```

于是上游的 `for block in blocks:` 只跑**一圈**，循环体里除 block 调用外的一切都不执行：

| 循环体内容 | v1 塌缩后的表现 |
|---|---|
| per-index 参数（`kv_cache.get(i)`、`controlnet_residual`、逐层 `temb`） | 每层收到同一份（通常第 0 份）→ **静默错图** |
| 状态累积（`skips.append`、`control_hidden_states_list.pop()`） | 完全消失 → 注入丢失 |
| 循环内临时量（`temb = [...]`） | 名字在调用点不存在 → `NameError` |
| 第二个 module 调用（`temporal_block`、`time_mixer`、`face_adapter[i]`） | 完全消失 → 分支逻辑丢失 |
| `continue` / 条件跳过 | 失效 → 多跑一层 |

### 1.2 v1 归一化 pass（旧 PatchFunctor）是这个代价的补偿口

`normalization/passes/` 下的模型 Normalize Pass（旧 functor 已迁移；v1 兼容包装位于 `caching/v1/lowering/`）做的都是同一件事：把循环体里的操作**下沉进 block forward**，或**复制并改写 transformer.forward**，好让模型退回「均匀 block 序列 + 单一 I/O 契约」的可缓存形态。

这导致三个结构性问题：

1. **每个新模型都要写一个 functor**，维护面随模型数线性增长（`functor_wan_vace.py` ~40 行是下限，`functor_qwen_image_21.py` 要处理 CP / compile / accelerate offload）。
2. **auto 路径无法写 functor**。`AutoBlockAdapter` 只能探针观测，不能改写模型；于是「循环体不干净」的模型在 auto 下只能静默出错。
3. **functor 与 wrapper 互相耦合**。functor 必须 stash 真 block 列表（`functor_qwen_image_21.py:125-129`）、同步 `_old_forward`、探测「循环是否已塌缩」（`functor_bria_fibo2.py:78-83`），因为塌缩发生在 forward 期间。

### 1.3 v2 的核心判断

**「循环体必须干净」不是缓存的本质需求，而是塌缩式 wrapper 的实现约束。**

DBCache 的算法只需要「跳过 `[Fn, N-Bn)` 这些 block 的计算，用缓存残差近似其效果」。它**不需要**循环体消失。把 mock 粒度从「整组 blocks」改成「逐个 block」，循环体就能原样保留，PatchFunctor 的大部分工作随之失去意义。

## 2. v2 核心设计：逐 block 调度

### 2.1 装配

不替换 `ModuleList`，不改写 transformer.forward。给每个 block 的 `forward` 包一层调度函数：

```
v1:  transformer.blocks           → ModuleList([UnifiedBlocks])     # 长度 1，循环塌缩
v2:  transformer.blocks           → 原样（N 个 block）               # 长度不变
     transformer.blocks[i].forward → Coordinator.dispatch(i, ...)    # 逐 block 调度
```

`for block in blocks:` 照常跑 N 圈，循环体内的一切（per-index 取值、状态累积、`continue`、临时量、第二个 module 调用）全部照常执行。**例外**：循环体内从流派生/block 属性累积写入、且循环后被读取的状态（如 `collected.append(hidden)`、`scales.append(block.last_scale)`）在跳过 block 时会拿到同一重建值而静默错图，v2 探针期由 `_check_v2_loop_body_accumulation` 拒绝（覆盖闭包消费、下标/栈别名、`range` 索引、`while`、集合/deque mutator、`self.` 跨方法消费与 `zip`/`enumerate` tuple target；block 方法内赋值或容器变更的属性算状态，仅 `__init__` 设置的静态元数据不算；未消费的累积仍放行）。

**AutoBlockAdapter 与 cache mode（2026-12-17 默认迁移）**：auto cache 在未指定模式时默认 v2，非 auto 路径仍默认 v1。v1 的塌缩语义决定了 auto 在显式 v1 下必须继续拒绝循环体操作、状态累积、逐层参数和循环内第二个 module（probe invariants + AST + probe guard）。v2 不塌缩循环，`AutoBlockAdapter` 在这些点跳过 v1-only 检查与 probe guard，循环体内操作仍按层执行且可正常缓存（实测 loop-body `append` 每层调用、`cached_steps > 0`），但循环后消费的累积状态由上述 v2 护栏拒绝；pattern inference 仍保留，block 之间改写 hidden stream 这类无法证明逐 block I/O 契约的栈仍被拒绝。未指定模式的 deferred adapter 在构造时不应用 normalization，直到 `enable_cache` 解析实际模式；因此显式 `mode="v1"` 能在 probe/并行前覆盖 auto 默认 v2。eager probe 同样默认 v2，只有目标是 v1 时才必须在构造时显式传 `cache_mode="v1"`。v2 下 `AutoBlockAdapter` 在 probe/并行前先解析注册 adapter 并应用其 `v2_normalization` recipe（延迟路径用构造/`enable_cache` 时的 requested axes），probe 按 normalized surface 的 `hidden_name`/`encoder_name` 观测；eager/deferred 均落同一 surface。显式 `v2_contract` 保留调用方字段/recipe，仅合并兼容的注册 normalized surface，required surface 冲突即 fail-closed；生效契约的流名始终按 probe 观测校验。

### 2.2 协调器状态机

一个 stack 一个协调器，跨 block 调用维护游标：

```
        ┌─────────────────────────────────────────────────┐
        │                                                 │
   ┌────▼────┐  block 0..Fn-1   ┌──────────┐              │
   │  IDLE   │ ───────────────► │ DECIDING │              │
   └────▲────┘                  └────┬─────┘              │
        │                            │ can_cache()        │
        │                 ┌──────────┴──────────┐         │
        │            hit  │                     │ miss    │
        │          ┌──────▼──────┐       ┌──────▼──────┐  │
        │          │   SKIPPING  │       │  COMPUTING  │  │
        │          │ (Fn..N-Bn)  │       │  (Fn..N-Bn) │  │
        │          └──────┬──────┘       └──────┬──────┘  │
        │                 │                     │         │
        │          ┌──────▼─────────────────────▼──────┐  │
        │          │        TAILING (N-Bn..N)           │  │
        │          └──────────────────┬─────────────────┘  │
        │                             │ 最后一个 block 结束 │
        └─────────────────────────────┘────────────────────┘
```

- **DECIDING** 发生在第 `Fn` 个 block 的 post-hook：算 Fn 残差 → `can_cache()`。
- **SKIPPING**：区间内每个 block 的调度函数直接返回协调器给的值（`apply_cache` 的结果），不执行真实 forward。
- **COMPUTING**：区间内每个 block 正常执行；`Mn` 段的残差在进入 `Bn` 段前存入 buffer。
- **TAILING**：`Bn` 个 block 正常执行。

### 2.3 与 v1 的语义差异（关键）

| | v1 | v2 |
|---|---|---|
| 循环体 | 只跑一次，其余操作丢失 | 跑 N 圈，所有操作保留 |
| 被跳过的 block | 整段不迭代 | 迭代但不计算，循环体操作照常作用于缓存后的值 |
| per-index 参数 | 每层拿第 0 份 | 按真实 index 取值 |
| 条件跳过（`continue`） | 失效 | 照常生效 |
| 状态累积 | 丢失 | 保留（循环后消费的流派生/block 属性累积被 v2 护栏拒绝） |

v2 的近似语义**更接近原模型**：v1 跳过 block 计算的同时也丢掉了 block 之间的操作，v2 只跳过 block 计算。

#### 2.3.1 循环体保留 ≠ 语义保留（v2 最大的未决问题）

diffusers 的 `FirstBlockCache` 已经是一个逐 block 的实现（每个 block 替换 `forward`，`ModuleList` 不动，`first_block_cache.py:241-246` + `hooks.py:238-240`），它用实际代价证明了这一条：

> 被跳过的 block 返回恒等之后，循环体里的 **per-index 加法残差会被施加 N−1 次**。

具体反例在 `diffusers/src/diffusers/models/transformers/transformer_flux.py:757-787`：循环体里 `hidden_states + controlnet_block_samples[index_block]` 在命中路径上会在「已重建的整段输出」上再叠 N−1 次，**数值明显错且不报错**。

也就是说：v1 的失败模式是「per-index **取值**错」（每层拿第 0 份），v2 的失败模式是「per-index **作用次数**错」（本该施加 1 次的残差施加了 N−1 次）。FBC 解决了前者、引入了后者。

这让 §2.3 的「循环体操作照常作用于缓存后的值」变成一个需要明确取舍的设计决策，而不是自动的改进：

| 选项 | 做法 | 代价 |
|---|---|---|
| **A. 接受** | 跳过区间内循环体照常执行 | controlnet / 逐层残差注入类模型会静默出错；需要 D5 式的检测把这类模型排除在 v2 之外 |
| **B. 抑制** | 跳过区间内同时抑制循环体的副作用 | 又退回到「需要知道循环体内容」，与拿掉 PatchFunctor 的目标冲突 |
| **C. 混合** | 只对「循环体在跳过区间内无副作用」的 stack 启用 v2，其余保持 v1 | 需要一个可靠的副作用检测器（比 D5 更强，要判断语句是否依赖被跳过的 block） |

**当前倾向**：C。D5 已经有「循环体内是否有 mutating / 第二个 module 调用 / continue」的静态判据，但还需要更强的「这条语句的效果是否依赖被跳过的 block」判断。在该判据成熟前，v2 不应对 controlnet 类模型默认启用。

## 3. cache context / states 重新设计

### 3.1 v1 现状

`CachedContext`（`cache_context.py:31-98`）持有：buffers（Fn / Bn / encoder 残差）、计数器（`executed_steps` / `transformer_executed_steps` / `accumulated_*`）、`cached_steps` / `cfg_cached_steps`、`residual_diffs`、`continuous_cached_steps`、4 个 calibrator。

`CachedContextManager`（`cache_manager.py:34-58`）持有 context 字典、当前 context、SeaCache / ResidualMotion / SoftCache 的 provider。

step 边界由 `mark_step_begin()`（`cache_manager.py:602`）在 wrapper forward 开头标记——v1 一次 forward 就是一个 step 的全部 block。

### 3.2 v2 需要新增的 states

step 边界不再由「一次 wrapper forward」给出，协调器必须自己跟踪：

> 注：以下为早期设计示意，最终实现以 `src/cache_dit/caching/v2/cursor.py` 与 `coordinator.py` 为准（见下方真实字段与机制说明）。历史草案里的 `index`/`expected`/`calls_this_step` 字段与「按 (a)/(b) 归零游标」并未实现。

真实 `BlockCursor`（`cursor.py`）是**一次 transformer forward（pass）一个游标**，而不是一个 denoising step 一个游标：

```python
@dataclasses.dataclass
class BlockCursor:
  active: bool = True
  phase: str = "prefix"
  calls: int = 0
  compute_calls: int = 0
  decision_calls: int = 0
  apply_cache_calls: int = 0
  last_index: int = -1
  seen_indices: list[int] = dataclasses.field(default_factory=list)
  force_compute_reason: Optional[str] = None
  record_step: bool = True
  preserve_history: bool = True
  cfg_branch: Optional[bool] = None
  cache_hit: bool = False
  bn_stored: bool = False
  original_hidden: Optional[torch.Tensor] = None
  original_encoder: Optional[torch.Tensor] = None
  fn_hidden: Optional[torch.Tensor] = None
  fn_encoder: Optional[torch.Tensor] = None
  last_hidden: Optional[torch.Tensor] = None
  last_encoder: Optional[torch.Tensor] = None
  skip_hidden: Optional[torch.Tensor] = None
  skip_encoder: Optional[torch.Tensor] = None
  metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
```

### 3.3 step 边界与条件跳过的处理（实现现状）

v2 不在游标里做 `(a)` 自归零或依赖 `(b)` pipeline reset 推断 step 边界，而是由 transformer 级 hook 显式驱动 pass 生命周期：

- **pass 开始**：`BlockDispatchInstaller` 在 transformer 上注册 `forward_pre_hook`（`_pre_forward`）与 `always_call=True` 的 `forward_hook`（`_post_forward`）。每次 transformer forward 进入时，`_pre_forward` 对每个 coordinator 调 `begin(inputs)`：第一行先幂等 `self.abort_pass()`（回滚上一次未正常结束的 pass），再解析 KV mode / chunk 刷新 / contract gate，构造**全新的 `BlockCursor`**（`cursor.active=True`、`calls=0`），刷新 `cache_config` 绑定，决定 `force_compute_reason` 与 `record_step`/`preserve_history`（auxiliary pass `record_step=False`，不推进 denoising 步号），并在 `record_step` 时通过 `snapshot_pass_state` 记录事务快照（位于 `_clear_residual_history()` 之前）。
- **pass 内**：`BlockDispatchHandle`（`block.forward` 的替换包装，不改 `transformer.forward` 与 stock loop）按调用顺序把 `(index, ...)` 交给 `coordinator`：严格检查索引顺序与 `seen_indices`（重入、乱序、重复调用直接报错），累计 `cursor.calls`/`compute_calls`/`decision_calls`/`apply_cache_calls`。`begin()`/`finish()` 在已装饰 `@torch.compiler.disable` 的 hook 路径执行；`_pre_forward` 还在 `torch.cuda.is_current_stream_capturing()` 时直接抛 `RuntimeError` 拒绝 CUDA Graph capture（防止 capture 时 Python 计数污染一次后 `replay()` 只重放单一 kernel 分支）。
- **pass 结束与严格校验**：`finish()` 校验 `cursor.calls == 0`（空调用直接收尾清快照）、`decision_calls == 1`（每 pass 恰好一次 Fn 决策）、命中时 `apply_cache_calls == 1` 且已存 Bn（`bn_stored`）、以及条件跳过签名与 CFG branch 一致性；正常结束后清空 `_pass_snapshot`。
- **失败原子性（2026-12-28 起）**：pre-hook 或 transformer `forward` 抛错时，PyTorch 以 `output=None` 调用 `always_call=True` 的 `_post_forward`，此时对全部 coordinator 调 `abort_pass()`（回滚 context 语义状态并置 `cursor.active=False`），**不**执行 `finish()`/`apply_stats_hooks`。若 `finish()` 自身抛错，PyTorch 不会二次调用同一 always hook，下一次 `begin()` 首行的 `abort_pass()` 懒回滚兜底。回滚只恢复 context 语义字段（步号、累计命中数、`cached_steps`/`residual_diffs` 列表、`residual_diffs`/`buffers` 字典、`calibrator` 等 4 槽位内部状态）；`total_*` 物理调度计数不回滚；`enable_softcache=True` 不建快照（v1-only，且原地改 scheduler sigmas 不可回滚）。v1 两类 `CachedBlocks` wrapper 也通过 `run_v1_forward_with_snapshot` 复用同一快照/回滚逻辑，对外 `forward` 签名保持逐字不变。
- **条件跳过**（`continue` 或 `if ...` 分支）：未满足 `allow_conditional_skips` 契约或签名在 CFG 两分支间不一致时由 `finish()`/契约检查拦截；契约允许的条件跳过按 branch 记录 `skip_signatures` 并要求 Fn 决策块物理身份稳定。

### 3.4 缓冲区语义不变

`set_Fn_buffer` / `set_Bn_buffer` / `apply_cache`（`cache_manager.py:1076-1306`）的**数学语义不变**：Fn 残差 = Fn 段输出 − Fn 段入口；Bn 残差 = Mn 段输出 − Fn 段输出；命中时 `hidden = Bn_residual + Fn_output`。v2 只是把「一次算完整段」拆成「逐 block 累积」，残差在正确的边界上取。

## 4. API 兼容契约（硬性）

| 公开面 | v2 要求 |
|---|---|
| `cache_dit.enable_cache(pipe / transformer / adapter, ...)` | 签名与返回类型不变（pipeline 返回自身，transformer-only 返回 module 或 list） |
| `BlockAdapter` / `AutoBlockAdapter` | 字段不变；`patch_functor` 字段**保留**：v1 仍应用，v2 安装时跳过并打日志（见 §5） |
| `DBCacheConfig` / `BasicCacheConfig` / `CalibratorConfig` | 字段与默认值不变 |
| `summary()` / `strify()` / CLI `--cache-config` / `--calibrator-config` | 输出格式与语义不变 |
| `disable_cache` / `refresh_context` / `load_configs` | 行为不变 |
| 下游 fork（vllm-omni / sglang / xDiT 风格的重写 `create_context`） | `_cache_dit_kept_contexts` 簿记、context 命名规则、类级 `_is_cached` 语义不变 |
| 下游覆写 `UnifiedBlocks` / `mock_transformer` / `collect_unified_blocks` | 仅 v1 兼容路径；v2 不走塌缩 wrappers，不需要也不应改写这些钩子，保留现有 v1 兼容语义与 guard（v2 下显式拒绝覆写），不要随意改写 |

**启用方式（2026-12-17 更新）**：注册/手写的非 auto 路径通过 `DBCacheConfig(mode="v2")` opt-in，默认仍走 v1；auto cache 未指定模式时默认 v2，显式 `mode="v1"` 保留旧行为。v1 与 v2 在同一进程内可共存（按 context 选择实现），保证灰度与回退。

## 5. PatchFunctor 退役分类

> 最终落地状态（2026-12-16）：18 个旧 functor 族均已迁移到 `cache_dit.normalization` 的
> `v2-normalized` surface，必要时新增版本化 v2 pass；v1 `PatchFunctor` 兼容入口保留给 mode=v1。
> 下文 A/B/C 分类是设计期分析，不代表仍缺迁移。

18 个 functor **不是都能拿掉**。诚实分类如下（依据：functor 改的是「循环体」还是「block 契约」还是「语义选择」）。

### A 类：纯循环体补偿 → v2 自动解决，可退役（15 个）

| functor | 解决什么 | v2 为什么不需要 |
|---|---|---|
| `QwenImage21PatchFunctor` | per-layer prefix KV 下沉（`functor_qwen_image_21.py:178-180`） | 循环体照跑，`kv_cache.get_layer(index_block)` 按真实 index 取值 |
| `SanaWMRefinerPatchFunctor` | per-layer AR KV 下沉（`:49-59`） | 同上 |
| `WanVACEPatchFunctor` | `control_hidden_states_list.pop()` + residual 下沉（`:83-88`） | 循环体照跑，`pop()` 顺序正确 |
| `WanAnimate2PatchFunctor` | `continue` + per-layer KV 下沉（`:90-101`） | `continue` 照常生效，KV 按真实 idx |
| `HunyuanDiTPatchFunctor` | skip 栈下沉（`:22-28`） | `skips.append/pop` 照常执行 |
| `QwenImageControlNetPatchFunctor` | per-layer controlnet 注入 | 同上 |
| `ZImageControlNetPatchFunctor` | per-layer controlnet 注入 | 同上 |
| `GlmImagePatchFunctor` | per-layer 参数化 | 同上 |
| `ChromaPatchFunctor` | 逐层 `temb` 拼接下沉（`:32-36`） | 逐层 `torch.cat` 照常执行 |
| `BriaFiboPatchFunctor` | 逐层文本拼接 + `block_id` 累积 | 同上 |
| `BriaFibo2PatchFunctor` | text bundle stash（`:78-83`） | 不再需要探测「循环是否塌缩」 |
| `HiDreamPatchFunctor` | 逐层 cat/slice + `block_id` 下沉（`:59-77`） | 同上 |
| `DiTPatchFunctor` | 循环后读 `blocks[0].norm1.emb`（塌缩后 `[0]` 不是第一个真 block） | 不塌缩，`blocks[0]` 仍是真 block |
| `ErnieImagePatchFunctor` | 循环内临时量 `temb` 提到循环前（`:99-101`） | 循环体照跑，临时量照常定义 |
| `MotifVideoPatchFunctor` | 切片循环拆成两个 `ModuleList`（`:48-51`） | 不塌缩，切片循环照常（**但协调器要能处理切片迭代**，见 §8） |

### B 类：改 block I/O 契约 → v2 仍需要（2 个）

| functor | 改什么 | v2 怎么办 |
|---|---|---|
| `FluxPatchFunctor` | 给 `FluxSingleTransformerBlock.forward` 补 `encoder_hidden_states` 参数，使 double / single 两段统一为 Pattern_1（`functor_flux.py:34-38`） | 这是**契约归一化**，与循环体无关。v2 需要把它变成内置能力：探针已能观测真实契约，v2 可以按「stack 内所有 block 契约一致」自动选择调度形态，或提供一个声明式的 `block_contract` 配置 |
| `LTX2PatchFunctor` | 复制 forward 并把 block 调用改成位置参数，把双流 `(video, audio)` 交给 Pattern_0（`functor_ltx2.py:88-145`） | 同上：v2 的 pattern 推断要能处理「双流 block」，而不是靠改写调用点 |

### C 类：语义 / 流选择 → v2 仍需要（1 个）

| functor | 改什么 | v2 怎么办 |
|---|---|---|
| `Cosmos3OmniPatchFunctor` | 重排 MoT 双流契约，让 cache 决策跟踪被去噪的 gen 流而非近静态的 und 文本流（`functor_cosmos3.py:19-34`） | 这是「缓存哪条流」的**语义决策**，不是结构问题。v2 应把它变成 `DBCacheConfig` 的一个显式配置（如 `tracked_stream`），而不是一个 functor |

**结论**：「彻底拿掉 PatchFunctor」= A 类 15 个随 v2 自动消失 + B 类 2 个被 v2 的契约推断吸收 + C 类 1 个变成配置项。**不能**宣称 v2 让所有 functor 变得不必要。

## 6. 原型设计

### 6.1 目录

```
src/cache_dit/caching/v2/
  __init__.py            # 公开 v2 入口与 opt-in 开关
  coordinator.py         # BlockCoordinator：状态机与调度
  cursor.py              # BlockCursor：per-stack 游标与缓冲
  installer.py           # 装配：wrap 每个 block.forward，可卸载
  context_v2.py          # CachedContext 的 v2 扩展（BlockCursor 字段）
  diagnostics.py         # 步数校验、调用次数异常、条件跳过检测
```

### 6.2 调度函数骨架

```python
class BlockCoordinator:
  def dispatch(self, index: int, block: nn.Module, args, kwargs):
    cursor = self.cursor
    if cursor.index == 0:
      self.begin_step(args, kwargs)          # 记录 Fn 段入口
    cursor.index += 1

    if cursor.phase == "skipping":
      # 不执行真实 forward：返回缓存近似值
      return self.apply_cached(args, kwargs)

    outputs = block.forward(*args, **kwargs)  # 真实计算

    if cursor.index == self.Fn:
      self.decide(args, kwargs, outputs)      # 算 Fn 残差 → can_cache
    elif cursor.phase == "computing" and cursor.index == self.N - self.Bn:
      self.store_Bn_residual(args, kwargs, outputs)

    if cursor.index >= self.N:
      self.end_step()
    return outputs

> 注：上面是设计原型；最终实现把判定/簿记拆成 `prepare_block_dispatch` /
> `finish_block_dispatch` 两个 `@torch.compiler.disable` helper，block 计算留在被 trace 的 wrapper 路径里
> （§6.4、§12），`coordinator.dispatch` 已不存在。
```

### 6.3 装配与卸载

```python
def install(transformer, stack_name, coordinator):
  blocks = getattr(transformer, stack_name)
  originals = [block.forward for block in blocks]
  for index, block in enumerate(blocks):
    block.forward = functools.wraps(block.forward)(
        lambda *a, _i=index, _b=block, **kw: coordinator.dispatch(_i, _b, a, kw))
  return originals          # disable_cache 时原样恢复
```

> 注：上面的 `lambda` 骨架已被 §6.4 / §12 的最终实现取代（`dispatch` 整体被 `@torch.compiler.disable`
> 包住会让 block body 退化为 eager）。最终 installer 用不透明 `BlockDispatchHandle` 默认参数 +
> captured `original_forward`，只把调度/判定交给两个 disabled helper。

要点：
- **逐 block 包装，不动 `ModuleList`**，`state_dict()` 键不变、`len(blocks)` 不变。
- 必须同步 `_old_forward`（accelerate offload 会替换 forward），参照 `functor_qwen_image_21.py:132-136`。
- 卸载必须能恢复原始 `forward`，且重复 enable / disable 安全（v1 的生命周期教训见 `caching-stability.md`）。

### 6.4 与 CP / TP / 量化的交互

- **CP**：v1 要求 `Bn >= 1`（`cache_interface.py::check_min_bn_blocks`）且 Fn 残差按 split hook 切分。v2 的跳过区间不变，但「被跳过的 block 不执行」意味着 CP 的 per-block 通信也一并跳过——需要确认这与 v1 的整段跳过在数值上等价。**2026-12-16 收口**：`V2Contract.reject_parallel` 已整体移除，CP/TP/hybrid 直接跑在 per-block dispatch 上；`NormalizedModelContract.allowed_parallel_axes` / `required_passes_by_axis` 只声明 normalized surface 的轴与必需 pass，不是并行开关；18 个 v2 surfaces（17 自动挂载 + Qwen21 显式）已显式声明轴（无隐藏全轴默认，空集即 fail-closed；无法识别并行配置时，空集 surface 直接拒绝、非空集 surface 告警并仅校验可识别轴）。命中决策标量 `CachedContextManager.similarity` 已在各 rank 间 `all_reduce`，因此不会出现 rank 判决分叉；残余风险是 stock surface 未声明轴时不校验布局（未知轴仅告警一次），见覆盖矩阵。
- **TP**：v1 的 `similarity()` 里 `mean_diff / mean_t1` 走 `all_reduce(AVG)`。v2 决策点仍在 Fn 段之后，语义不变。
- **量化**：无显式耦合，但 per-block wrapper 与 TorchAO / SVDQ 替换 Linear 的顺序需要验证。
- **compile**：v2 的调度与判定状态机放在 `@torch.compiler.disable` 的 `prepare_block_dispatch` / `finish_block_dispatch` 里（每次 block 两个 graph break），`original_forward` 留在被 trace 的 wrapper 路径中；regional compile（`compile_repeated_blocks` / `--compile-config 'transformer'`）与 whole-module `torch.compile(..., fullgraph=False)` 均可把 block 计算编进图（`fullgraph=True` / CUDA Graph 在 v1 下也难支持，不是 v2 专属缺口，当前与未来均不作为支持目标，保持拒绝/明确报错）。wrapper 默认参数只放不透明 `__slots__` `BlockDispatchHandle` 与 captured `original_forward`：实测把可变容器/per-block int 默认参数或 bound-method `self` 放进被 trace 路径会生成 guard，撞默认 `recompile_limit=8` 后静默退回 eager；`self` 经 `_forward.__self__` 走结构化 guard 无 ID_MATCH。真正的重编译风险在逐 block 不同 tensor shape（按 shape 特化，默认 limit=8 时第 9 个起退回 eager；cache-dit CLI `set_compile_configs` 会把 limit 抬到 1024/8192）；当前验收只覆盖同构 stack。

## 7. 迁移与验证计划

### 7.1 阶段

1. **P0 原型**：v2 目录 + 协调器 + 装配/卸载 + 最小 context 扩展；只支持单 stack、无 CP/TP/量化。
2. **P1 等价性**：在「循环体干净」的模型上（FLUX.1-dev、Wan2.1、Qwen-Image）验证 v2 与 v1 **逐比特等价**（同 seed、同配置、`max_cached_steps=0` 与正常命中档各一组）。
3. **P2 A 类 functor 退役**：逐个模型把 functor 摘掉，验证出图与统计不退化（PSNR/SSIM + `Cache Steps` + 视觉）。
4. **P3 B/C 类**：契约推断与 `tracked_stream` 配置。
5. **P4 灰度（2026-12-17 更新）**：非 auto 保持 v2 opt-in；auto 入口统一切为默认 v2，显式 v1 作为回退，按模型继续补覆盖。

### 7.2 验收纪律（沿用 v1 口径）

- PSNR 量纲：`calculate_psnr` 的 peak 固定 255，喂 float[0,1] 会虚高 +48.13 dB；要么自算（`data_range=1`），要么先乘 255。
- 固定 seed，同配置重复跑必须先逐比特一致。
- `cached_steps > 0` + 实际执行 block 数两列必给。
- `max_cached_steps=0` 逐比特回归用例，每个新调度路径都要有。
- 与 `--compile-config 'transformer'` 组合 run-to-run 不收敛，只能报区间。

### 7.3 必测矩阵

| 维度 | 用例 |
|---|---|
| 循环体干净模型 | v2 与 v1 逐比特等价 |
| per-index 参数 | 摘掉 `QwenImage21PatchFunctor` 后出图与统计不退化 |
| 状态累积 | 摘掉 `WanVACEPatchFunctor` / `HunyuanDiTPatchFunctor` |
| 条件跳过 | Wan-Animate-2 uncond 分支不再多跑一层 |
| 循环内临时量 | Ernie-Image 不再 `NameError` |
| 切片循环 | Motif-Video 两个切片 stack 各自协调 |
| 生命周期 | enable → disable → enable、同类双实例、`disable_cache(transformer)` 后重入 |
| 下游 | vllm-omni / sglang 风格 fork 的 `create_context` 重写仍可用 |

> 并行（CP/TP/USP/CP+TP）、量化、layerwise offload 与更多模型 E2E 的覆盖性支持、现状缺口与
> 后续验收矩阵统一维护在 `references/cache_v2_coverage_matrix.md`。

## 8. 风险与未决问题

1. **跳过区间内的循环体副作用（首要风险）**。diffusers 的 FBC 已用实际代价证明：被跳过的 block 返回恒等后，循环体里的 per-index 加法残差会被施加 N−1 次（`transformer_flux.py:757-787`），数值错且不报错。取舍见 §2.3.1。**这是 v2 能否成立的前提问题，不是实现细节。**
2. **per-block hook 的 Python 开销**。40 层 × 30 步 = 1200 次调度/图；与 compile 的交互未知，可能吃掉 Inductor 收益。diffusers 的答案是「`@torch.compiler.disable` 只包判定、block 本体照常进图」（§11.2 第 7 条），需要实测再决定是否默认启用。**2026-12-15 已按该模式落地**（见 §6.4 与 §12）：每 block 两次 disabled helper 调用对应两个 graph break，block 本体在默认 inductor 下进图；默认尺寸 GPU 端到端 v2+compile 相对 v2 eager 在各模型约快 10%，`Cache V2 Stats` 与 eager 一致。异构 per-block shape 栈的 Dynamo 退化风险仍待排查。
3. **step 边界判定**。transformer-only 路径没有 pipeline 层的 reset，条件跳过又让「调用次数 == N」不成立。§3.3 的 (a)/(b) 双策略需要实测确认；diffusers 用 `CacheContext` 显式传参解决了它（§11.2 第 1 条），但它的 reset 责任在调用方，漏调即静默复用上一条 prompt 的 cache（§11.3 第 7 条）——v2 需要自动护栏。
4. **切片循环**（Motif-Video）与**多 stack 交错**（FLUX.3 per-modality）的协调器语义未定。v1 的 `_calls_for_stack` 用「恰好一次、连续、容器序」拒绝这类 stack；FBC 把所有 stack 摊平成一条链（`first_block_cache.py:229-236`），对交错双流不感知。v2 要么支持要么继续拒绝。
5. **CP / TP 下的决策一致性与通信簿记（2026-12-16 已收口）**。v1 的 `similarity` 走 `all_reduce(AVG)`，v2 沿用该归约，命中判决标量在各 rank 逐比特一致；`V2Contract.reject_parallel` 已移除，CP/TP/hybrid 可在 per-block dispatch 上运行（实测见覆盖矩阵）。剩余风险是 stock surface 的并行轴默认放行（未知轴告警一次），以及未验证的模型/轴组合需继续按矩阵补真机臂。
6. **B 类 functor 的契约推断**是 v2 里最难的一块：探针能观测契约，但「把 single block 补成 double block 的契约」是改写，不是推断。diffusers 的 `TransformerBlockMetadata` registry（§11.2 第 3 条）表明这类元数据可以声明式维护，不必改写 forward。
7. **v1 与 v2 共存期的状态隔离**：context 命名、buffers、统计口径必须完全一致，否则 `summary()` 会给出无法比较的数字。
8. **单 block / 极小 stack 的边界**：FBC 在 N=1 时 `pop(0)` / `pop(-1)` 直接 `IndexError`（§11.3 第 6 条），v2 的游标需要显式处理。

## 9. v1 侧已落地的防错（v2 的前置保险）

v2 完成前，v1 的 auto 路径已加入六道检查，五道在探针侧、一道在源码侧（`auto_block_adapters.py::_check_loop_body_invariants`、`_check_loop_body_source`、`_unthreaded_streams`、`_infer_hidden_output_index`；`auto_probe.py::ProbeCall.scalar_kwargs` / `bound_scalar_args` / `object_kwargs` / `bound_object_args` / `positional_names` / `has_var_args`），外加一道运行时护栏（§9.3）：

| ID | 判据 | 拦住什么 |
|---|---|---|
| **D1** | 非流参数的 tensor id 跨 block call 必须恒定 | per-index tensor 参数（`kv_cache.get_layer(i)`） |
| **D2** | 标量参数（含位置参数）的值跨 call 必须恒定 | per-index bool / int / `None`（`block_all_perturbed`、`is_uncondtion`、`controlnet_residual`） |
| **D3** | 非 tensor 非标量参数的**结构 + 叶子 id 指纹**（`_object_fingerprint`）跨 call 必须恒定 | per-layer KV cache 对象（`kv_cache.get(i)`、`layer_cache`）、循环内被改写的同一个容器（FLUX.2 的 `kv_attn_kwargs["kv_cache"]`） |
| **D4** | 相邻 block 之间每条流都必须直传：下一个 block 收到的要么是上一个 block 返回的，要么就是上一个 block 收到的同一个对象 | block 之间的流变换（`torch.cat` / 残差加法 / 逐层重建 encoder 流），含单输出栈的 hidden 流与逐层切片的 encoder 流 |
| **D5** | AST 读 `forward` 的循环体，拦三类**无条件**语句 | 容器 mutating 方法与下标赋值（状态累积）、顶层 `continue` / `break`、第二个 module 调用 |
| **D6** | 每条演进中的流都必须落在 wrapper 实际穿线的槽位上（`_unthreaded_streams`） | 槽位外的第二条演进流（LTX-2 的 `audio_hidden_states`）会被冻结成第 0 层的值；hidden 不在 block 第 1 位置形参、或关键字传入的 encoder 槽与第 2 位置形参错位（未打 functor 的 LTX-2） |

**流是运行时发现的，不是只按名字写死的**（`_chain_stream_names`）：一个参数只要在某个 pair 上是「block i 的输出直接成为 block i+1 的输入」就算流，LTX-2 的 `audio_hidden_states` 由此被识别出来。`hidden_states` / `encoder_hidden_states` 则始终按名字算流，D1–D3 一律豁免它们，改由 D4 追踪链路——所以恒定的 `encoder_hidden_states` 不会被误拒，而逐层重建的（Bria-Fibo2 的 `encoder_hidden_states[:, bundle_index[layer_id]]`）会被 D4 拦住。**被识别出的流还要过 D6**：能被发现不代表 wrapper 穿得下去。

**D3 为什么比 id**：容器重建与容器改写都骗得过 `id()`。Joy-Image 每层新建 `image_rotary_emb=(vis_freqs, txt_freqs)`（两个 tensor 在循环外算好），`id()` 每次不同 → 误拒；FLUX.2 循环外建 `kv_attn_kwargs`、循环内在 `if` 守卫下写 `kv_cache`，`id()` 每次相同 → 漏报。指纹 = 结构 + 叶子 id，两者都能分开，且**没有深度上限**（自引用容器用当前路径的 `visited` 集合切断，早期版本的深度上限会让 ≥5 层的重建误拒、原地改写漏报）。指纹必须在 pre-hook 当刻生成（事后算就只剩 dict 的最终状态），且遍历到的每个叶子都要进 `refs`（循环丢弃的旧值否则会把 id 让给下一个对象）。dict 的键同样取指纹，所以张量键按身份比较、插入顺序不影响结果。

**D6 为什么必须有**：wrapper 把 block 列表换成单元素后按 `block(hidden_slot, encoder_slot, *args, **kwargs)` 位置重调（`pattern_base.py:121-138`），`Pattern_3_4_5` 更只穿 hidden 一个槽、其余 `*args` 原样透传并丢弃第二输出（`pattern_3_4_5.py:21-37`）。所以「参数在演进」不等于「wrapper 能把它穿下去」：槽位外的演进流折叠后每层都拿第 0 层的值，而且**不报错**。LTX-2 正是这条——官方 adapter 用 `Pattern_0` + `LTX2PatchFunctor`，functor 把 block 调用改写成位置传参，让 audio 流落在 wrapper 的 encoder 槽上（`functor_ltx2.py:113-116` 写明上游全关键字调用「cannot satisfy the wrapper's positional contract」）。判据因此是「演进流 ⊆ 实际穿线的槽位」，而不是「有流就豁免」。

**槽位与位置形参**：wrapper 是位置重调，所以关键字传入的槽位只有在该形参同时是 block 的第 1 / 第 2 个位置形参时才会落对；否则要么重复绑定报 `TypeError`，要么把值递给另一个形参。`_unthreaded_streams` 因此同时校验这两点。

**D5 只认真正的 block 循环**：`_uses_loop_target` 要求循环体调用了循环变量（或把它作为实参交给 checkpoint 之类的调用）。`for i in range(len(self.blocks)): masks[i] = ...` 这类只读栈长度的辅助循环不算 block 循环，它的下标赋值不能算到栈头上。

实测六者均能拦住此前静默放过并产生错误结果的用例（全部为合成 fixture，真实模型未跑）。复现命令：

```
conda run -n cdit python -m pytest tests/api/test_auto_block_adapter.py -q
```

`tests/api/test_auto_block_adapter.py` 与 `tests/api/test_cache_v2_auto_guards.py` 由 `cache-v2-tests.yml` 在 PR/push 到 `main` 时运行（`test_cache_v2_models.py` 在 `model-cache-cpu-tests.yml`），本地合入前仍建议手工跑一遍。

**两条容易被忽略的判据**：

- **「未绑定」本身是一个取值**。D1–D3 的台账按 `_received_argument` 取值，`None`（该层根本没传）与其它值并存即判 per-layer——否则「只给一半层传某实参」会被台账吞掉（Bria-Fibo2 的近亲形状）。
- **单输出栈的 encoder 槽落不到 block 的 encoder 形参时推 `Pattern_3` 而不是拒绝**（`_encoder_slot_binds`）。`StableAudioDiTBlock` 第二个位置形参是 `attention_mask`、encoder 走关键字，绑槽会把 encoder 塞进 `attention_mask`；`Pattern_3` 只穿 hidden、其余原样透传，与上游调用同构。

**判据适用边界**：

| 参数种类 | 判据 | 看不见什么 |
|---|---|---|
| tensor | id | 就地变异（`*=` / `add_`） |
| 标量（`None` / bool / int / float / str / bytes） | 值 | —— |
| 其他对象 | 结构 + 叶子 id 指纹 | 叶子内容被就地改写 |
| 流（`hidden_states` / `encoder_hidden_states` / 运行时发现的第二条流） | 跨 block 的对象恒等链 + 必须落在 wrapper 穿线的槽位 | 逐层重建但内容相同 |

### 9.1 三条被 review 纠正的前提

**其一：循环体执行一次，不是零次。** 第一版 D5 判的是「循环内首次绑定的名字被 block 使用 → 塌缩后 `NameError`」。wrapper 只替换属性（`cache_adapter.py:1005-1017`），`original_forward` 照跑，所以名字一定已绑定。这条判据误拒了两个塌缩前后完全等价的真实模型：

- Cosmos 的 `controlnet_residual = controlnet_block_index_map.get(block_idx)`，默认 `{}` → 恒为 `None`；
- Qwen-Image-2.1 的 `layer_cache = kv_cache.get_layer(i) if kv_cache is not None else None`，`kv_cache=None` 时恒为 `None`。

正确说法是「该名字的**取值**随迭代变化，但只算了一次」，这是 D1/D2 的运行时职责。删掉静态判据并补上位置标量记录后，两个误报消失，真正危险的情形仍被 D1/D2 拦住。

**其二：per-layer KV cache 既不是 tensor 也不是标量。** 第一版 D1/D2 只比较 tensor id 与标量值，于是 Qwen-Image-2.1 的 `layer_cache`、Wan-Animate-2 的 `kv_cache.get(idx)`、Sana-WM Refiner 的 `kv_cache.get(i)` 全部逃逸——这些正是 cache-dit 自己的 functor 注释写明「collapses to colour noise instead of raising」的情形。补上对象比较（D3）后这一类被拦住；比较口径随后从「对象 id」升级为「结构 + 叶子 id 指纹」，原因见上一节。

**其三：流参数按名字豁免 D1–D3，所以它的逐层变化只能由 D4 兜住。** 早期版本用「block 输出个数」代理「流未被改动」（单输出 block 不返回的流跳过链检查），于是 LTX-2 的 2 输出 + 恒定 `encoder_hidden_states` 被误拒，Bria-Fibo2 的单输出 + 逐层切片的 encoder 流被漏报。判据改为「下一个 block 收到的是上一个 block 收到的同一个对象，或上一个 block 的返回值」。绑定为 `None` 与未绑定必须分开，否则 `injection_layer_ids=[0]` 这类配置下 None↔tensor 的切换会整段漏报。

### 9.2 D5 的边界

- **只拦循环体顶层（无条件执行）的语句**。被 `if` 守卫的 per-layer 效果可能属于探针从未走到的分支——FLUX.2 只在传入 KV cache 时写 `kv_attn_kwargs["kv_cache"]`，Wan-Animate-2 只在 uncond CFG 分支 `continue`——静态拒绝会误杀默认路径正确的模型。**这一类由 D1/D3 的张量 id 与容器指纹比较在运行时覆盖**：探针走到该分支时，逐层不同的 KV cache 会被 D3 拦住。
- **分支内的累积语句 D5 不判，也没有任何门禁兜住**（v2 路径例外：`_check_v2_loop_body_accumulation` 会下探 if/for/while/try 分支，拦截循环后消费的累积）。HunyuanDiT 的 `skips.append/pop`、Wan-VACE 的 `control_hidden_states_list.pop()` 都在 `if` 里，D5 对它们一条违规都报不出来；若累积值不进任何 block 实参、循环后才消费，D1/D4 也留不下痕迹。**v1 下探是刻意的**：`if index == 0:` 这类分支在折叠后与原始完全等价，下探会误拒。
- **不判 per-index 参数**（D1/D2/D3 的职责）。
- **流不按「block 是否返回它」豁免链检查**。D4 判的是「下一个 block 收到的是不是上一个 block 收到的同一个对象（或上一个 block 的返回值）」，与输出个数无关：block 不返回某条流但循环也没碰它 → 折叠不丢东西（LTX-2）；block 不返回它而循环逐层重建它 → 折叠后每层都拿第 0 层的值（Bria-Fibo2）。
- **拿不到源码或找不到循环时的降级分 v1 与 v2**（2026-12-28 更新）：v1 D5 探针仍为 `logger.info`（不拦）；ModuleDict 栈（`self.mode_blocks["image"]`）与切片迭代（`self.blocks[:n]`）也能被识别。v2 的 `_check_v2_loop_body_accumulation` 在找不到 `for`/`while` 块循环（包括只有 ListComp 推导式或循环在外部 helper 方法里）时，由 `logger.info` 升为 **`logger.warning`** 并明确提示推导式/外部 helper 循环不在静态覆盖内，返回空 `read_names`（即无 watched 输入），**不拒栈**。有 block 循环但无违规时返回 `_loop_read_names(loop)` 的并集供 v2 运行时 watch 使用。另外注意 `ast.walk(loop)` 会遍历 `For` 根节点本身，因此循环体内未平铺转发给 `block(...)` 的普通参数名（含循环常量开关）也会进 `read_names`（偏安全方向）；平铺实参（`forwarded=True, per_layer=False`）与 `*args/**kwargs` 不进。

### 9.3 探针只跑一次的运行时护栏（v1 `_install_probe_guard` vs v2 `auto_switch_inputs`）

探针只跑一次，所以「探针没走到的分支」是真实缺口：FLUX.2 的 `kv_attn_kwargs["kv_cache"]`、Qwen-Image-2.1 的 `layer_cache`、LTX-2 的 STG mask、Sana 的 controlnet 残差都挂在可选参数上，装好 adapter 后再打开那个开关就会静默错图（2026-12-28 在 toy 模型上实测：探针 `gate=None`、运行时开 `gate`，基线 auto v2 静默复用命中输出，最大绝对误差达 **34.5**）。

v1 与 v2 的护栏自 2026-12-28 起分道：

- **v1（抛错护栏 `_install_probe_guard`）**：维持原语义。`_resolve_probe_guard` 在 `_is_patched` 或无 `read_names` 时返回 `None`，否则调共用的 `_resolve_watched_parameters` 计算监视名单；命中「探针关、运行开」时在 transformer `forward` 前**抛错**，提示改传 `probe_inputs` 或手工指定 adapter。生命周期与 v1 缓存一致（`maybe_release_hooks` 摘除、`mock_transformer` 装回、`reinstall_probe_guards` 回放）。`_is_patched` 的 transformer 不装护栏。
- **v2（`auto_switch_inputs` 单拍强制全算，不抛错）**：v2 保留 stock loop，探针关运行开的可选 per-layer 参数不再抛错拒服，而是把 `_resolve_watched_parameters` 得到的参数名单存到 `BlockCoordinator.auto_switch_inputs`（非 auto 手写 adapter 默认空元组 `()`，行为不变）。探针与运行时共用 `v2/contracts.py` 的 `switched_on` 谓词（`None`/`False`/`0`/`0.0`/`""`/空容器为 off；tensor 与非空对象为 on；`_switched_on` 委托给它）。每次 `begin()` 在普通门控判定后遍历 `sorted(self.auto_switch_inputs)`：若 `switched_on(inputs.get(name))` 为真，追加 `force_compute` 原因、`preserve_history=False`（并清残差 buffers），通过 `logger.warning` **每个 coordinator 只告警一次**（含「同时清掉 CFG 另一分支残差历史」提示）；当拍所有块全算、不命中，后续拍恢复普通残差阈值判定（残差重建需若干全算拍自然收敛）。为此快照 `_clear_residual_history()` 必须在快照之后执行，保证异常回滚也能恢复到 pass 前状态。监视名单同样在探针时定稿（`_probe_switch_inputs` 按 `transformer` 下标存入 `self._auto_v2_switch_inputs`），`_install_probe_guard` 本身仍仅 v1 安装。

**监视名单在探针时定稿**（`_resolve_probe_guard`），重装只回放：缓存会把 `transformer.forward` 换成 wrapper，届时再推导只会读到 wrapper 的源码，别名解析（Cosmos 的 `controlnet_block_index_map`）会静默失效。护栏的生命周期与缓存一致——`maybe_release_hooks` 摘掉它（此时循环每层都跑，拒绝没有意义），`mock_transformer` 装配缓存后再装回来；`reinstall_probe_guards()` 只按存好的名单重新注册 hook。`_is_patched` 的 transformer 不装护栏：functor 已把 per-layer 工作搬进 block。

不选「warn 后降级为不缓存」是因为降级需要动 context 生命周期，blast radius 远大于报错；不选「静默 warn」是因为那等于保留错图。

**已知缺口**：

- 循环写在闭包、`@staticmethod` 包装的方法或 accelerate 的 closure 里时 D5 仍看不到（`_stack_methods` 扫的是 `forward` 与类 MRO 上的普通函数）。`enable_model_cpu_offload` 下读到的 `forward` 是 accelerate 的 closure，同样静默失效。
- **循环在 `forward` 内、但迭代对象是局部别名或方法返回值**时 D5 也看不到：`blocks = self.transformer_blocks; for block in blocks:`、`blocks, raw_blocks = self._split_block_list()`（cache-dit 自有的 `causvid/transformer.py:542,553`、`longlive2/transformer.py:672`）。
- 就地变异（`hidden_states *= s`、`x.add_()`、`x.copy_()`）对象 id 不变，D3/D4 都看不见，D5 的 mutating 方法表也不含下划线方法。
- 指纹只看容器结构与叶子身份，不看叶子内容：容器里的 tensor 被就地改写仍会漏报。
- 流参数逐层重建但内容相同仍会被 D4 拒（与 D3 对容器的指纹口径不对称）；当前 diffusers 语料无此实例。

## 10. 参考

- v1 装配：`src/cache_dit/caching/cache_adapters/cache_adapter.py:981-1114`
- v1 判定与缓冲：`src/cache_dit/caching/cache_contexts/cache_manager.py:1076-1370`
- v1 block 模板：`src/cache_dit/caching/cache_blocks/pattern_base.py`、`pattern_3_4_5.py`
- Normalize Pass 清单：`src/cache_dit/normalization/passes/`（旧 v1 兼容 wrapper：`src/cache_dit/caching/v1/lowering/__init__.py`）
- 稳定性基线：本 skill 的 `references/caching-stability.md`
- 扩展点：本 skill 的 `references/extension-points.md`

## 11. diffusers cache 设计的借鉴与避坑

diffusers 已有 6 个 cache hook（`hooks/{first_block,faster,mag,sea,taylorseer,text_kv}_cache.py`）。其中 **`FirstBlockCache` 就是一个逐 block 实现**，是 v2 唯一的直接对照物；`SeaCache` / `MagCache` 是更晚的迭代版，工程质量更高。以下结论均来自源码核验，路径相对 `/workspace/dev/vipshop/diffusers/src/diffusers/`。

### 11.1 逐 block 调度已被验证可行（FBC）

| FBC 的做法 | 位置 | v2 对应 |
|---|---|---|
| 每个 block 替换 `forward`（`ModelHook.new_forward`），**`ModuleList` 与 `transformer.forward` 都不动** | `hooks/first_block_cache.py:241-246`、`hooks/hooks.py:238-240` | §6.3 `installer.py` |
| **leader / follower 分工**：只有 head 持有探针与阈值，follower 只读一个共享 bool | `first_block_cache.py:65-142` vs `:145-190` | §2.2 只有 `cursor.index == Fn` 才 `decide` |
| **在「跳过起点」就地重建**，被跳过段一律恒等返回 | `first_block_cache.py:94-116`（head 重建）、`:183-190`（follower 返回输入） | §3.2 `skip_value` / `skip_encoder` |
| **隐式陈旧度自限**：命中时不更新探针，连续命中让 diff 单调上涨自动回到 compute | `first_block_cache.py:94-125` | 可作为显式 `max_continuous_cached_steps` 的兜底 |

FBC 的残差数学与 v1 `similarity()` **同式**：`diff = |r_t − r_prev|.mean() / |r_prev|.mean()`（`first_block_cache.py:139-142` ↔ `cache_manager.py:940-965`）。FBC 等价于 **Fn=1 / Bn=0** 的特例。

### 11.2 值得直接借鉴的工程设计

| # | 借鉴什么 | diffusers 依据 | v2 落点 |
|---|---|---|---|
| 1 | **`CacheContext` 显式传 step 边界**：pipeline 用 `cache_context(name, step_index=, sigma=, timestep=, num_inference_steps=)` 传入，进入时广播、退出时清空 | `hooks/hooks.py:35-60`、`models/cache_utils.py:180-195` | §3.3——把 (b)「pipeline 显式 reset」升级为**首选**，(a) 仅作 transformer-only 兜底 |
| 2 | **`StateManager` 按 context 名分槽**（`"cond"` / `"uncond"` / `"cond_uncond"`），取代 v1 的 `cfg_cached_steps` 平行字段 | `hooks/hooks.py:63-92` | §3.1/§3.2 |
| 3 | **`TransformerBlockMetadata` + 中心化 registry** 声明 block I/O 契约（25 个模型、3 个字段），`_get_parameter_from_args_kwargs` 兜住 kwargs / positional | `hooks/_helpers.py:25-51`、`:173-412` | §5 B 类 functor 的替代；v2 应内建 `BlockContractRegistry`（探针可自动生成首次声明） |
| 4 | **`gate_key = (step_index, sigma)` 去重**：同一 step 内 N 个 block 都问「要不要算」，只让第一个决定 | `hooks/sea_cache.py:189-191` | §2.2——v1 是「一次 forward 一次决策」所以没暴露，v2 必然遇到 |
| 5 | **分布式决策同步**：`all_reduce(MAX)` 双票，**分歧即全算并 reset 轨迹** | `hooks/sea_cache.py:438-450`、`:706-715` | §6.4——v1 只写了 `similarity` 走 `all_reduce(AVG)`，分歧处理缺失 |
| 6 | **fail-open 哲学**：十几处异常路径全部降级为「全算」并 `warn_once`，不抛 | `hooks/sea_cache.py:174-180`、`:507-584`、`:640-698` | §8 风险；应单开「fail-open 与诊断」原则，对齐 v1 的 R06/R07/R08 教训 |
| 7 | **`@torch.compiler.disable` 只包判定函数**，block 本体照常进图 | `hooks/mag_cache.py:184`、`:300`；`first_block_cache.py:133` | §6.4——缓解「图断裂从每 step 1 次变 N 次」 |
| 8 | **`functools.update_wrapper(partial(...), forward)` 保签名**，否则 `inspect.signature` 变成 `(module, *args, **kwargs)` 破坏 `torch.export` | `hooks/hooks.py:236-240`（有注释与回归测试） | §6.3——v2 的 `install()` 骨架**目前缺这一步** |
| 9 | **`unwrap_module` 取真实类**：`torch.compile` 后 `module.__class__` 是 `OptimizedModule`，必须走 `_orig_mod` | `first_block_cache.py:74,153`、`utils/torch_utils.py:122-124` | §6.3——与「同步 `_old_forward`」同类问题 |
| 10 | **注册后必须让上层缓存失效**：`invalidate_child_registries_cache()`，否则 `cache_context` 的子 registry 缓存看不到新 hook（issue #14037） | `models/cache_utils.py:113`、`hooks/hooks.py:298-333` | §6.3——v2 的 installer 必须复制这条隐藏契约 |
| 11 | **契约测试 mixin**：enable/disable 状态、double-enable 报错、hook 数归零、context 隔离、reset 幂等，跨 40+ 模型类复用 | `tests/models/testing_utils/cache.py:62-324` | §7.3——正对「维护面随模型数线性增长」 |

### 11.3 必须避开的坑

| # | diffusers 的坑 | 证据 | v2 该怎么做 |
|---|---|---|---|
| 1 | **卸载后 `forward` 变成永久实例属性**（从不用 `del`），之后任何类级 patch 都不再生效 | `hooks/hooks.py:238-240`、`:261-266` | §6.3 应写明「恢复是**删除实例属性**，且 `_old_forward` 存在时优先恢复它」——这是 cache-dit R02 的镜像问题 |
| 2 | **`_child_registries_cache` 是正确性雷**：先 `cache_context` 再注册子 hook，缓存陈旧 → context 永远到不了新 hook → **静默失效** | `hooks/hooks.py:312-333`，issue #14037 | installer 必须在 wrap 之后让所有缓存过的路由表失效，且要有红测试 |
| 3 | **cache × offload / CP 无顺序契约**：嵌套顺序完全由注册先后决定，跳过 block 时内层 hook 的 pre/post 是否执行未定义 | `hooks/group_offloading.py`、`context_parallel.py:103-117` | §6.4 应显式规定「跳过 = 跳过 block 计算，但 offload/CP 的簿记必须仍然执行」并给测试 |
| 4 | **共享 hook 实例不安全**：`hook.fn_ref` 是单属性，同一实例注册到两个模块会互相覆盖 | `hooks/hooks.py:103`、`:242` | `install()` 应断言「一个 coordinator ↔ 一个 stack ↔ 一组独立 wrapper」 |
| 5 | **`apply_*` 幂等性不一致**：只有 MagCache 先 remove 再 register，其余直接撞重名 `ValueError` | `hooks/mag_cache.py:448-450` vs `hooks/hooks.py:206-210` | §4 应把「apply 幂等」写成显式契约 |
| 6 | **单 block stack 边界缺失**：FBC 直接 `pop(0)` / `pop(-1)`，N=1 会 `IndexError` | `first_block_cache.py:235-236`（MagCache 专门写了单 block 分支 `:424-430`） | §7.3 必测矩阵加「N=1 / N=2 stack」 |
| 7 | **reset 责任在调用方**：自定义 pipeline 不调 `_reset_stateful_cache()` 就静默复用上一条 prompt 的 cache | `models/cache_utils.py:175-178`、文档只有一句提醒 | §3.3——step 边界若交给 pipeline，必须同时提供**自动护栏**，不能只靠文档 |
| 8 | **FBC 契约写死** `"hidden_states"` / `"encoder_hidden_states"`，无视 `TransformerBlockMetadata` 的参数名字段 | `first_block_cache.py:79,158,161` | v2 用 metadata，不要写字面量（Cosmos3 的 `gen_seq`/`und_seq`、Kandinsky 的 `visual_embed` 会直接挂） |
| 9 | **CP 下 FBC 无 `all_reduce`**（`.item()` 本地判决），各 rank 判决可能分叉 | `first_block_cache.py:139-142` | 借鉴 SeaCache 的双票同步（§11.2 第 5 条） |

### 11.4 外部约束：diffusers 已把 cache-dit 写进官方文档

`docs/source/en/optimization/cache_dit.md` 对外承诺了 cache-dit 的字段名与默认值（`Fn_compute_blocks` / `Bn_compute_blocks` / `residual_diff_threshold` / `max_warmup_steps` / `TaylorSeerCalibratorConfig` / `enable_separate_cfg`），并写明「先 `enable_cache` 再 compile」。§4 的 API 兼容契约表应把这篇文档列为外部承诺面。

## 12. 实现状态：Normalized-v2 全量迁移与 CPU 验收

当前实现选择 `DBCacheConfig(mode="v2")`（别名 `block`）；非 auto 默认仍是 v1，auto 未指定模式时
默认 v2，显式 `mode="v1"` 保留旧行为。v1 的全部 `PatchFunctor` 与 `caching/v1/lowering` 兼容层保留，
v2 不调用它们，也不静默回退。非 auto 的全局默认切换至少等到 cache-dit v2.0.0 再评估；除已明确
out-of-scope 的项外，剩余问题主要是测试覆盖/验证缺口。18 个旧
functor 族已全部迁移为注册在 `cache_dit.normalization` 的 `v2-normalized` surface：

- **surface 是权威契约**：`NormalizedModelContract` 同时携带 stream/output、readonly、
  conditional-skip、`force_compute_*`、`auxiliary_*`、geometry、KV 模式/refresh 字段及
  `allowed_parallel_axes` / `required_passes_by_axis`。非 stock surface 存在时 `BlockContract` /
  `BlockCoordinator` 全部读 surface 字段；legacy `V2Contract` 只作 stock fallback，非默认且冲突时由
  `validate_surface_compatibility()` 拒绝。
- **自动挂载**：`attach_v2_normalization()` 按精确 `ModelTargetSpec` 挂载 recipe；`BlockAdapterRegister`
  与 adapter `__post_init__` 均调用（已有显式 recipe、显式冲突契约（保持调用方契约并告警）、
  `_is_patched` 或混合/未注册 target 的模型跳过挂载）。HiDream/BriaFibo/WanVACE/WanAnimate2 等
  `v2_normalization_required` adapter 若未能挂上对应 surface，会写入 `v2_unsupported_reason`
  并在 v2 安装时 fail-closed 拒绝，而不是静默退回默认契约。`_is_patched` 的 transformer 只有在其
  重写由并行 planner 安装且 adapter 显式声明 `v2_parallel_patch_safe=True`（当前仅 Wan-Animate-2）
  时放行；部分 transformer patched、缺少并行标记、或 `v2_normalization_required` 且未声明 safe
  的混合/已 patch 模型同样 fail-closed。Qwen-Image 2.1 仍按 requested parallel axes / 已有
  record 选择 `qwen_image21.cp`。
- **v2 pass 约束**：`topology="preserve"`、`state_dict_policy="unchanged"`、不得设置
  `_is_patched`；`apply_v2()` 不新增注册 module/buffer，不复制旧 v1 的 `state_dict` delta。
- **metadata-only surfaces**：DiT、Flux、Chroma、Cosmos3-Omni、HunyuanDiT、QwenImage-ControlNet、
  BriaFibo2、LTX2/Echo、ZImage-ControlNet、Ernie-Image、SANA-WM Refiner、GLM-Image 声明流名/输出槽位/
  辅助/KV/几何语义，不改 forward。
- **真实 canonicalize pass**：HiDream/BriaFibo 把 loop 内 stream 拼接、逐层 text projection 等下沉为
  显式 outer block forward；WanVACE 把可变 `control_hidden_states_list.pop()` 改为按层索引 dict；WanAnimate2
  保持 per-layer KV 与 CFG layer-9 条件跳过并将 CP 作为 pass；MotifVideo CP 把 sliced stack 拆为
  tuple block 视图并安装 CP 布局。HiDream/BriaFibo/WanVACE 的常规 pass 因此真实命中
  （`cached_steps>0`、`forced_compute_passes==0`）。仍按 surface 强制全算的只剩特殊输入/模式：
  ControlNet samples（`flux/chroma/hunyuan_dit/qwen_image_controlnet/zimage_controlnet`）、GLM
  `write`、WanAnimate2 `extract`、SANA capture、LTX2 STG/auxiliary/geometry 等。
- **并行轴显式且 fail-closed**：18 个 v2 surfaces（17 自动挂载 + Qwen21 显式）都显式声明
  `allowed_parallel_axes`（无支持即 `frozenset()`；未知并行配置在空集 surface 下直接拒绝，非空集
  surface 告警并校验可识别轴），`required_passes_by_axis` 只允许在 allowed 轴内声明；Qwen21/WanAnimate2/MotifVideo
  的 CP pass 由 planner 通过 `ensure_parallel_normalization()` 安装（CP pass 声明 `requires` 对应 surface pass），
  normalized 模型不再走 legacy PatchFunctor，unnormalized/stock 模型保留原 fallback。

验收不依赖真实权重：`tests/api/test_cache_v2_normalized_passes.py` 覆盖全部 18 个 surface 的生命周期
（注册、surface/pass 字段、legacy→v2 绑定、无 `_is_patched`、state_dict keys 不变、disable→enable 可重入、
explicit axes 与未知轴边界、scheduling field 优先级/冲突校验、显式契约冲突挂载、CP pass `requires`），
并对 basic/stream/state harness 族断言 `mc=0` 与 stock 逐比特、真实命中计数、auto eager/deferred
（含 HiDream/WanAnimate2 canonicalizing surface）与 v1 auto 探测流名隔离；其余族行为由
`test_cache_v2_{basic,kv,stream,state}_functors.py` 与 `test_model_normallization_passes.py` 覆盖。
完整 API 回归必须从仓库根目录运行，避免工作区同名源码目录遮蔽已安装包；真实权重 E2E 仅 FLUX.1-dev /
Qwen-Image-2.1 有本地权重时按覆盖矩阵补测，其余模型按 ModelScope 下载流程尝试补测；无法下载权重时，
CPU tiny 模拟/契约守门测试就是所有模型（v1/v2）的最低覆盖基线。

### compile 状态（2026-12-15）

- `BlockCoordinator.dispatch` 拆为 `_prepare_dispatch` / `_finish_dispatch`，由 `BlockDispatchHandle`
  经模块级 `@torch.compiler.disable` `prepare_block_dispatch` / `finish_block_dispatch` 调用；`encoder`
  作为准备返回值显式传给 finish，不再用 coordinator 实例状态。installer wrapper 只持有 slots handle
  与 captured `original_forward`，计算调用在被 trace 路径中。
- `tests/api/test_cache_v2.py` 新增编译回归（纯 CPU、`backend="eager"` 只验 Dynamo trace/`is_compiling()`，
  CPU CI 无 GPU 依赖）：全 6 个 pattern × regional/whole-module、list 输出、pending/post-install compile、
  `mc=0` 逐比特（regional/whole）、12 block × `recompile_limit=8` 交替命中/计算不退回 eager、输入随步变化。
  完整 v2 CPU 矩阵 170 passed（含 18 个 compile 相关）。
- GPU 默认 inductor E2E（`.tmp/v2_compile_accept/`，6/7 号卡，warmup=2 repeat=3，1024² 默认步数）：
  FLUX.1-dev 28 步 v2+compile 8.80s vs v2 eager 9.85s（−10.7%，复跑 8.81s）；Qwen-Image-2.1 40 步
  5.73s vs 6.38s（−10.2%，复跑 5.72s）；两模型 v2+compile 的 `Cache V2 Stats` 与 v2 eager 完全一致
  （`cached_steps>0`、`compute<dispatch`）；无 cache 的 compile-vs-eager 差异与 v2 compile-vs-eager 差异
  同量级（PSNR 基线），且同配置复跑逐像素一致。
- 仍需注意：逐 block 不同 tensor shape 的栈可能按 shape 特化，耗尽 `recompile_limit`（默认 8；CLI 抬到
  1024）后静默退回 eager；`fullgraph=True` / CUDA Graph 在 v1 下也难支持，不是 v2 专属缺口，当前与未来均不作为支持目标，保持拒绝/明确报错。
- SoftCache 不在 cache v2 支持范围（transformer-level padded calls + live scheduler regridding）；
  v2 显式拒绝，v1 路径保持现状，后续不再讨论对 v2 的支持或改造方向。
- 后续覆盖性支持与测试矩阵（CP、TP、USP、CP+TP、量化、layerwise offload、更多模型 E2E）见
  `references/cache_v2_coverage_matrix.md`。
