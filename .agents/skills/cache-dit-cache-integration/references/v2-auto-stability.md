# Cache v2 / AutoCache 稳定性复核与修复版本化记录（issue #1595）

> **日期**：2026-12-28  
> **基线**：`origin/main` = `origin/dev` = `43297751`（已含 #1508、#1510、#1551、#1583、#1587）  
> **修复分支**：`fix/cache-v2-auto-robustness-1595` → 目标 `main`，PR 正文 `Refs #1595`（不自动 close issue，因为 issue 中还包含未在本 PR 完成的 P2/中期项）  
> **配套阅读**：`references/caching-stability.md` §12（R 编号增量状态表；§1–§11 为历史基线快照不改动）、`references/cache_v2_coverage_matrix.md`（已同步 83/19/64 等实测计数）、`docs/user_guide/CACHE_API_V2.md`、`CACHE_API.md`、`OFFLOAD.md`、`CLI.md`、`RAY.md`。  
> **公开仓合规提醒**：本文件及本 PR 所有新增行、commit message、PR 正文均不得提及内部业务库名或内部模型代号（对外引用 4B/9B 变体统一写「FLUX.2 4B 变体」「FLUX.2 9B 变体」或类名 `Flux2Transformer2DModel`；4B/9B 专有 pipeline 类名含代号，也避免写进文档）。运行真实 4B 模型的脚本放在 gitignored 的 `.tmp/` 下。

## 1. 复核方法与总体结论

对 issue #1595 的全部条目按「当前 HEAD 源码核查 + issue 附录脚本原样重跑 + 独立数值仿真 + 最小红测试 + 真机对照」逐项复核：

- issue 附录 A 的 7 段复现输出在基线 `43297751` 上**逐字节一致**，B1–B6 与 R19 在基线全部真实存在。
- issue 的路线图方向整体合理，但**多处字面改法会引入新 bug 或破坏既有测试**，且有若干事实判断已过时或被本次实测证伪。本次 PR 只落地经过红→绿证明与独立 Review-Plan 审核确认的 P0 与高价值 P1 项，未硬塞中风险重构。
- 三个并行 `Review-Plan` 审核（生命周期/数值、API/auto/兼容性、测试/CI/规范）提出的关键拦截点全部被吸收（见 §3、§7）。

## 2. issue 声明逐项复核结论总表

| issue 条目 | 复核结论 | 关键证据 / 修正说明 | 本 PR 处理 |
|---|---|---|---|
| B1（跨请求 refresh 晚一拍、相位漂移） | **成立**（v1/v2 persistent 共享） | `num_inference_steps` 默认在 `CachedContext`/`BasicCacheConfig` 为 None；非 None 时原判据 `current_step = get_current_step() >= num_inference_steps` 在 pass 进行中才成立，导致第 N+1 轮首 pass 仍用旧 context。非 persistent `pipe()` 因每次 `pipe()` 调 `reset_context` 免疫 | **修**（pre-pass `executed_steps >= num_inference_steps` + sep pair 起点对齐，见 §3.1） |
| B2（请求 2 首 pass 误命中陈旧 Bn / 跨请求冷启动） | **成立**（含 separate CFG） | B1 的直接后果；另 `num_inference_steps=None` 时 persistent 跨请求从不自动刷新（R18 既有契约，`num_steps=None` 下 `ws=0, rdt=1e9` 第二轮 pass 0 可命中上轮 Fn buffer） | B1 修复覆盖显式 `num_inference_steps` 的 B2；`num_inference_steps=None` 保留 R18 契约并强化文档 |
| B3（Mn 中段异常撕裂 Fn/Bn，下 pass 假命中） | **成立**（v1/v2 共享） | 异常发生在部分 Mn 块已改写 buffer/残差之后，`executed_steps`/残差表未整体回滚，下一拍 `can_cache` 用撕裂状态判命中 | **修**（pass 快照 + 异常回滚，见 §3.2） |
| B4（separate CFG 异常重试奇偶互换） | **成立** | 基线复现 `retry A1 got=6001.5 (expected 121.5); next B1 got=161.5` | **修**（同一事务快照恢复 `tes`/`executed_steps` 与 CFG 分支状态） |
| B5（`refresh_context` 先提交 v2 非法配置） | **成立**（v2 特有；跨 context 亦无原子性） | 除 `Fn+Bn>=N` 外，`refresh_context` 传 `enable_softcache=True` 也先替换 context，下次 forward 才在 `BlockCoordinator` 抛错；多 context 时第 1 个已替换、第 2 个抛错会留下混合状态。对照 `mode="v1"` 切换在 `refresh_context` 当场抛错且不替换 | **修**（纯函数校验 + 两阶段构造/提交，见 §3.3） |
| B6（默认 `Fn=8` 与 `min_stack_blocks=4` 冲突） | **成立**（CPU + 真实 4B 权重双重证实） | 4B FLUX.2 模型（5 块 `transformer_blocks` + 20 块 `single_transformer_blocks`）：Python `Fn=8` + `auto=True`（`msb=4`）选两栈后因 `N=5, Fn+Bn=8` 抛错；`msb=8` 只选单流可跑。但 **`min_stack_blocks=4` 本身合理不应改回 8**（见 §8 与 §4.1） | **修**（预算自洽三段式，不改 `Fn`/`msb` 默认值，见 §3.4） |
| AST / 探针护栏补充（P1-A.1） | **成立且危害实证比 issue 描述更明确** | auto v2 原代码注释说「v2 保留 stock loop 所以不需要 guard」——但探针只跑一次，探针时 `gate=None`、运行时传 `gate` 非 None 的 per-layer 分支在基线 auto v2 会**静默少算命中**（toy 实测最大绝对误差 **34.5**，`torch.equal=False`） | **修**（`auto_switch_inputs` 单 pass 强制全算 + 清历史，见 §4.2） |
| R19（calibrator-only `ParamsModifier` 丢弃） | **成立，但范围比 issue 窄** | 只有「**单个 `ParamsModifier` 自身的 `_context_kwargs` 不含 `cache_config` 但含 `calibrator_config`**」时才在 `_modify_context_params` 被 `if "cache_config" in ...` 整块跳过。issue 附录把 deprecated `enable_cache(..., enable_taylorseer=True)` 也算进去**不成立**：顶层 `calibrator_config` 通道实测正常建 `TaylorSeerCalibrator` | **修**（`new_calibrator_config` 块 dedent，见 §3.5） |
| R20（FoCa 重入非幂等） | **当时代码层未改（2026-12-29 后续 S1/S2 专项已收口哨兵与探针守护，递归算法未改）** | 官方探针当时打印 `10.0 → 10.0, idempotent=True`（issue 写 `10→13` 过时），当时脚本无 assert 恒 exit 0。`FoCaState.approximate()` 末尾仍改写 `F_k/F_km1/k_step/km1_step`（`foca.py:234-237`），#1587 的 span 归一化只让那条全连续 `update` 序列恰好斜率抵消；随机混合 `update/approximate` 历史下同一步连调两次 `approximate` 有 **41.5%（4152/10000）** 不等（例 `-5.5215 → -0.4624`）。后续 2026-12-29 专项已加 `_last_approx_step` 同拍重调 warning（不改递归推进），`probe_foca_reentry` 改阻尼非共线场景并 assert 告警次数，`test_foca.py` 加同拍告警与主路径一次/步零告警守门（12 passed） | 当时结论：**不修**（主路径每步单次调用暴露面低；后续应先修探针断言再加随机历史守门）；**后续已按此方向落地哨兵+探针断言+守门测试** |
| R25（`maybe_refresh()` 无参抛 `ContextNotExistError`） | **成立** | `cache_manager.py` 原 `if cached_context is None: _context = self._current_context` 后没有 `elif`，继续落入 `else` 判断参数 `cached_context`（None）不在字典而抛错；`src/` 内唯一调用点显式传 `self._current_context` 掩盖了它 | **修**（改 `elif`，与 B1 同 commit） |
| R18（persistent `num_inference_steps=None` 跨请求不刷新） | **契约边界，非实现 bug** | 代码注释与 `CACHE_API.md` 已声明 persistent 需设步数或 `refresh_context`；B1 修复特意不破坏 `None` 语义 | 不改语义；文档再强化 |
| R15 / R17 | **v2 已解决 / v1 open** | R15：v2 硬拒 `Fn+Bn>=N`；v1 `pattern_base.py` 只 assert `Fn<=N`/`Bn<=N`（Mn 切片可为空，故意不加新硬拒）。R17：v1 `wan_vace.py`/`hunyuan_dit.py` functor 仍 `pop()`；v2 跳过 `patch_functor` 跑 stock loop | 保持 v1 兼容，不改 |
| HunyuanDiT v2 `skips`（issue §5.2 / P1-A.2 相关） | **issue 推断对 auto 过时；「层错位污染」是阶段性误判** | `skips.append/pop` 在 stock 循环体中、`block()` 外，跳过时照样执行 → LIFO 槽位数与槽位↔层索引与 stock 完全一致（真 `HunyuanDiT2DModel` 8 层实测 layer 7 拿到 `cur_outputs[0]`）。回放近似值替代被跳层隐状态是正常 DBCache 近似，不是错位。**auto v2 本来就由 `_check_v2_loop_body_accumulation` 硬拒**（`test_cache_v2_models.py` 断言该 `ValueError` 是现有 CI 守门），注册 adapter 走 `hunyuan_dit.v2` surface + `force_compute_inputs={'controlnet_block_samples'}` 正常命中且 `_assert_close` 通过 | **不改** HunyuanDiT 路径；文档写准「auto 预期硬拒、注册 adapter 正常」 |
| R05 / R12 / R14 / R22 / R27 | **R22 仍 open（v1-only）；R05 / R12 / R14 / R27 已于 2026-12-29 后续 S1/S2 专项收口**（R14 当时在本仓部分复核中，已在专项落地 `kwargs`/`v2_contract` 透传） | 详见 `caching-stability.md` §11.2/§12.4 更新行。R22 SoftCache 原地改 scheduler sigmas 不恢复（v1-only，v2 显式拒绝）仍不在范围内 | 当时不在本 PR 改（P2）；R05/R12/R14/R27 已由后续纯 CPU 专项收口，R22 保持不修 |
| R31 | 本 PR 时 **open**；**后续专项已落地 v2 DBCache 与 SeaCache 分支子组透传（条件触发，内建门禁未放开）** | 本 PR 复核时 v2 `coordinator` 不传 `process_group`、`similarity` 用 `comm_group`（None 时落 WORLD）。后续专项修复：`BlockCoordinator` 对 `cfg_size==2` 且 `_flat_mesh` 已初始化的配置自动传分支内 MP `process_group` 走 `cfg_parallel_similarity`，纯 CFG 零 collective；外来无 `_flat_mesh` 或 mesh 未初始化的 metadata 保留原 `similarity` 路径（保护下游 patch；未 patch 且未设 `comm_group` 的该类场景仍走原 WORLD 路径未修）。2026-12-29 起 SeaCache 在同样条件（`_flat_mesh.size()>1`）下改走 `seacache_cfg_parallel_similarity` 在分支 MP 子组归约，纯 CFG 与 `process_group=None` 路径及 `seacache_similarity`/`similarity` 签名不变 | 本 PR 未改；后续专项落地 v2 DBCache 与 SeaCache 分支子组部分（内建 `enable_cfg_parallel` 仍拒 v2；未初始化/外来无 `_flat_mesh` metadata 的 SeaCache/DBCache 回落及 v1 侧 sglang 预存在风险等 follow-up 见 `caching-stability.md` §12.4 R31 行） |
| R26 / 统计噪音 | **部分成立，机制已精确** | NaN/inf 进 `residual_diffs` 早被 R07 修掉（`add_residual_diff` 有 `isfinite` 守卫）；剩 `-0.0/-1.0/-2.0` 哨兵（注释明确含义）与 `apply_stats_hooks` 在 transformer 本体只挂最后一个 stack 的 context 两个口径。`num_steps=4` 跑 8 pass 只打 1 条 `Cache V2 Stats` 是 B1 相位漂移副作用，**B1 修好后恢复每 N 步一条** | `apply_stats` 非刷新读取改 `enter_context(target)`，不刷新不漏指针；多 stack `apply_stats_hooks` 汇总数值口径不改（2026-12-29 后续专项已在 `summary.py` 普通/CFG 分位数中剔除 `-1.0`/`-2.0` 哨兵与非有限值，全哨兵时保留表格与首列真实缓存步数整数、分位列填 `-` 占位（兼容 GPU CI `run_matrix.py` 解析），并在 docstring 写明多栈 transformer 行取最后安装 context 口径） |
| R29（`get_adapter` 纯只读性） | **现状确认** | `get_adapter` 会实例化 adapter、设 `v2_contract`/`_v2_normalization_attempted`、可能打 warning 或包 `FakeDiffusionPipeline`，但不改 `transformer.forward`、不设 `_is_patched`；随后 `enable_cache(mode="v2")` 成功 | 无需代码改动 |
| offload × v2「命中仍全量搬运权重，只省 kernel 计算」（§5.3.1 / P1-B.2） | **被真机实测证伪** | 命中拍跳过的 Mn 块根本不被调用，其内部叶子子模块的 offload onload pre-hook 不触发。4 种 offload 模式实测墙钟快 8.6–11.8×、H2D 大幅下降（见 §4.3） | **不改 offload 状态机**；补 CPU 计数测试与英文文档 |
| ComfyUI / `cache_stats` 出口（§6 相关） | **部分过时** | ComfyUI 集成代码在**仓根** `comfyui/runtime.py`（issue 只搜 `src/` 漏掉），它调用 `engine.cache_stats(logging=False)`；`RayPipelineEngine.cache_stats` **本来就已经** `ray.get` 聚合各 rank RPC 并返回 `list[dict]`。真正缺口：`RayParallelEngine` 与 `DiTTransformerWorker` 无 `cache_stats`、无跨 rank 一致性提示。另 `SERVING.md` 没有「exposed」字样且已写明无 per-request summaries | 补裸 transformer 侧 `cache_stats` + 非 CFG warn-once；不改 `SERVING.md` 与 serve HTTP 协议 |
| CLI / Ray / Wan2.2 preset（P1-C） | **部分成立，部分本就实现** | Wan2.2 preset 确实无条件覆盖显式 `ws`/`mc`（成立）。`_maybe_apply_ray_optimization` 对 `mode`/`auto`/`min_stack_blocks` 等的透传**本就正确**。`serve` 隔离靠非 persistent 每 `pipe()` `reset_context` + 单 `asyncio.Lock` + `n==1` 有效，B1/B2 在非 persistent serve 不触发；`_serve_locked_steps` 类锁步来自固定采样表/`steps_computation_mask` 而非 B1 | 修 Wan2.2 preset；给 Ray 透传补 pin 测试；不改 serve 协议与 `_serve_locked_steps` |
| P1-A.2 中「`unknown stack(s)` 报错附可用栈名」 | **已完成**（issue TODO 过时） | `auto_block_adapters.py` 原 `_unknown` 已附 discovered 与 rejected 名单 | 文档指出已完成；多 denoiser 补报告字段与文档澄清 |
| P1-A.3（deferred 探针改首 pass 被动观测，RFC #1515） | 方向合理但属中期架构重写 | 「pass 0 100% 全算」只在 fresh context 成立（fresh `ws=0, rdt=1e9` 实测 pass 0 全算、pass 1 起命中）；persistent + `num_inference_steps=None` + `ws=0` 的第 2 轮 pass 0 会命中上轮残留 buffer | **不进本 PR**（见 §7 备选判据） |
| P2.2 CI 最小补强 | 合理但受「不改 workflow」约束 | `test_normalization_qwen21.py` 实测可安全进 CI（14 passed，PyPI 0.43.0 无需额外依赖）。`tests/ray` 若进 CI 必须装 `ray` 防 `importorskip` 全 skip 假绿 | **不改 `.github/workflows/`**；新测试全部写入已在 CI 的现有测试文件 |

## 3. P0 修复设计与不变量

### 3.1 B1/B2（pre-pass 请求边界刷新）与 R25、`apply_stats`（必须同 commit）

1. `CachedContextManager.maybe_refresh`（`cache_manager.py`）：
   - 首段改 `if cached_context is None: _context = self._current_context ... elif isinstance(cached_context, CachedContext): ... else:`（修 R25）。
   - `getattr(_context, "_cache_dit_v2_refresh", False)` 的 `v2_mode_transition` 仍最先返回 True（假定 KV/mode 切换发生在请求边界）。
   - `num_inference_steps` 分支：仅 `num_inference_steps is not None and num_inference_steps > 0`；`pair_start = not enable_separate_cfg or _context.transformer_executed_steps % 2 == 0`；当 `0 < num_inference_steps <= _context.executed_steps and pair_start` 返回 `(True, "num_inference_steps")`。
     - **为什么不能只按 issue 字面写 `executed_steps > 0 and executed_steps >= num_inference_steps`**（实测证明）：
       - pre-forward 调 `set_context` 时 `mark_step_begin` 尚未跑，故 `executed_steps` 是「已完成 denoising 步数」；第 1 轮跑完 28 步后 `executed_steps == 28`，下一轮首拍 pre-forward 即满足 `28 >= 28` 立即刷新（零滞后）。
       - separate CFG 下 `executed_steps` 只在**奇数 `tes`**（一对 cond/uncond 中的第二次调用后）`+1`。pre-forward 时若刚跑完 cond（`tes` 为奇数、pair 中间），`executed_steps` 还没到 pair 完成点或恰好处于 pair 边界——用 `tes % 2 == 0` 门控确保只在 pair 起点刷新，绝不劈开 cond/uncond 对。
       - **幂等性**：刷新后新 `CachedContext` 的 `executed_steps == 0`，同一拍后续再次 `set_context`（或 `apply_stats` 若走 `set_context`）条件 `0 < N <= 0` 为 False → **天然不会二次刷新**，不需要额外 flag。
   - `force_refresh_step_hint` 分支：加 `hint > 0` 守卫；非 sep 保持原 `get_current_transformer_step() == hint - 1`（等价 `tes == hint`）；**sep 改判 `tes % 2 == 0 and tes >= hint`**（**注意：hint 单位是 transformer 调用次数，不是 pair 数！** Code-Review `cr-lifecycle` 抓到初版写 `tes == 2*hint` 把 hint 当 pair 数的 Blocker：仓内 Kandinsky S2V `kandinsky.py:116` 与 CausVid `causvid/pipeline.py:236` 的 chunk hook 都设 `hint = get_current_transformer_step() + 1`（单位 transformer 调用），写 `tes == 2*hint` 会让 12 次调用后的 `hint=12` 等到 `tes=24` 才触发，跨 chunk 陈旧命中，且旧测试写死 `num_inference_steps=steps` 被 B1 掩盖）。改后规则：偶数 hint（chunk 边界 `tes` 为偶）在 `tes == hint` 的下一 pair 起点立即刷新（与非 sep 时机完全一致）；奇数 hint 在跑完 `hint` 次 transformer 调用后的首个 pair 起点刷新（不早于请求位置、不劈开 cond/uncond）；`policy="once"` 在刷新后新 context 上把 hint 置 None，`"repeat"` 保留 hint 并在新 context `tes` 再次达到 `>= hint` 的偶数 pair 起点重触发。已在 CI 内 `test_cache_lifecycle.py` 补 `sep + num_inference_steps=None + hint=cts+1` 的红→绿 pin 测试。`num_inference_steps` 刷新与 hint 刷新在同一 `maybe_refresh` 中互斥返回。
2. **`pattern_utils.apply_stats` 是 `maybe_refresh` 的同 commit 硬依赖**（Reviewer-2 实测只改 `maybe_refresh` 不改 `apply_stats` 会有 43 个测试失败）：
   - 原因：原 `apply_stats` 在非刷新分支也调 `set_context(...)`，B1 改成 pre-pass 立即刷新后，在 post-forward 调 `apply_stats` 会当场触发新一轮刷新、把 `_current_context` 偷换成新 context 并清掉 `module._cached_steps`。
   - 修法：非刷新分支直接按目标取 `target = cache_context if isinstance(cache_context, CachedContext) else context_manager._cached_context_manager.get(cache_context)`（`None` 直接 return），用 `with context_manager.enter_context(target): _patch_stats(...)` 只给目标 context 打统计补丁，`enter_context` 退出恢复原 context 指针。
3. v1/v2 非 persistent `pipe()` 行为不变（每次 `pipe()` 原有 `reset_context` 路径不动）。

### 3.2 B3/B4 pass 级事务快照与回滚（`_pass_snapshot.py`）

- **为什么选快照回滚而不是纯延迟落账（方案 A）**：calibrator 的 `update()` 在 `set_Bn_buffer` 里立即执行、`approximate()` 必须在当步返回预测值（FoCa 当步改内部状态）；若延迟 `executed_steps`/`mark_step_begin` 推进，`can_cache` 内的 `is_in_warmup`、`is_step_covered_by_mask`、`is_separate_cfg_step` 与 `residual_diffs` 的 step key 全部读错步。快照回滚对 pass 内读语义零侵入。
- **快照内容**（`snapshot_pass_state(context)`，`@torch.compiler.disable`）：
  - `enable_softcache=True` 直接返回 `None`（SoftCache jump 原地改 `scheduler.sigmas` 不可回滚，显式排除在事务边界外）。
  - 标量字段元组（`executed_steps`、`transformer_executed_steps`、各 `accumulated_*` 步数与 diff 累加、`continuous_cached_steps`/`cfg_continuous_cached_steps`、`_bn_value_stored`/`_bn_value_stored_cfg`）直接值拷贝。
  - `cached_steps`/`cfg_cached_steps` 列表保存浅拷贝副本，恢复时**原地 `clear(); extend()`**（保持列表对象身份，外部引用不失效）；`residual_diffs`/`cfg_residual_diffs`/`buffers` 字典保存 `dict(d)` 浅拷贝，恢复时**原地 `clear(); update()`**。`buffers` 里存的是 tensor 引用，**不 clone tensor**——依据是 `CachedContext` 与内建 calibrator 都是 `detach().clone()` 后**重新绑定**属性，从不原地改写已存 tensor 的值。
  - 4 个 calibrator 槽位（`calibrator`、`encoder_calibrator`、`cfg_calibrator`、`cfg_encoder_calibrator`）：外层 `Calibrator` 工厂实例可变状态集中在 `self.states: Dict[str, XxxState]`（ResidualMotion/HiCache 外层另有 `sigma` 标量）。`_snapshot_calibrator` 保存非 `states` 属性的浅容器拷贝 + `states` 中每个 state 的 `dict(vars(state))` 经 `_shallow_container` 递归拷贝容器（支持 `dict`/`defaultdict`（保 `default_factory`）/`deque`（保 `maxlen`）/`list`/`tuple`/`set`/`frozenset`），tensor 与非容器叶对象按引用保留。`_restore_calibrator` 先恢复 wrapper `__dict__`、再逐 state 恢复其 `__dict__` 并构造新的 `cal.states` dict（兼容 DMD `snapshots` 原地 `append/del` 与 BRACE/BeziCast `anchors` deque 原地 `append/clear`）。未在上下文挂载的自定义 calibrator 若原地改已存 tensor 内部值则不在本保证内（已在 `CACHE_API_V2.md` 声明）。
  - 返回值统一为二元组 `(fields, calibrators)`；外层 token 为 `(context, snap)`（写代码时曾因返回三元组导致解包错位，已统一并测过）。
- **回滚触发点（v2 `coordinator.py` + `installer.py`）**：
  - `BlockCoordinator._pass_snapshot` 初始 None；`abort_pass()` 幂等（先取出并置 None，置 `cursor.active=False`，调 `rollback_token_quietly(token)`——内部 `try: restore_pass_state(...) except Exception: logger.warning(..., exc_info=True)`，绝不掩盖触发回滚的原异常）。
  - `begin()` 第一行先 `self.abort_pass()`（处理上一次 pass 的 `finish()` 自身抛错导致 PyTorch 不二次调 always hook 的情况）；`_prepare_chunk_refresh` 与 `_refresh_cache_config()`（内含 `set_context`）之后再进入 `try:` 主体，在 `cursor` 构造后、仅当 `cursor.record_step` 为 True 时拍快照存 `_pass_snapshot = (context, snap)`，**必须位于 `if reasons and not preserve_history: self._clear_residual_history()` 之前**，否则被强制清历史时快照已被清、回滚丢失 pass 前残差。`try:` 尾 `except BaseException: self.abort_pass(); raise`。
  - `finish()` 在 `cursor.calls == 0` 提前 return 分支和正常结束末尾都置 `_pass_snapshot = None`（表示本 pass 已提交）。
  - `BlockDispatchInstaller` 用 `transformer.register_forward_hook(self._post_forward, always_call=True)`：PyTorch `_call_impl` 中 pre-hooks 与 `forward` 都在 `inner()` 的 `try` 内执行，`result` 初始为 None；当 pre-hook 或 `forward` 抛错时 `result` 仍为 None，PyTorch 以 `output=None` 调未运行的 always hook 后 `raise`。因此 `_post_forward` 里 `if output is None:` 对全部 coordinator 调 `abort_pass()` 并立即 `return`（**不跑** `finish()`/`apply_stats_hooks`/`set_stats`，避免未完成的 pass 落账或打点）。若某个更靠后/靠前注册的 post-hook 在 `forward` 已成功后才抛错，`result` 非 None、块已全部算完，正常 `finish()` 合理。
  - `total_dispatch_calls`/`total_compute_calls`/`total_decision_calls`/`total_apply_cache_calls`/`total_forced_compute_passes` 是物理诊断累计量，**永不回滚**（现有 `test_cache_v2.py:1416/1462/1483` 明确断言此契约）。`stats()` docstring 已注明回滚后物理计数可能暂时大于语义 `cached_steps` 直到 context reset。
- **回滚触发点（v1）**：`CachedBlocks_Pattern_Base` 与 `CachedBlocks_Pattern_3_4_5` 的 `forward` 签名不同（后者无 `encoder_hidden_states` 参数）！各自把原 `forward` 函数体改名 `_cached_forward_impl`（一字未动），新增**与各自原签名完全一致**的薄 `forward` 调 `run_v1_forward_with_snapshot(self.context_manager, self.cache_context, self._cached_forward_impl, ...)`。该 helper（`@torch.compiler.disable`）先 `try: context_manager.set_context(...)`（若抛 `ContextNotExistError` 则 `token=None` 保持原 fallback 行为），否则用当前 context 建快照，`try: return impl(...) except BaseException: rollback_token_quietly(token); raise`。`test_cache_lifecycle.py` 用 `inspect.signature` pin 两个 `forward` 签名逐字不变，并测了 `torch.compile(backend="eager", fullgraph=False)` 下 v1/v2 异常回滚均通过。

### 3.3 B5 `refresh_context` 两阶段原子提交与安装前逐栈校验

- `validate_cache_v2_config(cache_config, num_blocks: int, blocks_name: str) -> None`（模块级，位于 `v2/coordinator.py`）：
  - `CacheType.type(cache_config.cache_type) != CacheType.DBCache`（注意 `CacheType` 是普通 Enum，`cache_config.cache_type` 可能是字符串 `"DBCache"`，必须经 `CacheType.type` 归一化，直接用 `!=` 会把字符串配置误判非法）。
  - `getattr(cache_config, "enable_softcache", False)`、`num_blocks == 0`、`fn < 1 or bn < 0 or fn + bn >= num_blocks` 四条规则与 `BlockCoordinator` 原报错文案**逐字一致**（含 `"at least one block can be skipped"` 子串以兼容既有 `pytest.raises(match=...)`）。`BlockCoordinator._validate_cache_config` 委托给它。
- `CachedAdapter.maybe_refresh_context`：
  - 从 `transformer._cache_dit_v2_installer.coordinators` 建 `v2_stacks = {c.context_name: (c.num_blocks, c.blocks_name)}`。
  - **Stage 1（不碰任何已注册状态）**：对每个 `context_name` 取 `old_context`、`old_init_kwargs`，`_modify_context_params(force_refresh_kwargs, old_init_kwargs)` 深拷贝合并，设 `new_init_kwargs["name"] = context_name`（只设一次，不再往 `new_context` 重复传 `name`），若在 `v2_stacks` 中且 `new_cache_config is not None` 则调 `validate_cache_v2_config`，然后 `new_context = CachedContext(**new_init_kwargs)` 真构造（触发 `__post_init__` 的所有参数/calibrator 校验），手动设 `new_context._init_args = ()`、`new_context._init_kwargs = dict(new_init_kwargs)`（与原 `context_manager.new_context` 行为一致），放入 `built` 列表。
  - **Stage 2（全部构造成功后才提交）**：先把所有 `context_manager._cached_context_manager[context_name] = new_context` 写入，再逐个 `old_context.clear_buffers()`、`_repoint_current_context(context_manager, context_name)`、verbose log 与 `transformer._context_kwargs` 更新。任何一步在 Stage 1 抛错（含 `Fn+Bn` 非法、SoftCache、`CachedContext.__post_init__` 自定义参数错误）→ 旧 context、旧 buffers、`_current_context` 与 hooks 原封不动。
  - 注意只校验 `context_name in v2_stacks` 的栈；不给 v1 `refresh_context` 加 `Fn+Bn` 硬拒。
- `CachedAdapter.cachify`（`modes == {"v2"}`）：在 `install_block_cache` 之前、`try:` 块内，按 `install_block_cache`/`BlockDispatchInstaller` **完全相同**的结构遍历（`for index, stacks in enumerate(block_adapter.blocks):` 跳过 `_is_cached` 的 transformer 并累加 `offset`，栈内按 `stack_index` 取 `contexts_kwargs[offset + stack_index]` 与 `block_adapter.blocks_name[index][stack_index]`）调 `validate_cache_v2_config`；失败走原有 `except BaseException: cls.maybe_release_hooks(block_adapter); raise`。前置失败不留 `_cache_dit_v2_installer`（有 pin 测试）。**不要用 `BlockAdapter.flatten(block_adapter.blocks)` 算栈数**：`flatten` 把 `nn.Module` 当原子展开 Python `list`，Python-list 栈会被展成单个 block 导致长度不匹配而漏掉前置校验（虽仍有 `install_block_cache` 兜底，但前置原子性会打折）。

### 3.4 B6 auto v2 `Fn`/`Bn` 预算三段式自洽（不改默认值）

核心难点（Reviewer-1 插桩实证）：`AutoBlockAdapter` 有两种探针时机——`from_pipe` 默认 deferred（首拍推理才探针）与 `probe_now=True` / `from_legacy`（`__post_init__` 内立即探针）；而且很多现有单测**直接构造 `AutoBlockAdapter`（不经 `enable_cache`）**，此时没有「用户将要用的 `Fn`」这一信息。如果未知预算时盲目回退默认 `(8, 0)` 预过滤，会打挂 **142 个**现有 auto 测试。因此设计为三段：

1. **显式预算发布（`_auto_budget.py`）**：用 `ContextVar`（仿照 `parallel_request.py` 的 `requested_parallel_axes`）在 `enable_cache` 的 `if auto_requested:` 构造 `AutoBlockAdapter` 期间发布 `auto_stack_budget_of(cache_config, budget_modifiers)`：
   - `budget_modifiers` 优先取 `pipe_or_adapter.params_modifiers`（若是 `BlockAdapter` 且非空），否则取 `enable_cache` 的 `params_modifiers`。
   - 递归展开嵌套 list/tuple modifiers；若任一 modifier 的 `_context_kwargs["cache_config"]` 带非 None 的 `Fn_compute_blocks` 或 `Bn_compute_blocks` → 返回 **None**（不同栈会拿到不同 `Fn`，选栈期不应按单一预算预过滤，交给 context 合并后的逐栈安装前校验）。
   - 否则返回 `(Fn, Bn)`（含默认 `Fn=8, Bn=0`——这是显式经 `enable_cache` 已知的真实预算，应当过滤！）。
   - `AutoBlockAdapter.__post_init__` 在 `skip_post_init` 早退之前快照 `self._auto_stack_budget = auto_stack_budget()`（若实例未预设）。对**预构造的 deferred `AutoBlockAdapter`** 之后再传 `enable_cache` 的场景，`cache_interface.py` 在 `isinstance(pipe_or_adapter, AutoBlockAdapter)` 块内若 `_auto_stack_budget` 仍为 None 则补设。
2. **选栈期过滤（`AutoBlockAdapter._select_stacks`）**：仅 `is_v2 and budget is not None` 时启用，`_budget_bad(stack)` 判 `fn < 1 or bn < 0 or fn + bn >= len(stack.blocks)`：
   - 显式 `include_blocks_names`：选中的栈里有 budget_bad → 直接抛 `ValueError`（点名栈名、`N`、该 `Bn` 下 `Fn + Bn < N` 的最大 `Fn`、提示显式减小 `Fn` 或换栈；auto 不改 `Fn`）。显式 `include/exclude` 优先于 `min_stack_blocks` 的关系不变。
   - 隐式分支顺序：one-block 栈过滤（仅 v2）→ **budget 过滤（在 `min_stack_blocks` 之前）** → `min_stack_blocks` → `stacks_policy`。把 budget_bad 栈写入 `skipped[s.name]`（reason 含 `Fn=`、`Bn=`、`N=`、`Fn >= 1, Bn >= 0 and Fn + Bn < N`）；若 `good` 为空 → 抛详细 `ValueError`（列出所有候选栈详情、说明 Python 默认 `Fn=8` 与 CLI `Fn=1` 差异、声明 auto 不改 `Fn`，异常经探针清理路径释放临时 hook，不留半装缓存）；若 `good` 非空 → `logger.warning` 列出跳过的栈与保留的栈（含 `Fn` 默认值差异提示）。放在 `min_stack_blocks` 之前的好处是：当 budget 把短栈滤掉后只剩 1 栈时，不会让 `min_stack_blocks` 的「全短栈整体仍缓存」兜底逻辑再把不可行栈捞回来。
   - 选中后若有栈 `N - fn - bn <= 1`（即每命中最多跳 1 块，收益极低但仍合法），打含 `"at most 1 block can be skipped"` 的 `logger.warning`。
   - `selection_report["skipped"]` 现在也会包含 budget 跳过项与原因，`summary()` 可见。`Fn`/`Bn` 本身**从不修改**（`cfg.Fn_compute_blocks` 保持 8）。v1 auto `budget` 强制 None，完全不过滤。
3. **安装前逐栈硬兜底**：budget 为 None（未知预算或 modifier 覆盖 `Fn`/`Bn`）时，选栈完全不过滤；`contexts_kwargs` 合并完 `params_modifiers` 后在 `cachify` 安装前逐栈 `validate_cache_v2_config`（§3.3），失败全量释放、不装任何 dispatcher。这样「`Fn` 可以按 context 不同」与「零跳块栈绝不静默安装」同时成立。

### 3.5 R19 修复细节

`_modify_context_params` 中把 `new_calibrator_config = new_context_kwargs.get("calibrator_config", None)` 及其 `if new_calibrator_config is not None:` 合并块整体 dedent 到 `if "cache_config" in new_context_kwargs:` 之外。行为：modifier 只带 `calibrator_config` 时，旧 `calibrator_config` 为 None 则直接赋新对象，非 None 则 `update(**new_calibrator_config.as_dict())`（沿用原合并语义与类型 assert）。补了双 context 下「modifier A 只带 calibrator_config、modifier B 带 cache_config」并存与 `refresh_context(calibrator_config=...)` 增量合并测试。

## 4. P1 修复与实测结论

### 4.1 P0-B.3 / `min_stack_blocks=4` 默认值实测裁定

真实 4B FLUX.2 模型（1024²，seed 0）对照（证据日志在本地 gitignored 的 `.tmp/issue_1595_recheck/` 下，不入库）：

| 配置（4 步蒸馏设置，`ws=1`） | 平均墙钟 | PSNR vs stock (`data_range=1`) | 说明 |
|---|---:|---:|---|
| 默认 `rdt`（`0.12` / CLI modifier 阈值），`msb=4`（两栈都选） | ~0.99s | inf（PNG sha 与 stock `mc=0` 一致） | 两栈均 0 命中；说明 B6 在默认参数碰撞下是「开箱报错」问题而非精度问题 |
| `rdt=1e9` 强制高命中，`msb=4`（缓存 5 块 + 20 块两栈） | **0.413s** | **17.44 dB** | 5 块栈与 20 块栈都命中 |
| `rdt=1e9` 强制高命中，`msb=8`（只缓存 20 块栈，排除 5 块栈） | 0.516s | 17.26 dB | 排除 5 块栈反而更慢且精度略低 |

结论：**`min_stack_blocks=4` 保留 5 块栈的设计意图在可命中条件下成立，默认值不改**；B6 只修「`Fn=8` 预算与栈长不自洽导致硬抛/零收益」，通过选栈预算过滤与 warning 引导显式 `Fn`。

### 4.2 P1-A.1（`auto_switch_inputs`）与 P1-A.2 实现要点

- **共享谓词 `switched_on`** 放在 `v2/contracts.py`（供 `auto_block_adapters.py` 与 `v2/coordinator.py` 共用，避免循环 import）：`None` → False；tensor → True；`bool/int/float/str/bytes` → `bool(value)`（故 `0`、`0.0`、`""`、`False` 均为 off）；`list/tuple/set/frozenset/dict` → `len > 0`；其余对象 → True。auto 模块内的 `_switched_on` 直接委托给它（行为逐字兼容）。
- **不要用 `coordinator._enabled` 判 watched 输入**：`_enabled` 对 `0`/`""` 会判 True，会把运行时传 `gate=0` 误判为「开关打开」而每拍强制全算。探针和运行时统一用 `switched_on` 保证一致。
- **收集 watched 名单**：拆出 `_resolve_watched_parameters(transformer, probe_inputs, read_names) -> Tuple[List[str], List[str]]`，从 `_resolve_probe_guard` 原逻辑抽掉 `_is_patched`/`not read_names` 早退。它检查 `inspect.signature(transformer.forward)`：参数名在 `read_names` 中、排除 variadic（`VAR_POSITIONAL`/`VAR_KEYWORD`；positional-only 参数允许被 watch，与 `BlockDispatchInstaller._positional_names` 包含 positional-only 一致），基线取 `probe_inputs.get(name, param.default)`，基线为 off 时加入 `watched`。
  - 注意 `_loop_read_names` 对 `ast.walk(loop)` 内的 `ast.stmt` 做遍历（`For` 节点本身是 `ast.stmt`），所以循环体内 `if use_kv:` 这类语句里的 `use_kv` 也会进 `read_names`——**不要假设「不带循环变量的 `if` 语句参数不会进 watch」**。它只排除 `forwarded=True, per_layer=False` 的平铺实参（直接 `block(..., flag=use_kv)` 传给 block 由 block 自己消费的参数）和 variadic。因此测试负例应断言「平铺给 block 的参数不在 `auto_switch_inputs` 中」，正例用循环体内索引/分支读取的参数。
- **挂载到 coordinator**：`_probe_one` 开头重置 `self._probe_switch_inputs = {}`，在 v2 分支对选中栈调用 `_check_v2_loop_body_accumulation` 拿到 `v2_read_names` 后用 `_resolve_watched_parameters` 得 `watched`，非空则 `switch_inputs[stack.name] = tuple(watched)`，return 前赋给 `self._probe_switch_inputs`（保持 `_probe_one` 原 4 元组返回签名不变！）。`_auto_populate` 多 denoiser 循环中每探完一个 transformer 存 `self._auto_v2_switch_inputs[index] = getattr(self, "_probe_switch_inputs", {})`。`BlockDispatchInstaller.__init__` 从 `getattr(block_adapter, "_auto_v2_switch_inputs", {})` 按 `transformer_index` 取出 `switch_by_stack`，传给各 `BlockCoordinator(auto_switch_inputs=switch_by_stack.get(blocks_name, ()))`。手写 `BlockAdapter` 无此属性 → 默认 `()`，零行为变化。v1 的 `_install_probe_guard`（抛错型）保持 v1-only 不变。
- **运行时行为**：`BlockCoordinator.begin()` 在 `contract.force_compute_inputs` 之后遍历 `for name in sorted(self.auto_switch_inputs):`，若 `switched_on(inputs.get(name))`：往 `reasons` 加 `f"{name} switched on after the auto probe"`、置 `preserve_history = False`，并在 `not self._warned_auto_switch` 时打一次 warning（明确说明本次禁缓存、残差历史**含 separate-CFG 另一分支 buffers** 会被清除，需在后续若干全算 pass 重建后才恢复缓存）。后续走统一的 `if reasons and not preserve_history: self._clear_residual_history()`（因为快照在它之前，若当拍后面又异常退出，回滚会恢复到 pass 前的完整历史，正确）。恢复命中的拍数取决于残差阈值收敛（强开开关后第 1 拍必全算；测试里验证第 1 拍与 stock `torch.equal`，随后拍恢复正常命中且数值与 stock 对齐口径）。
- **P1-A.2 边界**：
  - `_check_v2_loop_body_accumulation` 返回 `Set[str]`：找到 block 循环时累计 `read_names |= _loop_read_names(node)`；无违规时返回 `read_names`，`not found_loop` 时打 **`logger.warning`**（文案含 `comprehensions` 与 `external helper methods`）并返回 `set()`（不拒栈）；有违规照旧抛原 `ValueError`（文案不变）。
  - `auto_stack_report`：`transformer` 标签仍是 `transformer.__class__.__name__`（现有测试断言它等于类名）。仅当 `transformer_label is not None`（`_auto_populate` 只在 `len(transformers) > 1` 时传入，取 `iter_transformer_modules` 的属性路径，fallback `"transformer"`/`f"transformer_{index}"`）时给 `cached`/`skipped`/`rejected` 每项加 `"transformer_path"`。单 denoiser 报告字典键集合与基线**完全相同**。
  - 不做多 denoiser 空 `selected` 半缓存装配（风险大）；`include/exclude` 按每个 denoiser 的相对栈名独立匹配，在文档写清。

### 4.3 P1-B offload × v2：实测证伪「只省算不省搬运」，不改状态机

机制原因：v2 用 `block.forward = dispatch`（对带 accelerate `AlignDevicesHook` 的块改 `_old_forward`）替换块的可调用入口；命中时 `dispatch` 直接返回缓存/重建张量，**不调用原始 `_cache_dit_forward`**。因此：
- 块模块**自身的** `forward_pre_hook` 在命中拍**仍会触发**（因为 `nn.Module.__call__` 照常进入 `block(...)` 才调到 `block.forward`）——**这是本次 GPU 验证踩到的插桩坑**：最初在 20 个 block 本体上挂 `register_forward_pre_hook` 计数，命中拍数到 1120（满额），一度误判「块没跳过」；但同一拍 `coordinator.stats()` 的 `compute_blocks` 增量精确只有 472（= `2*(20+27*8)`）！
- 真正反映「块是否执行」的是**块内部叶子子模块**（如 `nn.Linear`、attention/mlp 子模块）的执行次数，以及 offload 作用在这些子模块/bucket 上的 onload hook。cache-dit `layerwise_cpu_offload` 默认选叶子模块（`OFFLOAD.md`），accelerate `cpu_offload`/align-device hook 的搬运也挂在子模块 IO 上，所以命中拍跳过的 Mn 块内部子模块不搬权重。同时注意「先 `enable_cache` 后 attach offload」：accelerate hook 若接管了 `forward` 并设 `_old_forward`，v2 的 `BlockDispatchInstaller` 会识别 `_old_forward` 并包装它；顺序颠倒（先 offload 后 enable 以外的 wrapper）可能破坏 positional 契约。

真机微基准（单卡 RTX PRO 5000 72GB，FLUX.1-dev bf16，1024²，捕获一次真实 transformer 输入后固定同一 timestep 连跑 28 个 pass；v2 `Fn=2, Bn=0`；对照臂 `mc=0`（`ws=0` 每拍全算）vs 高命中臂 `rdt=1e9, ws=1`（27/28 pass 命中）；这是隔离搬运机制的实验，**不是端到端画质参数**）：

| Offload 模式 | `mc=0` 墙钟 | `rdt=1e9` 墙钟 | 加速比（vs 同模式 `mc=0`） | 全算拍平均 H2D / 命中拍平均 H2D | 全程总 H2D onload | 全程 D2H offload |
|---|---:|---:|---:|---:|---:|---:|
| 无 offload（常驻 GPU，参照） | 14.235 s | 1.015 s | 14.0× | —（0 搬运） | 0 | 0 |
| cache-dit `layerwise`（`async_transfer=False`） | 25.751 s | 2.177 s | **11.8×** | 23.803 GB / 1.488 GB | 666.5 → 64.0 GB | 666.5 → 64.0 GB |
| cache-dit `layerwise`（`async_transfer=True`, `transfer_buckets=1`） | 16.325 s | 1.900 s | **8.6×** | 23.803 GB / 2.314 GB | 666.5 → 86.3 GB | 666.5 → 64.0 GB |
| per-block accelerate `attach_align_device_hook(offload=True)` | 58.161 s | 4.969 s | **11.7×** | 23.675 GB / 1.359 GB | 662.9 → 60.4 GB | 0（未计 D2H 回调） |
| `accelerate.cpu_offload`（`enable_cache` 先于 `cpu_offload`） | 52.229 s | 4.782 s | **10.9×** | 23.803 GB / 1.488 GB | 666.5 → 64.0 GB | — |

读表要点：
1. 命中拍 H2D 从 23.8 GB 降到 1.49 GB（约为全算拍的 1/16，正好对应 57 块里只算 `Fn=2` 块加少量常驻非块模块），直接推翻 issue「命中仍搬运全部块权重」的假设。
2. `lw_async` 的总 H2D（86.3 GB）高于 `lw_sync`（64.0 GB）和命中拍均值（2.314 GB）：因为**异步预取**会在当前拍提前拉取后续 bucket，而后续若判定命中跳过，部分预取的 bucket 白搬了一趟（`prefetch` 白搬运在 async 下存在但总量仍比 `mc=0` 少 7.7 倍）。这正对应覆盖矩阵原来「skip 时 prefetch 白搬运的埋点量化」缺口——已量化：sync 下命中拍 H2D = 纯计算需求（1.488 GB 即 `Fn` 部分），async 下额外多出的约 0.8 GB/命中拍来自预取窗口。无需为此改 offload 状态机（改造复杂度与破坏 pre-hook 顺序的风险远大于省 0.8 GB 预取）。若未来想省这部分预取，应研究 `prefetch_limit`/预取窗口配置而非改 cache 状态机。
3. 自然阈值端到端画质与耗时请引用 `CACHE_API_V2.md` 的 2026-12-21 Offload and AdaLN modes 表（如 FLUX.1-dev `layerwise` `c1` 10.74s vs baseline 18.19s，PSNR 21.893，`mc=0` sha ✓）。
4. CI 内 CPU 守门（`tests/api/test_cache_v2_quant_offload.py`）：① `_LeafTransformer` 叶子 `nn.Linear` pre-hook 计数证明命中拍只有 `Fn+Bn=2` 个叶子块执行（`mc=0` 为 10 个）；② 真实 `accelerate.big_modeling.cpu_offload` + monkeypatch `set_module_tensor_to_device` 计 H2D 字节，断言命中拍搬运精确等于 `full_bytes*2//10`；③ `cpu_offload` 下 `mc=0` 与 stock `torch.equal` 逐比特（`pytest.importorskip("accelerate")`）。

TP × offload 硬拒口径（`distributed/config.py` `validate_tp_compatibility`）：
- `tp_overlap=True`：禁 `cpu_offload`、`sequential_cpu_offload`、`layerwise`、`svdq` 共 **4 种**。
- `tp_sequence_parallel=True`：禁 `layerwise`、`sequential_cpu_offload`、`svdq` 共 **3 种**（**不含 `cpu_offload`**）。
- 写矩阵/文档时硬拒配置明确标「配置层拒绝/不支持」，**不要写成已验证真机**；TP×offload（未被拒的组合如非 overlap 的 `cpu_offload`）也未做 v2 真机验证。

### 4.4 P1-C 与 CUDA Graph capture 守卫

- **Wan2.2 preset**：`resolve_cache_params` 返回 `(params, explicit)`，`explicit` 是用户显式给出的 key 集合（注意 key 名是 `max_warmup_steps`/`max_cached_steps` 还是别名——代码里用 `"max_warmup_steps" in explicit` / `"max_cached_steps" in explicit` 判断，`resolve_cache_params` 负责把 `ws`/`mc` 别名归一成字段全名放进 `explicit`，有 `tests/api/test_cache_params.py` 5 组参数化测试覆盖 `ws=0,mc=0` 别名与全名路径）。显式字段在 preset 中传 None（`DBCacheConfig().reset(max_warmup_steps=None)` 把该字段置 None，`BasicCacheConfig.update` 跳过 None 从而保留 base config 显式值）。两个字段都被显式给定时 `_wan_2_2_params_modifiers` 直接返回 `None`（不再挂多余 modifier）。
- **Ray `cache_stats` 与跨 rank warn-once**：`DiTTransformerWorker.cache_stats(logging=False)` 用 `summary(self.transformer, logging=logging)` 取最后一条 `CacheStats` 的 6 个字段（`accumulated_cached_steps` 等；裸 transformer 若 summary 内部对缺失 config 打 warning 属既有 summary 行为，`logging=False` 抑制表格输出）加 `_collect_v2_contexts([self.transformer])`；`transformer is None` 返回 `{}`。`_cache_rank_mismatch_summary` 只在非 CFG（`parallelism_config.cfg_enabled()` 为 False，或无 `cfg_enabled` 方法但 `cfg_size != 2`）且非空 stats ≥2 时比较 `(accumulated_cached_steps, sorted((blocks_name, cached_steps_total)))`；不比 per-request `cached_steps` 列表（各 rank 调用时机可能处于请求内不同位置）。`_warn_rank_mismatch_once` 通过实例属性 `_cache_rank_mismatch_warned` 保证每个 engine 最多打一次 `logger.warning`。
- **Ray 真 RPC 测试落点**：放在 `tests/ray/test_ray_wrapper.py`（本机跑，`CUDA_VISIBLE_DEVICES=""`）。注意 Ray worker 进程需要能找到测试模块与 `cache_dit`：`_start_local_cpu_ray()` 的 `PYTHONPATH` 必须含由 `cache_dit.__file__` 推导的 `src` 根、`_REPO_ROOT` 和 `_REPO_ROOT/"tests"/"ray"`（否则 worker 报 `ModuleNotFoundError: test_ray_wrapper`）。自定义未注册 toy transformer 不能直接传给 `enable_cache`（`CachedAdapter.apply` 要求注册或 `BlockAdapter`），在 actor 内先包 `BlockAdapter(transformer=..., blocks=..., forward_pattern=...)` 再走 `DiTTransformerWorker` 同款 `_enable_cache_impl` 路径即可在裸 transformer 上验证持久 context 跨请求刷新（v1/v2 都测）。
- **serve 测试落点调整**：Review-Plan 核实 `src/cache_dit/cli/serve/` 映射层没有 `cache_config`/`enable_cache` 配置面（`tests/serve/test_mapping.py:160` 实际测的是 `cli/optimize.py` 的 `_maybe_apply_ray_optimization`），所以**不往 `tests/serve` 塞硬造参数的测试**，改为在 CI 内的 `tests/api/test_cache_params.py` 用 `patch("cache_dit.cli.optimize.enable_cache")` 测 `_maybe_apply_ray_optimization` 对 `mode=v2`/`auto`/`min_stack_blocks`/`stacks_policy` 的透传（mock 返回与 `args.ray_*` 必需属性要补齐）。
- **手动 CUDA Graph capture 守卫**：`Cli / Optimize`（`maybe_apply_optimization` 开头）本来就拒绝 v2 + `cuda_graph`/`fullgraph`，但 Python 直接 `with torch.cuda.graph(g): transformer(...)` 绕过 CLI。实测修复前手动 capture 不报错，但 capture 那一遍 Python `begin()`/`finish()` 正常执行并污染计数（`dispatch_blocks` 24→28、`cached_steps` 5→6），而 `g.replay()` 只重放固化的 kernel 分支、Python 统计与缓存决策完全冻结在 capture 时刻（潜在错图与统计失真）。修复在 `BlockDispatchInstaller._pre_forward`（已有 `@torch.compiler.disable`）首段、`install()` 之前检查 `torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()`，为真则抛 `RuntimeError`（文案以 `cache v2 does not support CUDA Graph capture/replay` 开头，提示 regional compile 或 `torch.compile(fullgraph=False, mode='default')` 或 `mode=v1`）。注意在 `install()` 之前抛错可避免 capture 过程中做一次性 wrap。单测用 monkeypatch `torch.cuda.is_current_stream_capturing` 模拟 capture（不占 GPU），真机脚本在真实 FLUX.1 模型上验证 `torch.cuda.graph(g)` 确实抛该 `RuntimeError`。
  - **`reduce-overhead` 实测细节（勿夸大守卫范围）**：`torch.compile(t, mode='reduce-overhead', fullgraph=False)` 走 Dynamo cudagraph trees 捕获**子图**而非整个 `transformer.forward`；因 v2 调度已 `@torch.compiler.disable` graph break，transformer 的 Python `_pre_forward` 在 capture 之外运行，所以 **`is_current_stream_capturing()` 在 `_pre_forward` 内为 False，6 次乃至 12 次调用均不触发报错**。在 6 块 toy 模型（`SixTinyT`）上 12 次变输入实测（已落盘于 `gpu_flux1_section78.log` 的 `RESULT reduce_overhead_6block_12pass_numeric`）：`reduce-overhead` v2 与 eager v2 最大绝对误差 **`2.384185791015625e-07`**，`mc=0` `reduce-overhead` 与 eager `mc=0` 最大差同值，eager `mc=0` 与纯 stock 逐比特一致——但 `reduce-overhead` 不是 v2 承诺支持目标，报错文案已删去不准确的「(including `reduce-overhead`)」，文档写明不触发守卫且不属于支持配置，推荐 `mode='default'`。另注意测 `rdt=1e9` 命中模型数值时必须与**同输入序列的 eager 缓存模型**对比，不能和未缓存 stock 公式比（命中回放残差本来就与 stock 不同，曾误用 stock 公式得出 0.7 差异的假象）。

## 5. 测试与工具链踩坑备忘（后续维护者必读）

1. **v2 命中跳过的是 `block.forward` 原函数体，不是 `nn.Module.__call__`**：块模块上的 `register_forward_pre_hook` 在命中拍照样触发；验证「块没执行」必须数块内叶子子模块（如 `nn.Linear`）的 hook 次数或 `coordinator.stats()["compute_blocks"]` 增量（或 offload H2D 字节）。
2. **`pipe()` 每次调用都会 reset context**：跨多次 `pipe()` 调用统计命中，必须**每次 `pipe()` 返回后立即读** `ctx.get_cached_steps()` / `ctx.get_accumulated_cached_steps()`；若把第一次 `pipe()` 后的值存下来与第 3 次 `pipe()` 后的值做差，差值是 0（每轮都 reset 重算同一 28 步）。而 `coordinator.stats()`（`total_*`）跨请求累计、不受 reset 影响，可用相邻读数差验证块调度量。
3. **同一实例先跑 v1 后跑 v2 必被拒**：v1 对 FLUX 等应用 `PatchFunctor` 改写 `transformer.forward`，`disable_cache` 不可逆；v2 的 `_reject_unexpected_v1_patch` 会抛 `ValueError: cache v2 requires the stock transformer contract`。GPU 验收脚本里 v1 与 v2 对照必须用**各自独立的 fresh pipeline 实例**（page cache 下重新 `from_pretrained` 只要几秒）。
4. **FLUX.1 层数**：`transformer_blocks` 只有 **19** 层（索引 0..18），`single_transformer_blocks` 38 层（合计 57 块，`57*28 = 1596`）；FLUX.1 选注入故障的块别写 `transformer_blocks[20]`（`IndexError`），用 `transformer_blocks[10]` 或尾部块。
5. **`init_logger` 与 `caplog`**：生产 standalone 部分 `cache_dit` logger 设 `propagate=False`，但在 pytest 内 `with caplog.at_level(logging.WARNING):` 可直接捕获 `auto_block_adapters.logger` 的 warning（此前误以为抓不到是基线根本没打 warning）。独立脚本里用自定义 `logging.Handler` `addHandler` 到具体模块 logger 最稳。
6. **PyTorch `always_call=True` 边界**：`forward_call` 或 pre-hook 抛错 → `result is None` → 调 always hook（传 None）后 raise；若前一个 post-hook 抛错而 `result` 已非 None，PyTorch 行为不同（此时块已算完，走正常 finish 合理）；若 `finish()` 自己在 post hook 内抛错，因 `called_always_called_hooks` 已先记录该 hook，不会二次调用——所以 `begin()` 首行 `abort_pass()` 懒回滚**不可省**。
7. **测试 cwd 与导入**：不要在 `cache-dit` 根目录跑 pytest（AGENTS.md 规则 + 防本地包遮蔽）；在 `cache-dit/.tmp/...` 目录下跑，并设 `PYTHONPATH=<repo>/src:<repo>`（带仓根防止 `from bench...` 类命名空间包导入报错）。用 `/workspace/dev/miniconda3/envs/cdit/bin/python`（避免 `conda run -n cdit` 在本机误路由到 `cdit-latest`）。
8. **zsh 不分词**：`pre-commit run --files $FILES` 在 zsh 下会把 `$FILES` 当一个文件名传给 pydocstyle/flake8 报找不到文件；显式列出每个文件路径或用 `${=FILES}`。
9. **本机 `ffpa_attn` 未编译 CUDA 扩展**：全量 `tests/api` 会有 32 条 `test_ffpa_backend.py` 环境性失败，与本缓存改动无关；全量验收显式 `--ignore=tests/api/test_ffpa_backend.py` 并在 PR 如实写明原因（不要删该文件或改 CI）。
10. **GPU 选择**：只用 cache-dit 默认的 4/5 号卡；跑前 `nvidia-smi` 确认空闲；其他卡不碰。
11. **给 v2 块注入故障绝不能直接覆盖再 `del` `block.forward`**：v2 把 `dispatch` 包装函数放在**实例属性** `block.__dict__["forward"]` 上（`setattr(block, attribute, wrapped)`）。测试写 `block.forward = bad_forward` 会覆盖掉 v2 的 dispatch；事后 `del block.forward` 删的是实例属性，使 `block` 永久回落到未包装的类 `forward`，从此该块完全绕过 v2 调度。实测后果：命中拍上块 1..9 走 dispatch 回放 `skip_hidden`，块 10 却绕过 dispatch 真算产出新 tensor，块 11 进 dispatch 时 `_assert_transport` 报 `the loop transformed hidden_states around block 9`（`cursor.last_index` 停在 9）——这反而证明 `_assert_transport` 护栏能精准抓到绕过 dispatch 的块执行。正确做法：① 测计算中异常（miss/warmup 拍）→ 包装块内普通叶子子模块（如内部 `nn.Linear`，v2 不改它的 `forward`），恢复时按 `"forward" in m.__dict__` 精确还原；② 测命中拍回放中途异常 → 先存 `orig = block.__dict__["forward"]`，用调用 `orig` 的包装函数替换，恢复时执行 `block.forward = orig` 并断言 `block.__dict__["forward"] is orig`（保持对象身份不变，绝不 `del`）。

## 6. 明确未纳入本 PR 的项与未来设计备选

1. **P1-A.3（首 pass 被动观测替代 FakeTensor/合成探针）**：留作独立 PoC。未来若做，正确的窄判据是「仅当能证明 pass 0 必为冷启动全算 pass 时才允许被动观测跳过探针」：
   - fresh context（非 persistent 或已确认刚 `reset_context`）+ `Fn buffer is None`（`can_cache` 的 `prev_states_tensor is not None` 必然 False）+ 无外部静态 mask 覆盖步 0 + 能处理多 denoiser 不同调用时序（staged pipeline 第一个 denoiser 先跑）+ 被动观测下拿不到 `block` 的完整调用输入对时需用首拍真实输入离线回放推导 pattern 而不影响原 RNG。风险远高于收益，不进稳定性修复 PR。
2. **多 denoiser 定向 `include`（只缓存其中一个 denoiser）**：涉及多 denoiser 半缓存装配、`transformer_2` 完全无 context 时的 `disable_cache` 释放链路与下游 `summary` 兼容，不在本轮做；当前已用 `transformer_path`、文档与 unknown 报错名单把行为说清。
3. **ListComp 循环静态识别硬拒**：推导式循环体内逐层累积且循环后消费的模式在 toy 中能构造，但在真实语料上硬拒的误伤面未证明为零；本轮只做 `logger.warning` 并用 pin 测试锁死「不拒栈 + 告警提示」，比盲目硬拒安全。
4. **R20（FoCa 同拍重调非幂等）——经后续 git 历史考证更正定性（递归算法不改；2026-12-29 已落地哨兵与探针/测试守护）**：`approximate()` 尾部推进 `F_k/F_km1` 滚动窗口从 FoCa 初版 #1066（`6f56ea3b`）起就存在，是论文设计的**递归预测器**语义（下一步基于上一步预测值继续积分，不同于 TaylorSeer 的锚点外推纯查询），**不是 #1587 引入的退化，也不是 Hermite 外推 bug**（FoCa 用的是 span 归一化 Heun，Hermite 属 HiCache）。4 版本同种子实测：同拍连调两次不等率在 #1066 / #1587 前 / #1587 / 当前 main 分别为 **33.0% / 33.0% / ≈30.3% / ≈30.4%**（未固定 `torch.manual_seed`，后两列随张量随机种子约 ±0.3% 浮动）；官方探针 `10.0→13.0`（`update(0,1,4)` 后 `cs=4` 连调两次：第一次 `deriv_curr=(4-1)=3` 得 `10`，窗口推成 `(10,4)`；第二次差分变 `10-4=6` 得 `4+1×(3+6)=13`）在 #1587 后变 `10.0→10.0` 仅因新增 `curr_span` 使第二次差分与跨度同翻倍抵消（假绿）。主路径 `can_cache` 用 `_Fn_` 前缀不碰 calibrator、`approximate()` 只在 `apply_cache` 调一次，故**主路径每逻辑步恰好一次，不造成输出错误**（#1508 原审计表 R20 行亦注明此点）。**正确后续方向**（勿改成不推窗口的纯函数，那会砍掉 FoCa 递归机制）：① 加 `_last_approx_step` 同拍重调哨兵（第二次调用 warn/报错）防外部误用；② 将 `caching_robustness_probes.py` 探针改为验证「每步一次递归预测 + 同拍重调触发哨兵」的带 assert 测试。（上述 ①② 已于 2026-12-29 落地：采用 warning 不抛错、递归算法不变，测试另含 `rdt=1e9` 强制命中主路径零误报守门。）
5. **R05 / R12 / R14 / R26（多栈汇总口径）/ R27（导入容错）/ P2 workflow**：当时均留独立小 PR；**2026-12-29 后续纯 CPU 专项已收口 R05 / R12 / R14 / R20（哨兵）/ R26（分位数哨兵过滤与口径文档，多栈数值口径不改）/ R27（导入隔离/回滚/可观测）以及 `v2_adapter_audit` 契约测试断言**（全部测试放已在 CI 的文件、不改任何 workflow，P2 workflow 项仍未动），详见 `caching-stability.md` §11.2/§12.4。R31 的 v2 DBCache 与 SeaCache 分支子组透传已由后续专项落地（仅对挂载已初始化 `_flat_mesh` 且 `size()>1` 的 `cfg_size==2` 配置触发，SeaCache 自 2026-12-29 起经 `seacache_cfg_parallel_similarity` 在分支 MP 子组归约；内建 `enable_cfg_parallel` 拒 v2 未放开；未初始化/外来无 `_flat_mesh` metadata 与 v1 sglang 预存在风险见 `caching-stability.md` §12.4 R31 行）。

## 7. 验收证据汇总

> 测试均运行于 `cdit` 环境（Python 3.12，torch 2.15），工作目录在 `cache-dit/.tmp/issue_1595_recheck`（或子目录 `pytest_cwd`）。

### 7.1 红→绿对照（基线源码 `43297751` 干净导出在 `.tmp/issue_1595_recheck/base_src/src`）

| 测试集合 | 基线 `43297751` | 修复后 | 说明 |
|---|---:|---:|---|
| 独立 P0 红测试 `red_p0_tests.py`（24 条） | **24 failed** | **24 passed** | 覆盖 B1（非 sep/sep pair 边界、双 `set_context` 幂等）、B2 冷启动与 `mc=0` 逐比特、B3/B4 异常签名逐比特回滚、B5 v2 原子拒绝、R19、R25、Wan2.2 preset、B6 选栈；修正过测试自身 3 处假设笔误后全部因真实业务断言变红 |
| 4 个核心修改测试文件整体（`test_cache_lifecycle.py` + `test_refresh_context.py` + `test_cache_v2_auto_guards.py` + `test_cache_v2_quant_offload.py`，含 Code-Review 后全部新增/修改用例，共 **249 collected**） | **58 failed, 191 passed**（无收集/导入错误，全部为测试断言失败，`baseline_4files_red.log`） | **249 passed, 0 failed** | 58 条失败在修复后**全部转绿**；基线原通过的 191 条在修复后**零回归全绿**。基线上也绿的用例包括预期的 pin/对照类（v1 `forward` 签名 pin、`mc=0` 逐比特、未知预算不过滤对照、`apply_stats` 不泄漏指针 pin、offload 叶子跳过 pin、chunk hook 时机契约 pin 等，覆盖 m9 指出的 pin 测试已在此明示区分），不把 pin 测试冒充红测试 |
| `cr-tests-docs` 审核补验的基线抽查 | `test_pass_exception_on_hit...`、3 条 `refresh_context` 原子性/calibrator 测试均 FAILED | PASS | 审核独立在 `base_src` 复跑确认核心用例为真红测试 |
| 深事务补充 `test_tx_deep_check.py`（17 条：8 calibrator × v1/v2 + `finish()` 自身抛错懒回滚，早期 `.tmp` 脚本） | 16 failed | **17 passed** | 证明快照覆盖 calibrator 内部容器与 `begin()` 懒回滚 |
| B6 独立红测试 `red_b6_tests.py`（8 条，早期 `.tmp` 脚本） | 4 failed（报 `Invalid cache v2 Fn/Bn` 等真实 B6 错） | **8 passed** | 其余 4 条为兼容对照（如 v1 不受影响、未知预算不过滤） |
| P1-A.1 实证脚本 `test_p1_a1_check.py` | 运行时开启探针为 None 的 `gate` 后静默错图，最大绝对误差 **34.4992**（`torch.equal=False`） | 开启 `gate` 当拍强制全算、与 stock `torch.equal=True`，随后恢复命中 | 证明修复前是真实数值错误而非理论担忧 |

### 7.2 回归与静态检查（Code-Review 修复后、pre-commit exit 0 的最终冻结代码）

以下四项在**同一冻结 Python 代码树**上严格串行执行（2026-12-28 20:07:19 → 20:15:50 +08:00；运行后核对 `src/`、`tests/` 下无任何 `.py` 文件 mtime 晚于链启动时间；日志均在 `.tmp/issue_1595_recheck/`）：

- `tests/api` 全量（`--ignore=test_ffpa_backend.py`——本机未编译 `ffpa_attn` CUDA 扩展，其 32 条环境性失败与本 PR 无关；`OMP_NUM_THREADS=2`，`CUDA_VISIBLE_DEVICES=""`，`PYTHONPATH` 含 `src` 与仓根）：**2741 passed, 54 skipped, 0 failed**（225.95s，`api_exit=0`，日志 `final_all_api_frozen.log`）。单进程跑完整个 `tests/api` 能额外抓跨文件全局状态泄漏。
- **模拟 CI 裸依赖**（同时拦截 `importlib.util.find_spec` 与 `builtins.__import__` 屏蔽 `ray`/`accelerate`/`peft`，`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，pytest 9.1.1）跑 6 个修改过的 CI 测试文件：**429 passed, 2 skipped, 0 failed**（32.90s，`SIM_CI_EXIT=0` / `sim_exit=0`，日志 `sim_ci_no_extras_frozen.log`）。仅 2 条真 `accelerate.cpu_offload` 测试 skip（详见 §8.4）。
- `tests/ray/test_ray_wrapper.py`（本机真实 Ray，`CUDA_VISIBLE_DEVICES=""`）：**51 passed, 4 skipped**（158.60s，`ray_exit=0`，日志 `final_ray_wrapper_frozen.log`；基线 `47 passed, 4 skipped`，精确多出 4 条通过：3 条本 PR 原 Ray 新增 + 1 条从 `test_cache_v2.py` 迁入的 mismatch/warn-once 测试）。4 skip 为既有的 `CACHE_DIT_TEST_RAY_FLUX` 等环境开关项。
- **6 个修改过的 CI 测试文件逐文件独立进程跑**（与 CI workflow 调用方式一致，`test_refresh_context.py` 带 `-x`，日志 `ci_per_file_frozen.log`）：`test_cache_lifecycle.py` **126 passed**、`test_refresh_context.py` **19 passed**、`test_cache_params.py` **52 passed**、`test_cache_v2.py` **130 passed**、`test_cache_v2_quant_offload.py` **7 passed**（本机有 accelerate；CI 裸依赖为 5 passed + 2 skipped）、`test_cache_v2_auto_guards.py` **97 passed**，全部 0 failed。单进程全量与逐文件独立进程两种口径互补，均已实测通过。
- `test_normalization_qwen21.py`：14 passed（已包含在上面 2741 passed 的 `tests/api` 全量运行内）。
- 修改/新增的 Python 源码文件 `pydocstyle`（含 `D417`）与 `flake8` 均 exit 0；pre-commit 对全部变更与未跟踪文件 `run --files` 最终结果 exit 0（钩子仅做 yapf/docformatter 格式化，格式化后已重跑上述冻结链全量验证；冻结后仅有 1 处英文文档 `repeat` 措辞微调，不涉及任何 `.py` 文件）。commit 后还会跑 `pre-commit run --from-ref origin/main --to-ref HEAD` 复核。

### 7.3 GPU 真机验收（RTX PRO 5000 72GB，卡 4 / 卡 5，seed 0，`bf16`）

#### A. FLUX.2 4B 变体 × auto v2 B6（卡 5，`gpu_4b_b6_acceptance.py`，1024²×28，`guidance_scale=1.0`，`ALL_4B_GPU_CHECKS_PASSED`，exit 0）

本地权重目录名含禁词，故 PR 正文统一称「FLUX.2 4B 变体（`Flux2Transformer2DModel`，5 块 double + 20 块 single）」，PSNR 用 numpy `float64` 在 `[0,1]` 像素域计算（`data_range=1.0`）。stock 两次重复运行 sha256（16 位前缀）均为 `42f0f53a2b9f117e`（逐比特可复现），平均墙钟 **6.226 s**。

| 臂 | 关键参数 | 选中/缓存栈 | `Fn` 是否被改 | 命中步（每请求） | 块/叶子执行证据 | 墙钟（加速比） | PSNR vs stock / 一致性 |
|---|---|---|---|---|---|---|---|
| stock ×2 | — | — | — | 0 | 全算 | 6.226 s (1.00×) | 两次 sha 相同（baseline） |
| `mc=0` auto | `mode=v2, Fn=1, mc=0, rdt=0.12`，`auto=True, msb=4` | 两栈均缓存（5 块与 20 块都选） | 否（显式 Fn=1） | 0（`mc=0`） | 全算 | 6.595 s | **与 stock 逐比特一致**（sha `42f0f53a2b9f117e`） |
| 默认 `Fn=8` 自然阈值 | `DBCacheConfig(ws=1, rdt=0.12)`（Fn 省略默认 8，Bn=0），`auto=True`（`msb` 默认 4） | **仅 `single_transformer_blocks`（20 块）**；`transformer_blocks`（5 块）因 `8+0 >= 5` 被跳过并打预算 warning | **否（仍为 8）** | 每请求命中 2 步，索引均为 `[14, 17]`（三次完全相同） | 3 请求 `dispatch_blocks` 增量 1680，`compute_blocks` 增量 **1608**（少算 72 = `3 × 2 命中 × 12 跳过块`） | 5.912 s（**1.053×**） | **47.604 dB**；3 次运行 sha 完全一致 |
| `Fn=8` 强命中正对照 | `DBCacheConfig(ws=1, mc=-1, mcc=-1, rdt=1e9)`（Fn 默认 8），`auto=True` | 仅 `single_transformer_blocks` | 否（仍为 8） | **每请求 27 / 28 步命中**（`[27, 27]`） | 2 请求：`dispatch_blocks` 增量 **1120**、`compute_blocks` 增量 **472**（= `2*(20+27*8)`）；单流叶子 `nn.Linear` 执行 **944** 次（= `472*2`，每块 2 个 Linear，精确对应命中拍只跑 8 个 Fn 块）；**被预算跳过的 5 块双流栈叶子 `nn.Linear` 执行 3360 次**（= `2*28*5*12`，每拍 5 块全算、一个未跳） | 3.383 s（**1.841×**） | 15.292 dB（`rdt=1e9` 极限阈值压力对照，属预期画质代价）；2 次运行 sha 一致 |

结论：B6 修复在真实模型上同时实现了——默认 `Fn=8` 开箱不再报错、不偷改用户 `Fn`、自动避开预算不可行的短栈并在该栈上保留真实自然命中与 47.6 dB 精度；强命中正对照用物理叶子计数证明「缓存的栈真跳块、被预算排除的栈完全不跳」。

#### B. FLUX.1-dev × v1/v2 生命周期、回滚、CUDA Graph 与 layerwise offload（卡 4，`gpu_flux1_acceptance.py`，1024²×28，seed 0，`guidance_scale=3.5`）

stock 两次重复 sha `28826cb634a1a390`（逐比特一致），平均墙钟约 14.63 s。

实测分两段脚本完成（同一最终源码，均卡 4）：第 1–6 节在 `gpu_flux1_acceptance.log` 全部通过（该脚本第 7 段最初因 `del bad_block.forward` 误删 v2 实例 `forward` 被护栏拦下，详见 §5 第 11 条），第 7–8 节用修正后独立脚本 `gpu_flux1_section78.py` 在 fresh pipeline 上跑出 `ALL_FLUX1_S78_CHECKS_PASSED`、`exit=0`（`gpu_flux1_section78.log`）。PSNR 为 numpy `float64`、`data_range=1.0`。

| 检查项 | 实测结果 | 判据结论 |
|---|---|---|
| stock 两次重复（1024²×28） | sha `28826cb634a1a390` 两次相同，平均墙钟 **14.571 s** | 可复现基线 |
| `mc=0` v1（独立 fresh pipe，避免 `PatchFunctor` 污染） | sha `28826cb634a1a390`，墙钟 14.617 s | 与 stock 逐比特一致 |
| `mc=0` v2 | sha `28826cb634a1a390`，墙钟 14.645 s | 与 stock 逐比特一致 |
| v2 命中参数（`Fn=1,Bn=1,ws=4,mcc=3,rdt=0.12`）连跑 3 次 | 3 次 sha 均为 `4b11ffe32e7afdc6`；每请求 Cache Steps = **14**，`executed_steps` = `[28]`；平均墙钟 **7.69 s**（约 **1.90×**）；PSNR **30.22 dB** | 真命中、重复运行确定性一致 |
| L1 `enable→disable→enable` | 重入后 sha `4b11ffe32e7afdc6` 与首次 enable 相同，cache steps = 14 | 通过 |
| L3 `disable_cache(pipe.transformer)` 后重入 | 与 L1 首次命中 sha / cache steps 完全相同（`matches_first_cached_sha: true`） | 通过 |
| L4 `load_configs` 入口 | 与 L1 首次命中 sha / cache steps 完全相同 | 通过 |
| L2 同类双实例隔离 | `pipe` 缓存开启时 sha `4b11ffe32e7afdc6`，未开缓存的 `pipe2` sha 为 stock `28826cb634a1a390`；随后给 `pipe2` 也开缓存再 disable `pipe2`，两者输出仍各自正确互不串扰 | 通过 |
| 持久裸 transformer `mc=0` 两 prompt（P1→P2，`num_inference_steps=28`） | P1 sha `28826cb634a1a390`、P2 sha `5276927236212ac1`（各自 stock）；两请求间 context 发生刷新（`refreshed_between: true`）且刷新后 `es_after: 28` | B1 跨请求 pre-pass 刷新在真模型生效，零陈旧命中 |
| 持久裸 transformer hit 配置连续 3 请求（P2，`ws=4,mcc=3,rdt=0.12,num_steps=28`） | 每请求 `executed_steps` 均为 **28**（`[28, 28, 28]`），三次 context 对象 id 各不相同（`len(set(ids))==3`），每个新 context 请求内各命中 **14** 步（`[14, 14, 14]`） | 请求边界精确刷新且每轮命中一致 |
| 真实模型 pre-hook 抛错回滚（`pipe` 内第 2 个 transformer 调用的 pre-hook 抛错） | `es_after_prehook_abort = 1`、`tes = 1`（仅已完成的 pass 0 落账，失败的 pass 1 被 `always_call` 完整回滚） | `output=None` 分支回滚生效 |
| 真实模型 Mn 内部叶子故障回滚 + 恢复逐比特对照 | pass 0 后 `es=1`；块 10 内部 `nn.Linear` 注入故障的 pass 1 抛错后 `es` 仍为 **1**、`cached_steps` 不变、**所有 `buffers` 逐比特恢复**；恢复 pass 1 的 `es=2` 且输出与干净参考 pass 1 **`torch.equal=True`** | B3 事务回滚数值精确性在 19+38 块真模型上成立 |
| 真实模型命中拍中途故障回滚（`ws=0, rdt=1e9`，包装块 10 的 dispatch 函数并在故障后原样赋回同一对象） | 命中异常拍后 `es` 保持 1、`cached_steps` 不变；恢复拍 `es` 推进到 2 且当拍正常命中（`recover_cached_steps=[1]`） | 命中路径部分回放后异常同样完整回滚 |
| 真实 FLUX 手动 `torch.cuda.graph(g)` | 抛 `RuntimeError`：`cache v2 does not support CUDA Graph capture/replay; use regional compile or torch.compile with fullgraph=False (mode='default'), or mode=v1 ...`（日志 `error` 字段截取前 140 字符，完整消息尾为 `for CUDA Graphs.`） | capture 守卫在真模型拦截 |
| `reduce-overhead` 探针 | `reduce_overhead_compile_probe`：6 次调用不触发守卫；`reduce_overhead_6block_12pass_numeric`：6 块 `SixTinyT` 上 `torch.compile(mode='reduce-overhead', fullgraph=False)` 跑 12 次变输入 `error=null`，与 eager v2 最大绝对误差 **`2.384185791015625e-07`**（`max_abs_diff_hit_vs_eager_v2` 与 `max_abs_diff_mc0_vs_eager_mc0` 同值），eager `mc=0` 与纯 stock 逐比特一致（`eager_mc0_bit_exact_stock=true`） | 均在 `gpu_flux1_section78.log` 有逐字段 RESULT 日志；不触发 `is_current_stream_capturing`，不列为支持配置（见 §4.4） |
| layerwise sync offload × v2（最后段，bare transformer） | `mc=0` 与 uncached **逐比特一致**（`torch.equal=True`）；`Fn=2,Bn=0,ws=1,rdt=1e9` 跑 5 次 pass：累计 `dispatch_blocks=285`（57×5）、`compute_blocks=65`（57 + `4×2`），`cached_steps` 累计 **4**，当次 context `cached_steps=[1,2,3,4]`；命中配置平均墙钟 **0.222 s/pass** | offload 下 `mc=0` 精确与真命中共存 |

至此，卡 4 与卡 5 两块 GPU 上的全部真机验收项（两个模型、v1/v2、mc=0 逐比特、命中与 `rdt=1e9` 正对照、L1–L4 生命周期、持久跨请求刷新、pass 事务回滚与逐比特恢复、手动 CUDA Graph 拒绝、layerwise offload）均有绿结果。

## 8. Code-Review 审核与闭环记录（2026-12-28，3 个并行 Code-Review 子代理）

commit 前按仓库规范派了 3 个 `Code-Review` agent 并行只读审核（`cr-lifecycle` 生命周期/事务/快照，`cr-api-auto` API/auto/预算/Ray，`cr-tests-docs` 测试/CI/规范/文档一致性）。全部问题已核实并处理，闭环如下。

### 8.1 Blocker（2 个，全部已修复并复测）

| 来源 | Blocker | 根因与影响 | 修复与验证 |
|---|---|---|---|
| `cr-tests-docs` B1 | CI 必红：`test_cache_v2.py` 新加的 `test_ray_rank_mismatch_summary_and_warn_once` import `cache_dit.ray.engine`（模块级 `import ray`），而 `cache-v2-tests.yml` 只 `pip install -e .` 不装 `ray` extra | CI 裸依赖环境 collection 阶段即 `ModuleNotFoundError: No module named 'ray'`。本机 `cdit` 装有 ray 所以本地全绿掩盖了它 | 整条测试迁入本就有 `pytest.importorskip("ray")` 的 `tests/ray/test_ray_wrapper.py`（真实本地 Ray 跑通），并在其中顺手修掉恒真断言、改 `caplog` 统计 `"Ray cache counters diverge"` 告警恰 1 次（覆盖 `cr-tests-docs` m2）、补 `RayPipelineEngine` engine 方法与 `cfg_enabled=False` 非 callable 回退分支（覆盖 `cr-api-auto` m5）。`test_ray_bare_transformer_worker_cache_stats` 留在 CI 的 `test_cache_v2.py`（import `ray.worker`，已验证无 ray 可 import）。随后用**拦截 `ray`/`accelerate`/`peft` 的 CI 裸依赖模拟器**实跑 6 个改动 CI 文件：`429 passed, 2 skipped, 0 failed, exit=0`（`sim_ci_no_extras.log`） |
| `cr-lifecycle` B-1 | sep `force_refresh_step_hint` 初版改成 `tes == 2*hint` 打断了仓内 chunk 刷新 | `hint` 单位在既有语义与 4 个调用点（KandinskyS2V `kandinsky.py:116`、CausVid `causvid/pipeline.py:236` 等）都是 **transformer 调用次数**（`hint = cts + 1`），改成 pair 单位后 `hint=12` 要等 `tes=24`，`num_inference_steps=None` + sep CFG 下 KandinskyS2V chunk 1/2 首拍命中上一 chunk 残差；旧测试因写死 `num_inference_steps=steps` 被 B1 掩盖 | 改为 **`tes % 2 == 0 and tes >= hint`**（保持 transformer 调用单位，吸到首个 pair 起点）：偶数边界 hint 在下一对起点立即触发（与基线 `cts == hint-1` 在非 sep 的 `tes == hint` 时机一致），奇数 hint 在跑完 `hint` 次调用后的首个 pair 起点触发，绝不劈开 pair。新增 CI 测试 `test_separate_cfg_chunk_hook_hint_fires_on_next_pair_boundary`（v1/v2 × `cfg_first` 两值，`num_steps=None`，`rdt=1e9`，断言 chunk 1 的 `es`/命中轨迹与 chunk 0 完全相同且 context 换新且只换一次）与更新 `hint=3` 期望为 `once:[4]` / `repeat:[4,4]`。英文 `CACHE_API_V2.md`、`CACHE_API.md` MCC 说明同步更新 |

### 8.2 Major（全部已修复）

1. **`cr-api-auto` M1 — 预构造 `AutoBlockAdapter` + `enable_cache(..., auto=True)` 丢选择项与覆盖 `cache_mode`**：`cache_interface.py` 的 `BlockAdapter` 分支改走 `from_legacy`，`from_legacy` 不回搬 adapter 自身的 `include_blocks_names`/`exclude_blocks_names`/`stacks_policy`/`min_stack_blocks`，并用 `cache_config.mode` 覆盖 adapter 的 `cache_mode`，使新加的「显式 include 含 budget_bad 硬拒」在该路径被绕过。修复：当 `pipe_or_adapter` 已是 `AutoBlockAdapter` 时，在 `from_legacy` kwargs 中补齐上述 4 个选择字段（若调用方未显式传同名参数），并按与 `cachify` 完全一致的规则检查 `adapter_mode` 与显式请求 mode 冲突则抛 `ValueError`（同文案 `AutoBlockAdapter was probed for cache mode ...`）。新增 CI 测试 `test_enable_auto_on_prebuilt_auto_adapter_preserves_include_and_checks_mode`（基线红，实测见基线日志）。
2. **`cr-lifecycle` M-1 — v1 wrapper 双 `set_context` 把传 `CachedContext` 实例的旧坏路径放大并恢复死对象**：根因在 `set_context` 对实例直接赋 `self._current_context = cached_context`，刷新后旧实例被替换但调用方（如 v1 `CachedBlocks` 的 `self.cache_context`）仍持旧实例，每次 `set_context(old_instance)` 都拿到 `executed_steps` 不变的旧对象而重复触发刷新、注销新对象。在 `CachedContextManager.set_context` 实例分支改为优先从 `_cached_context_manager.get(cached_context.name)` 取当前注册的活跃实例（未注册时回落原实例），同时修好 wrapper 与 `impl` 两次 `set_context` 的幂等收敛。测试 `test_set_context_stale_instance_rebinds_registered_context`。
3. **`cr-lifecycle` M-2 — auxiliary `record_step=False` + `preserve_history=False` 清残差历史无快照**：快照条件改为 `if self.cursor.record_step or (reasons and not preserve_history):`，位置仍在 `_clear_residual_history()` 之前；`finish()` 的正常完成分支会清 `_pass_snapshot`（即成功后保留这次清历史），异常则由 `abort_pass()` 恢复清前 buffers。测试 `test_auxiliary_clear_history_pass_fault_rolls_back_history`（断言 `ctx.buffers` 非空后注错，异常后 buffers 逐字节复原）。
4. **`cr-lifecycle` M-3 — `snapshot_pass_state` 自身异常会把基线能跑的 pass 打挂**：改用 `getattr(obj, "__dict__", {})`（兼容 `__slots__` 对象），`_shallow_container` 加当前路径 `_seen` 集合防自引用容器无限递归，`snapshot_pass_state` 整体 `try/except Exception` 降级返回 `None` 并只打一次 warning（`_WARNED_SNAPSHOT_FAILURE` 全局标记不回滚），即退回基线「不回滚继续跑」。测试 `test_snapshot_failure_degrades_without_breaking_forward`（v1/v2，patch 必调用的 `_shallow_container` 抛错，warmup 全算拍与 stock `torch.equal`，`executed_steps` 正常推进到 3，warning 恰 1 条）。
5. **`cr-tests-docs` M2 — `reduce-overhead` 数字无日志支撑**：重跑更新后的 `gpu_flux1_section78.py`（卡 4，`ALL_FLUX1_S78_CHECKS_PASSED` / `exit=0`），新日志含当前版 CUDA Graph 报错文案和 `RESULT reduce_overhead_6block_12pass_numeric`（`2.384185791015625e-07` 等字段），文档 §4.4/§7.3 已逐字段对齐该日志。

### 8.3 其余 Minor / Nit 处理

- **已改代码/测试**：
  - `cr-tests-docs` m1 + M1 测试 CI 可跑性：`test_cache_v2_quant_offload.py` docstring 改为如实说明两条真 accelerate 测试 `importorskip`；新增**不依赖 accelerate 的 CI 必跑测试** `test_v2_offload_leaf_weight_bytes_and_mc0_bit_exact_without_accelerate`（叶子 pre-hook 计数重量搬运字节，断言命中拍 `hit_bytes == full_bytes * 2 // 10` 且 `mc=0` 与 stock `torch.equal`）——CI 裸依赖下也有精确字节数与逐比特守门，真 accelerate 两条保留在装有 accelerate 的环境运行。
  - m3（`assert fired` 去掉恒真项）、m4（`enable_cache`/`make()` 移入 `try:` 并加 `None` 判空 finally；`_pass_boundary_make` 内部 `enable_cache` 失败自清理后重抛）、m5（`RAY.md` 修正 `_build_dbcache_config` 不写 `mode`、`mode` 由 `enable_cache(mode=args.cache_mode)` 传递；`test_cache_params.py` 收紧断言为 `kwargs["cache_config"].mode is None` 并核 `kwargs["mode"]`）、m6（`import copy` 提到模块顶）、m7（`_patch_stats` 参数类型改 `torch.nn.Module`）、m8（`"max Fn for Fn + Bn < N is 4"` 完整子串断言）。
  - Nit：`_flatten_modifiers` 补 Sphinx docstring；`worker.py` `:param logging:` 合成单行消除缩进分歧；`test_cache_lifecycle.py` import 顺序整理；去掉手动 `monkeypatch.undo()`。
  - `cr-api-auto` m4（`Fn<1` 时「调小 Fn」误导文案：改为统一的 `Fn >= 1, Bn >= 0 and Fn + Bn < N` 建议；核实部分跳过 warning 与低跳过 warning 在 `fn<1` 或 `bn<0` 时不可能走到，保留原文案无误）、m5（非 callable `cfg_enabled` 用例已加）、n3.1（`CACHE_API.md` label 措辞修正）、n3.2（`_loop_read_names` 陈旧 docstring 改为真实 `ast.walk` 行为说明）、n3.3（§4.2 positional-only 措辞修正）。
  - 按 `cr-api-auto` 建议补的额外测试：`params_modifiers` 覆盖 `Fn` 时关闭选栈预过滤且两栈按合并 `Fn=1` 正常安装的正向测试（`test_auto_v2_params_modifier_fn_override_skips_pre_filter_and_installs`）；`CachedContext.__post_init__` assert 失败的 `refresh_context` 原子性测试（`test_refresh_context_cached_context_init_failure_keeps_old_contexts`，已实测 `DBCacheConfig` 构造不抛、assert 在 `CachedContext.__post_init__`）；probe 时为 ON 的参数不进 watch 及运行时 `step_tag=False` 不触发强制全算（`test_auto_v2_switch_probe_on_not_watched_and_falsy_runtime_not_forced`）。
  - `cr-lifecycle` N-1（`release()` 改调 `coordinator.abort_pass()` 回滚未闭合 pass）、N-3（`apply_stats` 目标 context 名不存在时按 context 名 warn-once 并 return，不静默留陈旧 `_cached_steps` 也不在 post-hook 抛错）。
- **知情接受的公开行为微调（写入 PR 兼容性说明）**：`validate_cache_v2_config` 用 `CacheType.type` 归一化，`cache_type="DBCache"` 字符串原先会被 v2 拒绝现在放行（未知字符串仍归一化为 `NONE` 拒绝，`cr-api-auto` 已实测）。
- **有意不改的 Minor / Nit（附理由）**：
  - `cr-api-auto` m2（v2 watch 列表不加 `_is_patched` 门控）：parallel planner 改写过的模型若被 watch 最坏只是多强制全算一拍（保守方向），不会造成 unsafe skip；本机未验证该类模型，不加未验证分支。
  - `cr-api-auto` m3（多 context `refresh_context` 后 `_current_context` 落在 `context_names[0]`）：与 v1 `_rebuild_contexts` 一致，下一次 forward 的 `set_context` 会重绑，无需特殊保留最后指针。
  - `cr-api-auto` n1（`_collect_v2_contexts` 读 `_cached_context_manager` 字典）：原代码即如此，本次仅原样抽成函数供两处复用，不改既有字段降级语义。
  - `cr-api-auto` n2（`summary()` 日志行不显示 `transformer_path`）：`transformer_path` 已在结构化 `auto_stack_report` 中返回；`summary.py` 日志格式改动会牵动其它 pin 日志的测试，不在本 PR 改。
  - `cr-lifecycle` N-2（`pattern_utils` 读 `_cached_context_manager` 字典）：与 `cache_adapter.py` 内既有写法一致，避免用 `get_context` 抛 `ContextNotExistError`；N-4（v1 `_current_step_refreshed` 被 impl 内第二次 `set_context` 覆为 False）：全仓 v1 无人读该属性（只有 v2 `coordinator` 读且 v2 每拍只调一次 `set_context`），已在 `run_v1_forward_with_snapshot` docstring 写明。
  - `cr-tests-docs` kandinsky 测试硬编码 `range(2, 6)` 的 Nit：沿用该测试既有写法，未扩散改动。

### 8.4 CI 覆盖与本地验证边界披露（如实口径，勿夸大）

- **CI 裸依赖（无 `ray`/`accelerate`/`peft`）下本 PR 改动测试的真实表现**：用钩子同时拦截 `importlib.util.find_spec` 与 `builtins.__import__` 模拟 `pip install -e .` 裸环境（`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，pytest 9.1.1，脚本 `.tmp/issue_1595_recheck/sim_ci_no_extras.py`），跑 6 个修改过的 CI 测试文件得到 **`429 passed, 2 skipped, 0 failed`（`SIM_CI_EXIT=0`）**。
  - 仅有的 **2 条 skip** 是 `test_v2_accelerate_cpu_offload_moves_only_computed_block_weights` 与 `test_v2_offload_mc0_is_bit_exact_with_stock_under_accelerate_offload`（`pytest.importorskip("accelerate")`）——CI workflow 只 `pip install -e .` 不装 `accelerate`，这两条在 CI 会 skip，在本地 `cdit`（accelerate 1.15.0）全跑过。CI 上对应机制由两条无外部依赖测试（`test_v2_cache_hit_skips_offloaded_leaf_submodule_hooks` 与本 PR 新增的无 accelerate 字节/`mc=0` 测试）守门。
  - `test_ray_rank_mismatch_summary_and_warn_once` 位于 `tests/ray/test_ray_wrapper.py`（无 CI workflow 执行），由本机真实 Ray 验证；其纯函数分支在 CI 上由该文件 `importorskip` 机制保护不会报错。
- **本 PR 修改了但不被任何 CI workflow 运行的 3 个测试文件**（因规则不改 `.github/workflows/`）：
  1. `tests/api/test_kandinsky_s2v_adapter.py`（B1 无 chunk hook 期望翻转）
  2. `tests/api/test_magi2_adapter.py`（`:449` 去掉 bogus kwargs 改真刷新断言）
  3. `tests/ray/test_ray_wrapper.py`（+4 条真实 Ray/单元测试）
  三者均在本机 CPU 实测通过（前两者包含在 `tests/api` 全量 0 失败运行内，Ray 文件为 `51 passed, 4 skipped`）；且它们所覆盖的 B1/刷新语义在 CI 文件 `test_cache_lifecycle.py`、`test_refresh_context.py` 中也有独立 pin 测试（包括直接针对 chunk hook hint 单位的新 CI 测试），不是唯一守门。

### 8.5 复审闭环确认（3 位 Code-Review 复审均确认无残留 Blocker / Major）

修复与 pre-commit 格式化完成后，请原 3 位 `Code-Review` agent 各自复核自己提出的全部 Blocker / Major / Minor / 测试缺口项：

- `cr-lifecycle`（Code-Review-1）：结论**无残留 Blocker / Major**。实测确认 B-1 sep hint 在 Kandinsky chunk hook（`hint = cts + 1`、`num_inference_steps=None`、sep CFG）下三个 chunk 均恢复冷启动；M-1 实例 `set_context` 双写不再重复刷新；M-2 快照条件覆盖所有会写 context 的路径；M-3 快照失败降级与防环正确；`always_call` 语义与本机 torch 2.15 `module.py` 源码一致。复跑 lifecycle 126 passed、refresh_context + cache_v2 149 passed。
- `cr-api-auto`（Code-Review-2）：结论**无残留 Blocker / Major**（就其原提出项 M1 / m1 / m4 / m5 / 测试缺口 / Nit）。实测确认预构 `AutoBlockAdapter` `auto=True` 保留 `include` 等 4 个选择项、`cache_mode` 冲突抛 `ValueError` 且无假阳性（deferred / `mode=None` / 非 auto 分支均不误伤）；m4 两处保留文案经控制流核实仅在 `fn>=1, bn>=0` 可达；3 个补充测试全在 CI 承载文件内并通过。复跑 auto_guards 97 passed、auto_block_adapter 160 passed 等全绿。
- `cr-tests-docs`（Code-Review-3）：结论**无残留 Blocker / Major**（提出 3 条非阻塞证据链 Nit：证据日志 mtime 早于最后一次格式化、per-file 日志为中途读取、2 处测试小瑕疵）。2 处测试小瑕疵（`orig_store_bn` 恢复与 `assert fired == [True]`、`full_bytes` 移出循环并精确断言）已修，随后 pre-commit 两次 exit 0 且零文件改动，并在冻结 Python 树上重跑 §7.2 整条串行验证链全绿。
- 复审顺带提出的非阻塞观察（除文档措辞外有意不在本 PR 继续改代码，仅记录）：
  - `cache_interface.py` `normalize_cache_mode` 等价冗余调用与 mode 冲突 `ValueError` 文案两处字面量未抽公共常量——纯整洁度建议，不影响行为。
  - 预构 `AutoBlockAdapter` 走 `from_legacy` 重探时不回搬源 adapter 的 `probe_inputs`/`probe_fn`/`probe_fake`（预构 adapter 默认 `self.auto=False` 走非重探路径，暴露面极小；文档已如实列举保留的 4 个选栈选项）。
  - `apply_stats` 传 stale 实例时按该实例读 stats（仓内所有调用点均传字符串）、`_WARNED_MISSING_STATS_CONTEXTS` 以 `id(manager)` 为 key、`_shallow_container` 自引用回边返回活对象（病态输入）——均非回归、非现实路径。
  - `CACHE_API_V2.md` `"repeat"` 对奇数 hint 实际周期为 `hint + 1` 的措辞补充——已采纳修改文档（纯 `.md` 改动）。
