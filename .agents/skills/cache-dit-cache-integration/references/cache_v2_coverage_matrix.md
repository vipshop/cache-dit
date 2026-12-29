# Cache V2 覆盖性支持与测试矩阵（未来工作清单）

> 状态：**覆盖规划与缺口台账**，不是已通过声明；基线为 2026-12-15 cache-dit `dev`
> （含 v2 compile 修复 `c14eac3d` / issue #1547 / PR #1548）。2026-12-16 已补充 18 个旧 functor 族的
> normalized-v2 surface 全量迁移与 CPU tiny 验收（`test_cache_v2_normalized_passes.py`），每次推进一条
> lane 都要按当前 HEAD 重新核对状态，并把新证据回写到本文件。
>
> 2026-12-21（HEAD `ad572c08`）补充 CI 守门：`test_cache_v2_normalized_passes.py` 与
> `test_seacache_v2.py` 均由 `.github/workflows/cache-v2-tests.yml` 独立 step 执行，复用既有
> install/verify 条件且不使用 `-x`；`cpu-tests.yml` 与 `cache-stability-tests.yml` 不改。
>
> 2026-12-29（基线 HEAD `b4ed12f8`）补充 CI 守门与 GPU CI 事实：`test_normalization_qwen21.py`（13 函数 / 14 用例）
> 已作为独立 step 加入 `.github/workflows/cache-v2-tests.yml`（本地用 `.tmp/gpu_ci_v2_auto/sim_ci.py` 通过 meta-path
> blocker 拦截 `ray`/`accelerate`/`peft`/`skimage` 导入并设 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 模拟 CI 裸依赖，跑出
> 14 passed / 0 skipped，完整日志在本机 `.tmp/gpu_ci_first_tier/test_normalization_qwen21_sim_ci.log`；模块级 skip
> 仅在 `diffusers` 不可导入或缺少 `QwenImage21Transformer2DModel` 时触发，CI 侧 `test_cache_v2_models.py` 顶层
> import 该类且 `model-cache-cpu-tests.yml` 在 `main` 跑绿，已排除静默全跳过）；`cpu-tests.yml` 与
> `cache-stability-tests.yml` 仍不改。GPU CI（`.github/workflows/gpu-ci.yml`）默认矩阵已扩为每模型 7 格共 14 格
> （新增 `cache_v2`、`auto_v2`，含 `V2` tag 段、`Cache V2 active`、全 context `Cache V2 Stats` 物理跳块及 auto 选栈
> 精确匹配的防假绿门），PR 作用域的 GPU CI 运行（open PR 评论 `/run-gpu-ci` 或 `workflow_dispatch` 填 `pr`）还会在
> PR head SHA 发布并完结 `GPU CI / matrix` Check Run（`gate`/`report` 持 `checks: write`；脚本 checkout 自仓库默认
> 分支 `main`，被测代码 checkout 自 PR 当前 `headRefOid`）。14 格只覆盖 DBCache（v1/v2/auto）× Ulysses2 ×
> torchao FP8+compile 固定组合，不替代 §1–§7 其他量化/offload/CP 变体的长尾验收。
>
> 2026-12-29 SeaCache × compile 归因更正：`test_seacache_v2.py` 扩至 20 函数 / 29 用例（新增 `:906` compile 下
> `mc=0` vs 无缓存 compile 逐比特、`:944` compile vs eager 逐拍决策/输出/SEA anchor 一致，`eager`/`aot_eager`
> backend）。查明 2026-12-21 FLUX `SeaCache compile` 28.289 dB 是对 eager `stock` 的跨基线值，纯 Inductor regional
> compile（不开缓存）自身对 eager `stock` 就有 28.316 dB（seeds 1/2 为 30.947/35.013 dB）；`mc=0`+compile 与纯 compile
> PNG sha256 一致（PSNR `inf`），同基线下 `compile SeaCache` 对 `compile` 基线 3 seed 为 38.558–41.698 dB（eager 为
> 38.615–41.994 dB），运行时无 bug，不改 `src/`；仅更正文档归因并补守门测试。
>
> 2026-12-29 `cache-stability-tests.yml` CI 扩容（经用户明确授权改此一个 workflow）：新增 **47 个**此前未在任何 workflow
> 出现的测试文件（19 个 cache/calibrator/FoCa/config/CLI 参数套件 + 28 个 block adapter 契约套件），连同 main 已有 7 个
> （含 `test_cache_v1_inplace.py`）共 **54 文件 / 54 个一文件一 step（不带 `-x`）**，头注释列表与 steps 同步。`install_deps` 仅新增一行
> `pip install "einops>=0.8.1"`（与 `distributed-cpu-tests.yml` 一致，使 magi2/mova/ph3_image adapter 可用），不装 `torchao`/`soundfile`/`accelerate`/`ray`。
> 在干净 Python 3.12 venv 按 CI 原样安装（torch 2.16.0+cpu、diffusers 0.43.0、transformers 5.27.1、pytest 9.2.0、einops 0.8.2）下
> **54 个文件各自实测全绿**（合计 1007 passed, 5 skipped，其中新 47 文件 681 passed, 5 skipped；无整文件 skip 假绿；53 步连跑 376s，
> 加 `test_cache_v1_inplace.py` 合计约 382s）；共 635 个 `def test_` 函数 / 1012 个收集用例。因非核心可选依赖未纳入的包括 `test_stable_audio_3_adapter.py`（裸 `import soundfile` 在无
> soundfile 环境必失败）、`test_parallel_params.py` 与 `test_launch_config.py`（各 1 例需 torchao float8 环境支持，在核心依赖环境必失败）。未改其他 workflow。
>
> 2026-12-29 V2 残差基线块内原地改 fail-closed 守卫：`BlockCoordinator`（`coordinator.py`）新增基于 `_version` 的残差基线检查：
> ① 块 0 首次 dispatch 记录 `original_hidden` 版本，在 `_decide` 算 Fn 残差前（`mark_step_begin`/`can_cache` 之前，
> `record_step and preserve_history` 门控）比对；② 对 `fn_hidden`/`fn_encoder` 按 **Mn 块窗口**（Mn 块 `_prepare_dispatch`
> 入口到 `_finish_dispatch` 出口、`bn_stored` 前）比对——只拦**块内部**原地改（含原地改后再返回新 tensor 的重绑定），不改变
> loop 在两块之间原地写的既有 replay `_assert_transport` 语义。抛 `RuntimeError`（含 `residual baseline`）后由 pass 快照回滚
> buffers/步数/cached_steps；inference tensor 先经 `torch.is_inference` 短路返回 `None` 跳过（绝不因读 `_version` 崩溃），
> `.data`/numpy/storage 直写不 bump `_version` 亦不在覆盖范围。测试放在已在 CI 的 `tests/api/test_cache_v2.py`（新增 5 函数 / 46 用例），
> **不改任何 workflow**；`test_cache_v2.py` 全文件 184 passed（基线 138 + 新增 46，基线红测 44 负向全 `DID NOT RAISE` + 2 正向 pin 通过），
> `cache-v2-tests.yml` 13 文件加 SeaCache/boundaries 共 15 文件在 `cdit` 与裸依赖模拟下均 15/15 通过；Code-Review 后另补跑
> `test_cache_lifecycle.py`（148 passed）、`test_cache_params.py`（52）、`test_refresh_context.py`（19）、`test_cache_v2_models.py`（53）亦全过。
>
> 2026-12-29 v2 SeaCache hybrid `cfg×mp` 分支子组归约修复（R31 残留④收口）：`cache_manager.py` 新增独立
> `seacache_cfg_parallel_similarity`（常规分支沿用 `_seacache_current_key` 写入/清理生命周期，改用 `cfg_parallel_similarity`
> 在分支 MP 子组归约 SEA indicator 统计量；separate-CFG 复用步复用已算 diff、不做相似度 `all_reduce`；`threshold>=1`/`<=0` 哨兵
> 与原 `seacache_similarity` 顺序一致），`can_cache` 仅在 `process_group is not None` 时走它，`seacache_similarity`/`similarity`
> 签名与旧非子组路径不变。触发条件仍为 `cfg_size==2` 且 `_flat_mesh` 已初始化且 `size()>1`；纯 CFG 零通信、外来无 `_flat_mesh`
> metadata 与内建 `enable_cfg_parallel` 拒 v2 边界不变。测试均在既有 CI 文件（未改任何 workflow）：翻转
> `test_v2_cfg_seacache_hybrid_uses_branch_process_group` 并新增 4 个单测函数（共 5 函数 / 7 用例），`test_cache_v2.py` 在 rebase 前
> 单独分支为 144 passed，rebase 叠加前序原地改守卫 PR 后全文件为 190 passed；
> `test_tiny_cpu_parallel.py` 新增 2 条真实 Gloo（4-rank 子组 diff/判决隔离 + 2-rank 纯 CFG 零 `all_reduce`）。
>
> 2026-12-29 后续契约与可观测性小专项（S1/S2，不改任何 workflow、纯 CPU 测试）：R05（`cache_type` kwarg 严格解析与 `NONE` 跳过缓存）、R12（`is_cached` 多 transformer/list 全查 `all` + 重复 enable 告警）、R14（ControlNet adapter 透传 `kwargs`/`v2_contract` 与 `skip_post_init`）、R20（FoCa `_last_approx_step` 同拍重调告警与探针断言化，递归算法不改）、R26（`summary` 分位数剔除 `-1.0`/`-2.0` 哨兵与非有限值，全哨兵时保留表格首列真实步数整数、分位列填 `-` 占位以兼容 GPU CI 解析，多栈数值口径与 `_S` 标签不变）、R27（51 个 adapter 系列模块按原序逐模块隔离 `(ImportError, AttributeError)`、三表回滚半注册前缀、`import_failures()`/`failed_prefixes()` 可观测与失败前缀明确报错）已收口。`tools/v2_adapter_audit.py` 拆出 `build_report()` 并在已在 CI 的 `test_block_adapter_register_owned.py` 中钉住注册完整性、语义前缀遮蔽顺序与精确 9 个强制全算 surface 集合。所有新增测试均放在已在 `cache-stability-tests.yml` 的 5 个既有文件中，54 文件/54 step 清单不变。用例规模实测（与 §1 同一 `^\s*def test_` 口径）：54 文件 `635 → 658` 个 `def test_` 函数（净增 23，5 个改动文件 95 → 118）/ `1012 → 1049` 个收集用例（净增 37，5 个改动文件 172 → 209）。在裸核心依赖 venv（无 accelerate/ray/torchao/soundfile）按 CI 逐文件隔离方式串行实测 54/54 全过：合计 **1044 passed, 5 skipped**（5 个 skip 全部为既有可选依赖跳过，37 条新增用例全部通过、0 新增 skip）；`cdit-latest` 环境 5 个改动文件合计 **209 passed**。
>
> 范围：`DBCacheConfig(mode="v2")` 与 **并行（CP / TP / USP / CP+TP）、量化、layerwise offload、
> 更多模型 E2E** 的覆盖性支持与验收矩阵。`fullgraph=True` / CUDA Graph 在 v1 下也难支持，
> 不是 v2 专属缺口，当前与未来均不作为支持目标；SoftCache 不在 cache v2 支持范围（后续不再
> 讨论对 v2 的支持或改造方向），SeaCache probe × v2 已完成 CPU tiny 专项验证
> （`tests/api/test_seacache_v2.py`，2026-12-29 更新为 20 函数 / 29 用例：已覆盖 mc=0 逐比特、SEA 门控、AB index、scheduler 派生 `flow`/`vp` AB、separate CFG 分支 anchor、calibrator 组合、whole-module `fullgraph=False` compile、双栈 v1/v2 AB 一致、compile 下 `mc=0` 逐比特与逐拍决策/anchor 一致；另有 2026-12-21 FLUX.1-dev 与 Qwen-Image-2.1 Turbo 关 KV 真机证据；CP/TP/Ray 与 L1-diff 前缀仍未验证）。
> **路线决定（2026-12-17 更新）**：除已明确 out-of-scope 的项外，v2 剩余问题主要是测试覆盖/验证矩阵
> 缺口，不是已知架构阻塞；非 auto 的 `mode` 默认仍为 v1，至少等到 cache-dit v2.0.0 再评估全局切换；
> auto cache 则默认 v2，显式 `mode="v1"` 保留旧行为。
> **测试重点与权重缺失处理（2026-12-17）**：后续优先测试并行组合、量化、`AutoBlockAdapter` × Cache V2、
> 生命周期/错误路径、集成入口（Ray / serve / CLI）。18 个已迁移 normalized-v2 家族的真机 E2E 本地缺权重时，
> 先按 `cache-dit-model-integration` skill 的 `references/model_download.md` 走 ModelScope 优先（`modelscope-hub`）
> / hf-mirror fallback 尝试下载并用环境变量接入；**确实无法下载的，至少保留 CPU tiny 模拟测试即可满足最低覆盖**。
> **所有模型（cache v1/v2）的通用最低基线**都是 CPU tiny 模拟 / contract 守门测试；其他模型家族/default-contract
> adapter 数量多、多数非热点，只做该 CPU 基线即可，不要求全量真机 E2E。

## 0. 状态图例与通用验收纪律

### 状态图例

| 标记 | 含义 |
|---|---|
| ✅ verified | 当前 HEAD 有可复现测试/真机证据（附测试名或产物路径） |
| ⚠️ partial / caveat | 有覆盖但只到 CPU tiny / 单案例 / 已知限制，不能当全面支持 |
| ❓ untested | 代码路径存在但**无 v2 专用验证**；不得凭 `validate_parallel()` 或 v1 测试宣称支持 |
| ⛔ rejected / unsupported | 代码显式拒绝或结构性不支持（需给用户清晰报错/文档） |

### 验收口径（所有 lane 共用，不可跳过）

- **固定 seed**（通常 `seed=0`）；compile 路径存在 run-to-run 底噪：同配置重复跑测底噪，不要求与 eager
  逐位一致；`backend="eager"` 只允许用于 CPU 单测验证 Dynamo trace / `is_compiling()`，**不得作为性能证据**。
  E2E 一律默认 inductor（不传 `backend`）。
- **默认尺寸与默认步数**做最终模型 E2E（例如 FLUX.1-dev `1024x1024, steps=28`；Qwen-Image-2.1
  `1024x1024, steps=40`；具体按模型 preset），开发期可先缩尺寸冒烟。
- **命中与执行计数必须一起看**：`cached_steps > 0` 且 `compute_blocks < dispatch_blocks`（forced-only
  模型应断言 `compute_blocks == dispatch_blocks` 且零命中）；单看“不抛异常/输出有限”不算通过。
- **`max_cached_steps=0` 逐比特回归**：每个新组合至少在 CPU tiny 或 eager 路径给一个 `mc=0` 对 stock
  逐比特用例；forced full-compute 路径必须精确。
- **精度**：`cache-dit-metrics psnr --psnr-type skimage`（peak/量纲口径按仓库现有 metrics）；必要时补
  SSIM / 人工目检，量化与 `fp8×compile` 场景必须看视觉，不能只报 PSNR。compile 臂与无 cache 的
  compile-vs-eager 基线同量级漂移才算正常。
- **并行精度**：多 rank 输出与单 rank/参考实现对比（`rtol/atol` 按 dtype 定，bf16 常用相对误差
  `< 5e-2` 的命中档、`< 2e-3` 的 mc=0 档；以现有测试为准），同时断言每 rank `stats` 一致、无 rank 判决分叉。
- **产物与日志**：开发验收落 `cache-dit/.tmp/<task>/`（如 `.tmp/v2_coverage/<lane>/`），保留日志、图、
  pytest 输出；测试资产默认保留由用户决定是否清理。
- **顺序契约**：`enable_cache` 在 compile / offload 之前；v2 安装延迟到首次 forward（pending install），
  首次 forward 之后不再接受外部改写 `transformer.forward` 签名。量化在 `enable_cache` 之后、compile 之前。
- **收尾**：每个组合都跑一次真实模型 lifecycle（`enable → disable → enable`、同类双实例、
  `disable_cache(pipe.transformer)` 后重入、`load_configs` YAML 入口），参考 `caching-stability.md` §11。

## 1. 当前基线与已覆盖摘要（2026-12-15）

| 能力 | 当前状态 | 证据 / 备注 |
|---|---|---|
| 单卡 v2 eager / compile（stock FLUX.1-dev、stock Qwen-Image-2.1） | ✅ verified | `tests/api/test_cache_v2.py`（170 passed，含 18 compile 相关；`CUDA_VISIBLE_DEVICES=""` 下 compile 子集 18 passed）；E2E 见 `.tmp/v2_guards/flux_v2*.log` / `.tmp/v2_guards/qwen21_v2*.log`：FLUX v2 eager 9.72s / fp8+compile 4.18s，Qwen21 v2 6.34s / fp8+compile 3.47s |
| 单卡 v2 生命周期 / 模式继承 / 多 stack / CP residual hook CPU 单测 | ✅ verified | `tests/api/test_cache_v2.py`（tiny CPU 模型，非真机权重） |
| 18 个 v1 functor 族 × normalized-v2 surface 全量迁移 | ✅ CPU tiny（2026-12-16） | 每族注册 `v2-normalized` surface（17 个按精确 target 自动挂载 + Qwen-Image 2.1 显式 `qwen_image21.cp`）：`tests/api/test_cache_v2_normalized_passes.py`（全部 18 族 lifecycle/显式 `allowed_parallel_axes`/scheduling field 优先级与冲突/legacy→v2 绑定、basic/stream/state 族的 `mc=0` 逐比特与真实命中、排除 `_is_patched`、auto eager+deferred 含 HiDream/WanAnimate2 canonicalize、显式契约冲突与 CP requires）；`test_cache_v2_{basic,kv,stream,state}_functors.py` 覆盖各族行为；HiDream/BriaFibo/WanVACE 由 safe full-compute 改为常规命中。真机 E2E 缺权重时按 ModelScope 流程尝试下载，无法下载时 CPU tiny 模拟测试即可满足最低覆盖 |
| Qwen-Image-2.1 normalized-v2 `cp_ulysses` 2-rank parity | ✅ verified（tiny） | `tests/parallelism/test_qwenimage21_cp_normalized_tiny.py`：2 GPU，with/without KV cache 与 mask，`cached_steps>0` 命中档，KV head sharding 断言；需补真机权重 E2E |
| CP 真机 E2E（Ulysses2 × v2 × eager/compile） | ✅ verified（2 rank） | `.tmp/v2_guards/qwen21_v2_cp2*.log` / `.tmp/v2_guards/flux_v2_cp2*.log`（2026-12-16 无 env，GPU 6/7）：FLUX.1-dev `flux` 1024²×28 CP2+compile 5.27s vs 单卡 eager 9.72s（PSNR/SSIM 见 `CACHE_API_V2.md`）；Qwen-Image-2.1 `qwen_image_21` 1024²×40 CP2 4.14s / CP2+compile 3.66s vs 单卡 6.34s；stats 与单卡一致（7980/4620/140/60/0 与 6400/2370/200/130/10），`cached_steps>0`、无 `recompile_limit`；目检正常 |
| FLUX.1-dev CP4 / Ring-only / USP 真机 E2E（无 env） | ✅ verified（2026-12-16） | `.tmp/v2_parallel_extend/`：CP4（`ulysses=4`）eager 3.54s / compile 3.18s；ring=4 eager 4.31s / compile 4.07s；ring=2 eager 5.46s / compile 4.99s；USP（`ulysses=2,ring=2`）eager 3.56s / compile 3.36s。stats 全为 `7980/4620/140/60/0`，每个 rank 一致（`CACHE_DIT_FORCE_ONLY_RANK0_LOGGING=0` 采集）；PSNR/SSIM 见 `CACHE_API_V2.md`，目检正常；默认 native attention 后端 |
| 其他模型 CP4/ring/USP 与归一化 surface 的 ring | ⚠️ CPU 契约已声明；真机待测 | 18 个 v2 surfaces（17 自动挂载 + Qwen21 显式）均显式声明 `allowed_parallel_axes`（无默认全轴回退）：Qwen21/Ernie/QwenImage-ControlNet/BriaFibo/BriaFibo2/MotifVideo/WanAnimate2 允许 `cp_ulysses`+`tp`（无 ring）；Flux/Chroma/ZImage-ControlNet/WanVACE/LTX2 允许 CP Ulysses/Ring+TP；DiT 允许 CP Ulysses/Ring（无 TP）；HiDream/Cosmos3/SANA-WM Refiner 允许空集，HunyuanDiT/GLM-Image 仅 `tp`。除 FLUX/Qwen21 外尚未补真机多 rank 臂 |
| TP | ✅ verified（2 rank，2026-12-16） | FLUX.1-dev TP2 5.85s / TP2+compile 5.16s；Qwen-Image-2.1 TP2 4.73s / TP2+compile 4.27s，stats `6400/2370/200/130/10` 与单卡一致，PSNR 30.94 / 30.92 dB。`V2Contract.reject_parallel` 已整体移除，TP 不再被契约拒绝；离线 CPU 守门见 `test_v2_accepts_a_parallelized_transformer` |
| USP（ulysses + ring 混合） | ✅ verified（4 rank，2026-12-16） | FLUX.1-dev `ulysses=2,ring=2` 1024²×28 eager 3.56s / compile 3.36s，每 rank stats `7980/4620/140/60/0` 一致；其他模型与 Qwen21（不支持 ring）未测 |
| CP+TP（hybrid） | ✅ verified（4 rank，2026-12-16） | Qwen-Image-2.1 `ulysses=2,tp=2`：eager 3.02s / compile 2.73s，stats `6400/2370/200/130/10` 与单卡一致，PSNR 30.94 / 30.92 dB（混合臂 SSIM 0.94158 / 0.94163，base 0.94152）。`NormalizedModelContract.allowed_parallel_axes` 现为 `{"cp_ulysses","tp"}`，`cp_ulysses` 才要求 pass |
| auto adapter × `float8_per_row` × {CP2, TP2, CP2+TP2} × {eager, compile}（FLUX/Qwen21） | ✅ verified（2026-12-16） | `.tmp/v2_auto_parallel/`：FLUX auto+fp8 CP2 5.31 / 3.32s、TP2 5.85 / 3.28s、CP2+TP2 3.66 / 2.37s（两 context：`transformer_blocks` 2660/1580/140/60/0 + `single_transformer_blocks` 5320/3100/140/60/0）；Qwen21 3.62 / 2.53s、4.64 / 2.94s、2.72 / 2.51s（stats `6400/2370/200/130/10`）；每 rank 一致，PSNR/SSIM 见 `CACHE_API_V2.md`，目检正常。FLUX auto 自 2026-12-20 起默认 `stacks_policy=all`（旧默认 longest 只缓存 single stack，残差 >0.12 零命中；当时命令里的显式 `stacks_policy=all` 现已不必需），多栈短栈由默认 `min_stack_blocks=4` 自动排除（存在 ≥4 栈才过滤，全小栈模型不过滤；4B FLUX.2 模型的 5 块栈在阈值 4 下保留）；Qwen21 延迟 auto 现于并行前应用注册归一化 recipe，落 `qwen_image21.cp` surface（CPU 守门 `test_qwen21_deferred_auto_normalizes_before_parallelism_and_keeps_the_surface`）；2 GPU 复测 CP2+fp8 eager 3.60s、stats 同旧值，输出图与旧运行逐字节一致（`.tmp/v2_auto_parallel/qwen21_auto_fp8_cp2_eager_review.png`） |
| 量化（TorchAO / cache-dit native / SVDQuant / MXFP4） | ⚠️ partial（子集已真机，2026-12-21 矩阵已更新） | 2026-12-21 已在 FLUX.1-dev 与 Qwen-Image 2.1 Turbo 默认尺寸真机验证：TorchAO `float8_per_row`、native FP8/NVFP4（含/不含 fused MLP）、FP6 W6A6、MXFP4（见 `CACHE_API_V2.md` 对应表；FLUX MXFP4 需配 compile）；SVDQ W4A4 仅 FLUX.1-dev 真机验证（SVDQ 本身 run-to-run 非确定，`mc=0` 按 `compute==dispatch` + run-to-run 地板判，不按 sha256）；未验证：SVDQ×Qwen-Image-2.1、INT8/INT4、量化×并行/offload 全组合；`enable_cache` 先于量化与 offload |
| Layerwise offload（含各 offload 变体） | ⚠️ partial（子集已真机，2026-12-21 矩阵 + 2026-12-28 搬运实测） | 2026-12-21 已真机：`layerwise`（含 async/sync 与 compile/auto）、`cpu_offload`、`sequential_cpu_offload`（FLUX/Qwen-Image-2.1）及 H3-Image `adaln_online`/`adaln_host`（见 `CACHE_API_V2.md` Offload and AdaLN modes 表，含自然阈值 PSNR/SSIM 与 `mc=0` sha）。2026-12-28 补充机制微基准（FLUX.1-dev 1024²×28 捕获输入 28 pass，`Fn=2,Bn=0`，`mc=0` vs `rdt=1e9` 高命中对照）：命中拍叶子子模块 onload pre-hook 不触发，H2D 大幅减少，`lw_sync` 25.75→2.18s（11.8×，H2D 666.5→64.0GB）、`lw_async` 16.33→1.90s（8.6×，H2D 666.5→86.3GB，含异步多预取）、per-block accelerate offload 58.16→4.97s（11.7×）、`accelerate.cpu_offload` 52.23→4.78s（10.9×，H2D 666.5→64.0GB）；故「offload×v2 命中只省算不省搬运」不成立，未改 offload 状态机，只补 CPU 叶子调用与字节计数测试与文档。硬拒配置（`validate_tp_compatibility`）：`tp_overlap=True` 禁 `cpu_offload`/`sequential_cpu_offload`/`layerwise`/`svdq` 四种 offload；`tp_sequence_parallel=True` 禁 `layerwise`/`sequential_cpu_offload`/`svdq` 三种（**不含** `cpu_offload`）。硬拒项标不支持/配置拒绝，**不得**写成已验证真机；TP×offload（非 tp_overlap 的 `cpu_offload` 等）与 `device_map`/`svdq` offload 的 v2 组合仍未验证 |
| 更多模型 E2E | ⚠️ partial | 真机 v2 E2E 已不止 stock FLUX/Qwen-Image-2.1：见 `CACHE_API_V2.md` 的 Auto adapter × v2 E2E（2026-12-21 多模型 image/video 表）、量化/offload 矩阵与 8 校准器真机表；未在表中的模型不自动外推。18 个 v1 functor 族已有注册 normalized-v2 surface 和 CPU tiny 验收（2026-12-16）；所有模型（v1/v2）至少要有 CPU tiny 模拟/契约守门测试，其他 default-contract 模型不追求全量真机 E2E；`tools/v2_adapter_audit.py` 2026-12-28 实测：83 前缀 / 19 个源码显式 contract（或 `v2_normalization`）/ 64 个 default-only / 17 个按 target 自动挂载 surface / 9 个 surface 仍对特殊输入或模式强算全块（`chroma.v2`、`flux.v2`、`glm_image.v2`、`hunyuan_dit.v2`、`ltx2.v2`、`qwen_image_controlnet.v2`、`sana_wm_refiner.v2`、`wan_animate_2.v2`、`zimage_controlnet.v2`）/ 无 recipe 的普通 adapter 保持 default contract |
| 已知 v2 边界与限制 | ⛔ / ⚠️ | SoftCache 不在 cache v2 支持范围（后续不再讨论该方向）；SeaCache probe × v2 已有 CPU tiny（`tests/api/test_seacache_v2.py` 20 函数 / 29 用例，含 compile/`mc=0` compile 逐比特/逐拍决策与 anchor/separate CFG/scheduler AB/calibrator）与真机（2026-12-21 FLUX.1-dev `SeaCache hit` 13.35s、对 eager `stock` 38.615dB，2026-12-29 同基线复核 `compile` 臂对同 compile 无缓存基线 38.558–41.698dB 与 eager 相当；Qwen-Image-2.1 Turbo 关 prefix KV 后 `no KV` 臂 2.72s、26.639dB vs `stock_nokv`）证据，CP/TP/Ray 与 L1-diff 前缀仍未验证；fused Qwen-Image 2.1 当前拒绝（`models/` fused pipeline 与 diffusers 重复组网，另行讨论 pass 范式，超出 cache v2 范围）；v1→v2 不可复用已 v1 lowering/normalized 模型，需重建；量化/offload/并行仅验证子集（见各行）；`UnifiedBlocks`/`mock_transformer`/`collect_unified_blocks` 覆写属 v1 兼容路径，v2 不需要且不要随意改写；`fullgraph=True`/CUDA Graph 在 v1 下也难支持，未来均不考虑（2026-12-28 起 v2 `_pre_forward` 对 Python 手动 `torch.cuda.graph` capture 也显式抛 `RuntimeError`）；`reject_parallel` 已从 `V2Contract` 与全部 adapter 移除（2026-12-16）；18 族已迁移 normalized-v2 surface，HiDream/BriaFibo/WanVACE 常规路径可命中，仅 ControlNet samples、KV `extract`/`write`、control/auxiliary/geometry 等特殊 pass 强制全算；异构 per-block tensor shape 可能触发 Dynamo 重编译上限退回 eager |

### 1.1 并行契约现状（实现前必须先查这里）

- `BlockCoordinator.validate_parallel()` / `NormalizedModelContract`：`allowed_parallel_axes` 默认空集；
  全部 18 个 v2 surfaces（17 自动挂载 + Qwen21 显式）均显式声明（无隐藏全轴默认）。Qwen-Image-2.1 normalized surface
  允许 `{"cp_ulysses","tp"}`，`cp_ulysses` 强制 `QWEN_IMAGE21_CP_PASS`，`tp` 无 pass 要求；WanAnimate2
  与 MotifVideo 分别以 `wan_animate_2.cp` / `motif_video.cp` 要求 `cp_ulysses`；其余 surface 的轴声明见
  §1 覆盖表与 `CACHE_API_V2.md` 覆盖矩阵。Planner 通过 `ensure_parallel_normalization()` 为已归一化模型
  安装 CP pass，stock/legacy 模型保留原 PatchFunctor fallback，且禁止把 legacy functor 混入 normalized
  record。
- 契约与护栏：normalized surface 的 `force_compute_*` / `auxiliary_*` / geometry / KV 字段成为权威来源，
  非 stock surface 存在时 `BlockContract` / `BlockCoordinator` 不再读 legacy `V2Contract` 调度字段；
  `validate_surface_compatibility()` 拒绝非默认冲突；v2-normalized pass 必须 `topology="preserve"`、
  `state_dict_policy="unchanged"` 且不得设置 `_is_patched`（`ModelNormalizer` 守门）。
- `V2Contract.reject_parallel` / `rejected_parallel_axes` 已彻底移除（2026-12-16）：v2 wraps the block
  callable a planner leaves in place，CP/TP/混合并行都能在 per-block dispatch 上跑。`_is_patched` 拒绝恢复
  并收窄为「非并行 planner 改写」：并行 planner 安装的 PatchFunctor（`_is_parallelized` /
  `_parallelism_config` 在场）放行，v1 lowering 后未并行的模型在 assemble/install 两处拒绝；
  `check_v2_reject_parallel` / `_check_rejected_parallel_axes` 同删。
- `CACHE_DIT_NORMALIZED_V2` env 已删除。`enable_cache` 通过 `parallel_request` contextvar 发布本次请求的
  并行轴（`axes_of(parallelism_config)`），Qwen21 adapter 在 `requested_parallel_axes()` 非空时自动选
  `qwen_image21.cp` normalized surface。`AutoBlockAdapter` 记录构造/`enable_cache` 时的 axes，延迟探针在
  `_inherit_registry_contract` 恢复发布；`enable_cache` 在并行 planner 之前预应用注册归一化 recipe，
  因此 `auto=True` 与注册 adapter 两条入口落同一 normalized surface（不退回 legacy PatchFunctor）。
- `_parallel_axes()` 识别 `cp_ulysses`、`cp_ring`、`tp`；`unknown` 表示 `_is_parallelized()` 但没有
  可识别的 config，stock surface 上报一次 warning；normalized surface 允许空集时直接拒绝，允许非空集时
  上报一次 warning 并仅校验可识别轴（兼容既有并行标记路径）。
- `auto=True` 在 v2 下继承 registry contract 时，对观测到的 `Forward_H_only` stack 不把
  `encoder_name` 缺席当成冲突（Qwen-Image 2.1 的 block 只吃 `hidden_states`，默认 `V2Contract`
  仍写 `encoder_name="encoder_hidden_states"`）；双流栈上 `encoder_name=None` 按冲突拒绝。
  Qwen21 auto+CP/TP/CP+TP 实测可跑（`.tmp/v2_auto_parallel/`，延迟 auto 已改为并行前归一化，
  落 `qwen_image21.cp` surface）。FLUX auto 自 2026-12-20 起默认 `stacks_policy=all`（旧默认
  longest 只缓存 single stack）；多栈短栈由 `min_stack_blocks` 自动排除，**当前默认是 4**（不是旧文写的 8；存在 ≥ 阈值栈才过滤，
  全小栈模型整体仍缓存；`include_blocks_names`/`exclude_blocks_names` 显式优先于 `min_stack_blocks`；阈值是绝对值，
  4B FLUX.2 变体的 5 块双流栈在默认阈值 4 下**保留**（`N=5 >= 4`），只有 `min_stack_blocks >= 6`（如 8）时才被尺寸守卫排除，
  显式 `exclude_blocks_names` 或 `stacks_policy="longest"` 也可排除它）。此外 auto v2 自 2026-12-28 起在 `enable_cache` 已知预算
  且无 modifier 覆盖 `Fn`/`Bn` 时另做 `Fn + Bn < N` 预算过滤（详见 `v2-auto-stability.md` §4）。
- `get_fn_residual()` 复用 v1 CP split hook 语义；`similarity(parallelized=True)` 走
  `all_reduce(AVG)` 归约 `mean_diff/mean_t1`。尚无“rank 判决分叉时全算”的专门处理；matrix 必须用
  多 rank 同 seed 测试证明一致性，或补同步护栏。
- 并行 lane 的子系统细节路由到 `cache-dit-distributed`；模型 adapter/planner 路由到
  `cache-dit-model-integration`；本 skill 只管 caching 侧契约与验收口径。

## 2. 覆盖矩阵总表

优先级：**P1 = 先补齐支撑 v2 主流可用性 / 非 auto 在 v2.0.0 默认切换前必做；P2 = 扩展组合与长尾；P0 = 已完成的基线**。auto 默认已切 v2，非 auto 仍默认 v1（至少等到 v2.0.0 再评估全局切换），因此剩余覆盖工作主要是测试验证与矩阵收口。后续测试重心：**并行组合、量化、`AutoBlockAdapter` × Cache V2、生命周期/错误路径、集成入口**；auto 不带 mode 的用例必须断言实际落 v2，显式 v1 用例继续守门旧行为。**所有模型 v1/v2 的通用最低基线是 CPU tiny 模拟/契约守门测试**；18 个 normalized-v2 家族补真机 E2E 时按 `cache-dit-model-integration` skill 的 `references/model_download.md` 走 ModelScope 下载，无法下载时保留 CPU 模拟即可；其他模型家族/default-contract adapter 不追求全量真机 E2E。

| Lane | L0 CPU / tiny | L1 单卡真机 E2E | L2 多卡 / 组合真机 | 当前缺口 | 优先级 |
|---|---|---|---|---|---|
| Baseline 单卡 v2（eager + compile） | ✅ | ✅ FLUX / Qwen21 | — | 更多模型（见 §7） | P0 已起步 |
| CP（Ulysses / Ring） | ✅ Qwen21 normalized `cp_ulysses` tiny | — | ✅ FLUX stock U2/U4/Ring2/Ring4/USP2×2 × v2 × {eager, compile} 真机（2026-12-16）；Qwen21 normalized CP2 4.14s / +compile 3.66s | 其他模型契约、Qwen21 ring（不支持） | P1 |
| TP | ❓ | ❓ | ✅ TP2×v2 真机（2026-12-16，FLUX 5.85s / +compile 5.16s，Qwen21 4.73s / +compile 4.27s；`reject_parallel` 已整体移除）；❓ TP4 / tp_overlap / local shards | TP4、tp_overlap、local_weight_shards | P1 |
| USP（Ulysses + Ring） | ❓ | — | ✅ 4-rank（ulysses=2,ring=2）FLUX eager 3.56s / compile 3.36s，stats `7980/4620/140/60/0` 每 rank 一致；❓ 其他模型 | 其他模型，Qwen21 ring 不支持 | P2 |
| CP+TP（hybrid） | ❓ | — | ✅ 4-rank（ulysses=2,tp=2）Qwen21 eager 3.02s / compile 2.73s，stats 与单卡一致；❓ 其他模型 | 其他模型、CP+TP+量化 | P2 |
| 量化 | ❓ | ✅ TorchAO `float8_per_row` × v2 × {eager, compile}（2026-12-16）；2026-12-21 增补 FLUX.1-dev / Qwen-Image-2.1 Turbo 真机矩阵：native FP8/NVFP4（±fused MLP）、FP6 W6A6、MXFP4（FLUX 需 compile）多数臂 + SVDQ W4A4（仅 FLUX.1-dev） | ❓ 量化×并行/offload、SVDQ×Qwen21 | SVDQ×Qwen21、INT8/INT4、量化×并行/offload（见 `CACHE_API_V2.md` 2026-12-21 表） | P2 |
| Layerwise offload | ⚠️ `_old_forward` 所有权单测；✅ CPU `cpu_offload` 搬运字节计数与叶子执行数单测（`test_cache_v2_quant_offload.py`，2026-12-28） | ✅ `layerwise` × v2 × {eager, +compile} × {async, sync}；2026-12-21 增补 `layerwise`/`cpu_offload`/`sequential_cpu_offload`（FLUX、Qwen-Image-2.1）与 H3-Image `adaln_online`/`adaln_host` 真机表；2026-12-28 机制微基准证实命中拍 Mn 块内叶子子模块 onload 不触发（lw_sync 11.8×、lw_async 8.6×、per-block accel hook 11.7×、`accelerate.cpu_offload` 10.9×，H2D 666.5→64.0GB） | ❓ offload × 并行（TP×offload 有硬拒） | `device_map`/`svdq` offload 与未列组合；硬拒：`tp_overlap=True` 禁 `cpu_offload`/`sequential_cpu_offload`/`layerwise`/`svdq`，`tp_sequence_parallel=True` 禁 `layerwise`/`sequential_cpu_offload`/`svdq`（不含 `cpu_offload`）——硬拒项标配置拒绝，不写成已验证真机 | P2 |
| 校准器（calibrator） | ✅ 8 家族 CPU 多锚点 parity、`mc=0`、apply/update 边界、forced/auxiliary、whole-module compile；2026-12-28 增补 8 家族 × v1/v2 pass 异常内部状态回滚单测 | ✅ 8 个 calibrator（TaylorSeer、HiCache、BRACE、BeziCast、DMD、FoCa、SVD-Cache、Residual Motion）2026-12-21 真机矩阵：FLUX.1-dev `hit` 8.75–9.38s（PSNR 19.79–21.87 dB，`mc=0` sha 全 ✓；SVD-Cache compile/auto、TaylorSeer/HiCache compile/auto 另测），Qwen-Image 2.1 Turbo `hit`（TaylorSeer/HiCache/BRACE/BeziCast 列出 2.41s，其余以 `CACHE_API_V2.md` 表为准，`mc=0` 全 ✓）。注意 R20（FoCa 重入幂等）未修，见 `v2-auto-stability.md` | ❓ 校准器 × 并行/offload | 部分 calibrator 在 Qwen-Image-2.1 的 compile/auto 臂未逐行展开、校准器×多卡并行未验证 | P2 |
| 更多模型 E2E | ✅ 18 functor 族 normalized surfaces CPU tiny（2026-12-16） | ⚠️ 部分模型有真机（`CACHE_API_V2.md` Auto adapter × v2 E2E 2026-12-21 多模型表 + 量化/offload/校准器表），其余未跑 | ❓ 多模型 × 并行/量化/offload | 模型分波次 + adapter 审计（`tools/v2_adapter_audit.py` 2026-12-28 实测：83 前缀，19 源码显式 + 17 自动挂载 surface，64 default-only；仍强制特殊输入/模式全算的 9 个 surface：`chroma.v2`/`flux.v2`/`hunyuan_dit.v2`/`qwen_image_controlnet.v2`/`zimage_controlnet.v2` 的 ControlNet samples、`glm_image.v2` write、`wan_animate_2.v2` extract、`sana_wm_refiner.v2` capture、`ltx2.v2` auxiliary inputs） | P1 / P2 |

## 3. 并行 Lane 详细规划

### 3.1 CP（Context Parallel，Ulysses / Ring）

**已有**：
- `tests/parallelism/test_qwenimage21_cp_normalized_tiny.py`（2-rank, tiny QwenImage21）：normalized-v2
  由 `enable_cache(transformer, parallelism_config=ParallelismConfig(ulysses_size=2))` 自动发布轴并选出
  `qwen_image21.cp` normalized surface（不再需要 env），覆盖 `use_kv_cache`/`use_mask`
  组合、`cached_steps>0` 命中档、每层 KV head 分片与单 rank 参考对比、disable 后清 instrumentation。
  注意其中 4 个 `expect_hits=False` 用例配置是 `max_warmup_steps=0/max_cached_steps=0`，最后一组才是命中档。
- `get_fn_residual()` / `cp_residual.py` 与 v1 共用 CP 残差切分 hook 语义。
- **2026-12-15 真机 E2E（Ulysses2 × v2 × eager/compile，默认 inductor，GPU 6/7）**：FLUX.1-dev（stock `flux`）
  1024²×28 eager 5.78s / compile 5.12s vs 单卡 eager 9.85s / compile 8.80s（compile 1.72x，PSNR compile
  32.39dB / eager 28.45dB，compile vs eager 29.86dB）；Qwen-Image-2.1（`qwen_image_21`，当时用
  `CACHE_DIT_NORMALIZED_V2=1` 启用 normalized surface，该 env 已于 2026-12-16 删除）1024²×40 eager 4.04s /
  compile 3.56s vs 单卡 6.38s / 5.73s（compile 1.61x，eager 与 compile 分别与单卡逐字节一致，compile vs
  eager 43.98dB）。2026-12-16 无 env 复测：Qwen21 CP2 4.14s / CP2+compile 3.66s（`parallel_request`
  contextvar 自动发布轴），FLUX CP2 compile 5.27s。两模型 `Cache V2 Stats` 与单卡完全一致
  （FLUX 7980/4620/140/60/0；Qwen21 6400/2370/200/130/10），日志/图见 `.tmp/v2_guards/`
  （`qwen21_v2_cp2*.log`、`flux_v2_cp2*.log`）。
- **2026-12-16 4-rank 真机 E2E（FLUX.1-dev，无 env，1024²×28，seed=0，GPU 0-3，默认 inductor）**：
  - CP4（`ulysses=4`）：eager 3.54s / compile 3.18s；PSNR 28.66 / 30.89 dB，SSIM 0.96048 / 0.96473。
  - Ring-only：`ring=4` eager 4.31s / compile 4.07s（PSNR 27.62 / 28.44 dB，SSIM 0.95913 / 0.96534）；
    `ring=2`（2 GPU）eager 5.46s / compile 4.99s（PSNR 28.68 / 27.92 dB，SSIM 0.96569 / 0.95673）。
  - 以上每臂 stats 均为 `7980/4620/140/60/0`，每个 rank 相同（`CACHE_DIT_FORCE_ONLY_RANK0_LOGGING=0`
    采集），无 `recompile_limit`，目检正常；日志/图见 `.tmp/v2_parallel_extend/`（默认 native 后端）。
  - Qwen-Image 2.1 的 normalized surface 只允许 `cp_ulysses`/`tp`，**不支持 ring/USP**。

**需要做（支持 + 测试）**：
- 真机 E2E：FLUX/Qwen21 的 CP2、FLUX CP4/ring/USP 已完成；缺 whole-module compile 臂、
  Qwen21 CP4（其 ring 不支持）、其他模型 CP/ring/USP。
- Ring CP（`cp_ring`）：FLUX stock surface 的 ring=2/ring=4 + v2 已真机验证；Qwen-Image 2.1 不支持 ring
  （normalized 契约未声明 `cp_ring`）；其他模型若需 ring 需补 planner/测试或明确声明不支持。
- Qwen-Image-2.1 CP 由 `enable_cache(..., parallelism_config=...)` 通过 `parallel_request`
  contextvar 自动发布请求的轴并选出 normalized surface（无需 env）；先构造 adapter 再 enable 的
  stock surface 路径走 legacy functor，也能安装并命中。Fused Qwen-Image-2.1 在 v2 下仍拒绝（见 §7；
  属 `models/` fused pipeline 与 diffusers 重复组网问题，另行讨论 pass 范式）。
- 契约与护栏：为 normalized surface 补齐 `allowed_parallel_axes` / `required_passes_by_axis`
  （`required_passes_by_axis` 的 key 必须 ⊆ `allowed_parallel_axes`；未列出的轴不需要 pass，
    `reject_parallel` 已移除）；stock surface 的并行轴仅告警一次；normalized surface 允许空集时未知轴直接
  拒绝、允许非空集时未知轴 warning 且只校验可识别轴（见 `coordinator.py` 的 `validate_parallel()`）。
- 跳过 block 时的通信/簿记：验证被跳过 block 的 CP per-block 通信不执行且不影响下一 block 输入布局；
  CP residual split 在 Fn 边界正确切分；多 stack / 多 context 各自独立。
- 与量化通信耦合（可选 P2）：`--quant-communicate-config`（需 Ulysses>1）、`ulysses_anything`、
  `ulysses_head_chunk`、`ulysses_async` 在 v2 下逐项决定支持或拒绝并补测试（目前无 v2 证据）。

### 3.2 TP（Tensor Parallel）

**已有**：2026-12-16 真机 TP2 验收：FLUX.1-dev 5.85s / +compile 5.16s；Qwen-Image-2.1 4.73s / +compile
4.27s，stats `6400/2370/200/130/10` 与单卡一致，PSNR 30.94 / 30.92 dB。`enable_cache` 自动发布 `tp` 轴，
Qwen21 normalized surface 允许 `{"cp_ulysses","tp"}` 且只有 `cp_ulysses` 要求 pass。

**需要做**：
- 在 stock FLUX.1-dev 与 Qwen-Image-2.1 上跑 TP2 / TP4（`enable_cache(..., parallelism_config=...)`
  自动发布轴，无需 env）：`--parallel-config 'tp=2'`（或 `tp=4`）+ `mode=v2`，eager 与 compile 各一臂；
  单卡 vs TP PSNR/相对误差；`cached_steps>0`、`compute<dispatch`；每个 rank 的 stats 一致。
- 关注 cache 跳过 block 时 TP 通信是否被正确跳过，以及 block 边界 hidden 张量布局（TP 分片/复制）
  与缓存残差 buffer 的匹配；验证 `enable_cache` 与 TP mesh 初始化顺序、多 stack/多 transformer。
- `tp_overlap`（SM120 TP2/TP4 Green Context）、`local_weight_shards`（Ray/HSDP 分片）与 v2 的组合：
  先做 smoke + 命中数值，再决定是否支持；若不支持要明确拒绝而不是静默退化。
- 与量化组合：TorchAO FP8 per-row / NVFP4 × TP × v2（见 §4），以及 `--parallel-config 'tp=2,text=true'`
  等组件并行不改变 transformer 契约的冒烟。
- 需要时扩展 `NormalizedModelContract.allowed_parallel_axes` 增加 `tp` 与对应 required pass；
  或确认 stock surface 的 TP 可直接工作并加测试守门。

### 3.3 USP（Ulysses + Ring 混合序列并行）

- 定义：`ParallelismConfig.usp_enabled()` = `ulysses_size > 1` 且 `ring_size > 1`
  （`src/cache_dit/distributed/context_parallel/usp.py` 的 `USPAttention`，world ≥ 4）。
- 现状：**✅ FLUX.1-dev 4-rank 真机已验证（2026-12-16）**：`ulysses=2,ring=2`、1024²×28、seed=0、
  `mode=v2`，eager 3.56s / compile 3.36s，stats `7980/4620/140/60/0` 每个 rank 一致，PSNR
  28.53 / 29.02 dB、SSIM 0.96594 / 0.95923，目检正常；日志/图见 `.tmp/v2_parallel_extend/`。
  `qwen_image21.cp` normalized surface 允许 `cp_ulysses` 与 `tp`，未声明 ring/USP（Qwen21 不支持）。
  现有 `tests/parallelism/test_templated_usp.py` 等仍只是 attention/planner 级别测试。
- 需要做：
  - 其他模型 4-rank（`ulysses=2,ring=2`）实验；若需要 normalized surface，补 `cp_ulysses`+`cp_ring`
    axis 与 required passes，或明确判定仅 stock surface 支持。
  - 其他模型测试：4-rank 输出 vs 单卡参考；命中档 `cached_steps>0`；KV/prefix cache（若模型有）按 USP
    head/sequence 分片正确；skip/compute 交替时 ring/all2all 通信不悬挂；eager + compile。

### 3.4 CP+TP（Hybrid CP/TP）

- 定义：`ParallelismConfig.hybrid_enabled()` = CP（ulysses 或 ring）且 TP；world ≥ 4（含 USP 时 ≥8）；
  3D mesh 布局 `[ring, ulysses, tp]`（`distributed/config.py:298-305`）。
- 现状：2026-12-16 真机 4-rank 验收 Qwen-Image-2.1 `ulysses=2,tp=2`：eager 3.02s / compile 2.73s，
  stats `6400/2370/200/130/10` 与单卡一致，PSNR 30.94 / 30.92 dB（混合臂 SSIM 0.94158 / 0.94163，
  base 0.94152）；`qwen_image21.cp` 的 `allowed_parallel_axes={"cp_ulysses","tp"}`，仅 `cp_ulysses`
  要求 pass。其余 stock surface 的 CP/TP 同时开启尚未真机验证。
- 需要做：
  - 其他模型 4-rank 基线组合：`ulysses=2,tp=2`（FLUX.1-dev stock，及其他需要的 normalized surface
    扩展 `allowed_parallel_axes` + required passes 或判定仅 v1）。
  - 测试：输出 vs 单卡 / CP-only / TP-only 参考；`cached_steps>0` + `compute<dispatch` 每 rank 一致；
    决策 all_reduce 在 hybrid mesh 上的 group 语义（避免跨 TP 重复/漏归约导致 rank 分叉）；skip block
    通信簿记；eager + compile；与文字/VAE 组件并行（`text=true,vae=true`）不改变 transformer 契约。
  - 与量化通信量化 `--quant-communicate-config`（需要 Ulysses>1）组合列为 P2 长尾，未验证前不宣称支持。

## 4. 量化 Lane

**现状**：v1 与非 auto 默认路径的量化/offload 套件在 `tests/quantization/`，但**无显式 `mode=v2` 覆盖**；auto 默认 v2 后，涉及 auto 的新增量化用例必须断言解析模式，避免把两条路径混写。CLI 顺序为
`enable_cache` → 量化 → compile/offload，v2 pending install 发生在首次 forward（此时量化后的模块已到位）。
`Enable cache` 前移/后移的边界应继续在文档中写死为“先 enable_cache 再量化”。

**代表类型（按优先级）**：
1. **P1**：TorchAO `float8_per_row`（单卡首选档）在 FLUX.1-dev / Qwen-Image-2.1 上跑通 v2 eager 与
   v2+compile；`--quantize-config 'float8_per_row'`（或带 `text:float8_weight_only`）。
   - 覆盖 `fp8×compile` 语义风险（历史已知：只有 fp8+compile 同时在场会出现幻影物体；必须 PSNR+视觉
     验收，给未量化 baseline 与 v1 同配置参考；compile 臂 run-to-run 测底噪）。
   - 验证量化后 block forward 在 Dynamo 下无额外 guard/重编译风暴（结合 `recompile_limit=8` 单测、
     或 GPU toy 探针）。
2. **P1/P2**：cache-dit native FP8（`backend=cache_dit` + float8 系列）与 `fp8_fused_mlp` /
   `fp4_fused_mlp`（后者要求 `nvfp4`）；native FP6 weight-only / W6A6（#1560）也需补 v2 臂；
   确认 v2 per-block wrapper 与 fused op 的顺序/编译图兼容。
3. **P2**：SVDQuant `svdq_*_dq`（先 native runtime / int4_dq 或 nvfp4_dq，再 `runtime_kernel=cute`、
   `lora_layout=row_major`、`--offload-config svdq`）；few-shot 需验证 deferred compile callback
   （`_register_deferred_few_shot_compile_callback`）与 v2 pending install 的时序；注意 SVDQ E2E 出图
   run-to-run 不可复现（只报区间/同骨架对比），不能用单次 PSNR 判别 kernel。
4. **P2**：TorchAO INT8/INT4 weight-only、`nvfp4` / `nvfp4_weight_only`、`mxfp4_weight_only`（MXFP4
   文档口径必须配 compile 看精度）；文本编码器量化与 transformer 量化分别验证（v2 只包 transformer，
   但要确认 TE 量化与 cache 生命周期无冲突）。

**验收矩阵（每个量化家族至少这几行）**：
- 单卡 × {v2 eager, v2+compile} × {FLUX.1-dev, Qwen-Image-2.1}；输出 PSNR/SSIM vs 未量化 baseline
  与 v1 同配置参考；`cached_steps>0`、`compute<dispatch`、stats 与未量化 v2 同节奏；显存/耗时记录。
- 组合：量化 × TP/CP（按并行 lane 优先顺序）、量化 × layerwise/svdq offload、量化 × compile ×
  `fp8_fused_mlp`；`--quantize-config` 不传类型默认 `float8_per_row` 行为回归。
- `mc=0` 与量化：零缓存下 v2 与 stock（量化后）逐比特/容差一致；量化后 `disable_cache`/重启用
  lifecycle 不崩、不静默失去缓存。

## 5. Layerwise Offload Lane

**现状**：`installer.py` 在检测到 accelerate `_hf_hook.pre_forward` + `_old_forward` 时把 dispatcher
挂在 `_old_forward`；CPU 单测 `test_v2_old_forward_wrapper_is_owned_and_restored` 只验所有权恢复。
generic `layerwise` × v2 × {eager, +compile} × {async, sync} 已在 FLUX.1-dev 默认尺寸完成真机 E2E
（2026-12-16，11.61s/22.54GB vs 17.37s/2.68GB，stats 一致，见 §2）；`enable_cache` 必须早于 offload
（否则 forward 签名已变，installer 明确报错）。

**剩余工作**：
1. **generic `layerwise`（cache-dit 逐层 CPU offload，含 `async_transfer` / buckets / prefetch）**：
   - 重点量化：v2 跳过 block 时是否仍触发该 block 的权重搬运/同步（可能白付拷贝成本）；跳过时
     offload handle 状态是否一致；`disable_cache` 后 offload 仍可正常释放；compile + layerwise +
     pending install 顺序（CLI 为 cache → quant → compile → offload）。
   - `async_transfer=false` 与默认 async 已覆盖；仍需验证多 buckets/prefetch 不破坏命中。
2. **diffusers `cpu_offload` / `sequential_cpu_offload`**（accelerate `_hf_hook` 路径，已有 `_old_forward`
   分支）：FLUX/Qwen21 各做一臂；确认 `_hf_hook.pre_forward/post_forward` 每次 dispatch 仍执行、
   `release()` 恢复 `_old_forward`、二次 enable 安全。
3. **`adaln_host` / `adaln_online`**（streamed AdaLN 表、`torch.compiler.disable` graph break）：
   有 AdaLN host residency 的模型上验证 `enable_cache + compile + offload` 组合；现有限制
   （如 `adaln_host` 与 `cuda_graph` 互斥）保持拒绝测试。
4. **`device_map`（`device_map_balance`）/ `--offload-config svdq`**：先做与量化 lane 的组合 smoke
   （SVDQ few-shot 运行时 layerwise offload），确认 v2 contract 与 offload handle 释放路径。
5. **`auto` × offload**：先补 CPU tiny 契约与真实张量 probe 检查，再按热点模型补真机臂，确认
   deferred probe、pending install 与 offload hook 的顺序及重新 enable 后真实命中。
6. 统一验收：每条 offload 路线都断言 `cached_steps>0`、`compute<dispatch`、无权重丢失/泄漏
   （峰值显存 & 输出 PSNR）、`enable→disable→enable` 重入、以及与 compile 同时开启时无 Dynamo /
   offload hook 报错；若某路线结构性不兼容（如 group offloading 已知未完整支持），显式拒绝并文档化。

## 6. 更多模型 E2E Lane

### 6.1 优先级分波（先 mainstream / 默认 contract，后特殊契约）

**已做基线（✅）**：stock `flux`（FLUX.1-dev，FLUX double+single 双栈，57 block）与 stock `qwen_image_21`
（Qwen-Image-2.1，stock 非 fused）单卡 v2 eager + compile E2E；CPU tiny 测试覆盖 18 个 functor 族。

**Wave 1（P1：默认 clean-loop / 高使用率模型，补 CPU tiny 模拟与 contract 守门）**
先审计 adapter 是否 clean loop（无 per-layer 状态/额外流/control 注入）：SD3 / PixArt / Sana（非 WM 变体）/
Lumina / CogVideoX / Mochi / AuraFlow / EasyAnimate / CogView / Allegro / Helios / Krea-2 / Joy-Image /
Ovis / OmniGen / SkyReels-V2 / LongCat 等（以当前 `model_adapters/` + `supported_pipelines` 注册为准）。
- **2026-12-20 已落地 13 模型**（`tests/api/test_cache_v2_models.py` 的 `_WAVE1_CASES`，与热点 7 模型同 harness）：
  SD3 / PixArt / Sana / Lumina / CogVideoX / Mochi / AuraFlow / HunyuanDiT / CogView3Plus / CogView4 /
  EasyAnimate / Allegro / OmniGen。每模型三臂：注册 adapter 命中（`cached_steps>0`、`compute<dispatch`、
  除 Qwen-Image 2.1 的契约强制全算外 `forced==0`、atol=1e-5）、`mc=0` 逐比特（注册路径）、
  `auto=True` 冒烟（默认 v2；单块栈实测仍记录命中决策，但 `compute==dispatch`，不省算，
  因此不沿用原计划“单块栈零命中”的错误预期）。HunyuanDiT auto 按设计被 v2 循环体累积护栏拒绝（stock loop `skips.append`
  循环后消费），走注册 adapter；该文件已在 `model-cache-cpu-tests.yml` 运行清单内，无需改 CI。
- 本轮验收：auto adapter 123 passed / 3 skipped，`test_cache_v2_models.py` +
  `test_seacache_v2.py` 62 passed，Ray 透传 2 passed；全量 `tests/api` 固定顺序 HEAD/最终改动树
  对照（HEAD `9b2d2ce7`）均为相同的 25 个本地环境失败，最终改动树 2346 passed / 107 skipped，
  FAILED 集合差集 `introduced=[]`。完整日志在
  `.tmp/p1-coverage/{baseline,final}_full_api_deterministic.log`。
- 这些模型数量多且多数不是当前热点，**默认只补 CPU tiny 模拟/contract 守门测试，不要求逐个下载权重做真机 E2E**；仅当前热点/重点模型按需另补真机臂。
- 每个模型至少补一个 CPU tiny 模拟测试：默认 contract 与 loop 的 I/O/stream 契约、`mc=0` 逐比特、命中档统计（`cached_steps>0`、`compute<dispatch`）、forced/auxiliary 语义；防止未来 upstream block 改动造成静默错图。
- 若默认 contract 与实际 loop 不符（报错或输出错），补显式 `V2Contract`（或说明只能 v1），并加 CPU tiny 回归用例。

**Wave 2（P1/P2：已有显式 contract 的特殊模型，真机权重验证 + 组合）**
- Flux / Chroma ControlNet（control samples 强制全算；无 samples 时可缓存）；
- Cosmos3-Omni（`gen_seq`/`und_seq` 双流）、LTX-2 / Echo（`audio_hidden_states` 第二缓存流、
  STG/auxiliary 全算）、Bria-Fibo / Bria-Fibo-2（loop-lift 后常规 pass 可命中）、MotifVideo（本地切片
  多 stack；`motif_video.cp` 处理 CP Ulysses，并行待真机）、Z-Image-ControlNet、Qwen-Image-ControlNet、
  WanVACE（按层索引 hint 后常规 pass 可命中）/ Wan-Animate-2（extract/cached KV、条件层跳过、
  `wan_animate_2.cp`）、GLM-Image（KV read/write/refresh）、SANA-WM stage1/refiner（滑窗 KV、capture
  全算）、Ernie-Image（`x` hidden-only）、HiDream（loop-lift 后常规 pass 可命中）、HunyuanDiT。
- 每个都要验证 surface 语义：可缓存 pass 必须真命中；按 surface 强制全算的 pass（ControlNet samples、
  KV `write`/`extract`、capture、auxiliary/geometry 等）必须 `compute==dispatch` 且零命中且输出正确；
  KV 类模型验证 per-layer KV 写入完整、pass 边界 refresh；多 stack/多 denoiser 各 context 独立。
- **迁移决定（2026-12-16 已落地）**：HiDream、Bria-Fibo、WanVACE 已通过 registered normalized-v2
  surfaces（`hidream.v2` / `bria_fibo.v2` / `wan_vace.v2`）canonicalize，常规路径不再 forced-only 零命中；
  旧 v1 lowering 路径保留兼容。无真实权重下以 CPU tiny surface/lifecycle/命中测试验收；真机 E2E 需按
  `cache-dit-model-integration` skill `references/model_download.md` 的 ModelScope 优先流程先下载缺失权重
  （`modelscope-hub download --model <repo> --local_dir <dir>`，ModelScope 无镜像时再走 hf-mirror fallback），
  确实无法下载时保留 CPU tiny 模拟测试即可（所有模型 v1/v2 的最低基线）；不在运行时联网下载、不因缺权重
  把未测项静默标为已覆盖。

**Wave 3（P2：长尾 / 多模态 / 特殊架构）**
- 视频/音频/长视频变体、MoE/多专家、modular pipeline、fused/pipeline 覆盖（例如 MiniMax-H3 系列、
  MOVA、MAGI-2、NucleusMoE、LongCat 系列、Ming-Image、MOSS-Image、Kandinsky 6.0、Ideogram 4、
  Stable Audio 3、SANA-Video 系列等，按仓库实际注册表逐一盘点）。
- 这些长尾模型**以 CPU tiny 模拟/contract 审计为主**，不逐个下载权重做真机 E2E；仅当前热点/重点模型按需补真机臂。
- 对每个模型补一条“v2 支持结论”（支持 / 需 Normalize Pass / 仅 v1 / 拒绝原因），并检查
  `v2_unsupported_reason`、`force_compute_all`、KV mode、geometry inputs、
  output template、readonly streams 等声明是否完整。

### 6.2 未显式声明 v2 contract 的 adapter 审计

当前 `model_adapters/` 的 adapter 审计（2026-12-28 复跑 `tools/v2_adapter_audit.py`）：83 个注册前缀中
19 个在源码显式声明 `v2_contract` / `v2_normalization`，64 个 default-only（注：default-only 列表含内部 `_Flux2*` 前缀名，本段不逐一展开）；
18 个旧 functor 族中 17 个按精确 target 自动挂载 registered normalized-v2 surface/recipe，Qwen-Image 2.1
由 adapter 根据 requested parallel axes / 已有 normalization record 选择 `qwen_image21.cp`（源码显式
`v2_normalization`）。自动挂载发生在 `BlockAdapter.__post_init__` 与 `BlockAdapterRegister` 包装，跳过
已有显式 normalized surface/recipe、`_is_patched` 或混合/未注册 target 的模型跳过自动挂载；无 recipe 的
普通 stock adapter 继续走 default contract，需按模型 wave 轮询；`v2_normalization_required` adapter
（HiDream/BriaFibo/WanVACE/WanAnimate2）在未挂上 surface 时设置 `v2_unsupported_reason` 并拒绝 v2。
审计输出列出 registered surfaces、
`allowed_parallel_axes` 与仍强制全算的 surface（当前 `chroma.v2`/`flux.v2`/`hunyuan_dit.v2`/
`qwen_image_controlnet.v2`/`zimage_controlnet.v2` 的 ControlNet samples，`glm_image.v2` write，
`wan_animate_2.v2` extract，`sana_wm_refiner.v2` capture，`ltx2.v2` auxiliary inputs）。
行动项：
- 每个 wave 的模型至少补一个 CPU tiny 测试（frame/loop 边界、`mc=0`、命中档统计、forced/surface 语义），
  这是 v1/v2 所有模型的最低测试基线；无法下载权重不阻塞合入；
  防止未来 upstream block 改动造成静默错图。
- 审计脚本报告新增 registered v2 surfaces 与 forcing surfaces；后续新 adapter 若依赖 default contract，
  需在对应模型行记录验证证据或补 `v2_normalization` recipe。审计不变量已断言化（2026-12-29 起）：
  注册零导入失败、语义前缀遮蔽顺序与精确 forcing surfaces 集合由已在 CI 的
  `tests/api/test_block_adapter_register_owned.py` 直接调用 `build_report()` 守门（未改 workflow）。

### 6.3 模型 E2E 的统一检查清单（每个模型照抄）

1. 选择注册名 + 本地权重 env（如 `FLUX_DIR` / `QWEN_IMAGE_21_DIR`），避免 fused 名误用（Qwen21 v2
   不兼容 `_QwenImage21Pipeline`/fused transformer，会抛 `v2_unsupported_reason`）。
2. 单卡 `mode=v2` eager：默认尺寸、默认步数、seed=0、warmup 足够、`--cache-summary`；确认
   `Cache V2 active`、`Cache V2 Stats`（`cached_steps>0` / 期望 `forced_compute_passes`）、无
   `recompile_limit` 告警；保存图并算 PSNR/SSIM vs 无 cache 基线。
3. 单卡 `mode=v2` + `--compile-config 'transformer'`：同参数；确认 `Compiling repeated blocks`，
   默认 inductor；同配置复跑测底噪；对比 eager 的性能与精度。
4. lifecycle：`enable_cache → disable → enable`（含新 adapter / `disable_cache(pipe.transformer)` 重入）、
   YAML `load_configs`、`--cache-config ... auto=True`（不带 mode 必须断言默认落 v2；deferred probe 在
   `enable_cache` 解析实际模式，eager probe 同样默认 v2，只有目标 v1 时才显式传 `cache_mode="v1"`）；
   二次 enable 后仍真命中。
5. 把该模型的 status、最快/最慢臂、精度与发现写回本文件 §6 / 模型行；失败用例保留报错栈与日志。

## 7. 跨切面与已知拒绝项（每个 lane 都要顺带核对）

| 项 | 现状 / 计划 |
|---|---|
| `torch.compile` | regional 与 whole-module `fullgraph=False` 已修复并验收（2026-12-15），cell 要求每个模型 compile 臂走默认 inductor；Ulysses2×v2×compile 已在 FLUX/Qwen21 真机跑通（`.tmp/v2_guards/*v2_cp2*.log`）；`fullgraph=True`/CUDA Graph 在 v1 下也难支持，不是 v2 专属缺口，当前与未来均不作为支持目标，保持拒绝并留测试；2026-12-28 起 v2 `_pre_forward` 还在 `torch.cuda.is_current_stream_capturing()` 时直接抛 `RuntimeError`（拦截 Python 手动 `torch.cuda.graph` capture，防止 capture 时 Python 计数污染一次后 `replay()` 只重放单一分支） |
| SoftCache | 不在 cache v2 支持范围；v2 显式拒绝（transformer-level padded calls），后续不再讨论对 v2 的支持或改造方向；v1 路径保持现状，显示清晰报错；v1 SoftCache 原地改 scheduler sigmas 不纳入 pass 事务快照回滚（`enable_softcache=True` 时 `snapshot_pass_state` 返回 None） |
| SeaCache | ✅ CPU tiny 专项验证（`tests/api/test_seacache_v2.py`，2026-12-29 更新为 20 函数 / 29 用例）：mc=0 逐比特、SEA 门控命中（rdt=0.99）与超阈值拒绝、AB 步号、lifecycle/半释放重入、transformer-only ab_schedule 就地补步数、forced pass 清 anchor 后多 1 次 miss、forced 推进 AB index 而 auxiliary 不推进（`:654`）、scheduler 派生 `flow`/`vp` AB（`:571,609`）、separate CFG 分支 anchor（`:689`）、calibrator 组合（`:707`）、whole-module `fullgraph=False` compile（`:758`）、双栈 anchor 独立与 v1/v2 AB 一致（`:502,814`）、compile 下 `mc=0` 与无缓存 compile 逐比特一致（`:906`，v1/v2 × `eager`/`aot_eager`）、compile 与 eager 逐拍 `can_cache` 决策/输出/SEA anchor 一致（`:944`，`eager`/`aot_eager`）；真机 FLUX.1-dev（2026-12-21 `SeaCache hit` 对 eager `stock` 38.615 dB；2026-12-29 复核更正：`compile` 臂 28.289 dB 是对 eager `stock` 的跨基线值，纯 Inductor regional compile 自身对 eager `stock` 基线漂移为 28.316/30.947/35.013 dB（seeds 0/1/2），`mc=0`+compile 与纯 compile 逐像素一致 PSNR=`inf`，同基线下 `compile SeaCache` 对 `compile` 基线 3 seed 为 38.558/41.698/38.694 dB（eager 38.615/41.994/39.721 dB），运行时无 bug；Qwen-Image-2.1 Turbo 须关 prefix KV，`no KV` 臂 26.639 dB vs `stock_nokv`，常量 `seacache_feature_shape` 不能同时匹配 prefill+text 与 decode 长度）；CP/TP/Ray 与 L1-diff 前缀仍未验证；由 `.github/workflows/cache-v2-tests.yml` 独立 step 守门 |
| fused Qwen-Image-2.1 | v2 当前拒绝（`_cache_dit_v2_unsupported_reason`）；这是 `models/` 下 fused pipeline 与 diffusers 重复组网问题，超出 cache v2 范围，另行讨论是否将 fused pipeline 改为对标注 diffusers model 应用 pass 的范式，而非重写模型组网；cache 侧保持 v1 提示与 stock pipeline 的 v2 路径 |
| `UnifiedBlocks` / `mock_transformer` / `collect_unified_blocks` 覆写 | 仅 v1 兼容路径；v2 不走塌缩路径，不需要也不应改写这些钩子；保留现有 v1 兼容语义与 guard，不要随意改写 |
| v1→v2 原地切换 | 已 v1 lowering（尤其 v1+并行）的模型不能复用同一实例切 v2，需重建模型；已 normalized 模型再启 v1 也会拒绝（见 `CACHE_API_V2.md` 的 Re-enable 小节） |
| AutoBlockAdapter | auto 未指定 mode 默认 v2，非 auto 仍默认 v1；deferred adapter 到 `enable_cache` 才解析模式，eager probe 同样默认 v2，只有目标 v1 时显式 `cache_mode="v1"`；v2 下 `AutoBlockAdapter` 在 probe/并行前解析注册 adapter 并应用 `v2_normalization` recipe，probe 按 normalized surface 的 `hidden_name`/`encoder_name` 观测，eager/deferred 落同一 surface；每个未注册模型 wave 加 auto 冒烟并断言实际 cache mode。2026-12-28 起新增（见 `v2-auto-stability.md`）：① v2 已知预算时 `Fn + Bn < N` 预算选栈过滤（不改用户 `Fn`，未知预算不预过滤，安装前逐栈 `validate_cache_v2_config` 兜底）；② 可选 per-layer 参数探针后开启（`auto_switch_inputs` + 共享 `switched_on` 谓词）单 pass 强制全算并清两 CFG 分支残差历史（warn-once）；③ 找不到 block `for` 循环时静态检查升 `logger.warning`（comprehension/外部 helper 不覆盖、不硬拒）；④ 多 denoiser 报告附 `transformer_path`（`"transformer"` 仍为类名，单 denoiser 报告键不变） |
| 生命周期 / pass 事务 / 请求边界 | 2026-12-28 起（详见 `v2-auto-stability.md` 与 `caching-stability.md` §12）：v1/v2 pass 异常回滚 context 语义状态与 4 个 calibrator 槽位内部状态（`total_*` 物理计数与 SoftCache 不回滚；always_call hook + 下一次 `begin()` 懒回滚）；persistent context 在 `num_inference_steps > 0` 时 pre-pass 请求边界刷新（sep CFG pair 起点对齐、重复 `set_context` 幂等），`force_refresh_step_hint > 0`（transformer 调用单位）在 sep 下按首个 `tes >= hint` 的偶数 pair 起点对齐（不劈开 cond/uncond 且不改变 chunk hook 时机）；`refresh_context` 对 v2 全量校验后两阶段原子提交；calibrator-only `ParamsModifier`（R19）与 `maybe_refresh(None)`（R25）已修；顺序 CFG 自定义/未注册 pipeline 需显式 `DBCacheConfig(enable_separate_cfg=True)`；2026-12-29 起新增 v2 compute pass 残差基线块内原地改 `_version` fail-closed 守卫（Fn `original_hidden` 在 `_decide` 减法前、Mn `fn_hidden`/`fn_encoder` 按 Mn 块入口/出口窗口比对，`record_step and preserve_history` 门控，抛错经 pass 快照回滚；loop 块间原地写仍走原 replay `_assert_transport`；inference tensor 先 `torch.is_inference` 跳过不崩溃，`.data`/numpy/storage 直写不在检测范围，见顶部同日 changelog） |
| Ray / serve | Ray worker 透传 `mode`、`auto` 及 auto 选栈参数（`_maybe_apply_ray_optimization` → `enable_cache(..., parallelism_config=ParallelismConfig(use_ray=True))`）与 v2 counters（`dispatch_blocks_total` 等）；`RayPipelineEngine.cache_stats` 原本已 RPC 聚合，2026-12-28 补齐 `RayParallelEngine.cache_stats` 与 `DiTTransformerWorker.cache_stats`（均返回 per-rank `list[dict]` / 单 rank dict 含 `v2_contexts`），非 CFG 并行下跨 rank 累计计数不一致 warn-once（CFG 豁免、不比 per-request 列表）；Ray 无 `refresh_context` RPC，`enable_ray_parallelism` 不接 `BlockAdapter`（AssertionError）；多卡组合通过 launcher/serve 跑一臂；serve 禁止 fullgraph/cuda_graph/dynamic compile 等限制仍适用；serve HTTP 协议不暴露 per-request summaries（`SERVING.md` 已准确描述，未改） |
| 异构 per-block shape 栈 | 不同 tensor shape 的重复 block 可能超过 Dynamo `recompile_limit`（默认 8；CLI 提升到 1024/8192）退回 eager；长尾模型排查时用 `TORCH_LOGS=recompiles`/stats 检查，必要时把 per-layer 查询下沉到 disabled helper |
| 测试 CI / CPU 兼容 | 新增模型/组合单测优先用 tiny CPU + `backend="eager"`（只验 Dynamo trace），不依赖 GPU；GPU 真机验收放 `.tmp/` 产物与本文件证据；cache v2 专用 CPU 守门归 `.github/workflows/cache-v2-tests.yml`（新文件独立 step，已含 `test_normalization_qwen21.py`），模型 cache 守门归 `.github/workflows/model-cache-cpu-tests.yml`；`cpu-tests.yml` 仍不改；`cache-stability-tests.yml` 于 2026-12-29 经授权扩至 53 个文件（含 block adapter 契约与 calibrator/参数套件，见顶部同日 changelog）。GPU 真机快速回归可走 `/run-gpu-ci` 默认 14 格矩阵（含 `cache_v2`/`auto_v2` 防假绿断言，PR 上同步出 `GPU CI / matrix` Check Run），长尾量化/offload/CP 组合仍需按本矩阵按需补真机证据 |

## 8. 推荐推进顺序与最小交付

1. **M0（已完成）**：v2 单卡基线（FLUX.1-dev / Qwen-Image-2.1）+ v2×compile 修复与 CPU 回归 + 文档。
2. **M1（已完成基线，勿再按待办排期）**：TorchAO `float8_per_row` × v2 eager/compile、FLUX generic
   `layerwise` eager/compile 与 async/sync、FLUX/Qwen21 CP2/TP2，以及 FLUX CP4/ring/USP、Qwen21 CP+TP
   已有真机证据（见 §1–§3）；Wave 1 的 13 个模型（12 个 default-contract + HunyuanDiT 显式
   `hunyuan_dit.v2` 契约，auto 探针按设计拒绝）已完成 CPU tiny、注册路径 `mc=0` 与 auto 冒烟
   （见 §6.1）。这些模型的真机 E2E、TP4、其他 offload 变体不属于该已完成基线。
3. **M2（P1，当前推进）**：
   - auto 热点模型真机毕业：优先 FLUX.2-Klein（多栈/短栈过滤）、Wan2.2（多 denoiser）、MiniMax-H3
     （辅助短栈），按 §6.3 验收并与注册 V2 路径对照；
   - native FP8/NVFP4/FP6（weight-only / W6A6）× v2：先 FLUX/Qwen21 单卡 eager/compile，再按后端
     实际支持情况补并行组合，不强制全组合；
   - CLI / Ray / serve 现有入口的真实生命周期与每 rank counters 验收，不扩张 serving 功能。
4. **M3（P2）**：SVDQuant DQ/few-shot × v2、MXFP4/INT8/INT4；其他模型 CP4/ring/USP/CP+TP（4-rank）
   按“支持或显式拒绝”收口；其余 offload 变体与 `auto`×offload（cpu_offload / sequential / adaln /
   device_map / svdq）；Wave 2 特殊契约模型按需真机 E2E，Wave 3 长尾盘点；每个 lane 交付：
   - 可复现命令/脚本与 `.tmp/` 日志；
   - 新增 CPU 守门测试；
   - 本文件对应行状态更新（附 HEAD、日期、数字）。

## 9. 命令模板（占位符按机器/模型替换）

在 cache-dit 仓库根运行（环境 `conda activate cdit`；GPU 选用户许可卡号；不要把本文件的路径模板硬编码到脚本）：

```bash
# CPU 基线（无 GPU 也可跑；编译测试用 eager backend 仅验 Dynamo trace）
python -m pytest tests/api/test_cache_v2*.py -q
CUDA_VISIBLE_DEVICES="" python -m pytest tests/api/test_cache_v2.py -q -k compile

# 单卡 L1 E2E（默认 inductor；model_env/dir 按模型替换）
CUDA_VISIBLE_DEVICES=<gpu> <MODEL_ENV>=<MODEL_DIR> \
  python -m cache_dit.generate <model_name> \
  --cache-config 'DBCache,mode=v2' \
  [--compile-config 'transformer'] \
  --sampling-config 'height=1024,width=1024,steps=<default>,seed=0' \
  --warmup 2 --repeat 3 --cache-summary \
  --save-path .tmp/v2_coverage/<lane>/<model>_<arm>.png \
  > .tmp/v2_coverage/<lane>/<model>_<arm>.log 2>&1

# 指标
cache-dit-metrics psnr --img-true <base>.png --img-test <arm>.png --psnr-type skimage

# 并行（先用小步数冒烟再默认尺寸；度数乘积必须等于可见 GPU 数）
# --launcher local 直接起本地进程；加 CACHE_DIT_FORCE_ONLY_RANK0_LOGGING=0 可采集每 rank stats
CUDA_VISIBLE_DEVICES=<gpus> python -m cache_dit.generate <model_name> \
  --launcher local --parallel-config 'ulysses=2'   # CP2
  # --parallel-config 'ulysses=4'                # CP4 4-rank
  # --parallel-config 'ring=2' / 'ring=4'        # Ring-only
  # --parallel-config 'tp=2'                     # TP2
  # --parallel-config 'ulysses=2,tp=2'           # CP+TP 4-rank
  # --parallel-config 'ulysses=2,ring=2'         # USP 4-rank
  --cache-config 'DBCache,mode=v2' --compile-config 'transformer' \
  --sampling-config 'height=1024,width=1024,steps=<default>,seed=0' \
  --warmup 2 --repeat 3 --cache-summary

# 量化 / offload（与 cache 组合时顺序由 CLI 内部保证：enable_cache → quantize → compile → offload）
python -m cache_dit.generate flux --cache-config 'DBCache,mode=v2' \
  --quantize-config 'float8_per_row' --compile-config 'transformer' \
  --sampling-config 'height=1024,width=1024,steps=28,seed=0' --warmup 2 --repeat 3
python -m cache_dit.generate flux --cache-config 'DBCache,mode=v2' \
  --offload-config 'layerwise' --compile-config 'transformer' \
  --sampling-config 'height=1024,width=1024,steps=28,seed=0' --warmup 2 --repeat 3
```

## 10. 状态回写约定

- 每完成一条 lane/模型，更新对应表格的**状态、证据、数字、HEAD/日期**；未验证过的组合不要从 ❓ 直接
  改成 ✅。
- `fullgraph=True` / CUDA Graph 在 v1 下也难支持，不是 v2 专属缺口，当前与未来均不作为支持目标，
  不要为 v2 单独立项。SoftCache 已标记为不在 cache v2 支持范围，不再讨论对 v2 的支持或改造方向；
  fused Qwen 等若未来决定支持，必须先
  在 `cache_design_v2.md` 记录契约与风险，再修改本矩阵并补测试；若只是保持现状，保持清晰报错与文档。
- 新模型/新并行/新量化适配原则上先写 CPU tiny 守门测试，再做真机默认尺寸 E2E；发现的反例 append 到本
  文件对应行，不新建按日期的文档。
