---
name: cache-dit-ci-workflows
description: "cache-dit 的 GitHub Actions CI 全景与维护手册：现有 13 条 workflow 的触发/职责/耗时（6 条 CPU 测试 lane + build-wheel/pre-commit/check-mkdocs + 手动 GPU CI + PR/issue bot + stale），如何在本地用 CPU-only 方式复刻 CI（一次性 venv 或既有 conda 环境）、如何新增一条独立的 CI（尤其 CPU CI 必须从 CPU 索引装 torch，否则会拉 CUDA wheel 慢数倍）、以及触发条件、fork PR、required check、pytest 版本等踩坑。Use when running cache-dit CI locally, adding or editing a .github/workflows file, debugging a red or pending GitHub check, choosing which tests belong in which workflow, or reviewing a CI-only PR. 触发词：CI、workflow、GitHub Actions、新增 CI、本地跑 CI、CPU CI、CI 很慢、check pending、fork PR 不跑、cache-dit CI。"
argument-hint: '说明要做什么：本地复现某条 CI、新增一条 CI（跑哪些测试/是否需要 GPU/是否需要网络）、或排查某个红/挂起的 check。'
user-invocable: true
---

# cache-dit CI 工作流：现状、本地复现、新增

本 skill 只管 `.github/workflows/` 与它们的本地复刻，不管缓存算法、模型接入或算子实现。所有路径相对
**cache-dit 仓库根目录**（动态取：`ROOT="$(git rev-parse --show-toplevel)"`）。

## ROUTE FIRST

| 你在做什么 | 读哪里 |
|---|---|
| 想知道某条 CI 什么时候跑、跑什么、多久 | §1 |
| 在本地复现 CI 的红/绿 | §2 |
| 要给一批测试加 CI 覆盖 | §3（含 checklist） |
| 要改某条现有 workflow | §3.1 先看硬约束 |
| 排查 pending / 慢 / 突然红 | §5 |

## 1. 当前 CI 架构（13 条 workflow）

6 条 CPU 测试 lane（5 条共享 `cpu-tests`、`cache-stability-tests`、`cache-v2-tests`、`distributed-cpu-tests`、`model-cache-cpu-tests` + 独立装依赖的 `serve-cpu-tests`）与 `build-wheel`、`pre-commit`、`check-mkdocs` 为 `ubuntu-latest`、Python 3.12、GitHub 托管 runner；`gpu-ci.yml` 为 self-hosted GPU runner 的手动 CI（仅 `/run-gpu-ci` 或 dispatch）；`pr-review-bot`/`issue-task-bot` 先 gate 再调用 `.github/scripts/*`；`issue.yml` 为每周 stale cron。除 `issue.yml` 外都带 `workflow_dispatch`。
耗时来自 PR #1511 的实测（同一次 PR，四条并行）。

| 文件 | `name` | 触发 | job | 做什么 | 实测 |
|---|---|---|---|---|---|
| `build-wheel.yml` | `Build Wheel` | push/PR → main、dispatch | `build` | `python -m build --no-isolation --wheel`，产纯 Python wheel 并上传 artifact `cache-dist-wheel-py3.12`（15 天）。`fetch-depth: 0` + `fetch-tags: true` 供 `setuptools_scm` 取版本 | 54s |
| `cpu-tests.yml` | `Run CPU Tests` | push/PR → main、**`workflow_run: Build Wheel`**、dispatch | `Basic_CPU_Tests` | 4 个 api 测试：`test_forward_pattern` / `test_refresh_context` / `test_taylorseers` / `test_load_configs`，命令 `cd tests && pytest api/x.py -v -s -x`（**带 `-x`**）。安装复用 `.github/actions/install-cpu-deps`（最小依赖 `F/F`，见 §1.1） | 2m5s（接共享 action 前口径） |
| `cache-stability-tests.yml` | `Run Cache Stability Tests` | push/PR → main、dispatch | `Cache_Stability_CPU_Tests` | 54 个 caching 稳定性/calibrator/参数与 block adapter 契约测试文件（main 上 7 个 + 2026-12-29 扩容 47 个），拆 **3 个并行 matrix 分片**（`shard: 1/2/3`，每片 18 文件，`name: Cache_Stability_CPU_Tests (${{ matrix.python-version }}, shard ${{ matrix.shard }})`），分片内 bash 循环逐文件独立 `pytest` 进程、**不带 `-x`**、失败继续并在末尾汇总失败文件 `exit 1`；`install-cpu-deps` 装 `einops` + `accelerate`（不装 `ray`/`torchao`/`soundfile`），`timeout-minutes: 20`，job 级 HF 离线 | GitHub PR 原单 job 8m22s（#1618）→ 分片后待真机实测；本地 1 核串行跑 3 片循环各 193/211/227s |
| `cache-v2-tests.yml` | `Run Cache V2 Tests` | push/PR → main、dispatch | `Cache_V2_CPU_Tests` | 13 个 cache v2 测试文件（`test_cache_v2*`、functors、`test_seacache_v2`、normalized passes 等），一文件一 pytest step、不带 `-x`、复用 `install-cpu-deps`（`accelerate=true`） | — |
| `distributed-cpu-tests.yml` | `Run Distributed CPU Tests` | push/PR → main、dispatch | `Distributed_CPU_Tests` | `tests/parallelism/test_tiny_cpu_parallel.py`（tiny 随机权重 TP2 / Ulysses2 / 混合 TP2+Ulysses2，CPU/Gloo，含 DTensor/CP 契约），复用 `install-cpu-deps`（`einops=true`） | — |
| `model-cache-cpu-tests.yml` | `Run Model Cache CPU Tests` | push/PR → main、dispatch | `Model_Cache_CPU_Tests` | `test_cache_v1_models.py` + `test_cache_v2_models.py`（FLUX/H3/Qwen-Image 等小模型随机权重、无权重下载、含 `auto=True` 探针），最小依赖 lane | — |
| `serve-cpu-tests.yml` | `Run Serve CPU Tests` | push/PR → main、dispatch | `Serve_CPU_Tests` | 2026-12-31 新增：`tests/serve` 目录（FastAPI TestClient、OpenAI 兼容图像/视频协议、请求映射、响应编码，含 `test_ci_lane_contract.py` 结构契约）＋ 8 个**既不在共享 5 条 CPU lane 的 74 文件清单内、又在干净 `.[serving]` venv 全绿**的 CPU 文件（`test_model_path_cli`（8 个可选包条件 skip）、`test_parallel_launcher`、`test_attn_params`、`test_set_attn_backend`、`test_env`、`test_cuda_alike`、`test_package_metadata`、`test_adaln_plan`）；**自己装依赖**（CPU 索引 torch + 构建工具 + `pytest>=9.1` + `pip install -e ".[serving]" --no-build-isolation` + 测试专用 `openai` 与 apt `ffmpeg`（提供 `test_video.py` 用的 `ffprobe`）），`serving` extra 同时补上 `httpx>=0.23.0`；`timeout-minutes: 15`，job 级 HF 离线，多文件 step 沿用逐文件 pytest 循环 | 本地干净 venv（torch 2.16.0+cpu）安装约 52s（含 ray/av/openai/httpx），`pytest serve` 75 passed / 1.97s（70 serve + 5 契约用例），8 个 api 文件 pytest 合计约 46s（逐文件独立进程，`test_env` 占 23s）；GitHub 首跑待实测 |
| `gpu-ci.yml` | `GPU CI` | 仅手动：PR 上 allowlist admin 评论 `/run-gpu-ci`、`workflow_dispatch` | `gate` → GPU matrix | self-hosted GPU runner 手动矩阵（FLUX.1-dev / Qwen-Image-2.1：1-GPU bf16 baseline、Ulysses2、DBCache、DBCache v2、auto=true v2、torchao FP8+compile、Ulysses2+DBCache+FP8+compile）；绝不自动触发，gate 在 PR head 发 "GPU CI / matrix" Check Run | — |
| `pr-review-bot.yml` | `PR Review Bot` | `issue_comment`、`pull_request_review_comment`、dispatch | `gate` → review jobs | 校验权限/去重后调用 `.github/scripts/pr-review/*` 执行审查并发布评论/状态（bot 不发布 APPROVE；详见 `cache-dit-code-review` / PR review bot 记忆） | — |
| `issue-task-bot.yml` | `Issue Task Bot` | `issue_comment`、dispatch | `gate` → task jobs | 校验权限/去重后调用 `.github/scripts/issue-task/*` 处理 issue 任务触发 | — |
| `pre-commit.yml` | `pre-commit` | push/PR → main、dispatch（**无 `paths-ignore`**） | `pre-commit` | `pre-commit/action@v3.0.1`，跑 check-yaml / yapf / flake8 / pydocstyle / docformatter / clang-format | 1m43s |
| `check-mkdocs.yml` | `Check MkDocs Build` | push/PR → main、dispatch，**忽略 `.github/**`** | `build` | `mkdocs build --strict` + grep 闸门（出现 WARNING/ERROR 即失败）。mkdocs 钉 `1.6.1`、material 钉 `9.7.1` | — |
| `issue.yml` | `issues` | 每周 cron | `close-issues` | `actions/stale@v9`，1024 天后标 stale/关闭；PR 不处理 | — |

`cpu-tests.yml` 与 `cache-stability-tests.yml` 的覆盖互不重叠：`cpu-tests.yml` 管 forward pattern / refresh / TaylorSeer / YAML 加载，
`cache-stability-tests.yml` 管 caching 生命周期、判定边界、calibrator reset、cache/CLI 参数配置与 block adapter 契约。
`serve-cpu-tests.yml`（2026-12-31 新增）补的是另一块空白：`tests/serve`（FastAPI/OpenAI 兼容协议/映射/编码）与 8 个不在上述共享 5 条 lane 的 74 文件清单内的 CPU CLI 文件；它不改写也不取代任何既有 lane，只收「干净 `.[serving]` venv 下实测全绿」的文件。
截至 2026-12-29（#1616 后、CI 加 `accelerate` 专项），`cache-stability-tests.yml` 的 54 个文件共 **658 个 `def test_`（含类方法口径）/ 1049 个收集用例**：在干净核心依赖 venv（不装 `accelerate`）逐文件隔离运行合计 `1044 passed + 5 skipped`；装 `accelerate` 后 `cache-stability-tests.yml` 与 `cache-v2-tests.yml` 两条 lane 的本地实测分别为 **`1046 passed + 3 skipped`**（54 文件）与 **`750 passed + 5 skipped`**（13 文件），11 个原先因缺 `accelerate` 静默 skip 的 CPU 用例（`test_auto_block_adapter.py` 7 个、`test_cache_v2_quant_offload.py` 2 个、`test_qwenimage_controlnet_adapter.py` 2 个）全部转为通过；剩余 skip 均为 `soundfile`、CUDA-only（`F.grouped_mm`/设备/accelerator 门）或 flex attention 条件跳过，无整文件 skip。两条 lane 的 `Verify cache_dit installation` 同时断言 `torch.version.cuda is None` 防止 `accelerate` 解析变更把 CPU torch 换成 CUDA wheel；它们也不再覆盖 `_accelerate_is_availble=False` 的 adapter 路径（False 分支仍由 `cpu-tests.yml` / `model-cache-cpu-tests.yml` / `distributed-cpu-tests.yml` 等最小依赖 lane 部分覆盖）。干净 CI 依赖 venv（torch 2.16.0+cpu、diffusers 0.43.0、transformers 5.27.1、pytest 9.2.0）在本机 1 核 CPU 上 54 文件累计约 390s（加 `accelerate` 后）或更早裸依赖口径约 382s，GitHub job 对 20min 超时约有 2x 以上余量。扩容时实测排除了缺 `soundfile`/`torchao` 必红的 `test_stable_audio_3_adapter.py`、`test_parallel_params.py`、`test_launch_config.py`（若后续要收编，需另配含对应依赖的 workflow 或单独装依赖 step）。

最新计数更新（2026-12-29，CFG 节奏守卫 + R28 断言 + stability 3 分片专项，只增用例未删旧用例）：`test_cache_v2.py` 190 → **215** 用例（+16 测试函数 / +25 用例），`test_taylorseers.py` 12 → **17** 用例（全带真断言），`test_dmd_config.py` 8 → **11** 用例（+3 个 DMD 数值外推参数用例），**3 个文件合计 210 → 243 用例**（裸 venv 与 `cdit-latest` 下分别合计 `215 + 17 + 11 = 243 passed`），使 `cache-v2-tests.yml` 13 文件在含 `accelerate` 的 `cdit-latest` 下实测 **`775 passed + 5 skipped`**、裸核心依赖 venv（pytest 9.2.0）下 **`766 passed + 14 skipped`**（两条均 0 失败文件）。stability 54 文件按新 3 分片循环原文在 `cdit-latest`（pytest 9.1.1、含 `accelerate`/`einops`）串行跑完：**54 份汇总齐全，1052 passed + 2 skipped、0 failed**（2 个 skip 为 `test_nucleusmoe_adapter` 的 `grouped_mm` 门与 `test_wan_animate_2_adapter` 的 flex/设备门；每片 18 个 `::group::`/`::endgroup::`；循环负对照插不存在文件验证 rc=1 且后续真实文件照跑）。`test_load_configs.py` 由 `origin/main` 的 **15** 用例（实测 `git show origin/main:` 收集确认）增至 **23** 用例（+8 用例 / +4 测试函数：3 分片划分与 header 锚点一致性、5 条 CPU lane 共享 action 接线参数化、接线负对照、composite 契约），`cpu-tests.yml` 4 文件在裸 `ci_venv`（pytest 9.2.0）合计 **65 passed**（注：`test_load_configs.py` 增至 23 后 4 文件之和为 `6 + 19 + 17 + 23 = 65`）。

### 1.1 共享 CPU 依赖安装 action（`.github/actions/install-cpu-deps`）

**所有 5 条跑 `Install dependencies` 的 CPU 测试 workflow 统一复用这一个本地 composite action**（`uses: ./.github/actions/install-cpu-deps`），不再各自复制 pip 列表。用户明确确认 5 条全部复用，各自原有 `einops`/`accelerate` 策略由两个字符串输入开关精确保持：

| workflow（job） | `einops` | `accelerate` | 说明 |
|---|---|---|---|
| `cache-stability-tests.yml`（`Cache_Stability_CPU_Tests`） | `'true'` | `'true'` | 已接；`id: install_deps` + `id: verify` + 测试 step `if` 双 outcome 守卫保留 |
| `cache-v2-tests.yml`（`Cache_V2_CPU_Tests`） | `'false'` | `'true'` | 同上，下游 13 个测试 step 的 `if` 未改 |
| `model-cache-cpu-tests.yml`（`Model_Cache_CPU_Tests`） | `'false'` | `'false'` | 最小依赖 lane（不装 `accelerate`/`einops`）；下游 `if` 未改 |
| `distributed-cpu-tests.yml`（`Distributed_CPU_Tests`） | `'true'` | `'false'` | 只装 `einops` 不装 `accelerate`；下游 `if` 未改 |
| `cpu-tests.yml`（`Basic_CPU_Tests`） | `'false'` | `'false'` | 最小依赖 lane；裸 `pytest` 统一为 `pytest>=9.1`（4 文件已在 pytest 9.2.0 实测 `65 passed`）；测试 step 无 `if`，安装失败由默认 `success()` 阻塞后续 step |

新建的 `serve-cpu-tests.yml`（`Serve_CPU_Tests`）**不走**这个 composite action：共享 base 缓存只含最小依赖，没有 `fastapi`/`ray`/`av` 等 serving 栈。它在自己的 `install_deps` 里按 CPU 索引装 torch、再 `pip install -e ".[serving]" --no-build-isolation`（外加测试专用 `openai` 与 apt `ffmpeg`），但保留同款 `id: install_deps` / `id: verify` 与测试 step 双 outcome 守卫；`tests/serve/test_ci_lane_contract.py` 会守门这套接线。

核心机制与踩坑防线（改这个 action 前必读）：

1. **缓存的是 base `platlib`（site-packages），不含 `einops`/`accelerate`**：`actions/cache/restore` 在装 extras **之前**恢复；`save` 在 `full_install` 之后、extras 之前执行，所以 extras 永不进 base 缓存，含 extras 与不含 extras 的 lane 共享**同一个 base 缓存 key**。精确命中分支两条 pip 都带 `--no-deps`（除 pytest 自身 `--force-reinstall --no-deps` 外就是 `--no-deps -e .`），不会把 `accelerate`/`einops` 经依赖传递带进最小依赖 lane。
2. **cache key 与分支作用域**：`full-key = cpu-base-deps-<os>-<arch>-py<major.minor.patch>-<spec-hash>-<UTC日期>`，`spec-hash` 只哈希 `pyproject.toml` 和 `action.yml` 两份内容摘要（不含路径字符串）；`restore-keys` 用 `<py-tag>` 前缀回退（含完整 patch 版本，避免 `actions/cache` `tar -P` 绝对路径在 Python patch 升级后解错目录）。**`save` 仅在 `github.event_name != 'pull_request'` 且 `full_install` 实跑成功、`verify_pytest` 通过且 `success()` 时执行**——PR 创建的缓存锁死在 `refs/pull/N/merge` 作用域其它 PR 读不到，乱写只会吃满 10 GB 仓库配额导致全仓缓存只读；只写 `main`（push）与 `workflow_dispatch` 缓存供所有 PR 读。
3. **精确命中与前缀命中都必须 `--force-reinstall` 装 pytest（2026-12-31 跨零点事故）**：只恢复 `platlib` 不会恢复 Python `bin/pytest`（`py.test`）入口脚本，而普通 `pip install`（含 `-U`）对已满足包是 no-op 不会重建脚本。精确命中走 `python -m pip install --force-reinstall --no-deps "pytest>=9.1"` 加 `python -m pip install --no-deps -e . --no-build-isolation`（**~3–4s** 重建 `bin/pytest`、`py.test` 和全部 4 个 `bin/cache-dit-*`）；前缀命中时 `actions/cache/restore` 的 `cache-hit == 'false'`（即使 `outcome == 'success'`），`full_install` 里必须是 `python -m pip install -U --force-reinstall "pytest>=9.1"`（不带 `--no-deps`，冷缓存仍需装 `iniconfig`/`pluggy`/`pygments`/`packaging`）。2026-12-31 03:05 UTC `main` push 曾因 `full_install` 漏掉 `--force-reinstall`，前缀回退到 `2026-12-30` 缓存后 6 个 job 报 `pytest: command not found`（exit 127），晚 1 秒拿到新日期精确缓存的 `Basic_CPU_Tests` 反而全绿。
4. **非精确命中必须 `-U` 防版本冻结**：`full_install` 分支对 `pytest`（`-U` 与 `--force-reinstall` 同带，既升级又重建脚本）/ `torch torchvision`（`--index-url https://download.pytorch.org/whl/cpu`，限定 CPU 索引，`-U` 也不会拉 CUDA 版；CPU CI 不直接调用 `bin/torchrun` 故无需强装脚本）/ 构建工具都带 `-U`——否则前缀回退到昨日缓存后 pip 对已满足包一律跳过，日更 key 会把 torch 永久冻结在首次版本。extras 两条不加 `-U`（它们本来就不在缓存里，每次都是新装；不加 `-U` 避免 eager 升级 `numpy` 等公共依赖偏离原 lane）。
5. **缓存异常自愈、安装失败 fail-closed、Save 前验真脚本**：`restore_site_packages` 和 `verify_restored`（`python -c "import pytest, torch, setuptools, setuptools_scm, diffusers, transformers, cache_dit; assert torch.version.cuda is None"`，连 `cache_dit` 与核心依赖一起试 import 防截断缓存漏检）都设 `continue-on-error: true`，只有二者都成功才走精确命中快路径；restore 失败、解压损坏、内容不可 import 或 torch 非 CPU 都自动落入 `full_install` 完整安装分支。精确刷新、`full_install`、`verify_pytest` 与两条 extras **都不设** `continue-on-error`（契约单测已钉死），真实安装失败会使外层 `uses` step `outcome` 为 `failure`。`verify_pytest`（`id: verify_pytest`）位于 `Save` 之前，直接检查 `sysconfig.get_paths()["scripts"]` 下的 `pytest` 可执行并跑 `--version`（避免 PATH 上其它 pytest 假绿把坏环境写回缓存），且 `Save` 的 `if` 显式包含 `steps.verify_pytest.outcome == 'success'`。
6. **防「测试全跳过但 job 绿」**：composite 内部 `steps.*` 对调用方不可见。调用方必须把 `id: install_deps` 放在 workflow 的 `uses:` step 本身上，测试 step 继续检查 `steps.install_deps.outcome`（以及 `steps.verify.outcome`），**切勿**照搬到 workflow 里写 `steps.restore_site_packages...`（拿不到 id 时 `if` 判 false → 测试全 skip → job 静默绿）。`tests/api/test_load_configs.py` 的参数化接线测试与 5 变体负对照已钉死这套契约。改 composite `action.yml` 不会受 `paths-ignore` 漏触发影响（5 条 lane 的 `paths-ignore` 均不含 `.github/**`）。

## 2. 本地复现 CI

### 2.1 一次性 venv（推荐，唯一可靠路径）

本机 `cdit` 环境可能被上游升级弄坏（例如 `diffusers` 要求 `huggingface-hub>=1.32` 而实际装了 1.11，
`import diffusers` 直接 ImportError）。先自检，坏了就别用：

```bash
python3 -c "import diffusers" || echo "该环境不可用，用 venv"
```

复刻 CPU CI（命令与 workflow 逐条对应）：

```bash
cd "$(git rev-parse --show-toplevel)"
python3 -m venv .tmp/ci/<task>/venv          # .tmp/ 已在 .gitignore
source .tmp/ci/<task>/venv/bin/activate
pip install -U pip
pip install "pytest>=9.1"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install packaging wheel ninja cmake setuptools setuptools_scm
pip install "einops>=0.8.1"
pip install -e . --no-build-isolation
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 期望 +cpu / False
```

跑测试时**必须照抄 CI 的命令形态**：

```bash
cd tests
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest api/test_cache_lifecycle.py -v -s
```

三个不能省的细节：

1. **`cd tests`**：`from utils import ...` 靠 pytest 的 prepend import 解析到 `tests/api/utils.py`。
   从仓库根跑 `python -m pytest tests/api/x.py` 会把 cwd 塞进 `sys.path`，可能命中 `tests/utils/`
   这个同名目录（无 `__init__.py`，但 Python 3 仍按 namespace package 解析）。
2. **`pytest>=9.1`**：`test_cache_boundaries.py::test_static_mask_stops_caching_past_the_end_of_the_mask`
   断言 `caplog.records`，而 pytest 从 **9.1.0** 起才捕获 `propagate=False` 的 logger（pytest#3697）；
   `src/cache_dit/logger.py:115,158` 正是把 propagate 关了。pytest 9.0.3 下该用例必红
   （`AssertionError: []`），9.2.0 下绿。顺带：`pyproject.toml` 的 `dev` extra 仍钉
   `pytest>=7.0.0,<8.0.0`，那是旧口径，**不要照它装**来跑这几个 suite。
3. **`CUDA_VISIBLE_DEVICES=""`**：在 GPU 机器上本地复刻 CPU CI 时建议加上，能暴露"测试偷偷用 GPU"
   这类问题（CI runner 没有 GPU，本地有，不屏蔽就测不出来）。

### 2.2 复用已有 conda 环境的条件

只有当 `python -c "import diffusers, transformer"` 与 `torch.cuda.is_available()` 都符合预期时才用。
注意 `conda run -n <env>` 在部分机器上会路由到别的 env，先打印 `sys.executable` 与 torch 版本：

```bash
conda run -n <env> python -c "import sys, torch; print(sys.executable, torch.__version__)"
```

### 2.3 只跑被测文件、不跑整个目录

`tests/` 下 326 个 `test_*.py`（2026-12-31 实测 `find tests -name 'test_*.py' | wc -l`；含本 PR 新增的 `tests/serve/test_ci_lane_contract.py`，加入前为 325），大量需要真实权重或 GPU。CI 只挑文件跑，本地也一样按文件跑。

## 3. 新增一条 CI

### 3.1 硬约束

- **不修改既有 workflow**（`cpu-tests.yml`、`build-wheel.yml` 等一律不动）；新增 = **新建文件**
  `.github/workflows/<name>.yml`，并在文件头注释里写明它覆盖哪些测试、不许被扩张成第二个
  `cpu-tests.yml`。用户明确要求过"不要把新测试加进 `cpu-tests.yml`"。
  （例外说明：2026-12-29 `cache-stability-tests.yml` 扩至 54 文件并加 `einops`、当日经用户明确授权给 `cache-v2-tests.yml` / `cache-stability-tests.yml` 安装 `accelerate`、以及当日经用户明确授权把 `cache-stability-tests.yml` 拆成 3 个 matrix 并行分片并把 5 条 CPU 测试 workflow 的 `Install dependencies` 统一复用 `.github/actions/install-cpu-deps` 均为一次性专项，不构成一般先例。）
- **只选新文件**：`path: .github/workflows/<name>.yml`，不要顺手改无关 workflow。

### 3.2 模板

直接复制 `cache-stability-tests.yml`（matrix 分片 + 分片内可失败继续 bash 循环、CPU-only、有超时、复用 `.github/actions/install-cpu-deps`）或 `cache-v2-tests.yml`（一文件一 pytest step + `if` 双 outcome 守卫、同样复用共享安装 action）。前者更接近"新增一条稳定性 CI"的默认形态；若直接调用共享安装 action，必须保留 `id: install_deps` 与下游 `steps.install_deps.outcome` 守卫配套（见 §3.3 与 §1.1）。若新 lane 需要共享 base 之外的 extra（如 `serving`），参考 `serve-cpu-tests.yml`：自己按 CPU 索引装 torch 再 `pip install -e ".[extra]" --no-build-isolation`（否则会拉 PyPI CUDA torch），并保留同款 `id: install_deps` / `id: verify` 与测试 step 的 `!cancelled()` + 双 outcome 守卫；额外测试依赖（如 `openai`、apt `ffmpeg`）写进 install step 并在文件头注释说明。

### 3.3 checklist（逐项确认）

| 项 | 取值 | 理由 |
|---|---|---|
| `on.push` / `pull_request` 的 `branches` | `main` | 默认分支；`dev` 上 push **不会触发** |
| `paths-ignore` | `docs/**`、`.assets/**`、`**.md`、`.gitignore`、`.gitattributes`、`LICENSE` | 文档类改动不烧 runner |
| `concurrency.group` | `${{ github.workflow }}-${{ github.ref }}`，`cancel-in-progress: ${{ github.event_name == 'pull_request' }}`，放在 **workflow 级** | 只取消同 workflow 同 ref；PR 才取消。**不要**原样挪到 job 级而不补分片键（如 `${{ matrix.shard }}`），否则同 ref 下 matrix 各 leg 互相取消 |
| matrix job `name` | matrix 的 `include` 带长文本键（如多行 `files`）时，显式设 `jobs.<id>.name`（如 `Cache_Stability_CPU_Tests (${{ matrix.python-version }}, shard ${{ matrix.shard }})`） | 避免默认 check 名把 `include` 的长文本值拼进括号；job id 保持不变 |
| `permissions` | `contents: read` | 最小权限；本类 CI 不需要写 |
| `timeout-minutes` | 10–20 | 默认 360 分钟，挂死代价太大 |
| `actions/checkout` | `fetch-depth: 0`，建议加 `persist-credentials: false` | `setuptools_scm` 要 git 历史；后面会执行 PR 代码；本地 `uses: ./.github/...` 也要求先 checkout |
| `actions/setup-python` | `@v5` + `cache: 'pip'` | 与本仓现有 CPU 测试 lane 一致 |
| 共享安装 action（推荐） | `uses: ./.github/actions/install-cpu-deps`，`with` 显式写 `einops: 'true'/'false'` 与 `accelerate: 'true'/'false'`，**step 上带 `id: install_deps`** | 集中维护 pip 命令并复用 `main`/dispatch 写入的 base `platlib` 缓存；开关精确保持 lane 的最小/非最小依赖策略（§1.1） |
| **torch**（若不用共享 action） | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` | **CPU CI 的核心**：不指定索引时 Linux 上默认装带 CUDA 的 wheel，会连带拉 `nvidia-*` 依赖（数 GB、慢数倍），在无 GPU runner 上纯属浪费 |
| 构建依赖 | `pip install packaging wheel ninja cmake setuptools setuptools_scm` | `pip install -e . --no-build-isolation` 的前置；`ninja/cmake` 只在编 CUDA 扩展时才真用到 |
| 安装本包 | `pip install -e . --no-build-isolation` | 不要设 `CACHE_DIT_BUILD_CUDA=1`，否则会试图编译 `_C_ops`（CPU runner 无 nvcc） |
| pytest | `pip install "pytest>=9.1"` | 见 §2.1 的 caplog 原因；不要再裸装 |
| 测试命令 | `cd tests` + `pytest api/<file>.py -v -s` | `from utils import` 的解析路径；分片 bash 循环里也保持 `pytest "$test_file" -v -s`（不要改成从仓库根跑 `python -m pytest`） |
| 失败策略 | 想"一次看到全部失败"→ **不加 `-x`**；想快速失败 → 加 `-x` | 二者语义不同：`-x` 只影响单文件内部；分片循环用 `status=0; pytest ... || status=$?` 收集失败并在末尾 `exit 1` |
| 多文件 | 一文件一 step（带 `if` 守卫）或分片循环；`if` 必须含 `!cancelled() && steps.install_deps.outcome == 'success' && steps.verify.outcome == 'success'` | 单文件失败/收集期崩溃时其余文件仍跑完；job 仍判红。绝不在 `uses:` 形式 install step 上丢 `id: install_deps`（丢了会让 `outcome` 为空 → 测试全 skip 且 job 绿） |
| import 自检 | `python -c "import cache_dit; print(cache_dit.__version__)"`，给它 `id` 并纳入上面的 `if` | 提供单一、清晰的失败点 |
| 网络 | job 级 `HF_HUB_OFFLINE: '1'`、`TRANSFORMERS_OFFLINE: '1'` | 把"意外访问 Hub 导致无超时挂死"变成立刻报错 |
| artifact | 默认**不加** | 既有 `cpu-tests.yml` 那条上传指向一个没人生成的文件，别复制 |

### 3.4 本地校验（提交前）

```bash
cd "$(git rev-parse --show-toplevel)"
python3 -c "import yaml; yaml.safe_load(open('.github/workflows/<name>.yml')); print('yaml ok')"
pre-commit run --files .github/workflows/<name>.yml    # check-yaml / mixed-line-ending / end-of-file-fixer
```

再按 §2 用一次性 venv 把新 workflow 里的每条 pytest 命令原样跑一遍。**"本地测试全绿"不等于
"workflow 能跑"**：触发条件、`if`、依赖安装都是另一层，必须看真实 run。

### 3.5 触发与验证

- **push 到 `dev` 或功能分支不会触发**（`branches: [main]`）。要看首跑：开一个目标为 `main` 的 PR，
  或合并到 `main` 后用 `workflow_dispatch`（该入口只在文件已存在于默认分支时出现）。
- 本仓分支在 `vipshop:` 下（非 fork），PR 的 CI 会正常跑。fork PR 另见 §5。

```bash
gh pr checks <pr>                       # 四条 check 的 pass/fail
gh run list --workflow=<name>.yml -L 5
gh run watch <run-id> --exit-status      # 阻塞到结束，失败返回非 0
gh run rerun <run-id>                    # 重跑
```

PyYAML 会把顶层 `on` 解析成 `True`，那是 YAML 1.1 的固有行为，不影响 GitHub。

## 4. 不要复制既有 workflow 的坑

| 位置 | 问题 | 正确写法 |
|---|---|---|
| `cpu-tests.yml` `Download built wheel artifact` step | `workflow: build_wheel.yml` 是重命名前的旧文件名（实际 `build-wheel.yml`），`workflow_run` 下取 artifact 会找不到 workflow | 用 `.github/workflows/` 下的**真实文件名** |
| `cpu-tests.yml` `Upload test logs` step | 上传 `tests/basic-cpu-tests-results.txt`，但没有任何 step 生成它（v4 默认 `if-no-files-found: warn`，静默空跑） | 要么不传，要么先 `tee`（配 `set -o pipefail`）或 `--junitxml` |
| `cpu-tests.yml` `Verify cache_dit installation` step | `continue-on-error: false` 是默认值，纯冗余 | 直接省略 |
| `cpu-tests.yml` 原 `Install dependencies`（已由共享 action 收口） | 旧版 `pip install pytest` 裸装；且旧版 `if [ -f "dist/*.whl" ]` 双引号内 glob 在 bash 里检查字面 `*` 文件**永远不成立**，所以连 `workflow_run` 下实际也一直走 `pip install -e .` | 现在 5 条 CPU 测试 lane 统一走 `.github/actions/install-cpu-deps`（`pytest>=9.1` + `-e .`），与 `cpu-tests.yml` 历史真实执行分支一致；共享 action 只装 `-e .`，不再消费 `Download built wheel artifact` 下载到 `dist/` 的文件（原 `[ -f "dist/*.whl" ]` 本就恒假，无行为回归；下载步保留未删，属未点名的顺手清理范围之外）；若未来真要测预构建 wheel，需另立项一起修 artifact workflow 名、`dist/*.whl` 判定与 checkout ref |
| 新装依赖里跑 `accelerate` 但缺 `torch` | `pip install "accelerate>=1.0"` 不带 `--no-deps`，若环境里没有 `torch` 会从默认 PyPI 拉 **CUDA 版 torch + 全部 `nvidia-*-cu13` 包**（本地隔离仿真实测发生过） | 先确保 CPU torch 已安装（共享 action 在 `full_install` 里用 `--index-url https://download.pytorch.org/whl/cpu` 装 torch，精确命中分支用 `verify_restored` 断言 `torch.version.cuda is None` 后才放行） |

另外：`actions/checkout@v4`、`actions/setup-python@v5` 目前被 GitHub 提示 Node 20 已弃用（被强制
跑在 Node 24）。全仓多数 workflow 使用这两个 major tag（改前逐个确认，含 gpu-ci/bots）；要升就一起升，不要单条改。

## 5. 故障排查

| 症状 | 根因 | 处理 |
|---|---|---|
| check 一直 `pending` | 被 `paths-ignore` 过滤（如只改 `**.md`）而它又是 required check；GitHub 对"被跳过的 workflow"不做成功上报 | 要么别设为 required，要么去掉 `paths-ignore` 改用 job 内 paths filter |
| `workflow_dispatch` 在 UI 里看不到 | 文件还不在默认分支 | 先合并到 `main` |
| 装依赖特别慢 / runner 磁盘吃紧 | 装了 PyPI 默认的 CUDA torch（连带 `nvidia-*`） | 改用 `--index-url https://download.pytorch.org/whl/cpu` |
| 某用例报 `AssertionError: []`（caplog） | pytest < 9.1 不捕获 `propagate=False` 的 logger | `pip install "pytest>=9.1"` |
| 收集期报 `ModuleNotFoundError: utils` 或导入到错的 `utils` | 用了 `python -m pytest tests/api/x.py` 从仓库根跑 | `cd tests && pytest api/x.py` |
| `import cache_dit` 成功但测试全红 | 测试依赖的既有环境被上游升级破坏（例如 `diffusers` / `huggingface_hub` 版本不匹配） | 用一次性 venv 复刻，不要修主环境 |
| fork PR 没有 CI run | 外部贡献者 PR 需要维护者批准；批准策略为 `all_external_contributors` | 维护者 close/reopen 该 PR 可让 checks 在数秒内出现 |
| `pip install -e .` 报缺 `setuptools_scm` / 版本号变成 `unknown` | 没装 `setuptools_scm`，或 checkout 是浅克隆 | 装 `setuptools_scm` 并 `fetch-depth: 0` |
| 把 `Install dependencies` 改成 `uses: ./.github/actions/install-cpu-deps` 后测试全 skip 但 job 绿 | `uses:` step 丢了 `id: install_deps`，或测试 `if` 引用了 composite 内部 step id（如 `steps.restore_site_packages`） | 保留外层 `id: install_deps` 与 `steps.install_deps.outcome` 守卫；跑 `test_load_configs.py` 的接线守门用例定位 |
| 缓存恢复后测试报 `pytest: command not found`（rc=127） | 只缓存了 `platlib`，且普通 `pip install pytest` 因「已满足」不重装、不补 `bin/pytest`（前缀命中 `cache-hit='false'` 时 `-U` 也会跳包） | 不要删共享 action 精确命中分支的 `--force-reinstall --no-deps` 与 `-e .` 刷新，也不要删 `full_install` 里 pytest 的 `-U --force-reinstall` 与 `verify_pytest` 守卫 |
| 想确认"缓存真的没跑" | `Executed Steps` 不减、PSNR=inf 可能是没接线 | 那是 CLI/缓存语义，不是 CI；看 `Cache Steps` 与 `rdt=1e9` 正对照 |

## 6. 相关位置

- workflow：`.github/workflows/*.yml`（CPU 测试主 lane：`cpu-tests.yml`、`cache-stability-tests.yml`、`cache-v2-tests.yml`、`model-cache-cpu-tests.yml`、`distributed-cpu-tests.yml`，以及独立装 `.[serving]` 的 `serve-cpu-tests.yml`）
- 共享 CPU 安装 action：`.github/actions/install-cpu-deps/action.yml`（5 条共享 CPU 测试 lane 统一复用，详见 §1.1；`serve-cpu-tests.yml` 自行安装 serving extra）
- workflow / composite 接线单测：`tests/api/test_load_configs.py`（在 `cpu-tests.yml` 中运行）
- serve lane 结构契约单测：`tests/serve/test_ci_lane_contract.py`（被 `serve-cpu-tests.yml` 的 `pytest serve` 收集）
- 测试：`tests/api/test_*.py`；共享夹具 `tests/api/utils.py`
- pytest 配置：`pyproject.toml` 的 `[tool.pytest.ini_options]`（只有 `filterwarnings`，无 `testpaths`）
- hook：`.pre-commit-config.yaml`
- 构建开关：`setup.py` 的 `CACHE_DIT_BUILD_CUDA`（未设 = 纯 Python 安装）
