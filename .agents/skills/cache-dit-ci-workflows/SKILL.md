---
name: cache-dit-ci-workflows
description: "cache-dit 的 GitHub Actions CI 全景与维护手册：现有 6 条 workflow 的触发/职责/耗时，如何在本地用 CPU-only 方式复刻 CI（一次性 venv 或既有 conda 环境）、如何新增一条独立的 CI（尤其 CPU CI 必须从 CPU 索引装 torch，否则会拉 CUDA wheel 慢数倍）、以及触发条件、fork PR、required check、pytest 版本等踩坑。Use when running cache-dit CI locally, adding or editing a .github/workflows file, debugging a red or pending GitHub check, choosing which tests belong in which workflow, or reviewing a CI-only PR. 触发词：CI、workflow、GitHub Actions、新增 CI、本地跑 CI、CPU CI、CI 很慢、check pending、fork PR 不跑、cache-dit CI。"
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

## 1. 当前 CI 架构（6 条 workflow）

全部是 `ubuntu-latest`、Python 3.12、GitHub 托管 runner。除 `issue.yml` 外都带 `workflow_dispatch`。
耗时来自 PR #1511 的实测（同一次 PR，四条并行）。

| 文件 | `name` | 触发 | job | 做什么 | 实测 |
|---|---|---|---|---|---|
| `build-wheel.yml` | `Build Wheel` | push/PR → main、dispatch | `build` | `python -m build --no-isolation --wheel`，产纯 Python wheel 并上传 artifact `cache-dist-wheel-py3.12`（15 天）。`fetch-depth: 0` + `fetch-tags: true` 供 `setuptools_scm` 取版本 | 54s |
| `cpu-tests.yml` | `Run CPU Tests` | push/PR → main、**`workflow_run: Build Wheel`**、dispatch | `Basic_CPU_Tests` | 4 个 api 测试：`test_forward_pattern` / `test_refresh_context` / `test_taylorseers` / `test_load_configs`，命令 `cd tests && pytest api/x.py -v -s -x`（**带 `-x`**）。`workflow_run` 时下载上面的 wheel，否则 `pip install -e . --no-build-isolation` | 2m5s |
| `cache-stability-tests.yml` | `Run Cache Stability Tests` | push/PR → main、dispatch | `Cache_Stability_CPU_Tests` | 54 个 caching 稳定性/calibrator/参数与 block adapter 契约测试文件（main 上已有 7 个含 `test_cache_v1_inplace.py`，2026-12-29 扩容再加 47 个），一文件一 step，**不带 `-x`**，`install_deps` 额外装 `einops>=0.8.1` 和 `accelerate>=1.0`（不装 `ray`/`torchao`/`soundfile`），`timeout-minutes: 20`，job 级 HF 离线 | 扩容后本地 54 文件累计 ~6.4min（扩容前 GitHub job 1m57s） |
| `pre-commit.yml` | `pre-commit` | push/PR → main、dispatch（**无 `paths-ignore`**） | `pre-commit` | `pre-commit/action@v3.0.1`，跑 check-yaml / yapf / flake8 / pydocstyle / docformatter / clang-format | 1m43s |
| `check-mkdocs.yml` | `Check MkDocs Build` | push/PR → main、dispatch，**忽略 `.github/**`** | `build` | `mkdocs build --strict` + grep 闸门（出现 WARNING/ERROR 即失败）。mkdocs 钉 `1.6.1`、material 钉 `9.7.1` | — |
| `issue.yml` | `issues` | 每周 cron | `close-issues` | `actions/stale@v9`，1024 天后标 stale/关闭；PR 不处理 | — |

`cpu-tests.yml` 与 `cache-stability-tests.yml` 的覆盖互不重叠：`cpu-tests.yml` 管 forward pattern / refresh / TaylorSeer / YAML 加载，
`cache-stability-tests.yml` 管 caching 生命周期、判定边界、calibrator reset、cache/CLI 参数配置与 block adapter 契约。
截至 2026-12-29（#1616 后、CI 加 `accelerate` 专项），`cache-stability-tests.yml` 的 54 个文件共 **658 个 `def test_`（含类方法口径）/ 1049 个收集用例**：在干净核心依赖 venv（不装 `accelerate`）逐文件隔离运行合计 `1044 passed + 5 skipped`；装 `accelerate` 后 `cache-stability-tests.yml` 与 `cache-v2-tests.yml` 两条 lane 的本地实测分别为 **`1046 passed + 3 skipped`**（54 文件）与 **`750 passed + 5 skipped`**（13 文件），11 个原先因缺 `accelerate` 静默 skip 的 CPU 用例（`test_auto_block_adapter.py` 7 个、`test_cache_v2_quant_offload.py` 2 个、`test_qwenimage_controlnet_adapter.py` 2 个）全部转为通过；剩余 skip 均为 `soundfile`、CUDA-only（`F.grouped_mm`/设备/accelerator 门）或 flex attention 条件跳过，无整文件 skip。两条 lane 的 `Verify cache_dit installation` 同时断言 `torch.version.cuda is None` 防止 `accelerate` 解析变更把 CPU torch 换成 CUDA wheel；它们也不再覆盖 `_accelerate_is_availble=False` 的 adapter 路径（False 分支仍由 `cpu-tests.yml` / `model-cache-cpu-tests.yml` / `distributed-cpu-tests.yml` 等最小依赖 lane 部分覆盖）。干净 CI 依赖 venv（torch 2.16.0+cpu、diffusers 0.43.0、transformers 5.27.1、pytest 9.2.0）在本机 1 核 CPU 上 54 文件累计约 390s（加 `accelerate` 后）或更早裸依赖口径约 382s，GitHub job 对 20min 超时约有 2x 以上余量。扩容时实测排除了缺 `soundfile`/`torchao` 必红的 `test_stable_audio_3_adapter.py`、`test_parallel_params.py`、`test_launch_config.py`（若后续要收编，需另配含对应依赖的 workflow 或单独装依赖 step）。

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

`tests/` 下 270+ 个 `test_*.py`，大量需要真实权重或 GPU。CI 只挑文件跑，本地也一样按文件跑。

## 3. 新增一条 CI

### 3.1 硬约束

- **不修改既有 workflow**（`cpu-tests.yml`、`build-wheel.yml` 等一律不动）；新增 = **新建文件**
  `.github/workflows/<name>.yml`，并在文件头注释里写明它覆盖哪些测试、不许被扩张成第二个
  `cpu-tests.yml`。用户明确要求过"不要把新测试加进 `cpu-tests.yml`"。
  （例外说明：2026-12-29 `cache-stability-tests.yml` 扩至 54 文件并加 `einops`、以及当日经用户明确授权给 `cache-v2-tests.yml` / `cache-stability-tests.yml` 安装 `accelerate` 均为一次性专项，不构成一般先例。）
- **只选新文件**：`path: .github/workflows/<name>.yml`，不要顺手改无关 workflow。

### 3.2 模板

直接复制 `cache-stability-tests.yml`（多文件、可失败继续、CPU-only、有超时）或 `cpu-tests.yml`
（单文件快速失败 + `workflow_run` 取 wheel）。前者更接近"新增一条稳定性 CI"的默认形态。

### 3.3 checklist（逐项确认）

| 项 | 取值 | 理由 |
|---|---|---|
| `on.push` / `pull_request` 的 `branches` | `main` | 默认分支；`dev` 上 push **不会触发** |
| `paths-ignore` | `docs/**`、`.assets/**`、`**.md`、`.gitignore`、`.gitattributes`、`LICENSE` | 文档类改动不烧 runner |
| `concurrency.group` | `${{ github.workflow }}-${{ github.ref }}`，`cancel-in-progress: ${{ github.event_name == 'pull_request' }}` | 只取消同 workflow 同 ref；PR 才取消 |
| `permissions` | `contents: read` | 最小权限；本类 CI 不需要写 |
| `timeout-minutes` | 10–20 | 默认 360 分钟，挂死代价太大 |
| `actions/checkout` | `fetch-depth: 0`，建议加 `persist-credentials: false` | `setuptools_scm` 要 git 历史；后面会执行 PR 代码 |
| `actions/setup-python` | `@v5` + `cache: 'pip'` | 与本仓现有 5 条一致 |
| **torch** | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` | **CPU CI 的核心**：不指定索引时 Linux 上默认装带 CUDA 的 wheel，会连带拉 `nvidia-*` 依赖（数 GB、慢数倍），在无 GPU runner 上纯属浪费 |
| 构建依赖 | `pip install packaging wheel ninja cmake setuptools setuptools_scm` | `pip install -e . --no-build-isolation` 的前置；`ninja/cmake` 只在编 CUDA 扩展时才真用到 |
| 安装本包 | `pip install -e . --no-build-isolation` | 不要设 `CACHE_DIT_BUILD_CUDA=1`，否则会试图编译 `_C_ops`（CPU runner 无 nvcc） |
| pytest | `pip install "pytest>=9.1"` | 见 §2.1 的 caplog 原因；不要再裸装 |
| 测试命令 | `cd tests` + `pytest api/<file>.py -v -s` | `from utils import` 的解析路径 |
| 失败策略 | 想"一次看到全部失败"→ **不加 `-x`**；想快速失败 → 加 `-x` | 二者语义不同：`-x` 只影响单文件内部 |
| 多文件 | 每文件一个 step，且带 `if: ${{ !cancelled() && steps.<install>.outcome == 'success' }}` | 单文件失败/收集期崩溃时其余文件仍跑完；job 仍判红 |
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

## 4. 不要复制既有 workflow 的四个坑

| 位置 | 问题 | 正确写法 |
|---|---|---|
| `cpu-tests.yml:59` | `workflow: build_wheel.yml` 是重命名前的旧文件名（实际 `build-wheel.yml`），`workflow_run` 下取 artifact 会找不到 workflow | 用 `.github/workflows/` 下的**真实文件名** |
| `cpu-tests.yml:101-107` | 上传 `tests/basic-cpu-tests-results.txt`，但没有任何 step 生成它（v4 默认 `if-no-files-found: warn`，静默空跑） | 要么不传，要么先 `tee`（配 `set -o pipefail`）或 `--junitxml` |
| `cpu-tests.yml:99` | `continue-on-error: false` 是默认值，纯冗余 | 直接省略 |
| `cpu-tests.yml:67` | `pip install pytest` 裸装，版本随上游漂移；新 suite 需要 ≥9.1 | 显式 `pip install "pytest>=9.1"` |

另外：`actions/checkout@v4`、`actions/setup-python@v5` 目前被 GitHub 提示 Node 20 已弃用（被强制
跑在 Node 24）。全仓 6 条 workflow 都是这两个 major tag，属统一状态；要升就一起升，不要单条改。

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
| 想确认"缓存真的没跑" | `Executed Steps` 不减、PSNR=inf 可能是没接线 | 那是 CLI/缓存语义，不是 CI；看 `Cache Steps` 与 `rdt=1e9` 正对照 |

## 6. 相关位置

- workflow：`.github/workflows/*.yml`（6 条）
- 测试：`tests/api/test_*.py`；共享夹具 `tests/api/utils.py`
- pytest 配置：`pyproject.toml` 的 `[tool.pytest.ini_options]`（只有 `filterwarnings`，无 `testpaths`）
- hook：`.pre-commit-config.yaml`
- 构建开关：`setup.py` 的 `CACHE_DIT_BUILD_CUDA`（未设 = 纯 Python 安装）
