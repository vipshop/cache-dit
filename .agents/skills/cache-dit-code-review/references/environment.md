# 隔离环境与工作区

## 1. 路径与目录布局

从 workspace 根目录开始，使用变量推导路径，不把某台机器的绝对路径写进脚本或报告模板。`HF_MODELS` 与 `SOURCE_ENV` 是可选资源：为空时只跑不需要权重或 GPU 的层次，其余写进 `Not covered`，不要因此中止审查。

```bash
export WS="${CACHE_DIT_WORKSPACE:-$(pwd)}"          # 含被测仓库的目录
export BASE_REPO="${CACHE_DIT_BASE_REPO:-$WS/cache-dit}"
export REVIEW_ROOT="${REVIEW_ROOT:-${CACHE_DIT_REVIEW_ROOT:-$WS/.review}}"
export HF_MODELS="${HF_MODELS:-}"
export SOURCE_ENV="${SOURCE_ENV:-}"
export PR=<N>
export WORK="$REVIEW_ROOT/pr-$PR"

test -d "$BASE_REPO/.git" || { echo "Missing BASE_REPO=$BASE_REPO"; exit 1; }
mkdir -p "$REVIEW_ROOT"
git -C "$REVIEW_ROOT" rev-parse --show-toplevel 2>/dev/null && {
  echo "REVIEW_ROOT must be outside every git worktree"; exit 1;
}
mkdir -p "$WORK"/{logs,outputs}
if [ -n "$HF_MODELS" ] && [ ! -d "$HF_MODELS" ]; then
  echo "HF_MODELS=$HF_MODELS is not a directory; real-model validation is not covered"
  export HF_MODELS=""
fi
```

`REVIEW_ROOT` 不应落在被测仓库或其他 git 仓库内。每个 PR 使用独立目录，不复用另一个 PR 的日志或输出。无人值守流程同样按这组变量注入，不要在脚本里追加第二套默认值。

## 2. 获取干净 base 与 PR head

优先用 `git clone --shared` / `git worktree`，不要直接 `cp -r` 主工作区。若确需 copy，必须先证明源树无 tracked 改动；禁止把别人的未提交修改带入基线。真正的基线由 `BASE_SHA` 决定，而不是由 clone 源工作区当前 checkout 决定。

```bash
# 仅作为来源卫生检查；clone/worktree 本身不会复制未提交修改。
git -C "$BASE_REPO" diff --quiet
git -C "$BASE_REPO" diff --cached --quiet

export REPO="${CACHE_DIT_REPO:-vipshop/cache-dit}"
if [ ! -d "$WORK/head/.git" ]; then
  git clone --shared "$BASE_REPO" "$WORK/head"
fi
export HEAD_SHA="$(gh pr view "$PR" --repo "$REPO" --json headRefOid --jq .headRefOid)"
export BASE_REF="$(gh pr view "$PR" --repo "$REPO" --json baseRefName --jq .baseRefName)"

# A clone of the local base repo carries no PR refs, so fetch them into the base
# clone first and only then copy them into the isolated head tree.
git -C "$BASE_REPO" fetch --quiet origin \
  "+refs/pull/$PR/head:refs/pull/$PR/head" \
  "+refs/heads/$BASE_REF:refs/remotes/review/base"
git -C "$WORK/head" fetch --quiet "$BASE_REPO" \
  "+refs/pull/$PR/head:refs/remotes/review/pr-head" \
  "+refs/remotes/review/base:refs/remotes/review/base"
git -C "$WORK/head" checkout --detach "$HEAD_SHA"
test "$(git -C "$WORK/head" rev-parse HEAD)" = "$HEAD_SHA"
git -C "$WORK/head" rev-parse --verify --quiet review/base > /dev/null \
  || { echo "Missing base ref $BASE_REF in $WORK/head"; exit 1; }

export BASE_SHA="$(git -C "$WORK/head" merge-base HEAD review/base)"
if [ ! -e "$WORK/base/.git" ]; then
  git -C "$WORK/head" worktree add --detach "$WORK/base" "$BASE_SHA"
fi
```

记录 `HEAD_SHA`、`BASE_SHA`、`BASE_REF` 和当前目标分支。base 与 head 的测试文件也从各自目录运行，避免 main 测试与 PR 包混搭。重跑时若目录已存在，必须重新核对 head SHA，而不是默认复用旧 checkout。

检查真实合并结果，但不 rebase、不 merge 到工作区：

```bash
git -C "$WORK/head" merge-tree --write-tree --name-only review/base HEAD
```

merge 干净只说明无文本冲突；若怀疑回退 main 修复，还需比较合并树中是否真的删除 base 分支独有逻辑。

## 3. clone 或新建独立 review env

从调用方指定的 `SOURCE_ENV` clone，保证 review 用到的 torch/CUDA 组合与基线一致。可创建常驻 env 复用，或按 PR 创建临时 env；`SOURCE_ENV` 为空时跳过这一层，把 CPU/GPU 验证写进 `Not covered`：

```bash
if [ -n "$SOURCE_ENV" ]; then
  export CONDA_BASE="$(conda info --base)"
  export REVIEW_ENV="${REVIEW_ENV:-cache-dit-pr-$PR}"
  if conda env list | awk '{print $1}' | grep -qx "$REVIEW_ENV"; then
    echo "Reusing existing env $REVIEW_ENV"
  else
    conda create -y -n "$REVIEW_ENV" --clone "$SOURCE_ENV"
  fi
  export ENV_PY="$CONDA_BASE/envs/$REVIEW_ENV/bin/python"
else
  echo "SOURCE_ENV is empty: CPU/GPU validation is not covered"
fi
```

只有无法 clone 时才从空 env 新建，并安装项目与所需 extras；记录其与 base 的依赖差异：

```bash
conda create -y -n "$REVIEW_ENV" python=3.12
export ENV_PY="$CONDA_BASE/envs/$REVIEW_ENV/bin/python"
"$ENV_PY" -m pip install -e "$WORK/head" --no-build-isolation
```

**clone 后必须先卸载再重装被测包**。克隆会复制 editable `.pth` / finder，直接运行可能继续指向原工作区：

```bash
"$ENV_PY" -m pip uninstall -y cache-dit
"$ENV_PY" -m pip install -e "$WORK/head" --no-build-isolation --no-deps
```

常驻 env 每审一个 PR 都重复上述 uninstall/install。临时 env 名必须含 PR 编号，防止误删其他审查的 env。比较候选 env 的 `pip freeze` 与 `pyproject.toml`；torch/diffusers/transformers 等差异必须记录，关键版本不一致时列入 `Not covered`。

若 PR 改了依赖声明，检查 `git diff "$BASE_SHA"..HEAD -- pyproject.toml`，显式安装新增/变更依赖，不能靠 `--no-deps` 跳过。随后运行：

```bash
"$ENV_PY" -m pip check
```

如需独立 base 安装，可再 clone 一个 `cache-dit-pr-$PR-base`；顺序执行 A/B 时也可共用一个 env，但每条命令都必须显式指定 `PYTHONPATH` 并通过 §5 的导入断言。

## 4. CUDA 扩展：base 与 head 都要匹配来源和架构

新 clone/worktree 不包含被 gitignore 的 `_C_ops*.so`。只要测试会触发自定义 CUDA 算子，就必须确认对应树的扩展来源与目标架构，**不能只在 PR 改 `csrc/` 时才检查，更不能拿 main 的旧 `.so` 冒充 PR 扩展**。

优先使用项目构建入口，base 与 head 顺序构建；构建期间不要在同一个 env 中并发安装其他包：

```bash
unset TORCH_CUDA_ARCH_LIST
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$(dirname "$ENV_PY"):$CUDA_HOME/bin:$PATH"
git -C "$WORK/head" submodule update --init --recursive
CACHE_DIT_BUILD_CUDA=1 CACHE_DIT_CUDA_BUILD_MODE=FAST MAX_JOBS=32 \
  bash "$WORK/head/tools/build_fast.sh" install -e . --no-build-isolation --no-deps
```

base 需要扩展但不想改变当前 editable 指向时，在 base 树构建 wheel，并只解包本次唯一 wheel 的构建产物：

```bash
git -C "$WORK/base" submodule update --init --recursive
rm -rf "$WORK/base/dist"   # 仅限隔离 base 的构建产物目录
CACHE_DIT_BUILD_CUDA=1 CACHE_DIT_CUDA_BUILD_MODE=FAST MAX_JOBS=32 \
  bash "$WORK/base/tools/build_fast.sh"
shopt -s nullglob
wheels=("$WORK"/base/dist/*.whl)
test "${#wheels[@]}" -eq 1
unzip -o "${wheels[0]}" 'cache_dit/_C_ops*' -d "$WORK/base/src"
```

若复用已有扩展，记录其来源 commit、路径和 SHA256；PR 修改 `csrc/**` 时必须重建，禁止借用。记录 `CACHE_DIT_CUDA_ARCH_LIST`、`TORCH_CUDA_ARCH_LIST` 与 `nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader`，避免继承错误架构。构建后使用新 Python 进程，避免进程内缓存旧加载失败或旧 `.so`。

## 5. 每条命令前的环境指纹

head 运行时设 `TREE="$WORK/head"`，base 运行时设 `TREE="$WORK/base"`，然后执行同一套断言：

```bash
export TREE="$WORK/head"
export PYTHONPATH="$TREE/src"
"$ENV_PY" -c 'import importlib.util, os, sys, torch, cache_dit; root=os.environ["TREE"]; print("python",sys.executable); print("cache_dit",cache_dit.__file__); print("torch",torch.__version__); assert cache_dit.__file__.startswith(root + os.sep); spec=importlib.util.find_spec("cache_dit._C_ops"); print("_C_ops",None if spec is None else spec.origin); assert spec is None or spec.origin.startswith(root + os.sep)'
```

`tests/api` 等需要 `bench/` namespace 的测试可显式使用 `PYTHONPATH="$TREE/src:$TREE"`，普通生成命令只用 `$TREE/src`。测试需要自定义算子时，再执行：

```bash
"$ENV_PY" -c 'from cache_dit.kernels.cuda_ext import cuda_ext_is_available; assert cuda_ext_is_available(), "compiled _C_ops is unavailable"'
```

`cuda_ext_is_available()` 只证明扩展可加载，不能单独证明架构或数值正确；还要完成 §4 的来源/架构记录，并用实际 kernel、profiler 或 spy 证明目标路径没有 fallback。

同时记录：

- `git -C "$WORK/head" rev-parse HEAD` 与 base SHA；
- `pip show cache-dit` 的 editable location；
- `PYTHONPATH`、`ENV_PY`、torch/diffusers 版本；
- 其他 editable `.pth` 指向（尤其 diffusers / attention / CuTe 相关包），审查期间不得修改这些来源仓库；
- `CUDA_VISIBLE_DEVICES` 和开跑前的 GPU 快照。

任何路径、扩展或版本不符合预期都先停止，不得继续产出 A/B 结论。

## 6. GPU 规则

只使用调用方通过 `CUDA_VISIBLE_DEVICES` 注入的卡，例如单卡 `0`、TP2 `0,1`、TP4/CP2×TP2 `0,1,2,3`；不要自行改写成更大的卡集或换成未授权的卡。卡位为空时按“本机没有可用 GPU”处理，跳过 GPU 层并写进 `Not covered`；交互场景可以问用户要卡位，无人值守场景不得提问。

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader
```

- 目标卡存在其他计算进程时，等待其退出并确认显存释放后再启动；不 kill、不抢占、不自动改用其他卡。
- 若显示 `0 MiB + 100% util + 无 compute app`，按陈旧计数器处理：用 `nvidia-smi pmon` 和小 matmul 实测，不要据此永久等待或 reset GPU。
- 显存占用但进程列表为空时，注意可能来自其他容器，仍按“卡未空闲”等待，不得强行启动。
- 多卡测试必须显式 `CUDA_VISIBLE_DEVICES`，防止 rank 落到未授权卡。

## 7. 只读边界、首次自检与清理

允许写入隔离工作区的构建产物和 `.tmp` 资产，但不允许修改 tracked 源码/测试。不要运行会自动格式化的 pre-commit；需要风格检查时选 `yapf --diff`、`flake8`、`clang-format --dry-run --Werror` 等只读形式。

首次使用当前 env 时做最小自检：

```bash
"$ENV_PY" -m cache_dit.generate --help >/dev/null
"$ENV_PY" -m mkdocs --version
gh pr view "$PR" --repo "$REPO" --json statusCheckRollup >/dev/null
ls "$HF_MODELS/FLUX.1-dev/model_index.json"
```

发布 review 后分别检查：

```bash
git -C "$WORK/head" diff --exit-code
git -C "$WORK/head" diff --cached --exit-code
git -C "$WORK/base" diff --exit-code
git -C "$WORK/base" diff --cached --exit-code
git -C "$WORK/head" status --short --untracked-files=no
git -C "$WORK/base" status --short --untracked-files=no
```

确认没有后台测试/生成进程后，只清理由本次审查创建且名称匹配的临时 env；常驻 env 明确保留：

```bash
case "${REVIEW_ENV:-}" in
  "")
    echo "No temporary env was created"
    ;;
  cache-dit-pr-[0-9]*)
    conda env remove -y -n "$REVIEW_ENV"
    ;;
  cache-dit-pr-review)
    echo "Keeping persistent review env"
    ;;
  *)
    echo "Refuse to remove unexpected env: $REVIEW_ENV" >&2
    exit 1
    ;;
esac
```

绝不删除不属于本次审查的 env。`$WORK`、review body、日志、图像、视频和测试报告默认保留，清理由调用方另行决定。
