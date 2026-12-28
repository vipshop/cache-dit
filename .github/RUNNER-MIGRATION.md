# Self-hosted Runner 与两个 Bot 的迁移重建手册

本文件记录旧容器退役时的关闭动作、迁移所需状态，以及在新环境重新启用 GitHub Actions runner、恢复 PR Review Bot 与 Issue Task Bot 的可执行步骤。

## 1. 旧容器关闭记录（2026-12-28）

- 自托管 runner `cache-dit-gpu-01`（id `22`，labels `self-hosted, Linux, X64, cache-dit-review`）：无运行中/排队中的 job，已 `pkill -x Runner.Listener` 并删除 tmux 会话 `gh-runner`。
- 已用 `POST /repos/vipshop/cache-dit/actions/runners/remove-token` 取得一次性 token 并执行 `./config.sh remove`；`.credentials`、`.runner` 已删除，`vipshop/cache-dit` 的 runner 列表为空。
- 旧容器 runner `.env` 快照（新环境按需调整路径，不要写进 workflow `env:`）：

```bash
HF_MODELS=/workspace/dev/vipdev/hf_models
SOURCE_ENV=cdit-latest
MIRROR_REPO=/workspace/dev/vipshop/cdit-team/pr-review/cache-dit
CUDA_VISIBLE_DEVICES=0,1,2,3
MODEL=deepseek-v4.1-flash
```

- 两个 bot 的代码已在 `vipshop/cache-dit` main 分支，不需要重写代码；重建指「新环境注册 runner + 恢复依赖/登录态/仓库变量 + 冒烟验证」。关键 commit：`9ef32b57`（Issue Task Bot #1555）、`9b2d2ce7`（issue-task git config 隔离 #1557）、`2aba4209`（pr-review git config 隔离 #1563）。
- 旧容器未删除 `/root/actions-runner`、`_work`、日志与 review/issue 产物，随容器退役一起处理。

## 2. 新环境前置条件

| 组件 | 要求 |
|---|---|
| `codebuddy` | 在 `PATH`；交互执行一次 `codebuddy` → `/login` 完成 OAuth，保留 `$HOME/.codebuddy`（权限 `700`）；旧容器为 `2.192.0` |
| `gh` | ≥ 2.40，在 `PATH`；workflow 通过 checkout 凭证注入，无需 `gh auth login` |
| `conda` | 存在可 clone 的基线 env（`cdit-latest`，torch 2.15 + cu132）；缺失时 `conda create -n cdit-latest --clone cdit` |
| GPU | `nvidia-smi` 可用，卡位由 `.env` 的 `CUDA_VISIBLE_DEVICES` 固定；≥ 100 GB 可用磁盘 |
| 模型权重 | `HF_MODELS` 指向只读挂载目录，只按路径引用，不复制进工作目录 |
| 本地 mirror | bare 仓库，`origin` 指向可达的 `https://github.com/vipshop/cache-dit.git`，用于 `git clone --shared` 秒级建 base |
| 基础工具 | `git`、`python3`、`jq` |
| 工作区规则 | Issue Task Bot 的 `CODEBUDDY_RULES_PATH`（默认 `/workspace/dev/vipshop/CODEBUDDY.md`）必须存在，preflight 会检查 |
| 标签 | 自定义标签 `cache-dit-review`；与 `self-hosted`、`Linux`、`X64` 共同命中 `runs-on: [self-hosted, linux, x64, cache-dit-review]` |

建议 runner 使用专用 unix 账号，不要复用日常开发机的 `$HOME/.codebuddy` 登录态。

## 3. 注册 runner 与注入机器级变量

```bash
# GitHub 侧取一次性注册 token
gh api -X POST /repos/vipshop/cache-dit/actions/runners/registration-token --jq .token

mkdir -p ~/actions-runner-cache-dit && cd ~/actions-runner-cache-dit
# 下载与旧容器一致的 actions-runner 2.339.0 后：
RUNNER_ALLOW_RUNASROOT=1 ./config.sh --url https://github.com/vipshop/cache-dit \
  --token <REGISTRATION_TOKEN> --labels cache-dit-review \
  --name <new-runner-name> --unattended
```

在 runner 安装目录写 `.env`（权限 `600`），内容参考 §1 快照并替换为新环境路径；可选追加 `CODEBUDDY_RULES_PATH`。

启动（**必须用 `env -i` 清理继承的环境变量**，见 §6）：

```bash
tmux new -d -s gh-runner "env -i HOME=$HOME USER=$USER LOGNAME=$USER \
  SHELL=/bin/bash LANG=C.UTF-8 TERM=xterm \
  PATH=/usr/local/bin:/usr/bin:/bin:/workspace/dev/miniconda3/condabin \
  RUNNER_ALLOW_RUNASROOT=1 bash -c 'cd ~/actions-runner-cache-dit && ./run.sh >> runner.log 2>&1'"
```

启动后检查 `Runner.Listener` 进程环境**不含** `NODE_OPTIONS`、`PYTHONPATH`、`CODEBUDDY_*`；GitHub 侧确认新 runner `online` 且四个标签齐全。若机器有 systemd，改用 `./svc.sh install && ./svc.sh start`。

## 4. 仓库侧变量、secret 与权限

| 名称 | 类型 | 说明 |
|---|---|---|
| `PR_REVIEW_ALLOWED_USERS` | variable | 可触发 PR review 的登录名，逗号分隔、大小写不敏感；默认 `DefTruth`；每一项仍必须是仓库 `admin` |
| `PR_REVIEW_BOT_LOGIN` | variable | 发布身份，默认 `github-actions[bot]`；**不能等于 `DefTruth`**（issue-task preflight 会失败） |
| `PR_REVIEW_TOKEN` | secret（可选） | 未设置时两个 bot 都回落 `GITHUB_TOKEN`。Issue Task Bot 需 push `bot/issue-<N>` 并开 draft PR，建议配置与 `PR_REVIEW_BOT_LOGIN` 同身份、具备 `contents: write`、`pull-requests: write`、`issues: write` 的 GitHub App installation token 或 fine-grained PAT；不要给 workflows 权限，不要用 `DefTruth` 本人 token |

- 旧容器残留的仓库变量 `PR_REVIEW_CUDA_VISIBLE_DEVICES` / `PR_REVIEW_HF_MODELS` / `PR_REVIEW_MIRROR_REPO` / `PR_REVIEW_MODEL` / `PR_REVIEW_SOURCE_ENV` 已不再被两个 workflow 读取，无需迁移，可按需清理。
- 触发者 `DefTruth` 仍需为仓库 `admin`；Issue Task Bot 还要求 issue 作者与评论者均为 `DefTruth`，该条件硬编码，不可通过变量扩展。

## 5. 恢复 bare mirror（如新环境没有）

```bash
git clone --bare /workspace/dev/vipshop/cache-dit <MIRROR_REPO>
git -C <MIRROR_REPO> remote set-url origin https://github.com/vipshop/cache-dit.git
git -C <MIRROR_REPO> fetch --prune origin
```

若改用已有工作仓库 clone 镜像，注意 `--shared` 生成的 `.git/objects/info/alternates` 会指向源仓库；源仓库移动或删除会导致 `unresolved deltas left after unpacking`，应重建 bare mirror。preflight 应显示 `local mirror: available`。

## 6. 上线与冒烟验证顺序

1. 确认 main 已包含两个 workflow、`.github/scripts/pr-review/**`、`.github/scripts/issue-task/**`、`.agents/skills/cache-dit-code-review/**`（`issue_comment` 类 workflow 只认默认分支版本）。
2. 两条本地预检命令（都不触发 PR/issue）：

```bash
cd <cache-dit checkout>
REPOSITORY=vipshop/cache-dit TRUSTED_ROOT="$(pwd)" GH_TOKEN="$(gh auth token)" \
  bash .github/scripts/pr-review/run-review.sh --preflight
REPOSITORY=vipshop/cache-dit TRUSTED_ROOT="$(pwd)" GH_TOKEN="$(gh auth token)" \
  bash .github/scripts/issue-task/run-task.sh --preflight
```

3. `workflow_dispatch` 触发 **PR Review Bot**，挑一个非 draft、体量小的 PR，观察：gate 受理评论 → review job preflight 指纹（codebuddy/gh/`.env`/mirror/卡位）→ 最终 review 的 `Verdict` 行。
4. `workflow_dispatch` 触发 **Issue Task Bot**：先只确认 preflight 与 gate 通过；正式任务用明确可执行的 issue 验证「新 commit → `bot/issue-<N>` 分支 → draft PR（`Closes #<N>`）→ issue 回评 PR 链接」全链路。
5. 验证后清理冒烟产生的受理评论；确认 job 里没有打印内部绝对路径或环境变量值。

## 7. 已知坑速查

- **runner 环境继承**：从 CodeBuddy shell 启动 tmux 会继承 `NODE_OPTIONS=--require=<...>/node-language-shim.cjs`，旧版 shim 目录被清理后所有 node action `MODULE_NOT_FOUND`；用 `env -i` 启动并删除 runner 目录下残留的 `.path`。
- **失效 git 镜像**：`/root/.gitconfig` 的 `insteadOf`/`pushInsteadOf` 指向不可达镜像会让 `actions/checkout` 报 `Could not resolve host`；两个 workflow 已按 job 设置 `GIT_CONFIG_GLOBAL=${{ runner.temp }}/gitconfig-{review,task}`，mirror 自身 `origin` 也必须可达。
- **skill 注册**：headless CLI 只认 `~/.codebuddy/skills` 与 cwd `.codebuddy/skills`；`run-review.sh` 会在 job 中处理软链，注意失效软链不要直接 `ln -sfn` 覆盖真实目录。
- **登录态与模型**：两个脚本固定 `--model "$MODEL" --effort max`；`codebuddy` 未 `/login` 会直接 preflight 失败；输出为事件数组，取末条 `type=="result"` 的 `structured_output`，兼容 `{"data": {...}}` 包裹。
- **`gh api --paginate --jq` 按页执行**，跨页取最后一条需 `.[] | select(...) | .url` 再 `tail -1`。
- **bot 语义边界**：PR Review Bot 永不发布 `APPROVE` event，通过结论发 `COMMENT` 且首行固定感谢语；Issue Task Bot 只开 draft PR，模糊任务必须 `rejected` 且不动代码。
- **磁盘回收**：PR/task 脚本每次开跑前回收 3 天前的旧目录与临时 conda env，可用磁盘 < 40G 时清空全部工作目录与 base clone。
- **更多细节**：见 `.github/PR-REVIEW-BOT.md`、`.github/ISSUE-TASK-BOT.md` 与 `.agents/skills/cache-dit-code-review/references/automation-bot.md`。
