# Self-hosted Runner 迁移与 Bot 重建

本文件是把「评论触发的 PR Review Bot / Issue Task Bot」从旧 runner 迁移到新环境的操作手册。适用于旧容器/主机退役、更换 GPU 机器或重建自托管 runner 的场景；模板中的 `<OWNER>/<REPO>`、`<RUNNER_DIR>`、`<MIRROR_REPO>`、`<HF_MODELS>` 等均需替换为目标环境的实际值。

## 1. 先确认要迁移什么

两个 bot 的代码都在仓库默认分支上：workflow、`.github/scripts/pr-review/**`、`.github/scripts/issue-task/**` 与 `.agents/skills/cache-dit-code-review/**`。因此「重建 bot」通常**不需要重写代码**，只需：

1. 在旧环境停机并注销 runner；
2. 在新环境注册带正确标签的 runner，恢复依赖、CodeBuddy 登录态与机器级 `.env`；
3. 核对仓库变量/token 与本地 bare mirror；
4. 跑两条 `--preflight` 与 `workflow_dispatch` 冒烟验证。

只有当 workflow / gate / run 脚本 / skill 本身有改动时，才需先合入默认分支（`issue_comment` 类 workflow 只认默认分支版本）。

## 2. 旧环境停机与注销

```bash
# 确认没有运行中或排队中的 job
gh run list --repo <OWNER>/<REPO> --status in_progress
gh run list --repo <OWNER>/<REPO> --status queued
gh api /repos/<OWNER>/<REPO>/actions/runners --jq '.runners[] | {id,name,status,busy}'

# 停进程（不要按命令行 -f 匹配自身）
pkill -x Runner.Listener
# tmux 启动的：tmux kill-session -t <session-name>
# systemd 安装的：./svc.sh stop && ./svc.sh uninstall

# 用一次性 removal token 注销，避免 GitHub 上残留离线 runner
cd <OLD_RUNNER_DIR>
TOKEN="$(gh api -X POST /repos/<OWNER>/<REPO>/actions/runners/remove-token --jq .token)"
RUNNER_ALLOW_RUNASROOT=1 ./config.sh remove --token "$TOKEN"

# 确认注销成功（.credentials 与 .runner 应已删除）
gh api /repos/<OWNER>/<REPO>/actions/runners --jq '.total_count'
```

`config.sh remove` 不接受 `--unattended`，即使打印 `Unrecognized command-line input arguments` 也会完成注销。注销前先在安全位置记录旧 `.env` 的配置项取值（**不要**把 `.credentials`、token 或内部路径写进公开仓库、PR 或日志）；`.env` 权限应为 `600`。

## 3. 新环境前置条件

| 组件 | 要求 |
|---|---|
| `codebuddy` | 在 `PATH`；交互执行一次 `codebuddy` → `/login` 完成 OAuth，保留 `$HOME/.codebuddy`（建议 `700`）；用专用账号，不复用日常开发机登录态 |
| `gh` | ≥ 2.40，在 `PATH`；workflow 通过 checkout 凭证注入，无需 `gh auth login` |
| `conda` | 存在可 clone 的基线 env（由 `SOURCE_ENV` 指定）；缺失时用基线 env `conda create -n <SOURCE_ENV> --clone <BASE_ENV>` 重建 |
| GPU | `nvidia-smi` 可用，卡位由 `CUDA_VISIBLE_DEVICES` 固定；建议 ≥ 100 GB 可用磁盘 |
| 模型权重 | `HF_MODELS` 指向只读挂载目录，只按路径引用，不复制进工作目录 |
| 本地 mirror | 可选但强烈建议：bare 仓库，`origin` 指向可达的 GitHub URL，用于 `git clone --shared` 秒级建 base |
| 基础工具 | `git`、`python3`、`jq` |
| 工作区规则 | Issue Task Bot 的 `CODEBUDDY_RULES_PATH` 指向的文件必须存在（preflight 会检查） |
| 标签 | workflow 的 `runs-on` 标签（如 `[self-hosted, linux, x64, <CUSTOM_LABEL>]`）全部命中 |

## 4. 注册 runner 与注入机器级变量

从仓库 Settings → Actions → Runners 或 API 取一次性注册 token：

```bash
gh api -X POST /repos/<OWNER>/<REPO>/actions/runners/registration-token --jq .token

mkdir -p <RUNNER_DIR> && cd <RUNNER_DIR>
# 下载与仓库 workflow 兼容的 actions-runner 版本后：
RUNNER_ALLOW_RUNASROOT=1 ./config.sh \
  --url https://github.com/<OWNER>/<REPO> \
  --token <REGISTRATION_TOKEN> \
  --labels <CUSTOM_LABEL> --name <NEW_RUNNER_NAME> --unattended
```

`self-hosted` / `Linux` / `X64` 由 runner 自动带上，`--labels` 只追加自定义标签。

在 `<RUNNER_DIR>/.env` 配置机器级变量（权限 `600`，**不要**写进 workflow 的 `env:`：GitHub 会逐行打印 workflow env 到公开日志）：

```bash
HF_MODELS=<models-root>
SOURCE_ENV=<conda-baseline-env>
MIRROR_REPO=<bare-mirror-path>
CUDA_VISIBLE_DEVICES=<gpu-ids>
MODEL=<codebuddy-model>
CODEBUDDY_RULES_PATH=<path-to-CODEBUDDY.md>   # 仅 Issue Task Bot 需要；缺失时按脚本默认值
```

无 systemd 的容器里用 `env -i` 启动，避免从调用方 shell 继承 `NODE_OPTIONS`、`PYTHONPATH`、`CODEBUDDY_*`：

```bash
tmux new -d -s gh-runner "env -i HOME=$HOME USER=$USER LOGNAME=$USER \
  SHELL=/bin/bash LANG=C.UTF-8 TERM=xterm \
  PATH=<minimal-path-including-condabin> \
  RUNNER_ALLOW_RUNASROOT=1 bash -c 'cd <RUNNER_DIR> && ./run.sh >> runner.log 2>&1'"
```

有 systemd 的机器改用 `./svc.sh install && ./svc.sh start`。启动后检查 `Runner.Listener` 进程环境不含 `NODE_OPTIONS` / `PYTHONPATH` / `CODEBUDDY_*`，并确认 GitHub 侧新 runner `online` 且标签齐全。改完 `.env` 需要重启 runner 才生效。

## 5. 仓库侧变量与 token

| 名称 | 类型 | 说明 |
|---|---|---|
| `PR_REVIEW_ALLOWED_USERS` | variable | 允许触发 PR review 的登录名，逗号分隔、大小写不敏感；每一项仍必须是仓库 `admin` |
| `PR_REVIEW_BOT_LOGIN` | variable | 发布/评论身份；**不能等于**硬编码的触发者账号（否则 Issue Task Bot preflight 失败，且自身评论会被过滤） |
| `PR_REVIEW_TOKEN` | secret（可选） | 未设置时两个 bot 回落 `GITHUB_TOKEN`。Issue Task Bot 需要 push 分支并开 draft PR，建议配置与 `PR_REVIEW_BOT_LOGIN` 同身份、具备 `contents: write`、`pull-requests: write`、`issues: write` 的 GitHub App installation token 或 fine-grained PAT；不要给 workflows 权限 |

早期版本的仓库变量（例如 `PR_REVIEW_CUDA_VISIBLE_DEVICES` / `PR_REVIEW_HF_MODELS` / `PR_REVIEW_MIRROR_REPO` / `PR_REVIEW_MODEL` / `PR_REVIEW_SOURCE_ENV`）已迁移到 runner `.env`，不再被当前 workflow 读取，迁移时可忽略或清理。

## 6. 重建 bare mirror（如使用 `MIRROR_REPO`）

```bash
git clone --bare <FULL_REPO_ROOT> <MIRROR_REPO>
git -C <MIRROR_REPO> remote set-url origin https://github.com/<OWNER>/<REPO>.git
git -C <MIRROR_REPO> fetch --prune origin
```

共享 clone（`git clone --shared`）的 `.git/objects/info/alternates` 指向 bare mirror；若 mirror 被删除或移动，job 会报 `unable to normalize alternate object path` / `unresolved deltas left after unpacking`。此时按上面步骤重建 mirror，再删掉旧 base clone 重新 `--shared` 克隆并把 base 的 `origin` 指回 GitHub。preflight 应显示 `local mirror: available`。

## 7. 上线与冒烟验证顺序

1. 确认默认分支已包含两个 workflow、脚本与 `.agents/skills/cache-dit-code-review/**`。
2. 在默认分支 checkout 下跑两条预检（都不触发 PR/issue）：

```bash
REPOSITORY=<OWNER>/<REPO> TRUSTED_ROOT="$(pwd)" GH_TOKEN="$(gh auth token)" \
  bash .github/scripts/pr-review/run-review.sh --preflight
REPOSITORY=<OWNER>/<REPO> TRUSTED_ROOT="$(pwd)" GH_TOKEN="$(gh auth token)" \
  bash .github/scripts/issue-task/run-task.sh --preflight
```

3. 用 `workflow_dispatch` 触发 PR Review Bot，挑一个非 draft、体量小的 PR，依次观察：gate 受理评论 → review job preflight 指纹（codebuddy / gh / `.env` / mirror / 卡位）→ 最终 review 的 verdict 行。
4. 用 `workflow_dispatch` 验证 Issue Task Bot：先确认 preflight 与 gate 通过；正式任务选明确可执行的 issue，核对「新 commit → `bot/issue-<N>` 分支 → draft PR（正文含 `#<N>`）→ issue 回评 PR 链接」全链路。
5. 清理冒烟产生的受理评论；确认 job 日志、issue/PR 评论中没有内部绝对路径或环境变量取值。

## 8. 已知坑速查

- **环境继承**：从带 CodeBuddy hook 的 shell 启动 tmux 会继承 `NODE_OPTIONS=--require=<...>/node-language-shim.cjs`，旧 shim 目录被清理后所有 node action 报 `MODULE_NOT_FOUND`；用 `env -i` 启动并检查 runner 目录残留 `.path`。
- **失效 git 镜像**：runner 用户 `~/.gitconfig` 的 `insteadOf` / `pushInsteadOf` 指向不可达镜像会让 `actions/checkout` 解析失败；两个 workflow 已按 job 设置 `GIT_CONFIG_GLOBAL=${{ runner.temp }}/gitconfig-{review,task}` 隔离，mirror 自身 `origin` 也必须可达。
- **skill 装载**：headless CLI 只认 `$HOME/.codebuddy/skills` 与 cwd 的 `.codebuddy/skills`；`run-review.sh` 会在 job 中处理软链，不要对真实目录直接 `ln -sfn`，先清理失效链接。
- **登录态与结构化输出**：`codebuddy` 未 `/login` 会 preflight 失败；脚本固定 `--model "$MODEL" --effort max`，输出是事件数组，取末条 `type == "result"` 的 `structured_output`，并兼容 `{"data": {...}}` 包裹。
- **`gh api --paginate --jq` 按页执行**：跨页取最后一条需 `.[] | select(...) | .url` 再 `tail -1`。
- **bot 语义边界**：PR Review Bot 永不发布 `APPROVE` event，通过结论发 `COMMENT`；Issue Task Bot 只开 draft PR，模糊/无任务要求必须 `rejected` 且不动代码。
- **磁盘回收**：脚本开跑前回收 3 天前的旧工作目录与临时 conda env，可用磁盘低于阈值时清空全部工作目录与 base clone。
- **更多细节**：见 `automation-bot.md`、`environment.md`，以及仓库中的 `.github/PR-REVIEW-BOT.md`、`.github/ISSUE-TASK-BOT.md`（若存在）。
