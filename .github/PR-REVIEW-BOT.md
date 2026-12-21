# PR Review Bot

`/cache-dit-bot`、`/cache-dit-review`、`/cache-dit-code-review` 这三条 PR 评论命令会把一次完整的 `cache-dit-code-review` 审查排到自托管 GPU runner 上执行，并把英文 review 发回 PR。

## 1. 什么时候生效

- `issue_comment` 与 `pull_request_review_comment` 只在**默认分支**上的 workflow 文件版本生效。改 `.github/workflows/pr-review-bot.yml`、`.github/scripts/pr-review/**` 或 `.agents/skills/cache-dit-code-review/**` 之后，必须先合入默认分支，评论触发才会用新版本。
- 调试期用 `workflow_dispatch`（需要填 PR 编号）在默认分支上手动跑，不要在功能分支上改完就直接评论。

## 2. 触发与闸门

| 条件 | 行为 |
|---|---|
| 命令不在行首，或位于 fenced code block 内 | 忽略 |
| 评论者是 bot | 忽略（workflow 层已过滤） |
| 评论者不在触发名单（默认只有仓库管理员 `DefTruth`） | 忽略，并在 job 日志说明 |
| 评论者是名单用户但不是仓库 `admin` | 忽略 |
| PR 已关闭、处于 draft 状态 | 忽略 |
| PR 来自 fork | 允许；只有名单内管理员触发时才执行，日志标注 fork |
| 当前 head 已有 bot 的 `APPROVED` / `CHANGES_REQUESTED` review，或 `COMMENTED` 且正文含 `## Validation` | 在 gate 日志写明既有 review 链接并跳过 |
| 其他情况 | 在 PR 上回一条受理评论（同一 bot 账号复用同一条），然后排队 |

同一 PR 同时只跑一个审查（`concurrency: pr-review-<pr>`，不取消运行中的任务）。GitHub 的同一并发组最多保留一个运行中加一个排队中的 run，第三次触发会替换掉排队中的那个；需要重跑时，等当前 run 结束后再评论。命令之后的文字会作为「审查重点提示」注入 prompt 的 untrusted 区块，不能扩大权限、跳过验证或提前结束。

## 3. 注册 runner

workflow 的 `runs-on` 是 `[self-hosted, linux, x64, cache-dit-review]`，四个标签都需要匹配。

```bash
# 在 GitHub 仓库 Settings -> Actions -> Runners 取 registration token
# 或用：gh api -X POST repos/vipshop/cache-dit/actions/runners/registration-token --jq .token
mkdir -p ~/actions-runner-cache-dit && cd ~/actions-runner-cache-dit
./config.sh --url https://github.com/vipshop/cache-dit \
  --token <REGISTRATION_TOKEN> \
  --labels cache-dit-review \
  --name cache-dit-review-1 --unattended
./run.sh
```

- 默认标签 `self-hosted` / `linux` / `x64` 由 runner 自动带上，`--labels` 只追加自定义标签；`runs-on` 的四个标签要能同时命中。
- 在没有 systemd 的容器里以 root 运行，两条命令都要加 `RUNNER_ALLOW_RUNASROOT=1` 前缀；有 systemd 的机器改用 `./svc.sh install && ./svc.sh start`。
- 优先用一次性 runner（`config.sh --ephemeral`，或每次跑完重新注册）。公开仓库加自托管 runner 意味着获批的 workflow 会在这台机器上执行；闸门只允许名单内管理员触发（fork PR 同样允许，信任锚点是触发者本人），但仍建议专用机器、专用 unix 用户。
- 用专用账号在 runner 上登录 CodeBuddy（见 §4），不要复用个人 OAuth 凭据；`$HOME/.codebuddy` 目录收紧为 `700`，凭据文件 `600`。如果在单用户容器里复用了已登录的 `$HOME/.codebuddy`，这台机器同时作为工作机时 job 环境也能读到该登录态，建议改成专用账号。
- 不建议把生产密钥、内部凭据或共享 home 目录挂进这台 runner。

## 4. runner 需要什么

| 依赖 | 要求 |
|---|---|
| `codebuddy` | 已安装并在 `PATH`；交互执行一次 `codebuddy` → `/login` 完成 OAuth，`~/.codebuddy` 保留登录态 |
| `gh` | 已登录可用（workflow 用 `GH_TOKEN` 注入，无需 `gh auth login`），版本 ≥ 2.40 |
| `conda` | 存在可 clone 的基线 env，由 runner `.env` 的 `SOURCE_ENV` 指定（见 §5） |
| `nvidia-smi` | GPU 验证需要；纯 docs 审查可无 |
| 模型权重 | 由 runner `.env` 的 `HF_MODELS` 指定。**只按路径只读引用，不复制、不打包**；runner 应直接挂载已有本地权重目录 |
| 磁盘 | 双份 CUDA 构建与 env clone，建议 ≥ 100 GB 可用 |

预检命令（不触碰 PR）：

```bash
REPOSITORY=vipshop/cache-dit TRUSTED_ROOT="$(pwd)" GH_TOKEN="$(gh auth token)" \
  bash .github/scripts/pr-review/run-review.sh --preflight
```

`SOURCE_ENV`、`HF_MODELS` 未设置时 workflow 仍可跑，但审查会把 GPU / 真实模型验证写进 `Not covered`。

review job 的 checkout/preflight/run/finalize 步骤设置 `GIT_CONFIG_GLOBAL=${{ runner.temp }}/gitconfig-review`，隔离 runner 用户的全局 `~/.gitconfig`（例如失效镜像的 `insteadOf` / `pushInsteadOf` 重写），确保 checkout、mirror refresh 与 PR head fetch 走直接的 GitHub HTTPS 并保留 token 凭证路径；`MIRROR_REPO` 自身的 `origin` 也必须指向可达的 GitHub URL。

## 5. 仓库变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `PR_REVIEW_ALLOWED_USERS` | `DefTruth` | 允许触发 review 的登录名，逗号分隔，大小写不敏感；每一项仍必须同时是仓库 `admin` |
| `PR_REVIEW_BOT_LOGIN` | `github-actions[bot]` | 发布 review 的账号；gate 去重、run-review 核对已发布 review 与 finalize 都使用该值，workflow 会把它传给 gate 与执行/收尾步骤，换成 PAT 时同步修改 |

### 机器本地变量（放 runner 的 `.env`，不要放 workflow env）

GitHub 会在每个 step 开头把 workflow 里定义的 `env:` 打印进日志。公开仓库下，凡是含内部路径的变量都不能出现在那里，改由 runner 安装目录下的 `.env` 注入（runner 启动时加载，权限应设为 `600`）：

| runner `.env` | 含义 |
|---|---|
| `HF_MODELS` | 模型权重根，只读引用 |
| `SOURCE_ENV` | conda 基线 env |
| `MIRROR_REPO` | review 专用 bare mirror 路径 |
| `CUDA_VISIBLE_DEVICES` | 审查可用卡位（卡号可在日志里展示） |
| `MODEL` | 审查使用的模型，例如 `deepseek-v4.1-flash`；不放在 workflow env 里，避免逐行打印 |

改完 `.env` 需要重启 runner（`pkill -x Runner.Listener` 后重新 `./run.sh`）。脚本自身的输出也不再打印绝对路径。

### 发布身份与头像

`GITHUB_TOKEN` 的发布身份是 `github-actions[bot]`，头像是 GitHub 固定的，**无法自定义**。要显示自定义头像（例如 🤖），需要换发布身份：

- **GitHub App**（推荐）：创建 App、上传头像、安装到本仓库，用 `actions/create-github-app-token` 生成 installation token 写入 secret `PR_REVIEW_TOKEN`；身份是 `<app-slug>[bot]`。
- **独立账号 + PAT**：新建账号并把头像设为 🤖，生成对该仓库有 `pull-requests: write` 与 `issues: write` 的 fine-grained PAT，存为 secret `PR_REVIEW_TOKEN`；身份是该账号。

两种方式都要同步把 `PR_REVIEW_BOT_LOGIN` 改成对应登录名，因为去重按发布者匹配。workflow 读取 `secrets.PR_REVIEW_TOKEN`，未设置时回落到 `GITHUB_TOKEN`，所以不配也能继续用。

## 6. 安全边界

- **bot 不发布 `APPROVE`**：批准 event 由 maintainer 本人决定。所有发布的 review 正文第一行固定为 `🤖[cache-dit-bot]: Thanks for your contribution! Here are the review comments for this PR.`（感谢贡献并说明以下是本次 review 意见），空一行后写正文；结论是通过时 bot 发 `COMMENT`，header 行后的第一条内容行写 `Verdict: APPROVE — recommendation only; a maintainer decides the actual approval`；结构化输出只有 `COMMENT` / `REQUEST_CHANGES` 两种值，出现其它值按失败处理。
- `REQUEST_CHANGES` 由 bot 发出后作者无法自行 dismiss，会长期卡住 merge gate；非阻塞结论一律用 `COMMENT`。
- PR head 只在 `$REVIEW_WS` 内 checkout 与执行；带 token 的 checkout 目录只放默认分支的可信脚本。
- **token 不放进 workflow 的 `env:`**：GitHub 会把每个 run step 的 `env:` 逐行打印进日志（值掩码为 `***`，但会出现 `GH_TOKEN` 一行）。两个 checkout 步骤改用 `persist-credentials: true` + `token: ${{ secrets.PR_REVIEW_TOKEN || github.token }}` 持久化凭证；脚本在 `GH_TOKEN` 为空时从本地 git config 的 `http.https://github.com/.extraheader` 解码，只在进程内 export 给 `gh`/codebuddy，checkout 的 post step 在 job 结束时移除凭证。
- 失败与未完成状态用 issue comment（带 `<!-- pr-review-bot: incomplete -->` 标记）通知，不会被误判成「已审」。
- 审查日志与产物留在 runner 的 `$REVIEW_WS/.review/pr-<n>/`；收尾时把 `job-status.md` 与 `agent-summary.md` 打进 job 日志（可折叠分组），不再依赖 `upload-artifact`——runner 下载该 action 要直连 `codeload.github.com`，100 秒就超时。
- **临时资产会自动回收**，避免容器膨胀：job 收尾（含失败）删除该 PR 的 `head/`、`base/`、`outputs/` 与 `cache-dit-pr-<n>` env；每次开跑前回收超过 3 天的旧 PR 目录与 `cache-dit-pr-*` env；可用磁盘低于 40G 时清空所有 review 目录与 base clone（下次从 mirror 秒级重建）。日志与 review body 默认保留，但受上述 3 天和低磁盘回收约束。
- **公开输出的脱敏**：`agent-summary.md` 会打印进公开 job 日志，失败通知会发到 PR 评论；脚本会把 token、`HOME`/workspace/`WORK`/`REVIEW_ROOT`/`HF_MODELS`/`MIRROR_REPO` 路径和 `SOURCE_ENV` 名称替换为占位符，发布后还会扫描 review 正文是否含本地路径或环境值并给 warning。prompt 也禁止在公开正文与 summary 写这些值。
- **残余风险**：PR 代码以 runner 用户运行，与 reviewer 同 uid，能读到 `GH_TOKEN`（以及 `$HOME/.codebuddy` 登录态）；请使用最小权限的 GitHub App / fine-grained PAT，不要把无关秘密放到这台机器，并优先用专用账号或一次性 runner。

## 7. 排障

| 现象 | 排查 |
|---|---|
| 评论后没有任何反应 | workflow 是否已合入默认分支；评论者是否在 `PR_REVIEW_ALLOWED_USERS` 名单内且为仓库 `admin`；命令是否在行首 |
| 一直 `queued` | runner 是否在线且四个标签齐全 |
| `codebuddy is not logged in` | 在 runner 上交互执行 `codebuddy` → `/login` |
| Checkout 报 `Could not resolve host: ghfast.top` 或 git fetch 超时 | runner 用户 `~/.gitconfig` 或 `MIRROR_REPO` origin 还指向失效镜像；workflow 已用 `GIT_CONFIG_GLOBAL` 隔离，检查 mirror `origin` 与运行的是最新 main 版本 workflow |
| review 未发布但 run 成功 | 看 `job-status.md` 的 `reason` 与 `logs/codebuddy.err` |
| job 日志出现 `comes from a fork` | 正常：说明这是 fork PR，已由名单内管理员授权执行 |
| job 日志仍打印 `HF_MODELS` / `MIRROR_REPO` 等变量 | 触发时的默认分支还是旧 workflow；或改了 runner `.env` 但没重启 runner |
| 同一个 head 反复跳过 | 已有结论 review；如需复审请推新 commit 或换 head |
