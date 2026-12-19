# Issue Task Bot

在普通 issue 下评论 `/cache-dit-bot`（可选附带补充说明），会把「读取该 issue 并在自托管 runner 上由 headless CodeBuddy 实现任务」排到 self-hosted runner 执行。实现完成后 bot 会推送分支并以 **draft PR** 提交，且必须在 PR 正文关联该 issue（`Closes #<issue>`）；随后在 issue 回评 PR 链接。

## 1. 触发条件与鉴权

只有同时满足以下条件才会运行，其余全部静默跳过并在 gate 日志说明原因：

- 事件是 `issue_comment: [created]`（编辑评论不触发），且评论位于**普通 issue**（`.issue.pull_request` 为空；PR 评论继续交给 `pr-review-bot`）。
- issue 处于 `OPEN` 状态。
- **issue 由 `DefTruth` 创建**（`issue.user.login == DefTruth`，大小写不敏感）。
- **评论者是 `DefTruth` 本人**（`ACTOR == DefTruth`，大小写不敏感），且经 API 校验为仓库 `admin`；这是硬编码条件，**不可通过仓库变量追加名单**。
- 忽略 bot 自身的评论（workflow 的 `user.type != 'Bot'`；gate 里还显式跳过 `actor == BOT_LOGIN`）。
- 评论行首（非 fenced code block）为 `/cache-dit-bot`；命令后的文字作为补充上下文注入 prompt 的 untrusted 区块，不能改变权限或跳过校验。
- 按评论 id 去重：同一触发评论已有 bot 的受理评论（marker `<!-- issue-task-bot:ack:<comment_id> -->`）则跳过。

与 PR review bot 一样，`issue_comment` 类 workflow 只在**默认分支（main）**上的版本生效：改 workflow、脚本、prompt 或 schema 必须合入 main 后才会被新评论引用。调试可用 `workflow_dispatch`（填 issue 编号与可选 instruction）。

## 2. 行为

1. gate 在 ubuntu-latest 解析事件、鉴权并在 issue 下贴受理评论；task job 在 `[self-hosted, linux, x64, cache-dit-review]` 执行，按 issue 串行（`concurrency: issue-task-<issue>`，不取消运行中的任务）。GitHub 同一并发组最多保留 1 running + 1 pending；同 issue 第三次触发会替换排队中的 run，需要重试请等当前 run 结束后再评论。
2. runner 侧脚本从 base clone 克隆出隔离的工作仓库到 `<issue-task-ws>/.tasks/issue-<N>/repo`，检出 `bot/issue-<N>` 分支（远端该分支已存在则继续），通过 GitHub API 读取 issue 标题/正文与分页评论（只保留 `DefTruth` 的评论、跳过 bot 自身评论）注入 prompt，并从工作仓库目录调用：

   `codebuddy -p ... -y --model $MODEL --effort max --output-format json --json-schema task-schema.json --max-turns 1000 --no-session-persistence`

3. prompt 要求 agent 开工前**必须读取并遵循工作区 `CODEBUDDY.md` 工作规范**（路径 `CODEBUDDY_RULES_PATH`，默认 `/workspace/dev/vipshop/CODEBUDDY.md`；不存在时 prompt 会要求向上寻找 `CODEBUDDY.md`/`AGENTS.md`，但 preflight 会先检查默认路径不存在即失败），并**按其中的 Agent Loop 工作流执行**：`规划 → Review-Plan 审核计划 → 实现 → Code-Review 审核 → 主 Agent 改动/自审 → commit → 报告`（headless 下若自定义 `Review-Plan`/`Code-Review` agent 未注册，则要求显式执行等价审查并记录到 `agent-summary.md`）；同时按改动路径加载对应的 cache-dit skill。环境中共享基线 conda env（`SOURCE_ENV`）只读，禁止直接 pip/修改；需要独立环境时必须 clone 为 `cache-dit-task-<N>`，由收尾脚本清理。
4. **模糊/无任务要求必须拒绝**：若 issue 没有明确的任务要求（空泛标题、提问、讨论、占位、仅链接等），或目标/范围/验收标准过于模糊、互相矛盾，agent 不得改文件/提交/推分支/开 PR，返回 `status=rejected` 并在 `summary` 写明缺失信息与明确拒绝理由；脚本把理由以 issue 评论形式贴回 issue。脚本还会校验 rejected 时 `branch`/`pr_url` 为空、工作区干净、HEAD 与远端分支未变化，违反则按失败处理而不发布 rejected。
5. **任务明确时**：agent 在隔离仓库中实现、补测试与验证（按 CODEBUDDY.md Agent Loop），英文 commit，push `bot/issue-<N>`，创建 **draft** PR（base 为默认分支），PR 正文必须关联该 issue（`Closes #<N>` 或同仓库 issue 链接）。脚本用 GitHub API 校验：分支存在 open PR、PR 为 draft、base 为默认分支、PR 正文包含该 issue 引用，并且本次运行产生了新 commit，才回评 `completed` 与 PR 链接。
6. 其它结果状态：`blocked`（任务明确但缺环境/权重/权限等）与 `failed`（尝试实现但未完成，或 agent `is_error`/超时/无结构化结果）都会在 issue 回评原因；`failed` 运行收尾会贴 `<!-- issue-task-bot: incomplete -->` 通知（含 run 链接与原因）。所有公开摘要与评论都会脱敏 runner 本地路径、环境变量、token。
7. 收尾清理：删除该 issue 的工作仓库、outputs、prompt/issue JSON 与临时 conda env `cache-dit-task-<N>`；每次开跑前回收超过 3 天的旧任务目录与 `cache-dit-task-*` env；可用磁盘低于 40G 时清空全部任务目录与 base clone。日志、`job-status.md`、`agent-summary.md` 保留在 runner 上并打印到 job 日志（分组可折叠）。

## 3. runner 要求

与 PR review bot 共用同一 runner 标签 `[self-hosted, linux, x64, cache-dit-review]` 与机器本地 `.env`；不要把这些内部路径写进 workflow `env:`（GitHub 会逐行打印）：

| runner `.env` / 环境 | 含义 |
|---|---|
| `MODEL` | 使用的模型，默认 `deepseek-v4.1-flash` |
| `CUDA_VISIBLE_DEVICES` | 本机任务可用卡位；当前 runner 默认 `0,1,2,3` |
| `HF_MODELS` | 模型权重根，只读引用 |
| `SOURCE_ENV` | 可 clone 的基线 conda env |
| `MIRROR_REPO` | 本地完整仓库镜像，用于秒级 clone |
| `CODEBUDDY_RULES_PATH`（可选） | 覆盖默认 `CODEBUDDY.md` 路径；该文件不存在时 preflight 直接失败 |

task job 的 checkout/preflight/run/finalize 步骤设置 `GIT_CONFIG_GLOBAL=${{ runner.temp }}/gitconfig-task`，隔离 runner 用户的全局 `~/.gitconfig`（例如镜像 URL 的 `insteadOf` / `pushInsteadOf` 重写），避免 checkout 被重写到不可用镜像或 HTTPS push 被改写成 SSH 身份。

runner 需要 `codebuddy`（已完成 `/login`）、`gh`、`git`、`python3`、`jq`，建议 `conda` / `nvidia-smi` / 模型权重 / ≥100G 可用磁盘。预检命令（不触碰 issue）：

```bash
REPOSITORY=vipshop/cache-dit TRUSTED_ROOT="$(pwd)" GH_TOKEN="$(gh auth token)" \
  bash .github/scripts/issue-task/run-task.sh --preflight
```

## 4. 仓库变量、token 与权限

| 变量 / secret | 说明 |
|---|---|
| `PR_REVIEW_BOT_LOGIN` | 与 review bot 共用发布身份；gate 去重、受理/结果评论、finalize 检查都使用该值；**不能等于 `DefTruth`**（等于时 preflight 失败） |
| `PR_REVIEW_TOKEN` | 发布与提交/开 PR 使用的 token；未设置时回落到 `github.token` |
| workflow `permissions` | 顶层 `contents: read`、`issues: write`、`pull-requests: write`；只有 `task` job 升为 `contents: write`（其余同上） |

- 推送分支与开 PR 需要写权限：`PR_REVIEW_TOKEN` 需为对该仓库有 `contents: write`、`pull-requests: write`、`issues: write` 的 fine-grained PAT 或 GitHub App token；**建议不要给 workflows 权限**（prompt 也禁止无故改 `.github/workflows/**`）。
- token 身份必须等于 `PR_REVIEW_BOT_LOGIN`，且**不能是 `DefTruth` 本人**：若 token 属于 `DefTruth` 且 `PR_REVIEW_BOT_LOGIN=DefTruth`，gate 会把所有触发当成 bot 自身评论跳过（完全不可用）；若 token 身份与 `PR_REVIEW_BOT_LOGIN` 不一致，去重、自身评论过滤与 finalize 的结果评论检查会静默失效。
- 用 `github.token`（`GITHUB_TOKEN`）推送/开 PR 虽可运行，但 GitHub 不会用其产生的 PR 触发后续 workflow（CI 不会自动跑），长期应使用 PAT/App token。
- token 不放入 workflow 的 step `env:`：沿用 review bot 的 `persist-credentials: true` + `http.https://github.com/.extraheader` 进程内解码方式；任务仓库的 git credential helper 从 `GH_TOKEN` 环境变量读取，不落盘 token 值。

## 5. 安全边界

- 触发者与 issue 作者双重锁定 `DefTruth`（且为仓库 admin）；名单不可通过变量扩展。
- issue 正文与触发评论后的补充文字按 untrusted 数据注入 prompt 的 fenced 区块；issue 讨论只纳入 `DefTruth` 的评论（第三方评论与 bot 自身历史评论被过滤），降低第三方评论注入面；prompt 禁止覆盖规则、跳过校验或泄露凭据/本地路径；模糊/无任务要求直接拒绝且不改代码。
- agent 只在隔离工作仓库与 `bot/issue-<N>` 分支上改动，禁止 push 到 main 或其它分支、禁止 force-push；PR 一律先以 draft 提交，由 maintainer 审核后再合并。
- 公开输出（issue 结果评论、`agent-summary.md`、job 日志）经 `redact` 脱敏，并对结果评论扫描 runner 本地路径给出 warning。
- 残余风险：agent 以 runner 用户运行，可读取该用户可见文件（包括 `$HOME/.codebuddy` 登录态）；请使用专用机器/账号并收紧权限，不要在 runner 放置无关秘密。

## 6. 排障

| 现象 | 排查 |
|---|---|
| 评论后无任何反应 | workflow 是否已合入 main；评论者/issue 作者是否都是 `DefTruth`；issue 是否 OPEN 普通 issue；命令是否在行首 |
| UI 点 Re-run failed jobs 后仍无结果 | 正常情况下 `GITHUB_RUN_ATTEMPT>1` 会绕过去重（不重复贴 ack，直接重跑）；若失败先看 gate 日志里的 skip 原因 |
| 一直 queued | runner 是否在线且四个标签齐全；同 issue 是否已有任务在跑 |
| `codebuddy is not logged in` | 在 runner 上交互执行 `codebuddy` → `/login` |
| Checkout 报 `Could not resolve host: ghfast.top` 或无法拉取脚本 | runner 用户 `~/.gitconfig` 的 `insteadOf` URL 重写命中了不可用镜像；workflow 已用 `GIT_CONFIG_GLOBAL` 隔离，确认运行的是最新 main 版本 workflow |
| 结果评论为 rejected | 这是预期行为：issue 未给出清晰可执行的任务；按评论里的 `Rejection reason` 补全 issue 后重新评论 `/cache-dit-bot` |
| completed 但 job 失败 | 检查 PR 是否已创建且仍为 draft、base 是否为默认分支、PR 正文是否含 `#<issue>` 引用、分支是否有新 commit（脚本都会校验） |
| preflight 报 workspace rules not found | runner 上默认路径没有 `CODEBUDDY.md`；通过 `.env` 设置 `CODEBUDDY_RULES_PATH` 或补齐工作区规则文件 |
| 结果评论/日志出现本地路径 warning | 清理 agent summary 中的绝对路径后重跑；检查 `redact` 环境变量是否完整 |
