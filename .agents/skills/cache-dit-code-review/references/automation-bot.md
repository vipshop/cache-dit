# 给仓库接入评论触发的自动化 review bot

本文件是「把人工审查流程变成 PR 评论可触发的自动化 bot」的模板。cache-dit 的现成实现可以直接当参考；换仓库时替换仓库名、runner 标签、命令前缀与 skill 名即可。

## 1. 什么时候值得做

- 审查需要几十 GB 显存和真实模型，放不进 GitHub 托管 runner。
- 只有少数维护者能触发；**触发即视为授权**该 PR（含 fork PR）在自托管机器上执行代码。
- 需要机器可读的结论（verdict），而不只是聊天式评论。

## 2. 组件清单

| 组件 | 位置 | 职责 |
|---|---|---|
| workflow | `.github/workflows/<name>-bot.yml` | 事件、权限、并发、闸门与执行编排 |
| 闸门脚本 | `.github/scripts/<name>/gate.sh` | 解析命令、鉴权、去重、受理回复；**不执行 PR 代码** |
| 执行脚本 | `.github/scripts/<name>/run-review.sh` | 准备隔离工作区、装载 skill、调 headless CLI、校验发布 |
| 指令模板 | `<name>/prompt.md` | 无人值守指令 + untrusted 区块占位符 |
| 结论契约 | `<name>/verdict-schema.json` | 机器可读的 `verdict` / `head_sha` / `published` |
| reviewer 定义 | `<name>/agents.json` | 通过 `--agents` 内联注入的只读 reviewer |
| 审查 skill | `.agents/skills/<skill>/` | 人类与 bot 共用的审查流程 |
| 运维手册 | `.github/<NAME>-BOT.md` | runner 注册、登录、变量、排障 |

## 3. 触发与闸门

| 条件 | 行为 |
|---|---|
| 命令不在行首，或位于 fenced code block 内 | 忽略 |
| 评论者是 bot 自身 | 忽略（workflow 层 `user.type != 'Bot'`） |
| 评论者不在名单，或不是仓库 `admin` | 忽略，job 日志写明原因 |
| PR 已关闭或 draft | 忽略 |
| PR 来自 fork | 允许，但只有名单内管理员触发时才执行；日志标注 fork |
| 该 head 已有结论 review | 回复既有链接并跳过 |
| 其余 | 回复受理评论，排队执行 |

安全模型是「名单内管理员触发即授权」：fork PR 同样可以跑，因为外部代码只在管理员主动发起时执行。信任锚点因此落在触发者身上——名单必须只包含仓库 admin，且 runner 要按不可信环境对待（见 §8）。把 fork PR 全部拒掉会让大量外部贡献的 PR 用不了自动审查，得不偿失。

## 4. workflow 骨架

```yaml
on:
  issue_comment: { types: [created] }
  pull_request_review_comment: { types: [created] }
  workflow_dispatch: { inputs: { pr: { required: true } } }

permissions: { contents: read, issues: write, pull-requests: write }

jobs:
  gate:
    runs-on: ubuntu-latest
    outputs: { run, pr, sha, actor, instruction }
    steps: [checkout trusted scripts, bash gate.sh]
  review:
    needs: gate
    if: needs.gate.outputs.run == 'true'
    runs-on: [self-hosted, linux, x64, <label>]
    concurrency: { group: "pr-review-${{ needs.gate.outputs.pr }}", cancel-in-progress: false }
    steps: [checkout trusted scripts, preflight, run, finalize (if: always())]
```

要点：

- gate 与 review 拆 job：鉴权用免费 runner，并发只挂 review，否则第二次触发要等上轮 GPU 任务跑完才出受理回复。
- job 级 `concurrency` 支持 `needs` 输出，用它按 PR 串行。
- 所有 `${{ }}` 只能进 `env:`，不能直接插进 `run:`。
- `issue_comment` 与 `pull_request_review_comment` 的 payload 不同（后者没有 `event.issue`），两处都要归一化取 PR 号。

## 5. runner 侧

- `runs-on` 的标签要能同时命中；自定义标签用 `--labels` 追加，`self-hosted` / `linux` / `x64` 自动带。
- 容器没有 systemd 时：`RUNNER_ALLOW_RUNASROOT=1` 启动，`tmux new -d -s <name>` 常驻；停进程用 `pkill -x Runner.Listener`（`-f` 会匹配到自己的命令行）。
- headless CLI 的登录态在 `$HOME/.codebuddy`。以 root 跑可复用已登录凭据，但 job 也能读到它，长期应换专用账号。
- 机器级参数（模型根、conda baseline、卡位、本地 mirror）放 **runner 的 `.env` 文件**，不要写进 workflow 的 `env:`——GitHub 会把 workflow env 逐行打印进公开日志，内部路径会泄漏。脚本自身也不要 echo 绝对路径。
- 模型权重这类重资产**只按路径引用**（`HF_MODELS` 直连已有目录），不复制进 runner 工作目录；runner 与权重同机时更不该拷贝。

## 6. headless 调用契约

```bash
codebuddy -p "$(cat prompt.md)" -y --model "$MODEL" --effort max \
  --output-format json --json-schema verdict-schema.json \
  --agents "$(cat agents.json)" --max-turns 1000 --no-session-persistence
```

- 输出是**事件数组**，取末条 `type == "result"` 的 `structured_output`；`codebuddy` 会把 schema 对象包一层 `{"data": {...}}`，解析时要同时兼容平铺与 `data` 两种形态。
- skill 只从 `~/.codebuddy/skills` 或 cwd 的 `.codebuddy/skills` 注册，先把 checkout 里的 skill 软链过去。
- 磁盘上的 project agent 不会注册，必须用 `--agents` 内联；软链已存在时不要 `ln -sfn` 直接盖真实目录（会在目录内建嵌套链接），先判断再替换并清理失效链接。
- `-y` 不可省，否则工具调用会被拒；`--effort max` 用于长链推理审查。
- head 在 review 期间移动时，agent 返回结构化 no-op（`verdict=COMMENT`、`published=false`、`head_sha` 为队列 SHA）；脚本以 `gh api` 查到的队列 head 是否还存在 review 为准：确实移动则标记 `skipped` 而不是失败，否则仍按失败处理。API 调用失败要单独报错，不要与“空结果”混为一谈。

## 7. 发布与幂等

- bot 不发布 `APPROVE`：所有 review 正文第一行固定为 `🤖[cache-dit-bot]: Thanks for your contribution! Here are the review comments for this PR.`（感谢贡献并说明以下是本次 review 意见），空一行后写正文；可通过结论用 `COMMENT` + header 行后第一条内容行 `Verdict: APPROVE — recommendation only; a maintainer decides the actual approval`；schema 的 `verdict` 只允许 `REQUEST_CHANGES` / `COMMENT`，脚本对其它值判失败。
- 失败或未完成走 **issue comment**（带 `<!-- <name>: incomplete -->`），不写 review，避免毒化「已审」判定。
- 去重键是 `(bot login, head SHA)`；gate 与执行脚本用同一口径：`APPROVED` / `CHANGES_REQUESTED`，或 `COMMENTED` 且正文含 `## Validation`。`BOT_LOGIN` 必须同时传给 gate 与执行/收尾步骤，否则自定义发布身份会被脚本当成「找不到 review」。
- 发布后核对 review 的 `commit_id` 等于被验证 SHA；head 已移动就停止并说明，不为未授权的 head 出结论。
- 发布身份决定头像与 review 归属：`GITHUB_TOKEN` 的 `github-actions[bot]` 头像**不可改**；要自定义头像就用 GitHub App 或独立账号的 token（存 `PR_REVIEW_TOKEN`），并把 `BOT_LOGIN` 换成对应登录名。workflow 未设置该 secret 时回落 `GITHUB_TOKEN`。

## 8. 安全边界

| 面 | 做法 |
|---|---|
| token | workflow 不把 `GH_TOKEN` 放进 step 的 `env:`（GitHub 会把 step env 逐行打印，出现 `GH_TOKEN: ***`）；用 checkout 的 `persist-credentials: true` 持久化凭证，脚本在进程内从 git config 解码并 export，不写进 argv 或 git remote（匿名 clone），输出前脱敏 |
| 执行面 | fork PR 允许但仅在名单内 admin 触发时执行；PR 代码只在隔离目录跑；带 token 的 checkout 只放默认分支脚本 |
| 触发面 | 名单登录名 **且** 仓库 `admin`；`vars` 只能追加名字，不能绕过 admin |
| 日志 | 摘要打进 job 日志（`::group::`）；评论与日志都不得出现 runner 本地绝对路径或 env 取值。脚本统一脱敏 token、`HOME`/workspace/`WORK`/`REVIEW_ROOT`/`HF_MODELS`/`MIRROR_REPO` 路径以及 `SOURCE_ENV` 名称（`agent-summary.md` 也会进公开日志，不能只靠 prompt 约束）；发布 review 后扫描正文，命中本地路径或环境值给 warning。少用额外 `uses:`——runner 下载 action 直连 `codeload.github.com`，很容易 100 秒超时 |
| 重资产 | 模型权重只按路径引用，不复制进工作目录；临时 env 与源码树在收尾时删除 |
| 输入 | 评论正文经 `env` 传入、进 prompt 的 untrusted 区块，禁止扩大权限或跳过验证 |

## 9. 已知坑（实测）

1. 仓库常忽略 `*.json`：新增 schema / agents 需加 `!<dir>/*.json` 例外。
2. `gh api --paginate` 的 `--jq` **按页**执行，`[ ... ] | last` 只看最后一页；用 `.[] | select(...) | .url` 再 `tail -1`。
3. `git clone --shared` 出来的树没有 `refs/pull/*`：先在 base clone 里 `fetch origin +refs/pull/N/head:...`，再拷进 head 树。
4. agent 与脚本写同一个 `summary.md` 会互相覆盖：拆成 `agent-summary.md` 与 `job-status.md`。
5. `CUDA_VISIBLE_DEVICES` 为空时按「无 GPU」处理并写 `Not covered`；无人值守不能追问。
6. 同一并发组只保留 1 running + 1 pending，第三次触发会替换排队中的那次。
7. `issue_comment` 类 workflow 只在**默认分支**版本生效：先合 main 才能触发，PR 内改 workflow 不会被自己触发。
8. checkout 大仓库时 `git` 协议可能只有几十 KB/s（实测 `ghfast`：tarball 2.7 MB/s，git 协议约 80 KB/s），全量工作树会卡十几分钟。用 `filter: blob:none` + `sparse-checkout` 只取 `.github/scripts` 与 `.agents/skills`，实测 3 秒、480 KB；runner 侧 clone 也加 `--filter=blob:none`。
9. base 仓库首次 clone 仍是几百 MB 级（`blob:none` 只省 blob，commit/tree 图本身很大）。若 runner 与开发机同机，在 runner 的 `.env` 里把 `MIRROR_REPO` 指向已有的完整仓库，脚本会用 `git clone --shared` 硬链接对象，秒级完成；否则首次会跑十几分钟。
10. 单次 review 会留下几十 GB（env clone、head/base 树、构建产物），必须自动回收：job 收尾删 `head/`、`base/`、`outputs/` 与临时 env；开跑前回收 3 天前的旧目录与 `cache-dit-pr-*`；磁盘低于阈值时清空全部 review 目录与 base clone。只保留日志与 review body。
11. 不要把 `GH_TOKEN` 放进 workflow 的 step `env:`：GitHub 会把 step env 逐行打印（值显示 `***`，变量名仍出现）。改为 checkout `persist-credentials: true` + `token: secrets.PR_REVIEW_TOKEN || github.token`，脚本在进程内从 `http.https://github.com/.extraheader` 解码并 export；checkout post step 会在 job 结束清理。

## 10. 上线顺序

1. 合入 workflow、脚本与 skill（commit / PR 用英文）。
2. 注册 runner，确认 GitHub 侧 `online`。
3. 在 runner 的 `.env` 配 `MODEL`、`CUDA_VISIBLE_DEVICES`、`HF_MODELS`、`SOURCE_ENV`（可选 `MIRROR_REPO`）；仓库 `vars` 只配 `PR_REVIEW_ALLOWED_USERS` / `PR_REVIEW_BOT_LOGIN`。
4. 用 `workflow_dispatch` 挑**非 draft、体量小**的 PR 做首次验证；fork PR 也可以，日志会标注 `comes from a fork`。
5. 观察三处：gate 的受理评论、review job 的 preflight 指纹、最终 review 的 verdict。
6. 验证后清理 PR 上的受理评论。

## 11. 迁移到其他仓库要改什么

- 仓库名（`gh ... --repo` 与脚本默认值）。
- runner 标签与 `runs-on`。
- 触发命令前缀（gate 脚本里的正则）。
- skill 名与审查路径（ROUTE FIRST 表）。
- 模型名与卡位变量。

## 12. 以后要把 GPU CI 也放到这台 runner（思路存档，未实施）

当前 workflow 全部是 `ubuntu-latest`，没有真正跑 GPU 的 CI。要补的是**新建 GPU CI**，不是迁移现有 job。

### 12.1 不值得迁的

lint、docs、build、CPU 单测：托管 runner 免费、干净、可并行。搬过来只会和 review 抢同一台机器，还要自己维护环境。

### 12.2 值得做的

独立 workflow + 独立 runner 实例 + 独立标签，与 review 完全隔开：

```yaml
name: GPU Tests
on:
  pull_request:
    types: [labeled]
  workflow_dispatch:

jobs:
  gpu:
    if: github.event.label.name == 'run-gpu-ci' || github.event_name == 'workflow_dispatch'
    runs-on: [self-hosted, linux, x64, <gpu-ci-label>]
    timeout-minutes: 120
    concurrency:
      group: gpu-ci-${{ github.event.pull_request.number || github.run_id }}
      cancel-in-progress: true
```

四条硬约束：

1. **用 label 审批触发**，不要 `pull_request: [opened, synchronize]` 自动跑。public 仓库上自动触发等于任何 fork PR 都能在自托管机器执行代码；label 需要 triage 以上权限，是天然的人工闸门。
2. **独立 runner 实例**：同一目录不能再起第二个 runner，另开目录注册成第二个标签，在它的 `.env` 里固定 `CUDA_VISIBLE_DEVICES`，与 review 的卡位不重叠，避免 `nvidia-smi` 看到邻居而等待。
3. **并发按 PR** 且 `cancel-in-progress: true`：push 新提交时放弃旧 job，别占着卡跑过期代码。
4. **清理**：job 只在 `_work` 里工作，结束时删临时 env、`build/`、`dist/`；CUDA 构建产物几十 GB，容器磁盘很快见底。

### 12.3 上线顺序

1. 注册第二个 runner（新标签、独立卡位），确认 `online`。
2. 先加一个 10 分钟内跑完的单卡冒烟用例，验证调度、卡位与清理。
3. 稳定后再加矩阵（bf16/fp8、TP2、cache 命中）。

### 12.4 风险

- 这台机器通常同时是开发机：CI job 能读到 `$HOME/.codebuddy` 登录态、内部权重目录与 conda env。只跑经 label 批准的任务，并考虑专用账号或一次性 runner。
- review 与 CI 共用 CPU/内存/磁盘，各自设 timeout 与清理，避免互相拖慢。
