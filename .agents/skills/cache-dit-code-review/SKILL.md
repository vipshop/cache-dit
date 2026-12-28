---
name: cache-dit-code-review
description: >-
  This skill should be used when reviewing cache-dit pull requests end to end without editing tracked code: select an explicitly requested PR or enumerate open PRs and ask which ones to review, inspect diffs with specialized Code-Review agents, build an isolated conda environment in a review workspace outside any git worktree, run risk-based CPU/GPU and real-model A/B validation with default-path regression checks, then submit an English GitHub review (APPROVE, REQUEST_CHANGES, or COMMENT). Covers code review, local verification, DTensor/default-path compatibility, docs-only mkdocs checks, open PR selection, publishing review conclusions, and wiring a comment-triggered review bot. 触发词：cache-dit PR review、代码审查、Request changes、Approve、Comment、默认路径回归、DTensor、本地模型验证、PR review env、open PRs、docs-only、review bot 接入、自动化审查机器人。
argument-hint: '可选：PR 编号或 URL、验证范围、模型和卡位；不指定 PR 时先列 open PRs 并询问用户选择或 all。'
user-invocable: true
---

# Cache-DiT PR Code Review

把一次 PR 审查完成到 **代码证据、基线对照、默认路径防回归、分层本地验证、GitHub review 发布**，而不是只读 diff 或只贴测试结果。主 Agent 负责流程与验证；`Code-Review` agent 只是被派发的只读静态 reviewer，二者不要混用。

## 0. 硬约束

1. **不改 tracked 代码或测试**：不修复、不提交、不 push、不改 workflow。允许在隔离目录产生 `build/`、`dist/`、`*.egg-info`、`_C_ops*.so`、`_version.py`、日志和生成资产。不要用会自动改写文件的 `pre-commit run`；lint 用只读模式。
2. **基线必须干净**：base 来自明确 commit，不得复制带未提交改动的主工作区当基线。base 与 PR 分别运行自己树里的代码和测试。
3. **证据分级**：已复现问题写 finding；仅有疑点写“未验证/待确认”，不得凑数。声明的设计变更若破坏默认兼容契约，按兼容回归表述，不伪装成“与 PR 描述不符”。
4. **默认路径单独验收**：无新增 flag 的 CLI/API/YAML、运行时类型、状态生命周期和数值行为都要检查。PSNR/SSIM 不能替代后端类型、placement、实际 kernel、量化层数或 cache 命中证据。
5. **验证按风险分级**：docs-only 不跑 GPU；纯 CPU 改动不强求真实模型；distributed/quantization/kernel/e2e 改动必须做相应 GPU 数值验证。skip 不算 pass，环境失败不算代码回归。
6. **GPU 由调用方授权**：只使用 `CUDA_VISIBLE_DEVICES` 显式给出的卡，不自行选择、扩大或改用其他卡。目标卡存在其他计算进程时等待空闲，不 kill、不抢占；开跑前记录 `nvidia-smi` 与 `CUDA_VISIBLE_DEVICES`。卡位为空时按“没有可用 GPU”处理并写进 `Not covered`；无人值守场景不得提问，交互场景可以问用户要卡位。
7. **最后必须发布 GitHub review**：明确回归用 `REQUEST_CHANGES`；覆盖不足或待作者答复用 `COMMENT`；结论是通过时仍发 `COMMENT`，正文第一行固定为 `🤖[cache-dit-bot]: Thanks for your contribution! Here are the review comments for this PR.`（感谢贡献并说明以下是本次 review 意见），通过结论在 header 行后的第一条内容行写 `Verdict: APPROVE — recommendation only; a maintainer decides the actual approval`。**不发布 `APPROVE` event**：批准由 maintainer 本人决定。公开 review 一律英文；交互场景给用户的总结用中文，无人值守场景把摘要写进 `$WORK/agent-summary.md`。self-authored PR 与 CI token 的 event 限制按 `references/review-publish.md` 处理，不得声称 event 已成功。
8. **临时 env 发布后清理**：只删除本次创建且通过名称护栏的临时 env；可选择常驻 env 复用。工作目录、日志、review body 和生成资产默认保留，是否删除由调用方决定；无人值守流程把清理放进任务收尾步骤。

## ROUTE FIRST

| 任务 | 读取 |
|---|---|
| 建工作区、独立 conda env、构建扩展、导入自证、GPU 与清理 | `references/environment.md` |
| 风险分级、A/A 噪声地板、默认路径、模型和数值矩阵 | `references/validation.md` |
| verdict、英文 review 模板、幂等发布、self-authored PR | `references/review-publish.md` |
| 只读静态 reviewer 的输入输出规范 | `--agents` 注入的 `Code-Review` 定义，见 `.github/scripts/pr-review/agents.json` |
| 给仓库接入评论触发的自动化 review bot（触发/闸门/runner/上线顺序） | `references/automation-bot.md` |
| 停用/迁移自托管 runner、在新环境重建 PR review bot 与 issue task bot | `references/runner-migration.md` |

## 1. 选择并锁定 PR

仓库用 `$CACHE_DIT_REPO` 表示，默认 `vipshop/cache-dit`；改动前先 `echo` 一次，确保所有证据都绑定同一仓库。

### 用户指定了 PR

提取编号、仓库和 URL，记录 `headRefOid`、目标分支、author、mergeable、checks 与变更文件。后续所有证据都绑定该 head SHA；发布前重新查询，head 变化则旧证据作废。交互场景补审新 head；无人值守流程停止并把原因写进收尾摘要，不为未授权的 head 发布 review。

```bash
gh pr view <N> --repo "${CACHE_DIT_REPO:-vipshop/cache-dit}" \
  --json number,title,url,author,headRefOid,baseRefName,baseRefOid,isCrossRepository,mergeable,mergeStateStatus,statusCheckRollup,reviewDecision,isDraft,files,commits,reviews
```

### 用户未指定 PR

先列 open PRs，展示编号、标题、作者、更新时间和 URL，再用交互工具询问要审哪一个、哪几个或 `all`，不得擅自默认全部。运行环境不提供交互能力时（无人值守、CI、`--print` 单次执行），**禁止猜测**：没有显式指定的 PR 就以失败退出，并在输出里说明需要指定编号。

```bash
gh pr list --repo "${CACHE_DIT_REPO:-vipshop/cache-dit}" --state open --limit 50 \
  --json number,title,author,headRefOid,updatedAt,url,reviewDecision,isDraft
```

若结果为空，直接说明当前没有 open PR 并**停止 code review 任务**：不创建 worktree/env、不运行验证、不发布 review，也不自动改审 merged/closed PR。

候选不能只看“是否从未 review”。逐个读取 `headRefOid` 与 `reviews`，将以下 open PR 都列入候选：

- 尚未由当前 reviewer 审查的 PR；
- **已审查但尚未 merge，且最近一次 review 之后出现新 head SHA / 新提交的 PR**，标记为 `updated since last review`；
- head 未变但用户明确要求复审，或已有新验证证据的 PR。

之前 review 的 `APPROVE` / `REQUEST_CHANGES` 只覆盖当时的 commit，不能覆盖后续 head。head 未变且没有新证据时可返回原 review 链接；`all` 默认指当前候选列表全部，若用户明确说全部 open PRs，则包含未更新的已审 PR。

选择 `all` 时按 PR 逐个完成“审查 → 验证 → 发布”，不要把多个 PR 混成一份 review 或一组 A/B 环境。

## 2. 按变更面加载关联 skills

只加载命中项；领域语义以下游 skill 为准，本 skill 只产出审查结论，不顺手修改其他 skills 或文档。

| 变更路径/内容 | 需要加载或阅读的 skill |
|---|---|
| `docs/**`、`*.md`、站点配置 | `cache-dit-generate-cli`（涉及命令时）+ 文档所述领域 skill；docs-only 不跑 GPU |
| `src/cache_dit/caching/**` | `cache-dit-cache-integration`；涉及 CLI 时加 `cache-dit-generate-cli` |
| `src/cache_dit/attention/**` | `cache-dit-attention`；有 kernel 时加 `cache-dit-custom-kernel` |
| `src/cache_dit/distributed/**` | `cache-dit-distributed`；验证命令加 `cache-dit-generate-cli`，量化组合加 `cache-dit-quantization` |
| `src/cache_dit/quantization/**`、convert/checkpoint | `cache-dit-quantization` + `cache-dit-generate-cli` |
| `csrc/**`、`src/cache_dit/kernels/**` | `cache-dit-custom-kernel`；性能/trace 加 `cache-dit-profiler`；按实现再加 `cuda-cpp-kernel` / `triton-kernel` / `cute-dsl-kernel` / `cuda-auto-tune` |
| `src/cache_dit/cli/**`、generate/serve/convert | `cache-dit-generate-cli` |
| `src/cache_dit/models/**`、新模型/变体 | `cache-dit-model-integration` + `cache-dit-generate-cli` |
| `src/cache_dit/comfyui/**` | `cache-dit-comfyui` |
| 公共 API、注册表、下游调用面 | `cache-dit-downstream-compat` |
| `.github/workflows/**`、CI-only | `cache-dit-ci-workflows` |
| `bench/**`、profile/trace/性能验收 | `cache-dit-profiler` |
| 发布、wheel、索引、release | `cache-dit-build-release` |

若 `cache-dit-profiler` 未注册到工作区，直接阅读 `$BASE_REPO/.agents/skills/cache-dit-profiler/SKILL.md`；该路径不存在时在 `$REVIEW_ROOT` 与当前 checkout 内搜索同名 skill，仍找不到就写进 `Not covered`。不要因加载失败而跳过性能审查，也不要擅自创建额外软链。

## 3. 执行闭环

1. 按 `references/environment.md` 建立 `$REVIEW_ROOT/pr-<n>/` 下的 head/base、独立 env 和环境指纹。
2. 获取完整 diff，拆出原子需求与默认行为契约。用 `git merge-tree --write-tree` 检查与目标分支的真实合并结果；不得仅凭 base 落后就声称会删除 main 修复。
3. 按模块边界派 **1–4 个 `Code-Review` agent** 并行只读审查，输入包含 head SHA、完整文件清单、plan/需求和预期验证矩阵。派发名必须逐字为 `Code-Review`；禁止 reviewer 编辑或运行构建/测试。
4. 主 Agent 逐条复核 agent findings，阅读完整函数与调用链。按 `references/validation.md` 先跑 base A/A，再跑 base vs PR；环境或 import 指纹不一致时立即停止。
5. 汇总 pass、fail、expected rejection、skip、not covered。按 `references/review-publish.md` 写英文 review 并提交到对应 PR，返回实际 review URL。
6. 发布成功后清理本次临时 env；常驻 env 则保留。最后核对 head/base 的 tracked diff 均为空，并输出中文报告（交互）或写入 `$WORK/agent-summary.md`（无人值守）。

## 4. Finding 与 verdict 标准

每条 finding 至少包含：优先级（`🔴 Severe` / `🟡 Medium` / `🟢 Suggestion`，与 `Code-Review` agent 同一口径，定义见 `references/review-publish.md`）、`file:line`、触发配置、实际行为、预期行为、用户影响、最小修改要求、复现证据。findings 按 🔴 → 🟡 → 🟢 排序，`file:line` 必须写到具体行号或行区间；优先给最小复现和 base 对照，不只引用作者自述或 agent 推断。

| 结论 | 使用条件 |
|---|---|
| `REQUEST_CHANGES` | 有明确回归：默认路径被改变、可复现错误结果/崩溃/挂死/静默错路、旧 API/checkpoint 无迁移地失效、承诺验证被悄悄降级 |
| `COMMENT` | 非阻塞建议、数值口径需说明、覆盖不全、环境无法判定或需要作者回答；不能写成隐性通过 |
| `APPROVE`（只作建议，不发布该 event） | 静态审查和所需验证均通过，默认路径无回归，语义相关的 `Not covered` 为空或用户明确接受剩余风险；以 `COMMENT` 发布建议，批准 event 留给 maintainer |

阻塞项必须有可执行证据；没有证据的“可能有风险”不得用来 request changes。反过来，只要已有明确回归，即使其他矩阵全绿也必须 request changes。self-authored PR 或 CI token 若被 GitHub 拒绝 verdict event，必须按 reference 规则降级为带显式 verdict 的 `COMMENT`，或请另一位 maintainer 发布，不得声称 event 已成功。

## 5. 最终交付

交互场景的中文报告包含：PR 与 head SHA、审查范围、findings、验证矩阵、默认路径结论、`Coverage` / `Not covered`、CI 状态、GitHub review URL、临时 env 清理状态、日志和生成资产位置，以及 tracked diff 为空的确认。无人值守场景把同样字段写进 `$WORK/agent-summary.md` 与结构化输出，不要尝试提问。
