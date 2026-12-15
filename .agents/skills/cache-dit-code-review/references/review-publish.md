# Review 结论与发布

## 1. Verdict 映射

| GitHub event | 使用条件 |
|---|---|
| `REQUEST_CHANGES` | 存在明确回归或阻塞问题；每个阻塞项有 `file:line`、复现证据、expected/actual 和最小修改要求 |
| `COMMENT` | 非阻塞建议、覆盖不足、数值口径待说明、环境无法判定或需要作者答复；不是隐性通过 |
| `APPROVE`（只作建议，不发布该 event） | 静态审查与所需验证均通过，默认路径无回归，语义相关的 `Not covered` 为空或用户明确接受；无人值守场景以 `COMMENT` 表达建议，批准 event 留给 maintainer |

用户说 approved/request changes/comments 时分别映射到 `APPROVE` / `REQUEST_CHANGES` / `COMMENT`。只要有明确回归，即使其他测试全绿也必须 `REQUEST_CHANGES`。

docs-only 不要求的 GPU、与 PR 语义无关的模型/路径属于“预期不覆盖”，不阻塞 `APPROVE`。只有“本 PR 语义相关但未验到”才需要用户接受剩余风险或改用 `COMMENT`。

## 2. 发布前检查

1. 重新读取 PR head、状态和作者；head 与验证 SHA 不同则停止并补审，不能把旧 head 的 review 发到新 head。发布后立刻核对新 review 的 `commit_id` 等于被验证的 SHA；不等则说明 review 基于旧 head，追加说明并把新 head 列为待审，不得当作已覆盖。
2. 检查自己是否已对同一 head 提交过结论，避免重复 review。**已 review 但未 merge 的 PR 若出现新 head / 新提交，必须作为更新后的候选重新审查和验证，并按需发布新 review**；只有 head 未变且没有新证据时，才返回原链接或在用户明确要求复审时追加评论。
3. 完成英文 review body、验证矩阵和 `Coverage` / `Not covered`。公开正文只写公开项目与模型，不包含内部库名、内部管线名、runner 本地绝对路径、conda env 名，或 `HF_MODELS` / `SOURCE_ENV` / `MIRROR_REPO` / `REVIEW_ROOT` / `WORK` 的取值；基线环境用通用描述（如 "the baseline conda env"）。模型是否公开不确定时写能力描述（如 `an image DiT with PDD`），完整名称只放给用户的中文报告。无人值守场景 `$WORK/agent-summary.md` 会打印进公开 job 日志，同样遵守这些脱敏限制。
4. 临时 env 清理可以在发布后执行，但 verdict 必须先由完整证据决定，不能为了收尾而省略必要验证。

```bash
gh pr view <N> --repo "${CACHE_DIT_REPO:-vipshop/cache-dit}" \
  --json headRefOid,state,author,reviews,mergeable,mergeStateStatus,statusCheckRollup,reviewDecision,isDraft
```

## 3. 英文 review body 模板

Findings 与 `Code-Review` agent 使用同一套优先级，按 🔴 → 🟡 → 🟢 排序，每条都落到被审 head 的 `file:line`：

| Priority | 含义 |
|---|---|
| `🔴 Severe` | 阻塞：错误结果、崩溃/挂死、静默失效、默认路径契约破坏，或承诺的验证被悄悄降级 |
| `🟡 Medium` | 逻辑可疑、明显测试缺口、规范违反，合入前应修复 |
| `🟢 Suggestion` | 可选改进，不阻塞 |

```markdown
🤖[cache-dit-bot]: Thanks for your contribution! Here are the review comments for this PR.

I reviewed <head SHA> and ran targeted local validation.

## Findings

| # | Priority | Location | Category | Finding | Requested change |
|---|----------|----------|----------|---------|------------------|
| 1 | 🔴 Severe | [`src/foo.py:123-130`](<permanent link to this head>) | Correctness | <one-line defect> | <minimal fix> |
| 2 | 🟡 Medium | [`src/foo.py:88`](<permanent link to this head>) | Test gap | <...> | <...> |
| 3 | 🟢 Suggestion | [`tests/test_foo.py:45`](<permanent link to this head>) | Convention | <...> | <...> |

### 1. 🔴 Severe — <Blocking title>

`src/foo.py:123-130` ([link](<permanent link to this head>))

<Trigger, actual behavior, expected behavior, and user impact.>

<Minimal reproduction or output: command and expected/actual.>

Please <minimal requested change> and add <specific regression test>.

## Validation

- Environment: <python / torch / GPU / PR worktree fingerprint>
- CPU/Gloo: <pass counts>
- GPU tiny: <pass/skip counts>
- Real models: <public model names or capability descriptions, with exact configurations>
- Default path: <runtime type and behavior checks>

## Coverage

- <covered paths and numerical results>

## Not covered

- <semantic-relevant skips, unavailable models, environment limits, or "None">

## Notes

<non-blocking numerical semantics, CI status, and any follow-up questions>
```

- 表格列出全部 findings，行序严格按优先级（🔴 → 🟡 → 🟢），同级按文件与行号排序；没有 finding 时写 `No findings.`。
- `Priority` 只能取 `🔴 Severe`、`🟡 Medium`、`🟢 Suggestion`；`Location` 必须写出 `path:line` 或 `path:start-end`，并附指向被审 head 的永久链接，只给文件名或只给链接都不算。
- 每个 🔴/🟡 finding 在表后用 `### <n>. <Priority> — <title>` 展开触发条件、actual/expected、用户影响、证据和最小修改要求，编号与优先级必须和表格对应。
- 不要只给本地临时路径；若问题已在讨论中解释，更新 finding，不重复堆叠同一根因。
- 所有 review 正文第一行固定为 `🤖[cache-dit-bot]: Thanks for your contribution! Here are the review comments for this PR.`（感谢贡献并说明以下是本次 review 意见），空一行后再写正文；通过结论时在 header 行后的第一条内容行写 `Verdict: APPROVE — recommendation only; a maintainer decides the actual approval`。

## 4. 提交到 PR

```bash
gh pr review <N> --repo "${CACHE_DIT_REPO:-vipshop/cache-dit}" --request-changes --body-file "$WORK/review.md"
# 或
gh pr review <N> --repo "${CACHE_DIT_REPO:-vipshop/cache-dit}" --comment --body-file "$WORK/review.md"
```

不要用 `--approve`：批准 event 由 maintainer 本人决定，无人值守流程不发布 `APPROVE`。结论是通过时发 `COMMENT`，header 行后的第一条内容行写 `Verdict: APPROVE — recommendation only; a maintainer decides the actual approval`。

保存工具返回的 review URL。不要只运行 `gh pr comment`，因为那不是带 verdict 的 pull request review。

### Self-authored PR

GitHub 不允许作者对自己的 PR 提交 `APPROVE` 或 `REQUEST_CHANGES`，两者都可能返回 422。若 `author.login` 与当前 `gh api user --jq .login` 相同，不得把发布失败当成已发布：

| 实际结论 | 发布方式 |
|---|---|
| 通过 | 用 `--comment`，header 行后的第一条内容行写 `Verdict: APPROVE — recommendation only; a maintainer decides the actual approval` |
| 明确回归 | 用 `--request-changes`；若被拒绝则用 `--comment`，header 行后的第一条内容行写 `Verdict: REQUEST CHANGES — blocking (event not available)`，并完整列出 blocking findings |
| 非阻塞/待答复 | 正常 `--comment` |

中文报告必须说明 event 降级及原因。批准 event 一律由 maintainer 本人发布，不要伪造第二个账号或重复尝试 422。

### CI token

`github-actions[bot]` 的 `APPROVE` 还受仓库设置 `Allow GitHub Actions to create and approve pull requests` 控制，且即使放开也不代表人工审批。因此无人值守流程**不发布 `APPROVE`**：

- 通过结论用 `--comment`，header 行后的第一条内容行写 `Verdict: APPROVE — recommendation only; a maintainer decides the actual approval`；
- `APPROVE` event 由 maintainer 在看到 review 后自行发布，收尾报告里说明这一点，不得声称 bot 已批准。

`REQUEST_CHANGES` 由 bot 发出后作者无法自行 dismiss，会长期卡住 merge gate；只有确实存在阻塞项时才用，非阻塞结论一律 `COMMENT`。

## 5. 收尾报告

交互场景向用户报告，无人值守场景把同样字段写进 `$WORK/agent-summary.md` 与结构化输出：review URL 和 event、head SHA、findings 数量与摘要、关键验证结果、默认路径结论、`Not covered`、CI 状态、临时 env 是否已清理，以及日志/资产位置。明确 tracked diff 为空；若发布失败，保留 review body 并报告具体 API 错误，不得声称已经发布。
