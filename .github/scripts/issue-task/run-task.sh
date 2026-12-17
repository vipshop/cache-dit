#!/usr/bin/env bash
# Runner-side driver for the issue task bot.
#
#   run-task.sh --preflight   check the runner without touching the issue
#   run-task.sh               run one task for $ISSUE triggered by $COMMENT_ID
#   run-task.sh --finalize    report an unfinished run and clean temporary artifacts
#
# Issue text and repository code are only inspected or executed inside $WORK;
# the workflow checkout stays trusted.
set -euo pipefail

: "${REPOSITORY:?REPOSITORY is required}"
TRUSTED_ROOT="${TRUSTED_ROOT:-${GITHUB_WORKSPACE:-$(pwd)}}"

MODE="${1:-run}"
BOT_LOGIN="${BOT_LOGIN:-github-actions[bot]}"
MODEL="${MODEL:-deepseek-v4.1-flash}"
SCRIPT_DIR="${TRUSTED_ROOT}/.github/scripts/issue-task"
TASK_WS="${TASK_WS:-${RUNNER_WORKSPACE:-$(dirname "$TRUSTED_ROOT")}/issue-task-ws}"
BASE_REPO="${BASE_REPO:-${TASK_WS}/cache-dit}"
TASK_ROOT="${TASK_ROOT:-${TASK_WS}/.tasks}"
HF_MODELS="${HF_MODELS:-}"
SOURCE_ENV="${SOURCE_ENV:-}"
TASK_TIMEOUT_MIN="${TASK_TIMEOUT_MIN:-300}"
MIRROR_REPO="${MIRROR_REPO:-}"
CODEBUDDY_RULES="${CODEBUDDY_RULES_PATH:-/workspace/dev/vipshop/CODEBUDDY.md}"
GITHUB_SERVER_URL="${GITHUB_SERVER_URL:-https://github.com}"
INCOMPLETE_MARKER="<!-- issue-task-bot: incomplete -->"

export TASK_WS TASK_ROOT BASE_REPO HF_MODELS SOURCE_ENV MIRROR_REPO CODEBUDDY_RULES MODEL

say() {
  printf '[issue-task] %s\n' "$*" | redact
}

fail() {
  echo "[issue-task] error: $*" >&2
  exit 1
}

resolve_gh_token() {
  local repo_root="$1"
  if [ -n "${GH_TOKEN:-}" ]; then
    export GH_TOKEN
    return 0
  fi
  local header="" cred=""
  header="$(git -C "$repo_root" config --local --get-all 'http.https://github.com/.extraheader' 2> /dev/null | head -1 || true)"
  case "$header" in
    AUTHORIZATION:\ basic\ *)
      cred="$(printf '%s' "${header##* }" | base64 -d 2> /dev/null || true)"
      case "$cred" in
        *:*) GH_TOKEN="${cred#*:}" ;;
      esac
      ;;
  esac
  if [ -z "${GH_TOKEN:-}" ]; then
    fail "no GitHub token: set GH_TOKEN or keep the checkout credentials persisted"
  fi
  export GH_TOKEN
}

redact() {
  # The token is read from the environment, never from argv, so it cannot be seen in `ps`.
  python3 -c '
import os, re, sys

data = sys.stdin.read()
token = os.environ.get("GH_TOKEN") or ""
if token:
  data = data.replace(token, "<redacted-token>")
for key, label in (
  ("WORK", "<task-work>"),
  ("TASK_ROOT", "<task-root>"),
  ("TASK_WS", "<task-ws>"),
  ("BASE_REPO", "<base-repo>"),
  ("MIRROR_REPO", "<mirror-repo>"),
  ("HF_MODELS", "<models-root>"),
  ("CODEBUDDY_RULES", "<rules-path>"),
  ("GITHUB_WORKSPACE", "<workspace>"),
  ("RUNNER_WORKSPACE", "<runner-workspace>"),
  ("HOME", "<home>"),
):
  value = os.environ.get(key) or ""
  if value and value != "/":
    data = data.replace(value, label)
source_env = os.environ.get("SOURCE_ENV") or ""
if source_env:
  data = re.sub(r"(?<![A-Za-z0-9_.-])" + re.escape(source_env) + r"(?![A-Za-z0-9_.-])", "<baseline-env>", data)
data = data.replace("<home>/.codebuddy", "<codebuddy-home>")
sys.stdout.write(data)
'
}

warn_if_public_leak() {
  local body="$1"
  if printf '%s' "$body" | python3 -c '
import os
import re
import sys

text = sys.stdin.read()
if re.search(r"(?<![\w:/])(?:/(?:root|home|workspace|mnt|opt|data|srv)/|~/)", text):
  sys.exit(1)
if re.search(r"\$(?:\{HOME\}|HOME)\b", text):
  sys.exit(1)
for key in ("WORK", "TASK_ROOT", "TASK_WS", "BASE_REPO", "MIRROR_REPO", "HF_MODELS", "CODEBUDDY_RULES", "HOME", "GITHUB_WORKSPACE", "RUNNER_WORKSPACE"):
  value = os.environ.get(key) or ""
  if len(value) >= 4 and value.startswith("/") and value in text:
    sys.exit(1)
source_env = os.environ.get("SOURCE_ENV") or ""
if len(source_env) >= 4 and re.search(r"(?<![A-Za-z0-9_.-])" + re.escape(source_env) + r"(?![A-Za-z0-9_.-])", text):
  sys.exit(1)
'; then
    return 0
  fi
  echo "::warning::the published issue comment mentions a runner-local path or environment value; check the summary by hand"
  return 1
}

detect_default_branch() {
  local branch=""
  branch="$(gh repo view "$REPOSITORY" --json defaultBranchRef --jq .defaultBranchRef.name 2> /dev/null || true)"
  printf '%s' "${branch:-main}"
}

preflight() {
  local missing=0

  if [ "${BOT_LOGIN,,}" = "deftruth" ]; then
    fail "BOT_LOGIN must not be the human trigger account DefTruth"
  fi

  if [ -n "${ISSUE:-}" ]; then
    local stale="${TASK_ROOT}/issue-${ISSUE}"
    rm -f "${stale}/job-status.md" "${stale}/agent-summary.md" "${stale}/logs/tail.txt"
  fi

  for cmd in gh git python3 jq codebuddy; do
    if ! command -v "$cmd" > /dev/null 2>&1; then
      say "missing command: $cmd"
      missing=1
    fi
  done
  [ "$missing" -eq 0 ] || fail "install the missing commands on the runner"

  say "codebuddy: $(codebuddy --version 2>&1 | head -1)"
  say "gh: $(gh --version | head -1)"

  [ -d "${TRUSTED_ROOT}/.agents/skills" ] \
    || fail "task skills are not in the trusted checkout; merge them to the default branch first"
  [ -f "${SCRIPT_DIR}/prompt.md" ] || fail "missing prompt template"
  [ -f "${SCRIPT_DIR}/task-schema.json" ] || fail "missing task schema"

  if [ -d "$HOME/.codebuddy" ]; then
    say "codebuddy home found"
  else
    fail "codebuddy is not logged in on this runner; run 'codebuddy' then '/login' once"
  fi

  if [ -f "$CODEBUDDY_RULES" ]; then
    say "workspace rules found at the configured path"
  else
    fail "workspace rules not found at the configured path; set CODEBUDDY_RULES_PATH to CODEBUDDY.md"
  fi

  say "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
  if command -v nvidia-smi > /dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader \
      || say "nvidia-smi failed; assuming CPU-only validation"
  else
    say "nvidia-smi not found; only CPU-only tasks can run here"
  fi

  if command -v conda > /dev/null 2>&1; then
    say "conda: $(conda --version)"
    [ -n "$SOURCE_ENV" ] || say "SOURCE_ENV is unset; GPU/CPU validation will be reported as not covered"
    if [ -n "$SOURCE_ENV" ] && ! conda env list | awk '{print $1}' | grep -qx "$SOURCE_ENV"; then
      say "SOURCE_ENV is set but does not exist on this runner"
    fi
  else
    say "conda not found; env cloning is unavailable"
  fi

  if [ -n "$MIRROR_REPO" ]; then
    if git -C "$MIRROR_REPO" rev-parse --git-dir > /dev/null 2>&1; then
      say "local mirror: available"
    else
      say "MIRROR_REPO is not a git repository; falling back to a network clone"
    fi
  fi

  if [ -n "$HF_MODELS" ]; then
    [ -d "$HF_MODELS" ] || say "HF_MODELS is not a directory"
  else
    say "HF_MODELS is unset; real-model validation will be reported as not covered"
  fi

  local free_gb=""
  mkdir -p "$TASK_WS" 2> /dev/null || true
  free_gb="$(df -BG "$TASK_WS" 2> /dev/null | awk 'NR==2 {gsub("G", "", $4); print $4}' || true)"
  if [ -z "$free_gb" ]; then
    free_gb="$(df -BG "$HOME" 2> /dev/null | awk 'NR==2 {gsub("G", "", $4); print $4}' || true)"
  fi
  if [ -n "$free_gb" ]; then
    say "disk free: ${free_gb}G"
  fi
  say "preflight done"
}

link_skills() {
  local dest="${HOME}/.codebuddy/skills"
  mkdir -p "$dest"
  local dir name entry target
  for entry in "$dest"/*; do
    [ -L "$entry" ] || continue
    target="$(readlink "$entry" || true)"
    case "$target" in
      "${TRUSTED_ROOT}/.agents/skills/"*)
        [ -d "$target" ] || rm -f "$entry"
        ;;
      *)
        [ -e "$entry" ] || rm -f "$entry"
        ;;
    esac
  done
  for dir in "${TRUSTED_ROOT}"/.agents/skills/*/; do
    [ -d "$dir" ] || continue
    name="$(basename "$dir")"
    if [ -e "$dest/$name" ] && [ ! -L "$dest/$name" ]; then
      say "skills: skipping ${name}; a non-symlink entry already exists"
      continue
    fi
    ln -sfn "${dir%/}" "$dest/$name"
  done
}

sync_base_repo() {
  mkdir -p "$TASK_WS"
  if [ ! -d "${BASE_REPO}/.git" ]; then
    if [ -n "$MIRROR_REPO" ] && git -C "$MIRROR_REPO" rev-parse --git-dir > /dev/null 2>&1; then
      # A local mirror already holds almost every object; refresh its main/dev then
      # share the object store instead of downloading the history again.
      say "refreshing the local mirror"
      git -C "$MIRROR_REPO" fetch --quiet --prune origin > /dev/null 2>&1 \
        || say "mirror refresh failed; using its current state"
      say "cloning from the local mirror"
      git clone --quiet --shared "$MIRROR_REPO" "$BASE_REPO"
      git -C "$BASE_REPO" remote set-url origin "https://github.com/${REPOSITORY}.git"
    else
      say "cloning ${REPOSITORY} from the network"
      git clone --quiet --filter=blob:none "https://github.com/${REPOSITORY}.git" "$BASE_REPO"
    fi
  else
    local attempt
    for attempt in 1 2 3; do
      if git -C "$BASE_REPO" fetch --quiet origin; then
        break
      fi
      if [ "$attempt" -eq 3 ]; then
        fail "could not fetch origin into the base clone after 3 attempts"
      fi
      sleep 5
    done
  fi
  if git -C "$BASE_REPO" remote get-url origin | grep -q 'x-access-token'; then
    git -C "$BASE_REPO" remote set-url origin "https://github.com/${REPOSITORY}.git"
    say "removed credentials from the base repo remote"
  fi
}

reap_stale() {
  # A task leaves an isolated checkout and temporary conda env behind, so
  # reclaim space before starting a new one.
  local env_dir
  mkdir -p "$TASK_ROOT"
  for dir in "$TASK_ROOT"/issue-*; do
    [ -d "$dir" ] || continue
    if [ "$dir" = "${TASK_ROOT}/issue-${ISSUE}" ]; then
      continue
    fi
    if [ -n "$(find "$dir" -maxdepth 0 -mtime +3 2> /dev/null)" ]; then
      say "reaping a stale task workspace"
      rm -rf "$dir"
    fi
  done

  if command -v conda > /dev/null 2>&1 && [ -n "${CONDA_BASE:-}" ]; then
    for env_name in $(conda env list 2> /dev/null | awk '$1 ~ /^cache-dit-task-[0-9]+$/ {print $1}' || true); do
      env_dir="${CONDA_BASE}/envs/${env_name}"
      [ -d "$env_dir" ] || continue
      if [ -n "$(find "$env_dir" -maxdepth 0 -mtime +3 2> /dev/null)" ]; then
        say "reaping a stale task env"
        conda env remove -y -n "$env_name" > /dev/null 2>&1 || say "could not remove a stale task env"
      fi
    done
  fi

  local avail
  avail="$(df -BG "$TASK_ROOT" 2> /dev/null | awk 'NR==2 {gsub("G", "", $4); print $4}' || true)"
  if [ -n "$avail" ] && [ "$avail" -lt 40 ]; then
    say "low disk space (${avail}G): dropping every task workspace and the base clone"
    rm -rf "$TASK_ROOT"/issue-*
    rm -rf "$BASE_REPO"
  fi
}

cleanup_workdir() {
  local work="${TASK_ROOT}/issue-${ISSUE}"
  rm -rf "${work}/repo" "${work}/outputs" "${work}/prompt.md" "${work}/issue.json" \
    "${work}/issue-api.json" "${work}/comments.json" 2> /dev/null || true
  say "removed the working repository; kept logs, status and summary"
}

prepare_work_repo() {
  local default_branch="$1"
  local branch="bot/issue-${ISSUE}"
  local initial_remote=""
  rm -rf "${WORK}/repo"
  say "cloning the working repository"
  git clone --quiet --shared "$BASE_REPO" "${WORK}/repo"
  git -C "${WORK}/repo" remote set-url origin "https://github.com/${REPOSITORY}.git"
  git -C "${WORK}/repo" config user.name "cache-dit-bot"
  git -C "${WORK}/repo" config user.email "cache-dit-bot@users.noreply.github.com"
  git -C "${WORK}/repo" config --local credential.helper '!f() { echo username=x-access-token; echo "password=${GH_TOKEN}"; }; f'
  git -C "${WORK}/repo" fetch --quiet origin "$default_branch"
  initial_remote="$(git -C "${WORK}/repo" ls-remote --heads origin "refs/heads/${branch}" | awk 'NR==1 {print $1}')"
  printf '%s\n' "$initial_remote" > "${WORK}/initial-remote-sha.txt"
  if [ -n "$initial_remote" ]; then
    say "continuing on existing branch ${branch}"
    git -C "${WORK}/repo" fetch --quiet origin "refs/heads/${branch}:refs/remotes/origin/${branch}"
    git -C "${WORK}/repo" checkout --quiet -B "$branch" "origin/${branch}"
  else
    say "creating branch ${branch} from ${default_branch}"
    git -C "${WORK}/repo" checkout --quiet -B "$branch" "origin/${default_branch}"
  fi
  git -C "${WORK}/repo" rev-parse HEAD > "${WORK}/initial-sha.txt"
}

fetch_issue() {
  gh api "repos/${REPOSITORY}/issues/${ISSUE}" > "${WORK}/issue-api.json"
  gh api --paginate "repos/${REPOSITORY}/issues/${ISSUE}/comments?per_page=100" > "${WORK}/comments.json"
  python3 - "${WORK}/issue-api.json" "${WORK}/comments.json" "${WORK}/issue.json" <<'PY'
import json
import sys

api_path, comments_path, out_path = sys.argv[1:4]
with open(api_path, encoding="utf-8") as fh:
  api = json.load(fh)
raw = open(comments_path, encoding="utf-8").read()
decoder = json.JSONDecoder()
comments = []
index = 0
while index < len(raw):
  while index < len(raw) and raw[index].isspace():
    index += 1
  if index >= len(raw):
    break
  obj, end = decoder.raw_decode(raw, index)
  if isinstance(obj, list):
    comments.extend(item for item in obj if isinstance(item, dict))
  elif isinstance(obj, dict):
    comments.append(obj)
  index = end
mapped = []
for comment in comments:
  user = comment.get("user") or {}
  mapped.append({
    "author": {"login": user.get("login", "")},
    "body": comment.get("body") or "",
    "createdAt": comment.get("created_at") or "",
  })
issue = {
  "number": api.get("number"),
  "title": api.get("title") or "",
  "body": api.get("body") or "",
  "author": {"login": (api.get("user") or {}).get("login", "")},
  "state": api.get("state") or "",
  "url": api.get("html_url") or "",
  "comments": mapped,
}
with open(out_path, "w", encoding="utf-8") as fh:
  json.dump(issue, fh)
PY
}

render_prompt() {
  python3 - "${SCRIPT_DIR}/prompt.md" "${WORK}/issue.json" "${WORK}/prompt.md" <<'PY'
import json
import os
import re
import sys

template_path, issue_path, out_path = sys.argv[1:4]
template = open(template_path, encoding="utf-8").read()
with open(issue_path, encoding="utf-8") as fh:
  issue = json.load(fh)

body = issue.get("body") or ""
if len(body) > 12000:
  body = body[:12000] + "\n... (truncated)"
discussion_parts = []
comments = issue.get("comments") or []
trusted_author = "deftruth"
for comment in comments:
  author = comment.get("author") or {}
  login = author.get("login", "unknown") if isinstance(author, dict) else str(author)
  created = comment.get("createdAt") or ""
  text = (comment.get("body") or "").strip()
  if not text:
    continue
  if login.lower() != trusted_author:
    continue
  if "<!-- issue-task-bot:" in text:
    continue
  if len(text) > 4000:
    text = text[:4000] + "\n... (truncated)"
  header = f"### @{login}" + (f" ({created})" if created else "")
  discussion_parts.append(header + "\n\n" + text)
discussion_parts = discussion_parts[-30:]
discussion = "\n\n".join(discussion_parts)
if len(discussion) > 16000:
  discussion = "... (earlier discussion truncated)\n\n" + discussion[-16000:]


def fence_for(text):
  runs = [len(m.group(0)) for m in re.finditer(r"`+", text)]
  return "`" * max(3, (max(runs) if runs else 0) + 1)


title = " ".join(str(issue.get("title") or "").split())
author = issue.get("author") or {}
author_login = author.get("login", "") if isinstance(author, dict) else str(author)
instruction = os.environ.get("INSTRUCTION", "")
values = {
  "REPOSITORY": os.environ.get("REPOSITORY", ""),
  "ISSUE": os.environ.get("ISSUE", ""),
  "ISSUE_TITLE": title,
  "ISSUE_URL": str(issue.get("url") or ""),
  "ISSUE_AUTHOR": author_login,
  "ACTOR": os.environ.get("ACTOR", ""),
  "COMMENT_ID": os.environ.get("COMMENT_ID", ""),
  "MODEL": os.environ.get("MODEL", ""),
  "WORK": os.environ.get("WORK", ""),
  "REPO_DIR": os.path.join(os.environ.get("WORK", ""), "repo"),
  "BRANCH": "bot/issue-" + os.environ.get("ISSUE", ""),
  "DEFAULT_BRANCH": os.environ.get("DEFAULT_BRANCH", "main"),
  "CODEBUDDY_RULES": os.environ.get("CODEBUDDY_RULES", ""),
  "HF_MODELS": os.environ.get("HF_MODELS", ""),
  "SOURCE_ENV": os.environ.get("SOURCE_ENV", ""),
  "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
  "ISSUE_BODY_FENCE": fence_for(body),
  "ISSUE_BODY": body.strip() or "(empty)",
  "ISSUE_DISCUSSION_FENCE": fence_for(discussion),
  "ISSUE_DISCUSSION": discussion or "(no comments from @DefTruth)",
  "INSTRUCTION_FENCE": fence_for(instruction),
  "INSTRUCTION": instruction.strip() or "(none)",
}
pattern = re.compile(r"\{\{(" + "|".join(re.escape(key) for key in values) + r")\}\}")
rendered = pattern.sub(lambda m: values[m.group(1)], template)
with open(out_path, "w", encoding="utf-8") as fh:
  fh.write(rendered)
PY
}

write_summary() {
  local status="$1" reason="$2" result="${3:-}" url="${4:-}" branch="${5:-}"
  local out="${WORK}/job-status.md"
  {
    echo "# Issue task #${ISSUE}"
    echo
    echo "- repository: ${REPOSITORY}"
    echo "- comment id: ${COMMENT_ID:-unknown}"
    echo "- requested by: ${ACTOR:-unknown}"
    echo "- model: ${MODEL}"
    echo "- status: ${status}"
    echo "- result: ${result:-none}"
    echo "- branch: ${branch:-none}"
    echo "- pull request: ${url:-none}"
    echo "- reason: ${reason}"
  } > "$out"
}

post_result_comment() {
  local status="$1" pr="${2:-}" summary="${3:-}" not_covered="${4:-}"
  local raw="${RUNNER_TEMP:-/tmp}/issue-task-result-raw-${ISSUE}-${COMMENT_ID}.md"
  local out_file="${RUNNER_TEMP:-/tmp}/issue-task-result-${ISSUE}-${COMMENT_ID}.md"
  RESULT_STATUS="$status" RESULT_PR="$pr" RESULT_SUMMARY="$summary" RESULT_NOT_COVERED="$not_covered" \
    RESULT_ISSUE="$ISSUE" RESULT_ACTOR="${ACTOR:-unknown}" RESULT_COMMENT_ID="$COMMENT_ID" \
    RESULT_RUN_URL="${GITHUB_SERVER_URL}/${REPOSITORY}/actions/runs/${GITHUB_RUN_ID:-unknown}" \
    python3 - "$raw" <<'PY'
import os
import sys

out = sys.argv[1]
status = os.environ.get("RESULT_STATUS", "")
issue = os.environ.get("RESULT_ISSUE", "")
actor = os.environ.get("RESULT_ACTOR", "unknown")
pr = os.environ.get("RESULT_PR", "")
summary = os.environ.get("RESULT_SUMMARY", "").strip()
not_covered = os.environ.get("RESULT_NOT_COVERED", "").strip()
lines = [
  f"<!-- issue-task-bot:result:{os.environ.get('RESULT_COMMENT_ID', '')} -->",
  "",
]
if status == "completed":
  lines.append(f"Task completed for issue #{issue} (requested by @{actor}).")
elif status == "rejected":
  lines.append(
    f"Task rejected for issue #{issue} (requested by @{actor}): "
    "the issue does not define a clear, actionable requirement."
  )
elif status == "blocked":
  lines.append(f"Task blocked for issue #{issue} (requested by @{actor}).")
else:
  lines.append(f"Task failed for issue #{issue} (requested by @{actor}).")
lines.append("")
if status == "rejected":
  lines.extend(["Rejection reason:", ""])
elif status in ("blocked", "failed"):
  lines.extend(["Reason:", ""])
lines.append(summary or "(no summary returned)")
if not_covered:
  lines.extend(["", "Not covered:", "", not_covered])
if pr:
  lines.extend(["", f"Pull request: {pr}"])
lines.extend([
  "",
  f"Run: {os.environ.get('RESULT_RUN_URL', '')}",
  "",
  "The task bot only opens draft pull requests; a maintainer reviews and approves before merge.",
])
with open(out, "w", encoding="utf-8") as fh:
  fh.write("\n".join(lines) + "\n")
PY
  redact < "$raw" > "$out_file"
  rm -f "$raw"
  if ! warn_if_public_leak "$(cat "$out_file")"; then
    say "warning: the result comment mentions a runner-local path"
  fi
  gh api -X POST "repos/${REPOSITORY}/issues/${ISSUE}/comments" -F "body=@${out_file}" > /dev/null
}

verify_pr() {
  local branch="$1" pr_json=""
  verified_pr_url=""
  if ! pr_json="$(gh pr list --repo "$REPOSITORY" --head "$branch" --state open \
    --json url,body,headRefName,baseRefName,isDraft --limit 1 2> /dev/null)"; then
    say "could not query pull requests for branch ${branch}"
    return 1
  fi
  local url="" body="" base="" is_draft=""
  url="$(printf '%s' "$pr_json" | jq -r '.[0].url // empty')"
  body="$(printf '%s' "$pr_json" | jq -r '.[0].body // empty')"
  base="$(printf '%s' "$pr_json" | jq -r '.[0].baseRefName // empty')"
  is_draft="$(printf '%s' "$pr_json" | jq -r '.[0].isDraft // false')"
  if [ -z "$url" ]; then
    say "no open pull request found for branch ${branch}"
    return 1
  fi
  if [ "$base" != "$DEFAULT_BRANCH" ]; then
    say "pull request base is ${base:-unknown}, expected ${DEFAULT_BRANCH}"
    return 1
  fi
  if [ "$is_draft" != "true" ]; then
    say "pull request ${url} is not a draft"
    return 1
  fi
  if ! printf '%s' "$body" | grep -Eq "(^|[^0-9])#${ISSUE}([^0-9]|$)" \
    && ! printf '%s' "$body" | grep -Eq "github\.com/${REPOSITORY}/issues/${ISSUE}([^0-9]|$)"; then
    say "pull request body does not link issue #${ISSUE}"
    return 1
  fi
  verified_pr_url="$url"
  return 0
}

verify_rejected_no_change() {
  local branch="$1" pr_url="$2"
  local initial_sha="" current_sha="" initial_remote="" current_remote=""
  if [ -n "$branch" ] || [ -n "$pr_url" ]; then
    say "agent reported a branch or pull request on a rejected task"
    return 1
  fi
  if [ -n "$(git -C "${WORK}/repo" status --porcelain 2> /dev/null || true)" ]; then
    say "working tree is not clean after a rejected task"
    return 1
  fi
  initial_sha="$(cat "${WORK}/initial-sha.txt" 2> /dev/null || true)"
  current_sha="$(git -C "${WORK}/repo" rev-parse HEAD 2> /dev/null || true)"
  if [ -z "$initial_sha" ] || [ "$current_sha" != "$initial_sha" ]; then
    say "HEAD changed after a rejected task"
    return 1
  fi
  initial_remote="$(cat "${WORK}/initial-remote-sha.txt" 2> /dev/null || true)"
  current_remote="$(git -C "${WORK}/repo" ls-remote --heads origin "refs/heads/bot/issue-${ISSUE}" 2> /dev/null | awk 'NR==1 {print $1}' || true)"
  if [ "$current_remote" != "$initial_remote" ]; then
    say "remote branch changed after a rejected task"
    return 1
  fi
  return 0
}

run_task() {
  : "${ISSUE:?ISSUE is required}"
  : "${COMMENT_ID:?COMMENT_ID is required}"
  if ! [[ "$ISSUE" =~ ^[0-9]+$ ]]; then
    fail "ISSUE must be numeric (got '${ISSUE}')"
  fi

  WORK="${TASK_ROOT}/issue-${ISSUE}"
  export WORK
  rm -f "${WORK}/job-status.md" "${WORK}/agent-summary.md" "${WORK}/logs/tail.txt"
  CONDA_BASE="${CONDA_BASE:-$(conda info --base 2> /dev/null || true)}"
  reap_stale
  mkdir -p "$WORK"/{logs,outputs}
  export WORK

  link_skills
  sync_base_repo
  DEFAULT_BRANCH="$(detect_default_branch)"
  case "$DEFAULT_BRANCH" in
    ""|*[!A-Za-z0-9._/-]*) fail "invalid default branch '${DEFAULT_BRANCH}'" ;;
  esac
  export DEFAULT_BRANCH
  say "default branch: ${DEFAULT_BRANCH}"

  prepare_work_repo "$DEFAULT_BRANCH"
  if ! fetch_issue; then
    say "could not read issue #${ISSUE}"
    write_summary "failed" "could not read issue #${ISSUE}" "" ""
    return 1
  fi
  render_prompt

  say "running the issue task"
  local rc=0
  (
    cd "${WORK}/repo" || exit 1
    timeout --kill-after=60s "${TASK_TIMEOUT_MIN}m" \
      codebuddy -p "$(cat "$WORK/prompt.md")" \
        -y --model "$MODEL" \
        --effort max \
        --output-format json \
        --json-schema "${SCRIPT_DIR}/task-schema.json" \
        --max-turns 1000 \
        --no-session-persistence
  ) > "${WORK}/logs/codebuddy.json" 2> "${WORK}/logs/codebuddy.err" || rc=$?

  if [ "$rc" -ne 0 ]; then
    say "codebuddy exited with ${rc}; see the run log"
    redact < "${WORK}/logs/codebuddy.err" | tail -40 > "${WORK}/logs/tail.txt" || true
    write_summary "failed" "codebuddy exit ${rc}" "" ""
    return 1
  fi

  local fields
  mapfile -d '' -t fields < <(python3 - "${WORK}/logs/codebuddy.json" <<'PY'
import json
import sys

path = sys.argv[1]
raw = open(path, encoding="utf-8", errors="replace").read()
stripped = raw.strip()
candidates = []
if stripped.startswith("{"):
  try:
    obj = json.loads(stripped)
    if isinstance(obj, dict):
      candidates = [obj]
  except json.JSONDecodeError:
    candidates = []
if not candidates:
  index = 0
  while True:
    start = raw.find("[", index)
    if start == -1:
      break
    index = start + 1
    try:
      events = json.loads(raw[start:])
    except json.JSONDecodeError:
      continue
    if isinstance(events, list):
      candidates = events
      break
finals = [e for e in candidates if isinstance(e, dict) and e.get("type") == "result"]
if finals:
  result = finals[-1]
elif candidates and isinstance(candidates[-1], dict):
  result = candidates[-1]
else:
  result = {}
structured = result.get("structured_output") or {}
if isinstance(structured, dict) and "status" not in structured:
  inner = structured.get("data")
  if isinstance(inner, dict):
    structured = inner


def one_line(value, limit=300):
  return " ".join(str(value).split())[:limit]


not_covered = structured.get("not_covered") or []
if isinstance(not_covered, list):
  not_covered_text = "\n".join("- " + one_line(str(item), 300) for item in not_covered if str(item).strip())
elif isinstance(not_covered, str):
  not_covered_text = not_covered[:2000].strip()
else:
  not_covered_text = ""
summary = structured.get("summary", "") or ""
if not isinstance(summary, str):
  summary = str(summary)
values = [
  str(result.get("is_error", True)).lower(),
  one_line(structured.get("status", "")),
  one_line(structured.get("branch", "")),
  one_line(structured.get("pr_url", "")),
  summary[:4000],
  not_covered_text[:2000],
]
for value in values:
  sys.stdout.write(value)
  sys.stdout.write("\0")
PY
  )

  local is_error="${fields[0]:-true}"
  local status="${fields[1]:-}"
  local branch="${fields[2]:-}"
  local pr_url="${fields[3]:-}"
  local summary="${fields[4]:-}"
  local not_covered_text="${fields[5]:-}"

  say "codebuddy result: is_error=${is_error} status=${status} branch=${branch} pr_url=${pr_url}"

  if [ "$is_error" = "true" ]; then
    write_summary "failed" "agent reported is_error" "$status" "$pr_url" "$branch"
    return 1
  fi

  if [ -z "$status" ]; then
    write_summary "failed" "agent returned no structured status" "none" "$pr_url" "$branch"
    return 1
  fi

  case "$status" in
    completed)
      local expected_branch="bot/issue-${ISSUE}"
      if [ "$branch" != "$expected_branch" ]; then
        write_summary "failed" "agent reported branch '${branch}' instead of '${expected_branch}'" "$status" "$pr_url" "$branch"
        return 1
      fi
      local initial_sha="" current_sha=""
      initial_sha="$(cat "${WORK}/initial-sha.txt" 2> /dev/null || true)"
      current_sha="$(git -C "${WORK}/repo" rev-parse HEAD 2> /dev/null || true)"
      if [ -z "$initial_sha" ] || [ -z "$current_sha" ] || [ "$current_sha" = "$initial_sha" ]; then
        say "no new commit was created on branch ${expected_branch}"
        write_summary "failed" "agent completed without a new commit on ${expected_branch}" "$status" "$pr_url" "$branch"
        return 1
      fi
      if ! verify_pr "$expected_branch"; then
        write_summary "failed" "no pull request linked to issue #${ISSUE} for branch ${expected_branch}" "$status" "$pr_url" "$branch"
        return 1
      fi
      if [ -n "$pr_url" ] && [ "$pr_url" != "$verified_pr_url" ]; then
        say "note: agent reported ${pr_url}, GitHub lists ${verified_pr_url}"
      fi
      if ! post_result_comment "$status" "$verified_pr_url" "$summary" "$not_covered_text"; then
        write_summary "failed" "could not post the result comment" "$status" "$verified_pr_url" "$branch"
        return 1
      fi
      say "published pull request: ${verified_pr_url}"
      write_summary "done" "task completed; draft PR linked to issue #${ISSUE}" "$status" "$verified_pr_url" "$branch"
      ;;
    rejected)
      if [ -z "$(printf '%s' "$summary" | tr -d '[:space:]')" ]; then
        write_summary "failed" "agent rejected the task without a reason" "$status" "" ""
        return 1
      fi
      if ! verify_rejected_no_change "$branch" "$pr_url"; then
        write_summary "failed" "agent rejected the task but did not leave the repository and remote unchanged" "$status" "" ""
        return 1
      fi
      if ! post_result_comment "$status" "" "$summary" "$not_covered_text"; then
        write_summary "failed" "could not post the rejection comment" "$status" "" ""
        return 1
      fi
      write_summary "done" "task rejected with a posted reason" "$status" "" ""
      ;;
    blocked|failed)
      if ! post_result_comment "$status" "$pr_url" "$summary" "$not_covered_text"; then
        write_summary "failed" "could not post the result comment" "$status" "$pr_url" "$branch"
        return 1
      fi
      write_summary "done" "task result: ${status}" "$status" "$pr_url" "$branch"
      ;;
    *)
      write_summary "failed" "unexpected task status '${status}'" "$status" "$pr_url" "$branch"
      return 1
      ;;
  esac
}

finalize() {
  : "${ISSUE:?ISSUE is required}"
  if ! [[ "$ISSUE" =~ ^[0-9]+$ ]]; then
    fail "ISSUE must be numeric (got '${ISSUE}')"
  fi
  WORK="${TASK_ROOT}/issue-${ISSUE}"
  export WORK

  local status="" reason=""
  if [ -f "${WORK}/job-status.md" ]; then
    status="$(sed -n 's/^- status: //p' "${WORK}/job-status.md" | head -1)"
    reason="$(sed -n 's/^- reason: //p' "${WORK}/job-status.md" | head -1)"
  fi

  if [ "$status" != "done" ] && [ "$status" != "skipped" ]; then
    local existing=""
    if [ -n "${COMMENT_ID:-}" ]; then
      local comments_out=""
      if comments_out="$(gh api --paginate "repos/${REPOSITORY}/issues/${ISSUE}/comments" \
        --jq ".[] | select(.user.login == \"${BOT_LOGIN}\" and ((.body // \"\") | contains(\"issue-task-bot:result:${COMMENT_ID}\"))) | .html_url" 2> /dev/null)"; then
        existing="$(printf '%s\n' "$comments_out" | grep -v '^$' | tail -1 || true)"
      else
        say "could not query issue comments; posting the incomplete notice"
      fi
    fi
    if [ -n "$existing" ]; then
      say "a result comment for comment ${COMMENT_ID} exists despite the run status: ${existing}"
    else
      local tail_text=""
      if [ -f "${WORK}/logs/tail.txt" ]; then
        tail_text="$(head -20 "${WORK}/logs/tail.txt")"
      fi
      local body
      body="$(printf '%s\nTask for issue #%s (comment %s) did not finish.\n\nRun: %s/%s/actions/runs/%s\nReason: %s\nLogs stay on the runner machine; the summary is printed in the job log.\n\n```\n%s\n```\n' \
        "$INCOMPLETE_MARKER" "$ISSUE" "${COMMENT_ID:-unknown}" "$GITHUB_SERVER_URL" "$REPOSITORY" "${GITHUB_RUN_ID:-unknown}" "${reason:-unknown}" "$tail_text")"
      printf '%s' "$body" | redact > "${RUNNER_TEMP:-/tmp}/issue-task-incomplete-${ISSUE}.md" || true
      gh api -X POST "repos/${REPOSITORY}/issues/${ISSUE}/comments" \
        -F "body=@${RUNNER_TEMP:-/tmp}/issue-task-incomplete-${ISSUE}.md" > /dev/null || say "could not post the incomplete notice"
    fi
  fi

  local env_name="cache-dit-task-${ISSUE}"
  if command -v conda > /dev/null 2>&1 && conda env list | awk '{print $1}' | grep -qx "$env_name"; then
    say "removing the temporary task env"
    conda env remove -y -n "$env_name" > /dev/null 2>&1 || say "failed to remove ${env_name}"
  fi

  if [ -f "${WORK}/job-status.md" ]; then
    echo "::group::job status"
    redact < "${WORK}/job-status.md"
    echo "::endgroup::"
  fi
  if [ -f "${WORK}/agent-summary.md" ]; then
    echo "::group::agent summary"
    head -200 "${WORK}/agent-summary.md" | redact
    echo "::endgroup::"
  fi

  cleanup_workdir
}

resolve_gh_token "$TRUSTED_ROOT"

case "$MODE" in
  --preflight) preflight ;;
  --finalize) finalize ;;
  run) run_task ;;
  *) fail "unknown mode ${MODE}" ;;
esac
