#!/usr/bin/env bash
# Runner-side driver for the PR review bot.
#
#   run-review.sh --preflight   check the runner without touching the PR
#   run-review.sh               run one review for $PR at $HEAD_SHA
#   run-review.sh --finalize    report an unfinished run and clean temporary envs
#
# PR code only ever runs inside $REVIEW_WS; the workflow checkout stays trusted.
set -euo pipefail

: "${REPOSITORY:?REPOSITORY is required}"
TRUSTED_ROOT="${TRUSTED_ROOT:-${GITHUB_WORKSPACE:-$(pwd)}}"

MODE="${1:-run}"
BOT_LOGIN="${BOT_LOGIN:-github-actions[bot]}"
MODEL="${MODEL:-deepseek-v4.1-flash}"
SCRIPT_DIR="${TRUSTED_ROOT}/.github/scripts/pr-review"
REVIEW_WS="${REVIEW_WS:-${RUNNER_WORKSPACE:-$(dirname "$TRUSTED_ROOT")}/pr-review-ws}"
BASE_REPO="${BASE_REPO:-${REVIEW_WS}/cache-dit}"
REVIEW_ROOT="${REVIEW_ROOT:-${REVIEW_WS}/.review}"
HF_MODELS="${HF_MODELS:-}"
SOURCE_ENV="${SOURCE_ENV:-}"
REVIEW_TIMEOUT_MIN="${REVIEW_TIMEOUT_MIN:-280}"
MIRROR_REPO="${MIRROR_REPO:-}"
GITHUB_SERVER_URL="${GITHUB_SERVER_URL:-https://github.com}"
INCOMPLETE_MARKER="<!-- pr-review-bot: incomplete -->"

export REVIEW_WS REVIEW_ROOT BASE_REPO HF_MODELS SOURCE_ENV MIRROR_REPO

say() {
  echo "[pr-review] $*"
}

fail() {
  echo "[pr-review] error: $*" >&2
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
  ("WORK", "<review-work>"),
  ("REVIEW_ROOT", "<review-root>"),
  ("REVIEW_WS", "<review-ws>"),
  ("BASE_REPO", "<base-repo>"),
  ("MIRROR_REPO", "<mirror-repo>"),
  ("HF_MODELS", "<models-root>"),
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
  local url="$1"
  local id="${url##*#pullrequestreview-}"
  case "$id" in
    ""|*[!0-9]*) return 0 ;;
  esac
  local body=""
  if ! body="$(gh api "repos/${REPOSITORY}/pulls/${PR}/reviews/${id}" --jq .body 2> /dev/null)"; then
    return 0
  fi
  if printf '%s' "$body" | python3 -c '
import os, re, sys

text = sys.stdin.read()
if re.search(r"(?<![\w:/])(?:/(?:root|home|workspace|mnt|opt|data|srv)/|~/)", text):
  sys.exit(1)
if re.search(r"\$(?:\{HOME\}|HOME)\b", text):
  sys.exit(1)
for key in ("WORK", "REVIEW_ROOT", "REVIEW_WS", "BASE_REPO", "MIRROR_REPO", "HF_MODELS", "HOME", "GITHUB_WORKSPACE", "RUNNER_WORKSPACE"):
  value = os.environ.get(key) or ""
  if len(value) >= 4 and value.startswith("/") and value in text:
    sys.exit(1)
source_env = os.environ.get("SOURCE_ENV") or ""
if len(source_env) >= 4 and re.search(r"(?<![A-Za-z0-9_.-])" + re.escape(source_env) + r"(?![A-Za-z0-9_.-])", text):
  sys.exit(1)
'; then
    return 0
  fi
  echo "::warning::the published review mentions a runner-local path or environment value; clean it up by hand"
  return 1
}

fetch_live_sha() {
  local out=""
  if ! out="$(gh api "repos/${REPOSITORY}/pulls/${PR}" --jq .head.sha 2> /dev/null)"; then
    return 1
  fi
  out="$(printf '%s' "$out" | tr -d '[:space:]')"
  [ -n "$out" ] || return 1
  printf '%s' "$out"
}

preflight() {
  local missing=0

  if [ -n "${PR:-}" ]; then
    local stale="${REVIEW_ROOT}/pr-${PR}"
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

  [ -f "${TRUSTED_ROOT}/.agents/skills/cache-dit-code-review/SKILL.md" ] \
    || fail "review skill is not in the trusted checkout; merge it to the default branch first"
  [ -f "${SCRIPT_DIR}/prompt.md" ] || fail "missing prompt template"
  [ -f "${SCRIPT_DIR}/verdict-schema.json" ] || fail "missing verdict schema"
  [ -f "${SCRIPT_DIR}/agents.json" ] || fail "missing reviewer agent definition"

  if [ -d "$HOME/.codebuddy" ]; then
    say "codebuddy home found"
  else
    fail "codebuddy is not logged in on this runner; run 'codebuddy' then '/login' once"
  fi

  say "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
  if command -v nvidia-smi > /dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
  else
    say "nvidia-smi not found; only docs-only reviews can run here"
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
  free_gb="$(df -BG "$REVIEW_WS" 2> /dev/null | awk 'NR==2 {gsub("G", "", $4); print $4}' || true)"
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
  mkdir -p "$REVIEW_WS"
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
  # A review leaves tens of GB behind (env clone, head/base trees, build products),
  # so reclaim space before starting a new one.
  local env_dir
  mkdir -p "$REVIEW_ROOT"
  for dir in "$REVIEW_ROOT"/pr-*; do
    [ -d "$dir" ] || continue
    if [ "$dir" = "${REVIEW_ROOT}/pr-${PR}" ]; then
      continue
    fi
    if [ -n "$(find "$dir" -maxdepth 0 -mtime +3 2> /dev/null)" ]; then
      say "reaping a stale review workspace"
      rm -rf "$dir"
    fi
  done

  if command -v conda > /dev/null 2>&1 && [ -n "${CONDA_BASE:-}" ]; then
    for env_name in $(conda env list 2> /dev/null | awk '$1 ~ /^cache-dit-pr-[0-9]+$/ {print $1}' || true); do
      env_dir="${CONDA_BASE}/envs/${env_name}"
      [ -d "$env_dir" ] || continue
      if [ -n "$(find "$env_dir" -maxdepth 0 -mtime +3 2> /dev/null)" ]; then
        say "reaping a stale review env"
        conda env remove -y -n "$env_name" > /dev/null 2>&1 || say "could not remove a stale review env"
      fi
    done
  fi

  local avail
  avail="$(df -BG "$REVIEW_ROOT" 2> /dev/null | awk 'NR==2 {gsub("G", "", $4); print $4}' || true)"
  if [ -n "$avail" ] && [ "$avail" -lt 40 ]; then
    say "low disk space (${avail}G): dropping every review workspace and the base clone"
    rm -rf "$REVIEW_ROOT"/pr-*
    rm -rf "$BASE_REPO"
  fi
}

cleanup_workdir() {
  local work="${REVIEW_ROOT}/pr-${PR}"
  if [ -d "${work}/head" ]; then
    git -C "${work}/head" worktree remove --force "${work}/base" > /dev/null 2>&1 || true
    git -C "${work}/head" worktree prune > /dev/null 2>&1 || true
  fi
  rm -rf "${work}/head" "${work}/base" "${work}/outputs" 2> /dev/null || true
  if [ -d "${BASE_REPO}/.git" ]; then
    git -C "$BASE_REPO" worktree prune > /dev/null 2>&1 || true
  fi
  say "removed head/base trees; kept logs, review body and status"
}

render_prompt() {
  local template="${SCRIPT_DIR}/prompt.md"
  python3 - "$template" "$WORK/prompt.md" <<'PY'
import os
import re
import sys

template_path, out_path = sys.argv[1], sys.argv[2]
instruction = os.environ.get("INSTRUCTION", "")
runs = [len(m.group(0)) for m in re.finditer(r"`+", instruction)]
fence = "`" * max(3, (max(runs) if runs else 0) + 1)
values = {
  "PR": os.environ.get("PR", ""),
  "HEAD_SHA": os.environ.get("HEAD_SHA", ""),
  "REPOSITORY": os.environ.get("REPOSITORY", ""),
  "ACTOR": os.environ.get("ACTOR", ""),
  "MODEL": os.environ.get("MODEL", ""),
  "WORK": os.environ.get("WORK", ""),
  "REVIEW_ROOT": os.environ.get("REVIEW_ROOT", ""),
  "HF_MODELS": os.environ.get("HF_MODELS", ""),
  "SOURCE_ENV": os.environ.get("SOURCE_ENV", ""),
  "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
  "INSTRUCTION_FENCE": fence,
  "INSTRUCTION": instruction,
}
text = open(template_path, encoding="utf-8").read()
for key, value in values.items():
  text = text.replace("{{" + key + "}}", value)
open(out_path, "w", encoding="utf-8").write(text)
PY
}

run_review() {
  : "${PR:?PR is required}"
  : "${HEAD_SHA:?HEAD_SHA is required}"

  WORK="${REVIEW_ROOT}/pr-${PR}"
  # Anything from an earlier run must never be shown as this run's result.
  rm -f "${WORK}/job-status.md" "${WORK}/agent-summary.md" "${WORK}/logs/tail.txt"
  CONDA_BASE="${CONDA_BASE:-$(conda info --base 2> /dev/null || true)}"
  reap_stale
  mkdir -p "$WORK"/{logs,outputs}
  export WORK REVIEW_ROOT HF_MODELS SOURCE_ENV

  link_skills
  sync_base_repo

  export CACHE_DIT_REPO="$REPOSITORY"
  export CACHE_DIT_BASE_REPO="$BASE_REPO"
  export CACHE_DIT_WORKSPACE="$REVIEW_WS"

  render_prompt

  local rc=0
  timeout --kill-after=60s "${REVIEW_TIMEOUT_MIN}m" \
    codebuddy -p "$(cat "$WORK/prompt.md")" \
      -y --model "$MODEL" \
      --effort max \
      --output-format json \
      --json-schema "${SCRIPT_DIR}/verdict-schema.json" \
      --agents "$(cat "${SCRIPT_DIR}/agents.json")" \
      --max-turns 1000 \
      --no-session-persistence \
      > "${WORK}/logs/codebuddy.json" 2> "${WORK}/logs/codebuddy.err" || rc=$?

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
# codebuddy wraps the schema object in {"data": {...}}; accept both shapes.
if isinstance(structured, dict) and "verdict" not in structured:
  inner = structured.get("data")
  if isinstance(inner, dict):
    structured = inner
def one_line(value, limit=200):
  return " ".join(str(value).split())[:limit]

values = [
  str(result.get("is_error", True)).lower(),
  one_line(structured.get("verdict", "")),
  one_line(structured.get("head_sha", "")),
  one_line(structured.get("published", False)).lower(),
  str(structured.get("summary", "") or "")[:4000],
]
for value in values:
  sys.stdout.write(value)
  sys.stdout.write("\0")
PY
  )

  local is_error="${fields[0]:-true}"
  local verdict="${fields[1]:-}"
  local reviewed_sha="${fields[2]:-}"
  local published="${fields[3]:-false}"
  local summary="${fields[4]:-}"

  say "codebuddy result: is_error=${is_error} verdict=${verdict} sha=${reviewed_sha} published=${published}"

  if [ "$is_error" = "true" ]; then
    write_summary "failed" "agent reported is_error" "$verdict" "$published"
    return 1
  fi

  if [ -z "$verdict" ]; then
    write_summary "failed" "agent returned no structured verdict" "none" "$published"
    return 1
  fi

  case "$verdict" in
    REQUEST_CHANGES|COMMENT) ;;
    *)
      write_summary "failed" "unexpected verdict '${verdict}'; the bot never approves, a maintainer does" "$verdict" "$published"
      return 1
      ;;
  esac

  if [ "$reviewed_sha" != "$HEAD_SHA" ]; then
    local live_sha=""
    if ! live_sha="$(fetch_live_sha)"; then
      say "could not read the PR head; the published state is unknown"
      write_summary "failed" "could not query the PR head" "$verdict" "$published"
      return 1
    fi
    if [ "$live_sha" != "$HEAD_SHA" ]; then
      echo "::warning::agent reported head ${reviewed_sha:-unknown} but the PR head is now ${live_sha} (queued ${HEAD_SHA}); nothing was published for the queued head - re-trigger when the PR is stable"
      write_summary "skipped" "queued head ${HEAD_SHA}, agent reported ${reviewed_sha:-unknown} (head moved to ${live_sha})" "$verdict" "$published"
      return 0
    fi
    say "agent reported head ${reviewed_sha:-unknown} but the PR head is still ${HEAD_SHA}"
    write_summary "failed" "agent reported ${reviewed_sha:-unknown}, queued head is ${HEAD_SHA}" "$verdict" "$published"
    return 1
  fi

  local reviews_out=""
  # --jq runs per page, so stream the matches and take the last one across pages.
  if ! reviews_out="$(gh api --paginate "repos/${REPOSITORY}/pulls/${PR}/reviews" \
    --jq ".[] | select(.user.login == \"${BOT_LOGIN}\" and .commit_id == \"${HEAD_SHA}\" and (.state == \"APPROVED\" or .state == \"CHANGES_REQUESTED\" or (.state == \"COMMENTED\" and ((.body // \"\") | contains(\"## Validation\"))))) | .html_url")"; then
    say "could not list reviews for PR #${PR}; the published state is unknown"
    write_summary "failed" "could not query PR reviews" "$verdict" "$published"
    return 1
  fi
  local url
  url="$(printf '%s\n' "$reviews_out" | grep -v '^$' | tail -1 || true)"

  if [ -z "$url" ]; then
    # Decide on the PR state itself, not on what the agent claims it did.
    local live_sha=""
    if ! live_sha="$(fetch_live_sha)"; then
      say "could not read the PR head; the published state is unknown"
      write_summary "failed" "could not query the PR head" "$verdict" "$published"
      return 1
    fi
    if [ "$live_sha" != "$HEAD_SHA" ]; then
      echo "::warning::PR head is now ${live_sha} instead of ${HEAD_SHA}; nothing was published for the queued head - re-trigger when the PR is stable"
      write_summary "skipped" "no review for the queued head (head moved to ${live_sha})" "$verdict" "$published"
      return 0
    fi
    write_summary "failed" "no review published for the queued head" "$verdict" "$published"
    return 1
  fi

  say "published review: ${url}"
  if warn_if_public_leak "$url"; then
    write_summary "done" "review published" "$verdict" "true" "$url"
  else
    write_summary "done" "review published; warning: review body mentions a runner-local path or env value" "$verdict" "true" "$url"
  fi
}

write_summary() {
  local status="$1" reason="$2" verdict="${3:-}" published="${4:-false}" url="${5:-}"
  local out="${WORK}/job-status.md"
  {
    echo "# PR review #${PR}"
    echo
    echo "- repository: ${REPOSITORY}"
    echo "- head SHA: ${HEAD_SHA:-unknown}"
    echo "- model: ${MODEL}"
    echo "- status: ${status}"
    echo "- verdict: ${verdict:-none}"
    echo "- published: ${published}"
    echo "- review: ${url:-none}"
    echo "- reason: ${reason}"
  } > "$out"
}

finalize() {
  : "${PR:?PR is required}"
  WORK="${REVIEW_ROOT}/pr-${PR}"
  export WORK

  local status="" status_head="" stale_status=0
  if [ -f "${WORK}/job-status.md" ]; then
    status="$(sed -n 's/^- status: //p' "${WORK}/job-status.md" | head -1)"
    status_head="$(sed -n 's/^- head SHA: //p' "${WORK}/job-status.md" | head -1)"
  fi
  if [ -n "${HEAD_SHA:-}" ] && [ -n "$status_head" ] && [ "$status_head" != "$HEAD_SHA" ]; then
    if [ -n "$status" ] || [ -f "${WORK}/agent-summary.md" ]; then
      say "ignoring job artifacts from a different head"
      stale_status=1
    fi
    status=""
  fi

  # A skipped run is a deliberate no-op, not a crash, so it does not get the incomplete notice.
  if [ "$status" != "done" ] && [ "$status" != "skipped" ]; then
    local existing=""
    if [ -n "${HEAD_SHA:-}" ]; then
      local reviews_out=""
      if reviews_out="$(gh api --paginate "repos/${REPOSITORY}/pulls/${PR}/reviews" \
        --jq ".[] | select(.user.login == \"${BOT_LOGIN}\" and .commit_id == \"${HEAD_SHA}\") | .html_url" 2> /dev/null)"; then
        existing="$(printf '%s\n' "$reviews_out" | grep -v '^$' | tail -1 || true)"
      else
        say "could not query reviews for PR #${PR}; posting the incomplete notice"
      fi
    fi
    if [ -n "$existing" ]; then
      say "a review for ${HEAD_SHA} exists despite the run status: ${existing}"
    else
      local tail_text=""
      if [ "$stale_status" -eq 0 ] && [ -f "${WORK}/logs/tail.txt" ]; then
        tail_text="$(head -20 "${WORK}/logs/tail.txt")"
      fi
      local body
      body="$(printf '%s\nReview for head `%s` did not finish.\n\nRun: %s/%s/actions/runs/%s\nLogs stay on the runner machine; the summary is printed in the job log.\n\n```\n%s\n```\n' \
        "$INCOMPLETE_MARKER" "${HEAD_SHA:-unknown}" "$GITHUB_SERVER_URL" "$REPOSITORY" "${GITHUB_RUN_ID:-unknown}" "$tail_text")"
      printf '%s' "$body" | redact > "${RUNNER_TEMP:-/tmp}/incomplete-${PR}.md" || true
      gh api -X POST "repos/${REPOSITORY}/issues/${PR}/comments" \
        -F "body=@${RUNNER_TEMP:-/tmp}/incomplete-${PR}.md" > /dev/null || say "could not post the incomplete notice"
    fi
  fi

  local env_name="cache-dit-pr-${PR}"
  if command -v conda > /dev/null 2>&1 && conda env list | awk '{print $1}' | grep -qx "$env_name"; then
    say "removing the temporary review env"
    conda env remove -y -n "$env_name" > /dev/null 2>&1 || say "failed to remove ${env_name}"
  fi

  if [ "$stale_status" -eq 0 ] && [ -f "${WORK}/job-status.md" ]; then
    echo "::group::job status"
    redact < "${WORK}/job-status.md"
    echo "::endgroup::"
  fi
  if [ "$stale_status" -eq 0 ] && [ -f "${WORK}/agent-summary.md" ]; then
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
  run) run_review ;;
  *) fail "unknown mode ${MODE}" ;;
esac
