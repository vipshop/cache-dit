#!/usr/bin/env bash
# Gate for /run-gpu-ci GPU CI. Runs only trusted default-branch code, parses PR comments,
# authorizes allowlisted repository admins, and emits parameters for the GPU job. Never
# checks out or executes pull request code.
set -euo pipefail
export GIT_TERMINAL_PROMPT=0

: "${EVENT_PATH:?EVENT_PATH is required}"
: "${EVENT_NAME:?EVENT_NAME is required}"
: "${REPOSITORY:?REPOSITORY is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"
: "${GITHUB_SERVER_URL:=https://github.com}"
: "${GITHUB_RUN_ID:=local}"
: "${GITHUB_RUN_ATTEMPT:=1}"

ALLOWED_USERS="${ALLOWED_USERS:-DefTruth}"
DEFAULT_GPUS="${DEFAULT_GPUS:-0,1}"
ALLOW_FORK="${ALLOW_FORK:-true}"
BOT_LOGIN="${BOT_LOGIN:-github-actions[bot]}"
ACK_MARKER="<!-- cache-dit-gpu-ci:ack -->"
CHECK_RUN_NAME="GPU CI / matrix"

emit() {
  local key="$1" value="$2"
  if [[ "$value" == *$'\n'* ]]; then
    { echo "${key}<<__GPU_CI_GATE_EOF__"; printf '%s\n' "$value"; echo "__GPU_CI_GATE_EOF__"; } >> "$GITHUB_OUTPUT"
  else
    echo "${key}=${value}" >> "$GITHUB_OUTPUT"
  fi
}

skip() {
  echo "skip: $1"
  emit run false
  exit 0
}

jqr() {
  jq -r "$1" "$EVENT_PATH"
}

PR=""
BODY=""
ACTOR="${SENDER_LOGIN:-}"
COMMENT_ID="0"
COMMENT_URL=""
RECREATE_ENV="false"
REST=""

case "$EVENT_NAME" in
  issue_comment)
    if [ -z "$(jqr '.issue.pull_request.url // empty')" ]; then
      skip "comment is on a plain issue, not a pull request"
    fi
    PR="$(jqr '.issue.number // empty')"
    BODY="$(jqr '.comment.body // ""')"
    ACTOR="$(jqr '.comment.user.login // empty')"
    COMMENT_ID="$(jqr '.comment.id // 0')"
    COMMENT_URL="$(jqr '.comment.html_url // empty')"
    ;;
  workflow_dispatch)
    PR="${INPUT_PR:-}"
    if [ -z "$ACTOR" ]; then
      ACTOR="$(jqr '.sender.login // empty' 2>/dev/null || true)"
    fi
    COMMENT_URL="${GITHUB_SERVER_URL}/${REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
    INPUT_RECREATE_ENV="${INPUT_RECREATE_ENV:-}"
    case "${INPUT_RECREATE_ENV,,}" in
      true) RECREATE_ENV="true" ;;
      false | "") RECREATE_ENV="false" ;;
      *) skip "unsupported recreate_env value: ${INPUT_RECREATE_ENV}" ;;
    esac
    ;;
  *)
    skip "unsupported event ${EVENT_NAME}"
    ;;
esac

if [ "$EVENT_NAME" = "issue_comment" ]; then
  fence=0
  command_found=0
  while IFS= read -r line || [ -n "$line" ]; do
    if [[ "$line" =~ ^[[:space:]]*(\`\`\`|~~~) ]]; then
      fence=$((1 - fence))
      continue
    fi
    [ "$fence" -ne 0 ] && continue
    if [[ "$line" =~ ^/run-gpu-ci([[:space:]]+(.*))?$ ]]; then
      command_found=1
      REST="${BASH_REMATCH[2]:-}"
      break
    fi
  done <<< "$BODY"

  if [ "$command_found" -ne 1 ]; then
    skip "no /run-gpu-ci command at line start outside fenced code blocks"
  fi

  while read -r tok; do
    if [ "$tok" = "--recreate-env" ]; then
      RECREATE_ENV="true"
    elif [ -n "$tok" ]; then
      echo "warning: ignoring unrecognized /run-gpu-ci argument '$tok'" >&2
    fi
  done < <(printf '%s\n' "$REST" | tr '[:space:]' '\n')
fi

if ! [[ "$COMMENT_ID" =~ ^[0-9]+$ ]]; then
  COMMENT_ID="0"
fi

# Authorize: allowlisted login AND current repository admin role. Both fail closed.
[ -n "$ACTOR" ] || skip "no actor resolved"
allowed=0
IFS=', ' read -r -a allowed_names <<< "$ALLOWED_USERS"
for name in "${allowed_names[@]}"; do
  [ -z "$name" ] && continue
  if [ "${name,,}" = "${ACTOR,,}" ]; then
    allowed=1
    break
  fi
done
[ "$allowed" -eq 1 ] || skip "actor ${ACTOR} is not in the GPU CI allowlist"

BOT_LOGIN_RE='^[A-Za-z0-9_.-]+(\[bot\])?$'
if [[ ! "$BOT_LOGIN" =~ $BOT_LOGIN_RE ]]; then
  echo "error: invalid BOT_LOGIN value" >&2
  exit 1
fi

role=""
perm_err="${RUNNER_TEMP:-/tmp}/gpu-ci-perm-${GITHUB_RUN_ID}.err"
for attempt in 1 2 3; do
  if role="$(gh api "repos/${REPOSITORY}/collaborators/${ACTOR}/permission" --jq .role_name 2>"$perm_err")"; then
    break
  fi
  role=""
  if [ "$attempt" -eq 3 ]; then
    echo "error: could not query collaborator permission for ${ACTOR} (failing closed):" >&2
    cat "$perm_err" >&2
    exit 1
  fi
  sleep 2
done
[ "$role" = "admin" ] || skip "actor ${ACTOR} must be a repository admin (role=${role:-none})"

GPUS="${INPUT_GPUS:-$DEFAULT_GPUS}"
if [ "$EVENT_NAME" != "workflow_dispatch" ]; then
  GPUS="$DEFAULT_GPUS"
fi
if ! [[ "$GPUS" =~ ^[0-9]+,[0-9]+$ ]] || [ "${GPUS%%,*}" = "${GPUS##*,}" ]; then
  echo "invalid gpus value '${GPUS}'; expected two distinct GPU indices like 0,1" >&2
  exit 1
fi

SHA=""
IS_FORK="false"
if [ -n "$PR" ]; then
  if ! [[ "$PR" =~ ^[0-9]+$ ]]; then
    skip "PR number must be numeric (got '${PR}')"
  fi
  info=""
  for attempt in 1 2 3; do
    if info="$(gh pr view "$PR" --repo "$REPOSITORY" \
      --json state,isCrossRepository,headRefOid \
      --jq '[.state, (.isCrossRepository|tostring), .headRefOid] | @tsv' 2>"$perm_err")"; then
      break
    fi
    info=""
    if [ "$attempt" -eq 3 ]; then
      echo "error: could not read PR #${PR} after 3 attempts:" >&2
      cat "$perm_err" >&2
      exit 1
    fi
    sleep 2
  done
  IFS=$'\t' read -r pr_state is_fork_raw pr_sha <<< "$info"
  if [ "$pr_state" != "OPEN" ]; then
    skip "PR #${PR} is ${pr_state}"
  fi
  IS_FORK="$is_fork_raw"
  if [ "$IS_FORK" = "true" ]; then
    if [ "${ALLOW_FORK,,}" != "true" ]; then
      skip "PR #${PR} is from a fork and GPU_CI_ALLOW_FORK is '${ALLOW_FORK}'"
    fi
    echo "PR #${PR} comes from a fork; continuing because an allowlisted admin triggered GPU CI"
  fi
  SHA="$pr_sha"
else
  if [ "$EVENT_NAME" != "workflow_dispatch" ]; then
    skip "no PR number resolved"
  fi
  REF="${INPUT_REF:-main}"
  if ! [[ "$REF" =~ ^[A-Za-z0-9._/-]+$ ]] || [[ "$REF" == *..* ]] || [ "${#REF}" -gt 200 ]; then
    echo "invalid ref '${REF}'" >&2
    exit 1
  fi
  REF_URL="${REF//\//%2F}"
  SHA="$(gh api "repos/${REPOSITORY}/commits/${REF_URL}" --jq .sha)"
fi

if ! [[ "$SHA" =~ ^[0-9a-f]{40}$ ]]; then
  echo "resolved SHA is not a 40-character hex commit: '${SHA}'" >&2
  exit 1
fi

# Dedupe by comment id only (re-commenting always starts a new run). UI Re-run
# (GITHUB_RUN_ATTEMPT > 1) bypasses dedupe so maintainers can retry a failed run.
if [ "$EVENT_NAME" = "issue_comment" ]; then
  bypass_dedupe=0
  if [[ "${GITHUB_RUN_ATTEMPT:-}" =~ ^[0-9]+$ ]] && [ "$GITHUB_RUN_ATTEMPT" -gt 1 ]; then
    bypass_dedupe=1
  fi
  if [ "$bypass_dedupe" -eq 0 ]; then
    bodies=""
    for attempt in 1 2 3; do
      if bodies="$(gh api --paginate "repos/${REPOSITORY}/issues/${PR}/comments?per_page=100" \
        --jq ".[] | select((.user.login == \"${BOT_LOGIN}\") and ((.body // \"\") | contains(\"${ACK_MARKER}\"))) | .body")"; then
        break
      fi
      if [ "$attempt" -eq 3 ]; then
        echo "error: could not query PR comments for dedupe; failing closed" >&2
        exit 1
      fi
      sleep 2
    done
    if printf '%s\n' "$bodies" | grep -qE "comment_id=${COMMENT_ID}([^0-9]|$)"; then
      skip "comment ${COMMENT_ID} was already queued"
    fi
  fi
fi

ack_file="${RUNNER_TEMP:-/tmp}/gpu-ci-ack-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}.md"
{
  echo "$ACK_MARKER"
  echo "comment_id=${COMMENT_ID}"
  echo "GPU CI queued by @${ACTOR} for commit \`${SHA}\`."
  echo
  echo "- PR: ${PR:-none (ref dispatch)}"
  echo "- trigger: \`${EVENT_NAME}\` (${COMMENT_URL})"
  echo "- run: ${GITHUB_SERVER_URL}/${REPOSITORY}/actions/runs/${GITHUB_RUN_ID} (attempt ${GITHUB_RUN_ATTEMPT})"
  echo "- GPUs (physical): \`${GPUS}\` (single-GPU cells use \`${GPUS%%,*}\`)"
  echo "- recreate gpu-ci env from cdit: \`${RECREATE_ENV}\`"
  echo "- note: GPU runs are serialized on a shared runner; if another GPU CI is already running, newer queued runs may supersede older queued ones. Add another \`/run-gpu-ci\` comment anytime to queue a fresh run."
  if [ "$IS_FORK" = "true" ]; then
    echo "- note: this PR head lives in a fork repository; running because an allowlisted repo admin triggered it."
  fi
} > "$ack_file"

if [ -n "$PR" ]; then
  ack_id=""
  for attempt in 1 2 3; do
    if ids_raw="$(gh api --paginate "repos/${REPOSITORY}/issues/${PR}/comments?per_page=100" \
      --jq ".[] | select((.user.login == \"${BOT_LOGIN}\") and ((.body // \"\") | contains(\"${ACK_MARKER}\"))) | .id")"; then
      ack_id="$(printf '%s\n' "$ids_raw" | tail -n 1)"
      break
    fi
    ack_id=""
    if [ "$attempt" -eq 3 ]; then
      echo "error: could not query PR comments to locate sticky ack comment" >&2
      exit 1
    fi
    sleep 2
  done
  if [ -n "$ack_id" ]; then
    gh api -X PATCH "repos/${REPOSITORY}/issues/comments/${ack_id}" -F "body=@${ack_file}" > /dev/null
  else
    gh api -X POST "repos/${REPOSITORY}/issues/${PR}/comments" -F "body=@${ack_file}" > /dev/null
  fi
fi

# Create the PR Checks entry on the PR head commit after the ack comment succeeded (an
# issue_comment workflow run itself sits on main and never enters the PR Checks list).
# Only the Actions GITHUB_TOKEN can create Check Runs (PAT/OAuth get 403). Creation is
# idempotent via external_id and fail-open: GPU CI still runs and reports in PR comments
# if this fails, and post_result.sh notes the missing Check Run in its sticky comment.
RUN_URL="${GITHUB_SERVER_URL}/${REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
CHECK_RUN_ID=""
if [ -n "$PR" ]; then
  external_id="cache-dit-gpu-ci:${GITHUB_RUN_ID}:${GITHUB_RUN_ATTEMPT}"
  started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  check_err="${RUNNER_TEMP:-/tmp}/gpu-ci-check-run-${GITHUB_RUN_ID}.err"
  check_payload="${RUNNER_TEMP:-/tmp}/gpu-ci-check-create-${GITHUB_RUN_ID}.json"
  jq -n \
    --arg name "$CHECK_RUN_NAME" \
    --arg head_sha "$SHA" \
    --arg status "in_progress" \
    --arg details_url "$RUN_URL" \
    --arg external_id "$external_id" \
    --arg started_at "$started_at" \
    --arg summary "GPU CI is running for commit ${SHA}. See ${RUN_URL}" \
    '{name: $name, head_sha: $head_sha, status: $status, details_url: $details_url, external_id: $external_id, started_at: $started_at, output: {title: "GPU CI running", summary: $summary}}' \
    > "$check_payload"

  for attempt in 1 2 3; do
    ids_out="$(gh api "repos/${REPOSITORY}/commits/${SHA}/check-runs" --method GET --paginate \
      -f "check_name=${CHECK_RUN_NAME}" -f filter=all -f per_page=100 \
      -H "Content-Type: application/json" \
      --jq ".check_runs[] | select(.external_id == \"${external_id}\") | .id" 2>"$check_err" || true)"
    CHECK_RUN_ID="${ids_out%%$'\n'*}"
    CHECK_RUN_ID="${CHECK_RUN_ID//[[:space:]]/}"
    if [ -z "$CHECK_RUN_ID" ]; then
      CHECK_RUN_ID="$(gh api "repos/${REPOSITORY}/check-runs" -X POST \
        -H "Content-Type: application/json" \
        --input "$check_payload" --jq .id 2>"$check_err" || true)"
    fi
    if [[ "$CHECK_RUN_ID" =~ ^[0-9]+$ ]]; then
      break
    fi
    CHECK_RUN_ID=""
    [ "$attempt" -lt 3 ] && sleep 2
  done

  if [[ ! "$CHECK_RUN_ID" =~ ^[0-9]+$ ]]; then
    CHECK_RUN_ID=""
    echo "::warning::Could not create GitHub Check Run '${CHECK_RUN_NAME}' on ${SHA}; GPU CI still runs and reports in PR comments."
    cat "$check_err" >&2 || true
  fi
fi

emit run true
emit pr "$PR"
emit sha "$SHA"
emit gpus "$GPUS"
emit recreate_env "$RECREATE_ENV"
emit actor "$ACTOR"
emit check_run_id "$CHECK_RUN_ID"
echo "queued GPU CI at ${SHA} on GPUs ${GPUS} (PR=${PR:-none})"
