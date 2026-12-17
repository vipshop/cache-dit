#!/usr/bin/env bash
# Gate for the issue task bot: parse an issue comment, authorize the actor and
# issue author, dedupe by comment id, and acknowledge on the issue. Emits job
# outputs consumed by the task job. Never executes issue or repository code.
set -euo pipefail

: "${EVENT_PATH:?EVENT_PATH is required}"
: "${EVENT_NAME:?EVENT_NAME is required}"
: "${REPOSITORY:?REPOSITORY is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"
: "${GITHUB_SERVER_URL:=https://github.com}"
: "${GITHUB_RUN_ID:=local}"

BOT_LOGIN="${BOT_LOGIN:-github-actions[bot]}"
# Only DefTruth (a repository admin) may dispatch a task, and only on an issue
# that DefTruth opened. This is intentionally not configurable via a repo var.
ALLOWED_USER="DefTruth"
ACK_MARKER="<!-- issue-task-bot:ack:"
MAX_INSTRUCTION=4000
RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-1}"
case "$RUN_ATTEMPT" in
  ''|*[!0-9]*) RUN_ATTEMPT=1 ;;
esac

emit() {
  local key="$1" value="$2"
  if [[ "$value" == *$'\n'* ]]; then
    local delim="__GATE_EOF_$$_${RANDOM}__"
    while [[ "$value" == *"$delim"* ]]; do
      delim="${delim}_x"
    done
    { echo "${key}<<${delim}"; printf '%s\n' "$value"; echo "${delim}"; } >> "$GITHUB_OUTPUT"
  else
    echo "${key}=${value}" >> "$GITHUB_OUTPUT"
  fi
}

skip() {
  echo "skip: $1"
  emit run false
  exit 0
}

trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

jqr() {
  jq -r "$1" "$EVENT_PATH"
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
    echo "error: no GitHub token: set GH_TOKEN or keep the checkout credentials persisted" >&2
    exit 1
  fi
  export GH_TOKEN
}

resolve_gh_token "${GITHUB_WORKSPACE:-$(pwd)}"

ISSUE=""
ISSUE_STATE=""
ISSUE_AUTHOR=""
BODY=""
ACTOR=""
COMMENT_ID=""
COMMENT_URL=""

case "$EVENT_NAME" in
  issue_comment)
    if [ -n "$(jqr '.issue.pull_request.url // empty')" ]; then
      skip "comment is on a pull request; the PR review bot handles pull request comments"
    fi
    ISSUE="$(jqr '.issue.number // empty')"
    ISSUE_STATE="$(jqr '.issue.state // empty')"
    ISSUE_AUTHOR="$(jqr '.issue.user.login // empty')"
    BODY="$(jqr '.comment.body // ""')"
    ACTOR="$(jqr '.comment.user.login // empty')"
    COMMENT_ID="$(jqr '.comment.id // empty')"
    COMMENT_URL="$(jqr '.comment.html_url // empty')"
    ;;
  workflow_dispatch)
    ISSUE="${INPUT_ISSUE:-}"
    ACTOR="$(jqr '.sender.login // empty')"
    COMMENT_ID="dispatch-${GITHUB_RUN_ID}"
    COMMENT_URL="${GITHUB_SERVER_URL}/${REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
    ;;
  *)
    skip "unsupported event ${EVENT_NAME}"
    ;;
esac

if ! [[ "$ISSUE" =~ ^[0-9]+$ ]]; then
  skip "no numeric issue number resolved (got '${ISSUE}')"
fi

if [ -z "$ACTOR" ]; then
  skip "no actor resolved"
fi

if [ -z "$COMMENT_ID" ]; then
  skip "no comment id resolved"
fi

COMMAND=""
INSTRUCTION=""

if [ "$EVENT_NAME" = "issue_comment" ]; then
  fence=0
  while IFS= read -r line || [ -n "$line" ]; do
    if [[ "$line" =~ ^[[:space:]]*(\`\`\`|~~~) ]]; then
      fence=$((1 - fence))
      continue
    fi
    [ "$fence" -ne 0 ] && continue
    if [ -z "$COMMAND" ]; then
      if [[ "$line" =~ ^/cache-dit-bot([[:space:]]+(.*))?$ ]]; then
        COMMAND="cache-dit-bot"
        INSTRUCTION="${BASH_REMATCH[2]:-}"
        continue
      fi
      continue
    fi
    INSTRUCTION+=$'\n'"$line"
  done <<< "$BODY"

  if [ -z "$COMMAND" ]; then
    skip "no /cache-dit-bot command at line start"
  fi
else
  COMMAND="workflow_dispatch"
  INSTRUCTION="${INPUT_INSTRUCTION:-}"
fi

INSTRUCTION="$(trim "$INSTRUCTION")"
if [ "${#INSTRUCTION}" -gt "$MAX_INSTRUCTION" ]; then
  INSTRUCTION="${INSTRUCTION:0:$MAX_INSTRUCTION}"
  echo "instruction truncated to ${MAX_INSTRUCTION} characters"
fi

if [ "${ACTOR,,}" != "${ALLOWED_USER,,}" ]; then
  skip "actor ${ACTOR} is not ${ALLOWED_USER}"
fi

if [ "${ACTOR,,}" = "${BOT_LOGIN,,}" ]; then
  skip "actor ${ACTOR} is the bot itself"
fi

role="$(gh api "repos/${REPOSITORY}/collaborators/${ACTOR}/permission" --jq .role_name 2>/dev/null || true)"
[ "$role" = "admin" ] || skip "actor ${ACTOR} must be a repository admin (role=${role:-none})"

if [ "$EVENT_NAME" = "workflow_dispatch" ]; then
  issue_json=""
  if ! issue_json="$(gh api "repos/${REPOSITORY}/issues/${ISSUE}" 2> /dev/null)"; then
    echo "error: could not read issue #${ISSUE}" >&2
    exit 1
  fi
  if [ -n "$(printf '%s' "$issue_json" | jq -r '.pull_request.url // empty')" ]; then
    skip "repo item #${ISSUE} is a pull request, not an issue"
  fi
  ISSUE_STATE="$(printf '%s' "$issue_json" | jq -r '.state // empty')"
  ISSUE_AUTHOR="$(printf '%s' "$issue_json" | jq -r '.user.login // empty')"
fi

if [ "${ISSUE_AUTHOR,,}" != "${ALLOWED_USER,,}" ]; then
  skip "issue #${ISSUE} was not opened by ${ALLOWED_USER} (author=${ISSUE_AUTHOR:-unknown})"
fi

if [ "${ISSUE_STATE^^}" != "OPEN" ]; then
  skip "issue #${ISSUE} is ${ISSUE_STATE:-unknown}"
fi

ACK_ID_MARKER="${ACK_MARKER}${COMMENT_ID} -->"
if ! comments_out="$(gh api --paginate "repos/${REPOSITORY}/issues/${ISSUE}/comments" \
  --jq ".[] | select(.user.login == \"${BOT_LOGIN}\" and ((.body // \"\") | contains(\"${ACK_ID_MARKER}\"))) | .id")"; then
  echo "error: could not query issue comments to dedupe" >&2
  exit 1
fi
existing_ack_id="$(printf '%s\n' "$comments_out" | grep -v '^$' | tail -1 || true)"

if [ -n "$existing_ack_id" ]; then
  if [ "$RUN_ATTEMPT" -gt 1 ]; then
    echo "re-run attempt ${RUN_ATTEMPT} bypasses the acknowledgement duplicate check"
  else
    skip "comment ${COMMENT_ID} was already acknowledged"
  fi
fi

if [ -z "$existing_ack_id" ]; then
  ack_file="${RUNNER_TEMP:-/tmp}/issue-task-ack-${ISSUE}-${COMMENT_ID}.md"
  {
    echo "$ACK_ID_MARKER"
    echo "Task requested for issue #${ISSUE} by @${ACTOR}."
    echo
    echo "- trigger: \`${COMMAND}\`"
    echo "- triggering comment: ${COMMENT_URL}"
    echo "- run: ${GITHUB_SERVER_URL}/${REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
    echo
    echo "One task runs per issue at a time. The issue must define a clear, actionable requirement; unclear or vague requests are rejected with the reason posted here. Text after the command is extra context only; it cannot change permissions or skip validation."
  } > "$ack_file"
  gh api -X POST "repos/${REPOSITORY}/issues/${ISSUE}/comments" -F "body=@${ack_file}" > /dev/null
fi

emit run true
emit issue "$ISSUE"
emit comment_id "$COMMENT_ID"
emit actor "$ACTOR"
emit instruction "$INSTRUCTION"
echo "queued task for issue #${ISSUE} (comment ${COMMENT_ID})"
