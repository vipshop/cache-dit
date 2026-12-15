#!/usr/bin/env bash
# Gate for the PR review bot: parse a PR comment, authorize the actor, dedupe by
# head SHA, and reply with an acknowledgement. Emits job outputs consumed by the
# review job. Never executes PR code.
set -euo pipefail

: "${EVENT_PATH:?EVENT_PATH is required}"
: "${EVENT_NAME:?EVENT_NAME is required}"
: "${REPOSITORY:?REPOSITORY is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"
: "${GITHUB_SERVER_URL:=https://github.com}"
: "${GITHUB_RUN_ID:=local}"

BOT_LOGIN="${BOT_LOGIN:-github-actions[bot]}"
# Only the listed maintainers may start a review; the repository variable can extend
# the list, but every actor must still be a repository admin.
ALLOWED_USERS="${ALLOWED_USERS:-DefTruth}"
ACK_MARKER="<!-- cache-dit-review-bot:ack -->"
MAX_INSTRUCTION=2000

emit() {
  local key="$1" value="$2"
  if [[ "$value" == *$'\n'* ]]; then
    { echo "${key}<<__GATE_EOF__"; printf '%s\n' "$value"; echo "__GATE_EOF__"; } >> "$GITHUB_OUTPUT"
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

# --- resolve PR number and comment metadata -----------------------------------

PR=""
BODY=""
ACTOR=""
COMMENT_URL=""

case "$EVENT_NAME" in
  issue_comment)
    if [ -z "$(jqr '.issue.pull_request.url // empty')" ]; then
      skip "comment is on a plain issue, not a pull request"
    fi
    PR="$(jqr '.issue.number // empty')"
    BODY="$(jqr '.comment.body // ""')"
    ACTOR="$(jqr '.comment.user.login // empty')"
    COMMENT_URL="$(jqr '.comment.html_url // empty')"
    ;;
  pull_request_review_comment)
    PR="$(jqr '.pull_request.number // empty')"
    BODY="$(jqr '.comment.body // ""')"
    ACTOR="$(jqr '.comment.user.login // empty')"
    COMMENT_URL="$(jqr '.comment.html_url // empty')"
    ;;
  workflow_dispatch)
    PR="${INPUT_PR:-}"
    ACTOR="$(jqr '.sender.login // empty')"
    COMMENT_URL="${GITHUB_SERVER_URL}/${REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
    ;;
  *)
    skip "unsupported event ${EVENT_NAME}"
    ;;
esac

if ! [[ "$PR" =~ ^[0-9]+$ ]]; then
  skip "no numeric PR number resolved (got '${PR}')"
fi

if [ -z "$ACTOR" ]; then
  skip "no actor resolved"
fi

# --- parse the command from the comment body ----------------------------------

COMMAND=""
INSTRUCTION=""

if [ "$EVENT_NAME" != "workflow_dispatch" ]; then
  fence=0
  while IFS= read -r line || [ -n "$line" ]; do
    if [[ "$line" =~ ^[[:space:]]*(\`\`\`|~~~) ]]; then
      fence=$((1 - fence))
      continue
    fi
    [ "$fence" -ne 0 ] && continue
    if [ -z "$COMMAND" ]; then
      if [[ "$line" =~ ^/(cache-dit-bot|cache-dit-review|cache-dit-code-review)([[:space:]]+(.*))?$ ]]; then
        COMMAND="${BASH_REMATCH[1]}"
        INSTRUCTION="${BASH_REMATCH[3]:-}"
        continue
      fi
      continue
    fi
    INSTRUCTION+=$'\n'"$line"
  done <<< "$BODY"

  if [ -z "$COMMAND" ]; then
    skip "no review command at line start"
  fi
fi

INSTRUCTION="$(trim "$INSTRUCTION")"
if [ "${#INSTRUCTION}" -gt "$MAX_INSTRUCTION" ]; then
  INSTRUCTION="${INSTRUCTION:0:$MAX_INSTRUCTION}"
  echo "instruction truncated to ${MAX_INSTRUCTION} characters"
fi

# --- authorize: allowlisted login AND repository admin ------------------------

allowed=0
IFS=', ' read -r -a allowed_names <<< "$ALLOWED_USERS"
for name in "${allowed_names[@]}"; do
  [ -z "$name" ] && continue
  if [ "${name,,}" = "${ACTOR,,}" ]; then
    allowed=1
    break
  fi
done
[ "$allowed" -eq 1 ] || skip "actor ${ACTOR} is not in the review allowlist (${ALLOWED_USERS})"

role="$(gh api "repos/${REPOSITORY}/collaborators/${ACTOR}/permission" --jq .role_name 2>/dev/null || true)"
[ "$role" = "admin" ] || skip "actor ${ACTOR} must be a repository admin (role=${role:-none})"

# --- inspect the PR -----------------------------------------------------------

info=""
for attempt in 1 2 3; do
  if info="$(gh pr view "$PR" --repo "$REPOSITORY" \
    --json state,isDraft,isCrossRepository,headRefOid,author \
    --jq '[.state, (.isDraft|tostring), (.isCrossRepository|tostring), .headRefOid, .author.login] | @tsv')"; then
    break
  fi
  if [ "$attempt" -eq 3 ]; then
    echo "error: could not read PR #${PR} after 3 attempts" >&2
    exit 1
  fi
  sleep 2
done
IFS=$'\t' read -r pr_state pr_draft pr_fork pr_sha pr_author <<< "$info"

case "$pr_state" in
  OPEN) ;;
  *) skip "PR #${PR} is ${pr_state}" ;;
esac

if [ "$pr_draft" = "true" ]; then
  skip "PR #${PR} is a draft"
fi

# Fork PRs are allowed: an allowlisted repository admin is the trust anchor for
# executing external code on the self-hosted runner. Log it so the run is auditable.
if [ "$pr_fork" = "true" ]; then
  echo "PR #${PR} comes from a fork; continuing because an allowlisted admin triggered the review"
fi

# --- dedupe: a conclusion review for this exact head SHA already exists -------

existing_url="$(gh api --paginate "repos/${REPOSITORY}/pulls/${PR}/reviews" \
  --jq ".[] | select(.user.login == \"${BOT_LOGIN}\" and .commit_id == \"${pr_sha}\" and (.state == \"APPROVED\" or .state == \"CHANGES_REQUESTED\" or (.state == \"COMMENTED\" and ((.body // \"\") | contains(\"## Validation\"))))) | .html_url" \
  | grep -v '^$' | tail -1 || true)"

if [ -n "$existing_url" ]; then
  skip "head ${pr_sha} already has a conclusion review: ${existing_url}"
fi

# --- acknowledge on the PR ----------------------------------------------------

ack_file="${RUNNER_TEMP:-/tmp}/pr-review-ack-${PR}.md"
{
  echo "$ACK_MARKER"
  echo "Review requested for head \`${pr_sha}\` by @${ACTOR}."
  echo
  echo "- trigger: \`${COMMAND:-workflow_dispatch}\`"
  echo "- comment: ${COMMENT_URL}"
  echo "- run: ${GITHUB_SERVER_URL}/${REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
  echo
  echo "One review runs per PR at a time. Text after the command is treated as review focus hints only; it cannot change permissions or skip validation."
} > "$ack_file"

ack_id="$(gh api --paginate "repos/${REPOSITORY}/issues/${PR}/comments" \
  --jq ".[] | select(.user.login == \"${BOT_LOGIN}\" and ((.body // \"\") | contains(\"${ACK_MARKER}\"))) | .id" \
  | grep -v '^$' | tail -1 || true)"

if [ -n "$ack_id" ]; then
  gh api -X PATCH "repos/${REPOSITORY}/issues/comments/${ack_id}" -F "body=@${ack_file}" > /dev/null
else
  gh api -X POST "repos/${REPOSITORY}/issues/${PR}/comments" -F "body=@${ack_file}" > /dev/null
fi

emit run true
emit pr "$PR"
emit sha "$pr_sha"
emit actor "$ACTOR"
emit instruction "$INSTRUCTION"
echo "queued review for PR #${PR} at ${pr_sha}"
