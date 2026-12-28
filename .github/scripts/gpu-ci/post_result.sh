#!/usr/bin/env bash
# Post or update the sticky GPU CI result comment on a pull request.
# Runs on ubuntu-latest with pull-requests: write; never executes PR code. Summary text
# comes from PR runtime logs, so it is sanitized and wrapped in a backtick fence
# sized larger than any backtick run inside it to block markdown/HTML injection.
set -euo pipefail

: "${GH_TOKEN:?GH_TOKEN is required}"
: "${REPOSITORY:?REPOSITORY is required}"
: "${PR:?PR is required}"
: "${GPU_RESULT:?GPU_RESULT is required}"
: "${RUN_URL:?RUN_URL is required}"
: "${HEAD_SHA:?HEAD_SHA is required}"

BOT_LOGIN="${BOT_LOGIN:-github-actions[bot]}"
BOT_LOGIN_RE='^[A-Za-z0-9_.-]+(\[bot\])?$'
if [[ ! "$BOT_LOGIN" =~ $BOT_LOGIN_RE ]]; then
  echo "error: invalid BOT_LOGIN value" >&2
  exit 1
fi

export GH_TOKEN
export GIT_TERMINAL_PROMPT=0
RESULT_MARKER="<!-- cache-dit-gpu-ci:result -->"
MAX_BODY_CHARS=60000

result_file="${RUNNER_TEMP:-/tmp}/gpu-ci-result-${PR}.md"
summary_file="${RESULTS_DIR:-}/summary.md"

{
  echo "$RESULT_MARKER"
  case "$GPU_RESULT" in
    success) echo "## GPU CI: PASS" ;;
    cancelled) echo "## GPU CI: CANCELLED (superseded or cancelled)" ;;
    *) echo "## GPU CI: FAIL" ;;
  esac
  echo
  echo "- Job result: \`${GPU_RESULT}\`"
  echo "- Commit: \`${HEAD_SHA}\`"
  echo "- Run: ${RUN_URL}"
  echo
  if [ -n "${RESULTS_DIR:-}" ] && [ -f "$summary_file" ]; then
    python3 - "$summary_file" "$MAX_BODY_CHARS" <<'PY'
import pathlib, re, sys

text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
limit = int(sys.argv[2])
text = text.replace("<!--", "< !--").replace("-->", "-- >")
if len(text) > 40000:
  text = text[:40000] + "\n... (summary truncated; see run artifacts) ...\n"
max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
fence = "`" * max(3, max_ticks + 1)
# Bound the text before printing the fence pair so the closing fence is never cut.
budget = limit - 800 - 2 * len(fence)
if 2 * len(fence) + 800 >= limit:
  print("Summary omitted from comment because of an unusually long backtick run; see run artifacts.")
else:
  if len(text) > budget:
    text = text[:budget] + "\n... (summary truncated; see run artifacts) ...\n"
  print(fence)
  print(text)
  print(fence)
PY
  else
    echo "Matrix summary was not produced (setup or build stage may have failed, or the job was cancelled). Check the workflow run logs."
  fi
} > "$result_file"

result_comment_id=""
for attempt in 1 2 3; do
  if ids_raw="$(gh api --paginate "repos/${REPOSITORY}/issues/${PR}/comments?per_page=100" \
    --jq ".[] | select((.user.login == \"${BOT_LOGIN}\") and ((.body // \"\") | contains(\"${RESULT_MARKER}\"))) | .id")"; then
    result_comment_id="$(printf '%s\n' "$ids_raw" | tail -n 1)"
    break
  fi
  result_comment_id=""
  if [ "$attempt" -eq 3 ]; then
    echo "error: could not query PR comments to locate sticky GPU CI result comment" >&2
    exit 1
  fi
  sleep 2
done
if [ -n "$result_comment_id" ]; then
  gh api -X PATCH "repos/${REPOSITORY}/issues/comments/${result_comment_id}" -F "body=@${result_file}" > /dev/null
else
  gh api -X POST "repos/${REPOSITORY}/issues/${PR}/comments" -F "body=@${result_file}" > /dev/null
fi
