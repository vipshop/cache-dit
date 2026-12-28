#!/usr/bin/env bash
# Post or update the sticky GPU CI result comment on a pull request, and complete the
# "GPU CI / matrix" Check Run created by gate.sh when CHECK_RUN_ID is set.
# Runs on ubuntu-latest with pull-requests: write and checks: write; never executes PR
# code. Summary text comes from PR runtime logs: the comment wraps it in a backtick fence
# sized larger than any backtick run inside it, and the Check Run summary escapes HTML and
# link brackets and is bounded well below the 65535-character API limit.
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
  if [[ ! "${CHECK_RUN_ID:-}" =~ ^[0-9]+$ ]]; then
    echo
    echo "- note: PR Checks entry (\`GPU CI / matrix\`) is not linked for this run; this comment is the authoritative GPU CI result."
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

if [[ "${CHECK_RUN_ID:-}" =~ ^[0-9]+$ ]]; then
  case "$GPU_RESULT" in
    success) check_conclusion="success"; check_title_prefix="GPU CI: PASS" ;;
    cancelled) check_conclusion="cancelled"; check_title_prefix="GPU CI: CANCELLED" ;;
    *) check_conclusion="failure"; check_title_prefix="GPU CI: FAIL" ;;
  esac

  completed_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  check_payload="${RUNNER_TEMP:-/tmp}/gpu-ci-check-patch-${PR}-${GITHUB_RUN_ID:-local}.json"
  min_payload="${check_payload}.minimal"
  python3 - "$summary_file" "${RESULTS_DIR:-}" "$check_conclusion" "$check_title_prefix" \
    "$HEAD_SHA" "$GPU_RESULT" "$RUN_URL" "$completed_at" "$check_payload" "$min_payload" <<'PY'
import json
import pathlib
import re
import sys

(md_path_str, results_dir, conclusion, title_prefix, head_sha, gpu_result, run_url,
 completed_at, out_path, min_path) = sys.argv[1:11]

passed = total = None
summary_json = pathlib.Path(results_dir or "") / "summary.json"
if summary_json.is_file():
  try:
    cells = json.loads(summary_json.read_text(encoding="utf-8")).get("cells", [])
    if cells:
      total = len(cells)
      passed = sum(1 for c in cells if c.get("passed"))
  except (ValueError, OSError):
    passed = total = None

title = title_prefix
if passed is not None:
  title = f"{title_prefix} ({passed}/{total} cells)"

body = ""
if md_path_str:
  md_path = pathlib.Path(md_path_str)
  if md_path.is_file():
    body = md_path.read_text(encoding="utf-8", errors="replace")
body = body.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
body = body.replace("[", "\\[").replace("]", "\\]")
if len(body) > 45000:
  body = body[:45000] + "\n... (summary truncated; see run artifacts) ...\n"

safe_sha = head_sha if re.fullmatch(r"[0-9a-fA-F]{40}", head_sha) else "unknown"
header = "\n".join([
  f"### {title}",
  "",
  f"- Commit: `{safe_sha}`",
  f"- Job result: `{gpu_result}`",
  f"- Run: {run_url}",
  "",
])
text = header + (body if body else "Matrix summary was not produced; check the workflow run logs.")
if len(text) > 60000:
  text = text[:59800] + "\n... (summary truncated; see run artifacts) ...\n"

base_payload = {
  "status": "completed",
  "conclusion": conclusion,
  "details_url": run_url,
  "completed_at": completed_at,
}
pathlib.Path(out_path).write_text(
  json.dumps({**base_payload, "output": {"title": title, "summary": text}}, ensure_ascii=False),
  encoding="utf-8")
min_output = {"title": title, "summary": "See the sticky PR result comment for the full summary."}
pathlib.Path(min_path).write_text(
  json.dumps({**base_payload, "output": min_output}, ensure_ascii=False), encoding="utf-8")
PY

  # Try full summary twice, then a tiny output payload in case a large summary body was rejected.
  check_patched=0
  payloads=("$check_payload" "$check_payload" "$min_payload")
  for idx in 0 1 2; do
    if gh api -X PATCH "repos/${REPOSITORY}/check-runs/${CHECK_RUN_ID}" \
      -H "Content-Type: application/json" --input "${payloads[$idx]}" > /dev/null; then
      check_patched=1
      break
    fi
    if [ "$idx" -lt 2 ]; then
      sleep 2
    fi
  done
  if [ "$check_patched" -ne 1 ]; then
    echo "::error::Failed to finalize GitHub Check Run ${CHECK_RUN_ID}; it may remain in_progress in PR Checks. The sticky result comment is authoritative."
    exit 1
  fi
else
  echo "::warning::CHECK_RUN_ID is empty or invalid; GPU CI result was not mirrored to a PR Check Run (sticky comment only)."
fi
