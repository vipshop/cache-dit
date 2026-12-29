"""Verify benchmark report consistency: no T1/T2 labels, table structure, manifest and URLs.

Pure standard-library script (plus `gh` CLI when --check-live-issue is used), so it can run in
any Python environment. Run with `cdit` python or system python3.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request

FORBIDDEN_RE = re.compile(
  r"(?<![A-Za-z0-9_])T[12](?![A-Za-z0-9_])|测试\s*[12](?!\d)|Test\s*[12](?!\d)|【测试\s*[12](?!\d)")
UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
URL_RE = re.compile(r"https://raw\.githubusercontent\.com/[^\s\)\]`\"'<>，。（）]+")
ANY_URL_RE = re.compile(r"https?://[^\s\)\]`\"'<>，。（）]+")
URL_T_TOKEN_RE = re.compile(r"/t[12](?=[/._-]|$)")
BAD_FNAME_TOKEN_RE = re.compile(r"(?<![a-z0-9])t[12](?![a-z0-9])|test[12]")


def noncode_lines(body):
  """Yield (1-based line number, line) for lines outside fenced code blocks.

  :param body: Markdown document text.
  :returns: Generator of (line_number, line) tuples.
  """
  in_code = False
  for i, ln in enumerate(body.splitlines(), 1):
    if ln.lstrip().startswith("```"):
      in_code = not in_code
      continue
    if not in_code:
      yield i, ln


def check_no_t1_t2(body):
  """Check that no T1/T2 or Test1/测试1 variants appear outside fenced code blocks.

  :param body: Markdown document text.
  :returns: List of error strings (empty when clean).
  """
  errors = []
  for i, ln in noncode_lines(body):
    m = FORBIDDEN_RE.search(ln)
    if m:
      errors.append(f"line {i}: forbidden token {m.group(0)!r} in {ln[:120]}")
    for u in ANY_URL_RE.findall(ln):
      if URL_T_TOKEN_RE.search(u):
        errors.append(f"line {i}: legacy t1/t2 path segment in URL {u!r}")
  return errors


def collect_tables(body):
  """Collect contiguous markdown table blocks outside fenced code blocks.

  :param body: Markdown document text.
  :returns: List of dicts with line number, list of lines and pipe count per line.
  """
  tables = []
  cur = []
  cur_start = 0
  in_code = False
  for i, ln in enumerate(body.splitlines(), 1):
    if ln.lstrip().startswith("```"):
      in_code = not in_code
      if cur:
        tables.append((cur_start, cur))
        cur = []
        cur_start = 0
      continue
    is_row = (not in_code) and ln.lstrip().startswith("|")
    if is_row:
      if not cur:
        cur_start = i
      cur.append(ln)
    elif cur:
      tables.append((cur_start, cur))
      cur = []
  if cur:
    tables.append((cur_start, cur))
  return [{"line": s, "lines": lns} for s, lns in tables]


def check_tables(body):
  """Check consistent column counts within every table and build lookup blocks.

  :param body: Markdown document text.
  :returns: Tuple (num_tables, list_of_error_strings, list_of_table_strings).
  """
  blocks = collect_tables(body)
  errors = []
  strs = []
  for b in blocks:
    counts = [len(UNESCAPED_PIPE_RE.findall(INLINE_CODE_RE.sub("", ln))) for ln in b["lines"]]
    if len(set(counts)) != 1:
      errors.append(f"table at line {b['line']} has inconsistent pipe counts {counts}")
    strs.append("\n".join(b["lines"]))
  return len(blocks), errors, strs


def check_manifest(body, manifest, pairs, table_strs):
  """Verify every recorded figure metric label appears verbatim in paired table/note text.

  :param body: Markdown document text.
  :param manifest: Dict filename -> {pair_key, metrics} (or list of dicts with filename key).
  :param pairs: Dict pair_key -> {headers: [...], line_contains: [...]}.
  :param table_strs: Pre-extracted table strings from check_tables.
  :returns: Tuple (checked_metric_count, list_of_error_strings).
  """
  if isinstance(manifest, list):
    items = [(m.get("filename", "?"), m) for m in manifest]
  else:
    items = list(manifest.items())

  errors = []
  checked = 0
  all_nc_lines = [ln for _, ln in noncode_lines(body)]
  for fname, entry in items:
    bad_fn = BAD_FNAME_TOKEN_RE.search(fname.lower())
    if bad_fn:
      errors.append(f"{fname}: filename contains legacy t1/t2/test token {bad_fn.group(0)!r}")
    pk = entry.get("pair_key", "")
    pcfg = pairs.get(pk)
    if pcfg is None:
      errors.append(f"{fname}: pair_key {pk!r} missing from pairs config")
      continue
    pieces = []
    for h in pcfg.get("headers") or []:
      matched = [t for t in table_strs if t.lstrip().startswith(h)]
      if not matched:
        errors.append(f"{fname}: pair_key {pk!r} header prefix {h!r} matched no table")
      pieces.extend(matched)
    for sub in pcfg.get("line_contains") or []:
      hits = [ln for ln in all_nc_lines if sub in ln]
      if not hits:
        errors.append(f"{fname}: pair_key {pk!r} line_contains {sub!r} matched no line")
      pieces.extend(hits)
    ptext = "\n".join(pieces)
    for m in entry.get("metrics") or []:
      checked += 1
      if str(m) not in ptext:
        errors.append(
          f"{fname}: metric {str(m)!r} not found verbatim in pair_key {pk!r} tables/notes")
  return checked, errors


def extract_urls(body):
  """Extract unique raw.githubusercontent.com URLs from markdown text.

  :param body: Markdown document text.
  :returns: Sorted list of unique URLs.
  """
  return sorted(set(u.rstrip(".,;") for u in URL_RE.findall(body)))


def check_urls(urls, retries=4):
  """HEAD-check URLs concurrently, retrying transient CDN propagation delays.

  :param urls: Iterable of URLs to check.
  :param retries: Attempts per URL before declaring failure.
  :returns: List of (url, status_or_error) for non-200 responses.
  """

  def one(u):
    err = ""
    for _ in range(retries):
      try:
        req = urllib.request.Request(u, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
          if r.status == 200:
            return (u, 200)
          err = f"HTTP {r.status}"
      except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
      time.sleep(3)
    return (u, err)

  url_list = list(urls)
  with ThreadPoolExecutor(max_workers=8) as ex:
    res = list(ex.map(one, url_list))
  return [x for x in res if x[1] != 200]


def fetch_live_body(issue, repo):
  """Fetch the live GitHub issue body via gh CLI.

  :param issue: Issue number.
  :param repo: Repository in owner/repo format.
  :returns: Issue body string with trailing newlines stripped.
  """
  out = subprocess.run(
    ["gh", "issue", "view",
     str(issue), "--repo", repo, "--json", "body", "-q", ".body"],
    check=True,
    capture_output=True,
    text=True,
  ).stdout
  return out.rstrip("\n")


def main():
  """CLI entry point for benchmark report verification."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--body", required=True, help="Path to markdown issue/report body")
  parser.add_argument("--manifest", help="Path to labels_manifest.json produced by bench_charts.py")
  parser.add_argument("--pairs", help="Path to pair_map.json mapping pair_key to table headers")
  parser.add_argument("--check-urls",
                      action="store_true",
                      help="HEAD-check all raw.githubusercontent URLs")
  parser.add_argument("--check-live-issue",
                      type=int,
                      default=None,
                      help="Issue number to fetch and compare with --body for exact equality")
  parser.add_argument("--repo",
                      default="vipshop/cache-dit",
                      help="owner/repo for --check-live-issue")
  parser.add_argument("--require-urls",
                      action="store_true",
                      help="With --check-urls, fail when body contains zero asset URLs")
  args = parser.parse_args()

  body = Path(args.body).read_text()
  failed = False

  tok_errs = check_no_t1_t2(body)
  n_tables, tbl_errs, table_strs = check_tables(body)
  for e in tok_errs + tbl_errs:
    print(f"[FAIL] {e}")
  if tok_errs or tbl_errs:
    failed = True
  else:
    print(
      f"[ok] zero T1/T2 variants outside code blocks; {n_tables} tables have consistent columns")

  if args.manifest or args.pairs:
    if not (args.manifest and args.pairs):
      print("[FAIL] --manifest and --pairs must be provided together")
      failed = True
    else:
      manifest = json.loads(Path(args.manifest).read_text())
      pairs = json.loads(Path(args.pairs).read_text())
      checked, m_errs = check_manifest(body, manifest, pairs, table_strs)
      for e in m_errs[:30]:
        print(f"[FAIL] {e}")
      if m_errs:
        print(f"[FAIL] manifest consistency failed ({len(m_errs)} errors out of {checked} metrics)")
        failed = True
      else:
        print(
          f"[ok] manifest verified: {checked}/{checked} figure metric labels found verbatim in paired tables"
        )

  if args.check_urls:
    urls = extract_urls(body)
    if not urls:
      if args.require_urls:
        print("[FAIL] --require-urls set but body has 0 raw.githubusercontent.com URLs")
        failed = True
      else:
        print("[warn] 0 raw.githubusercontent.com URLs found; nothing to HEAD-check")
    else:
      bad = check_urls(urls)
      for u, st in bad:
        print(f"[FAIL] URL not 200 ({st}): {u}")
      if bad:
        print(f"[FAIL] URL check failed (checked {len(urls)} URLs, {len(bad)} bad)")
        failed = True
      else:
        print(f"[ok] {len(urls)} referenced asset URLs checked, all HTTP 200")

  if args.check_live_issue is not None:
    live = fetch_live_body(args.check_live_issue, args.repo)
    if live != body.rstrip("\n"):
      print(f"[FAIL] live issue #{args.check_live_issue} body differs from {args.body}")
      failed = True
    else:
      print(f"[ok] live issue #{args.check_live_issue} body matches local file byte-for-byte")

  raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
  main()
