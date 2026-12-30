"""Run the FLUX.1-dev and Qwen-Image-2.1 GPU CI matrix via the `cache_dit.generate` CLI.

Each cell is executed by invoking `python -m cache_dit.generate ...` directly (no custom
worker wrappers or hand-built rank environments). Multi-GPU cells pass `--parallel-config
'ulysses=2'` and use the CLI's default launcher, which runs on Ray workers.

Cells per model:
  1. baseline (single GPU, bf16, uncached)
  2. ulysses2_baseline (2 GPUs, bf16, Ulysses=2, uncached, no compile, no quant)
  3. cache (single GPU, bf16, DBCache; v1 by default, --cache-config override respected)
  4. cache_v2 (single GPU, bf16, non-auto DBCache mode=v2)
  5. auto_v2 (single GPU, bf16, auto=true with DBCache mode=v2)
  6. fp8_compile (single GPU, torchao float8_per_row + transformer compile)
  7. ulysses2_cache_fp8_compile (2 GPUs, Ulysses=2 + DBCache + torchao float8_per_row + compile)
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

MODEL_SPECS = {
  "flux": {
    "selector": "flux",
    "dirname": "FLUX.1-dev",
    "env_var": "FLUX_DIR",
  },
  "qwen_image_21": {
    "selector": "qwen_image_21",
    "dirname": "Qwen-Image-2.1",
    "env_var": "QWEN_IMAGE_21_DIR",
  },
}

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
RAY_PREFIX_RE = re.compile(r"^\([^()]*\bpid=\d+\)\s+")
RANK_PREFIX_RE = re.compile(r"^\[rank(\d+)\]:\s*")
LOG_DECORATION_RE = re.compile(r"^(?:\[[^\]]*\]\s*)+")
OPT_RE = re.compile(r"Optimization:\s*([^\s]+)")
TIME_RE = re.compile(r"Inference Time:\s*([0-9.]+)s")
S_TAG_RE = re.compile(r"(?:^|_)S(\d+)(?:_|$)")
COMPILE_LOG_LINE = "Compiling repeated blocks in transformer"
V2_TAG_RE = re.compile(r"(?:^|_)V2(?:_|$)")
V2_ACTIVE_TEXT = "Cache V2 active on "
V2_STATS_TEXT = "Cache V2 Stats:"
V2_STATS_CTX_RE = re.compile(r"\bcontext=([^,\s]+)")
V2_DISPATCH_RE = re.compile(r"\bdispatch_blocks=(\d+)")
V2_COMPUTE_RE = re.compile(r"\bcompute_blocks=(\d+)")
V2_CACHED_STEPS_RE = re.compile(r"\bcached_steps=(\d+)")
AUTO_STACK_RE = re.compile(r"Auto selected stack '([^']+)':")
MIN_IMAGE_STD = 2.0


class _AbortMatrix(Exception):
  """Raised on SIGTERM/SIGINT to unwind the active CLI subprocess and write summary."""


def parse_args():
  """Parse CLI options for the matrix runner.

  :returns: Parsed argument namespace.
  """
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--python",
                      default=os.environ.get("PYTHON_BIN", sys.executable),
                      help="Python interpreter of the gpu-ci environment.")
  parser.add_argument("--out-dir",
                      default=os.environ.get("RESULTS_DIR", ""),
                      help="Directory for logs, PNGs, summary.json and summary.md.")
  parser.add_argument("--gpus",
                      default=os.environ.get("GPUS", "0,1"),
                      help="Two comma-separated physical GPU indices, e.g. 0,1.")
  parser.add_argument("--hf-models",
                      default=os.environ.get("GPU_CI_HF_MODELS",
                                             "/workspace/dev/vipshop/hf_models"),
                      help="Root directory containing FLUX.1-dev and Qwen-Image-2.1.")
  parser.add_argument("--models",
                      default="flux,qwen_image_21",
                      help="Comma-separated subset of model keys to run (default: both).")
  parser.add_argument(
    "--cache-config",
    default="DBCache",
    help="Base --cache-config for cache cells (cache uses it verbatim; cache_v2/auto_v2 "
    "override mode/auto keys while keeping other keys).")
  parser.add_argument("--deadline-min",
                      type=float,
                      default=240.0,
                      help="Global wall-clock budget in minutes for all cells.")
  parser.add_argument("--min-psnr-ulysses-baseline", type=float, default=20.0)
  parser.add_argument("--min-psnr-cache", type=float, default=24.0)
  parser.add_argument("--min-psnr-fp8-compile", type=float, default=18.0)
  parser.add_argument("--min-psnr-ulysses-combo", type=float, default=17.0)
  parser.add_argument("--min-ssim-ulysses-baseline", type=float, default=0.85)
  parser.add_argument("--min-ssim-cache", type=float, default=0.85)
  parser.add_argument("--min-ssim-fp8-compile", type=float, default=0.82)
  parser.add_argument("--min-ssim-ulysses-combo", type=float, default=0.82)
  return parser.parse_args()


def compute_psnr(img_a, img_b):
  """Compute PSNR in dB with peak=255 between two equally sized RGB uint8 arrays.

  :param img_a: Reference RGB array of shape (H, W, 3), dtype uint8.
  :param img_b: Candidate RGB array of shape (H, W, 3), dtype uint8.
  :returns: PSNR in dB (``inf`` when bit-identical).
  """
  import numpy as np

  a = img_a.astype(np.float64)
  b = img_b.astype(np.float64)
  mse = float(np.mean((a - b) ** 2))
  if mse == 0.0:
    return math.inf
  return 10.0 * math.log10((255.0 ** 2) / mse)


def compute_ssim(img_a, img_b):
  """Compute SSIM via scikit-image.

  :param img_a: Reference RGB array of dtype uint8.
  :param img_b: Candidate RGB array of dtype uint8.
  :returns: SSIM float.
  """
  from skimage.metrics import structural_similarity
  return float(structural_similarity(img_a, img_b, channel_axis=2, data_range=255))


def strip_log_prefix(raw_line):
  """Strip optional Ray `(DiTWorker ...)` and `[ts] [Cache-DiT]` prefixes from one line.

  :param raw_line: Raw log line (ANSI already removed).
  :returns: Tuple of `(is_rank0_line, stripped_body)`.
  """
  line = RAY_PREFIX_RE.sub("", raw_line.lstrip(), count=1)
  rank_m = RANK_PREFIX_RE.match(line)
  if rank_m:
    if int(rank_m.group(1)) != 0:
      return False, ""
    line = RANK_PREFIX_RE.sub("", line)
  return True, LOG_DECORATION_RE.sub("", line)


def parse_log_metrics(log_path):
  """Parse Optimization tag, inference time, cache steps and compile logs from a cell log.

  Handles Ray worker prefixes (`(DiTWorker pid=...) `), cache-dit logger prefixes
  (`[MM-DD HH:MM:SS] [Cache-DiT] `), ANSI escapes and optional `[rankN]:` prefixes.
  Summary fields are taken from rank-0 lines; Ray + cache-dit already filters non-rank0
  `[Cache-DiT]` logs by default (`CACHE_DIT_FORCE_ONLY_RANK0_LOGGING=1`).

  :param log_path: Path to the cell's combined stdout/stderr log file.
  :returns: Dictionary with parsed fields.
  """
  text = Path(log_path).read_text(encoding="utf-8", errors="replace")
  clean = ANSI_RE.sub("", text)
  opt_tags = []
  times = []
  cache_steps_rows = []
  compile_log_lines = 0
  in_cache_table = False
  v2_active_count = 0
  v2_stats_contexts = set()
  v2_skipping_contexts = set()
  auto_selected_stacks = []

  for raw_line in clean.splitlines():
    is_rank0, body = strip_log_prefix(raw_line)
    if COMPILE_LOG_LINE in raw_line:
      compile_log_lines += 1
    if not is_rank0:
      continue

    opt_m = OPT_RE.search(body)
    if opt_m:
      opt_tags.append(opt_m.group(1))
    time_m = TIME_RE.search(body)
    if time_m:
      times.append(float(time_m.group(1)))
    if V2_ACTIVE_TEXT in body:
      v2_active_count += 1
    if V2_STATS_TEXT in body:
      ctx_m = V2_STATS_CTX_RE.search(body)
      if ctx_m:
        ctx_name = ctx_m.group(1)
        v2_stats_contexts.add(ctx_name)
        dispatch_m = V2_DISPATCH_RE.search(body)
        compute_m = V2_COMPUTE_RE.search(body)
        cached_m = V2_CACHED_STEPS_RE.search(body)
        if dispatch_m and compute_m and cached_m:
          if int(cached_m.group(1)) > 0 and int(compute_m.group(1)) < int(dispatch_m.group(1)):
            v2_skipping_contexts.add(ctx_name)
    auto_m = AUTO_STACK_RE.search(body)
    if auto_m and auto_m.group(1) not in auto_selected_stacks:
      auto_selected_stacks.append(auto_m.group(1))

    stripped = body.strip()
    if "| Cache Steps |" in stripped:
      in_cache_table = True
      continue
    if in_cache_table:
      if not stripped.startswith("|"):
        in_cache_table = False
      elif set(stripped) <= set("|- "):
        continue
      else:
        first_cell = stripped.split("|")[1].strip()
        if first_cell.isdigit():
          cache_steps_rows.append(int(first_cell))
        in_cache_table = False

  opt_tag = opt_tags[-1] if opt_tags else ""
  s_matches = S_TAG_RE.findall(opt_tag)
  max_cached = max(cache_steps_rows) if cache_steps_rows else None

  return {
    "optimization": opt_tag,
    "inference_time_s": times[-1] if times else None,
    "cache_steps": max_cached,
    "s_tag_steps": max((int(x) for x in s_matches), default=None),
    "compile_log_lines": compile_log_lines,
    "v2_active_count": v2_active_count,
    "v2_stats_contexts": sorted(v2_stats_contexts),
    "v2_skipping_contexts": sorted(v2_skipping_contexts),
    "auto_selected_stacks": auto_selected_stacks,
  }


def with_cache_overrides(cache_config, mode=None, auto=None):
  """Return a `--cache-config` string with `mode` and/or `auto` keys replaced.

  A bare first entry such as ``DBCache`` or ``SeaCache`` becomes ``type=<entry>``. Existing
  `mode=`/`auto=` keys (case-insensitive) are replaced once and deduplicated so the output
  never carries repeated `mode` or `auto` entries.

  :param cache_config: Base ``--cache-config`` string.
  :param mode: Optional `mode` value to force (for example ``"v2"``).
  :param auto: Optional `auto` value to force (for example ``"true"`` or ``"false"``).
  :returns: Comma-joined ``--cache-config`` string.
  """
  tokens = [tok.strip() for tok in cache_config.split(",") if tok.strip()]
  if tokens and "=" not in tokens[0]:
    tokens[0] = f"type={tokens[0]}"
  for key, value in (("mode", mode), ("auto", auto)):
    if value is None:
      continue
    new_tokens = []
    replaced = False
    for tok in tokens:
      tok_key = tok.split("=", 1)[0].strip().lower()
      if tok_key == key:
        if not replaced:
          new_tokens.append(f"{key}={value}")
          replaced = True
        continue
      new_tokens.append(tok)
    if not replaced:
      new_tokens.append(f"{key}={value}")
    tokens = new_tokens
  return ",".join(tokens)


def _cache_config_is_v2(cache_config):
  """Return whether an explicit `mode=` key in `--cache-config` selects v2.

  Only explicit ``mode=`` keys are inspected; an omitted `mode` returns `False` even when
  `auto=true` is set (the GPU CI `cache` cell is pinned to v1 by default).

  :param cache_config: ``--cache-config`` string.
  :returns: `True` when an explicit `mode` key is `v2` or `block`, otherwise `False`.
  """
  for tok in cache_config.split(","):
    if "=" in tok:
      key, value = tok.split("=", 1)
      if key.strip().lower() == "mode" and value.strip().lower() in ("v2", "block"):
        return True
  return False


def _cache_config_auto(cache_config):
  """Return whether an explicit `auto=true` key is present in `--cache-config`.

  :param cache_config: ``--cache-config`` string.
  :returns: `True` when an explicit `auto` key is set to a truthy word, otherwise `False`.
  """
  for tok in cache_config.split(","):
    if "=" in tok:
      key, value = tok.split("=", 1)
      if key.strip().lower() == "auto" and value.strip().lower() in ("1", "true", "yes", "on"):
        return True
  return False


def _context_matches_stack(ctx, stack_name):
  """Return whether a v2 context name belongs to a stack (`<stack>_<numeric_id>`).

  Context names are generated as ``f"{stack_name}_{hash(id(blocks))}"``, so splitting at
  the last underscore avoids `blocks` matching `blocks_2_123`.

  :param ctx: Context name from a `Cache V2 Stats` line.
  :param stack_name: Stack name from an `Auto selected stack` line.
  :returns: `True` when `ctx` has the exact `<stack_name>_<digits>` shape.
  """
  stem, sep, suffix = ctx.rpartition("_")
  return bool(sep and suffix.isdigit() and stem == stack_name)


def build_cells(g0, g1, cache_config, args):
  """Build the ordered 7-cell specification list for one model.

  :param g0: First physical GPU index string.
  :param g1: Second physical GPU index string.
  :param cache_config: Base value for ``--cache-config``.
  :param args: Parsed argument namespace carrying thresholds.
  :returns: List of cell specification dicts.
  """
  cache_is_v2 = _cache_config_is_v2(cache_config)
  cache_forbid_auto = not _cache_config_auto(cache_config)
  return [
    {
      "kind": "baseline",
      "gpus": g0,
      "dual": False,
      "extra": [],
      "ref": None,
      "min_psnr": None,
      "min_ssim": None,
      "expect_cache": False,
      "expect_compile": False,
      "expect_v2": False,
      "expect_auto": False,
      "forbid_auto": True,
      "require_opt_contains": [],
      "require_opt_absent": ["DBCache", "Ulysses2", "float8_per_row"],
      "timeout_s": 20 * 60,
    },
    {
      "kind": "ulysses2_baseline",
      "gpus": f"{g0},{g1}",
      "dual": True,
      "extra": ["--parallel-config", "ulysses=2"],
      "ref": "baseline",
      "min_psnr": args.min_psnr_ulysses_baseline,
      "min_ssim": args.min_ssim_ulysses_baseline,
      "expect_cache": False,
      "expect_compile": False,
      "expect_v2": False,
      "expect_auto": False,
      "forbid_auto": True,
      "require_opt_contains": ["Ulysses2"],
      "require_opt_absent": ["DBCache", "float8_per_row"],
      "timeout_s": 20 * 60,
    },
    {
      "kind": "cache",
      "gpus": g0,
      "dual": False,
      "extra": ["--cache-config", cache_config],
      "ref": "baseline",
      "min_psnr": args.min_psnr_cache,
      "min_ssim": args.min_ssim_cache,
      "expect_cache": True,
      "expect_compile": False,
      "expect_v2": cache_is_v2,
      "expect_auto": False,
      "forbid_auto": cache_forbid_auto,
      "require_opt_contains": ["DBCache"],
      "require_opt_absent": ["float8_per_row", "Ulysses2"],
      "timeout_s": 20 * 60,
    },
    {
      "kind": "cache_v2",
      "gpus": g0,
      "dual": False,
      "extra": ["--cache-config",
                with_cache_overrides(cache_config, mode="v2", auto="false")],
      "ref": "baseline",
      "min_psnr": args.min_psnr_cache,
      "min_ssim": args.min_ssim_cache,
      "expect_cache": True,
      "expect_compile": False,
      "expect_v2": True,
      "expect_auto": False,
      "forbid_auto": True,
      "require_opt_contains": ["DBCache"],
      "require_opt_absent": ["float8_per_row", "Ulysses2"],
      "timeout_s": 20 * 60,
    },
    {
      "kind": "auto_v2",
      "gpus": g0,
      "dual": False,
      "extra": ["--cache-config",
                with_cache_overrides(cache_config, mode="v2", auto="true")],
      "ref": "baseline",
      "min_psnr": args.min_psnr_cache,
      "min_ssim": args.min_ssim_cache,
      "expect_cache": True,
      "expect_compile": False,
      "expect_v2": True,
      "expect_auto": True,
      "forbid_auto": False,
      "require_opt_contains": ["DBCache"],
      "require_opt_absent": ["float8_per_row", "Ulysses2"],
      "timeout_s": 20 * 60,
    },
    {
      "kind":
      "fp8_compile",
      "gpus":
      g0,
      "dual":
      False,
      "extra": [
        "--quantize-config",
        "float8_per_row,backend=torchao",
        "--compile-config",
        "transformer",
      ],
      "ref":
      "baseline",
      "min_psnr":
      args.min_psnr_fp8_compile,
      "min_ssim":
      args.min_ssim_fp8_compile,
      "expect_cache":
      False,
      "expect_compile":
      True,
      "expect_v2":
      False,
      "expect_auto":
      False,
      "forbid_auto":
      True,
      "require_opt_contains": ["float8_per_row"],
      "require_opt_absent": ["DBCache", "Ulysses2"],
      "timeout_s":
      40 * 60,
    },
    {
      "kind":
      "ulysses2_cache_fp8_compile",
      "gpus":
      f"{g0},{g1}",
      "dual":
      True,
      "extra": [
        "--parallel-config",
        "ulysses=2",
        "--cache-config",
        cache_config,
        "--quantize-config",
        "float8_per_row,backend=torchao",
        "--compile-config",
        "transformer",
      ],
      "ref":
      "ulysses2_baseline",
      "min_psnr":
      args.min_psnr_ulysses_combo,
      "min_ssim":
      args.min_ssim_ulysses_combo,
      "expect_cache":
      True,
      "expect_compile":
      True,
      "expect_v2":
      cache_is_v2,
      "expect_auto":
      False,
      "forbid_auto":
      cache_forbid_auto,
      "require_opt_contains": ["Ulysses2", "DBCache", "float8_per_row"],
      "require_opt_absent": [],
      "timeout_s":
      40 * 60,
    },
  ]


def evaluate_runtime_gates(cell, metrics):
  """Evaluate non-image runtime gates for one cell against parsed log metrics.

  :param cell: Cell specification dict from `build_cells`.
  :param metrics: Metrics dictionary as returned by `parse_log_metrics`.
  :returns: List of failure messages (empty when every runtime gate passes).
  """
  errors = []
  opt = metrics.get("optimization", "")
  if not opt:
    errors.append("Optimization tag not found in log")
  if cell["expect_compile"]:
    if not (opt == "C1" or opt.startswith("C1_")):
      errors.append(f"compile cell expected C1 Optimization tag, got '{opt}'")
    if metrics.get("compile_log_lines", 0) <= 0:
      errors.append("compile log line 'Compiling repeated blocks in transformer' not found")
  else:
    if not (opt == "C0" or opt.startswith("C0_")):
      errors.append(f"non-compile cell expected C0 Optimization tag, got '{opt}'")
    if metrics.get("compile_log_lines", 0) > 0:
      errors.append("non-compile cell logged transformer compilation unexpectedly")
  for token in cell["require_opt_contains"]:
    if token not in opt:
      errors.append(f"Optimization tag missing '{token}' (got '{opt}')")
  for token in cell["require_opt_absent"]:
    if token in opt:
      errors.append(f"Optimization tag unexpectedly contains '{token}' (got '{opt}')")

  cache_steps = metrics.get("cache_steps")
  if cell["expect_cache"]:
    if cache_steps is None or cache_steps <= 0:
      errors.append(f"Cache Steps not > 0 (table value={cache_steps})")
    s_tag = metrics.get("s_tag_steps")
    if s_tag is not None and s_tag <= 0:
      errors.append(f"_S tag step count not > 0 ({s_tag})")
  elif cache_steps is not None and cache_steps > 0:
    errors.append(f"non-cache cell unexpectedly cached {cache_steps} steps")

  has_v2_tag = bool(V2_TAG_RE.search(opt))
  v2_active_count = metrics.get("v2_active_count", 0)
  skipping_contexts = metrics.get("v2_skipping_contexts") or []
  stats_contexts = metrics.get("v2_stats_contexts", skipping_contexts) or []
  if cell.get("expect_v2", False):
    if not has_v2_tag:
      errors.append(f"v2 cell expected 'V2' Optimization tag segment (got '{opt}')")
    if v2_active_count <= 0:
      errors.append("v2 cell did not log 'Cache V2 active on ...' (cache v2 never activated)")
    if not skipping_contexts:
      errors.append("v2 cell showed no physical block skipping in 'Cache V2 Stats' "
                    "(need compute_blocks < dispatch_blocks with cached_steps > 0)")
    non_skipping = [ctx for ctx in stats_contexts if ctx not in skipping_contexts]
    if non_skipping:
      errors.append(
        f"v2 contexts without physical block skipping in 'Cache V2 Stats': {non_skipping}")
  else:
    if has_v2_tag:
      errors.append(f"non-v2 cell unexpectedly has 'V2' Optimization tag segment (got '{opt}')")
    if v2_active_count > 0:
      errors.append("non-v2 cell unexpectedly logged 'Cache V2 active on ...'")

  auto_stacks = metrics.get("auto_selected_stacks") or []
  if cell.get("forbid_auto", False) and auto_stacks:
    errors.append("cell with auto disabled unexpectedly logged 'Auto selected stack ...' lines")
  if cell.get("expect_auto", False):
    if not auto_stacks:
      errors.append("auto cell did not log any 'Auto selected stack ...' line")
    for stack_name in auto_stacks:
      matched = any(_context_matches_stack(ctx, stack_name) for ctx in skipping_contexts)
      if not matched:
        errors.append(
          f"auto-selected stack '{stack_name}' showed no physical block skipping in v2 stats")
  return errors


def blank_record(cell, model_key, status):
  """Create a record dict with a stable key set for skipped/error cells.

  :param cell: Cell specification dict.
  :param model_key: Model key.
  :param status: Status label string.
  :returns: Record dictionary.
  """
  return {
    "cell_id": f"{model_key}_{cell['kind']}",
    "model": model_key,
    "kind": cell["kind"],
    "gpus": cell["gpus"],
    "dual": cell["dual"],
    "ref": cell["ref"],
    "passed": False,
    "status": status,
    "returncode": None,
    "timed_out": False,
    "wall_time_s": 0.0,
    "started_at_unix": None,
    "image_path": None,
    "image_shape": None,
    "image_std": None,
    "psnr_db": None,
    "ssim": None,
    "min_psnr_db": cell["min_psnr"],
    "min_ssim": cell["min_ssim"],
    "optimization": "",
    "inference_time_s": None,
    "cache_steps": None,
    "s_tag_steps": None,
    "compile_log_lines": 0,
    "v2_active_count": 0,
    "v2_stats_contexts": [],
    "v2_skipping_contexts": [],
    "auto_selected_stacks": [],
    "errors": [],
  }


def run_cli_process(cmd, cwd, env, log_path, timeout_s):
  """Run one `python -m cache_dit.generate` CLI subprocess with timeout.

  :param cmd: Command list to execute.
  :param cwd: Working directory for the subprocess.
  :param env: Environment variables for the subprocess.
  :param log_path: Destination log file path.
  :param timeout_s: Timeout in seconds.
  :returns: Tuple of `(returncode, timed_out, wall_seconds)`.
  """
  start_mono = time.monotonic()
  timed_out = False
  with open(log_path, "w", encoding="utf-8") as log_fh:
    log_fh.write(f"# command: {' '.join(cmd)}\n")
    log_fh.write(f"# CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')} cwd={cwd}\n")
    log_fh.flush()
    proc = subprocess.Popen(
      cmd,
      cwd=str(cwd),
      env=env,
      stdout=log_fh,
      stderr=subprocess.STDOUT,
      start_new_session=True,
    )
    try:
      proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
      timed_out = True
    finally:
      if proc.poll() is None:
        try:
          os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
          try:
            proc.kill()
          except ProcessLookupError:
            pass
        proc.wait()
  wall_s = time.monotonic() - start_mono
  returncode = proc.returncode if not timed_out else -9
  return returncode, timed_out, wall_s


def run_one_cell(cell, model_key, model_dir, args, out_dir, results_by_kind, deadline):
  """Execute one cell via `python -m cache_dit.generate` and evaluate its gates.

  :param cell: Cell specification dict.
  :param model_key: Key in ``MODEL_SPECS``.
  :param model_dir: Local model directory for ``--model-path``.
  :param args: Parsed argument namespace.
  :param out_dir: Output directory for logs and PNGs.
  :param results_by_kind: Dict mapping finished cell kinds to their records.
  :param deadline: Global monotonic deadline timestamp.
  :returns: Record dictionary for this cell.
  """
  model_spec = MODEL_SPECS[model_key]
  cell_id = f"{model_key}_{cell['kind']}"
  log_path = out_dir / f"{cell_id}.log"
  png_path = out_dir / f"{cell_id}.png"
  cell_cwd = out_dir / "cwd" / cell_id
  cell_cwd.mkdir(parents=True, exist_ok=True)
  if png_path.exists():
    png_path.unlink()

  cli_args = [
    model_spec["selector"],
    "--model-path",
    str(model_dir),
    "--warmup",
    "1",
    "--repeat",
    "1",
    "--cache-summary",
    "--save-path",
    str(png_path),
    *cell["extra"],
  ]
  cmd = [args.python, "-m", "cache_dit.generate", *cli_args]

  env = os.environ.copy()
  env.pop("PYTHONPATH", None)
  env.pop("RAY_ADDRESS", None)
  env.update({
    "CUDA_VISIBLE_DEVICES": cell["gpus"],
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE", "0"),
    model_spec["env_var"]: str(model_dir),
    "PYTHONUNBUFFERED": "1",
  })

  remaining_budget = int(deadline - time.monotonic())
  effective_timeout = max(1, min(cell["timeout_s"], remaining_budget))

  print(
    f"[gpu-ci] running {cell_id} on GPUs {cell['gpus']}: python -m cache_dit.generate "
    f"{' '.join(cli_args)}",
    flush=True)
  start_wall = time.time()
  returncode, timed_out, wall_s = run_cli_process(cmd, cell_cwd, env, log_path, effective_timeout)

  errors = []
  if timed_out:
    errors.append(f"timed out after {effective_timeout}s")
  elif returncode != 0:
    errors.append(f"exit code {returncode}")

  metrics = parse_log_metrics(log_path)
  errors.extend(evaluate_runtime_gates(cell, metrics))

  png_ok = False
  shape = None
  std_val = None
  psnr = None
  ssim = None
  if not png_path.is_file() or png_path.stat().st_size == 0:
    errors.append("output PNG missing or empty")
  else:
    try:
      import numpy as np
      from PIL import Image

      with Image.open(png_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
      shape = [int(arr.shape[1]), int(arr.shape[0])]
      png_ok = shape[0] > 0 and shape[1] > 0
      if not png_ok:
        errors.append(f"invalid PNG dimensions: {shape}")
      else:
        std_val = float(arr.std())
        if std_val < MIN_IMAGE_STD:
          errors.append(
            f"image pixel std {std_val:.2f} below floor {MIN_IMAGE_STD} (degenerate image)")
      if cell["ref"] is not None:
        ref_rec = results_by_kind[cell["ref"]]
        if ref_rec["image_path"] is None:
          errors.append(f"reference image from {cell['ref']} unavailable")
        else:
          with Image.open(ref_rec["image_path"]) as ref_im:
            ref_arr = np.asarray(ref_im.convert("RGB"), dtype=np.uint8)
          ref_shape = [int(ref_arr.shape[1]), int(ref_arr.shape[0])]
          if shape != ref_shape:
            errors.append(f"PNG size {shape} differs from reference {ref_shape}")
          else:
            psnr = compute_psnr(ref_arr, arr)
            ssim = compute_ssim(ref_arr, arr)
            if cell["min_psnr"] is not None and psnr < cell["min_psnr"]:
              errors.append(f"PSNR {psnr:.2f} dB below floor {cell['min_psnr']:.2f} dB")
            if cell["min_ssim"] is not None and ssim < cell["min_ssim"]:
              errors.append(f"SSIM {ssim:.4f} below floor {cell['min_ssim']:.4f}")
    except Exception as exc:
      errors.append(f"image verification failed: {type(exc).__name__}: {exc}")

  passed = not errors
  rec = blank_record(cell, model_key, "pass" if passed else "fail")
  rec.update({
    "passed": passed,
    "returncode": returncode,
    "timed_out": timed_out,
    "wall_time_s": round(wall_s, 2),
    "started_at_unix": round(start_wall, 1),
    "image_path": str(png_path) if png_ok else None,
    "image_shape": shape,
    "image_std": round(std_val, 2) if std_val is not None else None,
    "psnr_db": psnr,
    "ssim": ssim,
    "errors": errors,
    **metrics,
  })
  return rec


def format_float(value, digits=2):
  """Format optional float metric for markdown tables.

  :param value: Numeric value or ``None``.
  :param digits: Decimal places.
  :returns: Formatted string.
  """
  if value is None:
    return "-"
  if isinstance(value, float):
    if math.isnan(value):
      return "-"
    if math.isinf(value):
      return "inf" if value > 0 else "-inf"
  return f"{value:.{digits}f}"


def _json_safe(value):
  """Convert non-finite floats so summary.json is strict RFC 8259 JSON.

  :param value: Arbitrary nested dict/list/float structure from cell records.
  :returns: Structure with `inf`/`-inf` strings for infinities and ``None`` for NaN.
  """
  if isinstance(value, float):
    if math.isnan(value):
      return None
    if math.isinf(value):
      return "inf" if value > 0 else "-inf"
    return value
  if isinstance(value, dict):
    return {k: _json_safe(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_json_safe(v) for v in value]
  return value


def _inline_code(text, escape_pipe=False):
  """Wrap untrusted text in a single-line CommonMark inline code span.

  Log-derived values sit inside ``<code>`` on GitHub, so HTML tags, links and
  ``@mentions`` in them stay literal text instead of rendering as active markup.

  :param text: Raw text, possibly containing backticks, HTML or newlines.
  :param escape_pipe: Escape ``|`` for use inside a GFM table row.
  :returns: Inline code span string that renders as literal text.
  """
  clean = re.sub(r"[\x00-\x1f\x7f]", "", " ".join(str(text).split())) or "-"
  max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", clean)), default=0)
  if escape_pipe:
    clean = clean.replace("|", "\\|")
  ticks = "`" * (max_ticks + 1)
  if clean.startswith("`") or clean.endswith("`"):
    return f"{ticks} {clean} {ticks}"
  return f"{ticks}{clean}{ticks}"


def write_summary(records, out_dir, context):
  """Write summary.json and summary.md for all executed/planned cells.

  :param records: List of cell record dictionaries.
  :param out_dir: Output directory.
  :param context: Metadata dictionary for run context.
  """
  all_passed = bool(records) and all(r["passed"] for r in records)
  payload = _json_safe({"passed": all_passed, "context": context, "cells": records})
  (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")

  lines = [
    f"### GPU CI matrix — {'PASS' if all_passed else 'FAIL'}",
    "",
    f"- Context: {_inline_code(context)}",
    "- All cells run `python -m cache_dit.generate` directly; Ulysses 2 uses the default Ray worker launcher.",
    "- PSNR uses peak=255; `vs` is the reference row (`base` = 1-GPU baseline, `u2base` = Ulysses2 bf16 baseline).",
    "- `Speedup` is vs the 1-GPU baseline and reported for information only (not a gate).",
    "",
    "| Model | Cell | GPUs | Result | Infer (s) | Speedup | Cache Steps | PSNR (dB) | SSIM | vs |",
    "|---|---|---|---|---:|---:|---:|---:|---:|---|",
  ]
  by_key = {(r["model"], r["kind"]): r for r in records}
  detail_rows = []
  for r in records:
    base_rec = by_key.get((r["model"], "baseline"))
    speedup = "-"
    if (base_rec and base_rec.get("inference_time_s") and r.get("inference_time_s")):
      speedup = f"{base_rec['inference_time_s'] / r['inference_time_s']:.2f}x"
    vs = "-"
    if r["ref"] == "baseline":
      vs = "base"
    elif r["ref"] == "ulysses2_baseline":
      vs = "u2base"
    cs = "-" if r.get("cache_steps") is None else str(r["cache_steps"])
    lines.append(f"| {r['model']} | {r['kind']} | {r['gpus']} | {r['status']} | "
                 f"{format_float(r.get('inference_time_s'))} | {speedup} | {cs} | "
                 f"{format_float(r['psnr_db'])} | {format_float(r['ssim'], 4)} | {vs} |")
    if r["errors"]:
      details = _inline_code("; ".join(r["errors"])[:300], escape_pipe=True)
    else:
      details = f"opt={_inline_code(str(r['optimization'])[:300], escape_pipe=True)}"
    detail_rows.append(f"| {r['cell_id']} | {details} |")
  lines += [
    "",
    "#### Cell details",
    "",
    "| Cell | Details |",
    "|---|---|",
    *detail_rows,
  ]
  (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
  """Run the configured model/cell matrix and exit non-zero if any cell fails."""
  args = parse_args()
  if not args.out_dir:
    raise SystemExit("error: --out-dir (or RESULTS_DIR) is required")
  if not (os.path.isfile(args.python) and os.access(args.python, os.X_OK)):
    raise SystemExit(f"error: --python is missing or not executable: {args.python!r}")
  gpu_parts = args.gpus.split(",")
  if len(gpu_parts) != 2 or gpu_parts[0] == gpu_parts[1] or not all(p.isdigit() for p in gpu_parts):
    raise SystemExit(f"error: --gpus must be two distinct integers like 0,1 (got {args.gpus!r})")
  g0, g1 = gpu_parts[0], gpu_parts[1]

  models = [m.strip() for m in args.models.split(",") if m.strip()]
  if not models:
    raise SystemExit("error: no models selected")
  for m in models:
    if m not in MODEL_SPECS:
      raise SystemExit(f"error: unknown model key '{m}' (choices: {sorted(MODEL_SPECS)})")
  for m in models:
    model_dir = Path(args.hf_models).resolve() / MODEL_SPECS[m]["dirname"]
    if not model_dir.is_dir() or not (model_dir / "model_index.json").is_file():
      raise SystemExit(f"error: local model checkpoint not found or incomplete: {model_dir}")

  out_dir = Path(args.out_dir).resolve()
  out_dir.mkdir(parents=True, exist_ok=True)

  nccl_p2p = os.environ.get("NCCL_P2P_DISABLE", "0")
  context = (f"gpus={args.gpus}, hf_models={args.hf_models}, "
             f"cache_config={args.cache_config!r}, NCCL_P2P_DISABLE={nccl_p2p}")
  deadline = time.monotonic() + args.deadline_min * 60.0

  def _on_signal(signum, _frame):
    raise _AbortMatrix(f"received signal {signum}")

  signal.signal(signal.SIGTERM, _on_signal)
  signal.signal(signal.SIGINT, _on_signal)

  records = []
  interrupted = None
  try:
    for model_key in models:
      model_dir = Path(args.hf_models).resolve() / MODEL_SPECS[model_key]["dirname"]
      cells = build_cells(g0, g1, args.cache_config, args)
      results_by_kind = {}
      for cell in cells:
        if time.monotonic() >= deadline - 60.0:
          rec = blank_record(cell, model_key, "skipped_deadline")
          rec["errors"] = ["global matrix deadline exhausted before this cell could start"]
          results_by_kind[cell["kind"]] = rec
          records.append(rec)
          write_summary(records, out_dir, context)
          continue

        try:
          rec = run_one_cell(cell, model_key, model_dir, args, out_dir, results_by_kind, deadline)
        except _AbortMatrix:
          raise
        except Exception as exc:
          rec = blank_record(cell, model_key, "error")
          rec["errors"] = [f"unhandled cell error: {type(exc).__name__}: {exc}"]
        results_by_kind[cell["kind"]] = rec
        records.append(rec)
        write_summary(records, out_dir, context)
        print(
          f"[gpu-ci] {rec['cell_id']}: {rec['status']} "
          f"(infer={format_float(rec.get('inference_time_s'))}s, "
          f"cache_steps={rec.get('cache_steps')}, psnr={format_float(rec['psnr_db'])} dB, "
          f"errors={rec['errors']})",
          flush=True)
  except _AbortMatrix as exc:
    interrupted = str(exc)
  finally:
    if interrupted is not None:
      seen = {(r["model"], r["kind"]) for r in records}
      for model_key in models:
        for cell in build_cells(g0, g1, args.cache_config, args):
          if (model_key, cell["kind"]) not in seen:
            rec = blank_record(cell, model_key, "aborted")
            rec["errors"] = [f"matrix aborted: {interrupted}"]
            records.append(rec)
    write_summary(records, out_dir, context)

  if interrupted is not None:
    print(f"[gpu-ci] aborted: {interrupted}", flush=True)
  print((out_dir / "summary.md").read_text(encoding="utf-8"), flush=True)
  ok = bool(records) and not interrupted and all(r["passed"] for r in records)
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
