#!/usr/bin/env python3
"""Assemble completed CFG benchmark reports and strictly paired metric inputs.

Reads results/<family>/<case_id>/<mode>/summary.json without importing Torch,
loading a model, or changing benchmark files. Writes comparisons.json,
performance.csv, performance.md and aggregate.json under --output-dir.

Example:
  python aggregate_cfg_benchmarks.py --results-dir results --output-dir evaluation \
      --reference-mode qwen=tp2 --reference-mode qwen-edit=tp2 \
      --expected-cases benchmark_cases.json --candidate-mode qwen=cfg2tp2 \
      --candidate-mode qwen-edit=cfg2tp2 --candidate-mode zimage=cfg2 \
      --candidate-mode wan-i2v=cfg2 --require-cache both

An assembled report is not an accuracy/performance acceptance decision. Failed,
running or malformed runs are retained as issues and never silently counted as
completed experiments. Metric pairs require identical run fingerprints, seed
and latent capture scope. Zero cache hits are explicitly labelled.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

_FAMILY_ALIASES = {"qwen_image": "qwen", "qwen_edit": "qwen-edit", "wan_i2v": "wan-i2v"}


def _issue(issues, severity, code, message, **context):
  issues.append(dict(severity=severity, code=code, message=message, **context))


def _mapping(values, multiple=False):
  result = {}
  for value in values:
    family, separator, mode = value.partition("=")
    if not separator or not family or not mode:
      raise ValueError("Expected family=mode, got {!r}".format(value))
    family = _FAMILY_ALIASES.get(family, family)
    if multiple:
      result.setdefault(family, []).append(mode)
    elif family in result:
      raise ValueError("Reference mode specified twice for " + family)
    else:
      result[family] = mode
  return result


def _number(value):
  return type(value) in (int, float) and math.isfinite(value)


def _cache_evidence(run, cache):
  if cache == "off":
    return {"status": "not_requested", "contexts": [], "hits_by_rank": {}}
  contexts, totals = [], {}
  ranks = run.get("ranks", [])
  if not ranks:
    return {"status": "unverified", "contexts": [], "hits_by_rank": {}}
  for rank in ranks:
    stats = rank.get("cache_stats")
    if (not isinstance(stats, dict) or not stats.get("enabled") or not stats.get("stats_available")
        or not stats.get("contexts")):
      return {"status": "unverified", "contexts": contexts, "hits_by_rank": totals}
    seen = set()
    total = 0
    for context in stats["contexts"]:
      identity = (context.get("model"), context.get("context_name"))
      if identity in seen:
        continue
      seen.add(identity)
      cached = context.get("cached_steps")
      cfg_cached = context.get("cfg_cached_steps")
      if not isinstance(cached, list) or not isinstance(cfg_cached, list):
        return {"status": "unverified", "contexts": contexts, "hits_by_rank": totals}
      total += len(cached) + len(cfg_cached)
      contexts.append(dict(context, rank=rank["rank"]))
    totals[str(rank["rank"])] = total
  return {
    "status": "observed_hits" if any(totals.values()) else "zero_hits",
    "hits_by_rank": totals,
    "contexts": contexts,
    "hit_count_unit": "sum over each rank's unique model/context step lists"
  }


def _relocated_file(value, phase_dir):
  if not isinstance(value, str) or not value:
    raise ValueError("Missing saved array artifact path.")
  path = Path(value).expanduser()
  choices = [path, phase_dir / path.name]
  if not path.is_absolute():
    choices.insert(0, phase_dir / path)
  for choice in choices:
    if choice.is_file():
      return choice.resolve()
  raise FileNotFoundError("Saved artifact missing: {} (also searched {})".format(
    value, phase_dir / path.name))


def _check_measured_run(run, world):
  if type(run.get("seed")) is not int:
    raise ValueError("Measured run has no integer seed.")
  ranks = run.get("ranks")
  if not isinstance(ranks, list) or len(ranks) != world:
    raise ValueError("Measured rank records do not match world_size.")
  if sorted(record.get("rank") for record in ranks) != list(range(world)):
    raise ValueError("Measured rank IDs are incomplete or duplicated.")
  if any(not _number(record.get("seconds")) or record["seconds"] <= 0 for record in ranks):
    raise ValueError("Measured rank latency is absent, non-finite or non-positive.")
  slowest = max(record["seconds"] for record in ranks)
  if (not _number(run.get("seconds_slowest_rank"))
      or not math.isclose(slowest, run["seconds_slowest_rank"], rel_tol=1e-9, abs_tol=1e-6)):
    raise ValueError("Reported latency is not the maximum per-rank latency.")
  if not isinstance(run.get("case_fingerprint"), str) or not run["case_fingerprint"]:
    raise ValueError("run.case_fingerprint is missing; legacy report-level guesses are not used.")
  if not isinstance(run.get("latent_scope"), str) or not run["latent_scope"]:
    raise ValueError(
      "run.latent_scope is missing; scheduler and decode-input latents cannot be mixed.")
  if run.get("all_ranks_exact_latent") is False:
    raise ValueError("Report says distributed ranks produced different final latent hashes.")
  return slowest


def _sample(report, phase, run, phase_dir, family, case_id, mode):
  artifacts = run["artifacts"]
  scope = run["latent_scope"]
  if artifacts.get("latent_scope") not in (None, scope):
    raise ValueError("Artifact latent_scope differs from measured run latent_scope.")
  return {
    "family":
    family,
    "case_id":
    case_id,
    "mode":
    mode,
    "cache":
    phase["cache"],
    "seed":
    run["seed"],
    "repeat":
    run.get("repeat"),
    "case_fingerprint":
    run["case_fingerprint"],
    "latent_scope":
    scope,
    "latent":
    str(_relocated_file(artifacts.get("latent_npy"), phase_dir)),
    "pixels":
    str(_relocated_file(artifacts.get("pixels_npz", artifacts.get("raw_pixels")), phase_dir)),
    "pixels_key":
    artifacts.get("pixels_key", artifacts.get("raw_key")),
    "measurement_scope":
    report.get("case", {}).get("scope"),
    "source_report":
    str(phase_dir.parent / "summary.json"),
    "cache_evidence":
    _cache_evidence(run, phase["cache"]),
  }


def collect(results_dir, issues):
  rows, samples = [], {}
  paths = sorted(results_dir.rglob("summary.json"))
  if not paths:
    _issue(issues, "error", "no_reports", "No benchmark summary.json files were found.")
  for path in paths:
    report = None
    row = None
    report_samples = {}
    try:
      parts = path.relative_to(results_dir).parts
      if len(parts) != 4:
        raise ValueError("Expected <family>/<case_id>/<mode>/summary.json.")
      folder_family, folder_case, folder_mode, _ = parts
      report = json.loads(path.read_text())
      args = report.get("args", {})
      family = report.get("family", args.get("family", folder_family))
      # Without --case-id the harness reports an automatic fingerprint prefix.
      # The results directory still carries the dataset case name. Preserve the
      # original report and use run fingerprints below for actual input parity.
      case_id = args.get("case_id")
      if case_id is None:
        case_id = folder_case or report.get("case_id")
      mode = args.get("mode", folder_mode)
      if (family, case_id, mode) != (folder_family, folder_case, folder_mode):
        raise ValueError("Report family/case_id/mode disagrees with its directory.")
      world = report.get("world_size")
      if type(world) is not int or world < 1:
        raise ValueError("Invalid world_size.")
      phases = report.get("cases")
      if not isinstance(phases, list) or not phases:
        raise ValueError("No cache phases in report.")
      for phase in phases:
        cache = phase.get("cache")
        if cache not in ("off", "on"):
          raise ValueError("Unknown cache phase.")
        row = {
          "family": family,
          "case_id": case_id,
          "mode": mode,
          "cache": cache,
          "world_size": world,
          "source_report": str(path.resolve()),
          "report_status": report.get("status"),
          "phase_status": phase.get("status"),
          "status": "incomplete",
          "warnings": [],
          "seeds": [],
          "per_seed": {},
          "mean_seconds_slowest_rank": None,
          "stdev_seconds_slowest_rank": None,
          "peak_allocated_gib_by_rank": {},
          "peak_reserved_gib_by_rank": {},
          "latency_ratio_vs_uncached_reference": None,
          "reference_mode": None,
          "cache_evidence_status": "not_requested" if cache == "off" else "unverified"
        }
        rows.append(row)
        if report.get("status") != "completed" or phase.get("status") != "completed":
          _issue(issues,
                 "error",
                 "run_not_completed",
                 "Failed/running report or phase is not a completed experiment.",
                 report=str(path),
                 mode=mode,
                 cache=cache,
                 report_status=report.get("status"),
                 phase_status=phase.get("status"),
                 error=report.get("error"))
          continue
        measured = [run for run in phase.get("runs", []) if run.get("phase") == "measured"]
        if not measured:
          raise ValueError("Completed phase has no measured runs.")
        per_seed, peak_allocated, peak_reserved = {}, {}, {}
        measured_identities = set()
        evidence = []
        for run in measured:
          latency = _check_measured_run(run, world)
          run_identity = (run["seed"], run.get("repeat"))
          if type(run.get("repeat")) is not int or run_identity in measured_identities:
            raise ValueError("Measured seed/repeat identifiers are missing or duplicated.")
          measured_identities.add(run_identity)
          entry = per_seed.setdefault(run["seed"], {
            "latencies": [],
            "fingerprints": set(),
            "scopes": set()
          })
          entry["latencies"].append(latency)
          entry["fingerprints"].add(run["case_fingerprint"])
          entry["scopes"].add(run["latent_scope"])
          for rank in run["ranks"]:
            key = str(rank["rank"])
            for name, output in (("peak_allocated_gib", peak_allocated), ("peak_reserved_gib",
                                                                          peak_reserved)):
              if _number(rank.get(name)):
                output[key] = max(output.get(key, 0.0), rank[name])
          current_evidence = _cache_evidence(run, cache)
          evidence.append(current_evidence)
          if cache == "on" and current_evidence["status"] != "observed_hits":
            row["warnings"].append("seed {} repeat {} cache {}".format(
              run["seed"], run.get("repeat"), current_evidence["status"]))
        for seed, entry in per_seed.items():
          if len(entry["fingerprints"]) != 1 or len(entry["scopes"]) != 1:
            raise ValueError("Fingerprint/scope changed across repeats of one sample.")
          values = entry["latencies"]
          row["per_seed"][str(seed)] = {
            "repeats": len(values),
            "times_seconds": values,
            "mean_seconds": statistics.mean(values),
            "case_fingerprint": next(iter(entry["fingerprints"])),
            "latent_scope": next(iter(entry["scopes"]))
          }
        times = [value for entry in per_seed.values() for value in entry["latencies"]]
        statuses = {item["status"] for item in evidence}
        row.update(status="completed",
                   seeds=sorted(per_seed),
                   measured_runs=len(times),
                   mean_seconds_slowest_rank=statistics.mean(times),
                   stdev_seconds_slowest_rank=statistics.stdev(times) if len(times) > 1 else None,
                   peak_allocated_gib_by_rank=peak_allocated,
                   peak_reserved_gib_by_rank=peak_reserved,
                   cache_evidence=evidence,
                   cache_evidence_status="/".join(sorted(statuses)),
                   case_parameters=report.get("case"),
                   versions=report.get("versions"),
                   timing_scopes=report.get("timing_scopes"),
                   keepalive_events=report.get("keepalive_events"),
                   keepalive_pauses=[{
                     "seed": run["seed"],
                     "repeat": run["repeat"],
                     "records": run.get("keepalive_pause")
                   } for run in measured],
                   warmup_runs=sum(run.get("phase") == "warmup" for run in phase.get("runs", [])))
        if any(entry["repeats"] < 3 for entry in row["per_seed"].values()):
          row["warnings"].append(
            "Fewer than three measured repeats for at least one seed; timing dispersion is limited."
          )
        if not row["warmup_runs"]:
          row["warnings"].append(
            "No warmup invocation recorded; first-call setup may affect the timing.")
        if cache == "on" and "unverified" in statuses:
          _issue(issues,
                 "error",
                 "cache_hits_unverified",
                 "Cache-on run lacks actual per-context hit evidence.",
                 report=str(path),
                 mode=mode,
                 cache=cache)
        elif cache == "on" and "zero_hits" in statuses:
          _issue(
            issues,
            "warning",
            "zero_cache_hits",
            "At least one measured cache-on invocation had zero cache hits; do not claim a cache benefit from it.",
            report=str(path),
            mode=mode,
            cache=cache)
        for seed in per_seed:
          saved = [run for run in measured if run["seed"] == seed and run.get("artifacts")]
          if not saved:
            _issue(issues,
                   "error",
                   "missing_sample_artifacts",
                   "Completed measured seed has no saved arrays.",
                   report=str(path),
                   seed=seed,
                   cache=cache)
            continue
          sample = _sample(report, phase, saved[0], path.parent / ("cache_" + cache), family,
                           case_id, mode)
          key = (family, case_id, mode, cache, seed)
          if key in samples or key in report_samples:
            raise ValueError("Duplicate saved sample identity: " + str(key))
          report_samples[key] = sample
      samples.update(report_samples)
    except Exception as exc:
      if row is not None:
        row["status"] = "invalid"
      _issue(issues,
             "error",
             "invalid_report",
             type(exc).__name__ + ": " + str(exc),
             report=str(path))
  return rows, samples


def make_comparisons(samples, reference_modes, issues, include_cached_reference=True):
  comparisons = []
  for key, sample in sorted(samples.items()):
    family, case_id, mode, cache, seed = key
    reference_mode = reference_modes.get(family, "baseline")
    if mode == reference_mode and cache == "off":
      continue
    reference_keys = [(family, case_id, reference_mode, "off", seed)]
    if cache == "on" and mode != reference_mode and include_cached_reference:
      cached_key = (family, case_id, reference_mode, "on", seed)
      if cached_key in samples:
        reference_keys.append(cached_key)
    for reference_key in reference_keys:
      reference = samples.get(reference_key)
      if reference is None:
        _issue(issues,
               "error",
               "reference_missing",
               "No completed uncached reference sample for candidate.",
               candidate=list(key),
               expected_reference=list(reference_key))
        continue
      identity = ("case_fingerprint", "seed", "latent_scope")
      if any(sample[field] != reference[field] for field in identity):
        _issue(issues,
               "error",
               "pair_identity_mismatch",
               "Fingerprint, seed and latent_scope must match exactly.",
               candidate=list(key),
               reference=list(reference_key),
               candidate_identity={name: sample[name]
                                   for name in identity},
               reference_identity={name: reference[name]
                                   for name in identity})
        continue
      label = "{}_{}_seed{}_{}_cache{}_vs_{}_cache{}".format(family, case_id, seed, mode, cache,
                                                             reference_mode, reference["cache"])
      common = {
        "sample_id": label,
        "model": family,
        "case_id": case_id,
        "case_fingerprint": sample["case_fingerprint"],
        "seed": seed,
        "baseline_mode": reference_mode + "_cache_" + reference["cache"],
        "mode": mode + "_cache_" + cache,
        "reference_approximate_cache": reference["cache"] == "on",
        "approximate_cache": cache == "on",
        "reference_cache_evidence": reference["cache_evidence"],
        "candidate_cache_evidence": sample["cache_evidence"],
        "latent_scope": sample["latent_scope"],
        "measurement_scope": sample["measurement_scope"]
      }
      comparisons.append(
        dict(common,
             sample_id=label + "_latent",
             kind="latent",
             reference={
               "path": reference["latent"],
               "scope": reference["latent_scope"]
             },
             candidate={
               "path": sample["latent"],
               "scope": sample["latent_scope"]
             }))
      video = family == "wan-i2v"
      layout = "BTHWC" if video else "BHWC"
      comparisons.append(
        dict(common,
             sample_id=label + "_pixels",
             kind="frames" if video else "image",
             reference={
               "path": reference["pixels"],
               "key": reference["pixels_key"],
               "layout": layout
             },
             candidate={
               "path": sample["pixels"],
               "key": sample["pixels_key"],
               "layout": layout
             }))
  return comparisons


def add_latency_ratios(rows, reference_modes, issues):
  references = {
    (row["family"], row["case_id"], row["mode"]): row
    for row in rows if row["cache"] == "off" and row["status"] == "completed"
  }
  for row in rows:
    mode = reference_modes.get(row["family"], "baseline")
    row["reference_mode"] = mode
    reference = references.get((row["family"], row["case_id"], mode))
    if row["status"] != "completed" or reference is None:
      continue
    if row["per_seed"] != reference["per_seed"]:
      left = {
        seed: (value["repeats"], value["case_fingerprint"], value["latent_scope"])
        for seed, value in row["per_seed"].items()
      }
      right = {
        seed: (value["repeats"], value["case_fingerprint"], value["latent_scope"])
        for seed, value in reference["per_seed"].items()
      }
      if left != right:
        _issue(issues,
               "error",
               "latency_controls_mismatch",
               "Latency ratio omitted: seeds/repeats/fingerprint/scope differ.",
               family=row["family"],
               case_id=row["case_id"],
               mode=row["mode"],
               cache=row["cache"])
        continue
    row["latency_ratio_vs_uncached_reference"] = (reference["mean_seconds_slowest_rank"] /
                                                  row["mean_seconds_slowest_rank"])


def check_expected_cases(expected_path, rows, samples, references, candidate_modes, caches, issues):
  if expected_path is None:
    return {
      "checked":
      False,
      "note":
      "No expected dataset was provided; discovered runs are not proof of full planned coverage."
    }
  dataset = json.loads(expected_path.read_text())
  expected = []
  completed = {(row["family"], row["case_id"], row["mode"], row["cache"])
               for row in rows if row["status"] == "completed"}
  for case in dataset["cases"]:
    for declared_family in case["families"]:
      family = _FAMILY_ALIASES.get(declared_family, declared_family)
      candidates = candidate_modes.get(family)
      if not candidates:
        _issue(issues,
               "error",
               "planned_candidate_modes_missing",
               "Declare --candidate-mode for every planned family.",
               family=family)
        continue
      for mode in [references.get(family, "baseline"), *candidates]:
        for cache in caches:
          key = (family, case["case_id"], mode, cache, case["seed"])
          expected.append(list(key))
          if key not in samples or key[:4] not in completed:
            _issue(issues,
                   "error",
                   "planned_sample_missing",
                   "A planned model/case/mode/cache/seed was not completed with saved arrays.",
                   expected=list(key))
  return {
    "checked": True,
    "dataset": str(expected_path.resolve()),
    "expected_sample_variants": len(expected),
    "expected": expected
  }


def _fmt(value):
  return "—" if value is None else (
    "{:.4f}".format(value) if isinstance(value, float) else str(value))


def write_tables(rows, output_dir):
  fields = [
    "family", "case_id", "mode", "cache", "world_size", "status", "report_status", "phase_status",
    "seeds", "measured_runs", "mean_seconds_slowest_rank", "stdev_seconds_slowest_rank",
    "peak_allocated_gib_by_rank", "peak_reserved_gib_by_rank", "reference_mode",
    "latency_ratio_vs_uncached_reference", "cache_evidence_status", "warnings", "source_report"
  ]
  with (output_dir / "performance.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
      writer.writerow({
        name:
        json.dumps(row[name], ensure_ascii=False) if isinstance(row.get(name),
                                                                (dict, list)) else row.get(name)
        for name in fields
      })
  lines = [
    "# CFG benchmark measurements", "",
    "Generated from saved reports. Completed measurements are not a quality acceptance decision.",
    "Latency is the maximum rank time per request, then averaged; ratios also show different GPU counts.",
    "Cache zero/unverified hits are explicit. Failed or running reports are never labelled completed.",
    "",
    "| Family | Case | Mode | Cache | GPUs | Status | N | Mean ± stdev (s) | Ratio vs native uncached | Cache evidence |",
    "| --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | --- |"
  ]
  for row in rows:
    values = [
      row["family"], row["case_id"], row["mode"], row["cache"], row["world_size"], row["status"],
      row.get("measured_runs"),
      _fmt(row["mean_seconds_slowest_rank"]) + " ± " + _fmt(row["stdev_seconds_slowest_rank"]),
      row["latency_ratio_vs_uncached_reference"], row["cache_evidence_status"]
    ]
    lines.append("| " +
                 " | ".join(_fmt(value).replace("|", "\\|").replace("\n", " ")
                            for value in values) + " |")
  (output_dir / "performance.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--results-dir", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--reference-mode",
                      action="append",
                      default=[],
                      help="family=mode, repeatable; default baseline.")
  parser.add_argument("--candidate-mode",
                      action="append",
                      default=[],
                      help="family=mode, repeatable; required for planned coverage.")
  parser.add_argument(
    "--expected-cases",
    type=Path,
    help="The benchmark_cases.json dataset, to detect entirely missing experiments.")
  parser.add_argument("--require-cache", choices=("off", "on", "both"), default="off")
  parser.add_argument("--no-cached-reference",
                      action="store_true",
                      help="Do not additionally compare CFG cache to native cache.")
  args = parser.parse_args(argv)
  try:
    references = _mapping(args.reference_mode)
    candidates = _mapping(args.candidate_mode, multiple=True)
  except ValueError as exc:
    parser.error(str(exc))
  issues = []
  rows, samples = collect(args.results_dir.resolve(), issues)
  comparisons = make_comparisons(samples, references, issues, not args.no_cached_reference)
  if not comparisons:
    _issue(issues, "error", "no_comparisons",
           "No strictly matched candidate/reference metric pairs were constructed.")
  add_latency_ratios(rows, references, issues)
  caches = ["off", "on"] if args.require_cache == "both" else [args.require_cache]
  coverage = check_expected_cases(args.expected_cases, rows, samples, references, candidates,
                                  caches, issues)
  errors = sum(item["severity"] == "error" for item in issues)
  report = {
    "schema_version":
    1,
    "status":
    "assembled" if not errors else "incomplete_or_failed",
    "quality_acceptance_evaluated":
    False,
    "results_dir":
    str(args.results_dir.resolve()),
    "reference_modes":
    references,
    "coverage":
    coverage,
    "errors":
    errors,
    "warnings":
    sum(item["severity"] == "warning" for item in issues),
    "issues":
    issues,
    "performance":
    rows,
    "saved_sample_variants":
    len(samples),
    "metric_pairs":
    len(comparisons),
    "notes": [
      "This summarizes evidence, not a PR-ready or quality-passed verdict.",
      "A latency ratio is not a per-GPU throughput ratio.",
      "Zero cache hits do not establish a cache acceleration benefit.",
      "Metric input pairs strictly share actual run fingerprint, seed and latent scope."
    ]
  }
  output = args.output_dir.resolve()
  output.mkdir(parents=True, exist_ok=True)
  (output / "aggregate.json"
   ).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
  manifest = {
    "schema_version": 1,
    "status": report["status"],
    "source_aggregate": str(output / "aggregate.json"),
    "comparisons": comparisons
  }
  (output / "comparisons.json"
   ).write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
  write_tables(rows, output)
  print("reports={}, saved_samples={}, metric_pairs={}, errors={}, warnings={}, output={}".format(
    len(rows), len(samples), len(comparisons), errors, report["warnings"], output))
  return int(errors > 0)


if __name__ == "__main__":
  sys.exit(main())
