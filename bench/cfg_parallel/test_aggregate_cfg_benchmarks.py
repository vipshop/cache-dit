"""Synthetic schema/metric integration tests; these never run a model."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import aggregate_cfg_benchmarks as aggregate
import metrics_cfg_outputs as metrics

SCOPE = "native_VAE_decode_input_after_unpack_inverse_normalization_and_any_final_I2V_conditioning_blend"


class AggregateTests(unittest.TestCase):

  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory()
    self.addCleanup(self.temporary.cleanup)
    self.folder = Path(self.temporary.name)
    self.results = self.folder / "results"

  def report(self,
             mode="baseline",
             family="qwen",
             cache="off",
             fingerprint="same-case",
             status="completed",
             phase_status="completed",
             hits=True,
             stats_available=True,
             scope=SCOPE,
             world=2,
             seed=42,
             case_id="geometry",
             remote_paths=False):
    target = self.results / family / case_id / mode
    phase_dir = target / ("cache_" + cache)
    phase_dir.mkdir(parents=True, exist_ok=True)
    latent = phase_dir / ("seed_{}_latent.npy".format(seed))
    pixels = phase_dir / ("seed_{}_pixels.npz".format(seed))
    np.save(latent, np.ones((1, 2, 4, 4), dtype=np.float32))
    is_video = family == "wan-i2v"
    key = "frames" if is_video else "pixels"
    shape = (1, 2, 8, 8, 3) if is_video else (1, 8, 8, 3)
    np.savez(pixels, **{key: np.full(shape, 0.25, dtype=np.float32)})
    ranks = []
    for rank in range(world):
      stats = {
        "enabled":
        cache == "on",
        "stats_available":
        stats_available,
        "observed_cache_hit_this_inference":
        hits,
        "contexts": [{
          "model": "transformer",
          "context_name": "cond",
          "executed_steps": [0, 1],
          "transformer_executed_steps": [0, 1],
          "cached_steps": [1] if hits else [],
          "cfg_cached_steps": [],
          "enable_separate_cfg": True
        }]
      }
      ranks.append({
        "rank": rank,
        "seconds": 1.0 + rank,
        "peak_allocated_gib": 1.5 + rank,
        "peak_reserved_gib": 2.5 + rank,
        "cache_stats": stats
      })
    artifacts = {
      "latent_npy": str(latent),
      "latent_scope": scope,
      "pixels_npz": str(pixels),
      "pixels_key": key
    }
    if remote_paths:
      artifacts["latent_npy"] = "/remote/server/cache_" + cache + "/" + latent.name
      artifacts["pixels_npz"] = "/remote/server/cache_" + cache + "/" + pixels.name
    run = {
      "phase": "measured",
      "seed": seed,
      "repeat": 0,
      "seconds_slowest_rank": float(world),
      "ranks": ranks,
      "case_fingerprint": fingerprint,
      "latent_scope": scope,
      "all_ranks_exact_latent": True,
      "artifacts": artifacts,
      "keepalive_pause": [{
        "pid": 12345,
        "paused": True,
        "resumed": True
      }]
    }
    phase = {
      "cache": cache,
      "status": phase_status,
      "case_fingerprint": "not-the-run-fingerprint",
      "runs": [run]
    }
    report = {
      "status": status,
      "family": family,
      "case_id": case_id,
      "args": {
        "mode": mode
      },
      "world_size": world,
      "case": {
        "scope": "precomputed-text-embeddings",
        "latent_scope": scope
      },
      "timing_scopes": {
        "pipeline": "fixture"
      },
      "keepalive_events": [],
      "cases": [phase]
    }
    path = target / "summary.json"
    if path.exists():
      previous = json.loads(path.read_text())
      previous["cases"].append(phase)
      report = previous
    path.write_text(json.dumps(report))
    return path

  def collect(self):
    issues = []
    rows, samples = aggregate.collect(self.results, issues)
    return rows, samples, issues

  def test_run_fingerprint_and_tp2_reference_are_used(self):
    self.report(mode="tp2")
    self.report(mode="cfg2tp2", world=4, remote_paths=True)
    rows, samples, issues = self.collect()
    pairs = aggregate.make_comparisons(samples, {"qwen": "tp2"}, issues)
    self.assertEqual(issues, [])
    self.assertEqual(len(pairs), 2)
    self.assertEqual(pairs[0]["case_fingerprint"], "same-case")
    self.assertEqual(pairs[0]["reference"]["scope"], SCOPE)
    self.assertEqual(pairs[1]["candidate"]["layout"], "BHWC")
    self.assertEqual(pairs[1]["candidate"]["key"], "pixels")
    aggregate.add_latency_ratios(rows, {"qwen": "tp2"}, issues)
    row = next(row for row in rows if row["mode"] == "cfg2tp2")
    self.assertEqual(row["mean_seconds_slowest_rank"], 4.0)
    self.assertEqual(row["latency_ratio_vs_uncached_reference"], 0.5)
    self.assertEqual(row["peak_allocated_gib_by_rank"]["3"], 4.5)
    self.assertEqual(row["keepalive_pauses"][0]["records"][0]["pid"], 12345)

  def test_automatic_report_case_hash_uses_dataset_directory(self):
    for declared in ("missing", None):
      with self.subTest(declared=declared):
        self.results = self.folder / ("missing_arg" if declared == "missing" else "none_arg")
        baseline = self.report(family="zimage", case_id="text_to_image_geometry")
        report = json.loads(baseline.read_text())
        report["case_id"] = "a1b2c3d4e5f6"
        if declared is None:
          report["args"]["case_id"] = None
        baseline.write_text(json.dumps(report))
        before = baseline.read_bytes()
        candidate = self.report(family="zimage", case_id="text_to_image_geometry", mode="cfg2")
        report = json.loads(candidate.read_text())
        report["args"]["case_id"] = "text_to_image_geometry"
        candidate.write_text(json.dumps(report))
        rows, samples, issues = self.collect()
        self.assertEqual(issues, [])
        self.assertEqual({row["case_id"] for row in rows}, {"text_to_image_geometry"})
        self.assertIn(("zimage", "text_to_image_geometry", "baseline", "off", 42), samples)
        self.assertEqual(len(aggregate.make_comparisons(samples, {}, issues)), 2)
        self.assertEqual(issues, [])
        self.assertEqual(baseline.read_bytes(), before)

  def test_directory_case_name_does_not_override_fingerprint_mismatch(self):
    baseline = self.report(family="zimage", case_id="text_to_image_geometry")
    report = json.loads(baseline.read_text())
    report["case_id"] = "a1b2c3d4e5f6"
    report["args"]["case_id"] = None
    baseline.write_text(json.dumps(report))
    self.report(family="zimage",
                case_id="text_to_image_geometry",
                mode="cfg2",
                fingerprint="different-inputs")
    _, samples, issues = self.collect()
    self.assertEqual(issues, [])
    self.assertEqual(aggregate.make_comparisons(samples, {}, issues), [])
    self.assertIn("pair_identity_mismatch", {issue["code"] for issue in issues})

  def test_explicit_case_argument_takes_priority_and_must_match_directory(self):
    path = self.report()
    report = json.loads(path.read_text())
    report["case_id"] = "automatic-hash"
    report["args"]["case_id"] = "geometry"
    path.write_text(json.dumps(report))
    _, samples, issues = self.collect()
    self.assertEqual(issues, [])
    self.assertIn(("qwen", "geometry", "baseline", "off", 42), samples)
    report["args"]["case_id"] = "another-case"
    path.write_text(json.dumps(report))
    _, samples, issues = self.collect()
    self.assertEqual(samples, {})
    self.assertEqual(issues[0]["code"], "invalid_report")

  def test_fingerprint_or_capture_scope_mismatch_never_pairs(self):
    for mismatch in ("fingerprint", "scope"):
      with self.subTest(mismatch=mismatch):
        self.results = self.folder / mismatch
        self.report()
        kwargs = {
          "fingerprint": "different"
        } if mismatch == "fingerprint" else {
          "scope": "scheduler_output"
        }
        self.report(mode="cfg2", **kwargs)
        _, samples, issues = self.collect()
        pairs = aggregate.make_comparisons(samples, {}, issues)
        self.assertEqual(pairs, [])
        self.assertIn("pair_identity_mismatch", {issue["code"] for issue in issues})

  def test_failed_report_and_failed_phase_never_become_samples(self):
    self.report(mode="cfg2", status="failed")
    self.report(mode="cfg2tp2", phase_status="failed")
    rows, samples, issues = self.collect()
    self.assertEqual(samples, {})
    self.assertTrue(all(row["status"] == "incomplete" for row in rows))
    self.assertEqual(sum(issue["code"] == "run_not_completed" for issue in issues), 2)

  def test_zero_hits_and_missing_stats_are_explicit(self):
    self.report(mode="cfg2", cache="on", hits=False)
    self.report(mode="cfg2tp2", cache="on", stats_available=False)
    rows, _, issues = self.collect()
    statuses = {row["mode"]: row["cache_evidence_status"] for row in rows}
    self.assertEqual(statuses, {"cfg2": "zero_hits", "cfg2tp2": "unverified"})
    self.assertIn("zero_cache_hits", {issue["code"] for issue in issues})
    self.assertIn("cache_hits_unverified", {issue["code"] for issue in issues})

  def test_cache_context_hits_deduplicate_manager_context(self):
    path = self.report(cache="on")
    report = json.loads(path.read_text())
    for rank in report["cases"][0]["runs"][0]["ranks"]:
      rank["cache_stats"]["contexts"] *= 2
    path.write_text(json.dumps(report))
    rows, _, issues = self.collect()
    self.assertEqual(issues, [])
    evidence = rows[0]["cache_evidence"][0]
    self.assertEqual(evidence["hits_by_rank"], {"0": 1, "1": 1})
    self.assertEqual(len(evidence["contexts"]), 2)

  def test_wrong_maxrank_or_duplicate_repeat_invalidates_report(self):
    for duplicate in (False, True):
      with self.subTest(duplicate=duplicate):
        self.results = self.folder / ("duplicate" if duplicate else "latency")
        path = self.report()
        report = json.loads(path.read_text())
        run = report["cases"][0]["runs"][0]
        if duplicate:
          report["cases"][0]["runs"].append(copy.deepcopy(run))
        else:
          run["seconds_slowest_rank"] = 1.0
        path.write_text(json.dumps(report))
        rows, samples, issues = self.collect()
        self.assertEqual(samples, {})
        self.assertEqual(rows[0]["status"], "invalid")
        self.assertEqual(issues[0]["code"], "invalid_report")

  def test_additional_same_cache_reference_is_labelled_approximate(self):
    self.report(cache="off")
    self.report(cache="on")
    self.report(mode="cfg2", cache="on")
    _, samples, issues = self.collect()
    pairs = aggregate.make_comparisons(samples, {}, issues)
    self.assertEqual(issues, [])
    self.assertEqual(len(pairs), 6)
    candidate_pairs = [pair for pair in pairs if pair["mode"] == "cfg2_cache_on"]
    self.assertEqual(len(candidate_pairs), 4)
    self.assertEqual(sum(pair["reference_approximate_cache"] for pair in candidate_pairs), 2)

  def test_expected_dataset_missing_sample_is_not_full_coverage(self):
    self.report()
    self.report(mode="cfg2")
    rows, samples, issues = self.collect()
    dataset = self.folder / "cases.json"
    dataset.write_text(
      json.dumps({
        "cases": [{
          "families": ["qwen_image"],
          "case_id": "geometry",
          "seed": 42
        }, {
          "families": ["qwen_edit"],
          "case_id": "edit",
          "seed": 123
        }]
      }))
    coverage = aggregate.check_expected_cases(dataset, rows, samples, {}, {
      "qwen": ["cfg2"],
      "qwen-edit": ["cfg2"]
    }, ["off"], issues)
    self.assertTrue(coverage["checked"])
    self.assertEqual(coverage["expected_sample_variants"], 4)
    self.assertEqual(sum(issue["code"] == "planned_sample_missing" for issue in issues), 2)

  def test_video_manifest_and_metrics_end_to_end(self):
    self.report(family="wan-i2v")
    self.report(family="wan-i2v", mode="cfg2", cache="on")
    evaluation = self.folder / "evaluation"
    code = aggregate.main(["--results-dir", str(self.results), "--output-dir", str(evaluation)])
    self.assertEqual(code, 0)
    manifest = json.loads((evaluation / "comparisons.json").read_text())
    self.assertEqual(manifest["status"], "assembled")
    self.assertEqual(manifest["comparisons"][1]["candidate"]["layout"], "BTHWC")
    metric_output = evaluation / "metrics.json"
    self.assertEqual(
      metrics.main([
        "--manifest",
        str(evaluation / "comparisons.json"), "--ssim", "off", "--output",
        str(metric_output)
      ]), 0)
    computed = json.loads(metric_output.read_text())
    self.assertEqual(computed["comparisons_failed"], 0)
    self.assertTrue(all(row["metrics"]["rmse"] == 0 for row in computed["comparisons"]))
    self.assertFalse(
      json.loads((evaluation / "aggregate.json").read_text())["quality_acceptance_evaluated"])
    self.assertTrue((evaluation / "performance.csv").is_file())
    self.assertTrue((evaluation / "performance.md").is_file())

  def test_metric_stage_preserves_incomplete_assembly(self):
    self.report()
    self.report(mode="cfg2")
    self.report(mode="cfg2tp2", status="failed")
    evaluation = self.folder / "evaluation"
    self.assertEqual(
      aggregate.main(["--results-dir",
                      str(self.results), "--output-dir",
                      str(evaluation)]), 1)
    output = evaluation / "metrics.json"
    self.assertEqual(
      metrics.main([
        "--manifest",
        str(evaluation / "comparisons.json"), "--ssim", "off", "--output",
        str(output)
      ]), 1)
    report = json.loads(output.read_text())
    self.assertEqual(report["status"], "partial_or_failed")
    self.assertEqual(report["input_manifest_status"], "incomplete_or_failed")
    self.assertEqual(report["comparisons_computed"], 2)


if __name__ == "__main__":
  unittest.main()
