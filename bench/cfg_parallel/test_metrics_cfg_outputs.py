"""Synthetic correctness tests for the metric utility; no model outputs are used."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import metrics_cfg_outputs as metrics


class MetricsToolTests(unittest.TestCase):

  def test_known_latent_error_and_explicit_psnr_range(self):
    reference = np.ones((2, 3), dtype=np.float64)
    candidate = reference - 0.1
    result = metrics.numeric_metrics(reference, candidate)
    self.assertAlmostEqual(result["max_abs"], 0.1)
    self.assertAlmostEqual(result["mae"], 0.1)
    self.assertAlmostEqual(result["rmse"], 0.1)
    self.assertAlmostEqual(result["relative_l2"], 0.1)
    self.assertIsNone(result["psnr_db"])
    result = metrics.numeric_metrics(reference, candidate, data_range=1)
    self.assertAlmostEqual(result["psnr_db"], 20.0)

  def test_identical_and_zero_reference_keep_strict_json(self):
    zero = np.zeros(3)
    identical = metrics.numeric_metrics(zero, zero, data_range=1)
    self.assertEqual(identical["psnr_db"], "Infinity")
    self.assertEqual(identical["relative_l2"], 0)
    different = metrics.numeric_metrics(zero, np.ones(3), data_range=1)
    self.assertEqual(different["relative_l2"], "Infinity")
    json.dumps([identical, different], allow_nan=False)

  def test_aggregate_weights_elements_and_separates_cache(self):
    first = metrics.numeric_metrics(np.ones(1), np.zeros(1))
    second = metrics.numeric_metrics(np.ones(3), np.full(3, 4.0))
    common = dict(status="computed",
                  model="synthetic",
                  mode="cfg",
                  baseline_mode="native",
                  kind="latent",
                  comparison_semantics="uncached_vs_uncached_reference")
    rows = [dict(common, sample_id="a", metrics=first), dict(common, sample_id="b", metrics=second)]
    combined = metrics.aggregate(rows)[0]
    self.assertAlmostEqual(combined["rmse_element_weighted"], math.sqrt(7))
    rows.append(
      dict(common,
           sample_id="approx",
           metrics=first,
           comparison_semantics="approximate_cache_vs_uncached_reference"))
    self.assertEqual(len(metrics.aggregate(rows)), 2)

  def test_shape_and_nonfinite_rejected(self):
    with self.assertRaisesRegex(ValueError, "Shape mismatch"):
      metrics.numeric_metrics(np.zeros((2, 3)), np.zeros((3, 2)))
    with self.assertRaisesRegex(ValueError, "Non-finite"):
      metrics.numeric_metrics(np.array([np.nan, 1]), np.array([0, np.inf]))

  def test_different_latent_capture_points_are_rejected(self):
    with tempfile.TemporaryDirectory() as temporary:
      folder = Path(temporary)
      np.save(folder / "latent.npy", np.ones((2, 3)))
      pair = dict(kind="latent",
                  reference={
                    "path": "latent.npy",
                    "scope": "scheduler_output"
                  },
                  candidate={
                    "path": "latent.npy",
                    "scope": "native_vae_decode_input"
                  })
      with self.assertRaisesRegex(ValueError, "Latent scopes differ"):
        metrics.compare(pair, folder)

  def test_streaming_chunks_preserve_known_error(self):
    with patch.object(metrics, "_CHUNK_ELEMENTS", 3):
      result = metrics.numeric_metrics(np.ones(8), np.array([0, 0, 0, 0, 1, 1, 1, 1]))
    self.assertAlmostEqual(result["mae"], 0.5)
    self.assertAlmostEqual(result["rmse"], math.sqrt(0.5))

  def test_frames_layout_and_integer_normalization(self):
    with tempfile.TemporaryDirectory() as temporary:
      folder = Path(temporary)
      frames = (np.arange(2 * 8 * 8 * 3).reshape(2, 8, 8, 3) % 256).astype(np.uint8)
      np.savez(folder / "reference.npz", frames=frames)
      np.savez(folder / "candidate.npz",
               frames=frames.transpose(0, 3, 1, 2).astype(np.float32) / 255)
      pair = dict(kind="frames",
                  reference={
                    "path": "reference.npz",
                    "layout": "THWC"
                  },
                  candidate={
                    "path": "candidate.npz",
                    "layout": "TCHW"
                  },
                  reference_approximate_cache=False,
                  approximate_cache=False)
      result = metrics.compare(pair, folder, ssim_mode="off", include_frames=True)
      self.assertLess(result["metrics"]["max_abs"], 4e-8)
      self.assertEqual(result["compared_shape"], [2, 8, 8, 3])
      self.assertEqual(result["metrics"]["frames"], 2)
      self.assertEqual(len(result["metrics"]["frame_metrics"]), 2)

  def test_png_and_float_pixels_use_the_same_unit_scale(self):
    from PIL import Image

    with tempfile.TemporaryDirectory() as temporary:
      folder = Path(temporary)
      pixels = np.full((8, 8, 3), 153, dtype=np.uint8)
      Image.fromarray(pixels).save(folder / "reference.png")
      np.save(folder / "candidate.npy", np.full((8, 8, 3), 0.6, dtype=np.float64))
      pair = dict(kind="image", reference="reference.png", candidate="candidate.npy")
      result = metrics.compare(pair, folder, ssim_mode="off")
      self.assertAlmostEqual(result["metrics"]["max_abs"], 0)
      self.assertEqual(result["metrics"]["data_range"], 1)

  def test_ssim_missing_is_explicit(self):
    pixels = np.zeros((8, 8, 3))
    with patch("importlib.util.find_spec", return_value=None):
      result = metrics._ssim_frames(pixels, pixels, (1, 1), "auto", False, 1)
      self.assertEqual(result["ssim_status"], "unavailable")
      self.assertIsNone(result["ssim_mean"])
      with self.assertRaisesRegex(RuntimeError, "scikit-image"):
        metrics._ssim_frames(pixels, pixels, (1, 1), "required", False, 1)

  def test_manifest_errors_are_not_silently_successful(self):
    with tempfile.TemporaryDirectory() as temporary:
      folder = Path(temporary)
      np.save(folder / "array.npy", np.ones((2, 3)))
      manifest = {
        "comparisons": [
          dict(sample_id="synthetic_ok",
               kind="latent",
               reference="array.npy",
               candidate="array.npy"),
          dict(sample_id="synthetic_missing",
               kind="latent",
               reference="array.npy",
               candidate="missing.npy"),
        ]
      }
      manifest_path, output = folder / "manifest.json", folder / "result.json"
      manifest_path.write_text(json.dumps(manifest))
      exit_code = metrics.main(["--manifest", str(manifest_path), "--output", str(output)])
      result = json.loads(output.read_text())
      self.assertEqual(exit_code, 1)
      self.assertEqual(result["status"], "partial_or_failed")
      self.assertEqual(result["comparisons_computed"], 1)
      self.assertEqual(result["comparisons_failed"], 1)
      self.assertFalse(result["semantic_quality_evaluated"])


if __name__ == "__main__":
  unittest.main()
