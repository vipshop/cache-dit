"""Optional Torch CPU regressions for the latent cosine quick check.

The adjacent recorder, CLI and offline metric tests remain Torch independent. Only this test class
is skipped when Torch cannot be imported.
"""

import importlib.util
import math
from pathlib import Path
import tempfile
import types
import unittest


def load_benchmark():
  path = Path(__file__).with_name("bench_cfg_models.py")
  spec = importlib.util.spec_from_file_location("_bench_cosine_test_target", path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


bench = load_benchmark()


class LatentCosineTests(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    try:
      import torch
    except ImportError as error:
      raise unittest.SkipTest("Optional Torch CPU tests: " + str(error)) from error
    cls.torch = torch

  def compare(self, actual, reference, **options):
    args = types.SimpleNamespace(atol=0.001, rtol=0.002, require_close=False)
    args.__dict__.update(options)
    with tempfile.TemporaryDirectory() as temporary:
      directory = Path(temporary)
      self.torch.save({
        "latent": reference,
        "case_fingerprint": "fixed-case"
      }, directory / "seed_42_latent.pt")
      result = bench.compare_latent(actual, directory, 42, "fixed-case", args, self.torch)
    self.assertEqual(result["status"], "compared")
    return result

  def test_identical_vectors_use_finite_double_precision_norms(self):
    torch = self.torch
    vectors = [
      torch.tensor([0.125, -3.0, 0.5, 2.75, -0.25], dtype=dtype, device="cpu")
      for dtype in (torch.float32, torch.bfloat16)
    ]
    vectors.extend([
      torch.tensor([1e-30, -2e-30, 3e-30], dtype=torch.float32, device="cpu"),
      torch.tensor([1e20, -2e20, 3e20], dtype=torch.float32, device="cpu"),
    ])
    for actual in vectors:
      with self.subTest(dtype=str(actual.dtype), scale=actual.abs().max().item()):
        cosine = self.compare(actual, actual.clone())["cosine"]
        self.assertIsNotNone(cosine)
        self.assertGreaterEqual(cosine, -1.0)
        self.assertLessEqual(cosine, 1.0)
        self.assertAlmostEqual(cosine, 1.0, places=14)

  def test_inverse_noncontiguous_vectors(self):
    torch = self.torch
    actual = torch.arange(-15, 15, dtype=torch.float32, device="cpu").reshape(5, 6).t()
    self.assertFalse(actual.is_contiguous())
    cosine = self.compare(actual, -actual)["cosine"]
    self.assertGreaterEqual(cosine, -1.0)
    self.assertLessEqual(cosine, 1.0)
    self.assertAlmostEqual(cosine, -1.0, places=14)

  def test_zero_on_either_side_or_both_keeps_none(self):
    torch = self.torch
    zero = torch.zeros((2, 3), dtype=torch.float32, device="cpu")
    nonzero = torch.ones_like(zero)
    for actual, reference in ((zero, zero), (zero, nonzero), (nonzero, zero)):
      with self.subTest(actual_zero=bool(actual.eq(0).all()),
                        reference_zero=bool(reference.eq(0).all())):
        self.assertIsNone(self.compare(actual, reference)["cosine"])

  def test_large_odd_length_identical_and_inverse_remain_bounded(self):
    torch = self.torch
    generator = torch.Generator(device="cpu").manual_seed(20261116)
    actual = torch.randn(1_048_583, generator=generator, dtype=torch.float32, device="cpu")
    for sign in (1, -1):
      with self.subTest(sign=sign):
        cosine = self.compare(actual, sign * actual)["cosine"]
        self.assertGreaterEqual(cosine, -1.0)
        self.assertLessEqual(cosine, 1.0)
        # FP64 dot and norm reductions can use different accumulation trees.
        self.assertAlmostEqual(cosine, float(sign), delta=1e-12)

  def test_large_nonidentical_vectors_match_independent_fsum(self):
    torch = self.torch
    generator = torch.Generator(device="cpu").manual_seed(12345)
    actual = torch.randn(65_543, generator=generator, dtype=torch.float32, device="cpu")
    reference = actual.roll(19) + actual * 0.375
    x, y = actual.tolist(), reference.tolist()
    dot = math.fsum(a * b for a, b in zip(x, y))
    norm_x = math.sqrt(math.fsum(a * a for a in x))
    norm_y = math.sqrt(math.fsum(b * b for b in y))
    expected = dot / (norm_x * norm_y)
    cosine = self.compare(actual, reference)["cosine"]
    self.assertGreaterEqual(cosine, -1.0)
    self.assertLessEqual(cosine, 1.0)
    self.assertAlmostEqual(cosine, expected, places=13)

  def test_other_error_metrics_retain_float32_accumulation(self):
    torch = self.torch
    actual = torch.tensor([1.25, -2.49, 3.125, 0.001, 0.0009], dtype=torch.float64, device="cpu")
    reference = torch.tensor([1.25, -2.5, 3.125, 0.0, 0.001], dtype=torch.float64, device="cpu")
    result = self.compare(actual, reference)
    x, y = actual.float(), reference.float()
    delta = x - y
    self.assertEqual(result["max_abs"], delta.abs().max().item())
    self.assertEqual(result["rmse"], delta.square().mean().sqrt().item())
    self.assertEqual(result["relative_l2"], (delta.norm() / y.norm().clamp_min(1e-12)).item())
    self.assertEqual(result["allclose"], torch.allclose(x, y, atol=0.001, rtol=0.002))


if __name__ == "__main__":
  unittest.main()
