"""PSNR range handling, sorting/pairing, and directory metric semantics."""

import math
import subprocess
import sys

import numpy as np
import pytest

import cache_dit.metrics.metrics as metrics_module
from cache_dit.metrics.metrics import (
  calculate_psnr,
  compute_dir_metric,
  compute_psnr,
  compute_psnr_file,
  get_psnr_type,
  set_psnr_type,
)


def _psnr_oracle(image_true, image_test, peak: float) -> float:
  diff = np.asarray(image_true, dtype=np.float64) - np.asarray(image_test, dtype=np.float64)
  mse = float(np.mean(diff ** 2))
  if mse == 0.0:
    return float("inf")
  return 20.0 * math.log10(float(peak) / math.sqrt(mse))


def _write_png(path, array) -> str:
  import cv2

  assert cv2.imwrite(str(path), array)
  return str(path)


@pytest.fixture
def restore_psnr_type():
  original = get_psnr_type()
  try:
    yield
  finally:
    set_psnr_type(original)


@pytest.fixture
def reset_float_range_warning(monkeypatch):
  monkeypatch.setattr(metrics_module, "_WARNED_FLOAT_PSNR_RANGE", False)


def test_uint8_psnr_matches_oracle_table() -> None:
  zeros = np.zeros((8, 8, 3), dtype=np.uint8)
  full = np.full((8, 8, 3), 255, dtype=np.uint8)
  assert calculate_psnr(zeros, full) == pytest.approx(0.0, abs=1e-9)
  # Negative residual direction must match positive: no uint8 wrap-around.
  assert calculate_psnr(full, zeros) == pytest.approx(0.0, abs=1e-9)

  ones = np.ones((8, 8, 3), dtype=np.uint8)
  assert calculate_psnr(zeros, ones) == pytest.approx(_psnr_oracle(zeros, ones, 255.0), rel=1e-9)
  assert calculate_psnr(zeros, ones) == pytest.approx(48.1308036, abs=1e-4)

  half = np.full((8, 8, 3), 128, dtype=np.uint8)
  assert calculate_psnr(zeros, half) == pytest.approx(_psnr_oracle(zeros, half, 255.0), rel=1e-9)
  assert calculate_psnr(zeros, half) == pytest.approx(5.9866081, abs=1e-4)

  assert calculate_psnr(zeros, zeros.copy()) == float("inf")


def test_uint16_default_uses_dtype_max_and_explicit_range_agrees() -> None:
  zeros = np.zeros((8, 8, 3), dtype=np.uint16)
  shifted = np.full((8, 8, 3), 256, dtype=np.uint16)
  expected = _psnr_oracle(zeros, shifted, 65535.0)
  value = calculate_psnr(zeros, shifted)
  assert value == pytest.approx(expected, rel=1e-9)
  assert value > 0.0
  assert calculate_psnr(zeros, shifted, data_range=65535.0) == pytest.approx(value, rel=1e-12)
  assert calculate_psnr(zeros, shifted) == pytest.approx(48.164664, abs=1e-4)

  full = np.full((8, 8, 3), 65535, dtype=np.uint16)
  assert calculate_psnr(zeros, full) == pytest.approx(0.0, abs=1e-9)
  assert calculate_psnr(zeros, zeros.copy()) == float("inf")


def test_float_data_range_one_matches_oracle_and_skimage() -> None:
  from skimage.metrics import peak_signal_noise_ratio

  rng = np.random.default_rng(0)
  true = rng.random((16, 16, 3), dtype=np.float32)
  test = np.clip(true + 0.05 * rng.normal(size=true.shape), 0.0, 1.0).astype(np.float32)
  value = calculate_psnr(true, test, data_range=1.0)
  assert value == pytest.approx(_psnr_oracle(true, test, 1.0), rel=1e-9)
  reference = peak_signal_noise_ratio(true, test, data_range=1.0)
  assert value == pytest.approx(reference, rel=1e-6)


def test_float_default_keeps_peak_255_with_one_time_warning(
  monkeypatch,
  reset_float_range_warning,
) -> None:
  warnings = []
  monkeypatch.setattr(
    metrics_module.logger,
    "warning",
    lambda message, *args, **kwargs: warnings.append(message % args if args else message),
  )
  true = np.linspace(0.0, 0.5, 64, dtype=np.float32).reshape(8, 8)
  test = true + 0.1
  legacy = calculate_psnr(true, test)
  assert legacy == pytest.approx(_psnr_oracle(true, test, 255.0), rel=1e-9)
  assert len(warnings) == 1
  assert "data_range=1.0" in warnings[0]

  assert calculate_psnr(true, test) == pytest.approx(legacy, rel=1e-12)
  assert len(warnings) == 1

  # Float inputs outside [0, 1] keep the legacy peak without warning.
  large_true = true * 255.0
  large_test = test * 255.0
  assert calculate_psnr(large_true,
                        large_test) == pytest.approx(_psnr_oracle(large_true, large_test, 255.0),
                                                     rel=1e-9)
  assert len(warnings) == 1


@pytest.mark.parametrize(
  "bad_range",
  [0, 0.0, -1.0, float("nan"),
   float("inf"), float("-inf"), True, False, "1"],
)
def test_invalid_data_range_is_rejected(bad_range, restore_psnr_type) -> None:
  true = np.zeros((4, 4, 3), dtype=np.uint8)
  test = np.ones((4, 4, 3), dtype=np.uint8)
  with pytest.raises(ValueError, match="data_range"):
    calculate_psnr(true, test, data_range=bad_range)
  with pytest.raises(ValueError, match="data_range"):
    compute_psnr_file(true, test, data_range=bad_range)
  set_psnr_type("skimage")
  with pytest.raises(ValueError, match="data_range"):
    compute_psnr_file(true, test, data_range=bad_range)


def test_set_psnr_type_validates_without_polluting_global(restore_psnr_type) -> None:
  set_psnr_type("skimage")
  for bad in ("bogus", "", None, 1):
    with pytest.raises(ValueError, match="psnr_type"):
      set_psnr_type(bad)
    assert get_psnr_type() == "skimage"
  set_psnr_type("custom")
  assert get_psnr_type() == "custom"


def test_set_psnr_type_validates_under_optimized_python(tmp_path) -> None:
  code = ("from cache_dit.metrics.metrics import get_psnr_type, set_psnr_type\n"
          "try:\n"
          "  set_psnr_type('bogus')\n"
          "except ValueError:\n"
          "  assert get_psnr_type() == 'custom'\n"
          "  print('OK')\n"
          "else:\n"
          "  raise SystemExit(3)\n")
  result = subprocess.run(
    [sys.executable, "-O", "-B", "-c", code],
    cwd=str(tmp_path),
    capture_output=True,
    text=True,
    timeout=180,
  )
  assert result.returncode == 0, result.stderr
  assert "OK" in result.stdout


def test_natural_sort_key_is_basename_only_and_type_stable() -> None:
  natural_sort_key = metrics_module._natural_sort_key
  key_alpha = natural_sort_key("/tmp/run12/alpha.png")
  key_beta = natural_sort_key("/tmp/run12/beta.png")
  assert key_alpha == (1, 0, "alpha.png")
  assert key_beta == (1, 0, "beta.png")
  assert all(isinstance(part, (int, str)) for part in key_alpha)
  assert (type(key_alpha[0]), type(key_alpha[1]), type(key_alpha[2])) == (int, int, str)
  assert key_alpha != key_beta
  assert key_alpha < key_beta

  assert natural_sort_key("/tmp/run12/img_2.png") == (0, 2, "img_2.png")
  assert natural_sort_key("/tmp/run12/img_10.png") == (0, 10, "img_10.png")
  paths = [
    "/tmp/run12/alpha.png",
    "/tmp/run12/img_10.png",
    "/tmp/run12/beta.png",
    "/tmp/run12/img_2.png",
  ]
  assert sorted(paths, key=natural_sort_key) == [
    "/tmp/run12/img_2.png",
    "/tmp/run12/img_10.png",
    "/tmp/run12/alpha.png",
    "/tmp/run12/beta.png",
  ]


def test_pair_files_by_basename_ignores_misaligned_extras() -> None:
  pair_files = metrics_module._pair_files_by_basename
  true_files = ["/true/0_extra.png", "/true/x.png", "/true/y.png"]
  test_files = ["/test/y.png", "/test/x.png"]
  assert pair_files(true_files, test_files) == [
    ("/true/x.png", "/test/x.png"),
    ("/true/y.png", "/test/y.png"),
  ]

  dup_true = ["/true/sub1/z.png", "/true/sub2/z.png"]
  dup_test = ["/test/sub1/z.png", "/test/sub2/z.png"]
  assert pair_files(dup_true, dup_test) == [
    ("/true/sub1/z.png", "/test/sub1/z.png"),
    ("/true/sub2/z.png", "/test/sub2/z.png"),
  ]


def test_compute_psnr_directory_pairs_mixed_names_and_extras(tmp_path, monkeypatch) -> None:
  monkeypatch.chdir(tmp_path)
  true_dir = tmp_path / "truth"
  test_dir = tmp_path / "test"
  true_dir.mkdir()
  test_dir.mkdir()
  alpha = np.full((8, 8, 3), 10, dtype=np.uint8)
  alpha_noisy = np.full((8, 8, 3), 12, dtype=np.uint8)
  frame2 = np.full((8, 8, 3), 40, dtype=np.uint8)
  frame2_noisy = np.full((8, 8, 3), 50, dtype=np.uint8)
  _write_png(true_dir / "alpha.png", alpha)
  _write_png(true_dir / "frame2.png", frame2)
  _write_png(test_dir / "alpha.png", alpha_noisy)
  _write_png(test_dir / "frame2.png", frame2_noisy)

  expected = (calculate_psnr(alpha, alpha_noisy) + calculate_psnr(frame2, frame2_noisy)) / 2.0
  value, count = compute_psnr("truth", "test")
  assert count == 2
  assert value == pytest.approx(expected, rel=1e-9)

  # An extra unmatched reference file sorted before the pairs must not drop them.
  extra_dir = tmp_path / "truth_extra"
  extra_dir.mkdir()
  _write_png(extra_dir / "0.png", np.full((8, 8, 3), 77, dtype=np.uint8))
  _write_png(extra_dir / "1.png", alpha)
  _write_png(extra_dir / "2.png", frame2)
  pair_dir = tmp_path / "test_pair"
  pair_dir.mkdir()
  _write_png(pair_dir / "1.png", alpha_noisy)
  _write_png(pair_dir / "2.png", frame2_noisy)
  value, count = compute_psnr(extra_dir.as_posix(), pair_dir.as_posix())
  assert count == 2
  assert value == pytest.approx(expected, rel=1e-9)


def test_compute_psnr_directory_all_inf_and_mixed_semantics(tmp_path, monkeypatch) -> None:
  true_dir = tmp_path / "ref"
  test_dir = tmp_path / "out"
  true_dir.mkdir()
  test_dir.mkdir()
  for name, level in (("a.png", 10), ("b.png", 20), ("c.png", 30)):
    array = np.full((8, 8, 3), level, dtype=np.uint8)
    _write_png(true_dir / name, array)
    _write_png(test_dir / name, array)

  info_messages = []
  monkeypatch.setattr(
    metrics_module.logger,
    "info",
    lambda message, *args, **kwargs: info_messages.append(message % args if args else message),
  )
  assert compute_psnr(str(true_dir), str(test_dir)) == (None, 3)
  assert len(info_messages) == 1
  assert "identical" in info_messages[0]
  assert "skip_inf=False" in info_messages[0]
  assert compute_psnr(str(true_dir), str(test_dir), skip_inf=False) == (float("inf"), 3)

  # Mixed finite + identical pairs: the default average skips the identical pair but counts it.
  _write_png(true_dir / "b.png", np.zeros((8, 8, 3), dtype=np.uint8))
  _write_png(test_dir / "b.png", np.full((8, 8, 3), 5, dtype=np.uint8))
  _write_png(true_dir / "c.png", np.zeros((8, 8, 3), dtype=np.uint8))
  _write_png(test_dir / "c.png", np.full((8, 8, 3), 10, dtype=np.uint8))
  expected = (calculate_psnr(np.zeros(
    (8, 8, 3), dtype=np.uint8), np.full(
      (8, 8, 3), 5, dtype=np.uint8)) + calculate_psnr(np.zeros(
        (8, 8, 3), dtype=np.uint8), np.full((8, 8, 3), 10, dtype=np.uint8))) / 2.0
  value, count = compute_psnr(str(true_dir), str(test_dir))
  assert count == 3
  assert value == pytest.approx(expected, rel=1e-9)
  assert compute_psnr(str(true_dir), str(test_dir), skip_inf=False) == (float("inf"), 3)

  empty_true = tmp_path / "only_true"
  empty_test = tmp_path / "only_test"
  empty_true.mkdir()
  empty_test.mkdir()
  _write_png(
    empty_true / "a.png",
    np.zeros((4, 4, 3), dtype=np.uint8),
  )
  _write_png(empty_test / "b.png", np.zeros((4, 4, 3), dtype=np.uint8))
  assert compute_psnr(str(empty_true), str(empty_test)) == (None, None)


def test_compute_psnr_file_rgba_and_backend_types(
  tmp_path,
  restore_psnr_type,
) -> None:
  import cv2
  from skimage.metrics import peak_signal_noise_ratio

  rgba = np.zeros((8, 8, 4), dtype=np.uint8)
  rgba[..., 0] = 10
  rgba[..., 1] = 20
  rgba[..., 2] = 30
  rgba[..., 3] = 255
  rgba_test = rgba.copy()
  rgba_test[..., 0] = 20
  rgba_test[..., 3] = 0
  rgb = rgba[..., :3]
  rgb_test = rgba_test[..., :3]

  rgba_true_path = _write_png(tmp_path / "rgba_true.png", rgba)
  rgba_test_path = _write_png(tmp_path / "rgba_test.png", rgba_test)
  rgb_true_path = _write_png(tmp_path / "rgb_true.png", rgb)
  rgb_test_path = _write_png(tmp_path / "rgb_test.png", rgb_test)

  # `cv2.imread` uses IMREAD_COLOR, so files are compared on 3 channels and lose the alpha channel.
  loaded_true = cv2.imread(rgba_true_path)
  loaded_test = cv2.imread(rgba_test_path)
  assert loaded_true.shape[2] == 3
  file_value = compute_psnr_file(rgba_true_path, rgba_test_path)
  assert np.isfinite(file_value)
  assert file_value == pytest.approx(calculate_psnr(loaded_true, loaded_test), rel=1e-12)
  assert file_value == pytest.approx(compute_psnr_file(rgb, rgb_test), rel=1e-12)
  assert file_value == pytest.approx(compute_psnr_file(rgb_true_path, rgb_test_path), rel=1e-12)
  # Array inputs keep all 4 channels, so the alpha difference changes the value.
  array_value = calculate_psnr(rgba, rgba_test)
  assert array_value == pytest.approx(_psnr_oracle(rgba, rgba_test, 255.0), rel=1e-9)
  assert array_value != pytest.approx(file_value, rel=1e-6)
  assert calculate_psnr(rgba, rgba_test, data_range=255.0) == pytest.approx(array_value, rel=1e-12)

  set_psnr_type("skimage")
  skimage_file_value = compute_psnr_file(rgb_true_path, rgb_test_path)
  assert skimage_file_value == pytest.approx(peak_signal_noise_ratio(loaded_true, loaded_test),
                                             rel=1e-6)
  assert skimage_file_value == pytest.approx(file_value, rel=1e-6)

  float_true = np.linspace(0.0, 0.5, 64, dtype=np.float32).reshape(8, 8)
  float_test = float_true + 0.1
  skimage_float = compute_psnr_file(float_true, float_test, data_range=1.0)
  assert skimage_float == pytest.approx(peak_signal_noise_ratio(float_true,
                                                                float_test,
                                                                data_range=1.0),
                                        rel=1e-6)


def test_compute_psnr_single_file_and_stub_dir_metric(tmp_path, monkeypatch) -> None:
  true_path = _write_png(tmp_path / "a.png", np.zeros((8, 8, 3), dtype=np.uint8))
  test_path = _write_png(tmp_path / "a_noisy.png", np.ones((8, 8, 3), dtype=np.uint8))
  value, count = compute_psnr(true_path, test_path)
  assert count == 1
  assert value == pytest.approx(calculate_psnr(np.zeros((8, 8, 3), dtype=np.uint8),
                                               np.ones((8, 8, 3), dtype=np.uint8)),
                                rel=1e-9)

  true_dir = tmp_path / "stub_true"
  test_dir = tmp_path / "stub_test"
  true_dir.mkdir()
  test_dir.mkdir()
  for name in ("0.png", "1.png", "2.png"):
    (true_dir / name).write_bytes(b"")
  for name in ("1.png", "2.png"):
    (test_dir / name).write_bytes(b"")

  seen = []

  def stub(true_file, test_file):
    seen.append((true_file, test_file))
    return 48.0 if true_file.endswith(test_file.rsplit("/", 1)[-1]) else -1.0

  value, count = compute_dir_metric(str(true_dir), str(test_dir), compute_file_func=stub)
  assert count == 2
  assert value == pytest.approx(48.0)
  assert len(seen) == 2
  assert all(token.endswith(".png") for _, token in seen)
