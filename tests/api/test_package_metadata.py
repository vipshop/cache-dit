"""Packaging metadata checks for the public installation extras."""

import tomllib
from pathlib import Path


def test_core_extra_installs_all_core_feature_families():
  pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
  extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"]

  assert extras["core"] == [
    "cache-dit[parallelism]",
    "cache-dit[quantization]",
    "cache-dit[serving]",
  ]
  assert set(extras["all"]) == {*extras["core"], "cache-dit[metrics]"}
  assert "cache-dit[ray]" in extras["serving"]
  assert {"av", "imageio", "imageio-ffmpeg"} <= set(extras["serving"])
