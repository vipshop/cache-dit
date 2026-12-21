#!/usr/bin/env python3
"""Compare paired CFG outputs without resizing, model downloads, or quality claims.

Requires NumPy. Pillow is needed only for image files. scikit-image is optional
for SSIM; use --ssim required to make its absence an explicit error. LPIPS and
semantic scorers are deliberately not loaded, installed, or downloaded here.

Examples:
  python metrics_cfg_outputs.py --reference native/latent.npy --candidate cfg/latent.npy \
      --kind latent --output latent_metrics.json
  python metrics_cfg_outputs.py --reference native/frames.npz --candidate cfg/frames.npz \
      --kind frames --layout THWC --output video_metrics.json
  python metrics_cfg_outputs.py --manifest comparisons.json --output metrics.json

The JSON "computed" status means metric computation succeeded. It is not an
accuracy acceptance decision. PSNR/SSIM measure fidelity to the selected
reference, not semantic quality or correctness of the reference itself.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

_CHUNK_ELEMENTS = 1_000_000
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _version(distribution):
  try:
    return importlib.metadata.version(distribution)
  except importlib.metadata.PackageNotFoundError:
    return None


def _sha256(path):
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _source(value, base):
  source = {"path": value} if isinstance(value, str) else dict(value)
  path = Path(source["path"]).expanduser()
  path = path if path.is_absolute() else base / path
  source["path"] = path.resolve()
  return source


def _load(source):
  path = source["path"]
  suffix = path.suffix.lower()
  key = source.get("key")
  if suffix == ".npy":
    if key is not None:
      raise ValueError("A key applies only to NPZ inputs: " + str(path))
    array = np.load(path, mmap_mode="r", allow_pickle=False)
  elif suffix == ".npz":
    with np.load(path, allow_pickle=False) as archive:
      if key is None:
        preferred = [
          name for name in ("frames", "images", "latents", "latent") if name in archive.files
        ]
        if len(preferred) == 1:
          key = preferred[0]
        elif len(archive.files) == 1:
          key = archive.files[0]
        else:
          raise ValueError("NPZ has multiple arrays; provide an explicit key: " + str(path))
      if key not in archive.files:
        raise ValueError("NPZ key {!r} missing from {}".format(key, path))
      array = np.asarray(archive[key])
  elif suffix in _IMAGE_SUFFIXES:
    from PIL import Image

    if key is not None:
      raise ValueError("An image file does not accept an NPZ key.")
    with Image.open(path) as image:
      array = np.asarray(image.convert("RGB"))
  else:
    raise ValueError("Use NPY, NPZ, or a Pillow image file: " + str(path))
  if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
    raise ValueError("Expected a real numeric array, got {}: {}".format(array.dtype, path))
  if array.size == 0:
    raise ValueError("Empty output array: " + str(path))
  metadata = {
    "path": str(path),
    "key": key,
    "shape": list(array.shape),
    "layout": source.get("layout"),
    "scope": source.get("scope"),
    "dtype": str(array.dtype),
    "file_sha256": _sha256(path)
  }
  return array, metadata


def _infer_kind(kind, source, metadata):
  if kind != "auto":
    return kind
  if source["path"].suffix.lower() in _IMAGE_SUFFIXES:
    return "image"
  key = metadata["key"]
  if key == "frames":
    return "frames"
  if key == "images":
    return "image"
  # An arbitrary NPY shape is not sufficient to distinguish latents from video.
  return "latent"


def _pixels(array, kind, layout):
  if layout is None:
    choices = ({
      2: "HW",
      3: "HWC",
      4: "BHWC"
    } if kind == "image" else {
      3: "HWC",
      4: "THWC",
      5: "BTHWC"
    })
    layout = choices.get(array.ndim)
  if layout is None:
    raise ValueError("Cannot infer a pixel layout; provide layout explicitly.")
  layout = layout.upper().replace("N", "B").replace("F", "T")
  if len(layout) != array.ndim or len(set(layout)) != len(layout):
    raise ValueError("Layout {!r} does not describe shape {}".format(layout, array.shape))
  if set(layout) - set("BTHWC") or "H" not in layout or "W" not in layout:
    raise ValueError("Pixel layouts use optional B/T plus H/W/C axes.")
  if kind == "image" and "T" in layout:
    raise ValueError("An image comparison cannot silently fold a time axis; use kind=frames.")
  axes = [layout.index(name) for name in "BTHWC" if name in layout]
  array = array.transpose(axes)
  if "C" not in layout:
    array = array[..., None]
  if array.shape[-1] not in (1, 3, 4):
    raise ValueError("Expected 1/3/4 pixel channels; specify a correct layout.")
  if np.issubdtype(array.dtype, np.unsignedinteger):
    scale = 1.0 / np.iinfo(array.dtype).max
  elif np.issubdtype(array.dtype, np.floating):
    scale = 1.0
  else:
    raise ValueError("Pixel arrays must be unsigned integers or floats in [0,1].")
  return array, scale


def _finite_number(value):
  if math.isinf(value):
    return "Infinity" if value > 0 else "-Infinity"
  if math.isnan(value):
    return None
  return float(value)


def _psnr(squared_error, count, data_range):
  if data_range is None:
    return None
  if squared_error == 0:
    return "Infinity"
  return 20 * math.log10(data_range) - 10 * math.log10(squared_error / count)


def numeric_metrics(reference,
                    candidate,
                    reference_scale=1.0,
                    candidate_scale=1.0,
                    data_range=None):
  """Compute streaming error statistics with bounded temporary float64 memory."""
  if reference.shape != candidate.shape:
    raise ValueError("Shape mismatch: reference {} vs candidate {}; no resize is performed.".format(
      reference.shape, candidate.shape))
  count = int(reference.size)
  if count == 0:
    raise ValueError("Cannot compare empty arrays.")
  absolute_sum = squared_sum = reference_squared_sum = max_abs = 0.0
  reference_min = candidate_min = math.inf
  reference_max = candidate_max = -math.inf
  invalid_reference = invalid_candidate = 0
  for start in range(0, count, _CHUNK_ELEMENTS):
    stop = min(start + _CHUNK_ELEMENTS, count)
    left = np.asarray(reference.flat[start:stop], dtype=np.float64) * reference_scale
    right = np.asarray(candidate.flat[start:stop], dtype=np.float64) * candidate_scale
    invalid_reference += int(np.count_nonzero(~np.isfinite(left)))
    invalid_candidate += int(np.count_nonzero(~np.isfinite(right)))
    if not np.isfinite(left).all() or not np.isfinite(right).all():
      continue
    difference = left - right
    absolute_sum += float(np.abs(difference).sum(dtype=np.float64))
    squared_sum += float(np.square(difference).sum(dtype=np.float64))
    reference_squared_sum += float(np.square(left).sum(dtype=np.float64))
    max_abs = max(max_abs, float(np.abs(difference).max()))
    reference_min, reference_max = min(reference_min,
                                       float(left.min())), max(reference_max, float(left.max()))
    candidate_min, candidate_max = min(candidate_min,
                                       float(right.min())), max(candidate_max, float(right.max()))
  if invalid_reference or invalid_candidate:
    raise ValueError("Non-finite values: reference={}, candidate={}.".format(
      invalid_reference, invalid_candidate))
  if not all(math.isfinite(value) for value in (absolute_sum, squared_sum, reference_squared_sum)):
    raise ValueError("Error statistics overflowed float64.")
  relative_l2 = (math.sqrt(squared_sum / reference_squared_sum) if reference_squared_sum else
                 (0.0 if squared_sum == 0 else math.inf))
  return {
    "elements": count,
    "max_abs": max_abs,
    "mae": absolute_sum / count,
    "rmse": math.sqrt(squared_sum / count),
    "relative_l2": _finite_number(relative_l2),
    "psnr_db": _psnr(squared_sum, count, data_range),
    "data_range": data_range,
    "reference_range": [reference_min, reference_max],
    "candidate_range": [candidate_min, candidate_max],
    "absolute_error_sum": absolute_sum,
    "squared_error_sum": squared_sum,
    "reference_squared_sum": reference_squared_sum,
  }


def _ssim_frames(reference, candidate, scales, mode, include_frames, data_range):
  leading = reference.shape[:-3]
  frames = list(np.ndindex(leading)) if leading else [()]
  result = {
    "frames": len(frames),
    "ssim_mean": None,
    "ssim_min": None,
    "ssim_status": "disabled" if mode == "off" else "unavailable"
  }
  available = importlib.util.find_spec("skimage") is not None
  if mode == "required" and not available:
    raise RuntimeError(
      "SSIM requires scikit-image; it is not installed. No download was attempted.")
  if mode == "off" or not available:
    result["ssim_note"] = "Disabled or scikit-image unavailable; no SSIM value was fabricated."
    if not include_frames:
      return result
  minimum_dimension = min(reference.shape[-3:-1])
  win_size = min(7, minimum_dimension)
  win_size -= int(win_size % 2 == 0)
  if win_size < 3:
    if mode == "required":
      raise ValueError("SSIM needs spatial dimensions of at least 3 pixels.")
    available = False
    result["ssim_status"] = "spatial_dimensions_too_small"
  if mode != "off" and available:
    try:
      from skimage.metrics import structural_similarity
    except Exception as exc:
      if mode == "required":
        raise RuntimeError("Installed scikit-image could not be imported: " + str(exc)) from exc
      available = False
      result.update(ssim_status="unavailable_import_error", ssim_note=str(exc))
  values, details = [], []
  for index in frames:
    left = np.asarray(reference[index], dtype=np.float64) * scales[0]
    right = np.asarray(candidate[index], dtype=np.float64) * scales[1]
    value = None
    if mode != "off" and available:
      value = float(
        structural_similarity(left,
                              right,
                              data_range=data_range,
                              channel_axis=-1,
                              win_size=win_size))
      if not math.isfinite(value):
        raise ValueError("SSIM returned a non-finite result.")
      values.append(value)
    if include_frames:
      frame = numeric_metrics(left, right, data_range=data_range)
      frame.update(index=list(index), ssim=value)
      details.append(frame)
  if values:
    result.update(ssim_mean=float(np.mean(values)), ssim_min=min(values), ssim_status="computed")
  if include_frames:
    result["frame_metrics"] = details
  return result


def _cache_semantics(comparison):
  reference = comparison.get("reference_approximate_cache")
  candidate = comparison.get("approximate_cache")
  if any(value is not None and type(value) is not bool for value in (reference, candidate)):
    raise ValueError("Cache flags must be booleans, not strings or integers.")
  if reference is None or candidate is None:
    return "cache_semantics_not_declared"
  if candidate:
    return "approximate_cache_vs_" + ("cached_reference" if reference else "uncached_reference")
  return "uncached_vs_" + ("cached_reference" if reference else "uncached_reference")


def compare(comparison, base, ssim_mode="auto", include_frames=False):
  reference_source = _source(comparison["reference"], base)
  candidate_source = _source(comparison["candidate"], base)
  reference, reference_meta = _load(reference_source)
  candidate, candidate_meta = _load(candidate_source)
  requested_kind = comparison.get("kind", "auto")
  kind = _infer_kind(requested_kind, reference_source, reference_meta)
  other_kind = _infer_kind(requested_kind, candidate_source, candidate_meta)
  if kind not in ("image", "frames", "latent") or kind != other_kind:
    raise ValueError("Declare a common kind=latent/image/frames for both paired outputs.")
  data_range = comparison.get("data_range")
  if data_range is not None and (type(data_range) not in (int, float)
                                 or not math.isfinite(data_range) or data_range <= 0):
    raise ValueError("data_range must be a finite positive number.")
  reference_scale = candidate_scale = 1.0
  if kind != "latent":
    if data_range not in (None, 1, 1.0):
      raise ValueError("Pixel outputs are normalized to [0,1]; their data_range is 1.")
    reference, reference_scale = _pixels(reference, kind, reference_source.get("layout"))
    candidate, candidate_scale = _pixels(candidate, kind, candidate_source.get("layout"))
    data_range = 1.0
  else:
    if (reference_source.get("layout") is not None and candidate_source.get("layout") is not None
        and reference_source["layout"] != candidate_source["layout"]):
      raise ValueError(
        "Latent layouts differ; export a common layout instead of silently permuting.")
    reference_scope = reference_source.get("scope", comparison.get("latent_scope"))
    candidate_scope = candidate_source.get("scope", comparison.get("latent_scope"))
    if reference_scope != candidate_scope:
      raise ValueError("Latent scopes differ or one is undeclared; scheduler output and native "
                       "VAE decode input must not be silently mixed.")
    reference_meta["scope"] = reference_scope
    candidate_meta["scope"] = candidate_scope
  metrics = numeric_metrics(reference, candidate, reference_scale, candidate_scale, data_range)
  if kind != "latent":
    bounds = metrics["reference_range"] + metrics["candidate_range"]
    if min(bounds) < -1e-6 or max(bounds) > 1 + 1e-6:
      raise ValueError(
        "Decoded float pixels must be in [0,1]. Use kind=latent for unbounded arrays.")
    metrics.update(
      _ssim_frames(reference, candidate, (reference_scale, candidate_scale), ssim_mode,
                   include_frames, data_range))
  else:
    metrics.update(ssim_mean=None, ssim_status="not_applicable_to_latents")
    if data_range is None:
      metrics["psnr_note"] = "Unbounded latents have no assumed range; set data_range explicitly."
  result = {
    key: value
    for key, value in comparison.items() if key not in ("reference", "candidate")
  }
  result.update(status="computed",
                kind=kind,
                comparison_semantics=_cache_semantics(comparison),
                reference=reference_meta,
                candidate=candidate_meta,
                compared_shape=list(reference.shape),
                metrics=metrics)
  return result


def aggregate(comparisons):
  groups = {}
  for item in comparisons:
    if item["status"] != "computed":
      continue
    key = (item.get("model",
                    "unspecified"), item.get("baseline_mode",
                                             "unspecified"), item.get("mode", "unspecified"),
           item["kind"], item["comparison_semantics"], item["metrics"]["data_range"])
    groups.setdefault(key, []).append(item)
  results = []
  for key, items in sorted(groups.items(), key=lambda pair: str(pair[0])):
    metrics = [item["metrics"] for item in items]
    count = sum(row["elements"] for row in metrics)
    squared_sum = sum(row["squared_error_sum"] for row in metrics)
    reference_sum = sum(row["reference_squared_sum"] for row in metrics)
    finite_psnr = [row["psnr_db"] for row in metrics if isinstance(row["psnr_db"], (int, float))]
    ssim = [row["ssim_mean"] for row in metrics if row.get("ssim_mean") is not None]
    relative_l2 = math.sqrt(
      squared_sum / reference_sum) if reference_sum else (0.0 if squared_sum == 0 else math.inf)
    results.append({
      "model": key[0],
      "baseline_mode": key[1],
      "mode": key[2],
      "kind": key[3],
      "comparison_semantics": key[4],
      "data_range": key[5],
      "samples": len(items),
      "sample_ids": [item.get("sample_id") for item in items],
      "elements": count,
      "max_abs": max(row["max_abs"] for row in metrics),
      "mae_element_weighted": sum(row["absolute_error_sum"] for row in metrics) / count,
      "rmse_element_weighted": math.sqrt(squared_sum / count),
      "relative_l2": _finite_number(relative_l2),
      "psnr_db_from_pooled_mse": _psnr(squared_sum, count, key[5]),
      "psnr_finite_sample_mean_db": float(np.mean(finite_psnr)) if finite_psnr else None,
      "psnr_infinite_samples": sum(row["psnr_db"] == "Infinity" for row in metrics),
      "ssim_sample_mean": float(np.mean(ssim)) if ssim else None,
      "ssim_samples_computed": len(ssim),
    })
  return results


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", type=Path)
  parser.add_argument("--reference", type=Path)
  parser.add_argument("--candidate", type=Path)
  parser.add_argument("--kind", choices=("auto", "latent", "image", "frames"), default="auto")
  parser.add_argument("--layout", help="Pixel layout, e.g. HWC/CHW/THWC/TCHW/BTHWC/BTCHW.")
  parser.add_argument("--reference-key")
  parser.add_argument("--candidate-key")
  parser.add_argument("--latent-scope", help="Declare the common capture point for a latent pair.")
  parser.add_argument("--data-range", type=float, help="Explicit range for latent PSNR only.")
  parser.add_argument("--sample-id", default="single")
  parser.add_argument("--model", default="unspecified")
  parser.add_argument("--baseline-mode", default="native_uncached")
  parser.add_argument("--mode", default="cfg_uncached")
  parser.add_argument("--approximate-cache", action="store_true")
  parser.add_argument("--reference-approximate-cache", action="store_true")
  parser.add_argument("--ssim", choices=("auto", "off", "required"), default="auto")
  parser.add_argument("--include-frame-metrics", action="store_true")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args(argv)
  manifest_status = None
  if args.manifest:
    if args.reference or args.candidate:
      parser.error("Use either --manifest or --reference/--candidate.")
    manifest = json.loads(args.manifest.read_text())
    if isinstance(manifest, dict):
      manifest_status = manifest.get("status")
    comparisons = manifest if isinstance(manifest, list) else manifest["comparisons"]
    base = args.manifest.resolve().parent
  else:
    if args.reference is None or args.candidate is None:
      parser.error("Provide --manifest or both --reference and --candidate.")
    comparisons = [{
      "sample_id": args.sample_id,
      "model": args.model,
      "baseline_mode": args.baseline_mode,
      "mode": args.mode,
      "approximate_cache": args.approximate_cache,
      "reference_approximate_cache": args.reference_approximate_cache,
      "kind": args.kind,
      "data_range": args.data_range,
      "latent_scope": args.latent_scope,
      "reference": {
        "path": str(args.reference),
        "key": args.reference_key,
        "layout": args.layout
      },
      "candidate": {
        "path": str(args.candidate),
        "key": args.candidate_key,
        "layout": args.layout
      },
    }]
    base = Path.cwd()
  if not isinstance(comparisons, list) or not comparisons:
    parser.error("comparisons must be a nonempty list; an empty run is not a completed evaluation.")
  results = []
  for comparison in comparisons:
    try:
      results.append(compare(comparison, base, args.ssim, args.include_frame_metrics))
    except Exception as exc:
      metadata = ({
        key: value
        for key, value in comparison.items() if key not in ("reference", "candidate")
      } if isinstance(comparison, dict) else {})
      results.append(dict(metadata, status="failed", error=type(exc).__name__ + ": " + str(exc)))
  failures = sum(item["status"] == "failed" for item in results)
  upstream_incomplete = manifest_status in {
    "failed", "partial_or_failed", "incomplete_or_failed", "running", "interrupted"
  }
  report = {
    "schema_version":
    1,
    "status":
    "computed" if failures == 0 and not upstream_incomplete else "partial_or_failed",
    "input_manifest_status":
    manifest_status,
    "scope":
    "offline paired numerical fidelity; no resizing or acceptance threshold",
    "semantic_quality_evaluated":
    False,
    "notes": [
      "PSNR/SSIM compare to the chosen reference, not semantic quality or reference correctness.",
      "Computed metrics are evidence, not an automatic quality acceptance decision.",
      "Infinity is encoded as a string to keep strict JSON valid.",
      "LPIPS/CLIP/ImageReward are not loaded or downloaded by this tool.",
      "Pixel metrics use unsigned-integer normalization or supplied float pixels in [0,1].",
    ],
    "environment": {
      "python": platform.python_version(),
      "numpy": np.__version__,
      "pillow": _version("pillow"),
      "scikit_image": _version("scikit-image")
    },
    "comparisons_computed":
    len(results) - failures,
    "comparisons_failed":
    failures,
    "comparisons":
    results,
    "aggregates":
    aggregate(results),
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
  print("computed={}, failed={}, report={}".format(len(results) - failures, failures, args.output))
  return int(failures > 0 or upstream_incomplete)


if __name__ == "__main__":
  sys.exit(main())
