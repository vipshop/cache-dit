"""Render semantic-labeled benchmark charts and comparison visuals with table-matching labels.

Provides metric helpers (PSNR/SSIM, mel-SSIM, ffprobe check, throughput/monthly fields) and a
JSON-spec driven renderer that records every numeric label into labels_manifest.json for
downstream verification by verify_bench_report.py. Labels containing T1/T2 variants fail fast.

Spec JSON format (all top-level keys optional):
  {
    "bars": [{
      "filename": "h3_perf.png", "pair_key": "part1_h3",
      "suptitle": "...", "footnote": "line1\nline2", "figsize": [13, 5.1], "dpi": 160,
      "panels": [{
        "title": "...", "ylabel": "...", "xticks": ["BF16", "FP8\\n+DBCache"],
        "series": [{"label": "12h/day", "values": [11.5, 41.8], "fmt": "{:.1f} h", "color": "#5AD8A6"}],
        "inner_labels": ["1.00×", "3.64×"],
        "ref_lines": [{"y": 0.6383, "label": "SGLang vs vLLM-Omni", "fmt": "{:.4f}"}],
        "ylim_mult": 1.2, "fontsize_xticks": 8.5, "fontsize_barlabel": 8.5
      }], "metrics": ["extra label also in paired table"]
    }],
    "keyframes": [{
      "filename": "kf.png", "pair_key": "k1", "title": "...", "subtitles": ["..."],
      "video_paths": ["a.mp4", "b.mp4"], "row_labels": ["row A | 1.00 s", "row B | 2.00 s"],
      "frame_indices": [0, 31, 62, 93, 123], "thumb_width": 400, "thumb_height": 0,
      "fontfile": "/path/to/DejaVuSans.ttf", "metrics": ["20/49"]
    }],
    "image_grids": [{
      "filename": "grid.png", "pair_key": "g1", "title": "...", "subtitles": ["..."],
      "image_paths": ["a.png", "b.png"], "col_headers": ["A", "B"],
      "col_sublines": ["0.54 s", "0.56 s"], "col_notes": ["PSNR=30.59", "PSNR=inf"],
      "col_width": 480, "fontfile": "/path/to/DejaVuSans.ttf", "metrics": []
    }],
    "side_videos": [{
      "basename": "side", "pair_key": "v1", "video_paths": ["a.mp4", "b.mp4"],
      "labels": ["BF16 (162.10 s)", "FP8 (44.53 s)"],
      "panel_width": 640, "panel_height": 366, "pad_h": 36, "fps": 12, "font_size": 18,
      "fontfile": "/path/to/DejaVuSans.ttf", "crf": 22,
      "audio_from": 0, "metrics": ["162.10 s", "44.53 s"], "formats": ["mp4", "gif"]
    }]
  }

Run: python bench_charts.py --spec spec.json --out-dir out_charts
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

FORBIDDEN_TOKEN_RE = re.compile(
  r"(?<![A-Za-z0-9_])T[12](?![A-Za-z0-9_])|测试\s*[12](?!\d)|Test\s*[12](?!\d)|【测试\s*[12](?!\d)")
DEFAULT_COLORS = ["#5B8FF9", "#5AD8A6", "#F6BD16", "#F6903D", "#9270CA"]


def assert_no_t1_t2(text):
  """Raise ValueError if text contains forbidden T1/T2 or Test1/测试1 variants.

  :param text: Label or free text to validate (T2VA and T2I are allowed).
  :returns: The validated text unchanged.
  """
  s = str(text)
  if FORBIDDEN_TOKEN_RE.search(s):
    raise ValueError(f"Forbidden T1/T2 label variant in {s!r}; use semantic labels instead")
  return s


def throughput_fields(lat_s, g, is_h3, hours_per_day=(12, 24), clip_sec=124.0 / 24.0):
  """Compute per-GPU, multi-GPU and monthly throughput fields from latency.

  ``is_h3=True`` models one multi-GPU video instance running on ``g`` GPUs together.
  ``is_h3=False`` models ``g`` independent single-GPU image replicas in parallel.

  :param lat_s: Mean latency in seconds.
  :param g: GPUs per instance (is_h3=True) or independent single-GPU replicas (is_h3=False).
  :param is_h3: True for multi-GPU video instance metrics; False for single-GPU image replicas.
  :param hours_per_day: Tuple of daily active hours for monthly capacity columns.
  :param clip_sec: Duration of one video clip in seconds (124 frames at 24 fps = 5.1667).
  :returns: Dictionary with throughput and monthly capacity fields.
  """
  per_gpu_min = 60.0 / (lat_s * g) if is_h3 else 60.0 / lat_s
  full_g_min = g * per_gpu_min
  out = {
    "latency_s": round(lat_s, 4),
    "gpus_per_instance": g,
    "per_gpu_per_min": round(per_gpu_min, 3),
    "full_instance_per_min": round(full_g_min, 3),
    "gpu_s_per_unit": round(g * lat_s if is_h3 else lat_s, 2),
  }
  for h in hours_per_day:
    months_s = h * 3600.0 * 30.0
    n_units = months_s / lat_s if is_h3 else (g * months_s) / lat_s
    key = f"{int(h)}h"
    if is_h3:
      out[f"clips_month_{key}"] = round(n_units, 0)
      out[f"video_s_month_{key}"] = round(n_units * clip_sec, 0)
      out[f"video_h_month_{key}"] = round(n_units * clip_sec / 3600.0, 2)
      out[f"rt_factor_{key}"] = round(clip_sec / lat_s, 4)
    else:
      out[f"imgs_month_{key}"] = round(n_units, 0)
      out[f"imgs_m_month_{key}"] = round(n_units / 1e6, 2)
  return out


def load_rgb(path, size=None):
  """Load an image as float32 RGB array in [0, 1].

  :param path: Image file path.
  :param size: Optional (width, height) resize target using Lanczos.
  :returns: numpy float32 array of shape (H, W, 3).
  """
  import numpy as np
  from PIL import Image

  im = Image.open(path).convert("RGB")
  if size is not None and im.size != tuple(size):
    im = im.resize(tuple(size), Image.Resampling.LANCZOS)
  return np.asarray(im, dtype=np.float32) / 255.0


def psnr_ssim(ref, cand):
  """Compute PSNR (dB) and SSIM in the [0, 1] float domain (avoids uint8 wraparound).

  :param ref: Reference float array in [0, 1].
  :param cand: Candidate float array in [0, 1].
  :returns: Tuple (psnr_db rounded to 2 decimals or inf, ssim rounded to 4 decimals).
  """
  import numpy as np
  from skimage.metrics import peak_signal_noise_ratio, structural_similarity

  a = np.asarray(ref, dtype=np.float64)
  b = np.asarray(cand, dtype=np.float64)
  if float(np.max(np.abs(a - b))) == 0.0:
    return float("inf"), 1.0
  p = float(peak_signal_noise_ratio(a, b, data_range=1.0))
  s = float(structural_similarity(a, b, channel_axis=-1, data_range=1.0))
  return round(p, 2), round(s, 4)


def decode_video_frames(path):
  """Decode all video frames of an MP4 file to uint8 RGB arrays.

  :param path: Video file path readable by PyAV.
  :returns: List of numpy uint8 arrays (H, W, 3).
  """
  import av

  container = av.open(str(path))
  frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
  container.close()
  return frames


def ffprobe_info(path):
  """Inspect video width, height, exact frame count, fps and audio stream presence.

  :param path: Media file path.
  :returns: Dict with width, height, nb_read_frames, fps and has_audio.
  """
  cmd = [
    "ffprobe",
    "-v",
    "error",
    "-count_frames",
    "-show_entries",
    "stream=codec_type,width,height,nb_read_frames,r_frame_rate",
    "-of",
    "json",
    str(path),
  ]
  info = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
  streams = info.get("streams", [])
  v = next((s for s in streams if s.get("codec_type") == "video"), {})
  a = next((s for s in streams if s.get("codec_type") == "audio"), {})
  return {
    "width": v.get("width"),
    "height": v.get("height"),
    "nb_read_frames": int(v.get("nb_read_frames") or 0),
    "fps": v.get("r_frame_rate"),
    "has_audio": bool(a),
  }


def _mel_spec(wav, sr=32000):
  import numpy as np

  def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

  def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

  n_fft, hop, n_mels = 1024, 256, 80
  mels = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2)
  bins = np.floor((n_fft + 1) * mel_to_hz(mels) / sr).astype(int)
  fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
  for m in range(1, n_mels + 1):
    f0, f1, f2 = bins[m - 1], bins[m], bins[m + 1]
    if f1 == f0:
      f1 = f0 + 1
    if f2 == f1:
      f2 = f1 + 1
    for k in range(f0, min(f1, fb.shape[1])):
      fb[m - 1, k] = (k - f0) / max(1, f1 - f0)
    for k in range(f1, min(f2, fb.shape[1])):
      fb[m - 1, k] = (f2 - k) / max(1, f2 - f1)
  win = np.hanning(n_fft).astype(np.float32)
  if len(wav) == 0:
    wav = np.zeros(1, dtype=np.float32)
  mode = "reflect" if len(wav) > n_fft // 2 else "edge"
  pad = np.pad(wav, (n_fft // 2, n_fft // 2), mode=mode)
  n_frames = max(1, (len(pad) - n_fft) // hop + 1)
  frames = np.lib.stride_tricks.as_strided(pad,
                                           shape=(n_frames, n_fft),
                                           strides=(pad.strides[0] * hop, pad.strides[0]))
  spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
  mel = spec @ fb.T
  db = np.clip(10.0 * np.log10(np.maximum(mel, 1e-10)), -80.0, 0.0) + 80.0
  return (db / 80.0).T


def audio_metrics(ref_mp4, cand_mp4, work_dir):
  """Compute audio mel-SSIM between two video files after stereo 32 kHz extraction.

  :param ref_mp4: Reference video with audio track.
  :param cand_mp4: Candidate video with audio track.
  :param work_dir: Scratch directory to store extracted wav files.
  :returns: mel-SSIM rounded to 4 decimals (skimage structural_similarity, win_size=7).
  """
  import subprocess as sp

  import soundfile as sf
  from skimage.metrics import structural_similarity

  work_dir = Path(work_dir)
  work_dir.mkdir(parents=True, exist_ok=True)
  wavs = []
  for name, src in (("ref.wav", ref_mp4), ("cand.wav", cand_mp4)):
    if not ffprobe_info(src)["has_audio"]:
      raise ValueError(f"No audio stream in {src}; cannot compute mel-SSIM")
    dst = work_dir / name
    sp.run(
      ["ffmpeg", "-y", "-v", "error", "-i",
       str(src), "-vn", "-ac", "2", "-ar", "32000",
       str(dst)],
      check=True,
    )
    data, _ = sf.read(str(dst), dtype="float32", always_2d=True)
    wavs.append(data.mean(axis=1))
  n = min(len(wavs[0]), len(wavs[1]))
  if n < 1536:
    raise ValueError(
      f"Audio too short ({n} samples at 32 kHz, need >= 1536 for win_size=7 mel-SSIM)")
  ms = float(
    structural_similarity(_mel_spec(wavs[0][:n]),
                          _mel_spec(wavs[1][:n]),
                          data_range=1.0,
                          win_size=7))
  return round(ms, 4)


def _font_path():
  import matplotlib

  return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")


def _rec(manifest, key, pair_key, items):
  entry = manifest.setdefault(key, {"pair_key": pair_key, "metrics": []})
  for x in items:
    if x is not None and str(x) and str(x) not in entry["metrics"]:
      entry["metrics"].append(str(x))


def _check_texts(*texts):
  for t in texts:
    if t is not None:
      assert_no_t1_t2(t)


def _extract_float_strs(texts):
  found = []
  for t in texts:
    for m in re.findall(r"\d+\.\d+", str(t)):
      if m not in found:
        found.append(m)
  return found


def render_bars(spec, out_dir):
  """Render one multi-panel bar chart and record its numeric labels into manifest.

  :param spec: One entry from the top-level 'bars' list of the spec JSON.
  :param out_dir: Output directory Path.
  :returns: Dict mapping output file name to its manifest entry.
  """
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  import numpy as np

  filename = spec["filename"]
  pair_key = spec.get("pair_key", filename)
  _check_texts(filename, spec.get("suptitle"), spec.get("footnote"))
  panels = spec["panels"]
  figsize = tuple(spec.get("figsize", [13.0, 4.8]))
  dpi = int(spec.get("dpi", 160))
  fig, axes = plt.subplots(1, len(panels), figsize=figsize)
  if len(panels) == 1:
    axes = [axes]
  metrics = []

  for ax, p in zip(axes, panels):
    _check_texts(p.get("title"), p.get("ylabel"), *p.get("xticks", []))
    xt = [assert_no_t1_t2(x) for x in p["xticks"]]
    series = p["series"]
    n = len(xt)
    ns = len(series)
    x = np.arange(n)
    width = 0.58 if ns == 1 else min(0.8 / ns, 0.38)
    all_vals = []
    for si, s in enumerate(series):
      vals = list(s["values"])
      all_vals.extend(vals)
      color = s.get("color") or DEFAULT_COLORS[si % len(DEFAULT_COLORS)]
      offset = 0.0 if ns == 1 else (si - (ns - 1) / 2.0) * width
      bars = ax.bar(x + offset,
                    vals,
                    width=width,
                    color=color,
                    label=s.get("label") if ns > 1 else None)
      fmt = s.get("fmt", "{:.2f} s")
      lbls = [fmt.format(v) for v in vals]
      lbl_kw = {}
      if p.get("ref_lines"):
        lbl_kw["bbox"] = dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.92)
      ax.bar_label(bars, labels=lbls, padding=3, fontsize=p.get("fontsize_barlabel", 9.0), **lbl_kw)
      metrics.extend(lbls)
      if s.get("label") and ns > 1:
        _check_texts(s["label"])
    ax.set_xticks(x)
    ax.set_xticklabels(xt, fontsize=p.get("fontsize_xticks", 8.5))
    if p.get("title"):
      ax.set_title(p["title"], fontsize=p.get("title_size", 10.5))
    if p.get("ylabel"):
      ax.set_ylabel(p["ylabel"], fontsize=10)
    inner_labels = p.get("inner_labels") or []
    if inner_labels and len(inner_labels) != n:
      raise ValueError(f"inner_labels length {len(inner_labels)} != xticks length {n}")
    ylim_mult = p.get("ylim_mult", 1.22)
    if inner_labels and ns > 1:
      ylim_mult = max(ylim_mult, 1.36)
    ax.set_ylim(0, max(all_vals) * ylim_mult)
    for i, il in enumerate(inner_labels):
      _check_texts(il)
      col_top = max(s["values"][i] for s in series)
      y_pos = col_top * 0.5 if ns == 1 else col_top * 1.18
      il_kw = {}
      if p.get("ref_lines") or ns > 1:
        il_kw["bbox"] = dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.92)
      ax.text(x[i],
              y_pos,
              il,
              ha="center",
              va="center" if ns == 1 else "bottom",
              fontsize=11,
              fontweight="bold",
              color="#1F2328",
              **il_kw)
      metrics.append(il)

    ref_lines = p.get("ref_lines") or []
    for r in ref_lines:
      _check_texts(r.get("label"))
      yv = float(r["y"])
      fmt = r.get("fmt", "{:.4f}")
      val_s = fmt.format(yv)
      legend_txt = f"{r['label']} ({val_s})" if r.get("label") else val_s
      ax.plot([], [], color="#444444", linestyle="--", linewidth=1.2, label=legend_txt)
      ax.axhline(yv, color="#444444", linestyle="--", linewidth=1.1)
      metrics.append(val_s)
    if ns > 1 or ref_lines:
      ax.legend(fontsize=p.get("fontsize_legend", 8.0),
                loc=p.get("legend_loc", "upper right"),
                framealpha=1.0,
                edgecolor="#CCCCCC")

  has_fn = bool(spec.get("footnote"))
  bottom = 0.09 if has_fn else 0.02
  top = 0.92 if spec.get("suptitle") else 0.98
  if spec.get("suptitle"):
    fig.suptitle(spec["suptitle"], fontsize=spec.get("suptitle_size", 12))
  if has_fn:
    fig.text(0.5,
             0.012,
             spec["footnote"],
             ha="center",
             va="bottom",
             fontsize=8.8,
             color="#333333",
             linespacing=1.5)
    for ln in str(spec["footnote"]).splitlines():
      metrics.extend(_extract_float_strs([ln]))
  fig.tight_layout(rect=[0, bottom, 1, top])
  out_path = Path(out_dir) / filename
  fig.savefig(out_path, dpi=dpi)
  plt.close(fig)

  manifest = {}
  extra = spec.get("metrics") or []
  _rec(manifest, filename, pair_key, metrics + list(extra))
  return manifest


def render_keyframes(spec, out_dir):
  """Render a multi-row video keyframe comparison grid with per-row labels above frames.

  :param spec: One entry from the top-level 'keyframes' list of the spec JSON.
  :param out_dir: Output directory Path.
  :returns: Dict mapping output file name to its manifest entry.
  """
  from PIL import Image, ImageDraw, ImageFont

  filename = spec["filename"]
  pair_key = spec.get("pair_key", filename)
  idxs = list(spec.get("frame_indices", [0, 31, 62, 93, 123]))
  tw = int(spec.get("thumb_width", 420))
  th_fixed = int(spec.get("thumb_height", 0)) or 0
  font_path = spec.get("fontfile") or _font_path()
  rows = []
  for vp in spec["video_paths"]:
    import av
    container = av.open(str(vp))
    frames = []
    max_idx = max(idxs)
    for i, fr in enumerate(container.decode(video=0)):
      if i > max_idx:
        break
      frames.append(fr.to_ndarray(format="rgb24"))
    container.close()
    if frames:
      h, w = frames[0].shape[:2]
      rows.append((frames, th_fixed or round(tw * h / w)))
    else:
      rows.append(([], th_fixed or round(tw * 9 / 16)))

  title = spec.get("title", "")
  subtitles = list(spec.get("subtitles") or [])
  row_labels = list(spec["row_labels"])
  _check_texts(title, *subtitles, *row_labels)
  header_h = (44 if title else 12) + 26 * len(subtitles) + 10
  label_h = 30
  gap = 8
  canvas_w = len(idxs) * (tw + gap) - gap + 24
  canvas_h = header_h + sum(rth + label_h + 10 for _, rth in rows) + 12
  canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
  draw = ImageDraw.Draw(canvas)
  f_title = ImageFont.truetype(font_path, 20)
  f_sub = ImageFont.truetype(font_path, 15)
  f_row = ImageFont.truetype(font_path, max(14, round(tw * 0.045)))
  y = 10
  if title:
    draw.text((12, y), title, font=f_title, fill="black")
    y += 34
  for s in subtitles:
    draw.text((12, y), s, font=f_sub, fill="#333333")
    y += 24

  y0 = header_h
  for r, (frames, rth) in enumerate(rows):
    lbl = row_labels[r] if r < len(row_labels) else Path(spec["video_paths"][r]).stem
    draw.text((12, y0), lbl, font=f_row, fill="black")
    for c, idx in enumerate(idxs):
      if not frames:
        continue
      fi = min(idx, len(frames) - 1)
      im = Image.fromarray(frames[fi]).resize((tw, rth), Image.Resampling.LANCZOS)
      canvas.paste(im, (12 + c * (tw + gap), y0 + label_h))
    y0 += rth + label_h + 10
  out_path = Path(out_dir) / filename
  canvas.save(out_path)

  metrics = _extract_float_strs(row_labels) + _extract_float_strs(subtitles)
  metrics += list(spec.get("metrics") or [])
  manifest = {}
  _rec(manifest, filename, pair_key, metrics)
  return manifest


def render_image_grid(spec, out_dir):
  """Render an N-column side-by-side image comparison grid with header lines above images.

  :param spec: One entry from the top-level 'image_grids' list of the spec JSON.
  :param out_dir: Output directory Path.
  :returns: Dict mapping output file name to its manifest entry.
  """
  from PIL import Image, ImageDraw, ImageFont

  filename = spec["filename"]
  pair_key = spec.get("pair_key", filename)
  w = int(spec.get("col_width", 480))
  gap = 12
  headers = list(spec.get("col_headers") or [])
  sublines = list(spec.get("col_sublines") or [])
  notes = list(spec.get("col_notes") or [])
  subtitles = list(spec.get("subtitles") or [])
  title = spec.get("title", "")
  _check_texts(title, *headers, *sublines, *notes, *subtitles)

  n = len(spec["image_paths"])
  cols = []
  for i in range(n):
    col_lines = []
    if i < len(headers):
      col_lines.append((headers[i], 19, "black"))
    if i < len(sublines):
      col_lines.append((sublines[i], 16, "#222222"))
    if i < len(notes) and notes[i]:
      col_lines.append((notes[i], 14, "#444444"))
    cols.append(col_lines)
  max_lines = max((len(c) for c in cols), default=1)
  top = (36 if title else 10) + 24 * len(subtitles) + 26 * max_lines + 12

  img_hs = []
  for im_path in spec["image_paths"]:
    with Image.open(im_path) as src_im:
      iw, ih = src_im.size
    img_hs.append(round(w * ih / iw))
  canvas_w = n * w + (n - 1) * gap + 24
  canvas = Image.new("RGB", (canvas_w, top + max(img_hs) + 16), "white")
  draw = ImageDraw.Draw(canvas)
  font_path = spec.get("fontfile") or _font_path()
  if title:
    draw.text((16, 8), title, font=ImageFont.truetype(font_path, 22), fill="black")
  y_sub = 36 if title else 10
  for s in subtitles:
    draw.text((16, y_sub), s, font=ImageFont.truetype(font_path, 16), fill="#333333")
    y_sub += 24
  base_y = (36 if title else 10) + 24 * len(subtitles)
  for i, im_path in enumerate(spec["image_paths"]):
    x = 12 + i * (w + gap)
    yy = base_y
    for text, sz, color in cols[i]:
      draw.text((x, yy), text, font=ImageFont.truetype(font_path, sz), fill=color)
      yy += 26
    with Image.open(im_path) as src_im:
      im = src_im.convert("RGB").resize((w, img_hs[i]), Image.Resampling.LANCZOS)
      canvas.paste(im, (x, top))
  canvas.save(Path(out_dir) / filename)

  flat = [t for c in cols for t, _, _ in c]
  metrics = _extract_float_strs(flat) + list(spec.get("metrics") or [])
  manifest = {}
  _rec(manifest, filename, pair_key, metrics)
  return manifest


def _ff_escape(text):
  return str(text).replace("\\", "\\\\").replace(":", "\\:").replace("'", "'\\''")


def render_side_videos(spec, out_dir):
  """Render side-by-side comparison MP4 and/or GIF with drawbox white header and drawtext labels.

  Uses drawbox on hstacked exact-size panels (avoids pad height clamping issues) and two-pass
  palette generation for GIF.

  :param spec: One entry from the top-level 'side_videos' list of the spec JSON.
  :param out_dir: Output directory Path.
  :returns: Dict mapping each output file name to its manifest entry.
  """
  out_dir = Path(out_dir)
  base = spec["basename"]
  pair_key = spec.get("pair_key", base)
  paths = [str(p) for p in spec["video_paths"]]
  labels = list(spec["labels"])
  for lb in labels:
    assert_no_t1_t2(lb)
  pw = max(2, int(spec.get("panel_width", 560)))
  pw -= pw % 2
  if "panel_height" in spec:
    ph = int(spec["panel_height"])
  else:
    info = ffprobe_info(paths[0])
    ph = round(pw * info["height"] / info["width"])
  ph = max(2, ph - (ph % 2))
  pad_h = int(spec.get("pad_h", 36))
  fps = int(spec.get("fps", 12))
  fs = int(spec.get("font_size", 17))
  font = _ff_escape(spec.get("fontfile") or _font_path())

  ins = []
  for p in paths:
    ins += ["-i", p]
  seg_parts = []
  draw_parts = []
  for i, lb in enumerate(labels):
    seg_parts.append(f"[{i}:v]scale={pw}:{ph},fps={fps},setsar=1[s{i}]")
    txt = _ff_escape(lb)
    draw_parts.append(
      f"drawtext=fontfile='{font}':text='{txt}':x={i * pw + 10}:y=8:fontsize={fs}:fontcolor=black")
  total_w = pw * len(paths)
  chain = (
    ";".join(seg_parts) + ";" + "".join(f"[s{i}]" for i in range(len(paths))) +
    f"hstack=inputs={len(paths)},drawbox=x=0:y=0:w={total_w}:h={pad_h}:color=white@1:t=fill," +
    ",".join(draw_parts))

  fmts = spec.get("formats") or ["mp4", "gif"]
  manifest = {}
  metrics = _extract_float_strs(labels) + list(spec.get("metrics") or [])
  if "mp4" in fmts:
    mp4_path = out_dir / f"{base}.mp4"
    audio_from = spec.get("audio_from", 0)
    cmd = [
      "ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", chain + ",format=yuv420p[vout]",
      "-map", "[vout]"
    ]
    if audio_from is not None:
      cmd += ["-map", f"{int(audio_from)}:a?"]
    cmd += ["-c:v", "libx264", "-crf", str(spec.get("crf", 22)), "-preset", "fast"]
    if audio_from is not None:
      cmd += ["-c:a", "aac"]
    cmd += ["-shortest", str(mp4_path)]
    subprocess.run(cmd, check=True)
    _rec(manifest, f"{base}.mp4", pair_key, metrics)

  if "gif" in fmts:
    gif_path = out_dir / f"{base}.gif"
    palette_fc = (chain + ",split[s0][s1];[s0]palettegen=max_colors=200:stats_mode=diff[p];"
                  "[s1][p]paletteuse=dither=bayer:bayer_scale=4[vout]")
    subprocess.run(
      [
        "ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", palette_fc, "-map", "[vout]",
        "-loop", "0",
        str(gif_path)
      ],
      check=True,
    )
    _rec(manifest, f"{base}.gif", pair_key, metrics)
  return manifest


def merge_manifest(dst, src):
  """Merge a per-call manifest dict into an accumulator dict.

  :param dst: Accumulator manifest dict mutated in place.
  :param src: New manifest dict to merge into dst.
  :returns: The merged accumulator dict.
  """
  for k, v in src.items():
    _rec(dst, k, v["pair_key"], v.get("metrics", []))
  return dst


def main():
  """CLI entry point for JSON-spec driven chart and comparison rendering."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--spec", required=True, help="Path to spec JSON file")
  parser.add_argument("--out-dir", required=True, help="Output directory for assets and manifest")
  args = parser.parse_args()

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  spec = json.loads(Path(args.spec).read_text())

  manifest = {}
  for item in spec.get("bars", []):
    merge_manifest(manifest, render_bars(item, out_dir))
  for item in spec.get("keyframes", []):
    merge_manifest(manifest, render_keyframes(item, out_dir))
  for item in spec.get("image_grids", []):
    merge_manifest(manifest, render_image_grid(item, out_dir))
  for item in spec.get("side_videos", []):
    merge_manifest(manifest, render_side_videos(item, out_dir))

  mpath = out_dir / "labels_manifest.json"
  mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
  total_metrics = sum(len(v["metrics"]) for v in manifest.values())
  print(f"[done] rendered {len(manifest)} asset entries, {total_metrics} metric labels -> {mpath}")


if __name__ == "__main__":
  main()
