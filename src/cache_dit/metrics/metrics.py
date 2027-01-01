import math
import numbers
import os
import re
import pathlib
import argparse
import numpy as np
from tqdm import tqdm
from functools import partial
from typing import Callable, Union, Tuple, List

from .utils import _safe_import
from .config import set_metrics_verbose
from .config import get_metrics_verbose
from .config import _AUDIO_EXTENSIONS
from .config import _IMAGE_EXTENSIONS
from .config import _VIDEO_EXTENSIONS
from ..logger import init_logger

compute_fid = _safe_import(".fid", "compute_fid")
compute_video_fid = _safe_import(".fid", "compute_video_fid")
compute_lpips_img = _safe_import(".metrics", "compute_lpips_img")
compute_clip_score = _safe_import(".clip_score", "compute_clip_score")
compute_reward_score = _safe_import(".image_reward", "compute_reward_score")

# Optional third-party image/quality backends are resolved lazily through `_safe_import` so the
# pure numpy metrics (`calculate_psnr`, sorting/pairing helpers, stubbed directory metrics) stay
# importable in minimal CPU environments without OpenCV or scikit-image.
_imread = _safe_import("cv2", "imread")
_video_capture = _safe_import("cv2", "VideoCapture")
_video_frame_count_prop = _safe_import("cv2", "CAP_PROP_FRAME_COUNT")
_mean_squared_error = _safe_import("skimage.metrics", "mean_squared_error")
_peak_signal_noise_ratio = _safe_import("skimage.metrics", "peak_signal_noise_ratio")
_structural_similarity = _safe_import("skimage.metrics", "structural_similarity")

logger = init_logger(__name__)

DISABLE_VERBOSE = not get_metrics_verbose()
PSNR_TYPE = "custom"
_ALLOWED_PSNR_TYPES = ("skimage", "custom")
_WARNED_FLOAT_PSNR_RANGE = False


def compute_lpips_file(
  image_true: np.ndarray | str,
  image_test: np.ndarray | str,
) -> float:
  import torch
  from PIL import Image
  from torchvision.transforms.v2.functional import (
    convert_image_dtype,
    normalize,
    pil_to_tensor,
  )

  def load_img_as_tensor(path):
    pil = Image.open(path)
    img = pil_to_tensor(pil)
    img = convert_image_dtype(img, dtype=torch.float32)
    img = normalize(img, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    return img

  if isinstance(image_true, str):
    image_true = load_img_as_tensor(image_true)
  if isinstance(image_test, str):
    image_test = load_img_as_tensor(image_test)
  return compute_lpips_img(
    image_true,
    image_test,
  )


def set_psnr_type(psnr_type: str):
  """Select the PSNR implementation used by the file and directory metrics.

  :param psnr_type: Either ``"skimage"`` or ``"custom"``.
  :raises ValueError: When `psnr_type` is not a supported PSNR backend.
  """

  global PSNR_TYPE
  if psnr_type not in _ALLOWED_PSNR_TYPES:
    raise ValueError(f"Unsupported psnr_type {psnr_type!r}; expected one of "
                     f"{list(_ALLOWED_PSNR_TYPES)}.")
  PSNR_TYPE = psnr_type


def get_psnr_type():
  global PSNR_TYPE
  return PSNR_TYPE


def _validate_data_range(data_range: float) -> float:
  """Validate an explicit PSNR peak value and return it as `float`.

  :param data_range: Candidate peak value.
  :returns: The validated peak value as `float`.
  :raises ValueError: When `data_range` is not a finite positive number.
  """

  if isinstance(data_range, bool) or not isinstance(data_range, numbers.Real):
    raise ValueError(f"data_range must be a finite positive number, got {data_range!r}.")
  value = float(data_range)
  if not math.isfinite(value) or value <= 0.0:
    raise ValueError(f"data_range must be a finite positive number, got {data_range!r}.")
  return value


def _warn_once_about_float_psnr_range(image_true: np.ndarray, image_test: np.ndarray) -> None:
  """Warn once when float PSNR inputs look like normalized `[0, 1]` images.

  :param image_true: Reference image converted to `float64`.
  :param image_test: Test image converted to `float64`.
  """

  global _WARNED_FLOAT_PSNR_RANGE
  if _WARNED_FLOAT_PSNR_RANGE:
    return
  if image_true.size == 0 or image_test.size == 0:
    return
  in_unit_range = (float(np.min(image_true)) >= -1e-6 and float(np.max(image_true)) <= 1.0 + 1e-6
                   and float(np.min(image_test)) >= -1e-6
                   and float(np.max(image_test)) <= 1.0 + 1e-6)
  if in_unit_range:
    _WARNED_FLOAT_PSNR_RANGE = True
    logger.warning(
      "calculate_psnr got float images in [0, 1] but the default peak stays 255.0 for backward "
      "compatibility; pass data_range=1.0 explicitly for the [0, 1] scale.")


def calculate_psnr(
  image_true: np.ndarray,
  image_test: np.ndarray,
  *,
  data_range: float | None = None,
) -> float:
  """Calculate PSNR (Peak Signal-to-Noise Ratio).

  Ref: https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio

  Both inputs are cast to float64 before the residual is computed: on the uint8
  arrays returned by `cv2.imread`, the unsigned subtraction wraps negative
  differences modulo 256 and the resulting MSE is far too small (PSNR inflates
  by 5-21 dB, the more so the larger the difference is).

  When `data_range` is not given, unsigned integer inputs use their dtype
  maximum as the peak (`uint8` -> `255.0`, `uint16` -> `65535.0`). Float and
  signed integer inputs keep the historical peak of `255.0` for backward
  compatibility; pass `data_range` explicitly for other scales (for example
  `data_range=1.0` for float images in `[0, 1]`).

  :param image_true: Reference image array.
  :param image_test: Test image array, same shape as `image_true`.
  :param data_range: Optional explicit peak value. Must be a finite positive
    number; `None` infers it from the input dtype as described above.
  :returns: PSNR in dB; `inf` when the two images are identical.
  :raises ValueError: When `data_range` is not a finite positive number.
  """

  true_raw = np.asarray(image_true)
  test_raw = np.asarray(image_test)
  original_dtype = np.result_type(true_raw.dtype, test_raw.dtype)
  image_true = true_raw.astype(np.float64, copy=False)
  image_test = test_raw.astype(np.float64, copy=False)
  if data_range is not None:
    effective_range = _validate_data_range(data_range)
  else:
    effective_range = 255.0
    if np.issubdtype(original_dtype, np.unsignedinteger):
      effective_range = float(np.iinfo(original_dtype).max)
    elif np.issubdtype(original_dtype, np.floating):
      _warn_once_about_float_psnr_range(image_true, image_test)
  mse = np.mean((image_true - image_test) ** 2)
  if mse == 0:
    return float("inf")
  return 20 * np.log10(effective_range / np.sqrt(mse))


def compute_psnr_file(
  image_true: np.ndarray | str,
  image_test: np.ndarray | str,
  *,
  data_range: float | None = None,
) -> float:
  """Load two images when needed and compute their PSNR.

  :param image_true: Reference image array or reference image path.
  :param image_test: Test image array or test image path.
  :param data_range: Optional explicit peak value forwarded to the active PSNR implementation;
    `None` keeps the dtype-based default described in `calculate_psnr`.
  :returns: The PSNR value for the image pair.
  :raises ValueError: When `data_range` is not a finite positive number.
  """

  if data_range is not None:
    data_range = _validate_data_range(data_range)
  if isinstance(image_true, str):
    image_true = _imread(image_true)
  if isinstance(image_test, str):
    image_test = _imread(image_test)
  if get_psnr_type() == "skimage":
    if data_range is not None:
      return _peak_signal_noise_ratio(
        image_true,
        image_test,
        data_range=data_range,
      )
    return _peak_signal_noise_ratio(
      image_true,
      image_test,
    )
  return calculate_psnr(image_true, image_test, data_range=data_range)


def compute_mse_file(
  image_true: np.ndarray | str,
  image_test: np.ndarray | str,
) -> float:
  """Load two images when needed and compute their mean squared error.

  :param image_true: Reference image array or reference image path.
  :param image_test: Test image array or test image path.
  :returns: The MSE value for the image pair.
  """
  if isinstance(image_true, str):
    image_true = _imread(image_true)
  if isinstance(image_test, str):
    image_test = _imread(image_test)
  return _mean_squared_error(
    image_true,
    image_test,
  )


def compute_ssim_file(
  image_true: np.ndarray | str,
  image_test: np.ndarray | str,
) -> float:
  """Load two images when needed and compute their SSIM.

  :param image_true: Reference image array or reference image path.
  :param image_test: Test image array or test image path.
  :returns: The SSIM value for the image pair.
  """
  if isinstance(image_true, str):
    image_true = _imread(image_true)
  if isinstance(image_test, str):
    image_test = _imread(image_test)
  return _structural_similarity(
    image_true,
    image_test,
    multichannel=True,
    channel_axis=2,
  )


# Array inputs carry no sample rate, and the mel band layout depends on it. 24 kHz is the rate of
# the TTS models cache-dit currently serves; file inputs always use their own rate.
DEFAULT_AUDIO_SAMPLE_RATE = 24000


def _load_audio(
  audio: np.ndarray | str,
  expected_rate: int | None = None,
) -> Tuple[np.ndarray, int | None]:
  """Load an audio file into a mono float32 waveform, or pass an array through.

  Multi-channel audio is mixed down to mono: the audio metrics compare a single waveform, and a
  channel-wise average keeps the value independent of the channel count.

  :param audio: Waveform array (`(samples,)` or `(samples, channels)`) or path to an audio file.
  :param expected_rate: Sampling rate of the reference, used to reject mismatched pairs.
  :returns: A tuple `(mono_waveform, sample_rate)`. The rate is `None` for array inputs.
  """

  if isinstance(audio, str):
    import soundfile as sf

    waveform, rate = sf.read(audio, dtype="float32", always_2d=True)
    mono = waveform.mean(axis=1)
  else:
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim == 1:
      mono = waveform
    elif waveform.ndim == 2:
      mono = waveform.mean(axis=1)
    else:
      raise ValueError(f"Expected a 1-D or 2-D waveform, but got shape {waveform.shape}.")
    rate = expected_rate
  if expected_rate is not None and rate is not None and int(rate) != int(expected_rate):
    raise ValueError(f"Audio sample rates must match, but got {int(rate)} vs {int(expected_rate)}. "
                     f"Resample one side first.")
  return mono.astype(np.float32, copy=False), (None if rate is None else int(rate))


def _align_audio(
  audio_true: np.ndarray,
  audio_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
  """Truncate a waveform pair to the same length.

  :param audio_true: Reference waveform.
  :param audio_test: Test waveform.
  :returns: Both waveforms truncated to the shorter length.
  """

  length = min(len(audio_true), len(audio_test))
  if length == 0:
    raise ValueError("Cannot compare empty waveforms.")
  return audio_true[:length], audio_test[:length]


def calculate_si_sdr(
  audio_true: np.ndarray | str,
  audio_test: np.ndarray | str,
) -> float:
  """Calculate SI-SDR (scale-invariant signal-to-distortion ratio).

  The estimate is first rescaled by the least-squares factor `alpha = <est, ref> / <ref, ref>`, so a
  global gain difference does not count as distortion; what remains is the sample-level error. Both
  waveforms are mean-removed first, which makes the value insensitive to a DC offset. Note that the
  metric is **not symmetric**: `audio_true` is always the target.

  Audio for TTS is not a reconstruction problem: a different sampling trajectory produces a
  different but equally valid waveform, so a low SI-SDR means "not the same samples", not "bad
  audio". Combine it with the spectrogram metrics (`mel_psnr` / `mel_ssim`) before drawing
  conclusions.

  :param audio_true: Reference waveform array or audio file path.
  :param audio_test: Test waveform array or audio file path.
  :returns: SI-SDR in dB, `inf` when the two waveforms are identical.
  """

  reference, rate = _load_audio(audio_true)
  estimate, _ = _load_audio(audio_test, expected_rate=rate)
  reference, estimate = _align_audio(reference, estimate)
  reference = reference - reference.mean()
  estimate = estimate - estimate.mean()
  target = np.dot(estimate, reference) / (np.dot(reference, reference) + 1e-12) * reference
  noise = estimate - target
  signal_power = float(np.dot(target, target))
  noise_power = float(np.dot(noise, noise))
  if noise_power <= 1e-20:
    return float("inf")
  return 10 * np.log10(signal_power / noise_power)


def calculate_snr(
  audio_true: np.ndarray | str,
  audio_test: np.ndarray | str,
) -> float:
  """Calculate SNR (signal-to-noise ratio) without gain compensation.

  Unlike SI-SDR this keeps the absolute scale: an estimate that is louder or quieter than the
  reference is penalized. Use it for reconstruction-style checks (offload, tiling) and prefer
  SI-SDR when only the waveform shape matters.

  :param audio_true: Reference waveform array or audio file path.
  :param audio_test: Test waveform array or audio file path.
  :returns: SNR in dB, `inf` when the two waveforms are identical.
  """

  reference, rate = _load_audio(audio_true)
  estimate, _ = _load_audio(audio_test, expected_rate=rate)
  reference, estimate = _align_audio(reference, estimate)
  signal_power = float(np.dot(reference, reference))
  noise = estimate - reference
  noise_power = float(np.dot(noise, noise))
  if noise_power <= 1e-20:
    return float("inf")
  if signal_power <= 1e-20:
    return float("-inf")
  return 10 * np.log10(signal_power / noise_power)


def _log_mel(
  waveform: np.ndarray,
  sample_rate: int,
  n_mels: int = 80,
  n_fft: int = 1024,
  hop_length: int = 256,
) -> np.ndarray:
  """Convert a mono waveform into a log-mel spectrogram `(n_mels, frames)`.

  :param waveform: Mono waveform.
  :param sample_rate: Sampling rate of `waveform`.
  :param n_mels: Number of mel filter banks.
  :param n_fft: FFT size of the STFT.
  :param hop_length: Hop length of the STFT.
  :returns: Log-mel spectrogram as `float32`.
  """

  import torch
  import torchaudio

  mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=int(sample_rate),
    n_fft=n_fft,
    hop_length=hop_length,
    n_mels=n_mels,
  )(torch.from_numpy(waveform))
  return torch.log(mel.clamp_min(1e-5)).numpy()


def calculate_mel_psnr(
  audio_true: np.ndarray | str,
  audio_test: np.ndarray | str,
) -> float:
  """Calculate PSNR between the log-mel spectrograms of two waveforms.

  A waveform-level PSNR is unusable for generated audio: it is destroyed by a phase flip or a
  one-sample shift that nobody can hear. Comparing the log-mel spectrograms drops phase and
  absolute time alignment, so the value measures how close the two spectral envelopes are. The
  peak is the dynamic range of the reference spectrogram (instead of the image `255`), which keeps
  the value comparable as long as the STFT / mel settings stay fixed.

  :param audio_true: Reference waveform array or audio file path.
  :param audio_test: Test waveform array or audio file path.
  :returns: PSNR in dB, `inf` when the spectrograms are identical.
  """

  reference, rate = _load_audio(audio_true)
  estimate, _ = _load_audio(audio_test, expected_rate=rate)
  reference, estimate = _align_audio(reference, estimate)
  mel_true = _log_mel(reference, rate or DEFAULT_AUDIO_SAMPLE_RATE)
  mel_test = _log_mel(estimate, rate or DEFAULT_AUDIO_SAMPLE_RATE)

  frames = min(mel_true.shape[1], mel_test.shape[1])
  mel_true = mel_true[:, :frames]
  mel_test = mel_test[:, :frames]
  mse = np.mean((mel_true - mel_test) ** 2)
  if mse == 0:
    return float("inf")
  data_range = float(mel_true.max() - mel_true.min())
  if data_range <= 0:
    return float("-inf")
  return 10 * np.log10(data_range ** 2 / mse)


def calculate_mel_ssim(
  audio_true: np.ndarray | str,
  audio_test: np.ndarray | str,
) -> float:
  """Calculate SSIM between the log-mel spectrograms of two waveforms.

  The spectrogram is treated as a `(n_mels, frames)` image, so SSIM scores the time-frequency
  structure (harmonics, formants, syllable onsets): it tolerates a global gain change and small
  shifts while penalizing smeared harmonics or merged syllables. This is a borrowed proxy metric —
  the values are only comparable under the same STFT / mel settings.

  :param audio_true: Reference waveform array or audio file path.
  :param audio_test: Test waveform array or audio file path.
  :returns: SSIM, `1.0` when the spectrograms are identical. The value is not clamped to `[0, 1]`:
    a highly peaky spectrogram whose local correlation flips sign can score below zero.
  """

  reference, rate = _load_audio(audio_true)
  estimate, _ = _load_audio(audio_test, expected_rate=rate)
  reference, estimate = _align_audio(reference, estimate)
  mel_true = _log_mel(reference, rate or DEFAULT_AUDIO_SAMPLE_RATE)
  mel_test = _log_mel(estimate, rate or DEFAULT_AUDIO_SAMPLE_RATE)

  frames = min(mel_true.shape[1], mel_test.shape[1])
  mel_true = mel_true[:, :frames]
  mel_test = mel_test[:, :frames]
  data_range = float(mel_true.max() - mel_true.min())
  if data_range <= 0:
    return 1.0 if np.array_equal(mel_true, mel_test) else 0.0
  win_size = min(7, mel_true.shape[0], mel_true.shape[1])
  if win_size % 2 == 0:
    win_size -= 1
  if win_size < 3:
    raise ValueError(f"Audio is too short for SSIM: the log-mel spectrogram is {mel_true.shape}, "
                     f"which needs at least 3 frames and 3 mel bins.")
  return _structural_similarity(
    mel_true,
    mel_test,
    data_range=data_range,
    win_size=win_size,
  )


def _natural_sort_key(path: str) -> Tuple[int, int, str]:
  """Build a type-stable natural sort key from one file's basename.

  The key only inspects the basename, so digits in parent directory names cannot
  collide across different files, and it always returns a `(int, int, str)`
  tuple so numbered and unnumbered names sort together without a `TypeError`.

  :param path: File path whose basename should be keyed.
  :returns: `(0, number, basename)` when the number before the extension is
    present, otherwise `(1, 0, basename)`.
  """

  name = os.path.basename(path)
  match = re.search(r"(\d+)\D*$", name)
  if match:
    return (0, int(match.group(1)), name)
  return (1, 0, name)


def _pair_files_by_basename(true_files: List[str], test_files: List[str]) -> List[Tuple[str, str]]:
  """Pair two file lists by identical basename without index misalignment.

  Files are visited in natural-sort order and each reference file takes the first still-unpaired
  test file with the same basename, so an extra unmatched file on either side cannot shift the
  remaining pairs.

  :param true_files: Reference file paths.
  :param test_files: Test file paths.
  :returns: Matched `(true_file, test_file)` pairs.
  """

  test_queues: dict[str, List[str]] = {}
  for test_file in sorted(test_files, key=_natural_sort_key):
    test_queues.setdefault(os.path.basename(test_file), []).append(test_file)
  pairs: List[Tuple[str, str]] = []
  for true_file in sorted(true_files, key=_natural_sort_key):
    queue = test_queues.get(os.path.basename(true_file))
    if queue:
      pairs.append((true_file, queue.pop(0)))
  return pairs


def compute_audio_metric(
  audio_true: np.ndarray | str,
  audio_test: np.ndarray | str,
  compute_file_func: callable = calculate_si_sdr,
) -> Union[Tuple[float, int], Tuple[None, None]]:
  """Compute one audio metric across a matched audio pair or audio directory pair.

  Unlike the image path, an `inf` value is not dropped: for audio it means "the two waveforms are
  identical", which is exactly the signal a caching or offloading check is looking for.

  :param audio_true: Reference audio path or directory.
  :param audio_test: Test audio path or directory.
  :param compute_file_func: Callable used to score each matched pair.
  :returns: A tuple `(metric_value, valid_pair_count)`, or `(None, None)` when no valid pair is
    found.
  """

  if isinstance(audio_true, np.ndarray) or isinstance(audio_test, np.ndarray):
    return compute_file_func(audio_true, audio_test), 1

  if not os.path.isdir(audio_true) or not os.path.isdir(audio_test):
    return compute_file_func(audio_true, audio_test), 1

  audio_true_dir: pathlib.Path = pathlib.Path(audio_true)
  audio_test_dir: pathlib.Path = pathlib.Path(audio_test)
  audio_true_files = [
    file.as_posix() for ext in _AUDIO_EXTENSIONS
    for file in audio_true_dir.rglob("*.{}".format(ext))
  ]
  audio_test_files = [
    file.as_posix() for ext in _AUDIO_EXTENSIONS
    for file in audio_test_dir.rglob("*.{}".format(ext))
  ]
  audio_true_files = sorted(audio_true_files, key=_natural_sort_key)
  audio_test_files = sorted(audio_test_files, key=_natural_sort_key)

  pairs = _pair_files_by_basename(audio_true_files, audio_test_files)
  if len(pairs) == 0:
    logger.error("No valid Audio pairs, please note that Audio "
                 "pairs must have the same basename.")
    return None, None

  logger.debug(f"audio pairs: {pairs}")
  metrics = [
    compute_file_func(audio_true_, audio_test_)
    for audio_true_, audio_test_ in tqdm(pairs, disable=DISABLE_VERBOSE)
  ]
  finite = [metric for metric in metrics if metric != float("inf")]
  if len(finite) == 0:
    return float("inf"), len(pairs)
  if len(finite) != len(metrics):
    logger.debug(f"{len(metrics) - len(finite)} pair(s) are bit-identical (inf) and were skipped "
                 f"in the average.")
  return float(np.mean(finite)), len(pairs)


def compute_dir_metric(
  image_true_dir: np.ndarray | str,
  image_test_dir: np.ndarray | str,
  compute_file_func: callable = compute_psnr_file,
  *,
  skip_inf: bool = True,
) -> Union[Tuple[float, int], Tuple[None, None]]:
  """Compute one metric across an image pair, or across basename-matched image directories.

  :param image_true_dir: Reference image array or path, or reference image directory.
  :param image_test_dir: Test image array or path, or test image directory.
  :param compute_file_func: Callable used to score each matched image pair.
  :param skip_inf: When `True` (default), pairs scoring `inf` are excluded from the directory
    average; when `False`, any `inf` pair makes the returned average `inf`.
  :returns: A tuple `(metric_value, pair_count)`, or `(None, None)` when no valid pair is
    found. When every directory pair is identical and `skip_inf` is `True`, returns
    `(None, pair_count)`.
  """
  # Image
  if isinstance(image_true_dir, np.ndarray) or isinstance(image_test_dir, np.ndarray):
    return compute_file_func(image_true_dir, image_test_dir), 1
  # File
  if not os.path.isdir(image_true_dir) or not os.path.isdir(image_test_dir):
    return compute_file_func(image_true_dir, image_test_dir), 1

  # Dir
  # compute dir metric
  image_true_path: pathlib.Path = pathlib.Path(image_true_dir)
  image_true_files = [
    file.as_posix() for ext in _IMAGE_EXTENSIONS
    for file in image_true_path.rglob("*.{}".format(ext))
  ]
  image_test_path: pathlib.Path = pathlib.Path(image_test_dir)
  image_test_files = [
    file.as_posix() for ext in _IMAGE_EXTENSIONS
    for file in image_test_path.rglob("*.{}".format(ext))
  ]

  # select valid files
  pairs = _pair_files_by_basename(image_true_files, image_test_files)
  if len(pairs) == 0:
    logger.error("No valid Image pairs, please note that Image "
                 "pairs must have the same basename.")
    return None, None

  logger.debug(f"image_true_files: {[true_file for true_file, _ in pairs]}")
  logger.debug(f"image_test_files: {[test_file for _, test_file in pairs]}")

  total_metric = 0.0
  valid_files = 0
  total_files = len(pairs)
  for image_true, image_test in tqdm(
      pairs,
      total=total_files,
      disable=DISABLE_VERBOSE,
  ):
    metric = compute_file_func(image_true, image_test)
    if metric == float("inf"):  # means no cache apply to image_test
      if skip_inf:
        continue
      return float("inf"), total_files
    total_metric += metric
    valid_files += 1

  if valid_files > 0:
    average_metric = total_metric / valid_files
    logger.debug(f"Average: {average_metric:.2f}")
    return average_metric, total_files
  logger.info(
    "All %d compared image pairs are identical (PSNR=inf); returning "
    "(None, %d). Pass skip_inf=False to include identical pairs.", total_files, total_files)
  return None, total_files


def _fetch_video_frames(
  video_true: str,
  video_test: str,
):
  cap1 = _video_capture(video_true)
  cap2 = _video_capture(video_test)

  if not cap1.isOpened() or not cap2.isOpened():
    logger.error("Could not open video files")
    return [], [], 0

  frame_count = min(
    int(cap1.get(_video_frame_count_prop)),
    int(cap2.get(_video_frame_count_prop)),
  )

  valid_frames = 0
  video_true_frames = []
  video_test_frames = []

  logger.debug(f"Total frames: {frame_count}")

  while True:
    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()

    if not ret1 or not ret2:
      break

    video_true_frames.append(frame1)
    video_test_frames.append(frame2)

    valid_frames += 1

  cap1.release()
  cap2.release()

  if valid_frames <= 0:
    return [], [], 0

  return video_true_frames, video_test_frames, valid_frames


def compute_video_metric(
  video_true: str,
  video_test: str,
  compute_frame_func: callable = compute_psnr_file,
) -> Union[Tuple[float, int], Tuple[None, None]]:
  """Compute one frame-wise metric across a matched video pair or video directories.

  :param video_true: Reference video path or directory.
  :param video_test: Test video path or directory.
  :param compute_frame_func: Callable used to score each matched frame pair.
  :returns: A tuple `(metric_value, valid_frame_count)`, or `(None, None)` when no valid pair is
    found.
  """
  if os.path.isfile(video_true) and os.path.isfile(video_test):
    video_true_frames, video_test_frames, valid_frames = _fetch_video_frames(
      video_true=video_true,
      video_test=video_test,
    )
  elif os.path.isdir(video_true) and os.path.isdir(video_test):
    # Glob videos
    video_true_dir: pathlib.Path = pathlib.Path(video_true)
    video_true_files = sorted(
      [file for ext in _VIDEO_EXTENSIONS for file in video_true_dir.rglob("*.{}".format(ext))])
    video_test_dir: pathlib.Path = pathlib.Path(video_test)
    video_test_files = sorted(
      [file for ext in _VIDEO_EXTENSIONS for file in video_test_dir.rglob("*.{}".format(ext))])
    video_true_files = [file.as_posix() for file in video_true_files]
    video_test_files = [file.as_posix() for file in video_test_files]

    # select valid video files
    video_true_files_selected = []
    video_test_files_selected = []
    for i in range(min(len(video_true_files), len(video_test_files))):
      selected_video_true = video_true_files[i]
      selected_video_test = video_test_files[i]
      # Video pair must have the same basename
      if os.path.basename(selected_video_test) == os.path.basename(selected_video_true):
        video_true_files_selected.append(selected_video_true)
        video_test_files_selected.append(selected_video_test)

    video_true_files = video_true_files_selected.copy()
    video_test_files = video_test_files_selected.copy()
    if len(video_true_files) == 0:
      logger.error("No valid Video pairs, please note that Video "
                   "pairs must have the same basename.")
      return None, None
    logger.debug(f"video_true_files: {video_true_files}")
    logger.debug(f"video_test_files: {video_test_files}")

    # Fetch all frames
    video_true_frames = []
    video_test_frames = []
    valid_frames = 0

    for video_true_, video_test_ in zip(video_true_files, video_test_files):
      video_true_frames_, video_test_frames_, valid_frames_ = _fetch_video_frames(
        video_true=video_true_, video_test=video_test_)
      video_true_frames.extend(video_true_frames_)
      video_test_frames.extend(video_test_frames_)
      valid_frames += valid_frames_
  else:
    raise ValueError("video_true and video_test must be files or dirs.")

  if valid_frames <= 0:
    logger.debug("No valid frames to compare")
    return None, None

  total_metric = 0.0
  valid_frames = 0  # reset
  for frame1, frame2 in tqdm(
      zip(video_true_frames, video_test_frames),
      total=len(video_true_frames),
      disable=DISABLE_VERBOSE,
  ):
    metric = compute_frame_func(frame1, frame2)
    if metric != float("inf"):
      total_metric += metric
      valid_frames += 1

  if valid_frames > 0:
    average_metric = total_metric / valid_frames
    logger.debug(f"Average: {average_metric:.2f}")
    return average_metric, valid_frames
  else:
    logger.debug("No valid frames to compare")
    return None, None


compute_lpips: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_dir_metric,
  compute_file_func=compute_lpips_file,
)

compute_psnr: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_dir_metric,
  compute_file_func=compute_psnr_file,
)

compute_ssim: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_dir_metric,
  compute_file_func=compute_ssim_file,
)

compute_mse: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_dir_metric,
  compute_file_func=compute_mse_file,
)

compute_video_lpips: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_video_metric,
  compute_frame_func=compute_lpips_file,
)
compute_video_psnr: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_video_metric,
  compute_frame_func=compute_psnr_file,
)
compute_video_ssim: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_video_metric,
  compute_frame_func=compute_ssim_file,
)
compute_video_mse: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_video_metric,
  compute_frame_func=compute_mse_file,
)

compute_si_sdr: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_audio_metric,
  compute_file_func=calculate_si_sdr,
)
compute_snr: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_audio_metric,
  compute_file_func=calculate_snr,
)
compute_mel_psnr: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_audio_metric,
  compute_file_func=calculate_mel_psnr,
)
compute_mel_ssim: Callable[..., Union[Tuple[float, int], Tuple[None, None]]] = partial(
  compute_audio_metric,
  compute_file_func=calculate_mel_ssim,
)

METRICS_CHOICES = [
  "lpips",  # img vs img
  "psnr",  # img vs img
  "ssim",  # img vs img
  "mse",  # img vs img
  "fid",  # img vs img
  "all",  # img vs img
  "clip_score",  # img vs prompt
  "image_reward",  # img vs prompt
  "si_sdr",  # audio vs audio
  "snr",  # audio vs audio
  "mel_psnr",  # audio vs audio
  "mel_ssim",  # audio vs audio
]


# Entrypoints
def get_args():
  global METRICS_CHOICES
  parser = argparse.ArgumentParser(
    description="CacheDiT's Metrics CLI",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument(
    "metrics",
    type=str,
    nargs="+",
    default="psnr",
    choices=METRICS_CHOICES,
    help=f"Metric choices: {METRICS_CHOICES}",
  )
  parser.add_argument(
    "--img-true",
    "-i1",
    type=str,
    default=None,
    help="Path to ground truth image or Dir to ground truth images",
  )
  parser.add_argument(
    "--prompt-true",
    "-p",
    type=str,
    default=None,
    help="Path to ground truth prompt file for CLIP Score and Image Reward Score.",
  )
  parser.add_argument(
    "--img-test",
    "-i2",
    type=str,
    default=None,
    help="Path to predicted image or Dir to predicted images",
  )
  parser.add_argument(
    "--video-true",
    "-v1",
    type=str,
    default=None,
    help="Path to ground truth video or Dir to ground truth videos",
  )
  parser.add_argument(
    "--video-test",
    "-v2",
    type=str,
    default=None,
    help="Path to predicted video or Dir to predicted videos",
  )
  parser.add_argument(
    "--audio-true",
    "-a1",
    type=str,
    default=None,
    help="Path to ground truth audio or Dir to ground truth audio, for SI-SDR / SNR / mel metrics",
  )
  parser.add_argument(
    "--audio-test",
    "-a2",
    type=str,
    default=None,
    help="Path to predicted audio or Dir to predicted audio, for SI-SDR / SNR / mel metrics",
  )

  # Image 1 vs N pattern
  parser.add_argument(
    "--img-source-dir",
    "-d",
    type=str,
    default=None,
    help="Path to dir that contains dirs of images",
  )
  parser.add_argument(
    "--ref-img-dir",
    "-r",
    type=str,
    default=None,
    help="Path to ref dir that contains ground truth images",
  )
  parser.add_argument(
    "--ref-prompt-true",
    "-rp",
    type=str,
    default=None,
    help="Path to ground truth prompt file for CLIP Score and Image Reward Score.",
  )

  # Video 1 vs N pattern
  parser.add_argument(
    "--video-source-dir",
    "-vd",
    type=str,
    default=None,
    help="Path to dir that contains many videos",
  )
  parser.add_argument(
    "--ref-video",
    "-rv",
    type=str,
    default=None,
    help="Path to ground truth video",
  )

  # FID batch size
  parser.add_argument(
    "--fid-batch-size",
    "-b",
    type=int,
    default=1,
    help="Batch size for FID compute",
  )

  # Verbose
  parser.add_argument(
    "--enable-verbose",
    "-verbose",
    action="store_true",
    default=False,
    help="Show metrics progress verbose",
  )

  # Format output
  parser.add_argument(
    "--summary",
    "-s",
    action="store_true",
    default=False,
    help="Summary the outupt metrics results",
  )

  # Addtional perf log
  parser.add_argument(
    "--perf-log",
    "-plog",
    type=str,
    default=None,
    help="Path to addtional perf log",
  )
  parser.add_argument(
    "--perf-tags",
    "-ptags",
    nargs="+",
    type=str,
    default=[],
    help="Tag to parse perf time from perf log",
  )
  parser.add_argument(
    "--extra-perf-tags",
    "-extra-ptags",
    nargs="+",
    default=[],
    help="Extra tags to parse perf time from perf log",
  )
  parser.add_argument(
    "--psnr-type",
    type=str,
    default="custom",
    choices=["custom", "skimage"],
    help="The compute type of PSNR, [custom, skimage]",
  )
  parser.add_argument(
    "--cal-speedup",
    action="store_true",
    default=False,
    help="Calculate performance speedup.",
  )
  parser.add_argument(
    "--gen-markdown-table",
    "-table",
    action="store_true",
    default=False,
    help="Generate performance markdown table",
  )
  return parser.parse_args()


def entrypoint():
  global METRICS_CHOICES
  args = get_args()
  logger.debug(args)

  if args.metrics in ["clip_score", "image_reward"]:
    assert args.prompt_true is not None or args.ref_prompt_true is not None
    assert args.img_test is not None or args.img_source_dir is not None

  if args.enable_verbose:
    global DISABLE_VERBOSE
    set_metrics_verbose(True)
    DISABLE_VERBOSE = not get_metrics_verbose()

  set_psnr_type(args.psnr_type)

  METRICS_META: dict[str, float] = {}

  # run one metric
  def _run_metric(
    metric: str,
    img_true: str = None,
    prompt_true: str = None,
    img_test: str = None,
    video_true: str = None,
    video_test: str = None,
    audio_true: str = None,
    audio_test: str = None,
  ) -> None:
    nonlocal METRICS_META
    metric = metric.lower()
    if img_true is not None and img_test is not None:
      if any((
          not os.path.exists(img_true),
          not os.path.exists(img_test),
      )):
        logger.error(f"Not exist: {img_true} or {img_test}, skip.")
        return
      # img_true and img_test can be files or dirs
      img_true_info = os.path.basename(img_true)
      img_test_info = os.path.basename(img_test)

      def _logging_msg(value: float, name, n: int):
        if value is None or n is None:
          return
        msg = (f"{img_true_info} vs {img_test_info}, "
               f"Num: {n}, {name.upper()}: {value:.5f}")
        METRICS_META[msg] = value
        logger.info(msg)

      if metric == "lpips" or metric == "all":
        img_lpips, n = compute_lpips(img_true, img_test)
        _logging_msg(img_lpips, "lpips", n)
      if metric == "psnr" or metric == "all":
        img_psnr, n = compute_psnr(img_true, img_test)
        _logging_msg(img_psnr, "psnr", n)
      if metric == "ssim" or metric == "all":
        img_ssim, n = compute_ssim(img_true, img_test)
        _logging_msg(img_ssim, "ssim", n)
      if metric == "mse" or metric == "all":
        img_mse, n = compute_mse(img_true, img_test)
        _logging_msg(img_mse, "mse", n)
      if metric == "fid" or metric == "all":
        img_fid, n = compute_fid(img_true, img_test)
        _logging_msg(img_fid, "fid", n)

    if prompt_true is not None and img_test is not None:
      if any((
          not os.path.exists(prompt_true),  # file
          not os.path.exists(img_test),  # dir
      )):
        logger.error(f"Not exist: {prompt_true} or {img_test}, skip.")
        return

      # img_true and img_test can be files or dirs
      prompt_true_info = os.path.basename(prompt_true)
      img_test_info = os.path.basename(img_test)

      def _logging_msg(value: float, name, n: int):
        if value is None or n is None:
          return
        msg = (f"{prompt_true_info} vs {img_test_info}, "
               f"Num: {n}, {name.upper()}: {value:.5f}")
        METRICS_META[msg] = value
        logger.info(msg)

      if metric == "clip_score":
        clip_score, n = compute_clip_score(img_test, prompt_true)
        _logging_msg(clip_score, "clip_score", n)
      if metric == "image_reward":
        image_reward, n = compute_reward_score(img_test, prompt_true)
        _logging_msg(image_reward, "image_reward", n)

    if video_true is not None and video_test is not None:
      if any((
          not os.path.exists(video_true),
          not os.path.exists(video_test),
      )):
        logger.error(f"Not exist: {video_true} or {video_test}, skip.")
        return

      # video_true and video_test can be files or dirs
      video_true_info = os.path.basename(video_true)
      video_test_info = os.path.basename(video_test)

      def _logging_msg(value: float, name, n: int):
        if value is None or n is None:
          return
        msg = (f"{video_true_info} vs {video_test_info}, "
               f"Frames: {n}, {name.upper()}: {value:.5f}")
        METRICS_META[msg] = value
        logger.info(msg)

      if metric == "lpips" or metric == "all":
        video_lpips, n = compute_video_lpips(video_true, video_test)
        _logging_msg(video_lpips, "lpips", n)
      if metric == "psnr" or metric == "all":
        video_psnr, n = compute_video_psnr(video_true, video_test)
        _logging_msg(video_psnr, "psnr", n)
      if metric == "ssim" or metric == "all":
        video_ssim, n = compute_video_ssim(video_true, video_test)
        _logging_msg(video_ssim, "ssim", n)
      if metric == "mse" or metric == "all":
        video_mse, n = compute_video_mse(video_true, video_test)
        _logging_msg(video_mse, "mse", n)
      if metric == "fid" or metric == "all":
        video_fid, n = compute_video_fid(video_true, video_test)
        _logging_msg(video_fid, "fid", n)

    if audio_true is not None and audio_test is not None:
      if any((
          not os.path.exists(audio_true),
          not os.path.exists(audio_test),
      )):
        logger.error(f"Not exist: {audio_true} or {audio_test}, skip.")
        return

      audio_true_info = os.path.basename(audio_true)
      audio_test_info = os.path.basename(audio_test)

      def _logging_msg(value: float, name, n: int):
        if value is None or n is None:
          return
        msg = (f"{audio_true_info} vs {audio_test_info}, "
               f"Num: {n}, {name.upper()}: {value:.5f}")
        METRICS_META[msg] = value
        logger.info(msg)

      if metric == "si_sdr" or metric == "all":
        audio_si_sdr, n = compute_si_sdr(audio_true, audio_test)
        _logging_msg(audio_si_sdr, "si_sdr", n)
      if metric == "snr" or metric == "all":
        audio_snr, n = compute_snr(audio_true, audio_test)
        _logging_msg(audio_snr, "snr", n)
      if metric == "mel_psnr" or metric == "all":
        audio_mel_psnr, n = compute_mel_psnr(audio_true, audio_test)
        _logging_msg(audio_mel_psnr, "mel_psnr", n)
      if metric == "mel_ssim" or metric == "all":
        audio_mel_ssim, n = compute_mel_ssim(audio_true, audio_test)
        _logging_msg(audio_mel_ssim, "mel_ssim", n)

  # run selected metrics
  if not DISABLE_VERBOSE:
    logger.info(f"Selected metrics: {args.metrics}")

  def _is_image_1vsN_pattern() -> bool:
    return args.img_source_dir is not None and args.ref_img_dir is not None

  def _is_video_1vsN_pattern() -> bool:
    return args.video_source_dir is not None and args.ref_video is not None

  def _is_prompt_1vsN_pattern() -> bool:
    return args.img_source_dir is not None and args.ref_prompt_true is not None

  assert not all((
    _is_image_1vsN_pattern(),
    _is_video_1vsN_pattern(),
    _is_prompt_1vsN_pattern(),
  ))

  if _is_image_1vsN_pattern():
    # Glob Image dirs
    if not os.path.exists(args.img_source_dir):
      logger.error(f"{args.img_source_dir} not exist!")
      return
    if not os.path.exists(args.ref_img_dir):
      logger.error(f"{args.ref_img_dir} not exist!")
      return

    directories = []
    for item in os.listdir(args.img_source_dir):
      item_path = os.path.join(args.img_source_dir, item)
      if os.path.isdir(item_path):
        if os.path.basename(item_path) == os.path.basename(args.ref_img_dir):
          continue
        directories.append(item_path)

    if len(directories) == 0:
      return

    directories = sorted(directories)
    if not DISABLE_VERBOSE:
      logger.info(f"Compare {args.ref_img_dir} vs {directories}, "
                  f"Num compares: {len(directories)}")

    for metric in args.metrics:
      for img_test_dir in directories:
        _run_metric(
          metric=metric,
          img_true=args.ref_img_dir,
          img_test=img_test_dir,
        )

  elif _is_video_1vsN_pattern():
    # Glob videos
    if not os.path.exists(args.video_source_dir):
      logger.error(f"{args.video_source_dir} not exist!")
      return
    if not os.path.exists(args.ref_video):
      logger.error(f"{args.ref_video} not exist!")
      return

    video_source_dir: pathlib.Path = pathlib.Path(args.video_source_dir)
    video_source_files = sorted(
      [file for ext in _VIDEO_EXTENSIONS for file in video_source_dir.rglob("*.{}".format(ext))])
    video_source_files = [file.as_posix() for file in video_source_files]

    video_source_selected = []
    for video_source_file in video_source_files:
      if os.path.basename(video_source_file) == os.path.basename(args.ref_video):
        continue
      video_source_selected.append(video_source_file)

    if len(video_source_selected) == 0:
      return

    video_source_selected = sorted(video_source_selected)
    if not DISABLE_VERBOSE:
      logger.info(f"Compare {args.ref_video} vs {video_source_selected}, "
                  f"Num compares: {len(video_source_selected)}")

    for metric in args.metrics:
      for video_test in video_source_selected:
        _run_metric(
          metric=metric,
          video_true=args.ref_video,
          video_test=video_test,
        )

  elif _is_prompt_1vsN_pattern():
    # Glob Image dirs
    if not os.path.exists(args.img_source_dir):
      logger.error(f"{args.img_source_dir} not exist!")
      return

    directories = []
    for item in os.listdir(args.img_source_dir):
      item_path = os.path.join(args.img_source_dir, item)
      if os.path.isdir(item_path):
        directories.append(item_path)

    if len(directories) == 0:
      return

    directories = sorted(directories)
    if not DISABLE_VERBOSE:
      logger.info(f"Compare {args.ref_prompt_true} vs {directories}, "
                  f"Num compares: {len(directories)}")

    for metric in args.metrics:
      for img_test_dir in directories:
        _run_metric(
          metric=metric,
          prompt_true=args.ref_prompt_true,
          img_test=img_test_dir,
        )

  else:
    for metric in args.metrics:
      _run_metric(
        metric=metric,
        img_true=args.img_true,
        prompt_true=args.prompt_true,
        img_test=args.img_test,
        video_true=args.video_true,
        video_test=args.video_test,
        audio_true=args.audio_true,
        audio_test=args.audio_test,
      )

  if args.summary:

    def _fetch_perf():
      if args.perf_log is None or len(args.perf_tags) == 0:
        return []
      if not os.path.exists(args.perf_log):
        return []
      perf_texts = []
      with open(args.perf_log, "r") as file:
        perf_lines = file.readlines()
        for line in perf_lines:
          line = line.strip()
          for perf_tag in args.perf_tags:
            if perf_tag.lower() in line.lower():
              if len(args.extra_perf_tags) == 0:
                perf_texts.append(line)
                break
              else:
                has_all_extra_tag = True
                for ext_tag in args.extra_perf_tags:
                  if ext_tag.lower() not in line.lower():
                    has_all_extra_tag = False
                    break
                if has_all_extra_tag:
                  perf_texts.append(line)
                  break
      return perf_texts

    PERF_TEXTS: list[str] = _fetch_perf()

    def _parse_value(
      text: str,
      tag: str = "Num",
    ) -> float | None:
      import re

      escaped_tag = re.escape(tag)
      processed_tag = escaped_tag.replace(r"\ ", r"\s+")

      pattern = re.compile(rf"{processed_tag}:\s*(\d+\.?\d*)\D*", re.IGNORECASE)

      match = pattern.search(text)

      if not match:
        return None

      value_str = match.group(1)
      try:
        if tag.lower() in METRICS_CHOICES:
          return float(value_str)
        if len(args.perf_tags) > 0:
          perf_tags = [tag.lower() for tag in args.perf_tags]
          if tag.lower() in perf_tags:
            return float(value_str)
        return int(value_str)
      except ValueError:
        return None

    def _parse_perf(
      compare_tag: str,
      perf_tag: str,
    ) -> float | None:
      nonlocal PERF_TEXTS
      perf_values = []
      for line in PERF_TEXTS:
        if compare_tag in line:
          perf_value = _parse_value(line, perf_tag)
          if perf_value is not None:
            perf_values.append(perf_value)
      if len(perf_values) == 0:
        return None
      return sum(perf_values) / len(perf_values)

    def _ref_perf(key: str, ):
      # U1-Q0-C0-NONE vs U4-Q1-C1-NONE
      header = key.split(",")[0].strip()
      reference_tag = None
      if args.prompt_true is None:
        reference_tag = header.split("vs")[0].strip()  # U1-Q0-C0-NONE

      if reference_tag is None:
        return []

      ref_perf_values = []
      for perf_tag in args.perf_tags:
        perf_value = _parse_perf(reference_tag, perf_tag)
        ref_perf_values.append(perf_value)

      return ref_perf_values

    def _format_item(
      key: str,
      metric: str,
      value: float,
      max_key_len: int,
    ):
      nonlocal PERF_TEXTS
      # U1-Q0-C0-NONE vs U4-Q1-C1-NONE
      header = key.split(",")[0].strip()
      compare_tag = header.split("vs")[1].strip()  # U4-Q1-C1-NONE
      has_perf_texts = len(PERF_TEXTS) > 0

      def _perf_msg(perf_tag: str):
        if "time" in perf_tag.lower():
          perf_msg = "Latency(s)"
        elif "tflops" in perf_tag.lower():
          perf_msg = "TFLOPs"
        elif "flops" in perf_tag.lower():
          perf_msg = "FLOPs"
        else:
          perf_msg = perf_tag.upper()
        return perf_msg

      format_str = ""
      # Num / Frames
      perf_values = []
      perf_msgs = []
      if n := _parse_value(key, "Num"):
        if not has_perf_texts:
          format_str = (f"{header:<{max_key_len}}, Num: {n}, "
                        f"{metric.upper()}: {value:<7.4f}")
        else:
          format_str = (f"{header:<{max_key_len}}, Num: {n}, "
                        f"{metric.upper()}: {value:<7.4f}, ")
          for perf_tag in args.perf_tags:
            perf_value = _parse_perf(compare_tag, perf_tag)
            perf_values.append(perf_value)

            perf_value = f"{perf_value:<.2f}" if perf_value else None
            perf_msg = _perf_msg(perf_tag)
            format_str += f"{perf_msg}: {perf_value}, "

            perf_msgs.append(perf_msg)

          if not args.cal_speedup:
            format_str = format_str.removesuffix(", ")

      elif n := _parse_value(key, "Frames"):
        if not has_perf_texts:
          format_str = (f"{header:<{max_key_len}}, Frames: {n}, "
                        f"{metric.upper()}: {value:<7.4f}")
        else:
          format_str = (f"{header:<{max_key_len}}, Frames: {n}, "
                        f"{metric.upper()}: {value:<7.4f}, ")
          for perf_tag in args.perf_tags:
            perf_value = _parse_perf(compare_tag, perf_tag)
            perf_values.append(perf_value)

            perf_value = f"{perf_value:<.2f}" if perf_value else None
            perf_msg = _perf_msg(perf_tag)
            format_str += f"{perf_msg}: {perf_value}, "
            perf_msgs.append(perf_msg)

          if not args.cal_speedup:
            format_str = format_str.removesuffix(", ")
      else:
        raise ValueError("Num or Frames can not be NoneType.")

      return format_str, perf_values, perf_msgs

    def _format_table(format_strs: List[str], metric: str):
      if not format_strs:
        return ""

      metric_upper = metric.upper()
      all_headers = {"Config", metric_upper}
      row_data = []

      for line in format_strs:
        parts = [p.strip() for p in line.split(",")]

        config_part = parts[0].strip()
        if "vs" in config_part:
          config = config_part.split("vs", 1)[1].strip()
          if "_DBCACHE_" in config:
            config = config.split("_DBCACHE_", 1)[1].strip()
        else:
          config = config_part

        metric_value = next(p.split(":")[1].strip() for p in parts if p.startswith(metric_upper))

        perf_data = {}
        for part in parts:
          if part.startswith(("Num:", "Frames:", metric_upper)):
            continue
          if ":" in part:
            key, value = part.split(":", 1)
            key = key.strip()
            value = value.strip()
            perf_data[key] = value
            all_headers.add(key)

        row_data.append({"Config": config, metric_upper: metric_value, **perf_data})

      sorted_headers = ["Config", metric_upper] + sorted(
        [h for h in all_headers if h not in ["Config", metric_upper]])

      table = "| " + " | ".join(sorted_headers) + " |\n"
      table += "| " + " | ".join(["---"] * len(sorted_headers)) + " |\n"

      for row in row_data:
        row_values = [row.get(header, "") for header in sorted_headers]
        table += "| " + " | ".join(row_values) + " |\n"

      return table.strip()

    selected_metrics = args.metrics
    if "all" in selected_metrics:
      selected_metrics = METRICS_CHOICES.copy()
      selected_metrics.remove("all")

    for metric in selected_metrics:
      selected_items = {}
      for key in METRICS_META.keys():
        if metric.upper() in key or metric.lower() in key:
          selected_items[key] = METRICS_META[key]

      # skip unselected metric
      if len(selected_items) == 0:
        continue

      reverse = (True if metric.lower() in [
        "psnr",
        "ssim",
        "clip_score",
        "image_reward",
      ] else False)
      sorted_items = sorted(selected_items.items(), key=lambda x: x[1], reverse=reverse)
      selected_keys = [key.split(",")[0].strip() for key in selected_items.keys()]
      max_key_len = max(len(key) for key in selected_keys)

      ref_perf_values = _ref_perf(key=selected_keys[0])
      max_perf_values: List[float] = []

      if ref_perf_values and None not in ref_perf_values:
        max_perf_values = ref_perf_values.copy()

      for key, value in sorted_items:
        format_str, perf_values, perf_msgs = _format_item(key, metric, value, max_key_len)
        # skip 'None' msg but not 'NONE', 'NONE' means w/o cache
        if "None" in format_str:
          continue

        if not perf_values or None in perf_values or not perf_msgs or not args.cal_speedup:
          continue

        if not max_perf_values:
          max_perf_values = perf_values
        else:
          for i in range(len(max_perf_values)):
            max_perf_values[i] = max(max_perf_values[i], perf_values[i])

      format_strs = []
      for key, value in sorted_items:
        format_str, perf_values, perf_msgs = _format_item(key, metric, value, max_key_len)

        # skip 'None' msg but not 'NONE', 'NONE' means w/o cache
        if "None" in format_str:
          continue

        if (not perf_values or None in perf_values or not perf_msgs or not max_perf_values
            or not args.cal_speedup):
          format_strs.append(format_str)
          continue

        for perf_value, perf_msg, max_perf_value in zip(perf_values, perf_msgs, max_perf_values):
          perf_speedup = max_perf_value / perf_value
          format_str += f"{perf_msg}(↑): {perf_speedup:<.2f}, "

        format_str = format_str.removesuffix(", ")
        format_strs.append(format_str)

      format_len = max(len(format_str) for format_str in format_strs)

      res_len = format_len - len(f"Summary: {metric.upper()}")
      left_len = res_len // 2
      right_len = res_len - left_len
      print("-" * format_len)
      print(" " * left_len + f"Summary: {metric.upper()}" + " " * right_len)
      print("-" * format_len)
      for format_str in format_strs:
        print(format_str)
      print("-" * format_len)

      if args.gen_markdown_table:
        table = _format_table(format_strs, metric)
        table = table.replace("Latency(s)(↑)", "SpeedUp(↑)")
        table = table.replace("TFLOPs(↑)", "SpeedUp(↑)")
        table = table.replace("FLOPs(↑)", "SpeedUp(↑)")
        print("-" * format_len)
        print(f"{table}")
      print("-" * format_len)


if __name__ == "__main__":
  entrypoint()
