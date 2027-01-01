# Metrics

You can utilize the APIs provided by cache-dit to quickly evaluate the accuracy losses caused by different cache configurations. 

## Metrics Functions

Use the metrics functions evaluate the accuracy losses:

<div id="metrics"></div>

```python
# pip install "cache-dit[metrics]"
from cache_dit.metrics import compute_psnr
from cache_dit.metrics import compute_ssim
from cache_dit.metrics import compute_fid

psnr,   n = compute_psnr("true.png", "test.png") # Num: n
psnr,   n = compute_psnr("true_dir", "test_dir")
ssim,   n = compute_ssim("true_dir", "test_dir")
fid,    n = compute_fid("true_dir", "test_dir")
```

## Metrics Command Line

Or, you can use <span style="color:#c77dff;">cache-dit-metrics</span> tool. For examples: 

```bash
cache-dit-metrics -h  # show usage
# all: PSNR, FID, SSIM, MSE, ..., etc.
cache-dit-metrics psnr -i1 true.png -i2 test.png  # image
cache-dit-metrics psnr -i1 true_dir -i2 test_dir  # image dir
```

## PSNR Range, Pairing and `skip_inf`

`calculate_psnr(image_true, image_test, data_range=None)` compares images in `float64` (no uint8 wrap-around) and picks the peak from the inputs:

- Unsigned integer arrays default to their dtype maximum: `uint8 -> 255.0` (unchanged) and `uint16 -> 65535.0` (no more negative PSNR on 16-bit images).
- Float and signed integer arrays keep the historical peak of `255.0` for backward compatibility. Pass `data_range` explicitly for other scales, e.g. `calculate_psnr(a, b, data_range=1.0)` for float images in `[0, 1]`. A one-time warning is logged when float inputs look like `[0, 1]` but `data_range` was omitted.
- `data_range` must be a finite positive number; anything else raises `ValueError`.
- `compute_psnr_file(image_true, image_test, data_range=None)` forwards `data_range` to `calculate_psnr` or, with `set_psnr_type("skimage")` / `--psnr-type skimage`, to `skimage.metrics.peak_signal_noise_ratio`.
- `set_psnr_type` accepts only `"custom"` and `"skimage"`; unsupported values raise `ValueError` and leave the previous setting untouched.

Directory comparisons (`compute_psnr(dir_true, dir_test)`, `cache-dit-metrics psnr -i1 ... -i2 ...`) pair files by identical basename across recursive subdirectories. Files are ordered by basename only (trailing digits compare numerically, and numbered/unnumbered names never collide on parent directory digits), so an extra unmatched file in one directory no longer shifts or drops the remaining pairs.

Identical pairs score `inf`. By default `skip_inf=True` excludes them from the directory average and reports their count; when every pair is identical the result is `(None, pair_count)` and an info log explains how to include them. Pass `skip_inf=False` to keep `inf` in the average, which returns `(inf, pair_count)` as soon as one pair is identical: `compute_psnr(dir_true, dir_test, skip_inf=False)`. Single-file and array calls return `(value, 1)` including `inf`. `data_range` and `skip_inf` are Python API keyword arguments; the CLI keeps the default behavior.

File inputs are loaded with `cv2.imread` (default `IMREAD_COLOR`), which drops the alpha channel and returns 3-channel BGR images. Array inputs keep their channels, so comparing an RGBA array with a file-loaded image needs slicing such as `array[:, :, :3]` first; `calculate_psnr` itself compares every channel of array inputs.

## Audio Metrics

Audio models (e.g. LongCat-AudioDiT) need a different measurement set: a waveform PSNR is destroyed by a phase flip or a one-sample shift that nobody can hear.

```python
from cache_dit.metrics import compute_si_sdr, compute_snr, compute_mel_psnr, compute_mel_ssim

si_sdr,    n = compute_si_sdr("true.wav", "test.wav")     # dB, inf when identical
snr,       n = compute_snr("true.wav", "test.wav")        # dB, no gain compensation
mel_psnr,  n = compute_mel_psnr("true.wav", "test.wav")   # dB, on 80-dim log-mel
mel_ssim,  n = compute_mel_ssim("true_dir", "test_dir")   # on the log-mel spectrogram
```

| Metric | Domain | Ignores | Sensitive to |
|---|---|---|---|
| `si_sdr` | waveform | a global gain (least-squares rescale) | sample-level error / phase |
| `snr` | waveform | nothing | gain change and sample-level error |
| `mel_psnr` | 80-dim log-mel | phase, absolute time shift | spectral envelope distance |
| `mel_ssim` | 80-dim log-mel | global gain, small shifts | time-frequency structure (harmonics, formants) |

Read them together. A diffusion TTS run is chaotic: a different kernel changes the sampling trajectory, so `si_sdr` collapses (often below 0 dB) while the audio still says the same words. Use `si_sdr` / `snr` as a bit-exactness gate for cache and offload (which should be identical), and `mel_psnr` / `mel_ssim` for parallel / quantized runs — always against a same-configuration rerun, since that rerun is the numerical noise floor.

```bash
cache-dit-metrics si_sdr mel_ssim -a1 true.wav -a2 test.wav   # audio
cache-dit-metrics all -a1 true_dir -a2 test_dir               # audio dir, 24 kHz defaults
```
