# CFG benchmark reproduction

The runner compares native or model-parallel inference with two-way CFG on full
Diffusers checkpoints. See the [CFG usage guide](../../docs/user_guide/CFG_PARALLEL.md)
for supported configurations.

## Setup

From the repository root, install a CUDA build of PyTorch and the dependencies:

```bash
python -m pip install -e '.[parallelism]' accelerate numpy pillow sentencepiece protobuf ftfy
```

Use complete local Diffusers checkpoints. Qwen requires the mask-based transformer
contract. Qwen-Image-Edit and Wan I2V require an input image. For Wan2.2 TI2V 5B,
keep `expand_timesteps` enabled and use `--vae-dtype fp32` for both sides if retaining
the checkpoint's FP32 VAE. Install `imageio imageio-ffmpeg` for optional MP4 exports.

## Run the four-model matrix

Set the paths and run the supplied script on a host with four GPUs:

```bash
export MODEL_ZIMAGE=/models/Z-Image
export MODEL_QWEN=/models/Qwen-Image
export MODEL_EDIT=/models/Qwen-Image-Edit
export MODEL_WAN=/models/Wan2.2-TI2V-5B-Diffusers
export CFG_BENCH_OUTPUT=results/cfg_parallel_review
bash bench/cfg_parallel/reproduce_main.sh
```

The script uses the supplied reference image, configurable through `CFG_BENCH_IMAGE`,
and runs three paired cases for each family with caching off and on. Z-Image and Wan
compare one GPU with CFG2 on two GPUs. Qwen and Edit compare TP2 on two GPUs with
CFG2 × TP2 on four GPUs. Use the same inputs, model revision, runtime options, and
dependency versions on both sides of each comparison.

## Compare outputs

```bash
python bench/cfg_parallel/aggregate_cfg_benchmarks.py \
  --results-dir results/cfg_parallel_review --output-dir evaluation \
  --reference-mode qwen=tp2 --reference-mode qwen-edit=tp2 \
  --candidate-mode qwen=cfg2tp2 --candidate-mode qwen-edit=cfg2tp2 \
  --candidate-mode zimage=cfg2 --candidate-mode wan-i2v=cfg2 \
  --require-cache both --expected-cases bench/cfg_parallel/benchmark_cases.json
python bench/cfg_parallel/metrics_cfg_outputs.py \
  --manifest evaluation/comparisons.json --output evaluation/metrics.json
```

Report the slowest rank's latency and the GPU count. With `--preencode`, timing
excludes prompt encoding and includes the decoded output and applicable VAE
conditioning. Compare uncached runs first, then report approximate-cache results
and observed cache hits separately. The aggregator checks case fingerprints and
the latent capture scope. The metric tool requires `scikit-image` for SSIM.

[Historical December 4 measurements](results_20261204.json) contain the full
matrix results, including peak memory and output hashes. Those measurements were
collected against upstream `6ea9292` on RTX 5090 GPUs.
