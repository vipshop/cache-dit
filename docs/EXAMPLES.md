# Examples for Cache-DiT

Minimal `cache_dit.generate` commands for the bundled models. Single-GPU first, then multi-GPU.
Full generate/serve/convert options: [CLI Reference](user_guide/CLI.md).

## Installation

```bash
# PyPI, stable release. The quantization extra adds torchao/bitsandbytes for FP8/FP4/INT4/SVDQ.
pip install -U "cache-dit[quantization]"
# +cu13 wheel: CUDA extensions (SVDQuant, FP8 Ulysses communication).
pip install -U "cache-dit[quantization]" --extra-index-url https://vipshop.github.io/cache-dit/whl/cu13/
```

Other platforms, extra dependencies and source builds:
📘[Installation](https://cache-dit.readthedocs.io/en/latest/user_guide/INSTALL/).

## Single GPU

```bash
python3 -m cache_dit.generate \
  black-forest-labs/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12' \
  --calibrator-config 'taylorseer,order=1' \
  --quantize-config 'float8_per_row' \
  --attn-config 'native' \
  --compile-config 'transformer'
```

This is the full single-card stack: DBCache + TaylorSeer + FP8 + native attention + compile. Drop the
optimization flags for a plain baseline; use the `flux` registered model name with `FLUX_DIR` instead of the
repo id if preferred; add `--save-path` to control the output name.

Common overrides: `--model-path`, `--prompt`, `--sampling-config 'height=1024,width=1024,steps=28,seed=0'`,
`--save-path`. A model directory or repo id can stand in for the registered model name; add `--task T2I` when
the checkpoint serves several tasks.

Attention takes the same `k=v` form: `--attn-config 'ffpa,bits=8'` is the ffpa fp8 family
(`ffpa_fp8`), `'ffpa,bits=4'` is `ffpa_fp4`, and later keys belong to the selected family, e.g.
`'ffpa,bits=8,fp8_hadamard=true'`.

## Multi GPU

The CLI starts the workers itself (`--launcher auto`), so no external `torchrun` is required. The
product of the parallel degrees must equal the number of processes.

```bash
CUDA_VISIBLE_DEVICES=4,5 python3 -m cache_dit.generate \
  black-forest-labs/FLUX.1-dev \
  --parallel-config 'ulysses=2' \
  --quant-communicate-config 'bits=8' \
  --cache-config 'DBCache,rdt=0.12' \
  --calibrator-config 'taylorseer,order=1' \
  --quantize-config 'float8_per_row' \
  --attn-config 'native' \
  --compile-config 'transformer'
```

This is the full two-card stack: Ulysses 2 + FP8 communication quantization + DBCache + TaylorSeer +
FP8 weights + native attention + compile. Replace `'ulysses=2'` with `'tp=2'` for tensor parallelism,
or `'ulysses=2,tp=2'` for the 4-card CP+TP hybrid, as long as the degrees multiply to the process
count.

`vae=true`, `text=true` and `controlnet=true` are modifiers: keep them in the same
`--parallel-config` value as an active `ulysses` / `ring` / `tp` degree. A value with only a
modifier is a no-op.

For `minimax_h3` tensor parallelism, add `local_weight_shards=true` to slice the supported weights on
the CPU before placing them: `--parallel-config 'tp=2,text=true,local_weight_shards=true'` also
shards the Qwen3-VL text encoder. Every rank must load identical, complete CPU weights for these
projections; see
[CPU weight requirements](user_guide/API_DOCS.md#parameter-description). A launch YAML sets
`local_weight_shards: true` in its `parallel` section.

With `ulysses_a2a=true`, cache-dit pipelines QKVO all-to-all per head group while calling the
selected backend's regular attention implementation. It supports pure Ulysses CP2/CP4 with native
PyTorch SDPA, FA2, and FFPA fp16/bf16 or FP8/FP4 attention. The examples below use the same
communication schedule with FA2, FFPA FP8, and FFPA FP4 respectively; no special attention build is
required. See [Pipelined QKVO All-to-All](user_guide/CONTEXT_PARALLEL.md#ulysses-a2a).

```bash
for attn in 'flash' 'ffpa,bits=8' 'ffpa,bits=4'; do
  CUDA_VISIBLE_DEVICES=0,1 python3 -m cache_dit.generate \
    black-forest-labs/FLUX.1-dev \
    --parallel-config 'ulysses=2,ulysses_a2a=true' \
    --attn-config "${attn}" \
    --cache-config 'DBCache'
done
```

FlashInfer FA2 is a separate B1-only opt-in (dense non-causal MHA, fp16/bf16, forward-only):

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 -m cache_dit.generate \
  black-forest-labs/FLUX.1-dev \
  --parallel-config 'ulysses=2,ulysses_a2a=true' \
  --attn-config 'flashinfer' \
  --cache-config 'DBCache'
```

## Offline quantized checkpoints

Convert once, then generate or serve directly from the complete checkpoint directory. The converter
supports TorchAO FP8/NVFP4, native FP8/NVFP4, and SVDQ DQ; the example below quantizes both the FLUX
transformer and its primary text encoder:

```bash
python3 -m cache_dit.convert black-forest-labs/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-fp8 \
  --quantize-config 'float8_per_row,text:float8_weight_only'

python3 -m cache_dit.generate ./FLUX.1-dev-fp8 \
  --cache-config 'DBCache,rdt=0.12' --compile-config 'transformer' \
  --sampling-config 'height=1024,width=1024,steps=28,seed=0' \
  --save-path ./flux-reloaded.png

python3 -m cache_dit.serve ./FLUX.1-dev-fp8 \
  --cache-config 'DBCache,rdt=0.12' --compile-config 'transformer'
```

The output directory name is arbitrary: `quant_manifest.json` records the source model used for
selection. Do not repeat `--quantize-config` when loading it. Modular pipelines additionally require
`--workflow`, for example `python3 -m cache_dit.convert MiniMaxAI/MiniMax-H3 --workflow t2va ...`. See the
[quantized pipeline converter guide](user_guide/QUANTIZATION.md#quantized-pipeline-converter-cli) for
all supported types, the checkpoint layout, and runtime restrictions.

## Local OpenAI-compatible server

Install the server and, for the Python clients, the OpenAI SDK:

```bash
pip install -U "cache-dit[core]" openai
```

Start a text-to-image server in one terminal:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve \
  black-forest-labs/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12' \
  --compile-config 'transformer'
```

A distributed server uses the same endpoint after all Ray workers and warmups are ready. This is the
full 4-GPU Ulysses + FP6 communication + DBCache + TaylorSeer + FP8 GEMM + FP8 attention + compile
recipe (install `ffpa-attn` for the FP8 attention backend):

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 -m cache_dit.serve \
  black-forest-labs/FLUX.1-dev \
  --parallel-config 'ulysses=4' \
  --quant-communicate-config 'bits=6' \
  --cache-config 'DBCache,rdt=0.15' \
  --calibrator-config 'taylorseer,order=1' \
  --quantize-config 'float8_per_row' \
  --attn-config 'FFPA,bits=8' \
  --compile-config 'transformer,vae' \
  --port 8002
```

Startup sampling options such as `--prompt` are optional defaults for warmup and requests that omit
them. Clients normally pass `prompt` per request, as shown below.

For image editing, start an IE2I server instead (a separate port is shown so both can coexist):

```bash
CUDA_VISIBLE_DEVICES=1 python3 -m cache_dit.serve \
  black-forest-labs/FLUX.2-klein-4B \
  --task IE2I \
  --port 8001
```

### Python clients

Run these commands from the repository root. `--image` switches the synchronous client from T2I to
editing; repeat it for multi-image editing. Set `CACHE_DIT_API_KEY` and `CACHE_DIT_BASE_URL` instead
of passing credentials or a custom endpoint on every command if preferred.

```bash
# T2I
python3 examples/serve/openai_client.py \
  --prompt 'A cat holding a sign that says hello world' \
  --size 512x512 \
  --output outputs/serve-t2i.jpg

# Single-image editing
python3 examples/serve/openai_client.py \
  --base-url http://127.0.0.1:8001/v1 \
  --model flux2_klein_4b_edit \
  --image input.png \
  --prompt 'Make the background blue' \
  --output outputs/serve-edit.jpg

# Multi-image editing
python3 examples/serve/openai_client.py \
  --base-url http://127.0.0.1:8001/v1 \
  --model flux2_klein_4b_edit \
  --image first.png \
  --image second.png \
  --prompt 'Combine the subjects into one scene' \
  --output outputs/serve-multi-edit.jpg

# Concurrent T2I requests; the first-version server serializes inference internally
python3 examples/serve/async_client.py \
  --requests 3 \
  --size 512x512 \
  --output-dir outputs/serve-concurrent
```

### curl

```bash
# T2I
curl -s http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"a cat holding a sign","size":"512x512","seed":0,"response_format":"b64_json"}'

# Multi-image editing; use one image field for single-image editing
curl -s http://127.0.0.1:8001/v1/images/edits \
  -F model=flux2_klein_4b_edit \
  -F image=@first.png \
  -F image=@second.png \
  -F prompt='Combine the subjects into one scene' \
  -F size=1024x1024 \
  -F seed=0 \
  -F response_format=b64_json
```

Image responses default to JPEG at quality 95 to reduce encoding time and payload size. Use
`--output-format png` with either Python client, or `output_format="png"` in a raw request, when
lossless pixels are required. `response_format="url"` skips base64 entirely; `output_bytes`,
`inference_time_s`, and `serialization_time_s` expose the response cost separately from inference.

The serve command accepts the same model selector and acceleration flags as generate. It is a
single-model, bs=1 local debugging server with Images, Videos, `/v1/models`, and `/health`; see
[Serving Deployment](https://cache-dit.readthedocs.io/en/latest/user_guide/SERVING/) for multipart
edits, multi-GPU Ray workers, supported optimizations, and limits.

### OpenAI Videos

Start Wan on one GPU, H3 with single-GPU AdaLN residency, or H3 with the full 4-GPU recipe:

```bash
# Wan2.1 T2V, one GPU
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve \
  Wan-AI/Wan2.1-T2V-1.3B-Diffusers --port 8000

# MiniMax-H3 T2VA, one GPU
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve \
  MiniMaxAI/MiniMax-H3 --offload-config adaln_host --port 8000

# MiniMax-H3 T2VA, eight GPUs: TP2 + Ulysses4 + TE-P + VAE-P + FP8 GEMM + FP4 attn + FP6 comm + cache + compile
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m cache_dit.serve \
  MiniMaxAI/MiniMax-H3 \
  --parallel-config 'ulysses=4,tp=2,ulysses_anything=true,text=true,vae=true' \
  --quant-communicate-config 'bits=6' \
  --cache-config 'DBCache,rdt=0.12' \
  --quantize-config 'float8_per_row' \
  --attn-config 'FFPA,bits=4' \
  --compile-config 'transformer' --port 8000

# Keep the H3 test prompt stable across GPU counts.
curl -s http://127.0.0.1:8000/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimax_h3","prompt":"The astronaut crosses the lunar surface as the camera pushes in towards the crater rim, dust drifting in the low gravity, earthrise on the horizon, cinematic."}'
```

Create, poll and download with the raw-response client, or call the same endpoints with curl:

```bash
python3 examples/serve/video_client.py \
  --model wan2.1_t2v --prompt 'A cat walking through a sunny garden' \
  --size 832x480 --seconds 3 --fps 16 --output outputs/serve-video.mp4

curl -s http://127.0.0.1:8000/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.1_t2v","prompt":"a cat walking in a garden","seconds":"3","fps":16}'
curl -s http://127.0.0.1:8000/v1/videos/VIDEO_ID
curl -s http://127.0.0.1:8000/v1/videos/VIDEO_ID/content?variant=video \
  --output outputs/serve-video.mp4
```

Jobs transition through `queued`, `in_progress`, and `completed` or `failed`. `seconds` and
`num_frames` are mutually exclusive; omitting both preserves the model default. H3 uses 24 fps,
aligns to `17*n+5` frames and accepts 5–15 second aligned durations. The response reports actual
output metadata. SDK 2.6.1 typed `Video` only accepts Sora ids/sizes, so real Cache-DiT models use
raw responses rather than fabricated Sora metadata. Jobs and files are local to one server process;
queued deletion is supported, running deletion returns 409, and shutdown waits for active inference.
T2VA jobs fail if the required soundtrack or its sampling-rate metadata is missing or cannot be muxed.

## Discover more

```bash
python3 -m cache_dit.generate list      # registered models and their default models
python3 -m cache_dit.generate --help    # every option, default and alias
```

Feature guides: [cache](https://cache-dit.readthedocs.io/en/latest/user_guide/DBCACHE_DESIGN/),
[quantization](https://cache-dit.readthedocs.io/en/latest/user_guide/QUANTIZATION/),
[attention](https://cache-dit.readthedocs.io/en/latest/user_guide/ATTENTION/),
[parallelism](https://cache-dit.readthedocs.io/en/latest/user_guide/CONTEXT_PARALLEL/),
[CPU offload](https://cache-dit.readthedocs.io/en/latest/user_guide/OFFLOAD/),
[compile](https://cache-dit.readthedocs.io/en/latest/user_guide/COMPILE/) and
[serving](https://cache-dit.readthedocs.io/en/latest/user_guide/SERVING/).
