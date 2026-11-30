# Cache-DiT Serving

For production deployment, use [SGLang Diffusion](https://docs.sglang.io/diffusion/performance/cache/cache_dit.html) or [vLLM-Omni](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/cache_dit/); both integrate Cache-DiT directly. The `cache_dit.serve` command below is a lightweight local HTTP server for debugging and validating Cache-DiT acceleration recipes. It is single-model, single-request (bs=1), and is not a production serving system.

## Install and start

```bash
pip install -U "cache-dit[core]"

# Single GPU: the pipeline-level Ray engine uses one actor.
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve \
  black-forest-labs/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12' \
  --compile \
  --port 8000

# Two GPUs: Ulysses2 plus component parallelism and component compilation.
CUDA_VISIBLE_DEVICES=0,1 python3 -m cache_dit.serve \
  black-forest-labs/FLUX.1-dev \
  --parallel-config 'ulysses=2,text=true,vae=true' \
  --compile-text-encoder \
  --compile-vae
```

The positional argument and acceleration flags are the same as `cache_dit.generate`. A local model directory is matched to a registered example by basename; add `--task IE2I` when one checkpoint has both T2I and editing examples. `cache-dit-serve` is the equivalent console entry point. The HTTP listener opens only after model loading, Ray worker initialization, warmup, and any SVDQ few-shot quantization have completed.

Common server flags:

| Flag | Default | Meaning |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8000` | Listen address |
| `--served-model-name` | Example name | Model id returned by `/v1/models` |
| `--output-dir` | `./outputs/serve` | Generated image directory |
| `--api-key` | `$CACHE_DIT_API_KEY` | Optional bearer token; `/health` remains public |
| `--max-image-mb` | `20` | Per-upload size limit |
| `--public-url` | Request base URL | URL prefix used behind a reverse proxy |
| `--ray-address` | None | Existing Ray cluster address |
| `--ray-runtime-env` | None | JSON object forwarded to `ray.init` |
| `--ray-transfer-backend` | `auto` | `auto`, `save_pretrained`, `from_pretrained`, or `object_store` |
| `--ray-use-compile` | False | Compile transformer modules in Ray workers |

## OpenAI-compatible API

- `POST /v1/images/generations`: T2I JSON request.
- `POST /v1/images/edits`: IE2I multipart request. One or multiple `image` fields are accepted; repeated fields are mapped to an image list when the pipeline expects one. The OpenAI SDK's repeated `image[]` encoding is accepted too. `mask` is optional and follows OpenAI alpha semantics: transparent pixels are edited, opaque pixels are preserved.
- `GET /v1/models`, `GET /v1/models/{id}`: Loaded model metadata.
- `GET /health`: Driver and Ray actor status.
- `GET /v1/images/{id}/content`: Image referenced by a `url` response.
- `GET /docs`: FastAPI schema and interactive documentation.

```bash
curl -s http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"a cat holding a sign","size":"512x512","seed":0,"response_format":"b64_json"}'

curl -s http://127.0.0.1:8000/v1/images/edits \
  -F image=@input.png \
  -F prompt='make the background blue' \
  -F size=512x512 \
  -F response_format=b64_json
```

`n` must be 1. `response_format` defaults to `b64_json`; `url` returns a local content URL. `output_format` defaults to lossy JPEG at quality 95 to minimize response latency and payload size; pass `output_format="png"` for lossless pixels or `webp` for another compressed format. Responses also report `output_format`, `output_bytes`, `inference_time_s`, and `serialization_time_s` so model execution and response encoding can be measured separately. `seed`, `num_inference_steps`, `guidance_scale`, `true_cfg_scale`, and `negative_prompt` are Cache-Dit extension fields (use `extra_body` with the OpenAI SDK). Request fields override startup CLI defaults, which override example defaults. `stream=true`, `partial_images>0`, `background=transparent`, and task-mismatched requests return an OpenAI-style 400 error. `steps_mask` or a checkpoint-provided fixed `sample_sigmas` locks the native step count.

## Acceleration support and limits

The driver is a normal uvicorn process; model ranks are Ray actors managed only by `cache_dit.ray`. Requests are serialized with an `asyncio.Lock`. Client disconnects do not cancel an in-flight Ray call; the server waits for it to finish before accepting the next request.

Supported: DBCache/calibrators, transformer quantization, attention backends, Ulysses/Ring/TP, TE-P/VAE-P/ControlNet-P, transformer and component compilation, and SVDQ few-shot including its own layerwise offload. Component parallelism must be written with an active degree greater than one, for example `--parallel-config 'tp=2,text=true'`; a modifier by itself is rejected instead of silently doing nothing.

Rejected at startup: CUDA Graph, full-graph compile, forced dynamic compile, max-autotune, disabling repeated-block compile, device-map balance, generic pipeline CPU offload, VAE tiling/slicing, profiler/memory tracking, and text-encoder quantization. By default, each Ray worker creates a generator on its local CUDA device, matching `cache_dit.generate`; `--generator-device cpu` explicitly selects CPU sampling instead. The driver transports only the seed and device policy, not a CUDA generator object. Per-request cache/quantization/parallelism changes, video, request-level LoRA, multi-model routing, multi-replica scaling, and multi-node operation are outside the first version. Per-request cache summaries are not available because cache statistics live in the workers.

Generated files are kept in `--output-dir`. On shutdown, uvicorn closes the Ray engine and kills remaining actors after a bounded wait. No TLS, tenant isolation, rate limiting, or persistent output database is provided; use a reverse proxy if those are required.
