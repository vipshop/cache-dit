# Cache-DiT Serving

For production deployment, use [SGLang Diffusion](https://docs.sglang.io/diffusion/performance/cache/cache_dit.html) or [vLLM-Omni](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/cache_dit/); both integrate Cache-DiT directly. The `cache_dit.serve` command below is a lightweight local HTTP server for debugging and validating Cache-DiT acceleration recipes. It is single-model, single-request (bs=1), and is not a production serving system. Full generate/serve/convert options: [CLI Reference](CLI.md).

## Install and start

```bash
pip install -U "cache-dit[core]"

# Single GPU: the pipeline-level Ray engine uses one actor.
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve \
  black-forest-labs/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12' \
  --compile-config 'transformer' \
  --port 8000

# Two GPUs: Ulysses2 plus component parallelism and component compilation.
CUDA_VISIBLE_DEVICES=0,1 python3 -m cache_dit.serve \
  black-forest-labs/FLUX.1-dev \
  --parallel-config 'ulysses=2,text=true,vae=true' \
  --compile-config 'transformer,text,vae'
```

The positional argument and acceleration flags are the same as `cache_dit.generate`. A local model directory is matched to a registered model by basename; add `--task IE2I` when one checkpoint has both T2I and editing models. `cache-dit-serve` is the equivalent console entry point. The HTTP listener opens only after model loading, Ray worker initialization, warmup, and any SVDQ few-shot quantization have completed.

A checkpoint produced by `cache-dit-convert` can be served directly. Its `quant_manifest.json` supplies model selection and the Ray workers restore the quantized components from the same directory; do not pass `--quantize-config` again:

```bash
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-fp8 \
  --quantize-config 'float8_per_row,text:float8_weight_only'

CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve ./FLUX.1-dev-fp8 \
  --cache-config 'DBCache,rdt=0.12' --compile-config 'transformer' --port 8000
```

Pre-quantized checkpoints reject request-independent LoRA fusion and `device_map=balanced`; TorchAO and native FP8/NVFP4 checkpoints do support TP, because the weights are dequantized, sharded along the TP axis, and re-quantized per rank. A checkpoint converted with `--parallel-config 'tp=N'` already contains per-rank slices: serve it with the same `tp=N` (add `ulysses`/`ring` freely, they are runtime-only) and loading only restores those slices. Passing a different `tp` is rejected with an explicit error. An SVDQ checkpoint accepts only `runtime_kernel` and `lora_layout` as `--svdq-config` runtime overrides. All other quantization settings are fixed at conversion time. On an already serialized SVDQ checkpoint, `--offload-config svdq` selects generic layerwise module offload; it does not arm few-shot quantization or repeat calibration.

Programmatic `enable_cache` calls on an already quantized pipeline must use `ray_transfer_backend='object_store'` or a `ray_transfer_fn` that reloads the checkpoint. The `save_pretrained` and `from_pretrained` transports are rejected because they cannot reconstruct quantized tensor subclasses and non-persistent native buffers safely.

T2V and T2VA use the same command. Wan runs with one Ray actor, MiniMax-H3 can stream its AdaLN tables and text encoder on one GPU, and the 4-GPU H3 recipe combines TP2 + Ulysses2 with text/VAE component parallelism, FP8 GEMM, FP4 attention and the model's default DBCache preset. Ulysses Anything Attention accepts arbitrary prompt-dependent packed sequence lengths:

```bash
# Wan2.1 T2V on one GPU
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve \
  Wan-AI/Wan2.1-T2V-1.3B-Diffusers --port 8000

# MiniMax-H3 T2VA on one GPU
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve \
  MiniMaxAI/MiniMax-H3 --offload-config adaln_host --port 8000

# MiniMax-H3 on four GPUs (install ffpa-attn for FP4 attention)
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m cache_dit.serve \
  MiniMaxAI/MiniMax-H3 \
  --parallel-config 'ulysses=2,tp=2,ulysses_anything=true,text=true,vae=true' \
  --cache-config 'DBCache' \
  --quantize-config 'float8_per_row' \
  --attn-config 'FFPA,bits=4' \
  --compile-config 'transformer' --port 8000
```

Common server flags:

| Flag | Default | Meaning |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8000` | Listen address |
| `--served-model-name` | Registered model name | Model id returned by `/v1/models` |
| `--output-dir` | `./outputs/serve` | Generated image and video directory |
| `--api-key` | `$CACHE_DIT_API_KEY` | Optional bearer token; `/health` remains public |
| `--max-image-mb` | `20` | Per-upload size limit |
| `--public-url` | Request base URL | URL prefix used behind a reverse proxy |
| `--max-queue-depth` | None | Maximum active (queued or running) video jobs; extra video create requests return HTTP 429 |
| `--request-timeout` | None | Maximum seconds to wait for the single execution slot (queue wait, not total generation time); timed-out requests return HTTP 504 |
| `--shutdown-grace-timeout` | `5.0` | Seconds to wait for running video jobs during shutdown before cancelling them. Actual process exit is still bounded by uvicorn's `--timeout-graceful-shutdown` (30 seconds in `cache_dit.serve`), so a larger value does not extend process lifetime |
| `--max-history` | `256` | Completed/failed video jobs and generated image records kept in memory before the oldest are evicted |
| `--ray-device` | `cuda` | Accelerator for Ray workers. `npu` enables single-worker Ascend text-to-image serving or `flux2_klein_4b_edit`. |
| `--ray-address` | None | Existing Ray cluster address |
| `--ray-runtime-env` | None | JSON object forwarded to `ray.init` |
| `--ray-transfer-backend` | `auto` | `auto` rebuilds a pipeline from the model directory inside each worker, avoiding a full-pipeline object-store copy; the other values are `save_pretrained`, `from_pretrained`, and `object_store` |

## Serve on one Ascend NPU

Prepare the driver, CANN and matching PyTorch/`torch_npu` as described in the
[Ascend NPU guide](ASCEND_NPU.md), then install `cache-dit[serving]` with a Ray version
that supports Ascend NPU accelerators. The single-NPU path serves text-to-image models and `flux2_klein_4b_edit` with BF16
source weights.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m cache_dit.serve /path/to/FLUX.1-dev \
  --ray-device npu --served-model-name flux --port 8000 \
  --sampling-config 'H=512,W=512,steps=4'
```

To enable [MindIE-SD W8A8](QUANTIZATION.md#mindie-sd-dynamic-int8-on-ascend), install `mindiesd`
in the worker environment and add `--quantize-config w8a8_npu` to the launch command. The
initial W8A8 support is scoped to the default Ray transfer backend (`auto`). The worker
quantizes the Transformer once at startup, before warmup, and logs the number of converted
and retained Linear layers.

Set `ASCEND_RT_VISIBLE_DEVICES` before starting Ray. With `--ray-address`, set it on the
Ray node that hosts the worker. Use the IDs visible to that node's CANN runtime.
For example, a Docker container with only host `/dev/davinci1` mounted may enumerate
that card as device `0` and require `ASCEND_RT_VISIBLE_DEVICES=0`. Ray reserves one NPU
and sets the worker's visibility.
The startup log reports the Ray-assigned device ID and the worker-local device `npu:0`.
The worker uses a CPU generator by default, as in local Ascend generation. For offline inference
with the same Ray NPU executor, see [`generate --ray-device npu`](CLI.md#ray-accelerator).

After warmup, check that the server is ready and submit one request:

```bash
curl -fsS http://127.0.0.1:8000/health

curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"a cat holding a sign","size":"512x512","seed":0,"output_format":"png"}' \
  | python3 -c 'import base64, json, sys; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))' \
  > serve-ascend.png
```

For image editing, start a separate server with `flux2_klein_4b_edit`. The equivalent
directory selector is `/path/to/FLUX.2-klein-4B --task IE2I` when the basename matches.
Use the edits endpoint with one or two `image` fields. For example, with MindIE-SD W8A8:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m cache_dit.serve flux2_klein_4b_edit \
  --model-path /path/to/FLUX.2-klein-4B --ray-device npu --quantize-config w8a8_npu --port 8001
```

```bash
curl -fsS http://127.0.0.1:8001/v1/images/edits \
  -F image=@subject.png -F image=@style.png -F output_format=png \
  -F prompt='Paint the subject in the style of the second image' \
  | python3 -c 'import base64, json, sys; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))' \
  > edited.png
```

For offline startup, set `CACHE_DIT_FORCE_USE_LOCAL_DATA=1` and `CACHE_DIT_DIR` to a
Cache-DiT checkout containing `examples/data` on the driver and worker. The editing model
loads its demo images when building the adapter. Each edit request supplies its own images.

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

`n` must be 1. `response_format` defaults to `b64_json`; `url` returns a local content URL. `output_format` defaults to lossy JPEG at quality 95 to minimize response latency and payload size; pass `output_format="png"` for lossless pixels or `webp` for another compressed format. Responses also report `output_format`, `output_bytes`, `inference_time_s`, and `serialization_time_s` so model execution and response encoding can be measured separately. `seed`, `num_inference_steps`, `guidance_scale`, `true_cfg_scale`, and `negative_prompt` are Cache-Dit extension fields (use `extra_body` with the OpenAI SDK). Request fields override startup CLI defaults, which override model defaults. `stream=true`, `partial_images>0`, `background=transparent`, and task-mismatched requests return an OpenAI-style 400 error. `steps_mask` or a checkpoint-provided fixed `sample_sigmas` / `denoising_step_list` locks the native step count.

## OpenAI Videos

T2V and T2VA checkpoints expose asynchronous local jobs through these endpoints:

- `POST /v1/videos`: Accept JSON or the OpenAI multipart form and return a `queued` job immediately.
- `GET /v1/videos/{id}`: Poll `queued`, `in_progress`, `completed`, or `failed` state. Progress is 0 until completion and 100 after completion; no synthetic per-step percentage is reported.
- `GET /v1/videos?after=&limit=&order=`: Stable creation-order pagination.
- `GET /v1/videos/{id}/content?variant=video`: Download the completed MP4.
- `DELETE /v1/videos/{id}`: Delete terminal jobs and their files. A queued job can be cancelled; a job already executing in Ray returns 409 instead of pretending to stop.

```bash
curl -s http://127.0.0.1:8000/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.1_t2v","prompt":"a cat walking in a garden","size":"832x480","seconds":"3","fps":16,"seed":0}'

curl -s http://127.0.0.1:8000/v1/videos/VIDEO_ID
curl -s http://127.0.0.1:8000/v1/videos/VIDEO_ID/content?variant=video \
  --output serve-output.mp4
curl -s -X DELETE http://127.0.0.1:8000/v1/videos/VIDEO_ID
```

`seconds` and the `num_frames` extension are mutually exclusive. `fps` selects the output cadence unless the pipeline has a fixed native rate. Wan aligns frames down to `4*n+1`; H3 uses 24 fps, accepts requested durations from 5 to 15 seconds, and then aligns up to `17*n+5`, matching the pipeline and CLI (a 15 s / 360-frame request generates 362 frames, or 15.083 s). Requests beyond 15 s are rejected before alignment. Omitting both duration fields preserves the model default (49 frames for Wan, 124 for H3). Responses always report the actual aligned `num_frames`, `seconds`, `size`, `fps`, output bytes, inference/serialization time and, when present, audio sampling rate. `input_reference`, remix, streaming, thumbnails and spritesheets are rejected explicitly. Missing T2VA audio, missing sampling-rate metadata and audio mux failures mark the job `failed` rather than silently dropping the soundtrack.

The sample client uses the OpenAI SDK raw-response create/retrieve methods and `download_content`:

```bash
python3 examples/serve/video_client.py \
  --model wan2.1_t2v --prompt 'A cat walking through a sunny garden' \
  --size 832x480 --seconds 3 --fps 16 --output serve-output.mp4
```

OpenAI SDK 2.6.1 restricts typed `Video` responses to Sora model ids and four Sora sizes. Raw responses preserve the real Cache-DiT model id and actual dimensions; do not replace them with fake Sora metadata. Job records are process-local and are not restored after a restart. All video endpoints use the same optional bearer authentication as Images.

## Acceleration support and limits

The driver is a normal uvicorn process; model ranks are Ray actors managed only by `cache_dit.ray`. With the default `--ray-transfer-backend auto`, workers rebuild the pipeline from the model directory instead of receiving a serialized full pipeline through the Ray object store; this keeps large modular checkpoints such as MiniMax-H3 from being duplicated in Plasma and in every worker at once. Inference calls are serialized with an `asyncio.Lock`; CPU encoding can overlap the next inference. Client disconnects do not cancel an in-flight Ray call; the server waits for it to finish before accepting the next request.

Supported: DBCache/calibrators, transformer and primary text-encoder quantization, attention backends, Ulysses/Ring/TP, TE-P/VAE-P/ControlNet-P, transformer and component compilation, generic pipeline CPU/sequential/layerwise offload, VAE tiling/slicing, SVDQ few-shot including its own layerwise offload, and AdaLN host residency/online plans. Component parallelism must be written with an active degree greater than one, for example `--parallel-config 'tp=2,text=true'`; a modifier by itself is rejected instead of silently doing nothing. Each worker applies offload after cache/parallelism, quantization, compile and VAE extras instead of moving the full pipeline first. AdaLN cannot be combined with SVDQ few-shot layerwise offload because that quantization controller must own initial placement.

`--cache-config 'DBCache,mode=v2'` selects per-block scheduling on every Ray worker; `mode=block` is
an alias. V2 retains the stock model loops and reports `dispatch_blocks_total`,
`compute_blocks_total`, `cached_steps_total` and other lifetime counters per context; the separate
`cached_step_indices` / `cfg_cached_step_indices` lists describe the current request. Control,
KV-writing and STG passes may intentionally have zero hits because their side effects require full
computation; do not interpret those requests as accelerated. Non-auto cache defaults to v1, while
`auto=true` defaults to v2 on each worker. Set `mode=v1` for legacy auto behavior; v2 never falls
back to a v1 lowering pass implicitly.

Rejected at startup: CUDA Graph, full-graph compile, forced dynamic compile for transformer/text/controlnet, max-autotune, disabling repeated-block compile, device-map balance, profiler/memory tracking, and VAE tiling/slicing together with VAE parallelism. A VAE-only `dynamic=true` is supported because it is forwarded to the VAE decoder/encoder without affecting the transformer. By default, each Ray worker creates a generator on its local CUDA device, matching `cache_dit.generate`; `--sampling-config 'generator_device=cpu'` explicitly selects CPU sampling instead. The driver transports only the seed and device policy, not a CUDA generator object. Per-request cache/quantization/parallelism changes, request-level LoRA, multi-model routing, multi-replica scaling, and multi-node operation are outside this version. Per-request cache summaries are not available because cache statistics live in the workers.

Generated images and `videos/*.mp4` files are kept in `--output-dir`. Only the newest `--max-history` (default `256`) completed/failed video jobs and generated image records stay addressable in memory; older records are evicted and their files removed, so a later `GET` for an evicted id returns HTTP 404 (a download already in progress keeps its file until it finishes). Video create requests beyond `--max-queue-depth` are rejected with HTTP 429, and an image request that waits longer than `--request-timeout` for the single execution slot returns HTTP 504 without interrupting the generation already running. On shutdown, uvicorn cancels queued video jobs, waits up to `--shutdown-grace-timeout` seconds for running video jobs, cancels the remainder, and always closes the Ray engine (killing remaining actors after a bounded wait); an interrupted video worker thread may still finish on its own after shutdown has returned. No TLS, tenant isolation, rate limiting, or persistent output database is provided; use a reverse proxy if those are required.
