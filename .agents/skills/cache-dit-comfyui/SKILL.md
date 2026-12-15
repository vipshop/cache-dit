---
name: cache-dit-comfyui
description: "Use when working on the cache-dit ComfyUI integration: installing or linking custom_nodes, building/running Cache-DiT Model and Cache-DiT Sample workflows, debugging Ray/quantization/FFPA/H3 issues, or planning ComfyUI enhancements. The nodes reuse cache-dit ModelAdapter/RequestMapper/RayPipelineEngine and run cache-dit sampling instead of ComfyUI's native KSampler. 触发词：ComfyUI、Cache-DiT Model、Cache-DiT Sample、custom_nodes、ComfyUI 节点、H3-Image、Qwen-Image-2.1-Turbo、ComfyUI quick start、ComfyUI 工作流、ComfyUI OOM、ComfyUI FFPA、ComfyUI NVFP4."
user-invocable: true
---

# Cache-DiT ComfyUI

## What this skill is for

Use this skill when the task is about the ComfyUI integration in the cache-dit
repository, not about ComfyUI's native model/sampler path.

Typical requests:

- Install ComfyUI and link `cache-dit/comfyui` into `custom_nodes`.
- Create or debug a `Cache-DiT Model -> Cache-DiT Sample -> Save Image/Video` graph.
- Run cache-dit models with cache, quantization, compile, parallelism or offload.
- Tune a local-path workflow for H3-Image, Qwen-Image-2.1-Turbo, FLUX or other models.
- Explain why a node is missing, a model OOMs, FFPA/NVFP4 is unavailable, or a step count
  is rejected.
- Plan improvements to the ComfyUI integration.

Authoritative user guide:

```text
cache-dit/docs/user_guide/COMFYUI.md
```

`cache-dit/comfyui/README.md` is a symlink to that file. Edit only the guide; do not create
a second copy.

## Current implementation

### Layout

```text
cache-dit/comfyui/
├── __init__.py       # node mappings + route registration
├── nodes.py          # CacheDiTModel / CacheDiTSample (ComfyUI V1 nodes)
├── config.py         # node inputs -> serve args, load key, YAML validation
├── runtime.py        # single resident ModelAdapter, lifecycle, status
├── media.py          # IMAGE/MASK <-> PIL, VIDEO/AUDIO conversion
├── api.py            # /cache-dit/status and /cache-dit/unload
└── examples/
    ├── minimax_h3_image_quickstart.json
    ├── qwen_image_21_turbo_quickstart.json
    └── flux2_klein_4b_ascend_quickstart.json
```

`comfyui/README.md -> ../docs/user_guide/COMFYUI.md`.

### Execution model

- ComfyUI only supplies the graph UI, local model path, prompt, seed, size and media.
- `Cache-DiT Model` calls the same serve config bridge used by `cache-dit-generate` and
  `cache-dit-serve`, then `prepare_ray_model()` and `ModelAdapter.setup/warmup`.
- `Cache-DiT Sample` calls `RequestMapper.map/map_video`, `ModelAdapter.infer` and
  `ModelAdapter.output_from_output`.
- Model loading, text encoding, sampling, VAE, cache, quantization, parallelism, compile
  and offload execute in cache-dit/Ray workers.
- One active model per ComfyUI process; bs=1; local Ray. CUDA is the default;
  `ray_device=npu` selects single-worker Ascend text-to-image or `flux2_klein_4b_edit`.
  For FLUX.2-klein-4B edits, select `IE2I` and connect an IMAGE batch to `images`.
- The driver retains a full CPU source pipeline in the auto Ray path. This is inherited
  from serve and is a known memory cost.

### Nodes

`Cache-DiT Model`:

- `model`: local directory, registered name, or repo id. Local path is the recommended
  user-facing form.
- `task`: `AUTO`, `T2I`, `IE2I`, `T2V`, `T2VA`.
- `launch_yaml`: canonical launch YAML; same schema as `--launch-config`.
- `warmup`: warmup calls; keep at least one for SVDQ few-shot.
- `warmup_num_inference_steps`: optional shorter warmup.
- `ray_address` / `ray_runtime_env` / `ray_transfer_backend`: advanced Ray options.
- `ray_device`: optional, appended after the existing widgets. Use `npu` with
  BF16 source weights, one warmup call and a single worker. To enable MindIE-SD
  dynamic INT8, keep transfer `auto` and set `quantize: {quant_type: w8a8_npu}`.

`Cache-DiT Sample`:

- Takes the runtime handle plus prompt, negative prompt, size, steps, seed, guidance,
  frames/fps and optional image/mask.
- Returns `IMAGE` and/or `VIDEO`.
- Numeric `0` means auto; guidance `-1` means auto. H3-Image has a fixed 6-step schedule.

### Supported model scope

The nodes accept cache-dit registered models whose task is `T2I`, `IE2I`, `T2V` or `T2VA`.
At the time of writing, 121 models are registered: 98 are in those four tasks and 23 are
rejected (`I2V`, `FL2VA`, `REF2VA`, `S2V`, `VACE`, `ANIMATE`, `T2A`).

The five first-round verified presets are:

| Model | Verified path |
|---|---|
| `flux` | single GPU, cache+FP8+compile; 2-GPU Ulysses2 |
| `flux2_klein_9b` | single GPU and 2-GPU Ulysses2, cache+FP8+compile |
| `qwen_image_21_turbo` | single GPU NVFP4+TE FP8+compile+FFPA; 2-GPU Ulysses2 |
| `minimax_h3_image` | 1024² single-GPU layerwise; 2-GPU TP2+TE-P |
| `minimax_h3` | single-GPU layerwise; 4-GPU TP2+CP2, T2VA |

This table is a verified-preset list, not the full supported-model list.

## Install and link

### 1. ComfyUI environment

Use the same Python environment for ComfyUI and cache-dit. Do not install cache-dit into a
different interpreter.

```bash
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If a CUDA-specific PyTorch is required, install it before `requirements.txt` according to
ComfyUI's install instructions. `requirements.txt` includes `comfy-aimdo`,
`comfy-kitchen`, `av` and the other ComfyUI runtime dependencies.

### 2. cache-dit and custom node link

```bash
git clone https://github.com/vipshop/cache-dit.git
cd cache-dit
pip install -e ".[core]"

ln -sfn "$(pwd)/comfyui" /path/to/ComfyUI/custom_nodes/cache-dit
```

If cache-dit is installed from PyPI, keep the source checkout only for the node directory
and keep its revision aligned with the installed package:

```bash
pip install -U "cache-dit[core]"
ln -sfn /path/to/cache-dit/comfyui /path/to/ComfyUI/custom_nodes/cache-dit
```

Verify:

```bash
ls -l /path/to/ComfyUI/custom_nodes/cache-dit
python -c "import cache_dit; print(cache_dit.__file__)"
```

### 3. Put the local model path in the workflow JSON

The examples use the local path directly in the Model node. No model-path environment
variable is required. For example, edit `comfyui/examples/minimax_h3_image_quickstart.json`
node `id: 1`:

```json
"widgets_values": [
  "/path/to/MiniMax-H3-Image",
  "T2I",
  "<launch_yaml>",
  1,
  0,
  "",
  "",
  "auto"
]
```

Array positions:

| Index | Field |
|---:|---|
| 0 | local model directory |
| 1 | task |
| 2 | full launch YAML string |
| 3 | warmup |
| 4 | warmup_num_inference_steps |
| 5 | ray_address |
| 6 | ray_runtime_env |
| 7 | ray_transfer_backend |

### 4. Start and verify

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
python main.py --listen 127.0.0.1 --port 8199
```

```bash
curl -s http://127.0.0.1:8199/object_info/CacheDiTModel
curl -s http://127.0.0.1:8199/object_info/CacheDiTSample
curl -s http://127.0.0.1:8199/cache-dit/status
```

Open `http://127.0.0.1:8199`, load a workflow, and click Run.

## Launch YAML

Use canonical sections only:

```yaml
parallel:
  ulysses: 2
  tp: 2
  ulysses_anything: true
  text: true
quant_communicate:
  bits: 6
cache:
  type: DBCache
  steps_mask: true
quantize:
  quant_type: float8_per_row
attn:
  type: native
compile:
  components: [transformer]
```

Do not use legacy `cache_config:`. The authoritative `{xxx}-config` keys and examples are
in `cache-dit/docs/user_guide/CLI.md`.

Useful syntax:

- Transformer NVFP4 + weight-only FP8 text encoder:

```yaml
quantize:
  quant_type: nvfp4
  text_encoder: float8_weight_only
```

- FFPA FP8 attention: `attn: {type: ffpa, bits: 8}`. This resolves to `ffpa_fp8`; it is
  not GEMM weight quantization.
- Communication quantization: `quant_communicate: {bits: 8|6|4}`.
- Fixed-step H3-Image: use `num_inference_steps: 6` or leave auto; `7` is invalid.

## Verified behavior and constraints

### H3-Image

- Official schedule is fixed 6 steps; `sample_sigmas` has 7 points because it includes the
  terminal zero.
- RequestMapper must lock `len(sigmas) - 1`, not `len(sigmas)`. This bug was fixed; without
  it, steps=6 is rejected as "locked to 7".
- Use 1024². A 256² request can produce tiled/corrupted output.
- Single GPU: `offload: {type: layerwise}`. `adaln_online`/`adaln_host` can still OOM on the
  63 GB conditioner.
- Four GPUs: `tp=2, ulysses=2, ulysses_anything=true, text=true`; no layerwise needed.

### H3 T2VA

- Default 50 steps in the cache-dit entry; steps are configurable but 7 is not a validated
  official point.
- Single GPU: layerwise offload.
- Four GPUs: U2T2 + UAA + TE-P + VAE-P.
- PSNR is not a primary gate; use video SSIM + audio mel SSIM/SI-SDR + visual inspection.
- FP8 can damage audio; record functional and quality separately.

### Qwen-Image-2.1-Turbo

- Fixed 8-step sigmas; keep steps at 8 or auto.
- Verified single-GPU recipe:

```yaml
quantize:
  quant_type: nvfp4
  text_encoder: float8_weight_only
compile:
  components: [transformer]
attn:
  type: ffpa
  bits: 8
```

- NVFP4 requires Blackwell/sm120; FFPA requires the `ffpa-attn` CUDA wheel.
- Logs should show 224 quantized Linear layers, text encoder `float8_weight_only`, and
  attention backend `ffpa_fp8`.

### FLUX / Klein

- FLUX.1-dev: 28 steps; cache default; FP8+compile.
- FLUX.2-Klein-9B: 4 steps; cache needs `ws=1` and a threshold sweep.
- Both were verified single-GPU and 2-GPU Ulysses2.

## Known issues and troubleshooting

### ComfyUI custom node missing

- Confirm `custom_nodes/cache-dit` is a symlink to the actual cache-dit checkout.
- Use an absolute target in `ln -sfn`; a wrong relative target silently creates a broken
  link.
- Restart ComfyUI after linking.
- Check startup logs for `IMPORT FAILED`; a ComfyUI dependency such as `comfy_angle` can
  fail independently of this node.
- Query `/object_info/CacheDiTModel` and `/object_info/CacheDiTSample`.

### Ray worker dies during startup

ComfyUI sets `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`. Ray workers inherit it and
NCCL2 process-group initialization can abort. The runtime removes that variable before
`prepare_ray_model`; do not reintroduce it in a wrapper that starts Ray first.

### OOM

- H3/H3-Image single GPU: use `layerwise`; AdaLN-only offload can still OOM.
- H3/H3-Image distributed: use TP+CP/TE-P; 4 GPUs for H3 T2VA.
- H3-Image 1024² is required; 256² is not a smaller equivalent workload.
- Reduce compile or quantization only after checking the actual peak, not as a silent
  fallback.

### Node visible but Run does nothing

- Check `/cache-dit/status`.
- A model load can take minutes; status should show `STARTING`.
- During `STARTING`, unload returns false; wait for READY.
- Check the ComfyUI console for traceback; the Sample node surfaces `RuntimeFailure`.

### Step errors

- H3-Image: only 6/auto.
- Qwen Turbo: 8/auto.
- H3 video: configurable, but cache presets were built for the startup step count. The
  runtime load key includes steps so changing them rebuilds the model.

## Future optimization plan

Priority order:

1. **ComfyUI V3 native API** — add `comfy_entrypoint`/V3 schema and keep V1 mappings as a
   compatibility fallback; verify against the current ComfyUI release.
2. **Dynamic model selector** — lazy registry-backed Combo instead of free-form STRING;
   avoid importing every model family at startup.
3. **Better progress/cancel** — stream Ray worker step progress to the ComfyUI node and
   design cooperative cancellation; current calls are blocking and have no step progress.
4. **UI unload button** — expose `/cache-dit/unload` and status in the node/web extension,
   instead of terminal-only API.
5. **Per-model presets** — ship validated launch YAML presets and validation for the five
   first-round models; warn when a generic recipe is applied to an untested model.
6. **Cache stats presentation** — expose rank0/all-rank Cache Steps, quantization layer
   count, compile graph count and offload placement in the node UI.
7. **Reduce driver memory** — evaluate a `pipe=None`/source-pipeline-free Ray startup path;
   this is an architecture PoC, not a small patch.
8. **More task coverage** — I2V/FL2VA/REF2VA/S2V need reference media inputs and new node
   schemas; do not fake support by reusing T2V fields.
9. **Automated acceptance** — turn the five-model matrix into opt-in GPU tests with
   per-model expected status, Cache Steps and media checks.
10. **Packaging** — decide whether to publish a Comfy Registry package or keep the
    source-only symlink; the current README/guide is source-only.

Do not treat the five presets as the full support boundary. Any registered model in
`T2I/IE2I/T2V/T2VA` can be tried, but its cache/quantization/parallel/offload recipe must be
validated separately.
