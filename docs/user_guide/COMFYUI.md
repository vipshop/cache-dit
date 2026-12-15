# Cache-DiT for ComfyUI

ComfyUI nodes that run generation through cache-dit instead of ComfyUI's native sampler.
The nodes own model loading, sampling and VAE/TE execution; cache-dit applies cache,
quantization, parallelism, compile and offload inside its Ray workers.

![Configured H3-Image ComfyUI workflow](https://raw.githubusercontent.com/vipshop/cache-dit/main/docs/assets/comfyui_h3_image_quickstart.png)

This guide starts with the four-GPU `MiniMax-H3-Image` recipe: `TP2 + Ulysses2`, UAA,
text-encoder parallelism, FP6 communication quantization and the checkpoint's fixed
**6-step** schedule.

## Prerequisites

For all workflows, verify:

- ComfyUI is installed and its Python environment is active.
- `cache-dit[core]` is installed in that same environment.
- `cache-dit/comfyui` is linked under ComfyUI's `custom_nodes`.

The four-GPU H3-Image recipe also requires its local checkpoint and four visible CUDA
devices. See the single-device quick starts for other recipes.

The node code lives in the cache-dit source checkout under `comfyui/`; it is not included
in the cache-dit wheel. Keep the cache-dit checkout and the installed `cache_dit` package
on the same revision.

### 1. Prepare ComfyUI

If ComfyUI is already installed, skip to step 2 and activate its existing environment.

```bash
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI

# Use the Python version required by the current ComfyUI release.
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install ComfyUI's own dependencies first. For a CUDA-specific PyTorch build,
# follow ComfyUI's install instructions before running this command.
pip install -r requirements.txt
```

Do not install cache-dit into a different interpreter from the one that launches
ComfyUI; `python -c "import cache_dit"` must work inside the ComfyUI environment.

### 2. Install cache-dit and link the nodes

Use the cache-dit checkout that contains `comfyui/`:

```bash
git clone https://github.com/vipshop/cache-dit.git
cd cache-dit

# Editable install, including Ray/quantization/serve dependencies.
pip install -e ".[core]"

# Link this checkout's node directory into ComfyUI.
ln -sfn "$(pwd)/comfyui" /path/to/ComfyUI/custom_nodes/cache-dit
```

If cache-dit is already installed from PyPI, keep the source checkout only for the node
directory and make sure its revision matches the installed package:

```bash
pip install -U "cache-dit[core]"
ln -sfn /path/to/cache-dit/comfyui /path/to/ComfyUI/custom_nodes/cache-dit
```

Verify the link and imports:

```bash
ls -l /path/to/ComfyUI/custom_nodes/cache-dit
python -c "import cache_dit; print(cache_dit.__file__)"
```

Restart ComfyUI after linking. The node pack itself is source-only; it is not installed by
the cache-dit wheel.

### 3. Put the local checkpoint path in the workflow JSON

The example workflows use the local path directly in the Model node's `model` widget.
For `comfyui/examples/minimax_h3_image_quickstart.json`, replace the first item of node
`id: 1`'s `widgets_values` array:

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

JSON does not support comments, so the array positions mean:

| Index | Field | Meaning |
|---:|---|---|
| 0 | `model` | Local checkpoint directory; replace with your own absolute path. |
| 1 | `task` | `T2I`; use `AUTO` only when the checkpoint maps to one task. |
| 2 | `launch_yaml` | Full canonical launch YAML string, shown as `<launch_yaml>` here. |
| 3 | `warmup` | Number of warmup pipeline calls; `1` is recommended. |
| 4 | `warmup_num_inference_steps` | Optional shorter warmup steps; `0` keeps the model default. |
| 5 | `ray_address` | Optional existing Ray address; empty means local Ray. |
| 6 | `ray_runtime_env` | Optional Ray runtime-environment JSON; empty means none. |
| 7 | `ray_transfer_backend` | `auto` selects the default transfer factory. |
| 8 | `ray_device` | Optional. `cuda` is the default, and `npu` selects the single-device Ascend route. |

The same path can be entered in the ComfyUI Model node's `model` field. The model
directory must contain the H3-Image `modular_model_index.json`, transformer, conditioner,
VAE and scheduler assets.

### 4. Check GPUs and start

```bash
nvidia-smi
```

At least four visible CUDA devices are required for this recipe. Start ComfyUI with the
same Python environment where `cache_dit` is installed:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
python main.py --listen 127.0.0.1 --port 8199
```

Check that the custom nodes loaded:

```bash
curl -s http://127.0.0.1:8199/object_info/CacheDiTModel
curl -s http://127.0.0.1:8199/object_info/CacheDiTSample
```

Both requests should return a JSON object containing the corresponding node name.

## Quick Start: H3-Image on four GPUs

The H3-Image checkpoint is distilled to six sampling steps and six per-step output heads;
`num_inference_steps` accepts only omitted or `6`. Do **not** set `7`: the official
checkpoint rejects other step counts, and cache-dit logs a warning and ignores the value.

### 1. Start ComfyUI with four GPUs

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
python main.py --listen 127.0.0.1 --port 8199
```

Open `http://127.0.0.1:8199`.

### 2. Load the example workflow

Use **Workflows → Open** and select
[`comfyui/examples/minimax_h3_image_quickstart.json`](https://github.com/vipshop/cache-dit/blob/main/comfyui/examples/minimax_h3_image_quickstart.json),
or create the three nodes manually:

`Cache-DiT Model → Cache-DiT Sample → Save Image`

The Model node must contain:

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
compile:
  components: [transformer]
```

Model node settings:

| Field | Value |
|---|---|
| `model` | `minimax_h3_image` or the local checkpoint path |
| `task` | `T2I` |
| `warmup` | `1` |
| `warmup_num_inference_steps` | `0` |
| `ray_transfer_backend` | `auto` |

Sample node settings:

| Field | Value |
|---|---|
| `width` / `height` | `1024` / `1024` |
| `num_inference_steps` | `6` (the checkpoint's official fixed schedule; `0`/auto also resolves to 6) |
| `guidance_scale` / `true_cfg_scale` | `-1` (auto) |
| `seed` | `42` |

`bits=6` is **FP6 communication quantization**, not FP6 GEMM. GEMM quantization is
`float8_per_row` in this recipe.

### 3. Click Run

The first run loads the 66 GB transformer and the conditioner, then warms up and compiles.
On a 4× RTX PRO 5000 machine this took about 1 minute to load, 37 s to warm up, and 27 s
for the first 1024² generation. Subsequent runs reuse the resident model.

Expected runtime status:

```json
{
  "state": "READY",
  "world_size": 4,
  "cache_steps": 1
}
```

Check status from a terminal:

```bash
curl http://127.0.0.1:8199/cache-dit/status
```

## Quick Start: Qwen-Image-2.1-Turbo on one GPU

![Configured Qwen-Image-2.1-Turbo ComfyUI workflow](https://raw.githubusercontent.com/vipshop/cache-dit/main/docs/assets/comfyui_qwen_image_21_turbo_quickstart.png)

This recipe uses one GPU, transformer NVFP4, a weight-only FP8 text encoder,
transformer compile and FFPA FP8 attention. It does not enable DBCache; the point of
this example is quantization + compile + attention.

Use the example workflow
[`comfyui/examples/qwen_image_21_turbo_quickstart.json`](https://github.com/vipshop/cache-dit/blob/main/comfyui/examples/qwen_image_21_turbo_quickstart.json)
or set the Model node manually:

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

| Field | Value |
|---|---|
| `model` | `/path/to/Qwen-Image-2.1-Turbo` |
| `task` | `T2I` |
| `warmup` | `1` |
| `warmup_num_inference_steps` | `0` |
| Sample `width` / `height` | `1024` / `1024` |
| Sample `num_inference_steps` | `8` (Qwen Turbo's fixed schedule) |
| Sample `guidance_scale` / `true_cfg_scale` | `-1` / `-1` (auto) |

`attn.bits=8` resolves to the `ffpa_fp8` backend. It is not weight quantization; the
transformer uses `quant_type: nvfp4` and the text encoder uses `float8_weight_only`.

Validated single-GPU result on RTX PRO 5000:

```text
load_time_s: 31.6
warmup_time_s: 108.1
last_inference_time_s: 1.61
Quantized Linear Layers: 224 nvfp4
Quantizing text encoder text_encoder to float8_weight_only
Set attention backend to <ffpa_fp8> for module: QwenImage21Transformer2DModel
```

FFPA requires the `ffpa-attn` CUDA wheel in the ComfyUI environment. NVFP4 requires a
Blackwell/sm120 GPU.

## Quick Start: FLUX.2-klein-4B on one Ascend NPU

Use an environment with matching CANN, PyTorch and `torch_npu`. See the
[Ascend setup guide](ASCEND_NPU.md) and link the Cache-DiT nodes as above.

Start ComfyUI with its own execution on the CPU so the Cache-DiT Ray worker
can own the NPU. If the container maps the exposed device to logical index 0:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python main.py --cpu --listen 127.0.0.1 --port 8199
```

Open `comfyui/examples/flux2_klein_4b_ascend_quickstart.json` in ComfyUI and
set the Model node's `model` to your local FLUX.2-klein-4B checkpoint. The
workflow sets `ray_device=npu`, `task=T2I` and one warmup call. Use
`ASCEND_RT_VISIBLE_DEVICES` to expose the intended device and keep
`ray_transfer_backend=auto`. Click **Run** to generate a BF16 image.

For MindIE-SD dynamic INT8, install MindIE-SD in the Ray worker environment
and set the Model node's launch YAML:

```yaml
quantize:
  quant_type: w8a8_npu
```

For FLUX.2-klein-4B editing, set the Model node's task to `IE2I` and connect
an IMAGE or IMAGE batch to the Sample node's `images` input. The NPU route uses
the same single-worker, BF16 source and warmup requirements as
[Cache-DiT Serve](SERVING.md#serve-on-one-ascend-npu). To unload the resident
model, use the unload endpoint `POST /cache-dit/unload`.

## Scope of these nodes

These are **cache-dit nodes**, not ComfyUI's native model path:

- `Cache-DiT Model` loads and owns a cache-dit `ModelAdapter`; it does not produce a
  ComfyUI `MODEL`, CLIP or VAE object.
- `Cache-DiT Sample` runs cache-dit's own sampling pipeline through `RequestMapper` and
  `ModelAdapter.infer`; it is not a ComfyUI KSampler/CFGGuider.
- Model loading, text encoding, sampling, VAE decode, cache, quantization, parallelism,
  compile and offload all happen in cache-dit/Ray workers.
- Outputs are ComfyUI `IMAGE`/`VIDEO`; T2VA audio is carried by the video output.
- One model is active per ComfyUI process. Prompt/seed/size/steps changes reuse it; model
  path or optimization recipe changes rebuild it.

### Launch configuration

`launch_yaml` uses the same canonical `{xxx}-config` schema as `cache-dit-generate` and
`cache-dit-serve`. See [CLI.md](CLI.md) for the authoritative keys and examples. Supported
sections include:

```text
parallel
quant_communicate
cache
calibrator
quantize
svdq
attn
compile
sampling
offload
extra
```

Do not use the legacy `cache_config:` schema; that belongs to the Python API, not the
launch YAML.

## Supported model scope

The nodes accept any cache-dit registered model whose task is `T2I`, `IE2I`, `T2V` or
`T2VA`. At the time of writing the registry contains 121 models: 98 belong to these four
tasks and 23 are rejected (`I2V`, `FL2VA`, `REF2VA`, `S2V`, `VACE`, `ANIMATE`, `T2A`).
Other models can be tried through the `model` widget, but their cache, quantization,
parallelism and offload recipes still need model-specific tuning.

## Nodes

### Cache-DiT Model

Loads one model and keeps it resident until the recipe changes or it is explicitly unloaded.

- `model`: registered cache-dit name, local model directory, or repository id.
- `task`: `AUTO`, `T2I`, `IE2I`, `T2V`, `T2VA`.
- `ray_device`: `cuda` by default, or `npu` for single-device `T2I` or `flux2_klein_4b_edit`.
- `launch_yaml`: canonical launch YAML shared with `cache-dit-generate` / `cache-dit-serve`.
- `warmup`: warmup pipeline calls; use at least one for SVDQ few-shot.
- `warmup_num_inference_steps`: optional shorter warmup step count.
- Ray options: existing address, runtime environment JSON and transfer backend.

### Cache-DiT Sample

Runs one generation and returns `IMAGE` and/or `VIDEO`. Numeric overrides default to `auto`
(`0` for sizes/steps/frames and `-1` for guidance); leave them at auto to keep model defaults.
`seconds` and `num_frames` are mutually exclusive.

Connect the outputs to ComfyUI's native Save Image / Save Video nodes.

## Launch YAML

The YAML is the same canonical schema used by `--launch-config`, for example:

```yaml
cache:
  type: DBCache
  rdt: 0.12
calibrator:
  type: taylorseer
  order: 1
quantize:
  quant_type: float8_per_row
attn:
  type: native
compile:
  components: [transformer]
offload:
  type: layerwise
  async_transfer: true
  transfer_buckets: 4
```

Two-GPU example:

```yaml
parallel:
  ulysses: 2
quant_communicate:
  bits: 8
cache:
  type: DBCache
  rdt: 0.12
calibrator:
  type: taylorseer
  order: 1
quantize:
  quant_type: float8_per_row
compile:
  components: [transformer]
```

Do not use the legacy `cache_config:` schema here; it belongs to a different Python API.

## First-round verified model presets

This table lists the five recipes validated in the first round. It is **not** the full
supported-model list. The ComfyUI nodes accept any cache-dit registered model whose task
is `T2I`, `IE2I`, `T2V` or `T2VA`; other registered models can be tried through the `model`
widget, but their cache, quantization, parallelism and offload recipes still need tuning.
Tasks outside those four are rejected by the node.

| Model | Notes |
|---|---|
| `flux` | 28 steps, resident single GPU. |
| `flux2_klein_9b` | 4 steps; cache requires `ws=1` and a threshold sweep. |
| `qwen_image_21_turbo` | Fixed 8-step sigmas; keep Sample steps at auto. |
| `minimax_h3_image` | Fixed 6 steps; single GPU requires layerwise offload. |
| `minimax_h3` | T2VA; single GPU requires layerwise offload; distributed uses 4 GPUs. |

`minimax_h3_image` distributed example:

```yaml
parallel:
  tp: 2
  text: true
```

`minimax_h3` four-GPU example:

```yaml
parallel:
  ulysses: 2
  tp: 2
  ulysses_anything: true
  text: true
  vae: true
```

## H3 step counts

| Model | Official steps | Configurable? |
|---|---:|---|
| MiniMax-H3-Image | **6** | No. Omit steps or use 6; other values are rejected/ignored. |
| MiniMax-H3 T2VA | 50 in the cache-dit entry | Yes, via Sample `num_inference_steps`; 7 is not an official or validated work point. |

H3-Image uses a fixed sigma grid and one output head per step. A 7-step run would need a
different schedule and a matching set of heads; it is not a runtime parameter.

## Runtime behavior

- One active model per ComfyUI process, matching `cache-dit-serve`.
- Prompt, seed and size changes do not reload the model.
- `num_inference_steps` is part of the cache recipe: for models without a fixed schedule,
  changing it rebuilds the runtime; fixed-step models reject non-native values.
- Model path or optimization recipe changes close and rebuild the runtime.
- Replacing the Model with a different model invalidates old Sample handles; reconnect the
  Sample node. The runtime raises an explicit error instead of silently switching models.
- The model's first output is cached by the Model node, so repeated queues reuse the resident
  runtime until the load key changes.
- `release_after_run` is intentionally absent: one Model may feed several Sample nodes.

## Status and unload

When ComfyUI's `PromptServer` is available:

```bash
curl http://127.0.0.1:8199/cache-dit/status
curl -X POST http://127.0.0.1:8199/cache-dit/unload \
  -H 'Content-Type: application/json' -d '{}'
```

The runtime is also closed during ComfyUI shutdown.

## Limitations

- No native ComfyUI `MODEL`, KSampler, CLIP, VAE or LoRA nodes.
- One active model; no multi-model routing or multi-node Ray.
- No per-request cache/quantization/parallelism changes.
- No immediate cancellation of an in-flight Ray call.
- Cache statistics live in Ray workers; the Sample UI returns the aggregated counters when
  the worker stats endpoint is available.
- External attention backends require their own packages; native attention works with core.

## Notes

- Use 1024² for H3-Image. A 256² request goes through the model's 4 MP minimum-area path and
  can produce tiled/corrupted output.
- Four GPUs do not need layerwise offload. For single-GPU H3-Image or H3, use
  `offload.type: layerwise`; `adaln_online` and `adaln_host` can still OOM on the conditioner.
- One Model node can feed multiple Sample nodes; the runtime stays resident until the
  model/recipe changes or `/cache-dit/unload` is called.
