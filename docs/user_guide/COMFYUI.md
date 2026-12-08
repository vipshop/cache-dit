# ComfyUI Quick Start

This guide runs `MiniMax-H3-Image` through the ComfyUI nodes on four GPUs with
`TP2 + Ulysses2`, UAA, text-encoder parallelism and FP6 communication quantization.

The workflow is image generation at the checkpoint's fixed **6-step** schedule. The
H3-Image checkpoint is distilled to six sampling steps and six per-step output heads;
`num_inference_steps` accepts only omitted or `6`. Do **not** set `7`: the official
checkpoint rejects other step counts, and cache-dit logs a warning and ignores the value.

![Configured H3-Image ComfyUI workflow](../assets/comfyui_h3_image_quickstart.png)

## Prerequisites

- ComfyUI with `cache-dit/comfyui` linked under `custom_nodes`.
- Four visible CUDA devices.
- Local `MiniMax-H3-Image` weights. The example workflow uses the registered name
  `minimax_h3_image`; set `MINIMAX_H3_IMAGE_DIR` to the local checkpoint directory, or put
  the local path directly in the `model` widget.
- `cache-dit[core]` and its runtime dependencies installed in the ComfyUI Python environment.

## Three steps

### 1. Start ComfyUI with four GPUs

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
MINIMAX_H3_IMAGE_DIR=/path/to/MiniMax-H3-Image \
python main.py --listen 127.0.0.1 --port 8199
```

Open `http://127.0.0.1:8199`.

### 2. Load the example workflow

Use **Workflows → Open** and select
[`comfyui/examples/minimax_h3_image_quickstart.json`](../../comfyui/examples/minimax_h3_image_quickstart.json),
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
On a 4× RTX PRO 5000 machine this took about 1 minute to load and 1 minute to warm up; the
first 1024² generation took about 67 s. Subsequent runs reuse the resident model.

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

## H3-Image step count

| Model | Official steps | Configurable? |
|---|---:|---|
| MiniMax-H3-Image | **6** | No. Omit steps or use 6; other values are rejected/ignored. |
| MiniMax-H3 T2VA | 50 in the cache-dit entry | Yes, via Sample `num_inference_steps`; 7 is not an official or validated work point. |

H3-Image uses a fixed sigma grid and one output head per step. A 7-step run would need a
different schedule and a matching set of heads; it is not a runtime parameter.

## Notes

- Use 1024². A 256² H3-Image request goes through the model's 4 MP minimum-area path and can
  produce tiled/corrupted output.
- Four GPUs do not need layerwise offload. For single-GPU H3-Image use `offload.type:
  layerwise`; `adaln_online` and `adaln_host` can still OOM on the 63 GB conditioner.
- One Model node can feed multiple Sample nodes; the runtime stays resident until the
  model/recipe changes or `/cache-dit/unload` is called.
