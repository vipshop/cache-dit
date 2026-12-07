# Cache-DiT for ComfyUI

ComfyUI nodes that run generation through cache-dit instead of ComfyUI's native sampler.
The nodes own model loading, sampling and VAE/TE execution; cache-dit applies cache,
quantization, parallelism, compile and offload inside its Ray workers.

## Install

Use the same Python environment that runs ComfyUI and install cache-dit with its runtime
dependencies:

```bash
pip install -U "cache-dit[core]"
ln -s "${CACHE_DIT_ROOT}/comfyui" "${COMFYUI_ROOT}/custom_nodes/cache-dit"
```

Restart ComfyUI after linking. The node pack itself is source-only; it is not installed by
the cache-dit wheel.

## Nodes

### Cache-DiT Model

Loads one model and keeps it resident until the recipe changes or it is explicitly unloaded.

- `model`: registered cache-dit name, local model directory, or repository id.
- `task`: `AUTO`, `T2I`, `IE2I`, `T2V`, `T2VA`.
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

## First-round model presets

| Model | Notes |
|---|---|
| `flux` | 28 steps, resident single GPU. |
| `flux2_klein_9b` | 4 steps; cache requires `ws=1` and a threshold sweep. |
| `qwen_image_21_turbo` | Fixed 8-step sigmas; keep Sample steps at auto. |
| `minimax_h3_image` | Fixed 6 steps; single GPU needs `offload: {type: adaln_online}`. |
| `minimax_h3` | T2VA; single GPU needs `offload: {type: adaln_host}`; distributed uses 4 GPUs. |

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

## Runtime behavior

- One active model per ComfyUI process, matching `cache-dit-serve`.
- Prompt, seed, size and sampling changes do not reload the model.
- Model path or optimization recipe changes close and rebuild the runtime.
- The model's first output is cached by the Model node, so repeated queues reuse the resident
  runtime until the load key changes.
- `release_after_run` is intentionally absent: one Model may feed several Sample nodes.

## Status and unload

When ComfyUI's `PromptServer` is available:

```bash
curl http://127.0.0.1:8188/cache-dit/status
curl -X POST http://127.0.0.1:8188/cache-dit/unload -H 'Content-Type: application/json' -d '{}'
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
