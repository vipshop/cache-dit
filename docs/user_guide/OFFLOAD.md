# Layerwise Offload

## Overview

![alt text](../assets/layerwise.png)

Cache-DiT's layerwise offload is designed around a <span style="color:green;">bucket-style execution pattern</span> instead of a strictly one-layer-in, one-layer-out schedule. The selected modules are divided into small contiguous buckets. While the current bucket is executing on CUDA, runtime can already prefetch the next bucket and keep a few strategically chosen buckets persistent on device. This turns the weight movement path into a short pipeline: one copy issue can be hidden behind multiple compute steps, rather than forcing each layer to wait for its own isolated host-to-device transfer.

|FLUX.1-dev, L20, w/o offload| sequential offload (diffusers) | cpu offload (diffusers) | layerwise (cache-dit) |
|:---:|:---:|:---:|:---:|
|~38GiB|~1GiB|~25GiB|~1GiB|
|**23.4s**|335s|56s|49s|
|+ transfer buckets(1) | + persistent buckets(4)|+ transfer buckets(4) + persistent buckets(8)| + transfer buckets(4) + persistent buckets(32) + bins(4) + prefetch limit| 
|~4GiB|~8GiB|~14GiB|~16GiB|
|41s|33s|<span style="color:green;">26s</span>|<span style="color:green;">24.6s</span>|

The main benefit of this bucket-style design is better overlap between communication and compute. Compared with naive sequential offload, it gives runtime a wider window to overlap CPU<->GPU weight transfers with the execution of nearby layers, so the GPU spends less time idling on transfer boundaries. In practice, `transfer_buckets`, `persistent_buckets`, `persistent_bins`, and optional `prefetch_limit` let you trade a moderate amount of extra residency for noticeably better overlap, which is why bucket-style layerwise offload usually reaches a much better latency/memory balance than pure per-layer offload.

## Basic Usage

Cache-DiT provides a generic layerwise offload utility for `nn.Module` components. It keeps the selected submodules on the `offload_device` between forwards, moves them to the `onload_device` just before execution, and then offloads them again after the layer finishes.

This is useful when a model or component does not fit comfortably in GPU memory, but you still want to run the forward pass on CUDA one layer at a time. The public APIs are:   

- <span style="color:#c77dff;">layerwise_offload(...)</span>: generic onload/offload wrapper;   
- <span style="color:#c77dff;">layerwise_cpu_offload(...)</span>: convenience wrapper for CPU offload;  
- <span style="color:#c77dff;">remove_layerwise_offload(...)</span>: remove all registered layerwise offload hooks from a root module.

By default, <span style="color:#c77dff;">layerwise_cpu_offload</span> selects leaf modules under the root module. You can narrow the scope with <span style="color:#c77dff;">module_names=[...]</span> or <span style="color:#c77dff;">module_filter=...</span> when you only want to offload part of the
module tree.

```python
import cache_dit

cache_dit.layerwise_offload(
  model_or_pipeline, 
  onload_device="cuda", 
  offload_device="cpu",
)
```

## Pipeline Component

In practice, you will usually apply layerwise offload to a large component such as a transformer module instead of the whole pipeline object. If you only want to offload specific submodules, pass explicit names:

```python
import cache_dit

handle = cache_dit.layerwise_offload(
  pipe.transformer,
  onload_device="cuda",
  offload_device="cpu",
  module_names=["transformer_blocks.0", "transformer_blocks.1"],
)
```

## Overlap with Prefetch

For CUDA onload plus CPU offload, you can enable asynchronous state transfers:

```python
import cache_dit

handle = cache_dit.layerwise_offload(
  pipe.transformer,
  onload_device="cuda",
  offload_device="cpu",
  async_transfer=True,
  transfer_buckets=2,
  persistent_buckets=32,
  persistent_bins=4,
  prefetch_limit=True,
  max_copy_streams=4,
  max_inflight_prefetch_bytes="4gib",
)
# when you want to remove the offload hooks.
handle.remove()
```

<span style="color:green;">transfer_buckets</span>: Base async prefetch depth hint used to size copy-lane concurrency. By default, cache-dit no longer applies an implicit future-target count limit from this value.

<span style="color:green;">prefetch_limit</span>: Optional conservative future-prefetch target-count limit. When enabled, runtime caps pending/ready future targets to `min(4 * transfer_buckets, 8)`. Leave it disabled if you want the aggressive prefetch behavior and only rely on explicit byte-budget limits.

<span style="color:green;">max_copy_streams</span>: Maximum number of async CUDA copy streams used by layerwise offload. This caps copy-lane concurrency without changing the logical lookahead depth implied by `transfer_buckets`. When omitted, runtime derives it from `transfer_buckets` and still applies its internal safety cap.

<span style="color:green;">max_inflight_prefetch_bytes</span>: Maximum total CUDA residency budget, in bytes, that async future-target prefetch may consume at once. This caps the combined footprint of both pending transfers and ready-but-not-yet-consumed prefetched targets, even when the effective prefetch window requests a deeper lookahead. When omitted, runtime does not apply an implicit byte-budget cap. The Python API still takes raw bytes. The CLI accepts raw bytes or size suffixes such as `512MiB`, `4GiB`, `8GiB`, and `16GiB`.

<span style="color:green;">persistent_buckets</span>: How many selected targets should stay resident on the onload device for the full handle lifetime instead of participating in per-forward onload/offload. These targets are materialized onto the onload device during handle creation, before the first forward starts.

<span style="color:green;">persistent_bins</span>: How many evenly distributed bins should be used when placing the `persistent_buckets` budget across the target list. A value of 1 keeps the original prefix behavior. Larger values spread persistent targets across multiple uniformly spaced ranges, which can improve overlap in deeper models without concentrating the full persistent budget only at the beginning.

Concrete example: if the selected target list has 32 targets, `persistent_buckets=16`, and `persistent_bins=4`, runtime keeps four evenly spaced persistent ranges resident on CUDA: `[t0, ..., t3]`, `[t8, ..., t11]`, `[t16, ..., t19]`, and `[t24, ..., t27]`.


Notes: <span style="color:#c77dff;">async_transfer=True</span> requires a CUDA-like (CUDA or MUSA) onload device and CPU offload. <span style="color:#c77dff;">transfer_buckets</span> mainly controls copy-lane sizing, while <span style="color:#c77dff;">prefetch_limit</span> optionally enables the conservative future-target count cap <span style="color:#c77dff;">min(4 * transfer_buckets, 8)</span>. <span style="color:#c77dff;">max_copy_streams</span> limits copy-lane concurrency and <span style="color:#c77dff;">max_inflight_prefetch_bytes</span> limits how much future-target weight state may already be resident on GPU across both pending and ready prefetched targets, but only when you set it explicitly. If you leave <span style="color:#c77dff;">prefetch_limit</span> disabled and do not set a byte budget, runtime may aggressively prefetch many future targets, which can improve overlap but also increase peak/reserved CUDA memory. Prefer starting with <span style="color:#c77dff;">transfer_buckets=1</span> or <span style="color:#c77dff;">2</span>, keeping <span style="color:#c77dff;">max_copy_streams</span> modest, and only adding <span style="color:#c77dff;">prefetch_limit</span> or <span style="color:#c77dff;">max_inflight_prefetch_bytes</span> when you specifically need to rein in memory pressure.

### Quantized layers and offload

Inference-only quantized weights (for example SVDQ `qweight`/`wscales`/`proj_down`/`proj_up`, native FP8/NVFP4 `qweight`/`wscales`, FP6 and MXFP4 packed buffers) are immutable buffers, so layerwise offload mirrors them host-side and never copies them back from GPU after a forward: only H2D onload happens, and onload uses non-blocking copies with one stream synchronization per target (skipped while a CUDA graph is being captured). Quantized modules must be installed in eval mode for the frozen-parameter writeback skip to apply; `cache_dit.quantize(...)` leaves the quantized module in eval mode for you. Install layerwise offload after quantization (and after SVDQ `few_shot` materialization) so the mirror captures the final weights, and do not move the module with `.to()`/`.cuda()` afterwards.

## Cache V2 and Offload

Cache v2 composes with layerwise offload, diffusers/accelerate `cpu_offload`, `sequential_cpu_offload` and per-module accelerate offload hooks:

- **Enable cache first, then attach offload** (`enable_cache(...)` before `layerwise_cpu_offload` / `pipe.enable_model_cpu_offload()` / `cpu_offload(...)`). This preserves the stock forward's positional parameter contract. V2 installs its block dispatchers lazily on the first transformer forward when offload hooks are present; auto probes automatically switch to real tensors when offload hooks are attached.
- **Cache hits reduce weight movement as well as compute.** V2 skips Mn blocks by not calling their module forwards, so onload pre-hooks of skipped blocks never fire on a hit pass. Only the `Fn` prefix blocks, `Bn` suffix blocks, non-skipped top-level modules and any prefetched-but-not-yet-skipped async buckets are moved to the device on a hit pass. No special offload state machine is required.
- **Parallelism limits are unchanged.** TP sequence-parallel (`tp_sequence_parallel=True`) rejects `layerwise`, `sequential_cpu_offload` and `svdq` offload; `tp_overlap=True` rejects `cpu_offload`, `sequential_cpu_offload`, `layerwise` and `svdq` (`cpu_offload` is not rejected by `tp_sequence_parallel` alone). TP × offload × cache v2 combinations are not claimed as verified on real hardware here.

Mechanism microbenchmark on one NVIDIA RTX PRO 5000 (72 GB): FLUX.1-dev, `bf16`, captured real transformer inputs at 1024² repeated for 28 passes, v2 `Fn_compute_blocks=2, Bn_compute_blocks=0`, comparing `mc=0` (every pass computes all blocks) against `rdt=1e9, ws=1` (27 of 28 passes hit and skip the Mn region). This isolates weight-movement behavior and is not an end-to-end image-quality setting:

| Offload mode | `mc=0` wall | `rdt=1e9` wall | Speedup vs `mc=0` | Total H2D onload | Mean H2D per compute pass / hit pass |
|---|---:|---:|---:|---:|---:|
| `layerwise_cpu_offload` (`async_transfer=False`) | 25.75 s | 2.18 s | 11.8× | 666.5 → 64.0 GB | 23.80 GB / 1.49 GB |
| `layerwise_cpu_offload` (`async_transfer=True`, `transfer_buckets=1`) | 16.33 s | 1.90 s | 8.6× | 666.5 → 86.3 GB | 23.80 GB / 2.31 GB (incl. async over-prefetch) |
| Per-block accelerate `attach_align_device_hook(offload=True)` | 58.16 s | 4.97 s | 11.7× | 662.9 → 60.4 GB | 23.68 GB / 1.36 GB |
| `accelerate.cpu_offload` | 52.23 s | 4.78 s | 10.9× | 666.5 → 64.0 GB | 23.80 GB / 1.49 GB |

For natural-threshold end-to-end pipeline results (`rdt=0.12` etc., with PSNR/SSIM against stock), see the offload table in [CACHE_API_V2.md](./CACHE_API_V2.md#offload-and-adaln-modes). `mc=0` is verified bit-exact against uncached stock execution for v2 with layerwise and accelerate `cpu_offload`.

## Torch Compile 

Layerwise offload is compatible with torch compile. Just apply the layerwise offload wrapper before compiling the model or pipeline. The offload hooks will be preserved and work as expected after compilation.

```python
import torch
import cache_dit

cache_dit.layerwise_offload(
  pipe.transformer,
  onload_device="cuda",
  offload_device="cpu",
  async_transfer=True,
  transfer_buckets=2,
  persistent_buckets=32,
  persistent_bins=4,
  prefetch_limit=True,
  max_copy_streams=4,
  max_inflight_prefetch_bytes="4gib",
)

pipe.transformer = torch.compile(pipe.transformer)
```

## Quick CLI Usage

Quick start with Cache-DiT's generate CLI for layerwise offload:

```bash
python3 -m cache_dit.generate flux \
  --offload-config 'layerwise,async_transfer=true,transfer_buckets=4,persistent_buckets=32,persistent_bins=4,prefetch_limit=true,max_inflight_prefetch_bytes=8gib,text=true,text_transfer_buckets=1,text_persistent_buckets=4,text_persistent_bins=1,text_max_inflight_prefetch_bytes=2gib' \
  --compile-config 'transformer'
```

This will enable cache-dit's layerwise CPU offload for `nn.Module` components or pipeline. The text encoder is configured with a more conservative offload strategy since it is usually less expensive to offload and reload its weights on demand (only call once per denoising loop), while the transformer (call multiple times per denoising loop) module is configured with a more aggressive strategy that keeps more buckets resident and also allows a deeper async prefetch window. Adjust the offload parameters as needed to find the best latency/memory balance for your specific model and hardware.

## AdaLN Host Residency

`--offload-config adaln_host` is a narrower mode for models whose transformer spends a large share of
its weights on per-block AdaLN modulation tables. MiniMax-H3 is the motivating case: 50 blocks of
`Linear(2688, 6 * 5376 * 3)` are 24.2 GiB of its 62 GiB transformer. Streaming the whole transformer
per step (as `--offload-config layerwise` does) therefore copies all 62 GiB host-to-device on every step.

Instead, the transformer moves to the device once, only the AdaLN tables are streamed from a pinned
host mirror (or precomputed on device under `--offload-config adaln_online`), and an unparallelized
text encoder keeps the full layerwise path:

```bash
python3 -m cache_dit.generate minimax_h3 \
  --offload-config adaln_host \
  --sampling-config 'steps=50,height=448,width=768'
```

The transformer stays resident minus its AdaLN tables (~38 GiB for MiniMax-H3), so the per-step
host-to-device traffic drops by that share. Under `--parallel-config tp=2` the tables are already
sharded across the ranks, so `adaln_host` keeps them resident while `adaln_online` parks them on the
host (and skips loading `adaln_proj` up front when quantized). When `--parallel-config text=true` is
also enabled, the parallelized text encoder stays resident by default to avoid H2D latency on
high-VRAM GPUs; pass `--offload-config 'adaln_online,text=true,prefetch_limit=true'` (or
`'adaln_host,text=true,prefetch_limit=true'`) to stream its TP weights asynchronously
through pinned CPU mirrors with bounded lookahead VRAM.
`--compile-config 'transformer'` composes with both `--offload-config adaln_host` and `adaln_online`.
Under `adaln_online`, precomputed plans live in fixed-address GPU banks indexed on device with zero
graph breaks and zero per-step D2H, so `--compile-config 'transformer,full_graph=true'` and
`'transformer,cuda_graph=true'` compose across single-GPU, quantized, and TP runs.
Under `adaln_host`, the per-block host-to-device copy runs under `torch.compiler.disable`, so each
block compiles around that graph break (measured 1.10–1.13× instead of the 1.18–1.59× a resident
transformer gets), and `'transformer,full_graph=true'` / `'transformer,cuda_graph=true'` are
rejected unless the transformer stays resident (`--quantize-config` or `--parallel-config tp=N`).
`--offload-config device_map` is rejected outright.

An unparallelized vision-language conditioner is streamed with one exception: the vision tower stays
on the device whenever the workflow conditions on frames or videos (`fl2va`, `ref2va`), and it is
streamed as usual for text-only workflows. A streamed tower breaks because its forward reads `self.pos_embed.weight.
device` from a plain method to place its interpolation constants, so those constants end up on the
offload device and the first `hidden_states + pos_embeds` fails with a device mismatch.
