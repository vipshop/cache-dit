# Ray Wrapper

<div id="ray-wrapper"></div>

The Ray Wrapper lets Cache-DiT create and manage the distributed worker processes for you. After enabling it, user code can still look like normal single-process Diffusers code: load a pipeline, call <span style="color:#c77dff;">cache_dit.enable_cache(...)</span> with <span style="color:#c77dff;">use_ray=True</span>, then call the pipeline as usual.

![alt text](../assets/ray_wrapper.png)

This means you do not need to write manual distributed inference code. In the common case, you do not need `torchrun`, `dist.init_process_group`, rank/world-size branching, per-rank device placement, or explicit model sharding code. Cache-DiT starts Ray actors, places workers on GPUs, initializes the worker process group, transfers the model snapshot, applies Cache-DiT parallelism, and proxies calls back through the original pipeline object. 

|Baseline|Ray Wrapper with TP=2 + Compile|
|:---:|:---:|
|47.41s|24.57s|
|![](../assets/ray_baseline.png)|![](../assets/ray_tp2.png)|

## Installation

```bash
# Recommended: torch>=2.10, diffusers>=0.38.0, CUDA>=12.9
# Option 1: Install the latest stable release from PyPI (>= 1.3.6)
pip install -U "cache-dit[ray,parallelism]" -i https://pypi.org/simple
# Option 2: Install the latest develop version from GitHub
pip install git+https://github.com/vipshop/cache-dit.git
```
Please refer to the [Installation](./INSTALL.md) docs for more details and installation options.

## Pipeline Wrapper

We **recommend** the pipeline-level wrapper for the widest support of Cache-DiT features (cache, quantization, parallelism) and the simplest user experience. With it, Ray handles the entire pipeline execution, including text encoders, VAE, scheduler, and all other components.

```python
import cache_dit
from diffusers import Flux2KleinPipeline
from cache_dit import ParallelismConfig

# Just let it load on CPU; Cache-DiT will handle GPU 
# transfer inside the Ray workers.
pipe = Flux2KleinPipeline.from_pretrained(
  "/path/to/FLUX.2-klein-base-9B",
  torch_dtype=torch.bfloat16,
) 

# NOTE: Will auto transfer to cuda inside by ray wrapper for 
# pipeline-level parallelism, so we keep the original pipeline 
# on CPU to avoid redundant GPU memory usage.
cache_dit.enable_cache(
  pipe,
  parallelism_config=ParallelismConfig(
    tp_size=2,
    use_ray=True,
  ),
)

# Call the pipeline as usual; No code changes are needed for
# Ray parallelism to work.
image = pipe(
  prompt="A cat holding a sign that says hello world",
  height=1024,
  width=1024,
  num_inference_steps=28,
).images[0]

image.save("ray_wrapper.png")
```

The code above is still a normal single-process script. Run it with `python your_script.py`; Cache-DiT and Ray handle the distributed execution internally.

## Transformer Wrapper

You can also wrap only the transformer module. This is useful when you want the text encoders, VAE, scheduler, and other pipeline components to stay in the main process while only the transformer is executed by Ray workers.

The transformer-level wrapper is more generic but may **slightly slower** than the pipeline-level wrapper due to more frequent **main-process <-> worker communication during denoising**. It also does not support some Cache-DiT features such as cache hooks and quantization, which are applied inside the Ray workers and thus only work with the pipeline-level wrapper.

```python
cache_dit.enable_cache(
  pipe.transformer,
  parallelism_config=ParallelismConfig(
    ulysses_size=2,
    use_ray=True,
  ),
)

# NOTE: Only the transformer is parallelized and transferred to GPU, 
# so we need to move the pipeline to GPU as well for the forward pass.
pipe.to("cuda")
image = pipe(prompt="A cat holding a sign that says hello world").images[0]
image.save("ray_transformer_wrapper.png")
```

When the transformer-level wrapper is enabled, Cache-DiT patches the Ray-owned transformer so `pipe.to("cuda")` does not move the main-process transformer copy back onto the GPU. The executable transformer copies live inside the Ray workers.

## Ray Transfer Fn

When `ray_transfer_fn` is set in `ParallelismConfig`, Cache-DiT **bypasses all serialization** (`save_pretrained`, object store, file snapshots). Instead, each Ray worker calls the user-provided function to create its own pipeline copy. This addresses two problems with the default transfer path:

- **Startup time**: serializing and deserializing large models is slow. Workers loading independently in parallel is often much faster.
- **Custom modules**: user-defined components (e.g., a custom `libs/flux` module) may not survive diffusers' `from_pretrained` class resolution. With `ray_transfer_fn`, the user controls the entire loading process.

`ray_transfer_fn` is only supported at the **pipeline level**. When set, `ray_transfer_backend` is silently ignored. For example:

```python
import cache_dit
from cache_dit import ParallelismConfig
from diffusers import Flux2KleinPipeline

def make_init_fn():
  """Defined at module level so Ray cloudpickle can serialize it."""
  def _init_fn():
    return Flux2KleinPipeline.from_pretrained(
      "/path/to/FLUX.2-klein-base-9B", torch_dtype=torch.bfloat16,
    ).to("cuda")
  return _init_fn

config = ParallelismConfig(
  tp_size=2,
  use_ray=True,
  ray_transfer_fn=make_init_fn(),
)

# No need to pass a pipeline object; pipe_or_adapter defaults to None.
pipe = cache_dit.enable_cache(parallelism_config=config)

image = pipe(
  prompt="A cat holding a sign that says hello world",
  height=1024, width=1024, num_inference_steps=28,
).images[0]
image.save("output.png")
```

Key points:

- `ray_transfer_fn` must be **serializable by cloudpickle**. Define it at module level (not inside `main()`) and avoid capturing large objects in closures.
- When `pipe_or_adapter` is omitted (or `None`), `enable_cache` returns a **callable `RayPipelineEngine`**. Call it directly — no monkey-patched pipeline needed.
- Cache hooks, parallelism, and quantization are still applied inside the workers after the function returns.
- By default the worker moves each module component in the returned pipeline to its device. Set
  `ray_preserve_factory_offload=True` in `ParallelismConfig` to skip this initial `.to()` for
  components with a Cache-DiT layerwise offload handle on their root. Before returning the pipeline,
  the factory must place all remaining parameters and buffers of those components on the worker's
  execution device. For partial text encoder offload, the factory can move the encoder to the
  worker's GPU first, then call `layerwise_cpu_offload` on its root with `module_names` to eagerly
  offload the selected layers to CPU. The worker moves the other module components as usual.

## How to use LoRAs 

For the best performance and full parallelism features support, we recommend fusing LoRAs into the base model before enabling the Ray wrapper. With unfused LoRAs, the Ray wrapper can still be enabled but only works with CP (Ulysses and Ring), not TP.

```python
# First: fuse the LoRA into the base model. 
pipe.fuse_lora()
# Then: enable the Ray wrapper with TP=2.
cache_dit.enable_cache(
  pipe,
  parallelism_config=ParallelismConfig(
    tp_size=2,
    use_ray=True,
  ),
)
```

## Distributed Inference

Set the normal Cache-DiT parallelism fields and add <span style="color:#c77dff;">use_ray=True</span>. Please note that Tensor Parallelism (TP) will not work with unfused LoRAs due to the way TP shards the model, so we recommend fusing LoRAs into the base model before enabling the Ray wrapper for full parallelism features support. With unfused LoRAs, the Ray wrapper can still be enabled but only works with CP (Ulysses and Ring), not TP.

```python
ParallelismConfig(tp_size=2, use_ray=True)
ParallelismConfig(ulysses_size=2, use_ray=True)
ParallelismConfig(ring_size=2, use_ray=True)
```

## Torch Compile

Ray workers can compile the transformer after loading and applying Cache-DiT parallelism:

```python
cache_dit.enable_cache(
  pipe,
  parallelism_config=ParallelismConfig(
    tp_size=2,
    use_ray=True,
    ray_use_compile=True,
  ),
)
```

If the transformer provides `compile_repeated_blocks()`, Cache-DiT calls that method first. Otherwise it falls back to `transformer.compile()` when available.

## Cache and Quantization

When <span style="color:#c77dff;">use_ray=True</span>, cache hooks and quantization are applied inside the Ray workers after the model snapshot is loaded. This preserves the same user-facing `enable_cache` API while avoiding main-process hooks or quantized modules being lost during model transfer.

```python
from cache_dit import DBCacheConfig
from cache_dit import ParallelismConfig
from cache_dit import QuantizeConfig

cache_dit.enable_cache(
  pipe,
  cache_config=DBCacheConfig(...),
  parallelism_config=ParallelismConfig(
    tp_size=2,
    use_ray=True,
  ),
  quantize_config=QuantizeConfig(...),
)
```

Quantization notes on the Ray path:

- Before actors start, `quantize_config` is preflight-checked with `cloudpickle` (ahead of
  `copy.deepcopy`); non-serializable `calibrate_fn` / `filter_fn` closures (for example ones
  capturing locks, open file handles, or CUDA streams) fail fast with `ValueError` instead of
  failing deep inside actor launch.
- `calibrate_fn` runs **symmetrically on every Ray worker/rank** (a warning is logged when it is
  set). Its return value is ignored — activation statistics are collected by forward hooks during
  `calibrate_fn`'s forward passes. Do not restrict calibration forwards to rank 0, because TP/CP
  collectives would deadlock. SVDQ PTQ checkpoint/snapshot writes are performed only by global
  rank 0 after collectives complete.
- `QuantizeObserver.dump()` also avoids multi-rank overwrite races: when distributed world size
  is greater than 1 it writes `<stem>.rank{rank}<suffix>` per global rank via an atomic temp file
  and `os.replace`, and returns the actual written path.

## Ray Runtime Env

When your application code (custom pipeline classes, helper modules) lives in a directory that is **not** part of the default Python path, Ray workers cannot import those modules.  This causes ``ModuleNotFoundError`` during worker-side model loading or pickle deserialization.

Cache-DiT exposes `ParallelismConfig.ray_runtime_env` to pass a Ray `runtime_env` dictionary to `ray.init()`.  The most common and **lightweight** pattern is to use `env_vars` to set `PYTHONPATH`:

```python
import os

cache_dit.enable_cache(
  pipe,
  parallelism_config=ParallelismConfig(
    ulysses_size=2,
    use_ray=True,
    ray_runtime_env={
      # Single or multiple paths can be added, separated by ":" or " "
      "env_vars": {
        "PYTHONPATH": f"/path/to/your/app/src:{os.environ.get('PYTHONPATH', '')}",
        # "PYTHONPATH": "xxx/path1:xxx/path2:xxx/path3",
      }
    },
  ),
)
```

### What is PYTHONPATH?

`PYTHONPATH` is a Python environment variable that specifies additional directories where Python searches for modules.  When Python starts, it appends each `:`-separated path in `PYTHONPATH` to `sys.path`, before the standard-library and site-packages entries.  Multiple paths are supported:

```python
"PYTHONPATH": f"/app/src:/app/libs:/shared/utils:{os.environ.get('PYTHONPATH', '')}"
```

Ray workers receive `env_vars` entries as process environment variables — **nothing is packaged, zipped, or uploaded**.  Workers resolve `import your_module` directly from the filesystem path. `env_vars` vs `working_dir` / `py_modules` listed as below:

| field | behavior | large files (>2 GB) |
|-------|----------|---------------------|
| `env_vars.PYTHONPATH` | sets an environment variable; **zero packaging** | works |
| `working_dir` | zips the entire directory, uploads to workers | **fails** — Ray packaging times out or errors |
| `py_modules` | packages the module tree, uploads to workers | **fails** — same packaging issue |

> **Rule of thumb:** when your module tree contains model weights (e.g. a 54 GB
> `FLUX.1-dev` checkpoint), always use `env_vars.PYTHONPATH`. The files must be
> accessible from every worker node via a shared filesystem (NFS, Lustre, or
> — on a single-node cluster — the local disk).

### Pre-initialized Ray

If you already called `ray.init()` before `cache_dit.enable_cache()`, Cache-DiT will **not** re-initialize Ray and therefore cannot inject the `runtime_env` from `ParallelismConfig`.  In that case, configure `runtime_env` in your own `ray.init()` call:

```python
ray.init(runtime_env={"env_vars": {"PYTHONPATH": "/path/to/your/app/src"}})
cache_dit.enable_cache(
    pipe,
    parallelism_config=ParallelismConfig(ulysses_size=2, use_ray=True),
)
```

Cache-DiT emits a warning when it detects this situation and the pipeline class is from a user-application module.

## Quick Start

A complete runnable example is available at `examples/ray/ray_wrapper_example.py`. For example:

```bash
# The example is located at cache-dit/examples/ray/ray_wrapper_example.py
git clone https://github.com/vipshop/cache-dit.git && cd cache-dit

# Baseline
python3 examples/ray/ray_wrapper_example.py \
  --model-path $FLUX_2_KLEIN_BASE_9B_DIR \
  --save-path ./tmp/baseline.png

# Ray wrapper with TP=2 and compile enabled
python3 examples/ray/ray_wrapper_example.py \
  --model-path $FLUX_2_KLEIN_BASE_9B_DIR \
  --tp 2 \
  --compile-config 'transformer' \
  --save-path ./tmp/ray.png
```

## Cache mode and cache counters

`mode` (`v1`/`stacks` or `v2`/`block`) is set on `DBCacheConfig` (or `--cache-config 'mode=v2'`), while `auto` and its options (`min_stack_blocks`, `stacks_policy`, `include_blocks_names`, `exclude_blocks_names`, `probe_fake`) are keyword arguments to `enable_cache`. Both reach Ray workers: `enable_cache(..., parallelism_config=ParallelismConfig(use_ray=True, ...))` propagates them to worker-side cache setup, and the CLI's `_maybe_apply_ray_optimization` builds `DBCacheConfig` and forwards `mode` (`mode=getattr(args, "cache_mode", None)`, where `args.cache_mode` holds `mode=v2` parsed from `--cache-params`/`--cache-config`) as an `enable_cache(mode=...)` keyword argument, along with `args.auto`, `args.probe_fake`, `args.stacks_policy`, `args.min_stack_blocks`, `args.include_blocks_names` and `args.exclude_blocks_names` into that `enable_cache` call.

Inspecting counters from the driver:

- `RayParallelEngine.cache_stats(logging=False)` and `RayPipelineEngine.cache_stats(logging=False)` both return `list[dict]` with one serializable dictionary per worker rank (ordered by rank in `self._actors`). Both issue `actor.cache_stats.remote(logging)` RPCs to every actor in `self._actors`.
- Bare-transformer actors (`DiTTransformerWorker`) implement `cache_stats(logging=False)` returning `accumulated_cached_steps`, `accumulated_executed_steps`, `accumulated_transformer_executed_steps`, `cfg_accumulated_cached_steps`, per-request `cached_steps`/`cfg_cached_steps` (from `summary()`, when available) and `v2_contexts` when cache v2 is installed (per coordinator: `transformer`, `blocks_name`, `context`, `dispatch_blocks_total`, `compute_blocks_total`, `decisions_total`, `cached_steps_total`, `forced_compute_passes_total`, `cached_step_indices`, `cfg_cached_step_indices`). Before the transformer is loaded, `cache_stats` returns `{}`. Pipeline actors (`DiTPipelineWorker`) return the same `v2_contexts` entries alongside their pipeline context counters. `logging=True` is forwarded to the worker's summary logging helper.
- On non-CFG-parallel runs (`parallelism_config.cfg_enabled()` false, or `cfg_size != 2`), when at least two actors return non-empty stats, calling `cache_stats()` on either engine compares `accumulated_cached_steps` and (for v2) the sorted `(blocks_name, cached_steps_total)` totals across ranks and logs a single `WARNING` if they diverge. It warns at most once per engine instance. Per-request `cached_steps` lists are intentionally not compared because `cache_stats()` may be called at different points inside a step on different ranks. CFG-parallel runs (`cfg_size == 2` / `cfg_enabled()`) give cond and uncond branches to different ranks and are exempt from this check.
- Diverging cumulative counters on non-CFG ranks are a diagnostic signal that rank inputs or branch decisions differ (for example an unsharded branch condition or an unexpected rank-local force-compute trigger); check that all ranks receive consistent cache-relevant inputs.
- Ray workers do not expose a `refresh_context` RPC. For cross-request cache resets on persistent worker contexts, set `num_inference_steps` in the worker cache config so each new request refreshes its context pre-pass at the request boundary (see [Transformer-only use](./CACHE_API_V2.md#transformer-only-use)), or call `cache_dit.refresh_context(...)` inside your custom worker's `forward` loop.
- Ray's `enable_ray_parallelism` entry point does not accept a pre-constructed `BlockAdapter` (raises `AssertionError`); pass the pipeline or transformer module plus `cache_context_kwargs` / `cache_config` and parallelism config instead.
