# CFG parallelism

Classifier-free guidance (CFG) evaluates positive and negative conditions at each
denoising step. With `cfg_size=2`, Cache-DiT runs the two conditions on separate rank
groups. Diffusers still applies guidance, runs the scheduler, and decodes the output.
Model weights are replicated across CFG branches. Tensor parallelism (TP) and context
parallelism (CP) can split the work within each branch.

## Usage

Launch this example with two GPUs for a Z-Image checkpoint:

```bash
torchrun --standalone --nproc-per-node=2 -m cache_dit.generate /path/to/Z-Image \
  --parallel-config 'cfg=2' \
  --sampling-config 'seed=42,height=512,width=512,steps=12'
```

For CFG with TP2, use four processes and add `tp=2` to the same
`--parallel-config` (`'cfg=2,tp=2'`). The
process count equals `cfg_size * ring_size * ulysses_size * tp_size`, with any
omitted degree treated as one. For CFG2 × TP2, ranks `[0,1]` and `[2,3]` compute
the two conditions, while `[0,2]` and `[1,3]` exchange predictions.

In Python, set the local CUDA device and initialize NCCL before calling
`enable_cache` on the pipeline:

```python
parallel = cache_dit.ParallelismConfig(cfg_size=2, tp_size=2)
cache_dit.enable_cache(pipe, parallelism_config=parallel, attention_backend="native")
```

For CFG2 × Ulysses2, use `ulysses_size=2` in place of `tp_size=2`. Set
`ulysses_anything=True` for uneven sequence lengths, with at least one token per
rank in each sharded sequence. To enable block caching, pass a `DBCacheConfig` as
`cache_config`. Cache decisions and residual statistics stay within each CFG branch.
Every rank must run the same request with matching inputs, weights, scheduler, and
random-state setup. Save output on rank 0.

You can enable DBCache v1 and CFG in one call or in either order on the same
pipeline. When adding DBCache to an active CFG pipeline, pass only
`cache_config` in the second call. Each rank counts one forward per denoising
step, including for pipelines that normally run two sequential CFG branches.
To change the parallel configuration, call `disable_cache(pipe)` first and
observe the TP/CP restrictions below. An existing SeaCache, SoftCache or v2
installation must be disabled before enabling CFG.

## Supported pipelines

| Pipeline families | CFG execution |
| --- | --- |
| Z-Image, Stable Diffusion 3, CogVideoX | Split the batched transformer inputs and gather predictions in native order. |
| Qwen-Image, Edit, EditPlus, Wan T2V and I2V | Capture both conditions, run them in parallel, and reuse the gathered result on the second transformer call. |

Support is based on explicit pipeline classes, matched by exact class name: CFG
parallelism is a per-model adapter, not a generic pipeline feature. Adding a
pipeline requires a new adapter entry (batch or sequential semantics, condition
capture and output reassembly), not just a flag. TP and CP also require a
registered planner for the transformer. CFG with CP requires PyTorch 2.10 or
newer. Qwen requires the mask-based Diffusers transformer contract. Its legacy
`txt_seq_lens` contract and Qwen key-padding masks with Ring/USP are
unsupported.

## Limitations

- CFG supports two branches and eager execution. Deferred `auto=True` block probing,
  compilation, CUDA graphs, Ray, parallel text encoders/VAEs/ControlNet, and
  SeaCache/SoftCache are unsupported in CFG mode. Use DBCache v1 and synchronous
  Ulysses. Use regular TP for CFG × TP.
- Sequential adapters reject `callback_on_step_end`. IP-Adapter, SD3 skip-layer
  guidance, tensor-valued attention kwargs, and concurrent calls sharing one
  pipeline are unsupported.
- `disable_cache()` restores the native methods. TP sharding and the CP topology
  persist, so re-enable with the original `ParallelismConfig` and process groups.
  Reload the pipeline to change topology. Always call `disable_cache(pipe)` on the
  pipeline itself: releasing the cache from `pipe.transformer` is rejected while
  CFG parallelism owns the transformer's forward.
- When `cfg_truncation < 1.0` flips a batched pipeline between CFG and non-CFG
  batches, the branch cache context is recreated. Step and cache-budget counters
  are preserved, but calibrator state (for example TaylorSeer) does not survive
  the flip; the calibrator restarts from the truncation boundary.
- Splitting a native CFG batch can change BF16 rounding and attention kernels.
  Compare against the original pipeline with caching disabled when evaluating
  numerical parity.

See the [benchmark reproduction instructions](https://github.com/vipshop/cache-dit/tree/main/bench/cfg_parallel).
