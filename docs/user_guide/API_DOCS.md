# API Documentation

<div id="api-docs"></div>  

Unified Cache API for almost Any Diffusion Transformers (with Transformer Blocks that match the specific Input and Output patterns). For a good balance between performance and precision, DBCache is configured by default with F8B0, 8 warmup steps, and unlimited cached steps. All the configurable params are listed beflows.

## API: enable_cache

```python
def enable_cache(...) -> Union[DiffusionPipeline, BlockAdapter, Transformer]
```

## Function Description

The <span style="color:#c77dff;">enable_cache</span> function serves as a unified caching interface designed to optimize the performance of diffusion transformer models by implementing an intelligent caching mechanism known as <span style="color:#c77dff;">DBCache</span>. This API is engineered to be compatible with nearly `all` diffusion transformer architectures that feature transformer blocks adhering to standard input-output patterns, eliminating the need for architecture-specific modifications.  

By strategically caching intermediate outputs of transformer blocks during the diffusion process, <span style="color:#c77dff;">DBCache</span> significantly reduces redundant computations without compromising generation quality. The caching mechanism works by tracking residual differences between consecutive steps, allowing the model to reuse previously computed features when these differences fall below a configurable threshold. This approach maintains a balance between computational efficiency and output precision.  

The default configuration (<span style="color:#c77dff;">F8B0, 8 warmup steps, unlimited cached steps</span>) is carefully tuned to provide an optimal tradeoff for most common use cases. The "F8B0" configuration indicates that the first 8 transformer blocks are used to compute stable feature differences, while no final blocks are employed for additional fusion. The warmup phase ensures the model establishes sufficient feature representation before caching begins, preventing potential degradation of output quality.  

This function seamlessly integrates with both standard diffusion pipelines and custom block adapters, making it versatile for various deployment scenarios—from research prototyping to production environments where inference speed is critical. By abstracting the complexity of caching logic behind a simple interface, it enables developers to enhance model performance with minimal code changes.

## Quick Start

```python
>>> import cache_dit
>>> from diffusers import DiffusionPipeline
>>> pipe = DiffusionPipeline.from_pretrained("Qwen/Qwen-Image") # Can be any diffusion pipeline
>>> cache_dit.enable_cache(pipe) # One-line code with default cache options.
>>> output = pipe(...) # Just call the pipe as normal.
>>> stats = cache_dit.summary(pipe) # Then, get the summary of cache acceleration stats.
>>> cache_dit.disable_cache(pipe) # Disable cache and run original pipe.
```

## Parameter Description

- **<span style="color:#c77dff;">pipe_or_adapter</span>**(`DiffusionPipeline`, `BlockAdapter` or `Transformer`, *required*):  
  The standard Diffusion Pipeline or custom BlockAdapter (from cache-dit or user-defined).
  For example: `cache_dit.enable_cache(pipe)`.

- **<span style="color:#c77dff;">cache_config</span>**(`DBCacheConfig`, *required*, defaults to DBCacheConfig()):  
  Basic DBCache config for cache context, defaults to DBCacheConfig(). The configurable parameters are listed below:
    - <span style="color:#c77dff;">Fn_compute_blocks</span>: (`int`, *required*, defaults to 8):  
      Specifies that `DBCache` uses the**first n**Transformer blocks to fit the information at time step t, enabling the calculation of a more stable L1 difference and delivering more accurate information to subsequent blocks.  
    - <span style="color:#c77dff;">Bn_compute_blocks</span>: (`int`, *required*, defaults to 0):  
      Further fuses approximate information in the**last n**Transformer blocks to enhance prediction accuracy. These blocks act as an auto-scaler for approximate hidden states that use residual cache.
    - <span style="color:#c77dff;">residual_diff_threshold</span>: (`float`, *required*, defaults to 0.08):  
      The value of residual difference threshold, a higher value leads to faster performance at the cost of lower precision.
    - <span style="color:#c77dff;">max_accumulated_residual_diff_threshold</span>: (`float`, *optional*, defaults to None):  
      The maximum accumulated relative l1 diff threshold for Cache. If set, when the
      accumulated relative l1 diff exceeds this threshold, the caching strategy will be
      disabled for current step. This is useful for some cases where the input condition
      changes significantly in a single step. Default None means this feature is disabled.  
    - <span style="color:#c77dff;">max_warmup_steps</span>: (`int`, *required*, defaults to 8):  
      DBCache does not apply the caching strategy when the number of running steps is less than or equal to this value, ensuring the model sufficiently learns basic features during warmup.
    - <span style="color:#c77dff;">warmup_interval</span>: (`int`, *required*, defaults to 1):    
      Skip interval in warmup steps, e.g., when warmup_interval is 2, only 0, 2, 4, ... steps
      in warmup steps will be computed, others will use dynamic cache.
    - <span style="color:#c77dff;">max_cached_steps</span>: (`int`, *required*, defaults to -1):  
      DBCache disables the caching strategy when the previous cached steps exceed this value to prevent precision degradation.
    - <span style="color:#c77dff;">max_continuous_cached_steps</span>: (`int`, *required*, defaults to -1):  
      DBCache disables the caching strategy when the previous continuous cached steps exceed this value to prevent precision degradation.
    - <span style="color:#c77dff;">enable_separate_cfg</span>: (`bool`, *required*, defaults to None):  
      Whether to use separate cfg or not, such as in Wan 2.1, Qwen-Image. For models that fuse CFG and non-CFG into a single forward step, set enable_separate_cfg as False. Examples include: CogVideoX, HunyuanVideo, Mochi, etc.
    - <span style="color:#c77dff;">cfg_compute_first</span>: (`bool`, *required*, defaults to False):    
      Whether to compute cfg forward first, default is False, meaning:  
      0, 2, 4, ... -> non-CFG step; 1, 3, 5, ... -> CFG step.
    - <span style="color:#c77dff;">cfg_diff_compute_separate</span>: (`bool`, *required*, defaults to True):    
      Whether to compute separate difference values for CFG and non-CFG steps, default is True. If False, we will use the computed difference from the current non-CFG transformer step for the current CFG step.
    - <span style="color:#c77dff;">num_inference_steps</span> (`int`, *optional*, defaults to None):  
      num_inference_steps for DiffusionPipeline, used to adjust some internal settings
      for better caching performance. For example, we will refresh the cache once the
      executed steps exceed num_inference_steps if num_inference_steps is provided.
    - <span style="color:#c77dff;">steps_computation_mask</span>: (`List[int]`, *optional*, defaults to None):  
      This param introduce LeMiCa/EasyCache style compute mask for steps. It is a list
      of length num_inference_steps indicating whether to compute each step or not.
      1 means must compute, 0 means use dynamic/static cache. If provided, will override
      other settings to decide whether to compute each step.  
    - <span style="color:#c77dff;">steps_computation_policy</span>: (`str`, *optional*, defaults to "dynamic"):  
      The computation policy for steps when using steps_computation_mask. It can be
      "dynamic" or "static". "dynamic" means using dynamic cache for steps marked as 0
      in steps_computation_mask, while "static" means using static cache for those steps.
    - <span style="color:#c77dff;">steps_computation_mask_policy</span>: (`str`, *optional*, defaults to None):  
      A predefined steps-mask policy: `slow`, `medium`, `fast`, `ultra` or their short aliases
      `s`, `m`, `f`, `u`. When set and `steps_computation_mask` is None, the mask is generated
      from `num_inference_steps` with the same generator as the CLI `--cache-config
      'mask_policy=...'` key, so a policy requires `num_inference_steps` to be set. An explicit
      `steps_computation_mask` wins over the policy. Default None keeps the config string and the
      runtime behavior unchanged.
    - <span style="color:#c77dff;">force_refresh_step_hint</span>: (`int`, *optional*, defaults to None):  
      The step index hint to force refresh the cache. If provided, the cache will be
      refreshed at the beginning of this step. This is useful for some cases where the
      input condition changes significantly at a certain step. Default None means no
      force refresh. For example, in a 50-step inference, setting force_refresh_step_hint=25
      will refresh the cache before executing step 25 and view the remaining 25 steps as a
      new inference context.
    - <span style="color:#c77dff;">force_refresh_step_policy</span>: (`str`, *optional*, defaults to "once"):  
      The policy to apply when force refreshing the cache at the step specified by  
      force_refresh_step_hint. It can be "once" or "repeat". "once" means only refresh once  
      at the step specified by force_refresh_step_hint, while "repeat" means refresh at the  
      step specified by force_refresh_step_hint and then repeat refreshing every  
      force_refresh_step_hint steps, e.g., if force_refresh_step_hint=25 and the inference  
      has 100 steps, then the cache will be refreshed at:  
        - <span style="color:#c77dff;">once</span> policy: step 25, treat the remaining steps as a new inference context,  
          no more refresh after step 25;  
        - <span style="color:#c77dff;">repeat</span> policy: step 25, 50, 75, treat the steps between each refresh as a new  
          inference context.  

- **<span style="color:#c77dff;">calibrator_config</span>** (`CalibratorConfig`, *optional*, defaults to None):  
  Config for calibrator. If calibrator_config is not None, it means the user wants to use DBCache with a specific calibrator, such as taylorseer, foca, and so on.

- **<span style="color:#c77dff;">params_modifiers</span>** ('ParamsModifier', *optional*, defaults to None):  
  Modify cache context parameters for specific blocks. The configurable parameters are listed below:
    - <span style="color:#c77dff;">cache_config</span>: (`DBCacheConfig`, *required*, defaults to DBCacheConfig()):  
      The same as the 'cache_config' parameter in the cache_dit.enable_cache() interface.
    - <span style="color:#c77dff;">calibrator_config</span>: (`CalibratorConfig`, *optional*, defaults to None):  
      The same as the 'calibrator_config' parameter in the cache_dit.enable_cache() interface.
    - <span style="color:#c77dff;">kwargs</span>: (`dict`, *optional*, defaults to {}):  
      The same as the 'kwargs' parameter in the cache_dit.enable_cache() interface.

- **<span style="color:#c77dff;">parallelism_config</span>** (`ParallelismConfig`, *optional*, defaults to None):  
    Config for Parallelism. If parallelism_config is not None, it means the user wants to enable
    parallelism for cache-dit.
    - <span style="color:#c77dff;">backend</span>: (`ParallelismBackend`, *required*, defaults to "ParallelismBackend.AUTO"):  
    Parallelism backend, currently `CACHE_DIT`, `NATIVE_PYTORCH`, and `NATIVE_HYBRID`
    are supported. For context parallelism, use the `CACHE_DIT` backend; for tensor
    parallelism, use `NATIVE_PYTORCH`; and for hybrid CP+TP, use `NATIVE_HYBRID`.
    Legacy `NATIVE_DIFFUSER` inputs are still accepted and automatically converted to
    `CACHE_DIT` for backward compatibility.
    - <span style="color:#c77dff;">ulysses_size</span>: (`int`, *optional*, defaults to None):  
        The size of Ulysses cluster. If ulysses_size is not None, enable Ulysses style parallelism.
    This setting is only valid when backend is `CACHE_DIT`.
    - <span style="color:#c77dff;">ring_size</span>: (`int`, *optional*, defaults to None):  
        The size of ring for ring parallelism. If ring_size is not None, enable ring attention.
    This setting is only valid when backend is `CACHE_DIT`.
    - <span style="color:#c77dff;">ulysses_head_chunk</span>: (`bool`, *optional*, defaults to `False`):
        Generalize Async Ulysses with Head Chunk. It pipelines QKVO all-to-all per head group
        while calling the selected backend's regular attention forward op. Unlike model-specific
        async Ulysses QKV overlap, it needs no per-model planner or method-wrapper adaptation, and
        it is mutually exclusive with `ulysses_async`. Validated with native PyTorch SDPA, FA2,
        FFPA fp16/bf16, FFPA FP8/FP8 per-block/FP4, and the explicit B1-only FlashInfer FA2 backend.
        On PRO 5000 FLUX measurements, FFPA + head chunk reaches `1.09x` over standard Ulysses at
        CP4 (1024x1024, 28 steps, bf16 + transformer compile). Native CP2 auto/G3 also improves
        end-to-end latency by about 1-2% after ordered collective scheduling and selective cuDNN
        attention for 3/4 heads per chunk; the same G3 configuration improves from 8.23s to 8.10s
        with FP8 communication. The native gain is shape-dependent, not a guarantee for every backend
        or manual G. Requires Ulysses with
        `ulysses_size` 2 or 4, fp16/bf16
        communication tensors, and dense MHA. It composes with `ulysses_anything` (uneven per-rank
        `S_LOCAL`) and with `quant_communicate_kwargs` (bf16 tensors only). Eager protocol tests stay
        bitwise equal to standard Ulysses with the same quantization settings; native cuDNN and
        compiled end-to-end runs need tolerance-based numerical validation. It also composes with
        tensor parallelism: under
        hybrid Ulysses x TP it splits the TP-sharded head count, so the runtime requirement becomes
        `(H_GLOBAL / tp_size) % (ulysses_size * head_groups) == 0`. Each backend retains its own
        hardware, dtype,
        head-dim, and sequence constraints. Mutually exclusive with `ring_size > 1` and
        `ulysses_async`; TP without Ulysses cannot use it. See
        [Generalize Async Ulysses with Head Chunk](CONTEXT_PARALLEL.md#ulysses-head-chunk).
    - <span style="color:#c77dff;">ulysses_head_chunk_groups</span>: (`int`, *optional*, defaults to 0):
        Number of head groups in flight at once, `1 <= G <= 4`; it must divide the local head count.
        0 auto-selects `G`: FFPA CP4 and native CP2 on PRO 5000 with B1 and more than 4096 global
        tokens run the SM-wave heuristic; every other case resolves to G1, which delegates to the
        standard Ulysses exchange and therefore matches it. Manual G always takes precedence; the
        auxiliary pack/unpack round grows with `G`, so measure an explicit `G` per backend and shape.
    - <span style="color:#c77dff;">tp_size</span>: (`int`, *optional*, defaults to None):  
        The size of tensor parallelism. If tp_size is not None, enable tensor parallelism.
    This setting is only valid when backend is `NATIVE_PYTORCH`. Plain `tp_size > 1` (without
    `tp_overlap` or `tp_sequence_parallel`) keeps the default PyTorch DTensor TP path; set either
    explicit opt-in flag to use the native zero-DTensor TP runtime.
    - <span style="color:#c77dff;">cfg_size</span>: (`int`, *optional*, defaults to None):
        Classifier-free-guidance parallelism degree. Set to `2` to run the positive and negative
        guidance branches on separate rank groups (the CLI requires torchrun; via the API an
        initialized process group with `use_ray=False` is required; eager execution, DBCache v1,
        synchronous Ulysses); supported pipelines are an explicit per-model adapter list, see
        `CFG_PARALLEL.md`. The world size is `cfg_size * ring_size * ulysses_size * tp_size`
        (omitted degrees count as one).
    - <span style="color:#c77dff;">local_weight_shards</span> (`bool`, *optional*, defaults to `False`).
        Initialize eligible TP projections from CPU slices for MiniMax-H3 video DiT (`tp_size > 1`)
        and `Qwen3VLForConditionalGeneration` in `extra_parallel_modules`, including with CP-only DiT.
        Use the same config and identical, complete, contiguous CPU weights for these projections on
        every rank. If preflight fails, all ranks in the replica raise before Core installs CP or
        TP hooks. Fix the error and retry with the same pipeline and config.
        Core requires `use_ray=False` for this option. The CLI supports `--launcher ray`.
    - <span style="color:#c77dff;">tp_sequence_parallel</span> (`bool`, *optional*, defaults to `False`):
        Explicitly opt into the native zero-DTensor TP runtime and enable 2D sequence parallelism
        inside the TP group (`token_sharded` activation layout) for planners registered with
        `supports_tp_sp=True` (such as MiniMax-H3 / MiniMax-H3-Image). With
        `tp_overlap=False` this selects the synchronous native TP-SP path; with `tp_overlap=True`
        it adds SM120 communication overlap. Supports hybrid Ulysses × TP-SP (`ulysses_head_chunk`,
        `ulysses_anything`, and `quant_communicate_kwargs`), and fails fast with
        `ulysses_async=True`, `float8_per_tensor`, `bitsandbytes_4bit`, or unsupported offload
        modes (`layerwise`, `sequential_cpu_offload`, `svdq`). 2D sequence parallelism applies to
        the DiT transformer's packed sequence; text encoders parallelized by `text=true` still
        use replicated-sequence TP plans.
    - <span style="color:#c77dff;">tp_overlap</span> (`bool`, *optional*, defaults to `False`):
        Explicitly opt into the native zero-DTensor TP runtime with SM120 GEMM + PCIe
        AllReduce / ReduceScatter / AllGather overlap for native FP8, native NVFP4 (AllReduce on
        TP2/TP8), SVDQ W8A8 (TP2/TP4 AllReduce and TP2 2D SP ReduceScatter / AllGather), or
        unquantized BF16 TP layers (supports `tp_size in (2, 4, 8)` for BF16/native FP8 AllReduce,
        `tp_size in (2, 8)` for native NVFP4 AllReduce, `tp_size in (2, 4)` for SVDQ W8A8 AllReduce,
        `tp_size=2` for 2D SP RS/AG, hybrid CP+TP, and `use_ray=True`). TP8 AllReduce overlap uses
        hierarchical 4+4 Copy Engine DMA with `cuStreamBatchMemOp_v2` handshakes and requires
        Stream MemOp driver support. Fails fast with
        `RuntimeError` if SM120, SM120a CUDA extension, ordered custom-op effects, peer P2P access,
        or IPC addressing verification is unavailable, or when `NCCL_P2P_DISABLE=1` /
        `NCCL_P2P_LEVEL=LOC` is set. `disable_cache` releases cache hooks but keeps active persistent
        `tp_overlap` sessions alive for `TensorParallelLinear`; call `remove_parallelism_stats(transformer)`
        or `release_tp_overlap(pipe)` before `dist.destroy_process_group()` (Ray workers release
        automatically on shutdown).

- **<span style="color:#c77dff;">attention_backend</span>** (`str`, *optional*, defaults to None):  
  Custom attention backend in cache-dit for non-parallelism case. If attention_backend is 
  not None, set the attention backend for the transformer module. Supported backends include: 
  "native", "_sdpa_cudnn", "sage", "sol_attn", "flash", "flashinfer", "ffpa",
  "ffpa_fp8", "ffpa_fp8_per_block", "ffpa_fp4", "_native_npu", etc. Prefer attention_backend
  in parallelism_config when both are provided.

  For Sol-Attn, configure its process-wide routing parameters before inference or `torch.compile`:

  ```python
  from cache_dit.attention import set_sol_attn_config

  set_sol_attn_config(tau=1.0, thresh_type="diag", strict=False, sink_tokens=1024)
  cache_dit.set_attn_backend(pipe_or_adapter, attention_backend="sol_attn")
  ```

  `tau` controls the exact-KV-block budget (larger means more approximation), `thresh_type` accepts
  `diag` or `exact`, and `strict=True` rejects ineligible calls instead of using the logged native
  fallback. `sink_tokens` defaults to 1024 and protects an exact prefix at token zero; it is capped at
  sequence length and can be disabled with zero. Sol-Attn requires BF16, equal Q/K/V shapes, head dim
  128, non-causal unmasked self-attention.

- **<span style="color:#c77dff;">quantize_config</span>** (`QuantizeConfig`, *optional*, defaults to None):   
  Config for quantization. If quantize_config is not None, it means the user wants to quantize the model for better performance. Supported quantization types include: float8_per_row, float8_per_tensor, float8_per_block, float8_weight_only, int8_per_row, int8_per_tensor, int8_weight_only, int4_weight_only, etc. Please check [config.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/quantization/config.py) for more details.

- **<span style="color:#c77dff;">auto</span>** (`bool`, *optional*, defaults to False, passed through `kwargs`):
  Discover the block stacks and forward pattern by probing the transformer instead of using a
  registered adapter. Auto cache defaults to v2; set `mode="v1"` for the legacy stack-collapsed
  implementation. The probe runs on the first inference, so the cache hooks are installed then
  rather than before this call returns. Registered adapter construction and its v1 lowering are
  bypassed, while a matching registered v2 contract and normalization recipe are recovered before
  probing. Passing only `parallelism_config` /
  `attention_backend` / `quantize_config` raises `ValueError`, because `auto` needs a cache to wire;
  passing nothing at all still gets the default `DBCacheConfig`. It can only be installed once per
  pipeline: call `disable_cache` before reconfiguring. `kwargs` also accepts `probe_fake` (bool,
  default True) for forwards that read tensor values (registered adapters can declare
  `requires_real_probe` — Qwen-Image 2.1 does — and meta-device weights, offload hooks and AdaLN
  plan caching force real tensors automatically; placement-only `device_map` hooks stay on the fake
  path), `stacks_policy` (`"all"`, default, or
  `"longest"`), `min_stack_blocks` (int, default 4, 0 disables), and `include_blocks_names` /
  `exclude_blocks_names` (list of dotted stack paths). By default every discovered stack above the
  size guard is cached, so FLUX.1 caches both its double and single stacks, while short auxiliary
  stacks such as MiniMax-H3's `token_refiner` are skipped; the guard only applies when at least
  one stack reaches the threshold, and an explicit `include_blocks_names` overrides it. A pipeline
  returns itself, but `BlockAdapter(auto=True)` returns the probed, normalized `AutoBlockAdapter`,
  so use the return value. Please check [CACHE_API.md](https://github.com/vipshop/cache-dit/blob/main/docs/user_guide/CACHE_API.md#autoblockadapter) for more details.

- **<span style="color:#c77dff;">kwargs</span>** (`dict`, *optional*, defaults to {}):   
  Other cache context keyword arguments. Please check [cache_contexts/cache_context.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/cache_contexts/cache_context.py) for more details.
