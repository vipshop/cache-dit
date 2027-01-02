# Low-bits Quantization

<div id="quantization"></div>

## Overview

Quantization is a powerful technique to reduce the memory footprint and computational cost of deep learning models by representing weights and activations with lower precision data types. Cache-DiT supports various quantization methods, including <span style="color:green;">FP8</span>, <span style="color:green;">INT8</span>, <span style="color:green;">INT4</span>, <span style="color:green;">NVFP4</span> and <span style="color:green;">MXFP4</span> quantization, to help users achieve faster inference and lower memory usage while maintaining acceptable model performance.

|Quantization Types| Description|Devices|
|:---|:---|:---| 
|<span style="color:#c77dff;">float8_per_row</span> |quantize weights and activations to float8 (<span style="color:green;">dynamic quantization</span>) with rowwise method. (**<span style="color:#c77dff;">recommended</span>**)|TorchAO: <span style="color:#c77dff;">>=sm89</span>; cache-dit: <span style="color:#c77dff;">sm120</span>|
|<span style="color:#c77dff;">float8_per_tensor</span>|quantize weights and activations to float8 (<span style="color:green;">dynamic quantization</span>) with tensorwise method.|TorchAO: <span style="color:#c77dff;">>=sm89</span>; cache-dit: <span style="color:#c77dff;">sm120</span>|
|<span style="color:#c77dff;">float8_per_block</span>|block-wise quantization weights and activations (<span style="color:green;">dynamic quantization</span>) to float8, which can provide better precision, activations's blocksize: (1, 128), weight's blocksize: (128, 128) |TorchAO: <span style="color:#c77dff;">>=sm89</span>; cache-dit: <span style="color:#c77dff;">sm120</span>|
|<span style="color:#c77dff;">float8_weight_only</span>|quantize <span style="color:green;">only weights</span> to float8, keep activations in full precision. Available through TorchAO or cache-dit's native backend.|TorchAO: <span style="color:#c77dff;">>=sm89</span>, Ada, Hopper or newer; cache-dit: <span style="color:#c77dff;">sm120</span>|
|<span style="color:#c77dff;">int8_per_row</span>|quantize weights and activations to int8 (<span style="color:green;">dynamic quantization</span>) with rowwise method.|<span style="color:#c77dff;">>=sm80</span>, Ampere or newer|
|<span style="color:#c77dff;">int8_per_tensor</span>|quantize weights and activations to int8 (<span style="color:green;">dynamic quantization</span>) with tensorwise method.|<span style="color:#c77dff;">>=sm80</span>, Ampere or newer|
|`w8a8_npu`|MindIE-SD online INT8 for BF16 Transformer Linear layers. Weights are quantized at startup and activations per token during inference.|Single Ascend NPU with MindIE-SD|
|<span style="color:#c77dff;">int8_weight_only</span>|quantize <span style="color:green;">only weights</span> to int8, keep activations in full precision|<span style="color:#c77dff;">>=sm80</span>, Ampere or newer|
|<span style="color:#c77dff;">int4_weight_only</span>|quantize <span style="color:green;">only weights</span> to int4, keep activations in full precision|<span style="color:#c77dff;">>=sm90</span>, Hopper or newer, TMA required|
|<span style="color:#c77dff;">nvfp4</span>|Dynamic activation and NVFP4 weight quantization. Available through TorchAO or cache-dit's native backend.|TorchAO: <span style="color:#c77dff;">>=sm100</span>; cache-dit: <span style="color:#c77dff;">>=sm120</span>|
|<span style="color:#c77dff;">nvfp4_weight_only</span>|NVFP4 weight-only quantization with dynamic scaling; activations remain in their original precision. Available through TorchAO or cache-dit's native backend.|TorchAO: <span style="color:#c77dff;">>=sm100</span>, Blackwell or newer; cache-dit: <span style="color:#c77dff;">sm120</span>|
|<span style="color:#c77dff;">mxfp4_weight_only</span>|cache-dit native MXFP4 (E2M1 payload + one E8M0 scale per group of 32 along K) weight-only quantization; activations stay in the model dtype. Pure PyTorch packing, no `_C_ops` extension needed.|Any CUDA-like backend without NVFP4 tensor cores; also runs on CPU (slow reference path)|
|<span style="color:#c77dff;">fp6_weight_only</span>|cache-dit native MXFP6 weight-only quantization: packed E2M3 weights + one UE8M0 micro-scale per 32 K elements; activations stay BF16. Native quantize/dequantize kernels from the `_C_ops` extension; aliases `mxfp6_weight_only`.|<span style="color:#c77dff;">sm120</span>|
|<span style="color:#c77dff;">fp6_w6a6</span>|cache-dit native block-scaled MXFP6 W6A6 quantization: packed E2M3 activations and weights with UE8M0 per-32 K micro-scales, evaluated by the SM120 CUTLASS block-scaled collective. Aliases `mxfp6_w6a6` and `w6a6`.|<span style="color:#c77dff;">sm120</span>|
|<span style="color:#c77dff;">svdq_int4_r{32...}</span>|post-training <span style="color:green;">SVDQuant (W4A4)</span> with calibration and checkpoint serialization for users who want the higher-accuracy PTQ workflow.|<span style="color:#c77dff;">>=sm89</span>, Ada or newer, excluded Hopper (NO INT4 MMA; the unified `_C_ops` floor)|
|<span style="color:#c77dff;">svdq_nvfp4_r{32...}</span>|post-training <span style="color:green;">SVDQuant (W4A4)</span> with NVFP4 packed weights/activations, calibration, and checkpoint serialization. Defaults to <span style="color:#c77dff;">runtime_kernel="native"</span>; <span style="color:#c77dff;">cute</span> is an explicit opt-in validation path.|<span style="color:#c77dff;">>=sm120</span>, Blackwell or newer|
|<span style="color:#c77dff;">svdq_int4_r{32...}_dq</span>|quantize weights and activations to int4 with <span style="color:green;">SVDQuant dynamic quantization (W4A4)</span> without any calibration. Defaults to the native W4A4 GEMM.|<span style="color:#c77dff;">>=sm89</span>, Ada or newer, excluded Hopper (NO INT4 MMA; the unified `_C_ops` floor)|
|<span style="color:#c77dff;">svdq_nvfp4_r{32...}_dq</span>|quantize weights and activations to NVFP4 with <span style="color:green;">SVDQuant dynamic quantization (W4A4)</span> without any calibration. Defaults to <span style="color:#c77dff;">runtime_kernel="native"</span>; <span style="color:#c77dff;">cute</span> is an explicit opt-in validation path.|<span style="color:#c77dff;">>=sm120</span>, Blackwell or newer|
|<span style="color:#c77dff;">svdq_fp8_r{32\|64\|128}[_dq]</span>|<span style="color:green;">SVDQuant-FP8 (W8A8)</span>: an E4M3 residual with a fused BF16 low-rank branch for layers that need better accuracy than plain FP8 per-row. Supports DQ/PTQ and checkpoint save/load through <span style="color:#c77dff;">serialize_to</span> and <span style="color:#c77dff;">cache_dit.load</span>.|<span style="color:#c77dff;">>=sm120</span>, Blackwell or newer|
|<span style="color:#c77dff;">svdq_w4a8_r{32\|64\|128}[_dq]</span>|<span style="color:green;">SVDQuant W4A8</span>: E4M3 activations plus packed E2M1 residual weights, with the BF16 low-rank branch fused into the same kernel. Halves residual-weight storage versus W8A8 and supports DQ/PTQ/checkpoint; evaluate accuracy on the target model.|<span style="color:#c77dff;">>=sm120</span>, Blackwell or newer|
|<span style="color:#c77dff;">svdq_fp6_r{32\|64\|128}[_dq]</span>|(alias <span style="color:#c77dff;">svdq_w6a6_*</span>) <span style="color:green;">SVDQuant W6A6</span>: packed E2M3 activations and residual weights with one UE8M0 micro-scale per 32 K elements on both sides, consumed by the MX block-scaled `mxf8f6f4` MMA. Three mantissa bits keep E4M3-level resolution while weights shrink 25% versus W8A8; FLUX.1-dev at 1024x1024 measures 26.58 dB / 0.950 against bf16 versus 21.54 dB / 0.913 for W8A8 (28 steps, RTX PRO 5000). Supports DQ/PTQ/checkpoint and `torch.compile`.|<span style="color:#c77dff;">>=sm120</span>, Blackwell or newer|
|<span style="color:#c77dff;">svdq_w{1\|2\|3}a4_r{rank}[_dq]</span>|<span style="color:green;">SVDQuant packed W1A4/W2A4/W3A4</span>: E2M1 activations with 1/2/3-bit residual-weight storage and W4A4 compute. W1/W2 accept ranks 0/32/64/128/256/512 and default to the three-stage per-4 codec because their two-stage codebooks are not accurate enough; W3's 3-bit codebook is inherently more accurate, so W3 keeps ranks 0/32/64/128 and defaults to the standard two-stage NVFP4 codec, with an optional per-8 one-bit table selector. W2 targets minimum persistent weight memory, W3 trades memory for accuracy, and W1 is an experimental sign-only tier. Supports DQ/PTQ/checkpoint and compile.|<span style="color:#c77dff;">>=sm120</span>, Blackwell or newer|


### Command Line

The `cache_dit.generate` CLI uses `--quantize-config`; the first bare entry selects the transformer type
and a `text:` component prefix selects the primary text encoder. A `vae:` component is rejected because
VAE quantization is not available:

| Option | Meaning |
|:---|:---|
| `--quantize-config "float8_per_row,text:float8_wo"` | Generic options: a bare or `quant_type=` transformer type (without it the type is `float8_per_row`), `backend` (`torchao`\|`cache_dit`\|`mindiesd`, omitted = `AUTO`), `regional_quantize`, `per_tensor_fallback` (legacy PyTorch DTensor TP fallback; native zero-DTensor TP ignores it), `exclude_layers` (`+`-separated), `precision_plan` (`pattern1:type1+pattern2:type2`, see [Precision Plan](#hybrid-precision-plan)), `observer` (`true`/`false` or `enabled=true+json_path=./obs.json+max_steps=1+keep_refs_on_gpu=false`), `fp4_kwargs` (`weight_scale_search=rtn\|4o6`, native NVFP4 offline weight packing), `auto_precision` (`policy=fixed_role` or `policy=replay`, see [Automatic Mixed-Precision Plan](#automatic-mixed-precision-plan-auto_precision-v1)), `text:`/`text_encoder:` (a text encoder type, or `true` to reuse the transformer type), `verbose`, `fp8_fused_mlp`, `fp4_fused_mlp`, `mxfp4_quantize_device`. Because `,` separates top-level entries, inner plan/observer separators are `+` and `:`/`=`, never `,`. |
| `--svdq-config "k=v,k=v"` | SVDQuant options for an `svdq_*` type; the keys are the `svdq_kwargs` fields (`smooth_strategy`, `calibrate_precision`, `runtime_kernel`, `lora_layout`, `few_shot_*`, `packed_a4_*`, `svd_refine_iters`, `nvfp4_residual_scale_search`, ...). Layerwise enable, placement and transfer options belong to `--offload-config 'svdq,...'`. |

Convenience aliases: `float8` / `fp8` expand to `float8_per_row`; append `torchao` or `cache_dit`
to pick the backend (`float8,cache_dit`, `nvfp4,cache_dit`); `SVDQ,rank=32` expands to
`svdq_nvfp4_r32_dq` on sm120 and `svdq_int4_r32_dq` otherwise; `text:float8_wo` is
`float8_weight_only`, and `nvfp4_wo` is `nvfp4_weight_only`. Native weight-only uses
`--quantize-config 'float8_weight_only,backend=cache_dit'` or
`--quantize-config 'nvfp4_weight_only,backend=cache_dit'`.

```bash
python3 -m cache_dit.generate flux --quantize-config 'float8_per_row' --compile-config 'transformer'
python3 -m cache_dit.generate flux --quantize-config 'svdq_nvfp4_r64_dq' \
  --svdq-config 'smooth_strategy=few_shot' --compile-config 'transformer'
python3 -m cache_dit.generate flux \
  --quantize-config 'float8_per_row,backend=cache_dit,exclude_layers=adaln_proj+norm_out'
```

### Pre-quantized diffusers components

Cache-DiT online quantization only accepts unquantized components. A component loaded with a
diffusers quantizer (`DiffusionPipeline.from_pretrained(..., quantization_config=...)`,
`ModelMixin.from_pretrained(..., quantization_config=TorchAoConfig(...))`, or a Comfy
pre-quantized checkpoint) carries diffusers' public `is_quantized` / `hf_quantizer` markers.
Requesting cache-dit online quantization for that same component again (`--quantize-config`,
`cache_dit.quantize(...)`, or `enable_cache(..., quantize_config=...)`) now raises a `ValueError`
before any layer is replaced or cache hook is installed. The error names the component and its
`quantization_method` and points to the two supported alternatives:

1. load the unquantized (float) checkpoint and let cache-dit quantize it online;
2. drop `--quantize-config` / `quantize_config` for that component and keep only the cache,
   parallelism, offload or compile features on the diffusers-quantized model.

The check is component-scoped: quantizing the transformer with cache-dit while only the text
encoder was quantized by diffusers is still allowed, and the `bitsandbytes_4bit` type keeps using
diffusers' `PipelineQuantizationConfig` path. Cache-dit's own already-quantized marker keeps its
existing repeat-quantization handling.

### LoRA adapters with online quantization

Online quantization supports both the default LoRA fusion and unfused PEFT adapters:

- **Default (fused) path**: LoRA weights are fused into the base weights before quantization, so the
  quantizer sees a plain model. This behavior is unchanged.
- **Unfused PEFT adapters** (`--disable-fuse-lora`, or adapters loaded without `fuse_lora`): only the
  PEFT wrapper's `base_layer` becomes a quantized module (e.g.
  `transformer_blocks.0.attn.to_q.base_layer`); the wrapper and its `lora_A`/`lora_B` factors stay in
  their original precision. Runtime adapter switching (`disable_adapters()` / `enable_adapters()` /
  `set_adapter(...)`) keeps working without re-quantizing the model.

Notes:

- All online backends (native FP8/NVFP4/FP6/MXFP4, SVDQ `_dq`/PTQ, TorchAO) share the same
  structural LoRA detection, which never imports `peft`; ordinary layers whose names merely contain
  `lora` are not excluded.
- `exclude_layers` and `precision_plan` substring patterns such as `attn.to_q` still match the
  `...to_q.base_layer` candidate; explicit `@glob`/`=regex` patterns must include `.base_layer`.
- Naming a LoRA factor in `only_layers` raises `ValueError`: LoRA factors are never quantized.
- Tensor parallelism (`tp > 1`, `tp_overlap=true`, `tp_sequence_parallel=true`) requires fused
  weights; `--disable-fuse-lora` with TP fails fast on the CLI. Fuse the adapter first or run the
  unfused adapter on a single device.
- CLI: `flux` (not `flux_nunchaku`) accepts `--lora-path` directly; combine it with
  `--disable-fuse-lora --quantize-config ...` to quantize base layers under an unfused adapter.

## Quantization Backends

The three online FP8 types can run on two independent backends:

- <span style="color:#c77dff;">torchao</span>: the historical path, using TorchAO's Float8Tensor. `per_row` and `per_tensor` use `torch._scaled_mm`; `per_block` uses TorchAO's Triton blockwise GEMM. Requires torchao and works on <span style="color:#c77dff;">>=sm89</span>.
- <span style="color:#c77dff;">cache_dit</span>: Cache-DiT's own E4M3 quantize plus a GEMM selected by `use_native`. It has no torchao runtime dependency, supports the same three granularities, and currently requires <span style="color:#c77dff;">sm120</span>. CUDA Graph-safe; both online quantization and pre-quantized native checkpoints support the default PyTorch DTensor TP path and the explicit native zero-DTensor TP path (`tp_overlap=true` / `tp_sequence_parallel=true`, including TP2 2D sequence parallelism and SM120 overlap). `cache-dit-convert` can serialize all three native FP8 granularities into a complete pipeline checkpoint. `per_tensor_fallback` is a TorchAO-backend compatibility switch for the default DTensor TP path and this native FP8 backend ignores it; native zero-DTensor TP quantizes plain local layers directly. Under `torch.compile`, activation quantization switches to an equivalent pure-Torch implementation so Inductor can fuse it; eager keeps the custom quantize kernel.

For the cache-dit FP8 backend, `fp8_gemm` uses the native CUTLASS collective by default for all three modes. `use_native=False` selects the `torch._scaled_mm` reference path for per-row and per-tensor; per-block always uses the native blockwise path. Unsupported Linear shapes are handled through automatic padding and output slicing, so users do not need to align layer dimensions manually.

`QuantizeConfig(backend=...)` defaults to `AUTO`. AUTO keeps the existing routing: `svdq*` uses the cache-dit SVDQuant path and every other type uses TorchAO. Passing `backend="cache_dit"` with `float8_per_row`, `float8_per_tensor`, `float8_per_block`, or `float8_weight_only` selects the native FP8 path; native NVFP4 selects `nvfp4` or `nvfp4_weight_only`. Unsupported combinations raise instead of silently falling back. The CLI equivalent is `--quantize-config backend=torchao|cache_dit`.

An environment that cannot serve the requested backend/quant_type (for example a CPU-only host without the compiled `_C_ops` CUDA extension, a missing `torchao` package, or unavailable MXFP4 dtypes) raises `QuantizeBackendUnsupportedError` from `cache_dit.quantization.config`. The error subclasses both `ValueError` and `AssertionError`, so historical `except AssertionError` handlers keep working, and its message names the requested backend, the quant_type and the concrete cause. Because it is an explicit `raise`, `python -O` / `PYTHONOPTIMIZE=1` does not bypass the check. The `generate` and `serve` CLIs preflight the quantization config before loading model weights and exit with status 2 and a one-line readable error instead of a traceback.

```python
import cache_dit
from cache_dit import QuantizeConfig

cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="float8_per_row", backend="cache_dit"),
)
```

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config quant_type=float8_per_row,backend=cache_dit --compile-config 'transformer'
```

The native backend keeps the exact TorchAO granularity semantics: `float8_per_row` means per-token activations and per-output-channel weights (per-col of the mathematical `B`), `float8_per_tensor` uses one scale for the whole tensor, and `float8_per_block` uses activation blocks of `(1, 128)` and weight blocks of `(128, 128)` with a rescale after every 128 K elements. The low-level `fp8_gemm` accepts `use_native`; leave it enabled for the default CUTLASS path, or disable it to compare per-row/per-tensor against `torch._scaled_mm`.

### Legacy DTensor TP rowwise guard (TorchAO)

On the legacy PyTorch DTensor tensor-parallel path, TorchAO `float8_per_row` (or a `precision_plan`) cannot keep per-row FP8 scales on rowwise (`RowParallel`) layers. By default (`per_tensor_fallback=True`) cache-dit appends those layers to `fallback_layers` and quantizes them as `float8_per_tensor`; with `per_tensor_fallback=False` they are appended to `exclude_layers` and stay in BF16. Whenever the guard actually adds layers, cache-dit now emits one aggregated `WARNING` (layer count, first five layer names in order, the current `per_tensor_fallback` value and how to change it) and records the newly added names as a tuple on the quantized root under `_torchao_tp_rowwise_fallback_layers` or `_torchao_tp_rowwise_extra_excluded_layers`. The layer selection and quantized numerics are unchanged. Switch between the two behaviors with `per_tensor_fallback=False` / `per_tensor_fallback=True`, or disable the automatic guard entirely with the developer/advanced environment variable `CACHE_DIT_DISABLE_EXCLUDE_FOR_QUANTIZE_AFTER_TP=1` (see `ENV.md`).

### SM120 TP overlap (AR / 2D SP RS & AG)

Online native FP8 (`backend="cache_dit"`), serialized native FP8 checkpoints, native NVFP4 (`nvfp4`, TP2/TP8 AllReduce only), native weight-only FP8/NVFP4 (`float8_weight_only`, `nvfp4_weight_only`, TP2/TP4 row-wise AllReduce; TP2 numeric parity is covered by the TP2 overlap suite), SVDQ W8A8 (`svdq_fp8_*`, TP2/TP4 AR and TP2 2D SP ReduceScatter / AllGather), and unquantized BF16 TP layers support SM120 GEMM + PCIe communication overlap. TP8 AllReduce overlap uses a 4+4 two-island hierarchical Copy Engine reduction (BF16, native FP8 `per_row`/`per_tensor`/`per_block`, and `nvfp4`); TP8 ReduceScatter / AllGather overlap and TP8 SVDQ W8A8 / weight-only overlap are not supported. For rowwise TP (`all_reduce` / `reduce_scatter`), each rank overlaps row-segmented GEMM with PCIe copy-engine transfer over a shared symmetric-memory workspace and adds bias once after reduction. Under TP2 2D sequence parallelism (`tp_sequence_parallel=true`), colwise layers also overlap copy-engine AllGather with full-SM local GEMM. Rowwise AR/RS layers (with or without bias) and bias-free colwise AG layers are bit-exact against the non-overlap path; FP8 colwise AG with `bias=True` adds bias after BF16 GEMM (≤1 ULP BF16 vs. FP32 epilogue). Both `tp_overlap=true` and `tp_sequence_parallel=true` explicitly opt into the native zero-DTensor TP runtime; plain `tp=N` keeps the default PyTorch DTensor TP path.

On the CLI or in `ParallelismConfig`, enable it with the boolean flag `tp_overlap=true` (`ParallelismConfig(tp_size=2|4|8, tp_overlap=True)`, including hybrid CP+TP):

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 -m cache_dit.generate flux \
  --model-path /PATH/TO/FLUX.1-dev \
  --parallel-config 'tp=2,tp_overlap=true' \
  --quantize-config 'float8_per_row,backend=cache_dit' \
  --compile-config 'transformer'
```

`tp_overlap=True` fails fast with `RuntimeError` if any prerequisite is unmet (non-SM120 GPU, missing SM120a CUDA extension or ordered custom-op effects, unavailable peer P2P access, `NCCL_P2P_DISABLE=1`, `NCCL_P2P_LEVEL=LOC`, or IPC verification failure). It supports dynamic shapes, `torch.compile(fullgraph=True)`, CUDA Graph capture, `torchrun`, `--launcher auto/ray/local`, and Ray (`use_ray=True` / `cache-dit-serve`). Online native FP8 `fp8_fused_mlp=True` and native FP8 `QuantizeObserver` require the explicit native zero-DTensor TP runtime (`tp_overlap=true` / `tp_sequence_parallel=true`) and are rejected on the default PyTorch DTensor TP path; `fp8_fused_mlp=True` supports native TP, 2D SP, and `tp_overlap=True` for supported SwiGLU / GELU MLPs. `bitsandbytes_4bit` (`bnb_4bit`) is rejected with `tp_overlap=true` or `tp_sequence_parallel=true`. For Python API CUDA Graph capture, disable `graph_partition` via `cache_dit.set_compile_configs(cuda_graphs=True, tp_overlap=True)` or `options={"triton.cudagraphs": True, "graph_partition": False}` (see [CUDA_GRAPH.md](CUDA_GRAPH.md)).

After the TP planner has sharded the model, low-level callers can also enter `tp_overlap_context` with the flattened row counts M used by inference. When `group` is omitted, the unique TP process group installed on the model is inferred automatically (pass `group` explicitly only if the model spans multiple TP groups). All ranks enter before compilation or CUDA Graph capture and exit after the last replay; unprepared row counts fall back to the layer's normal whole GEMM and collective.

```python
from cache_dit.distributed.tp_overlap import tp_overlap_context

with tp_overlap_context(transformer, row_sizes=[1, 97]):
    output = transformer(**model_inputs)
```

Before enabling `tp_overlap=true` on dual-socket hosts, verify with `nvidia-smi topo -m` that the TP group does not cross `SYS`/inter-socket links. `disable_cache` releases cache hooks but keeps active persistent `tp_overlap` sessions alive because sharded `TensorParallelLinear` layers still depend on them for uncached inference. Call `remove_parallelism_stats(transformer)` or `release_tp_overlap(pipe)` before `dist.destroy_process_group()` (Ray workers release automatically on shutdown).

### Native FP8 Fused MLP

The cache-dit FP8 backend can fuse supported FeedForward structures after online module replacement. Set `QuantizeConfig(fp8_fused_mlp=True)` or pass `--quantize-config fp8_fused_mlp=true` together with `backend=cache_dit`. The option is disabled by default and is rejected for TorchAO, SVDQ, and native NVFP4 configurations; SVDQ-FP8 uses the separate `svdq_kwargs["fused_mlp"]` switch described under [SVDQ with Fused MLP](#svdq-with-fused-mlp).

```python
config = QuantizeConfig(
  quant_type="float8_per_row",
  backend="cache_dit",
  fp8_fused_mlp=True,
)
cache_dit.quantize(pipe.transformer, config)
```

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config backend=cache_dit,fp8_fused_mlp=true
```

Four structural passes are reported in the log dictionary keys `gelu_mlp`, `gelu_proj`, `swiglu` and `swiglu_parallel`: standard diffusers `FeedForward` blocks with exact or tanh GELU, single-stream `proj_mlp -> GELU -> concat` blocks such as FLUX.1, SwiGLU blocks with separate value/gate projections or one value-first half-split projection (plus FLUX.2 gate-first `Flux2FeedForward`, counted under `swiglu`), and FLUX.2 single-stream `Flux2ParallelSelfAttention` (counted under `swiglu_parallel`). Enabling the option on a module with no supported target raises an error.

For GELU, the first FP8 GEMM applies bias and activation in its CUTLASS EVT. The second layer still performs the original dynamic activation quantization: per-row scales require a full-row amax and per-tensor scales require a global amax, so this path deliberately does not claim SVDQ-style local qout or dense-store elimination. For SwiGLU, the next layer's CUDA producer computes `value * silu(gate)`, amax, and E4M3 quantization without materializing a separate gated BF16 tensor. SiLU and multiplication retain their BF16 rounding order under both eager execution and `torch.compile`.

**FLUX.2 (including FLUX.2-klein-4B and 9B)** has two MLP forms that are both handled:

- Double-stream `Flux2FeedForward` packs `[gate | value]` in `linear_in` and applies gate-first `Flux2SwiGLU` (`silu(x[..., :H]) * x[..., H:]`), the reverse of the default `[value | gate]` half-split convention. The `fp8_quantize_swiglu_gate_first` producer reads packed `linear_in(x)` directly (zero copy for aligned widths such as FLUX.2-klein-4B/9B where `H` is a multiple of 16; non-aligned `H` falls back to explicit padding plus the standard SwiGLU producer) with the same two BF16 roundings, then runs `linear_out`. The fused path is bitwise identical to unfused eager output and preserves that equality under `torch.compile` (unfused compile lets Inductor evaluate SiLU in FP32 and can drift by ~1–2% relative L2 per layer).
- Single-stream `Flux2ParallelSelfAttention` fuses QKV and MLP into one `to_qkv_mlp_proj` GEMM and projects `cat([attn_out, mlp_out])` with `to_out`. The `swiglu_parallel` pass patches `attn.forward` so attention still runs through the stock Q/K norm, RoPE and `dispatch_attention_fn` path, and a single `fp8_quantize_swiglu_concat` producer computes gate-first SwiGLU, concatenation and `to_out`'s FP8 quantization directly from `(attn_out, mlp_in)` without splitting either GEMM's weights or materializing the BF16 SwiGLU/`cat` intermediates. Eager fused output is bitwise identical to unfused eager output.

FLUX.2-specific boundaries and compatibility rules:

- The FLUX.2 passes only match plain non-TP-sharded `QW8A8Linear` layers (single-GPU and CP/Ulysses use cases). TP-sharded linears (`tp_overlap` / native TP / sequence parallelism) are skipped by these passes, and DTensor TP is rejected earlier by native FP8; on a TP-sharded FLUX.2 module with no other supported target, `fp8_fused_mlp=True` raises `ValueError` instead of computing on un-rearranged local TP halves. Partial `exclude_layers` (for example excluding `linear_out` or `to_qkv_mlp_proj`) still fuse the remaining eligible blocks.
- `swiglu_parallel` is only installed when `attn.processor` is the exact stock `Flux2ParallelSelfAttnProcessor`, async Ulysses has not patched `Flux2ParallelSelfAttnProcessor.__call__`, and both `Flux2SwiGLU.forward` (gate-first `gate_fn(x[..., :half]) * x[..., half:]`) and `Flux2ParallelSelfAttnProcessor.__call__` (including concat and QKV/MLP split order) still match the expected upstream source fingerprints (`inspect.getsource` at installation; unreadable source skips rather than raising). Both double-stream and single-stream FLUX.2 passes check the `Flux2SwiGLU.forward` fingerprint. KV-cache processors (`Flux2KVParallelSelfAttnProcessor`), the fused FLUX.2-Klein processor (`_FusedFlux2ParallelSelfAttnProcessor`, e.g. the `flux2_klein_fused` pipeline), custom processors and modified upstream bodies (logged as `upstream processor source changed` or `upstream SwiGLU source changed`) are skipped with one aggregated `[FP8] FLUX.2 single-stream fused SwiGLU skipped ...` log line; on `flux2_klein_fused` `swiglu_parallel` is `0` and only double-stream `Flux2FeedForward` blocks are fused (for example `swiglu: 10, swiglu_parallel: 0` on FLUX.2-klein-4B). At runtime, patched forwards also defer to `self._fp8_original_forward` when training mode, extra kwargs, non-BF16/non-CUDA input, processor instance type or class-level `__call__` differs from installation time (so enabling async Ulysses after `quantize()` still uses the async processor).
- The FLUX.2 passes use the `fp8_quantize_swiglu_gate_first` and `fp8_quantize_swiglu_concat` entries in `cache_dit._C_ops`. They are not part of the global FP8 required-symbol gate, so older extensions keep working for all other FP8 paths, but pass installation fails early with a rebuild command if those two entries are missing (including when replaying passes from a saved fused-MLP checkpoint on an older extension).

The fused path supports all three native FP8 granularities, fake tensors and full-graph compile; the FLUX.2 producer kernels and non-attention blocks support operator-level CUDA Graph capture, while full-block or full-model CUDA Graph capture of `swiglu_parallel` additionally depends on the configured attention backend and context-parallel collectives. `torch._scaled_mm` and `_scaled_mm_v2` do not expose an activation epilogue; requesting activation with `use_native=False` therefore raises instead of silently applying a separate kernel. A native FP8 checkpoint can also be served with TP: the weights are dequantized, sharded along the TP axis, re-quantized per rank, and executed with explicit column/row collectives. Pipeline conversion preserves the fused-MLP setting and reapplies its structural passes when the checkpoint is loaded.

## FP8 Quantization

Cache-DiT supports <span style="color:#c77dff;">online</span> quantization with different quantization types. The default TorchAO backend requires <span style="color:green;">torchao>=0.17.0</span>; the optional cache-dit backend uses the bundled `cache_dit._C_ops` extension. Users can implement model quantization by calling <span style="color:#c77dff;">quantize</span> or pass a <span style="color:#c77dff;">QuantizeConfig</span> to <span style="color:#c77dff;">enable_cache</span> API. Install torchao before using the default backend.

Ordering with caching: in non-auto `enable_cache(pipe, cache_config=..., quantize_config=...)`, cache hooks and the registered `v2_normalization` recipe are installed first (`CachedAdapter.apply`), then parallelism, then quantization; cache v2's block dispatchers wrap block forwards lazily on the first root forward inside `_pre_forward` (before the `few_shot` post-hook materialization). Consequently Qwen-Image 2.1's `qwen_image21` normalization recipe runs before SVDQ fused-MLP patches, and once dispatchers are installed, sanctioned SVDQ fused-MLP rewrites and `few_shot` materialization go through `installer.replace_block_forward()` so dispatchers stay outermost and keep producing cache hits. Calibration and `few_shot` observation forwards run with cache hooks already attached — `enable_cache` does not isolate them from caching, with one exception: `auto_precision` live calibration (`policy="observer"`) suspends a **pending** cache v2 installer for the duration of `calibration_fn`. A suspended forward skips the lazy block-dispatcher `install()` and starts no cache pass, so calibration never installs dispatchers, begins/finishes/aborts a pass or records cached steps, and the first real inference afterwards still installs once. Only a pending installer is suspendable — an installed cache v2, cache v1, compiled wrapper or offload surface is still rejected before any mutation with the `fixed_role`/`replay`/`enable_cache()` guidance. With deferred `auto=True` on a pipeline (`AutoCacheAdapter`), probing and cache installation instead run on the first inference, after parallelism and quantization have been applied at `enable_cache` time. Calling `cache_dit.quantize(module, ...)` standalone before `enable_cache` also works for native FP8/FP4 `fused_mlp` (which only replaces inner `nn.Linear` modules), TorchAO/native linear replacement, and SVDQ fused passes on surfaces whose normalization does not need to run afterwards (Qwen-Image 2.1's `qwen_image21` normalization still rejects running after SVDQ fused-MLP patches with `NormalizationGuardError`, so use `enable_cache(..., quantize_config=...)` or normalize first on Qwen). Non-sanctioned overwrites of an installed block's outer `forward` (or `_old_forward` under offload) are rejected with `RuntimeError` by `quantize()` (`verify_dispatch_wrappers`) and `replace_block_forward()`; `disable_cache`/`remove_quantization_stats` clean up idempotently.

Loading native quantized weights: native cache-dit `QW8A8Linear`, `QW8A16Linear`, `NVFP4*` and `FP6*` store packed `qweight`/`wscales` (and friends) as `persistent=False` buffers — they do **not** appear in `state_dict()` (unlike MXFP4, whose packed tensors are persistent and round-trip through ordinary `state_dict`/`load_state_dict`). Plain `module.load_state_dict(...)` on such a native linear now raises `RuntimeError` (both `strict=True` and `strict=False`, and before any tensor is copied so `assign=True` is protected too) instead of silently leaving `torch.empty`/meta garbage buffers, with two exceptions: inside `load_quantized_component` / `cache_dit.load` (which loads `buffers.safetensors` explicitly), or inside the internal `native_component_load()` context. Always load native quantized checkpoints via `load_quantized_component` or `cache_dit.load`.

```bash
# stable: torchao (change cu130 to cu129 if using CUDA 12.9)
pip install torchao --index-url https://download.pytorch.org/whl/cu130 --upgrade
# nightly: torchao (change cu130 to cu129 if using CUDA 12.9)
pip install --pre torchao --index-url https://download.pytorch.org/whl/nightly/cu130 --upgrade
```

For GPUs with low memory capacity, we recommend using <span style="color:#c77dff;">float8_per_row</span> or <span style="color:#c77dff;">float8_per_block</span>, as these methods cause almost no loss in precision. We also recommend enabling <span style="color:#c77dff;">torch.compile</span> for better performance with quantization. Supported quantization types including:  

  - <span style="color:#c77dff;">float8_per_row</span>: quantize both weights and activations to float8 (dynamic quantization) with rowwise method.  
  - <span style="color:#c77dff;">float8_per_tensor</span>: quantize both weights and activations to float8 (dynamic quantization) with tensorwise method.  
  - <span style="color:#c77dff;">float8_per_block</span>: block-wise quantization weights and activations (dynamic quantization) to float8, which can provide better precision, activations's blocksize: (1, 128), weight's blocksize: (128, 128). Supports CP and TP on both the default PyTorch DTensor path and the explicit native zero-DTensor TP path; `backend="cache_dit"` and SM120 overlap require the native opt-in (`tp_overlap=true` / `tp_sequence_parallel=true`). On the default TorchAO DTensor path, `float8_per_block` skips DTensor+bias layers and does not use `per_tensor_fallback` unless the layer is covered by `float8_per_row` or an explicit `precision_plan`.
  - <span style="color:#c77dff;">float8_weight_only</span>: quantize only weights to float8, keep activations in full precision.  

Here are some examples of how to use quantization with cache-dit. You can directly specify the quantization config in the <span style="color:#c77dff;">enable_cache</span> API.

```python
import cache_dit
from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig

# quant_type: float8_per_row, float8_per_tensor, float8_per_block, float8_weight_only, 
# int8_per_row, int8_per_tensor, int8_weight_only, int4_weight_only, etc.
# Pass a QuantizeConfig to the `enable_cache` API.
cache_dit.enable_cache( 
  pipe, cache_config=DBCacheConfig(), # w/ default
  parallelism_config=ParallelismConfig(ulysses_size=2),
  quantize_config=QuantizeConfig(quant_type="float8_per_row"),
)
```

Users can also specify different quantization configs for different components. For example, quantize the <span style="color:#c77dff;">transformer</span> to <span style="color:#c77dff;">float8_per_row</span> and the <span style="color:#c77dff;">text encoder</span> to <span style="color:#c77dff;">float8_weight_only</span>. Text encoders accept the online FP8 types, `float8_weight_only`, INT8/INT4 weight-only types, and `nvfp4_weight_only` (native NVFP4 weight-only needs `backend="cache_dit"`, BF16 weights, and an SM120 GPU; `AUTO` still routes plain `nvfp4_weight_only` to TorchAO). `fp6_weight_only` and `mxfp4_weight_only` remain transformer-only: FP6 weight-only currently dequantizes to BF16 and calls `F.linear` instead of a native weight-only collective, so it has no dedicated text-encoder path. Native quantization replaces quantized `nn.Linear` layers with cache-dit wrapper modules that do not expose a `.weight` attribute, so a text encoder whose Transformers `forward` reads a projection's `.weight` directly (some T5 dense layers do this for a dtype cast) cannot run native text-encoder quantization; keep such an encoder unquantized or use a non-native backend.

```python
import cache_dit
from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig

cache_dit.enable_cache( 
  pipe, cache_config=DBCacheConfig(), # w/ default
  parallelism_config=ParallelismConfig(ulysses_size=2),
  quantize_config=QuantizeConfig(
    components_to_quantize={
      "transformer": {
        "quant_type": "float8_per_row",
        "exclude_layers": ["embedder", "embed"],
      },
      "text_encoder": {
        "quant_type": "float8_weight_only",
        "exclude_layers": ["lm_head"],
      }
    }
  ),
)
```

Each per-component mapping is expanded into an independent config whose mutable fields (`exclude_layers`, `repeated_blocks`, `precision_plan`, `svdq_kwargs`, `fp4_kwargs`, `auto_precision`, `observer`) never share state with sibling components or with the source config, and unknown override keys raise `ValueError` instead of being silently ignored.

Or, directly call the <span style="color:#c77dff;">quantize</span> API for more fine-grained control.

```python
import cache_dit
from cache_dit import QuantizeConfig

cache_dit.quantize(
  pipe.transformer, 
  quantize_config=QuantizeConfig(quant_type="float8_per_row"),
)
cache_dit.quantize(
  pipe.text_encoder, 
  quantize_config=QuantizeConfig(quant_type="float8_weight_only"),
)
```

Please also enable <span style="color:#c77dff;">torch.compile</span> for better performance with quantization.

```python
import cache_dit

cache_dit.set_compile_configs()
pipe.transformer = torch.compile(pipe.transformer)
pipe.text_encoder = torch.compile(pipe.text_encoder)
```

Users can set <span style="color:green;">exclude_layers</span> in <span style="color:#c77dff;">QuantizeConfig</span> to exclude some sensitive layers that are not robust to quantization, e.g., embedding layers. Layers that contain any of the keywords in the<span style="color:green;">exclude_layers</span> list will be excluded from quantization. For example: 

```python
import cache_dit
from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig

cache_dit.enable_cache( 
  pipe, cache_config=DBCacheConfig(), # w/ default
  parallelism_config=ParallelismConfig(ulysses_size=2),
  quantize_config=QuantizeConfig(
    quant_type="float8_per_row",
    exclude_layers=["embedder", "embed"],
  ),
)
```
By default, <span style="color:green;">quant_type="float8_per_row"</span> for better precision. Users can set it to "float8_per_tensor" to use per-tensor quantization for better performance on some hardware.

`QuantizeConfig.exclude_layers` replaces the list (an empty list excludes nothing). The CLI/YAML
`exclude_layers` option is additive instead: a non-empty value keeps the default table
(`embedder`, `embed`, `modulation`, `mod`) and appends the entered patterns in order without
duplicates. Omit the key to keep the defaults, or pass an explicit empty value
(`--quantize-config ... exclude_layers=`, YAML `exclude_layers: []`) for the empty set. The CLI
arguments and `LaunchConfig.cache_kwargs()` share this normalization. Model-specific CLI exclusion
hooks (MiniMax-H3, MiniMax-H3-Image, P-Image-OSS, FastH3, Pika-H3-Flex, and the MiniMax-H3 convert
path) still apply after option parsing and keep their protection patterns, so an explicit empty
`exclude_layers=` does not remove those model defaults.

## NVFP4 Quantization

Cache-DiT provides an online NVFP4 W4A4 path on SM120 through
`QuantizeConfig(quant_type="nvfp4", backend="cache_dit")`:

```python
import cache_dit
from cache_dit import QuantizeConfig

cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="nvfp4", backend="cache_dit"),
)
```

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config quant_type=nvfp4,backend=cache_dit --compile-config 'transformer'
```

The cache-dit path provides online NVFP4 W4A4 inference: each weight is
quantized once, while activations are quantized at runtime. It is intended for
SM120 GPUs and supports the FLUX production shapes.

The two implementations do not use the same quantization recipe. Cache-DiT
uses a per-row activation and per-output-channel weight FP32 global scale on top
of the per-16 UE4M3 block scale. TorchAO uses a dynamic per-tensor global scale
and MSLK Triton quantization. Do not use cross-backend output differences as a
kernel correctness gate; compare each backend against its own dequantized
reference.

Requirements and limits:

- Both weight and activation must be BF16. Non-aligned Linear shapes are
  supported through automatic padding and output slicing. For best performance,
  prefer `in_features % 256 == 0` and `out_features % 128 == 0`, which avoids
  padding copies.
- `calibrate_fn` is not supported. A serialized checkpoint can still be served with
  TP: the packed weights are dequantized, sharded, and re-quantized per rank.
  `python3 -m cache_dit.convert --quantize-config 'nvfp4,backend=cache_dit'` serializes the
  packed native weights into a complete pipeline checkpoint. The lower-level
  `QuantizeConfig(serialize_to=...)` spelling remains SVDQ-only.
- `AUTO` still routes plain `nvfp4` to TorchAO; only an explicit `backend="cache_dit"`
  selects the native path.
- Native `nvfp4_weight_only` uses the same two-level NVFP4 weight storage as
  W4A4 but keeps BF16 activations and runs a native SM120 CUTLASS weight-only
  collective that decodes the packed E2M1 weights and UE4M3 block scales inside
  the mainloop; no dense BF16 weight is materialized. It requires
  `backend="cache_dit"` explicitly; `AUTO` keeps TorchAO for `nvfp4_weight_only`.
- Online native NVFP4 (`nvfp4` and `nvfp4_weight_only` with `backend="cache_dit"`)
  supports both the default PyTorch DTensor TP (`tp=N` with `tp_overlap=False`)
  and the native zero-DTensor TP (`tp_overlap=True` or `tp_sequence_parallel=True`).
  Under default DTensor TP, the TP plan shards weights and biases into `DTensor`
  shards first; `quantize_fp4` then quantizes each rank's local `Shard(0)`,
  `Shard(1)`, or `Replicate` shard into `NVFP4ShardLinear` or
  `NVFP4WeightOnlyShardLinear` (plain `NVFP4Linear` when the mesh size is 1) via
  `quantize_fp4_linear` in `quantization/native_shard.py`. Those wrappers run
  local NVFP4 GEMMs with explicit collectives and no DTensor hooks: rowwise
  slices full-width inputs into local `ceil(full_in / tp)` chunks (passing through
  already-local inputs of width `full_in / tp`), runs the local GEMM without bias,
  `all_reduce` sums across the TP group, and then adds `bias` (and optional fused
  activation for W4A4, applied after bias; weight-only layers reject fused
  `activation` with `ValueError`). Rowwise layers always produce replicated
  outputs (`output_replicate` is ignored on the rowwise branch). Non-rowwise
  layers unwrap the input (all-gathering it only if its last dim differs from
  `full_in_features`) and all-gather the output only when the layer is column-wise
  (`Shard(0)`) and the planner's `output_replicate` flag is set. The
  `input_replicate` flag is recorded for completeness but input slicing follows
  this width heuristic.
- Online versus checkpoint TP: online quantization is what
  `cache_dit.generate --parallel-config tp=N --quantize-config 'nvfp4,backend=cache_dit'`
  (with default `tp_overlap=false`) uses — it shards the BF16 `DTensor` weights
  first and then quantizes each local shard on every rank. This differs from
  reloading a serialized native NVFP4 checkpoint under TP, which dequantizes
  packed weights to BF16, shards them, and re-quantizes the local shards.
- TP placement and divisibility limits: only 1-D `Shard(0)`, `Shard(1)`, and
  `Replicate()` weight placements are supported; `Shard(2)`, `_StridedShard`,
  and multi-axis mesh placements are skipped. Column-wise (`Shard(0)`) layers
  whose full `out_features` is not divisible by `tp` are also skipped (so output
  all-gather never sees uneven local chunk sizes).
- TP numerics: rowwise layers quantize weights and activations on local K-slices,
  so their outputs are approximate relative to single-GPU NVFP4 rather than
  bit-exact; column-wise shards quantize complete K rows and keep the same per-row
  weight scales as single-GPU quantization.
- TP fused-MLP and observer limits: `fp4_fused_mlp=True` supports native zero-DTensor TP
  Col/Row pairs (`ColumnParallelLinear`/`RowParallelLinear`) on non-sequence-parallel layouts,
  including non-SP `tp_overlap=true`, and on `tp_sequence_parallel=true` without overlap. It
  still raises `ValueError` when any target is a legacy TP-sharded layer (a `DTensor` weight on
  a mesh of size > 1); native pairs with unsupported layouts, mixed quantization formats, or
  sequence-parallel layouts combined with TP overlap are skipped and counted in
  `_fp4_fused_mlp_skipped` (`tp_layout_mismatch`, `tp_overlap_active`, `mixed_quant_format`),
  and a run with zero fused targets raises listing those reasons. `QuantizeObserver` raises
  `NotImplementedError` whenever the module contains any `DTensor` weight on a mesh of size > 1
  (even on layers excluded from quantization, because observer reference capture walks all
  linears). The legacy DTensor fused-MLP rejection and the observer rejection fail before
  `observer.capture_references` and before any layer is replaced.
- TP serialization and re-sharding limits: applying runtime TP densification or
  TP re-sharding to modules that already contain TP local-shard native layers
  (`dequantize_native_weights` in `quantization/native_shard.py`) raises
  `ValueError` instead of re-sharding local slices. `save_quantized_component`
  now also refuses TP-sharded weights (`TensorParallelLinear`, `TpShardLinearMixin`,
  `_tp_spec`/`_cache_dit_tp_spec` with `tp_size > 1`, or `DTensor` parameters/buffers on
  a mesh of size > 1) before creating any output directory, raising `ValueError`
  unless an explicit `tp_plan` or `allow_tp_shards=True` is given.
  `save_quantized_pipeline` checks the same condition in a dedicated preflight loop
  before the write loop writes any `config.json` or manifest (and passes
  `allow_tp_shards` only for components listed in `sharded_components` when
  `tp_size > 1` — baked TP export derives `sharded_components` from `tp_plans`).
  To build an offline TP checkpoint,
  convert on one GPU first and reload with TP (the densify → shard → re-quantize
  path above), or use baked TP export.

### NVFP4 Weight Scale Search

Native NVFP4 (`nvfp4` and `nvfp4_weight_only` with `backend="cache_dit"`) accepts
an offline weight-packing option through `fp4_kwargs`:

```python
config = QuantizeConfig(
  quant_type="nvfp4",
  backend="cache_dit",
  fp4_kwargs={"weight_scale_search": "4o6"},
)
```

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config 'nvfp4,backend=cache_dit,fp4_kwargs=weight_scale_search=4o6'
```

`weight_scale_search` selects how the weight block scales are chosen once at
quantization time:

- `rtn` (default): the CUDA kernel's round-to-nearest block scale with a
  `row_amax / 2688` global scale. Packing takes ~0.40s for FLUX.1-dev.
- `4o6` (Four Over Six): each 16-value scale group picks the lower-MSE block
  scale between `M=6` (`block_amax / 6`) and `M=4` (`block_amax / 4`), with a
  `row_amax / (6 * 256)` global scale. The `M=4` scale code then peaks at
  `384 <= 448`, the largest finite UE4M3 value, so no scale overflows and the
  activation quantizer/GEMM path is unchanged. Packing takes ~2.67s for
  FLUX.1-dev (one-time offline cost).

On FLUX.1-dev (496 target linears, 11.85B parameters, fixed 5-timestep velocity
relative L2 against BF16), `weight_scale_search="4o6"` reduced weight error from
`0.09449` to `0.08601` and single-step velocity error from `0.10519` to
`0.09888` (-6.0%) with zero runtime overhead. A continuous MSE block-scale
search was also measured: weight error `0.08106` but only -3.04% velocity error
at ~159s packing time, so it is intentionally not exposed.

`fp4_kwargs` only changes the packed `wscales` / `wglobal_scales` bytes.
Inference uses the same `NVFP4Linear` / `NVFP4WeightOnlyLinear` kernels, and
component checkpoints record `weight_scale_search` in both `quantize_config` and
each `native_layers` entry, so loading replays the stored bytes without re-running
the search and matches online quantization bit-for-bit. It works with W4A4,
weight-only, `fp4_fused_mlp`, and both TP paths. `fp4_kwargs` is rejected for
non-NVFP4 or non-`cache_dit` configurations.

### Native FP8 / NVFP4 Weight-only

The native cache-dit backend supports weight-only FP8 and NVFP4 operators:
weights are stored quantized while activations remain BF16. Both require an
explicit `backend="cache_dit"` and an SM120 GPU; `AUTO` keeps routing those
quant types to TorchAO.

- `float8_weight_only` stores each weight with the per-output-channel E4M3
  recipe and evaluates BF16 activations with a native SM120 CUTLASS weight-only
  collective that decodes E4M3 weight fragments inside the mainloop and applies
  the FP32 per-output-channel scale and bias in the epilogue.
- `nvfp4_weight_only` stores the two-level NVFP4 weight format (per-output
  FP32 global scale plus UE4M3 per-16 block scales) and evaluates BF16
  activations with a native SM120 CUTLASS weight-only collective that decodes
  packed E2M1 weight fragments and block scales inside the mainloop and applies
  the FP32 global scale and bias in the epilogue.

Both kernels read the quantized weights directly, so no dense BF16 weight tensor
is materialized on every forward. Non-aligned Linear shapes and native
checkpoint serialization/TP reload reuse the same native metadata paths as the
W8A8/W4A4 backends. Structural `fp8_fused_mlp` / `fp4_fused_mlp` passes are not
enabled for weight-only configurations. Row-wise native weight-only layers
support SM120 `tp_overlap` AllReduce on TP2/TP4 (their GEMM chunks reuse the
existing weight-only CUTLASS launchers; overlap vs non-overlap outputs match).

```python
import cache_dit
from cache_dit import QuantizeConfig

cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="float8_weight_only", backend="cache_dit"),
)
cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="nvfp4_weight_only", backend="cache_dit"),
)
```

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config 'float8_weight_only,backend=cache_dit' --compile-config 'transformer'
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config 'nvfp4_weight_only,backend=cache_dit' --compile-config 'transformer'
```

### Native NVFP4 Fused MLP

Set `QuantizeConfig(fp4_fused_mlp=True)` or pass `--quantize-config fp4_fused_mlp=true` with
`backend=cache_dit` to enable structural GELU and SwiGLU fusion after
online NVFP4 module replacement. The option is disabled by default and is
rejected for TorchAO, SVDQ, and native FP8 configurations.

```python
config = QuantizeConfig(
  quant_type="nvfp4",
  backend="cache_dit",
  fp4_fused_mlp=True,
)
cache_dit.quantize(pipe.transformer, config)
```

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config quant_type=nvfp4,backend=cache_dit,fp4_fused_mlp=true --compile-config 'transformer'
```

The supported structures match native FP8: standard diffusers FeedForward with
exact or tanh GELU, single-stream `proj_mlp -> GELU -> concat` blocks such as
FLUX, and SwiGLU with either separate value/gate projections or one half-split
projection. Logs report each pass's target count; enabling the option with no
supported target raises an error.

`fp4_fused_mlp` also supports native zero-DTensor TP (`ColumnParallelLinear` feeding
`RowParallelLinear`) for the same GELU FeedForward and SwiGLU structures: non-SP
`tp_overlap=true` runs the pre-quantized `gc_tp_nvfp4_gemm_allreduce` overlap path on the
rowwise layer, and `tp_sequence_parallel=true` without `tp_overlap` runs the sequence
all-gather/reduce-scatter path with `leading_shape` taken from the actual `up` output.
Single-stream `proj_mlp -> GELU` blocks are plain-only under TP (same as FP8), sequence-parallel
pairs combined with `tp_overlap` are skipped as `tp_overlap_active`, layout mismatches as
`tp_layout_mismatch`, and legacy PyTorch DTensor TP shards are rejected. `auto_precision` keeps
its own preflight rejection for fused passes with native TP wrappers.

For GELU, the first GEMM applies its level-1 scales, bias, and activation in the
CUTLASS EVT. The second layer still computes its original row global scale and
per-16 block scales, so this path does not claim dense-store elimination. For
SwiGLU, the next layer's producer computes `value * silu(gate)`, both scale
levels, and E2M1 packing without materializing a separate gated BF16 tensor.
The producer retains BF16 SiLU/multiplication rounding under eager execution,
full-graph compile, and CUDA Graph capture. `torch._scaled_mm` has no public
activation epilogue, so activation with `use_native=False` raises explicitly.

## MXFP4 Weight-only Quantization

Cache-DiT ships a native MXFP4 (OCP Microscaling: E2M1 payload with one E8M0
biased-exponent scale per group of 32 elements along K) weight-only path. It
targets accelerators where torchao's BlockWise-1x32 `torch._scaled_mm` MX path is
unavailable or broken, and where NVFP4's Blackwell-class tensor cores do not
exist. Weights are packed once at load time; activations stay in the model dtype
and every layer dequantizes its 4-bit payload and calls `F.linear`, so the
runtime cost is one bandwidth-bound dequant pass over the (4x smaller) packed
weights. `--compile-config 'transformer'` fuses that pass into the GEMM and keeps the memory
footprint at the packed size.

```python
import cache_dit
from cache_dit import QuantizeConfig

cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="mxfp4_weight_only"),
)
```

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config quant_type=mxfp4_weight_only --compile-config 'transformer'
```

Requirements and limits:

- Only the MX dtypes shipped by PyTorch >= 2.6 (`torch.float4_e2m1fn_x2`,
  `torch.float8_e8m0fnu`) are required. The `_C_ops` CUDA extension is not
  involved, so this path also runs on CPU (slow reference path) and on backends
  without NVFP4 tensor cores.
- `in_features` must be a multiple of `mxfp4_block_size` (32, the only
  spec-compliant value). Layers that do not qualify are skipped; a run that packs
  no layer raises instead of returning an unquantized module.
- Weight-only: activations are not quantized, so `mxfp4_weight_only` is the only
  public MXFP4 type (there is no W4A4 `mxfp4` entry, unlike `nvfp4`); select it with
  `--quantize-config quant_type=mxfp4_weight_only`.
- Online-only: `calibrate_fn`, `serialize_to`, `precision_plan`, and MXFP4
  checkpoint loading/serialization are not supported. Online pure-local TP
  quantization is supported on the explicit native zero-DTensor TP runtime
  (`tp_overlap=true` / `tp_sequence_parallel=true`, each rank packs its local
  `TensorParallelLinear` shard directly); on the default PyTorch DTensor TP path
  MXFP4 refuses DTensor weights, skips those layers, and raises if no layer is
  quantized.
- `mxfp4_quantize_device` (`auto`/`cpu`/`cuda`, or `--quantize-config mxfp4_quantize_device=...`)
  selects where the one-time packing math runs. `auto` packs on the current
  accelerator when one is available and falls back to the weight's device; the
  packed buffers always return to the weight's own device, so quantization never
  moves a module.
- `MXFP4Linear` supports device moves but not dtype casting of the packed
  payload: `.to(dtype)`/`.half()` keep the fp4 payload verbatim and only recast
  the bias, which drives the dequant output dtype.

Measured cost and quality (FLUX.1-dev, 1024x1024, 28 steps, seed 0, single
RTX PRO 5000 72GB, identical initial noise for every run):

| Configuration | Latency | Peak memory | PSNR vs bf16 | SSIM vs bf16 |
|:---|:---|:---|:---|:---|
| bf16 eager | 16.99 s | 33.82 GiB | - | - |
| bf16 + `--compile-config 'transformer'` | 14.88 s | 33.82 GiB | 27.11 (compile floor) | 0.9620 |
| `mxfp4_weight_only` eager | 36.39 s | **17.75 GiB** | 16.25 | 0.7710 |
| `mxfp4_weight_only` + `--compile-config 'transformer'` | 15.38 s | **17.75 GiB** | 16.01 | 0.7610 |

Read the two floors together with the numbers: repeating one configuration is
bit-identical (PSNR = inf), while `torch.compile` alone already moves the bf16
output by 27.11 dB / 0.9620. The 16 dB / 0.77 MXFP4 gap is therefore the 4-bit
weight cost, not measurement drift. Weight-only at 4 bits buys a 47% peak-memory
cut for a detail-level quality loss (thin high-frequency structures smooth out);
it is not a lossless drop-in.

Packing, not inference, is where the device matters: the same 494 FLUX layers
take ~7 s from a CPU-resident transformer with `mxfp4_quantize_device="auto"`
versus ~11 min when packing on CPU. Reproduce the operator numbers with
`python3 -m bench.kernels.bench_mxfp4`.

## Regional Quantization

Cache-DiT also supports <span style="color:green;">regional quantization</span>, which allows users to quantize only the repeated blocks in a transformer. This can be useful for better balancing the <span style="color:#c77dff;">precision</span> and efficiency. Users can specify the blocks to be quantized via the <span style="color:green;">regional_quantize</span> and <span style="color:green;">repeated_blocks</span> arguments in <span style="color:#c77dff;">QuantizeConfig</span>. For example, to quantize repeated blocks of the Flux2's transformer:

```python
import cache_dit
from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig

cache_dit.enable_cache( 
  pipe, cache_config=DBCacheConfig(), # w/ default
  parallelism_config=ParallelismConfig(ulysses_size=2),
  quantize_config=QuantizeConfig(
    quant_type="float8_per_row",
    # Default (True), only quantize the repeated blocks in transformer if the repeated_blocks is 
    # specified. If set to False, the whole transformer will be quantized.
    regional_quantize=True, 
    # Specify the block names for the transformer, cache-dit will automatically find the repeated 
    # blocks and quantize it inplace. The block names can be found in the model architecture, e.g., 
    # for FLUX.2, the block name is "Flux2TransformerBlock" and "Flux2SingleTransformerBlock".
    repeated_blocks=['Flux2TransformerBlock', 'Flux2SingleTransformerBlock'],
    # repeated_blocks will be detected automatically from diffusers' transformer class, namely:
    # default repeated_blocks = transformer._repeated_blocks if exists, else None (quantize 
    # the whole transformer.
  ),
)
```

## FP8 Per-Tensor Fallback

The <span style="color:green;">per_tensor_fallback</span> option in Cache-DiT's quantization configuration allows users to enable a fallback mechanism for layers that do not support float8 per-row quantization on the default PyTorch DTensor TP path. This is particularly useful in scenarios where tensor parallelism is applied, and certain layers (e.g., those applied with `RowwiseParallel` producing DTensor weights) may encounter memory layout mismatch errors when quantized to float8 per-row. On the explicit native zero-DTensor TP path (`tp_overlap=true` or `tp_sequence_parallel=true`), TP layers hold plain contiguous local `nn.Linear` modules, so TorchAO `float8_per_row` and `float8_per_block` quantize all TP layers directly and `per_tensor_fallback` has no effect.

When <span style="color:green;">per_tensor_fallback</span> is set to True, if a TP rowwise layer cannot be quantized with the requested per-row layout (for example a `RowwiseParallel` DTensor layer whose layout `torch._scaled_mm` cannot accept), it automatically falls back to float8 per-tensor quantization instead of raising an error. The fallback only applies to legacy DTensor layers recorded as TP `_rowwise_layers` on the default TP path when the base type is `float8_per_row` or when an explicit `precision_plan` is present, and with `regional_quantize=True`; plain `float8_per_block` is not covered by this fallback, and skipped layers outside those conditions stay unquantized with a warning. This ensures that the quantization process can continue smoothly without interruption, while still providing the benefits of reduced precision for supported layers.  

To enable this feature, simply set the <span style="color:green;">per_tensor_fallback</span> flag to <span style="color:#c77dff;">True (default)</span> in the <span style="color:#c77dff;">QuantizeConfig</span> when calling the <span style="color:#c77dff;">enable_cache</span> API. Only support for float8 quantization for now. For example:

```python
import cache_dit
from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig

cache_dit.enable_cache( 
  pipe, cache_config=DBCacheConfig(), # w/ default
  parallelism_config=ParallelismConfig(tp_size=2),
  quantize_config=QuantizeConfig(
    quant_type="float8_per_row",
    # Must be True to enable fp8 per-tensor fallback.
    regional_quantize=True, # default, True.
    repeated_blocks=['Flux2TransformerBlock', 'Flux2SingleTransformerBlock'],
    # Enable fallback to float8 per-tensor quantization, default to True
    # for better compatibility for layers that do not support float8 per-row 
    # quantization, e.g., layers with RowwiseParallel applied in tensor parallelism.
    per_tensor_fallback=True, 
  ),
)
```

With fallback disabled, cache-dit skips layers that do not support `float8_per_row` quantization and logs a warning for them; fewer layers are quantized and performance degrades (for example, `quantize 88 layers, skip 56 layers`). With `per_tensor_fallback=True` (the default), those layers fall back to `float8_per_tensor` quantization instead (`quantize 144 layers, skip 0 layer`). Use `per_tensor_fallback=false` in `--quantize-config` to evaluate the no-fallback behavior on the default DTensor TP path; native zero-DTensor TP ignores the flag.

## (Hybrid) Precision Plan

The <span style="color:green;">precision_plan</span> option in <span style="color:#c77dff;">QuantizeConfig</span> allows users to specify different quantization types for matched layer-name patterns. It is useful when you want better control of the accuracy and performance trade-off for attention sub-layers (for example, keep <span style="color:#c77dff;">to_k/to_v</span> in <span style="color:#c77dff;">float8_per_row</span> while using <span style="color:#c77dff;">float8_per_tensor</span> for <span style="color:#c77dff;">to_q/to_out</span>). Please note:

- Layers not matched by <span style="color:green;">precision_plan</span> continue to use the base <span style="color:#c77dff;">quant_type</span>.
- <span style="color:green;">precision_plan</span> is independent of <span style="color:#c77dff;">regional_quantize</span> on the TorchAO backend. With `regional_quantize=False` (or when a model has no `_repeated_blocks` and no explicit `repeated_blocks` while `regional_quantize=True`), the plan applies across the whole module — setting `regional_quantize=False` never drops the plan (when the fallback from `regional_quantize=True` happens, a warning notes that `precision_plan` still applies). With `regional_quantize=True` and resolved repeated blocks, the plan is applied per repeated block as before.
- <span style="color:green;">precision_plan</span> does not accept `bf16` values (rejected both by the CLI parser and by `QuantizeConfig.__post_init__`); use `exclude_layers` to keep specific layers in BF16. TorchAO plans select from the TorchAO quant types (`float8_per_row`, `float8_per_tensor`, `float8_per_block`, `float8_weight_only`, `nvfp4`, `nvfp4_weight_only`, `int8_*`, `int4_weight_only`); single-family native FP8 plans use native FP8 types (`float8_per_row`, `float8_per_tensor`, `float8_per_block`, `float8_weight_only`) and single-family native NVFP4 plans use native NVFP4 types (`nvfp4`, `nvfp4_weight_only`). For `backend="cache_dit"`, a plan may also mix native FP8 and native NVFP4 types (for example base `nvfp4` with `attn.to_q: float8_per_row`): the unified native router partitions eligible linears by exact full layer name and invokes each native family independently, recording per-family `_fp8_quantized_layers` / `_fp4_quantized_layers` metadata. Patterns use longest-match priority; equal-length patterns with different types for one layer raise `ValueError` before any layer is mutated on every native path (single-family FP8/NVFP4, the unified mixed router and streaming conversion), and this conflict check runs before `exclude_layers`/`filter_fn` can hide the layer; equal-length patterns that resolve to the same type are not conflicts. Unmatched patterns log a warning. Validation layering: `QuantizeConfig.__post_init__` checks non-empty string patterns/types and rejects `bf16`, the CLI caster additionally enforces the cross-backend whitelist above, and each quantization backend validates its own supported plan values when `quantize` runs.
- Native (`backend="cache_dit"`) `precision_plan` patterns also accept two opt-in forms: `@pattern` uses case-sensitive `fnmatch.fnmatchcase` glob matching (supported in both `--quantize-config` strings and mapping/Python dicts; in string form the glob body must not contain `,`, `+` or `:`), and `=pattern` uses `re.fullmatch` regular-expression matching (recommended only via mapping/YAML/Python dict; regexes containing `,`, `+` or `:` must use the mapping form because `--quantize-config` strings split on those separators, though a simple delimiter-free `=to_q` string also works). Empty `@`/`=` bodies and invalid regexes raise `ValueError` before any layer is mutated, patterns without an `@`/`=` prefix keep the original substring matching (no implicit globbing from `*`/`?`/`[`), and longest-match priority plus equal-length conflict detection compare the raw key string length including the prefix character. TorchAO plans still use plain substring matching only: an `@`/`=` key on `backend="torchao"` is treated literally and usually matches no layers (falling back to the base `quant_type`) instead of raising.
- `exclude_layers` keeps priority over `precision_plan` (the plan never re-enables an excluded layer), and both the default exclude substrings (`embedder`, `embed`, `modulation`, `mod`) and custom exclusions apply first. When an explicit `precision_plan` pattern matches only layers removed by `exclude_layers` or `filter_fn`, quantization logs an aggregated warning naming those patterns and the exclusion source instead of silently dropping the plan; single-family native FP8/NVFP4 summary logs report `skipped` and `excluded` counts separately and include per-type counts when a plan changes types.
- When `precision_plan` mixes quantization formats inside an MLP block (for example `float8_per_row` on gate/up and `float8_weight_only` on `linear_2`/`proj`) together with `fp8_fused_mlp=True` or `fp4_fused_mlp=True`, mixed-format MLP pairs cannot share a fused producer and are skipped by the fused pass rather than mispaired. Skip counts are recorded per pass (including `mixed_quant_format`) on `module._fp8_fused_mlp_skipped` / `module._fp4_fused_mlp_skipped` (and cleaned by `remove_quantization_stats`); `per_row` + `per_block` both quantize activations and still fuse together. If zero targets remain fusible, both `fp8_fused_mlp` and `fp4_fused_mlp` raise `ValueError` listing the skipped candidate reasons; if only some MLP candidates are skipped for `mixed_quant_format`, quantization still completes and logs a warning reporting the mixed-format skip count so the partial fusion is not silent.
- <span style="color:green;">precision_plan</span> is compatible with <span style="color:#c77dff;">per_tensor_fallback</span> on the default DTensor TP path. If a selected plan type is not supported by a specific layer/hardware path (case: rowwise tensor parallel is used and the basic quantize type is float8_per_row), fallback logic still works automatically when enabled. Native zero-DTensor TP quantizes local layers directly. Under TorchAO TP, shape-based skips (`% 16` divisibility / minimum size for NVFP4 and `float8_per_block`) are evaluated rank-uniformly across all TP ranks' local shard shapes so ranks never disagree on which layers are quantized.

For example: (FLUX.2-Klein-9b-kv)

```python
import cache_dit
from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig

cache_dit.enable_cache(
  pipe,
  cache_config=DBCacheConfig(),
  quantize_config=QuantizeConfig(
     # Default type for unmatched layers in transformer.
    quant_type="float8_per_row",
    regional_quantize=True,
    repeated_blocks=['Flux2TransformerBlock', 'Flux2SingleTransformerBlock'],
    precision_plan={
      "attn.to_q": "float8_per_tensor",  # match: **attn.to_q**, best performance.
      "attn.to_k": "float8_weight_only", # match: **attn.to_k**, best precision.
      "attn.to_v": "float8_per_block",   # match: **attn.to_v**, better precision.
      "attn.to_out": "float8_per_row",   # match: **attn.to_out**, better precision.
    },
  ),
)
# Equivalent CLI (note '+' between pairs and ':' inside a pair, never ','):
#   --quantize-config 'float8_per_row,precision_plan=attn.to_q:float8_per_tensor+attn.to_k:float8_weight_only+attn.to_v:float8_per_block+attn.to_out:float8_per_row'
# In a launch YAML `quantize:` section, `precision_plan` accepts either the same string or a mapping:
#   quantize:
#     quant_type: float8_per_row
#     precision_plan:
#       attn.to_q: float8_per_tensor
#       attn.to_k: float8_weight_only
```
Then, the output summary will show the quantization type for each layer, and users can verify the quantization plan is applied correctly.

```bash
-----------------------------------------------------------------------------------
Quantized        Region: ['Flux2TransformerBlock', 'Flux2SingleTransformerBlock']  |
Quantized Linear Layers: 96    float8_per_row     0 (skipped)                      |
Quantized Linear Layers: 32    float8_per_tensor  0 (skipped)                      |
Quantized Linear Layers: 8     float8_per_block   0 (skipped)                      |
Quantized Linear Layers: 8     float8_weight_only 0 (skipped)                      |
Quantized Linear Layers: 144   (total)                                             |
Skipped   Linear Layers: 0     (total)                                             |
Linear           Layers: 144   (total)                                             |
-----------------------------------------------------------------------------------
```

### Automatic Mixed-Precision Plan (`auto_precision`, v1)

For native `backend="cache_dit"` FP8/NVFP4 configs, `QuantizeConfig(auto_precision={...})`
can choose which role groups stay at a high precision under a parameter budget instead
of writing a `precision_plan` by hand:

```python
config = QuantizeConfig(
  quant_type="nvfp4",              # low-precision base type
  backend="cache_dit",
  regional_quantize=False,
  auto_precision={
    "high_quant_type": "float8_per_row",  # or "bf16" to keep selected groups in BF16
    "budget_ratio": 0.2,                  # fraction of the budget base (see budget_scope)
    "policy": "observer",                 # or "fixed_role" / "gradient"
    "calibration_fn": lambda module: run_calibration_forward(module),
  },
)
cache_dit.quantize(transformer, config)
```

- `auto_precision` requires `backend="cache_dit"` and a native FP8/NVFP4 `quant_type`
  and cannot be combined with `precision_plan` or a quantization `observer`.
- Accepted Python `auto_precision` keys are `enabled`, `high_quant_type`,
  `budget_ratio`, `policy`, `calibration_fn`, `plan_path`, `budget_scope`,
  `score_aggregation`, `allocator` and the four gradient-only keys
  (`gradient_steps`, `gradient_consistency`, `gradient_max_host_bytes`,
  `gradient_max_device_bytes`); unknown keys raise `ValueError` (`calibrate_fn` is
  a `QuantizeConfig` field name, not an `auto_precision` key). `enabled=False`
  (CLI/YAML shorthand: `auto_precision=false` or `auto_precision=enabled=false`)
  turns the planner off and resolves `auto_precision` to `None`.
- Defaults: `policy` is `"replay"` when `plan_path` is given and `"observer"`
  otherwise (`plan_path` with any explicit policy other than `"replay"` is
  rejected, and `policy="replay"` without `plan_path` is rejected).
  `policy="replay"` takes all generation settings from the plan and rejects
  `calibration_fn`, `high_quant_type`, `budget_ratio`, `budget_scope`,
  `score_aggregation`, `allocator` and every gradient-only key when supplied
  alongside it. `fixed_role` and `observer` plans also record the fused-MLP
  switches in `report.execution` (`fp8_fused_mlp`, `fp4_fused_mlp`): replaying
  with a different `fp8_fused_mlp`/`fp4_fused_mlp` value is rejected before any
  layer is replaced, while legacy plans without `report.execution` keep their
  previous replay behaviour. `high_quant_type` defaults to `"float8_per_row"` (allowed:
  `bf16`, `float8_per_row`, `float8_per_tensor`, `float8_per_block`,
  `float8_weight_only`, `nvfp4`, `nvfp4_weight_only`; must differ from the base
  `quant_type`). `budget_ratio` defaults to `0.2` in `[0, 1]` (`0` selects no high-precision
  group, i.e. an explicit all-low plan: `high_layers={}` and `selected_params=0`), and
  `budget_scope` defaults to `"eligible"` (`"eligible"` or `"total"`). For `policy="gradient"`,
  `gradient_steps` defaults to `1` (int >= 1), `gradient_consistency` to `"warn"`
  (`"warn"` or `"error"`), and `gradient_max_host_bytes` and
  `gradient_max_device_bytes` default to `None` (positive integer or `None`).
- `calibration_fn` is a Python-only callable and is required for
  `policy="observer"` and `policy="gradient"` (`fixed_role` and `replay` do not
  run live calibration). Observer callbacks are called without `phase` (a
  required `phase` parameter raises `TypeError`) and support zero-argument,
  single positional, `module=`/`model=` keyword or `**kwargs` forms; gradient
  callbacks must accept keyword `phase` or `**kwargs` because they are invoked
  once per measured phase.
- CLI/YAML (`--quantize-config '...,auto_precision=...'`, YAML and `launch`
  sections) only accepts `policy=fixed_role` and `policy=replay` (or `plan_path`
  without an explicit `policy`, which resolves to `replay`). It rejects
  `calibration_fn`, `policy=observer` (explicitly, or implied by omitting `policy`
  without `plan_path` such as shorthand `auto_precision=true`), `policy=gradient`
  and every gradient-only key, as well as unknown keys, duplicated options, null/empty
  values and boolean or unparsable `budget_ratio` values with `ValueError`
  during option parsing. `allocator` and `score_aggregation` require an observer or
  gradient policy, so they are effectively Python-only as well (`policy=observer` and
  `policy=gradient` are rejected at CLI/YAML parse time); `auto_precision` also needs an
  explicit `quant_type` in the same option group, `backend="cache_dit"` with a native
  FP8/NVFP4 type, and is mutually exclusive with `precision_plan` and `observer`.
  For a launch YAML file, a relative `quantize.auto_precision.plan_path` is tried from
  the current working directory first and rewritten to the sibling file next to the YAML
  when only that one exists; absolute paths and in-memory mappings are kept as written.
  Pass any path containing `,` or `+` through the YAML mapping
  (`quantize.auto_precision.plan_path`): the `--quantize-config` string splits entries on
  `,` and `+`, and the parse error now points to that mapping form.

- Role groups are atomic allocation units: QKV projections (`to_q/to_k/to_v`,
  `add_q/k/v_proj`, `q_proj/k_proj/v_proj`), MLP blocks (`FeedForward` / SwiGLU /
  GEGLU pairs or triples, including FLUX `proj_mlp`+`proj_out`, FLUX.2
  `linear_in`+`linear_out` and `to_qkv_mlp_proj`+`to_out`, and HiDream-style
  SwiGLU `w1`/`w2`/`w3` children of the same module), attention output
  projections (`to_out` or a `to_out.0`/`to_add_out.0` ModuleList entry keep
  the `attn_out` role), and single layers are never split across precisions.
- `policy="observer"` runs the low-precision quantization first with a private
  `QuantizeObserver` session, calls `calibration_fn` (signature `module`/`model` or no
  args), scores each group by `sqrt(sum(sse) / sum(sref))`, and with the default
  `allocator="score"` greedily selects groups in score order (first-fit: a group that
  does not fit is skipped and later groups are still considered). Call the root module
  as `module(...)`; direct `module.forward(...)` bypasses root-step hooks. Every observer
  sample must be attributable to a root-forward step, otherwise calibration fails and
  rolls back. It requires a calibration forward over the quantized transformer
  and snapshots BF16 references on host memory (roughly the model's BF16 weight size),
  so use it as an offline planning step, not for benchmarks. Selected groups are
  re-quantized from those BF16 references.
- `policy="fixed_role"` needs no calibration callback or observer; it selects late-block
  groups first in a deterministic role order under the same budget. Any dotted
  container segment ending in `blocks` or `layers` (for example
  `transformer_blocks`, `single_transformer_blocks`, `double_blocks`,
  `single_stream_blocks`, `double_stream_blocks`, `joint_transformer_blocks`,
  `vace_blocks`, `refiner_blocks`, `blocks` or `layers`) followed by a numeric
  block index places its groups in that block order. CLI/YAML configs
  support `fixed_role` and `replay`; observer and gradient callbacks remain Python-only.
- `budget_scope="eligible"` (the default) computes the budget from groups that can
  actually use the requested high precision. `budget_scope="total"` instead uses all
  low-supported groups. These bases are equal when every low-supported group also
  supports the high type. Native TP budgets use the recorded full weight geometry,
  never the local shard's element count.
- Report fields distinguish the policies: `allocator="fixed_role"` means late-block
  role ordering without scores, while `allocator="score"` uses observer scores.
  `aggregation="weighted"` is the legacy `sqrt(sum(sse) / sum(sref))` aggregation;
  fixed-role uses `aggregation="none"`. Observer runs may instead set
  `score_aggregation="mean"`, `"median"`, or `"max"` to aggregate per-root-forward
  group scores over steps with actual samples; `calibration_steps` records the number
  of observed root forwards. `allocator="density"` ranks additive per-layer mean
  relative-error benefit per parameter (always a per-step mean, independent of
  `score_aggregation`), then compares the first-fit set with the best feasible single
  group using deterministic benefit/cost/name tie-breaking. `score_aggregation` is
  an observer-only Python API field (`policy="gradient"` and `fixed_role` reject
  it), while `allocator` is a Python API field for `policy="observer"` and
  `policy="gradient"` (rejected for `fixed_role`). The default
  `score_aggregation="weighted"` and `allocator="score"` preserve the legacy plan.
  `distributed` records the resolved reduction group: `world_size` is the process world
  size while `group_size` is the selected group (the shared native TP group when the model
  has native TP wrappers, otherwise WORLD), `selection_rank=0`, `statistics` is `local`
  or `global_rank_order_fsum`, `reduction` is `none` or `rank_order_fsum`, `tp_mode` is
  `unsharded`, `native`, `legacy_dtensor` or `replicated`, `parallel_mode` is
  `unsharded`, `tp`, `context_parallel` or `tp_context_parallel`, and `cp_size` records
  the context-parallel degree. Each group row also reports its `statistics` semantics
  (`additive`, `row_partial_heuristic`, `mixed_additive_row_partial` or `not_measured`)
  and its `token_domain` (`token_disjoint`, `replicated` or `unprovable`).
- Calibration signatures and unsupported runtime surfaces are checked before mutation.
  `policy="observer"` live calibration may run under a **pending** cache v2 installer
  (`enable_cache(..., cache_config=DBCacheConfig(mode="v2"), quantize_config=...)`): every
  pending installer is suspended for the calibration callback only, so calibration forwards
  neither install block dispatchers nor begin/finish a cache pass, and the first real
  inference afterwards installs once. The suspension is thread-local and `calibration_fn`
  must run its forwards on the calling thread: a forward from another thread (a background
  pipeline, a producer thread) installs the dispatchers behind the suspension, and
  quantization then fails closed before continuing because the suspended installer is no
  longer pending. Every installer that is no longer pending is released before that error is
  raised (`installed=False`, `released=True`, block forwards restored), so the transaction
  rollback never meets live block dispatchers; a failing release is attached to the original
  error as a note and never masks it. Only pending cache v2 is suspendable: installed cache
  v2, cache v1, compiled wrappers and offload surfaces are still rejected before mutation,
  and fused MLP passes stay fail-closed even for pending cache v2. The cache,
  compile and offload live-calibration surface checks run only for
  `policy="observer"` and `policy="gradient"`; `fixed_role` and `replay` skip that
  live-calibration gate, while `fp8_fused_mlp`/`fp4_fused_mlp` passes remain
  rejected for every policy whenever a live cache/compile/offload surface or a
  `HookRegistry` forward is present. Low-precision conversion,
  calibration, high-precision conversion and fused passes are transactional: a failure
  restores the original module tree and quantization metadata.
- `auto_precision` is mutually exclusive with `precision_plan` and `observer`. Its
  JSON-safe report is stored on `module._auto_precision_result`; exact `high_layers` and
  `low_layers` maps are used instead of feeding generated full names back through
  substring-based `precision_plan` or `exclude_layers`. Only the user's original exclude
  patterns are retained. This also handles FLUX names such as `transformer_blocks...`
  and `single_transformer_blocks...` without cross-matching them.
- Every successful run also stores a versioned exact plan on
  `module._auto_precision_plan`, including model identity (the structural `model.class` plus
  the candidate fingerprint over layer geometry/support: a sibling denoiser with the same
  class and geometry can reuse the plan, while a different class or geometry is rejected),
  per-layer geometry/support metadata, TP mode/size, bias presence, topology and the NVFP4
  packing recipe (`fp4_kwargs.weight_scale_search`, default `rtn`). One rule decides that recipe for
  plan generation, replay and checkpoint restore alike: the base `quant_type` declares it
  even with zero low layers, a high layer declares it only when `plan.high_layers`
  actually names NVFP4, and a configured recipe without any NVFP4 layer in the plan fails
  while the plan is generated instead of being dropped. The same recipe is kept on the
  resulting `_quantize_config`, so replay with the generating config works for every
  budget. `exclude_layers` is recorded in the plan report and replay must pass the same
  patterns (order does not matter), so `4o6` and `rtn` or two exclude sets cannot be
  silently interchanged. On the CLI/YAML, omitting `exclude_layers` while replaying
  inherits the exact recorded patterns; an explicit value (including an explicit empty
  value) is still compared against the plan and fails before any layer is replaced. Native component manifests retain
  this optional `auto_precision` block at manifest version 1 and validate the recorded
  layers against the float shell and actual native layer types without requiring the
  original `filter_fn`. The block is provenance metadata: removing it does not change
  the packed weights, but it also removes this plan-binding validation. Both the report
  and plan are cleared by `remove_quantization_stats`. The broadcast report is bound to
  the exact plan: `high_quant_type` must equal the single native high type of
  `plan.high_layers` (or a known type for an all-low plan), `policy`, `exclude_layers`
  and the numeric report scalars are type-checked and must match the plan's own report
  copy, and S5 derives the high pass from the plan rather than from the report. S5 also
  requires the plan's recorded `fp4_kwargs` to equal the FP4 recipe derived from the plan
  quant types and the config, so the effective quantize config keeps the plan's own recipe.
- The exact plan schema accepts only the 12 known top-level keys (`format_version`
  `1`, `match` `"exact"`, `model`, `low_quant_type`, `high_layers`, `low_layers`,
  `candidate_layers`, `supported_low_layers`, `layer_metadata`, `fp4_kwargs`,
  `topology` and `report`) and rejects unknown keys. Every key except the optional
  `report` and `fp4_kwargs` must be present (`report` must be a JSON object when
  present; an omitted or `null` `fp4_kwargs` normalizes to an object). `model` carries exactly
  `class` and a 64-hex `candidate_fingerprint`; `topology` carries exactly
  `world_size` (a positive integer). `candidate_layers` and `supported_low_layers`
  are non-empty, sorted, duplicate-free string lists, and `supported_low_layers` is
  a subset of `candidate_layers`. `high_layers` and `low_layers` partition
  `supported_low_layers` exactly (disjoint, union equal), every `low_layers` value
  equals `low_quant_type` and every `high_layers` value differs from it (`"bf16"`
  is allowed in `high_layers`). `layer_metadata` is mandatory, maps exactly the
  `candidate_layers` names and gives each entry exactly eight keys:
  `candidate_names`, `num_params`, `weight_shape`, `low_reason`, `high_reason`,
  `shard_mode`, `tp_size` and `has_bias`. The `candidate_fingerprint` SHA-256 covers
  `model_class`, `topology` and, per candidate, `candidate_names`, `num_params`,
  `weight_shape`, `low_reason`, `shard_mode`, `tp_size` and `has_bias`
  (`high_reason` is stored in `layer_metadata` but not hashed). Online
  `validate_auto_precision_plan` checks candidate/support sets, topology,
  fingerprint and recorded `layer_metadata` fields against the target module;
  component checkpoint restore (`validate_auto_precision_plan_snapshot`) binds geometry,
  `candidate_names` and `high_reason` support agreement (boolean, not wording) to the
  float shell without recomputing the fingerprint, warns on extra shell candidates, and
  the checkpoint loader separately checks the native layer map.
- `fp4_kwargs` normalizes to `{"weight_scale_search": "rtn"}` (or `"4o6"`) when the
  plan contains NVFP4 layers and to `{}` when it contains none (a non-empty recipe
  with no NVFP4 layer in the plan is rejected). Public helpers exported from both
  `cache_dit` and `cache_dit.quantization` are `build_auto_precision_plan`,
  `dump_auto_precision_plan` (schema validation plus atomic temp-file `fsync` and
  `os.replace` write), `load_auto_precision_plan` (rejects duplicate JSON keys and
  validates schema without running planning) and `validate_auto_precision_plan`;
  `candidate_fingerprint` and `validate_auto_precision_plan_data` are also exported
  from `cache_dit.quantization.auto_precision_plan`.
- Embedded report re-validation on replay covers every planning policy:
  `_validate_plan_report_for_replay` accepts an omitted, `null` or empty
  `report` (a v1 plan may carry no embedded report), and otherwise re-checks
  every planner field the report records against the exact plan:
  `high_layers`/`low_layers`/`low_quant_type`, `high_quant_type` (an all-low
  plan accepts `bf16` or a known native type), `policy`, `exclude_layers`,
  report scalars, role-group consistency (plan layers only, no overlap, one
  side of the high/low boundary, `selected` matching `high_layers`) and the
  recorded accounting (`total_params`, `selected_params`, `eligible_params`
  and `budget_params` recomputed from the plan layer metadata and
  `budget_ratio`). A gradient report — or any report carrying gradient fields
  — must also pass the bounded gradient schema with `policy == "gradient"`.
  It runs on the S0 broadcast load (`_validate_replay_plan_data`), in
  `prepare_auto_precision_replay` (before the transactional weight snapshot),
  in `execute_auto_precision_plan` and in `_validate_plan_binding` (reached by
  component-manifest plan binding); on the S3 plan/report broadcast
  (`broadcast_plan(..., stage="S3", validate=_validate_plan_payload)`) the
  broadcast report must carry every planner field and equal the plan's
  embedded `report` object.

- Distributed planning is symmetric across the resolved group and keeps every
  single-process guarantee. Group resolution itself runs inside an `S0-bootstrap`
  symmetric stage on the default world group, so a rank with a malformed
  `runtime.tp_group` fails together with the others instead of raising before the
  first collective; every initialized rank must call the planner (or `resolve_context`)
  symmetrically, including when the planning group is a native TP subgroup. The bootstrap
  then gathers every rank's resolved group and validates one partition of the world ranks:
  some ranks staying on the world group while others resolve a subgroup, a group whose
  members disagree about its name, or overlapping/incomplete groups all fail on every rank
  instead of hanging in a later collective. A native TP group that happens to span the whole
  world group stays native and is never folded into the world group, so a rank planning on a
  TP group while its peer plans on the world group is rejected too. A planning
  group smaller than the world group logs a warning for exactly that reason, and a
  deployment that only plans inside a subgroup should initialize its process group with
  an explicit short `init_process_group(timeout=...)` so a missed rank fails fast instead
  of sitting in the bootstrap for the default timeout. After the bootstrap each stage
  validates locally, exchanges one status
  and turns any failure into the same error on every rank, so a failing rank rolls all
  ranks back and no rank commits while another rolls back. Errors name both the
  in-group rank and the global rank once they differ. The S0 fingerprint covers the
  candidate metadata *and* every run-config field that changes planning or execution
  (`quant_type`, high type, policy, budget, `budget_scope`, `score_aggregation`,
  `allocator`, `gradient_steps`/`gradient_consistency` and the two gradient memory
  caps (`None` unless `policy="gradient"`), FP4 recipe, fused-MLP flags and
  `exclude_layers`), so ranks configured
  differently fail symmetrically before any forward, and the accepted plan must still
  match the local `quant_type`. Rank 0 alone selects groups, builds the
  exact plan and report, JSON-validates both and broadcasts them; the other ranks
  schema-validate the received plan and compare their locally recomputed candidate
  fingerprint. Replay reads the plan file on rank 0 only. An initialized world-size-1
  group is valid and skips every collective; statistics are summed with `math.fsum` in
  rank order and never through tensor `all_reduce`.
- Native TP wrappers support `fixed_role`, `replay` and live observer planning. The
  private observer hooks the wrapper's inner `linear` while keeping the wrapper-qualified
  layer name, so column-wise output shards stay additive across ranks. Row-wise inner
  outputs are partial sums, so a group containing them reports
  `statistics="row_partial_heuristic"` (or `mixed_additive_row_partial`) and
  `statistics_notes` states that the reduced score is a local-row-partial sensitivity
  heuristic, not post-collective global error. Sequence-parallel inputs
  (`input_layout="shard_seq"`), pre-quantized all-gather inner linears, active TP overlap
  and replicated shards are rejected before any forward. Native TP support is
  limited to `ColumnParallelLinear` and `RowParallelLinear` wrappers: other
  `TensorParallelLinear` subclasses, legacy `TpShardLinearMixin` layers or
  `_cache_dit_tp_spec`/`_tp_spec` shard metadata raise `NotImplementedError`, and
  `fp8_fused_mlp`/`fp4_fused_mlp` passes cannot be combined with native TP wrappers under
  `auto_precision` (regular quantization supports native TP pairs for `fp8_fused_mlp` and
  `fp4_fused_mlp`).
- Legacy DTensor TP plans support `fixed_role`, `replay` and column-wise live observer
  planning. Transactions snapshot the local CPU shard plus device mesh, placements, global
  shape and stride and restore the original layout, and the recorded `shard_mode`/`tp_size`
  metadata uses the native `colwise`/`rowwise`/`replicate` vocabulary. Row-wise and
  replicated legacy layers fail closed for the live observer (`row_shard_unmeasurable`,
  `replicate_shard_unmeasurable`). A legacy plan may not keep any layer in BF16: quantized
  legacy DTensor shards return plain local tensors and a BF16 DTensor layer cannot consume
  them through `F.linear`, so every `high_quant_type="bf16"` legacy run fails closed in S0
  before any mutation or forward, whatever the layer order and even when the budget would
  select no group. An all-low legacy plan therefore uses a native high type (for example
  `float8_per_row`) together with `budget_ratio=0`, and plans whose high layers use a native
  FP8/NVFP4 type stay fully supported. Only candidate
  weights and biases may stay as `DTensor` parameters; other `DTensor` parameters
  or buffers raise `NotImplementedError`, and candidate weights must use one of the
  1-D `Shard(0)`, `Shard(1)` or `Replicate` layouts.
- Context parallelism keeps token-disjoint statistics additive. Any `cp_output---*` hook in
  the module tree decides per execution graph which layers see gathered tokens, so the
  measured token domain is not statically provable: the report marks those groups
  `token_domain="unprovable"` and the live observer fails closed, while `fixed_role` and
  `replay` stay available. Without any gather hook a CP topology keeps
  `token_domain="token_disjoint"`, and a gather hook without a recorded CP mesh never
  fabricates a `cp_size` above one.

#### Gradient-Attribution Planning (`policy="gradient"`, experimental)

`policy="gradient"` replaces the observer's error statistics with a teacher-forced gradient
attribution: it measures how far each candidate layer's quantized output moves relative to its
own BF16 output, projected onto that layer's output Jacobian. It is **experimental** (see the AP-9
status below), Python-only, and strictly narrower than observer/fixed_role:

- **Python-only.** `policy="gradient"` and its keys `gradient_steps`,
  `gradient_consistency`, `gradient_max_host_bytes` and `gradient_max_device_bytes` are rejected
  in `--quantize-config`/YAML (`config_specs.py`); CLI/YAML still supports only `fixed_role` and
  `replay`. `allocator="score"|"density"` is valid for observer and gradient alike, while
  `score_aggregation` stays observer-only because gradient scores are already per-step means.
  Replay rejects every generation-only key, and every gradient-only key requires
  `policy="gradient"`.
- **Runtime constraints.** Gradient calibration measures exactly three phases of one plain root
  forward, so it only supports a single-rank, unsharded, non-fused native FP8/NVFP4 module whose
  candidates are plain BF16 `nn.Linear` shells. `world_size > 1` (including a resolved native TP
  group), native and legacy DTensor TP, context-parallel output gathers, `cp_size > 1`, the
  pre-quantized all-gather/`forward_quant` path, active TP overlap, `fp8_fused_mlp`/`fp4_fused_mlp`,
  installed cache v2 (including an installer held only through
  `_cache_dit_v2_installer_ref`), cache v1, compiled wrappers, offload, candidate `HookRegistry`
  surfaces and any parameter that already carries a `.grad` all fail closed in S0 before any
  mutation. A single-rank generation is required even in distributed deployments: a gradient plan
  records `topology={"world_size": 1}`, so replaying it under a wider topology is rejected as a
  topology mismatch.
- **Three phases per step.** One gradient step is one `reference` → `quantized` →
  `reference_grad` measurement, and `calibration_fn` is invoked once per phase (signature must
  accept `phase=` or `**kwargs`). It must call the root module exactly once per phase through
  `module(...)`; its return value is ignored, and nested, repeated or direct `module.forward(...)`
  calls fail. The `reference` phase records the root inputs (detached CPU copies plus device, dtype
  and digest) and the CPU/CUDA RNG states; later phases replay those recorded inputs verbatim and
  restore the RNG, so a callback cannot desynchronize the three forwards by generating new inputs
  or consuming randomness. `reference_grad` must run with autograd enabled (no `torch.no_grad()`/
  `torch.inference_mode()` in that phase). The `reference_grad` outputs must match the reference
  outputs (`rel_l2 > 1e-2` fails, `> 1e-3` warns), and every captured source tensor is `_version`
  checked so an in-place mutation of a captured input/output fails closed. Only the candidate
  weights keep `requires_grad=True` during that phase, candidate `.grad` is cleared by a
  post-accumulate hook, and the temporary hooks, flags and graph are always released — after every
  phase (including injected backward failures) no parameter carries a gradient and every original
  `requires_grad` flag is restored.
- **`gradient_steps` versus `phase_forwards`.** `gradient_steps` (default 1) counts three-phase
  measurements, *not* root forwards. `phase_forwards` is therefore `3 * gradient_steps` and the
  report validates that relation. Non-final steps use one low-precision build and finish in BF16;
  the final step rebuilds the low surface a second time (`gradient_builds`) for selection, after
  the BF16 autograd graph and its saved tensors are released. Every low rebuild must match the
  first accepted surface byte-for-byte (`low_fingerprint` over `qweight`/`wscales` for FP8 and
  `qweight`/`wscales`/`wglobal_scales` for NVFP4), and missing packed fields fail instead of
  silently fingerprinting a reduced surface. The transaction restores the BF16 surface repeatedly
  between phases without consuming its snapshots; `commit()` still happens only after the final
  high pass and every failure takes the terminal rollback path, leaving no `.grad`, hooks,
  `requires_grad` flag, half-quantized layer or suspended installer behind.
- **Magnitude scores, diagnostic signs.** Per observed `(layer, step)` the pair contributes
  `signed_dot = <g_l, delta_y_l>` on CPU in float64. `consistency = sum(signed_dot) / 2` per
  signaled step and `signed_benefit_l = mean_over_observed_steps signed_dot_l` retain the sign and
  are **diagnostic only**: selection never consumes them. `score_l = mean_over_observed_steps
  |signed_dot_l|`, and both group `score` and group `benefit` are sums of member-layer magnitude
  scores, so `allocator="score"` ranks by magnitude and `allocator="density"` divides the same
  additive magnitude benefit by parameters. Cross-step sign changes are averaged as magnitudes for
  selection while `consistency` keeps the signs; `aggregation="gradient_step_mean"` records this.
  `signed_dot` with the ideal surrogate gives `consistency = +1` regardless of output count.
- **Consistency window.** `gradient_consistency` is `"warn"` (default) or `"error"`. Outside
  `[0.7, 1.3]` the run logs a warning (or raises with `"error"`); there is no absolute-value
  shortcut and no implicit fallback to the observer. Earlier SM120 smoke runs measured consistency
  around 0.57–0.69, and the AP-9 multi-step S1 folds measured 0.543–0.594 (FLUX) and 0.443–0.495
  (Qwen) — all *below* the default window and therefore triggering the
  warning on real hardware; that is the intended signal that the surrogate no longer explains the
  measured error direction, and the default window is deliberately not widened to hide it.
- **No-signal and unobserved evidence.** A step whose global `S = ||delta_v||^2` is zero, or
  `S <= 1e-12 * ref_norm`, is marked `no_signal`, runs no backward and is excluded from every mean;
  non-finite values fail. If every step is no-signal, or no candidate layer ever observed a
  gradient, calibration fails instead of letting all-zero scores select lexicographic groups. A
  layer with no observed steps is *unobserved*: its group is **ineligible** for promotion
  (`unobserved_gradient`), never zero-score evidence. A layer whose gradient is observed as exactly
  zero stays eligible with score 0. A second call of the same candidate in one root forward, or a
  subset of missing tensor hooks, is reported instead of being silently summed or defaulted.
- **Memory accounting and caps.** `gradient_max_host_bytes` bounds the host calibration stash
  (BF16 weight references, replayed inputs, root output/delta stashes, per-layer
  `x_ref`/`y_ref`/`delta_y`, captured CPU gradients and offloaded saved tensors);
  `gradient_max_device_bytes` bounds each phase's **allocated delta**: per device, the peak CUDA
  `allocated` bytes a phase adds on top of the `allocated` baseline sampled when that phase begins,
  reported and enforced as the maximum over devices (like the raw peaks, never summed across devices;
  `reset_peak_memory_stats` restarts the peak at the currently allocated bytes, so the raw peak
  contains resident weights). Weights that are already resident when the phase starts and
  allocator `reserved` blocks cached by earlier work in the process are therefore not charged to
  the device cap. Both caps are measured at the defined accounting boundaries, after the phase
  ends, and can **not** prevent an arbitrary user callback from over-allocating transiently between
  two measurement points — the caps describe this calibration, not a hard process limit. A device
  cap on a module without any CUDA parameter or buffer fails closed up front instead of silently
  measuring nothing. `report["gradient"]["host_stash"]` is exactly that formula-defined stash
  (`weights + replay + root + saved + sum(x_ref, y_ref, delta_y, grad)`) with a per-stage
  breakdown; it is **not** the process RSS. `process_memory` reports real
  `rss_bytes`/`smaps_rollup_rss_bytes` separately, and `device_peaks` reports the raw per-phase
  `allocated`/`reserved` peaks next to each phase's `allocated_delta` (the capped number, plus the
  aggregate `allocated_bytes`/`allocated_delta_bytes`/`reserved_bytes`) and, next to
  `saved_tensor_bytes`/`saved_tensor_pack_calls` and `calibration_wall_seconds`.
- **Bounded report.** Next to the observer-named fields (`low_quant_type`, `high_quant_type`,
  `high_layers`, `low_layers`, `budget_ratio`, `budget_scope`, `budget_base`, `budget_params`,
  `selected_params`, `total_params`, `eligible_params`, `groups`, `selected`, `exclude_layers`,
  `unsupported_layers`, `ineligible_groups`, `allocator`, `aggregation`, `distributed`,
  `observed_layers`, `statistics_notes`) the gradient report carries `gradient_steps` and
  `phase_forwards` at the top level plus one bounded `gradient` object: `gradient_steps`,
  `phase_forwards`, `gradient_builds`, `no_signal_steps`, `signaled_steps`, `consistency`,
  `consistency_action`, `consistency_window`, `consistency_per_step`, `reference_grad_alignment_rel_l2`,
  `observed_layers`, `observed_layer_steps`, `layer_scores`, `layer_signed_benefits`,
  `layer_observed_steps`, `low_fingerprint`, `saved_tensor_bytes`, `saved_tensor_pack_calls`,
  `pending_v2_installers`, `host_stash`, `process_memory`, `device_peaks` and
  `calibration_wall_seconds`. Aggregate and per-layer evidence only: no per-layer-per-step matrix
  and no tensor is persisted, every group row carries its `score` and additive magnitude `benefit`
  for both allocators, and the broadcast schema validation rejects unknown top-level or gradient
  fields, a `consistency` that is not the mean of `consistency_per_step`, and `groups[].selected`
  flags that disagree with the plan `high_layers`. `report["gradient_steps"]` and
  `report["phase_forwards"]` must equal the gradient block, `phase_forwards == 3 * gradient_steps`,
  `no_signal_steps + signaled_steps == gradient_steps` and `gradient_builds >= gradient_steps`.
- **Replay without callbacks.** A gradient-generated exact plan saves, loads, round-trips through
  component manifests and replays bit-exactly on a matching topology without invoking
  `calibration_fn`, without any phase and without requiring `gradient_steps` on the replay config;
  the replay report keeps the gradient block and the observer-named fields. Because replay copies
  the embedded report into `_auto_precision_result`, every replay path (broadcast validation in
  S0, `prepare_auto_precision_replay`, `execute_auto_precision_plan` and component-manifest load)
  re-validates a gradient report against the same bounded schema and requires its `high_layers`/
  `low_layers` to match the exact plan, so a tampered plan file is rejected before any mutation
  instead of being adopted.
- **Pending cache v2.** As with the live observer, a *pending* cache v2 installer is suspended for
  calibration only, but here the suspension wraps each phase callback (three times per gradient
  step) and is checked to be still pending after calibration: a forward from another thread
  installs the dispatchers behind the thread-local suspension, and quantization releases the
  installer and fails closed before continuing. Installed cache v2, an installer reachable only
  through `_cache_dit_v2_installer_ref`, cache v1, compiled and offloaded surfaces stay rejected.
- **AP-9 gate (measured 2026-12-31 on FLUX.1-dev and Qwen-Image-2.1): overall FAIL.**
  The pre-registered dual-model acceptance campaign ran on Blackwell SM120
  (NVIDIA RTX PRO 5000 72GB Blackwell, integration commit
  `b5b7eeac0484b6d7b9c7cd7626e327ee2550cf50` with clean tracked tree, diffusers
  `0.44.0.dev0`): 3 leave-one-prompt-out folds (`F0`/`F1`/`F2`), 6 held-out cases
  per model (`statistics_n=6`), comparing `gradient_score` against
  `observer_score` (`score` allocator) and `gradient_density` against
  `observer_density` (`density` allocator) at matched parameter budgets
  (`budget_matched=true` in all four cells). The authoritative combined gate in
  `results/results.json` has `gradient_gate.overall == "FAIL"` and all four
  `cell_verdicts == "FAIL"` (`reason = "visual_or_structural_blocker"`; per-model
  `results_<model>.json` files carry `NOT_RUN` for the other model's cells by
  construction and are not gate sources). Decision rules were pre-registered: all
  four cells must pass independently, visual/replay blockers fail a cell first
  (`FAIL` outranks `NOT_COMPARABLE`), no model/allocator pooling and no
  multiplicity correction; fold-specific plans induce within-fold correlation,
  so the six paired differences are resampling units without an independence
  claim. `policy="gradient"` **remains experimental**, defaults stay unchanged
  (`policy="observer"` default in Python, `fixed_role`/`replay` on CLI/YAML), and
  **no quality-superiority claim is made**. Numeric paired improvements below are
  investigation diagnostics only and must not be cited as a gate result.

  | cell (`gradient_*` vs matched `observer_*`) | verdict | mean imp. | aggregate imp. | wins/losses/ties (required wins) | 95% bootstrap CI | sign-test `p` | checks (mean / agg / CI-low / wins) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | `flux:score` | FAIL | 0.06324 | 0.07515 | 5 / 1 / 0 (4) | [-0.01429, 0.15225] | 0.21875 | T / T / F / T |
  | `flux:density` | FAIL | 0.10586 | 0.10996 | 6 / 0 / 0 (4) | [0.05917, 0.14991] | 0.03125 | T / T / T / T |
  | `qwen:score` | FAIL | 0.15424 | 0.15678 | 6 / 0 / 0 (4) | [0.07625, 0.22869] | 0.03125 | T / T / T / T |
  | `qwen:density` | FAIL | 0.08423 | 0.08136 | 5 / 1 / 0 (4) | [0.01772, 0.15099] | 0.21875 | T / T / T / T |

  All four numeric sub-checks passed in three cells (`flux:density`, `qwen:score`
  and `qwen:density`), and `flux:score` passed three of four (failing
  `bootstrap_lower_bound` with CI95 lower bound `< 0`); `flux:score` and
  `qwen:density` also had sign-test `p = 0.21875`. Numeric statistics never
  override the pre-registered visual/structural or replay gates.

  **Image quality and local-diff / visual gate evidence.** `e2e` rendered the six
  mixed/low-precision arms (`all_low`, `fixed_role`, `observer_score`,
  `observer_density`, `gradient_score`, `gradient_density`; 36 candidate PNGs per
  model). `bf16` golden images are the reference assets themselves, and the
  `bf16` policy's `eval` velocity self-check gave `rel_l2_agg == 0.0` on all 6
  cases per model; the two nominal observer secondary arms
  (`observer_score_nominal`, `observer_density_nominal`) run `eval` velocity
  comparison only and never enter `e2e` (`verdict = "SECONDARY_REFERENCE"`, while
  `bf16` rows carry `"REFERENCE"` — the runner's row verdict vocabulary extends
  the gate labels `PASS`/`CONDITIONAL_PASS`/`FAIL` with those two reference
  labels). Note a frozen-runner display artifact: `report.md`'s
  `## Per-model image quality` table prints `inf (bitwise identical)` with
  `inf_rows=0` on the `bf16` and `*_nominal` rows, although their `results.json`
  rows have `psnr=null`, `psnr_inf=false` and `candidate_path=null` because those
  rows produced no `e2e` image; do not read that label as a measured image PSNR
  or an `e2e` bitwise comparison (for `bf16` identity rely on the `eval`
  `rel_l2_agg == 0.0` self-check and the A/A checks below).

  | model / `e2e` arm | PSNR min | PSNR median | PSNR max | SSIM median | `within_all_low_tolerance` (PSNR & SSIM not worse than `all_low`) |
  | --- | --- | --- | --- | --- | --- |
  | FLUX `all_low` (tolerance baseline) | 18.1973 | 20.4014 | 25.9687 | 0.8618 | baseline (`null`) |
  | FLUX `fixed_role` | 18.3182 | 20.6122 | 24.8656 | 0.8541 | 3/6 |
  | FLUX `observer_score` | 19.0195 | 22.5133 | 29.2027 | 0.8916 | 5/6 |
  | FLUX `observer_density` | 18.1887 | 22.8105 | 25.9755 | 0.8818 | 5/6 |
  | FLUX `gradient_score` | 17.3221 | 19.9855 | 22.7790 | 0.8330 | 1/6 |
  | FLUX `gradient_density` | 18.9472 | 21.5922 | 24.4231 | 0.8558 | 4/6 |
  | Qwen `all_low` (tolerance baseline) | 18.5721 | 23.3471 | 28.6415 | 0.8841 | baseline (`null`) |
  | Qwen `fixed_role` | 18.5198 | 23.3967 | 28.6962 | 0.8784 | 3/6 |
  | Qwen `observer_score` | 18.6551 | 24.3559 | 30.4153 | 0.8881 | 4/6 |
  | Qwen `observer_density` | 18.4315 | 25.7641 | 32.5822 | 0.9093 | 4/6 |
  | Qwen `gradient_score` | 18.6277 | 25.1974 | 27.9296 | 0.9095 | 4/6 |
  | Qwen `gradient_density` | 18.8136 | 19.5885 | 24.0479 | 0.8947 | 1/6 |

  All 72 `local_diff_gate/<arm>__<fold>_<case>` directories (10 reviewed
  `pixel`+`detail` regions each, `topk=5`) have complete `review.json` files
  (`overall_verdict` plus exact 10 `regions_reviewed`); the local-diff gate audit
  recorded `strict_review_errors=[]` and `format_completeness_ok=true`. With
  `check_local_diff_gate.py` (the external local-diff gate script used by the
  campaign, outside this repository), both its code and the recorded return codes
  confirm `conditional_pass` passes with and without `--require-pass`: a directory
  with `overall_verdict == "fail"` returns `2` without `--require-pass` and `1` with
  it (`1` on contract violations).
  The per-arm `conditional_pass` / `fail` directory counts (out of 6 each) were:

  - FLUX (totals: 31 `conditional_pass`, 5 `fail`): `all_low` 5/1, `fixed_role` 6/0,
    `observer_score` 5/1, `observer_density` 5/1, `gradient_score` 4/2,
    `gradient_density` 6/0. `--require-pass` return codes: 12 gradient dirs `1`,
    6 `gradient_score` dirs `1`, 6 `gradient_density` dirs `0`, 12 observer dirs
    `1`, and full 36 dirs without `--require-pass` `2`.
  - Qwen (totals: 25 `conditional_pass`, 11 `fail`): `all_low` 4/2, `fixed_role`
    5/1, `observer_score` 3/3, `observer_density` 4/2, `gradient_score` 4/2,
    `gradient_density` 5/1. `--require-pass` return codes: 12 gradient dirs `1`,
    6 `gradient_score` dirs `1`, 6 `gradient_density` dirs `1`, 12 observer dirs
    `1`, and full 36 dirs without `--require-pass` `2`.

  Visual review (`visual_review.json`, `visual_review_completed=true`) confirmed
  structural defects in `gradient_*` arms, recorded as model `blocking_items`
  (2 entries on FLUX, 3 on Qwen):

  - FLUX: `gradient_score__F0_P0S0` (the open tabletop book from the BF16 golden
    is entirely absent on the candidate table) and `gradient_score__F1_P1S1` (the
    single `HELLO WORLD` wooden sign block is replaced by two stacked separate
    blocks with a step ledge). `flux:density` still failed on model-wide visual
    blockers plus 6 machine tolerance blockers even though its own 6
    `gradient_density` local-diff directories were `conditional_pass`.
  - Qwen: `gradient_density__F0_P0S0` and `gradient_score__F0_P0S0` (reference
    cup/saucer missing on candidate) and `gradient_score__F1_P1S0` (an extra round
    base disc added under a post).

  Per the pre-registered attribution rule only confirmed `gradient_*` structural
  defects (or BF16/replay integrity failures) entered model `blocking_items`;
  confirmed baseline/observer defects are disclosed in `visual_review.json`
  `notes` and `review.json` (for example Qwen `all_low` gibberish text on a blank
  board, `observer_score` repeated `WORLD` line, and `observer_score` shelf pitcher
  replaced by a picture frame). Because model `blocking_items` is non-empty on both
  models, every non-reference/non-secondary row verdict is `FAIL` (`report.md` has
  zero `PASS` or `CONDITIONAL_PASS` rows; `bf16` is `REFERENCE` and nominal arms are
  `SECONDARY_REFERENCE`). Each gate cell's `blocking_items` also merges machine
  `worse than all-low` blockers from `observer_<alloc>`, `gradient_<alloc>` and
  `fixed_role` arms: total cell blocker counts are 11 (`flux:score` = 2 visual +
  9 machine), 8 (`flux:density` = 2 + 6), 10 (`qwen:score` = 3 + 7) and 13
  (`qwen:density` = 3 + 10).

  **A/A, exact replay, consistency and determinism disclosures.**

  - A/A pre-checks (`assets`) gave `aa_zero=true` with pairwise velocity and image
    max absolute difference `0.0` on both models. Exact-plan `replay` in fresh
    subprocesses (`replay/replay_manifest.json`, 18 plans x 2 cases per model)
    verified `replay_max_abs_diff=0.0`, `replay_psnr_inf=true`, `image_ssim=1.0`,
    `velocity_zero=true`, `sets_identical_verified=true` and
    `calibration_callback_used=false` on every case and plan. Cell
    `identical_plan=false` only means gradient and observer plans selected
    different layer sets, not a replay mismatch. FLUX has no KV cache
    (`use_kv_cache_applicable=false`, `use_kv_cache=null`) and `max_sequence_length=512`
    applied; Qwen runs the non-stock `use_kv_cache=False` configuration with
    `max_sequence_length=512` recorded as requested-parameter provenance only
    (never applied: `stock_pipeline_parameter_unavailable`), so Qwen memory/time
    numbers are meaningful only inside that KV-off session.
  - S1 `consistency` on SM120 landed below the `[0.7, 1.3]` window on every fold
    (window not widened; `warn` triggered everywhere). Because both allocators
    share one S1 run per fold, the value is identical for `score` and `density`:
    FLUX F0 `0.587209`, F1 `0.593821`, F2 `0.542879` (full precision
    `0.5872091694018591` / `0.5938213888505143` / `0.5428792344990669`); Qwen F0
    `0.495339`, F1 `0.443397`, F2 `0.447590` (full precision
    `0.49533856569345824` / `0.4433974292138637` / `0.4475899577268888`). These
    supersede earlier rough `0.57–0.69` estimates.
  - Cross-process gradient S1 on SM120 is **not bitwise reproducible across
    processes**: an archived independent F0 `gradient_score` run compared against
    the formal campaign F0 run (`archived_f0_equivalence_proof.json` `ok=false`)
    had `exact_plan_equal=false`, `exact_report_equal=false` and report
    `float_max_abs_diff=0.00956`, while `layer_scores` correlated at Pearson
    `r=0.99999367` (median relative difference `0.1387%`, `selected_params`
    unchanged at `2359296000`, selected high-layer count `97` vs `96` with 89
    intersection). By contrast cross-process observer plans/reports were bitwise
    equal (`exact_plan_equal=true`, `float_max_abs_diff=0.0`), and within one
    process one shared S1 run produced bitwise identical outputs for both
    gradient allocators (`shared_internal_s1_outputs_identical=true`). A
    pre-held-out cross-process equality gate therefore aborted fail-closed
    (`ABORT_PROOF_FAILED p1=1`) **before any held-out `eval` started**, without
    relaxing tolerances; the S3 equivalence check was then formally verified by a
    pre-held-out external methodology (observer cross-process bitwise equality
    plus reconstructing the gradient calibration result from the formal saved F0
    `report.json["gradient"]` and replaying it into both public `cache_dit.quantize`
    and the shared builder, yielding four zero-stripped-field equalities with
    `fields_stripped_in_any_comparison=[]`, both models `ok=true` and unchanged
    formal plans) before any held-out marker existed. Within the campaign itself,
    `eval`, `e2e` and `replay` all used the fixed saved exact plans, so
    cross-process S1 variance did not enter paired gate comparisons.
  - Between `eval` completion and the first `e2e` output, the campaign hit a
    crash-only runner bug: `stage_e2e` nulls `pipe.transformer` before calling
    `replace_transformer_bf16`, which then failed with `AttributeError` deriving
    `type(old).from_pretrained` (first attempt failed before any image was
    written; its `all_ok=false` summary is preserved). A crash-only fix to
    `replace_transformer_bf16` in the external runner `models.py` (resolving the
    transformer class from `model_index.json`) was logged in a formal `RUNBOOK.md`
    addendum. Frozen `campaign.py`, `plans.py`, `harness.py` and
    `implementation_plan.md` were untouched, and all 12 baseline `sha256sum -c`
    files (`campaign.py`, `plans.py`, `harness.py`, `cases.json`, both
    `eval_results.json`, both `_done_eval.json` markers, both `plan_manifest.json`
    and both `asset_manifest.json`) stayed byte-identical; `eval` was
    skipped natively by its matching `stage_digest` (never `--force`); all 14
    stage markers (7 stages x 2 models) match their recomputed digests. Post-fix
    `replay` velocity digests equal pre-fix `eval` velocity digests on **36/36
    (FLUX) and 36/36 (Qwen)** cases. Honest limitation: the pre-fix `models.py` file
    was not separately archived on disk, so a line-by-line file diff of that one
    runner file is unavailable; non-interference is established by the 36/36
    velocity-digest equality, unchanged baseline hashes and native `stage_digest`
    skip. After `bench` ran (`bench` markers 21:59:43 FLUX / 21:59:58 Qwen,
    after the first `aggregate` marker at 21:59:07), a final `aggregate_combined`
    at 22:00 rewrote combined `results.json` and `report.md` (so combined `report.md`
    contains `## Benchmark` even though the `_done_aggregate.json` timestamp
    predates `bench`).

  **Benchmark and memory footprint outcome (zero benchmarked performance
  evidence).**

  - A pre-results scope amendment (made before any held-out result existed)
    restricted `bench` to `eager_replay`; `compile_replay`, `cache_v1_replay`,
    `cache_v2_replay`, `offload_replay` and `distributed_replay` are all explicitly
    `NOT_RUN` (`implemented=false` with recorded reasons). Under the
    pre-registered selection rules, non-gradient rows were excluded for
    `quality_blocker` (model visual blockers) and gradient rows for
    `gradient_gate_not_passed`: both models recorded `selected=[]`,
    `selected_arms=[]` and `entries=[]`, with all 12 excluded entries per model
    (`8` `quality_blocker` + `4` `gradient_gate_not_passed`; configured
    `repetitions=5` never timed anything). **This campaign therefore has zero
    benchmarked latency or throughput measurements for any arm — gradient or
    non-gradient (`fixed_role`/`observer`/`all_low` included) — and makes no
    latency, speedup, compile, cache, offload or distributed performance claim.**
    Operational `e2e_stats.wall_seconds` fields record unbenchmarked batch stage
    wall times and are not reported as latency results.
  - Recorded calibration resource ledger (`resource_ledger` over shared S0-S3
    calibration and selection runs; deduplicated by shared run, `GiB` rounded to
    two decimals): one observer calibration and one gradient calibration ran per
    fold and were shared by both allocators, so `wall_seconds`, CUDA peaks and RSS
    repeat across derived arms and are **non-additive**
    (`wall_seconds_additive_across_arms=false`,
    `peak_stats_additive_across_arms=false`).

  | model / policy | per-fold calibration wall (`F0` / `F1` / `F2`, s) | CUDA `max_allocated` | CUDA `max_reserved` | `rss_after` range (GiB, includes mmap pages) |
  | --- | --- | --- | --- | --- |
  | FLUX `gradient` (shared) | 2723.21 / 2559.86 / 2562.51 | 31.60 GiB | 54.31 GiB | 91.26–114.30 |
  | FLUX `observer` (shared) | 51.02 / 51.20 / 51.81 | 37.77 GiB | 40.17 GiB | 88.90–113.59 |
  | FLUX `fixed_role` | 1.26 / 1.26 / 1.23 | 31.60 GiB | 31.77 GiB | 88.90–113.59 |
  | Qwen `gradient` (shared) | 3420.38 / 3300.60 / 3220.70 | 30.29 GiB | 48.43 GiB | 2.62–3.19 |
  | Qwen `observer` (shared) | 38.59 / 38.86 / 39.07 | 53.41 GiB | 56.70 GiB | 2.44–3.11 |
  | Qwen `fixed_role` | 4.84 / 4.64 / 4.71 | 30.29 GiB | 30.65 GiB | 2.44–2.93 |

  Source checkpoint safetensors total `57,879,650,818` bytes (53.90 GiB, FLUX) and
  `33,115,613,408` bytes (30.84 GiB, Qwen). Operational `e2e` CUDA memory peaks
  (`e2e_stats`, 6 cases per arm, memory footprint only — not timing evidence)
  were `cuda_max_allocated` 17.99 GiB for `all_low` and `18.95–18.96 GiB` for the
  other five arms on FLUX (`cuda_max_reserved` `35.43–35.58 GiB`), and 27.49 GiB
  for `all_low` and `28.05–28.06 GiB` for the other five arms on Qwen
  (`cuda_max_reserved` `37.77–37.85 GiB`).

Export the exact plan once, then replay it without calibration or substring routing:

```python
cache_dit.dump_auto_precision_plan("auto_precision.json", transformer._auto_precision_plan)
replay_config = QuantizeConfig(
  quant_type="nvfp4",  # must equal the plan's low_quant_type
  backend="cache_dit",
  regional_quantize=False,
  auto_precision={"plan_path": "auto_precision.json"},
)
cache_dit.quantize(transformer, replay_config)
```

If the plan was generated with `fp4_kwargs={"weight_scale_search": "4o6"}`, pass the
same `fp4_kwargs` to the replay config; a recipe mismatch is rejected before any
transactional weight snapshot or module mutation.

The equivalent CLI forms are:

```bash
# Generate a fixed-role plan and include it in the component manifest.
cache-dit-convert MODEL_DIR --save-dir OUTPUT_DIR \
  --quantize-config 'nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=bf16+budget_ratio=0.25+budget_scope=total'

# Replay an exported standalone plan; generation options and calibration are forbidden here.
cache-dit-convert MODEL_DIR --save-dir OUTPUT_DIR \
  --quantize-config 'nvfp4,cache_dit,auto_precision=plan_path=auto_precision.json'
```

Streaming conversion (`cache-dit-convert ... --streaming`) is a separate code path
from in-memory `quantize`. It still requires `--quantize-config` (or the deprecated
`--quant-type`) to declare the base configuration, for example
`--quantize-config 'nvfp4,cache_dit'`. A configured `auto_precision` block inside that
option is rejected for every policy, including `policy=replay`: a replay block is not
a streaming replay, and the error points to `--auto-precision-plan` instead. Exact-plan
replay on streaming uses that dedicated `--auto-precision-plan JSON` flag (which requires
`--streaming`) together with `--quantize-config` for the base `quant_type`:

```bash
cache-dit-convert MODEL_DIR --save-dir MODEL_DIR --streaming \
  --quantize-config 'nvfp4,cache_dit' --auto-precision-plan auto_precision.json
```

Non-streaming conversion (`cache-dit-convert` without `--streaming`) accepts
`auto_precision` inside `--quantize-config` (for example
`'nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=bf16+budget_ratio=0.25'`),
runs the standard `quantize()` plus `save_quantized_pipeline()` path, and records the exact
plan in the component manifest of native FP8/NVFP4 components for loader validation. The
argument and config handling of that path is covered by unit tests; this section makes no
measured quality or latency claim for it.

- `--auto-precision-plan` cannot be combined with SVDQ streaming (`config.is_svdq()`)
  or with an `exact_targets` mapping. Like all streaming conversions, it requires
  a CUDA device (compute capability major `12` / SM120 checked when
  `torch.cuda.is_available()`) and `--torch-dtype bfloat16`, and
  `--streaming` does not support `--workflow`/Modular sources, fused MLP
  post-passes or quantization observers. Text-encoder quantization under
  `--streaming` is limited to the atomic primary text encoder described under
  [Bounded-memory streaming conversion](#bounded-memory-streaming-conversion-streaming).
- The source plan must target exactly one transformer component in
  `model_index.json` and its `model.class` (`"module:qualname"`) must match that
  component class. `low_quant_type` must equal the conversion `quant_type`, and
  the source plan's `topology.world_size` must be `1` or the target baked TP degree
  (`--parallel-config tp=N`, default `1` when TP is not baked).
- Exact-plan streaming replays onto ordinary `nn.Linear` inner linears only: any
  `candidate_layers` name that is missing or resolves to a grouped, custom or
  fused module fails closed, as does any `high_layers` target that fails
  `native_layer_support`. Linears not named in `low_layers`/`high_layers` stay in
  BF16. The source plan's `candidate_layers`, `supported_low_layers`,
  `candidate_fingerprint` and (when present) `layer_metadata` are verified against
  the planned meta shell, and `fp4_kwargs` (when present) must match the
  conversion config's recipe. Source `report` is checked only for JSON safety; the
  gradient report schema re-validation described above is not run on streaming
  plan ingestion.
- The manifest `component_manifest.json` records a strict `auto_precision` plan
  rebuilt for the **written checkpoint** (`topology.world_size` set to the baked
  TP degree, `layer_metadata` from the planned shell, `fp4_kwargs` from the
  conversion config and `report` carried from the source plan). The public
  component loader (`load_quantized_component`, shared by the pipeline loader)
  schema-validates this recorded plan and checks it against the loaded shell
  geometry/support and native layer map. The recorded plan is also
  hashed into the binding `config_digest` (so `--resume` with a different plan
  fails closed against the journal) and into the Phase-A cross-rank
  `auto_precision_digest` check. Conversion `provenance["auto_precision"]` records
  `format_version`, `match`, `model_class`, `candidate_fingerprint`,
  `source_world_size` (source plan topology) and `checkpoint_world_size` (baked
  conversion topology).

Streaming resource bounds are an engineering property, not a model-quality or
latency claim: streaming reads source safetensors slice by slice, quantizes one
layer at a time without materializing a float transformer and bounds output shard
sizes with `--streaming-output-shard-size` (default `4GiB`). Unit coverage of
streaming `--auto-precision-plan` uses tiny meta shells (for example `dim=32` toy
transformers in `tests/quantization/test_streaming_convert.py`) and proves schema,
geometry, digest and resume binding only — it never measures real-weight peak
memory, image quality or latency, and is distinct both from metadata-only checks
and from full-scale (482B-class TP8) payload conversion and pipeline inference
acceptance.

## Comparing AutoPrecision Plans by Velocity Error

`evaluate_auto_precision_plans` is a read-only offline diagnostic that compares candidate
AutoPrecision plans on fixed inputs by their velocity relative L2 error against the unquantized
float model. **Honesty boundary:** fixed-input velocity rel-L2 is only a proxy screening metric
for candidate plans. It measures velocity tensor deviation on the supplied inputs and **cannot
replace RGB image three-layer visual acceptance (PSNR/SSIM plus local no-ROI heatmap review)**,
nor can it guarantee the absence of visual or semantic structural artifacts; the AP-9 and C05
evaluations showed plans with higher global PSNR/SSIM that still drifted local object structure.
Always validate the chosen plan with the full visual acceptance gates. The function does not
enter any default quantization path, does not change the exact plan schema and makes no quality
superiority recommendation.

```python
from cache_dit.quantization import evaluate_auto_precision_plans

report = evaluate_auto_precision_plans(
  transformer,  # unquantized nn.Module, or a zero-argument builder returning fresh ones
  candidates=[
    {
      "name": "fixed_role_0.1",
      "kind": "fixed_role",
      "budget_ratio": 0.1,
      "high_quant_type": "float8_per_row",
    },
    {"name": "observer_plan", "kind": "exact_plan", "plan": saved_exact_plan},
  ],
  inputs=[
    {
      "hidden_states": hidden_states,
      "timestep": timestep,
      "encoder_hidden_states": encoder_hidden_states,
      "pooled_projections": pooled_projections,
      "txt_ids": txt_ids,
      "img_ids": img_ids,
      "guidance": guidance,
    },
  ],
  quant_type="nvfp4",
)
```

- **Candidate kinds.** `exact_plan` takes a schema-validated exact plan (`"plan"`) and executes it
  in memory with the production replay path (no plan file is written or read). `fixed_role`
  builds a deterministic `policy="fixed_role"` plan/execution from `budget_ratio` and
  `high_quant_type` (item values, top-level `budget_ratio`, or `fixed_role_config`). `all_low`
  runs the plain production quantization for the base low type (no `auto_precision`; defaults
  match the CLI `nvfp4,cache_dit` configuration).
- **Inputs and outputs.** Each input is a keyword-argument mapping passed as `model(**kwargs)`;
  tensors are cloned to the temporary model's device and floating dtype without mutating the
  caller's tensors. The velocity output may be a `torch.Tensor`, an object with a `.sample`
  tensor (for example a diffusers model output), or a tuple/list whose first element is a Tensor;
  shapes must match the float reference. Each row reports
  `rel_l2 = ||v_cand - v_ref||_2 / ||v_ref||_2` (float64 `torch.linalg.vector_norm`) as
  `rel_l2.mean`/`min`/`max`/`per_sample. Non-finite values are emitted as `None` with
  `is_finite=False` so `json.dumps(report, allow_nan=False)` always succeeds.
- **Automatic baselines.** With `include_baselines=True` (default) the report always appends an
  `all_low` baseline row and same-budget `fixed_role` baseline row(s) for exact-plan candidates.
  The budget is derived from the plan report (`budget_ratio`, then `fixed_role_config`, then
  `budget_params / eligible_params` or layer parameter ratios), deduplicated by budget and high
  type, and named `fixed_role_baseline` or `fixed_role_baseline_for:<first candidate>` when
  multiple budgets exist. Pass `include_baselines=False` to evaluate only the caller's
  candidates.
- **Accounting.** Rows include `selected_params`, `budget_params`, `selected_layer_count` and an
  approximate `estimated_weight_bytes` (weight storage only: `bf16` 16 bit, `float8_*` 8 bit,
  `nvfp4*`/`mxfp4*` 4 bit; scales, metadata and activations are excluded), plus plan provenance
  (`plan_policy`, `plan_hash`, `budget_ratio`, quant types and a config summary).
- **Isolation.** The evaluator never mutates the caller's module (`nn.Module` inputs are
  deep-copied per temporary run; a zero-argument `builder` is called for every temporary model),
  clones every input tensor, restores the global CPU and CUDA RNG state in a `finally` block
  (the evaluator consumes no RNG; `seed` is recorded in report metadata only) and fails closed
  with explicit `TypeError`/`ValueError` for invalid arguments, quantized inputs, invalid plans
  or mismatched velocity shapes. It is exported from `cache_dit.quantization`
  (`evaluate_auto_precision_plans`), not from the `cache_dit` top-level namespace.

## Explain a Quantization Plan (read-only)

`explain_quantize_plan(module, config, *, include_layers=True)` returns a JSON-safe audit report
for a static native `backend="cache_dit"` FP8/NVFP4 plan (explicit `precision_plan` and/or base
`quant_type`) without modifying the module:

```python
from cache_dit.quantization.plan_report import explain_quantize_plan
from cache_dit import QuantizeConfig

config = QuantizeConfig(
  quant_type="nvfp4",
  backend="cache_dit",
  regional_quantize=False,
  precision_plan={
    "attn.to_q": "float8_per_row",
    "nonexistent": "float8_per_block",
  },
)
report = explain_quantize_plan(pipe.transformer, config)
```

The prediction reuses the same selection helpers and pattern resolver as quantization, so the
layers, resolved types and skip reasons match the subsequent `cache_dit.quantize` call for both
single-family plans and mixed FP8/NVFP4 plans. Report fields:

- `scope` (`"native"` or `"mixed"`), `total_linears`, `quantized_layers_count`,
  `excluded_layers_count`, `filter_rejected_count`, `skipped_layers_count`.
- `quantized_by_type`: per-type layer count, layer names (when `include_layers=True`),
  `weight_param_count` (global weight elements) and `estimated_weight_bytes` (approximate packed
  weight bytes only: FP8 1 byte/weight, NVFP4 0.5 byte/weight; excludes scales, biases and
  non-linear parameters).
- `patterns`: per `precision_plan` pattern `quant_type`, `matched_total`, `matched_effective`,
  `matched_but_excluded`, `matched_but_filtered`, `matched_but_overridden` (a longer pattern won)
  and `matched_but_unsupported`; the five outcome counters sum to `matched_total`. Top-level
  `zero_match_patterns` lists patterns that matched no candidate linear, and
  `patterns_with_no_effect` lists matched patterns that never assigned a layer.
- `skipped_layers`: skip reasons grouped with counts and example layer names.
- `small_gemm_advisory`: layers whose smallest weight dimension is below 1024 with an advisory
  note; it never changes the selection.
- `hardware_notes`: current CUDA availability / capability vs the SM120 requirement for native
  FP8/NVFP4; informational only, so the report also works offline on CPU.
- `quantize_errors`: messages quantization would raise when no layer is selected (or a plan type
  has zero supported layers); the report itself still returns.

`auto_precision` configs (their plan exists only after planning — inspect
`module._auto_precision_plan`), TorchAO, SVDQ, MXFP4 and FP6 raise `NotImplementedError`. Invalid
or conflicting `precision_plan` configs raise the same `ValueError` as quantization.

From the CLI, `--explain-quant-plan` writes the report to `quant_plan_report.json` next to
`--save-path` (or `./quant_plan_report.json`), logs a summary, and then runs the normal
quantization and inference. It requires `--quantize-config` with native `cache_dit` FP8/NVFP4
transformer quantization:

```bash
cache-dit-generate flux \
  --quantize-config 'nvfp4,cache_dit,precision_plan=attn.to_q:float8_per_row+nonexistent:float8_per_block' \
  --explain-quant-plan --save-path out.png
```

Limitations:

- The report audits linear layer selection and type assignment only; it does not model
  `fp8_fused_mlp` / `fp4_fused_mlp` post-passes or the module changes an `observer` attaches after
  quantization.
- It is computed on the local primary transformer before `enable_cache` / TP wrapping, so
  TP-wrapper `candidate_names` aliases are not expanded, and it assumes `filter_fn` is pure (the
  production path may call `filter_fn` more than once per layer).
- In multi-rank runs only rank 0 atomically writes `quant_plan_report.json`.

## Actual Quantization Coverage Report and Gate

`--quant-coverage-report [PATH]` reports what online quantization actually replaced in the
primary transformer, after quantization completes and before inference or output saving. The
optional `--quant-min-coverage FLOAT` gate is a fail-closed floor on **`param_coverage`**. Both
flags require `--quantize-config` with transformer quantization, and both support local
single-process runs, including `--cache-config`; Ray and multi-process parallel runs are
rejected. The report is written to PATH, or to `quant_coverage_report.json` next to
`--save-path` (or `./quant_coverage_report.json`); passing only `--quant-min-coverage` enables the
default report so failures stay diagnosable. Neither flag changes `quant_plan_report.json`, the
`QuantizeConfig` fields, serialized metadata or the plan snapshot.

| Metric | Definition |
|---|---|
| `layer_coverage` | `quantized_linears / scanned_linears` over the transformer's quantization scope |
| `param_coverage` | `quantized_linear_weight_numel / total_linear_weight_numel` (logical `in_features * out_features` weights) |

Report fields: `report_version`, `scope` (`"transformer"`), `component`, `component_class`,
`backend`, `quant_type`, `coverage_details_complete`, `scanned_linears`, `quantized_linears`,
`unquantized_linears`, `layer_coverage`, `total_linear_weight_numel`,
`quantized_linear_weight_numel`, `param_coverage`, `by_quant_type`, `excluded_layers`,
`excluded_patterns`, `skipped_layers`, `skipped` (reason histogram), `fallback` (TorchAO
per-tensor fallback layers, otherwise `null`) and `gate`. The `gate` block records
`metric: "param_coverage"`, `min_param_coverage`, `enforced`, `passed`, `actual_param_coverage`
and `failure_reason`. If a denominator is zero the corresponding ratio is `null`; backends whose
per-layer type, skip or fallback metadata is unavailable report `null` for those fields with
`coverage_details_complete: false` instead of a misleading zero.

When `param_coverage` is below the threshold, the report (with `gate.passed: false`) is written
first and the command raises an error naming `min_param_coverage`, the actual `param_coverage`,
the threshold and the main skipped reasons, so the non-zero exit happens before any `--save-path`
image is produced:

```bash
cache-dit-generate flux --quantize-config 'float8_per_row,backend=cache_dit' \
  --quant-coverage-report --quant-min-coverage 0.95 --save-path out.png
```

## Per-Layer Accuracy Observers (diagnostics, OFF by default)

When a quantized model loses precision and you need to know *which* layers are
responsible, `QuantizeConfig.observer` attaches a per-layer observer that
recomputes selected quantized Linear layers in BF16 and reports output error. The switch
is **`QuantizeConfig(observer=...)`, default `None` = disabled**:

```python
from cache_dit import QuantizeConfig, QuantizationObserverConfig

quantize_config = QuantizeConfig(
  quant_type="float8_per_row",
  observer=QuantizationObserverConfig(
    enabled=True,                 # the only switch; default False
    json_path="./fp8_observers.json",
    max_steps=1,                  # refresh JSON every N root forwards (tail flushed at exit)
    keep_refs_on_gpu=False,       # True keeps the bf16 refs on device
    # Only observe the layers you care about; Python regex, `re.search`
    # semantics on the fully qualified name, so a fragment is enough.
    # None (default) = every quantized linear.
    layer_name_patterns=[r"feed_forward\.linear_[23]$", r"norm1\.linear$"],
  ),
)
```

`layer_name_patterns` is applied **before** the bf16 snapshot, so unselected
layers cost no memory and add no GEMM: matching `feed_forward` on a
double/single-stream DiT observes 144 of 336 linears and roughly halves the
observer overhead. Invalid regexes raise `ValueError` at config construction
time.

With `max_steps > 0` the JSON is refreshed every `max_steps` observed root
forward passes; `max_steps <= 0` only writes at interpreter exit, where a final
refresh is also written whenever samples arrived after the last refresh.
Missing parent directories of `json_path` are created on write, and an
exit-time dump failure is logged instead of aborting the remaining observers.

With `observer=None` (the default) the quantization path skips the feature
completely — no module walk, no bf16 weight snapshot, no forward hooks — so
`quantize()` and inference behave exactly as before, with zero overhead.

Each observed layer reports `rel_err` (`||y_quantized - y_bf16|| / ||y_bf16||`),
`cos` similarity, `out_amax`, `in_outlier` (`amax/mean(|x|)` per token, which
predicts how badly a per-token fp8 scale rounds the bulk of a row) and
`w_rel_err` (weight-only quantization error). Group the results by layer name
substring to see, for example, that FFN layers are more sensitive than the
adaLN modulation projections.

The observer reports `w_rel_err` when it can reconstruct the dequantized weight.
MindIE-SD W8A8 reports `null` for this field. `rel_err` and `cos` still measure
the quantized output against the BF16 reference.
The lifecycle is owned by one class, `QuantizeObserver`:

```python
from cache_dit.quantization.observers import QuantizeObserver

observer = QuantizeObserver(config.observer)
refs = observer.capture_references(model)   # before quantization
observer.attach(model, refs)                 # after quantization
observer.dump("./fp8_observers.json")        # write the statistics
```

<span style="color:red;">Cost:</span> the observers keep one bf16 copy of every
observed linear weight (host RAM by default) and add one bf16 GEMM per observed
layer per forward, i.e. roughly **1.5-2x transformer forward time**, plus a
one-off snapshot of the weights during `quantize()`. Use it for accuracy
analysis only — never when measuring latency, throughput or memory.

## INT8/INT4 Quantization

In addition to FP8 quantization, Cache-DiT also supports INT8 and INT4 quantization for weights, which can further reduce the memory footprint of the model. Users can specify <span style="color:#c77dff;">int8_per_row</span>, <span style="color:#c77dff;">int8_per_tensor</span>, <span style="color:#c77dff;">int8_weight_only</span>, or <span style="color:#c77dff;">int4_weight_only</span> as the quantization type in the <span style="color:#c77dff;">QuantizeConfig</span> when calling the <span style="color:#c77dff;">enable_cache</span> API. For example:

```python
import cache_dit
from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig  

cache_dit.enable_cache( 
  # Or "int8_per_tensor", "int8_weight_only", "int4_weight_only", etc.
  pipe, quantize_config=QuantizeConfig(quant_type="int8_per_row"), 
)
```
INT4 quantization can provide even better memory reduction compared to FP8 or INT8, but it may cause more precision loss. We recommend users to try different quantization types and choose the one that best fits their needs in terms of the trade-off between performance and precision. In most cases, <span style="color:#c77dff;">float8 per-row</span> can be a good choice for better memory reduction while maintaining acceptable precision.

Please note that users should also install <span style="color:#c77dff;">mslk</span> kernel library to enable INT8/INT4 quantization features. The <span style="color:#c77dff;">int4_weight_only</span> w4a16 compute kennel requires architectures >= <span style="color:#c77dff;">sm90</span> (Hopper or newer, TMA required). For older architectures, users can use <span style="color:#c77dff;">int8_weight_only</span> quantization for better compatibility. 

```bash
# stable: mslk (change cu13x to cu129 if using CUDA 12.9), torch>=2.11.0
# mslk version matching: torch==2.11.x mslk==1.1.0; torch==2.12.x mslk==1.2.0
pip install torch==2.11.0 mslk==1.1.0 --index-url https://download.pytorch.org/whl/cu130
pip install torch==2.12.0 mslk==1.2.0 --index-url https://download.pytorch.org/whl/cu132
# nightly: mslk (change cu13x to cu129 if using CUDA 12.9), required torch>=2.11.0
pip install --pre torch mslk --index-url https://download.pytorch.org/whl/nightly/cu132
```

In the case of <span style="color:#c77dff;">distributed inference</span> (context parallelism or tensor parallelism), we recommend users to use <span style="color:#c77dff;">float8 quantization</span> to avoid potential compatibility issues.


### MindIE-SD dynamic INT8 on Ascend

Install `mindiesd` in an Ascend environment with matching CANN, PyTorch and `torch_npu`. The
installation must expose `OnlineQuantConfig` with `W8A8_DYNAMIC` and `W16A16`.

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config w8a8_npu
```

With `w8a8_npu`, the default backend is MindIE-SD. You can also specify `backend=mindiesd`
explicitly. MindIE-SD converts eligible BF16 weights to INT8 during pipeline initialization.
Each quantized Linear computes per-token activation scales and runs an INT8 matrix multiplication
with BF16 output.
By default, Cache-DiT limits conversion to the Transformer's declared repeated blocks when available.
Layers outside selected repeated blocks retain their floating-point weights. Without declared
repeated blocks, all eligible Transformer Linear layers are considered. Add custom name substrings
with `exclude_layers=pattern1+pattern2`. Shared Linear modules, Linear subclasses, and layers with
non-BF16 weights or biases also retain their original implementation. Cache-DiT logs the number of
converted and retained layers. Add `verbose=true` to list them by name.

Dynamic activation quantization adds work on every Linear call. Large matrix multiplications
can amortize this cost. Benchmark the target workload and use `exclude_layers` to keep
small projections in BF16 when measurements show a benefit.

On Ascend 950DT, Anima at 1024×1024 and 30 steps ran in 4.197 s with BF16, 3.732 s with
the default W8A8 configuration, and 3.576 s with AdaLN and text K/V projections kept in BF16.
Peak NPU allocation was 8.70, 6.89, and 7.12 GiB, respectively. Each median covers four fixed
prompt/seed pairs with three repeats after warmup, with caching and compilation disabled.
At 512×512, default W8A8 reduced memory and increased latency. See
[PR #1475](https://github.com/vipshop/cache-dit/pull/1475) for the benchmark environment,
paired results, and sample images.

For a single-prompt run of the selective configuration on Anima:

```bash
quant='w8a8_npu'
keep='.norm1.linear_+.norm2.linear_+.norm3.linear_+.attn2.to_k+.attn2.to_v'
python3 -m cache_dit.generate anima --model-path /PATH/TO/ANIMA \
  --sampling-config H=1024,W=1024,steps=30,seed=1729 \
  --quantize-config "$quant,exclude_layers=$keep" \
  --warmup 1 --repeat 3
```

Omit the quantization option for the BF16 comparison. Use the same prompts and seeds for
both runs, and compare the generated images as well as latency and memory.

Use one denoising Transformer on a single Ascend device in eager mode. For Ray `generate` or
[HTTP serving](SERVING.md#serve-on-one-ascend-npu), pass `--ray-device npu` and
`--quantize-config w8a8_npu` with the default Ray transfer backend. The worker applies online
quantization before warmup. Checkpoint conversion and reload, sharding, Transformer compilation,
and CPU offload are unsupported. The module-level API is
`cache_dit.quantize(transformer, QuantizeConfig(quant_type="w8a8_npu"))`.
It accepts weights initially on CPU or the active NPU and returns the Transformer on that NPU.
Conversion updates the Transformer in place. If conversion fails, reload the original weights
before retrying.

For per-layer diagnostics on Ascend, set `observer` through the Python API:

```python
from cache_dit import QuantizationObserverConfig, QuantizeConfig, quantize

transformer = quantize(
    transformer,
    QuantizeConfig(
        quant_type="w8a8_npu",
        observer=QuantizationObserverConfig(
            enabled=True,
            json_path="./w8a8_observers.json",
            layer_name_patterns=[r"to_q$", r"to_k$"],
        ),
    ),
)
```

The observer snapshots only the eligible BF16 layers selected by the regex.
Run a forward pass with the returned Transformer to collect samples. Use a separate run
with diagnostics disabled to measure latency, throughput, or memory.

## TorchAO NVFP4 Quantization

<span style="color:#c77dff;">nvfp4</span> uses <span style="color:green;">NVFP4DynamicActivationNVFP4WeightConfig</span> from TorchAO's MX formats prototype. Cache-DiT currently fixes both <span style="color:#c77dff;">use_triton_kernel=True</span> and <span style="color:#c77dff;">use_dynamic_per_tensor_scale=True</span>. It is an online dynamic quantization path and is separate from the <span style="color:#c77dff;">svdq_nvfp4_*</span> SVDQuant path. (Required <span style="color:green;">mslk</span> kernels library)

For example:

```python
import cache_dit
from cache_dit import QuantizeConfig  

cache_dit.enable_cache( 
  pipe, cache_config=..., quantize_config=QuantizeConfig(quant_type="nvfp4"), 
)
```

The current implementation requires Blackwell or newer GPUs (SM100+) and skips Linear layers whose two weight dimensions are not divisible by 16 or whose output dimensions are too small for the NVFP4 kernel. The supported CLI options are:

```bash
python3 -m cache_dit.generate flux --quantize-config quant_type=nvfp4
python3 -m cache_dit.generate flux --quantize-config quant_type=nvfp4 --compile-config 'transformer'
python3 -m cache_dit.generate flux --quantize-config quant_type=nvfp4_weight_only
```

The model must use bfloat16 Linear weights. The Triton activation kernel can fall back internally when a runtime shape does not satisfy its kernel constraints.

## SVDQuant (W4A4) PTQ

Cache-DiT provides a native SVDQuant PTQ workflow for W4A4 quantization (with high performance <span style="color:green;">W4A4 GEMM kernels</span> and an <span style="color:green;">easy-to-use</span> PTQ interface). The public API is intentionally small: build a <span style="color:#c77dff;">QuantizeConfig</span>, quantize with <span style="color:#c77dff;">cache_dit.quantize(...)</span>, then reload with <span style="color:#c77dff;">cache_dit.load(...)</span>. Cache-DiT now supports both <span style="color:#c77dff;">INT4</span> and <span style="color:#c77dff;">NVFP4</span> SVDQuant PTQ flows. We highly recommend using native SVDQuant support in Cache-DiT for W4A4 quantization, as it can provide high performance and better usability compared to other third-party low-bit quantization libraries.   

![svdq](../assets/svdq-algo.png)

With Cache-DiT's SVDQuant support, users can easily apply W4A4 quantization to their models with just a few lines of code, without worrying about the underlying implementation details or compatibility issues. Before using SVDQuant, install the pre-built CUDA package (see [Installation](./INSTALL.md)) or **build Cache-DiT from source with the CUDA extensions**.

For PTQ, the available quant types are <span style="color:#c77dff;">svdq_int4_r{rank}</span> and <span style="color:#c77dff;">svdq_nvfp4_r{rank}</span>. The INT4 path remains the general cross-architecture option for supported non-Hopper GPUs and defaults to the native W4A4 GEMM. NVFP4 is currently validated on <span style="color:#c77dff;">Blackwell (sm120)</span> and defaults to the same native GEMM. The public <span style="color:#c77dff;">runtime_kernel</span> choices are <span style="color:#c77dff;">native</span>, <span style="color:#c77dff;">cute</span>, <span style="color:#c77dff;">flashinfer</span>, <span style="color:#c77dff;">flashinfer+cute-dsl</span>, and <span style="color:#c77dff;">flashinfer+cutlass-sm120</span>; <span style="color:#c77dff;">None</span> selects the defaults above, while the rest are NVFP4-only opt-in paths (see [SVDQ Runtime Kernel](#svdq-runtime-kernel) for the runtime × lora_layout semantics and the native/cute/FlashInfer comparison tables). One native kernel family serves both precisions, so INT4 and NVFP4 differ only in the packed weight format.

```bash
# Required: CUDA 13.0+, PyTorch 2.11+ (a CUDA 13 build), and the GLIBC floor of the
# release (2.38; see the platform tags on the index page).
pip install -U cache-dit --extra-index-url https://vipshop.github.io/cache-dit/whl/cu13/ # SVDQuant build, local version +cu13.
# Optional: build Cache-DiT from source with the CUDA extensions.
git clone https://github.com/vipshop/cache-dit.git && cd cache-dit
git submodule update --init --recursive --force # SVDQuant needs spdlog; SM120 CuTe needs CUTLASS 4.8.1
CACHE_DIT_BUILD_CUDA=1 MAX_JOBS=32 pip install -e ".[quantization]"
```

The only thing users need to do is to prepare the calibration function (<span style="color:green;">calibrate_fn</span>) for collecting quantization statistics, and Cache-DiT will take care of the rest, including computing the quantization parameters, applying quantization, and loading the quantized weights for inference or further fine-tuning. For example:

<span style="color:green;">Step 1</span>: Load the pre-trained model in full precision and DON'T forget to move the model to "CUDA" for better calibration performance. 

```python
import torch
import cache_dit
from diffusers import Flux2KleinPipeline
from cache_dit import QuantizeConfig

# 1. Load the pre-trained model in "cuda"
pipe = Flux2KleinPipeline.from_pretrained(
  "black-forest-labs/FLUX.2-klein-4B",
  torch_dtype=torch.bfloat16,
).to("cuda")
```

<span style="color:green;">Step 2</span>: Prepare the calibration data and calibration function (<span style="color:green;">calibrate_fn</span>) for SVDQuant <span style="color:#c77dff;">QuantizeConfig</span>.  Cache-DiT will automatically collect the quantization statistics during the calibration process, and use those statistics to compute the quantization parameters for each linear layer.

```python
# 2.1 Prepare the calibration dataset for collecting quantization statistics.
calibration_prompts = ["A cute cat sitting on the beach.", ...]

# 2.2 Define the calibration function for SVDQuant PTQ.
def calibrate_fn(**_: object) -> None:
  with torch.inference_mode():
    for prompt in calibration_prompts:
      _ = pipe(
        prompt=prompt,
        height=1024,
        width=1024,
        num_inference_steps=4,
        generator=torch.Generator(device="cpu").manual_seed(0),
      )
```

<span style="color:green;">Step 3</span>: Build the <span style="color:#c77dff;">QuantizeConfig</span> for SVDQuant, and call <span style="color:#c77dff;">cache_dit.quantize(...)</span> to apply SVDQuant W4A4 quantization to the model. We have to wait some time for the quantization process to finish, as SVDQuant will perform SVD decomposition for each linear layer and compute the quantization parameters based on the collected quantization statistics. The quantized model will be saved to disk in the specified directory.

```python
# 3. Build the QuantizeConfig for SVDQuant, and call `cache_dit.quantize(...)`.
quant_config = QuantizeConfig(
  quant_type="svdq_int4_r32", # _r{rank}, e.g., r16, r32, r64, r128, etc.
  calibrate_fn=calibrate_fn,
  serialize_to="./FLUX.2-klein-4B-svdq/",
  svdq_kwargs={"calibrate_precision": "low"},  # default, optional: low | medium | high
)
pipe.transformer = cache_dit.quantize(pipe.transformer, quant_config)
```

The NVFP4 PTQ flow uses the same public API and selects the native GEMM when `runtime_kernel` is omitted. Set `runtime_kernel="cute"` only to opt in to the CuTe validation path:

```python
quant_config = QuantizeConfig(
  quant_type="svdq_nvfp4_r32",  # _r{rank}, e.g., r16, r32, r64, r128, etc.
  calibrate_fn=calibrate_fn,
  serialize_to="./FLUX.2-klein-4B-svdq-nvfp4/",
  svdq_kwargs={
    "calibrate_precision": "low",
  },
)
pipe.transformer = cache_dit.quantize(pipe.transformer, quant_config)
```

<span style="color:green;">calibrate_precision</span> now defaults to <span style="color:green;">low</span>, which uses randomized **torch.svd_lowrank** and keeps the calibration math in float32. **medium** and **high** remain available as opt-in debugging or accuracy-investigation modes. On a real FLUX.2-klein-4B PTQ run (**rank=32**, 8 calibration prompts, **1024x1024**), the quantized-model behavior was almost the same across all three modes; the practical difference was mostly PTQ cost. The **speedup** column below refers to quantization-time speedup relative to **high**. 

| calibrate_precision | low-rank route | quantization_s | speedup | PSNR |
| :---: | :---: | :---: | :---: | :---: |
| low | torch.<span style="color:green;">svd_lowrank</span> w/ float32 | 20.2258 | <span style="color:green;">18.02x</span> | 29.2528 |
| medium | full torch.linalg.<span style="color:green;">svd</span> w/ float32 | 111.8944 | 3.26x | 29.2454 |
| high | float64 full SVD, CUDA <span style="color:green;">gesvd</span> | 364.4877 | 1.00x | 29.1880 |

In practice the PSNR values are almost the same, so <span style="color:green;">low</span> is the recommended production default. It keeps the best PTQ throughput while preserving the same loaded-model behavior seen from medium and high.

The three routes differ in solver and dtype rather than in the outer API: `low` uses seeded randomized `torch.svd_lowrank`; `medium` runs the full `torch.linalg.svd` in float32 and promotes float16/bfloat16 inputs to float32 before the call instead of issuing a low-precision call that always raises; `high` runs the full SVD in float64 with CUDA `driver="gesvd"` (the default `driver=None` lets cuSOLVER try the Jacobi `gesvdj` solver first, while `gesvd` is the QR-based solver requested by issue #964) and uses the default float64 solver on CPU.

A deterministic calibration of the three routes on **FLUX.1-dev** (`svdq_nvfp4_r64_dq` / `svdq_nvfp4_r32_dq`, `smooth_strategy="identity"`, 494 quantized linears) confirms the same picture. Because the runtime W4A4 GEMM is not bit-deterministic at M >= 512 (three independent CLI runs of the same default config give an A/A PSNR floor of 29.8 dB mean / 28.1 dB min), the table reports two deterministic metrics instead of a single-run CLI PSNR: the weight reconstruction metric `PSNR_w = -10*log10(sum||W - W_hat||^2 / sum||W||^2)` over all 494 layers, and a simulated end-to-end PSNR/SSIM that replaces the weights with `W_hat` in BF16 (4 prompts, 1024x1024, 28 steps, seed 42; the BF16 simulation is byte-identical to the BF16 CLI image). CLI inference (`Inference Time:` log field) and PTQ wall times (log timestamp span from `Quantizing transformer module` to `Model Init Config Summary`) are measured on the same GPU. `W-metric compute (s)` measures the full `W_hat` computation window for all 494 layers (`_refine_lowrank_split` + residual quantize/dequantize simulation + float64 reconstruction error accumulation + bf16 `W_hat` copy to CPU), not pure SVD alone:

| calibrate_precision | rank | PSNR_w (dB) | sim PSNR mean / min (dB) | sim SSIM mean | W-metric compute (s) | CLI inference (s) | CLI PTQ wall (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| low | 64 | 22.565 | 20.83 / 18.16 | 0.8410 | 17.2 | 8.22 | 245 |
| medium | 64 | 22.588 | 21.57 / 20.56 | 0.8510 | 316.2 | 8.44 | 517 |
| high | 64 | 22.588 | 21.50 / 19.71 | 0.8555 | 2113.8 | 8.34 | 2352 |
| low | 32 | 22.268 | 23.93 / 21.06 | 0.8817 | 15.3 | 8.05 | 250 |
| medium | 32 | 22.282 | 22.83 / 19.09 | 0.8702 | 315.5 | 8.28 | 537 |

`medium` buys +0.02 dB on the weight metric over `low` at roughly 18x the W-metric compute window; `high` adds nothing measurable over `medium` while costing 2113.8 s in that W-metric compute window (about 123x `low`; a pure-SVD-only estimate gives a larger ~731x ratio, 2046.8 s vs 2.8 s on the 494 layers) and pushing the full-model CLI PTQ from 245 s to 2352 s (~9.6x). The simulated end-to-end differences swing by ±1 dB in both directions between ranks and do not track the tiny weight-metric gain, so `low` stays the production default. `medium` and `high` remain opt-in diagnostics; `calibrate_precision="high"` is the route that exercises the CUDA float64 `driver="gesvd"` solver. On an ill-conditioned 128x96 synthetic matrix with singular values spanning 1e-6..1, both `gesvd` and the default solver route reach the same float64 reconstruction error (~9.5e-3), so `high` is about explicit solver routing and robustness rather than a measured accuracy gain on well-behaved weights.

<span style="color:green;">svd_refine_iters</span> (default <span style="color:green;">0</span>) enables alternating SVD refinement of the low-rank/residual split. The one-shot split picks the low-rank branch from the smoothed weight's singular directions alone, so it cannot know what the residual quantizer will get wrong. Each refinement round simulates quantizing the current residual, re-decomposes `weight - dequant(quantize(residual))`, and re-anchors the residual on `weight`, letting the low-rank branch absorb the residual quantizer's error pattern. `0` keeps the original one-shot behavior.

Each round adds one SVD per layer, so `svd_refine_iters=N` costs roughly `N+1` times the low-rank portion of PTQ time (the `quantization_s` column above). The table below is the relative L2 error of the reconstruction the runtime actually evaluates, `up @ down + dequant(quantize(residual))`, on a single **256x128** spectral-decay weight at **rank=32** (`make_spectral_decay_weight` from the test helpers, `calibrate_precision="low"`, **bfloat16**):

| svd_refine_iters | NVFP4 rel L2 | INT4 rel L2 |
| :---: | :---: | :---: |
| 0 | 0.024128 | 0.026423 |
| 1 | 0.019196 | 0.021266 |
| 2 | 0.017313 | 0.019715 |
| 5 | <span style="color:green;">0.015490</span> | <span style="color:green;">0.018608</span> |
| 10 | 0.014506 | 0.018134 |

The returns flatten quickly, and they survive on real weights: averaged over 14 PixArt-Sigma attention and feed-forward layers with real calibration activations, **5** rounds cut weight error by **7.8-8.9%** and layer output error by **17.4-18.2%** relative to the one-shot split, for both formats.

These are still single-layer reconstruction numbers, not end-to-end image metrics. Treat them as a guide to where the returns flatten rather than as an expected PSNR gain, and measure PSNR on your own model before committing to a round count.

The same alternating refinement was calibrated end-to-end on **FLUX.1-dev** (494 quantized linears, `svdq_nvfp4_r{64,32}_dq`, `calibrate_precision="low"`, 4 prompts, 1024x1024, 28 steps, seed 42) with the same deterministic metrics as above. The adoption bar was pre-registered at +0.5 dB on both `PSNR_w` and the simulated end-to-end PSNR versus the same-rank `svd_refine_iters=0`, with SSIM not lower and the worst prompt within 0.20 dB of the baseline:

| svd_refine_iters | rank | PSNR_w (dB) | dPSNR_w | sim PSNR mean / min (dB) | dPSNR_sim | sim SSIM mean | W-metric compute (s) | CLI PTQ wall (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 64 | 22.565 | - | 20.83 / 18.16 | - | 0.8410 | 17.2 | 245 |
| 1 | 64 | 22.769 | +0.20 | 23.43 / 21.29 | +2.61 | 0.8853 | 24.8 | 198 |
| 2 | 64 | 22.911 | +0.35 | 22.18 / 21.19 | +1.35 | 0.8772 | 32.9 | 225 |
| 0 | 32 | 22.268 | - | 23.93 / 21.06 | - | 0.8817 | 15.3 | 250 |
| 1 | 32 | 22.375 | +0.11 | 21.78 / 20.56 | -2.15 | 0.8493 | 22.1 | 272 |
| 2 | 32 | 22.455 | +0.19 | 20.65 / 19.92 | -3.28 | 0.8316 | 28.9 | 282 |

The weight metric improves monotonically with more rounds, but the gain stays below the 0.5 dB adoption bar at both ranks (+0.11 to +0.35 dB). The simulated end-to-end effect is rank-dependent: at rank 64, `svd_refine_iters=1` raises the simulated PSNR by +2.61 dB and SSIM by +0.044, while at rank 32 both `1` and `2` lower the simulated PSNR by 2.1-3.3 dB. CLI single-run PSNR cannot arbitrate these differences because the A/A noise floor (~28-33 dB between identical runs) is far wider than the effect size. The pre-registered conclusion is therefore **not recommended as a default change**: the default stays `svd_refine_iters=0`, and `svd_refine_iters=1` remains an experimental opt-in knob worth validating on your own model if the rank-64 simulated gain holds for your prompts. Refinement adds one SVD per round (about +8 s for one round / +16 s for two rounds at low precision), which is small next to the rest of end-to-end PTQ; the PTQ wall column is dominated by host-side packing work and varies by ~20% between runs. The option is currently valid only for INT4 and NVFP4 SVDQuant types (`svdq_int4_*` / `svdq_nvfp4_*`); other SVDQ precisions reject a non-zero value in `QuantizeConfig` validation.

```python
quant_config = QuantizeConfig(
  quant_type="svdq_nvfp4_r32",
  calibrate_fn=calibrate_fn,
  serialize_to="./FLUX.2-klein-4B-svdq-nvfp4/",
  svdq_kwargs={
    "svd_refine_iters": 1,  # experimental opt-in, not the default
  },
)
pipe.transformer = cache_dit.quantize(pipe.transformer, quant_config)
```

<span style="color:green;">nvfp4_residual_scale_search</span> (default <span style="color:green;">default</span>) selects the offline block-scale packing of the NVFP4 residual weight. `default` keeps the original per-16 round-to-nearest scales (`channel = row_amax / (448 * 6)`), so existing checkpoints and behavior stay bit-identical. `4o6` mirrors the native NVFP4 Four Over Six search (see [NVFP4 Weight Scale Search](#nvfp4-weight-scale-search)): the channel scale uses a `6 * 256` denominator and each 16-value block takes the lower-MSE E4M3 block scale between `M=6` (`block_amax / 6`) and `M=4` (`block_amax / 4`). Only the packed residual scales change; the smooth factors, the low-rank branch, the runtime GEMM/LoRA kernels and the checkpoint schema stay untouched.

Measured on FLUX.1-dev (`svdq_nvfp4_r32_dq`, 494 quantized linears, fixed 2 prompts x 5 timesteps, single-step velocity relative L2 against BF16): `default` `0.08554` to `4o6` `0.08296` (**-3.02%** mean; -3.95% / -1.84% per prompt). Offline quantization time grows from ~9.0s to ~20.1s (2.2x), while per-forward latency is unchanged (0.08066s vs 0.08066s measured interleaved, +0.0015%). The velocity gain is below the 5% adoption bar, so `default` remains the default and `4o6` is an opt-in accuracy/research knob. The option is only valid for NVFP4 SVDQuant types (other SVDQ precisions reject a non-default value) and is available through `--svdq-config nvfp4_residual_scale_search=4o6`.

```python
quant_config = QuantizeConfig(
  quant_type="svdq_nvfp4_r32",
  calibrate_fn=calibrate_fn,
  serialize_to="./FLUX.2-klein-4B-svdq-nvfp4/",
  svdq_kwargs={
    "nvfp4_residual_scale_search": "4o6",
  },
)
pipe.transformer = cache_dit.quantize(pipe.transformer, quant_config)
```

<span style="color:green;">Step 4</span>: The **FLUX.2-klein-4B-svdq** directory now contains: <span style="color:green;">{quant_type}.safetensors</span> (for example, <span style="color:green;">svdq_int4_r32.safetensors</span> or <span style="color:green;">svdq_nvfp4_r32.safetensors</span>) and <span style="color:green;">quant_config.json</span>. The quantized model can be loaded with <span style="color:#c77dff;">cache_dit.load(...)</span> for inference or further fine-tuning. For example:

```python
# 4.1 First, keep in CPU for now.
pipe = Flux2KleinPipeline.from_pretrained(...) 
# 4.2 Load the quantized model for inference.
pipe.transformer = cache_dit.load(pipe.transformer, "./FLUX.2-klein-4B-svdq/")
pipe.to("cuda") # Transfer the model to GPU for inference.
```

For SVDQuant, <span style="color:green;">serialize_to</span> should point to a directory. Cache-DiT normalizes the checkpoint name to <span style="color:green;">{quant_type}.safetensors</span>, writes a sibling <span style="color:green;">quant_config.json</span>, and lets <span style="color:#c77dff;">cache_dit.load(...)</span> recover the real checkpoint path directly from that directory. Performance comparison between SVDQuant W4A4 and full precision BF16 for FLUX.2-klein-4B is listed below: 

![flux2_klein_4b_svdq](../assets/flux2_klein_4b_svdq.png)

The full benchmark report for FLUX.2-klein-4B SVDQuant (W4A4) is listed below. The SVDQuant W4A4 quantized model can achieve around <span style="color:green;">2.5x</span> memory reduction for transformer weights, around <span style="color:green;">1.7x</span> speedup in latency, while maintaining good output quality (the output images are almost the same as the full precision model).

| stage | resolution  | avg_latency_s | peak_memory_gb | transformer_gb |
| :---: | :---: | :---: | :---: | :---: |
| float_reference | 1024x1024 | 2.1302 | 17.3245 | 7.2188 |
| memory_quantized | 1024x1024 | 1.2520 | 12.3916 | 2.2761 |
| loaded_quantized | 1024x1024 | 1.2410  | 12.3883 | 2.2761 |

Notes: **full_blocks** means all transformer blocks are quantized; **memory_quantized** means the quantized model is in memory; **loaded_quantized** means the quantized model is reloaded from disk with <span style="color:#c77dff;">cache_dit.load(...)</span>.

SVDQuant in Cache-DiT is compatible with <span style="color:#c77dff;">torch.compile</span>, and users can further speed up the quantized model with compilation. The performance comparison between eager and compiled mode for SVDQuant W4A4 is listed below:

| stage | resolution | avg_latency_s | latency_delta | speedup_vs_eager |
| :---: | :---: | :---: | :---: | :---: |
| quantized + eager | 1024x1024 | 1.2689 | 0.0000 | 1.0000x |
| quantized + compile | 1024x1024 | 1.0161 | -0.2528 | <span style="color:green;">1.2488x</span> |

Cache-DiT also has an NVFP4 PTQ path for Blackwell. On a <span style="color:#c77dff;">RTX 5090 (sm120)</span> validation run with <span style="color:#c77dff;">FLUX.2-klein-4B</span>, <span style="color:#c77dff;">svdq_nvfp4_r32</span>, <span style="color:#c77dff;">runtime_kernel="native"</span>, <span style="color:#c77dff;">512x512</span>, <span style="color:#c77dff;">4</span> denoising steps, <span style="color:#c77dff;">benchmark_runs=3</span>, and <span style="color:#c77dff;">warmup_runs=1</span>, the full e2e example completed end-to-end for in-memory inference, checkpoint reload, and compiled quantized execution:

| stage | resolution | latency_s | speedup | peak_memory_gb | psnr |
| :---: | :---: | :---: | :---: | :---: | :---: |
| baseline | 512x512 | 0.3043 | 1.0000x | 15.5402 | - |
| memory_quantized | 512x512 | 0.1725 | <span style="color:green;">1.7641x</span> | 10.7098 | 17.0449 |
| loaded_quantized | 512x512 | 0.1764 | <span style="color:green;">1.7251x</span> | 10.7127 | 15.5375 |
| compiled_quantized | 512x512 | 0.1430 | <span style="color:green;">2.1280x</span> | 10.7127 | 16.1652 |

In that validation, the loaded transformer reported <span style="color:#c77dff;">precision == "nvfp4"</span>, confirming that the serialized PTQ checkpoint preserved the NVFP4 precision metadata rather than silently falling back to INT4. 

![flux2_klein_4b_svdq_nvfp4_512](../assets/flux2_klein_4b_svdq_nvfp4_512.png)

Under the same <span style="color:#c77dff;">svdq_nvfp4_r32</span> + <span style="color:#c77dff;">runtime_kernel="native"</span> setup, rerunning the full e2e example at <span style="color:#c77dff;">1024x1024</span> on the same <span style="color:#c77dff;">RTX 5090 (sm120)</span> kept the same stage ordering while shifting the absolute runtime and memory envelope upward:

| stage | resolution | latency_s | speedup | peak_memory_gb | psnr |
| :---: | :---: | :---: | :---: | :---: | :---: |
| baseline | 1024x1024 | 0.9703 | 1.0000x | 17.3245 | - |
| memory_quantized | 1024x1024 | 0.5754 | <span style="color:green;">1.6862x</span> | 12.4963 | 20.1529 |
| loaded_quantized | 1024x1024 | 0.5851 | <span style="color:green;">1.6584x</span> | 12.4969 | 19.9014 |
| compiled_quantized | 1024x1024 | 0.4742 | <span style="color:green;">2.0458x</span> | 12.4969 | 21.2930 |

For this <span style="color:#c77dff;">1024x1024</span> run, the transformer CUDA footprint again dropped from <span style="color:#c77dff;">7.2188 GiB</span> in the baseline to <span style="color:#c77dff;">2.3850 GiB</span> in all three quantized stages, while the compiled stage remained the fastest steady-state path. 

![flux2_klein_4b_svdq_nvfp4_1024](../assets/flux2_klein_4b_svdq_nvfp4_1024.png)

<details markdown="1">
<summary>How to use SVDQ in Nunchaku with Cache-DiT?</summary>

**FAQ: Can I use Cache-DiT's SVDQuant support for Nunchaku int4 models?**

Yes, Cache-DiT also supports the caching and context parallelism scheme for int4 models from official Nunchaku library. Users can leverage Cache-DiT to speed up Nunchaku 4-bits W4A4 models. <span style="color:green;">**But we recommend users to use Cache-DiT's native SVDQuant support for better compatibility and usability**.</span>

```python
import cache_dit
from diffusers import QwenImagePipeline
from nunchaku import NunchakuQwenImageTransformer2DModel

transformer = NunchakuQwenImageTransformer2DModel.from_pretrained(
  f"path-to/svdq-int4_r32-qwen-image.safetensors"
)
pipe = QwenImagePipeline.from_pretrained(
  "Qwen/Qwen-Image", transformer=transformer, torch_dtype=torch.bfloat16,
).to("cuda")

cache_dit.enable_cache(pipe, cache_config=..., parallelism_config=...)
```
</details>


## SVDQuant-FP8 (W8A8)

<span style="color:#c77dff;">svdq_fp8_r32_dq</span>, <span style="color:#c77dff;">svdq_fp8_r64_dq</span>, and <span style="color:#c77dff;">svdq_fp8_r128_dq</span> keep the SVDQuant low-rank correction but quantize the residual weight and activation to E4M3 instead of 4-bit formats. This provides rank-dependent accuracy choices for compute-bound, precision-sensitive layers. Larger ranks generally reduce weight error at a small additional kernel and memory cost; rank 128 is the safest default when accuracy matters more than the extra overhead.

The producer fuses per-token activation quantization with the BF16 low-rank down projection. The GEMM accumulates the E4M3 residual product and BF16 low-rank up projection into the same FP32 accumulator; there is no standalone BF16 GEMM or second pass over the dense output. Only sm120 or newer is supported, and ranks 32, 64, and 128 are available.

### SVDQ-FP8 DQ

The default DQ smooth strategy is <span style="color:#c77dff;">identity</span>, matching SVDQ W4A4 DQ. It needs no calibration data and no extra `svdq_kwargs`:

```python
pipe.transformer = cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="svdq_fp8_r32_dq"),
)
```

The generate CLI accepts <span style="color:#c77dff;">--quantize-config quant_type=svdq_fp8_r{32|64|128}_dq</span>.

The DQ-only <span style="color:#c77dff;">weight</span> and <span style="color:#c77dff;">weight_inv</span> strategies are optional zero-calibration heuristics, not defaults. They derive a per-input-channel scale from weight spans and can change which directions the low-rank SVD retains, but they do not use real activation outliers and are not a substitute for PTQ calibration. Measure the target model before opting in; `weight` is not accepted by the PTQ workflow.

### SVDQ-FP8 PTQ

Use <span style="color:#c77dff;">svdq_fp8_r{32|64|128}</span> without the `_dq` suffix and provide <span style="color:#c77dff;">calibrate_fn</span>. PTQ always uses <span style="color:#c77dff;">smooth_strategy="activation"</span>: each calibration forward updates a per-input-channel activation span, and the smooth scale is computed from those spans and the weight spans. Layers not observed during calibration are skipped rather than partially quantized with an invented scale.

```python
def calibrate_fn(module):
  for batch in calibration_batches:
    module(batch)

quant_config = QuantizeConfig(
  quant_type="svdq_fp8_r128",
  calibrate_fn=calibrate_fn,
  serialize_to="./FLUX.1-dev-svdq-fp8-r128-ptq/",
)
pipe.transformer = cache_dit.quantize(pipe.transformer, quant_config)
```

For SVDQ-FP8 PTQ, <span style="color:#c77dff;">serialize_to</span> is optional: omit it for an in-memory quantized model, or set it to produce a reusable checkpoint. Unlike SVDQ-FP8, W4A4 PTQ requires a serialization destination.

### Calibration-span sidecars

SVDQ PTQ needs exactly one calibration source. `calibrate_fn` runs calibration forward passes at
quantization time; `svdq_kwargs["calibration_spans_path"]` points at a **calibration-span sidecar**
built earlier by `build_svdq_calibration_spans`, and quantization then runs no forward pass at all:

```python
from cache_dit.quantization import QuantizeConfig

quant_config = QuantizeConfig(
  quant_type="svdq_nvfp4_r32",
  svdq_kwargs={"calibration_spans_path": "/path/to/calibration-sidecar"},
)
transformer = cache_dit.quantize(transformer, quant_config)
```

- `calibrate_fn` and `calibration_spans_path` are mutually exclusive, and omitting both raises a
  `ValueError` that names `build_svdq_calibration_spans`.
- With a sidecar, `serialize_to` may stay `None` for every family, so in-memory PTQ is available for
  all eight canonical families. Without a sidecar the legacy rule is unchanged
  (`serialize_to must be set for SVDQuant PTQ workflow.` for `int4`/`nvfp4`/`w4a8`/`w6a6`).
- `calibration_spans_path` is only accepted by PTQ (`non-_dq`) quant types; a dynamic-quantization
  type rejects it.
- A sidecar both quantizes identically to a `calibrate_fn` run on the same calibration data
  (bitwise-identical `state_dict()`) and quantizes the same layers, because the producer reuses the
  online collectors.
- The sidecar must be built for the same quant family (alias spellings interchange), rank,
  `calibrate_precision`, calibration dtypes and parallel topology as the consuming run; non-W4A4
  spans must also carry the model's activation dtype (a BF16 sidecar is rejected for an FP32
  model). Every mismatch fails closed before a layer is quantized.
- A checkpoint never records the sidecar directory. `quant_config.json` and the safetensors
  metadata strip `calibration_spans_path` and record `calibration_spans_sha256` (the sidecar content
  digest) instead, so `cache_dit.load(transformer, path)` and — for component/pipeline saves made
  with `save_quantized_component`/`save_quantized_pipeline` — `load_quantized_component` and
  `load_quantized_pipeline_components` all work after the sidecar directory is deleted.

### SVDQ-FP8 checkpoint save/load

Both DQ and PTQ support checkpoint serialization. Cache-DiT writes <span style="color:green;">{quant_type}.safetensors</span> and a sibling <span style="color:green;">quant_config.json</span>. Load the checkpoint into a fresh float transformer with <span style="color:#c77dff;">cache_dit.load(transformer, path)</span>, where `path` can be the checkpoint file, its directory, or a matching `QuantizeConfig`. The manifest records `precision="fp8"`, so FP8 checkpoints never enter the W4A4 unpacking path.

```python
quant_config = QuantizeConfig(
  quant_type="svdq_fp8_r128_dq",
  serialize_to="./FLUX.1-dev-svdq-fp8-r128/",
  svdq_kwargs={"quantize_device": "cuda"},
)
pipe.transformer = cache_dit.quantize(pipe.transformer, quant_config)

# Later, construct the same float transformer and restore the packed weights:
pipe.transformer = cache_dit.load(pipe.transformer, "./FLUX.1-dev-svdq-fp8-r128/")
```

The converter CLI also accepts FP8 DQ types, for example <span style="color:#c77dff;">python3 -m cache_dit.convert --quantize-config svdq_fp8_r128_dq ...</span>. Checkpoint loading supports ordinary single-GPU modules and tensor-parallel targets: SVDQ-FP8 TP checkpoints gather logical per-rank tensors with W8A8-specific shard rules (colwise: `qweight`/`wscales`/`bias`/`proj_up` concatenated on the output axis, `proj_down`/`smooth_factor` stacked per rank; rowwise: `qweight`/`proj_down`/`smooth_factor` split on the input axis, `wscales`/`proj_up` stacked per rank, `bias` replicated), and `load_svdq` shards either a TP-gathered checkpoint (requires a matching TP target) or a single-GPU checkpoint into local `SVDQW8A8Linear`/`SVDQW8A8ShardLinear` modules; layerwise-offload checkpoint paths are still rejected. Per-rank baked TP checkpoints (written by the converter with `--parallel-config 'tp=N'`) are loaded with `load_quantized_component(..., assign_local=True, tp_rank=rank)` (or `load_svdq(..., assign_local=True, tp_plan=..., tp_rank=rank)`), restore each rank's local slices without re-quantization, and are then wrapped by `apply_tensor_parallel_plan`. Online SVDQ-FP8 quantization supports the default PyTorch DTensor TP path (`SVDQW8A8ShardLinear`, row-wise all-reduce) and the explicit native zero-DTensor TP path (including TP2 2D SP and SM120 TP overlap). SVDQ-FP8 supports <span style="color:#c77dff;">fused_mlp=True</span> through its W8A8 GEMM epilogues and producers (full-chain fusion requires `smooth_strategy="identity"`; other smooth strategies fall back to epilogue-only fusion, see [SVDQ with Fused MLP](#svdq-with-fused-mlp)); other SVDQ precisions still reject it.

Every canonical SVDQ family (`int4`, `nvfp4`, `fp8`/`w8a8`, `w4a8`, `w6a6`/`fp6`, `w1a4`, `w2a4`, `w3a4`) shares one online runtime tensor-parallel path. `config.py::SVDQ_FAMILY_RANKS` is the single rank authority: `QuantizeConfig` validates the rank before creating any checkpoint directory, and `validate_linear_geometry` reuses the same table. The default PyTorch DTensor TP path uses per-family shard wrappers (`SVDQW4A4ShardLinear`, `SVDQW8A8ShardLinear`, `SVDQW4A8ShardLinear`, `SVDQW6A6ShardLinear`, `SVDQWNA4ShardLinear`): colwise ranks concatenate output-axis tensors and stack per-rank projections, rowwise ranks quantize their local `K` slice and finish with a local `all_reduce(SUM)` plus one bias add. The native zero-DTensor TP path (`TensorParallelLinear` holding plain local modules) mirrors the same math without DTensor weights. Under colwise TP, a non-identity `smooth_strategy` (`weight`, `weight_inv`, or PTQ `activation`) reduces one shared weight span across the TP group with `all_reduce(MAX)` before computing the smooth scale (`compute_local_weight_span`; W4A4 reduces in the math dtype, the A8 and packed families in FP32), so `smooth_factor` and `smooth_factor_orig` are replicated and bit-identical across ranks. Non-divisible logical dimensions are allowed: each rank takes its `local_chunk_bounds` slice of `K`, pads its own buffers, and an empty local shard raises `ValueError` instead of quantizing a zero-width slice. TP checkpoints written by the default (non-baked) save path store the per-rank local padded buffers concatenated or stacked by the family rule table (colwise output-axis concatenation, rowwise `K` concatenation, per-rank derived projections and scales stacked); that assembled layout is bound to the TP degree that produced it instead of being a TP-independent logical view of the global `N`/`K` geometry, so it must be loaded into a target sharded with the same degree (the same `--parallel-config tp=N`, and `load_svdq` raises a `ValueError` naming both degrees for any other target, including a plain non-TP module); if the ranks own differently shaped local shards the legacy gather cannot assemble one checkpoint tensor and raises `NotImplementedError`, so write per-rank baked checkpoints instead (`_tp_baked_local_shards=True` online, or `cache-dit-convert --parallel-config 'tp=N'` for `_dq`) and restore them with `load_svdq(..., assign_local=True, tp_plan=..., tp_rank=rank)` without re-quantization, which is also the way to read rank-local shards directly. `load_svdq` compares `(canonical_precision, rank, is_dq)`, so the `w8a8`/`fp8` and `fp6`/`w6a6` spellings load each other's checkpoints while a different family or rank is still rejected. `tp_overlap=True` fails closed with a dedicated `ValueError` naming the layer for SVDQ layers without an overlap spec (W4A4, W4A8, W6A6, W1A4/W2A4/W3A4, and W8A8 geometries outside its supported layouts) instead of silently skipping them; only SVDQ W8A8 keeps its overlap path.

## SVDQuant-W4A8

<span style="color:green;">SVDQ-W4A8</span> uses the same per-token E4M3 activation and fused BF16 low-rank branch as SVDQ-FP8, but stores the residual weight as packed E2M1 codes. Its `qweight` buffer is uint8 `[N,K/2]` with even-k in the low nibble and odd-k in the high nibble, so residual-weight storage is half of W8A8. This is a memory-oriented format, not a claim of better accuracy than W8A8; measure the target model before selecting a rank.

DQ uses <span style="color:#c77dff;">svdq_w4a8_r{32|64|128}_dq</span> and defaults to <span style="color:#c77dff;">identity</span> smoothing:

```python
pipe.transformer = cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="svdq_w4a8_r64_dq"),
)
```

The generate CLI accepts the corresponding <span style="color:#c77dff;">--quantize-config quant_type=svdq_w4a8_r{32|64|128}_dq</span> types, and the converter accepts <span style="color:#c77dff;">python3 -m cache_dit.convert --quantize-config svdq_w4a8_r64_dq</span> with BF16 source weights.

PTQ uses the type without `_dq`, for example <span style="color:#c77dff;">svdq_w4a8_r64</span>, plus the same <span style="color:#c77dff;">calibrate_fn</span> and activation-derived smoothing described in the SVDQ-FP8 PTQ section. Unobserved layers are skipped.

Both DQ and PTQ support <span style="color:#c77dff;">serialize_to</span> and <span style="color:#c77dff;">cache_dit.load</span> with checkpoint files, directories, or a matching `QuantizeConfig`. The manifest precision is `w4a8`, which keeps this packed format out of both the W4A4 and W8A8 loaders. W4A8 currently requires sm120+ and BF16 source weights; fused MLP, layerwise offload, and alternate runtime selectors are explicitly rejected, while online runtime TP follows the shared SVDQ rules above.

## SVDQuant W6A6 (MXFP6)

<span style="color:#c77dff;">svdq_fp6_r{32|64|128}_dq</span> (alias <span style="color:#c77dff;">svdq_w6a6_*</span>) quantizes both operands to packed E2M3 and lets the tensor core apply one UE8M0 micro-scale per 32 K elements. Nothing is promoted blockwise in the mainloop: the scale rows go straight into `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X`, and the fused BF16 low-rank branch still shares the FP32 accumulator.

```python
import cache_dit

cache_dit.enable_cache(
  pipe,
  quantize_config=cache_dit.QuantizeConfig(quant_type="svdq_fp6_r32_dq"),
)
```

The generate CLI accepts <span style="color:#c77dff;">--quantize-config quant_type=svdq_fp6_r{32|64|128}_dq</span>; the manifest precision is `fp6`, so the packed layout stays separate from the W4A4/W8A8/W4A8 loaders. Requirements and limits are the same as W4A8: sm120+, BF16 source weights, and no fused MLP or layerwise offload; online runtime TP follows the shared SVDQ rules above.

Packing is the OCP MXFP6 layout: four codes per three bytes, little-endian within each 24-bit group, so K must be a multiple of 128 (96 bytes per 128 elements). The activation producer derives each block exponent from the group amax of the smoothed activation, which means the quantized activation carries its own `[M, K/32]` scale row instead of a per-token vector.

## Native FP6 (MXFP6) Weight-only and W6A6

Cache-DiT includes a native FP6 family in `csrc/kernels/fp6/` for the `cache_dit` quantization backend. Both public types use the OCP MXFP6 E2M3 encoding with one UE8M0 micro-scale per 32 K elements and the canonical CUTLASS 128x128 scale-atom layout:

- <span style="color:#c77dff;">fp6_weight_only</span> (alias `mxfp6_weight_only`): weights are packed once by the native FP6 quantization kernel; activations remain BF16. Each forward expands the packed weight with the native dequantization kernel and calls `F.linear`. Weights and linear geometry are padded to 128 and sliced back automatically.
- <span style="color:#c77dff;">fp6_w6a6</span> (aliases `mxfp6_w6a6`, `w6a6`): both weights and dynamically quantized activations are packed to E2M3 with UE8M0 block scales and evaluated by the SM120 CUTLASS block-scaled MXFP6 collective, with an optional fused BF16 bias.

```python
import cache_dit
from cache_dit import QuantizeConfig

cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="fp6_w6a6"),
)
```

```bash
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config 'fp6_w6a6'
python3 -m cache_dit.generate flux --model-path /PATH/TO/FLUX.1-dev \
  --quantize-config 'fp6_weight_only'
```

Requirements and limits: sm120 (12.0) CUDA device with the compiled `cache_dit._C_ops` extension, BF16 source weights, no DTensor/TP weights, no fused MLP passes, and online-only quantization through `QuantizeConfig` (`calibrate_fn`, `serialize_to`, and `precision_plan` are rejected). Pre-quantized components support `save_quantized_component`/`load_quantized_component` and offline conversion through `cache-dit-convert` with `--torch-dtype bfloat16`. The custom kernels are exposed as `fp6_quantize`, `fp6_dequantize`, and `fp6_gemm` with matching fake implementations for `torch.compile(fullgraph=True)`.

## SVDQuant (W4A4) DQ

Cache-DiT also supports <span style="color:#c77dff;">SVDQ dynamic quantization</span> through quant types ending with <span style="color:green;">_dq</span>, such as <span style="color:#c77dff;">svdq_int4_r32_dq</span>, <span style="color:#c77dff;">svdq_int4_r128_dq</span>, <span style="color:#c77dff;">svdq_nvfp4_r32_dq</span>, and <span style="color:#c77dff;">svdq_nvfp4_r128_dq</span>. By default, this workflow keeps the low-rank SVD branch and, by default, fixes the smooth factor to 1, so users do not need to provide a calibration callback or a serialization directory.

The DQ runtime routing is identical to PTQ: INT4 and NVFP4 both default to the native W4A4 GEMM. Explicit <span style="color:#c77dff;">runtime_kernel="native"</span> selects that same native kernel; <span style="color:#c77dff;">cute</span> and the three <span style="color:#c77dff;">flashinfer</span> spellings are NVFP4-only opt-in paths (see [SVDQ Runtime Kernel](#svdq-runtime-kernel) for the runtime × lora_layout semantics and the native/cute/FlashInfer comparison tables). Only <span style="color:#c77dff;">None</span>, <span style="color:#c77dff;">native</span>, <span style="color:#c77dff;">cute</span>, <span style="color:#c77dff;">flashinfer</span>, <span style="color:#c77dff;">flashinfer+cute-dsl</span>, and <span style="color:#c77dff;">flashinfer+cutlass-sm120</span> are accepted.

Under the hood, cache-dit now treats this as an explicit backend-local smooth-strategy choice: DQ uses the identity smooth vector by default, while PTQ continues to use activation-derived smoothing. The public DQ behavior does not change, but this separation makes it easier to add future opt-in smooth strategies without redefining the meaning of existing `_dq` quant types.

The default DQ usage keeps the identity smooth vector and does not require any extra `svdq_kwargs`:

```python
import cache_dit
from cache_dit import QuantizeConfig

# 0. use 'enable_cache' API with the default identity-smooth DQ.
cache_dit.enable_cache(
  pipe,
  quantize_config=QuantizeConfig(
    quant_type="svdq_int4_r32_dq",
  ),
)

# 1. or directly call the `quantize` API for more fine-grained control.
pipe.transformer = cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(
    quant_type="svdq_int4_r32_dq",
  ),
)
```

The NVFP4 DQ path uses the same flow and selects the native GEMM by default. Set `runtime_kernel="cute"` only to opt in to the CuTe validation path:

```python
pipe.transformer = cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(
    quant_type="svdq_nvfp4_r32_dq",
  ),
)
```

The avaliable DQ smooth strategies are not limited to the identity smooth vector. We have also implemented some experimental heuristics that derive non-trivial smooth factors from weight statistics alone, without any activation calibration. These heuristics are inspired by the mathematical form of the PTQ smooth factor, but they intentionally ignore the activation term and only use weight statistics to compute the smooth factors. For example, users can set the `smooth_strategy` in `svdq_kwargs` to `weight`, `weight_inv`, or `few_shot` to enable these non-default DQ modes:

```python
import cache_dit
from cache_dit import QuantizeConfig

cache_dit.enable_cache(
  pipe,
  quantize_config=QuantizeConfig(
    quant_type="svdq_int4_r32_dq",
    svdq_kwargs={"smooth_strategy": "weight"},
  ),
)
```

These experimental modes still avoid activation calibration, but derive non-trivial per-channel smooth factors from weight statistics alone. They are currently available as opt-in Python API settings rather than dedicated CLI shortcuts. For the shared generate helpers, Cache-DiT also exposes <span style="color:#c77dff;">--svdq-{int4|nvfp4|fp8}-r{32|64|128}-dq</span> as quick DQ entry points (INT4 and NVFP4 additionally accept rank 256). The mathematical difference between the DQ smooth strategies is listed below.

<span style="color:green;">identity</span>: use the unit smooth vector directly.

$$
s_i = 1
$$

This keeps the current zero-calibration DQ behavior unchanged. The low-rank decomposition is applied directly to the original weight matrix, so the entire DQ approximation is driven only by the weight tensor and the target rank.

<span style="color:green;">weight</span>: replace the activation term with a constant proxy and build a purely weight-derived smooth factor. In the current implementation, PTQ uses the following smooth scale:

$$
s_i = \frac{a_i^\alpha}{w_i^{1-\alpha}}
$$

The weight-only DQ heuristic starts from:

$$
\hat{s}_i = w_i^{-(1-\alpha)}
$$

Here `w_i` denotes the per-input-channel weight span. Cache-DiT then stabilizes this raw heuristic by geometric-mean normalization and explicit clipping:

$$
s_i = \operatorname{clip}\!\left(\frac{\hat{s}_i}{\exp\left(\frac{1}{n}\sum_j \log \hat{s}_j\right)},\ 0.25,\ 4.0\right)
$$

Intuitively, <span style="color:#c77dff;">identity</span> does not redistribute any quantization difficulty across channels, while <span style="color:#c77dff;">weight</span> tries to equalize channels using weight statistics alone. Because it has no access to real activation outliers, it should be treated as an experimental heuristic rather than a replacement for PTQ smoothing.

<span style="color:green;">weight_inv</span>: use the same weight-only proxy, but flip the exponent direction so that channels with larger weight span receive larger smooth factors.

$$
\hat{s}_i^{\mathrm{inv}} = w_i^{1-\alpha}
$$

Cache-DiT then applies the same geometric-mean normalization and clipping.

Intuitively, <span style="color:green;">weight_inv</span> does the opposite trade-off of <span style="color:green;">weight</span>: it intentionally makes the weight tensor harder to quantize on large-span channels, but it may reduce activation quantization difficulty because those activation channels are divided by a larger smooth factor at runtime. For examples:

```bash
# default: identity smooth strategy
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config smooth_strategy=identity,calibrate_precision=low

# experimental: weight-only heuristic
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config smooth_strategy=weight,calibrate_precision=low

# experimental: bias the trade-off toward easier activation quantization
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config smooth_strategy=weight_inv,calibrate_precision=low

# high-rank are recommended for better precision while using SVDQ DQ, e.g, 256.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r256_dq \
  --svdq-config smooth_strategy=identity,calibrate_precision=low

# higher SVD decomposition precision may be helpful for better DQ accuracy.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r256_dq \
  --svdq-config smooth_strategy=identity,calibrate_precision=medium
```

Here are some preliminary results on the impact of identity, weight-only, and weight_inv heuristics DQ smooth strategies for a SVDQ DQ sweep on FLUX.2-klein-4B. 

|baseline (bf16)| identity (default) | weight-only heuristic | weight_inv heuristic |
| :---: | :---: | :---: | :---: |
| 2.13s | 1.28s | 1.28s | 1.28s |
|-| PSNR: 28.71 | PSNR: 29.62 | PSNR: 29.35 |
|![](../assets/flux2_klein_4b.1024x1024.C0.png)|![](../assets/flux2_klein_4b.1024x1024.C0_svdq_int4_r128_dq.png)|![](../assets/flux2_klein_4b.1024x1024.C0_svdq_int4_r128_dq_weight.png)|![](../assets/flux2_klein_4b.1024x1024.C0_svdq_int4_r128_dq_weight_inv.png)|

<span style="color:green;">few_shot</span>: delay SVDQ DQ materialization until the runtime has observed a small number of real inference forwards. Cache-DiT will keep the transformer in float mode during the first <span style="color:#c77dff;">few_shot_steps</span> root-module forwards, stream per-layer activation spans by layer name, and after the last observed forward finishes it will relax those activation spans according to a configurable few-shot policy, recompute activation-derived smooth scales, quantize the eligible linear layers in place, and use the quantized transformer from the next forward onward. Checkpoint persistence requires materialization: `.safetensors` is written through `serialize_to` once the controller finalizes (saving an armed but unmaterialized model raises `RuntimeError` in `save_quantized_component`/`save_quantized_pipeline`), and the offline `cache-dit-convert` CLI still rejects `few_shot` because it has no calibration forwards—use runtime `serialize_to` plus the configured forwards instead. `few_shot` is rejected with `ValueError` on the default legacy PyTorch DTensor TP path (`tp=N > 1` without `tp_overlap` or `tp_sequence_parallel`) for **all** SVDQ precisions (W4A4, NVFP4, W8A8, etc.), both in `ParallelismConfig`/`QuantizeConfig` validation and at the low-level SVDQ entry points when `Linear.weight` is a `DTensor` on a mesh of size > 1 (before the few-shot controller is armed). The explicit native zero-DTensor TP path (`tp_overlap=True` or `tp_sequence_parallel=True`, where `TensorParallelLinear` holds plain local weights) still supports W8A8 `few_shot`. Under TP overlap, `tp_overlap_spec` checks depend only on layer geometry/type (never rank-local `is_cuda`), entries are sorted by name before group negotiation, and negotiation rejects rank-local CPU-resident weights group-wide via the existing negotiation rendezvous instead of hanging.

This mode exposes four backend-local knobs:

- <span style="color:#c77dff;">few_shot_steps</span>: number of root-module forwards to observe before quantization. This means transformer/module forward passes, not top-level pipeline invocations, and the count is cumulative on the same armed module. Default: <span style="color:green;">1</span>. That cumulative behavior matters in diffusion pipelines because one pipeline run usually executes the transformer many times. For example, if the same <span style="color:#c77dff;">pipe</span> instance runs a 50-step sample once and then runs another 50-step sample again, the few-shot controller sees roughly 100 root-module forwards in total rather than resetting back to 50 for the second run.
- <span style="color:#c77dff;">few_shot_relax_factor</span>: maximum multiplicative factor applied to activation spans during few-shot relaxation. It must satisfy <span style="color:green;">few_shot_relax_factor >= 1.0</span>, so the observed activation span is preserved or amplified, never reduced. Default: <span style="color:green;">1.5</span>. In practice, values around <span style="color:green;">1.5-2.5</span> are usually the safer starting range; larger values such as <span style="color:green;">4.0</span> can still oversmooth or blur image outputs when the outlier prior becomes too strong.
- <span style="color:#c77dff;">few_shot_relax_top_ratio</span>: fraction of the largest activation spans used to define the few-shot threshold. Default: <span style="color:green;">0.25</span>.
- <span style="color:#c77dff;">few_shot_relax_strategy</span>: how the relax factor is assigned across channels before smooth-scale recomputation. Default: <span style="color:green;">auto</span>. Available values: <span style="color:green;">fixed</span>, <span style="color:green;">top</span>, <span style="color:green;">auto</span>, <span style="color:green;">stable_auto</span>, <span style="color:green;">power</span>, <span style="color:green;">log</span>, and <span style="color:green;">rank</span>.

If the observed activation-span vector is denoted as `a` and the weight-span vector is denoted as `w`, Cache-DiT first computes the threshold corresponding to `1 - few_shot_relax_top_ratio` on `a`, relaxes the activation span, and then recomputes the smooth scale:

$$
s_i^{\mathrm{relaxed}} = \frac{\left(a_i^{\mathrm{relaxed}}\right)^\alpha}{w_i^{1-\alpha}}
$$

It then applies one of the following relax strategies:

For <span style="color:green;">auto</span>, Cache-DiT also relaxes the channels below the threshold, but uses a smaller multiplier for smaller activation spans and caps the largest channels at <span style="color:#c77dff;">few_shot_relax_factor</span>.

$$
m_i = 1 + \left(\text{relax} - 1\right) \cdot \operatorname{clip}\left(\frac{a_i - a_{\min}}{\tau - a_{\min}}, 0, 1\right)
$$

$$
a_i^{\mathrm{relaxed}} = a_i \cdot m_i
$$

For <span style="color:green;">stable_auto</span>, Cache-DiT keeps the same magnitude-aware linear ramp as <span style="color:green;">auto</span>, but snaps that normalized response to a small number of evenly spaced buckets before applying the final relax multiplier. In the current implementation, the bucketized response is:

$$
r_i^{\mathrm{stable}} = \operatorname{round}(8 \cdot r_i^{\mathrm{auto}}) / 8
$$

This does not make the entire runtime path fully deterministic, but it does make the relax policy less sensitive to small first-forward activation-stat fluctuations.

For <span style="color:green;">top</span>:

$$
a_i^{\mathrm{relaxed}} =
\begin{cases}
a_i \cdot \text{relax}, & a_i \geq \tau \\
a_i, & a_i < \tau
\end{cases}
$$

Channels outside the selected top-ratio are kept unchanged.

For <span style="color:green;">fixed</span>:

$$
a_i^{\mathrm{relaxed}} = a_i
$$

This disables the relax step entirely and uses the original activation-derived few-shot smooth scale after recomputation from the unchanged activation span. It is useful as a control/baseline when you want few-shot activation collection without any extra channel-wise amplification. At runtime, this strategy ignores <span style="color:#c77dff;">few_shot_relax_factor</span> and <span style="color:#c77dff;">few_shot_relax_top_ratio</span>.

Here `tau` is the quantile threshold and `a_min` is the minimum activation span in the layer. This makes the relax factor increase monotonically with the observed few-shot activation span while keeping it bounded by the configured maximum.

Internally, Cache-DiT first constructs a strategy-specific normalized response in the unit interval `[0, 1]`, then maps it to the activation-span multiplier:

$$
m_i = 1 + r_i \cdot \left(\text{relax} - 1\right)
$$

We intentionally clamp the intermediate response to `[0, 1]` before this affine map so the final activation-span multiplier is always bounded inside `[1, relax]`. Because <span style="color:#c77dff;">relax</span> is constrained to be at least 1, every channel is either unchanged or amplified; no channel can be shrunk by the few-shot relax step. Since smooth scale is recomputed from the activation span raised to `alpha`, the induced smooth-scale multiplier is bounded more conservatively inside `[1, relax^alpha]`.

That does not mean arbitrarily large factors are safe. A larger factor tells the quantizer to treat the already-large activation-span channels as if they were even more likely to encounter future activation outliers. When that prior becomes too strong, the recomputed smoothing step over-allocates protection to those channels, which often shows up as visibly softer or blurrier image details. If you need a stronger head-channel bias, it is usually better to keep <span style="color:#c77dff;">few_shot_relax_factor</span> moderate and change <span style="color:#c77dff;">few_shot_relax_strategy</span> to <span style="color:green;">power</span> or reduce <span style="color:#c77dff;">few_shot_relax_top_ratio</span>, rather than pushing the factor directly to 4.0.

|baseline (bf16)| DQ only | few-shot 1 steps + auto | few-shot 4 steps + auto |
|:---:|:---:|:---:|:---:|
|![](../assets/svdq_few_shot/flux.1024x1024.C0.png)|![](../assets/svdq_few_shot/flux.1024x1024.C0_svdq_int4_r32_dq.png)|![](../assets/svdq_few_shot/flux.1024x1024.C0_svdq_int4_r32_dq_few_shot_auto.png)|![](../assets/svdq_few_shot/flux.1024x1024.C0_svdq_int4_r32_dq_few_shot_auto_4steps.png)|

The remaining non-trivial strategies reuse the same bounded activation-span multiplier range `[1, few_shot_relax_factor]`, but change how the normalized response is built before that final affine map:

- <span style="color:green;">stable_auto</span>: uses the same linear response as <span style="color:green;">auto</span>, but bucketizes it into a small number of levels so repeated few-shot runs are less sensitive to tiny activation-stat changes.
- <span style="color:green;">power</span>: uses a convex squared response.

$$
r_i^2
$$

This makes the largest activation spans receive much stronger amplification while smaller channels stay closer to 1.
- <span style="color:green;">log</span>: uses a concave log response, so mid/high activation-span channels get lifted earlier than in the linear <span style="color:green;">auto</span> strategy.
- <span style="color:green;">rank</span>: ignores the absolute activation-span gaps and constructs the response from channel rank percentiles, which can be more robust when a layer has a few extreme outliers. 

```python
import cache_dit
from cache_dit import QuantizeConfig

cache_dit.enable_cache(
  pipe,
  quantize_config=QuantizeConfig(
    quant_type="svdq_int4_r32_dq",
    svdq_kwargs={
      "smooth_strategy": "few_shot",
      "few_shot_steps": 1,
      "few_shot_relax_factor": 1.5,
      "few_shot_relax_top_ratio": 0.25,
      "few_shot_relax_strategy": "auto",
      # Optional: request compile after runtime quantization finishes.
      "few_shot_auto_compile": True,
    },
  ),
)
```

When <span style="color:#c77dff;">few_shot_auto_compile</span> is enabled, helper flows may defer transformer compilation until the runtime quantization step finishes. This means the warmup forwards stay in float mode, while the next forward after quantization runs on the quantized + compiled transformer.

If no owner-level deferred compile callback is registered, Cache-DiT falls back to compiling the quantized root module in-place with <span style="color:#c77dff;">nn.Module.compile()</span>. When the root module is a diffusers transformer that exposes <span style="color:#c77dff;">compile_repeated_blocks()</span>, that regional compile path is still preferred.

The same workflow is available from the generate CLI through <span style="color:#c77dff;">--quantize-config quant_type=...</span> and <span style="color:#c77dff;">--svdq-config</span>:

```bash  
# few-shot activation-derived DQ: sample one runtime forward, then quantize.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config few_shot_steps=1,few_shot_relax_factor=1.5,few_shot_relax_top_ratio=0.25,smooth_strategy=few_shot

# few-shot fixed: keep the observed activation span unchanged, then recompute smooth scale.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config few_shot_steps=1,few_shot_relax_strategy=fixed,smooth_strategy=few_shot

# few-shot auto relax: larger activation spans receive larger relax factors, capped at 1.5.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config few_shot_steps=1,few_shot_relax_factor=1.5,few_shot_relax_top_ratio=0.25,few_shot_relax_strategy=auto,smooth_strategy=few_shot

# few-shot stable_auto relax: keep the same auto trend, but bucketize it for better stability.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config few_shot_steps=1,few_shot_relax_factor=1.5,few_shot_relax_top_ratio=0.25,few_shot_relax_strategy=stable_auto,smooth_strategy=few_shot

# few-shot power relax: focus the extra amplification on the largest channels.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config few_shot_steps=1,few_shot_relax_factor=1.5,few_shot_relax_top_ratio=0.25,few_shot_relax_strategy=power,smooth_strategy=few_shot

# few-shot rank relax: assign relax factors from channel rank percentiles.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config few_shot_steps=1,few_shot_relax_factor=1.5,few_shot_relax_top_ratio=0.25,few_shot_relax_strategy=rank,smooth_strategy=few_shot

# few-shot + deferred compile after runtime quantization completes.
python -m cache_dit.generate flux2_klein_4b --quantize-config quant_type=svdq_int4_r128_dq \
  --svdq-config few_shot_steps=1,few_shot_auto_compile=true,smooth_strategy=few_shot

# Tip: increase `few_shot_steps` from 1 to a larger number if you want to collect more
# transformer/module forwards before few-shot materialization. The counter is cumulative on the
# same armed module, so two runs of the same 50-step pipeline already contribute about 100
# forwards in total. Larger values can improve few-shot DQ accuracy, but they also increase the
# runtime quantization latency because more warmup forwards are needed before quantization happens.
```

Unlike the PTQ workflow, SVDQ dynamic quantization does not require <span style="color:#c77dff;">calibrate_fn</span>. The default identity mode runs directly in memory; identity, weight, and weight-inv modes may also set <span style="color:#c77dff;">serialize_to</span> and reload with <span style="color:#c77dff;">load()</span>. The few-shot mode remains in-memory only: it delays materialization to runtime and cannot be emitted as an offline checkpoint.

At the backend-config level, this means DQ currently supports <span style="color:#c77dff;">identity</span> by default, experimental <span style="color:#c77dff;">weight</span> / <span style="color:#c77dff;">weight_inv</span> heuristics, and the runtime-activated <span style="color:#c77dff;">few_shot</span> mode as explicit opt-ins. In the CLI, this is controlled by <span style="color:#c77dff;">--svdq-config smooth_strategy=...</span>, whose default value is <span style="color:#c77dff;">identity</span>. PTQ keeps the activation-derived strategy and serialized checkpoint workflow. We will support more smooth strategies in the future, and this separation makes it easier to add those as opt-in extensions without redefining the meaning of existing `_dq` quant types.

The CLI also exposes <span style="color:#c77dff;">--svdq-config calibrate_precision=...</span> for the SVDQ decomposition math. For DQ, the default remains <span style="color:#c77dff;">low</span> to preserve the shipped fast path, but users can now explicitly select <span style="color:#c77dff;">medium</span> or <span style="color:#c77dff;">high</span> when they want a different accuracy / quantization-time trade-off. The few-shot CLI also exposes the <span style="color:#c77dff;">few_shot_steps</span>, <span style="color:#c77dff;">few_shot_relax_factor</span>, <span style="color:#c77dff;">few_shot_relax_top_ratio</span>, <span style="color:#c77dff;">few_shot_relax_strategy</span>, and <span style="color:#c77dff;">few_shot_auto_compile</span> keys of <span style="color:#c77dff;">--svdq-config</span>. In the shared helper flow, top-level <span style="color:#c77dff;">--compile-config 'transformer'</span> is treated as a compatibility alias for few-shot runs, while <span style="color:#c77dff;">few_shot_auto_compile=true</span> is the precise switch that means "compile only after runtime quantization completes". The parser also accepts <span style="color:#c77dff;">top_q4</span> as an alias of <span style="color:#c77dff;">top</span>, but <span style="color:#c77dff;">fixed</span>, <span style="color:#c77dff;">top</span>, <span style="color:#c77dff;">auto</span>, <span style="color:#c77dff;">stable_auto</span>, <span style="color:#c77dff;">power</span>, <span style="color:#c77dff;">log</span>, and <span style="color:#c77dff;">rank</span> are the canonical strategy names.

## SVDQuant packed W1A4 / W2A4 / W3A4

These formats keep E2M1 activations and W4A4 Tensor Core compute, but store the residual weight in a smaller codebook before expanding it for the W4A4 kernel:

| Type | Ranks | Stored residual codebook | Weight payload excluding LoRA/smooth/padding |
|---|---|---|---:|
| `svdq_w1a4_r{rank}[_dq]` | 0, 32, 64, 128, 256, 512 | Sign-only `{-1.5,+1.5}` | 0.189 B/weight (0.252 with three stages) |
| `svdq_w2a4_r{rank}[_dq]` | 0, 32, 64, 128, 256, 512 | `{-1.5,-0.5,+0.5,+1.5}` | 0.314 B/weight (0.377 with three stages) |
| `svdq_w3a4_r{rank}[_dq]` | 0, 32, 64, 128 | `{-6,-3,-1.5,-0.5,+0.5,+1.5,+3,+6}` | 0.439 B/weight |

### Two-stage math (standard NVFP4 compatibility)

For a residual matrix `R[N,K]`, every 16 consecutive K elements form a scale group `g`. The standard NVFP4 two-stage encoder writes one coarse scale per output channel and one FP8_E4M3 micro-scale per group:

$$
\begin{aligned}
A_{n,g} &= \max_{k \in g} \left| R_{n,k} \right|, \\
s^{(c)}_{n} &= \operatorname{BF16}\!\left(
  \frac{\max_{g} A_{n,g}}{448\,C_b}
\right), \\
s^{(g)}_{n,g} &= \operatorname{FP8}_{E4M3}\!\left(
  \frac{A_{n,g}}{s^{(c)}_{n} C_b}
\right), \\
q_{n,k} &= \operatorname*{arg\,min}_{c \in Q_b}
  \left| \frac{R_{n,k}}{s^{(c)}_{n} s^{(g)}_{n,g}} - c \right|, \\
\hat{R}_{n,k} &= s^{(c)}_{n} s^{(g)}_{n,g} Q_b\!\left[ q_{n,k} \right].
\end{aligned}
$$

`C_b` is the largest codebook magnitude: `6` for W3 and `1.5` for W1/W2. The factor `448` is the largest finite E4M3 value. `s_c` is rounded to BF16 before `s_g` and the codes are derived, because that is the exact factor the W4A4 epilogue applies. W3 stores a two-bit magnitude plane plus a separate sign plane; W1 stores only a sign bit; W2 stores sign plus one magnitude bit. W1 cannot represent zero inside a nonzero group and is therefore the experimental maximum-compression tier.

### Three-stage math (default for W1/W2)

**Default policy:** two-stage W1/W2 have too few levels inside a 16-element group to produce meaningful images. For this reason `packed_a4_stages=3` is the default for W1A4/W2A4; it is a precision requirement, not an optional tuning knob. W3 stores a 3-bit codebook with eight signed levels and is accurate enough on its own, so `packed_a4_stages=2` remains its default to save memory; W3 stage 3 is only an optional accuracy experiment.

The three-stage codec keeps the two NVFP4 scales and adds 2-bit exponents, one per subgroup. The subgroup size defaults to 4 and can be set to 2 with `svdq_kwargs={"packed_a4_inner_group": 2}` for finer local refinement. A 4-element subgroup uses four exponents per 16 elements; a 2-element subgroup uses eight:

$$
\begin{aligned}
s_b(q) &=
  \begin{cases}
    q, & b=1, \\
    \left\lfloor q/2 \right\rfloor, & b=2,
  \end{cases}
&
a_b(q) &=
  \begin{cases}
    0, & b=1, \\
    q \bmod 2, & b=2,
  \end{cases} \\[4pt]
m_1(a) &= 1.5,
&
m_2(a) &=
  \begin{cases}
    0.5, & a=0, \\
    1.5, & a=1,
  \end{cases} \\[4pt]
f_1(e) &=
  \begin{cases}
    1/3, & e=0, \\
    1, & e=1, \\
    2, & e=2, \\
    4, & e=3,
  \end{cases}
&
f_2(e) &=
  \begin{cases}
    1, & e=0, \\
    2, & e=1, \\
    4, & e=2,3,
  \end{cases} \\[4pt]
T_b(e,q) &= (-1)^{s_b(q)}\, m_b(a_b(q))\, f_b(e), \\[4pt]
\hat{R}_{n,k} &= s^{(c)}_{n} s^{(g)}_{n,g}\,
  T_b\!\left(e_{n,\lfloor k/G \rfloor}, q_{n,k}\right), \quad G \in \{2,4\}.
\end{aligned}
$$

The encoder tests all exponent tables for each subgroup, picks the table and code with the smallest squared error, and packs four 2-bit exponents into one `uint8`. The default 4-element subgroup covers 16 K elements per byte (`wmicroscales`, `uint8 [N,ceil(K/16)]`) and costs 0.5 bit/weight. The optional 2-element subgroup covers 8 K elements per byte (`uint8 [N,ceil(K/8)]`) and costs 1 bit/weight; W1 then totals 2.5 bit/weight and W2 3.5 bit/weight before the coarse scale. Every table value is already a legal E2M1 magnitude, so the exponent is folded into the B nibble during expansion; the MMA still sees exactly one scale per 16 K elements and there is no fourth runtime multiply. Explicit `svdq_kwargs={"packed_a4_stages": 2}` restores the standard two-stage format for compatibility or controlled comparisons.

```python
# W1/W2 default to three stages.
pipe.transformer = cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(quant_type="svdq_w2a4_r512_dq"),
)

# Optional finer per-2 exponent grouping (W1/W2, three stages only).
pipe.transformer = cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(
    quant_type="svdq_w2a4_r32_dq",
    svdq_kwargs={"packed_a4_inner_group": 2},
  ),
)

# Explicit two-stage NVFP4-compatible storage.
pipe.transformer = cache_dit.quantize(
  pipe.transformer,
  QuantizeConfig(
    quant_type="svdq_w2a4_r512_dq",
    svdq_kwargs={"packed_a4_stages": 2},
  ),
)
```

The generate CLI accepts `--quantize-config quant_type=svdq_w1a4_r{32|64|128|256|512}_dq`, `quant_type=svdq_w2a4_r{32|64|128|256|512}_dq`, and `quant_type=svdq_w3a4_r{32|64|128}_dq`. `--svdq-config packed_a4_stages=2` explicitly selects the legacy two-stage codec; `packed_a4_stages=3` enables W3's optional per-8 selector (W1/W2 already default to 3); `packed_a4_inner_group=2` selects the W1/W2 per-2 exponent layout while the default stays per-4. The converter accepts the same hyphenated quant types with BF16 source weights. PTQ omits `_dq` and uses the same `calibrate_fn` and activation-derived smoothing as SVDQ-FP8/W4A8. DQ and PTQ support `serialize_to` and `cache_dit.load`; the manifest precision is `w1a4`, `w2a4`, or `w3a4`.

Rank 512 is a quality-rescue option for W1/W2, not a free memory win. On FLUX.1-dev, the 494 quantized block linears contain 11.83B weights; rank 512 costs 2.75B LoRA parameters (23.2% of the block weights), rank 128 costs 5.8%, rank 64 costs 2.9%, and rank 32 costs 1.45%. With three stages enabled, the tested W2 ranks 32/64 already produce complete structure and readable text while retaining only about 4.46/4.78 GiB of persistent weights; W2 r512 reaches about 9.27 GiB on the same padded geometry. Rank 512 is therefore not the first choice for W2 unless additional prompts show a specific need for it. W3A4 r32 is 5.15 GiB and W4A4 r32 is 6.53 GiB.

W1A4 is currently retained only as an experimental sign-only tier: meaningful generation currently requires **rank >= 256**; lower ranks are not expected to produce a semantically useful image. Even at rank >= 256 quality is not guaranteed: in the sampled FLUX compile check, r256 with the default per-4 codec still showed severe artifacts, while r512 was the first verified meaningful result. Prefer W2A4 unless the goal is specifically to study the sign-only storage limit.

A sampled few-shot check (`smooth_strategy="few_shot"`, `few_shot_steps=2`, stages 3, inner_group 2, compile) changes the boundary slightly but not the recommendation: W1 r32 still produced only color/structure noise (7.21s, 3.77 GiB), while W1 r64 produced a recognizable cat holding a sign (7.49s, 4.09 GiB) with imperfect text. Without few-shot, the same W1 r64 configuration collapsed into a blur. The few-shot path is experimental for packed A4; it defers quantization for two root forwards, resolves activation-derived smooth scales, then materializes the packed layers and compiles the quantized transformer.

The per-2 option doubles the exponent bytes. W2A4 r32 per-2 uses about 5.15 GiB and produced a valid image in the same FLUX compile check; W1A4 r32/r64 per-2 still did not produce a semantically valid image, so per-2 is not a substitute for switching W1 to W2. The per-4 layout remains the default and the recommended format for W2.

### Optional W3 stage 3

W3A4 defaults to the two-stage 3.5-bit codec because its 3-bit codebook already has eight signed levels and is accurate enough. Passing `svdq_kwargs={"packed_a4_stages": 3}` or `--svdq-config packed_a4_stages=3` opts into a lighter selector: one bit per eight K elements selects one of two legal-E2M1 magnitude tables, while the 3-bit W3 code still carries sign plus a two-bit magnitude index. The two tables are `{0.5,2,4,6}` and `{0.5,1.5,3,6}`.

- Extra storage: `+0.125 bit/weight`; FLUX W3 r32/r64 go from 5.15/5.47 GiB to about 5.32/5.64 GiB.
- Runtime: the selector adds one byte load and one table lookup per 32 weights; the E2M1 workspace and GEMM are unchanged.
- Measured FLUX e2e: W3 r32 stage 3 is 6.34s versus 6.36s for stage 2. PSNR/SSIM against BF16 are 17.073/0.79439 versus 17.054/0.79424, while W4A4 r32 is 19.301/0.82608. The offline residual NMSE drops by about 34%, but the end-to-end gain is small because the residual codebook is not the only error source.

![W3A4 stage 2 versus stage 3](../assets/svdq_w3_stage3_compare.png)

Top-left is the BF16 reference, top-right is W3 r32 stage 2, bottom-left is W3 r32 stage 3 with the per-8 table selector, and bottom-right is W4A4 r32. The stage-3 result is structurally valid but visually close to stage 2; the small metric gain does not close the gap to W4A4.

W3 stage 3 is therefore an experimental accuracy option, not the default and not a replacement for W4A4.

### Memory accounting: what is and is not moved to activations

W1A4/W2A4 do **not** move the codebook to the activation side. Activations always use the existing A4 path: packed E2M1 values, FP8 per-16 activation scales, and the BF16 LoRA-down activation. There is no per-token codebook index, exponent plane, or lookup buffer on activations. The 8/10-entry decode tables are compile-time constants and consume no model-sized HBM.

The codebook metadata is entirely weight-side: packed code, the per-16 FP8 group scale, the optional per-4 (or per-2) exponent, and the per-channel coarse scale. Relative to W4A4's 4 code bits + 0.5 scale bits, W2 three-stage uses 2 + 0.5 + 0.5 = 3 bits/weight, saving 1.5 bits per residual weight. On the 11.83B residual weights of FLUX.1-dev that is about 2.07 GiB less persistent weight than W4A4 at the same rank.

The only new runtime buffer is the expansion of the **current layer's weight** into standard E2M1 bytes. For a projection `[N,K]` that workspace is `N*K/2` bytes; the largest FLUX projection is about 18 MiB. Peak memory is therefore approximately:

```text
peak = persistent_weights + runtime_activations + one_layer_expansion_workspace
```

At the same rank, `runtime_activations` is identical between W4A4 and W1/W2/W3, so it cancels in the comparison. W2A4 r32 retains about 2.07 GiB less than W4A4 r32 and adds only the ~18 MiB transient buffer. If activations dominate total memory at very large batch or resolution, the absolute weight saving is unchanged; only its percentage of the total becomes smaller. LoRA rank is a separate variable: rank 512 adds about 5.1 GiB of BF16 LoRA and can outweigh the codec saving, so memory-friendly configurations should stay at rank 32/64.

### Compile performance

Same-seed FLUX.1-dev, 1024², 28 steps, `--compile-config 'transformer'`; the table reports steady-state inference time (warmup excluded), speedup over BF16 compile, and persistent transformer-weight memory on one RTX PRO 5000 72GB. W2 uses three stages; W3/W4 use the standard two-stage codec. Memory covers the 494 quantized block linears: packed code, FP8/BF16 scales, three-stage exponents, BF16 LoRA and smooth factors with the runtime's padded geometry; it excludes activations, the transient expansion workspace, and biases.

| Configuration | Persistent weight memory | Inference | Speedup vs BF16 compile |
|---|---:|---:|---:|
| BF16 | 22.04 GiB | 14.83s | 1.00x |
| W2A4 r32, three stages | 4.46 GiB | 6.33s | 2.34x |
| W2A4 r64, three stages | 4.78 GiB | 6.60s | 2.25x |
| W3A4 r32 | 5.15 GiB | 6.36s | 2.33x |
| W3A4 r64 | 5.47 GiB | 6.66s | 2.23x |
| W4A4 (NVFP4) r32 | 6.53 GiB | 6.01s | 2.47x |
| W4A4 (NVFP4) r64 | 6.85 GiB | 6.19s | 2.40x |

The gallery below contains the six packed configurations for the same prompt and seed. The extra W4A4 r64 row is the same-rank reference for W2/W3 r64 and is not shown in the gallery. W2 uses ranks 32/64 with three stages, W3 uses ranks 32/64 with the standard two-stage codec, and W4 uses rank 32 in the image. Labels repeat the steady-state compile latency and persistent weight memory from the table. W1A4 is not included because none of the tested W1 configurations produced a semantically valid image.

![Packed A4 compile comparison](../assets/svdq_packed_a4_compile_gallery.png)

W2A4 with three stages removes the low-bit blur at ranks 32/64 and reaches W3A4-level perceptual quality while using less persistent weight memory. W1A4 remains an experimental tier and is not a recommended deployment option.

#### Qwen-Image-2.1-Turbo at 2048²

The same six configurations on Qwen-Image-2.1-Turbo, 2048², fixed 8 steps, seed 0,
`--compile-config 'transformer'`, and
`--extra-config vae_tiling=true` (required at this resolution to keep VAE decode within 72 GB):

| Configuration | Persistent weight memory | Inference | Speedup vs BF16 |
|---|---:|---:|---:|
| BF16 | 13.00 GiB | 18.24s | 1.00x |
| W2A4 r32, three stages | 2.60 GiB | 11.75s | 1.55x |
| W2A4 r64, three stages | 2.75 GiB | 11.84s | 1.54x |
| W3A4 r32 | 3.00 GiB | 11.76s | 1.55x |
| W3A4 r64 | 3.16 GiB | 11.88s | 1.54x |
| W4A4 (NVFP4) r32 | 3.82 GiB | **11.21s** | **1.63x** |

Memory covers the 224 quantized block linears with the same padded geometry, 128x4 SF swizzle, BF16 LoRA/smooth factors and three-stage exponents as the runtime; it excludes non-quantized modules, activations, the transient expansion workspace and biases. W2/W3 remain 4.8–6.0% behind W4A4 at 2048², consistent with the 1024² FLUX result. W2/W3 are within about 1% of each other; rank 64 adds roughly 0.1s.

![Qwen-Image-2.1-Turbo 2048 compile comparison](../assets/svdq_qwen21_2048_compile_gallery.png)

The expand kernel is vectorized: 32 K elements per thread, 32/64-bit packed loads, one aligned `uint4` store, and a four-weight shared decode table instead of per-weight exponent branches. On the largest FLUX projection this reduced the NCU expand duration from about 73 us to 13 us and instructions from 64.3M to 6.2M. The per-call expand is still about 19 us under nsys; side-stream overlap hides part of it, but the residual e2e gap tracks the total expand work. W2/W3 remain about 5-8% behind the same-rank W4A4 compile baseline on FLUX and 4.8-6.0% behind on Qwen 2048². Closing that residual requires cross-layer prefetch, or a producer-warp TMA/cp.async packed decode inside the GEMM; consumer-side on-chip decode was measured at 4.7-4.9ms and is not viable. Both are intentionally deferred here to preserve the single-projection (~18 MiB) workspace contract.

The packed persistent tensors are never replaced by a full-model W4A4 copy. Forward expands only the current projection into a transient E2M1 workspace and overlaps that expansion with activation production on a side CUDA stream. This preserves the W4A4 GEMM path and fullgraph compile, at the cost of one projection-sized workspace. Fused MLP, DTensor/TP, layerwise offload, and alternate runtime selectors are rejected.

## Quantized Pipeline Converter CLI

`cache-dit-convert` loads a floating-point diffusion pipeline, quantizes its transformer partition(s) and optionally its primary text encoder, and writes a complete deployable pipeline directory. `cache_dit.generate` and `cache_dit.serve` detect the manifest and restore the quantized components directly; no online re-quantization is needed.

Supported conversion paths:

- TorchAO: `float8_per_row`, `float8_per_tensor`, `float8_per_block`, `float8_weight_only`, `nvfp4`, and `nvfp4_weight_only`.
- Cache-DiT native: the three `float8_*` types, `float8_weight_only`, and native
  `nvfp4`/`nvfp4_weight_only` with `backend=cache_dit`.
- SVDQ: dynamic quantization types ending in `_dq` without calibration data, plus post-training
  quantization for all canonical PTQ families under `--streaming` when `--svdq-config
  calibration_spans_path=<dir>` points to a compatible sidecar produced by
  `build_svdq_calibration_spans`. Non-streaming offline SVDQ PTQ, streaming PTQ without a sidecar and
  `smooth_strategy=few_shot` are rejected cleanly at the CLI gate with exit 2 (online Python PTQ
  continues to use `calibrate_fn`). SVDQ streaming rejects `--auto-precision-plan`/`exact_targets`
  and `tp_path="legacy"`; `tp=1` (with or without `--parallel-config tp=1`) expects a
  `tp_path="none"` sidecar, and `tp=N` (`N>1`) expects `tp_path="native"` with matching `tp_size`.

TorchAO INT8/INT4, MXFP4, non-streaming or sidecar-less SVDQ PTQ, and SVDQ `smooth_strategy=few_shot` are rejected by this checkpoint workflow. TorchAO and native FP8/NVFP4 checkpoints support TP and CP+TP: loading densifies the quantized linears, the regular TP plan shards the bf16 weights, and each rank then re-quantizes its local shard, so the shard-level scales can differ slightly from a single-GPU conversion.

Passing `--parallel-config 'tp=N'` to the converter bakes that layout in instead: the transformer is sharded first, each rank quantizes its own local shard, and the checkpoint stores per-rank slices under `cache_dit_quant/transformer/tp{N}/rank{R}/` plus the layer plan in the component manifest. Loading such a checkpoint skips densification, re-quantization and planner replay, and only restores the slices, so startup no longer pays the per-layer quantization cost. Workers start automatically, so no manual `torchrun` is required. This baked path supports TorchAO NVFP4 checkpoints, native cache-dit FP8 (`float8_per_row`/`float8_per_tensor`/`float8_per_block`/`float8_weight_only`) and native NVFP4 (`nvfp4`/`nvfp4_weight_only`) checkpoints, and SVDQ DQ checkpoints of every canonical family (`svdq_int4_r*_dq`, `svdq_nvfp4_r*_dq`, `svdq_fp8_r*_dq`/`svdq_w8a8_r*_dq`, `svdq_w4a8_r*_dq`, `svdq_w6a6_r*_dq`/`svdq_fp6_r*_dq`, `svdq_w1a4_r*_dq`, `svdq_w2a4_r*_dq`, `svdq_w3a4_r*_dq`); other types keep the runtime TP path below. The checkpoint is bound to its TP degree: serving with another `tp` fails with an explicit error, while context parallelism stays a runtime choice (`--parallel-config 'ulysses=2,tp=2'`).

### CLI reference

```bash
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-fp8 \
  --quantize-config 'float8_per_row,text:float8_weight_only'
```

| Argument | Required | Default | Description |
| :--- | :---: | :---: | :--- |
| `MODEL_DIR` | yes | — | Source diffusers pipeline directory or Hub repository id, passed positionally. |
| `--save-dir` | yes | — | Empty output directory for a complete copy, or `MODEL_DIR` itself for in-place quantization. The two directories must not contain one another. |
| `--quantize-config` | yes | — | Transformer and optional text-encoder configuration, using the same grammar as generate, for example `float8_per_row,text:float8_weight_only` or `nvfp4,backend=cache_dit`. |
| `--workflow` | modular only | — | Workflow used to load a `ModularPipeline`, for example `t2va`. It is rejected for an ordinary `DiffusionPipeline`. |
| `--torch-dtype` | no | `bfloat16` | Floating-point pipeline load dtype: `float16`, `bfloat16`, or `float32`. SVDQ FP8/W4A8/W1A4/W2A4/W3A4 require BF16 source weights. |
| `--device` | no | `cuda` | Device used for quantization. |
| `--parallel-config` | no | — | Bake a tensor-parallel layout into the checkpoint, for example `tp=2`. Only `tp` is accepted here; `ulysses`/`ring` and the VAE/text-encoder degrees are runtime-only. Turned into a per-rank checkpoint that must be served with the same `tp`. |
| `--launcher` | no | `auto` | How TP conversion workers start when the command is not already under `torchrun`: `auto` and `local` both spawn one process per rank. |
| `--svdq-config` | no | — | SVDQ options as `k=v,k=v`. DQ needs no sidecar; `--streaming` PTQ accepts `calibration_spans_path=<dir>` from `build_svdq_calibration_spans`. Non-streaming PTQ and `few_shot` are not supported. |
| `--streaming` | no | `false` | Convert bounded-memory from safetensors slices with journals (supports SVDQ DQ and sidecar SVDQ PTQ). Requires `--save-dir` equal to `MODEL_DIR` and `--torch-dtype bfloat16`. An optional primary text encoder is converted as one atomic component when its type is in the streaming text-encoder whitelist. |
| `--resume` | no | `false` | With `--streaming`, resume an incomplete conversion after journal/digest validation (including `sidecar` digest for PTQ). |
| `--verbose` | no | `false` | Print detailed per-layer quantization information. |

`--model-path` and `--quant-type` remain as deprecated aliases for the positional model directory and `--quantize-config`. Do not combine the old and new spellings.

### Usage examples

```bash
# TorchAO FP8 transformer and weight-only FP8 primary text encoder
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-torchao-fp8 \
  --quantize-config 'float8_per_row,text:float8_weight_only'

# Cache-DiT native NVFP4 transformer
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-native-nvfp4 \
  --quantize-config 'nvfp4,backend=cache_dit'

# SVDQ NVFP4 DQ with weight-derived smoothing
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-svdq-nvfp4 \
  --quantize-config 'svdq_nvfp4_r32_dq' \
  --svdq-config 'smooth_strategy=weight,calibrate_precision=medium'

# Modular T2VA pipeline
python3 -m cache_dit.convert MiniMaxAI/MiniMax-H3 --workflow t2va \
  --save-dir ./MiniMax-H3-torchao-nvfp4 \
  --quantize-config 'nvfp4,text:float8_weight_only'

# In-place quantization when the source checkpoint is too large to copy
python3 -m cache_dit.convert /path/to/MiniMax-H3 --workflow t2va \
  --save-dir /path/to/MiniMax-H3 \
  --quantize-config 'nvfp4,text:float8_weight_only'

# Bake TP=2 into the checkpoint (workers start automatically)
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-nvfp4-tp2 \
  --quantize-config 'nvfp4' \
  --parallel-config 'tp=2'
```

### Bounded-memory streaming conversion (`--streaming`)

`--streaming` converts in place without ever materializing a float transformer: source safetensors
are read slice by slice through `safe_open.get_slice`, one layer is quantized at a time, and the
result is written back as a multi-shard streaming checkpoint with a per-tensor SHA-256 index and a
journal. Layers that stay unquantized are streamed as copies, so the float weights are never held
at once.

Supported inputs:

- cache-dit native FP8/NVFP4 (`float8_per_row`, `float8_per_tensor`, `float8_per_block`,
  `float8_weight_only`, `nvfp4`, `nvfp4_weight_only` with `backend=cache_dit`).
- SVDQ dynamic quantization for every family: `svdq_int4_r*_dq`, `svdq_nvfp4_r*_dq`,
  `svdq_fp8_r*_dq`/`svdq_w8a8_r*_dq`, `svdq_w4a8_r*_dq`, `svdq_w6a6_r*_dq`/`svdq_fp6_r*_dq`,
  `svdq_w1a4_r*_dq`, `svdq_w2a4_r*_dq` and `svdq_w3a4_r*_dq`, with `smooth_strategy` of
  `identity`, `weight` or `weight_inv`.
- SVDQ post-training quantization for every family (`svdq_int4_r*`, `svdq_nvfp4_r*`,
  `svdq_fp8_r*`/`svdq_w8a8_r*`, `svdq_w4a8_r*`, `svdq_w6a6_r*`/`svdq_fp6_r*`, `svdq_w1a4_r*`,
  `svdq_w2a4_r*`, `svdq_w3a4_r*`) whose activation spans come from a calibration-span sidecar; see
  [Streaming SVDQ PTQ from a calibration sidecar](#streaming-svdq-ptq-from-a-calibration-sidecar).
- The primary text encoder (`text_encoder`, or `text_encoder_2`/`text_encoder_3`/
  `vision_language_encoder` following the online selection order) as one atomic component, with a
  `quant_type` in `float8_per_row`, `float8_per_tensor`, `float8_per_block`, `float8_weight_only`
  or `nvfp4_weight_only` under `backend=cache_dit` (for example
  `--quantize-config 'nvfp4,backend=cache_dit,text:nvfp4_weight_only'`). The encoder is loaded,
  quantized and saved as one non-streaming unit in the standard `cache_dit_quant/<component>/`
  layout (`component_manifest.json`, `config.json`, `weights.safetensors`), listed in the pipeline
  manifest `components` block and not under `streaming.components`. It keeps its own
  `text_encoder_journal.json`, so `--resume` skips a completed encoder or redoes an interrupted one
  without touching transformer journals.

Boundaries of this release:

- Streaming never runs a calibration forward pass, so a PTQ run needs a calibration-span sidecar
  built beforehand by `build_svdq_calibration_spans`. `--quantize-config` accepts SVDQ PTQ type
  names, and a streaming PTQ request without a sidecar fails at the converter gate with
  `parser.error` (exit status 2, no traceback) naming
  `--svdq-config calibration_spans_path=<dir>` and `build_svdq_calibration_spans`. Non-streaming
  SVDQ PTQ stays rejected by the converter and keeps its own exit status 2 message. A quant type
  string that is not a known SVDQ type at all still fails parameter parsing with exit status 1 and
  `ValueError: Invalid --quantize-config ...`.
- `smooth_strategy=few_shot`, `fused_mlp=True`, `--auto-precision-plan`, quantization observers,
  `serialize_to`, `calibrate_fn`, `quantize_device=cpu`, and component-scoped
  `components_to_quantize` are rejected. Streaming decomposes and packs on the device it runs on,
  so it records that device in `manifest["svdq"]["resolved_svdq_kwargs"]["quantize_device"]`
  instead of an override it would not honour; every layer record repeats the same
  `resolved_svdq_kwargs` mapping, including that device.
- `--save-dir` must equal `MODEL_DIR`; the source directory is never rewritten.
- `--resume` reuses every recorded shard, re-hashes the existing tensors it recomputes, and fails
  closed on any digest, geometry or provenance mismatch.
- `--allow-non-persistent-buffers` opts in to meta (unmaterialized) non-persistent buffers or
  tensor attributes that are deterministic constructor constants computed from the component
  config in `__init__` (comma-separated exact full names, for example
  `time_text_embed.time_proj.freqs,pos_embed.freqs`); without it every meta non-persistent
  buffer and tensor attribute still fails closed. Non-persistent state whose constructor already
  produced a concrete value is materialized on the shell and needs no opt-in, and listing such a
  concrete name is rejected as unknown. Unknown names and any non-permitted meta state are
  rejected; the single allowlist must match on every streamed component or conversion fails
  closed. Allowed buffer values are written separately to
  `cache_dit_quant/<component>/buffers.safetensors` and allowed tensor attributes to
  `cache_dit_quant/<component>/attributes.safetensors` (weight shards never contain them); the
  existing `nonpersistent_buffers` and `tensor_attributes` component-manifest blocks let the
  loader restore them before materialized-state validation. This is intended for models such as
  Qwen-Image-2.1, whose `time_text_embed.time_proj.freqs` buffer and `pos_embed.freqs` tensor
  attribute are fixed constructor constants. Only opt in for constants that are pure functions
  of the component config, never values derived from loaded checkpoint weights or random state.
- Streaming text-encoder quantization is limited to the whitelist above with `backend=cache_dit`.
  Any other text-encoder type (TorchAO INT8/INT4/FP8 aliases, `nvfp4`, `bitsandbytes_4bit`, SVDQ),
  a text-encoder-only request without a transformer `quant_type`, an explicit `precision_plan`,
  or `--parallel-config tp>1` fails at the converter gate with `parser.error` (exit status 2, no
  traceback) naming the supported quant types. On `--resume` a completed encoder is skipped only
  when its journal is complete, its quantize-config digest matches and every recorded artifact
  matches; an encoder journal marked `complete: false` is redone after its partial artifacts are
  cleared, while encoder artifacts without a journal fail closed. `text_encoder_journal.json` is
  an internal marker that the loader ignores, and the recorded artifact digest excludes the
  journal file itself.

An SVDQ streaming component stores the quantized tensors of every layer in the streaming shards,
so direct loading never densifies, re-quantizes or replays a planner. `component_manifest.json`
records the whole layer provenance in `manifest["svdq"]`: canonical precision and quant type,
resolved SVDQ kwargs, the per-layer buffer layout (`buffers` with `shape`, `dtype` and
`parameter`/`buffer` ownership), `serialize_prefix`, shard mode, packed stage/group selections, the
padded feature widths, and the digests of the calibration sidecar (`sidecar_sha256`, the sidecar
content digest for a post-training run and `null` for a dynamic-quantization one) and of the shared
colwise smooth spans (`colwise_spans_sha256`). The span digest is the SHA-256 of one component's
ordered `(layer, span)` list, so a component in which no layer needs a shared span (identity
smoothing, or only rowwise and replicated layers) records the digest of an empty list. The
calibration sidecar directory itself is never recorded: `resolved_svdq_kwargs`,
`quantize_config` and the journal carry the content digest instead, so a checkpoint stays loadable
wherever it is copied and inference load never needs the sidecar directory.

Loading verifies the manifest, the per-layer layout and the streaming index before it touches the
model, so an inconsistent checkpoint fails without mutating anything. Per-tensor shapes and SHA-256
digests are verified while each tensor streams, which is the same bounded-memory trade-off the
native streaming loader makes: a corrupt tensor raises when its layer is read, which can be after
earlier layers were already replaced. The same preflight rejects a manifest whose recorded
`resolved_svdq_kwargs` no streaming conversion could have produced (`fused_mlp=True`,
`smooth_strategy=few_shot`, or a `quantize_device` outside `null`/`auto`/`cuda`/`cpu`, the last
being the recorded device of a CPU conversion) and a layer record whose `resolved_svdq_kwargs`
differs from the component block. Loading only accepts `runtime_kernel` and `lora_layout`
overrides; any other `svdq_overrides` key raises `ValueError`.

Column-sharded layers whose smooth factor depends on the weight need a shared span across the TP
group. Streaming computes that span once, before the conversion phase, with the same
`compute_local_weight_span` helper the online path uses, so every rank derives an identical smooth
factor while the conversion phase itself issues no collective. Every rank reports its local read
and shape-check result to the TP group before any span `all_reduce`, so a rank that fails locally
raises on all ranks instead of leaving its peers blocked in a collective. The journal records the
span digest as `digests.colwise_spans` and resume compares it before any per-tensor work; a fresh
run never compares it, so a leftover directory still reports the "artifacts already exist" error.
On `--streaming` without `--resume` the span phase therefore reads the local colwise weights to
compute that digest before Phase D reports the existing-artifact `FileExistsError`: the read is
read-only and nothing is written before Phase D's collision guard, while `--resume` rejects a
digest mismatch before recomputing any span. Journals written before the optional `digests.sidecar`
and `digests.colwise_spans` keys existed keep resuming, and native streaming journals record both
as `null`.

```bash
# Stream a FLUX transformer in place with SVDQ NVFP4 dynamic quantization and a baked TP2 layout
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir /path/to/FLUX.1-dev \
  --quantize-config 'svdq_nvfp4_r32_dq' \
  --svdq-config 'smooth_strategy=weight' \
  --streaming --streaming-output-shard-size 2GiB --parallel-config 'tp=2'

# Continue an interrupted streaming conversion
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir /path/to/FLUX.1-dev \
  --quantize-config 'svdq_nvfp4_r32_dq' \
  --streaming --resume
```

#### Streaming SVDQ PTQ from a calibration sidecar

Post-training quantization needs per-layer activation spans, and a streamed conversion never runs a
forward pass. The spans therefore come from a **calibration-span sidecar** built by an explicit
pre-step. Streaming then reads each layer's 1-D span (`O(K)` values) and quantizes one bounded
weight slice, so the conversion keeps the same memory envelope as dynamic quantization.

```python
import cache_dit
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.svdquant.calibration_spans import build_svdq_calibration_spans

quant_type = "svdq_w2a4_r32"

def calibrate(module=None, **kwargs):
  # Run real calibration batches through the model, with the same inputs on every TP rank.
  with torch.no_grad():
    for batch in calibration_batches:
      module(batch)

producer_config = QuantizeConfig(
  quant_type=quant_type,
  calibrate_fn=calibrate,
  serialize_to="/path/to/producer-scratch",  # the producer never writes this checkpoint
  regional_quantize=False,
)
summary = build_svdq_calibration_spans(
  transformer, producer_config, calibrate, "/path/to/calibration-sidecar")
print(summary["sidecar_digest"], summary["layer_count"], summary["unobserved_layers"])
```

The producer uses the same collectors as the online PTQ path, so an online quantization that
consumes the same sidecar reproduces the `calibrate_fn` spans bit for bit. In a tensor-parallel run
every rank calls `build_svdq_calibration_spans` on its own shard of the same model: each rank
writes `spans_rank<r>.safetensors` and rank 0 writes the shared `manifest.json`. The producer needs
the floating-point model plus the user calibration callback, so its peak memory is the float model
plus bounded span buffers and is **not** bounded by the streaming conversion envelope; the returned
summary reports the producer's peak host RSS.

The sidecar directory holds `manifest.json` plus one `spans_rank<r>.safetensors` per rank.
`manifest.json` records the quant type, canonical family, rank, `smooth_strategy`, resolved
`calibrate_precision`, the accumulation and math dtypes, `alpha`, the topology
(`tp_path`/`tp_size`/`tp_group_ranks`), a `source_fingerprint` label, the per-layer
`serialize_prefix`/`span_width_kind`/`full_in_features` and, under `layers[layer]["ranks"]`, the
per-rank width, dtype and SHA-256 of each span, the `unobserved_layers`, the producer's cache-dit
version, and the SHA-256 of every rank file. The per-rank nesting is required because a native
tensor-parallel row-sharded layer observes a rank-local input width while its full width is
rank-invariant.

Sidecar topology must match the conversion:

| conversion | accepted `tp_path` | requirement |
|---|---|---|
| `--streaming` without `--parallel-config`, or with `--parallel-config tp=1` | `none` | `tp_size == 1`, `tp_group_ranks == [0]` |
| `--streaming --parallel-config tp=N` (`N > 1`) | `native` | `tp_size == N`, `tp_group_ranks == [0, ..., N-1]` |
| `tp_path="legacy"` (any `tp`) | rejected | `legacy` never streams; streaming writes native per-rank checkpoints |

On top of the topology the manifest has to describe the same quantization the run would have done:
quant family (alias spellings interchange, so a `w8a8` sidecar serves an `fp8` run of the same
rank), rank, `smooth_strategy="activation"`, `calibrate_precision`, the resolved span dtypes from
the run's calibration device, and `alpha=0.5`. Non-W4A4 sidecars store spans in the model's native
activation dtype, so a BF16 sidecar is rejected for an FP32 consumer (and vice versa); W4A4 sidecars
store spans in the calibration `math_dtype` (`torch_dtype` for `calibrate_precision="low"`, float32
for `"medium"`/`"high"`). Every target layer must be present and observed; a layer the calibration
never saw fails closed with the layer named instead of being silently skipped.

Streaming PTQ also requires exactly one transformer component: a sidecar covers the layers of one
module. Both sidecar preflight steps run under the streaming phase error synchronizer, and every
rank must hold the same sidecar content digest before the weight-span or resume phases, so a
rank-local sidecar failure or cross-rank sidecar mismatch fails on all ranks instead of deadlocking.
Colwise layers still get their shared weight span from the one-time span phase, so the conversion
phase issues no collective and an asymmetric `--resume` stays deadlock-free. The journal
records the sidecar content digest as `digests.sidecar` and `--resume` compares it before any
per-tensor work, so resuming a partially converted directory against another sidecar raises
`Resume sidecar mismatch`. Because the digest covers the manifest and the rank-file hashes and
never the directory path, moving the same sidecar to another directory resumes cleanly.

Copy the source model to a writable staging directory before converting, and never run
`--streaming` in place on an official model directory:

```bash
# `calibration-sidecar` was built by `build_svdq_calibration_spans` above.
python3 -m cache_dit.convert /path/to/FLUX.1-dev-staging \
  --save-dir /path/to/FLUX.1-dev-staging \
  --quantize-config 'svdq_w2a4_r32' \
  --svdq-config 'calibration_spans_path=/path/to/calibration-sidecar' \
  --streaming --parallel-config 'tp=2'
```

Inference never needs the sidecar: the packed tensors are self-contained, so deleting the sidecar
directory before loading the checkpoint is supported — for streaming PTQ checkpoints (loaded via
`cache_dit.load`, `load_quantized_component` or `load_quantized_pipeline_components`) and for online
sidecar PTQ checkpoints saved with `save_quantized_component`/`save_quantized_pipeline` (loaded via
`load_quantized_component` or `load_quantized_pipeline_components`), as well as direct `load_svdq`
monolithic checkpoints (see [Calibration-span sidecars](#calibration-span-sidecars)).

### Copy and in-place conversion

With different `MODEL_DIR` and `--save-dir` paths, the converter copies the complete source directory before loading and quantizing the copied pipeline. The copy includes unquantized weights, pipeline configs, tokenizers, schedulers, custom Python code, assets, and other workflow partitions. Hub inputs are first resolved to a complete local snapshot; the converter checks the Hub cache space before downloading it.

Before copying, the converter checks available space for the complete source copy plus a conservative reserve derived from the components being quantized. If space is insufficient, it exits before copying and suggests using the source directory as `--save-dir`.

With `--save-dir MODEL_DIR`, the converter quantizes in place:

- No source file is copied, deleted, or rewritten.
- Existing float weights remain on disk.
- Only `cache_dit_quant/` and the root `quant_manifest.json` are added.
- Source file size and modification-time signatures are checked before the manifest is written.

In-place mode avoids the extra full copy, but it increases total disk usage because both float and quantized weights remain. At runtime, the quantized components are restored from `cache_dit_quant/`; their original float weights are not loaded into memory.

A failed conversion can leave a partial output directory or `cache_dit_quant/` without a manifest. Inspect and remove that partial output before retrying; the converter does not delete it automatically.

### Checkpoint layout and loading

Both modes use `cache_dit_quant/` for quantized component configs, manifests, and weights. In independent mode, the copied float weights of quantized components are removed only after every source file has been verified byte-for-byte. In-place mode keeps those float weights.

```text
SAVE_DIR/
├── model_index.json                 # copied unchanged; or modular_model_index.json
├── quant_manifest.json              # written last; source model and component entries
├── transformer/
│   └── config.json                  # copied unchanged in both modes
├── vae/
│   └── ...                          # unquantized weights copied unchanged
├── assets/
│   └── ...                          # assets and custom code copied unchanged
└── cache_dit_quant/
    └── transformer/
        ├── config.json              # config used to rebuild the quantized component
        ├── component_manifest.json
        ├── weights.safetensors      # TorchAO and native FP8/NVFP4
        ├── buffers.safetensors      # optional non-persistent buffers
        └── attributes.safetensors   # optional direct tensor attributes, including RoPE state
```

Independent mode removes only files recognized as model weights by diffusers, plus their shard index files. Other files in a quantized component directory, including custom code and non-weight tensor assets, are preserved. The full byte comparison is intentionally strict and reads the copied model files once before deletion.

An SVDQ component instead stores `{quant_type}.safetensors` plus `quant_config.json`, and may include `base.safetensors` for unquantized weights. Tensor attributes and non-persistent buffers are restored alongside every format; loading fails if any parameter, buffer, or saved tensor attribute remains on the meta device.

Pass the pipeline directory directly to either CLI and add acceleration flags normally:

```bash
python3 -m cache_dit.generate ./FLUX.1-dev-torchao-fp8 \
  --cache-config 'DBCache,rdt=0.12' --compile-config 'transformer' \
  --sampling-config 'height=1024,width=1024,steps=28,seed=0' \
  --save-path ./flux-reloaded.png

python3 -m cache_dit.serve ./FLUX.1-dev-torchao-fp8 \
  --cache-config 'DBCache,rdt=0.12' --compile-config 'transformer' --port 8000
```

The manifest's `source_model` is model-selection and provenance metadata only. It is never used to load runtime weights or components. Quantized components and copied non-quantized components load from the current checkpoint directory, including after the directory is moved and the original source is removed. Ordinary pipelines use local-only loading; Modular pipelines bind locally present components to the current directory and leave external component specs unchanged. A Modular source that requires additional external repositories must have those components included in `MODEL_DIR` for a self-contained result.

Do not pass `--quantize-config` again: quantized checkpoints reject a second quantization pass. For SVDQ checkpoints, only the runtime-only `runtime_kernel` and `lora_layout` overrides are accepted through `--svdq-config`; quantization algorithms, devices, smoothing, and fused-MLP settings are fixed by the checkpoint.

`cache_dit.load` also accepts an individual `cache_dit_quant/<component>/` directory containing `component_manifest.json`. The legacy SVDQ checkpoint file/directory forms remain supported. LoRA must be fused before conversion, and `device_map=balanced` is not supported for pre-quantized pipeline components.

The component-level helpers are exported from the package root: `cache_dit.save_quantized_component` / `load_quantized_component` and `cache_dit.save_quantized_pipeline` / `load_quantized_pipeline_components` (also in `cache_dit.quantization`), matching the pipeline converters below for per-component save/load workflows.

## SVDQ Runtime Kernel

The SVDQ W4A4 entry points are organized around two orthogonal selectors: <span style="color:#c77dff;">runtime</span> (which backend family runs) and <span style="color:#c77dff;">lora_layout</span> (which layout the LoRA-down activation `D` is stored in).

- <span style="color:#c77dff;">runtime</span>: <span style="color:green;">native</span> | <span style="color:green;">cute</span> | <span style="color:green;">flashinfer</span> | <span style="color:green;">flashinfer+cute-dsl</span> | <span style="color:green;">flashinfer+cutlass-sm120</span>. `None`/`native` selects the single native W4A4 GEMM for both INT4 and NVFP4; the rest are NVFP4-only. Bare `flashinfer` maps to `flashinfer+cutlass-sm120`.
- <span style="color:#c77dff;">lora_layout</span>: <span style="color:green;">native</span> | <span style="color:green;">row_major</span>. `native` consumes the producer's packed FP32 MMA-fragment `D`, while `row_major` consumes row-major BF16 `D` with the per-rank scales already folded in. For `runtime="cute"`, the default (`None`) is `row_major`; other runtimes default to `native`. `fused_mlp` does not change that default: the fused epilogue writes either layout.

Only four combinations are legal: <span style="color:green;">native+native</span>, <span style="color:green;">cute+native</span>, <span style="color:green;">cute+row_major</span>, and <span style="color:green;">flashinfer*+native</span>. `runtime="native"` accepts nothing but `lora_layout="native"`, enforced in both the public wrapper and the op implementation. `lora_layout="row_major"` is accepted with <span style="color:#c77dff;">fused_mlp</span> as well: the CuTe fused epilogue stages the next layer's down-projection slice in shared memory, accumulates the LoRA-down term in an FP32 scratch, and rounds it into the row-major BF16 `D`, so a fused GELU MLP chain can stay entirely on the CuTe runtime. Both fused passes work on either layout: the gate of a SwiGLU block is applied by whichever producer the layout selects (native or CuTe row-major). Because the row-major finalize folds one scale per 16-rank group into the *next* layer's `D` and the ABI has no channel for that layer's scales, a fused row-major chain requires identity per-rank scales, which is what the operator synthesizes when `lora_scales` is omitted. Every `flashinfer` runtime (`flashinfer`, `flashinfer+cute-dsl`, `flashinfer+cutlass-sm120`) runs FlashInfer's own chain, so `lora_layout` is unused and stays `native`. These selectors belong to the W4A4/NVFP4 paths; SVDQ-FP8 fused MLP uses the CuTe W8A8 runtime and rejects non-default `runtime_kernel`/`lora_layout`.

Both selectors are configurable through `svdq_kwargs` and are carried into every quantized `SVDQW4A4Linear` layer at runtime (the per-rank `lora_scales` contract is a kernel-internal detail; checkpoints do not store it). Explicit `lora_layout="native"` preserves the fragment-D behavior with either runtime. Older cute checkpoints whose metadata omits the layout now resolve to `row_major`; producer and consumer switch together, but D changes from packed FP32 to BF16 and is not expected to remain bitwise identical to the old execution path.

```python
# Default: runtime and layout are resolved automatically (native runtime + native D).
quant_config = QuantizeConfig(
  quant_type="svdq_int4_r128_dq", # _r{rank}, e.g., r16, r32, r64, r128, etc.
  svdq_kwargs={"runtime_kernel": "native"},  # optional: native is already the default.
)

# CuTe NVFP4 with the row-major BF16 D contract (SM120): the fastest path on
# rank <= 64 in the tables below. Requires NVFP4 + runtime_kernel="cute".
quant_config = QuantizeConfig(
  quant_type="svdq_nvfp4_r64_dq",
  svdq_kwargs={"runtime_kernel": "cute", "lora_layout": "row_major"},
)
```

The generate CLI exposes both selectors through <span style="color:#c77dff;">--svdq-config</span>: <span style="color:#c77dff;">runtime_kernel=...</span> for the backend family and <span style="color:#c77dff;">lora_layout=...</span> for the `D` contract (omitting `runtime_kernel` keeps the same native default):

```bash
python3 -m cache_dit.generate flux --quantize-config quant_type=svdq_int4_r64_dq \
  --svdq-config runtime_kernel=native --compile-config 'transformer'
python3 -m cache_dit.generate flux --quantize-config quant_type=svdq_nvfp4_r32_dq \
  --svdq-config runtime_kernel=cute,lora_layout=row_major --compile-config 'transformer'
# FlashInfer comparison runtimes (optional dependency, never the default).
# Bare `flashinfer` == `flashinfer+cutlass-sm120` (ranks 32/64, SM120 only).
python3 -m cache_dit.generate flux --quantize-config quant_type=svdq_nvfp4_r32_dq \
  --svdq-config runtime_kernel=flashinfer
python3 -m cache_dit.generate flux --quantize-config quant_type=svdq_nvfp4_r32_dq \
  --svdq-config runtime_kernel=flashinfer+cute-dsl
python3 -m cache_dit.generate flux --quantize-config quant_type=svdq_nvfp4_r128_dq \
  --svdq-config runtime_kernel=flashinfer+cute-dsl
# Fused MLP: works on both runtimes and both D layouts.
python3 -m cache_dit.generate flux --quantize-config quant_type=svdq_nvfp4_r32_dq \
  --svdq-config fused_mlp=true
python3 -m cache_dit.generate flux --quantize-config quant_type=svdq_nvfp4_r32_dq \
  --svdq-config runtime_kernel=cute,fused_mlp=true
```

When loading a serialized checkpoint with a `QuantizeConfig`, an explicitly requested `runtime_kernel` / `lora_layout` overrides the value recorded in the checkpoint, since both are pure runtime dispatch choices that do not change the serialized tensors.

Historical INT4 measurements may still label earlier implementation variants. Those labels describe kernel implementations used for comparison, not accepted `runtime_kernel` configuration values; the native runtime now has exactly one W4A4 GEMM implementation.

The NVFP4 CuTe runtime is an independent workflow. Its activation/LoRA-down producer writes a 256-row interleaved E2M1 activation pack that matches the native packed layout, including activation scales and row-major BF16 LoRA activations. The GEMM loads activation A/SFA gmem-to-register (G2R), while weight B/SFB and BF16 D/L1 use TMA over shared memory, and fuses the BF16 LoRA-up correction into the same FP32 accumulator. It does not call the native activation quantizer or consume the native packed FP32 D. The current producer dispatch uses a fused in-CTA reduction for rank32 above M=8192 and for rank64 with padded M<=512 and K<=3072. Rank128 with padded M<=256 and K<=3072 uses a K128 async split-K schedule; other split-K shapes retain their existing K256/K128 dispatch. Split-K maintains its own FP32 scratch and runs a separate BF16 finalize kernel. The padded batch must be a multiple of 256. Legacy checkpoints are converted to the CuTe weight-side pack once at load time; the serialized native state dict remains unchanged.

### FlashInfer comparison runtime

The `flashinfer` runtimes run FlashInfer's own NVFP4 SVDQuant chain (`nvfp4_quantize_smooth` → BF16 LoRA-down GEMM → fused W4A4 residual + LoRA-up GEMM) instead of a cache-dit kernel. They exist so the same checkpoint can be timed against FlashInfer end to end; they are never selected automatically. The chain is part of the runtime name:

| runtime | FlashInfer chain | coverage |
|---|---|---|
| `flashinfer`, `flashinfer+cutlass-sm120` | fused quantize + LoRA-down prefix, then the CUTLASS K3 GEMM | ranks 32/64, SM120 (12.0) only; JIT-builds a CUTLASS module on first use |
| `flashinfer+cute-dsl` | one CuTe implementation per shape (`quantize → torch.mm → fused GEMM`) | every rank the SVDQ runtime accepts |

- The checkpoint is unchanged: FlashInfer's pack is derived once at load time from the native pack (`qweight` nibbles are unpacked to row-major E2M1, and the per-output-channel `wcscales` is folded into the per-block FP8 scale). Nothing extra is serialized.
- That fold re-encodes one FP8 block scale, so the layer output differs from `native`/`cute` by a small but measurable amount (about `rel_l2 = 1e-1` at rank 32 with random weights); the LoRA branch stays exact. Treat these runtimes as timing baselines, not as evidence about FlashInfer's numerical behavior on its own pack. A block whose folded scale falls below the E4M3 subnormal range rounds to zero and is dropped; the load path logs how many blocks that affects.
- The per-forward activation global scale is a safe upper bound, `448 * 6 / (max|x| * max|smooth|)`, instead of an exact `amax(x * smooth)`: it costs one fused reduction instead of a full smoothing pass (~61% cheaper) and can only shrink the FP8 block scales, never overflow them. It moves the layer `rel_l2` against `native` by about +1%.
- They require NVFP4 + BF16, `rank > 0` and `rank % 32 == 0`, and they are rejected in combination with `fused_mlp`, `layerwise_offload`, and tensor parallelism. The call is excluded from `torch.compile` graphs, so `--compile-config 'transformer'` does not capture it.
- Asking for a rank the CUTLASS chain does not cover is an error, not a fallback: use `flashinfer+cute-dsl` for ranks 96/128 or on SM121.

### Performance comparison (native vs cute vs FlashInfer)

The following benchmarks come from PR [#1259](https://github.com/vipshop/cache-dit/pull/1259), measured on an <span style="color:#c77dff;">RTX PRO 6000 Blackwell (SM120)</span> with CUDA 13.0.88, torch 2.10.0+cu130, `bench_svdquant.py`, warmup 10 / iters 50, median of CUDA events (µs). `flashinfer cute-dsl` is FlashInfer 0.7.3.dev20261106 running on its own 128x4 pack; the cache-dit rows share the native-producer pack unless marked row-major. These rows therefore measure FlashInfer's kernel on FlashInfer's own pack — not the `runtime_kernel="flashinfer"` path, which runs the whole chain on a pack derived from the cache-dit checkpoint.

**Kernel-only GEMM**

| M,N,K | rank | native | cute (native D) | cute (row-major D) | flashinfer cute-dsl |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 4096,3072,3072 | 32 | 117.81 | 115.10 | <span style="color:green;">**112.19**</span> | 148.78 |
| 4096,3072,3072 | 64 | 121.50 | 118.19 | <span style="color:green;">**114.00**</span> | 149.58 |
| 4096,3072,3072 | 128 | 128.40 | 127.90 | <span style="color:green;">**119.12**</span> | 157.49 |
| 8192,3072,3072 | 32 | 183.38 | 176.11 | <span style="color:green;">**174.62**</span> | 205.39 |
| 8192,3072,3072 | 64 | 188.64 | 183.38 | <span style="color:green;">**178.10**</span> | 207.14 |
| 8192,3072,3072 | 128 | 200.03 | 198.72 | <span style="color:green;">**185.57**</span> | 215.65 |
| 4096,6144,3072 | 32 | 182.75 | 175.98 | <span style="color:green;">**173.49**</span> | 201.49 |
| 4096,6144,3072 | 64 | 189.30 | 184.26 | <span style="color:green;">**177.23**</span> | 207.90 |
| 4096,6144,3072 | 128 | 200.50 | 197.26 | <span style="color:green;">**185.62**</span> | 218.14 |
| 8192,6144,3072 | 32 | 343.41 | 326.91 | <span style="color:green;">**310.40**</span> | 361.18 |
| 8192,6144,3072 | 64 | 337.57 | 321.63 | <span style="color:green;">**305.90**</span> | 327.41 |
| 8192,6144,3072 | 128 | 364.38 | 346.16 | <span style="color:green;">**328.29**</span> | 345.47 |
| 16384,8192,8192 | 32 | 1590.74 | 1634.34 | 1600.50 | <span style="color:green;">**1571.23**</span> |
| 16384,8192,8192 | 64 | 1621.04 | 1654.27 | <span style="color:green;">**1620.72**</span> | 1658.22 |
| 16384,8192,8192 | 128 | 1682.77 | 1715.42 | <span style="color:green;">**1660.46**</span> | 1690.32 |

CuTe with row-major D is the fastest kernel in 14 of 15 cells (−0.02% to −9.9% vs native); FlashInfer's cute-dsl kernel is the slowest in 11 of 15 cells (+2.3% to +26.3%) and only wins `16384x8192x8192` rank 32 by 1.2%.

**Producer and end-to-end**

| M,N,K | rank | quantize (native D) | quantize-row-major | e2e native | e2e cute | e2e cute+row-major |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4096,3072,3072 | 32 | 41.79 | <span style="color:green;">**36.96**</span> | 143.46 | 140.37 | <span style="color:green;">**129.17**</span> |
| 4096,3072,3072 | 128 | <span style="color:green;">**56.51**</span> | 68.80 | <span style="color:green;">**167.25**</span> | 167.54 | 168.62 |
| 8192,6144,3072 | 32 | 58.06 | <span style="color:green;">**54.11**</span> | 400.64 | 367.82 | <span style="color:green;">**350.27**</span> |
| 8192,6144,3072 | 128 | <span style="color:green;">**82.83**</span> | 119.82 | 459.30 | <span style="color:green;">**437.76**</span> | 450.94 |
| 16384,8192,8192 | 32 | 297.09 | <span style="color:green;">**269.12**</span> | 1895.12 | 1906.40 | <span style="color:green;">**1849.30**</span> |
| 16384,8192,8192 | 64 | 374.62 | <span style="color:green;">**295.87**</span> | 1991.04 | 1993.25 | <span style="color:green;">**1917.74**</span> |

- The CuTe producer wins at rank 32 (−7% to −12%) but loses at rank 128 (+22% to +45%), so e2e prefers row-major up to rank 64 and the native-fragment path at rank 128.
- Quantize is 14–31% of e2e, so kernel-only numbers overstate the win.
- Measured e2e is slightly below `quantize + gemm` because the packs stay alive during the GEMM and the allocator reuses the same blocks.

All three cache-dit paths agree numerically: `rel_l2` against native is 3.1–3.3e-3 at every shape and rank, kernel-only and e2e. FlashInfer uses its own 128x4 pack, so it is reported as `finite` only. The `flashinfer` runtimes derive their pack from the checkpoint instead, so their per-layer `rel_l2` against native is about 1e-1 — expected, and the reason they are documented as comparison runtimes.


## SVDQ with Fused MLP

When SVDQ quantizes a diffusers transformer whose ``FeedForward`` blocks use plain GELU activation, the default execution path runs three GPU kernels per MLP block: the first quantized GEMM, a separate GELU activation kernel, and the second quantized GEMM.  Enabling fused MLP combines the first GEMM and GELU into a single kernel (``gemm_w4a4``): the activated tile is quantized in-register into the 4-bit activation pack that the second GEMM consumes, and the next layer's LoRA-down term is reduced in the same kernel, eliminating one kernel launch and one full-size HBM write per block. Both runtimes implement it, so the whole chain can stay on ``runtime_kernel="cute"`` with either ``lora_layout``.

The feature is controlled by ``svdq_kwargs["fused_mlp"]`` and works automatically with most diffusers transformer families — no per-model configuration is needed.

SVDQ-FP8 (``svdq_fp8_r{32|64|128}_dq``) uses the same switch with a different implementation: the W8A8 GEMM applies GELU, SiLU, residual gating, or the merged SwiGLU product in its epilogue, while the producer writes deterministic partial row maxima so the next layer skips its amax kernel. With the identity smooth strategy, SwiGLU gate/up weights are also interleaved into non-persistent merged buffers and the single-stream ``attn | mlp -> proj_out`` input is quantized in one concatenating producer. Full-chain fusion requires ``smooth_strategy="identity"``; other smooth strategies (including the activation-smoothing PTQ path) fall back to epilogue-only fusion. The merged gate/up buffers duplicate the quantized gate and up weights (and their scales/LoRA-up/bias), so the fused SwiGLU path costs roughly the gate+up weight storage in extra GPU memory: for Qwen-Image 2.1 (32 layers, 12288-wide MLP) that is about 3.0 GiB of persistent buffers (measured compile peak increase 3.19 GiB on top of the 32.99 GiB baseline). They are non-persistent and excluded from ``state_dict``. SVDQ-FP8 fused MLP targets the FLUX dual-stream/single-stream GELU blocks and Qwen-Image 2.1 SwiGLU blocks, and is supported under ``torch.compile`` repeated-block compilation. Under cache v2, sanctioned top-level block forward rewrites are attributed through the normalization record's baseline surface-signature digest. With non-deferred ``enable_cache(..., quantize_config=...)``, cache hooks and the registered normalization recipe run first via ``CachedAdapter.apply``, followed by parallelism and quantization, and v2 block dispatchers are installed lazily on the first root forward. Once the cache v2 installer is installed, sanctioned SVDQ fused-MLP rewrites and ``few_shot`` materialization go through ``installer.replace_block_forward()`` so ``block.forward`` stays the dispatcher wrapper (cache hits continue, ``release()``/``disable_cache()`` restore cleanly, and re-enabling v2 on the retained fused surface passes normalization guards). Non-sanctioned direct overwrites of an installed ``block.forward`` are rejected with ``RuntimeError`` by ``quantize()``/``verify_dispatch_wrappers``. For Qwen-Image 2.1, explicitly running the ``qwen_image21`` normalization pass *after* SVDQ fused-MLP patches are already on a model without normalization still raises ``NormalizationGuardError`` — enable cache/normalization before applying standalone SVDQ fused passes on Qwen-Image 2.1.

**Quick start (CLI)**

```bash
# Add --svdq-config fused_mlp=true to any SVDQ generate command:
python -m cache_dit.generate longcat_image_edit \
  --quantize-config quant_type=svdq_int4_r128_dq --svdq-config fused_mlp=true

[06-09 02:56:25] [Cache-DiT] No caching or parallelism is applied.
[06-09 02:56:25] [Cache-DiT] Quantizing transformer module: LongCatImageTransformer2DModel to svdq_int4_r128_dq ...
[06-09 02:57:24] [Cache-DiT] ✅ Applying pass fused_gelu_mlp to 20 target(s).
[06-09 02:57:24] [Cache-DiT] ✅ Applying pass fused_gelu_proj to 20 target(s).
[06-09 02:57:24] [Cache-DiT] --------------------------------------------------------------------------------------------
[06-09 02:57:24] [Cache-DiT] SVDQuant    Region: ['LongCatImageTransformerBlock', 'LongCatImageSingleTransformerBlock']  |
[06-09 02:57:24] [Cache-DiT] SVDQuant      Type: svdq_int4_r128_dq                                                       |
[06-09 02:57:24] [Cache-DiT] SVDQuant      Rank: 128                                                                     |
[06-09 02:57:24] [Cache-DiT] Quantized   Layers: 260 / 260                                                               |
[06-09 02:57:24] [Cache-DiT] Skipped     Layers: 0                                                                       |
[06-09 02:57:24] [Cache-DiT] Linear      Layers: 260                                                                     |
[06-09 02:57:24] [Cache-DiT] --------------------------------------------------------------------------------------------
```

|Baseline|SVDQ QD Rank=128 + Few-Shot | SVDQ QD Rank=128 + Few-Shot + Fused MLP|
|:---:|:---:|:---:|
|89s| 58s | 56s |
|![](../assets/svdq_fused_mlp/longcat_image_edit.1024x1024.C1.png)|![](../assets/svdq_fused_mlp/longcat_image_edit.1024x1024.C1_svdq_int4_r128_dq_few_shot_auto.png)|![](../assets/svdq_fused_mlp/longcat_image_edit.1024x1024.C1_svdq_int4_r128_dq_few_shot_auto_fused_mlp.png)|


**Quick start (Python API — dynamic quantization)**

```python
import torch
import cache_dit
from diffusers import FluxPipeline
from cache_dit.quantization import QuantizeConfig

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.bfloat16,
).to("cuda")

quant_config = QuantizeConfig(
    quant_type="svdq_int4_r32_dq",
    svdq_kwargs={"fused_mlp": True},
)
pipe.transformer = cache_dit.load(pipe.transformer, quant_config)

image = pipe("A cat holding a sign that says hello world").images[0]
image.save("flux_fused_mlp.png")
```

**Quick start (Python API — PTQ with serialized checkpoint)**

```python
quant_config = QuantizeConfig(
    quant_type="svdq_int4_r32",
    serialize_to="./flux-svdq/",
    svdq_kwargs={"fused_mlp": True},
    calibrate_fn=my_calibrate_fn,
)
cache_dit.quantize(pipe.transformer, quant_config)

# Later, at inference time:
pipe.transformer = cache_dit.load(
    pipe.transformer,
    "./flux-svdq/svdq_int4_r32.safetensors",
)
```

When ``fused_mlp`` is enabled, cache-dit applies four complementary passes:

| Pass | Targets | Fusion |
|---|---|---|
| ``fused_gelu_mlp`` | Standard non-gated ``FeedForward`` and nested GELU chains | fc1 + tanh-GELU + fc2 (qout path, no fp16 HBM write) |
| ``fused_gelu_proj`` | Single-stream blocks with concat MLP | fc1 + tanh-GELU only (fp16 output, concat unchanged) |
| ``fused_swiglu_mlp`` | SiLU-gated MLPs, including FLUX.2/3 standalone gate-first FFNs | gate applied inside the activation producer |
| ``fused_geglu_mlp`` | Value-first packed GEGLU ``FeedForward`` blocks | exact/tanh GELU gate inside the activation producer |

All passes use structural detection with standalone/geometry guards. Unsupported blocks remain on the original forward path and are reported through the pass skip statistics.

**Gated MLPs (SwiGLU and GEGLU)**

The gate is fused into the activation producer of ``down`` instead of the GEMM epilogue, because its second operand comes from a different projection. This replaces the standalone activation/multiply kernel and its ``[tokens, hidden]`` HBM round trip. Both native and CuTe producers support ``silu``, ``gelu_tanh``, and exact ``gelu``. SiLU remains the default; GEGLU uses the producer's value-first packed layout. FLUX.2/3 standalone FFNs explicitly select gate-first order for their ``[gate | value]`` projection, while packed QKV+MLP blocks remain outside this pass.

```bash
# Qwen-Image-2.1 style gated MLP on the CuTe GEMM with its default row-major D contract.
python3 -m cache_dit.generate qwen_image_21_turbo --quantize-config quant_type=svdq_nvfp4_r32_dq \
  --svdq-config runtime_kernel=cute,fused_mlp=true
```

## Shared-Input QKV Activation Quantization

Diffusers attention modules keep separate `to_q`, `to_k`, and `to_v` linears (the default
`fused_projections=False`), and they apply QK-norm after the projections. All three projections
therefore read the same `hidden_states` tensor, and in eager mode each quantized linear quantizes
that identical activation on its own. We measured whether reusing one quantized activation across
such shared-input projections would be worth a runtime cache.

Method: single GPU, eager, bf16, default resolution, no cache and no compile, 28 steps (FLUX.1-dev)
or 40 steps (Qwen-Image-2.1). One complete denoising step (index 5) was captured with
`torch.profiler` (CPU + CUDA), each `quantize_input` call was bounded by a `record_function` range,
and kernel time inside each range was cross-checked against the exported trace correlation map. The
denominator is the sum of CUDA kernel self device times in that step. Each cell ran in two
independent processes; the two runs differed by at most 0.1% relative.

| Model (1024x1024) | Activation quantization | Removable QKV share of step GPU time | All activation quantization share | QKV shared-input groups |
|---|---|---|---|---|
| FLUX.1-dev (28 steps) | `float8_per_row` | 0.39% | 3.80% | 76 groups, 3 linears each |
| FLUX.1-dev (28 steps) | `nvfp4` | 0.60% | 4.42% | 76 groups, 3 linears each |
| Qwen-Image-2.1 (40 steps) | `float8_per_row` | 0.33% | 3.02% | 32 groups, 3 linears each |
| Qwen-Image-2.1 (40 steps) | `nvfp4` | 0.49% | 3.60% | 32 groups, 3 linears each |

Removable time per group is the group's activation quantization kernel time minus its largest
single call (keeping one producer per shared input). Sharing is exact: group members receive the
same tensor object (`data_ptr`, `_version`, shape, dtype, and quantization signature all match).
Qwen-Image-2.1 also has 32 two-linear SwiGLU groups (`gate_layer`/`proj` sharing one input); counting
them raises the removable share to 0.67% (`float8_per_row`) and 0.90% (`nvfp4`).

No runtime activation-quantization reuse is enabled. The candidate gate required at least 3% of the
eager denoising-step GPU time, and the measured maximum is 0.6%; even removing every activation
quantizer in the step (including MLP and output projections) would only reach 3.0% to 4.4%. The
small upside does not justify a cache whose correctness also depends on input alias and in-place
mutation tracking (keys over `data_ptr` and tensor `_version`) and on a block-scoped lifetime. This
can be revisited if a future backend makes activation quantization a much larger share of the step.

The properties such a reuse would rely on are pinned by CPU regression tests in
`tests/quantization/test_expand_config_iso.py`: `quantize_input` is deterministic for a fixed
tensor, never mutates its input (an in-place `add_` changes the result), `forward_quant` does not
mutate the quantized activation or scales, `forward` matches `quantize_input` followed by
`forward_quant`, and two quantized linears reading one shared tensor stay stateless (identical
configurations produce identical quantized activations; different scale modes stay independent).
Under `torch.compile`, the FP8 activation quantizer is the pure-PyTorch `fp8_quantize_torch` path,
so Inductor may fuse or deduplicate it; only the eager custom-op path was measured above.
