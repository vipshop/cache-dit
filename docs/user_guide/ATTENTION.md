# Attention Backend

## Available backend

Cache-DiT supports multiple Attention backends for better performance. The supported list is as follows:

|backend|details|parallelism|attn_mask|
|:---|:---|:---|:---|  
|<span style="color:#c77dff;">native</span>| Native SDPA Attention, w/ cache-dit optimized|✅|✅|  
|<span style="color:#c77dff;">_sdpa_cudnn</span>| CUDNN Attention via SDPA API, w/ cache-dit optimized|✅|✅|
|<span style="color:#c77dff;">_native_cudnn</span>| CUDNN Attention via SDPA API, w/o cache-dit optimized|✅|✖️|
|<span style="color:#c77dff;">flash</span>| official FlashAttention-2|✅|✖️|
|<span style="color:#c77dff;">flashinfer</span>| FlashInfer FA2 (fp16/bf16, B1, dense non-causal MHA, forward-only)|Ulysses only|✖️|
|<span style="color:#c77dff;">_flash_3</span>| official FlashAttention-3|✅|✖️|
|<span style="color:#c77dff;">sage</span>| FP8 SageAttention|✅|✖️|
|<span style="color:#c77dff;">sol_attn</span>| NVIDIA Sol-Attn approximate sparse attention (BF16, head_dim=128)|Ulysses only|✖️|
|<span style="color:#c77dff;">deco</span>| DeCo-Attention compensated NVFP4 QK, FP8 PV (FlashInfer >= 0.7.8, BF16, head_dim=128, sm_120)|Ulysses only|✖️|
|<span style="color:#c77dff;">ffpa</span>| FFPA CUDA fp16/bf16 (sm_120 / sm_89)|✅|✅|
|<span style="color:#c77dff;">ffpa_fp8</span>| FFPA CUDA FP8 (sm_120 / sm_89)|✅|✅|
|<span style="color:#c77dff;">ffpa_fp8_per_block</span>| FFPA CUDA FP8 per-block quant (sm_120 / sm_89)|✅|✅|
|<span style="color:#c77dff;">ffpa_fp4</span>| FFPA CUDA NVFP4 (sm_120 only)|✅|✅|
|<span style="color:#c77dff;">_native_npu</span>| Optimized Ascend NPU Attention|✅|✅|
|<span style="color:#c77dff;">_npu_fia</span>| NPU Attention for Ring Parallelism|✅|✅|


## Single GPU Inference

Users can specify Attention backend by setting the <span style="color:#c77dff;">attention_backend</span> parameter of <span style="color:#c77dff;">enable_cache</span> API or use <span style="color:#c77dff;">set_attn_backend</span> interface directly.  

```python
import cache_dit

# Setting the `attention_backend` parameter of `enable_cache` API
cache_dit.enable_cache(pipe_or_adapter, ..., attention_backend="_sdpa_cudnn")
# Or, use `set_attn_backend` interface directly.  
cache_dit.set_attn_backend(pipe_or_adapter, attention_backend="_sdpa_cudnn")
```


## Distributed inference

Users also can specify Attention backend by setting the <span style="color:#c77dff;">attention_backend</span> parameter of <span style="color:#c77dff;">parallelism_config</span> in the cases of distributed inference:

```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(...),
  parallelism_config=ParallelismConfig(
    ulysses_size=2, # or, tp_size=2
    # flash, native(sdpa), _native_cudnn, _sdpa_cudnn, sage
    attention_backend="_sdpa_cudnn",
  ),
)
```

## FlashInfer FA2 (opt-in)

Install a compatible `flashinfer-python` build and explicitly select `flashinfer`; cache-dit never
selects it automatically and loads the package only when this backend is called:

```python
cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(...),
  attention_backend="flashinfer",
)
```

This adapter calls `single_prefill_with_kv_cache(..., backend="fa2")`; it does not use FlashInfer's
native SM120 FP8 FMHA. The current contract is forward-only B1 dense non-causal MHA with fp16/bf16
CUDA inputs, no attention mask, dropout, GQA, or LSE. Pure Ulysses is supported with both standard
and head-chunk communication (`ulysses_head_chunk`); Ring, USP, and CP-GQA are rejected. Unsupported
calls or an unavailable/broken installation raise an error rather than falling back to another
backend.

## Generalize Async Ulysses with Head Chunk

For PRO 5000 FLUX workloads, prefer **FFPA + head chunk** (`--attn-config ffpa` with
`--parallel-config 'ulysses=2,ulysses_head_chunk=true'` or the CP4 equivalent). It needs no model-specific
async-QKV planner adaptation and is mutually exclusive with `ulysses_async`. In the measured
28-step transformer-compile runs, FFPA BF16 achieved `1.0150x/1.0771x` on CP2/CP4, FFPA FP8 reached
`1.0545x` on CP2, and FFPA FP4 reached `1.0533x`; these were better than native SDPA, FA2, and the
opt-in FlashInfer FA2 configurations. Existing `ulysses_async` remained faster for FFPA BF16 CP2
(`1.0341x` versus `1.0150x`), so choose by backend and CP degree rather than combining the two.

## Sol-Attn

[Sol-Attn](https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends) is a training-free,
approximate sparse-attention algorithm. It dynamically routes 64-token KV blocks between exact attention
and pooled-KV compensation in one online-softmax pass. It is not bit-exact with dense attention; always
compare output quality against your normal backend before enabling it in production.

The current contract is CUDA BF16, equal Q/K/V shapes in NHD layout, head dim 128, non-causal unmasked
self-attention, dropout 0 and the default softmax scale. Other calls use native SDPA and emit a
reason-specific fallback warning. `strict=True` turns those fallbacks into errors. Exceptions raised by
an eligible upstream Sol kernel are never hidden by the dense fallback.

```python
from cache_dit.attention import set_attn_backend, set_sol_attn_config

set_sol_attn_config(tau=1.0, thresh_type="diag", strict=False, sink_tokens=1024)
set_attn_backend(pipe_or_adapter, attention_backend="sol_attn")
```

`tau` is the standardized routing threshold: larger values select fewer exact KV blocks and usually
increase both speed and approximation error. `thresh_type="exact"` uses full-covariance statistics,
while `diag` uses only per-dimension variance. The implementation fixes `kv_splits=1`. By default, the
first `min(1024, sequence_length)` tokens are protected by an exact prefix-KV sink (`sink_start=0`);
set `sink_tokens=0` to disable it. This is positional protection, not automatic text-length detection:
for FLUX it covers the text prefix and part of the image sequence. The backend does not implement
model-specific dense-step/layer recipes or separate dense handling for text query rows.

Pure Ulysses CP is supported and does not require LSE. Ring and USP with Ring are explicitly rejected
because local KV shards change the routing statistics and approximate denominator. See
[Installation](./INSTALL.md#optional-sol-attn-backend) for the optional dependency.

## DeCo-Attention (opt-in)

[DeCo-Attention](https://arxiv.org/abs/2611.32035) runs the QK product on NVFP4 and recovers most
of the quantization error with a low-rank compensation basis, combined with an FP8 PV.
Cache-DiT wraps the CuTe DSL kernels shipped by FlashInfer `>=0.7.8`
(`flashinfer.deco.deco_attention`) as an explicitly selected backend; it never selects it
automatically and loads FlashInfer only when the backend is called:

```bash
pip install "flashinfer-python>=0.7.8" "nvidia-cutlass-dsl>=4.8.0"
```

```python
from cache_dit.attention import set_attn_backend
from cache_dit.attention.backends.deco import set_deco_config

set_deco_config(pv_format="fp8", rank=32)  # pv_format: "fp8" only
set_attn_backend(pipe_or_adapter, attention_backend="deco")
```

On the CLI the options travel in `--attn-config`, e.g. `--attn-config 'deco,pv_format=fp8'`;
`--attn-config 'deco'` uses the defaults. `pv_format` only accepts `"fp8"`; `"nvfp4"` is rejected
with a `ValueError`.

The current contract is forward-only CUDA BF16 `(B, S, H, 128)` self-attention with equal Q/K/V
shapes and the default `1 / sqrt(128)` softmax scale. `attn_mask`, dropout, causal attention,
GQA/MQA, cross-attention, `return_lse=True`, and other head dims or scales are rejected with a
`ValueError`; an unavailable or too old FlashInfer installation raises a `RuntimeError`. Unsupported
calls never fall back to another backend. Pure Ulysses context parallelism is supported; Ring and
USP with Ring are rejected. `rank` must be one of the compensation ranks the GPU offers (32 is the
only rank offered on sm_120).

The kernels compile on first use (the first call of a variant takes seconds), so warm up before
timing. A CUDA graph can capture the call only after one eager call of the same shape, `pv_format`
and `rank`; a first-use capture raises a `RuntimeError`. The `uint8` workspace is cached per
`(device, pv_format, rank)` and grown on demand (buffers larger than 2 GiB are allocated per call).
It is not safe to prepare two calls into one workspace concurrently on different streams.

The kernels only pay off on long sequences. Measured on SM120 (RTX PRO 5000) with 24 heads and
head dim 128, the complete call including preparation is 1.9–2.0x faster than the fastest measured
BF16 attention kernel at 16k–65k tokens (preparation is 2–10% of the call there), while at 4k
tokens the net speedup is 1.03x. Sequences below the kernel minimum (128 tokens) are rejected;
shorter sequences above it still run normally and are simply not faster. The backend is an
approximation: compare output quality against BF16 attention before enabling it in production.

Measured on FLUX.1-dev at 2048x2048 / 28 steps (4 prompts, single GPU, PSNR peak = 255), the
`deco` fp8 arm scores 28.74 dB PSNR / 0.9507 SSIM on average against the BF16 native output, where
the existing `ffpa_fp4` backend scores 20.80 dB / 0.8595; per prompt it stays at least 2.66 dB
above `ffpa_fp4`, and the 4-prompt mean latency is about 1.21x lower than BF16 native. At
1024x1024 / 28 steps attention is a much smaller share of the runtime: 35.57 dB / 0.9857 with only
a 1.04x end-to-end gain, so short sequences are a boundary case rather than a speedup target.
`pv_format="nvfp4"` (an all-4-bit PV) is not exposed: in the same multi-prompt validation it fell
1.03 dB below `ffpa_fp4` on one prompt and showed a local structural error (window transom /
ceiling junction) in the blind local-difference review of another, so this first release exposes
only the `fp8` PV mode.

## FP8 Attention

<div id="fp8-attention"></div>

For FP8 Attention, users must install `sage-attention`. Then, pass the <span style="color:#c77dff;">sage</span> attention backend to the <span style="color:#c77dff;">parallelism_config</span> as an extra parameter. Please note that <span style="color:#c77dff;">attention mask</span> is not currently supported for FP8 sage attention.

```python
# pip install git+https://github.com/thu-ml/SageAttention.git 
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(...),
  parallelism_config=ParallelismConfig(
    ulysses_size=2, # or, tp_size=2
    attention_backend="sage",
  ),
)
```

## FFPA Attention

<div id="ffpa-attention"></div>

[ffpa-attn](https://github.com/vipshop/ffpa-attn) provides hand-written CUDA (CUTE_TMA / cp.async) prefill attention kernels for large head dims. Install its CUDA wheel (the plain PyPI package ships no CUDA kernels):

```bash
pip install ffpa-attn --index-url https://vipshop.github.io/ffpa-attn/whl/cu13/ \
  --extra-index-url https://pypi.org/simple
```

Then pass one of the ffpa backends:

```python
cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(...),
  attention_backend="ffpa_fp8",  # ffpa, ffpa_fp8, ffpa_fp8_per_block, ffpa_fp4
)
```

On the CLI the family has a `bits` shorthand: `--attn-config 'ffpa'` is the plain fp16/bf16 backend, `'ffpa,bits=8'` is `ffpa_fp8`, `'ffpa,bits=4'` is `ffpa_fp4`, and the remaining keys are validated against the selected family, e.g. `'ffpa,bits=8,fp8_hadamard=true'`. `ffpa_fp8_per_block` selects a quantization granularity rather than a bit width, so it keeps its full name.

Hardware scope:

|backend|precision|hardware|
|:---|:---|:---|
|<span style="color:#c77dff;">ffpa</span>| fp16 / bf16|sm_120, sm_89 (Ada)|
|<span style="color:#c77dff;">ffpa_fp8</span>| FP8 quantized (int8 QK, per-thread / per-channel)|sm_120, sm_89 (Ada)|
|<span style="color:#c77dff;">ffpa_fp8_per_block</span>| FP8 per-block quant (fastest, lowest precision)|sm_120, sm_89 (Ada)|
|<span style="color:#c77dff;">ffpa_fp4</span>| NVFP4 quantized|sm_120 only|

sm_90 / sm_100 GPUs are not supported yet. On sm_89 the fp16 family runs the cp.async native kernels and the fp8 family the TMA-free persist-D kernels (compiled head dims `64 / 128 / 192`, f16 PV accumulator enforced by ffpa-attn); sm_120 runs the CUTE_TMA families.

> [!WARNING]
> Upstream fp8 attention is known to return wrong results at `D=192` (sm_120 and sm_89 share the persist-D code); `D=64` / `D=128` are unaffected. Prefer fp16/bf16, or the fp4 family, at `D=192` until the upstream fix lands.

### Attention mask contract

FFPA backends accept an attention mask on the single-GPU path. The backend only adapts unambiguous shapes and forwards the mask untouched — which positions or sequence shards are masked is the **caller's responsibility**: different models build masks in different ways, and cache-dit never infers pad or sharding semantics.

- Shapes broadcastable to `[B, H, Nq, Nkv]`: `[Nkv]` and `[B, Nkv]` are expanded to 4-D automatically; 3-D / 4-D masks pass through as-is. The last dimension must equal the key sequence length.
- `bool` masks follow the SDPA semantics (`True` = the element participates); float masks are additive biases (ffpa-attn downcasts fp32 masks to the activation dtype).
- `attn_mask` and `is_causal=True` are mutually exclusive.
- Context parallelism (Ulysses / Ring) does not support `attn_mask` for FFPA backends.
