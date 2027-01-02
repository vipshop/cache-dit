# Context Parallelism

## Sequence/Context Parallelism

<div id="context-parallelism"></div>

cache-dit is compatible with context parallelism. Currently, we support the use of <span style="color:#c77dff;">Hybrid Cache</span> + <span style="color:#c77dff;">Context Parallelism</span> scheme (via <span style="color:#c77dff;">CACHE_DIT</span> parallelism backend) in cache-dit. Users can use Context Parallelism to further accelerate the speed of inference. Legacy configs that still use <span style="color:#c77dff;">NATIVE_DIFFUSER</span> are still accepted and will be automatically converted to <span style="color:#c77dff;">CACHE_DIT</span>. For more details, please refer to [📚examples](https://github.com/vipshop/cache-dit/tree/main/examples). Currently, cache-dit supported context parallelism for [FLUX.1](https://huggingface.co/black-forest-labs/FLUX.1-dev), 🔥[FLUX.2](https://huggingface.co/black-forest-labs/FLUX.2-dev), [Qwen-Image](https://github.com/QwenLM/Qwen-Image), 🔥[Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), [Qwen-Image-Lightning](https://github.com/ModelTC/Qwen-Image-Lightning), [LTXVideo](https://huggingface.co/Lightricks/LTX-Video), [Wan 2.1](https://github.com/Wan-Video/Wan2.1), [Wan 2.2](https://github.com/Wan-Video/Wan2.2), 🔥[Wan-Animate-2](https://huggingface.co/Wan-AI/Wan2.2-Animate-2-14B-Diffusers), [HunyuanImage-2.1](https://huggingface.co/tencent/HunyuanImage-2.1), [HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo), [CogVideoX 1.0](https://github.com/zai-org/CogVideo), [CogVideoX 1.5](https://github.com/zai-org/CogVideo), [CogView 3/4](https://github.com/zai-org/CogView4) and [VisualCloze](https://github.com/lzyhha/VisualCloze), etc. cache-dit will support more models in the future.

```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(...),
  # Set ulysses_size > 1 to enable ulysses style context parallelism.
  parallelism_config=ParallelismConfig(ulysses_size=2),
)
```

For Sol-Attn, use `attention_backend="sol_attn"` only with **pure Ulysses** context parallelism.
Ulysses CP2/CP4 is supported because every rank sees the full sequence for its local heads. Ring and
USP with Ring are explicitly rejected: rank-local thresholds and the missing LSE contract would not
reproduce full-sequence Sol-Attn. Use another backend for Ring workloads.

|L20x1| Ulysses-2 | <span style="color:#c77dff;">Ulysses-4</span> | + compile |
|:---:|:---:|:---:|:---:|  
|FLUX, 23.56s| 13.80s | 8.28s | 7.27s |
|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/flux.1024x1024.C0_Q0_NONE.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/flux.1024x1024.C0_Q0_NONE_Ulysses2.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/flux.1024x1024.C0_Q0_NONE_Ulysses4.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/flux.1024x1024.C1_Q0_NONE_Ulysses4.png" width=222px>|

## UAA: Ulysses Anything Attention 

<div id="ulysses-anything-attention"></div>

<span style="color:#c77dff;">Any Sequence Length</span>: We have implemented the [<span style="color:#c77dff;">UAA: Ulysses Anything Attention</span>](#uaa-ulysses-anything-attention): An Ulysses Attention that supports <span style="color:#c77dff;">arbitrary</span> sequence length with <span style="color:#c77dff;">zero</span> padding and nearly <span style="color:#c77dff;">zero</span> theoretical communication overhead. The default Ulysses Attention requires that the sequence len of hidden states **must be divisible by the number of devices**. This imposes **significant limitations** on the practical application of Ulysses.


```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(...),
  # Set `ulysses_anything` as True to enable UAA
  parallelism_config=ParallelismConfig(
    ulysses_size=2,
    ulysses_anything=True,
  ),
)
```

For example, in the T2I and I2V tasks, the length of prompts input by users is often variable, and it is difficult to ensure that this length is divisible by the number of devices. To address this issue, we have developed a **padding-free** Ulysses Attention (UAA) for **arbitrary sequence length**, which enhances the versatility of Ulysses.

```python
dist.init_process_group(backend="cpu:gloo,cuda:nccl")
```
Compared to Ulysses Attention, in **UAA**, we have only added an **extra all-gather** op for scalar types to gather the seq_len value of each rank. To avoid multiple forced CUDA sync caused by H2D and D2H transfers, please add the <span style="color:#c77dff;">gloo</span> backend in `init_process_group`. This will significantly reduce communication latency.

<p align="center">
  <b>Any Sequence Length</b><br>
  U*: Ulysses Attention, <b>UAA: Ulysses Anything Attenton</b>, UAA*: UAA + Gloo, Device: NVIDIA L20<br>
  FLUX.1-Dev w/o CPU Offload, 28 steps; Qwen-Image w/ CPU Offload, 50 steps; Gloo: Extra All Gather w/ Gloo
</p>

|CP2 w/ U* |CP2 w/ UAA* | CP2 w/ UAA |  L20x1 | CP2 w/ UAA* | CP2 w/ U* |  L20x1 |  CP2 w/ UAA* | 
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
|FLUX, 13.87s|**🎉13.88s**|14.75s|23.25s| **🎉13.75s**|Qwen, 132s|181s|**🎉133s**|
|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/uaa/flux.C0_Q0_NONE_Ulysses2.png" width=110px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/uaa/flux.C0_Q0_NONE_Ulysses2_ulysses_anything.png" width=110px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/uaa/flux.C0_Q0_NONE_Ulysses2_ulysses_anything.png" width=110px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/uaa/flux.1008x1008.C0_Q0_NONE.png" width=110px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets//uaa/flux.1008x1008.C0_Q0_NONE_Ulysses2_ulysses_anything.png" width=110px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/uaa/qwen-image.1312x1312.C0_Q0_NONE_Ulysses2.png" width=110px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/uaa/qwen-image.1328x1328.C0_Q0_NONE.png" width=110px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/uaa/qwen-image.1328x1328.C0_Q0_NONE_Ulysses2_ulysses_anything.png" width=110px>|
|1024x1024|1024x1024|1024x1024|1008x1008|1008x1008|1312x1312|1328x1328|1328x1328|
|✔️U* ✔️UAA|✔️U* ✔️UAA|✔️U* ✔️UAA| NO CP|❌U* <span style="color:#c77dff;">✔️UAA</span>|✔️U* ✔️UAA|NO CP|❌U* ✔️UAA|


<span style="color:#c77dff;">Any Head Num</span>: By the way, Ulysses Attention and UAA in cache-dit now support arbitrary numbers of heads via additional padding and unpadding operations implemented before and after all-to-all. The overhead incurred by these extra padding and unpadding steps can be **partially hidden** through asynchronous communication. This support for arbitrary head counts is **automatically activated** whenever the number of heads is not divisible by the world size. For Example: 


<p align="center">
  <b>Any Head Num</b><br>
  Ulysses: Ulysses Attention, <b>FP8 Ulysses: Ulysses w/ FP8 All2All</b>, Device: NVIDIA L20<br>
  🔥<b>Z-Image</b> (Head=30, ❌<b>CAN NOT</b> divisible by 4), 1024x1024, 9 steps.
</p>

|Ulysses 2, L20|Ulysses 4|FP8 Ulysses 4| + Cache | + FP8 DQ | 
|:---:|:---:|:---:|:---:|:---:|  
|1024x1024, 3.19s|1024x1024, 1.98s|1024x1024, 1.89s|1024x1024, 1.63s|1024x1024, 1.23s|  
|<img width="180" height="180" alt="zimage C1_Q0_NONE_Ulysses2_sdpa_cudnn" src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/zimage.C1_Q0_NONE_Ulysses2_sdpa_cudnn.png" />|<img width="180" height="180" alt="zimage C1_Q0_NONE_Ulysses4_sdpa_cudnn" src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/zimage.C1_Q0_NONE_Ulysses4_sdpa_cudnn.png" />|<img width="180" height="180" alt="zimage C1_Q0_NONE_Ulysses4_ulysses_float8_sdpa_cudnn" src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/zimage.C1_Q0_NONE_Ulysses4_ulysses_float8_sdpa_cudnn.png" />|<img width="180" height="180" alt="zimage C1_Q0_DBCache_F1B0_W4I1M0MC0_R0 6_SCM111110101_dynamic_CFG0_T0O0_Ulysses4_S2_ulysses_float8_sdpa_cudnn" src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/zimage.C1_Q0_DBCache_F1B0_W4I1M0MC0_R0.6_SCM111110101_dynamic_CFG0_T0O0_Ulysses4_S2_ulysses_float8_sdpa_cudnn.png" />|<img width="180" height="180" alt="zimage C1_Q1_float8_DBCache_F1B0_W4I1M0MC0_R0 6_SCM111110101_dynamic_CFG0_T0O0_Ulysses4_S2_ulysses_float8_sdpa_cudnn" src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/zimage.C1_Q1_float8_DBCache_F1B0_W4I1M0MC0_R0.6_SCM111110101_dynamic_CFG0_T0O0_Ulysses4_S2_ulysses_float8_sdpa_cudnn.png" />|  


We have also implemented a **padding-free** version that support any head num. Please be informed that this solution cannot be used when seq len is not divisible by world size. Users can enable this feature through environment variables:

```bash
export CACHE_DIT_UNEVEN_HEADS_COMM_NO_PAD=1 # NOT WORK if seq len is also not divisible by world size
```

Important: Please note that **Ulysses Anything Attention (UAA)** is currently an **experimental** feature. It has not undergone large-scale testing, and may introduce a slight performance degradation while the <span style="color:#c77dff;">cpu:gloo</span> commucation backend is not available.

## Async Ulysses QKV Projection

<div id="ulysses-async"></div>


![async_ulysses](https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/async_ulysses.png)

Inspired by [ByteDance-Seed/VeOmni: Async Ulysses CP](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/distributed/sequence_parallel/async_ulysses.py), we have also added support for <span style="color:#c77dff;">Async Ulysses QKV Projection</span> for certain models in cache-dit. This enables partial overlap of communication and computation, which can further enhance the performance of Ulysses style Context Parallelism. Currently, only the 🔥[FLUX.1](https://huggingface.co/black-forest-labs/FLUX.1-dev), 🔥[Qwen-Image](https://github.com/QwenLM/Qwen-Image), 🔥[Z-Image](https://github.com/Tongyi-MAI/Z-Image), 🔥[Ovis-Image](https://github.com/AIDC-AI/Ovis-Image), 🔥[FLUX.2](https://huggingface.co/black-forest-labs/FLUX.2-dev) and 🔥[LongCat-Image](https://github.com/meituan-longcat/LongCat-Image) models are supported, and more models will be added in the future—stay tuned!

```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(...),
  # Set `ulysses_async` as True to enable Async Ulysses QKV Projection.
  parallelism_config=ParallelismConfig(
    ulysses_size=2,
    ulysses_async=True,
  ),
)
```


<p align="center">
  Ulysses: Standard Ulysses Attention, <b>Async Ulysses</b>: Ulysses Attention with Async QKV Projection
</p>

|L20x2 w/ Ulysses| w/ Async Ulysses|w/ Ulysses + compile| w/ Async Ulysses + compile|
|:---:|:---:|:---:|:---:|  
|FLUX.1, 13.87s|**🎉13.20s**|12.21s|**🎉11.97s**|
|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/flux.1024x1024.C0_Q0_NONE_Ulysses2.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/flux.1024x1024.C0_Q0_NONE_Ulysses2_ulysses_async_qkv_proj.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/flux.1024x1024.C1_Q0_NONE_Ulysses2.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/flux.1024x1024.C1_Q0_NONE_Ulysses2_ulysses_async_qkv_proj.png" width=222px>

## Async FP4/FP6/FP8 Ulysses Attention

<div id="ulysses-async-fp8"></div>

![async_ulysses_fp8](https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/async_ulysses_fp8.png)

cache-dit supports <span style="color:#c77dff;">Async FP4/FP6/FP8 Ulysses Attention</span> for supported DiTs. Low-precision communication is configured only by `quant_communicate_kwargs`; an empty dictionary keeps the default BF16 path. FP4 E2M1, FP6 E2M3, and FP8 E4M3 all default to `per_group_16`. FP6/FP8 also accept explicit `per_token` and `per_group_32`; FP4 accepts only `per_group_16`. When communication quantization is enabled, Q/K/V/O use the quantized path by default. Set `quantize_k=False` to keep K in BF16 and protect the numerically sensitive `Softmax(Q@K^T)` computation; LSE always remains BF16. The fused O path requires the global head count and global sequence length to be divisible by `ulysses_size`; disable communication quantization for unsupported shapes.

```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(...),
  parallelism_config=ParallelismConfig(
    ulysses_size=2,
    quant_communicate_kwargs={
      "bits": 8,                       # 8=FP8, 6=packed FP6 E2M3, 4=packed FP4 E2M1
      "quant_type": "per_group_16",   # per_token / per_group_16 / per_group_32 (FP4: G16 only)
      "quantize_k": False,             # Optional: keep K in BF16 (defaults to True).
    },
    # FP6 with the unified default group-16 granularity can be written simply as:
    # quant_communicate_kwargs={"bits": 6},
    # FP4 with its default (and only) group-16 granularity:
    # quant_communicate_kwargs={"bits": 4},
  ),
)
```

The CLI uses the same keys in one comma-separated option, for example `--quant-communicate-config 'bits=8,quant_type=per_group_16'`, `--quant-communicate-config 'bits=6'`, or `--quant-communicate-config 'bits=4'`. The old `--ulysses-float8*` options are removed. Communication quantization requires Ulysses parallelism with `ulysses_size > 1`.

Communication quantization covers the Ulysses Q/K/V/O all-to-all transfers of the standard, `ulysses_anything`, async Ulysses, `ulysses_head_chunk`, and USP paths. In USP, only the Ulysses all-to-all legs are quantized: the Ring P2P K/V rotation and broadcast attention-mask gathers stay BF16, as does LSE. The CP GQA strategies (`group_aligned_flash_varlen` and `replicate_kv_sequence`) do not use the quantized all-to-all — they exchange Q/K/V/O as BF16, or gather K/V as BF16 — so combining them with `quant_communicate_kwargs` raises a clear `ValueError` instead of silently falling back to BF16.

FP8 rows contain `D` payload bytes followed by `ceil(D/G)` scales. FP6 uses native E2M3 conversion and packs four 6-bit codes into three bytes inside a `uint8` transport tensor; its payload and total row width are aligned to four bytes. FP4 uses native E2M1 conversion and packs two 4-bit codes per byte (even element in the low nibble), with `ceil(D/2)` payload bytes and one scale per 16 elements. All formats zero alignment padding, support a final partial group, and choose the smallest row width satisfying the 16-byte alignment rule for every per-rank chunk. QKV retains FP32 scales and epsilon `1e-6`; O and the generic path retain BF16 scales and epsilon `1e-4`. FP4/FP6 require sm100+ native conversion support and have been validated on sm120a. Lower bit widths reduce payload traffic but add pack/unpack work and quantization error, so evaluate both end-to-end latency and accuracy on the target model.

On PCIe-only multi-socket machines, cache-dit emits a one-time warning when a CP group spans NUMA nodes through `SYS` links and no NVLink is detected. This is a diagnostic only: process groups and rank placement are not changed. Topology discovery is fail-open when `nvidia-smi` is unavailable or its output cannot be parsed.

|L20x2 w/ Ulysses| w/ Ulysses FP8|w/ Ulysses + compile|w/ Ulysses FP8 + compile|
|:---:|:---:|:---:|:---:|
|FLUX.1, 13.87s|**🎉13.36s**|12.21s|**🎉11.54s**|
|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/flux.1024x1024.C0_Q0_NONE_Ulysses2.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/flux.1024x1024.C0_Q0_NONE_Ulysses2_ulysses_float8.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/flux.1024x1024.C1_Q0_NONE_Ulysses2.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/parallelism/flux.1024x1024.C1_Q0_NONE_Ulysses2_ulysses_float8.png" width=222px>|


## Generalize Async Ulysses with Head Chunk: `ulysses_head_chunk`

<div id="ulysses-head-chunk"></div>

Standard Ulysses posts Q/K/V all-to-all collectives over the whole local head set and only then
starts attention, so communication and attention do not overlap. With
<span style="color:#c77dff;">ulysses_head_chunk</span>, cache-dit generalizes async Ulysses by splitting the
local heads into `G` chunks. `_All2AllHeadChunkComm` packs and posts one fused QKV collective per
chunk, then each chunk waits for its input, calls the selected backend's **ordinary** `forward_op`,
and posts its output all-to-all. All input collectives are posted before the first attention chunk
runs, so attention overlaps the neighbouring chunks' communication. Backends neither implement a
special A2A kernel nor see the physical communication layout.

Only the head axis is split. The QKVO collectives still give every rank the **complete** sequence
for the heads in its chunk, so each chunk is a full-sequence attention over a disjoint head subset.
The chunks are therefore independent and need no cross-chunk softmax/LSE merge; Ring attention, by
contrast, splits the sequence and must combine partial softmax statistics. Head chunking changes
only the schedule, not the math, and FFPA outputs remain bitwise equal to standard Ulysses — with the
same `quant_communicate_kwargs` when communication quantization is enabled.

This path needs no model-specific async-QKV planner or method-wrapper adaptation; standard Ulysses
CP support plus the dense-MHA contract is sufficient. It is mutually exclusive with
`ulysses_async`: configure one or the other, never both. On PRO 5000 FLUX workloads, prefer
**FFPA + head chunk**. In our 28-step transformer-compile measurements, FFPA BF16 achieved
`1.0150x/1.0771x` on CP2/CP4, FFPA FP8 reached `1.0545x` on CP2, and FFPA FP4 reached `1.0533x`;
these tested configurations were better than native SDPA, FA2, and FlashInfer. Existing
`ulysses_async` remained faster for FFPA BF16 CP2 (`1.0341x` versus `1.0150x`), so select by backend
and CP degree rather than combining both options.

![Generalize Async Ulysses with Head Chunk overlap](../assets/ulysses_head_chunk_overlap.png)

*Schematic with `G = 3`; block widths show ordering, not measured durations.*

```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(...),
  parallelism_config=ParallelismConfig(
    ulysses_size=2,
    ulysses_head_chunk=True,        # enable Generalize Async Ulysses with Head Chunk
    ulysses_head_chunk_groups=0,    # 0 = auto (backend, shape, batch, and SM heuristic)
  ),
)
```

The CLI takes the same two keys: `--parallel-config 'ulysses=2,ulysses_head_chunk=true'`, or
`--parallel-config 'ulysses=2,ulysses_head_chunk=true,ulysses_head_chunk_groups=4'`. The default remains
standard Ulysses; `ulysses_head_chunk` is always an explicit opt-in.

`ulysses_head_chunk_groups=0` (the default) auto-selects `G`. The measured paying-back cases are
PRO 5000 with B1 and more than 4096 global tokens: FFPA with CP4 and native SDPA with CP2. Every
other backend and shape resolves to `G1`, which runs the standard Ulysses exchange (see below).
Auto grouping estimates how many attention CTAs one head occupies
(`ceil(ulysses_size * S_LOCAL / 128)`), includes the batch count in the wave count, and keeps one
group when the whole attention fits in one wave with at least one eighth of the SMs spare. Otherwise
it prefers divisors whose final wave leaves at least one eighth of the SMs available to NCCL, then
picks the candidate whose `H_LOCAL / G` is closest to the concurrent-head target, preferring the
larger `G` on a tie. `G` is capped at 4. The 128-row tile is only a backend-neutral heuristic, not a
sequence-alignment requirement, and an explicit manual `G` always overrides it.

`G1` is not a chunked exchange: one group is exactly the standard Ulysses protocol, so the
implementation delegates to it instead of paying a pack/unpack round for no benefit.

For native CP2, the observed slower NCCL collectives were not an inherent chunk-payload or layout
penalty. Compute-free measurements with identical real payloads gave `0.801/0.789 ms` for standard
versus `G2` QKV exchanges and `0.277/0.296 ms` for output exchanges. Under `torch.compile`, Inductor
could instead move a later chunk's QKV post behind the previous chunk's attention, reducing overlap
and leaving more NCCL time exposed. The existing ATen all-to-all and wait ops are therefore marked
`EffectType.ORDERED`, preserving the source schedule: post all QKV groups before the first wait. The
resulting `G3` timeline has attention overlapping all 684 NCCL kernels, with exposed NCCL falling
from about 203-216 ms to 132-138 ms in the measured microbenchmark.

Attention wave quantization determines how much of that communication win survives end to end. For
the CP2 FLUX shape, native 12/6/4/3-head calls cost `0.621/0.315/0.315/0.159 ms`; three 4-head calls
can therefore cancel the NCCL saving. The native head-chunk path selects cuDNN only for 3 or 4 heads
per chunk, reducing the 4-head call to `0.291 ms`. With fresh Inductor caches, FLUX 1024x1024, 28 steps
and transformer compile measured:

| Configuration | Standard Ulysses | Head chunk |
|---|---:|---:|
| native, bf16 | 8.64 s | auto 8.54 s; explicit `G3` 8.58 s |
| native, FP8 communication | 8.23 s | explicit `G3` 8.10 s |
| FFPA, bf16 | 8.86 s | explicit `G2` 8.82 s (noise-level) |

The native gain is real but small, about 1-2%, not a claim that every `G` or shape is faster. cuDNN
also changes native attention's reduction order: the measured 28-step image comparisons were
`36.53 dB` for bf16 `G3` versus standard and `29.52 dB` with FP8 communication. Eager multi-rank
protocol tests remain bitwise against standard Ulysses; compiled end-to-end images are not expected
to be bit-identical.

Head chunking also works under `torch.compile`. The per-chunk exchanges are functional collectives
with an explicit, deferred `wait_tensor`, and the host-side schedule check runs once outside the
compiled region. `fc.all_to_all_single` cannot be used as-is: while tracing it waits immediately
(`_functional_collectives._maybe_wrap_tensor` replaces the async wrapper with `wait_tensor`), which
serializes every chunk. `ORDERED` effects then prevent Inductor from undoing the deferred-wait
pipeline during scheduling.

Constraints, all enforced with a loud error instead of a fallback:

| Item | Supported |
|---|---|
| Parallelism | Pure Ulysses with `ulysses_size` 2 or 4; hybrid Ulysses x TP (including `tp_sequence_parallel=True`) also works, and the head count it splits is then the TP-sharded `H_GLOBAL / tp_size` |
| Communication tensors | fp16/bf16 CUDA Q/K/V with identical shapes; `quant_communicate_kwargs` requires bf16 |
| Validated regular backends | `native` (PyTorch SDPA), `flash` (FA2), `ffpa`, `ffpa_fp8`, `ffpa_fp8_per_block`, `ffpa_fp4`; `flashinfer` FA2 is a separate B1-only opt-in |
| Heads | `(H_GLOBAL / tp_size) % (ulysses_size * head_groups) == 0` for chunked execution, one KV head per query head (dense MHA). With `ulysses_anything=True` and `ulysses_head_chunk_groups in (0, 1)`, uneven post-TP head counts automatically fall back to standard UAA Ulysses; explicit `G > 1` still requires divisibility |
| Attention options | For `G>1`, no `attn_mask`, causal, dropout, `return_lse`, GQA, or CP GQA strategy; the G1 and uneven-head UAA delegations follow standard Ulysses |
| Mutually exclusive with | `ring_size > 1`, `ulysses_async` (which is also mutually exclusive with `tp_sequence_parallel=True`); TP alone (no Ulysses) cannot use it |

`tp_sequence_parallel=True` explicitly opts into the native zero-DTensor TP runtime and shards the packed sequence inside the TP group (`token_sharded` activation layout). Plain `tp_size > 1` without `tp_overlap=True` or `tp_sequence_parallel=True` keeps the default PyTorch DTensor TP path.

There is no global sm_120, fixed-head-dim, or `S_LOCAL % 128 == 0` restriction. Each regular backend
still enforces its own hardware, dtype, head-dim, and sequence constraints. In particular, FA2 keeps
its vendor limits, and FlashInfer currently accepts only B1 dense non-causal MHA with fp16/bf16.

The FFPA FP8, FP8 per-block, and FP4 options quantize **inside the attention kernel**; their Q/K/V,
outputs, and communication tensors remain fp16/bf16. This is different from
`quant_communicate_kwargs`, which quantizes the QKVO communication itself. The two are independent
and can be combined; the head-chunk protocol supports communication quantization too, see
[Quantized communication inside head chunks](#ulysses-head-chunk-quant).

For B1 the plain fp16/bf16 path exposes received Q/K/V planes to the backend as zero-copy strided
NHD views. A contiguous NHD attention output is viewed directly as the output send plane; a
non-contiguous output is materialized explicitly. For B>1, `(w,b,s)` cannot be represented by one
ordinary four-dimensional strided view, so the communicator performs explicit input and output
relayouts instead of using an incorrect view. The quantized path never allocates those bf16
buffers: each chunk is packed by the FP4/FP6/FP8 kernel and dequantized on arrival.

Let `beta` be the byte size of one rank's complete Q/K/V planes and `gamma` the byte size of its
complete attention output. On the plain bf16 path QKV send/receive buffers peak at `2 * beta`
(`6 * gamma`); releasing consumed QKV send buffers keeps output send/receive/merge (`3 * gamma`)
within that same `6 * gamma` peak (about 72 MiB per rank for FLUX.1-dev at 1024x1024 with CP2, B1).
The quantized path replaces `beta` and `gamma` with their packed widths (FP8 halves them, FP4
quarters them) and adds one dequantized bf16 chunk per in-flight group. B>1 additionally materializes
relayout temporaries (up to roughly `beta + gamma`), and an uneven split re-materializes one
contiguous plane per chunk (another `beta` in total); do not apply the B1 zero-copy memory estimate
to those paths. The group count is never lowered silently, so an out-of-memory condition surfaces as
an error.

The pipeline uses functional collectives under `torch.compile`; only its one-shot host-side schedule
validation is outside the traced graph. CUDA Graph capture is rejected explicitly. Compile-mode
speedups remain backend-, shape-, and CP-dependent: use the current native CP2 and FFPA measurements
above as platform-specific evidence, not a guarantee for another model or group count. A failure in
one rank's backend can leave its CP peers waiting in NCCL; inspect every rank's backend, device,
shape, and schedule.

!!! note
    This is a cache-dit extension of the CP runtime. The diffusers `context_parallel_config` entry
    point does not carry these fields, so enable it through cache-dit's own `ParallelismConfig` or
    the CLI.

### Quantized communication and uneven sequences inside head chunks

<div id="ulysses-head-chunk-quant"></div>

`ulysses_head_chunk` composes with `quant_communicate_kwargs` and with `ulysses_anything`. The three
knobs are logically orthogonal: head chunks split the head axis, `ulysses_anything` only changes the
all-to-all split sizes when ranks own different `S_LOCAL`, and communication quantization only
changes the numeric representation of Q/K/V/O. None of them changes the "full sequence x disjoint
head subset" semantics, so the combined result matches standard Ulysses with the same
`quant_communicate_kwargs` **bit for bit**: quantization is applied per `(batch, token, head)` row,
so a row's packed bytes do not depend on which chunk or partition carries it.

Head chunks are assigned as contiguous global head blocks. Chunk `g` covers
`[g * W * HC, (g + 1) * W * HC)` and rank `r` owns the sub-block `[g * W * HC + r * HC, + HC)`, where
`W` is `ulysses_size` and `HC = H_GLOBAL / (W * G)`. That makes each chunk one contiguous slice of the
Q/K/V head axis, which the fused FP4/FP6/FP8 quantizer reads through its strides without a head
reorder, and the received output is already in global head order inside its chunk. With `G = 1` this
degenerates to the standard Ulysses layout.

```python
parallelism_config=ParallelismConfig(
  ulysses_size=4,
  ulysses_head_chunk=True,
  ulysses_head_chunk_groups=0,        # auto
  ulysses_anything=True,              # only needed for uneven per-rank S_LOCAL
  quant_communicate_kwargs={"bits": 8, "quant_type": "per_group_16"},
)
```

```bash
python3 -m cache_dit.generate flux \
  --parallel-config 'ulysses=2,ulysses_head_chunk=true' \
  --quant-communicate-config 'bits=8'
```

Additional constraints, on top of the table above: the quantized path requires **bf16** Q/K/V
(the FP4/FP6/FP8 communication quantizer does not accept fp16). Under `ulysses_anything=True`,
explicit `G > 1` still requires `(H_GLOBAL / tp_size) % (W * G) == 0`, while auto (`G = 0`) and
`G = 1` fall back to standard UAA Ulysses when post-TP heads are not divisible by `W`. When the split
is uneven, the auto group count consumes the average local length so every rank resolves the same `G`;
the split sizes are gathered once per forward and reused by every chunk. The quantized head-chunk path
always uses one fused QKV collective per chunk, so `CACHE_DIT_DISABLE_ULYSSES_FUSED_QKV` (which only
affects standard UAA) does not apply to it.

On PRO 5000 with FLUX.1-dev (1024x1024, 28 steps, FFPA, transformer compile), the two optimizations
stack almost additively and the combined arm is the fastest measured configuration: CP2
8.79s standard -> 8.66s head chunk (auto `G`) -> 8.08s with FP8 communication -> **7.98s** with
FP8 communication and `G=2` (1.101x); CP4 5.43s -> 5.05s -> 4.81s -> **4.80s** with `G=3`
(1.131x). Auto `G` stays within 1% of the hand-tuned optimum under quantized communication, so the
default needs no extra tuning; `G=1` alone is a slight regression (CP2 0.987x). Full table and
commands: [EXAMPLES.md](../EXAMPLES.md#ulysses-head-chunk-with-quantized-communication).

## Ring Attention with Batched P2P  

Currently, cache-dit support 2 ring_rotate_method, namely, <span style="color:#c77dff;">allgather</span> and <span style="color:#c77dff;">p2p</span>. `allgather`: Use allgather to gather the key and value tensors. `p2p`: Use batch_isend_irecv ops to rotate the key and value tensors (default). This method is more efficient due to th better overlap of communication and computation.

```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(...),
  # Set `ring_rotate_method` as 'p2p' to enable the faster ring attention implementation
  parallelism_config=ParallelismConfig(
    ring_size=2,
    ring_rotate_method='p2p', # default is 'p2p'
  ),
)
```

The FLUX.1-dev benchmark for Ring w/ allgather (AG), Ring w/ batched p2p (p2p) and Ulysses listed as following:

|Ring-2 w/ AG| Ring-2 w/ <span style="color:#c77dff;">p2p</span>| Ulysses-2 | Ring-4 w/ AG| Ring-4 w/ p2p| Ulysses-4 |  
|:---:|:---:|:---:|:---:|:---:|:---:| 
|14.01s|13.43s|13.87s|9.82s|9.16s|8.22s|


## USP: Unified Sequence Parallelism

<span style="color:#c77dff;">Unified Sequence Parallelism</span> combines Ring Attention and Ulysses Attention into a single approach for efficient long-sequence processing. It applies Ulysses’s all-to-all communication first to redistribute heads and sequence tokens, then uses Ring Attention to process the redistributed data, and finally reverses the all-to-all to restore the original layout.   

Ulysses Attention efficiently parallelizes across attention heads. Ring Attention handles very long sequences with minimal memory overhead. Together, they enable 2D parallelization across both heads and sequence dimensions

```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(...),
  # Set both `ulysses_size` and `ring_size` greater than 1
  parallelism_config=ParallelismConfig(
    ulysses_size=2, ring_size=2,
  ),
)
```

From the below table (FLUX.1-dev), it’s clear that Ulysses provides better throughput, but the number of devices it can use remains limited to the number of attention heads, a limitation that is solved by unified attention.

|Ring-4 w/ allgather| Ring-4 w/ batched p2p| Ulysses-4 | <span style="color:#c77dff;">USP-2-2</span> |
|:---:|:---:|:---:|:---:|
|9.82s|9.16s|8.22s|8.55s|

## CPU Offload with Context Parallelism

Context parallelism composes with both cache-dit's layerwise CPU offload and diffusers' model CPU
offload. The combinations below were verified on FLUX.1-dev (`1024x1024`, 28 steps, bf16,
`seed=0`, pure Ulysses on 2x RTX PRO 5000 72GB):

| Parallel config | Offload config | Verified result |
|---|---|---|
| `ulysses=2` | `--offload-config 'layerwise,async_transfer=true'` | Output is pixel-identical to `ulysses=2` without offload; layerwise hooks stream the transformer, text encoders and VAE (`FluxTransformer2DModel` 656 targets, `T5EncoderModel` 220, `AutoencoderKL` 122, `CLIPTextModel` 99). |
| `ulysses=2` | `--offload-config 'cpu_offload'` | Output is pixel-identical to `ulysses=2` without offload. Turns on diffusers `enable_model_cpu_offload`; its hook wraps the context-parallel `forward` wrapper. |
| `ulysses=2` + `--cache-config 'DBCache,rdt=0.12'` | `--offload-config 'layerwise,async_transfer=true'` | Works with `Cache Steps=12`; output is pixel-identical to the same CP + DBCache run without offload. |

Offload saves device memory at the cost of host-device transfers: on the measured FLUX.1-dev
`1024x1024` / 28-step run, CP2 inference took 8.21s without offload versus 20.53s (layerwise) and
20.83s (model CPU offload) (mean of 2 timed runs after 1 warmup, single prompt, seed 0); combine it
with caching for speed-sensitive low-memory runs.

Only the Ulysses + offload combinations above are verified. Hybrid context + tensor parallelism is
still rejected for `--offload-config 'cpu_offload'` by diffusers' tensor-parallel guard (cache-dit
records the active tensor-parallel config on its context-parallel config for that check); Ring
attention with offload was not verified.
