# Tensor Parallelism

<div id="tensor-parallelism"></div>

cache-dit is also compatible with <span style="color:#c77dff;">Tensor Parallelism</span>. Currently, we support the use of <span style="color:#c77dff;">Hybrid Cache</span> + <span style="color:#c77dff;">Tensor Parallelism</span> scheme (via <span style="color:#c77dff;">NATIVE_PYTORCH</span> parallelism backend) in cache-dit. Users can use Tensor Parallelism to further accelerate the speed of inference and **reduce the VRAM usage per GPU**! For more details, please refer to [📚examples/parallelism](https://github.com/vipshop/cache-dit/tree/main/examples). Now, cache-dit supported tensor parallelism for [FLUX.1](https://huggingface.co/black-forest-labs/FLUX.1-dev), 🔥[FLUX.2](https://huggingface.co/black-forest-labs/FLUX.2-dev), [Qwen-Image](https://github.com/QwenLM/Qwen-Image), 🔥[Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), [Qwen-Image-Lightning](https://github.com/ModelTC/Qwen-Image-Lightning), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Wan2.2](https://github.com/Wan-Video/Wan2.2), 🔥[Wan-Animate-2](https://huggingface.co/Wan-AI/Wan2.2-Animate-2-14B-Diffusers), [HunyuanImage-2.1](https://huggingface.co/tencent/HunyuanImage-2.1), [HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo) and [VisualCloze](https://github.com/lzyhha/VisualCloze), etc. cache-dit will support more models in the future.

```python
from cache_dit import ParallelismConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(...),
  # Set tp_size > 1 to enable tensor parallelism.
  parallelism_config=ParallelismConfig(tp_size=2),
)
```

|L20x1| TP-2 | TP-4 | + compile |
|:---:|:---:|:---:|:---:|  
|FLUX, 23.56s| 14.61s | 10.69s | 9.84s |
|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/flux.1024x1024.C0_Q0_NONE.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/flux.1024x1024.C0_Q0_NONE_TP2.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/flux.1024x1024.C0_Q0_NONE_TP4.png" width=222px>|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/flux.1024x1024.C1_Q0_NONE_TP4.png" width=222px>|


Please note that we have alreay support <span style="color:#c77dff;">Hybrid Parallelism (CP/USP + TP)</span> for 💥**Large DiT's** transformer module. Please refer to [Hybrid 2D and 3D Parallelism](./HYBRID_PARALLEL.md) for more details.

## SM120 TP communication overlap (`tp_overlap=True`)

Setting `tp_overlap=True` opts into the native zero-DTensor TP runtime and overlaps rowwise `TensorParallelLinear` GEMMs with Copy Engine AllReduce over PCIe shared memory:

| Precision (`quant_type`) | `tp_size=2` AR | `tp_size=4` AR | `tp_size=8` AR | 2D SP RS/AG |
| :--- | :---: | :---: | :---: | :---: |
| Unquantized BF16 | Yes | Yes | Yes | TP2 only |
| Native FP8 (`float8_per_row`, `float8_per_tensor`, `float8_per_block`) | Yes | Yes | Yes | TP2 (`per_row`/`per_block` RS, `per_row`/`per_block` AG) |
| Native NVFP4 (`nvfp4`, `backend=cache_dit`) | Yes | No | Yes | No |
| SVDQ W8A8 (`svdq_fp8_*` / `svdq_w8a8_*`) | Yes | Yes | No (skipped by discovery) | TP2 only |

TP8 uses a 4+4 two-island hierarchical Copy Engine protocol (intra-island 3-sender partial push to an island owner, symmetric cross-island exchange between `r` and `r ^ 4`, then island AllGather push) with hardware `cuStreamBatchMemOp_v2` flags and fixed tree summation `(((x0+x1)+x2)+x3) + (((x4+x5)+x6)+x7)`. TP8 overlap requires SM120 GPUs with Stream MemOp driver support (`cuStreamBatchMemOp_v2`, `cuMemcpyDtoDAsync_v2`); it does not support `tp_sequence_parallel=True`, SVDQ W4A4, or `nvfp4_weight_only` overlap. Non-W8A8 SVDQ layers (`SVDQW4A4Linear`, `SVDQW4A8Linear`, `SVDQW6A6Linear`, `SVDQWNA4Linear`) have no overlap spec and fail closed with a dedicated `ValueError` naming the layer (run with `tp_overlap=False`); other unsupported layer types are skipped during discovery, and `tp_overlap` raises `ValueError` if no eligible layers remain.

## SVDQ quantization with tensor parallelism

All canonical SVDQ families (`svdq_int4_*`, `svdq_nvfp4_*`, `svdq_fp8_*`/`svdq_w8a8_*`, `svdq_w4a8_*`, `svdq_fp6_*`/`svdq_w6a6_*`, `svdq_w1a4_*`, `svdq_w2a4_*`, `svdq_w3a4_*`) support online runtime TP on both the default PyTorch DTensor path and the explicit native zero-DTensor path (`tp_overlap=true` or `tp_sequence_parallel=true`). The rank list per family comes from one table (`config.py::SVDQ_FAMILY_RANKS`); `w8a8`/`fp8` and `fp6`/`w6a6` are alias spellings that load each other's checkpoints, while a different family or rank is rejected. Colwise layers share one smooth weight span across the TP group (`all_reduce(MAX)`), so `smooth_factor` is replicated and identical on every rank; rowwise layers quantize their local `K` slice and add the bias once after the local `all_reduce`. Non-divisible logical dimensions are padded per rank and an empty local shard raises `ValueError`. Checkpoint save/load assembles the per-rank local padded shards by family rule (colwise output-axis concatenation, rowwise `K` concatenation, per-rank derived tensors stacked), so the assembled checkpoint is bound to the saving TP degree and must be loaded into a target sharded with that same degree; `load_svdq` rejects any other target TP size with a `ValueError`. When ranks own differently shaped local shards, legacy gather raises `NotImplementedError` and the checkpoint must be saved as per-rank baked local shards (`cache-dit-convert --parallel-config 'tp=N'` for `_dq` checkpoints, or `_tp_baked_local_shards=True` online) and reloaded with `load_svdq(..., assign_local=True, tp_plan=..., tp_rank=rank)`, which is also the direct rank-local read path. See [QUANTIZATION.md](QUANTIZATION.md) for the per-family shard rules.
