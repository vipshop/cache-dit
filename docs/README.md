<div align="center">
  <p align="center">
    <h2 align="center">
        ⚡️🎉A PyTorch-native Inference Engine with Cache, <br>Parallelism, Quantization and CPU Offload for DiTs
    </h2>
    <a href="https://pepy.tech/projects/cache-dit"><img src=https://static.pepy.tech/personalized-badge/cache-dit?period=total&units=ABBREVIATION&left_color=GRAY&right_color=BLUE&left_text=downloads/pypi ></a>
    <a href="https://pypi.org/project/cache-dit/"><img src=https://img.shields.io/github/release/vipshop/cache-dit.svg?color=GREEN ></a>
    <img src="https://img.shields.io/github/license/vipshop/cache-dit.svg?color=blue">
    <a href="https://cache-dit.readthedocs.io/en/latest/COMMUNITY/"><img src=https://img.shields.io/badge/🤗-Community-orange.svg ></a> 
    <a href="https://hellogithub.com/repository/vipshop/cache-dit" target="_blank"><img src="https://api.hellogithub.com/v1/widgets/recommend.svg?rid=b8b03b3b32a449ea84cfc2b96cd384f3&claim_uid=ofSCbzTmdeQk3FD&theme=small" alt="Featured｜HelloGitHub" /></a><br>
    <script async defer src="https://buttons.github.io/buttons.js"></script>
    <a class="github-button" href="https://github.com/vipshop/cache-dit" data-show-count="true" data-size="large" aria-label="Star">Star</a>
    <a class="github-button" href="https://github.com/vipshop/cache-dit/subscription" data-show-count="true" data-icon="octicon-eye" data-size="large" aria-label="Watch">Watch</a>
    <a class="github-button" href="https://github.com/vipshop/cache-dit/fork" data-show-count="true" data-icon="octicon-repo-forked" data-size="large" aria-label="Fork">Fork</a>
  </p>
</div>

<p align="justify"><strong>Cache-DiT</strong> is fast, easy to use, and flexible for various DiTs. It is a PyTorch-native inference engine with <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/CACHE_API/">cache</a>, <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/QUANTIZATION/">quantization</a>, <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/OFFLOAD/">offload</a>, <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/CONTEXT_PARALLEL/">parallelism</a> and <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/ATTENTION/">attention backends</a> (FA-2/3, <a href="https://github.com/vipshop/ffpa-attn">ffpa-attn</a>, Sage-2/3), and runs natively on NVIDIA GPUs, Huawei Ascend NPUs and AMD GPUs. It covers <b>60+</b> DiT pipeline families (<b>150+</b> Variants). </p>

<div align="center">
  <img src=assets/arch_v3.png >
</div>

<div align="center">
  <img src=assets/parallel_speedup_flux_h3.png >
</div>

<div align="center">
  <p> <h2>🚀Quick Start: Unified CLI</h2> </p>
</div>

```bash
pip install -U "cache-dit[core]" # core: cache, parallelism, quantization and serving.
# cu13 wheel: CUDA extensions (SVDQuant-W{2,3,4,6,8}-A{4,6,8}, FP8/FP6/FP4 communication, etc).
pip install -U "cache-dit[core]" --extra-index-url https://vipshop.github.io/cache-dit/whl/cu13/
```

<p align="justify">The FLUX command below demonstrates the <code>cache_dit.generate</code> CLI with parallelism, communication quantization, cache, FP8 GEMM/attention and compilation.</p>

```bash
# FP6 Ulysses (CP4) + Cache + FP8 GEMM + FP8 Attn + Compile (PRO 5000: 16.7s -> ⚡️1.57s).
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m cache_dit.generate black-forest-labs/FLUX.1-dev \
  --prompt "A cat holding a sign that says hello world" \
  --parallel-config 'ulysses=4' \
  --quant-communicate-config 'bits=6' \
  --cache-config 'DBCache,rdt=0.15' \
  --calibrator-config 'taylorseer,order=1' \
  --quantize-config 'float8_per_row' \
  --attn-config 'FFPA,bits=8' \
  --compile-config 'transformer'
```

<p align="justify">The CLI starts both workers itself (<code>--launcher auto</code>), so no external <code>torchrun</code> is needed. Drop <code>--parallel-config</code> and <code>--quant-communicate-config</code> for the single-GPU stack, and use <code>CUDA_VISIBLE_DEVICES=0,1</code> when the two cards are the first in the box. <code>python3 -m cache_dit.generate list</code> prints every bundled example.</p>

<p align="justify">To serve a model through the OpenAI-compatible API, use <code>cache_dit.serve</code>. The MiniMax-H3 command below is the validated eight-GPU full recipe for T2VA:</p>

```bash
# TP2 + Ulysses4 + TE/VAE-P + Cache + FP8 GEMM + FP4 Attn + Compile (PRO 5000: 1027s -> ⚡️53s).
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m cache_dit.serve MiniMaxAI/MiniMax-H3 \
  --parallel-config 'ulysses=4,tp=2,ulysses_anything=true,text=true,vae=true' \
  --quant-communicate-config 'bits=6' \
  --cache-config 'DBCache,rdt=0.12' \
  --quantize-config 'float8_per_row' \
  --attn-config 'FFPA,bits=4' \
  --compile-config 'transformer' --port 8000
```

<p align="justify">Call the OpenAI-compatible videos endpoint with a prompt; size, frame count, and sampling use the server defaults:</p>

```bash
curl -s http://localhost:8000/v1/videos --json '{"prompt":"The astronaut crosses the lunar surface as the camera pushes in towards the crater rim, dust drifting in the low gravity, earthrise on the horizon, cinematic."}'
```

<p align="justify">Quantization is a train-free path from a full-precision checkpoint to a smaller, faster one. Convert once into a self-contained directory, then serve that directory with FFPA 8-bit attention and a compiled transformer:</p>

```bash
# 1) Convert: NVFP4 transformer + FP8 weight-only text encoder (Qwen-Image-2.1-Turbo: 31G -> 14G).
python3 -m cache_dit.convert Qwen/Qwen-Image-2.1-Turbo \
  --quantize-config 'nvfp4,text:float8_wo' \
  --save-dir QUANT_DIR

# 2) Serve the quantized checkpoint. Its manifest restores every component; no second quantization.
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve QUANT_DIR \
  --attn-config 'FFPA,bits=8' \
  --compile-config 'transformer' \
  --port 8000

# 3) Query the OpenAI-compatible endpoint and decode the returned PNG (BF16: 3.50s -> NVFP4: 1.60s).
curl -s http://localhost:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "A glass teapot on a sunlit wooden table, steam curling upward, soft morning light.", "size": "1024x1024", "seed": 0, "response_format": "b64_json", "output_format": "png"}' \
  | python3 -c "import sys, json, base64; open('quant.png', 'wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"
```

<p align="justify">Three prompts, identical seeds: BF16 baseline (left of each pair) vs NVFP4 + FFPA (bits=8) served from the converted directory (right).</p>

<div align="center">
  <img src=assets/quantization_qwen21_turbo.png >
</div>

<p align="justify">More commands: 📘<a href="https://cache-dit.readthedocs.io/en/latest/EXAMPLES/">Quick Examples</a>. The complete generate/serve/convert option reference is 📘<a href="user_guide/CLI.md">CLI Reference</a>. The source build and the full documentation are available at 📘<a href="https://cache-dit.readthedocs.io/en/latest/">cache-dit.io</a>.</p>

<div align="center">
  <p> <h2>🚀Quick Start: Cache, Parallelism and Quantization</h2> </p>
</div>

```bash
pip install -U "cache-dit[core]" # PyPI, stable release with all core features.
pip install "cache-dit[core] @ git+https://github.com/vipshop/cache-dit.git" # latest.
```

```python
>>> import cache_dit
>>> from diffusers import DiffusionPipeline
>>> pipe = DiffusionPipeline.from_pretrained(...).to("cuda")
>>> cache_dit.enable_cache(pipe) # Cache Acceleration with One-line code.
>>> from cache_dit import DBCacheConfig, ParallelismConfig
>>> cache_dit.enable_cache( # Or, Hybrid Cache Acceleration + Parallelism.
...   pipe, cache_config=DBCacheConfig(), # w/ default
...   parallelism_config=ParallelismConfig(ulysses_size=2))
>>> from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig
>>> cache_dit.enable_cache( # Or, Hybrid Cache + Parallelism + Quantization.
...   pipe, cache_config=DBCacheConfig(), # w/ default
...   parallelism_config=ParallelismConfig(ulysses_size=2),
...   quantize_config=QuantizeConfig(quant_type=...))
>>> output = pipe(...) # Then, just call the pipe as normal.
```

<div align="center">
  <p> <h2>🚀Quick Start: SVDQuant (W4A4) PTQ/DQ workflow</h2> </p>
</div>

```bash
# Required: CUDA >= 13.2, PyTorch 2.15 (a CUDA 13.2 build), with GLIBC >= 2.34.
pip install -U "cache-dit[core]" --extra-index-url https://vipshop.github.io/cache-dit/whl/cu13/
# Latest, from source: one flag builds every CUDA extension (svdq, attn, ulysses, etc).
git submodule update --init --recursive --force # custom kernels need: cutlass, spdlog.
CACHE_DIT_BUILD_CUDA=1 pip install -e ".[core]" # default archs: sm_89, sm_120a.
```

```python
>>> from cache_dit import QuantizeConfig
>>> pipe = DiffusionPipeline.from_pretrained(...).to("cuda")
>>> # ✅ PTQ: "...{dtype}_r{rank}", required `calibrate_fn`.
>>> def calibrate_fn(**_: object) -> None:
...  for prompt in calibration_prompts: _ = pipe(...)
>>> pipe.transformer = cache_dit.quantize(
...  pipe.transformer, quant_config=QuantizeConfig(
...  quant_type="svdq_nvfp4_r32", calibrate_fn=calibrate_fn,
...  serialize_to="path"))
>>> pipe.transformer = cache_dit.load(pipe.transformer, "path")
```
```python
>>> # ✅ DQ: "...{dtype}_r{rank}_dq", NO calibration need.
>>> pipe.transformer = cache_dit.quantize(
...   pipe.transformer, quant_config=QuantizeConfig(
...   quant_type="svdq_{int4|nvfp4}_r{32|64|128|256|...}_dq",
...   svdq_kwargs={"smooth_strategy": "few_shot"})) 
>>> output = pipe(...) # Then, just call the pipe as normal.
```

<div align="center">
  <p> <h2>🚀Quick Start: Bucket-style Layerwise CPU Offload</h2> </p>
</div>

```python
>>> import cache_dit
>>> cache_dit.layerwise_offload(
...   pipe, # nn.Module: pipe, transformer, text_encoder, etc.
...   onload_device="cuda",
...   offload_device="cpu",
...   async_transfer=True,
...   transfer_buckets=4,
...   persistent_buckets=64,
...   persistent_bins=8,
...   prefetch_limit=True,
...   max_copy_streams=4,
...   max_inflight_prefetch_bytes="8gib")
>>> output = pipe(...) # Then, just call the pipe as normal.
```

## 🚪Supported DiT Models

<p align="justify">🎉Cache-DiT now supports <strong>60+ DiT pipeline families (150+ Variants)</strong>, covering the vast majority of DiT-based pipelines. For full support matrix and detailed usage, please refer to our docs at 📘<a href="https://cache-dit.readthedocs.io/en/latest/">cache-dit.io</a>.</p>

[diffusers-url]: https://github.com/huggingface/diffusers/tree/main/src/diffusers/models/transformers

<div align="center" markdown="1">

| Modality | Pipeline Series | Model Sources | Variants | C/P/Q/OF |
|:----------|:----------------|:-------------|:----------|:-------|
| Video | Pika H3 Flex (T2VA) 🔥 | [`🤗diffusers@0.43.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Pika-Labs/Pika-H3-Flex) | 1 |✔️/✔️/✔️/✔️ |
| Video | Pika H3 Flex (FL2VA) 🔥 | [`🤗diffusers@0.43.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Pika-Labs/Pika-H3-Flex) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Pika H3 Flex (REF2VA) 🔥 | [`🤗diffusers@0.43.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Pika-Labs/Pika-H3-Flex) | 1 | ✔️/✔️/✔️/✔️ |
| Video | SANA-Video 2B (T2V) 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Video | SANA-Video 2B (I2V) 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Video | SANA-WM (I2V) 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional-diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Image | FLUX.3 Klein 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/black-forest-labs/flux-3-image-klein) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Wan-Animate-2 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Wan-AI/Wan2.2-Animate-2-14B-Diffusers) | 2 | ✔️/✔️/✔️/✔️ |
| Image | Bria-Fibo 2.0 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/briaai/Fibo-2.0-dev) | 2 | ✔️/✔️/✔️/✔️ |
| Video | Kandinsky 6.0 (T2VA) 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers) | 1 | ✔️/✔️/✔️/✖️ |
| Audio | Stable Audio 3 (T2A) 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/stabilityai/stable-audio-3-medium) | 1 | ✔️/✔️/✔️/✔️ |
| Audio | LongCat-AudioDiT 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/ruixiangma/LongCat-AudioDiT-1B-Diffusers) | 2 | ✔️/✔️/✔️/✔️ |
| Image | Qwen-Image-2.1 🔥| [`🤗diffusers@0.41.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Qwen/Qwen-Image-2.1) | 3 | ✔️/✔️/✔️/✔️ |
| Video | LTX2.5 (DFR/T2V/I2V) 🔥| [`🤗diffusers@0.41.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Lightricks/LTX-2.5-Diffusers) | 6 | ✔️/✔️/✔️/✔️ |
| Video | Echo (JoyAI-Echo) 🔥 | [`🤗diffusers@0.41.0`][diffusers-url], [`🤗HF`](https://huggingface.co/jdopensource/JoyAI-Echo) | 1 | ✔️/✔️/✔️/✔️ |
| Video | MiniMax-H3 (T2VA) 🔥 | [`🤗diffusers@0.40.0`][diffusers-url], [`🤗HF`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 1 | ✔️/✔️/✔️/✔️ |
| Video | MiniMax-H3 (FL2VA) 🔥 | [`🤗diffusers@0.40.0`][diffusers-url], [`🤗HF`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 1 | ✔️/✔️/✔️/✔️ |  
| Video | MiniMax-H3 (Ref2VA) 🔥 | [`🤗diffusers@0.40.0`][diffusers-url], [`🤗HF`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 1 | ✔️/✔️/✔️/✔️ |  
| Image | H3-Image (T2I) 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | 1 | ✔️/✔️/✔️/✔️ |
| Image | H3-Image (Edit) 🔥 | [`🤗diffusers@0.42.0`][diffusers-url], [`🤗HF`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | 1 | ✔️/✔️/✔️/✔️ |
| Image | P-H3-Image (T2I) 🔥 | [`🤗diffusers@0.43.0`][diffusers-url], [`🤗HF`](https://huggingface.co/PrunaAI/P-H3-Image) | 1 | ✔️/✔️/✖️/✔️ |
| Image | P-H3-Image (Edit) 🔥 | [`🤗diffusers@0.43.0`][diffusers-url], [`🤗HF`](https://huggingface.co/PrunaAI/P-H3-Image) | 1 | ✔️/✔️/✖️/✔️ |
| Image | Joy-Image| [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Image | Krea-2 | [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/krea/Krea-2-Raw) | 1 | ✔️/✔️/✔️/✔️ |
| Image | Ideogram 4 🔥 | [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/ideogram-ai/ideogram-4-fp8) | 1 | ✔️/✔️/✔️/✔️ |
| Image | Anima | [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Any-Flow | [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Any-Flow-FAR | [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers) | 1 | ✖️/✖️/✔️/✔️ |
| Video | Cosmos3 (Omni) 🔥| [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/nvidia/Cosmos3-Super) | 1 | ✔️/✖️/✔️/✔️ |
| Video | Motif-Video (I2V) 🔥 | [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Motif-Technologies/Motif-Video-2B) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Motif-Video (I2V) 🔥 | [`🤗diffusers@0.39.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Motif-Technologies/Motif-Video-2B) | 2 | ✔️/✔️/✔️/✔️ |
| Image | ERNIE-Image 🔥 | [`🤗diffusers@0.38.0`][diffusers-url], [`🤗HF`](https://huggingface.co/baidu/ERNIE-Image) | 1 | ✔️/✔️/✔️/✔️ |
| Image | NucleusMoE-Image 🔥 | [`🤗diffusers@0.38.0`][diffusers-url], [`🤗HF`](https://huggingface.co/NucleusAI/Nucleus-Image) | 1 | ✔️/✔️/✔️/✔️ |
| Image | FLUX.2 Klein 🔥 | [`🤗diffusers@0.37.0`][diffusers-url], [`🤗HF`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | 3 | ✔️/✔️/✔️/✔️ |
| Image | GLM-Image 🔥 | [`🤗diffusers@0.37.0`][diffusers-url], [`🤗HF`](https://huggingface.co/zai-org/GLM-Image) | 1 | ✔️/✔️/✔️/✔️ |
| Image | LongCat-Image 🔥 | [`🤗diffusers@0.37.0`][diffusers-url], [`🤗HF`](https://huggingface.co/meituan-longcat/LongCat-Image) | 2 | ✔️/✔️/✔️/✔️ |
| Video | LTX2 | [`🤗diffusers@0.37.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Lightricks/LTX-2) | 6 | ✔️/✔️/✔️/✔️ |
| Video | Helios 🔥 | [`🤗diffusers@0.37.0`][diffusers-url], [`🤗HF`](https://huggingface.co/BestWishYsh/Helios-Base) | 2 | ✔️/✔️/✔️/✔️ |
| Image | FLUX.2 🔥 | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/black-forest-labs/FLUX.2-dev) | 1 | ✔️/✔️/✔️/✔️ |
| Image | Z-Image 🔥 | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | 6 | ✔️/✔️/✔️/✔️ |
| Image | Bria-Fibo | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/briaai/FIBO) | 2 | ✔️/✔️/✔️/✔️ |
| Image | Ovis-Image | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/ATH-MaaS/Ovis-Image-7B) | 1 | ✔️/✔️/✔️/✔️ |
| Image | Hunyuan-Image 🔥 | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/hunyuanvideo-community/HunyuanImage-2.1-Diffusers) | 2 | ✔️/✔️/✔️/✔️ |
| Image | Bria | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/briaai/BRIA-3.2) | 1 | ✔️/✖️/✔️/✔️ |
| Image | PRX / PRXPixel 🔥| [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Photoroom/prx-512-t2i-sft) | 2 | ✔️/✔️/✔️/✔️ |
| Image | FireRed-Image-Edit | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1) | 2 | ✔️/✔️/✔️/✔️ |
| Video | HunyuanVideo 1.5 🔥| [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-480p_t2v) | 2 | ✔️/✖️/✔️/✔️ |
| Video | ChronoEdit | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Kandinsky5 (I2V) | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers) | 2 | ✔️/✔️/✔️/✔️ |
| Video | Kandinsky5 (I2V) | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers) | 2 | ✔️/✔️/✔️/✔️ |
| Other | LucyEdit | [`🤗diffusers@0.36.0`][diffusers-url], [`🤗HF`](https://huggingface.co/decart-ai/Lucy-Edit-Dev)  | 1 | ✔️/✔️/✔️/✔️ |
| Image | Qwen-Image 🔥 | [`🤗diffusers@0.35.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Qwen/Qwen-Image) | 9+ | ✔️/✔️/✔️/✔️ |
| Video | Wan 2.2 (T2V/I2V) 🔥| [`🤗diffusers@0.35.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) | 3 | ✔️/✔️/✔️/✔️ |
| Video | SkyReelsV2 | [`🤗diffusers@0.35.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-720P-Diffusers) | 5 | ✔️/✔️/✔️/✔️ |
| Image | HiDream | [`🤗diffusers@0.34.0`][diffusers-url], [`🤗HF`](https://huggingface.co/HiDream-ai/HiDream-I1-Full) | 1 | ✔️/✖️/✔️/✔️ |
| Image | Chroma | [`🤗diffusers@0.34.0`][diffusers-url], [`🤗HF`](https://huggingface.co/lodestones/Chroma1-HD) | 3 | ✔️/✔️/✔️/✔️ |
| Image | VisualCloze | [`🤗diffusers@0.34.0`][diffusers-url], [`🤗HF`](https://huggingface.co/VisualCloze/VisualClozePipeline-384)  | 2 | ✔️/✔️/✔️/✔️ |
| Video | Cosmos | [`🤗diffusers@0.34.0`][diffusers-url], [`🤗HF`](https://huggingface.co/nvidia/Cosmos-1.0-Diffusion-7B-Text2World) | 7+ | ✔️/✖️/✔️/✔️ |
| Video | Wan-VACE 🔥| [`🤗diffusers@0.34.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Image | CogView4 | [`🤗diffusers@0.33.0`][diffusers-url], [`🤗HF`](https://huggingface.co/zai-org/CogView4-6B) | 2 | ✔️/✔️/✔️/✔️ |
| Image | OmniGen | [`🤗diffusers@0.33.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Shitao/OmniGen-v1-diffusers) | 1 | ✔️/✖️/✔️/✔️ |
| Image | Lumina 2 | [`🤗diffusers@0.33.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) | 2 | ✔️/✖️/✔️/✔️ |
| Video | Wan 2.1 (T2V/I2V) 🔥| [`🤗diffusers@0.33.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers) | 3 | ✔️/✔️/✔️/✔️ |
| Video | EasyAnimate | [`🤗diffusers@0.33.0`][diffusers-url], [`🤗HF`](https://huggingface.co/alibaba-pai/EasyAnimateV5.1-12b-zh-diffusers) | 3 | ✔️/✖️/✔️/✔️ |
| Video | ConsisID | [`🤗diffusers@0.33.0`][diffusers-url], [`🤗HF`](https://huggingface.co/BestWishYsh/ConsisID-preview) | 1 | ✔️/✔️/✔️/✔️ |
| Image | Sana (image) | [`🤗diffusers@0.32.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers) | 4 | ✔️/✖️/✔️/✔️ |
| Video | HunyuanVideo | [`🤗diffusers@0.32.0`][diffusers-url], [`🤗HF`](https://huggingface.co/hunyuanvideo-community/HunyuanVideo) | 4 | ✔️/✔️/✔️/✔️ |
| Video | Mochi | [`🤗diffusers@0.32.0`][diffusers-url], [`🤗HF`](https://huggingface.co/genmo/mochi-1-preview) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Allegro | [`🤗diffusers@0.32.0`][diffusers-url], [`🤗HF`](https://huggingface.co/rhymes-ai/Allegro) | 1 | ✔️/✖️/✔️/✔️ |
| Video | LTX | [`🤗diffusers@0.32.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Lightricks/LTX-Video) | 5 | ✔️/✔️/✔️/✔️ |
| Image | CogView3Plus | [`🤗diffusers@0.31.0`][diffusers-url], [`🤗HF`](https://huggingface.co/zai-org/CogView3-Plus-3B) | 1 | ✔️/✔️/✔️/✔️ |
| Image | FLUX | [`🤗diffusers@0.30.0`][diffusers-url], [`🤗HF`](https://huggingface.co/black-forest-labs/FLUX.1-dev) | 10+ | ✔️/✔️/✔️/✔️ |
| Image | HunyuanDiT-PAG | [`🤗diffusers@0.30.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Image | AuraFlow | [`🤗diffusers@0.30.0`][diffusers-url], [`🤗HF`](https://huggingface.co/fal/AuraFlow) | 1 | ✔️/✖️/✔️/✔️ |
| Image | Lumina | [`🤗diffusers@0.30.0`][diffusers-url], [`🤗HF`](https://huggingface.co/Alpha-VLLM/Lumina-Next-SFT-diffusers) | 2 | ✔️/✖️/✔️/✔️ |
| Video | CogVideoX | [`🤗diffusers@0.30.0`][diffusers-url], [`🤗HF`](https://huggingface.co/zai-org/CogVideoX-5b) | 4 | ✔️/✔️/✔️/✔️ |
| Audio | StableAudio | [`🤗diffusers@0.30.0`][diffusers-url], [`🤗HF`](https://huggingface.co/stabilityai/stable-audio-open-1.0) | 1 | ✔️/✖️/✔️/✔️ |
| Image | SD3 | [`🤗diffusers@0.29.0`][diffusers-url], [`🤗HF`](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) | 3 | ✔️/✖️/✔️/✔️ |
| Image | HunyuanDiT | [`🤗diffusers@0.28.1`][diffusers-url], [`🤗HF`](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-Diffusers) | 1 | ✔️/✔️/✔️/✔️ |
| Image | PixArt-Sigma | [`🤗diffusers@0.28.0`][diffusers-url], [`🤗HF`](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS) | 1 | ✔️/✔️/✔️/✔️ |
| Image | Amused | [`🤗diffusers@0.25.0`][diffusers-url], [`🤗HF`](https://huggingface.co/amused/amused-512) | 1 | ✔️/✖️/✔️/✔️ |
| Image | PixArt-Alpha | [`🤗diffusers@0.22.0`][diffusers-url], [`🤗HF`](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS) | 1 | ✔️/✔️/✔️/✔️ |
| Other | Shap-E | [`🤗diffusers@0.18.0`][diffusers-url], [`🤗HF`](https://huggingface.co/openai/shap-e) | 1 | ✔️/✖️/✔️/✔️ |
| Image | DiT | [`🤗diffusers@0.12.0`][diffusers-url], [`🤗HF`](https://huggingface.co/facebook/DiT-XL-2-256) | 1 | ✔️/✔️/✔️/✔️ |

<i> <b>C</b>: Cache; <b>P</b>: Parallelism; <b>Q</b>: Quantization; <b>OF</b>: Layerwise Offload; <b>@</b>: Minimum version. </i>

</div>

<div align="center">
  <p> <h2>🚀Built-in Pipelines Beyond 🤗Diffusers</h2>
</div>

[cache-dit-url]: https://github.com/vipshop/cache-dit/tree/v1.5.5/src/cache_dit/models/pipelines

<div align="center" markdown="1">

| Modality | Pipeline Series | Model Sources | Variants | C/P/Q/OF |
|:----------|:----------------|:-------------|:----------|:-------|
| Video | SANA-Video 2.0 (TI2V) | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.0_5B_720p) | 1 | ✔️/✔️/✔️/✔️ |
| Video | SANA-Video 2.0 (TI2V) | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.0_5B_720p) | 1 | ✔️/✔️/✔️/✔️ |
| Video | LingBot-Video Dense 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/robbyant/lingbot-video-dense-1.3b) | 1 | ✔️/✔️/✔️/✔️ |
| Video | MAGI-2 Preview (T2VA)  | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/sand-ai/MAGI-2-preview) | 2 | ✖️/✔️/✖️/✔️ |
| Video | MAGI-2 Preview (I2VA)  | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/sand-ai/MAGI-2-preview) | 2 | ✖️/✔️/✖️/✔️ |
| Image | Boogu-Image (T2I) 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit) | 1 | ✔️/✔️/✔️/✔️ |
| Image | Boogu-Image (IE2I) 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit) | 1 | ✔️/✔️/✔️/✔️ |
| Image | MOSS-Image 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | 2 | ✔️/✔️/✔️/✔️ |
| Image | Ming-Image 0.1 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design) | 2 | ✔️/✔️/✔️/✔️ |
| Image | HiDream-O1-Image 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/HiDream-ai/HiDream-O1-Image) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Fast-H3 🔥 |  [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree) | 2 | ✔️/✔️/✔️/✔️ |
| Video | CausVid-Wan 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/tianweiy/CausVid) | 1 | ✖️/✔️/✔️/✔️ |
| Video | LongLive 2.0 (5B) 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B) | 1 | ✔️/✔️/✔️/✔️ |
| Video | LongCat-Video (A2V) | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.5) | 1 | ✔️/✔️/✔️/✔️ |
| Video | LongCat-Video (AI2V) | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.5) | 1 | ✔️/✔️/✔️/✔️ |
| Video | Wan2.2-S2V (S2V) 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/Wan-AI/Wan2.2-S2V-14B) | 1 | ✔️/✔️/✔️/✔️ |
| Video | MOVA 360p (T2VA) 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/OpenMOSS-Team/MOVA-360p) | 1 | ✔️/✔️/✔️/✔️ |
| Video | MOVA 360p (I2VA) 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/OpenMOSS-Team/MOVA-360p) | 1 | ✔️/✔️/✔️/✔️ |
| Video | HY-Nomas (T2V) 🔥 | [`🎯cache-dit@1.5.5`][cache-dit-url], [`🤗HF`](https://huggingface.co/tencent/Hy-Nomas) | 1 | ✔️/✔️/✔️/✔️ |

</div>

## 🤖Agentic Workflows  

<p align="justify">Cache-DiT provides a <a href="https://github.com/vipshop/cache-dit/tree/main/.agents/skills/cache-dit-model-integration">model-integration</a> SKILL to help users integrate new DiT pipelines into Cache-DiT, including <strong>Cache, CP, TP, TE-P, VAE-P</strong> and carefully designed test cases. Users can use it with Coding Agents, e.g, <a href="https://docs.github.com/en/copilot">GitHub Copilot</a>, <a href="https://claude.ai">Claude Code</a>, <a href="https://opencode.ai/">Open Code</a>.</p>

```bash
gh skill install vipshop/cache-dit cache-dit-model-integration --allow-hidden-dirs
```

<p align="justify"><b>Model integration</b>: The SKILL guides the Coding Agent through: search and download the model weights (e.g. from <a href="https://huggingface.co">🤗Hugging Face</a> or <a href="https://www.modelscope.cn/">ModelScope</a>), match the model against the corresponding <a href="https://github.com/huggingface/diffusers">🤗Diffusers</a> pipeline and transformer code, and then implement support for it following the SKILL's instructions.</p>

```bash
/cache-dit-model-integration "Please download and support MiniMax-H3 in Cache-DiT."
```

<p align="justify"><b>Performance</b>: It can also run the <strong>performance matrix</strong> for models that Cache-DiT already supports. For examples:</p>

```bash
/cache-dit-model-integration "Run the perf matrix for MiniMax-H3 with 1/2/4/8 GPUs."
```

## 🌐Community Integration

<p align="justify">Cache-DiT is integrated with <a href="https://github.com/xdit-project/xDiT/tree/main/xfuser/model_executor/cache/adapters/cache_dit">xDiT</a>, <a href="https://github.com/Jasonzzt/ComfyUI-CacheDiT">ComfyUI</a>, <a href="https://nvidia.github.io/TensorRT-LLM/models/visual-generation.html#cache-dit">TensorRT-LLM</a>, <a href="https://github.com/sgl-project/sglang-omni/blob/abc7640446629a837d043355ff7a756eb2a0190a/sglang_omni/models/minimax_music3/dit.py#L329">SGLang Omni</a>, <a href="https://docs.sglang.io/diffusion/performance/cache/cache_dit.html">SGLang Diffusion</a>, <a href="https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/cache_dit/">vLLM-Omni</a>, and <a href="https://github.com/vladmandic/sdnext/blob/master/modules/cachedit.py">SD.Next</a>. Cache-DiT is also recommended for use with <a href="https://huggingface.co/docs/diffusers/main/en/optimization/cache_dit">Diffusers</a>, <a href="https://nunchaku.tech/docs/nunchaku/usage/cache.html#cache-dit">Nunchaku</a>, and <a href="https://mindie-sd.readthedocs.io/en/latest/zh/features/supported_matrix.html">MindIE-SD</a>.</p>

## ©️Acknowledgements

<p align="justify">Special thanks to vipshop's Computer Vision AI Team for supporting testing and deployment of this project. We learned and reused codes from: <a href="https://github.com/huggingface/diffusers">Diffusers</a>, <a href="https://github.com/sgl-project/sglang">SGLang</a>, <a href="https://github.com/vllm-project/vllm-omni">vLLM-Omni</a>, <a href="https://github.com/nunchaku-ai/nunchaku">Nunchaku</a>, <a href="https://github.com/xdit-project/xDiT">xDiT</a> and <a href="https://github.com/Shenyi-Z/TaylorSeer">TaylorSeer</a>.</p>


## ©️Citations

<div id="citations"></div>

```BibTeX
@misc{cache-dit@2025,
  title={Cache-DiT: A PyTorch-native Inference Engine with Cache, Parallelism, Quantization and CPU Offload for DiTs.},
  url={https://github.com/vipshop/cache-dit.git},
  note={Open-source software available at https://github.com/vipshop/cache-dit.git},
  author={DefTruth, vipshop.com, etc.},
  year={2025}
}
```
