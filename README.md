<div align="center">
  <p align="center">
    <h2 align="center">
      <img src=https://github.com/vipshop/cache-dit/raw/main/assets/cache-dit-logo-v2.png width=185px align="left">
      ⚡️🎉A PyTorch-native Inference Engine with Cache, <br>Parallelism, Quantization and CPU Offload for DiTs<br>
      <a href="https://pepy.tech/projects/cache-dit"><img src=https://static.pepy.tech/personalized-badge/cache-dit?period=total&units=ABBREVIATION&left_color=GRAY&right_color=BLUE&left_text=downloads/pypi ></a>
      <a href="https://pypi.org/project/cache-dit/"><img src=https://img.shields.io/github/release/vipshop/cache-dit.svg?color=GREEN ></a>
      <img src="https://img.shields.io/github/license/vipshop/cache-dit.svg?color=blue">
      <a href="https://cache-dit.readthedocs.io/en/latest/COMMUNITY/"><img src=https://img.shields.io/badge/🤗-Community-orange.svg ></a> 
      <a href="https://hellogithub.com/repository/vipshop/cache-dit" target="_blank"><img src="https://api.hellogithub.com/v1/widgets/recommend.svg?rid=b8b03b3b32a449ea84cfc2b96cd384f3&claim_uid=ofSCbzTmdeQk3FD&theme=small" alt="Featured｜HelloGitHub" /></a> 
    </h2>
  </p>
</div>

<p align="justify"><strong>Cache-DiT</strong> is fast, easy to use, and flexible for various DiTs. It is a PyTorch-native inference engine with <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/CACHE_API/">cache</a>, <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/QUANTIZATION/">quantization</a>, <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/OFFLOAD/">offload</a>, <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/CONTEXT_PARALLEL/">parallelism</a> and <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/ATTENTION/">attention backends</a> (FA-2/3, <a href="https://github.com/vipshop/ffpa-attn">ffpa-attn</a>, Sage-2/3), and runs natively on NVIDIA GPUs, Huawei Ascend NPUs, AMD GPUs and Moore Threads MUSA GPUs (via <a href="https://github.com/MooreThreads/torchada">torchada</a>). It covers <b>60+</b> DiT pipeline families (<b>150+</b> Variants). </p>

<div align="center">
  <img src=docs/assets/arch_v3.png >
</div>

<p align="justify"><b>Cache-DiT Cache Runtime</b>: A <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/CACHE_API/">unified cache runtime</a> for <b>Cache V1</b> and <b>Cache V2</b>. V1 collapses each block stack into a unified wrapper; V2 dispatches every physical block and preserves the stock transformer loop. Both share the same adapter and context abstraction, and <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/CACHE_API/#autoblockadapter">AutoCache</a> defaults to V2.</p>

<div align="center">
  <img src=docs/assets/cache_runtime_architecture.png alt="Cache-DiT Cache Runtime architecture">
</div>



## 🚀Quick Start

```bash
pip install -U "cache-dit[core]" # core: cache, parallelism, quantization and serving.
# cu13 wheel: CUDA extensions (SVDQuant-W{2,3,4,6,8}-A{4,6,8}, FP8/FP6/FP4 communication, etc).
pip install -U "cache-dit[core]" --extra-index-url https://vipshop.github.io/cache-dit/whl/cu13/
```

For MUSA, the `musa` extra declares `torchada`, `mate`, and the MATE-backed
`flash_attn_3` wrapper. Configure the Moore Threads package index in the
installer because Python project metadata names distributions but does not
select a private index:

```bash
# Install MUSA-only wheels from the Moore Threads index.
python -m pip install "mate==0.2.9" "flash_attn_3==0.2.9+musa" \
  --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple

# Install Cache-DiT and public dependencies from the normal index.
python -m pip install -U "cache-dit[musa]"
```

Cache-DiT probes `flash_attn_interface.flash_attn_varlen_func` lazily on MUSA.
If the MATE wrapper is unavailable, MAGI-2 keeps its SDPA/reference fallback.
<div align="center">
  <img src=docs/assets/parallel_speedup_flux_h3.png >
</div>
<p align="justify"><b>Generate CLI</b>: The FLUX command below demonstrates the <b><i>cache_dit.generate</i></b> CLI with cache acceleration, parallelism, FP6 communication, FP8 GEMM/attention and compilation.</p>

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

<p align="justify"><b>Serve CLI</b>: To serve a model through the OpenAI-compatible API, use <b><i>cache_dit.serve</i></b>. The MiniMax-H3 command below is the validated eight-GPU full recipe for T2VA and the simple serving recipe for  FLUX.1-dev with <b>Huawei Ascend NPUs</b>:</p>

```bash
# TP2 + Ulysses4 + TE/VAE-P + Cache + FP8 GEMM + FP4 Attn + Compile (PRO 5000: 1027s -> ⚡️53s).
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m cache_dit.serve MiniMaxAI/MiniMax-H3 \
  --parallel-config 'ulysses=4,tp=2,ulysses_anything=true,text=true,vae=true' \
  --quant-communicate-config 'bits=6' \
  --cache-config 'DBCache,rdt=0.12' \
  --quantize-config 'float8_per_row' \
  --attn-config 'FFPA,bits=4' \
  --compile-config 'transformer' \
  --port 8000

# Simple serving recipe for Huawei Ascend NPUs. Required mindiesd and torch_npu library.
# mindie-sd installation: https://mindie-sd.readthedocs.io/en/latest/zh/installation.html
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m cache_dit.serve black-forest-labs/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12' \
  --quantize-config 'w8a8_npu' \
  --ray-device npu 
```

<p align="justify">Call the OpenAI-compatible videos endpoint with a prompt; size, frames, and sampling use the server defaults:</p>

```bash
curl -s http://localhost:8000/v1/videos --json '{"prompt":"The astronaut crosses the lunar surface as the camera pushes in towards the crater rim, dust drifting in the low gravity, earthrise on the horizon, cinematic."}'
```

<div align="center">
  <img src=docs/assets/h3-single-no-fp6-fp6.gif >
</div>

<p align="justify"><b>Quantization workflow</b>: Quantization is a train-free path from a full-precision checkpoint to a smaller, faster one. For example, you can convert the model once into a self-contained directory, then serve that directory with FFPA 8-bit attention and a compiled transformer:</p>

```bash
# 1) Convert: NVFP4 transformer + FP8 weight-only text encoder once (31G -> 14G).
python3 -m cache_dit.convert Qwen/Qwen-Image-2.1-Turbo \
  --quantize-config 'nvfp4,text:float8_wo' \
  --save-dir QUANT_DIR

# 2) Serve the quantized checkpoint (PRO 5000 BF16: 3.50s -> NVFP4: ⚡️1.60s).
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve QUANT_DIR \
  --attn-config 'FFPA,bits=8' \
  --compile-config 'transformer' \
  --port 8000
```
<p align="justify">Then, query the OpenAI-compatible endpoint and decode. Three prompts, identical seeds: BF16 baseline (left of each pair) vs NVFP4 + FFPA (bits=8) served from the converted directory (right).</p>

```bash
curl -s http://localhost:8000/v1/images/generations --json '{"prompt": "A glass teapot on a sunlit wooden table, steam curling upward, soft morning light.", "size": "1024x1024", "seed": 0, "response_format": "b64_json", "output_format": "png"}'
```

<div align="center">
  <img src=docs/assets/quantization_qwen21_turbo.png >
</div>

<p align="justify"><b>ComfyUI Integration</b>: Cache-DiT is integrated with ComfyUI. The nodes own model loading, sampling and VAE/TE execution; cache-dit applies cache, quantization, parallelism, compile and offload inside its Ray workers. </p>

<div align="center">
  <img src=https://raw.githubusercontent.com/vipshop/cache-dit/main/docs/assets/comfyui_h3_image_quickstart.png width=381px>
  <img src=https://raw.githubusercontent.com/vipshop/cache-dit/main/docs/assets/comfyui_qwen_image_21_turbo_quickstart.png width=444px>
</div>

<p align="justify">More commands: 📘<a href="https://cache-dit.readthedocs.io/en/latest/EXAMPLES/">quick examples</a>. The <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/COMFYUI/"> ComfyUI </a> usage and the full documentation are available at 📘<a href="https://cache-dit.readthedocs.io/en/latest/">cache-dit.io</a>.</p>

## 🌐Community Integration

<p align="justify">Cache-DiT is integrated with 
  <a href="https://github.com/xdit-project/xDiT/tree/main/xfuser/model_executor/cache/adapters/cache_dit">xDiT</a>, 
  <a href="https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/python/dit/cache_dit">xLLM</a>,
  <a href="https://cache-dit.readthedocs.io/en/latest/user_guide/COMFYUI/">ComfyUI</a>, 
  <a href="https://nvidia.github.io/TensorRT-LLM/models/visual-generation.html#cache-dit">TensorRT-LLM</a>, 
  <a href="https://github.com/sgl-project/sglang-omni/blob/abc7640446629a837d043355ff7a756eb2a0190a/sglang_omni/models/minimax_music3/dit.py#L329">SGLang Omni</a>, 
  <a href="https://docs.sglang.io/diffusion/performance/cache/cache_dit.html">SGLang Diffusion</a>, 
  <a href="https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/cache_dit/">vLLM-Omni</a>, and 
  <a href="https://github.com/vladmandic/sdnext/blob/master/modules/cachedit.py">SD.Next</a>. Cache-DiT is also recommended for use with 
  <a href="https://huggingface.co/docs/diffusers/main/en/optimization/cache_dit">Diffusers</a>, 
  <a href="https://nunchaku.tech/docs/nunchaku/usage/cache.html#cache-dit">Nunchaku</a>, and 
  <a href="https://mindie-sd.readthedocs.io/en/latest/zh/features/supported_matrix.html">MindIE-SD</a>.</p>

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
