# Moore Threads MUSA Support

## Prerequisites

- A Moore Threads GPU with the MUSA driver and runtime installed.
- A PyTorch build with [torch_musa](https://github.com/MooreThreads/torch_musa) support.

## Install Cache-DiT for MUSA

The `musa` extra installs Cache-DiT's core dependencies and
[torchada](https://github.com/MooreThreads/torchada):

```bash
pip install -U "cache-dit[musa]"
```

## Import order

Import `torchada` before `torch` or `diffusers` so that its CUDA-to-MUSA mappings
are installed before those libraries capture CUDA symbols:

```python
import torchada
import torch
import diffusers
import cache_dit
```

Cache-DiT imports `torchada` when it resolves the MUSA platform. If your entry
point imports `torch` or `diffusers` before `cache_dit`, still import `torchada`
first.

## CUDA-like device paths

Cache-DiT routes ordinary device-family checks through `current_platform.is_cuda_alike()` and
`is_cuda_alike_device()`: CUDA and MUSA both take the CUDA-compatible device paths used by the
model pipelines, autocast gates, and layerwise offload copy streams. The optional
`cache_dit._C_ops` extension and backends that require NVIDIA CUDA APIs or CUDA-only kernels
(for example FlashInfer, FFPA, Sol-Attn, FlexAttention, and CUDA-only quantized kernels) remain
CUDA-only and are not enabled on MUSA.

FlexAttention is guarded explicitly rather than through the device-family helper. VSA-H3 on
FastH3 selects its portable gather kernel on MUSA and rejects an explicit `flex` request. HY-Nomas
selects SDPA for its transformer on MUSA and rejects an explicit `flex` backend; its PixelUMM
decoder disables the FlexAttention-only sliding-tile layout and falls back to full SDPA. AnyFlow-FAR
tensor parallelism, whose causal processor requires a FlexAttention block mask, is rejected on
MUSA.

Refer to the [Installation section](./INSTALL.md) and [Examples](../EXAMPLES.md) in
the user guide for more details.
