# Huawei Ascend NPU Support 

We are excited to announce that Cache-DiT now provides **native** support for <span style="color:#c77dff;">**Ascend NPU**</span>. Theoretically, **nearly all** models supported by Cache-DiT can run on Ascend NPU with most of Cache-DiT’s optimization technologies. Please refer to **[Ascend NPU Supported Matrix](../supported_matrix/ASCEND_NPU.md)** for more details.

## Features Support 

|Device|Hybrid Cache|Context Parallel|Tensor Parallel|Text Encoder Parallel|Auto Encoder(VAE) Parallel|
|:---|:---:|:---:|:---:|:---:|:---:|
|Atlas 800T A2|✅|✅|✅|✅|✅|
|Atlas 800I A2|✅|✅|✅|✅|✅|

## Attention backend

Cache-DiT supports multiple Attention backends for better performance. The supported attention backends for Ascend NPU list is as follows:

|backend|details|parallelism|attn_mask|
|:---|:---|:---|:---|    
|<span style="color:#c77dff;">native</span>| Native SDPA Attention in PyTorch|✅|✅|  
|<span style="color:#c77dff;">_native_npu</span>| Optimized Ascend NPU Attention|✅|✅|
|<span style="color:#c77dff;">_npu_fia</span>| NPU Attention for Ring Parallelism|✅|✅|

We strongly recommend using the <span style="color:#c77dff;">_native_npu</span> backend to achieve better performance.

## Environment Requirements

There are two installation methods:  

- **Using pip**: first prepare env manually or via CANN image, then install `cache-dit` using pip.  
- **Using docker**: use the [Ascend NPU community: vllm-ascend](https://quay.io/repository/ascend/vllm-ascend?tab=tags) pre-built docker image as the base image for **cache-dit** directly. (**Recommended**, no need for installing torch and torch_npu manually)

## Install NPU SDKs Manually

This section describes how to install NPU environment manually.

### Requirements

OS: Linux; Python: >= 3.10, < 3.12; A hardware with Ascend NPU. It's usually the Atlas 800 A2 series; Softwares:

| Software      | Supported version                | Note                                      |
|---------------|----------------------------------|-------------------------------------------|
| Ascend HDK    | Refer to [here](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/releasenote/releasenote_0000.html) | Required for CANN |
| CANN          | == 8.3.RC2                       | Required for cache-dit and torch-npu    |
| torch-npu     | == 2.8.0             | Required for cache-dit|
| torch         | == 2.8.0                          | Required for torch-npu and cache-dit        |
| NNAL          | == 8.3.RC2                       | Required for libatb.so, enables advanced tensor operations |


### Configure CANN environment. 

Before installation, you need to make sure firmware/driver and CANN are installed correctly, refer to [Ascend Environment Setup Guide](https://ascend.github.io/docs/sources/ascend/quick_install.html) for more details. To verify that the Ascend NPU firmware and driver were correctly installed, run:

```bash
npu-smi info
```

Please refer to [Ascend Environment Setup Guide](https://ascend.github.io/docs/sources/ascend/quick_install.html) for more details.

### Configure software environment.      

The easiest way to prepare your software environment is using CANN image directly. We recommend using the [Ascend NPU community: vllm-ascend](https://quay.io/repository/ascend/vllm-ascend?tab=tags) pre-built docker image as the base image of Ascend NPU for **cache-dit**. CANN image can be found in Ascend official community website: [here](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884). The CANN prebuilt image includes NNAL (Ascend Neural Network Acceleration Library) which provides libatb.so for advanced tensor operations. No additional installation is required when using the prebuilt image.

```bash
# Update DEVICE according to your device (/dev/davinci[0-7])
export DEVICE=/dev/davinci7
# Update the pre-built image
export IMAGE=quay.io/ascend/cann:|cann_image_tag|
docker run --rm \
    --name cache-dit-ascend \
    --shm-size=1g \
    --device $DEVICE \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /root/.cache:/root/.cache \
    -it $IMAGE bash
```

### Install PyTorch 

If install failed by using pip command, you can get <span style="color:#c77dff;">torch-2.8.0+cpu</span> whl file by [Link](https://download.pytorch.org/whl/torch/) and install manually.

```bash
# torch: aarch64
pip install torch==2.8.0
# torch: x86
pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

### Install torch_npu

Strongly recommend install <span style="color:#c77dff;">torch_npu</span> by acquire `torch_npu-2.8.0*.whl` file by [Link](https://gitcode.com/Ascend/pytorch/releases) and install manually. For more detail about Ascend Pytorch Adapter installation, please refer [https://gitcode.com/Ascend/pytorch](https://gitcode.com/Ascend/pytorch)

### Install Extra Dependences

```bash
pip install --no-deps torchvision==0.16.0 
pip install einops sentencepiece accelerate
```

## Use prebuilt Docker Image

We recommend using the prebuilt image from the [Ascend NPU community: vllm-ascend](https://quay.io/repository/ascend/vllm-ascend?tab=tags) as the base image of Ascend NPU for **cache-dit**. You can just pull the **prebuilt image** from the image [repository](https://quay.io/repository/ascend/vllm-ascend?tab=tags) and run it with bash. For example:

```bash
# Download pre-built image for Ascend NPU
docker pull quay.io/ascend/vllm-ascend:v0.13.0rc1

# Use the pre-built image for cache-dit
docker run \
    --name cache-dit-ascend \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    --net=host \
    --shm-size=80g \
    --privileged=true \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /data:/data \
    -itd quay.io/ascend/vllm-ascend:v0.13.0rc1 bash
```

## Ascend Environment variables
```bash
# Make sure CANN_path is set to your CANN installation path
# e.g., export CANN_path=/usr/local/Ascend
source $CANN_path/ascend-toolkit/set_env.sh
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# Set NPU devices by ASCEND_RT_VISIBLE_DEVICES env
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

Once it is done, you can start to set up `cache-dit`.

## Install Cache-DiT Library

You can install the stable release of <span style="color:#c77dff;">cache-dit</span> from PyPI:

```bash
pip install -U cache-dit
```
Or you can install the latest develop version from GitHub:

```bash
pip install git+https://github.com/vipshop/cache-dit.git
```
Please also install the latest main branch of diffusers for context parallelism:  
```bash
pip install git+https://github.com/huggingface/diffusers.git # or >= 0.36.0
```

## Exmaples and Benchmark

After the environment configuration is complete, users can refer to the **[Quick Examples](../EXAMPLES.md)**, **[Ascend NPU Benchmark](../benchmark/ASCEND_NPU.md)** and **[Ascend NPU Supported Matrix](../supported_matrix/ASCEND_NPU.md)** for more details.

```bash
pip install opencv-python-headless einops imageio-ffmpeg ftfy 
pip install git+https://github.com/huggingface/diffusers.git # latest or >= 0.36.0
pip install git+https://github.com/vipshop/cache-dit.git # latest
```

### Single NPU Inference

The easiest way to enable hybrid cache acceleration for DiTs with cache-dit is to start with single NPU inference. For examples:  

```bash
# use default model path, e.g, "black-forest-labs/FLUX.1-dev"
python3 -m cache_dit.generate flux --attn-config type=_native_npu
python3 -m cache_dit.generate qwen_image --attn-config type=_native_npu
python3 -m cache_dit.generate flux --cache-config 'type=DBCache' --attn-config type=_native_npu
python3 -m cache_dit.generate qwen_image --cache-config 'type=DBCache' --attn-config type=_native_npu
```

#### Qwen-Image 2.1 on one NPU

Text-to-image and single-reference image editing were verified with BF16 weights on one
Ascend 950DT using Diffusers 0.42.0, Transformers 5.19.0, PyTorch 2.10.0, and
torch_npu 2.10.0.post7. The verified inputs used 1024×1024, 40 steps and seed 1729.
Use the complete [Qwen-Image-2.1 checkpoint](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/790c92633540aa0cb11d9abf19eb46d861714758)
and select one visible NPU for the process. The commands below use selector `0` as an example.
They use the pipeline's default attention path.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
MODEL_DIR=/path/to/Qwen-Image-2.1
python3 -m cache_dit.generate qwen_image_21 --model-path "$MODEL_DIR" \
  --sampling-config 'height=1024,width=1024,steps=40,seed=1729' \
  --warmup 0 --save-path qwen-image-2.1-t2i.png
```

For offline editing, place the [example reference image](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/assets/turbo-boat-input.png)
in the `assets` subdirectory created below. The editing command uses the same base checkpoint.
With `use_kv_cache=true`, the first denoising step stores text and reference-image keys and
values for subsequent steps. The `false` run bypasses prefix KV reuse.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
MODEL_DIR=/path/to/Qwen-Image-2.1
REFERENCE_DIR=/path/to/reference-directory
mkdir -p "$REFERENCE_DIR/assets"
# Copy turbo-boat-input.png to "$REFERENCE_DIR/assets/" before running the loop.
export QWEN_IMAGE_21_TURBO_DIR="$REFERENCE_DIR"

for kv in true false; do
  python3 -m cache_dit.generate qwen_image_21_edit --model-path "$MODEL_DIR" \
    --image-path "$REFERENCE_DIR/assets/turbo-boat-input.png" \
    --sampling-config "height=1024,width=1024,steps=40,seed=1729,use_kv_cache=$kv" \
    --warmup 0 --save-path "qwen-image-2.1-edit-kv-$kv.png"
done
```

### Distributed Inference 

cache-dit is designed to work Context Parallelism, Tensor Parallelism. For examples:

For single-node generation, select the cards with `ASCEND_RT_VISIBLE_DEVICES`. The number of
visible NPUs must equal the product of `ulysses × ring × tp`. On Ascend, `--launcher auto` (the
default) and `--launcher local` start one local process per visible NPU. Each worker inherits the
same visibility and selects its logical NPU by rank.

```bash
ASCEND_RT_VISIBLE_DEVICES=3,5 python3 -m cache_dit.generate flux \
  --parallel-config 'ulysses=2' --attn-config type=native --launcher local
```

If the container remaps two mounted NPUs to device IDs 0 and 1, set `ASCEND_RT_VISIBLE_DEVICES=0,1` inside the container.

Use the `native` attention backend for Ulysses on Ascend. The `_native_npu` context-parallel path
currently lacks the attention callback that Ulysses requires.

The multi-device `--launcher ray` mode is CUDA-only. The separate `--ray-device npu` option
selects the [single-worker Ray path](SERVING.md#serve-on-one-ascend-npu). You can still start ranks
with `torchrun`; in that case the built-in launcher is skipped.

```bash
torchrun --nproc_per_node=4 -m cache_dit.generate flux --parallel-config 'ulysses=4' --attn-config type=native
torchrun --nproc_per_node=4 -m cache_dit.generate zimage --parallel-config 'ulysses=4' --attn-config type=native
torchrun --nproc_per_node=4 -m cache_dit.generate qwen_image --parallel-config 'ulysses=4' --attn-config type=native
torchrun --nproc_per_node=4 -m cache_dit.generate flux --parallel-config 'ulysses=4' --cache-config 'type=DBCache' --attn-config type=native
torchrun --nproc_per_node=4 -m cache_dit.generate zimage --parallel-config 'ulysses=4' --cache-config 'type=DBCache' --attn-config type=native
torchrun --nproc_per_node=4 -m cache_dit.generate qwen_image --parallel-config 'ulysses=4' --cache-config 'type=DBCache' --attn-config type=native
```
