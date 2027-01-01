# Use Yaml Config File

Cache-DiT supports two YAML schemas. The canonical <span style="color:#c77dff;">`--launch-config`</span> schema
is shared by `cache_dit.generate` and `cache_dit.serve`; the legacy `*_config:` sections documented below
remain the input format of the Python <span style="color:#c77dff;">`cache_dit.load_configs()`</span> API.
The complete command/option reference is [CLI.md](CLI.md).

## Launch configuration for generate and serve

Use `examples/configs/launch_flux.yaml` as the starting point:

```yaml
parallel:
  ulysses: 4
quant_communicate:
  bits: 6
cache:
  type: DBCache
  rdt: 0.15
calibrator:
  type: taylorseer
  order: 1
quantize:
  quant_type: float8_per_row
attn:
  type: ffpa
  bits: 8
compile:
  components: [transformer, vae]
sampling:
  height: 1024
  width: 1024
  steps: 28
  seed: 0
```

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 -m cache_dit.generate flux \
  --launch-config examples/configs/launch_flux.yaml
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 -m cache_dit.serve flux \
  --launch-config examples/configs/launch_flux.yaml --port 8000
```

The valid top-level sections are `parallel`, `quant_communicate`, `cache`, `calibrator`, `quantize`,
`svdq`, `attn`, `compile`, `sampling`, `offload`, and `extra`. Legacy keys such as `cache_config` or
`parallelism_config` are rejected with a migration hint. An explicit CLI family replaces that whole
YAML section; when no CLI compile family is given, the YAML `compile.components` are used unchanged.

The same file is available to Python callers:

```python
import cache_dit

launch = cache_dit.load_launch_config("examples/configs/launch_flux.yaml")
pipe = cache_dit.enable_cache(pipe, **launch.cache_kwargs())
print(launch.compile, launch.sampling, launch.offload, launch.extra)
```

`LaunchConfig` preserves every validated section. `cache_kwargs()` returns only the core objects
accepted by `enable_cache()` (`cache_config`, `calibrator_config`, `parallelism_config`,
`attention_backend`, and transformer `quantize_config`). Component compile, sampling, offload, VAE
extras, and the independent text-encoder quantization remain readable from the corresponding
attributes and must be applied by the caller.

The sections below document the legacy `load_configs()` schema used by the Python API; these YAML
files cannot be passed to `--launch-config`.

## Single GPU inference  

Define a cache only config yaml `cache.yaml` file that contains:

- <span style="color:#c77dff;">DBCache + TaylorSeer</span>

```yaml
cache_config:
  # Optional: per-block scheduling on the stock loop (no v1 lowering pass).
  # Omit for v1 with registered/manual adapters; auto=True defaults to v2.
  mode: v2
  max_warmup_steps: 8 
  warmup_interval: 2  
  max_cached_steps: -1
  max_continuous_cached_steps: 2  
  Fn_compute_blocks: 1
  Bn_compute_blocks: 0
  residual_diff_threshold: 0.12
  enable_taylorseer: true
  taylorseer_order: 1
```
Then, apply the acceleration config from yaml.

```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("cache.yaml"))
```

- <span style="color:#c77dff;">DBCache + TaylorSeer + SCM (Step Computation Mask)</span>

```yaml
cache_config:
  max_warmup_steps: 8 
  warmup_interval: 2  
  max_cached_steps: -1
  max_continuous_cached_steps: 2  
  Fn_compute_blocks: 1
  Bn_compute_blocks: 0
  residual_diff_threshold: 0.12
  enable_taylorseer: true
  taylorseer_order: 1
  # Must set the num_inference_steps for SCM. The SCM will automatically 
  # generate the steps computation mask based on the num_inference_steps.
  num_inference_steps: 28 
  steps_computation_mask: fast
```

`steps_computation_mask` also accepts the dedicated policy field
`steps_computation_mask_policy` with the same values (`slow`/`medium`/`fast`/`ultra` or
`s`/`m`/`f`/`u`), for example `steps_computation_mask_policy: fast`; the generated mask and config
string match the `steps_computation_mask` shorthand and the CLI `mask_policy` key.

- <span style="color:#c77dff;">DBCache + TaylorSeer + SCM (Step Computation Mask) + Cache CFG</span>

```yaml
cache_config:
  max_warmup_steps: 8 
  warmup_interval: 2  
  max_cached_steps: -1
  max_continuous_cached_steps: 2  
  Fn_compute_blocks: 1
  Bn_compute_blocks: 0
  residual_diff_threshold: 0.12
  enable_taylorseer: true
  taylorseer_order: 1
  num_inference_steps: 28
  steps_computation_mask: fast
  enable_sperate_cfg: true # e.g, Qwen-Image, Wan, Chroma, Ovis-Image, etc.
```

## Distributed inference  

- <span style="color:#c77dff;">1D Parallelism</span>

Define a parallelism only config yaml `parallel.yaml` file that contains:

```yaml
parallelism_config:
  ulysses_size: auto
  attention_backend: native
```
Then, apply the distributed inference acceleration config from yaml. `ulysses_size: auto` means that cache-dit will auto detect the `world_size` as the ulysses_size. Otherwise, you should manually set it as specific int number, e.g, 4.
```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("parallel.yaml"))
```

- <span style="color:#c77dff;">2D Parallelism</span>

You can also define a 2D parallelism config yaml `parallel_2d.yaml` file that contains:

```yaml
parallelism_config:
  ulysses_size: auto
  tp_size: 2
  attention_backend: native
```
Then, apply the 2D parallelism config from yaml. Here `tp_size: 2` means using tensor parallelism with size 2. The `ulysses_size: auto` means that cache-dit will auto detect the `world_size // tp_size` as the ulysses_size.
```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("parallel_2d.yaml"))
```

- <span style="color:#c77dff;">3D Parallelism</span>

You can also define a 3D parallelism config yaml `parallel_3d.yaml` file that contains:

```yaml
parallelism_config:
  ulysses_size: 2
  ring_size: 2
  tp_size: 2
  attention_backend: native
```
Then, apply the 3D parallelism config from yaml. Here `ulysses_size: 2`, `ring_size: 2`, `tp_size: 2` means using ulysses parallelism with size 2, ring parallelism with size 2 and tensor parallelism with size 2.
```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("parallel_3d.yaml"))
```

- <span style="color:#c77dff;">Ulysses Anything Attention</span>

To enable Ulysses Anything Attention, you can define a parallelism config yaml `parallel_uaa.yaml` file that contains:

```yaml
parallelism_config:
  ulysses_size: auto
  attention_backend: native
  ulysses_anything: true
```
Then, apply the config from yaml. Here `ulysses_anything: true` means enabling Ulysses Anything Attention.
```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("parallel_uaa.yaml"))
```

- <span style="color:#c77dff;">Ulysses FP8 Communication</span>

For device that don't have NVLink support, you can enable Ulysses FP8 Communication to further reduce the communication overhead. You can define a parallelism config yaml `parallel_fp8.yaml` file that contains:

```yaml
parallelism_config:
  ulysses_size: auto
  attention_backend: native
  quant_communicate_kwargs:
    bits: 8
    quant_type: per_token
```

- <span style="color:#c77dff;">Async Ulysses CP</span>

You can also enable async ulysses CP to overlap the communication and computation. Define a parallelism config yaml `parallel_async.yaml` file that contains:

```yaml
parallelism_config:
  ulysses_size: auto
  attention_backend: native
  # Now, only support for FLUX.1, FLUX.2, Qwen-Image, Ovis-Image, 
  # Z-Image and LongCat-Image. More models will be added in the future.
  ulysses_async: true 
```
Then, apply the config from yaml. Here `ulysses_async: true` means enabling async ulysses CP.

- <span style="color:#c77dff;">TE-P and VAE-P</span>

You can also specify the extra parallel modules in the yaml config. For example, define a parallelism config yaml `parallel_extra.yaml` file that contains:

```yaml
parallelism_config:
  ulysses_size: auto
  attention_backend: native
  extra_parallel_modules: ["text_encoder", "vae"]
```

## Hybrid Cache and Parallelism

Define a hybrid cache and parallel acceleration config yaml `hybrid.yaml` file that contains:

```yaml
cache_config:
  max_warmup_steps: 8 
  warmup_interval: 2  
  max_cached_steps: -1
  max_continuous_cached_steps: 2  
  Fn_compute_blocks: 1
  Bn_compute_blocks: 0
  residual_diff_threshold: 0.12
  enable_taylorseer: true
  taylorseer_order: 1
parallelism_config:
  ulysses_size: auto
  attention_backend: native
  extra_parallel_modules: ["text_encoder", "vae"]
```
Then, apply the hybrid cache and parallel acceleration config from yaml. 
```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("hybrid.yaml"))
```

## Attention Backend

In some cases, users may want to only specify the attention backend without any other optimization configs. In this case, you can define a yaml file `attention.yaml` that only contains:

```yaml
attention_backend: "flash" # _flash_3 for Hopper
```
Then, apply the attention backend config from yaml. 
```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("attention.yaml"))
```

## Quantization

You can also specify the quantization config in the yaml file. For example, define a yaml file `quantize.yaml` that contains:

- <span style="color:#c77dff;">quantize transformer</span>

```yaml
quantize_config: # quantization configuration for transformer modules
  # float8_per_row, float8_per_tensor, float8_per_block, float8_weight_only, int8_per_row, int8_per_tensor, int8_weight_only, int4_weight_only, etc.
  quant_type: "float8_per_row" 
  # layers to exclude from quantization (transformer). layers that contains any of the 
  # keywords in the exclude_layers list will be excluded from quantization. This is useful 
  # for some sensitive layers that are not robust to quantization, e.g., embedding layers.
  exclude_layers:
    - "embedder"
    - "embed"
  verbose: false # whether to print verbose logs during quantization
```
Then, apply the quantization config from yaml. 
```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("quantize.yaml"))
```

`quantize_config` keys must be `QuantizeConfig` field names. Unknown keys (including typos such as
`precision_plans` or `exclude_layer`) raise a `ValueError` during `load_configs` instead of being
silently ignored. A single field whose YAML value is `null` falls back to the `QuantizeConfig`
default for that field; when the whole `quantize_config` section is `null` or missing,
`load_quantize_config` / `load_configs` return `quantize_config=None` (quantization stays
disabled).

`precision_plan` accepts either a mapping or a string written as `pattern1:type1+pattern2:type2`
(use `+` between pairs, not `,`), and `auto_precision` accepts either a mapping or a string written
as `key=value` options joined with `+` (YAML accepts the `fixed_role` and `replay` policies; other
policies require the Python API). Both string forms are parsed with the same casters as
`--quantize-config`. If `auto_precision` (as a string or a mapping) uses a relative `plan_path`
such as `./plan.json`, `load_configs` stores it unchanged and replay reads it relative to the
current working directory of the process, not the YAML file's directory; prefer an absolute path or
ensure the process cwd is the intended base directory.

```yaml
quantize_config:
  quant_type: "float8_per_row"
  precision_plan: "attn.to_q:float8_per_block+attn.to_v:float8_per_row"
```

```yaml
quantize_config:
  quant_type: "nvfp4"
  backend: "cache_dit"
  auto_precision: "policy=fixed_role+high_quant_type=float8_per_row+budget_ratio=0.2"
```

Please also enable torch.compile for better performance if you are using quantization.
```python
cache_dit.set_compile_configs()
pipe.transformer = torch.compile(pipe.transformer)
```  

For <span style="color:#c77dff;">SVDQuant W4A4 DQ</span> workflow, you can define a yaml file `quantize_svdq.yaml` that contains:

```yaml
# Please install Cache-DiT with the CUDA extensions (Experimental) before using the 
# SVDQuant quantization config. Installation instructions:
# `pip install -U cache-dit --extra-index-url https://vipshop.github.io/cache-dit/whl/cu13/` or `CACHE_DIT_BUILD_CUDA=1 pip install -e ".[quantization]"`
quantize_config: 
  quant_type: "svdq_int4_r128_dq" # or "svdq_nvfp4_r128_dq" for blackwell (sm120, sm121, etc.)
  svdq_kwargs:
    smooth_strategy: "few_shot"
    few_shot_steps: 2
    few_shot_auto_compile: true
    # Device used for SVD decomposition and W4A4 packing math.
    # - "cuda": force CUDA-side SVD + packing, even when float weights are on CPU.
    # - "cpu":  force CPU-side SVD + packing (slow, for low-memory GPUs).
    # - "auto": follow the module's current device (may resolve to CPU if the
    #   pipeline has not been moved to CUDA yet, e.g. when loaded via config).
    #
    # IMPORTANT: `few_shot_auto_compile: true` REQUIRES `quantize_device: "cuda"`.
    # Using "auto" or "cpu" together with `few_shot_auto_compile` is currently
    # NOT supported: when SVD runs on CPU the newly materialised W4A4 weights
    # stay on CPU, and while cache-dit attempts to move them to CUDA before
    # compiling, the forward-pass inputs may still be on CPU, causing the SVDQ
    # W4A4 CUDA kernel to assert.  If you need CPU-side SVD for low-memory
    # scenarios, set `few_shot_auto_compile: false`, then compile manually after
    # moving the pipeline to CUDA.
    quantize_device: "cuda"
  exclude_layers:  
    - "embedder"
    - "embed"
  verbose: false
```

- <span style="color:#c77dff;">fine-grained quantization</span>

You can also specify the quantization config (via `components_to_quantize`) for different components in the yaml file `quantize_extra.yaml` that contains:

```yaml
quantize_config: 
  components_to_quantize:
    transformer:
      quant_type: "float8_per_row"
      exclude_layers:  
        - "embedder"
        - "embed"
    # e.g, specified case for FLUX.1 w/ T5EncoderModel. Please note that we should 
    # use 'text_encoder' instead of 'text_encoder_2' in most cases, and 'text_encoder_2' 
    # is only used when there are two text encoders in the pipeline and we only want 
    # to quantize the second one.
    text_encoder_2:
      quant_type: "float8_weight_only"
      exclude_layers:  
        - "shared" 
        - "embed_tokens"
  verbose: false
```

## Combined Configs: Cache + Parallelism + Quantization

You can also combine all the above configs together in a single yaml file `combined.yaml` that contains:

```yaml
cache_config:
  max_warmup_steps: 8 
  warmup_interval: 2  
  max_cached_steps: -1
  max_continuous_cached_steps: 2  
  Fn_compute_blocks: 1
  Bn_compute_blocks: 0
  residual_diff_threshold: 0.12
  enable_taylorseer: true
  taylorseer_order: 1
parallelism_config:
  ulysses_size: auto
  attention_backend: native
  extra_parallel_modules: ["text_encoder", "vae"]
quantize_config: 
  quant_type: "float8_per_row" 
  exclude_layers: 
    - "embedder"
    - "embed"
  verbose: false 
```
Then, apply the combined cache, parallelism and quantization config from yaml. 
```python
>>> import cache_dit
>>> cache_dit.enable_cache(pipe, **cache_dit.load_configs("combined.yaml"))
```
Please also enable torch.compile for better performance if you are using quantization.
```python
pipe.transformer = torch.compile(pipe.transformer)
```

## Quick Examples 

```bash
pip install torch==2.11.0 torchvision torchaudio triton \
  transformers diffusers accelerate torchao opencv-python-headless \
  einops imageio-ffmpeg ftfy numpy
pip install -U cache-dit # stable release from PyPI.
git clone https://github.com/vipshop/cache-dit.git 
cd cache-dit

# Canonical launch YAML shared by generate and serve.
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 -m cache_dit.generate flux \
  --launch-config examples/configs/launch_flux.yaml
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 -m cache_dit.generate flux \
  --launch-config examples/configs/launch_flux.yaml \
  --sampling-config 'steps=4,height=256,width=256'

# Legacy preset YAMLs are Python API inputs, not CLI launch configs.
python3 -c 'import cache_dit; print(cache_dit.load_configs("examples/configs/cache.yaml"))'
```
