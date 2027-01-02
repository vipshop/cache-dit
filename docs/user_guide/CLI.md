# Cache-DiT CLI Reference

Cache-DiT exposes three command-line entry points:

| Command | Console script | Purpose |
|---|---|---|
| `python3 -m cache_dit.generate` | `cache-dit-generate` | Run one registered model or model path for generation and benchmarking |
| `python3 -m cache_dit.serve` | `cache-dit-serve` | Start the local OpenAI-compatible image/video server |
| `python3 -m cache_dit.convert` | `cache-dit-convert` | Convert a floating-point pipeline to a self-contained TorchAO, native FP8/NVFP4, or SVDQ DQ checkpoint |

`generate` and `serve` share the same model selector and acceleration flags. `serve` adds HTTP
listener/transport options, and `convert` is an independent offline conversion tool.

## Shared argument grammar

- Flags ending in `--xxx-config` take one comma-separated `k=v` list. Quote the whole
  value in a shell.
- Every `--xxx-config` flag also accepts the legacy `--xxx-params` spelling. It is kept only as an
  internal compatibility alias; prefer `--xxx-config` in scripts and documentation.
- The first bare item is family-specific: a cache/calibrator/attention `type`, the transformer
  quantization type, a compile component, or an offload mode.
- Unknown keys inside an optimization family are rejected. Unknown scalar keys inside sampling are
  forwarded to the pipeline as input kwargs.
- The canonical launch YAML is shared by `generate` and `serve` and is loaded with
  `--launch-config FILE`. An explicit CLI family replaces that whole YAML section.
- `prompt`, model paths, media paths, and server request payloads are not sampling settings. They stay
  in their dedicated flags or HTTP fields.

### Config families at a glance

| Family | Concrete example |
|---|---|
| Sampling | `--sampling-config 'height=1024,width=1024,steps=28,seed=0'` |
| Compile | `--compile-config 'transformer,vae'` |
| Cache | `--cache-config 'DBCache,rdt=0.12'` |
| Automatic adaptation | `--cache-config 'DBCache,rdt=0.12,auto=True'` |
| Calibrator | `--calibrator-config 'taylorseer,order=1'` |
| Quantization | `--quantize-config 'float8_per_row,text:float8_wo'` |
| SVDQuant | `--quantize-config 'svdq_nvfp4_r32_dq' --svdq-config 'smooth_strategy=few_shot' --offload-config 'svdq'` |
| Attention | `--attn-config 'ffpa,bits=8'` |
| Parallelism | `--parallel-config 'ulysses=2,tp=2,text=true'` |
| Communication quantization | `--quant-communicate-config 'bits=6'` |
| Offload | `--offload-config 'layerwise,async_transfer=true,transfer_buckets=4'` |
| Extra | `--extra-config 'vae_tiling=true'` |
| Launch YAML | `--launch-config 'examples/configs/launch_flux.yaml'` |

## `cache_dit.generate`

```bash
python3 -m cache_dit.generate [task] [model] [options]
cache-dit-generate [task] [model] [options]
```

### Model and task selection

| Option | Meaning | Values (default) |
|---|---|---|
| `task` (positional) | `list`, a registered model name, or a model path / repo id | `list`, model name, or path; default `generate` |
| `model` (positional) | Second positional for the `generate <model>` form | Registered model name; default None |
| `--task` | Force the task when one checkpoint has several models | `T2V`, `T2VA`, `I2V`, `T2I`, `IE2I`, `FLF2V`, `VACE`, `FL2VA`, `REF2VA`, `T2A`, `ANIMATE`, `S2V`; default None (auto) |
| `--model-path` | Override the model path | Path or repo id; default None |
| `--transformer-path` | Override the transformer checkpoint | Path; default None |
| `--controlnet-path` | Override ControlNet weights | Path; default None |
| `--lora-path` | Override LoRA weights for models with a preset adapter; the `flux` model (`flux`, not `flux_nunchaku`) also attaches this adapter directly | Path; default None |
| `--model-summary`, `--msummary` | Log the model configuration before running; `--example-summary` / `--esummary` are deprecated aliases | Flag; default False |

`list` prints every registered model. An exact registered name wins; otherwise the selector is
matched as a model path against registered default models. For a quantized pipeline directory, the
`source_model` recorded in `quant_manifest.json` selects the registered model even if the directory
has been renamed.

### Input and media paths

| Option | Meaning | Values (default) |
|---|---|---|
| `--prompt` | Override the prompt | Text; default model prompt |
| `--prompt-enhancer` | Local prompt-enhancer repository for models that own that step | Path; default None |
| `--image-path` | Input image for I2V, editing, or VACE workflows | Path; default None |
| `--mask-image-path` | Inpainting mask | Path; default None |
| `--last-image-path` | Last frame for first/last-frame conditioning | Path; default None |
| `--driving-video-path` | Driving video for character animation | Path; default None |
| `--driving-video-fps` | Resample rate of the driving video | Float; default None |
| `--audio-path` | Driving waveform for speech-to-video | Path; default None |
| `--reference-image-path ...` | One or more image references, consumed in image → video → audio order | One or more paths; default None |
| `--reference-video-path ...` | One or more video references | One or more paths; default None |
| `--reference-audio-path ...` | One or more audio references | One or more paths; default None |

### Sampling

`--sampling-config` accepts:

| Key | Meaning | Values (default) |
|---|---|---|
| `height`, `width` (`H`, `W`) | Output geometry | Integer pixels; default None (model decides) |
| `input_height`, `input_width` | Input geometry for editing/video workflows | Integer pixels; default None |
| `num_inference_steps` (`steps`) | Denoising steps | Integer; default None (model scheduler decides) |
| `num_frames` (`frames`) | Video frame count | Integer; default None |
| `seed` | Sampling seed | Integer; default None |
| `saved_fps` (`fps`) | Export FPS | Float; default 8 |
| `negative_prompt` | Negative prompt | Text; default None |
| `skip_negative_prompt` | Drop the model's negative prompt | Boolean; default False |
| `generator_device` | Device for `torch.Generator`; CPU sampling is not reproducible across torch versions | `cpu`, `cuda`; default None (model device) |
| Other scalar keys | Pipeline-specific input kwargs | Any scalar/list; default none, e.g. `guidance_scale`, `audio_duration_s` |

```bash
--sampling-config 'H=768,W=1024,steps=28,frames=124,fps=24,seed=42,guidance_scale=3.5'
```

### Warmup, output, and diagnostics

| Option | Meaning | Values (default) |
|---|---|---|
| `--warmup` | Warmup runs before timing | Integer; default 1 |
| `--warmup-num-inference-steps`, `--warmup-steps` | Steps used only during warmup | Integer; default None (same as sampling) |
| `--warmup-seed` | Seed used only during warmup | Integer; default None |
| `--warmup-prompt` | Prompt used only during warmup | Text; default None |
| `--repeat` | Timed repeats | Integer; default 1 |
| `--save-path` | Output image/video path | Path; default None |
| `--explain-quant-plan` | Write a read-only audit report of the native `precision_plan` selection to `quant_plan_report.json` next to `--save-path` (or `./quant_plan_report.json`) before quantizing, then continue the normal run; requires `--quantize-config` with native `cache_dit` FP8/NVFP4 quantization | Flag; default False |
| `--cache-summary`, `--summary` | Log cache statistics | Flag; default False |
| `--track-memory`, `--mem` | Report peak GPU memory | Flag; default False |
| `--profile` | Enable `torch.profiler` | Flag; default False |
| `--profile-name` | Profiling session name | Text; default None |
| `--profile-dir` | Profiling output directory | Path; default None |
| `--profile-activities` | Profiler activities | One or more of `CPU`, `GPU`, `MEM`; default `CPU GPU` |
| `--profile-with-stack` | Record stacks | Boolean; default True |
| `--profile-record-shapes` | Record tensor shapes | Boolean; default True |
| `--disable-fuse-lora` | Skip `fuse_lora` even when LoRA weights are supplied; online quantization then quantizes only each PEFT `base_layer` and keeps `lora_A`/`lora_B` in their original precision (not supported with tensor parallelism) | Flag; default False |

### Cache and calibrator

`--cache-config` selects `DBCache` (default), `SeaCache`, or `SoftCache`.

```bash
--cache-config 'DBCache,rdt=0.12'
```

CLI defaults differ from the Python defaults in two places: `Fn` defaults to `1` on the CLI (`DBCacheConfig` defaults to `Fn_compute_blocks=8`), and `ws` defaults to `8` (`DBCacheConfig` also defaults to `max_warmup_steps=8`, while auto probes commonly pair `ws=1`–`4` with a smaller `Fn`). Under `--cache-config 'auto=true,mode=v2'` (or `auto=true` with default mode v2), `Fn=1` fits almost all discovered stacks; when you explicitly pass a larger `Fn` (for example `Fn=8`), auto v2 skips stacks whose `Fn + Bn >= N` with a warning and caches the remaining stacks, and raises `ValueError` if no stack fits the budget. Auto never changes `Fn`/`Bn` for you.

For Wan2.2 (`wan2.2_t2v` and other Wan2.2 selectors), the built-in high/low-noise `ws`/`mc` presets (`ws=4, mc=8` for high-noise and `ws=2, mc=20` for low-noise) now respect explicitly passed `ws`/`mc`: passing `ws` or `mc` in `--cache-config` keeps your explicit value on both denoisers and only fills the unpassed field from the preset; passing both `ws` and `mc` disables the preset override entirely. The Ray CLI path (`_maybe_apply_ray_optimization`, used with `--parallel-type` / Ray parallel configs) forwards parsed `mode` (`--cache-mode` / `cache_mode`), `auto`, `probe_fake`, `stacks_policy`, `min_stack_blocks`, `include_blocks_names` and `exclude_blocks_names` from CLI arguments into `enable_cache(..., parallelism_config=ParallelismConfig(use_ray=True, ...))`, which applies them on the Ray workers.

| Key | Meaning | Values (default) |
|---|---|---|
| `Fn` / `Fn_compute_blocks` | First N blocks always computed | Integer; default 1 |
| `Bn` / `Bn_compute_blocks` | Last N blocks always computed | Integer; default 0 |
| `mode` | Cache implementation | `v1` / `stacks` (default without auto), `v2` / `block` (per-block; default with `auto=true`) |
| `rdt` / `residual_diff_threshold` | Cache reuse threshold | Float; default 0.12 |
| `ws` / `max_warmup_steps` | Steps always computed at the start | Integer; default 8 |
| `wi` / `warmup_interval` | Warmup interval | Integer; default 1 |
| `mc` / `max_cached_steps` | Maximum cached steps; -1 is unlimited | Integer; default -1 |
| `mcc` / `max_continuous_cached_steps` | Maximum consecutive cached steps | Integer; default 3 |
| `scm` / `mask_policy` | Steps-mask policy | `slow`, `medium`, `fast`, `ultra` (short aliases `s`, `m`, `f`, `u`); default None |
| `steps_mask` | Enable the steps computation mask | Boolean; default False |
| `seacache` | Enable the SeaCache probe | Boolean; default False |
| `seacache_mode` | SeaCache mode | `flow`, `vp`; default `flow` |
| `seacache_feature_shape` | SEA feature geometry | `HxW` for images, `FxHxW` for video; default None |
| `seacache_power_exp` | SEA probe exponent | Float; default 2 |
| `softcache` | Enable SoftCache | Boolean; default False |
| `softcache_tau` | SoftCache threshold | Float; default 0.5 |
| `softcache_jf_max` | SoftCache JF cap | Integer; default 8 |
| `auto` | Probe the transformer instead of using a registered adapter | Boolean; default False |
| `probe_fake` | Probe with fake tensors; set false for forwards that read tensor values (Qwen-Image 2.1, offload hooks, AdaLN plan caching and models containing quantized linear layers switch to real tensors automatically) | Boolean; default True |
| `stacks_policy` | Which discovered stacks to cache | `longest` / `all`; default `all` |
| `min_stack_blocks` | Skip stacks shorter than this in a multi-stack transformer | Integer; default 4 (0 disables) |
| `include_blocks_names` | Cache only these dotted stack paths; separate multiple names with `+` | String list; default None |
| `exclude_blocks_names` | Leave these dotted stack paths uncached; separate multiple names with `+` | String list; default None |

Use `--cache-config 'DBCache,mode=v2,rdt=0.12'` for per-block scheduling on the stock model loop.
V2 does not apply a v1 lowering pass, and `mode=block` aliases v2. Non-auto cache remains v1 by
default; `auto=true` defaults to v2, and `mode=v1` explicitly opts auto into the legacy behavior.
Special control/KV-writing/STG passes compute fully by contract, so check cache-hit and
forced-compute counters instead of assuming every request is accelerated. See
[Per-block cache v2](./CACHE_API_V2.md) for model-family semantics and limits.

`scm` / `mask_policy` expands to a steps mask of length `steps`; every schedule with 1 or more
steps is supported: `1`-`3` steps compute every step, `4`/`6` steps keep their distilled-model
constants, and `5`/`7` steps cache only the single middle step (`[1, 1, 0, 1, 1]` and
`[1, 1, 0, 1, 1, 1, 1]`), so the first and last steps always compute. The same policy is available
from Python and YAML as `DBCacheConfig(steps_computation_mask_policy=...)`; on the CLI the key name
is still `mask_policy` (or its short alias `scm`), not `steps_computation_mask_policy`.
Changing the policy or `num_inference_steps` on a config whose mask was derived from the policy
regenerates the mask, including on the framework's own `enable_cache` / `refresh_context` /
`ParamsModifier` paths; an explicitly passed `steps_computation_mask` always wins. Derivation is
tracked by an internal non-field marker, so a caller that rebuilds the config itself with
`dataclasses.replace()` outside the framework loses the marker and its mask is then treated as
explicit.

#### Automatic adaptation

`auto=true` makes cache-dit adapt the model itself: the first inference probes the transformer,
discovers every block stack and infers the forward pattern, so no `BlockAdapter` has to be written.
It bypasses the adapter registry, which is the point -- use it for a model cache-dit has no
registered adapter for.

```bash
python3 -m cache_dit.generate /path/to/model --task T2I \
  --cache-config 'DBCache,rdt=0.12,auto=True' \
  --sampling-config 'height=1024,width=1024,steps=28,seed=0'
```

Nothing is probed at startup: the first inference runs the pipeline up to the transformer's first forward, captures its inputs and aborts, then the real inference runs the whole pipeline again. The denoising loop executes once, but text encoding and latent preparation run twice. The probe runs under `torch.random.fork_rng` and restores any `torch.Generator` the caller passed, so the duplicated sampling does not shift the caller's random stream. Transformer compilation is deferred until the probe has found the repeated blocks.

Two knobs matter for real models:

- `probe_fake=false` runs the probe with real tensors. Use this for value-dependent forwards that fake tensors cannot represent (for example, Qwen-Image-2.1 derives `repeat_interleave` lengths from `img_mask`; its registered adapter declares this, so auto probes use real tensors without the flag). The validated 8-GPU MiniMax-H3 recipe below also passes a real probe explicitly; weights on the meta device (layerwise offload), diffusers CPU offload hooks and AdaLN plan caching force one automatically, while placement-only `device_map` hooks stay on the fake path.
- `stacks_policy=all` (default) caches every discovered stack above the size guard, so FLUX.1 caches both its double and single stacks. `min_stack_blocks=4` skips short stacks in a multi-stack transformer (MiniMax-H3's 2-block `token_refiner`, Lumina2's refiner stacks) while retaining FLUX.2-klein-4B's 5-block double stream. The guard only bites under `all` when at least one stack reaches the threshold, so small models made solely of short stacks are still cached as a whole. Automatic selection excludes one-block stacks as zero-savings. Use `min_stack_blocks=0` to disable the size guard, `stacks_policy=longest` to cache only the longest stack, or `include_blocks_names=name.a+name.b` to force specific stacks. Use `exclude_blocks_names=name.a+name.b` to leave optional or auxiliary stacks uncached; for example FLUX.3 can exclude `mode_blocks.image+mode_blocks.image_cond+txt_mode_blocks` to match the registered adapter.

```bash
# MiniMax-H3 (8 GPUs, the README recipe) with automatic adaptation.
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m cache_dit.serve /path/to/MiniMax-H3 \
  --parallel-config 'ulysses=4,tp=2,ulysses_anything=true,text=true,vae=true' \
  --quant-communicate-config 'bits=6' \
  --cache-config 'DBCache,rdt=0.12,auto=True,probe_fake=false' \
  --quantize-config 'float8_per_row' \
  --attn-config 'FFPA,bits=4' \
  --compile-config 'transformer' \
  --port 8000

# FLUX.1-dev: cache both the double and single stacks.
python3 -m cache_dit.serve /path/to/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12,auto=True,stacks_policy=all' --port 8000
```

> **Experimental.** Automatic adaptation logs a warning on the first inference. Check the output
> quality; if it is off, set a `BlockAdapter` manually. The probe never falls back to signature
> inspection: an undecidable output order, an undescribable stack, or a block whose forward has no
> `hidden_states` parameter all raise. A pipeline with several denoisers (`transformer` +
> `transformer_2`, as Wan 2.2 does) is probed in full, one cache context per denoiser.

It combines with the other optimizations; smoke-tested on FLUX.1-dev and FLUX.2-klein-9B:

```bash
CUDA_VISIBLE_DEVICES=4,5 python3 -m cache_dit.generate /path/to/FLUX.1-dev --task T2I \
  --cache-config 'DBCache,rdt=0.12,auto=True,stacks_policy=all' \
  --parallel-config 'ulysses=2' \
  --quantize-config 'float8_per_row' \
  --compile-config 'transformer'
```

See [AutoBlockAdapter](./CACHE_API.md#autoblockadapter) for the probe's rules and limits.

`--calibrator-config` requires cache and selects one type:

```bash
--cache-config 'DBCache,rdt=0.12' --calibrator-config 'taylorseer,order=1'
```

| Type | Meaning | Values (default) |
|---|---|---|
| `taylorseer` | TaylorSeer extrapolation | `order` (default 1; valid `1,2,...`) |
| `dmd` | DMD predictor | `history` (6), `rank` (0; `0,16,32,...`), `ridge` (1e-8), `svd_precision` (`medium`; `low`, `medium`, `high`) |
| `foca` | FoCa feature calibration | No type-specific keys |
| `svd` | SVD residual predictor | `tau` (0.9; `(0,1]`), `beta` (0.9; `[0,1)`), `max_rank` (0), `predictor` (`ema`; `ema`, `taylor`), `order` (1; `1,2,...`) |
| `hicache` | Hermite cache extrapolation | `order` (2; `1,2,...`), `sigma` (0.5; `(0,1]`) |
| `brace` | BRACE window calibration | `capacity` (3; `1,2,...`), `gamma` (0.7; `(0,1]`) |
| `bezicast` | BeziCast calibration | `history` (6), `control_points` (4), `ridge` (0.5), `guardrail` (False), `u_max` (1.5), `beta_max` (1.0), `rho` (None), `gamma` (1.0) |
| `residual_motion` | Residual-motion correction | `beta` (1.0) |

Every calibrator also accepts `calibrator_cache_type=residual|hidden_states` and
`encoder=true|false`.

### Quantization

`--quantize-config`: the first bare entry or `quant_type` selects the
transformer type; `text:<type>` or `text_encoder:<type>` selects the primary text encoder. VAE
quantization is not supported. When the input is already a quantized pipeline checkpoint, omit this
option: the manifest restores its stored components and a second quantization pass is rejected. For
an SVDQ checkpoint, `--svdq-config` accepts only the runtime-only `runtime_kernel` and `lora_layout`
overrides.

```bash
--quantize-config 'float8_per_row,text:float8_wo'
```

Common convenience aliases:

| Alias | Expands to |
|---|---|
| `float8`, `fp8` | `float8_per_row` |
| `float8,torchao` / `float8,cache_dit` | FP8 per-row with an explicit backend |
| `nvfp4` | `nvfp4` (AUTO routes to TorchAO) |
| `nvfp4,cache_dit` | Native cache-dit NVFP4 |
| `float8_weight_only,backend=cache_dit` | Native cache-dit FP8 weight-only |
| `nvfp4_weight_only,backend=cache_dit` | Native cache-dit NVFP4 weight-only; alias `nvfp4_wo` |
| `SVDQ,rank=32` | `svdq_nvfp4_r32_dq` on sm120, `svdq_int4_r32_dq` otherwise |
| `text:float8_wo` | `float8_weight_only` text encoder |

`SVDQ` defaults to rank 32 when `rank` is omitted; the allowed ranks are 32, 64, 128 and 256.
The `SVDQ,rank=N` shorthand is CLI-only; in launch YAML write the full `quant_type` instead.

| Key | Meaning | Values (default) |
|---|---|---|
| `quant_type` | Transformer quantization type | `float8_per_row` (default), `float8_per_tensor`, `float8_per_block`, `float8_weight_only`, `int8_per_row`, `int8_per_tensor`, `nvfp4`, `nvfp4_weight_only`, `mxfp4_weight_only`, `fp6_weight_only`, `fp6_w6a6` (aliases `mxfp6_weight_only`, `mxfp6_w6a6`, `w6a6`), `svdq_int4_r{32,64,128,256}_dq`, `svdq_nvfp4_r{32,64,128,256}_dq`, `svdq_fp8_r{32,64,128}_dq`, `svdq_w4a8_*`, `svdq_w6a6_*`, `svdq_fp6_*`, `svdq_w1a4_*`, `svdq_w2a4_*`, `svdq_w3a4_*` |
| `backend` | Quantization backend | `auto`, `torchao`, `cache_dit`; default `auto` |
| `regional_quantize` | Quantize only repeated regions | Boolean; default True |
| `per_tensor_fallback` | Fall back unsupported DTensor TP layers to FP8 per-tensor (legacy PyTorch DTensor TP path; native zero-DTensor TP quantizes all local layers directly) | Boolean; default True |
| `exclude_layers` | Substrings appended to the built-in exclusion list; omit to keep the defaults, pass an empty value (`exclude_layers=`) for no user-level exclusions | `+`-separated strings; default built-ins `embedder`, `embed`, `modulation`, `mod` |
| `text`, `text_encoder` | Quantize the primary text encoder | Boolean, or a text-encoder type; default absent (no TE quantization) |
| `verbose` | Per-layer quantization logging | Boolean; default False |
| `fp8_fused_mlp` | Fuse native FP8 MLP epilogues | Boolean; default False; requires `backend=cache_dit` and an FP8 `quant_type`; under TP only supported by the explicit native zero-DTensor runtime (`tp_overlap=true` / `tp_sequence_parallel=true`) |
| `fp4_fused_mlp` | Fuse native NVFP4 MLP epilogues | Boolean; default False; requires `backend=cache_dit` and `quant_type=nvfp4`; under TP only supported by the explicit native zero-DTensor runtime (`tp_overlap=true` on non-sequence-parallel layouts or `tp_sequence_parallel=true` without `tp_overlap`); legacy PyTorch DTensor TP is rejected and sequence-parallel + `tp_overlap` pairs are skipped as `tp_overlap_active` |
| `mxfp4_quantize_device` | Device for one-time MXFP4 packing | `auto`, `cpu`, `cuda`; default `auto` |
| `precision_plan` | Per-pattern quant type overrides; applies even when `regional_quantize=false` | `pattern1:type1+pattern2:type2` (or a YAML mapping); types from `float8_per_row`, `float8_per_tensor`, `float8_per_block`, `float8_weight_only`, `nvfp4`, `nvfp4_weight_only`, `int8_per_row`, `int8_per_tensor`, `int8_weight_only`, `int4_weight_only` (and aliases such as `float8`, `fp8`); `bf16` is rejected (use `exclude_layers`); default None |
| `auto_precision` | Automatic mixed-precision planner (native FP8/NVFP4 only; CLI/YAML support `policy=fixed_role` and `policy=replay` only); mutually exclusive with `precision_plan` and `observer` | `+`-separated `key=value`: `policy=fixed_role\|replay` (`replay` is implied by `plan_path`), `high_quant_type=bf16\|float8_per_row\|float8_per_tensor\|float8_per_block\|float8_weight_only\|nvfp4\|nvfp4_weight_only`, `budget_ratio=0.2`, `budget_scope=eligible\|total`, `plan_path=<file>`; `enabled=false` may appear alone; needs an explicit `quant_type` in the same group, `backend=cache_dit` and a native FP8/NVFP4 type; `policy=observer`, `policy=gradient`, `calibration_fn`, `allocator`, `score_aggregation` and gradient-only keys are Python-only; a path containing `,` or `+` must use a launch YAML mapping; default None |
| `fp4_kwargs` | Offline native NVFP4 weight-packing options | `key=value` pairs (`+`-separated); `weight_scale_search=rtn\|4o6` (default `rtn`); only valid with `backend=cache_dit` and a native NVFP4 type |
| `observer` | Per-layer accuracy observer options | `true` / `false`, or `+`-separated `key=value` with keys `enabled`, `json_path`, `max_steps`, `keep_refs_on_gpu` (e.g. `observer=enabled=true+json_path=./obs.json+max_steps=4`); default None |

A non-empty `exclude_layers` is additive: the built-in defaults stay ahead of the entered patterns.
Omitting the key keeps those defaults, while an explicit empty value (`exclude_layers=` on the CLI,
`exclude_layers: []` in YAML) selects the empty set and requests no user-level exclusions. The same
normalization is used by the generate/serve CLI arguments and by `LaunchConfig.cache_kwargs()`, so
one launch YAML produces the same exclusion list on both paths. When `auto_precision` replays a plan
(`policy=replay`, or `plan_path=...` without a policy) and `exclude_layers` is omitted, the exact
patterns recorded in the plan report are inherited without the additive default merge; an explicit
`exclude_layers` (including an explicit empty value) is still validated against the plan and a
mismatch fails before quantization. Model-specific CLI exclusions (MiniMax-H3, MiniMax-H3-Image,
P-Image-OSS, FastH3, Pika-H3-Flex, plus the MiniMax-H3 convert path) run after option parsing and
keep their protection patterns, so `exclude_layers=` does not strip those model defaults.

```bash
# Fixed-role plan: late-block groups go to high precision under the parameter budget.
cache-dit-generate flux --quantize-config \
  'nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=float8_per_row+budget_ratio=0.1'

# Replay an exported exact plan; omit exclude_layers to inherit the plan report's exact list.
cache-dit-generate flux --quantize-config \
  'nvfp4,cache_dit,auto_precision=policy=replay+plan_path=auto_precision.json'
```

`auto_precision` requires `backend=cache_dit`, a native FP8/NVFP4 `quant_type`, and an explicit
`quant_type` in the same `--quantize-config` group (only `auto_precision=enabled=false` may stand
alone). `policy=observer` and `policy=gradient` need a Python `calibration_fn`; `calibration_fn`,
`allocator`, `score_aggregation` and the gradient-only keys are Python-only. A `plan_path`
containing `,` or `+` cannot be written in the `--quantize-config` string, so put it in a launch
YAML mapping (`quantize.auto_precision.plan_path`). Omitting `exclude_layers` on a replay inherits
the plan's recorded list; an explicit `exclude_layers` (including an explicit empty value) must
match it. Replay also checks the plan's structural identity (`model.class` plus the candidate
fingerprint over layer geometry/support): a sibling denoiser with the same class and geometry can
reuse a plan, while a different class or geometry is rejected.

`--explain-quant-plan` audits a native `cache_dit` FP8/NVFP4 plan before any layer is replaced:
it writes `quant_plan_report.json` next to `--save-path` (or to the working directory), logs a
summary, and then runs the normal quantization and inference. The report lists per-type layer
counts with weight sizes, each `precision_plan` pattern's effective / excluded / filtered /
overridden / unsupported matches, zero-match patterns, native hardware notes, and an advisory
note for layers whose smallest weight dimension is below 1024 (the note never changes the
selection). It requires `--quantize-config` with transformer quantization, works offline on CPU,
and rejects `auto_precision`, TorchAO, SVDQ, MXFP4 and FP6 plans.

```bash
cache-dit-generate flux --quantize-config \
  'nvfp4,cache_dit,precision_plan=attn.to_q:float8_per_row+nonexistent:float8_per_block' \
  --explain-quant-plan --sampling-config 'height=512,width=512,steps=2,seed=0' \
  --warmup 0 --repeat 1 --save-path out/out.png    # writes out/quant_plan_report.json
```

The post-quantization coverage flags report the actual quantized transformer linears and can
enforce a parameter-weighted floor:

| Option | Meaning | Values (default) |
|---|---|---|
| `--quant-coverage-report [PATH]` | Write a post-quantization coverage report to PATH, or `quant_coverage_report.json` next to `--save-path` (or `./quant_coverage_report.json`) when PATH is omitted; reports `layer_coverage` (layer count ratio) and `param_coverage` (weight-element ratio), `by_quant_type`, skipped reasons, `coverage_details_complete`, plus the gate block; supports local single-process runs including `--cache-config` | Optional path; default None (off) |
| `--quant-min-coverage` | Fail-closed gate on `param_coverage` (`gate.metric` = `param_coverage`, `min_param_coverage` field): writes the report first, then raises with a non-zero exit code when `param_coverage` is below this threshold; automatically enables the default report when `--quant-coverage-report` is omitted; requires `--quantize-config` with transformer quantization and rejects Ray/multi-process parallel runs | Float in `[0, 1]`; default None (off) |

`--svdq-config` requires an `svdq_*` transformer type:

```bash
--quantize-config 'svdq_nvfp4_r32_dq' --svdq-config 'smooth_strategy=few_shot' \
  --offload-config 'svdq'
```

| Key | Meaning | Values (default) |
|---|---|---|
| `runtime_kernel` | SVDQ runtime GEMM | `native`, `cute`, `flashinfer`, `flashinfer+cute-dsl`, `flashinfer+cutlass-sm120`; default None (auto → `native`) |
| `lora_layout` | LoRA layout | `native`, `row_major`; default None (auto; `row_major` requires `runtime_kernel=cute`) |
| `smooth_strategy` | Activation smoothing strategy | `identity`, `activation`, `weight`, `weight_inv`, `few_shot`; default `identity` |
| `calibrate_precision` | Calibration precision | `low`, `medium`, `high`; default `low` |
| `few_shot_steps` | Forward samples collected for few-shot smoothing | Integer; default 1 |
| `few_shot_relax_factor` | Few-shot relaxation multiplier | Float; default 1.5 |
| `few_shot_relax_top_ratio` | Fraction of channels considered by relaxation | Float in `[0,1]`; default 0.25 |
| `few_shot_relax_strategy` | Few-shot relaxation search | `fixed`, `stable_auto`, `auto`, `top`, `power`, `log`, `rank`; default `auto` |
| `few_shot_auto_compile` | Let few-shot DQ trigger compilation | Boolean; default False (derived True when the CLI is already compiling) |
| `fused_mlp` | Fuse GELU/SwiGLU epilogues | Boolean; default False |
| `quantize_device` | Device for SVD and packing math | `auto`, `cpu`, `cuda`; CLI default `cuda` |
| `streaming` | Stream calibration activations | Boolean; default True |
| `activation_buffer_flush_sample_count` | Samples per activation flush | Integer; default 1 |
| `activation_buffer_flush_cpu_bytes` | CPU activation-buffer budget | Byte size such as `4GiB`; default None (unbounded) |
| `svd_refine_iters` | SVD refinement iterations | Integer; default 0 |
| `packed_a4_stages` | Packed-A4 stage count | Integer; default 2 (auto 3 for W1A4/W2A4) |
| `packed_a4_inner_group` | Packed-A4 inner group | Integer; default 4 |

Layerwise enable/placement/transfer keys belong to `--offload-config 'svdq,...'`, not here.

### Attention and communication

`--attn-config` selects a backend and its options:

```bash
--attn-config 'ffpa,bits=8'
```

`flash`, `flash_varlen`, `flashinfer`, `_flash_3`, `native`, `_native_cudnn`, `_sdpa_cudnn`, `sage`, `sage3`,
`sol_attn`, `ffpa`, `ffpa_fp8`, `ffpa_fp4`, `ffpa_fp8_per_block`, `_native_npu`, `_npu_fia`,
`_mindiesd_laser`.

The `ffpa` family accepts `bits=16|8|4` instead of the concrete backend. Backend-specific keys:

| Backend | Keys |
|---|---|
| `sol_attn` | `tau`, `thresh_type=diag\|exact`, `strict`, `sink_tokens` |
| `ffpa` / `bits=16` | `hybrid`, `hybrid_n_early` |
| `ffpa_fp8` / `bits=8`, `ffpa_fp8_per_block` | `hybrid`, `hybrid_n_early`, `fp8_hadamard`, `fp8_smooth_v` |
| `ffpa_fp4` / `bits=4` | `hybrid`, `hybrid_n_early`, `fp4_hadamard`, `fp4_pv_mm_type=fp4\|fp8`, `fp4_smooth_v` |

`--quant-communicate-config` (short alias `--quant-comm-config`; the legacy
`--quant-communicate-params` / `--quant-comm-params` spellings are hidden compatibility aliases)
requires Ulysses > 1:

```bash
--quant-communicate-config 'bits=6'
```

| Key | Meaning | Values (default) |
|---|---|---|
| `bits` | Communication quantization width | `8`, `6`, `4`; default 8 |
| `quant_type` | Compression layout | `per_token`, `per_group_16`, `per_group_32`; default `per_group_16`; FP4 uses G16 |
| `quantize_k` | Quantize K in addition to Q/V/O | Boolean; default True |

### Parallelism and launcher

`--parallel-config`:

```bash
--parallel-config 'ulysses=2,tp=2,text=true'
```

| Key | Meaning | Values (default) |
|---|---|---|
| `ulysses` | Ulysses context-parallel degree | Integer >= 1; default 1 |
| `ring` | Ring context-parallel degree | Integer >= 1; default 1 |
| `tp` | Tensor-parallel degree | Integer >= 1; default 1 |
| `cfg` (alias `cfg_size`) | Classifier-free-guidance parallel degree; runs the two guidance branches on separate rank groups (torchrun only) | 1 or 2; default 1 |
| `vae` | Add the VAE to the parallel modules | Boolean; default False |
| `text` | Add the primary text encoder (TE-P) | Boolean; default False |
| `controlnet` | Add ControlNet | Boolean; default False |
| `tp_sequence_parallel` | Opt into the native zero-DTensor TP runtime and enable 2D sequence parallelism inside the TP group; plain `tp=N` keeps the default PyTorch DTensor TP path (SP applies to the DiT packed sequence; text encoders still use replicated-sequence TP plans) | Boolean; default False (requires `tp > 1` on a planner with SP support; incompatible with `ulysses_async`, `float8_per_tensor`, `bitsandbytes_4bit`, `layerwise`/`sequential_cpu_offload`/`svdq` offload) |
| `tp_overlap` | Opt into the native zero-DTensor TP runtime with SM120 GEMM + PCIe AR / 2D SP RS & AG overlap | Boolean; default False (`tp` in `(2, 4, 8)` for AR: BF16 and native FP8; `nvfp4` for AllReduce on `tp` in `(2, 8)`; SVDQ W8A8 on `tp` in `(2, 4)`; 2D SP RS/AG requires `tp=2`; TP8 supports AllReduce overlap only, using a hierarchical 4+4 Copy Engine protocol and `cuStreamBatchMemOp_v2`; supports Ray; incompatible with `bitsandbytes_4bit`) |
| `ulysses_anything` | Uneven Ulysses split (UAA) | Boolean; default False |
| `ulysses_async` | Async Ulysses QKV overlap (model-specific; incompatible with `ulysses_head_chunk`) | Boolean; default False |
| `ulysses_head_chunk` | Generalize Async Ulysses with Head Chunk (FFPA recommended; no per-model async patch) | Boolean; default False |
| `ulysses_head_chunk_groups` | Head groups in flight at once | Integer in 0..4; default 0 (auto) |
| `ring_rotate_method` | Ring rotation implementation | `p2p`, `allgather`; default `p2p` |
| `ring_convert_to_fp32` | Keep Ring rotation in fp32 | Boolean; default True |

The product of `ulysses × ring × tp × cfg` must equal the number of processes (omitted degrees
count as one). Component modifiers require an active degree greater than one.

`--launcher {auto,ray,local}` selects how `generate` starts extra workers on one node. On CUDA,
`auto` uses Ray when installed and local subprocesses otherwise. On Ascend, `auto` and `local`
start local subprocesses. Each worker inherits the full `ASCEND_RT_VISIBLE_DEVICES` list and binds
one logical NPU by rank. See [Ascend distributed inference](ASCEND_NPU.md#distributed-inference).

### Ray accelerator

`generate` and `serve` share `--ray-device {cuda,npu}` (default `cuda`). In `generate`, `cuda`
keeps direct generation and the platform's multi-device launcher behavior. `npu` starts one Ray
worker for text-to-image or `flux2_klein_4b_edit` with BF16 source weights and at least one warmup. Optionally add
`--quantize-config w8a8_npu` for
[MindIE-SD online quantization](QUANTIZATION.md#mindie-sd-dynamic-int8-on-ascend) inside the worker.
Pre-quantized checkpoints and distributed execution remain unsupported. For `generate`, use the
default launcher or `--launcher ray` and set `--repeat >= 1`.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m cache_dit.generate flux2_klein_4b \
  --model-path /path/to/FLUX.2-klein-4B --ray-device npu \
  --sampling-config 'H=512,W=512,steps=4,seed=1729' --save-path ascend.png
```

For FLUX.2-klein-4B edits, model setup loads two demo images. For offline use, set
`CACHE_DIT_FORCE_USE_LOCAL_DATA=1` and point `CACHE_DIT_DIR` to a Cache-DiT checkout
with `examples/data`. The checkout must be accessible to the driver and, when using
`--ray-device npu`, to the local Ray worker.
Use `--image-path` to replace the two demo images with one input for inference:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m cache_dit.generate flux2_klein_4b_edit \
  --model-path /path/to/FLUX.2-klein-4B --ray-device npu --image-path input.png \
  --prompt 'Change the background to a snowy forest' --save-path edited.png
```

See [Ascend serving](SERVING.md#serve-on-one-ascend-npu) for the shared dependencies, device
visibility, and HTTP recipe. The existing direct Ascend generation path remains available when
`--ray-device npu` is omitted.

### Offload

`--offload-config` selects exactly one mode:

```bash
# Generic cache-dit layerwise offload
--offload-config 'layerwise,async_transfer=true,transfer_buckets=4'

# SVDQ controller-owned placement; pair with an svdq_* quantization type
--quantize-config 'svdq_nvfp4_r32_dq' \
  --svdq-config 'smooth_strategy=few_shot' \
  --offload-config 'svdq'

# diffusers model / sequential CPU offload
--offload-config 'cpu_offload'
--offload-config 'sequential_cpu_offload'

# AdaLN table streaming / precomputed plans
--offload-config 'adaln_host'
--offload-config 'adaln_online'

# Balanced multi-GPU placement
--offload-config 'device_map'
```

| Mode | Meaning | Values (default) |
|---|---|---|
| `layerwise` | cache-dit generic component layerwise offload | Mode string; no default (select one) |
| `svdq` | SVDQ few-shot layerwise collection and placement | Mode string; requires an `svdq_*` type |
| `cpu_offload` | diffusers model CPU offload | Mode string |
| `sequential_cpu_offload` | diffusers sequential CPU offload | Mode string |
| `adaln_host`, `adaln_host_residency` | Keep the transformer resident and stream AdaLN tables | Mode string |
| `adaln_online` | Precompute AdaLN tables for a fixed grid and park projections on the host | Mode string |
| `device_map` | Balanced multi-GPU device map | Mode string |

`svdq` is not a generic offload backend. SVDQ few-shot quantization materializes quantized weights at
runtime, so its controller must decide which layers stay on CPU, when they move to the execution
device, and which temporary layerwise offload covers the current forward. `--offload-config svdq`
therefore hands that lifecycle to the SVDQ controller; it implies `layerwise_offload=true` and
`offload_quantized_layers_to_cpu=true`, with optional transfer-placement keys such as
`defer_move_to_execution_device`. Algorithm choices (`smooth_strategy`, `runtime_kernel`,
`lora_layout`, `few_shot_*`) remain in `--svdq-config`. It requires an `svdq_*` transformer type and
cannot be combined with `layerwise`, `cpu_offload`, or another offload mode.

Layerwise and SVDQ default to `async_transfer=true`, `transfer_buckets=4`.

| Key | Meaning | Values (default) |
|---|---|---|
| `async_transfer` | Stream-based async transfer | Boolean; default True for `layerwise`/`svdq` |
| `transfer_buckets` | Prefetch depth hint | Integer; default 4 for `layerwise`/`svdq` |
| `prefetch_limit` | Conservative future-prefetch cap | Boolean; default False |
| `max_copy_streams` | Async copy-stream cap | Integer; default None (auto) |
| `max_inflight_prefetch_bytes` | Residency budget | Byte size such as `4GiB`; default None (unlimited) |
| `persistent_buckets` | Targets kept resident for the handle lifetime | Integer; default 0 |
| `persistent_bins` | Distribution bins for persistent targets | Integer; default 1 |
| `text`, `text_async_transfer`, `text_transfer_buckets`, ... | Text-encoder overrides for `layerwise` | Boolean/integer; default None (inherit target values) |
| `offload_quantized_layers_to_cpu` | Keep SVDQ quantized layers on CPU | Boolean; default True when mode is `svdq` |
| `defer_move_to_execution_device` | Defer the final move until the forward returns | Boolean; default False (derived True for few-shot SVDQ) |

### Compile

Use `--compile-config`. Components are `transformer`, `text`, `text_encoder`,
`vae`, `controlnet`; options are `repeated_blocks`, `dynamic`, `cuda_graph`, `full_graph`,
`max_autotune`.

```bash
--compile-config 'transformer'
--compile-config 'transformer,vae'
--compile-config 'transformer,text,vae,repeated_blocks=false,dynamic=false'
```

Options without a component default to the transformer. The VAE defaults to static graphs and
locally disables Inductor coordinate-descent tuning.

### Extra VAE options

`--extra-config`:

```bash
--extra-config 'vae_tiling=true'
```

| Key | Meaning | Values (default) |
|---|---|---|
| `vae_tiling`, `vae_slicing` | Low-memory VAE decoding; rejected with VAE parallelism | Boolean; default False |

### Launch YAML

`--launch-config` accepts these top-level sections:

`parallel`, `quant_communicate`, `cache`, `calibrator`, `quantize`, `svdq`, `attn`, `compile`,
`sampling`, `offload`, `extra`.

Legacy `cache_config` / `parallelism_config` / `quantize_config` sections are rejected. The Python
`cache_dit.load_configs()` schema is separate and is not accepted by `--launch-config`.

A relative `quantize.auto_precision.plan_path` is resolved from the current working directory
first; when that file does not exist there but does exist next to the launch YAML, the path is
rewritten to the sibling file (absolute paths, in-memory mappings, and paths resolvable from the
working directory are never rewritten). A `plan_path` containing `,` or `+` cannot be written in
the `--quantize-config` string, so pass it through the launch YAML mapping instead
(`quantize.auto_precision.plan_path`).

## `cache_dit.serve`

```bash
python3 -m cache_dit.serve [task] [model] [generate options] [server options]
cache-dit-serve [task] [model] [generate options] [server options]
```

`serve` accepts every generate option above and adds the server options below. Model loading, Ray
workers, warmup, and SVDQ few-shot materialization complete before the HTTP listener opens.

### Server options

| Option | Meaning | Values (default) |
|---|---|---|
| `--host` | HTTP listen address | Host string; default `127.0.0.1` |
| `--port` | HTTP listen port | Integer; default `8000` |
| `--served-model-name` | Model id returned by `/v1/models` | String; default registered model name |
| `--output-dir` | Generated image/video directory | Path; default `./outputs/serve` |
| `--api-key` | Optional bearer token; `/health` remains public | String; default `$CACHE_DIT_API_KEY` |
| `--max-image-mb` | Maximum upload size per image | Integer MiB; default `20` |
| `--public-url` | URL prefix used behind a reverse proxy | URL; default request base URL |
| `--max-queue-depth` | Maximum active (queued or running) video jobs; extra create requests return HTTP 429 | Positive integer; default None (unlimited) |
| `--request-timeout` | Maximum wait for the single execution slot (queue wait, not total generation time); timed-out waiters return HTTP 504 | Positive seconds; default None (wait indefinitely) |
| `--shutdown-grace-timeout` | Seconds to wait for running video jobs during shutdown before cancelling them | Non-negative seconds; default `5.0` |
| `--max-history` | Completed/failed video jobs and generated image records kept before the oldest are evicted | Positive integer; default `256` |
| `--executor` | Execution backend; the local server currently supports Ray only | `ray`; default `ray` |
| `--ray-address` | Existing Ray cluster address | Address string; default None |
| `--ray-runtime-env` | JSON object forwarded to `ray.init` | JSON object; default None |
| `--ray-transfer-backend` | Worker checkpoint transfer backend | `auto`, `save_pretrained`, `from_pretrained`, `object_store`; default `auto` |

Single-GPU serving uses one Ray actor. Multi-GPU serving uses one actor per rank; the parallel degrees
come from `--parallel-config`. Ascend serving supports one NPU worker for text-to-image or `flux2_klein_4b_edit` with BF16
source weights and optional MindIE-SD W8A8.
See [Serve on one Ascend NPU](SERVING.md#serve-on-one-ascend-npu).

### Image endpoints

| Endpoint | Meaning |
|---|---|
| `POST /v1/images/generations` | Text-to-image JSON request |
| `POST /v1/images/edits` | Multipart editing request; one or multiple `image` fields |
| `GET /v1/images/{id}/content` | Download an image returned with `response_format=url` |
| `GET /v1/models`, `GET /v1/models/{id}` | Loaded model metadata |
| `GET /health` | Driver and Ray actor health |
| `GET /docs` | FastAPI schema |

Image request fields: `prompt`, `size`, `seed`, `num_inference_steps`, `guidance_scale`,
`true_cfg_scale`, `negative_prompt`, `response_format=b64_json|url`,
`output_format=jpeg|png|webp`, `n`. Editing adds `image` (repeatable) and optional `mask`.
`n` must be 1. `stream=true`, `partial_images>0`, and `background=transparent` return 400.

### Video endpoints

| Endpoint | Meaning |
|---|---|
| `POST /v1/videos` | Create a T2V/T2VA job and return it as `queued` |
| `GET /v1/videos` | List jobs with `after`, `limit`, `order` |
| `GET /v1/videos/{id}` | Poll `queued`, `in_progress`, `completed`, `failed` |
| `GET /v1/videos/{id}/content?variant=video` | Download the completed MP4 |
| `DELETE /v1/videos/{id}` | Delete a terminal job; running jobs return 409 |

Video request fields: `prompt`, `seconds` or `num_frames`, `size`, `fps`, `seed`,
`num_inference_steps`, `guidance_scale`, `true_cfg_scale`, `negative_prompt`. `seconds` and
`num_frames` are mutually exclusive. Wan aligns frames to `4*n+1`; H3 aligns up to `17*n+5`, uses
24 fps, and accepts aligned durations from 5 to 15 seconds.

### Serve-only constraints

- Request-level cache, quantization, parallel degrees, and LoRA are immutable.
- CUDA Graph, full graph, dynamic compile for transformer/text/controlnet, max-autotune, and disabling
  regional compile are rejected at startup.
- Generic CPU/sequential/layerwise offload, primary text-encoder quantization, component compile,
  VAE tiling/slicing, SVDQ few-shot, and AdaLN host/online are applied inside Ray workers.
- VAE tiling/slicing is incompatible with VAE parallelism.
- AdaLN is incompatible with SVDQ few-shot layerwise offload.

## `cache_dit.convert`

```bash
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-fp8 \
  --quantize-config 'float8_per_row,text:float8_weight_only'
```

| Option | Meaning | Values (default/required) |
|---|---|---|
| `MODEL_DIR` | Source floating-point pipeline directory or Hub id | Positional; required |
| `--save-dir` | Empty output directory for a complete copy, or `MODEL_DIR` for in-place quantization | Path; required; directories must not contain one another |
| `--quantize-config` | Transformer and optional primary text-encoder quantization | Same grammar as generate; required |
| `--workflow` | Workflow used to load a `ModularPipeline` | For example `t2va`; required for modular sources, rejected otherwise |
| `--torch-dtype` | Pipeline load dtype | `float16`, `bfloat16`, `float32`; default `bfloat16` |
| `--device` | Device used for quantization | Any torch device string; default `cuda` |
| `--parallel-config` | Bake a tensor-parallel layout into the checkpoint | `tp=N`; CP/VAE/text-encoder degrees are runtime-only and rejected |
| `--launcher` | How TP workers start when the command is not under torchrun | `auto`, `local`; default `auto` |
| `--svdq-config` | SVDQ algorithm options | `k=v,k=v`; for `--streaming` SVDQ PTQ pass `calibration_spans_path=<dir>`; default None |
| `--streaming` | Bounded-memory streaming conversion with journals | Flag; default False; requires `--save-dir` equal to `MODEL_DIR` and `--torch-dtype bfloat16`; an optional primary text encoder is converted as one atomic component when its type is in the streaming text-encoder whitelist |
| `--allow-non-persistent-buffers` | Opt in to constructor-generated non-persistent buffer and tensor-attribute constants during `--streaming` | Comma-separated exact full names (e.g. `time_text_embed.time_proj.freqs,pos_embed.freqs`); requires `--streaming`; only meta (unmaterialized) non-persistent state is a candidate and concrete constructor values need no opt-in; without it any meta non-persistent state fails closed; unknown, concrete or unlisted names are rejected; every name must match on every streamed component |
| `--resume` | Resume an interrupted streaming conversion after journal/digest checks | Flag; requires `--streaming`; default False |
| `--verbose` | Print detailed quantization information | Flag; default False |

`--model-path` and `--quant-type` are deprecated aliases for positional `MODEL_DIR` and
`--quantize-config`. Without `--streaming`, the converter supports six TorchAO FP8/NVFP4 types,
native FP8/NVFP4, and SVDQ `_dq` types. With `--streaming`, SVDQ PTQ for all canonical PTQ families is
also accepted when `--svdq-config 'calibration_spans_path=<dir>'` names a compatible sidecar from
`build_svdq_calibration_spans` (`tp_path="none"` for `tp=1`, `tp_path="native"` matching
`--parallel-config 'tp=N'` for `N>1`; `tp_path="legacy"` never streams). Non-streaming SVDQ PTQ,
sidecar-less streaming PTQ, TorchAO INT8/INT4, MXFP4, and SVDQ few-shot are rejected cleanly (exit 2).
`generate` and `serve` also reject SVDQ PTQ quant types fail-fast before model load; use
`cache-dit-convert --streaming` with a sidecar instead. Loaded streaming PTQ checkpoints are
self-contained and run without the sidecar directory. SVDQ FP8, W4A8, W1A4, W2A4, and W3A4 require
`--torch-dtype bfloat16`. With `--streaming`, the primary text encoder is converted as one atomic
component when its `quant_type` is in `float8_per_row`, `float8_per_tensor`, `float8_per_block`,
`float8_weight_only` or `nvfp4_weight_only` with `backend=cache_dit` (for example
`--quantize-config 'nvfp4,backend=cache_dit,text:nvfp4_weight_only'`). Unsupported text-encoder
types, `--parallel-config tp>1`, `precision_plan` and text-encoder-only requests are rejected with
exit 2 before conversion; see
[Quantized Pipeline Converter CLI](QUANTIZATION.md#quantized-pipeline-converter-cli).

With a different `--save-dir`, the converter checks disk space and copies the complete `MODEL_DIR`
before quantization. It verifies every copied source file byte-for-byte, removes the copied float
weights of quantized components, and writes their configs and checkpoints under
`cache_dit_quant/<component>/`. The root `quant_manifest.json` is written last. If the copy does not
fit, conversion exits before copying and suggests an in-place command.

With `--save-dir MODEL_DIR`, no original file is copied, deleted, or rewritten. The converter adds
only `cache_dit_quant/` and `quant_manifest.json`, then verifies that source file size and mtime
signatures are unchanged. In-place mode keeps the float weights, so total disk usage increases even
though runtime memory uses the quantized components. Hub inputs are resolved to a complete local
snapshot after a disk precheck. See [Quantized Pipeline Converter CLI](QUANTIZATION.md#quantized-pipeline-converter-cli)
for examples and the complete layout.

Streaming conversion rejects meta (unmaterialized) non-persistent buffers and tensor attributes
by default because meta shells hold no values; non-persistent buffers or tensor attributes whose
constructor already produced concrete values are materialized on the shell and need no opt-in.
When the meta state is deterministic constructor constants computed from the component config in
`__init__` (for example Qwen-Image-2.1's `time_text_embed.time_proj.freqs,pos_embed.freqs`), opt
in with exact full names:
`--streaming --allow-non-persistent-buffers time_text_embed.time_proj.freqs,pos_embed.freqs`.
The flag requires `--streaming`, accepts only comma-separated exact names of meta non-persistent
state, rejects unknown, concrete or unlisted names, and writes the allowed constants separately
to `cache_dit_quant/<component>/buffers.safetensors` and/or `attributes.safetensors` (weight
shards never contain them) so loading restores them before materialized-state validation. The
single allowlist applies to every streamed component, so each listed name must match an
unmaterialized constant on every streamed component (otherwise conversion fails closed). This
opt-in is only safe for constants that are pure functions of the component config; values
derived from loaded checkpoint weights or random state must not be listed.

Generate from or serve the converted directory directly, without another `--quantize-config`:

```bash
python3 -m cache_dit.generate ./FLUX.1-dev-fp8 --compile-config 'transformer'
python3 -m cache_dit.serve ./FLUX.1-dev-fp8 --compile-config 'transformer'
```

`--parallel-config 'tp=2'` shards the transformer before quantization and stores one checkpoint slice
per rank under `cache_dit_quant/<component>/tp2/rank{0,1}/`. Workers start automatically; no manual
`torchrun` is needed. Such a checkpoint is bound to its TP degree and must be served with the same
`tp=N` (CP can be added at serve time):

```bash
python3 -m cache_dit.convert /path/to/FLUX.1-dev --save-dir ./FLUX.1-dev-nvfp4-tp2 \
  --quantize-config 'nvfp4' --parallel-config 'tp=2'
python3 -m cache_dit.serve ./FLUX.1-dev-nvfp4-tp2 --parallel-config 'ulysses=2,tp=2'
```

The manifest's `source_model` drives model selection regardless of the output directory name.
Pre-quantized checkpoints reject a second quantization pass, LoRA fusion, and `device_map=balanced`.
TorchAO and native FP8/NVFP4 checkpoints support TP and CP+TP by re-quantizing each local shard
after the TP plan. Only SVDQ `runtime_kernel` and `lora_layout`
may be overridden with `--svdq-config`; other algorithm settings are fixed by the checkpoint. On a
serialized SVDQ checkpoint, `--offload-config svdq` means generic layerwise module offload, not a
new few-shot quantization pass. Custom float component overrides cannot replace quantized components.
`cache_dit.load` accepts an individual `cache_dit_quant/<component>/` directory containing
`component_manifest.json`, as well as the legacy SVDQ file/directory forms.

## Compatibility notes

- `--compile` remains accepted only as a source-compatibility switch for transformer-only compilation.
  New commands and documentation use `--compile-config 'transformer'`.
- The Python `cache_dit.load_configs()` YAML schema is unchanged, but only the new launch schema is
  accepted by `--launch-config`.
- `cache-dit-convert` accepts `--model-path` and `--quant-type` as deprecated aliases for positional
  `MODEL_DIR` and `--quantize-config`; prefer the new spellings in new commands.

## Removed generate/serve options

Do not use the removed per-feature switches: `--cache`, `--Fn`, `--Bn`, `--rdt`, `--parallel`,
`--parallel-type`, `--parallel-vae`, `--parallel-text`, `--parallel-controlnet`,
`--ulysses-anything`, `--uaa`, `--ulysses-async`, `--uaqkv`, `--ring-rotate-method`, `--rotate`,
`--ring-no-convert-to-fp32`, `--no-fp32`, `--quantize`, `--q`, `--quantize-type`,
`--quantize-backend`, `--attn`, `--calibrator`, `--taylorseer`, `--dmd`, `--foca`, `--svd`,
`--hicache`, `--steps-mask`, `--mask-policy`, `--steps`, `--height`, `--width`, `--num-frames`,
`--seed`, `--negative-prompt`, `--extra-input-kwargs`, `--generator-device`, `--cpu-offload`,
`--sequential-cpu-offload`, `--module-layerwise-cpu-offload`, `--layerwise-offload`,
`--adaln-host-residency`, `--adaln-online`, `--device-map-balance`, `--compile-vae`,
`--compile-text-encoder`, `--compile-controlnet`, `--cuda-graph`, `--compile-full-graph`,
`--force-compile-dynamic`, `--max-autotune`, `--disable-compile-repeated-blocks`, `--vae-tiling`,
`--vae-slicing`, `--ray-use-compile`, `--disable-per-row`, and `--config`.
