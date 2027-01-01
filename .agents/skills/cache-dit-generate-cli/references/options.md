# Cache-DiT generate / serve / convert option reference

Source of truth: `src/cache_dit/cli/entrypoint.py`, `src/cache_dit/cli/serve/`, and
`src/cache_dit/quantization/converter.py`. The user-facing mirror with the same coverage is
`docs/user_guide/CLI.md`; regenerate all three `--help` outputs after changing any of them.

`generate` and `serve` share the common options below. `serve` adds HTTP/transport options, and
`cache-dit-convert` / `python3 -m cache_dit.convert` is an independent offline TorchAO, native FP8/NVFP4, or SVDQ DQ pipeline conversion command.

### Config families at a glance

| Family | Concrete example |
|---|---|
| Sampling | `--sampling-config 'height=1024,width=1024,steps=28,seed=0'` |
| Compile | `--compile-config 'transformer,vae'` |
| Cache | `--cache-config 'DBCache,rdt=0.12'` |
| Calibrator | `--calibrator-config 'taylorseer,order=1'` |
| Quantization | `--quantize-config 'float8_per_row,text:float8_wo'` |
| SVDQuant | `--quantize-config 'svdq_nvfp4_r32_dq' --svdq-config 'smooth_strategy=few_shot' --offload-config 'svdq'` |
| Attention | `--attn-config 'ffpa,bits=8'` |
| Parallelism | `--parallel-config 'ulysses=2,tp=2,text=true'` |
| Communication quantization | `--quant-communicate-config 'bits=6'` |
| Offload | `--offload-config 'layerwise,async_transfer=true,transfer_buckets=4'` |
| Extra | `--extra-config 'vae_tiling=true'` |
| Launch YAML | `--launch-config 'examples/configs/launch_flux.yaml'` |

## Entry and task selection

```bash
python3 -m cache_dit.generate [task] [model] [options]
cache-dit-generate [task] [model] [options]
```

| Argument | Default | Meaning |
|---|---|---|
| `task` (positional) | `generate` | `list`, a registered model name (e.g. `flux`), or a model directory / repo id |
| `model` (positional) | None | Second positional for the `generate <model>` form |
| `--task` | None | Force the task when a model path matches several models: `T2V, T2VA, I2V, T2I, IE2I, FLF2V, VACE, FL2VA, REF2VA, T2A, ANIMATE, S2V` |
| `--model-summary`, `--msummary` | False | Log the model configuration before running; `--example-summary` / `--esummary` are deprecated aliases |
| `--model-path` | None | Override the model path |
| `--controlnet-path` | None | Override ControlNet weights |
| `--lora-path` | None | Override LoRA weights |
| `--transformer-path` | None | Override the transformer checkpoint |
| `--launch-config` | None | Canonical launch YAML shared by generate and serve |
| `--ray-device {cuda,npu}` | `cuda` | Shared with serve. `npu` runs text-to-image or `flux2_klein_4b_edit` on one Ray NPU worker; `cuda` keeps the existing generate launcher behavior. |

Model resolution: an exact registered name wins; otherwise the selector is matched as a model
path against the registered default models. `list` prints every registered model.

## Inputs

| Flag | Default | Meaning |
|---|---|---|
| `--prompt` | None | Override the model prompt |
| `--image-path` | None | Input image (I2V / edit / VACE) |
| `--mask-image-path` | None | Inpainting mask |
| `--last-image-path` | None | Last frame for first/last-frame conditioning |
| `--driving-video-path` | None | Driving video for character animation |
| `--driving-video-fps` | None | Resample rate for the driving video |
| `--audio-path` | None | Driving audio for speech-to-video |
| `--reference-image-path ...` | None | One or more image references (order: image → video → audio) |
| `--reference-video-path ...` | None | One or more video references |
| `--reference-audio-path ...` | None | One or more audio references |
| `--prompt-enhancer` | None | Local prompt-enhancer repository; models that own the step expand the prompt |

## Generation and output

| Flag | Default | Meaning |
|---|---|---|
| `--warmup` | 1 | Warmup runs before timing |
| `--warmup-num-inference-steps`, `--warmup-steps` | None | Steps used only during warmup |
| `--warmup-seed` | None | Seed used only during warmup (useful for few-shot SVDQ) |
| `--warmup-prompt` | None | Prompt used only during warmup |
| `--repeat` | 1 | Timed repeats |
| `--save-path` | None | Output image/video path |

### `--sampling-config`

| Key | Meaning |
|---|---|
| `height`, `width`, `H`, `W` | Output geometry |
| `num_inference_steps`, `steps` | Denoising steps |
| `num_frames`, `frames` | Video frame count |
| `seed` | Sampling seed |
| `saved_fps`, `fps` | FPS used when exporting video |
| `negative_prompt`, `skip_negative_prompt` | Negative prompt controls |
| `input_height`, `input_width` | Input geometry for editing/video workflows |
| `generator_device` | `torch.Generator` device; CPU sampling is not reproducible across torch versions |
| other scalar keys | Forwarded as pipeline-specific input kwargs |

```bash
--sampling-config 'H=768,W=1024,steps=28,frames=124,fps=24,seed=42,guidance_scale=3.5'
```

`prompt` and media inputs are intentionally not sampling keys: `--prompt` stays top-level, and
`--image-path` / `--mask-image-path` / `--last-image-path` / `--driving-video-path` / `--audio-path`
/ reference media stay top-level because they select and load files. Serve request fields override
these startup defaults per request.

### `--extra-config`

| Key | Meaning |
|---|---|
| `vae_tiling`, `vae_slicing` | Low-memory VAE decoding; rejected together with VAE parallelism |

## Cache and calibrator

`--cache-config` — optional `type` (also accepted as the first bare entry):
`DBCache` (default), `SeaCache`, `SoftCache`.

| Key | Default | Meaning |
|---|---|---|
| `Fn` / `Fn_compute_blocks` | 1 | First N blocks always computed |
| `Bn` / `Bn_compute_blocks` | 0 | Last N blocks always computed |
| `mode` | None (non-auto → v1; auto → v2) | `v1` / `stacks`, or per-block `v2` / `block`; v2 keeps the stock loop and skips the v1 lowering pass |
| `rdt` / `residual_diff_threshold` | 0.12 | Cache reuse threshold |
| `ws` / `max_warmup_steps` | 8 | Steps always computed at the start |
| `wi` / `warmup_interval` | 1 | Warmup interval |
| `mc` / `max_cached_steps` | -1 | Max cached steps (-1 = unlimited) |
| `mcc` / `max_continuous_cached_steps` | 3 | Max consecutive cached steps |
| `scm` / `mask_policy` | None | Steps mask policy: `slow`, `medium`, `fast`, `ultra` |
| `steps_mask` | False | Enable the steps computation mask |
| `seacache` | False | Enable SeaCache |
| `seacache_mode` | `flow` | `flow` or `vp` |
| `seacache_feature_shape` | None | `HxW` for images, `FxHxW` for video |
| `seacache_power_exp` | 2 | SEA probe exponent |
| `softcache` | False | Enable SoftCache |
| `softcache_tau` | 0.5 | SoftCache threshold |
| `softcache_jf_max` | 8 | SoftCache JF cap |
| `auto` | False | Probe the transformer instead of using a registered adapter |
| `probe_fake` | True | Probe with fake tensors; set false for forwards that read tensor values |
| `stacks_policy` | all | Which discovered stacks to cache: `longest` or `all` |
| `min_stack_blocks` | 4 | Skip stacks shorter than this in a multi-stack transformer (0 disables) |
| `include_blocks_names` | None | Cache only these dotted stack paths; separate names with `+` |
| `exclude_blocks_names` | None | Leave these dotted stack paths uncached; separate names with `+` |

`auto=true` adapts the model itself: the first inference probes the transformer, discovers every
block stack and infers the forward pattern. Auto defaults to v2 when `mode` is omitted; set `mode=v1`
for the legacy stack-collapsed implementation. It bypasses registered adapter construction, while
recovering a matching registered v2 contract and normalization recipe before probing. Nothing is
probed at startup: the first
inference runs the pipeline front half (text encoding, latent preparation) twice -- once for the
aborted capture run, once for real -- while the denoising loop executes once, so it costs one extra
text-encoder pass. Transformer compilation is deferred until the probe has found the repeated
blocks. `probe_fake=false` runs the probe with real tensors for value-dependent forwards (for
example, Qwen-Image-2.1 derives `repeat_interleave` lengths from `img_mask`); the validated 8-GPU
MiniMax-H3 recipe also uses a real probe. Weights on the meta device force that automatically. `stacks_policy=all`
(default) caches every discovered stack above the size guard, so FLUX.1 caches both its double and
single stacks; `min_stack_blocks=4` skips short stacks in a multi-stack transformer (MiniMax-H3's
2-block `token_refiner`) only under `all` when at least one stack reaches the threshold. `longest`
keeps its legacy unfiltered behavior.

```bash
python3 -m cache_dit.generate /path/to/custom-model --task T2I \
  --cache-config 'DBCache,rdt=0.12,auto=True' \
  --sampling-config 'height=1024,width=1024,steps=28,seed=0'
```

Experimental: a warning is logged on the first inference, and the output quality should be checked.
The probe never falls back to signature inspection -- an undecidable output order, an undescribable
stack, a second denoiser, or a block whose forward has no `hidden_states` parameter all raise.

`--calibrator-config` — requires `--cache-config`; `type` can be the first
bare entry.

| Type | Keys |
|---|---|
| `taylorseer` | `order` |
| `dmd` | `history`, `rank`, `ridge`, `svd_precision` |
| `foca` | — |
| `svd` | `tau`, `beta`, `max_rank`, `predictor`, `order` |
| `hicache` | `order`, `sigma` |
| `brace` | `capacity`, `gamma` |
| `bezicast` | `history`, `control_points`, `ridge`, `guardrail`, `u_max`, `beta_max`, `rho`, `gamma` |
| `residual_motion` | `beta` |

Every calibrator also accepts `calibrator_cache_type=residual|hidden_states` and
`encoder=true|false`. Long names such as `svd-calibrator` are normalized.

## Quantization

`--quantize-config` — the first bare entry selects the transformer type; a
`text:<type>` or `text_encoder:<type>` component selects the primary text encoder. Omitting the
transformer type means `float8_per_row`. A `vae:` component is rejected.

| Key | Meaning |
|---|---|
| `quant_type` | `float8_per_row` (default), `float8_per_tensor`, `float8_per_block`, `int8_per_row`, `int8_per_tensor`, `nvfp4`, `mxfp4_weight_only`, `svdq_int4_r{32,64,128,256}_dq`, `svdq_nvfp4_r{32,64,128,256}_dq`, `svdq_fp8_r{32,64,128}_dq`, `svdq_w4a8_*`, `svdq_w6a6_*`, `svdq_fp6_*`, `svdq_w1a4_*`, `svdq_w2a4_*`, `svdq_w3a4_*`, ... |
| `backend` | `auto` (default), `torchao`, `cache_dit` |
| `regional_quantize` | Per-region quantization switch |
| `per_tensor_fallback` | Fallback unsupported layers to FP8 per-tensor |
| `exclude_layers` | `+`-separated substrings to skip; omit = defaults (`embedder,embed,modulation,mod`), empty (`exclude_layers=`) = no user exclusions, non-empty = defaults + extras; replay without it inherits the plan report's exact list; model-specific hooks still apply |
| `text`, `text_encoder` | `true` (reuse the transformer type) or a separate text-encoder quant type |
| `verbose` | Per-layer logging |
| `fp8_fused_mlp`, `fp4_fused_mlp` | Fused MLP epilogues |
| `mxfp4_quantize_device` | `auto` (default), `cpu`, `cuda` |
| `precision_plan` | `pattern1:type1+pattern2:type2` (or a YAML mapping); `+`-separated because `,` separates top-level entries; applies even with `regional_quantize=false`; `bf16` rejected (use `exclude_layers`) |
| `observer` | `true`/`false` or `key=value` pairs joined by `+` over `enabled`, `json_path`, `max_steps`, `keep_refs_on_gpu` (e.g. `observer=enabled=true+json_path=./obs.json+max_steps=4`) |
| `auto_precision` | Auto mixed-precision planner: `policy=fixed_role` or `policy=replay` (implied by `plan_path`), plus `high_quant_type`, `budget_ratio`, `budget_scope`, `plan_path`; requires explicit `quant_type`, `backend=cache_dit` and a native FP8/NVFP4 type; exclusive with `precision_plan`/`observer`; `policy=observer`/`policy=gradient`, `calibration_fn`, `allocator`, `score_aggregation` and gradient-only keys are Python-only; `enabled=false` may stand alone; paths containing `,`/`+` go in a launch YAML mapping |

Convenience aliases: `float8`/`fp8` = `float8_per_row`; append `torchao` or `cache_dit` to pick the
backend (`float8,cache_dit`, `nvfp4,cache_dit`); `SVDQ,rank=32` = `svdq_nvfp4_r32_dq` on sm120,
else `svdq_int4_r32_dq`; `text:float8_wo` = `float8_weight_only`.

`--svdq-config` — only with an `svdq_*` `quant_type`.

`--explain-quant-plan` (see Diagnostics) writes a read-only audit report of the native
`precision_plan` selection (per-type layer counts, per-pattern effective/excluded/filtered/
overridden/unsupported matches, zero-match patterns, small-GEMM advisory, hardware notes) to
`quant_plan_report.json` next to `--save-path` before quantizing, then continues the normal run.

| Key | Meaning |
|---|---|
| `runtime_kernel` | `native` (default), `cute`, `flashinfer`, `flashinfer+cute-dsl`, `flashinfer+cutlass-sm120` |
| `lora_layout` | `native` or `row_major`; `row_major` requires `runtime_kernel=cute` |
| `smooth_strategy` | `identity` (default), `activation`, `weight`, `weight_inv`, `few_shot` |
| `calibrate_precision` | `low` (default), `medium`, `high` |
| `few_shot_steps`, `few_shot_relax_factor`, `few_shot_relax_top_ratio`, `few_shot_relax_strategy`, `few_shot_auto_compile` | Few-shot DQ controls |
| `fused_mlp` | Fuse GELU/SwiGLU epilogues |
| `quantize_device` | Device for SVD/packing math |
| `streaming`, `activation_buffer_flush_sample_count`, `activation_buffer_flush_cpu_bytes` | Streaming calibration (online SVDQ activation-buffer streaming, unrelated to CLI `--streaming` checkpoint conversion) |
| `calibration_spans_path` | Path to a precomputed calibration-span sidecar directory for SVDQ PTQ (mutually exclusive with `calibrate_fn` in Python; enables sidecar-based PTQ in `cache-dit-convert --streaming`; stripped from serialized config/manifest snapshots). Not for generate/serve online PTQ. |
| `svd_refine_iters`, `packed_a4_stages`, `packed_a4_inner_group` | Packed-A4 controls |

SVDQ layerwise enable, placement and transfer keys (`layerwise_offload`, `async_transfer`,
`transfer_buckets`, `persistent_*`, `offload_quantized_layers_to_cpu`,
`defer_move_to_execution_device`) are invalid here; write them in `--offload-config 'svdq,...'`.

## Attention and communication

`--attn-config` — `type` can be the first bare entry. Backends:
`flash`, `flash_varlen`, `_flash_3`, `native`, `_native_cudnn`, `_sdpa_cudnn`, `sage`, `sage3`,
`sol_attn`, `ffpa`, `ffpa_fp8`, `ffpa_fp4`, `ffpa_fp8_per_block`, `_native_npu`, `_npu_fia`,
`_mindiesd_laser`.

The `ffpa` family also accepts `bits` in place of the concrete backend: `bits=16` → `ffpa`
(fp16/bf16), `bits=8` → `ffpa_fp8`, `bits=4` → `ffpa_fp4`, and the keys after `bits` follow the
selected family (`'ffpa,bits=8,fp8_hadamard=true'`). `bits` is only valid with `type=ffpa`;
`ffpa_fp8_per_block` keeps its full name.

| Backend | Extra keys |
|---|---|
| `sol_attn` | `tau`, `thresh_type=diag\|exact`, `strict`, `sink_tokens` |
| `ffpa` (or `ffpa,bits=16`) | `hybrid`, `hybrid_n_early` |
| `ffpa_fp8` (or `ffpa,bits=8`), `ffpa_fp8_per_block` | `hybrid`, `hybrid_n_early`, `fp8_hadamard`, `fp8_smooth_v` |
| `ffpa_fp4` (or `ffpa,bits=4`) | `hybrid`, `hybrid_n_early`, `fp4_hadamard`, `fp4_pv_mm_type=fp4\|fp8`, `fp4_smooth_v` |

`--quant-communicate-config` (short alias `--quant-comm-config`; the legacy
`--quant-communicate-params` / `--quant-comm-params` spellings are hidden compatibility aliases) —
requires Ulysses `> 1`.

| Key | Default | Meaning |
|---|---|---|
| `bits` | 8 | `8`, `6`, or `4` |
| `quant_type` | `per_group_16` | `per_token`, `per_group_16`, `per_group_32`; FP4 only supports G16 |
| `quantize_k` | True | Quantize K in addition to Q/V/O |

## Parallelism

`--parallel-config` — degrees multiply to the number of processes.

| Key | Default | Meaning |
|---|---|---|
| `ulysses` | 1 | Ulysses context parallel degree |
| `ring` | 1 | Ring context parallel degree |
| `tp` | 1 | Tensor parallel degree |
| `vae` | False | Add the VAE to the parallel modules |
| `text` | False | Add the text encoder (TE-P) |
| `controlnet` | False | Add ControlNet |
| `local_weight_shards` | False | Initialize supported MiniMax-H3 video TP and Qwen3-VL TE-P weights from CPU slices |
| `tp_overlap` | False | SM120 rowwise GEMM + PCIe AllReduce overlap (requires `tp=2` or `tp=4`, native FP8 `backend=cache_dit` / checkpoint, `svdq_fp8_*`, or BF16 `RowwiseParallel`; incompatible with `bitsandbytes_4bit`) |
| `ulysses_anything` | False | Uneven Ulysses split (UAA) |
| `ulysses_async` | False | Async Ulysses |
| `ring_rotate_method` | `p2p` | `p2p` or `allgather` |
| `ring_convert_to_fp32` | True | Keep Ring rotation in fp32 |

Component keys are modifiers: a value with only `vae=true`, `text=true`, `controlnet=true` or
`ulysses_anything=true` builds no parallel config and is a silent no-op. Degree-1 axes are omitted.

`--launcher` accepts `auto`, `ray`, and `local`. On CUDA, `auto` prefers Ray when installed. On
Ascend, `auto` and `local` start local workers, and `ray` is unavailable for multi-NPU generation.
CLI auto-launch reads degrees from `--parallel-config` or the `parallel` section
of `--launch-config`. Set `local_weight_shards=true` in the same `--parallel-config` value, or under
`parallel` in the launch YAML; it requires `tp > 1` or `text=true` with an active degree.
`tp_overlap=true` requires `tp=2` or `tp=4` (including hybrid CP+TP) and supports `--launcher auto/ray/local`, `torchrun`, and Ray serve (peer GPUs stay visible in `CUDA_VISIBLE_DEVICES`).
[Multi-GPU examples](../../../../docs/EXAMPLES.md#multi-gpu)

## Offload

`--offload-config` selects exactly one mode. `layerwise` and `svdq` default to
`async_transfer=true` and `transfer_buckets=4`.

```bash
--offload-config 'layerwise,async_transfer=true,transfer_buckets=4'
--quantize-config 'svdq_nvfp4_r32_dq' --svdq-config 'smooth_strategy=few_shot' --offload-config 'svdq'
--offload-config 'cpu_offload'
--offload-config 'sequential_cpu_offload'
--offload-config 'adaln_host'
--offload-config 'adaln_online'
--offload-config 'device_map'
```

| Mode | Meaning |
|---|---|
| `layerwise` | cache-dit generic component layerwise offload; set `text=true` to include the primary text encoder |
| `svdq` | SVDQ few-shot layerwise collection and placement |
| `cpu_offload` | diffusers model CPU offload |
| `sequential_cpu_offload` | diffusers sequential CPU offload |
| `adaln_host` / `adaln_host_residency` | Keep the transformer resident, stream AdaLN tables |
| `adaln_online` | Precompute AdaLN tables for a fixed grid and park projections on the host |
| `device_map` | Balanced multi-GPU device map |

`svdq` is a distinct mode because SVDQ few-shot quantization materializes weights at runtime: the
quantization controller must own CPU placement, the deferred execution-device move, and the temporary
layerwise offload active during the current forward. `--offload-config svdq` therefore implies
`layerwise_offload=true` and `offload_quantized_layers_to_cpu=true` (plus optional placement keys such
as `defer_move_to_execution_device`), while `--svdq-config` keeps only algorithm choices. It requires
an `svdq_*` transformer type and cannot be combined with another offload mode.

Layerwise and SVDQ keys:

| Key | Default | Meaning |
|---|---|---|
| `async_transfer` | True | Stream-based async transfer |
| `transfer_buckets` | 4 | Prefetch depth hint |
| `prefetch_limit` | False | Future-prefetch target cap |
| `max_copy_streams` | auto | Async copy-stream cap |
| `max_inflight_prefetch_bytes` | unlimited | Residency budget (`512MiB`, `4GiB`, ...) |
| `persistent_buckets` | 0 | Targets kept resident for the handle lifetime |
| `persistent_bins` | 1 | Distribution bins for persistent targets |
| `text`, `text_async_transfer`, `text_transfer_buckets`, ... | inherit | Per-text-encoder overrides; only `layerwise` |
| `offload_quantized_layers_to_cpu`, `defer_move_to_execution_device` | mode-dependent | SVDQ placement; only `svdq` |

## Compile and graphs

`--compile-config` is the documented compile interface. Use it for every
component, including transformer-only compilation:

| Form | Meaning |
|---|---|
| `--compile-config 'transformer,vae'` | Compile transformer repeated blocks + VAE encoder/decoder |
| `--compile-config 'transformer,repeated_blocks=false'` | Full-module transformer compile |
| `--compile-config 'transformer,dynamic=true'` | Dynamic shapes (explicit opt-in) |
| `--compile-config 'transformer,cuda_graph=true'` | CUDA Graph; requires `repeated_blocks=false` |
| `--compile-config 'transformer,full_graph=true'` | Full graph; incompatible with graph breaks |
| `--compile-config 'transformer,max_autotune=true'` | Inductor max-autotune mode |

The VAE defaults to static graphs and disables Inductor coordinate-descent tuning locally; it follows
`dynamic=true` only when explicitly configured. `adaln_host` rejects CUDA Graph and full graph while
the AdaLN tables are actually streamed (no transformer quantization and no `tp`).

## Diagnostics and memory

| Flag | Default | Meaning |
|---|---|---|
| `--cache-summary`, `--summary` | False | Log cache summary |
| `--track-memory`, `--mem` | False | Report peak GPU memory |
| `--profile` | False | Enable `torch.profiler` |
| `--profile-name` | None | Profile session name |
| `--profile-dir` | None | Output directory |
| `--profile-activities` | `CPU GPU` | Any of `CPU`, `GPU`, `MEM` |
| `--profile-with-stack` | True | Record stacks |
| `--profile-record-shapes` | True | Record tensor shapes |
| `--explain-quant-plan` | False | Write a read-only audit report of the native `precision_plan` selection to `quant_plan_report.json` next to `--save-path` (or cwd) before quantizing, then continue the run; requires `--quantize-config` with native `cache_dit` FP8/NVFP4 quantization (rejects `auto_precision`/TorchAO/SVDQ/MXFP4/FP6) |
| `--disable-fuse-lora` | False | Skip `fuse_lora` even when LoRA weights are given |

## `cache_dit.serve`

```bash
python3 -m cache_dit.serve [task] [model] [generate options] [server options]
cache-dit-serve [task] [model] [generate options] [server options]
```

`serve` accepts all common generate options and adds:

| Flag | Default | Meaning |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8000` | HTTP listen address |
| `--served-model-name` | Registered model name | Model id in `/v1/models` |
| `--output-dir` | `./outputs/serve` | Generated image/video directory |
| `--api-key` | `$CACHE_DIT_API_KEY` | Optional bearer token; `/health` remains public |
| `--max-image-mb` | `20` | Upload size limit per image |
| `--public-url` | Request base URL | URL prefix behind a reverse proxy |
| `--max-queue-depth` | None | Maximum active (queued or running) video jobs; extra video create requests return HTTP 429 |
| `--request-timeout` | None | Maximum seconds to wait for the single execution slot (queue wait, not total generation time); timed-out requests return HTTP 504 |
| `--shutdown-grace-timeout` | `5.0` | Seconds to wait for running video jobs during shutdown before cancelling them |
| `--max-history` | `256` | Completed/failed video jobs and generated image records kept in memory before the oldest are evicted |
| `--executor {ray}` | `ray` | Execution backend; only Ray is supported |
| `--ray-address` | None | Existing Ray cluster address |
| `--ray-runtime-env` | None | JSON object forwarded to `ray.init` |
| `--ray-transfer-backend` | `auto` | `auto`, `save_pretrained`, `from_pretrained`, `object_store` |

Endpoints:

| Endpoint | Meaning |
|---|---|
| `POST /v1/images/generations`, `POST /v1/images/edits` | T2I JSON and multipart image editing |
| `GET /v1/images/{id}/content` | Download an image returned as a URL |
| `POST /v1/videos`, `GET /v1/videos`, `GET /v1/videos/{id}` | Create/list/poll video jobs |
| `GET /v1/videos/{id}/content?variant=video`, `DELETE /v1/videos/{id}` | Download/delete a completed job |
| `GET /v1/models`, `GET /v1/models/{id}`, `GET /health`, `GET /docs` | Metadata, health, schema |

Image requests accept `prompt`, `size`, `seed`, `num_inference_steps`, `guidance_scale`,
`true_cfg_scale`, `negative_prompt`, `response_format`, `output_format`, and `n`; edits add repeatable
`image` and optional `mask`. Video requests accept `prompt`, `seconds` or `num_frames`, `size`, `fps`,
`seed`, `num_inference_steps`, `guidance_scale`, `true_cfg_scale`, and `negative_prompt`.

Single-GPU serving uses one Ray actor through `ray_allow_single_worker=True`; multi-GPU uses one actor
per rank. Component compile settings map to `ray_compile_*`, worker-local text-encoder quantization and
offload settings map to serializable `ray_*` fields, and component names map to
`extra_parallel_modules`; the driver never serializes component modules into the config.

For `--ray-device npu` in generate or serve, use BF16 source weights for text-to-image
or `flux2_klein_4b_edit` on one Ray worker and
at least one warmup (`--warmup 1`). `--quantize-config w8a8_npu` enables online MindIE-SD W8A8
with the default Ray transfer backend. Pre-quantized checkpoints and parallel execution are
rejected. Set `ASCEND_RT_VISIBLE_DEVICES` before starting Ray on the node hosting the worker.
The worker binds its assigned card as local `npu:0` and defaults to CPU random generators.
In generate, use the default launcher or `--launcher ray` and `--repeat >= 1`.
See the [offline recipe](../SKILL.md#22-ascend-单-npu-离线生成与编辑) and
[HTTP recipe](../SKILL.md#34-ascend-单-npu-生成与编辑).

Serve rejects CUDA Graph, full graph, transformer/text/controlnet dynamic compile, max-autotune,
disabling regional compile, device-map, and profiler/memory tracking. VAE tiling/slicing cannot be
combined with VAE parallelism, and AdaLN cannot be combined with SVDQ few-shot layerwise offload.

## `cache-dit-convert`

```bash
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-fp8 \
  --quantize-config 'float8_per_row,text:float8_weight_only'

# In-place mode for a source checkpoint that is too large to copy
python3 -m cache_dit.convert /path/to/MiniMax-H3 --workflow t2va \
  --save-dir /path/to/MiniMax-H3 \
  --quantize-config 'nvfp4,text:float8_weight_only'
```

| Flag | Required | Default | Meaning |
|---|---|---|---|
| `MODEL_DIR` (positional) | Yes | — | Float pipeline directory or Hub id |
| `--save-dir` | Yes | — | Empty copy destination, or `MODEL_DIR` for in-place quantization; nested paths are rejected |
| `--quantize-config` | Yes | — | Transformer and optional text-encoder types, with the generate grammar |
| `--workflow` | ModularPipeline only | None | Modular workflow, e.g. `t2va`; rejected for ordinary pipelines |
| `--torch-dtype {float16,bfloat16,float32}` | No | `bfloat16` | Pipeline load dtype |
| `--device` | No | `cuda` | Quantization device |
| `--svdq-config` | No | None | SVDQ algorithm `k=v` options (pass `calibration_spans_path=<dir>` for streaming PTQ) |
| `--streaming` | No | False | Bounded-memory journal-backed streaming conversion; SVDQ PTQ requires `calibration_spans_path` |
| `--resume` | No | False | Resume a `--streaming` conversion after journal/digest validation |
| `--verbose` | No | False | Detailed quantization logs |

Supported: TorchAO `float8_per_row/per_tensor/per_block/weight_only`, `nvfp4`, and
`nvfp4_weight_only`; native FP8/NVFP4 with `backend=cache_dit`; SVDQ `_dq`, plus SVDQ PTQ under
`--streaming` with `--svdq-config 'calibration_spans_path=<dir>'` (`tp_path="none"` for TP1, no TP or
`--parallel-config tp=1`; `tp_path="native"` matching `tp=N>1`; never `tp_path="legacy"`). Non-streaming
conversion and PTQ without `calibration_spans_path` are rejected, as are TorchAO INT8/INT4, MXFP4 and
few-shot. `generate`/`serve` still reject SVDQ PTQ names before model load and direct users to
`cache-dit-convert --streaming`; a loaded streaming PTQ checkpoint runs without the sidecar
directory. SVDQ FP8/W4A8/W1A4/W2A4/W3A4 require BF16.
`--model-path` and `--quant-type` are deprecated aliases.

`cache-dit-convert` is independent of generate acceleration flags. With a different `--save-dir`, it
checks disk space, copies the complete source tree, verifies every copied source file byte-for-byte,
and then removes only the copied float weights of quantized components. With `--save-dir MODEL_DIR`,
it leaves every source file untouched and adds only `cache_dit_quant/` plus the root
`quant_manifest.json`; in-place mode therefore increases total disk usage. Both modes store quantized
configs and weights under `cache_dit_quant/<component>/`. Pass the resulting directory directly to
generate or serve without another `--quantize-config`; `source_model` is selection/provenance metadata
only. Native FP8/NVFP4 and TorchAO checkpoints support TP/CP+TP by re-quantizing local shards after
the plan. Pre-quantized pipelines reject LoRA fusion and
balanced device maps. Only SVDQ `runtime_kernel` and `lora_layout` are runtime overrides.

## Removed forms

Do not use: `--cache`, `--Fn`, `--Bn`, `--rdt`, `--parallel`, `--parallel-type`, `--parallel-vae`,
`--parallel-text`, `--parallel-controlnet`, `--ulysses-anything`, `--uaa`, `--ulysses-async`,
`--uaqkv`, `--ring-rotate-method`, `--rotate`, `--ring-no-convert-to-fp32`, `--no-fp32`,
`--quantize`, `--q`, `--quantize-type`, `--quantize-backend`, `--attn`, `--calibrator`,
`--taylorseer`, `--dmd`, `--foca`, `--svd`, `--hicache`, `--steps-mask`, `--mask-policy`,
`--steps`, `--height`, `--width`, `--num-frames`, `--seed`, `--negative-prompt`,
`--extra-input-kwargs`, `--generator-device`, `--cpu-offload`, `--sequential-cpu-offload`,
`--module-layerwise-cpu-offload`, `--layerwise-offload`, `--adaln-host-residency`, `--adaln-online`,
`--device-map-balance`, `--compile-vae`, `--compile-text-encoder`, `--compile-controlnet`,
`--cuda-graph`, `--compile-full-graph`, `--force-compile-dynamic`, `--max-autotune`,
`--disable-compile-repeated-blocks`, `--vae-tiling`, `--vae-slicing`, `--ray-use-compile`,
`--disable-per-row`, and `--config`.

They are covered by the `--xxx-config` lists above. The convert CLI still
accepts `--model-path` and `--quant-type` as deprecated aliases for positional `MODEL_DIR` and
`--quantize-config`.
