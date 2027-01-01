# Unified Cache APIs

<div id="unified"></div>  

## Cache-DiT Cache Runtime

The **Unified Cache APIs** share one assembly and context runtime across two execution engines. Registered or manual **<span style="color:#c77dff;">BlockAdapter</span>** instances and **<span style="color:#c77dff;">AutoBlockAdapter</span>** provide block metadata, including the `ForwardPattern` I/O abstraction consumed by both engines. **Cache V1** temporarily collapses each block stack into a unified wrapper, while **Cache V2** dispatches every physical block and preserves the stock transformer loop. AutoCache defaults to V2; non-auto cache defaults to V1 unless a mode is selected explicitly.

**V1 and V2 are long-term coexisting execution engines, not a replacement or deprecation path.** Existing V1 adapters and lowering passes remain supported. New model cache integrations should generally prefer V2's per-block dispatch when its contract can safely represent the model, because preserving the stock loop avoids duplicating model-specific loop logic in a legacy lowering pass. This development preference does not change the non-auto runtime default or require existing V1 integrations to migrate.

![Cache-DiT Cache Runtime architecture](../assets/cache_runtime_architecture.png)

## Cache Acceleration with One-line Code

In most cases, you only need to call **one-line** of code, that is <span style="color:#c77dff;">enable_cache</span>. After this API is called, you just need to call the pipe as normal. The `pipe` param can be **any** Diffusion Pipeline. Please refer to [Qwen-Image](https://github.com/vipshop/cache-dit/blob/main/examples/run_qwen_image.py) as an example. 

```python
import cache_dit
from diffusers import DiffusionPipeline 

# Can be any diffusion pipeline
pipe = DiffusionPipeline.from_pretrained("Qwen/Qwen-Image")
# One-line code with default cache options.
cache_dit.enable_cache(pipe) 
# Just call the pipe as normal.
output = pipe(...)
# Disable cache and run original pipe.
cache_dit.disable_cache(pipe)
```

- `cache_type` keyword argument: accepts `cache_dit.CacheType` (`DBCache` or `NONE`) or a case-insensitive string alias (`"DBCache"`, `"none"`, `"NO_CACHE"`, etc.) to select the cache family without constructing a `DBCacheConfig`. Passing `cache_type="NONE"` skips enabling cache on this call without blocking other optimization configs (`parallelism_config`, `attention_backend`, `quantize_config`); it does not disable an already-cached target (use `disable_cache` for that) and does not normalize a `BlockAdapter` by itself. Unknown values, or combining `cache_type="NONE"` with `mode`, a `DBCache` `cache_config`, `calibrator_config`, `params_modifiers`, `auto=True`, deprecated cache or TaylorSeer kwargs, or `residual_motion_scheduler` raise `ValueError`. Passing `cache_type="DBCache"` enables DBCache (creating a default `DBCacheConfig` if needed). `DBCacheConfig(cache_type=CacheType.NONE)` itself still raises `ValueError` (`Unsupported cache_type`).

## Per-Block Cache Dispatch (mode: v2)

For design details, runtime architecture, pass lifecycles and the full coverage matrix, see [Per-block Cache V2](./CACHE_API_V2.md).

`DBCacheConfig(mode="v2")` selects the per-block scheduler. Registered/manual adapters without
`auto=True` default to v1 (`mode="v1"`, or the alias `"stacks"`); auto cache defaults to v2 when
the mode is omitted. `"block"` is an alias for `"v2"`. V1 still applies its legacy normalization
passes through the `caching.v1.lowering` compatibility layer to fit the collapsed stack wrapper.
V2 never applies a v1 lowering pass and never silently falls back to v1: it applies registered
normalized-v2 passes first, then wraps each physical block while preserving the stock
`transformer.forward`, block-loop order, per-layer KV lookup, conditional branches and
module/state-dict layout. A parallel planner for an unnormalized stock model may still install a
legacy PatchFunctor itself; v2 accepts that planner rewrite because it wraps the block callables
left in place. For normalized models, planners install a versioned parallel normalization pass
instead. A normalization pass can rewrite the model irreversibly: `disable_cache` alone cannot
restore the pre-pass forward, so create a fresh model if you need the original surface back.

```python
import cache_dit
from cache_dit import DBCacheConfig

cache_dit.enable_cache(
  pipe,
  cache_config=DBCacheConfig(
    mode="v2",
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    residual_diff_threshold=0.12,
  ),
)
output = pipe(...)
```

V2 supports DBCache, ordinary transformer compilation and the existing cache lifecycle. It shares
CP residual handling with v1 and preserves offload `_old_forward` wrapping. Keep the standard
enable-before-offload ordering so an external forward wrapper cannot hide positional contract
inputs. SoftCache's padded transformer-level calls are unsupported; the CLI explicitly rejects
full-graph compilation and CUDA Graph. Use the registered adapter when a model declares normalized
v2 semantics or a legacy v1 normalization pass: its normalized surface and internal `V2Contract`
capture stock stream names, forced/auxiliary passes and parallel axes that generic automatic
probing cannot infer safely. All 18 legacy functor families now have registered normalized-v2
surfaces: 17 are auto-attached to their adapters by exact target and Qwen-Image 2.1 selects its
opt-in `qwen_image21.cp` surface from requested parallel axes or an existing normalization record.
`tools/v2_adapter_audit.py` reports the registered recipes and every surface with a forced
full-compute input, KV mode or auxiliary policy (`build_report()` returns the same report dict).
Registry prefix-order invariants, clean import health, and the exact set of surfaces with forced
policies are pinned by CI tests in `tests/api/test_block_adapter_register_owned.py`.

Functional coverage does not imply a cache hit on every pass. A loop update outside a block call
must not be applied a different number of times after blocks are skipped. V2 therefore computes
control/KV-writing/STG passes in full and reports them through `forced_compute_passes`: one count
per whole transformer pass (not per block) that the contract gate forces to full computation,
including forced denoising and auxiliary passes (`auxiliary_inputs`, auxiliary KV modes, and
auxiliary-geometry changes). The counter is cumulative across repeated runs
until the context is reset, and zero `cached_steps` on those passes is intentional, not a cache
miss or an acceleration claim. For example, a Qwen-Image 2.1 run contributes two forced passes per
run for the `extract` KV pass and the first `cached` pass that refreshes residual history.

| Model family | V2 behavior on the normalized surface |
|---|---|
| DiT | `dit.v2`: ordinary passes cache normally; CP Ulysses/Ring only. |
| Flux / Chroma | `flux.v2` / `chroma.v2`: ordinary passes cache; passes carrying ControlNet block or single-block samples compute fully; CP Ulysses/Ring + TP. |
| Cosmos3-Omni | `cosmos3.v2`: caches the denoised `gen_seq` stream and the `und_seq` encoder stream with their stock output order; no parallel planner. |
| HiDream | `hidream.v2`: loop-lift normalization makes ordinary passes cache normally (`cached_steps > 0`); no full-compute fallback or parallel planner. |
| HunyuanDiT | `hunyuan_dit.v2`: ordinary passes cache; ControlNet sample passes compute fully; TP only. |
| QwenImage-ControlNet | `qwen_image_controlnet.v2`: passes without ControlNet samples cache; sample-carrying passes compute fully; CP Ulysses + TP. |
| QwenImage21 | `qwen_image21.cp`: ordinary and prefix-KV passes cache; `extract` and the first `cached` pass for a prefix compute fully; parallel axes `cp_ulysses` + `tp` (no ring). |
| WanVACE | `wan_vace.v2`: layer-indexed control hints let passes cache normally while each hint is applied once; CP Ulysses/Ring + TP. |
| WanAnimate2 | `wan_animate_2.v2`: sampled passes cache with CFG-stable layer-9 skips; reference `extract` is auxiliary full compute; `wan_animate_2.cp` is required for CP Ulysses (`cp_ulysses` + `tp`, no ring). |
| LTX2 / Echo | `ltx2.v2`: video and audio streams cache together; STG, modality-isolation and changed-coordinate tile passes are auxiliary full compute; CP Ulysses/Ring + TP. |
| BriaFibo | `bria_fibo.v2`: loop-lift pass folds per-layer text projections into explicit block forwards, so ordinary passes cache normally; CP Ulysses + TP. |
| BriaFibo2 | `bria_fibo2.v2`: caches `x` while the stock loop preserves each injection layer's text bundle; CP Ulysses + TP. |
| MotifVideo | `motif_video.v2`: every non-empty stock block group caches through shared, unregistered `ModuleList` slices; `motif_video.cp` is required for CP Ulysses (`cp_ulysses` + `tp`, no ring). |
| ZImage-ControlNet | `zimage_controlnet.v2`: ordinary ZImage passes cache; ControlNet sample passes compute fully; CP Ulysses/Ring + TP. |
| GLM-Image | `glm_image.v2`: KV `write` computes every layer; the first `read` refreshes residual history, then read/skip branches can cache; TP only. |
| Ernie-Image | `ernie_image.v2`: caches the stock hidden-only `x` stream; CP Ulysses + TP. |
| SANA-WM stage 1 | Caches the stock `x` stream with all positional conditioning left in the original loop; CP structurally refused, TP supported. |
| SANA-WM-Refiner | `sana_wm_refiner.v2`: `inject` passes cache; pre/post-RoPE captures compute fully and chunk-boundary reads refresh history; no CP/TP. |

Multi-rank execution of the normalized parallel surfaces other than FLUX.1-dev and Qwen-Image 2.1
(including WanAnimate2, MotifVideo, ZImage-ControlNet, DiT and the ControlNet/auxiliary variants)
is covered by contract and CPU tests but is not verified with real weights yet.

The API regression suite exercises all 18 concrete v1 normalization-pass families with real tiny
diffusers classes and random CPU weights. It requires no checkpoint or network access, checks
`mc=0` against stock outputs, verifies real dispatch/compute/cache counters, validates each
registered surface's explicit parallel axes and scheduling-field precedence, and spies that v2
applies no v1 lowering pass while a fresh v1 instance still applies its normalization pass. See
`tests/api/test_cache_v2*.py`. `test_cache_v2_normalized_passes.py` covers the normalized surface
contract/lifecycle for every family, `mc=0` and hit checks for the families driven through the
basic/stream/state harness, `auto=True` eager/deferred probes (including canonicalizing surfaces),
and the legacy-pass-to-surface binding; the kv harness supplies the remaining family behavior.

## AutoBlockAdapter

But in some cases, you may have a **modified** Diffusion Pipeline or Transformer that is not located in the diffusers library or not officially supported by **cache-dit** at this time. **<span style="color:#c77dff;">AutoBlockAdapter</span>** can help you solve this problems: it discovers the block stacks **and** the `ForwardPattern` by probing the transformer, so neither `blocks` nor `forward_pattern` has to be supplied.

It reads the real I/O contract off the observed block calls, which is why it gets models right that signature inspection gets wrong: a block may annotate a tuple return while its forward returns a single tensor, and a signature cannot say which output carries the hidden states.

### Deferred probing (default)

The probe needs the transformer's real inputs, which only exist once the pipeline runs. So by default nothing is probed at `enable_cache` time: the first inference starts a capture run that executes the pipeline front half and stops in the transformer's forward pre-hook, before any denoising step. The cache is wired and the real inference then runs the whole pipeline again.

The first inference pays the pipeline front half twice: the aborted capture run encodes the
prompt, samples the initial latents and calls `scheduler.set_timesteps` once, and the real
inference then sets the timesteps again and runs the full denoising loop. The loop itself
executes exactly once, while the probe adds one separate transformer forward outside that loop
(the capture run stops in the transformer's forward pre-hook before any denoising step).
First-inference latency therefore includes one extra text-encoder / front-half pass, so measure
steady-state latency from the second call on. The probe runs under `torch.random.fork_rng` and
restores any `torch.Generator` the caller passed (including a list of them), so the duplicated
sampling draws the same latents and does not shift the caller's random stream.

![AutoBlockAdapter deferred cache adaptation and automatic forward-pattern recognition](../assets/auto_block_adapter.png)

The figure separates **one-time adaptation** from **steady-state inference**. The probe turns observed stack order and tensor data flow into the same `blocks`, `blocks_name`, and `forward_pattern` metadata used by a handwritten adapter. Cache installation and deferred compilation happen only after this metadata exists; later calls reuse it without probing again.

```python
import cache_dit
from cache_dit import AutoBlockAdapter, DBCacheConfig

cache_config = DBCacheConfig(Fn_compute_blocks=1, Bn_compute_blocks=1)

# 1. Pass the adapter directly.
cache_dit.enable_cache(AutoBlockAdapter(pipe=pipe), cache_config=cache_config)
pipe(prompt="a photo of a cat", num_inference_steps=20)   # probes here, then caches

# 2. Or let enable_cache build it. This bypasses the adapter registry.
cache_dit.enable_cache(pipe, cache_config=cache_config, auto=True)
pipe(prompt="a photo of a cat", num_inference_steps=20)
```

> **Experimental.** Automatic adaptation logs a warning on the first inference. Check the output quality; if it is off, set a `BlockAdapter` manually.

This is not a wholesale replacement for every registered adapter. Keep the registered/manual adapter
when the model needs a legacy v1 normalization pass to carry model semantics (per-layer state, extra
streams or control hints), needs explicit `V2Contract` declarations, or when its blocks use names
such as `x` / `vis` instead of `hidden_states`. `stacks_policy` only chooses among discoverable
stacks and `min_stack_blocks` only filters them by size; neither can recreate those model-specific
semantics. A pipeline that owns several denoisers
is probed in full, one cache context per denoiser; see the limits below.

### AutoBlockAdapter under cache v2

Auto cache defaults to v2 when `cache_config.mode` is omitted. Registered/manual adapters used
without `auto=True` continue to default to v1. Set `mode="v1"` to opt into the legacy collapsed
stack wrapper and its probe checks. A deferred auto adapter deliberately leaves its mode unresolved
until `enable_cache`, so an explicit v1 request is honored before normalization, probing or
parallelism; it does not irreversibly apply v2 normalization during construction.

`auto=True` bypasses the adapter registry, so `AutoBlockAdapter` recovers the registered
`v2_contract` / `v2_normalization` for v2. Before probing or applying parallelism it resolves the
registered adapter (using the requested parallel axes when known), applies the registered
`NormalizationRecipe` to the transformer, and keeps the resulting normalized surface for the probe.
When a custom pipeline name has no registered prefix, the transformer family supplies the contract;
a heterogeneous multi-denoiser pipeline keeps the probed default instead of borrowing one family's
contract. Once the probe has described the loop, it adopts the contract only when its stream names match the
block inputs the probe observed. A registered `hidden_name="x"`, a registered `encoder_name` that
names an input the probe did not observe, or `encoder_name=None` on a loop the probe saw as
two-stream describes a different loop than the one just probed, so adopting it would bind the wrong
stream: that case raises instead. A hidden-only loop pattern (`Forward_H_only`, such as
Qwen-Image 2.1's blocks) never reads `encoder_name`, so the default contract's encoder name is not
treated as a conflict there, and an explicit `encoder_name=None` is adopted as-is. A contract passed
to the constructor, or carried by `BlockAdapter(auto=True)`, keeps its own fields and recipe. When
the registered adapter has a normalized surface, that surface is merged into the explicit contract
only if it is compatible; a conflict is fail-closed for models that require a normalized surface
and otherwise keeps the explicit contract with a warning. The effective contract's stream names are
always checked against the loop the probe observed.
The registered `patch_functor` is not carried over: v2 never applies it, and v1 would install a
functor picked by class-name prefix onto a model the probe already described.

An eager probe (`probe_now=True`, `probe_inputs=`, `probe_fn=`) also defaults to v2. Pass
`cache_mode="v1"` at construction when the eager probe must enforce the legacy v1 loop-body checks;
asking `enable_cache` for a mode other than the one probed raises.

v2 wraps every block in place and leaves the upstream loop running, so the loop-body work that v1
rejects still executes per block. What v2 cannot reproduce is the value a skipped block hands back:
it replays the reconstructed tensor by identity, so a collection filled per layer and read after
the loop collapses onto one value for every skipped layer. That shape is refused at probe time
(`append`/`extend`/`add`/`update`/`discard` and other mutators, index assignment, `+=`, subscript
aliases such as `slot = buffers["out"]`, block-attribute reads accumulated per layer (attributes a
block assigns or mutates in its methods; construction-time metadata stays static), stack aliases,
indexed `range`/`while` loops, closure consumers and `self.` paths read from another method all
count; tuple targets of `zip`/`enumerate` are mapped to the block position). An
accumulation nobody reads afterwards stays cacheable, which is the support v2 adds over v1.

### Eager probing

Pass `probe_fn` or `probe_inputs` to probe at construction time instead. `probe_fn` drives the pipeline so the pipeline's own logic builds every derived input; the transformer's first forward is captured and the run is aborted right after, so no denoising step executes.

Both forms run caller code that may sample tensors from an explicit `torch.Generator`, which
`torch.random.fork_rng` does not cover. Pass the generators the caller owns as
`probe_generators=[...]` to have the probe restore their state, keeping every later same-seed
generation bit-identical to a run without auto; when you do, generators found directly inside a
`probe_inputs` dict are preserved as well. Without `probe_generators` the caller's generators
keep their advanced state, exactly as before the option existed.

```python
cache_dit.enable_cache(
  AutoBlockAdapter(
    pipe=pipe,
    probe_fn=lambda: pipe(prompt="a photo of a cat", num_inference_steps=2),
  ),
  cache_config=cache_config,
)
```

- `probe_fn`: a zero-argument callable that runs the pipeline far enough to reach the denoising loop.
- `probe_inputs`: a `dict` or a zero-argument callable returning the `transformer.forward` kwargs, for transformer-only use.
- `probe_now=True`: probe at construction time with inputs synthesized from the transformer's signature and config. A required argument with no known rule raises instead of being guessed.
- `probe_fake=False`: run the probe with real tensors. Use this for value-dependent forwards that fake tensors cannot represent (for example, Qwen-Image-2.1 derives `repeat_interleave` lengths from `img_mask`; its registered adapter declares this, so auto probes run with real tensors automatically). The validated 8-GPU MiniMax-H3 serve recipe also uses a real probe. Meta-device weights, attached offload hooks (cache-dit layerwise offload, diffusers CPU offload; placement-only `device_map` hooks stay on the fake path), AdaLN plan caching, quantized linear layers (even partially quantized modules without a root `_is_quantized` flag), and registered adapters declaring `requires_real_probe` force this automatically.
- `stacks_policy`: `"all"` (default) caches every discovered stack above the size guard, or `"longest"` caches only the longest stack without applying that guard. `min_stack_blocks` (default 4, 0 disables) skips short stacks in a multi-stack transformer: MiniMax-H3's 2-block `token_refiner` and Lumina2's refiner stacks stay out because they add noise instead of paying for themselves. The guard only bites under `"all"` when at least one stack reaches the threshold, so models made solely of short stacks are still cached as a whole. The default retains the 4B FLUX.2 variant's 5-block double stream, matching the handwritten adapter. Automatic selection excludes one-block stacks because they have no skippable block; explicit v2 configurations must satisfy `Fn + Bn < N` and are rejected at enable time otherwise. `stacks_policy=longest` is also an escape hatch when the default policy refuses an optional stack the probe never reached. **Cache v2 `Fn`/`Bn` budget**: Python `DBCacheConfig` defaults to `Fn_compute_blocks=8` whereas the CLI defaults to `Fn=1`. When `enable_cache` supplies an effective `(Fn, Bn)` budget for v2 auto (and no `params_modifiers` override `Fn`/`Bn`), stack selection filters out stacks where `Fn < 1`, `Bn < 0` or `Fn + Bn >= N` *before* `min_stack_blocks`: compatible stacks are cached and incompatible ones are reported in `skipped` with a warning giving each skipped stack's `N` and maximum viable `Fn`. Auto never rewrites `Fn`/`Bn`. If every candidate stack is budget-incompatible, auto raises `ValueError` and cleans up probe hooks; if `N - Fn - Bn <= 1` on a selected stack, it warns that at most 1 block can be skipped. When the budget is unknown (an `AutoBlockAdapter` probed before being passed to `enable_cache`) or `params_modifiers` override `Fn`/`Bn`, selection-time budget filtering is skipped and each merged per-stack configuration is validated immediately before v2 installation instead (v2 installation is atomic across stacks: nothing is left installed on failure). v1 auto never applies this budget filter.
- `include_blocks_names` / `exclude_blocks_names`: restrict which discovered stacks are cached, by dotted attribute path (e.g. `mode_blocks.image`). These explicit filters win over the size guard (`min_stack_blocks`), but an explicit `include_blocks_names` stack that violates the known cache v2 `Fn`/`Bn` budget still raises `ValueError` rather than installing a zero-savings stack. On multi-denoiser pipelines these names are matched independently against each denoiser's discovered stacks; names not discovered on a denoiser are reported with the discovered/rejected stack lists for that denoiser (pass an explicit name listed in the rejection report only to acknowledge a stack you intend to leave uncached). FLUX.3 deliberately recomputes its per-modality stacks every step, so exclude them to match the handwritten adapter. `summary()` returns the structured `CacheStats.auto_stack_report` with cached, skipped and rejected stacks, per-transformer labels and reasons. The `transformer` label in `auto_stack_report` is the denoiser **class name**; when a pipeline has more than one denoiser, each entry in `auto_stack_report` also carries `"transformer_path"` with the denoiser's attribute path (for example `"transformer"` or `"transformer_2"`) so same-class dual denoisers can be told apart.

`probe_fake` and `stacks_policy` reach the deferred probe as `enable_cache(..., auto=True, probe_fake=False)` keywords or `--cache-config 'auto=true,probe_fake=false,stacks_policy=all'` keys, with `min_stack_blocks` accepted in both places as well. `probe_fake=False` remains the manual override for other value-dependent forwards; Qwen-Image 2.1 and the offload/AdaLN cases do not need it. CLI stack lists use `+` between dotted names, for example `--cache-config 'auto=true,exclude_blocks_names=mode_blocks.image+mode_blocks.image_cond+txt_mode_blocks'`. All five options are valid constructor arguments. `auto` can only be installed once per pipeline; call `disable_cache` before reconfiguring. A pipeline returns itself, while `BlockAdapter(auto=True)` returns the probed, normalized `AutoBlockAdapter`, so use the return value. If an after-probe callback such as deferred compilation fails, subsequent calls fail with the chained initialization error instead of silently running without the callback; disable and re-enable the cache before retrying.

Passing an already constructed `AutoBlockAdapter` to `enable_cache(..., auto=True)` re-probes it via `from_legacy`; selection options (`include_blocks_names`, `exclude_blocks_names`, `stacks_policy`, `min_stack_blocks`) set on that adapter are preserved unless explicitly passed to `enable_cache`, and if the adapter was constructed with an explicit `cache_mode` that conflicts with the requested cache mode, `enable_cache` raises `ValueError` (same rule as non-auto installation) instead of silently overriding `cache_mode`.

- The probe never falls back to signature inspection and never guesses an ambiguous output order. It runs under `torch.random.fork_rng`, so it leaves the global RNG untouched and same-seed comparisons stay valid. Deferred probing additionally snapshots and restores every explicit `torch.Generator` the caller passed; an eager probe does the same for the generators listed in `probe_generators=[...]` (including generators found inside the `probe_inputs` container once that option is used), while without it an eager probe leaves a caller generator advanced. Anything the probe cannot describe raises with the stack name and the reason.
- Limits: the block forward must declare a literal `hidden_states` parameter. `forward(x, y, ...)` is rejected during stack discovery even when `x` is semantically the main stream; use a manual `BlockAdapter` for that contract. A pipeline with no `transformer` / `transformer_ref` raises, because there is nothing to probe. A pipeline that owns several denoisers (`transformer` + `transformer_2`, as Wan 2.2 does) is probed in full: every denoiser gets its own block stacks and its own cache context, and a denoiser the probe cannot describe raises rather than leaving that half of the model uncached. The probe runs each denoiser with the inputs captured from the first one the pipeline calls, so a staged pipeline does not have to run past its boundary to be adapted.
- Loop-semantic family limits: WanVACE's default `stacks_policy="all"` also discovers `vace_blocks` and refuses them as loop-body accumulation, so pass `stacks_policy="longest"` or `exclude_blocks_names=["vace_blocks"]` to cache `blocks`; MotifVideo's shared sliced `single_transformer_blocks` and QwenImage-ControlNet's loop residuals fail closed at probe time (use the registered adapter); SANA-WM stage 1 has no registered surface and needs an explicit `V2Contract(hidden_name="x", encoder_name=None)`.

### Manual configuration

When you already know the block list and the pattern, set them directly with **<span style="color:#c77dff;">BlockAdapter</span>**. Please refer to [🔥Transformer-only example](https://github.com/vipshop/cache-dit/blob/main/examples/api/run_transformer_only.py) as an example.

```python
from cache_dit import ForwardPattern, BlockAdapter

cache_dit.enable_cache(
  BlockAdapter(
    pipe=pipe, # Qwen-Image, etc.
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_1,
  ),
)
```

## Hybrid Forward Pattern

Sometimes, a Transformer class will contain more than one transformer `blocks`. For example, **FLUX.1** (HiDream, Chroma, etc) contains transformer_blocks and single_transformer_blocks (with different **<span style="color:#c77dff;">Forward Patterns</span>**). The **<span style="color:#c77dff;">BlockAdapter</span>** can also help you solve this problem. 
```python
# For diffusers <= 0.34.0, FLUX.1 transformer_blocks and 
# single_transformer_blocks have different forward patterns.
cache_dit.enable_cache(
  BlockAdapter(
    pipe=pipe, # FLUX.1, etc.
    transformer=pipe.transformer,
    blocks=[
      pipe.transformer.transformer_blocks,
      pipe.transformer.single_transformer_blocks,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_3,
    ],
  ),
)
```

Even sometimes you have more complex cases, such as **Wan 2.2 MoE**, which has <span style="color:#c77dff;">more than one Transformer</span> (namely `transformer` and `transformer_2`) in its structure. Fortunately, **cache-dit** can also handle this situation very well. Please refer to [📚Wan 2.2 MoE](https://github.com/vipshop/cache-dit/blob/main/examples) as an example.

```python
from cache_dit import ForwardPattern, BlockAdapter, ParamsModifier, DBCacheConfig

cache_dit.enable_cache(
  BlockAdapter(
    pipe=pipe,
    transformer=[
      pipe.transformer,
      pipe.transformer_2,
    ],
    blocks=[
      pipe.transformer.blocks,
      pipe.transformer_2.blocks,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_2,
      ForwardPattern.Pattern_2,
    ],
    # Setup different cache params for each 'blocks'. You can 
    # pass any specific cache params to ParamModifier, the old 
    # value will be overwrite by the new one.
    params_modifiers=[
      ParamsModifier(
        cache_config=DBCacheConfig().reset(
          max_warmup_steps=4,
          max_cached_steps=8,
        ),
      ),
      ParamsModifier(
        cache_config=DBCacheConfig().reset(
          max_warmup_steps=2,
          max_cached_steps=20,
        ),
      ),
    ],
    has_separate_cfg=True,
  ),
)
```

## Model Normalization Passes

Model-specific compatibility belongs to the unified **<span style="color:#c77dff;">Normalization Pass</span>** layer in `cache_dit.normalization`. A pass is a `NormalizationPass` with a versioned `PassRef` (`name@version`); passes that can be selected through the normalized-v2 registry also declare an exact `ModelTargetSpec` and are registered in the default registry. `PassCapabilities` declares the supported modes (`v1-lowering`, `v2-normalized`, `parallel`), usage tags (`cache`, `cp`), topology and `state_dict` policy, plus any conflicts or dependencies. Built-in implementations live under `src/cache_dit/normalization/passes/<model>.py`; examples include [HiDreamCacheNormalizer](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/normalization/passes/hidream.py), [ChromaCacheNormalizer](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/normalization/passes/chroma.py) and [QwenImage21CacheNormalizer](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/normalization/passes/qwen_image21.py). Legacy v1 lowering wrappers resolve their built-in pass modules directly and do not require registry registration.

```python
from cache_dit.normalization import (
  ModelTargetSpec,
  NormalizationPass,
  NormalizationToken,
  PassCapabilities,
  register_normalization_pass,
)

@register_normalization_pass
class MyModelCacheNormalizer(NormalizationPass):
  name = "my_model.cache"
  version = 1
  target = ModelTargetSpec(
    source_package="diffusers",
    module_path="diffusers.models.transformers.transformer_my_model",
    qualified_class="MyModelTransformer2DModel",
  )
  capabilities = PassCapabilities(
    modes=frozenset({"v1-lowering", "v2-normalized"}),
    uses=frozenset({"cache"}),
    reversible=False,
  )

  def preflight(self, model, ctx):
    ...

  def apply(self, model, ctx):
    ...
    return NormalizationToken(self.ref)

  def postflight(self, model, ctx, token):
    ...
```

For an explicit normalized v2 surface, attach `NormalizedModelContract` to `V2Contract.normalized_surface` and provide the matching `NormalizationRecipe` through `BlockAdapter.v2_normalization`; the built-in Qwen-Image 2.1 adapter in `model_adapters/qwen_image.py` shows the complete wiring. Registered surfaces are also attached automatically by exact `ModelTargetSpec` when their adapter is built. The surface contract carries both stream/I/O fields and scheduling fields (`force_compute_*`, `auxiliary_*`, geometry and KV policy), plus explicit `allowed_parallel_axes` and `required_passes_by_axis`. When a non-stock surface is active these fields override the legacy `V2Contract` fields; conflicting non-default legacy declarations raise `NormalizationGuardError` in `validate_surface_compatibility()`. During automatic attach, a conflicting explicit contract keeps the caller's contract and leaves the surface unattached with a warning; adapters that declare `v2_normalization_required` fail closed with a v2 unsupported reason instead of silently using the default contract.

The compatibility wrappers in `cache_dit.caching.v1.lowering` are generated only for the built-in pass map; registering a new `NormalizationPass` does not automatically add a v1 lowering wrapper. The legacy `cache_dit.caching.patch_functors` module has been removed: import the compatibility classes from `cache_dit.caching.v1.lowering`, or the model pass class from `cache_dit.normalization.passes`. A custom model that still needs the legacy collapsed-wrapper v1 path must provide a `PatchFunctor` subclass through `BlockAdapter.patch_functor`. New v2 integrations should register their passes with `cache_dit.normalization` and consume them through a `NormalizationRecipe`.

**All legacy functor families now have a v2 normalized pass.** Cache v1 still uses the legacy lowering
passes through `cache_dit.caching.v1.lowering` to fit its collapsed stack wrapper. Cache v2 first
applies registered `v2-normalized` passes (`topology="preserve"`, `state_dict_policy="unchanged"`,
never setting `_is_patched`) to canonicalize the block I/O surface, then dispatches each physical
block on the stock loop. Metadata-only surfaces declare the stock contract without rewriting the
loop; HiDream, BriaFibo, WanVACE, WanAnimate2 and MotifVideo CP install versioned passes that lift
loop-side work into explicit block forwards or layer-indexed lookups. Ordinary passes on those
surfaces now cache normally, while ControlNet samples, KV-writing/extract passes, STG/auxiliary or
geometry-changing passes still compute fully through the declared contract fields. `enable_cache`
applies the recipe before instrumentation (and before deferred auto probes and parallel planners),
preserves the surface across `disable_cache` → re-enable, and rejects conflicting v1 rewrites.

## Transformer-Only Interface

In some cases, users may <span style="color:#c77dff;">not use Diffusers</span> or DiffusionPipeline at all, and may not even have the concept of a "pipeline"—for instance, **<span style="color:#c77dff;">ComfyUI</span>** (which breaks down the pipeline into individual components while still retaining transformer components). cache-dit also supports such scenarios; it only needs to be configured via **<span style="color:#c77dff;">BlockAdapter</span>**. The pipeline is not mandatory, and you can simply keep it at the default value of None. In this case, the <span style="color:#c77dff;">num_inference_steps</span> parameter in cache_config **must be set**, as cache-dit relies on this parameter to refresh the cache context at the appropriate time. Please refer to [📚run_transformer_only.py](https://github.com/vipshop/cache-dit/blob/main/examples/api/run_transformer_only.py) as an example.

```python
cache_dit.enable_cache(
  BlockAdapter( 
    # NO `pipe` required
    transformer=transformer,
    blocks=transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_1,
  ), 
  cache_config=DBCacheConfig(
    num_inference_steps=50  # required
  ),
)
```

If you need to use a **different** num_inference_steps for each user request instead of a fixed value, you should use it in conjunction with <span style="color:#c77dff;">refresh_context</span> API. Before performing inference for each user request, update the cache context based on the actual number of steps. Please refer to [📚run_cache_refresh](https://github.com/vipshop/cache-dit/blob/main/examples/api) as an example.

Note on persistent bare-transformer contexts: when `num_inference_steps` is a fixed positive value (e.g. `28`) set on `DBCacheConfig`, cache v2 and v1 now refresh pre-pass at the request boundary as soon as `executed_steps >= num_inference_steps` (aligned to CFG pair starts under `enable_separate_cfg=True`), without calling `refresh_context` between requests. With `num_inference_steps=None` (default), a persistent context never auto-refreshes across requests — use `refresh_context` as shown below. On cache v2, `refresh_context` validates all target contexts before committing any of them: if any merged `Fn`/`Bn` budget is invalid for a target stack or SoftCache is requested on v2, it raises `ValueError` and leaves all existing contexts, residual buffers and hooks untouched.

```python
import cache_dit
from cache_dit import DBCacheConfig
from diffusers import DiffusionPipeline

# Init cache context with num_inference_steps=None (default).
# Transformer-only: `enable_cache` returns the transformer it was given; the pipeline is not wrapped.
pipe = DiffusionPipeline.from_pretrained("Qwen/Qwen-Image")
transformer = cache_dit.enable_cache(pipe.transformer, cache_config=DBCacheConfig(num_inference_steps=None))

# Assume num_inference_steps is 28, and we want to refresh the context
cache_dit.refresh_context(transformer, num_inference_steps=28, verbose=True)
output = pipe(...) # Just call the pipe as normal.
stats = cache_dit.summary(transformer) # Then, get the summary

# Update the cache context with new num_inference_steps=50.
cache_dit.refresh_context(transformer, num_inference_steps=50, verbose=True)
output = pipe(...) # Just call the pipe as normal.
stats = cache_dit.summary(transformer) # Then, get the summary

# Update the cache context with new cache_config.
cache_dit.refresh_context(
  transformer,
  cache_config=DBCacheConfig(
    residual_diff_threshold=0.1,
    max_warmup_steps=10,
    max_cached_steps=20,
    max_continuous_cached_steps=4,
    # The cache settings should all be located in the cache config 
    # if cache config is provided. Otherwise, we will skip it.
    num_inference_steps=50,
  ),
  verbose=True,
)
output = pipe(...) # Just call the pipe as normal.
stats = cache_dit.summary(transformer) # Then, get the summary
```

## How to use ParamsModifier

Sometimes you may encounter more complex cases, such as **Wan 2.2 MoE**, which has more than one Transformer (namely `transformer` and `transformer_2`), or FLUX.1, which has multiple transformer blocks (namely `single_transformer_blocks` and `transformer_blocks`). cache-dit will assign separate cache contexts for different `blocks` instances but share the same `cache_config` by default. Users who want to achieve fine-grained control over different cache contexts can consider using <span style="color:#c77dff;">ParamsModifier</span>. Just pass the <span style="color:#c77dff;">ParamsModifier</span> per `blocks` to the `BlockAdapter` or `enable_cache(...)` API. Then, the shared `cache_config` will be overwritten by the new configurations from the <span style="color:#c77dff;">ParamsModifier</span>. For example:

```python
from cache_dit import ParamsModifier 

cache_dit.enable_cache(
  BlockAdapter(
    pipe=pipe, # FLUX.1, etc.
    transformer=pipe.transformer,
    blocks=[
      pipe.transformer.transformer_blocks,
      pipe.transformer.single_transformer_blocks,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_3,
    ],
  ),
  # Basic shared cache config 
  cache_config=DBCacheConfig(...),
  params_modifiers=[
    ParamsModifier(
      # Modified config only for transformer_blocks
      # Must call the `reset` method of DBCacheConfig.
      cache_config=DBCacheConfig().reset(
        Fn_compute_blocks=8,
        residual_diff_threshold=0.08,
      ),
    ),
    ParamsModifier(
      # Modified config only for single_transformer_blocks
      # NOTE: FLUX.1, single_transformer_blocks should have `higher` 
      # residual_diff_threshold because of the precision error 
      # accumulation from previous transformer_blocks
      cache_config=DBCacheConfig().reset(
        Fn_compute_blocks=1,
        residual_diff_threshold=0.16,
      ),
    ),
  ],
)
```

## Cache Stats Summary

After finishing each inference of `pipe(...)`, you can call the <span style="color:#c77dff;">summary</span> API on pipe to get the details of the **Cache Acceleration Stats** for the current inference. 
```python
stats = cache_dit.summary(pipe)
```

You can set `details` param as `True` to show more details of cache stats. (markdown table format) Sometimes, this may help you analyze what values of the residual diff threshold would be better.

```python
⚡️Cache Steps and Residual Diffs Statistics: QwenImagePipeline

| Cache Steps | Diffs Min | Diffs P25 | Diffs P50 | Diffs P75 | Diffs P95 | Diffs Max |
|-------------|-----------|-----------|-----------|-----------|-----------|-----------|
| 23          | 0.045     | 0.084     | 0.114     | 0.147     | 0.241     | 0.297     |
```

## Disable Cache Acceleration

Users can call <span style="color:#c77dff;">disable_cache</span> API to disable and delete the all acceleration hooks from the optimized pipeline or block adapter. 

```python
import cache_dit
# Disable all acceleration and run the original pipe.
cache_dit.disable_cache(pipe_or_adapter)
```

The hooks are tracked per instance: instances of one pipeline class are enabled and disabled independently, and `disable_cache` only touches what it is given. Calling `enable_cache` again on a pipeline that is already cached changes nothing; the cache keeps running the configuration it was enabled with, so call `disable_cache` first to apply another one.

After a single transformer was released with `disable_cache(pipe.transformer)`, enabling the cache again wires it back into the contexts the pipeline keeps, with any adapter built for the same block groups (a fresh `enable_cache(pipe)` included). An adapter for other block groups, or for the same ones in another order, is refused with a `ValueError` until the pipeline itself is released.

Exception: while CFG parallelism (`ParallelismConfig(cfg_size=2)`) is active, `disable_cache(pipe.transformer)` is refused with a `ValueError` because CFG owns the transformer's forward; call `disable_cache(pipe)` on the pipeline instead.

## DBCache: Dual Block Cache  

<div id="dbcache"></div>

![](https://github.com/vipshop/cache-dit/raw/main/assets/dbcache-v1.png)

**<span style="color:#c77dff;">DBCache: Dual Block Caching</span>** for Diffusion Transformers. Different configurations of compute blocks (**F8B12**, etc.) can be customized in <span style="color:#c77dff;">DBCache</span>, enabling a balanced trade-off between performance and precision. Moreover, it can be entirely **training**-**free**. Please check [DBCache Design](./DBCACHE_DESIGN.md) docs for more design details.

- **<span style="color:#c77dff;">Fn</span>**: Specifies that DBCache uses the **first n** Transformer blocks to fit the information at time step t, enabling the calculation of a more stable L1 diff and delivering more accurate information to subsequent blocks.
- **<span style="color:#c77dff;">Bn</span>**: Further fuses approximate information in the **last n** Transformer blocks to enhance prediction accuracy. These blocks act as an auto-scaler for approximate hidden states that use residual cache.

![](https://github.com/vipshop/cache-dit/raw/main/assets/dbcache-fnbn-v1.png)

```python
import cache_dit
from diffusers import FluxPipeline

pipe_or_adapter = FluxPipeline.from_pretrained(
  "black-forest-labs/FLUX.1-dev",
  torch_dtype=torch.bfloat16,
).to("cuda")

# Default options, F8B0, 8 warmup steps, and unlimited cached 
# steps for good balance between performance and precision
cache_dit.enable_cache(pipe_or_adapter)

# Custom options, F8B8, higher precision
from cache_dit import DBCacheConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(
    max_warmup_steps=8,  # steps do not cache
    max_cached_steps=-1, # -1 means no limit
    Fn_compute_blocks=8, # Fn, F8, etc.
    Bn_compute_blocks=8, # Bn, B8, etc.
    residual_diff_threshold=0.12,
  ),
)
```  

<div align="center">
  <p align="center">
  DBCache, <b> L20x1 </b>, Steps: 28, "A cat holding a sign that says hello world with complex background"
  </p>
</div>


|Baseline(L20x1)|F1B0 (0.08)|F1B0 (0.20)|F8B8 (0.15)|F12B12 (0.20)|
|:---:|:---:|:---:|:---:|:---:|
|24.85s|15.59s|8.58s|15.41s|15.11s|
|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/NONE_R0.08_S0.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/DBCACHE_F1B0S1_R0.08_S11.png width=130px> | <img src=https://github.com/vipshop/cache-dit/raw/main/assets/DBCACHE_F1B0S1_R0.2_S19.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/DBCACHE_F8B8S1_R0.15_S15.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/DBCACHE_F12B12S4_R0.2_S16.png width=130px>|
|**Baseline(L20x1)**|**F1B0 (0.08)**|**F8B8 (0.12)**|**F8B12 (0.12)**|**F8B16 (0.20)**|
|27.85s|6.04s|5.88s|5.77s|6.01s|
|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/TEXTURE_NONE_R0.08.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/TEXTURE_DBCACHE_F1B0_R0.08.png width=130px> |<img src=https://github.com/vipshop/cache-dit/raw/main/assets/TEXTURE_DBCACHE_F8B8_R0.12.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/TEXTURE_DBCACHE_F8B12_R0.12.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/TEXTURE_DBCACHE_F8B16_R0.2.png width=130px>|


<div align="center">
  <p align="center">
  DBCache, <b> L20x4 </b>, Steps: 20, case to show the texture recovery ability of DBCache
  </p>
</div>

These case studies demonstrate that even with relatively high thresholds (such as 0.12, 0.15, 0.2, etc.) under the DBCache **F12B12** or **F8B16** configuration, the detailed texture of the kitten's fur, colored cloth, and the clarity of text can still be preserved. This suggests that users can leverage DBCache to effectively balance performance and precision in their workflows! 


## SeaCache Probe: SEA-filtered Relative L1

<div id="seacache"></div>

**<span style="color:#c77dff;">SeaCache</span>** ([Spectral-Evolution-Aware Cache](https://arxiv.org/abs/2602.18993)) is an optional **probe metric inside DBCache**, not a separate `CacheType` or calibrator. It applies a time-varying, mean-normalized Wiener/SEA filter before the existing relative-L1 decision:

$$G_t(f)=\frac{a_tS_x(f)}{a_t^2S_x(f)+b_t^2},\qquad \widetilde{\Delta}=\operatorname{RelL1}(\mathcal P(G_{prev},I_{prev}),\mathcal P(G_t,I_t))$$

The default `enable_seacache=False` preserves the original DBCache path, patchable `similarity()` function, buffers, artifact names, and decisions. The dedicated `seacache_similarity()` entry is selected only when explicitly enabled. When `enable_seacache=True` and `can_cache` receives a non-`None` `process_group` (a mode-independent rule: cache v2 supplies each branch's MP group automatically when running on an initialized `cfg_size == 2` `_flat_mesh` spanning multiple ranks, and any caller — including v1 — that passes `process_group` to `can_cache` gets the same subgroup routing), `can_cache` routes the comparison to `seacache_cfg_parallel_similarity()` so SEA indicator statistics are reduced inside that branch's MP subgroup; `seacache_similarity()` and `similarity()` keep their upstream signatures and their default/non-subgroup behavior is unchanged. Fn/Bn, cached values, warmup, masks, calibrators, and all cache guards are unchanged.

```python
from cache_dit import DBCacheConfig

cache_dit.enable_cache(
  pipe,  # Any pipeline with a compatible scheduler and known feature geometry.
  cache_config=DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    residual_diff_threshold=0.12,
    enable_seacache=True,
    seacache_mode="flow",  # "flow": a=1-sigma, b=sigma; "vp" uses alphas_cumprod.
    seacache_feature_shape=(64, 64),  # Global packed-token H,W; video uses F,H,W.
    seacache_power_exp=2.0,  # 2 for images; 3 is a common video prior.
  ),
)
```

For dense BCHW/BCTHW probes, existing spatial dimensions are used directly. Packed `[B,S,C]` probes must provide `seacache_feature_shape`; its product must equal the global token count. Transformer-only or custom schedulers can bypass scheduler discovery with `seacache_ab_schedule=((a0,b0), (a1,b1), ...)`. Missing coefficients or incompatible geometry raise an error instead of silently using raw L1. The AB step index prefers the scheduler's own `step_index` (`begin_index` before the first step), so repeated requests stay aligned when the pipeline drives `scheduler.step()`; a bare sigmas holder without `step_index` falls back to the accumulated executed-step counter and is intended for single-request or explicit-schedule use. Qwen-Image 2.1's default prefix-KV path changes the packed sequence length between the prefill pass (text+image tokens) and decode passes (image tokens only), so one `seacache_feature_shape` cannot match both; disable the transformer KV cache (`use_kv_cache=false`) with a matching geometry or use plain DBCache.

CP restores the complete token geometry with the existing CP mesh before FFT, including uneven Ulysses-Anything shards. TP filters channel shards independently, and CP+TP composes both; the existing distributed reduction keeps rank decisions consistent. These opt-in communications and the separate raw/filtered anchors add memory and runtime cost. The original DBCache distributed path performs no additional communication.

The official FLUX implementation probes the first block's modulated input. Its reference code implements the paper's radial response as a separable per-axis product, which this module follows. The cache-dit integration filters the existing Fn residual/hidden-state probe and retains DBCache scheduling; it is an adaptation of the SEA metric, not a reproduction of the official whole-step execution path.

```bash
python3 -m cache_dit.generate flux --cache-config 'type=SeaCache,seacache_mode=flow,seacache_feature_shape=64x64,seacache_power_exp=2.0'
```

A FLUX.1-dev probe (1024², 28 steps, seed 0, compile+F1B0+warmup 8, RTX PRO 5000) produced:

| Config | Latency | Cache Steps | PSNR vs compile | SSIM vs compile |
|:--|--:|--:|--:|--:|
| DBCache reuse, rdt=0.12 | 8.67s | 12 | 28.09 | 0.9643 |
| SeaCache, rdt=0.12 | 11.77s | 6 | 29.52 | 0.9749 |
| SeaCache, rdt=0.24 | 8.19s | 13 | 27.80 | 0.9576 |
| SeaCache, rdt=0.24 repeat | 8.18s | 13 | 28.89 | 0.9575 |

The rdt=0.24 same-config repeat was 33.46dB/0.9887 SSIM. Ulysses CP2 completed with 12 hits for reuse (5.77s) and 6 for SeaCache (7.81s), with identical SEA diff distributions to the single-card run. These single-prompt results are wiring probes: at the same threshold SeaCache cached fewer steps and paid FFT/communication cost, so they do not establish a universal speed or quality benefit.

## SoftCache: SeaCache Refresh Rule + Sampler Jumps

<div id="softcache"></div>

**<span style="color:#c77dff;">SoftCache</span>** ([arXiv 2610.22369](https://arxiv.org/abs/2610.22369), [code](https://github.com/ShimonMalnick/softcache)) is an optional mode of DBCache for FlowMatch Euler pipelines. It is not a new `CacheType`. Its predictor is the [Residual Motion](#residual-motion) calibrator. Two things change when it is enabled.

- **The refresh rule is SeaCache's own.** Every step, SoftCache filters the modulated input of the first block (the official SeaCache probe, read with a `torch.compiler.disable`d wrapper on its `norm1.forward`) with the same SEA filter as above. It adds the relative-L1 change since the previous step to a running sum, and computes the step in full once the sum reaches `softcache_tau`. DBCache's warmup and cached-step caps still apply. `residual_diff_threshold` is not used.
- **Cached steps can jump.** On a cached step, the sampler step is enlarged by $jf = 1 + (jf_{max}-1)(1 - \text{acc}/\tau)$, i.e. by more when more of the budget is unspent. A gate keeps it from jumping early ($\sigma > 0.9$) or right after a sharp probe change. The rest of the schedule is then re-spaced in place on the live scheduler. Its length never changes: the removed nodes become trailing $\sigma = 0$ entries, whose $dt = 0$ steps run no compute and move no DBCache counter.

Any calibrator predicts the cached steps. Residual Motion is SoftCache's own and follows the jumped sigma grid (the paper uses `beta=1` up to `tau=0.5` and `beta=0.5` above). TaylorSeer order 1 also works. Use `Fn_compute_blocks >= 1`, so the probe block runs every step, and leave the cached-step caps off, as below. Capping consecutive cached steps adds refreshes that the rule did not ask for.

```python
from cache_dit import DBCacheConfig, ResidualMotionCalibratorConfig

cache_dit.enable_cache(
  pipe,  # A pipeline with a FlowMatchEulerDiscreteScheduler, e.g. FLUX.1-dev.
  cache_config=DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    max_warmup_steps=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    enable_seacache=True,
    seacache_feature_shape=(64, 64),  # Global packed-token H,W of the 1024x1024 latent.
    enable_softcache=True,
    softcache_tau=0.5,  # ~0.3-0.5 for ~3-4x, ~1.1 for ~6.5x on FLUX.1-dev (50 steps).
  ),
  calibrator_config=ResidualMotionCalibratorConfig(residual_motion_beta=1.0),
)
```

```bash
python3 -m cache_dit.generate flux --cache-config 'type=SoftCache,ws=1,mc=-1,mcc=-1,seacache_feature_shape=64x64,softcache_tau=0.5' \
    --calibrator-config type=residual_motion
```

Scope:
- Supported: FlowMatch Euler schedulers without `stochastic_sampling`, one denoising transformer, and a first block whose `norm1` applies the timestep embedding (FLUX-style). A plain normalization there (e.g. Wan) still runs, but SoftCache warns once: the probe is then not timestep-conditioned, so the paper's `tau` values do not transfer.
- Refused at `enable_cache`: `seacache_ab_schedule`, `enable_separate_cfg`, `steps_computation_mask` (a jump moves the schedule position its indices read), and transformer-only enablement.
- `max_cached_steps=0` and a tiny `softcache_tau` are both bit-identical to no cache.
- A pipeline that runs the transformer twice per sampler step (true CFG) is measured once per step, as in the reference loop.
- A padded step returns the previous output before the offload hook runs, so `--offload-config cpu_offload` moves no weights for it.
- `torch.compile` works when `enable_cache` runs before compiling. The probe is read through a `torch.compiler.disable`d wrapper on the first block's `norm1` (a forward hook would fire only while tracing, because compiled code calls submodule `forward` directly), so it costs one graph break per step. On FLUX.1-dev 1024² 28 steps that is 5.6s against 6.3s eager, versus 14.8s with the same compile and no cache. `fullgraph=True` rejects the graph break. Enabling the cache on an already-compiled transformer leaves the probe out of the graph, so SoftCache warns once and computes every step; call `torch._dynamo.reset()` after enabling to recover.

A FLUX.1-dev check (1024², 50 steps, guidance 3.5, 8 DPG prompts, A100-40GB, bf16, no compile), F1B0, warmup 1, no caps, against the reference implementation on the same box and seeds. Residual Motion uses β=1 up to τ=0.5 and β=0.5 above it, as in the paper. PSNR / SSIM / LPIPS are against the uncached 50-step image.

| `softcache_tau` | Speedup | Cache Steps | Residual Motion | TaylorSeer(1) | Reference impl. (speedup / PSNR / LPIPS) |
|:--|--:|--:|:--|:--|:--|
| 0.3 | 2.82x | 9.3 | 24.70 / 0.863 / 0.100 | 24.78 / 0.865 / 0.098 | 2.86x / 24.76 / 0.100 |
| 0.5 | 3.60x | 15 | 21.25 / 0.801 / 0.188 | 21.27 / 0.803 / 0.186 | 3.70x / 21.13 / 0.189 |
| 1.1 | 6.27x | 19 | 18.24 / 0.682 / 0.326 | 18.43 / 0.694 / 0.301 | 6.63x / 18.23 / 0.325 |

Cache Steps leave out the 22–24 steps that jumps remove, which run no compute. For comparison, plain DBCache with TaylorSeer(1) gets 20.44 dB at 3.38x and 15.17 dB at 4.39x on the same harness (see [Residual Motion](#residual-motion)). With Residual Motion the images match the reference implementation's at 37.8 / 35.9 / 37.1 dB PSNR, against 34.4 / 31.9 / 22.3 dB with TaylorSeer(1). The wall clock is 1–5% under the reference because DBCache always recomputes the first block.

## Hybrid Cache CFG

<div id="cfg"></div>

cache-dit supports caching for **<span style="color:#c77dff;">CFG (classifier-free guidance)</span>**. For models that fuse CFG and non-CFG into a single forward step, or models that do not include CFG (classifier-free guidance) in the forward step, please set <span style="color:#c77dff;">enable_separate_cfg</span> param to **False (default, None)**. Otherwise, set it to True. For examples:

```python
from cache_dit import DBCacheConfig

cache_dit.enable_cache(
  pipe_or_adapter, 
  cache_config=DBCacheConfig(
    ...,
    # CFG: classifier free guidance or not
    # For model that fused CFG and non-CFG into single forward step,
    # should set enable_separate_cfg as False. For example, set it as True 
    # for Wan 2.1/Qwen-Image and set it as False for FLUX.1, HunyuanVideo, 
    # CogVideoX, Mochi, LTXVideo, Allegro, CogView3Plus, EasyAnimate, SD3, etc.
    enable_separate_cfg=True, # Wan 2.1, Qwen-Image, CogView4, Cosmos, SkyReelsV2, etc.
    # Compute cfg forward first or not, default False, namely, 
    # 0, 2, 4, ..., -> non-CFG step; 1, 3, 5, ... -> CFG step.
    cfg_compute_first=False,
    # Compute separate diff values for CFG and non-CFG step, 
    # default True. If False, we will use the computed diff from 
    # current non-CFG transformer step for current CFG step.
    cfg_diff_compute_separate=True,
  ),
)
```

Note on `mode="v2"` (including `auto=True`, which defaults to v2): when you leave `enable_separate_cfg=None`, cache-dit resolves it from the adapter/register and also checks the runtime `timestep` cadence of ordinary step-recording passes. A clear mismatch raises `RuntimeError` telling you which `enable_separate_cfg` value to set. Passing `enable_separate_cfg=True` or `False` explicitly opts out of this inference-time guard. `mode="v1"` behavior is unchanged.

## TaylorSeer Calibrator: Taylor Series Extrapolation

<div id="taylorseer"></div>

![](https://github.com/vipshop/cache-dit/raw/main/docs/assets/taylorseer_0.png)

We have supported the [TaylorSeers: From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers](https://arxiv.org/pdf/2503.06923) algorithm to further improve the precision of DBCache in cases where the cached steps are large, namely, **<span style="color:#c77dff;">Hybrid TaylorSeer + DBCache</span>**. At timesteps with significant intervals, the feature similarity in diffusion models decreases substantially, significantly harming the generation quality. 

![](https://github.com/vipshop/cache-dit/raw/main/docs/assets/taylorseer_1.png)

**<span style="color:#c77dff;">TaylorSeer</span>** employs a differential method to approximate the higher-order derivatives of features and predict features in future timesteps with Taylor series expansion. The TaylorSeer implemented in cache-dit supports both hidden states and residual cache types. That F_pred can be a residual cache or a hidden-state cache.

```python
from cache_dit import DBCacheConfig, TaylorSeerCalibratorConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  # Basic DBCache w/ FnBn configurations
  cache_config=DBCacheConfig(
    max_warmup_steps=8,  # steps do not cache
    max_cached_steps=-1, # -1 means no limit
    Fn_compute_blocks=8, # Fn, F8, etc.
    Bn_compute_blocks=8, # Bn, B8, etc.
    residual_diff_threshold=0.12,
  ),
  # Then, you can use the TaylorSeer Calibrator to approximate 
  # the values in cached steps, taylorseer_order default is 1.
  calibrator_config=TaylorSeerCalibratorConfig(
    taylorseer_order=1,
  ),
)
``` 

Please note that if you have used TaylorSeer as the calibrator for approximate hidden states, the **Bn** param of DBCache can be set to **0**. In essence, DBCache's Bn is also act as a calibrator, so you can choose either Bn > 0 or TaylorSeer. We recommend using the configuration scheme of **<span style="color:#c77dff;">TaylorSeer</span>** + **<span style="color:#c77dff;">DBCache FnB0</span>**.

<div align="center">
  <p align="center">
  <b>DBCache F1B0 + TaylorSeer</b>, L20x1, Steps: 28, <br>"A cat holding a sign that says hello world with complex background"
  </p>
</div>

|Baseline(L20x1)|F1B0 (0.12)|+TaylorSeer|F1B0 (0.15)|+TaylorSeer +compile|  
|:---:|:---:|:---:|:---:|:---:|
|24.85s|12.85s|12.86s|10.27s|8.48s|
|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/NONE_R0.08_S0.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/U0_C0_DBCACHE_F1B0S1W0T0ET0_R0.12_S14_T12.85s.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/U0_C0_DBCACHE_F1B0S1W0T1ET1_R0.12_S14_T12.86s.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/U0_C0_DBCACHE_F1B0S1W0T0ET0_R0.15_S17_T10.27s.png width=130px>|<img src=https://github.com/vipshop/cache-dit/raw/main/assets/U0_C1_DBCACHE_F1B0S1W0T1ET1_R0.15_S17_T8.48s.png width=130px>|

## HiCache Calibrator: Damped Hermite Basis

<div id="hicache"></div>

**<span style="color:#c77dff;">HiCache</span>** ([HiCache: Accelerating Diffusion Models with Hermite Feature Caching](https://arxiv.org/abs/2508.16984)) keeps TaylorSeer's finite-difference ladder and replaces **only** the extrapolation basis:

$$\hat{Y}(t) = Y(0) + \sum_{k=1}^{N} \frac{1}{k!} \Delta^k Y \cdot \tilde{H}_k(t), \qquad \tilde{H}_k(t) = \sigma^k H_k(\sigma t)$$

where $H_k$ is the physicist Hermite polynomial ($H_0=1$, $H_1=2x$, $H_{k+1}=2xH_k-2kH_{k-1}$). Every higher order is damped by $\sigma^2$ — the first-order gain is $2\sigma^2$ instead of Taylor's $1$ — so the extrapolation stays bounded over the longer skip intervals where a raw polynomial diverges. The finite differences $\Delta^kY$ are computed by exactly the same code as TaylorSeer.

```python
from cache_dit import DBCacheConfig, HiCacheCalibratorConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(
    max_warmup_steps=8,
    max_cached_steps=-1,
    Fn_compute_blocks=8,
    Bn_compute_blocks=0,  # Bn=0 since the calibrator replaces Bn
    residual_diff_threshold=0.12,
  ),
  calibrator_config=HiCacheCalibratorConfig(
    hicache_order=2,    # N_order, capped at 4
    hicache_sigma=0.5,  # 0.4-0.5 in the paper
  ),
)
```

The same selection from the CLI:

```bash
python3 -m cache_dit.generate flux --cache-config 'type=DBCache' \
  --calibrator-config type=hicache,order=2,sigma=0.5
```

Two facts change how the paper's numbers transfer, and they are not implementation details:

- **The schedule still comes from DBCache.** The paper refreshes on a fixed interval $N_{interval}$ and caches per-layer features. cache-dit keeps its adaptive `residual_diff_threshold` and its block granularity, so `elapsed` and the ladder spacing vary per hit. The sum is therefore a **basis substitution**, not a Hermite interpolation of uniformly spaced samples.
- **`sigma` is coupled to the cache aggressiveness and must be re-swept per model.** The paper calibrates it at a fixed interval on FLUX (0.4-0.5). `sigma = 1` keeps the *undamped* Hermite basis and is measurably worse than TaylorSeer in the paper's own ablation, while `sigma = 1/\sqrt{2}` makes the first-order term identical to Taylor's — neither is a drop-in default.

Measured (FLUX.1-dev, 1024², 28 steps, prompt "A cat holding a sign that says hello world", seed 0, `residual_diff_threshold=0.12`, 12 of 28 steps cached at **identical positions** in every row so the schedule is not a confounder; 1× RTX PRO 5000, torch 2.15.0, single prompt — a wiring probe, not a benchmark):

| Config | PSNR (dB) | SSIM | Latency |
|:--|:--:|:--:|:--:|
| DBCache reuse (`rdt 0.12`) | 31.72 | 0.9706 | 9.88s |
| + TaylorSeer (order 2) | 30.91 | 0.9733 | 9.88s |
| + HiCache (order 2, σ=0.4) | 33.10 | 0.9765 | 9.89s |
| + HiCache (order 2, σ=0.5) | **33.33** | **0.9781** | 9.88s |
| + HiCache (order 1, σ=0.5) | 33.36 | 0.9779 | 9.91s |
| + HiCache (order 2, σ=1/√2) | 32.44 | 0.9770 | 9.88s |
| + HiCache (order 2, σ=1.0) | 24.99 | 0.9280 | 9.89s |

Two readings: the **damping is what carries the gain** — the undamped basis (σ=1) collapses to 25 dB, the same direction as the paper's σ ablation, which is the cheapest proof that the basis is wired and not silently falling back to TaylorSeer; and within this probe **order 1 is already enough at ~1.7×**. A mask-pinned pair (`--cache-config scm=medium,steps_mask=true`, 9 cached steps, schedule independent of the forecast) keeps the ordering (TaylorSeer 27.77 dB vs HiCache 29.36 dB), so the gap comes from the basis rather than from a shifted hit sequence. The `+ compile` row lands at 27.5-28.2 dB and differs run to run, as with every calibrator under `torch.compile`.

<details markdown="1">
<summary>📖 HiCache Config Parameters</summary>

| Parameter | Type | Default | Description |
|:---|:---|:---|:---|
| `hicache_order` | `int` | 2 | Highest finite-difference/Hermite order kept (the paper's $N_{order}$, capped at 4). `0` reproduces plain anchor reuse. |
| `hicache_sigma` | `float` | 0.5 | Damping factor of the Hermite basis, in (0, 1]. The paper uses 0.4-0.5. |
| `enable_calibrator` | `bool` | True | Whether to enable the calibrator for hidden states. |
| `enable_encoder_calibrator` | `bool` | True | Whether to enable the calibrator for encoder hidden states. |

</details>

## BRACE Calibrator: Barycentric Rational Forecasting

<div id="brace"></div>

**<span style="color:#c77dff;">BRACE</span>** ([BRACE: Taming Sharp Irregularities via Barycentric Rational Forecasting for Fast Diffusion Transformers Inference](https://arxiv.org/abs/2608.07572)) is an experimental, derivative-free calibrator. It keeps a FIFO of at most three real full-compute anchors and evaluates the second barycentric form:

$$x(\tau)=2\frac{\tau-\tau_{min}}{\tau_{max}-\tau_{min}}-1,\qquad F_{pred}=\frac{\sum_j w_jF_j/(x_{pred}-x_j)}{\sum_j w_j/(x_{pred}-x_j)}$$

The adapted Chebyshev weights are $w_j=(-1)^{j+1}\delta_j$, with $\delta_1=1/2$, $\delta_C=\gamma$, and all intermediate $\delta_j=1$. The defaults are $C=3$ and $\gamma=0.7$. While the window is filling, $C$ means its effective current length; $C=1$ is exact anchor reuse.

```python
from cache_dit import DBCacheConfig, BRACECalibratorConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(
    max_warmup_steps=8,
    max_cached_steps=-1,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    residual_diff_threshold=0.12,
  ),
  calibrator_config=BRACECalibratorConfig(
    brace_capacity=3,
    brace_gamma=0.7,
  ),
)
```

The same selection from the CLI:

```bash
python3 -m cache_dit.generate flux --cache-config 'type=DBCache' \
  --calibrator-config type=brace,capacity=3,gamma=0.7
```

cache-dit ports only the predictor. DBCache still owns the adaptive cache decision and block granularity; the paper's fixed refresh interval and per-layer cache are not reproduced. Logical step indices replace scheduler timesteps because the calibrator interface has no scheduler input. This supports non-uniform anchor spacing, but it is not the same coordinate system as a non-uniform scheduler's raw timesteps. Predictions never enter the FIFO, so repeated queries within one step are idempotent.

The scalar denominator is checked for cancellation. A non-finite or relatively near-zero denominator falls back to the latest real anchor, increments `num_fallbacks`, and emits a warning on the first occurrence. Normal runs should have zero fallbacks. $\gamma$ is restricted to $[0.5,\infty)$ because smaller values introduce extrapolation poles; $\gamma=0.5$ is the canonical Chebyshev weighting. The paper selects $\gamma=0.7$ using perceptual quality even though PSNR/SSIM can improve as $\gamma$ approaches 1; do not tune gamma from PSNR/SSIM alone.

A FLUX.1-dev wiring probe (1024², 28 steps, seed 0, one prompt, compile+F1B0+`rdt=0.12`, RTX PRO 5000, torch 2.15.0) produced 12 Cache Steps in every row and no BRACE fallback:

| Config | Latency | PSNR vs compile | SSIM vs compile |
|:--|--:|--:|--:|
| DBCache reuse | 8.65s | 29.03 | 0.9614 |
| + TaylorSeer order 1 | 8.66s | 31.52 | 0.9740 |
| + BRACE C=2, gamma=0.7 | 8.65s | 29.57 | 0.9720 |
| + BRACE C=3, gamma=0.7 | 8.66s | 30.75 | 0.9743 |

This is a single-prompt compile probe, not a predictor ranking: high-acceleration, multi-prompt, and multi-backbone validation remain necessary.

<details markdown="1">
<summary>📖 BRACE Config Parameters</summary>

| Parameter | Type | Default | Description |
|:---|:---|:---|:---|
| `brace_capacity` | `int` | 3 | Real-anchor FIFO capacity, in {1, 2, 3}. `1` reproduces plain reuse. |
| `brace_gamma` | `float` | 0.7 | Finite terminal weight in $[0.5,\infty)$; smaller values are rejected because they admit extrapolation poles. |
| `enable_calibrator` | `bool` | True | Whether to enable the calibrator for hidden states. |
| `enable_encoder_calibrator` | `bool` | True | Whether to enable the calibrator for encoder hidden states. |

</details>

## BeziCast Calibrator: Bernstein/Bezier Forecasting

<div id="bezicast"></div>

**<span style="color:#c77dff;">BeziCast</span>** ([Beyond Linear Extrapolation: Training-Free Bezier Trajectories for Feature Caching in Diffusion Transformers](https://arxiv.org/abs/2610.16448)) is an experimental calibrator for non-uniform historical anchors. It fits a ridge-stabilized Bernstein design and applies the resulting equivalent weights directly to real full-compute tensors:

$$w(u)=b(u)^T(A^TA+\lambda I)^{-1}A^T,\qquad Z_{pred}=\sum_m w_m Z_m$$

The pure-predictor defaults follow the paper: `history=6`, `control_points=4`, and `ridge=0.5`. Logical step indices provide the coordinates; only real `update()` values enter the FIFO. A zero ridge uses the minimum-norm pseudoinverse, while a positive ridge solves the stabilized normal system.

```python
from cache_dit import DBCacheConfig, BeziCastCalibratorConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(
    max_warmup_steps=4,
    max_cached_steps=-1,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    residual_diff_threshold=0.12,
  ),
  calibrator_config=BeziCastCalibratorConfig(),
)
```

```bash
python3 -m cache_dit.generate flux --cache-config 'type=DBCache' \
  --calibrator-config type=bezicast,history=6,control_points=4,ridge=0.5,guardrail=false
```

The optional equivalent-weight guardrail implements the paper's risk score, Euclidean probability-simplex projection, and soft blending:

$$r=|\sum_m w_m-1|+\left(\sum_m|w_m|-|\sum_m w_m|\right)$$
$$Z_{pred}=(1-\beta)Z_{raw}+\beta Z_{simplex}$$

The paper recommends its simplex guardrail but does not report a universal threshold setting. cache-dit keeps it **opt-in** because the local FLUX probe did not show a consistent gain. Use `guardrail=true,rho=auto` to measure the current design's risk at the window edge `u=1`; alternatively set a numeric `rho`. `u_max=1.5` is a conservative cache-dit query cap, not a paper-reported universal default.

When fewer than `control_points` real anchors exist, the paper forces an extra full compute. `CalibratorBase` cannot change DBCache's scheduling decision, so this adaptation explicitly reuses the latest real anchor and increments `num_warmup_reuses`. Other diagnostics include `num_forecasts`, `num_numerical_fallbacks`, `num_guardrail_calls`, `num_query_clips`, `mean_guardrail_beta`, and `max_last_risk`. Normal numerical operation should have zero numerical fallbacks.

A FLUX.1-dev probe (1024², 28 steps, seed 0, compile+F1B0+`rdt=0.12`, RTX PRO 5000, torch 2.15.0) produced 12 Cache Steps in every row and no BeziCast numerical fallback:

| Config | Latency | PSNR vs compile | SSIM vs compile |
|:--|--:|--:|--:|
| DBCache reuse | 8.65s | 29.61 | 0.9634 |
| + TaylorSeer order 1 | 8.67s | 30.60 | 0.9698 |
| + BRACE C=3 | 8.65s | 29.42 | 0.9699 |
| + BeziCast guardrail off | 8.67s | 30.56 | 0.9670 |
| + BeziCast guardrail on, rho=auto | 8.68s | 30.46 | 0.9650 |

Same-config repeat PSNR/SSIM was 39.60/0.9932 with guardrail off and 32.58/0.9873 with guardrail on. This single-prompt compile probe is not a universal predictor ranking; guardrail-on did not demonstrate a stable benefit.

<details markdown="1">
<summary>📖 BeziCast Config Parameters</summary>

| Parameter | Type | Default | Description |
|:---|:---|:---|:---|
| `bezicast_history` | `int` | 6 | Real-anchor FIFO capacity, in [2, 6]. |
| `bezicast_control_points` | `int` | 4 | Bernstein control points, in [2, history]. |
| `bezicast_ridge` | `float` | 0.5 | Non-negative Tikhonov coefficient; 0 selects `pinv` interpolation. |
| `bezicast_guardrail` | `bool` | False | Enable risk-based blending toward simplex-projected weights. |
| `bezicast_u_max` | `float` | 1.5 | Normalized query cap, at least 1. |
| `bezicast_beta_max` | `float` | 1.0 | Maximum guardrail blend, in [0, 1]. |
| `bezicast_rho` | `float \| None` | None | Risk threshold; None measures risk at `u=1`. CLI: `rho=auto`. |
| `bezicast_gamma` | `float` | 1.0 | Positive guardrail transition width. |
| `enable_calibrator` | `bool` | True | Enable the calibrator for hidden states. |
| `enable_encoder_calibrator` | `bool` | True | Enable the calibrator for encoder hidden states. |

</details>

## Residual Motion Calibrator: Sigma-Secant Extrapolation

<div id="residual-motion"></div>

**<span style="color:#c77dff;">Residual Motion</span>** ([SoftCache: Adaptive Step Size Caching for Diffusion Transformers](https://arxiv.org/abs/2610.22369), [code](https://github.com/ShimonMalnick/softcache)) is the predictor of SoftCache. It moves the cached residual along the secant of the last two real anchors, measured in the flow-matching sigma rather than the step count:

$$r(\sigma)=r_a+\beta\,\lambda\,(r_a-r_{a-1}),\qquad \lambda=\frac{\sigma-\sigma_a}{\sigma_a-\sigma_{a-1}}$$

With one real anchor it reuses that residual as is. Sigma coordinates keep the extrapolation right when the sigma grid is non-uniform, which is what SoftCache's jumps produce. It is not a better general calibrator. On plain DBCache it measured 0.5–1 dB PSNR below TaylorSeer order 1 at the same Cache Steps (table below), so for plain DBCache TaylorSeer remains the default pick. It needs a scheduler with flow-matching `sigmas`, read at the scheduler's own step index. With a pipeline this is `pipe.scheduler`. For transformer-only caching pass `residual_motion_scheduler=` to `enable_cache` along with `num_inference_steps`.

```python
from cache_dit import DBCacheConfig, ResidualMotionCalibratorConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(
    max_warmup_steps=4,
    max_cached_steps=-1,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    residual_diff_threshold=0.12,
  ),
  calibrator_config=ResidualMotionCalibratorConfig(),
)
```

```bash
python3 -m cache_dit.generate flux --cache-config 'type=DBCache' --calibrator-config type=residual_motion,beta=1.0
```

FLUX.1-dev, 1024², 50 steps, guidance 3.5, 8 DPG prompts, A100-40GB, bf16, no compile, DBCache F1B0 with the default warmup. PSNR / SSIM / LPIPS are against the uncached 50-step image.

| `residual_diff_threshold` | Speedup | Cache Steps | TaylorSeer(1) | Residual Motion (β=1) |
|:--|--:|--:|:--|:--|
| 0.24 | 3.38x | 36.5 | 20.44 / 0.782 / 0.191 | 19.92 / 0.763 / 0.213 |
| 0.6 | 4.39x | 40 | 15.17 / 0.593 / 0.470 | 14.13 / 0.530 / 0.573 |

With `max_cached_steps=0` it is bit-identical to no cache (8/8).

<details markdown="1">
<summary>📖 Residual Motion Config Parameters</summary>

| Parameter | Type | Default | Description |
|:---|:---|:---|:---|
| `residual_motion_beta` | `float` | 1.0 | Fraction of the anchor secant to apply, in [0, 1]. |
| `enable_calibrator` | `bool` | True | Enable the calibrator for hidden states. |
| `enable_encoder_calibrator` | `bool` | True | Enable the calibrator for encoder hidden states. |

</details>

## DMD Calibrator: Dynamic Mode Decomposition

<div id="dmd"></div>

**<span style="color:#c77dff;">DMD (Dynamic Mode Decomposition)</span>** is an **exponential-basis** forecasting calibrator, serving as a drop-in alternative to TaylorSeer's polynomial basis. DMD here refers to Dynamic Mode Decomposition (Schmid 2010; the SVD-regularised multivariate generalisation of Prony's method, 1795), **not** Distribution Matching Distillation.

### Mathematical Principle

**TaylorSeer (Polynomial Basis)** models the cached feature stream as a Taylor series expansion around the last compute step:

$$Y(t) \approx Y(0) + \frac{dY}{dt}\bigg|_0 \cdot t + \frac{d^2Y}{dt^2}\bigg|_0 \cdot \frac{t^2}{2!} + \cdots + \frac{d^nY}{dt^n}\bigg|_0 \cdot \frac{t^n}{n!}$$

where the derivatives are estimated via divided differences from recent compute-step snapshots. This is a **local polynomial approximation** — accurate near the anchor point but diverges as the extrapolation horizon $t$ grows, because $t^n$ grows without bound for $n \geq 1$.

**DMD (Exponential Basis)** instead models the feature stream as the output of a linear dynamical system:

$$Y_{t+1} \approx A \cdot Y_t$$

where $A$ is the linear propagator identified from the snapshot history. The exact solution of a linear ODE $\dot{Y} = LY$ is a sum of exponentials:

$$Y(t) = \sum_{j} c_j \cdot \phi_j \cdot e^{\lambda_j t} = \Phi \cdot \text{diag}(e^{\lambda_k t}) \cdot b$$

where $\Phi$ are the DMD modes (eigenvectors), $\lambda_j$ are the eigenvalues, and $b = \Phi^+ Y_0$ are the mode amplitudes. The forecast at horizon $k$ is:

$$Y_{t+k} \approx \Phi \cdot (\lambda^k \odot b)$$

The key insight: **a polynomial is only a local truncation of the exponential solution class, and diverges under extrapolation; the exponential basis is exact on that class.**

### Fitting Procedure

At each full-compute step, DMD records the computed tensor as a snapshot. At an approximation step:

1. **Uniform tail extraction**: Takes the longest uniformly spaced suffix of the snapshot history (mixed spacings would corrupt the fit since the propagator advances exactly one snapshot-spacing per application).
2. **Propagator identification**: Identifies the linear propagator $A$ via one economy SVD of the $[d, n]$ snapshot matrix with spectrum-based rank truncation (this rejects noise). Given snapshots $X = [Y_0, \ldots, Y_{n-1}]$ and $X' = [Y_1, \ldots, Y_n]$:
   - Compute SVD: $X = U \Sigma V^H$
   - Truncate to rank $r$: $\tilde{A} = U_r^H X' V_r \Sigma_r^{-1}$
3. **Eigendecomposition** (cached per window): $\tilde{A} = W \Lambda W^{-1}$, then $\Phi = X' V_r \Sigma_r^{-1} W$, $b = \Phi^+ Y_n$.
4. **Forecast**: $Y_{t+k} = \Phi \cdot (\Lambda^k \odot b)$ — advancing the horizon by eigenvalue powers is cheap (no re-decomposition).

Below the 4-snapshot identifiability floor (one complex pole needs two real degrees of freedom, so one oscillatory mode requires 3 snapshot pairs), DMD transparently falls back to the Taylor expansion it also maintains internally. For example:

```python
import cache_dit
from cache_dit import DBCacheConfig, DMDCalibratorConfig

# DBCache + DMD Calibrator for flow-matching models
cache_dit.enable_cache(
  pipe,
  cache_config=DBCacheConfig(
    max_warmup_steps=8,
    max_cached_steps=-1,
    Fn_compute_blocks=8,
    Bn_compute_blocks=0,  # Bn=0 since DMD replaces Bn calibrator
    residual_diff_threshold=0.12,
  ),
  calibrator_config=DMDCalibratorConfig(
    dmd_history=6,  # snapshot window length (5-6 typical)
    dmd_rank=0,     # 0 = automatic SVD rank selection
    dmd_ridge=1e-8, # Tikhonov regularisation
  ),
)
```

<div align="center">
  <p align="center">
  <b>DMD vs Vanilla (no cache)</b>, FLUX.1-dev, 50 steps, seed 42
  </p>
  <img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/dmd/dmd_vs_vanilla.png" width=460px>
</div>


<div align="center">
  <p align="center">
  <b>DMD vs TaylorSeer Calibrator</b>, FLUX.1-dev, ~3.2x cache acceleration
  </p>
  <img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/dmd/dmd_vs_taylorseer.png" width=460px>
</div>


Quantitative comparison on 12 DrawBench prompts (LPIPS/PSNR vs own uncached image, CLIP = prompt alignment):

<div align="center" markdown="1">

| Calibrator | LPIPS ↓ | PSNR (dB) ↑ | CLIP ↑ |
|:---|:---:|:---:|:---:|
| TaylorSeer | 0.78 | 11.8 | 0.27 |
| **DMD** | **0.38** | **19.8** | **0.32** |

</div>

**Important**: The `dmd_history` parameter controls how many recent compute-step snapshots are retained. A longer history does not always help — the feature dynamics drift across timesteps (the propagator is non-autonomous), so a window of 5–6 is typically the sweet spot. Below 4 uniformly spaced snapshots, DMD automatically falls back to TaylorSeer.

<details markdown="1">
<summary>📖 DMD Config Parameters</summary>

| Parameter | Type | Default | Description |
|:---|:---|:---|:---|
| `dmd_history` | `int` | 6 | Snapshot window length per stream. ≥ 4 uniformly spaced snapshots needed before exponential fit engages. |
| `dmd_rank` | `int` | 0 | SVD truncation rank. 0 = automatic (drop modes below 1e-4 of leading singular value). |
| `dmd_ridge` | `float` | 1e-8 | Tikhonov regularisation term added to inverted singular values. |
| `enable_calibrator` | `bool` | True | Whether to enable the calibrator for hidden states. |
| `enable_encoder_calibrator` | `bool` | True | Whether to enable the calibrator for encoder hidden states. |

</details>

## FoCa Calibrator: Forecast then Calibrate

<div id="foca"></div>

**<span style="color:#c77dff;">FoCa (Forecast then Calibrate)</span>** is an **ODE-based** forecasting calibrator, serving as a drop-in alternative to TaylorSeer's polynomial basis and DMD's exponential basis. FoCa treats feature caching as an ODE integration problem — it pairs a BDF2 predictor with a Heun corrector to achieve stable long-skip prediction without training. [arXiv:2508.16211](https://arxiv.org/abs/2508.16211)

### Mathematical Principle

FoCa models the hidden feature evolution across denoising steps as a near-linear ODE:

$$\frac{d}{dt}\mathcal{F}(x_t^l) = g_\theta(\mathcal{F}(x_t^l), t)$$

While $g_\theta$ is not directly solvable, classical linear multi-step integration methods — which only depend on cached historical values — can integrate this ODE stably. FoCa's prediction at the current step is computed via the **Heun trapezoidal rule** anchored to the most recent full-compute step:

$$F_{pred} = F_{full} + \frac{\text{elapsed}}{2} \cdot \big( \text{deriv}_{full} + \text{deriv}_{curr} \big)$$

where:
- $F_{full}$ is the feature tensor at the most recent full-compute step
- $\text{elapsed}$ is the number of steps since that full-compute anchor
- $\text{deriv}_{full} = F_{full} - F_{full\_prev}$ is the reliable derivative at the anchor
- $\text{deriv}_{curr} = F_k - F_{km1}$ is the local derivative from the two most recent values

The Heun trapezoidal rule takes the **average** of the anchor derivative and the local derivative. When the feature evolution is near-linear, the average equals either derivative and FoCa matches linear extrapolation. When the local derivative deviates (cache drift), the anchor derivative pulls the prediction back toward the reliable trend — suppressing overshoot that would otherwise accumulate in recursive prediction. For example:

```python
import cache_dit
from cache_dit import DBCacheConfig, FoCaCalibratorConfig

# DBCache + FoCa Calibrator (zero-config)
cache_dit.enable_cache(
  pipe,
  cache_config=DBCacheConfig(
    max_warmup_steps=8,
    max_cached_steps=-1,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,  # Bn=0 since FoCa replaces Bn calibrator
    residual_diff_threshold=0.12,
  ),
  calibrator_config=FoCaCalibratorConfig(),
)
```
<details markdown="1">
<summary>📖 FoCa Config Parameters</summary>

| Parameter | Type | Default | Description |
|:---|:---|:---|:---|
| `enable_calibrator` | `bool` | True | Whether to enable the calibrator for hidden states. |
| `enable_encoder_calibrator` | `bool` | False | Whether to enable the calibrator for encoder hidden states. |
| `calibrator_cache_type` | `str` | `"residual"` | Cache type: `"residual"` or `"hidden_states"`. |

FoCA has no algorithm-specific hyper-parameters — the prediction formula adapts automatically to the step intervals.

</details>

## SVD-Cache Calibrator: Token × Channel Low-Rank Split

<div id="svd-cache"></div>

**<span style="color:#c77dff;">SVD-Cache</span>** is a **subspace-split** calibrator: instead of extrapolating the whole cached tensor, it decomposes it in the **token × channel plane** into a low-rank principal part and a high-frequency residual, smooths the principal part across steps, and freezes the residual. It needs no training and — unlike most subspace caching methods — **no offline calibration file**: the basis is estimated at run time from the first full-compute feature of the current inference. [arXiv:2601.07396](https://arxiv.org/abs/2601.07396)

> **Naming note**: SVD-Cache is a **caching** calibrator. It is unrelated to **SVDQuant** (`--quantize-config quant_type=svdq_*`), which is a weight-quantization backend. On the command line SVD-Cache is selected by `--calibrator-config "type=svd,..."` (the long form `type=svd-calibrator` is also accepted).

> ⚠️ **Measured status (FLUX.1-dev, 1024², 28 steps, seed 0, RTX PRO 5000, 2 prompts, torch 2.15.0, 2026-11-17)**: on this harness **neither predictor beats the plain-reuse baseline often enough to recommend it**, so treat SVD-Cache as reproduction/experimental support:
>
> | Configuration (rdt 0.12, 14/28 cached, ~1.9x) | latency | PSNR (dB) | SSIM |
> |---|---|---|---|
> | DBCache (plain reuse) | 8.85s | 23.11 | 0.8848 |
> | + TaylorSeer | 8.86s | **24.21** | **0.9123** |
> | + DMD | 8.91s | 23.49 | 0.9074 |
> | + SVD-Cache `predictor=ema` (β 0.9) | 9.48s | 20.62 | 0.8051 |
> | + SVD-Cache `predictor=taylor` (order 1) | 9.47s | 23.38 | 0.8882 |
> | + SVD-Cache `predictor=taylor` (order 1, τ 0.999 ⇒ k≈1100) | 9.51s | 23.81 | 0.8990 |
>
> | Configuration (rdt 0.6 + mcc 6, 23/28 cached, ~4.9x) | latency | PSNR (dB) | SSIM |
> |---|---|---|---|
> | DBCache (plain reuse) | 3.48s | 15.95 | 0.6023 |
> | + TaylorSeer | 3.48s | 15.63 | **0.6081** |
> | + SVD-Cache `ema` β 0.9 / β 0.5 | 4.13s | 15.04 / 15.89 | 0.5446 / 0.6006 |
> | + SVD-Cache `taylor` order 1 / order 2 | 4.12s | 15.56 / 15.71 | 0.5881 / 0.5832 |
>
> Reading it: (a) the **EMA** path is a convex blend of two real anchors, so it can only relax reuse — it never extrapolates, and `svd_beta → 0` reproduces plain reuse exactly (measured 15.89 vs 15.95 dB); (b) the **Taylor** path does extrapolate and recovers most of that loss (+2.8 dB at 1.9x), but still trails the plain `TaylorSeer` calibrator while costing ~0.6 s more per image; (c) the loss is **caused by freezing the residual**, not by the predictor: raising τ from 0.9 (k=5, residual ≈10% energy) to 0.999 (k≈1100) recovers +0.43 dB, and the same feature is what the plain `TaylorSeer` calibrator extrapolates instead of freezing. The measured rank at τ=0.9 is tiny (4–5/3072 for hidden states, 2/512 for encoder), matching the paper's claim. **For production use `--calibrator-config type=taylorseer` (or `type=dmd`).**

### Mathematical Principle

For a cached block tensor $Y \in \mathbb{R}^{N \times D}$ and a basis $V_C \in \mathbb{R}^{D \times k}$, $\sigma_C \in \mathbb{R}^{k}$ fitted on an earlier full-compute feature:

$$P(Y) = \underbrace{\left(\frac{Y V_C}{\sigma_C}\right)}_{U} \sigma_C V_C^\top, \qquad R = Y - P(Y)$$

$P(Y)$ is the part of the feature that lives in the retained principal subspace (the global structure), $R$ is everything else (the high-frequency tail). The forecast for a cached step is

$$\hat{F} = \mathcal{P}\!\left(P(Y)\right) + R$$

where $\mathcal{P}$ is the configured **predictor**:

- **`predictor="ema"`** (default) — the paper's per-step smoothing, $\mathcal{P} = \mathrm{EMA}_\beta$. Every full-compute step blends the new principal part in ($\hat{P} \leftarrow \beta \hat{P} + (1-\beta) P(Y)$) and every cached step advances the same blend one more tick towards the anchor, so the principal stream **lags**. It is bounded by construction ($\beta^j \to 0$, $\hat{F} \to Y_{anchor}$) and `svd_beta=0` reproduces plain reuse — but by the same token it can only interpolate between two real anchors, never extrapolate.
- **`predictor="taylor"`** — the paper's SVD + Taylor combination (Fig. 5(b)). A divided-difference Taylor ladder is kept on the **low-rank coefficients** $c = Y V_C$ (shape $[M, k]$, $k \approx 4$ here) and extrapolated by the elapsed step count, then projected back: $\mathcal{P}(P) = \left(\sum_i \frac{1}{i!} \Delta^i c \cdot e^i\right) V_C^\top$. The truncation acts as a low-pass filter on the derivative estimate, and the extra cost is one $[M,k] \times [k,D]$ GEMM per cached step.

- **Basis**: fitted once per stream per inference, with the rank chosen by retained energy — the smallest $k$ with $\sum_{i \leq k} \sigma_i^2 \geq \tau \sum_i \sigma_i^2$ ($\tau$ = `svd_tau`, default 0.9), then optionally capped by `svd_max_rank`. The rank actually used is logged (`SVD-Cache basis fitted: rank=k/…`). The basis is **frozen for the whole inference**: the Taylor ladder lives in it, so refitting would invalidate every stored coefficient.
- **Residual**: frozen from the last full-compute step. This is the assumption the measurements above contradict — the high-frequency tail moves *fastest* between steps, so freezing it is where the quality is lost.

The calibrator only replaces the `Bn_residual` operand of DBCache's fusion ($H(F_n)_t + R_{B_n}$); the threshold logic, the counters, and the skip granularity are untouched, exactly like TaylorSeer/DMD/FoCa.

```python
import cache_dit
from cache_dit import DBCacheConfig, SVDCalibratorConfig

# DBCache + SVD-Cache calibrator (the basis is fitted on the fly)
cache_dit.enable_cache(
  pipe,
  cache_config=DBCacheConfig(
    max_warmup_steps=8,
    max_cached_steps=-1,
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,  # Bn=0 since SVD-Cache replaces Bn calibrator
    residual_diff_threshold=0.12,
  ),
  calibrator_config=SVDCalibratorConfig(
    svd_tau=0.9,          # energy retained by the principal subspace
    svd_predictor="ema",  # "ema" (paper smoothing) or "taylor" (SVD + Taylor)
    svd_beta=0.9,         # EMA coefficient, only used by predictor="ema"
    svd_order=1,          # Taylor orders, only used by predictor="taylor"
    svd_max_rank=0,       # 0 = energy-based rank, uncapped
  ),
)
```

Or from the command line:

```bash
python3 -m cache_dit.generate flux --cache-config 'type=DBCache' \
        --calibrator-config "type=svd,tau=0.9,beta=0.9" --save-path flux.cache.svd.png
python3 -m cache_dit.generate flux --cache-config 'type=DBCache' \
        --calibrator-config "type=svd,predictor=taylor,order=1,tau=0.9" --save-path flux.cache.svd.taylor.png
```

<details markdown="1">
<summary>📖 SVD-Cache Config Parameters</summary>

| Parameter | Type | Default | Description |
|:---|:---|:---|:---|
| `svd_tau` | `float` | 0.9 | Cumulative squared-singular-value energy retained by the principal subspace, in (0, 1]. Smaller keeps a smaller subspace. |
| `svd_predictor` | `str` | `"ema"` | How the principal part is forecast: `"ema"` (paper smoothing) or `"taylor"` (SVD + Taylor, paper Fig. 5(b)). |
| `svd_beta` | `float` | 0.9 | EMA coefficient of the principal stream in [0, 1); only used by `predictor="ema"`. 0 reproduces plain reuse. |
| `svd_order` | `int` | 1 | Taylor orders kept by `predictor="taylor"`; ignored by `"ema"`. |
| `svd_max_rank` | `int` | 0 | Hard cap on the retained rank; 0 keeps the energy-based choice. |
| `enable_calibrator` | `bool` | True | Whether to enable the calibrator for hidden states. |
| `enable_encoder_calibrator` | `bool` | True | Whether to enable the calibrator for encoder hidden states. |
| `calibrator_cache_type` | `str` | `"residual"` | Cache type: `"residual"` or `"hidden_states"`. |

The basis is fitted once per stream, so the cost is dominated by a single economy SVD (`O(N·D²)`) plus 2 thin GEMMs per full-compute step; the extra memory is roughly 3× one block group plus the `D × k` basis.

</details>

## TaylorSeer vs HiCache vs BRACE vs BeziCast vs DMD vs FoCa vs SVD-Cache: When to Use Which

<div align="center" markdown="1">

| Aspect | TaylorSeer (Polynomial) | HiCache (Damped Hermite) | BRACE (Barycentric rational) | BeziCast (Bernstein/Bezier) | DMD (Exponential) | FoCa (ODE Heun) | SVD-Cache (Low-rank split) |
|:---|:---|:---|:---|:---|:---|:---|:---|
| **Basis** | Polynomial: $\sum \frac{d^nY}{dt^n} \frac{t^n}{n!}$ | Damped Hermite: $\sum \frac{\Delta^nY}{n!}\sigma^n H_n(\sigma t)$ | Adapted Chebyshev-weighted rational aggregation | Tikhonov-stabilized Bernstein equivalent weights | Exponential: $\Phi \cdot (\lambda^k \odot b)$ | ODE Heun trapezoidal rule | Principal subspace $V_C,\sigma_C$ over the token × channel plane |
| **Anchor** | Most recent full-compute step | Most recent full-compute step | FIFO of ≤3 real full-compute steps | FIFO of ≤6 real full-compute steps | Sliding snapshot window (≥4) | Most recent full-compute step | Most recent full-compute step |
| **Extrapolation** | Diverges as $t^n \to \infty$ | Bounded: order $n$ damped by $\sigma^{2n}$ | Rational; supports non-uniform logical-step anchors | Clipped query with optional simplex guardrail | Bounded when $\lvert\lambda\rvert \leq 1$ | Moderate: Heun averaging suppresses overshoot | Bounded: converges back to plain reuse |
| **Per-step cost** | O(1) | O(1) — same ladder as TaylorSeer | O(C) tensor multiply-adds | Small CPU fit + O(K) tensor multiply-adds | O(1) per skip (cached SVD+eig per window) | O(1) — 4 tensor ops | 2 thin GEMMs per compute step, one add per skip |
| **Hyper-parameters** | `taylorseer_order` (default 1) | `hicache_order` (default 2, ≤4), `hicache_sigma` (default 0.5) | `brace_capacity` (default 3), `brace_gamma` (default 0.7) | `bezicast_history`, `bezicast_control_points`, `bezicast_ridge`, optional guardrail | `dmd_history`, `dmd_rank`, `dmd_ridge`, `dmd_svd_precision` | **None** — auto-adaptive | `svd_tau`, `svd_beta`, `svd_max_rank` |
| **Best for** | DiT DDPM | Aggressive caching with long skip intervals; re-sweep `sigma` per model and threshold | Experimental derivative-free forecasting; validate per model | Experimental non-uniform fitting and over-weight control | Flow-matching | General-purpose; simpler than DMD | Reproduction only — `ema` sits below plain reuse, `taylor` recovers it but trails TaylorSeer (see the measured note above) |
| **Memory** | 2× tensors (derivative ladder) | 2× tensors (shared with TaylorSeer) | C× tensors (real-anchor FIFO) | K× tensors (real-anchor FIFO) | `history` × tensors (snapshot window) | 4× tensors (F_k, F_km1, F_full, F_full_prev) | 3× tensors + `D×k` basis |

</div>

Here is an example of the comparison among DBCache only, DBCache + TaylorSeer, DBCache + FoCa, and DBCache + DMD. In this case, DMD shows better performance than TaylorSeer and FoCa in terms of both image quality and prompt alignment. However, the best choice of calibrator may vary across models and use cases, so we recommend users to try out different calibrators to find the best fit for their specific scenario. (NVIDIA L20, FLUX.1-dev, 28 steps, residual_diff_threshold=0.5, max_continuous_cached_steps=6)

<div align="center" markdown="1">

|Baseline| DBCache Only | + TaylorSeer | + FoCa | + DMD |
|:--:|:--:|:--:|:--:|:--:|
|28 steps| cached 17 steps| cached 17 steps| cached 17 steps| cached 17 steps|
|<img src=https://github.com/vipshop/cache-dit/raw/main/docs/assets/cache_compare/flux.1024x1024.C0.png width=150px />|<img src=https://github.com/vipshop/cache-dit/raw/main/docs/assets/cache_compare/flux.1024x1024.C0_DBCache_F1B0_W8I1M0MC6_R0.5_CFG0_T0O0_S17.png width=150px />|<img src=https://github.com/vipshop/cache-dit/raw/main/docs/assets/cache_compare/flux.1024x1024.C0_DBCache_F1B0_W8I1M0MC6_R0.5_CFG0_T1O1_S17.png width=150px />|<img src=https://github.com/vipshop/cache-dit/raw/main/docs/assets/cache_compare/flux.1024x1024.C0_DBCache_F1B0_W8I1M0MC6_R0.5_CFG0_FoCa_S17.png width=150px />|<img src=https://github.com/vipshop/cache-dit/raw/main/docs/assets/cache_compare/flux.1024x1024.C0_DBCache_F1B0_W8I1M0MC6_R0.5_CFG0_DMDH6_S17.png width=150px />|

</div>

## SCM: Steps Computation Masking

<div id="steps-mask"></div>


The <span style="color:#c77dff;">steps_computation_mask</span> parameter adopts a step-wise computation masking approach inspired by [LeMiCa](https://github.com/UnicomAI/LeMiCa) and [EasyCache](https://github.com/H-EmbodVis/EasyCache). Its key insight is that **early caching induces amplified downstream errors, whereas later caching is less disruptive**, resulting in a **non-uniform** distribution of cached steps. 

|LeMiCa: Non-Uniform Cache Steps|LeMiCa: Cache Errors|EasyCache: Transformation rate Analysis|
|:---:|:---:|:---:|
|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/lemica.png" width=383px>|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/lemica_0.png" width=235px>|<img src="https://github.com/vipshop/cache-dit/raw/main/docs/assets/easy_cache_0.png" width=343px>|

It is a list of length num_inference_steps indicating whether to compute each step or not. <span style="color:#c77dff;">1 means must compute, 0 means use dynamic or static cache</span>. If provided, will override other settings to decide whether to compute each step. Please check the [📚examples/steps_mask](https://github.com/vipshop/cache-dit/blob/main/examples/api/run_steps_mask.py) for more details.

You do not have to spell out the mask yourself: set <span style="color:#c77dff;">steps_computation_mask_policy</span> to a predefined policy and cache-dit generates the mask with `steps_mask(total_steps=num_inference_steps, mask_policy=...)`, exactly like `--cache-config 'DBCache,mask_policy=fast'` on the CLI. The policy requires `num_inference_steps`; an explicit `steps_computation_mask` always wins over the policy. Every schedule with `num_inference_steps >= 1` is covered: `1`-`3` steps compute every step, `4`/`6` steps keep their distilled-model constants, and `5`/`7` steps cache only the single middle step (`[1, 1, 0, 1, 1]` and `[1, 1, 0, 1, 1, 1, 1]`), so the first and last steps always compute.

```python
from cache_dit import DBCacheConfig

cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(
    num_inference_steps=28,
    # Same masks as --cache-config 'DBCache,mask_policy=fast'.
    steps_computation_mask_policy="fast",
    steps_computation_policy="dynamic",
  ),
)
```


```python
from cache_dit import DBCacheConfig, TaylorSeerCalibratorConfig

# Scheme: Hybrid DBCache + SCM + TaylorSeer
cache_dit.enable_cache(
  pipe_or_adapter,
  cache_config=DBCacheConfig(
    # Basic DBCache configs
    Fn_compute_blocks=8,
    Bn_compute_blocks=0,
    # NOTE: warmup steps is not required now!
    residual_diff_threshold=0.12,
    # LeMiCa or EasyCache style Mask for 28 steps, e.g, 
    # SCM=111111010010000010000100001, 1: compute, 0: cache.
    steps_computation_mask=cache_dit.steps_mask(
      # e.g: slow, medium, fast, ultra (short aliases: s, m, f, u).
      mask_policy="fast", total_steps=28,
      # Or, you can use bins setting to get custom mask.
      # compute_bins=[6, 1, 1, 1, 1], # 10
      # cache_bins=[1, 2, 5, 5, 5], # 18
    ),
    # The policy for cache steps can be 'dynamic' or 'static'
    steps_computation_policy="dynamic",
  ),
  calibrator_config=TaylorSeerCalibratorConfig(
    taylorseer_order=1,
  ),
)

```

As we can observe, in the case of **static cache**, the image of `SCM Slow S*` (please click to enlarge) has shown **obvious blurriness**. However, the **Ultra** version under **dynamic cache** (`SCM Ultra D*`) still maintains excellent clarity. Therefore, we prioritize recommending the use of dynamic cache while using `SCM: steps_computation_mask`.


|Baseline|SCM S S*|SCM S D*|SCM F D*|<span style="color:#c77dff;">SCM U D*</span>|+TS|+compile|+FP8 +Sage|  
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
|24.85s|15.4s|17.1s|11.4s|8.2s|8.2s|7.1s|4.5s|
|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/flux.NONE.png" width=95px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/static.png" width=95px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/flux.DBCache_F1B0_W8I1M0MC0_R0.15_SCM1111111101110011100110011000_dynamic_T0O0_S8.png" width=95px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/flux.DBCache_F1B0_W8I1M0MC0_R0.2_SCM1111110100010000100000100000_dynamic_T0O0_S15.png" width=95px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/flux.DBCache_F1B0_W8I1M0MC0_R0.3_SCM111101000010000010000001000000_dynamic_T0O0_S19.png" width=95px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/flux.DBCache_F1B0_W8I1M0MC0_R0.35_SCM111101000010000010000001000000_dynamic_T1O1_S19.png" width=95px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/flux.DBCache_F1B0_W8I1M0MC0_R0.35_SCM111101000010000010000001000000_dynamic_T1O1_S19.png" width=95px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/flux.C1_Q1_float8_DBCache_F1B0_W8I1M0MC0_R0.35_SCM111101000010000010000001000000_dynamic_T1O1_S19.png" width=95px>|

<p align="center">
  Scheme: <b><span style="color:#c77dff;">DBCache + SCM(steps_computation_mask) + TaylorSeer</span></b>, L20x1, S*: static cache, <b>D*: dynamic cache</b>, <br><b>S</b>: Slow, <b>F</b>: Fast, <b>U</b>: Ultra Fast, <b>TS</b>: TaylorSeer, FP8: FP8 DQ, Sage: SageAttention, <b>FLUX.1-Dev</b>, <br>Steps: 28, HxW=1024x1024, Prompt: "A cat holding a sign that says hello world"
</p>

|DBCache + SCM Slow S*|DBCache + SCM Ultra D* + TaylorSeer + compile| 
|:---:|:---:|
|15.4s|7.1s|
|<img src="https://github.com/vipshop/cache-dit/raw/main//assets/steps_mask/static.png" width=460px>|<img src="https://github.com/vipshop/cache-dit/raw/main/assets/steps_mask/flux.DBCache_F1B0_W8I1M0MC0_R0.35_SCM111101000010000010000001000000_dynamic_T1O1_S19.png" width=460px>|

<p align="center">
<b>Dynamic Caching is all you need!</b> The <b>Ultra</b> fast version under dynamic cache (<b>SCM Ultra D*</b>) <br>maintains <b>better clarity</b> than the slower static cache one (<b>SCM Slow S*</b>).
</p>

## MCC: Multiple Cache Contexts within a single Denoising Loop

Users can use <span style="color:#c77dff;">force_refresh_step_hint</span> param to provide a step index hint (integer number) to force refresh the cache. If provided, the cache will be refreshed at the beginning of this step. This is useful for some cases where the input condition changes significantly at a certain step. Default None means no force refresh. For example, in a 100-step inference, setting force_refresh_step_hint=25 will refresh the cache before executing step 25 and view the remaining 75 steps as a new inference context.

The hint counts completed transformer calls (`hint > 0`; values `<= 0` are ignored). Non-separate CFG keeps the exact previous trigger (`get_current_transformer_step() == hint - 1`). Under `enable_separate_cfg=True`, refresh is aligned to CFG pair boundaries: it fires at the first pair start (`transformer_executed_steps` even) with `transformer_executed_steps >= hint`, so hints set as `get_current_transformer_step() + 1` (the chunk-boundary convention used by Kandinsky S2V / CausVid hooks) still refresh immediately on the next pass and never split a cond/uncond pair.

![alt text](https://github.com/vipshop/cache-dit/raw/main/docs/assets/mcc.png)

The <span style="color:#c77dff;">force_refresh_step_policy</span> is a helper parameter for <span style="color:#c77dff;">force_refresh_step_hint</span> and can be set to "repeat" or "once". <span style="color:#c77dff;">repeat</span> means we will refresh the cache at each time the step index hint occurs, while <span style="color:#c77dff;">once</span> means we will only refresh the cache at the first occurrence of the step index hint. This is useful for some cases where the input condition changes significantly at a certain step in each inference loop.  e.g., if force_refresh_step_hint=25 and the inference has 100 steps, then the cache will be refreshed at:  

- <span style="color:#c77dff;">once</span> policy: step 25, treat the remaining steps as a new inference context, no more refresh after step 25;  
- <span style="color:#c77dff;">repeat</span> policy: step 25, 50, 75, treat the steps between each refresh as a new inference context.  

These usages are useful for cases like **GLM-Image** and **Helios-14B** Video Generation models, where the input condition changes significantly at the middle step of the denoising process. For example:

```python
# Helios-14B
cache_dit.enable_cache(
  pipe_or_adapter,
  # Cache config with force refresh hint and policy for Helios-14B.
  cache_config=DBCacheConfig(
    ...,
    # Update cache context per num_inference_steps (e.g, 50) since Helios-14B
    # will split the num_frames into multiple chunks and do multiple passes 
    # of transformer denoise loop, and the cache context should be refreshed 
    # at the end of each loop to ensure the previous cache will never be used
    # in the next loop.
    force_refresh_step_hint=50,
    force_refresh_step_policy="repeat",
  ),
)

# GLM-Image
cache_dit.enable_cache(
  pipe_or_adapter,
  # Cache config with force refresh hint and policy for GLM-Image.
  cache_config=DBCacheConfig(
    ...,
    # Since 'image' parameter is used in input_data, we have set the value of
    # force_refresh_step_hint to the number of prompts x number of images
    # which is 1 x 1 = 1 here. GLM-Image will do processing for the prompt
    # and image at each pipeline inference by calling the transformer, so,
    # we need to force refresh the cached hidden states at after the
    # preprocessing done.
    force_refresh_step_hint=1,
    force_refresh_step_policy="once",
  ),
)
```
