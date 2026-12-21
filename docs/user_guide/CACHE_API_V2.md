# Per-Block Cache V2

Cache v2 is a DBCache execution model that moves cache control from a collapsed stack wrapper to per-block dispatch while preserving the stock transformer loop. It is the default for auto cache and an opt-in for registered/manual adapters.

Select it explicitly with `DBCacheConfig(mode="v2")`; `"block"` is an alias. Non-auto cache defaults to v1 (`mode="v1"` or the alias `"stacks"`), while `AutoBlockAdapter` and `enable_cache(..., auto=True)` default to v2 when the mode is omitted. Use `mode="v1"` to opt auto cache into the legacy implementation.

V1 and V2 will coexist long-term: V2 is not a replacement for V1, and V1 is not deprecated. Existing V1 adapters and lowering passes remain supported. For new model cache integrations, prefer designing and validating V2 per-block dispatch first; keep V1 where its established lowering or compatibility path is the better fit. This is an integration preference, not a mandated migration or a change to the non-auto default.

## Why Cache V2

Cache v1 wraps a group of transformer blocks in one `CachedBlocks_*` module and replaces the transformer loop. This creates a compact call path, but it also removes per-index execution context from the original loop:

- block arguments that depend on the layer index must be moved into the cached wrapper or into each block by a legacy v1 normalization pass;
- per-layer KV lookup, conditional skips, auxiliary streams and loop-side control updates must be absorbed by the patch;
- when upstream model code changes, the patched copy of the loop must be maintained in lockstep;
- block signatures and loop behavior differ between models, so model-specific patching grows with every new family.

Cache v2 keeps the original `transformer.forward` and loop. It installs a dispatcher around each physical block call and lets the stock loop continue to provide per-index arguments, layer ordering, KV lookup, branches and output structure. Model-specific semantics that the dispatcher cannot infer from a block signature alone are declared explicitly through `V2Contract`.

![V1 stack collapse versus V2 per-block dispatch](../assets/cache_v2_v1_vs_v2.png)

The key shift is the scheduling unit:

- **v1**: one stack-level cache wrapper owns the loop; legacy normalization passes rewrite the model forward and block signatures before caching.
- **v2**: each block forward is dispatched independently; the stock loop stays intact, and no v1 lowering pass is applied.

V2 does not silently fall back to v1. If an operation cannot be represented safely, v2 either computes that pass in full or raises an explicit error.

## Runtime Architecture

V2 is assembled through `CachedAdapter.cachify` and uses one `BlockDispatchInstaller`
(alias `BlockCacheInstaller`) per transformer plus one `BlockCoordinator` per logical block
stack.

![Cache V2 runtime architecture](../assets/cache_v2_runtime_architecture.png)

### Assembly and lifecycle

1. `CachedAdapter.cachify` resolves the effective mode from an explicit request, an already installed mode, the adapter's probed mode, or the context default: v2 for auto cache and v1 otherwise. Mixed explicit modes are rejected before any model rewrite.
2. For `mode="v2"`, the adapter metadata, `V2Contract` and any registered `v2_normalization` recipe are applied before `install_block_cache`. No v1 lowering pass is called; the registered normalization pass prepares the canonical block surface first.
3. `BlockDispatchInstaller` registers transformer pre/post hooks and creates one `BlockCoordinator` per block stack. Installation is pending until the first transformer forward, so it runs after external setup such as parallelism, quantization or compilation.
4. On the first forward, the installer wraps each physical block's `forward` (or `_old_forward` when accelerate offload owns the outer forward). It saves the original callable and signature, preserves `transformer.forward`, and starts the coordinator for that stack.
5. `disable_cache` calls the installer's `release()` path, restoring only wrappers still owned by the installer and removing its hooks. A v1 lowering pass rewrite is irreversible and cannot be undone by `disable_cache`.

### Stock pass

Each transformer pass runs through the original loop:

- the pre-hook calls `coordinator.begin(inputs)`;
- every block call enters its dispatcher with the original arguments and keyword arguments;
- the dispatcher binds the evolving streams through `BlockContract`, advances the stack cursor, and either runs the original block forward or reconstructs its output from cached residual state;
- the post-hook calls `coordinator.finish()` to validate decisions, cache injection, residual storage and special-pass bookkeeping.

`BlockContract` isolates model I/O differences from scheduling. It resolves the hidden and optional encoder streams by name, validates read-only inputs, replaces streams for a computed block, and rebuilds the stock return template. `BlockCoordinator` owns the phase machine (`prefix`, `skipping`, `computing`, `tailing`), stream transport checks, residual buffers and cumulative counters.

## Pass Lifecycle and Contracts

A single v2 transformer pass first passes through a contract gate, then enters the ordinary DBCache state machine when the pass is cacheable.

![Inside one V2 transformer pass](../assets/cache_v2_pass_lifecycle.png)

### Ordinary DBCache flow

Let a stack have `N` blocks, `F = Fn_compute_blocks`, and `B = Bn_compute_blocks`.

1. **Fn prefix**: blocks `0 .. F-1` always compute. At the Fn decision boundary, the coordinator forms the Fn residual relative to the input hidden state:
   `rFn = hF - h0`.
2. **Decision**: the shared context policy evaluates `can_cache` using the Fn residual (or hidden-state diff when L1 mode is enabled), warmup and cached-step limits, residual threshold, step mask and any forcing reason.
3. **Miss**: the Mn region computes, both residuals are stored (`rFn` and `rBn = hMn - hF`), and the Bn tail computes normally. The pass records a normal denoising step.
4. **Hit**: block kernels in the Mn region are skipped. At the Bn boundary the coordinator replays `hF + rBn`, counts one cached step, and lets the Bn tail compute from the reconstructed state.
5. **Finish**: the pass must contain exactly one Fn decision; a cache hit must perform exactly one replay; a computed pass must store its Bn boundary; and conditional skip signatures must remain stable.

The residual equations and `Fn`/`Bn` roles are the same as v1 DBCache. V2 changes where the decisions are applied, not the residual-caching policy. Cache hits reconstruct with a few floating-point reassociation operations, so hit outputs are numerically close to a full-compute pass rather than guaranteed bitwise identical; forced full-compute passes remain exact.

### Contract gate

The pre-forward gate translates model-level inputs into one of four execution classes:

| Gate outcome | Triggered by | Pass behavior |
|---|---|---|
| Ordinary | No forcing reason | Normal Fn/Mn/Bn cache policy |
| Forced denoising | `force_compute_all`, `force_compute_inputs`, forced KV-write mode | Compute every block; invalidate residual history; record the step |
| Auxiliary | `auxiliary_inputs`, auxiliary geometry/KV modes | Compute every block; do not advance the sampled step history; state-changing forced passes still invalidate old residual history |
| Rejected | Unknown KV mode, unsafe control input, geometry or stream contract violation | Raise before cached reconstruction |

A control or hint input must not be applied a different number of times when Mn blocks are skipped. V2 therefore does not treat loop-side side effects as cacheable: affected passes compute fully instead of risking a wrong result. `forced_compute_passes` and zero `cached_steps` on those passes are intentional.

### `V2Contract`

`V2Contract` declares the stock-model semantics that are not encoded by a `ForwardPattern` alone:

| Area | Fields | Purpose |
|---|---|---|
| Streams and output template | `hidden_name`, `encoder_name`, `hidden_output_index`, `readonly_names` | Identify the evolving streams, support aliases such as `x`, `gen_seq` or `audio_hidden_states`, choose the hidden output slot, and assert that conditioning tensors keep identity across blocks |
| Conditional control flow | `allow_conditional_skips` | Permit a stable, CFG-branch-local skip signature across the Fn/Bn boundary; the decision block must remain the same physical block in every branch |
| Forced and auxiliary passes | `force_compute_all`, `force_compute_inputs`, `auxiliary_inputs`, `geometry_inputs`, `auxiliary_geometry_inputs` | Route full-compute passes, distinguish normal denoising steps from auxiliary history, and detect token-geometry changes |
| KV state | `allowed_kv_modes`, `force_compute_kv_modes`, `auxiliary_kv_modes`, `kv_mode_input`, `kv_mode_attribute`, `refresh_on_mode_transition`, `refresh_kv_modes` | Declare extract/write/capture/inject/read protocols, KV-writing passes, one-shot refresh at read transitions and KV mode stored on an object instead of a kwarg |

There is no parallel switch on the contract: cache v2 wraps the block callable a planner leaves in
place, so CP, TP and their combination run on top of the per-block dispatch. A normalized surface
declares which axes it accepts through `NormalizedModelContract.allowed_parallel_axes` and which
pass each axis requires through `required_passes_by_axis`.

A model adapter can keep the legacy v1 normalization pass it needs for v1 lowering and attach `v2_contract=V2Contract(...)` for v2. For the migrated model families, `BlockAdapter` automatically attaches the registered normalized-v2 surface and `NormalizationRecipe` (see below); for ordinary stock models, the default contract is sufficient. When a normalized surface is active, its scheduling fields (`hidden_name`, `encoder_name`, `force_compute_*`, `auxiliary_*`, geometry and KV fields) are authoritative over the legacy `V2Contract` fields. Conflicting non-default legacy values raise `NormalizationGuardError` in `validate_surface_compatibility()`; automatic attach keeps the caller's explicit contract and skips surface attachment with a warning, while adapters that require a normalized surface (`v2_normalization_required`) fail closed with an unsupported reason for v2.

`normalized_surface` may also carry `allowed_parallel_axes` and `required_passes_by_axis`. An axis with no named pass needs no extra pass; an axis that names a pass requires that pass to be present in the model's `NormalizationRecord`. All 18 registered v2 surfaces declare these axes explicitly (17 auto-registered surfaces plus Qwen-Image 2.1's `qwen_image21.cp`); an empty set rejects every identified parallel axis and also rejects an unidentifiable parallelized model. When a surface allows at least one axis and the transformer reports parallelized without readable axis config, v2 keeps the stock-surface compatibility behavior: it warns once and validates only identifiable axes.

### Safety invariants

V2 checks the assumptions required for cached identity replay:

- the Fn and replay streams must retain object identity between block calls;
- tensor `_version` checks reject in-place mutation of cached streams by the stock loop;
- read-only conditioning tensors must keep identity across blocks;
- repeated, out-of-order or reentrant block indices are rejected;
- a cached pass cannot cross Fn without a decision or perform replay more than once;
- conditional skip signatures are validated per CFG branch, and the Fn decision block cannot move between branches;
- duplicate modules in one stack and transformers rewritten by a v1 lowering pass outside a parallel plan are rejected before block wrappers are installed.

## Usage

### Python pipeline API

```python
import cache_dit
from cache_dit import DBCacheConfig

cache_config = DBCacheConfig(
  mode="v2",
  Fn_compute_blocks=1,
  Bn_compute_blocks=0,
  residual_diff_threshold=0.12,
  max_warmup_steps=1,
)

cache_dit.enable_cache(pipe, cache_config=cache_config)
output = pipe(...)
cache_dit.disable_cache(pipe)
```

The explicit shortcut also works and creates a default `DBCacheConfig` when no cache config is supplied:

```python
cache_dit.enable_cache(pipe, mode="v2")
```

`mode="block"` is an alias for `"v2"`. The aliases `"v1"` and `"stacks"` select the stack-collapsed implementation, which remains the default for registered/manual adapters. Auto cache defaults to v2 when no mode is specified; set `mode="v1"` explicitly to use auto with the legacy implementation.

### Normalized model surfaces

Normalized-v2 is a model preparation layer implemented under `cache_dit.normalization`. It uses
registered `NormalizationPass` implementations to prepare a cache-friendly model surface before
block instrumentation is installed. A stock surface stays the default when no normalization pass is
needed.

```python
# Qwen-Image 2.1 with two-GPU context parallelism: the normalized surface is selected on its own
cache-dit-generate qwen_image_21 \
  --cache-config 'DBCache,mode=v2' \
  --parallel-config 'ulysses=2'
```

A model whose parallel planner installs its split/gather through a normalization pass (Qwen-Image
2.1 context parallelism) selects the matching normalized surface when `enable_cache` is asked for
parallelism; no environment switch is involved. Registered passes are declared by
`BlockAdapter.v2_normalization` together with a `NormalizedModelContract` on
`V2Contract.normalized_surface`. Model implementations live in
`cache_dit.normalization.passes.<model_name>.py`; each pass declares `PassCapabilities.uses`
(`cache`, `cp`, or both). The installer captures the final forward signature at the first
forward and validates the `NormalizationRecord` before wrapping blocks. Normalization passes must
finish before cache-v2 instrumentation; normalization after instrumentation is rejected.

Structural transforms applied after normalization re-anchor the record's `state_dict` key digest
through `sync_normalization_record()`: tensor-parallel sharding, quantization, SVDQ few-shot
materialization, quantized checkpoint loading, and `remove_quantization_stats`. Sanctioned
SVDQ-FP8 `fused_mlp` patches that replace a top-level FLUX or Qwen-Image 2.1 block forward are
attributed through the record's baseline surface-signature digest; any other observed top-level
forward signature change still fails validation. Qwen-Image 2.1 normalization must run before
fused-MLP patches, so enable cache before quantizing.

All 18 model families that previously relied on legacy v1 `PatchFunctor` passes now have
registered normalized-v2 surfaces. Registration is lazy and tolerant of missing optional upstream
symbols. The surfaces are attached automatically to adapters by exact `ModelTargetSpec` through
`attach_v2_normalization()` (and by the registry wrapper); Qwen-Image 2.1 keeps its opt-in CP
surface (`qwen_image21.cp`) selected by requested parallel axes or an existing normalization record.
The metadata-only surfaces (DiT, Flux, Chroma, Cosmos3-Omni, HunyuanDiT, QwenImage-ControlNet,
BriaFibo2, LTX2/Echo, ZImage-ControlNet, Ernie-Image, SANA-WM Refiner, GLM-Image) declare stream
names, output slots, auxiliary/geometry/KV policy and parallel axes without rewriting the stock
loop. Surfaces that must canonicalize loop-side work (HiDream, BriaFibo, WanVACE, WanAnimate2,
MotifVideo CP) install a versioned pass that folds that work into explicit block forwards or
per-layer lookups; they preserve block topology and `state_dict` keys and never set `_is_patched`. The legacy v1 lowering passes remain available
through `cache_dit.caching.v1.lowering`; v2 never runs them. New integrations should register
passes with `cache_dit.normalization` instead of legacy wrappers and declare every parallel axis
explicitly in `NormalizedModelContract`.

### Re-enable and mode switching

- Calling `enable_cache` again without an explicit mode inherits the installed mode, including v2.
- `enable_cache` writes the resolved mode back to the supplied `DBCacheConfig`. Reusing that object
  therefore reuses the resolved mode; use a fresh config when an independent auto/non-auto default
  is intended, or set `mode` explicitly.
- Explicitly requesting a different mode on an active or rewired installation raises an error.
- After disabling a model that has already been rewritten by a v1 lowering pass, create a fresh model before enabling v2. The v1 rewrite is not reversible through `disable_cache`. In particular, a model that ran v1 with parallelism and was rewritten by its family's legacy `PatchFunctor` is rejected by v2 unless the adapter explicitly marks that parallel legacy rewrite v2-safe (Wan-Animate-2); recreate the model instead.
- Enabling v1 on a model that already carries a normalization record (including a metadata-only v2 surface) is rejected by `PatchFunctor.apply` with `ValueError`; disable cache and recreate the model rather than trying to switch a normalized model back to v1 in place.
- Explicit mixed modes through `ParamsModifier` are rejected before any v1 lowering pass is applied.

### CLI and YAML

```bash
python3 -m cache_dit.generate \
  black-forest-labs/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12,ws=1,mode=v2' \
  --sampling-config 'height=1024,width=1024,steps=28,seed=0'
```

For the Python `load_configs()` YAML schema:

```yaml
cache_config:
  mode: v2
  Fn_compute_blocks: 1
  Bn_compute_blocks: 0
  max_warmup_steps: 1
  residual_diff_threshold: 0.12
```

The `mode` field is also passed through the launch configuration, `cache_dit.serve`, and Ray worker configuration.

### Transformer-only use

For a transformer-only integration, create and normalize an adapter and provide a known inference step count for context refresh:

```python
from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern

adapter = BlockAdapter(
  transformer=transformer,
  blocks=transformer.transformer_blocks,
  forward_pattern=ForwardPattern.Pattern_3,
)

cache_dit.enable_cache(
  adapter,
  cache_config=DBCacheConfig(mode="v2", num_inference_steps=50),
)
```

Keep cache enablement before offload so the positional contract of the stock forward remains visible.

### Logs and statistics

V2 logs and reports physical scheduling counters per context:

| Counter | Meaning |
|---|---|
| `dispatch_blocks` | Block calls that entered a v2 dispatcher |
| `compute_blocks` | Dispatches that executed the original block forward |
| `decisions` | Fn cache decisions performed |
| `cached_steps` | Cache-hit replays applied |
| `forced_compute_passes` | Whole transformer passes forced to full computation by the contract gate; counted once per pass, not per block |

`forced_compute_passes` counts whole transformer passes rather than blocks or cached steps: it increments once at the start of a pass when the contract gate adds a forcing reason, so every block in that pass runs the stock forward and the pass performs no cache hit. Forcing reasons include `force_compute_all`, an enabled `force_compute_inputs` input, a geometry change on `geometry_inputs`, KV modes that must write caller-owned state (`extract` and forced/write modes), and the first `cached` pass that refreshes residual history after `extract`; auxiliary passes (`auxiliary_inputs`, auxiliary KV modes, and auxiliary-geometry changes) are counted in the same counter. The counter is cumulative across repeated runs until the context is reset, and zero `cached_steps` on those passes is expected rather than a cache miss. For example, a 40-step Qwen-Image 2.1 run contributes two forced passes per run (`kv_cache_mode="extract"` and the first `cached` pass after it), while ordinary FLUX.1-dev runs have none.

In Ray workers, cumulative context counters are exposed as `dispatch_blocks_total`, `compute_blocks_total`, `decisions_total`, `cached_steps_total` and `forced_compute_passes_total`. The per-request `cached_step_indices` and `cfg_cached_step_indices` fields describe the current request and restart for each request.

## V1 vs V2

| Dimension | V1 (non-auto default) | V2 (auto default, or `mode="v2"`) |
|---|---|---|
| Scheduling unit | One collapsed stack wrapper | One dispatcher per physical block |
| Transformer forward | Rewritten by stack wrapper / v1 lowering pass | Stock `transformer.forward` preserved |
| Block loop | Collapsed by cached wrapper | Stock loop order and per-index calls preserved |
| Model-specific hooks | Legacy v1 lowering passes rewrite signatures and loop-side state | Registered normalized-v2 passes and `V2Contract` declare stock streams, output order, KV/auxiliary policy and parallel axes |
| Loop-side side effects | Moved into block or wrapper | Left in stock loop; unsafe cached passes become forced or auxiliary full compute |
| Module layout | Wrapped block list | Original modules and `state_dict` layout preserved |
| Installation | At cache assembly | Pending until first forward; restores owned wrappers on release |
| Per-layer KV / branches | Must be preserved through patching | Naturally retained by stock loop |
| Statistics | Context step cache statistics | Context counters plus per-block dispatch/compute counters |
| Mode fallback | N/A | Never falls back to v1 silently |
| Primary scope | General existing cache implementations and model patches | DBCache stock-loop scheduler with explicit per-model contracts |

The two implementations share cache contexts, calibrator configuration, residual buffer policy, summary hooks and the public `enable_cache` / `disable_cache` lifecycle.

## Coverage

Cache v2 currently covers all 18 concrete v1 functor families plus related shared-contract paths.
Each migrated family registers a normalized-v2 surface (for example `hidream.v2`, `bria_fibo.v2`,
`wan_vace.v2`, `motif_video.v2` and `qwen_image21.cp`) that adapter construction attaches
automatically by exact target:

| Family | V2 normalized surface and contract | Normal pass | Special-pass behavior / parallel axes |
|---|---|---|---|
| DiT | `dit.v2`; default two-stream `Pattern_3` | Caches normally | CP Ulysses/Ring (`cp_ulysses`, `cp_ring`), no TP |
| Flux | `flux.v2`; ControlNet samples force compute | Caches normally | ControlNet block/single samples compute fully; CP Ulysses/Ring + TP |
| Chroma | `chroma.v2`; same as Flux across dual/single stacks | Caches normally | ControlNet samples compute fully; CP Ulysses/Ring + TP |
| Cosmos3-Omni | `cosmos3.v2`; `gen_seq` hidden, `und_seq` encoder, output slot 1 | Caches denoised generation stream and encoder stream | No parallel planner |
| HiDream | `hidream.v2`; loop-stream work lifted into explicit outer/inner block forwards | Caches normally with real hits | No full-compute fallback; no parallel planner |
| HunyuanDiT | `hunyuan_dit.v2`; default dual-stream contract, ControlNet samples force compute | Caches normally | ControlNet samples compute fully; TP only |
| QwenImage-ControlNet | `qwen_image_controlnet.v2`; targets the base `QwenImageTransformer2DModel` (plain Qwen-Image shares the surface), ControlNet samples force compute | Caches without samples | ControlNet sample passes compute fully; CP Ulysses + TP (no ring, so ring is rejected for plain Qwen-Image too) |
| QwenImage21 | `qwen_image21.cp`; extract/cached KV lifecycle | Normal and prefix-KV passes cache | `extract` and first `cached` pass compute fully; parallelism selects the normalized surface; CP Ulysses + TP |
| WanVACE | `wan_vace.v2`; per-layer indexed control hints replace the mutable pop list | Caches with hints normally | Every hint resolves by layer index exactly once; CP Ulysses/Ring + TP |
| WanAnimate2 | `wan_animate_2.v2`; conditional layer skip, extract/cached KV | Sampled passes cache with CFG-local layer-9 skip | `extract` is auxiliary full compute; `wan_animate_2.cp` is required for CP Ulysses; CP Ulysses + TP (no ring) |
| LTX2 / Echo | `ltx2.v2`; `audio_hidden_states` second stream, read-only text conditioning, geometry/auxiliary inputs declared | Video and audio streams cache together | STG, modality isolation and changed-coordinate tiles are auxiliary full compute; CP Ulysses/Ring + TP |
| BriaFibo | `bria_fibo.v2`; loop-lift pass folds per-layer text projections into explicit block forwards | Caches normally with real hits | No full-compute fallback; CP Ulysses + TP (no ring) |
| BriaFibo2 | `bria_fibo2.v2`; `x` hidden stream, per-layer text bundles retained | Caches normally | Injection bundles stay inside stock loop; CP Ulysses + TP (normalized CP needs no extra pass) |
| MotifVideo | `motif_video.v2`; three local block stacks over shared module lists | All non-empty groups cache | `motif_video.cp` required for CP Ulysses; CP Ulysses + TP (no ring) |
| ZImage-ControlNet | `zimage_controlnet.v2`; `x` hidden stream, ControlNet samples force compute | Ordinary ZImage caches normally | ControlNet samples compute fully; CP Ulysses/Ring + TP |
| GLM-Image | `glm_image.v2`; KV mode read from `kv_caches[layer].mode` | Read and skip branches cache after refresh | `write` computes every layer; first `read` refreshes history; TP only |
| Ernie-Image | `ernie_image.v2`; `x` hidden-only stack | Caches normally | CP Ulysses + TP (no ring) |
| SANA-WM Refiner | `sana_wm_refiner.v2`; per-layer sliding-window KV, no parallel support | `inject` passes cache | Pre/post-RoPE captures compute fully; chunk-boundary `inject` refreshes history; no CP/TP |
| SANA-WM stage 1 | Stock `x` hidden-only contract (no legacy pass file) | Caches normally | Positional conditioning remains in stock loop; CP structurally refused, TP supported |

The coverage is verified by CPU tests that instantiate tiny real diffusers classes with random weights, without loading checkpoints or accessing the network:

- `tests/api/test_cache_v2.py`: scheduler math, lifecycle, mode inheritance, mixed-mode guards, in-place checks, CP residual compatibility, Ray statistics, and compiled block tracing (regional and whole-module).
- `tests/api/test_cache_v2_basic_functors.py`: DiT, Flux, Chroma, Cosmos3, HiDream and HunyuanDiT.
- `tests/api/test_cache_v2_kv_functors.py`: QwenImage ControlNet/2.1, WanVACE/WanAnimate2, LTX2/Echo.
- `tests/api/test_cache_v2_stream_functors.py`: BriaFibo/BriaFibo2, MotifVideo, ZImage-ControlNet.
- `tests/api/test_cache_v2_state_functors.py`: GLM-Image, Ernie-Image, SANA-WM stage 1/refiner.
- `tests/api/test_cache_v2_normalized_passes.py`: lifecycle, explicit parallel axes, scheduling-field precedence/conflict guards, legacy-pass-to-surface binding, explicit-contract attachment behavior, `mc=0`/hit checks for the basic/stream/state harness families, and `auto=True` deferred/eager surface preservation (including HiDream and WanAnimate2 canonicalizing surfaces). The remaining families' hit/KV behavior is covered by the kv/state suites above.
- `tests/api/test_cache_v2_models.py`: the hot set (FLUX.1/2/3, MiniMax-H3(-Image), Qwen-Image 2.1, Wan2.2) plus the Wave 1 default-contract set (SD3, PixArt, Sana, Lumina, CogVideoX, Mochi, AuraFlow, HunyuanDiT, CogView3Plus/4, EasyAnimate, Allegro, OmniGen), with hit assertions, `mc=0` bit-exactness on the registered-adapter path and `auto=True` smoke arms. HunyuanDiT's auto probe is refused by design (the stock loop accumulates `skips` per layer and reads them afterwards), so that family uses the registered adapter.
- `tests/api/test_seacache_v2.py`: SeaCache probe × v2 (`mc=0` bit-exactness, SEA-gated hits and rejection above the threshold, AB step index, lifecycle/re-enable, transformer-only schedule inference, forced-pass anchor clearing, disabled-path guard, dual-stack anchor isolation).

The v2 regression matrix is exercised by the files above. It checks `mc=0` bit-exactness against stock output, verifies that v2 never applies a v1 lowering wrapper (PatchFunctor) while a fresh v1 model still does, asserts real `cached_steps > 0` with `compute_blocks < dispatch_blocks` for cacheable paths, requires `compute_blocks == dispatch_blocks` for forced paths, and validates per-layer KV population and output numerics on hit passes.

## Compatibility and Limits

- **Cache type**: v2 implements DBCache scheduling. SoftCache is intentionally out of cache v2 support scope (it depends on transformer-level padded calls and live scheduler regridding); it remains v1-only, v2 rejects it explicitly, and future v2 support is not planned.
- **SeaCache probe**: verified with v2 on CPU tiny models (see `tests/api/test_seacache_v2.py`). The v2 decision reuses the same `can_cache` entry and Fn-anchor prefixes as v1; `residual_diff_threshold >= 1.0` short-circuits the SEA comparison as in v1, and `mc=0` skips the comparison while anchors are still built. v2-specific behavior: forced passes skip the cache decision (`can_cache`) but still count in `decisions`, and a `preserve_history=False` forced pass clears the SEA anchors, so the next cacheable pass always misses once. Each stack owns an independent context and anchor; its own AB schedule index advances once per pass, so every stack reads `schedule[step]` on the same pass instead of consuming N entries through v1's shared counter. SeaCache × v2 × CP/TP/compile/Ray, scheduler-derived AB schedules, separate CFG, and L1-diff probe prefixes remain unverified.
- **Compile and graphs**: regional `compile_repeated_blocks` (`--compile-config 'transformer'`) and whole-module `torch.compile(..., fullgraph=False)` are supported: per-block Python scheduling and cache decisions stay outside compiled graphs, computed block bodies are traced into compiled regions, and skipped blocks are reconstructed from cached state. Per-block scheduling requires Python graph breaks, so `fullgraph=True` and CUDA Graph are rejected for v2 (use `fullgraph=False` / regional compile; the cache layer does not plan to support `fullgraph=True` or CUDA Graph under either v1 or v2). A transformer or block already compiled with `fullgraph=True` is refused while `enable_cache` runs and again at v2 install if a compiled marker appears before the first forward; this covers `torch.compile(module, fullgraph=True)`, `module.compile(fullgraph=True)`, `module.forward = torch.compile(module.forward, fullgraph=True)` and block-level `block.compile(fullgraph=True)`. Left to Dynamo the failure would surface during tracing, after the dispatchers were installed, as `Unsupported: Skip calling torch.compiler.disable()d function`. Compiling with `fullgraph=True` after the cache is already installed can only be reported by Dynamo while tracing. Stacks whose blocks hold per-layer tensors of differing shapes may trigger per-shape Dynamo specializations past `recompile_limit` and fall back to eager with numerically correct output.
- **Parallelism**: v2 wraps the block callable a planner leaves in place, so CP, TP and their combination run on top of the per-block dispatch; the contract carries no parallel refusal. A planner that rewrites the block forward does not change the block's I/O contract (parameter names, output slots) which is what v2's dispatch reads, and the hit decision is already all-reduced across ranks (`CachedContextManager.similarity`). A normalized surface still declares which axes it accepts (`allowed_parallel_axes`) and which pass each axis requires (`required_passes_by_axis`); all 18 registered v2 surfaces declare them explicitly, with unsupported axes fail-closed (for example HiDream/Cosmos3/SANA-WM Refiner allow none, HunyuanDiT/GLM-Image allow only `tp`, and Qwen-Image 2.1/BriaFibo/WanAnimate2/MotifVideo/Ernie-Image allow `cp_ulysses` + `tp` without ring). For Qwen-Image 2.1 the stock surface selects the `qwen_image21.cp` normalized surface automatically when parallelism is requested, so `--parallel-config 'ulysses=2' --cache-config 'DBCache,mode=v2'` resolves it without a process-level switch. Verified on real hardware at default size: Qwen-Image 2.1 CP2 4.14 s / CP2+compile 3.66 s / TP2 4.73 s / TP2+compile 4.27 s / CP2+TP2 3.02 s / CP2+TP2+compile 2.73 s (all with `Cache V2 Stats` 6400 / 2370 / 200 / 130 / 10, identical to single card; its normalized surface allows `cp_ulysses` and `tp` but no ring); FLUX.1-dev CP2+compile 5.27 s / CP4 (Ulysses4) 3.54 s / CP4+compile 3.18 s / TP2 5.85 s / TP2+compile 5.16 s / Ring2 5.46 s / Ring2+compile 4.99 s / Ring4 4.31 s / Ring4+compile 4.07 s / USP (Ulysses2 + Ring2) 3.56 s / USP+compile 3.36 s (all with `Cache V2 Stats` 7980 / 4620 / 140 / 60 / 0, identical across ranks). The FLUX Ring/USP arms use the default native attention backend; cache-dit's Sol-Attn backend remains pure-Ulysses only. An axis cache-dit cannot identify is rejected when the surface allows no parallel axes and reported once as a warning (validating only identifiable axes) when the surface allows at least one; other models' CP4/ring/USP combinations and ring on normalized surfaces remain unverified.
- **Fused Qwen-Image 2.1**: cache-dit's fused `_QwenImage21Pipeline` / fused transformer explicitly rejects `mode="v2"`; use the stock `QwenImage21Pipeline` with v2 or use v1.
- **Model semantics**: do not rely on automatic generic probing to invent KV, control or auxiliary semantics. Registered adapters carry the required `V2Contract`; complex custom models should provide an explicit contract. `AutoBlockAdapter` adopts a registered contract only when its stream names match what the probe observed, and refuses a contract that contradicts it; an explicit contract keeps its own fields/recipe, merges a compatible registered normalized surface, fails closed when a required surface conflicts, and is stream-checked the same way; a hidden-only probe pattern (`Forward_H_only`) never reads `encoder_name`, so the default contract's encoder name is not treated as a conflict for Qwen-Image 2.1's hidden-only blocks; see [Unified Cache APIs](./CACHE_API.md#autoblockadapter-under-cache-v2).
- **Quantization and offload**: TorchAO `float8_per_row` × v2 is verified on FLUX.1-dev and Qwen-Image 2.1 at default size; generic `layerwise` offload × v2 is verified on FLUX.1-dev only (see the table below). SVDQuant, cache-dit native FP8/FP4, MXFP4, `cpu_offload`, `sequential_cpu_offload` and the AdaLN modes are not verified with v2. `enable_cache` must run before quantization and before offload.
- **Zero-hit passes are intentional**: ControlNet-sample passes, KV `extract`/`write` passes, control-hint passes that cannot be proven cache-stable and auxiliary/geometry passes may always report zero cached steps because the contract gate forces full computation. HiDream, BriaFibo and WanVACE now canonicalize their loop-side work on registered v2 surfaces, so their ordinary passes cache normally (`cached_steps > 0`, `forced_compute_passes == 0`).
- **V1 rewrite irreversibility**: a v1 lowering pass rewrites the model in place and `disable_cache` cannot undo it; recreate the model if you need the unpatched surface back. A transformer rewritten by a v1 lowering pass outside a parallel plan is rejected by v2. A parallel planner rewrite is accepted only for adapters that explicitly declare that rewrite v2-safe (Wan-Animate-2); adapters that require a normalized surface fail closed otherwise, so recreate the model before enabling v2.
- **Floating point**: cached hit reconstruction can differ from full computation by a few ulps due to reassociation; `mc=0` and forced full-compute passes are exact against stock execution.

For general cache APIs and AutoBlockAdapter usage, see [Unified Cache APIs](./CACHE_API.md). For the base residual-caching algorithm, see [DBCache Design](./DBCACHE_DESIGN.md).

## Verified combinations (2026-12-16)

Measured at default size with `seed=0`, `--warmup 2 --repeat 3 --cache-summary`, default inductor,
using `--launcher local`.

`Stats` is the `Cache V2 Stats` line of the run, read as
`dispatch_blocks / compute_blocks / decisions / cached_steps / forced_compute_passes`: how many
block calls entered a v2 dispatcher, how many of those executed the original block forward (the
rest were reconstructed from cached state), how many Fn cache decisions were taken, how many
cache-hit replays were applied, and how many passes the contract gate forced to compute in full.
A cacheable arm hits the cache when its `cached_steps > 0` and `compute_blocks < dispatch_blocks`;
a forced pass shows `cached_steps == 0` and `compute_blocks == dispatch_blocks`.

| Model | Arm | Inference (s) | Stats |
|---|---|---:|---|
| FLUX.1-dev 1024²×28 | no cache | 16.70 | — |
| | v2 eager | 9.72 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + `float8_per_row` | 7.99 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + `float8_per_row` + compile | 4.18 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + `layerwise` offload | 11.61 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + `layerwise` (`async_transfer=false`) | 17.37 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + `layerwise` + compile | 10.77 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + TP2 | 5.85 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + TP2 + compile | 5.16 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ulysses2 + compile | 5.27 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ulysses4 | 3.54 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ulysses4 + compile | 3.18 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ring2 | 5.46 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ring2 + compile | 4.99 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ring4 | 4.31 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ring4 + compile | 4.07 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ulysses2 + Ring2 (USP) | 3.56 | 7980 / 4620 / 140 / 60 / 0 |
| | v2 + Ulysses2 + Ring2 (USP) + compile | 3.36 | 7980 / 4620 / 140 / 60 / 0 |
| Qwen-Image 2.1 1024²×40 | no cache | 16.25 | — |
| | v2 eager | 6.34 | 6400 / 2370 / 200 / 130 / 10 |
| | v2 + `float8_per_row` | 5.78 | 6400 / 2370 / 200 / 130 / 10 |
| | v2 + `float8_per_row` + compile | 3.47 | 6400 / 2370 / 200 / 130 / 10 |
| | v2 + TP2 | 4.73 | 6400 / 2370 / 200 / 130 / 10 |
| | v2 + TP2 + compile | 4.27 | 6400 / 2370 / 200 / 130 / 10 |
| | v2 + Ulysses2 | 4.14 | 6400 / 2370 / 200 / 130 / 10 |
| | v2 + Ulysses2 + compile | 3.66 | 6400 / 2370 / 200 / 130 / 10 |
| | v2 + Ulysses2 + TP2 | 3.02 | 6400 / 2370 / 200 / 130 / 10 |
| | v2 + Ulysses2 + TP2 + compile | 2.73 | 6400 / 2370 / 200 / 130 / 10 |

Every v2 arm keeps the same hit rhythm as single-card v2 eager, with `cached_steps > 0` and
`compute_blocks < dispatch_blocks`. Per-rank counters were collected for every multi-rank arm
(`CACHE_DIT_FORCE_ONLY_RANK0_LOGGING=0`) and agree across ranks; the 4-rank Ulysses4, Ring4 and
USP arms all report `7980 / 4620 / 140 / 60 / 0` on every rank. PSNR / SSIM against the no-cache
baseline (skimage): FLUX v2 31.72 dB, v2+fp8 23.84 dB, v2+fp8+compile 22.25 dB, Ulysses4
28.66 / 30.89 dB (eager / compile, SSIM 0.96048 / 0.96473), Ring2 28.68 / 27.92 dB (0.96569 /
0.95673), Ring4 27.62 / 28.44 dB (0.95913 / 0.96534), USP 28.53 / 29.02 dB (0.96594 / 0.95923);
Qwen-Image 2.1 v2 31.01 dB / 0.94152, v2+fp8 28.64 dB, v2+fp8+compile 28.28 dB, v2+Ulysses2
31.01 dB / 0.94152, v2+TP2 30.94 dB / 0.94158, v2+TP2+compile 30.92 dB, v2+Ulysses2+compile
30.92 dB / 0.94122, v2+Ulysses2+TP2 30.94 dB / 0.94158, v2+Ulysses2+TP2+compile 30.92 dB /
0.94163. The fp8 drop is quantization loss (fp8 vs unquantized v2: 24.26 dB on FLUX, 31.77 dB on
Qwen-Image 2.1); visual inspection of the fp8+compile, Ulysses4+compile, Ring4+compile and
USP+compile images shows no phantom objects or structural damage. `layerwise` offload peaked at
22.54 GB with `async_transfer=true` and 2.68 GB without.

### Auto adapter × `float8_per_row` × parallelism (2026-12-16)

Measured with `--cache-config 'DBCache,mode=v2,auto=true,stacks_policy=all' --quantize-config
'float8_per_row'`, same default size, seed, warmup/repeat and default inductor as above.
(`stacks_policy=all` was explicit at measurement time; it is the default policy now, so the flag
is no longer required.)

| Model | Parallel | Eager (s) | + compile (s) | Stats (per rank, final) | PSNR / SSIM vs base (eager / compile) |
|---|---:|---:|---:|---|---|
| FLUX.1-dev 1024²×28 | Ulysses2 (CP2) | 5.31 | 3.32 | `transformer_blocks` 2660 / 1580 / 140 / 60 / 0; `single_transformer_blocks` 5320 / 3100 / 140 / 60 / 0 | 23.07 / 22.45 dB; 0.92149 / 0.90931 |
| | TP2 | 5.85 | 3.28 | same two stacks | 25.00 / 23.06 dB; 0.93672 / 0.91822 |
| | Ulysses2 + TP2 | 3.66 | 2.37 | same two stacks | 24.57 / 23.22 dB; 0.92577 / 0.91566 |
| Qwen-Image 2.1 1024²×40 | Ulysses2 (CP2) | 3.62 | 2.53 | 6400 / 2370 / 200 / 130 / 10 | 28.64 / 28.28 dB; 0.92379 / 0.91760 |
| | TP2 | 4.64 | 2.94 | 6400 / 2370 / 200 / 130 / 10 | 29.49 / 28.21 dB; 0.92777 / 0.91686 |
| | Ulysses2 + TP2 | 2.72 | 2.51 | 6400 / 2370 / 200 / 130 / 10 | 29.49 / 28.21 dB; 0.92777 / 0.91686 |

- Every arm hit the cache (`cached_steps > 0`, `compute_blocks < dispatch_blocks`) and all ranks
  reported identical counters (collected with `CACHE_DIT_FORCE_ONLY_RANK0_LOGGING=0`).
- FLUX.1-dev with `auto=True` caches both stacks under the default `all` policy, each with its own
  context and Fn decision (120 cached replays total across the two stacks, 60 each). The explicit
  `stacks_policy=longest` policy caches only `single_transformer_blocks`, whose residual diff
  stays above 0.12, yielding zero hits; the `min_stack_blocks` guard (default 8) keeps short
  auxiliary stacks such as MiniMax-H3's `token_refiner` out of the automatic selection.
- Qwen-Image 2.1 `auto=True` applies the registered normalization recipe before parallelism, so
  its deferred probe lands on the `qwen_image21.cp` surface instead of the CP planner's legacy
  `QwenImage21PatchFunctor` fallback and keeps the same `6400 / 2370 / 200 / 130 / 10` rhythm.
  Re-verified on 2 GPUs: the CP2+`float8_per_row` eager arm runs in 3.60 s with the same stats and
  produces an image byte-identical to the earlier run. Its TP2 and CP2+TP2 images are bit-identical
  for this seed (Ulysses attention redistributes data without changing per-head arithmetic).
- Visual inspection of the auto+`float8_per_row`+CP2+compile images shows no phantom objects or
  structural damage.
