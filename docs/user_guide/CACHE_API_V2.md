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

### Pass-level failure atomicity

Both v1 (`CachedBlocks_Pattern_Base` and `CachedBlocks_Pattern_3_4_5`) and v2 take a lightweight snapshot of context semantic state when a cacheable pass begins and restore it if the pass fails:

- **Rolled back**: `executed_steps`, `transformer_executed_steps`, the accumulated step/diff counters, continuous-cached-step counters, `_bn_value_stored` flags, the `cached_steps`/`cfg_cached_steps` and `residual_diffs`/`cfg_residual_diffs` lists, the `buffers` dict, and the mutable state of the four calibrator slots (`calibrator`, `encoder_calibrator`, `cfg_calibrator`, `cfg_encoder_calibrator`), including per-state containers (`states` mapping and each state object's attributes). Snapshots copy Python containers and keep tensor references without cloning tensors; built-in cache contexts and calibrators rebind tensors rather than mutating stored tensors in place. Custom calibrators that mutate already-stored tensor payloads in place are outside this guarantee.
- **Not rolled back**: physical cumulative scheduling counters on `BlockCoordinator` (`total_dispatch_calls`, `total_compute_calls`, `total_decision_calls`, `total_apply_cache_calls`, exposed by `coordinator.stats()` and Ray `*_total` fields). After a failed pass they can temporarily exceed the rolled-back context-level `cached_steps` until the context is reset. Warn-once flags are also not rolled back.
- **SoftCache excluded**: SoftCache (`enable_softcache=True`, v1-only) rewrites scheduler sigmas in place on its jump path, which cannot be rolled back; no pass snapshot is taken when SoftCache is enabled.

In v2, `_pre_forward` and `BlockCoordinator.begin()` run under a `try` guard, and block dispatchers attach an `always_call=True` forward hook. If a pre-hook or the transformer forward raises, PyTorch invokes that hook with `output=None` and v2 calls `abort_pass()` on every coordinator instead of running `finish()` or `apply_stats_hooks`, so a pass that failed after cache injection never commits a phantom hit. If `finish()` itself raises, PyTorch has already marked the always-called hook as called and will not invoke it again; `begin()` therefore starts with an idempotent `abort_pass()` that lazily rolls back any unfinished pass before starting the next one. Releasing an installer (for example via `disable_cache` or an install failure path) also calls `abort_pass()` on its coordinators rather than silently dropping an open snapshot. Passes with `record_step=False` (auxiliary passes) are also snapshotted whenever they clear residual history (`preserve_history=False`), so an exception on such a pass restores the prior buffers. If snapshotting itself fails on an exotic custom calibrator or cyclic/non-standard container, cache-dit logs one warning and runs the pass **without** rollback (baseline behavior) rather than failing forward. `apply_stats` on a non-registered context name logs one warning per context and leaves `module._cached_steps` unchanged rather than raising inside a post-forward hook. With `torch.compile(..., fullgraph=False)` the snapshot and rollback helpers run through `torch.compiler.disable`, so graph breaks around scheduling do not trace tensor-free container bookkeeping.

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

`normalized_surface` may also carry `allowed_parallel_axes` and `required_passes_by_axis`. An axis with no named pass needs no extra pass; an axis that names a pass requires that pass to be present in the model's `NormalizationRecord`. All 18 registered v2 surfaces declare these axes explicitly (17 auto-registered surfaces plus Qwen-Image 2.1's `qwen_image21.cp`); an empty set rejects every identified parallel axis and also rejects an unidentifiable parallelized model (pure CFG branches on an initialized cache-dit CFG mesh with `cfg_size == 2` and a size-1 `_flat_mesh` are not classified as unidentifiable parallel axes because v2 issues no cross-rank cache-decision reduction for them). When a surface allows at least one axis and the transformer reports parallelized without readable axis config, v2 keeps the stock-surface compatibility behavior: it warns once and validates only identifiable axes.

### Safety invariants

V2 checks the assumptions required for cached identity replay and residual baseline integrity:

- the Fn and replay streams must retain object identity between block calls;
- tensor `_version` checks reject in-place mutation of cached streams by the stock loop;
- saved residual baselines must stay unmodified inside blocks on compute passes that record and preserve history (`record_step` and `preserve_history`): `original_hidden` is `_version`-checked before the Fn residual subtraction (and before `mark_step_begin()` / `can_cache`), and `fn_hidden` / `fn_encoder` are `_version`-checked across each Mn block's execution while its residual baseline is still being computed. Block-internal in-place mutation raises `RuntimeError` (`residual baseline`) and the failed pass is rolled back via its pass snapshot (loop-level stream updates between blocks keep the replay-transport checks above). Because this check compares the version counter of the captured baseline tensor objects, it skips inference-mode tensors (which have no version counter), does not observe writes that bypass version counters (such as `.data`, NumPy views or raw storage writes), and does not flag loop-level stream updates between blocks (those keep the replay-transport checks above; where hooks rematerialize streams, such as CP gather views, the replay-transport check remains the backstop);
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
forward signature change still fails validation. Qwen-Image 2.1's normalization pass still must
run before SVDQ fused-MLP patches (`qwen_image21` normalization raises `NormalizationGuardError`
if SVDQ fused patches are already present). Passing `quantize_config` to `enable_cache(...)`
satisfies this automatically because non-deferred `CachedAdapter.apply` runs the registered
`v2_normalization` recipe and installs cache hooks first, followed by parallelism and then
quantization; cache v2's block dispatchers then wrap block forwards lazily on the first root
forward inside `_pre_forward` (before post-hook `few_shot` materialization). Once the v2
installer is installed, sanctioned SVDQ fused-MLP rewrites and `few_shot` materialization replace
the installer's underlying `original_forward` via `replace_block_forward()` instead of
overwriting `block.forward` (or an offload hook's outer `forward`), so the dispatcher stays
outermost and cache hits continue. Non-sanctioned top-level `block.forward` (or `_old_forward`)
overwrites are rejected with `RuntimeError` by `quantize()` (`verify_dispatch_wrappers`) rather
than silently bypassing the cache.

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
- `refresh_context(...)` on v2 validates every target context's merged `cache_config` against its stack sizes (`cache_type=DBCache`, SoftCache off, `Fn >= 1`, `Bn >= 0`, `Fn + Bn < N` for each stack's own `N`) and constructs all new `CachedContext` instances **before** swapping any of them into the context manager. If any context fails validation (for example `Fn=6` is valid for a 20-block stack but invalid for a second 6-block stack with `Fn + Bn >= N`, or `enable_softcache=True` is requested), `refresh_context` raises `ValueError` and every existing context, residual buffer, `_current_context` pointer and block hook stays untouched. Only after the whole batch is built are old buffers cleared and contexts replaced.
- A `ParamsModifier` that specifies only `calibrator_config` (without `cache_config`) is now merged correctly instead of being ignored, both in `enable_cache`/`_modify_context_params` and in `refresh_context` incremental kwargs.
- `set_context(name, **kwargs)` that triggers a boundary refresh (via `num_inference_steps` or `force_refresh_step_hint`) forwards `**kwargs` into the new `CachedContext`. Unknown keyword arguments on such a call now raise `TypeError` (previously hidden when the refresh was skipped); pass only valid `CachedContext` kwargs to `set_context`. Passing a `CachedContext` instance to `set_context` re-resolves it through the context registry by its `name` whenever that name is registered, so a caller holding an older reference to an already-replaced context operates on the live registered context instead of resurrecting a detached instance and re-refreshing every pass.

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

Keep cache enablement before offload so the positional contract of the stock forward remains visible (`enable_cache` first, then `layerwise_cpu_offload` / `cpu_offload` / `enable_model_cpu_offload`). Cache v2 does not bypass offload hooks: skipped Mn blocks are not called at all, so their onload pre-hooks do not fire on hit passes and weight H2D traffic drops in proportion to skipped blocks. See [Cache V2 and Offload](./OFFLOAD.md#cache-v2-and-offload) for measured H2D and wall-clock numbers, and keep in mind that `tp_sequence_parallel=True` rejects `layerwise`/`sequential_cpu_offload`/`svdq` offload and `tp_overlap=True` additionally rejects `cpu_offload` (these TP × offload combinations are rejected by configuration validation, not verified v2 hardware combinations).

#### Cross-request refresh on persistent contexts

When `enable_cache` wraps a bare `transformer` (or `FakeDiffusionPipeline` with `persistent_context=True`), the context is **persistent**: pipeline-level `reset_context` hooks do not run at the end of `pipe(...)`, so context lifetime is managed by `CachedContextManager.set_context` before each transformer pass. By contrast, a non-persistent `pipe(...)` wrapped with `enable_cache(pipe, ...)` resets its context for every pipeline call.

For a persistent context:

- **`num_inference_steps` (`> 0`) set on `DBCacheConfig`**: the next request refreshes automatically **pre-pass at the request boundary**, on the first `set_context` where `executed_steps >= num_inference_steps` — not one step into the new request and not only at `finish()`. Under `enable_separate_cfg=True`, refresh only happens at a CFG pair start (`transformer_executed_steps` even), never between the cond and uncond calls of the same pair. Calling `set_context` more than once before that first pass does not create extra refreshes, because the newly refreshed context already has `executed_steps == 0`. `num_inference_steps` values `<= 0` are ignored.
- **`num_inference_steps=None` (default)**: no automatic cross-request refresh happens on a persistent context. If you keep the same `num_inference_steps` across requests on a persistent context, either set `num_inference_steps` on the config so the boundary check above works, or call `cache_dit.refresh_context(transformer, num_inference_steps=...)` / `set_context(...)` between requests. If the step count changes from request to request, call `refresh_context` (or update config and call `set_context`) before each request. Inside `CachedContextManager`, calling `maybe_refresh()` with `cached_context=None` (the default, meaning the current context) now resolves `_current_context` via `if ... elif ...` rather than falling through into a dictionary lookup of `None` (which previously raised `ContextNotExistError`); passing a context name string still resolves that named context, and passing a `CachedContext` instance checks it directly.
- **`force_refresh_step_hint`**: only positive hints (`hint > 0`) are honored (`hint <= 0` is ignored). The hint unit is **completed transformer calls** (chunk hooks such as Kandinsky S2V and CausVid set `hint = get_current_transformer_step() + 1` to refresh on the very next call). Without separate CFG, the refresh fires on the unchanged condition `get_current_transformer_step() == hint - 1` (equivalent to `transformer_executed_steps == hint`). With `enable_separate_cfg=True`, it fires at the **first CFG pair boundary (`transformer_executed_steps` even) with `transformer_executed_steps >= hint`** — so an even boundary hint fires immediately on the next pair start (identical timing to non-separate CFG and to chunk hooks), an odd hint snaps forward to the pair boundary right after `hint` transformer calls have finished, and refresh never lands between cond and uncond or flips branch parity. `force_refresh_step_policy="once"` (default) clears the hint on the refreshed context; `"repeat"` keeps it and re-fires on the first pair boundary with `transformer_executed_steps >= hint` on the new context (after `hint` transformer calls for an even hint, or `hint + 1` for an odd hint).
- **KV/mode transition refresh**: `v2_mode_transition` refresh still takes precedence and is assumed to happen at request boundaries.
- **Auxiliary passes**: passes forced by `auxiliary_inputs` / auxiliary KV modes do not advance `executed_steps`, so they do not trigger `num_inference_steps` boundary refresh or advance the hint phase.

`enable_separate_cfg` defaults to `None` and is resolved via `BlockAdapterRegister.has_separate_cfg(...)`. Custom or unregistered pipelines that issue separate cond/uncond transformer calls per denoising step (and bare transformers driven by your own CFG loop) must pass `enable_separate_cfg=True` explicitly in `DBCacheConfig` so pair-boundary logic matches your loop.

**Runtime cadence guard for inferred `enable_separate_cfg` (v2 only, including default-v2 `auto=True`).** When `enable_separate_cfg` is left `None` (inferred rather than explicitly set by the caller), cache v2 checks the cadence of nominal step-recording transformer passes whose forward arguments carry a comparable `timestep` value. If a clean run of `timestep` values proves an unambiguous mismatch — `enable_separate_cfg=True` inferred but only one pass per `timestep` before `timestep` advances, or `enable_separate_cfg=False` inferred but two passes sharing one `timestep` before `timestep` advances — the pass is rolled back and raises `RuntimeError` with the `enable_separate_cfg` value to pass. The check deliberately skips auxiliary passes (`record_step=False`), any pass with a non-`None` KV mode, missing/NaN/unobservable `timestep` values, runs repeating the same `timestep` three or more times in a row, and the first run immediately adjacent to such an interruption. Explicit `enable_separate_cfg=True` or `False` — whether passed at `enable_cache`, through `refresh_context`, or through `ParamsModifier` — is treated as an acknowledged contract assertion and is never second-guessed (no error and no warning). If the caller explicitly changes `enable_separate_cfg` on a reused `DBCacheConfig` object before re-enabling it, that new explicit value is respected; reusing an unchanged, already-inferred config object as a fragment keeps it inferred instead of treating cache-dit's own inferred value as caller-explicit. `mode="v1"` is unchanged.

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

Ray cache diagnostics and cross-rank checks:

- `RayParallelEngine.cache_stats(logging=False)` and `RayPipelineEngine.cache_stats(logging=False)` both collect `cache_stats` from every worker actor over RPC and return `list[dict]` (one dictionary per rank). Previously only `RayPipelineEngine` exposed `cache_stats`.
- Bare-transformer workers (`DiTTransformerWorker`) implement `cache_stats(logging=False)` (returning `{}` before `transformer` is loaded), returning `summary()` counters plus `v2_contexts` so custom bare-transformer Ray pipelines and integrations (such as ComfyUI's runtime, which calls `engine.cache_stats(logging=False)`) can read cache hit health without a `DiffusionPipeline`. Pipeline workers (`DiTPipelineWorker`) keep their existing `cache_stats` fields and `v2_contexts` list.
- Cross-rank divergence `warn-once`: on non-CFG-parallel runs (`parallelism_config.cfg_enabled()` false, or `cfg_size != 2` when `cfg_enabled` is not callable), when at least two non-empty per-rank stats dicts are returned, the engine compares `accumulated_cached_steps` and the sorted `(blocks_name, cached_steps_total)` entries from `v2_contexts`. If they disagree across ranks, it logs a single `WARNING` per engine instance reporting the differing `(rank, signature)` pairs. CFG-parallel runs (`cfg_size == 2` / `cfg_enabled()`) are exempt because ranks intentionally run different CFG branches. Per-request `cached_steps` lists are never compared because `cache_stats()` can be called mid-request at different times on different ranks.
- Ray workers do not expose a `refresh_context` RPC; use `num_inference_steps` on worker cache configs for pre-pass request-boundary refresh, or call `cache_dit.refresh_context` inside a custom worker loop. Ray's `enable_ray_parallelism` entry point does not accept a pre-constructed `BlockAdapter` (raises `AssertionError`); pass the pipeline or transformer module plus cache config/context kwargs instead.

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

- `tests/api/test_cache_v2.py`: scheduler math, lifecycle, mode inheritance, mixed-mode guards, in-place checks (including fail-closed block-internal in-place residual baseline checks and pass-snapshot rollback recovery), CP residual compatibility, Ray statistics, compiled block tracing (regional and whole-module), and CFG subgroup reduction scope for both DBCache and SeaCache (plus pure-CFG zero-collective behavior).
- `tests/api/test_cache_v2_basic_functors.py`: DiT, Flux, Chroma, Cosmos3, HiDream and HunyuanDiT.
- `tests/api/test_cache_v2_kv_functors.py`: QwenImage ControlNet/2.1, WanVACE/WanAnimate2, LTX2/Echo.
- `tests/api/test_cache_v2_stream_functors.py`: BriaFibo/BriaFibo2, MotifVideo, ZImage-ControlNet.
- `tests/api/test_cache_v2_state_functors.py`: GLM-Image, Ernie-Image, SANA-WM stage 1/refiner.
- `tests/api/test_cache_v2_calibrators.py`: all eight calibrators (TaylorSeer, HiCache, BRACE, BeziCast, DMD, FoCa, SVD-Cache, Residual Motion) under v2: multi-anchor v1/v2 parity on step-varying trajectories (including an explicit check that each calibrated trajectory differs from plain DBCache), Pattern_0 encoder calibration, `residual`/`hidden_states` cache types, `mc=0` bit-exactness, apply/update call boundaries, forced/auxiliary pass semantics, and whole-module compile.
- `tests/api/test_cache_v2_normalized_passes.py`: lifecycle, explicit parallel axes, scheduling-field precedence/conflict guards, legacy-pass-to-surface binding, explicit-contract attachment behavior, `mc=0`/hit checks for the basic/stream/state harness families, and `auto=True` deferred/eager surface preservation (including HiDream and WanAnimate2 canonicalizing surfaces). It also covers deferred auto probes for the registered families without a prior auto baseline (DiT, Chroma, Cosmos3, WanVACE, LTX2/Echo, BriaFibo/BriaFibo2, ZImage-ControlNet, Ernie-Image, GLM-Image, SANA-WM Refiner), plus fail-closed guards for WanVACE's default policy, MotifVideo, QwenImage-ControlNet and the explicit SANA-WM stage 1 contract. The remaining families' hit/KV behavior is covered by the kv/state suites above.
- `tests/api/test_cache_v2_models.py`: the hot set (FLUX.1/2/3, MiniMax-H3(-Image), Qwen-Image 2.1, Wan2.2) plus the Wave 1 default-contract set (SD3, PixArt, Sana, Lumina, CogVideoX, Mochi, AuraFlow, HunyuanDiT, CogView3Plus/4, EasyAnimate, Allegro, OmniGen), with hit assertions, `mc=0` bit-exactness on the registered-adapter path and `auto=True` smoke arms. HunyuanDiT's auto probe is refused by design (the stock loop accumulates `skips` per layer and reads them afterwards), so that family uses the registered adapter.
- `tests/api/test_seacache_v2.py`: SeaCache probe × v2 (`mc=0` bit-exactness, SEA-gated hits and rejection above the threshold, AB step index, lifecycle/re-enable, transformer-only schedule inference, forced-pass anchor clearing, disabled-path guard, dual-stack anchor isolation, whole-module `fullgraph=False` compile, and compile invariants: `mc=0` compiled output bit-exact with uncached compiled output under `eager`/`aot_eager` backends, and per-pass `can_cache` decisions, outputs and SEA anchor buffers matching eager on an alternating miss/hit sequence).
- `tests/api/test_normalization_qwen21.py`: Qwen-Image 2.1 `qwen_image21.cp` surface assembly and pass composition (the `cache` pass before the `cp` pass, state_dict keys preserved, no `_is_patched` marker), explicit refusal of the fused Qwen-Image 2.1 pipeline, `enable_cache`/`disable_cache` re-enable lifecycle keeping the normalized surface and real hits, `NormalizationGuardError` guards before SVDQ fused-MLP pre-quantization or incremental CP over fused-MLP-patched blocks, incremental parallel normalization upgrading to the `qwen_image21.cp` surface with unchanged `target_key` and state_dict key digest, and single-GPU eager/deferred auto real-tensor probes plus auto v2 parallel-surface inheritance (normalizing before parallelism on the deferred path).

The v2 regression matrix is exercised by the files above. It checks `mc=0` bit-exactness against stock output, verifies that v2 never applies a v1 lowering wrapper (PatchFunctor) while a fresh v1 model still does, asserts real `cached_steps > 0` with `compute_blocks < dispatch_blocks` for cacheable paths, requires `compute_blocks == dispatch_blocks` for forced paths, and validates per-layer KV population and output numerics on hit passes.

### Continuous integration

The cache API CPU CI workflows (`cache-v2-tests.yml`, `model-cache-cpu-tests.yml`, `cache-stability-tests.yml`) run on GitHub-hosted `ubuntu-latest` with Python 3.12, CPU-only torch, `pytest>=9.1` and `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` (no CUDA). Core dependencies install neither `accelerate` nor `ray`; `cache-v2-tests.yml` and `cache-stability-tests.yml` additionally install `accelerate>=1.0` explicitly, while `model-cache-cpu-tests.yml` (and `cpu-tests.yml` / `distributed-cpu-tests.yml`) stay on minimal dependencies. Both `accelerate` lanes assert `torch.version.cuda is None` after install so an `accelerate` resolution change can never silently pull CUDA torch. `cache-v2-tests.yml` and `model-cache-cpu-tests.yml` run their `tests/api` suites one file per step (`cd tests`, `pytest api/<file>.py -v -s`, no `-x`); `cache-stability-tests.yml` runs its 54 files in parallel across three matrix shards (18 files per shard), each shard running a failure-continuing bash loop of fresh `pytest api/<file>.py -v -s` processes (no `-x`) that reports every failed file and exits non-zero at the end. All five CPU test workflows (`cache-stability-tests.yml`, `cache-v2-tests.yml`, `model-cache-cpu-tests.yml`, `cpu-tests.yml` and `distributed-cpu-tests.yml`) reuse the shared local composite action `.github/actions/install-cpu-deps` (with `id: install_deps` on the `uses:` step so `steps.install_deps.outcome` guards and default failure propagation remain effective), which restores a cached base site-packages snapshot written only by non-PR runs (outside `pull_request`) and installs `einops` / `accelerate` through optional action inputs after saving the base cache. Because those extras never enter the saved base cache and the exact-hit refresh uses `--no-deps`, the minimal-dependency lanes (`model-cache-cpu-tests.yml`, `cpu-tests.yml` and `distributed-cpu-tests.yml` apart from `einops`) stay free of `accelerate` (and `einops` where not requested); `cpu-tests.yml` now gets `pytest>=9.1` instead of an unpinned `pytest`. (Separately, `cpu-tests.yml` still runs with `-x` and no HF offline env, and `distributed-cpu-tests.yml` runs `tests/parallelism/test_tiny_cpu_parallel.py`.)

- `.github/workflows/cache-v2-tests.yml` installs `accelerate>=1.0` so offload tests are not silently skipped via `importorskip`, and runs `test_cache_v2.py`, `test_cache_v2_calibrators.py`, `test_cache_v2_quant_offload.py` (its real-`accelerate` offload cases run in this lane), `test_cache_v2_basic_functors.py`, `test_cache_v2_kv_functors.py`, `test_cache_v2_state_functors.py`, `test_cache_v2_stream_functors.py`, `test_auto_block_adapter.py` (its `accelerate` CPU offload cases run here; its CUDA-only cases still skip on CPU runners), `test_cache_v2_auto_guards.py`, `test_model_normallization_passes.py`, `test_cache_v2_normalized_passes.py`, `test_seacache_v2.py` and `test_normalization_qwen21.py`.
- `.github/workflows/model-cache-cpu-tests.yml` runs `test_cache_v1_models.py` and `test_cache_v2_models.py`. `.github/workflows/cache-stability-tests.yml` runs **54 files across 3 parallel matrix shards** (18 files per shard; keeping its workflow-header test list in sync with the three `matrix.include` `files` lists, pinned by `tests/api/test_load_configs.py`): the 7 already present (`test_cache_lifecycle.py`, which also unit-tests the GPU CI scripts `run_matrix.py`, `gate.sh` and `post_result.sh`, `test_cache_boundaries.py`, `test_cache_params.py`, `test_calibrator_reset.py`, `test_zero_cache_warnings.py`, `test_auto_multi_transformer.py` and `test_cache_v1_inplace.py`), plus 19 cache/calibrator/config suites (`test_seacache.py`, `test_softcache.py`, `test_foca.py`, `test_foca_config.py`, `test_svd_calibrator.py`, `test_svd_config.py`, `test_hicache_calibrator.py`, `test_hicache_config.py`, `test_brace_calibrator.py`, `test_brace_config.py`, `test_bezicast_calibrator.py`, `test_bezicast_config.py`, `test_dmd_config.py`, `test_residual_motion.py`, `test_multi_transformer_is_cached.py`, `test_params_aliases.py`, `test_unified_params.py`, `test_compile_configs.py` and `test_model_warmup_seed.py`) and 28 block-adapter contract suites (from `test_anima_adapter.py` through `test_wan_s2v_adapter.py` — the exact list is in the workflow header). This workflow also installs `einops>=0.8.1` explicitly via the composite action input for adapter suites whose modules or planners import it, and `accelerate>=1.0` so the `accelerate.hooks` cases in `test_qwenimage_controlnet_adapter.py` run instead of skipping (it is therefore not a minimal-deps lane; it does not install `ray`, `torchao` or `soundfile`, and the few remaining skips are conditional `soundfile`/CUDA-only/platform gates).

GPU CI (`.github/workflows/gpu-ci.yml`) never runs automatically on `push` or `pull_request`. It is triggered only by a non-Bot allowlisted repository admin commenting `/run-gpu-ci` (optional `--recreate-env` token; other comment arguments are ignored with a warning) on an open PR, or by manual `workflow_dispatch` (both events go through the same allowlist + repository-admin check in `gate`; `workflow_dispatch` takes boolean input `recreate_env` plus `pr`, `ref` and `gpus`, with `pr` optional and `ref`/`gpus` required with defaults). `gate`, `gpu` and `report` all check out the GPU CI scripts from the repository's default branch (`github.event.repository.default_branch`, `main` here: `gpu` into `trusted/`; `gate` and `report` into the workspace root), while `gpu` checks out the tested code into `repo/` at the SHA resolved by `gate` (`headRefOid` at gate time, reused via `needs.gate.outputs.sha`). Consequently, a PR's changes to the `gpu-ci` scripts only affect `/run-gpu-ci` after merging to `main`.

The default matrix runs 7 cells per model (14 total) on FLUX.1-dev and Qwen-Image-2.1:

| Cell | GPUs | Configuration | Reference / floors |
|---|---|---|---|
| `baseline` | 1 | bf16, no cache, no compile | reference (`base`); no precision floor |
| `ulysses2_baseline` | 2 | bf16 + Ulysses2 | vs `base` (`--min-psnr-ulysses-baseline` / `--min-ssim-ulysses-baseline`) |
| `cache` | 1 | `--cache-config` verbatim (default `DBCache`, v1) | vs `base` (`--min-psnr-cache` / `--min-ssim-cache`) |
| `cache_v2` | 1 | `--cache-config` derived from base with `mode=v2,auto=false` | vs `base` (`--min-psnr-cache` / `--min-ssim-cache`) |
| `auto_v2` | 1 | `--cache-config` derived from base with `mode=v2,auto=true` | vs `base` (`--min-psnr-cache` / `--min-ssim-cache`) |
| `fp8_compile` | 1 | torchao `float8_per_row` + regional compile | vs `base` (`--min-psnr-fp8-compile` / `--min-ssim-fp8-compile`) |
| `ulysses2_cache_fp8_compile` | 2 | Ulysses2 + `--cache-config` verbatim + torchao `float8_per_row` + regional compile | vs `ulysses2_baseline` (`--min-psnr-ulysses-combo` / `--min-ssim-ulysses-combo`) |

`--cache-config` base string handling (`run_matrix.py` `build_cells` / `with_cache_overrides`): the base string (default `DBCache`) is used by all four cache cells. `cache` and `ulysses2_cache_fp8_compile` pass it verbatim and derive `expect_v2` (`mode` explicitly `v2`/`block`) and `forbid_auto` (`auto` not explicitly true) from it. `cache_v2` and `auto_v2` build theirs via `with_cache_overrides(base, mode="v2", auto=...)`, which normalizes a bare first token (e.g. `DBCache`) to `type=DBCache` and replaces/deduplicates `mode`/`auto` keys while keeping other tokens; both cells also require `DBCache` in the `Optimization` tag and pin `expect_v2=True` (`cache_v2` pins `forbid_auto=True`, `auto_v2` pins `expect_auto=True`). `baseline`, `ulysses2_baseline` and `fp8_compile` do not pass `--cache-config`.

Anti-false-green runtime gates (`evaluate_runtime_gates`) run in addition to returncode, image validity and PSNR/SSIM checks:

- `expect_v2=True` requires all of: a standalone `V2` segment in the `Optimization` tag (`(?:^|_)V2(?:_|$)`), at least one `Cache V2 active on ` log line (proving deferred v2 installation completed, not just pending), a non-empty set of `Cache V2 Stats` contexts with physical block skipping (`cached_steps > 0` and `compute_blocks < dispatch_blocks`), and **every** context reporting `Cache V2 Stats` skipping blocks. `expect_v2=False` cells reject both the `V2` tag segment and `Cache V2 active on ` lines.
- `expect_auto=True` also requires `Auto selected stack '...'` lines and requires each selected stack name to match a skipping context with exact `<stack>_<digits>` stem (`blocks` does not match `blocks_2_123`). `forbid_auto=True` cells reject `Auto selected stack` lines.
- `expect_cache=True` cells require table `Cache Steps > 0` (and a positive `_S` tag count when present); non-cache cells reject `Cache Steps > 0`. Compile cells require a `C1` tag and the transformer compile log line; non-compile cells require `C0` and reject compile log lines. Cell-specific `Optimization` token inclusion/exclusion lists and PSNR/SSIM floors (PSNR computed with peak 255) also apply.

PR Checks entry and sticky comments:

- For PR-triggered runs (`pr` non-empty), `gate` posts or updates the single sticky ack comment (`<!-- cache-dit-gpu-ci:ack -->`) first, then creates an `in_progress` `GPU CI / matrix` Check Run on the PR head SHA. Creation is idempotent via `external_id` (`cache-dit-gpu-ci:<run_id>:<attempt>`) and **fail-open**: if the Checks API call fails, `gate` emits a `::warning::` and leaves `check_run_id` empty so GPU testing still runs. Only GitHub Actions' `GITHUB_TOKEN` (with `checks: write` on `gate` and `report`) can create/update these Check Runs; PAT/OAuth tokens get 403.
- `report` runs under `always()` whenever `gate` decided to run for a non-empty `pr` (including when `gpu` failed). It downloads the matrix artifacts (`continue-on-error: true`), posts or updates the single sticky result comment (`<!-- cache-dit-gpu-ci:result -->`) first, and then completes `CHECK_RUN_ID` via `PATCH` with `conclusion` mapped from `needs.gpu.result` (`success` -> `success`, `cancelled` -> `cancelled`, any other value such as `failure` or `skipped` -> `failure`), title `GPU CI: PASS` / `GPU CI: FAIL` / `GPU CI: CANCELLED` (plus `(N/M cells)` when `summary.json` contains cell records), an HTML- and link-escaped Markdown summary (bounded at 60000 characters, below the 65535-character Check Run output limit) and `details_url` sent as the GPU CI workflow run URL (as observed in this repository's verification runs, GitHub returns `details_url` normalized to the Check Run page URL `/runs/<id>` for these `github-actions`-app Check Runs, so opening the PR Checks entry shows this summary pane and its clickable `Run:` link leads to the Actions run). The Check Run `&<>`/`[]` escaping is applied to the whole `summary.md` body as defense-in-depth, so `&`, `<`, `>`, `[` or `]` inside a code span (e.g. in error details) is shown literally there. It tries the full summary twice and then a tiny-output fallback; if all PATCH attempts fail it emits `::error::` and exits non-zero (the already-posted sticky comment stays authoritative). The sticky PR result comment instead emits `summary.md` directly as GFM Markdown (no code fence, bounded below 60000 characters with row-boundary truncation and a blank-line-separated note) so the matrix table renders as a table; `run_matrix.py` keeps all log-derived fields (`Context` and `Details`) inside single-line inline code spans (delimiter longer than any backtick run inside, whitespace collapsed, control characters stripped, `|` escaped in table rows) so HTML, links and `@mentions` in PR logs stay literal `<code>` text. `summary.md` (shared by the job summary, Check Run and sticky comment) places metrics in a 10-column summary table without `Details`, and lists `Details` in a separate `#### Cell details` table (`| Cell | Details |` keyed by `cell_id` such as `flux_cache_v2`) so long `Optimization` tags or error strings never stretch the summary table. Because `gpu` and `report` both checkout `run_matrix.py` and `post_result.sh` from `default_branch`, these two scripts must land in the same commit on `main`. When `CHECK_RUN_ID` is empty or non-numeric, `report` only posts the sticky comment with an explanatory note and a `::warning::`.
- Under `workflow_dispatch` with an empty `pr`, `report` is skipped by design; results are reported through the workflow run conclusion, job summary and uploaded artifacts. `run_matrix.py` exits `0` only if all records ran without interruption and every cell passed; otherwise it exits `1` (failing the `gpu` job while `Upload GPU CI artifacts` and `Write job summary` still run via `if: always()`). For standalone local runs on a GPU machine outside GitHub Actions, `python .github/scripts/gpu-ci/run_matrix.py --python <python> --out-dir <dir> --gpus <g0,g1> --hf-models <path>` runs the same 14-cell matrix and gates. Note that all four cache cells (`cache`, `cache_v2`, `auto_v2` and `ulysses2_cache_fp8_compile`) currently require `DBCache` in the `Optimization` tag (`require_opt_contains`), so overriding `--cache-config` with a non-DBCache cache type such as `SeaCache` makes those cells fail their tag gate instead of reporting a false pass.

## Compatibility and Limits

- **Cache type**: v2 implements DBCache scheduling. SoftCache is intentionally out of cache v2 support scope (it depends on transformer-level padded calls and live scheduler regridding); it remains v1-only, v2 rejects it explicitly, and future v2 support is not planned.
- **SeaCache probe**: verified with v2 on CPU tiny models (see `tests/api/test_seacache_v2.py`). The v2 decision reuses the same `can_cache` entry and Fn-anchor prefixes as v1; `residual_diff_threshold >= 1.0` short-circuits the SEA comparison as in v1, and `mc=0` skips the comparison while anchors are still built. v2-specific behavior: forced passes skip the cache decision (`can_cache`) but still count in `decisions`, and a `preserve_history=False` forced pass clears the SEA anchors, so the next cacheable pass always misses once; a forced pass consumes its executed-step index while an auxiliary pass does not. Each stack owns an independent context and anchor and reads `schedule[step]` on the same pass; v1 and v2 produce the same per-step AB pairs on dual-stack models. The AB step index prefers the scheduler's own `step_index` (`begin_index` before the first step), so scheduler-driven repeated requests stay aligned; a bare sigmas holder without `step_index` falls back to the accumulated executed-step counter and is intended for single-request or explicit-schedule use. CPU tests cover whole-module compile, separate-CFG branch anchors, scheduler-derived `flow`/`vp` modes and calibrator composition; SeaCache × v2 × CP/TP/Ray and L1-diff probe prefixes remain unverified. SeaCache's packed geometry also requires a constant token count: Qwen-Image 2.1's default prefix-KV path packs text+image tokens in the prefill pass and only image tokens in decode passes, so a single `seacache_feature_shape` cannot match both; disable the KV cache (`use_kv_cache=false`) with a geometry matching the full packed sequence or use plain DBCache.
- **Calibrators**: all eight calibrators (TaylorSeer, HiCache, BRACE, BeziCast, DMD, FoCa, SVD-Cache and Residual Motion) run through the shared cache context in v2. CPU tests cover multi-anchor v1/v2 parity on step-varying trajectories, Pattern_0 encoder calibration, `residual`/`hidden_states` cache types, `mc=0` bit-exactness, apply/update call boundaries, forced/auxiliary pass semantics and whole-module compile; the real-GPU matrix is in the 2026-12-21 table below.
- **Compile and graphs**: regional `compile_repeated_blocks` (`--compile-config 'transformer'`) and whole-module `torch.compile(..., fullgraph=False)` are supported: per-block Python scheduling and cache decisions stay outside compiled graphs, computed block bodies are traced into compiled regions, and skipped blocks are reconstructed from cached state. Per-block scheduling requires Python graph breaks, so `fullgraph=True` and CUDA Graph are rejected for v2 (use `fullgraph=False` / regional compile; the cache layer does not plan to support `fullgraph=True` or CUDA Graph under either v1 or v2). A transformer or block already compiled with `fullgraph=True` is refused while `enable_cache` runs and again at v2 install if a compiled marker appears before the first forward; this covers `torch.compile(module, fullgraph=True)`, `module.compile(fullgraph=True)`, `module.forward = torch.compile(module.forward, fullgraph=True)` and block-level `block.compile(fullgraph=True)`. Left to Dynamo the failure would surface during tracing, after the dispatchers were installed, as `Unsupported: Skip calling torch.compiler.disable()d function`. Compiling with `fullgraph=True` after the cache is already installed can only be reported by Dynamo while tracing. Stacks whose blocks hold per-layer tensors of differing shapes may trigger per-shape Dynamo specializations past `recompile_limit` and fall back to eager with numerically correct output. Python-level manual capture is rejected at runtime too: `_pre_forward` checks `torch.cuda.is_current_stream_capturing()` before installing or running dispatchers and raises `RuntimeError` (message starting with `cache v2 does not support CUDA Graph capture/replay`) if a v2-cached transformer is called while its stream is capturing (as in `with torch.cuda.graph(g): ...`). Without this guard, Python `begin()`/`finish()` bookkeeping would run once at capture time and then freeze while `g.replay()` only replayed the captured kernel branch. Note that `torch.compile(mode="reduce-overhead")` uses cudagraph trees on Dynamo subgraphs rather than capturing `transformer.forward` as a whole: because v2's Python scheduling is graph-broken, `_pre_forward` runs outside capture and this guard does not fire. `mode="reduce-overhead"` is not a supported CUDA Graph configuration for v2; use `mode="default"` with `fullgraph=False` or regional compile instead.
- **Parallelism**: v2 wraps the block callable a planner leaves in place, so CP, TP and their combination run on top of the per-block dispatch; the contract carries no parallel refusal. A planner that rewrites the block forward does not change the block's I/O contract (parameter names, output slots) which is what v2's dispatch reads, and for model-parallel ranks on the same branch the hit decision is already all-reduced across ranks (via `CachedContextManager.similarity` for non-subgroup callers, or via each branch's own MP subgroup when running on an initialized `cfg_size == 2` `_flat_mesh` spanning multiple ranks — `cfg_parallel_similarity` for DBCache, and `seacache_cfg_parallel_similarity` for SeaCache, which builds/caches the current SEA indicator exactly like `seacache_similarity` and reduces indicator statistics over `process_group` via `cfg_parallel_similarity` without calling `similarity`, reusing the already-computed diff without a similarity `all_reduce` on separate-CFG reuse steps (any token gather needed to restore a local CP/TP-SP shard geometry stays inside the branch's existing CP/TP groups); pure CFG branches with a size-1 `_flat_mesh` never all-reduce across conditioning branches and SeaCache runs locally with `parallelized=False`). Note that cache-dit's own `enable_cfg_parallel` still requires `mode="v1"`; the CFG-branch subgroup rule applies when v2 runs on a CFG topology provided by a caller or future integration. A normalized surface still declares which axes it accepts (`allowed_parallel_axes`) and which pass each axis requires (`required_passes_by_axis`); all 18 registered v2 surfaces declare them explicitly, with unsupported axes fail-closed (for example HiDream/Cosmos3/SANA-WM Refiner allow none, HunyuanDiT/GLM-Image allow only `tp`, and Qwen-Image 2.1/BriaFibo/WanAnimate2/MotifVideo/Ernie-Image allow `cp_ulysses` + `tp` without ring). For Qwen-Image 2.1 the stock surface selects the `qwen_image21.cp` normalized surface automatically when parallelism is requested, so `--parallel-config 'ulysses=2' --cache-config 'DBCache,mode=v2'` resolves it without a process-level switch. Verified on real hardware at default size: Qwen-Image 2.1 CP2 4.14 s / CP2+compile 3.66 s / TP2 4.73 s / TP2+compile 4.27 s / CP2+TP2 3.02 s / CP2+TP2+compile 2.73 s (all with `Cache V2 Stats` 6400 / 2370 / 200 / 130 / 10, identical to single card; its normalized surface allows `cp_ulysses` and `tp` but no ring); FLUX.1-dev CP2+compile 5.27 s / CP4 (Ulysses4) 3.54 s / CP4+compile 3.18 s / TP2 5.85 s / TP2+compile 5.16 s / Ring2 5.46 s / Ring2+compile 4.99 s / Ring4 4.31 s / Ring4+compile 4.07 s / USP (Ulysses2 + Ring2) 3.56 s / USP+compile 3.36 s (all with `Cache V2 Stats` 7980 / 4620 / 140 / 60 / 0, identical across ranks). The FLUX Ring/USP arms use the default native attention backend; cache-dit's Sol-Attn backend remains pure-Ulysses only. An axis cache-dit cannot identify is rejected when the surface allows no parallel axes and reported once as a warning (validating only identifiable axes) when the surface allows at least one; other models' CP4/ring/USP combinations and ring on normalized surfaces remain unverified.
- **Fused Qwen-Image 2.1**: cache-dit's fused `_QwenImage21Pipeline` / fused transformer explicitly rejects `mode="v2"`; use the stock `QwenImage21Pipeline` with v2 or use v1.
- **Model semantics**: do not rely on automatic generic probing to invent KV, control or auxiliary semantics. Registered adapters carry the required `V2Contract`; complex custom models should provide an explicit contract. `AutoBlockAdapter` adopts a registered contract only when its stream names match what the probe observed, and refuses a contract that contradicts it; an explicit contract keeps its own fields/recipe, merges a compatible registered normalized surface, fails closed when a required surface conflicts, and is stream-checked the same way; a hidden-only probe pattern (`Forward_H_only`) never reads `encoder_name`, so the default contract's encoder name is not treated as a conflict for Qwen-Image 2.1's hidden-only blocks; see [Unified Cache APIs](./CACHE_API.md#autoblockadapter-under-cache-v2).
- **Auto v2 `Fn`/`Bn` budget**: Python `DBCacheConfig` defaults to `Fn_compute_blocks=8` while the CLI defaults to `Fn=1` (`min_stack_blocks` defaults to `4` in both, and is unchanged). When `enable_cache` knows the effective `(Fn, Bn)` budget for auto v2 — and no `params_modifiers` entry overrides `Fn_compute_blocks` or `Bn_compute_blocks` — `AutoBlockAdapter` stack selection pre-filters stacks that cannot skip any block (`Fn < 1`, `Bn < 0` or `Fn + Bn >= N`) before applying `min_stack_blocks`. Remaining stacks are cached normally and skipped ones are listed in `auto_stack_report["skipped"]` with a `WARNING` explaining the budget; `Fn`/`Bn` are never rewritten automatically. Explicit `include_blocks_names` containing a budget-incompatible stack raises `ValueError`, and having *no* budget-compatible stack raises `ValueError` and cleans up probe hooks. When `N - Fn - Bn <= 1` on a selected stack, a low-benefit `WARNING` is logged. When the budget is unknown (an `AutoBlockAdapter` probed before `enable_cache` was called) or `params_modifiers` override `Fn`/`Bn`, no selection-time budget filter runs; instead `enable_cache` validates every merged per-stack config (`validate_cache_v2_config`) before installing any v2 block dispatcher, and `refresh_context` uses the same per-stack check atomically. Auto v1 never applies this filter. Passing an already constructed `AutoBlockAdapter` into `enable_cache(..., auto=True)` re-probes it while preserving its `include_blocks_names`, `exclude_blocks_names`, `stacks_policy` and `min_stack_blocks` unless explicitly overridden on `enable_cache`, and raises `ValueError` on an explicit `cache_mode` conflict with the requested mode instead of silently overriding `cache_mode`.
- **Auto v2 watched per-layer inputs (`auto_switch_inputs`)**: loop-local static analysis extracts argument names read per layer inside block loops (`_loop_read_names`). Arguments that were "off" at probe time under the shared `switched_on` predicate (`None`, `False`, `0`, `0.0`, `""` or empty containers; tensors and non-empty objects count as on) and map to `forward` parameters are recorded per stack as `auto_switch_inputs` for auto v2. At runtime, a pass that turns any watched argument **on** (e.g. passing a non-empty optional tensor/dict that was `None` during probing) forces that single pass to compute all blocks on the stack (`force_compute_reason`), clears that stack's residual history — including the other CFG branch's residual buffers so cond and uncond cannot reuse each other's stale residuals — and logs one warning per coordinator. Later passes resume the ordinary DBCache policy once residual diffs permit. Loop-constant names (arguments not forwarded per layer by name, e.g. flags closed over inside the loop body) can also appear in `_loop_read_names` because AST walking includes the `for` target statement; this errs on the safe side (an extra full-compute pass when such a flag turns on, never an unsafe skip). Parameters merely forwarded flat into `block(...)` (not read by loop-body indexing/conditionals) are not watched.
- **Static loop-check boundary**: `_check_v2_loop_body_accumulation` rejects loop-body per-layer accumulation that is consumed after the loop (raises `ValueError` at probe time). When no `for`/`while` loop over the stack is found by AST inspection — including loops written as comprehensions or inside external helper methods — auto v2 does **not** reject the stack, but now logs a `WARNING` (previously `INFO`) that the loop body is not statically checked. In those models, prefer a registered adapter or `V2Contract` when loop-side per-layer state changes block outputs. `include_blocks_names`/`exclude_blocks_names` match stack attribute paths per denoiser; in a multi-denoiser pipeline, include/exclude names are evaluated independently on each denoiser's own stacks and `unknown stack(s)` errors list that denoiser's discovered and rejected stack names. See [CACHE_API.md](./CACHE_API.md#autoblockadapter) for `auto_stack_report` fields (`transformer_path` is added only for multi-denoiser reports; `"transformer"` labels remain class names).
- **Auto probe tensors**: `AutoBlockAdapter` runs under `FakeTensorMode` by default; meta-device weights, cache-dit layerwise offload, diffusers CPU/sequential offload hooks, AdaLN plan caching, quantized linear layers (native packed `qweight`, `weight_packed`, `_is_inner_quantized`, TorchAO tensor subclasses or `float8` weights — detected even when only some inner linears are quantized and the root has no `_is_quantized` flag), and registered adapters declaring `requires_real_probe` (Qwen-Image 2.1's `img_mask`-driven `repeat_interleave`) force a real-tensor probe automatically. On models containing quantized linear layers, synthesized real-probe activations also prefer `bfloat16`/`float16` weights over leading FP32 parameters or buffers so FP32 norms do not produce FP32 activations that quantized BF16 linears reject (unquantized models keep the first parameter's dtype). Placement-only `device_map` hooks (`AlignDevicesHook(offload=False)`) stay on the fake path; multi-device placement hooks are verified with fake tensors. Real probes keep block identity through per-probe tokens without holding block outputs, and restore a `CpuOffload`-hooked transformer to CPU after probing. `probe_fake=False` remains the manual override for other value-dependent forwards.
- **Quantization and offload**: v2 is verified on real hardware at default size across TorchAO `float8_per_row`, cache-dit native FP8 / NVFP4 (with and without fused MLP), FP6 W6A6 and MXFP4 on FLUX.1-dev and Qwen-Image 2.1, SVDQuant W4A4 on FLUX.1-dev only (Qwen-Image 2.1 SVDQuant remains unverified), and across `layerwise`, `cpu_offload`, `sequential_cpu_offload` and the MiniMax-H3-Image `adaln_online` / `adaln_host` modes (see the 2026-12-21 tables below). SVDQuant remains run-to-run nondeterministic (floor ~22.5 dB on FLUX), so `mc=0` is judged by `compute == dispatch` plus the run-to-run floor rather than a single-run sha256. When `quantize_config` is passed to `enable_cache(...)`, non-deferred cache installation (and its normalization recipe) runs before parallelism and quantization while cache v2 block dispatchers install lazily on the first root forward; for deferred `auto=True` on a pipeline, probing and cache installation run on the first inference after quantization. Native FP8/FP4 `fused_mlp` passes (which only replace inner linear modules) compose cleanly with either order. `quantize()` rejects any pass that overwrote top-level block forwards outside cache v2's dispatchers. Auto probes automatically switch to real tensors when offload hooks, AdaLN plan caching, or quantized linear layers are present.
- **Zero-hit passes are intentional**: ControlNet-sample passes, KV `extract`/`write` passes, control-hint passes that cannot be proven cache-stable and auxiliary/geometry passes may always report zero cached steps because the contract gate forces full computation. HiDream, BriaFibo and WanVACE now canonicalize their loop-side work on registered v2 surfaces, so their ordinary passes cache normally (`cached_steps > 0`, `forced_compute_passes == 0`).
- **V1 rewrite irreversibility**: a v1 lowering pass rewrites the model in place and `disable_cache` cannot undo it; recreate the model if you need the unpatched surface back. A transformer rewritten by a v1 lowering pass outside a parallel plan is rejected by v2. A parallel planner rewrite is accepted only for adapters that explicitly declare that rewrite v2-safe (Wan-Animate-2); adapters that require a normalized surface fail closed otherwise, so recreate the model before enabling v2.
- **Floating point**: cached hit reconstruction can differ from full computation by a few ulps due to reassociation; `mc=0` and forced full-compute passes are exact against stock execution.

For general cache APIs and AutoBlockAdapter usage, see [Unified Cache APIs](./CACHE_API.md). For the base residual-caching algorithm, see [DBCache Design](./DBCACHE_DESIGN.md).

## Verified combinations (2026-12-16 / 2026-12-21)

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
  stays above 0.12, yielding zero hits; the `min_stack_blocks` guard (default 4) keeps short
  auxiliary stacks such as MiniMax-H3's `token_refiner` out of the automatic selection.
- Qwen-Image 2.1 `auto=True` applies the registered normalization recipe before parallelism, so
  its deferred probe lands on the `qwen_image21.cp` surface instead of the CP planner's legacy
  `QwenImage21PatchFunctor` fallback and keeps the same `6400 / 2370 / 200 / 130 / 10` rhythm.
  Re-verified on 2 GPUs: the CP2+`float8_per_row` eager arm runs in 3.60 s with the same stats and
  produces an image byte-identical to the earlier run. Its TP2 and CP2+TP2 images are bit-identical
  for this seed (Ulysses attention redistributes data without changing per-head arithmetic).
- Visual inspection of the auto+`float8_per_row`+CP2+compile images shows no phantom objects or
  structural damage.

### Quantization and offload × v2 (2026-12-21)

Measured on `dev` with `--launcher local --warmup 1 --repeat 1 --cache-summary`, default sizes and
seeds, on GPUs 4-7 (RTX PRO 5000 72GB). These are independent runs from the 2026-12-16 table
(`--warmup 2 --repeat 3`), so per-arm seconds can differ by roughly 10%. FLUX arms use
`rdt=0.12,ws=1,fn=1,bn=1`; Qwen-Image 2.1 arms use `rdt=0.24,ws=2,fn=1,bn=1` and pass
`probe_fake=false` on the auto (`c3`/`c6`) arms (these runs predate the automatic real probe for
Qwen-Image 2.1). `c0` is the no-cache quantized baseline; `c1` is
explicit `mode=v2`; `c2` adds `--compile-config transformer`; `c3` is `auto=true`; `c5`/`c6` are
`mc=0` with `rdt=1e9` (explicit / auto). `Stats` is `dispatch/compute/decisions/cached/forced`
summed over the warmup and repeat runs; two entries are the two FLUX stacks. PSNR / SSIM compare
each arm against its own `c0` (skimage, uint8 BGR); `sha` marks PNG sha256 equality with that
baseline.

#### FLUX.1-dev 1024²×28, seed 0

| Quantization | `c0` (s / GB) | `c1` eager (s; stats; PSNR / SSIM) | `c2` compile (s; stats; PSNR / SSIM) | `c3` auto (s; stats; PSNR / SSIM) | `mc=0` `c5` / `c6` (s; sha) |
|---|---:|---|---|---|---|
| TorchAO `float8_per_row` | 13.70 / 22.89 | 7.22; 3192/1652/56/28/0; 21.82 / 0.92198 | — | 8.07; 1064/588/56/28/0 + 2128/1264/56/24/0; 20.74 / 0.90614 | 13.70 / 13.67; ✓ / ✓ |
| native FP8 | 9.21 / 22.88 | 4.56; 3192/1542/56/30/0; 21.714 / 0.90189 | 3.80; 3192/1652/56/28/0; 21.608 / 0.90688 | 4.75; 1064/554/56/30/0 + 2128/1048/56/30/0; 21.101 / 0.89098 | 9.22 / 9.23; ✓ / ✓ |
| native FP8 + `fp8_fused_mlp` | 8.97 / 22.88 | 4.44; 3192/1542/56/30/0; 21.297 / 0.89608 | — | 4.61; 1064/554/56/30/0 + 2128/1048/56/30/0; 21.133 / 0.89616 | 8.95 / 8.97; ✓ / ✓ |
| native NVFP4 | 7.48 / 18.05 | 4.22; 3192/1762/56/26/0; 21.905 / 0.90032 | — | 6.47; 1064/622/56/26/0 + 2128/2128/56/0/0; 21.03 / 0.89099 | 7.52 / 7.55; ✓ / ✓ |
| native NVFP4 + `fp4_fused_mlp` | 7.33 / 18.05 | 4.13; 3192/1762/56/26/0; 24.633 / 0.93088 | — | 6.31; 1064/622/56/26/0 + 2128/2128/56/0/0; 22.569 / 0.90482 | 7.33 / 7.34; ✓ / ✓ |
| FP6 W6A6 | 9.16 / 20.56 | 4.83; 3192/1652/56/28/0; 22.471 / 0.89901 | — | 5.39; 1064/588/56/28/0 + 2128/1264/56/24/0; 22.545 / 0.90179 | 9.16 / 9.19; ✓ / ✓ |
| MXFP4 `mxfp4_weight_only` (all compiled) | 15.35 / 17.75 | 8.03; 3192/1652/56/28/0; 24.024 / 0.9179 | — | 8.66; 1064/588/56/28/0 + 2128/1192/56/26/0; 24.25 / 0.93018 | 15.36 / 15.37; ✓ / ✓ |
| SVDQuant `svdq_nvfp4_r32_dq` | 7.75 / 18.34 | 4.39; 3192/1762/56/26/0; 25.856 / 0.93578 | — | 6.66; 1064/622/56/26/0 + 2128/2128/56/0/0; 23.01 / 0.89996 | 7.77; 22.046 / 0.899 vs `c0` (within floor) |

- Every deterministic quantization tier (`c5` and `c6`) reproduces its own `c0` PNG bit for bit.
  `flux.native_nvfp4.c3` and `flux.svdq.c3` leave the 38-block single stack uncached (the auto
  dispatcher reports `cached_steps=0` there) because its residual diff at `rdt=0.12` stays above
  the threshold (minimum 0.15 for NVFP4); the double stack still hits and `c6` is bit-exact.
- SVDQuant W4A4 is run-to-run nondeterministic: two no-cache runs (`c0` vs `c0b`) differ by
  22.478 dB / 0.89951 SSIM (floor). `c1` (25.856 dB) clears the floor; `c3` / `c5` sit near it, so
  `mc=0` correctness for SVDQuant is asserted by `compute == dispatch` plus the floor rather than a
  single-run sha256.
- FLUX MXFP4 needs compile for its quality, so its arms are `c0c`/`c1c`/`c3c`/`c5c`/`c6c`; the
  `mc=0` runs are bit-exact against `c0c`.

#### Qwen-Image 2.1 Turbo 1024²×8, seed 0, `true_cfg_scale=1.0`

All `c1`/`c2`/`c3` arms report stats `512/332/16/6/4`; all `c5`/`c6` arms report `512/512/16/0/4`.
Auto arms use `rdt=0.24,ws=2` (the runs passed `probe_fake=false`; Qwen-Image 2.1 now selects a
real-tensor probe automatically). Every tier's `c5`/`c6` PNG sha256 equals its own `c0`.

| Quantization | `c0` (s / GB) | `c1` eager (s; PSNR / SSIM) | `c2` compile (s; PSNR / SSIM) | `c3` auto (s; PSNR / SSIM) | `mc=0` `c5` / `c6` (s; sha) |
|---|---:|---|---|---|---|
| TorchAO `float8_per_row` | 3.20 / 30.31 | 2.20; 27.326 / 0.89813 | — | 2.20; 27.326 / 0.89813 | 3.21 / 3.20; ✓ / ✓ |
| native FP8 | 2.23 / 30.31 | 1.55; 24.318 / 0.87477 | 3.22; 24.654 / 0.87548 | 1.56; 24.318 / 0.87477 | 2.23 / 2.23; ✓ / ✓ |
| native FP8 + `fp8_fused_mlp` | 2.16 / 30.31 | 1.51; 24.318 / 0.87477 | — | 1.51; 24.318 / 0.87477 | 2.16 / 2.16; ✓ / ✓ |
| native NVFP4 | 1.90 / 27.56 | 1.34; 28.724 / 0.91824 | — | 1.34; 28.724 / 0.91824 | 1.90 / 1.90; ✓ / ✓ |
| native NVFP4 + `fp4_fused_mlp` | 1.86 / 27.56 | 1.32; 28.724 / 0.91824 | — | 1.32; 28.724 / 0.91824 | 1.87 / 1.86; ✓ / ✓ |
| FP6 W6A6 | 2.31 / 28.92 | 1.61; 24.65 / 0.86114 | — | 1.60; 24.65 / 0.86114 | 2.31 / 2.31; ✓ / ✓ |
| MXFP4 `mxfp4_weight_only` | 6.89 / 27.30 | 4.60; 26.653 / 0.89266 | — | 4.61; 26.653 / 0.89266 | 6.89 / 6.88; ✓ / ✓ |

#### Offload and AdaLN modes

| Model / mode | Baseline `c0` (s / GB) | v2 arms (s; stats; PSNR / SSIM) | `mc=0` / notes |
|---|---:|---|---|
| FLUX.1-dev `layerwise` | 18.19 / 22.49 | `c1` 10.74; 3192/1652/56/28/0; 21.893 / 0.91486; `c1_compile` 10.05; same stats; 21.844 / 0.91249; `c3_auto` 11.40; 1064/588/56/28/0 + 2128/1192/56/26/0; 21.798 / 0.91429 | `c5` 18.21 sha ✓; auto probe uses real tensors automatically |
| FLUX.1-dev `layerwise,async_transfer=false` | — | `c1` 15.59 / 2.68; 3192/1652/56/28/0 | peak 2.68 GB; no baseline run, PSNR not listed |
| FLUX.1-dev `cpu_offload` | 29.03 / 22.63 | `c1` 21.01 / 22.73; 3192/1652/56/28/0; 21.893 / 0.91486; `c3_auto` 21.89 / 22.86; 1064/588/56/28/0 + 2128/1192/56/26/0; 21.798 / 0.91429 | `c5` 29.02 sha ✓; auto peak matches the cached baseline after the probe fixes |
| Qwen-Image 2.1 Turbo `layerwise` | 4.14 / 16.47 | `c1` 3.15 / 16.47; 512/332/16/6/4; 24.038 / 0.86606; `c3_auto` 3.13 / 16.47; same stats and PSNR / SSIM | `c5` 5.43 sha ✓ |
| Qwen-Image 2.1 Turbo `cpu_offload` | 15.53 / 16.41 | `c1` 14.92 / 16.41; 512/332/16/6/4; 24.038 / 0.86606; `c3_auto` 15.23 / 16.41; same stats and PSNR / SSIM | no `mc=0` run; auto peak matches the cached baseline |
| Qwen-Image 2.1 Turbo `sequential_cpu_offload` | 14.15 / 6.58 | `c1` 9.89 / 6.64; 512/332/16/6/4; 24.038 / 0.86606 | no `mc=0` run |
| MiniMax-H3-Image `adaln_online` (6 steps, 1024²) | 3.75 / 42.61 | `auto` 2.78 / 42.61; 600/312/12/6/0; 16.115 / 0.60724 | `auto_mc0` 3.76; 600/600/12/0/0; sha ✓ |
| MiniMax-H3-Image `adaln_host` (6 steps, 1024²) | 6.74 / 42.40 | `auto` 4.33 / 42.40; 600/312/12/6/0; 16.115 / 0.60724 | `adaln_host` and `adaln_online` baselines are sha-identical |

- Offload arms used `async_transfer=false` for the single-GPU H3-Image AdaLN runs: the transformer
  stays resident at ~62 GiB with ~24 GiB of AdaLN projections parked on the host, and the default
  async text-encoder prefetch arm OOMed on this 72 GB card; synchronous layerwise streaming fits
  (42.6 GB peak). H3-Image auto runs a real-tensor probe automatically because AdaLN plan caching
  (`adaln_online`) or layerwise offload handles (`adaln_host`) are installed (the auto runs that do
  not pass `probe_fake=false` explicitly are sha-identical to the flagged runs); `rdt=1e9` means the
  threshold never forces compute, and
  `cached_steps=6` of 12 is capped by the preset's `max_continuous_cached_steps=1`; `mc=0` is
  bit-exact.
- Auto probes no longer hold block outputs alive for identity-chain analysis: per-probe identity tokens keep object identity without pinning tensors, and a real probe restores a `CpuOffload`-hooked transformer to CPU after its forward (accelerate's hook keeps the model resident until the next pipeline component runs). Auto peaks under `cpu_offload` now match the cached baseline: FLUX.1-dev 22.86 GB (was 31.15; `c1` 22.73) and Qwen-Image 2.1 16.41 GB (was 29.65; `c1` 16.41), with bit-identical PNGs (sha256 unchanged). `layerwise` auto peaks were already unchanged (22.59 vs 22.54 GB).

### Auto adapter × v2 E2E (2026-12-21)

Measured on `dev` with `--launcher local --warmup 1 --repeat 1 --cache-summary`, default sizes and
seeds, on GPUs 4-7. All arms use `auto=true` (deferred probe) unless noted; PSNR / SSIM compare
against the same model's no-cache `stock` arm (skimage, uint8 BGR).

#### Image models

| Model | Arm | Inference (s) | Peak (GB) | Stats | PSNR / SSIM vs stock | Notes |
|---|---|---:|---:|---|---|---|
| FLUX.1-dev 1024²×28 | stock | 16.71 | 33.82 | — | baseline | bf16 |
| | auto | 9.42 | 33.92 | 1064/588/56/28/0 + 2128/1192/56/26/0 | 21.798 / 0.91429 | `rdt=0.12` |
| | auto + compile | 8.39 | 33.98 | same | 21.659 / 0.91076 | |
| | auto + CP2 + compile | 4.96 | 33.90 | same | 21.709 / 0.91197 | |
| | auto + TP2 + compile | 4.87 | 22.93 | same | 21.886 / 0.91646 | |
| | auto `mc=0` | 16.77 | 33.92 | 1064/1064/56/0/0 + 2128/2128/56/0/0 | inf / 1.0 | PNG sha ✓ |
| FLUX.2-klein-4B 1024²×4 | stock | 1.08 | 17.32 | — | baseline | seed 42 |
| | auto | 0.60 | 17.37 | 160/52/8/6/0 | 16.518 / 0.70629 | skips the 5-block double stack |
| | auto + compile | 0.54 | 17.40 | same | 16.535 / 0.70599 | |
| | auto `min_stack_blocks=0` | 0.52 | 17.42 | 40/22/8/6/0 + 160/52/8/6/0 | 16.961 / 0.71123 | both stacks hit |
| | registered v2 | 0.51 | 17.42 | 40/22/8/6/0 + 160/52/8/6/0 | 16.961 / 0.71123 | matches auto `min_stack_blocks=0` |
| | auto `mc=0` | 1.08 | 17.37 | 160/160/8/0/0 | inf / 1.0 | PNG sha ✓ |
| | auto `rdt=0.12` | 1.08 | 17.37 | 160/160/8/0/0 | inf / 1.0 | zero hits, PNG sha ✓ |
| FLUX.2-klein-9B 1024²×4 | stock | 2.00 | 34.72 | — | baseline | seed 42 |
| | auto | 0.83 | 34.86 | 64/28/8/6/0 + 192/60/8/6/0 | 16.227 / 0.65841 | both stacks hit |
| | auto `mc=0` | 2.00 | 34.86 | 64/64/8/0/0 + 192/192/8/0/0 | inf / 1.0 | PNG sha ✓ |
| flux-3-image-klein 1024²×16 | stock | 4.88 | 21.20 | — | baseline | seed 42 |
| | auto | 2.34 | 21.25 | 896/320/32/24/0 | 17.031 / 0.50953 | `ws=4,fn=4,bn=0,rdt=1e9` |
| | auto `stacks_policy=longest` | 2.34 | 21.25 | 896/320/32/24/0 | 17.031 / 0.50953 | identical to default |
| | auto `mc=0` | 4.87 | 21.25 | 896/896/32/0/0 | inf / 1.0 | PNG sha ✓ |
| Qwen-Image 2.1 Turbo 1024²×8 | stock | 3.58 | 36.81 | — | baseline | `true_cfg_scale=1.0` |
| | auto | 2.46 | 36.87 | 512/332/16/6/4 | 24.038 / 0.86606 | `probe_fake=false` (now automatic) |
| | auto + compile | 5.14 | 38.87 | same | 23.952 / 0.86722 | |
| | auto + CP2 + compile | 1.44 | 37.90 | same | 23.952 / 0.86722 | |
| | auto + TP2 + compile | 1.66 | 31.37 | same | 23.947 / 0.86659 | |
| | auto `mc=0` | 3.57 | 36.87 | 512/512/16/0/4 | inf / 1.0 | PNG sha ✓ |
| | auto + TorchAO FP8 + CP2 + compile | 1.06 | 31.37 | 512/332/16/6/4 | 25.816 / 0.8831 | vs single-GPU FP8 `c0` |
| | auto + TorchAO FP8 + TP2 + compile | 1.19 | 28.12 | same | 26.358 / 0.89328 | vs single-GPU FP8 `c0` |
| MiniMax-H3-Image 1024²×6 | `adaln_online` stock | 3.75 | 42.61 | — | baseline | `async_transfer=false` |
| | `adaln_online` auto | 2.78 | 42.61 | 600/312/12/6/0 | 16.115 / 0.60724 | real probe automatic, `rdt=1e9` stress arm |
| | `adaln_online` auto `mc=0` | 3.76 | 42.61 | 600/600/12/0/0 | inf / 1.0 | PNG sha ✓ |
| | `adaln_host` stock | 6.74 | 42.40 | — | baseline | sha-identical to `adaln_online` stock |
| | `adaln_host` auto | 4.33 | 42.40 | 600/312/12/6/0 | 16.115 / 0.60724 | real probe automatic, `rdt=1e9` stress arm |

#### Video models

| Model | Arm | Inference (s) | Peak (GB) | Stats | PSNR / SSIM vs stock | Notes |
|---|---|---:|---:|---|---|---|
| Wan2.2-T2V-A14B 480×832×49 | stock | 251.26 | 42.42 | — | baseline | TP2, seed 42 |
| | auto | 98.12 | 47.77 | 1600/820/40/20/0 + 3200/1016/80/56/0 | 17.679 / 0.5416 | `rdt=1e9`, two denoisers |
| | registered v2 | 97.95 | 43.98 | same | 17.679 / 0.5416 | mp4 sha identical to auto |
| | auto + compile | 79.67 | 47.77 | same | 17.118 / 0.52332 | compile drift vs auto 20.095 dB / 0.70774 |
| | auto `mc=0` | 251.34 | 47.77 | 1600/1600/40/0/0 + 3200/3200/80/0/0 | inf / 1.0 | mp4 sha ✓ vs stock |
| MiniMax-H3 448×768×124 | stock | 83.44 | 60.85 | — | baseline | 4 cards (`ulysses=2,tp=2,UAA,text=true,vae=true,local_weight_shards=true`), seed 42 |
| | auto | 53.04 | 63.25 | 2500/1540/50/20/0 | 25.432 / 0.83145 | `rdt=0.12,ws=8,fn=1,bn=1,mcc=1` |
| | registered v2 | 53.02 | 60.98 | same | 25.432 / 0.83145 | mp4 sha identical to auto |
| | auto `mc=0` | 83.34 | 63.25 | 2500/2500/50/0/0 | inf / 1.0 | mp4 sha ✓ vs stock |

- Deferred and eager auto probes are pixel-identical on FLUX.1-dev and FLUX.2-klein-4B (PSNR inf,
  identical stats), confirming that the deferred probe resolves the same stacks and contract.
- The FLUX.2-klein-4B `auto` row above used the former default `min_stack_blocks=8`, which skipped
  the 5-block double stream. The current default is 4 and retains that stream, matching the
  `min_stack_blocks=0` row's stack selection.
- The 4-step FLUX.2-klein and 6-step MiniMax-H3-Image `rdt=1e9` arms are stress tests (the
  threshold never forces compute; FLUX.2-klein hits all available steps, while H3-Image's
  `cached_steps=6` of 12 is capped by the preset's `max_continuous_cached_steps=1`); their `mc=0`
  twins are bit-exact, and the 4-step FLUX.2-klein `rdt=0.12` arm logs the zero-cache warning
  (`ran 4 step(s) and hit the cache 0 times ...`) with a bit-exact PNG.
- The FLUX.3 rows used `min_stack_blocks=8` to skip the 5-block `mode_blocks.image` / `image_cond`
  / `txt_mode_blocks` stacks and cache only `single_transformer_blocks`. The current default is 4;
  to preserve that selection, pass
  `exclude_blocks_names=mode_blocks.image+mode_blocks.image_cond+txt_mode_blocks` (the same
  plus-separated syntax works in `--cache-config`). In particular, explicitly exclude an optional
  stack such as `mode_blocks.image_cond` when the request does not execute it.
- Wan2.2 has two denoisers (stats listed high-noise then low-noise); the historical run below used
  the `wan2.1_t2v` selector with the same weights to bypass the then-unconditional Wan2.2 CLI preset
  that overrode explicit `mc`/`ws`. The preset now leaves explicitly passed `ws`/`mc` untouched (only
  filling unpassed fields with `ws=4, mc=8` / `ws=2, mc=20`), so bypassing via another selector is no
  longer needed and `mc=0` via `wan2.2_t2v` is also bit-exact against stock (its mp4 is sha-identical
  to stock). MiniMax-H3's auto probe skips the
  2-block `token_refiner` via `min_stack_blocks=4`; auto and registered v2 produce a sha-identical
  mp4, and `mc=0` matches stock bit for bit. H3 stats cover 50 total steps (1 counted warmup step
  + 49 measured steps; 50 blocks × 50 = 2500). The deferred H3 and H3-Image probes log a captured
  `_ProbeCaptured` traceback from the modular pipeline, which is expected and exits 0.
- Qwen-Image 2.1's deferred auto probe stays on the stock surface on a single GPU and resolves
  `qwen_image21.cp` when parallelism is requested, so CP2/TP2 compose with `auto=true` and keep the
  `512/332/16/6/4` rhythm; its `mc=0` arm is bit-exact.
- CPU deferred-auto baselines now cover the previously missing registered families (DiT, Chroma,
  Cosmos3, WanVACE, LTX2/Echo, BriaFibo/BriaFibo2, ZImage-ControlNet, Ernie-Image, GLM-Image,
  SANA-WM Refiner) in `tests/api/test_cache_v2_normalized_passes.py`, with fail-closed guards for
  WanVACE's default `stacks_policy="all"`, MotifVideo, QwenImage-ControlNet and the explicit
  SANA-WM stage 1 `V2Contract(hidden_name="x", encoder_name=None)`.

### Calibrators and SeaCache × v2 (2026-12-21)

Measured on `dev` with `--launcher local --warmup 1 --repeat 1 --cache-summary --track-memory`,
default sizes and seeds, on GPUs 4-7 (RTX PRO 5000 72GB). FLUX calibrator arms use
`rdt=0.12,ws=1,fn=1,bn=1`; FLUX SeaCache arms use
`type=SeaCache,mode=v2,rdt=0.12,ws=1,fn=1,bn=1,seacache_mode=flow,seacache_feature_shape=64x64,seacache_power_exp=2.0`
(`hit` runs eager; `compile` adds `--compile-config transformer` for regional compile). Qwen-Image 2.1
calibrator arms use `rdt=0.24,ws=2,fn=1,bn=1` and `true_cfg_scale=1.0`, except the Qwen-Image 2.1
SeaCache arms (no KV, `rdt=1e9,ws=2,mcc=1`, see below) and the targeted warmup reruns noted below.
Calibrator arms use `mode=v2` for `hit`/`compile` and `auto=true` for `auto`; `mc=0` arms use
`mc=0,rdt=1e9`. Stats are `dispatch/compute/decisions/cached/forced` summed over the warmup and
repeat runs; PSNR / SSIM compare each arm against its model's stock no-cache baseline (skimage, uint8
BGR); `sha` marks PNG sha256 equality with that baseline. Every matrix table arm exited 0 and
every deterministic `mc=0` arm reproduced its baseline PNG bit for bit: FLUX arms against
`stock`, Qwen-Image 2.1 arms against `stock` except the SeaCache arms against `stock_nokv`
(`stock_nokv` vs default-KV `stock`: 33.846 dB / 0.98575); the targeted reruns described below
also completed without errors and saved their outputs.

#### FLUX.1-dev 1024²×28, seed 0 (baseline 16.63 s / 33.82 GB)

| Algorithm / arm | Inference (s) | Peak (GB) | Stats | PSNR / SSIM vs baseline | `mc=0` sha |
|---|---:|---:|---|---|---|
| TaylorSeer `hit` | 8.83 | 33.95 | 3192/1652/56/28/0 | 21.94 / 0.91972 | `mc=0` 16.76 s, ✓ |
| TaylorSeer `compile` / `auto` | 7.82 / 14.18 | 34.01 / 34.08 | 3192/1652/56/28/0 / 3192/2716/112/28/0 | 21.735 / 0.9163 / 22.528 / 0.92239 | — |
| HiCache `hit` | 8.77 | 33.95 | 3192/1652/56/28/0 | 21.766 / 0.91652 | `mc=0` 16.79 s, ✓ |
| HiCache `compile` / `auto` | 7.82 / 11.99 | 34.01 / 34.08 | same / 3192/2284/112/40/0 | 21.704 / 0.91562 / 21.409 / 0.90509 | — |
| BRACE `hit` | 8.76 | 33.92 | 3192/1652/56/28/0 | 21.708 / 0.91105 | `mc=0` 16.79 s, ✓ |
| BeziCast `hit` | 8.76 | 34.00 | 3192/1652/56/28/0 | 21.847 / 0.91468 | `mc=0` 16.77 s, ✓ |
| DMD `hit` | 8.79 | 38.10 | 3192/1652/56/28/0 | 21.852 / 0.92274 | `mc=0` 16.77 s, ✓ |
| FoCa `hit` | 8.75 | 33.95 | 3192/1652/56/28/0 | 21.754 / 0.91047 | `mc=0` 16.81 s, ✓ |
| SVD-Cache `hit` | 9.38 | 33.92 | 3192/1652/56/28/0 | 19.789 / 0.87151 | `mc=0` 17.42 s, ✓ |
| SVD-Cache `compile` / `auto` | 8.45 / 13.75 | 33.98 / 34.03 | same / 3192/2356/112/38/0 | 20.257 / 0.87444 / 19.905 / 0.85234 | — |
| Residual Motion `hit` | 8.75 | 33.90 | 3192/1652/56/28/0 | 21.867 / 0.91846 | `mc=0` 16.79 s, ✓ |
| SeaCache `hit` | 13.35 | 33.89 | 3192/2532/56/12/0 | 38.615 / 0.98945 | `mc=0` 16.84 s, ✓ |
| SeaCache `compile` / `auto` | 11.83 / 14.02 | 33.95 / 33.97 | 3192/2532/56/12/0 / 3192/2628/112/22/0 | 28.289 / 0.96791 / 38.67 / 0.98976 | — |
| SeaCache + TaylorSeer `hit` | 13.33 | 33.97 | 3192/2532/56/12/0 | 40.467 / 0.99333 | — |

#### Qwen-Image 2.1 Turbo 1024²×8, seed 0 (baseline 3.50 s / 36.81 GB)

| Algorithm / arm | Inference (s) | Peak (GB) | Stats | PSNR / SSIM vs baseline | `mc=0` sha |
|---|---:|---:|---|---|---|
| TaylorSeer `hit` | 2.41 | 36.97 | 512/332/16/6/4 | 24.038 / 0.86606 | `mc=0` 3.57 s, ✓ |
| TaylorSeer `compile` / `auto` | 6.11 / 2.45 | 38.97 / 36.97 | same | 23.952 / 0.86722 / 24.038 / 0.86606 | — |
| HiCache `hit` | 2.41 | 36.97 | 512/332/16/6/4 | 24.038 / 0.86606 | `mc=0` 3.57 s, ✓ |
| HiCache `compile` / `auto` | 5.54 / 2.45 | 39.03 / 36.97 | same | 23.952 / 0.86722 / 24.038 / 0.86606 | — |
| BRACE `hit` | 2.41 | 36.93 | 512/332/16/6/4 | 24.038 / 0.86606 | `mc=0` 3.57 s, ✓ |
| BeziCast `hit` | 2.40 | 36.97 | 512/332/16/6/4 | 24.038 / 0.86606 | `mc=0` 3.56 s, ✓ |
| DMD `hit` | 2.40 | 37.09 | 512/332/16/6/4 | 24.038 / 0.86606 | `mc=0` 3.57 s, ✓ |
| FoCa `hit` | 2.40 | 36.97 | 512/332/16/6/4 | 24.038 / 0.86606 | `mc=0` 3.57 s, ✓ |
| SVD-Cache `hit` | 6.01 | 36.94 | 512/332/16/6/4 | 24.049 / 0.86635 | `mc=0` 7.21 s, ✓ |
| SVD-Cache `compile` / `auto` | 9.15 / 6.09 | 39.00 / 36.94 | same | 23.953 / 0.86716 / 24.049 / 0.86635 | — |
| Residual Motion `hit` | 2.41 | 36.90 | 512/332/16/6/4 | 24.038 / 0.86606 | `mc=0` 3.58 s, ✓ |
| SeaCache `hit` (no KV) | 2.72 | 36.89 | 512/332/16/6/0 | 26.639 / 0.90704 (vs `stock_nokv`) | `mc=0` 4.00 s, ✓ vs `stock_nokv` |
| SeaCache `compile` / `auto` (no KV) | 2.44 / 2.74 | 36.89 / 36.89 | 512/332/16/6/0 | 25.933 / 0.89652 / 26.639 / 0.90704 (vs `stock_nokv`) | — |
| SeaCache + TaylorSeer `hit` (no KV) | 2.70 | 36.98 | 512/332/16/6/0 | 26.852 / 0.93796 (vs `stock_nokv`) | — |

- Qwen-Image 2.1 SeaCache arms disable the transformer's prefix KV cache
  (`--sampling-config '...,use_kv_cache=false'`) and use `seacache_feature_shape=18x229` (4122
  packed tokens) with `rdt=1e9,ws=2,mcc=1`; their baseline is a no-cache no-KV run
  (`stock_nokv`: 4.03 s / 36.80 GB; `stock_nokv` vs default-KV `stock` is 33.846 dB / 0.98575).
  The default KV path changes the packed sequence from text+image tokens (4122) in the prefill
  pass to image tokens only (4096) in decode passes, so a single `seacache_feature_shape` cannot
  match both; use plain DBCache there.
- Calibrator and SeaCache `mc=0` arms all report `compute == dispatch` (`cached_steps=0`) and
  reproduce their baseline PNG bit for bit; hit arms keep the expected `cached_steps` and PSNR /
  SSIM above. The FLUX DMD `hit` arm reported a 38.10 GB peak while the other FLUX calibrator hit
  arms reported 33.90-34.00 GB; the run passed and the value is recorded as measured.
- The `ws=2` Qwen-Image 2.1 calibrator `hit` rows above reproduce the plain DBCache v2 image for
  every calibrator except SVD-Cache (identical PNG sha256 to the uncalibrated
  `qwen21turbo.layerwise.c1` arm from the quantization/offload table above); each 8-step run has
  5 full-compute passes and 3 hit passes, and the first hits do not use a derivative/history
  forecast (the calibrator falls back to the previous residual), so these rows verify
  wiring/parity rather than calibrator effect. Targeted reruns on Qwen-Image 2.1: at
  `ws=4,rdt=0.24` (6 compute + 2 hit passes per run) BRACE (29.987 dB / 0.95643), FoCa
  (29.398 / 0.93533), Residual Motion (27.734 / 0.90416) and SVD-Cache (31.625 / 0.9668) differ
  from plain DBCache while TaylorSeer/HiCache/DMD/BeziCast still match it; at `ws=5,rdt=1e9`
  (5 compute + 3 hit passes per run) TaylorSeer (25.821 / 0.81509), HiCache (31.925 / 0.94004) and
  BeziCast (30.173 / 0.86291) differ from plain DBCache; DMD with the default `history=6` still
  matches it because its fit fails on this 8-step snapshot window and it reuses the newest snapshot
  (the log warns `DMD fit failed ...`), while DMD with `history=2` differs (21.725 / 0.57816). All
  eight calibrators therefore can affect Qwen-Image 2.1 output with suitable
  warmup/hyperparameters.
- The FLUX SeaCache `compile` arm's 28.289 dB / 0.96791 in the table above is its cross-baseline PSNR
  against eager `stock` (historical measurement kept as recorded), **not** SeaCache's accuracy loss
  under compile. An earlier footnote here attributed the drop to compile changing the numerics seen
  by SeaCache's residual-diff gate and reconstruction; controlled re-measurement on 2026-12-29
  disproved that attribution (see below). The other FLUX/Qwen compile arms differed from their eager
  hits by only 0.06-0.71 dB against `stock`, which masked the compile-vs-eager baseline drift under
  their much larger cache approximation error (~21.8 dB PSNR for DBCache/calibrator `hit` arms) rather
  than proving their compile cache error is that small.

**FLUX.1-dev SeaCache × compile baseline re-measurement (2026-12-29, 1024²×28, same SeaCache config as above)**

`compile base` is a no-cache run with the same `--compile-config transformer` regional compile
(`compile_repeated_blocks`, `fullgraph=False`) used by the `compile` arm. All values are `PSNR (dB) / SSIM`
computed with float MSE (peak 255) and `skimage.metrics.structural_similarity` (`channel_axis=2`, `data_range=255`):

| Seed | `compile base` vs `stock` (compile baseline floor) | `eager SeaCache` vs `stock` | `compile SeaCache` vs `compile base` (same-baseline cache error) | `compile SeaCache` vs `stock` (old cross-baseline) |
|---|---:|---:|---:|---:|
| 0 | 28.316 / 0.97022 | 38.615 / 0.98945 | 38.558 / 0.99059 | 28.289 / 0.96791 |
| 1 | 30.947 / 0.98615 | 41.994 / 0.99239 | 41.698 / 0.99143 | 30.882 / 0.98424 |
| 2 | 35.013 / 0.98486 | 39.721 / 0.98904 | 38.694 / 0.98849 | 34.924 / 0.98179 |

- The pure compile baseline alone (cache completely disabled) differs from eager `stock` by
  28.316 / 30.947 / 35.013 dB on seeds 0/1/2. The old cross-baseline numbers (28.289 / 30.882 / 34.924)
  track that floor within 0.027-0.089 dB: they measure Inductor compile-vs-eager trajectory drift,
  not SeaCache cache loss. Against its **own** compile baseline, SeaCache under compile achieves
  38.558 / 41.698 / 38.694 dB — matching eager SeaCache (38.615 / 41.994 / 39.721 dB) within seed noise.
- **Zero-cache-step control (`mc=0,rdt=1e9` + `--compile-config transformer`) is bit-exact with pure
  regional compile**: PNG sha256 `1bb1248c…` matches `compile base` (`PSNR = inf`), and `PSNR(mc=0 compile)`
  against `stock` is exactly the 28.316 dB floor. Cache hooks, context buffers and SEA anchor writes
  add zero perturbation when no step is cached. Multiple independent compile processes (including a
  separate Inductor cache dir) produced the identical PNG (`sha256 1bb1248c…`, A/A difference 0).
- **Why SeaCache's gate and reconstruction are not re-numericed by compile**: `can_cache`,
  `seacache_similarity`, `apply_cache`, `set_Fn_buffer` and context buffer mutators are decorated with
  `@torch.compiler.disable` (outside compiled graphs). The SEA FFT filter (`apply_sea_filter`) runs in
  eager fp32 (`torch.fft.fftn`/`ifftn` on `float()` inputs) and its outputs are held in context `buffers`;
  residual cache reconstruction is a non-in-place `hidden_states_prev + hidden_states`. Per-block
  Python scheduling and cache decisions stay outside compiled graphs.
- **Other controls (seed 0)**: `mode=v1` and `mode=v2` SeaCache compile PNGs are bit-identical; forcing
  `float32_matmul_precision="highest"` on the uncached compile run (verified active at runtime, overriding
  cache-dit's default `"high"`) or setting `CACHE_DIT_FORCE_DISABLE_CUSTOM_COMPILE_CONFIG=1` both gave
  PNG sha256 `1bb1248c…` (`PSNR = inf` against default uncached compile), so neither TF32 nor custom
  Inductor options caused the baseline divergence. The model runs in bf16 (`Torch Dtype: torch.bfloat16`),
  and Inductor codegen/fusion in bf16 is sufficient to shift the denoising trajectory to the ~28-35 dB
  floor above.
- **What is verified at each level**: on GPU the uncached-path equivalence is proven bit-exactly by
  `mc=0` + compile; on the hit path, `hit` and `compile` reported identical aggregate cache stats
  (`dispatch/compute/decisions/cached/forced` = `3192/2532/56/12/0` summed over warmup+repeat) and
  identical 3-decimal residual-diff quantile tables, with matching same-baseline PSNR/SSIM above. We do
  not dump per-step Inductor decision traces on GPU; per-pass invariants are pinned on CPU tiny models
  by `tests/api/test_seacache_v2.py` under `torch.compile(..., backend="eager" | "aot_eager", fullgraph=False)`,
  which assert bit-exact `mc=0` vs uncached compiled outputs, and per-pass equality of `can_cache`
  decisions, outputs and all `__seacache_anchor_` buffers against eager across an alternating
  miss/hit sequence (visual inspection on seeds 0-2 also found no structural or text-glyph defects).
- **Guidance**: when measuring step-caching accuracy with `torch.compile`, always compare cached compile
  against a **baseline with the identical compile flags and no cache hits** — ideally an `mc=0` control
  run with the exact same `--compile-config` settings (verify it is bit-exact with your reference compile
  setup). Never cross-compare cached compile against uncached eager PSNR, and do not treat summary
  cached-step totals or rounded quantile tables alone as proof of per-step decision identity.
