---
name: cache-dit-downstream-compat
description: "Check whether cache-dit's changes break a downstream framework that calls cache-dit (vllm-omni / sglang-diffusion / xDiT / TensorRT-LLM visual_gen, or any new caller). Use when cache-dit has landed refactors, renames, registry additions or behavior changes and the downstreams pin an older version; when a downstream reports `ImportError` / `AttributeError` / `AssertionError` / silent quality drift after a cache-dit bump; when preparing a cache-dit release and you need a blast-radius report per downstream; or when writing a new cache-dit integration and you want to know which APIs are safe to depend on. 触发词：下游兼容性、cache-dit 版本升级、API 不兼容、接口断裂、sglang cache-dit、vllm-omni cache-dit、xDiT cache-dit、TensorRT-LLM cache-dit、升级 cache-dit 后精度下降、注册表派发、BlockAdapterRegister."
user-invocable: true
---

# cache-dit → downstream compatibility audit

Answer one question: **do the cache-dit symbols, signatures and *semantics* a downstream relies on still
hold on the target revision?** Import-level breaks are the easy half; the expensive bugs are semantic
(dispatch gate, CFG accounting, cache-streak counters). Both must be checked.

## When to run this

- cache-dit landed refactors/renames or new model adapters, and a downstream pins an older version.
- A downstream bumps its cache-dit pin and reports a failure or a quality drop.
- Preparing a cache-dit release: produce a per-downstream blast radius.
- Writing a new integration: know which cache-dit surface is contractual vs incidental.

## Step 0 — pin down the two revisions (never skip)

For each downstream, record **the exact cache-dit version it will actually resolve**, not the one you
assume. Note the shape of the specifier, because it decides what the audit means:

| specifier shape | example | meaning for the audit |
|---|---|---|
| exact pin | `cache-dit==1.5.0` | compare that tag vs the target revision |
| range with upper bound | `>=1.5.0,<1.6.0` | pip resolves the newest release; a 1.6 break is blocked |
| **open-ended** | `cache-dit>=1.3.5` | anything can land, including an unreleased `main` — treat as highest risk |

Also resolve the tag boundary of any behavior change you find: `git tag --contains <commit>` tells you
whether a downstream on `1.5.1` already has it.

## Step 1 — enumerate the touch surface (`scripts/scan_refs.py`)

```bash
python scripts/scan_refs.py <downstream-dir>            # human summary
python scripts/scan_refs.py <downstream-dir> --json     # machine readable
```

It AST-walks every `*.py` and reports `from cache_dit…import X`, `import cache_dit` + `cache_dit.<attr>`
uses. Do not rely on `grep` alone: multi-line imports and `getattr(cache_dit, name)` are easy to miss,
and comments/docs produce false positives. Skip rules apply to directory segments *relative to the scan
root only* (`rel.parts[:-1]`): a checkout that itself lives under `.tmp/` is scanned normally — the
root's own path never masks the tree — while real in-repo `.tmp`/`build`/`third_party` subdirectories
are still pruned. Also do not treat this scan as sufficient for SGLang's
`runtime/cache/magi2_cache.py`: it has one lazy `cache_dit` import but mostly reaches cache-dit through
`context_manager` monkeypatches, duck-typed `CachedBlocks` methods, and `TaylorSeerState` dictionary
mutations. Use `scripts/probe_magi2.py` and `references/magi2-compatibility.md` for that extension.

## Step 2 — resolve every symbol on the target revision

Run the probe inside an env where `import cache_dit` resolves to the **target tree**, never to a
pre-installed copy:

```bash
ENV_PY="$(conda info --base)/envs/<env>/bin/python"   # never `conda run` for this: it can route elsewhere
PYTHONPATH=<cache-dit>/src "$ENV_PY" scripts/probe_api.py
```

`probe_api.py` prints the version plus signatures of the surface all four known downstreams use. Diff it
against the downstream's call sites; a symbol that moved package (`cache_dit.quantization.svdq_*` →
`kernels.cuda_ext_*`) or a module that got renamed (`_utils`→`cli`, `parallelism`→`distributed` at
**v1.3.6**, `attention._interface`→`interface`, `kernels._svdquant`→`svdquant`) shows up here.

Verify the interpreter really points at the tree: print `cache_dit.__file__`. An editable install can
outrank `PYTHONPATH` in other setups, so check instead of assuming.

## Step 3 — registry dispatch and gate semantics (`scripts/diff_registry.py`)

The single most productive check for cache-dit. `BlockAdapterRegister` dispatches by **class-name
prefix**, and downstreams keep upstream class names on vendored copies.

```bash
python scripts/diff_registry.py --repo <cache-dit> --base v1.5.1 [--target HEAD]
```

It prints prefixes added/removed and, for the target, which prefixes are marked `owned=True`
(adapter valid only for cache-dit's own vendored pipeline). Then apply the two rules:

1. **Gate loosening**: a downstream that gates on `BlockAdapterRegister.is_supported(transformer)` will
   silently start accepting new families when cache-dit registers them. Enumerate the downstream's model
   class names against both prefix sets (`diff_registry.py --classes <dir>`).
2. **Owned vs family**: before `owned=` existed (PR #1320, in `main` after 2026-11-13), a *foreign* class
   reusing an owned family name was dispatched into an adapter that assumes cache-dit's own
   implementation → hard `AssertionError`, or worse, silent mis-caching (see
   `references/risk-taxonomy.md` §R3). After #1320 such classes are rejected; a downstream relying on the
   silent path must pass an explicit `BlockAdapter`.

## Step 4 — behavior probes (`scripts/probe_behavior.py`)

Symbols existing is not enough. This probes, on a synthetic DiT, every semantic the four known
downstreams depend on:

- `refresh_context(module, num_inference_steps=N)` **merges** into the existing config (Fn/Bn/R kept) —
  `persistent_context` must be `True`, which holds for transformer-only adapters (`BlockAdapter(transformer=…)`)
  but **not** when the adapter carries `pipe=`: then refresh silently warns and no-ops. Downstreams that
  pass a real pipeline must not depend on it.
- `enable_separate_cfg` as a direct refresh kwarg (sequential-CFG models such as Qwen-Image).
- `disable_cache(BlockAdapter)` clears `_is_cached` and `_context_manager`.
- `summary(module)` returns **more than one** `CacheStats` per transformer (observed 2, stable across
  refreshes) — never index `[0]`.
- `steps_mask` on short schedules: `total_steps < 8` accepts only `4` and `6`; anything else asserts.
  Check whether the downstream guards it (TRT-LLM does, xDiT does not).
- `BlockAdapter(auto=True)` no longer requires `forward_pattern`. It routes to `AutoBlockAdapter`,
  which probes the transformer and infers the pattern, so a downstream that relied on the old
  `AssertionError` (or on the prefix-based single-stack selection) sees different behaviour: the
  probe runs **eagerly** with inputs synthesized from the transformer's signature and config
  (`probe_now=True`), because a caller that builds the adapter itself inspects it as soon as
  `enable_cache` returns. A model whose forward has a required argument with no synthesis rule now
  raises where the prefix match used to work. The old selection is kept as
  `BlockAdapter._legacy_auto_block_adapter` but is no longer reached. Which stacks get cached is
  configurable via `stacks_policy` (`"all"` by default, `"longest"` to cache only the longest
  stack without size filtering) and `min_stack_blocks` (default 4, 0 disables): under `"all"`,
  short stacks in a multi-stack transformer are skipped whenever at least one stack reaches it, and
  explicit `include_blocks_names` / `exclude_blocks_names` win over the guard. Auto
  cache now defaults to v2 for both eager and deferred probes; pass `cache_mode="v1"` to an eager
  constructor or `mode="v1"` to `enable_cache` to retain the legacy v1 behavior.
- `enable_cache(..., auto=True)` and `--cache-config 'DBCache,rdt=0.12,auto=True'` are new opt-in
  entry points. `BlockAdapterRegister.is_supported()` is unchanged, so a downstream gating on it is
  unaffected. `auto` only means something together with a cache: passing only `parallelism_config` /
  `attention_backend` / `quantize_config` now raises `ValueError` where it previously just enabled
  those, while passing nothing at all still gets the default `DBCacheConfig`. `auto` bypasses
  registered adapter construction, v1 `patch_functor` lowering, `dummy_blocks_names` and registered
  block selection on purpose. For its default v2 mode, `AutoBlockAdapter` still recovers a matching
  registered `v2_normalization` / `v2_contract` before probing and parallelism. Auto can only be
  installed once per pipeline -- call `disable_cache` before reconfiguring. `probe_fake=False`
  (real-tensor probe) and `stacks_policy` / `min_stack_blocks` are accepted both as `enable_cache`
  keywords and as `--cache-config` keys; `include_blocks_names` / `exclude_blocks_names` are
  accepted in both places too, with `+` separating multiple dotted stack names on the CLI.
- `enable_cache(BlockAdapter(..., auto=True), cache_config=...)` now returns the **probed,
  normalized** `AutoBlockAdapter`, not the adapter the caller passed in. The caller's own object
  stays unpopulated (`blocks is None`), so a downstream that keeps using its own reference must
  switch to the return value. `disable_cache(returned)` and `summary(returned)` need the returned
  adapter.

## Step 4b — SGLang MAGI-2 private contracts (`scripts/probe_magi2.py`)

Run this when auditing `sglang/.../runtime/cache/magi2_cache.py`, bumping SGLang's cache-dit pin, or
preparing a cache-dit release after TaylorSeer, SCM, `CachedBlocks`, or context-manager refactors.
It is CPU-only and uses the real target `cache_dit`, never a stubbed module. It requires an explicit
expectation profile so a lost modern guard cannot silently pass as legacy `CHANGED`:

```bash
ENV_PY="$(conda info --base)/envs/<env>/bin/python"   # explicit conda Python, not conda run
PYTHONPATH=<cache-dit>/src:<sglang>/python CUDA_VISIBLE_DEVICES="" \
  "$ENV_PY" scripts/probe_magi2.py \
  --sglang <sglang> --label <label> --expect modern \
  --expect-root <cache-dit>/src/cache_dit --json-out <cache-dit>/.tmp/magi2-compat/<label>.json
```

Use `--expect legacy` for pre-v1.5.10 targets such as `v1.3.0` and `v1.5.1`, and `--expect modern` for
`v1.5.14` and current `main`. Archive snapshots print `cache_dit.__version__ == "unknown version"`;
trust tag/SHA plus the script's `cache_dit.__file__` check under `--expect-root`, not `__version__`.
The script exits 1 on any `FAIL` **or any status that differs from the selected expectation** (and
`NOT_RUN` counts toward `mismatches` when imports fail).

What it checks (11 checks): internal signatures and derivative ladder shape; an independent pure-Python
Taylor oracle on a nonlinear signal comparing non-`None` `d[1]`/`d[2]` and tuned `alpha1`/`beta2`
sensitivity; modality layout and state dtypes with active `d[1]` checks; real
`CachedBlocks_Pattern_3_4_5` mounting and `_prefetched_cache_step` with proven cache hits and no stock
`set_Fn_buffer` writes; asymmetric KV splice/wrappers; release and LIFO disable restoration; static
cold-start and past-mask semantics; external-calibrator rollback on injected exceptions; the
missing-modality-id all-video fallback (a deliberate behavior pin); and SGLang's real high-level
`enable_cache_on_transformer`/`refresh_context_on_transformer`/`disable_cache_on_transformer` plus
`prepare()` guards and non-prefetch pre-hook capture with `_pending_ids` cleared before each call.
`exception_external_calibrator_rollback` and `missing_modality_ids_fallback` are behavior pins — if a
future cache-dit changes them (even by fixing a caveat), the mismatch is intentional so the expectations
and `references/magi2-compatibility.md` matrix are reviewed together. Current per-version matrices and
exact commit SHA outcomes are in `references/magi2-compatibility.md`.

Also note that `BlockAdapter` mount reuse can fail on `cache-dit 1.5.1` when a probe repeatedly mounts
the **same Python class**: 1.5.1 marks the pipe class as cached. SGLang itself avoids this by creating
per-instance subclasses (`cache_dit_integration.py:63-80`). Do not mistake a combined probe script's
class-flag collision for a MAGI-2 incompatibility; isolate cases or give each its own class.

## Step 4c — vLLM-Omni private cache contracts (`scripts/probe_vllm_omni.py`)

Run this when auditing `vllm_omni/diffusion/cache/cachedit/`, bumping vLLM-Omni's cache-dit pin, or
preparing a cache-dit release after `CachedAdapter` / `CachedBlocks` / context-manager /
`FakeDiffusionPipeline` changes. vLLM-Omni imports **private** `cache_dit.caching.*` symbols (7 of
them, including `FakeDiffusionPipeline` and `ContextNotExistError`) and its custom enablers subclass
`CachedAdapter`, `CachedContextManager` and both `CachedBlocks_Pattern_*` classes, so the public
`probe_api.py` surface is not enough. CPU-only, real target `cache_dit`, exit 1 on any `FAIL`:

```bash
ENV_PY="$(conda info --base)/envs/<env>/bin/python"   # explicit conda Python, not conda run
PYTHONPATH=<cache-dit>/src CUDA_VISIBLE_DEVICES="" \
  "$ENV_PY" scripts/probe_vllm_omni.py \
  --label <label> --expect-root <cache-dit>/src/cache_dit \
  [--repo <vllm-omni-checkout>] --json-out vllm-omni-compat/<label>.json
```

What it checks (9 checks): `cache_dit.__file__` under `--expect-root`; the 6 top-level + 7 private
symbols importable; the exact kwargs vLLM-Omni passes (`summary(details=, logging=)`,
`steps_mask(mask_policy=, total_steps=)`, `enable_cache(cache_config=, calibrator_config=)`,
`DBCacheConfig().reset(...)` with its six keys, `CachedAdapter.apply(...)` and the
`CachedContextManager(name=, persistent_context=)` / `CachedBlocks_Pattern_3_4_5.__init__` subclass
faces); real `refresh_context(num_inference_steps=|cache_config=|verbose=)` calls; the enable
lifecycle private-state contract (`FakeDiffusionPipeline` pipe, class-level `_is_cached`,
`_context_manager` / `_context_names`, strong-hit denoise loop on an `rdt=1e9` positive control,
`ContextNotExistError`, context cache-config write-back, `disable_cache(original_adapter)`); the
stock `CachedAdapter.apply(...)` path; disable → delete pipe-class marker → re-enable (the
`backend.py:422-424` dance); and, with `--repo`, resolution of every cache-dit import binding found
in that checkout. Touch-point tables, per-checkout matrix and the owned-attribute boundary
(`_cache_dit_targets` etc. are vLLM-Omni's own, not cache-dit's) live in
`references/vllm-omni-compatibility.md`. Import/contract level only — it does not run a vLLM engine.

## Step 5 — run the downstream's own tests, cheapest first

| downstream | command | notes |
|---|---|---|
| sglang-diffusion | `PYTHONPATH=<sglang>/python python python/sglang/multimodal_gen/test/unit/test_cache_dit_integration.py` | CPU suite; most cases use a **stub** `cache_dit`, and it has no MAGI-2 case — do not cite it as cross-cache-dit-version MAGI-2 evidence |
| sglang-diffusion MAGI-2 extension | See Step 4b (`scripts/probe_magi2.py --sglang <sglang> ...`) | Real `cache-dit` + real `magi2_cache`, CPU-only; primary evidence for this file |
| sglang MAGI-2 pure-Python smoke | `PYTHONPATH=<sglang>/python CUDA_VISIBLE_DEVICES="" python -m pytest python/sglang/multimodal_gen/test/unit/test_magi2_base.py -q -k "asym_cache_request_boundaries or modality_extrapolation_resets_on_shape_and_request_changes"` | `test_magi2_base.py:433` and `:462` only test pure-Python controller/calibrator classes and never trigger the lazy `cache-dit` import at `magi2_cache.py:84` |
| xDiT | `CUDA_VISIBLE_DEVICES="" PYTHONPATH=<xDiT>:<stub-dir> python -m pytest tests/unit/model_executor/cache/ -q` | needs `CUDA_VISIBLE_DEVICES=""` (else `fp8_comms` hard-imports `yunchang`) plus stubs for `yunchang` / `distvae` |
| vllm-omni | See Step 4c (`scripts/probe_vllm_omni.py --repo <vllm-omni> ...`); import-face smoke: `PYTHONPATH=<vllm-omni> python -c "from vllm_omni.diffusion.cache.cachedit import backend, model_specific"` | the smoke line needs real `vllm`; if absent, the probe's symbol-by-symbol checks are the evidence and say so |
| TensorRT-LLM | `pytest tests/unittest/_torch/visual_gen/test_cache_dit.py` | needs `tensorrt_llm` (compiled libs + `nvtx`); when unavailable, fall back to static + probe evidence and label it |

Report what you could **not** run. "Import face verified, runtime not executed" is an acceptable
conclusion; silently implying a green run is not.

## Step 6 — the e2e sanity run (only when the change can affect numerics)

Baseline vs cache on one GPU, then PSNR/SSIM:

```bash
export FLUX_DIR=<models>/FLUX.1-dev
python -m cache_dit.generate flux --sampling-config 'width=1024,height=1024,steps=28,seed=42' \
    --warmup 1 --repeat 3 --save-path base.png
python -m cache_dit.generate flux ... --cache-config 'type=DBCache' --save-path cache.png
python -m cache_dit.generate flux ... --cache-config 'type=DBCache' \
    --compile-config 'transformer' --save-path cache_compile.png
cache-dit-metrics psnr ssim -i1 base.png -i2 cache.png
```

Confirm cache really engaged (`Optimization` tag carries `DBCache_…_S<n>`, `Collected Context Config`,
`Match Blocks`) — a silent no-cache run also "passes".

## Verdict levels

| level | meaning | example |
|---|---|---|
| **BROKEN** | import/attribute missing, or the call raises | renamed module, removed helper |
| **SEMANTIC** | runs, but caching decisions changed (step accounting, streak cap) | `#1114` streak reset; `has_separate_cfg` from the family table |
| **GATE** | a previously rejected model is now silently accepted | registry prefix growth |
| **COSMETIC** | extra stats / log noise, no behavior change | `summary` returning 2 entries |

Scripts that emit `PASS` / `CHANGED` / `FAIL` (`probe_behavior.py`, `probe_magi2.py`) use a smaller
vocabulary: `PASS` means the asserted contract holds, `CHANGED` maps to **SEMANTIC** (a documented
behavioral difference needing review), and `FAIL` maps to **BROKEN** or a broken numerical/branch oracle.

Deliver one table per downstream: `symbol / call site / verdict / evidence (path:line)`, then the fix
options. Never report a verdict without a file:line or a probe transcript.

## Reference material

- `references/risk-taxonomy.md` — the nine failure classes with a real instance of each (R1–R9).
- `references/findings.md` — the 2026-11-13 audit: pins, per-downstream verdicts, what PR #1320 changed,
  and which traps each downstream already guards against.
- `references/magi2-compatibility.md` — SGLang `magi2_cache.py` touch surface, private-state failure
  modes, current CPU-probed matrix (`v1.3.0`, `v1.5.1`, `v1.5.14`, and a dated `main` SHA), and repro
  commands.
- `references/vllm-omni-compatibility.md` — vLLM-Omni `cachedit/` private import face, call-face
  kwargs, private attribute/lifecycle contract, probed matrix (`04e65ff0`, `2abb4828`), and repro
  commands.

## Traps that cost time

- `conda run -n <env>` can execute a *different* env; use `$(conda info --base)/envs/<env>/bin/python`.
- A downstream test suite that **stubs** `cache_dit` proves nothing about the real package — find the one
  test that imports the real module, or run the probes yourself.
- Metrics: `cache_dit.metrics.calculate_psnr` assumes a 255 peak; feeding float `[0,1]` adds ~48 dB.
- Do not edit downstream repos during an audit unless asked; produce a pasteable diff instead.
