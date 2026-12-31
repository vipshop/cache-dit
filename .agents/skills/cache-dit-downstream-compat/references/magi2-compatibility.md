# SGLang `magi2_cache.py` compatibility reference and current matrix

Audit date: **2026-12-31**. Target downstream object: SGLang Diffusion's MAGI-2 Base extension at
`python/sglang/multimodal_gen/runtime/cache/magi2_cache.py`, mounted on class `Magi2BaseDiT`. This is
different from the `Magi2Preview` model/BlockAdapter family in cache-dit.

The current matrix is backed by `scripts/probe_magi2.py` running with **real `cache_dit` and real
`magi2_cache`**, not a stubbed package, on CPU only. It does not prove GPU end-to-end quality, speed, or
cross-node Ring execution. Re-run it after any cache-dit bump because `main` moves.

This file is a standing compatibility filing for `magi2_cache.py` as part of cache-dit's cache runtime
community compatibility scope, so SGLang can upgrade cache-dit smoothly across major versions (including
the upcoming `v1.6.0`). It accompanies the compatibility discussion on SGLang PR
[sgl-project/sglang#62745](https://github.com/sgl-project/sglang/pull/62745).

## 1. How SGLang binds this extension

SGLang registers `Magi2BaseDiT` in `_CUSTOM_BLOCK_ADAPTER_SPECS` with `blocks_attr="blocks"`,
`ForwardPattern.Pattern_3`, and `extension="...magi2_cache"`
(`sglang:python/sglang/multimodal_gen/runtime/cache/cache_dit_integration.py:693-697`). It builds an
explicit `BlockAdapter` and prefers that over `BlockAdapterRegister` (`:718-760`, `:854-860`,
`:969-983`), so new cache-dit registry prefixes or `owned` rules do not take over this model.

Lifecycle calls from SGLang:

| Stage | SGLang call site | `magi2_cache.py` entry | Role |
|---|---|---|---|
| pre-mount | `cache_dit_integration.py:842-846` | `prepare` (`:1041`) | Validate modality modes and return the decision group |
| post-mount | `cache_dit_integration.py:1038-1039` | `on_mount` (`:972`) | Install optional modality calibrator, prefetched static-SCM path, or asymmetric controller |
| per-request refresh | `cache_dit_integration.py:1267-1284` | `on_refresh` (`:1057`) | Reset external calibrator/controller state after `cache_dit.refresh_context` |
| end/error cleanup | `sglang:python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/magi2/base_denoising.py:307-328` | `release_cache_step_buffers` (`:1077`) | Drop residual/Taylor/KV tensors without unmounting hooks |
| disable | `cache_dit_integration.py:83-108` (`:87-89` before `:106`) | `on_disable` (`:1160`) | Run before `cache_dit.disable_cache`, so the manager still exists during release |

On `cache-dit <= 1.5.1`, `pipe` is marked cached at the **class** level. SGLang already works around this
by giving each instance a dynamically created subclass before `enable_cache`
(`cache_dit_integration.py:63-80`). A compatibility script that repeatedly mounts the same Python class
without this workaround will report false `Pipeline has been already cached` failures on 1.5.1.

Packaging pins are not uniform across public SGLang extras:

- `sglang:python/pyproject.toml:140` pins `cache-dit==1.5.1`.
- `sglang:python/pyproject_other.toml:166-167` and
  `sglang:3rdparty/amd/wheel/sglang/pyproject.toml:91-103` define `diffusion_hip` with
  `cache-dit==1.3.0` (`diffusion_musa` at `pyproject_other.toml:227-228` is a separate 1.1.8 MUSA extra).
  Therefore HIP deployments may not resolve the same version as the main Python package.

## 2. Private touch surface

`magi2_cache.py` has only one direct lazy import of cache-dit
(`from cache_dit.caching.cache_contexts.calibrators.taylorseer import TaylorSeerState`,
`magi2_cache.py:84-88`), but its real coupling is mostly duck typing and monkeypatching. `scan_refs.py`
alone therefore **cannot** find most of this surface.

| Downstream dependency | Call site in SGLang | cache-dit contract relied on |
|---|---|---|
| `cm.get_calibrator()` returns 2-tuple and is instance-patchable | `magi2_cache.py:320-327` | `cache_manager.py:901-904` (`CachedContextManager.get_calibrator`) |
| `set_Bn_buffer` / `get_Bn_buffer` route through `self.get_calibrator()` and pass `name=prefix` | indirect via cm | `cache_manager.py:1411-1474` (`update(..., name=prefix)`, `approximate(name=prefix)`) |
| `cm.mark_step_begin` then `ctx.get_current_transformer_step() == 0` resets external state once per request | `magi2_cache.py:328-338`, `:840-852` | `cache_manager.py:729-732`; `cache_context.py` `mark_step_begin` / `get_current_transformer_step` |
| `apply_cache` returns `(hidden, encoder)` | `magi2_cache.py:890-904` | `cache_manager.py:1540-1579` |
| `can_cache` accepts one positional tensor and returns bool | `magi2_cache.py:934`, `:856-871` | `cache_manager.py:1588+`; optional `process_group` added later is keyword-defaulted |
| `cm` supports `vars(cm)` and instance `setattr` | `magi2_cache.py:302-308`, `:1167-1173` | `CachedContextManager` is a normal class with `__dict__` |
| `block.call_Fn_blocks` / `call_Bn_blocks` return 2-tuple; `_Mn_blocks()` is iterable | `magi2_cache.py:931`, `:954`, `:968` | `CachedBlocks_Pattern_3_4_5` overrides (`pattern_3_4_5.py:221`, `:266`) and `CachedBlocks_Pattern_Base._Mn_blocks` |
| Instance attributes `block.transformer/cache_prefix/cache_context/context_manager` | `magi2_cache.py:910-919` | `CachedBlocks_Pattern_Base.__init__` |
| `transformer._context_manager` / `transformer._context_names` exist after mount | lifecycle functions, SGLang integration | `enable_cache` on transformer-only explicit adapter |
| `TaylorSeerState(n_derivatives=...)` and mutable `state` dict | `magi2_cache.py:84-89`, `:111-120`, `:950-967` | `state["dY_prev"]` and `state["dY_current"]` are writable lists of length `order == n_derivatives + 1`; `current_step` and `last_non_approximated_step` exist |
| forward pre-hook on original `transformer.blocks[0]` reads `args[1]` as modality ids | `magi2_cache.py:342-348` | At `on_mount`, `transformer.blocks` is still the original 6-block `ModuleList`; cache-dit only swaps `transformer.blocks` to the 1-element wrapper **inside `transformer.forward`** via `ExitStack` (`cache_adapter.py:1153-1189`) and restores it on exit. The hook therefore sits on the original `blocks[0]`, which `call_Fn_blocks` calls as `block(hidden_states, *args, **kwargs)` (`pattern_3_4_5.py:221-236`) with `(hidden, sorted_ids, ...)` (`models/dits/magi2_base.py:4506-4509`), so `args[1]` is `sorted_ids`. Verified on non-prefetch forwards by check 11 |
| `ctx.clear_buffers`, `ctx.buffers`, four calibrator fields and `.reset_cache()` | `magi2_cache.py:1100-1157` | `CachedContext` fields and manager context storage |

## 3. Current compatibility matrix (CPU, real package)

### 3.1 Version-level results

Each row is an independent process running `probe_magi2.py` with `--expect` matching that row. Exit is 0
**only** when every check's status equals its expectation and there are no `FAIL` results.

SGLang high-level `enable_cache_on_transformer` / `refresh_context_on_transformer` /
`disable_cache_on_transformer`, `prepare()` guards, `BlockAdapterRegister.is_supported`, and non-prefetch
pre-hook capture are all part of `probe_magi2.py` itself (check 11), so they are reproduced by the same
command on **every row** below rather than reported from an unshipped script.

| cache-dit target | Commit SHA (`tag^{commit}`) | `--expect` | Probe outcome (11 checks) | Verdict for the tested CPU paths |
|---|---|---|---|---|
| `v1.3.0` | `1a9f717836b25635f3ad050799c0af5964f6143a` | `legacy` | `8 PASS / 3 CHANGED / 0 FAIL` (`NOT_RUN` 0), mismatches 0, exit 0 | **No BROKEN**; legacy static-mask and rollback semantics differ as documented (`diffusion_hip` pin); high-level enable/refresh/disable and `prepare` also pass |
| `v1.5.1` | `339532de0c396f39122e7b89b7edcf24eb6b553c` (installed non-editable `1.5.1` in SGLang conda env) | `legacy` | `8 PASS / 3 CHANGED / 0 FAIL` (`NOT_RUN` 0), mismatches 0, exit 0 | **Compatible for the current SGLang defaults** on tested paths; legacy static-mask behavior documented below |
| `v1.5.14` | `f25a2d6c8c123c06e3aa9f52049957d6ea7b5b23` (`v1.5.14` tag commit; annotated tag object `e281ef8fa0d256b12853c9181c31396e0bda9216`, identical tree) | `modern` | `10 PASS / 1 CHANGED / 0 FAIL` (`NOT_RUN` 0), mismatches 0, exit 0 | **Compatible on CPU paths tested**; only exception rollback and non-default dynamic modes carry SEMANTIC caveats |
| `main` audited SHA | `32901aea284f92fc767fc34a164de202667722c2` (`2026-12-31T13:44:10+08:00`, confirmed via GitHub API and `ls-remote`) | `modern` | `10 PASS / 1 CHANGED / 0 FAIL` (`NOT_RUN` 0), mismatches 0, exit 0 | **Compatible on CPU paths tested** on this exact main commit; re-run for newer `main` |

Important reading notes:

1. `git archive` snapshots do not contain generated `_version.py`, so `cache_dit.__version__` prints
   `"unknown version"` for source archives. The matrix identifies revisions by tag/SHA plus an
   `--expect-root` assertion on `cache_dit.__file__`; it never trusts `__version__` from a snapshot.
2. `v1.5.14` and `32901aea` have **no diff** under `src/cache_dit/caching/cache_blocks/` or
   `src/cache_dit/caching/cache_contexts/`, so their identical probe outcomes are not two independent
   implementations of the manager/block layer. Between those revisions, `cache_interface.py` and
   `caching/v2/` did change, and `main` added native MAGI-2 Base pipeline/runtime files under
   `src/cache_dit/models/pipelines/magi2/`. SGLang's explicit v1 `BlockAdapter` does not select that
   native pipeline, and `BlockAdapterRegister` only registers the `owned` `Magi2Preview` prefix, not
   `Magi2BaseDiT`. Check 11 asserts `BlockAdapterRegister.is_supported` is False for the synthetic
   `Magi2BaseDiT` (accessed via SGLang's `cache_dit_integration.BlockAdapterRegister` handle, which also
   handles `cache-dit < 1.5.0` submodule-only exports) on all four rows.
3. In `main` at `32901aea`, cache v2 files (`caching/v2/installer.py`, `cache_interface.py`) have pending
   calibration suspension changes, but SGLang's explicit `BlockAdapter(...)` currently mounts
   `CachedBlocks_Pattern_3_4_5` (asserted by check 5 via `t.wrapper_types`). If SGLang later enables
   `auto=True` or `mode="v2"`, the single-wrapper and manager monkeypatch assumptions must be re-audited.
4. The one expected `CHANGED` in `modern` is `exception_external_calibrator_rollback`; the three
   expected `CHANGED` values in `legacy` are `static_scm_cold_start`, `static_scm_past_mask`, and
   `exception_external_calibrator_rollback`. Any other `CHANGED` on a modern target is a mismatch and
   exits 1. These `CHANGED` expectations (like `missing_modality_ids_fallback`) are **behavior pins**: if
   a future cache-dit improves external-calibrator rollback or changes the missing-ids fallback, the
   probe intentionally mismatches and exits 1 until this matrix and `EXPECTED` are updated after review.
5. JSON `counts` includes `PASS`, `CHANGED`, `FAIL`, and `NOT_RUN` and always sums to 11 (`len(results)`).

### 3.2 What the eleven checks cover

| Probe check | Expected `legacy` | Expected `modern` | Evidence / what would make it fail |
|---|---|---|---|
| `environment_and_source_resolution` | PASS | PASS | Fails if `cache_dit.__file__` is outside `--expect-root`, `magi2_cache` is outside `--sglang`, or CUDA initialized |
| `api_and_private_state_surface` | PASS | PASS | Fails on missing/renamed methods, dataclass fields, non-dict/short derivative ladder, or partial static-guard surface |
| `taylor_formulas_and_private_clearing` | PASS | PASS | Independent pure-Python finite-difference oracle on a quadratic (nonlinear) signal plus fixed constants. Compares non-`None` `d[1]` and `d[2]` (`vector_norm > 0.1`) on steps 5, 6, 8, 9 for stock `TS_O2` and tuned `ts_o1`/`ts_o2`; asserts `alpha1`/`beta2` tuning changes output vs untuned on >=2 steps; checks manual order-1 clearing neutrality against fixed constants `{1: [1,2], 2: [1,2], 4: [5,10], 5: [6,12]}` |
| `modality_split_layout_dtype` | PASS | PASS | 4 updates then approximation at step 4 so `d[1]` is non-`None` and compared: FP32 audio `ts_o1` (`alpha1=0.8`) matches BF16-rounded oracle bitwise (and is asserted different from `alpha1=1.0`), native BF16 video slice matches oracle, `plain` text equals last computed anchor verbatim; contiguous and non-contiguous ids; BF16 video vs FP32 audio state dtypes |
| `prefetch_real_pattern3_and_lifecycle` | PASS | PASS | Mounts real `CachedBlocks_Pattern_3_4_5` via explicit `BlockAdapter(Pattern_3)`, requires all 4 dispatches through `_prefetched_cache_step`, `cached_steps == [1, 2]`, zero stock `set_Fn_buffer` (tracked via `mc._patch_cm_attr` so `on_disable` restores it), non-empty Taylor states before release, cleared states/buffers after release, original 6-block `ModuleList` outside forward, clean disable |
| `static_scm_cold_start` | CHANGED | PASS | Legacy: `mask[0]=0` returns `can_cache=True` and then raises on missing Taylor state (`AssertionError`/`AttributeError`/`RuntimeError` recognized). Modern: computes safely with `cached_steps == []` |
| `static_scm_past_mask` | CHANGED | PASS | Legacy: `current_step >= len(mask)` returns `can_cache=True`. Modern: `is_step_covered_by_mask()` is False and prefetch fallback returns False |
| `asym_cpu_and_real_manager_wrappers` | PASS | PASS | CPU KV storage/capture/replay/splice, patched manager `apply_cache` non-video splice oracle, double `mark_step_begin`, refresh, LIFO method restoration, budget `disabled` |
| `exception_external_calibrator_rollback` | CHANGED | CHANGED | Behavior pin. Legacy/v1.5.10–v1.5.11: no `_pass_snapshot`, context and external calibrator both stay advanced. v1.5.12+: context counters roll back to 0 while external calibrator stays at step 0 with live `_ts_state` (partial rollback). Improving full rollback also mismatches intentionally |
| `missing_modality_ids_fallback` | PASS | PASS | Codifies current behavior (`magi2_cache.py:198-209`): missing ids silently selects all-video calibration. A future change to this behavior intentionally triggers a mismatch for review |
| `sglang_highlevel_lifecycle` | PASS | PASS | Calls real SGLang `enable_cache_on_transformer`, `refresh_context_on_transformer`, `disable_cache_on_transformer` with class name `Magi2BaseDiT` (so `_CUSTOM_BLOCK_ADAPTER_SPECS` and extension hooks fire). Uses `taylorseer_order=2` so `_prefetched_cache_step` is off; before each of 4 non-prefetch forwards sets `cal._pending_ids = None` and then asserts pre-hook captured `ids` (and `cm.get_calibrator()[0] is cal` once context is bound); asserts original 6 blocks outside forward, `num_steps=6`/`current_step=-1` after refresh, clean hook/calibrator restoration after disable, `prepare()` mode validation and group fallback, and `BlockAdapterRegister.is_supported(t) is False` |

### 3.3 Version boundaries and risk verdicts

| Change / risk | Boundary | Verdict for `magi2_cache.py` | Evidence |
|---|---|---|---|
| Static `can_cache` cold-start and past-mask behavior | `#1508`, commit `d4912cab`, first tag **v1.5.10** | **SEMANTIC** (`v1.5.1` has old behavior; upgrade fixes it). Built-in SGLang 16-step masks all start with 1 and run exactly mask length, so defaults avoid both edges (`base_denoising.py:343-356`). Custom 0-start masks, mismatched `steps > len(mask)`, or reuse after release without refresh are affected | Probe checks 6 and 7; legacy `cache_manager.py` static branch returns True unconditionally, modern `cache_manager.py:1600-1624` checks coverage and `has_stored_Bn_value`, and `:1446` marks storage |
| Continuous cached-step streak rewrite | `#1114`, **v1.5.3** | **SEMANTIC only for dynamic policy / non-covered-mask paths.** Covered static SCM returns before `max_continuous_cached_steps` checks. Dynamic mode's hit sequence and `max_continuous_cached_steps=3` windows must be re-measured | `cache_context.py` `add_cached_step` (`:296-307` on modern; legacy `+=2` logic) and `can_cache` early static return |
| Pass snapshot and in-place clone changes | `#1603`, commit `5581c9ec`, first tag **v1.5.12** | **SEMANTIC on caught exceptions without refresh.** Snapshot covers `context.calibrator`, not `cm._sglang_modality_calibrator`; prefetch also bypasses `CachedBlocks.forward` entirely. Normal SGLang error handling is mitigated by `finally` cleanup plus next-request refresh | Probe check 9; `_pass_snapshot.py:78-133`, `pattern_3_4_5.py:77-112`; modern result `partial rollback` verified |
| Manager stops calling `self.get_calibrator()` in Bn accessors | Any future change | **High SEMANTIC silent failure**: modality calibrator becomes dead code with no exception. Fault injection confirmed probe catches it (see §5.1) | `magi2_cache.py:320-327` vs `cache_manager.py:1422, 1455` (`self.get_calibrator()`) |
| Original `blocks[0]` pre-hook stops receiving `sorted_ids` as `args[1]` | Any future change to how `CachedBlocks` invokes original inner blocks or to positional arg order | **High SEMANTIC silent failure**: `_ensure_layout` sets `_vid_end = seq_len`, treating all tokens as video | `magi2_cache.py:198-209` and `:342-348`. Check 10 proves current fallback; **check 11 proves the hook path itself** on non-prefetch forwards with `_pending_ids` cleared before each call (check 5's `_pending_ids` assert alone would not prove it because `_prefetched_cache_step` overwrites it at `magi2_cache.py:962`) |
| `_prefetched_cache_step` private coupling | Any future change to `CachedBlocks` structure | **BROKEN or SEMANTIC**: assumes `(cached,) = blocks`, `block.cache_prefix` / `_Mn_blocks()`, 2-tuple `call_Fn/Bn`, `prefix + "_Bn_residual"`, and return type `hidden` only | `magi2_cache.py:909-969`, installation conditions at `:1008-1018`; selected in `models/dits/magi2_base.py:4502-4505` |
| Direct `TaylorSeerState` ladder writes and tuned formula | Private state layout / derivative semantics change | **BROKEN** if `state` structure changes; **SEMANTIC** if derivative window or basis rules change while tuned formula still reads `dY_current` manually. Current manual order-1 clear writes are numerically neutral; non-zero `d[1]`/`d[2]` and `beta2` sensitivity are asserted | `magi2_cache.py:91-120, 948-967`; verified by checks 3 and 4 and fault injection A (§5.1) |
| Adaptive RDT `.states` vs custom calibrator `_trackers` | Directly constructing a conflicting `CacheDitConfig` | **Conditional BROKEN** (`calibrator.states` AttributeError), guarded in SGLang's normal config builder | `cache_dit_integration.py:1009-1022` vs `magi2_cache.py:161, 190-196`; normal builder resets both modality modes to `"same"` in `base_denoising.py:647-662` and rejects conflicting fixed SCM |
| Buffer release only enumerates current context plus guessed attribute names | Multiple non-current contexts with retained buffers | **Low SEMANTIC / memory retention**: current single-stack context is cleaned, but `cm._cached_context_manager` is not enumerated explicitly | `magi2_cache.py:1077-1157` (static analysis; current single-context release is probe-verified) |

GPU attention MXFP8 modality splitting (`magi2_base.py` attention paths), Fast loading, and overall
profile speedups are outside this compatibility matrix. Do not infer end-to-end SNR/PSNR/PCM cosine or
speedup improvements from `probe_magi2.py` passing.

## 4. Open PR #62745 boundary

PR [sgl-project/sglang#62745](https://github.com/sgl-project/sglang/pull/62745)
(`https://github.com/sgl-project/sglang/pull/62745`) was **OPEN** at this audit
(`head=68db4ce7fff316d2208e82316b252165c26dc788`, `main` base). Its current diff to `magi2_cache.py` is
only `+11/-2` in `prepare()`:

- `ring_size > 1` plus `audio_never_skip=True` or `modality_audio_calibrator == "never_skip"` raises
  `ValueError` containing `ring_degree=<ring_size> > 1`;
- otherwise `sp_size` (`getattr(transformer, "sp_size", transformer.size)`) and model `sp_group`
  (`getattr(transformer, "sp_group", transformer.group)`) replace `transformer.size` / `transformer.group`
  for group fallback when `sp_group` is None and `sp_size > 1`.

Separately, `base_denoising.py` defaults `audio_never_skip` off on Ring>1 and rejects explicit opt-in,
suggesting modality-split TaylorSeer instead. In the PR model, `sp_size = ulysses_size * ring_size` and
`sp_group` is the full SP group. That PR is unmerged and is not part of the version matrix above; its
merged-`main` `prepare()` behavior is covered by check 11 of `probe_magi2.py`, and cross-node Ring
execution and cache-step agreement were **not** run in this audit.

The new `prepare()` branches on the unmerged PR head were verified with this pure-Python CPU check (no
`cache_dit` import needed, no GPU):

```bash
WS_SGLANG=<sglang>
ENV_PY="$(conda info --base)/envs/<env>/bin/python"
OUT="$PWD/pr62745-check"
mkdir -p "$OUT"
gh api "repos/sgl-project/sglang/contents/python/sglang/multimodal_gen/runtime/cache/magi2_cache.py?ref=68db4ce7fff316d2208e82316b252165c26dc788" \
  -H "Accept: application/vnd.github.raw" > "$OUT/magi2_cache.py"

PR_MAGI2_CACHE="$OUT/magi2_cache.py" WS_SGLANG="$WS_SGLANG" PYTHONPATH="$WS_SGLANG/python" \
  CUDA_VISIBLE_DEVICES="" "$ENV_PY" - <<'PY'
import importlib.util
import os
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("magi2_cache_pr62745", os.environ["PR_MAGI2_CACHE"])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def cfg(audio_never_skip=False, audio_mode="ts_o2"):
  return SimpleNamespace(
      modality_audio_calibrator=audio_mode,
      modality_text_calibrator="ts_o1",
      audio_never_skip=audio_never_skip,
  )


ring_t = SimpleNamespace(size=1, group="u-group", ring_size=2, sp_size=4, sp_group="sp-group")
assert mod.prepare(ring_t, cfg(), None) == "sp-group"
assert mod.prepare(ring_t, cfg(), "explicit-group") == "explicit-group"

for bad in (cfg(audio_never_skip=True), cfg(audio_mode="never_skip")):
  try:
    mod.prepare(ring_t, bad, None)
  except ValueError as exc:
    assert "ring_degree=2" in str(exc)
  else:
    raise AssertionError("expected ValueError for Ring>1 with explicit never-skip audio")

local_t = SimpleNamespace(size=1, group="u-group", ring_size=1, sp_size=1)
assert mod.prepare(local_t, cfg(), None) is None
print("PR #62745 prepare branches PASS")
PY
```

Verified output on 2026-12-31: `PR #62745 prepare branches PASS` (exit 0).

## 5. Reproduce on CPU

Never use `conda run` for these probes; it can resolve to the wrong environment. For a git revision,
export `src` to an isolated directory so an editable install cannot masquerade as the target. Pick
`--expect legacy` for `v1.3.0` / `v1.5.1` and `--expect modern` for `v1.5.14` and current `main`.

```bash
WS_CACHE_DIT=<cache-dit>
WS_SGLANG=<sglang>
ENV_PY="$(conda info --base)/envs/<env>/bin/python"
SKILL="$WS_CACHE_DIT/.agents/skills/cache-dit-downstream-compat"
OUT="$WS_CACHE_DIT/.tmp/magi2-compat"
mkdir -p "$OUT/src-snapshot"
git -C "$WS_CACHE_DIT" archive <target-rev-or-tag> src | tar -x -C "$OUT/src-snapshot"

PYTHONPATH="$OUT/src-snapshot/src:$WS_SGLANG/python" CUDA_VISIBLE_DEVICES="" \
  "$ENV_PY" "$SKILL/scripts/probe_magi2.py" \
  --sglang "$WS_SGLANG" \
  --label "<human-label>" \
  --expect modern \
  --expect-root "$OUT/src-snapshot/src/cache_dit" \
  --json-out "$OUT/<human-label>.json"
```

For an installed `cache-dit==1.5.1`, omit the snapshot `src` from `PYTHONPATH` (keep
`PYTHONPATH="$WS_SGLANG/python"`), pass `--expect legacy`, and pass the installed package directory as
`--expect-root`. Check `cache_dit.__file__` in the JSON before trusting the result.

Supplementary SGLang tests are useful smoke checks, **but are not cross-cache-dit-version evidence**:
`test_cache_dit_integration.py` mostly installs a stub `cache_dit` and contains no MAGI-2 case, while the
two cache-related cases in `test_magi2_base.py` only exercise pure-Python classes and never trigger
`magi2_cache.py`'s lazy cache-dit import.

```bash
PYTHONPATH="$WS_SGLANG/python" CUDA_VISIBLE_DEVICES="" "$ENV_PY" -m pytest \
  "$WS_SGLANG/python/sglang/multimodal_gen/test/unit/test_magi2_base.py" -q \
  -k "asym_cache_request_boundaries or modality_extrapolation_resets_on_shape_and_request_changes"
```

### 5.1 Fault-injection and negative-gate validation (2026-12-31, CPU)

To prove the probe fails for the right reason rather than passing vacuously, two independent mutations
were applied to fresh copies of `main` at `32901aea` and run with `--expect modern` using the exact final
script:

| Mutation on a temporary source copy | Exit code | Counts / mismatches | Checks that flipped status | Checks that stayed expected |
|---|---|---|---|---|
| `taylorseer.py` `derivative`: `window = 2 * (self.current_step - self.last_non_approximated_step)` | `1` | `8 PASS / 1 CHANGED / 2 FAIL`, mismatches `2` | `taylor_formulas_and_private_clearing` (`PASS -> FAIL`), `modality_split_layout_dtype` (`PASS -> FAIL`) | all other 9 checks matched their expectation |
| `cache_manager.py` `set_Bn_buffer` and `get_Bn_buffer` non-CFG branch: `calibrator = self.get_context().calibrator` instead of `self.get_calibrator()` | `1` | `9 PASS / 0 CHANGED / 2 FAIL`, mismatches `2` | `prefetch_real_pattern3_and_lifecycle` (`PASS -> FAIL`), `exception_external_calibrator_rollback` (`CHANGED -> FAIL`) | `taylor_formulas_and_private_clearing` and `modality_split_layout_dtype` **stayed PASS** (among the 9 expected-status matches) |

Lessons from the two rows:

- Row 1 flips both formula comparisons because check 4 also compares non-zero `d[1]` on the video slice
  rather than comparing only the stored anchor.
- Row 2 is why standalone calibrator formula/layout unit tests are not enough: checks 3 and 4 call the
  calibrator directly and stay green when the manager bypasses `get_calibrator()`, whereas the mounted
  `CachedBlocks_Pattern_3_4_5` check 5 requires non-empty custom-calibrator Taylor state and catches it.

Negative CLI / import gates verified on the same final script (each in its own process):

| Case | Exit code | Observed JSON result |
|---|---|---|
| `v1.5.14` run with wrong `--expect legacy` | `1` | `0 FAIL` — the 2 mismatches are `static_scm_cold_start` and `static_scm_past_mask` reporting `PASS` vs expected `CHANGED`; proves status mismatches alone trigger exit 1 |
| `--expect-root /nonexistent/cache_dit` | `1` | `environment_and_source_resolution` = `FAIL`, `mismatches = 1`, `sum(counts.values()) = 11` |
| `cache_dit` package raising `ImportError` at import time | `1` | `counts == {"PASS": 0, "CHANGED": 0, "FAIL": 1, "NOT_RUN": 10}` (sums to 11 = `len(results)`), `mismatches = 11` |

`--expect-root` and `cache_dit_file` in each JSON also confirmed `cache_dit.__file__` resolved inside the
intended snapshot or mutated copy during all runs above.
