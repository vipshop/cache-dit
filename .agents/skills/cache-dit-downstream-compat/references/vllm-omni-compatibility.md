# vLLM-Omni private Cache-DiT contracts (`probe_vllm_omni.py`)

vLLM-Omni's `vllm_omni/diffusion/cache/cachedit/` module talks to cache-dit through a mix of
public top-level names and **private `cache_dit.caching.*` symbols**, and its custom
per-model enablers (`model_specific.py`) subclass cache-dit internal classes. That surface is
not covered by the generic `probe_api.py` symbol list, so this extension audits it directly.

**Scope**: this is an *import/contract-level* CPU probe. It proves the import face resolves,
that the exact keyword arguments vLLM-Omni passes are accepted, and that the private state
contract (context manager, pipe-class cache marker, `ContextNotExistError`, context config
write-back) holds on a synthetic CPU pipeline. It does **not** run a vLLM engine end to end
and makes no claims about runtime serving behavior.

## Audited upstream revisions

| upstream | commit | local evidence |
|---|---|---|
| vllm-omni `main` | `04e65ff07d60d47724294460e8a8561fd7cfe96f` | scanned/probed 2026-12; 48 production import bindings (65 incl. tests) |
| vllm-omni `main` (older local checkout) | `2abb4828d141ddca997d3b46dbde9cae81ffe4bd` | same `cachedit/` import face at `backend.py:13-17` |

## Current matrix

Probe against cache-dit `main` (commit `ac6e839b`, archive snapshot so `__version__` prints
`unknown version`; trust `--expect-root` + the printed `cache_dit.__file__`):

```bash
PYTHONPATH=<cache-dit>/src CUDA_VISIBLE_DEVICES="" <python> \
  scripts/probe_vllm_omni.py \
  --label main --expect-root <cache-dit>/src/cache_dit \
  [--repo <vllm-omni-checkout>] --json-out vllm-omni-compat.json
```

Result at the commit above: `9/9 PASS` (8 PASS + 1 SKIPPED without `--repo`); with
`--repo`, all **14 distinct import bindings** of each audited checkout resolve. Exit 0.
On a deliberately broken target (stub `cache_dit` package without the private modules) the
probe reports FAIL and exits 1.

## Private import face (7 symbols)

| symbol | import site (`@04e65ff0`) | used by vLLM-Omni for |
|---|---|---|
| `caching.block_adapters.FakeDiffusionPipeline` | `model_specific.py:18` | `isinstance(block_adapter.pipe, FakeDiffusionPipeline)` decides `persistent_context` (`model_specific.py:648`) — a test fixture that became a production dependency; moving or renaming it breaks vLLM-Omni silently |
| `caching.cache_adapters.cache_adapter.CachedAdapter` | `backend.py:16`, `config.py:16`, `model_specific.py:19`, `models/minimax_h3/reference_kv_cache_dit.py:12` | subclassed by `Wan22S2VCachedAdapter` / `BagelCachedAdapter` / `QwenImage21CachedAdapter` / `SensenovaCachedAdapter`; `adapter_cls.apply(cache_target, cache_config=..., calibrator_config=...)` (`backend.py:356-360`) |
| `caching.cache_contexts.cache_manager.ContextNotExistError` | `backend.py:17`, `model_specific.py:23` | caught around `get_context(...)` (`backend.py:280-282`) and around `context_manager.set_context(self.cache_context)` (`model_specific.py:758-760`) |
| `caching.cache_blocks.pattern_0_1_2.CachedBlocks_Pattern_0_1_2` | `model_specific.py:20` | subclassed (`BagelCachedBlocks`) |
| `caching.cache_blocks.pattern_3_4_5.CachedBlocks_Pattern_3_4_5` | `model_specific.py:21`, `minimax_h3/reference_kv_cache_dit.py:13` | subclassed (`Wan22S2VCachedBlocks`, `QwenImage21CachedBlocks`, `SensenovaCachedBlocks`, `MiniMaxH3CachedBlocks`) |
| `caching.cache_contexts.BasicCacheConfig` | `model_specific.py:22` | `contexts_kwargs[...]["cache_config"]` typing; `backend.py:247` documents that `BasicCacheConfig.update` ignores `None` values |
| `caching.cache_contexts.cache_manager.CachedContextManager` | `model_specific.py:23` | subclassed (`BagelCachedContextManager`), constructed with `name=` / `persistent_context=` (`model_specific.py:646-648`) |

Public top-level face also imported: `BlockAdapter`, `DBCacheConfig`, `ForwardPattern`,
`ParamsModifier` (`backend.py:15`, `model_specific.py:12-17`), `CalibratorConfig`,
`TaylorSeerCalibratorConfig` (`config.py:10-14`), and `ForwardPattern` by ~25 model
transformers. `scan_refs.py` reports these as 48 production bindings (65 including tests).

## Call-face kwargs contract

| call | site | asserted kwargs |
|---|---|---|
| `cache_dit.summary(target, details=..., logging=...)` | `backend.py:176,192` | `details`, `logging`; result iterated with `getattr(s, "cached_steps", None) or ()` (`backend.py:196`) |
| `cache_dit.refresh_context(transformer, num_inference_steps=..., verbose=...)` | `backend.py:303` | dynamic-only check (signature is `**force_refresh_kwargs`) |
| `cache_dit.refresh_context(transformer, cache_config=DBCacheConfig().reset(...), verbose=...)` | `backend.py:220,293,318` | `cache_config`, `verbose` |
| `DBCacheConfig().reset(num_inference_steps=, enable_separate_cfg=, steps_computation_mask=, steps_computation_policy=, force_refresh_step_hint=, force_refresh_step_policy=)` | `backend.py:216-219,296-301,307-313` | all six keys |
| `cache_dit.steps_mask(mask_policy=..., total_steps=...)` | `backend.py:309` | `mask_policy`, `total_steps` |
| `cache_dit.enable_cache(target, cache_config=..., calibrator_config=...)` | `backend.py:364,378` | both kwargs; a `ValueError` from here is wrapped by vLLM-Omni |
| `cache_dit.disable_cache(target)` | `backend.py:538` | target is the original BlockAdapter/transformer object, not `enable_cache`'s return value |
| `BlockAdapter.is_cached(target)` | `backend.py:37,174,189,214,478` | classmethod |
| `BlockAdapter.assert_normalized(...)`, `pipe.__class__._is_cached` | `model_specific.py:626`, `backend.py:422-424`, `model_specific.py:686` | marker dance below |

## Private attribute and lifecycle contract

What **cache-dit** writes and vLLM-Omni reads (probed with real calls):

- after `enable_cache` on a bare-transformer `BlockAdapter`: the adapter's `pipe` is a
  `FakeDiffusionPipeline`, `type(pipe).__dict__` carries `_is_cached`, the transformer gains
  `_context_manager` / `_context_names`, and `BlockAdapter.is_cached(transformer)` is true;
- `context_manager.get_context(name)` raises `ContextNotExistError` for unknown names;
- per-context `cache_config.steps_computation_mask` / `.steps_computation_policy` are
  writable post-mount (`backend.py:255-283` resets them to `None`/`"dynamic"`);
- `disable_cache(original_adapter)` clears everything (`is_cached` false, no
  `_context_manager`);
- the shared `FakeDiffusionPipeline` class marker: cache-dit marks the *class* cached, so
  vLLM-Omni deletes `pipe_cls._is_cached` before re-enabling (`backend.py:422-424`). The
  probe pins that disable → delete marker → enable (+`TaylorSeerCalibratorConfig`)
  re-engages caching on a fresh transformer;
- wrapped blocks expose `cache_context` / `context_manager` while forward runs (the
  `QwenImage21CachedBlocks` duck-typed face, `model_specific.py:758-760`); block wrapping is
  transient (mounted pre-forward, restored post-forward).

What vLLM-Omni owns (probes must **not** treat these as cache-dit responsibility):
`pipeline._cache_dit_targets`, `pipeline._cache_dit_refresh_for_schedule`,
`pipeline._cache_dit_one_call_per_cfg_rank`, `transformer._cache_dit_adapter_config`
(vLLM-Omni's model-declared adapter config), and `context_manager._cfg_parallel_only`
(written *by* vLLM-Omni onto cache-dit's manager, `backend.py:86-97`).

## Related trap

Mount reuse can fail on cache-dit `1.5.1` when a probe repeatedly mounts the same Python
class (the class flag collision described in the SGLang section); vLLM-Omni avoids it the
same way SGLang does — its `CachedAdapter` subclasses and the `_is_cached` deletion above.
Isolate probe cases or give each its own toy class before blaming a cache-dit regression.
