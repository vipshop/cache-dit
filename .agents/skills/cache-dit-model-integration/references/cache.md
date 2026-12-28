# Cache Integration Reference

When to read this: read this file when implementing Cache support, selecting a `BlockAdapter`, handling third-party models, or deciding whether a Normalize Pass is required. Return to `../SKILL.md` for the high-level workflow.

> **Versioning policy:** Cache V1 and V2 coexist long-term; V2 neither replaces nor deprecates V1.
> For a new model, prefer designing and validating V2 per-block dispatch first, using `V2Contract`
> and a normalized-v2 recipe only when the stock loop needs canonicalization. Retain V1 when its
> established lowering or compatibility path is the better fit. This preference does not change the
> non-auto default (`v1`) and is not a reason to rewrite a correct existing V1 integration.

## 1. Cache Integration: BlockAdapter + ForwardPattern

### 1.1 Concept

cache-dit's caching engine works by intercepting the forward pass of DiT transformer blocks. To do this, it needs to know:

1. **Where the blocks are** — which `ModuleList` attribute holds the repeated transformer blocks.
2. **What goes in and out** — the block's `forward()` input/output signature ("forward pattern").
3. **Any model quirks** — separate CFG passes, special patching needs, etc.

All of this is described by a single `BlockAdapter` dataclass instance.

### 1.1a Skip the adapter entirely: AutoBlockAdapter

For a quick smoke test, or a model whose stacks follow plain conventions, you do not have to write
an adapter at all. `AutoBlockAdapter` probes the transformer and infers both the block stacks and
the `ForwardPattern` from the observed block calls:

```python
import cache_dit
from cache_dit import AutoBlockAdapter, DBCacheConfig

cache_dit.enable_cache(AutoBlockAdapter(pipe=pipe), cache_config=DBCacheConfig())
pipe(prompt="...")     # probes here, then caches
```

`enable_cache(pipe, cache_config=..., auto=True)` does the same and bypasses registered adapter
construction, which is what you want for a model cache-dit has no registered adapter for. These
examples omit `mode` and therefore use auto's default v2; set `mode="v1"` for the legacy behavior.
The generate CLI exposes it as `--cache-config 'DBCache,rdt=0.12,auto=True'`.

The probe runs on the first inference, not at `enable_cache` time: that first call runs the pipeline
front half (text encoding, latent preparation) twice -- once for the aborted capture run, once for
real -- while the denoising loop executes once, so it costs one extra text-encoder pass. The
`cache_dit.generate` CLI and the Ray worker defer transformer compilation until the probe has found
the repeated blocks; a library caller must compile after the first inference itself.

**Why a probe and not signature inspection:** a block's annotation can lie. FLUX.2's
`Flux2SingleTransformerBlock.forward` annotates `tuple[Tensor, Tensor]` but returns a single
tensor, so a signature-based check puts it in the two-output family; the probe sees one tensor and
picks `Pattern_3`, matching the handwritten adapter.

**Limits — when you still need a handwritten adapter:**

- The block forward must declare a `hidden_states` parameter. A model that names it `x` (Z-Image,
  Ming-Image, Bria Fibo 2.0) is rejected.
- Multi-denoiser pipelines (`transformer` + `transformer_2`, e.g. Wan 2.2) are fully probed: each denoiser gets its own stacks and cache contexts. `include_blocks_names`/`exclude_blocks_names` match stack names independently on each denoiser. In `summary().auto_stack_report`, `"transformer"` is still the denoiser **class name**; multi-denoiser reports also add `"transformer_path"` (attribute path such as `"transformer"` / `"transformer_2"`) to distinguish same-class denoisers. A pipeline with no `transformer`/`transformer_ref` still raises.
- Under cache v2, auto stack selection also applies the `Fn`/`Bn` budget (`Fn + Bn < N`) when `enable_cache` supplies it: budget-incompatible stacks are skipped with a warning (explicit `include_blocks_names` naming one raises `ValueError`), and if no stack fits, auto raises instead of rewriting `Fn`. Python `DBCacheConfig` defaults to `Fn=8` (CLI defaults to `Fn=1`), so large-`Fn` Python auto calls on short stacks rely on budget filtering or an explicit smaller `Fn`. Probe-off optional loop arguments that turn on at runtime force a single full-compute pass on that stack and clear its residual history (both CFG branches).
- Anything needing a legacy v1 lowering pass, a dummy-blocks trick, or an externally injected stack.
  Auto cache defaults to v2, which keeps the stock loop and skips the v1-only loop-body rejection/probe
  guard, so loop-body operations and per-layer state are cacheable unless the probe proves their values
  are consumed after the loop. The v1-only caveat applies when `mode="v1"` explicitly selects the
  legacy implementation. Eager probes (`probe_now=True`, `probe_inputs`, `probe_fn`) also default to
  v2; pass `cache_mode="v1"` at construction to enforce the legacy checks. Deferred probes wait for
  `enable_cache` to resolve the mode, so explicit v1 still overrides the auto default before
  normalization and parallelism.
- The probe never guesses: an undecidable output order (two same-shaped outputs with no in-stack
  identity chain), a stack it cannot describe, or a probe failure all raise with the stack name and
  the reason. It never falls back to signature inspection.

It is **experimental** — a warning is logged on the first inference and the output quality must be
checked before relying on it. A production model still gets a registered adapter.

### 1.2 ForwardPattern — The 6 Block I/O Contracts

`ForwardPattern` is an enum in `src/cache_dit/caching/forward_pattern.py`. It captures the hidden-state ordering and forward-signature shape of a family of transformer blocks. Choose the pattern that matches your block's `forward()` signature:

| Pattern             | `forward()` inputs                       | `forward()` returns                      | Return_H_First | Return_H_Only | Forward_H_only | Typical Models                                                         |
| ------------------- | ------------------------------------------ | ------------------------------------------ | -------------- | ------------- | -------------- | ---------------------------------------------------------------------- |
| **Pattern_0** | `(hidden_states, encoder_hidden_states)` | `(hidden_states, encoder_hidden_states)` | `True`       | `False`     | `False`      | Mochi, CogVideoX, CogView4, HunyuanVideo, EasyAnimate                  |
| **Pattern_1** | `(hidden_states, encoder_hidden_states)` | `(encoder_hidden_states, hidden_states)` | `False`      | `False`     | `False`      | Flux transformer_blocks, QwenImage, SD3, VisualCloze                   |
| **Pattern_2** | `(hidden_states, encoder_hidden_states)` | `(hidden_states,)`                       | `False`      | `True`      | `False`      | Wan, Allegro, Cosmos, Anima, LTX-1                                     |
| **Pattern_3** | `(hidden_states,)`                       | `(hidden_states,)`                       | `False`      | `True`      | `True`       | Flux single_transformer_blocks, DiT, PixArt, Sana, Lumina2, SkyReelsV2 |
| **Pattern_4** | `(hidden_states,)`                       | `(hidden_states, encoder_hidden_states)` | `True`       | `False`     | `True`       | (rare)                                                                 |
| **Pattern_5** | `(hidden_states,)`                       | `(encoder_hidden_states, hidden_states)` | `False`      | `False`     | `True`       | (rare)                                                                 |

**How to determine the correct pattern for your model:**

1. Open the block's `forward()` method in diffusers source.
2. Check the parameter list: does it take only `hidden_states`, or also `encoder_hidden_states`? This determines `Forward_H_only`.
3. Check the return statement: does it return one tensor or two? In what order? This determines `Return_H_Only` / `Return_H_First`.
4. Match against the table above. If none fits exactly, open an issue.

### 1.3 BlockAdapter Parameters

Defined in `src/cache_dit/caching/block_adapters/block_adapters.py`. Key parameters:

| Parameter                 | Type                                               | Description                                                                                                                                                                 |
| ------------------------- | -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pipe`                  | `DiffusionPipeline` or `FakeDiffusionPipeline` | The pipeline instance (or a placeholder if no pipeline is available).                                                                                                       |
| `transformer`           | `nn.Module` or `List[nn.Module]`               | The transformer module(s). Single module for most models; list of 2 for dual-transformer models (e.g., Wan 2.2 MoE).                                                        |
| `blocks`                | `nn.ModuleList` or `List[nn.ModuleList]`       | The block collection(s). Single ModuleList for most models; list of 2 for models with dual block types (e.g., Flux:`transformer_blocks` + `single_transformer_blocks`). |
| `forward_pattern`       | `ForwardPattern` or `List[ForwardPattern]`     | Must match`blocks` count. Single pattern for single block list; list of patterns for multiple block lists.                                                                |
| `check_forward_pattern` | `Optional[bool]`                                 | Validate that each block's I/O matches the declared pattern. If left `None` (default), cache-dit **auto-detects**: `True` for `diffusers` transformers, `False` for third-party ones (`maybe_skip_checks()`); it is also forced `False` when the transformer already has an `_hf_hook` / `_diffusers_hook`. Set explicitly for new models.                                                             |
| `check_num_outputs`     | `bool`                                           | If`True`, cache-dit additionally validates that each block returns the exact number of outputs the pattern declares. Needed for models whose blocks can return a variable tuple (e.g., HiDream, HunyuanVideo 1.0). Default `False`.                                             |
| `has_separate_cfg`      | `bool`                                           | Set `True` if the pipeline runs **two separate `transformer.forward()` calls** for the conditional and unconditional passes of Classifier-Free Guidance (CFG). Set `False` if the pipeline concatenates cond+uncond into a single batch and calls `transformer.forward()` **once**. See §1.3.1 for the decision guide and code patterns. |
| `v2_contract`          | `V2Contract`                                         | Declares stock-loop streams, KV policy, forced/auxiliary passes and parallel restrictions for cache v2.                                                                                    |
| `v2_normalization`     | `NormalizationRecipe` or `None`                      | Opt-in Normalize Pass recipe for a special normalized-v2 surface; ordinary cache v2 needs no pass. Legacy v1 lowering still uses the deprecated adapter path under `caching/v1/lowering`. |
| `blocks_name`           | `str` or `List[str]`                           | Override block attribute names (advanced).                                                                                                                                  |
| `dummy_blocks_names`    | `List[str]`                                      | Names of blocks that should be treated as dummy/merged (advanced, e.g., Flux single_transformer_blocks when merged into transformer_blocks).                                |

### 1.3.1 `has_separate_cfg` — Decision Guide & Code Patterns

> **⚠️ This parameter is about the NUMBER of `transformer.forward()` calls per denoising step, NOT about whether CFG is enabled.** A model can use CFG (`guidance_scale > 1`) and still have `has_separate_cfg=False` if the pipeline batches cond+uncond into one forward call.

**Definition:**

| `has_separate_cfg` | Pipeline behavior per denoising step | Number of `transformer.forward()` calls |
|---|---|---|
| `True`  | Pipeline calls `transformer(...)` **twice**: once with cond embeddings, once with uncond embeddings. The two outputs are combined by `noise_pred = uncond + scale * (cond - uncond)`. | **2** |
| `False` | Pipeline concatenates `[latents, latents]` into one batch, calls `transformer(...)` **once** with `encoder_hidden_states=[uncond, cond]`, then splits the output via `chunk(2)`. | **1** |

**Why it matters for caching:** cache-dit caches transformer block outputs. When `has_separate_cfg=True`, the cond and uncond passes have **independent cache contexts** (`"cond"` / `"uncond"`) because their inputs differ. When `False`, there is only one forward pass and one cache context. Setting this incorrectly causes the cache to mix cond/uncond states → garbled output.

**How to decide — read the pipeline's `__call__` denoising loop:**

**Pattern A → `has_separate_cfg=True`** (two separate forward calls):

```python
# WanPipeline (diffusers) — TWO calls, one for cond, one for uncond
latent_model_input = latents.to(transformer_dtype)  # NOT concatenated

with current_model.cache_context("cond"):
    noise_pred = current_model(
        hidden_states=latent_model_input,
        encoder_hidden_states=prompt_embeds,          # cond embeddings
        ...
    )[0]

if self.do_classifier_free_guidance:
    with current_model.cache_context("uncond"):
        noise_uncond = current_model(                 # SECOND forward call
            hidden_states=latent_model_input,         # same latents, NOT batched
            encoder_hidden_states=negative_prompt_embeds,  # uncond embeddings
            ...
        )[0]
    noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)
```

**Tell-tale signs of Pattern A:**
- `latent_model_input` is NOT concatenated (no `torch.cat([latents] * 2)`).
- There are **two** `transformer(...)` / `current_model(...)` calls inside the loop.
- The second call uses `negative_prompt_embeds` / `negative_pooled_projections`.
- `cache_context("cond")` / `cache_context("uncond")` wrap the two calls.

**Models using Pattern A:** `Wan` (`has_separate_cfg=True`), `Flux` (with `do_true_cfg`), `QwenImage`, `CogView4`, `Cosmos`, `SkyReelsV2`, `Chroma`, `HunyuanImage`, `OvisImage`, `LongCatImage`, `GlmImage`, `Helios`, `ErnieImage`, `Krea2`, `JoyImage`, `BriaFibo`.

---

**Pattern B → `has_separate_cfg=False`** (single batched forward call):

```python
# AnyFlowPipeline (diffusers) — ONE call, cond+uncond batched together
latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
# latent_model_input shape: (2*B, ...) — cond and uncond stacked

noise_pred = self.transformer(
    hidden_states=latent_model_input,           # batched cond+uncond
    timestep=timestep,
    encoder_hidden_states=prompt_embeds,        # [uncond_embeds, cond_embeds] stacked
    ...
)[0]

if self.do_classifier_free_guidance:
    noise_uncond, noise_pred = noise_pred.chunk(2)  # split the batched output
    noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)
```

**Tell-tale signs of Pattern B:**
- `torch.cat([latents] * 2)` or `torch.cat([latents, latents])` before the forward call.
- `encoder_hidden_states` is `torch.cat([negative_prompt_embeds, prompt_embeds])` (stacked).
- Only **one** `transformer(...)` call inside the loop.
- Output is split via `noise_pred.chunk(2)` after the forward.
- No `cache_context("cond")` / `cache_context("uncond")` — single context.

**Models using Pattern B:** `AnyFlow` (`has_separate_cfg=False`), `ErnieImage` (`has_separate_cfg=False`), `Krea2` (when `guidance_scale=0`, no CFG at all), distilled models with CFG folded into weights (`guidance_scale=1.0`).

---

**Pattern C → `has_separate_cfg=False`** (no CFG at all, `guidance_scale=1.0`):

```python
# Distilled model — no CFG, single forward, single batch
noise_pred = self.transformer(
    hidden_states=latents,                       # NOT concatenated
    encoder_hidden_states=prompt_embeds,          # only cond
    ...
)[0]
# No chunk(2), no noise_uncond, no CFG combination
```

**Tell-tale signs of Pattern C:**
- `guidance_scale=1.0` (or `0.0`).
- No `do_classifier_free_guidance` branch, no `torch.cat([latents]*2)`.
- Only one forward call with no cond/uncond splitting.

**Models using Pattern C:** AnyFlow (default `guidance_scale=1.0`, CFG folded into weights), ErnieImage Turbo, Krea2 Turbo (`guidance_scale=0.0`), ZImage Turbo (`guidance_scale=0.0`).

> **Note:** Pattern B and Pattern C both use `has_separate_cfg=False`. The difference is whether CFG is active (B: `guidance_scale > 1`, batched) or inactive (C: `guidance_scale <= 1`, single). In both cases there is only ONE `transformer.forward()` call, so cache-dit uses a single cache context.

**Quick decision flowchart:**

```
Read the pipeline __call__ denoising loop.
  │
  ├─ Does it call transformer(...) TWICE per step
  │  (once with cond, once with uncond)?
  │    └─ YES → has_separate_cfg = True
  │
  ├─ Does it torch.cat([latents]*2) and call transformer(...) ONCE,
  │  then chunk(2) the output?
  │    └─ YES → has_separate_cfg = False
  │
  └─ Does it call transformer(...) ONCE with no cat/chunk
     (guidance_scale <= 1, no CFG)?
        └─ YES → has_separate_cfg = False
```

### 1.4 Implementation Templates

#### Template A: Single block list (most common)

```python
# In src/cache_dit/caching/block_adapters/model_adapters/<series>.py

@BlockAdapterRegister.register("MyModel")
def mymodel_adapter(pipe, **kwargs) -> BlockAdapter:
    from diffusers import MyModelTransformer2DModel

    _relaxed_assert(pipe.transformer, MyModelTransformer2DModel)
    return BlockAdapter(
        pipe=pipe,
        transformer=pipe.transformer,
        blocks=pipe.transformer.transformer_blocks,
        forward_pattern=ForwardPattern.Pattern_0,    # adjust to your model
        check_forward_pattern=True,
        **kwargs,
    )
```

#### Template B: Dual block lists (like Flux)

```python
# Standard Flux: both block types use Pattern_1.
# For Flux2 / Nunchaku variants: single_transformer_blocks use Pattern_3 instead.

@BlockAdapterRegister.register("Flux")
def flux_adapter(pipe, **kwargs) -> BlockAdapter:
    from diffusers import FluxTransformer2DModel

    _relaxed_assert(pipe.transformer, FluxTransformer2DModel)
    return BlockAdapter(
        pipe=pipe,
        transformer=pipe.transformer,
        blocks=[
            pipe.transformer.transformer_blocks,
            pipe.transformer.single_transformer_blocks,
        ],
        forward_pattern=[
            ForwardPattern.Pattern_1,
            ForwardPattern.Pattern_1,
        ],
        check_forward_pattern=True,
        **kwargs,
    )
```

#### Template C: Dual transformers (like Wan 2.2 MoE)

```python
@BlockAdapterRegister.register("Wan")
def wan_adapter(pipe, **kwargs) -> BlockAdapter:
    return BlockAdapter(
        pipe=pipe,
        transformer=[
            pipe.transformer,
            pipe.transformer_2,          # second transformer (MoE)
        ],
        blocks=[
            pipe.transformer.blocks,
            pipe.transformer_2.blocks,
        ],
        forward_pattern=[
            ForwardPattern.Pattern_2,
            ForwardPattern.Pattern_2,
        ],
        check_forward_pattern=True,
        has_separate_cfg=True,
        **kwargs,
    )
```

### 1.5 Registration

After implementing the adapter function, import its series module in `src/cache_dit/caching/block_adapters/model_adapters/__init__.py`:

```python
# Add this line (new series file only; keep the list order, the registry is first-match):
from . import mymodel
```

The `BlockAdapterRegister.register("MyModel")` decorator on your function already links the model name. The `model_adapters/__init__.py` import ensures the adapter is discovered at runtime. Optionally expose a package-level name in `src/cache_dit/caching/block_adapters/__init__.py`:

```python
mymodel_adapter = _safe_import(".model_adapters.mymodel", "mymodel_adapter")
```

### 1.6 Third-Party (Non-Diffusers) Models

> **If the model has no diffusers implementation at all** (it ships its own `pipeline_<model>.py` /
> transformer code, or only runs through `trust_remote_code`), or the task **moves a diffusers model's
> source into cache-dit** to own it, the rules below are necessary but not sufficient: read
> [`./custom_models.md`](./custom_models.md) first for the vendor-vs-depend decision, the dispatch
> contracts the owned code must keep, the block-level placement of skip/branch state, and (for a
> migration) the `__module__`-flip audit — a leftover v1 lowering pass stops running once the class is
> no longer a diffusers module.

If your model does **not** come from the official `diffusers` library (e.g., it is defined in `sglang` or another third-party package), follow these rules:

**Do NOT hardcode `from diffusers import ...`.** Instead, use `_safe_import` with name-based matching, or simply skip the diffusers-specific import entirely.

**`_relaxed_assert` is NOT mandatory.** The function (`src/cache_dit/caching/block_adapters/model_adapters/common.py`) checks `transformer.__module__` — if it does not start with `"diffusers"`, the function logs a warning and skips the strict type check automatically. For third-party models, you can:

- Omit `_relaxed_assert` entirely, or
- Call it with `allow_classes=None` to rely on the automatic skip behavior.

**ModelAdapter — third-party BlockAdapter without `_relaxed_assert`:**

```python
@BlockAdapterRegister.register("MyThirdPartyModel")
def mythirdparty_adapter(pipe, **kwargs) -> BlockAdapter:
    # No `from diffusers import ...` — the transformer type is resolved at runtime.
    return BlockAdapter(
        pipe=pipe,
        transformer=pipe.transformer,
        blocks=pipe.transformer.transformer_blocks,
        forward_pattern=ForwardPattern.Pattern_0,
        check_forward_pattern=True,
        **kwargs,
    )
```

**The same principle applies to distributed modules** (CP, TP, TE-P, VAE-P planners): do not hardcode diffusers class names in `@...PlannerRegister.register(...)` if the model is from a third-party library. Instead, register under a descriptive name and ensure the dispatch logic matches on that name.

**Dependency management for third-party models:** The goal is to run the model through cache-dit inside the existing `cdit` conda environment. Follow these rules strictly:

- **Do NOT change** the versions of `torch`, `torchvision`, `transformers`, `diffusers`, `cache-dit`, or `triton` — these are cache-dit's core stack and altering them may break cache-dit itself.
- **Other dependencies** (e.g., `einops`, `opencv-python`, model-specific packages) may be installed ONLY if they do not conflict with the core stack above. Check `pip check` after installing.
- **Prefer importing optional dependencies lazily** (inside adapter/planner functions) rather than at module level, so the model integration does not force all users to install extra packages.
- If the third-party model requires a newer version of a core dependency, work with the cache-dit maintainers to upgrade it centrally rather than changing it unilaterally.

### 1.7 Normalize Pass / legacy v1 lowering — When the Default BlockAdapter Is Not Enough

> ⚠️ **Always check for these pitfalls before declaring the cache integration "done."** A BlockAdapter that looks correct on paper can silently produce wrong results if the `transformer.forward()` has any of the structural issues below. When in doubt, run a full inference with caching enabled and compare PSNR/SSIM against the uncached baseline.

> **Where these passes live now:** model-specific transformations are unified as `NormalizationPass` implementations under `src/cache_dit/normalization/passes/<model>.py`. Most of them only exist for legacy v1 stack-collapse lowering; cache v2 keeps the stock loop and usually does not need a pass. The legacy v1 lowering wrappers (`*PatchFunctor` compatibility classes) are generated dynamically by the explicit path map in `src/cache_dit/caching/v1/lowering/__init__.py` (base class in `functor_base.py`); registering a new pass does not add a v1 wrapper automatically. The old public normalization-functor compatibility package has been removed.

The v1 `BlockAdapter` works by intercepting the block-loop inside `transformer.forward()`. It replaces the original `ModuleList` (e.g., `self.transformer_blocks`) with `UnifiedBlocks` — a wrapper that injects cache look-up/save logic around each block call. This interception is mechanical: it relies on `inspect.signature` to bind arguments and on the assumption that the for-loop body contains **nothing but a single block call**. When the model's `forward()` violates these assumptions, the cache produces wrong results silently (no crash, just corrupted output).

A legacy v1 **`PatchFunctor`** wrapper calls a `NormalizationPass.legacy_apply` that rewrites `transformer.forward()` *before* the v1 `BlockAdapter` is applied. It exists solely to fix structural incompatibilities for v1; cache v2 must not rely on it.

Two categories of pitfalls require a v1 lowering pass:

#### Pitfall A: Block call argument mismatch (keyword vs positional)

**Problem**: `transformer.forward()` calls blocks with **keyword arguments** (e.g., `block(hidden_states=x, encoder_hidden_states=e, temb=t)`), but the block's `forward()` signature defines those parameters as **positional**. When cache-dit's `UnifiedBlocks` wrapper intercepts the call, it uses `inspect.signature.bind()` to match arguments — keyword-to-positional mismatches cause `bind()` to fail or bind to the wrong parameters.

**Symptom**: `TypeError` from `inspect.signature.bind()`, or the cache silently feeds wrong tensors to the block.

**Solution**: Implement the normalization for legacy v1 lowering so it rewrites the call site to pass positional arguments as positional (matching the block's actual signature), keeping only truly keyword-only parameters as keyword args.

**Canonical example — `LTX2CacheNormalizer`** (`src/cache_dit/normalization/passes/ltx2.py`; legacy wrapper `LTX2PatchFunctor`):

The original diffusers code for LTX-2.0 passes all block arguments as keywords:

```python
# Original (diffusers) — ALL keyword args:
hidden_states, audio_hidden_states = block(
    hidden_states=hidden_states,
    audio_hidden_states=audio_hidden_states,
    encoder_hidden_states=encoder_hidden_states,
    audio_encoder_hidden_states=audio_encoder_hidden_states,
    temb=temb,
    temb_audio=temb_audio,
    ...
)
```

The patched version converts the first four positional parameters to positional form, keeping the rest as keyword:

```python
# Patched — positional args match the block's forward(hidden_states, audio_hidden_states, ...):
hidden_states, audio_hidden_states = block(
    hidden_states,
    audio_hidden_states,
    encoder_hidden_states,
    audio_encoder_hidden_states,
    temb=temb,
    temb_audio=temb_audio,
    ...
)
```

**How to detect this pitfall**: Read the block's `forward()` signature in the diffusers source. Count how many parameters are positional (before any `*` or `*args`). Then check how `transformer.forward()` invokes the block — if it passes any of those positional params as keyword args, you need a v1 lowering Normalize Pass.

#### Pitfall B: For-loop body has extra operations

**Problem**: The `for block in self.blocks:` loop in `transformer.forward()` contains operations *other than* the block call itself — such as `temb` reassignment, conditional checks, or tensor reshaping. After `CacheAdapter.apply()` replaces `self.blocks` with `UnifiedBlocks`, the caching wrapper **takes over the iteration** and only executes the block call; all extra operations inside the original loop body are **silently skipped**.

**Symptom**: Cache-enabled output is corrupted (low PSNR/SSIM, visual artifacts) because modulation parameters or intermediate tensors are stale or missing.

**Solution**: Register a `NormalizationPass` (legacy v1 lowering wrapper if needed) that moves the extra operations **outside** (before or after) the for-loop, so the loop body contains only the block call for v1; cache v2 keeps the stock loop and needs no such pass.

**Canonical example — `ErnieImageCacheNormalizer`** (`src/cache_dit/normalization/passes/ernie_image.py`; legacy wrapper `ErnieImagePatchFunctor`):

The original diffusers code reconstructs `temb` inside the loop body:

```python
# Original (diffusers) — temb reassigned INSIDE the for-loop:
for layer in self.layers:
    temb = [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
    x = layer(x, rotary_pos_emb, temb, attention_mask=attention_mask)
```

After `CacheAdapter.apply()` replaces `self.layers` with `UnifiedBlocks`, the `temb = [...]` line is never executed — each block receives a stale or undefined `temb`. The patched version moves `temb` construction **before** the loop:

```python
# Patched — temb constructed ONCE before the loop:
temb = [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
for layer in self.layers:
    x = layer(x, rotary_pos_emb, temb, attention_mask=attention_mask)
```

**How to detect this pitfall**: Inspect the for-loop body in `transformer.forward()`. If *any* line between `for ... in self.XXX:` and the actual block call does something other than a trivial `if torch.is_grad_enabled()` guard, you likely need a v1 lowering Normalize Pass.

#### Beyond the two canonical pitfalls

Pitfalls A and B are the two simplest cases (fix at the call site, or hoist one line out of the loop). Real models often need heavier normalization passes. Browse `src/cache_dit/normalization/passes/` (18 model passes; legacy v1 wrappers in `src/cache_dit/caching/v1/lowering/`) before writing your own — recurring patterns include:

- **Per-block `forward()` replacement + block-id injection** — when the loop body has *per-block* extra operations that cannot simply be hoisted (they depend on the block index). The pass patches `transformer.forward()` **and** each block's `forward()`, and injects a `_block_id` / `_layer_id` onto every block so the patched block can look up per-block data (skip-connection lists, per-block encoder states, control hints). Examples: `HiDreamCacheNormalizer`, `HunyuanDiTCacheNormalizer`, `WanVACECacheNormalizer`, `ChromaCacheNormalizer`, `GlmImageCacheNormalizer`, `BriaFiboCacheNormalizer`.
- **Block signature modification** — rewriting a block's `forward()` signature so the caching wrapper can bind it (e.g. `FluxCacheNormalizer` adds an `encoder_hidden_states` parameter to `FluxSingleTransformerBlock` in older diffusers).
- **Block-list merge / dummy blocks** — structurally merging two `ModuleList`s into one for unified caching (e.g. `FluxCacheNormalizer` merging `transformer_blocks` + `single_transformer_blocks` when `dummy_blocks_names` is set).

The rules below (identical signature, identical output when cache is disabled, minimal changes) apply to all of these.

#### Implementing a Normalize Pass (v1 lowering template)

```python
# In src/cache_dit/normalization/passes/my_model.py

from ._legacy import LegacyCacheNormalizer


class MyModelCacheNormalizer(LegacyCacheNormalizer):

  def _apply(self, transformer, **kwargs):
    # Always check the transformer type if importing from diffusers:
    # from diffusers.models.transformers.transformer_xxx import MyTransformer
    # assert isinstance(transformer, MyTransformer)

    # Replace transformer.forward with the patched version:
    transformer.forward = _patched_forward.__get__(transformer)
    transformer._is_patched = True
    return transformer


def _patched_forward(self, hidden_states, ...):
  """Patched forward — same logic as original, with structural fixes applied."""
  ...  # Copy the original forward body and apply fixes at the affected sites.
```

`LegacyCacheNormalizer` is a `NormalizationPass` whose `apply()` stores the normalized pass marker and
whose `legacy_apply()` is the v1 lowering hook; the legacy v1 wrapper classes under
`caching/v1/lowering` forward to it. For an opt-in normalized-v2 surface, provide a full
`NormalizationPass` plus a `NormalizationRecipe` and `NormalizedModelContract`; ordinary cache v2
keeps the stock loop and usually needs no pass at all.

**Key rules for Normalize Passes:**

- The patched `forward()` **must** keep the exact same signature (parameter names, types, defaults) as the original — the pipeline calls it with the same arguments.
- The patched `forward()` **must** produce identical output to the original when caching is disabled — verify with PSNR/SSIM before enabling the cache.
- Only fix the structural issue; do not refactor, optimize, or "improve" unrelated code in the patched forward.
- Import the transformer class **lazily** (inside `_apply()`) if the model's diffusers version may not be installed everywhere.


## 1.8 Modular pipelines (FLUX.3)

A diffusers `ModularPipeline` is not a `DiffusionPipeline` nor a `torch.nn.Module`, and its denoise
step builds the transformer kwargs by introspecting `transformer.forward`. Two consequences:

1. The core pipeline guards (`CachedAdapter.apply`, `BlockAdapterRegister.get_adapter`,
   `summary`) accept modular pipelines through `cache_dit.utils.is_pipeline()`; a new modular model
   does not need to re-add them.
2. Cache-dit's `forward` patch must keep the original `__signature__`, otherwise the modular step
   drops required kwargs (`img_ids`, `txt_ids`, ...) and the first denoise step raises `TypeError`.

For a transformer with several block stacks (per-mode + joint), cache the **joint** stack that
carries the whole sequence, and keep the per-mode stacks recomputed. A nested list such as
`mode_blocks["image"]` cannot be passed as `blocks_name` (the wrapper is installed with
`patch.object(self, name, ...)`), so caching it needs a legacy v1 lowering Normalize Pass that aliases the list and
rewrites the loop.

Full template, FLUX.3 numbers and the CP/TP analysis: [`./modular_pipeline.md`](./modular_pipeline.md).

## More references 

We recommend reading the following files for additional context:

- cache related source code: `src/cache_dit/caching/`
- modular pipeline integration: `./modular_pipeline.md`
