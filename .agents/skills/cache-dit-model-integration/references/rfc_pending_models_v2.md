# RFC: Pending Model Support — v2 Index

**This is the primary entry point for RFC model-support tracking and pending-model selection.**
The previous [`rfc_pending_models.md`](./rfc_pending_models.md) is kept as a **historical reference only** (it is large and carries the detailed per-model notes, old R.5 records and dated analysis); do not add new pending models or status changes there.

Return to [`../SKILL.md`](../SKILL.md) for the integration workflow; see [`./model_download.md`](./model_download.md) for fetching the model weights (ModelScope first, HF fallback).

- Last refreshed: **2026-12-21** (diffusers HEAD `5655ab656`, `0.44.0.dev0`; latest release tag `v0.43.0`; cache-dit `594a9f81`).
- Scope: models not yet supported by cache-dit, covering both (a) newly added diffusers pipelines/transformers and (b) community-hot models without a diffusers implementation. "Supported" means a registered `BlockAdapterRegister` prefix resolves the model's pipeline/transformer class and the repo has the expected CLI/docs/matrix coverage.
- Refresh method: `git log <last-tag>..HEAD --diff-filter=A -- src/diffusers/pipelines src/diffusers/modular_pipelines src/diffusers/models/transformers`, cross-checked against `BlockAdapterRegister.register(...)` prefixes, `_relaxed_assert` strict class checks, `src/cache_dit/cli/models/`, and `docs/README.md`. Re-check the dispatch pitfalls in v1 `§R.9` before adding any prefix that shares a family name. Local diffusers tags can lag upstream; fetch missing tags first (e.g. `git ls-remote --tags https://github.com/huggingface/diffusers.git` / `git fetch`, see v1 §R.8) so the `<last-tag>..HEAD` window is complete.
- Status legend: ⬜ pending · 🔄 in progress · ✅ done (move to §3 Closed) · ⚠️ structurally excluded / out of scope · 🧪 family-reuse, unverified.

## 1. Newly found unsupported models (2026-12-21 scan)

| # | Model | Difficulty | Source / date | Task | Pipeline / Transformer classes | HF | Status |
|---:|---|---|---|---|---|---|---|
| V2-1 | **P-Image-OSS** (rename of P-H3-Image) | ★☆☆☆☆ | diffusers post-v0.43.0 `2e09bbcf1` (#15362, 2026-11-23); originally #15171 (2026-11-03) | t2i / image-conditioned edit; modular-only; 8-step guidance-distilled, prompt-upsampler stage | `PImageOSSModularPipeline` / `PImageOSSBlocks`; `AutoencoderKLPImageOSS`; transformer stays `MiniMaxH3Transformer3DModel` | [PrunaAI/P-Image-OSS](https://huggingface.co/PrunaAI/P-Image-OSS) | ⬜ P0 |
| V2-2 | **Ideogram 4.6 dev** | ★★☆☆☆ | diffusers post-v0.43.0 `7db8167be` (#15555, 2026-12-09) | t2i + reference-image edit; 12-step default, guidance 1.0 default (optional second pass) | `Ideogram46Pipeline` / `Ideogram46ModularPipeline` / `Ideogram46AutoBlocks`; `Ideogram46Transformer2DModel` (`layers`, 34 blocks, `_repeated_blocks = ["Ideogram46TransformerBlock"]`) | [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | ⬜ P1 |
| V2-3 | **PAN 2** | ★★★☆☆ | diffusers v0.43.0 `a17ab726a` (#15202, 2026-11-10) | t2v / i2v world model (29B dual-stream); modular-only | `PAN2ModularPipeline` / `PAN2Blocks`; `PAN2Transformer3DModel` (`transformer_blocks` 44 blocks + `context_refiner` 4 blocks) | [IFM/PAN2](https://huggingface.co/IFM/PAN2) | ⬜ P2 |
| V2-4 | **Kandinsky S2V 1.0** | ★★★★☆ | diffusers v0.43.0 `9904951ec` (#15164, 2026-11-03) | speech-to-video avatar; Lite 2B / Pro 21B + 16-step distilled variants; modular-only | `KandinskyS2VModularPipeline` / `KandinskyS2VDistilledModularPipeline` / `KandinskyS2VAutoBlocks` / `KandinskyS2VDistilledAutoBlocks`; `KandinskyS2VTransformer3DModel` (2 text + 2 audio + 32 visual blocks) | [Lite](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers), [Pro](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers), [Lite-distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers), [Pro-distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers) | ⬜ P2 (Cache-only first) |

### V2-1. P-Image-OSS — rename regression (P0)

- Upstream renamed every canonical class while keeping the same `MiniMaxH3Transformer3DModel` backbone: `PImageOSSModularPipeline` / `PImageOSSBlocks` / `AutoencoderKLPImageOSS` / `PImageOSSTextConnector`. Old names `PH3ImageModularPipeline` / `PH3ImageBlocks` / `AutoencoderKLPH3Image` are deprecated alias subclasses and will be removed in diffusers 0.45.0.
- cache-dit only registers `"PH3Image"` (`model_adapters/minimax_h3.py:48`), and its CLI (`cli/models/ph3_image.py`) still imports `PH3ImageModularPipeline` with default repo `PrunaAI/P-H3-Image`. The VAE-P planner (`distributed/autoencoders/autoencoder_kl_p_h3_image.py:37`) matches only the exact old class name `AutoencoderKLPH3Image`.
- Effect: `enable_cache(PImageOSSModularPipeline(...))` finds no prefix and raises `ValueError ... is not officially supported`; the deprecated alias name still resolves but is not a stable target.
- Work: register `"PImageOSS"` reusing `minimax_h3_adapter` (keep `"PH3Image"` fallback); register/reuse the tile-parallel VAE-P planner for `AutoencoderKLPImageOSS` and avoid relying on the removed alias import; switch CLI default to new pipeline class/repo (keep old alias fallback); rename docs row to P-Image-OSS. No new block-contract work.

### V2-2. Ideogram 4.6 dev

- Structurally a close sibling of Ideogram 4: single `layers` stack, `Pattern_3` block contract `(hidden_states, attention_mask, image_rotary_emb, adaln_input) -> hidden_states`, same block attribute style (`attention.num_heads`, `to_q/k/v`, `to_out.0`, `feed_forward.w1/w2/w3`). `_repeated_blocks` is already declared upstream.
- Today: the pipeline class matches the existing `"Ideogram4"` prefix, but `ideogram4_adapter` calls `_relaxed_assert(pipe.transformer, Ideogram4Transformer2DModel)`; because `Ideogram46Transformer2DModel` is from `diffusers`, this fails loud with `AssertionError` (no silent wrong cache).
- Deltas to verify: new VAE-encoded `reference_images` path (`reference_hidden_states` packed into `[text | reference latents | image]`), `segment_ids`-derived block-diagonal `attention_mask`, and no sibling `unconditional_transformer` — default `guidance_scale=1.0` is a single transformer pass per step, while `guidance_scale > 1.0` runs the same transformer twice per step (cond + neg); handle/validate `has_separate_cfg` for that optional mode instead of blindly copying Ideogram 4's `False`.
- Work: register `"Ideogram46"` before `"Ideogram4"` (or allow the new class in the adapter); add CP/TP planner registrations for `Ideogram46Transformer2DModel` modeled on `distributed/transformers/ideogram4.py` (verify each shard/attr against the new block); reuse existing Qwen3-VL TE-P and `AutoencoderKLFlux2` VAE-P; add CLI + tests + docs row. Check `_skip_layerwise_casting_patterns` additions under quantization/compile.

### V2-3. PAN 2

- Modular-only; no registered prefix matches `PAN2ModularPipeline` / `PAN2Transformer3DModel` → `enable_cache` raises `ValueError ... is not officially supported`.
- Cache target is `transformer_blocks` (44 `PAN2TransformerBlock`, **Pattern_0** dual-stream: `(hidden_states, encoder_hidden_states, temb, rotary_emb) -> (hidden_states, encoder_hidden_states)`). `context_refiner` (4 `PAN2TokenRefinerBlock` on text only) runs once per forward and should stay outside the cached stack; `_repeated_blocks` includes both block classes so normalization/quantization scope must be explicit.
- CFG: `ClassifierFreeGuidance(guidance_scale=2.5)` runs cond/uncond twice per step (`has_separate_cfg=True`). `PAN2Transformer3DModel` inherits diffusers `CacheMixin` and the modular denoise step calls `transformer.cache_context(...)`; audit/guard coexistence before installing cache-dit hooks.
- Parallelism: upstream already ships a `_cp_plan` (split `encoder_hidden_states`, split `rope` outputs, split `transformer_blocks.0` hidden states, gather at `proj_out`; use `ulysses_anything`/`ring_anything` since text/video token counts usually are not divisible). `_keep_in_fp32_modules = ["time_embedder", "scale_shift_table_context", "linear"]` — respect under quantization. 29B model needs offload/quantization planning; guardrail step needs the `pan2-guardrail` package.
- Work: full adapter + modular CLI for t2v/i2v + CP/TP planners + cache/CFG tests; acceptance is video frame PSNR/SSIM + visual.

### V2-4. Kandinsky S2V 1.0

- Modular-only; no registered prefix matches `KandinskyS2V*` (does not collide with `Kandinsky5`/`Kandinsky6`) → `enable_cache` raises `ValueError ... is not officially supported`.
- `KandinskyS2VTransformer3DModel` has three independent `ModuleList`s: `text_transformer_blocks` (2), `audio_transformer_blocks` (2), `visual_transformer_blocks` (32, main denoise stack). Cache scope should be `visual_transformer_blocks` only; text/audio run once per forward and are cheap. `_repeated_blocks` lists all three block classes, so quantization/compile discovery needs an explicit scope.
- `KandinskyS2VTransformerDecoderBlock.forward` takes 9 inputs (`visual_embed, text_embed, audio_embed, time_embed, rope, time_embed_idx, num_visual_tokens, audio_index, audio_mask`): per-token `time_embed_idx` selects clean `t=0` modulation for memory/ref rows vs real `t` for noisy visual tokens; layers in `audio_inject_layers` add an audio cross-attention with frame-local block-diagonal `kv_index`/`kv_mask`. Not a plain Pattern_0/2/3 block — needs a dedicated adapter and careful CP design.
- Chunking: 5 s chunks (125 frames @ 25 fps) with FramePack memory rolled from the previous chunk; validate cache step accounting/reset at chunk boundaries and whether clean memory/ref rows can be skipped safely.
- CFG: base checkpoints run 50 steps with `ClassifierFreeGuidance(guidance_scale=3.0)` (cond/uncond two forwards; uncond also silences speech), distilled checkpoints run 16 steps with `PiflowScheduler` and no guider (single forward). Derive `has_separate_cfg` from the modular guider/workflow, not a constant.
- Other components: TE is `Qwen2_5OmniThinkerForConditionalGeneration` (Qwen2.5-Omni-7B; needs a new TE-P planner — existing `qwen2_5.py` only covers `Qwen2_5_VL*`; also check the companion `CLIPTextModel`). VAE is `AutoencoderKLHunyuanVideo` (existing VAE-P planner can be reused). Inherits diffusers `CacheMixin` and uses `cache_context`; audit coexistence. No `_cp_plan` upstream yet. Pro + encoders do not fit 80 GB without offload.
- Work: Cache-only adapter + CLI + CPU tests first; CP/TP/TE-P follow-ups. Acceptance is frame PSNR/SSIM + visual mouth/identity sync (audio is input, not generated).

## 2. Carried forward from v1 (still pending as of 2026-12-21)

Detailed notes/caveats stay in the historical v1 file at the referenced sections.

### 2.1 Diffusers / modular coverage gaps

| Model | Scope | Transformer / Pipeline class | v1 reference | Status |
|---|---|---|---|---|
| Kandinsky 6 VSR | VSR stage pending (TI2VA trunk supported); `kandinsky6_adapter` rejects the SR transformer; distilled2steps checkpoint → low cache value | `Kandinsky6SRTransformer3DModel` | v1 R.6.1 / R.2 #11 | ⬜ |
| LingBot-Video MoE 30B-A3B | Dense 1.3B supported; MoE variant raises in vendored transformer (expert kernels dropped) | `LingBotVideoTransformer3DModel` (MoE) | v1 R.6.2 #7 / R.7 #20 | ⬜ |
| MiniMax Music 3 | Music generation; modular; AR LM/RVQ decoding outside the 2.4B flow DiT | `MiniMaxMusic3Transformer1DModel` | v1 R.2 #12 / R.3.12 / R.7 #8 | ⬜ |
| ACE-Step 1.5 | Text-to-music; mixed blocks and diffusers-native cache mixin | `AceStepTransformer1DModel` | v1 R.2 #15 / R.3.15 / R.7 #18 | ⬜ |
| RFD4-Proteina | Protein sequence → structure; domain-specific acceptance metrics | `RFD4ProteinaTransformer` | v1 R.2 #16 / R.3.16 / R.7 #23 | ⬜ |

### 2.2 Community-hot models without a diffusers implementation (v1 R.6.2)

| v1 row | Model | Transformer / main class | Status |
|---:|---|---|---|
| #4 | MammothModa2-Preview | `Transformer2DModel` (Lumina-style `layers`; Q-Former refiners outside loop; sequential CFG) | ⬜ |
| #8 | SeedVR2-3B | `SeedVR2NaDiT` (multi-scale NaDiT; one-pass few-step restoration) | ⬜ |
| #11 | BAGEL-7B-MoT | `Qwen2MoTForCausalLM` (cross-step K/V `NaiveCache`; needs custom `CachedAdapter`) | ⬜ |
| #12 | Lance | `LanceBagel` (BAGEL subclass; vision tower/RoPE differ) | ⬜ |
| #13 | SenseNova-U1 / U1.5 (incl. A3B-MoE) | `SenseNovaU1ForCausalLM` (paged KV across steps; custom `CachedAdapter`; cache denoise-side stack only) | ⬜ |
| #14 | HunyuanImage3.0 | `HunyuanImage3ForCausalMM` (v1 R.6.2 #14 wrote `HunyuanImage3Model`; correct class name is `HunyuanImage3ForCausalMM`; `layers` / Pattern_4; `ImageKVCacheManager`; prefix collides with `HunyuanImage` — guard against unguarded mis-dispatch) | ⬜ |
| #15 | ABot-World-0.5B | `ABotWorldCausalTransformer3DModel` (causal chunks + per-chunk KV) | ⬜ |
| #16 | LingBot-World v1 fast / 2.0 causal-fast | `CausalLingBotWorldTransformer3DModel` (causal chunks + streaming accounting) | ⬜ |
| #19 | Hunyuan3D 2 | `Hunyuan3D2DiT` (mesh/SLat output; needs geometry metric first) | ⬜ |
| #21 | Matrix-Game 2.0 / 3.0 | `MatrixGame2WanModel` / `CausalMatrixGame2WanModel` / `MatrixGame3WanModel` (3-step distilled; causal KV in 2.0) | ⬜ |
| #22 | Prism | video `WanModel` + audio `WanAudioModel` + `MOVABridge` (two-tower; block-sparse attention) | ⬜ |
| #23 | GEN3C | `Gen3CTransformer3DModel` (35-step non-distilled video reconstruction; FastVideo) | ⬜ |
| #24 | HY-WorldPlay | `HYWorldTransformer3DModel` (subclasses `HunyuanVideo15Transformer3DModel`; needs isinstance-based adapter branch) | ⬜ |
| #25 | Magi-Human | `MagiHumanDiT` (`block.layers`; frame-windowed local attention; likely PatchFunctor) | ⬜ |
| #26 | Cosmos-Predict2.5 | `Cosmos25Transformer3DModel` (FastVideo-local; distilled + DFD schedulers) | ⬜ |

### 2.3 Family-reuse, unverified (v1 R.6.4)

| Variant | Reference adapter | Unverified point | Status |
|---|---|---|---|
| Cosmos3 sim / multiview / dreams (`Cosmos3NanoSimBimanual`, `Cosmos3NanoSimTransfer`, `Cosmos3NanoSimAuto`, `Cosmos3Multiview`, `CosmosDreams`) | `Cosmos3` branch (`layers` + `Cosmos3OmniPatchFunctor`) | per-step lidar/rig/action conditioning stream accounting | 🧪 |
| VDN-H3 | `MiniMaxH3` (`blocks` / Pattern_3) | frame-alpha / gate modules around attention; block I/O and `has_separate_cfg=False` | 🧪 |
| WanCausalDMD | `Wan` | cross-chunk KV and few-step behavior | 🧪 |

### 2.4 Excluded / out of scope

- **NextStep-1.1** (AR LM + flow head, one step per token block; see v1 E1 and R.6.2 #20).
- **LLaDA-Image / -Turbo**, **LLaDA2**, **DiffusionGemma** (discrete token remasking, not continuous flow matching).
- **Stable-Diffusion-XL**, **DreamLite** (UNet backbones, not DiT).
- **DreamZero-DROID** (robot action-policy world model, not an image/video generation target).

## 3. Closed / resolved since v1 (do not re-add)

| Model | Evidence in current tree | Notes |
|---|---|---|
| Pika-H3-Flex | `PikaH3Flex` adapter (`model_adapters/minimax_h3.py`), CLI `pika_h3_flex*`, docs rows | v1 R.6.2 #28 still shows ⬜ (stale); R.7 #30 still lists it in the queue; 6-step re-noised sampler gives ~0 cache hits, value is CP/TP/offload/quantization |
| HY-Nomas | owned `Nomas` adapter, vendored `models/pipelines/hy_nomas`, CLI `hy_nomas`, docs row | v1 R.6.2 #18 still shows ⬜ (stale) |
| MOVA 360p | owned `MOVA` adapter, vendored `models/pipelines/mova`, CLI `mova_360p`, docs rows (T2VA/I2VA) | v1 R.6.2 #27 "MOVA 360p / 720p" is closed by the MOVA integration; no separate 720p checkpoint/registration is present (the official 720×1280 recipe runs through the same integration) |
| MiniMax-H3-Image | `MiniMaxH3Image` adapter, CLI `minimax_h3_image*`, docs rows | done 2026-11-12; v1 R.5 entry |
| P-H3-Image (old name) | old `PH3Image` alias supported; canonical P-Image-OSS tracking moved to V2-1 | naming regression is tracked in §1 |

## 4. How to update this file

1. Add new unsupported models under §1 (recent scan discoveries) or §2 (carried-over backlog); include diffusers commit/PR/version or source stack, task, exact pipeline/transformer class, HF link, difficulty, and status. Include a one-line integration note (block pattern/stack, CFG semantics, prefix-collision or `CacheMixin` caveat, required planners).
2. When starting work: set the row to 🔄 with the lane/branch or PR. When finished: verify with the standard workflow (`Cache → CP/TP → TE-P/VAE-P → CLI → tests → docs/README.md + supported matrix`), then move the row to §3 with the PR/commit and a one-line result, and delete it from the pending sections.
3. Before registering a new prefix: read v1 `§R.9` for prefix mis-dispatch and registration ordering rules (`WanAnimate2` before `Wan`, `StableAudio3` before `StableAudio`, `HiDreamO1Image` before `HiDream`, `SanaWM` before `Sana`, etc.); an innocent family prefix can capture an existing adapter.
4. Detailed historical notes for carried-over rows remain in [`rfc_pending_models.md`](./rfc_pending_models.md) (frozen reference; do not edit for new work).
