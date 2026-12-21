---
name: cache-dit-model-integration
description: "High-level guide for integrating a new DiT model into cache-dit: Cache (BlockAdapter/ForwardPattern), Context Parallelism, Tensor Parallelism, Text Encoder Parallelism (TE-P), VAE Parallelism (VAE-P), generate CLI, installation, testing workflow, and detailed references. Use when adding support for a new diffusion transformer model in cache-dit; audio-only (TTS / text-to-audio) models have their own modality notes in references/audio.md (latent layout, CP obstacles, wav CLI path, SI-SDR / mel metrics and their noise floor). Also use when benchmarking or acceptance-testing an already-supported model: full speed + PSNR/SSIM matrix (1-2 GPUs by default, 4/8-GPU hybrid CP+TP on request), see references/perf_matrix.md. Also use for diffusion precision/quality and determinism/reproducibility (/model-precision-analysis skill optional; see references/precision-analysys.md). 触发词：全量测试矩阵、验收测试、性能与精度对比、加速比、1/2/4/8 卡验收、量化精度损失、语音模型、TTS、音频扩散、text-to-audio、SI-SDR、mel PSNR、精度分析、PSNR/SSIM 误判、可复现性、确定性、确定性锁."
user-invocable: true
---

## ROUTE FIRST — what is the user actually asking for?

Pick one route before reading anything else; the implementation chapters below (GATE CHECK onward) apply to route 2 (new-model integration), while the other routes are dispatch/reference-only.

1. **Benchmarking / acceptance of an ALREADY-supported model** — the model runs (`cdit.generate`
   has an example, cache/CP/TP already work) and the user wants speed + PSNR/SSIM numbers:
   "跑一遍全量测试矩阵", "4 卡验收", "量化掉多少精度", "和 bf16 比加速比"
   → read **`./references/perf_matrix.md`**. It owns the row list, command templates, the layout
   mapping / preflight, and Tier A (1/2 GPUs, default) vs the on-request Tier B (4 GPUs) / Tier C
   (8 GPUs) extensions (hybrid CP+TP included). **Do NOT open Tier B/C unless the user explicitly
   asks to extend to 4/8 cards.**
   The GATE CHECK, the Hard rules and the §0.6 checklist below do not apply to this route.
   量化类型与配置语义（fp8/int8/int4/nvfp4、svdq PTQ vs DQ、precision plan、regional、
   `per_tensor_fallback`、observer）以 `cache-dit-quantization` 为准；本 route 只负责跑矩阵、
   出加速比与 PSNR/SSIM，不负责解释量化后端行为。
2. **Integrating a NEW model** — no `BlockAdapter`, no CLI model adapter, new pipeline/transformer code
   → continue with the GATE CHECK and §0 below.
3. **Second-pass optimization of a model that is ALREADY in diffusers** — the model runs, cache/CP/TP
   work, and the task is "wrap it as `_<Model>Pipeline` and add fused ops / kernels without vendoring"
   (e.g. `_QwenImage21`) → read **`./references/custom_models.md` §15** (and §1.3 for the entry-point
   decision). It owns the subclass-in-place runbook: `from_pretrained` class swap, the `_NAME` registry
   checklist, seam selection (why a module-level QKV helper beats a processor subclass when CP replaces
   `__call__`), the fast-math numerical contract, the "fold per-sample constants first" rule, the
   compile traps, and the validation protocol. The GATE CHECK below does **not** apply — no new model is
   being integrated.
4. **A measured speedup looks wrong, or choosing which optimizations can pay off before
   benchmarking** → read `./references/perf_analysis.md` (FLOPs budget: attention vs GEMM share).
5. **The model is audio-only** (TTS / text-to-audio: it returns a waveform, not frames) → read
   `./references/audio.md` **before** the Cache chapter. It covers the latent layout and duration
   semantics, the CP obstacles specific to audio (dataclass return, per-rank RoPE, replicated text,
   duration mask), the wav output path in the CLI, and the audio metrics + their noise floor — the
   image PSNR/SSIM gates below do **not** transfer. The rest of this file (GATE CHECK, phases) still
   applies for audio-only integration; reference-only routes 1/3/4/6 skip them.
6. **Analyzing precision / reproducibility / deterministic computation** — diffusion quality acceptance after
   optimization (quantization/compile/cache/parallel/porting/distillation), PSNR/SSIM vs visual defect
   disputes, cross-process/cross-instance output drift, or deterministic lock selection → read
   **`./references/precision-analysys.md`**. **If the local `/model-precision-analysis` skill exists, it
   may be loaded for precision analysis, but its analysis must follow this reference** (it integrates that
   skill's content, focusing on diffusion precision analysis and deterministic computation).

## Related skills（跨 skill 路由）

模型接完只是第一步；下面这些场景不要在本文里找答案。cache-dit 仓库内现有 13 个 skill（均位于 `.agents/skills/<skill-name>/SKILL.md`）：

| Skill | 职责 / 触发场景 |
|---|---|
| `cache-dit-model-integration`（本 skill） | 新 DiT 模型接入（Cache/CP/TP/TE-P/VAE-P/CLI/测试全流程）、已支持模型的性能与精度验收矩阵、待支持模型 RFC 索引（`references/rfc_pending_models_v2.md`） |
| `cache-dit-quantization` | 量化配置与后端语义：`--quantize-config quant_type=` 选择、precision plan / regional / `per_tensor_fallback`、SVDQ PTQ vs DQ、observer 定位掉精度层、量化精度归因、`cache-dit-convert` 量化管线转换/加载 |
| `cache-dit-custom-kernel` | 新增/修改/构建/验证 CUDA 与 CuTe 自定义算子：SVDQ INT4/NVFP4 producer、fused LoRA/GEMM、SmoothQuant 与 low-rank residual；CUDA→pybind→Python→`torch.library` 接入链，nunchaku/deepcompressor 移植；迁移方法论见 `cache-dit-custom-kernel/references/operator-migration.md` |
| `cache-dit-attention` | attention backend 接入/修复/审查：`_AttnBackend`/registry、NHD dispatch、`--attn-config type=`、CP attention、diffusers bridge、compile-safe wrapper、静默回退 SDPA 排查 |
| `cache-dit-distributed` | distributed 模块：`--parallel-config`/`ParallelismConfig`、CP plan DSL 与 split/gather hooks、Ring/Ulysses/USP/UAA/head chunk、TP/TE-P/VAE-P planner 与 3D mesh、CP×cache 交互 |
| `cache-dit-cache-integration` | cache 算法论文评估/选型与 extension seam（DBCache / CalibratorBase / steps mask）；caching 模块鲁棒性、生命周期、config/reset、归一化 pass 与静默失效维护 |
| `cache-dit-generate-cli` | `cache_dit.generate` / `cache-dit-generate`、`cache_dit.serve` / `cache-dit-serve`、`cache-dit-convert` 的 CLI 用法、模型示例、cache/量化/并行/offload/compile 参数组合、NPU 与转换产物 |
| `cache-dit-profiler` | `torch.profiler` / Nsight Systems 采集、`ProfilerContext`、trace 常见坑与 SM120 TP-Overlap / PDL trace 离线修复 |
| `cache-dit-comfyui` | ComfyUI 集成：custom_nodes 安装/链接、Cache-DiT Model/Sample 节点与工作流、Ray/量化/FFPA/H3 问题排查 |
| `cache-dit-ci-workflows` | GitHub Actions CI 全景：workflow 触发/职责/耗时、本地 CPU-only 复刻、新增/修改 CI、fork PR / pending / pytest 版本等排查 |
| `cache-dit-downstream-compat` | 下游兼容性与发布影响面：vllm-omni / sglang-diffusion / xDiT / TensorRT-LLM，升级后的 `ImportError` / 接口断裂 / 静默精度漂移与注册表派发 |
| `cache-dit-code-review` | PR 端到端审查：独立 review 环境与验证、风险分级、默认路径防回归、英文 GitHub review/verdict 发布、review bot 接入 |
| `cache-dit-build-release` | 版本发布全流程：PyPI 纯 Python wheel、+cu13 CUDA extension wheel、gh-pages PEP 503 索引、GitHub Release 资产与发布后安装验收 |

仓库外相关 skill（按需加载）：

| 触发场景 | 去读 |
|---|---|
| CUDA/PTX 细节、CUTLASS/CuTe C++ 模板、CuTe DSL Python、NCU 驱动的 kernel 优化 | `cuda-cpp-kernel` / `cutlass-cpp-kernel` / `cute-dsl-kernel` / `cuda-auto-tune` |
| 模型精度分析 / 质量验收 / 可复现性与跨进程确定性（本地存在 `/model-precision-analysis` skill 时） | `model-precision-analysis`（可加载），但精度分析口径、流程与判定按本 skill 的 [`./references/precision-analysys.md`](./references/precision-analysys.md) 执行 |

### 本地精度分析 skill（可选，强调）

**如果本地存在 `/model-precision-analysis` skill**（例如 `<workspace>/.agents/skills/model-precision-analysis/`），在做精度分析、diffusion 质量验收或跨进程确定性排查时**可以加载这个 skill**。加载后**按照 cache-dit-model-integration 中的精度分析来**：口径与流程以 [`./references/precision-analysys.md`](./references/precision-analysys.md) 为准（该文件已整合 `model-precision-analysis` 的内容，重点是 **diffusion 精度分析**与**确定性计算**；其 `scripts/diff_regions.py` 也可在本地存在该 skill 时直接复用）。

边界：本 skill 管"模型怎么接、怎么验收"；量化、算子、attention backend、并行、cache 算法、CLI、profiling、ComfyUI、CI、发布、下游兼容与 PR review 各归上表对应 skill；精度分析与确定性计算按 [`./references/precision-analysys.md`](./references/precision-analysys.md)。

## GATE CHECK

> Scope: route 2 (integrating a new model) and route 5 (audio-only integration) only. Reference/optimization-only
> routes 1 (benchmarking → `./references/perf_matrix.md`), 3 (second-pass optimization → `./references/custom_models.md` §15),
> 4 (`./references/perf_analysis.md`), and 6 (`./references/precision-analysys.md`) skip it — none needs transformer source
> paths or an integration plan.

Before writing any code, confirm the following:

```
STOP — Has the user provided BOTH of the following?
  1. A local model path (e.g., /workspace/dev/vipdev/hf_models/Krea-2-Turbo)
     (if the weights are not downloaded yet, see `./references/model_download.md`)
  2. The model's pipeline/transformer code info:
     - Pipeline class name (e.g., Krea2Pipeline, or third-party like BooguImagePipeline)
     - Transformer class name (e.g., Krea2Transformer2DModel)
     - File paths to the pipeline and transformer source code (diffusers or third-party)
  NO  → **MUST ask the user to specify these before proceeding.**
         Do NOT guess, search blindly, or assume defaults.
  YES → Continue.

STOP — Does this task either
       (a) add a model that is NOT in the diffusers library (ships its own `pipeline_<model>.py` /
           transformer code, `model_index.json` points at an unimportable module, or the code lives
           only in a third-party package / `trust_remote_code`), or
       (b) move a diffusers model's source code INTO cache-dit so we own the model instead of
           patching diffusers (the path for custom-kernel / deep-optimization work)?
  YES → **Read `./references/custom_models.md` FIRST, before the Cache chapter.**
        (a) Decide the ownership model (vendor into `src/cache_dit/models/pipelines/` vs. depend on
            the third-party package), then keep every dispatch contract it lists.
        (b) Follow the migration runbook in that file (§3): audit the diffusers-detection flips
            (`check_forward_pattern`, `_relaxed_assert`, leftover v1 lowering pass silently skipped),
            keep class / attribute / state-dict names, fold the patches into the owned code and
            delete them.
        Both: vendored `DiffusionPipeline` / `ModelMixin`, diffusers VAE and transformers text
        encoder, top-level block `ModuleList`, one block call per loop iteration, `hidden_states`
        first, `_repeated_blocks`, and skip/step-varying state moved INTO the block.
        Then continue with the phases below.
  NO  → Continue.

STOP — Have you identified the new model's transformer architecture?
  NO  → Read the model's source code (diffusers, or the vendored / third-party copy). Identify:
         - The ModuleList name(s) containing transformer blocks (e.g., transformer_blocks)
         - The block forward() signature (inputs and outputs)
  YES → Proceed to Cache (`./references/cache.md`) and CLI (`./references/cli.md`) in parallel.

STOP — Is the model only available as a diffusers ModularPipeline (e.g. FLUX.3)?
  (pipe is NOT a DiffusionPipeline / nn.Module; its steps live in ModularPipelineBlocks)
  YES → Read `./references/modular_pipeline.md` FIRST (core plumbing, which block list to cache,
         CLI template, CP/TP status), then continue with the phases below.

STOP — Is the model audio-only (TTS / text-to-audio: the pipeline returns a waveform, no frames)?
  YES → Read `./references/audio.md` BEFORE the Cache chapter. It owns the request shape
         (`duration` -> latent frames, per-call seq len), the CP obstacles (dataclass return,
         per-rank RoPE table, replicated text cross-attn, all-True duration mask), the T2A wav
         path in the CLI, and the audio metrics with their noise floor. The image PSNR/SSIM
         thresholds elsewhere in this skill do NOT apply to a chaotic TTS trajectory.
```

**Hard rules:**

> Route 2 only. A route-1 acceptance run is governed by `./references/perf_matrix.md` §2/§7 plus the
> gates in `./references/testing.md` §7.6 — it needs neither model source paths nor an approved plan.

- **⚠️ MANDATORY: Local model path and code info.** If the user has not explicitly provided (a) the local model path and (b) the pipeline/transformer class names with source file paths (diffusers or third-party), you **MUST** ask the user to specify them via ``vscode_askQuestions`` before any code changes.  Do NOT search the codebase or assume default paths — the user knows their setup best.
- **⚠️ MANDATORY: `./references/custom_models.md` for BOTH ownership cases.** Read it **before** writing the plan whenever either holds: **(a)** the model is **not part of the diffusers library** (own `pipeline_<model>.py` / transformer code, a `model_index.json` module diffusers cannot import, or code from a third-party package); **(b)** the task **moves a diffusers model's source into cache-dit** (owning the model instead of patching it — the required path when an optimization touches attention/kernel math or the block loop itself, where no hook point is left). Follow its ownership decision (vendor / absorb / depend), its contract checklist and, for (b), its migration runbook: the diffusers-detection branches flip once `__module__` is `cache_dit.*` — `check_forward_pattern` defaults to False, `_relaxed_assert` stops checking, and a leftover v1 lowering pass is **silently skipped** — while class, block-attribute and state-dict names must stay unchanged. Reference integrations: MOSS-Image (vendored, case a); Boogu-Image (third-party package, case a, adapter only). No case-(b) precedent exists yet — treat its runbook as authoritative.
- **⚠️ MANDATORY: Plan before code.** Before writing ANY implementation code, you **MUST**: (1) thoroughly analyze the model's pipeline and transformer source code, (2) create a detailed integration plan following this skill's workflow and read the relevant references (Cache → CP → TP → TE-P → VAE-P → CLI → Testing), (3) present the plan to the user for review and approval.  **Do NOT start implementing until the user explicitly approves the plan.**  This prevents wasted effort from incorrect assumptions about the model architecture.
- **Cache V1 and V2 coexist long-term; V2 does not replace or deprecate V1.** For a NEW model, prefer implementing and validating cache V2 per-block dispatch first (`V2Contract` and, only when needed, a normalized-v2 recipe), because it preserves the stock transformer loop. Keep or provide V1 when an established lowering or compatibility path is the better fit, and document that reason. This integration preference does not change the non-auto default (`v1`) or require migrating existing models.
- ALWAYS set up local model paths via environment variables BEFORE testing — downloading from HuggingFace Hub is extremely slow. Download flows (ModelScope first, HF fallback): [`./references/model_download.md`](./references/model_download.md).
- ALWAYS compute BOTH PSNR and SSIM when verifying correctness — PSNR alone cannot detect image corruption (garbled output). For **audio** models the equivalent pair is a spectrogram metric (`mel_psnr` / `mel_ssim` via `cache_dit.metrics`) plus `si_sdr` on the waveform, and the gate must be calibrated against a **same-configuration rerun** (a diffusion TTS run is chaotic; measured floor: mel PSNR ≈ 21 dB / SSIM ≈ 0.75 / SI-SDR ≈ −5 dB). See [`./references/audio.md`](./references/audio.md) §6.
- For Python-only changes, `pip install -e "." --no-build-isolation` is sufficient; SVDQuant C++ compilation is NOT required.
- **Do NOT alter core dependency versions** (torch, torchvision, transformers, diffusers, cache-dit, triton) in the `cdit` conda environment. Other dependencies may be installed only if they do not conflict with these.
- **Do NOT modify any code in the diffusers library.** If a model requires patches (e.g., monkey-patching `forward()`, attention processors, etc.), write all patch code inside the cache-dit repository. Diffusers is a third-party dependency and must not be altered.
- **⚠️ MANDATORY: Use cache-dit's attention dispatcher.** Every new model-specific attention processor or CP attention call in cache-dit must use `_dispatch_attention_fn` from `cache_dit.attention` (normally `from ...attention import _dispatch_attention_fn`), not diffusers' `dispatch_attention_fn` or a backend function directly. When the processor already owns CP communication, pass `parallel_config=None` to prevent a second collective. Read [`./references/attention.md`](./references/attention.md) before writing attention code.
- **All examples in this skill are references, not templates to copy.** Every model has unique architecture details (block signatures, tensor layouts, shared vs per-block modulation, attention mask requirements, etc.). Before following any example, first analyze whether the referenced model's architecture is actually comparable to the target model. Blindly copying an example that was designed for a different architecture will produce incorrect or broken code.
- ControlNet parallelism is a special case and is NOT covered in this guide.
- **⚠️ GQA attention backend pitfall**: When a model uses GQA (e.g., ``num_heads=48, num_kv_heads=12``), the ``dispatch_attention_fn(..., enable_gqa=True)`` path may cause PyTorch SDPA to fall back to a **slow backend** (``math`` or an inefficient ``mem_efficient`` kernel) because flash-attention / cuDNN SDPA backends have limited GQA support.  **Always benchmark ``enable_gqa=True`` vs. manually repeating K/V heads to match Q heads and passing ``enable_gqa=False``** (MHA path).  On NVIDIA L20, the MHA repeat gave a **~2.2× single-GPU speedup** for Krea-2-Turbo (48 Q / 12 KV heads, 128 head_dim, 4608 seq).  This is not CP-specific — any model with GQA should evaluate whether the repeat→MHA path is faster.  If confirmed, apply the repeat unconditionally in the attention processor patch, not just in the CP path.  Document the finding in the planner's docstring as well (see ``krea2.py`` for an example).

---

## 0. Model Integration Practical Navigation

> Start here. This map orients you before you dive into any chapter. The integration order is **Cache → CP → TP → TE-P → VAE-P → CLI → Testing**; each feature is verified against a single-GPU baseline before moving on.

### 0.1 End-to-End Workflow

> The integration order is **Cache → CP → TP → TE-P → VAE-P**. Each feature is tested against a single-GPU baseline before moving to the next. Use the detailed checklist in §0.6 for planning and tracking.

```mermaid
flowchart TD
    G{"GATE CHECK: local model path AND pipeline/transformer source both provided?"}
    G -->|No| GA["STOP - ask the user via vscode_askQuestions"]
    G -->|Yes| CM{"Own the model source? (absent from diffusers, or migrating one in)"}
    CM -->|"Yes: read custom_models.md (vendor / depend / migrate)"| A["Read and analyze pipeline __call__ and transformer.forward()"]
    CM -->|No| A
    A --> PL["Draft an integration plan with §0.6 TODO list, get user approval"]
        PL --> C1["Cache: BlockAdapter + ForwardPattern - cache.md"]
        C1 -->|"Parallel: CLI"| CLI["Register generate CLI + env mapping - cli.md"]
    C1 --> CQ{"Block loop: keyword/positional mismatch, or extra ops in loop body?"}
    CQ -->|Yes| CF["Add Normalize Pass / v1 lowering - cache.md"]
    CQ -->|No| CA["Pick ForwardPattern, build BlockAdapter - cache.md"]
    CF --> CA
    CA --> TST1["TEST: baseline + cache. PSNR > 30, SSIM > 0.90"]
    TST1 -->|FAIL| CA
        TST1 -->|PASS| C2["CP: hook-based first, hybrid second - cp.md"]
    C2 --> TST2["TEST: CP Ulysses vs baseline. PSNR > 35, SSIM > 0.90"]
    TST2 -->|FAIL| C2
        TST2 -->|PASS| T3["TP: shard_div_attr, GQA, DTensor-unsafe ops - tp.md"]
    T3 --> TST3["TEST: TP vs baseline. PSNR > 35, SSIM > 0.90"]
    TST3 -->|FAIL| T3
        TST3 -->|PASS| T4["TE-P: check support, add planner if needed - tep.md"]
    T4 --> TST4["TEST: TP+TE-P vs baseline. PSNR > 35, SSIM > 0.90"]
    TST4 -->|FAIL| T4
        TST4 -->|PASS| T5["VAE-P: check support, add planner if needed - vaep.md"]
    T5 --> TST5["TEST: VAE-P vs baseline. PSNR > 35, SSIM > 0.90"]
    TST5 -->|FAIL| T5
        TST5 -->|PASS| T7["Final: hybrid CP+TP, results table, visual check - testing.md"]
```

### 0.2 Context Parallelism Decision Chart (the highest-risk step)

```mermaid
flowchart TD
    S["Start CP for a new model"] --> MK{"Model uses an attention_mask? Check inside joint_attention_kwargs / attention_kwargs too"}
        MK -->|"Yes"| MKN["Flag: the mask must be permuted/reordered under CP later - cp.md"]
    MK -->|"No"| HK
    MKN --> HK{"Can every sequence tensor be split at a module-call boundary?"}
    HK -->|"Yes: plain tensors or 1-D lists"| HT{"What shape is transformer.forward()?"}
    HK -->|"No: a FEW tensors are methods / nested types / local vars"| HB{"Can the gap be closed by a MINIMAL patch (one method, not entire forward)?"}
    HB -->|"Yes: patch get_rotary_pos_embed / pos_embed / one sub-module"| HY["Hybrid CP - cp.md: hook plan + minimal method patch"]
    HB -->|"No: tensors are deep local intermediates unreachable by any hook"| STOP["STOP: pure patch-based is REJECTED. Re-analyze the model structure."]
    HT -->|"Simple preprocess to loop to postprocess"| RT["Root split with key '' - cp.md"]
    HT -->|"One sub-module output stays full-length: caption_projection / rope / pos_embed"| OS["Add output-split hook split_output=True - cp.md"]
        HT -->|"Uniform loop, processor does the all-to-all"| B0["Single-point split at transformer_blocks.0 - cp.md"]
    HT -->|"Inter-block op needs the FULL sequence"| SM["Sub-module-level hooks - cp.md"]
    RT --> UA
    OS --> UA
    B0 --> UA
    SM --> UA
    HY --> UA
    UA{"num_kv_heads or sequence length not divisible by cp_size?"}
    UA -->|"Yes"| UAA["Enable UAA: add ulysses_anything=true to the CP --parallel-config value - cp.md"]
    UA -->|"No"| VF
    UAA --> VF["Verify: top-left corner clean, PSNR > 35, SSIM > 0.90"]
```

### 0.3 Tensor Parallelism Decision Chart (second-highest-risk step)

```mermaid
flowchart TD
    S["Start TP for a new model"] --> DT{"Fused CUDA kernels? (flash_attn SwiGLU, triton RMSNorm)"}
    DT -->|Yes| DP["Patch to PyTorch equivalents FIRST - tp.md"]
    DT -->|No| FW
    DP --> FW{"Fused weight matrix? (QKV packed, out+down shared)"}
    FW -->|Yes| RW["Un-fuse / rearrange weights - tp.md"]
    FW -->|No| HEADS
    RW --> HEADS{"num_attention_heads % tp_size == 0?"}
    HEADS -->|No| E1["ERROR: MHA heads must be divisible. Check tp_size choice."]
    HEADS -->|Yes| GQA{"GQA? num_kv_heads < num_heads?"}
    GQA -->|"No (plain MHA)"| MHA["Standard: ColwiseParallel(to_q/k/v), RowwiseParallel(to_out.0), shard_div_attr 'heads'"]
    GQA -->|Yes| KVDIV{"num_kv_heads % tp_size == 0?"}
    KVDIV -->|Yes| STDGQA["Same MHA plan: K/V also shardable via ColwiseParallel"]
    KVDIV -->|No| BENCHQ{"Long sequence? (> ~10K tokens)"}
    BENCHQ -->|"Yes or unknown"| FFNO["Prefer FFN-only TP - tp.md GQA caveat: skip attention sharding entirely."]
    BENCHQ -->|"No, short seq"| REPL["Replicate - tp.md: ColwiseParallel(output_layouts=Replicate()). Skip shard_div_attr."]
    MHA --> FFN["Build FFN plan: ColwiseParallel(gate_proj/up_proj), RowwiseParallel(down_proj)"]
    STDGQA --> FFN
    FFNO --> FFN
    REPL --> BENCH2["⚠️ Benchmark FFN-only vs Replicate before shipping - tp.md"]
    BENCH2 --> FFN
    FFN --> MOD{"AdaLayerNormZero / norm.linear modulation?"}
    MOD -->|Yes| MODP["ColwiseParallel(output_layouts=Replicate()) for norm.linear"]
    MOD -->|No| VERIFY
    MODP --> VERIFY["Verify: PSNR > 35 dB, SSIM > 0.90. Visual inspection."]
```

### 0.4 Decision Index — "If you're dealing with X, read this"

| Situation | Section |
|---|---|
| **Picking the next model to integrate / checking the pending-model list** | `./references/rfc_pending_models_v2.md` (v2 is the primary entry and index; old `./references/rfc_pending_models.md` is historical reference only) |
| **Precision analysis / determinism / reproducibility debugging** (diffusion quality acceptance, PSNR/SSIM misjudgment, cross-process drift, deterministic locks) | **`./references/precision-analysys.md`** — authoritative method; if local `/model-precision-analysis` skill exists it may be loaded, but it must follow this reference |
| **Benchmarking / acceptance-testing an already-supported model** (row list, commands, 1/2-GPU default, on-request 4/8-GPU hybrid) | `./references/perf_matrix.md`; gates in `./references/testing.md` §7.6 |
| **A measured speedup looks wrong (fp8/svdq/compile flat), or choosing which optimizations can pay off before benchmarking** | `./references/perf_analysis.md` — FLOPs budget (attention vs GEMM share), the 6-step diagnostic ladder, ffpa case study |
| **Downloading model weights to the local model root** | `./references/model_download.md` |
| **The model is a diffusers `ModularPipeline` (e.g. FLUX.3): `pipe` is neither a `DiffusionPipeline` nor an `nn.Module`** | `./references/modular_pipeline.md` |
| The pipeline has an optional prompt-rewrite / prompt-upsampling stage (FLUX.3 `pup`, ...) | `./references/modular_pipeline.md` §4.1 |
| **The model is audio-only (TTS / text-to-audio, returns a waveform)** | **`./references/audio.md`** — modality deltas (latent `(B,T,dim)`, 58–351 frames, duration is a request parameter), Pattern_3 adapter with `has_separate_cfg` from guidance, T2A wav CLI path, CP obstacles (dataclass return / per-rank RoPE / replicated text cross-attn / duration mask), TP `heads`+`inner_dim`+distributed RMSNorm, VAE-P N/A rule |
| Audio: a "bad" SI-SDR next to audio that sounds fine (which metric decides) | `./references/audio.md` §6 — SI-SDR vs SNR vs mel PSNR/SSIM, the chaos noise floor, and the gate table |
| Audio: `cache_dit.generate` runs but saves nothing (pure-audio output dropped) | `./references/audio.md` §4.3 — `TaskType.T2A` + `_save_audio` + `parse_audio_output` |
| Choosing the block I/O pattern | `./references/cache.md` and the ForwardPattern table below |
| Block loop calls blocks with keyword args, or has extra ops inside the loop | `./references/cache.md` Normalize Pass / v1 lowering pitfalls |
| More complex structural patch (per-block forward, block-id injection, block-list merge) | `./references/cache.md` advanced Normalize Pass cases |
| **The model is NOT in the diffusers library** (own `pipeline_<model>.py`, `trust_remote_code`, or a third-party package owns the code) | **`./references/custom_models.md`** — vendor-vs-depend decision, vendored-code contracts, `from_pretrained` contract, block-level skip state, CP identity markers, TP fused FFN, CPU tests |
| **Moving a diffusers model's source into cache-dit** (own the model instead of patching it, for custom-kernel / deep optimization) | **`./references/custom_models.md` §3** — diffusers-detection flips, scope (what not to move), name/state-dict compatibility, fold-and-delete the patches, drift control, stricter verification |
| **Second-pass optimization of a diffusers model without vendoring** (`_<Model>Pipeline` subclass + fused ops, e.g. `_QwenImage21`) | **`./references/custom_models.md` §15** (entry-point decision in §1.3) — `from_pretrained` class swap, `_NAME` registry checklist, seam choice (module-level QKV helper vs processor subclass under CP), fast-math numerical contract, fold-per-sample-constants rule, compile traps, validation protocol, measured expectations |
| Adapter-only for a third-party transformer that imports from an installed package | `./references/cache.md` third-party model section |
| Checkpoint needs dtype/fused-tensor/name conversion before `from_pretrained` can load it | `./references/loader.md` |
| CP: choosing hook-based vs hybrid | `./references/cp.md` plus the CP chart above |
| CP: a projection / rope / pos_embed output stays full-length | `./references/cp.md` output-split hook |
| CP: uniform loop + attention-processor all-to-all | `./references/cp.md` single-point split |
| CP: an inter-block op needs the full sequence | `./references/cp.md` sub-module hooks |
| CP: a tensor is a method return or nested type that hooks cannot split | `./references/cp.md` hybrid CP |
| CP: head count or sequence length not divisible by cp_size | `./references/cp.md` UAA |
| CP: the model has an attention_mask | `./references/cp.md` attention mask reorder |
| **Writing an attention processor, selecting a backend, or deciding who owns CP communication** | `./references/attention.md` — mandatory `_dispatch_attention_fn`, backend selection, and double-communication prevention |
| CP: the run renders a **coherent but different** sample while per-op replays / tiny parity look healthy | `./references/cp.md` §2.10 class-level patch leaking into connectors |
| TP: choosing the overall TP strategy | `./references/tp.md` plus the TP chart above |
| TP: attention output garbled | `./references/tp.md` shard_div_attr |
| TP: fused CUDA kernels crash under TP | `./references/tp.md` DTensor-unsafe ops |
| TP: a single Linear packs fused QKV or out+down weights | `./references/tp.md` fused-weight rearrangement |
| TP: GQA with `num_kv_heads` not divisible by `tp_size` | `./references/tp.md` GQA performance caveat |
| TP: when to use `output_layouts=Replicate()` | `./references/tp.md` Replicate strategy |
| New text encoder / new VAE | `./references/tep.md` / `./references/vaep.md` |
| Register the model in the CLI | `./references/cli.md` |
| Verify correctness | `./references/testing.md` PSNR AND SSIM |

### 0.5 Top Pitfalls That Silently Corrupt Output

These are the traps that pass without crashing but produce wrong images. Each is expanded in its section.

1. **Skipping SSIM.** PSNR alone cannot detect garbled output — a garbled image can still score PSNR > 25 dB. Always compute both. → `./references/testing.md` correctness verification
2. **CP + `attention_mask` misalignment.** Ulysses all-to-all reorders the sequence; a position-indexed mask no longer lines up → localized **top-left corruption**, PSNR stuck ~28–30. → `./references/cp.md` attention mask reorder
3. **Missing `shard_div_attr` in TP.** The attention processor reshapes with a stale head count → garbled output (the #1 TP bug). → `./references/tp.md` shard_div_attr
4. **Legacy v1 lowering pass drops loop-body ops.** Extra operations inside the block loop are silently skipped after the v1 cache wrapper takes over → stale `temb` / modulation. → `./references/cache.md` Normalize Pass Pitfall B
5. **GQA attention TP via `Replicate` is *correct* but often *slower* than a single GPU** (all-gather on Q dominates). Benchmark against FFN-only TP before shipping. → `./references/tp.md` GQA strategy
6. **DTensor-unsafe fused kernels** (flash_attn SwiGLU, triton RMSNorm) crash with illegal-memory-access under TP → patch them to PyTorch ops first. → `./references/tp.md` DTensor-unsafe ops
7. **Choosing pure patch-based CP when hybrid (hook + method patch) suffices.** If the ONLY obstacle is a method like `get_rotary_pos_embed` or `pos_embed` that returns a sequence-length-dependent tensor not reachable by hooks, patch that ONE method — do NOT patch the entire `forward()`. Pure patch-based CP is a maintenance burden that should never be green-lit without proving hybrid is truly impossible. → `./references/cp.md` implementation approaches and hybrid CP
8. **Modular pipeline: dropping required transformer kwargs.** A `ModularPipeline` denoise step builds the transformer kwargs from `inspect.signature(transformer.forward)`. Cache-dit replaces `forward`, so the replacement must carry the original `__signature__` — otherwise `img_ids` / `txt_ids` / `image_cond_*` are silently dropped and the first denoise step raises `TypeError: ... missing N required positional arguments`. → `./references/modular_pipeline.md` §3.1
9. **Optional prompt-rewrite / prompt-enhancement stages.** Many pipelines carry an extra LLM/VLM step that rewrites `prompt` into a long caption (FLUX.3 `prompt_upsampler`/`pup`, and similar steps in other families). Its components often have **no `pretrained_model_name_or_path`**, so `load_components()` leaves them `None` and the full pipeline crashes; and even when loaded it changes the *input distribution*, dominates the measured latency and is not covered by `--parallel-config text=true` (that targets `text_encoder`). Decide explicitly: pop the step for benchmarking (fixed prompt in == prompt encoded) or inject the components for production, and record which one the example uses. → `./references/modular_pipeline.md` §4.1
10. **Class-level processor patches leaking outside the CP-enabled transformer.** A class-level `__call__` patch also rewrites attention trees built from the same classes elsewhere in the pipeline (LTX-2.5: `LTX2TextConnectors`), and a stale fork drops newer upstream features (per-head gates) for them — CP then renders a **coherent but different** video (PSNR ~9 dB) while every transformer-level probe and the tiny parity test stay green. Arm via `_cp_config` only, keep a saved upstream `__call__` as the fallback, and test the unarmed path for bit-equality. → `./references/cp.md` §2.10
11. **Quantization / compile silently degrading to whole-module scope.** Both regional quantization and `compile_repeated_blocks()` discover the denoising stack from `_repeated_blocks`, which diffusers does **not** declare for every model (PRX / PRXPixel is one). Without it, quantization widens to `modulation` / `final_layer` / `time_in` (≈3 dB worse) and `--compile-config 'transformer'` becomes a full-module `torch.compile` that can be **slower than eager** (PRX: 22.66 s vs 16.42 s block-level). Declare the stack (`declare_repeated_blocks()` in `cache_dit/utils.py`) and check the warmup time (block-level ≈ 25 s vs full-module ≈ 70 s on PRX) plus the `Compiling repeated blocks` log line before trusting any quantization number. Two related traps on the same axis: `fp8_per_row` only pays off together with `--compile-config 'transformer'` (PRX: 18.44 s eager → 10.94 s compiled), and svdq nvfp4 needs `--svdq-config smooth_strategy=few_shot` on pixel-space models (default `identity` garbles the image at SSIM 0.215 while PSNR still reads 27.9). → `./references/testing.md`
12. **Blaming integration when the workload is attention-dominated.** fp8/svdq only quantize GEMM and `--compile-config 'transformer'` never rewrites the attention kernel — on a long-sequence video DiT (Motif-Video: 64k tokens → attention ≈ 90% of FLOPs) their ceiling is ~1.05x end-to-end and a measured 1.08x is *at* that ceiling, not a bug. Compute the FLOPs budget (attention vs GEMM share) BEFORE benchmarking or debugging; the single-GPU lever for an attention-dominated model is `--attn-config type=ffpa_fp8` / `type=ffpa_fp4` (Motif: 2.14x/2.41x). Also back out the VAE share from cache timing (Motif: 23%) before comparing end-to-end numbers. → `./references/perf_analysis.md`

### 0.6 Integration TODO List Template

> **⚠️ MANDATORY: One feature at a time. Test thoroughly before starting the next.** Do NOT develop Cache + CP + TP together — a bug in one will contaminate all downstream results. Each phase depends on a verified-correct baseline from the previous phase.

Copy this template into your plan, fill in model-specific details, and check off items as they pass.

Phase 0 — Prerequisites

```
- [ ] Model files downloaded to local path (`./references/model_download.md` — ModelScope first, HF fallback)
- [ ] Test image prepared (for IE2I / I2V models)
- [ ] [Owned-model tasks only] `./references/custom_models.md` read; entry point recorded — (a) absent from diffusers, flavour decided (vendor / third-party / importable), (b) absorbing a diffusers model (migration runbook §3), or (c) second-pass optimization in place with a `_<Model>Pipeline` subclass (§1.3 / §15)
- [ ] Source code read: pipeline __call__, transformer.forward(), block class (diffusers, vendored or third-party)
- [ ] ForwardPattern identified (Pattern_0 through Pattern_5)
- [ ] Block ModuleList name(s) confirmed
- [ ] GQA / attention_mask / modulation style documented
- [ ] Planning complete and reviewed (use Review Plan agent)

Phase 1 — Cache (BlockAdapter)
- [ ] 1.0 (Optional) Smoke-test without an adapter: `--cache-config 'DBCache,auto=True'`
        - `AutoBlockAdapter` probes the transformer and infers the stacks + pattern; see
          `./references/cache.md` §1.1a for its limits (needs a `hidden_states` parameter, one
          transformer per pipeline, experimental). Useful to confirm cache works before writing
          the real adapter; a production model still needs 1.1–1.3.
        - Auto cache defaults to v2: per-block dispatch preserves the stock loop and skips v1-only
          loop-body rejection/probe guards. Use `mode=v1` to select the legacy checks explicitly.
          Eager probes also default to v2; only an eager probe targeting v1 needs
          `cache_mode="v1"` at construction. Deferred probes wait for `enable_cache` to resolve
          the mode, so explicit v1 takes effect before normalization and parallelism.
- [ ] 1.1 Write BlockAdapter function in the model-series module under `caching/block_adapters/model_adapters/`
        - register name, _relaxed_assert, blocks, forward_pattern, check_forward_pattern=True
- [ ] 1.2 Evaluate Normalize Pass need (legacy v1 lowering; most v2 models need none)
        - Check: keyword args in block call? extra ops in loop body?
        - If needed: register Normalize Pass in normalization/passes/ and wire the legacy v1 lowering / v2 recipe as appropriate
- [ ] 1.3 Register: `from . import <series>` in model_adapters/__init__.py (order matters, see its header); optional `_safe_import` in block_adapters/__init__.py
- [ ] 1.4 Install editable cache-dit using `./references/install.md`
- [ ] 1.5 BASELINE TEST: python3 -m cache_dit.generate <model> --save-path .tmp/<task>/base.png
        - Verify: image loads, inference completes, output looks correct
        - If OOM: consider --offload-config cpu_offload, --offload-config sequential_cpu_offload, or multi-GPU
- [ ] 1.6 CACHE TEST: ... --cache-config --summary --save-path .tmp/<task>/cache.png
        - Verify: inference faster than baseline, output visually identical
- [ ] 1.7 CACHE CORRECTNESS: cache-dit-metrics psnr ssim -i1 base.png -i2 cache.png
        - Criteria: PSNR > 30 dB, SSIM > 0.90
- [ ] 1.8 [STOP] Cache fully verified ── do NOT proceed until this passes

Phase 2 — CLI Integration (can start in parallel with Phase 1)
- [ ] 2.1 Add or extend a model-family module in `src/cache_dit/cli/models/<family>.py`
        - `@ModelRegistry.register("<model_name>", default="<hf-id>", task=TaskType.T2I)`
        - declare `path_slot=` for LoRA / ControlNet / transformer-only weights and `base_default=`
          when `--model-path` must still move the base checkpoint
        - return `ModelAdapter(init_config=ModelConfig(...), input_data=ModelInput(...))`
- [ ] 2.2 Add env var mapping in `src/cache_dit/cli/models/_paths.py`
- [ ] 2.3 Add the family module to `_MODEL_MODULES` in `src/cache_dit/cli/models/__init__.py`
- [ ] 2.4 Keep optional imports inside the factory. The package safely isolates `ImportError` /
          `AttributeError` per family and rolls back partial registrations; there is no root
          `__all__` or `_safe_import` table to update
- [ ] 2.5 VERIFY: python3 -m cache_dit.generate list | grep <model_name>

Phase 3 — CP: Context Parallelism
- [ ] 3.1 DESIGN: Determine CP approach using `./references/cp.md` priority rules
        - Pure hook-based? (root split, single-point split, sub-module hooks)
        - Hybrid? (hook plan + minimal method patch, e.g. for RoPE)
        - Pure patch-based is REJECTED — escalate if hybrid cannot work
- [ ] 3.2 Create <model>.py in distributed/transformers/
        - ContextParallelismPlanner class + _apply()
        - Hook plan dict (or hybrid: patch functions + hook plan)
- [ ] 3.3 Write attention processor patch (set _parallel_config)
- [ ] 3.4 If attention_mask present: write mask permute patch (`./references/cp.md` attention mask reorder)
- [ ] 3.5 Register in distributed/transformers/planners.py (_activate_cp_planners)
- [ ] 3.6 TEST CP Ulysses 2GPU:
 CUDA_VISIBLE_DEVICES=6,7 python3 -m cache_dit.generate <model> --parallel-config 'ulysses=2' --save-path .tmp/<task>/cp_ulysses2.png
- [ ] 3.7 CORRECTNESS: cache-dit-metrics psnr ssim -i1 base.png -i2 cp_ulysses2.png
        - Criteria: PSNR > 35 dB, SSIM > 0.90
        - Visual check: top-left corner clean, no localized corruption
- [ ] 3.8 [OPTIONAL] CP Ring 2GPU: --parallel-config ring=2 (long-sequence models only)
- [ ] 3.9 [OPTIONAL] UAA: `--parallel-config 'ulysses=2,ulysses_anything=true'` (indivisible heads/seq)
- [ ] 3.10 [STOP] CP fully verified ── do NOT proceed until this passes

Phase 4 — TP: Tensor Parallelism
- [ ] 4.1 DESIGN: Determine TP strategy using `./references/tp.md` plus the TP chart above
        - Identify fused weight matrices (QKV packed? out+down shared?)
        - GQA? num_kv_heads divisible by tp_size?
        - Modulation style (AdaLayerNormZero? JoyImageModulate? none?)
- [ ] 4.2 Add TensorParallelismPlanner class in <model>.py
        - parallelize_transformer() with layer plans
        - shard_div_attr for every attention block
        - Separate plans for double-stream vs single-stream blocks if both exist
- [ ] 4.3 Handle non-Linear modules (e.g. modulation tables: skip TP, keep full copy)
- [ ] 4.4 Handle DTensor-unsafe fused kernels (`./references/tp.md` DTensor-unsafe ops): patch to PyTorch equivalents
- [ ] 4.5 Register in distributed/transformers/planners.py (_activate_tp_planners)
- [ ] 4.6 TEST TP 2GPU:
 CUDA_VISIBLE_DEVICES=6,7 python3 -m cache_dit.generate <model> --parallel-config 'tp=2' --save-path .tmp/<task>/tp2.png
- [ ] 4.7 CORRECTNESS: cache-dit-metrics psnr ssim -i1 base.png -i2 tp2.png
        - Criteria: PSNR > 35 dB, SSIM > 0.90
        - If garbled: check shard_div_attr, DTensor placement, ColwiseParallel output_layouts
- [ ] 4.8 [STOP] TP fully verified

Phase 5 — TE-P: Text Encoder Parallelism
- [ ] 5.1 CHECK existing support: grep distributed/text_encoders/ for encoder class name
- [ ] 5.2 IF already supported → skip to test
        IF not → create new planner in distributed/text_encoders/<encoder>.py
        - Reference: HuggingFace Config.base_model_tp_plan
- [ ] 5.3 Register in distributed/text_encoders/planners.py
- [ ] 5.4 TEST TP + TE-P 2GPU:
 CUDA_VISIBLE_DEVICES=6,7 python3 -m cache_dit.generate <model> --parallel-config 'tp=2,text=true' --save-path .tmp/<task>/tp2_tep2.png
- [ ] 5.5 CORRECTNESS: cache-dit-metrics psnr ssim -i1 base.png -i2 tp2_tep2.png
        - Criteria: PSNR > 35 dB, SSIM > 0.90
- [ ] 5.6 [STOP] TE-P verified (or confirmed not needed)

Phase 6 — VAE-P: VAE Parallelism
- [ ] 6.1 CHECK existing support: grep distributed/autoencoders/ for VAE class name
- [ ] 6.2 IF already supported → skip to test
        IF not → create new planner in distributed/autoencoders/<vae>.py
- [ ] 6.3 Register in distributed/autoencoders/planners.py
- [ ] 6.4 TEST VAE-P 2GPU:
 CUDA_VISIBLE_DEVICES=6,7 python3 -m cache_dit.generate <model> --parallel-config 'tp=2,vae=true' --save-path .tmp/<task>/vae2.png
        - `--parallel-config vae=true` alone is a NO-OP: parallelism_config is only built when `--parallel-config` carries a degree key (`ulysses` / `ring` / `tp`)
- [ ] 6.5 CORRECTNESS: cache-dit-metrics psnr ssim -i1 base.png -i2 vae2.png
        - Criteria: PSNR > 35 dB, SSIM > 0.90
- [ ] 6.6 [STOP] VAE-P verified (or confirmed not needed)

Phase 7 — Final Integration Tests
- [ ] 7.1 Hybrid CP + TP (4 GPU): --parallel-config 'ulysses=2' → U2×T2
        - on 2 GPUs `ulysses_tp` degenerates to U1×T2 (pure TP2) — that is Phase 4, not a hybrid test
- [ ] 7.2 CORRECTNESS: vs baseline
- [ ] 7.3 Fill in results table (`./references/testing.md` §7.5): latency, PSNR, SSIM, GPU mem per config
- [ ] 7.4 Visual inspection: at least one output image per configuration
- [ ] 7.5 Tier A acceptance matrix (1/2 GPUs): rows + gates per `./references/perf_matrix.md` §1 and
        `./references/testing.md` §7.6 (Tier B 4-GPU / Tier C 8-GPU rows only if the user asks)
- [ ] 7.6 Docs updated in the same change: `docs/README.md` model table (the **only** model list; the
        root `README.md` is deliberately minimal and carries no model table) + `docs/supported_matrix/NVIDIA_GPU.md`
        (+ `ASCEND_NPU.md` only if NPU-validated)
        - see §8 Documentation & Examples (Model-support docs)
- [ ] 7.7 [DONE] Integration complete ── all checks passed
```

> **Key discipline**: after each test, record results in the plan before moving on. A failing test at Phase 4 should trigger a re-read of the relevant sections, not a blind "try TP with different flags" loop.

---

## 1. Cache Integration: BlockAdapter + ForwardPattern

### 1.1 Concept

cache-dit's caching engine works by intercepting the forward pass of DiT transformer blocks. To do this, it needs to know:

1. **Where the blocks are** — which `ModuleList` attribute holds the repeated transformer blocks.
2. **What goes in and out** — the block's `forward()` input/output signature ("forward pattern").
3. **Any model quirks** — separate CFG passes, special patching needs, etc.

All of this is described by a single `BlockAdapter` dataclass instance.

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

1. Open the block's `forward()` method in diffusers source (or in the vendored / third-party copy — see [`./references/custom_models.md`](./references/custom_models.md)).
2. Check the parameter list: does it take only `hidden_states`, or also `encoder_hidden_states`? This determines `Forward_H_only`.
3. Check the return statement: does it return one tensor or two? In what order? This determines `Return_H_Only` / `Return_H_First`.
4. Match against the table above. If none fits exactly, open an issue.

> Detailed BlockAdapter parameters, implementation templates, registration, third-party model guidance, and Normalize Pass cases live in [`./references/cache.md`](./references/cache.md).

## 2. Context Parallelism (CP)

### 2.1 Concept

Context Parallelism splits the **sequence dimension** of hidden states across multiple GPUs. Each GPU computes attention over a local chunk, then gathers results. cache-dit supports two CP strategies:

- **Ulysses** (`--parallel-config ulysses=2`): All-to-all communication. Better for shorter sequences or when combined with TP. **Always prefer Ulysses over Ring** — it is more mature, better tested, and supports `--parallel-config ulysses_anything=true` (UAA) for non-divisible head counts and sequence lengths.
- **Ring** (`--parallel-config ring=2`): Peer-to-peer communication in a ring topology. Better for very long sequences. Only consider Ring if Ulysses is proven inadequate for your use case.

### 2.2 Two Implementation Approaches

> **⚠️ MANDATORY: Hook-based first, hybrid second, pure patch-based NEVER.**
>
> The implementation priority is:
> 1. **Pure hook-based**: Every sequence tensor is a function parameter of an `nn.Module` → use declarative hooks only. Details: [`./references/cp.md`](./references/cp.md).
> 2. **Hybrid: hook-based + minimal method patch**: ONE or TWO tensors are produced by a plain method (e.g. `get_rotary_pos_embed`) or a nested tuple → write a ~10-line patch for that method, keep everything else hook-based. Details: [`./references/cp.md`](./references/cp.md).
> 3. **Pure patch-based: REJECTED.** Patching the entire `transformer.forward()` copies ~100+ lines of diffusers code, breaks on every upstream change, and bypasses all framework validation. **If hybrid cannot work, re-analyze the model structure — pure patch-based is NOT an acceptable answer.**

cache-dit offers **two** CP implementation patterns:

| Priority | Approach | Mechanism | When to use |
|---|---|---|---|
| **1st** | **Hook-based** | Declarative `_ContextParallelInput` / `_ContextParallelOutput` dict; framework inserts split/gather hooks at specified module-call boundaries. | All sequence tensors are **plain tensors or 1-D flat lists** passed as parameters to `nn.Module.forward()`. |
| **2nd** | **Hybrid: hook plan + minimal patch** | Hook-based CP plan handles most tensors; a **single method patch** (~10 lines) fixes the one or two tensors hooks cannot reach (e.g. a RoPE method, a nested tuple return). Return the hook plan (not `{}`) from `_apply()`. | One or two sequence-dependent tensors are produced by a **plain method** (not a sub-module), have a **nested tuple type** hooks cannot iterate, or are **local variables** that a tiny wrapper can expose. |

> **❌ Pure patch-based (patching the entire `forward()`) is explicitly REJECTED.** The two shipped "patch-based" planners — ErnieImage (legacy, pre-dates hook list support) and BooguImage (genuinely complex double→single stream fusion + per-stream internal concat) — should NOT be cited as justification. Any new model must use hook-based or hybrid. If a model appears to need a full forward patch, escalate for architecture review.

> Detailed hook plans, hybrid CP patches, registration, UAA, and attention-mask permutation fixes live in [`./references/cp.md`](./references/cp.md).

## 3. Tensor Parallelism (TP)

### 3.1 Concept

Tensor Parallelism splits **model parameters** (weight matrices) across GPUs. Unlike CP which splits the input, TP splits the linear layers themselves. TP reduces per-GPU memory and can be combined with CP for hybrid parallelism (`--parallel-config 'ulysses=2,tp=2'` / `'ring=2,tp=2'`).

cache-dit's TP is built on top of the **PyTorch tensor parallel API** (`torch.distributed.tensor.parallel`). The core primitives are:

- **`ColwiseParallel()`**: Shards a linear layer along its **output (column) dimension**. For a weight matrix `[out_features, in_features]`, each GPU holds `[out_features / tp_size, in_features]`. The input is replicated (each GPU has a full copy), and each GPU computes a partial output. Use for: Q/K/V projections, FFN first layer — anywhere the output is naturally partitioned (e.g., per-head).
- **`RowwiseParallel()`**: Shards a linear layer along its **input (row) dimension**. For a weight matrix `[out_features, in_features]`, each GPU holds `[out_features, in_features / tp_size]`. Each GPU receives a partial input and computes a partial output, then an **all-reduce** automatically sums the partial results into the full output. Use for: output projections, FFN second layer — anywhere the output needs to be reassembled.

#### `output_layouts` / `input_layouts`: Controlling DTensor Placement

Every `ColwiseParallel` and `RowwiseParallel` layer has two hidden parameters that control how its result is placed across GPUs:

| Parameter | Default | Meaning |
|---|---|---|
| `output_layouts` | `Shard(-1)` | How the layer's **output** DTensor is sharded across GPUs. `Shard(-1)` = each GPU holds a slice along the last dimension. `Replicate()` = each GPU holds a full copy. |
| `input_layouts` | `Shard(-1)` for Rowwise, `Replicate()` for Colwise | How the layer expects its **input** to be placed. `Shard(-1)` = input is already sharded along the last dim. `Replicate()` = input is a full copy on each GPU. |

**Default behavior (efficient, works for most models):**

- `ColwiseParallel()`: each GPU computes a partial output from a replicated input. By default `use_local_output=True`, so the caller receives a **plain local tensor** `[..., out_features/tp]` (not a DTensor). The `output_layouts` default `Shard(-1)` only matters if the output flows into another parallelized layer.
- `RowwiseParallel()`: expects `Shard(-1)` input (from a preceding `ColwiseParallel`), computes a partial output, then **all-reduces** to produce a full result.

**When to override to `Replicate()`:**

The defaults work when tensor flow is a clean chain: `Colwise → Rowwise → Colwise → Rowwise ...`.  You need to override the layouts when there is a **non-TP-aware consumer or producer** between two parallelized layers — typically the **attention processor**.  The processor's `.view()` / `.unflatten()` / RoPE / GQA repeat operations expect a plain tensor of a specific shape and do **not** understand DTensor shard placements.

| Scenario | Override | Why |
|---|---|---|
| **Attention processor between `Colwise(to_q)` and `Rowwise(to_out)`** | `to_q`: `ColwiseParallel(output_layouts=Replicate())` | The processor reshapes the Q projection — it needs the full `[B, S, heads*head_dim]` tensor to correctly `unflatten(-1, (heads, head_dim))`. A `Shard(-1)` output would give the processor a DTensor shard, which corrupts the reshape. `Replicate()` all-gathers the partial Q outputs so the processor sees a complete tensor. |
| **GQA: `num_kv_heads` indivisible by `tp_size`** | `to_q`: `ColwiseParallel(output_layouts=Replicate())`, `to_k`/`to_v`: leave unparallelized | K/V heads cannot be divided evenly — you cannot apply standard `ColwiseParallel` to `to_k`/`to_v`. But you can still shard `to_q` with `Replicate()` and shard `to_out` with `RowwiseParallel(input_layouts=Replicate())` to get partial TP savings for Q + output projection. See [`./references/tp.md`](./references/tp.md) for full details. |
| **Downstream `RowwiseParallel` receives a Replicate input** | `to_out`: `RowwiseParallel(input_layouts=Replicate())` | If the preceding `ColwiseParallel` used `output_layouts=Replicate()`, the attention processor's output is a full tensor. The downstream `RowwiseParallel` must be told its input is `Replicate()`, not `Shard(-1)`, or it will misinterpret the full tensor as a shard of a larger logical tensor (doubling the effective feature dim → shape crash). |

**Import statement:**

```python
from torch.distributed._tensor import Replicate
```

> **Key takeaway**: `Replicate()` is a **correctness tool, not an optimization**. It adds an all-gather (for output) or a redistribute (for input) at each use — only apply it when the attention processor genuinely cannot handle sharded tensors. For models without GQA and with DTensor-aware attention (or pure FFN sharding), the defaults are both correct and more efficient. See [`./references/tp.md`](./references/tp.md) for when to keep `shard_div_attr` vs. skip it (they are coupled: Replicate + no `shard_div_attr` vs. Shard + `shard_div_attr`).

For a detailed walkthrough, see the official PyTorch tutorial: https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html

> Detailed TP planner templates, `shard_div_attr`, GQA/Replicate strategies, fused QKV handling, and DTensor-unsafe op patches live in [`./references/tp.md`](./references/tp.md).

## 4. Text Encoder Parallelism (TE-P)

### 4.1 Concept

TE-P shards the text encoder (e.g., T5, CLIP) across GPUs using the same TP mechanism. It is independent of transformer TP — you can use TE-P with or without transformer TP. Activate via `--parallel-config text=true`.

> Detailed support checks, HuggingFace `base_model_tp_plan` guidance, planner templates, and registration live in [`./references/tep.md`](./references/tep.md).

## 5. VAE Parallelism (VAE-P)

### 5.1 Concept

VAE-P applies **data parallelism** (not tensor parallelism) to the VAE decoder. Multiple GPUs each decode a portion of the latent grid, then results are stitched together. This is useful when the VAE decoder is a memory bottleneck. Activate via `--parallel-config vae=true`.

> Detailed support checks, planner templates, and registration live in [`./references/vaep.md`](./references/vaep.md).

## 6. generate CLI Integration

### 6.1 Concept

Cache-dit's `python3 -m cache_dit.generate` CLI discovers models through `ModelRegistry`. Each model registers a factory function that returns a `ModelAdapter` dataclass specifying the pipeline class, default parameters, task, and model path.

> Detailed `ModelRegistry`, `TaskType`, `ModelInput`, registration, and environment variable mapping guidance live in [`./references/cli.md`](./references/cli.md).

## 7. Testing & Verification

```
╔══════════════════════════════════════════════════════════════╗
║  ⚠️  TESTING IS MANDATORY — DO NOT SKIP                      ║
║                                                              ║
║  Every integration feature (Cache, CP, TP, TE-P, VAE-P)      ║
║  MUST be tested against a baseline.  Guessing "it            ║
║  should work" is not acceptable.  Subtle bugs (e.g.,         ║
║  DTensor shard placement issues, incorrect GQA handling)     ║
║  can produce visually plausible but mathematically wrong     ║
║  output that is only caught by quantitative metrics.         ║
║                                                              ║
║  NEVER skip SSIM.  PSNR alone can NOT detect garbled         ║
║  images.  A corrupted image can still have PSNR > 25 dB.     ║
║  If you omit SSIM you WILL ship broken code.                 ║
╚══════════════════════════════════════════════════════════════╝
```

> Installation lives in `./references/install.md`. Detailed local model path setup, command matrix, PSNR/SSIM acceptance criteria, result table, and debugging tips live in [`./references/testing.md`](./references/testing.md) (§7.6 = the full-matrix acceptance gates). The matrix itself — rows, commands, 1/2-GPU default, on-request 4/8-GPU hybrid — lives in [`./references/perf_matrix.md`](./references/perf_matrix.md).

## 8. Reference Code Paths

All paths are relative to the cache-dit repository root.

### Core Integration Files

| Module                       | File                                                        | Purpose                                       |
| ---------------------------- | ----------------------------------------------------------- | --------------------------------------------- |
| BlockAdapter implementations | `src/cache_dit/caching/block_adapters/model_adapters/`    | Model-specific adapter functions, one module per model series |
| BlockAdapter registration    | `src/cache_dit/caching/block_adapters/model_adapters/__init__.py` + `block_adapters/__init__.py` | importing every series module registers all adapters (first-match prefix dispatch); `_safe_import` exposes selected package-level names |
| BlockAdapter class           | `src/cache_dit/caching/block_adapters/block_adapters.py`  | `BlockAdapter` dataclass definition         |
| ForwardPattern enum          | `src/cache_dit/caching/forward_pattern.py`                | 6 block I/O contract patterns                 |
| BlockAdapterRegister         | `src/cache_dit/caching/block_adapters/block_registers.py` | Registration decorator                        |

### Attention Files

| Module | File | Purpose |
|---|---|---|
| Attention dispatcher and backend registry | `src/cache_dit/attention/backends/register.py` | `_dispatch_attention_fn`, backend selection, constraints, and CP dispatch |

### Distributed Parallelism Files

| Module                        | File                                                     | Purpose                                                                              |
| ----------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| CP/TP planner implementations | `src/cache_dit/distributed/transformers/<model>.py`    | Model-specific CP and TP planners                                                    |
| CP/TP planner registration    | `src/cache_dit/distributed/transformers/planners.py`   | `_activate_cp_planners()` / `_activate_tp_planners()`                            |
| CP/TP base classes            | `src/cache_dit/distributed/transformers/register.py`   | `ContextParallelismPlanner`, `TensorParallelismPlanner`, registration decorators |
| CP core types                 | `src/cache_dit/distributed/context_parallel/`                  | `_ContextParallelInput`, `_ContextParallelOutput`, `_ContextParallelModelPlan` |
| TE-P planner implementations  | `src/cache_dit/distributed/text_encoders/<encoder>.py` | Text encoder TP planners                                                             |
| TE-P planner registration     | `src/cache_dit/distributed/text_encoders/planners.py`  | `_activate_text_encoder_tp_planners()`                                             |
| VAE-P planner implementations | `src/cache_dit/distributed/autoencoders/<vae>.py`      | VAE data-parallel planners                                                           |
| VAE-P planner registration    | `src/cache_dit/distributed/autoencoders/planners.py`   | `_activate_auto_encoder_dp_planners()`                                             |
| ParallelismConfig             | `src/cache_dit/distributed/config.py`                  | `ParallelismConfig` dataclass                                                      |

### CLI & Model Files

| Module                       | File                                  | Purpose                                                                                        |
| ---------------------------- | ------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Model adapter implementations | `src/cache_dit/cli/models/<family>.py` | Model-family registrations and their loaders/recipes                                         |
| Model adapter registration    | `src/cache_dit/cli/models/__init__.py` | Ordered `_MODEL_MODULES` and per-family safe imports with rollback                          |
| Model adapter runtime         | `src/cache_dit/cli/registers.py` | `ModelAdapter`, `ModelRegistry`, `ModelConfig`, `ModelInput`, `TaskType` |
| CLI entry point              | `src/cache_dit/cli/generate.py`  | CLI argument parsing and dispatch                                                              |
| CLI argument definitions     | `src/cache_dit/cli/entrypoint.py` | `get_base_args()` — all CLI flags                                                          |
| Metrics CLI                  | `src/cache_dit/metrics/metrics.py`  | PSNR, SSIM, LPIPS, FID computation and CLI                                                     |

### Documentation & Examples

| Resource                | File                                          | Purpose                                                                          |
| ----------------------- | --------------------------------------------- | -------------------------------------------------------------------------------- |
| **Model-support docs — update in the SAME commit that lands the model** | | |
| Docs landing page — model list | `docs/README.md` (`## 🚪Supported DiT Models`) | **The only place the model list lives.** One row per new model family: Modality / Pipeline Series / Model Sources / Variants / `C/P/Q/OF`; diffusers models go in the first table, vendored / non-diffusers in the second (built-in) table |
| Root README             | `README.md`                                 | Deliberately minimal (intro / community integration / acknowledgements / citations). It only links to cache-dit.io and `docs/README.md` — **do not add a model table here** |
| GPU support matrix      | `docs/supported_matrix/NVIDIA_GPU.md`       | Per-transformer ✅/✖️ matrix (Hybrid Cache / Context Parallel / Tensor Parallel) plus the Text-Encoder & VAE and ControlNet sections — add the new transformer's row(s) |
| NPU support matrix      | `docs/supported_matrix/ASCEND_NPU.md`       | Same matrix for Ascend NPU — update only after the model is actually validated on NPU |
| Developer guide         | `docs/developer_guide/SUPPORT_NEW_MODEL.md` | Official step-by-step integration guide                                          |
| CLI examples            | `examples/README.md`                        | Comprehensive CLI usage examples (single-GPU, distributed, quantization, hybrid) |
| Pipeline usage examples | `examples/api/`                             | Programmatic pipeline usage: cache refresh, steps mask, transformer-only         |
| **User Guide**    | **`docs/user_guide/`**                | **Complete user documentation covering all features:**                     |
|                         | `docs/user_guide/OVERVIEWS.md`              | Feature overview and architecture                                                |
|                         | `docs/user_guide/INSTALL.md`                | Installation guide                                                               |
|                         | `docs/user_guide/CACHE_API.md`              | Cache API usage and configuration                                                |
|                         | `docs/user_guide/DBCACHE_DESIGN.md`         | DBCache algorithm design details                                                 |
|                         | `docs/user_guide/CONTEXT_PARALLEL.md`       | Context Parallelism usage guide                                                  |
|                         | `docs/user_guide/TENSOR_PARALLEL.md`        | Tensor Parallelism usage guide                                                   |
|                         | `docs/user_guide/HYBRID_PARALLEL.md`        | Hybrid CP+TP parallelism                                                         |
|                         | `docs/user_guide/EXTRA_PARALLEL.md`         | TE-P, VAE-P, ControlNet-P guides                                                 |
|                         | `docs/user_guide/COMPILE.md`                | torch.compile integration                                                        |
|                         | `docs/user_guide/QUANTIZATION.md`           | Quantization usage guide                                                         |
|                         | `docs/user_guide/OFFLOAD.md`                | CPU offload guide                                                                |
|                         | `docs/user_guide/ATTENTION.md`              | Attention backend configuration                                                  |
|                         | `docs/user_guide/METRICS.md`                | Metrics and evaluation guide                                                     |
|                         | `docs/user_guide/ENV.md`                    | Environment variables reference                                                  |
|                         | `docs/user_guide/LOAD_CONFIGS.md`           | YAML config file loading                                                         |

## 9. Detailed References

Read these only when the current phase needs them:

| Phase | Reference | Read when |
|---|---|---|
| Custom / owned model | [`./references/custom_models.md`](./references/custom_models.md) | **Three entry points**: (a) the model is **not in the diffusers library** — vendor-vs-depend decision, dispatch contracts, `from_pretrained` contract, block-level skip/branch state, CP identity markers, TP fused-FFN rearrangement, CLI, CPU tests; (b) **absorbing a diffusers model into cache-dit** — migration runbook, diffusers-detection flips, name/state-dict compatibility, fold-and-delete patches, drift control; (c) **second-pass optimization of a diffusers model in place** (`_<Model>Pipeline` + fused ops, §15) — class swap, `_NAME` registries, seam selection, fast-math numerics, constant folding, compile traps, acceptance protocol. **Mandatory before the Cache chapter.** |
| Modular pipeline | [`./references/modular_pipeline.md`](./references/modular_pipeline.md) | The model ships only as a diffusers `ModularPipeline` (FLUX.3): core plumbing, which block list to cache, CLI template, CP/TP status, verification checklist. |
| Audio-only model | [`./references/audio.md`](./references/audio.md) | Integrating a TTS / text-to-audio DiT (LongCat-AudioDiT is the worked case): how audio differs from image/video, checkpoint layout for waveform-latent TTS, the Pattern_3 adapter, the T2A CLI writer, the three CP obstacles, the TP sharding pair, the VAE-P N/A rule, and the audio metrics (`si_sdr` / `snr` / `mel_psnr` / `mel_ssim`) with their measured noise floor. |
| Cache | [`./references/cache.md`](./references/cache.md) | Implementing `BlockAdapter`, selecting `ForwardPattern`, handling third-party models, or adding a Normalize Pass (v1 lowering / normalized-v2 recipe). |
| Attention | [`./references/attention.md`](./references/attention.md) | Writing a model-specific attention processor, selecting a backend, using `_dispatch_attention_fn`, or implementing CP attention without duplicate communication. |
| CP | [`./references/cp.md`](./references/cp.md) | Implementing hook-based or hybrid CP, UAA, attention processor patches, or mask permutation fixes. |
| TP | [`./references/tp.md`](./references/tp.md) | Implementing TP planners, `shard_div_attr`, GQA handling, fused QKV, `Replicate()`, or DTensor-unsafe op patches. |
| TE-P | [`./references/tep.md`](./references/tep.md) | Adding or checking text encoder tensor parallelism. |
| VAE-P | [`./references/vaep.md`](./references/vaep.md) | Adding or checking VAE parallel decoding support. |
| CLI | [`./references/cli.md`](./references/cli.md) | Registering `cache_dit.generate` examples and local model path environment variables. |
| Checkpoint loader | [`./references/loader.md`](./references/loader.md) | Adding a `BaseLoader` subclass to convert FP8/fused/renamed checkpoints inside the patched `from_pretrained`; Ideogram 4 is the reference case. |
| Install | [`./references/install.md`](./references/install.md) | Preparing the `cdit` environment, installing editable cache-dit, or deciding whether SVDQuant/CUDA rebuilds are needed. |
| Testing | [`./references/testing.md`](./references/testing.md) | Running baseline, Cache, CP, TP, TE-P, VAE-P, final metrics, and debugging checks; §7.6 holds the acceptance gates of the full matrix. |
| Precision analysis & determinism | [`./references/precision-analysys.md`](./references/precision-analysys.md) | Diffusion precision acceptance (numeric metrics × overall visual semantics × local-diff semantics), PSNR/SSIM traps, generator/VAE/scheduler randomness preconditions, cross-process determinism locks (A/B classification, `torch.compile(options={"deterministic": True})`, Ray worker, compile cache), troubleshooting, steady-state performance verification, and report template. If local `/model-precision-analysis` skill exists it may be loaded, but its analysis must follow this file. |
| Performance matrix | [`./references/perf_matrix.md`](./references/perf_matrix.md) | Benchmarking an already-supported model: row checklist (Tier A 1/2 GPUs default, Tier B 4 GPUs / Tier C 8 GPUs on request), `--parallel-config` degree × world-size mapping and hybrid preflight, command templates, mean/min measurement, audio metrics (`-a1/-a2`, `mel_ssim`/`si_sdr`, the `inf` = bit-identical reading), table conventions, and the modality-agnostic latency\|quality chart template (§8). |
| Model download | [`./references/model_download.md`](./references/model_download.md) | Fetching model weights to `/workspace/dev/vipdev/hf_models/` — ModelScope first (`modelscope-hub` CLI), HF fallback. |
| Pending models RFC | [`./references/rfc_pending_models_v2.md`](./references/rfc_pending_models_v2.md) | Primary pending-model index and entry point for RFC model-support work; concise status/table for newly found and carried-over unsupported models, closed entries, and links to v1 historical detail. The older [`./references/rfc_pending_models.md`](./references/rfc_pending_models.md) is kept as a historical reference only. |
