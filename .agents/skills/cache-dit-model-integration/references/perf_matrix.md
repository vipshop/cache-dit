# Performance & Accuracy Matrix (acceptance runs)

When to read this: the user wants **speed + accuracy numbers** for a model that is **already
integrated** — "跑一遍全量测试矩阵", "4 卡验收一下", "量化掉多少精度", "和 bf16 比加速比". Routed in
from `../SKILL.md` ROUTE FIRST.

Stop and go back to `../SKILL.md` GATE CHECK if the model still has no `BlockAdapter`, no
`cdit.generate` example, or no CP/TP planner — that is an **integration** task, and its per-phase
numbers live in `./testing.md`.

量化行的类型选择、`--quantize-config exclude_layers=` / precision plan / observer 的用法，以及"精度掉了是量化还是接入的锅"这类归因，都去 `cache-dit-quantization`；本文件只规定跑哪些行、怎么出数、门槛多少。

Run order (do not reorder):

1. `./perf_analysis.md` — FLOPs budget (attention vs GEMM share). It decides **in advance** which
   optimizations can pay off, so a flat fp8 number later is not misdiagnosed as an integration bug.
   An attention-dominated model additionally needs the `--attn-config type=ffpa_fp8` / `ffpa_fp4` rows (§1 note),
   because GEMM-only quantization is capped by its GEMM share.
2. Tier A 1-GPU rows, starting with the baseline **and** the determinism baseline (§2).
3. Tier A 2-GPU rows.
4. Conclusions + a recommended entry (not just a row list) — §7.
5. Tier B (4 GPUs) / Tier C (8 GPUs) — **only when the user explicitly asks for them**.

## 1. Scope tiers — 1/2 GPUs by default

| Tier | GPUs | When | Distribution |
|---|---|---|---|
| **A** | 1 and 2 | **Default, always.** Every model-support task ends with a Tier A table. | single card (no `--parallel-config`), `--parallel-config tp=2`, `--parallel-config ulysses=2` |
| **B** | 4 | Only when the user asks to extend to 4 cards. | `tp=4`, `ulysses=4`, hybrid TP2+CP2 (`--parallel-config 'tp=2,ulysses=2'`) |
| **C** | 8 | Only when the user asks to extend to 8 cards. | `tp=8`, `ulysses=8`, hybrid TP2+CP4 (`--parallel-config 'tp=2,ulysses=4'`) / TP4+CP2 (`'tp=4,ulysses=2'`), optional USP+TP (`'ulysses=2,ring=2,tp=2'`) |

Rules:

- **Never open Tier B/C on your own.** An 8-card video row costs hours; the user decides.
- A machine with a single card still produces a valid Tier A table: drop the 2-GPU rows and say so
  in the caption.
- 4 cards **cannot** run TP2+CP4 (that needs 8 processes). On 4 cards `CP4` is pure Ulysses
  (`--parallel-config 'ulysses=4'`), and the only hybrid layout is TP2+CP2.
- On 4 cards `--parallel-config ulysses=2,tp=2` and `--parallel-config tp=2,ulysses=2` are the
  **same** layout (U2×T2) — run one of them, not both; the degree of each axis is all that matters.
- Card assignment: 1–2 GPU rows use the cache-dit cards assigned by the user (this workspace: 4 and
  5); Tier B/C need more cards, so use the block the user assigns. **Within one table, every row
  must run on the same physical cards** — cross-tier comparison inherits clock/temperature noise.

### Tier A checklist (1/2 GPUs)

| | Configuration | tag | flags | expected outcome |
|---|---|---|---|---|
| [ ] | single-GPU bf16 reference | `U1_C0_Q0_NONE_a` / `_b` | – | the reference itself; run it **twice** for the determinism baseline (§2) |
| [ ] | single-GPU + compile | `U1_C1_Q0_NONE` | `--compile-config 'transformer'` | ≈30 dB (bf16 is not bit-exact under compile) |
| [ ] | cache, default threshold | `U1_C0_Q0_DB` | `--cache-config 'type=DBCache'` | hits > 0 on a 30+ step model; record the real `_R` value |
| [ ] | cache, raised threshold | `U1_C0_Q0_DB_HI` | `--cache-config rdt=<hi>` | required when the default caches 0 steps (distilled models) |
| [ ] | cache raised + compile | `U1_C1_Q0_DB_HI` | `--cache-config rdt=<hi> --compile-config 'transformer'` | fastest cache entry |
| [ ] | single-GPU fp8 + compile | `U1_C1_FP8_NONE` | `--compile-config 'transformer' --quantize-config quant_type=float8_per_row` | ~26 dB |
| [ ] | single-GPU W4A4 + compile | `U1_C1_W4A4_NONE` | `--compile-config 'transformer' --quantize-config quant_type=svdq_nvfp4_r64_dq --svdq-config smooth_strategy=few_shot` (sm_89 → `svdq_int4_r64_dq`) | ~23 dB; add `--quantize-config exclude_layers=` if a gate layer has `min(in, out) < rank` |
| [ ] | layerwise offload (sync) | `U1_C0_Q0_OFF` | `--offload-config 'layerwise'` | **PSNR inf** (bit-exact) |
| [ ] | layerwise offload + async | `U1_C0_Q0_OFFA` | `--offload-config 'layerwise,async_transfer=true'` | inf, and faster than the sync row |
| [ ] | offload + compile | `U1_C1_Q0_OFF` | `--offload-config 'layerwise' --compile-config 'transformer'` | compile-tier drift (≈32 dB), **not** inf |
| [ ] | offload + async + compile | `U1_C1_Q0_OFFA` | `--offload-config 'layerwise,async_transfer=true' --compile-config 'transformer'` | fastest offload entry |
| [ ] | TP2 | `TP2_C0_Q0_NONE` | `--parallel-config 'tp=2'` | ≈30 dB; usually a *memory* win, not a latency win |
| [ ] | TP2 + compile | `TP2_C1_Q0_NONE` | `--parallel-config 'tp=2' --compile-config 'transformer'` | |
| [ ] | CP2 | `U2_C0_Q0_NONE` | `--parallel-config 'ulysses=2'` | ≈30 dB; the real latency lever |
| [ ] | CP2 + compile | `U2_C1_Q0_NONE` | `--parallel-config 'ulysses=2' --compile-config 'transformer'` | |
| [ ] | CP2 + fp8 + compile | `U2_C1_FP8_NONE` | `--parallel-config 'ulysses=2' --compile-config 'transformer' --quantize-config quant_type=float8_per_row` | |
| [ ] | CP2 + W4A4 + compile | `U2_C1_W4A4_NONE` | `--parallel-config 'ulysses=2' --compile-config 'transformer' --quantize-config quant_type=svdq_nvfp4_r64_dq --svdq-config smooth_strategy=few_shot` | |
| [ ] | TE-P (run-only) | `TP2_C0_Q0_TEP` | `--parallel-config 'tp=2,text=true' ` | runs, ≈30 dB |
| [ ] | VAE-P (run-only) | `TP2_C0_Q0_VAEP` | `--parallel-config 'tp=2,vae=true' ` | runs, ≈30 dB |

- TE-P / VAE-P are **run-only** rows (user requirement: 跑通就行): record pass/fail + PSNR/SSIM,
  never quote them as a speedup.
- `--parallel-config text=true` / `--parallel-config vae=true` are **no-ops without a degree key** — `parallelism_config` is
  only built when `--parallel-config` has `ulysses` / `ring` / `tp` greater than 1 (`cli/optimize.py::maybe_apply_optimization`), so always hang
  them under `--parallel-config tp=2`.
- **Attention-dominated models** (long video sequences, see `./perf_analysis.md`): the GEMM-side rows
  above have a hard ceiling of the model's GEMM share. Add two single-GPU rows
  `A1_C1_Q0_ATTN8` (`--attn-config type=ffpa_fp8`) and, if acceptable, `A1_C1_Q0_ATTN4` (`--attn-config type=ffpa_fp4`), each
  ± `--cache-config`. Without them the table under-reports the ceiling by 2× on such models.

### Tier B checklist (4 GPUs, on request)

| | Configuration | tag | flags |
|---|---|---|---|
| [ ] | TP4 | `TP4_C0_Q0_NONE` | `--parallel-config 'tp=4'` |
| [ ] | TP4 + compile | `TP4_C1_Q0_NONE` | `--parallel-config 'tp=4' --compile-config 'transformer'` |
| [ ] | CP4 | `U4_C0_Q0_NONE` | `--parallel-config 'ulysses=4'` |
| [ ] | CP4 + compile | `U4_C1_Q0_NONE` | `--parallel-config 'ulysses=4' --compile-config 'transformer'` |
| [ ] | CP4 + cache | `U4_C0_Q0_DB` | `--parallel-config 'ulysses=4' --cache-config 'type=DBCache'` |
| [ ] | **TP2 + CP2 (Ulysses)** | `U2T2_C0_Q0_NONE` | `--parallel-config 'ulysses=2,tp=2'` |
| [ ] | TP2 + CP2 + compile | `U2T2_C1_Q0_NONE` | `--parallel-config 'ulysses=2,tp=2' --compile-config 'transformer'` |
| [ ] | TP2 + CP2 + fp8 + compile | `U2T2_C1_FP8_NONE` | `--parallel-config 'ulysses=2,tp=2' --compile-config 'transformer' --quantize-config quant_type=float8_per_row` |

### Tier C checklist (8 GPUs, on request)

| | Configuration | tag | flags |
|---|---|---|---|
| [ ] | TP8 | `TP8_C0_Q0_NONE` | `--parallel-config 'tp=8'` |
| [ ] | TP8 + compile | `TP8_C1_Q0_NONE` | `--parallel-config 'tp=8' --compile-config 'transformer'` |
| [ ] | CP8 | `U8_C0_Q0_NONE` | `--parallel-config 'ulysses=8'` |
| [ ] | CP8 + compile | `U8_C1_Q0_NONE` | `--parallel-config 'ulysses=8' --compile-config 'transformer'` |
| [ ] | CP8 + cache | `U8_C0_Q0_DB` | `--parallel-config 'ulysses=8' --cache-config 'type=DBCache'` |
| [ ] | **TP2 + CP4** | `U4T2_C0_Q0_NONE` | `--parallel-config 'ulysses=4,tp=2'` |
| [ ] | TP2 + CP4 + compile | `U4T2_C1_Q0_NONE` | `--parallel-config 'ulysses=4,tp=2' --compile-config 'transformer'` |
| [ ] | **TP4 + CP2** | `T4U2_C0_Q0_NONE` | `--parallel-config 'tp=4,ulysses=2'` |
| [ ] | TP4 + CP2 + compile | `T4U2_C1_Q0_NONE` | `--parallel-config 'tp=4,ulysses=2' --compile-config 'transformer'` |
| [ ] | TP2 + CP4 + fp8 + compile | `U4T2_C1_FP8_NONE` | `--parallel-config 'ulysses=4,tp=2' --compile-config 'transformer' --quantize-config quant_type=float8_per_row` |
| [ ] | optional: USP+TP | `U2R2T2_C0_Q0_NONE` | `--parallel-config 'ulysses=2,ring=2,tp=2'` (8 ranks only) |

## 2. Fixed conditions — every row must share them

- **Same workload**: identical resolution / frames / steps / seed across all rows. Video models:
  open with a small size, then run the acceptance table at the official size.
- **Timing**: `--warmup 2 --repeat 2`; quote only `- Inference Time: X.XXs`, which is the mean over
  `--repeat` (`cli/registers.py::ModelAdapter.summary`). Compile cost is paid once during warmup, so
  a compiled row measured without warmup is garbage.
- Flag disambiguation — these three are different things:
  - `--warmup N` / `--repeat N`: **timing** warmup / repeats.
  - `--cache-config ws=...`: **cache** warmup steps.
  - `--warmup-steps`: inference steps used inside each warmup run.
- **One reference for everything**: the single-GPU bf16 output of the same seed (`U1_C0_Q0_NONE_a`).
  Every row's PSNR/SSIM is computed against it, never against another accelerated row. If that row
  does not fit on one card, read the offload block at the end of this section before shrinking
  anything.
- **Determinism baseline first**: run the single-GPU bf16 row twice under two different tags
  (`U1_C0_Q0_NONE_a`, `U1_C0_Q0_NONE_b` — same tag twice would overwrite the artifact) and compare.
  - `PSNR = inf` → the model is deterministic. Then **any non-quantized, non-cache row** (bf16
    parallel / compile / offload+compile) below ~25 dB mean is an integration bug, not drift;
    quantization and cache rows are judged against their own tiers (`./testing.md` §7.6) and are
    expected to land far lower.
  - otherwise (some models are run-to-run unstable, e.g. Triton autotune over reductions) →
    record `baseline run-to-run = X dB` in the caption and judge every other row relative to it.
- `--track-memory` is on by default in the template below: it gives `- Memory Usage: X.XXGiB`, worth
  a caption note for TP/offload rows (their whole point is memory). Drop it if you do not need it.

**When the single-GPU bf16 reference does not fit on one card** (MiniMax-H3-class models: 60 GiB+
transformers, joint video+audio where the AdaLN tables alone can be a third of the weights):

- **Never shrink the workload to make the baseline fit** (smaller resolution / fewer steps / shorter
  clip). The reference defines the workload; changing it silently invalidates every gate and every
  comparison against previously published tables. Keep the workload and change the *memory strategy
  of the reference row only*.
- `--offload-config 'layerwise'` is the general answer: it streams the
  transformer block by block from pinned host memory. The reference row then reads "single-GPU bf16 +
  layerwise offload" and every other row is compared against **that** row's artifact. Its per-block
  host-to-device copy makes it slower than a resident run, so the speedup column is now relative to an
  offloaded baseline — the caption has to say so, otherwise the table reads as if offload were free.
- `--offload-config adaln_host` is the better first attempt for this class of model: it keeps the
  attention/FFN weights resident and streams **only** the `adaln_proj` modulation tables from a
  pinned host mirror (text encoder on the full layerwise path). MiniMax-H3 is the reference case —
  24 GiB of its 62 GiB are AdaLN tables, so streaming just those is far less traffic than moving the
  whole transformer every step. Constraints: mutually exclusive with the
  `--offload-config cpu_offload` / `sequential_cpu_offload` / `layerwise` modes; rejected with
  `--offload-config device_map`; and the `full_graph=true` / `cuda_graph=true` compile options are
  rejected while the tables actually stream (each
  per-block copy is a graph break, so `--compile-config 'transformer'` still works but pays a smaller speedup).
- Under transformer quantization (`--quantize-config` with a transformer key) or `--parallel-config tp=2` the AdaLN tables are **not** streamed (quantized weights fit;
  a sharded table is a DTensor the host mirror cannot rebind per tensor) — only the text encoder
  streams, so the flag composes with those runs but then buys no transformer memory.
- Keep `--track-memory` on for both the crashed resident run and the offloaded one: the caption should
  carry the actual peak (`- Memory Usage: X.XXGiB`), which is what tells the next person whether TP2
  is mandatory or merely nice to have.
- Quantization for the same class of model: keep the modulation tables out of it
  (`--quantize-config exclude_layers=adaln_proj+norm_out`), since their error is shared by every token at
  every step and accumulates coherently over the trajectory.

## 3. Distributed size mapping and preflight

`--parallel-config` takes the real degree of each axis (`ulysses`, `ring`, `tp`; default 1) and
`cli/optimize.py::_prepare_distributed_size()` passes them to the mesh; their product must equal the
process count. There is no `--parallel` type table:

| axes | ws=2 | ws=4 | ws=8 | notes |
|---|---|---|---|---|
| `tp=T` | T2 | T4 | T8 | shards weights; all-gather in every block |
| `ulysses=U` | U2 | U4 | U8 | CP; the latency lever |
| `ring=R` | R2 | R4 | R8 | CP; rotates KV, fp32 by default |
| `ulysses=U,ring=R` | U1×R2 | U2×R2 | U4×R2 | USP (Ulysses + Ring) |
| `ulysses=U,tp=T` | U1×T2 | U2×T2 | U4×T2 | order is irrelevant, only the degrees matter |
| `ring=R,tp=T` | R1×T2 | R2×T2 | R4×T2 | |
| `ulysses=2,ring=2,tp=2` | — | — | U2×R2×T2 | product must equal 8 |

An axis whose degree is 1 is not built (inactive axes stay `None`). A lone degree of 1
(`--parallel-config tp=1`) still initializes a process group, so only use it under
`torchrun --nproc_per_node=1`; a plain single-card run passes no parallel flag at all.

Preflight before blaming a crash on the integration:

1. `ulysses_size * tp_size == world_size` — an odd card count cannot form a hybrid layout
   (ws=5 → 2×2=4 ≠ 5).
2. `heads % tp_size == 0` — TP itself must shard the heads evenly (a model may raise here before any
   hybrid check).
3. **Post-TP head divisibility**: CP runs before TP and Ulysses shards heads, so the hybrid
   constraint is `(heads // tp_size) % ulysses_size == 0`. Model planners enforce it and raise with
   a suggestion (MiniMax-H3, Kandinsky 6.0). 56 heads → `tp2+cp2` (28), `tp2+cp4` (14), `tp4+cp2`
   (14) all work; 12 heads → **neither** 8-card hybrid works, so record that combination as
   "unsupported by model shape", not as a bug.
4. If (3) fails, `--parallel-config ulysses_anything=true` is the escape hatch — unless the model rejects UAA
   outright (Kandinsky 6.0 raises `NotImplementedError`, and it also refuses Ring CP entirely), in
   which case the combination is simply not supported.
5. The model must have **both** a CP planner and a TP planner registered; with only one, hybrid is
   unavailable (it will not silently degrade).

Reference scale-out direction (8×L20, FLUX.2-dev, `docs/user_guide/HYBRID_PARALLEL.md`): TP8
21.37 s → Ulysses-4-TP-2 **15.21 s** (1.40×), Ulysses-2-TP-4 17.98 s, USP-2-2-TP-2 16.06 s. On 4
cards (LTX-2): TP4 143.49 s → Ulysses-2-TP-2 **110.95 s** (1.29×). So the expectation for Tier B/C is
"hybrid beats the pure-TP layout it replaces" — a hybrid row that loses to pure TP is worth a
second look at preflight (1)/(3) and at whether all-gathers dominate at that sequence length.

## 4. Command template

Tag scheme: `<parallel>_<compile>_<quant>_<variant>`, e.g. `U2_C1_FP8_NONE`, `U1_C0_Q0_DB_HI`,
`U4T2_C1_Q0_NONE`. Slot 4 carries the non-quantization variant: `NONE`, `DB` / `DB_HI` (cache),
`OFF` / `OFFA` (offload, ± async), `TEP` / `VAEP` (run-only), `ATTN8` / `ATTN4` (attention backend).
The **file/dir name must be the tag** — §6 builds the table from those names.

```bash
export TASK=perf_MYMODEL_1024x1024x1     # task dir; avoid <angle brackets>, they are shell operators
export MODEL=MYMODEL                     # the cdit.generate registered model name, e.g. flux2
export SEED=42
export EXT=png                           # video models: mp4
export LAYOUT=dir                        # image 1-vs-N mode: dir; video/flat: file
export CUDA_VISIBLE_DEVICES=4            # 1 GPU; 2-GPU block below re-exports 4,5
mkdir -p .tmp/$TASK

NPROC=1

run() {                                  # run <tag> [extra args...]
  local tag=$1; shift
  local out
  if [ "$LAYOUT" = "dir" ]; then
    mkdir -p ".tmp/$TASK/$tag"
    out=".tmp/$TASK/$tag/out.$EXT"
  else
    out=".tmp/$TASK/$tag.$EXT"
  fi
  local launcher=(python3 -m)
  if [ "$NPROC" -gt 1 ]; then
    launcher=(torchrun --nproc_per_node=$NPROC -m)
  fi
  "${launcher[@]}" cache_dit.generate "$MODEL" --sampling-config "seed=$SEED" \
    --warmup 2 --repeat 2 --track-memory --summary \
    --save-path "$out" "$@" > ".tmp/$TASK/$tag.log" 2>&1
  printf '%s %s %s\n' "$tag" \
    "$(grep -o 'Inference Time: [0-9.]*s' ".tmp/$TASK/$tag.log" | tail -1)" \
    "$(grep -o 'Memory Usage: [0-9.]*GiB' ".tmp/$TASK/$tag.log" | tail -1)" \
    | tee -a ".tmp/$TASK/perf.log"
}
```

Artifact naming — it is what §6 consumes:

- image, automatic 1-vs-N table (`LAYOUT=dir`): `.tmp/$TASK/<tag>/out.png`
- video (`LAYOUT=file`, `EXT=mp4`): `.tmp/$TASK/<tag>.mp4`
- single-pair image comparison: `LAYOUT=file`, `EXT=png` → `.tmp/$TASK/<tag>.png`, then use `-i1/-i2`

Tier A:

```bash
run U1_C0_Q0_NONE_a                                           # reference, run 1
run U1_C0_Q0_NONE_b                                           # reference, run 2 (determinism, §2)
run U1_C1_Q0_NONE            --compile-config 'transformer'
run U1_C0_Q0_DB --cache-config 'type=DBCache' # read the effective _R from the tag
run U1_C0_Q0_DB_HI --cache-config 'type=DBCache,rdt=0.20' # distilled models need the raised one
run U1_C1_Q0_DB_HI --cache-config 'type=DBCache,rdt=0.20' --compile-config 'transformer'
run U1_C1_FP8_NONE --compile-config 'transformer' --quantize-config quant_type=float8_per_row
run U1_C1_W4A4_NONE --compile-config 'transformer' --quantize-config quant_type=svdq_nvfp4_r64_dq --svdq-config smooth_strategy=few_shot
run U1_C0_Q0_OFF             --offload-config 'layerwise'
run U1_C0_Q0_OFFA            --offload-config 'layerwise,async_transfer=true'
run U1_C1_Q0_OFF             --offload-config 'layerwise' --compile-config 'transformer'
run U1_C1_Q0_OFFA            --offload-config 'layerwise,async_transfer=true' --compile-config 'transformer'
# attention-dominated models only (§1 note):
# run A1_C1_Q0_ATTN8         --compile-config 'transformer' --attn-config type=ffpa_fp8

export CUDA_VISIBLE_DEVICES=4,5
NPROC=2
run TP2_C0_Q0_NONE --parallel-config 'tp=2'
run TP2_C1_Q0_NONE --parallel-config 'tp=2' --compile-config 'transformer'
run U2_C0_Q0_NONE --parallel-config 'ulysses=2'
run U2_C1_Q0_NONE --parallel-config 'ulysses=2' --compile-config 'transformer'
run U2_C1_FP8_NONE --parallel-config 'ulysses=2' --compile-config 'transformer' --quantize-config quant_type=float8_per_row
run U2_C1_W4A4_NONE --parallel-config 'ulysses=2' --compile-config 'transformer' --quantize-config quant_type=svdq_nvfp4_r64_dq --svdq-config smooth_strategy=few_shot
run TP2_C0_Q0_TEP --parallel-config 'tp=2,text=true' # run-only
run TP2_C0_Q0_VAEP --parallel-config 'tp=2,vae=true' # run-only
```

Notes on the quantization flags:

- `--svdq-config smooth_strategy=few_shot` matters on pixel-space / few-shot-calibrated models — the
  default `identity` can garble the image while PSNR still reads ~28 (SKILL.md pitfall #11).
- **Check the gate layers first**: `svdq_*_r64_dq` aborts with `rank 64 exceeds the maximum
  supported rank 32` on a `Linear` whose `min(in, out) < rank`. DFR needs
  `--quantize-config exclude_layers=to_gate_logits`; any model with a similar `heads`-sized gate needs its
  own exclusion list. This is per-model, so it cannot be baked into the template.
- `fp8_per_row` only pays off together with `--compile-config 'transformer'`; measuring it eager is a wasted row.
- sm_89 cards (L20/L40S) → `svdq_int4_r64_dq`; sm_120 (RTX PRO 5000) → `svdq_nvfp4_r64_dq`.

Tier B (4 GPUs):

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3     # use the block the user assigned
NPROC=4
run TP4_C0_Q0_NONE --parallel-config 'tp=4'
run TP4_C1_Q0_NONE --parallel-config 'tp=4' --compile-config 'transformer'
run U4_C0_Q0_NONE --parallel-config 'ulysses=4'
run U4_C1_Q0_NONE --parallel-config 'ulysses=4' --compile-config 'transformer'
run U4_C0_Q0_DB --parallel-config 'ulysses=4' --cache-config 'type=DBCache'
run U2T2_C0_Q0_NONE --parallel-config 'ulysses=2,tp=2'
run U2T2_C1_Q0_NONE --parallel-config 'ulysses=2,tp=2' --compile-config 'transformer'
run U2T2_C1_FP8_NONE --parallel-config 'ulysses=2,tp=2' --compile-config 'transformer' --quantize-config quant_type=float8_per_row
```

Tier C (8 GPUs):

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NPROC=8
run TP8_C0_Q0_NONE --parallel-config 'tp=8'
run TP8_C1_Q0_NONE --parallel-config 'tp=8' --compile-config 'transformer'
run U8_C0_Q0_NONE --parallel-config 'ulysses=8'
run U8_C1_Q0_NONE --parallel-config 'ulysses=8' --compile-config 'transformer'
run U8_C0_Q0_DB --parallel-config 'ulysses=8' --cache-config 'type=DBCache'
run U4T2_C0_Q0_NONE --parallel-config 'ulysses=4,tp=2' # TP2 + CP4
run U4T2_C1_Q0_NONE --parallel-config 'ulysses=4,tp=2' --compile-config 'transformer'
run T4U2_C0_Q0_NONE --parallel-config 'tp=4,ulysses=2' # TP4 + CP2
run T4U2_C1_Q0_NONE --parallel-config 'tp=4,ulysses=2' --compile-config 'transformer'
run U4T2_C1_FP8_NONE --parallel-config 'ulysses=4,tp=2' --compile-config 'transformer' --quantize-config quant_type=float8_per_row
run U2R2T2_C0_Q0_NONE --parallel-config 'ulysses=2,ring=2,tp=2' # optional
```

## 5. Table template

Authoritative acceptance table (PSNR/SSIM in **mean / min**). The integration-phase short table in
`./testing.md` §7.5 is a different, coarser shape — do not mix the two. Rows below are written
human-readably; the `<tag>` from §1/§4 is only the artifact name that ties a row to its file and to
its line in `perf.log`.

| Configuration | Inference | Speedup | PSNR mean/min | SSIM mean/min |
|---|---|---|---|---|
| single-GPU bf16 (reference) | – | 1.00× | – | – |
| single-GPU + compile | | | | |
| single-GPU + cache (thr=R, hits=n/N) | | | | |
| single-GPU + cache (thr=R_hi, hits=n/N) | | | | |
| single-GPU + cache (thr=R_hi) + compile | | | | |
| TP2 | | | | |
| TP2 + compile | | | | |
| CP2 | | | | |
| CP2 + compile | | | | |
| single-GPU + fp8_per_row + compile | | | | |
| single-GPU + W4A4 + compile | | | | |
| CP2 + fp8_per_row + compile | | | | |
| CP2 + W4A4 + compile | | | | |
| single-GPU + layerwise offload | | | inf | 1.000 |
| single-GPU + offload + async transfer | | | inf | 1.000 |
| single-GPU + offload + compile | | | | |
| single-GPU + offload + async + compile | | | | |
| TP2 + TE-P (run-only) | | – | | |
| TP2 + VAE-P (run-only) | | – | | |

Tier B/C tables are the same columns with the rows from §1 (B: TP4 / CP4 / TP2+CP2; C: TP8 / CP8 /
TP2+CP4 / TP4+CP2, plus the optional USP+TP row). Keep them in a separate table — a 4-card row must
not be mixed into a 1/2-card baseline table.

If the model does not fit on one card, the first row becomes `single-GPU bf16 + layerwise offload`
(or `+ --offload-config adaln_host`) instead of the plain bf16 row — see §2 for which switch to pick and
what it does to the speedup column.

No filled example table here on purpose: a set of numbers belongs to one model, one schedule and one
card count, and reusing them as "the expected level" is how wrong conclusions start. The caption of
a finished table must still carry:

- the workload (resolution / frames / steps), the card count and the layout (`tp2`, `u2`, `u2t2`, ...);
- the flags that changed behaviour: excluded quant layers, `--svdq-config smooth_strategy=`, `--parallel-config ulysses_anything=true`,
  effective cache threshold;
- the determinism baseline (`inf` or `X dB`) — it sets the floor for every other row;
- whether offload was a win or a loss **on this hardware**: on a card that already holds the weights
  it is a negative result that exists to prove correctness, and that has to be said out loud.

The figure that ships next to this table (PR body, report) is specified in §8 — latency | quality
panels, same row order, reproducibility colour-coded.

## 6. Measuring: mean, min, auto table, and audio

**Mean** (both metrics, always both):

```bash
# video: one file per tag (single pair → -v1/-v2)
cache-dit-metrics psnr ssim --summary \
  -vd .tmp/$TASK -rv .tmp/$TASK/U1_C0_Q0_NONE_a.mp4

# images: one directory per tag, same basename inside (single pair → -i1/-i2)
cache-dit-metrics psnr ssim --summary \
  -d .tmp/$TASK -r .tmp/$TASK/U1_C0_Q0_NONE_a
```

**Auto table with speedup** (image directory layout; needs `perf.log` lines that contain *both* the
tag and `Inference Time:` — the `run()` helper above writes exactly that):

```bash
cache-dit-metrics psnr ssim --summary --cal-speedup -table \
  -plog .tmp/$TASK/perf.log -ptags "Inference Time" \
  -d .tmp/$TASK -r .tmp/$TASK/U1_C0_Q0_NONE_a
```

- `-table` sorts rows by metric value, not by the matrix's logical order — re-order before pasting.
- In video mode the logged label carries the `.mp4` basename while `perf.log` carries the tag, so
  the perf column does not bind: fill the video table by hand (or join `perf.log` with awk).

**Audio / TTS** (`si_sdr`, `snr`, `mel_psnr`, `mel_ssim`) — same `--summary`, different input flags:

```bash
# single pair: `-a1` is always the reference
cache-dit-metrics si_sdr mel_psnr mel_ssim --summary \
  -a1 .tmp/$TASK/U1_C0_Q0_NONE.wav -a2 .tmp/$TASK/U1_C1_Q0_NONE.wav

# directory pair: recursive *.wav / *.flac, paired by identical basename, mean over pairs
cache-dit-metrics mel_ssim si_sdr --summary -a1 .tmp/$TASK/ref -a2 .tmp/$TASK/tags
```

- `si_sdr` / `snr` are waveform-domain, `mel_psnr` / `mel_ssim` are log-mel spectrogram. Quote
  **`mel_ssim` + `si_sdr`** as the pair: a phase flip or a half-sample shift destroys a waveform
  metric while the audio sounds identical, and SI-SDR alone reads "same content, different sample"
  as a total loss.
- `si_sdr` is **not symmetric** — `-a1` is the target, so the single-GPU run always sits there. A
  swapped pair reports a different number without any error, which is the kind of mistake that only
  shows up when two rows of the table disagree with each other.
- `inf` means something different here: the two waveforms are **bit-identical** — `si_sdr`, `snr` and
  `mel_psnr` all divide by a zero residual (an all-identical directory prints `inf`), while
  `mel_ssim` saturates at `1.000`. So for audio `inf` **is** the determinism proof, not "the option
  was skipped". `inf` pairs carry no information, so they are dropped from the mean but still counted
  in `Num:`.
- There is no `--cal-speedup -table` path for audio (the auto table only walks the image/video
  directory layout): read the four `--summary` lines and paste the numbers into the §5 table, then
  drive §8's renderer from the JSON rows.
- Multichannel is mixed to mono, mismatched sample rates are rejected (`sf.read` per side, so 44.1 kHz
  vs 48 kHz raises instead of quietly resampling), and lengths are aligned to the shorter waveform —
  a truncated tail does not turn into a fake regression.
- Gates and their rationale are in `./audio.md` §6 (distilled/TTS models: mel SSIM ≥ 0.70 plus the
  same-configuration rerun; a chaotic sampler makes PSNR/QSNR-style gates meaningless).

**Min** (worst frame / worst prompt — the column that exposes localized corruption):

```python
import cv2
from cache_dit.metrics.metrics import compute_psnr_file, compute_ssim_file

def frames(path):
  cap, out = cv2.VideoCapture(path), []
  while True:
    ok, frame = cap.read()
    if not ok:
      break
    out.append(frame)
  cap.release()
  return out

ref = frames(".tmp/$TASK/U1_C0_Q0_NONE_a.mp4")
for tag in ["U2_C0_Q0_NONE", "U2_C1_FP8_NONE"]:
  pairs = list(zip(ref, frames(f".tmp/$TASK/{tag}.mp4")))
  psnr = [compute_psnr_file(a, b) for a, b in pairs]
  ssim = [compute_ssim_file(a, b) for a, b in pairs]
  print(f"{tag}: PSNR {sum(psnr) / len(psnr):.2f} / {min(psnr):.2f} | "
        f"SSIM {sum(ssim) / len(ssim):.3f} / {min(ssim):.3f}")
```

- Image models: the same loop over prompts instead of frames (one image per prompt).
- Bit-exact rows print `inf`; that is the intended reading, not a bug in the script.
- mp4 is re-encoded (H.264), which adds its own noise to every frame. For quantization tiers where
  you need to attribute a 1–2 dB loss, dump PNG frames and compare frame directories instead.

**Where the numbers in the caption come from**

- Effective cache threshold: the `- Optimization:` line's tag carries `_R<threshold>`
  (`DBCacheConfig.strify()`); `--cache-config rdt=...` left at its default is replaced by the
  model's own preset when that model ships one, so never write "0.12" from memory.
- Cache hits: `--summary` logs `Cache Steps and Residual Diffs Statistics: <cls>, Executed Steps: N`
  plus a `| Cache Steps | ... |` row; the tag also ends with `_S<hits>`.
- Counts differ by mode: image mode prints `Num:` = **total pairs including** the ones skipped as
  `inf` (the mean itself is over valid pairs only), video mode prints `Frames:` = non-`inf` frames
  only. The two `n` values are not interchangeable.

## 7. How to write the table (conventions)

- **Speed and accuracy always pair up.** A row with time but no PSNR/SSIM is not a result.
- PSNR gets `mean / min`; the `min` is what exposes a locally broken frame or prompt.
- bf16 parallel/compile is **not** bit-exact: ≈30 dB (lower bound 28) is normal drift once the
  determinism baseline passes. A `min` collapsing while the mean looks fine means localized
  corruption, not drift.
- Quantization degrades by tier — quote the tier's expectation, not a single global threshold
  (gates: `./testing.md` §7.6).
- **Cache needs two rows**: the default threshold and a raised one, each with its hit count. A
  distilled model can hit 0 steps at the default, and "cache gives 1.00×" is then a wrong reading.
- **Offload needs two rows** (sync + `--layerwise-async-transfer`); async must be on for the shipped
  recommendation. Offload without compile is bit-exact (`inf`) — that is its correctness proof;
  offload + compile is *not* bit-exact, judge it against the compile tier. On a model whose reference
  row already runs under offload (§2), these rows stop being extras: the baseline *is* an offload row,
  so the caption must state that and the speedups are relative to it.
- Write the per-model pitfalls into the caption (excluded quant layers, required `--svdq-config smooth_strategy=`,
  UAA requirement, hybrid head divisibility). A number that needs a hidden flag is a trap for the
  next person.
- End with a **recommended entry** and the reason: "at equal speed pick the higher quality"
  (CP2 + fp8 + compile over svdq), "TP only if the weights do not fit", "offload only under VRAM
  pressure". A bare table without a verdict is not finished.
- Tier B/C tables get their own caption stating GPUs, layout, and the layout preflight result (§3),
  plus one line on whether hybrid beat the pure-TP layout it replaced.
- Keep the artifacts and `perf.log` under `.tmp/$TASK` and name the directory in the caption —
  the numbers are only auditable if the run is findable.

## 8. Chart template — latency | quality panels

The table (§5) stays authoritative; the figure is the one-glance artifact for the PR body or the
report. A screenshot of a bar chart says "I ran the matrix" much faster than 20 table rows, and it is
what reviewers look at first.

**This template is modality-agnostic — image, video and audio all use it.** The two panels, the row
order, the reproducibility hatch code and the caption rules are identical; only the knobs in the
table at the end of the rules change. Do not invent a different chart shape per modality (a video
3-panel with FPS, or an audio waveform strip): the value of the template is that two runs of any model
are readable side by side.

**Style reference: [`perf_chart_example.png`](./perf_chart_example.png)** — a real 18-row run
(FastH3 4-step, 1/2/4 cards) kept in this directory as the target look: per-configuration hues,
hatch for reproducibility / below-gate, 9.5pt framed legends, dashed-line labels moved to the top.
Read it before drawing; do not commit your own run's PNG here (that one goes to `pr-assets`, rule 9).

**The rules that make the style work** (deviating from them is what turns it into decoration):

1. **Two panels, one shared y axis**, rows in the *table's* order with the single-GPU reference on
   top. Never sort by metric value — the eye compares a row against its `+ compile` / `CP2` sibling,
   and shuffled rows destroy that.
2. **Left = latency**, one unit for all rows, dashed vertical line at the reference plus an inline
   `0.26s (1.00×)` per bar. Speedup lives in the label, not in a third panel: two panels of *different
   units* is what makes hand-drawn figures unreadable.
3. **Right = exactly one quality metric**, acceptance gate as a dashed vertical line, value inline,
   pass/fail carried by a **hatch** (rule 5). Image/video default to **PSNR (dB, gate 30)**; audio
   defaults to **mel SSIM (gate 0.70, `./audio.md` §6)**. When the *other* metric is the one that
   decides (SSIM for a low-threshold cache, SI-SDR for a chaotic sampler), plot that one instead of
   adding a third panel — the rest belongs in the table.
4. **Bar colour = the configuration, one distinct hue per row, and the same hue in both panels.**
   A monochrome figure (everything teal, or pass-verdict-dark vs fail-verdict-orange) makes 18 rows
   unreadable: a reviewer cannot follow "which bar is CP4+compile" from the left panel to the right.
   Use a categorical palette with real separation — deep blue, purple, teal, magenta, indigo, violet,
   cyan, rust, slate, olive — assign by row index, and never reuse a hue on adjacent rows (they are
   compared against each other). Warm accents are allowed, but not as the only family: an all-orange
   or all-teal chart is exactly what this rule exists to prevent.
5. **Semantics that used to ride on colour move to hatching**, so colour stays free for identity:
   left `///` = not bit-reproducible (`compile-style`: a new process gives a different sample);
   right `///` = below the acceptance gate. Hatch is chosen over an outline because a 1pt outline
   disappears when the PNG is scaled into a review comment, while the stripes stay visible; the cost
   is that the legend swatch must itself be hatched, otherwise the two entries look identical.
   Outlines are the fallback if the palette ever gets busy enough for stripes to read as noise.
6. Title = `model | workload | hardware` (`10 s / 8 steps / bf16 | PRO 5000`), footnote = palette +
   outline + palette legend, and the markdown caption above/below the image still carries what §5 demands (flags,
   determinism floor, offload verdict, recommended entry).
7. **The legend must survive the PR thumbnail.** The figure is read at ~200-400px wide inside a
   review comment, so a 7pt frameless legend is unreadable. Rules: legend text **≥ 9.5pt**, framed
   (`frameon=True`, `framealpha≈0.94`, light grey edge) so it stays legible over a bar, larger swatches
   (`handlelength=2.0`, `handleheight=1.3`), and `dpi=150` on save. Put it in the **bottom-right** of
   each panel and move the dashed-line labels (`reference`, `gate 30`) to the **top** of the axes —
   otherwise the legend covers them, which is the classic collision in this template. Inline value
   labels also get a white backing box (`bbox=dict(facecolor="white", alpha=0.7)`), because the
   dashed reference/gate line otherwise runs straight through `33.8s (1.21×)`.
8. **One figure per card tier.** A 1/2-card figure and a Tier B/C figure are separate images; mixing
   card counts in one y axis makes the 4-card row look "slower than single GPU" for the wrong reason.
9. **Only the per-modality knobs change** (table below); everything else is shared. Audio has no
   frame/prompt `min` column — the pair mean *is* the row, and a chaotic sampler needs the
   same-configuration rerun as a second row, said out loud in the caption.
10. **Your run's PNG does not get committed** — push it to the repo's `pr-assets` branch
   (`assets/<model>/`, `git add -f` because `*.png` is gitignored) and embed the raw URL in the PR
   body. The single **style-reference** image in this directory (`perf_chart_example.png`) is the one
   exception: it is documentation, not a data artifact, and it should only be replaced when the house
   style itself changes.

| Modality | Latency unit | Right panel | Gate | Numbers come from |
|---|---|---|---|---|
| Image | `ms` per image (`--lat-digits 0` above ~100 ms) | PSNR (dB) | 30 dB (§7) | §6 image dir, optionally `--cal-speedup -table` |
| Video | `ms` per clip (or `s` for long clips) | PSNR (dB) over frames | 30 dB mean, quote `min` in the table | §6 `-vd` + the **Min** frame loop |
| Audio / TTS | `s` per clip | mel SSIM (0–1) | 0.70 (`./audio.md` §6) | §6 `-a1/-a2 --summary`, no auto table |

**Data shape** — one JSON list, `repro: false` marks the compile-style rows:

```json
[
  {"label": "single-GPU bf16 (reference)", "latency": 0.26, "quality": 1.000, "repro": true},
  {"label": "single-GPU + compile",        "latency": 0.09, "quality": 0.877, "repro": false},
  {"label": "TP2",                         "latency": 0.67, "quality": 0.799, "repro": true},
  {"label": "single-GPU + layerwise offload", "latency": 0.82, "quality": 1.000, "repro": true}
]
```

**Renderer** (matplotlib only, ~80 lines — keep it in `.tmp/$TASK`, not in the repo):

```python
"""Render the acceptance chart: latency panel | quality panel, one row per configuration."""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# One hue per configuration (deep blue / purple / teal / magenta ...), never reused on adjacent
# rows; repro and pass/fail are hatches, not colours (see rule 4 and 5).
PALETTE = [
  "#1F4E79", "#5B2C8D", "#0F7B6C", "#C2185B", "#2E7D32", "#6A1B9A",
  "#00838F", "#AD1457", "#283593", "#558B2F", "#4527A0", "#00695C",
  "#BF360C", "#37474F", "#9E9D24", "#0277BD", "#7B1FA2", "#827717",
]
colors = [PALETTE[i % len(PALETTE)] for i in range(len(rows))]
GATE_COLOR = "#d62828"

_parser = argparse.ArgumentParser()
_parser.add_argument("rows", help="JSON list of {label, latency, quality, repro}")
_parser.add_argument("--metric", default="PSNR", help="quality metric name (axis label)")
_parser.add_argument("--gate", type=float, default=None, help="acceptance gate for the metric")
_parser.add_argument("--unit", default="ms", help="latency unit shown on the axis")
_parser.add_argument("--title", default="", help="figure title (model | workload | hardware)")
_parser.add_argument("--digits", type=int, default=3, help="decimals for the quality label")
_parser.add_argument("--lat-digits", type=int, default=2, help="decimals for the latency label")
_parser.add_argument("--out", default="matrix.png")
_args = _parser.parse_args()

rows = json.load(open(_args.rows))
labels = [row["label"] for row in rows]
latency = np.array([row["latency"] for row in rows], dtype=float)
quality = np.array([row["quality"] for row in rows], dtype=float)
repro = np.array([row.get("repro", True) for row in rows], dtype=bool)

ref = latency[0]
y = np.arange(len(rows))[::-1]  # first row on top, like the table

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 0.42 * len(rows) + 1.9), sharey=True)

ax0.barh(y,
         latency,
         color=colors,
         hatch=["///" if not ok else "" for ok in repro],
         edgecolor="white",
         linewidth=0.6)
ax0.axvline(ref, color="#333333", lw=1, ls="--")
ax0.text(ref, y[-1] - 0.62, " reference", fontsize=8, color="#333333")
for yi, value in zip(y, latency):
  ax0.text(value * 1.02, yi, f"{value:.{_args.lat_digits}f}{_args.unit} ({ref / value:.2f}x)",
           va="center", fontsize=8)
ax0.set_yticks(y)
ax0.set_yticklabels(labels, fontsize=9)
ax0.set_xlim(0, latency.max() * 1.45)
ax0.set_xlabel(f"latency ({_args.unit}, mean of N after warmup)")
ax0.set_title(_args.title or "acceptance matrix", fontsize=10)

failing = quality < _args.gate if _args.gate is not None else np.zeros_like(repro)
ax1.barh(y,
         quality,
         color=colors,
         hatch=["///" if f else "" for f in failing],
         edgecolor="white",
         linewidth=0.6)
if _args.gate is not None:
  ax1.axvline(_args.gate, color=GATE_COLOR, lw=1.2, ls="--")
  ax1.text(_args.gate, y[-1] - 0.62, f" gate {_args.gate:g}", fontsize=8, color=GATE_COLOR)
  ax1.set_xlim(0, max(_args.gate, quality.max()) * 1.15)
else:
  ax1.set_xlim(0, quality.max() * 1.15)
for yi, value in zip(y, quality):
  ax1.text(value + ax1.get_xlim()[1] * 0.01, yi, f"{value:.{_args.digits}f}",
           va="center", fontsize=8)
ax1.set_xlabel(f"{_args.metric} vs single-GPU reference")
ax1.set_title("fidelity", fontsize=10)

fig.text(0.5, 0.015,
         f"left: {'green' if repro.any() else ''} = bit-reproducible rerun, "
         f"orange = compile-style (differs per process); right: bar = "
         f"{_args.metric} ({_args.digits} decimals)",
         ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(_args.out, dpi=120)
print(f"saved {_args.out}")
```

```bash
# image / video (the common case): ms + PSNR, gate 30 dB
python perf_chart.py .tmp/$TASK/rows.json --unit ms --metric "PSNR (dB)" --gate 30 \
  --digits 2 --lat-digits 0 \
  --title "Qwen-Image | 1024x1024 / 20 steps / bf16 | PRO 5000" --out .tmp/$TASK/matrix.png

# audio / TTS: seconds + mel SSIM, gate 0.70 (./audio.md §6)
python perf_chart.py .tmp/$TASK/rows.json --unit s --metric "mel SSIM" --gate 0.70 \
  --title "Stable Audio 3 medium | 10 s / 8 steps / bf16 | PRO 5000" --out .tmp/$TASK/matrix.png
```

Combine it with §6's `--cal-speedup` output: paste the *table* into the PR body and upload the
*figure* to `pr-assets`.

Reference image:

![perf_chart_example](./perf_chart_example.png)
