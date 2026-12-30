# GPU CI (`/run-gpu-ci`)

Manual-only GPU end-to-end CI for `cache-dit` on the self-hosted GPU runner. It never runs automatically on `push` or `pull_request`.

## Triggering

- Comment on an **open PR** (outside fenced code blocks):
  - `/run-gpu-ci` — run on default GPUs `0,1`, reusing the existing `gpu-ci` conda env.
  - `/run-gpu-ci --recreate-env` — delete `gpu-ci` and re-clone it from `cdit` before building and testing.
- Or run **Actions → GPU CI → Run workflow** (`workflow_dispatch`):
  - `pr` (optional): PR number to test; leave empty to test `ref`.
  - `ref` (default `main`): branch, tag, or commit SHA used when `pr` is empty.
  - `gpus` (default `0,1`): two distinct physical GPU indices; single-GPU cells use the first, Ulysses 2 cells use both.
  - `recreate_env` (boolean, default `false`): re-clone `gpu-ci` from `cdit`.

**Activation prerequisite:** `issue_comment` and `workflow_dispatch` workflows are only registered and executed by GitHub once `.github/workflows/gpu-ci.yml` exists on the **default branch (`main`)**. After merging, triggering it on other open PRs works without merging their branches.

## Authorization and security model

- **Who can trigger:** `gate` (running on `ubuntu-latest`, never on the self-hosted runner) requires the actor to be in `GPU_CI_ALLOWED_USERS` (default `DefTruth`, extendable via repository variable) **and** have `role_name == admin` via `GET /repos/{owner}/{repo}/collaborators/{user}/permission`. Both checks fail closed.
- **No execution from untrusted triggers:** plain issue comments, bot comments, and non-admin users are skipped silently without starting a self-hosted job (so fork PR authors cannot trigger runs themselves).
- **Fork PRs are allowed by default when an admin triggers them** (`GPU_CI_ALLOW_FORK` defaults to `true`), matching `pr-review-bot`'s policy: the trust anchor is the allowlisted repository admin who explicitly commented `/run-gpu-ci` (after inspecting the PR), never the PR author or other commenters. Fork origin is logged in `gate` and noted in the sticky ack comment. Set `GPU_CI_ALLOW_FORK=false` to disable fork PR runs entirely if desired. As with any self-hosted runner on a public repo, running untrusted code builds executes it on that host, so only admins should trigger PRs they have reviewed (ideally on a dedicated host / non-root runner user).
- **Token separation:**
  - `gate` and `report` run on `ubuntu-latest` with `issues: write` to post/update sticky ack and result comments (marker searches always filter `.user.login == BOT_LOGIN` so another user cannot pre-post a marker to hijack the sticky comment id); `gate` additionally has `pull-requests: read` for `gh pr view`.
  - The `gpu` job on the self-hosted runner has only `permissions: contents: read` and never receives `GH_TOKEN` in its environment. Checkouts use `persist-credentials: false` and an isolated `GIT_CONFIG_GLOBAL`.
- **Trusted scripts vs. tested code:** the `gpu` job does two checkouts:
  - `trusted/`: from the default branch (`main`), sparse checkout of `.github/scripts/gpu-ci` only — `setup_env.sh` and `run_matrix.py` are executed from here so a PR cannot edit pass/fail criteria to make itself green.
  - `repo/`: the exact commit SHA resolved by `gate` (`headRefOid` for PRs, verified with `git rev-parse HEAD == EXPECTED_SHA`), fetched from the base repository (`github.repository`) by 40-char SHA — GitHub exposes fork PR head commits in the base repo's object database via `refs/pull/*` (verified with a real fork PR head `git fetch origin <sha>`), so checkout uses `github.token` on the base repo and does not need cross-repo access to the fork. Used only as the source for `pip install` and submodules.
  - Note: because we build and run the PR's `setup.py` and `src/`, PR code still executes on the runner host during build and inference — that is inherent to self-hosted CI and is why triggers are admin-only.
- **Concurrency:** `gpu` job uses `concurrency.group = cache-dit-gpu-ci` with `cancel-in-progress: false`, so at most one GPU CI run occupies physical GPUs 0 and 1 at a time. A newer trigger supersedes an older *pending* GPU job (`report` then posts `CANCELLED` for the superseded run); running builds are never cancelled mid-way. `gate` is outside the concurrency group so ack comments are not delayed behind a running GPU matrix.

## Environment and CUDA build (`setup_env.sh`)

1. Uses conda from the runner `PATH` (resolves `CONDA_BASE` via `conda info --base`), **explicitly** sourcing `SOURCE_ENV` (default `cdit`, ignoring runner `.env`'s `SOURCE_ENV=cdit-latest`). Never installs/uninstalls into `cdit`.
2. Hard guard: `TARGET_ENV` must match `gpu-ci*` and cannot equal `SOURCE_ENV` or `base` before any `conda create/remove` or `pip uninstall`.
3. Clones `gpu-ci` via `conda create -y -n gpu-ci --clone cdit` when missing or when `recreate_env` is requested.
4. Initializes pinned `csrc/third_party/cutlass` (requires 4.8.1) and `csrc/third_party/spdlog` submodules (shallow `--depth 1`, with an explicit logged fallback to full fetch if the pinned SHA cannot be shallow-fetched).
5. Uninstalls `cache-dit` inside `gpu-ci` using its explicit `bin/python -m pip uninstall -y cache-dit`, then asserts `python -I` (isolated mode: ignores `PYTHONPATH` and cwd) finds `cache_dit` **nowhere** (`find_spec is None`), proving any inherited editable finder pointing at another checkout was removed.
6. Cleans `build/`, `dist/`, `*.egg-info` and in-tree `_C_ops*.so`, then builds and installs **non-editable** with CUDA extension enabled from the tested checkout:
   - `CACHE_DIT_BUILD_CUDA=1`, `CACHE_DIT_CUDA_BUILD_MODE=FAST` (detects `sm_120a` on the configured GPUs), `MAX_JOBS=32`, `CACHE_DIT_NVCC_THREADS=4`, `CUDA_HOME=/usr/local/cuda`.
   - `python -m pip install --no-build-isolation --no-deps --force-reinstall .` with `PYTHONPATH` and `OMP_NUM_THREADS` unset.
   - PyTorch's `cpp_extension` automatically wraps `nvcc` with `ccache` when `ccache` is on `PATH`. After `build/` cleanup, unchanged translation units can be restored from ccache (warm builds take ~10s vs ~190s cold); any edit to a `.cu` source or an included header changes the preprocessed hash and forces real compilation.
7. Self-verifies from a neutral directory with `python -I`: `cache_dit` and `cache_dit._C_ops` both resolve inside `gpu-ci` site-packages, `_C_ops*.so` mtime belongs to this build, `torch.cuda.is_available()` and visible GPU count equals 2. Writes `env-report.txt` (`nvidia-smi` snapshot, paths, versions, build duration).
8. Writes `PYTHON_BIN` to `GITHUB_ENV` for the matrix step. `PYTHONPATH` is unset again before running the matrix; every CLI subprocess runs with `cwd` in an isolated cell directory (not the repo).

## Test matrix

Local model checkpoints under `GPU_CI_HF_MODELS` (default `/workspace/dev/vipshop/hf_models`):
- `FLUX.1-dev` — CLI selector `flux`, `1024×1024`, `28` steps, `seed=0`.
- `Qwen-Image-2.1` — CLI selector `qwen_image_21`, `1024×1024`, `40` steps, `true_cfg_scale=1.0`, `seed=0`.

`--sampling-config` is intentionally not passed so model-specific default height/width/steps and seed stay intact. Common flags: `--model-path <local dir> --warmup 1 --repeat 1 --cache-summary --save-path <abs PNG>`. Each cell gets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, explicit `CUDA_VISIBLE_DEVICES`, and no `PYTHONPATH`.

| Cell (per model) | GPUs (default `0,1`) | Extra CLI flags | Hard gates (in addition to rc=0 and valid PNG) |
|---|---|---|---|
| `baseline` | `0` | (none; bf16) | `Optimization` tag present without `DBCache`/`Ulysses2`/`float8_per_row`; produces reference image with pixel std ≥ 2.0 |
| `ulysses2_baseline` | `0,1` | `--parallel-config 'ulysses=2'` | `C0` tag with `Ulysses2`; no `DBCache`/`float8_per_row`; PNG size matches 1-GPU baseline; vs `baseline`: PSNR ≥ 20 dB, SSIM ≥ 0.85 |
| `cache` | `0` | `--cache-config 'DBCache'` | `C0` tag with `DBCache`; rank-0 `Cache Steps` > 0; vs `baseline`: PSNR ≥ 24 dB, SSIM ≥ 0.85 |
| `fp8_compile` | `0` | `--quantize-config 'float8_per_row,backend=torchao' --compile-config 'transformer'` | `C1` tag with `float8_per_row`; compile log line present; vs `baseline`: PSNR ≥ 18 dB, SSIM ≥ 0.82 |
| `ulysses2_cache_fp8_compile` | `0,1` | `--parallel-config 'ulysses=2' --cache-config 'DBCache' --quantize-config 'float8_per_row,backend=torchao' --compile-config 'transformer'` | `Ulysses2`, `DBCache`, `float8_per_row` all in tag; `Cache Steps` > 0; compile log line present; vs `ulysses2_baseline`: PSNR ≥ 17 dB, SSIM ≥ 0.82 |

Notes on evidence and metrics:
- **Every cell runs the official CLI directly**: `python -m cache_dit.generate <selector> ...` (no custom process wrappers or hand-built rank env). Ulysses 2 cells only pass `--parallel-config 'ulysses=2'` and keep the CLI's default `--launcher auto`, which launches Ray workers (`ray.init` + `@ray.remote(num_gpus=1)` workers that call `set_device` and run the CLI `entrypoint()`, then `ray.shutdown()`). `RAY_ADDRESS` is removed from the child env so it never attaches to an unrelated Ray cluster on the host.
- **NCCL transport on this self-hosted VM**: P2P is **enabled by default** (`NCCL_P2P_DISABLE=0`); NCCL uses native `P2P/CUMEM` on PCIe pairs (`0,1` included), which was verified with `NCCL_DEBUG=INFO` (`Channel ... via P2P/CUMEM`) and correct `all_reduce` / `all_to_all_single` results. Historical context: P2P previously failed on this host with `Cuda failure 101 'invalid device ordinal'` because the container image's `cuda-compat-13-2` package (user-space driver `595.45.04` under `/usr/local/cuda/compat/lib`, placed ahead of `/lib/x86_64-linux-gnu` via `/etc/ld.so.conf.d/00-cuda-compat.conf` and container startup scripts) mismatched the kernel driver (`580.126.20`) — peer memory import failed even though basic compute and NCCL SHM worked. That mismatch has been fixed persistently on this host (compat `ld.so.conf` disabled, compat `lib.real` moved aside, `ldconfig` cache rebuilt). Only if a container rebuild from the original image brings the mismatch back, set repository variable `GPU_CI_NCCL_P2P_DISABLE=1` as an explicit SHM fallback (or re-apply the compat cleanup). Also do **not** point `TMPDIR` at deep repo `.tmp` paths for Ray runs: Ray validates `plasma_store` Unix socket paths must be ≤107 bytes (`OSError: validate_socket_filename failed` otherwise).
- `compile` verification uses two official CLI signals together: `C1` in the `Optimization` tag and cache-dit's `Compiling repeated blocks in transformer` log line (`src/cache_dit/cli/compile.py`); non-compile cells require `C0` and absence of that compile log line (the `C1` flag echo alone is not trusted). Locally during development, dynamo `unique_graphs` was additionally confirmed non-zero with these flags.
- `Optimization`, `Inference Time`, `Cache Steps` summary table and image saving are produced by rank 0 (`CACHE_DIT_FORCE_ONLY_RANK0_LOGGING=1` by default); the parser strips ANSI escapes, Ray `(DiTWorker pid=...) ` prefixes, `[ts] [Cache-DiT]` logger prefixes and optional `[rankN]:` prefixes.
- Every cell's PNG must decode as non-empty RGB with pixel `std >= 2.0` (guards against black/solid-color images turning comparisons into `PSNR=inf` false positives). PSNR uses `peak=255` on RGB uint8 pixels (never float `[0,1]` into a peak-255 PSNR). SSIM (`scikit-image`, installed in `cdit` and inherited by `gpu-ci`) is also gated on reference-comparison cells. `summary.json` is strict JSON (`allow_nan=False`); bit-identical PSNR `inf` is serialized as the string `"inf"`.
- Non-compile cells must also have `C0` (`C0` or `C0_...`) in the `Optimization` tag and report zero cached steps.
- Non-compile cells (`baseline`, `ulysses2_baseline`, `cache`) have a 20-minute timeout each; compile cells (`fp8_compile`, `ulysses2_cache_fp8_compile`) have a 40-minute timeout each; timeouts SIGKILL the whole process group. A global deadline (default 240 min; job `timeout-minutes: 360`, leaving ample build/clone headroom) marks unstarted cells `skipped_deadline`, still writes `summary.json`/`summary.md`, and exits non-zero.

## Reporting and artifacts

- The `gpu` job sets `RESULTS_DIR = ${{ github.workspace }}/gpu-ci-results/${{ github.run_id }}-${{ github.run_attempt }}` and `GIT_CONFIG_GLOBAL = ${{ github.workspace }}/.gitconfig-gpu-ci` at job level (job-level `env` cannot reference the `runner` context, so paths are anchored under `github.workspace`).
- `summary.json`, `summary.md`, per-cell `.log`, saved `.png` images, and `env-report.txt` are uploaded under artifact `gpu-ci-results-${{ github.run_attempt }}` (per-attempt name avoids v4 immutable-artifact 409 on UI Re-run; 14-day retention) and `summary.md` is appended to the run's **Job summary**. The PR result comment renders `summary.md` directly as GFM Markdown (no surrounding code fence) so the matrix table renders. `run_matrix.py` confines all log-derived fields (`Context` and `Details`) to single-line inline code spans with backtick delimiters longer than any run inside them, whitespace collapsed, control characters stripped and `|` escaped inside table rows, so PR-generated log text cannot inject HTML, links or mentions under the bot identity. Both `run_matrix.py` and `post_result.sh` are checked out from `default_branch`, so this pair must land in the same commit on `main`.
- `report` job (`ubuntu-latest`, `issues: write`) downloads the artifact and posts/updates one sticky PR comment (`<!-- cache-dit-gpu-ci:result -->`) with PASS/FAIL/CANCELLED, run URL, commit SHA, a 10-column metrics matrix table (no `Details` column), and a separate `Cell details` table (`| Cell | Details |` keyed by `cell_id`, e.g. `flux_cache_v2`) so long `Optimization` tags or error strings do not widen the summary table. When `workflow_dispatch` runs without a PR number, no PR comment is posted.

## Repository variables

| Variable | Default | Purpose |
|---|---|---|
| `GPU_CI_ALLOWED_USERS` | `DefTruth` | Comma/space-separated logins allowed to trigger (all must still be repo `admin`) |
| `GPU_CI_CUDA_VISIBLE_DEVICES` | `0,1` | Default two GPUs for `/run-gpu-ci` comments |
| `GPU_CI_SOURCE_ENV` | `cdit` | Source conda env name for `--clone` (target is fixed `gpu-ci`) |
| `GPU_CI_HF_MODELS` | `/workspace/dev/vipshop/hf_models` | Root containing `FLUX.1-dev` and `Qwen-Image-2.1` |
| `GPU_CI_ALLOW_FORK` | `true` | Allow admin-triggered fork PR runs on the self-hosted runner; set `'false'` to reject fork PRs |
| `GPU_CI_BOT_LOGIN` | `github-actions[bot]` | Bot login used to find its own sticky ack/result comments (so other users' comments cannot hijack sticky PATCH ids) |
| `GPU_CI_NCCL_P2P_DISABLE` | `0` | Passed as `NCCL_P2P_DISABLE` to CLI subprocesses; default `'0'` keeps native NCCL P2P enabled (set `'1'` only as emergency SHM fallback if a rebuilt image reintroduces the driver/compat mismatch) |

## GPU occupancy note

Default GPUs `0,1` do not overlap with the review bot's runner `.env` (`CUDA_VISIBLE_DEVICES=4,5`) or GPU 2's existing workload. If another task on this machine occupies GPUs 0/1, VRAM contention can still affect timings; check `env-report.txt` (`nvidia-smi` snapshot) and cell logs when diagnosing failures. Concurrency serialization only applies within `cache-dit-gpu-ci` runs, not to unrelated processes on the host.
