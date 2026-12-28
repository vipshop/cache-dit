#!/usr/bin/env bash
# Prepare the gpu-ci conda environment (cloned from cdit) and build cache-dit with the
# CUDA extension (_C_ops) from the checked-out pull request source tree. Runs on the
# self-hosted runner; never modifies the source (cdit) conda environment.
set -euo pipefail
# Ignore any shell functions exported into this environment (e.g. rm wrappers) so cleanup is real.
unset -f rm unlink rmdir

REPO_DIR="${REPO_DIR:?REPO_DIR is required}"
EXPECTED_SHA="${EXPECTED_SHA:?EXPECTED_SHA is required}"
EXPECTED_GPUS="${EXPECTED_GPUS:-0,1}"
SOURCE_ENV="${SOURCE_ENV:-cdit}"
TARGET_ENV="${TARGET_ENV:-gpu-ci}"
RECREATE_ENV="${RECREATE_ENV:-false}"
BUILD_MAX_JOBS="${BUILD_MAX_JOBS:-32}"
NVCC_THREADS="${NVCC_THREADS:-4}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
RESULTS_DIR="${RESULTS_DIR:-}"
RUN_NEUTRAL_DIR="${RUNNER_TEMP:-/tmp}"

for var_name in BUILD_MAX_JOBS NVCC_THREADS; do
  if ! [[ "${!var_name}" =~ ^[0-9]+$ ]] || [ "${!var_name}" -lt 1 ]; then
    echo "error: ${var_name} must be a positive integer (got '${!var_name}')" >&2
    exit 1
  fi
done

if [[ ! "$SOURCE_ENV" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "error: invalid SOURCE_ENV '${SOURCE_ENV}'" >&2
  exit 1
fi
# Hard guard: this script may only ever create/remove environments named gpu-ci*.
if [[ ! "$TARGET_ENV" =~ ^gpu-ci(-[A-Za-z0-9_.-]+)?$ ]] || [ "$TARGET_ENV" = "$SOURCE_ENV" ] || [ "$TARGET_ENV" = "base" ]; then
  echo "error: refusing TARGET_ENV='${TARGET_ENV}' (must match gpu-ci* and differ from SOURCE_ENV)" >&2
  exit 1
fi
if ! [[ "$EXPECTED_GPUS" =~ ^[0-9]+,[0-9]+$ ]] || [ "${EXPECTED_GPUS%%,*}" = "${EXPECTED_GPUS##*,}" ]; then
  echo "error: EXPECTED_GPUS must be two distinct GPU indices like 0,1 (got '${EXPECTED_GPUS}')" >&2
  exit 1
fi

CONDA_BIN="${CONDA_BIN:-}"
if [ -z "$CONDA_BIN" ]; then
  if command -v conda > /dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
  else
    CONDA_BIN="/workspace/dev/miniconda3/bin/conda"
  fi
fi
[ -x "$CONDA_BIN" ] || { echo "error: conda binary not executable at ${CONDA_BIN}" >&2; exit 1; }

CONDA_BASE="$("$CONDA_BIN" info --base)"
export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${CONDA_BASE}/bin:${CONDA_BASE}/condabin:${PATH}"
export PYTHONUNBUFFERED=1
export GIT_TERMINAL_PROMPT=0

SOURCE_PREFIX="$CONDA_BASE/envs/$SOURCE_ENV"
[ -d "$SOURCE_PREFIX" ] || { echo "error: source conda env ${SOURCE_PREFIX} does not exist" >&2; exit 1; }

if [ -n "$RESULTS_DIR" ]; then
  case "/$RESULTS_DIR/" in
    */../*)
      echo "error: RESULTS_DIR must not contain '..' segments: '${RESULTS_DIR}'" >&2
      exit 1
      ;;
  esac
  case "$RESULTS_DIR" in
    */gpu-ci-results/*) ;;
    *)
      echo "error: refusing RESULTS_DIR outside gpu-ci-results/: '${RESULTS_DIR}'" >&2
      exit 1
      ;;
  esac
  rm -rf -- "$RESULTS_DIR"
  mkdir -p "$RESULTS_DIR"
fi

# Verify the checkout is the exact commit requested by the trusted gate.
[ -d "$REPO_DIR" ] || { echo "error: REPO_DIR does not exist: ${REPO_DIR}" >&2; exit 1; }
cd "$REPO_DIR"
actual_sha="$(git rev-parse HEAD)"
if [ "$actual_sha" != "$EXPECTED_SHA" ]; then
  echo "error: HEAD mismatch in ${REPO_DIR}: ${actual_sha} != ${EXPECTED_SHA}" >&2
  exit 1
fi

if [ -d "$CONDA_BASE/envs/$TARGET_ENV" ]; then
  if [ "$RECREATE_ENV" = "true" ]; then
    echo "Recreating conda env ${TARGET_ENV} by cloning ${SOURCE_ENV}..."
    "$CONDA_BIN" remove -y -n "$TARGET_ENV" --all
    "$CONDA_BIN" create -y -n "$TARGET_ENV" --clone "$SOURCE_ENV"
  else
    echo "Reusing existing conda env ${TARGET_ENV} (pass --recreate-env or recreate_env=true to re-clone ${SOURCE_ENV})."
  fi
else
  echo "Cloning conda env ${TARGET_ENV} from ${SOURCE_ENV}..."
  "$CONDA_BIN" create -y -n "$TARGET_ENV" --clone "$SOURCE_ENV"
fi

[ -n "$CONDA_BASE" ] || { echo "error: empty CONDA_BASE" >&2; exit 1; }
PY="$CONDA_BASE/envs/$TARGET_ENV/bin/python"
if [ ! -x "$PY" ]; then
  echo "error: gpu-ci python interpreter is not executable: ${PY}" >&2
  exit 1
fi

if [ -n "${GITHUB_ENV:-}" ]; then
  echo "PYTHON_BIN=$PY" >> "$GITHUB_ENV"
fi

# Initialize the exact pinned CUTLASS / spdlog submodules used by setup.py.
cd "$REPO_DIR"
git submodule sync -- csrc/third_party/cutlass csrc/third_party/spdlog
if ! git submodule update --init --force --depth 1 -- csrc/third_party/cutlass csrc/third_party/spdlog; then
  echo "Shallow submodule fetch failed; fetching full submodule history explicitly..."
  git submodule update --init --force -- csrc/third_party/cutlass csrc/third_party/spdlog
fi
cutlass_version_h="csrc/third_party/cutlass/include/cutlass/version.h"
[ -f "$cutlass_version_h" ] || { echo "error: missing ${cutlass_version_h}" >&2; exit 1; }
if ! grep -q "^#define CUTLASS_MAJOR 4$" "$cutlass_version_h" || \
   ! grep -q "^#define CUTLASS_MINOR 8$" "$cutlass_version_h" || \
   ! grep -q "^#define CUTLASS_PATCH 1$" "$cutlass_version_h"; then
  echo "error: CUTLASS submodule must be version 4.8.1; actual version.h defines:" >&2
  grep "CUTLASS_" "$cutlass_version_h" >&2 || true
  exit 1
fi

# Uninstall any cache-dit inherited from the cloned cdit env and verify no editable finder survives.
cd "$RUN_NEUTRAL_DIR"
echo "Uninstalling cache-dit inside ${TARGET_ENV} (${PY})..."
env -u PYTHONPATH "$PY" -m pip uninstall -y cache-dit
env -u PYTHONPATH "$PY" -m pip uninstall -y cache-dit
env -u PYTHONPATH "$PY" -I -c "
import importlib.util
spec = importlib.util.find_spec('cache_dit')
print('find_spec(cache_dit) after uninstall:', spec)
assert spec is None, f'cache_dit still importable after uninstall: {spec}'
"

# Clean stale build products so an old build/lib or in-tree _C_ops .so can never be packaged.
cd "$REPO_DIR"
rm -rf -- build dist src/cache_dit.egg-info
find src/cache_dit -maxdepth 1 -type f -name '_C_ops*.so' -delete

export CUDA_VISIBLE_DEVICES="$EXPECTED_GPUS"
START="$(date +%s)"
echo "Building cache-dit with CUDA extension (_C_ops) from ${REPO_DIR} (HEAD=${actual_sha})..."
build_log="${RESULTS_DIR:-/tmp}/build.log"
env -u PYTHONPATH -u OMP_NUM_THREADS \
  CUDA_HOME="$CUDA_HOME" \
  CACHE_DIT_BUILD_CUDA=1 \
  CACHE_DIT_CUDA_BUILD_MODE=FAST \
  MAX_JOBS="$BUILD_MAX_JOBS" \
  CACHE_DIT_NVCC_THREADS="$NVCC_THREADS" \
  "$PY" -m pip install --no-build-isolation --no-deps --force-reinstall . 2>&1 | tee "$build_log"
END="$(date +%s)"
BUILD_SECONDS="$((END - START))"
echo "CUDA extension build finished in ${BUILD_SECONDS}s."

# Post-install verification in isolated mode (-I ignores PYTHONPATH and cwd).
cd "$RUN_NEUTRAL_DIR"
EXPECTED_PREFIX="$CONDA_BASE/envs/$TARGET_ENV" EXPECTED_GPUS="$EXPECTED_GPUS" BUILD_START="$START" \
  env -u PYTHONPATH "$PY" -I -c "
import os
import torch
import cache_dit
import cache_dit._C_ops

prefix = os.environ['EXPECTED_PREFIX']
start = float(os.environ['BUILD_START'])
expected_count = len(os.environ['EXPECTED_GPUS'].split(','))
assert cache_dit.__file__.startswith(prefix + '/'), cache_dit.__file__
assert cache_dit._C_ops.__file__.startswith(prefix + '/'), cache_dit._C_ops.__file__
so_mtime = os.path.getmtime(cache_dit._C_ops.__file__)
assert so_mtime >= start - 2, (so_mtime, start)
assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'
assert torch.cuda.device_count() == expected_count, (torch.cuda.device_count(), expected_count)
print('cache_dit:', cache_dit.__file__, cache_dit.__version__)
print('_C_ops:', cache_dit._C_ops.__file__)
print('torch:', torch.__version__, 'torch cuda:', torch.version.cuda)
for i in range(torch.cuda.device_count()):
    print(f'visible cuda:{i} -> {torch.cuda.get_device_name(i)} cap={torch.cuda.get_device_capability(i)}')
"

env_report="${RESULTS_DIR:-$RUN_NEUTRAL_DIR}/env-report.txt"
mkdir -p "$(dirname "$env_report")"
{
  echo "timestamp: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "tested_commit: ${actual_sha}"
  echo "conda_base: ${CONDA_BASE}"
  echo "source_env: ${SOURCE_ENV} (${SOURCE_PREFIX})"
  echo "target_env: ${TARGET_ENV} (${CONDA_BASE}/envs/${TARGET_ENV})"
  echo "target_python: ${PY}"
  echo "visible_build_gpus: ${EXPECTED_GPUS}"
  echo "build_seconds: ${BUILD_SECONDS}"
  echo "c_ops_so: $(env -u PYTHONPATH "$PY" -I -c 'import cache_dit._C_ops; print(cache_dit._C_ops.__file__)')"
  echo "torch_version: $(env -u PYTHONPATH "$PY" -I -c 'import torch; print(torch.__version__)')"
  echo "cuda_version: $(nvcc --version | tail -1)"
  echo
  nvidia-smi
} > "$env_report" 2>&1
cat "$env_report"
