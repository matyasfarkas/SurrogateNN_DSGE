#!/usr/bin/env bash
# Start from the repository root with the benchmark Python environment active.
set -euo pipefail
out=${1:?Expected directory containing hlt_gpu_replay}
shift
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_THREEFRY_PARTITIONABLE=0
export JAX_DEFAULT_PRNG_IMPL=threefry2x32 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec >> "$out/cpu.log" 2>&1
trap 'echo "Exit code $? at $(date -u)"' EXIT
date -u
python="$PWD/.venv/bin/python"
if [[ -n "${PYTHON:-}" ]]; then
    python="$PYTHON"
fi
"$python" "$out/hlt_gpu_replay/benchmarks/hlt41_sweep.py" --platform cpu --output "$out/cpu" "$@" || {
    # Completed runs with failed diagnostics must still be independently checked.
    test -f "$out/cpu/hmc128/report.json" || exit 1
}
"$python" benchmarks/audit_hlt41_sweep.py "$out"
