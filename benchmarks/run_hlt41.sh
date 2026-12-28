#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test -f normalized.flag
if command -v sha256sum >/dev/null; then
    sha256sum --check --quiet SHA256SUMS
else
    shasum -a 256 -c --quiet SHA256SUMS
fi
platform=${1:-gpu}
args=(--design verified.json --reference verified.jsonl --algorithm schur_gpu
      --square-root --analytical --balanced --normalized --timing-points 1024)
case "$platform" in
    gpu)
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
        args+=(--require-gpu)
        ;;
    cpu) export JAX_PLATFORMS=cpu ;;
    *) echo "Usage: bash benchmarks/run_hlt41.sh [gpu|cpu]" >&2; exit 2 ;;
esac
python -c 'import jax, numpyro; print("JAX", jax.__version__, "NumPyro", numpyro.__version__, jax.devices())'
out="results41-$platform"
mkdir "$out"
for batch in 64 128 256; do
    python benchmarks/validate_hlt_prior_parity.py "${args[@]}" --batch-size "$batch" \
        --output "$out/staged-$batch.json" 2>&1 | tee "$out/staged-$batch.log"
done
python benchmarks/hlt41_hmc.py --platform "$platform" --output "$out/hmc8" 2>&1 | tee "$out/hmc8.log"
