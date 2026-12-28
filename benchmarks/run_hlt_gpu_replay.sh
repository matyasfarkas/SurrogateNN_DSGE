#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check --quiet SHA256SUMS
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c 'import jax, numpyro; print("JAX", jax.__version__, "NumPyro", numpyro.__version__, jax.devices())'
args=(--design verified.json --reference verified.jsonl --algorithm schur_gpu
      --require-gpu --square-root --analytical)
if [[ -f normalized.flag ]]; then
    args+=(--balanced --normalized)
fi
mkdir -p results
for batch in 1 8 32; do
    python benchmarks/validate_hlt_prior_parity.py "${args[@]}" --batch-size "$batch" \
        --output "results/staged-$batch.json" | tee "results/staged-$batch.log"
done
python benchmarks/validate_hlt_prior_parity.py "${args[@]}" --numpyro --batch-size 8 \
    --output results/numpyro.json | tee results/numpyro.log
