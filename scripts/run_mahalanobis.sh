#!/bin/bash
# Run the Mahalanobis baseline on re2-ob, re2-tt, rcabench and microcerl, one after another.
# Usage (from the repo root):
#   bash scripts/run_mahalanobis.sh <fixed|scaled> <lambda> [<lambda> ...]
# e.g. bash scripts/run_mahalanobis.sh fixed 1e-5
# With several lambdas, each dataset/fold picks the one with the best val AD F1.
# Results: outputs/forecast_baselines/mahalanobis_<mode>/<data_group>/; logs in its logs/ folder.

if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/run_mahalanobis.sh <fixed|scaled> <lambda> [<lambda> ...]" >&2
    exit 1
fi
MODE="$1"
shift
GRID=("$@")

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

cd "$(dirname "${BASH_SOURCE[0]}")/.."
LOG_DIR="outputs/forecast_baselines/mahalanobis_${MODE}/logs"
mkdir -p "$LOG_DIR"

CONFIGS=(re2-ob re2-tt rcabench microcerl)
FAILED=()
for cfg in "${CONFIGS[@]}"; do
    log="$LOG_DIR/${cfg}_$(date +%Y%m%d_%H%M%S).log"
    echo "=== $cfg (mode=$MODE, lambda grid: ${GRID[*]}) started $(date), log: $log"
    start=$(date +%s)
    # -u: unbuffered, so an error traceback is the last thing in the log
    python -u -m baselines.forecast.run \
        --forecaster mahalanobis \
        --maha_ridge_mode "$MODE" \
        --maha_ridge_grid "${GRID[@]}" \
        --config "configs/${cfg}.yaml" > "$log" 2>&1
    status=$?
    echo "=== $cfg finished with exit code $status after $(( $(date +%s) - start )) s"
    if [[ $status -ne 0 ]]; then
        FAILED+=("$cfg")
        tail -3 "$log"
    fi
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "FAILED: ${FAILED[*]}" >&2
    exit 1
fi
echo "All datasets finished."
