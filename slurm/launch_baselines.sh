#!/bin/bash
# Submit the baseline repeat array job, then submit the aggregation job
# so it runs automatically once every array task succeeds.
#
# Usage (from any directory):
#   bash /path/to/splitrca/slurm/launch_baselines.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="$SCRIPT_DIR/baselines_re2_tt_config.sh"

required_files=(
    "$CONFIG_FILE"
    "$SCRIPT_DIR/slurm_baselines_repeats.sh"
    "$SCRIPT_DIR/slurm_baselines_aggregate.sh"
    "$REPO_DIR/RCAEval/run_baselines.py"
    "$REPO_DIR/scripts/aggregate_baselines.py"
)
for required_file in "${required_files[@]}"; do
    if [[ ! -f "$required_file" ]]; then
        echo "Required campaign file does not exist: $required_file" >&2
        exit 1
    fi
done
if [[ ! -d "$REPO_DIR/data/RE2-TT" ]]; then
    echo "Required RE2-TT dataset directory does not exist: $REPO_DIR/data/RE2-TT" >&2
    exit 1
fi
if ! command -v sbatch >/dev/null 2>&1; then
    echo "Required command is unavailable: sbatch" >&2
    exit 1
fi

source "$CONFIG_FILE"
if [[ ${#BASELINE_DATASETS[@]} -ne 1 || "${BASELINE_DATASETS[0]}" != "re2-tt" ]]; then
    echo "Baseline campaign must contain exactly one dataset: re2-tt" >&2
    exit 1
fi
if [[ ${#BASELINE_METHODS[@]} -eq 0 ]]; then
    echo "Baseline campaign contains no methods" >&2
    exit 1
fi
if [[ ! "$BASELINE_BASE_SEED" =~ ^[0-9]+$ ]]; then
    echo "Invalid BASELINE_BASE_SEED: $BASELINE_BASE_SEED" >&2
    exit 1
fi
if [[ ! "$BASELINE_N_SEEDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid BASELINE_N_SEEDS: $BASELINE_N_SEEDS" >&2
    exit 1
fi
if [[ ! "$BASELINE_N_CHUNKS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid BASELINE_N_CHUNKS: $BASELINE_N_CHUNKS" >&2
    exit 1
fi

TOTAL_TASKS=$((
    ${#BASELINE_METHODS[@]} * ${#BASELINE_DATASETS[@]} *
    BASELINE_N_SEEDS * BASELINE_N_CHUNKS
))
ARRAY_MAX=$((TOTAL_TASKS - 1))

mkdir -p "$REPO_DIR/slurm_logs/baselines"

echo "Submitting RE2-TT array job ($TOTAL_TASKS tasks) …"
ARRAY_JOB_ID=$(sbatch --parsable \
    --chdir="$REPO_DIR" \
    --array="0-$ARRAY_MAX" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    "$SCRIPT_DIR/slurm_baselines_repeats.sh")
echo "  Array job ID : $ARRAY_JOB_ID"

echo "Submitting aggregation job (runs after array completes) …"
AGG_JOB_ID=$(sbatch --parsable \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    "$SCRIPT_DIR/slurm_baselines_aggregate.sh")
echo "  Aggregation job ID : $AGG_JOB_ID"

echo ""
echo "Monitor with  : squeue -u \$USER"
echo "Array logs    : $REPO_DIR/slurm_logs/baselines/baseline_${ARRAY_JOB_ID}_*.out"
echo "Agg log       : $REPO_DIR/slurm_logs/baselines/baseline_agg_${AGG_JOB_ID}.out"
echo "Results       : $REPO_DIR/outputs/baselines_repeats/"
