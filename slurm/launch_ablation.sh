#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 ifigi|vsc" >&2
    exit 2
fi
PLATFORM="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
REPO_DIR="$PWD"
mkdir -p slurm_logs
PYTHON_BIN="$HOME/miniconda3/envs/ml/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python interpreter not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi
N_EXPERIMENTS=$("$PYTHON_BIN" scripts/ablation_experiments.py --print_count)
if [[ ! "$N_EXPERIMENTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid ablation experiment count: $N_EXPERIMENTS" >&2
    exit 1
fi
DATASET_COUNT=1
ARRAY_MAX=$((DATASET_COUNT * N_EXPERIMENTS - 1))

if [[ "$PLATFORM" == "ifigi" ]]; then
    ARRAY_SCRIPT="slurm/slurm_ablation.sh"
    AGG_RESOURCES=(--partition=IFIgpu --account=DPS)
elif [[ "$PLATFORM" == "vsc" ]]; then
    ARRAY_SCRIPT="slurm/slurm_ablation_vsc.sh"
    AGG_RESOURCES=(--partition=zen3_0512 --qos=zen3_0512)
else
    echo "Usage: $0 ifigi|vsc" >&2
    exit 2
fi

CACHE_JOB_ID=$(sbatch --parsable "${AGG_RESOURCES[@]}" \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR",TRACE_WINDOW_SECONDS=300 \
    slurm/slurm_trace_cache.sh)
ARRAY_JOB_ID=$(sbatch --parsable \
    --chdir="$REPO_DIR" \
    --array="0-$ARRAY_MAX" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    --dependency=afterok:"$CACHE_JOB_ID" \
    "$ARRAY_SCRIPT")
AGG_JOB_ID=$(sbatch --parsable "${AGG_RESOURCES[@]}" \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    --job-name=splitrca_ablation_agg \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    slurm/slurm_experiment_aggregate.sh ablation "$REPO_DIR")
echo "Trace-cache preparation: $CACHE_JOB_ID"
echo "Ablation array: $ARRAY_JOB_ID"
echo "Dependent report: $AGG_JOB_ID"
