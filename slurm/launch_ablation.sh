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

ARRAY_JOB_ID=$(sbatch --parsable \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    "$ARRAY_SCRIPT")
AGG_JOB_ID=$(sbatch --parsable "${AGG_RESOURCES[@]}" \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    --job-name=splitrca_ablation_agg \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    slurm/slurm_experiment_aggregate.sh ablation "$REPO_DIR")
echo "Ablation array: $ARRAY_JOB_ID"
echo "Dependent report: $AGG_JOB_ID"
