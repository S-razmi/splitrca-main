#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 ifigi|vsc" >&2
    exit 2
fi
PLATFORM="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
mkdir -p slurm_logs

if [[ "$PLATFORM" == "ifigi" ]]; then
    ARRAY_SCRIPT="slurm/slurm_sensitivity.sh"
    AGG_RESOURCES=(--partition=IFIgpu --account=DPS)
    REMOTE_REPO="$HOME/splitrca"
elif [[ "$PLATFORM" == "vsc" ]]; then
    ARRAY_SCRIPT="slurm/slurm_sensitivity_vsc.sh"
    AGG_RESOURCES=(--partition=zen3_0512 --qos=zen3_0512)
    REMOTE_REPO="$HOME/fedrca"
else
    echo "Usage: $0 ifigi|vsc" >&2
    exit 2
fi

ARRAY_JOB_ID=$(sbatch --parsable "$ARRAY_SCRIPT")
AGG_JOB_ID=$(sbatch --parsable "${AGG_RESOURCES[@]}" \
    --job-name=splitrca_sens_agg \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    slurm/slurm_experiment_aggregate.sh sensitivity "$REMOTE_REPO")
echo "Sensitivity array: $ARRAY_JOB_ID"
echo "Dependent report: $AGG_JOB_ID"
