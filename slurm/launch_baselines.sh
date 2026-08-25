#!/bin/bash
# Submit the baseline repeat array job, then submit the aggregation job
# so it runs automatically once every array task succeeds.
#
# Usage:
#   bash launch_baselines.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p slurm_logs/baselines

echo "Submitting array job (165 tasks) …"
ARRAY_JOB_ID=$(sbatch --parsable slurm_baselines_repeats.sh)
echo "  Array job ID : $ARRAY_JOB_ID"

echo "Submitting aggregation job (runs after array completes) …"
AGG_JOB_ID=$(sbatch --parsable \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    slurm_baselines_aggregate.sh)
echo "  Aggregation job ID : $AGG_JOB_ID"

echo ""
echo "Monitor with  : squeue -u \$USER"
echo "Array logs    : slurm_logs/baselines/baseline_${ARRAY_JOB_ID}_*.out"
echo "Agg log       : slurm_logs/baselines/baseline_agg_${AGG_JOB_ID}.out"
echo "Results       : outputs/baselines_repeats/"
