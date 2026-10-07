#!/bin/bash
# Submit the onset-perturbation array (slurm/slurm_perturbation.sh, 90 tasks) and the
# dependent report job (outputs/onset_perturbation/summary/perturbation_report.txt).
#   bash slurm/launch_perturbation.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
REPO_DIR="$PWD"
mkdir -p slurm_logs
PYTHON_BIN="$HOME/miniconda3/envs/ml/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python interpreter not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi
# Evaluation reads the RE2 trace edge cache; refuse to submit if it is incomplete.
"$PYTHON_BIN" preprocess/build_re2_trace_edges.py --datasets RE2-OB RE2-TT --check

ARRAY_JOB_ID=$(sbatch --parsable \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    slurm/slurm_perturbation.sh)
AGG_JOB_ID=$(sbatch --parsable --partition=IFIgpu --account=DPS \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    --job-name=splitrca_perturbation_agg \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    slurm/slurm_experiment_aggregate.sh perturbation "$REPO_DIR")
echo "Perturbation array: $ARRAY_JOB_ID"
echo "Dependent report: $AGG_JOB_ID"
