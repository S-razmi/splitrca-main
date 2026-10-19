#!/bin/bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 ifigi|vsc ABLATION_SPEC (e.g. configs/ablation.yaml, configs/ablation_calibration.yaml)" >&2
    exit 2
fi
PLATFORM="$1"
ABLATION_SPEC="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
REPO_DIR="$PWD"
mkdir -p slurm_logs
if [[ ! -f "$ABLATION_SPEC" ]]; then
    echo "Ablation spec not found: $ABLATION_SPEC" >&2
    exit 1
fi
PYTHON_BIN="$HOME/miniconda3/envs/ml/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python interpreter not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi
# Evaluation reads the RE2 trace edge cache; refuse to submit if it is incomplete.
"$PYTHON_BIN" preprocess/build_re2_trace_edges.py --datasets RE2-OB RE2-TT --check
N_EXPERIMENTS=$("$PYTHON_BIN" scripts/ablation_experiments.py --config "$ABLATION_SPEC" --print_count)
if [[ ! "$N_EXPERIMENTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid ablation experiment count: $N_EXPERIMENTS" >&2
    exit 1
fi
# One job per (dataset, experiment) pair of $ABLATION_SPEC.
ARRAY_MAX=$((N_EXPERIMENTS - 1))

if [[ "$PLATFORM" == "ifigi" ]]; then
    ARRAY_SCRIPT="slurm/slurm_ablation.sh"
    AGG_RESOURCES=(--partition=IFIgpu --account=DPS)
elif [[ "$PLATFORM" == "vsc" ]]; then
    ARRAY_SCRIPT="slurm/slurm_ablation_vsc.sh"
    AGG_RESOURCES=(--partition=zen3_0512 --qos=zen3_0512)
else
    echo "Usage: $0 ifigi|vsc ABLATION_SPEC" >&2
    exit 2
fi

ARRAY_JOB_ID=$(sbatch --parsable \
    --chdir="$REPO_DIR" \
    --array="0-$ARRAY_MAX" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR",SPLITRCA_ABLATION_SPEC="$ABLATION_SPEC" \
    "$ARRAY_SCRIPT")
AGG_JOB_ID=$(sbatch --parsable "${AGG_RESOURCES[@]}" \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    --job-name=splitrca_ablation_agg \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    slurm/slurm_experiment_aggregate.sh ablation "$REPO_DIR")
echo "Ablation spec: $ABLATION_SPEC ($N_EXPERIMENTS jobs)"
echo "Ablation array: $ARRAY_JOB_ID"
echo "Dependent report: $AGG_JOB_ID"
