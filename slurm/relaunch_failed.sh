#!/bin/bash
# Resubmit only the ablation / sensitivity array tasks that have no completed
# result, then re-run the dependent aggregation report.
#
# A task counts as completed when its experiment folder contains a run with
# repeats_avg_eval_details.csv (the file the aggregators read), i.e.
#   outputs/<study>/<subsystem>/<dataset>/<experiment_name>/<run>/repeats_avg_eval_details.csv
# Everything else (crashed, timed out, never started) is resubmitted with the
# same array index, so it runs exactly the experiment it would have run.
#
# Usage (from anywhere):
#   slurm/relaunch_failed.sh sensitivity|ablation ifigi|vsc
# Optional: MAX_PARALLEL=N limits how many resubmitted tasks run at once
#           (sbatch --array=...%N).
#           DRY_RUN=1 only prints the tasks that would be resubmitted.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 sensitivity|ablation ifigi|vsc" >&2
    exit 2
fi
EXPERIMENT="$1"
PLATFORM="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
REPO_DIR="$PWD"
mkdir -p slurm_logs
PYTHON_BIN="$HOME/miniconda3/envs/ml/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python interpreter not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi

if [[ "$EXPERIMENT" == "sensitivity" ]]; then
    JOB_NAME="splitrca_sensitivity"
    STUDY_ROOT="outputs/sensitivity_study_tpr"
    AGG_JOB_NAME="splitrca_sens_agg"
    DATASETS_ARG=""  # each sensitivity experiment carries its own dataset
elif [[ "$EXPERIMENT" == "ablation" ]]; then
    JOB_NAME="splitrca_ablation"
    STUDY_ROOT="outputs/ablation_study_tpr"
    AGG_JOB_NAME="splitrca_ablation_agg"
    # Same dataset list (and order) as slurm_ablation.sh, which maps
    # array index -> (dataset, experiment).
    DATASETS_LINE=$(grep -E '^DATASETS=\(' slurm/slurm_ablation.sh)
    if [[ -z "$DATASETS_LINE" ]]; then
        echo "DATASETS=(...) not found in slurm/slurm_ablation.sh" >&2
        exit 1
    fi
    eval "$DATASETS_LINE"
    DATASETS_ARG="${DATASETS[*]}"
else
    echo "Unknown experiment type: $EXPERIMENT (sensitivity|ablation)" >&2
    exit 2
fi

if [[ "$PLATFORM" == "ifigi" ]]; then
    ARRAY_SCRIPT="slurm/slurm_${EXPERIMENT}.sh"
    AGG_RESOURCES=(--partition=IFIgpu --account=DPS)
elif [[ "$PLATFORM" == "vsc" ]]; then
    ARRAY_SCRIPT="slurm/slurm_${EXPERIMENT}_vsc.sh"
    AGG_RESOURCES=(--partition=zen3_0512 --qos=zen3_0512)
else
    echo "Usage: $0 sensitivity|ablation ifigi|vsc" >&2
    exit 2
fi

# A task still pending/running has no result yet and would be submitted twice.
ACTIVE=$(squeue -h -u "$USER" -n "$JOB_NAME" -o "%i %T")
if [[ -n "$ACTIVE" ]]; then
    echo "Jobs named $JOB_NAME are still queued or running; wait for them or cancel them first:" >&2
    echo "$ACTIVE" >&2
    exit 1
fi

# Prints "<array index>\t<experiment_name>" for every task without a result.
FAILED=$("$PYTHON_BIN" - "$EXPERIMENT" "$STUDY_ROOT" "$DATASETS_ARG" <<'EOF'
import sys
from pathlib import Path

sys.path.insert(0, ".")
experiment, study_root, datasets_arg = sys.argv[1], Path(sys.argv[2]), sys.argv[3]

if experiment == "sensitivity":
    from scripts.sensitivity_experiments import load_experiments
    tasks = [
        (i, exp["subsystem"], exp["dataset"], exp["experiment_name"])
        for i, exp in enumerate(load_experiments("configs/sensitivity.yaml"))
    ]
else:
    from scripts.ablation_experiments import load_experiments
    experiments = load_experiments("configs/ablation.yaml")
    datasets = datasets_arg.split()
    if not datasets:
        raise ValueError("no ablation datasets given")
    # Same mapping as slurm_ablation.sh: index = dataset_idx * N + exp_idx.
    tasks = [
        (d * len(experiments) + e, exp["subsystem"], dataset, exp["experiment_name"])
        for d, dataset in enumerate(datasets)
        for e, exp in enumerate(experiments)
    ]

for index, subsystem, dataset, name in tasks:
    variant_dir = study_root / subsystem / dataset / name
    done = variant_dir.is_dir() and any(
        (run / "repeats_avg_eval_details.csv").is_file()
        for run in variant_dir.iterdir()
        if run.is_dir()
    )
    if not done:
        print(f"{index}\t{name}")
EOF
)

if [[ -z "$FAILED" ]]; then
    echo "All $EXPERIMENT tasks have a completed result under $STUDY_ROOT; nothing to resubmit."
    exit 0
fi

echo "Tasks without a completed result under $STUDY_ROOT:"
echo "$FAILED" | sed 's/^/  /'
ARRAY_SPEC=$(echo "$FAILED" | cut -f1 | paste -sd, -)
if [[ -n "${MAX_PARALLEL:-}" ]]; then
    if [[ ! "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
        echo "MAX_PARALLEL must be a positive integer, got: $MAX_PARALLEL" >&2
        exit 2
    fi
    ARRAY_SPEC="${ARRAY_SPEC}%${MAX_PARALLEL}"
fi
echo "Array spec: $ARRAY_SPEC"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1: nothing submitted."
    exit 0
fi

ARRAY_JOB_ID=$(sbatch --parsable \
    --chdir="$REPO_DIR" \
    --array="$ARRAY_SPEC" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    "$ARRAY_SCRIPT")
AGG_JOB_ID=$(sbatch --parsable "${AGG_RESOURCES[@]}" \
    --chdir="$REPO_DIR" \
    --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" \
    --job-name="$AGG_JOB_NAME" \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    slurm/slurm_experiment_aggregate.sh "$EXPERIMENT" "$REPO_DIR")
echo "Resubmitted $EXPERIMENT array: $ARRAY_JOB_ID"
echo "Dependent report: $AGG_JOB_ID"
