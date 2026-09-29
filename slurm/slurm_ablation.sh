#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_ablation
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-3
#SBATCH --output=slurm_logs/ablation.%A_%a.out
#SBATCH --error=slurm_logs/ablation.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

set -eo pipefail

echo "=== SLURM ablation job started on $(hostname) at $(date) ==="

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

: "${SPLITRCA_REPO_DIR:?SPLITRCA_REPO_DIR must be exported by launch_ablation.sh}"
REPO_DIR="$(cd "$SPLITRCA_REPO_DIR" && pwd)"
if [[ ! -f "$REPO_DIR/main.py" || ! -f "$REPO_DIR/scripts/ablation_experiments.py" ]]; then
    echo "Repository files not found under $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
echo "Using repository: $REPO_DIR"
mkdir -p slurm_logs ablation_job_configs

DATASETS=("RE2-TT")
N_EXPERIMENTS=$(python scripts/ablation_experiments.py --print_count)
if [[ ! "$N_EXPERIMENTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid ablation experiment count: $N_EXPERIMENTS" >&2
    exit 1
fi
TOTAL_TASKS=$(( ${#DATASETS[@]} * N_EXPERIMENTS ))
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= TOTAL_TASKS )); then
    echo "Array task $SLURM_ARRAY_TASK_ID is outside the valid range 0-$((TOTAL_TASKS - 1))" >&2
    exit 1
fi

DATASET_IDX=$(( SLURM_ARRAY_TASK_ID / N_EXPERIMENTS ))
EXP_IDX=$(( SLURM_ARRAY_TASK_ID % N_EXPERIMENTS ))

DATASET="${DATASETS[$DATASET_IDX]}"
CONFIG_PATH="ablation_job_configs/ablation_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

python scripts/ablation_experiments.py --index "$EXP_IDX" --write_config "$CONFIG_PATH"
EXP_NAME=$(python -c "import json; print(json.load(open('$CONFIG_PATH'))['experiment_name'])")
SUBSYSTEM=$(python -c "import json; print(json.load(open('$CONFIG_PATH'))['subsystem'])")
MAIN_CONFIG=$(python -c "import json; print(json.load(open('$CONFIG_PATH'))['main_config'])")

echo "=========================================="
echo " Array task                 : $SLURM_ARRAY_TASK_ID"
echo " Dataset                    : $DATASET"
echo " Experiment index           : $EXP_IDX / $N_EXPERIMENTS"
echo " Experiment name            : $EXP_NAME"
echo " Subsystem                  : $SUBSYSTEM"
echo " Main config                : $MAIN_CONFIG"
echo " Config                     : $CONFIG_PATH"
echo "=========================================="

mapfile -d '' -t OVERRIDE_ARGS < <(python -c '
import json, sys
p = json.load(open(sys.argv[1]))["overrides"]
for key, value in p.items():
    print("--" + key, end="\0")
    print(str(value).lower() if isinstance(value, bool) else value, end="\0")
' "$CONFIG_PATH")

python main.py \
    --config "$MAIN_CONFIG" \
    --data_group "$DATASET" \
    --experiment_name "$EXP_NAME" \
    --outbase "outputs/ablation_study_tpr/$SUBSYSTEM" \
    --num_repeats 5 \
    "${OVERRIDE_ARGS[@]}" \
    --test \
    --no_save_pickles \
    --no_save_weights

echo "=== Job completed successfully at $(date) ==="
