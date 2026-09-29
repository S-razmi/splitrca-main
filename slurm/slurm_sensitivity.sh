#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_sensitivity
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-80
#SBATCH --output=slurm_logs/sensitivity.%A_%a.out
#SBATCH --error=slurm_logs/sensitivity.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

set -eo pipefail

echo "=== SLURM sensitivity job started on $(hostname) at $(date) ==="

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

: "${SPLITRCA_REPO_DIR:?SPLITRCA_REPO_DIR must be exported by launch_sensitivity.sh}"
REPO_DIR="$(cd "$SPLITRCA_REPO_DIR" && pwd)"
if [[ ! -f "$REPO_DIR/main.py" || ! -f "$REPO_DIR/scripts/sensitivity_experiments.py" ]]; then
    echo "Repository files not found under $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
echo "Using repository: $REPO_DIR"
mkdir -p slurm_logs sensitivity_job_configs

# Fail before training if the RE2 trace edge cache is incomplete.
python preprocess/build_re2_trace_edges.py --datasets RE2-OB RE2-TT --check

N_EXPERIMENTS=$(python scripts/sensitivity_experiments.py --print_count)
if [[ ! "$N_EXPERIMENTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid sensitivity experiment count: $N_EXPERIMENTS" >&2
    exit 1
fi
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= N_EXPERIMENTS )); then
    echo "Array task $SLURM_ARRAY_TASK_ID is outside the valid range 0-$((N_EXPERIMENTS - 1))" >&2
    exit 1
fi

# ── Write per-job config ─────────────────────────────────────────────────────
CONFIG_PATH="sensitivity_job_configs/sens_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
python scripts/sensitivity_experiments.py --index "$SLURM_ARRAY_TASK_ID" --write_config "$CONFIG_PATH"

# ── Extract values from config JSON ─────────────────────────────────────────
_jq() { python -c "import json,sys; print(json.load(open('$CONFIG_PATH'))$1)"; }

DATASET=$(_jq "['dataset']")
SUBSYSTEM=$(_jq "['subsystem']")
MAIN_CONFIG=$(_jq "['main_config']")
EXP_NAME=$(_jq "['experiment_name']")
PARAM=$(_jq "['param']")
SCALE=$(_jq "['scale_label']")

echo "=========================================="
echo " Array task          : $SLURM_ARRAY_TASK_ID"
echo " Dataset             : $DATASET"
echo " Subsystem           : $SUBSYSTEM"
echo " Main config         : $MAIN_CONFIG"
echo " Parameter           : $PARAM"
echo " Scale               : $SCALE"
echo " Experiment name     : $EXP_NAME"
echo "=========================================="

# ── Launch experiment ────────────────────────────────────────────────────────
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
    --outbase "outputs/sensitivity_study_tpr/$SUBSYSTEM" \
    --num_repeats 1 \
    "${OVERRIDE_ARGS[@]}" \
    --test \
    --no_save_pickles \
    --no_save_weights

echo "=== Job completed successfully at $(date) ==="
