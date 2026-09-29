#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_tune_detection
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --output=slurm_logs/tune_detection.%A_%a.out
#SBATCH --error=slurm_logs/tune_detection.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

echo "=== SLURM tune_detection job started on $(hostname) at $(date) ==="
mkdir -p slurm_logs

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

if [[ -f main.py && -f scripts/tune_detection.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p slurm_logs

# ── One job per dataset ───────────────────────────────────────────────────
# Only two anomaly-detection parameters are searched:
#   ad_fa_target  false-alarm target that sets the anomaly-score threshold
#   persist_k  consecutive above-threshold steps required from one service
# node_alarm_count is forced to 1, so any one service satisfying that rule
# triggers the system anomaly. All calibration, model, normalization and RCA
# settings stay fixed at whatever
# CONFIG says — point MODEL_PARAMS at a tune_model.py result to pin a tuned
# architecture instead (leave empty to use the config's model settings).
#
# Training is pinned to 5 epochs per trial: every trial trains for
# num_rounds x local_epoch = 1 x 5 epochs and is only then evaluated, so no
# trial can win by training longer. (The config has enable_fl: false, so rounds
# are just repeated epochs here; with FL enabled, split the 5 epochs across
# rounds instead.)
DATA_GROUPS=("RE2-TT")

CONFIG="configs/default.yaml"
MODEL_PARAMS=""            # e.g. outputs/splitrca_tune_model_lstm/best_model_params.json
OBJECTIVE="f1"             # f1 | det_fa

DATA_GROUP="${DATA_GROUPS[$SLURM_ARRAY_TASK_ID]}"
STUDY_NAME="splitrca_tune_detection_${DATA_GROUP}"
DB_PATH="outputs/${STUDY_NAME}/${STUDY_NAME}.db"

mkdir -p "outputs/${STUDY_NAME}"

EXTRA_ARGS=()
if [[ -n "$MODEL_PARAMS" ]]; then
    EXTRA_ARGS+=(--model_params_file "$MODEL_PARAMS")
fi

echo "=========================================="
echo " Array task       : $SLURM_ARRAY_TASK_ID"
echo " Dataset          : $DATA_GROUP"
echo " Config           : $CONFIG"
echo " Model params     : ${MODEL_PARAMS:-<from config>}"
echo " Objective        : $OBJECTIVE"
echo " Node alarm count : 1 (fixed by tune_detection.py)"
echo " Study name       : $STUDY_NAME"
echo " Storage          : sqlite:///$DB_PATH"
echo " Training         : 1 round x 5 local epochs"
echo " Workers          : 4"
echo "=========================================="

python scripts/tune_detection.py \
    --config "$CONFIG" \
    --data_group "$DATA_GROUP" \
    --objective "$OBJECTIVE" \
    --study_name "$STUDY_NAME" \
    --storage "sqlite:///$DB_PATH" \
    --n_trials 100 \
    --n_jobs 4 \
    --num_rounds 1 \
    --local_epoch 5 \
    --seed 123 \
    "${EXTRA_ARGS[@]}"

echo "=== Job completed at $(date) ==="
