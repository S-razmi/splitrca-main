#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_tune_model
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-3
#SBATCH --output=slurm_logs/tune_model.%A_%a.out
#SBATCH --error=slurm_logs/tune_model.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

echo "=== SLURM tune_model job started on $(hostname) at $(date) ==="
mkdir -p slurm_logs

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

if [[ -f main.py && -f scripts/tune_model.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p slurm_logs

# ── One job per model family ──────────────────────────────────────────────
# "tcn" is the CNN-based node model.
MODELS=("lstm" "gru" "tcn" "transformer")

# Pipeline settings (dataset, window, normalisation, ...) come from CONFIG;
# only the Optuna settings and the model family are given here. Any config
# key can still be overridden by appending --<key> <value> below.
CONFIG="configs/default.yaml"
DATA_GROUP="RE2-TT"

MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
STUDY_NAME="splitrca_tune_model_${MODEL}"
DB_PATH="outputs/${STUDY_NAME}/${STUDY_NAME}.db"

mkdir -p "outputs/${STUDY_NAME}"

echo "=========================================="
echo " Array task       : $SLURM_ARRAY_TASK_ID"
echo " Model             : $MODEL"
echo " Dataset           : $DATA_GROUP"
echo " Config            : $CONFIG"
echo " Study name        : $STUDY_NAME"
echo " Storage           : sqlite:///$DB_PATH"
echo " Workers           : 4"
echo "=========================================="

python scripts/tune_model.py \
    --config "$CONFIG" \
    --model "$MODEL" \
    --data_group "$DATA_GROUP" \
    --study_name "$STUDY_NAME" \
    --storage "sqlite:///$DB_PATH" \
    --n_trials 100 \
    --n_jobs 4 \
    --num_rounds 10 \
    --seed 123

echo "=== Job completed at $(date) ==="
