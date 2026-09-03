#!/bin/bash -l
#SBATCH --job-name=tune
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --array=0-5            # 2 normalizations × 3 datasets = 6 tasks (0-indexed)
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --time=0-72:00:00
#SBATCH --mem=128
#SBATCH --gres=gpu:1
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --output=slurm_logs/%x/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x/%x_%A_%a.err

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

# Dataset(s) used for every model's tuning run — override here if needed.
DATA_GROUP="RE2-TT"

MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
STUDY_NAME="splitrca_tune_model_${MODEL}"
DB_PATH="outputs/${STUDY_NAME}/${STUDY_NAME}.db"
ALGO_PARAMS_FILE="outputs/splitrca_tune_${DATA_GROUP}/best_hyperparams.txt"

mkdir -p "outputs/${STUDY_NAME}"

echo "=========================================="
echo " Array task       : $SLURM_ARRAY_TASK_ID"
echo " Model             : $MODEL"
echo " Dataset           : $DATA_GROUP"
echo " Study name        : $STUDY_NAME"
echo " Storage           : sqlite:///$DB_PATH"
echo " Algo params file  : $ALGO_PARAMS_FILE"
echo " Workers           : 4"
echo "=========================================="

python scripts/tune_model.py \
    --model "$MODEL" \
    --data_group "$DATA_GROUP" \
    --study_name "$STUDY_NAME" \
    --storage "sqlite:///$DB_PATH" \
    --algo_params_file "$ALGO_PARAMS_FILE" \
    --n_trials 100 \
    --n_jobs 4 \
    --num_rounds 10 \
    --seed 123 \
    --from_cache True

echo "=== Job completed at $(date) ==="
