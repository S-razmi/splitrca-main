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


echo "=== SLURM job started on $(hostname) at $(date) ==="
mkdir -p slurm_logs

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

if [[ -f main.py && -f scripts/tune.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p slurm_logs

# ── Normalization × Dataset grid ──────────────────────────────────────────────
NORMALIZATIONS=(train_normal window)   # 2  (indices 0-1)
DATASETS=(RE2-OB RE2-SS RE2-TT)        # 3  (indices 0-2)

N_DATASETS=${#DATASETS[@]}    # 3
NORM_IDX=$(( SLURM_ARRAY_TASK_ID / N_DATASETS ))
DATASET_IDX=$(( SLURM_ARRAY_TASK_ID % N_DATASETS ))

NORMALIZATION="${NORMALIZATIONS[$NORM_IDX]}"
DATASET="${DATASETS[$DATASET_IDX]}"
DATA_PATH="processed_data"

# Include normalization in study name so Optuna DBs don't collide
STUDY_NAME="splitrca_tune_5s_${DATASET}_${NORMALIZATION}"

echo "=========================================="
echo " Array task    : $SLURM_ARRAY_TASK_ID"
echo " Normalization : $NORMALIZATION  (index $NORM_IDX)"
echo " Dataset       : $DATASET  (index $DATASET_IDX)"
echo " Study name    : $STUDY_NAME"
echo " Output root   : outputs/${STUDY_NAME} (created by Python)"
echo " Workers       : 4"
echo "=========================================="

# -u: unbuffered output so logs appear immediately in SLURM files.
python -u scripts/tune.py \
    --data_group "$DATASET" \
    --study_name "$STUDY_NAME" \
    --processed_dir "processed_data"\
    --n_trials 100 \
    --n_jobs 4 \
    --num_rounds 5 \
    --seed 123 \
    --input_freq "$INPUT_FREQ" \
    --normalization "$NORMALIZATION"

echo "=== Job completed at $(date) ==="
