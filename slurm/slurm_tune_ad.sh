#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=tune_ad
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-14          # 5 methods × 3 datasets = 15 tasks (0-indexed)
#SBATCH --output=slurm_logs/tune_ad.%N.%A_%a.out
#SBATCH --error=slurm_logs/tune_ad.%N.%A_%a.err
#SBATCH --time=0-24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G

echo "=== tune_ad started on $(hostname) at $(date) ==="
echo "SLURM_ARRAY_TASK_ID : $SLURM_ARRAY_TASK_ID"

# ── Environment ───────────────────────────────────────────────────────────────
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

# ── Resolve repo root ─────────────────────────────────────────────────────────
if [[ -f tune_ad.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs

# ── Method × Dataset grid ─────────────────────────────────────────────────────
METHODS=(nsigma spot birch unibcp bocpd)   # 5  (indices 0-4)
DATASETS=(re2-ob re2-ss re2-tt)            # 3  (indices 0-2)

N_DATASETS=${#DATASETS[@]}   # 3
METHOD_IDX=$(( SLURM_ARRAY_TASK_ID / N_DATASETS ))
DATASET_IDX=$(( SLURM_ARRAY_TASK_ID % N_DATASETS ))

METHOD="${METHODS[$METHOD_IDX]}"
DATASET="${DATASETS[$DATASET_IDX]}"

# Per-study SQLite so each (method, dataset) pair has its own Optuna storage.
STUDY_NAME="tune_ad_${METHOD}_${DATASET}"
OUT_DIR="outputs/ad_tuning/${STUDY_NAME}"
DB_PATH="${OUT_DIR}/study.db"

mkdir -p "$OUT_DIR"

echo "=========================================="
echo " Array task  : $SLURM_ARRAY_TASK_ID"
echo " Method      : $METHOD  (index $METHOD_IDX)"
echo " Dataset     : $DATASET  (index $DATASET_IDX)"
echo " Study name  : $STUDY_NAME"
echo " Storage     : sqlite:///$DB_PATH"
echo " Output      : $OUT_DIR"
echo "=========================================="

python tune_ad.py \
    --method        "$METHOD"          \
    --dataset       "$DATASET"         \
    --objective     delay              \
    --calibration   supervised         \
    --use-processed                    \
    --n_trials      150                \
    --length        20                 \
    --study_name    "$STUDY_NAME"      \
    --storage       "sqlite:///$DB_PATH" \
    --out_dir       "outputs/ad_tuning"

echo "=== Job completed at $(date) ==="
