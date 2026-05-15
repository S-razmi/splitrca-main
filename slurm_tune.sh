#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=fedrca_tune
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-2
#SBATCH --output=slurm_logs/tune.%N.%A_%a.out
#SBATCH --error=slurm_logs/tune.%N.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --cpus-per-task=50
#SBATCH --mem=128G

echo "=== SLURM job started on $(hostname) at $(date) ==="
mkdir -p slurm_logs

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

if [[ -f main.py && -f tune.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/fedrca" ]]; then
    REPO_DIR="$HOME/fedrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs

# ── One job per RE2 dataset ───────────────────────────────────────────────────
DATASETS=("RE2-OB" "RE2-SS" "RE2-TT")

DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
STUDY_NAME="fedrca_tune_${DATASET}"
DB_PATH="outputs/${STUDY_NAME}/${STUDY_NAME}.db"

mkdir -p "outputs/${STUDY_NAME}"

echo "=========================================="
echo " Array task  : $SLURM_ARRAY_TASK_ID"
echo " Dataset     : $DATASET"
echo " Study name  : $STUDY_NAME"
echo " Storage     : sqlite:///$DB_PATH"
echo " Workers     : 50"
echo "=========================================="

python tune.py \
    --data_group "$DATASET" \
    --study_name "$STUDY_NAME" \
    --storage "sqlite:///$DB_PATH" \
    --n_trials 300 \
    --n_jobs 50 \
    --num_rounds 1 \
    --seed 123 \
    --from_cache True

echo "=== Job completed at $(date) ==="
