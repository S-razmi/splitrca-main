#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=fedrca_pr_sweep
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-11
#SBATCH --output=slurm_logs/slurm.%N.%A_%a.out
#SBATCH --error=slurm_logs/slurm.%N.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

echo "=== SLURM job started on $(hostname) at $(date) ==="
mkdir -p slurm_logs

# Load correct CUDA version
export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

# Initialize and activate Conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

# Debug: verify environment
echo "Using Python: $(which python)"
python -c "import sys; print('Python exec:', sys.executable)"
python -c "import transformers; print('Transformers version:', __import__('transformers').__version__)"

cd fedrca

# ── per-dataset hyperparameters ───────────────────────────────────────────────
source slurm_dataset_config.sh

# ── sweep parameters ─────────────────────────────────────────────────────────
DATASETS=("RE2-OB" "RE2-SS" "RE2-TT")
PR_VALUES=(0 0.25 0.5 0.75)

DATASET_IDX=$(( SLURM_ARRAY_TASK_ID / 4 ))
PR_IDX=$(( SLURM_ARRAY_TASK_ID % 4 ))

DATASET="${DATASETS[$DATASET_IDX]}"
PR="${PR_VALUES[$PR_IDX]}"
OUTBASE="outputs/pagerank_sweep"

BS="${BASELINE_SAMPLES[$DATASET]}"
WS="${WINDOW_SIZE[$DATASET]}"
NWS="${NORM_WINDOW_SIZE[$DATASET]}"

echo "=========================================="
echo " SLURM array task        : $SLURM_ARRAY_TASK_ID"
echo " Dataset                 : $DATASET"
echo " PageRank alpha          : $PR"
echo " baseline_samples        : $BS"
echo " window_size             : $WS"
echo " normalization_window_size: $NWS"
echo " threshold_multiplier    : $THRESHOLD_MULTIPLIER"
echo " Output base             : $OUTBASE/${DATASET}_pr${PR}"
echo "=========================================="

mkdir -p slurm_logs

python main.py \
    --data_group "$DATASET" \
    --pagerank_alpha "$PR" \
    --outbase "$OUTBASE/${DATASET}_pr${PR}" \
    --device gpu \
    --num_repeats 3 \
    --from_cache True \
    --baseline_samples "$BS" \
    --window_size "$WS" \
    --normalization_window_size "$NWS" \
    --threshold_multiplier "$THRESHOLD_MULTIPLIER"

echo "=== Job completed successfully at $(date) ==="
