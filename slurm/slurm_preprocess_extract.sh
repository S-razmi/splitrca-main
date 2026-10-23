#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=preprocess_extract
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
# 3 datasets x 30 shards (3 runs/shard for RE2's 90 runs/dataset) = 90 tasks.
#SBATCH --array=0-89
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=0-02:00:00
#SBATCH --output=slurm_logs/preprocess_extract.%x.%A_%a.out
#SBATCH --error=slurm_logs/preprocess_extract.%x.%A_%a.err

echo "=== SLURM preprocess (extract, sharded) started on $(hostname) at $(date) ==="

echo "Using Python: $(which python)"

if [[ -f run_preprocess.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

mkdir -p slurm_logs

# ── One task per (dataset, shard) — extraction runs in parallel array tasks ──
DATASETS=("RE2-OB" "RE2-SS" "RE2-TT")
NUM_SHARDS="${NUM_SHARDS:-30}"
INPUT_FREQ="${INPUT_FREQ:-1s}"
NUM_WORKERS="${NUM_WORKERS:-4}"

DATASET_IDX=$(( SLURM_ARRAY_TASK_ID / NUM_SHARDS ))
SHARD_IDX=$(( SLURM_ARRAY_TASK_ID % NUM_SHARDS ))
DATASET="${DATASETS[$DATASET_IDX]}"

echo "=========================================="
echo " Array task   : $SLURM_ARRAY_TASK_ID"
echo " Dataset      : $DATASET"
echo " Shard        : $SHARD_IDX / $NUM_SHARDS"
echo " Input freq   : $INPUT_FREQ"
echo " Workers      : $NUM_WORKERS"
echo "=========================================="

# The dataset's log template map (processed_data/RE2/<dataset>/log_template_map.parquet)
# is fitted on all runs first if it does not exist yet; every shard computes the same map.
python run_preprocess.py \
    --data_group "$DATASET" \
    --mode extract \
    --num_workers "$NUM_WORKERS" \
    --input_freq "$INPUT_FREQ" \
    --num_shards "$NUM_SHARDS" \
    --shard_idx "$SHARD_IDX"

echo "=== Job $SLURM_ARRAY_TASK_ID ($DATASET shard $SHARD_IDX) completed at $(date) ==="
