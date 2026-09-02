#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_grid_model
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-127
#SBATCH --output=slurm_logs/grid_model.%N.%A_%a.out
#SBATCH --error=slurm_logs/grid_model.%N.%A_%a.err
#SBATCH --time=0-02:00:00
#SBATCH --mem=32G

# ── One SLURM array task = one fixed (model, hyperparameter) config ────────
#
# Before submitting, build the manifest ONCE on the login node:
#   python scripts/grid_configs.py --outbase outputs --data_group RE2-TT
# It prints the total job count N; submit with:
#   sbatch --array=0-$((N-1)) slurm/slurm_tune_model_grid.sh
#
# After the array completes, aggregate results with:
#   python scripts/aggregate_model_results.py --outbase outputs

echo "=== SLURM grid_model job started on $(hostname) at $(date) ==="
mkdir -p slurm_logs

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

if [[ -f main.py && -f scripts/run_model_config.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p slurm_logs

MANIFEST="outputs/grid_manifest.json"

if [[ ! -f "$MANIFEST" ]]; then
    echo "ERROR: $MANIFEST not found. Generate it first with:"
    echo "  python scripts/grid_configs.py --outbase outputs --data_group <DATASET>"
    exit 1
fi

echo "=========================================="
echo " Array task : $SLURM_ARRAY_TASK_ID"
echo " Manifest   : $MANIFEST"
echo "=========================================="

python scripts/run_model_config.py \
    --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID" \
    --outbase outputs \
    --num_rounds 5 \
    --seed 123 \
    --from_cache True

echo "=== Job completed at $(date) ==="
