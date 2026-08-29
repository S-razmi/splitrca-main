#!/bin/bash -l
#SBATCH --job-name=baseline_agg
#SBATCH --partition=zen3_0512
#SBATCH --qos=zen3_0512
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/baselines/%x_%j.out
#SBATCH --error=slurm_logs/baselines/%x_%j.err

echo "=== SLURM baseline aggregation started on $(hostname) at $(date) ==="

# ── Environment ───────────────────────────────────────────────────────────────
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rcaeval

echo "Using Python: $(which python)"

# ── Resolve repo root ─────────────────────────────────────────────────────────
if [[ -f aggregate_baselines.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs/baselines

echo "Aggregating results from outputs/baselines_repeats …"
python aggregate_baselines.py --base-dir outputs/baselines_repeats

echo "=== Aggregation completed at $(date) ==="
