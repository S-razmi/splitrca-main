#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=rca_baselines
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --output=slurm_logs/baselines.%A_%a.out
#SBATCH --error=slurm_logs/baselines.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --mem=64G

set -euo pipefail

echo "=== SLURM baseline aggregation started on $(hostname) at $(date) ==="

# ── Environment ───────────────────────────────────────────────────────────────
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rcaeval

echo "Using Python: $(which python)"

# ── Resolve repo root ─────────────────────────────────────────────────────────
if [[ -z "${SPLITRCA_REPO_DIR+x}" ]]; then
    echo "Required variable is not set: SPLITRCA_REPO_DIR" >&2
    exit 1
fi
REPO_DIR="$SPLITRCA_REPO_DIR"
if [[ ! -f "$REPO_DIR/scripts/aggregate_baselines.py" ]]; then
    echo "Required campaign file does not exist: $REPO_DIR/scripts/aggregate_baselines.py" >&2
    exit 1
fi
cd "$REPO_DIR"
mkdir -p slurm_logs/baselines

echo "Aggregating RE2-TT results from outputs/baselines_repeats …"
python scripts/aggregate_baselines.py \
    --base-dir outputs/baselines_repeats \
    --dataset re2-tt

echo "=== Aggregation completed at $(date) ==="
