#!/bin/bash -l
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 sensitivity|ablation" >&2
    exit 2
fi
EXPERIMENT="$1"
if [[ "$EXPERIMENT" != "sensitivity" && "$EXPERIMENT" != "ablation" ]]; then
    echo "Unknown experiment type: $EXPERIMENT" >&2
    exit 2
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ ! -d "$REPO_DIR/outputs" ]]; then
    echo "Output directory not found under $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "=== Aggregating $EXPERIMENT results on $(hostname) at $(date) ==="
if [[ "$EXPERIMENT" == "sensitivity" ]]; then
    python scripts/aggregate_sensitivity.py \
        --root outputs/sensitivity_study \
        --out outputs/sensitivity_study/reports
else
    python scripts/aggregate_ablation.py \
        --root outputs/ablation_study \
        --out outputs/ablation_study/reports
fi
echo "=== Aggregation completed at $(date) ==="
