#!/bin/bash -l
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 sensitivity|ablation|perturbation REPOSITORY_DIRECTORY" >&2
    exit 2
fi
EXPERIMENT="$1"
REPO_DIR="$2"
if [[ "$EXPERIMENT" != "sensitivity" && "$EXPERIMENT" != "ablation" && "$EXPERIMENT" != "perturbation" ]]; then
    echo "Unknown experiment type: $EXPERIMENT" >&2
    exit 2
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

if [[ ! -f "$REPO_DIR/main.py" || ! -d "$REPO_DIR/outputs" ]]; then
    echo "Repository or output directory not found under $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "=== Aggregating $EXPERIMENT results on $(hostname) at $(date) ==="
if [[ "$EXPERIMENT" == "sensitivity" ]]; then
    python scripts/aggregate_sensitivity.py \
        --root outputs/sensitivity_study_tpr \
        --out outputs/sensitivity_study_tpr/reports
elif [[ "$EXPERIMENT" == "perturbation" ]]; then
    python scripts/summarize_onset_perturbation.py \
        --root outputs/onset_perturbation
else
    python scripts/aggregate_ablation.py \
        --root outputs/ablation_study_tpr \
        --out outputs/ablation_study_tpr/reports
fi
echo "=== Aggregation completed at $(date) ==="
