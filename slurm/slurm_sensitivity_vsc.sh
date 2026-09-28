#!/bin/bash -l
#SBATCH --job-name=splitrca_sensitivity
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --array=0-23
#SBATCH --time=0-72:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --output=slurm_logs/sensitivity_vsc.%A_%a.out
#SBATCH --error=slurm_logs/sensitivity_vsc.%A_%a.err

set -eo pipefail
: "${SPLITRCA_REPO_DIR:?SPLITRCA_REPO_DIR must be exported by launch_sensitivity.sh}"
REPO_DIR="$(cd "$SPLITRCA_REPO_DIR" && pwd)"
TARGET="$REPO_DIR/slurm/slurm_sensitivity.sh"
if [[ ! -f "$TARGET" ]]; then
    echo "Sensitivity launcher not found at $TARGET" >&2
    exit 1
fi
exec bash "$TARGET"
