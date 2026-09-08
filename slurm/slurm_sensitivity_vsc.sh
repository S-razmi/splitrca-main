#!/bin/bash -l
#SBATCH --job-name=splitrca_sensitivity
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --array=0-65
#SBATCH --time=0-72:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --output=slurm_logs/sensitivity_vsc.%A_%a.out
#SBATCH --error=slurm_logs/sensitivity_vsc.%A_%a.err

set -eo pipefail
: "${HOME:?HOME must be set to the VSC user home directory}"
REPO_DIR="$HOME/fedrca"
TARGET="$REPO_DIR/slurm/slurm_sensitivity.sh"
if [[ ! -f "$TARGET" ]]; then
    echo "Sensitivity launcher not found at $TARGET" >&2
    exit 1
fi
exec bash "$TARGET"
