#!/bin/bash -l
#SBATCH --job-name=splitrca_ablation
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --array=0-59
#SBATCH --time=0-72:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --output=slurm_logs/ablation_vsc.%A_%a.out
#SBATCH --error=slurm_logs/ablation_vsc.%A_%a.err

set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/slurm_ablation.sh"
