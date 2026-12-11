#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_tune
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00

# One call of a tuning script (scripts/tune_model.py, tune_detection.py or tune_protocol.py), submitted by
# slurm/launch_tuning.sh. The arguments are the script and its flags; as an array task it adds
# --index <array task id>, so every candidate is its own job. The script itself runs the three inner folds of the
# tuning slice in three processes, which share the GPU and the CPUs of this job.

set -eo pipefail

echo "=== SLURM tuning job started on $(hostname) at $(date) ==="

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

: "${SPLITRCA_REPO_DIR:?SPLITRCA_REPO_DIR must be exported by launch_tuning.sh}"
REPO_DIR="$(cd "$SPLITRCA_REPO_DIR" && pwd)"
if [[ ! -f "$REPO_DIR/main.py" || ! -f "$REPO_DIR/scripts/tune_common.py" ]]; then
    echo "Repository files not found under $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

ARGS=("$@")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    ARGS+=(--index "$SLURM_ARRAY_TASK_ID")
fi
echo "Running: python ${ARGS[*]}"
python "${ARGS[@]}"

echo "=== Job completed successfully at $(date) ==="
