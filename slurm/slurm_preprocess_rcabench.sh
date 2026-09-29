#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=preprocess_rcabench
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0-24:00:00
#SBATCH --output=slurm_logs/preprocess_rcabench.%j.out
#SBATCH --error=slurm_logs/preprocess_rcabench.%j.err

# RCABench preprocessing (preprocess/rcabench.py) as ONE job: the chronological
# train/val/test split and dataset_manifest.json are computed over all cases
# together, so the dataset cannot be sharded across array tasks. Cases are
# processed in parallel by a process pool of NUM_WORKERS inside this job.
#
# Reads   <repo>/data/rcabench/<case>/
# Writes  <repo>/processed_data/RCABENCH/RCABENCH/
#
# Existing processed cases are always overwritten.
#
# Submit from the repository root:
#   sbatch slurm/slurm_preprocess_rcabench.sh
# Optional: NUM_WORKERS (default: the allocated CPUs),
#           CASE_IDS="case_a case_b" to preprocess only those case directories.

set -euo pipefail

echo "=== SLURM RCABench preprocess started on $(hostname) at $(date) ==="

: "${SLURM_SUBMIT_DIR:?run this script through sbatch}"
REPO_DIR="$SLURM_SUBMIT_DIR"
if [[ ! -f "$REPO_DIR/run_preprocess.py" || ! -f "$REPO_DIR/preprocess/rcabench.py" ]]; then
    echo "Submit from the splitrca repository root; run_preprocess.py not found in $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p slurm_logs

if [[ ! -d data/rcabench ]]; then
    echo "RCABench source directory not found: $REPO_DIR/data/rcabench" >&2
    exit 1
fi

NUM_WORKERS="${NUM_WORKERS:-$SLURM_CPUS_PER_TASK}"
CASE_ARGS=()
if [[ -n "${CASE_IDS:-}" ]]; then
    read -r -a CASE_LIST <<< "$CASE_IDS"
    CASE_ARGS=(--rcabench_case_ids "${CASE_LIST[@]}")
fi

# conda's activate hooks read unset variables (e.g. LD_LIBRARY_PATH), so
# nounset is off only while activating.
set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
set -u
echo "Using Python: $(which python)"

echo "=========================================="
echo " Repository   : $REPO_DIR"
echo " Source cases : $(find data/rcabench/ -mindepth 1 -maxdepth 1 -type d | wc -l)"
echo " Selected     : ${CASE_IDS:-all}"
echo " Workers      : $NUM_WORKERS"
echo " Output       : processed_data/RCABENCH/RCABENCH"
echo "=========================================="

# RCABench has a fixed 5s input frequency (preprocess/rcabench.py INPUT_FREQ).
python run_preprocess.py \
    --data_group rcabench \
    --mode extract \
    --input_freq 5s \
    --datapath data \
    --processed_dir processed_data \
    --num_workers "$NUM_WORKERS" \
    --overwrite \
    ${CASE_ARGS[@]+"${CASE_ARGS[@]}"}

echo "=== RCABench preprocess completed at $(date) ==="
