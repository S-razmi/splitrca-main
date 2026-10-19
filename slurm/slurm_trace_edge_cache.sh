#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=trace_edge_cache
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --output=slurm_logs/trace_edge_cache.%j.out
#SBATCH --error=slurm_logs/trace_edge_cache.%j.err

# Builds the RE2 trace edge cache (preprocess/build_re2_trace_edges.py) that
# trace-PageRank evaluation reads. Run it once before any experiment; the
# ablation/sensitivity launchers refuse to submit while the cache is incomplete.
#
# Reads   <repo>/data/<dataset>/<case>/<run>/traces.csv
# Writes  <repo>/processed_data/RE2/<dataset>/<case>/<run>/trace_edges.parquet
#
# Runs that already have a cache file are skipped unless OVERWRITE=1.
# Each worker peaks at ~1.2 GB RAM (largest RE2-TT traces).
#
# Submit from the repository root:
#   sbatch slurm/slurm_trace_edge_cache.sh
# Optional: DATASETS="RE2-OB RE2-TT" (default), NUM_WORKERS (default: the allocated CPUs),
#           OVERWRITE=1 to rebuild existing files.

set -euo pipefail

echo "=== SLURM trace edge cache started on $(hostname) at $(date) ==="

: "${SLURM_SUBMIT_DIR:?run this script through sbatch}"
REPO_DIR="$SLURM_SUBMIT_DIR"
if [[ ! -f "$REPO_DIR/preprocess/build_re2_trace_edges.py" ]]; then
    echo "Submit from the splitrca repository root; preprocess/build_re2_trace_edges.py not found in $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
export OMP_NUM_THREADS=1
mkdir -p slurm_logs

read -r -a DATASET_LIST <<< "${DATASETS:-RE2-OB RE2-TT}"
NUM_WORKERS="${NUM_WORKERS:-$SLURM_CPUS_PER_TASK}"
OVERWRITE_ARGS=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then
    OVERWRITE_ARGS=(--overwrite)
fi

# conda's activate hooks read unset variables (e.g. LD_LIBRARY_PATH), so
# nounset is off only while activating.
set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
set -u
echo "Using Python: $(which python)"

echo "=========================================="
echo " Repository : $REPO_DIR"
echo " Datasets   : ${DATASET_LIST[*]}"
echo " Workers    : $NUM_WORKERS"
echo " Overwrite  : ${OVERWRITE:-0}"
echo "=========================================="

python -W ignore::RuntimeWarning preprocess/build_re2_trace_edges.py \
    --datasets "${DATASET_LIST[@]}" \
    --processed_dir processed_data \
    --datapath data \
    --workers "$NUM_WORKERS" \
    ${OVERWRITE_ARGS[@]+"${OVERWRITE_ARGS[@]}"}

# Fails the job if any run still has no cache file.
python preprocess/build_re2_trace_edges.py --datasets "${DATASET_LIST[@]}" --check

echo "=== Trace edge cache completed at $(date) ==="
