#!/bin/bash -l
#SBATCH --job-name=splitrca_trace_cache
#SBATCH --time=0-12:00:00
#SBATCH --mem=64G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -euo pipefail

: "${SPLITRCA_REPO_DIR:?SPLITRCA_REPO_DIR must be exported by a study launcher}"
: "${TRACE_WINDOW_SECONDS:?TRACE_WINDOW_SECONDS must be exported by a study launcher}"
REPO_DIR="$(cd "$SPLITRCA_REPO_DIR" && pwd)"
if [[ ! -f "$REPO_DIR/scripts/precompute_trace_edges.py" ]]; then
    echo "Trace-cache builder not found under $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ml

echo "=== Trace-cache build started on $(hostname) at $(date) ==="
echo "Using repository: $REPO_DIR"
echo "Using Python: $(which python)"
IFS=: read -r -a WINDOW_SECONDS <<< "$TRACE_WINDOW_SECONDS"
if (( ${#WINDOW_SECONDS[@]} == 0 )); then
    echo "TRACE_WINDOW_SECONDS did not contain any window sizes" >&2
    exit 1
fi
python scripts/precompute_trace_edges.py \
    --dataset RE2-TT \
    --datapath data \
    --processed_dir processed_data \
    --cache_dir cache/trace_edges \
    --window_sec "${WINDOW_SECONDS[@]}" \
    --onset_offset_sec 0
echo "=== Trace-cache build completed at $(date) ==="
