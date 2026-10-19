#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=splitrca_centralized
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-44
#SBATCH --output=slurm_logs/centralized.%A_%a.out
#SBATCH --error=slurm_logs/centralized.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# Centralized splitrca baseline (baselines/centralized/run.py), one array task
# per (dataset, repeat, CV fold). The 45 tasks cover three datasets, five seeds,
# and all three folds. Results go to
# <outbase>/centralized/<data_group>/...
#
# Submit from the repository root:
#   sbatch slurm/slurm_centralized.sh

set -euo pipefail

echo "=== SLURM centralized baseline started on $(hostname) at $(date) ==="

: "${SLURM_SUBMIT_DIR:?run this script through sbatch}"
REPO_DIR="$SLURM_SUBMIT_DIR"
if [[ ! -f "$REPO_DIR/baselines/centralized/run.py" ]]; then
    echo "Submit from the splitrca repository root; baselines/centralized/run.py not found in $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p slurm_logs

CONFIGS=(
    "configs/re2-ob.yaml"
    "configs/re2-tt.yaml"
    "configs/rcabench.yaml"
)
N_FOLDS=3
NUM_REPEATS=5
BASE_SEED=123
N_TASKS=$(( ${#CONFIGS[@]} * N_FOLDS * NUM_REPEATS ))
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= N_TASKS )); then
    echo "Array task $SLURM_ARRAY_TASK_ID is outside the valid range 0-$((N_TASKS - 1))" >&2
    exit 1
fi

# task = (dataset * N_FOLDS + fold) * NUM_REPEATS + repeat
IDX=$SLURM_ARRAY_TASK_ID
REPEAT_INDEX=$(( IDX % NUM_REPEATS )); IDX=$(( IDX / NUM_REPEATS ))
FOLD=$(( IDX % N_FOLDS ));             IDX=$(( IDX / N_FOLDS ))
CONFIG="${CONFIGS[$IDX]}"
RUN_GROUP="slurm_${SLURM_ARRAY_JOB_ID}_repeats${NUM_REPEATS}_cv${N_FOLDS}_seed${BASE_SEED}"

export PATH=/usr/local/cuda-12.1/bin:$PATH
# conda's activate hooks read unset variables (e.g. LD_LIBRARY_PATH), so
# nounset is off only while activating.
set +u
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
set -u
echo "Using Python: $(which python)"

# Evaluation reads the RE2 trace edge cache; fail early if it is incomplete.
python preprocess/build_re2_trace_edges.py --datasets RE2-OB RE2-TT --check

echo "=========================================="
echo " Array task : $SLURM_ARRAY_TASK_ID"
echo " Config     : $CONFIG"
echo " Repeat     : $REPEAT_INDEX/$((NUM_REPEATS - 1))"
echo " Fold       : $FOLD/$((N_FOLDS - 1))"
echo " Run group  : $RUN_GROUP"
echo "=========================================="

python -m baselines.centralized.run \
    --config "$CONFIG" \
    --seed "$BASE_SEED" \
    --num_repeats "$NUM_REPEATS" \
    --cross_validation true \
    --test \
    --fold "$FOLD" \
    --repeat_index "$REPEAT_INDEX" \
    --run_group "$RUN_GROUP"

echo "=== Job completed at $(date) ==="
