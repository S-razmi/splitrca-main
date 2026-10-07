#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_perturbation
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-89
#SBATCH --output=slurm_logs/perturbation.%A_%a.out
#SBATCH --error=slurm_logs/perturbation.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# Onset-perturbation experiment: one array task per (method, dataset, CV fold, repeat).
# Each task trains + tests that fold (scripts/perturbation_run.py) and re-ranks its
# test cases with the oracle onset shifted by 0, +/-5, 15, 30, 60, 90 s.
# Submit through slurm/launch_perturbation.sh (adds the dependent report job).

set -eo pipefail

echo "=== SLURM perturbation job started on $(hostname) at $(date) ==="

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

: "${SPLITRCA_REPO_DIR:?SPLITRCA_REPO_DIR must be exported by launch_perturbation.sh}"
REPO_DIR="$(cd "$SPLITRCA_REPO_DIR" && pwd)"
if [[ ! -f "$REPO_DIR/scripts/perturbation_run.py" ]]; then
    echo "scripts/perturbation_run.py not found under $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p slurm_logs

METHODS=("splitrca" "centralized")
CONFIGS=("configs/re2-ob.yaml" "configs/re2-tt.yaml" "configs/rcabench.yaml")
N_FOLDS=3
N_REPEATS=5
N_TASKS=$(( ${#METHODS[@]} * ${#CONFIGS[@]} * N_FOLDS * N_REPEATS ))
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= N_TASKS )); then
    echo "Array task $SLURM_ARRAY_TASK_ID is outside the valid range 0-$((N_TASKS - 1))" >&2
    exit 1
fi

# task = ((method * n_configs + config) * n_folds + fold) * n_repeats + repeat
IDX=$SLURM_ARRAY_TASK_ID
REPEAT=$(( IDX % N_REPEATS )); IDX=$(( IDX / N_REPEATS ))
FOLD=$(( IDX % N_FOLDS ));     IDX=$(( IDX / N_FOLDS ))
CONFIG="${CONFIGS[$(( IDX % ${#CONFIGS[@]} ))]}"
METHOD="${METHODS[$(( IDX / ${#CONFIGS[@]} ))]}"

# Evaluation reads the RE2 trace edge cache; fail before training if it is incomplete.
python preprocess/build_re2_trace_edges.py --datasets RE2-OB RE2-TT --check

echo "=========================================="
echo " Array task : $SLURM_ARRAY_TASK_ID"
echo " Method     : $METHOD"
echo " Config     : $CONFIG"
echo " Fold       : $FOLD"
echo " Repeat     : $REPEAT"
echo "=========================================="

python scripts/perturbation_run.py \
    --method "$METHOD" \
    --fold "$FOLD" \
    --repeat_index "$REPEAT" \
    --config "$CONFIG" \
    --num_repeats "$N_REPEATS" \
    --cross_validation true \
    --test \
    --save_pickles \
    --no_save_weights

echo "=== Job completed successfully at $(date) ==="
