#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_adaptation
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-11
#SBATCH --output=slurm_logs/adaptation.%A_%a.out
#SBATCH --error=slurm_logs/adaptation.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# Service-local adaptation experiment (scripts/service_adaptation.py).
# Per dataset config: N_SEEDS splitrca tasks + 1 zscore baseline task (zscore
# fitting is deterministic, one seed is enough). N_SERVICES randomly chosen
# services per run, the same for every seed and method.
# --array must be 0-(len(CONFIGS) * (N_SEEDS + 1) - 1).
#
# Submit from the repository root:
#   sbatch slurm/slurm_service_adaptation.sh
# Table afterwards:
#   python scripts/service_adaptation_table.py --results outputs/service_adaptation/<data_group>/results.csv

set -euo pipefail

echo "=== SLURM service adaptation started on $(hostname) at $(date) ==="

: "${SLURM_SUBMIT_DIR:?run this script through sbatch}"
REPO_DIR="$SLURM_SUBMIT_DIR"
if [[ ! -f "$REPO_DIR/scripts/service_adaptation.py" ]]; then
    echo "Submit from the splitrca repository root; scripts/service_adaptation.py not found in $REPO_DIR" >&2
    exit 1
fi
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p slurm_logs

CONFIGS=("configs/re2-ob.yaml" "configs/re2-tt.yaml" "configs/rcabench.yaml")
N_SEEDS=3
N_SERVICES=5
DROP_FRAC=0.5
SHIFTS="smooth noise seasonal spikes feature"

CONFIG="${CONFIGS[$((SLURM_ARRAY_TASK_ID / (N_SEEDS + 1)))]}"
TASK_IN_CONFIG=$((SLURM_ARRAY_TASK_ID % (N_SEEDS + 1)))
if (( TASK_IN_CONFIG < N_SEEDS )); then
    METHOD=splitrca
    SEED_INDEX=$TASK_IN_CONFIG
else
    METHOD=zscore
    SEED_INDEX=0
fi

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
echo " Method     : $METHOD"
echo " Seed index : $SEED_INDEX"
echo " Services   : $N_SERVICES  (drop_frac $DROP_FRAC)"
echo " Shifts     : $SHIFTS"
echo "=========================================="

python scripts/service_adaptation.py --method "$METHOD" --config "$CONFIG" \
    --seed_index "$SEED_INDEX" --n_services "$N_SERVICES" --drop_frac "$DROP_FRAC" --shifts $SHIFTS

echo "=== Job completed at $(date) ==="
