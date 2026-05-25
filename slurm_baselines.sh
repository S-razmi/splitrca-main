#!/bin/bash -l
#SBATCH --partition=IFIcpu
#SBATCH --job-name=rca_baselines
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-83          # 28 methods × 3 datasets = 84 tasks (0-indexed)
#SBATCH --output=slurm_logs/baselines.%N.%A_%a.out
#SBATCH --error=slurm_logs/baselines.%N.%A_%a.err
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=4     # matches --workers below
#SBATCH --mem=16G

echo "=== SLURM baselines started on $(hostname) at $(date) ==="
echo "SLURM_ARRAY_TASK_ID : $SLURM_ARRAY_TASK_ID"

# ── Environment ───────────────────────────────────────────────────────────────
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

# ── Resolve repo root ─────────────────────────────────────────────────────────
if [[ -f RCAEval/run_baselines.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/fedrca" ]]; then
    REPO_DIR="$HOME/fedrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs

# ── Method × Dataset mapping ──────────────────────────────────────────────────
# 28 methods (index 0-27)
METHODS=(
    baro
    causalrca
    circa
    cloudranger
    cmlp_pagerank
    dummy
    e_diagnosis
    easyrca
    fci_pagerank
    fci_randomwalk
    ges_pagerank
    granger_pagerank
    granger_randomwalk
    lingam_pagerank
    lingam_randomwalk
    micro_diag
    microcause
    microrank
    mscred
    nsigma
    ntlr_pagerank
    ntlr_randomwalk
    pc_pagerank
    pc_randomwalk
    pdiagnose
    rcd
    run
    tracerca
)

# 3 datasets (index 0-2)
DATASETS=(re2-ob re2-ss re2-tt)

N_DATASETS=${#DATASETS[@]}   # 3
METHOD_IDX=$(( SLURM_ARRAY_TASK_ID / N_DATASETS ))
DATASET_IDX=$(( SLURM_ARRAY_TASK_ID % N_DATASETS ))

METHOD="${METHODS[$METHOD_IDX]}"
DATASET="${DATASETS[$DATASET_IDX]}"

echo "=========================================="
echo " Array task  : $SLURM_ARRAY_TASK_ID"
echo " Method      : $METHOD  (index $METHOD_IDX)"
echo " Dataset     : $DATASET  (index $DATASET_IDX)"
echo " Workers     : 4"
echo " Output base : outputs/baselines"
echo "=========================================="

# ── Run ───────────────────────────────────────────────────────────────────────
python RCAEval/run_baselines.py \
    --method  "$METHOD"  \
    --dataset "$DATASET" \
    --split   test       \
    --workers 4

echo "=== Job completed at $(date) ==="
