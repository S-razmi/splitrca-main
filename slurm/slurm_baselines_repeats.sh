#!/bin/bash -l
#SBATCH --job-name=baseline
#SBATCH --partition=zen3_0512
#SBATCH --array=0-824          # 11 methods × 3 datasets × 5 seeds × 5 chunks = 825 tasks
#SBATCH --qos=zen3_0512
#SBATCH --time=72:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --mem=512G
#SBATCH --output=slurm_logs/baselines/%x_%A_%a.out
#SBATCH --error=slurm_logs/baselines/%x_%A_%a.err

echo "=== SLURM baselines_repeats started on $(hostname) at $(date) ==="
echo "SLURM_ARRAY_TASK_ID : $SLURM_ARRAY_TASK_ID"

# ── Environment ───────────────────────────────────────────────────────────────
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rcaeval

echo "Using Python: $(which python)"

# ── Resolve repo root ─────────────────────────────────────────────────────────
if [[ -f RCAEval/run_baselines.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs/baselines

# ── Method × Dataset × Seed mapping ──────────────────────────────────────────
# 11 methods (index 0-10)
METHODS=(
    baro
    mmbaro
    circa
    dummy
    microrank
    microrca
    nsigma
    pdiagnose
    rcd
    run
    tracerca
)

# 3 datasets (index 0-2)
DATASETS=(re2-ob re2-ss re2-tt)

# Seeds 123-127 (base_split_seed=123 is always constant; --seed controls algorithm RNG only)
BASE_SEED=123
N_SEEDS=5        # seeds: 123 124 125 126 127
N_CHUNKS=5       # each test split is divided into 5 contiguous chunks per task
N_DATASETS=${#DATASETS[@]}                          # 3
N_METHODS=${#METHODS[@]}                            # 11
N_PER_SEED=$(( N_CHUNKS ))                          # 5  (chunks within one seed)
N_PER_DATASET=$(( N_SEEDS * N_CHUNKS ))             # 25 (seeds × chunks per dataset)
N_PER_METHOD=$(( N_DATASETS * N_PER_DATASET ))      # 75 (datasets × seeds × chunks)

CHUNK_IDX=$(( SLURM_ARRAY_TASK_ID % N_CHUNKS ))
SEED_IDX=$(( (SLURM_ARRAY_TASK_ID / N_CHUNKS) % N_SEEDS ))
DATASET_IDX=$(( (SLURM_ARRAY_TASK_ID / N_PER_DATASET) % N_DATASETS ))
METHOD_IDX=$(( SLURM_ARRAY_TASK_ID / N_PER_METHOD ))

METHOD="${METHODS[$METHOD_IDX]}"
DATASET="${DATASETS[$DATASET_IDX]}"
SEED=$(( BASE_SEED + SEED_IDX ))   # seeds 123..127

OUT_DIR="outputs/baselines_repeats/${METHOD}/${DATASET}/seed${SEED}"
mkdir -p "$OUT_DIR"

echo "=========================================="
echo " Array task  : $SLURM_ARRAY_TASK_ID"
echo " Method      : $METHOD  (index $METHOD_IDX)"
echo " Dataset     : $DATASET  (index $DATASET_IDX)"
echo " Seed        : $SEED  (index $SEED_IDX)"
echo " Chunk       : $CHUNK_IDX / $N_CHUNKS"
echo " Workers     : 64"
echo " Split seed  : 123 (constant — data split never changes)"
echo " Output dir  : $OUT_DIR"
echo "=========================================="

# mmbaro requires multi-modal files (logs/traces) which are not available for
# sock-shop datasets. Skip these tasks rather than letting them fail.
MM_METHODS=("mmbaro")
SS_DATASETS=("re2-ss")
IS_MM=false
IS_SS=false
for m in "${MM_METHODS[@]}"; do [[ "$METHOD" == "$m" ]] && IS_MM=true; done
for d in "${SS_DATASETS[@]}"; do [[ "$DATASET" == "$d" ]] && IS_SS=true; done
if $IS_MM && $IS_SS; then
    echo "SKIP: $METHOD does not support $DATASET (no multi-modal data). Exiting with success."
    exit 0
fi

# ── Run ───────────────────────────────────────────────────────────────────────
# --num_repeats 1   → single run per task (parallelism is across array tasks)
# --resume-dir      → deterministic, resumable output path
# SPLIT_SEED=123 is hardcoded in run_baselines.py and never overridden here
python RCAEval/run_baselines.py \
    --method      "$METHOD"    \
    --dataset     "$DATASET"   \
    --split       test         \
    --seed        "$SEED"      \
    --num_repeats 1            \
    --workers     64           \
    --n-chunks    "$N_CHUNKS"  \
    --chunk-id    "$CHUNK_IDX" \
    --resume-dir  "$OUT_DIR"

echo "=== Job completed at $(date) ==="
