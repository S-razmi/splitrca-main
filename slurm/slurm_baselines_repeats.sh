#!/bin/bash -l
#SBATCH --job-name=baseline
#SBATCH --partition=zen3_0512
#SBATCH --array=0-274          # 11 methods × 1 dataset × 5 seeds × 5 chunks = 275 tasks
#SBATCH --qos=zen3_0512
#SBATCH --time=72:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --mem=512G
#SBATCH --output=slurm_logs/baselines/%x_%A_%a.out
#SBATCH --error=slurm_logs/baselines/%x_%A_%a.err

set -euo pipefail

echo "=== SLURM baselines_repeats started on $(hostname) at $(date) ==="
echo "SLURM_ARRAY_TASK_ID : $SLURM_ARRAY_TASK_ID"

# ── Environment ───────────────────────────────────────────────────────────────
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rcaeval

echo "Using Python: $(which python)"

# ── Resolve and validate campaign configuration ───────────────────────────────
if [[ -z "${SPLITRCA_REPO_DIR+x}" ]]; then
    echo "Required variable is not set: SPLITRCA_REPO_DIR" >&2
    exit 1
fi
REPO_DIR="$SPLITRCA_REPO_DIR"
if [[ ! -f "$REPO_DIR/RCAEval/run_baselines.py" ]]; then
    echo "Required campaign file does not exist: $REPO_DIR/RCAEval/run_baselines.py" >&2
    exit 1
fi
CONFIG_FILE="$REPO_DIR/slurm/baselines_re2_tt_config.sh"
if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Required campaign file does not exist: $CONFIG_FILE" >&2
    exit 1
fi
source "$CONFIG_FILE"
if [[ ${#BASELINE_DATASETS[@]} -ne 1 || "${BASELINE_DATASETS[0]}" != "re2-tt" ]]; then
    echo "Baseline campaign must contain exactly one dataset: re2-tt" >&2
    exit 1
fi
if [[ ${#BASELINE_METHODS[@]} -eq 0 ]]; then
    echo "Baseline campaign contains no methods" >&2
    exit 1
fi
if [[ ! "$BASELINE_BASE_SEED" =~ ^[0-9]+$ ]]; then
    echo "Invalid BASELINE_BASE_SEED: $BASELINE_BASE_SEED" >&2
    exit 1
fi
if [[ ! "$BASELINE_N_SEEDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid BASELINE_N_SEEDS: $BASELINE_N_SEEDS" >&2
    exit 1
fi
if [[ ! "$BASELINE_N_CHUNKS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid BASELINE_N_CHUNKS: $BASELINE_N_CHUNKS" >&2
    exit 1
fi
cd "$REPO_DIR"
mkdir -p slurm_logs/baselines

# ── Method × Dataset × Seed mapping ──────────────────────────────────────────
# Seeds 123-127 (base_split_seed=123 is always constant; --seed controls algorithm RNG only)
METHODS=("${BASELINE_METHODS[@]}")
DATASETS=("${BASELINE_DATASETS[@]}")
BASE_SEED="$BASELINE_BASE_SEED"
N_SEEDS="$BASELINE_N_SEEDS"
N_CHUNKS="$BASELINE_N_CHUNKS"
N_DATASETS=${#DATASETS[@]}                          # 1
N_METHODS=${#METHODS[@]}                            # 11
N_PER_SEED=$(( N_CHUNKS ))                          # 5  (chunks within one seed)
N_PER_DATASET=$(( N_SEEDS * N_CHUNKS ))             # 25 (seeds × chunks per dataset)
N_PER_METHOD=$(( N_DATASETS * N_PER_DATASET ))      # 25 (datasets × seeds × chunks)
TOTAL_TASKS=$(( N_METHODS * N_PER_METHOD ))          # 275

if [[ ! "$SLURM_ARRAY_TASK_ID" =~ ^[0-9]+$ ]] || (( SLURM_ARRAY_TASK_ID >= TOTAL_TASKS )); then
    echo "SLURM_ARRAY_TASK_ID must be in [0, $((TOTAL_TASKS - 1))], got: $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi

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
