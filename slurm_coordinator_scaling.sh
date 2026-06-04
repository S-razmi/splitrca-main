#!/bin/bash -l
# ============================================================================
# Coordinator Scaling Experiment — SLURM Array Job
#
# Embarrassingly parallel: each task runs one (algorithm, N, repeat) triple.
#
# Layout:
#   ALGORITHMS = [fedrca, baro, pagerank]          (3)
#   N_VALUES   = [68, 136, 272, 544, 1088, 2176]   (6)
#   REPEATS    = 0 .. N_REPEATS-1                  (default 10)
#   Total tasks = 3 × 6 × N_REPEATS = 180  (for N_REPEATS=10)
#
# Run:
#   sbatch --array=0-239 slurm_coordinator_scaling.sh
#
# To run fewer repeats (e.g. 5):
#   sbatch --array=0-119 slurm_coordinator_scaling.sh
#
# After all tasks complete, run aggregation:
#   sbatch --dependency=afterok:<JOBID> slurm_coordinator_scaling.sh --aggregate
# ============================================================================
#!/bin/bash -l
#SBATCH --job-name=ablation
#SBATCH --partition=zen2_0256_a40x2
#SBATCH --array=0-50
#SBATCH --qos=zen2_0256_a40x2
#SBATCH --time=72:00:00
#SBATCH --mem=128
#SBATCH --gres=gpu:1
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --output=slurm_logs/ablations/%x_%A_%a.out
#SBATCH --error=slurm_logs/ablations/%x_%A_%a.err



# ── Aggregation-only mode (called via --aggregate flag) ────────────────────
if [[ "${1}" == "--aggregate" ]]; then
    echo "=== Aggregation mode started on $(hostname) at $(date) ==="
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate ml
    cd "$(dirname "${BASH_SOURCE[0]}")"
    python coordinator_scaling_experiment.py \
        --aggregate \
        --out_dir outputs/coordinator_scaling
    echo "=== Aggregation done at $(date) ==="
    exit 0
fi

# ── Normal array task ──────────────────────────────────────────────────────
echo "=== SLURM scaling task started on $(hostname) at $(date) ==="
echo "    Array task ID : $SLURM_ARRAY_TASK_ID"

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

if [[ -f coordinator_scaling_experiment.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/fedrca" ]]; then
    REPO_DIR="$HOME/fedrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs outputs/coordinator_scaling

# ── Experiment grid ────────────────────────────────────────────────────────
ALGORITHMS=("fedrca" "baro" "pagerank" "pc_pagerank")
N_VALUES=(68 136 272 544 1088 2176)
N_REPEATS=10     # repeats per (algorithm, N) pair
N_ALGS=${#ALGORITHMS[@]}    # 4
N_NS=${#N_VALUES[@]}        # 6
# Total tasks = N_ALGS × N_NS × N_REPEATS = 4 × 6 × 10 = 240

# Decode task ID → (algorithm_idx, n_idx, repeat)
# Layout (row-major): task = alg_idx * (N_NS * N_REPEATS) + n_idx * N_REPEATS + repeat
TASK=$SLURM_ARRAY_TASK_ID
REPEAT=$(( TASK % N_REPEATS ))
N_IDX=$(( (TASK / N_REPEATS) % N_NS ))
ALG_IDX=$(( TASK / (N_REPEATS * N_NS) ))

ALGORITHM="${ALGORITHMS[$ALG_IDX]}"
N_VAL="${N_VALUES[$N_IDX]}"

echo "=========================================="
echo " Array task   : $SLURM_ARRAY_TASK_ID"
echo " Algorithm    : $ALGORITHM"
echo " N            : $N_VAL"
echo " Repeat       : $REPEAT"
echo " Output dir   : outputs/coordinator_scaling"
echo "=========================================="

# ── Run single task ────────────────────────────────────────────────────────
python coordinator_scaling_experiment.py \
    --algorithm "$ALGORITHM" \
    --N         "$N_VAL" \
    --repeat    "$REPEAT" \
    --out_dir   outputs/coordinator_scaling \
    --device    cuda \
    --n_timesteps 60 \
    --n_scenarios 5 \
    --hidden_dim 64 \
    --n_training_windows 10 \
    --timeout_s 3600 \
    --data_group RE2-TT \
    --processed_dir processed_data

EXIT_CODE=$?
echo "=== Task completed (exit $EXIT_CODE) at $(date) ==="
exit $EXIT_CODE
