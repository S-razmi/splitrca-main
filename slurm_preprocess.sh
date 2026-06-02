#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=preprocess
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-5
#SBATCH --mem=64G
#SBATCH --time=0-72:00:00
#SBATCH --output=slurm_logs/preprocess.%N.%A_%a.out
#SBATCH --error=slurm_logs/preprocess.%N.%A_%a.err

echo "=== SLURM preprocess started on $(hostname) at $(date) ==="
mkdir -p slurm_logs

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"
python -c "import sys; print('Python exec:', sys.executable)"
python -c "import transformers; print('Transformers version:', transformers.__version__)"

if [[ -f run_preprocess.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/fedrca" ]]; then
    REPO_DIR="$HOME/fedrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs

# One dataset per array task — RE1 datasets are skipped inside run_preprocess.py
DATASETS=(
    "RE2-OB"
    "RE2-SS"
    "RE2-TT"
)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

echo "============================================"
echo " Array task : $SLURM_ARRAY_TASK_ID"
echo " Dataset    : $DATASET"
echo " Mode       : ${MODE:-full}"
echo " Workers    : ${NUM_WORKERS:-4}"
echo " Input freq : ${INPUT_FREQ:-15s}"
echo "============================================"

python run_preprocess.py \
    --data_group "$DATASET" \
    --mode "${MODE:-full}" \
    --num_workers "${NUM_WORKERS:-4}" \
    --input_freq "${INPUT_FREQ:-15s}"

echo "=== Job $SLURM_ARRAY_TASK_ID ($DATASET) completed at $(date) ==="
