#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_ablation
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-50
#SBATCH --output=slurm_logs/ablation.%N.%A_%a.out
#SBATCH --error=slurm_logs/ablation.%N.%A_%a.err
#SBATCH --time=0-6:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

echo "=== SLURM ablation job started on $(hostname) at $(date) ==="
mkdir -p slurm_logs ablation_job_configs

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

if [[ -f main.py && -f ablation_experiments.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs ablation_job_configs

source slurm_dataset_config.sh

DATASETS=("RE2-OB" "RE2-SS" "RE2-TT")
N_EXPERIMENTS=$(python ablation_experiments.py --print_count)

DATASET_IDX=$(( SLURM_ARRAY_TASK_ID / N_EXPERIMENTS ))
EXP_IDX=$(( SLURM_ARRAY_TASK_ID % N_EXPERIMENTS ))

DATASET="${DATASETS[$DATASET_IDX]}"
WS="${WINDOW_SIZE[$DATASET]}"
NWS="${NORM_WINDOW_SIZE[$DATASET]}"
ADW="${AD_WINDOW[$DATASET]}"
EDT="${ENTROPY_DROP_THRESH[$DATASET]}"
MET="${MEAN_ELEV_THRESH[$DATASET]}"
SET="${STD_ELEV_THRESH[$DATASET]}"
RCA_LKB="${RCA_LOOKBACK[$DATASET]}"
CONFIG_PATH="ablation_job_configs/ablation_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"

python ablation_experiments.py --index "$EXP_IDX" --write_config "$CONFIG_PATH"
EXP_NAME=$(python -c "import json; print(json.load(open('$CONFIG_PATH'))['experiment_name'])")

echo "=========================================="
echo " Array task                 : $SLURM_ARRAY_TASK_ID"
echo " Dataset                    : $DATASET"
echo " Experiment index           : $EXP_IDX / $N_EXPERIMENTS"
echo " Experiment name            : $EXP_NAME"
echo " Config                     : $CONFIG_PATH"
echo " window_size                : $WS"
echo " normalization_window_size  : $NWS"
echo " ad_window                  : $ADW"
echo " entropy_drop_thresh        : $EDT"
echo " mean_elev_thresh           : $MET"
echo " std_elev_thresh            : $SET"
echo " rca_lookback               : $RCA_LKB"
echo "=========================================="

python main.py \
    --data_group "$DATASET" \
    --ablation_config "$CONFIG_PATH" \
    --outbase "outputs/ablation_study" \
    --device gpu \
    --num_repeats 5 \
    --num_rounds 7 \
    --window_size "$WS" \
    --normalization_window_size "$NWS" \
    --ad_window "$ADW" \
    --entropy_drop_thresh "$EDT" \
    --mean_elev_thresh "$MET" \
    --std_elev_thresh "$SET" \
    --rca_lookback "$RCA_LKB"

echo "=== Job completed successfully at $(date) ==="
