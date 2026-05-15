#!/bin/bash -l
#SBATCH --partition=IFIall
#SBATCH --job-name=fedrca_ablation
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-59
#SBATCH --output=slurm_logs/ablation.%N.%A_%a.out
#SBATCH --error=slurm_logs/ablation.%N.%A_%a.err
#SBATCH --time=0-72:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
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
elif [[ -d "$HOME/fedrca" ]]; then
    REPO_DIR="$HOME/fedrca"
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
EF="${ENTROPY_FLOOR[$DATASET]}"
MET="${MEAN_ELEV_THRESH[$DATASET]}"
MF="${MEAN_FLOOR[$DATASET]}"
SET="${STD_ELEV_THRESH[$DATASET]}"
SF="${STD_FLOOR[$DATASET]}"
PERSIST="${PERSISTENCE[$DATASET]}"
MIN_SIG="${MIN_SIGNALS_FOR_ANOMALY[$DATASET]}"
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
echo " entropy_floor              : $EF"
echo " mean_elev_thresh           : $MET"
echo " mean_floor                 : $MF"
echo " std_elev_thresh            : $SET"
echo " std_floor                  : $SF"
echo " persistence                : $PERSIST"
echo " min_signals_for_anomaly    : $MIN_SIG"
echo "=========================================="

python main.py \
    --data_group "$DATASET" \
    --ablation_config "$CONFIG_PATH" \
    --outbase "outputs/ablation_study" \
    --device gpu \
    --num_repeats 3 \
    --from_cache True \
    --window_size "$WS" \
    --normalization_window_size "$NWS" \
    --ad_window "$ADW" \
    --entropy_drop_thresh "$EDT" \
    --entropy_floor "$EF" \
    --mean_elev_thresh "$MET" \
    --mean_floor "$MF" \
    --std_elev_thresh "$SET" \
    --std_floor "$SF" \
    --persistence "$PERSIST" \
    --min_signals_for_anomaly "$MIN_SIG"

echo "=== Job completed successfully at $(date) ==="
