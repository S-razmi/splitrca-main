#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=fedrca_main
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-2
#SBATCH --output=slurm_logs/main.%N.%A_%a.out
#SBATCH --error=slurm_logs/main.%N.%A_%a.err
#SBATCH --time=0-24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

echo "=== SLURM main run started on $(hostname) at $(date) ==="

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

if [[ -f main.py && -f slurm_dataset_config.sh ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/fedrca" ]]; then
    REPO_DIR="$HOME/fedrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs

source slurm_dataset_config.sh

# ── One job per RE2 dataset ───────────────────────────────────────────────────
DATASETS=("RE2-OB" "RE2-SS" "RE2-TT")
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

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
RCA_LKB="${RCA_LOOKBACK[$DATASET]}"

echo "=========================================="
echo " Array task                : $SLURM_ARRAY_TASK_ID"
echo " Dataset                   : $DATASET"
echo " window_size               : $WS"
echo " normalization_window_size : $NWS"
echo " ad_window                 : $ADW"
echo " entropy_drop_thresh       : $EDT"
echo " entropy_floor             : $EF"
echo " mean_elev_thresh          : $MET"
echo " mean_floor                : $MF"
echo " std_elev_thresh           : $SET"
echo " std_floor                 : $SF"
echo " persistence               : $PERSIST"
echo " min_signals_for_anomaly   : $MIN_SIG"
echo " rca_lookback   : $RCA_LKB"
echo " Output base               : outputs/main_runs"
echo "=========================================="

python main.py \
    --data_group "$DATASET" \
    --outbase outputs/main_runs \
    --device gpu \
    --num_repeats 5 \
    --num_rounds 5 \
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
    --min_signals_for_anomaly "$MIN_SIG" \
    --save_pickles
echo "=== Job completed at $(date) ==="
