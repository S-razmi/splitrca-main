#!/bin/bash -l
#SBATCH --partition=IFIgpu
#SBATCH --job-name=splitrca_sensitivity
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=siavash.razmi@uibk.ac.at
#SBATCH --account=DPS
#SBATCH --array=0-53
#SBATCH --output=slurm_logs/sensitivity.%N.%A_%a.out
#SBATCH --error=slurm_logs/sensitivity.%N.%A_%a.err
#SBATCH --time=0-6:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

echo "=== SLURM sensitivity job started on $(hostname) at $(date) ==="
mkdir -p slurm_logs sensitivity_job_configs

export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml

echo "Using Python: $(which python)"

if [[ -f main.py && -f sensitivity_experiments.py ]]; then
    REPO_DIR="$PWD"
elif [[ -d "$HOME/splitrca" ]]; then
    REPO_DIR="$HOME/splitrca"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$REPO_DIR"
mkdir -p slurm_logs sensitivity_job_configs

# ── Write per-job config ─────────────────────────────────────────────────────
CONFIG_PATH="sensitivity_job_configs/sens_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
python sensitivity_experiments.py --index "$SLURM_ARRAY_TASK_ID" --write_config "$CONFIG_PATH"

# ── Extract values from config JSON ─────────────────────────────────────────
_jq() { python -c "import json,sys; print(json.load(open('$CONFIG_PATH'))$1)"; }

DATASET=$(_jq "['dataset']")
SUBSYSTEM=$(_jq "['subsystem']")
EXP_NAME=$(_jq "['experiment_name']")
PARAM=$(_jq "['param']")
SCALE=$(_jq "['scale_label']")

WS=$(_jq "['window_size']")
NWS=$(_jq "['normalization_window_size']")
ADW=$(_jq "['ad_window']")
EDT=$(_jq "['entropy_drop_thresh']")
MET=$(_jq "['mean_elev_thresh']")
SET_=$(_jq "['std_elev_thresh']")
HIDDEN=$(_jq "['hidden']")

echo "=========================================="
echo " Array task          : $SLURM_ARRAY_TASK_ID"
echo " Dataset             : $DATASET"
echo " Subsystem           : $SUBSYSTEM"
echo " Parameter           : $PARAM"
echo " Scale               : $SCALE"
echo " Experiment name     : $EXP_NAME"
echo " window_size         : $WS"
echo " norm_window_size    : $NWS"
echo " ad_window           : $ADW"
echo " entropy_drop_thresh : $EDT"
echo " mean_elev_thresh    : $MET"
echo " std_elev_thresh     : $SET_"
echo " hidden              : $HIDDEN"
echo "=========================================="

# ── Launch experiment ────────────────────────────────────────────────────────
# The config JSON is passed as --ablation_config; AblationConfig.from_args()
# reads experiment_name, rca_lookback, signal_vote_window, signal_vote_threshold
# from it directly.  The remaining params are passed as explicit CLI args.
python main.py \
    --data_group "$DATASET" \
    --ablation_config "$CONFIG_PATH" \
    --outbase "outputs/sensitivity_study/$SUBSYSTEM" \
    --device gpu \
    --num_repeats 3 \
    --num_rounds 7 \
    --window_size "$WS" \
    --normalization_window_size "$NWS" \
    --ad_window "$ADW" \
    --entropy_drop_thresh "$EDT" \
    --mean_elev_thresh "$MET" \
    --std_elev_thresh "$SET_" \
    --hidden "$HIDDEN"

echo "=== Job completed successfully at $(date) ==="
