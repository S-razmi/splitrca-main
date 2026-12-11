#!/bin/bash
# Submit the whole tuning of the final method on the RCABench tuning slice to the IFI cluster.
#
#   bash slurm/launch_tuning.sh FA_BUDGET N_MODEL_CANDIDATES
#   e.g. bash slurm/launch_tuning.sh 0.01 60
#
# FA_BUDGET: largest accepted share of fault-free steps with an alarm (chooses the persistence k).
# N_MODEL_CANDIDATES: size of the random search over the forecaster.
#
# Four stages, each an array with one job per candidate, each followed by a job that chooses among them. A stage
# starts when the one before it has finished without error:
#   model  forecaster (scripts/tune_model.py); its select job also trains and saves the chosen forecaster
#   k      persistence k (scripts/tune_detection.py)
#   grid   agent_alpha, rca_window, agent_baseline_quantile (scripts/tune_protocol.py --step grid)
#   lead   rca_pre_trigger_sec (scripts/tune_protocol.py --step lead)
# Everything is written to outputs/tuning_<time>/; the tuned values are in its best_params.json.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 FA_BUDGET N_MODEL_CANDIDATES   (e.g. $0 0.01 60)" >&2
    exit 2
fi
FA_BUDGET="$1"
N_MODEL="$2"
if [[ ! "$FA_BUDGET" =~ ^0?\.[0-9]+$ && "$FA_BUDGET" != "0" ]]; then
    echo "FA_BUDGET must be a share in [0, 1), got $FA_BUDGET" >&2
    exit 2
fi
if [[ ! "$N_MODEL" =~ ^[1-9][0-9]*$ ]]; then
    echo "N_MODEL_CANDIDATES must be a positive integer, got $N_MODEL" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
REPO_DIR="$PWD"
mkdir -p slurm_logs
PYTHON_BIN="$HOME/miniconda3/envs/ml/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python interpreter not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi

# The config is copied once, so every stage of this tuning run reads the same settings.
TUNING_DIR="outputs/tuning_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$TUNING_DIR"
cp configs/rcabench.yaml "$TUNING_DIR/config.yaml"
COMMON=(--config "$TUNING_DIR/config.yaml" --tuning_dir "$TUNING_DIR")

N_K=$("$PYTHON_BIN" scripts/tune_detection.py --count)
N_GRID=$("$PYTHON_BIN" scripts/tune_protocol.py --count grid)
N_LEAD=$("$PYTHON_BIN" scripts/tune_protocol.py --count lead)

# submit NAME AFTER COUNT SCRIPT [FLAGS...]: prints the job id. AFTER: job that must finish first ("" = none).
# COUNT: number of candidates, one array task each (0 = a single job, used for --select).
submit() {
    local name="$1" after="$2" count="$3"
    shift 3
    local opts=(--parsable --chdir="$REPO_DIR" --export=ALL,SPLITRCA_REPO_DIR="$REPO_DIR" --job-name="tune_$name")
    if [[ -n "$after" ]]; then
        opts+=(--dependency=afterok:"$after" --kill-on-invalid-dep=yes)
    fi
    if (( count > 0 )); then
        opts+=(--array="0-$((count - 1))" --output="slurm_logs/tune_$name.%A_%a.out" --error="slurm_logs/tune_$name.%A_%a.err")
    else
        opts+=(--output="slurm_logs/tune_$name.%j.out" --error="slurm_logs/tune_$name.%j.err")
    fi
    sbatch "${opts[@]}" slurm/slurm_tune_stage.sh "$@"
}

MODEL=$(submit model "" "$N_MODEL" scripts/tune_model.py "${COMMON[@]}" --n_candidates "$N_MODEL")
MODEL_SELECT=$(submit model_select "$MODEL" 0 scripts/tune_model.py "${COMMON[@]}" --n_candidates "$N_MODEL" --select)
K=$(submit k "$MODEL_SELECT" "$N_K" scripts/tune_detection.py "${COMMON[@]}")
K_SELECT=$(submit k_select "$K" 0 scripts/tune_detection.py "${COMMON[@]}" --select --fa_budget "$FA_BUDGET")
GRID=$(submit grid "$K_SELECT" "$N_GRID" scripts/tune_protocol.py "${COMMON[@]}" --step grid)
GRID_SELECT=$(submit grid_select "$GRID" 0 scripts/tune_protocol.py "${COMMON[@]}" --step grid --select)
LEAD=$(submit lead "$GRID_SELECT" "$N_LEAD" scripts/tune_protocol.py "${COMMON[@]}" --step lead)
LEAD_SELECT=$(submit lead_select "$LEAD" 0 scripts/tune_protocol.py "${COMMON[@]}" --step lead --select)

echo "Tuning folder : $TUNING_DIR"
echo "model : array $MODEL ($N_MODEL candidates), select $MODEL_SELECT"
echo "k     : array $K ($N_K candidates), select $K_SELECT"
echo "grid  : array $GRID ($N_GRID candidates), select $GRID_SELECT"
echo "lead  : array $LEAD ($N_LEAD candidates), select $LEAD_SELECT"
echo "Tuned values will be in $TUNING_DIR/best_params.json"
