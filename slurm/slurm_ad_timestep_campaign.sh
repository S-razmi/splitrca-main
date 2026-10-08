#!/bin/bash -l
#SBATCH --job-name=ad_timestep
#SBATCH --partition=IFIall
#SBATCH --account=DPS
#SBATCH --array=0-179%24
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm_logs/ad_timestep.%A_%a.out
#SBATCH --error=slurm_logs/ad_timestep.%A_%a.err
set -euo pipefail

# Submit from the SplitRCA checkout after setting each required path. The
# RCABench root must contain converted simple_metrics.csv case directories.
: "${SPLITRCA_ROOT:?Set SPLITRCA_ROOT to the SplitRCA checkout}"
: "${AD_BASELINES_ROOT:?Set AD_BASELINES_ROOT to the sibling baselines checkout}"
: "${AD_DATA_ROOT:?Set AD_DATA_ROOT with RE2-OB and RE2-TT subdirectories}"
: "${AD_RCABENCH_ROOT:?Set AD_RCABENCH_ROOT to converted RCABench cases}"
: "${AD_OUTPUT_ROOT:?Set AD_OUTPUT_ROOT for the new results}"
: "${AD_CAMPAIGN_ID:?Set AD_CAMPAIGN_ID to a new directory name}"
: "${ML_PYTHON:?Set ML_PYTHON to the Python environment with the baseline dependencies}"
: "${SLURM_ARRAY_TASK_ID:?Submit this file as a Slurm array}"
: "${SLURM_CPUS_PER_TASK:?Slurm must allocate the requested CPUs}"

methods=(unibcp birch ccm_tad nsigma)
datasets=(re2-ob re2-tt rcabench)
task="${SLURM_ARRAY_TASK_ID}"
if (( task < 0 || task >= 180 )); then
    echo "Invalid array index: ${task}" >&2
    exit 2
fi
fold=$(( task % 3 ))
repeat=$(( (task / 3) % 5 ))
method_index=$(( (task / 15) % 4 ))
dataset_index=$(( task / 60 ))
method="${methods[method_index]}"
dataset="${datasets[dataset_index]}"

case "${dataset}" in
    re2-ob) dataset_root="${AD_DATA_ROOT}/RE2-OB"; label=RE2-OB ;;
    re2-tt) dataset_root="${AD_DATA_ROOT}/RE2-TT"; label=RE2-TT ;;
    rcabench) dataset_root="${AD_RCABENCH_ROOT}"; label=RCABench ;;
    *) echo "Unknown dataset ${dataset}" >&2; exit 2 ;;
esac

folds_file="${AD_BASELINES_ROOT}/splits/${label}.json"
if [[ ! -f "${folds_file}" || ! -d "${dataset_root}" ]]; then
    echo "Missing folds file ${folds_file} or dataset ${dataset_root}" >&2
    exit 2
fi
cd "${SPLITRCA_ROOT}"
extra=()
if [[ "${dataset}" == rcabench ]]; then
    split_manifest="${SPLITRCA_ROOT}/processed_data/RCABENCH/RCABENCH/dataset_manifest.json"
    [[ -f "${split_manifest}" ]] || { echo "Missing ${split_manifest}" >&2; exit 2; }
    extra=(--split-manifest "${split_manifest}")
fi
echo "dataset=${dataset} method=${method} repeat=${repeat} fold=${fold} campaign=${AD_CAMPAIGN_ID}"
"${ML_PYTHON}" scripts/run_ad_timestep_campaign.py run \
    --baseline-root "${AD_BASELINES_ROOT}" \
    --dataset-root "${dataset_root}" \
    --folds-file "${folds_file}" \
    --output-root "${AD_OUTPUT_ROOT}" \
    --campaign-id "${AD_CAMPAIGN_ID}" \
    --dataset "${dataset}" \
    --method "${method}" \
    --repeat "${repeat}" \
    --fold "${fold}" \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --calib-fraction 0.25 \
    --grid tuned \
    "${extra[@]}"
