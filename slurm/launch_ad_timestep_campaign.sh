#!/bin/bash
set -euo pipefail

# Required settings are explicit: no implicit checkout or data paths.
: "${SPLITRCA_ROOT:?Set SPLITRCA_ROOT to the SplitRCA checkout}"
: "${AD_BASELINES_ROOT:?Set AD_BASELINES_ROOT to the baseline checkout}"
: "${AD_DATA_ROOT:?Set AD_DATA_ROOT to the RE2 data parent}"
: "${AD_RCABENCH_ROOT:?Set AD_RCABENCH_ROOT to the converted RCABench cases}"
: "${AD_OUTPUT_ROOT:?Set AD_OUTPUT_ROOT for results}"
: "${AD_CAMPAIGN_ID:?Set AD_CAMPAIGN_ID to a new directory name}"
: "${ML_PYTHON:?Set ML_PYTHON to the baseline Python environment}"
[[ "${AD_CAMPAIGN_ID}" != */* && "${AD_CAMPAIGN_ID}" != . && "${AD_CAMPAIGN_ID}" != .. ]] || {
    echo "AD_CAMPAIGN_ID must be one directory name" >&2; exit 2;
}

[[ -f "${SPLITRCA_ROOT}/scripts/run_ad_timestep_campaign.py" ]] || { echo "Wrong SPLITRCA_ROOT" >&2; exit 2; }
[[ -f "${AD_BASELINES_ROOT}/ad_baselines/run_ad.py" ]] || { echo "Wrong AD_BASELINES_ROOT" >&2; exit 2; }
[[ -x "${ML_PYTHON}" ]] || { echo "ML_PYTHON is not executable" >&2; exit 2; }
[[ ! -e "${AD_OUTPUT_ROOT}/${AD_CAMPAIGN_ID}" ]] || { echo "Campaign already exists" >&2; exit 2; }
for dataset in RE2-OB RE2-TT RCABench; do
    [[ -f "${AD_BASELINES_ROOT}/splits/${dataset}.json" ]] || { echo "Missing folds for ${dataset}" >&2; exit 2; }
done
[[ -d "${AD_DATA_ROOT}/RE2-OB" && -d "${AD_DATA_ROOT}/RE2-TT" && -d "${AD_RCABENCH_ROOT}" ]] || {
    echo "Missing dataset directory" >&2; exit 2;
}
compgen -G "${AD_RCABENCH_ROOT}/*/simple_metrics.csv" > /dev/null || {
    echo "Converted RCABench simple_metrics.csv files are missing" >&2; exit 2;
}
[[ -f "${SPLITRCA_ROOT}/processed_data/RCABENCH/RCABENCH/dataset_manifest.json" ]] || {
    echo "SplitRCA RCABench dataset manifest is missing" >&2; exit 2;
}

export SPLITRCA_ROOT AD_BASELINES_ROOT AD_DATA_ROOT AD_RCABENCH_ROOT AD_OUTPUT_ROOT AD_CAMPAIGN_ID ML_PYTHON
cd "${SPLITRCA_ROOT}"
mkdir -p slurm_logs
mkdir -p "${AD_OUTPUT_ROOT}"
array_job=$(sbatch --parsable --export=ALL slurm/slurm_ad_timestep_campaign.sh)
array_id="${array_job%%;*}"
[[ "${array_id}" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch job ID: ${array_job}" >&2; exit 2; }
summary_job=$(sbatch --parsable --export=ALL --dependency="afterok:${array_id}" slurm/slurm_ad_timestep_aggregate.sh)
echo "AD array: ${array_job} (180 tasks); summary: ${summary_job}; output: ${AD_OUTPUT_ROOT}/${AD_CAMPAIGN_ID}"
