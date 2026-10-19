#!/bin/bash -l
#SBATCH --job-name=ad_timestep_sum
#SBATCH --partition=IFIall
#SBATCH --account=DPS
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0-02:00:00
#SBATCH --output=slurm_logs/ad_timestep_summary.%j.out
#SBATCH --error=slurm_logs/ad_timestep_summary.%j.err
set -euo pipefail

: "${SPLITRCA_ROOT:?Set SPLITRCA_ROOT}"
: "${AD_BASELINES_ROOT:?Set AD_BASELINES_ROOT}"
: "${AD_OUTPUT_ROOT:?Set AD_OUTPUT_ROOT}"
: "${AD_CAMPAIGN_ID:?Set AD_CAMPAIGN_ID}"
: "${ML_PYTHON:?Set ML_PYTHON}"
cd "${SPLITRCA_ROOT}"
"${ML_PYTHON}" scripts/run_ad_timestep_campaign.py aggregate \
    --baseline-root "${AD_BASELINES_ROOT}" \
    --output-root "${AD_OUTPUT_ROOT}" \
    --campaign-id "${AD_CAMPAIGN_ID}"
