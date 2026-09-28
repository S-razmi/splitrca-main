#!/bin/bash

# Shared campaign definition for launch_baselines.sh and
# slurm_baselines_repeats.sh. This campaign is intentionally RE2-TT-only.
BASELINE_METHODS=(
    baro
    mmbaro
    circa
    dummy
    microrank
    microrca
    nsigma
    pdiagnose
    rcd
    run
    tracerca
)
BASELINE_DATASETS=(re2-tt)
BASELINE_BASE_SEED=123
BASELINE_N_SEEDS=5
BASELINE_N_CHUNKS=5

