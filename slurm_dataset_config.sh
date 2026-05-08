# Per-dataset hyperparameters for PageRank sweep
# Sourced by slurm_pagerank_sweep.sh

declare -A BASELINE_SAMPLES=(
    ["RE2-OB"]=3
    ["RE2-SS"]=7
    ["RE2-TT"]=3
)

declare -A WINDOW_SIZE=(
    ["RE2-OB"]=10
    ["RE2-SS"]=3
    ["RE2-TT"]=10
)

declare -A NORM_WINDOW_SIZE=(
    ["RE2-OB"]=27
    ["RE2-SS"]=27
    ["RE2-TT"]=27
)

# Shared across all datasets
THRESHOLD_MULTIPLIER=1.2
