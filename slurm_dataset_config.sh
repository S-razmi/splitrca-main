# Per-dataset hyperparameters from outputs/fedrca_tune_{OB,SS,TT}/best_hyperparams.txt.
# Sourced by Slurm experiment scripts.

declare -A WINDOW_SIZE=(
    ["RE2-OB"]=14
    ["RE2-SS"]=14
    ["RE2-TT"]=3
)

declare -A NORM_WINDOW_SIZE=(
    ["RE2-OB"]=20
    ["RE2-SS"]=26
    ["RE2-TT"]=36
)

declare -A AD_WINDOW=(
    ["RE2-OB"]=16
    ["RE2-SS"]=12
    ["RE2-TT"]=11
)

declare -A ENTROPY_DROP_THRESH=(
    ["RE2-OB"]=0.4143019751997189
    ["RE2-SS"]=0.42419214798980137
    ["RE2-TT"]=0.41875078796326537
)

declare -A ENTROPY_FLOOR=(
    ["RE2-OB"]=0.0
    ["RE2-SS"]=0.0
    ["RE2-TT"]=0.0
)

declare -A MEAN_ELEV_THRESH=(
    ["RE2-OB"]=0.564514929262067
    ["RE2-SS"]=4.403569221570947
    ["RE2-TT"]=1.114813246610503
)

declare -A MEAN_FLOOR=(
    ["RE2-OB"]=0.0
    ["RE2-SS"]=0.0
    ["RE2-TT"]=0.0
)

declare -A STD_ELEV_THRESH=(
    ["RE2-OB"]=2.3738015180816014
    ["RE2-SS"]=3.2949897920602176
    ["RE2-TT"]=2.201634142264936
)

declare -A STD_FLOOR=(
    ["RE2-OB"]=0.0
    ["RE2-SS"]=0.0
    ["RE2-TT"]=0.0
)

declare -A PERSISTENCE=(
    ["RE2-OB"]=2
    ["RE2-SS"]=2
    ["RE2-TT"]=2
)

declare -A MIN_SIGNALS_FOR_ANOMALY=(
    ["RE2-OB"]=1
    ["RE2-SS"]=1
    ["RE2-TT"]=1
)

declare -A RCA_LOOKBACK=(
    ["RE2-OB"]=50
    ["RE2-SS"]=50
    ["RE2-TT"]=50
)
