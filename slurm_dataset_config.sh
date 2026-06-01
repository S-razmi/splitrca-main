# Per-dataset hyperparameters from outputs/fedrca_tune_{OB,SS,TT}/best_hyperparams.txt.
# Sourced by Slurm experiment scripts.
# Selected trial: highest GS Avg@5 on the Pareto front per dataset.
#   RE2-OB: Trial #441  (Delay=0.54, GS Avg@5=1.0000)
#   RE2-SS: Trial #406  (Delay=0.67, GS Avg@5=0.9537)
#   RE2-TT: Trial #312  (Delay=1.63, GS Avg@5=0.8796)

declare -A WINDOW_SIZE=(
    ["RE2-OB"]=7
    ["RE2-SS"]=9
    ["RE2-TT"]=10
)

declare -A NORM_WINDOW_SIZE=(
    ["RE2-OB"]=33
    ["RE2-SS"]=28
    ["RE2-TT"]=20
)

declare -A AD_WINDOW=(
    ["RE2-OB"]=7
    ["RE2-SS"]=11
    ["RE2-TT"]=16
)

declare -A ENTROPY_DROP_THRESH=(
    ["RE2-OB"]=0.40412650787495363
    ["RE2-SS"]=0.2153665690699779
    ["RE2-TT"]=0.23739038137661067
)

declare -A MEAN_ELEV_THRESH=(
    ["RE2-OB"]=2.193464533715856
    ["RE2-SS"]=2.396028595183784
    ["RE2-TT"]=0.9048841093420756
)

declare -A STD_ELEV_THRESH=(
    ["RE2-OB"]=4.801790371506101
    ["RE2-SS"]=1.1634901873317993
    ["RE2-TT"]=2.4717844695572393
)

declare -A RCA_LOOKBACK=(
    ["RE2-OB"]=40
    ["RE2-SS"]=5
    ["RE2-TT"]=0
)
