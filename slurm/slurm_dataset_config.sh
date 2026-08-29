# Per-dataset hyperparameters from outputs/splitrca_tune_{OB,SS,TT}/best_hyperparams.txt.
# Sourced by Slurm experiment scripts.
# Selected trial: highest GS Avg@5 on the Pareto front per dataset.
#   RE2-OB: Trial #142  (Delay=8.81, GS Avg@5=1.0000)
#   RE2-SS: Trial #24   (Delay=2.26, GS Avg@5=0.9630)
#   RE2-TT: Trial #79   (Delay=3.52, GS Avg@5=0.7593)

declare -A WINDOW_SIZE=(
    ["RE2-OB"]=6
    ["RE2-SS"]=13
    ["RE2-TT"]=9
)

declare -A NORM_WINDOW_SIZE=(
    ["RE2-OB"]=22
    ["RE2-SS"]=24
    ["RE2-TT"]=24
)

declare -A AD_WINDOW=(
    ["RE2-OB"]=8
    ["RE2-SS"]=7
    ["RE2-TT"]=12
)

declare -A ENTROPY_DROP_THRESH=(
    ["RE2-OB"]=0.24130701171368224
    ["RE2-SS"]=0.7874077735046485
    ["RE2-TT"]=0.20122557398138102
)

declare -A MEAN_ELEV_THRESH=(
    ["RE2-OB"]=2.3849699409562124
    ["RE2-SS"]=1.142880227015202
    ["RE2-TT"]=1.558160586243851
)

declare -A STD_ELEV_THRESH=(
    ["RE2-OB"]=2.456209040974164
    ["RE2-SS"]=1.9380166560741223
    ["RE2-TT"]=4.582057874234655
)

declare -A RCA_LOOKBACK=(
    ["RE2-OB"]=15
    ["RE2-SS"]=5
    ["RE2-TT"]=30
)
