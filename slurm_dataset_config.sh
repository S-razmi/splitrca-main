# Per-dataset hyperparameters from outputs/fedrca_tune_{OB,SS,TT}/best_hyperparams.txt.
# Sourced by Slurm experiment scripts.

declare -A WINDOW_SIZE=(
    ["RE2-OB"]=18
    ["RE2-SS"]=14
    ["RE2-TT"]=7
)

declare -A NORM_WINDOW_SIZE=(
    ["RE2-OB"]=22
    ["RE2-SS"]=23
    ["RE2-TT"]=33
)

declare -A AD_WINDOW=(
    ["RE2-OB"]=10
    ["RE2-SS"]=15
    ["RE2-TT"]=5
)

declare -A ENTROPY_DROP_THRESH=(
    ["RE2-OB"]=0.5807828421548284
    ["RE2-SS"]=0.23114056828052434
    ["RE2-TT"]=0.5874935130098673
)

declare -A ENTROPY_FLOOR=(
    ["RE2-OB"]=0.3464579904877682
    ["RE2-SS"]=0.36487625099874055
    ["RE2-TT"]=0.13482962651101993
)

declare -A MEAN_ELEV_THRESH=(
    ["RE2-OB"]=1.4275180792110609
    ["RE2-SS"]=2.529897557989438
    ["RE2-TT"]=3.9209461606355185
)

declare -A MEAN_FLOOR=(
    ["RE2-OB"]=0.402705576097115
    ["RE2-SS"]=0.3583929607529468
    ["RE2-TT"]=0.3070809617484618
)

declare -A STD_ELEV_THRESH=(
    ["RE2-OB"]=1.9719495167697554
    ["RE2-SS"]=4.147310553216669
    ["RE2-TT"]=0.904243401825638
)

declare -A STD_FLOOR=(
    ["RE2-OB"]=0.8940484910769546
    ["RE2-SS"]=0.2180035946374272
    ["RE2-TT"]=0.683604740718143
)

declare -A PERSISTENCE=(
    ["RE2-OB"]=5
    ["RE2-SS"]=4
    ["RE2-TT"]=4
)

declare -A MIN_SIGNALS_FOR_ANOMALY=(
    ["RE2-OB"]=4
    ["RE2-SS"]=4
    ["RE2-TT"]=4
)
