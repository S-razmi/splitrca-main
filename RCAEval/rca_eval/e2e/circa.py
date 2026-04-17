from rca_eval.graph_construction.pc import pc_default
from rca_eval.graph_heads.rht import rht
from rca_eval.io.time_series import (
    preprocess,
    convert_mem_mb,
    drop_constant,
    drop_extra,
    drop_near_constant,
    drop_time,
    select_useful_cols,
)
from rca_eval.e2e import rca


@rca
def circa(
    data,
    inject_time=None,
    dataset=None,
    # PC algorithm
    alpha=0.05,
    indep_test="fisherz",
    stable=True,
    with_bg=False,
    uc_rule=0,
    uc_priority=2,
    # RHT scoring
    tau_max=0,
    use_confidence=False,
    aggregator="max",
    # CaseData windows
    lookup_window=120,
    detect_window=10,
    lookahead=300,
    interval_s=1,
    **kwargs,
):
    # Downsample from original 1s frequency to 15s by taking every 15th row
    data = data.iloc[::15, :].reset_index(drop=True)

    time_col = data["time"]

    data = preprocess(
        data=data,
        dataset=dataset,
        dk_select_useful=kwargs.get("dk_select_useful", False),
    )

    # add time again
    data["time"] = time_col

    # graph construction
    pc_input = data.drop(columns=["time"])
    node_names = pc_input.columns.to_list()

    adj = pc_default(
        pc_input,
        alpha=alpha,
        indep_test=indep_test,
        stable=stable,
        with_bg=with_bg,
        uc_rule=uc_rule,
        uc_priority=uc_priority,
    )
    ranks = rht(
        adj,
        inject_time,
        data,
        tau_max=tau_max,
        use_confidence=use_confidence,
        aggregator=aggregator,
        lookup_window=lookup_window,
        detect_window=detect_window,
        lookahead=lookahead,
        interval_s=interval_s,
    )
    ranks = sorted(ranks, key=lambda x: x[1], reverse=True)
    ranks = [x[0] for x in ranks]
    return {
        "adj": adj,
        "node_names": data.columns.to_list(),
        "ranks": ranks,
    }
