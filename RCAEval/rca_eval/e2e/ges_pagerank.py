from rca_eval.graph_construction.ges import ges
from rca_eval.graph_heads.page_rank import page_rank
from rca_eval.graph_heads.random_walk import random_walk
from rca_eval.io.time_series import preprocess
from rca_eval.e2e import rca


def ges_pagerank(data, inject_time=None, dataset=None, **kwargs):
    data = preprocess(
        data=data,
        dataset=dataset,
        dk_select_useful=kwargs.get("dk_select_useful", False),
    )

    record = ges(data)
    G = record["G"]
    ranks = page_rank(G.graph, node_names=data.columns.to_list())
    return {
        "adj": G.graph,
        "node_names": data.columns.to_list(),
        "ranks": ranks,
    }
