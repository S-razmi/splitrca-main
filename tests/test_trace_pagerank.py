from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.trace_pagerank import (
    TracePageRankConfig,
    personalized_pagerank,
    rank_by_trace_pagerank,
    trace_adjacency,
)


NODES = ["caller", "root", "other"]


def edge(caller: str, callee: str, post_calls: int, post_mean: float) -> dict:
    return {
        "caller": caller,
        "callee": callee,
        "pre_calls": 10,
        "post_calls": post_calls,
        "pre_latency_p95": 10.0,
        "post_latency_mean": post_mean,
    }


def config(weighting: str = "calls_latency", backward_weight: float = 0.0):
    return TracePageRankConfig(
        window_steps=1,
        alpha=0.85,
        backward_weight=backward_weight,
        weighting=weighting,
        dangling="personalization",
    )


def rank(evidence: list[float], edges: list[dict], cfg: TracePageRankConfig) -> dict:
    return rank_by_trace_pagerank(
        node_names=NODES,
        z=np.asarray([evidence], dtype=float),
        present=np.ones(len(NODES), dtype=bool),
        edge_stats=pd.DataFrame(edges),
        onset_index=0,
        cfg=cfg,
    )


def test_walk_moves_caller_evidence_to_slow_callee() -> None:
    edges = [
        edge("caller", "root", post_calls=10, post_mean=50.0),
        edge("caller", "other", post_calls=10, post_mean=5.0),
    ]

    result = rank([5.0, 2.0, 0.0], edges, config())

    assert result["ranked_nodes"][0] == "root"
    assert sum(result["scores"].values()) == pytest.approx(1.0)


def test_weighting_selects_calls_latency_or_product() -> None:
    edges = [edge("caller", "root", post_calls=4, post_mean=30.0)]

    calls = trace_adjacency(NODES, pd.DataFrame(edges), config("calls"))
    latency = trace_adjacency(NODES, pd.DataFrame(edges), config("latency"))
    product = trace_adjacency(NODES, pd.DataFrame(edges), config("calls_latency", 0.5))
    uniform = trace_adjacency(NODES, pd.DataFrame(edges), config("uniform"))

    assert calls[0, 1] == pytest.approx(4.0)
    assert latency[0, 1] == pytest.approx(3.0)
    assert product[0, 1] == pytest.approx(12.0)
    assert product[1, 0] == pytest.approx(6.0)
    assert uniform[0, 1] == pytest.approx(1.0)


def test_edges_missing_from_one_window_are_ignored() -> None:
    new_edge = edge("caller", "root", post_calls=5, post_mean=30.0)
    new_edge["pre_calls"] = 0

    adjacency = trace_adjacency(NODES, pd.DataFrame([new_edge]), config())

    assert not adjacency.any()


def test_nonpositive_pre_p95_raises() -> None:
    bad = edge("caller", "root", post_calls=5, post_mean=30.0)
    bad["pre_latency_p95"] = 0.0

    with pytest.raises(ValueError, match="pre_latency_p95"):
        trace_adjacency(NODES, pd.DataFrame([bad]), config())


def test_invalid_weighting_raises() -> None:
    with pytest.raises(ValueError, match="weighting"):
        config("median")


def ppr(adjacency, evidence, present, alpha=0.85, dangling="personalization"):
    return personalized_pagerank(
        np.asarray(adjacency, dtype=float), np.asarray(evidence, dtype=float),
        np.asarray(present, dtype=bool), alpha=alpha, dangling=dangling,
        max_iter=1000, tolerance=1e-9,
    )


def test_personalized_pagerank_follows_edges_and_preserves_mass() -> None:
    ranks = ppr([[0, 1, 0], [0, 0, 1], [0, 0, 0]], [1, 0, 0], [True, True, True])

    assert ranks.sum() == pytest.approx(1.0)
    assert ranks[1] > 0.0
    assert ranks[2] > 0.0


def test_personalized_pagerank_without_edges_returns_node_evidence() -> None:
    # The only edges touch an absent node: the walk has no edges, so the result
    # is exactly the personalization and the absent node gets nothing.
    ranks = ppr([[0, 1], [1, 0]], [1, 4], [True, False])

    assert ranks.tolist() == pytest.approx([1.0, 0.0])


def test_empty_trace_window_ranks_by_node_evidence() -> None:
    empty = pd.DataFrame(columns=["caller", "callee", "pre_calls", "post_calls", "pre_latency_p95", "post_latency_mean"])

    result = rank_by_trace_pagerank(
        node_names=NODES, z=np.asarray([[1.0, 3.0, 2.0]]), present=np.ones(3, dtype=bool),
        edge_stats=empty, onset_index=0, cfg=config("latency", 0.3),
    )

    assert result["walk_edges"] == 0
    assert result["ranked_nodes"] == ["root", "other", "caller"]


def test_self_dangling_keeps_mass_on_leaf() -> None:
    adjacency = [[0, 1], [0, 0]]   # 0 -> 1, node 1 has no outgoing edge

    spread = ppr(adjacency, [1, 1], [True, True], alpha=0.5)
    kept = ppr(adjacency, [1, 1], [True, True], alpha=0.5, dangling="self")

    assert kept[1] > spread[1]
    assert kept[1] == pytest.approx(0.75)   # r1 = 0.5 * (r0 + r1) + 0.25, r0 = 0.25


def test_invalid_config_values_raise() -> None:
    with pytest.raises(ValueError, match="alpha"):
        TracePageRankConfig(window_steps=1, alpha=1.0, backward_weight=0.3, weighting="latency", dangling="personalization")
    with pytest.raises(ValueError, match="dangling"):
        TracePageRankConfig(window_steps=1, alpha=0.5, backward_weight=0.3, weighting="latency", dangling="uniform")


def test_backward_edges_return_mass_to_caller() -> None:
    edges = [edge("caller", "root", post_calls=10, post_mean=50.0)]
    no_back = rank([5.0, 1.0, 0.0], edges, config("latency", 0.0))
    back = rank([5.0, 1.0, 0.0], edges, config("latency", 0.3))

    assert back["scores"]["caller"] > no_back["scores"]["caller"]
