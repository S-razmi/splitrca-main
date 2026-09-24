from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.simple_trace_blame import SimpleTraceBlameConfig, rank_by_simple_trace_blame


def edge(caller: str, callee: str, post_mean: float, post_median: float) -> dict:
    return {
        "caller": caller,
        "callee": callee,
        "pre_calls": 1,
        "post_calls": 1,
        "pre_latency_p95": 10.0,
        "post_latency_mean": post_mean,
        "post_latency_median": post_median,
        "latency_ratio": post_median / 10.0,
    }


def rank(rule: str, evidence: list[float], edges: list[dict]) -> dict:
    z = np.asarray([evidence], dtype=float)
    present = np.ones(len(evidence), dtype=bool)
    return rank_by_simple_trace_blame(
        node_names=["caller", "root", "other"][: len(evidence)],
        z=z,
        present=present,
        edge_stats=pd.DataFrame(edges),
        onset_index=0,
        rule=rule,
        cfg=SimpleTraceBlameConfig(window_steps=1, propagation_share=0.5),
    )


def test_mean_p95_catches_tail_hidden_by_post_median() -> None:
    edges = [edge("caller", "root", post_mean=20.0, post_median=8.0)]

    median_result = rank("slow_callees", [4.0, 3.0], edges)
    mean_result = rank("mean_p95_worst_callee", [4.0, 3.0], edges)

    assert median_result["ranked_nodes"][0] == "caller"
    assert mean_result["ranked_nodes"][0] == "root"
    assert mean_result["transfers"] == {"caller": {"root": 2.0}}


def test_mean_p95_selects_only_worst_callee_per_caller() -> None:
    edges = [
        edge("caller", "root", post_mean=30.0, post_median=20.0),
        edge("caller", "other", post_mean=20.0, post_median=20.0),
    ]

    result = rank("mean_p95_worst_callee", [10.0, 0.0, 0.0], edges)

    assert result["scores"] == {"caller": 10.0, "root": 5.0, "other": 0.0}
    assert result["transfers"] == {"caller": {"root": 5.0}}


def test_mean_p95_all_callees_ablation_removes_worst_reduction() -> None:
    edges = [
        edge("caller", "root", post_mean=30.0, post_median=20.0),
        edge("caller", "other", post_mean=20.0, post_median=20.0),
    ]

    result = rank("mean_p95_all_callees", [10.0, 0.0, 0.0], edges)

    assert result["scores"] == {"caller": 10.0, "root": 5.0, "other": 5.0}
    assert result["transfers"] == {
        "caller": {"root": 5.0, "other": 5.0}
    }


def test_median_p95_worst_callee_ablation_changes_only_post_statistic() -> None:
    edges = [edge("caller", "root", post_mean=20.0, post_median=8.0)]

    result = rank("median_p95_worst_callee", [4.0, 3.0], edges)

    assert result["ranked_nodes"][0] == "caller"
    assert result["transfers"] == {}


def test_mean_p95_does_not_forward_received_score() -> None:
    edges = [
        edge("caller", "root", post_mean=30.0, post_median=20.0),
        edge("root", "other", post_mean=30.0, post_median=20.0),
    ]

    result = rank("mean_p95_worst_callee", [10.0, 0.0, 0.0], edges)

    assert result["scores"] == {"caller": 10.0, "root": 5.0, "other": 0.0}
    assert "root" not in result["transfers"]


def test_mean_p95_rejects_nonpositive_baseline_latency() -> None:
    invalid = edge("caller", "root", post_mean=20.0, post_median=8.0)
    invalid["pre_latency_p95"] = 0.0

    with pytest.raises(ValueError, match="positive pre_latency_p95"):
        rank("mean_p95_worst_callee", [4.0, 3.0], [invalid])
