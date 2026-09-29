"""Trace-weighted personalized PageRank for root-cause ranking.

The random walk runs on the call graph observed in the traces:

* personalization: each node's positive mean anomaly evidence (RCA z-score)
  over the exact RCA window starting at the onset;
* forward edge ``caller -> callee``: weighted by trace volume and latency
  degradation of that call,

      w(caller, callee) = calls_term * latency_term

  with ``calls_term = post_calls`` and ``latency_term = post mean latency /
  pre latency P95`` (``weighting`` selects either term alone or the product;
  ``uniform`` gives every observed pair weight 1, i.e. topology only);
* backward edge ``callee -> caller``: ``backward_weight * w(caller, callee)``,
  so a node that calls nobody passes its mass back to its callers instead of
  losing it to the restart distribution, and a faulty caller can recover mass
  its callees received.

The walker follows calls toward slow dependencies, so PageRank mass
accumulates on the node whose calls degraded.  Only edges with calls in both
windows are used, because the latency term compares the two windows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EPS = 1e-12
WEIGHTINGS = ("calls", "latency", "calls_latency", "uniform")
# What happens to the edge-following share of a node without outgoing edges:
# "personalization" spreads it by the restart distribution (standard PageRank);
# "self" keeps it on the node (self-loop).
DANGLING_RULES = ("personalization", "self")


@dataclass(frozen=True)
class TracePageRankConfig:
    """Configuration for the trace-weighted PageRank ranker."""

    window_steps: int
    alpha: float
    backward_weight: float
    weighting: str
    dangling: str
    max_iter: int = 100
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if self.window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {self.window_steps}")
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {self.alpha}")
        if self.backward_weight < 0.0:
            raise ValueError(
                f"backward_weight must be >= 0, got {self.backward_weight}"
            )
        if self.weighting not in WEIGHTINGS:
            raise ValueError(
                f"weighting must be one of {WEIGHTINGS}, got {self.weighting!r}"
            )
        if self.dangling not in DANGLING_RULES:
            raise ValueError(
                f"dangling must be one of {DANGLING_RULES}, got {self.dangling!r}"
            )
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if self.tolerance <= 0.0:
            raise ValueError(f"tolerance must be > 0, got {self.tolerance}")


def mean_node_evidence(
    z: np.ndarray,
    present: np.ndarray,
    onset_index: int,
    window_steps: int,
) -> np.ndarray:
    """Return positive mean z evidence in the exact window starting at onset."""
    z = np.asarray(z, dtype=float)
    present = np.asarray(present, dtype=bool)
    if z.ndim != 2:
        raise ValueError(f"z must be [T, N], got {z.shape}")
    if present.shape != (z.shape[1],):
        raise ValueError(
            f"present must have shape {(z.shape[1],)}, got {present.shape}"
        )
    if onset_index < 0 or onset_index >= z.shape[0]:
        raise ValueError(
            f"onset_index must be within [0, {z.shape[0] - 1}], got {onset_index}"
        )
    stop = min(onset_index + window_steps, z.shape[0])
    evidence = np.maximum(z[onset_index:stop].mean(axis=0), 0.0)
    return np.where(present, evidence, 0.0)


def personalized_pagerank(
    adjacency: np.ndarray,
    evidence: np.ndarray,
    present: np.ndarray,
    alpha: float,
    dangling: str,
    max_iter: int,
    tolerance: float,
) -> np.ndarray:
    """Personalized PageRank over ``adjacency[source, target]`` restarting at evidence."""
    adjacency = np.asarray(adjacency, dtype=float)
    evidence = np.asarray(evidence, dtype=float)
    present = np.asarray(present, dtype=bool)
    node_count = evidence.size
    if adjacency.shape != (node_count, node_count):
        raise ValueError(
            f"adjacency must have shape {(node_count, node_count)}, "
            f"got {adjacency.shape}"
        )
    if present.shape != (node_count,):
        raise ValueError(f"present must have shape {(node_count,)}, got {present.shape}")
    if np.any(adjacency < 0.0):
        raise ValueError("adjacency cannot contain negative weights")
    if np.any(evidence < 0.0):
        raise ValueError("evidence cannot contain negative values")
    if dangling not in DANGLING_RULES:
        raise ValueError(f"dangling must be one of {DANGLING_RULES}, got {dangling!r}")
    present_count = int(present.sum())
    if present_count == 0:
        raise ValueError("personalized PageRank requires at least one present node")

    active_edges = adjacency.copy()
    active_edges[~present, :] = 0.0
    active_edges[:, ~present] = 0.0
    # With no edges every node is dangling, so the result is exactly the
    # personalization (node evidence); rank_by_trace_pagerank reports it.

    active_evidence = np.where(present, evidence, 0.0)
    evidence_total = float(active_evidence.sum())
    if evidence_total > EPS:
        personalization = active_evidence / evidence_total
    else:
        personalization = present.astype(float) / present_count

    row_sums = active_edges.sum(axis=1)
    non_dangling = row_sums > 0.0
    transition = np.zeros_like(active_edges)
    transition[non_dangling] = (
        active_edges[non_dangling] / row_sums[non_dangling, np.newaxis]
    )

    rank = personalization.copy()
    for _ in range(max_iter):
        if dangling == "personalization":
            dangling_flow = float(rank[~non_dangling].sum()) * personalization
        else:
            dangling_flow = np.where(non_dangling, 0.0, rank)
        updated = alpha * (transition.T @ rank + dangling_flow) + (
            1.0 - alpha
        ) * personalization
        if np.linalg.norm(updated - rank, ord=1) < tolerance:
            rank = updated
            break
        rank = updated
    else:
        raise RuntimeError(
            f"personalized PageRank did not converge in {max_iter} iterations"
        )

    rank[~present] = 0.0
    total = float(rank.sum())
    if total <= EPS:
        raise ValueError("personalized PageRank produced a nonpositive score sum")
    return rank / total


def trace_edge_weights(edge_stats, known_nodes: set[str], weighting: str):
    """Return one weighted row per observed ``caller -> callee`` pair."""
    required = {
        "caller",
        "callee",
        "pre_calls",
        "post_calls",
        "pre_latency_p95",
        "post_latency_mean",
    }
    missing = sorted(required.difference(edge_stats.columns))
    if missing:
        raise KeyError(f"edge_stats is missing required columns: {missing}")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {weighting!r}")

    table = edge_stats[
        edge_stats["caller"].isin(known_nodes)
        & edge_stats["callee"].isin(known_nodes)
        & (edge_stats["caller"] != edge_stats["callee"])
        & (edge_stats["pre_calls"] > 0)
        & (edge_stats["post_calls"] > 0)
    ].copy()
    invalid_p95 = table[table["pre_latency_p95"] <= 0.0]
    if not invalid_p95.empty:
        raise ValueError(
            "trace PageRank requires positive pre_latency_p95; invalid edges: "
            f"{invalid_p95[['caller', 'callee']].to_dict('records')}"
        )
    table["severity"] = table["post_latency_mean"] / table["pre_latency_p95"]
    # Several trace kinds can describe one pair: their calls add up and the
    # worst latency degradation represents the pair.
    pairs = table.groupby(["caller", "callee"], as_index=False).agg(
        post_calls=("post_calls", "sum"), severity=("severity", "max")
    )
    if weighting == "calls":
        pairs["weight"] = pairs["post_calls"].astype(float)
    elif weighting == "latency":
        pairs["weight"] = pairs["severity"]
    elif weighting == "uniform":
        pairs["weight"] = 1.0
    else:
        pairs["weight"] = pairs["post_calls"].astype(float) * pairs["severity"]
    return pairs


def trace_adjacency(
    node_names: list[str], edge_stats, cfg: TracePageRankConfig
) -> np.ndarray:
    """Build the weighted transition-source matrix ``A[source, target]``."""
    idx = {name: i for i, name in enumerate(node_names)}
    pairs = trace_edge_weights(edge_stats, set(node_names), cfg.weighting)
    adjacency = np.zeros((len(node_names), len(node_names)), dtype=float)
    for row in pairs.itertuples(index=False):
        caller, callee = idx[row.caller], idx[row.callee]
        adjacency[caller, callee] += row.weight
        adjacency[callee, caller] += cfg.backward_weight * row.weight
    return adjacency


def rank_by_trace_pagerank(
    node_names: list[str],
    z: np.ndarray,
    present: np.ndarray,
    edge_stats,
    onset_index: int,
    cfg: TracePageRankConfig,
) -> dict:
    """Rank nodes with PageRank on trace-weighted call edges."""
    if len(node_names) != len(set(node_names)):
        raise ValueError("node_names contains duplicates")
    evidence = mean_node_evidence(z, present, onset_index, cfg.window_steps)
    adjacency = trace_adjacency(node_names, edge_stats, cfg)
    present_arr = np.asarray(present, dtype=bool)
    # Directed edges (forward and backward) the walk can use among present
    # nodes; 0 means the ranking equals the node evidence ranking.
    walk_edges = int((adjacency[np.ix_(present_arr, present_arr)] > 0.0).sum())
    ranks = personalized_pagerank(
        adjacency, evidence, present,
        alpha=cfg.alpha, dangling=cfg.dangling,
        max_iter=cfg.max_iter, tolerance=cfg.tolerance,
    )
    sortable = np.where(present_arr, ranks, -np.inf)
    order = np.lexsort((-evidence, -sortable))
    return {
        "ranked_nodes": [node_names[i] for i in order],
        "probabilities": [float(ranks[i]) for i in order],
        "scores": {name: float(ranks[i]) for i, name in enumerate(node_names)},
        "own_evidence": {
            name: float(evidence[i]) for i, name in enumerate(node_names)
        },
        "walk_edges": walk_edges,
        "inferred_fault": "trace_pagerank",
        "inferred_fault_type": f"trace-weighted PageRank ({cfg.weighting})",
    }
