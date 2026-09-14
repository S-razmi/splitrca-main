"""Simple topology-based personalized PageRank for RCA ablations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model.graph import build_microservice_graph
from model.simple_trace_blame import EPS, mean_node_evidence


@dataclass(frozen=True)
class SimplePageRankConfig:
    alpha: float = 0.85
    max_iter: int = 100
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {self.alpha}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if self.tolerance <= 0.0:
            raise ValueError(f"tolerance must be > 0, got {self.tolerance}")


def personalized_pagerank(
    adjacency: np.ndarray,
    evidence: np.ndarray,
    present: np.ndarray,
    cfg: SimplePageRankConfig,
) -> np.ndarray:
    """Return personalized PageRank on caller-to-callee topology edges."""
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
    present_count = int(present.sum())
    if present_count == 0:
        raise ValueError("personalized PageRank requires at least one present node")

    active_edges = adjacency.copy()
    active_edges[~present, :] = 0.0
    active_edges[:, ~present] = 0.0
    if not np.any(active_edges > 0.0):
        raise ValueError("personalized PageRank found no topology edges among present nodes")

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
    for _ in range(cfg.max_iter):
        dangling_mass = float(rank[~non_dangling].sum())
        updated = cfg.alpha * (
            transition.T @ rank + dangling_mass * personalization
        ) + (1.0 - cfg.alpha) * personalization
        if np.linalg.norm(updated - rank, ord=1) < cfg.tolerance:
            rank = updated
            break
        rank = updated
    else:
        raise RuntimeError(
            f"personalized PageRank did not converge in {cfg.max_iter} iterations"
        )

    rank[~present] = 0.0
    total = float(rank.sum())
    if total <= EPS:
        raise ValueError("personalized PageRank produced a nonpositive score sum")
    return rank / total


def rank_by_simple_pagerank(
    node_names: list[str],
    z: np.ndarray,
    present: np.ndarray,
    onset_index: int,
    window_steps: int,
    dataset: str,
    cfg: SimplePageRankConfig,
    topology_path=None,
) -> dict:
    """Rank nodes using static call topology and raw-z personalization."""
    if len(node_names) != len(set(node_names)):
        raise ValueError("node_names contains duplicates")
    evidence = mean_node_evidence(z, present, onset_index, window_steps)
    adjacency, _ = build_microservice_graph(
        dataset, node_names, topology_path=topology_path
    )
    ranks = personalized_pagerank(adjacency, evidence, present, cfg)
    present_arr = np.asarray(present, dtype=bool)
    sortable = np.where(present_arr, ranks, -np.inf)
    order = np.lexsort((-evidence, -sortable))
    return {
        "ranked_nodes": [node_names[i] for i in order],
        "probabilities": [float(ranks[i]) for i in order],
        "scores": {name: float(ranks[i]) for i, name in enumerate(node_names)},
        "own_evidence": {
            name: float(evidence[i]) for i, name in enumerate(node_names)
        },
        "inferred_fault": "simple_pagerank",
        "inferred_fault_type": "topology-personalized PageRank",
    }
