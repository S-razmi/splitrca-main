import numpy as np

from model.ablation import AblationConfig
from model.golden_signal_rca import rank_root_causes as _gs_rank

EPS = 1e-10


def _sum_rank_root_causes(case: dict) -> dict:
    """Rank nodes by mean reconstruction loss across time and all features."""
    loss_map = case["loss_map"]  # (T, N, F)
    node_names = case["node_names"]
    N = len(node_names)
    scores = loss_map.mean(axis=(0, 2))  # (N,) — mean over T and F
    order = np.argsort(scores)[::-1]
    ranked_nodes = [node_names[i] for i in order]
    total = scores.sum()
    ranked_probs = [float(scores[i] / total) if total > EPS else 1.0 / N for i in order]
    return {
        "ranked_nodes": ranked_nodes,
        "probabilities": ranked_probs,
        "confidences": {},
        "contributions": {},
        "entropy": {},
        "inferred_fault": "sum",
        "inferred_fault_type": "sum of anomaly scores",
    }


def _pagerank_rank(case: dict, config: AblationConfig) -> dict:
    """Rank nodes using topology-weighted Personalized PageRank."""
    from model.graph import build_microservice_graph, pagerank

    loss_map = case["loss_map"]  # (T, N, F)
    node_names = case["node_names"]
    dataset = case.get("dataset", "")
    N = len(node_names)

    scores = loss_map.mean(axis=(0, 2))  # (N,) — mean over T and F

    try:
        A, _ = build_microservice_graph(dataset, node_names)
        ranking = pagerank(W=A, anomaly_scores=scores, alpha=config.pagerank_alpha)
    except Exception:
        ranking = scores  # fall back to sum on topology failure

    order = np.argsort(ranking)[::-1]
    ranked_nodes = [node_names[i] for i in order]
    total = ranking.sum()
    ranked_probs = [float(ranking[i] / total) if total > EPS else 1.0 / N for i in order]
    return {
        "ranked_nodes": ranked_nodes,
        "probabilities": ranked_probs,
        "confidences": {},
        "contributions": {},
        "entropy": {},
        "inferred_fault": "pagerank",
        "inferred_fault_type": "topology-weighted PageRank",
    }


def rank_root_causes(case: dict, config: AblationConfig) -> dict:
    """Select RCA method by config and return a ranked node list with metadata.

    Priority: use_pagerank > use_gs_rca > sum (default ablation baseline).
    """
    if config.use_pagerank:
        return _pagerank_rank(case, config)
    if config.use_gs_rca:
        return _gs_rank(case, config)
    return _sum_rank_root_causes(case)
