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
    dataset = case["dataset"]
    N = len(node_names)

    scores = loss_map.mean(axis=(0, 2))  # (N,) — mean over T and F

    topology_path = (
        case["topology_path"] if dataset in {"AIOPS-2020", "GAIA"} else None
    )
    A, _ = build_microservice_graph(dataset, node_names, topology_path=topology_path)
    ranking = pagerank(W=A, anomaly_scores=scores, alpha=config.pagerank_alpha)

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


def _trace_blame_rank(case: dict, config: AblationConfig) -> dict:
    """Rank nodes with the distributed trace-blame propagation (model/trace_blame.py).

    Needs the per-run trace edge table and the per-step node scores, which the
    loss-map-based cases carry but the plain `loss_map` cases do not; the required
    keys are named explicitly so a missing one fails loudly instead of silently
    falling back to a different ranker.
    """
    from model.trace_blame import TraceBlameConfig, rank_by_trace_blame

    required = ("z_raw", "present", "edge_table", "step_offset", "t_fault", "onset_step", "warmup_steps")
    missing = [k for k in required if k not in case]
    if missing:
        raise KeyError(f"use_trace_blame needs these case keys, missing: {missing}")

    cfg = TraceBlameConfig(**case.get("trace_blame_config", {}))
    out = rank_by_trace_blame(
        node_names=case["node_names"],
        z=case["z_raw"],
        present=case["present"],
        edge_table=case["edge_table"],
        step_offset=case["step_offset"],
        t_fault=case["t_fault"],
        onset_step=case["onset_step"],
        warmup_steps=case["warmup_steps"],
        cfg=cfg,
    )
    return {
        "ranked_nodes": out["ranked_nodes"],
        "probabilities": out["probabilities"],
        "confidences": {},
        "contributions": {"own_evidence": out["own_evidence"], "received_blame": out["received_blame"]},
        "entropy": {},
        "inferred_fault": out["inferred_fault"],
        "inferred_fault_type": out["inferred_fault_type"],
    }


def rank_root_causes(case: dict, config: AblationConfig) -> dict:
    """Select RCA method by config and return a ranked node list with metadata.

    Priority: use_trace_blame > use_pagerank > use_gs_rca > sum (default ablation baseline).
    """
    if config.use_trace_blame:
        return _trace_blame_rank(case, config)
    if config.use_pagerank:
        return _pagerank_rank(case, config)
    if config.use_gs_rca:
        return _gs_rank(case, config)
    return _sum_rank_root_causes(case)
