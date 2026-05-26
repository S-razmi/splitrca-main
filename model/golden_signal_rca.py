import numpy as np

from model.ablation import AblationConfig

EPS = 1e-10
SIGNAL_KEYS = ["latency", "errors", "traffic", "saturation"]
SIGNAL_TO_FAULT = {
    "saturation": "resource (cpu/mem/disk/socket)",
    "latency": "network delay",
    "traffic": "disk or load-shedding",
    "errors": "loss or code-level (low confidence)",
}


def _extract_signal_scores(case: dict, config: AblationConfig) -> dict:
    """
    loss_map  : (T, N, F) — reconstruction loss per timestep / node / feature
    Returns   : { signal -> np.array (N,) }  mean over all T and signal features
    """
    lm = case["loss_map"]  # (T, N, F)
    cats = case["feature_categories"]  # {signal: [feature_idx, ...]}

    active_signals = config.active_signals
    if config.num_probe_channels == 1:
        per_signal = []
        for sig in active_signals:
            fidx = cats.get(sig, [])
            if len(fidx) > 0:
                per_signal.append(lm[:, :, fidx].mean(axis=(0, 2)))
        single = (
            np.mean(np.stack(per_signal, axis=0), axis=0)
            if per_signal
            else np.full(lm.shape[1], EPS)
        )
        return {"single": single}

    scores = {}
    for sig in active_signals:
        fidx = cats.get(sig, [])
        scores[sig] = (
            lm[:, :, fidx].mean(axis=(0, 2))
            if len(fidx) > 0
            else np.full(lm.shape[1], EPS)
        )
    return scores


def _remove_floor(scores: np.ndarray) -> np.ndarray:
    """Subtract median, clip negatives — keeps only relative excess above population floor."""
    return np.maximum(scores - np.median(scores), 0.0)


def _signal_confidence(votes: np.ndarray, config: AblationConfig) -> float:
    """
    How peaked / decisive the floor-removed vote distribution is.

    c_H = 1 - H(p) / log(N)   entropy term   [0=uniform, 1=one node]
    c_g = (p1 - p2) / p1      gap ratio       [0=tied,    1=p1 dominates]
    Default: 0.7 * c_H + 0.3 * c_g
    When use_gap_ratio=False: only c_H is used (pure entropy confidence).
    """
    if not config.use_confidence_weighting:
        return 1.0 if config.num_probe_channels == 1 else 0.25

    total = votes.sum()
    if total < EPS:
        return 0.0

    p   = votes / total
    h   = -np.sum(p * np.log(p + EPS))
    c_H = 1.0 - h / np.log(len(p))

    if not config.use_gap_ratio:
        return float(c_H)

    sp  = np.sort(p)[::-1]
    c_g = (sp[0] - sp[1]) / (sp[0] + EPS)

    return 0.7 * c_H + 0.3 * c_g


def _normalized_entropy(values: np.ndarray) -> float:
    total = values.sum()
    if total < EPS or len(values) <= 1:
        return 0.0
    p = values / total
    h = -np.sum(p * np.log(p + EPS))
    return float(h / np.log(len(values)))


def _apply_optional_pagerank(
    scores: np.ndarray, case: dict, config: AblationConfig
) -> np.ndarray:
    if not config.use_pagerank:
        return scores
    if scores.sum() < EPS:
        return scores

    try:
        from model.graph import build_microservice_graph, pagerank

        graph_name = case.get("dataset") or case.get("client") or case.get("run") or ""
        A, _ = build_microservice_graph(str(graph_name), case["node_names"])
        return pagerank(A, scores, alpha=config.pagerank_alpha)
    except Exception:
        return scores


def rank_root_causes(case: dict, config: AblationConfig | None = None) -> dict:
    """
    Confidence-weighted golden-signal RCA on a single sample dict.

    Required keys in case:
        loss_map            np.ndarray (T, N, F)
        feature_categories  dict  signal -> [feature_idx]
        node_names          list[str]  (N,)

    Returns:
        ranked_nodes        list[str]   node names, best → worst
        probabilities       list[float] P(root cause = node), sums to 1
        confidences         dict        signal -> float [0, 1]
        contributions       dict        signal -> list[float] (N,)
        inferred_fault      str         dominant signal name
        inferred_fault_type str         human-readable fault category
    """
    node_names = case["node_names"]
    N = len(node_names)

    config = config or AblationConfig()
    raw_scores = _extract_signal_scores(case, config)
    votes = {
        sig: _remove_floor(scores) if config.use_floor_removal else np.asarray(scores)
        for sig, scores in raw_scores.items()
    }
    confidences = {sig: _signal_confidence(votes[sig], config) for sig in raw_scores}

    contributions = {}
    weighted_sum = np.zeros(N, dtype=float)
    for sig in raw_scores:
        contrib = confidences[sig] * votes[sig]
        contributions[sig] = contrib.tolist()
        weighted_sum += contrib

    weighted_sum = _apply_optional_pagerank(weighted_sum, case, config)

    total = weighted_sum.sum()
    probs = weighted_sum / total if total > EPS else np.ones(N) / N

    order = np.argsort(probs)[::-1]
    ranked_nodes = [node_names[i] for i in order]
    ranked_probs = [float(probs[i]) for i in order]
    dominant = max(confidences, key=confidences.get)

    return {
        "ranked_nodes": ranked_nodes,
        "probabilities": ranked_probs,
        "confidences": confidences,
        "contributions": contributions,
        "entropy": {sig: _normalized_entropy(votes[sig]) for sig in votes},
        "inferred_fault": dominant,
        "inferred_fault_type": SIGNAL_TO_FAULT.get(dominant, "single scalar"),
    }
