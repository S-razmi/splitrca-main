import numpy as np

EPS = 1e-10
SIGNAL_KEYS = ["latency", "errors", "traffic", "saturation"]
SIGNAL_TO_FAULT = {
    "saturation": "resource (cpu/mem/disk/socket)",
    "latency":    "network delay",
    "traffic":    "disk or load-shedding",
    "errors":     "loss or code-level (low confidence)",
}


def _extract_signal_scores(case: dict) -> dict:
    """
    loss_map  : (T, N, F) — reconstruction loss per timestep / node / feature
    Returns   : { signal -> np.array (N,) }  mean over all T and signal features
    """
    lm   = case["loss_map"]               # (T, N, F)
    cats = case["feature_categories"]     # {signal: [feature_idx, ...]}

    scores = {}
    for sig in SIGNAL_KEYS:
        fidx = cats.get(sig, [])
        scores[sig] = (
            lm[:, :, fidx].mean(axis=(0, 2)) if len(fidx) > 0
            else np.full(lm.shape[1], EPS)
        )
    return scores


def _remove_floor(scores: np.ndarray) -> np.ndarray:
    """Subtract median, clip negatives — keeps only relative excess above population floor."""
    return np.maximum(scores - np.median(scores), 0.0)


def _signal_confidence(votes: np.ndarray) -> float:
    """
    How peaked / decisive the floor-removed vote distribution is.

    c_H = 1 - H(p) / log(N)   entropy term   [0=uniform, 1=one node]
    c_g = (p1 - p2) / p1      gap ratio       [0=tied,    1=p1 dominates]
    Final: 0.7 * c_H + 0.3 * c_g
    """
    total = votes.sum()
    if total < EPS:
        return 0.0

    p  = votes / total
    h  = -np.sum(p * np.log(p + EPS))
    c_H = 1.0 - h / np.log(len(p))

    sp  = np.sort(p)[::-1]
    c_g = (sp[0] - sp[1]) / (sp[0] + EPS)

    return 0.7 * c_H + 0.3 * c_g


def rank_root_causes(case: dict) -> dict:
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
    N          = len(node_names)

    raw_scores  = _extract_signal_scores(case)
    votes       = {sig: _remove_floor(raw_scores[sig]) for sig in SIGNAL_KEYS}
    confidences = {sig: _signal_confidence(votes[sig])  for sig in SIGNAL_KEYS}

    contributions = {}
    weighted_sum  = np.zeros(N, dtype=float)
    for sig in SIGNAL_KEYS:
        contrib = confidences[sig] * votes[sig]
        contributions[sig] = contrib.tolist()
        weighted_sum += contrib

    total = weighted_sum.sum()
    probs = weighted_sum / total if total > EPS else np.ones(N) / N

    order        = np.argsort(probs)[::-1]
    ranked_nodes = [node_names[i] for i in order]
    ranked_probs = [float(probs[i]) for i in order]
    dominant     = max(confidences, key=confidences.get)

    return {
        "ranked_nodes":        ranked_nodes,
        "probabilities":       ranked_probs,
        "confidences":         confidences,
        "contributions":       contributions,
        "inferred_fault":      dominant,
        "inferred_fault_type": SIGNAL_TO_FAULT[dominant],
    }
