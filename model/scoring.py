"""Per-run self-calibrated scoring of forecast errors.

Every quantity here is derived from one run's own per-step forecast error
tensor `err` [T, N] (T evaluable steps, N registry nodes) and that run's
first `warmup` steps, which are assumed fault-free. Nothing is pooled across
runs: the error scale of a node differs by orders of magnitude between runs,
so a pooled reference cannot serve as the yardstick for a single run.

Two error spaces are used on purpose:
  * detection uses the z-score of the LOG error. Squared errors are heavy-
    tailed and cannot be thresholded; log errors are close to Gaussian.
  * root-cause ranking uses the z-score of the RAW error. Ranking compares
    nodes within one run, and the log compresses exactly the large excursions
    that single out the culprit.
"""

import math

import torch


def mean_scaled_node_score(abs_err, feature_mask, warmup):
    """[T, N] detection score: max over each node's features of |error| minus that
    feature's mean over the run's first `warmup` steps (-inf for nodes without features)."""
    if not 0 < warmup < abs_err.shape[0]:
        raise ValueError(f"warmup must be in (0, T={abs_err.shape[0]}), got {warmup}")
    scaled = abs_err - abs_err[:warmup].mean(dim=0, keepdim=True)
    scaled = scaled.masked_fill(~feature_mask.unsqueeze(0), -math.inf)
    return scaled.max(dim=2).values


def zscore_hist(
    err: torch.Tensor,
    warmup: int,
    present: torch.Tensor,
    log: bool,
    std_floor: float,
    standardize_scale: bool = True,
) -> torch.Tensor:
    """Standardize `err` [T, N] per node against its own first `warmup` steps.

    present: [N] bool — nodes that exist in this run. Absent nodes have an
    all-zero error series and get z = 0 everywhere.
    Returns z [T, N].
    """
    if err.dim() != 2:
        raise ValueError(f"err must be [T, N], got {tuple(err.shape)}")
    if not 1 < warmup < err.shape[0]:
        raise ValueError(
            f"warmup must be in (1, T={err.shape[0]}), got {warmup}"
        )
    x = torch.log(err + 1e-6) if log else err
    ref = x[:warmup]
    mu = ref.mean(dim=0)
    sd = ref.std(dim=0).clamp_min(std_floor)
    z = (x - mu) / sd if standardize_scale else x - mu
    z[:, ~present] = 0.0
    return z


def raw_error_scores(err: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """Node error [T, N] used as evidence without any standardization (the
    counterpart of zscore_hist for the RCA z-score ablation). Absent nodes get 0."""
    if err.dim() != 2:
        raise ValueError(f"err must be [T, N], got {tuple(err.shape)}")
    scores = err.clone()
    scores[:, ~present] = 0.0
    return scores


def feature_topk_zscore(
    feature_err: torch.Tensor,
    ref_end: int,
    feature_mask: torch.Tensor,
    present: torch.Tensor,
    topk: int,
    std_floor: float,
    standardize: bool = True,
) -> torch.Tensor:
    """Per-node top-k mean of per-feature error z-scores.

    Averaging the error over all features of a node lets a fault that moves a
    handful of features vanish among hundreds of unaffected ones. Instead,
    every (node, feature) error series is standardized against this run's own
    steps [0, ref_end) — the normal period before the RCA window — and each
    node's score at a step is the mean of its `topk` largest feature z-scores.

    feature_err: [T, N, F] per-feature forecast error.
    ref_end: end (exclusive) of the reference period; must satisfy 1 < ref_end <= T.
    feature_mask: [N, F] bool — the features each node's model predicts.
    present: [N] bool — nodes that exist in this run; absent nodes get z = 0.
    standardize: False skips the z-scoring and takes the top-k mean of the raw
    per-feature errors (ablation of the RCA z-score).
    Returns z [T, N].
    """
    if feature_err.dim() != 3:
        raise ValueError(f"feature_err must be [T, N, F], got {tuple(feature_err.shape)}")
    T, N, F = feature_err.shape
    if feature_mask.shape != (N, F):
        raise ValueError(
            f"feature_mask must be {(N, F)}, got {tuple(feature_mask.shape)}"
        )
    if present.shape != (N,):
        raise ValueError(f"present must be {(N,)}, got {tuple(present.shape)}")
    if not 1 < ref_end <= T:
        raise ValueError(f"ref_end must be in (1, T={T}], got {ref_end}")
    if topk < 1:
        raise ValueError(f"topk must be >= 1, got {topk}")
    counts = feature_mask.sum(dim=1)
    too_few = present & (counts < topk)
    if too_few.any():
        raise ValueError(
            f"topk={topk} exceeds the feature count of node(s) "
            f"{torch.nonzero(too_few, as_tuple=True)[0].tolist()} "
            f"(counts {counts[too_few].tolist()})"
        )
    if standardize:
        ref = feature_err[:ref_end]
        mu = ref.mean(dim=0)
        sd = ref.std(dim=0).clamp_min(std_floor)
        z = (feature_err - mu) / sd
    else:
        z = feature_err
    z = z.masked_fill(~feature_mask.unsqueeze(0), -math.inf)
    scores = torch.zeros((T, N), dtype=feature_err.dtype, device=feature_err.device)
    scores[:, present] = z[:, present].topk(topk, dim=2).values.mean(dim=2)
    return scores


def detect(
    z_log: torch.Tensor,
    warmup: int,
    thresh: float,
    persist_k: int,
    present: torch.Tensor,
    service: torch.Tensor,
    node_alarm_count: int,
    service_only: bool = True,
    use_persistence: bool = True,
    use_quorum: bool = True,
    latch_broadcasts: bool = True,
):
    """Detect independently at services, then aggregate their alarm broadcasts.

    Each present service alarms after its own z-score has exceeded ``thresh``
    for ``persist_k`` consecutive steps.  A service's broadcast is latched for
    the remainder of the run.  The system alarm (and therefore triggered RCA)
    starts once ``node_alarm_count`` distinct services have broadcast.

    Non-service and absent nodes never participate in anomaly detection.
    Returns (system_alarm [T] bool, max_service_z [T] float).
    """
    if z_log.dim() != 2:
        raise ValueError(f"z_log must be [T, N], got {tuple(z_log.shape)}")
    if present.shape != (z_log.shape[1],) or service.shape != present.shape:
        raise ValueError("present and service must both be [N]")
    persist_k = int(persist_k)
    node_alarm_count = int(node_alarm_count)
    if persist_k < 1:
        raise ValueError(f"persist_k must be >= 1, got {persist_k}")
    if node_alarm_count < 1:
        raise ValueError(f"node_alarm_count must be >= 1, got {node_alarm_count}")

    T = z_log.shape[0]
    if not 0 <= warmup <= T:
        raise ValueError(f"warmup must be in [0, T={T}], got {warmup}")
    monitored = present.bool() & service.bool() if service_only else present.bool()
    if monitored.any():
        stat = z_log[:, monitored].max(dim=1).values
    else:
        stat = torch.zeros(T, dtype=z_log.dtype, device=z_log.device)

    hot = (z_log > thresh) & monitored.unsqueeze(0)
    hot[:warmup] = False
    hot_i = hot.long()
    csum = torch.cumsum(hot_i, dim=0)
    lagged = torch.zeros_like(csum)
    if persist_k < T:
        lagged[persist_k:] = csum[:-persist_k]
    node_alarm = (csum - lagged) >= (persist_k if use_persistence else 1)
    node_broadcast = (
        torch.cummax(node_alarm.long(), dim=0).values.bool()
        if latch_broadcasts
        else node_alarm
    )
    alarm = node_broadcast.sum(dim=1) >= (node_alarm_count if use_quorum else 1)
    return alarm, stat


def step_alarms(
    z_log: torch.Tensor,
    warmup: int,
    thresh: float,
    present: torch.Tensor,
    monitored: torch.Tensor,
    node_alarm_count: int,
):
    """Per-step prediction: each step is judged on its own as it arrives.

    A step is anomalous (1) iff at least ``node_alarm_count`` monitored nodes
    have a log-error z above ``thresh`` at that step, else 0. Steps inside the
    warm-up (used to calibrate the z-scores) are never anomalous. There is no
    persistence and no latching.
    Returns (step_alarm [T] bool, max_monitored_z [T] float).
    """
    if z_log.dim() != 2:
        raise ValueError(f"z_log must be [T, N], got {tuple(z_log.shape)}")
    if present.shape != (z_log.shape[1],) or monitored.shape != present.shape:
        raise ValueError("present and monitored must both be [N]")
    if node_alarm_count < 1:
        raise ValueError(f"node_alarm_count must be >= 1, got {node_alarm_count}")
    T = z_log.shape[0]
    if not 0 <= warmup <= T:
        raise ValueError(f"warmup must be in [0, T={T}], got {warmup}")
    nodes = present.bool() & monitored.bool()
    if not nodes.any():
        raise ValueError("no present node is monitored for detection")
    stat = z_log[:, nodes].max(dim=1).values
    alarm = (z_log[:, nodes] > thresh).sum(dim=1) >= node_alarm_count
    alarm[:warmup] = False
    return alarm, stat


def first_true(mask: torch.Tensor, start: int = 0):
    """Index of the first True at or after `start`, or None."""
    idx = torch.nonzero(mask[start:], as_tuple=True)[0]
    return int(idx[0]) + start if len(idx) else None


def rank_nodes(
    z_raw: torch.Tensor,
    onset: int,
    window: int,
    present: torch.Tensor,
):
    """Rank nodes by their mean raw-z over [onset, onset + window).

    Returns (order [N] long — registry indices best first,
             probs [N] — normalised clipped scores in that order,
             scores [N] — the per-node mean z in registry order).
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    seg = z_raw[onset : onset + window]
    if seg.shape[0] == 0:
        raise ValueError(
            f"onset={onset} leaves no steps to score (T={z_raw.shape[0]})"
        )
    scores = seg.mean(dim=0)
    scores = torch.where(present, scores, torch.full_like(scores, -math.inf))
    order = torch.argsort(scores, descending=True)
    clipped = torch.where(present, scores.clamp_min(0.0), torch.zeros_like(scores))
    total = clipped.sum()
    if total > 0:
        probs = clipped / total
    else:
        n_present = int(present.sum())
        probs = present.to(scores.dtype) / max(1, n_present)
    return order, probs[order], scores
