"""Scoring of forecast errors [T, N(, F)] (T evaluable steps, N registry nodes).

The reference statistics (means/stds of the error) are passed in by the
caller: either from the run's own early/pre-onset steps (score_calibration
per_run) or pooled over the calibration runs (score_calibration calib_set).
"""

import math

import numpy as np
import torch


def mean_scaled_node_score(abs_err, feature_mask, ref_mean):
    """[T, N] detection score: max over each node's features of |error| minus that
    feature's reference mean `ref_mean` [N, F] (-inf for nodes without features)."""
    scaled = abs_err - ref_mean.unsqueeze(0)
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
    ref_mu: torch.Tensor,
    ref_sd: torch.Tensor,
    feature_mask: torch.Tensor,
    present: torch.Tensor,
    topk: int,
    std_floor: float,
    standardize: bool = True,
) -> torch.Tensor:
    """Per-node top-k mean of per-feature error z-scores.

    Averaging the error over all features of a node lets a fault that moves a
    handful of features vanish among hundreds of unaffected ones. Instead,
    every (node, feature) error series is standardized against a reference
    mean/std (the run's pre-onset steps, or the calibration runs) and each
    node's score at a step is the mean of its `topk` largest feature z-scores.

    feature_err: [T, N, F] per-feature forecast error.
    ref_mu, ref_sd: [N, F] reference mean and std of the error (std floored here).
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
        z = (feature_err - ref_mu) / ref_sd.clamp_min(std_floor)
    else:
        z = feature_err
    z = z.masked_fill(~feature_mask.unsqueeze(0), -math.inf)
    scores = torch.zeros((T, N), dtype=feature_err.dtype, device=feature_err.device)
    scores[:, present] = z[:, present].topk(topk, dim=2).values.mean(dim=2)
    return scores


def detect(
    z_log: torch.Tensor,
    warmup: int,
    thresh,
    persist_k,
    present: torch.Tensor,
    service: torch.Tensor,
    node_alarm_count: int,
    service_only: bool = True,
    use_persistence: bool = True,
    use_quorum: bool = True,
    latch_broadcasts: bool = True,
):
    """Detect independently at services, then aggregate their alarm broadcasts.

    Each monitored service alarms after its score has exceeded its threshold for
    its persist_k consecutive steps. ``thresh`` is one value for all nodes, one per
    node ([N], local thresholds) or one per step and node ([T, N], streaming SPOT);
    ``persist_k`` is one value or one per node ([N]). A broadcast is
    latched for the rest of the run if ``latch_broadcasts``. The system alarm (and
    triggered RCA) starts once ``node_alarm_count`` distinct services have broadcast.

    Non-service and absent nodes never participate in anomaly detection.
    Returns (system_alarm [T] bool, max_service_z [T] float).
    """
    if z_log.dim() != 2:
        raise ValueError(f"z_log must be [T, N], got {tuple(z_log.shape)}")
    T, N = z_log.shape
    if present.shape != (N,) or service.shape != present.shape:
        raise ValueError("present and service must both be [N]")
    node_alarm_count = int(node_alarm_count)
    if node_alarm_count < 1:
        raise ValueError(f"node_alarm_count must be >= 1, got {node_alarm_count}")
    if not 0 <= warmup <= T:
        raise ValueError(f"warmup must be in [0, T={T}], got {warmup}")
    thresh = torch.as_tensor(thresh, dtype=z_log.dtype).expand(T, N)
    persist_k = torch.as_tensor(persist_k, dtype=torch.long).expand(N)
    monitored = present.bool() & service.bool() if service_only else present.bool()
    if torch.isnan(thresh[:, monitored]).any():
        raise ValueError("a monitored node has no threshold (never monitored in calibration)")
    if (persist_k[monitored] < 1).any():
        raise ValueError(f"persist_k must be >= 1, got {persist_k[monitored].tolist()}")
    if monitored.any():
        stat = z_log[:, monitored].max(dim=1).values
    else:
        stat = torch.zeros(T, dtype=z_log.dtype, device=z_log.device)

    node_alarm = node_alarms(z_log, warmup, thresh, persist_k, monitored, use_persistence)
    node_broadcast = (
        torch.cummax(node_alarm.long(), dim=0).values.bool()
        if latch_broadcasts
        else node_alarm
    )
    alarm = node_broadcast.sum(dim=1) >= (node_alarm_count if use_quorum else 1)
    return alarm, stat


def node_alarms(z_log, warmup, thresh, persist_k, monitored, use_persistence=True):
    """[T, N] bool alarm of each monitored node: score above its threshold for its last k steps, never in the warm-up.
    thresh [T, N], persist_k [N], monitored [N] bool (as expanded in detect())."""
    score = z_log.masked_fill(~monitored.unsqueeze(0), -math.inf)
    score[:warmup] = -math.inf
    k = persist_k if use_persistence else torch.ones_like(persist_k)
    # only monitored nodes can alarm (persistent_hot counts k = 0, a node without a fit, as hot)
    return persistent_hot(score, thresh, k) & monitored.unsqueeze(0)


def persistent_hot(score: torch.Tensor, thresh: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """[T, N] bool: node n has scored above its threshold for the last k[n] steps (inclusive).
    thresh is [N] (fixed per node) or [T, N] (per step)."""
    T, N = score.shape
    hot = (score > thresh).long()
    csum = torch.cat([torch.zeros(1, N, dtype=torch.long), torch.cumsum(hot, dim=0)])
    t = torch.arange(T).unsqueeze(1)
    start = (t + 1 - k.unsqueeze(0)).clamp_min(0)
    return (t >= k.unsqueeze(0) - 1) & (csum[1:] - csum.gather(0, start) >= k.unsqueeze(0))


def fit_local_threshold(normal_runs, hot_quantile: float):
    """One node's own (threshold, k) from its normal calibration scores (list of 1-D tensors,
    one per run): threshold = hot_quantile of the scores, k = longest run of consecutive
    exceedances + 1, so no normal exceedance fires. Uses no information from other nodes."""
    thresh = float(torch.quantile(torch.cat(normal_runs), hot_quantile))
    return thresh, max(longest_run(r > thresh) for r in normal_runs) + 1


def longest_run(mask: torch.Tensor) -> int:
    """Length of the longest run of consecutive True values in a 1-D bool tensor."""
    longest = run = 0
    for v in mask.tolist():
        run = run + 1 if v else 0
        longest = max(longest, run)
    return longest


# ── SPOT (Siffer et al., "Anomaly Detection in Streams with Extreme Value Theory", KDD 2017) ──

def fit_gpd(peaks: np.ndarray):
    """MLE (gamma, sigma) of a Generalized Pareto fitted to the excesses `peaks` (> 0). Grimshaw's
    reduction: for x = gamma / sigma the MLE gamma is mean(log(1 + x * peaks)); x is chosen on a grid."""
    y_mean, y_max = float(peaks.mean()), float(peaks.max())
    x = np.concatenate([
        -np.geomspace(1e-4, 1.0, 200, endpoint=False) / y_max,  # gamma < 0 (needs 1 + x * y > 0)
        np.geomspace(1e-4, 1e3, 400) / y_mean,                   # gamma > 0
    ])
    gamma = np.log1p(x[:, None] * peaks[None, :]).mean(axis=1)
    loglik = -np.log(gamma / x) - gamma - 1  # profile log-likelihood per peak
    loglik[gamma <= -1] = -np.inf  # the GPD likelihood is unbounded for gamma < -1
    best = int(np.argmax(loglik))
    # x -> 0 is the exponential tail (gamma = 0, sigma = mean excess, loglik = -log(mean) - 1)
    if loglik[best] <= -math.log(y_mean) - 1:
        return 0.0, y_mean
    return float(gamma[best]), float(gamma[best] / x[best])


def spot_quantile(t: float, gamma: float, sigma: float, n: int, n_peaks: int, q: float) -> float:
    """SPOT threshold z_q: the value exceeded with probability q under the GPD tail above t
    (n observations, n_peaks of them above t)."""
    r = q * n / n_peaks
    if gamma == 0.0:
        return t - sigma * math.log(r)
    return t + sigma / gamma * (r ** (-gamma) - 1)


def spot_peaks(normal_runs, level: float):
    """(pooled scores, t, peaks) of SPOT's initialization on normal scores (list of 1-D tensors):
    t = level quantile of the pooled scores, peaks = the excesses over t."""
    scores = torch.cat(normal_runs).double().numpy()
    t = float(np.quantile(scores, level))
    return scores, t, scores[scores > t] - t


def fit_spot(normal_runs, level: float, q: float, name: str) -> dict:
    """SPOT initialization of node `name` on its normal calibration scores (list of 1-D tensors, one
    per run): t = level quantile, GPD on the excesses over t, z = z_q. Persistence k = longest run
    of consecutive steps above z + 1 (as fit_local_threshold). Returns the SPOT state."""
    scores, t, peaks = spot_peaks(normal_runs, level)
    if len(peaks) < 2:
        raise ValueError(
            f"SPOT: node {name} needs >= 2 calibration peaks above t={t:.4g}, got {len(peaks)} "
            f"({len(np.unique(scores))} distinct values in {len(scores)} normal scores, "
            f"range [{scores.min():.4g}, {scores.max():.4g}])"
        )
    if q >= len(peaks) / len(scores):
        raise ValueError(f"ad_spot_q={q} must be below the peak rate {len(peaks) / len(scores):.4g}")
    gamma, sigma = fit_gpd(peaks)
    z = spot_quantile(t, gamma, sigma, len(scores), len(peaks), q)
    k = max(longest_run(r > z) for r in normal_runs) + 1
    return {"t": t, "peaks": peaks, "n": len(scores), "z": z, "k": k, "gamma": gamma, "sigma": sigma}


def spot_stream(score: torch.Tensor, fit: dict, start: int, q: float) -> torch.Tensor:
    """[T] SPOT threshold of one node along a run (Algorithm 1), restarted from the calibration
    state `fit`. From step `start` on: x > z is an alarm (no update); t < x <= z is a new peak
    (GPD refit, z updated); else only n grows. thresh[i] is the z that step i is judged against."""
    t, z, n = fit["t"], fit["z"], fit["n"]
    peaks = list(fit["peaks"])
    thresh = torch.full((len(score),), z, dtype=torch.float64)
    for i, x in enumerate(score.tolist()):
        if i < start:
            continue
        thresh[i] = z
        if x > z:
            continue
        n += 1
        if x > t:
            peaks.append(x - t)
            gamma, sigma = fit_gpd(np.array(peaks))
            z = spot_quantile(t, gamma, sigma, n, len(peaks), q)
    return thresh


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
