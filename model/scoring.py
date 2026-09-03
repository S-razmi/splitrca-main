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


def zscore_hist(
    err: torch.Tensor,
    warmup: int,
    present: torch.Tensor,
    log: bool,
    std_floor: float,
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
    z = (x - mu) / sd
    z[:, ~present] = 0.0
    return z


def detect(
    z_log: torch.Tensor,
    warmup: int,
    thresh: float,
    persist_k: int,
    persist_w: int,
    present: torch.Tensor,
):
    """Persistence detector on the max-over-nodes log-z statistic.

    A step is an alarm when at least `persist_k` of the last `persist_w`
    steps (inclusive) have stat > thresh. Steps inside the warm-up are never
    alarms. Returns (alarm [T] bool, stat [T] float).
    """
    persist_k, persist_w = int(persist_k), int(persist_w)
    if not 1 <= persist_k <= persist_w:
        raise ValueError(
            f"need 1 <= persist_k <= persist_w, got k={persist_k} w={persist_w}"
        )
    T = z_log.shape[0]
    if present.any():
        stat = z_log[:, present].max(dim=1).values
    else:
        stat = torch.zeros(T, dtype=z_log.dtype)
    hot = (stat > thresh).long()
    csum = torch.cumsum(hot, dim=0)
    lagged = torch.cat([torch.zeros(persist_w, dtype=csum.dtype), csum[:-persist_w]])
    count = csum - lagged  # hot steps among the last persist_w (inclusive)
    alarm = count >= persist_k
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
