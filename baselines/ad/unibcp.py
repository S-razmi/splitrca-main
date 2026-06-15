"""
Univariate Offline Bayesian Changepoint Detection (UniBCP) baseline.

Reference: https://github.com/hildensia/bayesian_changepoint_detection
Paper:     Adams, R.P. & MacKay, D.J. (2007).
           "Bayesian Online Changepoint Detection."
           arXiv:0710.3742.  (offline variant via Fearnhead 2006)

The method uses a conjugate Normal-Gamma prior over the mean and precision of
each segment.  For each column the most likely single changepoint position is
found by maximising the product of segment marginal likelihoods.  The earliest
detected changepoint across all columns is returned as the anomaly time.

This self-contained implementation uses only numpy / scipy — no external
changepoint-detection library is required.
"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import gammaln


# ── Normal-Gamma conjugate prior helpers ───────────────────────────────────────

def _seg_log_lik(
    cum_sum: np.ndarray,
    cum_sum2: np.ndarray,
    t: int,
    s: int,
    mu0: float,
    kappa0: float,
    alpha0: float,
    beta0: float,
) -> float:
    """
    Log marginal likelihood of x[t:s] under a Normal-Gamma conjugate prior.

    The prior is:  x | μ, τ ~ N(μ, (κ τ)⁻¹),  τ ~ Gamma(α, β)
    where (α, β) are shape/rate parameters.

    The closed-form marginal (integrating out μ and τ) is a t-distribution,
    which in log form gives:

        log p(x_{t:s}) = Γ(αₙ)/Γ(α₀)  *  β₀^α₀/βₙ^αₙ
                         * sqrt(κ₀/κₙ)  *  (1/π)^{n/2}

    Parameters
    ----------
    cum_sum  : cumulative sum of x (length n+1, first element 0)
    cum_sum2 : cumulative sum of x² (length n+1)
    t, s     : segment indices [t, s) in the original array
    mu0, kappa0, alpha0, beta0 : Normal-Gamma prior hyperparameters
    """
    n = s - t
    if n <= 0:
        return 0.0

    seg_sum = cum_sum[s] - cum_sum[t]
    seg_sum2 = cum_sum2[s] - cum_sum2[t]
    x_bar = seg_sum / n
    # sum of squared deviations from sample mean
    ss_dev = seg_sum2 - n * x_bar ** 2

    kn = kappa0 + n
    an = alpha0 + n / 2.0
    bn = beta0 + 0.5 * ss_dev + (kappa0 * n * (x_bar - mu0) ** 2) / (2.0 * kn)
    bn = max(bn, 1e-300)  # guard against log(0)

    return (
        gammaln(an) - gammaln(alpha0)
        + alpha0 * np.log(beta0)
        - an * np.log(bn)
        + 0.5 * np.log(kappa0 / kn)
        - (n / 2.0) * np.log(np.pi)
    )


def _find_changepoint(
    series: np.ndarray,
    mu0: float,
    kappa0: float,
    alpha0: float,
    beta0: float,
    min_segment: int,
) -> int | None:
    """
    Find the single most likely changepoint in a univariate series.

    Compares a two-segment model (changepoint at position t) against a
    one-segment model (no changepoint).  Returns the changepoint index if the
    two-segment model has higher marginal likelihood, else None.
    """
    x = series.astype(float)
    n = len(x)
    if n < 2 * min_segment + 1:
        return None

    # Precompute prefix sums for O(1) segment statistics
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x ** 2)])

    # Baseline: one-segment log likelihood
    ll_one = _seg_log_lik(cs, cs2, 0, n, mu0, kappa0, alpha0, beta0)

    best_t = None
    best_score = ll_one  # two-segment must beat one-segment to count

    for t in range(min_segment, n - min_segment):
        score = (
            _seg_log_lik(cs, cs2, 0, t, mu0, kappa0, alpha0, beta0)
            + _seg_log_lik(cs, cs2, t, n, mu0, kappa0, alpha0, beta0)
        )
        if score > best_score:
            best_score = score
            best_t = t

    return best_t


# ── Public detect() function ───────────────────────────────────────────────────

def detect(
    data: pd.DataFrame,
    inject_time: float = None,  # not used for detection; kept for API consistency
    # ── Hyperparameters ──────────────────────────────────────────────────────
    # mu0: prior mean for each segment mean.
    #   0.0 is a reasonable neutral choice; set to the series global mean
    #   for a more informative prior.
    mu0: float = 0.0,
    # kappa0: prior precision weight on mu0.
    #   Very small (e.g. 0.001) → non-informative; data dominates.
    #   Default: 0.001.
    kappa0: float = 0.001,
    # alpha0: prior shape for the precision (~ half-degrees-of-freedom).
    #   1.0 → weakly informative, equivalent to seeing ~2 pseudo-observations.
    alpha0: float = 1.0,
    # beta0: prior rate for the precision.
    #   1.0 paired with alpha0=1 corresponds to a prior variance of 1.
    beta0: float = 1.0,
    # min_segment: minimum allowed segment length (timesteps).
    #   Prevents degenerate splits at the very edges.
    #   Default: 10 (~20 s at 2 s resolution).
    min_segment: int = 10,
    # ─────────────────────────────────────────────────────────────────────────
    **kwargs,
) -> dict:
    """
    Apply single-changepoint offline BCP to each column independently.

    Each column is z-score normalised before analysis (so that mu0=0 and
    beta0=1 serve as reasonable priors regardless of the original scale).

    The earliest detected changepoint across all columns is returned.

    Parameters
    ----------
    data : pd.DataFrame
        Full windowed time series (time column + metric columns).
    inject_time : float, optional
        Not used during detection; present for API consistency with run_ad.py.

    Returns
    -------
    dict with keys:
        ad_detected, ad_detected_time, ad_detected_steps
    """
    time_col = data["time"].values if "time" in data.columns else np.arange(len(data))
    metric_cols = [c for c in data.columns if c != "time"]

    first_flag_step = None

    for col in metric_cols:
        series = data[col].values.astype(float)

        # Normalise so that the unit-scale prior is meaningful
        std = series.std()
        if std == 0:
            continue
        series_norm = (series - series.mean()) / std

        cp = _find_changepoint(series_norm, mu0, kappa0, alpha0, beta0, min_segment)
        if cp is not None:
            if first_flag_step is None or cp < first_flag_step:
                first_flag_step = cp

    if first_flag_step is None:
        return {"ad_detected": False, "ad_detected_time": None, "ad_detected_steps": None}

    return {
        "ad_detected": True,
        "ad_detected_time": float(time_col[first_flag_step]),
        "ad_detected_steps": int(first_flag_step),
    }
