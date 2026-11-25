"""Link anomaly score (method spec 11.1), from the caller's own calls of each link.

Per link and score step, over a trailing window: lat = median latency, err = share of calls with an error, drop = number
of calls. With fewer than min_calls calls, lat and err are unknown. Each component is z-scored against the link's own
warm-up steps (link_z), or against a baseline pooled elsewhere, e.g. over calibration runs (baseline + score);
scale = max(spread, 0.1 * |mean|, floor), with the sign turned so that 'sick' is positive (fewer calls for drop). The link
score is s = min(max(z_lat, z_err, z_drop, 0), cap); a link without calls in its baseline data has no score.
"""

import numpy as np
import pandas as pd

COMPONENTS = ("lat", "err", "drop")


def link_series(calls, onset, T, step, roll, min_calls, lat_stat="median"):
    """{(caller, callee): [T, 3] raw (lat, err, drop)}; lat is the median (or mean, lat_stat='mean') latency of the
    window. Window of step j: calls in [end_j - roll, end_j) with end_j = (j - onset + 1) * step (as
    scripts/edge_alarm.py). Steps whose window lies outside the traced period of the run are unknown for every component."""
    agg = {"median": np.median, "mean": np.mean}[lat_stat]
    ends = (np.arange(T) - onset + 1) * step
    traced = (ends - roll >= calls["t"].min()) & (ends <= calls["t"].max())
    out = {}
    for (c, v), g in calls.groupby(["caller", "callee"], sort=True):
        g = g.sort_values("t")
        t, lat = g["t"].to_numpy(float), g["lat"].to_numpy(float)
        known_err = g["err"].notna().to_numpy()
        err_cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(g["err"].to_numpy(float)))])
        known_cs = np.concatenate([[0], np.cumsum(known_err)])
        lo, hi = np.searchsorted(t, ends - roll), np.searchsorted(t, ends)
        n = hi - lo
        x = np.full((T, 3), np.nan)
        x[:, 2] = n
        enough = n >= min_calls
        for j in np.nonzero(enough & traced)[0]:
            x[j, 0] = agg(lat[lo[j]:hi[j]])
        n_err = known_cs[hi] - known_cs[lo]
        ok = enough & (n_err > 0)
        x[ok, 1] = (err_cs[hi] - err_cs[lo])[ok] / n_err[ok]
        x[~traced] = np.nan
        out[(c, v)] = x
    return out


def baseline(values):
    """(mean [3], spread [3]) of a link's pooled fault-free values [n, 3], or None when the link has no calls there."""
    if not np.nansum(values[:, 2]) > 0:
        return None
    with np.errstate(all="ignore"):
        return np.nanmean(values, axis=0), np.nanstd(values, axis=0)


def score(x, base, floors, uncapped=False, cap=10.0):
    """[T] link score (or [T, 3] uncapped component z-scores) of the series x [T, 3] against base = (mean, spread);
    NaN everywhere when base is None (no baseline)."""
    if base is None:
        return np.full((len(x), 3), np.nan) if uncapped else np.full(len(x), np.nan)
    mean, spread = base
    scale = np.maximum(np.maximum(spread, 0.1 * np.abs(mean)), np.array([floors[k] for k in COMPONENTS]))
    z = (x - mean) / scale
    z[:, 2] = -z[:, 2]  # drop: fewer calls is sick
    if uncapped:
        return z
    with np.errstate(all="ignore"):
        s = np.nanmax(np.concatenate([z, np.zeros((len(x), 1))], axis=1), axis=1)
    s[np.isnan(z).all(axis=1)] = np.nan
    return np.minimum(s, cap)


def link_z(x, warmup, floors, uncapped=False, cap=10.0):
    """score() with the baseline on the run's own warm-up steps [0, warmup)."""
    return score(x, baseline(x[:warmup]), floors, uncapped, cap)


def window_mean(s, start, length):
    """Mean of the known link scores over steps [start, start + length); NaN when none is known."""
    w = s[start:start + length]
    return float(np.nanmean(w)) if np.isfinite(w).any() else np.nan
