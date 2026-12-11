"""Link anomaly score (method spec 11.1), from the caller's own calls of each link.

Per link and score step, over a trailing window: lat = median latency, err = share of calls with an error, drop = number
of calls. With fewer than min_calls calls, lat and err are unknown. Each component is z-scored against the link's own
warm-up steps (link_z), or against a baseline pooled elsewhere, e.g. over calibration runs (baseline + score);
scale = max(spread, 0.1 * |mean|, floor), with the sign turned so that 'sick' is positive (fewer calls for drop). The link
score is s = min(max(z_lat, z_err, z_drop, 0), cap); a link without calls in its baseline data has no score.
"""

import numpy as np
import pandas as pd
import torch

from model.scoring import fit_local_threshold, fit_spot, persistent_hot, spot_peaks, spot_stream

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


# --- Link alarm of method v4 (Section 2.3, main code) -----------------------------------------------------------------


def agent_link_stat(table, host, T, sec, step, warmup, floor):
    """{agent: [T]} largest z-score over the agent's own outgoing links, NaN at steps where none of them has a value.
    A link's value at step j is the log of the mean latency of its calls in [sec(j), sec(j) + step) (sec: seconds from
    the fault). Its z-score is against its own values in the warm-up steps [0, warmup), with the spread at least
    `floor`; a link with fewer than 2 warm-up values takes no part. table: calls (t, caller, callee, lat); host: {pod: agent}."""
    j = np.floor((table["t"].to_numpy(float) - sec(0)) / step).astype(int)
    calls = table.assign(j=j)[(j >= 0) & (j < T)]
    per = calls.groupby(["caller", "callee", "j"])["lat"].mean()
    out = {}
    for (c, v), g in per.groupby(level=[0, 1]):
        g = g[g > 0]
        x = np.full(T, np.nan)
        x[g.index.get_level_values("j")] = np.log(g.to_numpy())
        base = x[:warmup][np.isfinite(x[:warmup])]
        if len(base) < 2:
            continue
        z = (x - base.mean()) / max(base.std(), floor)
        with np.errstate(invalid="ignore"):
            out[host[c]] = np.fmax(out.get(host[c], np.full(T, np.nan)), z)
    return out


HOST_SIGNALS = ["latency", "errors", "stop"]  # the host monitor: signals over all calls made by an agent's pods


def host_stats(calls, host, T, sec, step, warmup, floor):
    """{signal: {agent: [T]}} over all calls made by the agent's pods in each step, whatever the pod. latency: z-score
    of the log mean latency against the warm-up steps (spread at least floor), NaN in a step without calls. errors:
    failed share of the calls, NaN without calls or without an error record. stop: 1 - calls / mean calls of a
    warm-up step. An agent without the data of a signal has no entry for it."""
    j = np.floor((calls["t"].to_numpy(float) - sec(0)) / step).astype(int)
    calls = calls.assign(j=j, agent=calls["caller"].map(host))[(j >= 0) & (j < T)]
    out = {s: {} for s in HOST_SIGNALS}
    for h, g in calls.groupby("agent"):
        per = g.groupby("j").agg(lat=("lat", "mean"), err=("err", "mean"), n=("lat", "size")).reindex(range(T))
        lat, n = per["lat"].to_numpy(float), per["n"].fillna(0).to_numpy(float)
        x = np.full(T, np.nan)
        x[lat > 0] = np.log(lat[lat > 0])
        base = x[:warmup][np.isfinite(x[:warmup])]
        if len(base) >= 2:
            out["latency"][h] = (x - base.mean()) / max(base.std(), floor)
        if per["err"].notna().any():
            out["errors"][h] = per["err"].to_numpy(float)
        if n[:warmup].sum() > 0:
            out["stop"][h] = 1.0 - n / n[:warmup].mean()
    return out


def read_calls(path, names):
    """(calls, links) of one run, columns t, caller, callee, lat, err. calls: every call made by a candidate pod of
    `names` (host monitor). links: the calls between two different candidates (link table of the ranking)."""
    calls = pd.read_parquet(path, columns=["t", "caller", "callee", "lat", "err"])
    calls = calls[calls["caller"].isin(names)]
    return calls, calls[calls["callee"].notna() & calls["callee"].isin(names) & (calls["caller"] != calls["callee"])]


def read_link_table(path, names):
    """Link calls of one run between the candidate pods `names`, without self-calls (the links of read_calls)."""
    return read_calls(path, names)[1]


def fit_link_limits(link_normal, mode, quantile, level, q, min_peaks):
    """One link-alarm limit per agent, fitted on its link statistic in the calibration runs (link_normal: {agent: [1-D
    tensor per run]}): SPOT, or the quantile rule when it has fewer than min_peaks peaks (spot), or the quantile rule
    (local). Returns ({agent: ('spot', state) | ('fixed', limit, k)}, agents that got the quantile rule)."""
    if mode == "global":
        raise ValueError("the link alarm has one limit per agent; ad_threshold=global is not supported")
    fits, few = {}, []
    for h, runs in sorted(link_normal.items()):
        runs = [r for r in runs if len(r)]
        if not runs:
            continue
        if mode == "spot" and len(spot_peaks(runs, level)[2]) >= min_peaks:
            fits[h] = ("spot", fit_spot(runs, level, q, f"link alarm {h}"))
        else:
            fits[h] = ("fixed", *fit_local_threshold(runs, quantile))
            few.append(h)
    return fits, few


def agent_link_alarm(stat, fits, warmup, q, quantile, use_persistence, fixed_k=None):
    """{agent: [T] bool} link alarm of one run: the agent's statistic (agent_link_stat) above its limit for its k last
    steps. Limit: the agent's fit (fit_link_limits), streamed along the run for SPOT; an agent without a fit takes the
    quantile rule on this run's warm-up. Steps without a value never alarm.
    fixed_k: one k for every agent (ad_persistence: fixed) in place of the fitted k."""
    out = {}
    for h, x in stat.items():
        known = np.nonzero(np.isfinite(x))[0]
        fit = fits.get(h)
        if fit is None:
            base = x[:warmup][np.isfinite(x[:warmup])]
            fit = ("fixed", *fit_local_threshold([torch.from_numpy(base)], quantile))
        thresh = np.full(len(x), np.inf)
        if fit[0] == "fixed":
            thresh[known], k = fit[1], fit[2]
        else:  # SPOT runs on the known steps only
            start = int((known < warmup).sum())
            thresh[known] = spot_stream(torch.from_numpy(x[known]), fit[1], start, q).numpy()
            k = fit[1]["k"]
        if fixed_k is not None:
            k = fixed_k
        k = k if use_persistence else 1  # as the pod alarm (node_alarms)
        score = torch.from_numpy(np.where(np.isfinite(x), x, -np.inf))
        score[:warmup] = -np.inf
        out[h] = persistent_hot(score[:, None], torch.from_numpy(thresh)[:, None], torch.tensor([k]))[:, 0].numpy()
    return out
