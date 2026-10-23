"""Pairwise relations between node anomaly scores, against random baselines and against
the trace call graph and raw-metric correlation graphs.

For every test sample of a cv run (all folds) and each segment (normal = warmup..onset,
fault = onset..end) it computes node-pair relation strengths of the anomaly score with
five methods and two random baselines:
  shift : every node's series circularly shifted by an independent random offset
  run   : every node's series taken from a different random test run (same alignment)
and compares them with the per-segment trace graph (trace_edges.parquet) and the raw
latency (trace-lat-mean) / all-metric correlation graphs (sequence.h5).

Usage:
    python scripts/score_relations.py --config configs/re2-ob.yaml \
        --run_dir outputs/RE2-OB/trace_pagerank/<repeats dir> --score ad_score_hist --out <dir>
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy.sparse.csgraph import shortest_path
from scipy.stats import rankdata
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.utils import freq_to_seconds  # noqa: E402

METHODS = ["pearson", "spearman", "lagxcorr", "partial", "coexceed"]
SEGMENTS = ["normal", "fault"]
MAX_LAG_SEC = 30  # lag range of lagxcorr, in seconds (same for every dataset)
EXCEED_Q = 0.9  # coexceed: a node "exceeds" above its own 90th percentile in the segment
N_SURROGATES = 10  # surrogates per null and sample
N_MANTEL = 200  # node-label permutations for the raw-graph Mantel test
LAT_FEATURE = "trace-lat-mean"
MAX_HOP = 4  # hop distances >= MAX_HOP (and disconnected) are pooled


# ---------------------------------------------------------------- relation methods


def standardize(X):
    """Row-wise z-score; constant rows become NaN."""
    sd = X.std(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (X - X.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, np.nan)


def corr(X):
    Z = standardize(X)
    return Z @ Z.T / X.shape[1]


def lagged_xcorr(X, max_lag):
    """Signed corr with the largest |value| over lags; lag[i, j] > 0 means i leads j."""
    n, T = X.shape
    best = np.zeros((n, n))
    best_lag = np.zeros((n, n), dtype=int)
    for lag in range(-max_lag, max_lag + 1):
        A = X[:, : T - lag] if lag >= 0 else X[:, -lag:]
        B = X[:, lag:] if lag >= 0 else X[:, : T + lag]
        c = standardize(A) @ standardize(B).T / A.shape[1]
        better = np.abs(c) > np.abs(best)
        best[better] = c[better]
        best_lag[better] = lag
    best[np.isnan(corr(X))] = np.nan
    return best, best_lag


def partial_corr(X):
    """Partial correlation from the Ledoit-Wolf precision matrix of the non-constant rows."""
    n = X.shape[0]
    ok = X.std(axis=1) > 0
    P = LedoitWolf().fit(standardize(X[ok]).T).precision_
    d = np.sqrt(np.diag(P))
    out = np.full((n, n), np.nan)
    out[np.ix_(ok, ok)] = -P / np.outer(d, d)
    return out


def coexceed(X):
    """Jaccard overlap of the steps where each node is above its own EXCEED_Q quantile."""
    E = (X > np.quantile(X, EXCEED_Q, axis=1, keepdims=True)).astype(float)
    inter = E @ E.T
    union = E.sum(1)[:, None] + E.sum(1)[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        out = inter / union
    out[X.std(axis=1) == 0] = np.nan
    out[:, X.std(axis=1) == 0] = np.nan
    return out


def relations(X, max_lag):
    """{method: (n, n) relation strength}, plus the lagxcorr lag matrix."""
    lx, lag = lagged_xcorr(X, max_lag)
    strength = {
        "pearson": np.abs(corr(X)),
        "spearman": np.abs(corr(rankdata(X, axis=1))),
        "lagxcorr": np.abs(lx),
        "partial": np.abs(partial_corr(X)),
        "coexceed": coexceed(X),
    }
    return strength, lag


# ---------------------------------------------------------------- data loading


def run_dir_of(name, g, processed_dir):
    """Processed run folder (sequence.h5, trace_edges.parquet) of a saved sample."""
    run = str(g.attrs["run"])
    if name == "RCABENCH":
        matches = list(Path(processed_dir, "RCABENCH", "RCABENCH").glob(f"*/{run}"))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one run dir for {run}, found {matches}")
        return matches[0]
    if re.fullmatch(r"RE\d+-(TT|OB|SS)", name):
        return Path(processed_dir, "RE2", name,
                    f"{g.attrs['root_cause']}_{g.attrs['fault_type']}", run)
    raise ValueError(f"no processed-data source for dataset {name!r}")


def load_samples(h5_paths, name, cfg, score_key):
    """One dict per test sample: score series per segment, raw series, trace edges."""
    W, warmup = int(cfg["window_size"]), int(cfg["warmup_steps"])
    if int(cfg["horizon"]) != 1:
        raise ValueError("score/step alignment below assumes horizon == 1")
    step_sec = freq_to_seconds(cfg["input_freq"])
    samples = []
    for path in h5_paths:
        with h5py.File(path, "r") as f:
            registry = json.loads(f.attrs["node_registry"])
            feat_idx = json.loads(f.attrs["node_feature_indices"])
            for fault_type in f:
                for key in f[fault_type]:
                    g = f[fault_type][key]
                    node_info = json.loads(g.attrs["node_info"])
                    feat_names = json.loads(g.attrs["feature_names"])
                    present = [r for r, n in enumerate(registry) if n in node_info]
                    score = g[score_key][:][:, present].T  # (n, T)
                    onset = int(g.attrs["t_fault"]) - W
                    rdir = run_dir_of(name, g, cfg["processed_dir"])
                    with h5py.File(rdir / "sequence.h5", "r") as s:
                        raw_x = s["x"][:]
                        raw_nodes = json.loads(s.attrs["node_info"])
                        raw_feats = json.loads(s.attrs["feature_names"])
                    T = score.shape[1]
                    # raw[i, f, t]: node i's model features, aligned to score steps
                    raw = {}
                    for r in present:
                        node = registry[r]
                        cols = [raw_feats.index(feat_names[k]) for k in feat_idx[node]]
                        raw[node] = {feat_names[k]: raw_x[W : W + T, raw_nodes[node][0], c]
                                     for k, c in zip(feat_idx[node], cols)}
                    samples.append(dict(
                        id=f"{path.parent.name}/{fault_type}/{key}",
                        fault_type=fault_type,
                        root_cause=str(g.attrs["root_cause"]),
                        nodes=[registry[r] for r in present],
                        reg_idx=np.array(present),
                        seg={"normal": (warmup, onset), "fault": (onset, T)},
                        score=score,
                        raw=raw,
                        edges=pd.read_parquet(rdir / "trace_edges.parquet",
                                              columns=["t", "caller", "callee"]),
                        # score step t <-> seconds relative to injection
                        step_to_sec=lambda t, o=onset: (t - o) * step_sec,
                    ))
            print(f"  loaded {path}", flush=True)
    return registry, samples


# ---------------------------------------------------------------- graphs


def trace_graph(sample, a, b):
    """Directed call adjacency among the sample's nodes for score steps [a, b)."""
    lo, hi = sample["step_to_sec"](a), sample["step_to_sec"](b)
    e = sample["edges"]
    e = e[(e["t"] >= lo) & (e["t"] < hi) & (e["caller"] != e["callee"])]
    idx = {n: i for i, n in enumerate(sample["nodes"])}
    A = np.zeros((len(idx), len(idx)), dtype=bool)
    for caller, callee in e[["caller", "callee"]].drop_duplicates().itertuples(index=False):
        if caller in idx and callee in idx:
            A[idx[caller], idx[callee]] = True
    return A


def raw_graphs(sample, a, b):
    """|corr| of raw latency, and mean |corr| over the features two nodes share."""
    nodes = sample["nodes"]
    n = len(nodes)
    feats = sorted({f for nd in nodes for f in sample["raw"][nd]})
    total, count = np.zeros((n, n)), np.zeros((n, n))
    lat = np.full((n, n), np.nan)
    for f in feats:
        has = np.array([f in sample["raw"][nd] for nd in nodes])
        X = np.array([sample["raw"][nodes[i]][f][a:b] for i in np.where(has)[0]])
        if np.isnan(X).any():
            raise ValueError(f"{sample['id']}: NaN in raw feature {f}")
        C = np.abs(corr(X))
        sub = np.ix_(has, has)
        total[sub] += np.nan_to_num(C)
        count[sub] += ~np.isnan(C)
        if f == LAT_FEATURE:
            lat[sub] = C
    with np.errstate(invalid="ignore", divide="ignore"):
        allm = total / count
    return lat, allm


def hop_distance(A):
    D = shortest_path(A | A.T, unweighted=True, directed=False)
    return np.minimum(D, MAX_HOP)


# ---------------------------------------------------------------- surrogates


def shift_surrogate(X, rng, max_lag):
    T = X.shape[1]
    lo = min(max_lag + 1, T // 2)
    return np.array([np.roll(x, rng.integers(lo, T - lo + 1)) for x in X])


def run_surrogate(sample, samples, seg, rng):
    """Each node's segment series from its own random other run (no two nodes share a donor)
    that has the node and a long-enough segment; rows with no such run left are NaN."""
    a, b = sample["seg"][seg]
    onset = sample["seg"]["fault"][0]
    out = np.full((len(sample["nodes"]), b - a), np.nan)
    order = [samples[k] for k in rng.permutation(len(samples)) if samples[k] is not sample]
    used = set()
    for i in rng.permutation(len(sample["nodes"])):
        node = sample["nodes"][i]
        d = next((s for s in order if id(s) not in used and node in s["nodes"]
                  and s["seg"]["fault"][0] - (onset - a) >= 0
                  and s["seg"]["fault"][0] + (b - onset) <= s["score"].shape[1]), None)
        if d is None:
            continue
        used.add(id(d))
        d_onset = d["seg"]["fault"][0]
        out[i] = d["score"][d["nodes"].index(node), d_onset - (onset - a) : d_onset + (b - onset)]
    return out


def surrogate_strengths(make, max_lag):
    """Mean over N_SURROGATES of the per-pair strength, and all values pooled."""
    stacks = {m: [] for m in METHODS}
    for _ in range(N_SURROGATES):
        X = make()
        ok = ~np.isnan(X).any(axis=1)
        s = {m: np.full((X.shape[0],) * 2, np.nan) for m in METHODS}
        sub, _ = relations(X[ok], max_lag)
        for m in METHODS:
            s[m][np.ix_(ok, ok)] = sub[m]
            stacks[m].append(s[m])
    return {m: np.nanmean(np.array(v), axis=0) for m, v in stacks.items()}, stacks


# ---------------------------------------------------------------- comparisons


def upper(M):
    return M[np.triu_indices(M.shape[0], 1)]


def mantel(S, R, rng):
    """Spearman rho between two node-pair matrices and its node-permutation p-value."""
    iu = np.triu_indices(S.shape[0], 1)
    ok = ~np.isnan(S[iu]) & ~np.isnan(R[iu])
    if ok.sum() < 3 or np.std(S[iu][ok]) == 0 or np.std(R[iu][ok]) == 0:
        return np.nan, np.nan
    rS = rankdata(S[iu][ok])
    rho = np.corrcoef(rS, rankdata(R[iu][ok]))[0, 1]
    hits = 0
    for _ in range(N_MANTEL):
        p = rng.permutation(S.shape[0])
        Rp = R[np.ix_(p, p)][iu]
        okp = ~np.isnan(S[iu]) & ~np.isnan(Rp)
        if okp.sum() < 3:
            continue
        hits += np.corrcoef(rankdata(S[iu][okp]), rankdata(Rp[okp]))[0, 1] >= rho
    return rho, (hits + 1) / (N_MANTEL + 1)


def auroc(S, A):
    """How well strength separates trace-connected pairs from the rest (0.5 = random)."""
    s, y = upper(S), upper(A | A.T)
    ok = ~np.isnan(s)
    if y[ok].all() or not y[ok].any():
        return np.nan
    return roc_auc_score(y[ok], s[ok])


def precision_at_edges(S, A):
    """Fraction of the top-|E| strongest pairs that are trace edges, and the random rate."""
    s, y = upper(S), upper(A | A.T)
    ok = ~np.isnan(s)
    k = int(y[ok].sum())
    if k == 0:
        return np.nan, np.nan
    top = np.argsort(-s[ok])[:k]
    return y[ok][top].mean(), y[ok].mean()


# ---------------------------------------------------------------- main loop


def analyse(registry, samples, max_lag, rng):
    N = len(registry)
    rows, dir_rows = [], []
    acc = {(seg, m, k): np.zeros((N, N)) for seg in SEGMENTS for m in METHODS + ["raw_latency", "raw_all", "trace"]
           for k in ("obs", "obs2", "n", "shift", "run", "diff", "diff2", "ndiff")}
    for si, smp in enumerate(samples):
        t0 = time.time()
        rc = smp["nodes"].index(smp["root_cause"]) if smp["root_cause"] in smp["nodes"] else None
        for seg in SEGMENTS:
            a, b = smp["seg"][seg]
            X = smp["score"][:, a:b]
            obs, lag = relations(X, max_lag)
            shift_mean, shift_all = surrogate_strengths(lambda: shift_surrogate(X, rng, max_lag), max_lag)
            run_mean, run_all = surrogate_strengths(lambda: run_surrogate(smp, samples, seg, rng), max_lag)
            A = trace_graph(smp, a, b)
            hops = hop_distance(A)
            lat, allm = raw_graphs(smp, a, b)
            graphs = {"raw_latency": lat, "raw_all": allm}

            # dataset-level per-pair accumulators (registry indices)
            ix = np.ix_(smp["reg_idx"], smp["reg_idx"])
            for m, M in list(obs.items()) + list(graphs.items()) + [("trace", (A | A.T).astype(float))]:
                ok = ~np.isnan(M)
                acc[(seg, m, "obs")][ix] += np.where(ok, M, 0)
                acc[(seg, m, "obs2")][ix] += np.where(ok, M, 0) ** 2
                acc[(seg, m, "n")][ix] += ok
            for m in METHODS:
                d = obs[m] - run_mean[m]
                ok = ~np.isnan(d)
                acc[(seg, m, "shift")][ix] += np.nan_to_num(shift_mean[m])
                acc[(seg, m, "run")][ix] += np.nan_to_num(run_mean[m])
                acc[(seg, m, "diff")][ix] += np.where(ok, d, 0)
                acc[(seg, m, "diff2")][ix] += np.where(ok, d, 0) ** 2
                acc[(seg, m, "ndiff")][ix] += ok

            for m, M in list(obs.items()) + list(graphs.items()):
                o = upper(M)
                row = dict(sample=smp["id"], fault_type=smp["fault_type"], root_cause=smp["root_cause"],
                           segment=seg, method=m, n_nodes=len(smp["nodes"]), T=b - a,
                           n_pairs=int((~np.isnan(o)).sum()), n_trace_edges=int(upper(A | A.T).sum()),
                           obs_mean=np.nanmean(o))
                if m in METHODS:
                    for null, pooled in (("shift", shift_all[m]), ("run", run_all[m])):
                        vals = np.concatenate([upper(v) for v in pooled])
                        q95 = np.nanquantile(vals, 0.95)
                        row[f"{null}_mean"] = np.nanmean(vals)
                        row[f"frac_gt_{null}95"] = np.nanmean(o[~np.isnan(o)] > q95)
                row["auroc_trace"] = auroc(M, A)
                row["prec_trace"], row["trace_density"] = precision_at_edges(M, A)
                for h in range(1, MAX_HOP + 1):
                    row[f"hop{h}_mean"] = np.nanmean(upper(np.where(hops == h, M, np.nan))) \
                        if (upper(hops) == h).any() else np.nan
                if m in METHODS:
                    row["rho_raw_latency"], row["p_raw_latency"] = mantel(M, lat, rng)
                    row["rho_raw_all"], row["p_raw_all"] = mantel(M, allm, rng)
                if rc is not None:
                    others = np.ones(len(smp["nodes"]), bool)
                    others[rc] = False
                    row["rc_pair_mean"] = np.nanmean(np.delete(M[rc], rc))
                    row["other_pair_mean"] = np.nanmean(upper(M[np.ix_(others, others)]))
                rows.append(row)

            # direction of the strongest lag on trace edges
            for i, j in zip(*np.where(A)):
                if not np.isnan(obs["lagxcorr"][i, j]):
                    dir_rows.append(dict(sample=smp["id"], segment=seg, caller=smp["nodes"][i],
                                         callee=smp["nodes"][j], lag=int(lag[i, j]),
                                         strength=obs["lagxcorr"][i, j]))
        print(f"  [{si + 1}/{len(samples)}] {smp['id']} ({time.time() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(dir_rows), acc


def pair_tables(registry, acc, n_samples):
    """Dataset-level per-pair means (over samples where both nodes are present)."""
    N = len(registry)
    iu = np.triu_indices(N, 1)
    out = {}
    for seg in SEGMENTS:
        for m in METHODS:
            n = acc[(seg, m, "n")]
            with np.errstate(invalid="ignore", divide="ignore"):
                nd = acc[(seg, m, "ndiff")]
                dmean = acc[(seg, m, "diff")] / nd
                dsd = np.sqrt(np.maximum(acc[(seg, m, "diff2")] / nd - dmean ** 2, 0) * nd / (nd - 1))
                df = pd.DataFrame(dict(
                    node_a=np.array(registry)[iu[0]], node_b=np.array(registry)[iu[1]],
                    n=n[iu],
                    obs=(acc[(seg, m, "obs")] / n)[iu],
                    shift_null=(acc[(seg, m, "shift")] / n)[iu],
                    run_null=(acc[(seg, m, "run")] / n)[iu],
                    excess_over_run=dmean[iu],
                    excess_t=(dmean / (dsd / np.sqrt(nd)))[iu],
                    trace_freq=(acc[(seg, "trace", "obs")] / acc[(seg, "trace", "n")])[iu],
                    raw_latency=(acc[(seg, "raw_latency", "obs")] / acc[(seg, "raw_latency", "n")])[iu],
                    raw_all=(acc[(seg, "raw_all", "obs")] / acc[(seg, "raw_all", "n")])[iu],
                ))
            out[(seg, m)] = df[df["n"] > 0].sort_values("obs", ascending=False, ignore_index=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_dir", required=True, help="cv repeats dir holding the fold dirs")
    ap.add_argument("--score", required=True, choices=["ad_score_hist", "z_raw_hist", "z_rca_hist", "per_step_nll"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max_samples", type=int, default=None, help="smoke test: first n samples only")
    a = ap.parse_args()
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    h5_paths = sorted(Path(a.run_dir).glob("*/node_loss_map_*_test.h5"))
    if not h5_paths:
        raise FileNotFoundError(f"no node_loss_map_*_test.h5 under {a.run_dir}")
    name = re.fullmatch(r"node_loss_map_(.+)_test\.h5", h5_paths[0].name).group(1)
    max_lag = MAX_LAG_SEC // freq_to_seconds(cfg["input_freq"])
    rng = np.random.default_rng(a.seed)

    registry, samples = load_samples(h5_paths, name, cfg, a.score)
    if a.max_samples is not None:
        samples = samples[: a.max_samples]
    print(f"{name}: {len(samples)} samples, {len(registry)} nodes, max_lag={max_lag} steps")
    rows, dirs, acc = analyse(registry, samples, max_lag, rng)

    out = Path(a.out, name)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "sample_stats.csv", index=False)
    dirs.to_csv(out / "edge_direction.csv", index=False)
    for (seg, m), df in pair_tables(registry, acc, len(samples)).items():
        df.to_csv(out / f"pairs_{seg}_{m}.csv", index=False)
    with open(out / "meta.json", "w") as fh:
        json.dump(dict(dataset=name, run_dir=a.run_dir, score=a.score, n_samples=len(samples),
                       n_nodes=len(registry), max_lag_steps=max_lag, max_lag_sec=MAX_LAG_SEC,
                       n_surrogates=N_SURROGATES, exceed_q=EXCEED_Q, seed=a.seed), fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
