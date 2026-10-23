"""Markdown tables summarising scripts/score_relations.py outputs of several datasets.

Usage:
    python scripts/score_relations_report.py <out dir of score_relations.py>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METHODS = ["pearson", "spearman", "lagxcorr", "partial", "coexceed"]
GRAPHS = ["raw_latency", "raw_all"]
SEGMENTS = ["normal", "fault"]
TOP = 10


def md(df, digits=3):
    return df.round(digits).to_markdown(index=False)


def mean_se(x):
    x = x.dropna()
    return f"{x.mean():.3f} ± {x.std(ddof=1) / np.sqrt(len(x)):.3f}" if len(x) > 1 else "n/a"


def randomness_table(s):
    g = s[s["method"].isin(METHODS)].groupby(["segment", "method"], sort=False)
    return g.agg(obs=("obs_mean", "mean"), shift_null=("shift_mean", "mean"),
                 run_null=("run_mean", "mean"), frac_gt_shift95=("frac_gt_shift95", "mean"),
                 frac_gt_run95=("frac_gt_run95", "mean")).reset_index()


def trace_table(s):
    rows = []
    for (seg, m), d in s.groupby(["segment", "method"], sort=False):
        rows.append(dict(segment=seg, method=m, auroc=mean_se(d["auroc_trace"]),
                         frac_auroc_gt_05=(d["auroc_trace"].dropna() > 0.5).mean(),
                         prec_at_E=d["prec_trace"].mean(), random_prec=d["trace_density"].mean(),
                         **{f"hop{h}": d[f"hop{h}_mean"].mean() for h in range(1, 5)}))
    return pd.DataFrame(rows)


def raw_table(s):
    d = s[s["method"].isin(METHODS)]
    rows = []
    for (seg, m), x in d.groupby(["segment", "method"], sort=False):
        rows.append(dict(segment=seg, method=m,
                         rho_latency=mean_se(x["rho_raw_latency"]),
                         frac_p05_latency=(x["p_raw_latency"].dropna() < 0.05).mean(),
                         rho_all=mean_se(x["rho_raw_all"]),
                         frac_p05_all=(x["p_raw_all"].dropna() < 0.05).mean()))
    return pd.DataFrame(rows)


def pair_level_table(ddir):
    """Across node pairs of the dataset-level matrices: Spearman of score relation with graphs."""
    rows = []
    for seg in SEGMENTS:
        for m in METHODS:
            p = pd.read_csv(ddir / f"pairs_{seg}_{m}.csv")
            r = dict(segment=seg, method=m, n_pairs=len(p))
            for g in ["trace_freq", "raw_latency", "raw_all"]:
                ok = p[["obs", g]].dropna()
                r[f"rho_{g}"] = spearmanr(ok["obs"], ok[g])[0] if len(ok) > 2 else np.nan
                r[f"n_{g}"] = len(ok)
            rows.append(r)
    return pd.DataFrame(rows)


def direction_table(d, max_lag):
    rows = []
    for seg, x in d.groupby("segment", sort=False):
        inner = x[x["lag"].abs() < max_lag]  # lags at the search boundary are not a real peak
        rows.append(dict(segment=seg, n_edges=len(x), n_inside_lag_range=len(inner),
                         caller_leads=(inner["lag"] > 0).mean(), callee_leads=(inner["lag"] < 0).mean(),
                         simultaneous=(inner["lag"] == 0).mean()))
    return pd.DataFrame(rows)


def rc_table(s):
    d = s[s["method"].isin(METHODS)].dropna(subset=["rc_pair_mean"])
    g = d.groupby(["segment", "method"], sort=False)
    out = g.agg(rc_pairs=("rc_pair_mean", "mean"), other_pairs=("other_pair_mean", "mean")).reset_index()
    out["frac_samples_rc_higher"] = g.apply(
        lambda x: (x["rc_pair_mean"] > x["other_pair_mean"]).mean(), include_groups=False).values
    return out


def top_pairs(ddir, seg, m, by):
    p = pd.read_csv(ddir / f"pairs_{seg}_{m}.csv")
    p = p[p["n"] >= max(3, 0.2 * p["n"].max())]
    return p.sort_values(by, ascending=False).head(TOP)[
        ["node_a", "node_b", "n", "obs", "shift_null", "run_null", "excess_t", "trace_freq", "raw_latency", "raw_all"]]


def main():
    root = Path(sys.argv[1])
    parts = []
    for ddir in sorted(p for p in root.iterdir() if (p / "meta.json").is_file()):
        meta = json.load(open(ddir / "meta.json"))
        s = pd.read_csv(ddir / "sample_stats.csv")
        d = pd.read_csv(ddir / "edge_direction.csv")
        seg_len = s[s["method"] == "pearson"].groupby("segment")["T"].median().to_dict()
        parts += [
            f"# {meta['dataset']}",
            f"score `{meta['score']}`, {meta['n_samples']} test samples, {meta['n_nodes']} nodes, "
            f"median segment length normal {seg_len['normal']:.0f} / fault {seg_len['fault']:.0f} steps, "
            f"mean trace edges per sample {s['n_trace_edges'].mean():.1f}, max lag {meta['max_lag_sec']} s",
            "## Different from random? (mean |relation| per sample; frac of pairs above the null 95th pct, 0.05 expected)",
            md(randomness_table(s)),
            "## Agreement with the trace graph (per sample; hopK = mean relation of pairs K hops apart, 4 = 4+ or disconnected)",
            md(trace_table(s)),
            "## Agreement with raw-metric graphs (per-sample Mantel Spearman rho; frac of samples with p < 0.05)",
            md(raw_table(s)),
            "## Dataset-level pair matrices: Spearman rho across node pairs",
            md(pair_level_table(ddir)),
            "## Lead/lag on trace edges (lagxcorr)",
            md(direction_table(d, meta["max_lag_steps"])),
            "## Pairs involving the root cause vs other pairs",
            md(rc_table(s)),
        ]
        for seg in SEGMENTS:
            parts += [f"## Strongest pairs, {seg}, spearman (by mean relation)",
                      md(top_pairs(ddir, seg, "spearman", "obs")),
                      f"## Strongest run-specific pairs, {seg}, spearman (by t of excess over run null)",
                      md(top_pairs(ddir, seg, "spearman", "excess_t"))]
    (root / "report_tables.md").write_text("\n\n".join(parts) + "\n")
    print(f"wrote {root / 'report_tables.md'}")


if __name__ == "__main__":
    main()
