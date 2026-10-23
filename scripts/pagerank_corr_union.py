"""Re-rank saved test samples with trace PageRank on the union of trace and score-correlation edges.

Rankers, all on the same saved RCA evidence (z_rca_hist; triggered RCA as in pagerank_ablation):
  evidence        : node evidence alone (no graph)
  trace           : the configured trace PageRank (must reproduce the saved hits)
  corr_<w>        : PageRank on score-correlation edges only
  union_<w>       : PageRank on trace edges + score-correlation edges
with correlation window <w>:
  pre  : the run's own scores over [warmup, onset)  (before the RCA onset, no fault data)
  post : the run's own scores over the RCA window [onset, onset + rca_window)
Correlation edges: the K pairs with the largest |Pearson| of the RCA score, K = number of trace
pairs in that run's window; undirected, weight |r| rescaled so the mean equals the mean trace
edge weight of the run.

Usage:
    python scripts/pagerank_corr_union.py --config configs/re2-tt.yaml --run_dir <cv repeats dir> --out <prefix>
"""

import argparse
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.scoring import rank_nodes  # noqa: E402
from model.trace_pagerank import (  # noqa: E402
    TracePageRankConfig, mean_node_evidence, personalized_pagerank, trace_adjacency, trace_edge_weights,
)
from scripts.pagerank_ablation import trace_edges, trig_evidence  # noqa: E402

WINDOWS = ["pre", "post"]
VARIANTS = ["evidence", "trace"] + [f"{v}_{w}" for w in WINDOWS for v in ("corr", "union")]
MIN_CORR_STEPS = 3  # shorter correlation windows give no correlation edges (counted in the output)


def corr_adjacency(z, present, a, b, k, scale):
    """Symmetric adjacency of the k strongest |Pearson| pairs of z[a:b] among present nodes."""
    N = z.shape[1]
    A = np.zeros((N, N))
    if b - a < MIN_CORR_STEPS or k == 0:
        return A
    idx = np.where(present)[0]
    X = z[a:b, idx].T
    sd = X.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = (X - X.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, np.nan)[:, None]
    R = np.abs(Z @ Z.T / X.shape[1])
    iu = np.triu_indices(len(idx), 1)
    r = R[iu]
    ok = np.where(~np.isnan(r))[0]
    top = ok[np.argsort(-r[ok])[:k]]
    w = r[top] / r[top].mean() * scale
    for t, wt in zip(top, w):
        i, j = idx[iu[0][t]], idx[iu[1][t]]
        A[i, j] += wt
        A[j, i] += wt
    return A


def pagerank_order(A, evidence, present, cfg):
    """Ranked registry indices, same tie-break as rank_by_trace_pagerank."""
    ranks = personalized_pagerank(A, evidence, present, alpha=cfg.alpha, dangling=cfg.dangling,
                                  max_iter=cfg.max_iter, tolerance=cfg.tolerance)
    return np.lexsort((-evidence, -np.where(present, ranks, -np.inf)))


def rank_variants(z, onset, present, registry, edges, cfg, warmup, window):
    """{variant: ranked node names} for one onset, plus edge counts."""
    z_np, pres = z.numpy(), present.numpy()
    evidence = mean_node_evidence(z_np, pres, onset, cfg.window_steps)
    A_tr = trace_adjacency(registry, edges, cfg)
    pairs = trace_edge_weights(edges, set(registry), cfg.weighting)
    present_names = {registry[i] for i in np.where(pres)[0]}
    pairs = pairs[pairs["caller"].isin(present_names) & pairs["callee"].isin(present_names)]
    k = len({tuple(sorted(p)) for p in zip(pairs["caller"], pairs["callee"])})
    # Only the ratio of correlation to trace weights matters; with no trace edges k = 0 too.
    scale = float(pairs["weight"].mean()) if len(pairs) else 1.0
    order, _, _ = rank_nodes(z, onset, window, present)
    out = {"evidence": [registry[i] for i in order.tolist()],
           "trace": [registry[i] for i in pagerank_order(A_tr, evidence, pres, cfg)]}
    info = {"n_trace_pairs": k}
    for w, (a, b) in {"pre": (warmup, onset), "post": (onset, min(onset + window, z_np.shape[0]))}.items():
        A_c = corr_adjacency(z_np, pres, a, b, k, scale)
        info[f"corr_steps_{w}"] = b - a
        info[f"n_corr_pairs_{w}"] = int((np.triu(A_c, 1) > 0).sum())
        info[f"n_shared_{w}"] = int(sum(A_c[registry.index(c), registry.index(e)] > 0
                                        for c, e in zip(pairs["caller"], pairs["callee"])))
        out[f"corr_{w}"] = [registry[i] for i in pagerank_order(A_c, evidence, pres, cfg)]
        out[f"union_{w}"] = [registry[i] for i in pagerank_order(A_tr + A_c, evidence, pres, cfg)]
    return out, info


def rc_rank(ranked, root_cause):
    return ranked.index(root_cause) + 1 if root_cause in ranked else np.nan


def score_file(path, name, cfg, pr_cfg):
    rows = []
    W, warmup, window = int(cfg["window_size"]), int(cfg["warmup_steps"]), int(cfg["rca_window"])
    with h5py.File(path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        for fault_type in f:
            for key in f[fault_type]:
                g = f[fault_type][key]
                node_info = json.loads(g.attrs["node_info"])
                present = torch.tensor([n in node_info for n in registry])
                root_cause = str(g.attrs["root_cause"])
                onset = int(g.attrs["t_fault"]) - W
                trig_attr = int(g.attrs["trig_onset"])
                trig = None if trig_attr == -1 else trig_attr - W
                onsets = [onset] + ([trig] if trig is not None and trig != onset else [])
                edges = trace_edges(name, g, cfg, onsets)
                row = {"file": str(path), "fault_type": fault_type, "sample": key, "run": str(g.attrs["run"]),
                       "root_cause": root_cause, "detected": trig is not None}
                z = torch.from_numpy(g["z_rca_hist"][:]).float()
                ranked, info = rank_variants(z, onset, present, registry, edges[onset], pr_cfg, warmup, window)
                row.update(info)
                for v in VARIANTS:
                    row[f"{v}_rank"] = rc_rank(ranked[v], root_cause)
                row["trace_matches_saved"] = all(
                    float(row["trace_rank"] <= k) == float(g.attrs[f"ac{k}"]) for k in (1, 3, 5))
                if trig is not None:
                    zt = trig_evidence(g, cfg, present, registry, trig)
                    t_ranked, t_info = rank_variants(zt, trig, present, registry, edges[trig], pr_cfg, warmup, window)
                    row.update({f"trig_{k}": v for k, v in t_info.items()})
                    for v in VARIANTS:
                        row[f"trig_{v}_rank"] = rc_rank(t_ranked[v], root_cause)
                    row["trace_matches_saved"] &= all(
                        float(row["trig_trace_rank"] <= k) == float(g.attrs[f"trig_ac{k}"]) for k in (1, 3, 5))
                rows.append(row)
    print(f"  scored {path}", flush=True)
    return rows


def summary(df, group=None):
    """AC@1/3/5, Avg@5 and mean RC rank per variant; triggered over detected runs only."""
    out = []
    for gkey, d in (df.groupby(group) if group else [("ALL", df)]):
        for v in VARIANTS:
            r = {"group": gkey, "variant": v, "n": len(d)}
            for tag, x in (("", d[f"{v}_rank"]), (" trig", d.loc[d["detected"], f"trig_{v}_rank"])):
                for k in (1, 3, 5):
                    r[f"AC@{k}{tag}"] = (x <= k).mean()
                r[f"Avg@5{tag}"] = np.mean([(x <= k).mean() for k in range(1, 6)])
                r[f"mean_rank{tag}"] = x.mean()
            out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True, help="output CSV prefix")
    a = ap.parse_args()
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    if not cfg["use_trace_pagerank"]:
        raise ValueError(f"{a.config} does not enable trace PageRank")
    h5s = sorted(Path(a.run_dir).glob("*/node_loss_map_*_test.h5"))
    name = re.fullmatch(r"node_loss_map_(.+)_test\.h5", h5s[0].name).group(1)
    pr_cfg = TracePageRankConfig(window_steps=int(cfg["rca_window"]), alpha=float(cfg["tpr_alpha"]),
                                 backward_weight=float(cfg["tpr_backward_weight"]),
                                 weighting=cfg["tpr_weighting"], dangling="personalization", max_iter=1000)
    rows = []
    for p in h5s:
        rows += score_file(p, name, cfg, pr_cfg)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{a.out}_per_sample.csv", index=False)
    s = summary(df)
    s.insert(0, "dataset", name)
    s.to_csv(f"{a.out}_summary.csv", index=False)
    summary(df, "fault_type").to_csv(f"{a.out}_per_fault.csv", index=False)
    mism = int((~df["trace_matches_saved"]).sum())
    print(f"\n{name}: trace ranker differs from saved hits on {mism}/{len(df)} samples")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
