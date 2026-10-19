"""Offline ablation of the trace-PageRank RCA ranker on saved node_loss_map_*.h5 files.

Re-ranks every sample with four rankers on the same saved node evidence:
  anomaly_score  : rank by the node anomaly evidence alone (no graph)
  pr_no_latency  : PageRank without the latency term (calls_latency -> calls, latency -> uniform)
  pr_no_backward : PageRank without callee->caller edges (tpr_backward_weight = 0)
  pr_full        : the configured trace PageRank

Usage:
    python scripts/pagerank_ablation.py --config configs/rcabench.yaml <test.h5> [<test.h5> ...]
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.scoring import feature_topk_zscore, rank_nodes  # noqa: E402
from model.trace_pagerank import TracePageRankConfig, rank_by_trace_pagerank  # noqa: E402
from preprocess.trace_edges import build_window_edge_summaries_from_parquet  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

VARIANTS = ["anomaly_score", "pr_no_latency", "pr_no_backward", "pr_full"]
NO_LATENCY = {"calls_latency": "calls", "latency": "uniform"}


def pagerank_configs(cfg):
    """TracePageRankConfig per graph variant (same fixed settings as RCAClient)."""
    base = dict(
        window_steps=int(cfg["rca_window"]),
        alpha=float(cfg["tpr_alpha"]),
        dangling="personalization",
        max_iter=1000,
    )
    weighting = cfg["tpr_weighting"]
    backward = float(cfg["tpr_backward_weight"])
    return {
        "pr_no_latency": TracePageRankConfig(
            **base, backward_weight=backward, weighting=NO_LATENCY[weighting]
        ),
        "pr_no_backward": TracePageRankConfig(
            **base, backward_weight=0.0, weighting=weighting
        ),
        "pr_full": TracePageRankConfig(**base, backward_weight=backward, weighting=weighting),
    }


def trace_edges(name, g, cfg, onsets):
    """Edge summaries per RCA onset, as RCAClient._trace_edge_summaries builds them."""
    t_fault = int(g.attrs["t_fault"])
    step_sec = freq_to_seconds(cfg["input_freq"])
    step_offset = int(cfg["window_size"]) + int(cfg["horizon"]) - 1
    offsets = [int((o + step_offset - t_fault) * step_sec) for o in onsets]
    window_sec = int(cfg["rca_window"]) * step_sec
    registry = set(json.loads(g.file.attrs["node_registry"]))
    run = str(g.attrs["run"])
    # Same per-run edge cache (trace_edges.parquet) that RCAClient reads.
    if name == "RCABENCH":
        matches = list(Path(cfg["processed_dir"], "RCABENCH", "RCABENCH").glob(f"*/{run}"))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one artifact dir for {run}, found {matches}")
        run_dir = matches[0]
    elif re.fullmatch(r"RE\d+-(TT|OB|SS)", name):
        run_dir = Path(cfg["processed_dir"], "RE2", name, f"{g.attrs['root_cause']}_{g.attrs['fault_type']}", run)
    else:
        raise ValueError(f"no trace-edge source for dataset {name!r}")
    by_offset = build_window_edge_summaries_from_parquet(
        edge_parquet=run_dir / "trace_edges.parquet",
        onset_offsets_sec=offsets,
        window_sec=window_sec,
        known_nodes=registry,
    )
    return {o: by_offset[off] for o, off in zip(onsets, offsets)}


def trig_evidence(g, cfg, present, registry, onset):
    """RCA node evidence for the triggered onset (feature_topk re-standardizes at the onset)."""
    if cfg["rca_score"] == "node_mean":
        return torch.from_numpy(g["z_raw_hist"][:]).float()
    seq = torch.from_numpy(g["input_data"][:]).float()
    mu_h = torch.from_numpy(g["mu_h"][:]).float()
    node_info = json.loads(g.attrs["node_info"])
    feat_idx_of = json.loads(g.file.attrs["node_feature_indices"])
    T, W = mu_h.shape[0], int(cfg["window_size"])
    feature_err = torch.zeros((T, len(registry), seq.shape[2]))
    feature_mask = torch.zeros((len(registry), seq.shape[2]), dtype=torch.bool)
    for r, name in enumerate(registry):
        if not present[r]:
            continue
        fi = feat_idx_of[name]
        target = seq[W : W + T, node_info[name][0], fi]
        feature_err[:, r, fi] = (mu_h[:, r, fi] - target) ** 2
        feature_mask[r, fi] = True
    ref = feature_err[:onset]
    return feature_topk_zscore(
        feature_err, ref_mu=ref.mean(dim=0), ref_sd=ref.std(dim=0),
        feature_mask=feature_mask, present=present,
        topk=int(cfg["rca_feature_topk"]), std_floor=float(cfg["rca_feature_std_floor"]),
    )


def rank_all(z, onset, present, registry, edges, cfg, pr_cfgs):
    """Ranked node names per variant."""
    order, _, _ = rank_nodes(z, onset, int(cfg["rca_window"]), present)
    out = {"anomaly_score": [registry[i] for i in order.tolist()]}
    for v, pc in pr_cfgs.items():
        res = rank_by_trace_pagerank(
            node_names=registry, z=z.numpy(), present=present.numpy(),
            edge_stats=edges, onset_index=onset, cfg=pc,
        )
        out[v] = res["ranked_nodes"]
    return out


def hits(ranked, root_cause):
    return [1.0 if root_cause in ranked[:k] else 0.0 for k in range(1, 6)]


def score_file(path, name, cfg, pr_cfgs):
    rows = []
    f = h5py.File(path, "r")
    registry = json.loads(f.attrs["node_registry"])
    W = int(cfg["window_size"])
    for fault_type in f.keys():
        for key in f[fault_type].keys():
            g = f[fault_type][key]
            node_info = json.loads(g.attrs["node_info"])
            present = torch.tensor([n in node_info for n in registry])
            root_cause = str(g.attrs["root_cause"])
            onset = int(g.attrs["t_fault"]) - W
            # save_node_loss_map stores an undetected run's trig_onset as -1.
            trig_attr = int(g.attrs["trig_onset"])
            trig = None if trig_attr == -1 else trig_attr - W
            onsets = [onset] + ([trig] if trig is not None and trig != onset else [])
            edges = trace_edges(name, g, cfg, onsets)

            z = torch.from_numpy(g["z_rca_hist"][:]).float()
            ranked = rank_all(z, onset, present, registry, edges[onset], cfg, pr_cfgs)
            row = {"file": str(path), "fault_type": fault_type, "run": str(g.attrs["run"]),
                   "detected": trig is not None}
            for v in VARIANTS:
                for k, h in enumerate(hits(ranked[v], root_cause), 1):
                    row[f"{v}_ac{k}"] = h
            # Consistency check: pr_full must reproduce what evaluate() saved.
            row["full_matches_saved"] = all(
                row[f"pr_full_ac{k}"] == float(g.attrs[f"ac{k}"]) for k in (1, 3, 5)
            )
            if trig is not None:
                zt = trig_evidence(g, cfg, present, registry, trig)
                t_ranked = rank_all(zt, trig, present, registry, edges[trig], cfg, pr_cfgs)
                for v in VARIANTS:
                    for k, h in enumerate(hits(t_ranked[v], root_cause), 1):
                        row[f"{v}_trig_ac{k}"] = h
                row["full_matches_saved"] &= all(
                    row[f"pr_full_trig_ac{k}"] == float(g.attrs[f"trig_ac{k}"]) for k in (1, 3, 5)
                )
            rows.append(row)
            print(f"  {fault_type}/{key} done", flush=True)
    return rows


def summary(df):
    """AC@1/3/5 and Avg@5 per variant; triggered metrics over detected runs only."""
    out = []
    det = df[df["detected"]]
    for v in VARIANTS:
        r = {"variant": v, "n": len(df), "n_detected": len(det)}
        for tag, d, pre in (("", df, f"{v}_ac"), (" trig", det, f"{v}_trig_ac")):
            acs = [d[f"{pre}{k}"].mean() for k in range(1, 6)]
            r.update({f"AC@1{tag}": acs[0], f"AC@3{tag}": acs[2], f"AC@5{tag}": acs[4],
                      f"Avg@5{tag}": float(np.mean(acs))})
        out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="output CSV prefix")
    ap.add_argument("h5", nargs="+")
    a = ap.parse_args()
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    if not cfg["use_trace_pagerank"]:
        raise ValueError(f"{a.config} does not enable trace PageRank")
    name = re.fullmatch(r"node_loss_map_(.+)_test\.h5", Path(a.h5[0]).name).group(1)
    pr_cfgs = pagerank_configs(cfg)

    rows = []
    for p in a.h5:
        print(f"Scoring {p}", flush=True)
        rows += score_file(p, name, cfg, pr_cfgs)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{a.out}_per_sample.csv", index=False)
    s = summary(df)
    s.insert(0, "dataset", name)
    s.to_csv(f"{a.out}_summary.csv", index=False)
    mism = int((~df["full_matches_saved"]).sum())
    print(f"\n{name}: pr_full differs from saved evaluate() hits on {mism}/{len(df)} samples")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
