"""Build the interactive trace-vs-score-correlation graph page from score_relations.py outputs.

Node values are per-node anomaly scores (mean over test runs of the segment mean); edges are the
dataset-level trace frequency and score relation from pairs_<segment>_<method>.csv.

Usage:
    python scripts/score_relations_graph.py --root outputs/score_relations --out outputs/score_relations/score_graph.html
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

SCORES = ["ad_score_hist", "z_raw_hist"]
SEGMENTS = ["normal", "fault"]
METHODS = ["pearson", "spearman", "lagxcorr", "partial", "coexceed"]
TEMPLATE = Path(__file__).with_name("score_relations_graph_template.html")


def node_scores(run_dir, window_size, warmup):
    """{score: {segment: {node: mean}}} and root-cause counts, over all test samples."""
    sums = {s: {seg: {} for seg in SEGMENTS} for s in SCORES}
    rc = {}
    for path in sorted(Path(run_dir).glob("*/node_loss_map_*_test.h5")):
        with h5py.File(path, "r") as f:
            registry = json.loads(f.attrs["node_registry"])
            for ft in f:
                for key in f[ft]:
                    g = f[ft][key]
                    present = json.loads(g.attrs["node_info"])
                    onset = int(g.attrs["t_fault"]) - window_size
                    rc[str(g.attrs["root_cause"])] = rc.get(str(g.attrs["root_cause"]), 0) + 1
                    for s in SCORES:
                        x = g[s][:]
                        for seg, (a, b) in {"normal": (warmup, onset), "fault": (onset, x.shape[0])}.items():
                            m = x[a:b].mean(axis=0)
                            for r, n in enumerate(registry):
                                if n in present:
                                    sums[s][seg].setdefault(n, []).append(float(m[r]))
    means = {s: {seg: {n: float(np.mean(v)) for n, v in d.items()} for seg, d in sd.items()}
             for s, sd in sums.items()}
    return means, rc


def directions(ddir):
    """Majority caller per undirected pair, over all runs and segments."""
    d = pd.read_csv(ddir / "edge_direction.csv", usecols=["caller", "callee"])
    counts = d.value_counts().to_dict()
    out = {}
    for (a, b), c in counts.items():
        if c >= counts.get((b, a), 0):
            out[tuple(sorted((a, b)))] = [a, b]
    return out


def dataset_block(root, name, run_dir, window_size, warmup):
    base = pd.read_csv(root / SCORES[0] / name / "pairs_normal_pearson.csv")
    nodes = sorted(set(base["node_a"]) | set(base["node_b"]))
    idx = {n: i for i, n in enumerate(nodes)}
    pairs = sorted({tuple(sorted((idx[a], idx[b]))) for a, b in zip(base["node_a"], base["node_b"])})
    pidx = {p: k for k, p in enumerate(pairs)}

    def column(df, col):
        v = np.full(len(pairs), np.nan)
        for a, b, x in zip(df["node_a"], df["node_b"], df[col]):
            v[pidx[tuple(sorted((idx[a], idx[b])))]] = x
        return [None if np.isnan(x) else round(float(x), 4) for x in v]

    means, rc = node_scores(run_dir, window_size, warmup)
    dirs = directions(root / SCORES[0] / name)
    block = dict(
        nodes=[dict(name=n, rc_runs=rc.get(n, 0),
                    score={s: {seg: round(means[s][seg][n], 4) for seg in SEGMENTS} for s in SCORES})
               for n in nodes],
        pairs=[[a, b] for a, b in pairs],
        caller=[idx[dirs[(nodes[a], nodes[b])][0]] if (nodes[a], nodes[b]) in dirs else None
                for a, b in pairs],
        trace={}, raw_latency={}, rel={},
    )
    for seg in SEGMENTS:
        df = pd.read_csv(root / SCORES[0] / name / f"pairs_{seg}_pearson.csv")
        block["trace"][seg] = column(df, "trace_freq")
        block["raw_latency"][seg] = column(df, "raw_latency")
    for s in SCORES:
        block["rel"][s] = {}
        for seg in SEGMENTS:
            block["rel"][s][seg] = {}
            for m in METHODS:
                df = pd.read_csv(root / s / name / f"pairs_{seg}_{m}.csv")
                block["rel"][s][seg][m] = dict(obs=column(df, "obs"), run_null=column(df, "run_null"),
                                               t=column(df, "excess_t"))
    return block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    data = {}
    for s in SCORES:
        for meta_path in sorted((root / s).glob("*/meta.json")):
            meta = json.load(open(meta_path))
            name = meta["dataset"]
            if name in data:
                continue
            cfg = {"RE2-OB": "configs/re2-ob.yaml", "RE2-TT": "configs/re2-tt.yaml",
                   "RCABENCH": "configs/rcabench.yaml"}[name]
            c = yaml.safe_load(open(cfg))
            data[name] = dataset_block(root, name, meta["run_dir"], int(c["window_size"]), int(c["warmup_steps"]))
            data[name]["n_samples"] = meta["n_samples"]
            print(f"  {name}: {len(data[name]['nodes'])} nodes, {len(data[name]['pairs'])} pairs", flush=True)
    html = TEMPLATE.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    Path(a.out).write_text(html)
    print(f"wrote {a.out} ({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
