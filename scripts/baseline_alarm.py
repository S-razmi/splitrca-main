"""Calibration-free alarms from a per-run baseline window, scored on held-out validation runs (no test runs).

Per run, the first B seconds of the scored period are its baseline (B from BASELINE_SECONDS, the same
for every dataset); nothing is fitted on other runs.
  * node: each feature's forecast error minus its baseline mean; node score = max over its features;
    threshold = Q quantile of the node's baseline scores.
  * node-out edge: each outgoing link's (lat, err) z-scored on the baseline; per (node, signal) the max
    over its outgoing links; threshold = Q quantile of that max over the baseline.
A unit alarms after K consecutive steps above its threshold (K from K_GRID); the system alarms when any
unit does. Compared, on the same runs and steps, with the calibrated node alarm and the best calibrated
node OR node-out of edge_alarm_select.py (calib+train reference, tail thresholds, target by calibration MCC).

    python scripts/baseline_alarm.py --root outputs --workers 16
"""

import argparse
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.scoring import mean_scaled_node_score, persistent_hot  # noqa: E402
from preprocess.misc import calibration_indices  # noqa: E402
from scripts.edge_alarm import (  # noqa: E402
    FLOORS, GROUPS, MIN_BASE, NETWORK, RAW, apply_link_reference, cache_path, fit_link_reference, fit_scope,
    group_series, run_of, sample_meta, scope_alarm, summary_table, units_of,
)
from scripts.edge_alarm_select import SUP_GRID, train_runs  # noqa: E402
from scripts.local_threshold import (  # noqa: E402
    abs_error, calib_reference, fit_fold, local_alarm, present_nodes, run_metrics, summarize,
)
from scripts.onset_perturbation import read_args  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

BASELINE_SECONDS = [60, 100, 150]  # per-run baseline window
Q = 0.95  # baseline quantile used as the threshold
K_GRID = [1, 2, 3, 5, 10]  # consecutive steps above threshold to alarm


def load_val(path, args, ref_mean, dataset):
    """{sample_idx: run} with per-feature |error| [T, N, F], its mask, the calibrated node score, labels,
    onset, monitored nodes and the raw node-out link values."""
    W, step = int(args.window_size), freq_to_seconds(args.input_freq)
    meta = sample_meta(path, dataset)
    out = {}
    with h5py.File(path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        feat_idx = json.loads(f.attrs["node_feature_indices"])
        for ft in f:
            for key in f[ft]:
                g = f[ft][key]
                node_info = json.loads(g.attrs["node_info"])
                present = present_nodes(g, registry, feat_idx)
                service = torch.tensor([n in node_info and bool(node_info[n][1]) for n in registry])
                err, mask = abs_error(g, args, registry, feat_idx, present)
                run_key, root, t_fault, T = meta[int(key)]
                c = pickle.loads(cache_path(dataset, run_key).read_bytes())
                if tuple(c["grid"]) != (t_fault - W, T, step) or c["components"] != RAW:
                    raise ValueError(f"{run_key}: cached grid/components do not match")
                out[int(key)] = {
                    "id": f"{ft}/{g.attrs['run']}", "fault_type": ft, "err": err, "mask": mask,
                    "score": mean_scaled_node_score(err, mask, ref_mean),
                    "labels": g["labels"][:].astype(int).tolist(), "onset": t_fault - W,
                    "monitored": present & service if args.ad_service_only else present,
                    "links": c["links"], "X": c["x"], "trace": np.full(c["x"].shape[:2], np.nan),
                }
    return registry, out


def persistent_alarm(score, thresh, k, start):
    """[T] any column of score [T, U] above thresh [U] for the last k steps; nothing before `start`."""
    s = score.clone()
    s[:start] = -float("inf")
    return persistent_hot(s, thresh, torch.full(thresh.shape, k, dtype=torch.long)).any(dim=1)


def baseline_node_score(r, B):
    """[T, M] node score with each feature's error centred on its baseline mean (monitored nodes only)."""
    err, mask = r["err"][:, r["monitored"]], r["mask"][r["monitored"]]
    centred = (err - err[:B].mean(dim=0, keepdim=True)).masked_fill(~mask.unsqueeze(0), -float("inf"))
    return centred.max(dim=2).values


def baseline_edge_score(r, B):
    """[T, U] per (node, signal) max over the node's outgoing links of the baseline z-scores."""
    by_node = {}
    for e, (u, _) in enumerate(r["links"]):
        by_node.setdefault(u, []).append(e)
    cols = []
    for node, idx in by_node.items():
        for c in range(len(RAW)):
            x = r["X"][:, idx, c]
            base = x[:B]
            z = np.full(x.shape, np.nan)
            for j in range(len(idx)):
                b = base[:, j][np.isfinite(base[:, j])]
                if len(b) >= MIN_BASE:
                    z[:, j] = (x[:, j] - b.mean()) / max(b.std(), 0.1 * abs(b.mean()), FLOORS[RAW[c]])
            cols.append(np.nan_to_num(np.fmax.reduce(z, axis=1), nan=-np.inf))
    return torch.from_numpy(np.stack(cols, axis=1)) if cols else torch.zeros(r["X"].shape[0], 0)


def baseline_thresholds(score, B):
    """[U] Q quantile of each column's finite baseline values; +inf (never alarms) without any."""
    base = score[:B]
    thr = torch.full((score.shape[1],), float("inf"))
    for u in range(score.shape[1]):
        b = base[:, u][torch.isfinite(base[:, u])]
        if len(b):
            thr[u] = torch.quantile(b.double(), Q).float()
    return thr


def evaluate_unit(fold, val_path, dataset):
    torch.set_num_threads(1)  # one unit per worker process
    args = read_args(fold / "training_log.txt")
    warmup, step = int(args.warmup_steps), freq_to_seconds(args.input_freq)
    with h5py.File(val_path, "r") as f:
        n_val = sum(len(f[ft]) for ft in f.keys())
    calib_idx = list(calibration_indices(n_val, float(args.ad_calib_fraction), args.seed))
    ref_mean = calib_reference(val_path, args, calib_idx)
    registry, val = load_val(val_path, args, ref_mean, dataset)
    calib = [val[i] for i in calib_idx]
    held_out = [r for i, r in val.items() if i not in set(calib_idx)]

    # Calibrated references: node alarm, and node OR node-out with the variant chosen on validation.
    node_thresh, node_k = fit_fold(calib, registry, warmup, float(args.ad_node_quantile))
    node = {id(r): local_alarm(r, node_thresh, node_k, warmup) for r in calib + held_out}
    train = train_runs(val_path.with_name(val_path.name.replace("_val.h5", "_train_eval.h5")), args, dataset)
    ref = fit_link_reference(calib + train, "meanstd")
    for r in calib + held_out:
        apply_link_reference(r, ref)
        r["G"] = {"node-out": group_series(r, "node-out", warmup)}
    cands = {"off": None, **{a: fit_scope(calib, "node-out", warmup, a, "split", tail=True) for a in SUP_GRID}}

    def edge_of(r, thr):
        return torch.zeros_like(node[id(r)]) if thr is None else scope_alarm(r, "node-out", thr)[0]
    best = max(cands, key=lambda a: summarize([run_metrics(node[id(r)] | edge_of(r, cands[a]), r, warmup)
                                               for r in calib], 1.0)["MCC"])
    calib_edge = {id(r): edge_of(r, cands[best]) for r in held_out}

    rows = {}
    for B_sec in BASELINE_SECONDS:
        B = int(round(B_sec / step))
        if B >= min(r["onset"] for r in held_out):
            raise ValueError(f"{dataset}: baseline {B_sec} s reaches the fault onset")

        def add(name, alarm, r):
            m = run_metrics(alarm, r, B)
            rows.setdefault(name, []).append({**m, "dataset": dataset, "fault_type": r["fault_type"],
                                              "network": r["fault_type"] in NETWORK})
        for r in held_out:
            calib_node = node[id(r)].clone()
            calib_node[:B] = False
            add(f"B{B_sec} | calibrated node", calib_node, r)
            add(f"B{B_sec} | calibrated node OR node-out", calib_node | calib_edge[id(r)], r)
            ns, es = baseline_node_score(r, B), baseline_edge_score(r, B)
            nt, et = baseline_thresholds(ns, B), baseline_thresholds(es, B)
            for k in K_GRID:
                n_alarm = persistent_alarm(ns, nt, k, B)
                e_alarm = persistent_alarm(es, et, k, B) if es.shape[1] else torch.zeros_like(n_alarm)
                add(f"B{B_sec} | baseline node k{k}", n_alarm, r)
                add(f"B{B_sec} | baseline node-out k{k}", e_alarm, r)
                add(f"B{B_sec} | baseline node OR node-out k{k}", n_alarm | e_alarm, r)
    return rows, step


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="folder with the node-loss runs, e.g. outputs")
    p.add_argument("--groups", nargs="+", default=list(GROUPS))
    p.add_argument("--workers", type=int, required=True)
    cli = p.parse_args()
    out_dir = cli.root / "edge_alarm" / "baseline_val"
    out_dir.mkdir(parents=True, exist_ok=True)
    units = [(fold, v, ds) for g in cli.groups for fold, v, ds in units_of(run_of(cli.root, GROUPS[g]))]
    print(f"{len(units)} units to evaluate", flush=True)
    with Pool(cli.workers) as pool:
        results = pool.starmap(evaluate_unit, units, chunksize=1)
    rows, step_s = {}, {}
    for (_, _, dataset), (r, step) in zip(units, results):
        step_s[dataset] = step
        for name, rs in r.items():
            rows.setdefault(name, []).extend(rs)
    for rs in rows.values():  # delays in seconds: summarize() gets freq_s=1 on step-scaled delays
        for x in rs:
            x["delay"] = None if x["delay"] is None else x["delay"] * step_s[x["dataset"]]
    overall = summary_table(rows, 1.0, ["dataset"])
    summary_table(rows, 1.0, ["dataset", "network"]).to_csv(out_dir / "by_group.csv", index=False)
    overall.to_csv(out_dir / "overall.csv", index=False)
    pd.set_option("display.width", 250)
    print(overall.pivot(index="rule", columns="dataset", values="MCC").round(3).to_string())


if __name__ == "__main__":
    main()
