"""Choose the node-out edge-alarm calibration on validation runs only (test runs are never read).

Per (fold, dataset): the node alarm, the node-out link reference and the node-out thresholds are fitted
on the calibration runs (ad_calib_fraction of val); with source 'calib+train' the link reference also
uses the training runs. Every variant is scored on the remaining (non-calibration) validation runs.
Variants: link-reference source (calib, calib+train) x statistic (meanstd, robust) x thresholds
(max = empirical calibration maximum, tail = exponential tail fit), at every FA target.
Supervised variants ('sup-mcc' / 'sup-f1'): the FA target is chosen from SUP_GRID (or the edge alarm
is switched off) to maximize the step MCC / F1 of node OR node-out on the calibration runs, fault
periods included; the chosen target is then applied to the held-out validation runs.
Raw link values come from the edge_alarm.py cache (run it first).

    python scripts/edge_alarm_select.py --root outputs --workers 16
"""

import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess.misc import calibration_indices  # noqa: E402
from scripts.edge_alarm import (  # noqa: E402
    FA_TARGETS, GROUPS, NETWORK, RAW, apply_link_reference, attach_links, cache_path, fit_link_reference,
    fit_scope, group_series, run_of, sample_meta, scope_alarm, summary_table, units_of,
)
from scripts.local_threshold import calib_reference, fit_fold, load_runs, local_alarm, run_metrics, summarize  # noqa: E402
from scripts.onset_perturbation import read_args  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

SOURCES = ["calib", "calib+train"]
STATS = ["meanstd", "robust"]
THRESHOLDS = ["max", "tail"]
SUP_GRID = [0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]  # FA targets tried by the supervised choice


def train_runs(train_path, args, dataset):
    """Raw link values of the training runs: [{'links', 'X', 'onset'}]."""
    W, step = int(args.window_size), freq_to_seconds(args.input_freq)
    out = []
    for key, _, t_fault, T in sample_meta(train_path, dataset).values():
        p = cache_path(dataset, key)
        c = pickle.loads(p.read_bytes())
        if tuple(c["grid"]) != (t_fault - W, T, step) or c["components"] != RAW:
            raise ValueError(f"{p}: cached grid/components {c['grid']}, {c['components']} do not match")
        out.append({"links": c["links"], "X": c["x"], "onset": t_fault - W})
    return out


def evaluate_unit(fold, val_path, dataset):
    torch.set_num_threads(1)  # one unit per worker process
    args = read_args(fold / "training_log.txt")
    warmup = int(args.warmup_steps)
    with h5py.File(val_path, "r") as f:
        n_val = sum(len(f[ft]) for ft in f.keys())
    calib_idx = list(calibration_indices(n_val, float(args.ad_calib_fraction), args.seed))
    ref_mean = calib_reference(val_path, args, calib_idx)
    registry, val = load_runs(val_path, args, ref_mean)
    attach_links(val, sample_meta(val_path, dataset), val_path, args, ref_mean, dataset)
    calib = [val[i] for i in calib_idx]
    held_out = [r for i, r in val.items() if i not in set(calib_idx)]
    train = train_runs(val_path.with_name(val_path.name.replace("_val.h5", "_train_eval.h5")), args, dataset)

    node_thresh, node_k = fit_fold(calib, registry, warmup, float(args.ad_node_quantile))
    rows = {}

    def add(name, alarm, r):
        m = run_metrics(alarm, r, warmup)
        rows.setdefault(name, []).append({**m, "dataset": dataset, "fault_type": r["fault_type"],
                                          "network": r["fault_type"] in NETWORK})

    node = {id(r): local_alarm(r, node_thresh, node_k, warmup) for r in calib + held_out}
    chosen = []
    for r in held_out:
        add("node", node[id(r)], r)
    for source in SOURCES:
        for stat in STATS:
            ref = fit_link_reference(calib + (train if source == "calib+train" else []), stat)
            for r in calib + held_out:
                apply_link_reference(r, ref)
                r["G"] = {"node-out": group_series(r, "node-out", warmup)}
            for thr_kind in THRESHOLDS:
                for a in FA_TARGETS:
                    thr = fit_scope(calib, "node-out", warmup, a, "split", tail=thr_kind == "tail")
                    name = f"{source}|{stat}|{thr_kind} {a}"
                    for r in held_out:
                        edge, _ = scope_alarm(r, "node-out", thr)
                        add(f"edge[{name}]", edge, r)
                        add(f"node OR edge[{name}]", node[id(r)] | edge, r)
                # Supervised: pick the target (or "off") with the best calibration MCC / F1 of node OR edge.
                cands = {"off": None, **{a: fit_scope(calib, "node-out", warmup, a, "split", tail=thr_kind == "tail")
                                         for a in SUP_GRID}}

                def edge_of(r, thr):
                    return torch.zeros_like(node[id(r)]) if thr is None else scope_alarm(r, "node-out", thr)[0]
                scores = {}
                for a, thr in cands.items():
                    s = summarize([run_metrics(node[id(r)] | edge_of(r, thr), r, warmup) for r in calib], 1.0)
                    scores[a] = {"mcc": s["MCC"], "f1": s["F1"]}
                for obj in ("mcc", "f1"):
                    best = max(cands, key=lambda a: scores[a][obj])  # ties: "off", then the smallest target
                    name = f"{source}|{stat}|{thr_kind} sup-{obj}"
                    chosen.append({"dataset": dataset, "fold": fold.name, "variant": name, "target": best,
                                   "calib score": scores[best][obj], "calib score node only": scores["off"][obj]})
                    for r in held_out:
                        edge = edge_of(r, cands[best])
                        add(f"edge[{name}]", edge, r)
                        add(f"node OR edge[{name}]", node[id(r)] | edge, r)
    return rows, freq_to_seconds(args.input_freq), len(held_out), chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="folder with the node-loss runs, e.g. outputs")
    p.add_argument("--groups", nargs="+", default=list(GROUPS))
    p.add_argument("--workers", type=int, required=True)
    cli = p.parse_args()
    out_dir = cli.root / "edge_alarm" / "selection_val"
    out_dir.mkdir(parents=True, exist_ok=True)

    units = [(fold, val_path, dataset) for g in cli.groups for fold, val_path, dataset in units_of(run_of(cli.root, GROUPS[g]))]
    print(f"{len(units)} units to evaluate", flush=True)
    with Pool(cli.workers) as pool:
        results = pool.starmap(evaluate_unit, units, chunksize=1)
    rows, step_s, n_runs, chosen = {}, {}, {}, []
    for (_, _, dataset), (r, freq_s, n, ch) in zip(units, results):
        chosen += ch
        step_s[dataset] = freq_s
        n_runs[dataset] = n_runs.get(dataset, 0) + n
        for name, rs in r.items():
            rows.setdefault(name, []).extend(rs)
    for rs in rows.values():  # delays in seconds: summarize() gets freq_s=1 on step-scaled delays
        for x in rs:
            x["delay"] = None if x["delay"] is None else x["delay"] * step_s[x["dataset"]]
    print("held-out validation runs per dataset:", n_runs)
    overall = summary_table(rows, 1.0, ["dataset"])
    grouped = summary_table(rows, 1.0, ["dataset", "network"])
    overall.to_csv(out_dir / "overall.csv", index=False)
    pd.DataFrame(chosen).to_csv(out_dir / "chosen_targets.csv", index=False)
    grouped.to_csv(out_dir / "by_group.csv", index=False)
    pd.set_option("display.width", 250)
    combined = overall[overall.rule.str.startswith(("node OR", "node"))]
    print(combined.pivot(index="rule", columns="dataset", values="MCC").round(3).to_string())


if __name__ == "__main__":
    main()
