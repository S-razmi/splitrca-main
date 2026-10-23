"""Offline comparison of detection thresholds on saved node_loss_map files. The persistence k
(consecutive steps above threshold to alarm) is a constant from K_GRID, never fitted; only the
threshold is chosen, on the calibration runs (ad_calib_fraction of val):
  * q0.99:     per-node 0.99 quantile of each node's normal calibration scores.
  * f1_local:  per-node q quantile, with q from Q_GRID maximising calibration step F1.
  * f1_global: one threshold for all nodes maximising calibration step F1.
The current method (0.99 quantile, k = longest normal exceedance run + 1) is the reference.
Scores use the calib_set reference for every dataset; metrics are pooled over all test runs.

Usage: python scripts/f1_threshold.py [--max_cases N]
"""

import argparse
import sys
from pathlib import Path

import h5py
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess.misc import calibration_indices  # noqa: E402
from scripts.local_threshold import (  # noqa: E402
    calib_reference, fit_fold, latest_run, load_runs, local_alarm, run_metrics, summarize,
)
from scripts.onset_perturbation import read_args  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

RUNS = {
    "RE2-TT": latest_run(Path("outputs"), "RE2-TT"),
    "RE2-OB": latest_run(Path("outputs"), "RE2-OB"),
    "RCABENCH": latest_run(Path("outputs"), "RCABENCH"),
    "MICROCERL": Path("outputs/MICROCERL-BOOKINFO_MICROCERL-HIPSTER_MICROCERL-SOCKSHOP/"
                      "trace_pagerank/20261019_151616_repeats5_cv3_seed123"),
}
K_GRID = [1, 2, 3]
Q_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.98, 0.99,
          0.995, 0.999, 1.0]
BASE_Q = 0.99
CURRENT = "current (q=0.99, fitted k)"
OUT_DIR = Path("outputs/f1_threshold")


def node_thresholds(calib, n_nodes, warmup, q):
    """[N] q quantile of each node's normal calibration scores; NaN for never-monitored nodes."""
    thresh = torch.full((n_nodes,), float("nan"))
    for n in range(n_nodes):
        normal = [r["score"][warmup:r["onset"], n] for r in calib if r["monitored"][n]]
        if normal:
            thresh[n] = torch.quantile(torch.cat(normal), q)
    return thresh


def f1_on(runs, thresh, k, warmup):
    return summarize([run_metrics(local_alarm(r, thresh, k, warmup), r, warmup) for r in runs], 1.0)["F1"]


def best_local(calib, n_nodes, warmup, k, quantile_thresh):
    """(calib F1, q, thresh) of the q in Q_GRID with the highest calibration F1 (larger q on ties)."""
    best = (-1.0, None, None)
    for q in Q_GRID:
        f1 = f1_on(calib, quantile_thresh[q], k, warmup)
        if f1 >= best[0]:
            best = (f1, q, quantile_thresh[q])
    return best


def best_global(calib, n_nodes, warmup, k):
    """(calib F1, t, thresh) of the single threshold with the highest calibration F1; candidates
    are quantiles of the max-over-monitored-nodes score of all post-warm-up calibration steps."""
    stat = torch.cat([r["score"][warmup:][:, r["monitored"]].max(dim=1).values for r in calib])
    best = (-1.0, None, None)
    for t in torch.quantile(stat, torch.linspace(0.0, 1.0, 201)).unique().tolist():
        thresh = torch.full((n_nodes,), t)
        f1 = f1_on(calib, thresh, k, warmup)
        if f1 >= best[0]:
            best = (f1, t, thresh)
    return best


def evaluate_split(fold, val_path, args, cli):
    """Test metric rows per rule, and the chosen thresholds, for one fold of one dataset."""
    if int(args.node_alarm_count) != 1 or not args.ad_use_persistence:
        raise ValueError(f"{fold}: local_alarm assumes node_alarm_count=1 with persistence")
    warmup = int(args.warmup_steps)
    with h5py.File(val_path, "r") as f:
        n_val = sum(len(f[ft]) for ft in f.keys())
    calib_idx = calibration_indices(n_val, float(args.ad_calib_fraction), args.seed)
    ref_mean = calib_reference(val_path, args, calib_idx)
    registry, val = load_runs(val_path, args, ref_mean)
    _, test = load_runs(Path(str(val_path).replace("_val.h5", "_test.h5")), args, ref_mean)
    calib = [val[i] for i in calib_idx]
    test = list(test.values())[: cli.max_cases]
    N = len(registry)

    rules = {CURRENT: fit_fold(calib, registry, warmup, BASE_Q)}
    choices = []
    quantile_thresh = {q: node_thresholds(calib, N, warmup, q) for q in Q_GRID}
    for kc in K_GRID:
        k = torch.full((N,), kc, dtype=torch.long)
        f1_q, q, q_t = best_local(calib, N, warmup, k, quantile_thresh)
        f1_g, g, g_t = best_global(calib, N, warmup, k)
        rules[f"q0.99, k={kc}"] = (quantile_thresh[BASE_Q], k)
        rules[f"f1_local, k={kc}"] = (q_t, k)
        rules[f"f1_global, k={kc}"] = (g_t, k)
        choices.append({"k": kc, "calib_f1_q0.99": f1_on(calib, quantile_thresh[BASE_Q], k, warmup),
                        "calib_f1_local": f1_q, "q": q, "calib_f1_global": f1_g, "global_thresh": g})

    rows = {name: [run_metrics(local_alarm(r, t, k, warmup), r, warmup) for r in test]
            for name, (t, k) in rules.items()}
    # The MicroCERL runs were trained with the current rule: it must reproduce their stored alarms.
    if getattr(args, "ad_threshold", None) == "local" and args.ad_node_quantile == BASE_Q:
        for r, m in zip(test, rows[CURRENT]):
            stored = r["stored_pred"][warmup:warmup + len(m["y_pred"])].tolist()
            if stored != m["y_pred"]:
                raise ValueError(f"{fold}/{r['id']}: recomputed alarms differ from stored step_pred")
    return rows, choices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(RUNS))
    p.add_argument("--max_cases", type=int, default=None, help="test runs per fold, for smoke tests")
    cli = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if cli.max_cases else ""

    summary, choices = [], []
    for name in cli.datasets:
        res = {}  # dataset -> rule -> metric rows
        for fold in sorted(d for d in RUNS[name].iterdir() if d.is_dir()):
            args = read_args(fold / "training_log.txt")
            for val_path in sorted(fold.glob("node_loss_map_*_val.h5")):
                ds = val_path.name[len("node_loss_map_"):-len("_val.h5")]
                print(f"[{ds}] {fold.name}", flush=True)
                rows, ch = evaluate_split(fold, val_path, args, cli)
                choices += [{"dataset": ds, "fold": fold.name, **c} for c in ch]
                for rule, r in rows.items():
                    res.setdefault(ds, {}).setdefault(rule, []).extend(r)
        freq_s = freq_to_seconds(args.input_freq)
        for ds, by_rule in res.items():
            for rule, r in by_rule.items():
                summary.append({"dataset": ds, "rule": rule, **summarize(r, freq_s)})

    df, ch = pd.DataFrame(summary), pd.DataFrame(choices)
    df.to_csv(OUT_DIR / f"summary_fixed_k{suffix}.csv", index=False)
    ch.to_csv(OUT_DIR / f"choices_fixed_k{suffix}.csv", index=False)
    print(df.to_string(index=False, float_format="%.3f"))
    print(ch.groupby(["dataset", "k"])[["calib_f1_q0.99", "calib_f1_local", "q", "calib_f1_global"]]
          .median().to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
