"""Offline test of communication-free per-node detection thresholds on saved node_loss_map files.

Every run's detection score is recomputed with the calibration-set reference (score_calibration
calib_set: |error| centered on the mean over the calibration runs' pre-fault steps), for every
method and dataset. Every monitored node then fits, from its own detection scores on the normal steps [warmup, onset)
of the calibration val runs only, a threshold (hot_quantile of its scores) and a persistence k
(longest run of consecutive exceedances + 1, so no normal exceedance fires). It alarms after k
consecutive steps above its threshold; the system alarms when any node alarms. Compared with
the current global threshold (one quantile of the max over nodes, fixed persist_k).

Every method uses one alarm signal (unlatched) for all metrics: step F1/Prec/Rec/MCC on the
per-sample balanced labels, detection = first alarm at/after onset, FA rate = alarmed share
of pre-onset steps, FA runs = share of runs with any pre-onset alarm.

Usage: python scripts/local_threshold.py --root outputs/v2.0 [--hot_quantile 0.99] [--max_cases N]
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.client import RCAClient, balance_sample_labels, compute_classification_stats  # noqa: E402
from model.scoring import (  # noqa: E402
    detect, first_true, fit_local_threshold, mean_scaled_node_score, persistent_hot,
)
from preprocess.misc import calibration_indices  # noqa: E402
from scripts.onset_perturbation import read_args  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

DATASETS = ["RE2-OB", "RE2-TT", "RCABENCH", "MICROCERL-BOOKINFO_MICROCERL-HIPSTER_MICROCERL-SOCKSHOP"]
METHODS = {  # run folders relative to --root
    "SplitRCA": Path("."),
    "SplitRCA (centralized)": Path("centralized"),
    "Last value": Path("forecast_baselines/last_value"),
    "Moving average": Path("forecast_baselines/moving_average"),
    "Drift": Path("forecast_baselines/drift"),
    "EWMA": Path("forecast_baselines/ewma"),
    "AR": Path("forecast_baselines/ar"),
    "Z-score (normal data)": Path("forecast_baselines/zscore"),
    "Z-score, no AD warm-up": Path("forecast_baselines/zscore_no_ad_warmup"),
}


def latest_run(root: Path, dataset: str) -> Path:
    """Latest complete cv3 run (same rule as scripts/forecast_baseline_tables.py)."""
    runs = sorted(
        r for r in (root / dataset / "trace_pagerank").glob("*_cv3_*")
        if (r / "repeats_avg_eval_details.csv").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"No completed cv3 run under {root / dataset}")
    return runs[-1]


def abs_error(g, args, registry, feat_idx, present):
    """[T, N, F] per-feature |forecast error| and [N, F] feature mask (as RCAClient.evaluate)."""
    client = SimpleNamespace(args=args, node_registry=registry, node_feature_indices=feat_idx)
    seq = torch.from_numpy(g["input_data"][:])
    mu_h = torch.from_numpy(g["mu_h"][:])
    node_info = json.loads(g.attrs["node_info"])
    sq, mask = RCAClient._registry_feature_error(client, seq, mu_h, node_info, present, mu_h.shape[0])
    return sq.sqrt(), mask


def present_nodes(g, registry, feat_idx):
    node_info = json.loads(g.attrs["node_info"])
    return torch.tensor([n in node_info and len(feat_idx[n]) > 0 for n in registry])


def calib_reference(path: Path, args, calib_idx):
    """Per (node, feature) mean |error| over the pre-fault steps [0, onset) of the calibration
    runs (RCAClient._fit_calib_reference, score_calibration=calib_set)."""
    with h5py.File(path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        feat_idx = json.loads(f.attrs["node_feature_indices"])
        groups = {int(k): f[ft][k] for ft in f.keys() for k in f[ft].keys()}
        total, count = 0.0, 0.0
        for i in calib_idx:
            g = groups[i]
            err, mask = abs_error(g, args, registry, feat_idx, present_nodes(g, registry, feat_idx))
            onset = int(g.attrs["t_fault"]) - int(args.window_size)
            total = total + (err[:onset] * mask).sum(dim=0)
            count = count + mask.float() * onset
    has_features = torch.tensor([bool(feat_idx[n]) for n in registry])
    missing = [registry[n] for n in range(len(registry)) if has_features[n] and count[n].sum() == 0]
    if missing:
        raise ValueError(f"Nodes never present in the calibration runs: {missing}")
    return total / count.clamp_min(1)


def load_runs(path: Path, args, ref_mean):
    """{sample_idx: run dict} with the detection score (centered on the calibration reference
    ref_mean) and everything the metrics need."""
    out = {}
    with h5py.File(path, "r") as f:
        registry = json.loads(f.attrs["node_registry"])
        feat_idx = json.loads(f.attrs["node_feature_indices"])
        for ft in f.keys():
            for key in f[ft].keys():
                g = f[ft][key]
                node_info = json.loads(g.attrs["node_info"])
                present = present_nodes(g, registry, feat_idx)
                service = torch.tensor([n in node_info and bool(node_info[n][1]) for n in registry])
                err, mask = abs_error(g, args, registry, feat_idx, present)
                out[int(key)] = {
                    "id": f"{ft}/{g.attrs['run']}",
                    "score": mean_scaled_node_score(err, mask, ref_mean),
                    "stored_score": torch.from_numpy(g["ad_score_hist"][:]),
                    "stored_pred": g["step_pred"][:].astype(int),
                    "labels": g["labels"][:].astype(int).tolist(),
                    "onset": int(g.attrs["t_fault"]) - int(args.window_size),
                    "present": present,
                    "service": service,
                    "monitored": present & service if args.ad_service_only else present,
                }
    return registry, out


def global_threshold(calib, warmup, fa_target):
    """Current method (RCAClient._detection_threshold): quantile of the max over monitored nodes."""
    stats = [r["score"][warmup:r["onset"]][:, r["monitored"]].max(dim=1).values for r in calib]
    return float(torch.quantile(torch.cat(stats), 1.0 - fa_target))


def fit_fold(calib, registry, warmup, hot_quantile):
    """Per-node (threshold [N], k [N]); nodes never monitored in calibration get NaN / 0."""
    thresh = torch.full((len(registry),), float("nan"))
    k = torch.zeros(len(registry), dtype=torch.long)
    for n in range(len(registry)):
        normal = [r["score"][warmup:r["onset"], n] for r in calib if r["monitored"][n]]
        if normal:
            t, kn = fit_local_threshold(normal, hot_quantile)
            thresh[n], k[n] = t, kn
    return thresh, k


def local_alarm(r, thresh, k, warmup):
    mon = r["monitored"]
    if torch.isnan(thresh[mon]).any():
        raise ValueError(f"{r['id']}: monitored node without a calibration fit")
    score = r["score"].clone()
    score[:warmup] = -float("inf")  # warm-up steps never count as hot (as in detect())
    node_alarm = persistent_hot(score[:, mon], thresh[mon], k[mon])
    return node_alarm.any(dim=1)


def run_metrics(alarm, r, warmup):
    onset = r["onset"]
    post = first_true(alarm, onset)
    pre = alarm[warmup:onset]
    y_true, y_pred = balance_sample_labels(r["labels"], alarm.long().tolist(), warmup, onset)
    return {
        "y_true": y_true, "y_pred": y_pred, "detected": post is not None,
        "delay": post - onset if post is not None else None,
        "fa_rate": float(pre.float().mean()), "fa_run": bool(pre.any()),
    }


def summarize(rows, freq_s):
    y_true = [v for r in rows for v in r["y_true"]]
    y_pred = [v for r in rows for v in r["y_pred"]]
    _, _, _, _, mcc, prec, rec, f1 = compute_classification_stats(y_true, y_pred)
    delays = [r["delay"] for r in rows if r["delay"] is not None]
    return {
        "F1": f1, "Prec": prec, "Rec": rec, "MCC": mcc,
        "Det": np.mean([r["detected"] for r in rows]),
        "Delay (s)": np.mean(delays) * freq_s if delays else float("nan"),
        "FA rate": np.mean([r["fa_rate"] for r in rows]),
        "FA runs": np.mean([r["fa_run"] for r in rows]),
        "n": len(rows),
    }


def evaluate_method(method, dataset, cli):
    run = latest_run(cli.root / METHODS[method], dataset)
    folds = sorted(p for p in run.iterdir() if p.is_dir())
    if not folds or len(folds) % 3:
        raise ValueError(f"Expected 3 folds per repeat in {run}, found {len(folds)}")
    res = {"global": [], "local": []}
    node_rows = []
    # Every (fold, sub-dataset) pair is one client with its own calibration split and fit.
    units = [(fold, v) for fold in folds for v in sorted(fold.glob("node_loss_map_*_val.h5"))]
    for fold, val_path in units:
        args = read_args(fold / "training_log.txt")
        warmup, fa_target = int(args.warmup_steps), float(args.ad_fa_target)
        with h5py.File(val_path, "r") as f:
            n_val = sum(len(f[ft]) for ft in f.keys())
        calib_idx = calibration_indices(n_val, float(args.ad_calib_fraction), args.seed)
        ref_mean = calib_reference(val_path, args, calib_idx)
        registry, val = load_runs(val_path, args, ref_mean)
        _, test = load_runs(val_path.with_name(val_path.name.replace("_val.h5", "_test.h5")), args, ref_mean)
        calib = [val[i] for i in calib_idx]

        g_thr = global_threshold(calib, warmup, fa_target)
        fitted = torch.stack([r["monitored"] for r in calib]).any(dim=0)
        thresh, k = fit_fold(calib, registry, warmup, cli.hot_quantile)
        for n in torch.nonzero(fitted).flatten().tolist():
            node_rows.append({"method": method, "dataset": dataset, "fold": fold.name, "file": val_path.name,
                              "node": registry[n], "thresh": float(thresh[n]), "k": int(k[n])})

        for r in list(test.values())[: cli.max_cases]:
            kw = dict(service_only=args.ad_service_only, use_persistence=args.ad_use_persistence,
                      use_quorum=args.ad_use_quorum, latch_broadcasts=False)
            trig, _ = detect(r["score"], warmup, g_thr, int(args.persist_k), r["present"],
                             r["service"], int(args.node_alarm_count), **kw)
            # Sanity check: runs trained with calib_set must reproduce their stored score.
            if getattr(args, "score_calibration", None) == "calib_set":
                m = r["monitored"]
                if not torch.allclose(r["score"][:, m], r["stored_score"][:, m], atol=1e-4):
                    raise ValueError(f"{fold}/{r['id']}: recomputed calib_set score differs from stored")
            res["global"].append(run_metrics(trig, r, warmup))
            res["local"].append(run_metrics(local_alarm(r, thresh, k, warmup), r, warmup))

    freq_s = freq_to_seconds(args.input_freq)
    out = []
    ks = [n["k"] for n in node_rows]
    for rule, rows in res.items():
        row = {"method": method, "dataset": dataset, "rule": rule, **summarize(rows, freq_s)}
        if rule == "global":
            row["k"] = str(int(args.persist_k))
        else:
            row["k"] = f"{int(np.median(ks))} [{min(ks)}-{max(ks)}]"
        out.append(row)
    return out, node_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="outputs folder holding the runs, e.g. outputs/v2.0")
    p.add_argument("--hot_quantile", type=float, default=0.99)
    p.add_argument("--tag", default="", help="appended to the output file names")
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--max_cases", type=int, default=None, help="test runs per fold, for smoke tests")
    cli = p.parse_args()
    suffix = f"_q{cli.hot_quantile}{cli.tag}" + ("_smoke" if cli.max_cases else "")
    out_dir = cli.root / "local_threshold"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, nodes = [], []
    for dataset in cli.datasets:
        for method in cli.methods:
            print(f"[{dataset}] {method}", flush=True)
            r, n = evaluate_method(method, dataset, cli)
            rows += r
            nodes += n
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"summary{suffix}.csv", index=False)
    pd.DataFrame(nodes).to_csv(out_dir / f"node_thresholds{suffix}.csv", index=False)
    with open(out_dir / f"summary{suffix}.md", "w") as fh:
        fh.write(f"hot_quantile={cli.hot_quantile}; k column: median [min-max] over nodes\n\n")
        for dataset, part in df.groupby("dataset", sort=False):
            fh.write(f"### {dataset}\n\n{part.drop(columns='dataset').to_markdown(index=False, floatfmt='.3f')}\n\n")
    print(df.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
