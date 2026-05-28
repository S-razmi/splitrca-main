#!/usr/bin/env python3
"""
Golden signal analysis — loss_map re-implementation.

Replays the exact client.py evaluation loop on the saved loss_map arrays
(shape T×N×F) rather than using the pre-aggregated anomaly_scores dict.
For every timestep in the fault window, per-signal node scores are derived
directly from the cumulative reconstruction loss over signal-specific feature
indices, then ranked with the same PageRank used in client.py.

Hyper-parameters match the pr0 runs (pagerank_alpha=0 → no topology mixing,
but the full PageRank code path is executed identically to client.py).
"""

import argparse
import os
import sys
import zipfile
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from prettytable import PrettyTable
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))
from model.client import categorize_features, _CATEGORY_WEIGHTS
from model.graph import pagerank, build_microservice_graph

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SIGNALS = ["latency", "errors", "traffic", "saturation", "all"]
DATASET_NAMES = ["RE2-OB", "RE2-TT", "RE2-SS"]
PR_VALUES = ["0", "0.25", "0.5", "0.75"]


def _pr_dir(dataset: str, pr: str) -> str:
    suffix = "pr0" if pr == "0" else f"pr{pr}"
    return f"outputs/{dataset}_{suffix}"


# Evaluation hyper-parameters — must match the training runs
BASELINE_SAMPLES = 3
THRESHOLD_MULTIPLIER = 1.2
CONSECUTIVE_STEPS = 1
RCA_LOOKBACK = 0  # module-level fallback; main() overrides via --rca_lookback

OUT_DIR = "outputs/golden_signal_analysis"


# ---------------------------------------------------------------------------
# Per-signal node scoring  (mirrors client.py logic)
# ---------------------------------------------------------------------------


def _node_scores_for_signal(
    cum: np.ndarray, cat_indices: dict, signal: str
) -> np.ndarray:
    """Return per-node anomaly score [N] for one golden signal (or 'all').

    cum : [N, F]  cumulative reconstruction loss
    """
    if signal == "all":
        # max over all four signal means — identical to _node_scores_max_signal
        cat_scores = []
        for cat in _CATEGORY_WEIGHTS:
            idx = cat_indices.get(cat, [])
            if idx:
                cat_scores.append(cum[:, idx].mean(axis=1))
        if cat_scores:
            return np.max(np.stack(cat_scores, axis=0), axis=0)
        return cum.mean(axis=1)
    else:
        idx = cat_indices.get(signal, [])
        if idx:
            return cum[:, idx].mean(axis=1)
        return np.zeros(cum.shape[0])


# ---------------------------------------------------------------------------
# Single-sample evaluation
# ---------------------------------------------------------------------------


def _evaluate_sample(
    loss_map: np.ndarray,  # [T, N, F]
    labels: list,  # length T  (0=normal, 1=fault)
    root_cause: str,
    node_names: list,  # stable node registry, length N
    cat_indices: dict,  # output of categorize_features
    dataset_name: str,
    pagerank_alpha: float = 0.0,
    rca_lookback: int = 0,
) -> dict:
    """Replay the client.py detection+RCA loop and return per-signal AC@k.

    Returns {signal: {"ac1": float, "ac3": float, "ac5": float}} or None if
    no fault steps with a confirmed alarm exist in this sample.
    """
    T, N, F = loss_map.shape

    # Build the topology adjacency matrix once for this dataset
    try:
        A, _ = build_microservice_graph(dataset_name, node_names)
    except Exception:
        A = np.zeros((N, N))

    # Replicate client.py online detection state
    baseline_loss_vals = []  # scalar per baseline step (95-th pct of per-node mean)
    threshold = None

    running_cum = None  # [N, F]  cumulative scores after first alarm
    pre_alarm_buf = []  # list of (step_idx, loss_np [N,F]) before first alarm
    rca_started = False

    consecutive_alarms = 0
    has_alarmed = False

    # Hit counters per signal for this sample
    hits = {sig: {"h1": 0, "h3": 0, "h5": 0} for sig in SIGNALS}
    fault_alarm_steps = 0  # steps counted for AC@k denominator
    # Top-5 ranking from the last counted fault-alarm step (updated each such step)
    last_top5 = {sig: [] for sig in SIGNALS}

    for t in range(T):
        loss_np = loss_map[t]  # [N, F]
        per_node_mean = loss_np.mean(axis=1)  # [N]
        system_score = np.quantile(per_node_mean, 0.95)

        # ── baseline ──────────────────────────────────────────────────────
        if t < BASELINE_SAMPLES:
            baseline_loss_vals.append(system_score)
            continue

        if t == BASELINE_SAMPLES:
            threshold = np.max(baseline_loss_vals)

        # ── anomaly detection ─────────────────────────────────────────────
        is_alarm_raw = system_score > threshold * THRESHOLD_MULTIPLIER

        if not has_alarmed:
            if is_alarm_raw:
                consecutive_alarms += 1
            else:
                consecutive_alarms = 0
            is_alarm_confirmed = consecutive_alarms >= CONSECUTIVE_STEPS
            if is_alarm_confirmed:
                has_alarmed = True
        else:
            is_alarm_confirmed = True

        # ── cumulative RCA accumulation ───────────────────────────────────
        if not rca_started:
            pre_alarm_buf.append((t, loss_np))
            if is_alarm_confirmed:
                rca_started = True
                running_cum = np.zeros((N, F))
                start_buf = max(0, len(pre_alarm_buf) - 1 - rca_lookback)
                for _, past in pre_alarm_buf[start_buf:]:
                    running_cum += past
        else:
            running_cum += loss_np

        _cum = running_cum if running_cum is not None else loss_np

        # ── AC@k only on confirmed-alarm fault steps ───────────────────────
        if labels[t] != 1 or not is_alarm_confirmed:
            continue

        if root_cause not in node_names:
            continue

        true_idx = node_names.index(root_cause)
        fault_alarm_steps += 1

        for sig in SIGNALS:
            node_scores = _node_scores_for_signal(_cum, cat_indices, sig)

            # PageRank — same code path as client.py
            total = node_scores.sum()
            if total > 0:
                try:
                    ranking = pagerank(
                        W=A, anomaly_scores=node_scores, alpha=pagerank_alpha
                    )
                    rc_indices = np.argsort(ranking)[::-1]
                    score_arr = ranking
                except Exception:
                    rc_indices = np.argsort(node_scores)[::-1]
                    score_arr = node_scores
            else:
                rc_indices = np.argsort(node_scores)[::-1]
                score_arr = node_scores

            if true_idx in rc_indices[:1]:
                hits[sig]["h1"] += 1
            if true_idx in rc_indices[:3]:
                hits[sig]["h3"] += 1
            if true_idx in rc_indices[:5]:
                hits[sig]["h5"] += 1

            # Softmax over all node scores → probability for each node
            shifted = score_arr - score_arr.max()   # numerical stability
            exp_s = np.exp(shifted)
            softmax = exp_s / exp_s.sum()

            # Keep the top-5 ranking from this step (overwritten each step → final state)
            last_top5[sig] = [
                (node_names[i], float(score_arr[i]), float(softmax[i]))
                for i in rc_indices[:5]
                if i < len(node_names)
            ]

    if fault_alarm_steps == 0:
        return None

    result = {}
    for sig in SIGNALS:
        ac1 = hits[sig]["h1"] / fault_alarm_steps
        ac3 = hits[sig]["h3"] / fault_alarm_steps
        ac5 = hits[sig]["h5"] / fault_alarm_steps
        result[sig] = {
            "ac1": ac1,
            "ac3": ac3,
            "ac5": ac5,
            "top5": last_top5[sig],   # [(node_name, score), ...] from final step
        }
    return result


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_test_items(dataset_name: str, pr0_dir: str, split: str = "val") -> list:
    items = []
    ds_dir = Path(pr0_dir) / dataset_name
    if not ds_dir.exists():
        print(f"  Warning: {ds_dir} not found, skipping.")
        return items

    for repeats_dir in sorted(ds_dir.iterdir()):
        if not repeats_dir.is_dir():
            continue
        for seed_dir in sorted(repeats_dir.iterdir()):
            if not seed_dir.is_dir():
                continue
            zip_path = seed_dir / f"node_loss_map_{dataset_name}_{split}.zip"
            if not zip_path.exists():
                continue
            try:
                with zipfile.ZipFile(zip_path) as z:
                    with z.open(f"node_loss_map_{dataset_name}_{split}.pkl") as f:
                        data = pickle.load(f)
                for fault_type, sample_list in data.items():
                    for item in sample_list:
                        items.append(item)
                print(f"    Loaded {zip_path.relative_to('.')}")
            except Exception as exc:
                print(f"  Error loading {zip_path}: {exc}")
    return items


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def compute_signal_metrics(
    items: list, dataset_name: str, pagerank_alpha: float = 0.0,
    rca_lookback: int = 0,
) -> tuple:
    """Return (metrics_dict, top5_rows).

    metrics_dict : {signal: {fault_type: {ac1, ac3, ac5, avg5, count}}}
    top5_rows    : list of dicts — one row per (sample × signal × rank)
                   with columns Dataset, Fault Type, Run, Root Cause, Signal,
                   Rank, Predicted RC, Score, Correct
    """
    accum    = {sig: {} for sig in SIGNALS}
    top5_rows = []

    for item in items:
        loss_map      = item.get("loss_map")
        labels        = item.get("labels")
        root_cause    = item.get("root_cause")
        fault_type    = item.get("fault_type")
        node_names    = item.get("node_names")
        feature_names = item.get("feature_names")
        run           = item.get("run", "?")

        if (
            loss_map is None
            or labels is None
            or not root_cause
            or not fault_type
            or not node_names
            or not feature_names
        ):
            continue
        if fault_type == "Normal":
            continue

        if hasattr(loss_map, "numpy"):
            loss_map = loss_map.numpy()
        loss_map = np.array(loss_map, dtype=np.float32)

        labels = [int(l) for l in labels]
        T = loss_map.shape[0]
        if len(labels) != T:
            labels = labels[:T]

        cat_indices = categorize_features(feature_names)

        sample_result = _evaluate_sample(
            loss_map, labels, root_cause, node_names,
            cat_indices, dataset_name, pagerank_alpha,
            rca_lookback=rca_lookback,
        )
        if sample_result is None:
            continue

        for sig in SIGNALS:
            r = sample_result[sig]
            ft_dict = accum[sig].setdefault(
                fault_type, {"ac1": [], "ac3": [], "ac5": []}
            )
            ft_dict["ac1"].append(r["ac1"])
            ft_dict["ac3"].append(r["ac3"])
            ft_dict["ac5"].append(r["ac5"])

            for rank, (pred_node, score, prob) in enumerate(r["top5"], start=1):
                top5_rows.append({
                    "Dataset":      dataset_name,
                    "Fault Type":   fault_type,
                    "Run":          run,
                    "Root Cause":   root_cause,
                    "Signal":       sig,
                    "Rank":         rank,
                    "Predicted RC": pred_node,
                    "Score":        round(score, 6),
                    "Softmax Prob": round(prob, 6),
                    "Correct":      int(pred_node == root_cause),
                })

    # Aggregate AC@k
    aggregated = {}
    for sig in SIGNALS:
        aggregated[sig] = {}
        for ft, vals in accum[sig].items():
            ac1  = float(np.mean(vals["ac1"]))
            ac3  = float(np.mean(vals["ac3"]))
            ac5  = float(np.mean(vals["ac5"]))
            avg5 = float(np.mean([ac1, ac3, ac5]))
            aggregated[sig][ft] = {
                "ac1": ac1, "ac3": ac3, "ac5": ac5,
                "avg5": avg5, "count": len(vals["ac1"]),
            }
    return aggregated, top5_rows


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def _overall_table(sig_metrics: dict, fault_types: list) -> PrettyTable:
    t = PrettyTable()
    t.field_names = ["Signal", "AC@1", "AC@3", "AC@5", "Avg@5"]
    for sig in SIGNALS:
        rows = [sig_metrics.get(sig, {}).get(ft) for ft in fault_types]
        rows = [r for r in rows if r]
        if not rows:
            t.add_row([sig, "-", "-", "-", "-"])
            continue
        ac1 = float(np.mean([r["ac1"] for r in rows]))
        ac3 = float(np.mean([r["ac3"] for r in rows]))
        ac5 = float(np.mean([r["ac5"] for r in rows]))
        avg5 = float(np.mean([ac1, ac3, ac5]))
        t.add_row([sig, f"{ac1:.3f}", f"{ac3:.3f}", f"{ac5:.3f}", f"{avg5:.3f}"])
    return t


def generate_report(
    all_metrics: dict, out_dir: str, pagerank_alpha: float = 0.0,
    all_top5_rows: list = None, rca_lookback: int = 0,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "golden_signal_report.txt")
    csv_rows = []

    with open(report_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("Golden Signal Analysis Report  (loss_map re-implementation)\n")
        f.write(f"Generated         : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"baseline_samples  : {BASELINE_SAMPLES}\n")
        f.write(f"threshold_mult    : {THRESHOLD_MULTIPLIER}\n")
        f.write(f"pagerank_alpha    : {pagerank_alpha}\n")
        f.write(f"rca_lookback      : {rca_lookback}\n")
        f.write("Signals           : latency, errors, traffic, saturation, all\n")
        f.write("=" * 70 + "\n")

        for dataset, sig_metrics in sorted(all_metrics.items()):
            f.write(f"\n{'='*70}\n  Dataset: {dataset}\n{'='*70}\n\n")
            all_fts = sorted({ft for sm in sig_metrics.values() for ft in sm})

            for ft in all_fts:
                f.write(f"  Fault type: {ft}\n")
                t = PrettyTable()
                t.field_names = ["Signal", "Samples", "AC@1", "AC@3", "AC@5", "Avg@5"]
                for sig in SIGNALS:
                    entry = sig_metrics.get(sig, {}).get(ft)
                    if entry is None:
                        t.add_row([sig, "-", "-", "-", "-", "-"])
                    else:
                        t.add_row(
                            [
                                sig,
                                entry["count"],
                                f"{entry['ac1']:.3f}",
                                f"{entry['ac3']:.3f}",
                                f"{entry['ac5']:.3f}",
                                f"{entry['avg5']:.3f}",
                            ]
                        )
                        csv_rows.append(
                            {
                                "PR": pagerank_alpha,
                                "Dataset": dataset,
                                "Fault Type": ft,
                                "Signal": sig,
                                "Samples": entry["count"],
                                "AC@1": round(entry["ac1"], 4),
                                "AC@3": round(entry["ac3"], 4),
                                "AC@5": round(entry["ac5"], 4),
                                "Avg@5": round(entry["avg5"], 4),
                            }
                        )
                f.write(str(t) + "\n\n")

            f.write("  Overall (macro-averaged across fault types)\n")
            f.write(str(_overall_table(sig_metrics, all_fts)) + "\n\n")

        # Cross-dataset overall
        if len(all_metrics) > 1:
            f.write(f"\n{'='*70}\n  OVERALL (all datasets, macro-avg)\n{'='*70}\n\n")
            merged = {sig: {} for sig in SIGNALS}
            for ds, sig_metrics in all_metrics.items():
                for sig in SIGNALS:
                    for ft, entry in sig_metrics.get(sig, {}).items():
                        merged[sig].setdefault(ft, []).append(entry)
            merged_avg = {}
            for sig in SIGNALS:
                merged_avg[sig] = {}
                for ft, entries in merged[sig].items():
                    merged_avg[sig][ft] = {
                        k: float(np.mean([e[k] for e in entries]))
                        for k in ("ac1", "ac3", "ac5", "avg5")
                    }
            all_fts = sorted({ft for sm in merged_avg.values() for ft in sm})
            f.write(str(_overall_table(merged_avg, all_fts)) + "\n")

    csv_path = os.path.join(out_dir, "golden_signal_results.csv")
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"  Report → {report_path}")
    print(f"  CSV    → {csv_path}")

    if all_top5_rows:
        top5_path = os.path.join(out_dir, "golden_signal_top5.csv")
        pd.DataFrame(all_top5_rows).to_csv(top5_path, index=False)
        print(f"  Top-5  → {top5_path}")

    return report_path


# ---------------------------------------------------------------------------
# Merged report (all PR values side by side)
# ---------------------------------------------------------------------------


def generate_merged_report(df: pd.DataFrame, out_dir: str):
    pr_labels = [str(p) for p in sorted(df["PR"].unique(), key=float)]
    datasets = sorted(df["Dataset"].unique())
    report_path = os.path.join(out_dir, "golden_signal_merged_report.txt")

    with open(report_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("Golden Signal Analysis — Merged Report (all PageRank values)\n")
        f.write(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"PR values : {', '.join(pr_labels)}\n")
        f.write("Metric    : Avg@5 = mean(AC@1, AC@3, AC@5)\n")
        f.write("=" * 70 + "\n")

        for dataset in datasets:
            f.write(f"\n{'='*70}\n  Dataset: {dataset}\n{'='*70}\n")
            ds = df[df["Dataset"] == dataset]
            fault_types = sorted(ds["Fault Type"].unique())

            for ft in fault_types:
                f.write(f"\n  Fault type: {ft}\n")
                sub = ds[ds["Fault Type"] == ft]
                t = PrettyTable()
                t.field_names = ["Signal"] + [
                    f"PR={p}  AC@1/AC@3/AC@5/Avg@5" for p in pr_labels
                ]
                for sig in SIGNALS:
                    row = [sig]
                    for p in pr_labels:
                        cell = sub[
                            (sub["Signal"] == sig) & (sub["PR"].astype(str) == p)
                        ]
                        if cell.empty:
                            row.append("-")
                        else:
                            r = cell.iloc[0]
                            row.append(
                                f"{r['AC@1']:.3f}/{r['AC@3']:.3f}"
                                f"/{r['AC@5']:.3f}/{r['Avg@5']:.3f}"
                            )
                    t.add_row(row)
                f.write(str(t) + "\n")

            f.write(f"\n  Overall (macro-avg across fault types)\n")
            t_ov = PrettyTable()
            t_ov.field_names = ["Signal"] + [f"PR={p} Avg@5" for p in pr_labels]
            for sig in SIGNALS:
                row = [sig]
                for p in pr_labels:
                    vals = ds[(ds["Signal"] == sig) & (ds["PR"].astype(str) == p)][
                        "Avg@5"
                    ]
                    row.append(f"{vals.mean():.3f}" if not vals.empty else "-")
                t_ov.add_row(row)
            f.write(str(t_ov) + "\n")

        f.write(f"\n{'='*70}\n  OVERALL (all datasets, macro-avg)\n{'='*70}\n\n")
        t_all = PrettyTable()
        t_all.field_names = ["Signal"] + [f"PR={p} Avg@5" for p in pr_labels]
        for sig in SIGNALS:
            row = [sig]
            for p in pr_labels:
                vals = df[(df["Signal"] == sig) & (df["PR"].astype(str) == p)]["Avg@5"]
                row.append(f"{vals.mean():.3f}" if not vals.empty else "-")
            t_all.add_row(row)
        f.write(str(t_all) + "\n")

    print(f"  Merged report → {report_path}")
    return report_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Golden Signal Analysis")
    parser.add_argument(
        "--rca_lookback",
        type=int,
        default=0,
        help="Number of steps before the first detected anomaly to include in "
             "RCA loss accumulation (0 = start exactly at detection).",
    )
    args = parser.parse_args()

    SPLIT = "val"
    alpha = 0.0
    all_metrics  = {}
    all_top5     = []

    for dataset in DATASET_NAMES:
        pr_dir = _pr_dir(dataset, "0")
        print(f"\n{'='*60}")
        print(f"  Dataset: {dataset}  ({SPLIT} split, from {pr_dir})")
        print(f"{'='*60}")

        items = load_test_items(dataset, pr_dir, split=SPLIT)
        if not items:
            print("  No items found, skipping.")
            continue

        print(f"  Loaded {len(items)} samples — replaying evaluation loop…")
        sig_metrics, top5_rows = compute_signal_metrics(
            items, dataset, alpha, rca_lookback=args.rca_lookback,
        )
        all_metrics[dataset] = sig_metrics
        all_top5.extend(top5_rows)

    if not all_metrics:
        print("No data found.")
        return

    out_dir = os.path.join(OUT_DIR, "val_pr0")
    report_path = generate_report(
        all_metrics, out_dir,
        pagerank_alpha=alpha,
        all_top5_rows=all_top5,
        rca_lookback=args.rca_lookback,
    )
    print()
    with open(report_path) as f:
        print(f.read())


if __name__ == "__main__":
    main()
