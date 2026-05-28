"""
Aggregate repeat results from slurm_baselines_repeats.sh runs.

Expected directory layout (written by run_baselines.py):
    outputs/baselines_repeats/{method}/{dataset}/seed{seed}/detailed.csv

Outputs per (method, dataset):
    outputs/baselines_repeats/{method}/{dataset}/aggregate_report.txt
    outputs/baselines_repeats/{method}/{dataset}/aggregate_detailed.csv

Master summary across all combinations:
    outputs/baselines_repeats/master_report.txt
    outputs/baselines_repeats/master_summary.csv
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from prettytable import PrettyTable


def _acc_at_k(ranks, gt, k):
    return int(gt in ranks[:k])


def _load_repeat_dfs(method_dataset_dir: Path) -> list[pd.DataFrame]:
    """Load all detailed.csv files from seed* subdirs of method_dataset_dir."""
    dfs = []
    for seed_dir in sorted(method_dataset_dir.glob("seed*")):
        csv = seed_dir / "detailed.csv"
        if csv.exists():
            df = pd.read_csv(csv)
            df["_seed_dir"] = seed_dir.name
            dfs.append(df)
    return dfs


def _rca_summary_table(sub: pd.DataFrame, model: str, n_seeds: int) -> str:
    """Return a PrettyTable string with overall + per-fault-type RCA metrics."""
    lines = []

    # Overall row
    fault_kind = sub["Fault Type"].str.rsplit("_", n=1).str[-1]
    macro_avg5 = float(np.mean([
        sub[fault_kind == ft]["Avg@5"].mean()
        for ft in fault_kind.unique()
    ]))
    t = PrettyTable()
    t.field_names = ["Model", "Seeds", "Samples", "AC@1", "AC@3", "AC@5",
                     "Avg@5 (micro)", "Avg@5 (macro)"]
    t.add_row([
        model.upper(), n_seeds, len(sub),
        f"{sub['AC@1'].mean():.4f}",
        f"{sub['AC@3'].mean():.4f}",
        f"{sub['AC@5'].mean():.4f}",
        f"{sub['Avg@5'].mean():.4f}",
        f"{macro_avg5:.4f}",
    ])
    lines.append("[Overall RCA Results]\n" + str(t))

    # Per-fault-type breakdown
    ft_table = PrettyTable()
    ft_table.field_names = ["Fault Type", "Samples", "AC@1", "AC@3", "AC@5", "Avg@5"]
    for ftype in sorted(fault_kind.unique()):
        fs = sub[fault_kind == ftype]
        ft_table.add_row([
            ftype, len(fs),
            f"{fs['AC@1'].mean():.4f}",
            f"{fs['AC@3'].mean():.4f}",
            f"{fs['AC@5'].mean():.4f}",
            f"{fs['Avg@5'].mean():.4f}",
        ])
    lines.append("\n[Per-Fault-Type RCA Results]\n" + str(ft_table))

    return "\n".join(lines)


def _ad_summary_table(sub: pd.DataFrame) -> str | None:
    """Return anomaly-detection metrics table string, or None if not present."""
    ad_cols = [c for c in ["ad_detected", "ad_delay_s", "ad_delay_ts",
                            "ad_precision", "ad_recall", "ad_f1"]
               if c in sub.columns]
    if not ad_cols:
        return None

    t = PrettyTable()
    t.field_names = [
        "Fault Type", "Samples", "Detection Rate",
        "Mean |Delay| (s)", "Median |Delay| (s)",
        "Mean |Delay| (ts)", "Median |Delay| (ts)",
        "Precision", "Recall", "F1",
    ]

    def _row(label, sdf):
        n = len(sdf)
        det_rate = sdf["ad_detected"].mean() if "ad_detected" in sdf.columns else float("nan")
        delays = sdf["ad_delay_s"].dropna() if "ad_delay_s" in sdf.columns else pd.Series(dtype=float)
        delays_ts = sdf["ad_delay_ts"].dropna() if "ad_delay_ts" in sdf.columns else pd.Series(dtype=float)
        mean_d   = f"{delays.mean():.1f}" if len(delays) > 0 else "N/A"
        med_d    = f"{delays.median():.1f}" if len(delays) > 0 else "N/A"
        mean_dts = f"{delays_ts.mean():.1f}" if len(delays_ts) > 0 else "N/A"
        med_dts  = f"{delays_ts.median():.1f}" if len(delays_ts) > 0 else "N/A"
        prec = f"{sdf['ad_precision'].mean():.4f}" if "ad_precision" in sdf.columns else "N/A"
        rec  = f"{sdf['ad_recall'].mean():.4f}"    if "ad_recall"    in sdf.columns else "N/A"
        f1   = f"{sdf['ad_f1'].mean():.4f}"        if "ad_f1"        in sdf.columns else "N/A"
        t.add_row([label, n, f"{det_rate:.4f}", mean_d, med_d, mean_dts, med_dts, prec, rec, f1])

    _row("Overall", sub)

    # Per-fault-type AD rows
    fault_kind = sub["Fault Type"].str.rsplit("_", n=1).str[-1]
    for ftype in sorted(fault_kind.unique()):
        _row(ftype, sub[fault_kind == ftype])

    return "[Anomaly Detection Results]\n" + str(t)


def aggregate_one(method: str, dataset: str, method_dataset_dir: Path) -> dict | None:
    """Aggregate all seed runs for one (method, dataset) pair. Returns summary dict."""
    dfs = _load_repeat_dfs(method_dataset_dir)
    if not dfs:
        print(f"  [SKIP] {method}/{dataset} — no detailed.csv found in seed* dirs", flush=True)
        return None

    n_seeds = len(dfs)
    seed_names = [df["_seed_dir"].iloc[0] for df in dfs]
    combined = pd.concat(dfs, ignore_index=True)

    # Drop the helper column before saving
    combined_clean = combined.drop(columns=["_seed_dir"])

    # Averaged per (Fault Type, Run, Root Cause) across seeds
    group_keys = ["Dataset", "Fault Type", "Run", "Root Cause"]
    numeric_cols = ["AC@1", "AC@3", "AC@5", "Avg@5"]
    ad_cols = [c for c in ["ad_precision", "ad_recall", "ad_f1", "ad_detected",
                             "ad_delay_s", "ad_delay_ts"]
               if c in combined.columns]
    avg_cols = numeric_cols + ad_cols
    avg_detailed = combined_clean.groupby(group_keys)[avg_cols].mean().reset_index()
    avg_csv = method_dataset_dir / "aggregate_detailed.csv"
    avg_detailed.to_csv(avg_csv, index=False)

    # Human-readable report
    report_path = method_dataset_dir / "aggregate_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"Baseline Repeat Aggregate Report\n")
        f.write(f"Method   : {method.upper()}\n")
        f.write(f"Dataset  : {dataset}\n")
        f.write(f"Seeds    : {', '.join(seed_names)} ({n_seeds} repeats)\n")
        f.write(f"Split    : test\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")

        f.write(_rca_summary_table(combined_clean, method, n_seeds) + "\n\n")

        ad_section = _ad_summary_table(combined_clean)
        if ad_section:
            f.write(ad_section + "\n\n")

    print(f"  [{method.upper():20s} / {dataset:10s}]  "
          f"{n_seeds} seeds  →  {report_path}", flush=True)

    return {
        "method": method,
        "dataset": dataset,
        "n_seeds": n_seeds,
        "n_samples": len(combined_clean),
        "AC@1": combined_clean["AC@1"].mean(),
        "AC@3": combined_clean["AC@3"].mean(),
        "AC@5": combined_clean["AC@5"].mean(),
        "Avg@5": combined_clean["Avg@5"].mean(),
        **({col: combined_clean[col].mean() for col in ad_cols} if ad_cols else {}),
    }


def write_master_report(summary_rows: list[dict], out_dir: Path) -> None:
    """Write master_report.txt and master_summary.csv from list of per-combo dicts."""
    if not summary_rows:
        print("No results to aggregate into master report.", flush=True)
        return

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_dir / "master_summary.csv", index=False)

    with open(out_dir / "master_report.txt", "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("MASTER BASELINE AGGREGATE REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")

        for dataset in sorted(df["dataset"].unique()):
            sub = df[df["dataset"] == dataset].sort_values("method")
            f.write(f"{'─'*70}\n")
            f.write(f"Dataset: {dataset.upper()}\n")
            f.write(f"{'─'*70}\n")

            t = PrettyTable()
            t.field_names = ["Method", "Seeds", "Samples",
                              "AC@1", "AC@3", "AC@5", "Avg@5"]
            for _, row in sub.iterrows():
                t.add_row([
                    row["method"].upper(),
                    int(row["n_seeds"]),
                    int(row["n_samples"]),
                    f"{row['AC@1']:.4f}",
                    f"{row['AC@3']:.4f}",
                    f"{row['AC@5']:.4f}",
                    f"{row['Avg@5']:.4f}",
                ])
            f.write(str(t) + "\n")

            # AD block if present
            ad_cols = [c for c in ["ad_detected", "ad_precision", "ad_recall", "ad_f1"]
                       if c in sub.columns and sub[c].notna().any()]
            if ad_cols:
                at = PrettyTable()
                at.field_names = ["Method"] + [c.replace("ad_", "AD ").replace("_", " ").title()
                                                for c in ad_cols]
                for _, row in sub.iterrows():
                    at.add_row([row["method"].upper()] + [f"{row[c]:.4f}" for c in ad_cols])
                f.write("\n[Anomaly Detection Summary]\n" + str(at) + "\n")

            f.write("\n")

        f.write("=" * 70 + "\n")

    print(f"\nMaster report → {out_dir / 'master_report.txt'}", flush=True)
    print(f"Master CSV    → {out_dir / 'master_summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate slurm_baselines_repeats results across seeds."
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default="outputs/baselines_repeats",
        help="Root directory written by slurm_baselines_repeats.sh (default: outputs/baselines_repeats)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        help="Restrict aggregation to a single method (default: all)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Restrict aggregation to a single dataset (default: all)",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    if not base_dir.exists():
        print(f"ERROR: base directory not found: {base_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Scanning {base_dir} …", flush=True)

    summary_rows = []
    for method_dir in sorted(base_dir.iterdir()):
        if not method_dir.is_dir():
            continue
        method = method_dir.name
        if args.method and method != args.method:
            continue

        for ds_dir in sorted(method_dir.iterdir()):
            if not ds_dir.is_dir():
                continue
            dataset = ds_dir.name
            if args.dataset and dataset != args.dataset:
                continue

            row = aggregate_one(method, dataset, ds_dir)
            if row:
                summary_rows.append(row)

    write_master_report(summary_rows, base_dir)


if __name__ == "__main__":
    main()
