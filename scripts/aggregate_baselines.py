"""
Aggregate repeat results from slurm_baselines_repeats.sh runs.

Reads per-run JSON files from:
    outputs/baselines_repeats/{method}/{dataset}/seed{seed}/results/{fault_type}_{run}.json

Outputs per method:
    outputs/baselines_repeats/{method}/aggregate_report.txt

Master summary across all methods:
    outputs/baselines_repeats/master_report.txt
    outputs/baselines_repeats/master_summary.csv
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from prettytable import PrettyTable

_TABLE_FIELDS = [
    "Fault Type",
    "Samples",
    "TP",
    "FN",
    "FP",
    "TN",
    "Avg Delay",
    "Recon Loss",
    "AC@1",
    "AC@3",
    "AC@5",
    "Avg@5",
    "RCA Entropy",
]

_SKIP_DIRS = {"run"}
BASELINE_LOGIC_VERSION = 2


def _load_results(dataset_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """
    Load all per-run JSON files from seed*/results/ under dataset_dir.
    Returns (DataFrame, sorted seed names).
    Each row = one run from one seed.
    """
    rows = []
    seed_names = set()
    stale_count = 0
    unreadable_count = 0
    for seed_dir in sorted(dataset_dir.glob("seed*")):
        results_dir = seed_dir / "results"
        if not results_dir.is_dir():
            continue
        for json_file in sorted(results_dir.glob("*.json")):
            if json_file.stem.endswith("_failed"):
                continue
            try:
                with open(json_file) as f:
                    data = json.load(f)
                if (
                    not isinstance(data, dict)
                    or "fault_type" not in data
                    or "baseline_logic_version" not in data
                    or data["baseline_logic_version"] != BASELINE_LOGIC_VERSION
                ):
                    stale_count += 1
                    continue
                data["_seed"] = seed_dir.name
                rows.append(data)
                seed_names.add(seed_dir.name)
            except Exception as exc:
                unreadable_count += 1
                print(f"  [WARNING] Cannot read {json_file}: {exc}", flush=True)
    if stale_count:
        print(
            f"  [WARNING] Ignored {stale_count} result(s) from an older baseline "
            f"logic version under {dataset_dir}",
            flush=True,
        )
    if unreadable_count:
        print(
            f"  [WARNING] Ignored {unreadable_count} unreadable result(s) under "
            f"{dataset_dir}",
            flush=True,
        )
    if not rows:
        return pd.DataFrame(), []
    df = pd.DataFrame(rows)
    # Normalise column names to match the rest of the script
    rename = {"ac1": "AC@1", "ac3": "AC@3", "ac5": "AC@5", "avg5": "Avg@5"}
    df.rename(columns=rename, inplace=True)
    return df, sorted(seed_names)


def _fault_kind(fault_type: str) -> str:
    """'checkoutservice_delay' → 'delay'  (last segment after final underscore)."""
    return fault_type.rsplit("_", maxsplit=1)[-1]


def _build_table(rows: list[list]) -> str:
    t = PrettyTable()
    t.field_names = _TABLE_FIELDS
    for r in rows:
        t.add_row(r)
    return str(t)


def _fmt_ms(mean: float, std: float) -> str:
    """Format mean ± std, omitting std when it is zero or NaN."""
    if pd.isna(std) or std < 1e-9:
        return f"{mean:.2f}"
    return f"{mean:.2f}±{std:.2f}"


def _row_for_kind(kind: str, sub: pd.DataFrame, n_seeds: int) -> list:
    """One table row for a single fault kind."""
    # Average per (fault_type, run) first — equal weight per experiment.
    _metrics = ["AC@1", "AC@3", "AC@5", "Avg@5", "ad_delay_ts"]
    per_run = sub.groupby(["fault_type", "run"])[_metrics].mean()
    # Std across seeds for each run, then averaged across runs.
    per_run_std = sub.groupby(["fault_type", "run"])[_metrics].std(ddof=1).mean()

    samples = len(per_run)  # unique (fault_type, run) pairs
    delay_vals = per_run["ad_delay_ts"].dropna()
    delay_str = (
        _fmt_ms(delay_vals.mean(), per_run_std.get("ad_delay_ts", float("nan")))
        if len(delay_vals) > 0
        else "N/A"
    )

    m = per_run.mean()
    s = per_run_std
    return [
        kind,
        f"{samples}",
        "N/A",
        "N/A",
        "N/A",
        "N/A",
        delay_str,
        "N/A",
        _fmt_ms(m["AC@1"], s.get("AC@1", float("nan"))),
        _fmt_ms(m["AC@3"], s.get("AC@3", float("nan"))),
        _fmt_ms(m["AC@5"], s.get("AC@5", float("nan"))),
        _fmt_ms(m["Avg@5"], s.get("Avg@5", float("nan"))),
        "N/A",
    ]


def _overall_row(combined: pd.DataFrame) -> list:
    """Single 'all' row — samples-weighted mean ± std across fault kinds."""
    combined = combined.copy()
    combined["_kind"] = combined["fault_type"].apply(_fault_kind)
    _metrics = ["AC@1", "AC@3", "AC@5", "Avg@5", "ad_delay_ts"]

    kind_stats = []
    for kind, sub in combined.groupby("_kind"):
        per_run = sub.groupby(["fault_type", "run"])[_metrics].mean()
        per_run_std = sub.groupby(["fault_type", "run"])[_metrics].std(ddof=1).mean()
        samples = len(per_run)
        delay_vals = per_run["ad_delay_ts"].dropna()
        kind_stats.append(
            {
                "samples": samples,
                "ac1": float(per_run["AC@1"].mean()),
                "ac3": float(per_run["AC@3"].mean()),
                "ac5": float(per_run["AC@5"].mean()),
                "avg5": float(per_run["Avg@5"].mean()),
                "delay": (
                    float(delay_vals.mean()) if len(delay_vals) > 0 else float("nan")
                ),
                "ac1_s": float(per_run_std.get("AC@1", float("nan"))),
                "ac3_s": float(per_run_std.get("AC@3", float("nan"))),
                "ac5_s": float(per_run_std.get("AC@5", float("nan"))),
                "avg5_s": float(per_run_std.get("Avg@5", float("nan"))),
                "delay_s": float(per_run_std.get("ad_delay_ts", float("nan"))),
            }
        )

    total = sum(g["samples"] for g in kind_stats)
    if total == 0:
        return [
            "all",
            "0",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
        ]

    def wavg(key):
        return sum(g[key] * g["samples"] for g in kind_stats) / total

    # Pooled std: sqrt of weighted average of variances
    def wpstd(mkey, skey):
        vals = [
            (g[skey] ** 2) * g["samples"] for g in kind_stats if not np.isnan(g[skey])
        ]
        tots = sum(g["samples"] for g in kind_stats if not np.isnan(g[skey]))
        if not vals or tots == 0:
            return float("nan")
        return float(np.sqrt(sum(vals) / tots))

    valid = [g for g in kind_stats if not np.isnan(g["delay"])]
    if valid:
        d_tot = sum(g["samples"] for g in valid)
        d_mean = sum(g["delay"] * g["samples"] for g in valid) / d_tot
        d_std = wpstd("delay", "delay_s")
        delay_str = _fmt_ms(d_mean, d_std)
    else:
        delay_str = "N/A"

    return [
        "all",
        f"{int(total)}",
        "N/A",
        "N/A",
        "N/A",
        "N/A",
        delay_str,
        "N/A",
        _fmt_ms(wavg("ac1"), wpstd("ac1", "ac1_s")),
        _fmt_ms(wavg("ac3"), wpstd("ac3", "ac3_s")),
        _fmt_ms(wavg("ac5"), wpstd("ac5", "ac5_s")),
        _fmt_ms(wavg("avg5"), wpstd("avg5", "avg5_s")),
        "N/A",
    ]


def _write_sections(f, dataset_dfs: dict[str, pd.DataFrame]) -> None:
    """Write [Overall] + per-dataset sections to an open file handle."""
    combined_all = pd.concat(list(dataset_dfs.values()), ignore_index=True)

    f.write("[Overall]\n")
    f.write(_build_table([_overall_row(combined_all)]) + "\n\n")

    for dataset in sorted(dataset_dfs):
        combined = dataset_dfs[dataset].copy()
        combined["_kind"] = combined["fault_type"].apply(_fault_kind)
        rows = [
            _row_for_kind(kind, combined[combined["_kind"] == kind], 0)
            for kind in sorted(combined["_kind"].unique())
        ]
        f.write(f"[{dataset.upper()}]\n")
        f.write(_build_table(rows) + "\n\n")


def aggregate_method(
    method: str, method_dir: Path, only_dataset: str | None
) -> dict | None:
    """Aggregate all datasets for one method; write per-method aggregate_report.txt."""
    dataset_dfs: dict[str, pd.DataFrame] = {}
    all_seed_names: set[str] = set()

    for ds_dir in sorted(method_dir.iterdir()):
        if not ds_dir.is_dir():
            continue
        dataset = ds_dir.name
        if only_dataset and dataset != only_dataset:
            continue
        df, seed_names = _load_results(ds_dir)
        if df.empty:
            continue
        dataset_dfs[dataset] = df
        all_seed_names.update(seed_names)

    if not dataset_dfs:
        print(f"  [SKIP] {method} — no results/ JSON files found", flush=True)
        return None

    sorted_seeds = sorted(all_seed_names)
    n_seeds = len(sorted_seeds)

    report_path = method_dir / "aggregate_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"Baseline Repeat Aggregate Report\n")
        f.write(f"Method   : {method.upper()}\n")
        f.write(f"Seeds    : {', '.join(sorted_seeds)} ({n_seeds} repeat(s))\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")
        _write_sections(f, dataset_dfs)

    print(f"  [{method.upper():<20s}]  {n_seeds} seed(s)  →  {report_path}", flush=True)

    combined_all = pd.concat(list(dataset_dfs.values()), ignore_index=True)
    combined_all["_kind"] = combined_all["fault_type"].apply(_fault_kind)
    per_run = combined_all.groupby(["fault_type", "run"])[
        ["AC@1", "AC@3", "AC@5", "Avg@5", "ad_delay_ts"]
    ].mean()
    delay_mean = per_run["ad_delay_ts"].dropna().mean()

    return {
        "method": method,
        "n_seeds": n_seeds,
        "n_unique_runs": len(per_run),
        "AC@1": float(per_run["AC@1"].mean()),
        "AC@3": float(per_run["AC@3"].mean()),
        "AC@5": float(per_run["AC@5"].mean()),
        "Avg@5": float(per_run["Avg@5"].mean()),
        "avg_delay_ts": float(delay_mean) if pd.notna(delay_mean) else float("nan"),
    }


def write_master_report(
    summary_rows: list[dict],
    out_dir: Path,
    method_dir_map: dict[str, Path],
    only_dataset: str | None,
) -> None:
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

        # ── Cross-method summary: overall + per dataset ───────────────────
        # Collect per-dataset overall metrics for each method
        _metrics = ["AC@1", "AC@3", "AC@5", "Avg@5", "ad_delay_ts"]
        # {method: {dataset: {metric: value}}}
        method_ds_stats: dict[str, dict[str, dict]] = {}
        all_datasets: set[str] = set()
        for method in sorted(df["method"].unique()):
            method_ds_stats[method] = {}
            m_dir = method_dir_map.get(method)
            if m_dir is None:
                continue
            for ds_dir in sorted(m_dir.iterdir()):
                if not ds_dir.is_dir():
                    continue
                if only_dataset is not None and ds_dir.name != only_dataset:
                    continue
                ds_df, _ = _load_results(ds_dir)
                if ds_df.empty:
                    continue
                dataset = ds_dir.name
                all_datasets.add(dataset)
                ds_df["_kind"] = ds_df["fault_type"].apply(_fault_kind)
                per_run = ds_df.groupby(["fault_type", "run"])[_metrics].mean()
                method_ds_stats[method][dataset] = {
                    "AC@1": float(per_run["AC@1"].mean()),
                    "AC@3": float(per_run["AC@3"].mean()),
                    "AC@5": float(per_run["AC@5"].mean()),
                    "Avg@5": float(per_run["Avg@5"].mean()),
                    "samples": len(per_run),
                }

        sorted_datasets = sorted(all_datasets)
        _fields = ["AC@1", "AC@3", "AC@5", "Avg@5"]

        # Overall summary (all datasets combined)
        f.write("[Overall — All Methods]\n")
        t_all = PrettyTable()
        t_all.field_names = ["Method", "Seeds", "Samples"] + _fields
        t_all.align["Method"] = "l"
        for method in sorted(df["method"].unique()):
            row = df[df["method"] == method].iloc[0]
            t_all.add_row(
                [
                    method.upper(),
                    int(row["n_seeds"]),
                    int(row["n_unique_runs"]),
                    f"{row['AC@1']:.2f}",
                    f"{row['AC@3']:.2f}",
                    f"{row['AC@5']:.2f}",
                    f"{row['Avg@5']:.2f}",
                ]
            )
        f.write(str(t_all) + "\n\n")

        # Per-dataset summary tables
        for dataset in sorted_datasets:
            f.write(f"[{dataset.upper()} — All Methods]\n")
            t_ds = PrettyTable()
            t_ds.field_names = ["Method", "Samples"] + _fields
            t_ds.align["Method"] = "l"
            for method in sorted(df["method"].unique()):
                ds_stats = method_ds_stats.get(method, {}).get(dataset)
                if ds_stats is None:
                    t_ds.add_row(
                        [method.upper(), "N/A", "N/A", "N/A", "N/A", "N/A"]
                    )
                else:
                    t_ds.add_row(
                        [
                            method.upper(),
                            ds_stats["samples"],
                            f"{ds_stats['AC@1']:.2f}",
                            f"{ds_stats['AC@3']:.2f}",
                            f"{ds_stats['AC@5']:.2f}",
                            f"{ds_stats['Avg@5']:.2f}",
                        ]
                    )
            f.write(str(t_ds) + "\n\n")

        for method in sorted(df["method"].unique()):
            method_dir = method_dir_map.get(method)
            f.write(f"{'='*70}\n")
            f.write(f"Method: {method.upper()}\n")
            f.write(f"{'='*70}\n\n")

            if method_dir is not None:
                dataset_dfs: dict[str, pd.DataFrame] = {}
                for ds_dir in sorted(method_dir.iterdir()):
                    if not ds_dir.is_dir():
                        continue
                    if only_dataset is not None and ds_dir.name != only_dataset:
                        continue
                    ds_df, _ = _load_results(ds_dir)
                    if not ds_df.empty:
                        dataset_dfs[ds_dir.name] = ds_df
                if dataset_dfs:
                    _write_sections(f, dataset_dfs)
                    continue

            # Fallback: summary row only
            row = df[df["method"] == method].iloc[0]
            delay_str = (
                f"{row['avg_delay_ts']:.2f}"
                if pd.notna(row["avg_delay_ts"])
                else "N/A"
            )
            t = PrettyTable()
            t.field_names = [
                "Seeds",
                "Unique Runs",
                "AC@1",
                "AC@3",
                "AC@5",
                "Avg@5",
                "Avg Delay (ts)",
            ]
            t.add_row(
                [
                    int(row["n_seeds"]),
                    int(row["n_unique_runs"]),
                    f"{row['AC@1']:.2f}",
                    f"{row['AC@3']:.2f}",
                    f"{row['AC@5']:.2f}",
                    f"{row['Avg@5']:.2f}",
                    delay_str,
                ]
            )
            f.write(str(t) + "\n\n")

        f.write("=" * 70 + "\n")

    print(f"\nMaster report → {out_dir / 'master_report.txt'}", flush=True)
    print(f"Master CSV    → {out_dir / 'master_summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate slurm_baselines_repeats results from results/ JSON files."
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
    method_dir_map: dict[str, Path] = {}
    for method_dir in sorted(base_dir.iterdir()):
        if not method_dir.is_dir() or method_dir.name in _SKIP_DIRS:
            continue
        method = method_dir.name
        if args.method and method != args.method:
            continue

        row = aggregate_method(method, method_dir, args.dataset)
        if row:
            summary_rows.append(row)
            method_dir_map[method] = method_dir

    write_master_report(summary_rows, base_dir, method_dir_map, args.dataset)


if __name__ == "__main__":
    main()
