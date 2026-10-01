#!/usr/bin/env python3
"""
aggregate_ablation.py

Reads every completed run under an ablation output directory, picks the
*latest* run per (dataset, variant) pair, and produces unified aggregated
results tables.

Sources used
------------
* repeats_avg_eval_details.csv  — per-fault-type metrics, already averaged
                                   over all seeds in the repeat set.
* {seed_run}/test_summary.csv   — overall test metrics per seed run;
                                   averaged across seeds to get AD-level stats
                                   (F1, precision, recall, runtime, memory).

Outputs (written to <root>/)
----------------------------
* aggregated_per_fault.csv   — long-form: one row per (dataset, variant, fault type)
* aggregated_macro.csv        — macro-averaged over fault types: one row per
                                 (dataset, variant)
* aggregated_macro.xlsx       — same data in Excel with one sheet per dataset
                                 + a pivot sheet for RCA Avg@5

Usage
-----
python aggregate_ablation.py                             # default root
python aggregate_ablation.py --root outputs/ablation_study_2
python aggregate_ablation.py --root outputs/ablation_study_1 --out results/
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Columns of interest
# ─────────────────────────────────────────────────────────────────────────────

FAULT_METRICS = [
    "AC@1",
    "AC@3",
    "AC@5",
    "Avg@5",
    "Avg Delay",
    "Recon Loss",
    "TP",
    "FN",
    "FP",
    "TN",
    "MCC",
    "RCA Entropy",
]

SUMMARY_METRICS = [
    "test_ad_f1",
    "test_ad_prec",
    "test_ad_rec",
    "test_avg5",
    "test_rec_loss",
    "runtime_sec",
    "memory_mb",
]

# Display order for the final macro table
DISPLAY_ORDER = [
    "subsystem",
    "dataset",
    "variant",
    "test_avg5",
    "AC@1",
    "AC@3",
    "AC@5",
    "Avg@5",
    "Avg Delay",
    "test_ad_f1",
    "test_ad_prec",
    "test_ad_rec",
    "MCC",
    "test_rec_loss",
    "Recon Loss",
    "TP",
    "FN",
    "FP",
    "TN",
    "RCA Entropy",
    "runtime_sec",
    "memory_mb",
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _run_timestamp(run_dir: Path) -> str:
    """Extract the sortable timestamp prefix from a run directory name.

    Expected format: 20260515_191706_repeats3_seed123
    """
    return run_dir.name.split("_repeats")[0]


def find_latest_run(variant_dir: Path) -> Path | None:
    """Return the most-recent run directory that has repeats_avg_eval_details.csv."""
    runs = [
        d
        for d in variant_dir.iterdir()
        if d.is_dir() and (d / "repeats_avg_eval_details.csv").exists()
    ]
    if not runs:
        return None
    runs.sort(key=_run_timestamp, reverse=True)
    return runs[0]


def load_eval_details(run_dir: Path) -> pd.DataFrame | None:
    """
    Load per-fault-type metrics from individual per-seed evaluation_details.csv files.
    Returns a DataFrame with mean columns and _std columns for every numeric metric.
    Falls back to repeats_avg_eval_details.csv (mean only) when per-seed files are absent.
    """
    seed_frames = []
    for seed_dir in sorted(run_dir.iterdir()):
        if not seed_dir.is_dir():
            continue
        p = seed_dir / "evaluation_details.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = df[df["Phase"] == "test"].copy()
        # MCC is scale-invariant: computable from raw counts OR /Total ratios.
        if all(c in df.columns for c in ("TP", "TN", "FP", "FN")):
            cols = ("TP", "TN", "FP", "FN")
        elif all(c in df.columns for c in ("TP", "TN", "FP", "FN")):
            cols = ("TP", "TN", "FP", "FN")
        else:
            cols = None
        if cols is not None:
            tp_c, tn_c, fp_c, fn_c = cols

            def _row_mcc(r, _tp=tp_c, _tn=tn_c, _fp=fp_c, _fn=fn_c):
                tp, tn, fp, fn = r[_tp], r[_tn], r[_fp], r[_fn]
                d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
                return (tp * tn - fp * fn) / (d**0.5) if d > 0 else 0.0

            df["MCC"] = df.apply(_row_mcc, axis=1)
        seed_frames.append(df)

    if seed_frames:
        combined = pd.concat(seed_frames, ignore_index=True)
        group_keys = ["Client", "Fault Type"]
        numeric_cols = [
            c
            for c in FAULT_METRICS + ["Samples", "Train #", "Train Loss"]
            if c in combined.columns
        ]
        # RCAClient writes "-" where a metric is undefined (e.g. Train Loss of a
        # fault type with no training runs in this fold); that is NaN. Any
        # other non-numeric value is an error.
        for c in numeric_cols:
            combined[c] = pd.to_numeric(combined[c].replace("-", float("nan")))
        mean_df = combined.groupby(group_keys)[numeric_cols].mean().reset_index()
        std_df = combined.groupby(group_keys)[numeric_cols].std(ddof=1).reset_index()
        std_df = std_df.rename(columns={c: f"{c}_std" for c in numeric_cols})
        df = pd.merge(mean_df, std_df, on=group_keys)
    else:
        path = run_dir / "repeats_avg_eval_details.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)

    df = df.rename(columns={"Client": "dataset_client", "Fault Type": "fault_type"})
    return df


def load_seed_summaries(run_dir: Path) -> pd.DataFrame | None:
    """Load test_summary.csv from all seed sub-directories; return mean and std rows."""
    seed_frames = []
    for seed_dir in sorted(run_dir.iterdir()):
        if not seed_dir.is_dir():
            continue
        p = seed_dir / "test_summary.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = df[df["round"] == "test"]
        seed_frames.append(df)

    if not seed_frames:
        return None

    combined = pd.concat(seed_frames, ignore_index=True)
    numeric_cols = combined.select_dtypes(include="number").columns.tolist()
    avg = combined[numeric_cols].mean().to_frame().T
    std = combined[numeric_cols].std(ddof=1).to_frame().T
    std = std.rename(columns={c: f"{c}_std" for c in numeric_cols})

    result = pd.concat([avg.reset_index(drop=True), std.reset_index(drop=True)], axis=1)
    result["experiment"] = seed_frames[0]["experiment"].iloc[0]
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main aggregation
# ─────────────────────────────────────────────────────────────────────────────


def aggregate(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk the directory tree and return (per_fault_df, macro_df)."""
    fault_rows: list[pd.DataFrame] = []
    macro_rows: list[dict] = []

    datasets = sorted(
        (subsystem_dir.name, dataset_dir)
        for subsystem_dir in root.iterdir()
        if subsystem_dir.is_dir() and subsystem_dir.name != "reports"
        for dataset_dir in subsystem_dir.iterdir()
        if dataset_dir.is_dir()
    )
    if not datasets:
        print(f"[ERROR] No dataset directories found under {root}", file=sys.stderr)
        sys.exit(1)

    for subsystem, dataset_dir in datasets:
        dataset = dataset_dir.name
        variants = sorted(d for d in dataset_dir.iterdir() if d.is_dir())

        for variant_dir in variants:
            variant = variant_dir.name

            run_dir = find_latest_run(variant_dir)
            if run_dir is None:
                print(f"  [SKIP] {dataset}/{variant} — no complete run found")
                continue

            # ── Per-fault metrics ─────────────────────────────────────────
            eval_df = load_eval_details(run_dir)
            if eval_df is None:
                print(f"  [SKIP] {dataset}/{variant} — missing eval details")
                continue

            eval_df["dataset"] = dataset
            eval_df["subsystem"] = subsystem
            eval_df["variant"] = variant
            eval_df["run_dir"] = run_dir.name
            fault_rows.append(eval_df)

            # ── Overall test summary (averaged over seeds) ────────────────
            summary_df = load_seed_summaries(run_dir)

            # ── Build macro row ───────────────────────────────────────────
            row: dict = {
                "subsystem": subsystem,
                "dataset": dataset,
                "variant": variant,
                "run_dir": run_dir.name,
            }

            # Macro-average fault metrics (mean and std)
            avail_fault = [c for c in FAULT_METRICS if c in eval_df.columns]
            for col in avail_fault:
                row[col] = round(eval_df[col].mean(), 4)
                std_col = f"{col}_std"
                if std_col in eval_df.columns:
                    row[std_col] = round(eval_df[std_col].mean(), 4)

            # Append overall summary metrics (mean and std)
            if summary_df is not None:
                for col in SUMMARY_METRICS:
                    if col in summary_df.columns:
                        row[col] = round(float(summary_df[col].iloc[0]), 4)
                    std_col = f"{col}_std"
                    if std_col in summary_df.columns:
                        row[std_col] = round(float(summary_df[std_col].iloc[0]), 4)

            macro_rows.append(row)

    if not fault_rows:
        print(
            "[ERROR] No eval_details files found — check the root path.",
            file=sys.stderr,
        )
        sys.exit(1)

    per_fault_df = pd.concat(fault_rows, ignore_index=True)

    # Reorder columns: metadata first, then metrics
    meta_cols = ["subsystem", "dataset", "variant", "run_dir", "fault_type"]
    other_cols = [c for c in per_fault_df.columns if c not in meta_cols]
    per_fault_df = per_fault_df[meta_cols + other_cols]

    macro_df = pd.DataFrame(macro_rows)

    # Apply display order (keep only columns that exist)
    ordered = [c for c in DISPLAY_ORDER if c in macro_df.columns]
    extra = [c for c in macro_df.columns if c not in ordered]
    macro_df = macro_df[ordered + extra]

    return per_fault_df, macro_df


# ─────────────────────────────────────────────────────────────────────────────
# Console summary
# ─────────────────────────────────────────────────────────────────────────────


def print_summary(macro_df: pd.DataFrame) -> None:
    """Print a pivot table of RCA Avg@5 and AD F1 per (variant × dataset)."""
    key_metrics = ["test_avg5", "test_ad_f1", "Avg Delay"]
    available = [m for m in key_metrics if m in macro_df.columns]

    for metric in available:
        try:
            pivot = macro_df.pivot_table(
                index="variant", columns="dataset", values=metric, aggfunc="first"
            )
            pivot = pivot.sort_index()
            # Add row mean
            pivot["MEAN"] = pivot.mean(axis=1).round(4)
            # Add column mean
            pivot.loc["MEAN"] = pivot.mean().round(4)

            print(f"\n{'=' * 70}")
            print(f"  {metric}")
            print("=" * 70)
            print(pivot.to_string())
        except Exception as exc:
            print(f"  [pivot failed for {metric}: {exc}]")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# Text report
# ─────────────────────────────────────────────────────────────────────────────

_SEP = "=" * 78
_THIN = "-" * 78

# Metrics shown in the per-variant detail tables
_DETAIL_COLS = [
    "fault_type",
    "Samples",
    "TP",
    "FN",
    "FP",
    "TN",
    "MCC",
    "Avg Delay",
    "Recon Loss",
    "AC@1",
    "AC@3",
    "AC@5",
    "Avg@5",
    "RCA Entropy",
]

# Metrics shown in the per-dataset summary table (one row per variant)
_SUMMARY_COLS = [
    "variant",
    "test_avg5",
    "AC@5",
    "Avg@5",
    "Avg Delay",
    "MCC",
    "test_ad_f1",
    "test_ad_prec",
    "test_ad_rec",
    "runtime_sec",
]


def _fmt_table(df: pd.DataFrame, cols: list[str], float_fmt: str = ".2f") -> str:
    """
    Render a DataFrame subset as a fixed-width text table.
    For each column 'X' in cols, if 'X_std' also exists in df the cell is
    rendered as 'mean±std'; otherwise just 'mean'.
    """
    avail = [c for c in cols if c in df.columns]
    sub = df[avail].copy()

    def _cell(col, val):
        if pd.isna(val):
            return "—"
        std_col = f"{col}_std"
        if std_col in df.columns:
            std_val = (
                df.at[val.name if hasattr(val, "name") else 0, std_col]
                if False
                else None
            )
        if not isinstance(val, (int, float)):
            return str(val)
        s = f"{val:{float_fmt}}"
        return s

    # Build display frame: merge mean and std into one string per cell
    display = pd.DataFrame(index=sub.index)
    for col in avail:
        std_col = f"{col}_std"
        if std_col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            display[col] = [
                (
                    f"{m:{float_fmt}}±{s:{float_fmt}}"
                    if pd.notna(m) and pd.notna(s) and s > 1e-9
                    else (f"{m:{float_fmt}}" if pd.notna(m) else "—")
                )
                for m, s in zip(df.loc[sub.index, col], df.loc[sub.index, std_col])
            ]
        elif pd.api.types.is_numeric_dtype(sub[col]):
            display[col] = sub[col].apply(
                lambda v: f"{v:{float_fmt}}" if pd.notna(v) else "—"
            )
        else:
            display[col] = sub[col].astype(str)

    widths = {
        col: max(len(col), display[col].astype(str).str.len().max()) for col in avail
    }

    header = "  ".join(f"{col:<{widths[col]}}" for col in avail)
    rule = "  ".join("-" * widths[col] for col in avail)
    lines = [header, rule]
    for _, row in display.iterrows():
        lines.append("  ".join(f"{str(row[col]):<{widths[col]}}" for col in avail))
    return "\n".join(lines)


def _pivot_text(macro_df: pd.DataFrame, metric: str) -> str:
    """Return a formatted pivot string for one metric, with mean±std where available."""
    pivot = (
        macro_df.pivot_table(
            index="variant", columns="dataset", values=metric, aggfunc="first"
        )
        .sort_index()
        .round(4)
    )
    pivot["MEAN"] = pivot.mean(axis=1).round(4)
    pivot.loc["MEAN"] = pivot.mean().round(4)

    std_col = f"{metric}_std"
    if std_col not in macro_df.columns:
        return pivot.to_string()

    pivot_std = (
        macro_df.pivot_table(
            index="variant", columns="dataset", values=std_col, aggfunc="first"
        )
        .sort_index()
        .round(4)
    )
    pivot_std["MEAN"] = pivot_std.mean(axis=1).round(4)
    pivot_std.loc["MEAN"] = pivot_std.mean().round(4)

    def _fmt(m, s):
        if pd.isna(m):
            return "—"
        if pd.isna(s) or float(s) < 1e-9:
            return f"{m:.4f}"
        return f"{m:.4f}±{s:.4f}"

    combined = pd.DataFrame(index=pivot.index, columns=pivot.columns, dtype=object)
    for col in pivot.columns:
        for idx in pivot.index:
            m = pivot.at[idx, col]
            s = (
                pivot_std.at[idx, col]
                if (idx in pivot_std.index and col in pivot_std.columns)
                else float("nan")
            )
            combined.at[idx, col] = _fmt(m, s)

    return combined.to_string()


def save_text_report(
    per_fault_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    out_dir: Path,
    root: Path,
) -> Path:
    """Write a human-readable aggregated report to aggregated_report.txt."""
    from datetime import datetime

    datasets = sorted(macro_df["dataset"].unique())
    variants = sorted(macro_df["variant"].unique())
    n_seeds_example = (
        per_fault_df["run_dir"].iloc[0] if "run_dir" in per_fault_df.columns else "?"
    )

    lines: list[str] = []

    # ── Header ────────────────────────────────────────────────────────────
    lines += [
        _SEP,
        "  ABLATION STUDY — Aggregated Results Report",
        _SEP,
        f"  Study root : {root.resolve()}",
        f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Datasets   : {', '.join(datasets)}",
        f"  Variants   : {len(variants)}",
        f"  Total rows : {len(macro_df)}  (dataset × variant pairs)",
        _SEP,
        "",
    ]

    # ── Pivot tables ──────────────────────────────────────────────────────
    pivot_metrics = [
        ("test_avg5", "RCA — Avg@5 (pooled over fault cases)"),
        ("test_ad_f1", "Anomaly Detection — F1 Score"),
        ("MCC", "Anomaly Detection — MCC (balanced, macro over fault types)"),
        ("Avg Delay", "Detection Delay — avg steps (macro over fault types)"),
        ("AC@5", "RCA — AC@5 (macro over fault types)"),
    ]
    lines.append("SECTION 1 — PIVOT TABLES  (variant × dataset)")
    lines.append(_SEP)

    for col, title in pivot_metrics:
        if col not in macro_df.columns:
            continue
        lines += ["", f"  {title}", _THIN]
        try:
            lines.append(_pivot_text(macro_df, col))
        except Exception as exc:
            lines.append(f"  [could not build pivot: {exc}]")
        lines.append("")

    # ── Per-dataset summary tables ────────────────────────────────────────
    lines += [
        "",
        "SECTION 2 — PER-DATASET SUMMARY  (macro-averaged over fault types)",
        _SEP,
    ]

    for dataset in datasets:
        lines += ["", f"  Dataset: {dataset}", _THIN]
        sub = macro_df[macro_df["dataset"] == dataset].copy()
        lines.append(_fmt_table(sub, _SUMMARY_COLS))
        lines.append("")

    # ── Per-variant detail tables ─────────────────────────────────────────
    lines += [
        "",
        "SECTION 3 — PER-VARIANT DETAIL  (per fault type, averaged over seeds)",
        _SEP,
    ]

    for dataset in datasets:
        for variant in variants:
            subset = per_fault_df[
                (per_fault_df["dataset"] == dataset)
                & (per_fault_df["variant"] == variant)
            ]
            if subset.empty:
                continue

            run_label = subset["run_dir"].iloc[0] if "run_dir" in subset.columns else ""
            lines += [
                "",
                f"  [{dataset}]  {variant}",
                f"  Run: {run_label}",
                _THIN,
            ]
            lines.append(_fmt_table(subset.reset_index(drop=True), _DETAIL_COLS))
            lines.append("")

    lines.append(_SEP)
    lines.append("  End of report")
    lines.append(_SEP)

    report_path = out_dir / "aggregated_report.txt"
    report_path.write_text("\n".join(lines))
    return report_path


# ─────────────────────────────────────────────────────────────────────────────
# Saving
# ─────────────────────────────────────────────────────────────────────────────


def save_outputs(
    per_fault_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    out_dir: Path,
    root: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV outputs
    per_fault_path = out_dir / "aggregated_per_fault.csv"
    macro_path = out_dir / "aggregated_macro.csv"

    per_fault_df.to_csv(per_fault_path, index=False)
    macro_df.to_csv(macro_path, index=False)

    print(f"Per-fault results : {per_fault_path}  ({len(per_fault_df)} rows)")
    print(f"Macro-avg results : {macro_path}  ({len(macro_df)} rows)")

    # Text report
    report_path = save_text_report(per_fault_df, macro_df, out_dir, root or out_dir)
    print(f"Text report       : {report_path}")

    # Excel output
    excel_path = out_dir / "aggregated_macro.xlsx"
    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            # All datasets on one sheet
            macro_df.to_excel(writer, sheet_name="All", index=False)
            _auto_width(writer.sheets["All"], macro_df)

            # One sheet per dataset
            for dataset in sorted(macro_df["dataset"].unique()):
                sub = macro_df[macro_df["dataset"] == dataset].drop(columns="dataset")
                sub.to_excel(writer, sheet_name=dataset, index=False)
                _auto_width(writer.sheets[dataset], sub)

            # RCA Avg@5 pivot
            if "test_avg5" in macro_df.columns:
                pivot = macro_df.pivot_table(
                    index="variant",
                    columns="dataset",
                    values="test_avg5",
                    aggfunc="first",
                ).round(4)
                pivot["MEAN"] = pivot.mean(axis=1).round(4)
                pivot.reset_index().to_excel(
                    writer, sheet_name="Avg5_pivot", index=False
                )

            # Per-fault long-form
            per_fault_df.to_excel(writer, sheet_name="Per Fault Type", index=False)

        print(f"Excel report      : {excel_path}")
    except ImportError:
        print("openpyxl not installed — skipping Excel output (pip install openpyxl).")


def _auto_width(ws, df: pd.DataFrame) -> None:
    """Widen Excel columns to fit their content."""
    try:
        from openpyxl.utils import get_column_letter

        for i, col in enumerate(df.columns, start=1):
            max_len = max(len(str(col)), df[col].astype(str).str.len().max())
            ws.column_dimensions[get_column_letter(i)].width = min(max_len + 2, 30)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate ablation study results into unified CSV / Excel tables."
    )
    parser.add_argument(
        "--root",
        type=str,
        default="outputs/ablation_study_tpr",
        help="Root directory of the mean-P95 ablation study.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output directory for results (default: same as --root).",
    )
    parser.add_argument(
        "--no_excel",
        action="store_true",
        help="Skip Excel output.",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[ERROR] Root directory not found: {root}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out) if args.out else root

    print(f"Scanning : {root.resolve()}")
    per_fault_df, macro_df = aggregate(root)

    print_summary(macro_df)

    save_outputs(per_fault_df, macro_df, out_dir, root)

    print(f"\nDone. {len(macro_df)} (dataset, variant) combinations aggregated.")
