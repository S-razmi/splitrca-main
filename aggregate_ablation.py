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
                                 + a pivot sheet for GS Avg@5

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
    "AC@1", "AC@3", "AC@5", "Avg@5",
    "Avg Delay", "Recon Loss",
    "TP/Total", "FN/Total", "FP/Total", "TN/Total",
    "RCA Entropy",
]

SUMMARY_METRICS = [
    "test_ad_f1", "test_ad_prec", "test_ad_rec",
    "test_gs_macro_avg5", "test_macro_avg5",
    "test_rec_loss",
    "runtime_sec", "memory_mb",
]

# Display order for the final macro table
DISPLAY_ORDER = [
    "dataset", "variant",
    "test_gs_macro_avg5",
    "AC@1", "AC@3", "AC@5", "Avg@5",
    "Avg Delay",
    "test_ad_f1", "test_ad_prec", "test_ad_rec",
    "test_rec_loss", "Recon Loss",
    "TP/Total", "FN/Total", "FP/Total", "TN/Total",
    "RCA Entropy",
    "runtime_sec", "memory_mb",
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
        d for d in variant_dir.iterdir()
        if d.is_dir() and (d / "repeats_avg_eval_details.csv").exists()
    ]
    if not runs:
        return None
    runs.sort(key=_run_timestamp, reverse=True)
    return runs[0]


def load_eval_details(run_dir: Path) -> pd.DataFrame | None:
    """Load per-fault-type averaged metrics."""
    path = run_dir / "repeats_avg_eval_details.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    # Rename 'Client' → 'dataset' and 'Fault Type' → 'fault_type' for consistency
    df = df.rename(columns={"Client": "dataset_client", "Fault Type": "fault_type"})
    return df


def load_seed_summaries(run_dir: Path) -> pd.DataFrame | None:
    """Load and average test_summary.csv across all seed sub-directories."""
    seed_frames = []
    for seed_dir in sorted(run_dir.iterdir()):
        if not seed_dir.is_dir():
            continue
        p = seed_dir / "test_summary.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        # Keep only the 'test' row
        df = df[df["round"] == "test"]
        seed_frames.append(df)

    if not seed_frames:
        return None

    combined = pd.concat(seed_frames, ignore_index=True)
    numeric_cols = combined.select_dtypes(include="number").columns.tolist()
    avg = combined[numeric_cols].mean().to_frame().T

    # Carry over the experiment name from the first frame
    avg["experiment"] = seed_frames[0]["experiment"].iloc[0]
    return avg


# ─────────────────────────────────────────────────────────────────────────────
# Main aggregation
# ─────────────────────────────────────────────────────────────────────────────


def aggregate(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk the directory tree and return (per_fault_df, macro_df)."""
    fault_rows: list[pd.DataFrame] = []
    macro_rows: list[dict] = []

    datasets = sorted(d for d in root.iterdir() if d.is_dir())
    if not datasets:
        print(f"[ERROR] No dataset directories found under {root}", file=sys.stderr)
        sys.exit(1)

    for dataset_dir in datasets:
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
            eval_df["variant"] = variant
            eval_df["run_dir"] = run_dir.name
            fault_rows.append(eval_df)

            # ── Overall test summary (averaged over seeds) ────────────────
            summary_df = load_seed_summaries(run_dir)

            # ── Build macro row ───────────────────────────────────────────
            row: dict = {"dataset": dataset, "variant": variant, "run_dir": run_dir.name}

            # Macro-average fault metrics
            avail_fault = [c for c in FAULT_METRICS if c in eval_df.columns]
            for col in avail_fault:
                row[col] = round(eval_df[col].mean(), 4)

            # Append overall summary metrics
            if summary_df is not None:
                for col in SUMMARY_METRICS:
                    if col in summary_df.columns:
                        row[col] = round(float(summary_df[col].iloc[0]), 4)

            macro_rows.append(row)

    if not fault_rows:
        print("[ERROR] No eval_details files found — check the root path.", file=sys.stderr)
        sys.exit(1)

    per_fault_df = pd.concat(fault_rows, ignore_index=True)

    # Reorder columns: metadata first, then metrics
    meta_cols = ["dataset", "variant", "run_dir", "fault_type"]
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
    """Print a pivot table of GS Avg@5 and AD F1 per (variant × dataset)."""
    key_metrics = ["test_gs_macro_avg5", "test_ad_f1", "Avg Delay"]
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
    "fault_type", "Samples",
    "TP/Total", "FN/Total", "FP/Total", "TN/Total",
    "Avg Delay", "Recon Loss",
    "AC@1", "AC@3", "AC@5", "Avg@5",
    "RCA Entropy",
]

# Metrics shown in the per-dataset summary table (one row per variant)
_SUMMARY_COLS = [
    "variant",
    "test_gs_macro_avg5",
    "AC@5", "Avg@5", "Avg Delay",
    "test_ad_f1", "test_ad_prec", "test_ad_rec",
    "runtime_sec",
]


def _fmt_table(df: pd.DataFrame, cols: list[str], float_fmt: str = ".4f") -> str:
    """Render a DataFrame subset as a fixed-width text table."""
    avail = [c for c in cols if c in df.columns]
    sub = df[avail].copy()

    # Format floats
    for col in sub.select_dtypes(include="number").columns:
        sub[col] = sub[col].apply(lambda v: f"{v:{float_fmt}}" if pd.notna(v) else "—")

    # Column widths
    widths = {col: max(len(col), sub[col].astype(str).str.len().max()) for col in avail}

    header = "  ".join(f"{col:<{widths[col]}}" for col in avail)
    rule = "  ".join("-" * widths[col] for col in avail)
    lines = [header, rule]
    for _, row in sub.iterrows():
        lines.append("  ".join(f"{str(row[col]):<{widths[col]}}" for col in avail))
    return "\n".join(lines)


def _pivot_text(macro_df: pd.DataFrame, metric: str) -> str:
    """Return a formatted pivot string for one metric."""
    pivot = macro_df.pivot_table(
        index="variant", columns="dataset", values=metric, aggfunc="first"
    ).sort_index().round(4)
    pivot["MEAN"] = pivot.mean(axis=1).round(4)
    pivot.loc["MEAN"] = pivot.mean().round(4)
    return pivot.to_string()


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
    n_seeds_example = per_fault_df["run_dir"].iloc[0] if "run_dir" in per_fault_df.columns else "?"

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
        ("test_gs_macro_avg5", "RCA — GS MacroAvg@5 (macro over fault types)"),
        ("test_ad_f1",         "Anomaly Detection — F1 Score"),
        ("Avg Delay",          "Detection Delay — avg steps (macro over fault types)"),
        ("AC@5",               "RCA — AC@5 (macro over fault types)"),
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
    lines += ["", "SECTION 2 — PER-DATASET SUMMARY  (macro-averaged over fault types)", _SEP]

    for dataset in datasets:
        lines += ["", f"  Dataset: {dataset}", _THIN]
        sub = macro_df[macro_df["dataset"] == dataset].copy()
        lines.append(_fmt_table(sub, _SUMMARY_COLS))
        lines.append("")

    # ── Per-variant detail tables ─────────────────────────────────────────
    lines += ["", "SECTION 3 — PER-VARIANT DETAIL  (per fault type, averaged over seeds)", _SEP]

    for dataset in datasets:
        for variant in variants:
            subset = per_fault_df[
                (per_fault_df["dataset"] == dataset) &
                (per_fault_df["variant"] == variant)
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

            # GS MacroAvg@5 pivot
            if "test_gs_macro_avg5" in macro_df.columns:
                pivot = macro_df.pivot_table(
                    index="variant", columns="dataset", values="test_gs_macro_avg5", aggfunc="first"
                ).round(4)
                pivot["MEAN"] = pivot.mean(axis=1).round(4)
                pivot.reset_index().to_excel(writer, sheet_name="GS_MacroAvg5_pivot", index=False)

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
        default="outputs/ablation_study_1",
        help="Root directory of the ablation study (default: outputs/ablation_study_1).",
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
