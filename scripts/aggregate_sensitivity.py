#!/usr/bin/env python3
"""
aggregate_sensitivity.py

Reads completed sensitivity runs and produces two split tables:

  Localization/model table  (metric: mean triggered Avg@5)
    Rows: active model, detector, RCA-window, and trace-propagation parameters
    Cols: low, base, high, spread

  Detection tables  (metrics: mean anomaly-detection F1 and detection delay)
    Rows: the same active OFAT parameters, where applicable
    Cols: low, base, high, spread

The rhetorical target is small spread: a large spread flags knife-edge tuning.

Usage
-----
python aggregate_sensitivity.py
python aggregate_sensitivity.py --root outputs/sensitivity_study_mean_p95 --out results/sensitivity/
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


# ── Constants ────────────────────────────────────────────────────────────────

MODEL_PARAMS = [
    "window_size", "warmup_steps", "z_std_floor", "z_thresh", "persist_k",
    "rca_window", "rca_pre_trigger_sec",
]
TRACE_PAGERANK_PARAMS = [
    "tpr_alpha",
    "tpr_backward_weight",
]
ALL_PARAMS = MODEL_PARAMS + TRACE_PAGERANK_PARAMS

PARAM_LABELS = {param: param for param in ALL_PARAMS}

SCALES = ["low", "mid", "base", "high"]
_SEP = "=" * 72
_THIN = "-" * 72


# ── Finding runs ─────────────────────────────────────────────────────────────


def _run_timestamp(run_dir: Path) -> str:
    return run_dir.name.split("_repeats")[0]


def _find_latest_run(variant_dir: Path) -> Path | None:
    runs = [
        d for d in variant_dir.iterdir()
        if d.is_dir() and (d / "repeats_avg_eval_details.csv").exists()
    ]
    if not runs:
        return None
    runs.sort(key=_run_timestamp, reverse=True)
    return runs[0]


def _read_sens_config(run_dir: Path) -> dict:
    """Read the sensitivity config JSON that was also used as the ablation config."""
    # The JSON was written to ablation_config.json by AblationConfig.save() if
    # save_pickles was used; otherwise read the original job config if present.
    # Fall back to ablation_config.json written by main.py.
    for name in ("ablation_config.json",):
        p = run_dir / name
        if p.exists():
            with open(p) as f:
                return json.load(f)
    return {}


# ── Metric extraction ─────────────────────────────────────────────────────────


def _mean_avg5(run_dir: Path) -> float | None:
    """Mean Avg@5 over fault types and datasets from repeats_avg_eval_details.csv."""
    p = run_dir / "repeats_avg_eval_details.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    col = next((c for c in ("GS Avg@5", "Avg@5") if c in df.columns), None)
    if col is None:
        return None
    df[col] = pd.to_numeric(df[col], errors="coerce")
    non_overall = df[df.get("Fault Type", df.get("fault_type", pd.Series(dtype=str))) != "all"]
    vals = non_overall[col].dropna() if not non_overall.empty else df[col].dropna()
    return float(vals.mean()) if not vals.empty else None


def _mean_delay(run_dir: Path) -> float | None:
    """Mean detection delay over fault types from repeats_avg_eval_details.csv."""
    p = run_dir / "repeats_avg_eval_details.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    col = "Avg Delay"
    if col not in df.columns:
        return None
    df[col] = pd.to_numeric(df[col], errors="coerce")
    non_overall = df[df.get("Fault Type", df.get("fault_type", pd.Series(dtype=str))) != "all"]
    vals = non_overall[col].dropna() if not non_overall.empty else df[col].dropna()
    return float(vals.mean()) if not vals.empty else None


def _mean_f1(run_dir: Path) -> float:
    """Mean anomaly-detection F1 over fault types from the repeat summary."""
    p = run_dir / "repeats_avg_eval_details.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing repeat evaluation summary: {p}")
    df = pd.read_csv(p)
    col = "F1"
    if col not in df.columns:
        raise KeyError(f"Missing required anomaly-detection column {col!r} in {p}")
    df[col] = pd.to_numeric(df[col], errors="coerce")
    fault_type_col = "Fault Type" if "Fault Type" in df.columns else "fault_type"
    if fault_type_col not in df.columns:
        raise KeyError(f"Missing fault-type column in {p}")
    non_overall = df[df[fault_type_col] != "all"]
    vals = non_overall[col].dropna() if not non_overall.empty else df[col].dropna()
    if vals.empty:
        raise ValueError(f"No numeric anomaly-detection F1 values in {p}")
    return float(vals.mean())


# ── Scan directory ───────────────────────────────────────────────────────────


def collect_rows(root: Path) -> list[dict]:
    """Walk root/{subsystem}/{dataset}/{variant}/ and collect one row per run."""
    rows: list[dict] = []
    for subsystem_dir in sorted(root.iterdir()):
        if not subsystem_dir.is_dir():
            continue
        subsystem = subsystem_dir.name  # "localization" or "detection"
        for dataset_dir in sorted(subsystem_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue
            dataset = dataset_dir.name
            for variant_dir in sorted(dataset_dir.iterdir()):
                if not variant_dir.is_dir():
                    continue
                run_dir = _find_latest_run(variant_dir)
                if run_dir is None:
                    print(f"  [SKIP] {subsystem}/{dataset}/{variant_dir.name} — no complete run")
                    continue
                cfg = _read_sens_config(run_dir)
                # Fall back to parsing the experiment name for metadata
                exp_name = cfg.get("experiment_name", variant_dir.name)
                param = cfg.get("param")
                scale_label = cfg.get("scale_label")
                if param is None or scale_label is None:
                    matches = [p for p in ALL_PARAMS if f"_{p}_" in exp_name]
                    if len(matches) != 1:
                        raise ValueError(f"Cannot derive sensitivity parameter from {exp_name!r}")
                    param = matches[0]
                    scale_label = exp_name.rsplit("_", 1)[1]
                row = {
                    "subsystem": cfg.get("subsystem", subsystem),
                    "dataset": cfg.get("dataset", dataset),
                    "param": param,
                    "param_label": cfg.get("param_label", PARAM_LABELS.get(param, param)),
                    "scale_label": scale_label,
                    "scale": cfg.get("scale", None),
                    "experiment_name": exp_name,
                    "run_dir": str(run_dir),
                    "avg5": _mean_avg5(run_dir),
                    "f1": _mean_f1(run_dir),
                    "delay": _mean_delay(run_dir),
                }
                rows.append(row)
    return rows


# ── Table builders ────────────────────────────────────────────────────────────


def _build_pivot(df: pd.DataFrame, params: list[str], metric: str) -> pd.DataFrame:
    """
    Build a pivot: rows = params, cols = scale labels.
    Values are the mean of `metric` across all datasets.
    An extra 'spread' column shows max - min across scales.
    """
    sub = df[df["param"].isin(params)].copy()
    if sub.empty or metric not in sub.columns:
        return pd.DataFrame()

    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    # Average over datasets for each (param, scale)
    agg = (
        sub.groupby(["param", "param_label", "scale_label"])[metric]
        .mean()
        .reset_index()
    )
    pivot = agg.pivot(index="param", columns="scale_label", values=metric)

    # Enforce SCALES column order (only those present)
    ordered_cols = [s for s in SCALES if s in pivot.columns]
    pivot = pivot[ordered_cols]

    if len(ordered_cols) > 1:
        pivot["spread"] = pivot[ordered_cols].max(axis=1) - pivot[ordered_cols].min(axis=1)

    # Attach param labels as index name
    label_map = agg.drop_duplicates("param").set_index("param")["param_label"]
    pivot.index = pivot.index.map(lambda p: label_map.get(p, p))
    pivot.index.name = "parameter"
    pivot.columns.name = None
    return pivot.round(4)


# ── Text report ───────────────────────────────────────────────────────────────


def _fmt_pivot(pivot: pd.DataFrame, title: str) -> list[str]:
    lines = ["", _SEP, f"  {title}", _THIN]
    if pivot.empty:
        lines.append("  (no data)")
    else:
        lines.append(pivot.to_string())
    return lines


def print_report(df: pd.DataFrame) -> None:
    loc_avg5 = _build_pivot(df, ALL_PARAMS, "avg5")
    det_f1 = _build_pivot(df, ALL_PARAMS, "f1")
    det_delay = _build_pivot(df, ALL_PARAMS, "delay")

    lines = [_SEP, "  SENSITIVITY ANALYSIS — Summary", _SEP, ""]
    lines += _fmt_pivot(loc_avg5, "LOCALIZATION  — mean Avg@5  (higher is better)")
    lines += [""]
    lines += _fmt_pivot(det_f1, "DETECTION     — mean anomaly-detection F1 (higher is better)")
    lines += [""]
    lines += _fmt_pivot(det_delay, "DETECTION     — mean detection delay (steps, lower is better)")
    lines += ["", _SEP]
    print("\n".join(lines))


def save_outputs(df: pd.DataFrame, out_dir: Path, root: Path) -> None:
    from datetime import datetime

    out_dir.mkdir(parents=True, exist_ok=True)

    # Raw long-form table
    raw_path = out_dir / "sensitivity_raw.csv"
    df.to_csv(raw_path, index=False)
    print(f"Raw results  : {raw_path}  ({len(df)} rows)")

    # Pivot tables
    loc_avg5 = _build_pivot(df, ALL_PARAMS, "avg5")
    det_f1 = _build_pivot(df, ALL_PARAMS, "f1")
    det_delay = _build_pivot(df, ALL_PARAMS, "delay")

    pivot_loc_path = out_dir / "sensitivity_localization_avg5.csv"
    pivot_f1_path = out_dir / "sensitivity_detection_f1.csv"
    pivot_det_path = out_dir / "sensitivity_detection_delay.csv"
    loc_avg5.to_csv(pivot_loc_path)
    det_f1.to_csv(pivot_f1_path)
    det_delay.to_csv(pivot_det_path)
    print(f"Loc. pivot   : {pivot_loc_path}")
    print(f"F1 pivot     : {pivot_f1_path}")
    print(f"Det. pivot   : {pivot_det_path}")

    # Text report
    lines = [
        _SEP,
        "  SENSITIVITY ANALYSIS REPORT",
        _SEP,
        f"  Study root : {root.resolve()}",
        f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Runs found : {len(df)}",
        _SEP,
        "",
        "Design: one-factor-at-a-time (OFAT) at low, base, and high values",
        "operating point.  Small spread = the fixed config is not knife-edge tuned.",
        "",
    ]
    lines += _fmt_pivot(
        loc_avg5,
        "LOCALIZATION — mean Avg@5 (averaged over datasets and fault types)"
    )
    lines += [""]
    lines += _fmt_pivot(
        det_f1,
        "DETECTION — mean anomaly-detection F1 (averaged over datasets and fault types)"
    )
    lines += [""]
    lines += _fmt_pivot(
        det_delay,
        "DETECTION — mean detection delay in steps (averaged over datasets and fault types)"
    )

    # Per-dataset breakdown
    lines += ["", _SEP, "  PER-DATASET BREAKDOWN", _SEP]
    for subsystem, params, metric, metric_label in [
        ("model", MODEL_PARAMS, "avg5", "Avg@5"),
        ("model", MODEL_PARAMS, "f1", "Anomaly-detection F1"),
        ("model", MODEL_PARAMS, "delay", "Avg Delay"),
        ("trace_pagerank", TRACE_PAGERANK_PARAMS, "avg5", "Avg@5"),
        ("trace_pagerank", TRACE_PAGERANK_PARAMS, "f1", "Anomaly-detection F1"),
        ("trace_pagerank", TRACE_PAGERANK_PARAMS, "delay", "Avg Delay"),
    ]:
        sub = df[df["subsystem"] == subsystem]
        for dataset in sorted(sub["dataset"].unique()):
            ds_sub = sub[sub["dataset"] == dataset]
            pivot = _build_pivot(ds_sub, params, metric)
            lines += _fmt_pivot(pivot, f"{dataset}  —  {metric_label}")
            lines += [""]

    lines += [_SEP, "  End of report", _SEP]
    report_path = out_dir / "sensitivity_report.txt"
    report_path.write_text("\n".join(lines))
    print(f"Text report  : {report_path}")

    # Excel
    excel_path = out_dir / "sensitivity_results.xlsx"
    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Raw", index=False)
            if not loc_avg5.empty:
                loc_avg5.reset_index().to_excel(writer, sheet_name="Localization_Avg5", index=False)
            if not det_f1.empty:
                det_f1.reset_index().to_excel(writer, sheet_name="Detection_F1", index=False)
            if not det_delay.empty:
                det_delay.reset_index().to_excel(writer, sheet_name="Detection_Delay", index=False)
        print(f"Excel        : {excel_path}")
    except ImportError:
        print("openpyxl not installed — skipping Excel (pip install openpyxl).")


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate sensitivity analysis results into pivot tables."
    )
    parser.add_argument(
        "--root",
        type=str,
        default="outputs/sensitivity_study_mean_p95",
        help="Root directory of the mean-P95 sensitivity study.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output directory (default: same as --root).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root = Path(args.root)
    if not root.exists():
        print(f"[ERROR] Root not found: {root}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out) if args.out else root

    print(f"Scanning : {root.resolve()}")
    rows = collect_rows(root)
    if not rows:
        print("[ERROR] No completed runs found.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(rows)
    print_report(df)
    save_outputs(df, out_dir, root)
    print(f"\nDone. {len(df)} runs aggregated.")
