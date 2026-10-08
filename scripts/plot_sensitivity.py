#!/usr/bin/env python3
"""Sensitivity figure: one panel per parameter, one line per dataset.

Reads the finished OFAT runs of configs/sensitivity.yaml (latest complete run
per experiment, the same selection as aggregate_sensitivity.py) and plots each
parameter's test metric against the tested value divided by that dataset's
tuned (base) value.  Thus, 0.5x and 2x have the same x coordinate across
datasets even when their actual parameter values differ.

Top row: localization Avg@5. Bottom row: anomaly-detection F1.
Panel titles follow the paper's hyperparameter table. Writes one PDF
per panel plus a legend PDF for LaTeX subfigures, and a combined PDF/PNG.

python scripts/plot_sensitivity.py --root outputs/sensitivity_study_tpr \
    --out outputs/sensitivity_study_tpr/reports/figures
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sensitivity_experiments import load_experiments  # noqa: E402

# (param, metric column, panel title). Titles follow the paper's hyperparameter
# table (tab:hyperparams). Metric columns come from the test row of
# repeats_avg_training_log.csv. A panel with the triggered-RCA ranking uses
# test_trig_avg5 (e.g. the pre-trigger lead, which only moves that ranking).
# Detection uses per-node thresholds (each node's ad_node_quantile of its calibration
# scores) with a calibrated persistence k, so the sweep varies ad_node_quantile.
TOP_PANELS = [
    ("window_size", "test_avg5", "Input window"),
    ("tpr_alpha", "test_avg5", r"PageRank $\alpha$"),
    ("tpr_backward_weight", "test_avg5", r"Backward weight $\beta$"),
]
BOTTOM_PANELS = [
    ("warmup_steps", "test_ad_f1", "Warm-up steps"),
    ("ad_node_quantile", "test_ad_f1", "Node threshold quantile"),
    ("rca_window", "test_avg5", "RCA window"),
]
Y_LABEL = {
    "test_avg5": "Avg@5",
    "test_trig_avg5": "Trig. Avg@5",
    "test_ad_f1": "F1",
}
Y_LIMITS = {
    "test_avg5": (0.6, 1.0),
    "test_trig_avg5": (0.6, 1.0),
    "test_ad_f1": (0.6, 1.0),
}
# Fixed categorical order (dataviz reference palette slots 1-3) plus a distinct
# marker per dataset, so identity never relies on color alone.
DATASET_STYLE = {
    "RE2-OB": {"label": "RCAEval-OB", "color": "#2a78d6", "marker": "o"},
    "RE2-TT": {"label": "RCAEval-TT", "color": "#eb6834", "marker": "^"},
    "RCABENCH": {"label": "Fang-TT", "color": "#1baf7a", "marker": "s"},
}
TUNED_COLOR = "#8c8c8c"
SCALE_ORDER = ["low", "mid", "base", "high"]


def latest_complete_run(variant_dir: Path) -> Path:
    runs = sorted(
        r
        for r in variant_dir.iterdir()
        if r.is_dir() and (r / "repeats_avg_eval_details.csv").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"No completed run under {variant_dir}")
    return runs[-1]


def collect(root: Path, manifest: str) -> pd.DataFrame:
    experiments = load_experiments(manifest)
    tuned_values = {}
    for exp in experiments:
        if exp["scale_label"] != "base":
            continue
        key = (exp["dataset"], exp["param"])
        if key in tuned_values:
            raise ValueError(f"Multiple tuned values for {key!r} in {manifest}")
        tuned_value = float(exp["overrides"][exp["param"]])
        if not np.isfinite(tuned_value) or tuned_value == 0.0:
            raise ValueError(
                f"Tuned value for {key!r} must be finite and non-zero, got {tuned_value}"
            )
        tuned_values[key] = tuned_value

    rows = []
    for exp in experiments:
        dataset, param = exp["dataset"], exp["param"]
        if dataset not in DATASET_STYLE:
            raise KeyError(f"No plot style for dataset {dataset!r}")
        key = (dataset, param)
        if key not in tuned_values:
            raise ValueError(f"Missing tuned value for {key!r} in {manifest}")
        value = float(exp["overrides"][param])
        if not np.isfinite(value):
            raise ValueError(f"Tested value for {key!r} must be finite, got {value}")
        run = latest_complete_run(
            root / exp["subsystem"] / dataset / exp["experiment_name"]
        )
        log = pd.read_csv(run / "repeats_avg_training_log.csv")
        test = log[log["round"] == "test"]
        if len(test) != 1:
            raise ValueError(f"{run}: expected one test row, got {len(test)}")
        test = test.iloc[0]
        rows.append(
            {
                "dataset": dataset,
                "param": param,
                "scale_label": exp["scale_label"],
                "value": value,
                "tuned_value": tuned_values[key],
                "fraction": value / tuned_values[key],
                "test_avg5": float(test["test_avg5"]),
                "test_trig_avg5": float(test["test_trig_avg5"]),
                "test_ad_f1": float(test["test_ad_f1"]),
            }
        )
    df = pd.DataFrame(rows)
    unknown = sorted(set(df["scale_label"]) - set(SCALE_ORDER))
    if unknown:
        raise ValueError(f"Unknown scale_label(s) {unknown}; add to SCALE_ORDER")
    df["position"] = df["scale_label"].map(SCALE_ORDER.index)
    return df


def fmt_fraction(v: float) -> str:
    """Format a normalized x value without distracting floating-point detail."""
    return f"{v:.2f}".rstrip("0").rstrip(".") + "x"


def draw(ax, df: pd.DataFrame, param: str, metric: str, symbol: str) -> None:
    sub = df[df["param"] == param]
    if sub.empty:
        raise ValueError(f"No runs for parameter {param!r}")
    ax.axvline(1.0, color=TUNED_COLOR, linestyle="--", linewidth=1.0, zorder=1)
    for dataset, style in DATASET_STYLE.items():
        points = sub[sub["dataset"] == dataset].sort_values("fraction")
        if points.empty:
            raise ValueError(f"No {param!r} runs for dataset {dataset!r}")
        ax.plot(
            points["fraction"], points[metric], color=style["color"],
            marker=style["marker"], linewidth=2.0, markersize=7,
            markerfacecolor="white", markeredgewidth=2.0, zorder=3,
        )
    ticks = sorted(sub["fraction"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [fmt_fraction(tick) for tick in ticks], rotation=55, ha="right", fontsize=9
    )
    span = max(ticks) - min(ticks)
    if span <= 0.0:
        raise ValueError(f"Parameter {param!r} has no variation around its tuned value")
    pad = 0.08 * span
    ax.set_xlim(min(ticks) - pad, max(ticks) + pad)
    ax.set_ylim(*Y_LIMITS[metric])
    ax.set_xlabel("Tuned multiple")
    ax.set_ylabel(Y_LABEL[metric])
    ax.set_title(symbol)
    ax.grid(axis="y", color="#dddddd", linestyle=":", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def legend_handles() -> list:
    handles = [
        Line2D([], [], color=s["color"], marker=s["marker"], linewidth=2.0,
               markersize=7, markerfacecolor="white", markeredgewidth=2.0,
               label=s["label"])
        for s in DATASET_STYLE.values()
    ]
    handles.append(
        Line2D([], [], color=TUNED_COLOR, linestyle="--", linewidth=1.0,
               label="tuned value")
    )
    return handles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/sensitivity_study_tpr")
    parser.add_argument("--manifest", default="configs/sensitivity.yaml")
    parser.add_argument("--out", default="outputs/sensitivity_study_tpr/reports/figures")
    args = parser.parse_args()

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 12,
            "legend.fontsize": 13,
            "pdf.fonttype": 42,
        }
    )
    df = collect(Path(args.root), args.manifest)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sens_*.pdf"):
        old.unlink()

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    for ax, (param, metric, symbol) in zip(axes.flat, TOP_PANELS + BOTTOM_PANELS):
        draw(ax, df, param, metric, symbol)

        single, single_ax = plt.subplots(figsize=(2.6, 2.3))
        draw(single_ax, df, param, metric, symbol)
        single.tight_layout()
        single.savefig(out / f"sens_{param}_{metric}.pdf", bbox_inches="tight")
        plt.close(single)

    fig.legend(handles=legend_handles(), loc="upper center", ncol=4,
               frameon=True, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(out / "sensitivity.pdf", bbox_inches="tight")
    fig.savefig(out / "sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    legend_fig = plt.figure(figsize=(8, 0.4))
    legend_fig.legend(handles=legend_handles(), loc="center", ncol=4, frameon=True)
    legend_fig.savefig(out / "sens_legend.pdf", bbox_inches="tight")
    plt.close(legend_fig)

    df.sort_values(["param", "dataset", "position"]).to_csv(
        out / "sensitivity_values.csv", index=False
    )
    print(f"Figures -> {out}")


if __name__ == "__main__":
    main()
