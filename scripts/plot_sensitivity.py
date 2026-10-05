#!/usr/bin/env python3
"""Sensitivity figure: one panel per parameter, one line per dataset.

Reads the finished OFAT runs of configs/sensitivity.yaml (latest complete run
per experiment, the same selection as aggregate_sensitivity.py) and plots each
parameter's test metric against its value as a multiple of that dataset's
tuned value (log2 axis; each dataset at the multiples it was run at).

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
    ("ad_node_quantile", "test_ad_f1", r"Node tail share $1-q$"),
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
    rows = []
    for exp in load_experiments(manifest):
        dataset, param = exp["dataset"], exp["param"]
        if dataset not in DATASET_STYLE:
            raise KeyError(f"No plot style for dataset {dataset!r}")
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
                "value": float(exp["overrides"][param]),
                "test_avg5": float(test["test_avg5"]),
                "test_trig_avg5": float(test["test_trig_avg5"]),
                "test_ad_f1": float(test["test_ad_f1"]),
            }
        )
    df = pd.DataFrame(rows)
    # Quantiles near 1 are plotted as their tail share 1 - q (0.98/0.99/0.995 -> 2x/1x/0.5x).
    tail = df["param"] == "ad_node_quantile"
    df.loc[tail, "value"] = 1.0 - df.loc[tail, "value"]
    base = df[df["scale_label"] == "base"].set_index(["dataset", "param"])["value"]
    if base.index.duplicated().any():
        raise ValueError("more than one base value per (dataset, param)")
    df["multiple"] = [
        round(v / base.loc[(d, p)], 4)
        for d, p, v in zip(df["dataset"], df["param"], df["value"])
    ]
    return df


def fmt_multiple(m: float) -> str:
    return f"{m:.2f}".rstrip("0").rstrip(".") + "x"


def tick_labels(ticks: list[float]) -> list[str]:
    """Label the end points, 1x, and 0.5x/2x when they have room; other tested
    multiples keep an unlabeled tick so labels never collide."""
    labeled = {min(ticks), max(ticks), 1.0}
    for m in (0.5, 2.0):
        if m in ticks and all(abs(np.log2(m / k)) >= 0.5 for k in labeled):
            labeled.add(m)
    return [fmt_multiple(m) if m in labeled else "" for m in ticks]


def draw(ax, df: pd.DataFrame, param: str, metric: str, symbol: str) -> None:
    sub = df[df["param"] == param]
    if sub.empty:
        raise ValueError(f"No runs for parameter {param!r}")
    ax.axvline(1.0, color=TUNED_COLOR, linestyle="--", linewidth=1.0, zorder=1)
    for dataset, style in DATASET_STYLE.items():
        points = sub[sub["dataset"] == dataset].sort_values("multiple")
        if points.empty:
            raise ValueError(f"No {param!r} runs for dataset {dataset!r}")
        ax.plot(
            points["multiple"], points[metric], color=style["color"],
            marker=style["marker"], linewidth=2.0, markersize=7,
            markerfacecolor="white", markeredgewidth=2.0, zorder=3,
        )
    ticks = sorted(sub["multiple"].unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels(ticks))
    ax.minorticks_off()
    pad = 1.25
    ax.set_xlim(min(ticks) / pad, max(ticks) * pad)
    ax.set_ylim(*Y_LIMITS[metric])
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

    df.sort_values(["param", "dataset", "multiple"]).to_csv(
        out / "sensitivity_values.csv", index=False
    )
    print(f"Figures -> {out}")


if __name__ == "__main__":
    main()
