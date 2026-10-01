#!/usr/bin/env python3
"""Radar plots of oracle RCA Avg@5 per fault type, one panel per dataset.

Same runs and case filter as scripts/rca_comparison_table.py.

python scripts/plot_rca_radar.py --out outputs/rca_radar
"""

import argparse
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.rca_comparison_table import BASELINES, DATASETS, kept_cases  # noqa: E402

METRIC = "Avg@5"
# Fixed color per method (reference categorical slots 1-5).
COLORS = {"SplitRCA (original)": "#2a78d6", "SplitRCA (centralized)": "#eb6834", "Eadro": "#1baf7a", "BARO": "#eda100", "TORAI": "#e87ba4"}
# Per-method line style so overlapping curves stay distinguishable in print:
# (linestyle, marker, markersize, filled). The centralized variant is drawn
# hollow and larger so it stays visible under the original.
STYLES = {
    "SplitRCA (original)": ("-", "o", 4.5, True),
    "SplitRCA (centralized)": ("--", "s", 7, False),
    "Eadro": ("-.", "^", 5, True),
    "BARO": (":", "X", 5.5, True),
    "TORAI": ((0, (5, 1, 1, 1, 1, 1)), "D", 4, True),
}
# Fang et al.-TT has 25 fault types; they are pooled into 5 groups of similar
# faults (case-weighted mean); time-skew (1 case) is left out. RE2 faults are plotted as they are.
GROUPS = {
    "HTTP request": ["http-request-abort", "http-request-delay", "http-request-replace-method", "http-request-replace-path"],
    "HTTP response": ["http-response-abort", "http-response-delay", "http-response-patch-body", "http-response-replace-body", "http-response-replace-code"],
    "JVM": ["jvm-cpu-stress", "jvm-exception", "jvm-latency", "jvm-memory-stress", "jvm-mysql-latency", "jvm-return"],
    "Network": ["dns-error", "network-bandwidth", "network-corrupt", "network-delay", "network-loss", "network-partition"],
    "Pod / container": ["container-kill", "pod-failure", "pod-kill"],
}
GROUP_OF = {fault: group for group, faults in GROUPS.items() for fault in faults}


def group(dataset: str, faults: pd.Series) -> pd.Series:
    return faults.map(GROUP_OF) if dataset.upper() == "RCABENCH" else faults


TITLES = {"RE2-OB": "RE2-OB", "RE2-TT": "RE2-TT", "RCABENCH": "Fang et al.-TT"}


def ours_per_fault(root: Path, dataset: str) -> pd.Series:
    runs = sorted(r for r in (root / dataset / "trace_pagerank").glob("*_cv3_*") if (r / "repeats_avg_eval_details.csv").is_file())
    d = pd.concat([pd.read_csv(f).query("Phase == 'test'") for f in runs[-1].glob("*_fold*/evaluation_details.csv")])
    d["w"] = d[METRIC] * d["Samples"]
    g = d.groupby(group(dataset, d["Fault Type"]))
    return g["w"].sum() / g["Samples"].sum()


def baseline_per_fault(campaign: Path, dataset: str, method: str, kept: set):
    files = sorted(glob.glob(str(campaign / dataset / method / "*" / "repeats_evaluation_details.csv")))
    if not files:
        return None
    d = pd.read_csv(files[-1])
    key = d["run"].astype(str) if dataset == "RCABench" else d["service"] + "_" + d["fault"] + "/" + d["run"].astype(str)
    d = d[key.isin(kept)]
    return d.groupby(group(dataset, d["fault"]))[METRIC].mean()


# Panel sizes in inches: three panels fit side by side across an IEEE double
# column (7.16 in) with one shared legend (<prefix>_legend.pdf).
AXES_RECT = (0.25, 0.2, 0.5, 0.545)  # left, bottom, width, height (fractions of the panel)
SIZES = {"RE2-OB": (2.4, 2.2), "RE2-TT": (2.4, 2.2), "RCABENCH": (2.4, 2.2)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--campaign", type=Path, default=Path("outputs/splitrca-baselines/rca_campaigns/20260928_184018_rca"))
    p.add_argument("--out", type=Path, required=True, help="prefix; writes <prefix>_<dataset>.pdf/.png")
    a = p.parse_args()

    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    handles = {}
    for ds, bdir in DATASETS.items():
        kept = kept_cases(ds)
        series = {"SplitRCA (original)": ours_per_fault(Path("outputs"), ds), "SplitRCA (centralized)": ours_per_fault(Path("outputs/centralized"), ds)}
        for key, label in BASELINES.items():
            series[label] = baseline_per_fault(a.campaign, bdir, key, kept)
        faults = list(series["SplitRCA (original)"].index) if ds != "RCABENCH" else list(GROUPS)
        angles = np.linspace(0, 2 * np.pi, len(faults), endpoint=False)
        closed = np.append(angles, angles[0])

        fig = plt.figure(figsize=SIZES[ds])
        ax = fig.add_axes(AXES_RECT, projection="polar")  # same rect in every panel so the circles line up
        for name, s in series.items():
            if s is None:
                continue
            v = s.reindex(faults).to_numpy()
            ls, marker, ms, filled = STYLES[name]
            ax.plot(
                closed, np.append(v, v[0]), color=COLORS[name], lw=1.0, ls=ls, marker=marker, ms=ms * 0.6,
                mfc=COLORS[name] if filled else "none", mew=0.9, label=name,
            )
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles)
        ax.set_xticklabels([f.replace(" / ", "/\n").replace("HTTP ", "HTTP\n") for f in faults], fontsize=7)
        ax.tick_params(axis="x", pad=6)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.5", "0.75", "1"], fontsize=5.5, color="#52514e")
        ax.set_rlabel_position(180 / len(faults))
        ax.grid(color="#dddddd", lw=0.6)
        fig.text(0.5, 0.985, TITLES[ds], ha="center", va="top", fontsize=8.5)  # fixed height in every panel
        handles[ds] = ax.get_legend_handles_labels()
        out = a.out.parent / f"{a.out.name}_{ds}"
        fig.savefig(out.with_suffix(".pdf"))
        fig.savefig(out.with_suffix(".png"), dpi=300)

    # One shared legend (all five methods, taken from the panel that has them).
    fig = plt.figure(figsize=(7.16, 0.3))
    fig.legend(*handles["RE2-OB"], loc="center", ncol=5, frameon=False, fontsize=7.5, columnspacing=1.2, handlelength=2.2)
    legend_out = a.out.parent / f"{a.out.name}_legend"
    fig.savefig(legend_out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(legend_out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
