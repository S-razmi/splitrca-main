#!/usr/bin/env python3
"""Markdown tables of the OFAT sensitivity study (finished runs of configs/sensitivity.yaml).

Table 1: every parameter at each tested value, per dataset: oracle Avg@5 and AD F1.
Table 2: spread (max - min over the tested values) per parameter and dataset.
Reads the runs the same way as scripts/plot_sensitivity.py.

python scripts/sensitivity_table.py --out outputs/sensitivity_table.md
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_sensitivity import DATASET_STYLE, collect  # noqa: E402

LEVELS = ["low", "mid", "base", "high"]


def fmt(value: float) -> str:
    return f"{value:g}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/sensitivity_study_tpr")
    p.add_argument("--manifest", default="configs/sensitivity.yaml")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    df = collect(Path(a.root), a.manifest)
    datasets = list(DATASET_STYLE)
    names = {"RE2-OB": "RE2-OB", "RE2-TT": "RE2-TT", "RCABENCH": "Fang et al.-TT"}
    labels = [names[d] for d in datasets]
    params = list(dict.fromkeys(df["param"]))

    text = "# Sensitivity analysis (one-factor-at-a-time)\n\n"
    text += "Each parameter is varied alone around its tuned (base) value; Avg@5 is oracle RCA, F1 is anomaly detection. Blank = level not run for that dataset.\n\n"
    text += "## Results per tested value\n\n| Parameter | Level | " + " | ".join(f"{l} value | {l} Avg@5 | {l} F1" for l in labels) + " |\n"
    text += "|:--|:--|" + "--:|" * (3 * len(datasets)) + "\n"
    for param in params:
        for level in LEVELS:
            cells, present = [], False
            for ds in datasets:
                r = df[(df["dataset"] == ds) & (df["param"] == param) & (df["scale_label"] == level)]
                if r.empty:
                    cells += ["", "", ""]
                    continue
                present = True
                r = r.iloc[0]
                cells += [fmt(r["value"]), f"{r['test_avg5']:.3f}", f"{r['test_ad_f1']:.3f}"]
            if present:
                text += f"| {param if level == 'low' else ''} | {level}{' (tuned)' if level == 'base' else ''} | " + " | ".join(cells) + " |\n"

    text += "\n## Spread (max - min over the tested values)\n\n| Parameter | " + " | ".join(f"{l} Avg@5 | {l} F1" for l in labels) + " |\n"
    text += "|:--|" + "--:|" * (2 * len(datasets)) + "\n"
    for param in params:
        cells = []
        for ds in datasets:
            r = df[(df["dataset"] == ds) & (df["param"] == param)]
            cells += [f"{r['test_avg5'].max() - r['test_avg5'].min():.3f}", f"{r['test_ad_f1'].max() - r['test_ad_f1'].min():.3f}"]
        text += f"| {param} | " + " | ".join(cells) + " |\n"

    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
