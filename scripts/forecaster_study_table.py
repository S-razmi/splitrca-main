#!/usr/bin/env python3
"""Tables of scripts/forecaster_study.py: one per data group, one row per variant, test split.

AD (per time step): TP/FN/FP/TN summed over all folds. Det / FA rate and RCA: weighted by the
number of test runs. 'e2e' = triggered RCA over all runs, an undetected run counts as a miss.

    python scripts/forecaster_study_table.py --root outputs/forecaster_study --out outputs/forecaster_study/comparison
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["F1", "Prec", "Rec", "Det", "FA", "Delay", "AC@1", "AC@3", "AC@5", "Avg@5",
        "AC@1 e2e", "Avg@5 e2e", "results", "sec/fold"]


def variant_row(variant_dir):
    """Metrics of one variant pooled over its folds and datasets."""
    metrics = [json.loads(f.read_text()) for f in sorted(variant_dir.glob("fold*/metrics_*.json"))]
    details = pd.concat(pd.read_csv(f) for f in sorted(variant_dir.glob("fold*/evaluation_details.csv")))
    if set(details["Phase"]) != {"test"}:
        raise ValueError(f"{variant_dir}: expected test rows only")
    tp, fn, fp = details["TP"].sum(), details["FN"].sum(), details["FP"].sum()
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    n = np.array([m["n_test"] for m in metrics], dtype=float)
    det = np.array([m["det_rate"] for m in metrics])

    def mean(values):
        return float((np.array(values) * n).sum() / n.sum())

    def e2e(values):  # triggered accuracy is over the detected runs; nan when none was detected
        return float((np.nan_to_num(np.array(values, dtype=float)) * n * det).sum() / n.sum())

    folds = len({m["fold"] for m in metrics})
    return {
        "F1": 2 * prec * rec / (prec + rec), "Prec": prec, "Rec": rec,
        "Det": mean(det), "FA": mean([m["fa_rate"] for m in metrics]),
        "Delay": float((np.array([m["avg_delay_steps"] for m in metrics]) * n * det).sum() / (n * det).sum()),
        "AC@1": mean([m["rca_acc"][0] for m in metrics]),
        "AC@3": mean([m["rca_acc"][2] for m in metrics]),
        "AC@5": mean([m["rca_acc"][4] for m in metrics]),
        "Avg@5": mean([m["rca_avg5"] for m in metrics]),
        "AC@1 e2e": e2e([m["trig_acc"][0] for m in metrics]),
        "Avg@5 e2e": e2e([m["trig_avg5"] for m in metrics]),
        "results": len(metrics),
        "sec/fold": sum(m["fit_seconds"] + m["eval_seconds"] for m in metrics) / folds,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="prefix; writes <prefix>.md and <prefix>.csv")
    a = p.parse_args()

    rows = []
    for group in sorted(d for d in a.root.iterdir() if d.is_dir()):
        for variant_dir in sorted(d for d in group.iterdir() if d.is_dir()):
            rows.append({"group": group.name, "variant": variant_dir.name, **variant_row(variant_dir)})
    table = pd.DataFrame(rows)

    text = "# Training-free forecasters vs. the LSTM (test split, all CV folds)\n\n"
    for group, g in table.groupby("group", sort=False):
        g = g.sort_values("Avg@5 e2e", ascending=False)
        text += f"## {group}\n\n| Variant | " + " | ".join(COLS) + " |\n|:--|" + "--:|" * len(COLS) + "\n"
        for _, r in g.iterrows():
            cells = [f"{r[c]:.0f}" if c in ("results", "sec/fold") else
                     f"{r[c]:.1f}" if c == "Delay" else f"{r[c]:.3f}" for c in COLS]
            text += f"| {r['variant']} | " + " | ".join(cells) + " |\n"
        text += "\n"
    a.out.with_suffix(".md").write_text(text)
    table.to_csv(a.out.with_suffix(".csv"), index=False)
    print(text)


if __name__ == "__main__":
    main()
