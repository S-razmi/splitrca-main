#!/usr/bin/env python3
"""LaTeX anomaly-detection table: SplitRCA (original), SplitRCA (centralized), Eadro.

F1, precision, recall and MCC per cross-validation fold from the TP/FN/FP/TN
counts summed over the fold's test cases (SplitRCA: time steps; Eadro: 10-step
chunks). Mean +- std (ddof=1) over the 3 folds.

python scripts/ad_table.py --out outputs/ad_table.tex
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# key -> (header, -, baseline campaign dir name)
DATASETS = {
    "RE2-OB": ("OB", None, "RE2-OB"),
    "RE2-TT": ("TT", None, "RE2-TT"),
    "RCABENCH": (r"Fang \textit{et al.}-TT", None, "RCABench"),
}
GREEN = "0.827,0.945,0.875"
GREY = "0.816,0.816,0.816"


METRICS = ["F1", "Prec", "Rec", "MCC"]
HEADERS = [r"F1$\uparrow$", r"Prec$\uparrow$", r"Rec$\uparrow$", r"MCC$\uparrow$"]


def from_counts(tp, fn, fp, tn) -> dict:
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"F1": 2 * prec * rec / (prec + rec), "Prec": prec, "Rec": rec, "MCC": mcc}


def splitrca_folds(root: Path, dataset: str) -> dict:
    """Per-fold metrics from the TP/FN/FP/TN counts summed over the test rows."""
    runs = sorted(r for r in (root / dataset / "trace_pagerank").glob("*_cv3_*") if (r / "repeats_avg_eval_details.csv").is_file())
    folds = []
    for f in sorted(runs[-1].glob("*_fold*/evaluation_details.csv")):
        d = pd.read_csv(f)
        d = d[d["Phase"] == "test"]
        folds.append(from_counts(*[d[c].sum() for c in ["TP", "FN", "FP", "TN"]]))
    return {m: np.array([f[m] for f in folds]) for m in METRICS}


def eadro_folds(campaign: Path, dataset: str):
    """Chunk-level metrics per fold from the chunk counts summed over the fold's cases."""
    files = sorted((campaign / dataset / "eadro").glob("*/repeats_evaluation_details.csv"))
    if not files:
        return None
    d = pd.read_csv(files[-1])
    folds = [from_counts(*[g[c].sum() for c in ["chunk_tp", "chunk_fn", "chunk_fp", "chunk_tn"]]) for _, g in d.groupby("fold")]
    return {m: np.array([f[m] for f in folds]) for m in METRICS}


def cell(values, best, decimals=2):
    if values is None:
        return "--"
    m, s = values.mean(), values.std(ddof=1)
    txt = f"{m:.{decimals}f}"
    if m == best:
        txt = rf"\textbf{{{txt}}}"
    return rf"{txt}{{\scriptsize$\pm${s:.{decimals}f}}}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--campaign", type=Path, default=Path("outputs/splitrca-baselines/rca_campaigns/20260928_184018_rca"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    methods = {"Eadro": {}, r"\textsc{SplitRCA} (centralized)": {}, r"\textsc{SplitRCA} (original)": {}}
    for ds, (_, _, bdir) in DATASETS.items():
        methods["Eadro"][ds] = eadro_folds(a.campaign, bdir)
        methods[r"\textsc{SplitRCA} (centralized)"][ds] = splitrca_folds(Path("outputs/centralized"), ds)
        methods[r"\textsc{SplitRCA} (original)"][ds] = splitrca_folds(Path("outputs"), ds)

    best = {(ds, m): max(r[ds][m].mean() for r in methods.values() if r[ds] is not None) for ds in DATASETS for m in METRICS}
    body = []
    for ds, (header, _, _) in DATASETS.items():
        body.append(rf"\rowcolor[rgb]{{{GREY}}}" + "\n" + rf"\multicolumn{{5}}{{l}}{{\textbf{{{header}}}}} \\")
        for name, res in methods.items():
            green = name.endswith("(original)")
            cells = [cell(res[ds][m] if res[ds] else None, best[(ds, m)]) for m in METRICS]
            color = rf"\rowcolor[rgb]{{{GREEN}}}" + "\n" if green else ""
            label = rf"\textbf{{{name}}}" if green else name
            body.append(f"{color}{label} & " + " & ".join(cells) + r" \\")

    tex = rf"""\begin{{table}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\caption{{Anomaly detection performance (mean $\pm$ std over the 3 cross-validation folds): F1, precision, recall and MCC (all $\uparrow$). SplitRCA is evaluated per time step; Eadro is evaluated per 10-step chunk. Eadro did not finish on Fang \textit{{et al.}}-TT after 24 hours of running.}}
\label{{tab:ad}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrr}}
\toprule
\rowcolor[rgb]{{{GREY}}}
Method & F1$\uparrow$ & Prec$\uparrow$ & Rec$\uparrow$ & MCC$\uparrow$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
}
\end{table}
"""
    a.out.write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
