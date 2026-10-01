#!/usr/bin/env python3
"""Oracle-RCA comparison table per dataset: SplitRCA, Centralized, Eadro, BARO, TORAI.

SplitRCA/Centralized: latest complete cv3 run, test rows of every fold's
evaluation_details.csv, Samples-weighted. Baselines: case-level
repeats_evaluation_details.csv of the RCA campaign, restricted to the cases
SplitRCA preprocessed (missing run -> n/a).

python scripts/rca_comparison_table.py --out outputs/rca_comparison.md --tex outputs/rca_comparison.tex
"""

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ["AC@1", "AC@3", "AC@5", "Avg@5"]
DATASETS = {"RE2-OB": "RE2-OB", "RE2-TT": "RE2-TT", "RCABENCH": "RCABench"}  # ours -> baseline dir
LABELS = {"RE2-OB": "RE2-OB", "RE2-TT": "RE2-TT", "RCABENCH": r"Fang \textit{et al.}-TT"}
BASELINES = {"eadro": "Eadro", "baro": "BARO", "torai": "TORAI"}


def ours(root: Path, dataset: str) -> tuple[dict, int]:
    runs = sorted(
        r for r in (root / dataset / "trace_pagerank").glob("*_cv3_*")
        if (r / "repeats_avg_eval_details.csv").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"No completed cv3 run under {root / dataset}")
    rows = []
    for f in sorted(runs[-1].glob("*_fold*/evaluation_details.csv")):
        d = pd.read_csv(f)
        rows.append(d[d["Phase"] == "test"])
    d = pd.concat(rows)
    w = d["Samples"]
    return {m: (d[m] * w).sum() / w.sum() for m in METRICS}, int(w.sum())


def kept_cases(dataset: str) -> set:
    """Case keys SplitRCA preprocessed: event ids (RCABench) or service_fault/run (RE2)."""
    if dataset == "RCABENCH":
        manifest = json.load(open("processed_data/RCABENCH/RCABENCH/dataset_manifest.json"))
        return {str(c["event_id"]) for c in manifest["cases"]}
    root = Path("processed_data/RE2") / dataset
    return {f"{p.parent.name}/{p.name}" for p in root.glob("*/*") if p.is_dir()}


def baseline(campaign: Path, dataset: str, method: str, kept: set):
    runs = sorted((campaign / dataset / method).glob("*/repeats_evaluation_details.csv"))
    if not runs:
        return None
    d = pd.read_csv(runs[-1])
    key = d["run"].astype(str) if dataset == "RCABench" else d["service"] + "_" + d["fault"] + "/" + d["run"].astype(str)
    d = d[key.isin(kept)]
    return {m: d[m].mean() for m in METRICS}, len(d)


def latex(all_results: dict) -> str:
    """One booktabs table: dataset column groups, best value per column in bold."""
    labels = list(next(iter(all_results.values())))
    n = len(METRICS)
    head = " & ".join(rf"\multicolumn{{{n}}}{{c}}{{\textbf{{{DATASETS[ds]}}}}}" for ds in all_results)
    rules = " ".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(all_results)))
    sub = " & ".join(" & ".join(METRICS) for _ in all_results)
    best = {(ds, m): max(r[0][m] for r in res.values() if r) for ds, res in all_results.items() for m in METRICS}
    lines = []
    for label in labels:
        cells = []
        for ds, res in all_results.items():
            for m in METRICS:
                if res[label] is None:
                    cells.append("--")
                    continue
                v = f"{res[label][0][m]:.3f}"
                cells.append(rf"\textbf{{{v}}}" if res[label][0][m] == best[(ds, m)] else v)
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Oracle root-cause localization (AC@$k$ and Avg@5, higher is better). Best per column in bold. -- : Eadro did not finish on Fang \textit{et al.}-TT after 24 hours of running, so its output could not be measured.}",
            r"\label{tab:rca_comparison}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{l" + "c" * (n * len(all_results)) + "}",
            r"\toprule",
            rf"\textbf{{Method}} & {head} \\",
            rules,
            rf" & {sub} \\",
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--campaign", type=Path, default=Path("outputs/splitrca-baselines/rca_campaigns/20260928_184018_rca"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tex", type=Path, required=True)
    a = p.parse_args()

    text = ""
    all_results = {}
    for ds, bdir in DATASETS.items():
        results = {
            "SplitRCA (original)": ours(Path("outputs"), ds),
            "SplitRCA (centralized)": ours(Path("outputs/centralized"), ds),
        }
        kept = kept_cases(ds)
        for key, label in BASELINES.items():
            results[label] = baseline(a.campaign, bdir, key, kept)
        all_results[ds] = results
        table = pd.DataFrame(
            {
                name: ({**{m: f"{r[0][m]:.3f}" for m in METRICS}, "Cases": r[1]} if r else {**{m: "n/a" for m in METRICS}, "Cases": "n/a"})
                for name, r in results.items()
            }
        ).T
        text += f"### {LABELS[ds].replace(chr(92) + 'textit{et al.}', 'et al.')}\n\n{table.to_markdown()}\n\n"
    a.out.write_text(text)
    a.tex.write_text(latex(all_results))
    print(text)


if __name__ == "__main__":
    main()
