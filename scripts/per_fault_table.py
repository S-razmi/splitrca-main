#!/usr/bin/env python3
"""Per-fault oracle RCA comparison of SplitRCA (original/centralized), Eadro, BARO, TORAI.

Same runs and case filter as scripts/rca_comparison_table.py. Writes a CSV with
all metrics per fault and a Markdown file with one table per dataset and metric
(best method per row in bold).

python scripts/per_fault_table.py --out outputs/per_fault
"""

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.rca_comparison_table import BASELINES, DATASETS, METRICS, kept_cases  # noqa: E402

METHODS = ["SplitRCA (original)", "SplitRCA (centralized)", "Eadro", "BARO", "TORAI"]
TITLES = {"RE2-OB": "RE2-OB", "RE2-TT": "RE2-TT", "RCABENCH": "Fang et al.-TT"}


def ours(root: Path, dataset: str) -> pd.DataFrame:
    """Per fault: Samples-weighted metrics over the test rows of all folds, and case count."""
    runs = sorted(r for r in (root / dataset / "trace_pagerank").glob("*_cv3_*") if (r / "repeats_avg_eval_details.csv").is_file())
    d = pd.concat([pd.read_csv(f).query("Phase == 'test'") for f in runs[-1].glob("*_fold*/evaluation_details.csv")])
    samples = d.groupby("Fault Type")["Samples"].sum()
    out = pd.DataFrame({m: (d[m] * d["Samples"]).groupby(d["Fault Type"]).sum() / samples for m in METRICS})
    out["n"] = samples
    return out


def baseline(campaign: Path, dataset: str, method: str, kept: set):
    files = sorted(glob.glob(str(campaign / dataset / method / "*" / "repeats_evaluation_details.csv")))
    if not files:
        return None
    d = pd.read_csv(files[-1])
    key = d["run"].astype(str) if dataset == "RCABench" else d["service"] + "_" + d["fault"] + "/" + d["run"].astype(str)
    return d[key.isin(kept)].groupby("fault")[METRICS].mean()


def collect(campaign: Path) -> pd.DataFrame:
    rows = []
    for ds, bdir in DATASETS.items():
        kept = kept_cases(ds)
        res = {"SplitRCA (original)": ours(Path("outputs"), ds), "SplitRCA (centralized)": ours(Path("outputs/centralized"), ds)}
        for key, label in BASELINES.items():
            res[label] = baseline(campaign, bdir, key, kept)
        n = res["SplitRCA (original)"]["n"]
        for method, r in res.items():
            if r is None:
                continue
            for fault in n.index:
                rows.append({"dataset": ds, "fault": fault, "n": int(n[fault]), "method": method, **{m: r.loc[fault, m] for m in METRICS}})
            # overall row, weighted by cases per fault
            rows.append({"dataset": ds, "fault": "Overall", "n": int(n.sum()), "method": method, **{m: (r.loc[n.index, m] * n).sum() / n.sum() for m in METRICS}})
    return pd.DataFrame(rows)


def markdown(df: pd.DataFrame) -> str:
    text = "# Per-fault oracle RCA comparison\n\n$n$ = cases per fault; best method per row in **bold**; `--` = not available (Eadro did not finish on Fang et al.-TT).\n\n"
    for ds in DATASETS:
        d = df[df["dataset"] == ds]
        faults = [f for f in d["fault"].unique() if f != "Overall"] + ["Overall"]
        for metric in METRICS:
            text += f"## {TITLES[ds]}: {metric}\n\n| Fault | n | " + " | ".join(METHODS) + " |\n|:--|--:|" + "--:|" * len(METHODS) + "\n"
            for fault in faults:
                sel = d[d["fault"] == fault].set_index("method")
                best = sel[metric].max()
                cells = ["--" if m not in sel.index else (f"**{sel.loc[m, metric]:.2f}**" if sel.loc[m, metric] == best else f"{sel.loc[m, metric]:.2f}") for m in METHODS]
                name = f"**{fault}**" if fault == "Overall" else fault
                text += f"| {name} | {int(sel['n'].iloc[0])} | " + " | ".join(cells) + " |\n"
            text += "\n"
    return text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--campaign", type=Path, default=Path("outputs/splitrca-baselines/rca_campaigns/20260928_184018_rca"))
    p.add_argument("--out", type=Path, required=True, help="prefix; writes <prefix>.csv and <prefix>.md")
    a = p.parse_args()

    df = collect(a.campaign)
    df.to_csv(a.out.with_suffix(".csv"), index=False)
    text = markdown(df)
    a.out.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
