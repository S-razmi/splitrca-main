#!/usr/bin/env python3
"""AD, oracle RCA and per-fault comparison of SplitRCA (LSTM) with the simple
forecaster baselines (baselines/forecast, raw telemetry): last value, moving
average, drift, EWMA, AR and z-score.

Every method: latest complete cv3 run, test rows of every fold's
evaluation_details.csv. AD: F1/Prec/Rec/MCC from TP/FN/FP/TN summed per fold,
mean +- std over folds. RCA: Samples-weighted over all folds.

python scripts/forecast_baseline_tables.py --out outputs/forecast_baselines/comparison
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = {"RE2-OB": "RE2-OB", "RE2-TT": "RE2-TT", "RCABENCH": "Fang et al.-TT"}
METHODS = {
    "SplitRCA (LSTM)": Path("outputs"),
    "SplitRCA (GRU)": Path("outputs/gru"),
    "Last value": Path("outputs/forecast_baselines/last_value"),
    "Moving average": Path("outputs/forecast_baselines/moving_average"),
    "Drift": Path("outputs/forecast_baselines/drift"),
    "EWMA": Path("outputs/forecast_baselines/ewma"),
    "AR": Path("outputs/forecast_baselines/ar"),
    "Z-score (normal data)": Path("outputs/forecast_baselines/zscore"),
    "Z-score, no AD warm-up": Path("outputs/forecast_baselines/zscore_no_ad_warmup"),
}
AD_METRICS = ["F1", "Prec", "Rec", "MCC"]
RCA_METRICS = ["AC@1", "AC@3", "AC@5", "Avg@5", "Avg@5 trig"]


def test_rows(root: Path, dataset: str) -> pd.DataFrame:
    """Test rows of every fold of the latest complete cv3 run, with a 'fold' column."""
    runs = sorted(
        r for r in (root / dataset / "trace_pagerank").glob("*_cv3_*")
        if (r / "repeats_avg_eval_details.csv").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"No completed cv3 run under {root / dataset}")
    files = sorted(runs[-1].glob("*_fold*/evaluation_details.csv"))
    if len(files) != 3:
        raise ValueError(f"Expected 3 folds in {runs[-1]}, found {len(files)}")
    return pd.concat(
        [pd.read_csv(f, na_values="-").query("Phase == 'test'").assign(fold=i) for i, f in enumerate(files)]
    )


def from_counts(tp, fn, fp, tn) -> dict:
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"F1": 2 * prec * rec / (prec + rec), "Prec": prec, "Rec": rec, "MCC": mcc}


def weighted(d: pd.DataFrame, metrics) -> dict:
    """Samples-weighted mean. Triggered metrics count an undetected run as 0: the row value
    (mean over detected runs, '-' when none) times the detected count Samples * Det Rate."""
    out = {}
    for m in metrics:
        if m.endswith("trig"):
            out[m] = (d[m].fillna(0.0) * d["Samples"] * d["Det Rate"]).sum() / d["Samples"].sum()
        else:
            out[m] = (d[m] * d["Samples"]).sum() / d["Samples"].sum()
    return out


TRIG = ["AC@1", "AC@3", "AC@5", "Avg@5"]


def triggered(d: pd.DataFrame) -> dict:
    """Triggered RCA: detection rate, AC@k / Avg@5 over the detected runs, and the same
    over all runs with every undetected run counted as a miss (end-to-end)."""
    detected = d["Samples"] * d["Det Rate"]
    out = {"Det Rate": detected.sum() / d["Samples"].sum()}
    for m in TRIG:
        hits = (d[f"{m} trig"].fillna(0.0) * detected).sum()  # '-' rows have no detected run
        out[m] = hits / detected.sum() if detected.sum() > 0 else np.nan
        out[f"{m} e2e"] = hits / d["Samples"].sum()
    return out


def fmt_table(rows: dict, cols, best_by_col=True) -> str:
    """Markdown table (rows: {name: {col: str/float}}); best float per column in bold."""
    best = {c: np.nanmax([v[c][0] for v in rows.values()]) for c in cols} if best_by_col else {}
    text = "| Method | " + " | ".join(cols) + " |\n|:--|" + "--:|" * len(cols) + "\n"
    for name, vals in rows.items():
        cells = []
        for c in cols:
            mean, txt = vals[c]
            if np.isnan(mean):
                cells.append("--")  # triggered RCA: no fault of this type detected
                continue
            cells.append(f"**{txt}**" if best and np.isclose(mean, best[c]) else txt)
        text += f"| {name} | " + " | ".join(cells) + " |\n"
    return text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, help="prefix; writes <prefix>.md, <prefix>_per_fault.md/.csv and <prefix>_triggered.md/.csv")
    a = p.parse_args()

    data = {(m, ds): test_rows(root, ds) for m, root in METHODS.items() for ds in DATASETS}

    text = "# SplitRCA (LSTM) vs. simple forecasters (raw telemetry)\n\nTest split, 3 CV folds. Best per column in **bold**.\n\n"
    text += "## Anomaly detection (per time step, mean ± std over folds)\n\n"
    for ds, title in DATASETS.items():
        rows = {}
        for m in METHODS:
            d = data[(m, ds)]
            folds = [from_counts(*[g[c].sum() for c in ["TP", "FN", "FP", "TN"]]) for _, g in d.groupby("fold")]
            vals = {k: np.array([f[k] for f in folds]) for k in AD_METRICS}
            rows[m] = {k: (v.mean(), f"{v.mean():.3f} ± {v.std(ddof=1):.3f}") for k, v in vals.items()}
        text += f"### {title}\n\n" + fmt_table(rows, AD_METRICS) + "\n"

    text += "## Root-cause localization (oracle onset; Avg@5 trig = triggered onset, undetected runs count as 0)\n\n"
    for ds, title in DATASETS.items():
        rows = {m: {k: (v, f"{v:.3f}") for k, v in weighted(data[(m, ds)], RCA_METRICS).items()} for m in METHODS}
        text += f"### {title}\n\n" + fmt_table(rows, RCA_METRICS) + "\n"

    # Per fault type: AD F1 (pooled counts over folds) and oracle RCA AC@1 / Avg@5.
    per_fault = []
    for (m, ds), d in data.items():
        for fault, g in list(d.groupby("Fault Type")) + [("Overall", d)]:
            ad = from_counts(*[g[c].sum() for c in ["TP", "FN", "FP", "TN"]])
            per_fault.append({"dataset": ds, "fault": fault, "n": int(g["Samples"].sum()), "method": m,
                              **ad, **weighted(g, RCA_METRICS)})
    pf = pd.DataFrame(per_fault)
    text += "## Per fault type (AD F1 pooled over folds; oracle RCA)\n\n"
    for ds, title in DATASETS.items():
        for metric in ["F1", "AC@1", "Avg@5"]:
            table = pf[pf["dataset"] == ds].pivot(index="fault", columns="method", values=metric)[list(METHODS)]
            table = table.loc[[f for f in table.index if f != "Overall"] + ["Overall"]]
            n = pf[(pf["dataset"] == ds) & (pf["method"] == "SplitRCA (LSTM)")].set_index("fault")["n"]
            text += f"### {title}: {metric}\n\n| Fault | n | " + " | ".join(METHODS) + " |\n|:--|--:|" + "--:|" * len(METHODS) + "\n"
            for fault, row in table.iterrows():
                best = row.max()
                cells = [f"**{v:.2f}**" if np.isclose(v, best) else f"{v:.2f}" for v in row]
                text += f"| {fault} | {n[fault]} | " + " | ".join(cells) + " |\n"
            text += "\n"

    # Full per-fault report: one table per (dataset, fault), every AD and RCA metric.
    pf_text = ("# Per-fault report: SplitRCA (LSTM) vs. simple forecasters (raw telemetry)\n\n"
               "Test split, pooled over the 3 CV folds (AD from summed TP/FN/FP/TN). Best per column "
               "in **bold**; -- = no fault of this type detected, so no triggered RCA.\n\n")
    for ds, title in DATASETS.items():
        pf_text += f"## {title}\n\n"
        d = pf[pf["dataset"] == ds]
        faults = [f for f in d["fault"].unique() if f != "Overall"] + ["Overall"]
        for fault in faults:
            sel = d[d["fault"] == fault].set_index("method")
            rows = {m: {k: (sel.loc[m, k], f"{sel.loc[m, k]:.3f}") for k in AD_METRICS + RCA_METRICS} for m in METHODS}
            pf_text += f"### {title}: {fault} (n = {int(sel['n'].iloc[0])})\n\n" + fmt_table(rows, AD_METRICS + RCA_METRICS) + "\n"

    # Triggered RCA: the window starts at the first alarm after injection minus rca_pre_trigger_sec.
    E2E = [f"{m} e2e" for m in TRIG]
    tr_text = ("# Triggered RCA: SplitRCA (LSTM) vs. simple forecasters (raw telemetry)\n\n"
               "Test split, pooled over the 3 CV folds. The RCA window starts at the first alarm after the "
               "injection minus rca_pre_trigger_sec. 'Detected runs': AC@k over the runs that were detected. "
               "'e2e': over all runs, an undetected run counts as a miss (= Det Rate x detected AC@k). "
               "Best per column in **bold**; -- = no run detected.\n\n## Overall\n\n")
    trig_rows = []
    for (m, ds), d in data.items():
        for fault, g in list(d.groupby("Fault Type")) + [("Overall", d)]:
            trig_rows.append({"dataset": ds, "fault": fault, "n": int(g["Samples"].sum()), "method": m, **triggered(g)})
    tr = pd.DataFrame(trig_rows)
    for ds, title in DATASETS.items():
        sel = tr[(tr["dataset"] == ds) & (tr["fault"] == "Overall")].set_index("method")
        rows = {m: {k: (sel.loc[m, k], f"{sel.loc[m, k]:.3f}") for k in ["Det Rate"] + TRIG + E2E} for m in METHODS}
        tr_text += f"### {title}\n\n" + fmt_table(rows, ["Det Rate"] + TRIG + E2E) + "\n"
    tr_text += "## Per fault type\n\n"
    for ds, title in DATASETS.items():
        d = tr[tr["dataset"] == ds]
        n = d[d["method"] == "SplitRCA (LSTM)"].set_index("fault")["n"]
        faults = [f for f in n.sort_values(ascending=False, kind="stable").index if f != "Overall"] + ["Overall"]
        for metric in ["Det Rate", "AC@1", "Avg@5", "AC@1 e2e", "Avg@5 e2e"]:
            tr_text += f"### {title}: {metric}\n\n| Fault | n | " + " | ".join(METHODS) + " |\n|:--|--:|" + "--:|" * len(METHODS) + "\n"
            for fault in faults:
                vals = d[d["fault"] == fault].set_index("method")[metric].reindex(list(METHODS))
                best = vals.max()
                cells = ["--" if pd.isna(v) else (f"**{v:.2f}**" if np.isclose(v, best) else f"{v:.2f}") for v in vals]
                tr_text += f"| {fault} | {n[fault]} | " + " | ".join(cells) + " |\n"
            tr_text += "\n"

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".md").write_text(text)
    (a.out.parent / f"{a.out.name}_per_fault.md").write_text(pf_text)
    (a.out.parent / f"{a.out.name}_triggered.md").write_text(tr_text)
    tr.to_csv(a.out.parent / f"{a.out.name}_triggered.csv", index=False)
    pf.to_csv(a.out.parent / f"{a.out.name}_per_fault.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
