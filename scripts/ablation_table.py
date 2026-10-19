#!/usr/bin/env python3
"""LaTeX ablation table from the finished runs of configs/ablation.yaml.

Per run (seed x cross-validation fold), every metric is macro-averaged over the
datasets (equal weight per dataset); the table reports mean +- std (ddof=1) over
the runs. Metrics per fold and dataset:
  AD F1, delay     test_summary.csv (delay: steps x the dataset's input_freq)
  RCA Avg@5        test_summary.csv
  AC@5             evaluation_details.csv test rows, Samples-weighted
  Latency Avg@5    same, over latency faults only (fault type name contains
                   "delay" or "latency": the faults that propagate as slower
                   calls along the call graph, where trace topology matters)
A second table (<out>_faults.tex) lists Avg@5 per latency fault type and
dataset for the model with and without trace PageRank. It pools the CV folds
within each seed, then reports mean +- sample std over the five seeds.
A variant not run on a dataset because it is identical there to another
variant (e.g. uniform edges = no latency on RCABench) takes that variant's
runs; the script checks that both resolve to the same overrides.

python scripts/ablation_table.py --root outputs/ablation_study_tpr \
    --out outputs/ablation_study_tpr/reports/ablation_table.tex
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ablation_experiments import load_experiments  # noqa: E402
from utils.utils import freq_to_seconds  # noqa: E402

# Row order, LaTeX label, group (None = the full method).
VARIANTS = [
    ("full_pipeline", r"Full \textsc{SplitRCA}", None),
    ("tpr_node_scores_only", r"w/o trace PageRank", "RCA"),
    ("tpr_no_backward_edges", r"w/o backward edges", "RCA"),
    ("tpr_no_latency", r"w/o latency weight", "RCA"),
    ("no_warmup", r"w/o warm-up", "Detect."),
]
# (column, header, higher is better)
COLUMNS = [
    ("f1", r"\textbf{AD F1 $\uparrow$}", True),
    ("delay_sec", r"\textbf{Delay (s) $\downarrow$}", False),
    ("avg5", r"\textbf{RCA Avg@5 $\uparrow$}", True),
    ("ac5", r"\textbf{AC@5 $\uparrow$}", True),
    ("lat_avg5", r"\textbf{Avg@5 latency faults $\uparrow$}", True),
]
DECIMALS = 3
# Fault types that inject latency; chosen by name, not by result.
LATENCY_FAULT = re.compile(r"delay|latency")
DATASET_LABEL = {"RE2-OB": "RCAEval-OB", "RE2-TT": "RCAEval-TT", "RCABENCH": "Fang-TT"}


def latest_complete_run(variant_dir: Path) -> Path:
    runs = sorted(
        r
        for r in variant_dir.iterdir()
        if r.is_dir() and (r / "repeats_avg_eval_details.csv").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"No completed run under {variant_dir}")
    return runs[-1]


def fold_metrics(fold_dir: Path, step_sec: int) -> dict:
    summary = pd.read_csv(fold_dir / "test_summary.csv")
    summary = summary[summary["round"] == "test"]
    if len(summary) != 1:
        raise ValueError(f"{fold_dir}: expected one test summary row")
    summary = summary.iloc[0]
    details = pd.read_csv(fold_dir / "evaluation_details.csv")
    details = details[details["Phase"] == "test"]
    if details.empty:
        raise ValueError(f"{fold_dir}: no test rows in evaluation_details.csv")
    weights = details["Samples"].astype(float)
    ac5 = float((details["AC@5"].astype(float) * weights).sum() / weights.sum())
    avg5_check = float((details["Avg@5"].astype(float) * weights).sum() / weights.sum())
    if abs(avg5_check - float(summary["test_avg5"])) > 0.01:
        raise ValueError(
            f"{fold_dir}: Samples-weighted Avg@5 {avg5_check:.4f} does not match "
            f"test_avg5 {float(summary['test_avg5']):.4f}; AC@5 pooling is wrong"
        )
    latency = details[details["Fault Type"].str.contains(LATENCY_FAULT)]
    if latency.empty:
        raise ValueError(f"{fold_dir}: no latency fault in the test split")
    lat_weights = latency["Samples"].astype(float)
    lat_avg5 = float(
        (latency["Avg@5"].astype(float) * lat_weights).sum() / lat_weights.sum()
    )
    return {
        "f1": float(summary["test_ad_f1"]),
        "delay_sec": float(summary["test_avg_delay"]) * step_sec,
        "avg5": float(summary["test_avg5"]),
        "ac5": ac5,
        "lat_avg5": lat_avg5,
    }


def collect(root: Path, manifest: str) -> pd.DataFrame:
    with open(manifest) as f:
        dataset_configs = yaml.safe_load(f)["datasets"]
    step_sec = {}
    for dataset, config in dataset_configs.items():
        with open(config) as f:
            step_sec[dataset] = freq_to_seconds(yaml.safe_load(f)["input_freq"])

    experiments = {
        (e["dataset"], e["experiment_name"]): e for e in load_experiments(manifest)
    }
    rows = []
    fault_rows = []
    for name, _, _ in VARIANTS:
        for dataset in dataset_configs:
            exp = experiments.get((dataset, name))
            if exp is None:
                exp = identical_variant(experiments, dataset, name)
                print(f"  {dataset}/{name}: not run; identical to "
                      f"{exp['experiment_name']}, using its runs")
            run = latest_complete_run(
                root / exp["subsystem"] / dataset / exp["experiment_name"]
            )
            folds = sorted(d for d in run.iterdir() if d.is_dir())
            for fold_idx, fold_dir in enumerate(folds):
                seed_fold = re.search(r"_seed(?P<seed>\d+)_fold(?P<fold>\d+)$", fold_dir.name)
                if seed_fold is None:
                    raise ValueError(f"Cannot parse seed and fold from {fold_dir}")
                seed = int(seed_fold.group("seed"))
                cv_fold = int(seed_fold.group("fold"))
                rows.append(
                    {"variant": name, "dataset": dataset, "fold": fold_idx,
                     **fold_metrics(fold_dir, step_sec[dataset])}
                )
                details = pd.read_csv(fold_dir / "evaluation_details.csv")
                details = details[details["Phase"] == "test"]
                for _, r in details.iterrows():
                    fault_rows.append(
                        {"variant": name, "dataset": dataset,
                         "seed": seed, "cv_fold": cv_fold,
                         "fault": r["Fault Type"], "samples": float(r["Samples"]),
                         "avg5": float(r["Avg@5"])}
                    )
    return pd.DataFrame(rows), pd.DataFrame(fault_rows)


def identical_variant(experiments: dict, dataset: str, name: str) -> dict:
    """The variant run on `dataset` whose overrides equal what `name` would use."""
    template = next(e for (d, n), e in experiments.items() if n == name)
    wanted = {
        k: v for k, v in template["overrides"].items()
        if k in ("use_trace_pagerank", "tpr_alpha", "tpr_backward_weight", "tpr_weighting")
    }
    matches = [
        e for (d, n), e in experiments.items()
        if d == dataset and all(e["overrides"].get(k) == v for k, v in wanted.items())
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{name} was not run on {dataset} and {len(matches)} run variants "
            f"match its trace-PageRank settings {wanted}"
        )
    return matches[0]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.groupby(["variant", "fold"])["dataset"].nunique()
    if counts.nunique() != 1:
        raise ValueError("Every (variant, fold) needs the same number of datasets")
    per_fold = df.groupby(["variant", "fold"])[[c for c, _, _ in COLUMNS]].mean()
    mean = per_fold.groupby("variant").mean()
    std = per_fold.groupby("variant").std(ddof=1)
    return mean.join(std, rsuffix="_std")


def to_latex(table: pd.DataFrame, n_datasets: int, n_folds: int) -> str:
    best = {}
    for col, _, higher in COLUMNS:
        rounded = table[col].round(DECIMALS)
        best[col] = rounded.max() if higher else rounded.min()

    def cell(variant, col):
        m = table.at[variant, col]
        s = table.at[variant, f"{col}_std"]
        mean = f"{m:.{DECIMALS}f}"
        if round(m, DECIMALS) == best[col]:
            mean = rf"\mathbf{{{mean}}}"
        return rf"${mean} {{\pm {s:.{DECIMALS}f}}}$"

    lines = [
        r"\begin{table}",
        r"\centering",
        r"\setlength{\extrarowheight}{0pt}",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\caption{Ablation study of the trace-PageRank RCA across RCA (Avg@5 and",
        r"AC@5), anomaly detection (F1), and wall-clock detection delay in seconds",
        rf"($\downarrow$). Each value is the mean $\pm$ std over the {n_folds} runs",
        rf"(5 seeds $\times$ 3 cross-validation folds) of the macro average over the",
        rf"{n_datasets} datasets.",
        r"The last column restricts Avg@5 to latency faults (injections named",
        r"\emph{delay} or \emph{latency}), which propagate as slower calls along",
        r"the call graph. The trace-PageRank variants change only the RCA ranking,",
        r"so their detection is identical to the full model; w/o warm-up lets alarms",
        r"fire from the first evaluable step of every run.}",
        r"\label{tab:ablation}",
        r"\Large",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{cl" + "c" * len(COLUMNS) + "}",
        r"\toprule",
        r"\rowcolor[rgb]{0.753,0.753,0.753}",
        r" & \textbf{Variant}",
    ]
    lines += [f" & {header}" for _, header, _ in COLUMNS[:-1]]
    lines.append(f" & {COLUMNS[-1][1]} \\\\")
    lines.append(r"\midrule")

    groups = []
    for name, label, group in VARIANTS:
        if groups and groups[-1][0] == group:
            groups[-1][1].append((name, label))
        else:
            groups.append((group, [(name, label)]))
    for g, (group, members) in enumerate(groups):
        if g > 0:
            lines.append(r"\midrule")
        for i, (name, label) in enumerate(members):
            prefix = " "
            if group is not None and i == 0:
                prefix = (rf"\multirow{{{len(members)}}}{{*}}"
                          rf"{{\rotatebox[origin=c]{{90}}{{\textit{{{group}}}}}}}")
            lines.append(f"{prefix}")
            lines.append(f" & {label}")
            cells = [cell(name, col) for col, _, _ in COLUMNS]
            lines += [f" & {c}" for c in cells[:-1]]
            lines.append(f" & {cells[-1]} \\\\")
            lines.append("")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    return "\n".join(lines)


def pooled_avg5(rows: pd.DataFrame) -> float:
    return float((rows["avg5"] * rows["samples"]).sum() / rows["samples"].sum())


def latency_fault_table(faults: pd.DataFrame) -> pd.DataFrame:
    """Per dataset: every latency fault type, then all remaining (non-latency)
    fault types pooled. Pool Avg@5 over CV folds within each seed, then report
    the mean and sample std over seeds for the model without and with trace
    PageRank. Delta std is computed from paired, per-seed differences."""
    rows = []
    for dataset in DATASET_LABEL:
        ds = faults[faults["dataset"] == dataset]
        if ds.empty:
            raise ValueError(f"No per-fault results for {dataset}")
        is_latency = ds["fault"].str.contains(LATENCY_FAULT)
        groups = [
            (fault, ds[ds["fault"] == fault])
            for fault in sorted(ds.loc[is_latency, "fault"].unique())
        ]
        if (~is_latency).any():
            groups.append(("other faults", ds[~is_latency]))
        for fault, g in groups:
            full = g[g["variant"] == "full_pipeline"]
            base = g[g["variant"] == "tpr_node_scores_only"]

            def by_seed(variant_rows: pd.DataFrame, variant: str) -> pd.DataFrame:
                if variant_rows.empty:
                    raise ValueError(f"{dataset}/{fault}: no rows for {variant}")
                grouped = variant_rows.groupby("seed", sort=True)
                pooled = grouped.apply(
                    lambda seed_rows: pooled_avg5(seed_rows),
                    include_groups=False,
                ).rename("avg5")
                cases = grouped["samples"].sum().rename("cases")
                result = pd.concat([pooled, cases], axis=1)
                if len(result) != 5:
                    raise ValueError(
                        f"{dataset}/{fault}/{variant}: expected 5 repeats, got {len(result)}"
                    )
                if result["cases"].nunique() != 1:
                    raise ValueError(
                        f"{dataset}/{fault}/{variant}: case count varies across repeats"
                    )
                return result

            full_seed = by_seed(full, "full_pipeline")
            base_seed = by_seed(base, "tpr_node_scores_only")
            if not full_seed.index.equals(base_seed.index):
                raise ValueError(f"{dataset}/{fault}: variants use different seeds")
            if not full_seed["cases"].equals(base_seed["cases"]):
                raise ValueError(f"{dataset}/{fault}: variants cover different cases")
            delta = full_seed["avg5"] - base_seed["avg5"]
            rows.append(
                {"dataset": dataset, "fault": fault,
                 "cases": int(full_seed["cases"].iloc[0]),
                 "base": float(base_seed["avg5"].mean()),
                 "base_std": float(base_seed["avg5"].std(ddof=1)),
                 "full": float(full_seed["avg5"].mean()),
                 "full_std": float(full_seed["avg5"].std(ddof=1)),
                 "delta": float(delta.mean()),
                 "delta_std": float(delta.std(ddof=1))}
            )
    return pd.DataFrame(rows)


def fault_latex(table: pd.DataFrame) -> str:
    def mean_std(mean, std):
        return rf"${mean:.{DECIMALS}f} \pm {std:.{DECIMALS}f}$"

    def delta(mean, std):
        text = rf"{mean:+.{DECIMALS}f} \pm {std:.{DECIMALS}f}"
        return rf"$\mathbf{{{text}}}$" if round(mean, DECIMALS) > 0 else rf"${text}$"

    lines = [
        r"\begin{table}",
        r"\centering",
        r"\caption{RCA Avg@5 per latency fault type (fault injections named",
        r"\emph{delay} or \emph{latency}), without and with trace PageRank. Values",
        r"are mean $\pm$ sample std over five repeats; within each repeat, results",
        r"are pooled over the cross-validation folds so every case is tested once. The last row",
        r"of each dataset pools all remaining (non-latency) fault types.}",
        r"\label{tab:ablation_latency}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Fault type} & \textbf{Cases}"
        r" & \textbf{w/o PageRank} & \textbf{Full} & \textbf{$\Delta$} \\",
    ]
    for d, (dataset, g) in enumerate(table.groupby("dataset", sort=False)):
        lines.append(r"\midrule")
        for i, r in enumerate(g.itertuples()):
            name = DATASET_LABEL[dataset] if i == 0 else ""
            if r.fault == "other faults":
                lines.append(r"\cmidrule{2-6}")
                fault = r"\textit{other faults}"
            else:
                fault = r.fault
            lines.append(
                f"{name} & {fault} & {r.cases} & {mean_std(r.base, r.base_std)}"
                f" & {mean_std(r.full, r.full_std)}"
                f" & {delta(r.delta, r.delta_std)} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/ablation_study_tpr")
    parser.add_argument("--manifest", default="configs/ablation.yaml")
    parser.add_argument("--out", default="outputs/ablation_study_tpr/reports/ablation_table.tex")
    args = parser.parse_args()

    df, faults = collect(Path(args.root), args.manifest)
    table = summarize(df)
    latex = to_latex(table, df["dataset"].nunique(), df["fold"].nunique())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex + "\n")
    df.to_csv(out.with_name("ablation_table_folds.csv"), index=False)
    fault_table = latency_fault_table(faults)
    fault_out = out.with_name(out.stem + "_faults.tex")
    fault_out.write_text(fault_latex(fault_table) + "\n")
    print(table.round(4).to_string())
    print()
    print(fault_table.round(3).to_string(index=False))
    print(f"\nLaTeX -> {out}\nLaTeX -> {fault_out}")


if __name__ == "__main__":
    main()
