#!/usr/bin/env python3
"""Combine AD baseline summaries with centralized SplitRCA results.

Stochastic methods are reported as mean +/- sample standard deviation over
five seeds. Deterministic methods (Seeds=1) are reported as a single value.
For centralized SplitRCA, the three CV folds are pooled within each seed
before computing the five-seed mean and standard deviation.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = {
    "RE2-OB": ("RE2-OB", "RE-OB"),
    "RE2-TT": ("RE2-TT", "RE-TT"),
    "RCABENCH": ("RCABench", "Fang-TT"),
}
SPLITRCA_METHODS = ["SplitRCA (centralized)", "SplitRCA (original)"]
TOP_BASELINE_COUNT = 4
METRICS = {
    "F1": "ad_f1",
    "Prec": "ad_precision",
    "Rec": "ad_recall",
    "MCC": "ad_mcc",
}
SUMMARY_RE = re.compile(
    r"^(?P<mean>-?[0-9]+(?:\.[0-9]+)?) \+/- (?P<std>[0-9]+(?:\.[0-9]+)?)$"
)
RUN_RE = re.compile(r"^\d{8}_\d{6}_seed(?P<seed>\d+)_fold(?P<fold>\d+)$")


def parse_summary_cell(value: object, source: Path, column: str) -> tuple[float, float]:
    match = SUMMARY_RE.fullmatch(str(value))
    if match is None:
        raise ValueError(f"{source}: invalid {column} summary value {value!r}")
    return float(match["mean"]), float(match["std"])


def find_summary(root: Path, summary_dataset: str) -> Path:
    matches = sorted(root.rglob(f"{summary_dataset}/ad_summary/ad_summary.csv"))
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one {summary_dataset} ad_summary.csv below {root}, "
            f"found {len(matches)}: {matches}"
        )
    return matches[0]


def load_baselines(summary_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for dataset, (summary_dataset, _) in DATASETS.items():
        path = find_summary(summary_root, summary_dataset)
        frame = pd.read_csv(path)
        required = {"Method", "Fault", "Cases/seed", "Seeds", *METRICS.values()}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        overall = frame[frame["Fault"] == "OVERALL"]
        if overall.empty:
            raise ValueError(f"{path}: no OVERALL rows")
        if overall["Method"].duplicated().any():
            duplicated = sorted(overall.loc[overall["Method"].duplicated(), "Method"])
            raise ValueError(f"{path}: duplicate OVERALL methods {duplicated}")
        for _, row in overall.iterrows():
            seeds = int(row["Seeds"])
            if seeds not in {1, 5}:
                raise ValueError(
                    f"{path}: {row['Method']} declares {seeds} seeds; expected 1 or 5"
                )
            record: dict[str, object] = {
                "dataset": dataset,
                "method": str(row["Method"]),
                "cases": int(row["Cases/seed"]),
                "repeats": seeds,
                "deterministic": seeds == 1,
            }
            for metric, column in METRICS.items():
                mean, std = parse_summary_cell(row[column], path, column)
                if seeds == 1 and std != 0.0:
                    raise ValueError(
                        f"{path}: deterministic {row['Method']} has nonzero {column} std"
                    )
                record[f"{metric}_mean"] = mean
                record[f"{metric}_std"] = std
            records.append(record)
    return records


def metrics_from_counts(tp: float, fn: float, fp: float, tn: float) -> dict[str, float]:
    denominators = (tp + fp, tp + fn)
    if any(value <= 0 for value in denominators):
        raise ValueError(f"invalid confusion counts: TP={tp}, FN={fn}, FP={fp}, TN={tn}")
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    mcc_denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if mcc_denominator == 0:
        raise ValueError(f"zero MCC denominator: TP={tp}, FN={fn}, FP={fp}, TN={tn}")
    mcc = (tp * tn - fp * fn) / mcc_denominator
    return {"F1": f1, "Prec": precision, "Rec": recall, "MCC": mcc}


def summarize_splitrca_runs(
    dataset: str,
    runs: dict[tuple[int, int], Path],
    method: str,
) -> dict[str, object]:
    seed_metrics: list[dict[str, float]] = []
    cases_per_seed: list[int] = []
    for seed in range(123, 128):
        fold_frames = []
        for fold in range(3):
            path = runs[(seed, fold)] / "evaluation_details.csv"
            if not path.is_file():
                raise FileNotFoundError(f"missing SplitRCA evaluation file: {path}")
            frame = pd.read_csv(path)
            test = frame[frame["Phase"] == "test"].copy()
            if test.empty:
                raise ValueError(f"{path}: no test rows")
            fold_frames.append(test)
        pooled = pd.concat(fold_frames, ignore_index=True)
        counts = [float(pooled[column].sum()) for column in ("TP", "FN", "FP", "TN")]
        seed_metrics.append(metrics_from_counts(*counts))
        cases_per_seed.append(int(pooled["Samples"].sum()))
    if len(set(cases_per_seed)) != 1:
        raise ValueError(f"{dataset} {method}: inconsistent cases per repeat {cases_per_seed}")

    record: dict[str, object] = {
        "dataset": dataset,
        "method": method,
        "cases": cases_per_seed[0],
        "repeats": 5,
        "deterministic": False,
    }
    for metric in METRICS:
        values = np.asarray([seed_result[metric] for seed_result in seed_metrics])
        record[f"{metric}_mean"] = float(values.mean())
        record[f"{metric}_std"] = float(values.std(ddof=1))
    return record


def load_centralized(root: Path, run_group: str) -> list[dict[str, object]]:
    if Path(run_group).name != run_group:
        raise ValueError(f"run group must be one path component, got {run_group!r}")
    records: list[dict[str, object]] = []
    expected_keys = {(seed, fold) for seed in range(123, 128) for fold in range(3)}
    for dataset in DATASETS:
        group_dir = root / dataset / "trace_pagerank" / run_group
        if not group_dir.is_dir():
            raise FileNotFoundError(f"centralized run group not found: {group_dir}")
        runs: dict[tuple[int, int], Path] = {}
        for run_dir in sorted(path for path in group_dir.iterdir() if path.is_dir()):
            match = RUN_RE.fullmatch(run_dir.name)
            if match is None:
                raise ValueError(f"unexpected centralized run directory: {run_dir}")
            key = (int(match["seed"]), int(match["fold"]))
            if key in runs:
                raise ValueError(f"{group_dir}: duplicate seed/fold {key}")
            runs[key] = run_dir
        if set(runs) != expected_keys:
            raise ValueError(
                f"{group_dir}: expected seed/fold keys {sorted(expected_keys)}, "
                f"found {sorted(runs)}"
            )

        records.append(
            summarize_splitrca_runs(dataset, runs, "SplitRCA (centralized)")
        )
    return records


def load_original_splitrca(root: Path) -> list[dict[str, object]]:
    expected_keys = {(seed, fold) for seed in range(123, 128) for fold in range(3)}
    records: list[dict[str, object]] = []
    for dataset in DATASETS:
        full_pipeline = root / "baseline" / dataset / "full_pipeline"
        if not full_pipeline.is_dir():
            raise FileNotFoundError(f"normal SplitRCA full-pipeline root not found: {full_pipeline}")
        complete: list[tuple[Path, dict[tuple[int, int], Path]]] = []
        for candidate in sorted(
            path for path in full_pipeline.glob("*_repeats5_cv3_seed123") if path.is_dir()
        ):
            runs: dict[tuple[int, int], Path] = {}
            candidate_valid = True
            for run_dir in sorted(path for path in candidate.iterdir() if path.is_dir()):
                match = RUN_RE.fullmatch(run_dir.name)
                if match is None:
                    candidate_valid = False
                    break
                key = (int(match["seed"]), int(match["fold"]))
                if key in runs:
                    candidate_valid = False
                    break
                required = (
                    run_dir / "ablation_config.json",
                    run_dir / "evaluation_details.csv",
                    run_dir / "test_summary.csv",
                )
                if not all(path.is_file() and path.stat().st_size > 0 for path in required):
                    candidate_valid = False
                    break
                config = json.loads(required[0].read_text())
                if config.get("experiment_name") != "full_pipeline":
                    raise ValueError(
                        f"{required[0]}: expected experiment_name='full_pipeline', "
                        f"got {config.get('experiment_name')!r}"
                    )
                runs[key] = run_dir
            if candidate_valid and set(runs) == expected_keys:
                complete.append((candidate, runs))
        if len(complete) != 1:
            raise ValueError(
                f"expected exactly one complete normal SplitRCA campaign below "
                f"{full_pipeline}, found {[path for path, _ in complete]}"
            )
        _, runs = complete[0]
        records.append(summarize_splitrca_runs(dataset, runs, "SplitRCA (original)"))
    return records


def latex_cell(mean: float, std: float, deterministic: bool, best: bool) -> str:
    mean_text = f"{mean:.2f}"
    if best:
        mean_text = rf"\textbf{{{mean_text}}}"
    if deterministic:
        return mean_text
    return rf"{mean_text}{{\scriptsize$\pm${std:.2f}}}"


def select_methods(frame: pd.DataFrame) -> list[str]:
    baselines = frame[~frame["method"].isin(SPLITRCA_METHODS)].copy()
    coverage = baselines.groupby("method")["dataset"].nunique()
    complete_methods = coverage[coverage == len(DATASETS)].index
    complete = baselines[baselines["method"].isin(complete_methods)]
    if len(complete_methods) < TOP_BASELINE_COUNT:
        raise ValueError(
            f"only {len(complete_methods)} baseline methods cover all {len(DATASETS)} "
            f"datasets; cannot select the top {TOP_BASELINE_COUNT}"
        )
    metric_columns = [f"{metric}_mean" for metric in METRICS]
    dataset_ranks = []
    for dataset in DATASETS:
        subset = complete[complete["dataset"] == dataset].set_index("method")
        dataset_ranks.append(
            subset[metric_columns].rank(ascending=False, method="average")
        )
    average_rank = pd.concat(dataset_ranks).groupby(level=0).mean().mean(axis=1)
    selected = list(average_rank.sort_values(kind="stable").index[:TOP_BASELINE_COUNT])
    return [*selected, *SPLITRCA_METHODS]


def build_latex(frame: pd.DataFrame, methods: list[str]) -> str:
    best = {
        (dataset, metric): frame.loc[frame["dataset"] == dataset, f"{metric}_mean"].max()
        for dataset in DATASETS
        for metric in METRICS
    }
    body: list[str] = []
    for dataset, (_, display_name) in DATASETS.items():
        body.append(
            r"\rowcolor[rgb]{0.816,0.816,0.816}" + "\n"
            + rf"\multicolumn{{5}}{{l}}{{\textbf{{{display_name}}}}} \\"
        )
        subset = frame[frame["dataset"] == dataset].set_index("method")
        for method in methods:
            if method not in subset.index:
                cells = ["--"] * len(METRICS)
                label = method
            else:
                row = subset.loc[method]
                cells = [
                    latex_cell(
                        float(row[f"{metric}_mean"]),
                        float(row[f"{metric}_std"]),
                        bool(row["deterministic"]),
                        math.isclose(
                            float(row[f"{metric}_mean"]),
                            float(best[(dataset, metric)]),
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        ),
                    )
                    for metric in METRICS
                ]
                label = method
            if method == "SplitRCA (centralized)":
                label = r"\textsc{SplitRCA} (centralized)"
            elif method == "SplitRCA (original)":
                body.append(r"\rowcolor[rgb]{0.827,0.945,0.875}")
                label = r"\textbf{\textsc{SplitRCA} (original)}"
            body.append(f"{label} & " + " & ".join(cells) + r" \\")

    return r"""\begin{table}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Time-step anomaly-detection performance (all metrics $\uparrow$), showing the four complete-coverage baseline detectors with the best average rank across the three datasets and four metrics. Values for stochastic methods and both \textsc{SplitRCA} variants are mean $\pm$ sample standard deviation over five repeats; deterministic methods are run once and shown without a standard deviation. Baseline-detector results are reported per-case macro averages; \textsc{SplitRCA} pools confusion counts over cases and cross-validation folds within each repeat. Baseline detectors cover 85 RE-OB cases versus 87 for \textsc{SplitRCA}; all methods cover 90 RE-TT and 1,337 Fang-TT cases.}
\label{tab:ad}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrr}
\toprule
\rowcolor[rgb]{0.816,0.816,0.816}
Method & F1$\uparrow$ & Prec$\uparrow$ & Rec$\uparrow$ & MCC$\uparrow$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
}
\end{table}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ad-summaries", type=Path, required=True)
    parser.add_argument("--centralized-root", type=Path, required=True)
    parser.add_argument("--centralized-run-group", required=True)
    parser.add_argument("--splitrca-ablation-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv-out", type=Path, required=True)
    args = parser.parse_args()

    if not args.ad_summaries.is_dir():
        raise FileNotFoundError(f"AD summary root not found: {args.ad_summaries}")
    if not args.centralized_root.is_dir():
        raise FileNotFoundError(f"centralized output root not found: {args.centralized_root}")
    if not args.splitrca_ablation_root.is_dir():
        raise FileNotFoundError(
            f"SplitRCA ablation root not found: {args.splitrca_ablation_root}"
        )

    records = load_baselines(args.ad_summaries)
    records.extend(load_centralized(args.centralized_root, args.centralized_run_group))
    records.extend(load_original_splitrca(args.splitrca_ablation_root))
    frame = pd.DataFrame(records)
    if frame.duplicated(["dataset", "method"]).any():
        duplicates = frame.loc[frame.duplicated(["dataset", "method"]), ["dataset", "method"]]
        raise ValueError(f"duplicate dataset/method rows:\n{duplicates}")

    methods = select_methods(frame)
    frame = frame[frame["method"].isin(methods)].copy()
    frame["method"] = pd.Categorical(frame["method"], categories=methods, ordered=True)
    frame = frame.sort_values(["dataset", "method"]).reset_index(drop=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    latex = build_latex(frame, methods)
    args.out.write_text(latex)
    frame.to_csv(args.csv_out, index=False)
    print(latex)


if __name__ == "__main__":
    main()
