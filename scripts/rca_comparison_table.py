#!/usr/bin/env python3
"""Build the final oracle-RCA comparison table from completed campaigns.

The three CV folds are pooled with Samples weights inside each SplitRCA
repeat. Stochastic methods are summarized with the mean and sample standard
deviation over five repeats. One-run deterministic baselines are shown without
a standard deviation.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ("AC@1", "AC@3", "AC@5", "Avg@5")
ROS_METRIC = "ROS"
DATASETS = {
    "RE2-OB": ("RE2-OB", "RE2-OB"),
    "RE2-TT": ("RE2-TT", "RE2-TT"),
    "RCABENCH": ("RCABench", r"Fang \textit{et al.}-TT"),
}
BASELINES = {
    "efficient_rcl": ("Efficient-RCL", (0,)),
    "baro": ("BARO", (0,)),
    "torai": ("TORAI", (0, 1, 2, 3, 4)),
}
METHOD_ORDER = (
    "SplitRCA (original)",
    "SplitRCA (centralized)",
    "Efficient-RCL",
    "BARO",
    "TORAI",
)
ONSET_METHODS = {
    "SplitRCA": "SplitRCA (original)",
    "Centralized": "SplitRCA (centralized)",
}
# Baseline ROS values supplied with the comparison table. The local final
# baseline perturbation artifacts are incomplete for Fang-TT BARO and TORAI,
# so these values cannot be consistently reconstructed from that directory.
BASELINE_ROS = {
    ("RE2-OB", "Efficient-RCL"): 0.024,
    ("RE2-OB", "BARO"): 0.025,
    ("RE2-OB", "TORAI"): 0.107,
    ("RE2-TT", "Efficient-RCL"): 0.068,
    ("RE2-TT", "BARO"): 0.012,
    ("RE2-TT", "TORAI"): 0.116,
    ("RCABENCH", "Efficient-RCL"): 0.074,
    ("RCABENCH", "BARO"): 0.106,
    ("RCABENCH", "TORAI"): 0.085,
}
RUN_RE = re.compile(r"^\d{8}_\d{6}_seed(?P<seed>\d+)_fold(?P<fold>\d+)$")
SUMMARY_RE = re.compile(
    r"^(?P<mean>-?[0-9]+(?:\.[0-9]+)?) \+/- (?P<std>[0-9]+(?:\.[0-9]+)?)$"
)


def require_columns(frame: pd.DataFrame, required: set[str], source: Path) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")


def summarize_values(
    dataset: str,
    method: str,
    per_repeat: list[dict[str, float]],
    cases_per_repeat: list[int],
) -> dict[str, object]:
    repeats = len(per_repeat)
    if repeats not in {1, 5}:
        raise ValueError(f"{dataset} {method}: expected 1 or 5 repeats, found {repeats}")
    if len(set(cases_per_repeat)) != 1:
        raise ValueError(
            f"{dataset} {method}: inconsistent cases per repeat {cases_per_repeat}"
        )
    record: dict[str, object] = {
        "dataset": dataset,
        "method": method,
        "cases": cases_per_repeat[0],
        "repeats": repeats,
        "deterministic": repeats == 1,
    }
    for metric in METRICS:
        values = np.asarray([row[metric] for row in per_repeat], dtype=float)
        record[f"{metric}_mean"] = float(values.mean())
        record[f"{metric}_std"] = 0.0 if repeats == 1 else float(values.std(ddof=1))
    return record


def summarize_splitrca_runs(
    dataset: str,
    method: str,
    runs: dict[tuple[int, int], Path],
) -> dict[str, object]:
    expected = {(seed, fold) for seed in range(123, 128) for fold in range(3)}
    if set(runs) != expected:
        raise ValueError(
            f"{dataset} {method}: expected seed/fold keys {sorted(expected)}, "
            f"found {sorted(runs)}"
        )

    per_repeat: list[dict[str, float]] = []
    cases_per_repeat: list[int] = []
    for seed in range(123, 128):
        fold_rows: list[pd.DataFrame] = []
        for fold in range(3):
            run_dir = runs[(seed, fold)]
            config_path = run_dir / "ablation_config.json"
            details_path = run_dir / "evaluation_details.csv"
            for required_path in (config_path, details_path, run_dir / "test_summary.csv"):
                if not required_path.is_file() or required_path.stat().st_size == 0:
                    raise FileNotFoundError(f"missing or empty run artifact: {required_path}")
            config = json.loads(config_path.read_text())
            if config.get("use_trace_pagerank") is not True:
                raise ValueError(f"{config_path}: use_trace_pagerank is not true")
            frame = pd.read_csv(details_path)
            require_columns(frame, {"Phase", "Samples", *METRICS}, details_path)
            test = frame.loc[frame["Phase"] == "test", ["Samples", *METRICS]].copy()
            if test.empty:
                raise ValueError(f"{details_path}: no test rows")
            if test.isna().any().any():
                raise ValueError(f"{details_path}: test RCA values contain NaN")
            fold_rows.append(test)
        pooled = pd.concat(fold_rows, ignore_index=True)
        weights = pooled["Samples"].astype(float)
        if (weights <= 0).any():
            raise ValueError(f"{dataset} {method} seed {seed}: non-positive Samples")
        per_repeat.append(
            {
                metric: float(np.average(pooled[metric].astype(float), weights=weights))
                for metric in METRICS
            }
        )
        cases_per_repeat.append(int(weights.sum()))
    return summarize_values(dataset, method, per_repeat, cases_per_repeat)


def collect_run_dirs(group_dir: Path) -> dict[tuple[int, int], Path]:
    if not group_dir.is_dir():
        raise FileNotFoundError(f"run group not found: {group_dir}")
    runs: dict[tuple[int, int], Path] = {}
    for run_dir in sorted(path for path in group_dir.iterdir() if path.is_dir()):
        match = RUN_RE.fullmatch(run_dir.name)
        if match is None:
            raise ValueError(f"unexpected run directory: {run_dir}")
        key = (int(match["seed"]), int(match["fold"]))
        if key in runs:
            raise ValueError(f"{group_dir}: duplicate seed/fold {key}")
        runs[key] = run_dir
    return runs


def load_original(root: Path) -> list[dict[str, object]]:
    expected = {(seed, fold) for seed in range(123, 128) for fold in range(3)}
    records: list[dict[str, object]] = []
    for dataset in DATASETS:
        full_pipeline = root / "baseline" / dataset / "full_pipeline"
        if not full_pipeline.is_dir():
            raise FileNotFoundError(f"full-pipeline root not found: {full_pipeline}")
        complete: list[tuple[Path, dict[tuple[int, int], Path]]] = []
        for candidate in sorted(
            path for path in full_pipeline.glob("*_repeats5_cv3_seed123") if path.is_dir()
        ):
            runs = collect_run_dirs(candidate)
            if set(runs) == expected and all(
                (run / "evaluation_details.csv").is_file() for run in runs.values()
            ):
                complete.append((candidate, runs))
        if len(complete) != 1:
            raise ValueError(
                f"expected exactly one complete campaign below {full_pipeline}, "
                f"found {[path for path, _ in complete]}"
            )
        records.append(
            summarize_splitrca_runs(dataset, "SplitRCA (original)", complete[0][1])
        )
    return records


def load_centralized(root: Path, run_group: str) -> list[dict[str, object]]:
    if Path(run_group).name != run_group:
        raise ValueError(f"run group must be one path component, got {run_group!r}")
    records: list[dict[str, object]] = []
    for dataset in DATASETS:
        group_dir = root / dataset / "trace_pagerank" / run_group
        records.append(
            summarize_splitrca_runs(
                dataset, "SplitRCA (centralized)", collect_run_dirs(group_dir)
            )
        )
    return records


def case_key(path: Path) -> str:
    suffix = "__td+0.json"
    if not path.name.endswith(suffix):
        raise ValueError(f"unexpected baseline unit filename: {path}")
    return path.name[: -len(suffix)]


def load_baseline_report(summary_path: Path) -> pd.DataFrame:
    if not summary_path.is_file():
        raise FileNotFoundError(f"baseline RCA report not found: {summary_path}")
    frame = pd.read_csv(summary_path)
    require_columns(
        frame,
        {"Dataset", "Method", "Fault", "Cases/seed", "Seeds", *METRICS},
        summary_path,
    )
    overall = frame.loc[frame["Fault"] == "OVERALL"].copy()
    expected = {
        (report_dataset, method_label)
        for report_dataset, _ in DATASETS.values()
        for method_label, _ in BASELINES.values()
    }
    actual = set(zip(overall["Dataset"], overall["Method"]))
    if actual != expected:
        raise ValueError(
            f"{summary_path}: expected OVERALL dataset/method rows {sorted(expected)}, "
            f"found {sorted(actual)}"
        )
    return overall.set_index(["Dataset", "Method"])


def parse_report_cell(value: object, source: Path) -> tuple[float, float]:
    match = SUMMARY_RE.fullmatch(str(value))
    if match is None:
        raise ValueError(f"{source}: invalid mean/std cell {value!r}")
    return float(match["mean"]), float(match["std"])


def load_baselines(campaign_root: Path) -> list[dict[str, object]]:
    perturbation = campaign_root / "perturbation"
    report_path = perturbation / "summary" / "rca_table.csv"
    report = load_baseline_report(report_path)
    records: list[dict[str, object]] = []
    for dataset, (report_dataset, _) in DATASETS.items():
        for method_dir, (method_label, expected_seeds) in BASELINES.items():
            method_root = perturbation / report_dataset / method_dir
            if not method_root.is_dir():
                raise FileNotFoundError(f"baseline method output not found: {method_root}")
            per_repeat: list[dict[str, float]] = []
            cases_per_repeat: list[int] = []
            expected_case_keys: set[str] | None = None
            for seed in expected_seeds:
                units = method_root / f"seed{seed}" / "units"
                if not units.is_dir():
                    raise FileNotFoundError(f"baseline units directory not found: {units}")
                error_files = sorted(units.glob("*__td+0.json.error"))
                if error_files and not (
                    dataset == "RCABENCH"
                    and method_dir == "efficient_rcl"
                    and seed == 0
                    and len(error_files) == 1
                ):
                    raise ValueError(f"unexpected baseline error files: {error_files}")
                json_files = sorted(units.glob("*__td+0.json"))
                if not json_files:
                    raise FileNotFoundError(f"no offset-zero baseline units in {units}")
                keys = {case_key(path) for path in json_files}
                if len(keys) != len(json_files):
                    raise ValueError(f"{units}: duplicate case keys")
                if expected_case_keys is None:
                    expected_case_keys = keys
                elif keys != expected_case_keys:
                    raise ValueError(
                        f"{dataset} {method_label}: case set differs for seed {seed}"
                    )
                rows: list[dict[str, float]] = []
                for path in json_files:
                    payload = json.loads(path.read_text())
                    required = {"dataset", "method", "rng_seed", "tdelta", *METRICS}
                    missing = required - set(payload)
                    if missing:
                        raise ValueError(f"{path}: missing keys {sorted(missing)}")
                    if payload["dataset"] != report_dataset:
                        raise ValueError(
                            f"{path}: dataset {payload['dataset']!r} != {report_dataset!r}"
                        )
                    if payload["method"] != method_dir:
                        raise ValueError(
                            f"{path}: method {payload['method']!r} != {method_dir!r}"
                        )
                    if int(payload["rng_seed"]) != seed or int(payload["tdelta"]) != 0:
                        raise ValueError(f"{path}: seed/tdelta metadata mismatch")
                    rows.append({metric: float(payload[metric]) for metric in METRICS})
                per_repeat.append(
                    {
                        metric: float(np.mean([row[metric] for row in rows]))
                        for metric in METRICS
                    }
                )
                cases_per_repeat.append(len(rows))

            record = summarize_values(dataset, method_label, per_repeat, cases_per_repeat)
            report_row = report.loc[(report_dataset, method_label)]
            if int(report_row["Cases/seed"]) != record["cases"]:
                raise ValueError(
                    f"{report_path}: {report_dataset} {method_label} case count does "
                    f"not match raw units"
                )
            if int(report_row["Seeds"]) != record["repeats"]:
                raise ValueError(
                    f"{report_path}: {report_dataset} {method_label} seed count does "
                    f"not match raw units"
                )
            for metric in METRICS:
                report_mean, report_std = parse_report_cell(report_row[metric], report_path)
                raw_values = np.asarray([row[metric] for row in per_repeat], dtype=float)
                raw_population_std = float(raw_values.std(ddof=0))
                if not math.isclose(
                    report_mean, round(float(raw_values.mean()), 3), abs_tol=1e-12
                ):
                    raise ValueError(
                        f"{report_path}: {report_dataset} {method_label} {metric} mean "
                        f"does not match raw units"
                    )
                if not math.isclose(
                    report_std, round(raw_population_std, 3), abs_tol=1e-12
                ):
                    raise ValueError(
                        f"{report_path}: {report_dataset} {method_label} {metric} std "
                        f"does not match raw units"
                    )
            records.append(record)
    return records


def load_splitrca_ros(summary_path: Path) -> dict[tuple[str, str], float]:
    if not summary_path.is_file():
        raise FileNotFoundError(f"onset sensitivity summary not found: {summary_path}")
    frame = pd.read_csv(summary_path)
    require_columns(frame, {"dataset", "method", "seeds", ROS_METRIC}, summary_path)
    expected = {
        (dataset, onset_method)
        for dataset in DATASETS
        for onset_method in ONSET_METHODS
    }
    actual = set(zip(frame["dataset"], frame["method"]))
    if actual != expected:
        raise ValueError(
            f"{summary_path}: expected dataset/method rows {sorted(expected)}, "
            f"found {sorted(actual)}"
        )
    if frame.duplicated(["dataset", "method"]).any():
        raise ValueError(f"{summary_path}: duplicate dataset/method rows")
    if not (frame["seeds"] == 5).all():
        raise ValueError(f"{summary_path}: every SplitRCA ROS value must use five seeds")
    if not np.isfinite(frame[ROS_METRIC]).all() or (frame[ROS_METRIC] < 0).any():
        raise ValueError(f"{summary_path}: ROS values must be finite and non-negative")
    return {
        (str(row.dataset), ONSET_METHODS[str(row.method)]): float(row.ROS)
        for row in frame.itertuples(index=False)
    }


def attach_ros(frame: pd.DataFrame, onset_summary: Path) -> pd.DataFrame:
    ros = load_splitrca_ros(onset_summary) | BASELINE_ROS
    expected = {(dataset, method) for dataset in DATASETS for method in METHOD_ORDER}
    if set(ros) != expected:
        raise ValueError(
            f"expected ROS values for {sorted(expected)}, found {sorted(ros)}"
        )
    out = frame.copy()
    out[ROS_METRIC] = [
        ros[(str(dataset), str(method))]
        for dataset, method in zip(out["dataset"], out["method"])
    ]
    return out


def latex_cell(mean: float, std: float, deterministic: bool, best: bool) -> str:
    mean_text = f"{mean:.2f}"
    if best:
        mean_text = rf"\textbf{{{mean_text}}}"
    if deterministic:
        return mean_text
    return rf"{mean_text}{{\scriptsize$\pm${std:.2f}}}"


def build_latex(frame: pd.DataFrame) -> str:
    best = {
        (dataset, metric): float(
            frame.loc[frame["dataset"] == dataset, f"{metric}_mean"].max()
        )
        for dataset in DATASETS
        for metric in METRICS
    }
    best_ros = {
        dataset: round(
            float(frame.loc[frame["dataset"] == dataset, ROS_METRIC].min()), 3
        )
        for dataset in DATASETS
    }
    body: list[str] = []
    indexed = frame.set_index(["dataset", "method"])
    for method in METHOD_ORDER:
        cells: list[str] = []
        for dataset in DATASETS:
            row = indexed.loc[(dataset, method)]
            for metric in METRICS:
                mean = float(row[f"{metric}_mean"])
                cells.append(
                    latex_cell(
                        mean,
                        float(row[f"{metric}_std"]),
                        bool(row["deterministic"]),
                        math.isclose(
                            mean,
                            best[(dataset, metric)],
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        ),
                    )
                )
            ros = float(row[ROS_METRIC])
            ros_text = f"{ros:.3f}"
            if math.isclose(round(ros, 3), best_ros[dataset], abs_tol=1e-12):
                ros_text = rf"\textbf{{{ros_text}}}"
            cells.append(ros_text)
        body.append(f"{method} & " + " & ".join(cells) + r" \\")

    headers = " & ".join(
        rf"\multicolumn{{5}}{{c}}{{\textbf{{{display}}}}}"
        for _, display in DATASETS.values()
    )
    subheaders = " & ".join((*METRICS, r"ROS $\downarrow$") * len(DATASETS))
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Oracle root-cause localization at the true fault-injection time (AC@$k$ and Avg@5, higher is better) and robustness to anomaly-onset perturbations (ROS, lower is better). Stochastic results are mean $\pm$ sample std over five repeats; deterministic one-run methods are shown without a standard deviation. The three cross-validation folds are pooled within each \textsc{SplitRCA} repeat. Best mean per column is in bold.}",
            r"\label{tab:rca_comparison}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lccccccccccccccc}",
            r"\toprule",
            rf"\textbf{{Method}} & {headers}" + r" \\",
            r"\cmidrule(lr){2-6} \cmidrule(lr){7-11} \cmidrule(lr){12-16}",
            rf" & {subheaders}" + r" \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-campaign", type=Path, required=True)
    parser.add_argument("--ablation-root", type=Path, required=True)
    parser.add_argument("--centralized-root", type=Path, required=True)
    parser.add_argument("--centralized-run-group", required=True)
    parser.add_argument("--onset-sensitivity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv-out", type=Path, required=True)
    args = parser.parse_args()

    for source in (args.baseline_campaign, args.ablation_root, args.centralized_root):
        if not source.is_dir():
            raise FileNotFoundError(f"input directory not found: {source}")

    records = load_original(args.ablation_root)
    records.extend(load_centralized(args.centralized_root, args.centralized_run_group))
    records.extend(load_baselines(args.baseline_campaign))
    frame = pd.DataFrame(records)
    expected = {(dataset, method) for dataset in DATASETS for method in METHOD_ORDER}
    actual = set(zip(frame["dataset"], frame["method"]))
    if actual != expected:
        raise ValueError(
            f"expected dataset/method combinations {sorted(expected)}, found {sorted(actual)}"
        )
    if frame.duplicated(["dataset", "method"]).any():
        raise ValueError("duplicate dataset/method records")

    frame = attach_ros(frame, args.onset_sensitivity)
    frame["dataset"] = pd.Categorical(
        frame["dataset"], categories=DATASETS, ordered=True
    )
    frame["method"] = pd.Categorical(
        frame["method"], categories=METHOD_ORDER, ordered=True
    )
    frame = frame.sort_values(["dataset", "method"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    latex = build_latex(frame)
    args.out.write_text(latex)
    frame.to_csv(args.csv_out, index=False)
    print(latex)


if __name__ == "__main__":
    main()
