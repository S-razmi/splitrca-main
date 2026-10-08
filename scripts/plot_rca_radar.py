#!/usr/bin/env python3
"""Plot mean oracle-RCA Avg@5 per fault group from the final campaigns."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRIC = "Avg@5"
DATASETS = {
    "RE2-OB": ("RE2-OB", "RE2-OB"),
    "RE2-TT": ("RE2-TT", "RE2-TT"),
    "RCABENCH": ("RCABench", "Fang et al.-TT"),
}
BASELINES = {
    "efficient_rcl": ("Efficient-RCL", (0,)),
    "baro": ("BARO", (0,)),
    "torai": ("TORAI", (0, 1, 2, 3, 4)),
}
METHODS = (
    "SplitRCA (original)",
    "SplitRCA (centralized)",
    "Efficient-RCL",
    "BARO",
    "TORAI",
)
COLORS = {
    "SplitRCA (original)": "#2a78d6",
    "SplitRCA (centralized)": "#eb6834",
    "Efficient-RCL": "#1baf7a",
    "BARO": "#eda100",
    "TORAI": "#e87ba4",
}
STYLES = {
    "SplitRCA (original)": ("-", "o", 4.5, True),
    "SplitRCA (centralized)": ("--", "s", 7, False),
    "Efficient-RCL": ("-.", "^", 5, True),
    "BARO": (":", "X", 5.5, True),
    "TORAI": ((0, (5, 1, 1, 1, 1, 1)), "D", 4, True),
}
GROUPS = {
    "HTTP request": [
        "http-request-abort",
        "http-request-delay",
        "http-request-replace-method",
        "http-request-replace-path",
    ],
    "HTTP response": [
        "http-response-abort",
        "http-response-delay",
        "http-response-patch-body",
        "http-response-replace-body",
        "http-response-replace-code",
    ],
    "JVM": [
        "jvm-cpu-stress",
        "jvm-exception",
        "jvm-latency",
        "jvm-memory-stress",
        "jvm-mysql-latency",
        "jvm-return",
    ],
    "Network": [
        "dns-error",
        "network-bandwidth",
        "network-corrupt",
        "network-delay",
        "network-loss",
        "network-partition",
    ],
    "Pod / container": ["container-kill", "pod-failure", "pod-kill"],
}
GROUP_OF = {fault: label for label, faults in GROUPS.items() for fault in faults}
RE2_FAULTS = ("cpu", "delay", "disk", "loss", "mem", "socket")
RUN_RE = re.compile(r"^\d{8}_\d{6}_seed(?P<seed>\d+)_fold(?P<fold>\d+)$")
EXPECTED_RUNS = {(seed, fold) for seed in range(123, 128) for fold in range(3)}
AXES_RECT = (0.25, 0.2, 0.5, 0.545)
SIZES = {dataset: (2.4, 2.2) for dataset in DATASETS}


def fault_group(dataset: str, fault: str) -> str | None:
    if dataset != "RCABENCH":
        if fault not in RE2_FAULTS:
            raise ValueError(f"{dataset}: unexpected fault type {fault!r}")
        return fault
    if fault == "time-skew":
        return None
    if fault not in GROUP_OF:
        raise ValueError(f"{dataset}: ungrouped fault type {fault!r}")
    return GROUP_OF[fault]


def collect_runs(
    group_dir: Path, *, require_complete: bool = True
) -> dict[tuple[int, int], Path]:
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
    if require_complete and set(runs) != EXPECTED_RUNS:
        raise ValueError(
            f"{group_dir}: expected seed/fold keys {sorted(EXPECTED_RUNS)}, "
            f"found {sorted(runs)}"
        )
    return runs


def original_runs(root: Path, dataset: str) -> dict[tuple[int, int], Path]:
    full_pipeline = root / "baseline" / dataset / "full_pipeline"
    if not full_pipeline.is_dir():
        raise FileNotFoundError(f"full-pipeline root not found: {full_pipeline}")
    complete: list[dict[tuple[int, int], Path]] = []
    for candidate in sorted(
        path for path in full_pipeline.glob("*_repeats5_cv3_seed123") if path.is_dir()
    ):
        runs = collect_runs(candidate, require_complete=False)
        if all((run / "evaluation_details.csv").is_file() for run in runs.values()):
            complete.append(runs)
    if len(complete) != 1:
        raise ValueError(
            f"expected exactly one complete campaign below {full_pipeline}, "
            f"found {len(complete)}"
        )
    return complete[0]


def splitrca_per_fault(
    dataset: str,
    method: str,
    runs: dict[tuple[int, int], Path],
) -> pd.DataFrame:
    repeat_rows: list[dict[str, object]] = []
    for seed in range(123, 128):
        fold_rows: list[pd.DataFrame] = []
        for fold in range(3):
            run_dir = runs[(seed, fold)]
            path = run_dir / "evaluation_details.csv"
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"missing or empty evaluation file: {path}")
            config_path = run_dir / "ablation_config.json"
            if not config_path.is_file() or config_path.stat().st_size == 0:
                raise FileNotFoundError(f"missing or empty run config: {config_path}")
            config = json.loads(config_path.read_text())
            if config.get("use_trace_pagerank") is not True:
                raise ValueError(f"{config_path}: use_trace_pagerank is not true")
            frame = pd.read_csv(path)
            required = {"Phase", "Fault Type", "Samples", METRIC}
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            test = frame.loc[
                frame["Phase"] == "test", ["Fault Type", "Samples", METRIC]
            ].copy()
            if test.empty or test.isna().any().any():
                raise ValueError(f"{path}: missing or invalid test RCA rows")
            fold_rows.append(test)
        pooled = pd.concat(fold_rows, ignore_index=True)
        pooled["fault_group"] = [
            fault_group(dataset, str(fault)) for fault in pooled["Fault Type"]
        ]
        pooled = pooled.loc[pooled["fault_group"].notna()].copy()
        pooled["weighted_metric"] = pooled[METRIC] * pooled["Samples"]
        grouped = pooled.groupby("fault_group", sort=False)
        values = grouped["weighted_metric"].sum() / grouped["Samples"].sum()
        for label, value in values.items():
            repeat_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "repeat": seed,
                    "fault_group": str(label),
                    METRIC: float(value),
                    "cases": int(grouped["Samples"].sum().loc[label]),
                }
            )
    return pd.DataFrame(repeat_rows)


def baseline_per_fault(
    campaign_root: Path,
    dataset: str,
    method_dir: str,
    method: str,
    seeds: tuple[int, ...],
) -> pd.DataFrame:
    report_dataset = DATASETS[dataset][0]
    rows: list[dict[str, object]] = []
    reference_groups: set[str] | None = None
    for seed in seeds:
        units = campaign_root / "perturbation" / report_dataset / method_dir / f"seed{seed}" / "units"
        if not units.is_dir():
            raise FileNotFoundError(f"baseline units directory not found: {units}")
        json_files = sorted(units.glob("*__td+0.json"))
        if not json_files:
            raise FileNotFoundError(f"no offset-zero baseline units in {units}")
        seed_rows: list[dict[str, object]] = []
        for path in json_files:
            payload = json.loads(path.read_text())
            required = {"dataset", "method", "rng_seed", "tdelta", "fault", METRIC}
            missing = required - set(payload)
            if missing:
                raise ValueError(f"{path}: missing keys {sorted(missing)}")
            if payload["dataset"] != report_dataset or payload["method"] != method_dir:
                raise ValueError(f"{path}: dataset/method metadata mismatch")
            if int(payload["rng_seed"]) != seed or int(payload["tdelta"]) != 0:
                raise ValueError(f"{path}: seed/tdelta metadata mismatch")
            label = fault_group(dataset, str(payload["fault"]))
            if label is not None:
                seed_rows.append({"fault_group": label, METRIC: float(payload[METRIC])})
        seed_frame = pd.DataFrame(seed_rows)
        groups = set(seed_frame["fault_group"])
        if reference_groups is None:
            reference_groups = groups
        elif groups != reference_groups:
            raise ValueError(f"{dataset} {method}: fault groups differ for seed {seed}")
        for label, group_frame in seed_frame.groupby("fault_group", sort=False):
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "repeat": seed,
                    "fault_group": str(label),
                    METRIC: float(group_frame[METRIC].mean()),
                    "cases": len(group_frame),
                }
            )
    return pd.DataFrame(rows)


def mean_series(frame: pd.DataFrame, dataset: str, method: str) -> pd.Series:
    subset = frame.loc[
        (frame["dataset"] == dataset) & (frame["method"] == method)
    ]
    if subset.empty:
        raise ValueError(f"no plotted values for {dataset} {method}")
    per_group_repeats = subset.groupby("fault_group")["repeat"].nunique()
    expected_repeats = int(subset["repeat"].nunique())
    if not (per_group_repeats == expected_repeats).all():
        raise ValueError(f"{dataset} {method}: incomplete fault groups across repeats")
    return subset.groupby("fault_group")[METRIC].mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-campaign", type=Path, required=True)
    parser.add_argument("--ablation-root", type=Path, required=True)
    parser.add_argument("--centralized-root", type=Path, required=True)
    parser.add_argument("--centralized-run-group", required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="prefix for PDF, PNG, and CSV outputs"
    )
    args = parser.parse_args()

    for source in (args.baseline_campaign, args.ablation_root, args.centralized_root):
        if not source.is_dir():
            raise FileNotFoundError(f"input directory not found: {source}")
    if Path(args.centralized_run_group).name != args.centralized_run_group:
        raise ValueError(
            f"centralized run group must be one path component: "
            f"{args.centralized_run_group!r}"
        )

    frames: list[pd.DataFrame] = []
    for dataset in DATASETS:
        frames.append(
            splitrca_per_fault(
                dataset,
                "SplitRCA (original)",
                original_runs(args.ablation_root, dataset),
            )
        )
        centralized = (
            args.centralized_root
            / dataset
            / "trace_pagerank"
            / args.centralized_run_group
        )
        frames.append(
            splitrca_per_fault(
                dataset,
                "SplitRCA (centralized)",
                collect_runs(centralized),
            )
        )
        for method_dir, (method, seeds) in BASELINES.items():
            frames.append(
                baseline_per_fault(
                    args.baseline_campaign, dataset, method_dir, method, seeds
                )
            )
    raw = pd.concat(frames, ignore_index=True)
    if raw[[METRIC, "cases"]].isna().any().any():
        raise ValueError("plotted data contain NaN")
    if not raw[METRIC].between(0.0, 1.0).all():
        raise ValueError("plotted Avg@5 values are outside [0, 1]")

    plotted_rows: list[dict[str, object]] = []
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    handles: tuple[list[object], list[str]] | None = None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for dataset, (_, title) in DATASETS.items():
        faults = list(RE2_FAULTS) if dataset != "RCABENCH" else list(GROUPS)
        angles = np.linspace(0, 2 * np.pi, len(faults), endpoint=False)
        closed_angles = np.append(angles, angles[0])
        fig = plt.figure(figsize=SIZES[dataset])
        ax = fig.add_axes(AXES_RECT, projection="polar")
        for method in METHODS:
            series = mean_series(raw, dataset, method).reindex(faults)
            if series.isna().any():
                raise ValueError(
                    f"{dataset} {method}: missing plotted groups "
                    f"{list(series.index[series.isna()])}"
                )
            values = series.to_numpy(dtype=float)
            linestyle, marker, markersize, filled = STYLES[method]
            ax.plot(
                closed_angles,
                np.append(values, values[0]),
                color=COLORS[method],
                lw=1.0,
                ls=linestyle,
                marker=marker,
                ms=markersize * 0.6,
                mfc=COLORS[method] if filled else "none",
                mew=0.9,
                label=method,
            )
            for label, value in series.items():
                plotted_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "fault_group": label,
                        "Avg@5_mean": float(value),
                    }
                )
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles)
        ax.set_xticklabels(
            [label.replace(" / ", "/\n").replace("HTTP ", "HTTP\n") for label in faults],
            fontsize=7,
        )
        ax.tick_params(axis="x", pad=6)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.5", "0.75", "1"], fontsize=5.5, color="#52514e")
        ax.set_rlabel_position(180 / len(faults))
        ax.grid(color="#dddddd", lw=0.6)
        fig.text(0.5, 0.985, title, ha="center", va="top", fontsize=8.5)
        handles = ax.get_legend_handles_labels()
        output = args.out.parent / f"{args.out.name}_{dataset}"
        fig.savefig(output.with_suffix(".pdf"))
        fig.savefig(output.with_suffix(".png"), dpi=300)
        plt.close(fig)

    if handles is None:
        raise RuntimeError("no radar panels were generated")
    legend = plt.figure(figsize=(7.16, 0.3))
    legend.legend(
        *handles,
        loc="center",
        ncol=len(METHODS),
        frameon=False,
        fontsize=7.5,
        columnspacing=1.2,
        handlelength=2.2,
    )
    legend_output = args.out.parent / f"{args.out.name}_legend"
    legend.savefig(legend_output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    legend.savefig(
        legend_output.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(legend)

    plotted = pd.DataFrame(plotted_rows)
    plotted.to_csv(args.out.parent / f"{args.out.name}_values.csv", index=False)
    print(plotted.to_string(index=False))


if __name__ == "__main__":
    main()
