#!/usr/bin/env python3
"""Evaluate one-pass trace rules and simple PageRank on a saved HDF5 run."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from prettytable import PrettyTable

from model.simple_trace_blame import (
    RULES,
    SimpleTraceBlameConfig,
    mean_node_evidence,
    rank_by_simple_trace_blame,
)
from model.simple_pagerank import SimplePageRankConfig, rank_by_simple_pagerank
from preprocess.trace_edges import build_window_edge_summaries, read_inject_time


BASELINES = ("saved_trace_blame", "node_scores_only", "simple_pagerank")
METHODS = BASELINES + RULES


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5_path", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-sec", type=int, default=300)
    parser.add_argument("--propagation-share", type=float, default=0.5)
    parser.add_argument("--common-mode-min-edges", type=int, default=3)
    parser.add_argument("--pagerank-alpha", type=float, required=True)
    parser.add_argument(
        "--reuse-edge-statistics",
        action="store_true",
        help="Reuse <output>/edge_statistics.csv instead of parsing raw traces again.",
    )
    return parser.parse_args()


def _iter_groups(handle: h5py.File):
    for fault_type in sorted(handle.keys()):
        for sample_id in sorted(handle[fault_type].keys(), key=int):
            yield fault_type, sample_id, handle[fault_type][sample_id]


def _rank_of(ranking: list[str], root_cause: str) -> int:
    try:
        return ranking.index(root_cause) + 1
    except ValueError as exc:
        raise ValueError(f"root cause {root_cause!r} is absent from ranking") from exc


def _metric_row(method: str, onset: str, subset: pd.DataFrame) -> dict:
    hits = {
        k: float((subset["root_rank"] <= k).mean())
        for k in (1, 3, 5)
    }
    return {
        "method": method,
        "onset": onset,
        "samples": len(subset),
        "AC@1": hits[1],
        "AC@3": hits[3],
        "AC@5": hits[5],
        "Avg@5": float(np.mean(list(hits.values()))),
        "mean_root_rank": float(subset["root_rank"].mean()),
        "rank_runtime_ms": float(subset["rank_runtime_ms"].mean()),
    }


def _summaries(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = []
    per_fault = []
    for method in METHODS:
        for onset in ("oracle", "triggered"):
            subset = results[
                (results["method"] == method) & (results["onset"] == onset)
            ]
            if subset.empty:
                continue
            overall.append(_metric_row(method, onset, subset))
            for fault_type, group in subset.groupby("fault_type", sort=True):
                row = _metric_row(method, onset, group)
                row["fault_type"] = fault_type
                per_fault.append(row)
    return pd.DataFrame(overall), pd.DataFrame(per_fault)


def _pretty_metrics(rows: pd.DataFrame, include_fault: bool = False) -> str:
    """Render metric rows without relying on pandas' tuple field renaming."""
    table = PrettyTable()
    fields = ["Method", "Onset"]
    if include_fault:
        fields.append("Fault Type")
    fields += ["Samples", "AC@1", "AC@3", "AC@5", "Avg@5", "Mean Rank", "Rank ms"]
    table.field_names = fields
    for _, row in rows.iterrows():
        values = [row["method"], row["onset"]]
        if include_fault:
            values.append(row["fault_type"])
        values += [
            int(row["samples"]),
            f"{row['AC@1']:.3f}",
            f"{row['AC@3']:.3f}",
            f"{row['AC@5']:.3f}",
            f"{row['Avg@5']:.3f}",
            f"{row['mean_root_rank']:.2f}",
            f"{row['rank_runtime_ms']:.4f}",
        ]
        table.add_row(values)
    return table.get_string()


def _edge_gate_table(edge_stats: pd.DataFrame, per_fault: bool = False) -> str:
    table = PrettyTable()
    fields = ["Onset"]
    if per_fault:
        fields.append("Fault Type")
    table.field_names = fields + [
        "Edges",
        "Post median > pre P95",
        "Post mean > pre P95",
        "Calls increased",
        "Median latency ratio",
        "Median call ratio",
    ]
    group_keys = ["onset", "fault_type"] if per_fault else ["onset"]
    for key, group in edge_stats.groupby(group_keys, sort=True):
        if per_fault:
            onset, fault_type = key
            prefix = [onset, fault_type]
        else:
            onset = key[0] if isinstance(key, tuple) else key
            prefix = [onset]
        usable = group[(group["pre_calls"] > 0) & (group["post_calls"] > 0)]
        latency_ratio = usable["latency_ratio"]
        finite_calls = usable["calls_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
        table.add_row(
            prefix + [
                len(usable),
                int(
                    (
                        usable["post_latency_median"]
                        > usable["pre_latency_p95"]
                    ).sum()
                ),
                int(
                    (
                        usable["post_latency_mean"]
                        > usable["pre_latency_p95"]
                    ).sum()
                ),
                int((usable["calls_ratio"] > 1.0).sum()),
                f"{latency_ratio.median():.3f}",
                f"{finite_calls.median():.3f}",
            ]
        )
    return table.get_string()


def _write_report(
    path: Path,
    args: argparse.Namespace,
    overall: pd.DataFrame,
    per_fault: pd.DataFrame,
    edge_stats: pd.DataFrame,
    parse_times: list[float],
    warning_count: int,
) -> None:
    oracle = overall[overall["onset"] == "oracle"].set_index("method")
    triggered = overall[overall["onset"] == "triggered"].set_index("method")
    best_method = oracle.loc[list(RULES), "Avg@5"].idxmax()
    best_triggered = triggered.loc[list(RULES), "Avg@5"].idxmax()
    node_base = float(oracle.loc["node_scores_only", "Avg@5"])
    improvement = float(oracle.loc[best_method, "Avg@5"] - node_base)
    current_delta = float(
        oracle.loc[best_method, "Avg@5"] - oracle.loc["saved_trace_blame", "Avg@5"]
    )
    lines = [
        "=" * 78,
        "SIMPLE TRACE-BLAME — EXACT-WINDOW VALIDATION REPORT",
        "=" * 78,
        f"HDF5 input          : {args.h5_path}",
        f"Raw trace root      : {args.data_root}",
        f"Window              : {args.window_sec} seconds before and after onset",
        f"Propagation share   : {args.propagation_share}",
        f"PageRank alpha      : {args.pagerank_alpha}",
        "Minimum edge calls  : 1 in each window (required to compare latency)",
        "Median-P95 gate      : post median latency > pre latency P95",
        "Mean-P95 gate        : post mean latency > pre latency P95",
        "Statistical tests   : none",
        "Time aggregation     : none; individual calls use exact half-open windows",
        "Propagation         : one additive pass; received scores are not forwarded",
        "",
        "ALGORITHMS",
        "- saved_trace_blame: ranking stored by the current multi-round algorithm",
        "- node_scores_only: no graph propagation",
        "- simple_pagerank: static-topology personalized PageRank",
        "- unified_callers: each node shares equally with its callers",
        "- latency_callers: shares to callers weighted by positive median-latency ratio increase",
        "- latency_callers_common: same after caller-level median common-mode subtraction",
        "- slow_callees: binary transfer when post median latency exceeds pre latency P95",
        "- median_p95_worst_callee: median-P95 gate with one destination per caller",
        "- mean_p95_all_callees: mean-P95 gate without worst-callee reduction",
        "- mean_p95_worst_callee: transfer only to each caller's largest post-mean/pre-P95 edge",
        "",
        "OVERALL RESULTS",
        _pretty_metrics(overall),
        "",
        "PER-FAULT-TYPE RESULTS",
        _pretty_metrics(per_fault, include_fault=True),
        "",
        "PRE/POST EDGE CHANGES",
        _edge_gate_table(edge_stats),
        "",
        "PRE/POST EDGE CHANGES BY FAULT TYPE",
        _edge_gate_table(edge_stats, per_fault=True),
        "",
        "INTERPRETATION",
        f"Best new oracle method: {best_method}",
        f"Best new triggered method: {best_triggered}",
        f"Oracle Avg@5 delta vs node scores only: {improvement:+.4f}",
        f"Oracle Avg@5 delta vs saved trace-blame: {current_delta:+.4f}",
        (
            "Raw trace parse/statistics time: reused existing edge_statistics.csv"
            if args.reuse_edge_statistics
            else f"Raw trace parse/statistics time: mean {np.mean(parse_times):.3f}s, total {np.sum(parse_times):.3f}s"
        ),
        f"Ambiguous-fanout warnings captured: {warning_count}",
        "Rank ms is algorithm-only runtime after edge statistics have been gathered.",
        "The slow-callee rule uses only post median > pre P95 as a binary gate.",
        "The mean-P95 rule selects only the worst qualifying callee per caller.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    if not args.h5_path.is_file():
        raise FileNotFoundError(f"HDF5 input does not exist: {args.h5_path}")
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"raw data root does not exist: {args.data_root}")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = SimpleTraceBlameConfig(
        window_steps=args.window_sec,
        propagation_share=args.propagation_share,
        common_mode_min_edges=args.common_mode_min_edges,
    )

    result_rows = []
    edge_frames = []
    parse_times = []
    warning_count = 0
    cached_edges = None
    if args.reuse_edge_statistics:
        cached_path = args.output / "edge_statistics.csv"
        if not cached_path.is_file():
            raise FileNotFoundError(
                f"--reuse-edge-statistics requires existing file: {cached_path}"
            )
        cached_edges = pd.read_csv(cached_path)
        cached_edges["sample_id"] = cached_edges["sample_id"].astype(str)
        cached_edges["run"] = cached_edges["run"].astype(str)
    with h5py.File(args.h5_path, "r") as handle:
        if "horizon" not in handle.attrs:
            raise KeyError(f"{args.h5_path} has no required horizon attribute")
        horizon = int(handle.attrs["horizon"])
        for sample_number, (fault_type, sample_id, group) in enumerate(
            _iter_groups(handle), start=1
        ):
            required_attrs = (
                "root_cause",
                "run",
                "t_fault",
                "node_names",
                "node_info",
                "rc_ranking_order",
                "trig_ranking_order",
                "trig_onset",
            )
            missing_attrs = [name for name in required_attrs if name not in group.attrs]
            if missing_attrs:
                raise KeyError(f"{group.name} missing attributes: {missing_attrs}")
            root_cause = str(group.attrs["root_cause"])
            run = str(group.attrs["run"])
            t_fault = int(group.attrs["t_fault"])
            node_names = json.loads(group.attrs["node_names"])
            node_info = json.loads(group.attrs["node_info"])
            present = np.array([name in node_info for name in node_names], dtype=bool)
            z = group["z_raw_hist"][:]
            input_len = int(group["input_data"].shape[0])
            window_size = input_len - z.shape[0] - horizon + 1
            if window_size < 1:
                raise ValueError(
                    f"{group.name}: derived invalid window_size={window_size}"
                )

            oracle_real = t_fault
            triggered_real = int(group.attrs["trig_onset"])
            onset_reals = {"oracle": oracle_real}
            if triggered_real >= 0:
                onset_reals["triggered"] = triggered_real
            case = f"{root_cause}_{fault_type}"
            case_dir = args.data_root / case / run
            trace_csv = case_dir / "traces.csv"
            inject_file = case_dir / "inject_time.txt"
            if not trace_csv.is_file():
                raise FileNotFoundError(f"missing raw trace file: {trace_csv}")
            if not inject_file.is_file():
                raise FileNotFoundError(f"missing injection time: {inject_file}")

            offsets = list(dict.fromkeys(real - t_fault for real in onset_reals.values()))
            if cached_edges is not None:
                summaries = {}
                for onset_name, onset_real in onset_reals.items():
                    cached = cached_edges[
                        (cached_edges["root_cause"] == root_cause)
                        & (cached_edges["run"] == run)
                        & (cached_edges["fault_type"] == fault_type)
                        & (cached_edges["sample_id"] == str(sample_id))
                        & (cached_edges["onset"] == onset_name)
                    ]
                    if cached.empty:
                        raise ValueError(
                            f"cached edge statistics missing {group.name} {onset_name}"
                        )
                    summaries[onset_real - t_fault] = cached.drop(
                        columns=["root_cause", "run", "fault_type", "sample_id", "onset"]
                    ).copy()
                parse_times.append(0.0)
            else:
                started = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", RuntimeWarning)
                    summaries = build_window_edge_summaries(
                        trace_csv=trace_csv,
                        inject_time=read_inject_time(case_dir),
                        onset_offsets_sec=offsets,
                        window_sec=args.window_sec,
                        known_nodes=set(node_names),
                    )
                parse_times.append(time.perf_counter() - started)
                warning_count += len(caught)

            for onset_name, onset_real in onset_reals.items():
                onset_index = onset_real - window_size
                if onset_index < 0 or onset_index >= z.shape[0]:
                    raise ValueError(
                        f"{group.name}: {onset_name} onset index {onset_index} "
                        f"outside z length {z.shape[0]}"
                    )
                edge_table = summaries[onset_real - t_fault].copy()
                edge_table.insert(0, "onset", onset_name)
                edge_table.insert(0, "sample_id", sample_id)
                edge_table.insert(0, "fault_type", fault_type)
                edge_table.insert(0, "run", run)
                edge_table.insert(0, "root_cause", root_cause)
                edge_frames.append(edge_table)

                if onset_name == "oracle":
                    saved_ranking = json.loads(group.attrs["rc_ranking_order"])
                else:
                    saved_ranking = json.loads(group.attrs["trig_ranking_order"])
                result_rows.append(
                    {
                        "method": "saved_trace_blame",
                        "onset": onset_name,
                        "fault_type": fault_type,
                        "sample_id": sample_id,
                        "run": run,
                        "root_cause": root_cause,
                        "root_rank": _rank_of(saved_ranking, root_cause),
                        "rank_runtime_ms": float("nan"),
                    }
                )

                started_rank = time.perf_counter()
                evidence = mean_node_evidence(z, present, onset_index, cfg.window_steps)
                order = np.lexsort((-evidence, -np.where(present, evidence, -np.inf)))
                node_ranking = [node_names[i] for i in order]
                elapsed_ms = (time.perf_counter() - started_rank) * 1000.0
                result_rows.append(
                    {
                        "method": "node_scores_only",
                        "onset": onset_name,
                        "fault_type": fault_type,
                        "sample_id": sample_id,
                        "run": run,
                        "root_cause": root_cause,
                        "root_rank": _rank_of(node_ranking, root_cause),
                        "rank_runtime_ms": elapsed_ms,
                    }
                )
                started_rank = time.perf_counter()
                pagerank_output = rank_by_simple_pagerank(
                    node_names=node_names,
                    z=z,
                    present=present,
                    onset_index=onset_index,
                    window_steps=cfg.window_steps,
                    dataset=args.dataset,
                    cfg=SimplePageRankConfig(alpha=args.pagerank_alpha),
                )
                elapsed_ms = (time.perf_counter() - started_rank) * 1000.0
                result_rows.append(
                    {
                        "method": "simple_pagerank",
                        "onset": onset_name,
                        "fault_type": fault_type,
                        "sample_id": sample_id,
                        "run": run,
                        "root_cause": root_cause,
                        "root_rank": _rank_of(
                            pagerank_output["ranked_nodes"], root_cause
                        ),
                        "rank_runtime_ms": elapsed_ms,
                    }
                )
                for rule in RULES:
                    started_rank = time.perf_counter()
                    output = rank_by_simple_trace_blame(
                        node_names=node_names,
                        z=z,
                        present=present,
                        edge_stats=summaries[onset_real - t_fault],
                        onset_index=onset_index,
                        rule=rule,
                        cfg=cfg,
                    )
                    elapsed_ms = (time.perf_counter() - started_rank) * 1000.0
                    result_rows.append(
                        {
                            "method": rule,
                            "onset": onset_name,
                            "fault_type": fault_type,
                            "sample_id": sample_id,
                            "run": run,
                            "root_cause": root_cause,
                            "root_rank": _rank_of(output["ranked_nodes"], root_cause),
                            "rank_runtime_ms": elapsed_ms,
                        }
                    )
            if triggered_real < 0:
                # Triggered localization is an end-to-end failure when the
                # detector never provides an onset.  Keep it in the denominator.
                for method in METHODS:
                    result_rows.append(
                        {
                            "method": method,
                            "onset": "triggered",
                            "fault_type": fault_type,
                            "sample_id": sample_id,
                            "run": run,
                            "root_cause": root_cause,
                            "root_rank": len(node_names) + 1,
                            "rank_runtime_ms": float("nan"),
                        }
                    )
            print(
                f"[{sample_number:02d}] {case}/{run}: edge statistics "
                f"{parse_times[-1]:.2f}s",
                flush=True,
            )

    results = pd.DataFrame(result_rows)
    edge_stats = pd.concat(edge_frames, ignore_index=True)
    overall, per_fault = _summaries(results)
    results.to_csv(args.output / "per_sample_results.csv", index=False)
    edge_stats.to_csv(args.output / "edge_statistics.csv", index=False)
    overall.to_csv(args.output / "summary.csv", index=False)
    per_fault.to_csv(args.output / "per_fault_summary.csv", index=False)
    _write_report(
        args.output / "simple_trace_blame_report.txt",
        args,
        overall,
        per_fault,
        edge_stats,
        parse_times,
        warning_count,
    )
    print(f"Report written to {args.output / 'simple_trace_blame_report.txt'}")


if __name__ == "__main__":
    main()
