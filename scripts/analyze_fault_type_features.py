#!/usr/bin/env python3
"""Classify fault types from per-metric anomaly z-scores in a saved HDF5 run.

The script does not rerun a model.  It reconstructs feature-level squared
forecast errors from ``input_data`` and ``mu_h``, standardizes their log values
against the same per-run warm-up used by node-level detection, and ranks metrics
by their mean post-injection z-score within stored oracle/triggered top-five nodes.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


FAULT_CATEGORIES = ("cpu", "delay", "disk", "loss", "mem", "socket")


def feature_category(name: str) -> str:
    """Map every RE2-TT metric to one basic injected-fault category."""
    if "cpu" in name:
        return "cpu"
    if "latency" in name:
        return "delay"
    if "blkio" in name or "-fs-" in name or "disk" in name:
        return "disk"
    if "memory" in name:
        return "mem"
    if "error" in name or "failure" in name:
        return "loss"
    if (
        "socket" in name
        or "network" in name
        or "istio-bytes" in name
        or "istio-request" in name
    ):
        return "socket"
    raise ValueError(f"No fault category mapping for feature {name!r}")


def _parse_required_arg(log_text: str, name: str):
    match = re.search(rf"^  {re.escape(name)}: (.+)$", log_text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Required argument {name!r} is absent from training log")
    raw = match.group(1).strip()
    try:
        return ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        return raw


@dataclass(frozen=True)
class Hit:
    rca_rank: int
    node: str
    feature: str
    category: str
    mean_z: float
    peak_z: float
    peak_step: int


@dataclass(frozen=True)
class CaseResult:
    mode: str
    fault_type: str
    sample_idx: int
    run: str
    root_cause: str
    rca_onset: int | None
    top5: tuple[str, ...]
    hits: tuple[Hit, ...]

    @property
    def prediction(self) -> str:
        return self.hits[0].category if self.hits else "abstain"


def _feature_log_z(
    observed: np.ndarray,
    predicted: np.ndarray,
    warmup: int,
    std_floor: float,
) -> np.ndarray:
    if observed.shape != predicted.shape:
        raise ValueError(
            f"Observed/predicted shape mismatch: {observed.shape} vs {predicted.shape}"
        )
    if not 1 < warmup < observed.shape[0]:
        raise ValueError(f"warmup={warmup} is invalid for T={observed.shape[0]}")
    log_error = np.log(np.square(observed - predicted) + 1e-6)
    ref = log_error[:warmup]
    mean = ref.mean(axis=0)
    std = ref.std(axis=0, ddof=1)
    std = np.maximum(std, std_floor)
    return (log_error - mean) / std


def _load_cases(
    h5_path: Path,
    warmup: int,
    std_floor: float,
    expected_window_size: int,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    with h5py.File(h5_path, "r") as h5:
        for attr in ("node_registry", "node_feature_indices", "horizon"):
            if attr not in h5.attrs:
                raise ValueError(f"Required HDF5 root attribute {attr!r} is absent")
        registry = json.loads(h5.attrs["node_registry"])
        node_feature_indices = json.loads(h5.attrs["node_feature_indices"])
        horizon = int(h5.attrs["horizon"])
        if horizon < 1:
            raise ValueError(f"HDF5 horizon must be >= 1, got {horizon}")

        found_faults = set(h5.keys())
        if found_faults != set(FAULT_CATEGORIES):
            raise ValueError(
                f"Expected fault groups {FAULT_CATEGORIES}, got {sorted(found_faults)}"
            )

        for fault_type in FAULT_CATEGORIES:
            for sample_key in sorted(h5[fault_type], key=int):
                group = h5[fault_type][sample_key]
                required_datasets = {"input_data", "mu_h", "per_step_nll"}
                missing_ds = required_datasets.difference(group.keys())
                if missing_ds:
                    raise ValueError(
                        f"{group.name}: missing required datasets {sorted(missing_ds)}"
                    )
                required_attrs = {
                    "run",
                    "root_cause",
                    "fault_type",
                    "t_fault",
                    "node_names",
                    "feature_names",
                    "node_info",
                    "rc_ranking_order",
                    "trig_ranking_order",
                    "trig_onset",
                }
                missing_attrs = required_attrs.difference(group.attrs.keys())
                if missing_attrs:
                    raise ValueError(
                        f"{group.name}: missing required attrs {sorted(missing_attrs)}"
                    )

                input_data = group["input_data"][:]
                predicted = group["mu_h"][:]
                node_names = json.loads(group.attrs["node_names"])
                feature_names = json.loads(group.attrs["feature_names"])
                node_info = json.loads(group.attrs["node_info"])
                if node_names != registry:
                    raise ValueError(f"{group.name}: node_names differs from root registry")
                if predicted.shape[1:] != (len(registry), len(feature_names)):
                    raise ValueError(
                        f"{group.name}: mu_h shape {predicted.shape} is inconsistent "
                        "with registry/features"
                    )
                window_size = input_data.shape[0] - predicted.shape[0] - horizon + 1
                if window_size < 1:
                    raise ValueError(f"{group.name}: derived invalid window_size={window_size}")
                if window_size != expected_window_size:
                    raise ValueError(
                        f"{group.name}: HDF5-derived window_size={window_size} differs "
                        f"from training-log value {expected_window_size}"
                    )
                target = input_data[window_size : window_size + predicted.shape[0]]
                if target.shape[0] != predicted.shape[0]:
                    raise ValueError(f"{group.name}: target/mu_h time axes do not align")

                t_fault = int(group.attrs["t_fault"])
                onset_gt = t_fault - window_size
                if onset_gt < warmup:
                    raise ValueError(
                        f"{group.name}: oracle onset {onset_gt} precedes warmup {warmup}"
                    )
                attr_fault = str(group.attrs["fault_type"])
                if attr_fault != fault_type:
                    raise ValueError(
                        f"{group.name}: fault attr {attr_fault!r} != group {fault_type!r}"
                    )

                rankings = {
                    "oracle": json.loads(group.attrs["rc_ranking_order"]),
                    "triggered": json.loads(group.attrs["trig_ranking_order"]),
                }
                trig_raw = int(group.attrs["trig_onset"])
                onsets = {
                    "oracle": onset_gt,
                    "triggered": None if trig_raw < 0 else trig_raw - window_size,
                }

                # For this deterministic horizon-1 run, the mean feature squared
                # residual must reproduce the saved node-level MSE.  Check every
                # node that appears in either top-five list before interpreting
                # its individual feature residuals.
                checked_nodes = set(rankings["oracle"][:5]) | set(
                    rankings["triggered"][:5]
                )
                saved_nll = group["per_step_nll"][:]
                for node in checked_nodes:
                    if node not in registry or node not in node_info:
                        raise ValueError(
                            f"{group.name}: ranked node {node!r} cannot be resolved"
                        )
                    if node not in node_feature_indices:
                        raise ValueError(
                            f"{group.name}: no feature-index map for node {node!r}"
                        )
                    reg_idx = registry.index(node)
                    local_idx = int(node_info[node][0])
                    feat_idx = [int(i) for i in node_feature_indices[node]]
                    reconstructed_nll = np.square(
                        target[:, local_idx, feat_idx]
                        - predicted[:, reg_idx, feat_idx]
                    ).mean(axis=1)
                    if not np.allclose(
                        reconstructed_nll,
                        saved_nll[:, reg_idx],
                        rtol=1e-4,
                        atol=1e-6,
                    ):
                        max_diff = float(
                            np.max(np.abs(reconstructed_nll - saved_nll[:, reg_idx]))
                        )
                        raise ValueError(
                            f"{group.name}/{node}: reconstructed feature MSE does not "
                            f"match saved per_step_nll (max abs diff {max_diff:g})"
                        )

                for mode in ("oracle", "triggered"):
                    ranking = rankings[mode]
                    onset = onsets[mode]
                    if mode == "oracle" and not ranking:
                        raise ValueError(f"{group.name}: oracle ranking is empty")
                    if onset is None and ranking:
                        raise ValueError(
                            f"{group.name}: triggered ranking exists without triggered onset"
                        )
                    if onset is not None and not ranking:
                        raise ValueError(
                            f"{group.name}: triggered onset exists without triggered ranking"
                        )
                    top5 = tuple(ranking[:5])
                    hits: list[Hit] = []
                    if onset is not None:
                        # The node set comes from the requested RCA mode, but
                        # fault-type evidence is always measured after the
                        # known injection point so pre-fault residuals cannot
                        # become the predicted reason.
                        evidence_onset = onset_gt
                        stop = predicted.shape[0]
                        if not 0 <= evidence_onset < stop:
                            raise ValueError(
                                f"{group.name}: invalid post-injection evidence range "
                                f"[{evidence_onset}, {stop})"
                            )
                        for rank, node in enumerate(top5, start=1):
                            if node not in registry or node not in node_info:
                                raise ValueError(
                                    f"{group.name}: ranked node {node!r} cannot be resolved"
                                )
                            if node not in node_feature_indices:
                                raise ValueError(
                                    f"{group.name}: no feature-index map for node {node!r}"
                                )
                            reg_idx = registry.index(node)
                            local_idx = int(node_info[node][0])
                            feat_idx = [int(i) for i in node_feature_indices[node]]
                            if not feat_idx:
                                raise ValueError(
                                    f"{group.name}: node {node!r} has no predicted features"
                                )
                            z = _feature_log_z(
                                target[:, local_idx, feat_idx],
                                predicted[:, reg_idx, feat_idx],
                                warmup,
                                std_floor,
                            )
                            for local_feat_pos, global_feat_idx in enumerate(feat_idx):
                                segment = z[evidence_onset:stop, local_feat_pos]
                                peak_rel = int(np.argmax(segment))
                                peak_eval = evidence_onset + peak_rel
                                feature = feature_names[global_feat_idx]
                                hits.append(
                                    Hit(
                                        rca_rank=rank,
                                        node=node,
                                        feature=feature,
                                        category=feature_category(feature),
                                        mean_z=float(segment.mean()),
                                        peak_z=float(segment[peak_rel]),
                                        peak_step=peak_eval + window_size,
                                    )
                                )
                    hits.sort(
                        key=lambda h: (-h.mean_z, -h.peak_z, h.rca_rank, h.feature)
                    )
                    results.append(
                        CaseResult(
                            mode=mode,
                            fault_type=fault_type,
                            sample_idx=int(sample_key),
                            run=str(group.attrs["run"]),
                            root_cause=str(group.attrs["root_cause"]),
                            rca_onset=None if onset is None else onset + window_size,
                            top5=top5,
                            hits=tuple(hits),
                        )
                    )
    return results


def _classification_lines(cases: list[CaseResult], mode: str) -> list[str]:
    selected = [case for case in cases if case.mode == mode]
    y_true = [case.fault_type for case in selected]
    y_pred = [case.prediction for case in selected]
    labels = list(FAULT_CATEGORIES)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    micro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="micro", zero_division=0
    )
    abstain = sum(pred == "abstain" for pred in y_pred)
    correct = sum(truth == pred for truth, pred in zip(y_true, y_pred))
    lines = [f"[{mode.upper()}]", "category  precision  recall  f1      support"]
    for label, p, r, score, n in zip(labels, precision, recall, f1, support):
        lines.append(f"{label:<9} {p:>9.3f} {r:>7.3f} {score:>7.3f} {int(n):>8}")
    lines.extend(
        [
            f"macro     {macro[0]:>9.3f} {macro[1]:>7.3f} {macro[2]:>7.3f} {len(y_true):>8}",
            f"micro     {micro[0]:>9.3f} {micro[1]:>7.3f} {micro[2]:>7.3f} {len(y_true):>8}",
            f"accuracy  {correct / len(y_true):.3f} ({correct}/{len(y_true)})",
            f"abstain   {abstain} (counted as incorrect)",
            "",
            "Confusion matrix (rows=true, columns=predicted; final column=abstain)",
            "true\\pred " + " ".join(f"{label:>7}" for label in labels + ["abstain"]),
        ]
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels + ["abstain"])
    for label, row in zip(labels, matrix[: len(labels)]):
        lines.append(f"{label:<9} " + " ".join(f"{int(value):>7}" for value in row))
    return lines


def _fault_summary_lines(cases: list[CaseResult]) -> list[str]:
    lines = [
        "=" * 100,
        "COMPACT PER-FAULT SUMMARY",
        "=" * 100,
        "",
        "mode       fault   correct  main-category counts                    most frequent main feature",
    ]
    for mode in ("oracle", "triggered"):
        for fault_type in FAULT_CATEGORIES:
            selected = [
                case
                for case in cases
                if case.mode == mode and case.fault_type == fault_type
            ]
            if len(selected) != 5:
                raise ValueError(
                    f"Expected five {mode}/{fault_type} cases, got {len(selected)}"
                )
            predictions = [case.prediction for case in selected]
            counts = {
                category: predictions.count(category)
                for category in FAULT_CATEGORIES + ("abstain",)
                if category in predictions
            }
            count_text = ", ".join(f"{key}:{value}" for key, value in counts.items())
            main_features = [case.hits[0].feature for case in selected if case.hits]
            if main_features:
                feature_counts = {
                    feature: main_features.count(feature) for feature in set(main_features)
                }
                most_common = sorted(
                    feature_counts.items(), key=lambda item: (-item[1], item[0])
                )[0]
                common_text = f"{most_common[0]} ({most_common[1]}/5)"
            else:
                common_text = "none"
            correct = sum(prediction == fault_type for prediction in predictions)
            lines.append(
                f"{mode:<10} {fault_type:<7} {correct}/5      "
                f"{count_text:<39.39} {common_text}"
            )
    return lines


def _write_report(
    output_path: Path,
    h5_path: Path,
    training_log: Path,
    cases: list[CaseResult],
    warmup: int,
    std_floor: float,
) -> None:
    lines = [
        "=" * 100,
        "RE2-TT Fault-Type Classification from Top-5 RCA Metric Anomalies",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"HDF5     : {h5_path}",
        f"Run log  : {training_log}",
        "=" * 100,
        "",
        "Method",
        "------",
        "Metric anomaly = per-run z-score of log((observed - LSTM prediction)^2 + 1e-6).",
        f"Calibration = first {warmup} evaluable steps; sample std floor = {std_floor:g}.",
        "Evidence window = all available evaluable steps from fault injection to the end of the run.",
        "Oracle uses the stored ground-truth-onset RCA ranking; triggered uses the stored alarm-onset ranking.",
        "Only metrics actually predicted for each of the stored top-5 nodes are considered.",
        "The metric with the maximum mean z-score is the main reason; its category is the sample prediction.",
        "Ties use larger peak z, then better RCA rank. The ten largest mean scores are shown per case.",
        "Feature categories: cpu=CPU; delay=Istio latency; disk=block/filesystem/disk;",
        "mem=memory; loss=errors/failures; socket=sockets/network/traffic.",
        "Peak times are raw sample steps (1 step = 1 second).",
        "",
        "=" * 100,
        "PER-FAULT RESULTS",
        "=" * 100,
    ]
    ordered = sorted(cases, key=lambda c: (c.sample_idx, c.mode != "oracle"))
    for case in ordered:
        lines.extend(
            [
                "",
                f"[{case.mode.upper()}] sample={case.sample_idx} fault={case.fault_type} "
                f"run={case.run} root={case.root_cause}",
                f"RCA onset={case.rca_onset if case.rca_onset is not None else 'none'}; "
                f"top5={', '.join(case.top5) if case.top5 else 'none'}",
                f"Prediction={case.prediction}; scored_metrics={len(case.hits)}",
            ]
        )
        if not case.hits:
            lines.append("  No triggered RCA node set was available for metric scoring.")
            continue
        lines.append(
            "  main rank node                         feature                                      "
            "category mean_z peak_z peak"
        )
        for index, hit in enumerate(case.hits[:10]):
            lines.append(
                f"  {'*' if index == 0 else ' ':>4} {hit.rca_rank:>4} {hit.node:<28.28} "
                f"{hit.feature:<44.44} {hit.category:<8} {hit.mean_z:>6.2f} "
                f"{hit.peak_z:>6.2f} {hit.peak_step:>4}"
            )

    lines.extend([""] + _fault_summary_lines(cases))
    lines.extend(["", "=" * 100, "CLASSIFICATION METRICS", "=" * 100, ""])
    lines.extend(_classification_lines(cases, "oracle"))
    lines.append("")
    lines.extend(_classification_lines(cases, "triggered"))
    output_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--training-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.h5.is_file():
        raise FileNotFoundError(args.h5)
    if not args.training_log.is_file():
        raise FileNotFoundError(args.training_log)
    if not args.output.parent.is_dir():
        raise FileNotFoundError(args.output.parent)

    log_text = args.training_log.read_text()
    warmup = int(_parse_required_arg(log_text, "warmup_steps"))
    std_floor = float(_parse_required_arg(log_text, "z_std_floor"))
    window_size = int(_parse_required_arg(log_text, "window_size"))
    input_freq = str(_parse_required_arg(log_text, "input_freq"))
    ad_use_log_error = _parse_required_arg(log_text, "ad_use_log_error")
    if input_freq != "1s":
        raise ValueError(f"Report time interpretation requires input_freq='1s', got {input_freq!r}")
    if not isinstance(ad_use_log_error, bool):
        raise TypeError(
            "Training-log ad_use_log_error must be a boolean, got "
            f"{type(ad_use_log_error).__name__}"
        )
    if ad_use_log_error is not True:
        raise ValueError("Feature analysis requires the run's log-error anomaly-score contract")

    cases = _load_cases(
        args.h5,
        warmup,
        std_floor,
        window_size,
    )
    expected = 2 * len(FAULT_CATEGORIES) * 5
    if len(cases) != expected:
        raise ValueError(f"Expected {expected} mode/sample results, got {len(cases)}")
    _write_report(
        args.output,
        args.h5,
        args.training_log,
        cases,
        warmup,
        std_floor,
    )
    print(f"Wrote {args.output} ({len(cases)} oracle/triggered case records)")


if __name__ == "__main__":
    main()
