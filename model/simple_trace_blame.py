"""One-pass trace-aware root-cause ranking.

This module deliberately keeps the algorithm small.  Node anomaly evidence is
averaged over one exact (unbucketed) time window.  A single propagation pass
then adds a fraction of each node's evidence to graph neighbours.  Edge latency
changes are computed before this function and supplied as one row per call edge.

For an observed call ``caller -> callee`` the supported rules are:

``unified_callers``
    The callee shares equally with all of its callers.
``latency_callers``
    The callee shares with callers in proportion to the positive latency change
    on each caller -> callee edge.
``latency_callers_common``
    As above, after subtracting the median positive latency change shared by a
    caller's outgoing edges.
``slow_callees``
    The caller shares equally with callees whose post-onset median latency is
    greater than the pre-onset latency P95. Latency is only a yes/no gate.
``median_p95_worst_callee``
    Ablation of the post-window statistic: the active worst-callee reduction
    is retained, but the median replaces the mean.
``mean_p95_all_callees``
    Ablation of worst-callee reduction: all callees passing the active mean-P95
    gate receive a message.
``mean_p95_worst_callee``
    The caller shares with only its most degraded callee among edges whose
    post-onset mean latency exceeds the pre-onset latency P95. Degradation is
    measured by the post-mean/pre-P95 ratio.

Propagation is additive and one-pass: a node always keeps its original anomaly
score, and newly received evidence is never forwarded.  This avoids the delay,
feedback, and multi-round computation of the former trace-blame algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EPS = 1e-12
RULES = (
    "unified_callers",
    "latency_callers",
    "latency_callers_common",
    "slow_callees",
    "median_p95_worst_callee",
    "mean_p95_all_callees",
    "mean_p95_worst_callee",
)


@dataclass(frozen=True)
class SimpleTraceBlameConfig:
    """Configuration for the one-pass ranker."""

    window_steps: int = 300
    propagation_share: float = 0.5
    common_mode_min_edges: int = 3

    def __post_init__(self) -> None:
        if self.window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {self.window_steps}")
        if not 0.0 <= self.propagation_share <= 1.0:
            raise ValueError(
                "propagation_share must be in [0, 1], got "
                f"{self.propagation_share}"
            )
        if self.common_mode_min_edges < 2:
            raise ValueError(
                "common_mode_min_edges must be >= 2, got "
                f"{self.common_mode_min_edges}"
            )


def mean_node_evidence(
    z: np.ndarray,
    present: np.ndarray,
    onset_index: int,
    window_steps: int,
) -> np.ndarray:
    """Return positive mean raw-z evidence in the exact onset window."""
    z = np.asarray(z, dtype=float)
    present = np.asarray(present, dtype=bool)
    if z.ndim != 2:
        raise ValueError(f"z must be [T, N], got {z.shape}")
    if present.shape != (z.shape[1],):
        raise ValueError(
            f"present must have shape {(z.shape[1],)}, got {present.shape}"
        )
    if onset_index < 0 or onset_index >= z.shape[0]:
        raise ValueError(
            f"onset_index must be within [0, {z.shape[0] - 1}], got {onset_index}"
        )
    stop = min(onset_index + window_steps, z.shape[0])
    evidence = np.maximum(z[onset_index:stop].mean(axis=0), 0.0)
    return np.where(present, evidence, 0.0)


def _validate_edge_table(edge_stats) -> None:
    required = {
        "caller",
        "callee",
        "pre_calls",
        "post_calls",
        "pre_latency_p95",
        "post_latency_mean",
        "post_latency_median",
        "latency_ratio",
    }
    missing = sorted(required.difference(edge_stats.columns))
    if missing:
        raise KeyError(f"edge_stats is missing required columns: {missing}")


def _observed_edges(edge_stats, known_nodes: set[str]):
    _validate_edge_table(edge_stats)
    table = edge_stats[
        edge_stats["caller"].isin(known_nodes)
        & edge_stats["callee"].isin(known_nodes)
    ].copy()
    return table[(table["pre_calls"] > 0) | (table["post_calls"] > 0)].copy()


def _positive_latency_weights(table, common_mode_min_edges: int, reduce_common: bool):
    table = table.copy()
    table["latency_weight"] = np.maximum(
        table["latency_ratio"].to_numpy(dtype=float) - 1.0, 0.0
    )
    if not reduce_common:
        return table

    positive = table[table["latency_weight"] > 0.0]
    counts = positive.groupby("caller")["latency_weight"].size()
    medians = positive.groupby("caller")["latency_weight"].median()
    shared = {
        caller: float(medians.loc[caller])
        for caller in counts.index
        if int(counts.loc[caller]) >= common_mode_min_edges
    }
    table["latency_weight"] = [
        max(float(weight) - shared.get(caller, 0.0), 0.0)
        for caller, weight in zip(table["caller"], table["latency_weight"])
    ]
    return table


def _add_normalized_messages(
    scores: np.ndarray,
    evidence: np.ndarray,
    idx: dict[str, int],
    destinations: dict[str, list[tuple[str, float]]],
    propagation_share: float,
    normalize_destinations: bool,
) -> dict[str, dict[str, float]]:
    transfers: dict[str, dict[str, float]] = {}
    for source, weighted_destinations in destinations.items():
        positive = [(dst, float(w)) for dst, w in weighted_destinations if w > 0.0]
        if not positive:
            continue
        total_weight = sum(weight for _, weight in positive)
        if total_weight <= EPS:
            continue
        amount = propagation_share * evidence[idx[source]]
        if amount <= 0.0:
            continue
        source_transfers = {}
        for destination, weight in positive:
            contribution = (
                amount * weight / total_weight
                if normalize_destinations
                else amount * weight
            )
            scores[idx[destination]] += contribution
            source_transfers[destination] = contribution
        transfers[source] = source_transfers
    return transfers


def _p95_callee_destinations(
    table,
    post_latency_column: str,
    worst_only: bool,
) -> dict[str, list[tuple[str, float]]]:
    """Return binary caller-to-callee destinations selected by a P95 gate."""
    if post_latency_column not in {"post_latency_mean", "post_latency_median"}:
        raise ValueError(
            "post_latency_column must be post_latency_mean or "
            f"post_latency_median, got {post_latency_column!r}"
        )
    comparable = table[(table["pre_calls"] > 0) & (table["post_calls"] > 0)]
    invalid_p95 = comparable[comparable["pre_latency_p95"] <= 0.0]
    if not invalid_p95.empty:
        invalid_edges = invalid_p95[["caller", "callee"]].to_dict("records")
        raise ValueError(
            "P95-gated callee propagation requires positive pre_latency_p95; "
            f"invalid edges: {invalid_edges}"
        )
    anomalous = comparable[
        comparable[post_latency_column] > comparable["pre_latency_p95"]
    ].copy()
    anomalous["severity"] = (
        anomalous[post_latency_column] / anomalous["pre_latency_p95"]
    )
    per_pair = (
        anomalous.groupby(["caller", "callee"], as_index=False)["severity"]
        .max()
        .sort_values(
            ["caller", "severity", "callee"],
            ascending=[True, False, True],
            kind="stable",
        )
    )
    if worst_only:
        per_pair = per_pair.drop_duplicates("caller", keep="first")

    destinations: dict[str, list[tuple[str, float]]] = {}
    for row in per_pair[["caller", "callee"]].itertuples(index=False):
        destinations.setdefault(row.caller, []).append((row.callee, 1.0))
    return destinations


def rank_by_simple_trace_blame(
    node_names: list[str],
    z: np.ndarray,
    present: np.ndarray,
    edge_stats,
    onset_index: int,
    rule: str,
    cfg: SimpleTraceBlameConfig,
) -> dict:
    """Rank nodes using exact-window node scores and one propagation pass."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if len(node_names) != len(set(node_names)):
        raise ValueError("node_names contains duplicates")

    evidence = mean_node_evidence(z, present, onset_index, cfg.window_steps)
    scores = evidence.copy()
    idx = {name: i for i, name in enumerate(node_names)}
    known = set(node_names)
    table = _observed_edges(edge_stats, known)

    destinations: dict[str, list[tuple[str, float]]] = {}
    if rule == "unified_callers":
        for row in table[["caller", "callee"]].drop_duplicates().itertuples(index=False):
            destinations.setdefault(row.callee, []).append((row.caller, 1.0))
    elif rule in ("latency_callers", "latency_callers_common"):
        weighted = _positive_latency_weights(
            table,
            common_mode_min_edges=cfg.common_mode_min_edges,
            reduce_common=rule == "latency_callers_common",
        )
        for row in weighted.itertuples(index=False):
            if row.latency_weight > 0.0:
                destinations.setdefault(row.callee, []).append(
                    (row.caller, float(row.latency_weight))
                )
    elif rule == "slow_callees":
        # A callee joins the destination set only when its caller-observed
        # post-onset median exceeds the pre-onset P95. The relationship is
        # binary: latency magnitude does not weight propagation.
        anomalous = table[
            table["post_latency_median"] > table["pre_latency_p95"]
        ]
        for row in anomalous[["caller", "callee"]].drop_duplicates().itertuples(index=False):
            destinations.setdefault(row.caller, []).append((row.callee, 1.0))
    else:
        post_column = (
            "post_latency_median"
            if rule == "median_p95_worst_callee"
            else "post_latency_mean"
        )
        destinations = _p95_callee_destinations(
            table,
            post_latency_column=post_column,
            worst_only=rule != "mean_p95_all_callees",
        )

    # Remove duplicate destinations.  Multiple trace kinds for the same pair
    # describe one graph neighbour and must not silently double its influence.
    deduplicated = {}
    for source, pairs in destinations.items():
        per_destination = {}
        for destination, weight in pairs:
            per_destination[destination] = max(
                weight, per_destination.get(destination, 0.0)
            )
        deduplicated[source] = list(per_destination.items())

    transfers = _add_normalized_messages(
        scores,
        evidence,
        idx,
        deduplicated,
        cfg.propagation_share,
        normalize_destinations=rule not in (
            "slow_callees",
            "median_p95_worst_callee",
            "mean_p95_all_callees",
            "mean_p95_worst_callee",
        ),
    )
    present_arr = np.asarray(present, dtype=bool)
    sortable = np.where(present_arr, scores, -np.inf)
    order = np.lexsort((-evidence, -sortable))
    ranked = [node_names[i] for i in order]
    total = scores[present_arr].sum()
    if total > EPS:
        probabilities = [
            float(scores[i] / total) if present_arr[i] else 0.0 for i in order
        ]
    else:
        n_present = int(present_arr.sum())
        if n_present == 0:
            probabilities = [0.0 for _ in order]
        else:
            probabilities = [
                float(present_arr[i]) / n_present for i in order
            ]

    return {
        "ranked_nodes": ranked,
        "probabilities": probabilities,
        "scores": {name: float(scores[i]) for i, name in enumerate(node_names)},
        "own_evidence": {
            name: float(evidence[i]) for i, name in enumerate(node_names)
        },
        "transfers": transfers,
        "rule": rule,
        "inferred_fault": "simple_trace_blame",
        "inferred_fault_type": f"one-pass {rule}",
    }
