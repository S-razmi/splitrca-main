from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from model.scoring import feature_topk_zscore
from model.setup import (
    collect_node_feature_indices,
    validate_node_feature_availability,
)
from preprocess.data_normalization import normalize_dataset_per_dataset_zscore
from preprocess.gaia import COUNTER_FEATURES, _duplicate_metric_features


def _noise(T: int, N: int, F: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return 1.0 + 0.1 * torch.rand((T, N, F), generator=generator)


def test_topk_score_finds_node_with_few_shifted_features() -> None:
    T, N, F, onset = 60, 3, 50, 40
    err = _noise(T, N, F)
    # Node 1 has a large error jump on two of fifty features after onset; the
    # all-feature mean barely moves, the top-k score does.
    err[onset:, 1, :2] += 2.0
    mask = torch.ones((N, F), dtype=torch.bool)
    present = torch.ones(N, dtype=torch.bool)

    z = feature_topk_zscore(err, onset, mask, present, topk=2, std_floor=0.01)

    assert z.shape == (T, N)
    assert int(z[onset:].mean(dim=0).argmax()) == 1


def test_topk_score_ignores_masked_features_and_absent_nodes() -> None:
    T, N, F, onset = 30, 2, 4, 20
    err = _noise(T, N, F)
    err[onset:, 0, 3] += 100.0
    mask = torch.ones((N, F), dtype=torch.bool)
    mask[0, 3] = False
    present = torch.tensor([True, False])

    z = feature_topk_zscore(err, onset, mask, present, topk=1, std_floor=0.01)

    assert z[onset:, 0].max() < 10.0
    assert torch.equal(z[:, 1], torch.zeros(T))


def test_topk_score_rejects_k_above_node_feature_count() -> None:
    err = _noise(10, 1, 3)
    mask = torch.tensor([[True, True, False]])
    with pytest.raises(ValueError, match="exceeds the feature count"):
        feature_topk_zscore(err, 5, mask, torch.tensor([True]), topk=3, std_floor=0.01)


def _sample(run: str, mask: list[list[bool]]):
    return [
        SimpleNamespace(
            run=run,
            node_info={"a": [0, 1.0], "b": [1, 1.0]},
            node_feature_mask=torch.tensor(mask),
            feature_names=["f0", "f1", "f2"],
        )
    ]


def test_feature_indices_intersect_training_cases_and_validate_eval_cases() -> None:
    train = [
        _sample("t1", [[True, True, True], [True, False, True]]),
        _sample("t2", [[True, False, True], [True, True, True]]),
    ]

    indices = collect_node_feature_indices(train, require_every_case=True)

    assert indices == {"a": [0, 2], "b": [0, 2]}
    validate_node_feature_availability(
        [_sample("v1", [[True, False, True], [True, False, True]])], indices, "val"
    )
    with pytest.raises(ValueError, match="lacks 1 feature"):
        validate_node_feature_availability(
            [_sample("v2", [[True, True, False], [True, True, True]])], indices, "val"
        )


def test_feature_indices_union_keeps_previous_behavior() -> None:
    train = [
        _sample("t1", [[True, False, False], [False, False, True]]),
        _sample("t2", [[False, True, False], [False, False, True]]),
    ]
    assert collect_node_feature_indices(train, require_every_case=False) == {
        "a": [0, 1],
        "b": [2],
    }


def test_global_statistics_exclude_the_pre_fault_margin() -> None:
    T, margin = 20, 3
    x = torch.zeros((T, 1, 1))
    x[T // 2 - margin :] = 1000.0
    y = torch.zeros(T, dtype=torch.int8)
    y[T // 2 :] = 1
    item = SimpleNamespace(
        x=x,
        y=y,
        clone=lambda: SimpleNamespace(x=x.clone(), y=y.clone()),
    )

    train, _, _ = normalize_dataset_per_dataset_zscore(
        [item],
        [],
        [],
        spread_floor_frac=0.05,
        margin=margin,
        baseline_window=5,
        use_run_correction=False,
        use_train_global=True,
        use_asinh=False,
    )

    # Mean/std come only from the zero-valued steps before the margin, so the
    # normal period stays at zero instead of being shifted by fault values.
    assert torch.allclose(train[0].x[: T // 2 - margin], torch.zeros(1))


def test_gaia_duplicate_metrics_map_to_retained_partner() -> None:
    names = [
        "docker_cpu_total_norm_pct",
        "docker_cpu_total_pct",
        "docker_memory_stats_rss",
        "docker_memory_stats_total_rss",
        "docker_memory_usage_pct",
    ]
    assert _duplicate_metric_features(names) == {
        "docker_cpu_total_norm_pct": "docker_cpu_total_pct",
        "docker_memory_stats_total_rss": "docker_memory_stats_rss",
    }
    with pytest.raises(ValueError, match="no retained partner"):
        _duplicate_metric_features(["docker_memory_stats_total_cache"])


def test_gaia_counters_are_never_dropped_duplicates() -> None:
    assert not set(COUNTER_FEATURES) & set(
        _duplicate_metric_features(
            sorted(set(COUNTER_FEATURES))
        )
    )
